# Tutorial T10: 2D Melting & the Hexatic Phase Transition

**Scripts:** [`tutorials/T10_2d_melting_hexatic/run.jl`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T10_2d_melting_hexatic/run.jl) · [`analyze.jl`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T10_2d_melting_hexatic/analyze.jl) · [`plot.py`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T10_2d_melting_hexatic/plot.py)

Unlike three-dimensional solids—which melt in a single first-order transition directly from a long-range crystal into an isotropic liquid—two-dimensional crystals are forbidden by the Mermin–Wagner theorem from possessing true long-range translational order at any finite temperature. Instead, as predicted by the Kosterlitz–Thouless–Halperin–Nelson–Young (KTHNY) theory and refined by large-scale simulations of hard and soft repulsive disks (**Bernard & Krauth 2011**; **Kapfer & Krauth 2015**; **Khali, Chakraborty & Chaudhuri 2021**), steep 2D disks (``U(r) \propto r^{-n}`` with ``n \gtrsim 6``, including the Weeks–Chandler–Andersen potential) melt through a **two-step pathway** mediated by an intermediate **hexatic phase** with quasi-long-range six-fold orientational order but only short-range positional order:

1. **Continuous Solid ``\to`` Hexatic Transition (KTHNY dislocation unbinding):** Bound dislocation pairs unbind into free dislocations, converting quasi-long-range positional order (``g_{\mathbf{G}}(r) \sim r^{-\eta_G}`` with ``\eta_G \le 1/3``) into exponentially decaying translational correlations while preserving algebraic six-fold bond-orientational order.
2. **First-Order Hexatic ``\to`` Liquid Transition (Mayer–Wood coexistence loop):** Across a narrow coexistence window, the 2D equation of state ``P^*(\rho^*)`` flattens and, in well-converged finite periodic boxes, develops a non-monotonic **Mayer–Wood pressure loop** (with the local pressure minimum toward the hexatic boundary ``\rho_H`` due to liquid–hexatic interfacial tension) before relaxing to the isotropic liquid (``g_6(r) \sim e^{-r/\xi_6}``, ``|\Psi_6| \ll 0.1``).

!!! warning "System-size scope (N = 4,096 vs. thermodynamic limit)"
    The primary 2D WCA sweep below uses ``N = 4{,}096`` (``64 \times 64``) disks—**``256\times`` smaller** than the ``1024^2 \approx 1.05 \times 10^6`` hard-disk simulations of Bernard & Krauth (2011). Accordingly, this tutorial demonstrates **finite-size signatures** of two-step 2D melting (equation-of-state plateau/compressibility collapse, sharp growth of ``|\Psi_6|``, collapse of Voronoi defect density, and the qualitative crossover in ``g_6(r)`` and ``g_{\mathbf{G}}(r)``) rather than thermodynamic-limit critical exponents or sharply resolved phase boundaries.

This tutorial exercises the **2D GPU simulation stack** of ParticleDynamics v1.0.0:

1. **Zero-strain 2D periodic geometry (`PeriodicBox((Lx, Ly))` / `Box2`)** and both 2D initializers: `InitGenerators.hex_sites_in_box_2d` (commensurate ``64 \times 64`` triangular lattice with aspect ratio ``L_x : L_y = 2 : \sqrt{3}``) and `InitGenerators.hex_random_2d` (isotropic liquid initialization).
2. **Built-in 2D `WCA` on `:ell` `CellList`** paired with a **custom GPU-isbits 2D `AbstractPairPotential` (`InversePower12Potential`)** implementing Kapfer & Krauth's (2015) shifted ``r^{-12}`` soft-disk potential (`pair_cutoff` + `@inline pair_eval`, attached via `attach_pair_potential!`, verified to ``3.98 \times 10^{-15}`` relative force error against a direct ``O(N^2)`` host reference).
3. **2D canonical & diagnostic workflow:** `BAOABFast()` local canonical Langevin sampling (suppressing latent-heat gradients across coexisting domains), `CSVR()` + `VelocityVerlet()` cross-check in `Float64`, 2D `VirialObservable` vs. `PressureObservable` consistency (``P_{2\mathrm{D}} = (2K + W)/(2A)``), and `CollisionObservable` tracking repulsive contact-entry rates across the melting window.
4. **End-to-end 2D `GSDWriter` ``\to`` `read_gsd_frame!` trajectory round-trip**, analyzed with periodic **2D Voronoi tessellation** (sanity-checked via Euler's torus identity ``V - E + F = 0 \implies \langle z \rangle = 6``) for ``\psi_6(\mathbf{r}_j)``, ``g_6(r)``, Bragg positional order ``g_{\mathbf{G}}(r)``, topological defect fraction ``f_{\mathrm{def}}``, and real-space phase-angle maps.

## Trajectory Visualization

```@raw html
<figure class="pd-media-card">
  <video autoplay loop muted playsinline controls preload="metadata">
    <source src="../assets/tutorials/t10_movie.mp4" type="video/mp4">
  </video>
  <figcaption><strong>Live Fresnel Studio Dashboard (T10):</strong> 2D WCA melting coexistence (N = 4,096 disks colored by local six-fold bond-orientational angle arg(ψ₆)) paired with the 2D equation of state P*(ρ*) across coexistence and global hexatic order |Ψ₆(t)| (<code>tutorials/render_movies.py --targets T10</code>).</figcaption>
</figure>
```

![Studio Fresnel snapshot of 2D melting across liquid, coexistence, hexatic, and solid phases](../assets/tutorials/t10_snapshot.png)

---

## 1. Physical Model, Commensurate Box & 2D Melting Order Parameters

All quantities are reported in reduced 2D Lennard-Jones units (``\sigma = 1``, ``\varepsilon = 1``, ``m = 1``, ``k_B T = 1``, ``\tau = \sigma\sqrt{m/\varepsilon} = 1``). The primary finite-size phase-diagram sweep models ``N = 4{,}096`` repulsive Weeks–Chandler–Andersen (WCA) disks at ``T^* = 1.0``:

```math
U_{\mathrm{WCA}}(r) = \begin{cases} 4\varepsilon \left[\left(\dfrac{\sigma}{r}\right)^{12} - \left(\dfrac{\sigma}{r}\right)^6\right] + \varepsilon, & r < r_c = 2^{1/6}\sigma, \\ 0, & r \ge r_c. \end{cases}
```

For the custom GPU potential benchmark (**Kapfer & Krauth 2015**), we additionally simulate ``N = 1{,}024`` soft disks with shifted inverse-power repulsion:

```math
U_{12}(r) = \varepsilon \left[\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r_c}\right)^{12}\right], \qquad r_c = 2.0\,\sigma,
```

whose melting window at ``k_B T / \varepsilon = 1`` lies near the coupling parameter ``\Gamma = \rho^*(\beta\varepsilon)^{2/12} \approx 0.99\text{–}1.01``.

### Zero-Strain Commensurate Periodic Box

A triangular crystal is commensurate with a periodic rectangle when ``n_y`` is **even** and the box lengths satisfy

```math
a = \sqrt{\frac{2}{\sqrt{3}\,\rho^*}}, \qquad L_x = n_x a, \qquad L_y = n_y \frac{\sqrt{3}}{2}\,a, \qquad A = L_x L_y = \frac{N}{\rho^*}.
```

With ``n_x = n_y = 64`` (``N = 4{,}096``, aspect ratio ``L_x / L_y = 2/\sqrt{3} \approx 1.1547``), the solid phase avoids periodic shear strain that would otherwise distort the crystal or bias the melting density.

### 2D Mechanical Pressure, Voronoi ψ₆, g₆(r), and g_G(r)

1. **2D Clausius Virial Pressure:** For a 2D periodic area ``A = L_x L_y``,
   ```math
   P^*_{2\mathrm{D}} = \frac{2K + W}{2A}, \qquad K = \frac{1}{2}\sum_{i=1}^N m |\mathbf{v}_i|^2, \qquad W = \sum_{i < j} \mathbf{r}_{ij}\cdot\mathbf{f}_{ij}.
   ```
2. **Local & Global 6-Fold Bond-Orientational Order:** Using periodic 2D Voronoi neighbors ``\mathrm{Vor}(j)`` (where Euler's topological theorem ``V - E + F = 0`` on a torus guarantees ``\frac{1}{N}\sum_j N_j = 6`` as a mesh sanity check, and ``N_j \ne 6`` identifies 5-/7-fold disclinations),
   ```math
   \psi_6(\mathbf{r}_j) = \frac{1}{N_j} \sum_{k \in \mathrm{Vor}(j)} e^{i 6 \theta_{jk}}, \qquad |\Psi_6| = \left|\frac{1}{N}\sum_{j=1}^N \psi_6(\mathbf{r}_j)\right|, \qquad f_{\mathrm{def}} = \frac{1}{N}\sum_{j=1}^N \mathbb{I}(N_j \ne 6).
   ```
3. **Orientational & Positional Correlation Functions:**
   ```math
   g_6(r) = \frac{\mathrm{Re}\,\langle \psi_6^*(\mathbf{0})\,\psi_6(\mathbf{r}) \rangle}{g(r)}, \qquad g_{\mathbf{G}}(r) = \frac{1}{3}\sum_{m=1}^{3}\frac{\langle \cos[\mathbf{G}_m \cdot (\mathbf{r}_j - \mathbf{r}_k)]\,\delta(r - r_{jk}) \rangle}{\langle \delta(r - r_{jk}) \rangle},
   ```
   where ``\mathbf{G}_1, \mathbf{G}_2, \mathbf{G}_3`` are the three equivalent first-shell triangular reciprocal lattice vectors (``|\mathbf{G}_m| = 4\pi / (\sqrt{3} a)``, rotated by ``\pi/6`` from the instantaneous crystal bond axis ``\phi_0 = \frac{1}{6}\arg\Psi_6``). In KTHNY theory (thermodynamic limit):
   - **Liquid:** both ``g_6(r) \sim e^{-r/\xi_6}`` and ``g_{\mathbf{G}}(r) \sim e^{-r/\xi_T}`` decay exponentially (``|\Psi_6| \to 0``).
   - **Hexatic:** ``g_6(r) \sim r^{-\eta_6}`` decays algebraically with ``\eta_6 \le 1/4``, while positional order decays faster than ``r^{-1/3}`` (exponentially at large ``r``).
   - **Solid:** ``g_6(r) \to \mathrm{const} > 0`` (long-range orientational order), while ``g_{\mathbf{G}}(r) \sim r^{-\eta_G}`` decays algebraically with ``\eta_G \le 1/3``.

---

## 2. ParticleDynamics v1.0.0 2D API Walkthrough

### Commensurate 2D Crystal Construction & Full Workflow Stack

`PeriodicBox((Lx, Ly))` configures the ParticleDynamics GPU engine for 2D dynamics, 2D cell-list neighbor traversal, 2D virials, 2D collision counting, and 2D GSD trajectories:

```julia
function make_commensurate_hex_2d(nx::Int, ny::Int, rho::Float64)
    N = nx * ny
    a = sqrt(2.0 / (sqrt(3.0) * rho))
    Lx = nx * a
    Ly = ny * (a * sqrt(3.0) / 2.0)
    xpad = 0.51 * a
    raw = hex_sites_in_box_2d((Lx + xpad, Ly + 1.0e-6 * a), a)
    pos = [SVector{2,Float64}(p[1] + 0.5 * xpad, p[2]) for p in raw]
    return (box=PeriodicBox((Lx, Ly)), positions=pos, N=N, Lx=Lx, Ly=Ly, a=a)
end
```

Each density point attaches `WCA`, `BAOABFast`, four observables (`ThermodynamicObservable`, `VirialObservable`, `PressureObservable`, `CollisionObservable`), and both `TableWriter` and `GSDWriter`:

```julia
all_grp = Group(:all, AllSelection())
wca = WCA(
    epsilon=1.0, sigma=1.0, pairs=:neighborlist,
    neighborlist=CellList(buffer=0.45, capacity=48, rebuild_interval=10),
)

thermo = ThermodynamicObservable(all_grp; name=:thermo)
virial = VirialObservable(all_grp; name=:virial)
press  = PressureObservable(name=:press)
coll   = CollisionObservable(name=:coll)

sim = Simulation(
    system;
    groups=Groups(all_grp),
    integrator=Integrator(
        dt=0.004, scheme=BAOABFast(), forces=[wca],
        methods=[Langevin(all_grp; gamma=1.0, kT=1.0)],
    ),
    observables=Observable[thermo, virial, press, coll],
    writers=Writer[],
    precision=Float32,
)
prepare!(sim)

# GPU-batched equilibration (~22,000 steps/s at N = 4,096)
step_many!(state(sim), sim.lowlevel_integrator, 0.004, 160_000; compute_energy=false)

# Production logging: TableWriter (EOS + collisions) & 2D GSDWriter (Voronoi / g6 / gG)
sim.writers = Writer[
    TableWriter("thermo.csv"; every=700, observables=[
        thermo => [:temperature, :kinetic_energy, :potential_energy, :total_energy],
        virial => [:virial],
        press  => [:pressure, :volume, :density],
        coll   => [:counts, :rate],
    ]),
    GSDWriter("traj.gsd"; every=7_000, write_start=false),
]
prepare!(sim)
run!(sim, Stage(:production, steps=280_000; reset_step=0, reset_observables=true, progress=false))
```

In `analyze.jl`, every 2D frame is read back with `read_gsd_frame!(gsd_path; frame=f)` (`frame.D == 2`) for periodic Voronoi tessellation and radial/orientational/Bragg correlation analysis with contiguous-block jackknife SEMs on ``\eta_6``, ``\eta_G``, ``\xi_6``, and long-distance correlation values. We also cross-check an independent `Float64` `CSVR` + `hex_random_2d` liquid run at ``\rho^* = 0.85`` (``|\Delta P^*| = 0.0109 \pm 0.0101``, ``1.08\sigma``) and a liquid-quenched coexistence run at ``\rho^* = 0.903`` (``|\Delta P^*| = 0.0210 \pm 0.0338``, ``0.62\sigma``, consistent with the crystal-started run within statistical uncertainty).

### Custom GPU-isbits 2D `AbstractPairPotential` (`InversePower12Potential`)

Any short-range pair law compiles directly into `DeviceEngine`'s 2D `:ell` warp kernel by subtyping `AbstractPairPotential` and defining `pair_cutoff` and `@inline pair_eval`:

```julia
struct InversePower12Potential{T<:AbstractFloat} <: AbstractPairPotential
    epsilon::T; sigma::T; rcut::T; rc2::T; ushift::T
end

SimulationCore.pair_cutoff(p::InversePower12Potential) = p.rcut

@inline function SimulationCore.pair_eval(p::InversePower12Potential, data, ctx, j, r2::T) where {T}
    inside = (r2 > zero(T)) & (r2 < T(p.rc2))
    inside || return false, zero(T), zero(T)
    invr2 = one(T) / r2
    s2 = T(p.sigma) * T(p.sigma) * invr2
    s6 = s2 * s2 * s2
    s12 = s6 * s6
    u = T(p.epsilon) * s12 - T(p.ushift)
    f_over_r = T(12) * T(p.epsilon) * s12 * invr2
    return true, f_over_r, u
end

attach_pair_potential!(st, InversePower12Potential(epsilon=1.0, sigma=1.0, rcut=2.0))
```

In `Float64`, `InversePower12Potential` matches a direct host ``O(N^2)`` reference to ``3.98 \times 10^{-15}`` relative force error and ``1.94 \times 10^{-16}`` relative energy error, and reproduces the liquid (``\rho^* = 0.85, |\Psi_6| = 0.044``) ``\to`` intermediate ordered/hexatic (``\rho^* = 0.995, |\Psi_6| = 0.629``) ``\to`` solid (``\rho^* = 1.10, |\Psi_6| = 0.832``) progression of **Kapfer & Krauth (2015)**.

---

## 3. Results & Visual Verification

### Equation of State, Order Parameters & Finite-Size Correlation Crossover

![2D WCA Equation of State, coexistence plateau, bond-orientational order, collision rate, and g6(r) / gG(r) correlations](../assets/tutorials/t10_eos_order_correlations.png)

- **Coexistence equation-of-state plateau & finite-size pressure scatter (Panel a & inset):** Across the liquid branch (``\rho^* = 0.800 \to 0.892``), pressure rises steeply (``P^* = 6.25 \to 9.97``, slope ``\partial P^*/\partial \rho^* = 44.2 \pm 0.5`` on ``[0.850, 0.880]``). Across the six densities in the transition window ``\rho^* \in [0.898, 0.919]``, the measured pressures are ``10.120 \pm 0.010``, ``10.093 \pm 0.019``, ``10.078 \pm 0.021``, ``10.135 \pm 0.029``, ``10.040 \pm 0.046``, and ``10.007 \pm 0.016`` (rounded: ``10.12, 10.09, 10.08, 10.14, 10.04, 10.01``), before turning steeply upward on the solid branch (``\partial P^*/\partial \rho^* = 61.7 \pm 0.4`` on ``[0.924, 0.955]``). The robust finite-size EOS signature is the **compressibility/slope collapse** across coexistence: ``(\partial P^*/\partial \rho^*)_{[0.898,0.916]} = -4.4 \pm 2.6`` (slope ratio ``-0.10 \pm 0.06`` relative to the liquid). By contrast, selecting the highest (``\rho^* = 0.898``) and lowest (``\rho^* = 0.919``) values out of six noisy points to quote a significance level would be post-hoc cherry-picking; moreover, while a true finite-size Mayer–Wood loop places its local pressure minimum toward the hexatic boundary ``\rho_H``, at ``N = 4{,}096`` the non-monotonicity (`10.12 -> 10.09 -> 10.08 -> 10.14 -> 10.04 -> 10.01`) is noisy and the lowest point sits at the hexatic/solid boundary rather than tracing a clean liquid–hexatic loop.
- **Bond-orientational order, topological defects & collision rate (Panel b):** Global ``|\Psi_6|`` increases from ``0.022`` (liquid) through ``0.23\text{–}0.62`` (coexistence) and ``0.70\text{–}0.73`` (crossover/putative hexatic) to ``0.75\text{–}0.82`` (solid), while the orientational susceptibility ``\chi_6 = N(\langle|\Psi_6|^2\rangle - \langle|\Psi_6|\rangle^2)`` peaks at the liquid–coexistence onset (``\chi_6 = 29.7`` at ``\rho^* = 0.898``). Simultaneously, the Voronoi ``z \ne 6`` disclination fraction drops from ``38.1\%`` to ``0.35\%`` and the WCA contact-entry collision rate ``\Gamma_{\mathrm{coll}}/(N\tau)`` shows an S-shaped rise across coexistence (``5.16 \to 6.06``).
- **Orientational vs. positional correlation crossover & finite-size limits (Panels c & d):**
  - In the **liquid** (``\rho^* = 0.850, 0.880``), ``g_6(r)`` decays exponentially with short correlation length ``\xi_6 = 2.3\,\sigma`` (growing to ``4.9\,\sigma`` near coexistence) and ``g_{\mathbf{G}}(r)`` falls rapidly to the finite-size noise floor.
  - At **coexistence** (``\rho^* = 0.903``), ``g_6(r)`` decays slowly (effective power-law slope ``\eta_6 = 0.249``) while positional correlations remain short-ranged (``\eta_G = 0.954``).
  - In the **putative hexatic / solid crossover** (``\rho^* = 0.916\text{–}0.919``) vs. **2D solid** (``\rho^* \ge 0.924``): at ``N = 4{,}096`` (``r \le 22\,\sigma``), the ``g_6(r)`` curves for ``\rho^* = 0.916`` and ``\rho^* = 0.935`` are **nearly indistinguishable** in Panel (c), both flattening with near-zero fitted slope (``\eta_6 \le 0.01`` in the recorded table) due to finite-size rounding rather than resolving a thermodynamic-limit algebraic decay ``0 < \eta_6 \le 1/4``. Likewise, the recorded hexatic label at ``\rho^* = 0.916`` rested on a single point estimate ``\eta_G = 0.361`` versus the KTHNY solid bound ``1/3 \approx 0.333`` without an uncertainty bar (and ``\rho^* = 0.919`` already shows ``\eta_G = 0.237 < 1/3``). On fresh runs, `analyze.jl` computes contiguous-block jackknife SEMs for both ``\eta_6`` and ``\eta_G`` and classifies regimes strictly from observables without density overrides.
  - Deep in the **2D solid** (``\rho^* = 0.924\text{–}0.955``), ``g_6(r)`` maintains a flat plateau (``0.56\text{–}0.67``) and ``g_{\mathbf{G}}(r)`` sits well above ``r^{-1/3}`` (``\eta_G = 0.232 \to 0.151``), accompanied by split crystalline second-shell peaks in ``g(r)`` (inset of Panel d).

### Real-Space 6-Fold Bond-Orientational Phase Maps

![Real-space 2D bond-orientational phase angle maps across liquid, coexistence, hexatic, and triangular solid phases](../assets/tutorials/t10_spatial_phase_maps.png)

Coloring all ``N = 4{,}096`` disks by ``\arg\psi_6(\mathbf{r}_j) \in [-\pi, \pi]`` (cyclic `twilight_shifted` palette) with dark rims highlighting Voronoi ``z \ne 6`` topological defects illustrates the real-space progression at ``N = 4{,}096``:

- **(a) Isotropic Liquid (``\rho^* = 0.880``):** Disordered patchwork of small, uncorrelated orientational domains (``|\Psi_6| = 0.08``, ``f_{\mathrm{def}} = 25.8\%``).
- **(b) Liquid–Hexatic Coexistence (``\rho^* = 0.903``):** Macroscopic phase separation into a crystal-axis-aligned ordered domain coexisting with disordered liquid pockets bordered by 5–7 defect strings (``|\Psi_6| = 0.45``, ``f_{\mathrm{def}} = 14.5\%``).
- **(c) Putative Hexatic / Crossover Regime (``\rho^* = 0.916``):** System-spanning orientational coherence punctuated by localized 5–7 defect clusters (``|\Psi_6| = 0.70``, ``f_{\mathrm{def}} = 4.8\%``, point estimate ``\eta_G = 0.361``).
- **(d) 2D Triangular Solid (``\rho^* = 0.935``):** Uniform single-crystal domain with isolated bound dislocation dipoles (``|\Psi_6| = 0.78``, ``f_{\mathrm{def}} = 1.2\%``, ``\eta_G = 0.176``).

---

## 4. Quantitative Production Summary

Production parameters: ``N = 4{,}096`` (``64 \times 64`` zero-strain commensurate triangular box; ``256\times`` smaller than Bernard & Krauth 2011), ``T^* = 1.0``, ``\Delta t = 0.004\,\tau``, `BAOABFast` (``\gamma = 1.0``), ``160{,}000`` equilibration + ``280{,}000`` production steps (``1{,}760\,\tau``) across ``\rho^* \in [0.898, 0.919]``, 8-block standard errors, and 40 GSD frames per density. The recorded ``\eta_6`` and ``\eta_G`` entries below are point estimates from the original production run (fresh runs of `analyze.jl` additionally report contiguous-block jackknife SEMs for ``\eta_6`` and ``\eta_G``).

| ``\rho^*`` | ``T^*`` | ``P^*`` (2D Virial) | ``\Gamma_{\mathrm{coll}}/(N\tau)`` | ``\lvert\Psi_6\rvert`` | ``\chi_6`` | ``f_{\mathrm{def}}`` | ``g_6(\text{long})`` | ``\eta_6`` | ``\eta_G`` | Regime (finite-size) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.8000 | 0.9988 | ``6.2545 \pm 0.0044`` | ``4.354 \pm 0.001`` | ``0.0223 \pm 0.0022`` | 0.80 | 0.3805 | ``-0.0002`` | 2.520 | 0.504 | Liquid |
| 0.8500 | 0.9964 | ``8.1702 \pm 0.0078`` | ``4.746 \pm 0.003`` | ``0.0338 \pm 0.0024`` | 1.18 | 0.3199 | ``-0.0010`` | 3.302 | 0.448 | Liquid |
| 0.8800 | 0.9986 | ``9.4962 \pm 0.0129`` | ``5.008 \pm 0.004`` | ``0.0770 \pm 0.0048`` | 4.55 | 0.2583 | 0.0066 | 2.010 | 0.618 | Liquid |
| 0.8920 | 0.9973 | ``9.9690 \pm 0.0054`` | ``5.162 \pm 0.003`` | ``0.1374 \pm 0.0107`` | 8.88 | 0.2150 | 0.0260 | 1.274 | 0.523 | Liquid |
| 0.8980 | 0.9991 | ``10.1200 \pm 0.0103`` | ``5.297 \pm 0.008`` | ``0.2349 \pm 0.0233`` | **29.68** | 0.1868 | 0.0675 | 0.810 | 0.671 | Coexistence |
| 0.9030 | 0.9988 | ``10.0930 \pm 0.0191`` | ``5.480 \pm 0.009`` | ``0.4476 \pm 0.0104`` | 10.30 | 0.1451 | 0.2015 | 0.249 | 0.954 | Coexistence |
| 0.9080 | 0.9985 | ``10.0779 \pm 0.0209`` | ``5.658 \pm 0.010`` | ``0.5713 \pm 0.0061`` | 5.39 | 0.1077 | 0.3358 | 0.077 | 0.959 | Coexistence |
| 0.9120 | 0.9986 | ``10.1351 \pm 0.0292`` | ``5.769 \pm 0.012`` | ``0.6176 \pm 0.0071`` | 4.03 | 0.0865 | 0.3839 | 0.051 | 0.911 | Coexistence |
| 0.9160 | 0.9985 | ``10.0404 \pm 0.0462`` | ``5.953 \pm 0.021`` | ``0.7018 \pm 0.0077`` | 2.66 | 0.0483 | 0.4943 | ``\le 0.01`` | 0.361 | Putative hexatic |
| 0.9190 | 0.9978 | ``10.0066 \pm 0.0157`` | ``6.057 \pm 0.006`` | ``0.7341 \pm 0.0023`` | 0.47 | 0.0296 | 0.5358 | ``\le 0.01`` | 0.237 | Hexatic / Solid |
| 0.9240 | 0.9986 | ``10.2281 \pm 0.0064`` | ``6.137 \pm 0.003`` | ``0.7509 \pm 0.0012`` | 0.18 | 0.0183 | 0.5642 | ``\le 0.01`` | 0.232 | Solid |
| 0.9350 | 0.9971 | ``10.8478 \pm 0.0100`` | ``6.251 \pm 0.003`` | ``0.7770 \pm 0.0016`` | 0.19 | 0.0120 | 0.6028 | ``\le 0.01`` | 0.176 | Solid |
| 0.9550 | 0.9979 | ``12.1408 \pm 0.0089`` | ``6.392 \pm 0.002`` | ``0.8164 \pm 0.0006`` | 0.10 | 0.0035 | 0.6666 | ``\le 0.01`` | 0.151 | Solid |

### Software, API & Topological-Identity Checks

| Software / Identity Check | Measured (ParticleDynamics v1.0.0) | Expected | Status |
|---|---|---|---|
| 2D Clausius virial identity ``\max\lvert P_{\mathrm{obs}} - (2K+W)/(2A)\rvert`` | ``1.09 \times 10^{-6}`` | ``\le 10^{-4}`` (algebraic 2D virial identity) | CHECK_OK |
| 2D Voronoi Euler identity ``V - E + F = 0`` (``\max\lvert\langle z\rangle - 6\rvert``) | `0.000000` | `0.0` (topological mesh sanity check on torus) | CHECK_OK |
| Custom 2D `InversePower12Potential` GPU force / energy parity | ``3.98 \times 10^{-15}`` / ``1.94 \times 10^{-16}`` | ``\le 10^{-12}`` (`Float64` vs. ``O(N^2)`` CPU ref) | CHECK_OK |

### Physical Validation & Finite-Size Diagnostics (``N = 4{,}096``)

| Physical Metric / Diagnostic | Measured (ParticleDynamics v1.0.0) | Reference / Context | Category |
|---|---|---|---|
| Canonical temperature accuracy ``\max\lvert T^* - 1.0\rvert`` | ``0.0036`` | ``\le 0.015`` (`BAOABFast`, ``\Delta t = 0.004``) | Validation (PASS) |
| `CSVR` (`Float64`, `hex_random_2d`) vs. `BAOABFast` (``\rho^* = 0.85``) | ``\lvert\Delta P^*\rvert = 0.0109 \pm 0.0101`` (``1.08\sigma``) | Consistent within ``< 2\sigma`` | Validation (PASS) |
| Coexistence liquid-quench vs. crystal start (``\rho^* = 0.903``) | ``\lvert\Delta P^*\rvert = 0.0210 \pm 0.0338`` (``0.62\sigma``) | Consistent within statistical uncertainty | Validation (PASS) |
| Coexistence EOS slope collapse ``(\partial P/\partial\rho)_{\mathrm{coex}}/(\partial P/\partial\rho)_{\mathrm{liq}}`` | ``-0.10 \pm 0.06`` (``-4.4 \pm 2.6`` vs. ``44.2 \pm 0.5``) | ``\le 0.25`` (coexistence plateau / flattening) | Validation (PASS) |
| Liquid order & correlation length (``\rho^* = 0.800``) | ``\lvert\Psi_6\rvert = 0.0223 \pm 0.0022``, ``\xi_6 = 1.69\,\sigma``, ``g_6 \to 0`` | ``\lvert\Psi_6\rvert < 0.12``, short ``\xi_6`` | Validation (PASS) |
| Solid order & positional decay (``\rho^* = 0.955``) | ``\lvert\Psi_6\rvert = 0.8164 \pm 0.0006``, ``g_6 = 0.667``, ``\eta_G = 0.151`` | ``\lvert\Psi_6\rvert > 0.72``, ``g_6 > 0.50``, ``\eta_G \le 1/3`` | Validation (PASS) |
| Custom ``r^{-12}`` order progression (``\rho^* = 0.85 \to 0.995 \to 1.10``) | ``\lvert\Psi_6\rvert = 0.044 \to 0.629 \to 0.832`` | Liquid ``\to`` Crossover (``\Gamma \approx 1.0``) ``\to`` Solid (Kapfer & Krauth 2015) | Validation (PASS) |
| Coexistence pressure profile ``\rho^* \in [0.898, 0.919]`` | ``10.12, 10.09, 10.08, 10.14, 10.04, 10.01`` | Flat/noisy plateau at ``N = 4{,}096``; extrema not a valid loop test | Diagnostic |
| Putative hexatic positional slope (``\rho^* = 0.916``) | ``\eta_G = 0.361`` (point est.; ``\eta_6 \le 0.01``) | Near KTHNY ``1/3`` without recorded SEM; finite-size ambiguous at ``N = 4{,}096`` | Diagnostic |

---

## 5. Running the Tutorial

```bash
# Quick GPU smoke verification (N = 576, 6 WCA densities + cross-checks + custom r^-12)
TUTORIAL_FAST=1 julia --project tutorials/T10_2d_melting_hexatic/run.jl
TUTORIAL_FAST=1 julia --project tutorials/T10_2d_melting_hexatic/analyze.jl

# Full production 2D melting sweep (N = 4,096, 13 WCA densities + cross-checks + custom r^-12)
julia --project tutorials/T10_2d_melting_hexatic/run.jl
julia --project tutorials/T10_2d_melting_hexatic/analyze.jl

# Regenerate 300-DPI documentation figures
python3 tutorials/T10_2d_melting_hexatic/plot.py
```

---

## References

1. É. P. Bernard & W. Krauth, *"Two-Step Melting in Two Dimensions: First-Order Liquid-Hexatic Transition,"* *Phys. Rev. Lett.* **107**, 155704 (2011).
2. S. C. Kapfer & W. Krauth, *"Two-Dimensional Melting: From Liquid-Hexatic Coexistence to Continuous Transitions,"* *Phys. Rev. Lett.* **114**, 035702 (2015).
3. S. S. Khali, D. Chakraborty & D. Chaudhuri, *"Two-step melting of the Weeks–Chandler–Anderson system in two dimensions,"* *Soft Matter* **17**, 3473–3485 (2021).
4. B. I. Halperin & D. R. Nelson, *"Theory of Two-Dimensional Melting,"* *Phys. Rev. Lett.* **41**, 121–124 (1978); A. P. Young, *Phys. Rev. B* **19**, 1855–1866 (1979).
