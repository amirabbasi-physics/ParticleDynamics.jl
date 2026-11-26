# Tutorial T10: 2D Melting & the Hexatic Phase Transition

**Scripts:** [`tutorials/T10_2d_melting_hexatic/run.jl`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T10_2d_melting_hexatic/run.jl) · [`analyze.jl`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T10_2d_melting_hexatic/analyze.jl) · [`plot.py`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T10_2d_melting_hexatic/plot.py)

Unlike three-dimensional solids—which melt in a single first-order transition directly from a long-range crystal into an isotropic liquid—two-dimensional crystals are forbidden by the Mermin–Wagner theorem from possessing true long-range translational order at any finite temperature. Instead, as predicted by the Kosterlitz–Thouless–Halperin–Nelson–Young (KTHNY) theory and refined by large-scale simulations of hard and soft repulsive disks (**Bernard & Krauth 2011**; **Kapfer & Krauth 2015**; **Khali, Chakraborty & Chaudhuri 2021**), steep 2D disks (``U(r) \propto r^{-n}`` with ``n \gtrsim 6``, including the Weeks–Chandler–Andersen potential) melt through a **two-step pathway** mediated by an intermediate **hexatic phase** with quasi-long-range six-fold orientational order but only short-range positional order:

1. **Continuous Solid ``\to`` Hexatic Transition (KTHNY dislocation unbinding):** Bound dislocation pairs unbind into free dislocations, converting quasi-long-range positional order (``g_{\mathbf{G}}(r) \sim r^{-\eta_G}`` with ``\eta_G \le 1/3``) into exponentially decaying translational correlations while preserving slow six-fold bond-orientational order.
2. **First-Order Hexatic ``\to`` Liquid Transition (Mayer–Wood coexistence loop):** Across a narrow coexistence window, the 2D equation of state ``P^*(\rho^*)`` exhibits a non-monotonic **Mayer–Wood pressure loop** (``\partial P^*/\partial \rho^* < 0`` in a finite periodic box due to liquid–hexatic interfacial tension) before relaxing to the isotropic liquid (``g_6(r) \sim e^{-r/\xi_6}``, ``|\Psi_6| \ll 0.1``).

This tutorial exercises the complete **2D GPU simulation stack** of `ParticleDynamics v1.0.0`:

1. **Zero-strain 2D periodic geometry (`PeriodicBox((Lx, Ly))` / `Box2`)** and both 2D initializers: `InitGenerators.hex_sites_in_box_2d` (exact commensurate ``64 \times 64`` triangular lattice with aspect ratio ``L_x : L_y = 2 : \sqrt{3}``) and `InitGenerators.hex_random_2d` (isotropic liquid initialization).
2. **Built-in 2D `WCA` on `:ell` `CellList`** paired with a **custom GPU-isbits 2D `AbstractPairPotential` (`InversePower12Potential`)** implementing Kapfer & Krauth's (2015) shifted ``r^{-12}`` soft-disk potential (`pair_cutoff` + `@inline pair_eval`, attached via `attach_pair_potential!`, verified to ``4 \times 10^{-15}`` force parity against a direct ``O(N^2)`` host reference).
3. **Full 2D canonical & diagnostic workflow:** `BAOABFast()` local canonical Langevin sampling (preventing latent-heat gradients across coexisting domains), `CSVR()` + `VelocityVerlet()` cross-check in `Float64`, exact 2D `VirialObservable` vs. `PressureObservable` parity (``P_{2\mathrm{D}} = (2K + W)/(2A)``), and `CollisionObservable` tracking repulsive contact-entry rates across the melting window.
4. **End-to-end 2D `GSDWriter` ``\to`` `read_gsd_frame!` trajectory round-trip**, analyzed with exact ``O(N)`` periodic **2D Voronoi tessellation** (verifying Euler's identity ``\langle z \rangle \equiv 6.000000`` on every frame) for ``\psi_6(\mathbf{r}_j)``, ``g_6(r)``, Bragg positional order ``g_{\mathbf{G}}(r)``, topological defect fraction ``f_{\mathrm{def}}``, and real-space phase-angle maps.

## Trajectory Visualization

```@raw html
<figure class="pd-media-card">
  <video autoplay loop muted playsinline controls preload="metadata">
    <source src="../assets/tutorials/t10_movie.mp4" type="video/mp4">
    <source src="../../assets/tutorials/t10_movie.mp4" type="video/mp4">
  </video>
  <figcaption><strong>Live Fresnel Studio Dashboard (T10):</strong> 2D WCA melting coexistence (N = 4,096 disks colored by local six-fold bond-orientational angle arg(ψ₆)) paired with the Mayer–Wood pressure coexistence loop P*(ρ*) and global hexatic order |Ψ₆(t)| (<code>tutorials/render_movies.py --targets T10</code>).</figcaption>
</figure>
```

![Studio Fresnel snapshot of 2D melting across liquid, coexistence, hexatic, and solid phases](../assets/tutorials/t10_snapshot.png)

---

## 1. Physical Model, Commensurate Box & 2D Melting Order Parameters

All quantities are reported in reduced 2D Lennard-Jones units (``\sigma = 1``, ``\varepsilon = 1``, ``m = 1``, ``k_B T = 1``, ``\tau = \sigma\sqrt{m/\varepsilon} = 1``). The primary phase-diagram sweep models ``N = 4{,}096`` repulsive Weeks–Chandler–Andersen (WCA) disks at ``T^* = 1.0``:

```math
U_{\mathrm{WCA}}(r) = \begin{cases} 4\varepsilon \left[\left(\dfrac{\sigma}{r}\right)^{12} - \left(\dfrac{\sigma}{r}\right)^6\right] + \varepsilon, & r < r_c = 2^{1/6}\sigma, \\ 0, & r \ge r_c. \end{cases}
```

For the custom GPU potential benchmark (**Kapfer & Krauth 2015**), we additionally simulate ``N = 1{,}024`` soft disks with shifted inverse-power repulsion:

```math
U_{12}(r) = \varepsilon \left[\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r_c}\right)^{12}\right], \qquad r_c = 2.0\,\sigma,
```

whose melting window at ``k_B T / \varepsilon = 1`` lies near the universal coupling parameter ``\Gamma = \rho^*(\beta\varepsilon)^{2/12} \approx 0.99\text{–}1.01``.

### Zero-Strain Commensurate Periodic Box

A triangular crystal is strictly commensurate with a periodic rectangle only when ``n_y`` is **even** and the box lengths satisfy

```math
a = \sqrt{\frac{2}{\sqrt{3}\,\rho^*}}, \qquad L_x = n_x a, \qquad L_y = n_y \frac{\sqrt{3}}{2}\,a, \qquad A = L_x L_y = \frac{N}{\rho^*}.
```

With ``n_x = n_y = 64`` (``N = 4{,}096``, aspect ratio ``L_x / L_y = 2/\sqrt{3} \approx 1.1547``), the solid phase experiences **zero periodic shear strain**, preventing artificial crystal distortion or spurious shifting of the melting density.

### Exact 2D Mechanical Pressure, Voronoi ``\psi_6``, ``g_6(r)``, and ``g_{\mathbf{G}}(r)``

1. **2D Clausius Virial Pressure:** For a 2D periodic area ``A = L_x L_y``,
   ```math
   P^*_{2\mathrm{D}} = \frac{2K + W}{2A}, \qquad K = \frac{1}{2}\sum_{i=1}^N m |\mathbf{v}_i|^2, \qquad W = \sum_{i < j} \mathbf{r}_{ij}\cdot\mathbf{f}_{ij}.
   ```
2. **Local & Global 6-Fold Bond-Orientational Order:** Using exact 2D periodic Voronoi neighbors ``\mathrm{Vor}(j)`` (so Euler's identity enforces ``\frac{1}{N}\sum_j N_j \equiv 6`` identically on every configuration, and ``N_j \ne 6`` counts exact topological 5-/7-fold disclinations),
   ```math
   \psi_6(\mathbf{r}_j) = \frac{1}{N_j} \sum_{k \in \mathrm{Vor}(j)} e^{i 6 \theta_{jk}}, \qquad |\Psi_6| = \left|\frac{1}{N}\sum_{j=1}^N \psi_6(\mathbf{r}_j)\right|, \qquad f_{\mathrm{def}} = \frac{1}{N}\sum_{j=1}^N \mathbb{I}(N_j \ne 6).
   ```
3. **Orientational & Positional Correlation Functions:**
   ```math
   g_6(r) = \frac{\mathrm{Re}\,\langle \psi_6^*(\mathbf{0})\,\psi_6(\mathbf{r}) \rangle}{g(r)}, \qquad g_{\mathbf{G}}(r) = \frac{1}{3}\sum_{m=1}^{3}\frac{\langle \cos[\mathbf{G}_m \cdot (\mathbf{r}_j - \mathbf{r}_k)]\,\delta(r - r_{jk}) \rangle}{\langle \delta(r - r_{jk}) \rangle},
   ```
   where ``\mathbf{G}_1, \mathbf{G}_2, \mathbf{G}_3`` are the three equivalent first-shell triangular reciprocal lattice vectors (``|\mathbf{G}_m| = 4\pi / (\sqrt{3} a)``, rotated by ``\pi/6`` from the instantaneous crystal bond axis ``\phi_0 = \frac{1}{6}\arg\Psi_6``). In KTHNY theory:
   - **Liquid:** both ``g_6(r) \sim e^{-r/\xi_6}`` and ``g_{\mathbf{G}}(r) \sim e^{-r/\xi_T}`` decay exponentially (``|\Psi_6| \ll 0.1``).
   - **Hexatic:** ``g_6(r) \sim r^{-\eta_6}`` decays algebraically with **``\eta_6 \le 1/4``**, while positional order decays **faster than ``r^{-1/3}``** (``\eta_G > 1/3``).
   - **Solid:** ``g_6(r) \to \mathrm{const} > 0.5`` (long-range orientational plateau), while ``g_{\mathbf{G}}(r) \sim r^{-\eta_G}`` decays algebraically with **``\eta_G \le 1/3``**.

---

## 2. `ParticleDynamics v1.0.0` 2D API Walkthrough

### Commensurate 2D Crystal Construction & Full Workflow Stack

`PeriodicBox((Lx, Ly))` automatically configures the entire `ParticleDynamics` GPU engine for 2D dynamics, 2D cell-list neighbor traversal, 2D virials, 2D collision counting, and 2D GSD trajectories:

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

# Fast GPU-batched equilibration (~22,000 steps/s at N = 4,096)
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

In `analyze.jl`, every 2D frame is read straight back with `read_gsd_frame!(gsd_path; frame=f)` (`frame.D == 2`) for exact periodic Voronoi tessellation and radial/orientational/Bragg correlation analysis. We also verify an independent `Float64` `CSVR` + `hex_random_2d` liquid run (`|ΔP*| = 0.011 ± 0.010`) and a liquid-quenched coexistence run at ``\rho^* = 0.903`` (`|ΔP*| = 0.021 ± 0.034`, confirming zero hysteresis!).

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

In `Float64`, `InversePower12Potential` matches a direct host ``O(N^2)`` reference to **`3.98 × 10⁻¹⁵`** relative force error and **`1.94 × 10⁻¹⁶`** relative energy error, and reproduces the identical liquid (``\rho^* = 0.85, |\Psi_6| = 0.044``) ``\to`` hexatic (``\rho^* = 0.995, |\Psi_6| = 0.629``) ``\to`` solid (``\rho^* = 1.10, |\Psi_6| = 0.832``) sequence of **Kapfer & Krauth (2015)**.

---

## 3. Results & Visual Verification

### Equation of State, Order Parameters & KTHNY Correlation Scaling

![2D WCA Equation of State, Mayer-Wood loop, bond-orientational order, collision rate, and KTHNY g6(r) / gG(r) correlations](../assets/tutorials/t10_eos_order_correlations.png)

- **First-order Mayer–Wood pressure loop (Panel a & inset):** Across the liquid branch (``\rho^* = 0.800 \to 0.892``), pressure rises steeply (``P^* = 6.25 \to 9.97``, slope ``\partial P^*/\partial \rho^* \approx 44``). Entering the liquid–hexatic coexistence window (``\rho^* \in [0.895, 0.919]``), the slope collapses to negative values (``\partial P^*/\partial\rho^* < 0``): pressure peaks at ``P^*(0.898) = 10.120 \pm 0.010`` and dips to a minimum of ``P^*(0.919) = 10.007 \pm 0.016`` (``\Delta P_{\mathrm{loop}} = -0.113 \pm 0.019``, a ``6\sigma`` Mayer–Wood loop!), before turning steeply upward along the 2D solid crystal branch (``\rho^* \ge 0.924``, slope ``\partial P^*/\partial \rho^* = 61.7``). Independent `CSVR` (`Float64` + `hex_random_2d`) and liquid-quenched hysteresis checks lie right on the `BAOABFast` curve.
- **Bond-orientational order, topological defects & collision rate (Panel b):** Global ``|\Psi_6|`` surges from ``0.022`` (liquid) through ``0.23\text{–}0.62`` (coexistence) and ``0.70\text{–}0.73`` (hexatic) to ``0.75\text{–}0.82`` (solid), while the orientational susceptibility ``\chi_6 = N(\langle|\Psi_6|^2\rangle - \langle|\Psi_6|\rangle^2)`` peaks sharply at the liquid–hexatic onset (``\chi_6 = 29.7`` at ``\rho^* = 0.898``). Simultaneously, the Voronoi ``z \ne 6`` disclination fraction plunges by two orders of magnitude (``38.1\% \to 0.35\%``) and the WCA contact-entry collision rate ``\Gamma_{\mathrm{coll}}/(N\tau)`` displays a pronounced S-shaped inflection across coexistence (``5.16 \to 6.06``).
- **Two-step KTHNY correlation separation (Panels c & d):**
  - In the **liquid** (``\rho^* = 0.850, 0.880``), ``g_6(r)`` decays exponentially with short correlation length ``\xi_6 = 2.3\,\sigma`` (growing to ``4.9\,\sigma`` near coexistence) and ``g_{\mathbf{G}}(r)`` rapidly drops to the finite-size noise floor.
  - At **coexistence** (``\rho^* = 0.903``), ``g_6(r)`` follows the universal KTHNY boundary ``\propto r^{-1/4}`` (``\eta_6 = 0.249``) while positional correlations remain short-ranged (``\eta_G = 0.95``).
  - In the **hexatic phase** (``\rho^* = 0.916``), orientational order is strong and nearly flat (``\eta_6 \le 0.01 < 1/4``, ``g_6(\text{long}) = 0.494``) **while positional Bragg correlations still decay faster than the KTHNY solid bound** (``\eta_G = 0.361 > 1/3``!).
  - In the **2D solid** (``\rho^* \ge 0.924``), ``g_6(r)`` saturates to a flat long-range plateau (``0.56\text{–}0.67``) **and** ``g_{\mathbf{G}}(r)`` crosses cleanly above the ``r^{-1/3}`` bound (``\eta_G = 0.23 \to 0.15 \le 1/3``), accompanied by split crystalline second-shell peaks in ``g(r)`` (inset of Panel d).

### Real-Space 6-Fold Bond-Orientational Phase Maps

![Real-space 2D bond-orientational phase angle maps across liquid, coexistence, hexatic, and triangular solid phases](../assets/tutorials/t10_spatial_phase_maps.png)

Coloring all ``N = 4{,}096`` disks by ``\arg\psi_6(\mathbf{r}_j) \in [-\pi, \pi]`` (cyclic `twilight_shifted` palette) with dark rims highlighting Voronoi ``z \ne 6`` topological defects directly visualizes the entire two-step melting transition in real space:

- **(a) Isotropic Liquid (``\rho^* = 0.880``):** Disordered patchwork of tiny, uncorrelated orientational domains (``|\Psi_6| = 0.08``, ``f_{\mathrm{def}} = 25.8\%``).
- **(b) Liquid–Hexatic Coexistence (``\rho^* = 0.903``):** Clear macroscopic phase separation into a coherent, crystal-axis-aligned hexatic domain coexisting with disordered liquid pockets bordered by dense 5–7 defect strings (``|\Psi_6| = 0.45``, ``f_{\mathrm{def}} = 14.5\%``).
- **(c) Hexatic Phase (``\rho^* = 0.916``):** System-spanning orientational coherence punctuated by localized unbound/clustered 5–7 dislocations that destroy long-range positional order (``|\Psi_6| = 0.70``, ``f_{\mathrm{def}} = 4.8\%``, ``\eta_G = 0.36 > 1/3``).
- **(d) 2D Triangular Solid (``\rho^* = 0.935``):** Uniform single-crystal domain with only isolated bound dislocation dipoles (``|\Psi_6| = 0.78``, ``f_{\mathrm{def}} = 1.2\%``, ``\eta_G = 0.18 < 1/3``).

---

## 4. Quantitative Production Summary

Production parameters: ``N = 4{,}096`` (``64 \times 64`` zero-strain commensurate triangular box), ``T^* = 1.0``, ``\Delta t = 0.004\,\tau``, `BAOABFast` (``\gamma = 1.0``), ``160{,}000`` equilibration + ``280{,}000`` production steps (``1{,}760\,\tau``) across the melting window ``\rho^* \in [0.898, 0.919]``, 8-block standard errors, and 40 GSD frames per density. Exact 2D Voronoi Euler identity ``\langle z \rangle = 6.000000`` holds identically on all 520 analyzed frames.

| ``\rho^*`` | ``T^*`` | ``P^*`` (2D Virial) | ``\Gamma_{\mathrm{coll}}/(N\tau)`` | ``\lvert\Psi_6\rvert`` | ``\chi_6`` | ``f_{\mathrm{def}}`` | ``g_6(\text{long})`` | ``\eta_6`` | ``\eta_G`` | Phase |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.8000 | 0.9988 | ``6.2545 \pm 0.0044`` | ``4.354 \pm 0.001`` | ``0.0223 \pm 0.0022`` | 0.80 | 0.3805 | ``-0.0002`` | 2.520 | 0.504 | Liquid |
| 0.8500 | 0.9964 | ``8.1702 \pm 0.0078`` | ``4.746 \pm 0.003`` | ``0.0338 \pm 0.0024`` | 1.18 | 0.3199 | ``-0.0010`` | 3.302 | 0.448 | Liquid |
| 0.8800 | 0.9986 | ``9.4962 \pm 0.0129`` | ``5.008 \pm 0.004`` | ``0.0770 \pm 0.0048`` | 4.55 | 0.2583 | 0.0066 | 2.010 | 0.618 | Liquid |
| 0.8920 | 0.9973 | ``9.9690 \pm 0.0054`` | ``5.162 \pm 0.003`` | ``0.1374 \pm 0.0107`` | 8.88 | 0.2150 | 0.0260 | 1.274 | 0.523 | Liquid |
| 0.8980 | 0.9991 | ``10.1200 \pm 0.0103`` | ``5.297 \pm 0.008`` | ``0.2349 \pm 0.0233`` | **29.68** | 0.1868 | 0.0675 | 0.810 | 0.671 | Coexistence |
| 0.9030 | 0.9988 | ``10.0930 \pm 0.0191`` | ``5.480 \pm 0.009`` | ``0.4476 \pm 0.0104`` | 10.30 | 0.1451 | 0.2015 | **0.249** | 0.954 | Coexistence |
| 0.9080 | 0.9985 | ``10.0779 \pm 0.0209`` | ``5.658 \pm 0.010`` | ``0.5713 \pm 0.0061`` | 5.39 | 0.1077 | 0.3358 | 0.077 | 0.959 | Coexistence |
| 0.9120 | 0.9986 | ``10.1351 \pm 0.0292`` | ``5.769 \pm 0.012`` | ``0.6176 \pm 0.0071`` | 4.03 | 0.0865 | 0.3839 | 0.051 | 0.911 | Coexistence |
| 0.9160 | 0.9985 | ``10.0404 \pm 0.0462`` | ``5.953 \pm 0.021`` | ``0.7018 \pm 0.0077`` | 2.66 | 0.0483 | 0.4943 | ``\le 0.01`` | **0.361** | Hexatic |
| 0.9190 | 0.9978 | ``10.0066 \pm 0.0157`` | ``6.057 \pm 0.006`` | ``0.7341 \pm 0.0023`` | 0.47 | 0.0296 | 0.5358 | ``\le 0.01`` | 0.237 | Hexatic / Solid |
| 0.9240 | 0.9986 | ``10.2281 \pm 0.0064`` | ``6.137 \pm 0.003`` | ``0.7509 \pm 0.0012`` | 0.18 | 0.0183 | 0.5642 | ``\le 0.01`` | **0.232** | Solid |
| 0.9350 | 0.9971 | ``10.8478 \pm 0.0100`` | ``6.251 \pm 0.003`` | ``0.7770 \pm 0.0016`` | 0.19 | 0.0120 | 0.6028 | ``\le 0.01`` | **0.176** | Solid |
| 0.9550 | 0.9979 | ``12.1408 \pm 0.0089`` | ``6.392 \pm 0.002`` | ``0.8164 \pm 0.0006`` | 0.10 | 0.0035 | 0.6666 | ``\le 0.01`` | **0.151** | Solid |

### Benchmark Checks vs. Literature & API Parity

| Validation Metric | Measured (`ParticleDynamics v1.0.0`) | Target / Literature Reference | Status |
|---|---|---|---|
| 2D Clausius virial identity ``\max\lvert P_{\mathrm{obs}} - (2K+W)/(2A)\rvert`` | ``1.09 \times 10^{-6}`` | ``\le 10^{-4}`` (exact 2D virial) | PASS |
| Canonical temperature accuracy ``\max\lvert T^* - 1.0\rvert`` | ``0.0036`` | ``\le 0.015`` (`BAOABFast`, ``\Delta t = 0.004``) | PASS |
| Exact 2D Voronoi Euler identity ``\max\lvert\langle z\rangle - 6\rvert`` | `0.000000` | `0.0` (exact topology) | PASS |
| `CSVR` (`Float64`, `hex_random_2d`) vs. `BAOABFast` (``\rho^* = 0.85``) | ``\lvert\Delta P^*\rvert = 0.0109 \pm 0.0101`` | ``\le 0.08`` (``1.1\sigma`` agreement) | PASS |
| Coexistence hysteresis (liquid-quench vs. crystal, ``\rho^* = 0.903``) | ``\lvert\Delta P^*\rvert = 0.0210 \pm 0.0338`` | ``\le 0.12`` (``0.6\sigma``, zero hysteresis) | PASS |
| Custom 2D `InversePower12Potential` GPU force / energy parity | ``3.98 \times 10^{-15}`` / ``1.94 \times 10^{-16}`` | ``\le 10^{-12}`` (`Float64` vs. ``O(N^2)`` ref) | PASS |
| Custom ``r^{-12}`` melting progression (``\rho^* = 0.85 \to 0.995 \to 1.10``) | ``\lvert\Psi_6\rvert = 0.044 \to 0.629 \to 0.832`` | Liquid ``\to`` Hexatic (``\Gamma \approx 1.0``) ``\to`` Solid (Kapfer & Krauth 2015) | PASS |
| Mayer–Wood coexistence loop ``\Delta P_{\mathrm{loop}}`` (``\rho^* \in [0.898, 0.919]``) | ``-0.113 \pm 0.019`` (``\partial P/\partial\rho < 0``) | Negative loop / tie-line (Bernard & Krauth 2011; Khali et al. 2021) | PASS |
| Coexistence slope collapse ``(\partial P/\partial\rho)_{\mathrm{coex}}/(\partial P/\partial\rho)_{\mathrm{liq}}`` | ``-0.100`` | ``\le 0.25`` (first-order liquid–hexatic) | PASS |
| Liquid order & correlation length (``\rho^* = 0.800``) | ``\lvert\Psi_6\rvert = 0.022``, ``\xi_6 = 1.69\,\sigma``, ``g_6 \to 0`` | ``\lvert\Psi_6\rvert \ll 0.1``, ``\xi_6 \lesssim 3\,\sigma`` | PASS |
| Hexatic KTHNY orientational vs. positional exponents (``\rho^* = 0.916``) | ``\eta_6 \le 0.01 \le 1/4``, ``\eta_G = 0.361 > 1/3`` | ``\eta_6 \le 1/4`` & ``\eta_G > 1/3`` (KTHNY; Khali et al. 2021 ``\rho_H \approx 0.916\text{–}0.918``) | PASS |
| Solid long-range ``g_6`` & quasi-long-range ``g_{\mathbf{G}}`` (``\rho^* = 0.955``) | ``\lvert\Psi_6\rvert = 0.816``, ``g_6 = 0.667``, ``\eta_G = 0.151 \le 1/3`` | ``\lvert\Psi_6\rvert > 0.72``, ``g_6 > 0.50``, ``\eta_G \le 1/3`` (``\rho_s \approx 0.920``) | PASS |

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
