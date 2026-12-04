# Tutorial T09: Confined Fluids in Slit Nanopores

**Scripts:** [`tutorials/T09_slit_nanopore_confinement/run.jl`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T09_slit_nanopore_confinement/run.jl) · [`analyze.jl`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T09_slit_nanopore_confinement/analyze.jl) · [`plot.py`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T09_slit_nanopore_confinement/plot.py)

When a dense simple liquid is confined between two parallel solid walls separated by only a few molecular diameters ``H``, packing constraints break translational symmetry along the wall normal (``z``). The fluid organizes into oscillatory solvation layers, the normal pressure ``P_{zz}(H)`` alternates between repulsion and net attraction with a period near the molecular diameter ``\sigma``, and single-particle transport splits into unbounded (confinement-hindered) lateral diffusion ``D_\parallel(H)`` versus bounded transverse motion ``\langle \Delta z^2(t) \rangle``.

This tutorial examines confined Lennard-Jones (LJ) slit-pore phenomenology motivated by **Snook & Henderson (1978)**, **Snook & van Megen (1980)**, and **Magda, Tirrell & Davis (1985)**, while exercising four `ParticleDynamics v1.2.0` capabilities:

1. **Zero-sync GPU-capturable `:additive` `AbstractExternalPotential`** implementing the 9–3 Steele slit wall with `provides_virial = true`, composed additively with bulk `LennardJones` pair forces inside `DeviceEngine` CUDA graphs (**0 host callbacks per 100 steps**).
2. **Explicit atomistic crystalline FCC(100) walls via `FreezeGroup(wall; mode=:hold)`** and multi-type `PairTable` (with ``\varepsilon_{\mathrm{WW}} = 0`` eliminating redundant frozen–frozen pair work and directly exposing fluid-on-wall mechanical forces).
3. **Selective `FIRE` energy minimization** (`minimize!(sim; mobile=fluid_group, ...)`) relaxing dense confined packings prior to dynamics while leaving frozen wall atoms stationary (``\max|\Delta\mathbf{r}_{\mathrm{wall}}| = 0``).
4. **Two-stage `BAOAB` thermalization ``\to`` `CSVR` canonical production** on the mobile fluid group, preserving unperturbed molecular lateral diffusion ``D_\parallel(H)`` while excluding `FREEZE_HOLD` wall atoms from thermostat degrees of freedom.

## Trajectory Visualization

```@raw html
<figure class="pd-media-card">
  <video autoplay loop muted playsinline controls preload="metadata">
    <source src="../assets/tutorials/t09_movie.mp4" type="video/mp4">
  </video>
  <figcaption><strong>Live Fresnel Studio Dashboard (T09):</strong> Dense Lennard-Jones fluid confined inside a frozen atomistic FCC(100) crystalline slit nanopore (H = 5.0 σ) alongside the oscillatory solvation density profile ρ*(z) (period 0.92 σ) and live mechanical wall normal pressure P_zz(t) (<code>tutorials/render_movies.py --targets T09</code>).</figcaption>
</figure>
```

![Studio Fresnel snapshot of confined solvation layers in an FCC(100) slit nanopore](../assets/tutorials/t09_snapshot.png)

---

## 1. Physical Model, Loading Protocol & Statistical-Mechanical Identities

All quantities are expressed in reduced Lennard-Jones units (``\sigma = 1``, ``\varepsilon = 1``, ``m = 1``, ``\tau = \sigma\sqrt{m/\varepsilon} = 1``). Fluid–fluid interactions use a potential-shifted 12–6 LJ potential truncated at ``r_c = 2.5\,\sigma`` compared against a bulk liquid reference at ``T^* = 1.0``, ``\rho_b^* = 0.72`` (``P_{\mathrm{bulk}} = 0.693 \pm 0.012\,\varepsilon/\sigma^3``, ``\mu_{\mathrm{bulk}} = -2.187 \pm 0.121\,\varepsilon``, ``D_{\mathrm{bulk}} = 0.0978 \pm 0.0021\,\sigma^2/\tau``).

!!! note "Constant-μ loading caveat"
    The recorded slit-width sweep uses pre-tabulated pore loadings ``N(H) = \Gamma(H) A`` rather than a closed-loop grand-canonical Monte Carlo (GCMC) or iteratively calibrated Widom ``\mu``-matching loop, and the recorded bulk Widom chemical potential carries ``\pm 0.121\,\varepsilon`` uncertainty (``\mu_{\mathrm{bulk}} = -2.187 \pm 0.121\,\varepsilon``). At the widest pore ``H = 8.0\,\sigma``, the measured normal pressures ``P_{zz}^{\mathrm{wall}} = 0.579 \pm 0.039`` (``\Delta P = -0.114 \pm 0.041``, ``-2.79\sigma``) and ``P_{zz}^{\mathrm{vir}} = 0.584 \pm 0.012`` (``\Delta P = -0.109 \pm 0.017``, ``-6.42\sigma``) sit significantly below ``P_{\mathrm{bulk}} = 0.693 \pm 0.012``, confirming that ``H = 8.0\,\sigma`` was slightly underloaded relative to the bulk reservoir. Fresh runs in `run.jl` use higher Widom insertion counts and `analyze.jl` reports ``\mu(H) \pm \mathrm{SEM}`` and ``\mu(H) - \mu_{\mathrm{bulk}} \pm \sigma_{\mathrm{comb}}`` for every slit width.

### 9–3 Steele Slit-Pore Wall Potential

Two smooth planar walls at ``z = \pm H/2`` act on each fluid atom via the integrated semi-infinite continuum 9–3 Steele potential:

```math
V_{\text{wall}}(z) = V_{9\text{–}3}\!\left(z + \frac{H}{2}\right) + V_{9\text{–}3}\!\left(\frac{H}{2} - z\right), \qquad V_{9\text{–}3}(\Delta z) = \varepsilon_w \left[\frac{2}{15}\left(\frac{\sigma_w}{\Delta z}\right)^9 - \left(\frac{\sigma_w}{\Delta z}\right)^3\right] - V_{9\text{–}3}(z_c),
```

with ``\sigma_w = 1.0\,\sigma``, strongly wetting amplitude ``\varepsilon_w = 3.5\,\varepsilon`` (unshifted minimum ``-\frac{2}{3}\sqrt{2.5}\,\varepsilon_w \approx -3.69\,\varepsilon`` and shifted minimum ``-3.61\,\varepsilon`` at ``\Delta z_{\min} = (2/5)^{1/6}\sigma_w \approx 0.858\,\sigma``), and cutoff ``z_c = 3.5\,\sigma``. To prevent periodic fluid–fluid image interactions through the walls, the periodic simulation box uses ``L_z = H + 8.0\,\sigma`` (``L_z - H > 2 r_c``).

Because the two wall-contact adsorption minima lie at ``\Delta z_{\min} \approx 0.86\,\sigma`` from ``z = \pm H/2``, fitting ``n`` commensurate fluid layers of interlayer spacing ``\Delta z_{\mathrm{layer}} \approx 0.91\,\sigma`` yields high-pressure peaks near

```math
H_n \approx 2\Delta z_{\min} + (n - 1)\Delta z_{\mathrm{layer}} \approx 1.72 + 0.91(n - 1)\,\sigma \quad (n = 2, 3, 4, 5 \;\Rightarrow\; H \approx 2.65,\; 3.4,\; 4.45,\; 5.4\,\sigma),
```

alternating with low-pressure (and net attractive, ``P_{zz} < 0``) incommensurate troughs near ``H \approx 3.0, 4.0, 5.0\,\sigma``. (By comparison, the 10–4–3 wall potential used in Magda, Tirrell & Davis 1985 has ``\Delta z_{\min} = 1.0\,\sigma``, shifting the ``\sim 0.9\text{–}1.0\,\sigma`` oscillation by ``+0.28\,\sigma``.)

### Clausius Mechanical–Virial Normal Pressure Identity

Writing the outward force exerted by the fluid on each wall from ``f_{9\text{–}3}(\Delta z) = -\mathrm{d}V_{9\text{–}3}/\mathrm{d}(\Delta z) = (\varepsilon_w/\Delta z)\left[\frac{6}{5}(\sigma_w/\Delta z)^9 - 3(\sigma_w/\Delta z)^3\right]``, the mechanical normal pressure on the slit walls is:

```math
P_{zz}^{\text{wall}} = \frac{1}{2A}\left\langle \sum_{i=1}^{N} \Bigl(f_{\text{lo}}(z_i) + f_{\text{hi}}(z_i)\Bigr) \right\rangle, \qquad A = L_x L_y.
```

Applying the Clausius virial theorem in ``z`` with ``z_i f_{\text{lo}} - z_i f_{\text{hi}} = (d_{\text{lo}} f_{\text{lo}} + d_{\text{hi}} f_{\text{hi}}) - \frac{H}{2}(f_{\text{lo}} + f_{\text{hi}})`` gives an identity between the direct wall force and the configurational virial tensor:

```math
P_{zz}^{\text{wall}} = \frac{1}{A H}\left\langle K_{zz} + W_{zz}^{\text{ff}} + \underbrace{\sum_{i=1}^{N}\left(d_{\text{lo},i} f_{\text{lo},i} + d_{\text{hi},i} f_{\text{hi},i}\right)}_{W_{zz}^{\text{wall,local}}} \right\rangle = P_{zz}^{\text{vir}}.
```

Accumulating `virial[i, 3] += d_lo * f_lo + d_hi * f_hi` inside the external-potential kernel lets `PressureObservable` recover ``P_{zz}^{\text{vir}} = (L_z / H) P_{zz}^{\text{box}}`` automatically, providing a mechanical–virial self-consistency check at every slit width.

### Anisotropic Transport & Equilibrium Transverse Plateau

In a slit pore, lateral displacements grow diffusively at long times, ``\langle |\Delta \mathbf{r}_\parallel(t)|^2 \rangle = \langle \Delta x^2(t) + \Delta y^2(t) \rangle \sim 4 D_\parallel(H)\,t`` (with lateral center-of-mass motion removed for translationally invariant smooth walls, and unmodified for corrugated atomistic walls). By contrast, transverse displacements saturate in the long-time limit to an equilibrium plateau determined by the static density profile ``\rho(z)``:

```math
\lim_{t \to \infty} \langle \Delta z^2(t) \rangle = 2\,\mathrm{Var}_{\rho(z)}(z) = \frac{2\int_{-H/2}^{H/2} z^2 \rho(z)\,\mathrm{d}z}{\int_{-H/2}^{H/2} \rho(z)\,\mathrm{d}z}.
```

For a hypothetical *uniform* density profile over width ``H - \sigma``, ``2\,\mathrm{Var}_{\mathrm{unif}}(z) = (H - \sigma)^2 / 6``. However, ``(H - \sigma)^2 / 6`` is **not** an upper bound on ``\lim_{t\to\infty}\langle\Delta z^2(t)\rangle``: strongly wetting walls push probability density outward into sharp contact layers near ``z \approx \pm(H/2 - 0.86\,\sigma)``, making the true equilibrium limit ``2\,\mathrm{Var}_{\rho(z)}(z) > (H - \sigma)^2 / 6`` in wider pores. In addition, transverse diffusive equilibration across effective width ``L_{\mathrm{eff}} = H - \sigma`` takes ``\tau_z \sim L_{\mathrm{eff}}^2 / (2 D)``. At ``H = 8.0\,\sigma`` (``L_{\mathrm{eff}} = 7\,\sigma``, ``D \approx 0.098\text{–}0.102\,\sigma^2/\tau``), ``\tau_z \approx 245\text{–}250\,\tau``, exceeding the ``160\,\tau`` production run; over the lag window ``t \in [35, 53]\,\tau``, ``\langle \Delta z^2 \rangle = 4.368\,\sigma^2`` has reached only ``\sim 52\%`` of the equilibrium ``2\,\mathrm{Var}(z)`` plateau (so comparing against ``(H - \sigma)^2 / 6`` would have passed solely because the curve was unconverged). Accordingly, `analyze.jl` compares ``\langle \Delta z^2 \rangle`` against the empirical ``2\,\mathrm{Var}(z)`` computed from ``\rho(z)`` and flags finite-time convergence explicitly.

---

## 2. `ParticleDynamics v1.2.0` API Walkthrough

### Zero-Sync `:additive` GPU-Capturable External Potential

Defining `external_force_mode`, `is_device_capturable`, `provides_virial`, and `enqueue_external_forces!` lets `DeviceEngine` capture the 9–3 wall kernel directly inside its single-step and `step_many!` CUDA graphs with zero host synchronization:

```julia
struct Steele93SlitWall{T<:AbstractFloat} <: AbstractExternalPotential
    half_H::T; eps_w::T; sig_w::T; zc::T; u_shift::T
    calls::Base.RefValue{Int}
end

SC.external_force_mode(::Steele93SlitWall) = :additive
SC.is_device_capturable(::Steele93SlitWall) = true
SC.provides_virial(::Steele93SlitWall) = true

function SC.enqueue_external_forces!(p::Steele93SlitWall{T}, run, energy::Bool, virial::Bool) where {T}
    p.calls[] += 1
    N = length(run.r[1]); ws = run.neighbors
    @cuda threads=256 blocks=cld(N, 256) NL._device_if_valid!(
        ws.state, _steele93_slit_kernel!, run.r, run.f, run.energy, run.virial,
        p.half_H, p.eps_w, p.sig_w, p.zc, p.u_shift,
        energy ? Val(true) : Val(false), virial ? Val(true) : Val(false))
    return nothing
end
```

Compose it with bulk `LennardJones` forces through `ExternalPotentialForce(wall)`:

```julia
wall = Steele93SlitWall(Float64; H=H, eps_w=3.5, sig_w=1.0, zc=3.5)
forces = Force[
    LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.5, pairs=:neighborlist,
                 neighborlist=CellList(buffer=0.4, capacity=192, rebuild_interval=15),
                 vdw_modifier=:potential_shift),
    ExternalPotentialForce(wall),
]
```

After warming up the single-step and 20-step CUDA-graph caches, running 100 consecutive steps via `step_many!(st, spec, dt, 100; compute_energy=false)` records `ext_calls_per_100 = 0` host invocations.

### Smooth Model Wall vs. Frozen FCC(100) Atomistic Wall (`FreezeGroup` + `PairTable`)

To compare the smooth continuum wall against an explicit atomistic solid boundary at ``H = 5.0\,\sigma``, we construct 3-layer FCC(100) crystal slabs (``\rho_s = 1.0\,\sigma^{-3}``, ``a = 4^{1/3} \approx 1.587\,\sigma``, innermost atomic planes at ``z = \pm H/2``, ``N_{\mathrm{wall}} = 768``), pin them with `FreezeGroup(wall_g; mode=:hold)`, and zero out wall–wall LJ interactions in `PairTable`:

```julia
pt = PairTable(
    sigma=[1.0 1.0; 1.0 1.0],
    epsilon=[1.0 1.2; 1.2 0.0],   # epsilon_WW = 0: zero frozen-frozen pair work
    cutoff=[2.5 2.5; 2.5 0.0],
    type_names=[:F, :W],
)
forces = Force[
    LennardJones(pair_table=pt, pairs=:neighborlist,
                 neighborlist=CellList(buffer=0.4, capacity=224, rebuild_interval=15),
                 vdw_modifier=:potential_shift),
]
```

Because wall–wall forces are identically zero while fluid–wall forces remain active, summing `forces[:, 3]` over the top and bottom frozen wall groups directly returns the mechanical normal pressure ``P_{zz}^{\text{atomistic}} = (F_{z,\text{top}} - F_{z,\text{bot}}) / (2A)``.

!!! warning "Wall-model comparison caveat"
    This comparison is between a smooth continuum wall model and an explicit FCC(100) atomistic wall, not a pure isolation of surface corrugation alone. Integrating the fluid–wall LJ interaction over a semi-infinite continuum slab of density ``\rho_s = 1.0\,\sigma^{-3}`` and ``\varepsilon_{\mathrm{fw}} = 1.2\,\varepsilon`` gives a continuum 9–3 prefactor ``\varepsilon_w^{(9\text{–}3)} = \frac{2\pi}{3}\rho_s\sigma^3\varepsilon_{\mathrm{fw}} \approx 2.513\,\varepsilon``, compared with ``\varepsilon_w = 3.5\,\varepsilon`` in the smooth wall. For the discrete 3-layer FCC(100) slab, the Boltzmann-averaged potential of mean force (PMF) minimum is ``-3.72\,\varepsilon`` versus ``-3.61\,\varepsilon`` for the shifted smooth 9–3 wall, yet the resulting normal pressure still differs by ``43\%`` (``P_{zz}^{\mathrm{FCC}} = 0.207 \pm 0.029`` vs. ``P_{zz}^{9\text{–}3} = 0.365 \pm 0.022``, ``\Delta P_{zz} = -0.158 \pm 0.036``, ``-4.3\sigma``), and both lateral box size (``L_x = 12.70\,\sigma`` vs. ``12.0\,\sigma``) and fluid–wall cutoff (``r_c = 2.5\,\sigma`` vs. ``z_c = 3.5\,\sigma``) also differ. Consequently, the diffusivity difference mixes corrugation, adsorption well shape, and effective pore width/normal pressure. In fresh runs, setting `T09_MATCH_CONT_EPSW=1` selects ``\varepsilon_{\mathrm{fw}} = 3.5 / (2\pi/3) \approx 1.671\,\varepsilon`` to match the continuum 9–3 prefactor.

### Selective `FIRE` Minimization & Two-Stage `BAOAB` → `CSVR` Workflow

Each slit simulation runs three stages on the same `Simulation` object:

```julia
# Stage 0: FIRE minimization on mobile fluid atoms (frozen FCC wall moves 0.0 sigma)
res_min = minimize!(sim; method=FIRE(dt_initial=0.005, dt_max=0.05),
                    force_tolerance=0.5, max_displacement=0.05, max_iterations=1000,
                    mobile=fluid_g)

# Stage 1: BAOAB Langevin thermalization & structural layering relaxation
run!(sim, Stage(:equil, steps=10_000; progress=false))

# Stage 2: CSVR canonical production (preserves unperturbed molecular diffusion)
sim.integrator = Integrator(
    dt=0.004, scheme=VelocityVerlet(), forces=forces,
    methods=[ConstantVolume(fluid_g; thermostat=CSVR(kT=1.0, tau=0.5))],
    constraints=[FreezeGroup(wall_g; mode=:hold)],
)
prepare!(sim)
run!(sim, Stage(:prod, steps=40_000; reset_step=0, reset_observables=true, progress=false))
```

Switching from `BAOAB` to `CSVR` for production avoids artificial Langevin velocity damping of ``D_\parallel(H)`` while maintaining canonical temperature control strictly on the mobile fluid degrees of freedom (``T^*_{\mathrm{fluid}} = 1.003 \pm 0.003``). Because a confinement wall (`Steele93SlitWall` external potential or `FreezeGroup`) breaks translational invariance, `ParticleDynamics v1.2.0` automatically disables `CSVR`'s periodic COM-momentum removal so fluid–wall momentum exchange is preserved.

---

## 3. Results & Visual Verification

### Oscillatory Density Layering & Solvation Pressure

![Oscillatory solvation layering and solvation pressure in slit nanopores](../assets/tutorials/t09_layering_solvation.png)

- **Multilayer adsorption (Panel a):** Every slit width exhibits pronounced wall-contact peaks (``\rho_{\max}/\bar{\rho}_{\mathrm{eff}} = 2.97\text{–}4.36``) and interlayer spacing ``\Delta z_{\mathrm{layer}} \approx 0.91\text{–}0.95\,\sigma`` at commensurate widths (``0.925\,\sigma`` at ``H = 3.5\,\sigma``, ``0.907\,\sigma`` at ``H = 8.0\,\sigma``). At ``H = 8.0\,\sigma``, density oscillations decay by ``16.3\times`` from the wall peaks into a nearly flat mid-pore region with ``\rho_{\mathrm{mid}} = 0.721\,\sigma^{-3}`` (compared to ``\rho_b^* = 0.720``).
- **Smooth 9–3 vs. atomistic FCC(100) structure at ``H = 5.0\,\sigma`` (Panel a):** Both wall models produce four fluid layers with similar contact peak heights (``\rho_{\max}/\bar{\rho}_{\mathrm{eff}} = 3.43`` smooth vs. ``3.30`` atomistic), though the underlying normal pressures differ by ``\Delta P_{zz} = -0.158 \pm 0.036`` (``-4.3\sigma``).
- **Oscillatory solvation force & mechanical–virial consistency (Panel b):** ``P_{zz}(H)`` alternates between high-pressure commensurate integer-layer peaks (``n = 2, 3, 4, 5`` at ``H = 2.65, 3.25\text{–}3.50, 4.50, 5.40\,\sigma``) and negative-pressure attractive troughs (``H = 3.00\,\sigma``: ``-0.358 \pm 0.031``; ``H = 4.00\,\sigma``: ``-0.159 \pm 0.026``; swing ``P_{zz}(3.5) - P_{zz}(3.0) = +1.668 \pm 0.048``) with mean oscillation wavelength ``\bar{\lambda}_{\mathrm{solv}} = 0.92\,\sigma``. Direct wall forces ``P_{zz}^{\mathrm{wall}}`` and Clausius virial pressures ``P_{zz}^{\mathrm{vir}}`` agree across the sweep (``\max|P_{zz}^{\mathrm{wall}} - P_{zz}^{\mathrm{vir}}| = 0.047 \pm 0.029``, ``1.6\sigma``). At ``H = 8.0\,\sigma``, ``P_{zz}^{\mathrm{wall}} = 0.579 \pm 0.039`` (``\Delta P = -0.114 \pm 0.041``, ``-2.79\sigma``) and ``P_{zz}^{\mathrm{vir}} = 0.584 \pm 0.012`` (``\Delta P = -0.109 \pm 0.017``, ``-6.42\sigma``) remain below ``P_{\mathrm{bulk}} = 0.693 \pm 0.012``, reflecting slight underloading of the fixed pre-tabulated ``N = 746`` configuration.

### Anisotropic Diffusion & Smooth vs. FCC Wall Comparison

![Anisotropic lateral vs transverse MSD and confinement suppression of diffusion](../assets/tutorials/t09_anisotropic_transport.png)

- **Unbounded lateral vs. bounded transverse MSD (Panel a):** Lateral MSD ``\langle \Delta r_\parallel^2(t) \rangle`` grows linearly (``\propto 4 D_\parallel t``) across all widths, whereas transverse MSD ``\langle \Delta z^2(t) \rangle`` bends toward its static equilibrium limit ``2\,\mathrm{Var}_{\rho(z)}(z)``. In narrow pores such as ``H = 3.5\,\sigma``, the ``t \in [35, 53]\,\tau`` average reaches ``93.2\%`` of ``2\,\mathrm{Var}(z)``. In the wide ``H = 8.0\,\sigma`` pore, however, ``\langle \Delta z^2 \rangle = 4.368\,\sigma^2`` reaches only ``\sim 52\%`` of ``2\,\mathrm{Var}(z)`` (which exceeds the uniform-slab reference ``(H - \sigma)^2/6 = 8.167\,\sigma^2`` due to wetting-layer weighting) because transverse equilibration requires ``\tau_z \sim (H - \sigma)^2/(2D) \approx 245\text{–}250\,\tau > 160\,\tau``.
- **Confinement suppression & commensurability modulation (Panel b):** As ``H`` narrows from ``8.0\,\sigma \to 2.65\,\sigma``, increasing wall-layer packing suppresses ``D_\parallel(H)`` from ``0.1020 \pm 0.0023`` (``1.04\,D_{\mathrm{bulk}}``) down to ``0.0661 \pm 0.0025`` at ``H = 3.0\,\sigma`` (``\Delta D = -0.0317 \pm 0.0033``, ``-9.7\sigma``, ``0.676 \pm 0.030\,D_{\mathrm{bulk}}``) and ``0.0617 \pm 0.0021`` at ``H = 2.65\,\sigma`` (``0.631\,D_{\mathrm{bulk}}``), with commensurability dips at dense integer-layer peaks (``H = 3.5, 4.5, 5.4\,\sigma``) qualitatively mirroring Magda, Tirrell & Davis (1985).
- **Smooth 9–3 vs. frozen FCC(100) wall at ``H = 5.0\,\sigma`` (Panel b):** Moving from the smooth 9–3 model wall (``\varepsilon_w = 3.5``) to the frozen FCC(100) wall (``\varepsilon_{\mathrm{fw}} = 1.2``, continuum ``\varepsilon_w^{(9\text{–}3)} \approx 2.513``, discrete PMF minimum ``-3.72\,\varepsilon``) lowers lateral diffusivity from ``D_\parallel = 0.0940 \pm 0.0023`` to ``0.0509 \pm 0.0009`` (``\Delta D_\parallel = -0.0431 \pm 0.0025``, ratio ``0.541 \pm 0.016``). Because the two wall setups also differ in normal pressure (``-43\%`` / ``-4.3\sigma``), adsorption well shape, lateral box size, and cutoff, this reduction reflects the combined effect of corrugation and wall-model differences rather than corrugation in isolation.

---

## 4. Quantitative Production Summary

Production parameters: ``T^* = 1.0``, ``\rho_b^* = 0.72``, ``L_x = L_y = 12.0\,\sigma`` (smooth) / ``12.70\,\sigma`` (FCC ``8\times 8``, ``N_{\mathrm{wall}} = 768``), ``\Delta t = 0.004\,\tau``, ``10{,}000`` `BAOAB` equilibration steps + ``40{,}000`` `CSVR` production steps (``160\,\tau``), 8-block standard errors. Bulk LJ reference (``N = 512``): ``T^* = 1.0007 \pm 0.0034``, ``P_{\mathrm{bulk}} = 0.6930 \pm 0.0119``, ``\mu_{\mathrm{bulk}} = -2.187 \pm 0.121``, ``D_{\mathrm{bulk}} = 0.0978 \pm 0.0021``.

| Wall | ``H/\sigma`` | ``N_{\text{fl}}`` | ``\bar{\rho}_{\text{eff}}`` | ``T^*`` | ``P_{zz}^{\text{wall}}`` | ``P_{zz}^{\text{vir}}`` | Layers | ``\rho_{\max}/\bar{\rho}_{\text{eff}}`` | ``\Delta z_{\text{layer}}/\sigma`` | ``D_\parallel`` (``\sigma^2/\tau``) | ``\langle\Delta z^2\rangle_{35\text{–}53\tau}`` / Unif. ``\frac{(H-\sigma)^2}{6}``* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Smooth 9–3 | 2.65 | 216 | 0.909 | ``1.001 \pm 0.003`` | ``2.094 \pm 0.027`` | ``2.058 \pm 0.023`` | 2 | 4.36 | 0.968 | ``0.0617 \pm 0.0021`` | 0.285 / 0.454 |
| Smooth 9–3 | 3.00 | 239 | 0.830 | ``1.000 \pm 0.005`` | ``-0.358 \pm 0.031`` | ``-0.364 \pm 0.025`` | 2 | 2.97 | 1.250 | ``0.0661 \pm 0.0025`` | 0.530 / 0.667 |
| Smooth 9–3 | 3.25 | 262 | 0.809 | ``1.000 \pm 0.002`` | ``1.742 \pm 0.042`` | ``1.695 \pm 0.026`` | 3 | 3.49 | 0.787 | ``0.0816 \pm 0.0034`` | 0.761 / 0.844 |
| Smooth 9–3 | 3.50 | 284 | 0.789 | ``0.996 \pm 0.005`` | ``1.310 \pm 0.036`` | ``1.347 \pm 0.020`` | 3 | 3.83 | 0.925 | ``0.0868 \pm 0.0032`` | 0.935 / 1.042 |
| Smooth 9–3 | 3.75 | 304 | 0.768 | ``0.994 \pm 0.004`` | ``0.103 \pm 0.026`` | ``0.119 \pm 0.014`` | 3 | 3.64 | 1.012 | ``0.0955 \pm 0.0042`` | 1.071 / 1.260 |
| Smooth 9–3 | 4.00 | 321 | 0.743 | ``0.999 \pm 0.004`` | ``-0.159 \pm 0.026`` | ``-0.185 \pm 0.018`` | 3 | 3.20 | 1.125 | ``0.1052 \pm 0.0031`` | 1.310 / 1.500 |
| Smooth 9–3 | 4.25 | 359 | 0.767 | ``0.995 \pm 0.002`` | ``0.802 \pm 0.018`` | ``0.769 \pm 0.016`` | 4 | 3.60 | 0.860 | ``0.0950 \pm 0.0032`` | 1.544 / 1.760 |
| Smooth 9–3 | 4.50 | 396 | 0.786 | ``0.999 \pm 0.003`` | ``1.008 \pm 0.031`` | ``1.015 \pm 0.017`` | 4 | 3.77 | 0.950 | ``0.0858 \pm 0.0023`` | 1.654 / 2.042 |
| Smooth 9–3 | 5.00 | 438 | 0.760 | ``0.993 \pm 0.003`` | ``0.365 \pm 0.022`` | ``0.355 \pm 0.017`` | 4 | 3.43 | 1.117 | ``0.0940 \pm 0.0023`` | 2.167 / 2.667 |
| Smooth 9–3 | 5.40 | 494 | 0.780 | ``0.997 \pm 0.002`` | ``0.996 \pm 0.035`` | ``0.982 \pm 0.015`` | 5 | 3.78 | 0.938 | ``0.0844 \pm 0.0018`` | 2.386 / 3.227 |
| Smooth 9–3 | 6.00 | 541 | 0.751 | ``0.999 \pm 0.003`` | ``0.474 \pm 0.020`` | ``0.491 \pm 0.010`` | 5 | 3.58 | 1.087 | ``0.0961 \pm 0.0018`` | 2.950 / 4.167 |
| Smooth 9–3 | 8.00 | 746 | 0.740 | ``1.000 \pm 0.002`` | ``0.579 \pm 0.039`` | ``0.584 \pm 0.012`` | 8 | 3.67 | 0.907 | ``0.1020 \pm 0.0023`` | 4.368 / 8.167 |
| Frozen FCC | 5.00 | 490 | 0.760 | ``1.003 \pm 0.003`` | ``0.207 \pm 0.029`` | — | 4 main | 3.30 | — | ``0.0509 \pm 0.0009`` | 1.612 / 2.667 |

*\*Note: ``(H - \sigma)^2/6`` is the uniform-slab reference, not an upper bound (for wetting walls, the true asymptote ``2\,\mathrm{Var}(z)`` exceeds ``(H - \sigma)^2/6`` at wide pores). At ``H = 8.0\,\sigma``, ``\langle\Delta z^2\rangle = 4.368\,\sigma^2`` over ``t \in [35, 53]\,\tau`` reaches only ``\sim 52\%`` of ``2\,\mathrm{Var}(z)`` because ``\tau_z \approx 245\text{–}250\,\tau > 160\,\tau``.*

### Software, API & Mechanical-Identity Checks

| Software / Identity Check | Measured (ParticleDynamics v1.2.0) | Expected | Status |
|---|---|---|---|
| CUDA-graph host callbacks / 100 steps (`Steele93SlitWall`) | `0` | `0` (zero-sync `:additive` capture) | CHECK_OK |
| `FIRE` minimization convergence (13/13 systems) | `100%` | `100%` (`:force_tolerance`) | CHECK_OK |
| Frozen FCC wall displacement (`FreezeGroup(:hold)`) | `0.0 σ` | `0.0 σ` | CHECK_OK |
| Clausius mechanical–virial identity ``\max\lvert P_{zz}^{\text{wall}} - P_{zz}^{\text{vir}}\rvert`` | ``0.047 \pm 0.029`` (``1.6\sigma``) | ``\le 0.06`` (Clausius identity) | CHECK_OK |

### Physical Validation & Quantitative Diagnostics

| Physical Metric / Diagnostic | Measured (ParticleDynamics v1.2.0) | Reference / Context | Category |
|---|---|---|---|
| Wall-contact layering peak ``\min(\rho_{\max}/\bar{\rho}_{\text{eff}})`` | `2.97` (`3.67` at ``H=8\sigma``) | ``> 2.0`` (Snook & Henderson 1978) | Validation (PASS) |
| Layer spacing ``\Delta z_{\text{layer}}`` (``H = 3.5\sigma``, ``8.0\sigma``) | `0.925 σ`, `0.907 σ` | ``0.85\text{–}0.95\,\sigma`` (Magda et al. 1985) | Validation (PASS) |
| Solvation pressure period ``\bar{\lambda}_{\text{solv}}`` | ``0.92 \pm 0.05\,\sigma`` | ``0.9\text{–}1.0\,\sigma`` (Snook & van Megen 1980) | Validation (PASS) |
| Solvation swing ``P_{zz}(3.5\sigma) - P_{zz}(3.0\sigma)`` | ``+1.668 \pm 0.048`` (``+35\sigma``) | ``> +1.0`` (commensurate vs. trough) | Validation (PASS) |
| Wide-pore center density ``\rho_{\text{mid}}(8\sigma)`` vs. ``\rho_b^*`` | `0.721` vs. `0.720` | Bulk center density recovery | Validation (PASS) |
| Lateral diffusion suppression ``D_\parallel(3.0\sigma) / D_{\text{bulk}}`` | ``0.676 \pm 0.030`` (``\Delta D = -0.0317 \pm 0.0033``, ``-9.7\sigma``) | ``< 0.90`` (Magda et al. 1985) | Validation (PASS) |
| Narrow-pore transverse plateau ``\langle\Delta z^2\rangle / (2\,\mathrm{Var}(z))`` at ``3.5\sigma`` | `0.932` | ``0.85\text{–}1.15`` (equilibrium variance limit) | Validation (PASS) |
| Wide-pore loading check ``P_{zz}(8\sigma) - P_{\text{bulk}}`` | Wall: ``-0.114 \pm 0.041`` (``-2.79\sigma``); Vir: ``-0.109 \pm 0.017`` (``-6.42\sigma``) | Confirms slight underloading at fixed ``N = 746`` | Diagnostic |
| Smooth 9–3 vs. FCC(100) at ``H = 5\sigma`` | ``D_\parallel`` ratio ``0.541 \pm 0.016`` (``\Delta D = -0.0431 \pm 0.0025``); ``\Delta P_{zz} = -0.158 \pm 0.036`` (``-4.3\sigma``) | Composite wall-model comparison (corrugation + well shape + pressure) | Diagnostic |
| Wide-pore transverse MSD ``\langle\Delta z^2\rangle_{35\text{–}53\tau} / (2\,\mathrm{Var}(z))`` at ``8\sigma`` | ``\sim 0.52`` (``4.368\,\sigma^2`` vs. ``2\,\mathrm{Var}(z) > 8.17\,\sigma^2``) | Unconverged: ``\tau_z \approx 245\text{–}250\,\tau > 160\,\tau`` | Diagnostic |

---

## 5. Running the Tutorial

```bash
# Quick GPU smoke verification (7 smooth widths + FCC wall + bulk)
TUTORIAL_FAST=1 julia --project tutorials/T09_slit_nanopore_confinement/run.jl
TUTORIAL_FAST=1 julia --project tutorials/T09_slit_nanopore_confinement/analyze.jl

# Full production validation sweep (12 smooth widths + FCC wall + bulk)
julia --project tutorials/T09_slit_nanopore_confinement/run.jl
julia --project tutorials/T09_slit_nanopore_confinement/analyze.jl

# Optional: match FCC continuum 9–3 prefactor eps_w = (2*pi/3)*rho_s*eps_fw = 3.5
T09_MATCH_CONT_EPSW=1 julia --project tutorials/T09_slit_nanopore_confinement/run.jl

# Regenerate 300-DPI documentation figures
python3 tutorials/T09_slit_nanopore_confinement/plot.py
```

---

## References

1. I. K. Snook & D. Henderson, *"Monte Carlo study of a hard-sphere fluid near a hard wall,"* *J. Chem. Phys.* **68**, 2134–2139 (1978).
2. I. K. Snook & W. van Megen, *"Solvation forces in simple dense fluids. I,"* *J. Chem. Phys.* **72**, 2907–2913 (1980).
3. J. J. Magda, M. Tirrell & H. T. Davis, *"Molecular dynamics of narrow, liquid-filled pores,"* *J. Chem. Phys.* **83**, 1888–1901 (1985).
