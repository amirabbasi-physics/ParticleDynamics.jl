# Tutorial T09: Confined Fluids in Slit Nanopores — Oscillatory Solvation Layering & Anisotropic Diffusion

**Scripts:** [`tutorials/T09_slit_nanopore_confinement/run.jl`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T09_slit_nanopore_confinement/run.jl) · [`analyze.jl`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T09_slit_nanopore_confinement/analyze.jl) · [`plot.py`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T09_slit_nanopore_confinement/plot.py)

When a dense simple liquid is confined between two parallel solid walls separated by only a few molecular diameters ``H``, packing constraints break translational symmetry along the wall normal (``z``). The fluid organizes into sharp oscillatory solvation layers, the normal pressure ``P_{zz}(H)`` oscillates between strong repulsion and net attraction with a period set by the molecular diameter ``\sigma``, and single-particle transport splits into unbounded (but confinement-hindered) lateral diffusion ``D_\parallel(H)`` versus strictly bounded transverse motion ``\langle \Delta z^2(t) \rangle``.

This tutorial quantitatively reproduces the classic confined Lennard-Jones (LJ) slit-pore benchmarks of **Snook & Henderson (1978)**, **Snook & van Megen (1980)**, and **Magda, Tirrell & Davis (1985)**, while demonstrating four core `ParticleDynamics v1.0.0` capabilities:

1. **Zero-sync GPU-capturable `:additive` `AbstractExternalPotential`** implementing the 9–3 Steele slit wall with `provides_virial = true`, composed additively with bulk `LennardJones` pair forces inside `DeviceEngine` CUDA graphs (**0 host callbacks per 100 steps**).
2. **Explicit atomistic crystalline FCC(100) walls via `FreezeGroup(wall; mode=:hold)`** and multi-type `PairTable` (with ``\varepsilon_{\mathrm{WW}} = 0`` eliminating redundant frozen–frozen pair work and directly exposing fluid-on-wall mechanical forces).
3. **Selective `FIRE` energy minimization** (`minimize!(sim; mobile=fluid_group, ...)`) relaxing dense confined packings prior to dynamics while leaving frozen wall atoms untouched bit-for-bit (``\max|\Delta\mathbf{r}_{\mathrm{wall}}| = 0``).
4. **Two-stage `BAOAB` thermalization ``\to`` `CSVR` canonical production** on the mobile fluid group, preserving unperturbed molecular lateral diffusion ``D_\parallel(H)`` while automatically excluding `FREEZE_HOLD` wall atoms from thermostat degrees of freedom.

## Trajectory Visualization

```@raw html
<figure class="pd-media-card">
  <video autoplay loop muted playsinline controls preload="metadata">
    <source src="../assets/tutorials/t09_movie.mp4" type="video/mp4">
    <source src="../../assets/tutorials/t09_movie.mp4" type="video/mp4">
  </video>
  <figcaption><strong>Live Fresnel Studio Dashboard (T09):</strong> Dense Lennard-Jones fluid confined inside a frozen atomistic FCC(100) crystalline slit nanopore (H = 5.0 σ) alongside the oscillatory solvation density profile ρ*(z) (period 0.92 σ) and live mechanical wall normal pressure P_zz(t) (<code>tutorials/render_movies.py --targets T09</code>).</figcaption>
</figure>
```

![Studio Fresnel snapshot of confined solvation layers in an FCC(100) slit nanopore](../assets/tutorials/t09_snapshot.png)

---

## 1. Physical Model & Statistical-Mechanical Identities

All quantities are expressed in reduced Lennard-Jones units (``\sigma = 1``, ``\varepsilon = 1``, ``m = 1``, ``\tau = \sigma\sqrt{m/\varepsilon} = 1``). Fluid–fluid interactions use a potential-shifted 12–6 LJ potential truncated at ``r_c = 2.5\,\sigma`` in equilibrium with a bulk liquid reservoir at ``T^* = 1.0``, ``\rho_b^* = 0.72`` (``P_{\mathrm{bulk}} = 0.693 \pm 0.012\,\varepsilon/\sigma^3``, ``\mu_{\mathrm{bulk}} = -2.19 \pm 0.12\,\varepsilon``, ``D_{\mathrm{bulk}} = 0.0978 \pm 0.0021\,\sigma^2/\tau``).

### 9–3 Steele Slit-Pore Wall Potential

Two smooth planar walls at ``z = \pm H/2`` act on each fluid atom via the integrated semi-infinite continuum 9–3 Steele potential:

```math
V_{\text{wall}}(z) = V_{9\text{–}3}\!\left(z + \frac{H}{2}\right) + V_{9\text{–}3}\!\left(\frac{H}{2} - z\right), \qquad V_{9\text{–}3}(\Delta z) = \varepsilon_w \left[\frac{2}{15}\left(\frac{\sigma_w}{\Delta z}\right)^9 - \left(\frac{\sigma_w}{\Delta z}\right)^3\right] - V_{9\text{–}3}(z_c),
```

with ``\sigma_w = 1.0\,\sigma``, strongly wetting amplitude ``\varepsilon_w = 3.5\,\varepsilon`` (well depth ``V_{\min} = -\frac{2}{3}\sqrt{2.5}\,\varepsilon_w \approx -3.69\,\varepsilon`` at ``\Delta z_{\min} = (2/5)^{1/6}\sigma_w \approx 0.858\,\sigma``), and cutoff ``z_c = 3.5\,\sigma``. To prevent periodic fluid–fluid image interactions through the walls, the periodic simulation box uses ``L_z = H + 8.0\,\sigma`` (``L_z - H > 2 r_c``).

Because the two wall-contact adsorption minima lie at ``\Delta z_{\min} \approx 0.86\,\sigma`` from ``z = \pm H/2``, fitting ``n`` commensurate fluid layers of interlayer spacing ``\Delta z_{\mathrm{layer}} \approx 0.91\,\sigma`` yields high-pressure peaks near

```math
H_n \approx 2\Delta z_{\min} + (n - 1)\Delta z_{\mathrm{layer}} \approx 1.72 + 0.91(n - 1)\,\sigma \quad (n = 2, 3, 4, 5 \;\Rightarrow\; H \approx 2.65,\; 3.4,\; 4.45,\; 5.4\,\sigma),
```

alternating with low-pressure (and net attractive, ``P_{zz} < 0``) incommensurate troughs near ``H \approx 3.0, 4.0, 5.0\,\sigma``. (By comparison, the 10–4–3 wall potential used in Magda, Tirrell & Davis 1985 has ``\Delta z_{\min} = 1.0\,\sigma``, shifting the identical ``\sim 0.9\text{–}1.0\,\sigma`` oscillation by ``+0.28\,\sigma``.)

### Exact Mechanical–Virial Normal Pressure Identity

Writing the outward force exerted by the fluid on each wall from ``f_{9\text{–}3}(\Delta z) = -\mathrm{d}V_{9\text{–}3}/\mathrm{d}(\Delta z) = (\varepsilon_w/\Delta z)\left[\frac{6}{5}(\sigma_w/\Delta z)^9 - 3(\sigma_w/\Delta z)^3\right]``, the mechanical normal pressure on the slit walls is:

```math
P_{zz}^{\text{wall}} = \frac{1}{2A}\left\langle \sum_{i=1}^{N} \Bigl(f_{\text{lo}}(z_i) + f_{\text{hi}}(z_i)\Bigr) \right\rangle, \qquad A = L_x L_y.
```

Applying the Clausius virial theorem in ``z`` with ``z_i f_{\text{lo}} - z_i f_{\text{hi}} = (d_{\text{lo}} f_{\text{lo}} + d_{\text{hi}} f_{\text{hi}}) - \frac{H}{2}(f_{\text{lo}} + f_{\text{hi}})`` yields an exact identity between the direct wall force and the full configurational virial tensor:

```math
P_{zz}^{\text{wall}} \equiv \frac{1}{A H}\left\langle K_{zz} + W_{zz}^{\text{ff}} + \underbrace{\sum_{i=1}^{N}\left(d_{\text{lo},i} f_{\text{lo},i} + d_{\text{hi},i} f_{\text{hi},i}\right)}_{W_{zz}^{\text{wall,local}}} \right\rangle = P_{zz}^{\text{vir}}.
```

Accumulating `virial[i, 3] += d_lo * f_lo + d_hi * f_hi` inside the external-potential kernel lets `PressureObservable` recover ``P_{zz}^{\text{vir}} = (L_z / H) P_{zz}^{\text{box}}`` automatically, providing a direct mechanical–virial self-consistency check at every slit width.

### Anisotropic Transport & Confinement Bounds

In a slit pore, lateral displacements grow diffusively at long times, ``\langle |\Delta \mathbf{r}_\parallel(t)|^2 \rangle = \langle \Delta x^2(t) + \Delta y^2(t) \rangle \sim 4 D_\parallel(H)\,t`` (with lateral center-of-mass motion removed for translationally invariant smooth walls, and unmodified for corrugated atomistic walls). By contrast, transverse displacements saturate to an equilibrium plateau governed by the static density profile:

```math
\lim_{t \to \infty} \langle \Delta z^2(t) \rangle = 2\,\mathrm{Var}_{\rho(z)}(z) = \frac{2\int_{-H/2}^{H/2} z^2 \rho(z)\,\mathrm{d}z}{\int_{-H/2}^{H/2} \rho(z)\,\mathrm{d}z},
```

bounded by the uniform-slab value ``(H - \sigma)^2 / 6`` across narrow slits (with strong wetting peaks slightly elevating ``2\,\mathrm{Var}(z)`` near ``H \ge 5\,\sigma``, while finite-time ``\langle \Delta z^2(t) \rangle`` remains strictly below ``(H - \sigma)^2 / 6`` at all widths).

---

## 2. `ParticleDynamics v1.0.0` API Walkthrough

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

Compose it seamlessly with bulk `LennardJones` forces through `ExternalPotentialForce(wall)`:

```julia
wall = Steele93SlitWall(Float64; H=H, eps_w=3.5, sig_w=1.0, zc=3.5)
forces = Force[
    LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.5, pairs=:neighborlist,
                 neighborlist=CellList(buffer=0.4, capacity=192, rebuild_interval=15),
                 vdw_modifier=:potential_shift),
    ExternalPotentialForce(wall),
]
```

After warming up the single-step and 20-step CUDA-graph caches, running 100 consecutive steps via `step_many!(st, spec, dt, 100; compute_energy=false)` records **`ext_calls_per_100 = 0`** host invocations.

### Explicit Frozen FCC(100) Atomistic Walls (`FreezeGroup` + `PairTable`)

To isolate atomic-scale surface corrugation at ``H = 5.0\,\sigma``, we construct 3-layer FCC(100) crystal slabs (``\rho_s = 1.0\,\sigma^{-3}``, ``a = 4^{1/3} \approx 1.587\,\sigma``, innermost atomic planes at ``z = \pm H/2``, ``N_{\mathrm{wall}} = 768``), pin them with `FreezeGroup(wall_g; mode=:hold)`, and zero out wall–wall LJ interactions in `PairTable`:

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

### Selective `FIRE` Minimization & Two-Stage `BAOAB` ``\to`` `CSVR` Workflow

Each slit simulation runs three clean stages on the same `Simulation` object:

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

Switching from `BAOAB` to `CSVR` for production avoids artificial Langevin velocity damping of ``D_\parallel(H)`` while maintaining canonical temperature control strictly on the mobile fluid degrees of freedom (``T^*_{\mathrm{fluid}} = 1.003 \pm 0.003``).

---

## 3. Results & Visual Verification

### Oscillatory Density Layering & Solvation Pressure

![Oscillatory solvation layering and solvation pressure in slit nanopores](../assets/tutorials/t09_layering_solvation.png)

- **Sharp multilayer adsorption (Panel a):** Every slit width exhibits pronounced wall-contact peaks (``\rho_{\max}/\bar{\rho}_{\mathrm{eff}} = 2.97\text{–}4.36 > 2.0``) and interlayer spacing ``\Delta z_{\mathrm{layer}} \approx 0.91\text{–}0.95\,\sigma`` at commensurate widths (``0.925\,\sigma`` at ``H = 3.5\,\sigma``, ``0.907\,\sigma`` at ``H = 8.0\,\sigma``). At ``H = 8.0\,\sigma``, density oscillations decay by ``16.3\times`` from the wall peaks into a flat bulk center with ``\rho_{\mathrm{mid}} = 0.721\,\sigma^{-3}`` matching ``\rho_b^* = 0.720``.
- **Smooth 9–3 vs. atomistic FCC(100) structure at ``H = 5.0\,\sigma`` (Panel a):** The continuum Steele 9–3 profile and the explicit frozen FCC(100) profile closely superimpose across all four fluid layers (``\rho_{\max}/\bar{\rho}_{\mathrm{eff}} = 3.43`` smooth vs. ``3.30`` atomistic), confirming the fidelity of the 9–3 wall for static layering.
- **Oscillatory solvation force & exact virial parity (Panel b):** ``P_{zz}(H)`` alternates sharply between high-pressure commensurate integer-layer peaks (``n = 2, 3, 4, 5`` at ``H = 2.65, 3.25\text{–}3.50, 4.50, 5.40\,\sigma``) and negative-pressure attractive troughs (``H = 3.00\,\sigma``: ``-0.358 \pm 0.031``; ``H = 4.00\,\sigma``: ``-0.159 \pm 0.026``) with mean oscillation wavelength ``\bar{\lambda}_{\mathrm{solv}} = 0.92\,\sigma``, damping toward ``P_{\mathrm{bulk}} = 0.693 \pm 0.012`` by ``H = 8.0\,\sigma``. Direct wall forces ``P_{zz}^{\mathrm{wall}}`` and Clausius virial pressures ``P_{zz}^{\mathrm{vir}}`` agree across the entire sweep (``\max|P_{zz}^{\mathrm{wall}} - P_{zz}^{\mathrm{vir}}| = 0.047 \pm 0.029``).

### Anisotropic Diffusion & Atomistic Wall Corrugation

![Anisotropic lateral vs transverse MSD and confinement suppression of diffusion](../assets/tutorials/t09_anisotropic_transport.png)

- **Unbounded lateral vs. bounded transverse MSD (Panel a):** Lateral MSD ``\langle \Delta r_\parallel^2(t) \rangle`` grows linearly (``\propto 4 D_\parallel t``) across all widths, whereas transverse MSD ``\langle \Delta z^2(t) \rangle`` bends over into a finite confinement plateau bounded strictly by ``(H - \sigma)^2/6`` (matching the exact equilibrium variance limit ``2\,\mathrm{Var}(z)`` in narrow slits, inset of Panel b).
- **Confinement suppression & commensurability modulation (Panel b):** As ``H`` narrows from ``8.0\,\sigma \to 2.65\,\sigma``, increasing wall-layer packing suppresses ``D_\parallel(H)`` from ``0.1020 \pm 0.0023`` (``1.04\,D_{\mathrm{bulk}}``) down to ``0.0661 \pm 0.0025`` at ``H = 3.0\,\sigma`` (``0.68\,D_{\mathrm{bulk}}``) and ``0.0617 \pm 0.0021`` at ``H = 2.65\,\sigma`` (``0.63\,D_{\mathrm{bulk}}``), with commensurability dips at dense integer-layer peaks (``H = 3.5, 4.5, 5.4\,\sigma``) mirroring Magda, Tirrell & Davis (1985).
- **Atomic corrugation no-slip drag at ``H = 5.0\,\sigma`` (Panel b):** Replacing the frictionless smooth 9–3 wall with explicit frozen FCC(100) atomic planes at identical fluid loading cuts lateral diffusivity nearly in half, from ``D_\parallel = 0.0940 \pm 0.0023`` (smooth) to ``D_\parallel = 0.0509 \pm 0.0009`` (atomistic, **``-46\%``**), directly demonstrating the transition from perfect slip to corrugated solid–liquid friction.

---

## 4. Quantitative Production Summary

Production parameters: ``T^* = 1.0``, ``\rho_b^* = 0.72``, ``L_x = L_y = 12.0\,\sigma`` (smooth) / ``12.70\,\sigma`` (FCC ``8\times 8``, ``N_{\mathrm{wall}} = 768``), ``\Delta t = 0.004\,\tau``, ``10{,}000`` `BAOAB` equilibration steps + ``40{,}000`` `CSVR` production steps (``160\,\tau``), 8-block standard errors. Bulk LJ reference (``N = 512``): ``T^* = 1.0007 \pm 0.0034``, ``P_{\mathrm{bulk}} = 0.6930 \pm 0.0119``, ``\mu_{\mathrm{bulk}} = -2.187 \pm 0.121``, ``D_{\mathrm{bulk}} = 0.0978 \pm 0.0021``.

| Wall | ``H/\sigma`` | ``N_{\text{fl}}`` | ``\bar{\rho}_{\text{eff}}`` | ``T^*`` | ``P_{zz}^{\text{wall}}`` | ``P_{zz}^{\text{vir}}`` | Layers | ``\rho_{\max}/\bar{\rho}_{\text{eff}}`` | ``\Delta z_{\text{layer}}/\sigma`` | ``D_\parallel`` (``\sigma^2/\tau``) | ``\langle\Delta z^2\rangle_\infty / \frac{(H-\sigma)^2}{6}`` |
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

### Benchmark Checks vs. Literature

| Validation Metric | Measured (`ParticleDynamics v1.0.0`) | Target / Literature Reference | Status |
|---|---|---|---|
| CUDA-graph host callbacks / 100 steps (`Steele93SlitWall`) | `0` | `0` (zero-sync `:additive` capture) | PASS |
| `FIRE` minimization convergence (13/13 systems) | `100%` | `100%` (`:force_tolerance`) | PASS |
| Frozen FCC wall displacement (`FreezeGroup(:hold)`) | `0.0 σ` (bitwise exact) | `0.0 σ` | PASS |
| Mechanical–virial parity ``\max\lvert P_{zz}^{\text{wall}} - P_{zz}^{\text{vir}}\rvert`` | ``0.047 \pm 0.029`` | ``\le 0.06`` (Clausius identity) | PASS |
| Wall-contact layering peak ``\min(\rho_{\max}/\bar{\rho}_{\text{eff}})`` | `2.97` (`3.67` at ``H=8\sigma``) | ``> 2.0`` (Snook & Henderson 1978) | PASS |
| Layer spacing ``\Delta z_{\text{layer}}`` (``H = 3.5\sigma``, ``8.0\sigma``) | `0.925 σ`, `0.907 σ` | ``0.85\text{–}0.95\,\sigma`` (Magda et al. 1985) | PASS |
| Solvation pressure period ``\bar{\lambda}_{\text{solv}}`` | ``0.92 \pm 0.05\,\sigma`` | ``0.9\text{–}1.0\,\sigma`` (Snook & van Megen 1980) | PASS |
| Solvation swing ``P_{zz}(3.5\sigma) - P_{zz}(3.0\sigma)`` | ``+1.67 \pm 0.05`` | ``> +1.0`` (commensurate vs. trough) | PASS |
| Wide-pore center recovery ``\rho_{\text{mid}}(8\sigma)`` vs. ``\rho_b^*`` | `0.721` vs. `0.720` | Bulk recovery (``H \gtrsim 8\sigma``) | PASS |
| Lateral diffusion suppression ``D_\parallel(3.0\sigma) / D_{\text{bulk}}`` | ``0.676 \pm 0.030`` (``0.631`` at ``2.65\sigma``) | Significant drop (``< 0.90``, Magda et al. 1985) | PASS |
| Atomistic corrugation drag ``D_\parallel(\text{FCC }5\sigma)/D_\parallel(\text{9–3 }5\sigma)`` | ``0.541 \pm 0.016`` (``-46\%``) | Strong no-slip drag (``< 0.95``) | PASS |
| Transverse saturation ``\max\bigl(\langle\Delta z^2\rangle_\infty / \frac{(H-\sigma)^2}{6}\bigr)`` | `0.901` (`0.932` of ``2\,\mathrm{Var}(z)`` at ``3.5\sigma``) | ``\le 1.0`` (bounded confinement) | PASS |

---

## 5. Running the Tutorial

```bash
# Quick GPU smoke verification (7 smooth widths + FCC wall + bulk)
TUTORIAL_FAST=1 julia --project tutorials/T09_slit_nanopore_confinement/run.jl
TUTORIAL_FAST=1 julia --project tutorials/T09_slit_nanopore_confinement/analyze.jl

# Full production validation sweep (12 smooth widths + FCC wall + bulk)
julia --project tutorials/T09_slit_nanopore_confinement/run.jl
julia --project tutorials/T09_slit_nanopore_confinement/analyze.jl

# Regenerate 300-DPI documentation figures
python3 tutorials/T09_slit_nanopore_confinement/plot.py
```

---

## References

1. I. K. Snook & D. Henderson, *"Monte Carlo study of a hard-sphere fluid near a hard wall,"* *J. Chem. Phys.* **68**, 2134–2139 (1978).
2. I. K. Snook & W. van Megen, *"Solvation forces in simple dense fluids. I,"* *J. Chem. Phys.* **72**, 2907–2913 (1980).
3. J. J. Magda, M. Tirrell & H. T. Davis, *"Molecular dynamics of narrow, liquid-filled pores,"* *J. Chem. Phys.* **83**, 1888–1901 (1985).
