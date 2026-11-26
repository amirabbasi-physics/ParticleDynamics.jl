# Tutorial T06: Why Long-Range Dispersion Matters — Liquid–Vapor Surface Tension with `DispersionESP` (`LJPME`)

**Scripts:** [`tutorials/T06_ljpme_surface_tension/run.jl`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T06_ljpme_surface_tension/run.jl) · [`analyze.jl`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T06_ljpme_surface_tension/analyze.jl) · [`plot.py`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T06_ljpme_surface_tension/plot.py)

In a homogeneous bulk liquid, truncating the attractive ``-C_6 / r^6`` Lennard-Jones dispersion tail at a finite cutoff ``r_c`` can be repaired *a posteriori* with an isotropic analytic tail correction assuming ``g(r) = 1`` for ``r > r_c``. At a **liquid–vapor interface**, however, the local density drops sharply by two to three orders of magnitude across a few molecular diameters, breaking translational invariance along the surface normal (``z``). Isotropic tail corrections fail completely in slab geometries: truncating dispersion lowers the effective critical temperature ``T_c``, thins the liquid core, inflates the vapor pressure, broadens the interface, and systematically **underestimates the liquid–vapor surface tension ``\gamma``** by 10–60%—even at extended cutoffs (``r_c = 4.0\,\sigma`` for simple liquids or ``r_c = 1.20\text{ nm}`` for water).

This tutorial quantitatively reproduces the landmark interfacial dispersion benchmarks of **Trokhymchuk & Alejandre (1999)**, **Vega & de Miguel (2007)**, **Isele-Holder, Mitchell & Ismail (2012)**, and **Wennberg et al. (2013)** across both a reduced-unit Lennard-Jones slab and an atomistic SPC/E rigid water slab, showcasing the `ParticleDynamics v1.0.0` long-range dispersion and slab-interface stack:

1. **Standalone `DispersionESP` (`LJPME`) on uncharged Lennard-Jones fluids** — ``C^2``-continuous prolate lattice summation of the full periodic ``-C_6/r^6`` sum (including the mandatory ``k = 0`` mode in energy and diagonal virial), restoring cutoff-independent surface tension and coexistence densities across ``r_c = 2.5\,\sigma`` and ``3.5\,\sigma``.
2. **Automatic co-gridded fused dual-mesh ``(q, \sqrt{c_6})`` `ESP(continuity=:c2)` + `DispersionESP`** — sharing one ``C^2`` prolate mesh, window, and compact FFT pipeline between electrostatics and dispersion on SPC/E rigid water (`717–773 ns/day` for `1,000` waters on an RTX A5000), delivering cutoff-independent ``\gamma = 62.4 \pm 1.0\text{ mN/m}`` down to ``r_c = 0.70\text{ nm}``.
3. **Empirical force-accuracy tuning via `tune_dispersion`** — measuring the relative RMS force error against a tight reference on the GPU and selecting the coarsest mesh satisfying ``\varepsilon_F \le 10^{-4}``.
4. **Lennard-Jones cutoff modifiers (`vdw_modifier = :none`, `:force_switch`, `:potential_switch`)**, non-cubic `1:1:3` slab geometry, **`PressureObservable`** (`:surface_tension`), **`ClusterPairList(force_accumulation=:fixed64)`**, **`RigidWaterConstraint` (`SETTLE`, `:df64`)**, **`BAOABFast`**, **`CSVR`**, and GPU-batched **`step_many!`**.

## Trajectory Visualization

```@raw html
<figure class="pd-media-card">
  <video autoplay loop muted playsinline controls preload="metadata">
    <source src="../assets/tutorials/t06_movie.mp4" type="video/mp4">
    <source src="../../assets/tutorials/t06_movie.mp4" type="video/mp4">
  </video>
  <figcaption><strong>Live Fresnel Studio Dashboard (T06):</strong> Dual-mesh LJPME (C²-ESP + DispersionESP) SPC/E liquid–vapor slab (1,000 H₂O, 3.2 × 3.2 × 9.6 nm³) showing Gibbs capillary waves alongside cumulative surface tension γ̄(t) vs. Vega &amp; de Miguel (2007) and the −12.1% truncated-LJ bias (<code>tutorials/render_movies.py --targets T06</code>).</figcaption>
</figure>
```

![Studio Fresnel snapshot of the SPC/E liquid-vapor slab with dual-mesh LJPME](../assets/tutorials/t06_snapshot.png)

---

## 1. Physical Model & Statistical-Mechanical Identities

### Mechanical Surface Tension in a `1:1:3` Orthorhombic Slab

For a liquid slab centered in an orthorhombic periodic simulation cell ``(L_x, L_y, L_z)`` with two planar liquid–vapor interfaces normal to the ``z``-axis (``L_z = 3 L_x = 3 L_y``), the Kirkwood–Buff mechanical surface tension is given by the integrated pressure anisotropy divided by the two interfaces:

```math
\gamma = \frac{L_z}{2}\left\langle P_{zz} - \frac{1}{2}\bigl(P_{xx} + P_{yy}\bigr) \right\rangle, \qquad P_{\alpha\beta} = \frac{1}{V}\left(\sum_{i=1}^{N} m_i v_{i\alpha} v_{i\beta} + W_{\alpha\beta}\right),
```

where ``W_{\alpha\beta}`` is the full configurational virial tensor combining short-range pair virials, reciprocal-space electrostatic and dispersion virials, the mandatory ``k = 0`` dispersion virial (``-\frac{1}{2}\hat{\Phi}_6(0)(\sum_i \sqrt{c_{6,i}})^2 / V\,\delta_{\alpha\beta}``), and—for rigid water—the holonomic `SETTLE` constraint virial.

In `ParticleDynamics`, `PressureObservable` computes `:surface_tension` directly from `total_configurational_virial(st)` and the instantaneous kinetic tensor. In GROMACS units (``\text{nm}``, ``\text{kJ}\cdot\text{mol}^{-1}``, ``\text{u}``, ``\text{ps}``), surface tension converts cleanly to ``\text{mN}\cdot\text{m}^{-1}`` via:

```math
1\;\frac{\text{kJ}}{\text{mol}\cdot\text{nm}^2} = \frac{10^{21}}{N_A}\;\text{N}\cdot\text{m}^{-1} = \frac{10^{24}}{N_A}\;\text{mN}\cdot\text{m}^{-1} = 1.6605390666\;\text{mN}\cdot\text{m}^{-1}.
```

### Why `vdw_modifier` Alone Cannot Fix Truncation

Splitting ``-c_6/r^6`` into a ``C^2``-smooth short-range kernel inside ``r_c`` and a smooth periodic reciprocal mesh (`DispersionESP`) retains the entire ``r > r_c`` attractive tail exactly. By contrast, modifying the cutoff without long-range summation alters the interfacial physics in distinct ways:

- **`:none` (sharp truncation at ``r_c = 2.5\,\sigma``):** Forces vanish discontinuously at ``r_c``, so the mechanical virial equals that of the truncated-and-shifted potential (omitting the impulsive ``\delta(r - r_c)`` contribution) and drops ``T_c^*`` from ``1.312`` to ``1.085``, slashing ``\gamma^*(T^* = 0.85)`` to ``\approx 0.30\text{–}0.34`` (Trokhymchuk & Alejandre 1999).
- **`:force_switch` (``r_{\text{sw}} = 0.85\,r_c = 2.125\,\sigma``):** Smoothly tapers the attractive force to zero over ``[r_{\text{sw}}, r_c]``, removing even more attraction and suppressing ``\gamma^*`` further (``\approx 0.23``).
- **`:potential_switch` (``r_{\text{sw}} = 0.85\,r_c = 2.125\,\sigma``):** Multiplies ``u(r)`` by a ``C^2`` switching polynomial ``S(r)``. Because ``u(r) < 0`` and ``S'(r) < 0``, the extra term ``-u(r)S'(r) < 0`` injects a compensating attractive force bump inside ``[r_{\text{sw}}, r_c]`` that mimics the unshifted cutoff impulse (``\gamma^* \approx 0.46``), yet still misses the entire ``r > r_c`` dispersion tail (``-44\%`` below full LJ).

### Slab Centering & Interfacial Coexistence Fit

To eliminate Brownian center-of-mass drift along ``z`` before binning local densities ``\rho(z)``, every snapshot is wrapped relative to its periodic circular center of mass:

```math
z_{\text{com}} = \frac{L_z}{2\pi}\operatorname{atan2}\!\left(\sum_{i=1}^{N} w_i \sin\frac{2\pi z_i}{L_z},\;\sum_{i=1}^{N} w_i \cos\frac{2\pi z_i}{L_z}\right),
```

and fitted to the symmetric hyperbolic-tangent coexistence profile to extract the bulk liquid density ``\rho_l``, vapor density ``\rho_v``, Gibbs dividing surface ``z_0``, and interfacial thickness ``d``:

```math
\rho(z) = \frac{\rho_l + \rho_v}{2} - \frac{\rho_l - \rho_v}{2}\tanh\!\left(\frac{2(|z| - z_0)}{d}\right).
```

---

## 2. `ParticleDynamics v1.0.0` API Walkthrough

### Empirical Tuning & Standalone `DispersionESP` (Part A — LJ Slab)

`tune_dispersion` evaluates a candidate `DispersionESP` descriptor directly on the GPU against a tight reference at the same `real_cutoff` and returns the coarsest mesh meeting `target`:

```julia
tuned = tune_dispersion(st, DispersionESP(real_cutoff=2.5); target=1e-4)
# LJ_slab (12x12x36, rc=2.5): tol=1e-4, mesh=(28, 28, 84), rel_force_err=6.06e-5
# LJ_slab (12x12x36, rc=3.5): tol=1e-2, mesh=(14, 14, 40), rel_force_err=2.10e-5
```

Attaching `tuned.force` alongside `LennardJones` on `ClusterPairList(force_accumulation=:fixed64)` activates exact periodic ``1/r^6`` lattice dispersion with associative, bitwise-reproducible 64-bit fixed-point slot accumulation in `Float32`:

```julia
forces = Force[
    LennardJones(
        epsilon=1.0, sigma=1.0, cutoff=2.5,
        pairs=:neighborlist,
        neighborlist=ClusterPairList(buffer=0.30, force_accumulation=:fixed64),
        vdw_modifier=:none,
    ),
    tuned.force,   # standalone DispersionESP on uncharged LJ
]
sim = Simulation(
    sys;
    groups=Groups(allp),
    observables=[ThermodynamicObservable(allp; name=:thermo), PressureObservable(name=:press)],
    precision=:f32,
    integrator=Integrator(
        dt=0.005,
        scheme=BAOABFast(),
        forces=forces,
        methods=[Langevin(allp; gamma=0.5, kT=0.85)],
    ),
)
```

For truncated comparisons at `rc = 2.5 σ`, switching `vdw_modifier` between `:none`, `:force_switch`, and `:potential_switch` requires changing only a single keyword argument on `LennardJones`.

### Automatic Fused Dual-Mesh `(q, √c₆)` `C²-ESP` + `DispersionESP` (Part B — SPC/E Water)

When `ESP(continuity=:c2)` and `DispersionESP` are combined in the same force list without pinning conflicting meshes or windows, `Workflow.compile_forces` automatically co-grids them onto a shared ``C^2`` prolate mesh and activates the fused dual-mesh ``(q, \sqrt{c_6})`` spread/FFT/gather pipeline in `ClusterBackend`:

```julia
pt = PairTable(
    sigma=[0.316557, 0.0],
    epsilon=[0.650629, 0.0],
    cutoff=[rc, rc],
    type_names=[:O, :H],
)
forces = Force[
    LennardJones(
        pair_table=pt,
        pairs=:neighborlist,
        neighborlist=ClusterPairList(buffer=0.12, force_accumulation=:fixed64),
        vdw_modifier=:none,
    ),
    ESP(coulomb_prefactor=138.93545764498226, real_cutoff=rc, tolerance=1e-4, continuity=:c2),
    DispersionESP(real_cutoff=rc, tolerance=1e-4),
]
sim = Simulation(
    sys;
    groups=Groups(allp),
    observables=[thermo, press],
    precision=:f32,
    integrator=Integrator(
        dt=0.002,
        scheme=VelocityVerlet(),
        forces=forces,
        methods=[ConstantVolume(allp; thermostat=CSVR(kT=kB * 300.0, tau=0.2))],
        constraints=[RigidWaterConstraint(waters; oh=0.1, hh=0.1632993161855452, settle_mode=:df64)],
    ),
)
```

Between observable samples (`sample_every = 50` steps), GPU-batched `step_many!(st, spec, dt, 49; compute_energy=false)` runs inside captured CUDA graphs with zero host synchronization, followed by a single `step!(st, spec, dt; compute_energy=true)` step and `sample_observable(sim, press; fields=[:pressure, :pressure_tensor, :surface_tension, :box])`.

> [!NOTE]
> **Half-step CSVR shadow temperature in rigid water at ``\Delta t = 2\text{ fs}``:** `ParticleDynamics`'s `CSVR` thermostats the leapfrog half-step kinetic energy ``K(t + \Delta t/2)`` (matching GROMACS's `v-rescale` leapfrog convention) so that the *configurational* temperature is exact at ``300.0\text{ K}`` rather than overheated by high-frequency water librations (``\tilde{\nu} \approx 650\text{ cm}^{-1}``). As established in Tutorial T02, the reported full-step velocity-Verlet kinetic temperature therefore sits cleanly at ``T_{\text{full}} = 297.8 \pm 0.1\text{ K}`` (``\approx T(1 - \omega_{\text{lib}}^2\Delta t^2/8)``) while reproducing the exact ``300\text{ K}`` bulk SPC/E liquid density (``\rho_l = 996.5 \pm 1.3\text{ kg/m}^3`` vs. ``997\text{ kg/m}^3``).

---

## 3. Results & Visual Verification

### Part A — Lennard-Jones Liquid–Vapor Slab (``T^* = 0.85``)

![Lennard-Jones slab surface tension, cumulative convergence, and coexistence density profiles with standalone DispersionESP](../assets/tutorials/t06_lj_slab_ljpme.png)

- **Severe truncation bias vs. cutoff-independent `DispersionESP` (Panel a):** At ``r_c = 2.5\,\sigma``, sharp truncation (`:none`) yields ``\gamma^* = 0.296 \pm 0.017`` (**``-63.8\%``** below full-range LJPME, matching Trokhymchuk & Alejandre 1999's mechanical-virial shifted-LJ result ``\approx 0.30\text{–}0.34``); `:force_switch` drops further to ``0.228 \pm 0.010``; and `:potential_switch` recovers the cutoff impulse to ``0.460 \pm 0.020`` (still **``-43.7\%``** too low). Even extending the cutoff to ``r_c = 4.0\,\sigma`` leaves a **``-22.9\%``** systematic error (``\gamma^* = 0.630 \pm 0.020``). By contrast, standalone **`DispersionESP`** produces **cutoff-independent** surface tensions at ``r_c = 2.5\,\sigma`` (``0.833 \pm 0.015``) and ``r_c = 3.5\,\sigma`` (``0.802 \pm 0.021``, difference ``0.031 \pm 0.026``, ``1.2\sigma``), matching full-range LJ literature (``\gamma^* \approx 0.78\text{–}0.84``, Potoff & Panagiotopoulos 2000; Vega & de Miguel 2007; Isele-Holder et al. 2012).
- **Clean statistical convergence across ``800\,\tau_{\text{LJ}}`` (Panel b):** All six cumulative running means ``\bar{\gamma}^*(t)`` plateau cleanly over ``160{,}000`` production steps, with `LJPME` (``r_c = 2.5`` and ``3.5\,\sigma``) converging inside the full-LJ reference band while all four truncated/switched schemes converge to distinct, biased plateaus.
- **Coexistence densities & vapor-phase structure (Panel c):** `DispersionESP` gives cutoff-independent coexistence densities (``\rho_l^* = 0.7742 \pm 0.0013`` at ``r_c = 2.5`` vs. ``0.7734 \pm 0.0011`` at ``r_c = 3.5``, ``\Delta = 0.0008``; ``\rho_v^* = 0.0089\text{–}0.0110``; interfacial width ``d = 2.14\text{ vs. }2.12\,\sigma``), matching full-LJ coexistence (``\rho_l^* = 0.776``, ``\rho_v^* = 0.010``). Truncated ``r_c = 2.5\,\sigma`` expands the liquid to ``\rho_l^* = 0.697`` (`:none`) / ``0.672`` (`:force_switch`), inflates vapor density ``3\text{–}4\times`` (``\rho_v^* = 0.029\text{–}0.039``, inset), and broadens the interface to ``2.79\text{–}3.02\,\sigma``.

### Part B — SPC/E Rigid Water Liquid–Vapor Slab (``T = 300\text{ K}``, ``\Delta t = 2\text{ fs}``)

![SPC/E rigid water slab surface tension, cumulative convergence, and mass density profile with fused dual-mesh C2-ESP and DispersionESP](../assets/tutorials/t06_spce_water_ljpme.png)

- **Cutoff-independent water surface tension down to ``r_c = 0.70\text{ nm}`` (Panels a & b):** Truncating oxygen–oxygen LJ dispersion at ``r_c = 0.90\text{ nm}`` underestimates SPC/E surface tension at ``\gamma = 54.84 \pm 0.96\text{ mN/m}`` (**``-12.1\%``**, or ``-7.5\text{ mN/m}``, a ``5.3\sigma`` systematic bias). Increasing the cutoff to ``r_c = 1.20\text{ nm}`` raises ``\gamma`` to ``58.26 \pm 0.80\text{ mN/m}`` (still ``-6.6\%`` / ``3.1\sigma`` below full-range). Activating the **fused dual-mesh ``(q, \sqrt{c_6})`` `ESP(continuity=:c2)` + `DispersionESP`** pipeline eliminates the cutoff error completely: **``r_c = 0.70\text{ nm}`` yields ``62.37 \pm 1.09\text{ mN/m}`` and ``r_c = 0.90\text{ nm}`` yields ``62.38 \pm 1.03\text{ mN/m}``** (``\Delta = 0.013 \pm 1.50\text{ mN/m}``, visually superposed across ``1.2\text{ ns}`` in Panel b), reproducing **Vega & de Miguel (2007)** (``63.6 \pm 1.5\text{ mN/m}``), **Isele-Holder et al. (2012)** (``62\text{–}64\text{ mN/m}``), and **Wennberg et al. (2013)** (``63\text{–}64\text{ mN/m}``).
- **Exact bulk liquid water core density (Panel c & inset):** Truncated ``r_c = 0.90\text{ nm}`` underestimates the slab liquid core density by ``-12\text{ kg/m}^3`` (``985.1 \pm 1.0\text{ kg/m}^3``), and ``r_c = 1.20\text{ nm}`` remains low (``992.9 \pm 2.2\text{ kg/m}^3``). Dual-mesh `DispersionESP` recovers the exact bulk SPC/E density independently of cutoff: ``995.6 \pm 1.1\text{ kg/m}^3`` (``r_c = 0.70\text{ nm}``) and ``996.5 \pm 1.3\text{ kg/m}^3`` (``r_c = 0.90\text{ nm}``), with sharp Gibbs interfaces at ``z_0 = \pm 1.46\text{ nm}`` (``d = 0.30\text{ nm}``).
- **Rigorous numerical invariants:** Across all ``2.4\text{ ns}`` of dual-mesh production (`4.8 ns` total across all 4 water runs) at `717–1,269 ns/day` on an RTX A5000, `RigidWaterConstraint(settle_mode=:df64)` holds ``\max|\Delta r_{\text{OH}}| \le 2.25 \times 10^{-7}\text{ nm}`` and ``\max|\Delta r_{\text{HH}}| \le 2.30 \times 10^{-7}\text{ nm}`` (strictly ``< 10^{-6}\text{ nm}``), `PressureObservable` matches ``\frac{L_z}{2}(P_{zz} - \frac{1}{2}(P_{xx} + P_{yy}))`` to ``0.00\text{e}+00``, and `0` NaNs occur.

---

## 4. Quantitative Production Summary

Measured on an **NVIDIA RTX A5000** (`Float32`, `ClusterPairList(force_accumulation=:fixed64)`), with 8-block standard errors of the mean.

### Part A — Lennard-Jones Slab (``T^* = 0.85``, ``N = 1{,}400``, ``12 \times 12 \times 36\,\sigma^3``, ``\Delta t = 0.005\,\tau``, ``800\,\tau`` prod.)

| Configuration | ``r_c / \sigma`` | Mesh | ``\gamma^*`` | ``T^*`` | ``\rho_l^*`` | ``\rho_v^*`` | ``d / \sigma`` | Throughput |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Truncated (`:force_switch`) | 2.50 | — | ``0.228 \pm 0.010`` | ``0.8491 \pm 0.0010`` | ``0.6723 \pm 0.0011`` | ``0.0386 \pm 0.0003`` | 3.02 | 17,710 steps/s |
| Truncated (`:none`) | 2.50 | — | ``0.296 \pm 0.017`` | ``0.8493 \pm 0.0010`` | ``0.6967 \pm 0.0010`` | ``0.0288 \pm 0.0003`` | 2.79 | 10,396 steps/s |
| Truncated (`:potential_switch`) | 2.50 | — | ``0.460 \pm 0.020`` | ``0.8476 \pm 0.0009`` | ``0.7364 \pm 0.0007`` | ``0.0195 \pm 0.0001`` | 2.36 | 17,615 steps/s |
| Truncated (`:none`) | 4.00 | — | ``0.630 \pm 0.020`` | ``0.8485 \pm 0.0009`` | ``0.7585 \pm 0.0012`` | ``0.0128 \pm 0.0002`` | 2.19 | 16,440 steps/s |
| **`DispersionESP` (`LJPME`)** | **2.50** | **``28\times 28\times 84``** | **``0.833 \pm 0.015``** | **``0.8493 \pm 0.0008``** | **``0.7742 \pm 0.0013``** | **``0.0089 \pm 0.0002``** | **2.14** | **15,090 steps/s** |
| **`DispersionESP` (`LJPME`)** | **3.50** | **``14\times 14\times 40``** | **``0.802 \pm 0.021``** | **``0.8489 \pm 0.0009``** | **``0.7734 \pm 0.0011``** | **``0.0110 \pm 0.0001``** | **2.12** | **15,163 steps/s** |
| *Literature (full LJ, ``T^*=0.85``)* | *``\infty``* | — | *``0.78\text{–}0.84``* | *``0.850``* | *``0.776``* | *``0.010``* | *``\approx 2.1``* | — |

### Part B — SPC/E Rigid Water Slab (``T = 300\text{ K}``, ``1{,}000\text{ H}_2\text{O}``, ``3.2 \times 3.2 \times 9.6\text{ nm}^3``, ``\Delta t = 2\text{ fs}``, ``1.2\text{ ns}`` prod.)

| Configuration | ``r_c`` (nm) | Dual-Mesh | Mesh | ``\gamma`` (mN/m) | ``\rho_l`` (kg/m³) | ``\max\lvert\Delta r_{\text{OH}}\rvert`` (nm) | Throughput |
|---|---:|---|---|---:|---:|---:|---:|
| Truncated LJ + `C²-ESP` | 0.90 | `false` | ``18\times 18\times 49`` | ``54.84 \pm 0.96`` | ``985.1 \pm 1.0`` | ``1.62\times 10^{-7}`` | 1,269 ns/day |
| Truncated LJ + `C²-ESP` | 1.20 | `false` | ``14\times 14\times 40`` | ``58.26 \pm 0.80`` | ``992.9 \pm 2.2`` | ``1.35\times 10^{-7}`` | 1,184 ns/day |
| **Dual-mesh `C²-ESP` + `DispersionESP`** | **0.70** | **`true`** | **``27\times 27\times 80``** | **``62.37 \pm 1.09``** | **``995.6 \pm 1.1``** | **``2.25\times 10^{-7}``** | **773 ns/day** |
| **Dual-mesh `C²-ESP` + `DispersionESP`** | **0.90** | **`true`** | **``21\times 21\times 63``** | **``62.38 \pm 1.03``** | **``996.5 \pm 1.3``** | **``2.06\times 10^{-7}``** | **717 ns/day** |
| *Vega & de Miguel (2007) / Wennberg (2013)* | *``\infty``* | — | — | *``63.6 \pm 1.5`` / ``62\text{–}64``* | *``997``* | — | — |

### Validation & Tuning Audit

| Validation Metric | Measured (`ParticleDynamics v1.0.0`) | Target / Reference | Status |
|---|---|---|---|
| `tune_dispersion` force error (LJ `2.5` / `3.5 σ`) | ``6.06\times 10^{-5}`` / ``2.10\times 10^{-5}`` | ``\le 1.0\times 10^{-4}`` | PASS |
| `tune_dispersion` force error (SPC/E `0.70` / `0.90 nm`) | ``3.76\times 10^{-5}`` / ``8.65\times 10^{-6}`` | ``\le 1.0\times 10^{-4}`` | PASS |
| LJ `DispersionESP` cutoff invariance ``\lvert\gamma^*(2.5) - \gamma^*(3.5)\rvert`` | ``0.031 \pm 0.026`` (``1.2\sigma``) | Within statistical error | PASS |
| LJ `DispersionESP` density invariance ``\lvert\rho_l^*(2.5) - \rho_l^*(3.5)\rvert`` | ``0.0008 \pm 0.0017`` | ``\le 0.010`` | PASS |
| LJ truncation underestimation (`2.5 σ :none` / `:pswitch` / `4.0 σ`) | ``-63.8\%`` / ``-43.7\%`` / ``-22.9\%`` | Severe bias vs. full LJ | PASS |
| SPC/E dual-mesh `(q, √c₆)` activation (`0.70` & `0.90 nm`) | `dual = true` (both) | `true` | PASS |
| SPC/E `DispersionESP` cutoff invariance ``\lvert\gamma(0.70) - \gamma(0.90)\rvert`` | ``0.013 \pm 1.50\text{ mN/m}`` (``0.01\sigma``) | Within statistical error | PASS |
| SPC/E `rc = 0.90 nm` truncation error vs. dual-mesh `LJPME` | ``-12.1\%`` (``-7.5\text{ mN/m}``, ``5.3\sigma``) | ``9\text{–}22\%`` bias | PASS |
| SPC/E `SETTLE` geometry (``\max\lvert\Delta r_{\text{OH}}\rvert``, ``\max\lvert\Delta r_{\text{HH}}\rvert``) | ``2.25\times 10^{-7}``, ``2.30\times 10^{-7}\text{ nm}`` | ``< 10^{-6}\text{ nm}`` | PASS |
| `PressureObservable` identity error & NaN count (all 10 runs) | ``0.00\text{e}+00``, `0` NaNs | ``< 10^{-4}``, `0` NaNs | PASS |

---

## 5. Running the Tutorial

```bash
# Quick GPU smoke verification (N=384 LJ + 256 H2O SPC/E)
TUTORIAL_FAST=1 julia --project tutorials/T06_ljpme_surface_tension/run.jl
TUTORIAL_FAST=1 julia --project tutorials/T06_ljpme_surface_tension/analyze.jl

# Full production validation (N=1400 LJ over 800 tau + 1000 H2O SPC/E over 1.2 ns)
julia --project tutorials/T06_ljpme_surface_tension/run.jl
julia --project tutorials/T06_ljpme_surface_tension/analyze.jl

# Regenerate 300-DPI documentation figures
python3 tutorials/T06_ljpme_surface_tension/plot.py
```

---

## References

1. A. Trokhymchuk & J. Alejandre, *"Computer simulations of liquid/vapor interface in Lennard-Jones fluids: Some questions and answers,"* *J. Chem. Phys.* **111**, 8510–8523 (1999).
2. J. J. Potoff & A. Z. Panagiotopoulos, *"Surface tension of the three-dimensional Lennard-Jones fluid from histogram-reweighting Monte Carlo simulations,"* *J. Chem. Phys.* **112**, 6411–6415 (2000).
3. C. Vega & E. de Miguel, *"Surface tension of the most popular models of water by using the test-area simulation method,"* *J. Chem. Phys.* **126**, 154707 (2007).
4. R. E. Isele-Holder, W. Mitchell & A. E. Ismail, *"Development and application of a particle-particle particle-mesh Ewald method for dispersion interactions,"* *J. Chem. Phys.* **137**, 174107 (2012).
5. C. L. Wennberg, T. Murtola, B. Hess & E. Lindahl, *"Lennard-Jones lattice summation in bilayer simulations has critical effects on surface tension and lipid properties,"* *J. Chem. Theory Comput.* **9**, 3527–3537 (2013).
