# Tutorial T06: Liquid–Vapor Surface Tension with `DispersionESP` (`LJPME`)

**Scripts:** [`tutorials/T06_ljpme_surface_tension/run.jl`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T06_ljpme_surface_tension/run.jl) · [`analyze.jl`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T06_ljpme_surface_tension/analyze.jl) · [`plot.py`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T06_ljpme_surface_tension/plot.py)

In a homogeneous bulk liquid, truncating the attractive ``-C_6 / r^6`` Lennard-Jones dispersion tail at a finite cutoff ``r_c`` can be repaired *a posteriori* with an isotropic analytic tail correction assuming ``g(r) = 1`` for ``r > r_c``. At a **liquid–vapor interface**, however, the local density drops by two to three orders of magnitude across a few molecular diameters, breaking translational invariance along the surface normal (``z``). Standard isotropic bulk tail corrections are invalid across such interfaces: without an inhomogeneous long-range treatment, truncating dispersion lowers the effective critical temperature ``T_c``, thins the liquid core, inflates the vapor pressure, broadens the interface, and systematically **underestimates the liquid–vapor surface tension ``\gamma``** by 10–60%, even at extended cutoffs (``r_c = 4.0\,\sigma`` for simple liquids or ``r_c = 1.20\text{ nm}`` for water). While slab-specific inhomogeneous tail corrections exist for planar 1D density profiles (**Blokhuis et al. 1995**; **Janeček 2006**), **Lennard-Jones Particle Mesh Ewald (`DispersionESP` / LJPME)** evaluates the full 3D periodic ``-C_6/r^6`` lattice sum directly without assuming planar slab symmetry, applying equally to droplets, curved bilayers, pores, and arbitrary heterogeneous geometries.

This tutorial reproduces interfacial dispersion benchmarks from **Trokhymchuk & Alejandre (1999)**, **Vega & de Miguel (2007)**, **Isele-Holder, Mitchell & Ismail (2012)**, and **Wennberg et al. (2013)** across both a reduced-unit Lennard-Jones slab and an atomistic SPC/E rigid water slab, exercising the `ParticleDynamics v1.2.0` long-range dispersion and slab-interface stack:

1. **Standalone `DispersionESP` (`LJPME`) on uncharged Lennard-Jones fluids:** ``C^2``-continuous prolate lattice summation of the full periodic ``-C_6/r^6`` sum (including the ``k = 0`` mode in energy and diagonal virial), restoring cutoff-independent surface tension and coexistence densities across ``r_c = 2.5\,\sigma`` and ``3.5\,\sigma``.
2. **Automatic co-gridded fused dual-mesh ``(q, \sqrt{c_6})`` `ESP(continuity=:c2)` + `DispersionESP`:** Sharing one ``C^2`` prolate mesh, `B2ProlateWindow`, and `CompactFFT` pipeline between electrostatics and dispersion on SPC/E rigid water (`4,149–4,473 steps/s` for `1,000` waters on an RTX A5000, with single-tile `P = 4..6` dual-mesh kernels and heavy-atom compaction in `v1.2.0`), delivering cutoff-independent ``\gamma = 62.37 \pm 1.09`` and ``62.38 \pm 1.03\text{ mN/m}`` down to ``r_c = 0.70\text{ nm}``.
3. **Empirical force-accuracy tuning via `tune_dispersion`:** Measuring the relative RMS force error against a tight reference on the GPU and selecting the coarsest mesh satisfying ``\varepsilon_F \le 10^{-4}``.
4. **Lennard-Jones cutoff modifiers (`vdw_modifier = :none`, `:force_switch`, `:potential_switch`)**, non-cubic `1:1:3` slab geometry, **`PressureObservable`** (`:surface_tension`), **`ClusterPairList(force_accumulation=:fixed64)`**, **`RigidWaterConstraint` (`SETTLE`, `:df64`)**, **`BAOABFast`**, **`CSVR`**, and GPU-batched **`step_many!`**.

## Trajectory Visualization

```@raw html
<figure class="pd-media-card">
  <video autoplay loop muted playsinline controls preload="metadata">
    <source src="../assets/tutorials/t06_movie.mp4" type="video/mp4">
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

where ``W_{\alpha\beta}`` is the full configurational virial tensor combining short-range pair virials, reciprocal-space electrostatic and dispersion virials, the ``k = 0`` dispersion virial (``-\frac{1}{2}\hat{\Phi}_6(0)(\sum_i \sqrt{c_{6,i}})^2 / V\,\delta_{\alpha\beta}``), and (for rigid water) the holonomic `SETTLE` constraint virial.

In `ParticleDynamics`, `PressureObservable` computes `:surface_tension` directly from `total_configurational_virial(st)` and the instantaneous kinetic tensor. In GROMACS units (``\text{nm}``, ``\text{kJ}\cdot\text{mol}^{-1}``, ``\text{u}``, ``\text{ps}``), surface tension converts to ``\text{mN}\cdot\text{m}^{-1}`` via:

```math
1\;\frac{\text{kJ}}{\text{mol}\cdot\text{nm}^2} = \frac{10^{21}}{N_A}\;\text{N}\cdot\text{m}^{-1} = \frac{10^{24}}{N_A}\;\text{mN}\cdot\text{m}^{-1} = 1.6605390666\;\text{mN}\cdot\text{m}^{-1}.
```

### Why `vdw_modifier` Alone Cannot Fix Truncation (and LJPME vs. Slab Tail Corrections)

Splitting ``-c_6/r^6`` into a ``C^2``-smooth short-range kernel inside ``r_c`` and a smooth periodic reciprocal mesh (`DispersionESP`) retains the full ``r > r_c`` attractive tail in 3D without assuming planar symmetry. By contrast, analytical or on-the-fly slab tail corrections (**Blokhuis et al. 1995**; **Janeček 2006**) integrate the omitted dispersion tail over a 1D planar density profile ``\rho(z)`` and therefore rely on a fixed planar interface normal, whereas modifying the cutoff without any long-range summation alters the interfacial physics in distinct ways:

- **`:none` (sharp truncation at ``r_c = 2.5\,\sigma``):** Forces vanish discontinuously at ``r_c``, so the mechanical virial equals that of the truncated-and-shifted potential (omitting the impulsive ``\delta(r - r_c)`` contribution) and drops ``T_c^*`` from ``1.312`` to ``1.085``, slashing ``\gamma^*(T^* = 0.85)`` to ``\approx 0.30\text{–}0.34`` (Trokhymchuk & Alejandre 1999).
- **`:force_switch` (``r_{\text{sw}} = 0.85\,r_c = 2.125\,\sigma``):** Smoothly tapers the attractive force to zero over ``[r_{\text{sw}}, r_c]``, removing even more attraction and suppressing ``\gamma^*`` further (``\approx 0.23``).
- **`:potential_switch` (``r_{\text{sw}} = 0.85\,r_c = 2.125\,\sigma``):** Multiplies ``u(r)`` by a ``C^2`` switching polynomial ``S(r)``. Because ``u(r) < 0`` and ``S'(r) < 0``, the extra term ``-u(r)S'(r) < 0`` injects a compensating attractive force bump inside ``[r_{\text{sw}}, r_c]`` that mimics the unshifted cutoff impulse (``\gamma^* \approx 0.46``), yet still misses the entire ``r > r_c`` dispersion tail (``-44\%`` below full LJ).

### Lateral Finite-Size & Capillary-Wave Considerations

Finite lateral cross-sections ``(L_x, L_y)`` introduce two well-studied interfacial effects (**Orea, López-Lemus & Alejandre 2005**; **Vega & de Miguel 2007**; **Biscay et al. 2009**):

1. **Oscillatory finite-area effects in ``\gamma(L_x)``:** For narrow slabs (``L_x \lesssim 8\text{–}10\,\sigma``), periodic correlations along the interface induce oscillatory deviations in ``\gamma``. Our SPC/E water slab uses ``L_x = L_y = 3.2\,\text{nm} \approx 10.1\,\sigma_O`` (and ``L_x = 12\,\sigma`` for LJ), placing it just above the onset of the plateau; residual finite-area shifts of ``\sim 1\text{–}2\,\text{mN/m}`` relative to larger cross-sections (``L_x \ge 4\text{–}5\,\text{nm}``) remain within our statistical precision (and consistent with Vega & de Miguel 2007: ``62.38 \pm 1.03`` vs. ``63.6 \pm 1.5\,\text{mN/m}``, ``\Delta = -1.22 \pm 1.82\,\text{mN/m}``, ``0.67\sigma``).
2. **Capillary-wave broadening of the interfacial width ``d``:** Thermal capillary waves broaden the measured apparent width ``d`` logarithmically with lateral box size, ``d^2 \approx d_0^2 + \frac{k_B T}{2\pi\gamma}\ln(L_x / \xi_b)``, so reported widths ``d`` (`2.12–2.14 σ` for LJ, `0.30 nm` for SPC/E) are specific to the simulated lateral area ``L_x \times L_y``.

### Slab Centering & Interfacial Coexistence Fit

To eliminate Brownian center-of-mass drift along ``z`` before binning local densities ``\rho(z)``, every snapshot is wrapped relative to its periodic circular center of mass:

```math
z_{\text{com}} = \frac{L_z}{2\pi}\operatorname{atan2}\!\left(\sum_{i=1}^{N} w_i \sin\frac{2\pi z_i}{L_z},\;\sum_{i=1}^{N} w_i \cos\frac{2\pi z_i}{L_z}\right),
```

and fitted to the symmetric hyperbolic-tangent coexistence profile to extract the bulk liquid density ``\rho_l``, vapor density ``\rho_v``, Gibbs dividing surface ``z_0``, and apparent interfacial thickness ``d``:

```math
\rho(z) = \frac{\rho_l + \rho_v}{2} - \frac{\rho_l - \rho_v}{2}\tanh\!\left(\frac{2(|z| - z_0)}{d}\right).
```

---

## 2. `ParticleDynamics` API Walkthrough

### Empirical Tuning & Standalone `DispersionESP` (Part A: LJ Slab)

`tune_dispersion` evaluates a candidate `DispersionESP` descriptor directly on the GPU against a tight reference at the same `real_cutoff` and returns the coarsest mesh meeting `target`:

```julia
tuned = tune_dispersion(st, DispersionESP(real_cutoff=2.5); target=1e-4)
# LJ_slab (12x12x36, rc=2.5): tol=1e-4, mesh=(28, 28, 84), rel_force_err=6.06e-5
# LJ_slab (12x12x36, rc=3.5): tol=1e-2, mesh=(14, 14, 40), rel_force_err=2.10e-5
```

Attaching `tuned.force` alongside `LennardJones` on `ClusterPairList(force_accumulation=:fixed64)` activates periodic ``1/r^6`` lattice dispersion with associative 64-bit fixed-point slot accumulation in `Float32`:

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

### Automatic Fused Dual-Mesh `(q, √c₆)` `C²-ESP` + `DispersionESP` (Part B: SPC/E Water)

When `ESP(continuity=:c2)` and `DispersionESP` are combined in the same force list without pinning conflicting meshes or windows, `Workflow.compile_forces` automatically co-grids them onto a shared ``C^2`` prolate mesh and activates the fused dual-mesh ``(q, \sqrt{c_6})`` spread/FFT/gather pipeline in `ClusterBackend`:

```julia
pt = PairTable(
    sigma=[0.316557, 0.0],
    epsilon=[0.650194, 0.0],   # harmonized GROMACS spce.itp value (matching T04/T05/T07/T14)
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

*(Parameter harmonization note: the recorded production runs in Section 4 were executed with `SPCE_EPS_KJ = 0.650629 kJ/mol`, which is `+0.067%` above the `0.650194 kJ/mol` value used in Tutorials T04, T05, T07, and T14; `run.jl` has been harmonized to `0.650194 kJ/mol`. This `+0.067%` difference shifts bulk liquid density by `< 1e-4 g/cm³`, well below the `±1.1 kg/m³` statistical error.)*

Between observable samples (`sample_every = 50` steps), GPU-batched `step_many!(st, spec, dt, 49; compute_energy=false)` runs inside captured CUDA graphs with zero host synchronization, followed by a single `step!(st, spec, dt; compute_energy=true)` step and `sample_observable(sim, press; fields=[:pressure, :pressure_tensor, :surface_tension, :box])`.

!!! note "Half-step CSVR shadow temperature in rigid water (Δt = 2 fs)"
    `CSVR` in `ParticleDynamics` thermostats the leapfrog half-step kinetic energy ``K(t + \Delta t/2)`` (matching GROMACS's `v-rescale` leapfrog convention) so that the configurational temperature targets ``300.0\text{ K}`` rather than overheating high-frequency water librations (``\tilde{\nu} \approx 650\text{ cm}^{-1}``). As established in Tutorial T02, the reported full-step Velocity-Verlet kinetic temperature therefore sits at ``T_{\text{full}} = 297.8 \pm 0.1\text{ K}`` (``\approx T(1 - \omega_{\text{lib}}^2\Delta t^2/8)``), while the LJPME slab liquid core density reaches ``\rho_l = 996.5 \pm 1.3\text{ kg/m}^3``.

---

## 3. Results & Visual Verification

### Part A: Lennard-Jones Liquid–Vapor Slab (T* = 0.85)

![Lennard-Jones slab surface tension, cumulative convergence, and coexistence density profiles with standalone DispersionESP](../assets/tutorials/t06_lj_slab_ljpme.png)

- **Truncation bias vs. cutoff-independent `DispersionESP` (Panel a):** At ``r_c = 2.5\,\sigma``, sharp truncation (`:none`) yields ``\gamma^* = 0.296 \pm 0.017`` (``-63.8\%`` below full-range LJPME, consistent with Trokhymchuk & Alejandre 1999's mechanical-virial shifted-LJ result ``\approx 0.30\text{–}0.34``); `:force_switch` drops further to ``0.228 \pm 0.010``; and `:potential_switch` recovers the cutoff impulse to ``0.460 \pm 0.020`` (still ``-43.7\%`` below full LJ). Even extending the cutoff to ``r_c = 4.0\,\sigma`` leaves a ``-22.9\%`` systematic error (``\gamma^* = 0.630 \pm 0.020``). By contrast, standalone **`DispersionESP`** produces cutoff-independent surface tensions at ``r_c = 2.5\,\sigma`` (``0.833 \pm 0.015``) and ``r_c = 3.5\,\sigma`` (``0.802 \pm 0.021``, difference ``\Delta = +0.031 \pm 0.026``, ``1.20\sigma``), consistent with full-range LJ literature (``\gamma^* \approx 0.78\text{–}0.84``, Potoff & Panagiotopoulos 2000; Vega & de Miguel 2007; Isele-Holder et al. 2012).
- **Statistical convergence across ``800\,\tau_{\text{LJ}}`` (Panel b):** All six cumulative running means ``\bar{\gamma}^*(t)`` plateau over ``160{,}000`` production steps, with `LJPME` (``r_c = 2.5`` and ``3.5\,\sigma``) converging inside the full-LJ reference band while all four truncated/switched schemes converge to distinct, lower plateaus.
- **Coexistence densities & vapor-phase structure (Panel c):** `DispersionESP` gives cutoff-independent coexistence densities (``\rho_l^* = 0.7742 \pm 0.0013`` at ``r_c = 2.5`` vs. ``0.7734 \pm 0.0011`` at ``r_c = 3.5``, ``\Delta = +0.0008 \pm 0.0017``, ``0.47\sigma``; ``\rho_v^* = 0.0089\text{–}0.0110``; interfacial width ``d = 2.14\text{ vs. }2.12\,\sigma``), consistent with full-LJ coexistence (``\rho_l^* = 0.776``, ``\rho_v^* = 0.010``). Truncated ``r_c = 2.5\,\sigma`` expands the liquid to ``\rho_l^* = 0.697`` (`:none`) / ``0.672`` (`:force_switch`), inflates vapor density ``3\text{–}4\times`` (``\rho_v^* = 0.029\text{–}0.039``, inset), and broadens the interface to ``2.79\text{–}3.02\,\sigma``.

### Part B: SPC/E Rigid Water Liquid–Vapor Slab (T = 300 K, Δt = 2 fs)

![SPC/E rigid water slab surface tension, cumulative convergence, and mass density profile with fused dual-mesh C2-ESP and DispersionESP](../assets/tutorials/t06_spce_water_ljpme.png)

- **Cutoff-independent water surface tension down to ``r_c = 0.70\text{ nm}`` (Panels a & b):** Truncating oxygen–oxygen LJ dispersion at ``r_c = 0.90\text{ nm}`` underestimates SPC/E surface tension at ``\gamma = 54.84 \pm 0.96\text{ mN/m}`` (``\Delta = -7.54 \pm 1.41\text{ mN/m}``, ``-12.1\%``, ``5.36\sigma`` below LJPME at ``r_c = 0.90\text{ nm}``). Increasing the cutoff to ``r_c = 1.20\text{ nm}`` raises ``\gamma`` to ``58.26 \pm 0.80\text{ mN/m}`` (still ``\Delta = -4.12 \pm 1.30\text{ mN/m}``, ``-6.6\%``, ``3.16\sigma`` below LJPME). Activating the **fused dual-mesh ``(q, \sqrt{c_6})`` `ESP(continuity=:c2)` + `DispersionESP`** pipeline removes the cutoff dependence: ``r_c = 0.70\text{ nm}`` yields ``62.37 \pm 1.09\text{ mN/m}`` and ``r_c = 0.90\text{ nm}`` yields ``62.38 \pm 1.03\text{ mN/m}`` (``\Delta = -0.01 \pm 1.50\text{ mN/m}``, ``0.01\sigma``), consistent with **Vega & de Miguel (2007)** (``63.6 \pm 1.5\text{ mN/m}``, ``\Delta = -1.22 \pm 1.82\text{ mN/m}``, ``0.67\sigma``), **Isele-Holder et al. (2012)** (``62\text{–}64\text{ mN/m}``), and **Wennberg et al. (2013)** (``63\text{–}64\text{ mN/m}``).
- **Bulk liquid water core density (Panel c & inset):** Truncated ``r_c = 0.90\text{ nm}`` underestimates the slab liquid core density at ``985.1 \pm 1.0\text{ kg/m}^3``, and ``r_c = 1.20\text{ nm}`` remains low at ``992.9 \pm 2.2\text{ kg/m}^3``. Dual-mesh `DispersionESP` yields cutoff-independent core densities of ``995.6 \pm 1.1\text{ kg/m}^3`` (``r_c = 0.70\text{ nm}``) and ``996.5 \pm 1.3\text{ kg/m}^3`` (``r_c = 0.90\text{ nm}``; ``\Delta = -0.9 \pm 1.7\text{ kg/m}^3``, ``0.53\sigma``), with Gibbs interfaces at ``z_0 = \pm 1.46\text{ nm}`` (``d = 0.30\text{ nm}``). For reference, **experimental liquid water** at ``300\text{ K}`` has ``\rho = 996.5\text{ kg/m}^3``, while **full-dispersion SPC/E bulk density** spans ``994\text{–}998\text{ kg/m}^3`` across literature setups (e.g., Vega & Abascal 2011: ``994\text{ kg/m}^3`` at ``298\text{ K}``; Berendsen et al. 1987: ``998\text{ kg/m}^3`` at ``300\text{ K}``; NIST SRSW: ``998.1\text{ kg/m}^3`` at ``300\text{ K}``, consistent with Tutorials T04 and T07).
- **Software/numerical invariants:** Across all ``2.4\text{ ns}`` of dual-mesh production (`4.8 ns` total across all 4 water runs) at `4,149–7,344 steps/s` on an RTX A5000, `RigidWaterConstraint(settle_mode=:df64)` holds ``\max|\Delta r_{\text{OH}}| \le 2.25 \times 10^{-7}\text{ nm}`` and ``\max|\Delta r_{\text{HH}}| \le 2.30 \times 10^{-7}\text{ nm}`` (software check ``< 10^{-6}\text{ nm}``), `PressureObservable` matches ``\frac{L_z}{2}(P_{zz} - \frac{1}{2}(P_{xx} + P_{yy}))`` to ``0.00\text{e}+00``, and `0` NaNs occur.

---

## 4. Quantitative Production Summary

Measured on an **NVIDIA RTX A5000** (`Float32`, `ClusterPairList(force_accumulation=:fixed64)`), with 8-block standard errors of the mean.

### Part A: Lennard-Jones Slab (T* = 0.85, N = 1,400, 12 × 12 × 36 σ³, Δt = 0.005 τ, 800 τ prod.)

| Configuration | ``r_c / \sigma`` | Mesh | ``\gamma^*`` | ``T^*`` | ``\rho_l^*`` | ``\rho_v^*`` | ``d / \sigma`` | Throughput |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Truncated (`:force_switch`) | 2.50 | — | ``0.228 \pm 0.010`` | ``0.8491 \pm 0.0010`` | ``0.6723 \pm 0.0011`` | ``0.0386 \pm 0.0003`` | 3.02 | 17,710 steps/s |
| Truncated (`:none`) | 2.50 | — | ``0.296 \pm 0.017`` | ``0.8493 \pm 0.0010`` | ``0.6967 \pm 0.0010`` | ``0.0288 \pm 0.0003`` | 2.79 | 10,396 steps/s |
| Truncated (`:potential_switch`) | 2.50 | — | ``0.460 \pm 0.020`` | ``0.8476 \pm 0.0009`` | ``0.7364 \pm 0.0007`` | ``0.0195 \pm 0.0001`` | 2.36 | 17,615 steps/s |
| Truncated (`:none`) | 4.00 | — | ``0.630 \pm 0.020`` | ``0.8485 \pm 0.0009`` | ``0.7585 \pm 0.0012`` | ``0.0128 \pm 0.0002`` | 2.19 | 16,440 steps/s |
| **`DispersionESP` (`LJPME`)** | **2.50** | **``28\times 28\times 84``** | **``0.833 \pm 0.015``** | **``0.8493 \pm 0.0008``** | **``0.7742 \pm 0.0013``** | **``0.0089 \pm 0.0002``** | **2.14** | **15,090 steps/s** |
| **`DispersionESP` (`LJPME`)** | **3.50** | **``14\times 14\times 40``** | **``0.802 \pm 0.021``** | **``0.8489 \pm 0.0009``** | **``0.7734 \pm 0.0011``** | **``0.0110 \pm 0.0001``** | **2.12** | **15,163 steps/s** |
| *Literature (full LJ, ``T^*=0.85``)* | *``\infty``* | — | *``0.78\text{–}0.84``* | *``0.850``* | *``0.776``* | *``0.010``* | *``\approx 2.1``* | — |

### Part B: SPC/E Rigid Water Slab (T = 300 K, 1,000 H₂O, 3.2 × 3.2 × 9.6 nm³, Δt = 2 fs, 1.2 ns prod.)

| Configuration | ``r_c`` (nm) | Dual-Mesh | Mesh | ``\gamma`` (mN/m) | ``\rho_l`` (kg/m³) | ``\max\lvert\Delta r_{\text{OH}}\rvert`` (nm) | Throughput |
|---|---:|---|---|---:|---:|---:|---:|
| Truncated LJ + `C²-ESP` | 0.90 | `false` | ``18\times 18\times 49`` | ``54.84 \pm 0.96`` | ``985.1 \pm 1.0`` | ``1.62\times 10^{-7}`` | 7,344 steps/s |
| Truncated LJ + `C²-ESP` | 1.20 | `false` | ``14\times 14\times 40`` | ``58.26 \pm 0.80`` | ``992.9 \pm 2.2`` | ``1.35\times 10^{-7}`` | 6,852 steps/s |
| **Dual-mesh `C²-ESP` + `DispersionESP`** | **0.70** | **`true`** | **``27\times 27\times 80``** | **``62.37 \pm 1.09``** | **``995.6 \pm 1.1``** | **``2.25\times 10^{-7}``** | **4,473 steps/s** |
| **Dual-mesh `C²-ESP` + `DispersionESP`** | **0.90** | **`true`** | **``21\times 21\times 63``** | **``62.38 \pm 1.03``** | **``996.5 \pm 1.3``** | **``2.06\times 10^{-7}``** | **4,149 steps/s** |
| *SPC/E Literature (300 K)* | *``\infty``* | — | — | *``63.6 \pm 1.5`` / ``62\text{–}64``* | *``994\text{–}998`` (Exp. ``996.5``)* | — | — |

### Software/API Checks vs. Physical Validation

Software and API checks are separated from physical validation metrics:

| Category | Metric | Measured (`ParticleDynamics`) | Target / Literature Reference |
|---|---|---|---|
| **Software check** | `tune_dispersion` force error (LJ `2.5` / `3.5 σ`) | ``6.06\times 10^{-5}`` / ``2.10\times 10^{-5}`` | ``\le 1.0\times 10^{-4}`` |
| **Software check** | `tune_dispersion` force error (SPC/E `0.70` / `0.90 nm`) | ``3.76\times 10^{-5}`` / ``8.65\times 10^{-6}`` | ``\le 1.0\times 10^{-4}`` |
| **Software check** | SPC/E dual-mesh `(q, √c₆)` activation (`0.70` & `0.90 nm`) | `dual = true` (both) | `true` |
| **Software check** | SPC/E `SETTLE` geometry (``\max\lvert\Delta r_{\text{OH}}\rvert``, ``\max\lvert\Delta r_{\text{HH}}\rvert``) | ``2.25\times 10^{-7}``, ``2.30\times 10^{-7}\text{ nm}`` | ``< 10^{-6}\text{ nm}`` |
| **Software check** | `PressureObservable` identity error & NaN count (all 10 runs) | ``0.00\text{e}+00``, `0` NaNs | ``< 10^{-4}``, `0` NaNs |
| **Physics check** | LJ `DispersionESP` cutoff parity ``\gamma^*(2.5) - \gamma^*(3.5)`` | ``+0.031 \pm 0.026`` (``1.20\sigma``) | Consistent (``\le 2.5\sigma``) |
| **Physics check** | LJ `DispersionESP` density parity ``\rho_l^*(2.5) - \rho_l^*(3.5)`` | ``+0.0008 \pm 0.0017`` (``0.47\sigma``) | Consistent (``\le 2.5\sigma``) |
| **Physics check** | SPC/E `DispersionESP` cutoff parity ``\gamma(0.70) - \gamma(0.90)`` | ``-0.01 \pm 1.50\text{ mN/m}`` (``0.01\sigma``) | Consistent (``\le 2.5\sigma``) |
| **Physics check** | SPC/E LJPME (``0.90\text{ nm}``) vs. Vega & de Miguel (2007) | ``\Delta = -1.22 \pm 1.82\text{ mN/m}`` (``0.67\sigma``) | ``63.6 \pm 1.5\text{ mN/m}`` |
| **Physics check** | SPC/E `DispersionESP` density parity ``\rho_l(0.70) - \rho_l(0.90)`` | ``-0.9 \pm 1.7\text{ kg/m}^3`` (``0.53\sigma``) | Consistent (``994\text{–}998\text{ kg/m}^3``) |
| **Diagnostic** | LJ truncation bias (`2.5 σ :none` / `:pswitch` / `4.0 σ`) | ``-63.8\%`` / ``-43.7\%`` / ``-22.9\%`` | Systematic bias vs. full LJ |
| **Diagnostic** | SPC/E `rc = 0.90 nm` truncation bias vs. dual-mesh `LJPME` | ``-7.54 \pm 1.41\text{ mN/m}`` (``-12.1\%``, ``5.36\sigma``) | Systematic bias vs. full-range dispersion |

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

1. E. M. Blokhuis, D. Bedeaux, C. D. Holcomb & J. A. Zollweg, *"Tail corrections to the surface tension of a Lennard-Jones liquid–vapour interface,"* *Mol. Phys.* **85**, 665–669 (1995).
2. A. Trokhymchuk & J. Alejandre, *"Computer simulations of liquid/vapor interface in Lennard-Jones fluids: Some questions and answers,"* *J. Chem. Phys.* **111**, 8510–8523 (1999).
3. J. J. Potoff & A. Z. Panagiotopoulos, *"Surface tension of the three-dimensional Lennard-Jones fluid from histogram-reweighting Monte Carlo simulations,"* *J. Chem. Phys.* **112**, 6411–6415 (2000).
4. P. Orea, J. López-Lemus & J. Alejandre, *"Oscillatory surface tension due to finite-size effects,"* *J. Chem. Phys.* **123**, 114702 (2005).
5. J. Janeček, *"Long range corrections in inhomogeneous simulations,"* *J. Phys. Chem. B* **110**, 6264–6269 (2006).
6. C. Vega & E. de Miguel, *"Surface tension of the most popular models of water by using the test-area simulation method,"* *J. Chem. Phys.* **126**, 154707 (2007).
7. F. Biscay, A. Ghoufi, F. Goujon, V. Lachet & P. Malfreyt, *"Calculation of the surface tension from Monte Carlo simulations: Does the model impact on the finite-size effects?"* *J. Chem. Phys.* **130**, 184710 (2009).
8. C. Vega & J. L. F. Abascal, *"Simulating water with rigid non-polarizable models: a general assessment and guidelines for the future,"* *Phys. Chem. Chem. Phys.* **13**, 19663–19688 (2011).
9. R. E. Isele-Holder, W. Mitchell & A. E. Ismail, *"Development and application of a particle-particle particle-mesh Ewald method for dispersion interactions,"* *J. Chem. Phys.* **137**, 174107 (2012).
10. C. L. Wennberg, T. Murtola, B. Hess & E. Lindahl, *"Lennard-Jones lattice summation in bilayer simulations has critical effects on surface tension and lipid properties,"* *J. Chem. Theory Comput.* **9**, 3527–3537 (2013).
