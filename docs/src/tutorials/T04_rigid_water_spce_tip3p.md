# Tutorial T04: Rigid Water Benchmark — SPC/E vs TIP3P Bulk Structure, Thermodynamics & Dielectric Constant

This tutorial evaluates the `ParticleDynamics v1.0.0` high-level biomolecular and aqueous `Workflow` stack in **GROMACS units** (``\text{nm} / \text{kJ}\cdot\text{mol}^{-1} / \text{u} / \text{ps} / e``) in `Float32` with deterministic fixed-point force accumulation (`force_accumulation=:fixed64`) against the rigid-water benchmarks of **Berendsen, Grigera & Straatsma (1987)**, **Jorgensen et al. (1983)**, **Reddy & Berkowitz (1989)**, and **Vega & Abascal (2011)**:

1. **Thermodynamics, Dispersion-Tail Accounting & GPU Barostat Parity:** Isobaric–isothermal (`NPT`, ``T = 298.15\text{ K}``, ``P = 1\text{ bar}``, ``\Delta t = 2\text{ fs}``) comparison of **SPC/E** and **TIP3P** bulk density ``\rho``, configurational energy ``U_{\text{pot}}/N_{\text{mol}}``, and enthalpy of vaporization ``\Delta H_{\text{vap}}`` across both GPU-resident barostats — [`StochasticCellRescaling`](@ref) (`DeviceCRescale`) and [`MonteCarloBarostat`](@ref) (`DeviceMonteCarloBarostat`, `scale=:molecules`) — showing density parity constrained at the ``\sim 0.06\%`` statistical precision level once the Lennard-Jones cutoff is made continuous via `vdw_modifier=:potential_shift`, together with an explicit accounting of the ``-116\text{ bar}`` / ``-107\text{ bar}`` dispersion pressure tail omitted at ``r_c = 1.20\text{ nm}``.
2. **Volume Fluctuations (Isothermal Compressibility):** Evaluation of water's isothermal compressibility ``\kappa_T = \langle \Delta V^2 \rangle / (k_B T \langle V \rangle)`` from NPT volume fluctuations across both barostats (reported separately without pooling, exposing finite-horizon convergence requirements for MC volume fluctuations), capturing SPC/E's lower compressibility relative to TIP3P.
3. **Static Dielectric Constant & Kirkwood ``g_K``:** Total box dipole moment fluctuations under tin-foil Ewald boundaries over `1.28 ns`, reproducing the **Vega & Abascal (2011)** ordering where TIP3P overestimates the dielectric constant (``\varepsilon_0 = 94.4 \pm 7.2`` vs. ``94``) while SPC/E sits below experiment (``\varepsilon_0 = 66.0 \pm 3.0`` vs. Vega & Abascal ``68``, Reddy & Berkowitz ``70.7``, and experimental ``78.4``).
4. **Tetrahedral Structure & Rigid Geometry:** Oxygen–oxygen radial distribution function ``g_{\text{OO}}(r)`` contrasting SPC/E's sharp first hydration shell and distinct tetrahedral second peak at ``r_2 \approx 0.45\text{ nm}`` against TIP3P's nearly flat second shell, alongside GPU `SETTLE`/`RATTLE` (`settle_mode=:df64`) constraint checks (``\max|\Delta r_{\text{OH}}|, \max|\Delta r_{\text{HH}}| < 3 \times 10^{-7}\text{ nm}``, zero NaNs across ``1.76\times 10^6`` production steps).

## Trajectory Visualization

```@raw html
<figure class="pd-media-card">
  <video autoplay loop muted playsinline controls preload="metadata">
    <source src="../assets/tutorials/t04_movie.mp4" type="video/mp4">
  </video>
  <figcaption><strong>Live Fresnel Studio Dashboard (T04):</strong> Rigid SPC/E liquid water (512 H₂O, 298.15 K, 1 bar NPT) rendered with tetrahedral hydrogen-bond cylinders alongside the production density ρ(t) and kinetic temperature T(t) convergence (<code>tutorials/render_movies.py --targets T04</code>).</figcaption>
</figure>
```

![Studio Fresnel snapshot of the rigid SPC/E water hydrogen-bond network](../assets/tutorials/t04_snapshot.png)

## What You Will Learn

- Configuring a 3-site rigid water [`ParticleSystem`](@ref) in GROMACS units with per-type masses, charges, and intramolecular [`Topology`](@ref) exclusions.
- Combining [`ClusterPairList`](@ref) (`force_accumulation=:fixed64`), [`PairTable`](@ref), and `C²`-continuous [`ESP`](@ref) electrostatics (`continuity=:c2`, automatic shared-memory `CompactFFT`), tuned automatically to a target relative RMS force error with [`tune_electrostatics`](@ref), plus full-dispersion [`DispersionESP`](@ref) (LJPME) for cutoff-independent bulk density.
- Enforcing rigid water geometry on the GPU via [`RigidWaterConstraint`](@ref) (`SETTLE`/`RATTLE`, warp-cooperative `:df64` precision) at ``\Delta t = 2\text{ fs}`` with both [`CSVR`](@ref) and [`BAOABFast`](@ref) thermostats.
- Running zero-sync GPU NPT dynamics with both [`StochasticCellRescaling`](@ref) and [`MonteCarloBarostat`](@ref) (`scale=:molecules`, adaptive equilibration tuning followed by fixed-step production for detailed balance), monitored via [`ThermodynamicObservable`](@ref), [`PressureObservable`](@ref), [`BoxObservable`](@ref), [`TableWriter`](@ref), [`InMemoryWriter`](@ref), and [`step_many!`](@ref).

## Running the Tutorial

All scripts live in `tutorials/T04_rigid_water_spce_tip3p/`:

```bash
# Quick GPU smoke check (N_mol = 216, rc = 0.78 nm)
TUTORIAL_FAST=1 julia --project tutorials/T04_rigid_water_spce_tip3p/run.jl
TUTORIAL_FAST=1 julia --project tutorials/T04_rigid_water_spce_tip3p/analyze.jl

# Full production validation (N_mol = 1000, rc = 1.20 nm, 1.28 ns C-rescale & MC + 0.64 ns LJPME)
julia --project tutorials/T04_rigid_water_spce_tip3p/run.jl
julia --project tutorials/T04_rigid_water_spce_tip3p/analyze.jl

# Regenerate documentation figures (300 DPI)
python3 tutorials/T04_rigid_water_spce_tip3p/plot.py
```

---

## Physics Background

### Rigid 3-Site Water Models & GROMACS Units

We work in standard GROMACS molecular units: length in ``\text{nm}``, energy in ``\text{kJ}\cdot\text{mol}^{-1}``, mass in atomic mass units (``\text{u} = \text{g}\cdot\text{mol}^{-1}``), time in ``\text{ps}`` (so ``1\text{ u}\cdot(\text{nm}/\text{ps})^2 = 1\text{ kJ}\cdot\text{mol}^{-1}`` identically), and charge in elementary charges ``e``. At ``T = 298.15\text{ K}`` and ``P = 1\text{ bar}``:

```math
k_B T = 2.478957\text{ kJ}\cdot\text{mol}^{-1}, \qquad 1\text{ bar} = 0.0602214\text{ kJ}\cdot\text{mol}^{-1}\cdot\text{nm}^{-3}, \qquad k_e = \frac{e^2 N_A}{4\pi\varepsilon_{\text{vac}}} = 138.935458\text{ kJ}\cdot\text{mol}^{-1}\cdot\text{nm}\cdot e^{-2}.
```

Both **SPC/E** (Berendsen et al. 1987) and **TIP3P** (Jorgensen et al. 1983) place a single Lennard-Jones site on oxygen (``m_{\text{O}} = 15.9994\text{ u}``, ``m_{\text{H}} = 1.008\text{ u}``) and fixed point charges on all three atoms:

| Model | ``\sigma_{\text{O}}`` (nm) | ``\varepsilon_{\text{O}}`` (``\text{kJ}\cdot\text{mol}^{-1}``) | ``q_{\text{O}}`` (``e``) | ``q_{\text{H}}`` (``e``) | ``r_{\text{OH}}`` (nm) | ``\theta_{\text{HOH}}`` (``^\circ``) | ``r_{\text{HH}}`` (nm) | ``\mu`` (D) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SPC/E** | ``0.316557`` | ``0.650194`` | ``-0.8476`` | ``+0.4238`` | ``0.10000`` | ``109.47`` | ``0.163298`` | ``2.351`` |
| **TIP3P** | ``0.315061`` | ``0.636386`` | ``-0.8340`` | ``+0.4170`` | ``0.09572`` | ``104.52`` | ``0.151390`` | ``2.347`` |

Although both models carry nearly identical monomer dipole moments (``\mu \approx 2.35\text{ D}``), SPC/E's tetrahedral bond angle (``109.47^\circ``) and slightly larger partial charges strengthen directional hydrogen-bond networking compared to TIP3P (``104.52^\circ``), producing higher bulk density, lower compressibility, and a well-defined second tetrahedral hydration shell.

### Cutoff Continuity, Dispersion Tails & Virial–MC Parity

A subtle statistical-mechanics requirement governs parity between a virial barostat ([`StochasticCellRescaling`](@ref)) and an energy-difference barostat ([`MonteCarloBarostat`](@ref)):

- **Unshifted cutoff discontinuity (`vdw_modifier=:none`):** Truncating ``u_{\text{LJ}}(r)`` abruptly at ``r_c`` leaves a step jump from ``u_{\text{LJ}}(r_c) < 0`` up to ``0``, corresponding to an attractive impulsive force ``F_{\text{imp}}(r) = +u_{\text{LJ}}(r_c)\,\delta(r - r_c) < 0``. Because the smooth molecular virial ``W_{\text{mol}} = \sum_M \mathbf{R}_M \cdot \mathbf{F}_M`` omits this delta-function impulse whereas Monte Carlo volume moves evaluate ``\Delta U = U(V') - U(V)`` across the discontinuity, an unshifted cutoff creates an impulsive pressure contribution
  ```math
  \Delta P_{\text{imp}} = +\frac{2\pi}{3}\rho_N^2 r_c^3 g(r_c) u_{\text{LJ}}(r_c) \approx -58\text{ bar} \quad (\text{SPC/E at } r_c = 1.20\text{ nm}),
  ```
  so ``P_{\text{thermo}} = P_{\text{virial}} + \Delta P_{\text{imp}} < P_{\text{virial}}``. At ``P_{\text{ext}} = 1\text{ bar}``, an MC barostat therefore compresses the box relative to a smooth-virial barostat by ``\Delta\rho \approx -\rho \kappa_T \Delta P_{\text{imp}} \approx +0.3\%``.
- **Continuous potential shift (`vdw_modifier=:potential_shift`):** Shifting the short-range Lennard-Jones potential by ``-u_{\text{LJ}}(r_c)`` (the GROMACS default) leaves all pair forces identical while eliminating the energy jump at ``r = r_c``. Combined with `C²-ESP` electrostatics (whose real-space pair potential, force, and second derivative vanish smoothly at ``r_c``), the thermodynamic pressure identity ``-\partial U / \partial V \equiv W_{\text{mol}} / (3V)`` holds without impulsive corrections, bringing `StochasticCellRescaling` and `MonteCarloBarostat` into statistical agreement.
- **Long-range dispersion tail accounting (CRITICAL):** Truncating Lennard-Jones interactions at ``r_c = 1.20\text{ nm}`` with `vdw_modifier=:potential_shift` omits an attractive long-range dispersion pressure tail of **``\Delta P_{\text{tail}} = -116\text{ bar}``** for SPC/E and **``-107\text{ bar}``** for TIP3P. Via ``\Delta\rho = \rho \kappa_T \Delta P_{\text{tail}}``, omitting this tail lowers the simulated bulk density by **``-0.0053\text{ g}\cdot\text{cm}^{-3}`` (``-0.54\%``)** for SPC/E and **``-0.0060\text{ g}\cdot\text{cm}^{-3}`` (``-0.62\%``)** for TIP3P. Consequently:
  - Extrapolating T04's truncated SPC/E density (``0.99375 \pm 0.00045\text{ g}\cdot\text{cm}^{-3}``) to full dispersion gives **``\sim 0.999\text{ g}\cdot\text{cm}^{-3}``**, consistent with **Berendsen et al. (1987)** (``0.998\text{ g}\cdot\text{cm}^{-3}``), the **NIST Standard Reference Simulation Website (SRSW)** (``0.9981\text{ g}\cdot\text{cm}^{-3}`` at ``300\text{ K}``), Tutorial **T06**'s dual-mesh [`DispersionESP`](@ref) (LJPME) SPC/E bulk liquid core (``0.9965 \pm 0.0013\text{ g}\cdot\text{cm}^{-3}`` at ``300\text{ K}``, where thermal expansion across ``\Delta T = +1.85\text{ K}`` accounts for ``\approx -0.001\text{ g}\cdot\text{cm}^{-3}``), and Tutorial **T07**'s truncated ``r_c = 1.00\text{ nm}`` pure SPC/E density (``0.9891 \pm 0.0010\text{ g}\cdot\text{cm}^{-3}``, shifted down by ``\sim -0.009\text{ g}\cdot\text{cm}^{-3}`` from its larger omitted ``r_c = 1.00\text{ nm}`` tail).
  - The numerical closeness of T04's **uncorrected** truncated SPC/E density (``0.99375``) to **Vega & Abascal's (2011)** **tail-corrected** table entry (``0.994``) is therefore an **apples-to-oranges coincidence**, NOT a validation of neglecting ``-116\text{ bar}`` of dispersion pressure. For fresh runs, `run.jl` now includes a dedicated `spce_ljpme_crescale` run with [`DispersionESP`](@ref) (`vdw_modifier=:none`) to measure full-dispersion SPC/E density directly alongside the truncated parity matrix.
  - For enthalpy of vaporization, the analytical energy shift + tail correction (``\Delta U_{\text{corr}} = -0.211\text{ kJ}\cdot\text{mol}^{-1}`` for SPC/E, ``-0.197\text{ kJ}\cdot\text{mol}^{-1}`` for TIP3P) is applied to report ``\Delta H_{\text{vap}} = -(U_{\text{pot}}/N_{\text{mol}} + \Delta U_{\text{corr}}) + RT - E_{\text{pol}}``, where Vega & Abascal (2011) list raw ``\Delta H_{\text{vap}} = 11.79\text{ kcal}\cdot\text{mol}^{-1} = 49.33\text{ kJ}\cdot\text{mol}^{-1}`` for SPC/E, giving ``44.11\text{ kJ}\cdot\text{mol}^{-1}`` after subtracting Berendsen's ``E_{\text{pol}} = 5.22\text{ kJ}\cdot\text{mol}^{-1}`` polarization self-energy.

### Fluctuation Observables & Half-Step Configurational Accuracy

- **Isothermal compressibility (``\kappa_T``):** From NPT volume fluctuations at bath temperature ``T = 298.15\text{ K}``,

```math
\kappa_T = \frac{\langle V^2 \rangle - \langle V \rangle^2}{k_B T \langle V \rangle}.
```

- **Static dielectric constant (``\varepsilon_0``):** Under conducting tin-foil Ewald boundary conditions (`boundary=:tin_foil`, Neumann 1983), the total box dipole moment ``\mathbf{M} = \sum_{m=1}^{N_{\text{mol}}} q_{\text{H}} \left[\text{MIC}(\mathbf{r}_{\text{H1},m} - \mathbf{r}_{\text{O},m}) + \text{MIC}(\mathbf{r}_{\text{H2},m} - \mathbf{r}_{\text{O},m})\right]`` determines the static permittivity and Kirkwood correlation factor ``g_K``:

```math
\varepsilon_0 = 1 + \frac{4\pi k_e}{3 k_B T \langle V \rangle}\left(\langle |\mathbf{M}|^2 \rangle - |\langle \mathbf{M} \rangle|^2\right), \qquad g_K = \frac{\langle |\mathbf{M}|^2 \rangle - |\langle \mathbf{M} \rangle|^2}{N_{\text{mol}}\mu^2}.
```

  Because both ``\kappa_T`` and ``\varepsilon_0`` are variance estimators, `analyze.jl` uses **8-block leave-one-block-out jackknife** estimation (eliminating short-block mean-subtraction bias while capturing temporal correlations across Debye relaxation times ``\tau_D \approx 6\text{–}11\text{ ps}``). Note that with ``B = 8`` blocks, the jackknife SEM itself carries a relative standard error of ``1/\sqrt{2(B - 1)} = 1/\sqrt{14} \approx \mathbf{26.7\%}``.
- **Half-step vs. full-step temperature at ``\Delta t = 2\text{ fs}``:** For rigid water, each molecule has 6 degrees of freedom: 3 low-frequency translational modes and 3 hindered rotational librational modes at ``\tilde{\nu} \approx 500\text{–}900\text{ cm}^{-1}``. Both half-step [`CSVR`](@ref) (matching GROMACS leap-frog `v-rescale`) and [`BAOABFast`](@ref) control the half-step/midpoint momentum distribution so the **configurational** ensemble samples ``T_{\text{bath}} = 298.15\text{ K}``. Because only 3 of the 6 rigid-water degrees of freedom are librational, the full-step velocity-Verlet kinetic temperature exhibits half the 1D harmonic shadow shift:
  ```math
  T_{\text{full}} \approx T_{\text{bath}}\left(1 - \frac{\omega_L^2 \Delta t^2}{8}\right) \approx 296\text{ K}.
  ```

---

## Workflow API Walkthrough

### 1. Water System, `ClusterPairList(:fixed64)`, and `tune_electrostatics` for `C²-ESP`

`tutorials/T04_rigid_water_spce_tip3p/run.jl` constructs an ``N_{\text{mol}} = 1000`` (``N = 3000`` atoms) cubic water box with rigid `(O, H1, H2)` geometry and intramolecular Coulomb exclusions, pairs `PairTable` with `ClusterPairList(force_accumulation=:fixed64)`, and calls [`tune_electrostatics`](@ref) once on the thermalized liquid to select the fastest `C²-ESP` + `CompactFFT` configuration meeting relative RMS force error ``\le 5 \times 10^{-4}``:

```julia
using ParticleDynamics

tbl = PairTable(
    sigma=[0.316557, 0.0],
    epsilon=[0.650194, 0.0],
    cutoff=[1.20, 0.0],
    type_names=[:O, :H],
)
lj = LennardJones(
    pair_table=tbl,
    pairs=:neighborlist,
    vdw_modifier=:potential_shift,
    neighborlist=ClusterPairList(buffer=0.12, force_accumulation=:fixed64),
)

esp_init = ESP(
    coulomb_prefactor=138.93545764498226,
    real_cutoff=1.20,
    tolerance=5e-4,
    continuity=:c2,
    net_charge=:error,
    boundary=:tin_foil,
)

# Automatically benchmark C²-ESP orders and CompactFFT meshes on the GPU state
tuned = tune_electrostatics(state(sim), esp_init; target=5e-4, objective=:time, orders=(4, 5))
# On N_mol = 1000, rc = 1.20 nm: mesh = (14, 14, 14), order = 4, rel_err = 1.99e-4, CompactFFT = true
esp_pinned = ESP(
    coulomb_prefactor=138.93545764498226,
    real_cutoff=1.20,
    tolerance=tuned.force.tolerance,
    order=tuned.force.order,
    continuity=:c2,
    mesh=tuned.mesh,
    net_charge=:error,
    boundary=:tin_foil,
)
```

Pinning `mesh=(14, 14, 14)` preserves the 2-3-5-7 smooth shared-memory **`CompactFFT`** kernel plan throughout NPT volume fluctuations while keeping relative electrostatic force error at ``1.99 \times 10^{-4}`` (``0.395\text{ ms}`` per full force call). For the full-dispersion LJPME check (`spce_ljpme_crescale`), `run.jl` sets `vdw_modifier=:none` on `LennardJones` and appends `DispersionESP(real_cutoff=1.20, tolerance=5e-4)`.

### 2. GPU-Resident NPT with `StochasticCellRescaling` and `MonteCarloBarostat`

Both GPU-resident barostats are executed inside CUDA-graph super-batches (`step_many!`) together with warp-cooperative `:df64` `SETTLE`/`RATTLE` constraints (`RigidWaterConstraint`). Reusing the same `rw_constr` object across equilibration and production `prepare!(sim)` calls keeps the attached GPU constraint workspace alive in place:

```julia
all_grp   = Group(:all, AllSelection())
rw_constr = RigidWaterConstraint(triples; oh=0.1000, hh=0.163298, settle_mode=:df64)

# Barostat 1: GPU-resident Stochastic Cell Rescaling (DeviceCRescale)
baro_cr = StochasticCellRescaling(
    pressure=0.0602214076,             # 1 bar in kJ/(mol·nm³)
    kT=2.4789570296,                   # 298.15 K
    compressibility=4.5e-5 / 0.0602214076,
    tau=1.0,                           # ps
    interval=10,
    seed=UInt64(1401),
)

# Barostat 2: GPU-resident Molecular Monte Carlo Barostat (DeviceMonteCarloBarostat)
# Equilibrate with adaptive tuning (`tune=true`), then freeze `log_volume_step` (`tune=false`)
# during production to satisfy detailed balance:
baro_mc_eq = MonteCarloBarostat(
    pressure=0.0602214076,
    kT=2.4789570296,
    interval=25,
    log_volume_step=0.004,
    scale=:molecules,
    tune=true,
    seed=UInt64(2402),
)
# ... run NPT equilibration via `step_many!` ...
tuned_frac = barostat_diagnostics(sim).log_volume_step
baro_mc_prod = MonteCarloBarostat(
    pressure=0.0602214076,
    kT=2.4789570296,
    interval=25,
    log_volume_step=tuned_frac,
    scale=:molecules,
    tune=false,
    seed=UInt64(3402),
)
```

### 3. Production Logging (`TableWriter`, `InMemoryWriter`, and `BoxObservable`)

In the recorded production dataset below (`1.28 ns` for C-rescale, `0.48 ns` for MC parity, partitioned into 8 contiguous blocks), `TableWriter` streams `ThermodynamicObservable`, `PressureObservable`, and `BoxObservable` every `200` steps (`0.4 ps`), while `InMemoryWriter` buffers coordinates block-by-block for PBC-whole box dipole ``\mathbf{M}(t)``, 8-block ``g_{\text{OO}}(r)``, and rigid geometry checks. Between samples, `run!` dispatches 199-step GPU super-batches (`step_many!`), sustaining `760–1,107 ns/day` on an RTX 3090 for ``N_{\text{mol}} = 1000`` rigid waters. To eliminate short-horizon MC compressibility undersampling on fresh runs, `run.jl` now sets `prod_parity = 640_000` (`1.28 ns`, matching C-rescale).

---

## Results & Literature Comparison

### Part A: Bulk Thermodynamics, Barostat Parity & Isothermal Compressibility

![Rigid Water NPT Thermodynamics & GPU Barostat Parity](../assets/tutorials/t04_thermodynamics_barostats.png)

Recorded production runs (``N_{\text{mol}} = 1000``, ``T = 298.15\text{ K}``, ``P = 1\text{ bar}``, truncated ``r_c = 1.20\text{ nm}`` `:potential_shift`, `C²-ESP` `(14, 14, 14)` `CompactFFT`, `Float32` `:fixed64`, ``\Delta t = 2\text{ fs}``):

| Run (`Model \| Barostat \| Thermostat`) | Horizon (ns) | Throughput (ns/day) | ``\langle\rho\rangle_{\text{trunc}}`` (``\text{g}\cdot\text{cm}^{-3}``) | Extrap. Full ``\rho^\ddagger`` | ``\langle U_{\text{pot}}\rangle/N_{\text{mol}}`` (``\text{kJ}\cdot\text{mol}^{-1}``) | ``\Delta H_{\text{vap}}^\dagger`` (``\text{kJ}\cdot\text{mol}^{-1}``) | ``\kappa_T`` (``10^{-6}\text{ bar}^{-1}``) | Vega & Abascal ``\kappa_T`` | ``\max\vert \Delta r_{\text{OH}}\vert`` / ``\vert \Delta r_{\text{HH}}\vert`` (nm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SPC/E** \| `C-rescale` \| `CSVR` | ``1.28`` | ``1059`` | ``0.99375 \pm 0.00045`` | ``\approx 0.999`` | ``-46.567 \pm 0.007`` | ``44.04`` | ``52.7 \pm 2.4`` | ``46.1`` | ``2.79\times 10^{-7}`` / ``2.98\times 10^{-7}`` |
| **SPC/E** \| `MC (:molecules)` \| `CSVR` | ``0.48`` | ``762`` | ``0.99384 \pm 0.00042`` | ``\approx 0.999`` | ``-46.594 \pm 0.013`` | ``44.06`` | ``40.8 \pm 2.8`` | ``46.1`` | ``1.84\times 10^{-7}`` / ``2.41\times 10^{-7}`` |
| **TIP3P** \| `C-rescale` \| `BAOABFast` | ``1.28`` | ``1107`` | ``0.97858 \pm 0.00032`` | ``\approx 0.985`` | ``-39.735 \pm 0.009`` | ``42.41`` | ``60.8 \pm 2.4`` | ``57.4`` | ``2.85\times 10^{-7}`` / ``2.84\times 10^{-7}`` |
| **TIP3P** \| `MC (:molecules)` \| `BAOABFast` | ``0.48`` | ``889`` | ``0.97843 \pm 0.00050`` | ``\approx 0.984`` | ``-39.759 \pm 0.021`` | ``42.44`` | ``57.0 \pm 2.7`` | ``57.4`` | ``2.07\times 10^{-7}`` / ``2.40\times 10^{-7}`` |
| *Experiment (298.15 K, 1 bar)* | — | — | *``0.997``* | — | — | *``43.99``* | *``45.3``* | — | — |

*(``^\ddagger``Analytical extrapolation accounting for the omitted ``r_c = 1.20\text{ nm}`` dispersion tail ``\Delta P_{\text{tail}} = -116\text{ bar}`` (SPC/E, ``\Delta\rho = -0.0053\text{ g}\cdot\text{cm}^{-3}``) and ``-107\text{ bar}`` (TIP3P, ``\Delta\rho = -0.0060\text{ g}\cdot\text{cm}^{-3}``); compare Berendsen et al. 1987 ``0.998\text{ g}\cdot\text{cm}^{-3}`` and Tutorial T06 LJPME ``0.9965 \pm 0.0013\text{ g}\cdot\text{cm}^{-3}`` at ``300\text{ K}``. ``^\dagger\Delta H_{\text{vap}}`` includes the analytical LJ shift+tail correction ``-0.211\text{ kJ}\cdot\text{mol}^{-1}`` for SPC/E and ``-0.197\text{ kJ}\cdot\text{mol}^{-1}`` for TIP3P, plus Berendsen's ``-5.22\text{ kJ}\cdot\text{mol}^{-1}`` self-polarization term for SPC/E; Vega & Abascal 2011 report raw ``11.79\text{ kcal}\cdot\text{mol}^{-1} = 49.33\text{ kJ}\cdot\text{mol}^{-1}`` for SPC/E, i.e. ``44.11\text{ kJ}\cdot\text{mol}^{-1}`` with ``E_{\text{pol}}``, and ``42.05\text{ kJ}\cdot\text{mol}^{-1}`` for TIP3P. Software checks: MC acceptance converged to ``50.1\%`` (SPC/E) and ``50.4\%`` (TIP3P), rigid constraints remained ``< 3\times 10^{-7}\text{ nm}``, and zero NaNs occurred across all runs.)*

**GPU Barostat Parity (`StochasticCellRescaling` vs `MonteCarloBarostat`) & Compressibility Convergence:**

- **SPC/E (`CSVR`) density & energy parity:** ``\Delta\rho = -0.00009 \pm 0.00062\text{ g}\cdot\text{cm}^{-3}``, or **``\Delta\rho/\rho = -0.009 \pm 0.062\%`` (``-0.15\sigma``)**; ``\Delta U = +0.027 \pm 0.015\text{ kJ}\cdot\text{mol}^{-1}``, or ``\Delta U/|U| = +0.058 \pm 0.032\%`` (``+1.83\sigma``); ``\langle P \rangle = -3.1 \pm 12.6`` vs ``+1.9 \pm 9.8\text{ bar}``. Thus density parity is confirmed at the **``\sim 0.06\%``** statistical precision level.
- **TIP3P (`BAOABFast`) density & energy parity:** ``\Delta\rho = +0.00015 \pm 0.00059\text{ g}\cdot\text{cm}^{-3}``, or **``\Delta\rho/\rho = +0.015 \pm 0.061\%`` (``+0.25\sigma``)**; ``\Delta U = +0.024 \pm 0.023\text{ kJ}\cdot\text{mol}^{-1}``, or ``\Delta U/|U| = +0.060 \pm 0.057\%`` (``+1.05\sigma``); ``\langle P \rangle = +17.4 \pm 8.2`` vs ``+0.3 \pm 8.3\text{ bar}``.
- **SPC/E compressibility tension between C-rescale and short MC (`3.23σ`):** While TIP3P C-rescale (``60.8 \pm 2.4``) and MC (``57.0 \pm 2.7``) agree within ``1.05\sigma`` (``\Delta\kappa_T = +3.8 \pm 3.6 \times 10^{-6}\text{ bar}^{-1}``), **SPC/E C-rescale (``52.7 \pm 2.4``) and the short `0.48 ns` MC run (``40.8 \pm 2.8``) disagree by ``+11.9 \pm 3.7 \times 10^{-6}\text{ bar}^{-1}`` (``3.23\sigma``, ``p = 0.0013``)**. We report both separately rather than pooling incompatible estimates. Because second-moment volume fluctuations equilibrate more slowly than the mean density—and `0.48 ns` of MC comprises only 8 blocks of ``60\text{ ps}`` (``\sim 1{,}200`` trial moves per block, with ``\pm 26.7\%`` relative uncertainty on the 8-block SEM itself)—`0.48 ns` is too short for converged MC compressibility. `run.jl` has been updated to run MC for the full `1.28 ns` horizon on fresh runs.
- **Model contrast:** On the matched `1.28 ns` C-rescale trajectories, SPC/E is denser than TIP3P by ``\Delta\rho = +0.0152 \pm 0.0006\text{ g}\cdot\text{cm}^{-3}`` (Vega & Abascal: ``+0.014\text{ g}\cdot\text{cm}^{-3}``) and less compressible by ``\Delta\kappa_T = +8.1 \pm 3.4 \times 10^{-6}\text{ bar}^{-1}`` (``2.4\sigma``; TIP3P ``60.8 \pm 2.4`` vs SPC/E ``52.7 \pm 2.4 \times 10^{-6}\text{ bar}^{-1}``).

---

### Part B: Oxygen–Oxygen Structure g_OO(r) & Static Dielectric Constant ε₀

![Liquid Water Structure & Dielectric Response: SPC/E vs TIP3P](../assets/tutorials/t04_structure_dielectric.png)

Panel (a) reproduces the structural contrast highlighted by Vega & Abascal (2011): **SPC/E** forms a sharp first hydration shell at ``r_1 = 0.273\text{ nm}`` (``g_1 = 3.05``, coordination number ``n_c = 4.50`` out to ``r_{\min} = 0.333\text{ nm}``) followed by a distinct **tetrahedral second hydration peak** at ``r_2 = 0.453\text{ nm}`` (``g_2 = 1.122``), whereas **TIP3P** produces a broader, lower first peak (``r_1 = 0.278\text{ nm}``, ``g_1 = 2.71``, ``n_c = 5.70``) and a **nearly flat second shell** (``g_2 = 1.012``), reflecting its under-structured hydrogen-bond network.

Panel (b) tracks the cumulative dielectric constant ``\varepsilon_0(t)`` across the `1.28 ns` C-rescale trajectories (`3,200` PBC-whole total dipole samples):

| Model | ``\varepsilon_0`` (GPU, 8-block jackknife``^\ast``) | Vega & Abascal (2011) ``\varepsilon_0`` | Kirkwood ``g_K`` | ``r_1`` (nm) | ``g_{\text{OO}}(r_1)`` | ``r_2`` (nm) | ``g_{\text{OO}}(r_2)`` | ``n_c`` (``1^{\text{st}}`` shell) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SPC/E** | ``66.0 \pm 3.0`` | ``68`` *(Reddy & Berkowitz 1989: ``70.7``)* | ``3.48`` | ``0.273`` | ``3.05`` | ``0.453`` | ``1.122`` | ``4.50`` |
| **TIP3P** | ``94.4 \pm 7.2`` | ``94`` | ``5.09`` | ``0.278`` | ``2.71`` | ``0.453`` | ``1.012`` | ``5.70`` |
| *Experiment* | *``78.4``* | *``78.4``* | — | *``0.280``* | *``2.57``* | *``0.450``* | *``1.12``* | *``\approx 4.7``* |

*(``^\ast``With ``B = 8`` blocks over ``1.28\text{ ns}``, each jackknife SEM itself carries ``\pm 26.7\%`` relative uncertainty, ``1/\sqrt{2(B-1)}``.)*

Comparing directly against the literature values: SPC/E (``66.0 \pm 3.0``) sits ``-2.0 \pm 3.0`` (``-0.67\sigma``) below Vega & Abascal's (2011) ``68`` and ``-4.7 \pm 3.0`` (``-1.57\sigma``) below Reddy & Berkowitz's (1989) ``70.7``; TIP3P (``94.4 \pm 7.2``) sits ``+0.4 \pm 7.2`` (``+0.06\sigma``) from Vega & Abascal's ``94``. Together they reproduce TIP3P's large dielectric excess over SPC/E (``\Delta\varepsilon_0 = +28.4 \pm 7.8``, ``3.6\sigma``; ``g_K = 5.09`` vs ``3.48``).

---

## References

1. H. J. C. Berendsen, J. R. Grigera, and T. P. Straatsma, *"The missing term in effective pair potentials,"* *J. Phys. Chem.* **91**(24), 6269–6271 (1987). DOI: [10.1021/j100308a038](https://doi.org/10.1021/j100308a038)
2. W. L. Jorgensen, J. Chandrasekhar, J. D. Madura, R. W. Impey, and M. L. Klein, *"Comparison of simple potential functions for simulating liquid water,"* *J. Chem. Phys.* **79**(2), 926–935 (1983). DOI: [10.1063/1.445869](https://doi.org/10.1063/1.445869)
3. M. R. Reddy and M. Berkowitz, *"The dielectric constant of SPC/E water,"* *Chem. Phys. Lett.* **155**(2), 173–176 (1989). DOI: [10.1016/0009-2614(89)85344-8](https://doi.org/10.1016/0009-2614(89)85344-8)
4. C. Vega and J. L. F. Abascal, *"Simulating water with rigid non-polarizable models: a general perspective,"* *Phys. Chem. Chem. Phys.* **13**(44), 19663–19688 (2011). DOI: [10.1039/C1CP22168J](https://doi.org/10.1039/C1CP22168J)
5. M. Neumann, *"Dipole moment fluctuation formulas in computer simulations of polar systems,"* *Molecular Physics* **50**(4), 841–858 (1983). DOI: [10.1080/00268978300102721](https://doi.org/10.1080/00268978300102721)
6. M. Bernetti and G. Bussi, *"Pressure control using stochastic cell rescaling,"* *J. Chem. Phys.* **153**(11), 114107 (2020). DOI: [10.1063/5.0020514](https://doi.org/10.1063/5.0020514)
7. S. Miyamoto and P. A. Kollman, *"SETTLE: An analytical version of the SHAKE and RATTLE algorithm for rigid water models,"* *J. Comput. Chem.* **13**(8), 952–962 (1992). DOI: [10.1002/jcc.540130805](https://doi.org/10.1002/jcc.540130805)
8. G. Bussi, D. Donadio, and M. Parrinello, *"Canonical sampling through velocity rescaling,"* *J. Chem. Phys.* **126**(1), 014101 (2007). DOI: [10.1063/1.2408420](https://doi.org/10.1063/1.2408420)
9. B. Leimkuhler and C. Matthews, *"Rational construction of stochastic numerical methods for molecular sampling,"* *Appl. Math. Res. eXpress* **2013**(1), 34–56 (2013). DOI: [10.1093/amrx/abs010](https://doi.org/10.1093/amrx/abs010)
