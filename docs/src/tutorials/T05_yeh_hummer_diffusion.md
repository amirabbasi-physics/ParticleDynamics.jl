# Tutorial T05: Hydrodynamic Finite-Size Scaling of Self-Diffusion in Periodic Boxes

This tutorial validates the `ParticleDynamics` rigid-water, smooth long-range electrostatics, and unwrapped-trajectory transport stack by reproducing the periodic-box hydrodynamic finite-size scaling relation of **Yeh & Hummer (2004)** (*J. Phys. Chem. B* **108**, 15873–15879) for **TIP3P** and **SPC/E** liquid water at ``T = 298\text{ K}`` across four cubic periodic box sizes (``N_{\text{mol}} \in \{256, 512, 1024, 4096\}``, ``L \approx 1.97\text{–}4.99\text{ nm}``):

1. **Linear ``1/L`` Hydrodynamic Scaling:** Demonstrates that periodic boundary conditions suppress translational self-diffusion linearly in ``1/L`` (``R^2_{\text{OLS}} = 0.9826`` for SPC/E, ``0.9866`` for TIP3P) via long-range Oseen hydrodynamic image coupling, collapsing a ``12\text{–}17\%`` finite-size suppression at ``N = 256\text{–}512`` onto the infinite-system limit ``D_0``.
2. **Simultaneous Extraction of ``D_0`` and Shear Viscosity ``\eta``:** Recovers both the thermodynamic-limit self-diffusion coefficient ``D_0`` and the bulk shear viscosity ``\eta`` from the intercept and slope of ``D_{\text{PBC}}(L)`` vs. ``1/L``:
   - **TIP3P** reproduces the actual **Yeh & Hummer (2004)** TIP3P benchmark (``D_0 = 6.05 \times 10^{-5}\text{ cm}^2/\text{s}``, ``\eta_{\text{PBC}} = 0.31 \pm 0.01\text{ mPa}\cdot\text{s}``) within ``0.6\sigma``: ``D_0 = 6.071 \pm 0.038 \times 10^{-5}\text{ cm}^2/\text{s}`` (``\Delta = +0.021 \pm 0.038``, ``0.55\sigma``) and ``\eta = 0.299 \pm 0.017\text{ mPa}\cdot\text{s}`` (``\Delta = -0.011 \pm 0.020\text{ mPa}\cdot\text{s}``, ``0.56\sigma``; Green–Kubo reference from **González & Abascal (2010)**: ``0.321\text{ mPa}\cdot\text{s}``, ``\Delta = -0.022 \pm 0.017\text{ mPa}\cdot\text{s}``, ``1.29\sigma``).
   - **SPC/E** (which Yeh & Hummer 2004 did not simulate) yields ``D_0 = 2.775 \pm 0.037 \times 10^{-5}\text{ cm}^2/\text{s}``, consistent with the 298 K scaling (``\approx 2.80 \times 10^{-5}\text{ cm}^2/\text{s}``) of the independent ``1/L`` SPC/E study by **Tazi et al. (2012)** (``2.97 \pm 0.05 \times 10^{-5}\text{ cm}^2/\text{s}`` at ``300\text{ K}`` and ``0.998\text{ g/cm}^3``), and ``\eta = 0.738 \pm 0.075\text{ mPa}\cdot\text{s}`` (``\pm 10.2\%`` statistical uncertainty), consistent with the Green–Kubo value ``0.729\text{ mPa}\cdot\text{s}`` of **González & Abascal (2010)** (``\Delta = +0.009 \pm 0.075\text{ mPa}\cdot\text{s}``, ``0.12\sigma``).
3. **`UnwrapFeature` & Offline GSD Software Parity Check:** Verifies frame-by-frame agreement (`1.35e-9 nm²`) between online GPU [`MSDObservable`](@ref) and offline trajectory analysis via [`GSDWriter`](@ref)`(...; write_unwrapped=true)` + [`read_gsd_frame!`](@ref), contrasting continuous unwrapped trajectories against wrapped-coordinate periodic jump artifacts, and quantifying system center-of-mass (COM) drift (`2.24e-3 nm` over `20 ps`).
4. **Hydrodynamic Momentum Conservation (`NVE` vs. Weak `CSVR`):** Compares momentum-conserving weak [`CSVR`](@ref) (``\tau = 2.0\text{ ps}``) against microcanonical `NVE` at SPC/E ``N = 512`` (``\Delta D = +0.076 \pm 0.066 \times 10^{-5}\text{ cm}^2/\text{s}``, ``1.16\sigma``), while noting the ``+2.21 \pm 1.29\text{ K}`` higher mean full-step temperature in the short weak-CSVR run.

## Trajectory Visualization

![Studio Fresnel snapshot of the four periodic water box sizes in the Yeh-Hummer finite-size scaling sweep](../assets/tutorials/t05_snapshot.png)

*Path-traced Fresnel studio snapshot (`tutorials/render_snapshots.py --targets T05`) displaying the four scaled cubic periodic boxes (``N_{\text{mol}} = 256, 512, 1024, 4096``) used to extract the infinite-box self-diffusion ``D_0`` and shear viscosity ``\eta`` via linear ``1/L`` Yeh–Hummer scaling.*

## What You Will Learn

- Running multi-box-size rigid-water GPU sweeps with [`step_many!`](@ref), [`ClusterPairList`](@ref)`(force_accumulation=:fixed64)`, and [`PairTable`](@ref) zero-LJ hydrogen segregation.
- Sharing a single power-of-2 [`ESP`](@ref)`(continuity=:c2, mesh=(32, 32, 32))` `CompactFFT` plan across all box sizes and water models so GPU PTX kernels compile once and run at **9,016–14,560 steps/s**.
- Enforcing analytical rigid-water geometry with [`RigidWaterConstraint`](@ref)`(settle_mode=:df64)` (`SETTLE`, ``\max|\Delta r_{OH}| \le 2.69 \times 10^{-7}\text{ nm}`` in `Float32`, zero NaNs).
- Equilibrating rigid water with [`CSVR`](@ref) and transitioning to microcanonical [`ConstantVolume`](@ref) (`VelocityVerlet()`) `NVE` for momentum-conserving transport properties.
- Recording continuous unwrapped coordinates with [`GSDWriter`](@ref)`(...; write_unwrapped=true)` and cross-checking offline [`read_gsd_frame!`](@ref) MSDs (oxygen sites and molecular ``\text{H}_2\text{O}`` centers of mass) against online [`MSDObservable`](@ref).

## Running the Tutorial

All scripts live in `tutorials/T05_yeh_hummer_diffusion/`:

```bash
# 1. Fast GPU smoke verification (4 SPC/E boxes, ~13.4 s warm GPU compute + GSD parity)
TUTORIAL_FAST=1 julia --project tutorials/T05_yeh_hummer_diffusion/run.jl
TUTORIAL_FAST=1 julia --project tutorials/T05_yeh_hummer_diffusion/analyze.jl

# 2. Full production validation (SPC/E + TIP3P x 4 NVE boxes + weak-CSVR parity)
julia --project tutorials/T05_yeh_hummer_diffusion/run.jl
julia --project tutorials/T05_yeh_hummer_diffusion/analyze.jl

# 3. Regenerate 300-DPI documentation figures
python3 tutorials/T05_yeh_hummer_diffusion/plot.py
```

---

## Physics Background

### Hydrodynamic Finite-Size Scaling in Periodic Cubic Boxes

In a momentum-conserving molecular dynamics simulation inside a cubic periodic box of side length ``L``, the velocity field generated by a diffusing molecule decays slowly as ``1/r`` (the Stokeslet / Oseen tensor). Periodic boundary conditions couple every diffusing molecule to its own infinite periodic lattice of hydrodynamic images. **Dünweg & Kremer (1993)** and **Yeh & Hummer (2004)** solved the periodic Stokes equation via Ewald summation of the Oseen tensor, showing that the apparent self-diffusion coefficient ``D_{\text{PBC}}(L)`` underestimates the infinite-system limit ``D_0`` by a leading ``O(1/L)`` term governed by the bulk shear viscosity ``\eta``:

```math
D_{\text{PBC}}(L) = D_0 - \frac{\xi\, k_B T}{6 \pi \eta L}, \qquad \xi \approx 2.837297,
```

where ``\xi`` is the Madelung-like Wigner self-interaction constant of a simple cubic periodic lattice. Fitting ``D_{\text{PBC}}(L)`` linearly against ``1/L`` across multiple cubic box sizes yields two transport properties simultaneously:

1. **Thermodynamic-limit self-diffusion ``D_0``** from the ``1/L \to 0`` intercept.
2. **Bulk shear viscosity ``\eta``** from the negative slope ``m = -\partial D_{\text{PBC}} / \partial(1/L) > 0``:

```math
\eta = \frac{\xi\, k_B T}{6 \pi m},
```

and combining ``(D_0, \eta)`` gives the effective Stokes–Einstein hydrodynamic radius ``R_H = k_B T / (6 \pi \eta D_0)`` (for rigid water at ``298\text{ K}``, ``R_H \approx 0.11\text{–}0.12\text{ nm}`` under stick boundary conditions, reflecting slip-like molecular friction).

### Why Momentum Conservation Matters: NVE and Weak CSVR vs. Langevin

The ``1/L`` Yeh–Hummer law relies on **local momentum conservation** (Navier–Stokes hydrodynamics):

- **Microcanonical `NVE`** conserves momentum (up to finite-precision force residuals, audited below) and eliminates canonical energy fluctuations, reducing block-to-block variance in ``D``.
- **Weak global velocity-rescaling (`CSVR`, ``\tau \ge 2.0\text{ ps}``)** applies a uniform global scalar rescaling factor to velocities while preserving zero center-of-mass momentum and spatial shear-mode structure, yielding diffusion coefficients consistent with NVE at the same thermodynamic temperature.
- **Strong local Langevin friction (`BAOAB` / Langevin)** injects independent stochastic kicks into each particle, screening long-range hydrodynamic momentum transport over a screening length ``\ell_H \sim \sqrt{\eta / (\rho \gamma)}`` and suppressing the physical ``1/L`` Yeh–Hummer scaling. Equilibrating with a thermostat and switching to microcanonical `NVE` (or weak `CSVR` with ``\tau \ge 2\text{ ps}``) preserves hydrodynamic scaling.

### Rigid Water Models, NVT Density Choice, and Temperature-Control Caveats

We benchmark two 3-site rigid water force fields in GROMACS units (`nm`, `kJ·mol⁻¹`, `u`, `ps`, `e`, ``k_B = 8.314462618 \times 10^{-3}\text{ kJ·mol}^{-1}\text{·K}^{-1}``, ``k_e = 138.935457645\text{ kJ·nm·mol}^{-1}\text{·e}^{-2}``) at ``T = 298.0\text{ K}``, ``\Delta t = 2.0\text{ fs}``, and real-space cutoff ``r_c = 0.90\text{ nm}``:

| Model | ``\sigma_O`` (nm) | ``\varepsilon_O`` (kJ/mol) | ``q_O`` (``e``) | ``q_H`` (``e``) | ``r_{OH}`` (nm) | ``\theta_{HOH}`` | Fixed NVT ``\rho`` (g/cm³) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SPC/E** (Berendsen et al. 1987) | ``0.316557`` | ``0.650194`` | ``-0.8476`` | ``+0.4238`` | ``0.10000`` | ``109.47^\circ`` | ``0.997`` |
| **TIP3P** (Jorgensen et al. 1983) | ``0.315061`` | ``0.636386`` | ``-0.8340`` | ``+0.4170`` | ``0.09572`` | ``104.52^\circ`` | ``0.986`` |

Two methodological choices in the recorded production dataset warrant explicit disclosure:

1. **Fixed experimental-like NVT densities vs. model NPT densities:** To match the fixed-density setup of Yeh & Hummer (2004) for TIP3P (``\rho = 0.986\text{ g/cm}^3``) and standard ambient SPC/E (``\rho = 0.997\text{ g/cm}^3``), these runs hold density fixed rather than using the 1-bar NPT densities of the truncated-LJ models measured in Tutorial T04. For TIP3P, ``0.986\text{ g/cm}^3`` compresses the fluid by ``+0.76\%`` relative to Tutorial T04's 1-bar NPT density (``0.9786\text{ g/cm}^3``), corresponding to roughly ``+128\text{ bar}`` excess pressure (at ``\kappa_T \approx 5.9 \times 10^{-5}\text{ bar}^{-1}``). This modest compression slightly reduces ``D`` and increases ``\eta`` relative to 1-bar NPT TIP3P (for SPC/E, ``0.997\text{ g/cm}^3`` lies close to full-dispersion SPC/E bulk density ``0.994\text{–}0.998\text{ g/cm}^3``, though above truncated-LJ `rc = 0.90 nm` NPT density).
2. **Half-step `CSVR` vs. full-step Velocity-Verlet temperature and box-to-box ``\langle T_{\text{full}} \rangle`` scatter:** `CSVR` in `ParticleDynamics` rescales the leapfrog half-step velocity ``\mathbf{v}(t + \Delta t/2)`` to ``T_{\text{conf}} = 298.0\text{ K}``. Because rigid-water librational modes (``\omega_{\text{lib}} \sim 600\text{–}800\text{ cm}^{-1}``) have a finite ``O(\omega_{\text{lib}}^2 \Delta t^2)`` shadow-temperature offset at ``\Delta t = 2\text{ fs}``, the full-step Velocity-Verlet kinetic temperature ``T_{\text{full}}`` sits roughly ``\sim 2\text{ K}`` below ``T_{\text{conf}}``. In the recorded production runs below, both SPC/E and softer-librating TIP3P were locked to a single hardcoded value ``T_{\text{full}} = 296.0\text{ K}`` (an unverified equal-offset assumption across two models with different librational frequencies). In addition, the realized ``\langle T_{\text{full}} \rangle`` across the eight NVE runs spanned **`0.98 K`** (`295.18–296.16 K`), including a **`+0.93 K` upward ramp** across the TIP3P box sizes (`295.18 ± 0.41 K` at ``N=256`` to `296.11 ± 0.23 K` at ``N=4096``), and the `csvr_weak` ``N=512`` run averaged **`+2.21 K` hotter** (`297.47 ± 1.24 K`) than its `nve` counterpart (`295.26 ± 0.35 K`). Because water self-diffusion varies by ``\sim 2\text{–}3\%/\text{K}`` near ``298\text{ K}``, a ``\sim 1\text{ K}`` systematic temperature ramp across ``N`` can shift the apparent ``1/L`` slope at the same scale as a few-percent change in ``D`` (and partially accounts for `csvr_weak` sitting ``+3.1\%`` above `nve`). `tutorials/T05_yeh_hummer_diffusion/run.jl` measures ``\langle T_{\text{full}} \rangle`` directly per model during `CSVR` equilibration (initializing from the lowest-variance ``N = 4096`` box) rather than hardcoding `296.0 K`; for higher-precision transport studies, a ``\Delta t = 1\text{ fs}`` or configurational-temperature control is recommended to verify the shadow-temperature offset directly.

---

## Workflow API Walkthrough

### 1. Rigid-Water Force Field, `ClusterPairList(:fixed64)`, and Shared `CompactFFT` Mesh

`tutorials/T05_yeh_hummer_diffusion/run.jl` initializes cavity-free cubic lattices (``4^3`` FCC for ``N=256``, ``8^3`` SC for ``N=512``, ``8^3`` BCC for ``N=1024``, ``16^3`` SC for ``N=4096``) with every water molecule intact inside ``[-L/2, L/2]^3`` so `UnwrapFeature` starts with zero split bonds. Zero-LJ hydrogens are segregated automatically via [`PairTable`](@ref), forces are accumulated in fixed-point 64-bit integers (`force_accumulation=:fixed64`) for deterministic `Float32` summation, and a shared `(32, 32, 32)` mesh lets `CompactFFT` compile its CUDA PTX kernels once for all four box sizes.

For the ``C^2``-continuous prolate `ESP(real_cutoff = 0.90 nm, tolerance = 5e-4)`, the automatic mesh spacing is **`h_auto = 0.1762 nm`** (which resolves to a `30³` automatic mesh in the largest ``L = 4.99\text{ nm}``, ``N = 4096`` box). The shared `32³` mesh therefore gives ``h = L/32 \in [0.062, 0.156]\text{ nm}``, which is **12% finer than the automatic mesh even at ``N = 4096``** (`h = 0.1554 nm` for SPC/E and `0.1559 nm` for TIP3P), consistent with the NVE energy drift `|ΔE/E|_rms` being tightest at ``N = 4096`` (Table 2):

```julia
using ParticleDynamics

tbl = PairTable(
    sigma=[model.sigma_O, 0.0],
    epsilon=[model.eps_O, 0.0],
    cutoff=[0.90, 0.0],
    type_names=[:O, :H],
)
lj = LennardJones(
    pair_table=tbl,
    vdw_modifier=:potential_shift,
    pairs=:neighborlist,
    neighborlist=ClusterPairList(buffer=cpl_buffer, force_accumulation=:fixed64),
)
es = ESP(
    coulomb_prefactor=138.93545764498226,
    real_cutoff=0.90,
    tolerance=5.0e-4,
    continuity=:c2,
    mesh=(32, 32, 32),   # shared CompactFFT plan; h <= 0.156 nm (12% finer than h_auto = 0.1762 nm)
)
rw = RigidWaterConstraint(triples; oh=model.oh, hh=model.hh, settle_mode=:df64)
```

### 2. Two-Stage `CSVR` Equilibration to Microcanonical `NVE` via `step_many!`

Each box melts from the crystal under fast `CSVR` (``\tau = 0.1\text{ ps}``, 5 ps), relaxes its hydrogen-bond network under gentle `CSVR` (``\tau = 0.5\text{ ps}``, 10 ps) while measuring the model's equilibrium full-step kinetic temperature ``T_{\text{full,eq}}``, removes center-of-mass momentum with `RATTLE` velocity projection, and switches to microcanonical `ConstantVolume(all_grp)` (`VelocityVerlet()`) on the same GPU state:

```julia
all_grp = Group(:all, AllSelection())
oxy_grp = Group(:O, TypeSelection(:O))
msd_obs = MSDObservable(oxy_grp; name=:msd)

sim = Simulation(
    sys;
    groups=Groups(all_grp, oxy_grp),
    integrator=Integrator(
        dt=0.002,
        scheme=VelocityVerlet(),
        forces=[lj, es],
        methods=[ConstantVolume(all_grp; thermostat=CSVR(kT=KB_KJ * 298.0, tau=0.1, interval=1))],
        constraints=[rw],
    ),
    observables=[ThermodynamicObservable(all_grp; name=:thermo), msd_obs],
    precision=Float32,
    seed=seed,
)
prepare!(sim)
step_many!(state(sim), sim.lowlevel_integrator, 0.002, 2_500; compute_energy=false)

# After gentle CSVR (tau = 0.5 ps) and COM removal, switch to microcanonical NVE:
sim.integrator = Integrator(
    dt=0.002,
    scheme=VelocityVerlet(),
    forces=[lj, es],
    methods=[ConstantVolume(all_grp)],
    constraints=[rw],
)
prepare!(sim)
```

### 3. Simultaneous Online `MSDObservable` + Offline `GSDWriter(write_unwrapped=true)` Audit

At SPC/E ``N = 512``, `run.jl` runs a dedicated 20-ps software-parity stage (41 frames at 0.5 ps cadence) attaching both `InMemoryWriter` (recording GPU-side `MSDObservable`) and `GSDWriter(...; write_unwrapped=true)` (exporting `particles/position_unwrapped` maintained by `UnwrapFeature`):

```julia
mem_v = InMemoryWriter(
    schedule=Between(0, 10_000; every=250),
    observables=[msd_obs => [:msd, :elapsed_time]],
    write_start=false,
)
gw_v = GSDWriter(
    gsd_path;
    schedule=Between(0, 10_000; every=250),
    write_start=false,
    mode=:replace,
    write_unwrapped=true,
    sync_on_write=false,
)
sim.writers = Writer[mem_v, gw_v]
prepare!(sim)
run!(sim, Stage(:gsd_verify, steps=10_000; reset_step=0, reset_observables=true))
```

In `analyze.jl`, every GSD frame is read back with `read_gsd_frame!(gsd_path; frame=k)` as a software check (`verify_check`) verifying frame-by-frame agreement with the online `MSDObservable`, comparing oxygen-site MSD against mass-weighted ``\text{H}_2\text{O}`` molecular COM MSD, confirming unwrapped O–H bond continuity, measuring system COM drift, and contrasting unwrapped diffusion against naive wrapped-coordinate jumps.

### 4. Multi-Origin Sliding-Window Production and COM-Drift Subtraction

During multi-block production (``10\text{–}14`` independent microcanonical NVE blocks per box, totaling ``0.55\text{–}1.26\text{ ns}`` per box), `run.jl` advances the GPU in 500-step (`1.0 ps`) batches via `step_many!`, reads continuous unwrapped oxygen coordinates from `state(sim).{rx,ry,rz}_unwrap`, logs the maximum block COM displacement, subtracts the instantaneous frame-wise oxygen center of mass, and evaluates the multi-origin sliding-window Einstein MSD over lags ``t \in [0, 16]\text{ ps}``.

In `Float32` PME/ESP + `SETTLE` dynamics, small non-zero net force residuals from reciprocal-mesh interpolation and floating-point constraint arithmetic produce a slow drift of the total center of mass, measured as **`2.24 × 10⁻³ nm` over 20 ps** in the SPC/E ``N = 512`` GSD audit (a negligible ``\sim 5 \times 10^{-6}\text{ nm}^2`` vs. ``0.261\text{ nm}^2`` MSD over 20 ps, though cumulative over longer un-rezeroed trajectories). Re-zeroing COM velocity between blocks and subtracting the instantaneous frame-wise COM before differencing prevents residual COM drift from biasing diffusive slopes; `run.jl` and `analyze.jl` log and report per-block COM drift across all production NVE blocks on fresh runs. Since `ParticleDynamics v1.2.0`, `UnwrapFeature` accumulates unwrapped coordinates in `Float64` even when running `Float32` states, preventing `Float32` displacement stagnation on long trajectories, and `CSVR` removes center-of-mass momentum every `nstcomm = 100` steps by default during canonical runs. Fitting the diffusive slope over ``t \in [3.0, 8.0]\text{ ps}`` (past liquid water's ``\sim 1.5\text{ ps}`` cage/VACF relaxation and ``< 0.4\%`` invariant vs. ``[5, 15]\text{ ps}``) limits Qian–Sheetz–Elson finite-block slope variance (``\propto \tau_{\max} / T_{\text{blk}}``).

---

## Results & Literature Validation

### Part A: `1/L` Hydrodynamic Scaling, Finite-Size Collapse & Extracted Viscosity

![Hydrodynamic finite-size scaling of rigid SPC/E and TIP3P water self-diffusion vs literature](../assets/tutorials/t05_yeh_hummer_scaling.png)

Panel **(a)** shows linear ``1/L`` scaling across ``L \in [1.97, 4.99]\text{ nm}`` for both rigid water models (``R^2_{\text{OLS}} = 0.9826`` for SPC/E, ``0.9866`` for TIP3P; inverse-variance WLS ``\chi^2_{\text{red}} = 0.51`` and ``1.33``). Extrapolating ``1/L \to 0`` yields:

- **TIP3P (direct Yeh & Hummer 2004 benchmark):** ``D_0 = 6.071 \pm 0.038 \times 10^{-5}\text{ cm}^2/\text{s}`` vs. **Yeh & Hummer (2004)** ``6.05 \times 10^{-5}\text{ cm}^2/\text{s}`` (``\Delta D_0 = +0.021 \pm 0.038``, ``0.55\sigma``), and ``\eta = 0.299 \pm 0.017\text{ mPa}\cdot\text{s}`` (``\pm 5.7\%`` relative SE) vs. **Yeh & Hummer (2004)** ``0.31 \pm 0.01\text{ mPa}\cdot\text{s}`` (``\Delta\eta = -0.011 \pm 0.020\text{ mPa}\cdot\text{s}``, ``0.56\sigma``) and **González & Abascal (2010)** Green–Kubo ``0.321\text{ mPa}\cdot\text{s}`` (``\Delta\eta = -0.022 \pm 0.017\text{ mPa}\cdot\text{s}``, ``1.29\sigma``). This recovers TIP3P's well-known ``\approx 2.6\times`` excessive self-diffusion and ``\approx 3\times`` underestimated viscosity relative to experimental water (``2.30 \times 10^{-5}\text{ cm}^2/\text{s}``, ``0.890\text{ mPa}\cdot\text{s}``).
- **SPC/E (González & Abascal 2010 & Tazi et al. 2012 benchmarks):** ``D_0 = 2.775 \pm 0.037 \times 10^{-5}\text{ cm}^2/\text{s}``, consistent with the 298 K scaling (``\approx 2.80 \times 10^{-5}\text{ cm}^2/\text{s}``) of **Tazi et al. (2012)** (``2.97 \pm 0.05 \times 10^{-5}\text{ cm}^2/\text{s}`` at ``300\text{ K}`` and ``0.998\text{ g/cm}^3``), and ``\eta = 0.738 \pm 0.075\text{ mPa}\cdot\text{s}`` (``\pm 10.2\%`` relative statistical uncertainty), consistent with the Green–Kubo viscosity ``0.729\text{ mPa}\cdot\text{s}`` of **González & Abascal (2010)** (``\Delta\eta = +0.009 \pm 0.075\text{ mPa}\cdot\text{s}``, ``0.12\sigma``). Note that an uncorrected 512-molecule box yields ``D_{\text{PBC}}(512) = 2.448 \pm 0.031 \times 10^{-5}\text{ cm}^2/\text{s}``, a ``-12.2\%`` finite-size artifact that can masquerade as closer agreement with experimental water (``2.30 \times 10^{-5}\text{ cm}^2/\text{s}``) if left uncorrected.

Panel **(b)** shows that adding the Yeh–Hummer hydrodynamic correction ``\Delta D_{\text{YH}}(L) = \xi k_B T / (6\pi\eta L)`` removes the ``15.3\%`` (SPC/E) and ``17.2\%`` (TIP3P) drag at ``N = 256``, collapsing all box sizes onto ``D_{\text{corr}}/D_0 = 1``. Panel **(c)** compares the viscosities extracted from the ``1/L`` diffusion slope against the Green–Kubo values of González & Abascal (2010), Yeh & Hummer (2004) for TIP3P, and experimental water.

#### Table 1: WLS `1/L` Extrapolation at T = 298 K vs. Primary Literature

| Water Model | ``D_0`` GPU (``10^{-5}\text{ cm}^2/\text{s}``) | ``D_0`` Literature (``10^{-5}\text{ cm}^2/\text{s}``) | ``\Delta D_0`` (z-score) | ``\eta`` GPU (``\text{mPa}\cdot\text{s}``) | ``\eta`` Literature (``\text{mPa}\cdot\text{s}``) | ``\Delta\eta`` (z-score) | ``R^2_{\text{OLS}}`` | ``\chi^2_{\text{red}}`` | ``R_H`` (nm) |
|---|---:|---|---:|---:|---|---:|---:|---:|---:|
| **SPC/E** | ``2.775 \pm 0.037`` | ``\approx 2.80`` at 298 K (Tazi et al. 2012: ``2.97 \pm 0.05`` at 300 K) | ``-0.025 \pm 0.062`` (``0.40\sigma``) | ``0.738 \pm 0.075`` | ``0.729`` (González & Abascal 2010, GK) | ``+0.009 \pm 0.075`` (``0.12\sigma``) | 0.9826 | ``0.51`` | ``0.1067`` |
| **TIP3P** | ``6.071 \pm 0.038`` | ``6.05`` (Yeh & Hummer 2004) | ``+0.021 \pm 0.038`` (``0.55\sigma``) | ``0.299 \pm 0.017`` | ``0.31 \pm 0.01`` (YH 2004); ``0.321`` (G&A 2010, GK) | ``-0.011 \pm 0.020`` (``0.56\sigma`` vs. YH); ``-0.022 \pm 0.017`` (``1.29\sigma`` vs. G&A) | 0.9866 | ``1.33`` | ``0.1201`` |

*Experimental water at 298 K: ``D_0 = 2.30 \times 10^{-5}\text{ cm}^2/\text{s}`` (Holz et al. 2000), ``\eta = 0.890\text{ mPa}\cdot\text{s}``. Note that the SPC/E viscosity from a 4-point ``1/L`` slope carries a ``\pm 10.2\%`` statistical uncertainty (`±0.075 mPa·s`), so the close central value (`0.738` vs. `0.729 mPa·s`) reflects statistical consistency (`0.12σ`) rather than `1%` precision.*

#### Table 2: Per-Box Production Summary, Finite-Size Collapse, Stability & GPU Throughput

| Run (`model / ens`) | ``N_{\text{mol}}`` | ``L`` (nm) | ``1/L`` (``\text{nm}^{-1}``) | Prod. (ns) | ``\langle T_{\text{full}} \rangle`` (K) | ``D_{\text{PBC}}`` (``10^{-5}\text{ cm}^2/\text{s}``) | Drag ``\Delta D_{\text{YH}}`` | ``D_{\text{corr}}`` (``10^{-5}\text{ cm}^2/\text{s}``) | ``\|\Delta E/E\|_{\text{rms}}`` | ``\max\|\Delta r_{OH}\|`` (nm) | GPU Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `spce / nve` | 256 | 1.9731 | 0.5068 | 1.26 | ``296.04 \pm 0.42`` | ``2.346 \pm 0.014`` | ``-15.3\%`` | ``2.771 \pm 0.045`` | ``1.04 \times 10^{-4}`` | ``6.78 \times 10^{-8}`` | 14,126 steps/s |
| `spce / nve` | 512 | 2.4859 | 0.4023 | 1.02 | ``295.26 \pm 0.35`` | ``2.448 \pm 0.031`` | ``-12.2\%`` | ``2.786 \pm 0.046`` | ``1.08 \times 10^{-4}`` | ``1.15 \times 10^{-7}`` | 13,912 steps/s |
| `spce / nve` | 1024 | 3.1321 | 0.3193 | 0.80 | ``295.84 \pm 0.32`` | ``2.526 \pm 0.026`` | ``-9.7\%`` | ``2.794 \pm 0.038`` | ``9.22 \times 10^{-5}`` | ``1.39 \times 10^{-7}`` | 9,606 steps/s |
| `spce / nve` | 4096 | 4.9719 | 0.2011 | 0.55 | ``295.67 \pm 0.20`` | ``2.593 \pm 0.024`` | ``-6.1\%`` | ``2.762 \pm 0.030`` | ``5.99 \times 10^{-5}`` | ``2.69 \times 10^{-7}`` | 9,016 steps/s |
| `tip3p / nve` | 256 | 1.9804 | 0.5050 | 1.26 | ``295.18 \pm 0.41`` | ``5.006 \pm 0.030`` | ``-17.2\%`` | ``6.050 \pm 0.067`` | ``1.73 \times 10^{-4}`` | ``8.30 \times 10^{-8}`` | 14,560 steps/s |
| `tip3p / nve` | 512 | 2.4951 | 0.4008 | 1.02 | ``296.16 \pm 0.54`` | ``5.257 \pm 0.029`` | ``-13.7\%`` | ``6.086 \pm 0.056`` | ``1.43 \times 10^{-4}`` | ``1.27 \times 10^{-7}`` | 13,912 steps/s |
| `tip3p / nve` | 1024 | 3.1437 | 0.3181 | 0.80 | ``295.78 \pm 0.42`` | ``5.469 \pm 0.042`` | ``-10.8\%`` | ``6.127 \pm 0.057`` | ``1.39 \times 10^{-4}`` | ``1.53 \times 10^{-7}`` | 9,850 steps/s |
| `tip3p / nve` | 4096 | 4.9903 | 0.2004 | 0.55 | ``296.11 \pm 0.23`` | ``5.650 \pm 0.016`` | ``-6.8\%`` | ``6.065 \pm 0.029`` | ``8.93 \times 10^{-5}`` | ``2.52 \times 10^{-7}`` | 9,057 steps/s |
| `spce / csvr_weak` | 512 | 2.4859 | 0.4023 | 0.45 | ``297.47 \pm 1.24`` | ``2.524 \pm 0.058`` | — | — | NVT (``\tau=2\text{ ps}``) | ``1.20 \times 10^{-7}`` | 13,073 steps/s |

*All 9 runs executed with `compact_fft=true`, `rw_fast_path=true`, `0` NaNs, per-box Einstein MSD linearity ``R^2 \ge 0.999985`` across ``[3, 8]\text{ ps}``, and `SETTLE` bond errors ``\max|\Delta r_{OH}| \le 2.69 \times 10^{-7}\text{ nm}`` (software check ``< 10^{-6}\text{ nm}``). Notice that ``|\Delta E/E|_{\text{rms}}`` is tightest at ``N = 4096`` where the shared ``32^3`` mesh (`h = 0.155–0.156 nm`) remains 12% finer than the automatic ``C^2``-ESP spacing (`h_auto = 0.1762 nm`).*

---

### Part B: Diffusive MSD Convergence, `GSDWriter(write_unwrapped=true)` Software Check & Weak-CSVR Comparison

![Mean-squared displacement convergence and online vs offline GSD unwrapped trajectory parity](../assets/tutorials/t05_msd_unwrap_diagnostics.png)

Panel **(a)** displays the block-averaged multi-origin oxygen MSD curves (with ``\pm 2\sigma`` uncertainty ribbons) for the smallest (``N=256``) and largest (``N=4096``) boxes of both models, showing entry into the linear diffusive regime inside the shaded ``[3, 8]\text{ ps}`` fit window and resolving the hydrodynamic slope widening from ``L \approx 1.98\text{ nm}`` to ``L \approx 4.98\text{ nm}``.

Panel **(b)** audits `UnwrapFeature` on the 20-ps (41-frame) SPC/E ``N = 512`` verification trajectory, separating software/API checks from physical diagnostics:

| Category | Metric | Production Result | Reference / Interpretation |
|---|---|---:|---|
| **Software check** | Online `MSDObservable` vs. Offline `read_gsd_frame!` (O) | ``1.351 \times 10^{-9}\text{ nm}^2`` | Frame-by-frame numerical parity (`< 1e-6 nm²`, Float32 rounding) |
| **Software check** | Unwrapped O–H intramolecular integrity | ``2.78 \times 10^{-5}\text{ nm}`` | Zero periodic box tears (`< 1e-3 nm`; box length ``L = 2.49\text{ nm}``) |
| **Diagnostic** | System COM drift over 20-ps GSD check | ``2.24 \times 10^{-3}\text{ nm}`` | Finite-precision Float32 PME/SETTLE force residual; removed via frame-wise COM subtraction |
| **Diagnostic** | Offline Oxygen MSD vs. Molecular ``\text{H}_2\text{O}`` COM MSD | ``1.265 \times 10^{-3}\text{ nm}^2`` | Constant rotational lever-arm offset (``< 0.5\%`` of ``20\text{ ps}`` MSD) |
| **Diagnostic** | Wrapped vs. Unwrapped MSD at ``t = 20\text{ ps}`` | ``1.485`` vs. ``0.261\text{ nm}^2`` | Wrapped coordinates overstate MSD by ``5.7\times`` via box-edge jumps |
| **Physics check** | Weak `CSVR` (``\tau = 2.0\text{ ps}``) vs. Pure `NVE` (``N = 512``) | ``\Delta D = +0.076 \pm 0.066 \times 10^{-5}\text{ cm}^2/\text{s}`` (``1.16\sigma``) | Consistent (`+3.10% ± 2.69%`), with `csvr_weak` ``+2.21 \pm 1.29\text{ K}`` warmer |

---

## Files

- `tutorials/T05_yeh_hummer_diffusion/run.jl`: GPU multi-box rigid-water driver (`SPC/E` + `TIP3P` microcanonical `NVE` sweep with per-model `<T_full>` calibration and per-block COM-drift logging, weak `CSVR` parity run, and simultaneous online `MSDObservable` + `GSDWriter(write_unwrapped=true)` audit).
- `tutorials/T05_yeh_hummer_diffusion/analyze.jl`: Offline `read_gsd_frame!` software audit, block-averaged Einstein diffusion analysis, inverse-variance WLS Yeh–Hummer ``1/L`` regression for ``(D_0, \eta, R_H)``, and separated software checks, diagnostics, and physical consistency tests.
- `tutorials/T05_yeh_hummer_diffusion/plot.py`: 300-DPI Matplotlib figure generator.

## References

1. I.-C. Yeh and G. Hummer, *"System-size dependence of diffusion coefficients and viscosities from molecular dynamics simulations with periodic boundary conditions,"* *J. Phys. Chem. B* **108**(40), 15873–15879 (2004). DOI: [10.1021/jp0477147](https://doi.org/10.1021/jp0477147)
2. M. A. González and J. L. F. Abascal, *"The shear viscosity of rigid water models,"* *J. Chem. Phys.* **132**(9), 096101 (2010). DOI: [10.1063/1.3330544](https://doi.org/10.1063/1.3330544)
3. S. Tazi, A. Boţan, M. Salanne, V. Marry, P. Turq, and B. Rotenberg, *"Diffusion coefficient and shear viscosity of rigid water models,"* *J. Phys.: Condens. Matter* **24**(28), 284117 (2012). DOI: [10.1088/0953-8984/24/28/284117](https://doi.org/10.1088/0953-8984/24/28/284117)
4. B. Dünweg and K. Kremer, *"Molecular dynamics simulation of a polymer chain in solution,"* *J. Chem. Phys.* **99**(9), 6983–6997 (1993). DOI: [10.1063/1.465445](https://doi.org/10.1063/1.465445)
5. H. J. C. Berendsen, J. R. Grigera, and T. P. Straatsma, *"The missing term in effective pair potentials,"* *J. Phys. Chem.* **91**(24), 6269–6271 (1987). DOI: [10.1021/j100308a038](https://doi.org/10.1021/j100308a038)
6. W. L. Jorgensen, J. Chandrasekhar, J. D. Madura, R. W. Impey, and M. L. Klein, *"Comparison of simple potential functions for simulating liquid water,"* *J. Chem. Phys.* **79**(2), 926–935 (1983). DOI: [10.1063/1.445869](https://doi.org/10.1063/1.445869)
7. G. Bussi, D. Donadio, and M. Parrinello, *"Canonical sampling through velocity rescaling,"* *J. Chem. Phys.* **126**(1), 014101 (2007). DOI: [10.1063/1.2408420](https://doi.org/10.1063/1.2408420)
8. M. Holz, S. R. Heil, and A. Sacco, *"Temperature-dependent self-diffusion coefficients of water and six selected molecular liquids for calibration in accurate ``^1\text{H}`` NMR PFG measurements,"* *Phys. Chem. Chem. Phys.* **2**(20), 4740–4742 (2000). DOI: [10.1039/b005319h](https://doi.org/10.1039/b005319h)
9. S. Miyamoto and P. A. Kollman, *"SETTLE: An analytical version of the SHAKE and RATTLE algorithm for rigid water models,"* *J. Comput. Chem.* **13**(8), 952–962 (1992). DOI: [10.1002/jcc.540130805](https://doi.org/10.1002/jcc.540130805)
