# Tutorial T01: Equation of State & Transport of the Lennard-Jones Fluid

This tutorial evaluates the `ParticleDynamics v1.2.0` high-level `Workflow` API and fused `:ell` microcanonical (`VelocityVerlet()` NVE) GPU engine against two standard benchmarks of liquid-state statistical mechanics:

1. **Thermodynamics (Equation of State):** Comparison of tail-corrected GPU NVE simulations (`vdw_modifier=:none`, ``r_c = 3.5\sigma``) against the 33-parameter empirical Modified Benedict–Webb–Rubin (MBWR) correlation of **Johnson, Zollweg & Gubbins (1993)** across five dense liquid states (with reference to the modern equation of state of **Thol et al. 2016**), contrasted against the distinct truncated-and-shifted Lennard-Jones fluid (`vdw_modifier=:potential_shift`, ``r_c = 2.5\sigma``, **Thol et al. 2015**).
2. **Transport (Self-Diffusion):** Independent evaluation of the self-diffusion coefficient ``D^*`` in microcanonical NVE production via both the Einstein mean-squared displacement slope (`MSDObservable`) and the Green–Kubo velocity autocorrelation integral (`VACFObservable`), compared against **Meier, Laesecke & Kabelac (2004)** after applying the **Yeh & Hummer (2004)** periodic hydrodynamic finite-size correction at ``N = 2048``.

## Trajectory Visualization

![Studio Fresnel snapshot of the dense 3D Lennard-Jones liquid and its first coordination shell](../assets/tutorials/t01_snapshot.png)

*Path-traced Fresnel studio snapshot (`tutorials/render_snapshots.py --targets T01`) of the dense 3D Lennard-Jones liquid (``\rho^* = 0.80, T^* = 0.90``) highlighting a central tagged atom and its first coordination shell inside the periodic simulation cell.*

## What You Will Learn

- Building a 3D periodic system with [`ParticleSystem`](@ref), [`Group`](@ref), and [`CellList`](@ref) on the `:ell` GPU backend in `Float64`.
- Equilibrating in the canonical ensemble with [`CSVR`](@ref) via GPU-batched [`step_many!`](@ref), then switching cleanly to microcanonical [`ConstantVolume`](@ref) (`VelocityVerlet()`) NVE on the same GPU state.
- Distinguishing the full-potential Lennard-Jones fluid (`vdw_modifier=:none` + isotropic dispersion tail corrections) from the truncated-and-shifted LJTS fluid (`vdw_modifier=:potential_shift`, ``r_c = 2.5\sigma``), and isolating the effect of potential shifting on NVE energy conservation at matched cutoff.
- Measuring and cross-checking thermodynamic and transport quantities with [`ThermodynamicObservable`](@ref), [`VirialObservable`](@ref), [`PressureObservable`](@ref), [`MSDObservable`](@ref), [`VACFObservable`](@ref), [`TableWriter`](@ref), and [`InMemoryWriter`](@ref).

## Running the Tutorial

All scripts live in `tutorials/T01_lj_eos_transport/`:

```bash
# Quick GPU smoke check (N = 256)
TUTORIAL_FAST=1 julia --project tutorials/T01_lj_eos_transport/run.jl
TUTORIAL_FAST=1 julia --project tutorials/T01_lj_eos_transport/analyze.jl

# Full production validation (N = 2048, rc = 3.5, :ell CellList)
julia --project tutorials/T01_lj_eos_transport/run.jl
julia --project tutorials/T01_lj_eos_transport/analyze.jl

# Regenerate documentation figures (300 DPI)
python3 tutorials/T01_lj_eos_transport/plot.py
```

---

## Physics Background

### Reduced Units, Long-Range Dispersion Tails, and the LJTS Fluid

We work in standard reduced Lennard-Jones units (``\sigma = 1``, ``\varepsilon = 1``, ``m = 1``, ``k_B = 1``), where time is measured in ``\tau_{\text{LJ}} = \sigma\sqrt{m/\varepsilon}``, number density is ``\rho^* = N\sigma^3 / V``, temperature is ``T^* = k_B T / \varepsilon``, pressure is ``P^* = P\sigma^3 / \varepsilon``, and self-diffusion is ``D^* = D\sqrt{m/(\varepsilon\sigma^2)}``. The full pair potential is

```math
u_{\text{LJ}}(r) = 4\varepsilon \left[ \left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6} \right].
```

In a finite periodic box, interactions are truncated at a cutoff radius ``r_c``. Two distinct thermodynamic models are examined here:

- **Full Lennard-Jones fluid approximated via unshifted cutoff + analytical tail corrections (`vdw_modifier=:none`, ``r_c = 3.5\sigma``):** Assuming an isotropic fluid with radial distribution function ``g(r) \approx 1`` for ``r > r_c``, the omitted long-range dispersion contributions to the configurational energy per particle and pressure are

```math
\frac{\Delta U_{\text{tail}}}{N} = \frac{8}{3}\pi\rho^*\left(\frac{1}{3 r_c^9} - \frac{1}{r_c^3}\right), \qquad \Delta P_{\text{tail}} = \frac{16}{3}\pi(\rho^*)^2\left(\frac{2}{3 r_c^9} - \frac{1}{r_c^3}\right).
```

  We compare the tail-corrected simulation averages against the 33-parameter MBWR equation of state of **Johnson, Zollweg & Gubbins (1993)**. Because the JZG MBWR formula is an empirical correlation fitted to historical simulation data, it carries a pressure fit uncertainty of roughly ``0.5\text{–}1\%`` (``\sim 0.01`` in ``P^*``) at dense liquid states; modern high-accuracy multiparameter equations of state such as **Thol et al. (2016)** quantify these small residuals in detail. Additional small systematic offsets arise from the isotropic ``g(r)=1`` tail approximation beyond ``r_c = 3.5\sigma`` and ``\mathcal{O}(1/N)`` finite-size NVE ensemble effects at ``N = 2048``.

- **Truncated-and-shifted Lennard-Jones fluid (`vdw_modifier=:potential_shift`, ``r_c = 2.5\sigma``):** Shifting the pair potential by ``-u_{\text{LJ}}(r_c)`` removes the energy jump at ``r = r_c`` while leaving pair forces unchanged for ``r < r_c``. Without long-range dispersion tails, this defines a distinct thermodynamic model, the Lennard-Jones truncated-and-shifted (LJTS) fluid (**Thol et al. 2015**), which has a lower critical temperature, higher pressures, and less negative configurational energies than the full Lennard-Jones fluid at the same ``(T^*, \rho^*)``. Accordingly, `analyze.jl` reports LJTS thermodynamics as a separate diagnostic rather than validating it against the full-LJ MBWR correlation.

### Einstein vs Green–Kubo Self-Diffusion and Finite-Size Correction

In microcanonical NVE dynamics with zero center-of-mass momentum (``\sum_i \mathbf{v}_i = \mathbf{0}``), the translational self-diffusion coefficient ``D^*`` can be evaluated by two complementary estimators:

1. **Einstein relation (`MSDObservable`):** From the long-time linear slope of the unwrapped mean-squared displacement,

```math
D^*_{\text{MSD}} = \lim_{t \to \infty} \frac{1}{6}\frac{d}{dt}\left\langle |\mathbf{r}(t) - \mathbf{r}(0)|^2 \right\rangle.
```

2. **Green–Kubo relation (`VACFObservable`):** From the time integral of the velocity autocorrelation function ``Z(t) = \langle \mathbf{v}(t)\cdot\mathbf{v}(0) \rangle`` (with equipartition normalization ``Z(0) = 3 T^*``),

```math
D^*_{\text{GK}} = \frac{1}{3} \int_0^{\infty} \langle \mathbf{v}(t)\cdot\mathbf{v}(0) \rangle \, dt.
```

   In dense liquids, momentum conservation produces a positive hydrodynamic ``t^{-3/2}`` long-time tail in ``Z(t)``; truncating the Green–Kubo integral at a short upper limit ``t_{\max}`` therefore tends to underestimate ``D^*_{\text{GK}}`` slightly relative to the long-time Einstein MSD slope.

Because periodic boundary conditions couple a diffusing particle to its periodic images through hydrodynamic momentum conservation, a finite cubic box of side length ``L = (N/\rho^*)^{1/3}`` underestimates the infinite-system self-diffusion coefficient ``D^*_\infty`` according to the **Yeh & Hummer (2004)** relation:

```math
D^*_\infty = D^*_{\text{PBC}}(L) + \frac{\xi\, T^*}{6\pi\,\eta^*\, L}, \qquad \xi \approx 2.837297,
```

where ``\eta^*`` is the shear viscosity of the fluid (taken here from Meier, Laesecke & Kabelac 2004, Part I). At ``N = 2048`` (``L \approx 13.4\text{–}13.7\sigma``), this correction contributes ``\Delta D^*_{\text{YH}} \approx +0.0041\text{–}0.0046`` (``\approx 7\text{–}8\%`` of ``D^*``). Note that in this tutorial the Yeh–Hummer correction is **applied** at a single box size using literature viscosities to compare against ``D^*_\infty``; an independent test of ``1/L`` hydrodynamic scaling across multiple system sizes is carried out in Tutorial **T05**.

---

## Workflow API Walkthrough

### 1. System Construction, CSVR Equilibration, and NVE Handoff

`tutorials/T01_lj_eos_transport/run.jl` initializes an ``8 \times 8 \times 8`` cubic FCC crystal (``N = 2048``) at target density ``\rho^*`` with zero-drift Maxwell–Boltzmann velocities, melts and equilibrates it in NVT with [`CSVR`](@ref) using GPU-batched [`step_many!`](@ref), and replaces `sim.integrator` with microcanonical `ConstantVolume(all_grp)` (`VelocityVerlet()`) NVE on the same GPU state:

```julia
using ParticleDynamics

all_grp = Group(:all, AllSelection())
lj = LennardJones(
    epsilon=1.0,
    sigma=1.0,
    cutoff=3.5,
    vdw_modifier=:none,           # compare with :potential_shift at cutoff=2.5
    pairs=:neighborlist,
    neighborlist=CellList(buffer=0.4, capacity=384, rebuild_interval=10),
)

thermo   = ThermodynamicObservable(all_grp; name=:thermo)
virial   = VirialObservable(all_grp; name=:virial)
press    = PressureObservable(name=:press)
msd_obs  = MSDObservable(all_grp; name=:msd)
vacf_obs = VACFObservable(all_grp; name=:vacf)

# Stage 1: Canonical CSVR equilibration with GPU super-batched step_many!
sim = Simulation(
    system;
    groups=Groups(all_grp),
    integrator=Integrator(
        dt=0.004,
        scheme=VelocityVerlet(),
        forces=[lj],
        methods=[ConstantVolume(all_grp; thermostat=CSVR(kT=T_target, tau=0.2))],
    ),
    observables=[thermo, virial, press, msd_obs, vacf_obs],
    precision=Float64,
    seed=seed,
)
prepare!(sim)
step_many!(state(sim), sim.lowlevel_integrator, 0.004, 6_000; compute_energy=false)

# Stage 2: Switch to microcanonical :ell fused VelocityVerlet() NVE
sim.integrator = Integrator(
    dt=0.004,
    scheme=VelocityVerlet(),
    forces=[lj],
    methods=[ConstantVolume(all_grp)],
)
prepare!(sim)
```

Before starting NVE production, `run.jl` removes center-of-mass momentum and runs two brief NVE settle passes (`InMemoryWriter`) with a one-shot kinetic-energy adjustment ``\Delta E = C_v N (T^*_{\text{target}} - \langle T^* \rangle)``, placing ``\langle T^* \rangle_{\text{NVE}}`` within ``\pm 0.003`` of ``T^*_{\text{target}}``.

### 2. EOS Production with `TableWriter`, `VirialObservable`, and `PressureObservable`

During EOS production (`20,000` NVE steps = ``80\,\tau_{\text{LJ}}``, sampled every 25 steps so `run!` executes 24-step CUDA-graph `step_many!` batches between samples), `TableWriter` logs temperature, energies, scalar virial ``W``, and mechanical pressure ``P = (2K + W)/(3V)``:

```julia
table = TableWriter(
    csv_path;
    every=25,
    observables=[
        thermo => [:temperature, :kinetic_energy, :potential_energy, :total_energy],
        virial => [:virial],
        press  => [:pressure, :volume, :density],
    ],
    mode=:replace,
)
sim.writers = Writer[table]
prepare!(sim)
run!(sim, Stage(:eos_production, steps=20_000; reset_step=0, reset_observables=true))
```

In `analyze.jl`, checking that `press.pressure` matches ``(2 K + W)/(3 V)`` from `thermo.kinetic_energy` and `virial.virial` (to ``\le 1.95 \times 10^{-7}``, limited by table formatting) is reported via `verify_check` as a software API consistency check (separate from physical validation) because both observables read the same GPU kinetic-energy and virial accumulators.

Since `v1.2.0`, `CSVR` removes center-of-mass momentum every `nstcomm = 100` steps by default during canonical equilibration, and `MSDObservable` uses `Float64` unwrapped coordinate tracking regardless of simulation precision.

### 3. Multi-Window Transport with `MSDObservable`, `VACFObservable`, and `InMemoryWriter`

Because `MSDObservable` and `VACFObservable` compute displacements and velocity inner products relative to the current observable reference configuration on the GPU, combining [`InMemoryWriter`](@ref) with `schedule = Between(0, win_steps; every=sample_every)` and `Stage(...; reset_step=0, reset_observables=true)` collects multi-origin ensembles without host velocity dumps:

- **MSD:** 16 independent windows ``\times`` 3,000 steps (``12.0\,\tau_{\text{LJ}}`` each, sampled every 25 steps = ``0.1\,\tau_{\text{LJ}}``); Einstein slope fitted over the linear diffusive window ``t \in [3.0, 10.5]\,\tau_{\text{LJ}}``.
- **VACF:** The recorded production table below used 160 windows ``\times`` 500 steps (``2.0\,\tau_{\text{LJ}}`` each, sampled every 4 steps = ``0.016\,\tau_{\text{LJ}}``), grouped into 8 contiguous blocks of 20 windows with plateau ``t \in [1.5, 2.0]\,\tau_{\text{LJ}}``. To reduce truncation of the hydrodynamic ``t^{-3/2}`` long-time tail on fresh runs, `run.jl` now defaults to `vacf_win_steps = 1_000` (``4.0\,\tau_{\text{LJ}}``, plateau ``t \in [3.0, 4.0]\,\tau_{\text{LJ}}``).

---

## Results & Literature Comparison

### Part A: Equation of State vs Johnson, Zollweg & Gubbins (1993)

![Lennard-Jones Equation of State vs Johnson et al. (1993) MBWR](../assets/tutorials/t01_eos_mbwr.png)

Across all five tail-corrected GPU NVE runs (``N = 2048``, `vdw_modifier=:none`, ``r_c = 3.5\sigma``, `Float64`, ``\Delta t = 0.004``), configurational energy ``U^*_{\text{full}}/N`` agrees with the Johnson, Zollweg & Gubbins (1993) MBWR correlation within **``-0.23\%`` to ``+0.14\%``** (absolute differences ``-0.0141`` to ``+0.0082\,\varepsilon``), and pressure ``P^*_{\text{full}}`` lies within **``|\Delta P^*| \le 0.0146``**.

Looking closely at the pressure residuals reveals a **systematic negative offset** across all five full-LJ states (``\Delta P^* = -0.0028`` to ``-0.0145``, corresponding to ``-0.73\sigma`` to ``-10.4\sigma`` relative to the simulation 8-block SEM alone):

- At ``(T^* = 0.90, \rho^* = 0.8000)``, ``P^*_{\text{full}} = 0.5232 \pm 0.0014`` sits ``-0.0145 \pm 0.0014`` (**``-2.71\%``**, ``-10.4\sigma``) below the JZG MBWR value ``0.5378``.
- At ``(T^* = 0.85, \rho^* = 0.8442)`` and ``(T^* = 1.00, \rho^* = 0.9000)``, the offsets are ``-0.0096 \pm 0.0029`` (``-1.00\%``, ``-3.3\sigma``) and ``-0.0108 \pm 0.0025`` (``-0.33\%``, ``-4.3\sigma``).
- At ``(T^* = 1.00, \rho^* = 0.8500)`` and ``(T^* = 1.00, \rho^* = 0.7000)``, the differences are statistically small: ``-0.0032 \pm 0.0044`` (``-0.16\%``, ``-0.73\sigma``) and ``-0.0028 \pm 0.0030`` (``-13.9\%`` relative because ``P^* \approx 0.02`` is near zero pressure, ``-0.93\sigma``).

These ``0.003\text{–}0.015`` pressure offsets are comparable to the known empirical fit uncertainty of the 1993 JZG MBWR correlation at dense liquid states (``\sim 0.5\text{–}1\%`` in pressure; see Thol et al. 2016), together with the isotropic ``g(r)=1`` tail-correction approximation at ``r_c = 3.5\sigma`` and ``\mathcal{O}(1/N)`` finite-size NVE ensemble differences at ``N = 2048``.

#### Table 1a: Full Lennard-Jones Fluid (`:none`, ``r_c = 3.5\sigma`` + analytical tail) vs JZG (1993) MBWR

| State (``T^*, \rho^*``) | ``\langle T^* \rangle`` | ``U^*_{\text{full}}/N`` (GPU) | ``U^*_{\text{MBWR}}/N`` | ``\Delta U^* \pm \text{SE}`` (``\%``) | ``P^*_{\text{full}}`` (GPU) | ``P^*_{\text{MBWR}}`` | ``\Delta P^* \pm \text{SE}`` (``\%``, ``z``) | NVE ``\|\Delta E/E\|_{\text{rms}}`` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ``(0.85, 0.8442)`` | ``0.8504 \pm 0.0004`` | ``-5.9418 \pm 0.0006`` | ``-5.9500`` | ``+0.0082 \pm 0.0006`` (``+0.14\%``) | ``0.9503 \pm 0.0029`` | ``0.9599`` | ``-0.0096 \pm 0.0029`` (``-1.00\%``, ``-3.3\sigma``) | ``2.49 \times 10^{-5}`` |
| ``(0.90, 0.8000)`` | ``0.8999 \pm 0.0003`` | ``-5.6246 \pm 0.0005`` | ``-5.6222`` | ``-0.0024 \pm 0.0005`` (``-0.04\%``) | ``0.5232 \pm 0.0014`` | ``0.5378`` | ``-0.0145 \pm 0.0014`` (``-2.71\%``, ``-10.4\sigma``) | ``2.81 \times 10^{-5}`` |
| ``(1.00, 0.8500)`` | ``1.0003 \pm 0.0006`` | ``-5.8148 \pm 0.0008`` | ``-5.8026`` | ``-0.0122 \pm 0.0008`` (``-0.21\%``) | ``1.9584 \pm 0.0044`` | ``1.9617`` | ``-0.0032 \pm 0.0044`` (``-0.16\%``, ``-0.73\sigma``) | ``2.96 \times 10^{-5}`` |
| ``(1.00, 0.7000)`` | ``1.0006 \pm 0.0005`` | ``-4.8903 \pm 0.0008`` | ``-4.8846`` | ``-0.0057 \pm 0.0008`` (``-0.12\%``) | ``0.0174 \pm 0.0030`` | ``0.0202`` | ``-0.0028 \pm 0.0030`` (``-13.9\%``, ``-0.93\sigma``) | ``3.51 \times 10^{-5}`` |
| ``(1.00, 0.9000)`` | ``1.0028 \pm 0.0004`` | ``-6.0525 \pm 0.0006`` | ``-6.0384`` | ``-0.0141 \pm 0.0006`` (``-0.23\%``) | ``3.2906 \pm 0.0025`` | ``3.3014`` | ``-0.0108 \pm 0.0025`` (``-0.33\%``, ``-4.3\sigma``) | ``2.91 \times 10^{-5}`` |

*(MBWR reference values are evaluated at each run's measured NVE temperature ``\langle T^* \rangle``; ``z``-scores use only the simulation 8-block SEM and do not include the ``\sim 0.5\text{–}1\%`` empirical fit uncertainty of JZG 1993. Software API parity check: ``\max |P_{\text{obs}} - (2K+W)/(3V)| \le 1.95 \times 10^{-7}`` across all runs.)*

#### Table 1b: Truncated-and-Shifted LJTS Fluid (`:potential_shift`, ``r_c = 2.5\sigma``; Diagnostic)

The three `:potential_shift` runs represent the distinct LJTS fluid (**Thol et al. 2015**) rather than the full Lennard-Jones fluid, so they are reported as non-gated diagnostics alongside their thermodynamic offset relative to the full-LJ fluid:

| State (``T^*, \rho^*``) | ``\langle T^* \rangle`` | ``U^*_{\text{LJTS}}/N`` (GPU) | Offset vs Full-LJ ``\Delta U^*`` | ``P^*_{\text{LJTS}}`` (GPU) | Offset vs Full-LJ ``\Delta P^*`` | NVE ``\|\Delta E/E\|_{\text{rms}}`` |
|---|---:|---:|---:|---:|---:|---:|
| ``(0.85, 0.8442)`` | ``0.8509 \pm 0.0004`` | ``-5.0489 \pm 0.0005`` | ``+0.900`` | ``1.7046 \pm 0.0035`` | ``+0.741`` | ``1.29 \times 10^{-5}`` |
| ``(0.90, 0.8000)`` | ``0.8982 \pm 0.0005`` | ``-4.7823 \pm 0.0008`` | ``+0.842`` | ``1.1809 \pm 0.0049`` | ``+0.651`` | ``1.22 \times 10^{-5}`` |
| ``(1.00, 0.8500)`` | ``1.0039 \pm 0.0007`` | ``-4.9189 \pm 0.0011`` | ``+0.880`` | ``2.7138 \pm 0.0043`` | ``+0.732`` | ``1.54 \times 10^{-5}`` |

**Note on NVE energy conservation and cutoff confounding:** Although the recorded `:potential_shift` runs at ``r_c = 2.5\sigma`` show smaller relative RMS energy fluctuations (``1.22\text{–}1.54 \times 10^{-5}``) than the `:none` runs at ``r_c = 3.5\sigma`` (``2.49\text{–}3.51 \times 10^{-5}``), comparing those two sets directly confounds the continuous potential shift with the change in cutoff radius ``r_c`` (both the pair-crossing flux and the energy jump ``|u_{\text{LJ}}(r_c)|`` vary strongly with ``r_c``, and ``|E|`` itself differs between LJTS and full LJ). To isolate the pure effect of `vdw_modifier=:potential_shift` cleanly, `run.jl` now includes a matched-cutoff unshifted control (`unshifted_rc25_T090_r0800`, `:none` at ``r_c = 2.5\sigma``) paired directly against `shift_T090_r0800` on fresh runs.

---

### Part B: Self-Diffusion Transport vs Meier, Laesecke & Kabelac (2004)

![Lennard-Jones Self-Diffusion: VACF, Green-Kubo vs Einstein Parity, and MSD](../assets/tutorials/t01_transport_diffusion.png)

At both dense liquid states, the normalized VACF ``Z(t)/Z(0)`` exhibits the expected dense-fluid **cage backscattering minimum** (``Z(t) < 0`` near ``t \approx 0.20\,\tau_{\text{LJ}}``, deeper at ``\rho^* = 0.85`` than at ``\rho^* = 0.80``), while the Einstein MSD enters a linear diffusive regime (``R^2 > 0.9999`` over ``t \in [3.0, 10.5]\,\tau_{\text{LJ}}``). Comparing the two estimators honestly across both state points:

- At ``(T^* = 0.90, \rho^* = 0.80)``, the recorded ``2.0\,\tau_{\text{LJ}}`` Green–Kubo integral and the Einstein MSD slope agree within statistical noise: ``D^*_{\text{MSD}} - D^*_{\text{GK}} = -0.00001 \pm 0.00102`` (``-0.02\% \pm 1.73\%``, ``-0.01\sigma``).
- At the denser state ``(T^* = 1.00, \rho^* = 0.85)``, however, ``D^*_{\text{GK}}`` lies below ``D^*_{\text{MSD}}`` by ``+0.00229 \pm 0.00088`` (**``+4.43\% \pm 1.69\%``**, **``2.61\sigma``**). This systematic ``D^*_{\text{GK}} < D^*_{\text{MSD}}`` deficit is physically expected when truncating the Green–Kubo integral at ``t_{\max} = 2.0\,\tau_{\text{LJ}}``, which cuts off the positive hydrodynamic ``t^{-3/2}`` long-time tail (more pronounced at higher density). Extending the VACF correlation window to ``4.0\,\tau_{\text{LJ}}`` (now the default in `run.jl` for fresh runs) reduces this truncation bias.

| State (``T^*, \rho^*``) | ``\langle T^* \rangle`` | ``Z(0) / (3\langle T^* \rangle)`` | ``D^*_{\text{MSD}}`` (``N=2048``) | ``D^*_{\text{GK}}`` (``N=2048``, ``2\tau``) | ``D^*_{\text{MSD}} - D^*_{\text{GK}}`` (``\%``, ``z``) | ``\Delta D^*_{\text{YH}}`` (applied) | ``D^*_\infty`` (MSD / GK) | Meier et al. (2004) Ref. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ``(0.90, 0.80)`` | ``0.8999`` | ``1.0010`` | ``0.05931 \pm 0.00087`` | ``0.05932 \pm 0.00054`` | ``-0.00001 \pm 0.00102`` (``-0.02\%``, ``-0.01\sigma``) | ``+0.00463`` (``\eta^*=2.14``) | ``0.0639 / 0.0640`` | ``D^*_{\text{PBC}} \approx 0.059``, ``D^*_\infty \approx 0.064`` |
| ``(1.00, 0.85)`` | ``1.0006`` | ``1.0002`` | ``0.05287 \pm 0.00082`` | ``0.05058 \pm 0.00031`` | ``+0.00229 \pm 0.00088`` (``+4.43\%``, ``+2.61\sigma``) | ``+0.00407`` (``\eta^*=2.76``) | ``0.0569 / 0.0547`` | ``D^*_{\text{PBC}} \approx 0.051``, ``D^*_\infty \approx 0.055`` |

Applying the **Yeh–Hummer (2004)** hydrodynamic shift at ``N = 2048`` with Meier et al. (2004, Part I) viscosities brings both ``D^*_\infty`` estimates into the Meier et al. (2004, Part II) thermodynamic-limit reference ranges (``[0.060, 0.068]`` and ``[0.051, 0.060]``). Because this tutorial evaluates only a single system size ``N = 2048`` using tabulated ``\eta^*``, it demonstrates the application of the correction rather than an independent verification of ``1/L`` hydrodynamic scaling (see Tutorial **T05** for the multi-box-size scaling validation).

---

## References

1. J. K. Johnson, J. A. Zollweg, and K. E. Gubbins, *"The Lennard-Jones equation of state revisited,"* *Molecular Physics* **78**(3), 591–618 (1993). DOI: [10.1080/00268979300100411](https://doi.org/10.1080/00268979300100411)
2. M. Thol, G. Rutkai, A. Köster, R. Lustig, R. Span, and J. Vrabec, *"Equation of state for the Lennard-Jones fluid,"* *J. Phys. Chem. Ref. Data* **45**(2), 023101 (2016). DOI: [10.1063/1.4945000](https://doi.org/10.1063/1.4945000)
3. M. Thol, G. Rutkai, R. Span, J. Vrabec, and R. Lustig, *"Equation of state for the Lennard-Jones truncated and shifted model fluid,"* *Int. J. Thermophys.* **36**, 25–43 (2015). DOI: [10.1007/s10765-014-1764-4](https://doi.org/10.1007/s10765-014-1764-4)
4. K. Meier, A. Laesecke, and S. Kabelac, *"Transport coefficients of the Lennard-Jones model fluid. I. Viscosity,"* *J. Chem. Phys.* **121**(8), 3671–3687 (2004). DOI: [10.1063/1.1770695](https://doi.org/10.1063/1.1770695)
5. K. Meier, A. Laesecke, and S. Kabelac, *"Transport coefficients of the Lennard-Jones model fluid. II. Self-diffusion,"* *J. Chem. Phys.* **121**(19), 9526–9535 (2004). DOI: [10.1063/1.1786579](https://doi.org/10.1063/1.1786579)
6. I.-C. Yeh and G. Hummer, *"System-size dependence of diffusion coefficients and viscosities from molecular dynamics simulations with periodic boundary conditions,"* *J. Phys. Chem. B* **108**(40), 15873–15879 (2004). DOI: [10.1021/jp0477147](https://doi.org/10.1021/jp0477147)
7. G. Bussi, D. Donadio, and M. Parrinello, *"Canonical sampling through velocity rescaling,"* *J. Chem. Phys.* **126**(1), 014101 (2007). DOI: [10.1063/1.2408420](https://doi.org/10.1063/1.2408420)
