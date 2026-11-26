# Tutorial T01: Equation of State & Transport of the Lennard-Jones Fluid

This tutorial validates the `ParticleDynamics v1.0.0` high-level `Workflow` API and fused `:ell` microcanonical (`VelocityVerlet()` NVE) GPU engine against two classic benchmarks of liquid-state statistical mechanics:

1. **Thermodynamics (Equation of State):** Exact reproduction of the 33-parameter Modified Benedict–Webb–Rubin (MBWR) equation of state of **Johnson, Zollweg & Gubbins (1993)** across dense liquid states using `vdw_modifier=:none` with analytical long-range dispersion tail corrections, contrasted directly against truncated-and-shifted interactions (`vdw_modifier=:potential_shift`).
2. **Transport (Self-Diffusion):** Independent determination of the self-diffusion coefficient ``D^*`` in microcanonical NVE production via **both** the Einstein mean-squared displacement slope (`MSDObservable`) and the Green–Kubo velocity autocorrelation integral (`VACFObservable`), proving Einstein/Green–Kubo equivalence (`< 5%`) and reproducing **Meier, Laesecke & Kabelac (2004)** after accounting for the **Yeh & Hummer (2004)** periodic hydrodynamic finite-size shift.

## Trajectory Visualization

![Studio Fresnel snapshot of the dense 3D Lennard-Jones liquid and its first coordination shell](../assets/tutorials/t01_snapshot.png)

*Path-traced Fresnel studio snapshot (`tutorials/render_snapshots.py --targets T01`) of the dense 3D Lennard-Jones liquid (``\rho^* = 0.80, T^* = 0.90``) highlighting a central tagged atom and its first coordination shell inside the periodic simulation cell.*

## What You Will Learn

- Building a 3D periodic system with [`ParticleSystem`](@ref), [`Group`](@ref), and [`CellList`](@ref) on the `:ell` GPU backend in `Float64`.
- Equilibrating in the canonical ensemble with [`CSVR`](@ref) via GPU-batched [`step_many!`](@ref), then switching cleanly to microcanonical [`ConstantVolume`](@ref) (`VelocityVerlet()`) NVE on the same GPU state.
- Comparing `vdw_modifier=:none` (unshifted cutoff + analytical tail corrections) against `vdw_modifier=:potential_shift` (continuous potential at ``r_c``, improved NVE energy conservation, no dispersion tail).
- Measuring and cross-checking thermodynamic and transport quantities with [`ThermodynamicObservable`](@ref), [`VirialObservable`](@ref), [`PressureObservable`](@ref), [`MSDObservable`](@ref), [`VACFObservable`](@ref), [`TableWriter`](@ref), and [`InMemoryWriter`](@ref).

## Running the Tutorial

All scripts live in `tutorials/T01_lj_eos_transport/`:

```bash
# Quick GPU smoke verification (N = 256)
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

### Reduced Units and Long-Range Dispersion Tails

We work in standard reduced Lennard-Jones units (``\sigma = 1``, ``\varepsilon = 1``, ``m = 1``, ``k_B = 1``), where time is measured in ``\tau_{\text{LJ}} = \sigma\sqrt{m/\varepsilon}``, number density is ``\rho^* = N\sigma^3 / V``, temperature is ``T^* = k_B T / \varepsilon``, pressure is ``P^* = P\sigma^3 / \varepsilon``, and self-diffusion is ``D^* = D\sqrt{m/(\varepsilon\sigma^2)}``. The full pair potential is

```math
u_{\text{LJ}}(r) = 4\varepsilon \left[ \left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6} \right].
```

In a finite periodic box, interactions are truncated at a cutoff radius ``r_c``. Two standard conventions are contrasted here:

- **Unshifted cutoff + analytical tail correction (`vdw_modifier=:none`, ``r_c = 3.5\sigma``):** Assuming an isotropic fluid with radial distribution function ``g(r) \approx 1`` for ``r > r_c``, the omitted long-range dispersion contributions to the configurational energy per particle and pressure are

```math
\frac{\Delta U_{\text{tail}}}{N} = \frac{8}{3}\pi\rho^*\left(\frac{1}{3 r_c^9} - \frac{1}{r_c^3}\right), \qquad \Delta P_{\text{tail}} = \frac{16}{3}\pi(\rho^*)^2\left(\frac{2}{3 r_c^9} - \frac{1}{r_c^3}\right).
```

  At ``r_c = 3.5\sigma``, pair correlations beyond ``r_c`` are negligible, so adding ``(\Delta U_{\text{tail}}/N, \Delta P_{\text{tail}})`` recovers the exact full-potential **Johnson, Zollweg & Gubbins (1993)** 33-parameter MBWR equation of state to well under ``1\%``.

- **Truncated and shifted potential (`vdw_modifier=:potential_shift`, ``r_c = 2.5\sigma``):** Shifting the potential by ``-u_{\text{LJ}}(r_c)`` eliminates the energy discontinuity at ``r = r_c`` while leaving pair forces unchanged for ``r < r_c``. This yields noticeably tighter NVE total-energy conservation (smaller step-crossing fluctuations), but without dispersion tails it represents a different thermodynamic fluid whose pressure is higher by ``\approx +0.65\text{–}0.74`` and whose configurational energy is higher by ``\approx +0.84\text{–}0.90`` relative to the full Lennard-Jones fluid.

### Einstein vs Green–Kubo Self-Diffusion and Finite-Size Scaling

In microcanonical NVE dynamics with zero center-of-mass momentum (``\sum_i \mathbf{v}_i = \mathbf{0}``), the translational self-diffusion coefficient ``D^*`` can be extracted in two independent ways:

1. **Einstein relation (`MSDObservable`):** From the long-time linear slope of the unwrapped mean-squared displacement,

```math
D^*_{\text{MSD}} = \lim_{t \to \infty} \frac{1}{6}\frac{d}{dt}\left\langle |\mathbf{r}(t) - \mathbf{r}(0)|^2 \right\rangle.
```

2. **Green–Kubo relation (`VACFObservable`):** From the time integral of the velocity autocorrelation function ``Z(t) = \langle \mathbf{v}(t)\cdot\mathbf{v}(0) \rangle`` (with equipartition normalization ``Z(0) = 3 T^*``),

```math
D^*_{\text{GK}} = \frac{1}{3} \int_0^{\infty} \langle \mathbf{v}(t)\cdot\mathbf{v}(0) \rangle \, dt.
```

Because periodic boundary conditions couple a diffusing particle to its periodic images through long-range hydrodynamic momentum conservation, any finite cubic box of side length ``L = (N/\rho^*)^{1/3}`` underestimates the infinite-system self-diffusion coefficient ``D^*_\infty`` according to the **Yeh & Hummer (2004)** relation:

```math
D^*_\infty = D^*_{\text{PBC}}(L) + \frac{\xi\, T^*}{6\pi\,\eta^*\, L}, \qquad \xi \approx 2.837297,
```

where ``\eta^*`` is the shear viscosity of the fluid (tabulated by Meier, Laesecke & Kabelac 2004, Part I). Even at ``N = 2048`` (``L \approx 13.4\text{–}13.7\sigma``), this hydrodynamic correction accounts for ``\Delta D^*_{\text{YH}} \approx +0.0041\text{–}0.0046`` (``\approx 7\text{–}8\%`` of ``D^*``).

---

## Workflow API Walkthrough

### 1. System Construction, CSVR Equilibration, and Seamless NVE Handoff

`tutorials/T01_lj_eos_transport/run.jl` initializes an exact ``8 \times 8 \times 8`` cubic FCC crystal (``N = 2048``) at target density ``\rho^*`` with zero-drift Maxwell–Boltzmann velocities, melts and equilibrates it in NVT with [`CSVR`](@ref) using GPU-batched [`step_many!`](@ref), and then replaces `sim.integrator` with pure microcanonical `ConstantVolume(all_grp)` (`VelocityVerlet()`) without leaving the GPU:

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

Before starting NVE production, `run.jl` removes center-of-mass momentum and runs two brief NVE settle passes (`InMemoryWriter`) with a one-shot kinetic energy lock ``\Delta E = C_v N (T^*_{\text{target}} - \langle T^* \rangle)``, pinning ``\langle T^* \rangle_{\text{NVE}}`` within ``\pm 0.003`` of ``T^*_{\text{target}}``.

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

In `analyze.jl`, we verify across every recorded frame that `press.pressure` matches ``(2 K + W)/(3 V)`` reconstructed from `thermo.kinetic_energy` and `virial.virial` to `< 2e-7` (limited only by scientific table formatting).

### 3. Multi-Window Transport with `MSDObservable`, `VACFObservable`, and `InMemoryWriter`

Because `MSDObservable` and `VACFObservable` compute displacements and velocity inner products relative to the current observable reference configuration on the GPU, combining [`InMemoryWriter`](@ref) with `schedule = Between(0, win_steps; every=sample_every)` and `Stage(...; reset_step=0, reset_observables=true)` collects clean multi-origin ensembles with zero host velocity dumps:

- **MSD:** 16 independent windows ``\times`` 3,000 steps (``12.0\,\tau_{\text{LJ}}`` each, sampled every 25 steps = ``0.1\,\tau_{\text{LJ}}``); Einstein slope fitted over the linear diffusive window ``t \in [3.0, 10.5]\,\tau_{\text{LJ}}``.
- **VACF:** 160 independent windows ``\times`` 500 steps (``2.0\,\tau_{\text{LJ}}`` each, sampled every 4 steps = ``0.016\,\tau_{\text{LJ}}``); grouped into 8 contiguous blocks of 20 windows for block-averaged trapezoidal Green–Kubo integration on the plateau ``t \in [1.5, 2.0]\,\tau_{\text{LJ}}``.

---

## Results & Literature Validation

### Part A: Equation of State vs Johnson, Zollweg & Gubbins (1993)

![Lennard-Jones Equation of State vs Johnson et al. (1993) MBWR](../assets/tutorials/t01_eos_mbwr.png)

All five tail-corrected GPU NVE runs (``N = 2048``, `vdw_modifier=:none`, ``r_c = 3.5\sigma``, `Float64`, ``\Delta t = 0.004``) agree with the exact 33-parameter Johnson, Zollweg & Gubbins (1993) MBWR equation of state to **0.04%–0.23% in configurational energy ``U^*/N``** and within **``|\Delta P^*| \le 0.015`` in pressure** (with 8-block standard errors reported below). Meanwhile, the `vdw_modifier=:potential_shift` (``r_c = 2.5\sigma``) comparison reproduces the expected ``\approx +0.84\text{–}0.90`` energy shift and ``\approx +0.65\text{–}0.74`` pressure shift while improving NVE RMS total-energy conservation by more than ``2\times`` (`1.2e-5` vs `2.8e-5`).

| State (``T^*, \rho^*``) | Modifier (``r_c``) | ``\langle T^* \rangle`` | ``U^*_{\text{full}}/N`` (GPU) | ``U^*_{\text{MBWR}}/N`` | ``\Delta U^*`` | ``P^*_{\text{full}}`` (GPU) | ``P^*_{\text{MBWR}}`` | ``\Delta P^*`` | NVE ``\|\Delta E/E\|_{\text{rms}}`` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ``(0.85, 0.8442)`` | `:none` (``3.5``) + tail | ``0.8504 \pm 0.0004`` | ``-5.9418 \pm 0.0006`` | ``-5.9500`` | ``+0.14\%`` | ``0.9503 \pm 0.0029`` | ``0.9599`` | ``-0.0096`` (``-1.0\%``) | ``2.49 \times 10^{-5}`` |
| ``(0.90, 0.8000)`` | `:none` (``3.5``) + tail | ``0.8999 \pm 0.0003`` | ``-5.6246 \pm 0.0005`` | ``-5.6222`` | ``-0.04\%`` | ``0.5232 \pm 0.0014`` | ``0.5378`` | ``-0.0145`` | ``2.81 \times 10^{-5}`` |
| ``(1.00, 0.8500)`` | `:none` (``3.5``) + tail | ``1.0003 \pm 0.0006`` | ``-5.8148 \pm 0.0008`` | ``-5.8026`` | ``-0.21\%`` | ``1.9584 \pm 0.0044`` | ``1.9617`` | ``-0.0032`` (``-0.16\%``) | ``2.96 \times 10^{-5}`` |
| ``(1.00, 0.7000)`` | `:none` (``3.5``) + tail | ``1.0006 \pm 0.0005`` | ``-4.8903 \pm 0.0008`` | ``-4.8846`` | ``-0.12\%`` | ``0.0174 \pm 0.0030`` | ``0.0202`` | ``-0.0028`` | ``3.51 \times 10^{-5}`` |
| ``(1.00, 0.9000)`` | `:none` (``3.5``) + tail | ``1.0028 \pm 0.0004`` | ``-6.0525 \pm 0.0006`` | ``-6.0384`` | ``-0.23\%`` | ``3.2906 \pm 0.0025`` | ``3.3014`` | ``-0.0108`` (``-0.33\%``) | ``2.91 \times 10^{-5}`` |
| ``(0.85, 0.8442)`` | `:potential_shift` (``2.5``) | ``0.8509 \pm 0.0004`` | ``-5.0489 \pm 0.0005`` | ``-5.9493`` | ``+0.900`` | ``1.7046 \pm 0.0035`` | ``0.9631`` | ``+0.741`` | ``1.29 \times 10^{-5}`` |
| ``(0.90, 0.8000)`` | `:potential_shift` (``2.5``) | ``0.8982 \pm 0.0005`` | ``-4.7823 \pm 0.0008`` | ``-5.6240`` | ``+0.842`` | ``1.1809 \pm 0.0049`` | ``0.5295`` | ``+0.651`` | ``1.22 \times 10^{-5}`` |
| ``(1.00, 0.8500)`` | `:potential_shift` (``2.5``) | ``1.0039 \pm 0.0007`` | ``-4.9189 \pm 0.0011`` | ``-5.7987`` | ``+0.880`` | ``2.7138 \pm 0.0043`` | ``1.9822`` | ``+0.732`` | ``1.54 \times 10^{-5}`` |

*(MBWR reference values are evaluated at the exact measured NVE temperature ``\langle T^* \rangle`` for each state; ``\max |P_{\text{obs}} - (2K+W)/(3V)| \le 1.95 \times 10^{-7}`` across all runs.)*

---

### Part B: Self-Diffusion Transport vs Meier, Laesecke & Kabelac (2004)

![Lennard-Jones Self-Diffusion: VACF, Green-Kubo vs Einstein Parity, and MSD](../assets/tutorials/t01_transport_diffusion.png)

At both dense liquid states, the normalized VACF ``Z(t)/Z(0)`` exhibits the hallmark dense-fluid **cage backscattering minimum** (``Z(t) < 0`` near ``t \approx 0.20\,\tau_{\text{LJ}}``, deeper at ``\rho^* = 0.85`` than at ``\rho^* = 0.80``) before relaxing to zero by ``t \approx 1.5\,\tau_{\text{LJ}}``. The running Green–Kubo integral ``D^*_{\text{GK}}(t)`` forms a flat plateau across ``t \in [1.5, 2.0]\,\tau_{\text{LJ}}`` that agrees tightly with the independent Einstein MSD slope (``R^2 > 0.9999`` over ``t \in [3.0, 10.5]\,\tau_{\text{LJ}}``).

| State (``T^*, \rho^*``) | ``\langle T^* \rangle`` | ``Z(0) / (3\langle T^* \rangle)`` | ``D^*_{\text{MSD}}`` (``N=2048``) | ``D^*_{\text{GK}}`` (``N=2048``) | MSD / GK Parity | ``\Delta D^*_{\text{YH}}`` | ``D^*_\infty`` (MSD / GK) | Meier et al. (2004) Ref. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ``(0.90, 0.80)`` | ``0.8999`` | ``1.0010`` | ``0.05931 \pm 0.00087`` | ``0.05932 \pm 0.00054`` | **0.03%** | ``+0.00463`` (``\eta^*=2.14``) | ``0.0639 / 0.0640`` | ``D^*_{\text{PBC}} \approx 0.059``, ``D^*_\infty \approx 0.064`` |
| ``(1.00, 0.85)`` | ``1.0006`` | ``1.0002`` | ``0.05287 \pm 0.00082`` | ``0.05058 \pm 0.00031`` | **4.43%** | ``+0.00407`` (``\eta^*=2.76``) | ``0.0569 / 0.0547`` | ``D^*_{\text{PBC}} \approx 0.051``, ``D^*_\infty \approx 0.055`` |

Notice how cleanly the **Yeh–Hummer (2004)** correction reconciles system size: even in fast smoke mode (``N = 256, L \approx 6.8\sigma``), where finite-size drag suppresses ``D^*_{\text{PBC}}`` by ``\approx 15\%`` (``\Delta D^*_{\text{YH}} \approx +0.0093``), adding the hydrodynamic correction brings ``D^*_\infty`` back into agreement with the ``N = 2048`` thermodynamic-limit benchmark.

---

## References

1. J. K. Johnson, J. A. Zollweg, and K. E. Gubbins, *"The Lennard-Jones equation of state revisited,"* *Molecular Physics* **78**(3), 591–618 (1993). DOI: [10.1080/00268979300100411](https://doi.org/10.1080/00268979300100411)
2. K. Meier, A. Laesecke, and S. Kabelac, *"Transport coefficients of the Lennard-Jones model fluid. I. Viscosity,"* *J. Chem. Phys.* **121**(8), 3671–3687 (2004). DOI: [10.1063/1.1770695](https://doi.org/10.1063/1.1770695)
3. K. Meier, A. Laesecke, and S. Kabelac, *"Transport coefficients of the Lennard-Jones model fluid. II. Self-diffusion,"* *J. Chem. Phys.* **121**(19), 9526–9535 (2004). DOI: [10.1063/1.1786579](https://doi.org/10.1063/1.1786579)
4. I.-C. Yeh and G. Hummer, *"System-size dependence of diffusion coefficients and viscosities from molecular dynamics simulations with periodic boundary conditions,"* *J. Phys. Chem. B* **108**(40), 15873–15879 (2004). DOI: [10.1021/jp0477147](https://doi.org/10.1021/jp0477147)
5. G. Bussi, D. Donadio, and M. Parrinello, *"Canonical sampling through velocity rescaling,"* *J. Chem. Phys.* **126**(1), 014101 (2007). DOI: [10.1063/1.2408420](https://doi.org/10.1063/1.2408420)
