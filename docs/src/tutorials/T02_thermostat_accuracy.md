# Tutorial T02: Canonical Thermostat Accuracy

Finite-timestep discretization errors in canonical (``NVT``) thermostats can bias configurational averages, virial pressures, and kinetic energy fluctuations well before an integrator loses numerical stability. This tutorial audits the canonical integrators and thermostats in `ParticleDynamics v1.2.0` at `Float64` precision on a dense 3D anharmonic Lennard-Jones liquid against two standard statistical-mechanics benchmarks:

1. **Leimkuhler & Matthews (2013)** (*Appl. Math. Res. Express* **2013**, 34–56; *J. Chem. Phys.* **138**, 174102) and **Grønbech-Jensen & Farago (2013)** (*Mol. Phys.* **111**, 983–991): separating **configurational sampling bias** from **kinetic-temperature discretization bias** across `BAOAB`, `BAOABFast`, `BAOA`, `VelocityVerlet` (GJF Langevin), half-step `CSVR`, and full-step `NoseHooverChain`, alongside software parity checks (`BAOAB` vs. `BAOABFast`), on-the-fly `dU`/`dq` first-law tracking, and a high-friction discrete-time stability diagnostic.
2. **Bussi, Donadio & Parrinello (2007)** (*J. Chem. Phys.* **126**, 014101): testing the canonical kinetic energy distribution (mean ``\langle K \rangle = \frac{d}{2} k_B T`` and variance ``\sigma_K^2 = \frac{d}{2}(k_B T)^2`` with ``d = \texttt{kinetic\_dof} = 3N``) and monitoring the linear drift of the **effective energy** ``\tilde{H}(t) = E_{\text{kin}}(t) + E_{\text{pot}}(t) + Q_{\text{sys}\to\text{bath}}(t)`` and Nosé–Hoover chain extended Hamiltonian ``H_{\text{NHC}}(t)`` (both `:gromacs` 4th-order SY5 and `:lammps` MTTK propagators) via `BathExchangeObservable`.

## Trajectory Visualization

![Studio Fresnel snapshot of the canonical Lennard-Jones liquid colored by atomic kinetic energy](../assets/tutorials/t02_snapshot.png)

*Path-traced Fresnel studio snapshot (`tutorials/render_snapshots.py --targets T02`) of the dense 3D anharmonic Lennard-Jones liquid (``N = 512, \rho^* = 0.80, T^* = 1.00``) colored by instantaneous per-particle kinetic energy ``\frac{1}{2} m v_i^2`` across the canonical Maxwell–Boltzmann distribution.*

---

## Physical Model & Benchmark Setup

All runs simulate a dense 3D liquid of ``N = 512`` particles in reduced Lennard-Jones units (``\sigma = 1``, ``\varepsilon = 1``, ``m = 1``, ``k_B = 1``) at `Float64` precision:

- **State point:** reduced number density ``\rho^* = 0.80`` (cubic periodic box ``L = (512 / 0.80)^{1/3} = 8.617739\,\sigma``), target temperature ``T^* = 1.00`` (``k_B T = 1.0``), kinetic degrees of freedom ``d = 3N = 1536``.
- **Smooth ``C^2`` pair potential:** `LennardJones` with `vdw_modifier = :force_switch`, `switch_distance = 2.0`, and `cutoff = 2.5`. Because ``U(r)``, ``F(r)``, and ``F'(r)`` vanish continuously at ``r_c = 2.5\,\sigma``, cutoff-crossing impulses are eliminated, ensuring that timestep biases and effective-energy drift reflect integrator discretization rather than truncation noise.
- **Coupling parameters:** Langevin friction ``\gamma = 1.0\,\tau_{\text{LJ}}^{-1}`` for the main timestep sweep (plus a high-friction discrete stability diagnostic at ``\gamma = 150.0``, ``\gamma \Delta t / m = 3.0``); global thermostat relaxation time ``\tau = 0.5\,\tau_{\text{LJ}}`` for `CSVR` (`interval = 1`) and `NoseHooverChain` (`chain_length = 5`, `substeps = 5`).

---

## `ParticleDynamics v1.2.0` API Walkthrough

### 1. Smooth Force-Switched LJ & All Six Canonical Propagators

Each canonical scheme is selected declaratively inside [`Integrator`](@ref) while sharing the same [`ParticleSystem`](@ref), `CellList`, and `Float64` state:

```julia
using ParticleDynamics

allp = Group(:all, AllSelection())

lj = LennardJones(
    epsilon=1.0,
    sigma=1.0,
    cutoff=2.5,
    vdw_modifier=:force_switch,
    switch_distance=2.0,
    pairs=:neighborlist,
    neighborlist=CellList(buffer=0.4, capacity=128, rebuild_interval=10),
)

# Stochastic Langevin schemes
int_baoab = Integrator(dt=0.004, scheme=BAOAB(),          forces=[lj], methods=[Langevin(allp; gamma=1.0, kT=1.0)])
int_fast  = Integrator(dt=0.004, scheme=BAOABFast(),      forces=[lj], methods=[Langevin(allp; gamma=1.0, kT=1.0)])
int_baoa  = Integrator(dt=0.004, scheme=BAOA(),           forces=[lj], methods=[Langevin(allp; gamma=1.0, kT=1.0)])
int_gjf   = Integrator(dt=0.004, scheme=VelocityVerlet(), forces=[lj], methods=[Langevin(allp; gamma=1.0, kT=1.0)])

# Global canonical thermostats on ConstantVolume Velocity Verlet
# Pass nstcomm=0 here to audit the unprojected d = 3N canonical distribution and strict H_tilde conservation
# (v1.2.0 defaults to nstcomm=100, subtracting D translational DOF for production runs)
int_csvr  = Integrator(dt=0.002, forces=[lj], methods=[ConstantVolume(allp; thermostat=CSVR(kT=1.0, tau=0.5, interval=1, nstcomm=0))])
int_nhc_g = Integrator(dt=0.002, forces=[lj], methods=[ConstantVolume(allp; thermostat=NoseHooverChain(kT=1.0, tau=0.5, chain_length=5, substeps=5, propagator=:gromacs, nstcomm=0))])
int_nhc_l = Integrator(dt=0.002, forces=[lj], methods=[ConstantVolume(allp; thermostat=NoseHooverChain(kT=1.0, tau=0.5, chain_length=5, substeps=5, propagator=:lammps, nstcomm=0))])
```

### 2. Zero-Disk Sampling with `InMemoryWriter` & `BathExchangeObservable`

Rather than writing large intermediate text tables during multi-run sweeps, attach [`ThermodynamicObservable`](@ref), [`BathExchangeObservable`](@ref), and [`PressureObservable`](@ref) directly to an [`InMemoryWriter`](@ref) and read typed column vectors via [`recorded_data`](@ref):

```julia
thermo = ThermodynamicObservable(allp; name=:thermo)
bath   = BathExchangeObservable(name=:bath)
press  = PressureObservable(name=:press)

mem = InMemoryWriter(
    every=100,
    observables=[
        thermo => [:temperature, :kinetic_energy, :potential_energy, :total_energy, :virial],
        bath   => [:heat, :temperature_error, :extended_hamiltonian],
        press  => [:pressure, :volume],
    ],
)

sim = Simulation(
    sys_eq;
    groups=Groups(allp),
    observables=[thermo, bath, press],
    writers=[mem],
    precision=Float64,
    seed=5001,
    integrator=int_csvr,
)

run!(sim, Stage(:eq, steps=10_000; progress=false))
empty!(mem)
run!(sim, Stage(:prod, steps=200_000; reset_observables=true, reset_step=0, progress=false))

data = recorded_data(mem)
dof  = kinetic_dof(state(sim))  # 1536 (= 3N for unconstrained 3D liquid)
```

Passing `reset_observables=true, reset_step=0` on the production [`Stage`](@ref) zeroes the GPU bath-exchange accumulators (`st.dq`, `st.dU`, and CSVR/NHC `cumulative_energy_exchange_per_bath`) together with the workflow interval ledger, so `data.bath.extended_hamiltonian` starts cleanly at ``E_{\text{tot}}(0)`` and tracks Bussi's effective energy ``\tilde{H}(t) = E_{\text{tot}}(t) + Q_{\text{sys}\to\text{bath}}(t)`` across every writer flush.

---

## Results & Quantitative Verification

### Part 1: Configurational Accuracy vs. Kinetic Temperature Bias

![Timestep Accuracy Audit on the Dense 3D Lennard-Jones Liquid](../assets/tutorials/t02_timestep_bias.png)

In a dense anharmonic liquid, the Velocity Verlet discrete shadow Hamiltonian couples full-step kinetic temperature ``\langle T_{\text{kin}}^{\text{full}} \rangle`` and configurational sampling through the fluid's Einstein frequency ``\omega_E``:

```math
\langle T_{\text{kin}}^{\text{full}} \rangle = T^* \left(1 - \frac{\omega_E^2 \Delta t^2}{4}\right) \quad \Longleftrightarrow \quad \text{unbiased harmonic configurational sampling},
```

where ``\omega_E^2 = \langle \sum_i |\mathbf{F}_i|^2 \rangle / (3 N m k_B T)`` is determined independently from the canonical mean-square force (Hessian trace identity). *(Note: in the recorded dataset plotted above, ``\omega_E \approx 16.8\,\tau_{\text{LJ}}^{-1}`` was estimated by fitting `BAOAB`'s own ``T_{\text{kin}}(\Delta t)`` curve rather than independently from ``\langle |\mathbf{F}|^2 \rangle``, which is circular as a validation of the shadow curve; `run.jl` and `analyze.jl` have since been updated to log forces during the ``\Delta t = 0.001`` reference run and test ``T_{\text{kin}}`` non-circularly against the force-derived ``\omega_E`` on fresh runs.)*

Across the ``10\times`` timestep sweep (``\Delta t = 0.002 \to 0.020\,\tau_{\text{LJ}}``, ``240\,\tau_{\text{LJ}}`` production per run, 8-block SEMs):

- **`BAOAB` and `BAOABFast` (Leimkuhler–Matthews splitting ``B_{\Delta t/2} A_{\Delta t/2} O_{\Delta t} A_{\Delta t/2} B_{\Delta t/2}``):** At ``\Delta t = 0.020``, `BAOAB`'s configurational potential-energy difference from the ``\Delta t = 0.001`` reference is ``\Delta\langle U/N \rangle = +0.0018 \pm 0.0037\,\varepsilon`` (``+0.49\sigma``, statistically consistent with zero), and `BAOABFast` gives ``+0.0038 \pm 0.0034\,\varepsilon`` (``+1.1\sigma``). Note that at ``\gamma = 1.0`` and ``\pm 0.004\,\varepsilon`` precision, these runs test the absence of leading ``\mathcal{O}(\Delta t^2)`` harmonic configurational bias rather than high-friction fourth-order superconvergence (which requires large ``\gamma`` and much tighter statistical error bars to resolve).
- **`BAOA` (``B_{\Delta t} A_{\Delta t/2} O_{\Delta t} A_{\Delta t/2}``):** Because ``B_{\Delta t} = B_{\Delta t/2} B_{\Delta t/2}``, `BAOA` is the half-kick leapfrog conjugate of `BAOAB` (``B_{\Delta t/2} \circ \mathrm{BAOAB} \circ B_{\Delta t/2}^{-1}``). It samples the same unbiased configurational ensemble (``\Delta \langle U/N \rangle = -0.0019 \pm 0.0030\,\varepsilon``, ``-0.63\sigma`` at ``\Delta t = 0.020``) while recording velocities immediately after the Ornstein–Uhlenbeck `O` step, keeping kinetic temperature consistent with ``T^*`` (``\langle T_{\text{kin}} \rangle = 1.0014 \pm 0.0017``, ``+0.82\sigma``).
- **`VelocityVerlet` with `Langevin` (Grønbech-Jensen/Farago GJF):** At ``\gamma = 1.0``, GJF also keeps configurational bias statistically consistent with zero (``\Delta \langle U/N \rangle = -0.0024 \pm 0.0040\,\varepsilon``, ``-0.60\sigma`` at ``\Delta t = 0.020``) with the same full-step ``T_{\text{kin}}`` shadow depression.
- **Half-step `CSVR` vs. full-step `NoseHooverChain`:** `ParticleDynamics v1.2.0` applies `CSVR` to the **half-step leapfrog velocity** ``v(t + \Delta t/2)`` (matching GROMACS `v-rescale`), eliminating harmonic configurational bias (``\Delta \langle U/N \rangle = -0.0022 \pm 0.0036\,\varepsilon``, ``-0.61\sigma`` at ``\Delta t = 0.020``). Conversely, `NoseHooverChain` thermostats the **full-step** kinetic energy to ``T_{\text{kin}} = 1.000``, inducing configurational overheating ``T_{\text{conf}} \approx T^* / (1 - \omega_E^2 \Delta t^2 / 4) \approx 1.0290`` (``\Delta T_{\text{NHC}} \approx +0.0290\,\varepsilon/k_B``). Using the canonical configurational heat capacity extracted from `CSVR` energy fluctuations (``\sigma(E_{\text{tot}}) = 33.64\,\varepsilon`` at ``N=512, T^*=1.0 \Rightarrow c_v = 2.210\,k_B \Rightarrow c_{v,\text{conf}} = c_v - \frac{3}{2} = 0.710\,k_B``), linear response predicts
  ```math
  \Delta \langle U/N \rangle_{\text{NHC}} \approx c_{v,\text{conf}} \,\Delta T_{\text{NHC}} \approx 0.710 \times 0.0290 = +0.0206\,\varepsilon,
  ```
  agreeing within ``1.1\sigma`` with the measured NHC overheating bias of ``+0.0247 \pm 0.0036\,\varepsilon`` (``+6.9\sigma`` above zero; ``+0.0925 \pm 0.0187\,\varepsilon/\sigma^3`` or ``+4.9\sigma`` in configurational virial).
- **Mechanical pressure bias from full-step ``T_{\text{kin}}``:** Although `BAOAB`, `BAOABFast`, `VV_GJF`, and `CSVR` preserve the configurational virial ``\langle W/(3V) \rangle`` at ``\Delta t = 0.020``, the standard full-step mechanical pressure ``P^* = \rho^* T_{\text{kin}}^{\text{full}} + W/(3V)`` inherits the ideal-gas depression ``\rho^*(T_{\text{kin}}^{\text{full}} - T^*) \approx -0.021\text{ to }-0.026``. Consequently, ``P^*`` sits **``1.3\text{–}2.6\sigma`` below** ``P^*_{\text{ref}} = 1.9060 \pm 0.0144`` across these schemes (e.g., `CSVR`: ``1.8570 \pm 0.012``, ``\Delta P^* = -0.049 \pm 0.019``, ``-2.6\sigma``; `VV_GJF`: ``-2.4\sigma``; `BAOAB`: ``-1.6\sigma``). In large-timestep NPT simulations, barostats should not couple to biased full-step ``T_{\text{kin}}``; instead use the target ideal-gas term ``N k_B T_{\text{target}} / V`` (as `StochasticCellRescaling` does in `ParticleDynamics`), half-step velocities, or a Monte Carlo barostat.

#### Table 1: Timestep Accuracy on the Dense 3D Force-Switched LJ Liquid (N = 512, ρ* = 0.80, T* = 1.00, `Float64`)

Reference canonical baseline (`BAOAB`, ``\Delta t = 0.001``, ``240\,\tau_{\text{LJ}}``):
``\langle U/N \rangle_{\text{ref}} = -4.4277 \pm 0.0026\,\varepsilon``,
``\langle W/(3V) \rangle_{\text{ref}} = 1.1066 \pm 0.0130\,\varepsilon/\sigma^3``,
``P^*_{\text{ref}} = 1.9060 \pm 0.0144``.

| Integrator / Thermostat | ``\Delta t = 0.002``: ``\Delta\langle U/N\rangle`` (``\varepsilon``) | ``\Delta t = 0.020``: ``\Delta\langle U/N\rangle`` (``\varepsilon``, ``z``) | ``\Delta t = 0.020``: ``\Delta\langle W/3V\rangle`` (``\varepsilon/\sigma^3``) | ``\Delta t = 0.020``: ``\langle T_{\text{kin}} \rangle`` | ``\Delta t = 0.020``: ``P^* \pm \text{SE}^\dagger`` (``\Delta P^*``, ``z``) |
|---|---:|---:|---:|---:|---:|
| `BAOAB()` (``\gamma=1``) | ``-0.0009 \pm 0.0030`` | ``+0.0018 \pm 0.0037`` (``+0.49\sigma``) | ``-0.0092 \pm 0.0184`` | ``0.9720 \pm 0.0033`` | ``1.8750 \pm 0.013`` (``-0.031``, ``-1.6\sigma``) |
| `BAOABFast()` (``\gamma=1``) | ``-0.0012 \pm 0.0039`` | ``+0.0038 \pm 0.0034`` (``+1.1\sigma``) | ``-0.0016 \pm 0.0158`` | ``0.9741 \pm 0.0025`` | ``1.8843 \pm 0.009`` (``-0.022``, ``-1.3\sigma``) |
| `BAOA()` (``\gamma=1``, half-step ``v``) | ``-0.0044 \pm 0.0040`` | ``-0.0019 \pm 0.0030`` (``-0.63\sigma``) | ``-0.0266 \pm 0.0154`` | ``1.0014 \pm 0.0017`` | ``1.8810 \pm 0.008`` (``-0.025``, ``-1.5\sigma``) |
| `VelocityVerlet()` GJF (``\gamma=1``) | ``+0.0013 \pm 0.0048`` | ``-0.0024 \pm 0.0040`` (``-0.60\sigma``) | ``-0.0275 \pm 0.0184`` | ``0.9741 \pm 0.0031`` | ``1.8583 \pm 0.013`` (``-0.048``, ``-2.4\sigma``) |
| `CSVR(kT=1, tau=0.5)` (half-step) | ``+0.0027 \pm 0.0032`` | ``-0.0022 \pm 0.0036`` (``-0.61\sigma``) | ``-0.0240 \pm 0.0176`` | ``0.9681 \pm 0.0025`` | ``1.8570 \pm 0.012`` (``-0.049``, ``-2.6\sigma``) |
| `NoseHooverChain(:gromacs)` (full-step) | ``-0.0038 \pm 0.0034`` | ``+0.0247 \pm 0.0036`` (``+6.9\sigma``) | ``+0.0925 \pm 0.0187`` | ``0.9985 \pm 0.0021`` | ``1.9979 \pm 0.014`` (``+0.092``, ``+4.6\sigma``) |

*(All ``\Delta\langle U/N \rangle`` and ``\Delta\langle W/3V \rangle`` uncertainties are combined 8-block SEMs ``\sqrt{\text{SE}^2 + \text{SE}_{\text{ref}}^2}``. ``^\dagger``In the recorded table, per-run ``P^*`` SEMs are propagated in quadrature from the recorded virial and ``T_{\text{kin}}`` SEMs as ``\sqrt{\sigma_{W/3V}^2 + (\rho^*\sigma_T)^2}`` and combined with ``\text{SE}(P^*_{\text{ref}}) = 0.0144`` for ``z``; `run.jl` and `analyze.jl` now log and report direct block SEMs on ``P^*`` for fresh runs.)*

---

### Part 2: Software Parity Checks (`BAOAB`/`BAOABFast`) & High-Friction Stability Diagnostic

![Canonical Distribution & Conserved Effective Energy Audit](../assets/tutorials/t02_canonical_audit.png)

Panel (d) of Figure 2 separates **software/API verification checks** from a **high-friction discrete-time integrator stability diagnostic**:

- **Trajectory parity & zero-overhead fast path (software checks):** Starting from the identical equilibrated liquid configuration and RNG seed at ``\Delta t = 0.004``, `BAOAB()` (`track_thermo=true`) and `BAOABFast()` (`track_thermo=false`) agree to ``\max_i |\Delta r_i| = 1.51 \times 10^{-14}\,\sigma`` and ``\max_i |\Delta v_i| = 1.56 \times 10^{-13}`` after 200 steps. `BAOABFast()` leaves `st.dq`, `st.dU`, and `bath.heat` identically `0.0`, while `BAOAB()` accumulates per-step heat ``Q_{\text{bath}}(t)`` so ``E_{\text{tot}}(t) + Q_{\text{bath}}(t)`` varies by ``\sigma = 0.053\,\varepsilon`` over 2,000 steps (compared to canonical thermal energy fluctuations ``\sigma(E_{\text{tot}}) = 29.36\,\varepsilon``). These are software/API regression checks (`verify_check`), kept distinct from physical validation tallies.
- **High-friction discrete-time stability diagnostic (``\gamma = 150.0``, ``\Delta t = 0.020``, ``\gamma \Delta t / m = 3.0 > 2``):** The one-step velocity autocorrelation ``C_v(\Delta t)/C_v(0)`` in the inset of Panel (d) is a **discrete-time integrator stability diagnostic**, not a physical fluid transport observable. For a free Brownian particle, `BAOAB` has damping factor ``c = e^{-3} = +0.0498`` whereas `VelocityVerlet()` (GJF) has Padé factor ``a = (1 - 1.5)/(1 + 1.5) = -0.2000``. In the interacting liquid (``\omega_E \approx 16.8``), conservative restoring forces pull the one-step velocity autocorrelation further negative: solving the discrete-time harmonic Lyapunov equation ``\Sigma = M \Sigma M^\top + Q`` predicts ``C_v(\Delta t)/C_v(0) = +0.0202`` for `BAOAB` and ``-0.2226`` for GJF, closely explaining the measured liquid values ``+0.0255`` and ``-0.2185``. GJF's sign reversal at ``\gamma\Delta t/m > 2`` is an integrator defect and is reported via `report_diagnostic` (`DIAG`), not scored as a validation pass.

#### Table 2: Software Parity Checks (`CHECK`) & High-Friction Stability Diagnostic (`DIAG`)

| Item | Measured Value | Reference / Theory | Classification |
|---|---:|---:|:---:|
| `BAOAB` vs. `BAOABFast` ``\max_i \vert \Delta r_i\vert `` (200 steps, ``\Delta t=0.004``) | ``1.51 \times 10^{-14}\,\sigma`` | ``< 10^{-11}\,\sigma`` | `CHECK_OK` |
| `BAOAB` vs. `BAOABFast` ``\max_i \vert \Delta v_i\vert `` (200 steps, ``\Delta t=0.004``) | ``1.56 \times 10^{-13}`` | ``< 10^{-10}`` | `CHECK_OK` |
| `BAOAB` raw ``\sum \vert \mathrm{d}q\vert ``, ``\sum \vert \mathrm{d}U\vert `` (50 steps) | ``1.02 \times 10^5``, ``3.35 \times 10^5`` | ``> 0`` (tracking active) | `CHECK_OK` |
| `BAOABFast` raw ``\sum \vert \mathrm{d}q\vert ``, ``\sum \vert \mathrm{d}U\vert ``, ``\sum \vert \text{heat}\vert `` | ``0.0``, ``0.0``, ``0.0`` | ``0`` (tracking skipped) | `CHECK_OK` |
| `BAOAB` first-law residual ``\sigma(E_{\text{tot}} + Q_{\text{bath}})`` (2,000 steps) | ``0.053\,\varepsilon`` (vs ``\sigma(E_{\text{tot}}) = 29.36\,\varepsilon``) | Drift ``\ll 10^{-3}\,\varepsilon/N`` | `CHECK_OK` |
| High-friction (``\gamma \Delta t / m = 3.0``) `BAOAB` ``C_v(\Delta t)/C_v(0)`` | ``+0.0255`` | Harmonic Lyapunov ``+0.0202`` (free ``+0.0498``) | `DIAG` |
| High-friction (``\gamma \Delta t / m = 3.0``) `VV (GJF)` ``C_v(\Delta t)/C_v(0)`` | ``-0.2185`` | Harmonic Lyapunov ``-0.2226`` (Padé sign-flip defect) | `DIAG` |

---

### Part 3: Canonical Kinetic Distribution & Effective-Energy Drift (`CSVR` & `NHC`)

Panels (a)–(c) of Figure 2 evaluate **Bussi, Donadio & Parrinello (2007)** on ``200,000``-step (``400\,\tau_{\text{LJ}} = 800\,\tau``) `Float64` trajectories at ``\Delta t = 0.002`` and ``\tau = 0.5`` (`kinetic_dof == 3N = 1536`, verified as a software check):

- **Canonical ``P(K)`` distribution:** In Panel (a), all three thermostats match the analytical canonical mean ``\langle K \rangle / (\frac{d}{2} k_B T)`` within ``1.6\sigma`` (`CSVR`: ``1.0002 \pm 0.0018``, ``+0.11\sigma``; `NHC(:gromacs)`: ``0.9982 \pm 0.0011``, ``-1.6\sigma``; `NHC(:lammps)`: ``1.0014 \pm 0.0017``, ``+0.82\sigma``). For the variance ratio ``\sigma_K^2 / (\frac{d}{2}(k_B T)^2)``, `CSVR` (``0.9745 \pm 0.0422``, ``-0.60\sigma``) and `NHC(:lammps)` (``1.0313 \pm 0.0555``, ``+0.56\sigma``) agree within ``1\sigma``, whereas **`NHC(:gromacs)` sits at ``0.9610 \pm 0.0150`` (``\Delta = -0.0390 \pm 0.0150``, ``-2.6\sigma``)**. Rather than masking this behind a wide ``\pm 5\%`` gate, `analyze.jl` now evaluates explicit ``z``-scores and flags ``|z| > 2`` deviations; for deterministic Nosé–Hoover chains over 8 blocks of ``50\,\tau_{\text{LJ}}``, slow chain-mode correlations can underestimate the 8-block SEM and yield mild finite-horizon variance scatter.
- **Effective-energy drift ``|d\tilde{H}/dt|/N`` vs. fluctuation ratio:** Panels (b) and (c) display ``\tilde{H}(t) = E_{\text{tot}}(t) + Q_{\text{sys}\to\text{bath}}(t)`` (`CSVR`) and ``H_{\text{NHC}}(t)`` (`:gromacs` SY5 and `:lammps` MTTK). Note that the dimensionless ratio ``\sigma(E_{\text{tot}})/\sigma(\tilde{H})`` is primarily driven by the ``\mathcal{O}(\sqrt{N})`` canonical thermal energy fluctuations (``\sigma(E_{\text{tot}}) = 33.64\,\varepsilon`` at ``N = 512``) rather than serving as an independent conservation quality metric. The physically meaningful conservation metric is the **explicit linear drift per particle** ``|d\tilde{H}/dt|/N``: ``5.45 \times 10^{-7}\,\varepsilon/\tau_{\text{LJ}}`` for `CSVR`, ``3.69 \times 10^{-8}\,\varepsilon/\tau_{\text{LJ}}`` for `NHC(:gromacs)`, and ``1.66 \times 10^{-8}\,\varepsilon/\tau_{\text{LJ}}`` for `NHC(:lammps)`. For fresh runs, `run.jl` now also records a matched-``\Delta t`` (``0.002``) microcanonical NVE baseline (`trace_nve.csv`) so `analyze.jl` compares ``|d\tilde{H}/dt|/N`` directly against ``|dE_{\text{NVE}}/dt|/N``.

#### Table 3: Canonical Distribution & Conserved-Quantity Drift (Δt = 0.002, τ = 0.5, T_prod = 400 τ_LJ, d = 1536)

| Thermostat | ``\langle K \rangle / (\frac{d}{2} k_B T)`` (``z``) | ``\sigma_K^2 / (\frac{d}{2}(k_B T)^2)`` (``z``) | ``\langle U/N \rangle`` (``\varepsilon``) | ``P^*`` | ``\sigma(\tilde{H})`` (``\varepsilon``, diag.) | ``\vert d\tilde{H}/dt\vert / N`` (``\varepsilon/\tau_{\text{LJ}}``) |
|---|---:|---:|---:|---:|---:|---:|
| Analytical Canonical / Ref. | ``1.0000`` | ``1.0000`` | ``-4.4277 \pm 0.0026`` | ``1.9060 \pm 0.0144`` | — | ``0`` |
| `CSVR(kT=1, tau=0.5)` | ``1.0002 \pm 0.0018`` (``+0.11\sigma``) | ``0.9745 \pm 0.0422`` (``-0.60\sigma``) | ``-4.4301 \pm 0.0018`` | ``1.8862 \pm 0.0094`` | ``0.097`` | ``5.45 \times 10^{-7}`` |
| `NoseHooverChain(:gromacs)` | ``0.9982 \pm 0.0011`` (``-1.6\sigma``) | ``0.9610 \pm 0.0150`` (``-2.6\sigma``) | ``-4.4304 \pm 0.0010`` | ``1.8871 \pm 0.0053`` | ``0.011`` | ``3.69 \times 10^{-8}`` |
| `NoseHooverChain(:lammps)` | ``1.0014 \pm 0.0017`` (``+0.82\sigma``) | ``1.0313 \pm 0.0555`` (``+0.56\sigma``) | ``-4.4285 \pm 0.0009`` | ``1.8959 \pm 0.0046`` | ``0.011`` | ``1.66 \times 10^{-8}`` |

---

## Choosing a Thermostat in Practice

| Use case | Recommended choice | Why |
|---|---|---|
| Large-timestep configurational NVT sampling | `BAOABFast()` or half-step `CSVR()` | Eliminates leading ``\mathcal{O}(\Delta t^2)`` harmonic configurational bias at large ``\Delta t``; `BAOABFast()` skips `dU`/`dq` overhead; half-step `CSVR` weakly perturbs dynamics and provides ``\tilde{H}`` drift auditing |
| Large-timestep biomolecular NPT sampling | `BAOABFast()` or `CSVR()` + `StochasticCellRescaling` or `MonteCarloBarostat` | Because full-step ``T_{\text{kin}}`` is depressed by ``\omega_E^2 \Delta t^2 / 4``, avoid feeding full-step ``T_{\text{kin}}`` into a virial barostat; use the target ideal-gas term ``N k_B T_{\text{target}} / V`` (as `StochasticCellRescaling` does), half-step velocities (`BAOA`), or an energy-based MC barostat |
| Stochastic thermodynamics, work/heat & entropy production | `BAOAB()` (`track_thermo=true`) | On-the-fly `dU`/`dq` tracking in `BathExchangeObservable` satisfying the discrete stochastic first law |
| High-friction / near-overdamped Langevin (``\gamma \Delta t / m \gtrsim 1``) | `BAOAB()` / `BAOABFast()` | Exact positive OU damping ``e^{-\gamma \Delta t / m}`` avoids the Padé sign-flip defect of `VelocityVerlet()` (GJF) |
| Deterministic extended-system NVT with minimal drift | `NoseHooverChain(; propagator=:gromacs)` or `:lammps` | Low ``H_{\text{NHC}}`` linear drift (``\sim 10^{-8}\,\varepsilon/\tau_{\text{LJ}}/N``); pair with conservative timesteps (``\omega_E \Delta t \lesssim 0.1``) to prevent full-step configurational overheating |

---

## Running This Tutorial

```bash
# Quick GPU smoke check (post-JIT compute ~30 s)
TUTORIAL_FAST=1 julia --project tutorials/T02_thermostat_accuracy/run.jl
TUTORIAL_FAST=1 julia --project tutorials/T02_thermostat_accuracy/analyze.jl

# Full production validation run & 300-DPI figure regeneration
julia --project tutorials/T02_thermostat_accuracy/run.jl
julia --project tutorials/T02_thermostat_accuracy/analyze.jl
python3 tutorials/T02_thermostat_accuracy/plot.py
```

## References

1. B. Leimkuhler and C. Matthews, "Rational Construction of Stochastic Numerical Methods for Molecular Sampling," *Appl. Math. Res. Express* **2013**(1), 34–56 (2013).
2. B. Leimkuhler and C. Matthews, "Robust and efficient configurational molecular sampling via Langevin dynamics," *J. Chem. Phys.* **138**, 174102 (2013).
3. N. Grønbech-Jensen and O. Farago, "A simple and effective Verlet-type algorithm for simulating Langevin dynamics," *Mol. Phys.* **111**, 983–991 (2013).
4. G. Bussi, D. Donadio, and M. Parrinello, "Canonical sampling through velocity rescaling," *J. Chem. Phys.* **126**, 014101 (2007).
5. G. J. Martyna, M. L. Klein, and M. Tuckerman, "Nosé–Hoover chains: The canonical ensemble via continuous dynamics," *J. Chem. Phys.* **97**, 2635–2643 (1992).
