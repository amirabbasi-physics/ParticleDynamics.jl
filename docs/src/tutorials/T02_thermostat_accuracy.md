# Tutorial T02: Canonical Thermostat Accuracy — `BAOAB` Superconvergence & `CSVR` Effective Energy

Canonical (``NVT``) thermostats are ubiquitous in molecular simulation, yet finite-timestep discretization errors can quietly corrupt configurational averages, virial pressures, and kinetic energy fluctuations long before an integrator becomes numerically unstable. In this tutorial we audit every canonical integrator and thermostat in `ParticleDynamics v1.0.0` at `Float64` precision on a dense 3D anharmonic Lennard-Jones liquid, quantitatively reproducing two landmark statistical-mechanics results:

1. **Leimkuhler & Matthews (2013)** (*Appl. Math. Res. Express* **2013**, 34–56; *J. Chem. Phys.* **138**, 174102) and **Grønbech-Jensen & Farago (2013)** (*Mol. Phys.* **111**, 983–991): separating **configurational sampling accuracy** from **kinetic-temperature discretization bias** across `BAOAB`, `BAOABFast`, `BAOA`, `VelocityVerlet` (GJF Langevin), half-step `CSVR`, and full-step `NoseHooverChain`, alongside exact `BAOAB` vs. `BAOABFast` trajectory parity, on-the-fly `dU`/`dq` first-law tracking, and high-friction velocity-damping fidelity.
2. **Bussi, Donadio & Parrinello (2007)** (*J. Chem. Phys.* **126**, 014101): verifying the exact canonical kinetic energy distribution (both mean ``\langle K \rangle = \frac{d}{2} k_B T`` and variance ``\sigma_K^2 = \frac{d}{2}(k_B T)^2`` with ``d = \texttt{kinetic\_dof} = 3N``) and long-time conservation of the **effective energy** ``\tilde{H}(t) = E_{\text{kin}}(t) + E_{\text{pot}}(t) + Q_{\text{sys}\to\text{bath}}(t)`` and Nosé–Hoover chain extended Hamiltonian ``H_{\text{NHC}}(t)`` (both `:gromacs` 4th-order SY5 and `:lammps` MTTK propagators) via `BathExchangeObservable`.

## Trajectory Visualization

![Studio Fresnel snapshot of the canonical Lennard-Jones liquid colored by atomic kinetic energy](../assets/tutorials/t02_snapshot.png)

*Path-traced Fresnel studio snapshot (`tutorials/render_snapshots.py --targets T02`) of the dense 3D anharmonic Lennard-Jones liquid (``N = 512, \rho^* = 0.80, T^* = 1.00``) colored by instantaneous per-particle kinetic energy ``\frac{1}{2} m v_i^2`` across the canonical Maxwell–Boltzmann distribution.*

---

## Physical Model & Benchmark Setup

All runs simulate a dense 3D liquid of ``N = 512`` particles in reduced Lennard-Jones units (``\sigma = 1``, ``\varepsilon = 1``, ``m = 1``, ``k_B = 1``) at `Float64` precision:

- **State point:** reduced number density ``\rho^* = 0.80`` (cubic periodic box ``L = (512 / 0.80)^{1/3} = 8.617739\,\sigma``), target temperature ``T^* = 1.00`` (``k_B T = 1.0``), kinetic degrees of freedom ``d = 3N = 1536``.
- **Smooth ``C^2`` pair potential:** `LennardJones` with `vdw_modifier = :force_switch`, `switch_distance = 2.0`, and `cutoff = 2.5`. Because both ``U(r)``, ``F(r)``, and ``F'(r)`` vanish continuously at ``r_c = 2.5\,\sigma``, cutoff-crossing impulses are eliminated, ensuring that timestep biases and effective-energy conservation reflect genuine integrator physics rather than truncation noise.
- **Coupling parameters:** Langevin friction ``\gamma = 1.0\,\tau_{\text{LJ}}^{-1}`` for the main timestep sweep (plus a high-friction audit at ``\gamma = 150.0``, ``\gamma \Delta t / m = 3.0``); global thermostat relaxation time ``\tau = 0.5\,\tau_{\text{LJ}}`` for `CSVR` (`interval = 1`) and `NoseHooverChain` (`chain_length = 5`, `substeps = 5`).

---

## `ParticleDynamics v1.0.0` API Walkthrough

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
int_csvr  = Integrator(dt=0.002, forces=[lj], methods=[ConstantVolume(allp; thermostat=CSVR(kT=1.0, tau=0.5, interval=1))])
int_nhc_g = Integrator(dt=0.002, forces=[lj], methods=[ConstantVolume(allp; thermostat=NoseHooverChain(kT=1.0, tau=0.5, chain_length=5, substeps=5, propagator=:gromacs))])
int_nhc_l = Integrator(dt=0.002, forces=[lj], methods=[ConstantVolume(allp; thermostat=NoseHooverChain(kT=1.0, tau=0.5, chain_length=5, substeps=5, propagator=:lammps))])
```

### 2. Zero-Disk Sampling with `InMemoryWriter` & `BathExchangeObservable`

Instead of writing gigabytes of intermediate text tables during multi-run sweeps, attach [`ThermodynamicObservable`](@ref), [`BathExchangeObservable`](@ref), and [`PressureObservable`](@ref) directly to an [`InMemoryWriter`](@ref) and read typed column vectors via [`recorded_data`](@ref):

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

Passing `reset_observables=true, reset_step=0` on the production [`Stage`](@ref) zeroes the GPU bath-exchange accumulators (`st.dq`, `st.dU`, and CSVR/NHC `cumulative_energy_exchange_per_bath`) together with the workflow interval ledger, so `data.bath.extended_hamiltonian` starts cleanly at ``E_{\text{tot}}(0)`` and tracks Bussi's conserved effective energy ``\tilde{H}(t) = E_{\text{tot}}(t) + Q_{\text{sys}\to\text{bath}}(t)`` continuously across every writer flush.

---

## Results & Quantitative Verification

### Part 1: Configurational Superconvergence vs. Kinetic Temperature Bias

![Timestep Accuracy Audit on the Dense 3D Lennard-Jones Liquid](../assets/tutorials/t02_timestep_bias.png)

In a dense anharmonic liquid, the Velocity Verlet discrete shadow Hamiltonian ties full-step kinetic energy ``K(t)`` and configurational potential energy ``U(r)`` through the effective harmonic frequency spectrum (``\omega_E \approx 16.8\,\tau_{\text{LJ}}^{-1}`` here):

```math
\langle T_{\text{kin}}^{\text{full}} \rangle = T^* \left(1 - \frac{\omega_E^2 \Delta t^2}{4}\right) \quad \Longleftrightarrow \quad \text{unbiased configurational } \rho(\mathbf{r}) \propto e^{-\beta U(\mathbf{r})}.
```

The three panels of Figure 1 expose how each integrator in `ParticleDynamics v1.0.0` handles this relation across a ``10\times`` timestep sweep (``\Delta t = 0.002 \to 0.020\,\tau_{\text{LJ}}``, 240 ``\tau_{\text{LJ}}`` production per run, 8-block SEMs):

- **`BAOAB` and `BAOABFast` (Leimkuhler–Matthews splitting ``B_{\Delta t/2} A_{\Delta t/2} O_{\Delta t} A_{\Delta t/2} B_{\Delta t/2}``):** Configurational potential energy ``\langle U/N \rangle`` and configurational virial ``\langle W/(3V) \rangle`` remain statistically unbiased all the way to ``\Delta t = 0.020`` (``|\Delta \langle U/N \rangle| = 0.0018 \pm 0.0037\,\varepsilon``, **``13.6\times`` smaller** than full-step NHC). Their full-step kinetic temperature tracks the exact shadow curve ``1 - \omega_E^2 \Delta t^2 / 4`` (`0.9720 ± 0.0033` vs. prediction `0.9717` at ``\Delta t = 0.020``).
- **`BAOA` (``B_{\Delta t} A_{\Delta t/2} O_{\Delta t} A_{\Delta t/2}``):** Because ``B_{\Delta t} = B_{\Delta t/2} B_{\Delta t/2}``, `BAOA` is the half-kick leapfrog conjugate of `BAOAB` (``B_{\Delta t/2} \circ \mathrm{BAOAB} \circ B_{\Delta t/2}^{-1}``). It therefore generates the **same unbiased configurational ensemble** (``\Delta \langle U/N \rangle = -0.0019 \pm 0.0030\,\varepsilon`` at ``\Delta t = 0.020``) while sampling velocities immediately after the exact Ornstein–Uhlenbeck `O` step, yielding **zero kinetic temperature bias** (``\langle T_{\text{kin}} \rangle = 1.0014 \pm 0.0017`` at ``\Delta t = 0.020``).
- **`VelocityVerlet` with `Langevin` (Grønbech-Jensen/Farago GJF):** Also belongs to the harmonic-exact configurational family at moderate friction (``\Delta \langle U/N \rangle = -0.0024 \pm 0.0040\,\varepsilon`` at ``\Delta t = 0.020``), with the same full-step ``T_{\text{kin}}`` shadow curve. However, as shown in the high-friction audit below, `BAOAB` retains exact exponential damping ``c = e^{-\gamma \Delta t / m} > 0`` for all ``\gamma \Delta t > 0``, whereas GJF's rational Padé factor ``a = (1 - \gamma\Delta t/2m)/(1 + \gamma\Delta t/2m)`` flips sign for ``\gamma \Delta t / m > 2``.
- **Half-step `CSVR` vs. full-step `NoseHooverChain`:** `ParticleDynamics v1.0.0` applies `CSVR` to the **half-step leapfrog velocity** ``v(t + \Delta t/2)`` (matching GROMACS v-rescale), eliminating harmonic configurational bias (``\Delta \langle U/N \rangle = -0.0022 \pm 0.0036\,\varepsilon`` at ``\Delta t = 0.020``). Conversely, `NoseHooverChain` thermostats the **full-step** kinetic energy to ``T_{\text{kin}} = 1.000``, forcing configurational overheating ``T_{\text{conf}} \approx T^* / (1 - \omega_E^2 \Delta t^2 / 4)`` that produces a clear ``\mathcal{O}(\Delta t^2)`` bias of ``+0.0247 \pm 0.0036\,\varepsilon`` in ``\langle U/N \rangle`` (``+6.8\sigma``) and ``+0.0925 \pm 0.0187`` (``+8.4\%``) in ``\langle W/(3V) \rangle`` at ``\Delta t = 0.020``.

#### Table 1 — Timestep Accuracy on the Dense 3D Force-Switched LJ Liquid (``N = 512``, ``\rho^* = 0.80``, ``T^* = 1.00``, `Float64`)

Reference canonical baseline (`BAOAB`, ``\Delta t = 0.001``, ``240\,\tau_{\text{LJ}}``):
``\langle U/N \rangle_{\text{ref}} = -4.4277 \pm 0.0026\,\varepsilon``,
``\langle W/(3V) \rangle_{\text{ref}} = 1.1066 \pm 0.0130\,\varepsilon/\sigma^3``,
``P^*_{\text{ref}} = 1.9060 \pm 0.0144``.

| Integrator / Thermostat | ``\Delta t = 0.002``: ``\Delta\langle U/N\rangle`` (``\varepsilon``) | ``\Delta t = 0.020``: ``\Delta\langle U/N\rangle`` (``\varepsilon``) | ``\Delta t = 0.020``: ``\Delta\langle W/3V\rangle`` (``\varepsilon/\sigma^3``) | ``\Delta t = 0.020``: ``\langle T_{\text{kin}} \rangle`` | ``\Delta t = 0.020``: ``P^*`` |
|---|---:|---:|---:|---:|---:|
| `BAOAB()` (``\gamma=1``) | ``-0.0009 \pm 0.0030`` | **``+0.0018 \pm 0.0037``** | ``-0.0092 \pm 0.0184`` | ``0.9720 \pm 0.0033`` | ``1.8750`` |
| `BAOABFast()` (``\gamma=1``) | ``-0.0012 \pm 0.0039`` | **``+0.0038 \pm 0.0034``** | ``-0.0016 \pm 0.0158`` | ``0.9741 \pm 0.0025`` | ``1.8843`` |
| `BAOA()` (``\gamma=1``, half-step ``v``) | ``-0.0044 \pm 0.0040`` | **``-0.0019 \pm 0.0030``** | ``-0.0266 \pm 0.0154`` | **``1.0014 \pm 0.0017``** | ``1.8810`` |
| `VelocityVerlet()` GJF (``\gamma=1``) | ``+0.0013 \pm 0.0048`` | **``-0.0024 \pm 0.0040``** | ``-0.0275 \pm 0.0184`` | ``0.9741 \pm 0.0031`` | ``1.8583`` |
| `CSVR(kT=1, tau=0.5)` (half-step) | ``+0.0027 \pm 0.0032`` | **``-0.0022 \pm 0.0036``** | ``-0.0240 \pm 0.0176`` | ``0.9681 \pm 0.0025`` | ``1.8570`` |
| `NoseHooverChain(:gromacs)` (full-step) | ``-0.0038 \pm 0.0034`` | **``+0.0247 \pm 0.0036``** | **``+0.0925 \pm 0.0187``** | ``0.9985 \pm 0.0021`` | **``1.9979``** |

---

### Part 2: `BAOAB` vs. `BAOABFast` Parity, Stochastic First Law & High-Friction Damping

![Canonical Distribution & Conserved Effective Energy Audit](../assets/tutorials/t02_canonical_audit.png)

Panel (d) of Figure 2 audits two key operational properties of `BAOAB` and `BAOABFast`:

- **Exact trajectory parity & zero-overhead fast path:** Starting from the identical equilibrated liquid configuration and RNG seed at ``\Delta t = 0.004``, `BAOAB()` (`track_thermo=true`) and `BAOABFast()` (`track_thermo=false`) agree to **``\max_i |\Delta r_i| = 1.51 \times 10^{-14}\,\sigma``** and **``\max_i |\Delta v_i| = 1.56 \times 10^{-13}``** after 200 chaotic steps. `BAOABFast()` leaves `st.dq`, `st.dU`, and `bath.heat` strictly `0.0` (avoiding per-atom global memory read-modify-writes), whereas `BAOAB()` tracks on-the-fly stochastic heat exchange ``Q_{\text{bath}}(t)`` satisfying the stochastic first law with **``553\times`` fluctuation suppression** (``\sigma(E_{\text{tot}}) = 29.36\,\varepsilon`` vs. ``\sigma(E_{\text{tot}} + Q_{\text{bath}}) = 0.053\,\varepsilon`` over 2,000 steps).
- **High-friction overdamped velocity damping (``\gamma = 150.0``, ``\Delta t = 0.020``, ``\gamma \Delta t / m = 3.0 > 2``):** In the inset of Panel (d), `BAOAB`'s exact exponential Ornstein–Uhlenbeck step (``c = e^{-3} = +0.0498``) maintains a physical positive 1-step velocity autocorrelation ``C_v(\Delta t)/C_v(0) = +0.0255``, whereas `VelocityVerlet()` (GJF) suffers a Padé sign reversal (``a = (1 - 1.5)/(1 + 1.5) = -0.2000``), producing an unphysical alternating-sign velocity autocorrelation ``C_v(\Delta t)/C_v(0) = -0.2185``.

#### Table 2 — `BAOAB` vs. `BAOABFast` Parity & High-Friction Audit

| Diagnostic | Measured Value | Target / Theory | Status |
|---|---:|---:|:---:|
| `BAOAB` vs. `BAOABFast` ``\max_i \vert \Delta r_i\vert `` (200 steps, ``\Delta t=0.004``) | ``1.51 \times 10^{-14}\,\sigma`` | ``< 10^{-11}\,\sigma`` | PASS |
| `BAOAB` vs. `BAOABFast` ``\max_i \vert \Delta v_i\vert `` (200 steps, ``\Delta t=0.004``) | ``1.56 \times 10^{-13}`` | ``< 10^{-10}`` | PASS |
| `BAOAB` raw ``\sum \vert \mathrm{d}q\vert ``, ``\sum \vert \mathrm{d}U\vert `` (50 steps) | ``1.02 \times 10^5``, ``3.35 \times 10^5`` | ``> 0`` (active tracking) | PASS |
| `BAOABFast` raw ``\sum \vert \mathrm{d}q\vert ``, ``\sum \vert \mathrm{d}U\vert ``, ``\sum \vert \text{heat}\vert `` | ``0.0``, ``0.0``, ``0.0`` | Exact ``0`` | PASS |
| `BAOAB` 1st-law suppression ``\sigma(E_{\text{tot}}) / \sigma(E_{\text{tot}} + Q_{\text{bath}})`` | **``553.3\times``** | ``> 50\times`` | PASS |
| High-friction (``\gamma \Delta t / m = 3.0``) `BAOAB` ``C_v(\Delta t)/C_v(0)`` | **``+0.0255``** | ``> 0`` (``e^{-3} = +0.0498``) | PASS |
| High-friction (``\gamma \Delta t / m = 3.0``) `VV (GJF)` ``C_v(\Delta t)/C_v(0)`` | **``-0.2185``** | ``< 0`` (Padé ``a = -0.200``) | PASS |

---

### Part 3: Canonical Kinetic Distribution & Conserved Effective Energy (`CSVR` & `NHC`)

Panels (a)–(c) of Figure 2 reproduce **Bussi, Donadio & Parrinello (2007)** on ``200,000``-step (``400\,\tau_{\text{LJ}} = 800\,\tau``) `Float64` trajectories at ``\Delta t = 0.002`` and ``\tau = 0.5``:

- **Exact canonical ``P(K)`` distribution:** In Panel (a), all three global thermostats (`CSVR`, `NoseHooverChain` `:gromacs` SY5, and `NoseHooverChain` `:lammps` MTTK) reproduce the exact analytical canonical ``\mathrm{Gamma}(d/2, k_B T)`` density with ``d = \texttt{kinetic\_dof} = 3N = 1536``, achieving mean ``\langle K \rangle / (\frac{d}{2} k_B T) = 1.000 \pm 0.002`` and variance ratio ``\sigma_K^2 / (\frac{d}{2}(k_B T)^2) \in [0.961, 1.031]`` (all within ``1.00 \pm 0.05``).
- **Conserved effective energy ``\tilde{H}(t)`` (`CSVR`):** Panel (b) demonstrates Bussi et al. (2007) Eq. (19): while the physical energy ``E_{\text{tot}}(t)`` fluctuates by ``\sigma(E_{\text{tot}}) = 33.64\,\varepsilon``, the conserved effective energy ``\tilde{H}(t) = E_{\text{tot}}(t) + Q_{\text{sys}\to\text{bath}}(t)`` reported directly by `BathExchangeObservable` fluctuates by only ``\sigma(\tilde{H}) = 0.097\,\varepsilon`` (**``345.6\times`` tighter**) with negligible drift ``|d\tilde{H}/dt|/N = 5.45 \times 10^{-7}\,\varepsilon/\tau_{\text{LJ}}``.
- **Extended Hamiltonian ``H_{\text{NHC}}(t)`` (`:gromacs` SY5 vs. `:lammps` MTTK):** Panel (c) confirms that both NHC chain propagators conserve ``H_{\text{NHC}} = E_{\text{kin}} + E_{\text{pot}} + K_{\text{chain}} + U_{\text{chain}}`` over **``3{,}000\times`` tighter** than ``E_{\text{tot}}`` fluctuations (``\sigma(H_{\text{NHC}}) = 0.011\,\varepsilon``, drift ``1.7\text{–}3.7 \times 10^{-8}\,\varepsilon/\tau_{\text{LJ}}/N``) while agreeing on bulk thermodynamics (``\langle U/N \rangle`` and ``P^*``) with `CSVR` to within statistical error.

#### Table 3 — Canonical Distribution & Conserved Energy Audit (``\Delta t = 0.002``, ``\tau = 0.5``, ``T_{\text{prod}} = 400\,\tau_{\text{LJ}}``, ``d = 1536``)

| Thermostat | ``\langle K \rangle / (\frac{d}{2} k_B T)`` | ``\sigma_K^2 / (\frac{d}{2}(k_B T)^2)`` | ``\langle U/N \rangle`` (``\varepsilon``) | ``P^*`` | ``\sigma(E_{\text{tot}}) / \sigma(\tilde{H})`` | ``\vert d\tilde{H}/dt\vert  / N`` (``\varepsilon/\tau_{\text{LJ}}``) |
|---|---:|---:|---:|---:|---:|---:|
| Exact Canonical / Bussi (2007) | ``1.0000`` | ``1.0000`` | ``-4.4277 \pm 0.0026`` | ``1.9060 \pm 0.0144`` | ``\gg 100\times`` | ``\approx 0`` |
| `CSVR(kT=1, tau=0.5)` | ``1.0002 \pm 0.0018`` | ``0.9745 \pm 0.0422`` | ``-4.4301 \pm 0.0018`` | ``1.8862 \pm 0.0094`` | **``345.6\times``** | ``5.45 \times 10^{-7}`` |
| `NoseHooverChain(:gromacs)` | ``0.9982 \pm 0.0011`` | ``0.9610 \pm 0.0150`` | ``-4.4304 \pm 0.0010`` | ``1.8871 \pm 0.0053`` | **``3{,}000.7\times``** | ``3.69 \times 10^{-8}`` |
| `NoseHooverChain(:lammps)` | ``1.0014 \pm 0.0017`` | ``1.0313 \pm 0.0555`` | ``-4.4285 \pm 0.0009`` | ``1.8959 \pm 0.0046`` | **``3{,}161.8\times``** | ``1.66 \times 10^{-8}`` |

---

## Choosing a Thermostat in Practice

| Use case | Recommended choice | Why |
|---|---|---|
| Large-timestep configurational sampling / biomolecular NVT & NPT | `BAOABFast()` or `CSVR()` | Zero harmonic configurational bias at large ``\Delta t``; `BAOABFast()` skips `dU`/`dq` overhead; half-step `CSVR` preserves dynamics (weak momentum perturbation) and provides ``\tilde{H}`` drift auditing |
| Stochastic thermodynamics, work/heat & entropy production | `BAOAB()` (`track_thermo=true`) | Exact on-the-fly `dU`/`dq` tracking in `BathExchangeObservable` satisfying the stochastic first law |
| High-friction / near-overdamped Langevin (``\gamma \Delta t / m \gtrsim 1``) | `BAOAB()` / `BAOABFast()` | Exact positive OU damping ``e^{-\gamma \Delta t / m}`` avoids the Padé sign flip of `VelocityVerlet()` (GJF) |
| Deterministic extended-system NVT with tightest Hamiltonian audit | `NoseHooverChain(; propagator=:gromacs)` | 4th-order SY5 chain propagation conserves ``H_{\text{NHC}}`` to ``\sim 3{,}000\times`` tighter than ``E_{\text{tot}}``; pair with standard conservative timesteps (``\omega_E \Delta t \lesssim 0.1``) to avoid full-step configurational bias |

---

## Running This Tutorial

```bash
# Quick GPU smoke verification (post-JIT compute ~30 s)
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
