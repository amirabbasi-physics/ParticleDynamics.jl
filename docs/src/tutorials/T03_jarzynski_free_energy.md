# Tutorial T03: Nonequilibrium Work & Free Energy Reconstruction via the Jarzynski Equality

This tutorial demonstrates how to implement a **custom, native-Julia, CUDA-graph-capturable** `AbstractExternalPotential` in `ParticleDynamics v1.0.0`, combine it with `BAOAB` Langevin dynamics and on-the-fly work/heat tracking (`ExternalPotentialForce`, `BathExchangeObservable`), and use GPU ensemble parallelization to evaluate two central results of nonequilibrium statistical mechanics:

1. **Jarzynski (1997)** — *Nonequilibrium Equality for Free Energy Differences*, *Phys. Rev. Lett.* **78**, 2690–2693: estimating an equilibrium Helmholtz free energy difference ``\Delta F`` to within ``< 0.05\,k_B T`` from irreversible finite-time pulling across an asymmetric double-well barrier, even when the mean work ``\langle W \rangle`` reverses sign and the 2nd-order cumulant approximation fails due to non-Gaussian barrier-crossing tails.
2. **Hummer & Szabo (2001)** — *Free Energy Reconstruction from Nonequilibrium Single-Molecule Pulling Experiments*, *Proc. Natl. Acad. Sci. USA* **98**, 3658–3661: reconstructing the underlying equilibrium potential of mean force ``G_0(x)`` across both wells and the barrier peak to within ``< 0.15\,k_B T`` from irreversible pulling trajectories.

## Trajectory Visualization

![Studio Fresnel snapshot of GPU-parallel optical-trap pulling across the asymmetric double-well landscape](../assets/tutorials/t03_snapshot.png)

*Path-traced Fresnel studio snapshot (`tutorials/render_snapshots.py --targets T03`) illustrating the asymmetric double-well potential ``U_0(x)`` and parallel ensembles of particles pulled across the ``2.87\,k_B T`` forward barrier by the translating harmonic optical trap ``u_{\text{trap}}(x, \lambda(t))``.*

---

## 1. Physical Model & Theoretical Background

We consider a **strongly underdamped** inertial Langevin particle of mass ``m = 1`` moving in reduced units (``k_B T = 1``, ``\beta = 1 / (k_B T) = 1``, length scale ``a = 1``) under an asymmetric quartic double-well background potential coupled to a linearly translating harmonic optical trap:

```math
V(x, \lambda(t)) = U_0(x) + u_{\text{trap}}(x, \lambda(t)),
```

```math
U_0(x) = E_b \left[\left(\frac{x}{a}\right)^2 - 1\right]^2 - c\left(\frac{x}{a}\right), \qquad u_{\text{trap}}(x, \lambda) = \frac{1}{2} k_{\text{trap}} (x - \lambda)^2.
```

With ``E_b = 4.0``, ``a = 1.0``, ``c = 1.2``, ``k_{\text{trap}} = 8.0``, and Langevin friction ``\gamma = 0.8\,\tau^{-1}``:

- **Asymmetric double well ``U_0(x)``:** Solving ``U_0'(x) = 16 x^3 - 16 x - 1.2 = 0`` yields:
  - shallow left well at ``x_L = -0.9602`` (``U_0(x_L) = +1.1766\,k_B T``, curvature ``U_0''(x_L) = 28.25``, angular frequency ``\omega_L = \sqrt{U_0''(x_L)/m} = 5.32\,\tau^{-1}``),
  - barrier peak at ``x_B = -0.0754`` (``U_0(x_B) = +4.0451\,k_B T``), giving a **forward barrier** ``\Delta U_f = U_0(x_B) - U_0(x_L) = 2.869\,k_B T`` and a **reverse barrier** ``\Delta U_r = U_0(x_B) - U_0(x_R) = 5.267\,k_B T``,
  - deeper right well at ``x_R = +1.0356`` (``U_0(x_R) = -1.2217\,k_B T``, curvature ``U_0''(x_R) = 35.48``, angular frequency ``\omega_R = \sqrt{U_0''(x_R)/m} = 5.96\,\tau^{-1}``).
- **Strongly underdamped regime:** Because ``\omega_L = 5.32\,\tau^{-1}`` and ``\omega_R = 5.96\,\tau^{-1}`` while ``\gamma = 0.8\,\tau^{-1}``, the oscillator quality factors are ``Q_L = \omega_L/\gamma = 6.64`` and ``Q_R = \omega_R/\gamma = 7.45`` (``Q \gg 1/2``). Inertia is significant in both wells (and even larger with the harmonic trap added).
- **Soft-to-moderate optical trap (``k_{\text{trap}} = 8.0 < 4 E_b = 16.0``):** Near ``\lambda \approx -0.15``, the combined potential ``V(x, \lambda)`` retains a ``\sim 1.0\,k_B T`` residual barrier. As the trap translates linearly from ``\lambda_0 = -1.5`` to ``\lambda_1 = +1.5`` over duration ``\tau`` at constant velocity ``v = (\lambda_1 - \lambda_0)/\tau``, barrier crossing produces **mildly negatively skewed, non-Gaussian work distributions** ``P(W)``.
- **Reference free energy:** The equilibrium free energy difference between trap endpoints is computed to 15-digit numerical precision via 128-point Golub–Welsch Gauss–Legendre quadrature (cross-checked against 256 points to ``7.99 \times 10^{-15}\,k_B T``):

```math
\Delta F_{\text{exact}}(\lambda) = -\beta^{-1} \ln \frac{\int_{-\infty}^{\infty} e^{-\beta V(x, \lambda)}\,dx}{\int_{-\infty}^{\infty} e^{-\beta V(x, \lambda_0)}\,dx}, \qquad \Delta F_{\text{exact}}(\lambda_1) = -2.559247672268\,k_B T.
```

### Stochastic Thermodynamics, Discrete-Time Shadow Work & Finite-Sample Bias

Each trajectory starts in canonical equilibrium at ``\lambda = \lambda_0`` and evolves under `BAOAB` Langevin dynamics (``\gamma = 0.8``, ``k_B T = 1.0``, ``\Delta t = 0.005``). Across discrete protocol step ``\lambda_{n-1} \to \lambda_n``, the time-centered trapezoidal work increment matching BAOAB's symmetric `B1–A1–O–A2–B2` splitting is:

```math
\delta W_n = \frac{1}{2}\left[\frac{\partial V}{\partial \lambda}(x_{n-1}, \lambda_{n-1}) + \frac{\partial V}{\partial \lambda}(x_n, \lambda_n)\right](\lambda_n - \lambda_{n-1}) = -k_{\text{trap}}\left(\frac{x_{n-1} + x_n}{2} - \frac{\lambda_{n-1} + \lambda_n}{2}\right)(\lambda_n - \lambda_{n-1}).
```

With `BAOAB(track_thermo=true)`, `ParticleDynamics` simultaneously accumulates the per-particle heat rate `st.dq[i]` absorbed from the thermal bath during each Ornstein–Uhlenbeck `O`-step, so ``Q_{\text{sys},i} = \text{st.dq}[i]\,\Delta t`` (and the workflow `BathExchangeObservable` reports the heat dissipated into the bath, ``Q_{\text{bath}} = -\sum_i Q_{\text{sys},i}``). In continuous time, the stochastic first law gives ``\Delta E_i = W_i + Q_{\text{sys},i}``. In **discrete time** (``\Delta t > 0``), however, any finite-timestep splitting such as `BAOAB` introduces a nonzero **``\mathcal{O}(\Delta t^2)`` shadow-work residual** (**Sivak, Chodera & Crooks 2013**):

```math
W_{\text{shadow},i} \equiv \Delta E_i - (W_i + Q_{\text{sys},i}) = \mathcal{O}(\Delta t^2).
```

Consequently, Jarzynski's equality holds in discrete time only up to this integrator shadow-work error (here ``|\langle W_{\text{shadow}} \rangle| = 1.45\text{–}2.22 \times 10^{-4}\,k_B T``, well below the ``0.005\text{–}0.039\,k_B T`` statistical uncertainty of the ``M = 65,536`` ensembles).

While the **2nd Law** dictates that the average dissipated work ``W_{\text{diss}}(v) = \langle W \rangle - \Delta F \ge 0`` grows monotonically with pulling velocity ``v``, the **Jarzynski equality** relates the exponential work average to ``\Delta F``:

```math
e^{-\beta \Delta F} = \left\langle e^{-\beta W} \right\rangle \quad \Longleftrightarrow \quad \Delta F_{\text{JE}} = -\beta^{-1} \ln \left\langle e^{-\beta W} \right\rangle.
```

Two important statistical properties govern practical estimation:

1. **Non-Gaussian breakdown of the 2nd-order cumulant:** Truncating at second order, ``\Delta F_{\text{cum2}} = \langle W \rangle - \frac{\beta}{2} \sigma_W^2``, is exact only for Gaussian ``P(W)`` and becomes biased once barrier crossing generates skewness ``\gamma_1 \ne 0``.
2. **Positive finite-sample bias of ``\Delta F_{\text{JE}}(M)`` (Gore, Ritort & Bustamante 2003):** Because ``-\beta^{-1}\ln(\cdot)`` is convex, Jensen's inequality implies that any finite-sample Jarzynski estimate is systematically biased **upward**, ``\mathbb{E}[\Delta F_{\text{JE}}(M)] \ge \Delta F``, whenever the rare low-work tail is undersampled (as measured by a falling Kish effective sample size ``N_{\text{eff}} = (\sum_i w_i)^2 / \sum_i w_i^2``, ``w_i = e^{-\beta W_i}``). Crucially, **bootstrap standard errors (`SE_boot`) measure sampling variance around the finite-sample mean but do NOT capture this systematic positive bias**. `analyze.jl` therefore also reports the sub-ensemble scaling shift ``\overline{\Delta F}_{\text{JE}}(M/8) - \Delta F_{\text{JE}}(M)`` alongside ``N_{\text{eff}}`` to monitor finite-sample bias directly.

### Hummer–Szabo (2001) Equilibrium PMF Reconstruction

Using snapshots ``\{(x_i(t_m), W_i(t_m))\}_{i=1}^M`` recorded at ``N_{\text{frames}} + 1`` slices along the pulling coordinate ``\lambda_m = \lambda(t_m)``, the unbiased equilibrium potential of mean force ``G_0(x) = U_0(x) + \text{const}`` is reconstructed across all slices via the Hummer–Szabo weighted estimator:

```math
e^{-\beta G_0(x)} \propto \frac{\displaystyle\sum_{m=0}^{N_{\text{frames}}} \frac{\left\langle \delta\bigl(x - x(t_m)\bigr)\,e^{-\beta W(t_m)} \right\rangle}{\left\langle e^{-\beta W(t_m)} \right\rangle}}{\displaystyle\sum_{m=0}^{N_{\text{frames}}} \frac{e^{-\beta u_{\text{trap}}(x, \lambda_m)}}{\left\langle e^{-\beta W(t_m)} \right\rangle}}.
```

The normalization factor ``\langle e^{-\beta W(t_m)} \rangle = e^{-\beta \Delta F_{\text{JE}}(t_m)}`` is obtained directly from the nonequilibrium trajectories without prior knowledge of ``U_0(x)``.

---

## 2. `ParticleDynamics v1.0.0` API Walkthrough

### Single-Simulation GPU Ensemble Parallelization

Because the pulling trajectories are statistically independent, setting `external_force_mode = :replace` and `needs_neighbor_list = false` disables all inter-particle pair forces (`NoPairs`). A single `ParticleDynamics` GPU simulation of ``M = 65,536`` particles therefore integrates ``65,536`` independent nonequilibrium pulling trajectories in parallel on the GPU, completing ``262,144`` trajectories across four pulling speeds in ``\sim 10.5\text{ s}`` of RTX 3090 pulling time.

### Writing a Zero-Host-Callback, CUDA-Graph-Capturable Potential

To keep the entire pulling loop inside `DeviceEngine` CUDA graphs with zero host callbacks per step, we implement `MovingTrapDoubleWell{T} <: AbstractExternalPotential` and read the device-resident step counter `run.neighbors.state[NL.DN_STEP]` directly inside the GPU kernel:

```julia
using CUDA, ParticleDynamics
const NL = ParticleDynamics.NeighborLists

struct MovingTrapDoubleWell{T<:AbstractFloat} <: AbstractExternalPotential
    Eb::T; a::T; c::T; k_trap::T
    lambda0::T; lambda1::T
    step_start::Int64; n_pull::Int64
    work::CuVector{T}          # on-the-fly Jarzynski work per trajectory
    x_prev::CuVector{T}        # previous x for trapezoidal increment
    e_scratch::CuVector{T}     # scratch buffer for external_energy hook
    last_step::CuVector{Int64} # 1-element device guard against duplicate evals
    enqueue_calls::Base.RefValue{Int}
end

# Declare native-Julia GPU-capturable :replace traits
ParticleDynamics.external_force_mode(::MovingTrapDoubleWell) = :replace
ParticleDynamics.is_device_capturable(::MovingTrapDoubleWell) = true
ParticleDynamics.needs_neighbor_list(::MovingTrapDoubleWell) = false
ParticleDynamics.provides_virial(::MovingTrapDoubleWell) = false
```

Inside `enqueue_external_forces!(p, run, energy, virial)`, two lightweight CUDA kernels are launched through `NL._device_if_valid!`:

1. `_moving_trap_dw_kernel!` reads `s = state[NL.DN_STEP]`, evaluates ``\lambda(s)`` on-device, writes `f[1][i]` (with `f[2][i] = f[3][i] = 0`) and optional `energy[i]`, and—whenever `step_start < s <= step_start + n_pull` and `s > last_step[1]`—accumulates the trapezoidal work increment ``\delta W_n`` into `p.work[i]`.
2. `_advance_last_step_kernel!` updates `p.last_step[1] = s` with a single thread, guaranteeing race-free idempotency if `evaluate_configuration!` is invoked outside stepping.

We also implement `ParticleDynamics.external_energy(p, st)` as a read-only GPU energy evaluation and check its consistency (`\le 1.6 \times 10^{-16}` relative error) against `total_potential_energy(st)` via `verify_check`.

### Composing with the Workflow `Simulation` & `BAOAB`

Attaching the custom potential to a `Simulation` takes a single `ExternalPotentialForce(pot)` entry alongside `BAOAB(track_thermo=true)` and `BathExchangeObservable`:

```julia
all_particles = Group(:all, AllSelection())
sim = Simulation(
    system;
    groups=Groups(all_particles),
    integrator=Integrator(
        dt=0.005,
        scheme=BAOAB(track_thermo=true),
        forces=[ExternalPotentialForce(pot)],
        methods=[Langevin(all_particles; gamma=0.8, kT=1.0)],
    ),
    observables=[
        ThermodynamicObservable(all_particles; name=:thermo),
        BathExchangeObservable(; name=:bath),
    ],
    precision=Float64,
    seed=seed,
    state=st_init, # O(M) cell-list state (spatial_reorder=false, nonbonded=:none)
)
prepare!(sim)
```

Running `n_equil = 2001` equilibration steps (`1 + 100 × 20`) warms and caches both the single-step and `K = 20` batched CUDA graphs while ``\lambda(s) = \lambda_0``. During Stage 2, every `step_many!` pulling chunk has a stride divisible by 20, so the entire pulling protocol executes with `0` host `enqueue_external_forces!` callbacks (verified as a software check via `verify_check`).

---

## 3. Production Results & Quantitative Validation

### Work Distributions, 2nd Law & Jarzynski Equality

![Nonequilibrium work distributions and Jarzynski free-energy estimators across pulling speeds](../assets/tutorials/t03_jarzynski_work_free_energy.png)

Panel **(a)** shows the nonequilibrium work distributions ``P(W)`` across ``M = 65,536`` GPU trajectories per pulling velocity:

- As pulling speed increases by ``6.7\times`` (``v = 0.025 \to 0.167``), the distribution shifts rightward (mean work ``\langle W \rangle`` rises from ``-1.993\,k_B T`` to ``+0.271\,k_B T``, reversing sign even though the thermodynamic transition is downhill at ``\Delta F_{\text{exact}} = -2.559\,k_B T``), broadens (``\sigma_W = 1.053 \to 2.185\,k_B T``), and develops **mild negative skewness** (``\gamma_1 = -0.065 \to -0.364``).
- Physically, the negative-work tail (``W < \langle W \rangle``) arises from **early barrier crossers**: trajectories that thermally cross from the left well into the lower-energy right well before the trap drives them strongly past the barrier, so ``\mathrm{Corr}(W, t_{\text{cross}}) > 0`` (whereas trajectories that lag late in the left well experience a larger restoring force ``-k_{\text{trap}}(x - \lambda)`` and populate the *positive* high-work tail).
- Rare trajectories with ``W < \Delta F_{\text{exact}}`` carry the largest exponential weights ``e^{-\beta W}`` and control the convergence of ``\Delta F_{\text{JE}}``.

Panel **(b)** contrasts three estimators against the Gauss–Legendre reference ``\Delta F_{\text{exact}} = -2.559248\,k_B T``:

- **Mean work ``\langle W \rangle`` (2nd Law):** rises monotonically above ``\Delta F_{\text{exact}}``, with dissipated work ``W_{\text{diss}}`` increasing from ``0.566\,k_B T`` to ``2.830\,k_B T``.
- **2nd-order cumulant ``\Delta F_{\text{cum2}}``:** stays close near equilibrium (``+0.0118\,k_B T`` error at ``v = 0.025``), then diverges systematically as non-Gaussianity grows, reaching a bias of ``+0.4438\,k_B T`` at ``v = 0.167``.
- **Jarzynski estimator ``\Delta F_{\text{JE}}``:** remains statistically consistent with ``\Delta F_{\text{exact}}`` across all four speeds (``|z| \le 1.20`` and ``|\Delta F_{\text{JE}} - \Delta F_{\text{exact}}| \le 0.035\,k_B T``). At the fastest speed (``v = 0.1667``), Kish effective sample size drops to ``N_{\text{eff}} = 641`` (``1.0\%`` of ``M``) and ``\Delta F_{\text{JE}}`` sits ``+0.0349 \pm 0.0389\,k_B T`` (``+0.90\sigma``) above ``\Delta F_{\text{exact}}``—consistent with both sampling variance and the onset of positive finite-sample exponential bias (Gore, Ritort & Bustamante 2003).

#### Table 1 — Jarzynski Equality, 2nd Law, Cumulant Breakdown & Discrete Shadow Work (M = 65,536, ΔF_exact = −2.559248 k_B T)

| Protocol | ``\tau`` | Velocity ``v`` | ``\langle W \rangle`` (``k_B T``) | ``W_{\text{diss}}`` (``k_B T``) | ``\sigma_W`` | Skew ``\gamma_1`` | ``\Delta F_{\text{cum2}}`` (``\Delta``) | ``\Delta F_{\text{JE}} \pm \text{SE}_{\text{boot}}`` (``\Delta``, ``z``) | Kish ``N_{\text{eff}}`` | Shadow Work ``\|\langle\Delta E - W - Q\rangle\|`` | Pull Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Slow** | 120.0 | 0.0250 | ``-1.9928 \pm 0.0041`` | ``0.5664`` | ``1.053`` | ``-0.065`` | ``-2.5475`` (``+0.0118``) | ``-2.5527 \pm 0.0055`` (``+0.0066``, ``+1.20\sigma``) | 22,296 | ``2.22 \times 10^{-4}`` | 5.37 s |
| **Moderate** | 60.0 | 0.0500 | ``-1.4914 \pm 0.0056`` | ``1.0678`` | ``1.431`` | ``-0.174`` | ``-2.5147`` (``+0.0445``) | ``-2.5629 \pm 0.0104`` (``-0.0037``, ``-0.36\sigma``) | 8,536 | ``1.45 \times 10^{-4}`` | 2.69 s |
| **Fast** | 30.0 | 0.1000 | ``-0.6498 \pm 0.0073`` | ``1.9095`` | ``1.869`` | ``-0.282`` | ``-2.3966`` (``+0.1627``) | ``-2.5649 \pm 0.0195`` (``-0.0056``, ``-0.29\sigma``) | 2,640 | ``1.45 \times 10^{-4}`` | 1.50 s |
| **Very fast** | 18.0 | 0.1667 | ``+0.2708 \pm 0.0086`` | ``2.8301`` | ``2.185`` | ``-0.364`` | ``-2.1154`` (``+0.4438``) | ``-2.5244 \pm 0.0389`` (``+0.0349``, ``+0.90\sigma``) | 641 | ``1.80 \times 10^{-4}`` | 0.97 s |

*(Software/API checks separated via `verify_check`: all four runs confirmed `used_cuda_graph = 1`, `enqueue_calls_delta = 0`, `external_energy` relative parity ``\le 1.6 \times 10^{-16}``, `BathExchangeObservable` parity ``\le 1.1 \times 10^{-15}\,k_B T``, and 128- vs 256-point quadrature agreement ``7.99 \times 10^{-15}\,k_B T``. Bootstrap SEs use 1,000 resamples and closely match 8-block SEMs ``0.0049, 0.0090, 0.0292, 0.0289\,k_B T``, though neither captures systematic positive finite-sample exponential bias.)*

---

### Hummer–Szabo (2001) Equilibrium PMF Reconstruction

![Hummer-Szabo PMF reconstruction and cumulative work dissipation along the pulling coordinate](../assets/tutorials/t03_hummer_szabo_pmf.png)

Panel **(a)** shows the Hummer–Szabo (2001) reconstruction of the equilibrium double-well PMF ``G_0(x)`` over ``x \in [-1.35, 1.35]`` (54 bins, ``\Delta x = 0.05``, 8 independent sub-ensemble blocks for SEM bands). Across all four speeds, the reconstructed PMF reproduces both asymmetric wells and the barrier peak (``U_0(x_B) = +4.045\,k_B T``, ``\Delta U_f = 2.869\,k_B T``) within the ``\pm 0.15\,k_B T`` validation band (residual strip below Panel (a)), with maximum error growing monotonically with ``W_{\text{diss}}`` from ``0.0313\,k_B T`` (slow) to ``0.1386\,k_B T`` (very fast) as rare-event sampling near the barrier becomes harder.

Panel **(b)** compares the cumulative mean work ``\langle W(\lambda) \rangle`` and time-dependent Jarzynski free energy ``\Delta F_{\text{JE}}(\lambda)`` against ``\Delta F_{\text{exact}}(\lambda)`` along the trap center ``\lambda \in [-1.5, +1.5]``. The mean work tracks ``\Delta F_{\text{exact}}(\lambda)`` closely in the initial left well (``\lambda < -0.3``), then diverges upward across the shaded barrier-crossing zone (``\lambda \in [-0.25, +0.35]``) where nonequilibrium barrier escape generates dissipation, while ``\Delta F_{\text{JE}}(\lambda)`` recovers ``\Delta F_{\text{exact}}(\lambda)``.

#### Table 2 — Hummer–Szabo (2001) Equilibrium PMF Accuracy vs. Analytical U₀(x) (x ∈ [−1.35, 1.35])

| Protocol | ``W_{\text{diss}}`` (``k_B T``) | Max Error ``\max_x \|G_0 - U_0\|`` (``k_B T``) | Barrier Region Error (``\|x\| \le 0.35``) (``k_B T``) | RMSE (``k_B T``) | Target (``< 0.15\,k_B T``) |
|---|---:|---:|---:|---:|:---:|
| **Slow** (``v = 0.0250``) | ``0.566`` | ``0.0313`` | ``0.0312`` | ``0.0099`` | PASS |
| **Moderate** (``v = 0.0500``) | ``1.068`` | ``0.0361`` | ``0.0361`` | ``0.0122`` | PASS |
| **Fast** (``v = 0.1000``) | ``1.909`` | ``0.0639`` | ``0.0639`` | ``0.0197`` | PASS |
| **Very fast** (``v = 0.1667``) | ``2.830`` | ``0.1386`` | ``0.1386`` | ``0.0383`` | PASS |

---

## 4. Running the Tutorial

```bash
# 1. Fast GPU smoke run (M = 512 trajectories x 4 speeds; ~2.2 s warm GPU execution)
TUTORIAL_FAST=1 julia --project tutorials/T03_jarzynski_free_energy/run.jl
TUTORIAL_FAST=1 julia --project tutorials/T03_jarzynski_free_energy/analyze.jl

# 2. Full production validation (M = 65,536 trajectories x 4 speeds = 262,144 trajectories)
julia --project tutorials/T03_jarzynski_free_energy/run.jl
julia --project tutorials/T03_jarzynski_free_energy/analyze.jl

# 3. Regenerate 300-DPI documentation figures
python3 tutorials/T03_jarzynski_free_energy/plot.py
```

### Files

- `tutorials/T03_jarzynski_free_energy/run.jl` — GPU simulation with custom `MovingTrapDoubleWell <: AbstractExternalPotential`.
- `tutorials/T03_jarzynski_free_energy/analyze.jl` — 128-point Gauss–Legendre quadrature, exact double-well extrema/frequencies, bootstrap & 8-block uncertainty analysis, finite-sample bias diagnostics, and Jarzynski/Hummer–Szabo validation checks.
- `tutorials/T03_jarzynski_free_energy/plot.py` — 300-DPI Matplotlib figure generator.

## References

1. C. Jarzynski, *Nonequilibrium Equality for Free Energy Differences*, **Phys. Rev. Lett.** 78, 2690–2693 (1997).
2. G. Hummer and A. Szabo, *Free energy reconstruction from nonequilibrium single-molecule pulling experiments*, **Proc. Natl. Acad. Sci. USA** 98, 3658–3661 (2001).
3. G. Hummer and A. Szabo, *Free energy surfaces from single-molecule force spectroscopy*, **Acc. Chem. Res.** 38, 504–513 (2005).
4. J. Gore, F. Ritort, and C. Bustamante, *Bias and error in estimates of equilibrium free-energy differences from nonequilibrium measurements*, **Proc. Natl. Acad. Sci. USA** 100(22), 12564–12569 (2003).
5. D. A. Sivak, J. D. Chodera, and G. E. Crooks, *Using nonequilibrium fluctuation theorems to understand and correct errors in equilibrium and nonequilibrium simulations of discrete Langevin dynamics*, **Phys. Rev. X** 3, 011007 (2013).
6. B. Leimkuhler and C. Matthews, *Rational construction of stochastic numerical methods for molecular sampling*, **Appl. Math. Res. Express** 2013, 34–56 (2013).
