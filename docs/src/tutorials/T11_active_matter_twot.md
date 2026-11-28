# Tutorial T11: Active Matter & Nonequilibrium Phase Separation — AOUPs & Two-Temperature Mixtures

**Scripts:** [`tutorials/T11_active_matter_twot/run.jl`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T11_active_matter_twot/run.jl) · [`analyze.jl`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T11_active_matter_twot/analyze.jl) · [`plot.py`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T11_active_matter_twot/plot.py)

Equilibrium phase separation requires attractive interparticle forces or unfavorable enthalpic cross-interactions that lower free energy. Out of equilibrium, however, **persistent self-propulsion** or **differential thermal driving** alone breaks microscopic detailed balance and drives spontaneous macroscopic phase separation—producing dense, hexatically ordered domains coexisting with dilute active or hot fluids even in purely repulsive, chemically identical systems.

This tutorial examines two canonical nonequilibrium phase-separation systems in 2D reduced units (``\sigma = 1``, ``\varepsilon = 1``, ``m = 1``) while exercising the `ParticleDynamics v1.0.0` active-matter, multi-bath thermodynamics, and checkpoint-restart APIs:

1. **Part A — Active Ornstein–Uhlenbeck Particles (AOUPs), MIPS & Entropy Production:**
   - Overdamped active matter via **`ActiveOrnsteinUhlenbeck`** + **`EulerHeun()`** in a 2D **`PeriodicBox`**, multi-mode **`OUSpectrum(taus, scales)`**, thermal **`Brownian`** + AOUP superposition, **`MSDObservable`** free-particle analytical calibration, **`SoftRepulsive`** 2D neighbor-list dynamics across ``\tau \in [10^{-3}, 200]`` (plus a ``\Delta t/2`` time-step convergence check at the smallest ``\tau``), and **`GSDWriter`** trajectory archival.
   - Demonstrates persistence-driven **Motility-Induced Phase Separation (MIPS)** (**Tailleur & Cates 2008**; **Fily & Marchetti 2012**; **Cates & Tailleur 2015**; **Martin et al. 2021**) from a unimodal fluid to bimodal dense-cluster + dilute-gas coexistence, and evaluates the **Fodor et al. (2016)** (*Phys. Rev. Lett.* **117**, 038103) path-action entropy production rate ``\dot{s}_{\text{Fodor}}`` and active kinetic temperature ratio ``T_{\text{kin}}^{\text{act}}/T_a`` across the crossover from near-equilibrium (``\tau \to 0``) into deep MIPS.
2. **Part B — Two-Temperature Binary Purely Repulsive WCA Mixtures & Weber, Weber & Frey (2016):**
   - Multi-group **`Group(:cold, TypeSelection(:C))`** + **`Group(:hot, TypeSelection(:H))`** interacting via purely repulsive **`WCA`** (``r_c = 2^{1/6}\sigma``, zero attraction) and coupled to distinct **`Langevin(cold; gamma, kT=T_C)`** and **`Langevin(hot; gamma, kT=T_H)`** baths under **`BAOAB(track_thermo=true)`**, with per-group **`ThermodynamicObservable`** (`:cold`, `:hot`, `:all`), **`BathExchangeObservable`** (`:heat`, `:entropy_production_rate`), **`CollisionObservable`** (`:pair_rates`), and **`GSDWriter` ``\to`` `ParticleSystem.from_gsd`** checkpoint-restart continuation.
   - Reproduces **Weber, Weber & Frey (2016)** (*Phys. Rev. Lett.* **116**, 058301; with complementary two-temperature thermodynamics from **Grosberg & Joanny 2015**, *Phys. Rev. E* **92**, 032118): starting from a verified well-mixed isotropic fluid at ``T_H/T_C = 1``, increasing ``T_H/T_C`` drives purely repulsive hot particles to compress cold particles into denser, hexatically ordered cold domains (both ``\langle \phi_{\text{loc}} \rangle_C`` and ``\langle |\psi_6| \rangle_C`` rising above the equilibrium fluid baseline) coexisting with a lower-density disordered hot fluid, sustained by a steady inter-species heat flux ``\dot{Q}_C \approx -\dot{Q}_H > 0`` and positive entropy production rate ``\dot{S} = \dot{Q}_C/T_C + \dot{Q}_H/T_H > 0``.

## Trajectory Visualization

```@raw html
<figure class="pd-media-card">
  <video autoplay loop muted playsinline controls preload="metadata">
    <source src="../assets/tutorials/t11_movie.mp4" type="video/mp4">
  </video>
  <figcaption><strong>Live Fresnel Studio Dashboard (T11):</strong> Split view of overdamped AOUP Motility-Induced Phase Separation (Cates &amp; Tailleur 2015; Martin et al. 2021, left) and two-temperature hot–cold demixing (Weber, Weber &amp; Frey 2016, right) with live like-neighbor demixing fraction f_like(t) and local-density contrast φ_C vs. φ_H (<code>tutorials/render_movies.py --targets T11</code>).</figcaption>
</figure>
```

![Studio Fresnel snapshot of AOUP MIPS clustering and Weber et al. two-temperature demixing](../assets/tutorials/t11_snapshot.png)

---

## 1. Physical Models & Nonequilibrium Statistical Mechanics

### Part A — Overdamped AOUPs, Discrete-Time Calibration, MIPS & Fodor et al. (2016)

In the overdamped Active Ornstein–Uhlenbeck Particle (AOUP) model (**Fodor et al. 2016**; **Martin et al. 2021**), ``N`` disks in a 2D periodic box evolve under friction ``\gamma`` (``\mu = 1/\gamma``), repulsive pair potential ``U(\{\mathbf{r}\}) = \sum_{i<j} u(r_{ij})``, and exponentially correlated Gaussian self-propulsion ``\mathbf{v}_{a,i}(t)`` with persistence time ``\tau`` and active diffusivity ``D_a``:

```math
\dot{\mathbf{r}}_i = \mu \mathbf{F}_i + \mathbf{v}_{a,i}, \qquad \tau \dot{\mathbf{v}}_{a,i} = -\mathbf{v}_{a,i} + \sqrt{2 D_a}\,\boldsymbol{\xi}_i(t), \qquad \langle v_{a,i\alpha}(t) v_{a,j\beta}(0) \rangle = \frac{D_a}{\tau} e^{-|t|/\tau}\delta_{ij}\delta_{\alpha\beta}.
```

The 2D RMS self-propulsion speed is ``v_0 = \sqrt{2 D_a / \tau}``, the persistence length is ``\ell_p = v_0 \tau = \sqrt{2 D_a \tau}``, the Péclet number is ``\mathrm{Pe} = \ell_p / \sigma = \sqrt{2 D_a \tau}/\sigma``, and the free-particle active temperature is ``T_a = \gamma D_a``. For non-interacting particles, the closed-form 2D mean-squared displacement crosses over from ballistic (``v_0^2 t^2``) to diffusive (``4 D_a t``):

```math
\langle \Delta r^2(t) \rangle_{\text{free}} = 4 D_a \left[ t - \tau\bigl(1 - e^{-t/\tau}\bigr) \right],
```

and for a multi-mode `OUSpectrum` ``\{(\tau_k, D_{a,k})\}`` plus optional thermal white noise ``D_{\text{th}} = k_B T / \gamma``, the MSD is additive: ``\langle \Delta r^2(t) \rangle = 4 D_{\text{th}} t + \sum_k 4 D_{a,k}[t - \tau_k(1 - e^{-t/\tau_k})]``.

In `ParticleDynamics`, `EulerHeun()` updates positions with ``\Delta \mathbf{r}_n = \mu \mathbf{F}(\mathbf{r}_m)\Delta t + \mu \boldsymbol{\eta}_n`` where each `OUSpectrum` mode evolves via the discrete OU recurrence ``\boldsymbol{\eta}_{n+1} = a \boldsymbol{\eta}_n + S\sqrt{1 - a^2}\,\mathbf{z}_n`` (``a = e^{-\Delta t/\tau}``). Matching the discrete-time long-time diffusivity ``D_a = \frac{S^2}{2\gamma^2 \Delta t}\frac{1+a}{1-a}`` yields:

```math
S = \text{noise\_scale} = \gamma \sqrt{2 D_a \Delta t \tanh\!\left(\frac{\Delta t}{2\tau}\right)} \;\xrightarrow{\Delta t \ll \tau}\; \gamma \Delta t \sqrt{\frac{D_a}{\tau}}, \qquad \text{and} \quad \xrightarrow{\tau \to 0}\; \sqrt{2 \gamma (\gamma D_a) \Delta t}.
```

Using the Onsager–Machlup path action, **Fodor et al. (2016)** (Eq. 8) derived the steady-state trajectory entropy production rate per particle for pair-interacting AOUPs in terms of third derivatives of the pair potential:

```math
\dot{s}_{\text{Fodor}} = \frac{\mu \tau^2}{2 D_a N} \left\langle \sum_{i<j} (\dot{\mathbf{r}}_{ij} \cdot \nabla)^3 u(r_{ij}) \right\rangle, \qquad (\mathbf{v} \cdot \nabla)^3 u(r) = u'''(r) v_\parallel^3 + 3\left(\frac{u''(r)}{r} - \frac{u'(r)}{r^2}\right) v_\parallel v_\perp^2.
```

For `SoftRepulsive` harmonic disks, ``u(r) = \frac{1}{2}\varepsilon(1 - r/\sigma)^2`` (``r < \sigma``), ``u'''(r) = 0`` while radial curvature remains anharmonic, yielding ``(\mathbf{v}\cdot\nabla)^3 u(r) = \frac{3\varepsilon}{\sigma r^2} v_\parallel v_\perp^2``. Evaluating ``\dot{\mathbf{r}}_{ij}`` and ``\mathbf{r}_{ij}`` at the **Stratonovich midpoint** across a single step (``\mathbf{r}_m = \frac{1}{2}(\mathbf{r}_0 + \mathbf{r}_1)``, ``\mathbf{v}_m = (\mathbf{r}_1 - \mathbf{r}_0)/\Delta t``) preserves time-reversal antisymmetry (``\mathbf{r}_0 \leftrightarrow \mathbf{r}_1 \Rightarrow \mathbf{v}_m \to -\mathbf{v}_m``) and avoids Itô discretization bias. Two complementary quantities accompany ``\dot{s}_{\text{Fodor}}``:
- **Dimensionless entropy produced per persistence time** ``\tau \dot{s}_{\text{Fodor}}`` (reported alongside the physical rate ``\dot{s}_{\text{Fodor}}`` itself, which is non-monotonic in ``\tau`` because particle arrest inside MIPS clusters suppresses relative velocities ``v_\parallel v_\perp^2`` at large ``\tau``), and
- **Active kinetic temperature ratio** ``T_{\text{kin}}^{\text{act}} / T_a \equiv \frac{\gamma \tau}{2 D_a} \frac{\langle |\dot{\mathbf{r}}_i|^2 \rangle}{2} = 1 - \frac{\tau}{2\gamma^2 D_a}\langle |\mathbf{F}_i|^2 \rangle`` (using the steady-state identity ``\langle \dot{\mathbf{r}}_i \cdot \mathbf{F}_i \rangle = 0``), which approaches ``1`` linearly as ``\tau \to 0`` (with a finite dense-fluid slope proportional to ``\langle |\mathbf{F}_i|^2 \rangle``) and decreases toward ``0`` as particles jam inside MIPS clusters (**Tailleur & Cates 2008**; **Fily & Marchetti 2012**; **Cates & Tailleur 2015**; **Martin et al. 2021**).

### Part B — Two-Temperature Binary Purely Repulsive WCA Mixtures & Weber, Weber & Frey (2016)

Following **Weber, Weber & Frey (2016)** (*Phys. Rev. Lett.* **116**, 058301), we simulate a 50:50 binary 2D mixture of chemically identical, **purely repulsive Weeks–Chandler–Andersen (WCA)** disks (``\varepsilon = 1``, ``\sigma = 1``, ``r_c = 2^{1/6}\sigma``, shifted to zero at ``r_c`` with zero attractive tail, ``m = 1``):

```math
u_{\mathrm{WCA}}(r) = \begin{cases} 4\varepsilon\left[\left(\dfrac{\sigma}{r}\right)^{12} - \left(\dfrac{\sigma}{r}\right)^6\right] + \varepsilon, & r < 2^{1/6}\sigma, \\ 0, & r \ge 2^{1/6}\sigma. \end{cases}
```

The mixture is placed at nominal disk area fraction ``\phi = N\pi\sigma^2 / (4A) = 0.52`` (number density ``\rho = 0.662``, WCA-cutoff area fraction ``\phi_{\mathrm{WCA}} = N\pi r_c^2 / (4A) = 0.655``), with species `C` coupled to a cold `Langevin` bath at ``T_C = 0.05`` and species `H` to a hot `Langevin` bath at ``T_H = (T_H/T_C)\,T_C`` with strong damping ``\gamma = 20.0`` approaching the overdamped regime of **Weber, Weber & Frey (2016)**:

```math
m \ddot{\mathbf{r}}_i = \mathbf{F}_i - \gamma \dot{\mathbf{r}}_i + \sqrt{2 \gamma k_B T_{\alpha(i)}}\,\boldsymbol{\xi}_i(t), \qquad \alpha(i) \in \{C, H\}.
```

Because `WCA` has no attractive well and the effective Barker–Henderson disk diameter at ``T_C = 0.05`` is ``d_{\mathrm{eff}} \approx 1.085\,\sigma`` (giving effective packing fraction ``\phi_{\mathrm{eff}} \approx 0.612``, well below 2D hard-disk freezing ``\phi_f \approx 0.70``), the ``T_H/T_C = 1`` control is a **uniform, mobile, well-mixed isotropic fluid** with negligible global bond-orientational order (``|\Psi_6| \ll 0.25``) and exchangeable species statistics ``f_{\text{like}} = (N/2 - 1)/(N - 1)``. Raising ``T_H/T_C`` across ``\{1, 5, 20, 50, 80\}`` drives **purely nonequilibrium, repulsion-only demixing**: the higher effective pressure of the hot species compresses the cold species into **denser, hexatically ordered cold domains** (so both ``\langle \phi_{\text{loc}} \rangle_C`` and ``\langle |\psi_6| \rangle_C = \langle \frac{1}{6}|\sum_{r_{ij}<1.38\sigma} e^{6i\theta_{ij}}| \rangle_C`` *increase* above the equilibrium fluid baseline) coexisting with a **lower-density, disordered hot fluid**.

Complementary two-temperature statistical mechanics (**Grosberg & Joanny 2015**, *Phys. Rev. E* **92**, 032118; **Ilker & Joanny 2020**, *Phys. Rev. Research* **2**, 023200) predicts the steady-state thermodynamic signatures tracked on the GPU by `ThermodynamicObservable` and `BathExchangeObservable`:
- **Effective kinetic temperature shift:** inter-species collisions heat the cold species above its bath (``T_{\text{kin},C} > T_C``) and cool the hot species below its bath (``T_{\text{kin},H} < T_H``).
- **Steady-state first law (heat conservation):** heat absorbed per unit time from the hot bath (``-\dot{Q}_H > 0``) transfers across domain interfaces via `C–H` collisions and dissipates into the cold bath (``\dot{Q}_C > 0``), with ``\dot{Q}_C + \dot{Q}_H \approx 0`` in steady state.
- **Steady-state second law (medium entropy production rate):**
  ```math
  \dot{S} = \frac{\dot{Q}_C}{T_C} + \frac{\dot{Q}_H}{T_H} \approx \dot{Q}_C \left(\frac{1}{T_C} - \frac{1}{T_H}\right) > 0,
  ```
  computed by `BathExchangeObservable` from the per-particle `BAOAB` bath heat accumulators `st.dq`.

---

## 2. `ParticleDynamics v1.0.0` API Walkthrough

### Part A — `ActiveOrnsteinUhlenbeck`, `OUSpectrum` & `EulerHeun()`

Single-mode AOUPs, multi-mode `OUSpectrum` processes, and thermal AOUPs (superposing `Brownian` white noise with correlated `ActiveOrnsteinUhlenbeck` forcing on the same group) use the same declarative Workflow API:

```julia
allp = Group(:all, AllSelection())

# Multi-mode OUSpectrum (two correlation times on the same active group)
ou_two_mode = ActiveOrnsteinUhlenbeck(
    allp;
    gamma = 1.0,
    spectrum = OUSpectrum([0.2, 1.5], [S1, S2]),
)

# Interacting 2D AOUP MIPS simulation with SoftRepulsive + EulerHeun + GSDWriter
sys = ParticleSystem(cfg; types=[:A], typeids=fill(Int32(1), N), masses=Dict(:A => 0.0))
sim = Simulation(
    sys;
    groups = Groups(allp),
    integrator = Integrator(
        dt = 1.5e-3,
        scheme = EulerHeun(),
        forces = [SoftRepulsive(epsilon=100.0, sigma=1.0, cutoff=1.0, pairs=:neighborlist,
                                neighborlist=CellList(buffer=0.4, capacity=64, rebuild_interval=10))],
        methods = [ActiveOrnsteinUhlenbeck(allp; gamma=1.0, tau=200.0, noise_scale=S)],
    ),
    writers = [GSDWriter("out/aoup_mips.gsd"; every=800, group=allp, write_start=false, mode=:replace, diameter=1.0)],
    precision = Float64,
)
prepare!(sim)
```

### Part B — Multi-Group Two-Temperature `WCA` + `Langevin`, `BathExchangeObservable`, `CollisionObservable` & `ParticleSystem.from_gsd`

Assigning distinct `Langevin` baths to `:cold` and `:hot` groups under `BAOAB(track_thermo=true)` with purely repulsive `WCA` tracks per-particle bath heat exchange (`st.dq`) and total entropy production (`BathExchangeObservable`) alongside per-species kinetic temperatures and pair collision rates:

```julia
cold = Group(:cold, TypeSelection(:C))
hot  = Group(:hot,  TypeSelection(:H))
allp = Group(:all,  AllSelection())

t_all  = ThermodynamicObservable(allp; name=:all)
t_cold = ThermodynamicObservable(cold; name=:cold)
t_hot  = ThermodynamicObservable(hot;  name=:hot)
bath   = BathExchangeObservable(name=:bath)
coll   = CollisionObservable(name=:collisions)

sim1 = Simulation(
    sys;
    groups = Groups(cold, hot, allp),
    integrator = Integrator(
        dt = 0.002,
        scheme = BAOAB(track_thermo=true),
        forces = [WCA(epsilon=1.0, sigma=1.0, pairs=:neighborlist,
                      neighborlist=CellList(buffer=0.45, capacity=48, rebuild_interval=10))],
        methods = [
            Langevin(cold; gamma=20.0, kT=0.05),
            Langevin(hot;  gamma=20.0, kT=4.00),
        ],
    ),
    observables = [t_all, t_cold, t_hot, bath, coll],
    writers = [GSDWriter("out/twot_stage1.gsd"; every=block_steps, group=allp,
                         write_start=false, mode=:replace, diameter=1.0)],
    precision = Float64,
)
prepare!(sim1)
# Equilibrate -> run Stage 1 production blocks -> reload checkpoint via ParticleSystem.from_gsd:
sys_restart = ParticleSystem.from_gsd("out/twot_stage1.gsd")
# Build a fresh Simulation(sys_restart; ...) and continue into Stage 2.
```

!!! note "HOOMD GSD Float32 coordinate schema"
    `GSDWriter` stores `particles/position`, `particles/velocity`, and `configuration/box` in standard HOOMD IEEE-754 `Float32` precision, while preserving `typeid`, `types`, `masses`, and `configuration/step` without loss. Across the Stage 1 ``\to`` `ParticleSystem.from_gsd` handoff at ``N = 2{,}000``, the measured round-trip differences are ``\max|\Delta\mathbf{r}| = 1.30 \times 10^{-6}\,\sigma``, ``\max|\Delta\mathbf{v}| = 2.41 \times 10^{-7}``, box difference ``6.29 \times 10^{-7}\,\sigma``, `0` type-ID mismatches, and matching step counters (`160,000`).

---

## 3. Results & Visual Verification

### Part A — Active Ornstein–Uhlenbeck Particles: Calibration, MIPS & Fodor et al. (2016)

![AOUP free-particle MSD calibration, persistence-driven MIPS local density distributions, 2D real-space snapshots, and Fodor et al. (2016) entropy production and kinetic arrest](../assets/tutorials/t11_aoup_mips_fodor.png)

- **Free-particle AOUP & `OUSpectrum` calibration (Panel a):** Across 17 lag times ``t \in [0.025, 5.0]`` spanning the ballistic (``\propto t^2``) to diffusive (``\propto t^1``) crossover at ``N = 2{,}000``, GPU `EulerHeun()` reproduces the analytical closed-form MSD curves with RMS relative errors of **`1.85%`** (`single_mode`), **`2.22%`** (`two_mode_spectrum` via `OUSpectrum`), and **`1.48%`** (`thermal_aoup` combining `Brownian` + `ActiveOrnsteinUhlenbeck`).
- **Persistence-driven Motility-Induced Phase Separation (Panels b & c):** At fixed ``D_a = 8.0`` and ``\bar{\phi} = 0.58`` (``N = 2{,}000``), the local packing-fraction distribution ``P(\phi_{\text{loc}})`` (``R = 3.5\,\sigma``, accumulated across 16 GSD production frames) evolves from a unimodal distribution at ``\tau = 0.05`` (``\mathrm{Pe} = 0.9``, ``\sigma_\phi = 0.0790 \pm 0.0008``, Sarle bimodality ``\mathrm{BC} = 0.349 \pm 0.003 \ll 5/9``) through broad fluctuations near onset at ``\tau = 10`` (``\mathrm{Pe} = 12.6``, ``\mathrm{BC} = 0.457 \pm 0.007``) into **bimodal dense–dilute coexistence** for ``\tau \ge 40`` (``\mathrm{Pe} \ge 25.3``), reaching ``\mathrm{BC} = 0.718 \pm 0.005`` (``> 5/9 = 0.556``), ``\sigma_\phi = 0.2083 \pm 0.0007``, and a ``q_{90} - q_{10} = 0.521`` coexistence gap at ``\tau = 200`` (``\mathrm{Pe} = 56.6``), consistent with AOUP MIPS phenomenology (**Cates & Tailleur 2015**; **Martin et al. 2021**). Panel (c) visualizes the emergent hexagonally packed MIPS cluster (``\phi_{\text{loc}} \approx 0.88``) coexisting with a dilute active gas (``\phi_{\text{loc}} \approx 0.25\text{–}0.36``).
- **Fodor et al. (2016) irreversibility, non-monotonic EPR rate & kinetic arrest (Panel d):**
  - *Near-equilibrium approach (``\tau \to 0``):* At ``\tau = 10^{-3}``, the Stratonovich midpoint entropy production rate drops to ``\dot{s}_{\text{Fodor}} = 2.45 \pm 0.44`` (`8.4%` of its intermediate peak at ``\tau = 0.05``) and the active kinetic ratio reaches ``T_{\text{kin}}^{\text{act}}/T_a = 0.9552 \pm 0.0002``. Note that ``0.9552 \pm 0.0002`` lies ``\Delta = -0.0448 \pm 0.0002`` (``202\sigma``) below unity: the effective-equilibrium limit ``T_{\text{kin}}^{\text{act}}/T_a \to 1`` is approached linearly via ``1 - \tau \langle |\mathbf{F}|^2 \rangle / (2\gamma^2 D_a)``, which retains a physical ``O(\tau) \approx 4.5\%`` dense-fluid offset at ``\tau = 10^{-3}`` (``\phi = 0.58``, ``\varepsilon_{\mathrm{SR}} = 100``) rather than reaching ``1`` identically.
  - *Non-monotonic EPR rate vs. ``\tau \dot{s}_{\text{Fodor}}``:* The physical entropy production rate ``\dot{s}_{\text{Fodor}}(\tau)`` is **non-monotonic** (Panel d, inset): it rises from ``2.45 \pm 0.44`` at ``\tau = 10^{-3}`` to a maximum of **``29.03 \pm 0.72``** at ``\tau = 0.05``, then **decreases by ``6.0\times``** to ``4.84 \pm 0.36`` (`16.7%` of the peak) at ``\tau = 200`` as particles jam inside the MIPS cluster (``T_{\text{kin}}^{\text{act}}/T_a = 0.1323 \pm 0.0018``, ``87\%`` kinetic arrest), changing by only ``1.98\times`` between the two sweep endpoints. Multiplying by ``\tau`` gives the dimensionless entropy produced per persistence time ``\tau \dot{s}_{\text{Fodor}}``, which spans from ``2.45 \times 10^{-3}`` to ``9.69 \times 10^2\,k_B``—a factor of ``3.95 \times 10^5`` driven predominantly by the ``2 \times 10^5\times`` span of ``\tau`` itself times the ``1.98\times`` endpoint rate ratio.
  - *Time-step discretization caveat & ``\Delta t/2`` convergence check:* Because ``\Delta t`` is varied alongside ``\tau`` across the sweep (reaching ``\Delta t/\tau = 0.10`` at ``\tau = 10^{-3}``), small-``\tau`` measurements can mix physical persistence effects with finite-step discretization error. Repeating ``\tau = 10^{-3}`` at ``\Delta t/2 = 5.0 \times 10^{-5}`` (``\Delta t/\tau = 0.05``) with identical physical equilibration and sampling windows confirms discretization convergence: ``T_{\text{kin}}^{\text{act}}/T_a = 0.95515 \pm 0.00022`` vs. ``0.95528 \pm 0.00025`` (``\Delta = +0.00013 \pm 0.00033``, ``0.39\sigma``) and ``\dot{s}_{\text{Fodor}} = 2.45 \pm 0.44`` vs. ``2.74 \pm 0.56`` (``\Delta = +0.29 \pm 0.72``, ``0.41\sigma``).

### Part B — Two-Temperature Binary 2D WCA Mixture: Weber, Weber & Frey (2016)

![Weber, Weber & Frey (2016) two-temperature 2D binary WCA demixing snapshots, cold-domain compression and hexatic ordering, steady-state heat flux and BathExchangeObservable entropy production, and GSD checkpoint restart continuity](../assets/tutorials/t11_twot_demixing_weber.png)

- **Equilibrium fluid baseline & Weber, Weber & Frey (2016) repulsive demixing (Panels a & b):** At ``T_H/T_C = 1`` (equilibrium control, purely repulsive WCA at ``\phi = 0.52``, ``T_C = 0.05``, ``\gamma = 20.0``, ``N = 2{,}000``), species `C` and `H` form a mobile, well-mixed isotropic fluid: the like-neighbor fraction ``f_{\text{like}} = 0.50059 \pm 0.00202`` is statistically consistent with combinatorial finite-``N`` exchangeability ``(N/2 - 1)/(N - 1) = 0.49975`` (``\Delta = +0.00084 \pm 0.00202``, ``0.42\sigma``), global six-fold order is negligible (``|\Psi_6| = 0.0195 \pm 0.0013 \ll 0.25``), and species local densities and local hexatic order are symmetric (``\langle\phi_{\text{loc}}\rangle_C = 0.4835 \pm 0.0004`` vs. ``\langle\phi_{\text{loc}}\rangle_H = 0.4840 \pm 0.0005``; ``\langle|\psi_6|\rangle_C = 0.3819 \pm 0.0016`` vs. ``\langle|\psi_6|\rangle_H = 0.3799 \pm 0.0010``). Raising ``T_H/T_C`` across ``\{5, 20, 50, 80\}`` drives spontaneous repulsion-only demixing: at ``T_H/T_C = 80``, ``f_{\text{like}}`` rises to **``0.6500 \pm 0.0026``** (cold-domain purity **``f_{\text{like},C} = 0.6918 \pm 0.0026``**, composition std ``\sigma_c = 0.1973 \pm 0.0015``). Hot-particle kinetic pressure **compresses** the cold species above the equilibrium fluid baseline to ``\langle\phi_{\text{loc}}\rangle_C = 0.5614 \pm 0.0019`` (cold compression ``\Delta\phi_{C,\text{hi}-\text{eq}} = +0.0779 \pm 0.0019`` [``40.8\sigma``]; hot–cold contrast ``\Delta\phi_{C-H} = +0.0819 \pm 0.0020`` [``41.4\sigma``] against ``\langle\phi_{\text{loc}}\rangle_H = 0.4795 \pm 0.0007``), while cold local six-fold order rises to ``\langle|\psi_6|\rangle_C = 0.4940 \pm 0.0037`` (ordering gain above fluid baseline ``+0.1120 \pm 0.0041`` [``27.5\sigma``]; contrast against hot fluid ``\langle|\psi_6|\rangle_H = 0.2967 \pm 0.0008`` of ``\Delta|\psi_6| = +0.1972 \pm 0.0038`` [``51.9\sigma``, ``1.66\times``]).
- **Steady heat flux, `BathExchangeObservable` EPR, kinetic temperature shift & collisions (Panel c):** Across ``T_H/T_C \in \{5, 20, 50, 80\}``, inter-species collisions sustain a steady heat current from the hot bath into the cold bath: at ``T_H/T_C = 80``, ``\dot{Q}_C = +6{,}702.4 \pm 38.8`` vs. ``\dot{Q}_H = -6{,}691.5 \pm 38.9`` (steady-state energy imbalance ``0.163\%``), heating the cold species to ``T_{\text{kin},C} = 0.2169 \pm 0.0027`` (``4.338 \pm 0.054 \times T_C``) and cooling the hot species to ``T_{\text{kin},H} = 3.858 \pm 0.014`` (``0.9646 \pm 0.0034 \times T_H``), with total entropy production rate ``\dot{S} = 132{,}375 \pm 766``. At equilibrium (``T_H/T_C = 1``), the small residual ``\dot{S} = 31.8 \pm 0.1`` (`0.024%` of the ``T_H/T_C = 80`` rate, ``\dot{Q}_{\text{net}} = 1.59`` across ``2{,}000`` particles) reflects finite-``\Delta t`` BAOAB splitting shadow-energy drift at ``\Delta t = 0.005``. `CollisionObservable` confirms combinatorial 1:2:1 symmetry at equilibrium (``\Gamma_{CC}/\Gamma_{CH}/\Gamma_{HH} = 611 / 1{,}209 / 608``, cross-species fraction ``0.4980 \pm 0.0027`` vs. ``0.50``, ``0.75\sigma``) and cross-species collision suppression upon demixing at ``T_H/T_C = 80`` (cross-species fraction drops to ``0.4184 \pm 0.0022``, ``\Delta = -0.0796 \pm 0.0035`` [``22.8\sigma``], with ``\Gamma_{HH}/\Gamma_{CC} = 1.926``). Separately, as a software buffer-wiring check, `BathExchangeObservable` (`:entropy_production_rate`) matches the manual species sum ``\dot{Q}_C/T_C + \dot{Q}_H/T_H`` accumulated from the same `st.dq` buffer within ``< 10^{-7}``.
- **`GSDWriter` ``\to`` `ParticleSystem.from_gsd` checkpoint restart (Panel d):** Splitting the ``T_H/T_C = 80`` production trajectory at ``t = 320\,\tau_{\text{WCA}}`` into Stage 1 ``\to`` `twot_stage1.gsd` ``\to`` `ParticleSystem.from_gsd` ``\to`` Stage 2 yields statistically consistent steady-state observables across the checkpoint boundary (``f_{\text{like}}``: ``0.6473 \pm 0.0025`` vs. ``0.6528 \pm 0.0032``, ``\Delta = +0.0055 \pm 0.0040`` [``1.37\sigma``]; ``T_{\text{kin},C}``: ``0.2203 \pm 0.0046`` vs. ``0.2135 \pm 0.0044``, ``\Delta = -0.0068 \pm 0.0063`` [``1.07\sigma``]; ``T_{\text{kin},H}``: ``3.841 \pm 0.023`` vs. ``3.875 \pm 0.020``, ``\Delta = +0.034 \pm 0.030`` [``1.12\sigma``]; ``\dot{S}``: ``132{,}959 \pm 594`` vs. ``131{,}790 \pm 1{,}062``, ``\Delta = -1{,}169 \pm 1{,}217`` [``0.96\sigma``]; ``\langle\phi_{\text{loc}}\rangle_C``: ``0.5591 \pm 0.0006`` vs. ``0.5637 \pm 0.0025``, ``\Delta = +0.0046 \pm 0.0025`` [``1.83\sigma``]).

---

## 4. Quantitative Production Summary

Measured on an **NVIDIA GeForce RTX 3090** (`Float64`, `run.jl` total wall time `484.1 s`: Part A `84.7 s`, Part B `335.5 s`), with 8-block standard errors of the mean.

### Part A — 2D AOUP Persistence Sweep (N = 2,000, φ = 0.58, D_a = 8.0, γ = 1.0, ε_SR = 100, `EulerHeun`)

| ``\tau`` | ``\mathrm{Pe}`` | ``\Delta t`` | ``\sigma_\phi`` | ``\mathrm{BC}`` | ``[q_{10}, q_{90}]`` | ``\dot{s}_{\text{Fodor}}`` | ``\tau \dot{s}_{\text{Fodor}}`` (``k_B``) | ``T_{\text{kin}}^{\text{act}} / T_a`` | Regime |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| 0.001 | 0.13 | ``1.0\times 10^{-4}`` | ``0.0702 \pm 0.0010`` | ``0.351 \pm 0.004`` | ``[0.50, 0.68]`` | ``2.45 \pm 0.44`` | ``2.45 \times 10^{-3}`` | ``0.9552 \pm 0.0002`` | Near-equilibrium |
| 0.003 | 0.22 | ``1.5\times 10^{-4}`` | ``0.0683 \pm 0.0010`` | ``0.343 \pm 0.004`` | ``[0.50, 0.67]`` | ``8.86 \pm 0.43`` | ``2.66 \times 10^{-2}`` | ``0.8958 \pm 0.0005`` | Near-equilibrium |
| 0.010 | 0.40 | ``2.5\times 10^{-4}`` | ``0.0765 \pm 0.0006`` | ``0.347 \pm 0.005`` | ``[0.49, 0.69]`` | ``19.29 \pm 0.70`` | ``1.93 \times 10^{-1}`` | ``0.7915 \pm 0.0011`` | Active fluid |
| 0.050 | 0.89 | ``5.0\times 10^{-4}`` | ``0.0790 \pm 0.0008`` | ``0.349 \pm 0.003`` | ``[0.49, 0.69]`` | **``29.03 \pm 0.72``** | ``1.45 \times 10^{0}`` | ``0.6341 \pm 0.0018`` | EPR rate peak |
| 0.250 | 2.00 | ``1.0\times 10^{-3}`` | ``0.0907 \pm 0.0023`` | ``0.355 \pm 0.004`` | ``[0.48, 0.71]`` | ``27.68 \pm 0.98`` | ``6.92 \times 10^{0}`` | ``0.5084 \pm 0.0024`` | Active fluid |
| 1.500 | 4.90 | ``1.5\times 10^{-3}`` | ``0.1045 \pm 0.0028`` | ``0.404 \pm 0.006`` | ``[0.46, 0.73]`` | ``27.18 \pm 0.64`` | ``4.08 \times 10^{1}`` | ``0.4139 \pm 0.0033`` | Active fluid |
| 10.0 | 12.6 | ``1.5\times 10^{-3}`` | ``0.1374 \pm 0.0010`` | ``0.457 \pm 0.007`` | ``[0.43, 0.79]`` | ``16.95 \pm 0.75`` | ``1.69 \times 10^{2}`` | ``0.3263 \pm 0.0012`` | MIPS onset |
| 40.0 | 25.3 | ``1.5\times 10^{-3}`` | ``0.1990 \pm 0.0003`` | ``0.727 \pm 0.006`` | ``[0.35, 0.87]`` | ``5.94 \pm 0.69`` | ``2.38 \times 10^{2}`` | ``0.1715 \pm 0.0047`` | Bimodal MIPS |
| 120.0 | 43.8 | ``1.5\times 10^{-3}`` | ``0.1914 \pm 0.0003`` | ``0.661 \pm 0.001`` | ``[0.37, 0.86]`` | ``7.37 \pm 0.42`` | ``8.84 \times 10^{2}`` | ``0.2233 \pm 0.0021`` | Bimodal MIPS |
| **200.0** | **56.6** | **``1.5\times 10^{-3}``** | **``0.2083 \pm 0.0007``** | **``0.718 \pm 0.005``** | **``[0.36, 0.88]``** | **``4.84 \pm 0.36``** | **``9.69 \times 10^{2}``** | **``0.1323 \pm 0.0018``** | **Deep MIPS** |

*Small-``\tau`` discretization check (``\tau = 0.001``):* ``\Delta t = 1.0 \times 10^{-4}`` (``\Delta t/\tau = 0.10``) gives ``T_{\text{kin}}^{\text{act}}/T_a = 0.95515 \pm 0.00022``, ``\dot{s}_{\text{Fodor}} = 2.45 \pm 0.44``; ``\Delta t/2 = 5.0 \times 10^{-5}`` (``\Delta t/\tau = 0.05``) gives ``T_{\text{kin}}^{\text{act}}/T_a = 0.95528 \pm 0.00025`` (``\Delta = +0.00013 \pm 0.00033``, ``0.39\sigma``), ``\dot{s}_{\text{Fodor}} = 2.74 \pm 0.56`` (``\Delta = +0.29 \pm 0.72``, ``0.41\sigma``).

### Part B — Two-Temperature Binary 2D WCA Mixture (N = 2,000, φ = 0.52, T_C = 0.05, γ = 20.0, r_c = 2^{1/6} σ, `BAOAB`)

| ``T_H / T_C`` | ``f_{\text{like}}`` | ``f_{\text{like},C}`` | ``\langle\phi_{\text{loc}}\rangle_C`` / ``\langle\phi_{\text{loc}}\rangle_H`` | ``\langle\lvert\psi_6\rvert\rangle_C`` / ``\langle\lvert\psi_6\rvert\rangle_H`` (``\lvert\Psi_6\rvert``) | ``T_{\text{kin},C}`` (``T_C=0.05``) | ``T_{\text{kin},H}`` (``T_H``) | ``\dot{Q}_C`` / ``-\dot{Q}_H`` | ``\dot{S}`` (`BathExchange`) | ``\Gamma_{CC} / \Gamma_{CH} / \Gamma_{HH}`` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1.0 | ``0.5006 \pm 0.0020`` | ``0.5008 \pm 0.0021`` | ``0.4835`` / ``0.4840`` | ``0.382`` / ``0.380`` (``0.020``) | ``0.04956 \pm 0.00025`` | ``0.05036 \pm 0.00027`` (``0.05``) | ``+0.8`` / ``-0.8`` | ``31.8 \pm 0.1`` | 611 / 1,209 / 608 |
| 5.0 | ``0.5401 \pm 0.0006`` | ``0.5633 \pm 0.0008`` | ``0.4902`` / ``0.4833`` | ``0.409`` / ``0.342`` (``0.021``) | ``0.05315 \pm 0.00025`` | ``0.24568 \pm 0.00195`` (``0.25``) | ``144.6`` / ``141.5`` | ``2{,}326 \pm 12`` | 990 / 1,570 / 906 |
| 20.0 | ``0.6044 \pm 0.0008`` | ``0.6396 \pm 0.0008`` | ``0.5117`` / ``0.4807`` | ``0.443`` / ``0.320`` (``0.022``) | ``0.07581 \pm 0.00070`` | ``0.97901 \pm 0.00568`` (``1.00``) | ``1{,}008.1`` / ``1{,}002.0`` | ``19{,}160 \pm 58`` | 1,302 / 1,957 / 1,482 |
| 50.0 | ``0.6393 \pm 0.0024`` | ``0.6796 \pm 0.0022`` | ``0.5434`` / ``0.4800`` | ``0.483`` / ``0.302`` (``0.038``) | ``0.13476 \pm 0.00161`` | ``2.45227 \pm 0.02454`` (``2.50``) | ``3{,}499.1`` / ``3{,}489.1`` | ``68{,}587 \pm 429`` | 1,324 / 2,329 / 2,060 |
| **80.0** | **``0.6500 \pm 0.0026``** | **``0.6918 \pm 0.0026``** | **``0.5614`` / ``0.4795``** | **``0.494`` / ``0.297`` (``0.049``)** | **``0.21690 \pm 0.00272``** | **``3.85822 \pm 0.01363`` (``4.00``)** | **``6{,}702.4`` / ``6{,}691.5``** | **``132{,}375 \pm 766``** | **1,253 / 2,639 / 2,414** |

### Physics Validation Summary (37 / 37 PASS)

Physics validation metrics are tallied separately from software/API regression checks (`verify_check`) and non-gated diagnostics (`report_diagnostic`).

| Physics Validation Metric | Measured (`ParticleDynamics v1.0.0`) | Reference / Target | Status |
|---|---|---|---|
| Free-particle AOUP MSD RMS rel. err. (1-mode / 2-mode `OUSpectrum` / thermal) | `1.85%` / `2.22%` / `1.48%` | ``\le 6.0\%`` (analytical) | PASS |
| Fodor et al. (2016) small-``\tau`` approach (``\tau = 10^{-3}``): ``T_{\text{kin}}^{\text{act}}/T_a``, ``\dot{s}/\dot{s}_{\text{peak}}`` | ``0.9552 \pm 0.0002``, `8.4%` | ``[0.90, 1.02]``, ``< 25\%`` | PASS |
| AOUP small-``\tau`` time-step convergence (``\Delta t`` vs. ``\Delta t/2`` at ``\tau = 10^{-3}``) | ``\Delta(T_{\text{kin}}/T_a) = +0.00013 \pm 0.00033`` (``0.39\sigma``), ``\Delta\dot{s} = +0.29 \pm 0.72`` (``0.41\sigma``) | ``\lvert\Delta(T_{\text{kin}}/T_a)\rvert \le 0.015``, ``z \le 3`` | PASS |
| AOUP non-monotonic EPR rate (``\dot{s}_{\text{peak}}`` at ``\tau=0.05``, drop ``\dot{s}_{\text{MIPS}}/\dot{s}_{\text{peak}}``) | ``29.03 \pm 0.72``, `16.7%` (``6.0\times`` drop) | ``> 10``, ``[2\%, 50\%]`` | PASS |
| AOUP MIPS bimodality (``\tau = 200`` vs. ``\tau = 0.05``): ``\mathrm{BC}``, ``\sigma_\phi``, ``q_{90}-q_{10}``, ``T_{\text{kin}}^{\text{act}}/T_a`` | ``\mathrm{BC}=0.718`` vs. ``0.349``, ``\sigma_\phi=0.208``, gap ``0.521``, ``0.132 \pm 0.002`` | ``\mathrm{BC} > 5/9``, ``\sigma_\phi > 0.17``, gap ``> 0.40``, ``< 0.30`` | PASS |
| Weber, Weber & Frey (2016) WCA equilibrium fluid control (``T_H/T_C = 1``): ``f_{\text{like}}`` exchangeability, ``\lvert\Psi_6\rvert``, ``T_{\text{kin},C/H}`` | ``0.50059 \pm 0.00202`` (``\Delta=+0.00084``, ``0.42\sigma``), ``\lvert\Psi_6\rvert=0.0195 \pm 0.0013``, ``0.04956`` / ``0.05036`` | ``0.49975`` (``z \le 3``), ``\lvert\Psi_6\rvert < 0.25``, ``0.050 \pm 0.004`` | PASS |
| Weber, Weber & Frey (2016) WCA demixing (``T_H/T_C = 80``): ``f_{\text{like}}``, ``f_{\text{like},C}`` | ``0.6500 \pm 0.0026``, ``0.6918 \pm 0.0026`` | ``\ge 0.65``, ``\ge 0.69`` | PASS |
| Weber, Weber & Frey (2016) cold compression & hexatic ordering above fluid baseline: ``\Delta\phi_{C-H}``, ``\phi_C(\text{hi})-\phi_C(\text{eq})``, ``\Delta\lvert\psi_6\rvert_{C-H}``, ``\lvert\psi_6\rvert_C(\text{hi})-\lvert\psi_6\rvert_C(\text{eq})`` | ``+0.0819 \pm 0.0020`` (``41.4\sigma``), ``+0.0779 \pm 0.0019`` (``40.8\sigma``), ``+0.1972 \pm 0.0038`` (``51.9\sigma``), ``+0.1120 \pm 0.0041`` (``27.5\sigma``) | ``> 0.08``, ``> 0.05``, ``> 0.15``, ``> 0.08`` | PASS |
| Two-temperature thermodynamics: ``T_{\text{kin},C}/T_C > 1``, ``T_{\text{kin},H}/T_H < 1``, heat balance ``\lvert\dot{Q}_C+\dot{Q}_H\rvert/\lvert\dot{Q}_C\rvert``, ``\dot{S} > 0`` | ``4.338 \pm 0.054``, ``0.9646 \pm 0.0034``, `0.163%`, ``132{,}375 \pm 766`` | ``[1.5, 6.0]``, ``[0.80, 0.99]``, ``\le 3\%``, ``> 1000`` | PASS |
| `CollisionObservable` equilibrium symmetry (``\Gamma_{CH}/\Gamma_{\text{tot}}``) & demixing C–H suppression | ``0.4980 \pm 0.0027`` (``0.75\sigma`` vs. ``0.50``) ``\to`` ``0.4184 \pm 0.0022`` (``\Gamma_{HH}/\Gamma_{CC} = 1.926``) | ``[0.46, 0.54]`` at eq, ``[0.10, 0.42]`` at ``T_H/T_C=80`` | PASS |
| Stage 2 vs. Stage 1 steady-state continuity across GSD restart (``\Delta f_{\text{like}}``, ``\Delta T_{\text{kin},C}``, ``\Delta T_{\text{kin},H}``, ``\Delta\dot{S}``) | ``+0.0055 \pm 0.0040`` (``1.37\sigma``), ``-3.1\%`` (``1.07\sigma``), ``+0.9\%`` (``1.12\sigma``), ``-0.9\%`` (``0.96\sigma``) | ``\le 0.04``, ``\le 8\% / 5\%``, ``\le 6\%`` | PASS |

### Software & API Regression Checks (6 / 6 `CHECK_OK`)

The following `verify_check` entries test internal API wiring and serialization fidelity rather than independent physical laws:

| API Regression Check | Measured | Criterion | Status |
|---|---|---|---|
| `BathExchangeObservable` `st.dq` buffer wiring (`Sdot_obs` vs. manual `Qc/TC + Qh/TH` from same `st.dq` buffer) | ``0.00 \times 10^{0}`` (all 5 ratios) | ``< 10^{-7}`` | CHECK_OK |
| `GSDWriter` ``\to`` `ParticleSystem.from_gsd` handoff (``\max\lvert\Delta\mathbf{r}\rvert``, ``\max\lvert\Delta\mathbf{v}\rvert``, `box`, `tid`, `step`) | ``1.30 \times 10^{-6}``, ``2.41 \times 10^{-7}``, ``6.29 \times 10^{-7}``, `0` / `0` (`160,000`) | ``< 10^{-5}`` (`Float32` GSD), `0` mismatches | CHECK_OK |

---

## 5. Running the Tutorial

```bash
# Quick GPU smoke verification (N=400 AOUP + N=400 Two-T WCA, < 60 s warm compute on RTX 3090)
TUTORIAL_FAST=1 julia --project tutorials/T11_active_matter_twot/run.jl
TUTORIAL_FAST=1 julia --project tutorials/T11_active_matter_twot/analyze.jl

# Full production validation (N=2000 AOUP 10-point tau sweep + dt/2 check + N=2000 Two-T WCA + GSD restart)
julia --project tutorials/T11_active_matter_twot/run.jl
julia --project tutorials/T11_active_matter_twot/analyze.jl

# Regenerate 300-DPI documentation figures
python3 tutorials/T11_active_matter_twot/plot.py
```

---

## References

1. É. Fodor, C. Nardini, M. E. Cates, J. Tailleur, P. Visco & F. van Wijland, *"How Far from Equilibrium Is Active Matter?,"* *Phys. Rev. Lett.* **117**, 038103 (2016).
2. J. Tailleur & M. E. Cates, *"Statistical Mechanics of Interacting Run-and-Tumble Bacteria,"* *Phys. Rev. Lett.* **100**, 218103 (2008).
3. Y. Fily & M. C. Marchetti, *"Athermal Phase Separation of Self-Propelled Particles with No Alignment,"* *Phys. Rev. Lett.* **108**, 235702 (2012).
4. M. E. Cates & J. Tailleur, *"Motility-Induced Phase Separation,"* *Annu. Rev. Condens. Matter Phys.* **6**, 219–244 (2015).
5. D. Martin, J. O'Byrne, M. E. Cates, É. Fodor, C. Nardini, J. Tailleur & F. van Wijland, *"Statistical mechanics of active Ornstein-Uhlenbeck particles,"* *Phys. Rev. E* **103**, 032607 (2021).
6. S. N. Weber, C. A. Weber & E. Frey, *"Binary Mixtures of Particles with Different Diffusivities Demix,"* *Phys. Rev. Lett.* **116**, 058301 (2016).
7. A. Y. Grosberg & J.-F. Joanny, *"Nonequilibrium statistical mechanics of mixtures of particles in contact with different thermostats,"* *Phys. Rev. E* **92**, 032118 (2015).
8. E. Ilker & J.-F. Joanny, *"Phase separation and nucleation in mixtures of particles with different temperatures,"* *Phys. Rev. Research* **2**, 023200 (2020).
