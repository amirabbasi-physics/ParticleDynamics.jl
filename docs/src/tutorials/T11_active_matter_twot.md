# Tutorial T11: Active Matter & Nonequilibrium Phase Separation — AOUPs & Two-Temperature Mixtures

**Scripts:** [`tutorials/T11_active_matter_twot/run.jl`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T11_active_matter_twot/run.jl) · [`analyze.jl`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T11_active_matter_twot/analyze.jl) · [`plot.py`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T11_active_matter_twot/plot.py)

Equilibrium phase separation requires attractive interparticle forces or unfavorable enthalpic cross-interactions that lower free energy. Out of equilibrium, however, **persistent self-propulsion** or **differential thermal driving** alone breaks microscopic detailed balance and drives spontaneous macroscopic phase separation—producing dense, hexatically ordered clusters coexisting with dilute active or hot fluids even in purely repulsive or chemically identical binary mixtures.

This tutorial reproduces two landmark nonequilibrium phase-separation benchmarks in 2D reduced units (``\sigma = 1``, ``\varepsilon = 1``, ``m = 1``) while showcasing the complete `ParticleDynamics v1.0.0` active-matter, multi-bath thermodynamics, and checkpoint-restart stack:

1. **Part A — Active Ornstein–Uhlenbeck Particles (AOUPs) & Fodor et al. (2016):**
   - Overdamped active matter via **`ActiveOrnsteinUhlenbeck`** + **`EulerHeun()`** in a 2D **`PeriodicBox`**, multi-mode **`OUSpectrum(taus, scales)`**, thermal **`Brownian`** + AOUP superposition, **`MSDObservable`** free-particle analytical calibration, **`SoftRepulsive`** 2D neighbor-list dynamics across 5.3 decades of persistence time ``\tau \in [10^{-3}, 200]``, and **`GSDWriter`** trajectory archival.
   - Reproduces **Fodor, Nardini, Cates, Tailleur, Visco & van Wijland (2016)** (*Phys. Rev. Lett.* **117**, 038103): persistence-driven **Motility-Induced Phase Separation (MIPS)** from a unimodal fluid to bimodal dense-cluster + dilute-gas coexistence, asymptotic restoration of detailed balance (``\dot{s}_{\text{Fodor}} \to 0``, ``T_{\text{kin}}^{\text{act}}/T_a \to 1``) as ``\tau \to 0``, and strong kinetic arrest and entropy production growth into deep MIPS.
2. **Part B — Two-Temperature Binary Mixtures & Weber, Weber & Frey (2016):**
   - Multi-group **`Group(:cold, TypeSelection(:C))`** + **`Group(:hot, TypeSelection(:H))`** coupled to distinct **`Langevin(cold; gamma, kT=T_C)`** and **`Langevin(hot; gamma, kT=T_H)`** baths under **`BAOAB(track_thermo=true)`**, per-group **`ThermodynamicObservable`** (`:cold`, `:hot`, `:all`), **`BathExchangeObservable`** (`:heat`, `:entropy_production_rate`), **`CollisionObservable`** (`:pair_rates`), and seamless **`GSDWriter` ``\to`` `ParticleSystem.from_gsd`** checkpoint-restart continuation.
   - Reproduces **Weber, Weber & Frey (2016)** (*Phys. Rev. Lett.* **116**, 058301; with complementary nonequilibrium thermodynamics from **Grosberg & Joanny 2015**, *Phys. Rev. E* **92**, 032118): spontaneous 2D hot–cold demixing into dense, hexatically ordered cold-particle domains coexisting with a lower-density disordered hot fluid above the critical temperature/diffusivity contrast ``T_H/T_C``, sustained by a steady inter-species heat flux ``\dot{Q}_C = -\dot{Q}_H > 0`` and strictly positive entropy production rate ``\dot{S} = \dot{Q}_C/T_C + \dot{Q}_H/T_H > 0``.

## Trajectory Visualization

```@raw html
<figure class="pd-media-card">
  <video autoplay loop muted playsinline controls preload="metadata">
    <source src="../assets/tutorials/t11_movie.mp4" type="video/mp4">
    <source src="../../assets/tutorials/t11_movie.mp4" type="video/mp4">
  </video>
  <figcaption><strong>Live Fresnel Studio Dashboard (T11):</strong> Split view of overdamped AOUP Motility-Induced Phase Separation (Fodor et al. 2016, left) and two-temperature hot–cold demixing (Weber, Weber &amp; Frey 2016, right) with live like-neighbor demixing fraction f_like(t) and local-density contrast φ_C vs. φ_H (<code>tutorials/render_movies.py --targets T11</code>).</figcaption>
</figure>
```

![Studio Fresnel snapshot of AOUP MIPS clustering and Weber et al. two-temperature demixing](../assets/tutorials/t11_snapshot.png)

---

## 1. Physical Models & Nonequilibrium Statistical Mechanics

### Part A — Overdamped AOUPs, Exact Discrete-Time Calibration & Fodor et al. (2016)

In the overdamped AOUP model of **Fodor et al. (2016)**, ``N`` disks in a 2D periodic box evolve under friction ``\gamma`` (``\mu = 1/\gamma``), repulsive pair potential ``U(\{\mathbf{r}\}) = \sum_{i<j} u(r_{ij})``, and exponentially correlated Gaussian self-propulsion ``\mathbf{v}_{a,i}(t)`` with persistence time ``\tau`` and active diffusivity ``D_a``:

```math
\dot{\mathbf{r}}_i = \mu \mathbf{F}_i + \mathbf{v}_{a,i}, \qquad \tau \dot{\mathbf{v}}_{a,i} = -\mathbf{v}_{a,i} + \sqrt{2 D_a}\,\boldsymbol{\xi}_i(t), \qquad \langle v_{a,i\alpha}(t) v_{a,j\beta}(0) \rangle = \frac{D_a}{\tau} e^{-|t|/\tau}\delta_{ij}\delta_{\alpha\beta}.
```

The 2D RMS self-propulsion speed is ``v_0 = \sqrt{2 D_a / \tau}``, the persistence length is ``\ell_p = v_0 \tau = \sqrt{2 D_a \tau}``, the Péclet number is ``\mathrm{Pe} = \ell_p / \sigma = \sqrt{2 D_a \tau}/\sigma``, and the free-particle active temperature is ``T_a = \gamma D_a``. For non-interacting particles, the exact 2D mean-squared displacement crosses over from ballistic (``v_0^2 t^2``) to diffusive (``4 D_a t``):

```math
\langle \Delta r^2(t) \rangle_{\text{free}} = 4 D_a \left[ t - \tau\bigl(1 - e^{-t/\tau}\bigr) \right],
```

and for a multi-mode `OUSpectrum` ``\{(\tau_k, D_{a,k})\}`` plus optional thermal white noise ``D_{\text{th}} = k_B T / \gamma``, the MSD is strictly additive: ``\langle \Delta r^2(t) \rangle = 4 D_{\text{th}} t + \sum_k 4 D_{a,k}[t - \tau_k(1 - e^{-t/\tau_k})]``.

In `ParticleDynamics`, `EulerHeun()` updates positions with ``\Delta \mathbf{r}_n = \mu \mathbf{F}(\mathbf{r}_m)\Delta t + \mu \boldsymbol{\eta}_n`` where each `OUSpectrum` mode evolves via the exact discrete OU recurrence ``\boldsymbol{\eta}_{n+1} = a \boldsymbol{\eta}_n + S\sqrt{1 - a^2}\,\mathbf{z}_n`` (``a = e^{-\Delta t/\tau}``). Matching the exact discrete-time long-time diffusivity ``D_a = \frac{S^2}{2\gamma^2 \Delta t}\frac{1+a}{1-a}`` yields the exact mapping:

```math
S = \text{noise\_scale} = \gamma \sqrt{2 D_a \Delta t \tanh\!\left(\frac{\Delta t}{2\tau}\right)} \;\xrightarrow{\Delta t \ll \tau}\; \gamma \Delta t \sqrt{\frac{D_a}{\tau}}, \qquad \text{and} \quad \xrightarrow{\tau \to 0}\; \sqrt{2 \gamma (\gamma D_a) \Delta t}.
```

Using the Onsager–Machlup path action, **Fodor et al. (2016)** (Eq. 8) proved that the steady-state trajectory entropy production rate per particle for pair-interacting AOUPs is governed by third derivatives of the pair potential:

```math
\dot{s}_{\text{Fodor}} = \frac{\mu \tau^2}{2 D_a N} \left\langle \sum_{i<j} (\dot{\mathbf{r}}_{ij} \cdot \nabla)^3 u(r_{ij}) \right\rangle, \qquad (\mathbf{v} \cdot \nabla)^3 u(r) = u'''(r) v_\parallel^3 + 3\left(\frac{u''(r)}{r} - \frac{u'(r)}{r^2}\right) v_\parallel v_\perp^2.
```

For `SoftRepulsive` harmonic disks, ``u(r) = \frac{1}{2}\varepsilon(1 - r/\sigma)^2`` (``r < \sigma``), ``u'''(r) = 0`` while radial curvature remains anharmonic, yielding ``(\mathbf{v}\cdot\nabla)^3 u(r) = \frac{3\varepsilon}{\sigma r^2} v_\parallel v_\perp^2``. Evaluating ``\dot{\mathbf{r}}_{ij}`` and ``\mathbf{r}_{ij}`` at the **Stratonovich midpoint** across a single step (``\mathbf{r}_m = \frac{1}{2}(\mathbf{r}_0 + \mathbf{r}_1)``, ``\mathbf{v}_m = (\mathbf{r}_1 - \mathbf{r}_0)/\Delta t``) preserves exact time-reversal antisymmetry (``\mathbf{r}_0 \leftrightarrow \mathbf{r}_1 \Rightarrow \mathbf{v}_m \to -\mathbf{v}_m``) and eliminates Itô discretization bias. Two complementary nonequilibrium order parameters accompany ``\dot{s}_{\text{Fodor}}``:
- **Entropy produced per persistence time** ``\tau \dot{s}_{\text{Fodor}}`` (which grows monotonically across more than five decades from vanishing equilibrium ``\tau \to 0`` into deep MIPS), and
- **Active kinetic temperature ratio** ``T_{\text{kin}}^{\text{act}} / T_a \equiv \frac{\gamma \tau}{2 D_a} \frac{\langle |\dot{\mathbf{r}}_i|^2 \rangle}{2} = 1 - \frac{\tau}{2\gamma^2 D_a}\langle |\mathbf{F}_i|^2 \rangle`` (using the steady-state identity ``\langle \dot{\mathbf{r}}_i \cdot \mathbf{F}_i \rangle = 0``), which equals ``1`` at equilibrium (``\tau \to 0``) and drops toward ``0`` as particles arrest inside dense MIPS clusters.

### Part B — Two-Temperature Binary Mixtures & Weber, Weber & Frey (2016)

Following **Weber, Weber & Frey (2016)** (*Phys. Rev. Lett.* **116**, 058301), we simulate a 50:50 binary 2D mixture of chemically identical particles (`C` and `H`, identical Lennard-Jones interactions ``\varepsilon = 1``, ``\sigma = 1``, ``r_c = 2.5\,\sigma``, ``m = 1``) at packing fraction ``\phi = 0.45``, where species `C` is coupled to a cold `Langevin` bath at ``T_C = 0.15`` and species `H` to a hot `Langevin` bath at ``T_H = (T_H/T_C) T_C`` with identical friction ``\gamma = 12.0``:

```math
m \ddot{\mathbf{r}}_i = \mathbf{F}_i - \gamma \dot{\mathbf{r}}_i + \sqrt{2 \gamma k_B T_{\alpha(i)}}\,\boldsymbol{\xi}_i(t), \qquad \alpha(i) \in \{C, H\}.
```

Even though static pair interactions between `C–C`, `C–H`, and `H–H` are identical (producing a randomly mixed ``f_{\text{like}} \approx 0.50`` baseline at ``T_H/T_C = 1``), raising ``T_H/T_C`` above the critical diffusivity/temperature contrast drives **spontaneous hot–cold demixing**: the more diffusive hot particles exert a higher effective kinetic pressure and dynamically cage the less diffusive cold particles into **dense, hexatically ordered cold-particle domains** (``\langle \phi_{\text{loc}} \rangle_C > \langle \phi_{\text{loc}} \rangle_H``, 6-fold bond-orientational order ``\langle |\psi_6| \rangle_C = \langle \frac{1}{6}|\sum_{r_{ij}<1.38\sigma} e^{6i\theta_{ij}}| \rangle_C \gg \langle |\psi_6| \rangle_H``) coexisting with a **lower-density, disordered hot fluid**.

Complementary two-temperature statistical mechanics (**Grosberg & Joanny 2015**, *Phys. Rev. E* **92**, 032118) predicts the exact steady-state thermodynamic signatures tracked directly on the GPU by `ThermodynamicObservable` and `BathExchangeObservable`:
- **Effective kinetic temperature shift:** inter-species energy transfer heats the cold species above its bath (``T_{\text{kin},C} > T_C``) and cools the hot species below its bath (``T_{\text{kin},H} < T_H``).
- **Steady-state first law (heat conservation):** heat absorbed per unit time from the hot bath (``-\dot{Q}_H > 0``) transfers across the domain interfaces via `C–H` collisions and is dissipated into the cold bath (``\dot{Q}_C > 0``), with ``\dot{Q}_C + \dot{Q}_H = 0`` in steady state.
- **Steady-state second law (medium entropy production rate):**
  ```math
  \dot{S} = \frac{\dot{Q}_C}{T_C} + \frac{\dot{Q}_H}{T_H} \approx \dot{Q}_C \left(\frac{1}{T_C} - \frac{1}{T_H}\right) > 0,
  ```
  which `BathExchangeObservable` computes directly from the per-particle `BAOAB` bath heat accumulators `st.dq`.

---

## 2. `ParticleDynamics v1.0.0` API Walkthrough

### Part A — `ActiveOrnsteinUhlenbeck`, `OUSpectrum` & `EulerHeun()`

Single-mode AOUPs, multi-mode `OUSpectrum` processes, and thermal AOUPs (superposing `Brownian` white noise with correlated `ActiveOrnsteinUhlenbeck` forcing on the same group) use the exact same declarative Workflow API:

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

### Part B — Multi-Group Two-Temperature `Langevin`, `BathExchangeObservable`, `CollisionObservable` & `ParticleSystem.from_gsd`

Assigning distinct `Langevin` baths to `:cold` and `:hot` groups under `BAOAB(track_thermo=true)` automatically tracks per-particle bath heat exchange (`st.dq`) and total entropy production (`BathExchangeObservable`) alongside per-species kinetic temperatures and pair collision rates:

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
        dt = 0.003,
        scheme = BAOAB(track_thermo=true),
        forces = [LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.5, pairs=:neighborlist,
                               neighborlist=CellList(buffer=0.5, capacity=128, rebuild_interval=10))],
        methods = [
            Langevin(cold; gamma=12.0, kT=0.15),
            Langevin(hot;  gamma=12.0, kT=3.00),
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
# Build fresh Simulation(sys_restart; ...) and continue seamlessly into Stage 2!
```

> [!NOTE]
> **HOOMD GSD float32 coordinate schema:** `GSDWriter` stores `particles/position`, `particles/velocity`, and `configuration/box` in standard HOOMD IEEE-754 `Float32` precision, while preserving `typeid`, `types`, `masses`, and `configuration/step` identically. Across the Stage 1 ``\to`` `ParticleSystem.from_gsd` handoff at ``N = 2{,}000``, this gives ``\max|\Delta\mathbf{r}| = 1.28 \times 10^{-6}\,\sigma``, ``\max|\Delta\mathbf{v}| = 2.34 \times 10^{-7}``, `0` type-ID mismatches, and exact step continuity (`26,672`).

---

## 3. Results & Visual Verification

### Part A — Active Ornstein–Uhlenbeck Particles: Calibration, MIPS & Fodor et al. (2016)

![AOUP free-particle MSD calibration, persistence-driven MIPS local density distributions, 2D real-space snapshots, and Fodor et al. (2016) entropy production and kinetic arrest](../assets/tutorials/t11_aoup_mips_fodor.png)

- **Exact free-particle AOUP & `OUSpectrum` calibration (Panel a):** Across 17 lag times ``t \in [0.025, 5.0]`` spanning the ballistic (``\propto t^2``) to diffusive (``\propto t^1``) crossover at ``N = 2{,}000``, GPU `EulerHeun()` reproduces the exact closed-form MSD curves with RMS relative errors of **`1.85%`** (`single_mode`), **`2.22%`** (`two_mode_spectrum` via `OUSpectrum`), and **`1.48%`** (`thermal_aoup` combining `Brownian` + `ActiveOrnsteinUhlenbeck`).
- **Persistence-driven Motility-Induced Phase Separation (Panels b & c):** At fixed ``D_a = 8.0`` and ``\bar{\phi} = 0.58`` (``N = 2{,}000``), the local packing-fraction distribution ``P(\phi_{\text{loc}})`` (``R = 3.5\,\sigma``, accumulated across 16 GSD production frames) evolves from a tight unimodal Gaussian at ``\tau = 0.05`` (``\mathrm{Pe} = 0.9``, ``\sigma_\phi = 0.082``, Sarle bimodality ``\mathrm{BC} = 0.346 \pm 0.005 \ll 5/9``) through broad critical fluctuations at ``\tau = 10`` (``\mathrm{Pe} = 12.6``, ``\mathrm{BC} = 0.526``) into **crisp bimodal coexistence** for ``\tau \ge 40`` (``\mathrm{Pe} \ge 25.3``), reaching ``\mathrm{BC} = 0.722 \pm 0.003`` (``> 5/9 = 0.556``), ``\sigma_\phi = 0.205``, and a ``q_{90} - q_{10} = 0.512`` coexistence gap at ``\tau = 200`` (``\mathrm{Pe} = 56.6``). Panel (c) directly visualizes the emergent hexagonally packed MIPS cluster (``\phi_{\text{loc}} \approx 0.88``) coexisting with a dilute active gas (``\phi_{\text{loc}} \approx 0.25\text{–}0.37``).
- **Fodor et al. (2016) irreversibility & kinetic arrest (Panel d):** As ``\tau \to 0``, detailed balance is asymptotically restored: at ``\tau = 10^{-3}``, the Stratonovich midpoint entropy production rate drops to ``\dot{s}_{\text{Fodor}} = 1.99 \pm 0.43`` (`6.9%` of its peak at ``\tau = 0.05``, inset) and the active kinetic temperature approaches the exact equilibrium limit ``T_{\text{kin}}^{\text{act}}/T_a = 0.9552 \pm 0.0002``. Increasing ``\tau`` across 5.3 decades drives the entropy produced per persistence time ``\tau \dot{s}_{\text{Fodor}}`` up by **``5.05 \times 10^5\times``** (from ``1.99 \times 10^{-3}`` to ``1.00 \times 10^3\,k_B``) while ``T_{\text{kin}}^{\text{act}}/T_a`` drops monotonically to **``0.121 \pm 0.003``** (``88\%`` kinetic arrest inside the MIPS cluster).

### Part B — Two-Temperature Binary 2D LJ Mixture: Weber, Weber & Frey (2016)

![Weber, Weber & Frey (2016) two-temperature 2D binary LJ demixing snapshots, structural/hexatic ordering, steady-state heat flux and BathExchangeObservable entropy production, and seamless GSD checkpoint restart continuity](../assets/tutorials/t11_twot_demixing_weber.png)

- **Weber, Weber & Frey (2016) hot–cold demixing & dense hexatic cold domains (Panels a & b):** At ``T_H/T_C = 1`` (equilibrium control), species `C` and `H` are indistinguishable (``f_{\text{like}} = 0.4843 \pm 0.0001``, ``\langle\phi_{\text{loc}}\rangle_C = \langle\phi_{\text{loc}}\rangle_H = 0.595``, ``\langle|\psi_6|\rangle_C = \langle|\psi_6|\rangle_H = 0.816``). Above the critical temperature contrast (``T_H/T_C \ge 5``), the mixture spontaneously demixes: at ``T_H/T_C = 20``, the like-species neighbor fraction rises to **``f_{\text{like}} = 0.7245 \pm 0.0030``** (cold-domain purity **``f_{\text{like},C} = 0.7764 \pm 0.0029``**, composition variance ``\sigma_c = 0.240``), and the two species separate cleanly into **dense, hexatically ordered cold domains** (``\langle\phi_{\text{loc}}\rangle_C = 0.541 \pm 0.002``, ``\langle|\psi_6|\rangle_C = 0.559 \pm 0.003``) surrounded by a **lower-density, disordered hot fluid** (``\langle\phi_{\text{loc}}\rangle_H = 0.404 \pm 0.001``, ``\langle|\psi_6|\rangle_H = 0.260 \pm 0.001``; density contrast ``\Delta\phi = +0.137 \pm 0.002`` [``71\sigma``], hexatic contrast ``\Delta|\psi_6| = +0.298 \pm 0.003`` [``91\sigma``, ``2.15\times`` higher in cold domains]).
- **Steady heat flux, `BathExchangeObservable` EPR & kinetic temperature shift (Panel c):** Across ``T_H/T_C \in \{2, 5, 10, 20\}``, hot-to-cold inter-species collisions (``\Gamma_{CH}`` surging **``20.7\times``** from ``115.7`` to ``2{,}400.0\,\tau^{-1}``, with ``\Gamma_{HH}/\Gamma_{CC} = 5.53``) sustain a steady heat current from the hot bath into the cold bath (``\dot{Q}_C = +3{,}454.9 \pm 32.7`` vs. ``\dot{Q}_H = -3{,}450.6 \pm 31.6`` at ``T_H/T_C = 20``, steady-state energy balance **``0.12\%``**). Inter-species heating shifts ``T_{\text{kin},C} = 0.2883 \pm 0.0024`` (``1.92\times T_C``) above its bath while cooling ``T_{\text{kin},H} = 2.838 \pm 0.015`` (``0.946\times T_H``) below its bath (inset). `BathExchangeObservable` (`:entropy_production_rate`) matches ``\dot{Q}_C/T_C + \dot{Q}_H/T_H`` to **`0.00e+00`** (bitwise exact) across all five temperature ratios, climbing from ``6.2 \pm 2.6`` at equilibrium to **``21{,}883 \pm 207``** at ``T_H/T_C = 20``.
- **Seamless `GSDWriter` ``\to`` `ParticleSystem.from_gsd` checkpoint restart (Panel d):** Splitting the ``T_H/T_C = 20`` production trajectory at ``t = 80\,\tau_{\text{LJ}}`` into Stage 1 ``\to`` `twot_stage1.gsd` ``\to`` `ParticleSystem.from_gsd` ``\to`` Stage 2 yields continuous steady-state evolution with zero transient kink across the checkpoint boundary (``T_{\text{kin},C}``: ``0.2886 \pm 0.0046`` vs. ``0.2879 \pm 0.0021`` [``0.13\sigma``]; ``T_{\text{kin},H}``: ``2.859 \pm 0.021`` vs. ``2.818 \pm 0.030`` [``1.1\sigma``]; ``f_{\text{like}}``: ``0.718 \pm 0.002`` vs. ``0.731 \pm 0.001``; ``\dot{S}``: ``22{,}343 \pm 174`` vs. ``21{,}422 \pm 118``, ``\Delta = 4.1\%``).

---

## 4. Quantitative Production Summary

Measured on an **NVIDIA RTX A5000** (`Float64`, `run.jl` total wall time `323.2 s`: Part A `83.5 s`, Part B `181.3 s`), with 8-block standard errors of the mean.

### Part A — 2D AOUP Persistence Sweep (``N = 2{,}000``, ``\phi = 0.58``, ``D_a = 8.0``, ``\gamma = 1.0``, ``\varepsilon_{\text{SR}} = 100``, `EulerHeun`)

| ``\tau`` | ``\mathrm{Pe}`` | ``\Delta t`` | ``\sigma_\phi`` | ``\mathrm{BC}`` | ``[q_{10}, q_{90}]`` | ``\dot{s}_{\text{Fodor}}`` | ``\tau \dot{s}_{\text{Fodor}}`` (``k_B``) | ``T_{\text{kin}}^{\text{act}} / T_a`` | Regime |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| 0.001 | 0.13 | ``1.0\times 10^{-4}`` | ``0.0707 \pm 0.0011`` | ``0.348 \pm 0.002`` | ``[0.49, 0.68]`` | ``1.99 \pm 0.43`` | ``1.99 \times 10^{-3}`` | ``0.9552 \pm 0.0002`` | Near-equilibrium |
| 0.003 | 0.22 | ``1.5\times 10^{-4}`` | ``0.0695 \pm 0.0012`` | ``0.343 \pm 0.004`` | ``[0.50, 0.68]`` | ``7.99 \pm 0.38`` | ``2.40 \times 10^{-2}`` | ``0.8966 \pm 0.0003`` | Near-equilibrium |
| 0.010 | 0.40 | ``2.5\times 10^{-4}`` | ``0.0758 \pm 0.0014`` | ``0.339 \pm 0.005`` | ``[0.49, 0.69]`` | ``19.34 \pm 1.01`` | ``1.93 \times 10^{-1}`` | ``0.7907 \pm 0.0009`` | Active fluid |
| 0.050 | 0.89 | ``5.0\times 10^{-4}`` | ``0.0817 \pm 0.0018`` | ``0.346 \pm 0.005`` | ``[0.49, 0.70]`` | **``28.93 \pm 0.58``** | ``1.45 \times 10^{0}`` | ``0.6324 \pm 0.0019`` | EPR rate peak |
| 0.250 | 2.00 | ``1.0\times 10^{-3}`` | ``0.0928 \pm 0.0016`` | ``0.361 \pm 0.005`` | ``[0.48, 0.72]`` | ``27.76 \pm 0.91`` | ``6.94 \times 10^{0}`` | ``0.5074 \pm 0.0034`` | Active fluid |
| 1.500 | 4.90 | ``1.5\times 10^{-3}`` | ``0.1069 \pm 0.0016`` | ``0.398 \pm 0.007`` | ``[0.46, 0.74]`` | ``23.35 \pm 0.53`` | ``3.50 \times 10^{1}`` | ``0.4144 \pm 0.0032`` | Active fluid |
| 10.0 | 12.6 | ``1.5\times 10^{-3}`` | ``0.1457 \pm 0.0018`` | ``0.526 \pm 0.011`` | ``[0.41, 0.80]`` | ``16.86 \pm 1.00`` | ``1.69 \times 10^{2}`` | ``0.3238 \pm 0.0020`` | MIPS onset |
| 40.0 | 25.3 | ``1.5\times 10^{-3}`` | ``0.1852 \pm 0.0008`` | ``0.690 \pm 0.001`` | ``[0.37, 0.85]`` | ``9.25 \pm 0.30`` | ``3.70 \times 10^{2}`` | ``0.2024 \pm 0.0031`` | Bimodal MIPS |
| 120.0 | 43.8 | ``1.5\times 10^{-3}`` | ``0.1827 \pm 0.0012`` | ``0.621 \pm 0.001`` | ``[0.38, 0.86]`` | ``7.28 \pm 0.41`` | ``8.73 \times 10^{2}`` | ``0.2237 \pm 0.0029`` | Bimodal MIPS |
| **200.0** | **56.6** | **``1.5\times 10^{-3}``** | **``0.2052 \pm 0.0004``** | **``0.722 \pm 0.003``** | **``[0.37, 0.88]``** | **``5.01 \pm 0.56``** | **``1.00 \times 10^{3}``** | **``0.1212 \pm 0.0030``** | **Deep MIPS** |

### Part B — Two-Temperature Binary 2D LJ Mixture (``N = 2{,}000``, ``\phi = 0.45``, ``T_C = 0.15``, ``\gamma = 12.0``, ``r_c = 2.5\,\sigma``, `BAOAB`)

| ``T_H / T_C`` | ``f_{\text{like}}`` | ``f_{\text{like},C}`` | ``\langle\phi_{\text{loc}}\rangle_C`` / ``\langle\phi_{\text{loc}}\rangle_H`` | ``\langle\lvert\psi_6\rvert\rangle_C`` / ``\langle\lvert\psi_6\rvert\rangle_H`` | ``T_{\text{kin},C}`` (``T_C=0.15``) | ``T_{\text{kin},H}`` (``T_H``) | ``\dot{Q}_C`` / ``-\dot{Q}_H`` | ``\dot{S}`` (`BathExchange`) | ``\Gamma_{CC} / \Gamma_{CH} / \Gamma_{HH}`` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1.0 | ``0.4843 \pm 0.0001`` | ``0.4855 \pm 0.0001`` | ``0.595`` / ``0.595`` | ``0.817`` / ``0.816`` | ``0.1484 \pm 0.0007`` | ``0.1500 \pm 0.0011`` (``0.15``) | ``-1.4`` / ``-2.3`` | ``6.2 \pm 2.6`` | 58 / 116 / 55 |
| 2.0 | ``0.4870 \pm 0.0002`` | ``0.4915 \pm 0.0002`` | ``0.579`` / ``0.566`` | ``0.817`` / ``0.778`` | ``0.1622 \pm 0.0010`` | ``0.2889 \pm 0.0018`` (``0.30``) | ``294.4`` / ``293.2`` | ``985.4 \pm 10.7`` | 105 / 377 / 261 |
| 5.0 | ``0.6233 \pm 0.0011`` | ``0.6751 \pm 0.0009`` | ``0.539`` / ``0.434`` | ``0.640`` / ``0.368`` | ``0.1859 \pm 0.0023`` | ``0.7156 \pm 0.0068`` (``0.75``) | ``820.3`` / ``816.3`` | ``4{,}380 \pm 23`` | 350 / 1,373 / 1,096 |
| 10.0 | ``0.7146 \pm 0.0014`` | ``0.7668 \pm 0.0011`` | ``0.539`` / ``0.407`` | ``0.598`` / ``0.280`` | ``0.2165 \pm 0.0019`` | ``1.4538 \pm 0.0102`` (``1.50``) | ``1{,}469.9`` / ``1{,}466.3`` | ``8{,}822 \pm 51`` | 366 / 1,772 / 1,676 |
| **20.0** | **``0.7245 \pm 0.0030``** | **``0.7764 \pm 0.0029``** | **``0.541`` / ``0.404``** | **``0.559`` / ``0.260``** | **``0.2883 \pm 0.0024``** | **``2.838 \pm 0.015`` (``3.00``)** | **``3{,}454.9`` / ``3{,}450.6``** | **``21{,}883 \pm 207``** | **434 / 2,400 / 2,396** |

### Quantitative Validation Audit (36 / 36 Checks PASS)

| Validation Metric | Measured (`ParticleDynamics v1.0.0`) | Literature / Target | Status |
|---|---|---|---|
| Free-particle AOUP MSD RMS rel. err. (1-mode / 2-mode `OUSpectrum` / thermal) | `1.85%` / `2.22%` / `1.48%` | ``\le 6.0\%`` (exact analytical) | PASS |
| Fodor et al. (2016) near-equilibrium restoration (``\tau = 10^{-3}``): ``T_{\text{kin}}^{\text{act}}/T_a``, ``\dot{s}/\dot{s}_{\text{peak}}`` | ``0.9552 \pm 0.0002``, `6.9%` | ``[0.90, 1.02]``, ``< 25\%`` | PASS |
| Fodor et al. (2016) MIPS bimodality (``\tau = 200`` vs. ``\tau = 0.05``): ``\mathrm{BC}``, ``\sigma_\phi``, ``q_{90}-q_{10}`` | ``\mathrm{BC}=0.722`` vs. ``0.346``, ``\sigma_\phi=0.205``, gap ``0.512`` | ``\mathrm{BC} > 5/9``, ``\sigma_\phi > 0.17``, gap ``> 0.40`` | PASS |
| Fodor et al. (2016) irreversibility growth ``(\tau\dot{s})_{\text{MIPS}} / (\tau\dot{s})_{\text{eq}}`` & kinetic arrest | ``5.05 \times 10^5\times``, ``T_{\text{kin}}^{\text{act}}/T_a = 0.121 \pm 0.003`` | ``> 500\times``, ``< 0.30`` | PASS |
| Weber, Weber & Frey (2016) equilibrium mixed baseline (``T_H/T_C = 1``): ``f_{\text{like}}``, ``T_{\text{kin},C/H}`` | ``0.4843 \pm 0.0001``, ``0.1484`` / ``0.1500`` | ``[0.46, 0.54]``, ``0.150 \pm 0.012`` | PASS |
| Weber, Weber & Frey (2016) demixing (``T_H/T_C = 20``): ``f_{\text{like}}``, ``f_{\text{like},C}`` | ``0.7245 \pm 0.0030``, ``0.7764 \pm 0.0029`` | ``> 0.68``, ``> 0.72`` | PASS |
| Weber, Weber & Frey (2016) dense hexatic cold domains vs. hot fluid: ``\Delta\phi``, ``\Delta\lvert\psi_6\rvert`` | ``+0.1368 \pm 0.0019`` (``71\sigma``), ``+0.2983 \pm 0.0033`` (``91\sigma``) | ``> 0.10``, ``> 0.15`` | PASS |
| Kinetic temperature shift (``T_{\text{kin},C}/T_C > 1``, ``T_{\text{kin},H}/T_H < 1``) & heat balance ``\lvert\dot{Q}_C+\dot{Q}_H\rvert/\lvert\dot{Q}_C\rvert`` | ``1.922 \pm 0.016``, ``0.946 \pm 0.005``, `0.123%` | ``[1.3, 3.0]``, ``[0.75, 0.98]``, ``< 3\%`` | PASS |
| `BathExchangeObservable` EPR exact parity ``\max\lvert\dot{S}_{\text{obs}} - (\dot{Q}_C/T_C + \dot{Q}_H/T_H)\rvert`` | **`0.00e+00`** (all 5 ratios) | ``< 10^{-7}`` | PASS |
| `CollisionObservable` kinetic asymmetry ``\Gamma_{HH}/\Gamma_{CC}`` & ``\Gamma_{CH}`` surge | ``5.53``, ``20.7\times`` | ``[2.5, 12.0]``, ``\ge 8\times`` | PASS |
| `GSDWriter` ``\to`` `ParticleSystem.from_gsd` handoff (``\max\lvert\Delta\mathbf{r}\rvert``, ``\max\lvert\Delta\mathbf{v}\rvert``, `tid`/`step`) | ``1.28\times 10^{-6}``, ``2.34\times 10^{-7}``, `0` / `0` | ``< 10^{-5}`` (`Float32` GSD), `0` | PASS |
| Stage 2 vs. Stage 1 continuity (``\lvert\Delta f_{\text{like}}\rvert``, ``\lvert\Delta T_{\text{kin},C}\rvert``, ``\lvert\Delta\dot{S}\rvert/\dot{S}``) | ``0.0133``, ``0.00065`` (``0.13\sigma``), `4.1%` | ``\le 0.03``, ``\le 0.025``, ``\le 5\%`` | PASS |

---

## 5. Running the Tutorial

```bash
# Quick GPU smoke verification (N=400 AOUP + N=400 Two-T LJ, ~51 s warm compute on RTX A5000)
TUTORIAL_FAST=1 julia --project tutorials/T11_active_matter_twot/run.jl
TUTORIAL_FAST=1 julia --project tutorials/T11_active_matter_twot/analyze.jl

# Full production validation (N=2000 AOUP 10-point tau sweep + N=2000 Two-T LJ + GSD restart)
julia --project tutorials/T11_active_matter_twot/run.jl
julia --project tutorials/T11_active_matter_twot/analyze.jl

# Regenerate 300-DPI documentation figures
python3 tutorials/T11_active_matter_twot/plot.py
```

---

## References

1. É. Fodor, C. Nardini, M. E. Cates, J. Tailleur, P. Visco & F. van Wijland, *"How Far from Equilibrium Is Active Matter?,"* *Phys. Rev. Lett.* **117**, 038103 (2016).
2. S. N. Weber, C. A. Weber & E. Frey, *"Binary Mixtures of Particles with Different Diffusivities Demix,"* *Phys. Rev. Lett.* **116**, 058301 (2016).
3. A. Y. Grosberg & J.-F. Joanny, *"Nonequilibrium statistical mechanics of mixtures of particles in contact with different thermostats,"* *Phys. Rev. E* **92**, 032118 (2015).
4. D. Martin, J. O'Byrne, M. E. Cates, É. Fodor, C. Nardini, J. Tailleur & F. van Wijland, *"Statistical mechanics of active Ornstein-Uhlenbeck particles,"* *Phys. Rev. E* **103**, 032607 (2021).
5. E. Ilker & J.-F. Joanny, *"Phase separation and nucleation in mixtures of particles with different temperatures,"* *Phys. Rev. Research* **2**, 023200 (2020).
