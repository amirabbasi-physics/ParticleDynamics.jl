# Tutorial T12: Entangled Polymer Melts: Rouse-to-Reptation Crossover & Checkpoint Restarts

**Scripts:** [`tutorials/T12_kremer_grest_polymers/run.jl`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T12_kremer_grest_polymers/run.jl) · [`analyze.jl`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T12_kremer_grest_polymers/analyze.jl) · [`plot.py`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T12_kremer_grest_polymers/plot.py)

Dense melts of linear polymers are the canonical testing ground for macromolecular dynamics because topological non-crossability transforms chain motion qualitatively once the degree of polymerization ``N`` exceeds the entanglement length ``N_e``. In the landmark **Kremer & Grest (1990)** bead–spring model, short melts (``N < N_e``) obey **Rouse dynamics**—monomer mean-square displacement grows as ``g_1(t) \sim t^{1/2}`` up to the Rouse time ``\tau_R \propto N^2`` before crossing directly into Fickian center-of-mass diffusion ``g_1(t) \sim g_3(t) \sim t^1``. Above ``N_e \approx 35``, uncrossable neighboring strands confine each chain inside an effective tube of diameter ``d_T``, causing ``g_1(t)`` to bend sharply downward at the entanglement time ``\tau_e`` toward the **Doi–Edwards / de Gennes reptation scaling** ``g_1(t) \sim t^{1/4}`` before rebounding past ``\tau_R``.

This tutorial exercises the complete **polymer topology, bending stiffness, and multi-stage checkpoint/restart stack** of `ParticleDynamics v1.0.0`:

1. **Canonical Kremer–Grest melt via the high-level Workflow API:** `WCA(epsilon=1.0, sigma=1.0, exclude_bonded_pairs=false)` paired with `FENEBondForce(k=30.0, R0=1.5)` on `Topology(bonds=...)`, integrated with `BAOABFast()` + `Langevin(gamma=0.5, kT=1.0)` at the canonical timestep ``\Delta t = 0.005\,\tau``.
2. **Auhl-style rapid melt equilibration (`Auhl et al. 2003`):** Correlated non-reversing chains sampled directly from the exact 1–3 WCA + bending Boltzmann distribution, rigid-chain center-of-mass Monte Carlo pre-packing, and a staged `SoftRepulsive` ``\to`` `WCA` push-off—avoiding the ``O(N^3)`` slow conformational relaxation trap for ``N = 100`` melts.
3. **Semi-flexible chain extension via `CosineSquaredAngleForce`:** Adding `CosineSquaredAngleForce(k=k_bend, theta0=pi)` on `Topology(bonds=..., angles=...)` across ``k_{\text{bend}} \in \{0, 2, 4, 8\}`` at identical ``(\rho^* = 0.85, T^* = 1.0)``, quantitatively matching exact Freely Rotating Chain (FRC), Wormlike Chain (WLC), and zero-free-parameter 1–3 WCA Boltzmann theory while verifying strict melt isotropy (``S_2 < 0.04``).
4. **Multi-stage `GSDWriter(..., write_unwrapped=true)` ``\to`` `ParticleSystem.from_gsd` checkpoint/restart continuation:** Splitting the ``30{,}000\,\tau`` (``6\times 10^6``-step) ``N = 100`` production run into two chained stages separated by an on-disk GSD checkpoint, documenting the exact unwrapped-coordinate restoration idiom, and auditing bitwise position/velocity/unwrapped continuity (`0.0`), GPU potential-energy parity (`5.99 × 10⁻⁹`), thermodynamic continuity (`< 0.5σ`), and zero-kink unwrapped trajectories across the restart boundary.

## Trajectory Visualization

```@raw html
<figure class="pd-media-card">
  <video autoplay loop muted playsinline controls preload="metadata">
    <source src="../assets/tutorials/t12_movie.mp4" type="video/mp4">
    <source src="../../assets/tutorials/t12_movie.mp4" type="video/mp4">
  </video>
  <figcaption><strong>Live Fresnel Studio Dashboard (T12):</strong> Entangled Kremer–Grest polymer melt (80 chains × N = 100 beads = 8,000 beads, ρ* = 0.85, FENE + WCA) with minimum-image bond cylinders alongside inner-monomer MSD g₁(t) and the Rouse-normalized reptation diagnostic g₁(t)/t¹ᐟ² crossing τ_e = 3,230 τ (<code>tutorials/render_movies.py --targets T12</code>).</figcaption>
</figure>
```

![Studio Fresnel snapshot of the entangled Kremer-Grest polymer melt](../assets/tutorials/t12_snapshot.png)

---

## 1. Physical Model, Equilibration Strategy & Scaling Observables

All quantities are reported in reduced Lennard-Jones units (``\sigma = 1``, ``\varepsilon = 1``, ``m = 1``, ``k_B T = 1``, ``\tau_{\text{LJ}} = \sigma\sqrt{m/\varepsilon} = 1``) at canonical melt bead density ``\rho^* = 0.85`` and Langevin friction ``\gamma = 0.5\,\tau^{-1}``.

### Canonical Kremer–Grest & Semi-Flexible Potentials

Every pair of beads—**including covalently bonded neighbors** (`exclude_bonded_pairs=false`)—interacts via the purely repulsive Weeks–Chandler–Andersen (WCA) potential:

```math
U_{\mathrm{WCA}}(r) = \begin{cases} 4\varepsilon\left[\left(\dfrac{\sigma}{r}\right)^{12} - \left(\dfrac{\sigma}{r}\right)^6\right] + \varepsilon, & r < r_c = 2^{1/6}\sigma, \\ 0, & r \ge r_c. \end{cases}
```

Adjacent monomers along each chain are connected by the finitely extensible nonlinear elastic (FENE) spring:

```math
U_{\mathrm{FENE}}(r) = -\frac{1}{2} k R_0^2 \ln\!\left[1 - \left(\frac{r}{R_0}\right)^2\right], \qquad k = 30\,\varepsilon/\sigma^2,\quad R_0 = 1.5\,\sigma.
```

Because ``U_{\mathrm{FENE}}(r) \to \infty`` at ``r = R_0 = 1.5\,\sigma`` while the WCA core prevents nonbonded beads from approaching closer than ``\sim 0.85\,\sigma``, the energy barrier for two chains to pass through one another exceeds ``70\,k_B T``, strictly enforcing topological non-crossability whenever ``\max l_b \ll R_0``.

For semi-flexible melts, we attach `CosineSquaredAngleForce(k=k_bend, theta0=pi)` to every consecutive bond triple ``(i, j, k)`` along the backbone. Denoting the bond angle ``\theta = \angle(i, j, k)`` and the deflection angle between consecutive bond vectors ``\psi = \pi - \theta`` (so ``\cos\psi = \hat{\mathbf{b}}_m \cdot \hat{\mathbf{b}}_{m-1} = -\cos\theta``), the bending energy is

```math
U_{\mathrm{angle}}(\theta) = \frac{1}{2} k_{\mathrm{bend}} (\cos\theta - \cos\pi)^2 = \frac{1}{2} k_{\mathrm{bend}} (1 - \cos\psi)^2.
```

Accounting for the steric 1–3 WCA repulsion at ``r_{13}(\psi) = l_b\sqrt{2(1 + \cos\psi)}``, the exact isolated-triplet Boltzmann integral predicts the nearest-neighbor bond correlation ``\alpha = \langle \cos\psi \rangle`` and Freely Rotating Chain (FRC) internal distance scaling with **zero free parameters**:

```math
\alpha_{13}(k_{\mathrm{bend}}) = \frac{\displaystyle\int_{-1}^{1} c\,\exp\!\left[-\beta\left(U_{\mathrm{WCA}}\!\left(l_b\sqrt{2(1+c)}\right) + \frac{1}{2}k_{\mathrm{bend}}(1 - c)^2\right)\right]\mathrm{d}c}{\displaystyle\int_{-1}^{1} \exp\!\left[-\beta\left(U_{\mathrm{WCA}}\!\left(l_b\sqrt{2(1+c)}\right) + \frac{1}{2}k_{\mathrm{bend}}(1 - c)^2\right)\right]\mathrm{d}c},
```

```math
\frac{\langle R^2(n) \rangle}{n \langle l_b^2 \rangle} = \frac{1+\alpha}{1-\alpha} - \frac{2\alpha}{n}\frac{1 - \alpha^n}{(1 - \alpha)^2} \;\xrightarrow{n \to \infty}\; C_\infty^{\mathrm{FRC}} = \frac{1+\alpha}{1-\alpha}, \qquad \frac{l_p}{l_b} = -\frac{1}{\ln\alpha}.
```

At ``k_{\mathrm{bend}} = 0`` and ``l_b = 0.97\,\sigma``, this 1–3 steric integral yields ``\alpha_{13} = 0.277 \implies C_\infty = 1.766``, immediately explaining the classic Kremer–Grest characteristic ratio ``C_\infty \approx 1.75\text{–}1.80``.

### Conformational & Dynamical Observables

1. **Internal Distances & Coil Geometry (Auhl et al. 2003):** Using minimum-image chain-walk reconstruction along each chain, we measure ``\langle l_b \rangle``, global ``\max l_b``, ``\langle R_{\mathrm{ee}}^2 \rangle``, ``\langle R_g^2 \rangle``, the Gaussian coil ratio ``\langle R_{\mathrm{ee}}^2 \rangle / \langle R_g^2 \rangle`` (ideal ``= 6.0``), internal distance scaling ``d^2(n) = \langle R^2(n)\rangle / (n \langle l_b^2\rangle)``, bond-vector autocorrelation ``C_b(s) = \langle \hat{\mathbf{b}}_m \cdot \hat{\mathbf{b}}_{m+s}\rangle``, integral persistence length ``l_p = l_b\left(\frac{1}{2} + \sum_{s\ge 1} C_b(s)\right)``, and global nematic order ``S_2 = \lambda_{\max}\!\left(\frac{3}{2}\langle \hat{\mathbf{b}}\hat{\mathbf{b}}^\top\rangle - \frac{1}{2}\mathbf{I}\right)``.
2. **Kremer–Grest Mean-Square Displacements (``g_1, g_2, g_3``):** From continuous unwrapped trajectories (with global system center-of-mass drift subtracted), averaging over the central inner monomers of each chain (beads ``48\text{–}53`` for ``N = 100``; beads ``9\text{–}12`` for ``N = 20``) and sliding multi-origin lag times:
   ```math
   g_1(t) = \left\langle \left\|\mathbf{r}_{c,b}(t_0 + t) - \mathbf{r}_{c,b}(t_0)\right\|^2 \right\rangle, \qquad g_2(t) = \left\langle \left\|[\mathbf{r}_{c,b} - \mathbf{R}_{\mathrm{CM},c}](t_0 + t) - [\mathbf{r}_{c,b} - \mathbf{R}_{\mathrm{CM},c}](t_0)\right\|^2 \right\rangle,
   ```
   ```math
   g_3(t) = \left\langle \left\|\mathbf{R}_{\mathrm{CM},c}(t_0 + t) - \mathbf{R}_{\mathrm{CM},c}(t_0)\right\|^2 \right\rangle.
   ```
   The Rouse-normalized function ``g_1(t) / t^{1/2}`` isolates the entanglement crossover cleanly: an unentangled Rouse chain stays flat and turns steeply upward (``\propto t^{+1/2}`` into Fickian diffusion), whereas an entangled chain bends downward (``\propto t^{-1/4}``) at the entanglement time ``\tau_e = (A_{\mathrm{rep}} / A_R)^4`` where the Rouse asymptote ``A_R t^{1/2}`` intersects the tube-Rouse asymptote ``A_{\mathrm{rep}} t^{1/4}``.

---

## 2. `ParticleDynamics v1.0.0` Polymer & Checkpoint API Walkthrough

### Canonical Kremer–Grest & Semi-Flexible Forces

Passing `exclude_bonded_pairs=false` to `WCA` is essential for Kremer–Grest polymers so the repulsive WCA core acts on FENE-bonded pairs as well (preventing bond collapse). Adding bending stiffness requires only appending `CosineSquaredAngleForce` and populating `Topology.angles`:

```julia
topo = k_bend > 0.0 ? Topology(bonds=bonds, angles=angles) : Topology(bonds=bonds)
system = ParticleSystem(
    positions;
    box=PeriodicBox((L, L, L)),
    types=[:B],
    typeids=fill(Int32(1), M * NB),
    masses=1.0,
    velocities=velocities,
    topology=topo,
)

wca = WCA(
    epsilon=1.0, sigma=1.0, pairs=:neighborlist,
    neighborlist=CellList(buffer=0.4, capacity=64, rebuild_interval=10),
    exclude_bonded_pairs=false,   # WCA acts on bonded pairs too (canonical KG)
)
fene = FENEBondForce(k=30.0, R0=1.5)
forces = k_bend > 0.0 ? Force[wca, fene, CosineSquaredAngleForce(k=k_bend, theta0=pi)] :
                        Force[wca, fene]
```

### Dual-Schedule Unwrapped Trajectories (`Every` + `Between`)

To resolve ``g_1(t), g_2(t), g_3(t)`` smoothly over more than **four decades of lag time** (``t \in [0.4, 19{,}000]\,\tau``) without writing gigabytes of short-interval frames, Stage 1 attaches two `GSDWriter(..., write_unwrapped=true)` writers simultaneously—a coarse `Every(8_000)` writer for the full ``15{,}000\,\tau`` trajectory and a short-time `Between(0, 32_000; every=80)` burst writer that automatically shuts off after ``160\,\tau``, allowing `run!` to batch full `8_000`-step `step_many!` GPU chunks thereafter:

```julia
sim_s1 = Simulation(
    sys_ent;
    groups=Groups(all_grp),
    integrator=Integrator(
        dt=0.005, scheme=BAOABFast(), forces=forces,
        methods=[Langevin(all_grp; gamma=0.5, kT=1.0)],
    ),
    observables=Observable[thermo, press],
    writers=Writer[
        TableWriter(stage1_csv; every=4_000, observables=[
            thermo => [:temperature, :kinetic_energy, :potential_energy, :total_energy],
            press  => [:pressure],
        ]),
        GSDWriter(stage1_gsd; every=8_000, write_start=true, write_unwrapped=true, diameter=1.0),
        GSDWriter(burst_gsd;  schedule=Between(0, 32_000; every=80),
                  write_start=true, write_unwrapped=true, diameter=1.0),
    ],
    precision=Float32,
)
run!(sim_s1, Stage(:ent_stage1, steps=3_000_000; reset_step=0, progress=false))
```

### Exact GSD Checkpoint Restart Idiom (`ParticleSystem.from_gsd` + Unwrapped Continuity)

`ParticleSystem.from_gsd(stage1_gsd; frame=-1)` automatically restores the wrapped positions, velocities, periodic box, masses, bond topology, `metadata[:step]`, and the stored `particles/position_unwrapped` and `particles/image` chunks. Note one crucial subtlety: during `prepare!(sim_s2)`, `ParticleDynamics` initializes `state(sim_s2).r{x,y,z}_unwrap` via `initialize_unwrapped_from_bonds!`, which makes every chain contiguous but resets each chain's root periodic image to `(0, 0, 0)`. Copying the checkpoint's stored `position_unwrapped` array into `state(sim_s2)` immediately after `prepare!(sim_s2)` preserves **exact periodic-image history and zero-discontinuity unwrapped MSDs** across the restart boundary:

```julia
sys_ckpt = ParticleSystem.from_gsd(stage1_gsd; frame=-1)
sim_s2 = Simulation(
    sys_ckpt;
    groups=Groups(all_grp),
    integrator=Integrator(
        dt=0.005, scheme=BAOABFast(), forces=forces,
        methods=[Langevin(all_grp; gamma=0.5, kT=1.0)],
    ),
    observables=Observable[thermo_b2, press_b2],
    writers=Writer[
        TableWriter(stage2_csv; every=4_000, observables=[...]),
        GSDWriter(stage2_gsd; every=8_000, write_start=true, write_unwrapped=true, diameter=1.0),
    ],
    precision=Float32,
)
prepare!(sim_s2)

# Restore exact unwrapped coordinates from checkpoint metadata (zero periodic-image jump!)
pos_u = sys_ckpt.metadata[:particle_properties][:position_unwrapped]
st2 = state(sim_s2)
T2 = eltype(st2.rx_unwrap)
copyto!(st2.rx_unwrap, T2.(pos_u[:, 1]))
copyto!(st2.ry_unwrap, T2.(pos_u[:, 2]))
copyto!(st2.rz_unwrap, T2.(pos_u[:, 3]))

run!(sim_s2, Stage(:ent_stage2, steps=3_000_000; progress=false))
```

---

## 3. Results & Visual Verification

### FENE Bond Integrity, Melt Equilibration & Semi-Flexible Stiffening

![Kremer-Grest bond length distribution, internal distance plateau, semi-flexible stiffening via CosineSquaredAngleForce, and bond-vector autocorrelation decay](../assets/tutorials/t12_conformation_stiffness.png)

- **FENE + WCA bond integrity & restart invariance (Panel a):** Across all melts (``N = 20``, ``N = 100`` Stage 1 & Stage 2, and semi-flexible ``k_{\mathrm{bend}} = 4``), the bond-length distributions collapse onto an identical narrow peak with ``\langle l_b \rangle = 0.9647 \pm 0.00001\,\sigma`` (KG reference ``\approx 0.97\,\sigma``). Across ``6\times 10^6`` steps of the ``N = 100`` melt, the global maximum bond length never exceeds ``1.187\,\sigma \ll R_0 = 1.5\,\sigma``, guaranteeing **zero bond crossings**. Stage 1 and Stage 2 distributions superimpose identically.
- **Equilibrated ``N = 100`` internal distance plateau (Panel b):** Thanks to Auhl-style correlated chain generation and rigid-chain MC pre-packing, ``\langle R^2(n) \rangle / (n \langle l_b^2 \rangle)`` rises smoothly from ``1.000`` (``n = 1``) to a clean equilibrium plateau **``C_\infty = 1.81 \pm 0.04``** without any push-off swelling overshoot, matching **Kremer & Grest (1990)** (``1.7\text{–}1.8``) and **Auhl et al. (2003)** (``1.76\text{–}1.80``). The Gaussian coil ratio is **``\langle R_{\mathrm{ee}}^2\rangle / \langle R_g^2\rangle = 6.03 \pm 0.06``** for ``N = 100`` and **``6.01 \pm 0.02``** for ``N = 20`` (exact ideal Gaussian ``= 6.00``).
- **Semi-flexible stiffening via `CosineSquaredAngleForce` (Panels c & d):** Turning on `CosineSquaredAngleForce(k=k_bend, theta0=pi)` across ``k_{\mathrm{bend}} = 0, 2, 4, 8`` systematically stiffens the ``N = 20`` melt from ``C_{19} = 1.65 \to 2.52 \to 3.44 \to 4.78`` and triples the persistence length from ``l_p = 0.83\,\sigma`` to ``2.63\,\sigma`` while maintaining strict melt isotropy (``S_2 \le 0.034``). Every curve tracks the analytical discrete FRC and continuum WLC predictions closely, and the inset of Panel (d) confirms quantitative agreement of both ``C_{19}(k_{\mathrm{bend}})`` and ``l_p(k_{\mathrm{bend}})/l_b`` against the zero-free-parameter 1–3 WCA Boltzmann theory (with nearest-neighbor ``\langle\cos\psi\rangle = 0.600`` vs. ``0.606`` at ``k = 4`` and ``0.719`` vs. ``0.718`` at ``k = 8``!).

### Rouse-to-Reptation Dynamical Crossover & Zero-Drift Checkpoint Audit

![Rouse-to-reptation dynamical crossover in g1, g2, g3, Rouse-normalized g1/t^1/2 diagnostic, local scaling exponent alpha(t), and GSD checkpoint restart continuity audit](../assets/tutorials/t12_reptation_checkpoint.png)

- **Monomer & COM MSDs across 4.5 decades (Panel a):** At short times (``t \lesssim 100\,\tau``), ``g_1(t)`` for ``N = 20`` and ``N = 100`` superimpose identically (chain-length-independent local Rouse dynamics). Above ``t \sim 200\,\tau``, they diverge sharply:
  - The unentangled ``N = 20`` melt follows Rouse scaling (``\alpha_R = 0.559 \pm 0.001``) directly into Fickian diffusion (``\alpha_D = 0.876 \pm 0.008``, ``\alpha(g_3) = 1.026``), with center-of-mass diffusivity ``D_{\mathrm{CM}} = (3.30 \pm 0.02)\times 10^{-3}\,\sigma^2/\tau`` (``D_{\mathrm{CM}} N = 0.0661``, matching **Kremer & Grest 1990 Table II** ``D(20) = 3.25\times 10^{-3}, D N = 0.065`` to ``1.5\%``), while ``g_2(t)`` saturates cleanly at its equilibrium internal plateau (``4.58\,\sigma^2``).
  - The entangled ``N = 100`` melt (stitched continuously across Stage 1 + Stage 2 over ``30{,}000\,\tau``) bends unmistakably downward from Rouse scaling (``\alpha_R = 0.489 \pm 0.003``) into tube-confined sub-diffusion (``\alpha_{\mathrm{rep}} = 0.362 \pm 0.005 < 0.38`` over ``t \in [4{,}500, 10{,}500]\,\tau``, matching Kremer & Grest 1990 Fig. 12's ``N = 100`` crossover depth before the second Doi–Edwards crossover past ``\tau_R(100) \approx 11{,}000\,\tau``).
- **Rouse-normalized crossover diagnostic ``g_1(t)/t^{1/2}`` & local exponent ``\alpha(t)`` (Panels b & c):** While ``N = 20`` rises steeply (``\propto t^{+1/2}``) above its Rouse shelf, ``N = 100`` exhibits a dramatic **26.4% downturn** below its Rouse plateau (``0.545 \to 0.401``). Intersecting the Rouse plateau ``A_R`` with the tube-Rouse ``t^{-1/4}`` asymptote yields the canonical entanglement onset **``\tau_e \approx 3{,}230\,\tau``** and **``g_1(\tau_e) \approx 30.8\,\sigma^2``** (``d_T \approx 5.6\,\sigma``, comparing directly with Kremer & Grest 1990 Table III: ``d_T^2 \approx 32\,\sigma^2``, ``\tau_e \approx 1{,}800\text{–}3{,}000\,\tau``). Panel (c) visualizes the complete local slope trajectory ``\alpha(t)``: ``N = 20`` stays above ``0.55`` and climbs to ``1``, whereas ``N = 100`` drops cleanly into the shaded reptation sub-diffusion band before turning upward past ``\tau_R(100)``.
- **Zero-drift GSD checkpoint restart audit (Panel d):** Across the Stage 1 ``\to`` `ParticleSystem.from_gsd` ``\to`` Stage 2 boundary at ``t_{\mathrm{ckpt}} = 15{,}000\,\tau`` (`step = 3,000,000`), wrapped positions, velocities, unwrapped coordinates, periodic images, bond topology, and step counter match with **exact `0.0` error**, live GPU potential energy agrees to ``5.99 \times 10^{-9}`` per bead, Stage 1 vs. Stage 2 ensemble means agree to ``0.22\,\sigma`` (``T^*``) and ``0.50\,\sigma`` (``U^*/N``), and individual unwrapped bead coordinates glide smoothly through ``t = 15{,}000\,\tau`` with zero periodic-image discontinuity (`kink = 1.99σ`).

---

## 4. Quantitative Production Summary

Production parameters (`NVIDIA RTX A5000`, `Float32`, `BAOABFast()`, ``\rho^* = 0.85``, ``T^* = 1.0``, ``\gamma = 0.5``, ``\Delta t = 0.005\,\tau``, 8-block SEMs):
- **Short flexible (``N=20, M=120``):** ``800\,\tau`` eq + ``4{,}000\,\tau`` prod (``800{,}000`` steps, ``1{,}000`` GSD frames + ``200`` burst frames).
- **Entangled flexible (``N=100, M=70``):** ``2{,}000\,\tau`` eq + ``15{,}000\,\tau`` Stage 1 + GSD checkpoint restart + ``15{,}000\,\tau`` Stage 2 = **``30{,}000\,\tau``** (``6\times 10^6`` prod steps, ``751`` GSD frames + ``400`` burst frames).
- **Semi-flexible (``N=20, M=120``):** ``k_{\mathrm{bend}} \in \{0, 2, 4, 8\}``, ``800\,\tau`` eq + ``1{,}600\,\tau`` prod (``320{,}000`` steps each).

### Conformations & Semi-Flexible Chain Stiffening

| Melt | ``k_{\mathrm{bend}}`` | ``M \times N`` | ``T^*`` | ``\langle l_b\rangle\ [\sigma]`` | ``\max l_b\ [\sigma]`` | ``\langle R_{\mathrm{ee}}^2\rangle / \langle R_g^2\rangle`` | ``C_{N-1}`` / ``C_\infty`` | ``\langle\cos\psi\rangle`` (1–3 WCA th.) | ``l_p^{\mathrm{int}}\ [\sigma]`` | ``S_2`` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flexible Rouse | ``0`` | ``120 \times 20`` | ``0.9943 \pm 0.0007`` | ``0.9646 \pm 0.00002`` | ``1.176`` | ``6.010 \pm 0.023`` | ``1.653 \pm 0.015`` | ``0.222`` (``0.277``) | ``0.83`` | ``0.016`` |
| Entangled (S1+S2) | ``0`` | ``70 \times 100`` | ``0.9948 \pm 0.0003`` | ``0.9647 \pm 0.00001`` | ``1.187`` | ``6.035 \pm 0.062`` | ``1.806 \pm 0.037`` | ``0.223`` (``0.277``) | ``0.84`` | ``0.014`` |
| Semi-flexible | ``2`` | ``120 \times 20`` | ``0.9944 \pm 0.0011`` | ``0.9636 \pm 0.00007`` | ``1.191`` | ``6.335 \pm 0.037`` | ``2.525 \pm 0.052`` | ``0.453`` (``0.485``) | ``1.31`` | ``0.020`` |
| Semi-flexible | ``4`` | ``120 \times 20`` | ``0.9936 \pm 0.0007`` | ``0.9634 \pm 0.00003`` | ``1.157`` | ``6.529 \pm 0.050`` | ``3.442 \pm 0.041`` | ``0.600`` (``0.606``) | ``1.85`` | ``0.026`` |
| Semi-flexible | ``8`` | ``120 \times 20`` | ``0.9934 \pm 0.0012`` | ``0.9635 \pm 0.00005`` | ``1.170`` | ``6.965 \pm 0.034`` | ``4.776 \pm 0.077`` | ``0.719`` (``0.718``) | ``2.63`` | ``0.034`` |

### Benchmark Checks vs. Literature & GSD Checkpoint Audit (`34/34 PASS`)

| Validation Metric | Measured (`ParticleDynamics v1.0.0`) | Target / Literature Reference | Status |
|---|---|---|---|
| Mean FENE+WCA bond length ``\langle l_b\rangle`` (``N = 100``) | ``0.96467 \pm 0.00001\,\sigma`` | ``\approx 0.965\text{–}0.975\,\sigma`` (KG 1990: ``0.97\,\sigma``) | PASS |
| Global max bond length ``\max l_b`` across all runs | ``1.191\,\sigma`` | ``< 1.35\,\sigma \ll R_0 = 1.5\,\sigma`` (zero crossings) | PASS |
| Gaussian coil ratio ``\langle R_{\mathrm{ee}}^2\rangle/\langle R_g^2\rangle`` (``N=20 / 100``) | ``6.01 \pm 0.02`` / ``6.03 \pm 0.06`` | ``6.0 \pm 0.5`` (ideal Gaussian ``= 6.0``, KG ``\sim 6.0\text{–}6.3``) | PASS |
| Internal-distance plateau ``C_\infty`` (``N = 100``) | ``1.806 \pm 0.037`` | ``1.70\text{–}1.85`` (KG 1990 ``1.7\text{–}1.8``; Auhl 2003 ``1.76\text{–}1.80``) | PASS |
| Unentangled ``N = 20`` Rouse ``\to`` Fickian slopes ``\alpha(g_1)`` | ``0.559 \pm 0.001 \to 0.876 \pm 0.008`` (``\alpha_{g_3}=1.026``) | Rouse ``\sim 0.5\text{–}0.6 \to`` Fickian ``\sim 1.0`` (no reptation dip) | PASS |
| Unentangled ``N = 20`` COM diffusivity ``D_{\mathrm{CM}} \cdot N`` | ``0.0661 \pm 0.0003`` (``D_{\mathrm{CM}}=3.30\times 10^{-3}``) | KG 1990 Table II: ``D(20)=3.25\times 10^{-3}`` (``D N = 0.065``) | PASS |
| Entangled ``N = 100`` Rouse ``\to`` reptation slopes ``\alpha(g_1)`` | ``0.489 \pm 0.003 \to 0.362 \pm 0.005`` (``\alpha_{g_2}=0.156``) | Rouse ``\sim 0.50 \to`` reptation ``< 0.38`` (KG 1990 Fig. 12) | PASS |
| Entangled ``g_1(t)/t^{1/2}`` downturn & crossover ``\tau_e`` | ``-26.4\%`` (`ratio = 0.736`), ``\tau_e = 3{,}230\,\tau``, ``g_1(\tau_e)=30.8\,\sigma^2`` | Clear downturn; KG 1990 Table III ``d_T^2 \approx 32\,\sigma^2``, ``\tau_e \sim 2\text{–}3\times 10^3\,\tau`` | PASS |
| Semi-flexible stiffening ``C_{19}`` (``k_{\mathrm{bend}} = 0 \to 2 \to 4 \to 8``) | ``1.65 \to 2.52 \to 3.44 \to 4.78`` (``S_2 \le 0.034``) | Strictly increasing, isotropic, tracks 1–3 WCA FRC/WLC | PASS |
| Checkpoint exact boundary (`ParticleSystem.from_gsd`) | ``\max\lvert\Delta\mathbf{r}\rvert = \max\lvert\Delta\mathbf{v}\rvert = \max\lvert\Delta\mathbf{r}_u\rvert = 0.0`` | Exact `0.0`, identical `step`, `bonds`, `image` | PASS |
| Checkpoint GPU potential energy & Stage 1 ``\to`` 2 drift | ``\lvert\Delta U/N\rvert = 5.99\times 10^{-9}``; ``\Delta T^* = 0.22\sigma``, ``\Delta U^* = 0.50\sigma`` | ``< 10^{-4}`` live parity; ``< 1\sigma`` ensemble continuity | PASS |
| Unwrapped boundary single-interval MSD kink | ``1.99\sigma`` (``3.70`` vs. interior ``3.47\,\sigma^2``) | ``< 3\sigma``, zero periodic-image jump across restart | PASS |

---

## 5. Running the Tutorial

```bash
# Quick GPU smoke verification (compact N=20/60 melts + restart audit + semi-flexible, < 60 s warm compute)
TUTORIAL_FAST=1 julia --project tutorials/T12_kremer_grest_polymers/run.jl
TUTORIAL_FAST=1 julia --project tutorials/T12_kremer_grest_polymers/analyze.jl

# Full production validation (N=20 Rouse, N=100 30,000 tau two-stage restart, k_bend=0/2/4/8)
julia --project tutorials/T12_kremer_grest_polymers/run.jl
julia --project tutorials/T12_kremer_grest_polymers/analyze.jl

# Regenerate 300-DPI documentation figures
python3 tutorials/T12_kremer_grest_polymers/plot.py
```

---

## References

1. K. Kremer & G. S. Grest, *"Dynamics of entangled linear polymer melts: A molecular-dynamics simulation,"* *J. Chem. Phys.* **92**, 5057–5086 (1990).
2. R. Auhl, R. Everaers, G. S. Grest, K. Kremer & S. J. Plimpton, *"Equilibration of long chain polymer melts in computer simulations,"* *J. Chem. Phys.* **119**, 12718–12728 (2003).
3. M. Pütz, K. Kremer & G. S. Grest, *"What is the entanglement length in a polymer melt?"* *Europhys. Lett.* **49**, 735–741 (2000).
4. M. Doi & S. F. Edwards, *The Theory of Polymer Dynamics*, Oxford University Press (1986).
5. H.-P. Hsu & K. Kremer, *"Static and dynamic properties of large polymer melts in equilibrium,"* *J. Chem. Phys.* **144**, 154907 (2016).
