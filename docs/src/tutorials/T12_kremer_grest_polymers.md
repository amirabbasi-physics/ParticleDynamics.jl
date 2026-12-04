# Tutorial T12: Kremer–Grest Polymer Melts: Rouse Dynamics, Entanglement Onset, and Checkpoint Restarts

**Scripts:** [`tutorials/T12_kremer_grest_polymers/run.jl`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T12_kremer_grest_polymers/run.jl) · [`analyze.jl`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T12_kremer_grest_polymers/analyze.jl) · [`plot.py`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T12_kremer_grest_polymers/plot.py)

Dense melts of linear polymers test macromolecular dynamics because topological non-crossability progressively slows chain motion as the degree of polymerization ``N`` approaches and exceeds the entanglement length ``N_e``. In the **Kremer & Grest (1990)** bead–spring model, short melts (``N \ll N_e``) follow **Rouse dynamics**: monomer mean-square displacement grows as ``g_1(t) \sim t^{1/2}`` up to the Rouse time ``\tau_R \propto N^2`` before crossing into Fickian center-of-mass diffusion ``g_1(t) \sim g_3(t) \sim t^1``. While Kremer & Grest (1990) gave an early dynamic estimate ``N_e \approx 35``, primitive-path analysis (PPA) and large-melt studies (**Everaers et al. 2004**; **Sukumaran et al. 2005**; **Hoy, Foteinopoulou & Kröger 2009**; **Hsu & Kremer 2016**) establish ``N_{e,\mathrm{ppa}} \approx 85\text{–}87`` for flexible Kremer–Grest melts. Chains of length ``N = 100`` carry only ``Z = N / N_{e,\mathrm{ppa}} \approx 1.15`` entanglements per chain: they sit in the **entanglement-onset / weakly entangled crossover** regime, displaying sub-Rouse slowing down (``\alpha_{\min} = 0.362 \pm 0.005 < 0.5``) rather than an asymptotic **Doi–Edwards / de Gennes** ``t^{1/4}`` reptation regime.

This tutorial covers polymer topology, bending stiffness, and multi-stage checkpoint restarts in ParticleDynamics v1.2.0:

1. **Canonical Kremer–Grest melt via the high-level Workflow API:** `WCA(epsilon=1.0, sigma=1.0, exclude_bonded_pairs=false)` paired with `FENEBondForce(k=30.0, R0=1.5)` on `Topology(bonds=...)`, integrated with `BAOABFast()` + `Langevin(gamma=0.5, kT=1.0)` at timestep ``\Delta t = 0.005\,\tau``.
2. **Auhl-style rapid melt equilibration (`Auhl et al. 2003`):** Correlated non-reversing chains sampled from the isolated-triplet 1–3 WCA + bending Boltzmann distribution, rigid-chain center-of-mass Monte Carlo pre-packing, and a staged `SoftRepulsive` ``\to`` `WCA` push-off for rapid conformational equilibration.
3. **Semi-flexible chain extension via `CosineSquaredAngleForce`:** Adding `CosineSquaredAngleForce(k=k_bend, theta0=pi)` on `Topology(bonds=..., angles=...)` across ``k_{\text{bend}} \in \{0, 2, 4, 8\}`` at identical ``(\rho^* = 0.85, T^* = 1.0)``, comparing melt conformations against Freely Rotating Chain (FRC), Wormlike Chain (WLC), and isolated-triplet 1–3 WCA references while monitoring melt isotropy (``S_2 < 0.04``).
4. **Multi-stage `GSDWriter(..., write_unwrapped=true)` ``\to`` `ParticleSystem.from_gsd` checkpoint/restart continuation:** Splitting the ``30{,}000\,\tau`` (``6\times 10^6``-step) ``N = 100`` production run (``70`` chains ``\times`` ``100`` beads ``= 7{,}000`` beads) into two chained stages separated by an on-disk GSD checkpoint, documenting unwrapped-coordinate restoration and verifying checkpoint reload regression parity (`0.0` position/velocity/unwrapped mismatch, ``|\Delta U/N| = 5.99 \times 10^{-9}``) alongside Stage 1 ``\to`` Stage 2 ensemble continuity.

## Trajectory Visualization

```@raw html
<figure class="pd-media-card">
  <video autoplay loop muted playsinline controls preload="metadata">
    <source src="../assets/tutorials/t12_movie.mp4" type="video/mp4">
  </video>
  <figcaption><strong>Live Fresnel Studio Dashboard (T12):</strong> Kremer–Grest polymer melt at entanglement onset (70 chains × N = 100 beads = 7,000 beads, ρ* = 0.85, FENE + WCA) with minimum-image bond cylinders alongside inner-monomer MSD g₁(t) and the Rouse-normalized sub-Rouse diagnostic g₁(t)/t¹ᐟ² (<code>tutorials/render_movies.py --targets T12</code>).</figcaption>
</figure>
```

![Studio Fresnel snapshot of the Kremer-Grest polymer melt](../assets/tutorials/t12_snapshot.png)

---

## 1. Physical Model, Equilibration Strategy & Scaling Observables

All quantities are reported in reduced Lennard-Jones units (``\sigma = 1``, ``\varepsilon = 1``, ``m = 1``, ``k_B T = 1``, ``\tau_{\text{LJ}} = \sigma\sqrt{m/\varepsilon} = 1``) at melt bead density ``\rho^* = 0.85`` and Langevin friction ``\gamma = 0.5\,\tau^{-1}``.

!!! warning "Finite-size & entanglement-regime caveats for N = 100"
    1. **Weakly entangled crossover (``Z \approx 1.15``):** With modern PPA entanglement length ``N_{e,\mathrm{ppa}} \approx 85\text{–}87`` (**Everaers et al. 2004**; **Sukumaran et al. 2005**; **Hoy, Foteinopoulou & Kröger 2009**; **Hsu & Kremer 2016**), ``N = 100`` represents entanglement onset rather than deeply entangled reptation. No asymptotic ``t^{1/4}`` regime develops (minimum logarithmic slope ``\alpha_{\min} = 0.362 \pm 0.005``), and intersecting a forced ``t^{1/4}`` asymptote with the Rouse shelf to extract ``\tau_e`` is not physically meaningful at ``Z \approx 1.15``.
    2. **Periodic box size (``L < 2 R_{\mathrm{ee}}``):** For ``70`` chains ``\times`` ``100`` beads ``= 7{,}000`` beads at ``\rho^* = 0.85``, the cubic box length is ``L = 20.19\,\sigma < 2 R_{\mathrm{ee}} = 25.80\,\sigma`` (``L / R_{\mathrm{ee}} = 1.57``). Chains can therefore interact with their own periodic images under the minimum-image convention; larger systems (``L > 2\text{–}3 R_{\mathrm{ee}}``) are required for thermodynamic-limit static and dynamic studies (e.g., **Hsu & Kremer 2016**).

### Canonical Kremer–Grest & Semi-Flexible Potentials

Every pair of beads, including covalently bonded neighbors (`exclude_bonded_pairs=false`), interacts via the purely repulsive Weeks–Chandler–Andersen (WCA) potential:

```math
U_{\mathrm{WCA}}(r) = \begin{cases} 4\varepsilon\left[\left(\dfrac{\sigma}{r}\right)^{12} - \left(\dfrac{\sigma}{r}\right)^6\right] + \varepsilon, & r < r_c = 2^{1/6}\sigma, \\ 0, & r \ge r_c. \end{cases}
```

Adjacent monomers along each chain are connected by the finitely extensible nonlinear elastic (FENE) spring:

```math
U_{\mathrm{FENE}}(r) = -\frac{1}{2} k R_0^2 \ln\!\left[1 - \left(\frac{r}{R_0}\right)^2\right], \qquad k = 30\,\varepsilon/\sigma^2,\quad R_0 = 1.5\,\sigma.
```

Because ``U_{\mathrm{FENE}}(r) \to \infty`` at ``r = R_0 = 1.5\,\sigma`` while the WCA core prevents nonbonded beads from approaching closer than ``\sim 0.85\,\sigma``, the energy barrier for two chains to pass through one another exceeds ``70\,k_B T``, suppressing chain crossing whenever ``\max l_b \ll R_0``.

For semi-flexible melts, we attach `CosineSquaredAngleForce(k=k_bend, theta0=pi)` to every consecutive bond triple ``(i, j, k)`` along the backbone. Denoting the bond angle ``\theta = \angle(i, j, k)`` and the deflection angle between consecutive bond vectors ``\psi = \pi - \theta`` (so ``\cos\psi = \hat{\mathbf{b}}_m \cdot \hat{\mathbf{b}}_{m-1} = -\cos\theta``), the bending energy is

```math
U_{\mathrm{angle}}(\theta) = \frac{1}{2} k_{\mathrm{bend}} (\cos\theta - \cos\pi)^2 = \frac{1}{2} k_{\mathrm{bend}} (1 - \cos\psi)^2.
```

For an *isolated* three-bead triplet with 1–3 WCA repulsion at ``r_{13}(\psi) = l_b\sqrt{2(1 + \cos\psi)}``, the single-angle Boltzmann average is

```math
\alpha_{13}(k_{\mathrm{bend}}) = \frac{\displaystyle\int_{-1}^{1} c\,\exp\!\left[-\beta\left(U_{\mathrm{WCA}}\!\left(l_b\sqrt{2(1+c)}\right) + \frac{1}{2}k_{\mathrm{bend}}(1 - c)^2\right)\right]\mathrm{d}c}{\displaystyle\int_{-1}^{1} \exp\!\left[-\beta\left(U_{\mathrm{WCA}}\!\left(l_b\sqrt{2(1+c)}\right) + \frac{1}{2}k_{\mathrm{bend}}(1 - c)^2\right)\right]\mathrm{d}c},
```

and the Markovian Freely Rotating Chain (FRC) model relates a nearest-neighbor cosine ``\alpha`` to internal distances via

```math
\frac{\langle R^2(n) \rangle}{n \langle l_b^2 \rangle} = \frac{1+\alpha}{1-\alpha} - \frac{2\alpha}{n}\frac{1 - \alpha^n}{(1 - \alpha)^2} \;\xrightarrow{n \to \infty}\; C_\infty^{\mathrm{FRC}} = \frac{1+\alpha}{1-\alpha}, \qquad \frac{l_p}{l_b} = -\frac{1}{\ln\alpha}.
```

!!! note "Why the isolated 1–3 WCA FRC formula does not explain flexible-melt C_∞"
    At ``k_{\mathrm{bend}} = 0`` and ``l_b = 0.97\,\sigma``, the isolated-triplet integral predicts ``\alpha_{13} = 0.277 \implies C_\infty^{\mathrm{FRC}}(0.277) = 1.77``, which happens to sit close to the measured melt plateau ``C_\infty = 1.806 \pm 0.037``. However, this agreement is a **fortuitous cancellation of two opposing many-body effects**:

    1. Dense melt packing compresses local bond angles from ``\alpha_{13} = 0.277`` down to the measured melt value ``\langle\cos\psi\rangle = 0.223`` (``0.222`` at ``N = 20``).
    2. Plugging the *measured* ``\langle\cos\psi\rangle = 0.223`` into the FRC formula yields ``C_\infty^{\mathrm{FRC}}(0.223) = (1 + 0.223)/(1 - 0.223) = 1.57``, significantly below the measured ``C_\infty = 1.806 \pm 0.037`` (``\Delta = +0.232 \pm 0.037``, ``+6.3\sigma``).

    As established by **Hsu & Kremer (2016)**, flexible polymer melts deviate markedly from the Markovian FRC model because intramolecular correlation-hole and melt-packing back-folding correlations persist beyond nearest-neighbor bonds. At higher bending stiffness (``k_{\mathrm{bend}} = 4, 8``), the explicit angle potential increasingly dominates local steric packing, so ``\langle\cos\psi\rangle`` approaches ``\alpha_{13}``.

### Conformational & Dynamical Observables

1. **Internal Distances & Coil Geometry (Auhl et al. 2003):** Using minimum-image chain-walk reconstruction along each chain, we measure ``\langle l_b \rangle``, global ``\max l_b``, ``\langle R_{\mathrm{ee}}^2 \rangle``, ``\langle R_g^2 \rangle``, the Gaussian coil ratio ``\langle R_{\mathrm{ee}}^2 \rangle / \langle R_g^2 \rangle`` (ideal ``= 6.0``), internal distance scaling ``d^2(n) = \langle R^2(n)\rangle / (n \langle l_b^2\rangle)``, bond-vector autocorrelation ``C_b(s) = \langle \hat{\mathbf{b}}_m \cdot \hat{\mathbf{b}}_{m+s}\rangle``, integral persistence length ``l_p = l_b\left(\frac{1}{2} + \sum_{s\ge 1} C_b(s)\right)``, and global nematic order ``S_2 = \lambda_{\max}\!\left(\frac{3}{2}\langle \hat{\mathbf{b}}\hat{\mathbf{b}}^\top\rangle - \frac{1}{2}\mathbf{I}\right)``.
2. **Kremer–Grest Mean-Square Displacements (``g_1, g_2, g_3``):** From continuous unwrapped trajectories (with global system center-of-mass drift subtracted), averaging over the central inner monomers of each chain (beads ``48\text{–}53`` for ``N = 100``; beads ``9\text{–}12`` for ``N = 20``) and sliding multi-origin lag times:
   ```math
   g_1(t) = \left\langle \left\|\mathbf{r}_{c,b}(t_0 + t) - \mathbf{r}_{c,b}(t_0)\right\|^2 \right\rangle, \qquad g_2(t) = \left\langle \left\|[\mathbf{r}_{c,b} - \mathbf{R}_{\mathrm{CM},c}](t_0 + t) - [\mathbf{r}_{c,b} - \mathbf{R}_{\mathrm{CM},c}](t_0)\right\|^2 \right\rangle,
   ```
   ```math
   g_3(t) = \left\langle \left\|\mathbf{R}_{\mathrm{CM},c}(t_0 + t) - \mathbf{R}_{\mathrm{CM},c}(t_0)\right\|^2 \right\rangle.
   ```
   The Rouse-normalized diagnostic ``g_1(t) / t^{1/2}`` and the local logarithmic slope ``\alpha(t) = \mathrm{d}\ln g_1 / \mathrm{d}\ln t`` separate unentangled Rouse chains (which turn upward into Fickian ``t^1`` diffusion) from chains at entanglement onset (which dip below the Rouse shelf with ``\alpha(t) < 0.5`` before rebounding).

---

## 2. ParticleDynamics v1.2.0 Polymer and Checkpoint API Walkthrough

### Canonical Kremer–Grest & Semi-Flexible Forces

Passing `exclude_bonded_pairs=false` to `WCA` is required for Kremer–Grest polymers so the repulsive WCA core acts on FENE-bonded pairs as well (preventing bond collapse). Adding bending stiffness requires only appending `CosineSquaredAngleForce` and populating `Topology.angles`:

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

To resolve ``g_1(t), g_2(t), g_3(t)`` over more than four decades of lag time (``t \in [0.4, 19{,}000]\,\tau``) without writing excessive short-interval frames, Stage 1 attaches two `GSDWriter(..., write_unwrapped=true)` writers concurrently: a coarse `Every(8_000)` writer for the full ``15{,}000\,\tau`` trajectory and a short-time `Between(0, 32_000; every=80)` burst writer that stops after ``160\,\tau``, letting `run!` batch full `8_000`-step `step_many!` GPU chunks thereafter:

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

### GSD Checkpoint Restart Idiom (`ParticleSystem.from_gsd` + Unwrapped Continuity)

`ParticleSystem.from_gsd(stage1_gsd; frame=-1)` restores wrapped positions, velocities, periodic box, masses, bond topology, `metadata[:step]`, and the stored `particles/position_unwrapped` and `particles/image` chunks. During `prepare!(sim_s2)`, ParticleDynamics initializes `state(sim_s2).r{x,y,z}_unwrap` via `initialize_unwrapped_from_bonds!`, which makes each chain contiguous but resets its root periodic image to `(0, 0, 0)`. Copying the stored `position_unwrapped` array into `state(sim_s2)` immediately after `prepare!(sim_s2)` preserves periodic-image history and continuous unwrapped MSDs across the restart boundary. In ParticleDynamics v1.2.0, `rx_unwrap`, `ry_unwrap`, and `rz_unwrap` are always stored in `Float64` even when `precision=Float32`, preserving unwrapped-coordinate and MSD precision across long entangled trajectories:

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

# Restore unwrapped coordinates from checkpoint metadata (continuous periodic images)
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

- **FENE + WCA bond integrity & restart invariance (Panel a):** Across all melts (``N = 20``, ``N = 100`` Stage 1 & Stage 2, and semi-flexible ``k_{\mathrm{bend}} = 4``), the bond-length distributions collapse onto a narrow peak with ``\langle l_b \rangle = 0.9647 \pm 0.00001\,\sigma`` (KG reference ``\approx 0.97\,\sigma``). Across ``6\times 10^6`` steps of the ``N = 100`` melt, the global maximum bond length remains ``1.187\,\sigma \ll R_0 = 1.5\,\sigma`` (suppressing bond crossings), and Stage 1 and Stage 2 distributions superimpose.
- **Equilibrated ``N = 100`` internal distance plateau & FRC deviation (Panel b):** With Auhl-style correlated chain generation and rigid-chain MC pre-packing, ``\langle R^2(n) \rangle / (n \langle l_b^2 \rangle)`` rises smoothly from ``1.000`` (``n = 1``) to a plateau ``C_\infty = 1.806 \pm 0.037``, matching **Kremer & Grest (1990)** (``1.7\text{–}1.8``) and **Auhl et al. (2003)** (``1.76\text{–}1.80``). The Gaussian coil ratios are ``\langle R_{\mathrm{ee}}^2\rangle / \langle R_g^2\rangle = 6.035 \pm 0.062`` (``\Delta = +0.035 \pm 0.062``, ``+0.56\sigma`` vs. ``6.0``) for ``N = 100`` and ``6.010 \pm 0.023`` (``\Delta = +0.010 \pm 0.023``, ``+0.43\sigma``) for ``N = 20``. Note that the Markovian FRC curve evaluated with the *measured* melt cosine ``\langle\cos\psi\rangle = 0.223`` plateaus at ``C_\infty^{\mathrm{FRC}} = 1.57``, sitting ``0.232 \pm 0.037`` (``6.3\sigma``) below the melt plateau due to intramolecular correlation-hole / back-folding effects (**Hsu & Kremer 2016**).
- **Semi-flexible stiffening via `CosineSquaredAngleForce` (Panels c & d):** Turning on `CosineSquaredAngleForce(k=k_bend, theta0=pi)` across ``k_{\mathrm{bend}} = 0, 2, 4, 8`` stiffens the ``N = 20`` melt monotonically from ``C_{19} = 1.653 \to 2.525 \to 3.442 \to 4.776`` and raises the integral persistence length from ``l_p = 0.83\,\sigma`` to ``2.63\,\sigma`` while maintaining melt isotropy (``S_2 \le 0.034``). At higher stiffness (``k_{\mathrm{bend}} = 4, 8``), the explicit bending energy outweighs local melt-packing angle compression, bringing measured ``\langle\cos\psi\rangle`` close to the isolated-triplet 1–3 WCA value (``0.600`` vs. ``0.606`` at ``k = 4``; ``0.719`` vs. ``0.718`` at ``k = 8``).

### Rouse Dynamics, Entanglement Onset & Checkpoint Audit

![Rouse dynamics and entanglement onset in g1, g2, g3, Rouse-normalized g1/t^1/2 diagnostic, local scaling exponent alpha(t), and GSD checkpoint restart continuity audit](../assets/tutorials/t12_reptation_checkpoint.png)

- **Monomer & COM MSDs across 4.5 decades (Panel a):** At short times (``t \lesssim 100\,\tau``), ``g_1(t)`` for ``N = 20`` and ``N = 100`` superimpose (chain-length-independent local Rouse dynamics). Above ``t \sim 200\,\tau``, they separate:
  - The unentangled ``N = 20`` melt follows Rouse scaling (``\alpha_R = 0.559 \pm 0.001``) directly into Fickian diffusion (``\alpha_D = 0.876 \pm 0.008``, ``\alpha(g_3) = 1.026``), with center-of-mass diffusivity ``D_{\mathrm{CM}} = (3.30 \pm 0.02)\times 10^{-3}\,\sigma^2/\tau`` (``D_{\mathrm{CM}} N = 0.0661 \pm 0.0003``, ``\Delta = +0.0011 \pm 0.0003`` or ``+1.7\%`` relative to **Kremer & Grest 1990 Table II** ``D(20) = 3.25\times 10^{-3}, D N = 0.065``), while ``g_2(t)`` saturates at ``4.58\,\sigma^2``.
  - The ``N = 100`` melt (``70`` chains ``\times`` ``100`` beads, stitched across Stage 1 + Stage 2 over ``30{,}000\,\tau``) slows down below Rouse scaling (``\alpha_R = 0.489 \pm 0.003``) to a minimum effective slope **``\alpha_{\min} = 0.362 \pm 0.005``** over ``t \in [4{,}500, 10{,}500]\,\tau`` (consistent with Kremer & Grest 1990 Fig. 12 for ``N = 100``). Because ``Z = N / N_{e,\mathrm{ppa}} \approx 1.15`` (``N_{e,\mathrm{ppa}} \approx 85\text{–}87``), the chain never reaches an asymptotic ``t^{1/4}`` reptation regime.
- **Rouse-normalized diagnostic ``g_1(t)/t^{1/2}`` & local exponent ``\alpha(t)`` (Panels b & c):** While ``N = 20`` rises above its Rouse shelf into Fickian ``t^{+1/2}`` growth, ``N = 100`` exhibits a **``-26.4\%`` downturn** below its Rouse shelf (``0.545 \to 0.401``, ratio ``0.736``), reflecting sub-Rouse slowing down at the onset of entanglement. Rather than extracting a forced ``t^{1/4}`` intersection ``\tau_e`` (which is not physically well-defined at ``Z \approx 1.15`` where contour-length fluctuations and the Rouse crossover overlap), we report ``\alpha_{\min} = 0.362 \pm 0.005`` and the ``-26.4\%`` downturn directly as entanglement-onset observables.
- **GSD checkpoint restart software audit (Panel d):** Across the Stage 1 ``\to`` `ParticleSystem.from_gsd` ``\to`` Stage 2 boundary at ``t_{\mathrm{ckpt}} = 15{,}000\,\tau`` (`step = 3,000,000`), wrapped positions, velocities, unwrapped coordinates, periodic images, bond topology, and step counter reload with `0.0` discrepancy, live GPU potential energy agrees to ``5.99 \times 10^{-9}`` per bead, Stage 1 vs. Stage 2 ensemble means are statistically consistent (``\Delta T^* = 0.22\,\sigma``, ``\Delta U^*/N = 0.50\,\sigma``), and single-interval unwrapped bead displacements across ``t = 15{,}000\,\tau`` show no periodic-image jump (``1.99\,\sigma`` vs. interior fluctuations).

---

## 4. Quantitative Production Summary

Production parameters (`NVIDIA RTX A5000`, `Float32`, `BAOABFast()`, ``\rho^* = 0.85``, ``T^* = 1.0``, ``\gamma = 0.5``, ``\Delta t = 0.005\,\tau``, 8-block SEMs):
- **Short flexible (``N = 20, M = 120``, ``2{,}400`` beads):** ``800\,\tau`` eq + ``4{,}000\,\tau`` prod (``800{,}000`` steps, ``1{,}000`` GSD frames + ``200`` burst frames).
- **Entanglement-onset flexible (``N = 100, M = 70``, ``7{,}000`` beads, ``L = 20.19\,\sigma``):** ``2{,}000\,\tau`` eq + ``15{,}000\,\tau`` Stage 1 + GSD checkpoint restart + ``15{,}000\,\tau`` Stage 2 = ``30{,}000\,\tau`` (``6\times 10^6`` prod steps, ``751`` GSD frames + ``400`` burst frames). Finite-size note: ``L / R_{\mathrm{ee}} = 20.19 / 12.90 = 1.57 < 2.0``.
- **Semi-flexible (``N = 20, M = 120``, ``2{,}400`` beads):** ``k_{\mathrm{bend}} \in \{0, 2, 4, 8\}``, ``800\,\tau`` eq + ``1{,}600\,\tau`` prod (``320{,}000`` steps each).

### Conformations & Semi-Flexible Chain Stiffening

| Melt | ``k_{\mathrm{bend}}`` | ``M \times N`` | ``T^*`` | ``\langle l_b\rangle\ [\sigma]`` | ``\max l_b\ [\sigma]`` | ``\langle R_{\mathrm{ee}}^2\rangle / \langle R_g^2\rangle`` | ``C_{N-1}`` / ``C_\infty`` | ``\langle\cos\psi\rangle`` (isol. 1–3 WCA) | ``l_p^{\mathrm{int}}\ [\sigma]`` | ``S_2`` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flexible Rouse | ``0`` | ``120 \times 20`` | ``0.9943 \pm 0.0007`` | ``0.9646 \pm 0.00002`` | ``1.176`` | ``6.010 \pm 0.023`` | ``1.653 \pm 0.015`` | ``0.222`` (``0.277``) | ``0.83`` | ``0.016`` |
| Entanglement onset (S1+S2) | ``0`` | ``70 \times 100`` | ``0.9948 \pm 0.0003`` | ``0.9647 \pm 0.00001`` | ``1.187`` | ``6.035 \pm 0.062`` | ``1.806 \pm 0.037`` | ``0.223`` (``0.277``) | ``0.84`` | ``0.014`` |
| Semi-flexible | ``2`` | ``120 \times 20`` | ``0.9944 \pm 0.0011`` | ``0.9636 \pm 0.00007`` | ``1.191`` | ``6.335 \pm 0.037`` | ``2.525 \pm 0.052`` | ``0.453`` (``0.485``) | ``1.31`` | ``0.020`` |
| Semi-flexible | ``4`` | ``120 \times 20`` | ``0.9936 \pm 0.0007`` | ``0.9634 \pm 0.00003`` | ``1.157`` | ``6.529 \pm 0.050`` | ``3.442 \pm 0.041`` | ``0.600`` (``0.606``) | ``1.85`` | ``0.026`` |
| Semi-flexible | ``8`` | ``120 \times 20`` | ``0.9934 \pm 0.0012`` | ``0.9635 \pm 0.00005`` | ``1.170`` | ``6.965 \pm 0.034`` | ``4.776 \pm 0.077`` | ``0.719`` (``0.718``) | ``2.63`` | ``0.034`` |

### Software & Checkpoint Regression Checks

| Software / Regression Check | Measured (ParticleDynamics) | Expected | Status |
|---|---|---|---|
| Global max bond length ``\max l_b`` across all runs | ``1.191\,\sigma`` | ``< 1.38\,\sigma \ll R_0 = 1.5\,\sigma`` | CHECK_OK |
| GSD checkpoint reload (`ParticleSystem.from_gsd`) | ``\max\lvert\Delta\mathbf{r}\rvert = \max\lvert\Delta\mathbf{v}\rvert = \max\lvert\Delta\mathbf{r}_u\rvert = 0.0`` | `0.0`, identical `step`, `bonds`, `image` | CHECK_OK |
| Live GPU potential energy reload parity | ``\lvert\Delta U/N\rvert = 5.99\times 10^{-9}`` | ``\le 10^{-4}`` | CHECK_OK |
| Unwrapped boundary single-interval MSD continuity | ``1.99\sigma`` (``3.70`` vs. interior ``3.47\,\sigma^2``) | ``\le 3\sigma``, no periodic-image jump | CHECK_OK |

### Physical Validation & Quantitative Diagnostics

| Physical Metric / Diagnostic | Measured (ParticleDynamics) | Reference / Context | Category |
|---|---|---|---|
| Mean FENE+WCA bond length ``\langle l_b\rangle`` (``N = 100``) | ``0.96467 \pm 0.00001\,\sigma`` | ``0.962\text{–}0.978\,\sigma`` (KG 1990: ``\approx 0.97\,\sigma``) | Validation (PASS) |
| Gaussian coil ratio ``\langle R_{\mathrm{ee}}^2\rangle/\langle R_g^2\rangle`` (``N = 20`` / ``100``) | ``6.010 \pm 0.023`` (``+0.43\sigma``) / ``6.035 \pm 0.062`` (``+0.56\sigma``) | Ideal Gaussian ``= 6.0`` | Validation (PASS) |
| Internal-distance plateau ``C_\infty`` (``N = 100``) | ``1.806 \pm 0.037`` | ``1.70\text{–}1.85`` (KG 1990 ``1.7\text{–}1.8``; Auhl 2003 ``1.76\text{–}1.80``) | Validation (PASS) |
| Stage 1 ``\to`` Stage 2 ensemble continuity (``N = 100``) | ``\Delta T^* = 0.22\sigma``, ``\Delta U^*/N = 0.50\sigma`` | Statistically consistent (``< 3\sigma``) | Validation (PASS) |
| Unentangled ``N = 20`` Rouse ``\to`` Fickian slopes ``\alpha(g_1)`` | ``0.559 \pm 0.001 \to 0.876 \pm 0.008`` (``\alpha_{g_3}=1.026``) | Rouse ``\sim 0.5\text{–}0.6 \to`` Fickian ``\sim 1.0`` | Validation (PASS) |
| Entanglement-onset ``N = 100`` sub-Rouse slowing ``\alpha(g_1)`` | ``0.489 \pm 0.003 \to \alpha_{\min} = 0.362 \pm 0.005`` (``-26.4\%`` downturn) | Sub-Rouse onset at ``Z \approx 1.15`` (no ``t^{1/4}`` asymptote) | Validation (PASS) |
| Semi-flexible stiffening ``C_{19}`` (``k_{\mathrm{bend}} = 0 \to 2 \to 4 \to 8``) | ``1.653 \to 2.525 \to 3.442 \to 4.776`` (``S_2 \le 0.034``) | Monotonically increasing, isotropic | Validation (PASS) |
| Unentangled ``N = 20`` COM diffusivity ``D_{\mathrm{CM}} \cdot N`` | ``0.0661 \pm 0.0003`` (``\Delta = +0.0011 \pm 0.0003``, ``+1.7\%``) | KG 1990 Table II: ``D(20) N = 0.065`` | Diagnostic |
| Melt ``C_\infty`` vs. measured-angle FRC (``k_{\mathrm{bend}} = 0``) | ``1.806 \pm 0.037`` vs. ``C_\infty^{\mathrm{FRC}}(0.223) = 1.574`` (``\Delta = +0.232 \pm 0.037``, ``+6.3\sigma``) | Correlation-hole deviation from FRC (Hsu & Kremer 2016) | Diagnostic |
| Finite-size periodic box ratio (``N = 100, M = 70``) | ``L = 20.19\,\sigma`` vs. ``2 R_{\mathrm{ee}} = 25.80\,\sigma`` (``L / R_{\mathrm{ee}} = 1.57``) | ``L < 2 R_{\mathrm{ee}}``: possible periodic self-image interactions | Diagnostic |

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
3. R. Everaers, S. K. Sukumaran, G. S. Grest, C. Svaneborg, A. Sivasubramanian & K. Kremer, *"Rheology and microscopic topology of entangled polymeric liquids,"* *Science* **303**, 823–826 (2004).
4. S. K. Sukumaran, G. S. Grest, K. Kremer & R. Everaers, *"Identifying the primitive path mesh in entangled polymer liquids,"* *J. Polym. Sci. B: Polym. Phys.* **43**, 917–933 (2005).
5. R. S. Hoy, K. Foteinopoulou & M. Kröger, *"Topological analysis of polymeric melts: Chain-length effects and fast-converging estimators for entanglement length,"* *Phys. Rev. E* **80**, 031803 (2009).
6. M. Pütz, K. Kremer & G. S. Grest, *"What is the entanglement length in a polymer melt?"* *Europhys. Lett.* **49**, 735–741 (2000).
7. M. Doi & S. F. Edwards, *The Theory of Polymer Dynamics*, Oxford University Press (1986).
8. H.-P. Hsu & K. Kremer, *"Static and dynamic properties of large polymer melts in equilibrium,"* *J. Chem. Phys.* **144**, 154907 (2016).
