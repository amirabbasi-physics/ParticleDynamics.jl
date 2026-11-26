# Tutorial T14: Anisotropic Bilayer Membranes (`:semiisotropic` NPT + `LJPME`) & Solvated Protein Stability (`4 fs` HMR + GSD Restarts)

**Scripts:** [`tutorials/T14_bilayer_protein_npt/run.jl`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T14_bilayer_protein_npt/run.jl) · [`analyze.jl`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T14_bilayer_protein_npt/analyze.jl) · [`plot.py`](https://github.com/amirabbasi-physics/ParticleDynamics.jl/blob/main/tutorials/T14_bilayer_protein_npt/plot.py)

Modern biomolecular simulations combine anisotropic interfaces, long-range electrostatic and dispersion forces, multi-component bonded topologies, holonomic constraints, and long-horizon restartable production runs. Two canonical stress tests expose every numerical and physical weakness of an MD engine at once:

1. **Hydrated lipid bilayers under semiisotropic NPT** couple lateral membrane tension to the missing long-range ``-c_6/r^6`` Lennard-Jones dispersion tail across the aqueous–hydrocarbon interface. As demonstrated by **Wennberg, Murtola, Hess & Lindahl (2013)** and **Leonard et al. (2018)**, truncating Lennard-Jones dispersion at ``r_c = 0.90\text{ nm}`` lowers the interfacial attraction, **artificially expanding the lateral area per lipid ``A_L`` by ``\sim 5\text{–}15\%``**, thinning the phosphate-to-phosphate bilayer thickness ``D_{HH}``, and disordering the acyl-chain deuterium order parameter ``-S_{\text{CD}}(k)``. Restoring full periodic lattice dispersion with `DispersionESP` (`LJPME`) eliminates this truncation artifact while running seamlessly inside GPU-resident `:semiisotropic` molecular Monte Carlo barostat moves.
2. **Solvated folded polypeptides at ``\Delta t = 4\text{ fs}`` via Hydrogen Mass Repartitioning (HMR)** double simulation throughput by shifting ``2.016\text{ u}`` from each bonded heavy atom onto its constrained covalent hydrogen (`m_H = 3.024 u`, conserving exact molecular mass, **Hopkins et al. 2015**). Sustaining native ``\alpha``-helical structure (`Ace–Ala₁₂–Nme` in explicit TIP3P water, **Best & Hummer 2009**) at ``4\text{ fs}`` requires simultaneous sub-``10^{-6}\text{ nm}`` accuracy from analytical `:df64` `SETTLE` on water and `ConstraintClusters` (`SHAKE`/`RATTLE`) on all `67` protein ``\text{X–H}`` bonds, coupled with GPU-resident `StochasticCellRescaling` (`DeviceCRescale`) and bitwise-exact `GSDWriter` checkpoint restarts.

This capstone tutorial of Part 2 of `ParticleDynamics v1.0.0` constructs **both** biomolecular systems 100% programmatically in GROMACS units (``\text{nm}``, ``\text{kJ}\cdot\text{mol}^{-1}``, ``\text{ps}``, ``\text{u}``, ``e``) with zero external coordinate or topology downloads, showcasing:

- **Part A — Hydrated OPLS/Berger UA-DMPC Bilayer (`128` lipids + `3,328` rigid SPC/E waters = `15,872` atoms, ``323\text{ K}``, ``1\text{ bar}``):** `MonteCarloBarostat(; mode=:semiisotropic, scale=:molecules, tune=true)` coupled with `BAOABFast`, `:df64` `SETTLE`, `tune_dispersion`, automatic fused dual-mesh `(q, √c₆)` `C²-ESP` + `DispersionESP`, and a full midpoint `GSDWriter` ``\to`` `ParticleSystem.from_gsd` + `electrostatics_from_gsd` + `dispersion_from_gsd` + `restore_barostat!` restart audit.
- **Part B — Solvated All-Atom AMBER ff99SB\* ``\alpha``-Helix (`Ace–Ala₁₂–Nme`, `132` protein atoms + `1,275` rigid TIP3P waters = `3,957` atoms, ``300\text{ K}``, ``1\text{ bar}``):** `minimize!(sim; method=FIRE(...))`, full bonded terms (`HarmonicBondForce`, `HarmonicAngleForce`, `PeriodicDihedralForce`, `HarmonicImproperForce`) + AMBER 1–4 `scaled_pairs`, `ConstraintClusters.extract_hbond_constraints` + `apply_hmr`, `ConstraintClusterSpec`, `StochasticCellRescaling` (`DeviceCRescale`), `2 fs` vs. `4 fs` HMR structural/thermodynamic parity across `4.0 ns` each, and a zero-drift midpoint GSD checkpoint restart.

## Trajectory Visualization

```@raw html
<figure class="pd-media-card">
  <video autoplay loop muted playsinline controls preload="metadata">
    <source src="../assets/tutorials/t14_movie.mp4" type="video/mp4">
    <source src="../../assets/tutorials/t14_movie.mp4" type="video/mp4">
  </video>
  <figcaption><strong>Live Fresnel Studio Dashboard (T14):</strong> Side-by-side hydrated UA-DMPC lipid bilayer under semiisotropic LJPME Monte Carlo NPT (15,872 atoms, left) and 4 fs HMR solvated Ace–Ala₁₂–Nme α-helix (3,957 atoms, right), plotting live area per lipid A_L(t) against the +10.4% truncated-LJ bias and backbone RMSD(t) (<code>tutorials/render_movies.py --targets T14</code>).</figcaption>
</figure>
```

![Studio Fresnel snapshot of the hydrated UA-DMPC bilayer and solvated alpha-helix](../assets/tutorials/t14_snapshot.png)

---

## 1. Physical Models & Statistical-Mechanical Observables

### Part A — Semiisotropic Lipid Bilayer Mechanics & Lattice Dispersion

We assemble a hydrated 46-united-atom dimyristoylphosphatidylcholine (**UA-DMPC**, molar mass ``677.95\text{ u}``, twin ``\text{C}_{14}`` myristoyl acyl chains, Berger/OPLS zwitterionic choline + phosphate + glycerol-ester headgroup with Lipid14/CHARMM-balanced partial charges summing strictly to ``0.000000\,e``, planar ester carbonyl impropers, and Martin–Siepmann TraPPE-UA alkane torsions) bilayer of ``N_{\text{lip}} = 128`` lipids (``64`` per leaflet) solvated by ``3{,}328`` explicit rigid SPC/E waters (``26`` waters/lipid, giving a ``> 3.0\text{ nm}`` bulk aqueous slab separating periodic bilayer images).

Under the **semiisotropic NPT ensemble** (``P_{xy} = P_z = 1\text{ bar} = 0.0602214\text{ kJ}\cdot\text{mol}^{-1}\cdot\text{nm}^{-3}``, ``T = 323\text{ K}``), trial Monte Carlo volume moves propose independent log-lateral scaling (``L_x = L_y`` strictly coupled, ``L_z`` fixed) and log-normal scaling (``L_z`` scaled, ``L_x, L_y`` fixed), translating every lipid and rigid water molecule rigidly by its molecular center of mass (`scale=:molecules`) so intramolecular bonds and water geometry remain completely unstrained. From each bilayer snapshot centered on the circular hydrocarbon center of mass ``z_{\text{com}}``, we measure:

1. **Area per lipid:**
   ```math
   A_L = \frac{L_x L_y}{N_{\text{leaflet}}},
   ```
   which is inversely coupled to the interfacial dispersion attraction across the lipid–water boundary.
2. **Headgroup-to-headgroup thickness ``D_{HH}``:** the mean vertical separation between the upper (``z > z_{\text{com}}``) and lower (``z < z_{\text{com}}``) leaflet phosphate (`P`) planes.
3. **Acyl-chain deuterium order parameter ``-S_{\text{CD}}(k)`` (``k = \text{C2}\dots\text{C13}``):** reconstructed for each united-atom ``\text{CH}_2`` carbon from its two virtual tetrahedral ``\text{C–H}`` unit vectors ``\hat{\mathbf{u}}_{1,2}`` defined by adjacent carbons ``(k-1, k, k+1)`` (**Egberts & Berendsen 1988**):
   ```math
   -S_{\text{CD}}(k) = \frac{1}{2}\left\langle 1 - 3\cos^2\theta_k \right\rangle, \qquad \cos\theta_k = \hat{u}_{k,z}.
   ```
4. **Transmembrane number-density profiles ``\rho_\alpha(z)``** for water ``\text{O}_{\text{W}}``, phosphate ``\text{P}``, choline ``\text{N}``, and hydrocarbon tail ``\text{CH}_2/\text{CH}_3`` beads.

When Lennard-Jones dispersion is truncated and shifted at ``r_c = 0.90\text{ nm}`` (`vdw_modifier=:potential_shift`, matching GROMACS `Potential-shift-Verlet`), missing ``r > r_c`` attractive pairs between the dense hydrocarbon core (``\rho_{\text{CH}_2} \approx 35\text{ nm}^{-3}``) and aqueous interface reduce the restoring lateral tension, causing ``A_L`` to expand and ``D_{HH}`` and ``-S_{\text{CD}}`` to drop. Replacing truncated LJ with **`DispersionESP`** sums the full periodic ``-\sqrt{c_{6,ii} c_{6,jj}}/r^6`` lattice interaction (including the mandatory ``k = 0`` mode) on a ``C^2`` prolate mesh co-gridded with `ESP(continuity=:c2)`. For heterogeneous Lorentz–Berthelot pair tables (``\sigma_{\text{OW}} = 0.3166\text{ nm}`` vs. ``\sigma_{\text{CH}_2} = 0.392\text{ nm}``), the small residual ``-(c_{6,ij} - \sqrt{c_{6,ii}c_{6,jj}})/r^6`` (``\approx 3.5\%`` of mixed ``c_6``) is ``C^2``-switched smoothly to zero on ``[0.85\,r_c, r_c]`` (**Wennberg et al. 2015**), suppressing cutoff sensitivity by more than ``5\times`` compared to truncated LJ.

### Part B — All-Atom AMBER ``\alpha``-Helix (`Ace–Ala₁₂–Nme`) & `4 fs` HMR

We programmatically generate an ideal right-handed all-atom ``\alpha``-helix **``\text{Ace–Ala}_{12}\text{–Nme}``** (``\phi = -57^\circ, \psi = -47^\circ, \omega = 180^\circ``, `132` protein atoms, exact `0.0000 e` net charge) parameterized with exact AMBER ff99SB\* harmonic bonds, harmonic angles, multi-term backbone/sidechain Fourier torsions, planar peptide carbonyl and amide `HarmonicImproperForce` terms, and exact AMBER 1–4 nonbonded scaling `(i, j, 1/1.2, 0.5)` solvated in ``1{,}275`` rigid TIP3P waters (`3,957` total atoms in a cubic cell at ``300\text{ K}, 1\text{ bar}``).

Constraining all `67` protein ``\text{X–H}`` covalent bonds removes the fastest bond stretches (``\sim 3000\text{ cm}^{-1}``), leaving ``\text{X–H}`` angle bends (``\sim 1400\text{ cm}^{-1}``) as the timestep bottleneck. Following **Hopkins, Le Grand, Walker & Roitberg (2015)**, `ConstraintClusters.apply_hmr` increases every non-water hydrogen mass to ``m_{\text{H}} = 3.024\text{ u}`` while deducting the exact mass delta ``\Delta m = m_{\text{H}} - 1.008\text{ u}`` from its covalently bonded heavy atom (``\Delta M_{\text{total}} = 0.0\text{ u}``), slowing hydrogen-bending frequencies by ``\sqrt{3}`` and stabilizing ``\Delta t = 4\text{ fs}`` dynamics without altering the equilibrium configurational partition function. Structural fidelity is tracked via Kabsch-aligned backbone heavy-atom RMSD (48 atoms: ``\text{N}, \text{C}_\alpha, \text{C}, \text{O}`` of ``\text{Ala}_{1\dots 12}``), the `10` native ``(i \to i+4)`` ``\alpha``-helical backbone H-bonds (``d_{\text{ON}} < 0.35\text{ nm}`` and ``d_{\text{OH}} < 0.26\text{ nm}``), and the Ramachandran ``\alpha``-helical basin fraction ``f_\alpha`` (``\phi \in [-105^\circ, -25^\circ]``, ``\psi \in [-80^\circ, 0^\circ]``, **Best & Hummer 2009**).

---

## 2. `ParticleDynamics v1.0.0` API Walkthrough

### Part A — `:semiisotropic` MC NPT, Dual-Mesh `DispersionESP`, and `dispersion_from_gsd` Restarts

After unconstrained `FIRE` minimization (with temporary harmonic water springs and an ``0.08\text{ nm}`` core guard on water `H`, followed by exact water geometry snapping) and shared equilibration, `tune_dispersion` benchmarks candidate `DispersionESP` meshes directly on the GPU against a ``10^{-6}`` reference:

```julia
tuned = tune_dispersion(state(sim_t), DispersionESP(real_cutoff=rc);
                        target=1e-4, reference_tolerance=1e-6)
# UA_DMPC_bilayer (rc=0.90 nm): tol=1e-2, mesh=(25, 25, 28), rel_force_err=1.05e-7
# UA_DMPC_bilayer (rc=1.10 nm): tol=1e-2, mesh=(20, 20, 24), rel_force_err=1.04e-7
```

Pairing `ESP(continuity=:c2)` and `DispersionESP` without pinning conflicting meshes automatically activates `ClusterBackend`'s fused dual-mesh ``(q, \sqrt{c_6})`` spread/FFT/gather pipeline. During branch equilibration, `MonteCarloBarostat` tunes its lateral and normal move sizes adaptively (`tune=true`); for production, we freeze `log_volume_step` (`tune=false`) to guarantee strict detailed balance:

```julia
# Use vdw_modifier=:none with DispersionESP (C² prolate split vanishes smoothly at r_c
# with zero shift) and vdw_modifier=:potential_shift for truncated LJ comparisons.
forces = Force[
    LennardJones(pair_table=pt, pairs=:neighborlist,
                 neighborlist=ClusterPairList(buffer=0.12, force_accumulation=:fixed64),
                 vdw_modifier=use_ljpme ? :none : :potential_shift),
    ESP(coulomb_prefactor=138.93545764498226, real_cutoff=rc, tolerance=5e-4,
        continuity=:c2, exclusions=:none, scaled_pairs=exc4),
    # Add DispersionESP for LJPME cases (co-grids automatically with C²-ESP):
    DispersionESP(real_cutoff=rc, tolerance=5e-4),
    bonded_forces...,
]

baro_eq = MonteCarloBarostat(
    pressure=0.0602214076, kT=kB * 323.0, interval=25, log_volume_step=0.008,
    mode=:semiisotropic, scale=:molecules, tune=true, seed=UInt64(1530),
)
# ... equilibrate, read tuned_frac = barostat_diagnostics(sim).log_volume_step ...
baro_prod = MonteCarloBarostat(
    pressure=0.0602214076, kT=kB * 323.0, interval=25, log_volume_step=tuned_frac,
    mode=:semiisotropic, scale=:molecules, tune=false, seed=UInt64(1630),
)
```

At the `600 ps` midpoint of the `DispersionESP (0.90 nm)` production run, we write a single-frame GSD checkpoint (`GSDWriter`) and reconstruct a fresh Stage 2 `Simulation` cleanly via `ParticleSystem.from_gsd`, `electrostatics_from_gsd`, `dispersion_from_gsd`, and `restore_barostat!`:

```julia
# Stage 1 checkpoint flush (attach GSDWriter & prepare before snapshotting live state)
sim.writers = Writer[GSDWriter(ckpt_path; every=1, write_start=true, mode=:replace)]
prepare!(sim)
run!(sim, Stage(:bilayer_ckpt, steps=0; progress=false))

# Stage 2 reload: exact coordinates, velocities, box, C²-ESP, DispersionESP, & barostat state
sys_gsd      = ParticleSystem.from_gsd(ckpt_path; frame=-1)
esp_gsd      = electrostatics_from_gsd(ckpt_path; frame=-1)
disp_gsd     = dispersion_from_gsd(ckpt_path; frame=-1)
baro_rec_gsd = read_gsd_log(ckpt_path, "log/barostat/state"; frame=-1)

sim_s2 = Simulation(sys_s2; groups=Groups(allp), observables=[thermo], precision=:f32,
                    integrator=Integrator(dt=0.002, scheme=BAOABFast(), forces=forces_s2,
                                          methods=[Langevin(allp; gamma=12.0, kT=kT)],
                                          constraints=[rw_constr], barostat=baro_prod))
prepare!(sim_s2)
restore_barostat!(sim_s2, baro_rec_gsd)
```

> [!NOTE]
> **Langevin `gamma` convention & `DispersionESP` cutoff modifier:** In `ParticleDynamics`, `Langevin(; gamma, kT)` specifies the Stokes drag coefficient ``\gamma = m_i / \tau_i`` (in ``\text{u}\cdot\text{ps}^{-1}``), not the collision frequency ``1/\tau_i``. Heavy united-atom lipid beads (``14\text{–}31\text{ u}``) couple crisply at `gamma = 12.0` (``\tau \approx 1.2\text{–}2.6\text{ ps}``), whereas for `4 fs` HMR dynamics with un-repartitioned TIP3P water (`m_H = 1.008 u`), using `gamma = 1.0` keeps ``\gamma\Delta t / m_{\text{H}} = 0.004 \ll 1`` and avoids rotational `BAOAB`/`SETTLE` overheating while holding ``T = 300.7\text{ K}``. Likewise, pair `DispersionESP` with `vdw_modifier = :none` (the ``C^2`` prolate split already vanishes smoothly at ``r_c``) rather than `:potential_shift`.

### Part B — `extract_hbond_constraints`, `apply_hmr`, `ConstraintClusterSpec`, and `DeviceCRescale`

From the full AMBER bond topology, `ConstraintClusters.extract_hbond_constraints` automatically isolates all `67` protein ``\text{X–H}`` bonds (excluding waters handled by `:df64` `SETTLE`), and `apply_hmr` repartitions hydrogen masses to `3.024 u` with machine-precision mass conservation:

```julia
h_cons     = ConstraintClusters.extract_hbond_constraints(topo_bonds, bond_r0s, masses;
                                                          water_atoms=water_set)
masses_hmr = ConstraintClusters.apply_hmr(masses, h_cons;
                                          hydrogen_mass=3.024, water_atoms=water_set)

rw_constr = RigidWaterConstraint(waters; oh=0.09572, hh=0.15139006545247014, settle_mode=:df64)
cc_constr = ConstraintClusterSpec(h_cons; tolerance=1e-7, maxiter=100, project_initial=true)

baro = StochasticCellRescaling(
    pressure=0.0602214076, kT=kB * 300.0, compressibility=4.5e-5 / 0.0602214076,
    tau=1.0, interval=10, seed=UInt64(3002),
)
sim = Simulation(
    sys; groups=Groups(allp), observables=[thermo], precision=:f32,
    integrator=Integrator(
        dt=0.004, scheme=BAOABFast(), forces=forces_md,
        methods=[Langevin(allp; gamma=1.0, kT=kB * 300.0)],
        constraints=[rw_constr, cc_constr], barostat=baro,
    ),
)
```

At ``t = 2.0\text{ ns}`` (step `500,000`), `helix_4fs_hmr` flushes a GSD checkpoint and reloads `ParticleSystem.from_gsd` (preserving the exact HMR mass vector with ``\max|\Delta m| = 0.0\text{ u}``), `electrostatics_from_gsd`, and `restore_barostat!`, then completes Stage 2 (`2.0–4.0 ns`) seamlessly on the GPU-resident `DeviceCRescale` engine.

---

## 3. Results & Visual Verification

### Part A — Hydrated OPLS/Berger UA-DMPC Bilayer (`323 K`, `1 bar`, `1.20 ns` Production)

![Part A: Hydrated OPLS/Berger UA-DMPC Lipid Bilayer under Semiisotropic MC NPT — Truncated LJ vs. Dual-Mesh DispersionESP](../assets/tutorials/t14_bilayer_ljpme_npt.png)

- **Large truncation bias in ``A_L(t)`` & seamless GSD restart (Panels a & b):** Truncating Lennard-Jones dispersion at ``r_c = 0.90\text{ nm}`` expands the lateral area per lipid to ``A_L = 0.5780 \pm 0.0015\text{ nm}^2``, an artificial **`+10.41%` (`+0.0545 ± 0.0022 nm²`, `25.0σ`)** expansion relative to fused dual-mesh `DispersionESP` at the exact same cutoff (``r_c = 0.90\text{ nm}``: ``A_L = 0.5235 \pm 0.0016\text{ nm}^2``), reproducing the hallmark **Wennberg et al. (2013)** and **Leonard et al. (2018)** ``5\text{–}15\%`` expansion error. Extending the truncated cutoff to ``r_c = 1.20\text{ nm}`` moves monotonically toward the full-dispersion limit (``A_L = 0.5275 \pm 0.0026\text{ nm}^2``, ``+0.77\%``). Comparing `DispersionESP` at ``r_c = 0.90\text{ nm}`` vs. ``1.10\text{ nm}`` (``0.5135 \pm 0.0025\text{ nm}^2``) suppresses cutoff dependence by **``5.4\times``** down to ``1.92\%`` (attributable to the small ``3.5\%`` Lorentz–Berthelot mixed-pair residual switched on ``[0.85\,r_c, r_c]`` and slow collective area modes; static ``\Delta U(+0.5\% L_{xy})`` agrees to ``0.008\%``). Across the `0.60 ns` GSD checkpoint restart (dotted line in Panel a), `dispersion_from_gsd` and `electrostatics_from_gsd` recover exact coordinates, velocities, box, mesh, and dual-mesh status (`dr = 0.0`, `dv = 0.0`, `dbox = 0.0`, ``\text{rel}|\Delta U_{\text{live}}| = 7.82 \times 10^{-9}``) with smooth Stage 1 ``\to`` Stage 2 continuity (``\Delta A_L = 1.88\sigma``, ``\Delta D_{HH} = 1.66\sigma``, ``\Delta T = 0.46\sigma``, ``\Delta U = 1.87\sigma``).
- **Bilayer thinning & transmembrane hydration structure (Panel c):** Every simulated bilayer remains a pristine, pore-free planar ``L_\alpha`` lamella (zero water in the hydrocarbon core, zero phosphate density at the midplane, flat bulk water plateaus at ``\rho_{\text{W}} \approx 33\text{ nm}^{-3}`` out to ``\pm 3.2\text{ nm}``). Under `DispersionESP (0.90 nm)`, the symmetric phosphate peaks sit at ``D_{HH} = 3.784 \pm 0.009\text{ nm}`` (choline peaks just outside at ``\pm 2.1\text{ nm}``) and hydrocarbon core density peaks near ``37\text{ nm}^{-3}``. Truncating LJ at ``0.90\text{ nm}`` thins the bilayer by **``-0.116 \pm 0.015\text{ nm}`` (`7.8σ`)** to ``D_{HH} = 3.668 \pm 0.012\text{ nm}`` and depresses core tail density by ``\approx 13\%``.
- **Acyl-chain segmental order & exact semiisotropic breathing (Panel d & inset):** Full lattice dispersion preserves strong acyl-chain alignment along the membrane normal (``\langle -S_{\text{CD}} \rangle = 0.225 \pm 0.002`` at ``0.90\text{ nm}``, peaking at ``0.265`` near C4 and tapering cleanly toward C13), whereas `Truncated LJ (0.90 nm)` lowers ``-S_{\text{CD}}(k)`` uniformly across every carbon (``\langle -S_{\text{CD}} \rangle = 0.194 \pm 0.004``, a **`7.5σ`** drop). The inset confirms independent anisotropic box breathing (``\text{std}(L_x) = 0.0285\text{ nm}`` vs. ``\text{std}(L_z) = 0.0713\text{ nm}``) while maintaining exact lateral coupling (``\max|L_x - L_y| = 0.00\text{e}+00\text{ nm}``), balanced MC acceptance (``47\text{–}52\%``), zero intramolecular bond strain (``\max|\Delta r_{\text{bond}}| \le 0.0171\text{ nm}``), and sub-``5\times 10^{-7}\text{ nm}`` `SETTLE` precision.

### Part B — Solvated ``\alpha``-Helix (`Ace–Ala₁₂–Nme` in TIP3P, `300 K`, `1 bar`, `4.0 ns` Each)

![Part B: Solvated Ace-Ala12-Nme alpha-Helix in TIP3P Water — 2 fs vs. 4 fs HMR, Holonomic Constraints, and Zero-Drift GSD Restart](../assets/tutorials/t14_protein_hmr_restart.png)

- **Folded ``\alpha``-helix stability & exact `2 fs` vs. `4 fs` HMR structural parity (Panels a & b):** Across ``4.0\text{ ns}`` of continuous NPT production, `Ace–Ala₁₂–Nme` remains tightly folded in the native ``\alpha``-helical state under both timesteps, with virtually indistinguishable backbone heavy-atom RMSD (**`0.0456 ± 0.0014 nm`** at `2 fs` vs. **`0.0442 ± 0.0011 nm`** at `4 fs` HMR, ``|\Delta\text{RMSD}| = 0.0014\text{ nm}``), mean ``(i \to i+4)`` H-bond occupancy (**`84.1% ± 0.7%`** vs. **`83.9% ± 0.8%`**), and Ramachandran ``\alpha``-basin fraction (**`98.2% ± 0.5%`** vs. **`98.5% ± 0.3%`**, Panel b inset). Individual H-bond occupancies match quantitatively across all `10` native pairs, including high core stability (``91\text{–}94\%`` for pairs `2→6` through `6→10`) and realistic C-terminal fraying (`46.7%` vs. `43.0%` at `9→13`, **Best & Hummer 2009**).
- **Zero-drift GSD checkpoint restart & sub-``3\times 10^{-7}\text{ nm}`` holonomic accuracy (Panel c):** Splitting the `4 fs` HMR production across a `GSDWriter` ``\to`` `ParticleSystem.from_gsd` + `electrostatics_from_gsd` + `restore_barostat!` checkpoint at ``t = 2.00\text{ ns}`` yields bitwise-zero recovery error (`dr = 0.0`, `dv = 0.0`, `dbox = 0.0`, `dm = 0.0` on HMR masses, ``\text{rel}|\Delta U_{\text{live}}| = 2.37 \times 10^{-8}``) and completely continuous thermodynamics and structure across Stage 1 ``\to`` Stage 2 (``\Delta T = 0.13\sigma``, ``\Delta \rho = 0.61\sigma``, ``\Delta\text{RMSD} = 0.34\sigma``). Over all ``1{,}000{,}000`` `4 fs` steps, `:df64` `SETTLE` holds ``\max|\Delta r_{\text{OH}}| = 2.96 \times 10^{-7}\text{ nm}`` (``< 10^{-6}\text{ nm}``) and `ConstraintClusters` holds all `67` protein ``\text{X–H}`` bonds to ``\max|\Delta r_{\text{XH}}| = 2.44 \times 10^{-7}\text{ nm}`` (``< 5 \times 10^{-7}\text{ nm}``).
- **GPU NPT speedup & thermodynamic parity (Panel d):** Doubling the timestep with `4 fs` HMR (`m_H = 3.024 u`, ``|\Delta M_{\text{HMR}}| = 0.0\text{ u}``) boosts single-GPU RTX A5000 NPT throughput from **`1,746 ns/day`** (`2 fs`) to **`2,992 ns/day`** (`4 fs` HMR) — a **`1.71×` wall-clock speedup** on a `3,957`-atom solvated protein — while preserving bulk density (``\rho = 0.9807 \pm 0.0002`` vs. ``0.9767 \pm 0.0003\text{ g}\cdot\text{cm}^{-3}``, matching TIP3P at ``300\text{ K}``) and temperature (``T = 299.83 \pm 0.26\text{ K}`` vs. ``300.68 \pm 0.20\text{ K}``, ``|\Delta T| = 0.85\text{ K}``).

---

## 4. Quantitative Production Summary

Measured on an **NVIDIA RTX A5000** (`Float32`, `ClusterPairList(force_accumulation=:fixed64)`, `CompactFFT`) with 8-block standard errors of the mean.

### Part A — Hydrated UA-DMPC Bilayer (`128` lipids, `3,328` SPC/E waters, `15,872` atoms, ``323\text{ K}``, ``1\text{ bar}``, `1.20 ns` prod.)

| Configuration | ``r_c`` (nm) | Dual-Mesh | Mesh | ``A_L`` (``\text{nm}^2``) | ``D_{HH}`` (nm) | ``\langle -S_{\text{CD}} \rangle`` | ``T`` (K) | MC Acc. (``xy`` / ``z``) | ``\max\lvert\Delta r_{\text{OH}}\rvert`` (nm) | Throughput |
|---|---:|---|---|---:|---:|---:|---:|---|---:|---:|
| Truncated LJ + `C²-ESP` | 0.90 | `false` | ``35\times 35\times 40`` | ``0.5780 \pm 0.0015`` | ``3.668 \pm 0.012`` | ``0.194 \pm 0.004`` | ``322.10 \pm 0.08`` | 48.3% / 46.2% | ``4.43\times 10^{-7}`` | 986 ns/day |
| Truncated LJ + `C²-ESP` | 1.20 | `false` | ``25\times 25\times 32`` | ``0.5275 \pm 0.0026`` | ``3.826 \pm 0.019`` | ``0.229 \pm 0.003`` | ``322.12 \pm 0.08`` | 52.0% / 47.9% | ``4.83\times 10^{-7}`` | 780 ns/day |
| **Dual-mesh `DispersionESP` (S1+S2)** | **0.90** | **`true`** | **``35\times 35\times 40``** | **``0.5235 \pm 0.0016``** | **``3.784 \pm 0.009``** | **``0.225 \pm 0.002``** | **``322.01 \pm 0.09``** | **51.3% / 47.4%** | **``4.63\times 10^{-7}``** | **844 ns/day** |
| **Dual-mesh `DispersionESP`** | **1.10** | **`true`** | **``28\times 28\times 32``** | **``0.5135 \pm 0.0025``** | **``3.844 \pm 0.011``** | **``0.249 \pm 0.003``** | **``321.87 \pm 0.13``** | **49.2% / 47.2%** | **``4.29\times 10^{-7}``** | **733 ns/day** |
| *Wennberg (2013) / Leonard (2018)* | *trunc vs. LJPME* | — | — | *``+5\text{–}15\%`` trunc. expansion* | *thins on trunc.* | *drops on trunc.* | *``323\text{ K}``* | — | — | — |

### Part B — Solvated ``\alpha``-Helix `Ace–Ala₁₂–Nme` (`132` protein + `1,275` TIP3P waters, `3,957` atoms, ``300\text{ K}``, ``1\text{ bar}``, `4.0 ns` prod.)

| Configuration | ``\Delta t`` (fs) | HMR ``m_{\text{H}}`` (u) | Backbone RMSD (nm) | Native H-Bonds | Helical ``f_\alpha`` | ``\rho`` (``\text{g}\cdot\text{cm}^{-3}``) | ``T`` (K) | ``\max\lvert\Delta r_{\text{OH}}\rvert`` / ``\lvert\Delta r_{\text{XH}}\rvert`` (nm) | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard Masses | 2.0 | 1.008 | ``0.0456 \pm 0.0014`` | ``84.1\% \pm 0.7\%`` | ``98.2\% \pm 0.5\%`` | ``0.9807 \pm 0.0002`` | ``299.83 \pm 0.26`` | ``3.29\times 10^{-7}`` / ``2.37\times 10^{-7}`` | 1,746 ns/day |
| **HMR (S1 + S2 GSD restart)** | **4.0** | **3.024** | **``0.0442 \pm 0.0011``** | **``83.9\% \pm 0.8\%``** | **``98.5\% \pm 0.3\%``** | **``0.9767 \pm 0.0003``** | **``300.68 \pm 0.20``** | **``2.96\times 10^{-7}`` / ``2.44\times 10^{-7}``** | **2,992 ns/day (`1.71×`)** |
| *Hopkins (2015) / Best & Hummer (2009)* | *2 vs. 4 fs* | *1.0 vs. 3.0 u* | *Folded (``< 0.20\text{ nm}``)* | *High core, C-term fray* | *``\alpha``-basin stable* | *TIP3P ``\approx 0.98``* | *``300 \pm 1\text{ K}``* | *``< 10^{-6}`` / ``< 5\times 10^{-7}``* | *``\sim 1.7\text{–}2.0\times``* |

### Validation & GSD Checkpoint Restart Audit (`56 / 56` Checks PASS)

| Validation Metric | Measured (`ParticleDynamics v1.0.0`) | Criterion | Status |
|---|---|---|---|
| `tune_dispersion` force error (`rc = 0.90` / `1.10 nm`) | ``1.05\times 10^{-7}`` / ``1.04\times 10^{-7}`` | ``\le 1.0\times 10^{-4}`` | PASS |
| Wennberg (2013) `0.90 nm` truncated ``A_L`` expansion | ``+10.41\%`` (``+0.0545 \pm 0.0022\text{ nm}^2``, ``25.0\sigma``) | ``\ge 4.0\%``, ``\ge 5\sigma`` | PASS |
| Wennberg (2013) `1.20 nm` intermediate ordering | ``0.5235 < 0.5275 < 0.5780\text{ nm}^2`` | Strictly monotonic | PASS |
| Wennberg (2013) `0.90 nm` ``D_{HH}`` thinning & ``-S_{\text{CD}}`` rise | ``\Delta D_{HH} = -0.116\text{ nm}`` (``7.8\sigma``), ``\Delta(-S_{\text{CD}}) = +0.032`` (``7.5\sigma``) | ``\ge 3\sigma`` each | PASS |
| `DispersionESP` cutoff suppression (`0.90` vs. `1.10 nm`) | ``\vert \Delta A_L\vert  = 1.92\%``, ``\vert \Delta D_{HH}\vert  = 1.57\%`` (``5.4\times`` below trunc.) | ``< 2.5\%`` (LB residual) | PASS |
| `:semiisotropic` `scale=:molecules` invariants (all 4 bilayer runs) | ``\max\vert L_x - L_y\vert  = 0.0``, ``\max\vert \Delta r_{\text{bond}}\vert  \le 0.0171\text{ nm}``, `0` NaNs | Exact ``L_x = L_y``, unstrained | PASS |
| Bilayer GSD restart (`dispersion_from_gsd` + `electrostatics_from_gsd`) | `dr=0`, `dv=0`, `dbox=0`, `disp=true`, `elec=true`, `dual_s2=true`, ``\text{rel}\vert \Delta U\vert  = 7.82\times 10^{-9}`` | Bitwise match, ``< 10^{-4}`` | PASS |
| Bilayer Stage 1 ``\to`` Stage 2 continuity (`600 ps` checkpoint) | ``\Delta A_L = 1.88\sigma``, ``\Delta D_{HH} = 1.66\sigma``, ``\Delta T = 0.46\sigma``, ``\Delta U = 1.87\sigma`` | Zero drift | PASS |
| Helix HMR mass conservation & constraint accuracy (`67` ``\text{X–H}``) | ``\vert \Delta M\vert  = 0.0\text{ u}``, ``\max\vert \Delta r_{\text{OH}}\vert  = 2.96\times 10^{-7}``, ``\max\vert \Delta r_{\text{XH}}\vert  = 2.44\times 10^{-7}\text{ nm}`` | ``< 10^{-6}`` / ``< 5\times 10^{-7}\text{ nm}`` | PASS |
| Helix `2 fs` vs. `4 fs` HMR parity & speedup | ``\vert \Delta T\vert  = 0.85\text{ K}``, ``\vert \Delta\rho\vert  = 0.0040``, ``\vert \Delta\text{RMSD}\vert  = 0.0014\text{ nm}``, ``1.71\times`` | Parity + speedup | PASS |
| Helix GSD restart (`2.0 ns` checkpoint, HMR masses preserved) | `dr=0`, `dv=0`, `dbox=0`, `dm=0`, `elec=true`, ``\text{rel}\vert \Delta U\vert  = 2.37\times 10^{-8}``, ``\Delta T = 0.13\sigma``, ``\Delta\rho = 0.61\sigma``, ``\Delta\text{RMSD} = 0.34\sigma`` | Zero drift | PASS |

---

## 5. Running the Tutorial

```bash
# Quick GPU smoke verification (< 2 s warm GPU compute after JIT; 72 lipids + 452-water helix)
TUTORIAL_FAST=1 julia --project tutorials/T14_bilayer_protein_npt/run.jl
TUTORIAL_FAST=1 julia --project tutorials/T14_bilayer_protein_npt/analyze.jl

# Full production validation (128-lipid DMPC bilayer 4 x 1.20 ns + 3,957-atom helix 2 x 4.0 ns)
julia --project tutorials/T14_bilayer_protein_npt/run.jl
julia --project tutorials/T14_bilayer_protein_npt/analyze.jl

# Regenerate 300-DPI documentation figures
python3 tutorials/T14_bilayer_protein_npt/plot.py
```

---

## 6. Extending Beyond Classical Force Fields: External Potentials & MLIPs

All fourteen tutorials in this curriculum operate on native-Julia GPU classical force fields (nonbonded pair models, long-range `C²-ESP` electrostatics and `DispersionESP` lattice dispersion, typed bonded force fields, and holonomic constraints). Readers interested in coupling custom external fields or machine-learned interatomic potentials (MLIPs) into the same `ParticleDynamics` workflow integrators, thermostats, barostats, and GSD I/O stack should consult the [`ExternalPotentialForce` protocol in the Interactions Manual](../manual/forces.md#External-potentials-and-GPU-MLIPs) as well as the standalone bridge examples in `examples/mace/` and `examples/orb/`.

---

## References

1. C. L. Wennberg, T. Murtola, B. Hess & E. Lindahl, *"Lennard-Jones lattice summation in bilayer simulations has critical effects on surface tension and lipid properties,"* *J. Chem. Theory Comput.* **9**, 3527–3537 (2013).
2. C. L. Wennberg, T. Murtola, S. Páll, M. J. Abraham, B. Hess & E. Lindahl, *"Direct-space corrections enable fast and accurate Lorentz–Berthelot combination rule Lennard-Jones lattice summation,"* *J. Chem. Theory Comput.* **11**, 5737–5746 (2015).
3. A. N. Leonard, A. C. Simmonett, F. C. Pickard IV, J. Huang, R. M. Venable, J. B. Klauda, B. R. Brooks & R. W. Pastor, *"Comparison of additive and polarizable models with explicit treatment of long-range Lennard-Jones interactions using alkane simulations,"* *J. Chem. Theory Comput.* **14**, 948–958 (2018).
4. O. Berger, O. Edholm & F. Jähnig, *"Molecular dynamics simulations of a fluid bilayer of dipalmitoylphosphatidylcholine at full hydration, constant pressure, and constant temperature,"* *Biophys. J.* **72**, 2002–2013 (1997).
5. E. Egberts & H. J. C. Berendsen, *"Molecular dynamics simulation of a smectic liquid crystal with atomic detail,"* *J. Chem. Phys.* **89**, 3718–3732 (1988).
6. N. Kučerka, Y. Liu, N. Chu, H. I. Petrache, S. Tristram-Nagle & J. F. Nagle, *"Structure of fully hydrated fluid phase DMPC and DLPC lipid bilayers using X-ray scattering from oriented multilamellar arrays and from unilamellar vesicles,"* *Biophys. J.* **88**, 2626–2637 (2005).
7. C. W. Hopkins, S. Le Grand, R. C. Walker & A. E. Roitberg, *"Long-time-step molecular dynamics through hydrogen mass repartitioning,"* *J. Chem. Theory Comput.* **11**, 1864–1874 (2015).
8. R. B. Best & G. Hummer, *"Optimized molecular dynamics force fields applied to the helix–coil transition of polypeptides,"* *J. Phys. Chem. B* **113**, 9004–9015 (2009).
9. V. Hornak, R. Abel, A. Okur, B. Strockbine, A. Roitberg & C. Simmerling, *"Comparison of multiple Amber force fields and development of improved protein backbone parameters,"* *Proteins* **65**, 712–725 (2006).
10. M. Bernetti & G. Bussi, *"Pressure control using stochastic cell rescaling,"* *J. Chem. Phys.* **153**, 114107 (2020).
11. S. Miyamoto & P. A. Kollman, *"SETTLE: An analytical version of the SHAKE and RATTLE algorithm for rigid water models,"* *J. Comput. Chem.* **13**, 952–962 (1992).
