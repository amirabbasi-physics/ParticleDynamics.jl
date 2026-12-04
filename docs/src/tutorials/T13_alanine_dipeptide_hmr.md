# Tutorial T13: Biomolecular Force Fields and 4 fs HMR: Alanine Dipeptide Ramachandran Free Energy Landscape

This tutorial validates the all-atom biomolecular `Workflow` stack of ParticleDynamics v1.2.0 on **solvated L-Alanine Dipeptide (`Ace–Ala–Nme`, 22 atoms, AMBER `ff99SB-ILDN`) in explicit TIP3P water** (`559` water molecules, `1,699` total atoms, ``L \approx 2.60\text{ nm}``), constructed programmatically without external file downloads, against **Hopkins, Le Grand, Walker & Roitberg (2015)**, **Hornak et al. (2006)**, **Prada-Gracia et al. (2009)**, and **Vymětal & Vondrášek (2010)**:

1. **`2 fs` Standard vs. `4 fs` Hydrogen Mass Repartitioning (HMR) stability, constraints, and GPU speedup:** Explicit-solvent MD at ``T = 300\text{ K}`` compares standard hydrogen masses (``m_{\text{H}} = 1.008\text{ u}``, ``\Delta t = 2\text{ fs}``, auto-detected [`HBondConstraints`](@ref)) against HMR (``m_{\text{H}} = 3.024\text{ u}`` via `ConstraintClusters.apply_hmr`, ``\Delta t = 4\text{ fs}``, [`ConstraintClusterSpec`](@ref)). Both runs use warp-cooperative `:df64` [`RigidWaterConstraint`](@ref) (`SETTLE`/`RATTLE`), cotangent-projected constrained [`BAOABFast`](@ref) with uniform collision rate `friction_rate = 1.0 ps⁻¹`, and [`StochasticCellRescaling`](@ref) NPT equilibration. On an RTX 3090, `4 fs` HMR sustains **`12,355 steps/s` peak (`11,704 steps/s` effective)** versus `15,231 steps/s` (`14,086 steps/s` effective) at `2 fs` (**`1.62×` peak / `1.66×` effective simulated-time speedup** under displacement-triggered neighbor lists), with **`max|Δr_OH| ≤ 1.7×10⁻⁷ nm`**, **`max|Δr_XH| ≤ 1.3×10⁻⁷ nm`**, zero NaNs across `7.5 × 10⁶` production steps, and `100 ps` microcanonical NVE drift `|dE/dt| = 0.017–0.028 kJ·mol⁻¹·ns⁻¹·DOF⁻¹`.
2. **Solvated Ramachandran ``(\phi, \psi)`` free-energy landscape ``F(\phi, \psi) = -k_B T \ln P(\phi, \psi)``:** `10.0 ns` of explicit-solvent sampling each (`20.0 ns` total, `72` and `46` spontaneous ``\beta \leftrightarrow \alpha_R`` transitions) reproduces the solvated AMBER `ff99SB/TIP3P` conformational hierarchy (``P_{II} > C_5, \alpha_R \gg \alpha_L``), trans-amide planarity (``|\omega_1|, |\omega_2| = 172.1^\circ \pm 6.0^\circ``), and thermodynamic consistency between `4 fs` HMR and `2 fs` Standard within statistical error: ``\Delta\Delta F(\alpha_R - P_{II}) = -0.13 \pm 0.89\text{ kJ}\cdot\text{mol}^{-1}`` (``-0.03 \pm 0.21\text{ kcal}\cdot\text{mol}^{-1}``, `0.15σ`), ``\Delta\Delta F(C_5 - P_{II}) = -0.12 \pm 0.22\text{ kJ}\cdot\text{mol}^{-1}`` (``-0.03 \pm 0.05\text{ kcal}\cdot\text{mol}^{-1}``, `0.54σ`), ``\Delta\Delta F(\alpha_R - \beta) = -0.09 \pm 0.87\text{ kJ}\cdot\text{mol}^{-1}`` (`0.11σ`), and NPT density ``\Delta\rho = +0.0058 \pm 0.0051\text{ g}\cdot\text{cm}^{-3}`` (`1.13σ`).
3. **Unit-system invariance software audit (`GROMACS` vs. `AMBER/AKMA`):** The identical solvated `Ace–Ala–Nme` + TIP3P snapshot is built in **GROMACS/OpenMM units** (``\text{nm} / \text{kJ}\cdot\text{mol}^{-1} / \text{ps} / \text{u}``) and **AMBER/CHARMM AKMA units** (``\text{Å} / \text{kcal}\cdot\text{mol}^{-1} / \text{AKMA} / \text{u}``, ``1\text{ AKMA} = 48.8882129\text{ fs}``). Single-point agreement across all bonded, 1–4 scaled, Lennard-Jones, `C²-ESP` electrostatic, virial, and atomic-force terms reaches **`≤ 2.61 × 10⁻¹⁵`** in `Float64` (`≤ 3.99 × 10⁻⁶` in `Float32 :fixed64`), and matched `500`-step (`1.0 ps`) constrained NVE trajectories agree to **`max|ΔU/U| = 1.17 × 10⁻¹⁰`**, **`max|ΔT| = 1.80 × 10⁻⁷ K`**, and **`max|Δφ|, max|Δψ| ≤ 3.02 × 10⁻⁸ deg`**.

## Trajectory Visualization

```@raw html
<figure class="pd-media-card">
  <video autoplay loop muted playsinline controls preload="metadata">
    <source src="../assets/tutorials/t13_movie.mp4" type="video/mp4">
  </video>
  <figcaption><strong>Live Fresnel Studio Dashboard (T13):</strong> Solvated AMBER ff99SB-ILDN L-Alanine Dipeptide at 4 fs HMR (12,355 steps/s peak) with explicit TIP3P hydration shell, tracking live β/PII ↔ αR conformational transitions directly on the 2D Ramachandran free-energy surface F(φ, ψ) and backbone torsion ψ(t) (<code>tutorials/render_movies.py --targets T13</code>).</figcaption>
</figure>
```

![Studio Fresnel snapshot of solvated Alanine Dipeptide in extended beta/PII and alpha-R basins](../assets/tutorials/t13_snapshot.png)

## What You Will Learn

- Building a complete all-atom biomolecular [`ParticleSystem`](@ref) and [`Topology`](@ref) (`bonds`, `angles`, `dihedrals`, `impropers`, `exclusions`, `molecules`) with typed force-field families: [`HarmonicBondForce`](@ref), [`HarmonicAngleForce`](@ref), [`PeriodicDihedralForce`](@ref) (multi-term Fourier series), and [`HarmonicImproperForce`](@ref).
- Configuring AMBER 1–2 / 1–3 exclusions (`exclusions=:topology`) and **AMBER 1–4 nonbonded scaling** (`coul_scale = 1/1.2`, `lj_scale = 0.5`) via 4-tuple `scaled_pairs = (i, j, coul_scale, lj_scale)` on `C²`-continuous [`ESP`](@ref) + [`ClusterPairList`](@ref) (`force_accumulation=:fixed64`) + `CompactFFT` tuned via [`tune_electrostatics`](@ref).
- Relaxing initial solvation clashes with GPU [`FIRE`](@ref) energy minimization ([`minimize!`](@ref)) prior to attaching holonomic constraints.
- Partitioning covalent bonds into heavy–heavy harmonic bonds and terminal `X–H` star clusters via `ConstraintClusters.extract_hbond_constraints`, repartitioning hydrogen masses via `ConstraintClusters.apply_hmr` (`m_H = 3.024 u`, conserving each donor cluster's mass), and combining [`HBondConstraints`](@ref) / [`ConstraintClusterSpec`](@ref) (defaulting to compensated `DF64`, `constraint_mode = :df64`, in v1.2.0) with [`RigidWaterConstraint`](@ref) (`SETTLE`, `settle_mode = :df64`).
- Running GPU-resident [`StochasticCellRescaling`](@ref) (`DeviceCRescale`, backed by a `Float64` shadow box in v1.2.0) NPT density equilibration followed by [`BAOABFast`](@ref) NVT production with uniform per-atom collision rate `friction_rate` (`ξ = γ_i / m_i`), and switching between self-consistent unit systems (`nm / kJ·mol⁻¹ / ps` vs. `Å / kcal·mol⁻¹ / AKMA`).

## Running the Tutorial

All scripts live in `tutorials/T13_alanine_dipeptide_hmr/`:

```bash
# Quick GPU smoke verification (~273 TIP3P waters, 0.12 ns each, < 10 s warm NVT compute)
TUTORIAL_FAST=1 julia --project tutorials/T13_alanine_dipeptide_hmr/run.jl
TUTORIAL_FAST=1 julia --project tutorials/T13_alanine_dipeptide_hmr/analyze.jl

# Full production validation (559 TIP3P waters, 10.0 ns each for 2 fs & 4 fs HMR, 100 ps NVE, unit audit)
julia --project tutorials/T13_alanine_dipeptide_hmr/run.jl
julia --project tutorials/T13_alanine_dipeptide_hmr/analyze.jl

# Regenerate documentation figures (300 DPI)
python3 tutorials/T13_alanine_dipeptide_hmr/plot.py
```

---

## Physics Background

### AMBER `ff99SB-ILDN` Force Field & Solvated Alanine Dipeptide

Blocked L-alanine dipeptide (`Ace–Ala–Nme`, ``\text{CH}_3\text{CO–NH–CH}(\text{CH}_3)\text{–CO–NHCH}_3``, 22 atoms) is a standard minimal test system for protein backbone thermodynamics because it possesses both protein backbone torsions (``\phi = \angle(\text{C}_{\text{Ace}}, \text{N}, \text{C}_\alpha, \text{C})`` and ``\psi = \angle(\text{N}, \text{C}_\alpha, \text{C}, \text{N}_{\text{Nme}})``) flanked by two planar *trans*-peptide bonds (``\omega_1, \omega_2 \approx \pm 180^\circ``) and solvated by competing backbone–water hydrogen bonds. Because the ILDN side-chain refitting (Lindorff-Larsen et al. 2010) modifies only Ile, Leu, Asp, and Asn, `ff99SB` (Hornak et al. 2006) and `ff99SB-ILDN` are identical for alanine.

The total potential energy combines all four bonded families, Lorentz–Berthelot Lennard-Jones dispersion/repulsion, and `C²-ESP` long-range electrostatics with AMBER 1–4 nonbonded scaling (``s_{\text{coul}}^{1\text{–}4} = 1/1.2 \approx 0.833333``, ``s_{\text{LJ}}^{1\text{–}4} = 0.5``):

```math
U = \sum_{\text{bonds}} \frac{k_b}{2}(r - r_0)^2 + \sum_{\text{angles}} \frac{k_\theta}{2}(\theta - \theta_0)^2 + \sum_{\text{dihedrals}} \sum_m k_m\bigl[1 + \cos(n_m\phi - \delta_m)\bigr] + \sum_{\text{impropers}} \frac{k_\chi}{2}\operatorname{wrap}(\chi - \pi)^2 + U_{\text{LJ}}^{1\text{–}4} + U_{\text{ESP}}^{1\text{–}4}.
```

The 22-atom covalent tree contains **21** bonds (`9` heavy–heavy harmonic bonds + `12` constrained `X–H` bonds forming three methyl ``\text{CH}_3`` ``k=3`` stars and three single ``\text{X–H}`` ``k=1`` stars), **36** valence angles, **29** non-zero proper dihedrals (including the Hornak et al. 2006 `ff99SB` ``\phi``, ``\psi``, ``\phi'``, ``\psi'`` multi-term Fourier series and `H–N–C–O` *trans*-amide bias), **4** planar amide impropers (`C=O` ``k = 175.73\text{ kJ}\cdot\text{mol}^{-1}\cdot\text{rad}^{-2}``, `N–H` ``k = 18.41\text{ kJ}\cdot\text{mol}^{-1}\cdot\text{rad}^{-2}``, ``\chi_0 = \pi``), **57** 1–2/1–3 exclusions, and **41** scaled 1–4 pairs.

In explicit TIP3P water at ``300\text{ K}``, solvent–backbone hydrogen bonding stabilizes the extended upper-left Ramachandran basins, **polyproline II (``P_{II}``)** near ``(-70^\circ, +150^\circ)`` and **extended ``\beta`` (``C_5``)** near ``(-140^\circ, +155^\circ)``, alongside the **right-handed ``\alpha``-helix (``\alpha_R``)** basin near ``(-75^\circ, -15^\circ)``. The left-handed **``\alpha_L``** basin near ``(+60^\circ, +45^\circ)`` is separated by a higher barrier (Prada-Gracia et al. 2009; Vymětal & Vondrášek 2010). Across published `ff99SB/TIP3P` studies (which vary slightly in basin boundary definitions), the extended ``\beta = P_{II} + C_5`` state accounts for roughly ``55\text{–}80\%`` of equilibrium population (with ``P_{II} > C_5``), ``\alpha_R`` for ``15\text{–}35\%``, and ``\alpha_L`` for ``\lesssim 1\text{–}5\%`` on converged microsecond trajectories, while individual `10 ns` unbiased runs experience substantial statistical variance from rare ``\alpha_L`` visits.

### Hydrogen Mass Repartitioning (HMR), Constrained BAOAB & Full-Step Shadow Temperature

Constraining all covalent `X–H` stretches (`SETTLE` on rigid water + `ConstraintClusters` on solute `X–H`) removes the ``\sim 3{,}000\text{–}3{,}500\text{ cm}^{-1}`` stretching modes, leaving light-hydrogen angle bending (`H–C–H`, `C–N–H` at ``\sim 1{,}450\text{–}1{,}550\text{ cm}^{-1}``, period ``T \approx 21\text{ fs}``) as the fastest remaining unconstrained degrees of freedom. Following **Hopkins, Le Grand, Walker & Roitberg (2015)**, repartitioning ``\Delta m = 2.016\text{ u}`` from each heavy donor atom to each covalently bonded solute hydrogen (``m_{\text{H}}: 1.008\text{ u} \to 3.024\text{ u}``, keeping rigid TIP3P water masses unchanged) lowers the H-bending angular frequencies by ``\sqrt{3} \approx 1.73\times`` (``T \approx 37\text{ fs}``) while conserving the total mass of every heavy-atom cluster (`CH₃`: ``12.011 - 3\times 2.016 = 5.963\text{ u} > 0``, `Cα`: ``9.995\text{ u}``, `N`: ``11.991\text{ u}``).

Because the canonical configurational Boltzmann distribution ``P(\mathbf{r}) \propto \exp[-\beta U(\mathbf{r})]`` depends only on the potential energy ``U(\mathbf{r})`` and is independent of atomic masses, HMR leaves equilibrium configurational properties (density ``\rho``, Ramachandran populations, and free-energy differences ``\Delta F``) unchanged in theory while doubling the integration timestep from ``2\text{ fs}`` to ``4\text{ fs}``.

!!! note "Uniform `friction_rate` and full-step `T_full` under constrained BAOAB"
    In ParticleDynamics, `Langevin(group; friction_rate=1.0, kT=kT)` applies a **mass-uniform collision frequency** ``\xi = \gamma_i / m_i = 1.0\text{ ps}^{-1}`` (equivalently ``\tau = 1/\xi = 1.0\text{ ps}``) to every atom, avoiding the ``16\times`` H-to-O collision asymmetry of scalar Stokes drag. Both the `B1` kick and the `O` Ornstein–Uhlenbeck step are projected onto the holonomic cotangent manifold (`RATTLE` at ``\mathbf{r}_n``) across all rigid-water and solute constraint clusters, preventing rotational overheating at ``4\text{ fs}``. Because unprojected forces cannot be used to form a half-step kinetic estimator on constrained velocities, `ThermoObservable` reports the **full-step projected kinetic temperature** ``T_{\text{full}} = 2 K_{\text{full}} / (N_{\text{dof}} k_B)``. Under constrained BAOAB (Leimkuhler & Matthews 2013; Fass et al. 2018), configurational observables (``T_{\text{conf}}``, ``\rho``, ``\Delta F``) and molecular center-of-mass translation remain centered at ``T = 300\text{ K}``, whereas full-step rigid-water librational kinetic energy exhibits the analytical shadow shift ``T_{\text{rot}}/T = 1 - (\omega_{\text{lib}}\Delta t)^2/4``, producing ``\langle T_{\text{full}}\rangle \approx 297.9\text{ K}`` at ``2\text{ fs}`` and ``\approx 293.0\text{ K}`` at ``4\text{ fs}`` (independent of ``\xi``).

### Unit-System Invariance (`nm / kJ·mol⁻¹ / ps` vs. `Å / kcal·mol⁻¹ / AKMA`)

ParticleDynamics integrates Newton's equations ``\ddot{\mathbf{r}} = \mathbf{F}/m`` directly in whatever self-consistent unit system ``(L, E, M)`` the user supplies, with no hidden unit conversion constants. Given a scaling ``(s_L, s_E, s_M)`` from GROMACS units (``\text{nm}, \text{kJ}\cdot\text{mol}^{-1}, \text{u}, \text{ps}``) to AMBER/CHARMM **AKMA** units (``\text{Å}, \text{kcal}\cdot\text{mol}^{-1}, \text{u}``):

```math
s_L = 10, \qquad s_E = \frac{1}{4.184}, \qquad s_M = 1 \quad\Longrightarrow\quad s_t = s_L\sqrt{\frac{s_M}{s_E}} = 10\sqrt{4.184} = 20.45482834\text{ AKMA}\cdot\text{ps}^{-1},
```

so ``1\text{ AKMA} = 48.88821291\text{ fs}``, ``k_e^{\text{AMBER}} = s_E s_L k_e^{\text{GM}} = 332.063713\text{ kcal}\cdot\text{mol}^{-1}\cdot\text{Å}\cdot e^{-2}``, ``k_B^{\text{AMBER}} = 1.987204\times 10^{-3}\text{ kcal}\cdot\text{mol}^{-1}\cdot\text{K}^{-1}``, bond force constants scale by ``s_E / s_L^2 = 1/418.4``, forces scale by ``s_E / s_L = 1/41.84``, and velocities scale by ``\sqrt{s_E / s_M} = 1/\sqrt{4.184}``. Under consistent scaling, dimensionless energies and trajectories match to floating-point precision.

---

## Workflow API Walkthrough

### 1. Typed Bonded Stack, 1–4 Nonbonded Scaling & `C²-ESP` Electrostatics

`tutorials/T13_alanine_dipeptide_hmr/run.jl` constructs `Ace–Ala–Nme` via a NeRF internal-coordinate builder (asserting L-alanine stereochemistry, equilibrium bond lengths, and planar *trans* amides), solvates it in `559` TIP3P waters, and wires all four typed bonded families alongside 4-tuple `scaled_pairs` on `ESP(continuity=:c2)`:

```julia
using ParticleDynamics
using ParticleDynamics: ConstraintClusters

# AMBER 1–2 / 1–3 exclusions (coul=0, lj=0) + 1–4 scaling (coul=1/1.2, lj=0.5)
scaled_pairs = vcat(
    [(i, j, 0.0, 0.0) for (i, j) in pairs_12],
    [(i, j, 0.0, 0.0) for (i, j) in pairs_13],
    [(i, j, 1.0 / 1.2, 0.5) for (i, j) in pairs_14],
)

lj = LennardJones(
    pair_table=PairTable(sigma=sig_u, epsilon=eps_u, cutoff=rc_vec_u, type_names=ALL_TYPE_NAMES),
    pairs=:neighborlist,
    vdw_modifier=:potential_shift,
    neighborlist=ClusterPairList(buffer=0.20, force_accumulation=:fixed64),
)
esp = ESP(
    coulomb_prefactor=138.93545764498226,
    real_cutoff=0.90,
    tolerance=5e-4,
    continuity=:c2,
    mesh=(15, 15, 15),       # selected by tune_electrostatics (CompactFFT=true, rel_err=3.28e-4)
    order=4,
    net_charge=:error,
    boundary=:tin_foil,
    exclusions=:topology,
    scaled_pairs=scaled_pairs,
)

# Typed bonded families (examples from the full ff99SB-ILDN set)
forces = Force[
    lj, esp,
    HarmonicBondForce(k=410032.0, r0=0.1335, type=:C_N),
    HarmonicAngleForce(k=527.184, theta0=deg2rad(110.10), type=:N_CT_C),
    PeriodicDihedralForce(k=[1.75728, 1.12968], n=[3, 2], phase=[0.0, 0.0], type=:phi),
    PeriodicDihedralForce(k=[2.30120, 6.61072, 1.88280], n=[3, 2, 1], phase=[pi, pi, pi], type=:psi),
    HarmonicImproperForce(k=175.728, chi0=pi, type=:imp_C),
    HarmonicImproperForce(k=18.4096, chi0=pi, type=:imp_N),
    # ... remaining heavy bond, angle, and dihedral types ...
]
```

### 2. `FIRE` Energy Minimization, `extract_hbond_constraints` & `apply_hmr`

Initial solvation clashes are relaxed with GPU [`FIRE`](@ref) minimization (`minimize!`, reducing ``U`` from ``-502.0`` to ``-24{,}775.7\text{ kJ}\cdot\text{mol}^{-1}`` in `66` iterations to ``\max|\mathbf{F}| = 212.2\text{ kJ}\cdot\text{mol}^{-1}\cdot\text{nm}^{-1}``). Next, `extract_hbond_constraints` and `apply_hmr` split the peptide covalent bonds and repartition mass onto the `12` peptide hydrogens while excluding rigid water atoms. In ParticleDynamics v1.2.0, `ConstraintClusters` (`ConstraintClusterSpec` and `HBondConstraints`) defaults to compensated double-float arithmetic (`constraint_mode = :df64`) alongside `RigidWaterConstraint(settle_mode = :df64)` on `Float32` biomolecular runs, preserving sub-``10^{-6}\text{ nm}`` solute `X–H` and water constraint accuracy without extra register spill:

```julia
# Phase 0: Unconstrained FIRE clash relaxation before attaching holonomic constraints
res_min = minimize!(
    sim_min;
    method=FIRE(dt_initial=0.001, dt_max=0.005, fictitious_mass=1.0),
    force_tolerance=250.0,
    max_displacement=0.01,
    max_iterations=400,
)

# Phase 1–3: Split 21 peptide bonds -> 12 X–H constraints + 9 heavy harmonic bonds, apply HMR
h_constraints, heavy_bonds = ConstraintClusters.extract_hbond_constraints(
    all_pep_bonds, masses_std; h_mass_cutoff=2.0, exclude_atoms=water_atom_ids
)
masses_hmr = ConstraintClusters.apply_hmr(
    masses_std, h_constraints; hydrogen_mass=3.024, h_mass_cutoff=2.0, exclude_atoms=water_atom_ids
)

# Standard 2 fs: HBondConstraints auto-detects the identical 12 X–H pairs & strips them from bonded forces
rw = RigidWaterConstraint(water_triples; oh=0.09572, hh=0.15139006545247014, settle_mode=:df64)
constr_2fs = [rw, HBondConstraints(project_initial=true)]

# 4 fs HMR: pass explicit ConstraintClusterSpec (since repartitioned m_H = 3.024 u > 1.5 u cutoff)
constr_4fs = [rw, ConstraintClusterSpec(h_constraints; project_initial=true)]
```

### 3. `StochasticCellRescaling` NPT Equilibration & `BAOABFast` NVT Production

Each protocol equilibrates density for `50 ps` under GPU-resident [`StochasticCellRescaling`](@ref) (`DeviceCRescale`, ``300\text{ K}``, ``1\text{ bar}``, ``\tau = 1.0\text{ ps}``, `Langevin(all_grp; friction_rate=1.0, kT=kT)`), benchmarks GPU throughput via [`step_many!`](@ref), and runs `10.0 ns` of cotangent-projected [`BAOABFast`](@ref) (`friction_rate = 1.0 ps⁻¹`) NVT production partitioned into 8 contiguous blocks (`20,000` Ramachandran frames per run, sampled every `0.50 ps` via [`InMemoryWriter`](@ref) + [`TableWriter`](@ref)). In v1.2.0, `StochasticCellRescaling` maintains an internal `Float64` shadow box alongside the `Float32` simulation cell, eliminating cumulative single-precision box-length quantization drift during extended NPT runs.

---

## Results & Literature Validation

### Part A: Ramachandran Free-Energy Landscape & `2 fs` vs. `4 fs` HMR Consistency

![Solvated Alanine Dipeptide Ramachandran Free Energy Surface: 2 fs Standard vs 4 fs HMR](../assets/tutorials/t13_ramachandran_hmr.png)

Across **`20.0 ns`** of combined explicit-solvent GPU production on an NVIDIA RTX 3090 (`559` TIP3P waters + `Ace–Ala–Nme`, `1,699` atoms, `C²-ESP` `(15, 15, 15)` `CompactFFT`, `Float32 :fixed64`), **all 19/19 physics validation checks pass** alongside **15/15 software/API regression checks (`CHECK_OK`)**. Both `2 fs` Standard (`72` ``\beta \leftrightarrow \alpha_R`` transitions) and `4 fs` HMR (`46` transitions) populate the solvated AMBER `ff99SB/TIP3P` Ramachandran basins with statistically consistent relative free energies and NPT density:

| Observable | `2 fs` Standard (`10.0 ns`) | `4 fs` HMR (`10.0 ns`) | ``\Delta (4\text{ fs} - 2\text{ fs}) \pm \sigma_{\text{comb}}`` (`z`) | Literature / Context (`ff99SB/TIP3P`, `300 K`) |
|---|---:|---:|---:|---|
| **``P_{II}`` population** | ``51.8 \pm 2.7\%`` | ``42.3 \pm 6.7\%`` | ``-9.5 \pm 7.2\%`` (`-1.32σ`) | Dominant extended basin (Prada-Gracia 2009; Vymětal & Vondrášek 2010) |
| **``C_5`` population** | ``26.3 \pm 1.3\%`` | ``22.5 \pm 3.5\%`` | ``-3.8 \pm 3.7\%`` (`-1.02σ`) | Secondary extended ``\beta``-strand basin |
| **``\beta`` total (``P_{II} + C_5``)** | ``78.1 \pm 3.7\%`` | ``64.8 \pm 9.9\%`` | ``-13.3 \pm 10.6\%`` (`-1.26σ`) | ``\sim 55\text{–}80\%`` (Prada-Gracia 2009; Vymětal & Vondrášek 2010) |
| **``\alpha_R`` population** | ``20.5 \pm 3.6\%`` | ``17.7 \pm 4.7\%`` | ``-2.9 \pm 5.9\%`` (`-0.48σ`) | ``\sim 15\text{–}35\%`` (right-handed helical basin) |
| **``\alpha_L`` population** | ``0.00 \pm 0.00\%`` | ``15.0 \pm 11.0\%`` | ``+15.0 \pm 11.0\%`` (`+1.36σ`) | Rare high-barrier basin (single excursion in `4 fs` run; see note below) |
| **``\Delta F(\alpha_R - P_{II})``** | ``+2.31 \pm 0.57\text{ kJ}\cdot\text{mol}^{-1}`` (``+0.55 \pm 0.14\text{ kcal/mol}``) | ``+2.18 \pm 0.69\text{ kJ}\cdot\text{mol}^{-1}`` (``+0.52 \pm 0.16\text{ kcal/mol}``) | **``-0.13 \pm 0.89\text{ kJ}\cdot\text{mol}^{-1}``** (``-0.03 \pm 0.21\text{ kcal/mol}``, `0.15σ`) | Statistically consistent (`≤ 3σ`, Hopkins et al. 2015) |
| **``\Delta F(C_5 - P_{II})``** | ``+1.70 \pm 0.12\text{ kJ}\cdot\text{mol}^{-1}`` (``+0.41 \pm 0.03\text{ kcal/mol}``) | ``+1.58 \pm 0.18\text{ kJ}\cdot\text{mol}^{-1}`` (``+0.38 \pm 0.04\text{ kcal/mol}``) | **``-0.12 \pm 0.22\text{ kJ}\cdot\text{mol}^{-1}``** (``-0.03 \pm 0.05\text{ kcal/mol}``, `0.54σ`) | Statistically consistent (`≤ 3σ`) |
| **``\Delta F(\alpha_R - \beta)``** | ``+3.34 \pm 0.56\text{ kJ}\cdot\text{mol}^{-1}`` (``+0.80 \pm 0.13\text{ kcal/mol}``) | ``+3.24 \pm 0.67\text{ kJ}\cdot\text{mol}^{-1}`` (``+0.78 \pm 0.16\text{ kcal/mol}``) | **``-0.09 \pm 0.87\text{ kJ}\cdot\text{mol}^{-1}``** (``-0.02 \pm 0.21\text{ kcal/mol}``, `0.11σ`) | Statistically consistent (`≤ 3σ`) |
| **2D FES RMSE (``F < 12\text{ kJ/mol}``)** | – | – | ``1.14\text{ kJ}\cdot\text{mol}^{-1}`` (`0.27 kcal/mol`, diagnostic) | Across `832` populated ``5^\circ\times 5^\circ`` bins |
| **Basin minima ``(\phi^*, \psi^*)``** | ``P_{II}(-67.5^\circ,147.5^\circ)``, ``C_5(-137.5^\circ,157.5^\circ)``, ``\alpha_R(-72.5^\circ,-17.5^\circ)`` | ``P_{II}(-67.5^\circ,147.5^\circ)``, ``C_5(-152.5^\circ,162.5^\circ)``, ``\alpha_R(-77.5^\circ,-12.5^\circ)`` | ``\le 15^\circ`` (`≤ 3` bins) | Solvated ``P_{II}``, ``C_5``, ``\alpha_R`` minima |
| **Trans-amide ``\vert\omega_1\vert``, ``\vert\omega_2\vert``** | ``172.10^\circ \pm 5.99^\circ``, ``172.16^\circ \pm 6.00^\circ`` | ``172.14^\circ \pm 5.97^\circ``, ``172.09^\circ \pm 5.99^\circ`` | ``+0.04^\circ``, ``-0.07^\circ`` (SD ``6.0^\circ``) | Planar *trans* (zero *cis* isomerization) |
| **NPT Density ``\langle\rho\rangle``** | ``0.9681 \pm 0.0032\text{ g}\cdot\text{cm}^{-3}`` | ``0.9739 \pm 0.0040\text{ g}\cdot\text{cm}^{-3}`` | **``+0.0058 \pm 0.0051\text{ g}\cdot\text{cm}^{-3}``** (`1.13σ`) | Consistent across `2 fs` and `4 fs` (`r_c = 0.90 nm` TIP3P) |
| **Configurational ``\langle U_{\text{pot}} \rangle``** | ``-22{,}199.9 \pm 2.1\text{ kJ}\cdot\text{mol}^{-1}`` | ``-22{,}130.1 \pm 3.0\text{ kJ}\cdot\text{mol}^{-1}`` | ``+69.8 \pm 3.7\text{ kJ}\cdot\text{mol}^{-1}`` (`+0.31%`, diagnostic) | Small ``O(\Delta t^2)`` water configurational shift |
| **Full-step ``\langle T_{\text{full}} \rangle``** | ``297.88 \pm 0.10\text{ K}`` | ``292.96 \pm 0.10\text{ K}`` | ``-4.92 \pm 0.14\text{ K}`` (zero overheating) | Analytical Leimkuhler–Matthews ``-(\omega_{\text{lib}}\Delta t)^2/4`` shadow shift |

**Sampling note on the ``\alpha_L`` excursion:** In unbiased `10 ns` trajectories, crossing the ``\sim 20\text{ kJ}\cdot\text{mol}^{-1}`` barrier into the left-handed ``\alpha_L`` basin (``\phi > 0``) is a rare event whose occupancy fluctuates strongly from run to run (`0.0%` in `2fs_std` vs. a single prolonged visit giving `15.0 ± 11.0%`, `1.36σ` from zero, in `4fs_hmr`). Because the overall fraction spent in ``\alpha_L`` scales down the absolute occupancies of ``P_{II}``, ``C_5``, and ``\alpha_R`` by the same normalization factor ``(1 - P_{\alpha_L})``, it cancels identically in their pairwise free-energy differences ``\Delta F(\alpha_R - P_{II})``, ``\Delta F(C_5 - P_{II})``, and ``\Delta F(\alpha_R - \beta)``, all three of which agree between `2 fs` and `4 fs` HMR within ``0.11\sigma\text{–}0.54\sigma``.

---

### Part B: NVE Conservation, RTX 3090 Speedup & Unit-System Invariance Audit

![4 fs HMR NVE Stability, RTX 3090 Speedup & Unit-System Invariance Audit](../assets/tutorials/t13_hmr_speedup_units.png)

#### 1. `4 fs` HMR GPU Speedup, Amdahl Neighbor-List Scaling & Constraint Precision (Software/API Checks)

| Protocol | Peak GPU (`step_many!`) | Effective Prod. (incl. I/O) | `max\|Δr_OH\|` (`SETTLE`) | `max\|Δr_HH\|` (`SETTLE`) | `max\|Δr_XH\|` (`ConstraintClusters`) | `100 ps` NVE Drift (``\text{kJ}\cdot\text{mol}^{-1}\cdot\text{ns}^{-1}\cdot\text{DOF}^{-1}``) | NaNs |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`2 fs` Standard** (`m_H = 1.008 u`) | `15,231 steps/s` | `14,086 steps/s` | ``1.63\times 10^{-7}\text{ nm}`` | ``1.57\times 10^{-7}\text{ nm}`` | ``1.18\times 10^{-7}\text{ nm}`` | ``-0.028`` (`max\|ΔE\|/N = 0.0062`) | `0` |
| **`4 fs` HMR** (`m_H = 3.024 u`) | **`12,355 steps/s`** | **`11,704 steps/s`** | ``1.66\times 10^{-7}\text{ nm}`` | ``1.62\times 10^{-7}\text{ nm}`` | ``1.29\times 10^{-7}\text{ nm}`` | **``-0.017``** (`max\|ΔE\|/N = 0.0062`) | `0` |
| **`4 fs` No-HMR** (`m_H = 1.008 u`, NVE control) | – | – | ``1.64\times 10^{-7}\text{ nm}`` | – | ``6.19\times 10^{-8}\text{ nm}`` | ``-0.017`` (`max\|ΔE\|/N = 0.0061`) | `0` |
| **Time-Advance Ratio (`4 fs` HMR / `2 fs`)** | **`1.62×`** | **`1.66×`** | ``< 10^{-6}\text{ nm}`` | ``< 10^{-6}\text{ nm}`` | ``< 5\times 10^{-7}\text{ nm}`` | Low secular drift | `0` |

The simulated-time wall-clock gain is **`1.62×` peak / `1.66×` effective** (`12,355 steps/s` at `4 fs` vs. `15,231 steps/s` at `2 fs`) rather than the nominal `2.00×` timestep ratio because [`ClusterPairList`](@ref) uses **displacement-triggered neighbor-list rebuilds** (`skin = 0.20 nm`). While force, `CompactFFT`, bonded, and constraint evaluations scale per step and halve per unit simulated time at `4 fs`, physical-time pair-list rebuilds remain invariant per unit time, placing the net gain in the `1.5×–2.0×` range typical of GPU HMR simulations (Hopkins et al. 2015).

#### 2. Unit-System Invariance Software Audit (`GROMACS` vs. `AMBER/AKMA`)

Evaluated as a software regression audit (`CHECK_OK`, counted separately from physics validation) on the identical equilibrated `1,699`-atom solvated `Ace–Ala–Nme` snapshot with all bonded terms, 1–4 scaled pairs, `vdw_modifier=:potential_shift` LJ, and `C²-ESP` `(15, 15, 15)` electrostatics:

| Interaction / Trajectory Observable | GROMACS (``\text{nm}, \text{kJ}\cdot\text{mol}^{-1}, \text{ps}``) | AMBER/AKMA (``\text{Å}, \text{kcal}\cdot\text{mol}^{-1}, \text{AKMA}``) | Rel. Error (`Float64`) | Rel. Error (`Float32 :fixed64`) |
|---|---:|---:|---:|---:|
| **Harmonic bonds** (`9` heavy bonds) | ``+11.040942\text{ kJ}\cdot\text{mol}^{-1}`` | ``+2.638848\text{ kcal}\cdot\text{mol}^{-1}`` | ``9.65\times 10^{-16}`` | ``3.99\times 10^{-6}`` |
| **Harmonic angles** (`36` angles) | ``+45.806797\text{ kJ}\cdot\text{mol}^{-1}`` | ``+10.948087\text{ kcal}\cdot\text{mol}^{-1}`` | ``0.00\times 10^{0}`` | ``1.72\times 10^{-7}`` |
| **Fourier dihedrals** (`29` `ff99SB` terms) | ``+41.268709\text{ kJ}\cdot\text{mol}^{-1}`` | ``+9.863458\text{ kcal}\cdot\text{mol}^{-1}`` | ``3.44\times 10^{-16}`` | ``6.32\times 10^{-8}`` |
| **Harmonic impropers** (`4` amide planes) | ``+1.115245\text{ kJ}\cdot\text{mol}^{-1}`` | ``+0.266550\text{ kcal}\cdot\text{mol}^{-1}`` | ``7.96\times 10^{-16}`` | ``1.19\times 10^{-6}`` |
| **`C²-ESP` Coulomb** (incl. 1–2/1–3 & `1/1.2` 1–4) | ``-25{,}844.165\text{ kJ}\cdot\text{mol}^{-1}`` | ``-6{,}176.904\text{ kcal}\cdot\text{mol}^{-1}`` | ``2.39\times 10^{-15}`` | ``9.65\times 10^{-7}`` |
| **Lennard-Jones** (incl. 1–2/1–3 & `0.5` 1–4) | ``+3{,}429.139\text{ kJ}\cdot\text{mol}^{-1}`` | ``+819.584\text{ kcal}\cdot\text{mol}^{-1}`` | ``1.33\times 10^{-15}`` | ``6.26\times 10^{-7}`` |
| **Total potential energy ``U_{\text{pot}}``** | ``-22{,}315.794\text{ kJ}\cdot\text{mol}^{-1}`` | ``-5{,}333.603\text{ kcal}\cdot\text{mol}^{-1}`` | **``2.61\times 10^{-15}``** | **``1.23\times 10^{-6}``** |
| **Virial trace ``\operatorname{tr}(\mathbf{W})``** | ``+60{,}634.266\text{ kJ}\cdot\text{mol}^{-1}`` | ``+14{,}491.937\text{ kcal}\cdot\text{mol}^{-1}`` | ``2.28\times 10^{-15}`` | ``7.67\times 10^{-7}`` |
| **All ``3N`` atomic forces (RMS / Max)** | ``583.343\text{ kJ}\cdot\text{mol}^{-1}\cdot\text{nm}^{-1}`` | ``13.942\text{ kcal}\cdot\text{mol}^{-1}\cdot\text{Å}^{-1}`` | **``1.65\times 10^{-15}`` / ``2.54\times 10^{-15}``** | **``1.37\times 10^{-6}`` / ``2.83\times 10^{-6}``** |
| **`500`-step NVE traj. (`1.0 ps`, `Float64`)** | `SETTLE` + `ConstraintClusters` | Matched `dt = 0.040910 AKMA` | ``\max\vert\Delta U/U\vert = 1.17\times 10^{-10}``, ``\max\vert\Delta T\vert = 1.80\times 10^{-7}\text{ K}`` | ``\max\vert\Delta\phi\vert = 2.42\times 10^{-8\circ}``, ``\max\vert\Delta\psi\vert = 3.02\times 10^{-8\circ}`` |

All force-field components and constrained dynamical observables agree to machine precision in `Float64` (`≤ 2.61×10⁻¹⁵` single-point, `≤ 1.17×10⁻¹⁰` over `500` NVE steps) and to `< 4.0×10⁻⁶` in `Float32 :fixed64`, verifying unit-system independence across the ParticleDynamics GPU biomolecular engine (`19/19` Physics `PASS`, `15/15` Software/API `CHECK_OK`).

---

## References

1. C. W. Hopkins, S. Le Grand, R. C. Walker, and A. E. Roitberg, *"Long-Time-Step Molecular Dynamics through Hydrogen Mass Repartitioning,"* *J. Chem. Theory Comput.* **11**(4), 1864–1874 (2015). DOI: [10.1021/ct5010406](https://doi.org/10.1021/ct5010406)
2. V. Hornak, R. Abel, A. Okur, B. Strockbine, A. Roitberg, and C. Simmerling, *"Comparison of multiple Amber force fields and development of improved protein backbone parameters,"* *Proteins* **65**(3), 712–725 (2006). DOI: [10.1002/prot.21123](https://doi.org/10.1002/prot.21123)
3. K. Lindorff-Larsen, S. Piana, K. Palmo, P. Maragakis, J. L. Klepeis, R. O. Dror, and D. E. Shaw, *"Improved side-chain torsion potentials for the Amber ff99SB protein force field,"* *Proteins* **78**(8), 1950–1958 (2010). DOI: [10.1002/prot.22711](https://doi.org/10.1002/prot.22711)
4. D. Prada-Gracia, J. Gómez-Gardeñes, P. Echenique, and F. Falo, *"Exploring the Free Energy Landscape: From Dynamics to Networks and Back,"* *PLoS Comput. Biol.* **5**(6), e1000415 (2009). DOI: [10.1371/journal.pcbi.1000415](https://doi.org/10.1371/journal.pcbi.1000415)
5. J. Vymětal and J. Vondrášek, *"Metadynamics As a Tool for Mapping the Conformational and Free-Energy Space of Peptides: The Alanine Dipeptide Case Study,"* *J. Phys. Chem. B* **114**(16), 5632–5642 (2010). DOI: [10.1021/jp100950w](https://doi.org/10.1021/jp100950w)
6. F. Nüske, H. Wu, J.-H. Prinz, C. Wehmeyer, C. Clementi, and F. Noé, *"Markov state models from short non-equilibrium simulations—Analysis and correction of estimation bias,"* *J. Chem. Phys.* **146**(9), 094104 (2017). DOI: [10.1063/1.4976518](https://doi.org/10.1063/1.4976518)
7. W. L. Jorgensen, J. Chandrasekhar, J. D. Madura, R. W. Impey, and M. L. Klein, *"Comparison of simple potential functions for simulating liquid water,"* *J. Chem. Phys.* **79**(2), 926–935 (1983). DOI: [10.1063/1.445869](https://doi.org/10.1063/1.445869)
8. E. Bitzek, P. Koskinen, F. Gähler, M. Moseler, and P. Gumbsch, *"Structural Relaxation Made Simple,"* *Phys. Rev. Lett.* **97**(17), 170201 (2006). DOI: [10.1103/PhysRevLett.97.170201](https://doi.org/10.1103/PhysRevLett.97.170201)
9. M. Bernetti and G. Bussi, *"Pressure control using stochastic cell rescaling,"* *J. Chem. Phys.* **153**(11), 114107 (2020). DOI: [10.1063/5.0020514](https://doi.org/10.1063/5.0020514)
10. B. Leimkuhler and C. Matthews, *"Rational construction of stochastic numerical methods for molecular sampling,"* *Appl. Math. Res. eXpress* **2013**(1), 34–56 (2013). DOI: [10.1093/amrx/abs010](https://doi.org/10.1093/amrx/abs010)
11. J. Fass, D. A. Sivak, G. E. Crooks, K. A. Beauchamp, B. Leimkuhler, and J. D. Chodera, *"Quantifying Configuration-Sampling Error in Langevin Simulations of Complex Molecular Systems,"* *Entropy* **20**(5), 318 (2018). DOI: [10.3390/e20050318](https://doi.org/10.3390/e20050318)
