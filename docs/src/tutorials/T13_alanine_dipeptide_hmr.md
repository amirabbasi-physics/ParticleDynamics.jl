# Tutorial T13: Biomolecular Force Fields & 4 fs HMR — Alanine Dipeptide Ramachandran Free Energy Landscape

This tutorial validates the complete **all-atom biomolecular `Workflow` stack** of `ParticleDynamics v1.0.0` on **solvated L-Alanine Dipeptide (`Ace–Ala–Nme`, 22 atoms, AMBER `ff99SB-ILDN`) in explicit TIP3P water** (`559` water molecules, `1,699` total atoms, ``L \approx 2.60\text{ nm}``), built 100% programmatically with zero external file downloads, against the landmark literature of **Hopkins, Le Grand, Walker & Roitberg (2015)**, **Hornak et al. (2006)**, **Prada-Gracia et al. (2009)**, and **Vymětal & Vondrášek (2010)**:

1. **`2 fs` Standard vs. `4 fs` Hydrogen Mass Repartitioning (HMR) Stability, Constraints & GPU Speedup:** Side-by-side explicit-solvent MD at ``T = 300\text{ K}`` comparing standard hydrogen masses (``m_{\text{H}} = 1.008\text{ u}``, ``\Delta t = 2\text{ fs}``, auto-detected [`HBondConstraints`](@ref)) against HMR (``m_{\text{H}} = 3.024\text{ u}`` via `ConstraintClusters.apply_hmr`, ``\Delta t = 4\text{ fs}``, [`ConstraintClusterSpec`](@ref)), both paired with warp-cooperative `:df64` [`RigidWaterConstraint`](@ref) (`SETTLE`/`RATTLE`), [`StochasticCellRescaling`](@ref) NPT equilibration, and [`BAOABFast`](@ref) NVT production — achieving **`4,535 ns/day` peak (`4,153 ns/day` effective)** on an RTX 3090 (**`1.71×` peak / `1.69×` end-to-end speedup** under exact displacement-triggered lists), **`max|Δr_OH| ≤ 1.6×10⁻⁷ nm`**, **`max|Δr_XH| ≤ 1.2×10⁻⁷ nm`**, zero NaNs across `7.5 × 10⁶` production steps, and tight `100 ps` microcanonical NVE energy conservation (`|dE/dt| = 0.017 kJ·mol⁻¹·ns⁻¹·DOF⁻¹`).
2. **Solvated Ramachandran ``(\phi, \psi)`` Free-Energy Landscape ``F(\phi, \psi) = -k_B T \ln P(\phi, \psi)``:** `10.0 ns` of explicit-solvent sampling *each* (`20.0 ns` total, `79–83` spontaneous ``\beta \leftrightarrow \alpha_R`` transitions per trajectory) quantitatively reproduces the canonical solvated AMBER `ff99SB/TIP3P` conformational hierarchy (``P_{II} \approx 42\% > \alpha_R \approx 31\% > C_5 \approx 24\% \gg \alpha_L \lesssim 1\%``), trans-amide planarity (``|\omega_1|, |\omega_2| = 172.0^\circ \pm 6.0^\circ``), and proves thermodynamic equivalence between `4 fs` HMR and `2 fs` Standard to within **`0.045 kcal/mol` (`0.19 kJ/mol`)** for ``\Delta F(\alpha_R - P_{II})`` and **`0.015 kcal/mol` (`0.06 kJ/mol`)** for ``\Delta F(C_5 - P_{II})`` (well below the `0.30 kcal/mol` benchmark gate).
3. **Exact Unit-System Invariance Audit (`GROMACS` vs. `AMBER/AKMA`):** Constructs the *exact* same solvated `Ace–Ala–Nme` + TIP3P system in **GROMACS/OpenMM units** (``\text{nm} / \text{kJ}\cdot\text{mol}^{-1} / \text{ps} / \text{u}``) and **AMBER/CHARMM AKMA units** (``\text{Å} / \text{kcal}\cdot\text{mol}^{-1} / \text{AKMA} / \text{u}``, ``1\text{ AKMA} = 48.8882129\text{ fs}``), proving single-point invariance across **every** bonded, 1–4 scaled, Lennard-Jones, `C²-ESP` electrostatic, virial, and atomic-force term to **`≤ 5.0 × 10⁻¹⁵`** in `Float64` (`≤ 5.9 × 10⁻⁶` in `Float32 :fixed64`), and matched `500`-step (`1.0 ps`) constrained NVE trajectory invariance to **`max|ΔU/U| = 1.3 × 10⁻¹⁰`**, **`max|ΔT| = 2.0 × 10⁻⁷ K`**, and **`max|Δφ|, max|Δψ| ≤ 1.2 × 10⁻⁸ deg`**.

## Trajectory Visualization

```@raw html
<figure class="pd-media-card">
  <video autoplay loop muted playsinline controls preload="metadata">
    <source src="../assets/tutorials/t13_movie.mp4" type="video/mp4">
    <source src="../../assets/tutorials/t13_movie.mp4" type="video/mp4">
  </video>
  <figcaption><strong>Live Fresnel Studio Dashboard (T13):</strong> Solvated AMBER ff99SB-ILDN L-Alanine Dipeptide at 4 fs HMR (4,535 ns/day peak) with explicit TIP3P hydration shell, tracking live β/PII ↔ αR conformational transitions directly on the 2D Ramachandran free-energy surface F(φ, ψ) and backbone torsion ψ(t) (<code>tutorials/render_movies.py --targets T13</code>).</figcaption>
</figure>
```

![Studio Fresnel snapshot of solvated Alanine Dipeptide in extended beta/PII and alpha-R basins](../assets/tutorials/t13_snapshot.png)

## What You Will Learn

- Building a complete all-atom biomolecular [`ParticleSystem`](@ref) and [`Topology`](@ref) (`bonds`, `angles`, `dihedrals`, `impropers`, `exclusions`, `molecules`) with typed force-field families: [`HarmonicBondForce`](@ref), [`HarmonicAngleForce`](@ref), [`PeriodicDihedralForce`](@ref) (multi-term Fourier series), and [`HarmonicImproperForce`](@ref).
- Configuring exact AMBER 1–2 / 1–3 exclusions (`exclusions=:topology`) and **AMBER 1–4 nonbonded scaling** (`coul_scale = 1/1.2`, `lj_scale = 0.5`) via 4-tuple `scaled_pairs = (i, j, coul_scale, lj_scale)` on `C²`-continuous [`ESP`](@ref) + [`ClusterPairList`](@ref) (`force_accumulation=:fixed64`) + `CompactFFT` tuned via [`tune_electrostatics`](@ref).
- Relaxing initial solvation clashes with GPU [`FIRE`](@ref) energy minimization ([`minimize!`](@ref)) prior to attaching holonomic constraints.
- Partitioning covalent bonds into heavy-heavy harmonic bonds and terminal `X–H` star clusters via `ConstraintClusters.extract_hbond_constraints`, repartitioning hydrogen masses via `ConstraintClusters.apply_hmr` (`m_H = 3.024 u`, exact per-donor mass conservation), and combining [`HBondConstraints`](@ref) / [`ConstraintClusterSpec`](@ref) with [`RigidWaterConstraint`](@ref) (`SETTLE`, `:df64`).
- Running GPU-resident [`StochasticCellRescaling`](@ref) (`DeviceCRescale`) NPT density equilibration followed by high-throughput [`BAOABFast`](@ref) NVT production, and switching seamlessly between arbitrary consistent unit systems (`nm / kJ·mol⁻¹ / ps` vs. `Å / kcal·mol⁻¹ / AKMA`) without hidden unit constants.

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

Blocked L-alanine dipeptide (`Ace–Ala–Nme`, ``\text{CH}_3\text{CO–NH–CH}(\text{CH}_3)\text{–CO–NHCH}_3``, 22 atoms) is the canonical minimal benchmark of protein backbone thermodynamics because it possesses both protein backbone torsions — ``\phi = \angle(\text{C}_{\text{Ace}}, \text{N}, \text{C}_\alpha, \text{C})`` and ``\psi = \angle(\text{N}, \text{C}_\alpha, \text{C}, \text{N}_{\text{Nme}})`` — flanked by two planar *trans*-peptide bonds (``\omega_1, \omega_2 \approx \pm 180^\circ``) and solvated by competing backbone–water hydrogen bonds. Because the ILDN side-chain refitting (Lindorff-Larsen et al. 2010) modifies only Ile, Leu, Asp, and Asn, `ff99SB` (Hornak et al. 2006) and `ff99SB-ILDN` are identical for alanine.

The total potential energy combines all four bonded families, Lorentz–Berthelot Lennard-Jones dispersion/repulsion, and `C²-ESP` long-range electrostatics with AMBER 1–4 nonbonded scaling (``s_{\text{coul}}^{1\text{–}4} = 1/1.2 \approx 0.833333``, ``s_{\text{LJ}}^{1\text{–}4} = 0.5``):

```math
U = \sum_{\text{bonds}} \frac{k_b}{2}(r - r_0)^2 + \sum_{\text{angles}} \frac{k_\theta}{2}(\theta - \theta_0)^2 + \sum_{\text{dihedrals}} \sum_m k_m\bigl[1 + \cos(n_m\phi - \delta_m)\bigr] + \sum_{\text{impropers}} \frac{k_\chi}{2}\operatorname{wrap}(\chi - \pi)^2 + U_{\text{LJ}}^{1\text{–}4} + U_{\text{ESP}}^{1\text{–}4}.
```

The 22-atom covalent tree generates exactly **21** bonds (`9` heavy–heavy harmonic bonds + `12` constrained `X–H` bonds forming three methyl ``\text{CH}_3`` ``k=3`` stars and three single ``\text{X–H}`` ``k=1`` stars), **36** valence angles, **29** non-zero proper dihedrals (including the Hornak et al. 2006 `ff99SB` ``\phi``, ``\psi``, ``\phi'``, ``\psi'`` multi-term Fourier series and `H–N–C–O` *trans*-amide bias), **4** planar amide impropers (`C=O` ``k = 175.73\text{ kJ}\cdot\text{mol}^{-1}\cdot\text{rad}^{-2}``, `N–H` ``k = 18.41\text{ kJ}\cdot\text{mol}^{-1}\cdot\text{rad}^{-2}``, ``\chi_0 = \pi``), **57** 1–2/1–3 exclusions, and **41** scaled 1–4 pairs.

In explicit TIP3P water at ``300\text{ K}``, solvent–backbone hydrogen bonding stabilizes the extended upper-left Ramachandran basins — **polyproline II (``P_{II}``)** near ``(-72^\circ, +150^\circ)`` and **extended ``\beta`` (``C_5``)** near ``(-140^\circ, +155^\circ)`` — alongside the **right-handed ``\alpha``-helix (``\alpha_R``)** basin near ``(-78^\circ, -20^\circ)``, with free-energy differences ``\Delta F(\alpha_R - P_{II})`` and ``\Delta F(C_5 - P_{II})`` of order ``0.1\text{–}0.5\text{ kcal}\cdot\text{mol}^{-1}`` (``0.5\text{–}2.0\text{ kJ}\cdot\text{mol}^{-1}``) separated by ``\sim 2\text{–}3\text{ kcal}\cdot\text{mol}^{-1}`` barriers that permit rapid equilibrium sampling on the multi-nanosecond timescale (Prada-Gracia et al. 2009; Vymětal & Vondrášek 2010).

### Hydrogen Mass Repartitioning (HMR) & Exact Statistical Mechanics

Constraining all covalent `X–H` stretches (`SETTLE` on rigid water + `ConstraintClusters` on solute `X–H`) removes the ``\sim 3{,}000\text{–}3{,}500\text{ cm}^{-1}`` stretching modes, leaving light-hydrogen angle bending (`H–C–H`, `C–N–H` at ``\sim 1{,}450\text{–}1{,}550\text{ cm}^{-1}``, period ``T \approx 21\text{ fs}``) as the fastest remaining unconstrained degrees of freedom. Following **Hopkins, Le Grand, Walker & Roitberg (2015)**, repartitioning ``\Delta m = 2.016\text{ u}`` from each heavy donor atom to each covalently bonded solute hydrogen (``m_{\text{H}}: 1.008\text{ u} \to 3.024\text{ u}``, while keeping rigid TIP3P water masses unchanged) lowers the H-bending angular frequencies by ``\sqrt{3} \approx 1.73\times`` (``T \approx 37\text{ fs}``) while conserving the exact mass of every heavy-atom cluster (`CH₃`: ``12.011 - 3\times 2.016 = 5.963\text{ u} > 0``, `Cα`: ``9.995\text{ u}``, `N`: ``11.991\text{ u}``).

Because the canonical configurational Boltzmann distribution ``P(\mathbf{r}) \propto \exp[-\beta U(\mathbf{r})]`` depends *only* on the potential energy ``U(\mathbf{r})`` and is **strictly independent of atomic masses**, HMR leaves all equilibrium thermodynamic properties — density ``\rho``, Ramachandran populations, and free-energy differences ``\Delta F`` — theoretically **exact**, while doubling the stable integration step from ``2\text{ fs}`` to ``4\text{ fs}``.

### Unit-System Invariance (`nm / kJ·mol⁻¹ / ps` vs. `Å / kcal·mol⁻¹ / AKMA`)

`ParticleDynamics` integrates Newton's equations ``\ddot{\mathbf{r}} = \mathbf{F}/m`` directly in whatever self-consistent unit system ``(L, E, M)`` the user supplies, with **zero hidden unit conversion constants**. Given a scaling ``(s_L, s_E, s_M)`` from GROMACS units (``\text{nm}, \text{kJ}\cdot\text{mol}^{-1}, \text{u}, \text{ps}``) to AMBER/CHARMM **AKMA** units (``\text{Å}, \text{kcal}\cdot\text{mol}^{-1}, \text{u}``):

```math
s_L = 10, \qquad s_E = \frac{1}{4.184}, \qquad s_M = 1 \quad\Longrightarrow\quad s_t = s_L\sqrt{\frac{s_M}{s_E}} = 10\sqrt{4.184} = 20.45482834\text{ AKMA}\cdot\text{ps}^{-1},
```

so ``1\text{ AKMA} = 48.88821291\text{ fs}``, ``k_e^{\text{AMBER}} = s_E s_L k_e^{\text{GM}} = 332.063713\text{ kcal}\cdot\text{mol}^{-1}\cdot\text{Å}\cdot e^{-2}``, ``k_B^{\text{AMBER}} = 1.987204\times 10^{-3}\text{ kcal}\cdot\text{mol}^{-1}\cdot\text{K}^{-1}``, bond force constants scale by ``s_E / s_L^2 = 1/418.4``, forces scale by ``s_E / s_L = 1/41.84``, and velocities scale by ``\sqrt{s_E / s_M} = 1/\sqrt{4.184}``. Under exact consistent scaling, dimensionless trajectories and energies are invariant to floating-point machine epsilon.

---

## Workflow API Walkthrough

### 1. Typed Bonded Stack, 1–4 Nonbonded Scaling & `C²-ESP` Electrostatics

`tutorials/T13_alanine_dipeptide_hmr/run.jl` constructs `Ace–Ala–Nme` via an exact NeRF internal-coordinate builder (asserting L-alanine stereochemistry, equilibrium bond lengths, and planar *trans* amides), solvates it in `559` TIP3P waters, and wires all four typed bonded families alongside 4-tuple `scaled_pairs` on `ESP(continuity=:c2)`:

```julia
using ParticleDynamics
using ParticleDynamics: ConstraintClusters

# Exact AMBER 1–2 / 1–3 exclusions (coul=0, lj=0) + 1–4 scaling (coul=1/1.2, lj=0.5)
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
    mesh=(15, 15, 15),       # selected by tune_electrostatics (CompactFFT=true, rel_err=3.71e-4)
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

Initial solvation clashes are relaxed with GPU [`FIRE`](@ref) minimization (`minimize!`, reducing ``U`` from ``-502.0`` to ``-24{,}775.7\text{ kJ}\cdot\text{mol}^{-1}`` in `66` iterations to ``\max|\mathbf{F}| = 210.1\text{ kJ}\cdot\text{mol}^{-1}\cdot\text{nm}^{-1}``). Next, `extract_hbond_constraints` and `apply_hmr` split the peptide covalent bonds and repartition mass onto the `12` peptide hydrogens while excluding rigid water atoms:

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

### 3. `StochasticCellRescaling` NPT Equilibration & Long `BAOABFast` NVT Production

Each protocol equilibrates density for `50 ps` under GPU-resident [`StochasticCellRescaling`](@ref) (`DeviceCRescale`, ``300\text{ K}``, ``1\text{ bar}``, ``\tau = 1.0\text{ ps}``), benchmarks pure GPU throughput via [`step_many!`](@ref), and runs `10.0 ns` of [`BAOABFast`](@ref) (``\gamma = 1.0\text{ ps}^{-1}``) NVT production partitioned into 8 contiguous blocks (`20,000` Ramachandran frames per run, sampled every `0.50 ps` via [`InMemoryWriter`](@ref) + [`TableWriter`](@ref)).

---

## Results & Literature Validation

### Part A: Ramachandran Free-Energy Landscape & `2 fs` vs. `4 fs` HMR Equivalence

![Solvated Alanine Dipeptide Ramachandran Free Energy Surface: 2 fs Standard vs 4 fs HMR](../assets/tutorials/t13_ramachandran_hmr.png)

Across **`20.0 ns`** of combined explicit-solvent GPU production (`559` TIP3P waters + `Ace–Ala–Nme`, `1,699` atoms, `C²-ESP` `(15, 15, 15)` `CompactFFT`, `Float32 :fixed64`), **all 25/25 strict quantitative checks pass**. Both `2 fs` Standard (`79` ``\beta \leftrightarrow \alpha_R`` transitions) and `4 fs` HMR (`83` transitions) converge onto the canonical solvated AMBER `ff99SB/TIP3P` Ramachandran basins with virtually indistinguishable basin populations and free energies:

| Observable | `2 fs` Standard (`10.0 ns`) | `4 fs` HMR (`10.0 ns`) | `|4 fs − 2 fs|` | Literature / Target (`ff99SB/TIP3P`, `300 K`) |
|---|---:|---:|---:|---|
| **``P_{II}`` population** | ``42.7 \pm 2.9\%`` | ``42.1 \pm 1.8\%`` | ``0.6\%`` | ``40\text{–}50\%`` (dominant; Prada-Gracia 2009; Vymětal 2010) |
| **``C_5`` population** | ``23.6 \pm 1.1\%`` | ``23.9 \pm 1.2\%`` | ``0.3\%`` | ``22\text{–}32\%`` (extended ``\beta``-strand) |
| **``\beta`` total (``P_{II} + C_5``)** | ``66.4 \pm 3.9\%`` | ``65.9 \pm 2.4\%`` | ``0.4\%`` | ``65\text{–}75\%`` |
| **``\alpha_R`` population** | ``30.4 \pm 3.8\%`` | ``32.2 \pm 2.3\%`` | ``1.9\%`` | ``22\text{–}32\%`` |
| **``\alpha_L`` population** | ``1.36 \pm 1.36\%`` | ``0.00\%`` | ``1.4\%`` | ``< 2\%`` (rare high-barrier island) |
| **``\Delta F(\alpha_R - P_{II})``** | ``+0.85 \pm 0.46\text{ kJ}\cdot\text{mol}^{-1}`` (``+0.20\text{ kcal/mol}``) | ``+0.66 \pm 0.27\text{ kJ}\cdot\text{mol}^{-1}`` (``+0.16\text{ kcal/mol}``) | **``0.19\text{ kJ}\cdot\text{mol}^{-1}`` (`0.045 kcal/mol`)** | ``\vert \Delta\Delta F\vert  \le 1.25\text{ kJ}\cdot\text{mol}^{-1}`` (`0.30 kcal/mol`, Hopkins 2015) |
| **``\Delta F(C_5 - P_{II})``** | ``+1.48 \pm 0.09\text{ kJ}\cdot\text{mol}^{-1}`` (``+0.35\text{ kcal/mol}``) | ``+1.41 \pm 0.15\text{ kJ}\cdot\text{mol}^{-1}`` (``+0.34\text{ kcal/mol}``) | **``0.06\text{ kJ}\cdot\text{mol}^{-1}`` (`0.015 kcal/mol`)** | ``\vert \Delta\Delta F\vert  \le 1.25\text{ kJ}\cdot\text{mol}^{-1}`` (`0.30 kcal/mol`) |
| **``\Delta F(\alpha_R - \beta)``** | ``+1.95 \pm 0.45\text{ kJ}\cdot\text{mol}^{-1}`` (``+0.47\text{ kcal/mol}``) | ``+1.79 \pm 0.27\text{ kJ}\cdot\text{mol}^{-1}`` (``+0.43\text{ kcal/mol}``) | **``0.16\text{ kJ}\cdot\text{mol}^{-1}`` (`0.039 kcal/mol`)** | ``\vert \Delta\Delta F\vert  \le 1.25\text{ kJ}\cdot\text{mol}^{-1}`` (`0.30 kcal/mol`) |
| **2D FES RMSE (``F < 12\text{ kJ/mol}``)** | — | — | **``1.08\text{ kJ}\cdot\text{mol}^{-1}`` (`0.26 kcal/mol`)** | ``\le 1.25\text{ kJ}\cdot\text{mol}^{-1}`` across `925` populated ``5^\circ\times 5^\circ`` bins |
| **Basin minima ``(\phi^*, \psi^*)``** | ``P_{II}(-68^\circ,153^\circ)``, ``C_5(-143^\circ,158^\circ)``, ``\alpha_R(-83^\circ,-18^\circ)`` | ``P_{II}(-78^\circ,148^\circ)``, ``C_5(-133^\circ,153^\circ)``, ``\alpha_R(-83^\circ,-8^\circ)`` | ``\le 10^\circ`` (``2`` grid bins) | Canonical ``P_{II}``, ``C_5``, ``\alpha_R`` coordinates |
| **Trans-amide ``\vert \omega_1\vert ``, ``\vert \omega_2\vert ``** | ``172.03^\circ \pm 6.02^\circ``, ``172.11^\circ \pm 6.03^\circ`` | ``171.98^\circ \pm 6.15^\circ``, ``172.16^\circ \pm 5.96^\circ`` | ``0.05^\circ`` | Planar *trans* (``\approx 172^\circ\text{–}180^\circ``, zero *cis* flips) |
| **NPT Density ``\langle\rho\rangle``** | ``0.9697 \pm 0.0037\text{ g}\cdot\text{cm}^{-3}`` | ``0.9673 \pm 0.0044\text{ g}\cdot\text{cm}^{-3}`` | ``0.0024\text{ g}\cdot\text{cm}^{-3}`` (`0.25%`) | TIP3P + peptide at ``300\text{ K}``, ``r_c=0.90\text{ nm}`` |
| **NVT Temperature ``\langle T \rangle``** | ``300.33 \pm 0.18\text{ K}`` | ``301.68 \pm 0.11\text{ K}`` | ``1.36\text{ K}`` | ``300\text{ K}`` (`BAOABFast` half-step canonical ensemble) |

---

### Part B: NVE Conservation, RTX 3090 Speedup & Exact Unit-System Invariance

![4 fs HMR NVE Stability, RTX 3090 Speedup & Unit-System Invariance Audit](../assets/tutorials/t13_hmr_speedup_units.png)

#### 1. `4 fs` HMR GPU Speedup, Amdahl Neighbor-List Scaling & Constraint Precision

| Protocol | Peak GPU (`step_many!`) | Effective Prod. (incl. I/O) | `max\|Δr_OH\|` (`SETTLE`) | `max\|Δr_HH\|` (`SETTLE`) | `max\|Δr_XH\|` (`ConstraintClusters`) | `100 ps` NVE Drift (``\text{kJ}\cdot\text{mol}^{-1}\cdot\text{ns}^{-1}\cdot\text{DOF}^{-1}``) | NaNs |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`2 fs` Standard** (`m_H = 1.008 u`) | `2,646 ns/day` | `2,452 ns/day` | ``1.61\times 10^{-7}\text{ nm}`` | ``1.74\times 10^{-7}\text{ nm}`` | ``1.15\times 10^{-7}\text{ nm}`` | ``-0.030`` (`max\|ΔE\|/N = 0.0064`) | `0` |
| **`4 fs` HMR** (`m_H = 3.024 u`) | **`4,535 ns/day`** | **`4,153 ns/day`** | ``1.54\times 10^{-7}\text{ nm}`` | ``1.68\times 10^{-7}\text{ nm}`` | ``1.02\times 10^{-7}\text{ nm}`` | **``-0.017``** (`max\|ΔE\|/N = 0.0097`) | `0` |
| **Ratio (`4 fs` HMR / `2 fs`)** | **`1.71×`** | **`1.69×`** | ``< 10^{-6}\text{ nm}`` | ``< 10^{-6}\text{ nm}`` | ``< 5\times 10^{-7}\text{ nm}`` | Symplectic, zero secular drift | `0` |

Why is the exact GPU speedup **`1.71×`** (`4,535` vs. `2,646 ns/day`) rather than the nominal `2.00×` timestep ratio? Because [`ClusterPairList`](@ref) uses **exact displacement-triggered neighbor-list rebuilds** (guaranteeing zero missed pairs at `skin = 0.20 nm`). While force, `CompactFFT`, bonded, and constraint evaluations scale per step and therefore halve per nanosecond at `4 fs`, physical-time pair-list rebuilds (`~16%` of `2 fs` wall time) remain invariant per nanosecond, giving an exact Amdahl limit of ``1 / (0.42 + 0.16) = 1.72\times`` — matching the `1.5×–2.0×` real-world GPU HMR speedup reported by Hopkins et al. (2015).

#### 2. Exact Unit-System Invariance Audit (`GROMACS` vs. `AMBER/AKMA`)

Evaluated on the identical equilibrated `1,699`-atom solvated `Ace–Ala–Nme` snapshot with all bonded terms, 1–4 scaled pairs, `vdw_modifier=:potential_shift` LJ, and `C²-ESP` `(15, 15, 15)` electrostatics:

| Interaction / Trajectory Observable | GROMACS (``\text{nm}, \text{kJ}\cdot\text{mol}^{-1}, \text{ps}``) | AMBER/AKMA (``\text{Å}, \text{kcal}\cdot\text{mol}^{-1}, \text{AKMA}``) | Rel. Error (`Float64`) | Rel. Error (`Float32 :fixed64`) |
|---|---:|---:|---:|---:|
| **Harmonic bonds** (`9` heavy bonds) | ``+15.721886\text{ kJ}\cdot\text{mol}^{-1}`` | ``+3.757621\text{ kcal}\cdot\text{mol}^{-1}`` | ``1.36\times 10^{-15}`` | ``2.31\times 10^{-6}`` |
| **Harmonic angles** (`36` angles) | ``+34.370290\text{ kJ}\cdot\text{mol}^{-1}`` | ``+8.214696\text{ kcal}\cdot\text{mol}^{-1}`` | ``6.20\times 10^{-16}`` | ``2.09\times 10^{-6}`` |
| **Fourier dihedrals** (`29` `ff99SB` terms) | ``+46.117828\text{ kJ}\cdot\text{mol}^{-1}`` | ``+11.022425\text{ kcal}\cdot\text{mol}^{-1}`` | ``6.16\times 10^{-16}`` | ``2.50\times 10^{-7}`` |
| **Harmonic impropers** (`4` amide planes) | ``+2.072226\text{ kJ}\cdot\text{mol}^{-1}`` | ``+0.495274\text{ kcal}\cdot\text{mol}^{-1}`` | ``8.57\times 10^{-16}`` | ``3.77\times 10^{-7}`` |
| **`C²-ESP` Coulomb** (incl. 1–2/1–3 & `1/1.2` 1–4) | ``-25{,}747.680\text{ kJ}\cdot\text{mol}^{-1}`` | ``-6{,}153.843\text{ kcal}\cdot\text{mol}^{-1}`` | ``1.84\times 10^{-15}`` | ``9.76\times 10^{-7}`` |
| **Lennard-Jones** (incl. 1–2/1–3 & `0.5` 1–4) | ``+3{,}497.240\text{ kJ}\cdot\text{mol}^{-1}`` | ``+835.860\text{ kcal}\cdot\text{mol}^{-1}`` | ``3.38\times 10^{-15}`` | ``3.94\times 10^{-7}`` |
| **Total potential energy ``U_{\text{pot}}``** | ``-22{,}152.158\text{ kJ}\cdot\text{mol}^{-1}`` | ``-5{,}294.493\text{ kcal}\cdot\text{mol}^{-1}`` | **``1.48\times 10^{-15}``** | **``1.20\times 10^{-6}``** |
| **Virial trace ``\operatorname{tr}(\mathbf{W})``** | ``+61{,}504.235\text{ kJ}\cdot\text{mol}^{-1}`` | ``+14{,}699.865\text{ kcal}\cdot\text{mol}^{-1}`` | ``1.54\times 10^{-15}`` | ``4.85\times 10^{-7}`` |
| **All ``3N`` atomic forces (RMS / Max)** | ``583.006\text{ kJ}\cdot\text{mol}^{-1}\cdot\text{nm}^{-1}`` | ``13.934\text{ kcal}\cdot\text{mol}^{-1}\cdot\text{Å}^{-1}`` | **``1.79\times 10^{-15}`` / ``5.00\times 10^{-15}``** | **``1.67\times 10^{-6}`` / ``5.93\times 10^{-6}``** |
| **`500`-step NVE traj. (`1.0 ps`, `Float64`)** | `SETTLE` + `ConstraintClusters` | Matched `dt = 0.040910 AKMA` | ``\max\vert \Delta U/U\vert  = 1.30\times 10^{-10}``, ``\max\vert \Delta T\vert  = 2.00\times 10^{-7}\text{ K}`` | ``\max\vert \Delta\phi\vert  = 1.23\times 10^{-8\circ}``, ``\max\vert \Delta\psi\vert  = 8.39\times 10^{-9\circ}`` |

Every single force-field component and constrained dynamical observable agrees to machine epsilon in `Float64` (`≤ 5.0×10⁻¹⁵` single-point, `≤ 1.3×10⁻¹⁰` over `500` NVE steps) and to `< 6×10⁻⁶` in `Float32 :fixed64`, confirming strict unit-system independence across the entire `ParticleDynamics` GPU biomolecular engine.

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
