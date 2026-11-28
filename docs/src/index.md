```@raw html
---
layout: home

hero:
  name: "ParticleDynamics"
  text: "GPU-Native Molecular Dynamics in Pure Julia"
  tagline: "Fast, accurate, CUDA-graph-batched simulations — from simple fluids and active matter to lipid bilayers with LJPME, 4 fs HMR proteins, and GPU machine-learned potentials."
  image:
    src: /logo.png
    alt: ParticleDynamics logo
  actions:
    - theme: brand
      text: Get Started →
      link: /quickstart
    - theme: alt
      text: 14 Validation Tutorials
      link: /tutorials/
    - theme: alt
      text: API Reference
      link: /reference/workflow_api

features:
  - icon: ⚡
    title: Flat CUDA-Graph GPU Runtime
    details: Device-resident flat CUDA graphs with K=40/50 super-batching, molecule-anchored cluster pairs, opt-in symplectic BAOAB-RESPA, deterministic :fixed64 accumulation, and 0 B PTX spills.
    link: /developer/architecture
  - icon: 🧲
    title: Dual-Mesh C²-ESP & LJPME
    details: Smooth prolate Ewald electrostatics and 1/r⁶ lattice dispersion sharing one CompactFFT mesh up to 128³ — with analytical PME/Verlet auto-tuners and zero truncated-LJ interface artifacts.
    link: /manual/electrostatics
  - icon: 🧬
    title: Biomolecular Force Fields & 4 fs HMR
    details: Full typed bonded stack, 1–4 scaling, closed-form :df64 SETTLE water, analytical X–Hₙ ConstraintClusters, exact constrained-BAOAB projections, and out-of-place energy-only NPT-MC.
    link: /manual/bonded_minimization_npt
  - icon: 🤖
    title: Native GPU MLIPs & Custom Potentials
    details: CUDA-graph-capturable AbstractExternalPotential (MACE, Orb, additive fields) and GPU-isbits AbstractPairPotential extensions via pure Julia multiple dispatch.
    link: /manual/forces
  - icon: 🌊
    title: Soft Matter, Active & 2D/3D Physics
    details: First-class 2D and 3D periodic systems covering Kremer–Grest polymers, AOUP active matter, two-temperature mixtures, confined nanopores, and polyelectrolytes.
    link: /tutorials/T11_active_matter_twot
  - icon: 🔬
    title: 14 Literature-Validated Tutorials
    details: Self-contained GPU validation suite reproducing classic benchmarks with block-averaged error bars, 28 figures, 14 studio Fresnel snapshots, and 10 live dashboard movies.
    link: /tutorials/
---
```

```@raw html
<div class="pd-home-shell vp-doc">

  <div class="pd-section-header" style="margin-top: 1.4rem;">
    <div>
      <div class="pd-section-eyebrow">Verified v1.0.0 Performance &amp; Accuracy · NVIDIA RTX 3090</div>
      <h2>Engine Benchmarks</h2>
    </div>
    <a class="pd-home-link" href="./developer/testing_and_benchmarking">Verification &amp; Benchmarks →</a>
  </div>

  <div class="pd-stats-grid">
    <div class="pd-stat-card">
      <div class="pd-stat-value">1.04–1.30×</div>
      <div class="pd-stat-label">Faster than OpenMM + cuPotential</div>
      <div class="pd-stat-sub">Beats OPcuPO on 5/5 biomolecular NPT-MC workloads at 0.90 nm PME (1.04–1.09×), 4/5 NVT + 30k SPC/E, and 1.22–1.30× on LJPME 0.70 nm (up to 1.48× M=2 RESPA).</div>
    </div>
    <div class="pd-stat-card is-teal">
      <div class="pd-stat-value">1.8–2.1×</div>
      <div class="pd-stat-label">Faster than GROMACS 2026.2 GPU</div>
      <div class="pd-stat-sub">1.83–1.89× faster on 30k rigid SPC/E water &amp; 5 M NaCl PME (0.90 nm) and 1.20–2.13× across pure LJ fluids.</div>
    </div>
    <div class="pd-stat-card">
      <div class="pd-stat-value">#1 (6 / 6)</div>
      <div class="pd-stat-label">Single-Frame Force Accuracy</div>
      <div class="pd-stat-sub">Lower RMS force error vs. exact 128³ Float64 Ewald reference than both OpenMM and GROMACS on every system.</div>
    </div>
    <div class="pd-stat-card is-teal">
      <div class="pd-stat-value">4,270 ns/d</div>
      <div class="pd-stat-label">4 fs HMR Explicit-Solvent MD</div>
      <div class="pd-stat-sub">Analytical :df64 SETTLE + X–Hₙ ConstraintClusters, exact constrained-BAOAB velocity projections &amp; bitwise GSD restarts.</div>
    </div>
  </div>

  <div class="pd-section-header">
    <div>
      <div class="pd-section-eyebrow">Path-Traced GPU Trajectories · Live Validation Dashboards</div>
      <h2>Fresnel Studio Showcase</h2>
    </div>
    <a class="pd-home-link" href="./tutorials/">Explore all 14 tutorials &amp; 10 movies →</a>
  </div>

  <div class="pd-gallery">
    <div class="pd-gallery-item">
      <video autoplay loop muted playsinline controls preload="metadata">
        <source src="./assets/tutorials/t14_movie.mp4" type="video/mp4">
      </video>
      <div class="pd-gallery-meta">
        <a href="./tutorials/T14_bilayer_protein_npt">T14: Lipid Bilayer LJPME &amp; 4 fs α-Helix</a>
        <span class="pd-badge-movie">Movie</span><br>
        Semiisotropic LJPME DMPC bilayer (15,872 atoms, 844 ns/day) and 4 fs HMR Ace–Ala₁₂–Nme with live area-per-lipid &amp; RMSD.
      </div>
    </div>
    <div class="pd-gallery-item">
      <video autoplay loop muted playsinline controls preload="metadata">
        <source src="./assets/tutorials/t13_movie.mp4" type="video/mp4">
      </video>
      <div class="pd-gallery-meta">
        <a href="./tutorials/T13_alanine_dipeptide_hmr">T13: Alanine Dipeptide 4 fs HMR</a>
        <span class="pd-badge-movie">Movie</span><br>
        Live β/PII ↔ αR conformational transitions tracked directly on the 2D Ramachandran free-energy surface F(φ, ψ).
      </div>
    </div>
    <div class="pd-gallery-item">
      <video autoplay loop muted playsinline controls preload="metadata">
        <source src="./assets/tutorials/t11_movie.mp4" type="video/mp4">
      </video>
      <div class="pd-gallery-meta">
        <a href="./tutorials/T11_active_matter_twot">T11: Active AOUP MIPS &amp; Weber Two-T</a>
        <span class="pd-badge-movie">Movie</span><br>
        Split active motility-induced phase separation and hot–cold two-temperature hexatic demixing with live order parameters.
      </div>
    </div>
    <div class="pd-gallery-item">
      <video autoplay loop muted playsinline controls preload="metadata">
        <source src="./assets/tutorials/t12_movie.mp4" type="video/mp4">
      </video>
      <div class="pd-gallery-meta">
        <a href="./tutorials/T12_kremer_grest_polymers">T12: Entangled Kremer–Grest Melts</a>
        <span class="pd-badge-movie">Movie</span><br>
        8,000-bead entangled polymer melt (N = 100) displaying the Rouse → reptation downturn g₁(t)/t¹ᐟ² and bitwise GSD restarts.
      </div>
    </div>
  </div>

  <div class="pd-section-header">
    <div>
      <div class="pd-section-eyebrow">Declarative Workflow API · Pure Julia 1.11+ &amp; CUDA</div>
      <h2>Install &amp; Run in Minutes</h2>
    </div>
    <a class="pd-home-link" href="./quickstart">Full Quickstart Guide →</a>
  </div>

</div>
```

```@raw html
<div class="pd-home-shell vp-doc" style="margin-top: -2.4rem;">
```

Install `ParticleDynamics` from the Julia General registry (requires a CUDA-capable NVIDIA GPU and Julia 1.11+):

```julia
using Pkg
Pkg.add("ParticleDynamics")
```

Assemble a system, forces, integrator, observables, and writers declaratively — `run!` owns the CUDA-graph-batched timestep loop:

```julia
using ParticleDynamics

sim = Simulation(
    system;
    groups = Groups(all_atoms),
    integrator = Integrator(
        dt = 0.002,
        scheme = BAOABFast(),
        forces = [lj, esp],
        methods = [Langevin(all_atoms; gamma = 1.0, kT = 2.479)],
        constraints = [RigidWaterConstraint(waters; settle_mode = :df64)],
        barostat = StochasticCellRescaling(pressure = 0.06022, kT = 2.479),
    ),
    observables = [thermo, press],
    writers = [TableWriter("thermo.csv"; every = 200), GSDWriter("traj.gsd"; every = 1_000)],
)

run!(sim, Stage(:equilibrate, steps = 50_000))
reset_observables!(sim)
run!(sim, Stage(:production, steps = 500_000))
```

## What Will You Simulate?

| Domain | Key Capabilities | Where to Start |
|:--|:--|:--|
| **Lipid Membranes & Biomolecules** | Dual-mesh `C²-ESP` + `DispersionESP` (`LJPME`), semiisotropic NPT, `4 fs` HMR, `:df64` `SETTLE` & `ConstraintClusters` | [T14: Bilayer & α-Helix](tutorials/T14_bilayer_protein_npt.md) · [T13: Alanine Dipeptide](tutorials/T13_alanine_dipeptide_hmr.md) |
| **Aqueous Solutions & Interfaces** | `SPC/E`, `TIP3P`, concentrated `0–5 m` NaCl electrolytes, Yeh–Hummer `1/L` scaling, slab surface tension | [T04: Rigid Water](tutorials/T04_rigid_water_spce_tip3p.md) · [T06: LJPME Slab](tutorials/T06_ljpme_surface_tension.md) · [T07: NaCl](tutorials/T07_nacl_electrolytes.md) |
| **Polymers, Polyelectrolytes & Pores** | `FENE` + `WCA`, semi-flexible angles, bitwise GSD restarts, DNA Manning condensation, `FreezeGroup` FCC walls | [T12: Entangled Melts](tutorials/T12_kremer_grest_polymers.md) · [T08: DNA](tutorials/T08_dna_manning_condensation.md) · [T09: Nanopores](tutorials/T09_slit_nanopore_confinement.md) |
| **2D Melting, Active & Nonequilibrium** | 2D `PeriodicBox`, `ActiveOrnsteinUhlenbeck`, two-temperature mixtures, Jarzynski work & PMF, `BAOAB`/`CSVR`/`NHC` | [T10: 2D Hexatic](tutorials/T10_2d_melting_hexatic.md) · [T11: AOUP & Two-T](tutorials/T11_active_matter_twot.md) · [T03: Jarzynski](tutorials/T03_jarzynski_free_energy.md) |
| **Machine-Learned & Custom Potentials** | CUDA-graph-capturable `AbstractExternalPotential`, MACE & Orb integrations, GPU-isbits `AbstractPairPotential` | [Interactions & GPU MLIPs](manual/forces.md) · [Where to Touch](developer/where_to_touch.md) |

```@raw html
</div>
```
