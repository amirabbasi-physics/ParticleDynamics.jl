```@raw html
---
layout: home

hero:
  name: "ParticleDynamics"
  text: "GPU-native molecular dynamics in pure Julia"
  tagline: "Device-resident CUDA-graph simulations for atomic fluids, soft and active matter, interfacial slabs, 4 fs biomolecules, and GPU machine-learned potentials."
  image:
    src: /logo.png
    alt: ParticleDynamics logo
  actions:
    - theme: brand
      text: Get Started
      link: /quickstart
    - theme: alt
      text: Tutorials
      link: /tutorials/
    - theme: alt
      text: API Reference
      link: /reference/workflow_api
---
```

```@raw html
<div class="pd-home-shell vp-doc">

  <div class="pd-metrics">
    <div>
      <div class="pd-metric-value">10,681 steps/s</div>
      <div class="pd-metric-label">DHFR 23.6k LJPME</div>
      <div class="pd-metric-sub">4 fs HMR, RESPA M=2 on RTX 3090 (9,980 steps/s at M=1; 9,746 steps/s PME 0.90 nm).</div>
    </div>
    <div>
      <div class="pd-metric-value">3,769 steps/s</div>
      <div class="pd-metric-label">Water 100k LJPME</div>
      <div class="pd-metric-sub">100,002 atoms, RESPA M=2 on RTX 3090 (3,330 steps/s M=1; 3,282 steps/s NPT-CR).</div>
    </div>
    <div>
      <div class="pd-metric-value">53-bit DF64</div>
      <div class="pd-metric-label">FP32-ALU :mixed Precision</div>
      <div class="pd-metric-sub">Full Float64 NVE conservation on FP32 ALUs, default :df64 constraints, #1 force parity (6/6).</div>
    </div>
    <div>
      <div class="pd-metric-value">14 suites</div>
      <div class="pd-metric-label">Validated Physics Tutorials</div>
      <div class="pd-metric-sub">LJ EOS, rigid water, LJPME interfaces, electrolytes, polymers, active matter, and 4 fs HMR.</div>
    </div>
  </div>

  <div class="pd-section-header">
    <div>
      <div class="pd-section-eyebrow">Architecture</div>
      <h2>Core Capabilities</h2>
    </div>
    <a class="pd-home-link" href="./developer/testing_and_benchmarking">Benchmarks &amp; verification →</a>
  </div>

  <div class="pd-pillars">
    <div class="pd-pillar">
      <a class="pd-pillar-title" href="./developer/architecture">Flat CUDA-Graph Runtime</a>
      <p>Device-resident CUDA graphs with K-step and NPT super-batching, molecule-anchored cluster pairs, and deterministic 64-bit fixed-point force accumulation.</p>
    </div>
    <div class="pd-pillar">
      <a class="pd-pillar-title" href="./manual/electrostatics">7-Method Electrostatics, BCC &amp; Multipoles</a>
      <p>Exact grid-inverted C²-ESP (B₂*g / B₄*g), two-coset BCC, u-series, Midtown splines, Rank-2 TriMesh dispersion, L=0–2 MultipoleMesh, TriclinicBox3, and SmallMeshFFT/CompactFFT.</p>
    </div>
    <div class="pd-pillar">
      <a class="pd-pillar-title" href="./manual/bonded_minimization_npt">DF64 :mixed, Bonded v2, NPT &amp; PIMD</a>
      <p>53-bit DF64 :mixed precision, BondedOwnerTiles v2 with open K=2..6 kinds, :df64 SETTLE/ConstraintClusters, triclinic anisotropic NPT, AuxiliaryDOFSpec, and batched PIMD.</p>
    </div>
    <div class="pd-pillar">
      <a class="pd-pillar-title" href="./manual/forces">Custom, Tabulated &amp; ML Potentials</a>
      <p>Concurrent CUDA-graph-capturable AbstractExternalPotential (:replace, :replace_pairs, :additive), AbstractClusterPairFunctor, warped/multi-channel cubic tables, and ClusterEdgeList.</p>
    </div>
    <div class="pd-pillar">
      <a class="pd-pillar-title" href="./tutorials/T11_active_matter_twot">2D/3D Soft &amp; Active Matter</a>
      <p>Periodic 2D and 3D systems covering Kremer–Grest polymers, AOUP active matter, two-temperature mixtures, confined nanopores, and electrolytes.</p>
    </div>
    <div class="pd-pillar">
      <a class="pd-pillar-title" href="./tutorials/">14 Validated Tutorials</a>
      <p>Self-contained GPU validation scripts reproducing published benchmarks with block-averaged uncertainties, figures, and path-traced trajectories.</p>
    </div>
  </div>

  <div class="pd-section-header">
    <div>
      <div class="pd-section-eyebrow">Path-Traced GPU Trajectories</div>
      <h2>Selected Simulations</h2>
    </div>
    <a class="pd-home-link" href="./tutorials/">All 14 tutorials →</a>
  </div>

  <div class="pd-gallery">
    <div class="pd-gallery-item">
      <video autoplay loop muted playsinline controls preload="metadata">
        <source src="./assets/tutorials/t14_movie.mp4" type="video/mp4">
      </video>
      <div class="pd-gallery-meta">
        <span class="pd-gallery-code">T14</span><a href="./tutorials/T14_bilayer_protein_npt">Lipid Bilayer LJPME &amp; 4 fs α-Helix</a><br>
        Semi-isotropic LJPME DMPC bilayer (15,872 atoms) and 4 fs HMR Ace–Ala₁₂–Nme.
      </div>
    </div>
    <div class="pd-gallery-item">
      <video autoplay loop muted playsinline controls preload="metadata">
        <source src="./assets/tutorials/t13_movie.mp4" type="video/mp4">
      </video>
      <div class="pd-gallery-meta">
        <span class="pd-gallery-code">T13</span><a href="./tutorials/T13_alanine_dipeptide_hmr">Alanine Dipeptide 4 fs HMR</a><br>
        β/PII ↔ αR transitions mapped onto the 2D Ramachandran surface F(φ, ψ).
      </div>
    </div>
    <div class="pd-gallery-item">
      <video autoplay loop muted playsinline controls preload="metadata">
        <source src="./assets/tutorials/t11_movie.mp4" type="video/mp4">
      </video>
      <div class="pd-gallery-meta">
        <span class="pd-gallery-code">T11</span><a href="./tutorials/T11_active_matter_twot">Active AOUP MIPS &amp; Two-T WCA</a><br>
        Motility-induced phase separation and purely repulsive 2D WCA demixing.
      </div>
    </div>
    <div class="pd-gallery-item">
      <video autoplay loop muted playsinline controls preload="metadata">
        <source src="./assets/tutorials/t12_movie.mp4" type="video/mp4">
      </video>
      <div class="pd-gallery-meta">
        <span class="pd-gallery-code">T12</span><a href="./tutorials/T12_kremer_grest_polymers">Entangled Kremer–Grest Melts</a><br>
        Polymer melt showing the Rouse-to-entanglement downturn g₁(t)/t¹ᐟ².
      </div>
    </div>
  </div>

  <div class="pd-section-header">
    <div>
      <div class="pd-section-eyebrow">Julia 1.11+ &amp; CUDA</div>
      <h2>Install &amp; Run</h2>
    </div>
    <a class="pd-home-link" href="./quickstart">Quickstart guide →</a>
  </div>

</div>
```

```@raw html
<div class="pd-home-shell vp-doc" style="margin-top: -3.2rem;">
```

```julia
using Pkg
Pkg.add("ParticleDynamics")
```

```julia
using ParticleDynamics

sim = Simulation(
    system;
    groups = Groups(all_atoms),
    integrator = Integrator(
        dt = 0.002,
        scheme = BAOABFast(),
        forces = [lj, esp, disp],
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

### Simulation Domains

| Domain | Implemented Methods | Starting Points |
|:--|:--|:--|
| **Lipid Membranes & Biomolecules** | Dual-mesh `C²-ESP` + `DispersionESP`, semi-isotropic NPT, `4 fs` HMR, `:df64` `SETTLE` & `ConstraintClusters` | [T14: Bilayer & α-Helix](tutorials/T14_bilayer_protein_npt.md) · [T13: Alanine Dipeptide](tutorials/T13_alanine_dipeptide_hmr.md) |
| **Aqueous Solutions & Interfaces** | `SPC/E`, `TIP3P`, `0–5 m` NaCl electrolytes, Rank-1 SVD LB dispersion, Yeh–Hummer `1/L` scaling, slab surface tension | [T04: Rigid Water](tutorials/T04_rigid_water_spce_tip3p.md) · [T06: LJPME Slab](tutorials/T06_ljpme_surface_tension.md) · [T07: NaCl](tutorials/T07_nacl_electrolytes.md) |
| **Polymers, Polyelectrolytes & Pores** | `FENE` + `WCA`, semi-flexible angles, `Float64` unwrapped MSD, GSD restarts, Manning condensation, `FreezeGroup` walls | [T12: Entangled Melts](tutorials/T12_kremer_grest_polymers.md) · [T08: DNA](tutorials/T08_dna_manning_condensation.md) · [T09: Nanopores](tutorials/T09_slit_nanopore_confinement.md) |
| **2D Melting, Active & Nonequilibrium** | 2D `PeriodicBox`, `ActiveOrnsteinUhlenbeck`, two-temperature mixtures, Jarzynski work & PMF, `BAOAB`/`CSVR`/`NHC` | [T10: 2D Hexatic](tutorials/T10_2d_melting_hexatic.md) · [T11: AOUP & Two-T](tutorials/T11_active_matter_twot.md) · [T03: Jarzynski](tutorials/T03_jarzynski_free_energy.md) |
| **MLIPs & Custom Potentials** | CUDA-graph-capturable `AbstractExternalPotential` (MACE & Orb examples), GPU-isbits `AbstractPairPotential` | [Interactions & GPU MLIPs](manual/forces.md) · [Where to Touch](developer/where_to_touch.md) |

```@raw html
</div>
```
