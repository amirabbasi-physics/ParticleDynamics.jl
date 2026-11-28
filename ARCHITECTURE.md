# ParticleDynamics Architecture

Quick-start architectural map of `ParticleDynamics` (`v1.0.0`) for contributors and coding agents. For deep subsystem internals, modification cookbooks, CUDA invariants, verification protocols, and the 2D feature parity roadmap, follow the guides in `docs/src/developer/`.

## Design Principles

1. **100% Pure Julia + CUDA.jl, GPU-Resident Execution** — Every production kernel (pair traversal, cluster-pair Newton-3 tiles, 3D compact shared-memory FFTs, `P=4` `C²-ESP` single/dual meshes, holonomic SETTLE/SHAKE/RATTLE constraints, thermostats, barostats, and custom potentials) is written in Julia and compiled via `CUDA.jl`. There is no C/C++ build step and no CPU simulation fallback; `CUDA.allowscalar(false)` is enforced across the test suite.
2. **Zero Device-Specific Hardcoding** — Register limits, occupancy-aware block sizes, shared-memory carveouts, split factors, and `CompactPencilFFTPlan` `XYMODE` choices are computed dynamically at runtime from `CUDA.attribute` queries (`_device_caps()` in `ClusterPairs` and `Electrostatics`, `_rw_df64_launch_cfg` and `_cc_warp_launch_cfg` in `DeviceEngine`).
3. **Strict `< 700`-Line Acyclic Modularity** — The codebase spans 222 `.jl` files (~68.7k LOC total) with every source file strictly under 700 lines (max 695 lines) and a strictly acyclic module include DAG in `src/ParticleDynamics.jl`. Each subsystem (`DeviceEngine`, `ClusterPairs`, `Electrostatics`, `ConstraintClusters`, `Workflow`) is layered so lower layers never reach upward.
4. **Native Flat CUDA-Graph Replay & Super-Batching** — All production dynamics execute inside `DeviceEngine` via flat instantiated `CUDA.CuGraph`s (`CUDA.capture!` + `cuStreamBeginCaptureToGraph` + `CUDA.upload(exec)`) with device-side conditional nodes (`CU_GRAPH_NODE_TYPE_CONDITIONAL`), host-scheduled `:fast` / `:prune` / `:build` specialization, multi-cycle K-step batching (`step_many!`, up to `K=40`/`50`), full-cycle NPT super-batches (`:npt_cr_cycle`, `:npt_mc_cycle`), and opt-in symplectic reciprocal-space `BAOAB-RESPA` (`mts_mesh_interval`) with zero host synchronization between output boundaries.
5. **Deterministic `:fixed64` Force Accumulation** — `ClusterPairs` supports `force_accumulation=:fixed64` (`Fixed64ForceMatrix`), converting Float32 pair forces to 64-bit fixed-point integers with an adaptive power-of-two scale (`_compute_fixed64_scale`, default `2^30`), clamped deferred-check accumulation (`_f32_to_i64_clamped_rni` + sticky NaN-preserving `_fmax_nan_abs_f32` epilogue check), and `CL_ERR_FIXED64_OVERFLOW` / `CL_ERR_FIXED64_NONFINITE` latching for bitwise reproducible summation.
6. **Open Multiple Dispatch Extensibility** — Users extend physics, measurement, and I/O without modifying package internals by subtyping `AbstractPairPotential`, `AbstractExternalPotential` (including zero-sync GPU-capturable native-Julia MLIPs), `Workflow.Observable`, and `Workflow.Writer`.

## Module Dependency DAG

`src/ParticleDynamics.jl` includes 18 submodules in strict topological order (19 Julia modules total including the umbrella `ParticleDynamics`; `SimulationCore` additionally includes the top-level files `src/SimulationState.jl` and `src/SimulationBuild.jl`):

```mermaid
flowchart TD
    DEF["Definitions (boxes, params, @red atomics)"]
    BKD["Backends (CUDABackend, compat probe)"]
    II["IntegratorInterfaces (AbstractIntegratorSpec)"]

    NL["NeighborLists (ELL, stencil, conditional graphs)"]
    BF["BondedForces (BondList, typed BondedTerms)"]
    NBF["NonBondedForces (PairMath, LJ ELL kernels)"]
    ES["Electrostatics (PME/PPPM/ESP, CompactFFT, Dispersion)"]
    RWC["RigidWaterConstraints (SETTLE/RATTLE, DF64)"]
    CC["ConstraintClusters (Star + SMEM General SHAKE/RATTLE)"]
    PG["ParticleGroups (ParticleSelection, ParticleGroup)"]
    IG["InitGenerators (2D hex & 3D FCC builders)"]

    CP["ClusterPairs (Newton-3 tiles, Fixed64, prune/build)"]
    COL["Collisions (contact tracking)"]

    SC["SimulationCore (SimulationState, SimulationBuild, Minimization)"]
    DE["DeviceEngine (6-layer CUDA-graph engine)"]
    FLT["Filters (group params, freeze, bath assignment)"]
    WR["Writers (GSD, XYZ, CSV, restarts)"]
    WF["Workflow (Simulation, Forces, Observables, Writers)"]
    PD["ParticleDynamics (root umbrella & exports)"]

    DEF --> NL
    DEF --> BF
    DEF --> NBF
    DEF --> ES
    DEF --> CP
    DEF --> RWC
    DEF --> CC
    DEF --> COL
    DEF --> PG
    DEF --> IG
    BKD --> PG

    NL --> NBF
    NL --> ES
    NL --> COL
    ES --> CP

    DEF --> SC
    BKD --> SC
    II --> SC
    NL --> SC
    NBF --> SC
    BF --> SC
    ES --> SC
    CP --> SC
    RWC --> SC
    CC --> SC
    COL --> SC

    SC --> DE
    NL --> DE
    NBF --> DE
    BF --> DE
    ES --> DE
    CP --> DE
    RWC --> DE
    CC --> DE
    COL --> DE

    BKD --> FLT
    DEF --> FLT
    PG --> FLT
    SC --> FLT

    SC --> WR
    ES --> WR

    DE --> WF
    FLT --> WF
    SC --> WF
    WR --> WF
    ES --> WF
    BF --> WF
    NL --> WF
    COL --> WF

    WF --> PD
    IG --> PD
```

## Directory Map

| Directory | Owning Module(s) | Responsibility |
| :--- | :--- | :--- |
| `src/gpu/` | `Definitions` | Relaxed monotonic GPU/block atomic reduction macro (`@red`, `red_add!`) in `src/gpu/RelaxedAtomics.jl`. |
| `src/geometry/` | `Definitions` | Periodic minimum-image displacement helpers (`src/geometry/PeriodicDisplacement.jl`). |
| `src/random/` | `Definitions`, `SimulationCore` | Multi-mode OU spectrum types (`src/random/OUSpectrum.jl`) and stochastic noise builders (`src/random/NoiseConstruction.jl`). |
| `src/neighbors/` | `NeighborLists` | Dense/stencil/all-pairs ELL lists, `DeviceNeighborWorkspace`, and CUDA conditional graph primitives (`src/neighbors/DeviceConditionalGraph.jl`). |
| `src/nonbonded/` | `NonBondedForces` | Core pair math (`PairMath.jl`) and tuned serial 3D LJ ELL kernels (`LJELLEngineKernels.jl`). |
| `src/clusterpairs/` | `ClusterPairs` | 4-layer Newton-3 8x8 tile engine: NVPTX primitives, block/warp scans, direct-`r²` monomial pair evaluator (`PairKernelsF32Eval.jl`), slot pack/scatter + deferred-check `Fixed64ForceMatrix`, molecule-anchored outer build (`ListCluster.jl`) with intra-C8 zero-LJ segregation, AABB-only F32 prune (`ListPrune.jl`), tile-split `fast_clean` + `slow_flat` (`sh_id == 28` self-`C₈`, `PairKernelsF32Split.jl`), `DualRC` (`PairKernelsF32DualRC.jl`), and out-of-place MC energy-only kernels (`PairKernelsF32MC.jl`). |
| `src/electrostatics/` | `Electrostatics` | Prolate/B-spline windows (`windows/`), orthorhombic octant `G_oct`/`Vc_oct` spectral influence tables (`influence/`), coalesced `posq` + slot `s6` single-mesh `P=4`/`P=5` SMEM spread/gather (`mesh/`), dynamic `CompactPencilFFTPlan` up to `128³` with `0 B` MC energy split (`fft/`), fused dual-mesh `(q, sqrt(c6))` (`dual/`), and `ElectrostaticsSolver` / `DispersionSolver`. |
| `src/constraints/` | `RigidWaterConstraints`, `ConstraintClusters` | Double-float (`FloatFloat.jl`), closed-form scalar & 3-lane warp SETTLE/RATTLE (`water/`), and vertex-disjoint star + SMEM-resident general constraint solvers (`clusters/`). |
| `src/bonded/` | `BondedForces` | Legacy `BondList` harmonic/1-kernel FENE kernels and grouped typed `BondedTerms` (bonds, angles, Urey-Bradley, periodic/OPLS/Ryckaert-Bellemans dihedrals, impropers). |
| `src/collisions/` | `Collisions` | Per-type pair contact counting kernels and state API. |
| `src/engine/` | `DeviceEngine` | Strict 6-layer flat CUDA-graph execution engine: primitives/2D+3D ELL fusion/features (top-level), rigid-water (`BAOAB`/`CSVR`/`NVE`) & constrained-BAOAB solute inter-step fusion (`water/`), cluster scheduling & `mts_mesh_interval` RESPA (`cluster/`), flat graph/batch capture (`run/`), device C-rescale & out-of-place energy-only MC barostats with 3-axis parallel Euler scaling (`barostat/`), and `StateEngine` lifecycle/recovery/scheduler (`state/`). |
| `src/simulation/` | `SimulationCore` | Integrator specs (incl. uniform `friction_rate` / `tau` Langevin constructors), `AbstractExternalPotential` & `AbstractPairPotential` traits, energy/virial evaluation, FIRE/SD minimization, cell updates, host barostat definitions, and subsystem couplings (incl. molecule-anchor hints). |
| `src/filters/` | `Filters` | Selection resolution, group parameter setters (incl. `set_friction_rate!`), freeze controls, and NHC/CSVR bath assignment. |
| `src/io/` | `Writers` | HOOMD-schema GSD chunk/topology/frame writers (`src/io/gsd/`), restart serialization (`src/io/RestartIO.jl`), and procedural `write_xyz!` / `write_observables_csv!` helpers (`src/io/CSVXYZWriters.jl`). |
| `src/workflow/` | `Workflow` | Declarative user facade: `ParticleSystem`, `Forces`, `Bonded`, `src/workflow/electrostatics/`, `Dispersion`, `AutoTune` (`verlet_buffer_skin`, `tune_pme_parameters`), `Respa` (`check_respa_stability`, `respa_engine_config`), `Integrator`, `Barostats`, `Thermostats`, open-dispatch `src/workflow/observables/` and `src/workflow/writers/`, `Schedules`, `Stages`, `RunLoop`, and `Minimization`. |

## Execution Pipeline at a Glance

```
Workflow.run!(sim, Stage(...))
  └─▶ SimulationCore.step_many! / step!
        └─▶ DeviceEngine._engine_step_many! / _engine_step! (Layer 6: src/engine/state/BatchScheduler.jl)
              ├─ Host-only StateEngine._fingerprint check (0 GPU syncs on hit)
              ├─ Select cached CUDA graph:
              │    • Full-cycle NPT super-batch (:npt_cr_cycle, :npt_mc_cycle)
              │    • K-step NVT batch (:list_cycle, :prune_cycle, :fast_only, :plain_batch)
              │    • Single step (:fast, :prune, :build, :plain, :sampled, :event, :virial, :mc_step)
              ├─ Inter-step BAOAB + pack_posq + scatter-into-BAOAB fusion (Layer 3: src/engine/water/)
              ├─ Parallel graph branches: ClusterPairs direct space ‖ Electrostatics CompactFFT mesh ‖ side bath
              └─ Periodic host boundary (BOUNDARY_LAUNCHES = 1000 or observable read):
                   • Verify DN_STEP == launched; sync barostat & ordering state
                   • Transparently recover & replay on ELL/cluster capacity or GEOMETRY_SHRINK crossing
```

## Hard Engineering Invariants

Before editing any file under `src/`, check these non-negotiable rules (detailed in `docs/src/developer/cuda_hygiene.md`):

- **Relaxed atomics only**: Use `Definitions.@red` (`src/gpu/RelaxedAtomics.jl`) for force/energy/mesh sums; never use `CUDA.@atomic` in reduction hot paths.
- **Zero PTX `.local` spills**: Production kernels must compile with `CUDA.memory(k).local == 0` and zero `.local` stack allocations; never use `@noinline` or defaulted trailing arguments on GPU device helpers.
- **Hardware-agnostic launches**: Derive CTA sizes, register limits, SMEM carveouts, and FFT `XYMODE` dynamically via `CUDA.attribute` (`_device_caps()`), never hardcoded GPU specs.
- **Modularity & repo hygiene**: Keep every `src/**/*.jl` file strictly `<= 700` lines, preserve strict module acyclicity, pass `compute-sanitizer --tool memcheck --error-exitcode=99`, and never commit `Manifest.toml`.

## Developer Guides

Deep technical documentation lives in `docs/src/developer/`:

- **[System Architecture & Feature Composition](docs/src/developer/architecture.md)** — Full module DAG, 6-layer `DeviceEngine` internals, `StateEngine` lifecycle & recovery, super-batching, inter-step BAOAB/scatter fusion, `ClusterPairs` & `Electrostatics` kernel architectures, and the complete feature-composition truth table.
- **[Where to Touch: Developer Modification Cookbook](docs/src/developer/where_to_touch.md)** — File-by-file checklists and minimal code skeletons for adding custom pair potentials, native-Julia GPU MLIPs (`AbstractExternalPotential`), bonded families, integrators, barostats, constraints, k-space methods, and workflow observables/writers.
- **[CUDA Engineering Hygiene & Invariants](docs/src/developer/cuda_hygiene.md)** — Mandatory GPU rules: relaxed `@red` atomics vs `CUDA.@atomic`, zero `@noinline` / trailing defaults, `0 B` PTX `.local` spill verification, adaptive `:fixed64` overflow latching, `CUDA.attribute` launch sizing, `compute-sanitizer`, `< 700`-line modularity, and `Manifest.toml` hygiene.
- **[Testing, Verification & Benchmarking](docs/src/developer/testing_and_benchmarking.md)** — CPU vs GPU test architecture, golden fixtures, chunked `compute-sanitizer` runs, single-frame `128^3 Float64` Ewald force-parity protocol, and reproducible GPU throughput benchmarking with Nsight Systems (`nsys`).
- **[2D Support & Feature Parity Roadmap](docs/src/developer/2d_roadmap.md)** — Exact inventory of what 2D simulations support in `v1.0.0` alongside the tracked future 2D parity roadmap (barostats, 2D fusion/cooperative builder, 2D constraints, 2D electrostatics/screened Coulomb, and 2D-native cluster tiles).
