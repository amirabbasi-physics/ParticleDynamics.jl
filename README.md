<p align="center">
  <img src="ParticleDynamics.png" alt="ParticleDynamics logo" width="320">
</p>

<h1 align="center">ParticleDynamics</h1>

<p align="center">
  <strong>GPU-native molecular and particle dynamics in pure Julia</strong>
</p>

<p align="center">
  <a href="https://amirabbasi-physics.github.io/ParticleDynamics.jl/"><img src="https://img.shields.io/badge/docs-v1.3.2-blue.svg" alt="Documentation v1.3.2"></a>
  <a href="https://github.com/amirabbasi-physics/ParticleDynamics.jl/actions/workflows/ci-cpu.yml"><img src="https://github.com/amirabbasi-physics/ParticleDynamics.jl/actions/workflows/ci-cpu.yml/badge.svg" alt="CI"></a>
  <a href="https://julialang.org"><img src="https://img.shields.io/badge/Julia-1.11%2B-9558B2.svg" alt="Julia 1.11+"></a>
  <a href="https://developer.nvidia.com/cuda-toolkit"><img src="https://img.shields.io/badge/Backend-CUDA-76B900.svg" alt="CUDA Backend"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</p>

`ParticleDynamics` is a CUDA-native Julia package for 2D and 3D particle simulations, covering atomic and molecular fluids, soft matter, active matter, interfacial slabs, explicit-solvent biomolecules, and machine-learned interatomic potentials. Every timestep runs inside a flat, device-resident CUDA-graph engine with automatic multi-step graph batching (`step_many!` / `run!`), deterministic fixed-point force accumulation (`:fixed64`), and zero host synchronization on the hot loop.

A declarative workflow layer (`ParticleSystem`, `Force`, `Integrator`, `Observable`, `Writer`, `Stage`, `Simulation`) handles setup, autotuning, sampling, and GSD I/O, while custom CUDA-graph-capturable force providers (`AbstractExternalPotential`) and GPU pair models (`AbstractPairPotential`) plug in through standard Julia dispatch.

<table align="center">
  <tr>
    <td align="center" width="50%">
      <a href="https://amirabbasi-physics.github.io/ParticleDynamics.jl/tutorials/T14_bilayer_protein_npt">
        <img src="docs/src/assets/tutorials/t14_snapshot.png" alt="DMPC bilayer and solvated alpha-helix with dual-mesh LJPME" width="100%">
      </a><br>
      <sub><b>T14 · Bilayers &amp; 4 fs HMR Proteins</b><br>Semi-isotropic LJPME DMPC bilayer &amp; solvated α-helix (<a href="docs/src/tutorials/T14_bilayer_protein_npt.md">tutorial</a>)</sub>
    </td>
    <td align="center" width="50%">
      <a href="https://amirabbasi-physics.github.io/ParticleDynamics.jl/tutorials/T06_ljpme_surface_tension">
        <img src="docs/src/assets/tutorials/t06_snapshot.png" alt="SPC/E liquid-vapor slab with dual-mesh LJPME" width="100%">
      </a><br>
      <sub><b>T06 · Interfacial LJPME</b><br>Cutoff-independent SPC/E surface tension via dual-mesh <code>DispersionESP</code> (<a href="docs/src/tutorials/T06_ljpme_surface_tension.md">tutorial</a>)</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="https://amirabbasi-physics.github.io/ParticleDynamics.jl/tutorials/T11_active_matter_twot">
        <img src="docs/src/assets/tutorials/t11_snapshot.png" alt="AOUP MIPS and two-temperature WCA demixing" width="100%">
      </a><br>
      <sub><b>T11 · Active &amp; Nonequilibrium Matter</b><br>AOUP MIPS &amp; two-temperature 2D WCA demixing (<a href="docs/src/tutorials/T11_active_matter_twot.md">tutorial</a>)</sub>
    </td>
    <td align="center" width="50%">
      <a href="https://amirabbasi-physics.github.io/ParticleDynamics.jl/tutorials/T12_kremer_grest_polymers">
        <img src="docs/src/assets/tutorials/t12_snapshot.png" alt="Entangled Kremer-Grest polymer melt" width="100%">
      </a><br>
      <sub><b>T12 · Entangled Polymers</b><br>Kremer–Grest melt (FENE + WCA) with bitwise GSD restarts (<a href="docs/src/tutorials/T12_kremer_grest_polymers.md">tutorial</a>)</sub>
    </td>
  </tr>
</table>

---

## Capabilities

| Subsystem | Implemented Methods |
| :--- | :--- |
| **Short-Range & Neighbor Lists** | Molecule-anchored Newton-3 `ClusterPairList` (`C_8` and `C_4` superclusters, DualRC zero-LJ role sorting, `:fixed64` and opt-in 2-stage `:fixed32` deterministic force accumulators, uniform/warped/split/multi-channel/type-pair cubic tables, pure-LJ `1/r²` path, slab-aware gridding, multi-cutoff masked `ClusterEdgeList`) and 2D/3D `CellList` (`:ell`, spatial Hilbert/cell reordering). Supports Lennard-Jones, WCA, `:force_switch` / `:potential_switch`, multi-type Lorentz–Berthelot and geometric pair tables, and per-pair 1–4 scaling. |
| **Electrostatics & Lattice Dispersion** | Unified GPU mesh engine for `PME`, `PPPM` (analytic / `ik`), `ESP` (`C²` fewest-PSWF radial splits + `B2ProlateWindow` / `B4ProlateWindow` with exact `(mesh, r_c, P, tol)` grid inversion), two-coset **BCC** (`lattice=:bcc`, `BccFFT`), **u-series**, **Midtown splines** (`QuadS` & non-separable `CubeS`), `1/r⁶` `DispersionESP` / `DispersionPME`, and **7-method iso-tolerance auto-tuning** (`compare_electrostatics_methods`). Includes co-gridded dual-mesh & **Rank-2 `TriMesh`** dispersion, **`MultipoleMesh` (`L = 0, 1, 2`)** fused energy/force/torque + bare `FieldGather`, concurrency-safe `SmallMeshFFT` (up to `64³`) & `CompactFFT` (up to `256³`), and full **`TriclinicBox3`** mesh support. |
| **Bonded Terms & Constraints** | `BondedOwnerTiles v2` (SMEM coordinate cache, compact segment packing) and grouped GPU evaluation of open `AbstractBondedKind` (`K = 2..6`, including harmonic/FENE bonds, harmonic/cosine-squared/Urey–Bradley angles, Fourier/Ryckaert–Bellemans torsions, harmonic impropers, and custom 5-body CMAP/cross terms with `Val(:vtrace)` virial trace). Closed-form Miyamoto–Kollman `:df64` `SETTLE`/`RATTLE` for rigid three-site water, analytical `X–Hₙ` `ConstraintClusters` (`:df64` default in `Float32`, `4 fs` HMR), and **53-bit `DF64` `:mixed` precision** (`Float64` positions/velocities on `Float32` ALUs). |
| **Integrators, Barostats & PIMD** | `VelocityVerlet`, `BAOAB`, `BAOABFast`, `BAOA`, `CSVR`, `NoseHooverChain` (`:gromacs` SY5 / `:lammps` MTTK), `Brownian` / `EulerHeun` (`ActiveOrnsteinUhlenbeck`), and `FIRE` / steepest-descent minimization. Opt-in symplectic `BAOAB-RESPA` (`mts_mesh_interval`), periodic COM momentum removal (`nstcomm = 100`), out-of-place `MonteCarloBarostat` & `StochasticCellRescaling` (`:isotropic` / `:semiisotropic` / `:z` / `:anisotropic` / `:triclinic` with `Float64` shadow box), extended-Lagrangian **`AuxiliaryDOFSpec`** (`SumConstraint` / `HardWallConstraint`), and **batched `PIMD` / `RPMD` / `TRPMD`** (`O(P log P)` butterfly FFT + `RingPolymerContraction` + CUDA graphs). |
| **Extensibility & MLIPs** | `AbstractExternalPotential` (`:replace`, `:replace_pairs`, and `:additive` with concurrent CUDA-graph capture, optional analytic virials, fast energy queries, and slot-force accumulation; ships working `MACEPotential` and `OrbPotential` examples), GPU-isbits `AbstractClusterPairFunctor` & `AbstractPairPotential` (`MorsePotential`, `YukawaPotential`), open `AbstractBondedKind`, and `ClusterEdgeList` multi-cutoff CSR exports. |
| **Workflows & Output** | Declarative `Simulation` / `Stage` runner, analytical `verlet_buffer_skin` and `tune_pme_parameters` / `tune_electrostatics` / `tune_dispersion` tuners, `Float64` unwrapped coordinates, scheduled `TableWriter`, `InMemoryWriter`, and `GSDWriter` with checkpoint restarts. |

---

## Performance & Numerical Accuracy (`v1.3.0`)

Single-GPU wall-clock throughput measured on an **NVIDIA GeForce RTX 3090** (`Float32`, deterministic `:fixed64` force accumulation, `:df64` rigid-water and solute constraints, Julia 1.13.4, clock-locked warmup, median of 5 replicates):

| System | Atoms | Configuration | $P$ | Mesh | Throughput (steps/s) |
|---|---:|---|---:|---|---:|
| **DHFR** | 23,558 | PME `0.90 nm` `5e-4`, BAOAB / RESPA `M=2` (4 fs HMR) | 5 | `27³` | **9,746 / 10,261** |
| **DHFR** | 23,558 | PME `0.90 nm` `5e-4`, NPT-MC / NPT-CR / CSVR (4 fs HMR) | 5 | `27³` | **8,774 / 9,471 / 9,502** |
| **DHFR** | 23,558 | LJPME `0.70 nm` `5e-4`, BAOAB / RESPA `M=2` (4 fs HMR) | 5 | `36³` | **9,980 / 10,681** |
| **DHFR** | 23,558 | LJPME `0.70 nm` `1e-4`, BAOAB (4 fs HMR) | 5 | `48³` | **9,139** |
| **TYK2** | 48,940 | LJPME `0.70 nm` `5e-4`, BAOAB / NPT-MC / NPT-CR / `M=2` | 5 | `42³` | **5,529 / 5,173 / 5,466 / 6,163** |
| **BACE** | 69,983 | LJPME `0.70 nm` `5e-4`, BAOAB / NPT-MC / NPT-CR / `M=2` | 5 | `48³` | **4,038 / 3,756 / 3,952 / 4,474** |
| **ApoA1** | 92,224 | PME `0.90 nm` `5e-4`, BAOAB / NPT-CR / CSVR / `M=2` | 5 | `48³` | **2,971 / 2,906 / 2,963 / 3,131** |
| **ApoA1** | 92,224 | LJPME `0.70 nm` `5e-4`, BAOAB / NPT-MC / NPT-CR / `M=2` | 5 | `60³` | **2,887 / 2,694 / 2,817 / 3,241** |
| **Water 100k** | 100,002 | LJPME `0.70 nm` `5e-4`, BAOAB / NPT-MC / NPT-CR / `M=2` | 5 | `54³` | **3,330 / 3,037 / 3,282 / 3,769** |
| **SPC/E Water** | 30,000 | PME `0.90 nm` `5e-4`, BAOAB / NPT-MC / NPT-CR (2 fs) | 5 | `28³` | **8,777 / 8,094 / 8,775** |
| **Argon 10k / 100k** | 10k / 100k | Pure LJ `0.85125 nm`, NVE (`:ell`) | — | — | **46,302 / 8,149** |

Key numerical accuracy properties:

- **`#1` single-frame force accuracy (`6 / 6` systems):** Beats both `OPcuPO` and `GROMACS 2026.2` against converged `128³ Float64` Ewald references across Argon, SPC/E water, and `5 M NaCl` (`rel_dF = 5.08e-6` to `2.69e-4`).
- **53-bit `DF64` `:mixed` precision & default `:df64` constraints:** `precision = :mixed` executes `Float64` positions/velocities on `Float32` ALUs with compensated `DF64` arithmetic for full `Float64` NVE conservation without the 1:64 `FP64` bottleneck; `RigidWaterConstraint` and `ConstraintClusters` solve in `DF64` by default on `Float32` states.
- **Rank-1 SVD & Rank-2 `TriMesh` Lorentz–Berthelot dispersion:** Composition-weighted Rank-1 SVD cuts heterogeneous $C_6$ cross-term reciprocal error **15.6×** (`36.53%` → `2.35%`) at zero runtime cost, while Rank-2 `TriMesh` provides exact 2-mode reciprocal dispersion when higher fidelity is required.
- **`Float64` unwrapped coordinates, NPT shadow box & COM removal:** `Float64` unwrapped coordinates eliminate displacement stagnation (`4.75e-8 nm` error at $10^4\text{ nm}$), `StochasticCellRescaling` tracks a `Float64` shadow box, and workflow `CSVR` / `NoseHooverChain` remove center-of-mass momentum every `nstcomm = 100` steps by default (`nstcomm = 0` disables).

See [CHANGELOG.md](CHANGELOG.md), [ARCHITECTURE.md](ARCHITECTURE.md), and the [testing & benchmarking guide](docs/src/developer/testing_and_benchmarking.md) for full details and external engine comparisons.

---

## Installation

`ParticleDynamics` requires **Julia 1.11+** and a **CUDA-capable NVIDIA GPU** (there is no CPU simulation backend).

```julia
using Pkg
Pkg.add("ParticleDynamics")
```

Verify CUDA access:

```julia
using CUDA
CUDA.functional() || error("ParticleDynamics requires CUDA.functional() == true")
```

For local development from a git checkout:

```julia
using Pkg
Pkg.develop(path="/path/to/ParticleDynamics")
Pkg.instantiate()
```

---

## Quickstart

Assemble a system, forces, integrator, observables, and scheduled writers declaratively. `run!` owns the CUDA-graph-batched timestep loop:

```julia
using ParticleDynamics

N = 128
cfg = hex_random_2d(N, 1.0f0, 0.25f0; T=Float32)

system = ParticleSystem(
    cfg;
    types=[:A],
    typeids=fill(Int32(1), N),
    masses=Dict(:A => 1.0f0),
)

all = Group(:all, AllSelection())
force = WCA(epsilon=10.0f0, sigma=1.0f0, cutoff=Float32(2^(1 / 6)), pairs=:all)

integrator = Integrator(
    dt=2.0f-4,
    scheme=VelocityVerlet(),
    forces=[force],
    methods=[Langevin(all; gamma=50.0f0, kT=1.0f0)],
)

thermo = ThermodynamicObservable(all; name=:thermo)

sim = Simulation(
    system;
    groups=Groups(all),
    integrator=integrator,
    observables=[thermo],
    writers=[
        TableWriter(
            "obs.csv";
            every=50,
            observables=[thermo => [:temperature, :kinetic_energy, :potential_energy]],
            mode=:replace,
        ),
        GSDWriter("traj.gsd"; every=200, group=all, write_start=true, mode=:replace),
    ],
    precision=Float32,
    seed=0xC9A319,
)

run!(sim, Stage(:warmup, steps=200; dt=1.0f-4, neighbor_rebuild_interval=1))
reset_observables!(sim)
reset_step!(sim, 0)
run!(sim, Stage(:production, steps=1_000))
```

### Electrostatics & Lattice Dispersion (`ESP` + `DispersionESP`)

Charged and interfacial 3D systems share one GPU particle-mesh solver supporting `PME`, `PPPM` (analytic or `ik`), `ESP` (`C²` fewest-PSWF radial splits with charge- and dipole-conserving `B2ProlateWindow`), and `1/r⁶` `DispersionESP`:

```julia
system = ParticleSystem(
    pos;
    box=(L, L, L),
    types=[:Na, :Cl],
    typeids=typeids,
    masses=Dict(:Na => 22.99, :Cl => 35.45),
    charges=Dict(:Na => 1.0, :Cl => -1.0),
)

forces = [
    LennardJones(
        epsilon=0.01, sigma=2.8, cutoff=9.0,
        pairs=:neighborlist,
        neighborlist=ClusterPairList(buffer=1.5, force_accumulation=:fixed64),
    ),
    ESP(coulomb_prefactor=14.399645, real_cutoff=9.0, tolerance=1e-5, continuity=:c2),
    DispersionESP(real_cutoff=9.0, tolerance=1e-5), # automatically fuses into dual-mesh (q, √c₆)
]
```

Units are set entirely by the caller (`U = C qᵢ qⱼ / r`, `C = coulomb_prefactor / εᵣ`). Use `tune_electrostatics`, `tune_dispersion`, `tune_pme_parameters`, and `verlet_buffer_skin` for automated accuracy-meeting setup, or `respa_engine_config` / `check_respa_stability` for symplectic `BAOAB-RESPA`. See the [electrostatics manual](docs/src/manual/electrostatics.md) for conventions and reference tables.

---

## Custom & Machine-Learned Potentials

`ParticleDynamics` provides two extension interfaces:

1. **`AbstractExternalPotential`:** Plug in full-system force providers (`:replace`, such as GPU MLIPs) or additive bias/wall fields (`:additive`) that compose with internal bonded, nonbonded, constraint, electrostatics, and barostat terms. Optional traits enable analytic virials (`provides_virial`), energy-only queries (`external_energy`), and zero-host-callback CUDA graph capture (`is_device_capturable` + `enqueue_external_forces!`).

   ```julia
   struct MyPotential <: AbstractExternalPotential end
   ParticleDynamics.external_forces!(pot::MyPotential, st, compute_energy) = ...

   attach_external_potential!(st, MyPotential())
   step!(st, nve(st; dt), dt)
   ```

   Working MLIP providers ship in [`examples/mace/`](examples/mace) (`MACEPotential` for MACE-MP-0 / MACE-OFF, validated to `~1e-14 eV/Å` against ASE) and [`examples/orb/`](examples/orb) (`OrbPotential` for Orb-v3 conservative and direct models, including a benzene-crystal head-to-head against experimental and CCSD(T) benchmarks).

2. **`AbstractPairPotential`:** Define GPU-isbits 2D/3D short-range pair models (such as built-in `MorsePotential` and `YukawaPotential`) that inline directly into the cooperative ELL warp traversal with `spatial_reorder=true` support via `sorted_particle_arrays`.

---

## Examples & Validation Tutorials

- **Examples ([`examples/`](examples)):** Ready-to-run workflow scripts covering 2D/3D fluids, Kremer–Grest polymer melts ([`examples/3D_KG_melt_showcase.jl`](examples/3D_KG_melt_showcase.jl)), active matter, two-temperature mixtures, and MACE/Orb MLIPs (`julia --project scripts/examples_smoke.jl`).
- **14 Literature-Validated GPU Tutorials ([`tutorials/`](tutorials/README.md), [`docs/src/tutorials/`](docs/src/tutorials/index.md)):** Self-contained scripts (`T01`–`T14`) reproducing peer-reviewed benchmarks with block-averaged error bars across Lennard-Jones EOS and transport, thermostat timestep bias, Jarzynski free energies, SPC/E and TIP3P rigid water, Yeh–Hummer diffusion scaling, `LJPME` surface tension, `0–5 m` NaCl electrolytes, DNA Manning condensation, slit nanopores, 2D hexatic melting, AOUP MIPS and two-temperature WCA demixing, Kremer–Grest polymers, `4 fs` HMR alanine dipeptide, and semi-isotropic DMPC bilayers + solvated α-helices. Every script supports `TUTORIAL_FAST=1` smoke mode as well as full production runs.

---

## Documentation & Testing

Hosted documentation: **[amirabbasi-physics.github.io/ParticleDynamics.jl](https://amirabbasi-physics.github.io/ParticleDynamics.jl/)**

Build docs locally:

```bash
julia --project=docs -e 'using Pkg; Pkg.instantiate(); include("docs/make.jl")'
```

Run the test suite:

```bash
julia --project -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

- **CPU tests:** Run on every push in GitHub Actions (`.github/workflows/ci-cpu.yml`), verifying host neighbor oracles, rigid-water/PBC algebra, octant reciprocal math, spectral window quadrature, analytical tuners, `BAOAB-RESPA` stability, public exports, and static source hygiene.
- **GPU tests:** Verify direct-space pair kernels, spectral electrostatics and dispersion accuracy, unit invariance, NPT barostats, constraints, GPU MLIP hooks, and GSD round-trip restarts on CUDA hardware (see [`test/README.md`](test/README.md)).

---

## Current Limitations

- **CUDA only:** Requires a CUDA-capable NVIDIA GPU (single GPU; multi-GPU domain decomposition is not yet implemented).
- **2D parity:** Long-range electrostatics, holonomic constraints, and NPT barostats target 3D periodic cells (`PeriodicBox` and `TriclinicBox3` with tin-foil boundary conditions); see the [2D parity roadmap](docs/src/developer/2d_roadmap.md) for tracked 2D items.
- **Constraint scope:** Rigid three-site water (`SETTLE`) and analytical `X–Hₙ` `ConstraintClusters` run in closed form, while arbitrary cyclic constraint networks fall back to iterative SHAKE/RATTLE.
- **Reproducibility:** Bitwise-identical trajectories are not guaranteed across different GPU architectures or CUDA toolchains; verify equivalence statistically.

---

## Citation & License

If you use `ParticleDynamics` in published work, please cite it using the metadata in [`CITATION.cff`](CITATION.cff).

Distributed under the **MIT License** ([`LICENSE`](LICENSE)).
