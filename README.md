<p align="center">
  <img src="ParticleDynamics.png" alt="ParticleDynamics logo" width="360">
</p>

# ParticleDynamics

[![Documentation](https://img.shields.io/badge/docs-dev-blue.svg)](https://amirabbasi-physics.github.io/ParticleDynamics.jl/dev/)
[![CI](https://github.com/amirabbasi-physics/ParticleDynamics.jl/actions/workflows/ci-cpu.yml/badge.svg)](https://github.com/amirabbasi-physics/ParticleDynamics.jl/actions/workflows/ci-cpu.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

`ParticleDynamics` is a GPU-native Julia package for particle-based simulations with CUDA, including native GPU long-range electrostatics (smooth PME, PPPM and Ewald summation with prolates, with native shared-memory 3D FFTs on compact meshes up to 128³), opt-in symplectic reciprocal-space `BAOAB-RESPA`, analytical `verlet_buffer_skin` / `tune_pme_parameters` auto-tuners, and integrations for MACE and Orb machine-learned interatomic potentials. It provides a high-level workflow API for building a particle system, attaching forces and methods, sampling observables, writing outputs, and running simulations without hand-written timestep loops. Every step runs on a device-resident flat CUDA-graph engine with automatic K-step graph batching (`step_many!` / `run!`), molecule-anchored Newton-3 cluster pairs, and out-of-place energy-only NPT-MC.

Beyond pair fluids and bead-spring polymers it covers typed bonded terms
(bonds, angles, dihedrals, impropers), per-pair 1–4 LJ and Coulomb scaling,
rigid three-site water (closed-form Miyamoto–Kollman `:df64` SETTLE/RATTLE), general
analytical holonomic H-bond constraints (`ConstraintClusters`, 4 fs HMR with
exact constrained-BAOAB velocity projections and uniform `friction_rate` / `tau`
Langevin coupling), long-range `1/r⁶` lattice dispersion (`DispersionESP`,
`DispersionPME`, fused dual-mesh), deterministic `:fixed64` force accumulation,
energy minimization (FIRE, steepest descent), and device-resident constant
pressure (isotropic / semiisotropic / z out-of-place Monte Carlo barostat with
3-axis parallel Euler-tour molecular scaling and non-neutral stochastic cell
rescaling).

## Version & Benchmarks

The current version is **1.0.0**.
For details, see the [changelog](CHANGELOG.md),
[architecture overview](ARCHITECTURE.md),
[verification & benchmarking guide](docs/src/developer/testing_and_benchmarking.md),
[integrator manual](docs/src/manual/integrators.md), and
[force manual](docs/src/manual/forces.md).

Verified single-GPU throughput on an NVIDIA GeForce RTX 3090 (`Float32`, deterministic `:fixed64` force accumulation, `M=1` zero-MTS unless noted):

- **Truncated-LJ `PME 0.90 nm` biomolecular & `100k`-water (`4 fs` HMR):** Outperforms `OpenMM + NVIDIA cuPotential` on **5 / 5 NPT-MC** benchmarks (`1.04–1.09×` faster: `dhfr` `8,961`, `tyk2` `5,115`, `bace` `3,836`, `apoa1` `2,841`, `water_100k` `3,054 st/s`) and **5 / 5 NPT-CR** (`1.11–1.16×`), wins **NVT** on `dhfr` (`9,916 st/s`, `1.08×`), `apoa1` (`3,012`, `1.05×`), `water_100k` (`3,279`, `1.02×`), and `30k` SPC/E (`9,420`, `1.03×`), and reaches `99.9%` parity on `tyk2` (`5,494`) and `98.4%` on `bace` (`4,078`). With opt-in symplectic `BAOAB-RESPA M=2`, **5 / 5** biomolecular NVT systems beat `OpenMM + cuPotential` (`1.01–1.08×`).
- **Full lattice dispersion `LJPME 0.70 nm`:** **`1.22–1.30×`** faster than `OpenMM + cuPotential` at `M=1` (`dhfr` `9,772`, `apoa1` `2,819`, `water_100k` `3,233 st/s`) and **`1.37–1.48×`** with `M=2` RESPA (`dhfr` `10,312`, `apoa1` `3,168`, `water_100k` `3,792 st/s`).
- **General-purpose fluids & electrolytes vs. `GROMACS 2026.2 GPU`:** **`1.83–1.89×`** faster on `30k` rigid SPC/E water (`9,306` CSVR / `9,158` NPT-CR) and `31.8k` `5 M NaCl` (`8,439` CSVR / `8,361` NPT-CR) at `0.90 nm` PME, and **`1.20–2.13×`** faster across pure LJ Argon (`10k`/`100k`).
- **Force accuracy:** **`#1` (`6 / 6`)** single-frame RMS force error against a converged `128³ Float64` Ewald reference (tighter than both `OpenMM + cuPotential` and `GROMACS 2026.2` on every system).

## GPU requirement

Simulations run on a CUDA-capable NVIDIA GPU. There is no CPU backend.

```julia
using CUDA
CUDA.functional() || error("ParticleDynamics requires CUDA.functional() == true")
```

## Installation

ParticleDynamics is registered in the Julia General registry:

```julia
using Pkg
Pkg.add("ParticleDynamics")
```

### Develop locally

```julia
using Pkg
Pkg.develop(path="/path/to/ParticleDynamics")
Pkg.instantiate()
```

The workflow below describes the development version. Use a checkout with
`julia --project` to run it against the matching source.

## Quickstart

The recommended public workflow is:

- `ParticleSystem` holds positions, types, box, masses, velocities, and topology.
- `Group` and `Groups` define particle selections.
- `Force` objects describe interactions.
- `Integrator` owns `dt`, the scheme, attached forces, and methods.
- `Observable` objects compute sampled quantities.
- `Writer` objects own output files and schedules.
- `Stage` describes a named block of running.
- `Simulation` owns the assembled workflow and `run!` owns the timestep loop.

```julia
using ParticleDynamics

N = 128
cfg = hex_random_2d(N, 1.0f0, 0.25f0; T=Float32)
typeids = fill(Int32(1), N)

system = ParticleSystem(
    cfg;
    types=[:A],
    typeids=typeids,
    masses=Dict(:A => 1.0f0),
)

all = Group(:all, AllSelection())
groups = Groups(all)

force = WCA(
    epsilon=10.0f0,
    sigma=1.0f0,
    cutoff=Float32(2^(1 / 6)),
    pairs=:all,
)

integrator = Integrator(
    dt=2.0f-4,
    scheme=VelocityVerlet(),
    forces=[force],
    methods=[Langevin(all; gamma=50.0f0, kT=1.0f0)],
)

thermo = ThermodynamicObservable(all; name=:thermo)

sim = Simulation(
    system;
    groups=groups,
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

## Long-range electrostatics (PME, PPPM, ESP)

Charged systems use particle-mesh Coulomb solvers that run entirely on the
GPU (CUDA kernels plus cuFFT): smooth particle-mesh Ewald (`PME`), P3M with
optimal influence functions and analytic or ik differentiation (`PPPM`), and
Ewald summation with prolates (`ESP`, Liang et al., Nat. Commun. 2026). All
three share one mesh engine. Units are the caller's
(`U = C qᵢqⱼ/r`, `C = coulomb_prefactor/εᵣ`). Energies, forces and the full
virial tensor (including the reciprocal-space strain derivative) are validated
against an independent Ewald reference; exceptions, a neutralising
background, spatial reordering and GSD restarts are supported.

```julia
system = ParticleSystem(pos; box=(L, L, L), types=[:Na, :Cl], typeids=typeids,
                        masses=Dict(:Na => 22.99, :Cl => 35.45),
                        charges=Dict(:Na => 1.0, :Cl => -1.0))
forces = [
    LennardJones(epsilon=0.01, sigma=2.8, cutoff=9.0, pairs=:neighborlist,
                 neighborlist=CellList(capacity=512)),
    PME(coulomb_prefactor=14.399645, real_cutoff=9.0,   # Å, eV, e
        real_space_tolerance=1e-5, mesh_spacing=1.0, order=5),
    # or PPPM(...; differentiation=:ik), or ESP(...; tolerance=1e-5)
]
```

At matched measured force error on an RTX 3090 (64 000 ions, Δ = 1e-5), ESP
needs a 63³ mesh and 1.6 ms per force call, against 375³ and 12.5 ms for
PME. `tune_electrostatics`, `tune_pme_parameters`, and `verlet_buffer_skin`
select measured or analytical accuracy-meeting settings, and opt-in symplectic
`BAOAB-RESPA` (`respa_engine_config`, `check_respa_stability`) evaluates the
reciprocal mesh every `M` steps with automated resonance checks. See the
[electrostatics manual](docs/src/manual/electrostatics.md) for the
conventions, accuracy tables, cross-checks against GROMACS and LAMMPS, and
parameter guidance.

## Machine-learned and custom potentials (MACE, Orb, GPU-native)

`ParticleDynamics` provides two first-class extension hooks:

1. **External potentials (`AbstractExternalPotential`)** — route full-system
   force evaluation (`:replace`, e.g., machine-learned interatomic potentials)
   or additive bias/restraint/wall fields (`:additive`, composable with all
   bonded, nonbonded, constraint, electrostatics, and barostat terms) through a
   typed Julia interface. Providers may optionally supply analytic virials
   (`provides_virial`, enabling NPT barostats and `PressureObservable`), energy
   queries (`external_energy`, enabling `FIRE` / steepest-descent minimization
   and `MonteCarloBarostat`), and CUDA-graph-capturable device kernels
   (`is_device_capturable` + `enqueue_external_forces!`, zero host callbacks
   per step):

```julia
struct MyPotential <: AbstractExternalPotential end
ParticleDynamics.external_forces!(pot::MyPotential, st, compute_energy) = ...

attach_external_potential!(st, MyPotential())
step!(st, nve(st; dt), dt)   # all integrators, minimizers, and barostats now use the provider
```

2. **Custom short-range pair potentials (`AbstractPairPotential`)** — define
   zero-overhead, GPU-isbits 2D/3D pair models (with built-in `MorsePotential`
   and `YukawaPotential`) that inline directly into the cooperative ELL warp
   traversal with `spatial_reorder=true` support via `sorted_particle_arrays`.

[`examples/mace/`](examples/mace) ships a working `MACEPotential` provider
that drives **MACE foundation models** (MACE-MP-0 for materials, MACE-OFF
for organic systems; mace-torch via PythonCall) with the engine's native
integrators — enabling simulations of molecular systems (silicon, liquid
water, organic molecules) with no classical force-field terms. Forces are
validated against the ASE reference implementation to ~1e-14 eV/Å, with NVE
trajectory equivalence to ASE velocity Verlet at the 1e-5 Å level over
hundreds of steps. See [`examples/mace/README.md`](examples/mace/README.md)
for environment setup, the validation suite, and a liquid-water structure
showcase.

[`examples/orb/`](examples/orb) adds a second backend, `OrbPotential`, driving
**Orb-v3 foundation models** (Orbital Materials) behind the same interface,
including the distinction between Orb's `conservative` models (forces as an
energy gradient) and its faster `direct` models (forces predicted
independently, so NVE energy is not conserved). Two independent foundation
models behind one interface turn the engine into a comparison instrument: a
benzene-crystal head-to-head against experimental and CCSD(T) reference data —
lattice energy, equilibrium volume, bond geometry, vibrational spectrum, and
throughput — is in [`examples/orb/README.md`](examples/orb/README.md).

## Examples

Normal examples in [`examples/`](examples) use the high-level workflow API.
[`examples/3D_KG_melt_showcase.jl`](examples/3D_KG_melt_showcase.jl) runs a
canonical Kremer-Grest polymer melt end to end — random-walk chains, gated
soft-core push-off, WCA switch-on ladder, then FENE(k=30, R0=1.5)+WCA
production (`exclude_bonded_pairs=false` lets bonded pairs feel WCA): 100
chains x 32 beads at bead density 0.85 reproduce the KG reference values
(<l> = 0.964, Ree^2/Rg^2 = 6.02, C_inf = 1.73) and write a chain-colored GSD
trajectory with uniform bead diameters.
Helper files beginning with `_` are support code and are not meant to be run
directly.

```bash
julia --project scripts/examples_smoke.jl
```

## Scientific validation tutorials

[`tutorials/`](tutorials/README.md) ships **14 self-contained, literature-backed
GPU tutorials** (`T01`–`T14`, documented under [`docs/src/tutorials/`](docs/src/tutorials/index.md))
that progressively walk through the entire `v1.0.0` feature set — from Lennard-Jones
EOS/transport, `BAOAB`/`CSVR`/`NHC` thermostat accuracy, and Jarzynski free-energy
reconstruction through rigid water (`SPC/E` vs `TIP3P`), Yeh–Hummer $1/L$ diffusion,
`DispersionESP` (`LJPME`) surface tension, `0–5 m` NaCl electrolytes, DNA Manning
condensation, slit-nanopore confinement, 2D hexatic melting, AOUP MIPS & Weber et al.
two-temperature demixing, Kremer–Grest entangled polymers with GSD checkpoint restarts,
`4 fs` HMR Alanine Dipeptide Ramachandran landscapes with unit-system invariance, and
semi-isotropic `LJPME` lipid bilayers + solvated $\alpha$-helix stability. Every tutorial
supports a fast smoke mode (`TUTORIAL_FAST=1`) as well as full GPU production validation,
and includes path-traced Fresnel studio snapshots and looping live-observable trajectory
movies rendered via `tutorials/render_snapshots.py` and `tutorials/render_movies.py`.

## Documentation

Hosted documentation:
[ParticleDynamics documentation](https://amirabbasi-physics.github.io/ParticleDynamics.jl/dev/)

Build docs locally:

```bash
julia --project=docs -e 'using Pkg; Pkg.instantiate(); include("docs/make.jl")'
```

The docs are organized as:

- a first simulation and a guided examples collection
- practical guides to interactions, dynamics, measurements, barostats, constraints, and output
- the consolidated API reference (with `checkdocs = :exports`)
- developer guides (`ARCHITECTURE.md` and `docs/src/developer/`) covering module layering, CUDA kernel hygiene, testing, and the 2D cluster-engine roadmap

## Running tests

```bash
julia --project -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

The CPU test suite runs without a GPU (`41,620` checks covering host neighbor
oracles, rigid-water/PBC math, reciprocal octant & smooth-mesh math, `P=5`
stencils, `verlet_buffer_skin`/`tune_pme_parameters`, `BAOAB-RESPA` resonance
& symplectic stability, uniform `friction_rate` APIs, and static source audits)
and is enforced on every push via GitHub Actions alongside a hygiene gate and
a strict `Documenter.jl` build. The full GPU suite runs on a CUDA device,
including self-contained physics, unit-invariance (SI / nm / Å / reduced), NHC,
polyelectrolyte, slab NPT, native-GPU MLIP/custom-pair, and 2D/3D GSD tests
that require no external golden files. Optional historical golden comparisons
run when `PD_GOLDEN_ROOT` is set; see [`test/README.md`](test/README.md) for
options including `PD_REQUIRE_GOLDEN=1`.

## Current limitations

- CUDA is the only backend; a CUDA-capable NVIDIA GPU is required.
- Bonded terms cover bonds, angles, dihedrals, impropers, 1–4 LJ/Coulomb
  scaling, rigid three-site water, and analytical X–Hₙ `ConstraintClusters`
  (see the changelog); CMAP terms and arbitrary cyclic constraint networks
  fall back to iterative SHAKE/RATTLE.
- Long-range electrostatics covers 3D orthorhombic periodic boxes with
  tin-foil boundary conditions on a single GPU; slab, triclinic and
  multi-GPU electrostatics are not implemented.
  For molecular systems, the machine-learned potential path (see
  "Machine-learned potentials" above) sidesteps these terms entirely: the
  MLIP carries the intramolecular chemistry.
- `ForceField` is a plain container of workflow forces; it adds no force
  families beyond those listed in the manual.
- Bitwise-identical trajectories are not guaranteed across GPUs or toolchains;
  reproducibility should be judged at the statistical level.

## Citation

Please cite this software using metadata in [`CITATION.cff`](CITATION.cff).

## License

This project is distributed under the MIT License. See [`LICENSE`](LICENSE).
