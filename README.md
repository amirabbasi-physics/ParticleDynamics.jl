<p align="center">
  <img src="ParticleDynamics.png" alt="ParticleDynamics logo" width="320">
</p>

<h1 align="center">ParticleDynamics</h1>

<p align="center">
  <strong>GPU-native molecular and particle dynamics in pure Julia</strong>
</p>

<p align="center">
  <a href="https://amirabbasi-physics.github.io/ParticleDynamics.jl/"><img src="https://img.shields.io/badge/docs-v1.2.0-blue.svg" alt="Documentation v1.2.0"></a>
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
| **Short-Range & Neighbor Lists** | Molecule-anchored Newton-3 `ClusterPairList` (`:fixed64` associative accumulation, `PiecewiseCubicTableF32` direct-space tables, pure-LJ `1/r²` path, slab-aware gridding) and 2D/3D `CellList` (`:ell`, spatial Hilbert/cell reordering). Supports Lennard-Jones, WCA, `:force_switch` / `:potential_switch`, multi-type Lorentz–Berthelot and geometric pair tables, and per-pair 1–4 scaling. |
| **Electrostatics & Lattice Dispersion** | Unified GPU mesh engine for `PME`, `PPPM` (analytic / `ik`), `ESP` (`C²` fewest-PSWF radial splits + charge/dipole-conserving `B2ProlateWindow`), and `1/r⁶` `DispersionESP` / `DispersionPME`. Co-gridded `(q, √c₆)` dual-mesh `P = 4..6` with heavy-atom compaction, composition-weighted Rank-1 SVD Lorentz–Berthelot dispersion charges, and shared-memory `CompactFFT` up to `256³`. |
| **Bonded Terms & Constraints** | Grouped GPU evaluation of harmonic/FENE bonds, harmonic/cosine-squared/Urey–Bradley angles, Fourier/Ryckaert–Bellemans torsions, and harmonic impropers (`Val(:vtrace)` virial trace). Closed-form Miyamoto–Kollman `:df64` `SETTLE`/`RATTLE` for rigid three-site water and analytical `X–Hₙ` `ConstraintClusters` (`:df64` default in `Float32`, `4 fs` HMR, SMEM general chains/rings). |
| **Integrators & Barostats** | `VelocityVerlet`, `BAOAB`, `BAOABFast`, `BAOA`, `CSVR`, `NoseHooverChain` (`:gromacs` SY5 / `:lammps` MTTK), `Brownian` / `EulerHeun` (`ActiveOrnsteinUhlenbeck`), and `FIRE` / steepest-descent minimization. Opt-in symplectic `BAOAB-RESPA` (`mts_mesh_interval`), periodic COM momentum removal (`nstcomm = 100`), out-of-place `MonteCarloBarostat` (`:isotropic` / `:semiisotropic` / `:z`), and `StochasticCellRescaling` (`Float64` shadow box). |
| **Extensibility & MLIPs** | `AbstractExternalPotential` (`:replace` and `:additive`, optional analytic virials, fast energy queries, and CUDA-graph capture; ships working `MACEPotential` and `OrbPotential` examples) and GPU-isbits `AbstractPairPotential` (`MorsePotential`, `YukawaPotential`). |
| **Workflows & Output** | Declarative `Simulation` / `Stage` runner, analytical `verlet_buffer_skin` and `tune_pme_parameters` / `tune_electrostatics` / `tune_dispersion` tuners, `Float64` unwrapped coordinates, scheduled `TableWriter`, `InMemoryWriter`, and `GSDWriter` with checkpoint restarts. |

---

## Performance & Numerical Accuracy (`v1.2.0`)

Single-GPU wall-clock throughput measured on an **NVIDIA GeForce RTX 3090** (`Float32`, `:fixed64` force accumulation, `:df64` rigid-water and solute constraints, Julia 1.13.4, clock-locked warmup, median of 3 replicates; `v1.2.0` vs. `v1.1.0` on identical fixtures and dependencies):

| System | Atoms | Configuration | $P$ | Mesh | `v1.1.0` (ns/day) | `v1.2.0` (ns/day) | `v1.2.0` (ms/step) | Gain |
|---|---:|---|---:|---|---:|---:|---:|---:|
| **DHFR** | 23,558 | LJPME `0.70 nm` `5e-4`, BAOAB (4 fs HMR) | 5 | `36³` | 2,722.4 | **3,071.0** | 0.1125 | **+12.8%** |
| **DHFR** | 23,558 | LJPME `0.70 nm` `5e-4`, RESPA `M=2` (4 fs HMR) | 5 | `36³` | 3,075.9 | **3,331.5** | 0.1037 | **+8.3%** |
| **DHFR** | 23,558 | LJPME `0.70 nm` `1e-4`, BAOAB (4 fs HMR) | 6 | `36³` | 2,013.3 | **2,818.9** | 0.1226 | **+40.0%** |
| **DHFR** | 23,558 | ESP `0.90 nm` `5e-4`, CSVR (4 fs HMR) | 5 | `27³` | 2,243.4 | **3,161.3** | 0.1093 | **+40.9%** |
| **BACE** | 69,983 | LJPME `0.70 nm` `5e-4`, NPT-MC `M=1` / `M=2` | 5 | `48³` | 1,088.7 / 1,022.0 | **1,222.1 / 1,338.3** | 0.2828 / 0.2582 | **+12.3% / +30.9%** |
| **BACE** | 69,983 | LJPME `0.70 nm` `5e-4`, NPT-CR `M=1` / `M=2` | 5 | `48³` | 1,128.8 / 1,197.6 | **1,273.9 / 1,381.2** | 0.2713 / 0.2502 | **+12.9% / +15.3%** |
| **ApoA1** | 92,224 | LJPME `0.70 nm` `5e-4`, BAOAB / RESPA `M=2` | 5 | `60³` | 828.0 / 991.5 | **939.3 / 1,037.4** | 0.3679 / 0.3331 | **+13.4% / +4.6%** |
| **ApoA1** | 92,224 | ESP `0.90 nm` `5e-4`, CSVR (4 fs HMR) | 5 | `48³` | 849.2 | **982.2** | 0.3519 | **+15.7%** |
| **Water 100k** | 100,002 | LJPME `0.70 nm` `5e-4`, BAOAB / NPT-CR (4 fs) | 5 | `54³` | 944.5 / 934.2 | **1,097.3 / 1,078.9** | 0.3149 / 0.3203 | **+16.2% / +15.5%** |
| **Water Slab** | 8,100 | LJPME `1.00 nm` `1e-4` (2 fs, `4.5×4.5×16 nm`) | 5 | `24×24×84` | 1,946.5 | **2,623.8** | 0.0659 | **+34.8%** |
| **Water 24k** | 24,000 | LJPME `0.90 nm` `1e-4`, BAOAB / CSVR (2 fs) | 5 | `36³` | 1,399.7 / 1,377.0 | **1,504.4 / 1,488.2** | 0.1149 / 0.1161 | **+7.5% / +8.1%** |

Numerical precision upgrades introduced in `v1.2.0`:

- **Rank-1 SVD Lorentz–Berthelot dispersion charges:** Reduces heterogeneous $C_6$ cross-term reciprocal error by **15.6×** (`36.53%` → `2.35%`) and Frobenius error by **4.3×** (`10.37%` → `2.40%`) on size-asymmetric mixtures at zero runtime cost.
- **`Float64` unwrapped coordinates:** Eliminates `Float32` displacement stagnation during long MSD/diffusion runs (`1.000 nm` lost at $10^4\text{ nm}$ offset in `v1.1.0` → `4.75e-8 nm` error in `v1.2.0`).
- **Compensated `DF64` constraints by default:** Both `RigidWaterConstraint` and `ConstraintClusters` solve in `DF64` for `Float32` states (`0 B` local memory spill).
- **Long-run NPT and COM stability:** `StochasticCellRescaling` tracks a `Float64` shadow box to eliminate cumulative `Float32` volume rounding, and workflow `CSVR` / `NoseHooverChain` remove center-of-mass momentum every `nstcomm = 100` steps by default (subtracting $D$ translational DOF; set `nstcomm = 0` to disable).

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

- **CPU suite (`54,947` assertions, 13 files):** Runs without a GPU on every push in GitHub Actions (`.github/workflows/ci-cpu.yml`), covering host neighbor oracles, rigid-water/PBC algebra, octant reciprocal math, `P = 4..10` `B2ProlateWindow` / fewest-PSWF quadrature, `verlet_buffer_skin` / `tune_pme_parameters`, `BAOAB-RESPA` stability, public exports, and static source hygiene (`<= 700` LOC/file, `0` `@noinline`, `0` raw `CUDA.@atomic`).
- **GPU suite (132 files):** Self-contained physics, accuracy, zero-spill (`0 B` local memory), unit-invariance, NPT, constraint, MLIP, and GSD tests on CUDA hardware, plus a 4-tool NVIDIA `compute-sanitizer` audit (`memcheck`, `initcheck`, `synccheck`, `racecheck`: `0` errors). Optional historical golden checks activate when `PD_GOLDEN_ROOT` is set (see [`test/README.md`](test/README.md)).

---

## Current Limitations

- **CUDA only:** Requires a CUDA-capable NVIDIA GPU (single GPU).
- **Orthorhombic periodic cells:** Long-range electrostatics, lattice dispersion, and barostats target 3D orthorhombic periodic boxes with tin-foil boundary conditions; triclinic cells and multi-GPU domain decomposition are not yet implemented.
- **Bonded & constraint scope:** Covers harmonic/FENE bonds, harmonic/cosine-squared/Urey–Bradley angles, Fourier/Ryckaert–Bellemans torsions, harmonic impropers, 1–4 scaling, rigid three-site water (`SETTLE`), and `ConstraintClusters`; CMAP torsions are not implemented, and arbitrary cyclic constraint networks fall back to iterative SHAKE/RATTLE.
- **Reproducibility:** Bitwise-identical trajectories are not guaranteed across different GPU architectures or CUDA toolchains; verify equivalence statistically.

---

## Citation & License

If you use `ParticleDynamics` in published work, please cite it using the metadata in [`CITATION.cff`](CITATION.cff).

Distributed under the **MIT License** ([`LICENSE`](LICENSE)).
