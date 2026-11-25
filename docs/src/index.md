# ParticleDynamics

```@raw html
<div class="pd-hero">
<p class="pd-eyebrow">MOLECULAR DYNAMICS · SOFT MATTER · ACTIVE PARTICLES · GPU MLIPS</p>
<p class="pd-headline">Small particles.<br>Rich dynamics.</p>
<p class="pd-intro">Explore fluids, polymers, charged biomolecules, active matter, and
machine-learned potentials with GPU-resident particle simulations in Julia. Define the
physics, choose what to measure, and follow your system from its initial configuration to
a trajectory you can analyse.</p>
</div>
<div class="pd-paths">
```

- **[Run your first simulation →](quickstart.md)**
  Build a small fluid and save its temperature, energy and trajectory.
- **[Explore the examples →](examples.md)**
  Start from a working script for molecular, Brownian, polymer or active dynamics.
- **[Browse the API reference →](reference/workflow_api.md)**
  Look up the full exported workflow, `SimulationCore`, potential, electrostatics and I/O APIs.

```@raw html
</div>
```

## What will you simulate?

| A system to explore | A place to start |
|:--|:--|
| **Fluids** — conservative, thermostatted or overdamped dynamics | [Lennard-Jones and Brownian examples](examples.md#Fluids) |
| **Polymers** — bonded chains, melts and relaxation | [Polymer examples](examples.md#Polymers) |
| **Charged & biomolecular systems** — PME/PPPM/ESP Coulomb, `1/r⁶` lattice dispersion, rigid water and X–Hₙ constraints | [Electrostatics](manual/electrostatics.md) and [constraints & NPT](manual/bonded_minimization_npt.md) |
| **Constant-pressure ensembles** — GPU-resident isotropic, semi-isotropic and z-axis barostats | [Constant-pressure NPT](manual/bonded_minimization_npt.md#Constant-pressure-NPT) |
| **Custom & ML potentials** — GPU-capturable `AbstractExternalPotential` and custom `AbstractPairPotential` | [Interactions & custom potentials](manual/forces.md#External-potentials-and-GPU-MLIPs) |
| **Active matter & driven mixtures** — Ornstein–Uhlenbeck forcing and multi-temperature baths | [Active-particle](examples.md#Active-particles) and [driven-mixture](examples.md#Driven-mixtures) examples |

## Install and begin

Simulations run on a **CUDA-capable NVIDIA GPU**. Use Julia 1.11 or later with a
working CUDA installation, then install the package:

```julia
using Pkg
Pkg.add("ParticleDynamics")
```

These documentation pages describe **v1.0.0**.
The [first simulation](quickstart.md) walks through the setup and a complete run.
All physical quantities use a consistent set of units chosen by you.

## From a model to a measurement

A [`ParticleSystem`](@ref) holds your initial configuration. Forces describe its
interactions; an [`Integrator`](@ref) sets the dynamics, constraints, barostat and
timestep. Add observables and writers, assemble a [`Simulation`](@ref), and run
named [`Stage`](@ref)s for equilibration and production.

```julia
# With your system, integrator and writers defined:
sim = Simulation(system; integrator=integrator, writers=writers)
run!(sim, Stage(:equilibrate, steps=1_000))
reset_observables!(sim)
run!(sim, Stage(:production, steps=10_000))
```

Learn how the pieces fit together in the [workflow overview](manual/workflow.md), or
jump directly to [choosing interactions](manual/forces.md),
[controlling temperature](manual/thermostats.md), and
[recording measurements](manual/observables.md).

## Supported systems

ParticleDynamics supports 2D and 3D periodic systems on a single NVIDIA GPU:

- **Nonbonded interactions**: Lennard-Jones (with `:none`, `:potential_shift`,
  `:force_switch`, and `:potential_switch` cutoff modifiers), WCA, soft repulsion,
  built-in [`MorsePotential`](@ref) and [`YukawaPotential`](@ref), user-defined GPU
  [`AbstractPairPotential`](@ref) models, and both `:ell` ([`CellList`](@ref)) and
  Newton-3 8×8 `:cluster` ([`ClusterPairList`](@ref)) pair engines.
- **External potentials and GPU MLIPs**: [`ExternalPotentialForce`](@ref) and the
  [`AbstractExternalPotential`](@ref) protocol support both `:replace` (e.g. native-Julia
  GPU MLIPs captured directly inside CUDA graphs) and `:additive` external fields.
- **Long-range interactions**: 3D orthorhombic periodic Coulomb solvers ([`PME`](@ref),
  [`PPPM`](@ref), C⁰/C² [`ESP`](@ref)) and `1/r⁶` lattice dispersion
  ([`DispersionESP`](@ref), [`DispersionPME`](@ref)) with automatic shared-memory
  `CompactFFT` on smooth `≤ 64³` meshes and fused dual-mesh `(q, √c6)` evaluation.
- **Bonded terms & holonomic constraints**: typed harmonic/FENE bonds, angles,
  dihedrals, and impropers; closed-form SETTLE/RATTLE rigid three-site water
  ([`RigidWaterConstraint`](@ref)); analytical solute X–Hₙ [`ConstraintClusters`](@ref)
  ([`ConstraintClusterSpec`](@ref), [`HBondConstraints`](@ref)) supporting 4 fs HMR;
  and particle freezing/tethering ([`FreezeGroup`](@ref)).
- **Dynamics, minimization & NPT**: NVE, [`CSVR`](@ref), [`NoseHooverChain`](@ref),
  Langevin ([`BAOAB`](@ref), [`BAOABFast`](@ref), [`VelocityVerlet`](@ref),
  [`BAOA`](@ref), [`GSM`](@ref)), Brownian ([`EulerMaruyama`](@ref),
  [`EulerHeun`](@ref)), [`ActiveOrnsteinUhlenbeck`](@ref), [`FIRE`](@ref) and
  [`SteepestDescent`](@ref) minimization, and GPU-resident
  [`StochasticCellRescaling`](@ref) and [`MonteCarloBarostat`](@ref)
  (`:isotropic`, `:semiisotropic`, `:z`, atom or molecular scaling).

Triclinic and slab electrostatics, CMAP torsions, and multi-GPU execution are not
implemented.
