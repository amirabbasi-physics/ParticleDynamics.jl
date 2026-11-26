# Workflow API

High-level declarative API for configuring and running GPU particle simulations.
For a conceptual tour, see the [Workflow overview](../manual/workflow.md) and
[Your first simulation](../quickstart.md).

## Package overview

```@docs
ParticleDynamics.ParticleDynamics
```

## Simulation and system

```@docs
ParticleDynamics.Simulation
ParticleDynamics.ParticleSystem
ParticleDynamics.Particles
ParticleDynamics.PeriodicBox
ParticleDynamics.Topology
ParticleDynamics.prepare!
ParticleDynamics.state
```

## Groups

```@docs
ParticleDynamics.Group
ParticleDynamics.Groups
ParticleDynamics.AllSelection
ParticleDynamics.TypeSelection
ParticleDynamics.IndexSelection
```

## Nonbonded and general forces

Bonded force descriptors are documented in
[Potentials, MLIPs & Bonded Terms](potentials_and_mlip.md); long-range Coulomb
and `1/r⁶` lattice dispersion forces are documented in
[Electrostatics, Dispersion & Pair Lists](electrostatics_and_pairs.md).

```@docs
ParticleDynamics.Force
ParticleDynamics.ForceField
ParticleDynamics.LennardJones
ParticleDynamics.WCA
ParticleDynamics.SoftRepulsive
ParticleDynamics.PairTable
ParticleDynamics.CellList
ParticleDynamics.ClusterPairList
ParticleDynamics.ExternalPotentialForce
```

## Integrator, schemes and methods

Holonomic constraints, freeze restraints, energy minimization, and barostats
passed to [`Integrator`](@ref) are documented in
[Constraints, Minimization & Barostats](constraints_and_barostats.md).

```@docs
ParticleDynamics.Integrator
ParticleDynamics.VelocityVerlet
ParticleDynamics.BAOAB
ParticleDynamics.BAOABFast
ParticleDynamics.BAOA
ParticleDynamics.GSM
ParticleDynamics.EulerHeun
ParticleDynamics.EulerMaruyama
ParticleDynamics.Method
ParticleDynamics.ConstantVolume
ParticleDynamics.Langevin
ParticleDynamics.Brownian
ParticleDynamics.ActiveOrnsteinUhlenbeck
ParticleDynamics.OUSpectrum
ParticleDynamics.Thermostat
ParticleDynamics.CSVR
ParticleDynamics.NoseHooverChain
```

## Running and schedules

```@docs
ParticleDynamics.run!
ParticleDynamics.Stage
ParticleDynamics.reset_step!
ParticleDynamics.reset_observables!
ParticleDynamics.Every
ParticleDynamics.AtSteps
ParticleDynamics.Between
```

## Observables

```@docs
ParticleDynamics.Observable
ParticleDynamics.ThermodynamicObservable
ParticleDynamics.BathExchangeObservable
ParticleDynamics.VirialObservable
ParticleDynamics.PressureObservable
ParticleDynamics.BoxObservable
ParticleDynamics.CollisionObservable
ParticleDynamics.MSDObservable
ParticleDynamics.VACFObservable
```

Writers and output schedules are documented in
[I/O & Initial Configurations](io_and_init.md).
