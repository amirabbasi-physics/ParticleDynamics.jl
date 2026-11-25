# Potentials, MLIPs & Bonded Terms

API reference for native-Julia GPU external potentials and MLIPs, custom
short-range GPU pair potentials, typed bonded force descriptors, low-level
parameter containers, and physical helpers. See [Interactions](../manual/forces.md)
and [Bonds, minimization and pressure](../manual/bonded_minimization_npt.md)
for usage guides.

## External potentials and GPU MLIP protocol

```@docs
ParticleDynamics.AbstractExternalPotential
ParticleDynamics.external_forces!
ParticleDynamics.attach_external_potential!
ParticleDynamics.detach_external_potential!
ParticleDynamics.external_force_mode
ParticleDynamics.provides_virial
ParticleDynamics.is_device_capturable
ParticleDynamics.enqueue_external_forces!
ParticleDynamics.needs_neighbor_list
ParticleDynamics.external_energy
ParticleDynamics.external_fingerprint
```

## Custom short-range GPU pair potentials

```@docs
ParticleDynamics.AbstractPairPotential
ParticleDynamics.pair_cutoff
ParticleDynamics.pair_data
ParticleDynamics.sorted_particle_arrays
ParticleDynamics.pair_context
ParticleDynamics.pair_eval
ParticleDynamics.pair_self_energy
ParticleDynamics.pair_fingerprint
ParticleDynamics.attach_pair_potential!
ParticleDynamics.detach_pair_potential!
ParticleDynamics.MorsePotential
ParticleDynamics.YukawaPotential
```

## Workflow bonded force descriptors

```@docs
ParticleDynamics.HarmonicBondForce
ParticleDynamics.FENEBondForce
ParticleDynamics.HarmonicAngleForce
ParticleDynamics.CosineSquaredAngleForce
ParticleDynamics.UreyBradleyAngleForce
ParticleDynamics.PeriodicDihedralForce
ParticleDynamics.OPLSDihedralForce
ParticleDynamics.RyckaertBellemansDihedralForce
ParticleDynamics.HarmonicImproperForce
ParticleDynamics.PeriodicImproperForce
```

## Parameter structs and physical helpers

```@docs
ParticleDynamics.LJParams
ParticleDynamics.SoftRepulsiveParams
ParticleDynamics.HarmonicBondParams
ParticleDynamics.FENEParams
ParticleDynamics.BondPotential
ParticleDynamics.HarmonicBond
ParticleDynamics.FENEBond
ParticleDynamics.harmonic_bond
ParticleDynamics.fene_bond
ParticleDynamics.StokesFrictionCoefficient
ParticleDynamics.SphereMass
ParticleDynamics.InertialTime
ParticleDynamics.DiffusiveTime
```

## Low-level bonded forces

```@docs
ParticleDynamics.BondedForces
ParticleDynamics.BondList
ParticleDynamics.build_bondlist
ParticleDynamics.attach_bonded_terms!
ParticleDynamics.detach_bonded_terms!
ParticleDynamics.bonded_energy_components
ParticleDynamics.BondedForces.BondedFamily
ParticleDynamics.BondedForces.BondedTerms
ParticleDynamics.BondedForces.InteractionTable
ParticleDynamics.BondedForces.bonded_status
ParticleDynamics.BondedForces.build_interaction_table
ParticleDynamics.BondedForces.evaluate_bonded!
ParticleDynamics.BondedForces.fene_forces_soa!
ParticleDynamics.BondedForces.fene_forces_soa_noE!
ParticleDynamics.BondedForces.harmonic_forces_soa!
ParticleDynamics.BondedForces.harmonic_forces_soa_noE!
```
