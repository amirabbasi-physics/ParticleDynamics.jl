# Electrostatics, Dispersion & Pair Lists

API reference for long-range 3D periodic electrostatics (`PME`, `PPPM`, `ESP`),
`1/r⁶` lattice dispersion (`DispersionESP`, `DispersionPME`), nonbonded backend
controls, the `ClusterPairs` Newton-3 engine, and `NeighborLists` ELL storage.
See [Electrostatics](../manual/electrostatics.md) and
[Interactions](../manual/forces.md) for physical models and parameter guidance.

## Workflow electrostatics descriptors and tuning

```@docs
ParticleDynamics.ElectrostaticsForce
ParticleDynamics.PME
ParticleDynamics.PPPM
ParticleDynamics.ESP
ParticleDynamics.electrostatics_spec
ParticleDynamics.electrostatics_from_gsd
ParticleDynamics.tune_electrostatics
ParticleDynamics.tune_pme_parameters
ParticleDynamics.verlet_buffer_skin
```

## Workflow lattice dispersion descriptors and tuning

```@docs
ParticleDynamics.DispersionForce
ParticleDynamics.DispersionESP
ParticleDynamics.DispersionPME
ParticleDynamics.dispersion_spec
ParticleDynamics.dispersion_from_gsd
ParticleDynamics.tune_dispersion
```

## Reciprocal-space multiple time stepping (RESPA)

Symplectic `BAOAB-RESPA` / `r-RESPA` evaluates the long-range reciprocal mesh
(electrostatics and optional lattice dispersion) every `mts_mesh_interval`
inner steps with exact outer impulse scaling and automated resonance checking.

```@docs
ParticleDynamics.RespaStabilityReport
ParticleDynamics.check_respa_stability
ParticleDynamics.respa_engine_config
```

## Low-level electrostatics and dispersion coupling

```@docs
ParticleDynamics.attach_electrostatics!
ParticleDynamics.detach_electrostatics!
ParticleDynamics.set_charges!
ParticleDynamics.charges
ParticleDynamics.electrostatic_energy
ParticleDynamics.attach_dispersion!
ParticleDynamics.detach_dispersion!
ParticleDynamics.dispersion_energy
```

## `Electrostatics` module and spectral primitives

```@docs
ParticleDynamics.Electrostatics
ParticleDynamics.Electrostatics.ElectrostaticsSpec
ParticleDynamics.Electrostatics.ElectrostaticsSolver
ParticleDynamics.Electrostatics.DispersionSpec
ParticleDynamics.Electrostatics.GaussianSplit
ParticleDynamics.Electrostatics.ProlateSplit
ParticleDynamics.Electrostatics.C2ProlateSplit
ParticleDynamics.Electrostatics.FewestPSWFC2Split
ParticleDynamics.Electrostatics.GaussianDispersionSplit
ParticleDynamics.Electrostatics.C2ProlateDispersionSplit
ParticleDynamics.Electrostatics.FewestPSWFC2DispersionSplit
ParticleDynamics.Electrostatics.BSplineWindow
ParticleDynamics.Electrostatics.ProlateWindow
ParticleDynamics.Electrostatics.C2ProlateWindow
ParticleDynamics.Electrostatics.B2ProlateWindow
ParticleDynamics.Electrostatics.ProlateFunction
ParticleDynamics.Electrostatics.GeneralizedProlateFunction
ParticleDynamics.Electrostatics.prolate_shape_for_tolerance
ParticleDynamics.Electrostatics.generalized_prolate_shape_for_tolerance
ParticleDynamics.Electrostatics.fewest_pswf_c2_coulomb_shape
ParticleDynamics.Electrostatics.fewest_pswf_c2_dispersion_shape
ParticleDynamics.Electrostatics.dispersion_beta_from_tolerance
```

## Nonbonded backends, modifiers and exceptions

3D states choose between `:ell` (slot-major ELL per-particle neighbor rows) and
`:cluster` (fused Newton-3 8×8 cluster tiles via [`ClusterPairs`](@ref)).
Attaching electrostatics switches a state to `:cluster` automatically.

```@docs
ParticleDynamics.set_nonbonded_backend!
ParticleDynamics.nonbonded_backend
ParticleDynamics.set_vdw_modifier!
ParticleDynamics.vdw_modifier
ParticleDynamics.set_force_accumulation!
ParticleDynamics.force_accumulation
ParticleDynamics.set_lj_exceptions!
ParticleDynamics.lj_exceptions
```

## `ClusterPairs` module

```@docs
ParticleDynamics.ClusterPairs
ParticleDynamics.ClusterPairs.ClusterPairEngine
ParticleDynamics.ClusterPairs.CoulombPolynomial
ParticleDynamics.ClusterPairs.DispersionPolynomial
ParticleDynamics.ClusterPairs.coulomb_polynomial
ParticleDynamics.ClusterPairs.coulomb_reaction_field
ParticleDynamics.ClusterPairs.dispersion_polynomial
```

## `NeighborLists` module

Dense and stencil neighbor lists use **slot-major ELL** storage: zero-based
neighbor slot `t` for one-based particle `i` is stored at `t * N + i`.
`cap` is a hard per-row capacity; overflow raises
[`ParticleDynamics.NeighborLists.NeighborCapacityError`](@ref) (reporting `required_capacity`)
and marks the list invalid instead of silently dropping neighbors.

```@docs
ParticleDynamics.NeighborLists
ParticleDynamics.NeighborLists.AbstractNeighborMatrix
ParticleDynamics.NeighborLists.NeighborMatrix
ParticleDynamics.NeighborLists.StencilNeighborMatrix
ParticleDynamics.NeighborLists.AllPairsNeighborMatrix
ParticleDynamics.NeighborLists.NeighborCapacityError
ParticleDynamics.NeighborLists.build_neighbors_dense!
ParticleDynamics.NeighborLists.build_neighbors_stencil!
ParticleDynamics.NeighborLists.build_neighbors_stencil_by_types!
ParticleDynamics.NeighborLists.update_needed!
ParticleDynamics.NeighborLists.update_neighbors_inplace!
```
