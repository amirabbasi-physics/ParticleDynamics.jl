# Constraints, Minimization & Barostats

API reference for holonomic constraints (rigid three-site water and general /
X–Hₙ constraint clusters), particle-freeze restraints, energy minimization,
constant-pressure barostats, and dynamic cell operations. See
[Bonds, minimization and pressure](../manual/bonded_minimization_npt.md) for
usage examples and physical conventions.

## Workflow constraints and freeze restraints

```@docs
ParticleDynamics.Constraint
ParticleDynamics.RigidWaterConstraint
ParticleDynamics.ConstraintClusterSpec
ParticleDynamics.HBondConstraints
ParticleDynamics.FreezeGroup
```

## Low-level constraints

```@docs
ParticleDynamics.ConstraintClusters
ParticleDynamics.RigidWaterConstraints
ParticleDynamics.attach_rigid_water!
ParticleDynamics.attach_constraint_clusters!
ParticleDynamics.kinetic_dof
ParticleDynamics.constraint_virial_trace
ParticleDynamics.molecular_virial_trace
```

## Energy minimization

```@docs
ParticleDynamics.minimize!
ParticleDynamics.FIRE
ParticleDynamics.SteepestDescent
ParticleDynamics.MinimizationResult
```

## Workflow barostats

```@docs
ParticleDynamics.Barostat
ParticleDynamics.StochasticCellRescaling
ParticleDynamics.MonteCarloBarostat
ParticleDynamics.barostat_diagnostics
ParticleDynamics.barostat_state_record
ParticleDynamics.restore_barostat!
```

## Low-level pressure control and dynamic cell

```@docs
ParticleDynamics.attach_pressure_control!
ParticleDynamics.detach_pressure_control!
ParticleDynamics.MonteCarloBarostatSpec
ParticleDynamics.SimulationCore.StochasticCellRescalingState
ParticleDynamics.SimulationCore.stochastic_cell_rescale!
ParticleDynamics.SimulationCore.MonteCarloVolumeMove
ParticleDynamics.SimulationCore.monte_carlo_volume_move!
ParticleDynamics.SimulationCore.TrialWorkspace
ParticleDynamics.SimulationCore.save_trial_state!
ParticleDynamics.SimulationCore.restore_trial_state!
ParticleDynamics.mechanical_pressure
ParticleDynamics.cell_supported
ParticleDynamics.cell_volume
ParticleDynamics.set_box!
ParticleDynamics.set_cell_and_positions!
ParticleDynamics.set_cell_and_molecules!
ParticleDynamics.anisotropic_crescale_step
```

## Triclinic periodic cell geometry

```@docs
ParticleDynamics.TriclinicBox3
ParticleDynamics.triclinic_box_from_lengths_angles
ParticleDynamics.triclinic_box_from_geom
ParticleDynamics.is_minkowski_reduced
ParticleDynamics.triclinic_perp_heights
ParticleDynamics.cart_to_frac
ParticleDynamics.frac_to_cart
ParticleDynamics.triclinic_wrap
ParticleDynamics.triclinic_delta
ParticleDynamics.minkowski_reduce
ParticleDynamics.minkowski_reduce_transform
ParticleDynamics.triclinic_shift_vec
ParticleDynamics.triclinic_shift_vectors
ParticleDynamics.triclinic_box
ParticleDynamics.is_triclinic
ParticleDynamics.set_triclinic_box!
```
