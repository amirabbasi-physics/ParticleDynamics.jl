# SimulationCore & Low-Level API

This page documents the low-level GPU stepping engine centered on
[`SimulationState`](@ref), [`build_simulation`](@ref), explicit integrator
specs, [`ParticleGroups`](@ref), [`Filters`](@ref), and collision counting.
Normal simulation scripts should prefer the declarative
[Workflow API](workflow_api.md); use this layer when you need direct access to
GPU-resident `CuArray` buffers, manual stepping, or custom host orchestration.

## Minimal low-level stepping pattern

```julia
using ParticleDynamics

N = 64
dt = 2.0f-4
sigma = 1.0f0
rcut = Float32(2^(1 / 6)) * sigma

st = build_simulation(
    N=N,
    box=(40.0f0, 40.0f0),
    cutoff=rcut,
    skin=0.4f0,
    cap=Int32(32),
    neigh_interval=10,
    epsilon=10.0f0,
    sigma=sigma,
    gamma=50.0f0,
    temperature=1.0f0,
    nonbonded=:wca,
    precision=:f32,
)

# Assign a non-overlapping configuration before the first step.
copyto!(st.rx, Float32[2 * mod(i - 1, 8) - 7 for i in 1:N])
copyto!(st.ry, Float32[2 * ((i - 1) ÷ 8) - 7 for i in 1:N])

# Construct and reuse an explicit integrator spec.
spec = baoab_fast(st; gamma=50.0f0, temperature=1.0f0, dt=dt)
step_many!(st, spec, dt, 200; compute_energy=false)
```

### Cached forces and manual state edits

`st.force_valid` records whether `st.fx`, `st.fy` (`st.fz`) can supply the next
initial kick or Brownian drift. After mutating coordinates, types, topology,
force parameters, or an external potential's internal state directly on `st`,
call [`invalidate_forces!`](@ref)`(st)` (and [`sync_unwrapped!`](@ref)`(st)` if
unwrapped positions are enabled). Velocity-only edits do not require force
invalidation. An exception during a step invalidates the force cache without
rolling back partially advanced coordinates or velocities.

### Timestep consistency

[`step!`](@ref), [`step_graph!`](@ref), and [`step_many!`](@ref) require a
finite positive timestep. For Langevin and Brownian specs, `dt` must match the
constructor timestep (after conversion to state precision) because noise
amplitudes and Ornstein–Uhlenbeck coefficients are cached for that `dt`. For
static force/energy/virial evaluation without advancing dynamics, call
[`evaluate_configuration!`](@ref)`(st, EvaluationRequest(energy=true, virial=true))`.
For deterministic microcanonical MD, use [`nve`](@ref)`(st; dt=...)` rather than
passing zero friction to stochastic specs that divide by `gamma`.

## Core state and stepping

```@docs
ParticleDynamics.SimulationCore
ParticleDynamics.DeviceEngine
ParticleDynamics.SimulationState
ParticleDynamics.build_simulation
ParticleDynamics.step!
ParticleDynamics.step_graph!
ParticleDynamics.step_many!
ParticleDynamics.sync_unwrapped!
ParticleDynamics.invalidate_forces!
```

## Configuration evaluation and observables

```@docs
ParticleDynamics.EvaluationRequest
ParticleDynamics.evaluate_configuration!
ParticleDynamics.total_potential_energy
ParticleDynamics.total_kinetic_energy
ParticleDynamics.total_virial_trace
ParticleDynamics.total_virial_tensor
ParticleDynamics.total_configurational_virial
ParticleDynamics.collect_step_observables
ParticleDynamics.reset_bath_exchange_accumulators!
ParticleDynamics.accumulate_virial!
ParticleDynamics.virial_components
ParticleDynamics.virial_tensor
```

## Explicit integrator constructors and specs

```@docs
ParticleDynamics.nve
ParticleDynamics.velocityverlet
ParticleDynamics.baoab
ParticleDynamics.baoab_fast
ParticleDynamics.baoa
ParticleDynamics.gsm
ParticleDynamics.eulerheun
ParticleDynamics.eulermaruyama
ParticleDynamics.nosehooverchain
ParticleDynamics.csvr
ParticleDynamics.AbstractIntegratorSpec
ParticleDynamics.IntegratorSpec
ParticleDynamics.NVESpec
ParticleDynamics.VVSpec
ParticleDynamics.BAOABSpec
ParticleDynamics.BAOASpec
ParticleDynamics.GSMSpec
ParticleDynamics.BrownianSpec
ParticleDynamics.EMSpec
ParticleDynamics.NHCParams
ParticleDynamics.NHCSpec
ParticleDynamics.CSVRParams
ParticleDynamics.CSVRSpec
```

### Integrator interface hooks

```@docs
ParticleDynamics.IntegratorInterfaces.collect_integrator_observables
ParticleDynamics.IntegratorInterfaces.ensure_integrator_workspace!
ParticleDynamics.IntegratorInterfaces.integrator_id
ParticleDynamics.IntegratorInterfaces.integrator_name
ParticleDynamics.IntegratorInterfaces.validate_integrator_inputs!
```

## Particle groups and filters

```@docs
ParticleDynamics.ParticleGroups
ParticleDynamics.ParticleSelection
ParticleDynamics.ParticleGroup
ParticleDynamics.All
ParticleDynamics.TypeIDs
ParticleDynamics.Indices
ParticleDynamics.materialize
ParticleDynamics.apply_scalar!
ParticleDynamics.apply_values!
ParticleDynamics.gather
ParticleDynamics.sum_values
ParticleDynamics.ParticleGroups.count
ParticleDynamics.ParticleGroups.resolve
ParticleDynamics.ParticleGroups.resolve_gpu
```

### `Filters` module

```@docs
ParticleDynamics.Filters
ParticleDynamics.Filters.All
ParticleDynamics.Filters.Filter
ParticleDynamics.Filters.Indices
ParticleDynamics.Filters.Selection
ParticleDynamics.Filters.TypeIDs
ParticleDynamics.Filters.assign_csvr_baths!
ParticleDynamics.Filters.assign_nhc_baths!
ParticleDynamics.Filters.assign_scalar!
ParticleDynamics.Filters.assign_values!
ParticleDynamics.Filters.count
ParticleDynamics.Filters.freeze_particles!
ParticleDynamics.Filters.gather
ParticleDynamics.Filters.resolve
ParticleDynamics.Filters.resolve_gpu
ParticleDynamics.Filters.selection
ParticleDynamics.Filters.set_corr_time!
ParticleDynamics.Filters.set_friction!
ParticleDynamics.Filters.set_friction_rate!
ParticleDynamics.Filters.set_noise_scale!
ParticleDynamics.Filters.set_ou_spectrum!
ParticleDynamics.Filters.set_temperature!
ParticleDynamics.Filters.set_thermostat_temperature!
ParticleDynamics.Filters.set_thermostat_timescale!
ParticleDynamics.Filters.sum
ParticleDynamics.Filters.unfreeze_particles!
```

## Collision counting

```@docs
ParticleDynamics.enable_collision_counting!
ParticleDynamics.disable_collision_counting!
ParticleDynamics.collisions_reset_counts!
ParticleDynamics.collisions_read_counts!
ParticleDynamics.set_collision_pair_cutoffs!
ParticleDynamics.Collisions._collisions_reinit_on_rebuild!
ParticleDynamics.Collisions._collisions_snapshot!
ParticleDynamics.Collisions._collisions_update_after_positions!
```

## Core definitions and periodic wrapping

```@docs
ParticleDynamics.Definitions
ParticleDynamics.Definitions.OUSpectrum
ParticleDynamics.Definitions.wrap_pbc2!
ParticleDynamics.Definitions.wrap_pbc3!
ParticleDynamics.coord_eltype
ParticleDynamics.force_eltype
ParticleDynamics.is_mixed_precision
ParticleDynamics.resolve_precision
```

## Extended-Lagrangian auxiliary degrees of freedom

```@docs
ParticleDynamics.AbstractAuxConstraint
ParticleDynamics.NoAuxConstraint
ParticleDynamics.SumConstraint
ParticleDynamics.HardWallConstraint
ParticleDynamics.AuxiliaryDOFSpec
ParticleDynamics.aux_kinetic_energy
ParticleDynamics.attach_auxiliary_dof!
ParticleDynamics.detach_auxiliary_dof!
ParticleDynamics.auxiliary_dofs
ParticleDynamics.SimulationCore.aux_step_host!
ParticleDynamics.SimulationCore.aux_dof
ParticleDynamics.SimulationCore.aux_constraint_dof
ParticleDynamics.SimulationCore.aux_temperature
ParticleDynamics.SimulationCore.to_device
ParticleDynamics.SimulationCore.to_host
ParticleDynamics.SimulationCore.aux_fingerprint
```

## Path-integral molecular dynamics and batched replicas

```@docs
ParticleDynamics.PIMD
ParticleDynamics.RingPolymerSpec
ParticleDynamics.RingPolymerState
ParticleDynamics.PIMDObservables
ParticleDynamics.BatchedReplicaState
ParticleDynamics.step_pimd!
ParticleDynamics.run_pimd!
ParticleDynamics.step_replicas!
ParticleDynamics.centroid_virial_kinetic_energy
ParticleDynamics.quantum_virial_pressure
ParticleDynamics.contraction_matrix
ParticleDynamics.PIMD.evaluate_pimd_forces!
ParticleDynamics.PIMD.initialize_beads_from_positions!
ParticleDynamics.PIMD.initialize_ring_polymer_velocities!
ParticleDynamics.PIMD.primitive_kinetic_energy
ParticleDynamics.PIMD.ring_polymer_radius_of_gyration
ParticleDynamics.PIMD.pimd_observables
ParticleDynamics.PIMD.normal_mode_matrix
ParticleDynamics.PIMD.normal_mode_frequencies
ParticleDynamics.PIMD.normal_mode_propagator
ParticleDynamics.PIMD.normal_mode_thermostat_coeffs
ParticleDynamics.PIMD.update_propagator!
ParticleDynamics.PIMD.pimd_kick_half!
ParticleDynamics.PIMD.pimd_normal_mode_step!
ParticleDynamics.PIMD.pimd_contract_positions!
ParticleDynamics.PIMD.pimd_project_forces!
```
