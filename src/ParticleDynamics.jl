"""
GPU-accelerated non-equilibrium particle simulations with Langevin/Brownian/Molecular dynamics.

`ParticleDynamics` provides a high-level workflow API centered on
[`Simulation`](@ref), [`ParticleSystem`](@ref), workflow forces, methods,
observables, writers, and [`run!`](@ref) with named stages. All state lives on
the GPU (CUDA). The low-level API (`build_simulation`, `step!`, explicit
integrator specs, and `SimulationCore`) remains available for expert use.

# Example
The snippet below shows the workflow style used by the examples.

```julia
using ParticleDynamics

N = 256
sigma = 1.0
cfg = hex_random_2d(N, sigma, 0.25; T=Float64)

system = ParticleSystem(cfg; types=[:A], typeids=fill(Int32(1), N), masses=Dict(:A => 1.0))
all_particles = Group(:all, AllSelection())
thermo = ThermodynamicObservable(all_particles; name=:all)

sim = Simulation(
    system;
    groups=Groups(all_particles),
    integrator=Integrator(
        dt=2.0e-4,
        scheme=VelocityVerlet(),
        forces=[WCA(epsilon=10.0, sigma=sigma, pairs=:all)],
        methods=[Langevin(all_particles; gamma=50.0, kT=1.0)],
    ),
    observables=[thermo],
    writers=[TableWriter("obs.csv"; every=50, observables=[thermo => [:temperature, :potential_energy]])],
)

run!(sim, Stage(:production, steps=200; progress=false))
```

See `examples/` for two-temperature baths, bonded polymers, Brownian dynamics,
active noise and collision histograms. The manual covers charged systems with
long-range electrostatics ([`PME`](@ref), [`PPPM`](@ref), [`ESP`](@ref)),
typed bonded terms, energy minimization ([`minimize!`](@ref)), constant
pressure ([`Barostat`](@ref)) and rigid water.
"""
module ParticleDynamics

using CUDA

include("Definitions.jl")
include("Backends.jl")
include("NeighborLists.jl")
include("BondedForces.jl")
include("NonBondedForces.jl")
include("Electrostatics.jl")
include("ClusterPairs.jl")
include("RigidWaterConstraints.jl")
include("constraints/ConstraintClusters.jl")
include("IntegratorInterfaces.jl")
include("Collisions.jl")
include("ParticleGroups.jl")
include("SimulationCore.jl")
include("DeviceEngine.jl")
include("Filters.jl")
include("Writers.jl")
include("InitGenerators.jl")
include("Workflow.jl")
 
# Re-export commonly used APIs to simplify user code
using .Definitions: LJParams, SoftRepulsiveParams,
    HarmonicBondParams, FENEParams,
    BondPotential, HarmonicBond, FENEBond,
    StokesFrictionCoefficient, SphereMass, InertialTime, DiffusiveTime,
    harmonic_bond, fene_bond
using .IntegratorInterfaces: AbstractIntegratorSpec

using .ParticleGroups: ParticleSelection, ParticleGroup, All, TypeIDs, Indices,
    materialize, apply_scalar!, apply_values!, gather, sum_values

using .SimulationCore: SimulationState, build_simulation, step!, step_graph!, step_many!, sync_unwrapped!, invalidate_forces!, accumulate_virial!, virial_components, virial_tensor
using .SimulationCore: collect_step_observables, reset_bath_exchange_accumulators!
using .SimulationCore: IntegratorSpec, VVSpec, BAOABSpec, BAOASpec, GSMSpec, BrownianSpec, EMSpec, NVESpec, NHCParams, NHCSpec, CSVRParams, CSVRSpec
using .SimulationCore: velocityverlet, baoab, baoab_fast, baoa, gsm, eulerheun, eulermaruyama, nve, nosehooverchain, csvr
using .SimulationCore: AbstractExternalPotential, external_forces!, attach_external_potential!, detach_external_potential!,
    external_force_mode, provides_virial, external_energy, is_device_capturable, enqueue_external_forces!,
    needs_neighbor_list, external_fingerprint,
    AbstractPairPotential, pair_cutoff, pair_data, sorted_particle_arrays, pair_context, pair_eval,
    pair_self_energy, pair_fingerprint, attach_pair_potential!, detach_pair_potential!,
    MorsePotential, YukawaPotential
using .SimulationCore: attach_electrostatics!, detach_electrostatics!, set_charges!, charges, electrostatic_energy, set_box!
using .SimulationCore: attach_dispersion!, detach_dispersion!, dispersion_energy
using .SimulationCore: set_nonbonded_backend!, nonbonded_backend, set_vdw_modifier!, vdw_modifier, set_force_accumulation!, force_accumulation, set_lj_exceptions!, lj_exceptions
using .SimulationCore: attach_rigid_water!, attach_constraint_clusters!, kinetic_dof, constraint_virial_trace, molecular_virial_trace,
    attach_pressure_control!, detach_pressure_control!, MonteCarloBarostatSpec
using .SimulationCore: EvaluationRequest, evaluate_configuration!, total_potential_energy, total_virial_trace, total_configurational_virial
using .SimulationCore: attach_bonded_terms!, detach_bonded_terms!, bonded_energy_components
using .SimulationCore: minimize!, SteepestDescent, FIRE, MinimizationResult
using .SimulationCore: set_cell_and_positions!, set_cell_and_molecules!, cell_volume, cell_supported
using .SimulationCore: total_kinetic_energy, mechanical_pressure
using .Writers: write_xyz!, write_observables_csv!, gsd_open, gsd_close, write_gsd_frame!, read_gsd_frame!, read_gsd_log
using .BondedForces: BondList, build_bondlist
using .InitGenerators: box_from_phi_2d, box_from_phi_3d,
    hex_random_2d, hex_circle_2d, hex_circle_plus_random_2d, hex_sites_in_box_2d, hex_circle_in_box_2d,
    hex_slab_coexistence_2d, fcc_sites_in_box_3d, fcc_random_3d, fcc_slab_coexistence_3d
using .Collisions: enable_collision_counting!, disable_collision_counting!,
    collisions_reset_counts!, collisions_read_counts!, set_collision_pair_cutoffs!
using .Workflow: Simulation, ParticleSystem, Particles, Topology, PeriodicBox,
    Group, Groups, AllSelection, TypeSelection, IndexSelection,
    Force, ForceField, PairTable, CellList, ClusterPairList, LennardJones, WCA, SoftRepulsive, HarmonicBondForce, FENEBondForce,
    ExternalPotentialForce,
    HarmonicAngleForce, CosineSquaredAngleForce, UreyBradleyAngleForce, PeriodicDihedralForce, OPLSDihedralForce,
    RyckaertBellemansDihedralForce, HarmonicImproperForce, PeriodicImproperForce,
    ElectrostaticsForce, PME, PPPM, ESP, electrostatics_spec, electrostatics_from_gsd, tune_electrostatics,
    DispersionForce, DispersionESP, DispersionPME, dispersion_spec, dispersion_from_gsd, tune_dispersion,
    verlet_buffer_skin, tune_pme_parameters,
    RespaStabilityReport, check_respa_stability, respa_engine_config,
    Integrator, Method, VelocityVerlet, BAOAB, BAOABFast, BAOA, GSM, EulerHeun, EulerMaruyama, OUSpectrum,
    Constraint, RigidWaterConstraint, ConstraintClusterSpec, HBondConstraints, FreezeGroup,
    Barostat, StochasticCellRescaling, MonteCarloBarostat, barostat_diagnostics, barostat_state_record, restore_barostat!,
    ConstantVolume, Langevin, Brownian, ActiveOrnsteinUhlenbeck,
    Thermostat, CSVR, NoseHooverChain,
    Observable, ThermodynamicObservable, BathExchangeObservable, VirialObservable, PressureObservable, BoxObservable, CollisionObservable, MSDObservable, VACFObservable,
    Writer, TableWriter, GSDWriter, InMemoryWriter, recorded_data,
    Every, AtSteps, Between,
    Stage, prepare!, run!, reset_step!, reset_observables!, state

export Filters, BondedForces, ParticleGroups, SimulationCore,
       # Definitions / parameters
       LJParams, SoftRepulsiveParams,
       HarmonicBondParams, FENEParams,
       BondPotential, HarmonicBond, FENEBond,
       harmonic_bond, fene_bond,
       StokesFrictionCoefficient, SphereMass, InertialTime, DiffusiveTime,
       # Particle groups and selection
       ParticleSelection, ParticleGroup, All, TypeIDs, Indices,
       materialize, apply_scalar!, apply_values!, gather, sum_values,
       # Simulation helpers
       SimulationState, build_simulation, step!, step_graph!, step_many!, sync_unwrapped!, invalidate_forces!, accumulate_virial!, virial_components, virial_tensor,
       collect_step_observables, reset_bath_exchange_accumulators!,
       AbstractIntegratorSpec,
       IntegratorSpec, VVSpec, BAOABSpec, BAOASpec, GSMSpec, BrownianSpec, EMSpec, NVESpec, NHCParams, NHCSpec, CSVRParams, CSVRSpec,
       velocityverlet, baoab, baoab_fast, baoa, gsm, eulerheun, eulermaruyama, nve, nosehooverchain, csvr,
       AbstractExternalPotential, external_forces!, attach_external_potential!, detach_external_potential!,
       external_force_mode, provides_virial, external_energy, is_device_capturable, enqueue_external_forces!,
       needs_neighbor_list, external_fingerprint,
       AbstractPairPotential, pair_cutoff, pair_data, sorted_particle_arrays, pair_context, pair_eval,
       pair_self_energy, pair_fingerprint, attach_pair_potential!, detach_pair_potential!,
       MorsePotential, YukawaPotential,
       # Conservative configuration evaluation
       EvaluationRequest, evaluate_configuration!, total_potential_energy, total_virial_trace, total_configurational_virial,
       attach_bonded_terms!, detach_bonded_terms!, bonded_energy_components,
       ConstraintClusters, attach_rigid_water!, attach_constraint_clusters!, kinetic_dof, constraint_virial_trace, molecular_virial_trace,
       attach_pressure_control!, detach_pressure_control!, MonteCarloBarostatSpec,
       # Energy minimization
       minimize!, SteepestDescent, FIRE, MinimizationResult,
       # Dynamic cell
       set_cell_and_positions!, set_cell_and_molecules!, cell_volume, cell_supported, total_kinetic_energy, mechanical_pressure,
       # Long-range electrostatics (low level)
       Electrostatics, ClusterPairs, set_nonbonded_backend!, nonbonded_backend, set_vdw_modifier!, vdw_modifier, set_force_accumulation!, force_accumulation, set_lj_exceptions!, lj_exceptions, attach_electrostatics!, detach_electrostatics!, set_charges!, charges, electrostatic_energy, set_box!,
       # Writers
       write_xyz!, write_observables_csv!, gsd_open, gsd_close, write_gsd_frame!, read_gsd_frame!, read_gsd_log,
       # Bond list helper
       BondList, build_bondlist,
       # Initial configuration generators (2D)
       box_from_phi_2d, box_from_phi_3d,
       hex_random_2d, hex_circle_2d, hex_circle_plus_random_2d, hex_sites_in_box_2d, hex_circle_in_box_2d,
       hex_slab_coexistence_2d, fcc_sites_in_box_3d, fcc_random_3d, fcc_slab_coexistence_3d,
       # Collisions API
       enable_collision_counting!, disable_collision_counting!,
       collisions_reset_counts!, collisions_read_counts!, set_collision_pair_cutoffs!,
       # High-level workflow facade
       Simulation, ParticleSystem, Particles, Topology, PeriodicBox,
       Group, Groups, AllSelection, TypeSelection, IndexSelection,
       Force, ForceField, PairTable, CellList, ClusterPairList, LennardJones, WCA, SoftRepulsive, HarmonicBondForce, FENEBondForce,
       ExternalPotentialForce,
       HarmonicAngleForce, CosineSquaredAngleForce, UreyBradleyAngleForce, PeriodicDihedralForce, OPLSDihedralForce,
       RyckaertBellemansDihedralForce, HarmonicImproperForce, PeriodicImproperForce,
       ElectrostaticsForce, PME, PPPM, ESP, electrostatics_spec, electrostatics_from_gsd, tune_electrostatics,
       DispersionForce, DispersionESP, DispersionPME, dispersion_spec, dispersion_from_gsd, tune_dispersion,
       verlet_buffer_skin, tune_pme_parameters,
       RespaStabilityReport, check_respa_stability, respa_engine_config,
       attach_dispersion!, detach_dispersion!, dispersion_energy,
       Integrator, Method, VelocityVerlet, BAOAB, BAOABFast, BAOA, GSM, EulerHeun, EulerMaruyama, OUSpectrum,
       Constraint, RigidWaterConstraint, ConstraintClusterSpec, HBondConstraints, FreezeGroup,
       Barostat, StochasticCellRescaling, MonteCarloBarostat, barostat_diagnostics, barostat_state_record, restore_barostat!,
       ConstantVolume, Langevin, Brownian, ActiveOrnsteinUhlenbeck,
       Thermostat, CSVR, NoseHooverChain,
       Observable, ThermodynamicObservable, BathExchangeObservable, VirialObservable, PressureObservable, BoxObservable, CollisionObservable, MSDObservable, VACFObservable,
       Writer, TableWriter, GSDWriter, InMemoryWriter, recorded_data,
       Every, AtSteps, Between,
       Stage,
       prepare!, run!, reset_step!, reset_observables!, state

if get(ENV, "PARTICLEDYNAMICS_VERBOSE_LOAD", "0") == "1"
    println("##########################################################")
    println("                  ParticleDynamics Loaded                ")
    println("##########################################################")
end

function __init__()
    Backends.initialize_backend_runtime!()
end

end # module ParticleDynamics
