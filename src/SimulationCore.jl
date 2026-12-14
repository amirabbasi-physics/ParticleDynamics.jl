"""
Low-level simulation core: `SimulationState`, force and energy evaluation,
integrator specs, stepping, minimization and pressure control. The commonly
used names are re-exported from `ParticleDynamics`; advanced helpers are
reached as `ParticleDynamics.SimulationCore.name`.
"""
module SimulationCore

using CUDA
import ..IntegratorInterfaces
import ..IntegratorInterfaces: AbstractIntegratorSpec,
                               validate_integrator_inputs!,
                               ensure_integrator_workspace!,
                               integrator_id,
                               integrator_name,
                               collect_integrator_observables
using ..Definitions
using ..Backends
using ..NeighborLists
using ..NonBondedForces
using ..BondedForces
using ..Collisions
using ..Electrostatics
using ..ClusterPairs
import ..RigidWaterConstraints
import ..ConstraintClusters

# Weeks-Chandler-Andersen cutoff factor: r_c = 2^(1/6) * σ ≈ 1.12246 σ
const WCA_RC_FACTOR = 1.122462048309373

# Nonbonded kind tags (host-side routing only)
const NB_KIND_LJ      = UInt8(1)
const NB_KIND_WCA     = UInt8(2)
const NB_KIND_SOFTREP = UInt8(3)
const NB_KIND_NONE    = UInt8(4)   # no short-range vdW term
const NB_KIND_CUSTOM  = UInt8(5)   # user-defined AbstractPairPotential (:ell)

# Freeze modes
const FREEZE_NONE   = UInt8(0)
const FREEZE_HOLD   = UInt8(1)
const FREEZE_SPRING = UInt8(2)

export SimulationState, build_simulation, step!, step_graph!, step_many!, sync_unwrapped!, invalidate_forces!, accumulate_virial!, virial_components, virial_tensor
export collect_step_observables
export reset_bath_exchange_accumulators!
export IntegratorSpec, VVSpec, BAOABSpec, BAOASpec, GSMSpec, BrownianSpec, EMSpec, NVESpec, NHCParams, NHCSpec, CSVRParams, CSVRSpec
export velocityverlet, baoab, baoab_fast, baoa, gsm, eulerheun, eulermaruyama, nve, nosehooverchain, csvr
export AbstractExternalPotential, external_forces!, attach_external_potential!, detach_external_potential!,
       CompositeExternalPotential, external_potentials
export external_force_mode, provides_virial, external_energy, is_device_capturable, enqueue_external_forces!,
       needs_neighbor_list, external_fingerprint, respa_level, provides_vtrace, provides_scalar_energy,
       external_energy_is_volume_invariant, is_translation_invariant, has_host_step_hooks, cluster_edge_specs,
       has_pre_mesh_hook, has_post_mesh_hook, replaces_short_range_coulomb,
       enqueue_external_energy!, enqueue_external_pre_mesh!, enqueue_external_post_mesh!
export AbstractPairPotential, pair_cutoff, pair_data, sorted_particle_arrays, pair_context, pair_eval,
       pair_self_energy, pair_fingerprint, attach_pair_potential!, detach_pair_potential!,
       MorsePotential, YukawaPotential
export attach_electrostatics!, detach_electrostatics!, set_charges!, charges, electrostatic_energy, set_box!
export attach_dispersion!, detach_dispersion!, dispersion_energy, dispersion_weights_rank2
export set_nonbonded_backend!, nonbonded_backend, set_vdw_modifier!, vdw_modifier, set_force_accumulation!, force_accumulation, set_lj_exceptions!, lj_exceptions
export attach_rigid_water!, attach_constraint_clusters!, kinetic_dof, constraint_virial_trace, molecular_virial_trace,
       attach_pressure_control!, detach_pressure_control!
export EvaluationRequest, evaluate_configuration!, total_potential_energy, total_virial_trace, total_virial_tensor, total_configurational_virial
export attach_bonded_terms!, detach_bonded_terms!, bonded_energy_components
export minimize!, SteepestDescent, FIRE, MinimizationResult
export set_cell_and_positions!, set_cell_and_molecules!, cell_volume, cell_supported, TrialWorkspace, save_trial_state!, restore_trial_state!,
       coord_eltype, force_eltype, is_mixed_precision, resolve_precision, triclinic_box, is_triclinic, set_triclinic_box!, anisotropic_crescale_step
export total_kinetic_energy, mechanical_pressure, MonteCarloVolumeMove, monte_carlo_volume_move!, acceptance_ratio, MonteCarloBarostatSpec,
       StochasticCellRescalingState, stochastic_cell_rescale!
export AbstractAuxConstraint, NoAuxConstraint, SumConstraint, HardWallConstraint, AuxiliaryDOFSpec,
       aux_constraint_dof, aux_dof, aux_kinetic_energy, aux_temperature, aux_fingerprint,
       apply_aux_constraint!, project_aux_forces!, aux_step_host!, to_device, to_host,
       attach_auxiliary_dof!, detach_auxiliary_dof!, auxiliary_dofs

include("SimulationState.jl")

# -------------------------
# Unified integrator specs
# -------------------------
"""
    IntegratorSpec

Alias of [`AbstractIntegratorSpec`](@ref).
"""
const IntegratorSpec = AbstractIntegratorSpec

include("simulation/StochasticWorkspace.jl")
include("simulation/IntegratorSpecs.jl")
include("simulation/LangevinSpecConstructors.jl")
include("simulation/BrownianSpecConstructors.jl")
include("simulation/ThermostatSpecConstructors.jl")

@inline function _device_particle_buffer(backend::Backends.AbstractBackend,
                                         ::Type{T},
                                         N::Integer,
                                         value::Union{AbstractVector{<:Real},Real},
                                         name::AbstractString) where {T<:AbstractFloat}
    if value isa Real
        return Backends.fill_vector(backend, T(value), N)
    end
    length(value) == N ||
        throw(ArgumentError("$(name) vector must have length $(N), got $(length(value))."))
    return Backends.from_host(backend, T.(value))
end

@inline function _device_corr_time_buffer(backend::Backends.AbstractBackend,
                                          ::Type{T},
                                          N::Integer,
                                          value::Union{Nothing,AbstractVector{<:Real},Real}) where {T<:AbstractFloat}
    value === nothing && return nothing
    return _device_particle_buffer(backend, T, N, value, "noise_corr_time")
end

@inline function _all_particle_indices(backend::Backends.AbstractBackend, N::Integer)
    return Backends.from_host(backend, Int32.(collect(1:N)))
end

include("random/NoiseConstruction.jl")

@inline _is_3d(st::SimulationState) = st.rz !== nothing

"""
    _ensure_workspace_buffers!(workspace, st; require_ou)

Ensure integrator-local stochastic buffers are allocated with the correct shape
for the current simulation state.
"""
function _ensure_workspace_buffers!(workspace::StochasticWorkspace{T},
                                    st::SimulationState{T};
                                    ou::Union{Nothing,Definitions.OUSpectrum{T}}=nothing) where {T<:AbstractFloat}
    if ou !== nothing
        M, K = size(ou.coeff_a)
        if workspace.ou_x === nothing || size(workspace.ou_x) != (M, K)
            workspace.ou_x = CUDA.zeros(T, M, K)
            _initialize_ou_state!(workspace.ou_x, ou.scale)
        end
        if workspace.ou_y === nothing || size(workspace.ou_y) != (M, K)
            workspace.ou_y = CUDA.zeros(T, M, K)
            _initialize_ou_state!(workspace.ou_y, ou.scale)
        end
        if _is_3d(st)
            if workspace.ou_z === nothing || size(workspace.ou_z) != (M, K)
                workspace.ou_z = CUDA.zeros(T, M, K)
                _initialize_ou_state!(workspace.ou_z, ou.scale)
            end
        else
            workspace.ou_z = nothing
        end
    else
        workspace.ou_x = nothing
        workspace.ou_y = nothing
        workspace.ou_z = nothing
    end

    return nothing
end

function _initialize_ou_state!(state::CuArray{T,2},
                               scale::CuArray{T,2}) where {T<:AbstractFloat}
    size(state) == size(scale) || throw(ArgumentError("OU state and scale buffers must have identical shapes."))
    M, K = size(state)
    M == 0 && return state
    state .= scale .* CUDA.randn(T, M, K)
    return state
end

include("simulation/Freeze.jl")

# ==========================================
#  Top-level, non-capturing init kernels
#  (avoid nested functions / closures)
# ==========================================

function _init_vel2_kernel!(
    vx::CuDeviceVector{T},
    vy::CuDeviceVector{T},
    temperature_vec::CuDeviceVector{T},
    inv_mass::T) where {T<:AbstractFloat}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(vx); if i > N; return; end
    @inbounds begin
        scale = sqrt(max(temperature_vec[i] * inv_mass, zero(T)))
        vx[i] = randn(T) * scale
        vy[i] = randn(T) * scale
    end
    return
end

function _init_vel3_kernel!(
    vx::CuDeviceVector{T},
    vy::CuDeviceVector{T},
    vz::CuDeviceVector{T},
    temperature_vec::CuDeviceVector{T},
    inv_mass::T) where {T<:AbstractFloat}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(vx); if i > N; return; end
    @inbounds begin
        scale = sqrt(max(temperature_vec[i] * inv_mass, zero(T)))
        vx[i] = randn(T) * scale
        vy[i] = randn(T) * scale
        vz[i] = randn(T) * scale
    end
    return
end

function _init_vel2_kernel!(
    vx::CuDeviceVector{T},
    vy::CuDeviceVector{T},
    temperature_vec::CuDeviceVector{T},
    inv_mass_vec::CuDeviceVector{T}) where {T<:AbstractFloat}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(vx); if i > N; return; end
    @inbounds begin
        scale = sqrt(max(temperature_vec[i] * inv_mass_vec[i], zero(T)))
        vx[i] = randn(T) * scale
        vy[i] = randn(T) * scale
    end
    return
end

function _init_vel3_kernel!(
    vx::CuDeviceVector{T},
    vy::CuDeviceVector{T},
    vz::CuDeviceVector{T},
    temperature_vec::CuDeviceVector{T},
    inv_mass_vec::CuDeviceVector{T}) where {T<:AbstractFloat}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(vx); if i > N; return; end
    @inbounds begin
        scale = sqrt(max(temperature_vec[i] * inv_mass_vec[i], zero(T)))
        vx[i] = randn(T) * scale
        vy[i] = randn(T) * scale
        vz[i] = randn(T) * scale
    end
    return
end

function _init_vel2!(vx::CuArray{T,1},
                     vy::CuArray{T,1},
                     temperature_vec::CuArray{T,1},
                     mass::T) where {T<:AbstractFloat}
    N = length(vx); N == 0 && return nothing
    threads = min(256, N); blocks = cld(N, threads)
    inv_mass = mass > zero(T) ? inv(mass) : zero(T)
    k = CUDA.@cuda launch=false _init_vel2_kernel!(vx, vy, temperature_vec, inv_mass)
    CUDA.@sync k(vx, vy, temperature_vec, inv_mass; threads, blocks)
    return nothing
end

function _init_vel2!(vx::CuArray{T,1},
                     vy::CuArray{T,1},
                     temperature_vec::CuArray{T,1},
                     inv_mass_vec::CuArray{T,1}) where {T<:AbstractFloat}
    N = length(vx); N == 0 && return nothing
    threads = min(256, N); blocks = cld(N, threads)
    k = CUDA.@cuda launch=false _init_vel2_kernel!(vx, vy, temperature_vec, inv_mass_vec)
    CUDA.@sync k(vx, vy, temperature_vec, inv_mass_vec; threads, blocks)
    return nothing
end

function _init_vel3!(vx::CuArray{T,1},
                     vy::CuArray{T,1},
                     vz::CuArray{T,1},
                     temperature_vec::CuArray{T,1},
                     mass::T) where {T<:AbstractFloat}
    N = length(vx); N == 0 && return nothing
    threads = min(256, N); blocks = cld(N, threads)
    inv_mass = mass > zero(T) ? inv(mass) : zero(T)
    k = CUDA.@cuda launch=false _init_vel3_kernel!(vx, vy, vz, temperature_vec, inv_mass)
    CUDA.@sync k(vx, vy, vz, temperature_vec, inv_mass; threads, blocks)
    return nothing
end

function _init_vel3!(vx::CuArray{T,1},
                     vy::CuArray{T,1},
                     vz::CuArray{T,1},
                     temperature_vec::CuArray{T,1},
                     inv_mass_vec::CuArray{T,1}) where {T<:AbstractFloat}
    N = length(vx); N == 0 && return nothing
    threads = min(256, N); blocks = cld(N, threads)
    k = CUDA.@cuda launch=false _init_vel3_kernel!(vx, vy, vz, temperature_vec, inv_mass_vec)
    CUDA.@sync k(vx, vy, vz, temperature_vec, inv_mass_vec; threads, blocks)
    return nothing
end

include("SimulationBuild.jl")

# TODO: move these includes under observables/ once the Simulation module split is complete.
include("simulation/Virial.jl")
include("simulation/EnergyAccumulation.jl")
include("simulation/SteppingEngine.jl")
include("simulation/ExternalPotential.jl")
include("simulation/ForceEvaluation.jl")
include("simulation/ElectrostaticsCoupling.jl")
include("simulation/ClusterCoupling.jl")
include("simulation/DispersionCoupling.jl")
include("simulation/RigidWaterCoupling.jl")
include("simulation/ConstraintClusterCoupling.jl")
include("simulation/ConfigurationEvaluation.jl")
include("simulation/Minimization.jl")
include("simulation/CellUpdates.jl")
include("simulation/Barostats.jl")
include("simulation/AuxiliaryDOF.jl")

"""
    _refresh_kinetic_buffer!(st)

Refresh the per-particle kinetic-energy buffer `st.Ekin` from the current
velocity field using the mass representation owned by `st`.
"""
function _refresh_kinetic_buffer!(st::SimulationState{T}) where {T<:AbstractFloat}
    if st.mass_particle === nothing
        return _refresh_kinetic_buffer!(st, st.mass)
    end
    mp = st.mass_particle::CuArray{T,1}
    if _is_3d(st)
        @. st.Ekin = T(0.5) * mp * (st.vx * st.vx + st.vy * st.vy + st.vz * st.vz)
    else
        @. st.Ekin = T(0.5) * mp * (st.vx * st.vx + st.vy * st.vy)
    end
    return nothing
end

"""
    _refresh_kinetic_buffer!(st, mass)

Refresh the per-particle kinetic-energy buffer `st.Ekin` from the current
velocity field using an explicit uniform mass override.
"""
function _refresh_kinetic_buffer!(st::SimulationState{T}, mass::T) where {T<:AbstractFloat}
    if _is_3d(st)
        @. st.Ekin = T(0.5) * mass * (st.vx * st.vx + st.vy * st.vy + st.vz * st.vz)
    else
        @. st.Ekin = T(0.5) * mass * (st.vx * st.vx + st.vy * st.vy)
    end
    return nothing
end

function _require_positive_inertial_mass!(st::SimulationState{T},
                                          integrator::AbstractString) where {T<:AbstractFloat}
    if st.mass_particle === nothing
        st.mass > zero(T) ||
            throw(ArgumentError("$(integrator) integrator requires mass > 0 for all particles."))
    else
        minimum(st.mass_particle::CuArray{T,1}) > zero(T) ||
            throw(ArgumentError("$(integrator) integrator requires mass > 0 for all particles."))
    end
    return nothing
end

include("simulation/NHCStepper.jl")
include("simulation/CSVRStepper.jl")

using ..Definitions: _require_stochastic_dt!

@inline function _require_positive_dt!(dt)
    (isfinite(dt) && dt > 0) || throw(ArgumentError("dt must be finite and positive; got $(dt)."))
    return nothing
end

function validate_integrator_inputs!(spec::VVSpec{T}, st::SimulationState{T}, dt) where {T<:AbstractFloat}
    _require_positive_dt!(dt)
    _require_stochastic_dt!(spec.params, dt)
    _require_positive_inertial_mass!(st, string(integrator_name(spec)))
    return nothing
end

function validate_integrator_inputs!(spec::NVESpec{T}, st::SimulationState{T}, dt) where {T<:AbstractFloat}
    _require_positive_dt!(dt)
    _require_positive_inertial_mass!(st, string(integrator_name(spec)))
    return nothing
end

function validate_integrator_inputs!(spec::Union{BAOABSpec,BAOASpec,GSMSpec}, st, dt)
    _require_positive_dt!(dt)
    _require_stochastic_dt!(spec.params, dt)
    _require_positive_gamma!(spec.params.gamma, string(integrator_name(spec)))
    _require_positive_inertial_mass!(st, string(integrator_name(spec)))
    return nothing
end

function validate_integrator_inputs!(spec::BrownianSpec, st, dt)
    _require_positive_dt!(dt)
    _require_stochastic_dt!(spec.params, dt)
    _require_positive_gamma!(spec.params.gamma, "Brownian midpoint")
    return nothing
end

function validate_integrator_inputs!(spec::EMSpec, st, dt)
    _require_positive_dt!(dt)
    _require_stochastic_dt!(spec.params, dt)
    _require_positive_gamma!(spec.params.gamma, "Euler-Maruyama")
    return nothing
end

function validate_integrator_inputs!(spec::NHCSpec{T}, st, dt) where {T<:AbstractFloat}
    _require_positive_dt!(dt)
    p = spec.params
    _require_positive_inertial_mass!(st, "NHC")
    p.substeps >= 1 || throw(ArgumentError("NHC requires substeps >= 1."))
    p.chain_length >= 1 || throw(ArgumentError("NHC requires chain_length >= 1."))
    (p.propagator == NHC_PROPAGATOR_LEGACY ||
     p.propagator == NHC_PROPAGATOR_GROMACS ||
     p.propagator == NHC_PROPAGATOR_LAMMPS) ||
        throw(ArgumentError("NHC requires a supported propagator id, got $(p.propagator)."))
    nbaths = length(p.target_temperature)
    nbaths >= 1 || throw(ArgumentError("NHC requires at least one bath."))
    length(p.tau) == nbaths ||
        throw(ArgumentError("NHC requires length(tau) == length(target_temperature)."))
    size(p.chain_masses, 1) == p.chain_length ||
        throw(ArgumentError("NHC chain_masses first dimension must equal chain_length."))
    size(p.chain_masses, 2) == nbaths ||
        throw(ArgumentError("NHC chain_masses second dimension must equal number of baths."))
    @inbounds for b in 1:nbaths
        p.target_temperature[b] > zero(T) ||
            throw(ArgumentError("NHC requires target_temperature[$(b)] > 0."))
        p.tau[b] > zero(T) || throw(ArgumentError("NHC requires tau[$(b)] > 0."))
    end
    @inbounds for j in 1:p.chain_length, b in 1:nbaths
        p.chain_masses[j, b] > zero(T) ||
            throw(ArgumentError("NHC chain mass Q[$(j), bath=$(b)] must be > 0."))
    end
    return nothing
end

function validate_integrator_inputs!(spec::CSVRSpec{T}, st, dt) where {T<:AbstractFloat}
    _require_positive_dt!(dt)
    p = spec.params
    _require_positive_inertial_mass!(st, "CSVR")
    nbaths = length(p.target_temperature)
    nbaths >= 1 || throw(ArgumentError("CSVR requires at least one bath."))
    length(p.tau) == nbaths ||
        throw(ArgumentError("CSVR requires length(tau) == length(target_temperature)."))
    @inbounds for b in 1:nbaths
        p.target_temperature[b] > zero(T) ||
            throw(ArgumentError("CSVR requires target_temperature[$(b)] > 0."))
        p.tau[b] > zero(T) || throw(ArgumentError("CSVR requires tau[$(b)] > 0."))
    end
    return nothing
end

function ensure_integrator_workspace!(spec::VVSpec{T}, st::SimulationState{T}) where {T<:AbstractFloat}
    _ensure_workspace_buffers!(spec.workspace, st; ou=spec.params.ou)
    return nothing
end

function ensure_integrator_workspace!(spec::Union{BAOABSpec{T},BAOASpec{T},GSMSpec{T}},
                                      st::SimulationState{T}) where {T<:AbstractFloat}
    _ensure_workspace_buffers!(spec.workspace, st; ou=spec.params.ou)
    return nothing
end

function ensure_integrator_workspace!(spec::Union{BrownianSpec{T},EMSpec{T}},
                                      st::SimulationState{T}) where {T<:AbstractFloat}
    _ensure_workspace_buffers!(spec.workspace, st; ou=spec.params.ou)
    return nothing
end

const _VersionedIntegratorSpec = Union{VVSpec,BAOABSpec,BAOASpec,GSMSpec,BrownianSpec,EMSpec,NHCSpec,CSVRSpec}
_param_version(::NVESpec)::UInt64 = UInt64(0)
_param_version(spec::_VersionedIntegratorSpec)::UInt64 = spec.workspace.param_version
_param_version(::IntegratorSpec)::UInt64 = UInt64(0)

function _bump_param_version!(spec::_VersionedIntegratorSpec)
    spec.workspace.param_version += UInt64(1)
    return spec
end
_bump_param_version!(spec::IntegratorSpec) = spec

function _sync_nhc_t_to_f64_if_modified!(ws::NHCWorkspace{T}) where {T<:AbstractFloat}
    T === Float64 && return nothing
    for (dst64, srcT) in ((ws.xi_f64, ws.xi),
                          (ws.eta_f64, ws.eta),
                          (ws.cumulative_energy_exchange_f64, ws.cumulative_energy_exchange_per_bath))
        size(dst64) == size(srcT) || continue
        isempty(srcT) && continue
        d_h = Array(dst64)
        s_h = Array(srcT)
        changed = false
        @inbounds for k in eachindex(d_h)
            if T(d_h[k]) != s_h[k]
                d_h[k] = Float64(s_h[k])
                changed = true
            end
        end
        changed && copyto!(dst64, d_h)
    end
    return nothing
end

function ensure_integrator_workspace!(spec::NHCSpec{T},
                                      st::SimulationState{T}) where {T<:AbstractFloat}
    p = spec.params
    ws = spec.workspace
    M = p.chain_length
    B = length(p.target_temperature)
    N = length(st.rx)

    if size(ws.xi) != (M, B)
        ws.xi = CUDA.zeros(T, M, B)
        ws.eta = CUDA.zeros(T, M, B)
        ws.chain_force = CUDA.zeros(T, M, B)
        ws.chain_masses = CUDA.zeros(T, M, B)
        if T === Float64
            ws.xi_f64 = ws.xi
            ws.eta_f64 = ws.eta
            ws.chain_force_f64 = ws.chain_force
            ws.chain_masses_f64 = ws.chain_masses
        else
            ws.xi_f64 = CUDA.zeros(Float64, M, B)
            ws.eta_f64 = CUDA.zeros(Float64, M, B)
            ws.chain_force_f64 = CUDA.zeros(Float64, M, B)
            ws.chain_masses_f64 = CUDA.zeros(Float64, M, B)
        end
        ws.chain_masses_signature = UInt64(0)
        ws.kinetic_initialized = false
    elseif T !== Float64 && size(ws.xi_f64) != (M, B)
        ws.xi_f64 = CuArray(Float64.(Array(ws.xi)))
        ws.eta_f64 = CuArray(Float64.(Array(ws.eta)))
        ws.chain_force_f64 = CUDA.zeros(Float64, M, B)
        ws.chain_masses_f64 = CUDA.zeros(Float64, M, B)
        ws.chain_masses_signature = UInt64(0)
    end

    if length(ws.target_temperature) != B
        ws.target_temperature = CUDA.zeros(T, B)
        ws.target_temperature_f64 = T === Float64 ? ws.target_temperature : CUDA.zeros(Float64, B)
    elseif T !== Float64 && length(ws.target_temperature_f64) != B
        ws.target_temperature_f64 = CUDA.zeros(Float64, B)
    end
    copyto!(ws.target_temperature, p.target_temperature)
    T === Float64 || copyto!(ws.target_temperature_f64, Float64.(p.target_temperature))

    if length(ws.particle_bath_id) != N
        ws.particle_bath_id = CUDA.fill(Int32(1), N)
        ws.kinetic_initialized = false
        ws.dof_dirty = true
    end
    if length(ws.bath_counts) != B
        ws.bath_counts = CUDA.zeros(Int32, B)
        ws.dof_dirty = true
    end
    if length(ws.dof_per_bath) != B
        ws.dof_per_bath = CUDA.zeros(T, B)
        ws.dof_per_bath_f64 = T === Float64 ? ws.dof_per_bath : CUDA.zeros(Float64, B)
        ws.dof_dirty = true
    elseif T !== Float64 && length(ws.dof_per_bath_f64) != B
        ws.dof_per_bath_f64 = CUDA.zeros(Float64, B)
        ws.dof_dirty = true
    end
    if length(ws.kinetic_total_per_bath) != B
        ws.kinetic_total_per_bath = CUDA.zeros(T, B)
        ws.kinetic_total_f64 = T === Float64 ? ws.kinetic_total_per_bath : CUDA.zeros(Float64, B)
        ws.kinetic_initialized = false
    elseif T !== Float64 && length(ws.kinetic_total_f64) != B
        ws.kinetic_total_f64 = CUDA.zeros(Float64, B)
        ws.kinetic_initialized = false
    end
    if length(ws.kinetic_stage_start_per_bath) != B
        ws.kinetic_stage_start_per_bath = CUDA.zeros(T, B)
        ws.kinetic_stage_start_f64 = T === Float64 ? ws.kinetic_stage_start_per_bath : CUDA.zeros(Float64, B)
        ws.kinetic_initialized = false
    elseif T !== Float64 && length(ws.kinetic_stage_start_f64) != B
        ws.kinetic_stage_start_f64 = CUDA.zeros(Float64, B)
        ws.kinetic_initialized = false
    end
    if length(ws.cumulative_energy_exchange_per_bath) != B
        ws.cumulative_energy_exchange_per_bath = CUDA.zeros(T, B)
        ws.cumulative_energy_exchange_f64 = T === Float64 ? ws.cumulative_energy_exchange_per_bath : CUDA.zeros(Float64, B)
    elseif T !== Float64 && length(ws.cumulative_energy_exchange_f64) != B
        ws.cumulative_energy_exchange_f64 = CuArray(Float64.(Array(ws.cumulative_energy_exchange_per_bath)))
    end
    if length(ws.thermostat_kinetic_per_bath) != B
        ws.thermostat_kinetic_per_bath = CUDA.zeros(T, B)
        ws.thermostat_kinetic_f64 = T === Float64 ? ws.thermostat_kinetic_per_bath : CUDA.zeros(Float64, B)
    elseif T !== Float64 && length(ws.thermostat_kinetic_f64) != B
        ws.thermostat_kinetic_f64 = CUDA.zeros(Float64, B)
    end
    if length(ws.thermostat_potential_per_bath) != B
        ws.thermostat_potential_per_bath = CUDA.zeros(T, B)
        ws.thermostat_potential_f64 = T === Float64 ? ws.thermostat_potential_per_bath : CUDA.zeros(Float64, B)
    elseif T !== Float64 && length(ws.thermostat_potential_f64) != B
        ws.thermostat_potential_f64 = CUDA.zeros(Float64, B)
    end
    if length(ws.last_velocity_scale_per_bath) != B
        ws.last_velocity_scale_per_bath = CUDA.fill(one(T), B)
        ws.last_velocity_scale_f64 = T === Float64 ? ws.last_velocity_scale_per_bath : CUDA.fill(1.0, B)
    elseif T !== Float64 && length(ws.last_velocity_scale_f64) != B
        ws.last_velocity_scale_f64 = CUDA.fill(1.0, B)
    end

    sig = _nhc_chain_masses_signature(p.chain_masses)
    if ws.chain_masses_signature != sig
        copyto!(ws.chain_masses, p.chain_masses)
        T === Float64 || copyto!(ws.chain_masses_f64, Float64.(p.chain_masses))
        ws.chain_masses_signature = sig
        ws.kinetic_initialized = false
    end

    if st.step == 0 || !st.force_valid
        ws.kinetic_initialized = false
    end
    if T !== Float64 && !ws.kinetic_initialized
        _sync_nhc_t_to_f64_if_modified!(ws)
    end
    return nothing
end

function ensure_integrator_workspace!(spec::CSVRSpec{T},
                                      st::SimulationState{T}) where {T<:AbstractFloat}
    p = spec.params
    ws = spec.workspace
    B = length(p.target_temperature)
    N = length(st.rx)

    if length(ws.target_temperature) != B
        ws.target_temperature = CUDA.zeros(T, B)
    end
    copyto!(ws.target_temperature, p.target_temperature)

    if length(ws.tau) != B
        ws.tau = CUDA.zeros(T, B)
    end
    copyto!(ws.tau, p.tau)

    if length(ws.particle_bath_id) != N
        ws.particle_bath_id = CUDA.fill(Int32(1), N)
        ws.kinetic_initialized = false
        ws.dof_dirty = true
    end
    if length(ws.bath_counts) != B
        ws.bath_counts = CUDA.zeros(Int32, B)
        ws.dof_dirty = true
    end
    if length(ws.dof_per_bath) != B
        ws.dof_per_bath = CUDA.zeros(T, B)
        ws.dof_dirty = true
    end
    if length(ws.kinetic_total_per_bath) != B
        ws.kinetic_total_per_bath = CUDA.zeros(T, B)
        ws.kinetic_initialized = false
    end
    if length(ws.cumulative_energy_exchange_per_bath) != B
        ws.cumulative_energy_exchange_per_bath = CUDA.zeros(T, B)
        ws.cumulative_energy_exchange_f64 = T === Float64 ? ws.cumulative_energy_exchange_per_bath : CUDA.zeros(Float64, B)
    elseif T !== Float64 && length(ws.cumulative_energy_exchange_f64) != B
        ws.cumulative_energy_exchange_f64 = CuArray(Float64.(Array(ws.cumulative_energy_exchange_per_bath)))
    end
    if length(ws.last_velocity_scale_per_bath) != B
        ws.last_velocity_scale_per_bath = CUDA.fill(one(T), B)
    end

    if st.step == 0 || !st.force_valid
        ws.kinetic_initialized = false
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Minimal deterministic (NVE-family) half-kick kernels.
#
# These deliberately do *not* maintain `Ekin`/`dU`: deterministic MD defines
# no per-particle stochastic heat/work channel, and the kinetic-energy buffer
# is refreshed lazily at sampling time (`_refresh_kinetic_buffer!`).
# Arithmetic stays in the state's native precision; consumer GPUs execute
# Float64 at a small fraction of Float32 throughput.
# ---------------------------------------------------------------------------

function _nve_kick2_kernel!(vx::CuDeviceVector{T}, vy::CuDeviceVector{T},
                            fx::CuDeviceVector{T}, fy::CuDeviceVector{T},
                            c::T) where {T<:AbstractFloat}
    i = (blockIdx().x-1)*blockDim().x + threadIdx().x
    N = length(vx); if i > N; return; end
    @inbounds begin
        vx[i] = muladd(c, fx[i], vx[i])
        vy[i] = muladd(c, fy[i], vy[i])
    end
    return
end

function _nve_kick3_kernel!(vx::CuDeviceVector{T}, vy::CuDeviceVector{T}, vz::CuDeviceVector{T},
                            fx::CuDeviceVector{T}, fy::CuDeviceVector{T}, fz::CuDeviceVector{T},
                            c::T) where {T<:AbstractFloat}
    i = (blockIdx().x-1)*blockDim().x + threadIdx().x
    N = length(vx); if i > N; return; end
    @inbounds begin
        vx[i] = muladd(c, fx[i], vx[i])
        vy[i] = muladd(c, fy[i], vy[i])
        vz[i] = muladd(c, fz[i], vz[i])
    end
    return
end

include("simulation/Observables.jl")

end # module
