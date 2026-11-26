# -----------------------------------------------------------------------------
# NHC multi-bath controls
# -----------------------------------------------------------------------------

_nhc_ensure_particle_bath_buffer!(spec::NHCSpec, st::SimulationState) =
    _thermostat_ensure_particle_bath_buffer!(spec.workspace, length(st.rx))

_nhc_selected_baths(spec::NHCSpec, st::SimulationState, filter::Filter) =
    _thermostat_selected_baths(spec, st, filter)

function _nhc_reset_accumulators!(ws, ::Type{T}) where {T<:AbstractFloat}
    fill!(ws.cumulative_energy_exchange_per_bath, zero(T))
    fill!(ws.cumulative_energy_exchange_f64, 0.0)
    fill!(ws.last_velocity_scale_per_bath, one(T))
    fill!(ws.last_velocity_scale_f64, 1.0)
    return ws
end

function _nhc_sync_chain_masses!(ws, p, ::Type{T}) where {T<:AbstractFloat}
    if size(ws.chain_masses) == size(p.chain_masses)
        copyto!(ws.chain_masses, p.chain_masses)
        T === Float64 || copyto!(ws.chain_masses_f64, Float64.(p.chain_masses))
        ws.chain_masses_signature = SimulationCore._nhc_chain_masses_signature(p.chain_masses)
    else
        ws.chain_masses_signature = UInt64(0)
    end
    return ws
end

function _nhc_resize_baths!(spec::NHCSpec{T},
                            st::SimulationState,
                            nbaths::Int) where {T<:AbstractFloat}
    nbaths >= 1 || throw(ArgumentError("NHC requires at least one bath."))
    p = spec.params
    ws = spec.workspace
    old_nbaths = length(p.target_temperature)
    old_masses = copy(p.chain_masses)

    p.target_temperature, p.tau = _thermostat_resize_host_params!(p.target_temperature, p.tau, nbaths)
    p.chain_masses = Matrix{T}(undef, p.chain_length, nbaths)
    @inbounds for b in 1:nbaths
        p.chain_masses[:, b] .= old_masses[:, min(b, old_nbaths)]
    end

    if size(ws.xi) != (p.chain_length, nbaths)
        ws.xi, ws.xi_f64 = _thermostat_dual_zeros(T, p.chain_length, nbaths)
        ws.eta, ws.eta_f64 = _thermostat_dual_zeros(T, p.chain_length, nbaths)
        ws.chain_force, ws.chain_force_f64 = _thermostat_dual_zeros(T, p.chain_length, nbaths)
        ws.chain_masses, ws.chain_masses_f64 = _thermostat_dual_zeros(T, p.chain_length, nbaths)
    end
    if length(ws.target_temperature) != nbaths
        ws.target_temperature, ws.target_temperature_f64 = _thermostat_dual_zeros(T, nbaths)
    end
    if length(ws.bath_counts) != nbaths
        ws.bath_counts = CUDA.zeros(Int32, nbaths)
    end
    if length(ws.dof_per_bath) != nbaths
        ws.dof_per_bath, ws.dof_per_bath_f64 = _thermostat_dual_zeros(T, nbaths)
    end
    if length(ws.kinetic_total_per_bath) != nbaths
        ws.kinetic_total_per_bath, ws.kinetic_total_f64 = _thermostat_dual_zeros(T, nbaths)
    end
    if length(ws.kinetic_stage_start_per_bath) != nbaths
        ws.kinetic_stage_start_per_bath, ws.kinetic_stage_start_f64 = _thermostat_dual_zeros(T, nbaths)
    end
    if length(ws.cumulative_energy_exchange_per_bath) != nbaths
        ws.cumulative_energy_exchange_per_bath, ws.cumulative_energy_exchange_f64 = _thermostat_dual_zeros(T, nbaths)
    end
    if length(ws.thermostat_kinetic_per_bath) != nbaths
        ws.thermostat_kinetic_per_bath, ws.thermostat_kinetic_f64 = _thermostat_dual_zeros(T, nbaths)
    end
    if length(ws.thermostat_potential_per_bath) != nbaths
        ws.thermostat_potential_per_bath, ws.thermostat_potential_f64 = _thermostat_dual_zeros(T, nbaths)
    end
    if length(ws.last_velocity_scale_per_bath) != nbaths
        ws.last_velocity_scale_per_bath, ws.last_velocity_scale_f64 = _thermostat_dual_fill(T, 1, nbaths)
    end

    _nhc_ensure_particle_bath_buffer!(spec, st)
    _nhc_reset_accumulators!(ws, T)
    ws.chain_masses_signature = UInt64(0)
    ws.kinetic_initialized = false
    ws.dof_dirty = true
    SimulationCore._bump_param_version!(spec)
    return spec
end

function _nhc_apply_tau_to_baths!(spec::NHCSpec{T},
                                  bath_ids::AbstractVector{<:Integer},
                                  tau_new::T;
                                  rescale_chain_masses::Bool=true) where {T<:AbstractFloat}
    p = spec.params
    tau_new > zero(T) || throw(ArgumentError("NHC timescale tau must be > 0."))
    if !rescale_chain_masses
        p.auto_chain_masses = false
    end
    @inbounds for b in bath_ids
        1 <= b <= length(p.tau) || continue
        tau_old = p.tau[b]
        if rescale_chain_masses
            α = (Float64(tau_new) / Float64(tau_old))^2
            for j in axes(p.chain_masses, 1)
                p.chain_masses[j, b] = T(Float64(p.chain_masses[j, b]) * α)
            end
        end
        p.tau[b] = tau_new
    end
    ws = spec.workspace
    _nhc_sync_chain_masses!(ws, p, T)
    ws.kinetic_initialized = false
    ws.dof_dirty = true
    SimulationCore._bump_param_version!(spec)
    return spec
end

"""
    assign_nhc_baths!(spec, st, filter=>bath_id, ...)

Assign per-particle NHC bath ids from filter pairs. `bath_id == 0` leaves
selected (or uncovered) particles unthermostatted (NVE), matching the device
engine and Workflow; later pairs overwrite earlier ones. Recomputes automatic
chain masses `Q_1[b] = dof[b] * T[b] * tau[b]^2` from the actual per-bath DOF.
"""
function assign_nhc_baths!(spec::NHCSpec{T},
                           st::SimulationState,
                           pairs::Pair{<:Filter,<:Integer}...) where {T<:AbstractFloat}
    isempty(pairs) && return spec
    nbaths = maximum(last.(pairs))
    nbaths >= 1 || throw(ArgumentError("NHC requires at least one active bath (bath_id >= 1)."))
    _nhc_resize_baths!(spec, st, nbaths)

    ws = spec.workspace
    _thermostat_assign_bath_ids!(ws, st, pairs, nbaths, "NHC")
    ws.kinetic_initialized = false
    ws.dof_dirty = true
    SimulationCore._nhc_recompute_chain_masses!(spec, st)
    _nhc_reset_accumulators!(ws, T)
    SimulationCore._bump_param_version!(spec)
    return spec
end

"""
    set_thermostat_temperature!(spec::NHCSpec, T)

Set all NHC bath target temperatures to `T`.
"""
function set_thermostat_temperature!(spec::NHCSpec{T}, temperature::Real) where {T<:AbstractFloat}
    Ttarget = T(temperature)
    Ttarget > zero(T) || throw(ArgumentError("NHC target temperature must be > 0."))
    p = spec.params
    ws = spec.workspace
    old_T = copy(p.target_temperature)
    fill!(p.target_temperature, Ttarget)
    if p.auto_chain_masses
        @inbounds for b in eachindex(old_T)
            α = Float64(Ttarget) / Float64(old_T[b])
            for j in axes(p.chain_masses, 1)
                p.chain_masses[j, b] = T(Float64(p.chain_masses[j, b]) * α)
            end
        end
        _nhc_sync_chain_masses!(ws, p, T)
    end
    if length(ws.target_temperature) == length(p.target_temperature)
        fill!(ws.target_temperature, Ttarget)
        T === Float64 || fill!(ws.target_temperature_f64, Float64(Ttarget))
    end
    ws.kinetic_initialized = false
    ws.dof_dirty = true
    _nhc_reset_accumulators!(ws, T)
    SimulationCore._bump_param_version!(spec)
    return spec
end

function set_thermostat_temperature!(spec::NHCSpec{T},
                                     st::SimulationState,
                                     temperature::Real;
                                     filter::Filter=All()) where {T<:AbstractFloat}
    Ttarget = T(temperature)
    Ttarget > zero(T) || throw(ArgumentError("NHC target temperature must be > 0."))
    p = spec.params
    ws = spec.workspace
    if filter isa All
        fill!(p.target_temperature, Ttarget)
    else
        for b in _nhc_selected_baths(spec, st, filter)
            if 1 <= b <= length(p.target_temperature)
                p.target_temperature[b] = Ttarget
            end
        end
    end
    if length(ws.target_temperature) == length(p.target_temperature)
        copyto!(ws.target_temperature, p.target_temperature)
        T === Float64 || copyto!(ws.target_temperature_f64, Float64.(p.target_temperature))
    end
    ws.kinetic_initialized = false
    ws.dof_dirty = true
    SimulationCore._nhc_recompute_chain_masses!(spec, st)
    _nhc_reset_accumulators!(ws, T)
    SimulationCore._bump_param_version!(spec)
    return spec
end

set_thermostat_temperature!(st::SimulationState, spec::NHCSpec, temperature::Real; filter::Filter=All()) =
    set_thermostat_temperature!(spec, st, temperature; filter=filter)
set_thermostat_temperature!(spec::NHCSpec{T}, st::SimulationState, pairs::Pair{<:Filter,<:Real}...) where {T<:AbstractFloat} =
    set_temperature!(spec, st, one(T), pairs...)
set_thermostat_temperature!(st::SimulationState, spec::NHCSpec, pairs::Pair{<:Filter,<:Real}...) =
    set_thermostat_temperature!(spec, st, pairs...)

"""
    set_thermostat_timescale!(spec::NHCSpec, tau; rescale_chain_masses=true)

Set all NHC bath response timescales. By default chain masses are rescaled by
`(tau_new / tau_old)^2` per updated bath.
"""
function set_thermostat_timescale!(spec::NHCSpec{T},
                                   tau::Real;
                                   rescale_chain_masses::Bool=true) where {T<:AbstractFloat}
    return _nhc_apply_tau_to_baths!(spec, collect(eachindex(spec.params.tau)), T(tau);
                                    rescale_chain_masses=rescale_chain_masses)
end

function set_thermostat_timescale!(spec::NHCSpec{T},
                                   st::SimulationState,
                                   tau::Real;
                                   filter::Filter=All(),
                                   rescale_chain_masses::Bool=true) where {T<:AbstractFloat}
    bath_ids = filter isa All ? collect(eachindex(spec.params.tau)) : _nhc_selected_baths(spec, st, filter)
    return _nhc_apply_tau_to_baths!(spec, bath_ids, T(tau);
                                    rescale_chain_masses=rescale_chain_masses)
end

set_thermostat_timescale!(st::SimulationState, spec::NHCSpec, tau::Real; filter::Filter=All(), rescale_chain_masses::Bool=true) =
    set_thermostat_timescale!(spec, st, tau; filter=filter, rescale_chain_masses=rescale_chain_masses)

function set_thermostat_timescale!(spec::NHCSpec{T},
                                   st::SimulationState,
                                   pairs::Pair{<:Filter,<:Real}...;
                                   rescale_chain_masses::Bool=true) where {T<:AbstractFloat}
    for (f, τval) in pairs
        set_thermostat_timescale!(spec, st, τval; filter=f, rescale_chain_masses=rescale_chain_masses)
    end
    return spec
end

set_thermostat_timescale!(st::SimulationState, spec::NHCSpec, pairs::Pair{<:Filter,<:Real}...; rescale_chain_masses::Bool=true) =
    set_thermostat_timescale!(spec, st, pairs...; rescale_chain_masses=rescale_chain_masses)

# Deterministic NHC controls are global and do not expose stochastic knobs.
set_noise_scale!(spec::NHCSpec, value::Real) =
    throw(ArgumentError("NHC is deterministic and has no noise scale. Use set_thermostat_temperature! and set_thermostat_timescale!."))
set_noise_scale!(spec::NHCSpec, st::SimulationState, value::Real; filter::Filter=All()) =
    throw(ArgumentError("NHC is deterministic and has no noise scale."))
set_friction!(spec::NHCSpec, value::Real) =
    throw(ArgumentError("NHC has no Langevin friction coefficient. Use set_thermostat_timescale!."))
set_friction!(spec::NHCSpec, st::SimulationState, value::Real; filter::Filter=All()) =
    throw(ArgumentError("NHC has no Langevin friction coefficient."))
set_corr_time!(spec::NHCSpec, value::Real) =
    throw(ArgumentError("NHC has no OU correlation-time parameter."))
set_corr_time!(spec::NHCSpec, st::SimulationState, value::Real; filter::Filter=All()) =
    throw(ArgumentError("NHC has no OU correlation-time parameter."))

set_temperature!(spec::NHCSpec{T}, dt::Real, temperature::Real) where {T<:AbstractFloat} =
    set_thermostat_temperature!(spec, temperature)
set_temperature!(spec::NHCSpec{T}, st::SimulationState, dt::Real, temperature::Real; filter::Filter=All()) where {T<:AbstractFloat} =
    set_thermostat_temperature!(spec, st, temperature; filter=filter)

function set_temperature!(spec::NHCSpec{T},
                          st::SimulationState,
                          dt::Real,
                          pairs::Pair{<:Filter,<:Real}...) where {T<:AbstractFloat}
    isempty(pairs) && return spec
    _nhc_resize_baths!(spec, st, length(pairs))
    ws = _thermostat_assign_temperature_partition!(spec, st, pairs, T, "NHC")

    # Recompute chain masses from actual per-bath DOF (subtracting frozen + constraint DOFs).
    spec.params.auto_chain_masses = true
    copyto!(ws.target_temperature, spec.params.target_temperature)
    T === Float64 || copyto!(ws.target_temperature_f64, Float64.(spec.params.target_temperature))
    SimulationCore._nhc_recompute_chain_masses!(spec, st)
    _nhc_reset_accumulators!(ws, T)
    ws.kinetic_initialized = false
    ws.dof_dirty = true
    SimulationCore._bump_param_version!(spec)
    return spec
end

set_temperature!(st::SimulationState, spec::NHCSpec, dt::Real, pairs::Pair{<:Filter,<:Real}...) =
    set_temperature!(spec, st, dt, pairs...)
set_temperature!(spec::NHCSpec, st::SimulationState, dt::Real, mapping::AbstractDict{<:Filter,<:Real}) =
    set_temperature!(spec, st, dt, collect(pairs(mapping))...)
set_temperature!(st::SimulationState, spec::NHCSpec, dt::Real, mapping::AbstractDict{<:Filter,<:Real}) =
    set_temperature!(spec, st, dt, mapping)
