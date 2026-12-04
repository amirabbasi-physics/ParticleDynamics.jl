# -----------------------------------------------------------------------------
# CSVR multi-bath controls
# -----------------------------------------------------------------------------

_csvr_ensure_particle_bath_buffer!(spec::CSVRSpec, st::SimulationState) =
    _thermostat_ensure_particle_bath_buffer!(spec.workspace, length(st.rx))

_csvr_selected_baths(spec::CSVRSpec, st::SimulationState, filter::Filter) =
    _thermostat_selected_baths(spec, st, filter)

function _csvr_reset_accumulators!(ws, ::Type{T}) where {T<:AbstractFloat}
    fill!(ws.cumulative_energy_exchange_per_bath, zero(T))
    fill!(ws.cumulative_energy_exchange_f64, 0.0)
    fill!(ws.last_velocity_scale_per_bath, one(T))
    return ws
end

function _csvr_resize_baths!(spec::CSVRSpec{T},
                             st::SimulationState,
                             nbaths::Int) where {T<:AbstractFloat}
    nbaths >= 1 || throw(ArgumentError("CSVR requires at least one bath."))
    p = spec.params
    ws = spec.workspace
    p.target_temperature, p.tau = _thermostat_resize_host_params!(p.target_temperature, p.tau, nbaths)

    length(ws.target_temperature) != nbaths && (ws.target_temperature = CUDA.zeros(T, nbaths))
    length(ws.tau) != nbaths && (ws.tau = CUDA.zeros(T, nbaths))
    length(ws.bath_counts) != nbaths && (ws.bath_counts = CUDA.zeros(Int32, nbaths))
    length(ws.dof_per_bath) != nbaths && (ws.dof_per_bath = CUDA.zeros(T, nbaths))
    length(ws.kinetic_total_per_bath) != nbaths && (ws.kinetic_total_per_bath = CUDA.zeros(T, nbaths))
    ws.cumulative_energy_exchange_per_bath = CUDA.zeros(T, nbaths)
    ws.cumulative_energy_exchange_f64 = T === Float64 ? ws.cumulative_energy_exchange_per_bath : CUDA.zeros(Float64, nbaths)
    ws.last_velocity_scale_per_bath = CUDA.fill(one(T), nbaths)

    _csvr_ensure_particle_bath_buffer!(spec, st)
    ws.kinetic_initialized = false
    ws.dof_dirty = true
    SimulationCore._bump_param_version!(spec)
    return spec
end

function _csvr_apply_tau_to_baths!(spec::CSVRSpec{T},
                                   bath_ids::AbstractVector{<:Integer},
                                   tau_new::T) where {T<:AbstractFloat}
    p = spec.params
    tau_new > zero(T) || throw(ArgumentError("CSVR timescale tau must be > 0."))
    @inbounds for b in bath_ids
        1 <= b <= length(p.tau) || continue
        p.tau[b] = tau_new
    end
    if length(spec.workspace.tau) == length(p.tau)
        copyto!(spec.workspace.tau, p.tau)
    end
    spec.workspace.kinetic_initialized = false
    spec.workspace.dof_dirty = true
    SimulationCore._bump_param_version!(spec)
    return spec
end

"""
    assign_csvr_baths!(spec, st, filter=>bath_id, ...)

Assign per-particle CSVR bath ids from filter pairs. `bath_id == 0` leaves
selected (or uncovered) particles unthermostatted (NVE); later pairs overwrite
earlier ones.
"""
function assign_csvr_baths!(spec::CSVRSpec{T},
                            st::SimulationState,
                            pairs::Pair{<:Filter,<:Integer}...) where {T<:AbstractFloat}
    isempty(pairs) && return spec
    nbaths = maximum(last.(pairs))
    nbaths >= 1 || throw(ArgumentError("CSVR requires at least one active bath (bath_id >= 1)."))
    _csvr_resize_baths!(spec, st, nbaths)

    ws = spec.workspace
    _thermostat_assign_bath_ids!(ws, st, pairs, nbaths, "CSVR")
    ws.kinetic_initialized = false
    ws.dof_dirty = true
    _csvr_reset_accumulators!(ws, T)
    SimulationCore._bump_param_version!(spec)
    return spec
end

function set_thermostat_temperature!(spec::CSVRSpec{T}, temperature::Real) where {T<:AbstractFloat}
    Ttarget = T(temperature)
    Ttarget > zero(T) || throw(ArgumentError("CSVR target temperature must be > 0."))
    fill!(spec.params.target_temperature, Ttarget)
    if length(spec.workspace.target_temperature) == length(spec.params.target_temperature)
        fill!(spec.workspace.target_temperature, Ttarget)
    end
    spec.workspace.kinetic_initialized = false
    spec.workspace.dof_dirty = true
    _csvr_reset_accumulators!(spec.workspace, T)
    SimulationCore._bump_param_version!(spec)
    return spec
end

function set_thermostat_temperature!(spec::CSVRSpec{T},
                                     st::SimulationState,
                                     temperature::Real;
                                     filter::Filter=All()) where {T<:AbstractFloat}
    filter isa All && return set_thermostat_temperature!(spec, temperature)
    Ttarget = T(temperature)
    Ttarget > zero(T) || throw(ArgumentError("CSVR target temperature must be > 0."))
    for b in _csvr_selected_baths(spec, st, filter)
        if 1 <= b <= length(spec.params.target_temperature)
            spec.params.target_temperature[b] = Ttarget
        end
    end
    if length(spec.workspace.target_temperature) == length(spec.params.target_temperature)
        copyto!(spec.workspace.target_temperature, spec.params.target_temperature)
    end
    spec.workspace.kinetic_initialized = false
    spec.workspace.dof_dirty = true
    _csvr_reset_accumulators!(spec.workspace, T)
    SimulationCore._bump_param_version!(spec)
    return spec
end

set_thermostat_temperature!(st::SimulationState, spec::CSVRSpec, temperature::Real; filter::Filter=All()) =
    set_thermostat_temperature!(spec, st, temperature; filter=filter)
set_thermostat_temperature!(spec::CSVRSpec{T}, st::SimulationState, pairs::Pair{<:Filter,<:Real}...) where {T<:AbstractFloat} =
    set_temperature!(spec, st, one(T), pairs...)
set_thermostat_temperature!(st::SimulationState, spec::CSVRSpec, pairs::Pair{<:Filter,<:Real}...) =
    set_thermostat_temperature!(spec, st, pairs...)

set_thermostat_timescale!(spec::CSVRSpec{T}, tau::Real) where {T<:AbstractFloat} =
    _csvr_apply_tau_to_baths!(spec, collect(eachindex(spec.params.tau)), T(tau))

function set_thermostat_timescale!(spec::CSVRSpec{T},
                                   st::SimulationState,
                                   tau::Real;
                                   filter::Filter=All()) where {T<:AbstractFloat}
    bath_ids = filter isa All ? collect(eachindex(spec.params.tau)) : _csvr_selected_baths(spec, st, filter)
    return _csvr_apply_tau_to_baths!(spec, bath_ids, T(tau))
end

set_thermostat_timescale!(st::SimulationState, spec::CSVRSpec, tau::Real; filter::Filter=All()) =
    set_thermostat_timescale!(spec, st, tau; filter=filter)

function set_thermostat_timescale!(spec::CSVRSpec{T},
                                   st::SimulationState,
                                   pairs::Pair{<:Filter,<:Real}...) where {T<:AbstractFloat}
    for (f, τval) in pairs
        set_thermostat_timescale!(spec, st, τval; filter=f)
    end
    return spec
end

set_thermostat_timescale!(st::SimulationState, spec::CSVRSpec, pairs::Pair{<:Filter,<:Real}...) =
    set_thermostat_timescale!(spec, st, pairs...)

set_noise_scale!(spec::CSVRSpec, value::Real) =
    throw(ArgumentError("CSVR is not a per-particle stochastic thermostat. Use set_thermostat_temperature! and set_thermostat_timescale!."))
set_noise_scale!(spec::CSVRSpec, st::SimulationState, value::Real; filter::Filter=All()) =
    throw(ArgumentError("CSVR is not a per-particle stochastic thermostat."))
set_friction!(spec::CSVRSpec, value::Real) =
    throw(ArgumentError("CSVR has no Langevin friction coefficient. Use set_thermostat_timescale!."))
set_friction!(spec::CSVRSpec, st::SimulationState, value::Real; filter::Filter=All()) =
    throw(ArgumentError("CSVR has no Langevin friction coefficient."))
set_corr_time!(spec::CSVRSpec, value::Real) =
    throw(ArgumentError("CSVR has no OU correlation-time parameter."))
set_corr_time!(spec::CSVRSpec, st::SimulationState, value::Real; filter::Filter=All()) =
    throw(ArgumentError("CSVR has no OU correlation-time parameter."))

set_temperature!(spec::CSVRSpec{T}, dt::Real, temperature::Real) where {T<:AbstractFloat} =
    set_thermostat_temperature!(spec, temperature)
set_temperature!(spec::CSVRSpec{T}, st::SimulationState, dt::Real, temperature::Real; filter::Filter=All()) where {T<:AbstractFloat} =
    set_thermostat_temperature!(spec, st, temperature; filter=filter)

function set_temperature!(spec::CSVRSpec{T},
                          st::SimulationState,
                          dt::Real,
                          pairs::Pair{<:Filter,<:Real}...) where {T<:AbstractFloat}
    isempty(pairs) && return spec
    _csvr_resize_baths!(spec, st, length(pairs))
    ws = _thermostat_assign_temperature_partition!(spec, st, pairs, T, "CSVR")
    _csvr_reset_accumulators!(ws, T)
    ws.kinetic_initialized = false
    ws.dof_dirty = true
    SimulationCore._bump_param_version!(spec)
    return spec
end

set_temperature!(st::SimulationState, spec::CSVRSpec, dt::Real, pairs::Pair{<:Filter,<:Real}...) =
    set_temperature!(spec, st, dt, pairs...)
set_temperature!(spec::CSVRSpec, st::SimulationState, dt::Real, mapping::AbstractDict{<:Filter,<:Real}) =
    set_temperature!(spec, st, dt, collect(pairs(mapping))...)
set_temperature!(st::SimulationState, spec::CSVRSpec, dt::Real, mapping::AbstractDict{<:Filter,<:Real}) =
    set_temperature!(spec, st, dt, mapping)
