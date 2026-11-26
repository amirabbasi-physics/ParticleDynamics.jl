using CUDA
using ..SimulationCore
using ..Collisions

"""
    Observable

Abstract workflow observable descriptor.

Custom subtypes can plug into the workflow lifecycle by implementing:
- `observable_default_fields(obs)`
- `_observable_data(sim, obs, fields; writer_ctx=nothing)`
and optionally overriding:
- `observable_name(obs)`
- `_observable_needs_unwrapped(obs)`
- `_observable_field_requires_energy(obs, field)`
- `_observable_field_is_interval(obs, field)`
- `_observable_field_needs_energy_accumulation(obs, field)`
- `_observable_field_uses_virial(obs, field)`
- `_prepare_observable!(sim, obs, ctx)`
- `_reset_observable!(sim, obs, ctx)`
"""
abstract type Observable end

observable_name(obs::Observable) =
    hasproperty(obs, :name) ? getproperty(obs, :name) : Symbol(nameof(typeof(obs)))

observable_default_fields(::Observable) = ()

_observable_needs_unwrapped(::Observable) = false
_observable_field_requires_energy(::Observable, field) = false
_observable_field_is_interval(::Observable, field) = false
_observable_field_needs_energy_accumulation(::Observable, field) = false
_observable_field_uses_virial(::Observable, field) = false

_prepare_observable!(sim, ::Observable, ctx) = ctx
_reset_observable!(sim, ::Observable, ctx) = ctx

function _observable_data(sim, obs::Observable, fields=observable_default_fields(obs); writer_ctx=nothing)
    throw(MethodError(_observable_data, (sim, obs, fields)))
end

function observable_requires_energy(obs::Observable, fields::AbstractVector{Symbol})
    return any(field -> _observable_field_requires_energy(obs, field), fields)
end

function observable_has_interval_fields(obs::Observable, fields::AbstractVector{Symbol})
    return any(field -> _observable_field_is_interval(obs, field), fields)
end

function observable_needs_energy_accumulation(obs::Observable, fields::AbstractVector{Symbol})
    return any(field -> _observable_field_needs_energy_accumulation(obs, field), fields)
end

_workflow_group_key(group::Group) = (group.domain, group.name)
_workflow_group_key(group::Symbol) = (:particles, group)
_workflow_group_key(group) = group

_observable_key(obs::Observable) = (
    Symbol(nameof(typeof(obs))),
    observable_name(obs),
    hasproperty(obs, :group) ? _workflow_group_key(getproperty(obs, :group)) : nothing,
)

function _ensure_observable_registry!(sim)
    return get!(sim.metadata, :workflow_observables) do
        Dict{Any,Dict{Symbol,Any}}()
    end
end

_workflow_time(sim) = get(sim.metadata, :workflow_time, sim.state === nothing ? 0.0 : Float64(sim.state.step) * _current_dt(sim))

function _set_interval_reference!(sim)
    sim.metadata[:workflow_interval_reference_step] = sim.state === nothing ? 0 : sim.state.step
    sim.metadata[:workflow_interval_reference_time] = _workflow_time(sim)
    return sim
end

function _interval_elapsed(sim)
    dt = _current_dt(sim)
    current_time = _workflow_time(sim)
    reference_time = get(sim.metadata, :workflow_interval_reference_time, current_time - dt)
    elapsed = current_time - reference_time
    return elapsed > 0 ? elapsed : dt
end

function _current_dt(sim)
    if sim.integrator !== nothing && hasproperty(sim.integrator, :dt)
        return Float64(sim.integrator.dt)
    elseif sim.state !== nothing
        return Float64(sim.state.dt)
    else
        return 0.0
    end
end

_is_3d_state(st::SimulationState) = st.rz !== nothing
_state_dimension(st::SimulationState) = _is_3d_state(st) ? 3 : 2

function _position_views(st::SimulationState)
    rx = st.rx_unwrap === nothing ? st.rx : st.rx_unwrap
    ry = st.ry_unwrap === nothing ? st.ry : st.ry_unwrap
    rz = if st.rz === nothing
        nothing
    elseif st.rz_unwrap === nothing
        st.rz
    else
        st.rz_unwrap
    end
    return rx, ry, rz
end

function _group_filter(sim, ref)
    materialized = get(sim.metadata, :materialized_groups, nothing)
    materialized === nothing && throw(ArgumentError("Workflow groups are not prepared. Call prepare!(sim) first."))
    if ref isa Group
        return get(materialized, ref.name) do
            materialize_group(sim.system, ref)
        end
    elseif ref isa Symbol
        return get(materialized, ref) do
            throw(ArgumentError("Unknown workflow group $(ref)."))
        end
    else
        throw(ArgumentError("Workflow observables require a Group or Symbol group reference; got $(typeof(ref))."))
    end
end

function _group_count(sim, filter)
    st = sim.state::SimulationState
    return Filters.count(st, filter)
end

function _ensure_observable_context!(sim, obs::Observable)
    registry = _ensure_observable_registry!(sim)
    key = _observable_key(obs)
    ctx = get!(registry, key) do
        Dict{Symbol,Any}(:observable => obs)
    end
    if sim.state !== nothing
        _prepare_observable!(sim, obs, ctx)
    end
    return ctx
end

function prepare_observables!(sim, observables=sim.observables)
    for obs in observables
        _ensure_observable_context!(sim, obs)
    end
    _set_interval_reference!(sim)
    return sim
end

# The engine reorders particle storage (slot k holds particle `st.tag[k]`), so
# references kept across steps are stored in particle-id order and gathered back
# into the current slot order when evaluated.
_by_particle_id(st, x) = x === nothing ? nothing : (st.tag === nothing ? copy(x) : (y = similar(x); y[st.tag] = x; y))
_in_slot_order(st, ref) = ref === nothing ? nothing : (st.tag === nothing ? ref : ref[st.tag])

function _filter_sum_f64(src::CuArray{T,1}, st::SimulationState, filter) where {T<:Real}
    if filter isa Filters.All
        return CUDA.mapreduce(Float64, +, src; init=0.0)
    end
    sel = Filters.selection(st, filter)
    N = length(sel.device)
    N == 0 && return 0.0
    tmp = CuArray{T}(undef, N)
    threads = min(256, N)
    blocks = cld(N, threads)
    k = CUDA.@cuda launch=false Filters._gather_kernel!(tmp, src, sel.device)
    CUDA.@sync k(tmp, src, sel.device; threads, blocks)
    return CUDA.mapreduce(Float64, +, tmp; init=0.0)
end

function _frozen_hold_count(st::SimulationState, filter)
    (st.freeze_mode == SimulationCore.FREEZE_HOLD && st.freeze_mask !== nothing) || return 0
    SimulationCore._freeze_active!(st) || return 0
    frozen_flags = Int32.(st.freeze_mask .!= UInt8(0))
    return Int(Filters.sum(frozen_flags, st, filter))
end

function _ensure_interval_ledger!(sim)
    return get!(sim.metadata, :workflow_interval_ledger) do
        Dict{Symbol,Any}(
            :bath_heat => 0.0,
            :bath_entropy => 0.0,
            :coll_counts => Int64[],
            :group_ekin => Dict{Any,Float64}(),
            :group_epot => Dict{Any,Float64}(),
            :group_virial => Dict{Any,Float64}(),
        )
    end
end

function _clear_interval_ledger!(sim)
    ledger = _ensure_interval_ledger!(sim)
    ledger[:bath_heat] = 0.0
    ledger[:bath_entropy] = 0.0
    empty!(ledger[:coll_counts])
    empty!(ledger[:group_ekin])
    empty!(ledger[:group_epot])
    empty!(ledger[:group_virial])
    return ledger
end

function _zero_gpu_interval_buffers!(sim)
    st = sim.state
    st === nothing && return sim
    T = eltype(st.rx)
    fill!(st.Epot_accum, zero(T))
    fill!(st.Ekin_accum, zero(T))
    fill!(st.virial_accum, zero(T))
    fill!(st.virial_tensor_accum, zero(T))
    fill!(st.virial_global_accum, zero(T))
    st.rigid_water === nothing || fill!(st.rigid_water.virial_accum, zero(T))
    st.constraint_clusters === nothing || fill!(st.constraint_clusters.virial_accum, zero(T))
    if sim.lowlevel_integrator !== nothing
        SimulationCore.reset_bath_exchange_accumulators!(st, sim.lowlevel_integrator)
    else
        fill!(st.dq, zero(T))
        fill!(st.dU, zero(T))
    end
    if st.coll_enabled
        Collisions.collisions_reset_counts!(st)
    end
    _set_interval_reference!(sim)
    return sim
end

function _flush_and_reset_interval_buffers!(sim)
    st = sim.state
    st === nothing && return sim
    ledger = _ensure_interval_ledger!(sim)
    # Flush bath exchange accumulators
    if sim.lowlevel_integrator !== nothing
        bath_raw = SimulationCore._collect_bath_observables(sim.lowlevel_integrator, st)
        if hasproperty(bath_raw, :bath_heat_total)
            ledger[:bath_heat] = Float64(ledger[:bath_heat]) + Float64(bath_raw.bath_heat_total)
        end
        if hasproperty(bath_raw, :bath_entropy_total)
            ledger[:bath_entropy] = Float64(ledger[:bath_entropy]) + Float64(bath_raw.bath_entropy_total)
        end
    end
    # Flush collision counts
    if st.coll_enabled
        counts = Collisions.collisions_read_counts!(st)
        acc = ledger[:coll_counts]::Vector{Int64}
        if length(acc) < length(counts)
            old_len = length(acc)
            resize!(acc, length(counts))
            @inbounds for i in (old_len + 1):length(counts)
                acc[i] = Int64(0)
            end
        end
        @inbounds for i in eachindex(counts)
            acc[i] += Int64(counts[i])
        end
    end
    # Flush group accumulated energy/virial buffers for any group tracked by writers
    tracked_groups = get(sim.metadata, :workflow_accum_tracked_groups, nothing)
    if tracked_groups !== nothing
        ge = ledger[:group_ekin]::Dict{Any,Float64}
        gp = ledger[:group_epot]::Dict{Any,Float64}
        gv = ledger[:group_virial]::Dict{Any,Float64}
        for (gkey, info) in tracked_groups
            filter = _group_filter(sim, info.group)
            n = _group_count(sim, filter)
            if info.ekin
                ge[gkey] = get(ge, gkey, 0.0) + _filter_sum_f64(st.Ekin_accum, st, filter)
            end
            if info.epot
                gp[gkey] = get(gp, gkey, 0.0) + _filter_sum_f64(st.Epot_accum, st, filter)
            end
            if info.virial
                gv[gkey] = get(gv, gkey, 0.0) + _group_virial(st, filter, n, true)
            end
        end
    end
    return _zero_gpu_interval_buffers!(sim)
end

function _reset_interval_buffers!(sim)
    _clear_interval_ledger!(sim)
    _zero_gpu_interval_buffers!(sim)
    _reset_writer_interval_snapshots!(sim)
    return sim
end

"""
    reset_observables!(sim) -> sim

Start a new observation interval: zero the accumulated energies, virials,
bath-exchange sums and collision counts, and take the current step as the
reference for interval averages and for MSD and VACF observables.
"""
function reset_observables!(sim)
    _reset_interval_buffers!(sim)
    registry = get(sim.metadata, :workflow_observables, Dict{Any,Dict{Symbol,Any}}())
    for ctx in values(registry)
        obs = ctx[:observable]
        _reset_observable!(sim, obs, ctx)
    end
    return sim
end

# Per-particle virial sum of a group. The global (reciprocal electrostatic)
# virial has no per-particle decomposition: it is added for groups covering
# every particle, and the value is NaN for strict subgroups (requests for it
# are rejected in `sample_observable`).
function _group_virial(st::SimulationState, filter, n::Integer, accumulated::Bool)
    local_sum = _filter_sum_f64(accumulated ? st.virial_accum : st.virial, st, filter)
    if st.rigid_water !== nothing || st.constraint_clusters !== nothing
        n == length(st.rx) || return NaN
        local_sum += Float64(SimulationCore.constraint_virial_trace(st; accumulated))
    end
    SimulationCore.has_global_virial(st) || return local_sum
    n == length(st.rx) || return NaN
    return local_sum + Float64(SimulationCore.global_virial_trace(st; accumulated=accumulated))
end

# Energies/virials sampled from stale buffers would silently describe earlier
# coordinates; refresh them for the current configuration first.
function _refresh_energies_for!(sim, obs::Observable, fields)
    st = sim.state::SimulationState
    st.energy_valid && return nothing
    fields_sym = collect(Symbol, fields)
    observable_requires_energy(obs, fields_sym) || return nothing
    SimulationCore.ensure_energies!(st)
    return nothing
end

function _reject_subgroup_global_virial(sim, obs::Observable, fields)
    st = sim.state::SimulationState
    (SimulationCore.has_global_virial(st) || st.rigid_water !== nothing || st.constraint_clusters !== nothing) || return nothing
    hasproperty(obs, :group) || return nothing
    any(field -> _observable_field_uses_virial(obs, field), fields) || return nothing
    filter = _group_filter(sim, getproperty(obs, :group))
    _group_count(sim, filter) == length(st.rx) && return nothing
    throw(ArgumentError("Observable $(observable_name(obs)) requests a subgroup virial, but electrostatic or rigid-water virials require a whole-system group. Use all particles or omit the virial fields."))
end

function _normalize_observable_fields(obs::Observable, fields)
    if fields === nothing
        return collect(Symbol, observable_default_fields(obs))
    end
    host = Symbol.(collect(fields))
    isempty(host) && throw(ArgumentError("Observable field list must not be empty."))
    return host
end

function sample_observable(sim, obs::Observable; fields=nothing, writer_ctx=nothing)
    sim.state === nothing && throw(ArgumentError("Workflow observables require a prepared SimulationState."))
    selected = _normalize_observable_fields(obs, fields)
    _reject_subgroup_global_virial(sim, obs, selected)
    _refresh_energies_for!(sim, obs, selected)
    data = _observable_data(sim, obs, selected; writer_ctx=writer_ctx)
    values = map(field -> begin
        hasproperty(data, field) || throw(ArgumentError("Observable $(observable_name(obs)) does not provide field $(field)."))
        getproperty(data, field)
    end, selected)
    return NamedTuple{Tuple(selected)}(values)
end
