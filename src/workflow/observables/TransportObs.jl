"""
    MSDObservable(group; name=:msd, reference=:start)

Mean-squared-displacement observable for a workflow group.
"""
@kwdef struct MSDObservable <: Observable
    group
    name::Symbol = :msd
    reference = :start
end
MSDObservable(group; name::Symbol=:msd, reference=:start) = MSDObservable(group=group, name=name, reference=reference)

"""
    VACFObservable(group; name=:vacf, reference=:start)

Velocity-autocorrelation observable for a workflow group.
"""
@kwdef struct VACFObservable <: Observable
    group
    name::Symbol = :vacf
    reference = :start
end
VACFObservable(group; name::Symbol=:vacf, reference=:start) = VACFObservable(group=group, name=name, reference=reference)

observable_default_fields(::MSDObservable) = (:msd, :elapsed_time, :elapsed_steps)
observable_default_fields(::VACFObservable) = (:vacf, :elapsed_time, :elapsed_steps)

_observable_needs_unwrapped(::MSDObservable) = true

function _refresh_reference_observable!(sim, obs::MSDObservable, ctx::Dict{Symbol,Any})
    st = sim.state
    st === nothing && return ctx
    rx, ry, rz = _position_views(st)
    ctx[:reference_step] = st.step
    ctx[:reference_time] = _workflow_time(sim)
    ctx[:reference_rx] = _by_particle_id(st, rx)
    ctx[:reference_ry] = _by_particle_id(st, ry)
    ctx[:reference_rz] = _by_particle_id(st, rz)
    return ctx
end

function _refresh_reference_observable!(sim, obs::VACFObservable, ctx::Dict{Symbol,Any})
    st = sim.state
    st === nothing && return ctx
    ctx[:reference_step] = st.step
    ctx[:reference_time] = _workflow_time(sim)
    ctx[:reference_vx] = _by_particle_id(st, st.vx)
    ctx[:reference_vy] = _by_particle_id(st, st.vy)
    ctx[:reference_vz] = _by_particle_id(st, st.vz)
    return ctx
end

function _prepare_observable!(sim, obs::Union{MSDObservable,VACFObservable}, ctx::Dict{Symbol,Any})
    if !haskey(ctx, :reference_step)
        _refresh_reference_observable!(sim, obs, ctx)
    end
    return ctx
end

function _reset_observable!(sim, obs::Union{MSDObservable,VACFObservable}, ctx::Dict{Symbol,Any})
    return _refresh_reference_observable!(sim, obs, ctx)
end

function _msd_data(sim, obs::MSDObservable,
                   fields=observable_default_fields(obs);
                   writer_ctx=nothing)
    st = sim.state
    st === nothing && throw(ArgumentError("MSDObservable requires a prepared SimulationState."))
    ctx = _ensure_observable_context!(sim, obs)
    filter = _group_filter(sim, obs.group)
    count = _group_count(sim, filter)
    count == 0 && throw(ArgumentError("MSDObservable group $(observable_name(obs)) selects no particles."))
    rx, ry, rz = _position_views(st)
    x0, y0, z0 = (_in_slot_order(st, ctx[k]) for k in (:reference_rx, :reference_ry, :reference_rz))
    dr2 = if rz === nothing
        (rx .- x0).^2 .+ (ry .- y0).^2
    else
        (rx .- x0).^2 .+ (ry .- y0).^2 .+ (rz .- z0).^2
    end
    elapsed_steps = st.step - get(ctx, :reference_step, st.step)
    elapsed_time = _workflow_time(sim) - get(ctx, :reference_time, _workflow_time(sim))
    return (
        msd = _filter_sum_f64(dr2, st, filter) / count,
        elapsed_time = elapsed_time,
        elapsed_steps = elapsed_steps,
    )
end

function _vacf_data(sim, obs::VACFObservable,
                    fields=observable_default_fields(obs);
                    writer_ctx=nothing)
    st = sim.state
    st === nothing && throw(ArgumentError("VACFObservable requires a prepared SimulationState."))
    ctx = _ensure_observable_context!(sim, obs)
    filter = _group_filter(sim, obs.group)
    count = _group_count(sim, filter)
    count == 0 && throw(ArgumentError("VACFObservable group $(observable_name(obs)) selects no particles."))
    vx0, vy0, vz0 = (_in_slot_order(st, ctx[k]) for k in (:reference_vx, :reference_vy, :reference_vz))
    corr = if st.vz === nothing
        st.vx .* vx0 .+ st.vy .* vy0
    else
        st.vx .* vx0 .+ st.vy .* vy0 .+ st.vz .* vz0
    end
    elapsed_steps = st.step - get(ctx, :reference_step, st.step)
    elapsed_time = _workflow_time(sim) - get(ctx, :reference_time, _workflow_time(sim))
    return (
        vacf = _filter_sum_f64(corr, st, filter) / count,
        elapsed_time = elapsed_time,
        elapsed_steps = elapsed_steps,
    )
end

_observable_data(sim, obs::MSDObservable, fields=observable_default_fields(obs); writer_ctx=nothing) =
    _msd_data(sim, obs, fields; writer_ctx=writer_ctx)
_observable_data(sim, obs::VACFObservable, fields=observable_default_fields(obs); writer_ctx=nothing) =
    _vacf_data(sim, obs, fields; writer_ctx=writer_ctx)
