using Printf: @sprintf
using ..SimulationCore
using ..Writers: gsd_open, gsd_close, write_gsd_frame!, read_gsd_frame!

"""
    Writer

Abstract workflow output writer.

Custom subtypes participate in the workflow run loop through open multiple
dispatch by implementing:
- `_write_writer_sample!(sim, ctx, writer, step, time)`
and optionally specializing:
- `writer_needs_unwrapped(writer)`
- `writer_needs_energy(writer)`
- `_validate_writer(writer)`
- `_writer_schedule(writer)`
- `_normalize_writer_requests(sim, writer)`
- `_prepare_writer_context(sim, writer)`
- `_open_writer!(ctx, writer)`
- `_close_writer!(ctx, writer)`
- `_start_frame(writer)`, `_start_needs_forces(writer)`, `_start_needs_virial(writer)`
"""
abstract type Writer end

const _WriterRequest = NamedTuple{(:observable, :fields),Tuple{Observable,Vector{Symbol}}}

"""
    WriterContext

Per-simulation session state for a workflow [`Writer`](@ref), tracking its
normalized schedule, observable requests, open handle, and interval snapshots.
"""
mutable struct WriterContext
    writer::Writer
    schedule
    requests::Vector{_WriterRequest}
    handle
    header::Vector{String}
    header_written::Bool
    start_written::Bool
    needs_energy::Bool
    needs_interval_reset::Bool
    needs_energy_accumulation::Bool
    opened::Bool
    last_interval_time::Float64
    interval_snapshots::Dict{Any,Any}
    pending_snapshots::Dict{Any,Any}
end

const PreparedWriter = WriterContext

function _parse_writer_requests(raw, writer_label::AbstractString)
    requests = _WriterRequest[]
    for entry in raw
        if entry isa Pair
            obs = entry.first
            fields = _normalize_observable_fields(obs, entry.second)
        elseif entry isa Observable
            obs = entry
            fields = _normalize_observable_fields(obs, nothing)
        else
            throw(ArgumentError("Unsupported $(writer_label) observable request $(typeof(entry)). Use `observable` or `observable => [:field, ...]`."))
        end
        obs isa Observable || throw(ArgumentError("Writer requests must reference workflow Observable objects."))
        push!(requests, (observable=obs, fields=fields))
    end
    return requests
end

_validate_writer(writer::Writer) = writer

function _writer_schedule(writer::Writer)
    ev = hasproperty(writer, :every) ? getproperty(writer, :every) : nothing
    sc = hasproperty(writer, :schedule) ? getproperty(writer, :schedule) : nothing
    return normalize_schedule(every=ev, schedule=sc, default=Every(1))
end

function _writer_append_mode(writer::Writer)
    append_flag = hasproperty(writer, :append) && Bool(getproperty(writer, :append))
    mode_flag = hasproperty(writer, :mode) && getproperty(writer, :mode) == :append
    return append_flag || mode_flag
end

function _normalize_writer_requests(sim, writer::Writer)
    hasproperty(writer, :observables) || return _WriterRequest[]
    raw = getproperty(writer, :observables)
    raw === nothing && return _WriterRequest[]
    return _parse_writer_requests(raw, string(nameof(typeof(writer))))
end

function _observables_need_unwrapped(raw)
    raw === nothing && return false
    for entry in raw
        obs = entry isa Pair ? entry.first : entry
        obs isa Observable && _observable_needs_unwrapped(obs) && return true
    end
    return false
end

"""
    writer_needs_unwrapped(writer::Writer) -> Bool

Return `true` when `writer` (or any of its requested observables) requires
unwrapped particle position buffers on the simulation state.
"""
function writer_needs_unwrapped(writer::Writer)
    hasproperty(writer, :observables) || return false
    return _observables_need_unwrapped(getproperty(writer, :observables))
end

"""
    writer_needs_energy(writer::Writer) -> Bool

Return `true` when `writer` itself reads energy or virial buffers on scheduled
steps (independently of any observables it samples).
"""
writer_needs_energy(::Writer) = false
_writer_needs_energy(writer::Writer) = writer_needs_energy(writer)

_start_frame(writer::Writer) =
    hasproperty(writer, :write_start) ? Bool(getproperty(writer, :write_start)) : false
_start_needs_forces(::Writer) = false
_start_needs_virial(::Writer) = false

function _prepare_writer_context(sim, writer::Writer)
    _validate_writer(writer)
    requests = _normalize_writer_requests(sim, writer)
    schedule = _writer_schedule(writer)
    needs_energy = any(req -> observable_requires_energy(req.observable, req.fields), requests) ||
                   writer_needs_energy(writer)
    needs_interval_reset = any(req -> observable_has_interval_fields(req.observable, req.fields), requests)
    needs_energy_accum = any(req -> observable_needs_energy_accumulation(req.observable, req.fields), requests)
    now_t = _workflow_time(sim)
    return WriterContext(
        writer, schedule, requests, nothing, String[], false, false,
        needs_energy, needs_interval_reset, needs_energy_accum, false,
        now_t, Dict{Any,Any}(), Dict{Any,Any}(),
    )
end

function _open_writer!(ctx, ::Writer)
    ctx.opened = true
    return ctx
end
_open_writer!(ctx::WriterContext) = _open_writer!(ctx, ctx.writer)

function _write_writer_sample!(sim, ctx, writer::Writer, step, time)
    throw(MethodError(_write_writer_sample!, (sim, ctx, writer, step, time)))
end

function _write_writer!(sim, ctx::WriterContext, step::Int)
    return _write_writer_sample!(sim, ctx, ctx.writer, step, _workflow_time(sim))
end

function _close_writer!(ctx, ::Writer)
    ctx.handle = nothing
    return ctx
end
_close_writer!(ctx::WriterContext) = _close_writer!(ctx, ctx.writer)

function _writer_interval_elapsed(sim, ctx::WriterContext)
    dt = _current_dt(sim)
    current_time = _workflow_time(sim)
    elapsed = current_time - ctx.last_interval_time
    return elapsed > 0 ? elapsed : dt
end

function _commit_writer_interval_snapshots!(sim, ctx::WriterContext)
    if !isempty(ctx.pending_snapshots)
        for (k, v) in ctx.pending_snapshots
            ctx.interval_snapshots[k] = v
        end
        empty!(ctx.pending_snapshots)
    end
    if ctx.needs_interval_reset
        ctx.last_interval_time = _workflow_time(sim)
    end
    return ctx
end

function _reset_writer_interval_snapshots!(sim)
    t = _workflow_time(sim)
    for ctx in _writer_contexts(sim)
        empty!(ctx.interval_snapshots)
        empty!(ctx.pending_snapshots)
        ctx.last_interval_time = t
    end
    return sim
end

function _sync_writer_interval_references_on_step_reset!(sim, new_step::Int, new_time::Float64)
    for ctx in _writer_contexts(sim)
        ctx.last_interval_time = new_time
        if new_step == 0 && schedule_matches_initial(ctx.schedule, 0) && !_start_frame(ctx.writer)
            ctx.start_written = false
        end
    end
    return sim
end

function _any_writer_needs_energy_accumulation(sim)
    for ctx in _writer_contexts(sim)
        ctx.needs_energy_accumulation && return true
    end
    return false
end

function prepare_writers!(sim)
    previous = _writer_contexts(sim)
    contexts = WriterContext[]
    tracked_groups = Dict{Any,NamedTuple{(:group, :ekin, :epot, :virial),Tuple{Any,Bool,Bool,Bool}}}()
    for writer in sim.writers
        ctx = _prepare_writer_context(sim, writer)
        for req in ctx.requests
            _ensure_observable_context!(sim, req.observable)
            if observable_needs_energy_accumulation(req.observable, req.fields) && hasproperty(req.observable, :group)
                g = getproperty(req.observable, :group)
                gkey = _workflow_group_key(g)
                prev_info = get(tracked_groups, gkey, (group=g, ekin=false, epot=false, virial=false))
                tracked_groups[gkey] = (
                    group = g,
                    ekin = prev_info.ekin || (:kinetic_energy_accumulated in req.fields),
                    epot = prev_info.epot || (:potential_energy_accumulated in req.fields),
                    virial = prev_info.virial || (:virial_accumulated in req.fields),
                )
            end
        end
        old_index = findfirst(old -> old.writer === writer, previous)
        if old_index !== nothing
            old = previous[old_index]
            ctx.handle = old.handle
            ctx.header = old.header
            ctx.header_written = old.header_written
            ctx.start_written = old.start_written
            ctx.opened = old.opened
            ctx.last_interval_time = old.last_interval_time
            merge!(ctx.interval_snapshots, old.interval_snapshots)
        end
        push!(contexts, ctx)
    end
    for old in previous
        any(ctx -> ctx.writer === old.writer, contexts) || _close_writer!(old, old.writer)
    end
    sim.metadata[:workflow_writer_contexts] = contexts
    sim.metadata[:workflow_accum_tracked_groups] = tracked_groups
    return sim
end

function _writer_contexts(sim)
    return get(sim.metadata, :workflow_writer_contexts, WriterContext[])
end

function close_writers!(sim)
    for ctx in _writer_contexts(sim)
        _close_writer!(ctx, ctx.writer)
    end
    return sim
end

function write_initial_frames!(sim)
    st = sim.state
    st === nothing && return sim
    for ctx in _writer_contexts(sim)
        writer = ctx.writer
        initial_sched = (st.step == 0) && schedule_matches_initial(ctx.schedule, 0)
        if (_start_frame(writer) || initial_sched) && !ctx.start_written
            if _start_needs_forces(writer)
                spring = SimulationCore._freeze_active!(st) && st.freeze_mode == SimulationCore.FREEZE_SPRING
                SimulationCore.evaluate_current_configuration!(st, _start_needs_virial(writer); freeze_spring=spring)
            elseif ctx.needs_energy && !st.energy_valid
                SimulationCore.ensure_energies!(st)
            end
            _write_writer!(sim, ctx, st.step)
            ctx.start_written = true
        end
    end
    return sim
end

function write_scheduled_outputs!(sim, step::Int)
    wrote_any = false
    interval_consumed = false
    for ctx in _writer_contexts(sim)
        schedule_matches(ctx.schedule, step) || continue
        _write_writer!(sim, ctx, step)
        wrote_any = true
        interval_consumed |= ctx.needs_interval_reset
    end
    return (wrote_any=wrote_any, interval_consumed=interval_consumed)
end

function active_writer_requires_energy(sim, step::Int)
    for ctx in _writer_contexts(sim)
        schedule_matches(ctx.schedule, step) || continue
        ctx.needs_energy && return true
    end
    return false
end
