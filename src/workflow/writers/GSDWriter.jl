"""
    GSDWriter(filename; every=nothing, schedule=nothing, group=Group(:all, AllSelection()), write_start=true, mode=:replace, append=false, types=:automatic, diameter=:automatic, write_unwrapped=false, sync_on_write=true, write_forces=false, write_virial=false, observables=[])

Scheduled GSD trajectory writer for workflow simulations.
"""
@kwdef struct GSDWriter <: Writer
    filename::String
    every = nothing
    schedule = nothing
    group = nothing
    write_start::Bool = true
    mode::Symbol = :replace
    append::Bool = false
    types = :automatic
    diameter = :automatic
    write_unwrapped::Bool = false
    sync_on_write::Bool = true
    write_forces::Bool = false
    write_virial::Bool = false
    observables::Vector{Any} = Any[]
end

function GSDWriter(filename::AbstractString;
                   every=nothing,
                   schedule=nothing,
                   group=Group(:all, AllSelection()),
                   write_start::Bool=true,
                   mode::Symbol=:replace,
                   append::Bool=false,
                   types=:automatic,
                   diameter=:automatic,
                   write_unwrapped::Bool=false,
                   sync_on_write::Bool=true,
                   write_forces::Bool=false,
                   write_virial::Bool=false,
                   observables=Any[])
    return GSDWriter(filename=String(filename),
                     every=every,
                     schedule=schedule,
                     group=group,
                     write_start=write_start,
                     mode=mode,
                     append=append,
                     types=types,
                     diameter=diameter,
                     write_unwrapped=write_unwrapped,
                     sync_on_write=sync_on_write,
                     write_forces=write_forces,
                     write_virial=write_virial,
                     observables=Any[observables...])
end

function _validate_writer(writer::GSDWriter)
    writer.mode in (:replace, :append) || throw(ArgumentError("GSDWriter mode must be :replace or :append."))
    return writer
end

_writer_append_mode(writer::GSDWriter) = writer.append || writer.mode == :append

function _normalize_writer_requests(sim, writer::GSDWriter)
    return _parse_writer_requests(writer.observables, "GSDWriter")
end

writer_needs_energy(writer::GSDWriter) = writer.write_virial
writer_needs_unwrapped(writer::GSDWriter) =
    writer.write_unwrapped || _observables_need_unwrapped(writer.observables)

_start_frame(writer::GSDWriter) = writer.write_start
_start_needs_forces(writer::GSDWriter) = writer.write_forces || writer.write_virial
_start_needs_virial(writer::GSDWriter) = writer.write_virial

function _open_writer!(ctx::WriterContext, writer::GSDWriter)
    ctx.handle === nothing || return ctx
    # Replacement applies once per prepared writer session, not once per stage.
    append = ctx.opened || _writer_append_mode(writer)
    path = writer.filename
    mkpath(dirname(path))
    if !append && isfile(path)
        rm(path; force=true)
    end
    ctx.handle = gsd_open(path; append=append)
    ctx.opened = true
    return ctx
end

function _close_writer!(ctx::WriterContext, ::GSDWriter)
    ctx.handle === nothing && return ctx
    gsd_close(ctx.handle)
    ctx.handle = nothing
    return ctx
end

function _writer_types_names(sim, writer::GSDWriter)
    if writer.types === :automatic
        return isempty(sim.system.types) ? ["A"] : String.(sim.system.types)
    elseif writer.types isa AbstractVector
        return String.(collect(writer.types))
    else
        throw(ArgumentError("GSDWriter.types must be :automatic or an AbstractVector."))
    end
end

function _writer_diameter(sim, writer::GSDWriter)
    if writer.diameter !== :automatic
        return writer.diameter
    end
    if haskey(sim.system.metadata, :diameters)
        return sim.system.metadata[:diameters]
    elseif haskey(sim.system.metadata, :diameter)
        return sim.system.metadata[:diameter]
    else
        return nothing
    end
end

function _validate_gsd_group(sim, writer::GSDWriter)
    ref = writer.group
    ref === nothing && return nothing
    if ref isa Group
        ref.selection isa AllSelection || throw(ArgumentError("GSDWriter currently supports only all-particle writes."))
    elseif ref isa Symbol
        group = sim.groups[ref]
        group.selection isa AllSelection || throw(ArgumentError("GSDWriter currently supports only all-particle writes."))
    else
        throw(ArgumentError("GSDWriter.group must be a Group or Symbol."))
    end
    return nothing
end

function _append_observable_logs!(out::Vector{Pair{String,Vector{Float64}}}, prefix::String, value)
    if value isa Real
        push!(out, prefix => Float64[Float64(value)])
    elseif value isa AbstractVector{<:Real}
        push!(out, prefix => Float64.(collect(value)))
    elseif value isa AbstractDict
        for key in sort!(collect(keys(value)); by=string)
            _append_observable_logs!(out, string(prefix, "/", key), value[key])
        end
    elseif value isa NamedTuple
        for name in keys(value)
            _append_observable_logs!(out, string(prefix, "/", name), getproperty(value, name))
        end
    end
    return out
end

# Restart records and requested scalar observables written with every GSD frame.
function _writer_logs(sim, ctx::WriterContext)
    logs = Pair{String,Vector{Float64}}[]
    bctx = get(sim.metadata, :barostat_context, nothing)
    if bctx !== nothing
        push!(logs, "log/barostat/state" => barostat_state_record(sim))
    end
    if !isempty(ctx.requests)
        empty!(ctx.pending_snapshots)
        for req in ctx.requests
            sample = sample_observable(sim, req.observable; fields=req.fields, writer_ctx=ctx)
            obs_name = String(observable_name(req.observable))
            for field in req.fields
                _append_observable_logs!(logs, "log/observables/$(obs_name)/$(field)", getproperty(sample, field))
            end
        end
        _commit_writer_interval_snapshots!(sim, ctx)
    end
    return logs
end

_writer_logs(sim) = begin
    bctx = get(sim.metadata, :barostat_context, nothing)
    bctx === nothing ? () : ("log/barostat/state" => barostat_state_record(sim),)
end

function _write_gsd!(sim, ctx::WriterContext, step::Int)
    writer = ctx.writer::GSDWriter
    _open_writer!(ctx, writer)
    _validate_gsd_group(sim, writer)
    if sim.state !== nothing
        SimulationCore._engine_boundary!(sim.state.engine, sim.state)
    end
    write_gsd_frame!(
        ctx.handle,
        sim.state;
        diameter=_writer_diameter(sim, writer),
        types_names=_writer_types_names(sim, writer),
        step=step,
        write_forces=writer.write_forces,
        write_virial=writer.write_virial,
        write_unwrapped=writer.write_unwrapped,
        sync_on_write=writer.sync_on_write,
        logs=_writer_logs(sim, ctx),
    )
    return ctx
end

function _write_writer_sample!(sim, ctx::WriterContext, ::GSDWriter, step::Int, time::Float64)
    return _write_gsd!(sim, ctx, step)
end
