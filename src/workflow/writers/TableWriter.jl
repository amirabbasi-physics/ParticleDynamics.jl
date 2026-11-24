"""
    TableWriter(filename; every=nothing, schedule=nothing, observables=[], mode=:replace, delimiter=",", format=:scientific, append=false, style=:auto)

Scheduled text-table writer for workflow observables.
"""
@kwdef struct TableWriter <: Writer
    filename::String
    every = nothing
    schedule = nothing
    observables::Vector{Any} = Any[]
    mode::Symbol = :replace
    delimiter::String = ","
    format::Symbol = :scientific
    append::Bool = false
    style::Symbol = :auto
end

function TableWriter(filename::AbstractString;
                     every=nothing,
                     schedule=nothing,
                     observables=Any[],
                     mode::Symbol=:replace,
                     delimiter::AbstractString=",",
                     format::Symbol=:scientific,
                     append::Bool=false,
                     style::Symbol=:auto)
    return TableWriter(filename=String(filename),
                       every=every,
                       schedule=schedule,
                       observables=Any[observables...],
                       mode=mode,
                       delimiter=String(delimiter),
                       format=format,
                       append=append,
                       style=style)
end

function _validate_writer(writer::TableWriter)
    writer.mode in (:replace, :append) || throw(ArgumentError("TableWriter mode must be :replace or :append."))
    writer.format in (:scientific, :plain) || throw(ArgumentError("TableWriter format must be :scientific or :plain."))
    writer.style in (:auto, :csv, :log) || throw(ArgumentError("TableWriter style must be :auto, :csv, or :log."))
    return writer
end

_writer_append_mode(writer::TableWriter) = writer.append || writer.mode == :append

function _normalize_writer_requests(sim, writer::TableWriter)
    raw = isempty(writer.observables) ? Any[sim.observables...] : writer.observables
    isempty(raw) && throw(ArgumentError("TableWriter($(writer.filename)) requires at least one observable request."))
    return _parse_writer_requests(raw, "writer")
end

function _open_writer!(ctx::WriterContext, writer::TableWriter)
    ctx.handle === nothing || return ctx
    # Replacement applies once per prepared writer session, not once per stage.
    append = ctx.opened || _writer_append_mode(writer)
    path = writer.filename
    mkpath(dirname(path))
    header_exists = append && isfile(path) && filesize(path) > 0
    ctx.handle = open(path, append ? "a" : "w")
    ctx.header_written = header_exists
    ctx.opened = true
    return ctx
end

function _close_writer!(ctx::WriterContext, ::TableWriter)
    ctx.handle === nothing && return ctx
    close(ctx.handle)
    ctx.handle = nothing
    return ctx
end

function _format_table_value(writer::TableWriter, value)
    if value isa AbstractFloat
        return writer.format == :scientific ? @sprintf("%.7e", value) : string(value)
    elseif value isa Real
        return string(value)
    elseif value isa Symbol
        return String(value)
    elseif value === nothing
        return ""
    else
        return string(value)
    end
end

_table_style(writer::TableWriter) =
    writer.style == :auto ? (endswith(lowercase(writer.filename), ".log") ? :log : :csv) : writer.style

_titleize_label(label::AbstractString) =
    replace(uppercasefirst(replace(String(label), "_" => " ")), " Msd" => " MSD", " Vacf" => " VACF")
_titleize_label(label::Symbol) = _titleize_label(String(label))

function _workflow_group_name(obs)
    hasproperty(obs, :group) || return nothing
    group = getproperty(obs, :group)
    if group isa Group
        return group.name
    elseif group isa Symbol
        return group
    end
    return nothing
end

function _group_suffix(obs)
    name = _workflow_group_name(obs)
    name === nothing && return ""
    name == :all && return ""
    return " (" * String(name) * ")"
end

_log_field_label(obs::Observable, field) = _titleize_label(string(field)) * _group_suffix(obs)

function _log_field_label(obs::ThermodynamicObservable, field::Symbol)
    suffix = _group_suffix(obs)
    if field == :temperature
        return "Temperature" * suffix
    elseif field == :kinetic_energy
        return "E_kin" * suffix
    elseif field == :potential_energy
        return "E_pot" * suffix
    elseif field == :total_energy
        return "E_tot" * suffix
    elseif field == :virial
        return "virial" * suffix
    elseif field == :kinetic_energy_accumulated
        return "E_kin accum" * suffix
    elseif field == :potential_energy_accumulated
        return "E_pot accum" * suffix
    elseif field == :virial_accumulated
        return "virial accum" * suffix
    end
    return _titleize_label(field) * suffix
end

_log_field_label(::BathExchangeObservable, field::Symbol) =
    field == :heat ? "Bath Energy" :
    field == :entropy ? "Bath Entropy" :
    field == :entropy_production_rate ? "Entropy Production Rate" :
    field == :temperature_error ? "Temperature Error" :
    field == :extended_hamiltonian ? "Extended Hamiltonian" :
    field == :thermostat_kinetic ? "Thermostat Kinetic" :
    field == :thermostat_potential ? "Thermostat Potential" :
    _titleize_label(field)

function _log_field_label(obs::VirialObservable, field::Symbol)
    suffix = _group_suffix(obs)
    if field == :virial
        return "virial" * suffix
    elseif field == :virial_accumulated
        return "virial accum" * suffix
    end
    return _titleize_label(field) * suffix
end

function _log_collision_pair_label(pairkey, field::Symbol)
    text = replace(String(pairkey), "_" => "/")
    return field === :pair_counts ? text * " collision counts" : text * " collision rate"
end

_log_field_label(::CollisionObservable, field::Symbol) =
    field === :counts ? "collision counts" :
    field === :rate ? "collision rate" :
    field === :pair_counts ? "pair collision counts" :
    field === :pair_rates ? "pair collision rate" :
    _titleize_label(field)

function _log_field_label(obs::Union{MSDObservable,VACFObservable}, field::Symbol)
    suffix = _group_suffix(obs)
    return (
        field == :msd ? "MSD" * suffix :
        field == :vacf ? "VACF" * suffix :
        field == :elapsed_time ? "elapsed time" * suffix :
        field == :elapsed_steps ? "elapsed steps" * suffix :
        _titleize_label(field) * suffix
    )
end

function _append_log_columns!(headers::Vector{String}, values::Vector{Any}, sim,
                              obs::Observable, data, field)
    push!(headers, _log_field_label(obs, field))
    push!(values, getproperty(data, field))
    return nothing
end

function _append_log_columns!(headers::Vector{String}, values::Vector{Any}, sim,
                              obs::CollisionObservable, data, field::Symbol)
    if field === :pair_counts
        pair_counts = getproperty(data, :pair_counts)
        for key in _collision_pair_labels(sim)
            push!(headers, _log_collision_pair_label(key, :pair_counts))
            push!(values, get(pair_counts, key, Int64(0)))
        end
    elseif field === :pair_rates
        pair_rates = getproperty(data, :pair_rates)
        for key in _collision_pair_labels(sim)
            push!(headers, _log_collision_pair_label(key, :pair_rates))
            push!(values, get(pair_rates, key, 0.0))
        end
    else
        push!(headers, _log_field_label(obs, field))
        push!(values, getproperty(data, field))
    end
    return nothing
end

function _log_format_value(value)
    if value isa AbstractFloat
        return @sprintf("%.5e", value)
    elseif value isa Integer
        return string(value)
    elseif value isa Real
        return @sprintf("%.5e", Float64(value))
    elseif value isa Symbol
        return String(value)
    elseif value === nothing
        return ""
    else
        return string(value)
    end
end

function _center_text(text::AbstractString, width::Int)
    pad = max(0, width - length(text))
    left = pad ÷ 2
    right = pad - left
    return repeat(" ", left) * text * repeat(" ", right)
end

function _log_widths(headers::Vector{String})
    return [max(length(header), 13) + 2 for header in headers]
end

function _log_headers_and_values(sim, ctx::WriterContext, step::Int, time::Float64=_workflow_time(sim))
    headers = String["Time"]
    values = Any[time]
    empty!(ctx.pending_snapshots)
    for req in ctx.requests
        _reject_subgroup_global_virial(sim, req.observable, req.fields)
        _refresh_energies_for!(sim, req.observable, req.fields)
        data = _observable_data(sim, req.observable, req.fields; writer_ctx=ctx)
        for field in req.fields
            _append_log_columns!(headers, values, sim, req.observable, data, field)
        end
    end
    _commit_writer_interval_snapshots!(sim, ctx)
    return headers, String[_log_format_value(value) for value in values]
end

function _flatten_table_value(prefix::String, value)
    if value isa NamedTuple
        headers = String[]
        values = Any[]
        for name in keys(value)
            subheaders, subvalues = _flatten_table_value(string(prefix, ".", name), getproperty(value, name))
            append!(headers, subheaders)
            append!(values, subvalues)
        end
        return headers, values
    elseif value isa AbstractDict
        headers = String[]
        values = Any[]
        for key in sort!(collect(keys(value)); by=string)
            push!(headers, string(prefix, ".", key))
            push!(values, value[key])
        end
        return headers, values
    elseif value isa AbstractVector
        headers = [string(prefix, "[", i, "]") for i in eachindex(value)]
        values = collect(value)
        return headers, values
    else
        return [prefix], [value]
    end
end

function _csv_headers_and_values(sim, ctx::WriterContext, step::Int)
    writer = ctx.writer::TableWriter
    headers = String["step"]
    values = Any[step]
    empty!(ctx.pending_snapshots)
    for req in ctx.requests
        sample = sample_observable(sim, req.observable; fields=req.fields, writer_ctx=ctx)
        for field in req.fields
            prefix = string(observable_name(req.observable), ".", field)
            subheaders, subvalues = _flatten_table_value(prefix, getproperty(sample, field))
            append!(headers, subheaders)
            append!(values, subvalues)
        end
    end
    _commit_writer_interval_snapshots!(sim, ctx)
    return headers, String[_format_table_value(writer, value) for value in values]
end

function _table_headers_and_values(sim, ctx::WriterContext, step::Int, time::Float64=_workflow_time(sim))
    writer = ctx.writer::TableWriter
    if _table_style(writer) == :log
        return _log_headers_and_values(sim, ctx, step, time)
    end
    return _csv_headers_and_values(sim, ctx, step)
end

function _write_table!(sim, ctx::WriterContext, step::Int, time::Float64=_workflow_time(sim))
    writer = ctx.writer::TableWriter
    _open_writer!(ctx, writer)
    headers, values = _table_headers_and_values(sim, ctx, step, time)
    if !ctx.header_written
        if _table_style(writer) == :log
            widths = _log_widths(headers)
            println(ctx.handle, join((_center_text(header, widths[i]) for (i, header) in pairs(headers)), " | "))
        else
            println(ctx.handle, join(headers, writer.delimiter))
        end
        ctx.header = headers
        ctx.header_written = true
    end
    if _table_style(writer) == :log
        widths = _log_widths(headers)
        println(ctx.handle, join((_center_text(values[i], widths[i]) for i in eachindex(values)), " | "))
    else
        println(ctx.handle, join(values, writer.delimiter))
    end
    flush(ctx.handle)
    return ctx
end

function _write_writer_sample!(sim, ctx::WriterContext, ::TableWriter, step::Int, time::Float64)
    return _write_table!(sim, ctx, step, time)
end
