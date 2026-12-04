const IN_MEMORY_FIELDS = (:positions, :unwrapped_positions, :velocities, :forces, :energy, :virial)

"""
    InMemoryWriter(; every=nothing, schedule=nothing, fields=[:positions], observables=[], write_start=false)

Scheduled writer that keeps frames and/or sampled workflow observables in host
memory instead of a file, for analysis and debugging inside the same Julia
session. `fields` selects any of `$(join(map(repr, IN_MEMORY_FIELDS), ", "))`:

- per-particle data (`:positions`, `:unwrapped_positions`, `:velocities`,
  `:forces`) is stored in particle-id order, i.e. the order of the
  `ParticleSystem`, independent of the engine's spatial sorting;
- `:energy` stores the total kinetic and potential energy;
- `:virial` stores the total virial tensor.

`observables` accepts the same `obs` or `obs => [:field, ...]` entries as
[`TableWriter`](@ref) and [`GSDWriter`](@ref). When `observables` is non-empty
and `fields` is omitted, only the requested observables are recorded.

Velocities are not recorded for Brownian dynamics (overdamped motion has none).
Frames accumulate across stages and `run!` calls until `empty!(writer)`; read
them with [`recorded_data`](@ref).
"""
mutable struct InMemoryWriter <: Writer
    every
    schedule
    fields::Vector{Symbol}
    observables::Vector{Any}
    write_start::Bool
    steps::Vector{Int}
    data::Dict{Symbol,Any}                      # field => flat host Vector{T}, frame-major blocks
    obs_data::Dict{Tuple{Symbol,Symbol},Vector{Any}}
    n::Int                                      # particles per frame (0 until the first frame)
    dim::Int
    scratch::Any                                # host staging Vector{T} for device copies
end

function InMemoryWriter(; every=nothing,
                        schedule=nothing,
                        fields=nothing,
                        observables=Any[],
                        write_start::Bool=false)
    obs_list = Any[observables...]
    fields_norm = if fields === nothing
        isempty(obs_list) ? Symbol[:positions] : Symbol[]
    else
        unique!(Symbol[fields...])
    end
    (isempty(fields_norm) && isempty(obs_list)) &&
        throw(ArgumentError("InMemoryWriter needs at least one field or observable."))
    for f in fields_norm
        f in IN_MEMORY_FIELDS ||
            throw(ArgumentError("Unknown InMemoryWriter field :$f; use any of $(IN_MEMORY_FIELDS)."))
    end
    return InMemoryWriter(every, schedule, fields_norm, obs_list, write_start,
                          Int[], Dict{Symbol,Any}(), Dict{Tuple{Symbol,Symbol},Vector{Any}}(),
                          0, 0, nothing)
end

function Base.empty!(writer::InMemoryWriter)
    empty!(writer.steps)
    empty!(writer.data)
    empty!(writer.obs_data)
    writer.n = 0
    writer.dim = 0
    return writer
end

function _narrow_recorded_vector(v::Vector{Any})
    isempty(v) && return Any[]
    return identity.(v)
end

"""
    recorded_data(writer::InMemoryWriter) -> NamedTuple

Frames recorded so far. `step` holds the step of each frame. Per-particle
fields are `N × D × nframes` arrays (`data.positions[:, :, k]` is frame `k`,
rows in particle-id order), `energy` gives `kinetic_energy` and
`potential_energy` vectors, and `virial` is a `D × D × nframes` array. Any
recorded `observables` are exposed as per-observable `NamedTuple`s keyed by
`observable_name(obs)` (e.g. `data.pressure.pressure`, `data.pressure.volume`).
The arrays are copies; the writer keeps recording.
"""
function recorded_data(writer::InMemoryWriter)
    nframes = length(writer.steps)
    names = Symbol[:step]
    values = Any[copy(writer.steps)]
    for f in writer.fields
        buf = get(writer.data, f, nothing)
        if f === :energy
            e = buf === nothing ? Float64[] : buf
            push!(names, :kinetic_energy, :potential_energy)
            push!(values, e[1:2:end], e[2:2:end])
        elseif f === :virial
            push!(names, :virial)
            push!(values, buf === nothing ? zeros(0, 0, 0) : reshape(copy(buf), writer.dim, writer.dim, nframes))
        else
            push!(names, f)
            push!(values, buf === nothing ? zeros(0, 0, 0) : reshape(copy(buf), writer.n, writer.dim, nframes))
        end
    end
    if !isempty(writer.observables)
        reqs = _parse_writer_requests(writer.observables, "InMemoryWriter")
        obs_order = Symbol[]
        obs_fields = Dict{Symbol,Vector{Symbol}}()
        for req in reqs
            oname = observable_name(req.observable)
            if !haskey(obs_fields, oname)
                push!(obs_order, oname)
                obs_fields[oname] = Symbol[]
            end
            flist = obs_fields[oname]
            for fld in req.fields
                fld in flist || push!(flist, fld)
            end
        end
        colliding = Pair{Symbol,Any}[]
        for oname in obs_order
            flist = obs_fields[oname]
            fvals = map(fld -> _narrow_recorded_vector(get(writer.obs_data, (oname, fld), Any[])), flist)
            nt = NamedTuple{Tuple(flist)}(Tuple(fvals))
            if oname in names
                push!(colliding, oname => nt)
            else
                push!(names, oname)
                push!(values, nt)
            end
        end
        if !isempty(colliding)
            push!(names, :observables)
            push!(values, NamedTuple{Tuple(first.(colliding))}(Tuple(last.(colliding))))
        end
    end
    return NamedTuple{Tuple(names)}(Tuple(values))
end

_normalize_writer_requests(sim, writer::InMemoryWriter) =
    _parse_writer_requests(writer.observables, "InMemoryWriter")

writer_needs_energy(writer::InMemoryWriter) = :energy in writer.fields || :virial in writer.fields
writer_needs_unwrapped(writer::InMemoryWriter) =
    (:unwrapped_positions in writer.fields) || _observables_need_unwrapped(writer.observables)

_start_frame(writer::InMemoryWriter) = writer.write_start
_start_needs_forces(writer::InMemoryWriter) = :forces in writer.fields || :virial in writer.fields
_start_needs_virial(writer::InMemoryWriter) = :virial in writer.fields

_brownian_run(sim) = sim.lowlevel_integrator isa Union{SimulationCore.BrownianSpec,SimulationCore.EMSpec}

# Device arrays `cols` (one per dimension) appended as one N × D block in particle-id order.
function _record_particle_block!(buf::Vector{T}, cols, tag_host, scratch::Vector{T}) where {T}
    n = length(scratch)
    offset = length(buf)
    resize!(buf, offset + n * length(cols))
    for (d, col) in enumerate(cols)
        if eltype(col) === T
            copyto!(scratch, col)                # waits for the queued device work
        else
            copyto!(scratch, Array(col))
        end
        base = offset + (d - 1) * n
        if tag_host === nothing
            copyto!(buf, base + 1, scratch, 1, n)
        else
            @inbounds for k in 1:n               # slot k holds particle tag[k]
                buf[base + tag_host[k]] = scratch[k]
            end
        end
    end
    return buf
end

function _write_in_memory!(sim, ctx::WriterContext, step::Int)
    writer = ctx.writer::InMemoryWriter
    st = sim.state::SimulationState
    SimulationCore._engine_boundary!(st.engine, st)
    T = eltype(st.rx)
    n = length(st.rx)
    dim = st.rz === nothing ? 2 : 3
    if writer.n == 0
        writer.n = n
        writer.dim = dim
    elseif (writer.n, writer.dim) != (n, dim)
        throw(ArgumentError("InMemoryWriter recorded $(writer.n) particles in $(writer.dim)D; the state has $n in $(dim)D. Call empty!(writer) first."))
    end
    if !isempty(writer.fields)
        if !(writer.scratch isa Vector{T}) || length(writer.scratch) != n
            writer.scratch = Vector{T}(undef, n)
        end
        tag_host = st.tag === nothing ? nothing : Array(st.tag)
        buffer(f) = get!(() -> T[], writer.data, f)::Vector{T}
        for f in writer.fields
            if f === :positions
                _record_particle_block!(buffer(f), (st.rx, st.ry, st.rz)[1:dim], tag_host, writer.scratch)
            elseif f === :unwrapped_positions
                st.rx_unwrap === nothing &&
                    throw(ArgumentError("InMemoryWriter :unwrapped_positions requires unwrapped_positions=true in the simulation build."))
                _record_particle_block!(buffer(f), (st.rx_unwrap, st.ry_unwrap, st.rz_unwrap)[1:dim], tag_host, writer.scratch)
            elseif f === :velocities
                _brownian_run(sim) &&
                    throw(ArgumentError("InMemoryWriter :velocities is not defined for Brownian dynamics; drop the field."))
                _record_particle_block!(buffer(f), (st.vx, st.vy, st.vz)[1:dim], tag_host, writer.scratch)
            elseif f === :forces
                _record_particle_block!(buffer(f), (st.fx, st.fy, st.fz)[1:dim], tag_host, writer.scratch)
            elseif f === :energy
                st.energy_valid || SimulationCore.ensure_energies!(st)
                sim.lowlevel_integrator === nothing || SimulationCore._ensure_sample_buffers!(st, sim.lowlevel_integrator)
                push!(buffer(f), T(CUDA.mapreduce(Float64, +, st.Ekin; init=0.0)),
                                 T(CUDA.mapreduce(Float64, +, st.Epot; init=0.0)))
            elseif f === :virial
                st.energy_valid || SimulationCore.ensure_energies!(st)
                v = SimulationCore.virial_tensor(st)
                block = dim == 2 ? T[v.xx, v.xy, v.xy, v.yy] :
                    T[v.xx, v.xy, v.xz, v.xy, v.yy, v.yz, v.xz, v.yz, v.zz]
                append!(buffer(f), block)
            end
        end
    end
    if !isempty(ctx.requests)
        empty!(ctx.pending_snapshots)
        for req in ctx.requests
            sample = sample_observable(sim, req.observable; fields=req.fields, writer_ctx=ctx)
            oname = observable_name(req.observable)
            for fld in req.fields
                vec = get!(() -> Any[], writer.obs_data, (oname, fld))
                push!(vec, getproperty(sample, fld))
            end
        end
        _commit_writer_interval_snapshots!(sim, ctx)
    end
    push!(writer.steps, step)
    return ctx
end

function _write_writer_sample!(sim, ctx::WriterContext, ::InMemoryWriter, step::Int, time::Float64)
    return _write_in_memory!(sim, ctx, step)
end
