# -----------------------------------------------------------------------------
# Rich GSD frame containers
# -----------------------------------------------------------------------------
"""
Structured topological information decoded from a GSD frame.

Each field is a `NamedTuple` describing the corresponding collection and
contains both the original 0-based data (`group0`, `typeid0`) and the
converted 1-based indices (`group`, `typeid`) that can be passed directly to
ParticleDynamics utilities such as `BondedForces.build_bondlist`.
"""
struct GSDTopology
    bonds::NamedTuple
    angles::NamedTuple
    dihedrals::NamedTuple
    impropers::NamedTuple
    constraints::NamedTuple
    special_pairs::NamedTuple
end

"""
Container returned by `read_gsd_frame!`.

Behaves like the legacy tuple `(step, rx, ry, rz, vx, vy, vz, typeid, types, box, force)`
when destructured/iterated, while exposing richer metadata via fields:

- `step`, `N`, `D`, `box`: configuration metadata.
- `rx`, `ry`, `rz`, `vx`, `vy`, `vz`: particle state vectors (host arrays).
- `typeid`, `types`: 1-based ids and type names.
- `forceM`: optional force matrix (N×3, same precision as positions).
- `particle_properties`: dictionary with optional particle properties
  (mass, charge, diameter, body, orientation, etc) converted to sensible
  Julia arrays. When present, custom force/virial chunks are also exposed as
  `:force` and `:virial`; other `particles/property/*` chunks appear under the
  `:property` key.
- `per_type_properties`: dictionary for `particles/type_*` chunks
  (e.g. `:shapes` for per-type shape JSON blobs).
- `topology`: a `GSDTopology` with bonds/angles/… converted to 1-based indices.
- `configuration`: hierarchical `NamedTuple` combining metadata, particle data,
  topology and any extra configuration chunks for convenience.
"""
struct GSDFrameData{T<:AbstractFloat}
    step::Int
    N::Int
    D::Int
    rx::Vector{T}
    ry::Vector{T}
    rz::Union{Nothing,Vector{T}}
    vx::Vector{T}
    vy::Vector{T}
    vz::Union{Nothing,Vector{T}}
    typeid::Vector{Int32}
    types::Vector{String}
    box::Union{Tuple{T,T},Tuple{T,T,T}}
    forceM::Union{Nothing,Matrix{T}}
    particle_properties::Dict{Symbol,Any}
    per_type_properties::Dict{Symbol,Any}
    topology::GSDTopology
    configuration::NamedTuple
end

# -- Legacy tuple compatibility ------------------------------------------------
Base.length(::GSDFrameData) = 11
Base.eltype(::Type{GSDFrameData}) = Any

function Base.iterate(f::GSDFrameData{T}) where {T}
    return (f.step, 2)
end

function Base.iterate(f::GSDFrameData{T}, state::Int) where {T}
    if state == 2
        return (f.rx, 3)
    elseif state == 3
        return (f.ry, 4)
    elseif state == 4
        return (f.rz, 5)
    elseif state == 5
        return (f.vx, 6)
    elseif state == 6
        return (f.vy, 7)
    elseif state == 7
        return (f.vz, 8)
    elseif state == 8
        return (f.typeid, 9)
    elseif state == 9
        return (f.types, 10)
    elseif state == 10
        return (f.box, 11)
    elseif state == 11
        return (f.forceM, 12)
    else
        return nothing
    end
end

Base.Tuple(f::GSDFrameData) = (f.step, f.rx, f.ry, f.rz, f.vx, f.vy, f.vz,
                               f.typeid, f.types, f.box, f.forceM)

# =======================================================================
# GSD handle management (GSDFiles, HOOMD schema)
# =======================================================================

function _read_full_gsd_header(io::IO)
    seek(io, 0)
    magic = read(io, UInt64)
    magic == GSDFiles.GSD_MAGIC || throw(ArgumentError("Invalid GSD magic in append mode"))
    index_location = read(io, UInt64)
    index_allocated_entries = read(io, UInt64)
    namelist_location = read(io, UInt64)
    namelist_allocated_entries = read(io, UInt64)
    schema_version = read(io, UInt32)
    gsd_version = read(io, UInt32)
    application = ntuple(_ -> read(io, UInt8), 64)
    schema = ntuple(_ -> read(io, UInt8), 64)
    reserved = ntuple(_ -> read(io, UInt8), 80)
    return GSDFiles.Header(
        magic,
        index_location,
        index_allocated_entries,
        namelist_location,
        namelist_allocated_entries,
        schema_version,
        gsd_version,
        application,
        schema,
        reserved,
    )
end

function _append_handle(path::AbstractString)
    reader = GSDFiles.open_read(path)
    try
        names = copy(reader.names)
        index = copy(reader.index)
        nframes = GSDFiles.nframes(reader)
        name_to_id = Dict{String,UInt16}(name => UInt16(i - 1) for (i, name) in enumerate(names))
        names_blob = UInt8[]
        for name in names
            append!(names_blob, codeunits(name))
            push!(names_blob, 0x00)
        end

        io = open(path, "r+")
        try
            header = _read_full_gsd_header(io)
            writer = GSDFiles.GSDWriter(io, header, index, name_to_id, names_blob, UInt64(nframes))
            return GSDFiles.open_gsd(writer)
        catch
            close(io)
            rethrow()
        end
    finally
        GSDFiles.close(reader)
    end
end

"""
    gsd_open(path; application="ParticleDynamics", schema="hoomd", append=false)

Open a GSD trajectory for appending frames. Used extensively in `examples/`.
By default this starts a fresh file. Set `append=true` to continue writing
frames into an existing file without truncating it. Call [`gsd_close`](@ref)
when finished or use the do-block form.
"""
function gsd_open(path::AbstractString; application="ParticleDynamics", schema="hoomd", schema_version=(1,4), append::Bool=false)
    mkpath(dirname(path))
    if append && isfile(path) && filesize(path) > 0
        return _append_handle(path)
    end
    w = GSDFiles.GSDWriter(path; application, schema, schema_version)
    h = GSDFiles.open_gsd(w)
    return h
end

"""
    gsd_open(f::Function, path; kwargs...)

Convenience do-block form that guarantees the GSD handle is closed,
even if an exception occurs during writing. Example:

    Writers.gsd_open("traj.gsd") do h
        for step in 1:ns
            Writers.write_gsd_frame!(h, st; step)
        end
    end
"""
function gsd_open(f::Function, path::AbstractString; application="ParticleDynamics", schema="hoomd", schema_version=(1,4), append::Bool=false)
    h = gsd_open(path; application, schema, schema_version, append)
    try
        return f(h)
    finally
        try
            gsd_close(h)
        catch err
            @warn "Failed to close GSD handle" error=err
        end
    end
end

"""
Close a previously opened GSD handle.
"""
gsd_close(h) = GSDFiles.close_gsd(h)

# =======================================================================
# Unpermutation, SoA-to-host packing, and raw OVITO chunk encoders
# =======================================================================

# Undo the spatial-reorder permutation so trajectory frames keep a stable
# particle identity: element k of the state array belongs to original
# particle `tag[k]`.
_unpermuted(a, ::Nothing) = a
function _unpermuted(a::CuArray{<:Any,1}, tag::CuArray{Int32,1})
    out = similar(a)
    out[tag] = a
    return out
end
function _unpermuted(A::CuArray{<:Any,2}, tag::CuArray{Int32,1})
    out = similar(A)
    out[tag, :] = A
    return out
end

@inline function _pack_box2(box::Tuple{T,T}) where {T<:AbstractFloat}
    return SVector{6,T}(box[1], box[2], zero(T), zero(T), zero(T), zero(T))
end

@inline function _pack_box3(box::Tuple{T,T,T}) where {T<:AbstractFloat}
    return SVector{6,T}(box[1], box[2], box[3], zero(T), zero(T), zero(T))
end

@inline function _soa_to_posmat(rx::CuArray{T,1}, ry::CuArray{T,1}) where {T<:AbstractFloat}
    X = Vector{T}(undef, length(rx))
    Y = Vector{T}(undef, length(ry))
    copyto!(X, rx)
    copyto!(Y, ry)
    Z = fill(zero(T), length(X))
    CUDA.synchronize()
    return hcat(X, Y, Z)
end

@inline function _soa_to_posmat(rx::CuArray{T,1}, ry::CuArray{T,1}, rz::CuArray{T,1}) where {T<:AbstractFloat}
    X = Vector{T}(undef, length(rx))
    Y = Vector{T}(undef, length(ry))
    Z = Vector{T}(undef, length(rz))
    copyto!(X, rx)
    copyto!(Y, ry)
    copyto!(Z, rz)
    CUDA.synchronize()
    return hcat(X, Y, Z)
end

@inline function _soa_to_velmat(vx::CuArray{T,1}, vy::CuArray{T,1}) where {T<:AbstractFloat}
    VX = Vector{T}(undef, length(vx))
    VY = Vector{T}(undef, length(vy))
    copyto!(VX, vx)
    copyto!(VY, vy)
    VZ = fill(zero(T), length(VX))
    CUDA.synchronize()
    return hcat(VX, VY, VZ)
end

@inline function _soa_to_velmat(vx::CuArray{T,1}, vy::CuArray{T,1}, vz::CuArray{T,1}) where {T<:AbstractFloat}
    VX = Vector{T}(undef, length(vx))
    VY = Vector{T}(undef, length(vy))
    VZ = Vector{T}(undef, length(vz))
    copyto!(VX, vx)
    copyto!(VY, vy)
    copyto!(VZ, vz)
    CUDA.synchronize()
    return hcat(VX, VY, VZ)
end

@inline function _soa_to_frcmat(fx::CuArray{T,1}, fy::CuArray{T,1}) where {T<:AbstractFloat}
    X = Vector{T}(undef, length(fx))
    Y = Vector{T}(undef, length(fy))
    copyto!(X, fx)
    copyto!(Y, fy)
    Z = fill(zero(T), length(X))
    CUDA.synchronize()
    return hcat(X, Y, Z)
end

@inline function _soa_to_frcmat(fx::CuArray{T,1}, fy::CuArray{T,1}, fz::CuArray{T,1}) where {T<:AbstractFloat}
    X = Vector{T}(undef, length(fx))
    Y = Vector{T}(undef, length(fy))
    Z = Vector{T}(undef, length(fz))
    copyto!(X, fx)
    copyto!(Y, fy)
    copyto!(Z, fz)
    CUDA.synchronize()
    return hcat(X, Y, Z)
end

@inline function _soa_to_tensormat(V::CuArray{T,2}) where {T<:AbstractFloat}
    M = Matrix{T}(undef, size(V)...)
    copyto!(M, V)
    CUDA.synchronize()
    return M
end

const _ELEMENT_COVALENT_DIAMETER = Dict{String,Float64}(
    "H" => 0.62, "He" => 0.56, "Li" => 2.56, "Be" => 1.92,
    "B" => 1.68, "C" => 1.52, "N" => 1.42, "O" => 1.32,
    "F" => 1.14, "Ne" => 1.16, "Na" => 3.32, "Mg" => 2.82,
    "Al" => 2.42, "Si" => 2.22, "P" => 2.14, "S" => 2.10,
    "Cl" => 2.04, "Ar" => 2.12, "K" => 4.06, "Ca" => 3.52,
    "Fe" => 2.64, "Ni" => 2.48, "Cu" => 2.64, "Zn" => 2.44,
    "Br" => 2.40, "Ag" => 2.90, "I" => 2.78, "Au" => 2.72,
    "Hg" => 2.64, "Pb" => 2.92,
)

function _particle_property_values(value, typeid::Vector{Int32}, types_names,
                                   N::Int, ::Type{T}; default_by_type=nothing) where {T}
    if value === nothing
        default_by_type === nothing && return nothing
        per_type = T[get(default_by_type, String(name), 1.0) for name in types_names]
        return T[per_type[id] for id in typeid]
    elseif value isa Number
        return fill(T(value), N)
    elseif value isa AbstractVector
        vals = T.(collect(value))
        if length(vals) == N
            return vals
        elseif length(vals) == length(types_names)
            return T[vals[id] for id in typeid]
        end
        throw(ArgumentError("property vector length $(length(vals)) must equal N=$N or number of types=$(length(types_names))"))
    end
    throw(ArgumentError("unsupported particle property type $(typeof(value))"))
end

function _gsd_types_table(typenames::Vector{String})
    NT = length(typenames)
    @assert NT >= 1 "At least one type name required"
    maxlen = maximum(length(codeunits(s)) for s in typenames)
    M = maxlen + 1
    A = fill(Int8(0), NT, M)
    for i in 1:NT
        b = Int8.(codeunits(typenames[i]))
        if !isempty(b)
            A[i, 1:length(b)] .= b
        end
        A[i, length(b) + 1] = 0x00
    end
    return A, NT, M
end

function _write_particles_virial!(h, virial::AbstractMatrix{<:Real})
    N, M = size(virial)
    @assert M == 3 || M == 6 "particles/virial must be N×3 (2D) or N×6 (3D)"
    A = Array{Float32}(undef, N, M)
    @inbounds for i in 1:N, j in 1:M
        A[i, j] = Float32(virial[i, j])
    end
    data = GSDFiles.rowmajor(A)
    GSDFiles.write_chunk_raw!(h.user, "particles/virial";
                              type_code=GSDFiles._R_FLOAT32, N=N, M=M, data)
    GSDFiles.write_chunk_raw!(h.user, "particles/property/virial";
                              type_code=GSDFiles._R_FLOAT32, N=N, M=M, data)
    return nothing
end

function _write_unwrapped_position_chunk!(h, posM_unwrap, N::Int, ::Type{T}) where {T<:AbstractFloat}
    # Use OVITO +1 type codes (9 = Float32, 10 = Float64) matching all other chunks.
    type_code = T === Float32 ? GSDFiles._R_FLOAT32 : UInt8(10)
    data = T === Float32 ? GSDFiles.rowmajor(Float32.(posM_unwrap)) :
                           GSDFiles.rowmajor(Float64.(posM_unwrap))
    GSDFiles.write_chunk_raw!(h.user, "particles/position_unwrapped";
                              type_code=type_code, N=N, M=3, data=data)
    return nothing
end

function _write_particle_images_chunk!(h, st, posM, posM_unwrap, write_unwrapped::Bool,
                                       tag, N::Int, step::Int)
    (st.rx_unwrap !== nothing && st.ry_unwrap !== nothing) || return nothing
    u(a) = _unpermuted(a, tag)
    imageM = Matrix{Int32}(undef, N, 3)
    rx_host = @view posM[:, 1]
    ry_host = @view posM[:, 2]
    rxu_host = write_unwrapped ? (@view posM_unwrap[:, 1]) : Array(u(st.rx_unwrap))
    ryu_host = write_unwrapped ? (@view posM_unwrap[:, 2]) : Array(u(st.ry_unwrap))
    write_images = true
    max_image_abs = 0.0
    if st.box3 === nothing
        st.box2 === nothing && error("SimulationState is missing box metadata.")
        Lx, Ly = st.box2
        @inbounds for i in 1:N
            imgx = round(Int64, Float64((rxu_host[i] - rx_host[i]) / Lx))
            imgy = round(Int64, Float64((ryu_host[i] - ry_host[i]) / Ly))
            max_image_abs = max(max_image_abs, abs(Float64(imgx)), abs(Float64(imgy)))
            if imgx < typemin(Int32) || imgx > typemax(Int32) ||
               imgy < typemin(Int32) || imgy > typemax(Int32)
                write_images = false
                break
            end
            imageM[i, 1] = Int32(imgx)
            imageM[i, 2] = Int32(imgy)
            imageM[i, 3] = Int32(0)
        end
    else
        st.rz !== nothing || error("3D SimulationState is missing z coordinates.")
        st.rz_unwrap !== nothing || error("3D SimulationState is missing z unwrapped coordinates.")
        rz_host = @view posM[:, 3]
        rzu_host = write_unwrapped ? (@view posM_unwrap[:, 3]) : Array(u(st.rz_unwrap))
        Lx, Ly, Lz = st.box3
        @inbounds for i in 1:N
            imgx = round(Int64, Float64((rxu_host[i] - rx_host[i]) / Lx))
            imgy = round(Int64, Float64((ryu_host[i] - ry_host[i]) / Ly))
            imgz = round(Int64, Float64((rzu_host[i] - rz_host[i]) / Lz))
            max_image_abs = max(max_image_abs,
                                abs(Float64(imgx)),
                                abs(Float64(imgy)),
                                abs(Float64(imgz)))
            if imgx < typemin(Int32) || imgx > typemax(Int32) ||
               imgy < typemin(Int32) || imgy > typemax(Int32) ||
               imgz < typemin(Int32) || imgz > typemax(Int32)
                write_images = false
                break
            end
            imageM[i, 1] = Int32(imgx)
            imageM[i, 2] = Int32(imgy)
            imageM[i, 3] = Int32(imgz)
        end
    end
    if write_images
        GSDFiles.write_chunk_raw!(h.user, "particles/image";
                                  type_code=UInt8(GSDFiles.GSD_TYPE_INT32 + 0x01),
                                  N=N, M=3, data=GSDFiles.rowmajor(imageM))
    else
        @warn "Skipping particles/image for this GSD frame because the image count exceeded Int32 range. This usually indicates unstable dynamics or an unequilibrated initial state." step=step max_abs_image=max_image_abs
    end
    return nothing
end
