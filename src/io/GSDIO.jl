# -----------------------------------------------------------------------------
# Rich GSD frame containers
# -----------------------------------------------------------------------------
"""
Structured toplogical information decoded from a GSD frame.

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
# GSD support (GSDFiles, HOOMD schema)
# =======================================================================

"""
    gsd_open(path; application="ParticleDynamics", schema="hoomd", append=false)

Open a GSD trajectory for appending frames. Used extensively in `examples/`.
By default this starts a fresh file. Set `append=true` to continue writing
frames into an existing file without truncating it. Call [`gsd_close`](@ref)
when finished or use the do-block form.
"""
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

# -- internal helpers -----------------------------------------------------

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

# -- public API -----------------------------------------------------------

"""
Write one frame to an already-open GSD file (HOOMD schema).

Usage (2D):
    h = Writers.gsd_open("traj.gsd")
    Writers.write_gsd_frame!(h, state; types_names=["A"], step=state.step)
    Writers.gsd_close(h)

Usage (3D) is identical; z-components are written when present. Set
`write_unwrapped=true` to store unwrapped positions in the custom
`particles/position_unwrapped` chunk. Set `write_virial=true` to store the
current total per-particle configurational virial tensor from `st.virial_tensor`
using the package's native component order:
- 2D: `(xx, yy, xy)`
- 3D: `(xx, yy, zz, xy, xz, yz)`

Virial buffers are refreshed by force evaluations with `compute_energy=true`;
the writer dumps whatever is currently stored in `st.virial_tensor`.

By default, particle masses are copied from the simulation state and particle
diameters are inferred from recognized element symbols in `types_names` using
covalent diameters. Unknown type names use diameter 1.0. A scalar, per-type
vector, or per-particle vector can be supplied for `diameter`, `mass`, and
`charge`; `charge=nothing` omits the charge chunk.
"""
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

"""
    write_gsd_frame!(h, st; diameter=nothing, mass=nothing, charge=nothing,
                      types_names=["A"], step=0,
                      write_forces=false, write_unwrapped=false,
                      write_virial=false, sync_on_write=false)

Write one frame of `st` to the open GSD handle `h` at the given `step`.

Positions, and (unless the last integrator step was position-only) velocities,
are always written. `diameter`, `mass`, and `charge` accept `nothing` (use GSD
defaults), a scalar, or a per-particle-or-per-type vector (expanded from
per-type values via `types_names`). With `charge=nothing`, a charged state
writes `st.charge`. While a long-range electrostatics solver is attached, the
frame also records its exact settings (`log/electrostatics/settings`) and
exception list (`log/electrostatics/exceptions`) for restarts; see
`electrostatics_from_gsd`. An attached lattice-dispersion solver is recorded the same way
(`log/dispersion/settings`; see `dispersion_from_gsd`).
Set `write_forces`, `write_unwrapped`, or `write_virial` to additionally store
forces, unwrapped positions (requires `unwrapped_positions=true` in
[`build_simulation`](@ref)), or the virial tensor. Output is written in
build-time particle order regardless of any internal spatial reordering.
"""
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

function _bonded_family_section(fam)
    K = length(fam.table.atoms)
    K == 2 && return :bonds
    K == 3 && return :angles
    sname = String(fam.name)
    if startswith(sname, "impropers") || occursin("Improper", string(nameof(typeof(fam.kind))))
        return :impropers
    end
    return :dihedrals
end

function _collect_typed_section(families, ::Val{K}) where {K}
    typenames = String[]
    type_map = Dict{String,UInt32}()
    typeids = UInt32[]
    rows = NTuple{K,UInt32}[]
    for fam in families
        n = length(fam.table)
        n == 0 && continue
        cols = ntuple(a -> Array(fam.table.atoms[a]), K)
        pt = Array(fam.table.ptype)
        fname = String(fam.name)
        for t in 1:n
            tname = string(fname, "_", Int(pt[t]))
            tid = get!(type_map, tname) do
                push!(typenames, tname)
                UInt32(length(typenames) - 1)
            end
            push!(typeids, tid)
            push!(rows, ntuple(a -> UInt32(Int(cols[a][t]) - 1), K))
        end
    end
    return typenames, typeids, rows
end

function _write_topology_section!(h, section::Symbol, typenames::Vector{String},
                                  typeids::Vector{UInt32}, rows::Vector{NTuple{K,UInt32}}) where {K}
    n = length(rows)
    grp = Array{UInt32}(undef, n, K)
    @inbounds for k in 1:n, c in 1:K
        grp[k, c] = rows[k][c]
    end
    if section === :bonds
        GSDFiles.write_bonds_N!(h, n)
        if n > 0
            GSDFiles.write_bonds_types!(h, typenames)
            GSDFiles.write_bonds_typeid!(h, typeids)
            GSDFiles.write_bonds_group!(h, grp)
        end
    elseif section === :angles
        GSDFiles.write_angles_N!(h, n)
        if n > 0
            GSDFiles.write_angles_types!(h, typenames)
            GSDFiles.write_angles_typeid!(h, typeids)
            GSDFiles.write_angles_group!(h, grp)
        end
    elseif section === :dihedrals
        GSDFiles.write_dihedrals_N!(h, n)
        if n > 0
            GSDFiles.write_dihedrals_types!(h, typenames)
            GSDFiles.write_dihedrals_typeid!(h, typeids)
            GSDFiles.write_dihedrals_group!(h, grp)
        end
    elseif section === :impropers
        GSDFiles.write_impropers_N!(h, n)
        if n > 0
            GSDFiles.write_impropers_types!(h, typenames)
            GSDFiles.write_impropers_typeid!(h, typeids)
            GSDFiles.write_impropers_group!(h, grp)
        end
    end
    return nothing
end

function _write_constraints_chunks!(h, st)
    has_rw = hasproperty(st, :rigid_water) && st.rigid_water !== nothing
    has_cc = hasproperty(st, :constraint_clusters) && st.constraint_clusters !== nothing
    (has_rw || has_cc) || return nothing

    typenames = String[]
    type_map = Dict{String,UInt32}()
    function get_tid(label::String)
        return get!(type_map, label) do
            push!(typenames, label)
            UInt32(length(typenames) - 1)
        end
    end

    pairs_u32 = NTuple{2,UInt32}[]
    typeids = UInt32[]
    values = Float64[]

    if has_rw
        ws = st.rigid_water.workspace
        oh = sqrt(Float64(ws.lengths2_f64[1]))
        hh = sqrt(Float64(ws.lengths2_f64[3]))
        tid_oh = get_tid("water_oh")
        tid_hh = get_tid("water_hh")
        for (o, h1, h2) in Array(ws.atoms)
            uo = UInt32(Int(o) - 1)
            u1 = UInt32(Int(h1) - 1)
            u2 = UInt32(Int(h2) - 1)
            push!(pairs_u32, (uo, u1)); push!(typeids, tid_oh); push!(values, oh)
            push!(pairs_u32, (uo, u2)); push!(typeids, tid_oh); push!(values, oh)
            push!(pairs_u32, (u1, u2)); push!(typeids, tid_hh); push!(values, hh)
        end
    end

    if has_cc
        ws = st.constraint_clusters.workspace
        tid_c = get_tid("constraint")
        for s in ws.host_stars
            uc = UInt32(Int(s.c) - 1)
            for m in 1:Int(s.k)
                uh = UInt32(Int(s.h[m]) - 1)
                push!(pairs_u32, (uc, uh))
                push!(typeids, tid_c)
                push!(values, sqrt(Float64(s.d_sq[m])))
            end
        end
        for g in ws.host_general
            for e in eachindex(g.e1)
                u1 = UInt32(Int(g.atoms[g.e1[e]]) - 1)
                u2 = UInt32(Int(g.atoms[g.e2[e]]) - 1)
                push!(pairs_u32, (u1, u2))
                push!(typeids, tid_c)
                push!(values, sqrt(Float64(g.d_sq[e])))
            end
        end
    end

    Nc = length(pairs_u32)
    GSDFiles.write_chunk_raw!(h.user, "constraints/N";
                              type_code=GSDFiles._R_UINT32, N=1, M=1, data=UInt32[UInt32(Nc)])
    if Nc > 0
        A, NT, M = _gsd_types_table(typenames)
        GSDFiles.write_chunk_raw!(h.user, "constraints/types";
                                  type_code=GSDFiles._R_INT8, N=NT, M=M, data=GSDFiles.rowmajor(A))
        GSDFiles.write_chunk_raw!(h.user, "constraints/typeid";
                                  type_code=GSDFiles._R_UINT32, N=Nc, M=1, data=typeids)
        grp = Array{UInt32}(undef, Nc, 2)
        @inbounds for k in 1:Nc
            grp[k, 1] = pairs_u32[k][1]
            grp[k, 2] = pairs_u32[k][2]
        end
        GSDFiles.write_chunk_raw!(h.user, "constraints/group";
                                  type_code=GSDFiles._R_UINT32, N=Nc, M=2, data=GSDFiles.rowmajor(grp))
        GSDFiles.write_chunk_raw!(h.user, "constraints/value";
                                  type_code=UInt8(10), N=Nc, M=1, data=values)
    end
    return nothing
end

function write_gsd_frame!(h, st; diameter=nothing, mass=nothing, charge=nothing,
                          types_names=["A"], step::Int=0,
                          write_forces::Bool=false, write_unwrapped::Bool=false,
                          write_virial::Bool=false, sync_on_write::Bool=false,
                          logs=())
    h === nothing && throw(ArgumentError("GSD handle must not be nothing."))
    T = eltype(st.rx)
    N = length(st.rx)
    tag = hasproperty(st, :tag) ? st.tag : nothing
    u(a) = _unpermuted(a, tag)

    posM = st.rz === nothing ? _soa_to_posmat(u(st.rx), u(st.ry)) :
                               _soa_to_posmat(u(st.rx), u(st.ry), u(st.rz))
    write_velocities = !(hasproperty(st, :last_integrator) && st.last_integrator == UInt8(2))
    if write_velocities
        velM = st.vz === nothing ? _soa_to_velmat(u(st.vx), u(st.vy)) :
                                   _soa_to_velmat(u(st.vx), u(st.vy), u(st.vz))
    end

    if write_forces
        frcM = st.fz === nothing ? _soa_to_frcmat(u(st.fx), u(st.fy)) :
                                   _soa_to_frcmat(u(st.fx), u(st.fy), u(st.fz))
    end

    if write_virial
        virialM = _soa_to_tensormat(u(st.virial_tensor))
    end

    if write_unwrapped
        if st.rz === nothing
            if st.rx_unwrap === nothing || st.ry_unwrap === nothing
                error("write_unwrapped=true requires unwrapped_positions=true in build_simulation")
            end
            posM_unwrap = _soa_to_posmat(u(st.rx_unwrap), u(st.ry_unwrap))
        else
            if st.rx_unwrap === nothing || st.ry_unwrap === nothing || st.rz_unwrap === nothing
                error("write_unwrapped=true requires unwrapped_positions=true in build_simulation")
            end
            posM_unwrap = _soa_to_posmat(u(st.rx_unwrap), u(st.ry_unwrap), u(st.rz_unwrap))
        end
    end

    if st.box3 === nothing
        D = UInt8(2)
        box6 = _pack_box2(st.box2::Tuple{T,T})
    else
        D = UInt8(3)
        box6 = _pack_box3(st.box3::Tuple{T,T,T})
    end

    tid_host = Vector{Int32}(undef, length(st.typeid))
    copyto!(tid_host, u(st.typeid))
    CUDA.synchronize()
    tid_0based = UInt32.(tid_host .- 1)

    GSDFiles.write_configuration_step!(h, UInt64(step))
    GSDFiles.write_configuration_dimensions!(h, D)
    GSDFiles.write_configuration_box!(h, T.(box6))
    GSDFiles.write_particles_N!(h, N)
    GSDFiles.write_particles_types!(h, Vector{String}(types_names))
    GSDFiles.write_particles_typeid!(h, tid_0based)
    diam = _particle_property_values(diameter, tid_host, types_names, N, T;
                                     default_by_type=_ELEMENT_COVALENT_DIAMETER)
    GSDFiles.write_particles_diameter!(h, diam)
    if mass === nothing
        masses = if hasproperty(st, :mass_particle) && st.mass_particle !== nothing
            T.(Array(u(st.mass_particle)))
        else
            fill(T(st.mass), N)
        end
    else
        masses = _particle_property_values(mass, tid_host, types_names, N, T)
    end
    GSDFiles.write_particles_mass!(h, masses)
    charges = _particle_property_values(charge, tid_host, types_names, N, T)
    if charges === nothing && hasproperty(st, :charge) && st.charge !== nothing
        charges = T.(Array(u(st.charge)))
    end
    charges === nothing || GSDFiles.write_particles_charge!(h, charges)
    if hasproperty(st, :electrostatics) && st.electrostatics !== nothing
        rec = Electrostatics.settings_record(st.electrostatics)
        # on-disk GSD type 10 = double (written raw, like the virial chunk)
        GSDFiles.write_chunk_raw!(h.user, "log/electrostatics/settings"; type_code=UInt8(10),
                                  N=length(rec), M=1, data=rec)
        exc = Electrostatics.exceptions_record(st.electrostatics)
        isempty(exc) || GSDFiles.write_chunk_raw!(h.user, "log/electrostatics/exceptions"; type_code=UInt8(10),
                                                  N=length(exc) ÷ 3, M=3, data=exc)
        ljexc = Electrostatics.lj_exceptions_record(st.electrostatics)
        isempty(ljexc) || GSDFiles.write_chunk_raw!(h.user, "log/electrostatics/lj_exceptions"; type_code=UInt8(10),
                                                    N=length(ljexc) ÷ 3, M=3, data=ljexc)
    end
    if hasproperty(st, :lj_exceptions) && !isempty(st.lj_exceptions)
        lj_out = Float64[]
        sizehint!(lj_out, 3 * length(st.lj_exceptions))
        for (i, j, sc) in st.lj_exceptions
            push!(lj_out, Float64(i), Float64(j), Float64(sc))
        end
        GSDFiles.write_chunk_raw!(h.user, "log/nonbonded/lj_exceptions"; type_code=UInt8(10),
                                  N=length(lj_out) ÷ 3, M=3, data=lj_out)
    end
    if hasproperty(st, :dispersion) && st.dispersion !== nothing
        drec = Electrostatics.dispersion_settings_record(st.dispersion)
        GSDFiles.write_chunk_raw!(h.user, "log/dispersion/settings"; type_code=UInt8(10),
                                  N=length(drec), M=1, data=drec)
        dexc = Electrostatics.dispersion_exceptions_record(st.dispersion)
        isempty(dexc) || GSDFiles.write_chunk_raw!(h.user, "log/dispersion/exceptions"; type_code=UInt8(10),
                                                   N=length(dexc) ÷ 3, M=3, data=dexc)
    end
    GSDFiles.write_particles_position!(h, T.(posM))
    if write_velocities
        GSDFiles.write_particles_velocity!(h, T.(velM))
    end

    if write_forces
        GSDFiles.write_particles_force!(h, T.(frcM))
    end

    if write_virial
        _write_particles_virial!(h, virialM)
    end

    if write_unwrapped
        # Use OVITO +1 type codes (9 = Float32, 10 = Float64) matching all other chunks.
        type_code = T === Float32 ? GSDFiles._R_FLOAT32 : UInt8(10)
        data = T === Float32 ? GSDFiles.rowmajor(Float32.(posM_unwrap)) :
                               GSDFiles.rowmajor(Float64.(posM_unwrap))
        GSDFiles.write_chunk_raw!(h.user, "particles/position_unwrapped";
                                  type_code=type_code, N=N, M=3, data=data)
    end

    if st.rx_unwrap !== nothing && st.ry_unwrap !== nothing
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
    end

    # Serialize typed bonded terms (bonds, angles, dihedrals, impropers) and legacy bonds.
    bond_fams = Any[]
    angle_fams = Any[]
    dihedral_fams = Any[]
    improper_fams = Any[]
    if hasproperty(st, :bonded) && st.bonded !== nothing
        for fam in st.bonded.families
            sec = _bonded_family_section(fam)
            if sec === :bonds
                push!(bond_fams, fam)
            elseif sec === :angles
                push!(angle_fams, fam)
            elseif sec === :dihedrals
                push!(dihedral_fams, fam)
            else
                push!(improper_fams, fam)
            end
        end
    end

    if !isempty(bond_fams)
        b_names, b_tids, b_rows = _collect_typed_section(bond_fams, Val(2))
        if hasproperty(st, :bonds) && st.bonds !== nothing
            seen = Set{Tuple{UInt32,UInt32}}()
            for (u1, u2) in b_rows
                push!(seen, u1 < u2 ? (u1, u2) : (u2, u1))
            end
            idx    = Vector{Int32}(undef, length(st.bonds.index));  copyto!(idx, st.bonds.index)
            counts = Vector{Int32}(undef, length(st.bonds.counts)); copyto!(counts, st.bonds.counts)
            flat   = Vector{Int32}(undef, length(st.bonds.flat));   copyto!(flat, st.bonds.flat)
            CUDA.synchronize()
            extra_tid = nothing
            for i in 1:length(idx)
                base = Int(idx[i])
                nb   = Int(counts[i])
                for t in 0:(nb-1)
                    j = Int(flat[base + t + 1])
                    if j > i
                        p = (UInt32(i - 1), UInt32(j - 1))
                        if !(p in seen)
                            if extra_tid === nothing
                                push!(b_names, "bond")
                                extra_tid = UInt32(length(b_names) - 1)
                            end
                            push!(b_rows, p)
                            push!(b_tids, extra_tid)
                            push!(seen, p)
                        end
                    end
                end
            end
        end
        _write_topology_section!(h, :bonds, b_names, b_tids, b_rows)
    elseif hasproperty(st, :bonds) && (st.bonds !== nothing)
        idx    = Vector{Int32}(undef, length(st.bonds.index));    copyto!(idx, st.bonds.index)
        counts = Vector{Int32}(undef, length(st.bonds.counts));   copyto!(counts, st.bonds.counts)
        flat   = Vector{Int32}(undef, length(st.bonds.flat));     copyto!(flat, st.bonds.flat)
        CUDA.synchronize()

        pairs = Vector{NTuple{2,UInt32}}()
        pairs_size = 0
        for i in 1:length(idx)
            base = Int(idx[i])
            nb   = Int(counts[i])
            for t in 0:(nb-1)
                j = Int(flat[base + t + 1])
                if j > i
                    push!(pairs, (UInt32(i-1), UInt32(j-1)))
                    pairs_size += 1
                end
            end
        end
        if pairs_size > 0
            GSDFiles.write_bonds_N!(h, pairs_size)
            GSDFiles.write_bonds_types!(h, ["bond"])
            GSDFiles.write_bonds_typeid!(h, fill(UInt32(0), pairs_size))
            grp = Array{UInt32}(undef, pairs_size, 2)
            @inbounds for k in 1:pairs_size
                grp[k,1] = pairs[k][1]
                grp[k,2] = pairs[k][2]
            end
            GSDFiles.write_bonds_group!(h, grp)
        else
            GSDFiles.write_bonds_N!(h, 0)
        end
    end

    if !isempty(angle_fams)
        a_names, a_tids, a_rows = _collect_typed_section(angle_fams, Val(3))
        _write_topology_section!(h, :angles, a_names, a_tids, a_rows)
    end
    if !isempty(dihedral_fams)
        d_names, d_tids, d_rows = _collect_typed_section(dihedral_fams, Val(4))
        _write_topology_section!(h, :dihedrals, d_names, d_tids, d_rows)
    end
    if !isempty(improper_fams)
        i_names, i_tids, i_rows = _collect_typed_section(improper_fams, Val(4))
        _write_topology_section!(h, :impropers, i_names, i_tids, i_rows)
    end

    _write_constraints_chunks!(h, st)
    # Extra Float64 log chunks (`name => values`), e.g. restart records.
    for (name, values) in logs
        data = Float64.(collect(values))
        GSDFiles.write_chunk_raw!(h.user, String(name); type_code=UInt8(10), N=length(data), M=1, data=data)
    end
    GSDFiles.end_frame!(h)
    if sync_on_write
        if isdefined(GSDFiles, :sync!)
            try
                GSDFiles.sync!(h)
            catch err
                @warn "GSD sync failed; file may be unreadable mid-run" error=err
            end
        else
            @warn "GSDFiles.sync! not available; file may be unreadable mid-run"
        end
    end
    return h
end
