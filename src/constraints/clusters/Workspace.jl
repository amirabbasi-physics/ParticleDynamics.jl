# GPU workspace structures (flat coalesced SoA for stars + CSR for general clusters),
# host setup, buffer/box validation, and precision dispatch helpers.

struct StarClusterData
    n::Int
    k_offsets::NTuple{5,Int}   # start index (1-based) for k=1,2,3,4 and n+1
    c_idx::CuVector{Int32}
    h1::CuVector{Int32}
    h2::CuVector{Int32}
    h3::CuVector{Int32}
    h4::CuVector{Int32}
    k_bonds::CuVector{Int32}
    d1_sq::CuVector{Float64}
    d2_sq::CuVector{Float64}
    d3_sq::CuVector{Float64}
    d4_sq::CuVector{Float64}
    inv_mc::CuVector{Float64}
    inv_mh1::CuVector{Float64}
    inv_mh2::CuVector{Float64}
    inv_mh3::CuVector{Float64}
    inv_mh4::CuVector{Float64}
    d1_sq32::CuVector{Float32}
    d2_sq32::CuVector{Float32}
    d3_sq32::CuVector{Float32}
    d4_sq32::CuVector{Float32}
    inv_mc32::CuVector{Float32}
    inv_mh1_32::CuVector{Float32}
    inv_mh2_32::CuVector{Float32}
    inv_mh3_32::CuVector{Float32}
    inv_mh4_32::CuVector{Float32}
    d1_sq_ff::CuVector{FloatFloat}
    d2_sq_ff::CuVector{FloatFloat}
    d3_sq_ff::CuVector{FloatFloat}
    d4_sq_ff::CuVector{FloatFloat}
    inv_mc_ff::CuVector{FloatFloat}
    inv_mh1_ff::CuVector{FloatFloat}
    inv_mh2_ff::CuVector{FloatFloat}
    inv_mh3_ff::CuVector{FloatFloat}
    inv_mh4_ff::CuVector{FloatFloat}
    ref_x::CuMatrix{Float64}
    ref_y::CuMatrix{Float64}
    ref_z::CuMatrix{Float64}
end

struct GeneralClusterData
    n::Int
    total_atoms::Int
    total_edges::Int
    max_atoms::Int
    max_edges::Int
    use_f64::Bool
    atom_off::CuVector{Int32}
    atom_len::CuVector{Int32}
    edge_off::CuVector{Int32}
    edge_len::CuVector{Int32}
    atoms::CuVector{Int32}
    parent::CuVector{Int32}
    inv_mass::CuVector{Float64}
    e1::CuVector{Int32}
    e2::CuVector{Int32}
    d_sq::CuVector{Float64}
    d_len::CuVector{Float64}
    inv_wsum::CuVector{Float64}
    inv_mass32::CuVector{Float32}
    d_sq32::CuVector{Float32}
    d_len32::CuVector{Float32}
    inv_wsum32::CuVector{Float32}
    ref_x::CuVector{Float64}
    ref_y::CuVector{Float64}
    ref_z::CuVector{Float64}
    ox::CuVector{Float64}
    oy::CuVector{Float64}
    oz::CuVector{Float64}
    lx::CuVector{Float64}
    ly::CuVector{Float64}
    lz::CuVector{Float64}
end

# Compact tuple views keeping every kernel well under Julia's 32-arg varargs limit.
const STAR_THREADS = 32   # 1 warp/block: saturates SMs for ~1k-4k solute star clusters

# Per-cluster and per-block SMEM fast-path limits for general constraint clusters.
# Clusters with na <= GEN_MAX_SMEM_ATOMS && ne <= GEN_MAX_SMEM_EDGES run 100% in
# shared memory (zero global reads/writes inside Gauss-Seidel iterations, native Float32
# when !use_f64 and exact Float64 when use_f64); arbitrarily larger clusters fall back
# seamlessly to the global-memory Float64 buffers in the same kernel.
const GEN_MAX_SMEM_ATOMS       = 32
const GEN_MAX_SMEM_EDGES       = 48
const GEN_SHAKE_F32_SMEM_ATOMS = 768  # 768 * 16 B + 640 * 36 B = 34.5 KB static SMEM
const GEN_SHAKE_F32_SMEM_EDGES = 640
const GEN_SHAKE_F64_SMEM_ATOMS = 448  # 448 * 32 B + 384 * 68 B = 39.5 KB static SMEM
const GEN_SHAKE_F64_SMEM_EDGES = 384
const GEN_RATTLE_F32_SMEM_ATOMS = 768 # 768 * 16 B + 768 * 24 B = 30.0 KB static SMEM
const GEN_RATTLE_F32_SMEM_EDGES = 768
const GEN_RATTLE_F64_SMEM_ATOMS = 512 # 512 * 32 B + 512 * 44 B = 38.0 KB static SMEM
const GEN_RATTLE_F64_SMEM_EDGES = 512
const GEN_VIRIAL_SMEM_ATOMS    = 512  # 512 * 48 B + 640 * 24 B = 39.0 KB static SMEM
const GEN_VIRIAL_SMEM_EDGES    = 640

@inline function gen_launch_cfg(g::GeneralClusterData)
    n = g.n
    threads = n <= 32 ? 32 : (n <= 64 ? 64 : 128)
    if g.max_atoms > 8 && g.max_atoms <= GEN_MAX_SMEM_ATOMS && threads > 32
        threads = 32
    elseif g.max_atoms > 4 && g.max_atoms <= 8 && threads > 64
        threads = 64
    end
    if g.max_atoms <= GEN_MAX_SMEM_ATOMS && g.max_edges <= GEN_MAX_SMEM_EDGES
        acap = g.use_f64 ? GEN_SHAKE_F64_SMEM_ATOMS : GEN_SHAKE_F32_SMEM_ATOMS
        ecap = g.use_f64 ? GEN_SHAKE_F64_SMEM_EDGES : GEN_SHAKE_F32_SMEM_EDGES
        want_e = max(g.max_atoms, g.max_edges)
        while threads > 32 && (threads * g.max_atoms > acap || threads * want_e > ecap)
            threads >>= 1
        end
    end
    return threads, cld(n, threads)
end

star_topo(s::StarClusterData)   = (s.c_idx, s.h1, s.h2, s.h3, s.h4, s.k_bonds)
star_dsq(s::StarClusterData)    = (s.d1_sq, s.d2_sq, s.d3_sq, s.d4_sq)
star_invm(s::StarClusterData)   = (s.inv_mc, s.inv_mh1, s.inv_mh2, s.inv_mh3, s.inv_mh4)
star_dsq32(s::StarClusterData)  = (s.d1_sq32, s.d2_sq32, s.d3_sq32, s.d4_sq32)
star_invm32(s::StarClusterData) = (s.inv_mc32, s.inv_mh1_32, s.inv_mh2_32, s.inv_mh3_32, s.inv_mh4_32)
star_dsq_ff(s::StarClusterData) = (s.d1_sq_ff, s.d2_sq_ff, s.d3_sq_ff, s.d4_sq_ff)
star_invm_ff(s::StarClusterData) = (s.inv_mc_ff, s.inv_mh1_ff, s.inv_mh2_ff, s.inv_mh3_ff, s.inv_mh4_ff)
star_refs(s::StarClusterData)   = (s.ref_x, s.ref_y, s.ref_z)
star_range(s::StarClusterData, k::Int) = (s.k_offsets[k], s.k_offsets[k + 1] - s.k_offsets[k])

# First 10 elements preserve exact tuple contract consumed by external callers (e.g. VirialKernels).
gen_topo(g::GeneralClusterData) = (g.atom_off, g.atom_len, g.edge_off, g.edge_len,
                                   g.atoms, g.parent, g.inv_mass, g.e1, g.e2, g.d_sq,
                                   g.d_len, g.inv_wsum, Val(g.use_f64),
                                   g.inv_mass32, g.d_sq32, g.d_len32, g.inv_wsum32)
gen_bufs(g::GeneralClusterData) = (g.ref_x, g.ref_y, g.ref_z, g.ox, g.oy, g.oz, g.lx, g.ly, g.lz)
gen_refs(g::GeneralClusterData) = (g.ref_x, g.ref_y, g.ref_z)

mutable struct ConstraintClusterWorkspace{T}
    stars::StarClusterData
    general::GeneralClusterData
    status::CuVector{Int32}
    tolerance::Float64
    maxiter::Int32
    max_dist::Float64
    nparticles::Int
    n_constraints::Int
    n_reduced_units::Int
    n_clusters::Int
    reference_ready::Bool
    host_stars::Vector{HostStarCluster}
    host_general::Vector{HostGeneralCluster}
    constrained_pairs::Vector{Tuple{Int32,Int32}}
    free_cache::Any
    const constraint_f64::Bool
    const constraint_mode::Symbol
end

@inline use_constraint_f64(ws::ConstraintClusterWorkspace{T}) where {T} = ws.constraint_f64 || (T === Float64)
@inline effective_constraint_mode(ws::ConstraintClusterWorkspace{T}) where {T} = T === Float64 ? :f64 : ws.constraint_mode
@inline function effective_constraint_mode(ws::ConstraintClusterWorkspace{T}, ::Type{Tf}) where {T,Tf}
    if T === Float64
        Tf === Float64 && return :f64
        return ws.constraint_f64 ? :f64 : :df64
    end
    return ws.constraint_mode
end
@inline use_constraint_f64(ws::ConstraintClusterWorkspace{T}, ::Type{Tf}) where {T,Tf} =
    effective_constraint_mode(ws, Tf) === :f64
@inline use_high_precision(ws::ConstraintClusterWorkspace{T}) where {T} = effective_constraint_mode(ws) in (:df64, :f64)
@inline use_high_precision(ws::ConstraintClusterWorkspace{T}, ::Type{Tf}) where {T,Tf} =
    effective_constraint_mode(ws, Tf) in (:df64, :f64)

function _build_star_data(stars::Vector{HostStarCluster})
    n = length(stars)
    m = max(n, 1)
    c_idx   = Vector{Int32}(undef, n)
    h1      = Vector{Int32}(undef, n)
    h2      = Vector{Int32}(undef, n)
    h3      = Vector{Int32}(undef, n)
    h4      = Vector{Int32}(undef, n)
    k_bonds = Vector{Int32}(undef, n)
    d1_sq   = Vector{Float64}(undef, n)
    d2_sq   = Vector{Float64}(undef, n)
    d3_sq   = Vector{Float64}(undef, n)
    d4_sq   = Vector{Float64}(undef, n)
    inv_mc  = Vector{Float64}(undef, n)
    inv_mh1 = Vector{Float64}(undef, n)
    inv_mh2 = Vector{Float64}(undef, n)
    inv_mh3 = Vector{Float64}(undef, n)
    inv_mh4 = Vector{Float64}(undef, n)
    for (i, s) in enumerate(stars)
        c_idx[i] = s.c
        h1[i] = s.h[1]; h2[i] = s.h[2]; h3[i] = s.h[3]; h4[i] = s.h[4]
        k_bonds[i] = s.k
        d1_sq[i] = s.d_sq[1]; d2_sq[i] = s.d_sq[2]; d3_sq[i] = s.d_sq[3]; d4_sq[i] = s.d_sq[4]
        inv_mc[i] = s.inv_mc
        inv_mh1[i] = s.inv_mh[1]; inv_mh2[i] = s.inv_mh[2]
        inv_mh3[i] = s.inv_mh[3]; inv_mh4[i] = s.inv_mh[4]
    end
    c1 = 0; c2 = 0; c3 = 0; c4 = 0
    for s in stars
        if s.k == Int32(1); c1 += 1
        elseif s.k == Int32(2); c2 += 1
        elseif s.k == Int32(3); c3 += 1
        else; c4 += 1
        end
    end
    k_offsets = (1, 1 + c1, 1 + c1 + c2, 1 + c1 + c2 + c3, 1 + n)
    return StarClusterData(
        n, k_offsets, CuArray(c_idx), CuArray(h1), CuArray(h2), CuArray(h3), CuArray(h4), CuArray(k_bonds),
        CuArray(d1_sq), CuArray(d2_sq), CuArray(d3_sq), CuArray(d4_sq),
        CuArray(inv_mc), CuArray(inv_mh1), CuArray(inv_mh2), CuArray(inv_mh3), CuArray(inv_mh4),
        CuArray(Float32.(d1_sq)), CuArray(Float32.(d2_sq)), CuArray(Float32.(d3_sq)), CuArray(Float32.(d4_sq)),
        CuArray(Float32.(inv_mc)), CuArray(Float32.(inv_mh1)), CuArray(Float32.(inv_mh2)), CuArray(Float32.(inv_mh3)), CuArray(Float32.(inv_mh4)),
        CuArray(FloatFloat.(d1_sq)), CuArray(FloatFloat.(d2_sq)), CuArray(FloatFloat.(d3_sq)), CuArray(FloatFloat.(d4_sq)),
        CuArray(FloatFloat.(inv_mc)), CuArray(FloatFloat.(inv_mh1)), CuArray(FloatFloat.(inv_mh2)), CuArray(FloatFloat.(inv_mh3)), CuArray(FloatFloat.(inv_mh4)),
        CUDA.zeros(Float64, m, 5), CUDA.zeros(Float64, m, 5), CUDA.zeros(Float64, m, 5),
    )
end

function _build_general_data(generals::Vector{HostGeneralCluster}, use_f64::Bool)
    n = length(generals)
    atom_off = Vector{Int32}(undef, n)
    atom_len = Vector{Int32}(undef, n)
    edge_off = Vector{Int32}(undef, n)
    edge_len = Vector{Int32}(undef, n)
    atoms = Int32[]; parent = Int32[]; inv_mass = Float64[]
    e1 = Int32[]; e2 = Int32[]; d_sq = Float64[]
    d_len = Float64[]; inv_wsum = Float64[]
    max_atoms = 0; max_edges = 0
    for (g, cl) in enumerate(generals)
        na_g = length(cl.atoms); ne_g = length(cl.e1)
        na_g > max_atoms && (max_atoms = na_g)
        ne_g > max_edges && (max_edges = ne_g)
        atom_off[g] = Int32(length(atoms))
        atom_len[g] = Int32(na_g)
        append!(atoms, cl.atoms)
        append!(parent, cl.parent)
        append!(inv_mass, cl.inv_mass)
        edge_off[g] = Int32(length(e1))
        edge_len[g] = Int32(ne_g)
        append!(e1, cl.e1)
        append!(e2, cl.e2)
        append!(d_sq, cl.d_sq)
        for e in 1:ne_g
            push!(d_len, sqrt(cl.d_sq[e]))
            push!(inv_wsum, inv(cl.inv_mass[Int(cl.e1[e])] + cl.inv_mass[Int(cl.e2[e])]))
        end
    end
    na = length(atoms); ne = length(e1)
    ma = max(na, 1)
    return GeneralClusterData(
        n, na, ne, max_atoms, max_edges, use_f64,
        CuArray(atom_off), CuArray(atom_len), CuArray(edge_off), CuArray(edge_len),
        CuArray(atoms), CuArray(parent), CuArray(inv_mass),
        CuArray(e1), CuArray(e2), CuArray(d_sq), CuArray(d_len), CuArray(inv_wsum),
        CuArray(Float32.(inv_mass)), CuArray(Float32.(d_sq)),
        CuArray(Float32.(d_len)), CuArray(Float32.(inv_wsum)),
        CUDA.zeros(Float64, ma), CUDA.zeros(Float64, ma), CUDA.zeros(Float64, ma),
        CUDA.zeros(Float64, ma), CUDA.zeros(Float64, ma), CUDA.zeros(Float64, ma),
        CUDA.zeros(Float64, ma), CUDA.zeros(Float64, ma), CUDA.zeros(Float64, ma),
    )
end

function ConstraintClusterWorkspace(::Type{T}, constraints, masses::AbstractVector{<:Real};
                                    tolerance::Real=(T === Float32 ? 1e-7 : 1e-13),
                                    maxiter::Integer=100,
                                    constraint_f64::Bool=false,
                                    constraint_mode::Symbol=:auto) where {T<:AbstractFloat}
    T in (Float32, Float64) || throw(ArgumentError("ConstraintClusters requires Float32 or Float64"))
    explicit_f64 = constraint_f64 || (constraint_mode === :f64)
    mode = if explicit_f64
        :f64
    elseif constraint_mode === :auto
        :df64
    elseif constraint_mode in (:df64, :f32)
        T === Float64 ? :df64 : constraint_mode
    else
        throw(ArgumentError("Invalid constraint_mode=$constraint_mode (expected :auto, :df64, :f64, or :f32)"))
    end
    tol = Float64(tolerance)
    (isfinite(tol) && tol > 0.0 && 0 < maxiter <= typemax(Int32)) ||
        throw(ArgumentError("Invalid constraint tolerance/iteration limit"))
    stars, generals, pairs, max_dist = partition_constraints(constraints, masses)
    sdata = _build_star_data(stars)
    gdata = _build_general_data(generals, (T === Float64) || (mode in (:df64, :f64)))
    n_clusters = sdata.n + gdata.n
    n_constraints = length(pairs)
    n_reduced = sum(s -> Int(s.k), stars; init=0) + sum(g -> length(g.atoms) - 1, generals; init=0)
    return ConstraintClusterWorkspace{T}(
        sdata, gdata, CUDA.zeros(Int32, n_clusters),
        tol, Int32(maxiter), max_dist, length(masses),
        n_constraints, n_reduced, n_clusters, false,
        stars, generals, pairs, nothing, explicit_f64, mode,
    )
end

star_cluster_members(ws::ConstraintClusterWorkspace) = ws.host_stars
general_cluster_members(ws::ConstraintClusterWorkspace) = ws.host_general

function _validate_buffers(ws::ConstraintClusterWorkspace{T}, arrays) where {T}
    all(a -> length(a) == ws.nparticles && eltype(a) === T, arrays) ||
        throw(ArgumentError("Constraint buffers must match the workspace particle count and precision"))
    return nothing
end

function _validate_unwrap_buffers(ws::ConstraintClusterWorkspace{T}, arrays) where {T}
    all(a -> length(a) == ws.nparticles && (eltype(a) === T || eltype(a) === Float64), arrays) ||
        throw(ArgumentError("Unwrapped buffers must match the workspace particle count and use state or Float64 precision"))
    return nothing
end

function _cluster_box(ws::ConstraintClusterWorkspace{T}, box) where {T}
    length(box) == 3 || throw(ArgumentError("ConstraintClusters requires a 3D orthorhombic box"))
    L = T.(Tuple(box))
    all(x -> isfinite(x) && Float64(x) > 2.0 * ws.max_dist, L) ||
        throw(ArgumentError("Box must be finite and exceed twice the longest constrained distance"))
    return L
end

function check_status(ws::ConstraintClusterWorkspace)
    maximum(ws.status) == 0 ||
        throw(DomainError(:constraint_clusters, "Bond-length constraints failed; configuration is not valid"))
    return nothing
end
