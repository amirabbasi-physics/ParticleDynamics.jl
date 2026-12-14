# =========================
#   Cluster-pair list: types, constants, storage allocation & displacement trigger
# =========================
# Slots: super-cluster S (0-based) owns slots 64S … 64S+63, cluster c = slot ÷ 8.
# Particles are binned into x–y columns of about one super-cluster edge,
# sorted by z within a column, cut into super-clusters of 64 and split 2×2×2
# into clusters of up to 8 (x halves, then y halves, then z halves). Unused
# slots are padding (`perm = 0`, NaN coordinates, zero charge).
#
# Outer list (built at r_list = r_max + skin): per super-cluster, the
# j-clusters with cluster index ≥ the i-cluster's and a bounding-box gap below
# r_list, as `(cj << 9) | (excl flag << 8) | imask`.
# Working list (rebuilt by pruning): entries with at least one pair inside
# the prune radius, as `(cj << 6) | (shift << 1) | excl flag` plus one 8-bit
# i-cluster mask per warp (j-cluster half), and the periodic shift of the
# j-cluster relative to the super-cluster (3³ codes).
#
# Device residency: every buffer is allocated once per box geometry
# (`setup!`) and every count lives on the device (`counts`). Build, prune and
# force launch at capacity and stop at the device counts, with no host reads
# and no allocations, so the sequence can be captured in a CUDA graph. The
# super-cluster count has the hard bound ⌈N/64⌉ + columns, the working list is
# a subset of the outer list, and exclusion entries and scaled pairs are
# bounded by the exclusion list; only the outer-entry count has a capacity
# (`necap`). An overflow latches `counts[CL_ERR]` with the required size in
# `counts[CL_REQ]`; later list and force kernels then do nothing, and the
# owner resizes ([`ensure_capacity!`](@ref)) and rebuilds at a boundary.

const CLUSTER = 8
const SUPER = 64
const CLUSTER_C4 = 4
const SUPER_C4 = 32

# device counters
const CL_NS = 1        # super-clusters in use
const CL_NE = 2        # outer-list entries
const CL_NP = 3        # scaled/out-of-list exception pairs
const CL_UNSORTED = 4  # a super-cluster segment longer than the bitonic sort
const CL_ERR = 5       # outer-list capacity exceeded / latched device error
const CL_REQ = 6       # outer entries required when exceeded
# device list decision: this step's actions, a forced-build request
# (first build, box change), and the build/prune totals for diagnostics
const CL_BUILD = 7
const CL_PRUNE = 8
const CL_REQUEST = 9
const CL_NBUILD = 10
const CL_NPRUNE = 11
const CL_DSTEP = 12   # device decisions so far (the step of fixed list intervals)
const CL_NLJ = 13     # scaled/restored/out-of-list LJ exception pairs
const CL_NX = 14      # allocated exclusion mask blocks in `masks` / `masks16`
const CL_NSLOW = 15   # split-tile slow (self/excluded/MIC) tile count in `slow_tiles`
const CL_NS_MESH = 16 # live 64-slot mesh super-clusters (`NS` for C_8, `cld(NS, 2)` for C_4)
const CL_NW = 17      # 1-pass fused ranged working-list live entry count
const CL_NW_ALT = 18  # double-buffered alt working-list live entry count (MC trials)
const CL_NSLOW_ALT = 19 # double-buffered alt slow-tile count (MC trials)
const CL_NEDGE = 25   # CSR edge count written by `enqueue_build_edges!`
const CL_COUNT_LEN = 26
const CL_LEN = CL_COUNT_LEN

@inline _is_triclinic_box(b::TriclinicBox3) = !Definitions.is_orthorhombic(b)
@inline _is_triclinic_box(::NTuple{3,<:Real}) = false
@inline _is_triclinic_box(g::AbstractVector) = length(g) >= 12

@inline _box_lengths_T(::Type{T}, b::NTuple{3,<:Real}) where {T} = (T(b[1]), T(b[2]), T(b[3]))
@inline _box_lengths_T(::Type{T}, b::TriclinicBox3) where {T} = (T(b.ax), T(b.by), T(b.cz))
@inline _box_lengths_T(::Type{T}, g::AbstractVector) where {T} = (@inbounds (T(g[1]), T(g[2]), T(g[3])))

@inline function _shift_vec_box(::Type{T}, k::Int32, box::NTuple{3,<:Real}) where {T}
    return _shift_vec(k, T(box[1]), T(box[2]), T(box[3]))
end
@inline function _shift_vec_box(::Type{T}, k::Int32, box::TriclinicBox3) where {T}
    sx, sy, sz = Definitions.triclinic_shift_vec(Definitions.triclinic_box_from_geom(box, T), k)
    return (sx, sy, sz, zero(T))
end
@inline function _shift_vec_box(::Type{T}, k::Int32, box::AbstractVector) where {T}
    @inbounds begin
        ax = T(box[1]); by = T(box[2]); cz = T(box[3])
        has6 = length(box) >= 6
        bx = has6 ? T(box[4]) : zero(T)
        cx = has6 ? T(box[5]) : zero(T)
        cy = has6 ? T(box[6]) : zero(T)
        iz = k >= Int32(18) ? Int32(1) : (k >= Int32(9) ? Int32(0) : Int32(-1))
        rem = k - (iz + Int32(1)) * Int32(9)
        iy = rem >= Int32(6) ? Int32(1) : (rem >= Int32(3) ? Int32(0) : Int32(-1))
        ix = rem - (iy + Int32(1)) * Int32(3) - Int32(1)
        fx = T(ix); fy = T(iy); fz = T(iz)
        return (muladd(fx, ax, muladd(fy, bx, fz * cx)), muladd(fy, by, fz * cy), fz * cz, zero(T))
    end
end

@inline function _mic_vec_box(::Type{T}, dx::T, dy::T, dz::T, box::NTuple{3,<:Real}) where {T}
    return _mic(dx, T(box[1])), _mic(dy, T(box[2])), _mic(dz, T(box[3]))
end
@inline function _mic_vec_box(::Type{T}, dx::T, dy::T, dz::T, box::TriclinicBox3) where {T}
    return Definitions.triclinic_delta(Definitions.triclinic_box_from_geom(box, T), dx, dy, dz)
end
@inline function _mic_vec_box(::Type{T}, dx::T, dy::T, dz::T, box::AbstractVector) where {T}
    if length(box) >= 12
        return Definitions.triclinic_delta(Definitions.triclinic_box_from_geom(box, T), dx, dy, dz)
    end
    @inbounds return _mic(dx, T(box[1])), _mic(dy, T(box[2])), _mic(dz, T(box[3]))
end

@inline function _mic_pair_box(::Type{T}, xi::Tr, yi::Tr, zi::Tr, xj::Tr, yj::Tr, zj::Tr, box) where {T,Tr}
    if _is_triclinic_box(box)
        dx, dy, dz = Definitions.triclinic_delta(Definitions.triclinic_box_from_geom(box, Tr), xi - xj, yi - yj, zi - zj)
        return T(dx), T(dy), T(dz)
    end
    Lx, Ly, Lz = _box_lengths_T(Tr, box)
    return T(periodic_delta(xi, xj, Lx)), T(periodic_delta(yi, yj, Ly)), T(periodic_delta(zi, zj, Lz))
end

@inline function _live_slots(counts, nslot::Int32)
    @inbounds begin
        nm = length(counts) >= CL_NS_MESH ? counts[CL_NS_MESH] : Int32(0)
        n = nm > Int32(0) ? (nm * Int32(SUPER)) : (counts[CL_NS] * Int32(SUPER))
    end
    return min(nslot, n)
end

# CL_ERR codes
const CL_ERR_CAPACITY = Int32(1)
const CL_ERR_NONFINITE = Int32(2)
const CL_ERR_FIXED64_OVERFLOW = Int32(4)
const CL_ERR_FIXED64_NONFINITE = Int32(5)
const CL_ERR_SLOW_CAPACITY = Int32(6)
const CL_ERR_EDGE_CAPACITY = Int32(7)
const CL_ERR_FIXED32_OVERFLOW = Int32(8) # Stage-1 |f*scale|>2^26 or post-step promotion (abort step & promote to :fixed64)
const CL_ERR_FIXED32_PROMOTE = Int32(9)  # Stage-2 |sum|>=2^29 inside fuse_in (step completes exact; promote before step k+1)

"""Smallest box-length ratio (new/at setup) the cluster grid covers without a host setup."""
const GEOMETRY_SHRINK = 0.98

mutable struct ClusterPairList{T}
    N::Int
    box::NTuple{3,T}         # host copy of the box (`setup!`)
    geom::CuVector{T}        # device box lengths read by the kernels; an engine run shares its own
    rlist::T
    # geometry, fixed per box (`setup!`)
    ncx::Int32; ncy::Int32; nzb::Int32; mx::Int32; my::Int32
    ncol::Int; nbin::Int; NSmax::Int; nslot::Int
    necap::Int            # outer-entry capacity
    nexcap::Int           # exclusion-mask entries (bounded by the exclusion list)
    npmax::Int            # exception pairs (length of the exclusion list)
    counts::CuVector{Int32}
    # clustering scratch
    bin::CuVector{Int32}; bcnt::CuVector{Int32}; cursor::CuVector{Int32}
    border::CuVector{Int32}; cnt::CuVector{Int32}; nsc::CuVector{Int32}
    colstart::CuVector{Int32}; col_sc_off::CuVector{Int32}
    sc_first::CuVector{Int32}; sc_n::CuVector{Int32}; sc_col::CuVector{Int32}
    ones::CuVector{Int32}; dummy::CuVector{T}; occ::CuVector{Int32}
    perm::CuVector{Int32}           # slot → particle (0 = padding)
    slot_of::CuVector{Int32}        # particle → slot (0-based)
    order::CuVector{Int32}          # particles in slot order (mesh traversal order)
    # Cluster-ordered force coordinates refreshed in the centered image each
    # evaluation. Build-time [0,L) coordinates are only for list geometry;
    # force differences use compensated MIC rather than translated positions.
    xs::CuVector{T}; ys::CuVector{T}; zs::CuVector{T}; qs::CuVector{T}; ts::CuVector{Int32}
    s6::CuVector{T}; s12::CuVector{T}
    # bounding boxes at build time
    bcx::CuVector{T}; bcy::CuVector{T}; bcz::CuVector{T}; bhx::CuVector{T}; bhy::CuVector{T}; bhz::CuVector{T}
    sbcx::CuVector{T}; sbcy::CuVector{T}; sbcz::CuVector{T}; sbhx::CuVector{T}; sbhy::CuVector{T}; sbhz::CuVector{T}
    # outer list
    scio::CuVector{Int32}
    cjo::CuVector{UInt32}
    xido::CuVector{Int32}
    masks::CuVector{UInt64}
    m8o::CuVector{UInt8}             # per-warp masks of the outer list (pruning output)
    # the whole outer list in working format (pruning pass input)
    cjf::CuVector{UInt32}
    m8f::CuVector{UInt8}
    # working list
    cntc::CuVector{Int32}
    sciw::CuVector{Int32}
    cjw::CuVector{UInt32}
    m8w::CuVector{UInt8}
    xidw::CuVector{Int32}
    # scaled pairs inside the list (coef = s) and exception pairs outside it (coef = s − 1)
    pi::CuVector{Int32}; pj::CuVector{Int32}; pc::CuVector{T}
    # scaled/restored LJ exception pairs (lin = 1 in-list with scale ljs; lin = 0 out-of-list for dispersion)
    lji::CuVector{Int32}; ljj::CuVector{Int32}; ljs::CuVector{T}; ljin::CuVector{UInt8}
    # persistent scans
    scan_bin::DeviceScan; scan_col::DeviceScan; scan_sc::DeviceScan; scan_slot::DeviceScan
    # reference coordinates for the rebuild and prune triggers
    rx0::CuVector{T}; ry0::CuVector{T}; rz0::CuVector{T}
    px0::CuVector{T}; py0::CuVector{T}; pz0::CuVector{T}
    flags::CuVector{UInt32}
    flags_host::Vector{UInt32}      # pinned
    prune_pending::Bool             # next force pass runs on the full list and prunes it
    nbuild::Int
    nprune::Int
    # fixed list intervals (GROMACS-style, opt-in): rebuild every `nstlist`, prune every `nstprune`
    # device decisions instead of the displacement triggers; 0 = displacement triggers (exact)
    nstlist::Int32
    nstprune::Int32
    # packed (x, y, z, q) slots, fractional cluster centers for NPT co-scaling, and dynamic cluster AABBs
    posq::CuVector{NTuple{4,T}}
    bcx_f::CuVector{T}; bcy_f::CuVector{T}; bcz_f::CuVector{T}
    bb_lo::CuVector{NTuple{4,T}}; bb_hi::CuVector{NTuple{4,T}}
    # Pass-1 -> Pass-2 exclusion edge lookup cache (avoids duplicate binary searches in Pass 2)
    ex_i::CuVector{Int32}; ex_e::CuVector{Int32}
    # Tile-level fast/slow split buffers for F32-shift force-only kernels (`m8w` stays untouched)
    m8w_fast::CuVector{UInt8}
    slow_tiles::CuVector{NTuple{2,UInt64}}
    slow_cap::Int
    # Optional short-range cluster anchor map (storage index -> anchor storage index; empty = off)
    anchor::CuVector{Int32}
    # Optional multi-cutoff masked CSR edge lists (`Vector{Any}` of `ClusterEdgeList{T}`, empty by default)
    edge_lists::Vector{Any}
    # v1.3.0 C_4 superclusters, compact UInt8 types, UInt16 4×4 exclusion masks, ranged outer list & triclinic box
    c_size::Int32
    triclinic::Bool
    box_tri::TriclinicBox3{T}
    ts8::CuVector{UInt8}
    masks16::CuVector{UInt16}
    sc_off::CuVector{Int32}
    sc_len::CuVector{Int32}
    ranged_outer::Bool
    # v1.4 per-cluster/J_4 LJ activity & per-slot multi-role metadata (byte-zero-init -> initcheck=0)
    cluster_has_lj::CuVector{UInt8}
    sc_has_lj::CuVector{UInt8}
    slot_role::CuVector{UInt8}
    # v1.5 ranged 1-pass working list `(scw_off, scw_len)`, lazy MC alt split buffers & undirected flat exclusions
    scw_off::CuVector{Int32}
    scw_len::CuVector{Int32}
    ranged_work::Bool
    scw_off_alt::CuVector{Int32}; scw_len_alt::CuVector{Int32}; sciw_alt::CuVector{Int32}
    cjw_alt::CuVector{UInt32}; m8w_alt::CuVector{UInt8}; xidw_alt::CuVector{Int32}
    m8w_fast_alt::CuVector{UInt8}; slow_tiles_alt::CuVector{NTuple{2,UInt64}}
    cl_active::CuVector{UInt8}
    # Optional undirected flat exclusion arrays `(ex_u, ex_v, ex_s, ex_lj)` (M/2 entries, 0 binary searches)
    ex_u::CuVector{Int32}; ex_v::CuVector{Int32}; ex_s::CuVector{T}; ex_lj::CuVector{T}
    ex_flat_haslj::Bool
end

# Host reads for diagnostics and tests (never in the step).
function Base.getproperty(L::ClusterPairList, s::Symbol)
    s === :NS && return Int(Array(getfield(L, :counts))[CL_NS])
    s === :npairs && return Int(Array(getfield(L, :counts))[CL_NP])
    return getfield(L, s)
end

# ---------- storage & setup ----------

"""
    ClusterPairList(N, box, T) -> ClusterPairList

Empty list; [`setup!`](@ref) sizes it for a box and [`build!`](@ref) fills it.
"""
function ClusterPairList(N::Integer, box::Union{NTuple{3,<:Real},TriclinicBox3}, ::Type{T};
                         c_size::Integer=8) where {T}
    cs = Int32(c_size)
    (cs == Int32(4) || cs == Int32(8)) || throw(ArgumentError("ClusterPairList c_size must be 4 or 8; got $c_size."))
    e(::Type{S}) where {S} = CuVector{S}(undef, 0)
    es = DeviceScan(1)
    z = Int32(0)
    bt = box isa TriclinicBox3 ? Definitions.triclinic_box_from_geom(box, T) :
         Definitions.TriclinicBox3{T}(box[1], box[2], box[3])
    tri = !Definitions.is_orthorhombic(bt)
    b3 = (bt.ax, bt.by, bt.cz)
    gvec = tri ? CuVector{T}(Definitions.triclinic_geom_vector(bt)) : CuVector{T}(T[bt.ax, bt.by, bt.cz])
    return ClusterPairList{T}(Int(N), b3, gvec, zero(T), z, z, z, z, z, 0, 0, 0, 0, 0, 0, 0,
                              CUDA.zeros(Int32, CL_LEN),
                              e(Int32), e(Int32), e(Int32), e(Int32), e(Int32), e(Int32), e(Int32), e(Int32),
                              e(Int32), e(Int32), e(Int32), e(Int32), e(T), e(Int32),
                              e(Int32), CUDA.zeros(Int32, N), CuArray(Int32.(1:N)),
                              e(T), e(T), e(T), e(T), e(Int32),
                              e(T), e(T),
                              e(T), e(T), e(T), e(T), e(T), e(T), e(T), e(T), e(T), e(T), e(T), e(T),
                              e(Int32), e(UInt32), e(Int32), e(UInt64), e(UInt8),
                              e(UInt32), e(UInt8),
                              e(Int32), e(Int32), e(UInt32), e(UInt8), e(Int32),
                              e(Int32), e(Int32), e(T),
                              e(Int32), e(Int32), e(T), e(UInt8),
                              es, es, es, es,
                              CUDA.zeros(T, N), CUDA.zeros(T, N), CUDA.zeros(T, N),
                              CUDA.zeros(T, N), CUDA.zeros(T, N), CUDA.zeros(T, N),
                              CUDA.zeros(UInt32, 2), CUDA.pin(zeros(UInt32, 2)), false, 0, 0, Int32(0), Int32(0),
                              e(NTuple{4,T}), e(T), e(T), e(T), e(NTuple{4,T}), e(NTuple{4,T}),
                              e(Int32), e(Int32), e(UInt8), e(NTuple{2,UInt64}), 0, e(Int32), Any[],
                              cs, tri, bt, e(UInt8), e(UInt16), e(Int32), e(Int32), false,
                              e(UInt8), e(UInt8), e(UInt8),
                              e(Int32), e(Int32), false,
                              e(Int32), e(Int32), e(Int32), e(UInt32), e(UInt8), e(Int32),
                              e(UInt8), _alloc_zero_cuvec(NTuple{2,UInt64}, 0), e(UInt8),
                              e(Int32), e(Int32), e(T), e(T), false)
end

@inline list_c_size(L::ClusterPairList)::Int = Int(L.c_size)

"""
    setup!(list, box, rlist, npmax) -> Bool

Size every buffer for this box and list radius (host boundary; allocates when
sizes change) and request a rebuild. Returns whether storage was reallocated
(graphs that captured it must be recaptured; a box change needs a fresh capture
of its geometry scalars either way).
"""
function _estimate_z_extent(rz, Lz::Float64)
    rz === nothing && return Lz
    N = length(rz)
    N == 0 && return Lz
    rz_h = rz isa Array ? rz : Array(rz)
    nb = 32
    bins = zeros(Int, nb)
    inv_L = 1.0 / Lz
    @inbounds for i in 1:N
        z = Float64(rz_h[i])
        isfinite(z) || continue
        u = z * inv_L
        u -= floor(u)
        b = clamp(unsafe_trunc(Int, u * nb) + 1, 1, nb)
        bins[b] += 1
    end
    thresh = max(1, N ÷ 256)
    ndense = count(>=(thresh), bins)
    ndense == 0 && return Lz
    return clamp(Lz * (ndense + 1) / nb, 0.2 * Lz, Lz)
end

function setup!(L::ClusterPairList{T}, box::Union{NTuple{3,<:Real},TriclinicBox3}, rlist::Real, npmax::Integer;
                z_extent::Union{Nothing,Real}=nothing) where {T}
    N = L.N
    bt = box isa TriclinicBox3 ? Definitions.triclinic_box_from_geom(box, T) :
         Definitions.TriclinicBox3{T}(box[1], box[2], box[3])
    tri = !Definitions.is_orthorhombic(bt)
    Lx, Ly, Lz = bt.ax, bt.by, bt.cz
    h1, h2, h3 = Definitions.triclinic_perp_heights(bt)
    min(h1, h2, h3) > 2 * rlist ||
        throw(ArgumentError("cluster-pair list radius $(rlist) needs every box height above $(2rlist)."))
    z_eff = z_extent === nothing ? Float64(Lz) : clamp(Float64(z_extent), 0.2 * Float64(Lz), Float64(Lz))
    rho = N / (Float64(Lx) * Float64(Ly) * z_eff)
    is_c4 = L.c_size == Int32(4)
    sup = is_c4 ? SUPER_C4 : SUPER
    b = cbrt(sup / rho)
    ncx = Int32(max(1, round(Int, Float64(h1) / b))); ncy = Int32(max(1, round(Int, Float64(h2) / b)))
    ncol = Int(ncx) * Int(ncy)
    nzb = Int32(max(1, round(Int, Float64(h3) * rho * (Float64(h1) / ncx) * (Float64(h2) / ncy) / 4)))
    same = getfield(L, :nslot) > 0 && L.box == (Lx, Ly, Lz) && L.triclinic == tri &&
           (!tri || L.box_tri == bt) && L.rlist == T(rlist) &&
           L.npmax == max(Int(npmax), 0) && (ncx, ncy, nzb) == (L.ncx, L.ncy, L.nzb)
    same && return false
    nbin = ncol * Int(nzb)
    nbin < typemax(Int32) || throw(ArgumentError("cluster-pair binning exceeds Int32 range."))
    NSmax = cld(N, sup) + ncol
    is_c4 && isodd(NSmax) && (NSmax += 1) # guarantees nslot = 32*NSmax is a multiple of 64 for SMEM Mesh
    nslot = sup * NSmax
    keep = getfield(L, :nslot) > 0 && (ncx, ncy, nzb) == (L.ncx, L.ncy, L.nzb) &&
           L.npmax == max(Int(npmax), 0) && L.triclinic == tri
    L.box = (Lx, Ly, Lz); L.triclinic = tri; L.box_tri = bt
    if tri
        gv = Definitions.triclinic_geom_vector(bt)
        length(L.geom) == 12 ? copyto!(L.geom, gv) : (L.geom = CuVector{T}(gv))
    else
        length(L.geom) == 3 ? copyto!(L.geom, T[Lx, Ly, Lz]) : (L.geom = CuVector{T}(T[Lx, Ly, Lz]))
    end
    L.rlist = T(rlist)
    L.ncx = ncx; L.ncy = ncy; L.nzb = nzb; L.ncol = ncol; L.nbin = nbin
    L.mx = Int32(floor(rlist / (GEOMETRY_SHRINK * Float64(h1) / ncx)) + 1)
    L.my = Int32(floor(rlist / (GEOMETRY_SHRINK * Float64(h2) / ncy)) + 1)
    if keep
        request_build!(L)
        return false
    end
    L.NSmax = NSmax; L.nslot = nslot
    L.bin = CUDA.zeros(Int32, N)
    L.bcnt = CUDA.zeros(Int32, nbin); L.cursor = CUDA.zeros(Int32, nbin); L.border = CUDA.zeros(Int32, N)
    L.cnt = CUDA.zeros(Int32, ncol); L.nsc = CUDA.zeros(Int32, ncol)
    L.colstart = CUDA.zeros(Int32, ncol); L.col_sc_off = CUDA.zeros(Int32, ncol + 1)
    L.sc_first = CUDA.zeros(Int32, NSmax); L.sc_n = CUDA.zeros(Int32, NSmax); L.sc_col = CUDA.zeros(Int32, NSmax)
    L.ones = CUDA.ones(Int32, N); L.dummy = CUDA.zeros(T, 1); L.occ = CUDA.zeros(Int32, nslot)
    L.perm = CUDA.zeros(Int32, nslot)
    L.xs = CUDA.zeros(T, nslot); L.ys = CUDA.zeros(T, nslot); L.zs = CUDA.zeros(T, nslot); L.qs = CUDA.zeros(T, nslot)
    L.posq = CuVector{NTuple{4,T}}(undef, T === Float32 ? nslot : 1)
    fill!(L.posq, (T(NaN), T(NaN), T(NaN), zero(T)))
    L.ts = CUDA.zeros(Int32, nslot); L.ts8 = CUDA.zeros(UInt8, nslot)
    L.s6 = CUDA.zeros(T, nslot); L.s12 = CUDA.zeros(T, nslot)
    NC = CLUSTER * NSmax
    nc_f = nslot ÷ CLUSTER # 8-slot pair centers (`c = ((s - 1) >> 3) + 1`), identical in C_4 & C_8
    L.bcx = CUDA.zeros(T, NC); L.bcy = CUDA.zeros(T, NC); L.bcz = CUDA.zeros(T, NC)
    L.bhx = CUDA.zeros(T, NC); L.bhy = CUDA.zeros(T, NC); L.bhz = CUDA.zeros(T, NC)
    L.bcx_f = CUDA.zeros(T, nc_f); L.bcy_f = CUDA.zeros(T, nc_f); L.bcz_f = CUDA.zeros(T, nc_f)
    L.bb_lo = _alloc_zero_cuvec(NTuple{4,T}, T === Float32 ? 2 * NC : 1)
    L.bb_hi = _alloc_zero_cuvec(NTuple{4,T}, T === Float32 ? 2 * NC : 1)
    L.sbcx = CUDA.zeros(T, NSmax); L.sbcy = CUDA.zeros(T, NSmax); L.sbcz = CUDA.zeros(T, NSmax)
    L.sbhx = CUDA.zeros(T, NSmax); L.sbhy = CUDA.zeros(T, NSmax); L.sbhz = CUDA.zeros(T, NSmax)
    L.scio = CUDA.zeros(Int32, NSmax + 1)
    L.sc_off = CUDA.zeros(Int32, NSmax); L.sc_len = CUDA.zeros(Int32, NSmax)
    L.cluster_has_lj = CUDA.zeros(UInt8, NC); L.sc_has_lj = CUDA.zeros(UInt8, NSmax)
    L.slot_role = CUDA.zeros(UInt8, nslot)
    L.cntc = CUDA.zeros(Int32, NSmax); L.sciw = CUDA.zeros(Int32, NSmax + 1)
    L.scw_off = CUDA.zeros(Int32, NSmax); L.scw_len = CUDA.zeros(Int32, NSmax)
    L.ranged_work = (T === Float32)
    L.cl_active = CUDA.zeros(UInt8, NC)
    L.npmax = max(Int(npmax), 0)
    np1 = max(L.npmax, 1)
    L.pi = CUDA.zeros(Int32, np1); L.pj = CUDA.zeros(Int32, np1); L.pc = CUDA.zeros(T, np1)
    L.lji = CUDA.zeros(Int32, np1); L.ljj = CUDA.zeros(Int32, np1)
    L.ljs = CUDA.zeros(T, np1); L.ljin = CUDA.zeros(UInt8, np1)
    L.ex_i = CUDA.zeros(Int32, np1); L.ex_e = CUDA.zeros(Int32, np1)
    L.scan_bin = DeviceScan(nbin); L.scan_col = DeviceScan(ncol); L.scan_sc = DeviceScan(NSmax)
    L.scan_slot = DeviceScan(nslot)
    _alloc_entries!(L, max(L.necap, 1))
    isempty(L.edge_lists) || _sync_edge_lists_nslot!(L)
    L.nbuild = 0
    L.ranged_outer = false
    request_build!(L)
    return true
end

# Outer/working entry storage for capacity `necap` (all device buffers byte-zero-initialized -> initcheck=0).
function _alloc_entries!(L::ClusterPairList{T}, necap::Int; slow_cap::Int=L.slow_cap) where {T}
    L.necap = necap
    L.nexcap = L.npmax > 0 ? min(necap, L.npmax) : 1
    is_c4 = L.c_size == Int32(4)
    L.cjo = CUDA.zeros(UInt32, necap); L.xido = CUDA.zeros(Int32, necap)
    L.masks = CUDA.zeros(UInt64, is_c4 ? 1 : CLUSTER * L.nexcap)
    L.masks16 = CUDA.zeros(UInt16, is_c4 ? CLUSTER * L.nexcap : 1)
    # Allocate 2*necap UInt8 even for C_4 (zero-initialized) so C_4 reads compact m8[1..nw] (1B/entry)
    # while external MC wlist copiers reading 1..2nw remain strictly in-bounds and initcheck-clean.
    L.m8o = CUDA.zeros(UInt8, 2necap)
    L.cjf = CUDA.zeros(UInt32, necap); L.m8f = CUDA.zeros(UInt8, 2necap)
    L.cjw = CUDA.zeros(UInt32, necap); L.m8w = CUDA.zeros(UInt8, 2necap); L.xidw = CUDA.zeros(Int32, necap)
    if T === Float32
        L.m8w_fast = CUDA.zeros(UInt8, 2necap)
        sc_est = max(64 * L.NSmax, 16 * L.NSmax + min(L.npmax, 4 * L.nexcap), 4096)
        L.slow_cap = max(slow_cap, sc_est)
        L.slow_tiles = _alloc_zero_cuvec(NTuple{2,UInt64}, L.slow_cap)
    else
        L.m8w_fast = CUDA.zeros(UInt8, 1)
        L.slow_cap = 1
        L.slow_tiles = _alloc_zero_cuvec(NTuple{2,UInt64}, 1)
    end
    return L
end

"""
    ensure_capacity!(list) -> Bool

Host boundary check after a build: when the outer list overflowed, grow the
capacity to 1.25× the required entries (plus 1024) and return true (the
caller rebuilds and recaptures anything that captured the old storage).
"""
function ensure_capacity!(L::ClusterPairList)
    c = Array(getfield(L, :counts))
    (c[CL_ERR] == 0 || c[CL_ERR] == CL_ERR_FIXED64_OVERFLOW ||
     c[CL_ERR] == CL_ERR_FIXED32_OVERFLOW || c[CL_ERR] == CL_ERR_FIXED32_PROMOTE) && return false
    c[CL_ERR] == CL_ERR_NONFINITE && throw(ArgumentError("Cluster-pair list: non-finite coordinates"))
    c[CL_ERR] == CL_ERR_FIXED64_NONFINITE && throw(ArgumentError("Cluster-pair list: non-finite fixed64 force"))
    if c[CL_ERR] == CL_ERR_SLOW_CAPACITY
        req_s = max(Int(c[CL_NSLOW]), Int(c[CL_REQ]), L.slow_cap)
        _alloc_entries!(L, L.necap; slow_cap=ceil(Int, 1.5 * req_s) + 1024)
        request_build!(L)
        return true
    end
    if c[CL_ERR] == CL_ERR_EDGE_CAPACITY
        req_e = max(Int(c[CL_NEDGE]), Int(c[CL_REQ]))
        _grow_overflowed_edge_lists!(L, req_e)
        request_build!(L)
        return true
    end
    # The first sizing usually sees the most compact clusters a run will have (a lattice
    # or a minimized start), so the first allocation leaves 1.5× headroom; later growth 1.25×.
    growth = L.necap <= 1 ? 1.5 : 1.25
    _alloc_entries!(L, ceil(Int, growth * c[CL_REQ]) + 1024)
    request_build!(L)
    return true
end

"""
    request_build!(list)

Make the next device decision ([`enqueue_decide!`](@ref)) rebuild the list
(host boundary: setup, box change, capacity growth).
"""
request_build!(L::ClusterPairList) = (copyto!(view(getfield(L, :counts), CL_REQUEST:CL_REQUEST), Int32[1]); L)

"""
    request_prune!(list)

Make the next force pass run on the whole outer list and prune it (the
working list is replaced by the pruned list afterwards).
"""
function request_prune!(L::ClusterPairList)
    L.prune_pending = true
    return L
end

mark_pruned!(L::ClusterPairList, rx, ry, rz) = (_copy_coords3!(L.px0, L.py0, L.pz0, rx, ry, rz); L)

# ---------- displacement trigger (orthorhombic/triclinic, native/mixed Tr=Float64 -> Tf=Float32) ----------
function _displacement_kernel!(flags, rx, ry, rz, rx0, ry0, rz0, px0, py0, pz0,
                               box::Union{NTuple{3,<:Real},TriclinicBox3,AbstractVector{<:Real}},
                               tb2::T, tp2::T) where {T}
    tri = _is_triclinic_box(box)
    Lx, Ly, Lz = _box_lengths_T(T, box)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    rb = 0.0f0; rp = 0.0f0
    @inbounds if i <= length(rx)
        Tr = eltype(rx)
        x = rx[i]; y = ry[i]; z = rz[i]
        dx1 = T(x - Tr(rx0[i])); dy1 = T(y - Tr(ry0[i])); dz1 = T(z - Tr(rz0[i]))
        dx2 = T(x - Tr(px0[i])); dy2 = T(y - Tr(py0[i])); dz2 = T(z - Tr(pz0[i]))
        if tri
            bt = Definitions.triclinic_box_from_geom(box, T)
            dx1, dy1, dz1 = Definitions.triclinic_delta(bt, dx1, dy1, dz1)
            rb = Float32(_ratio(muladd(dx1, dx1, muladd(dy1, dy1, dz1 * dz1)), tb2))
            isfinite(rb) || (rb = Inf32)
            dx2, dy2, dz2 = Definitions.triclinic_delta(bt, dx2, dy2, dz2)
            rp = Float32(_ratio(muladd(dx2, dx2, muladd(dy2, dy2, dz2 * dz2)), tp2))
        else
            dx1 = _mic(dx1, Lx); dy1 = _mic(dy1, Ly); dz1 = _mic(dz1, Lz)
            rb = Float32(_ratio(muladd(dx1, dx1, muladd(dy1, dy1, dz1 * dz1)), tb2))
            isfinite(rb) || (rb = Inf32)
            dx2 = _mic(dx2, Lx); dy2 = _mic(dy2, Ly); dz2 = _mic(dz2, Lz)
            rp = Float32(_ratio(muladd(dx2, dx2, muladd(dy2, dy2, dz2 * dz2)), tp2))
        end
    end
    ra = _warp_max(max(rb, rp)); rb = _warp_max(rb)
    sh = CuStaticSharedArray(Float32, (2, 32))
    lane = (threadIdx().x - Int32(1)) & Int32(31); w = (threadIdx().x - Int32(1)) >> Int32(5)
    if lane == Int32(0)
        @inbounds sh[1, w + 1] = ra
        @inbounds sh[2, w + 1] = rb
    end
    sync_threads()
    if w == Int32(0)
        nw = (blockDim().x + Int32(31)) >> Int32(5)
        a = lane < nw ? (@inbounds sh[1, lane + 1]) : 0.0f0
        c = lane < nw ? (@inbounds sh[2, lane + 1]) : 0.0f0
        a = _warp_max(a); c = _warp_max(c)
        if lane == Int32(0)
            CUDA.atomic_max!(pointer(flags, 1), reinterpret(UInt32, a))
            CUDA.atomic_max!(pointer(flags, 2), reinterpret(UInt32, c))
        end
    end
    return
end

"""
    list_action(list, rx, ry, rz, half_skin, half_prune_buffer) -> :kept, :pruned or :built

`:built` when a particle moved more than `half_skin` since the build,
`:pruned` when one moved more than `half_prune_buffer` since the last prune.
"""
function list_action(L::ClusterPairList{T}, rx, ry, rz, half_skin::Real, half_prune::Real) where {T}
    th, bl = _launch1(L.N)
    fill!(L.flags, UInt32(0))
    @cuda threads=th blocks=bl _displacement_kernel!(L.flags, rx, ry, rz, L.rx0, L.ry0, L.rz0,
                                                     L.px0, L.py0, L.pz0, L.geom, T(half_skin)^2, T(half_prune)^2)
    copyto!(L.flags_host, L.flags)
    any_ratio = reinterpret(Float32, L.flags_host[1])
    any_ratio > 1.0f0 || return :kept
    return reinterpret(Float32, L.flags_host[2]) > 1.0f0 ? :built : :pruned
end

# ---------- Shared control-block error latching & triclinic AABB / shift helpers ----------

const _CP_DN_VALID = 2
const _CP_DN_ERROR = 3
const _CP_DN_REQUIRED = 9
const _CP_DN_SECTION = 23
const _CP_DN_CAPACITY_ERROR = Int64(1)
const _CP_DN_COORDINATE_ERROR = Int64(2)

@inline function _latch_err_state!(err_state, counts, sec::Int64)
    @inbounds begin
        err_state[_CP_DN_ERROR] != Int64(0) && return nothing
        err = counts[CL_ERR]
        if err == CL_ERR_CAPACITY || err == CL_ERR_SLOW_CAPACITY || err == CL_ERR_EDGE_CAPACITY ||
           err == CL_ERR_FIXED32_OVERFLOW || err == CL_ERR_FIXED32_PROMOTE
            err_state[_CP_DN_ERROR] = _CP_DN_CAPACITY_ERROR
            err_state[_CP_DN_VALID] = Int64(0)
            req = err == CL_ERR_SLOW_CAPACITY ? max(counts[CL_REQ], counts[CL_NSLOW]) :
                  (err == CL_ERR_EDGE_CAPACITY ? max(counts[CL_REQ], counts[CL_NEDGE]) :
                  (err == CL_ERR_CAPACITY ? counts[CL_REQ] : Int32(0)))
            err_state[_CP_DN_REQUIRED] = Int64(req)
            sec > Int64(0) && (err_state[_CP_DN_SECTION] = sec)
        elseif err != Int32(0) && err != CL_ERR_FIXED64_OVERFLOW
            err_state[_CP_DN_ERROR] = _CP_DN_COORDINATE_ERROR
            err_state[_CP_DN_VALID] = Int64(0)
        end
    end
    return nothing
end

# Exact minimum periodic distance² between two Cartesian AABBs in a lower-triangular triclinic cell.
@inline function _bbgap2_tri(c1x::T, c1y::T, c1z::T, h1x::T, h1y::T, h1z::T,
                             c2x::T, c2y::T, c2z::T, h2x::T, h2y::T, h2z::T,
                             bt::TriclinicBox3{T}) where {T}
    dx = c1x - c2x; dy = c1y - c2y; dz = c1z - c2z
    f0x, f0y, f0z = Definitions.cart_to_frac(bt, dx, dy, dz)
    kx0 = round(f0x); ky0 = round(f0y); kz0 = round(f0z)
    sx = h1x + h2x; sy = h1y + h2y; sz = h1z + h2z
    rx0 = muladd(-kz0, bt.cx, muladd(-ky0, bt.bx, muladd(-kx0, bt.ax, dx)))
    ry0 = muladd(-kz0, bt.cy, muladd(-ky0, bt.by, dy))
    rz0 = muladd(-kz0, bt.cz, dz)
    gx0 = max(zero(T), abs(rx0) - sx); gy0 = max(zero(T), abs(ry0) - sy); gz0 = max(zero(T), abs(rz0) - sz)
    best = muladd(gx0, gx0, muladd(gy0, gy0, gz0 * gz0))
    best == zero(T) && return best
    for dkz in Int32(-1):Int32(1)
        tz = kz0 + T(dkz)
        gz = max(zero(T), abs(muladd(-tz, bt.cz, dz)) - sz)
        gz2 = gz * gz
        gz2 >= best && continue
        for dky in Int32(-1):Int32(1)
            ty = ky0 + T(dky)
            gy = max(zero(T), abs(muladd(-tz, bt.cy, muladd(-ty, bt.by, dy))) - sy)
            gyz2 = muladd(gy, gy, gz2)
            gyz2 >= best && continue
            rx_base = muladd(-tz, bt.cx, muladd(-ty, bt.bx, dx))
            tx = round(rx_base * bt.inv_ax)
            rx = muladd(-tx, bt.ax, rx_base)
            gx = max(zero(T), abs(rx) - sx)
            best = min(best, muladd(gx, gx, gyz2))
            if abs(rx) + sx > T(0.5) * bt.ax
                tx2 = tx + ifelse(rx >= zero(T), one(T), -one(T))
                gx2 = max(zero(T), abs(muladd(-tx2, bt.ax, rx_base)) - sx)
                best = min(best, muladd(gx2, gx2, gyz2))
            end
        end
    end
    return best
end

@inline function _bbgap2_box(c1x::T, c1y::T, c1z::T, h1x::T, h1y::T, h1z::T,
                             c2x::T, c2y::T, c2z::T, h2x::T, h2y::T, h2z::T,
                             hx::T, hy::T, hz::T, Lx::T, Ly::T, Lz::T,
                             box, ::Val{TRI}) where {T,TRI}
    if TRI
        return _bbgap2_tri(c1x, c1y, c1z, h1x, h1y, h1z, c2x, c2y, c2z, h2x, h2y, h2z,
                           Definitions.triclinic_box_from_geom(box, T))
    end
    return _bbgap2_h(c1x, c1y, c1z, h1x, h1y, h1z, c2x, c2y, c2z, h2x, h2y, h2z, hx, hy, hz, Lx, Ly, Lz)
end

# Exact 27-shift safety proof for any triclinic cell: every nonzero lattice vector satisfies
# `||v|| >= hmin = min(h1, h2, h3)`, so shift `k ∈ 0..26` is exact whenever
# `||(cS - cj) - s_k|| + diag_S + diag_j + safe_pad < hmin` (with `safe_pad = 1.1*(r_prune + skin)`).
@inline function _compute_entry_shift_tri(cSx::T, cSy::T, cSz::T, hSx::T, hSy::T, hSz::T,
                                          bx::T, by::T, bz::T, hcx::T, hcy::T, hcz::T,
                                          bt::TriclinicBox3{T}, rlist::T, safe_pad::T) where {T}
    h1, h2, h3 = Definitions.triclinic_perp_heights(bt)
    hmin = min(h1, h2, h3)
    lmax = max(bt.ax, bt.by, bt.cz)
    diagS = sqrt(muladd(hSx, hSx, muladd(hSy, hSy, hSz * hSz)))
    diagC = sqrt(muladd(hcx, hcx, muladd(hcy, hcy, hcz * hcz)))
    dx = cSx - bx; dy = cSy - by; dz = cSz - bz
    fx, fy, fz = Definitions.cart_to_frac(bt, dx, dy, dz)
    sx = unsafe_trunc(Int32, round(fx))
    sy = unsafe_trunc(Int32, round(fy))
    sz = unsafe_trunc(Int32, round(fz))
    in27 = (abs(sx) <= Int32(1)) & (abs(sy) <= Int32(1)) & (abs(sz) <= Int32(1))
    shx = muladd(T(sz), bt.cx, muladd(T(sy), bt.bx, T(sx) * bt.ax))
    shy = muladd(T(sz), bt.cy, T(sy) * bt.by)
    shz = T(sz) * bt.cz
    rdx = dx - shx; rdy = dy - shy; rdz = dz - shz
    rdist = sqrt(muladd(rdx, rdx, muladd(rdy, rdy, rdz * rdz)))
    safe = in27 & (lmax <= T(40) * rlist) & (diagS < T(0.30) * hmin) & (diagC < T(0.30) * hmin) &
           (rdist + diagS + diagC + safe_pad < hmin)
    return safe ? (((Int32(1) + sx) + Int32(3) * (Int32(1) + sy) + Int32(9) * (Int32(1) + sz)) % UInt32) : UInt32(27)
end

@inline function _shift_vec_tri_or_ortho(k::Int32, Lx::T, Ly::T, Lz::T, box, ::Val{TRI}) where {T,TRI}
    if TRI
        sx, sy, sz = Definitions.triclinic_shift_vec(Definitions.triclinic_box_from_geom(box, T), k)
        return (sx, sy, sz, zero(T))
    end
    return _shift_vec(k, Lx, Ly, Lz)
end

@inline function _mic_tri_or_ortho(dx::T, dy::T, dz::T, Lx::T, Ly::T, Lz::T, box, ::Val{TRI}) where {T,TRI}
    if TRI
        return Definitions.triclinic_delta(Definitions.triclinic_box_from_geom(box, T), dx, dy, dz)
    end
    return _mic(dx, Lx), _mic(dy, Ly), _mic(dz, Lz)
end

@inline _wlist_sci(L::ClusterPairList) = L.ranged_work ? _RangedSlice(L.scw_off, L.scw_len) : L.sciw
@inline _wlist_alt_sci(L::ClusterPairList) = L.ranged_work ? _RangedSlice(L.scw_off_alt, L.scw_len_alt) : L.sciw_alt
@inline wlist_ranged(L::ClusterPairList) = (L.scw_off, L.scw_len, L.cjw, L.m8w, L.xidw)
@inline function _unpack_wlist(L::ClusterPairList, lst)
    lst === :live && return (_wlist_sci(L), L.cjw, L.m8w, L.xidw)
    lst === :alt && return (_wlist_alt_sci(L), L.cjw_alt, L.m8w_alt, L.xidw_alt)
    if lst isa NTuple{5,Any}
        return (_RangedSlice(lst[1], lst[2]), lst[3], lst[4], lst[5])
    elseif lst isa NamedTuple
        sci = hasproperty(lst, :scw_off) ? _RangedSlice(lst.scw_off, lst.scw_len) : lst.sciw
        return (sci, lst.cjw, lst.m8w, lst.xidw)
    end
    sci, cj, m8, xid = lst
    (sci === L.sciw && L.ranged_work) && (sci = _wlist_sci(L))
    return (sci, cj, m8, xid)
end
