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
const CL_NX = 14      # allocated exclusion mask blocks in `masks`
const CL_NSLOW = 15   # split-tile slow (self/excluded/MIC) tile count in `slow_tiles`
const CL_LEN = 15

# CL_ERR codes
const CL_ERR_CAPACITY = Int32(1)
const CL_ERR_NONFINITE = Int32(2)
const CL_ERR_FIXED64_OVERFLOW = Int32(4)
const CL_ERR_FIXED64_NONFINITE = Int32(5)
const CL_ERR_SLOW_CAPACITY = Int32(6)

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
function ClusterPairList(N::Integer, box::NTuple{3,<:Real}, ::Type{T}) where {T}
    e(::Type{S}) where {S} = CuVector{S}(undef, 0)
    es = DeviceScan(1)
    z = Int32(0)
    return ClusterPairList{T}(Int(N), T.(box), CuVector{T}(collect(T.(box))), zero(T), z, z, z, z, z, 0, 0, 0, 0, 0, 0, 0,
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
                              e(Int32), e(Int32), e(UInt8), e(NTuple{2,UInt64}), 0, e(Int32))
end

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

function setup!(L::ClusterPairList{T}, box::NTuple{3,<:Real}, rlist::Real, npmax::Integer;
                z_extent::Union{Nothing,Real}=nothing) where {T}
    N = L.N
    Lx, Ly, Lz = T.(box)
    min(Lx, Ly, Lz) > 2 * rlist ||
        throw(ArgumentError("cluster-pair list radius $(rlist) needs every box length above $(2rlist)."))
    z_eff = z_extent === nothing ? Float64(Lz) : clamp(Float64(z_extent), 0.2 * Float64(Lz), Float64(Lz))
    rho = N / (Float64(Lx) * Float64(Ly) * z_eff)
    b = cbrt(SUPER / rho)
    ncx = Int32(max(1, round(Int, Float64(Lx) / b))); ncy = Int32(max(1, round(Int, Float64(Ly) / b)))
    ncol = Int(ncx) * Int(ncy)
    nzb = Int32(max(1, round(Int, Float64(Lz) * rho * (Float64(Lx) / ncx) * (Float64(Ly) / ncy) / 4)))
    same = getfield(L, :nslot) > 0 && L.box == (Lx, Ly, Lz) && L.rlist == T(rlist) &&
           L.npmax == max(Int(npmax), 0) && (ncx, ncy, nzb) == (L.ncx, L.ncy, L.nzb)
    same && return false
    nbin = ncol * Int(nzb)
    nbin < typemax(Int32) || throw(ArgumentError("cluster-pair binning exceeds Int32 range."))
    NSmax = cld(N, SUPER) + ncol
    nslot = SUPER * NSmax
    # Box changes that keep every buffer size (barostat events) only update the
    # geometry scalars; graphs that captured them are re-instantiated by the owner.
    keep = getfield(L, :nslot) > 0 && (ncx, ncy, nzb) == (L.ncx, L.ncy, L.nzb) && L.npmax == max(Int(npmax), 0)
    L.box = (Lx, Ly, Lz); copyto!(L.geom, T[Lx, Ly, Lz])
    L.rlist = T(rlist)
    L.ncx = ncx; L.ncy = ncy; L.nzb = nzb; L.ncol = ncol; L.nbin = nbin
    # column search span with a 2% shrink allowance: the device box may change between
    # host setups (device barostat); a larger change is caught on the device
    L.mx = Int32(floor(rlist / (GEOMETRY_SHRINK * Lx / ncx)) + 1)
    L.my = Int32(floor(rlist / (GEOMETRY_SHRINK * Ly / ncy)) + 1)
    if keep
        request_build!(L)
        return false
    end
    L.NSmax = NSmax; L.nslot = nslot
    L.bin = CuVector{Int32}(undef, N)
    L.bcnt = CUDA.zeros(Int32, nbin); L.cursor = CUDA.zeros(Int32, nbin); L.border = CuVector{Int32}(undef, N)
    L.cnt = CUDA.zeros(Int32, ncol); L.nsc = CUDA.zeros(Int32, ncol)
    L.colstart = CUDA.zeros(Int32, ncol); L.col_sc_off = CUDA.zeros(Int32, ncol + 1)
    L.sc_first = CUDA.zeros(Int32, NSmax); L.sc_n = CUDA.zeros(Int32, NSmax); L.sc_col = CUDA.zeros(Int32, NSmax)
    L.ones = CUDA.ones(Int32, N); L.dummy = CuVector{T}(undef, 1); L.occ = CUDA.zeros(Int32, nslot)
    L.perm = CUDA.zeros(Int32, nslot)
    L.xs = CuVector{T}(undef, nslot); L.ys = similar(L.xs); L.zs = similar(L.xs); L.qs = similar(L.xs)
    L.posq = CuVector{NTuple{4,T}}(undef, T === Float32 ? nslot : 1)
    fill!(L.posq, (T(NaN), T(NaN), T(NaN), zero(T)))
    L.ts = CuVector{Int32}(undef, nslot); L.s6 = similar(L.xs); L.s12 = similar(L.xs)
    NC = CLUSTER * NSmax
    L.bcx = CuVector{T}(undef, NC); L.bcy = similar(L.bcx); L.bcz = similar(L.bcx)
    L.bhx = similar(L.bcx); L.bhy = similar(L.bcx); L.bhz = similar(L.bcx)
    L.bcx_f = CUDA.zeros(T, NC); L.bcy_f = CUDA.zeros(T, NC); L.bcz_f = CUDA.zeros(T, NC)
    L.bb_lo = CuVector{NTuple{4,T}}(undef, T === Float32 ? 2 * NC : 1)
    L.bb_hi = CuVector{NTuple{4,T}}(undef, T === Float32 ? 2 * NC : 1)
    L.sbcx = CuVector{T}(undef, NSmax); L.sbcy = similar(L.sbcx); L.sbcz = similar(L.sbcx)
    L.sbhx = similar(L.sbcx); L.sbhy = similar(L.sbcx); L.sbhz = similar(L.sbcx)
    L.scio = CUDA.zeros(Int32, NSmax + 1)
    L.cntc = CUDA.zeros(Int32, NSmax); L.sciw = CUDA.zeros(Int32, NSmax + 1)
    L.npmax = max(Int(npmax), 0)
    np1 = max(L.npmax, 1)
    L.pi = CUDA.zeros(Int32, np1); L.pj = CUDA.zeros(Int32, np1); L.pc = CUDA.zeros(T, np1)
    L.lji = CUDA.zeros(Int32, np1); L.ljj = CUDA.zeros(Int32, np1)
    L.ljs = CUDA.zeros(T, np1); L.ljin = CUDA.zeros(UInt8, np1)
    L.ex_i = CUDA.zeros(Int32, np1); L.ex_e = CUDA.zeros(Int32, np1)
    L.scan_bin = DeviceScan(nbin); L.scan_col = DeviceScan(ncol); L.scan_sc = DeviceScan(NSmax)
    L.scan_slot = DeviceScan(nslot)
    _alloc_entries!(L, max(L.necap, 1))
    L.nbuild = 0
    request_build!(L)
    return true
end

# Outer/working entry storage for capacity `necap`.
function _alloc_entries!(L::ClusterPairList{T}, necap::Int; slow_cap::Int=L.slow_cap) where {T}
    L.necap = necap
    L.nexcap = L.npmax > 0 ? min(necap, L.npmax) : 1
    L.cjo = CUDA.zeros(UInt32, necap); L.xido = CUDA.zeros(Int32, necap)
    L.masks = CUDA.zeros(UInt64, CLUSTER * L.nexcap)
    L.m8o = CUDA.zeros(UInt8, 2necap)
    L.cjf = CUDA.zeros(UInt32, necap); L.m8f = CUDA.zeros(UInt8, 2necap)
    L.cjw = CUDA.zeros(UInt32, necap); L.m8w = CUDA.zeros(UInt8, 2necap); L.xidw = CUDA.zeros(Int32, necap)
    if T === Float32
        L.m8w_fast = CUDA.zeros(UInt8, 2necap)
        sc_est = max(64 * L.NSmax, 16 * L.NSmax + min(L.npmax, 4 * L.nexcap), 4096)
        L.slow_cap = max(slow_cap, sc_est)
        L.slow_tiles = CuVector{NTuple{2,UInt64}}(undef, L.slow_cap)
    else
        L.m8w_fast = CUDA.zeros(UInt8, 1)
        L.slow_cap = 1
        L.slow_tiles = CuVector{NTuple{2,UInt64}}(undef, 1)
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
    (c[CL_ERR] == 0 || c[CL_ERR] == CL_ERR_FIXED64_OVERFLOW) && return false
    c[CL_ERR] == CL_ERR_NONFINITE && throw(ArgumentError("Cluster-pair list: non-finite coordinates"))
    if c[CL_ERR] == CL_ERR_SLOW_CAPACITY
        req_s = max(Int(c[CL_NSLOW]), Int(c[CL_REQ]), L.slow_cap)
        _alloc_entries!(L, L.necap; slow_cap=ceil(Int, 1.5 * req_s) + 1024)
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

mark_pruned!(L::ClusterPairList, rx, ry, rz) = (kcopy!(L.px0, rx); kcopy!(L.py0, ry); kcopy!(L.pz0, rz); L)

# ---------- displacement trigger ----------
# One kernel per evaluation: per particle the displacement ratios since the
# build (÷ half skin) and since the last prune (÷ half prune buffer), reduced
# per block and combined with an integer atomic max (non-negative floats order
# like their bit patterns) into flags[1] = max of both ratios, flags[2] =
# build ratio. The host reads the two words from pinned memory.

function _displacement_kernel!(flags, rx, ry, rz, rx0, ry0, rz0, px0, py0, pz0,
                               box::Union{NTuple{3,T},AbstractVector{T}},
                               tb2::T, tp2::T) where {T}
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))   # tuple or device geometry
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    rb = 0.0f0; rp = 0.0f0
    @inbounds if i <= length(rx)
        x = rx[i]; y = ry[i]; z = rz[i]
        dx = _mic(x - rx0[i], Lx); dy = _mic(y - ry0[i], Ly); dz = _mic(z - rz0[i], Lz)
        rb = Float32(_ratio(dx * dx + dy * dy + dz * dz, tb2))
        isfinite(rb) || (rb = Inf32)       # non-finite motion: rebuild (which flags it)
        dx = _mic(x - px0[i], Lx); dy = _mic(y - py0[i], Ly); dz = _mic(z - pz0[i], Lz)
        rp = Float32(_ratio(dx * dx + dy * dy + dz * dz, tp2))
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
