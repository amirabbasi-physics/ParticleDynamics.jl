# =========================
#   Shared mesh utilities, tile geometry, and SMEM super-cluster helpers
# =========================
# Grids are column-major `(K₁, K₂, K₃)` arrays addressed through a flat view:
# node (n₁, n₂, n₃) (0-based) lives at n₁ + K₁ (n₂ + K₂ n₃) + 1.

# Read-only device array wrapper (`CUDA.Const` for `CuDeviceArray`, pass-through for tuples/custom wrappers).
@inline _const_ro(a::CuDeviceArray) = CUDA.Const(a)
@inline _const_ro(a) = a

# 16-byte aligned LDG.128 load for slot-packed `(x, y, z, q)` coordinates.
# Do NOT wrap `posq` in `CUDA.Const` when passing here (`!invariant.load` is emitted directly).
let (sig, cast, ptr) = VERSION >= v"1.12-" ?
        ("ptr addrspace(1) %p", "", "ptr addrspace(1) %p") :
        ("i8 addrspace(1)* %p", "%q = bitcast i8 addrspace(1)* %p to <4 x float> addrspace(1)*\n        ", "<4 x float> addrspace(1)* %q")
    ir = """
    define [4 x float] @entry($sig) #0 {
        $(cast)%v = load <4 x float>, $ptr, align 16, !invariant.load !0
        %x = extractelement <4 x float> %v, i32 0
        %y = extractelement <4 x float> %v, i32 1
        %z = extractelement <4 x float> %v, i32 2
        %w = extractelement <4 x float> %v, i32 3
        %r0 = insertvalue [4 x float] undef, float %x, 0
        %r1 = insertvalue [4 x float] %r0, float %y, 1
        %r2 = insertvalue [4 x float] %r1, float %z, 2
        %r3 = insertvalue [4 x float] %r2, float %w, 3
        ret [4 x float] %r3
    }
    attributes #0 = { alwaysinline nounwind readonly }
    !0 = !{}
    """
    @eval @inline function _ldg_posq(posq::CuDeviceVector{NTuple{4,Float32}}, idx::Int32)
        return Base.llvmcall(($ir, "entry"), NTuple{4,Float32}, Tuple{Core.LLVMPtr{NTuple{4,Float32},1}}, pointer(posq, idx))
    end
end
@inline _ldg_posq(posq, idx::Int32) = @inbounds posq[idx]

# 2-bit bijection on 0..63 matching C_8 low-4/high-4 packing:
# warps 0..1 (atom 0..31) visit low-4 slots 0..3 of all 8 C_8 clusters;
# warps 2..3 (atom 32..63) visit high-4 slots 4..7 of all 8 C_8 clusters.
@inline _remap_c8(atom::Int32) =
    ((atom & Int32(28)) << Int32(1)) | ((atom >> Int32(3)) & Int32(4)) | (atom & Int32(3))

# Non-finite coordinates map to node 0, so spread/gather stay in bounds; the run
# is invalid and the neighbor/cluster list check reports it at the next boundary.
@inline function _grid_coordinate(x::T, L::T, K::Int32) where {T<:AbstractFloat}
    s = x / L
    s -= floor(s)
    u = s * T(K)
    isfinite(u) || return zero(T)
    return u >= T(K) ? u - T(K) : u
end

@inline function _grid_coordinate_inv(x::T, inv_L::T, K::Int32) where {T<:AbstractFloat}
    s = x * inv_L
    s -= floor(s)
    u = s * T(K)
    isfinite(u) || return zero(T)
    return u >= T(K) ? u - T(K) : u
end

@inline function _grid_coordinate_mixed(x::Tr, inv_L_r::Tr, K::Int32, ::Type{T}) where {Tr<:AbstractFloat,T<:AbstractFloat}
    s = x * inv_L_r
    s -= floor(s)
    u = T(s * Tr(K))
    isfinite(u) || return zero(T)
    return u >= T(K) ? u - T(K) : u
end

# Fused single-floor grid cell + local offset for P = 4 ProlatePolyStencil (avoids
# duplicate floor/trunc and eliminates the redundant upper wrap branch since fl <= K - 1).
@inline function _grid_cell_p4(::ProlatePolyStencil{4,T,D,2}, x::T, inv_L::T, K::Int32) where {T,D}
    fr = x * inv_L
    fr -= floor(fr)
    u = fr * T(K)
    u = isfinite(u) ? (u >= T(K) ? u - T(K) : u) : zero(T)
    fl = floor(u)
    k0 = unsafe_trunc(Int32, fl) - Int32(1)
    b = k0 < Int32(0) ? k0 + K : k0
    return b, (u - fl) - T(0.5)
end
@inline function _grid_cell_p4(s, x::T, inv_L::T, K::Int32) where {T}
    u = _grid_coordinate_inv(x, inv_L, K)
    return _wrap_node(_window_base(s, u), K), u
end

@inline function _wrap_node(n::Int32, K::Int32)
    n < Int32(0) && return n + K
    n >= K && return n - K
    return n
end

@inline function _warp_sum(v::Float64)
    v += shfl_down_sync(0xffffffff, v, 16)
    v += shfl_down_sync(0xffffffff, v, 8)
    v += shfl_down_sync(0xffffffff, v, 4)
    v += shfl_down_sync(0xffffffff, v, 2)
    v += shfl_down_sync(0xffffffff, v, 1)
    return v
end

# Block-level reduction of 7 Float64 partials into `acc[1:7]` with one atomic
# per component per block. Every thread of the block must call it.
# Explicitly unrolled (no closure, no runtime tuple indexing -> 0 B local spill).
@inline function _block_accumulate7!(acc, vals::NTuple{7,Float64})
    shared = CuStaticSharedArray(Float64, (7, 32))
    tid0 = threadIdx().x - Int32(1)
    lane = (tid0 & Int32(31)) + Int32(1)
    warp = (tid0 >> Int32(5)) + Int32(1)
    nwarps = (blockDim().x + Int32(31)) >> Int32(5)
    s1 = _warp_sum(vals[1]); s2 = _warp_sum(vals[2]); s3 = _warp_sum(vals[3]); s4 = _warp_sum(vals[4])
    s5 = _warp_sum(vals[5]); s6 = _warp_sum(vals[6]); s7 = _warp_sum(vals[7])
    if lane == Int32(1)
        @inbounds begin
            shared[1, warp] = s1; shared[2, warp] = s2; shared[3, warp] = s3; shared[4, warp] = s4
            shared[5, warp] = s5; shared[6, warp] = s6; shared[7, warp] = s7
        end
    end
    sync_threads()
    if warp == Int32(1)
        ok = lane <= nwarps
        @inbounds begin
            t1 = _warp_sum(ok ? shared[1, lane] : 0.0)
            t2 = _warp_sum(ok ? shared[2, lane] : 0.0)
            t3 = _warp_sum(ok ? shared[3, lane] : 0.0)
            t4 = _warp_sum(ok ? shared[4, lane] : 0.0)
            t5 = _warp_sum(ok ? shared[5, lane] : 0.0)
            t6 = _warp_sum(ok ? shared[6, lane] : 0.0)
            t7 = _warp_sum(ok ? shared[7, lane] : 0.0)
        end
        if lane == Int32(1)
            Definitions.@red acc[1] += t1
            Definitions.@red acc[2] += t2
            Definitions.@red acc[3] += t3
            Definitions.@red acc[4] += t4
            Definitions.@red acc[5] += t5
            Definitions.@red acc[6] += t6
            Definitions.@red acc[7] += t7
        end
    end
    return nothing
end

const MESH_LANES = 16

@inline _stencil_order(::BSplineStencil{P}) where {P} = P
@inline _stencil_order(::ProlateStencil{P}) where {P} = P
@inline _stencil_order(::ProlatePolyStencil{P}) where {P} = P

# Element j (0-based, lane-dependent) of a tuple by a compile-time unrolled select:
# literal tuple indices guarantee LLVM lowers to register-only `selp` with 0 B `.local` spill.
@generated function _tsel(t::NTuple{K,T}, j::Int32) where {K,T}
    ex = Expr(:block, Expr(:meta, :inline), :(r = t[1]))
    for k in 2:K
        push!(ex.args, :(r = ifelse(j == Int32($(k - 1)), t[$k], r)))
    end
    push!(ex.args, :(return r))
    return ex
end
@inline _tsel(t::NTuple{K,T}, j::Integer) where {K,T} = _tsel(t, Int32(j))

@inline _window_base(::BSplineStencil{P}, u::T) where {P,T} = unsafe_trunc(Int32, floor(u)) - Int32(P - 1)
@inline _window_base(::ProlateStencil{P}, u::T) where {P,T} =
    iseven(P) ? unsafe_trunc(Int32, floor(u)) - Int32(P ÷ 2 - 1) : unsafe_trunc(Int32, floor(u + T(0.5))) - Int32((P - 1) ÷ 2)
@inline _window_base(::ProlatePolyStencil{P}, u::T) where {P,T} = first(_prolate_cell(Val(P), u))

# -------------------------
# Super-cluster SMEM tile capacities & configuration
# -------------------------
const SPREAD_SMEM_THREADS = 256
const SPREAD_P4_SMEM_THREADS = 128        # tpa2 (2 threads/atom, 4 warps/block; dual-mesh & compat)
const SPREAD_P4_SINGLE_SMEM_THREADS = 64  # tpa1 (1 thread/atom, 2 warps/block; single-mesh P=4)
const SPREAD_TILE_CAP_F32 = 2197          # 13³ (8.6 KiB Float32; P=5 max tier)
const SPREAD_P6_TILE_CAP_F32 = 2560       # 10.0 KiB Float32 (P>=6 dense meshes)
const SPREAD_TILE_CAP_F64 = 1331          # 11³ (10.4 KiB Float64)
const SPREAD_P4_SMALL_TILE_CAP_F32 = 1280 # 5.0 KiB Float32 (max active blocks/SM on standard P=4 meshes)
const SPREAD_P4_TILE_CAP_F32 = 1536       # 6.0 KiB Float32 (medium-density P=4 meshes)
const SPREAD_P4_LARGE_TILE_CAP_F32 = 1792 # 7.0 KiB Float32 (dense P=4 meshes up to 12³ = 1728 voxels)
const SPREAD_P4_TILE_CAP_F64 = 1331       # 11³ (10.4 KiB Float64)
const SPREAD_DUAL_TILE_CAP_F32 = 2197     # 13³ single-tile sequential (8.6 KiB Float32; covers P=5)
const SPREAD_DUAL_LARGE_TILE_CAP_F32 = 2560 # 10.0 KiB Float32 single-tile sequential (covers P=6)
const SPREAD_DUAL_TILE_CAP_F64 = 1331     # 11³ single-tile sequential (10.4 KiB Float64)
const SPREAD_P4_DUAL_SMALL_TILE_CAP_F32 = 1024 # 4.0 KiB single-tile / 8.0 KiB compat (compact LJPME)
const SPREAD_P4_DUAL_MED_TILE_CAP_F32 = 1280   # 5.0 KiB single-tile / 10.0 KiB compat (medium LJPME)
const SPREAD_P4_DUAL_TILE_CAP_F32 = 1728  # 12³ (6.8 KiB single-tile / 13.5 KiB compat; covers 80³ tiles)
const SPREAD_P4_DUAL_TILE_CAP_F64 = 1000

const GATHER_SMEM_THREADS = 64
const GATHER_P4_SMEM_THREADS = 128        # tpa2 (2 threads/atom, 4 warps/block; dual-mesh P=4 compat)
const GATHER_P4_SMALL_TILE_CAP_F32 = 1280 # 5.0 KiB Float32 (max active blocks/SM on standard P=4 meshes)
const GATHER_TILE_CAP_F32 = 1536          # 6.0 KiB Float32 (medium-density P=4 / small P=5)
const GATHER_P4_LARGE_TILE_CAP_F32 = 1792 # 7.0 KiB Float32 (dense P=4 / med P=5 / small P=6)
const GATHER_LARGE_TILE_CAP_F32 = 2197    # 13³ (8.6 KiB Float32; dense P=5 / med P=6)
const GATHER_P6_TILE_CAP_F32 = 2560       # 10.0 KiB Float32 (dense P>=6 meshes)
const GATHER_TILE_CAP_F64 = 1331          # 11³ = 10.4 KiB Float64
const GATHER_DUAL_TILE_CAP_F32 = 2197     # 13³ single-tile sequential (8.6 KiB Float32; covers P=5)
const GATHER_DUAL_LARGE_TILE_CAP_F32 = 2560 # 10.0 KiB Float32 single-tile sequential (covers P=6)
const GATHER_P4_DUAL_SMALL_TILE_CAP_F32 = 1024 # 4.0 KiB single-tile / 8.0 KiB compat
const GATHER_P4_DUAL_MED_TILE_CAP_F32 = 1280   # 5.0 KiB single-tile / 10.0 KiB compat
const GATHER_P4_DUAL_TILE_CAP_F32 = 1728  # 12³ (6.8 KiB single-tile / 13.5 KiB compat)
const GATHER_DUAL_TILE_CAP_F64 = 1331     # 11³ single-tile sequential (10.4 KiB Float64)

@inline _spread_tile_cap(::Type{Float32}) = Val(SPREAD_TILE_CAP_F32)
@inline _spread_tile_cap(::Type{Float64}) = Val(SPREAD_TILE_CAP_F64)
@inline _spread_tile_cap(::Type{Float32}, ::Val{4}) = Val(SPREAD_P4_TILE_CAP_F32)
@inline _spread_tile_cap(::Type{Float64}, ::Val{4}) = Val(SPREAD_P4_TILE_CAP_F64)
@inline _spread_tile_cap(::Type{T}, ::Val{P}) where {T,P} = _spread_tile_cap(T)

@inline _spread_dual_tile_cap(::Type{Float32}) = Val(SPREAD_DUAL_TILE_CAP_F32)
@inline _spread_dual_tile_cap(::Type{Float64}) = Val(SPREAD_DUAL_TILE_CAP_F64)
@inline _spread_dual_tile_cap(::Type{Float32}, ::Val{4}) = Val(SPREAD_P4_DUAL_TILE_CAP_F32)
@inline _spread_dual_tile_cap(::Type{Float64}, ::Val{4}) = Val(SPREAD_P4_DUAL_TILE_CAP_F64)
@inline _spread_dual_tile_cap(::Type{T}, ::Val{P}) where {T,P} = _spread_dual_tile_cap(T)

@inline _gather_tile_cap(::Type{Float32}) = Val(GATHER_LARGE_TILE_CAP_F32)
@inline _gather_tile_cap(::Type{Float64}) = Val(GATHER_TILE_CAP_F64)
@inline _gather_tile_cap(::Type{T}, ::Val{P}) where {T,P} = _gather_tile_cap(T)

@inline _gather_dual_tile_cap(::Type{Float32}) = Val(GATHER_DUAL_TILE_CAP_F32)
@inline _gather_dual_tile_cap(::Type{Float64}) = Val(GATHER_DUAL_TILE_CAP_F64)
@inline _gather_dual_tile_cap(::Type{Float32}, ::Val{4}) = Val(GATHER_P4_DUAL_TILE_CAP_F32)
@inline _gather_dual_tile_cap(::Type{T}, ::Val{P}) where {T,P} = _gather_dual_tile_cap(T)

@inline _spread_tile_cap_int(::Type{Float32}) = SPREAD_TILE_CAP_F32
@inline _spread_tile_cap_int(::Type{Float64}) = SPREAD_TILE_CAP_F64
@inline _spread_tile_cap_int(::Type{Float32}, P::Integer) =
    P == 4 ? SPREAD_P4_LARGE_TILE_CAP_F32 : (P == 5 ? SPREAD_TILE_CAP_F32 : SPREAD_P6_TILE_CAP_F32)
@inline _spread_tile_cap_int(::Type{Float64}, P::Integer) = P == 4 ? SPREAD_P4_TILE_CAP_F64 : SPREAD_TILE_CAP_F64
@inline _spread_dual_tile_cap_int(::Type{Float32}) = SPREAD_DUAL_TILE_CAP_F32
@inline _spread_dual_tile_cap_int(::Type{Float64}) = SPREAD_DUAL_TILE_CAP_F64
@inline _spread_dual_tile_cap_int(::Type{Float32}, P::Integer) =
    P == 4 ? SPREAD_P4_DUAL_TILE_CAP_F32 : (P == 5 ? SPREAD_DUAL_TILE_CAP_F32 : SPREAD_DUAL_LARGE_TILE_CAP_F32)
@inline _spread_dual_tile_cap_int(::Type{Float64}, P::Integer) = P == 4 ? SPREAD_P4_DUAL_TILE_CAP_F64 : SPREAD_DUAL_TILE_CAP_F64
@inline _gather_tile_cap_int(::Type{Float32}) = GATHER_LARGE_TILE_CAP_F32
@inline _gather_tile_cap_int(::Type{Float64}) = GATHER_TILE_CAP_F64
@inline _gather_tile_cap_int(::Type{Float32}, P::Integer) =
    P == 4 ? GATHER_P4_LARGE_TILE_CAP_F32 : (P == 5 ? GATHER_LARGE_TILE_CAP_F32 : GATHER_P6_TILE_CAP_F32)
@inline _gather_tile_cap_int(::Type{T}, ::Integer) where {T} = _gather_tile_cap_int(T)
@inline _gather_dual_tile_cap_int(::Type{Float32}) = GATHER_DUAL_TILE_CAP_F32
@inline _gather_dual_tile_cap_int(::Type{Float64}) = GATHER_DUAL_TILE_CAP_F64
@inline _gather_dual_tile_cap_int(::Type{Float32}, P::Integer) =
    P == 4 ? GATHER_P4_DUAL_TILE_CAP_F32 : (P == 5 ? GATHER_DUAL_TILE_CAP_F32 : GATHER_DUAL_LARGE_TILE_CAP_F32)
@inline _gather_dual_tile_cap_int(::Type{Float64}, ::Integer) = GATHER_DUAL_TILE_CAP_F64

# Mesh-density tier for single-mesh P = 4 Float32 static SMEM tile capacity (100% hardware-general).
@inline function _p4_single_tile_tier(N::Integer, K1::Integer, K2::Integer, K3::Integer)
    M = Float64(K1) * Float64(K2) * Float64(K3)
    side = cbrt(64.0 * M / Float64(max(N, 1))) + 3.0
    v = side * side * side
    v <= 720.0 && return 1
    v <= 920.0 && return 2
    return 3
end

# Mesh-density tier for dual-mesh P = 4 Float32 static SMEM tile capacity (1024 / 1280 / 1728).
@inline function _p4_dual_tile_tier(N::Integer, K1::Integer, K2::Integer, K3::Integer)
    M = Float64(K1) * Float64(K2) * Float64(K3)
    side = cbrt(64.0 * M / Float64(max(N, 1))) + 3.0
    v = side * side * side
    v <= 590.0 && return 1
    v <= 740.0 && return 2
    return 3
end

# Super-cluster SMEM spread/gather requires the typical 64-atom tile (plus stencil margin)
# to fit inside the shared-memory tile cap. On sparse meshes, skip SMEM kernels and use
# the fast 16-lane strided line kernels directly.
@inline function _smem_mesh_dense(N::Integer, K1::Integer, K2::Integer, K3::Integer,
                                  P::Integer, cap::Integer)
    N > 0 || return false
    M = Float64(K1) * Float64(K2) * Float64(K3)
    side = cbrt(64.0 * M / Float64(N)) + Float64(P - 1)
    return (side * side * side) <= 0.78 * Float64(cap)
end

const _MESH_SMEM_CONFIGURED = Dict{UInt,Bool}()

# Prefer maximum shared-memory carveout once per compiled super-cluster tile kernel so
# multi-block SMEM occupancy is not capped by the default split carveout (hardware-general,
# one-time driver attribute before kernel launch -> 100% CUDA-graph safe).
@inline function _configure_mesh_smem!(k)
    key = UInt(k.fun.handle)
    haskey(_MESH_SMEM_CONFIGURED, key) && return nothing
    CUDA.attributes(k.fun)[CUDA.FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT] = 100
    _MESH_SMEM_CONFIGURED[key] = true
    return nothing
end

# -------------------------
# Device tile cursors, bit utilities, and offsets
# -------------------------
# Bit-exact idiv-free quotient/remainder for small tile indices (0 <= idx < 65536, 1 <= d < 65536).
@inline function _fast_divmod_small(idx::Int32, d::Int32, inv_d::Float32)
    q = unsafe_trunc(Int32, Float32(idx) * inv_d)
    r = idx - q * d
    if r >= d
        q += Int32(1)
        r -= d
    elseif r < Int32(0)
        q -= Int32(1)
        r += d
    end
    return q, r
end

# Incremental 3D tile cursor: computes (dx, dy, dz) and stride increments (sdx, sdy, sdz) once
# before the tile loop, eliminating per-voxel divmod inside both NOWRAP and WRAP tile passes.
@inline function _init_tile_cursor(tid0::Int32, step::Int32, nx::Int32, nxy::Int32)
    inv_nxy = 1.0f0 / Float32(nxy)
    inv_nx = 1.0f0 / Float32(nx)
    dz, rem = _fast_divmod_small(tid0, nxy, inv_nxy)
    dy, dx = _fast_divmod_small(rem, nx, inv_nx)
    sdz, srem = _fast_divmod_small(step, nxy, inv_nxy)
    sdy, sdx = _fast_divmod_small(srem, nx, inv_nx)
    return dx, dy, dz, sdx, sdy, sdz
end

@inline function _step_tile_cursor(dx::Int32, dy::Int32, dz::Int32,
                                   sdx::Int32, sdy::Int32, sdz::Int32,
                                   nx::Int32, ny::Int32)
    dx += sdx
    if dx >= nx
        dx -= nx
        dy += Int32(1)
    end
    dy += sdy
    if dy >= ny
        dy -= ny
        dz += Int32(1)
    end
    dz += sdz
    return dx, dy, dz
end

# Branchless incremental global grid index step for NOWRAP 3D SMEM tile loops.
@inline function _step_nowrap_gidx(gidx::Int32, dx::Int32, dy::Int32,
                                   gstep::Int32, sdx::Int32, sdy::Int32,
                                   nx::Int32, ny::Int32, gx_wrap::Int32, gy_wrap::Int32)
    gidx += gstep
    dx += sdx
    cx = dx >= nx
    dx = ifelse(cx, dx - nx, dx)
    dy += ifelse(cx, Int32(1), Int32(0))
    gidx += ifelse(cx, gx_wrap, Int32(0))
    dy += sdy
    cy = dy >= ny
    dy = ifelse(cy, dy - ny, dy)
    gidx += ifelse(cy, gy_wrap, Int32(0))
    return gidx, dx, dy
end

# Cyclic 4-tuple rotation by r in 0..3 (branchless 2-stage select).
@inline function _rot4(t::NTuple{4,T}, r::Int32) where {T}
    t = (r & Int32(1)) != Int32(0) ? (t[2], t[3], t[4], t[1]) : t
    t = (r & Int32(2)) != Int32(0) ? (t[3], t[4], t[1], t[2]) : t
    return t
end

# Single-instruction round-to-nearest-even Float32 -> Int32 (for Int32 fixed-point SMEM tiles;
# enables native single-instruction SMEM ATOMS.ADD instead of emulated Float32 CAS spin-loops).
@inline function _f32_to_i32_rn(x::Float32)
    return Base.llvmcall(
        """%r = call i32 asm "cvt.rni.s32.f32 \$0, \$1;", "=r,f"(float %0)
           ret i32 %r""",
        Int32, Tuple{Float32}, x)
end

@inline function _mic_idx(b::Int32, ref::Int32, K::Int32)
    d = b - ref
    half = K >> Int32(1)
    d = ifelse(d > half, d - K, d)
    d = ifelse(d < -half, d + K, d)
    return d
end

@inline _gather_offsets(stride::Int32, b::Int32, K::Int32, ::Val{P}) where {P} =
    ntuple(j -> stride * _wrap_node(b + Int32(j - 1), K), Val(P))

# -------------------------
# Shared SMEM super-cluster prologue & tile-transfer helpers
# -------------------------
# Deterministic active reference-atom selection across `NWARPS` warps (`ref1 < 0` => empty block).
@inline function _smem_pick_ref(b1::Int32, b2::Int32, b3::Int32,
                                pred::Bool, lane::Int32, warp_id::Int32,
                                ::Val{NWARPS}) where {NWARPS}
    sref = CuStaticSharedArray(Int32, (3, NWARPS))
    mask = vote_ballot_sync(0xffffffff, pred)
    src = ifelse(mask != UInt32(0), (trailing_zeros(mask) % UInt32) + UInt32(1), UInt32(1))
    wb1 = shfl_sync(0xffffffff, b1, src)
    wb2 = shfl_sync(0xffffffff, b2, src)
    wb3 = shfl_sync(0xffffffff, b3, src)
    if lane == Int32(0)
        @inbounds begin
            sref[1, warp_id + Int32(1)] = ifelse(mask != UInt32(0), wb1, Int32(-1))
            sref[2, warp_id + Int32(1)] = wb2
            sref[3, warp_id + Int32(1)] = wb3
        end
    end
    sync_threads()
    if NWARPS == 2
        @inbounds begin
            r10 = sref[1, 1]
            use0 = r10 >= Int32(0)
            return ifelse(use0, r10, sref[1, 2]),
                   ifelse(use0, sref[2, 1], sref[2, 2]),
                   ifelse(use0, sref[3, 1], sref[3, 2])
        end
    else
        ref1 = Int32(-1); ref2 = Int32(0); ref3 = Int32(0)
        @inbounds for w in Int32(1):Int32(NWARPS)
            r1 = sref[1, w]
            if (ref1 < Int32(0)) & (r1 >= Int32(0))
                ref1 = r1; ref2 = sref[2, w]; ref3 = sref[3, w]
            end
        end
        return ref1, ref2, ref3
    end
end

@inline function _reduce_sbb_warps(sbb, ::Val{NWARPS}) where {NWARPS}
    @inbounds if NWARPS == 2
        return (min(sbb[1, 1], sbb[1, 2]), max(sbb[2, 1], sbb[2, 2]),
                min(sbb[3, 1], sbb[3, 2]), max(sbb[4, 1], sbb[4, 2]),
                min(sbb[5, 1], sbb[5, 2]), max(sbb[6, 1], sbb[6, 2]))
    elseif NWARPS == 4
        return (min(min(sbb[1, 1], sbb[1, 2]), min(sbb[1, 3], sbb[1, 4])),
                max(max(sbb[2, 1], sbb[2, 2]), max(sbb[2, 3], sbb[2, 4])),
                min(min(sbb[3, 1], sbb[3, 2]), min(sbb[3, 3], sbb[3, 4])),
                max(max(sbb[4, 1], sbb[4, 2]), max(sbb[4, 3], sbb[4, 4])),
                min(min(sbb[5, 1], sbb[5, 2]), min(sbb[5, 3], sbb[5, 4])),
                max(max(sbb[6, 1], sbb[6, 2]), max(sbb[6, 3], sbb[6, 4])))
    else
        dmin1 = sbb[1, 1]; dmax1 = sbb[2, 1]
        dmin2 = sbb[3, 1]; dmax2 = sbb[4, 1]
        dmin3 = sbb[5, 1]; dmax3 = sbb[6, 1]
        for w in Int32(2):Int32(NWARPS)
            dmin1 = min(dmin1, sbb[1, w]); dmax1 = max(dmax1, sbb[2, w])
            dmin2 = min(dmin2, sbb[3, w]); dmax2 = max(dmax2, sbb[4, w])
            dmin3 = min(dmin3, sbb[5, w]); dmax3 = max(dmax3, sbb[6, w])
        end
        return dmin1, dmax1, dmin2, dmax2, dmin3, dmax3
    end
end

const _SMEM_I32_DR_CAP = 2048.0f0
const _DR_MIN_SENTINEL = floatmax(Float32)

@inline _smem_i32_scale_ok(qmax::Float32, qmin::Float32) =
    (qmax > 1.0f-20) & (qmax < 1.0f20) & (qmax <= qmin * _SMEM_I32_DR_CAP)

@inline function _smem_block_reduce_bbox(mn1::Int32, mx1::Int32, mn2::Int32, mx2::Int32,
                                         mn3::Int32, mx3::Int32, qm::Float32, qmn::Float32,
                                         lane::Int32, warp_id::Int32,
                                         ::Val{NWARPS}, ::Val{0}) where {NWARPS}
    sbb = CuStaticSharedArray(Int32, (6, NWARPS))
    if lane == Int32(0)
        @inbounds begin
            sbb[1, warp_id + Int32(1)] = mn1; sbb[2, warp_id + Int32(1)] = mx1
            sbb[3, warp_id + Int32(1)] = mn2; sbb[4, warp_id + Int32(1)] = mx2
            sbb[5, warp_id + Int32(1)] = mn3; sbb[6, warp_id + Int32(1)] = mx3
        end
    end
    sync_threads()
    dmin1, dmax1, dmin2, dmax2, dmin3, dmax3 = _reduce_sbb_warps(sbb, Val(NWARPS))
    return dmin1, dmax1, dmin2, dmax2, dmin3, dmax3, 1.0f0, 1.0f0
end

@inline function _smem_block_reduce_bbox(mn1::Int32, mx1::Int32, mn2::Int32, mx2::Int32,
                                         mn3::Int32, mx3::Int32, qm::Float32, qmn::Float32,
                                         lane::Int32, warp_id::Int32,
                                         ::Val{NWARPS}, ::Val{1}) where {NWARPS}
    sbb = CuStaticSharedArray(Int32, (6, NWARPS))
    sqm = CuStaticSharedArray(Float32, (2, NWARPS))
    if lane == Int32(0)
        w = warp_id + Int32(1)
        @inbounds begin
            sbb[1, w] = mn1; sbb[2, w] = mx1
            sbb[3, w] = mn2; sbb[4, w] = mx2
            sbb[5, w] = mn3; sbb[6, w] = mx3
            sqm[1, w] = qm; sqm[2, w] = qmn
        end
    end
    sync_threads()
    dmin1, dmax1, dmin2, dmax2, dmin3, dmax3 = _reduce_sbb_warps(sbb, Val(NWARPS))
    if NWARPS == 2
        @inbounds qmax = max(sqm[1, 1], sqm[1, 2])
        @inbounds qmin = min(sqm[2, 1], sqm[2, 2])
    elseif NWARPS == 4
        @inbounds qmax = max(max(sqm[1, 1], sqm[1, 2]), max(sqm[1, 3], sqm[1, 4]))
        @inbounds qmin = min(min(sqm[2, 1], sqm[2, 2]), min(sqm[2, 3], sqm[2, 4]))
    else
        @inbounds (qmax = sqm[1, 1]; qmin = sqm[2, 1])
        @inbounds for w in Int32(2):Int32(NWARPS)
            qmax = max(qmax, sqm[1, w])
            qmin = min(qmin, sqm[2, w])
        end
    end
    return dmin1, dmax1, dmin2, dmax2, dmin3, dmax3, qmax, qmin
end

const _BBOX_INF = Int32(1_000_000)

# Zero-barrier super-cluster tile reference from optional centroid arrays `(bcx, bcy, bcz)`,
# falling back to race-free `_smem_pick_ref` when `bc === nothing`.
@inline function _smem_ref_or_pick(bc::Nothing, b1::Int32, b2::Int32, b3::Int32,
                                   pred::Bool, inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                   K1::Int32, K2::Int32, K3::Int32, stencil, S_id::Int32,
                                   lane::Int32, warp_id::Int32, ::Val{NWARPS}) where {T,NWARPS}
    return _smem_pick_ref(b1, b2, b3, pred, lane, warp_id, Val(NWARPS))
end

@inline function _smem_ref_or_pick(bc::Tuple, b1::Int32, b2::Int32, b3::Int32,
                                   pred::Bool, inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                   K1::Int32, K2::Int32, K3::Int32, stencil, S_id::Int32,
                                   lane::Int32, warp_id::Int32, ::Val{NWARPS}) where {T,NWARPS}
    bc1 = _const_ro(bc[1]); bc2 = _const_ro(bc[2]); bc3 = _const_ro(bc[3])
    @inbounds begin
        cx = T(bc1[S_id]); cy = T(bc2[S_id]); cz = T(bc3[S_id])
    end
    isfinite(cx) || return Int32(-1), Int32(-1), Int32(-1)
    ref1, _ = _grid_cell_p4(stencil, cx, inv_Lx, K1)
    ref2, _ = _grid_cell_p4(stencil, cy, inv_Ly, K2)
    ref3, _ = _grid_cell_p4(stencil, cz, inv_Lz, K3)
    return ref1, ref2, ref3
end

# Periodic-aware tight super-cluster bounding box + optional Float32 max/min-abs reduction
# (`NMAX` = 0: bbox only, 1: bbox + (qmax, qmin), 2: bbox + (qmax, qmin, dmax, dmin)).
# Inactive threads use sentinel ±_BBOX_INF so the box stays tight around active atoms even with centroid ref.
@inline function _warp_bbox_step(mn1::Int32, mx1::Int32, mn2::Int32, mx2::Int32,
                                 mn3::Int32, mx3::Int32, qm::Float32, qmn::Float32,
                                 dm::Float32, dmn::Float32,
                                 off::UInt32, ::Val{NMAX}) where {NMAX}
    mn1 = min(mn1, shfl_down_sync(0xffffffff, mn1, off)); mx1 = max(mx1, shfl_down_sync(0xffffffff, mx1, off))
    mn2 = min(mn2, shfl_down_sync(0xffffffff, mn2, off)); mx2 = max(mx2, shfl_down_sync(0xffffffff, mx2, off))
    mn3 = min(mn3, shfl_down_sync(0xffffffff, mn3, off)); mx3 = max(mx3, shfl_down_sync(0xffffffff, mx3, off))
    if NMAX >= 1
        qm = max(qm, shfl_down_sync(0xffffffff, qm, off))
        qmn = min(qmn, shfl_down_sync(0xffffffff, qmn, off))
    end
    if NMAX >= 2
        dm = max(dm, shfl_down_sync(0xffffffff, dm, off))
        dmn = min(dmn, shfl_down_sync(0xffffffff, dmn, off))
    end
    return mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn
end

@inline function _smem_tile_bbox(b1::Int32, b2::Int32, b3::Int32,
                                 ref1::Int32, ref2::Int32, ref3::Int32,
                                 active::Bool, K1::Int32, K2::Int32, K3::Int32, P::Int32,
                                 lane::Int32, warp_id::Int32, qm::Float32, qmn::Float32,
                                 ::Val{NWARPS}, ::Val{TPA}, ::Val{NMAX}) where {NWARPS,TPA,NMAX}
    d1 = active ? _mic_idx(b1, ref1, K1) : Int32(0)
    d2 = active ? _mic_idx(b2, ref2, K2) : Int32(0)
    d3 = active ? _mic_idx(b3, ref3, K3) : Int32(0)
    mn1 = active ? d1 : _BBOX_INF; mx1 = active ? d1 : -_BBOX_INF
    mn2 = active ? d2 : _BBOX_INF; mx2 = active ? d2 : -_BBOX_INF
    mn3 = active ? d3 : _BBOX_INF; mx3 = active ? d3 : -_BBOX_INF
    dm = 0.0f0; dmn = _DR_MIN_SENTINEL
    mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn = _warp_bbox_step(mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn, UInt32(16), Val(NMAX))
    mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn = _warp_bbox_step(mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn, UInt32(8),  Val(NMAX))
    mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn = _warp_bbox_step(mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn, UInt32(4),  Val(NMAX))
    if TPA <= 2
        mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn = _warp_bbox_step(mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn, UInt32(2), Val(NMAX))
    end
    if TPA == 1
        mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn = _warp_bbox_step(mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn, UInt32(1), Val(NMAX))
    end
    dmin1, dmax1, dmin2, dmax2, dmin3, dmax3, qmax, qmin = _smem_block_reduce_bbox(
        mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, lane, warp_id, Val(NWARPS), Val(NMAX))
    nx = (dmax1 - dmin1) + P
    ny = (dmax2 - dmin2) + P
    nz = (dmax3 - dmin3) + P
    nvox64 = Int64(nx) * Int64(ny) * Int64(nz)
    return d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, qmax, qmin
end

@inline function _smem_dual_block_reduce(mn1::Int32, mx1::Int32, mn2::Int32, mx2::Int32, mn3::Int32, mx3::Int32,
                                         wflags::Int32, qm::Float32, qmn::Float32, dm::Float32, dmn::Float32,
                                         lane::Int32, warp_id::Int32, ::Val{0})
    sbb = CuStaticSharedArray(Int32, (7, 4))
    if lane == Int32(0)
        w = warp_id + Int32(1)
        @inbounds begin
            sbb[1, w] = mn1; sbb[2, w] = mx1; sbb[3, w] = mn2; sbb[4, w] = mx2; sbb[5, w] = mn3; sbb[6, w] = mx3
            sbb[7, w] = wflags
        end
    end
    sync_threads()
    @inbounds begin
        bf = sbb[7, 1] | sbb[7, 2] | sbb[7, 3] | sbb[7, 4]
        return (
            min(min(sbb[1, 1], sbb[1, 2]), min(sbb[1, 3], sbb[1, 4])),
            max(max(sbb[2, 1], sbb[2, 2]), max(sbb[2, 3], sbb[2, 4])),
            min(min(sbb[3, 1], sbb[3, 2]), min(sbb[3, 3], sbb[3, 4])),
            max(max(sbb[4, 1], sbb[4, 2]), max(sbb[4, 3], sbb[4, 4])),
            min(min(sbb[5, 1], sbb[5, 2]), min(sbb[5, 3], sbb[5, 4])),
            max(max(sbb[6, 1], sbb[6, 2]), max(sbb[6, 3], sbb[6, 4])),
            (bf & Int32(1)) != Int32(0), (bf & Int32(2)) != Int32(0), 1.0f0, 1.0f0, 1.0f0, 1.0f0)
    end
end

@inline function _smem_dual_block_reduce(mn1::Int32, mx1::Int32, mn2::Int32, mx2::Int32, mn3::Int32, mx3::Int32,
                                         wflags::Int32, qm::Float32, qmn::Float32, dm::Float32, dmn::Float32,
                                         lane::Int32, warp_id::Int32, ::Val{2})
    sbb = CuStaticSharedArray(Int32, (7, 4))
    sqm = CuStaticSharedArray(Float32, (4, 4))
    if lane == Int32(0)
        w = warp_id + Int32(1)
        @inbounds begin
            sbb[1, w] = mn1; sbb[2, w] = mx1; sbb[3, w] = mn2; sbb[4, w] = mx2; sbb[5, w] = mn3; sbb[6, w] = mx3
            sbb[7, w] = wflags
            sqm[1, w] = qm; sqm[2, w] = qmn; sqm[3, w] = dm; sqm[4, w] = dmn
        end
    end
    sync_threads()
    @inbounds begin
        bf = sbb[7, 1] | sbb[7, 2] | sbb[7, 3] | sbb[7, 4]
        return (
            min(min(sbb[1, 1], sbb[1, 2]), min(sbb[1, 3], sbb[1, 4])),
            max(max(sbb[2, 1], sbb[2, 2]), max(sbb[2, 3], sbb[2, 4])),
            min(min(sbb[3, 1], sbb[3, 2]), min(sbb[3, 3], sbb[3, 4])),
            max(max(sbb[4, 1], sbb[4, 2]), max(sbb[4, 3], sbb[4, 4])),
            min(min(sbb[5, 1], sbb[5, 2]), min(sbb[5, 3], sbb[5, 4])),
            max(max(sbb[6, 1], sbb[6, 2]), max(sbb[6, 3], sbb[6, 4])),
            (bf & Int32(1)) != Int32(0), (bf & Int32(2)) != Int32(0),
            max(max(sqm[1, 1], sqm[1, 2]), max(sqm[1, 3], sqm[1, 4])),
            min(min(sqm[2, 1], sqm[2, 2]), min(sqm[2, 3], sqm[2, 4])),
            max(max(sqm[3, 1], sqm[3, 2]), max(sqm[3, 3], sqm[3, 4])),
            min(min(sqm[4, 1], sqm[4, 2]), min(sqm[4, 3], sqm[4, 4])))
    end
end

# Dual-mesh P=4 (4 warps, TPA=2) single-barrier reduction with Float32 (qmax, qmin, dmax, dmin) DR guard.
@inline function _smem_dual_tile_bbox_dr(b1::Int32, b2::Int32, b3::Int32,
                                         ref1::Int32, ref2::Int32, ref3::Int32,
                                         has_q::Bool, has_d::Bool, K1::Int32, K2::Int32, K3::Int32,
                                         P::Int32, lane::Int32, warp_id::Int32,
                                         qm::Float32, qmn::Float32, dm::Float32, dmn::Float32,
                                         ::Val{NMAX}) where {NMAX}
    active = has_q | has_d
    d1 = active ? _mic_idx(b1, ref1, K1) : Int32(0)
    d2 = active ? _mic_idx(b2, ref2, K2) : Int32(0)
    d3 = active ? _mic_idx(b3, ref3, K3) : Int32(0)
    mn1 = active ? d1 : _BBOX_INF; mx1 = active ? d1 : -_BBOX_INF
    mn2 = active ? d2 : _BBOX_INF; mx2 = active ? d2 : -_BBOX_INF
    mn3 = active ? d3 : _BBOX_INF; mx3 = active ? d3 : -_BBOX_INF
    wflags = (vote_any_sync(0xffffffff, has_q) ? Int32(1) : Int32(0)) |
             (vote_any_sync(0xffffffff, has_d) ? Int32(2) : Int32(0))
    mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn = _warp_bbox_step(mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn, UInt32(16), Val(NMAX))
    mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn = _warp_bbox_step(mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn, UInt32(8),  Val(NMAX))
    mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn = _warp_bbox_step(mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn, UInt32(4),  Val(NMAX))
    mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn = _warp_bbox_step(mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn, UInt32(2),  Val(NMAX))
    dmin1, dmax1, dmin2, dmax2, dmin3, dmax3, block_has_q, block_has_d, qmax, qmin, dmax, dmin = _smem_dual_block_reduce(
        mn1, mx1, mn2, mx2, mn3, mx3, wflags, qm, qmn, dm, dmn, lane, warp_id, Val(NMAX))
    nx = (dmax1 - dmin1) + P
    ny = (dmax2 - dmin2) + P
    nz = (dmax3 - dmin3) + P
    nvox64 = Int64(nx) * Int64(ny) * Int64(nz)
    return d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, block_has_q, block_has_d, qmax, qmin, dmax, dmin
end

# Backward-compatible 14-tuple wrapper (used by gather kernels passing Val(0)).
@inline function _smem_dual_tile_bbox(b1::Int32, b2::Int32, b3::Int32,
                                      ref1::Int32, ref2::Int32, ref3::Int32,
                                      has_q::Bool, has_d::Bool, K1::Int32, K2::Int32, K3::Int32,
                                      P::Int32, lane::Int32, warp_id::Int32,
                                      qm::Float32, dm::Float32, ::Val{NMAX}) where {NMAX}
    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, block_has_q, block_has_d, qmax, _, dmax, _ =
        _smem_dual_tile_bbox_dr(b1, b2, b3, ref1, ref2, ref3, has_q, has_d, K1, K2, K3,
                                P, lane, warp_id, qm, _DR_MIN_SENTINEL, dm, _DR_MIN_SENTINEL, Val(NMAX))
    return d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, block_has_q, block_has_d, qmax, dmax
end
