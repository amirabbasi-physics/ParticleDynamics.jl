# =========================
#   Shared GPU Primitives for ClusterPairs
# =========================
# Single source of truth for device scalar zeroing, warp-level reductions,
# relaxed (monotonic) device/block atomics, 16B/8B/2B aligned NVPTX loads/stores
# (`LDG.128`/`STG.128`/`LDS.128`/`STS.128`, `LDG.64`/`LDS.64`/`STS.64`, `LDG.16`/`STG.16`),
# FTZ rsqrt, periodic shift/MIC helpers, and graph-safe fill/copy kernels.

# Device 1-thread zero helper for Float64 accumulators (CUDA-graph safe).
function _zero_f64_kernel!(v)
    @inbounds v[1] = 0.0
    return
end

# ---------- warp-level reductions ----------

# Warp-level Float64 sum reduction using warp shuffles (0 SMEM).
@inline function _warp_sum_f64(v::Float64)
    v += shfl_down_sync(0xffffffff, v, UInt32(16))
    v += shfl_down_sync(0xffffffff, v, UInt32(8))
    v += shfl_down_sync(0xffffffff, v, UInt32(4))
    v += shfl_down_sync(0xffffffff, v, UInt32(2))
    v += shfl_down_sync(0xffffffff, v, UInt32(1))
    return v
end

@inline function _warp_max(v::Float32)
    v = max(v, shfl_down_sync(0xffffffff, v, UInt32(16)))
    v = max(v, shfl_down_sync(0xffffffff, v, UInt32(8)))
    v = max(v, shfl_down_sync(0xffffffff, v, UInt32(4)))
    v = max(v, shfl_down_sync(0xffffffff, v, UInt32(2)))
    v = max(v, shfl_down_sync(0xffffffff, v, UInt32(1)))
    return v
end

@inline function _sum8(v)
    v += shfl_down_sync(0xffffffff, v, UInt32(4))
    v += shfl_down_sync(0xffffffff, v, UInt32(2))
    v += shfl_down_sync(0xffffffff, v, UInt32(1))
    return v
end

# (x, y, z) summed over the 8 lanes of a ti group; lanes ti = 0, 1, 2 return
# the x, y, z totals.
@inline function _reduce3(fx::T, fy::T, fz::T, ti::Int32) where {T}
    fx += shfl_down_sync(0xffffffff, fx, UInt32(1))
    fy += shfl_up_sync(0xffffffff, fy, UInt32(1))
    fz += shfl_down_sync(0xffffffff, fz, UInt32(1))
    fx = ifelse((ti & Int32(1)) != Int32(0), fy, fx)
    fx += shfl_down_sync(0xffffffff, fx, UInt32(2))
    fz += shfl_up_sync(0xffffffff, fz, UInt32(2))
    fx = ifelse((ti & Int32(2)) != Int32(0), fz, fx)
    fx += shfl_down_sync(0xffffffff, fx, UInt32(4))
    return fx
end

@inline function _reduce_i(v)
    v += shfl_down_sync(0xffffffff, v, UInt32(16))
    v += shfl_down_sync(0xffffffff, v, UInt32(8))
    return v
end

# ---------- relaxed (monotonic) device & block atomics ----------

@inline function _fetch_add!(p::Core.LLVMPtr{Int32,1}, v::Int32)
    return Base.llvmcall(("""
    define i32 @entry(ptr addrspace(1) %p, i32 %v) #0 {
        %old = atomicrmw add ptr addrspace(1) %p, i32 %v syncscope("device") monotonic
        ret i32 %old
    }
    attributes #0 = { alwaysinline }
    """, "entry"), Int32, Tuple{Core.LLVMPtr{Int32,1},Int32}, p, v)
end

@inline function _fetch_add_blk!(p::Core.LLVMPtr{Int32,3}, v::Int32)
    return Base.llvmcall(("""
    define i32 @entry(ptr addrspace(3) %p, i32 %v) #0 {
        %old = atomicrmw add ptr addrspace(3) %p, i32 %v syncscope("block") monotonic
        ret i32 %old
    }
    attributes #0 = { alwaysinline }
    """, "entry"), Int32, Tuple{Core.LLVMPtr{Int32,3},Int32}, p, v)
end

@inline function _atomic_or_u64!(p::Core.LLVMPtr{UInt64,1}, v::UInt64)
    Base.llvmcall(("""
    define void @entry(ptr addrspace(1) %p, i64 %v) #0 {
        %old = atomicrmw or ptr addrspace(1) %p, i64 %v syncscope("device") monotonic
        ret void
    }
    attributes #0 = { alwaysinline }
    """, "entry"), Cvoid, Tuple{Core.LLVMPtr{UInt64,1},UInt64}, p, v)
    return nothing
end

@inline function _atomic_cas_i32!(p::Core.LLVMPtr{Int32,1}, cmp::Int32, val::Int32)
    return Base.llvmcall(("""
    define i32 @entry(ptr addrspace(1) %p, i32 %cmp, i32 %val) #0 {
        %res = cmpxchg ptr addrspace(1) %p, i32 %cmp, i32 %val syncscope("device") monotonic monotonic
        %old = extractvalue { i32, i1 } %res, 0
        ret i32 %old
    }
    attributes #0 = { alwaysinline }
    """, "entry"), Int32, Tuple{Core.LLVMPtr{Int32,1},Int32,Int32}, p, cmp, val)
end

@inline function _atomic_or_u32!(p::Core.LLVMPtr{UInt32,1}, v::UInt32)
    Base.llvmcall(("""
    define void @entry(ptr addrspace(1) %p, i32 %v) #0 {
        %old = atomicrmw or ptr addrspace(1) %p, i32 %v syncscope("device") monotonic
        ret void
    }
    attributes #0 = { alwaysinline }
    """, "entry"), Cvoid, Tuple{Core.LLVMPtr{UInt32,1},UInt32}, p, v)
    return nothing
end

@inline function _atomic_max_i32!(p::Core.LLVMPtr{Int32,1}, v::Int32)
    return Base.llvmcall(("""
    define i32 @entry(ptr addrspace(1) %p, i32 %v) #0 {
        %old = atomicrmw max ptr addrspace(1) %p, i32 %v syncscope("device") monotonic
        ret i32 %old
    }
    attributes #0 = { alwaysinline }
    """, "entry"), Int32, Tuple{Core.LLVMPtr{Int32,1},Int32}, p, v)
end

# ---------- aligned 16-bit packed mask loads/stores ----------

@inline function _ldg_u16_aligned(a, e::Int32)
    p16 = reinterpret(Core.LLVMPtr{UInt16,1}, pointer(a)) + (Int64(e) - Int64(1)) * Int64(2)
    return Base.llvmcall(("""
    define i16 @entry(ptr addrspace(1) %p) #0 {
        %v = load i16, ptr addrspace(1) %p, align 2, !invariant.load !0
        ret i16 %v
    }
    attributes #0 = { alwaysinline nounwind readonly }
    !0 = !{}
    """, "entry"), UInt16, Tuple{Core.LLVMPtr{UInt16,1}}, p16)
end

@inline function _store_u16_aligned!(a, e::Int32, v::UInt16)
    p16 = reinterpret(Core.LLVMPtr{UInt16,1}, pointer(a))
    unsafe_store!(p16, v, e)
    return nothing
end

# ---------- 16-byte / 8-byte aligned NVPTX vector loads/stores ----------

@inline function _ldg_v4f32(a, idx::Int32)
    p = pointer(a, idx)
    return Base.llvmcall(("""
    define [4 x float] @entry(ptr addrspace(1) %p) #0 {
        %v = load <4 x float>, ptr addrspace(1) %p, align 16, !invariant.load !0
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
    """, "entry"), NTuple{4,Float32}, Tuple{Core.LLVMPtr{NTuple{4,Float32},1}}, p)
end

@inline function _stg_v4f32!(a, idx::Int32, v::NTuple{4,Float32})
    p = pointer(a, idx)
    Base.llvmcall(("""
    define void @entry(ptr addrspace(1) %p, [4 x float] %s) #0 {
        %x = extractvalue [4 x float] %s, 0
        %y = extractvalue [4 x float] %s, 1
        %z = extractvalue [4 x float] %s, 2
        %w = extractvalue [4 x float] %s, 3
        %v0 = insertelement <4 x float> undef, float %x, i32 0
        %v1 = insertelement <4 x float> %v0, float %y, i32 1
        %v2 = insertelement <4 x float> %v1, float %z, i32 2
        %v3 = insertelement <4 x float> %v2, float %w, i32 3
        store <4 x float> %v3, ptr addrspace(1) %p, align 16
        ret void
    }
    attributes #0 = { alwaysinline nounwind }
    """, "entry"), Cvoid, Tuple{Core.LLVMPtr{NTuple{4,Float32},1},NTuple{4,Float32}}, p, v)
    return nothing
end

@inline function _ldg_v2u64(a, idx::Int32)
    p = pointer(a, idx)
    return Base.llvmcall(("""
    define [2 x i64] @entry(ptr addrspace(1) %p) #0 {
        %v = load <2 x i64>, ptr addrspace(1) %p, align 16, !invariant.load !0
        %x = extractelement <2 x i64> %v, i32 0
        %y = extractelement <2 x i64> %v, i32 1
        %r0 = insertvalue [2 x i64] undef, i64 %x, 0
        %r1 = insertvalue [2 x i64] %r0, i64 %y, 1
        ret [2 x i64] %r1
    }
    attributes #0 = { alwaysinline nounwind readonly }
    !0 = !{}
    """, "entry"), NTuple{2,UInt64}, Tuple{Core.LLVMPtr{NTuple{2,UInt64},1}}, p)
end

@inline function _stg_v2u64!(a, idx::Int32, lo::UInt64, hi::UInt64)
    p = pointer(a, idx)
    Base.llvmcall(("""
    define void @entry(ptr addrspace(1) %p, i64 %x, i64 %y) #0 {
        %v0 = insertelement <2 x i64> undef, i64 %x, i32 0
        %v1 = insertelement <2 x i64> %v0, i64 %y, i32 1
        store <2 x i64> %v1, ptr addrspace(1) %p, align 16
        ret void
    }
    attributes #0 = { alwaysinline nounwind }
    """, "entry"), Cvoid, Tuple{Core.LLVMPtr{NTuple{2,UInt64},1},UInt64,UInt64}, p, lo, hi)
    return nothing
end

@inline function _lds_v4f32(a, idx::Int32)
    p = pointer(a, idx)
    return Base.llvmcall(("""
    define [4 x float] @entry(ptr addrspace(3) %p) #0 {
        %v = load <4 x float>, ptr addrspace(3) %p, align 16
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
    """, "entry"), NTuple{4,Float32}, Tuple{Core.LLVMPtr{UInt128,3}}, p)
end

@inline function _sts_v4f32!(a, idx::Int32, v::NTuple{4,Float32})
    p = pointer(a, idx)
    Base.llvmcall(("""
    define void @entry(ptr addrspace(3) %p, [4 x float] %s) #0 {
        %x = extractvalue [4 x float] %s, 0
        %y = extractvalue [4 x float] %s, 1
        %z = extractvalue [4 x float] %s, 2
        %w = extractvalue [4 x float] %s, 3
        %v0 = insertelement <4 x float> undef, float %x, i32 0
        %v1 = insertelement <4 x float> %v0, float %y, i32 1
        %v2 = insertelement <4 x float> %v1, float %z, i32 2
        %v3 = insertelement <4 x float> %v2, float %w, i32 3
        store <4 x float> %v3, ptr addrspace(3) %p, align 16
        ret void
    }
    attributes #0 = { alwaysinline nounwind }
    """, "entry"), Cvoid, Tuple{Core.LLVMPtr{UInt128,3},NTuple{4,Float32}}, p, v)
    return nothing
end

@inline function _ldg_v2f32(a, idx::Int32)
    p = pointer(a, idx)
    return Base.llvmcall(("""
    define [2 x float] @entry(ptr addrspace(1) %p) #0 {
        %v = load <2 x float>, ptr addrspace(1) %p, align 8, !invariant.load !0
        %x = extractelement <2 x float> %v, i32 0
        %y = extractelement <2 x float> %v, i32 1
        %r0 = insertvalue [2 x float] undef, float %x, 0
        %r1 = insertvalue [2 x float] %r0, float %y, 1
        ret [2 x float] %r1
    }
    attributes #0 = { alwaysinline nounwind readonly }
    !0 = !{}
    """, "entry"), NTuple{2,Float32}, Tuple{Core.LLVMPtr{NTuple{2,Float32},1}}, p)
end

@inline function _lds_v2f32(a, idx::Int32)
    p = pointer(a, idx)
    return Base.llvmcall(("""
    define [2 x float] @entry(ptr addrspace(3) %p) #0 {
        %v = load <2 x float>, ptr addrspace(3) %p, align 8
        %x = extractelement <2 x float> %v, i32 0
        %y = extractelement <2 x float> %v, i32 1
        %r0 = insertvalue [2 x float] undef, float %x, 0
        %r1 = insertvalue [2 x float] %r0, float %y, 1
        ret [2 x float] %r1
    }
    attributes #0 = { alwaysinline nounwind readonly }
    """, "entry"), NTuple{2,Float32}, Tuple{Core.LLVMPtr{UInt64,3}}, p)
end

@inline function _sts_v2f32!(a, idx::Int32, v::NTuple{2,Float32})
    p = pointer(a, idx)
    Base.llvmcall(("""
    define void @entry(ptr addrspace(3) %p, [2 x float] %s) #0 {
        %x = extractvalue [2 x float] %s, 0
        %y = extractvalue [2 x float] %s, 1
        %v0 = insertelement <2 x float> undef, float %x, i32 0
        %v1 = insertelement <2 x float> %v0, float %y, i32 1
        store <2 x float> %v1, ptr addrspace(3) %p, align 8
        ret void
    }
    attributes #0 = { alwaysinline nounwind }
    """, "entry"), Cvoid, Tuple{Core.LLVMPtr{UInt64,3},NTuple{2,Float32}}, p, v)
    return nothing
end

# Zero-overhead typed views into a single 16-byte-aligned static shared-memory slab so
# disjoint kernel phases (e.g. pair-loop tables and epilogue reduction) alias SMEM cleanly.
@inline _smem_ptr(buf, ::Type{E}, byte_off::Int) where {E} =
    reinterpret(Core.LLVMPtr{E,CUDA.AS.Shared}, pointer(buf) + byte_off)

@inline _smem_vec(buf, ::Type{E}, byte_off::Int, len::Int) where {E} =
    CUDA.CuDeviceArray{E,1,CUDA.AS.Shared}(_smem_ptr(buf, E, byte_off), (len,))

@inline _smem_mat(buf, ::Type{E}, byte_off::Int, r::Int, c::Int) where {E} =
    CUDA.CuDeviceArray{E,2,CUDA.AS.Shared}(_smem_ptr(buf, E, byte_off), (r, c))

# ---------- math, geometry & periodic helpers ----------

# IEEE-754 Float32 minnum/maxnum intrinsics
@inline _fmax(a::Float32, b::Float32) = ccall("llvm.maxnum.f32", llvmcall, Float32, (Float32, Float32), a, b)
@inline _fmin(a::Float32, b::Float32) = ccall("llvm.minnum.f32", llvmcall, Float32, (Float32, Float32), a, b)

# Flush-to-zero Float32 reciprocal square root & reciprocal (`MUFU.RSQ` / `MUFU.RCP`):
# single-cycle SFU instructions on NVPTX with exact CPU fallbacks for host unit tests.
@inline _rsqrt_ftz(x::Float32) = inv(sqrt(x))
CUDA.CUDACore.@device_override @inline _rsqrt_ftz(x::Float32) =
    ccall("llvm.nvvm.rsqrt.approx.ftz.f", llvmcall, Cfloat, (Cfloat,), x)
@inline _rsqrt_ftz(x::Float64) = inv(sqrt(x))
CUDA.CUDACore.@device_override @inline _rsqrt_ftz(x::Float64) = CUDA.rsqrt(x)

@inline _rcp_ftz(x::Float32) = inv(x)
CUDA.CUDACore.@device_override @inline _rcp_ftz(x::Float32) =
    ccall("llvm.nvvm.rcp.approx.ftz.f", llvmcall, Cfloat, (Cfloat,), x)
@inline _rcp_ftz(x::Float64) = inv(x)

@inline _log2_ftz(x::Float32) = log2(x)
CUDA.CUDACore.@device_override @inline _log2_ftz(x::Float32) =
    ccall("llvm.nvvm.lg2.approx.ftz.f", llvmcall, Cfloat, (Cfloat,), x)

@inline _warp_any(cond::Bool) = cond
CUDA.CUDACore.@device_override @inline _warp_any(cond::Bool) = vote_any_sync(CUDA.active_mask(), cond)

@inline _cond_skip(::Nothing, ::Int32) = false
@inline _cond_skip(flag, idx::Int32) = (@inbounds flag[idx] == zero(eltype(flag)))

# Division-free periodic shift decode for 0..26 (avoids integer ÷/% DivideError stack frames).
@inline function _shift_vec(k::Int32, Lx::T, Ly::T, Lz::T) where {T}
    iz = k >= Int32(18) ? Int32(1) : (k >= Int32(9) ? Int32(0) : Int32(-1))
    rem = k - (iz + Int32(1)) * Int32(9)
    iy = rem >= Int32(6) ? Int32(1) : (rem >= Int32(3) ? Int32(0) : Int32(-1))
    ix = rem - (iy + Int32(1)) * Int32(3) - Int32(1)
    return (T(ix) * Lx, T(iy) * Ly, T(iz) * Lz, zero(T))
end

@inline _launch1(n::Integer, threads::Integer=256) = (threads, cld(max(Int(n), 1), threads))

@inline _wrapc(x::T, L::T) where {T} = x - L * floor(x / L)
@inline _build_wrap(x::T, L::T) where {T} = T === Float32 ? force_coordinate(x, L) : _wrapc(x, L)

@inline function _mic(d::T, L::T) where {T}
    h = T(0.5) * L
    d -= (d > h) * L
    d += (d < -h) * L
    return d
end

@inline function _mic_h(d::T, h::T, L::T) where {T}
    d -= (d > h) * L
    d += (d < -h) * L
    return d
end

@inline function _shift_of(d::T, h::T) where {T}
    return ifelse(d > h, Int32(1), ifelse(d < -h, Int32(-1), Int32(0)))
end

@inline function _bbgap2_h(c1x::T, c1y::T, c1z::T, h1x::T, h1y::T, h1z::T,
                           c2x::T, c2y::T, c2z::T, h2x::T, h2y::T, h2z::T,
                           hx::T, hy::T, hz::T, Lx::T, Ly::T, Lz::T) where {T}
    gx = max(abs(_mic_h(c1x - c2x, hx, Lx)) - h1x - h2x, zero(T))
    gy = max(abs(_mic_h(c1y - c2y, hy, Ly)) - h1y - h2y, zero(T))
    gz = max(abs(_mic_h(c1z - c2z, hz, Lz)) - h1z - h2z, zero(T))
    return muladd(gx, gx, muladd(gy, gy, gz * gz))
end

@inline _ratio(d2::T, thr2::T) where {T} = thr2 > zero(T) ? d2 / thr2 : ifelse(d2 > zero(T), T(Inf), zero(T))

# Upper-triangular half-shell super-cluster ownership (`S2 >= S`, invariant under 0-based or
# 1-based indices). Adjacent super-clusters `S` and `S+1` share ~90% of their `S2 > S+1`
# neighbors in L2 cache while moving monotonically through `posq` and `fc_i64` (measured
# 9–13% faster than parity-alternating checkerboard ownership on GPU).
@inline _owns_sc_pair(S::Int32, S2::Int32) = S2 >= S

# Unique directed-edge ownership predicate for 0-based slot indices `(si, sj)` matching
# `_owns_sc_pair` across super-clusters and upper-triangular `(ci, si_loc)` within a super-cluster.
@inline function _owns_slot_pair(si::Int32, sj::Int32)
    ci = si >> Int32(3); cj = sj >> Int32(3)
    Si = ci >> Int32(3); Sj = cj >> Int32(3)
    if Si != Sj
        return _owns_sc_pair(Si, Sj)
    end
    return (ci < cj) | ((ci == cj) & ((si & Int32(7)) < (sj & Int32(7))))
end

# ---------- graph-safe fill and copy kernels ----------
# Fills and copies as kernels: build and prune run inside conditional graph bodies,
# where memset/memcpy nodes are avoided (the ELL engine's bodies are kernels only;
# Nsight's per-node graph tracing failed on the memset/memcpy form, 13 Oct).

function _fill_kernel!(a, v)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i <= length(a) && (@inbounds a[i] = v)
    return
end

function _copy_kernel!(dst, src)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i <= length(dst) && (@inbounds dst[i] = src[i])
    return
end

function _copy3_kernel!(d1, d2, d3, s1, s2, s3)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(d1) && return
    s1_c = CUDA.Const(s1); s2_c = CUDA.Const(s2); s3_c = CUDA.Const(s3)
    @inbounds begin
        d1[i] = s1_c[i]
        d2[i] = s2_c[i]
        d3[i] = s3_c[i]
    end
    return
end

function _copy3_cast_kernel!(d1, d2, d3, s1, s2, s3)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(d1) && return
    T = eltype(d1)
    s1_c = CUDA.Const(s1); s2_c = CUDA.Const(s2); s3_c = CUDA.Const(s3)
    @inbounds begin
        d1[i] = T(s1_c[i]); d2[i] = T(s2_c[i]); d3[i] = T(s3_c[i])
    end
    return
end

function _copy_coords3!(d1::CuVector{T}, d2::CuVector{T}, d3::CuVector{T}, s1, s2, s3) where {T}
    th, bl = _launch1(length(d1))
    if eltype(s1) === T
        @cuda threads=th blocks=bl _copy3_kernel!(d1, d2, d3, s1, s2, s3)
    else
        @cuda threads=th blocks=bl _copy3_cast_kernel!(d1, d2, d3, s1, s2, s3)
    end
    return nothing
end

kfill!(a, v) = (@cuda threads=256 blocks=cld(max(length(a), 1), 256) _fill_kernel!(a, convert(eltype(a), v)); a)
kcopy!(dst, src) = (@cuda threads=256 blocks=cld(max(length(dst), 1), 256) _copy_kernel!(dst, src); dst)

# Zero-overhead GPU-adaptable ranged super-cluster slice `(off[S], off[S] + len[S])`
# allowing every pair/edge kernel to accept either CSR `sciw` or 1-pass ranged `(scw_off, scw_len)`.
struct _RangedSlice{A<:AbstractVector{Int32}}
    off::A
    len::A
end
const _PrimAdapt = isdefined(CUDA, :Adapt) ? CUDA.Adapt : CUDA.CUDACore.Adapt
_PrimAdapt.adapt_structure(to, r::_RangedSlice) =
    _RangedSlice(_PrimAdapt.adapt(to, r.off), _PrimAdapt.adapt(to, r.len))

@inline _sci_range(sci::AbstractVector{Int32}, S1::Int32) =
    (@inbounds sci[S1], @inbounds sci[S1 + Int32(1)])
@inline function _sci_range(sci::_RangedSlice, S1::Int32)
    @inbounds begin
        e0 = sci.off[S1]
        return e0, e0 + sci.len[S1]
    end
end
@inline _const_sci(sci::CuDeviceVector) = CUDA.Const(sci)
@inline _const_sci(sci::_RangedSlice) = _RangedSlice(CUDA.Const(sci.off), CUDA.Const(sci.len))
@inline _const_sci(sci) = sci
