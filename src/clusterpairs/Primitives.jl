# =========================
#   Shared GPU Primitives for ClusterPairs
# =========================
# Single source of truth for device scalar zeroing, warp-level Float64 reductions,
# relaxed (monotonic) device/block atomics, and 16B/8B/2B aligned NVPTX loads/stores
# (`LDG.128`/`STG.128`/`LDS.128`/`STS.128`, `LDG.64`/`LDS.64`/`STS.64`, `LDG.16`/`STG.16`).

# Device 1-thread zero helper for Float64 accumulators (CUDA-graph safe).
function _zero_f64_kernel!(v)
    @inbounds v[1] = 0.0
    return
end

# Warp-level Float64 sum reduction using warp shuffles (0 SMEM).
@inline function _warp_sum_f64(v::Float64)
    v += shfl_down_sync(0xffffffff, v, 16)
    v += shfl_down_sync(0xffffffff, v, 8)
    v += shfl_down_sync(0xffffffff, v, 4)
    v += shfl_down_sync(0xffffffff, v, 2)
    v += shfl_down_sync(0xffffffff, v, 1)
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

# ---------- IEEE-754 Float32 minnum/maxnum intrinsics ----------

@inline _fmax(a::Float32, b::Float32) = ccall("llvm.maxnum.f32", llvmcall, Float32, (Float32, Float32), a, b)
@inline _fmin(a::Float32, b::Float32) = ccall("llvm.minnum.f32", llvmcall, Float32, (Float32, Float32), a, b)
