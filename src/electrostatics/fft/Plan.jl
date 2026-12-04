# ==============================================================================
#   Compact Shared-Memory 3D FFT Planner, Device Capabilities & SMEM Sizing
# ==============================================================================
# Replaces the multi-launch cuFFT R2C + _solve_kernel! + cuFFT C2R pipeline for
# compact 2-3-5-7 smooth grids (4 <= K1, K2, K3 <= 128) via one unified
# `CompactPencilFFTPlan`:
#   - Fused 2D-XY + Pencil-Z modes (XYMODE in {2, 3, 4}): 3 coalesced SMEM kernels
#   - 1D-pencil fallback (XYMODE == 0): 5 high-occupancy batched 1D-pencil SMEM kernels

const _COMPACT_FFT_MAX_DIM = 256
const _COMPACT_FFT_STATIC_HEADROOM = 1_024

function _compact_fft_factors_base(n::Int)
    n >= 2 || return ()
    r = Int[]
    m = n
    while m % 8 == 0; push!(r, 8); m ÷= 8; end
    while m % 9 == 0; push!(r, 9); m ÷= 9; end
    while m % 4 == 0; push!(r, 4); m ÷= 4; end
    while m % 6 == 0; push!(r, 6); m ÷= 6; end
    while m % 2 == 0; push!(r, 2); m ÷= 2; end
    while m % 3 == 0; push!(r, 3); m ÷= 3; end
    while m % 5 == 0; push!(r, 5); m ÷= 5; end
    while m % 7 == 0; push!(r, 7); m ÷= 7; end
    m == 1 || return nothing
    # Largest radix first: stage 1 has m == 1 and skips all twiddle multiplies.
    sort!(r; rev=true)
    return Tuple(r)
end

function _compact_fft_factors(n::Int)
    base = _compact_fft_factors_base(n)
    base === nothing && return nothing
    # Extract radix-10 factors whenever doing so strictly reduces total stages
    # (e.g. 50 -> (10,5), 60 -> (10,6), 70 -> (10,7), 80 -> (10,8), 90 -> (10,9), 100 -> (10,10)).
    if length(base) >= 3 && n % 10 == 0
        r10 = Int[]
        m = n
        while m % 10 == 0
            push!(r10, 10)
            m ÷= 10
        end
        rem = m == 1 ? () : _compact_fft_factors_base(m)
        if rem !== nothing && length(r10) + length(rem) < length(base)
            append!(r10, rem)
            sort!(r10; rev=true)
            return Tuple(r10)
        end
    end
    return base
end

@inline _fft_pad(n::Integer) = iseven(n) ? n + one(n) : n

# Per-device hardware capability cache `(nsm, max_bytes, two_blk_cap, max_thr_sm, regs_sm, std_blk)`
const _ES_DEV_CAPS_MAP = Dict{Int,NTuple{6,Int}}()

function _device_caps()
    dev = CUDA.device()
    did = Int(CUDA.deviceid(dev))
    return get!(_ES_DEV_CAPS_MAP, did) do
        nsm = Int(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT))
        optin = Int(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN))
        std_blk = Int(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK))
        per_sm = Int(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR))
        max_thr_sm = Int(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR))
        regs_sm = Int(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR))
        max_bytes = max(optin, std_blk) - _COMPACT_FFT_STATIC_HEADROOM
        two_blk_cap = min(max_bytes, (per_sm ÷ 2) - _COMPACT_FFT_STATIC_HEADROOM)
        (nsm, max_bytes, two_blk_cap, max_thr_sm, regs_sm, std_blk)
    end
end

function _device_smem_caps()
    _, max_bytes, two_blk_cap, max_thr_sm, regs_sm, _ = _device_caps()
    return max_bytes, two_blk_cap, max_thr_sm, regs_sm
end

abstract type CompactFFTPlan end

struct CompactPencilFFTPlan{T<:AbstractFloat,EVENX,FX,FY,FZ,TX,SPX,XYMODE} <: CompactFFTPlan
    K1::Int32
    K2::Int32
    K3::Int32
    threads_xy::Int
    threads_x::Int
    threads_y::Int
    threads_z::Int
    threads_z_vir::Int
    maxregs_xy::Int
    smem_xy::Int
    smem_x::Int
    smem_y::Int
    smem_z::Int
    tw_x::CuArray{Complex{T},1}
    tw_x_rc::CuArray{Complex{T},1}
    tw_y::CuArray{Complex{T},1}
    tw_z::CuArray{Complex{T},1}
end

function _make_twiddles(::Type{T}, n::Int) where {T<:AbstractFloat}
    host = Vector{Complex{T}}(undef, n)
    @inbounds for t in 0:(n - 1)
        ang = -2.0 * pi * t / n
        host[t + 1] = Complex{T}(T(cos(ang)), T(sin(ang)))
    end
    return CuArray(host)
end

function _pencil_threads(tx::Int, n::Int, f::Tuple, ::Type{T}) where {T}
    max_bf = tx * (n ÷ minimum(f))
    cap = (T === Float32) ? ((max_bf >= 256) ? 320 : 256) : 128
    t = min(cap, cld(max(max_bf, tx), 32) * 32)
    return max(t, 64)
end

function _xy15_smem_elems(k1f::Int, k1h::Int, k2::Int)
    h2 = cld(k2, 2)
    hx = cld(k1h, 2)
    sy_b = _fft_pad(h2)
    sx_y = _fft_pad(k1h)
    sx_c = _fft_pad(hx)
    off_y1 = h2 * sx_y
    off_scr = max(k2 * sx_y, off_y1 + k1f * sy_b)
    scr_sz = max(k1f * sy_b, k2 * sx_c)
    return off_scr + scr_sz
end

function _xy2bcf_smem_elems(k1f::Int, k1h::Int, k2::Int)
    sy = _fft_pad(k2)
    sx_y = _fft_pad(k1h)
    return 2 * max(k1f * sy, k2 * sx_y)
end

function _xy2bcf_odd_smem_elems(k1::Int, k1h::Int, k2::Int)
    h2 = cld(k2, 2)
    sy_b = _fft_pad(h2)
    sx_y = _fft_pad(k1h)
    return 2 * max(k1 * sy_b, k2 * sx_y)
end

function _build_compact_pencil_plan(::Type{T}, mesh::NTuple{3,Int},
                                    even_x::Bool, fx::Tuple, fy::Tuple, fz::Tuple,
                                    max_bytes::Int;
                                    tx::Int=0,
                                    allow_fuse_xy::Bool=true) where {T<:AbstractFloat}
    K1, K2, K3 = mesh
    K1_fft = even_x ? (K1 ÷ 2) : K1
    K1h = K1 ÷ 2 + 1
    _, two_blk_cap_dev, max_thr_sm, regs_sm = _device_smem_caps()
    two_blk_cap = min(max_bytes, two_blk_cap_dev)
    two_blk_thr_cap = min(768, (max_thr_sm ÷ 2) & ~31)
    if tx == 0
        if T === Float32
            # Use TX = 8 when TX = 16 leaves a large empty tail (e.g. 70^3 K1h=36, 72^3 K1h=37),
            # on compact odd-K1 meshes (35^3, 45^3, 63^3), or on 50..56 meshes with K1h <= 28 (54^3).
            tx = (K3 <= 76 && ((!even_x && K3 <= 64) || cld(K1h, 16) * 16 - K1h >= 10 || (50 <= K3 <= 56 && K1h <= 28))) ? 8 : 16
        else
            tx = 8
        end
    end
    spx = tx + 1
    nbuf_y = length(fy) <= 1 ? 0 : (length(fy) == 2 ? 1 : 2)
    nbuf_z = length(fz) <= 1 ? 0 : 2
    smem_x = 2 * spx * K1_fft * sizeof(Complex{T})
    smem_y = nbuf_y * tx * K2 * sizeof(Complex{T})
    smem_z = nbuf_z * tx * K3 * sizeof(Complex{T})
    (smem_x <= max_bytes && smem_y <= max_bytes && smem_z <= max_bytes) || return nothing

    # XYMODE:
    #   4 = odd-K1 2-row real-packed bank-conflict-free 2-buffer fused 2D XY (halves X work & SMEM)
    #   3 = even-K1 full-slice bank-conflict-free 2-buffer fused 2D XY (3-4 barriers; preferred at >=2 blk/SM or when xy15 is also 1 blk/SM)
    #   2 = even-K1 1.5-buffer bank-conflict-free fused 2D XY (keeps 2 blk/SM when xy2bcf crosses two_blk_cap)
    #   0 = 5-kernel 1D-pencil fallback (128^3 Float32, large Float64, or small-SMEM GPUs)
    xymode = 0
    smem_xy = 0
    if allow_fuse_xy && even_x
        s2bcf = _xy2bcf_smem_elems(K1_fft, K1h, K2) * sizeof(Complex{T})
        s15 = _xy15_smem_elems(K1_fft, K1h, K2) * sizeof(Complex{T})
        if s2bcf <= two_blk_cap
            xymode = 3; smem_xy = s2bcf
        elseif s15 <= two_blk_cap
            xymode = 2; smem_xy = s15
        elseif s2bcf <= max_bytes
            xymode = 3; smem_xy = s2bcf
        elseif s15 <= max_bytes
            xymode = 2; smem_xy = s15
        end
    elseif allow_fuse_xy
        s2odd = _xy2bcf_odd_smem_elems(K1, K1h, K2) * sizeof(Complex{T})
        if s2odd <= max_bytes
            xymode = 4; smem_xy = s2odd
        end
    end

    threads_xy = if xymode == 0
        0
    elseif xymode == 4
        max_bf_odd = max(cld(K2, 2) * (K1 ÷ minimum(fx)), K1h * (K2 ÷ minimum(fy)))
        if T === Float32 && K2 * K1h >= 512
            min(two_blk_thr_cap, max(256, cld(max_bf_odd, 64) * 64))
        elseif K2 * K1h >= 512
            min(256, two_blk_thr_cap)
        else
            128
        end
    elseif xymode == 3
        if T === Float32 && K2 * K1h >= 1600
            if smem_xy > two_blk_cap
                two_blk_thr_cap
            elseif tx == 8
                min(384, two_blk_thr_cap)
            else
                min(512, two_blk_thr_cap)
            end
        elseif T === Float32 && K2 * K1h >= 1000
            tx == 8 ? min(256, two_blk_thr_cap) : min(512, two_blk_thr_cap)
        elseif K2 * K1h >= 512
            min(256, two_blk_thr_cap)
        else
            128
        end
    else
        # xymode == 2 (XY15)
        if K2 * K1h >= 1600 && T === Float32
            two_blk_thr_cap
        elseif K2 * K1h >= 512
            min(256, two_blk_thr_cap)
        else
            128
        end
    end
    # When SMEM restricts XY to 1 block/SM, allow up to 64 regs/thread if the SM register file supports it
    # (prevents ptxas from capping at 40 regs and spilling to local memory on large meshes like 120^3).
    maxregs_xy = (xymode != 0 && smem_xy > two_blk_cap && threads_xy > 0 && regs_sm ÷ threads_xy >= 64) ? 64 : 0

    threads_x = (tx * K1_fft >= 768 && T === Float32) ? 256 : _pencil_threads(tx, K1_fft, fx, T)
    threads_y = _pencil_threads(tx, K2, fy, T)
    threads_z = if T === Float32 && tx == 8 && K3 <= 76
        min(128, max(64, cld(tx * (K3 ÷ minimum(fz)), 32) * 32))
    else
        _pencil_threads(tx, K3, fz, T)
    end
    threads_z_vir = (T === Float32 && tx == 8) ? 64 : min(threads_z, 128)
    tw_x = _make_twiddles(T, K1_fft)
    tw_x_rc = even_x ? _make_twiddles(T, K1) : CuArray(Complex{T}[one(Complex{T})])
    tw_y = _make_twiddles(T, K2)
    tw_z = _make_twiddles(T, K3)
    return CompactPencilFFTPlan{T,even_x,fx,fy,fz,tx,spx,xymode}(
        Int32(K1), Int32(K2), Int32(K3),
        threads_xy, threads_x, threads_y, threads_z, threads_z_vir, maxregs_xy,
        smem_xy, smem_x, smem_y, smem_z,
        tw_x, tw_x_rc, tw_y, tw_z)
end

function maybe_compact_fft_plan(::Type{T}, mesh::NTuple{3,Int}) where {T<:AbstractFloat}
    K1, K2, K3 = mesh
    (4 <= K1 <= _COMPACT_FFT_MAX_DIM &&
     4 <= K2 <= _COMPACT_FFT_MAX_DIM &&
     4 <= K3 <= _COMPACT_FFT_MAX_DIM) || return nothing
    even_x = iseven(K1)
    K1_fft = even_x ? (K1 ÷ 2) : K1
    fx = _compact_fft_factors(K1_fft)
    fy = _compact_fft_factors(K2)
    fz = _compact_fft_factors(K3)
    (fx === nothing || fy === nothing || fz === nothing) && return nothing
    max_bytes, _, _, _ = _device_smem_caps()
    return _build_compact_pencil_plan(T, mesh, even_x, fx, fy, fz, max_bytes)
end

@inline _grid_view(grid_flat::CuArray{T,1}, ::Val{true}) where {T<:AbstractFloat} = reinterpret(Complex{T}, grid_flat)
@inline _grid_view(grid_flat, ::Val{true}) = grid_flat
@inline _grid_view(grid_flat, ::Val{false}) = grid_flat

# Lightweight single-scalar block reduction into `acc[1]` for energy-only solves (`virial=false`).
@inline function _block_accumulate1!(acc, val::Float64)
    shared = CuStaticSharedArray(Float64, 32)
    tid0 = threadIdx().x - Int32(1)
    lane = (tid0 & Int32(31)) + Int32(1)
    warp = (tid0 >> Int32(5)) + Int32(1)
    nwarps = (blockDim().x + Int32(31)) >> Int32(5)
    s = _warp_sum(val)
    lane == Int32(1) && (@inbounds shared[warp] = s)
    sync_threads()
    if warp == Int32(1)
        s = lane <= nwarps ? (@inbounds shared[lane]) : 0.0
        s = _warp_sum(s)
        lane == Int32(1) && Definitions.@red acc[1] += s
    end
    return nothing
end

const _COMPACT_FFT_CONFIGURED = Dict{UInt,Int}()

# Configure opt-in dynamic SMEM (> standard block limit) and high-SMEM carveout once per compiled CuFunction.
@inline function _configure_compact_smem!(k, smem::Int)
    smem > 16_000 || return nothing
    key = UInt(k.fun.handle)
    prev = get(_COMPACT_FFT_CONFIGURED, key, 0)
    prev >= smem && return nothing
    std_blk = _device_caps()[6]
    if smem > std_blk - _COMPACT_FFT_STATIC_HEADROOM - 1_024
        CUDA.attributes(k.fun)[CUDA.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = smem
    end
    CUDA.attributes(k.fun)[CUDA.FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT] = 100
    _COMPACT_FFT_CONFIGURED[key] = smem
    return nothing
end
