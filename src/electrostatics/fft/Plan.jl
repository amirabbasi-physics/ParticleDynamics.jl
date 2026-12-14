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

const _ES_DEV_MAX_THR_BLK_MAP = Dict{Int,Int}()

function _device_max_threads_per_block()
    dev = CUDA.device()
    did = Int(CUDA.deviceid(dev))
    return get!(_ES_DEV_MAX_THR_BLK_MAP, did) do
        Int(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK))
    end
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
    max_smem_bytes::Int
    barrier::CuArray{UInt32,1}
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
    per_sm_est = 2 * (two_blk_cap_dev + _COMPACT_FFT_STATIC_HEADROOM)
    three_blk_cap = min(max_bytes, (per_sm_est ÷ 3) - _COMPACT_FFT_STATIC_HEADROOM)
    two_blk_thr_cap = min(768, (max_thr_sm ÷ 2) & ~31)
    three_blk_thr_cap = min(512, (max_thr_sm ÷ 3) & ~31)
    if tx == 0
        if T === Float32
            nyq16 = _z_nyq_packed(K1h, 16)
            # Use TX = 8 when TX = 16 leaves a large empty tail (except K1h % 16 == 1, which
            # Nyquist-packs kx = K1/2 into cld(K2, 16) full tiles: e.g. 64^3 320 -> 132 Z-tiles!),
            # on compact odd-K1 meshes (35^3, 45^3, 63^3), or on 50..56 meshes with K1h <= 28 (54^3).
            tx = (K3 <= 76 && ((!even_x && K3 <= 64) || (!nyq16 && cld(K1h, 16) * 16 - K1h >= 10) || (50 <= K3 <= 56 && K1h <= 28))) ? 8 : 16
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
        xymode, smem_xy = _select_xy_mode_even(s2bcf, s15, max_bytes, two_blk_cap, three_blk_cap)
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
        # xymode == 2 (XY15): cap threads at three_blk_thr_cap when SMEM fits 3 blk/SM (64^3-72^3 -> +50% occ!)
        if K2 * K1h >= 1600 && T === Float32
            smem_xy <= three_blk_cap ? three_blk_thr_cap : two_blk_thr_cap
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
    barrier = CUDA.zeros(UInt32, 1)
    return CompactPencilFFTPlan{T,even_x,fx,fy,fz,tx,spx,xymode}(
        Int32(K1), Int32(K2), Int32(K3),
        threads_xy, threads_x, threads_y, threads_z, threads_z_vir, maxregs_xy,
        smem_xy, smem_x, smem_y, smem_z,
        tw_x, tw_x_rc, tw_y, tw_z,
        max_bytes, barrier)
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

# Channel-aware batch helpers (`Val(NF)` supporting both legacy `Bool` and `Int >= 1`).
@inline _nf_count(::Val{false}) = 1
@inline _nf_count(::Val{true}) = 2
@inline _nf_count(::Val{N}) where {N} = Int(N)
@inline _nf_val(::Val{false}) = Val(1)
@inline _nf_val(::Val{true}) = Val(2)
@inline _nf_val(v::Val{N}) where {N} = v

@generated _nf_is_batched(::Val{N}) where {N} =
    Expr(:block, Expr(:meta, :inline), :(return Val($(N isa Bool ? N : (Int(N) > 1)))))

@inline _const_ch(a::CuDeviceArray) = CUDA.Const(a)
@inline _const_ch(n::NegatedTable) = NegatedTable(_const_ch(n.a))
@inline _const_ch(t::Tuple) = map(_const_ch, t)
@inline _const_ch(a) = a

# Nyquist kx = K1/2 tail packing (K1h % TX == 1): packs all K2 rows of kx = K1/2 into
# cld(K2, TX) full Z-tiles instead of K2 1-lane tiles (e.g. 64^3 Z-tiles 320 -> 132, -59%).
@inline _z_nyq_packed(K1h::Integer, TX::Integer) = (Int(K1h) > 1) && (Int(K1h) % Int(TX) == 1)
@inline _z_tiles_per_ch(K1h::Integer, K2::Integer, TX::Integer) =
    _z_nyq_packed(K1h, TX) ? ((Int(K1h) ÷ Int(TX)) * Int(K2) + cld(Int(K2), Int(TX))) : (cld(Int(K1h), Int(TX)) * Int(K2))

# Pure CPU-testable even-K1 XY mode selector (prefers XY15 at 64^3-72^3 to unlock 3 blk/SM).
@inline function _select_xy_mode_even(s2bcf::Int, s15::Int, max_bytes::Int,
                                      two_blk_cap::Int, three_blk_cap::Int)
    s2bcf <= three_blk_cap && return 3, s2bcf
    s15 <= three_blk_cap && return 2, s15
    s2bcf <= two_blk_cap && return 3, s2bcf
    s15 <= two_blk_cap && return 2, s15
    s2bcf <= max_bytes && return 3, s2bcf
    s15 <= max_bytes && return 2, s15
    return 0, 0
end

# Compile-time channel-indexed G / Vc accessors (0 B PTX spill):
#   - 1D G / 2D Vc: single shared table across all channels (NF=1 or PIMD beads)
#   - NTuple{NF, ...}: heterogeneous per-channel tuple (NF=2 Dual LJPME, NF=3 Rank-2 C6)
#   - 2D G / 3D Vc: stacked per-replica buffers (column/slice ch + 1)
@inline _ch_g(G::AbstractVector, ch::Int32, mr::Int32) = @inbounds G[mr]
@inline _ch_g(G::AbstractMatrix, ch::Int32, mr::Int32) = @inbounds G[mr, ch + Int32(1)]
@generated function _ch_g(Gs::NTuple{NF,Any}, ch::Int32, mr::Int32) where {NF}
    if NF == 1
        return Expr(:block, Expr(:meta, :inline), :(@inbounds return Gs[1][mr]))
    elseif NF == 2
        return Expr(:block, Expr(:meta, :inline), :(@inbounds return ch == Int32(1) ? Gs[2][mr] : Gs[1][mr]))
    end
    ex = :(@inbounds Gs[$NF][mr])
    for k in (NF - 1):-1:1
        ex = :(ch == Int32($(k - 1)) ? (@inbounds Gs[$k][mr]) : $ex)
    end
    return Expr(:block, Expr(:meta, :inline), :(return $ex))
end

@inline _ch_vc(Vc::AbstractMatrix, c::Int32, ch::Int32, mr::Int32) = @inbounds Vc[c, mr]
@inline _ch_vc(Vc::AbstractArray{T,3}, c::Int32, ch::Int32, mr::Int32) where {T} = @inbounds Vc[c, mr, ch + Int32(1)]
@generated function _ch_vc(Vcs::NTuple{NF,Any}, c::Int32, ch::Int32, mr::Int32) where {NF}
    if NF == 1
        return Expr(:block, Expr(:meta, :inline), :(@inbounds return Vcs[1][c, mr]))
    elseif NF == 2
        return Expr(:block, Expr(:meta, :inline), :(@inbounds return ch == Int32(1) ? Vcs[2][c, mr] : Vcs[1][c, mr]))
    end
    ex = :(@inbounds Vcs[$NF][c, mr])
    for k in (NF - 1):-1:1
        ex = :(ch == Int32($(k - 1)) ? (@inbounds Vcs[$k][c, mr]) : $ex)
    end
    return Expr(:block, Expr(:meta, :inline), :(return $ex))
end

@inline _block_accumulate_ch1!(acc::AbstractVector{Float64}, ::Int32, val::Float64) = _block_accumulate1!(acc, val)
@inline _block_accumulate_ch7!(acc::AbstractVector{Float64}, ::Int32, vals::NTuple{7,Float64}) = _block_accumulate7!(acc, vals)

@inline function _block_accumulate_ch1!(acc::AbstractMatrix{Float64}, ch::Int32, val::Float64)
    shared = CuStaticSharedArray(Float64, 32)
    tid0 = threadIdx().x - Int32(1)
    lane = (tid0 & Int32(31)) + Int32(1)
    warp = (tid0 >> Int32(5)) + Int32(1)
    nwarps = (blockDim().x + Int32(31)) >> Int32(5)
    s = _warp_sum(val)
    lane == Int32(1) && (@inbounds shared[warp] = s)
    sync_threads()
    if warp == Int32(1)
        s = _warp_sum(lane <= nwarps ? (@inbounds shared[lane]) : 0.0)
        lane == Int32(1) && Definitions.@red acc[1, ch + Int32(1)] += s
    end
    return nothing
end

@inline function _block_accumulate_ch7!(acc::AbstractMatrix{Float64}, ch::Int32, vals::NTuple{7,Float64})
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
            col = ch + Int32(1)
            Definitions.@red acc[1, col] += t1; Definitions.@red acc[2, col] += t2
            Definitions.@red acc[3, col] += t3; Definitions.@red acc[4, col] += t4
            Definitions.@red acc[5, col] += t5; Definitions.@red acc[6, col] += t6
            Definitions.@red acc[7, col] += t7
        end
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

# Spectral solve tuple helpers (shared by PencilKernels and SmallMeshFFT, 0 B PTX spill).
function _emit_vc_acc!(ex::Expr, asym::Symbol, as3sym::Symbol)
    push!(ex.args, :(@inbounds begin
        vt1 = muladd($asym, _ch_vc(Vcs, Int32(1), ch, mr), vt1); vt2 = muladd($asym, _ch_vc(Vcs, Int32(2), ch, mr), vt2)
        vt3 = muladd($asym, _ch_vc(Vcs, Int32(3), ch, mr), vt3); vt4 = muladd($asym, _ch_vc(Vcs, Int32(4), ch, mr), vt4)
        vt5 = muladd($as3sym, _ch_vc(Vcs, Int32(5), ch, mr), vt5); vt6 = muladd($as3sym, _ch_vc(Vcs, Int32(6), ch, mr), vt6)
    end))
end

@generated function _load_g_oct_tuple(Gs, ch::Int32, m_lx::Int32, g_stride_oct::Int32, j::Int32,
                                      ::Val{N}, ::Val{M}, ::Val{R}) where {N,M,R}
    rh = R ÷ 2; nh = N >> 1
    exs = Expr[]; syms = Symbol[]
    for r in 0:(R - 1)
        gsym = Symbol(:g_, r); push!(syms, gsym)
        if r < rh
            push!(exs, :(kz_o = j + Int32($(r * M))))
        elseif iseven(R) || r > rh
            push!(exs, :(kz_o = Int32($(N - r * M)) - j))
        else
            push!(exs, :(kz_r = j + Int32($(r * M))), :(kz_o = kz_r > Int32($nh) ? (Int32($N) - kz_r) : kz_r))
        end
        push!(exs, :($gsym = _ch_g(Gs, ch, m_lx + kz_o * g_stride_oct)))
    end
    push!(exs, :(return $(Expr(:tuple, syms...))))
    return Expr(:block, Expr(:meta, :inline), exs...)
end

@generated function _solve_scale_store!(dst, out0::Int32, ostep::Int32, y::NTuple{R,Complex{T}},
                                        gs::NTuple{R,T}, et::T, ::Val{REV}, ::Val{ENERGY}) where {R,T,REV,ENERGY}
    ex = Expr(:block, Expr(:meta, :inline))
    for r in 0:(R - 1)
        gidx = REV ? (R - r) : (r + 1)
        push!(ex.args, :(yr = y[$(r + 1)]), :(Gm = gs[$gidx]))
        ENERGY && push!(ex.args, :(et = muladd(abs2(yr), Gm, et)))
        idx = r == 0 ? :out0 : (r == 1 ? :(out0 + ostep) : :(out0 + Int32($r) * ostep))
        push!(ex.args, :(@inbounds dst[$idx] = yr * Gm))
    end
    push!(ex.args, :(return et))
    return ex
end

# Flat branchless octant G scale+store for fused Z solve (zero half-warp divergence,
# full TX * M thread parallelism, and minimum register footprint across radix-7/8/9/10).
@generated function _solve_store_flat!(dst, out0::Int32, ostep::Int32, y::NTuple{R,Complex{T}},
                                       m_lx::Int32, g_stride_oct::Int32, j::Int32,
                                       Gs, ch::Int32, et::T,
                                       ::Val{N}, ::Val{M}, ::Val{ENERGY}) where {R,T,N,M,ENERGY}
    ex = Expr(:block, Expr(:meta, :inline))
    rh = R ÷ 2; nh = N >> 1
    for r in 0:(R - 1)
        if r < rh
            push!(ex.args, :(kz_o = j + Int32($(r * M))))
        elseif iseven(R) || r > rh
            push!(ex.args, :(kz_o = Int32($(N - r * M)) - j))
        else
            push!(ex.args, :(kz_r = j + Int32($(r * M))), :(kz_o = kz_r > Int32($nh) ? (Int32($N) - kz_r) : kz_r))
        end
        push!(ex.args, :(Gm = _ch_g(Gs, ch, m_lx + kz_o * g_stride_oct)), :(yr = y[$(r + 1)]))
        ENERGY && push!(ex.args, :(et = muladd(abs2(yr), Gm, et)))
        idx = r == 0 ? :out0 : (r == 1 ? :(out0 + ostep) : :(out0 + Int32($r) * ostep))
        push!(ex.args, :(@inbounds dst[$idx] = yr * Gm))
    end
    push!(ex.args, :(return et))
    return ex
end

# Self-conjugate j == 0 (JHALF=false: pairs (r, R-r)) or j == M÷2 (JHALF=true: pairs (r, R-1-r)).
@generated function _solve_store_selfconj!(dst, out0::Int32, ostep::Int32, y::NTuple{R,Complex{T}},
                                           m_lx::Int32, g_stride_oct::Int32, Gs, ch::Int32, et::T,
                                           ::Val{N}, ::Val{M}, ::Val{JHALF}, ::Val{ENERGY}) where {R,T,N,M,JHALF,ENERGY}
    ex = Expr(:block, Expr(:meta, :inline))
    if !JHALF
        push!(ex.args, :(y0 = y[1]), :(G0 = _ch_g(Gs, ch, m_lx)))
        ENERGY && push!(ex.args, :(et = muladd(abs2(y0), G0, et)))
        push!(ex.args, :(@inbounds dst[out0] = y0 * G0))
        for r in 1:((R - 1) ÷ 2)
            rc = R - r
            push!(ex.args, :(Gm = _ch_g(Gs, ch, m_lx + Int32($(r * M)) * g_stride_oct)),
                           :(yp = y[$(r + 1)]), :(yn = y[$(rc + 1)]))
            ENERGY && push!(ex.args, :(et = muladd(abs2(yp) + abs2(yn), Gm, et)))
            push!(ex.args, :(@inbounds dst[out0 + Int32($r) * ostep] = yp * Gm),
                           :(@inbounds dst[out0 + Int32($rc) * ostep] = yn * Gm))
        end
        if iseven(R)
            rh = R ÷ 2
            push!(ex.args, :(Gh = _ch_g(Gs, ch, m_lx + Int32($(rh * M)) * g_stride_oct)), :(yh = y[$(rh + 1)]))
            ENERGY && push!(ex.args, :(et = muladd(abs2(yh), Gh, et)))
            push!(ex.args, :(@inbounds dst[out0 + Int32($rh) * ostep] = yh * Gh))
        end
    else
        mh = M ÷ 2
        for r in 0:(R ÷ 2 - 1)
            rc = R - 1 - r
            push!(ex.args, :(Gm = _ch_g(Gs, ch, m_lx + Int32($(mh + r * M)) * g_stride_oct)),
                           :(yp = y[$(r + 1)]), :(yn = y[$(rc + 1)]))
            ENERGY && push!(ex.args, :(et = muladd(abs2(yp) + abs2(yn), Gm, et)))
            p1 = r == 0 ? :out0 : :(out0 + Int32($r) * ostep)
            push!(ex.args, :(@inbounds dst[$p1] = yp * Gm),
                           :(@inbounds dst[out0 + Int32($rc) * ostep] = yn * Gm))
        end
        if isodd(R)
            rh = R ÷ 2
            push!(ex.args, :(Gh = _ch_g(Gs, ch, m_lx + Int32($(N >> 1)) * g_stride_oct)), :(yh = y[$(rh + 1)]))
            ENERGY && push!(ex.args, :(et = muladd(abs2(yh), Gh, et)))
            push!(ex.args, :(@inbounds dst[out0 + Int32($rh) * ostep] = yh * Gh))
        end
    end
    push!(ex.args, :(return et))
    return ex
end

function _gen_solve_reg_pair_expr(R::Int, ENERGY::Bool, VIRIAL::Bool, TRICLINIC::Bool)
    ex = Expr(:block, Expr(:meta, :inline))
    outs = Vector{Symbol}(undef, R)
    function emit_single(r::Int)
        mr_ex = r == 0 ? :m0 : :(m0 + Int32($r) * g_stride_m)
        sym = Symbol(:ys_, r); outs[r + 1] = sym
        push!(ex.args, :(mr = $mr_ex), :(yr = y[$(r + 1)]), :(Gm = _ch_g(Gs, ch, mr)), :($sym = yr * Gm))
        if ENERGY
            push!(ex.args, :(a = abs2(yr)), :(et = muladd(a, Gm, et)))
            VIRIAL && _emit_vc_acc!(ex, :a, :a)
        end
    end
    if TRICLINIC
        for r in 0:(R - 1); emit_single(r); end
    else
        emit_single(0)
        for r in 1:((R - 1) ÷ 2)
            rc = R - r; sr = Symbol(:ys_, r); src = Symbol(:ys_, rc)
            outs[r + 1] = sr; outs[rc + 1] = src
            push!(ex.args, :(mr = m0 + Int32($r) * g_stride_m), :(yp = y[$(r + 1)]), :(yn = y[$(rc + 1)]))
            push!(ex.args, :(Gm = _ch_g(Gs, ch, mr)), :($sr = yp * Gm), :($src = yn * Gm))
            if ENERGY
                push!(ex.args, :(ap = abs2(yp)), :(an = abs2(yn)), :(asum = ap + an), :(et = muladd(asum, Gm, et)))
                if VIRIAL
                    push!(ex.args, :(adif = ap - an))
                    _emit_vc_acc!(ex, :asum, :adif)
                end
            end
        end
        iseven(R) && emit_single(R ÷ 2)
    end
    push!(ex.args, :(return $(Expr(:tuple, outs...)), et, vt1, vt2, vt3, vt4, vt5, vt6))
    return ex
end

@generated _solve_tuple_reg(y::NTuple{R,Complex{T}}, m0::Int32, g_stride_m::Int32, Gs, Vcs, ch::Int32,
                            et::T, vt1::T, vt2::T, vt3::T, vt4::T, vt5::T, vt6::T,
                            ::Val{ENERGY}, ::Val{VIRIAL}, ::Val{TRICLINIC}) where {R,T,ENERGY,VIRIAL,TRICLINIC} =
    _gen_solve_reg_pair_expr(R, ENERGY, VIRIAL, TRICLINIC)
