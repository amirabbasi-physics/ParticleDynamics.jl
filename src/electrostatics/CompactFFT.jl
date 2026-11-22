# ==============================================================================
#   Compact Shared-Memory 3D FFT + Fused Spectral Solve (K <= 128)
# ==============================================================================
# Replaces the multi-launch cuFFT R2C + _solve_kernel! + cuFFT C2R pipeline for
# compact 2-3-5-7 smooth grids (4 <= K1, K2, K3 <= 128) in two tiers:
#   - 2D-slice tier (K <= 64, CompactSliceFFTPlan): 3 coalesced SMEM kernels
#       1. _compact_fft_xy_fwd_kernel!      : R2C along X + C2C along Y (per z-slice)
#       2. _compact_fft_z_solve_bwd_kernel! : C2C fwd Z + fused G/Vc solve + C2C bwd Z
#       3. _compact_fft_xy_bwd_kernel!      : C2C bwd Y + C2R along X (per z-slice)
#   - 1D-pencil tier (64 < K <= 128, CompactPencilFFTPlan): 5 high-occupancy
#     batched 1D-pencil SMEM kernels (coalesced TILE_X=16/8 tiles, fused
#     global-to-SMEM first stage, SMEM-to-global last stage, and fused Z solve)
#       1. _pencil_x_r2c_kernel!       : coalesced batched R2C along X
#       2. _pencil_y_c2c_fwd_kernel!   : coalesced tiled C2C fwd along Y
#       3. _pencil_z_solve_bwd_kernel! : fused C2C fwd Z + G/Vc solve + C2C bwd Z
#       4. _pencil_y_c2c_bwd_kernel!   : coalesced tiled C2C bwd along Y
#       5. _pencil_x_c2r_kernel!       : coalesced batched C2R along X
#
# Block-wide Stockham stages keep all threads busy with compile-time radices
# {2,3,4,5,6,7,8,9}, compile-time strides (zero runtime integer division),
# twiddle-free stage 1 (m == 1), and unrolled stage dispatch (zero local spills).
# Supports both single-mesh (B = 1) and fused dual-mesh (B = 2) workspaces,
# Float32 and Float64, and optional virial-free energy-only solves.

"""Use the compact shared-memory 3D FFT + fused spectral solve for smooth grids (`≤ 128³`)."""
const COMPACT_FFT = Ref(true)

const _COMPACT_FFT_SLICE_MAX_DIM = 64
const _COMPACT_FFT_MAX_DIM = 128
const _COMPACT_FFT_STD_BYTES = 46_500   # leaves >= 2.6 KiB for _block_accumulate7! inside 48 KiB
const _COMPACT_FFT_STATIC_HEADROOM = 2_048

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

function _device_max_dynamic_smem()
    dev = CUDA.device()
    optin = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
    std = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)
    return max(Int(optin), Int(std)) - _COMPACT_FFT_STATIC_HEADROOM
end

abstract type CompactFFTPlan end

struct CompactSliceFFTPlan{T<:AbstractFloat,EVENX,FX,FY,FZ,BATCHX,ZSPLIT} <: CompactFFTPlan
    K1::Int32
    K2::Int32
    K3::Int32
    threads_xy::Int
    threads_z::Int
    smem_xy::Int
    smem_z::Int
    tw_x::CuArray{Complex{T},1}
    tw_x_rc::CuArray{Complex{T},1}
    tw_y::CuArray{Complex{T},1}
    tw_z::CuArray{Complex{T},1}
end

struct CompactPencilFFTPlan{T<:AbstractFloat,EVENX,FX,FY,FZ,TX,SPX,XYMODE,BATCHX} <: CompactFFTPlan
    K1::Int32
    K2::Int32
    K3::Int32
    threads_xy::Int
    threads_x::Int
    threads_y::Int
    threads_z::Int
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

function _build_compact_pencil_plan(::Type{T}, mesh::NTuple{3,Int},
                                    even_x::Bool, fx::Tuple, fy::Tuple, fz::Tuple,
                                    max_bytes::Int;
                                    tx::Int=0,
                                    allow_fuse_xy::Bool=true) where {T<:AbstractFloat}
    K1, K2, K3 = mesh
    K1_fft = even_x ? (K1 ÷ 2) : K1
    K1h = K1 ÷ 2 + 1
    if tx == 0
        if T === Float32
            # Use TX = 8 when TX = 16 leaves a large empty tail (e.g. 70^3 K1h=36, 72^3 K1h=37).
            tx = (K3 <= 76 && (cld(K1h, 16) * 16 - K1h >= 10)) ? 8 : 16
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
    #   3 = full-slice bank-conflict-free 2-buffer fused 2D XY (4-5 barriers; preferred at >=2 blk/SM or when xy15 is also 1 blk/SM)
    #   2 = 1.5-buffer bank-conflict-free fused 2D XY (keeps 2 blk/SM when xy2bcf crosses 49 KiB, e.g. 80^3 -> 38.75 KiB)
    #   1 = standard 2-buffer fused 2D XY (odd K1 when it fits SMEM)
    #   0 = 5-kernel 1D-pencil fallback (128^3 Float32, large Float64, or small-SMEM GPUs)
    xymode = 0
    batch_x = false
    smem_xy = 0
    if allow_fuse_xy && even_x
        s2bcf = _xy2bcf_smem_elems(K1_fft, K1h, K2) * sizeof(Complex{T})
        s15 = _xy15_smem_elems(K1_fft, K1h, K2) * sizeof(Complex{T})
        two_blk_cap = min(max_bytes, 49_000)
        if s2bcf <= two_blk_cap
            xymode = 3
            smem_xy = s2bcf
        elseif s15 <= two_blk_cap
            xymode = 2
            smem_xy = s15
        elseif s2bcf <= max_bytes
            xymode = 3
            smem_xy = s2bcf
        elseif s15 <= max_bytes
            xymode = 2
            smem_xy = s15
        end
    elseif allow_fuse_xy
        sx = _fft_pad(K1_fft)
        sy = _fft_pad(K2)
        full_xy = max(sx * K2, K1h * sy)
        smem_full_xy = 2 * full_xy * sizeof(Complex{T})
        buf_xy = full_xy
        if smem_full_xy > max_bytes
            buf_xy = max(K1h * sy, 2 * sx)
            batch_x = true
        end
        s2 = 2 * buf_xy * sizeof(Complex{T})
        if s2 <= max_bytes
            xymode = 1
            smem_xy = s2
        end
    end

    threads_xy = if xymode == 0
        0
    elseif xymode == 3
        if T === Float32 && K2 * K1h >= 1600
            (smem_xy > 49_000 || K2 >= 72 || K2 == 60) ? 768 : 512
        elseif K2 * K1h >= 512
            256
        else
            128
        end
    elseif xymode == 2
        if K2 * K1h >= 1600 && T === Float32
            768
        elseif K2 * K1h >= 512
            256
        else
            128
        end
    else
        (K2 * K1h >= 1600 && T === Float32) ? 512 : ((K2 * K1h >= 512) ? 256 : 128)
    end

    threads_x = (tx * K1_fft >= 768 && T === Float32) ? 256 : _pencil_threads(tx, K1_fft, fx, T)
    threads_y = _pencil_threads(tx, K2, fy, T)
    threads_z = (T === Float32 && tx == 8 && K3 <= 76) ? 128 : _pencil_threads(tx, K3, fz, T)
    tw_x = _make_twiddles(T, K1_fft)
    tw_x_rc = even_x ? _make_twiddles(T, K1) : CuArray(Complex{T}[one(Complex{T})])
    tw_y = _make_twiddles(T, K2)
    tw_z = _make_twiddles(T, K3)
    return CompactPencilFFTPlan{T,even_x,fx,fy,fz,tx,spx,xymode,batch_x}(
        Int32(K1), Int32(K2), Int32(K3),
        threads_xy, threads_x, threads_y, threads_z,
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
    K1h = K1 ÷ 2 + 1
    fx = _compact_fft_factors(K1_fft)
    fy = _compact_fft_factors(K2)
    fz = _compact_fft_factors(K3)
    (fx === nothing || fy === nothing || fz === nothing) && return nothing
    max_bytes = _device_max_dynamic_smem()
    # For even-K1 Float32 meshes with max dim >= 48 (48^3, 54^3, 60^3, 64^3), the
    # bank-conflict-free XY2BCF + PencilZ path is 13-25% faster than CompactSliceFFTPlan
    # on both plain and full energy+virial solves.
    if T === Float32 && even_x && max(K1, K2, K3) >= 48
        p_fast = _build_compact_pencil_plan(T, mesh, even_x, fx, fy, fz, max_bytes)
        p_fast !== nothing && return p_fast
    end
    if K1 <= _COMPACT_FFT_SLICE_MAX_DIM &&
       K2 <= _COMPACT_FFT_SLICE_MAX_DIM &&
       K3 <= _COMPACT_FFT_SLICE_MAX_DIM
        sx = _fft_pad(K1_fft)
        sy = _fft_pad(K2)
        sz = _fft_pad(K3)
        full_xy = max(sx * K2, K1h * sy)
        smem_full_xy = 2 * full_xy * sizeof(Complex{T})
        batch_x = false
        buf_xy = full_xy
        if smem_full_xy > max_bytes && !even_x
            buf_xy = max(K1h * sy, 2 * sx)
            batch_x = true
        end
        zsplit = (K1h >= 28 && K3 >= 54) ? 2 : 1
        zchunk = cld(K1h, zsplit)
        buf_z = zchunk * sz
        smem_xy = 2 * buf_xy * sizeof(Complex{T})
        smem_z = 2 * buf_z * sizeof(Complex{T})
        if smem_xy <= max_bytes && smem_z <= max_bytes
            threads_xy = (K2 * K1h >= 1600 && T === Float32) ? 512 : ((K2 * K1h >= 512) ? 256 : 128)
            threads_z = (zchunk * K3 >= 1600 && T === Float32) ? 512 : ((zchunk * K3 >= 512) ? 256 : 128)
            tw_x = _make_twiddles(T, K1_fft)
            tw_x_rc = even_x ? _make_twiddles(T, K1) : CuArray(Complex{T}[one(Complex{T})])
            tw_y = _make_twiddles(T, K2)
            tw_z = _make_twiddles(T, K3)
            return CompactSliceFFTPlan{T,even_x,fx,fy,fz,batch_x,zsplit}(
                Int32(K1), Int32(K2), Int32(K3),
                threads_xy, threads_z, smem_xy, smem_z,
                tw_x, tw_x_rc, tw_y, tw_z)
        end
    end
    return _build_compact_pencil_plan(T, mesh, even_x, fx, fy, fz, max_bytes)
end

@inline _rot_i(z::Complex{T}) where {T} = Complex{T}(-imag(z), real(z))
@inline _rot_isign(z::Complex{T}, ::Val{-1}) where {T} = Complex{T}(imag(z), -real(z))
@inline _rot_isign(z::Complex{T}, ::Val{1}) where {T} = Complex{T}(-imag(z), real(z))

@inline function _butterfly2(a0::Complex{T}, a1::Complex{T}) where {T}
    return (a0 + a1, a0 - a1)
end

@inline function _butterfly3(a0::Complex{T}, a1::Complex{T}, a2::Complex{T}, ::Val{SIGN}) where {T,SIGN}
    t1 = a1 + a2
    d1 = a1 - a2
    y0 = a0 + t1
    r1 = a0 - T(0.5) * t1
    s3 = T(SIGN * 0.86602540378443864676)
    i1 = _rot_i(s3 * d1)
    return (y0, r1 + i1, r1 - i1)
end

@inline function _butterfly4(a0::Complex{T}, a1::Complex{T}, a2::Complex{T}, a3::Complex{T}, ::Val{SIGN}) where {T,SIGN}
    p0 = a0 + a2; p1 = a0 - a2
    q0 = a1 + a3; q1 = _rot_isign(a1 - a3, Val(SIGN))
    return (p0 + q0, p1 + q1, p0 - q0, p1 - q1)
end

@inline function _butterfly5(a0::Complex{T}, a1::Complex{T}, a2::Complex{T}, a3::Complex{T}, a4::Complex{T}, ::Val{SIGN}) where {T,SIGN}
    t1 = a1 + a4; t2 = a2 + a3
    d1 = a1 - a4; d2 = a2 - a3
    y0 = a0 + t1 + t2
    c1 = T(0.30901699437494742410)
    c2 = T(-0.80901699437494742410)
    s1 = T(SIGN * 0.95105651629515357212)
    s2 = T(SIGN * 0.58778525229247312917)
    r1 = a0 + c1 * t1 + c2 * t2
    r2 = a0 + c2 * t1 + c1 * t2
    i1 = _rot_i(s1 * d1 + s2 * d2)
    i2 = _rot_i(s2 * d1 - s1 * d2)
    return (y0, r1 + i1, r2 + i2, r2 - i2, r1 - i1)
end

@inline function _butterfly6(a0::Complex{T}, a1::Complex{T}, a2::Complex{T},
                             a3::Complex{T}, a4::Complex{T}, a5::Complex{T}, ::Val{SIGN}) where {T,SIGN}
    e0, e1, e2 = _butterfly3(a0, a2, a4, Val(SIGN))
    o0, o1, o2 = _butterfly3(a1, a3, a5, Val(SIGN))
    s3 = T(SIGN * 0.86602540378443864676)
    u1 = o1 * Complex{T}(T(0.5), s3)
    u2 = o2 * Complex{T}(T(-0.5), s3)
    return (e0 + o0, e1 + u1, e2 + u2, e0 - o0, e1 - u1, e2 - u2)
end

@inline function _butterfly7(a0::Complex{T}, a1::Complex{T}, a2::Complex{T}, a3::Complex{T},
                             a4::Complex{T}, a5::Complex{T}, a6::Complex{T}, ::Val{SIGN}) where {T,SIGN}
    t1 = a1 + a6; t2 = a2 + a5; t3 = a3 + a4
    d1 = a1 - a6; d2 = a2 - a5; d3 = a3 - a4
    y0 = a0 + t1 + t2 + t3
    c1 = T(0.62348980185873353053)
    c2 = T(-0.22252093395631440429)
    c3 = T(-0.90096886790241912624)
    s1 = T(SIGN * 0.78183148246802980871)
    s2 = T(SIGN * 0.97492791218182360702)
    s3 = T(SIGN * 0.43388373911755812048)
    r1 = a0 + c1 * t1 + c2 * t2 + c3 * t3
    r2 = a0 + c2 * t1 + c3 * t2 + c1 * t3
    r3 = a0 + c3 * t1 + c1 * t2 + c2 * t3
    i1 = _rot_i(s1 * d1 + s2 * d2 + s3 * d3)
    i2 = _rot_i(s2 * d1 - s3 * d2 - s1 * d3)
    i3 = _rot_i(s3 * d1 - s1 * d2 + s2 * d3)
    return (y0, r1 + i1, r2 + i2, r3 + i3, r3 - i3, r2 - i2, r1 - i1)
end

@inline function _butterfly8(a0::Complex{T}, a1::Complex{T}, a2::Complex{T}, a3::Complex{T},
                             a4::Complex{T}, a5::Complex{T}, a6::Complex{T}, a7::Complex{T}, ::Val{SIGN}) where {T,SIGN}
    e0, e1, e2, e3 = _butterfly4(a0, a2, a4, a6, Val(SIGN))
    o0, o1, o2, o3 = _butterfly4(a1, a3, a5, a7, Val(SIGN))
    h = T(0.70710678118654752440)
    hs = T(SIGN * 0.70710678118654752440)
    u1 = o1 * Complex{T}(h, hs)
    u2 = _rot_isign(o2, Val(SIGN))
    u3 = o3 * Complex{T}(-h, hs)
    return (e0 + o0, e1 + u1, e2 + u2, e3 + u3, e0 - o0, e1 - u1, e2 - u2, e3 - u3)
end

@inline function _butterfly9(a0::Complex{T}, a1::Complex{T}, a2::Complex{T},
                             a3::Complex{T}, a4::Complex{T}, a5::Complex{T},
                             a6::Complex{T}, a7::Complex{T}, a8::Complex{T}, ::Val{SIGN}) where {T,SIGN}
    u0, u1, u2 = _butterfly3(a0, a3, a6, Val(SIGN))
    v0, v1, v2 = _butterfly3(a1, a4, a7, Val(SIGN))
    w0, w1, w2 = _butterfly3(a2, a5, a8, Val(SIGN))
    w9_1 = Complex{T}(T(0.76604444311897803520), T(SIGN * 0.64278760968653932632))
    w9_2 = Complex{T}(T(0.17364817766693034885), T(SIGN * 0.98480775301220805937))
    w9_4 = Complex{T}(T(-0.93969262078590838405), T(SIGN * 0.34202014332566873304))
    y0, y3, y6 = _butterfly3(u0, v0, w0, Val(SIGN))
    y1, y4, y7 = _butterfly3(u1, v1 * w9_1, w1 * w9_2, Val(SIGN))
    y2, y5, y8 = _butterfly3(u2, v2 * w9_2, w2 * w9_4, Val(SIGN))
    return (y0, y1, y2, y3, y4, y5, y6, y7, y8)
end

@inline function _butterfly10(a0::Complex{T}, a1::Complex{T}, a2::Complex{T},
                              a3::Complex{T}, a4::Complex{T}, a5::Complex{T},
                              a6::Complex{T}, a7::Complex{T}, a8::Complex{T},
                              a9::Complex{T}, ::Val{SIGN}) where {T,SIGN}
    e0, e1, e2, e3, e4 = _butterfly5(a0, a2, a4, a6, a8, Val(SIGN))
    o0, o1, o2, o3, o4 = _butterfly5(a1, a3, a5, a7, a9, Val(SIGN))
    c1 = T(0.80901699437494742410); s1 = T(SIGN * 0.58778525229247312917)
    c2 = T(0.30901699437494742410); s2 = T(SIGN * 0.95105651629515357212)
    u1 = o1 * Complex{T}(c1, s1)
    u2 = o2 * Complex{T}(c2, s2)
    u3 = o3 * Complex{T}(-c2, s2)
    u4 = o4 * Complex{T}(-c1, s1)
    return (e0 + o0, e1 + u1, e2 + u2, e3 + u3, e4 + u4,
            e0 - o0, e1 - u1, e2 - u2, e3 - u3, e4 - u4)
end

@inline _tw_load(tw, idx::Int32, ::Val{-1}) = @inbounds tw[idx]
@inline _tw_load(tw, idx::Int32, ::Val{1}) = @inbounds conj(tw[idx])

@inline _apply_tw(a::Complex{T}, tw, idx::Int32, ::Val{1}, ::Val{SIGN}) where {T,SIGN} = a
@inline _apply_tw(a::Complex{T}, tw, idx::Int32, ::Val{M}, ::Val{SIGN}) where {T,M,SIGN} =
    a * _tw_load(tw, idx, Val(SIGN))

# Per-radix butterfly load/store helpers (small specialized methods guarantee full inlining).
@inline function _bf_step!(dst, src, in0::Int32, istep::Int32, out0::Int32, m32::Int32, jq::Int32, tw,
                           ::Val{2}, ::Val{M}, ::Val{SIGN}) where {M,SIGN}
    @inbounds begin
        a0 = src[in0]
        a1 = _apply_tw(src[in0 + istep], tw, jq + Int32(1), Val(M), Val(SIGN))
        y0, y1 = _butterfly2(a0, a1)
        dst[out0] = y0; dst[out0 + m32] = y1
    end
    return nothing
end

@inline function _bf_step!(dst, src, in0::Int32, istep::Int32, out0::Int32, m32::Int32, jq::Int32, tw,
                           ::Val{3}, ::Val{M}, ::Val{SIGN}) where {M,SIGN}
    @inbounds begin
        a0 = src[in0]
        a1 = _apply_tw(src[in0 + istep], tw, jq + Int32(1), Val(M), Val(SIGN))
        a2 = _apply_tw(src[in0 + Int32(2) * istep], tw, Int32(2) * jq + Int32(1), Val(M), Val(SIGN))
        y0, y1, y2 = _butterfly3(a0, a1, a2, Val(SIGN))
        dst[out0] = y0; dst[out0 + m32] = y1; dst[out0 + Int32(2) * m32] = y2
    end
    return nothing
end

@inline function _bf_step!(dst, src, in0::Int32, istep::Int32, out0::Int32, m32::Int32, jq::Int32, tw,
                           ::Val{4}, ::Val{M}, ::Val{SIGN}) where {M,SIGN}
    @inbounds begin
        a0 = src[in0]
        a1 = _apply_tw(src[in0 + istep], tw, jq + Int32(1), Val(M), Val(SIGN))
        a2 = _apply_tw(src[in0 + Int32(2) * istep], tw, Int32(2) * jq + Int32(1), Val(M), Val(SIGN))
        a3 = _apply_tw(src[in0 + Int32(3) * istep], tw, Int32(3) * jq + Int32(1), Val(M), Val(SIGN))
        y0, y1, y2, y3 = _butterfly4(a0, a1, a2, a3, Val(SIGN))
        dst[out0] = y0; dst[out0 + m32] = y1
        dst[out0 + Int32(2) * m32] = y2; dst[out0 + Int32(3) * m32] = y3
    end
    return nothing
end

@inline function _bf_step!(dst, src, in0::Int32, istep::Int32, out0::Int32, m32::Int32, jq::Int32, tw,
                           ::Val{5}, ::Val{M}, ::Val{SIGN}) where {M,SIGN}
    @inbounds begin
        a0 = src[in0]
        a1 = _apply_tw(src[in0 + istep], tw, jq + Int32(1), Val(M), Val(SIGN))
        a2 = _apply_tw(src[in0 + Int32(2) * istep], tw, Int32(2) * jq + Int32(1), Val(M), Val(SIGN))
        a3 = _apply_tw(src[in0 + Int32(3) * istep], tw, Int32(3) * jq + Int32(1), Val(M), Val(SIGN))
        a4 = _apply_tw(src[in0 + Int32(4) * istep], tw, Int32(4) * jq + Int32(1), Val(M), Val(SIGN))
        y0, y1, y2, y3, y4 = _butterfly5(a0, a1, a2, a3, a4, Val(SIGN))
        dst[out0] = y0; dst[out0 + m32] = y1; dst[out0 + Int32(2) * m32] = y2
        dst[out0 + Int32(3) * m32] = y3; dst[out0 + Int32(4) * m32] = y4
    end
    return nothing
end

@inline function _bf_step!(dst, src, in0::Int32, istep::Int32, out0::Int32, m32::Int32, jq::Int32, tw,
                           ::Val{6}, ::Val{M}, ::Val{SIGN}) where {M,SIGN}
    @inbounds begin
        a0 = src[in0]
        a1 = _apply_tw(src[in0 + istep], tw, jq + Int32(1), Val(M), Val(SIGN))
        a2 = _apply_tw(src[in0 + Int32(2) * istep], tw, Int32(2) * jq + Int32(1), Val(M), Val(SIGN))
        a3 = _apply_tw(src[in0 + Int32(3) * istep], tw, Int32(3) * jq + Int32(1), Val(M), Val(SIGN))
        a4 = _apply_tw(src[in0 + Int32(4) * istep], tw, Int32(4) * jq + Int32(1), Val(M), Val(SIGN))
        a5 = _apply_tw(src[in0 + Int32(5) * istep], tw, Int32(5) * jq + Int32(1), Val(M), Val(SIGN))
        y0, y1, y2, y3, y4, y5 = _butterfly6(a0, a1, a2, a3, a4, a5, Val(SIGN))
        dst[out0] = y0; dst[out0 + m32] = y1; dst[out0 + Int32(2) * m32] = y2
        dst[out0 + Int32(3) * m32] = y3; dst[out0 + Int32(4) * m32] = y4; dst[out0 + Int32(5) * m32] = y5
    end
    return nothing
end

@inline function _bf_step!(dst, src, in0::Int32, istep::Int32, out0::Int32, m32::Int32, jq::Int32, tw,
                           ::Val{7}, ::Val{M}, ::Val{SIGN}) where {M,SIGN}
    @inbounds begin
        a0 = src[in0]
        a1 = _apply_tw(src[in0 + istep], tw, jq + Int32(1), Val(M), Val(SIGN))
        a2 = _apply_tw(src[in0 + Int32(2) * istep], tw, Int32(2) * jq + Int32(1), Val(M), Val(SIGN))
        a3 = _apply_tw(src[in0 + Int32(3) * istep], tw, Int32(3) * jq + Int32(1), Val(M), Val(SIGN))
        a4 = _apply_tw(src[in0 + Int32(4) * istep], tw, Int32(4) * jq + Int32(1), Val(M), Val(SIGN))
        a5 = _apply_tw(src[in0 + Int32(5) * istep], tw, Int32(5) * jq + Int32(1), Val(M), Val(SIGN))
        a6 = _apply_tw(src[in0 + Int32(6) * istep], tw, Int32(6) * jq + Int32(1), Val(M), Val(SIGN))
        y0, y1, y2, y3, y4, y5, y6 = _butterfly7(a0, a1, a2, a3, a4, a5, a6, Val(SIGN))
        dst[out0] = y0; dst[out0 + m32] = y1; dst[out0 + Int32(2) * m32] = y2; dst[out0 + Int32(3) * m32] = y3
        dst[out0 + Int32(4) * m32] = y4; dst[out0 + Int32(5) * m32] = y5; dst[out0 + Int32(6) * m32] = y6
    end
    return nothing
end

@inline function _bf_step!(dst, src, in0::Int32, istep::Int32, out0::Int32, m32::Int32, jq::Int32, tw,
                           ::Val{8}, ::Val{M}, ::Val{SIGN}) where {M,SIGN}
    @inbounds begin
        a0 = src[in0]
        a1 = _apply_tw(src[in0 + istep], tw, jq + Int32(1), Val(M), Val(SIGN))
        a2 = _apply_tw(src[in0 + Int32(2) * istep], tw, Int32(2) * jq + Int32(1), Val(M), Val(SIGN))
        a3 = _apply_tw(src[in0 + Int32(3) * istep], tw, Int32(3) * jq + Int32(1), Val(M), Val(SIGN))
        a4 = _apply_tw(src[in0 + Int32(4) * istep], tw, Int32(4) * jq + Int32(1), Val(M), Val(SIGN))
        a5 = _apply_tw(src[in0 + Int32(5) * istep], tw, Int32(5) * jq + Int32(1), Val(M), Val(SIGN))
        a6 = _apply_tw(src[in0 + Int32(6) * istep], tw, Int32(6) * jq + Int32(1), Val(M), Val(SIGN))
        a7 = _apply_tw(src[in0 + Int32(7) * istep], tw, Int32(7) * jq + Int32(1), Val(M), Val(SIGN))
        y0, y1, y2, y3, y4, y5, y6, y7 = _butterfly8(a0, a1, a2, a3, a4, a5, a6, a7, Val(SIGN))
        dst[out0] = y0; dst[out0 + m32] = y1; dst[out0 + Int32(2) * m32] = y2; dst[out0 + Int32(3) * m32] = y3
        dst[out0 + Int32(4) * m32] = y4; dst[out0 + Int32(5) * m32] = y5; dst[out0 + Int32(6) * m32] = y6; dst[out0 + Int32(7) * m32] = y7
    end
    return nothing
end

@inline function _bf_step!(dst, src, in0::Int32, istep::Int32, out0::Int32, m32::Int32, jq::Int32, tw,
                           ::Val{9}, ::Val{M}, ::Val{SIGN}) where {M,SIGN}
    @inbounds begin
        a0 = src[in0]
        a1 = _apply_tw(src[in0 + istep], tw, jq + Int32(1), Val(M), Val(SIGN))
        a2 = _apply_tw(src[in0 + Int32(2) * istep], tw, Int32(2) * jq + Int32(1), Val(M), Val(SIGN))
        a3 = _apply_tw(src[in0 + Int32(3) * istep], tw, Int32(3) * jq + Int32(1), Val(M), Val(SIGN))
        a4 = _apply_tw(src[in0 + Int32(4) * istep], tw, Int32(4) * jq + Int32(1), Val(M), Val(SIGN))
        a5 = _apply_tw(src[in0 + Int32(5) * istep], tw, Int32(5) * jq + Int32(1), Val(M), Val(SIGN))
        a6 = _apply_tw(src[in0 + Int32(6) * istep], tw, Int32(6) * jq + Int32(1), Val(M), Val(SIGN))
        a7 = _apply_tw(src[in0 + Int32(7) * istep], tw, Int32(7) * jq + Int32(1), Val(M), Val(SIGN))
        a8 = _apply_tw(src[in0 + Int32(8) * istep], tw, Int32(8) * jq + Int32(1), Val(M), Val(SIGN))
        y0, y1, y2, y3, y4, y5, y6, y7, y8 = _butterfly9(a0, a1, a2, a3, a4, a5, a6, a7, a8, Val(SIGN))
        dst[out0] = y0; dst[out0 + m32] = y1; dst[out0 + Int32(2) * m32] = y2
        dst[out0 + Int32(3) * m32] = y3; dst[out0 + Int32(4) * m32] = y4; dst[out0 + Int32(5) * m32] = y5
        dst[out0 + Int32(6) * m32] = y6; dst[out0 + Int32(7) * m32] = y7; dst[out0 + Int32(8) * m32] = y8
    end
    return nothing
end

@inline function _bf_step!(dst, src, in0::Int32, istep::Int32, out0::Int32, m32::Int32, jq::Int32, tw,
                           ::Val{10}, ::Val{M}, ::Val{SIGN}) where {M,SIGN}
    @inbounds begin
        a0 = src[in0]
        a1 = _apply_tw(src[in0 + istep], tw, jq + Int32(1), Val(M), Val(SIGN))
        a2 = _apply_tw(src[in0 + Int32(2) * istep], tw, Int32(2) * jq + Int32(1), Val(M), Val(SIGN))
        a3 = _apply_tw(src[in0 + Int32(3) * istep], tw, Int32(3) * jq + Int32(1), Val(M), Val(SIGN))
        a4 = _apply_tw(src[in0 + Int32(4) * istep], tw, Int32(4) * jq + Int32(1), Val(M), Val(SIGN))
        a5 = _apply_tw(src[in0 + Int32(5) * istep], tw, Int32(5) * jq + Int32(1), Val(M), Val(SIGN))
        a6 = _apply_tw(src[in0 + Int32(6) * istep], tw, Int32(6) * jq + Int32(1), Val(M), Val(SIGN))
        a7 = _apply_tw(src[in0 + Int32(7) * istep], tw, Int32(7) * jq + Int32(1), Val(M), Val(SIGN))
        a8 = _apply_tw(src[in0 + Int32(8) * istep], tw, Int32(8) * jq + Int32(1), Val(M), Val(SIGN))
        a9 = _apply_tw(src[in0 + Int32(9) * istep], tw, Int32(9) * jq + Int32(1), Val(M), Val(SIGN))
        y0, y1, y2, y3, y4, y5, y6, y7, y8, y9 = _butterfly10(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, Val(SIGN))
        dst[out0] = y0; dst[out0 + m32] = y1; dst[out0 + Int32(2) * m32] = y2; dst[out0 + Int32(3) * m32] = y3; dst[out0 + Int32(4) * m32] = y4
        dst[out0 + Int32(5) * m32] = y5; dst[out0 + Int32(6) * m32] = y6; dst[out0 + Int32(7) * m32] = y7; dst[out0 + Int32(8) * m32] = y8; dst[out0 + Int32(9) * m32] = y9
    end
    return nothing
end

# Compile-time layout helpers (all positive literals -> zero bounds checks / zero local spills).
@generated function _xy_layout(::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{BATCHX}) where {EVENX,FX,FY,BATCHX}
    k1f = prod(FX)
    k1 = EVENX ? 2 * k1f : k1f
    k1h = k1 ÷ 2 + 1
    k2 = prod(FY)
    sx = iseven(k1f) ? k1f + 1 : k1f
    sy = iseven(k2) ? k2 + 1 : k2
    buf_xy = BATCHX ? max(k1h * sy, 2 * sx) : max(sx * k2, k1h * sy)
    bx = BATCHX ? min(k2, buf_xy ÷ (2 * sx)) : k2
    return :((Val($k1), Val($k1h), Val($k1f), Val($k2), Val($sx), Val($sy), Val($buf_xy), Val($bx)))
end

@generated function _z_layout(::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{FZ}, ::Val{ZSPLIT}) where {EVENX,FX,FY,FZ,ZSPLIT}
    k1f = prod(FX)
    k1 = EVENX ? 2 * k1f : k1f
    k1h = k1 ÷ 2 + 1
    k2 = prod(FY)
    k3 = prod(FZ)
    sz = iseven(k3) ? k3 + 1 : k3
    zchunk = cld(k1h, ZSPLIT)
    buf_z = zchunk * sz
    return :((Val($k1), Val($k1h), Val($k2), Val($k3), Val($sz), Val($zchunk), Val($buf_z)))
end

@generated _val_k3(::Val{FZ}) where {FZ} = :(Val($(prod(FZ))))

# Block-wide Stockham stage with compile-time N, M, Q, R, STRIDE (zero runtime int div).
@inline function _stockham_stage!(dst, dst_base::Int32, src, src_base::Int32,
                                  nlines::Int32, tw,
                                  ::Val{STRIDE}, ::Val{N}, ::Val{M}, ::Val{Q}, ::Val{R}, ::Val{SIGN}) where {STRIDE,N,M,Q,R,SIGN}
    nbf = Int32(N ÷ R)
    total = nlines * nbf
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    b = tid
    @inbounds while b < total
        if nbf == Int32(1)
            line = b
            bf = Int32(0)
        else
            line = b ÷ nbf
            bf = b - line * nbf
        end
        if M == 1
            l = bf
            j = Int32(0)
        elseif Q == 1
            l = Int32(0)
            j = bf
        else
            l = bf ÷ Int32(M)
            j = bf - l * Int32(M)
        end
        base = line * Int32(STRIDE)
        in0 = src_base + base + j + Int32(M) * l + Int32(1)
        istep = Int32(M * Q)
        out0 = dst_base + base + j + Int32(M * R) * l + Int32(1)
        _bf_step!(dst, src, in0, istep, out0, Int32(M), j * Int32(Q), tw, Val(R), Val(M), Val(SIGN))
        b += nthreads
    end
    sync_threads()
    return nothing
end

# Generated unrolled Stockham sequence: eliminates recursion so LLVM always inlines every stage.
@generated function _stockham_run!(buf0, off0::Int32, buf1, off1::Int32, nlines::Int32, tw,
                                   ::Val{STRIDE}, ::Val{N}, ::Val{F}, ::Val{SIGN}, ::Val{PING}) where {STRIDE,N,F,SIGN,PING}
    exs = Expr[]
    m = 1
    ping = PING
    for R in F
        q = N ÷ (R * m)
        if ping
            push!(exs, :(_stockham_stage!(buf1, off1, buf0, off0, nlines, tw, Val($STRIDE), Val($N), Val($m), Val($q), Val($R), Val($SIGN))))
        else
            push!(exs, :(_stockham_stage!(buf0, off0, buf1, off1, nlines, tw, Val($STRIDE), Val($N), Val($m), Val($q), Val($R), Val($SIGN))))
        end
        m *= R
        ping = !ping
    end
    push!(exs, :(return Val($ping)))
    return Expr(:block, Expr(:meta, :inline), exs...)
end

@inline _grid_view(grid_flat::CuArray{T,1}, ::Val{true}) where {T<:AbstractFloat} = reinterpret(Complex{T}, grid_flat)
@inline _grid_view(grid_flat, ::Val{true}) = grid_flat
@inline _grid_view(grid_flat, ::Val{false}) = grid_flat

# Kernel 1: R2C along X + C2C along Y for z-slices (blocks = K3 * B)
function _compact_fft_xy_fwd_kernel!(spec::CuDeviceVector{Complex{T}}, grid::CuDeviceVector{GT},
                                     tw_x::CuDeviceVector{Complex{T}}, tw_x_rc::CuDeviceVector{Complex{T}},
                                     tw_y::CuDeviceVector{Complex{T}},
                                     ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{K3V}, ::Val{BATCHX}) where {T,GT,EVENX,FX,FY,K3V,BATCHX}
    vK1, vK1h, vK1f, vK2, vsx, vsy, vbuf, vbx = _xy_layout(Val(EVENX), Val(FX), Val(FY), Val(BATCHX))
    _xy_fwd_body!(spec, grid, tw_x, tw_x_rc, tw_y, vK1, vK1h, vK1f, vK2, vsx, vsy, vbuf, vbx,
                  Val(EVENX), Val(FX), Val(FY), Val(K3V), Val(BATCHX))
    return nothing
end

@inline function _xy_fwd_body!(spec::CuDeviceVector{Complex{T}}, grid::CuDeviceVector{GT},
                               tw_x, tw_x_rc, tw_y,
                               ::Val{K1V}, ::Val{K1hV}, ::Val{K1fV}, ::Val{K2V},
                               ::Val{SXV}, ::Val{SYV}, ::Val{BUFV}, ::Val{BXV},
                               ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{K3V}, ::Val{BATCHX}) where {T,GT,K1V,K1hV,K1fV,K2V,SXV,SYV,BUFV,BXV,EVENX,FX,FY,K3V,BATCHX}
    buf0 = @inbounds CuDynamicSharedArray(Complex{T}, BUFV, 0)
    buf1 = @inbounds CuDynamicSharedArray(Complex{T}, BUFV, BUFV * sizeof(Complex{T}))
    K1 = Int32(K1V); K1h = Int32(K1hV); K1_fft = Int32(K1fV); K2 = Int32(K2V); K3 = Int32(K3V)
    sx = Int32(SXV); sy = Int32(SYV)
    bid = blockIdx().x - Int32(1)
    ch = bid ÷ K3
    z = bid - ch * K3
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    g_base = (ch * K3 + z) * K2 * K1
    g_base_c = (ch * K3 + z) * K2 * K1_fft
    total_out = K1h * K2

    if !BATCHX
        total_in = K1_fft * K2
        idx = tid
        @inbounds while idx < total_in
            y = idx ÷ K1_fft
            x = idx - y * K1_fft
            if EVENX && GT === Complex{T}
                buf0[y * sx + x + Int32(1)] = grid[g_base_c + idx + Int32(1)]
            elseif EVENX
                p = g_base + y * K1 + Int32(2) * x + Int32(1)
                buf0[y * sx + x + Int32(1)] = Complex{T}(grid[p], grid[p + Int32(1)])
            else
                buf0[y * sx + x + Int32(1)] = Complex{T}(grid[g_base + idx + Int32(1)], zero(T))
            end
            idx += nthreads
        end
        sync_threads()
        res_x = _stockham_run!(buf0, Int32(0), buf1, Int32(0), K2, tw_x, Val(SXV), Val(K1fV), Val(FX), Val(-1), Val(true))
        if res_x === Val(true)
            idx = tid
            @inbounds while idx < total_out
                y = idx ÷ K1h
                kx = idx - y * K1h
                if EVENX
                    if kx == Int32(0)
                        z0 = buf0[y * sx + Int32(1)]
                        v = Complex{T}(real(z0) + imag(z0), zero(T))
                    elseif kx == K1_fft
                        z0 = buf0[y * sx + Int32(1)]
                        v = Complex{T}(real(z0) - imag(z0), zero(T))
                    else
                        zk = buf0[y * sx + kx + Int32(1)]
                        zc = conj(buf0[y * sx + (K1_fft - kx) + Int32(1)])
                        ze = T(0.5) * (zk + zc)
                        zo = Complex{T}(T(0.5) * (imag(zk) - imag(zc)), T(-0.5) * (real(zk) - real(zc)))
                        v = ze + tw_x_rc[kx + Int32(1)] * zo
                    end
                else
                    v = buf0[y * sx + kx + Int32(1)]
                end
                buf1[kx * sy + y + Int32(1)] = v
                idx += nthreads
            end
            sync_threads()
            res_y = _stockham_run!(buf0, Int32(0), buf1, Int32(0), K1h, tw_y, Val(SYV), Val(K2V), Val(FY), Val(-1), Val(false))
        else
            idx = tid
            @inbounds while idx < total_out
                y = idx ÷ K1h
                kx = idx - y * K1h
                if EVENX
                    if kx == Int32(0)
                        z0 = buf1[y * sx + Int32(1)]
                        v = Complex{T}(real(z0) + imag(z0), zero(T))
                    elseif kx == K1_fft
                        z0 = buf1[y * sx + Int32(1)]
                        v = Complex{T}(real(z0) - imag(z0), zero(T))
                    else
                        zk = buf1[y * sx + kx + Int32(1)]
                        zc = conj(buf1[y * sx + (K1_fft - kx) + Int32(1)])
                        ze = T(0.5) * (zk + zc)
                        zo = Complex{T}(T(0.5) * (imag(zk) - imag(zc)), T(-0.5) * (real(zk) - real(zc)))
                        v = ze + tw_x_rc[kx + Int32(1)] * zo
                    end
                else
                    v = buf1[y * sx + kx + Int32(1)]
                end
                buf0[kx * sy + y + Int32(1)] = v
                idx += nthreads
            end
            sync_threads()
            res_y = _stockham_run!(buf0, Int32(0), buf1, Int32(0), K1h, tw_y, Val(SYV), Val(K2V), Val(FY), Val(-1), Val(true))
        end
    else
        bx = Int32(BXV)
        xoff1 = bx * sx
        y0 = Int32(0)
        while y0 < K2
            nb = min(bx, K2 - y0)
            total_b = nb * K1_fft
            idx = tid
            @inbounds while idx < total_b
                dy = idx ÷ K1_fft
                x = idx - dy * K1_fft
                buf1[dy * sx + x + Int32(1)] = Complex{T}(grid[g_base + (y0 + dy) * K1 + x + Int32(1)], zero(T))
                idx += nthreads
            end
            sync_threads()
            res_x = _stockham_run!(buf1, Int32(0), buf1, xoff1, nb, tw_x, Val(SXV), Val(K1fV), Val(FX), Val(-1), Val(true))
            xsrc = res_x === Val(true) ? Int32(0) : xoff1
            total_bo = nb * K1h
            idx = tid
            @inbounds while idx < total_bo
                dy = idx ÷ K1h
                kx = idx - dy * K1h
                buf0[kx * sy + (y0 + dy) + Int32(1)] = buf1[xsrc + dy * sx + kx + Int32(1)]
                idx += nthreads
            end
            sync_threads()
            y0 += bx
        end
        res_y = _stockham_run!(buf0, Int32(0), buf1, Int32(0), K1h, tw_y, Val(SYV), Val(K2V), Val(FY), Val(-1), Val(true))
    end

    s_base = (ch * K3 + z) * K2 * K1h
    idx = tid
    if res_y === Val(true)
        @inbounds while idx < total_out
            y = idx ÷ K1h
            kx = idx - y * K1h
            spec[s_base + idx + Int32(1)] = buf0[kx * sy + y + Int32(1)]
            idx += nthreads
        end
    else
        @inbounds while idx < total_out
            y = idx ÷ K1h
            kx = idx - y * K1h
            spec[s_base + idx + Int32(1)] = buf1[kx * sy + y + Int32(1)]
            idx += nthreads
        end
    end
    return nothing
end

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

# Kernel 2: Forward Z FFT + fused G/Vc spectral solve + Backward Z IFFT (blocks = K2 * ZSPLIT * B)
function _compact_fft_z_solve_bwd_kernel!(spec::CuDeviceVector{Complex{T}},
                                          Gq::CuDeviceVector{T}, Vcq::CuDeviceMatrix{T},
                                          Gd::CuDeviceVector{T}, Vcd::CuDeviceMatrix{T},
                                          acc::CuDeviceVector{Float64},
                                          tw_z::CuDeviceVector{Complex{T}},
                                          ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{FZ},
                                          ::Val{ZSPLIT}, ::Val{ENERGY}, ::Val{VIRIAL}, ::Val{DUAL}) where {T,EVENX,FX,FY,FZ,ZSPLIT,ENERGY,VIRIAL,DUAL}
    vK1, vK1h, vK2, vK3, vsz, vzc, vbuf = _z_layout(Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(ZSPLIT))
    _z_solve_body!(spec, Gq, Vcq, Gd, Vcd, acc, tw_z, vK1, vK1h, vK2, vK3, vsz, vzc, vbuf,
                   Val(FZ), Val(ZSPLIT), Val(ENERGY), Val(VIRIAL), Val(DUAL))
    return nothing
end

@inline function _z_solve_body!(spec::CuDeviceVector{Complex{T}},
                                Gq, Vcq, Gd, Vcd, acc, tw_z,
                                ::Val{K1V}, ::Val{K1hV}, ::Val{K2V}, ::Val{K3V},
                                ::Val{SZV}, ::Val{ZCV}, ::Val{BUFV},
                                ::Val{FZ}, ::Val{ZSPLIT}, ::Val{ENERGY}, ::Val{VIRIAL}, ::Val{DUAL}) where {T,K1V,K1hV,K2V,K3V,SZV,ZCV,BUFV,FZ,ZSPLIT,ENERGY,VIRIAL,DUAL}
    buf0 = @inbounds CuDynamicSharedArray(Complex{T}, BUFV, 0)
    buf1 = @inbounds CuDynamicSharedArray(Complex{T}, BUFV, BUFV * sizeof(Complex{T}))
    K1 = Int32(K1V); K1h = Int32(K1hV); K2 = Int32(K2V); K3 = Int32(K3V); sz = Int32(SZV)
    zc = Int32(ZCV)
    bid = blockIdx().x - Int32(1)
    y_chunks = K2 * Int32(ZSPLIT)
    ch = DUAL ? (bid ÷ y_chunks) : Int32(0)
    rem_b = DUAL ? (bid - ch * y_chunks) : bid
    if ZSPLIT == 1
        y = rem_b
        kx_start = Int32(0)
        chunk_len = K1h
    else
        y = rem_b ÷ Int32(ZSPLIT)
        cx = rem_b - y * Int32(ZSPLIT)
        kx_start = cx * zc
        chunk_len = min(zc, K1h - kx_start)
    end
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    ch_off = ch * K1h * K2 * K3
    # Iterate over zc*K3 with constant divisor zc (guards lx < chunk_len when ZSPLIT > 1 -> zero runtime div)
    total_pad = zc * K3

    idx = tid
    @inbounds while idx < total_pad
        z = idx ÷ zc
        lx = idx - z * zc
        if ZSPLIT == 1 || lx < chunk_len
            kx = kx_start + lx
            buf0[lx * sz + z + Int32(1)] = spec[ch_off + (z * K2 + y) * K1h + kx + Int32(1)]
        end
        idx += nthreads
    end
    sync_threads()

    res_f = _stockham_run!(buf0, Int32(0), buf1, Int32(0), chunk_len, tw_z, Val(SZV), Val(K3V), Val(FZ), Val(-1), Val(true))

    e = 0.0; v1 = 0.0; v2 = 0.0; v3 = 0.0; v4 = 0.0; v5 = 0.0; v6 = 0.0
    k1half = K1 ÷ Int32(2)
    even1 = iseven(K1)
    if res_f === Val(true)
        idx = tid
        @inbounds while idx < total_pad
            kz = idx ÷ zc
            lx = idx - kz * zc
            if ZSPLIT == 1 || lx < chunk_len
                kx = kx_start + lx
                m = (kz * K2 + y) * K1h + kx + Int32(1)
                p = lx * sz + kz + Int32(1)
                val = buf0[p]
                Gm = (DUAL && ch == Int32(1)) ? Gd[m] : Gq[m]
                if ENERGY
                    w = (kx == Int32(0)) | (even1 & (kx == k1half)) ? 0.5 : 1.0
                    a = w * Float64(abs2(val))
                    e += a * Float64(Gm)
                    if VIRIAL
                        if DUAL && ch == Int32(1)
                            v1 += a * Float64(Vcd[1, m]); v2 += a * Float64(Vcd[2, m]); v3 += a * Float64(Vcd[3, m])
                            v4 += a * Float64(Vcd[4, m]); v5 += a * Float64(Vcd[5, m]); v6 += a * Float64(Vcd[6, m])
                        else
                            v1 += a * Float64(Vcq[1, m]); v2 += a * Float64(Vcq[2, m]); v3 += a * Float64(Vcq[3, m])
                            v4 += a * Float64(Vcq[4, m]); v5 += a * Float64(Vcq[5, m]); v6 += a * Float64(Vcq[6, m])
                        end
                    end
                end
                buf0[p] = val * Gm
            end
            idx += nthreads
        end
        sync_threads()
        res_b = _stockham_run!(buf0, Int32(0), buf1, Int32(0), chunk_len, tw_z, Val(SZV), Val(K3V), Val(FZ), Val(1), Val(true))
    else
        idx = tid
        @inbounds while idx < total_pad
            kz = idx ÷ zc
            lx = idx - kz * zc
            if ZSPLIT == 1 || lx < chunk_len
                kx = kx_start + lx
                m = (kz * K2 + y) * K1h + kx + Int32(1)
                p = lx * sz + kz + Int32(1)
                val = buf1[p]
                Gm = (DUAL && ch == Int32(1)) ? Gd[m] : Gq[m]
                if ENERGY
                    w = (kx == Int32(0)) | (even1 & (kx == k1half)) ? 0.5 : 1.0
                    a = w * Float64(abs2(val))
                    e += a * Float64(Gm)
                    if VIRIAL
                        if DUAL && ch == Int32(1)
                            v1 += a * Float64(Vcd[1, m]); v2 += a * Float64(Vcd[2, m]); v3 += a * Float64(Vcd[3, m])
                            v4 += a * Float64(Vcd[4, m]); v5 += a * Float64(Vcd[5, m]); v6 += a * Float64(Vcd[6, m])
                        else
                            v1 += a * Float64(Vcq[1, m]); v2 += a * Float64(Vcq[2, m]); v3 += a * Float64(Vcq[3, m])
                            v4 += a * Float64(Vcq[4, m]); v5 += a * Float64(Vcq[5, m]); v6 += a * Float64(Vcq[6, m])
                        end
                    end
                end
                buf1[p] = val * Gm
            end
            idx += nthreads
        end
        sync_threads()
        res_b = _stockham_run!(buf0, Int32(0), buf1, Int32(0), chunk_len, tw_z, Val(SZV), Val(K3V), Val(FZ), Val(1), Val(false))
    end

    idx = tid
    if res_b === Val(true)
        @inbounds while idx < total_pad
            z = idx ÷ zc
            lx = idx - z * zc
            if ZSPLIT == 1 || lx < chunk_len
                kx = kx_start + lx
                spec[ch_off + (z * K2 + y) * K1h + kx + Int32(1)] = buf0[lx * sz + z + Int32(1)]
            end
            idx += nthreads
        end
    else
        @inbounds while idx < total_pad
            z = idx ÷ zc
            lx = idx - z * zc
            if ZSPLIT == 1 || lx < chunk_len
                kx = kx_start + lx
                spec[ch_off + (z * K2 + y) * K1h + kx + Int32(1)] = buf1[lx * sz + z + Int32(1)]
            end
            idx += nthreads
        end
    end
    if ENERGY
        if VIRIAL
            _block_accumulate7!(acc, (e, v1, v2, v3, v4, v5, v6))
        else
            _block_accumulate1!(acc, e)
        end
    end
    return nothing
end

# Kernel 3: Backward Y C2C + Backward X C2R for z-slices (blocks = K3 * B)
function _compact_fft_xy_bwd_kernel!(grid::CuDeviceVector{GT}, spec::CuDeviceVector{Complex{T}},
                                     tw_x::CuDeviceVector{Complex{T}}, tw_x_rc::CuDeviceVector{Complex{T}},
                                     tw_y::CuDeviceVector{Complex{T}},
                                     ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{K3V}, ::Val{BATCHX}) where {T,GT,EVENX,FX,FY,K3V,BATCHX}
    vK1, vK1h, vK1f, vK2, vsx, vsy, vbuf, vbx = _xy_layout(Val(EVENX), Val(FX), Val(FY), Val(BATCHX))
    _xy_bwd_body!(grid, spec, tw_x, tw_x_rc, tw_y, vK1, vK1h, vK1f, vK2, vsx, vsy, vbuf, vbx,
                  Val(EVENX), Val(FX), Val(FY), Val(K3V), Val(BATCHX))
    return nothing
end

@inline function _xy_bwd_body!(grid::CuDeviceVector{GT}, spec::CuDeviceVector{Complex{T}},
                               tw_x, tw_x_rc, tw_y,
                               ::Val{K1V}, ::Val{K1hV}, ::Val{K1fV}, ::Val{K2V},
                               ::Val{SXV}, ::Val{SYV}, ::Val{BUFV}, ::Val{BXV},
                               ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{K3V}, ::Val{BATCHX}) where {T,GT,K1V,K1hV,K1fV,K2V,SXV,SYV,BUFV,BXV,EVENX,FX,FY,K3V,BATCHX}
    buf0 = @inbounds CuDynamicSharedArray(Complex{T}, BUFV, 0)
    buf1 = @inbounds CuDynamicSharedArray(Complex{T}, BUFV, BUFV * sizeof(Complex{T}))
    K1 = Int32(K1V); K1h = Int32(K1hV); K1_fft = Int32(K1fV); K2 = Int32(K2V); K3 = Int32(K3V)
    sx = Int32(SXV); sy = Int32(SYV)
    bid = blockIdx().x - Int32(1)
    ch = bid ÷ K3
    z = bid - ch * K3
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    s_base = (ch * K3 + z) * K2 * K1h
    g_base = (ch * K3 + z) * K2 * K1
    g_base_c = (ch * K3 + z) * K2 * K1_fft

    total_in = K1h * K2
    idx = tid
    @inbounds while idx < total_in
        y = idx ÷ K1h
        kx = idx - y * K1h
        buf0[kx * sy + y + Int32(1)] = spec[s_base + idx + Int32(1)]
        idx += nthreads
    end
    sync_threads()

    res_y = _stockham_run!(buf0, Int32(0), buf1, Int32(0), K1h, tw_y, Val(SYV), Val(K2V), Val(FY), Val(1), Val(true))

    if !BATCHX
        total_x = K1_fft * K2
        if res_y === Val(true)
            idx = tid
            @inbounds while idx < total_x
                y = idx ÷ K1_fft
                x = idx - y * K1_fft
                if EVENX
                    if x == Int32(0)
                        r0 = real(buf0[y + Int32(1)])
                        rH = real(buf0[K1_fft * sy + y + Int32(1)])
                        buf1[y * sx + Int32(1)] = Complex{T}(r0 + rH, r0 - rH)
                    else
                        Xk = buf0[x * sy + y + Int32(1)]
                        Xc = conj(buf0[(K1_fft - x) * sy + y + Int32(1)])
                        Xe = Xk + Xc
                        Xo = (Xk - Xc) * conj(tw_x_rc[x + Int32(1)])
                        buf1[y * sx + x + Int32(1)] = Complex{T}(real(Xe) - imag(Xo), imag(Xe) + real(Xo))
                    end
                else
                    buf1[y * sx + x + Int32(1)] = x < K1h ? buf0[x * sy + y + Int32(1)] : conj(buf0[(K1 - x) * sy + y + Int32(1)])
                end
                idx += nthreads
            end
            sync_threads()
            res_x = _stockham_run!(buf0, Int32(0), buf1, Int32(0), K2, tw_x, Val(SXV), Val(K1fV), Val(FX), Val(1), Val(false))
        else
            idx = tid
            @inbounds while idx < total_x
                y = idx ÷ K1_fft
                x = idx - y * K1_fft
                if EVENX
                    if x == Int32(0)
                        r0 = real(buf1[y + Int32(1)])
                        rH = real(buf1[K1_fft * sy + y + Int32(1)])
                        buf0[y * sx + Int32(1)] = Complex{T}(r0 + rH, r0 - rH)
                    else
                        Xk = buf1[x * sy + y + Int32(1)]
                        Xc = conj(buf1[(K1_fft - x) * sy + y + Int32(1)])
                        Xe = Xk + Xc
                        Xo = (Xk - Xc) * conj(tw_x_rc[x + Int32(1)])
                        buf0[y * sx + x + Int32(1)] = Complex{T}(real(Xe) - imag(Xo), imag(Xe) + real(Xo))
                    end
                else
                    buf0[y * sx + x + Int32(1)] = x < K1h ? buf1[x * sy + y + Int32(1)] : conj(buf1[(K1 - x) * sy + y + Int32(1)])
                end
                idx += nthreads
            end
            sync_threads()
            res_x = _stockham_run!(buf0, Int32(0), buf1, Int32(0), K2, tw_x, Val(SXV), Val(K1fV), Val(FX), Val(1), Val(true))
        end

        idx = tid
        if res_x === Val(true)
            @inbounds while idx < total_x
                y = idx ÷ K1_fft
                x = idx - y * K1_fft
                v = buf0[y * sx + x + Int32(1)]
                if EVENX && GT === Complex{T}
                    grid[g_base_c + idx + Int32(1)] = v
                elseif EVENX
                    p = g_base + y * K1 + Int32(2) * x + Int32(1)
                    grid[p] = real(v); grid[p + Int32(1)] = imag(v)
                else
                    grid[g_base + idx + Int32(1)] = real(v)
                end
                idx += nthreads
            end
        else
            @inbounds while idx < total_x
                y = idx ÷ K1_fft
                x = idx - y * K1_fft
                v = buf1[y * sx + x + Int32(1)]
                if EVENX && GT === Complex{T}
                    grid[g_base_c + idx + Int32(1)] = v
                elseif EVENX
                    p = g_base + y * K1 + Int32(2) * x + Int32(1)
                    grid[p] = real(v); grid[p + Int32(1)] = imag(v)
                else
                    grid[g_base + idx + Int32(1)] = real(v)
                end
                idx += nthreads
            end
        end
    else
        bx = Int32(BXV)
        xoff1 = bx * sx
        ysrc = res_y === Val(true) ? buf0 : buf1
        xbuf = res_y === Val(true) ? buf1 : buf0
        y0 = Int32(0)
        while y0 < K2
            nb = min(bx, K2 - y0)
            total_b = nb * K1_fft
            idx = tid
            @inbounds while idx < total_b
                dy = idx ÷ K1_fft
                x = idx - dy * K1_fft
                y = y0 + dy
                xbuf[dy * sx + x + Int32(1)] = x < K1h ? ysrc[x * sy + y + Int32(1)] : conj(ysrc[(K1 - x) * sy + y + Int32(1)])
                idx += nthreads
            end
            sync_threads()
            res_x = _stockham_run!(xbuf, Int32(0), xbuf, xoff1, nb, tw_x, Val(SXV), Val(K1fV), Val(FX), Val(1), Val(true))
            xres = res_x === Val(true) ? Int32(0) : xoff1
            idx = tid
            @inbounds while idx < total_b
                dy = idx ÷ K1_fft
                x = idx - dy * K1_fft
                grid[g_base + (y0 + dy) * K1 + x + Int32(1)] = real(xbuf[xres + dy * sx + x + Int32(1)])
                idx += nthreads
            end
            sync_threads()
            y0 += bx
        end
    end
    return nothing
end

const _COMPACT_FFT_CONFIGURED = Dict{UInt,Int}()

# Configure opt-in dynamic SMEM (> 48 KiB) and high-SMEM carveout once per compiled CuFunction.
@inline function _configure_compact_smem!(k, smem::Int)
    smem > 16_000 || return nothing
    key = UInt(k.fun.handle)
    prev = get(_COMPACT_FFT_CONFIGURED, key, 0)
    prev >= smem && return nothing
    if smem > _COMPACT_FFT_STD_BYTES
        CUDA.attributes(k.fun)[CUDA.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = smem
    end
    CUDA.attributes(k.fun)[CUDA.FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT] = 100
    _COMPACT_FFT_CONFIGURED[key] = smem
    return nothing
end

function _compact_fft_solve_single!(p::CompactSliceFFTPlan{T,EVENX,FX,FY,FZ,BATCHX,ZSPLIT}, grid_flat, spec_flat,
                                    G, Vc, acc, compute_energy::Bool;
                                    virial::Bool=compute_energy) where {T,EVENX,FX,FY,FZ,BATCHX,ZSPLIT}
    vK3 = _val_k3(Val(FZ))
    do_virial = compute_energy && virial
    gv = _grid_view(grid_flat, Val(EVENX))
    compute_energy && fill!(acc, 0.0)
    k1 = @cuda launch=false _compact_fft_xy_fwd_kernel!(
        spec_flat, gv, p.tw_x, p.tw_x_rc, p.tw_y,
        Val(EVENX), Val(FX), Val(FY), vK3, Val(BATCHX))
    _configure_compact_smem!(k1, p.smem_xy)
    k1(spec_flat, gv, p.tw_x, p.tw_x_rc, p.tw_y,
       Val(EVENX), Val(FX), Val(FY), vK3, Val(BATCHX);
       threads=p.threads_xy, blocks=Int(p.K3), shmem=p.smem_xy)

    k2 = @cuda launch=false _compact_fft_z_solve_bwd_kernel!(
        spec_flat, G, Vc, G, Vc, acc, p.tw_z,
        Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(ZSPLIT), Val(compute_energy), Val(do_virial), Val(false))
    _configure_compact_smem!(k2, p.smem_z)
    k2(spec_flat, G, Vc, G, Vc, acc, p.tw_z,
       Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(ZSPLIT), Val(compute_energy), Val(do_virial), Val(false);
       threads=p.threads_z, blocks=(Int(p.K2) * ZSPLIT), shmem=p.smem_z)

    k3 = @cuda launch=false _compact_fft_xy_bwd_kernel!(
        gv, spec_flat, p.tw_x, p.tw_x_rc, p.tw_y,
        Val(EVENX), Val(FX), Val(FY), vK3, Val(BATCHX))
    _configure_compact_smem!(k3, p.smem_xy)
    k3(gv, spec_flat, p.tw_x, p.tw_x_rc, p.tw_y,
       Val(EVENX), Val(FX), Val(FY), vK3, Val(BATCHX);
       threads=p.threads_xy, blocks=Int(p.K3), shmem=p.smem_xy)
    return nothing
end

function _compact_fft_solve_dual!(p::CompactSliceFFTPlan{T,EVENX,FX,FY,FZ,BATCHX,ZSPLIT}, grid2_flat, spec2_flat,
                                  Gq, Vcq, Gd, Vcd, acc, compute_energy::Bool;
                                  virial::Bool=compute_energy) where {T,EVENX,FX,FY,FZ,BATCHX,ZSPLIT}
    vK3 = _val_k3(Val(FZ))
    do_virial = compute_energy && virial
    gv = _grid_view(grid2_flat, Val(EVENX))
    compute_energy && fill!(acc, 0.0)
    k1 = @cuda launch=false _compact_fft_xy_fwd_kernel!(
        spec2_flat, gv, p.tw_x, p.tw_x_rc, p.tw_y,
        Val(EVENX), Val(FX), Val(FY), vK3, Val(BATCHX))
    _configure_compact_smem!(k1, p.smem_xy)
    k1(spec2_flat, gv, p.tw_x, p.tw_x_rc, p.tw_y,
       Val(EVENX), Val(FX), Val(FY), vK3, Val(BATCHX);
       threads=p.threads_xy, blocks=(Int(p.K3) * 2), shmem=p.smem_xy)

    k2 = @cuda launch=false _compact_fft_z_solve_bwd_kernel!(
        spec2_flat, Gq, Vcq, Gd, Vcd, acc, p.tw_z,
        Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(ZSPLIT), Val(compute_energy), Val(do_virial), Val(true))
    _configure_compact_smem!(k2, p.smem_z)
    k2(spec2_flat, Gq, Vcq, Gd, Vcd, acc, p.tw_z,
       Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(ZSPLIT), Val(compute_energy), Val(do_virial), Val(true);
       threads=p.threads_z, blocks=(Int(p.K2) * ZSPLIT * 2), shmem=p.smem_z)

    k3 = @cuda launch=false _compact_fft_xy_bwd_kernel!(
        gv, spec2_flat, p.tw_x, p.tw_x_rc, p.tw_y,
        Val(EVENX), Val(FX), Val(FY), vK3, Val(BATCHX))
    _configure_compact_smem!(k3, p.smem_xy)
    k3(gv, spec2_flat, p.tw_x, p.tw_x_rc, p.tw_y,
       Val(EVENX), Val(FX), Val(FY), vK3, Val(BATCHX);
       threads=p.threads_xy, blocks=(Int(p.K3) * 2), shmem=p.smem_xy)
    return nothing
end

# ==============================================================================
#   1D-Pencil 3-Axis Compact FFT Tier (64 < K <= 128, or SMEM fallback)
# ==============================================================================
# Five high-occupancy batched-pencil kernels using contiguous TX-wide tiles
# (TX = 16 for Float32, 8 for Float64 -> 128-byte coalesced global lines and
# zero SMEM bank conflicts across every Stockham radix). Y and Z fuse Stage 1
# directly from global memory and the final stage directly back to global memory;
# Z additionally fuses the spectral G/Vc multiply (+ energy/virial) into its
# final forward stage so the spectrum is read/written only once across Z.

@inline function _bf_eval(src, in0::Int32, istep::Int32, jq::Int32, tw, ::Val{2}, ::Val{M}, ::Val{SIGN}) where {M,SIGN}
    @inbounds begin
        a0 = src[in0]
        a1 = _apply_tw(src[in0 + istep], tw, jq + Int32(1), Val(M), Val(SIGN))
        return _butterfly2(a0, a1)
    end
end

@inline function _bf_eval(src, in0::Int32, istep::Int32, jq::Int32, tw, ::Val{3}, ::Val{M}, ::Val{SIGN}) where {M,SIGN}
    @inbounds begin
        a0 = src[in0]
        a1 = _apply_tw(src[in0 + istep], tw, jq + Int32(1), Val(M), Val(SIGN))
        a2 = _apply_tw(src[in0 + Int32(2) * istep], tw, Int32(2) * jq + Int32(1), Val(M), Val(SIGN))
        return _butterfly3(a0, a1, a2, Val(SIGN))
    end
end

@inline function _bf_eval(src, in0::Int32, istep::Int32, jq::Int32, tw, ::Val{4}, ::Val{M}, ::Val{SIGN}) where {M,SIGN}
    @inbounds begin
        a0 = src[in0]
        a1 = _apply_tw(src[in0 + istep], tw, jq + Int32(1), Val(M), Val(SIGN))
        a2 = _apply_tw(src[in0 + Int32(2) * istep], tw, Int32(2) * jq + Int32(1), Val(M), Val(SIGN))
        a3 = _apply_tw(src[in0 + Int32(3) * istep], tw, Int32(3) * jq + Int32(1), Val(M), Val(SIGN))
        return _butterfly4(a0, a1, a2, a3, Val(SIGN))
    end
end

@inline function _bf_eval(src, in0::Int32, istep::Int32, jq::Int32, tw, ::Val{5}, ::Val{M}, ::Val{SIGN}) where {M,SIGN}
    @inbounds begin
        a0 = src[in0]
        a1 = _apply_tw(src[in0 + istep], tw, jq + Int32(1), Val(M), Val(SIGN))
        a2 = _apply_tw(src[in0 + Int32(2) * istep], tw, Int32(2) * jq + Int32(1), Val(M), Val(SIGN))
        a3 = _apply_tw(src[in0 + Int32(3) * istep], tw, Int32(3) * jq + Int32(1), Val(M), Val(SIGN))
        a4 = _apply_tw(src[in0 + Int32(4) * istep], tw, Int32(4) * jq + Int32(1), Val(M), Val(SIGN))
        return _butterfly5(a0, a1, a2, a3, a4, Val(SIGN))
    end
end

@inline function _bf_eval(src, in0::Int32, istep::Int32, jq::Int32, tw, ::Val{6}, ::Val{M}, ::Val{SIGN}) where {M,SIGN}
    @inbounds begin
        a0 = src[in0]
        a1 = _apply_tw(src[in0 + istep], tw, jq + Int32(1), Val(M), Val(SIGN))
        a2 = _apply_tw(src[in0 + Int32(2) * istep], tw, Int32(2) * jq + Int32(1), Val(M), Val(SIGN))
        a3 = _apply_tw(src[in0 + Int32(3) * istep], tw, Int32(3) * jq + Int32(1), Val(M), Val(SIGN))
        a4 = _apply_tw(src[in0 + Int32(4) * istep], tw, Int32(4) * jq + Int32(1), Val(M), Val(SIGN))
        a5 = _apply_tw(src[in0 + Int32(5) * istep], tw, Int32(5) * jq + Int32(1), Val(M), Val(SIGN))
        return _butterfly6(a0, a1, a2, a3, a4, a5, Val(SIGN))
    end
end

@inline function _bf_eval(src, in0::Int32, istep::Int32, jq::Int32, tw, ::Val{7}, ::Val{M}, ::Val{SIGN}) where {M,SIGN}
    @inbounds begin
        a0 = src[in0]
        a1 = _apply_tw(src[in0 + istep], tw, jq + Int32(1), Val(M), Val(SIGN))
        a2 = _apply_tw(src[in0 + Int32(2) * istep], tw, Int32(2) * jq + Int32(1), Val(M), Val(SIGN))
        a3 = _apply_tw(src[in0 + Int32(3) * istep], tw, Int32(3) * jq + Int32(1), Val(M), Val(SIGN))
        a4 = _apply_tw(src[in0 + Int32(4) * istep], tw, Int32(4) * jq + Int32(1), Val(M), Val(SIGN))
        a5 = _apply_tw(src[in0 + Int32(5) * istep], tw, Int32(5) * jq + Int32(1), Val(M), Val(SIGN))
        a6 = _apply_tw(src[in0 + Int32(6) * istep], tw, Int32(6) * jq + Int32(1), Val(M), Val(SIGN))
        return _butterfly7(a0, a1, a2, a3, a4, a5, a6, Val(SIGN))
    end
end

@inline function _bf_eval(src, in0::Int32, istep::Int32, jq::Int32, tw, ::Val{8}, ::Val{M}, ::Val{SIGN}) where {M,SIGN}
    @inbounds begin
        a0 = src[in0]
        a1 = _apply_tw(src[in0 + istep], tw, jq + Int32(1), Val(M), Val(SIGN))
        a2 = _apply_tw(src[in0 + Int32(2) * istep], tw, Int32(2) * jq + Int32(1), Val(M), Val(SIGN))
        a3 = _apply_tw(src[in0 + Int32(3) * istep], tw, Int32(3) * jq + Int32(1), Val(M), Val(SIGN))
        a4 = _apply_tw(src[in0 + Int32(4) * istep], tw, Int32(4) * jq + Int32(1), Val(M), Val(SIGN))
        a5 = _apply_tw(src[in0 + Int32(5) * istep], tw, Int32(5) * jq + Int32(1), Val(M), Val(SIGN))
        a6 = _apply_tw(src[in0 + Int32(6) * istep], tw, Int32(6) * jq + Int32(1), Val(M), Val(SIGN))
        a7 = _apply_tw(src[in0 + Int32(7) * istep], tw, Int32(7) * jq + Int32(1), Val(M), Val(SIGN))
        return _butterfly8(a0, a1, a2, a3, a4, a5, a6, a7, Val(SIGN))
    end
end

@inline function _bf_eval(src, in0::Int32, istep::Int32, jq::Int32, tw, ::Val{9}, ::Val{M}, ::Val{SIGN}) where {M,SIGN}
    @inbounds begin
        a0 = src[in0]
        a1 = _apply_tw(src[in0 + istep], tw, jq + Int32(1), Val(M), Val(SIGN))
        a2 = _apply_tw(src[in0 + Int32(2) * istep], tw, Int32(2) * jq + Int32(1), Val(M), Val(SIGN))
        a3 = _apply_tw(src[in0 + Int32(3) * istep], tw, Int32(3) * jq + Int32(1), Val(M), Val(SIGN))
        a4 = _apply_tw(src[in0 + Int32(4) * istep], tw, Int32(4) * jq + Int32(1), Val(M), Val(SIGN))
        a5 = _apply_tw(src[in0 + Int32(5) * istep], tw, Int32(5) * jq + Int32(1), Val(M), Val(SIGN))
        a6 = _apply_tw(src[in0 + Int32(6) * istep], tw, Int32(6) * jq + Int32(1), Val(M), Val(SIGN))
        a7 = _apply_tw(src[in0 + Int32(7) * istep], tw, Int32(7) * jq + Int32(1), Val(M), Val(SIGN))
        a8 = _apply_tw(src[in0 + Int32(8) * istep], tw, Int32(8) * jq + Int32(1), Val(M), Val(SIGN))
        return _butterfly9(a0, a1, a2, a3, a4, a5, a6, a7, a8, Val(SIGN))
    end
end

@inline function _bf_eval(src, in0::Int32, istep::Int32, jq::Int32, tw, ::Val{10}, ::Val{M}, ::Val{SIGN}) where {M,SIGN}
    @inbounds begin
        a0 = src[in0]
        a1 = _apply_tw(src[in0 + istep], tw, jq + Int32(1), Val(M), Val(SIGN))
        a2 = _apply_tw(src[in0 + Int32(2) * istep], tw, Int32(2) * jq + Int32(1), Val(M), Val(SIGN))
        a3 = _apply_tw(src[in0 + Int32(3) * istep], tw, Int32(3) * jq + Int32(1), Val(M), Val(SIGN))
        a4 = _apply_tw(src[in0 + Int32(4) * istep], tw, Int32(4) * jq + Int32(1), Val(M), Val(SIGN))
        a5 = _apply_tw(src[in0 + Int32(5) * istep], tw, Int32(5) * jq + Int32(1), Val(M), Val(SIGN))
        a6 = _apply_tw(src[in0 + Int32(6) * istep], tw, Int32(6) * jq + Int32(1), Val(M), Val(SIGN))
        a7 = _apply_tw(src[in0 + Int32(7) * istep], tw, Int32(7) * jq + Int32(1), Val(M), Val(SIGN))
        a8 = _apply_tw(src[in0 + Int32(8) * istep], tw, Int32(8) * jq + Int32(1), Val(M), Val(SIGN))
        a9 = _apply_tw(src[in0 + Int32(9) * istep], tw, Int32(9) * jq + Int32(1), Val(M), Val(SIGN))
        return _butterfly10(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, Val(SIGN))
    end
end

@inline _butterfly_tuple(a::NTuple{2,Complex{T}}, ::Val{SIGN}) where {T,SIGN} = _butterfly2(a[1], a[2])
@inline _butterfly_tuple(a::NTuple{3,Complex{T}}, ::Val{SIGN}) where {T,SIGN} = _butterfly3(a[1], a[2], a[3], Val(SIGN))
@inline _butterfly_tuple(a::NTuple{4,Complex{T}}, ::Val{SIGN}) where {T,SIGN} = _butterfly4(a[1], a[2], a[3], a[4], Val(SIGN))
@inline _butterfly_tuple(a::NTuple{5,Complex{T}}, ::Val{SIGN}) where {T,SIGN} = _butterfly5(a[1], a[2], a[3], a[4], a[5], Val(SIGN))
@inline _butterfly_tuple(a::NTuple{6,Complex{T}}, ::Val{SIGN}) where {T,SIGN} = _butterfly6(a[1], a[2], a[3], a[4], a[5], a[6], Val(SIGN))
@inline _butterfly_tuple(a::NTuple{7,Complex{T}}, ::Val{SIGN}) where {T,SIGN} = _butterfly7(a[1], a[2], a[3], a[4], a[5], a[6], a[7], Val(SIGN))
@inline _butterfly_tuple(a::NTuple{8,Complex{T}}, ::Val{SIGN}) where {T,SIGN} = _butterfly8(a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], Val(SIGN))
@inline _butterfly_tuple(a::NTuple{9,Complex{T}}, ::Val{SIGN}) where {T,SIGN} = _butterfly9(a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], Val(SIGN))
@inline _butterfly_tuple(a::NTuple{10,Complex{T}}, ::Val{SIGN}) where {T,SIGN} = _butterfly10(a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], Val(SIGN))

@generated function _store_tuple!(dst, out0::Int32, ostep::Int32, y::NTuple{R,Complex{T}}) where {R,T}
    ex = Expr(:block, Expr(:meta, :inline))
    for r in 0:(R - 1)
        push!(ex.args, :(@inbounds dst[out0 + Int32($r) * ostep] = y[$(r + 1)]))
    end
    push!(ex.args, :(return nothing))
    return ex
end

@generated function _solve_store_tuple!(dst, out0::Int32, ostep::Int32,
                                        y::NTuple{R,Complex{T}},
                                        m0::Int32, mstep::Int32,
                                        Gq, Vcq, Gd, Vcd, ch::Int32, w::Float64,
                                        e::Float64, v1::Float64, v2::Float64, v3::Float64,
                                        v4::Float64, v5::Float64, v6::Float64,
                                        ::Val{ENERGY}, ::Val{VIRIAL}, ::Val{DUAL}) where {R,T,ENERGY,VIRIAL,DUAL}
    ex = Expr(:block, Expr(:meta, :inline))
    for r in 0:(R - 1)
        push!(ex.args, :(mr = m0 + Int32($r) * mstep))
        push!(ex.args, :(yr = y[$(r + 1)]))
        if DUAL
            push!(ex.args, :(Gm = @inbounds (ch == Int32(1) ? Gd[mr] : Gq[mr])))
        else
            push!(ex.args, :(Gm = @inbounds Gq[mr]))
        end
        if ENERGY
            push!(ex.args, :(a = w * Float64(abs2(yr))))
            push!(ex.args, :(e += a * Float64(Gm)))
            if VIRIAL
                if DUAL
                    push!(ex.args, :(@inbounds if ch == Int32(1)
                        v1 += a * Float64(Vcd[1, mr]); v2 += a * Float64(Vcd[2, mr]); v3 += a * Float64(Vcd[3, mr])
                        v4 += a * Float64(Vcd[4, mr]); v5 += a * Float64(Vcd[5, mr]); v6 += a * Float64(Vcd[6, mr])
                    else
                        v1 += a * Float64(Vcq[1, mr]); v2 += a * Float64(Vcq[2, mr]); v3 += a * Float64(Vcq[3, mr])
                        v4 += a * Float64(Vcq[4, mr]); v5 += a * Float64(Vcq[5, mr]); v6 += a * Float64(Vcq[6, mr])
                    end))
                else
                    push!(ex.args, :(@inbounds begin
                        v1 += a * Float64(Vcq[1, mr]); v2 += a * Float64(Vcq[2, mr]); v3 += a * Float64(Vcq[3, mr])
                        v4 += a * Float64(Vcq[4, mr]); v5 += a * Float64(Vcq[5, mr]); v6 += a * Float64(Vcq[6, mr])
                    end))
                end
            end
        end
        push!(ex.args, :(@inbounds dst[out0 + Int32($r) * ostep] = yr * Gm))
    end
    push!(ex.args, :(return e, v1, v2, v3, v4, v5, v6))
    return ex
end

@generated function _solve_tuple_reg(y::NTuple{R,Complex{T}}, m0::Int32, mstep::Int32,
                                     Gq, Vcq, Gd, Vcd, ch::Int32, w::Float64,
                                     e::Float64, v1::Float64, v2::Float64, v3::Float64,
                                     v4::Float64, v5::Float64, v6::Float64,
                                     ::Val{ENERGY}, ::Val{VIRIAL}, ::Val{DUAL}) where {R,T,ENERGY,VIRIAL,DUAL}
    ex = Expr(:block, Expr(:meta, :inline))
    outs = Symbol[]
    for r in 0:(R - 1)
        sym = Symbol(:ys_, r)
        push!(outs, sym)
        push!(ex.args, :(mr = m0 + Int32($r) * mstep))
        push!(ex.args, :(yr = y[$(r + 1)]))
        if DUAL
            push!(ex.args, :(Gm = @inbounds (ch == Int32(1) ? Gd[mr] : Gq[mr])))
        else
            push!(ex.args, :(Gm = @inbounds Gq[mr]))
        end
        if ENERGY
            push!(ex.args, :(a = w * Float64(abs2(yr))))
            push!(ex.args, :(e += a * Float64(Gm)))
            if VIRIAL
                if DUAL
                    push!(ex.args, :(@inbounds if ch == Int32(1)
                        v1 += a * Float64(Vcd[1, mr]); v2 += a * Float64(Vcd[2, mr]); v3 += a * Float64(Vcd[3, mr])
                        v4 += a * Float64(Vcd[4, mr]); v5 += a * Float64(Vcd[5, mr]); v6 += a * Float64(Vcd[6, mr])
                    else
                        v1 += a * Float64(Vcq[1, mr]); v2 += a * Float64(Vcq[2, mr]); v3 += a * Float64(Vcq[3, mr])
                        v4 += a * Float64(Vcq[4, mr]); v5 += a * Float64(Vcq[5, mr]); v6 += a * Float64(Vcq[6, mr])
                    end))
                else
                    push!(ex.args, :(@inbounds begin
                        v1 += a * Float64(Vcq[1, mr]); v2 += a * Float64(Vcq[2, mr]); v3 += a * Float64(Vcq[3, mr])
                        v4 += a * Float64(Vcq[4, mr]); v5 += a * Float64(Vcq[5, mr]); v6 += a * Float64(Vcq[6, mr])
                    end))
                end
            end
        end
        push!(ex.args, :($sym = yr * Gm))
    end
    push!(ex.args, :(return $(Expr(:tuple, outs...)), e, v1, v2, v3, v4, v5, v6))
    return ex
end

@generated function _pencil_dims(::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{FZ}, ::Val{TX}) where {EVENX,FX,FY,FZ,TX}
    k1f = prod(FX)
    k1 = EVENX ? 2 * k1f : k1f
    k1h = k1 ÷ 2 + 1
    k2 = prod(FY)
    k3 = prod(FZ)
    ntx = cld(k1h, TX)
    return :((Val($k1), Val($k1h), Val($k1f), Val($k2), Val($k3), Val($ntx)))
end

# Transposed-in-SMEM Stockham stage: buf[k * SP + lx + 1], lx fastest (0..TX-1).
@inline function _pencil_stockham_stage!(dst, src, active_lines::Int32, tw,
                                         ::Val{TX}, ::Val{SP}, ::Val{N},
                                         ::Val{M}, ::Val{Q}, ::Val{R}, ::Val{SIGN}) where {TX,SP,N,M,Q,R,SIGN}
    nbf = Int32(N ÷ R)
    total = Int32(TX) * nbf
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    mask_x = Int32(TX - 1)
    shift_x = Int32(trailing_zeros(TX))
    b = tid
    @inbounds while b < total
        lx = b & mask_x
        if lx < active_lines
            bf = b >> shift_x
            if M == 1
                l = bf
                j = Int32(0)
            elseif Q == 1
                l = Int32(0)
                j = bf
            else
                l = bf ÷ Int32(M)
                j = bf - l * Int32(M)
            end
            in0 = (j + Int32(M) * l) * Int32(SP) + lx + Int32(1)
            istep = Int32(M * Q * SP)
            out0 = (j + Int32(M * R) * l) * Int32(SP) + lx + Int32(1)
            ostep = Int32(M * SP)
            _bf_step!(dst, src, in0, istep, out0, ostep, j * Int32(Q), tw, Val(R), Val(M), Val(SIGN))
        end
        b += nthreads
    end
    sync_threads()
    return nothing
end

# Fused Stage 1 (M == 1, twiddle-free): coalesced global read -> SMEM write.
@inline function _pencil_stage_g2s!(dst, spec, g_base::Int32, g_stride::Int32, chunk_len::Int32, tw,
                                    ::Val{TX}, ::Val{SP}, ::Val{N}, ::Val{R}, ::Val{SIGN}) where {TX,SP,N,R,SIGN}
    nbf = Int32(N ÷ R)
    total = Int32(TX) * nbf
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    mask_x = Int32(TX - 1)
    shift_x = Int32(trailing_zeros(TX))
    istep = nbf * g_stride
    ostep = Int32(SP)
    b = tid
    @inbounds while b < total
        lx = b & mask_x
        if lx < chunk_len
            l = b >> shift_x
            in0 = g_base + l * g_stride + lx + Int32(1)
            out0 = (Int32(R) * l) * Int32(SP) + lx + Int32(1)
            _bf_step!(dst, spec, in0, istep, out0, ostep, Int32(0), tw, Val(R), Val(1), Val(SIGN))
        end
        b += nthreads
    end
    sync_threads()
    return nothing
end

# Fused final stage (Q == 1): SMEM read -> coalesced global write.
@inline function _pencil_stage_s2g!(spec, src, g_base::Int32, g_stride::Int32, chunk_len::Int32, tw,
                                    ::Val{TX}, ::Val{SP}, ::Val{N}, ::Val{R}, ::Val{SIGN}) where {TX,SP,N,R,SIGN}
    nbf = Int32(N ÷ R)
    total = Int32(TX) * nbf
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    mask_x = Int32(TX - 1)
    shift_x = Int32(trailing_zeros(TX))
    istep = Int32((N ÷ R) * SP)
    ostep = nbf * g_stride
    b = tid
    @inbounds while b < total
        lx = b & mask_x
        if lx < chunk_len
            j = b >> shift_x
            in0 = j * Int32(SP) + lx + Int32(1)
            out0 = g_base + j * g_stride + lx + Int32(1)
            _bf_step!(spec, src, in0, istep, out0, ostep, j, tw, Val(R), Val(N ÷ R), Val(SIGN))
        end
        b += nthreads
    end
    return nothing
end

# Single-stage (N == R <= 9) in-register global -> global butterfly.
@inline function _pencil_stage_g2g!(spec, g_base::Int32, g_stride::Int32, chunk_len::Int32, tw,
                                    ::Val{R}, ::Val{SIGN}) where {R,SIGN}
    tid = threadIdx().x - Int32(1)
    if tid < chunk_len
        in0 = g_base + tid + Int32(1)
        _bf_step!(spec, spec, in0, g_stride, in0, g_stride, Int32(0), tw, Val(R), Val(1), Val(SIGN))
    end
    return nothing
end

# Fused forward final Z stage (Q == 1) + G/Vc spectral solve -> SMEM write.
@inline function _pencil_stage_solve!(dst, src, m_base::Int32, g_stride::Int32,
                                      kx_start::Int32, chunk_len::Int32, k1half::Int32, even1::Bool,
                                      ch::Int32, Gq, Vcq, Gd, Vcd, tw,
                                      ::Val{TX}, ::Val{N}, ::Val{M}, ::Val{R},
                                      ::Val{ENERGY}, ::Val{VIRIAL}, ::Val{DUAL}) where {TX,N,M,R,ENERGY,VIRIAL,DUAL}
    nbf = Int32(M)
    total = Int32(TX) * nbf
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    mask_x = Int32(TX - 1)
    shift_x = Int32(trailing_zeros(TX))
    istep = Int32(M * TX)
    ostep = Int32(M * TX)
    mstep = nbf * g_stride
    e = 0.0; v1 = 0.0; v2 = 0.0; v3 = 0.0; v4 = 0.0; v5 = 0.0; v6 = 0.0
    b = tid
    @inbounds while b < total
        lx = b & mask_x
        if lx < chunk_len
            j = b >> shift_x
            in0 = j * Int32(TX) + lx + Int32(1)
            m0 = m_base + j * g_stride + lx + Int32(1)
            kx = kx_start + lx
            w = ENERGY ? ((kx == Int32(0)) | (even1 & (kx == k1half)) ? 0.5 : 1.0) : 0.0
            y = _bf_eval(src, in0, istep, j, tw, Val(R), Val(M), Val(-1))
            e, v1, v2, v3, v4, v5, v6 = _solve_store_tuple!(
                dst, in0, ostep, y, m0, mstep, Gq, Vcq, Gd, Vcd, ch, w,
                e, v1, v2, v3, v4, v5, v6, Val(ENERGY), Val(VIRIAL), Val(DUAL))
        end
        b += nthreads
    end
    sync_threads()
    return e, v1, v2, v3, v4, v5, v6
end

@generated function _pencil_stockham_smem_run!(buf0, buf1, active_lines::Int32, tw,
                                               ::Val{TX}, ::Val{SP}, ::Val{N}, ::Val{F}, ::Val{SIGN}) where {TX,SP,N,F,SIGN}
    exs = Expr[]
    m = 1
    ping = true
    for R in F
        q = N ÷ (R * m)
        if ping
            push!(exs, :(_pencil_stockham_stage!(buf1, buf0, active_lines, tw, Val($TX), Val($SP), Val($N), Val($m), Val($q), Val($R), Val($SIGN))))
        else
            push!(exs, :(_pencil_stockham_stage!(buf0, buf1, active_lines, tw, Val($TX), Val($SP), Val($N), Val($m), Val($q), Val($R), Val($SIGN))))
        end
        m *= R
        ping = !ping
    end
    push!(exs, :(return Val($ping)))
    return Expr(:block, Expr(:meta, :inline), exs...)
end

@generated function _pencil_y_run!(spec::CuDeviceVector{Complex{T}}, g_base::Int32, g_stride::Int32,
                                   chunk_len::Int32, tw,
                                   ::Val{TX}, ::Val{N}, ::Val{F}, ::Val{SIGN}) where {T,TX,N,F,SIGN}
    ns = length(F)
    exs = Expr[]
    if ns == 1
        R1 = F[1]
        push!(exs, :(_pencil_stage_g2g!(spec, g_base, g_stride, chunk_len, tw, Val($R1), Val($SIGN))))
    elseif ns == 2
        R1, R2 = F[1], F[2]
        bufsz = TX * N
        push!(exs, :(buf0 = @inbounds CuDynamicSharedArray(Complex{$T}, $bufsz, 0)))
        push!(exs, :(_pencil_stage_g2s!(buf0, spec, g_base, g_stride, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($R1), Val($SIGN))))
        push!(exs, :(_pencil_stage_s2g!(spec, buf0, g_base, g_stride, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($R2), Val($SIGN))))
    else
        bufsz = TX * N
        push!(exs, :(buf0 = @inbounds CuDynamicSharedArray(Complex{$T}, $bufsz, 0)))
        push!(exs, :(buf1 = @inbounds CuDynamicSharedArray(Complex{$T}, $bufsz, $(bufsz * sizeof(Complex{T})))))
        R1 = F[1]
        push!(exs, :(_pencil_stage_g2s!(buf0, spec, g_base, g_stride, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($R1), Val($SIGN))))
        m = R1
        ping = true
        for k in 2:(ns - 1)
            R = F[k]
            q = N ÷ (R * m)
            if ping
                push!(exs, :(_pencil_stockham_stage!(buf1, buf0, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($m), Val($q), Val($R), Val($SIGN))))
            else
                push!(exs, :(_pencil_stockham_stage!(buf0, buf1, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($m), Val($q), Val($R), Val($SIGN))))
            end
            m *= R
            ping = !ping
        end
        Rs = F[ns]
        src_sym = ping ? :buf0 : :buf1
        push!(exs, :(_pencil_stage_s2g!(spec, $src_sym, g_base, g_stride, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($Rs), Val($SIGN))))
    end
    push!(exs, :(return nothing))
    return Expr(:block, Expr(:meta, :inline), exs...)
end

@generated function _pencil_z_run!(spec::CuDeviceVector{Complex{T}}, g_base::Int32, m_base::Int32, g_stride::Int32,
                                   kx_start::Int32, chunk_len::Int32, k1half::Int32, even1::Bool, ch::Int32,
                                   Gq, Vcq, Gd, Vcd, acc, tw,
                                   ::Val{TX}, ::Val{N}, ::Val{F},
                                   ::Val{ENERGY}, ::Val{VIRIAL}, ::Val{DUAL}) where {T,TX,N,F,ENERGY,VIRIAL,DUAL}
    ns = length(F)
    exs = Expr[]
    if ns == 1
        R1 = F[1]
        push!(exs, :(e = 0.0; v1 = 0.0; v2 = 0.0; v3 = 0.0; v4 = 0.0; v5 = 0.0; v6 = 0.0))
        push!(exs, :(tid = threadIdx().x - Int32(1)))
        push!(exs, :(if tid < chunk_len
            kx = kx_start + tid
            w = $ENERGY ? ((kx == Int32(0)) | (even1 & (kx == k1half)) ? 0.5 : 1.0) : 0.0
            in0 = g_base + tid + Int32(1)
            m0 = m_base + tid + Int32(1)
            y = _bf_eval(spec, in0, g_stride, Int32(0), tw, Val($R1), Val(1), Val(-1))
            (ys, e, v1, v2, v3, v4, v5, v6) = _solve_tuple_reg(
                y, m0, g_stride, Gq, Vcq, Gd, Vcd, ch, w,
                e, v1, v2, v3, v4, v5, v6, Val($ENERGY), Val($VIRIAL), Val($DUAL))
            yb = _butterfly_tuple(ys, Val(1))
            _store_tuple!(spec, in0, g_stride, yb)
        end))
    else
        bufsz = TX * N
        push!(exs, :(buf0 = @inbounds CuDynamicSharedArray(Complex{$T}, $bufsz, 0)))
        push!(exs, :(buf1 = @inbounds CuDynamicSharedArray(Complex{$T}, $bufsz, $(bufsz * sizeof(Complex{T})))))
        # Forward stages 1 .. ns-1
        R1 = F[1]
        push!(exs, :(_pencil_stage_g2s!(buf0, spec, g_base, g_stride, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($R1), Val(-1))))
        m = R1
        ping = true
        for k in 2:(ns - 1)
            R = F[k]
            q = N ÷ (R * m)
            if ping
                push!(exs, :(_pencil_stockham_stage!(buf1, buf0, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($m), Val($q), Val($R), Val(-1))))
            else
                push!(exs, :(_pencil_stockham_stage!(buf0, buf1, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($m), Val($q), Val($R), Val(-1))))
            end
            m *= R
            ping = !ping
        end
        # Forward final stage + spectral solve:
        # Fuse into final forward butterfly when VIRIAL == false (zero spills, saves 1 sync);
        # when ENERGY && VIRIAL, run a clean flat SMEM solve pass so the 7 Float64
        # accumulators stay strictly in registers (zero local memory spills).
        Rs = F[ns]
        if ENERGY && VIRIAL
            if ping
                push!(exs, :(_pencil_stockham_stage!(buf1, buf0, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($m), Val(1), Val($Rs), Val(-1))))
            else
                push!(exs, :(_pencil_stockham_stage!(buf0, buf1, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($m), Val(1), Val($Rs), Val(-1))))
            end
            ping = !ping
            sbuf = ping ? :buf0 : :buf1
            mask_x_v = Int32(TX - 1)
            shift_x_v = Int32(trailing_zeros(TX))
            tot_z_v = Int32(TX * N)
            push!(exs, :(e = 0.0; v1 = 0.0; v2 = 0.0; v3 = 0.0; v4 = 0.0; v5 = 0.0; v6 = 0.0))
            push!(exs, :(tid_s = threadIdx().x - Int32(1); nthr_s = blockDim().x; idx_s = tid_s))
            if DUAL
                push!(exs, :(@inbounds while idx_s < $tot_z_v
                    lx = idx_s & $mask_x_v
                    if lx < chunk_len
                        kz = idx_s >> $shift_x_v
                        kx = kx_start + lx
                        m_idx = m_base + kz * g_stride + lx + Int32(1)
                        p_idx = idx_s + Int32(1)
                        val = $sbuf[p_idx]
                        Gm = ch == Int32(1) ? Gd[m_idx] : Gq[m_idx]
                        w = (kx == Int32(0)) | (even1 & (kx == k1half)) ? 0.5 : 1.0
                        a = w * Float64(abs2(val))
                        e += a * Float64(Gm)
                        if ch == Int32(1)
                            v1 += a * Float64(Vcd[1, m_idx]); v2 += a * Float64(Vcd[2, m_idx]); v3 += a * Float64(Vcd[3, m_idx])
                            v4 += a * Float64(Vcd[4, m_idx]); v5 += a * Float64(Vcd[5, m_idx]); v6 += a * Float64(Vcd[6, m_idx])
                        else
                            v1 += a * Float64(Vcq[1, m_idx]); v2 += a * Float64(Vcq[2, m_idx]); v3 += a * Float64(Vcq[3, m_idx])
                            v4 += a * Float64(Vcq[4, m_idx]); v5 += a * Float64(Vcq[5, m_idx]); v6 += a * Float64(Vcq[6, m_idx])
                        end
                        $sbuf[p_idx] = val * Gm
                    end
                    idx_s += nthr_s
                end))
            else
                push!(exs, :(@inbounds while idx_s < $tot_z_v
                    lx = idx_s & $mask_x_v
                    if lx < chunk_len
                        kz = idx_s >> $shift_x_v
                        kx = kx_start + lx
                        m_idx = m_base + kz * g_stride + lx + Int32(1)
                        p_idx = idx_s + Int32(1)
                        val = $sbuf[p_idx]
                        Gm = Gq[m_idx]
                        w = (kx == Int32(0)) | (even1 & (kx == k1half)) ? 0.5 : 1.0
                        a = w * Float64(abs2(val))
                        e += a * Float64(Gm)
                        v1 += a * Float64(Vcq[1, m_idx]); v2 += a * Float64(Vcq[2, m_idx]); v3 += a * Float64(Vcq[3, m_idx])
                        v4 += a * Float64(Vcq[4, m_idx]); v5 += a * Float64(Vcq[5, m_idx]); v6 += a * Float64(Vcq[6, m_idx])
                        $sbuf[p_idx] = val * Gm
                    end
                    idx_s += nthr_s
                end))
            end
            push!(exs, :(sync_threads()))
        else
            if ping
                push!(exs, :((e, v1, v2, v3, v4, v5, v6) = _pencil_stage_solve!(
                    buf1, buf0, m_base, g_stride, kx_start, chunk_len, k1half, even1, ch,
                    Gq, Vcq, Gd, Vcd, tw, Val($TX), Val($N), Val($m), Val($Rs), Val($ENERGY), Val($VIRIAL), Val($DUAL))))
            else
                push!(exs, :((e, v1, v2, v3, v4, v5, v6) = _pencil_stage_solve!(
                    buf0, buf1, m_base, g_stride, kx_start, chunk_len, k1half, even1, ch,
                    Gq, Vcq, Gd, Vcd, tw, Val($TX), Val($N), Val($m), Val($Rs), Val($ENERGY), Val($VIRIAL), Val($DUAL))))
            end
            ping = !ping
        end
        # Backward stages 1 .. ns-1
        mb = 1
        for k in 1:(ns - 1)
            R = F[k]
            q = N ÷ (R * mb)
            if ping
                push!(exs, :(_pencil_stockham_stage!(buf1, buf0, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($mb), Val($q), Val($R), Val(1))))
            else
                push!(exs, :(_pencil_stockham_stage!(buf0, buf1, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($mb), Val($q), Val($R), Val(1))))
            end
            mb *= R
            ping = !ping
        end
        # Fused backward final stage -> global
        src_sym = ping ? :buf0 : :buf1
        push!(exs, :(_pencil_stage_s2g!(spec, $src_sym, g_base, g_stride, chunk_len, tw, Val($TX), Val($TX), Val($N), Val($Rs), Val(1))))
    end
    if ENERGY
        if VIRIAL
            push!(exs, :(_block_accumulate7!(acc, (e, v1, v2, v3, v4, v5, v6))))
        else
            push!(exs, :(_block_accumulate1!(acc, e)))
        end
    end
    push!(exs, :(return nothing))
    return Expr(:block, Expr(:meta, :inline), exs...)
end

# Pencil Kernel 1: Coalesced batched R2C along X (blocks = cld(K2 * K3 * B, TX))
function _pencil_x_r2c_kernel!(spec::CuDeviceVector{Complex{T}}, grid::CuDeviceVector{GT},
                               tw_x::CuDeviceVector{Complex{T}}, tw_x_rc::CuDeviceVector{Complex{T}},
                               n_pencils::Int32,
                               ::Val{EVENX}, ::Val{FX}, ::Val{TX}, ::Val{SPX}) where {T,GT,EVENX,FX,TX,SPX}
    vK1, vK1h, vK1f, _, _, _ = _pencil_dims(Val(EVENX), Val(FX), Val((2,)), Val((2,)), Val(TX))
    _pencil_x_r2c_body!(spec, grid, tw_x, tw_x_rc, n_pencils, vK1, vK1h, vK1f, Val(EVENX), Val(FX), Val(TX), Val(SPX))
    return nothing
end

@inline function _pencil_x_r2c_body!(spec::CuDeviceVector{Complex{T}}, grid::CuDeviceVector{GT},
                                     tw_x, tw_x_rc, n_pencils::Int32,
                                     ::Val{K1V}, ::Val{K1hV}, ::Val{K1fV},
                                     ::Val{EVENX}, ::Val{FX}, ::Val{TX}, ::Val{SPX}) where {T,GT,K1V,K1hV,K1fV,EVENX,FX,TX,SPX}
    bufsz = SPX * K1fV
    buf0 = @inbounds CuDynamicSharedArray(Complex{T}, bufsz, 0)
    buf1 = @inbounds CuDynamicSharedArray(Complex{T}, bufsz, bufsz * sizeof(Complex{T}))
    K1 = Int32(K1V); K1h = Int32(K1hV); K1_fft = Int32(K1fV)
    bid = blockIdx().x - Int32(1)
    p0 = bid * Int32(TX)
    nb = min(Int32(TX), n_pencils - p0)
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    g_base = p0 * K1
    g_base_c = p0 * K1_fft
    s_base = p0 * K1h
    total_in = nb * K1_fft
    total_out = nb * K1h

    idx = tid
    @inbounds while idx < total_in
        line = idx ÷ K1_fft
        x = idx - line * K1_fft
        if EVENX && GT === Complex{T}
            buf0[x * Int32(SPX) + line + Int32(1)] = grid[g_base_c + idx + Int32(1)]
        elseif EVENX
            p = g_base + line * K1 + Int32(2) * x + Int32(1)
            buf0[x * Int32(SPX) + line + Int32(1)] = Complex{T}(grid[p], grid[p + Int32(1)])
        else
            buf0[x * Int32(SPX) + line + Int32(1)] = Complex{T}(grid[g_base + idx + Int32(1)], zero(T))
        end
        idx += nthreads
    end
    sync_threads()

    res_x = _pencil_stockham_smem_run!(buf0, buf1, nb, tw_x, Val(TX), Val(SPX), Val(K1fV), Val(FX), Val(-1))

    if res_x === Val(true)
        idx = tid
        @inbounds while idx < total_out
            line = idx ÷ K1h
            kx = idx - line * K1h
            if EVENX
                if kx == Int32(0)
                    z0 = buf0[line + Int32(1)]
                    v = Complex{T}(real(z0) + imag(z0), zero(T))
                elseif kx == K1_fft
                    z0 = buf0[line + Int32(1)]
                    v = Complex{T}(real(z0) - imag(z0), zero(T))
                else
                    zk = buf0[kx * Int32(SPX) + line + Int32(1)]
                    zc = conj(buf0[(K1_fft - kx) * Int32(SPX) + line + Int32(1)])
                    ze = T(0.5) * (zk + zc)
                    zo = Complex{T}(T(0.5) * (imag(zk) - imag(zc)), T(-0.5) * (real(zk) - real(zc)))
                    v = ze + tw_x_rc[kx + Int32(1)] * zo
                end
            else
                v = buf0[kx * Int32(SPX) + line + Int32(1)]
            end
            spec[s_base + idx + Int32(1)] = v
            idx += nthreads
        end
    else
        idx = tid
        @inbounds while idx < total_out
            line = idx ÷ K1h
            kx = idx - line * K1h
            if EVENX
                if kx == Int32(0)
                    z0 = buf1[line + Int32(1)]
                    v = Complex{T}(real(z0) + imag(z0), zero(T))
                elseif kx == K1_fft
                    z0 = buf1[line + Int32(1)]
                    v = Complex{T}(real(z0) - imag(z0), zero(T))
                else
                    zk = buf1[kx * Int32(SPX) + line + Int32(1)]
                    zc = conj(buf1[(K1_fft - kx) * Int32(SPX) + line + Int32(1)])
                    ze = T(0.5) * (zk + zc)
                    zo = Complex{T}(T(0.5) * (imag(zk) - imag(zc)), T(-0.5) * (real(zk) - real(zc)))
                    v = ze + tw_x_rc[kx + Int32(1)] * zo
                end
            else
                v = buf1[kx * Int32(SPX) + line + Int32(1)]
            end
            spec[s_base + idx + Int32(1)] = v
            idx += nthreads
        end
    end
    return nothing
end

@inline function _pencil_y_body!(spec::CuDeviceVector{Complex{T}}, tw_y,
                                 ::Val{K1hV}, ::Val{K2V}, ::Val{K3V}, ::Val{NTXV},
                                 ::Val{FY}, ::Val{TX}, ::Val{SIGN}, ::Val{DUAL}) where {T,K1hV,K2V,K3V,NTXV,FY,TX,SIGN,DUAL}
    K1h = Int32(K1hV); K2 = Int32(K2V); K3 = Int32(K3V)
    bid = blockIdx().x - Int32(1)
    z_tiles = K3 * Int32(NTXV)
    ch = DUAL ? (bid ÷ z_tiles) : Int32(0)
    rem_b = DUAL ? (bid - ch * z_tiles) : bid
    z = rem_b ÷ Int32(NTXV)
    cx = rem_b - z * Int32(NTXV)
    kx_start = cx * Int32(TX)
    chunk_len = min(Int32(TX), K1h - kx_start)
    g_base = (ch * K3 + z) * K2 * K1h + kx_start
    _pencil_y_run!(spec, g_base, K1h, chunk_len, tw_y, Val(TX), Val(K2V), Val(FY), Val(SIGN))
    return nothing
end

# Pencil Kernel 2: Coalesced tiled forward C2C along Y (blocks = cld(K1h, TX) * K3 * B)
function _pencil_y_c2c_fwd_kernel!(spec::CuDeviceVector{Complex{T}}, tw_y::CuDeviceVector{Complex{T}},
                                   ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{FZ},
                                   ::Val{TX}, ::Val{DUAL}) where {T,EVENX,FX,FY,FZ,TX,DUAL}
    _, vK1h, _, vK2, vK3, vNTX = _pencil_dims(Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX))
    _pencil_y_body!(spec, tw_y, vK1h, vK2, vK3, vNTX, Val(FY), Val(TX), Val(-1), Val(DUAL))
    return nothing
end

# Pencil Kernel 3: Fused forward Z C2C + G/Vc spectral solve + backward Z C2C (blocks = cld(K1h, TX) * K2 * B)
function _pencil_z_solve_bwd_kernel!(spec::CuDeviceVector{Complex{T}},
                                     Gq::CuDeviceVector{T}, Vcq::CuDeviceMatrix{T},
                                     Gd::CuDeviceVector{T}, Vcd::CuDeviceMatrix{T},
                                     acc::CuDeviceVector{Float64},
                                     tw_z::CuDeviceVector{Complex{T}},
                                     ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{FZ}, ::Val{TX},
                                     ::Val{ENERGY}, ::Val{VIRIAL}, ::Val{DUAL}) where {T,EVENX,FX,FY,FZ,TX,ENERGY,VIRIAL,DUAL}
    vK1, vK1h, _, vK2, vK3, vNTX = _pencil_dims(Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX))
    _pencil_z_body!(spec, Gq, Vcq, Gd, Vcd, acc, tw_z, vK1, vK1h, vK2, vK3, vNTX,
                    Val(FZ), Val(TX), Val(ENERGY), Val(VIRIAL), Val(DUAL))
    return nothing
end

@inline function _pencil_z_body!(spec::CuDeviceVector{Complex{T}},
                                 Gq, Vcq, Gd, Vcd, acc, tw_z,
                                 ::Val{K1V}, ::Val{K1hV}, ::Val{K2V}, ::Val{K3V}, ::Val{NTXV},
                                 ::Val{FZ}, ::Val{TX}, ::Val{ENERGY}, ::Val{VIRIAL}, ::Val{DUAL}) where {T,K1V,K1hV,K2V,K3V,NTXV,FZ,TX,ENERGY,VIRIAL,DUAL}
    K1 = Int32(K1V); K1h = Int32(K1hV); K2 = Int32(K2V); K3 = Int32(K3V)
    bid = blockIdx().x - Int32(1)
    y_tiles = K2 * Int32(NTXV)
    ch = DUAL ? (bid ÷ y_tiles) : Int32(0)
    rem_b = DUAL ? (bid - ch * y_tiles) : bid
    y = rem_b ÷ Int32(NTXV)
    cx = rem_b - y * Int32(NTXV)
    kx_start = cx * Int32(TX)
    chunk_len = min(Int32(TX), K1h - kx_start)
    g_stride = K1h * K2
    m_base = y * K1h + kx_start
    g_base = ch * g_stride * K3 + m_base
    k1half = K1 ÷ Int32(2)
    even1 = iseven(K1)
    _pencil_z_run!(spec, g_base, m_base, g_stride, kx_start, chunk_len, k1half, even1, ch,
                   Gq, Vcq, Gd, Vcd, acc, tw_z, Val(TX), Val(K3V), Val(FZ),
                   Val(ENERGY), Val(VIRIAL), Val(DUAL))
    return nothing
end

# Pencil Kernel 4: Coalesced tiled backward C2C along Y (blocks = cld(K1h, TX) * K3 * B)
function _pencil_y_c2c_bwd_kernel!(spec::CuDeviceVector{Complex{T}}, tw_y::CuDeviceVector{Complex{T}},
                                   ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{FZ},
                                   ::Val{TX}, ::Val{DUAL}) where {T,EVENX,FX,FY,FZ,TX,DUAL}
    _, vK1h, _, vK2, vK3, vNTX = _pencil_dims(Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX))
    _pencil_y_body!(spec, tw_y, vK1h, vK2, vK3, vNTX, Val(FY), Val(TX), Val(1), Val(DUAL))
    return nothing
end

# Pencil Kernel 5: Coalesced batched C2R along X (blocks = cld(K2 * K3 * B, TX))
function _pencil_x_c2r_kernel!(grid::CuDeviceVector{GT}, spec::CuDeviceVector{Complex{T}},
                               tw_x::CuDeviceVector{Complex{T}}, tw_x_rc::CuDeviceVector{Complex{T}},
                               n_pencils::Int32,
                               ::Val{EVENX}, ::Val{FX}, ::Val{TX}, ::Val{SPX}) where {T,GT,EVENX,FX,TX,SPX}
    vK1, vK1h, vK1f, _, _, _ = _pencil_dims(Val(EVENX), Val(FX), Val((2,)), Val((2,)), Val(TX))
    _pencil_x_c2r_body!(grid, spec, tw_x, tw_x_rc, n_pencils, vK1, vK1h, vK1f, Val(EVENX), Val(FX), Val(TX), Val(SPX))
    return nothing
end

@inline function _pencil_x_c2r_body!(grid::CuDeviceVector{GT}, spec::CuDeviceVector{Complex{T}},
                                     tw_x, tw_x_rc, n_pencils::Int32,
                                     ::Val{K1V}, ::Val{K1hV}, ::Val{K1fV},
                                     ::Val{EVENX}, ::Val{FX}, ::Val{TX}, ::Val{SPX}) where {T,GT,K1V,K1hV,K1fV,EVENX,FX,TX,SPX}
    bufsz = SPX * K1fV
    buf0 = @inbounds CuDynamicSharedArray(Complex{T}, bufsz, 0)
    buf1 = @inbounds CuDynamicSharedArray(Complex{T}, bufsz, bufsz * sizeof(Complex{T}))
    K1 = Int32(K1V); K1h = Int32(K1hV); K1_fft = Int32(K1fV)
    bid = blockIdx().x - Int32(1)
    p0 = bid * Int32(TX)
    nb = min(Int32(TX), n_pencils - p0)
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    s_base = p0 * K1h
    g_base = p0 * K1
    g_base_c = p0 * K1_fft
    total_x = nb * K1_fft

    idx = tid
    @inbounds while idx < total_x
        line = idx ÷ K1_fft
        x = idx - line * K1_fft
        sp = s_base + line * K1h
        if EVENX
            if x == Int32(0)
                r0 = real(spec[sp + Int32(1)])
                rH = real(spec[sp + K1_fft + Int32(1)])
                v = Complex{T}(r0 + rH, r0 - rH)
            else
                Xk = spec[sp + x + Int32(1)]
                Xc = conj(spec[sp + (K1_fft - x) + Int32(1)])
                Xe = Xk + Xc
                Xo = (Xk - Xc) * conj(tw_x_rc[x + Int32(1)])
                v = Complex{T}(real(Xe) - imag(Xo), imag(Xe) + real(Xo))
            end
        else
            v = x < K1h ? spec[sp + x + Int32(1)] : conj(spec[sp + (K1 - x) + Int32(1)])
        end
        buf0[x * Int32(SPX) + line + Int32(1)] = v
        idx += nthreads
    end
    sync_threads()

    res_x = _pencil_stockham_smem_run!(buf0, buf1, nb, tw_x, Val(TX), Val(SPX), Val(K1fV), Val(FX), Val(1))

    if res_x === Val(true)
        idx = tid
        @inbounds while idx < total_x
            line = idx ÷ K1_fft
            x = idx - line * K1_fft
            v = buf0[x * Int32(SPX) + line + Int32(1)]
            if EVENX && GT === Complex{T}
                grid[g_base_c + idx + Int32(1)] = v
            elseif EVENX
                p = g_base + line * K1 + Int32(2) * x + Int32(1)
                grid[p] = real(v); grid[p + Int32(1)] = imag(v)
            else
                grid[g_base + idx + Int32(1)] = real(v)
            end
            idx += nthreads
        end
    else
        idx = tid
        @inbounds while idx < total_x
            line = idx ÷ K1_fft
            x = idx - line * K1_fft
            v = buf1[x * Int32(SPX) + line + Int32(1)]
            if EVENX && GT === Complex{T}
                grid[g_base_c + idx + Int32(1)] = v
            elseif EVENX
                p = g_base + line * K1 + Int32(2) * x + Int32(1)
                grid[p] = real(v); grid[p + Int32(1)] = imag(v)
            else
                grid[g_base + idx + Int32(1)] = real(v)
            end
            idx += nthreads
        end
    end
    return nothing
end

# ==============================================================================
#   Bank-Conflict-Free 1.5-Buffer Fused 2D XY Kernels (EVENX, 3-Kernel Hybrid)
# ==============================================================================
# Processes X in two H2-row batches and Y in two HX-column chunks inside a single
# 1.5x-sized SMEM buffer (38.75 KiB on 80^3 Float32 -> 2 blocks/SM, 1 wave for all
# 160 dual blocks on RTX 3090). Every Stockham stage keeps the line index fastest
# with odd row strides -> zero SMEM bank conflicts, uniform twiddles, and fused
# global-to-SMEM / SMEM-to-global Y boundary stages.

@generated function _xy15_layout(::Val{FX}, ::Val{FY}) where {FX,FY}
    k1f = prod(FX)
    k1 = 2 * k1f
    k1h = k1f + 1
    k2 = prod(FY)
    h2 = cld(k2, 2)
    hx = cld(k1h, 2)
    sy_b = iseven(h2) ? h2 + 1 : h2
    sx_y = iseven(k1h) ? k1h + 1 : k1h
    sx_c = iseven(hx) ? hx + 1 : hx
    off_y1 = h2 * sx_y
    off_scr = max(k2 * sx_y, off_y1 + k1f * sy_b)
    scr_sz = max(k1f * sy_b, k2 * sx_c)
    tot = off_scr + scr_sz
    return :((Val($k1), Val($k1h), Val($k1f), Val($k2), Val($h2), Val($hx),
              Val($sy_b), Val($sx_y), Val($sx_c), Val($off_y1), Val($off_scr), Val($tot)))
end

@generated _is_even_len(::Val{F}) where {F} = :(Val($(iseven(length(F)))))
@generated _reverse_val(::Val{F}) where {F} = :(Val($(reverse(F))))

@generated function _bf_eval_realpair(grid, p0::Int32, pstep::Int32, ::Val{R}, ::Val{SIGN}) where {R,SIGN}
    args = Expr[]
    for k in 0:(R - 1)
        p = k == 0 ? :p0 : :(p0 + Int32($k) * pstep)
        push!(args, :(Complex(grid[$p], grid[$p + Int32(1)])))
    end
    bf_call = R == 2 ? :(_butterfly2($(args...))) :
              Expr(:call, Symbol(:_butterfly, R), args..., :(Val($SIGN)))
    return Expr(:block, Expr(:meta, :inline), :(@inbounds return $bf_call))
end

@generated function _bf_store_realpair!(grid, p0::Int32, pstep::Int32, vals::NTuple{R,Complex{T}}) where {R,T}
    exs = Expr[]
    for k in 1:R
        p = k == 1 ? :p0 : :(p0 + Int32($(k - 1)) * pstep)
        push!(exs, :(v = vals[$k]), :(grid[$p] = real(v)), :(grid[$p + Int32(1)] = imag(v)))
    end
    return Expr(:block, Expr(:meta, :inline), :(@inbounds begin $(exs...) end), :(return nothing))
end

@inline function _xy15_stage!(buf, dst_off::Int32, src_off::Int32, nlines::Int32, tw,
                              ::Val{NPAD}, ::Val{DST_SP}, ::Val{SRC_SP},
                              ::Val{N}, ::Val{M}, ::Val{Q}, ::Val{R}, ::Val{SIGN},
                              ::Val{DO_SYNC}) where {NPAD,DST_SP,SRC_SP,N,M,Q,R,SIGN,DO_SYNC}
    nbf = Int32(N ÷ R)
    total = Int32(NPAD) * nbf
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    b = tid
    @inbounds while b < total
        bf = b ÷ Int32(NPAD)
        lx = b - bf * Int32(NPAD)
        if lx < nlines
            if M == 1
                l = bf; j = Int32(0)
            elseif Q == 1
                l = Int32(0); j = bf
            else
                l = bf ÷ Int32(M)
                j = bf - l * Int32(M)
            end
            in0 = src_off + (j + Int32(M) * l) * Int32(SRC_SP) + lx + Int32(1)
            istep = Int32(M * Q * SRC_SP)
            out0 = dst_off + (j + Int32(M * R) * l) * Int32(DST_SP) + lx + Int32(1)
            ostep = Int32(M * DST_SP)
            _bf_step!(buf, buf, in0, istep, out0, ostep, j * Int32(Q), tw, Val(R), Val(M), Val(SIGN))
        end
        b += nthreads
    end
    DO_SYNC && sync_threads()
    return nothing
end

@inline function _xy15_x_g2s!(buf::CuDeviceVector{Complex{T}}, dst_off::Int32,
                              grid::CuDeviceVector{GT}, g_off_c::Int32, g_off::Int32,
                              nlines::Int32, tw,
                              ::Val{SY}, ::Val{K1fV}, ::Val{R}, ::Val{SIGN},
                              ::Val{DO_SYNC}) where {T,GT,SY,K1fV,R,SIGN,DO_SYNC}
    Q = K1fV ÷ R
    total = nlines * Int32(Q)
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    b = tid
    @inbounds while b < total
        if Q == 1
            dy = b
            l = Int32(0)
        else
            dy = b ÷ Int32(Q)
            l = b - dy * Int32(Q)
        end
        out0 = dst_off + (Int32(R) * l) * Int32(SY) + dy + Int32(1)
        if GT === Complex{T}
            in0 = g_off_c + dy * Int32(K1fV) + l + Int32(1)
            _bf_step!(buf, grid, in0, Int32(Q), out0, Int32(SY), Int32(0), tw, Val(R), Val(1), Val(SIGN))
        else
            p0 = g_off + dy * Int32(2 * K1fV) + Int32(2) * l + Int32(1)
            vals = _bf_eval_realpair(grid, p0, Int32(2 * Q), Val(R), Val(SIGN))
            _store_tuple!(buf, out0, Int32(SY), vals)
        end
        b += nthreads
    end
    DO_SYNC && sync_threads()
    return nothing
end

@inline function _xy15_x_s2g!(grid::CuDeviceVector{GT}, g_off_c::Int32, g_off::Int32,
                              buf::CuDeviceVector{Complex{T}}, src_off::Int32,
                              nlines::Int32, tw,
                              ::Val{SY}, ::Val{K1fV}, ::Val{R}, ::Val{SIGN}) where {T,GT,SY,K1fV,R,SIGN}
    M = K1fV ÷ R
    total = nlines * Int32(M)
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    istep = Int32(M * SY)
    b = tid
    @inbounds while b < total
        if M == 1
            dy = b
            j = Int32(0)
        else
            dy = b ÷ Int32(M)
            j = b - dy * Int32(M)
        end
        in0 = src_off + j * Int32(SY) + dy + Int32(1)
        if GT === Complex{T}
            out0 = g_off_c + dy * Int32(K1fV) + j + Int32(1)
            _bf_step!(grid, buf, in0, istep, out0, Int32(M), j, tw, Val(R), Val(M), Val(SIGN))
        else
            vals = _bf_eval(buf, in0, istep, j, tw, Val(R), Val(M), Val(SIGN))
            p0 = g_off + dy * Int32(2 * K1fV) + Int32(2) * j + Int32(1)
            _bf_store_realpair!(grid, p0, Int32(2 * M), vals)
        end
        b += nthreads
    end
    return nothing
end

@generated function _xy15_x_run!(buf, off_a::Int32, off_b::Int32, nlines::Int32, tw,
                                 ::Val{NPAD}, ::Val{SP}, ::Val{N}, ::Val{F}, ::Val{SIGN}) where {NPAD,SP,N,F,SIGN}
    exs = Expr[]
    m = 1
    ping = true
    for R in F
        q = N ÷ (R * m)
        if ping
            push!(exs, :(_xy15_stage!(buf, off_b, off_a, nlines, tw, Val($NPAD), Val($SP), Val($SP), Val($N), Val($m), Val($q), Val($R), Val($SIGN), Val(true))))
        else
            push!(exs, :(_xy15_stage!(buf, off_a, off_b, nlines, tw, Val($NPAD), Val($SP), Val($SP), Val($N), Val($m), Val($q), Val($R), Val($SIGN), Val(true))))
        end
        m *= R
        ping = !ping
    end
    push!(exs, :(return Val($ping)))
    return Expr(:block, Expr(:meta, :inline), exs...)
end

@generated function _xy15_x_g2s_first!(buf, dst_off::Int32, grid, g_off_c::Int32, g_off::Int32,
                                       nlines::Int32, tw, ::Val{SY}, ::Val{K1fV}, ::Val{FX},
                                       ::Val{SIGN}, ::Val{DO_SYNC}) where {SY,K1fV,FX,SIGN,DO_SYNC}
    R1 = FX[1]
    return Expr(:block, Expr(:meta, :inline),
                :(_xy15_x_g2s!(buf, dst_off, grid, g_off_c, g_off, nlines, tw, Val($SY), Val($K1fV), Val($R1), Val($SIGN), Val($DO_SYNC))))
end

@generated function _xy15_x_fwd_rest!(buf, first_dst::Int32, other::Int32, nlines::Int32, tw,
                                      ::Val{NPAD}, ::Val{SP}, ::Val{N}, ::Val{F}, ::Val{SIGN}) where {NPAD,SP,N,F,SIGN}
    exs = Expr[]
    m = F[1]
    ping = true
    for k in 2:length(F)
        R = F[k]
        q = N ÷ (R * m)
        if ping
            push!(exs, :(_xy15_stage!(buf, other, first_dst, nlines, tw, Val($NPAD), Val($SP), Val($SP), Val($N), Val($m), Val($q), Val($R), Val($SIGN), Val(true))))
        else
            push!(exs, :(_xy15_stage!(buf, first_dst, other, nlines, tw, Val($NPAD), Val($SP), Val($SP), Val($N), Val($m), Val($q), Val($R), Val($SIGN), Val(true))))
        end
        m *= R
        ping = !ping
    end
    push!(exs, :(return Val($ping)))
    return Expr(:block, Expr(:meta, :inline), exs...)
end

@generated function _xy15_x_bwd_init!(buf, off_a::Int32, off_b::Int32, nlines::Int32, tw,
                                      ::Val{NPAD}, ::Val{SP}, ::Val{N}, ::Val{F}, ::Val{SIGN}) where {NPAD,SP,N,F,SIGN}
    exs = Expr[]
    m = 1
    ping = true
    for k in 1:(length(F) - 1)
        R = F[k]
        q = N ÷ (R * m)
        if ping
            push!(exs, :(_xy15_stage!(buf, off_b, off_a, nlines, tw, Val($NPAD), Val($SP), Val($SP), Val($N), Val($m), Val($q), Val($R), Val($SIGN), Val(true))))
        else
            push!(exs, :(_xy15_stage!(buf, off_a, off_b, nlines, tw, Val($NPAD), Val($SP), Val($SP), Val($N), Val($m), Val($q), Val($R), Val($SIGN), Val(true))))
        end
        m *= R
        ping = !ping
    end
    push!(exs, :(return Val($ping)))
    return Expr(:block, Expr(:meta, :inline), exs...)
end

@generated function _xy15_x_s2g_last!(grid, g_off_c::Int32, g_off::Int32, buf, src_off::Int32,
                                      nlines::Int32, tw, ::Val{SY}, ::Val{K1fV}, ::Val{FX}, ::Val{SIGN}) where {SY,K1fV,FX,SIGN}
    Rs = FX[end]
    return Expr(:block, Expr(:meta, :inline),
                :(_xy15_x_s2g!(grid, g_off_c, g_off, buf, src_off, nlines, tw, Val($SY), Val($K1fV), Val($Rs), Val($SIGN))))
end

@inline function _xy15_y_s2g!(spec, buf, src_off::Int32, s_base::Int32, kx0::Int32, clen::Int32, tw,
                              ::Val{NPAD}, ::Val{SRC_SP}, ::Val{K1hV}, ::Val{K2V}, ::Val{R}, ::Val{SIGN}) where {NPAD,SRC_SP,K1hV,K2V,R,SIGN}
    M = K2V ÷ R
    nbf = Int32(M)
    total = Int32(NPAD) * nbf
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    istep = Int32(M * SRC_SP)
    ostep = Int32(M * K1hV)
    b = tid
    @inbounds while b < total
        j = b ÷ Int32(NPAD)
        lx = b - j * Int32(NPAD)
        if lx < clen
            in0 = src_off + j * Int32(SRC_SP) + lx + Int32(1)
            out0 = s_base + j * Int32(K1hV) + kx0 + lx + Int32(1)
            _bf_step!(spec, buf, in0, istep, out0, ostep, j, tw, Val(R), Val(M), Val(SIGN))
        end
        b += nthreads
    end
    return nothing
end

@inline function _xy15_y_g2s!(buf, dst_off::Int32, spec, s_base::Int32, kx0::Int32, clen::Int32, tw,
                              ::Val{NPAD}, ::Val{DST_SP}, ::Val{K1hV}, ::Val{K2V}, ::Val{R}, ::Val{SIGN},
                              ::Val{DO_SYNC}) where {NPAD,DST_SP,K1hV,K2V,R,SIGN,DO_SYNC}
    Q = K2V ÷ R
    nbf = Int32(Q)
    total = Int32(NPAD) * nbf
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    istep = Int32(Q * K1hV)
    ostep = Int32(DST_SP)
    b = tid
    @inbounds while b < total
        l = b ÷ Int32(NPAD)
        lx = b - l * Int32(NPAD)
        if lx < clen
            in0 = s_base + l * Int32(K1hV) + kx0 + lx + Int32(1)
            out0 = dst_off + (Int32(R) * l) * Int32(DST_SP) + lx + Int32(1)
            _bf_step!(buf, spec, in0, istep, out0, ostep, Int32(0), tw, Val(R), Val(1), Val(SIGN))
        end
        b += nthreads
    end
    DO_SYNC && sync_threads()
    return nothing
end

@generated function _xy15_y_fwd_chunk!(spec, buf, y_col_off::Int32, scr_off::Int32,
                                       s_base::Int32, kx0::Int32, clen::Int32, tw,
                                       ::Val{HX}, ::Val{SXY}, ::Val{SXC}, ::Val{K1hV}, ::Val{K2V}, ::Val{FY}) where {HX,SXY,SXC,K1hV,K2V,FY}
    ns = length(FY)
    exs = Expr[]
    if ns == 1
        R1 = FY[1]
        push!(exs, :(_xy15_y_s2g!(spec, buf, y_col_off, s_base, kx0, clen, tw, Val($HX), Val($SXY), Val($K1hV), Val($K2V), Val($R1), Val(-1))))
        push!(exs, :(return Val(false)))
    else
        R1 = FY[1]
        q1 = K2V ÷ R1
        push!(exs, :(_xy15_stage!(buf, scr_off, y_col_off, clen, tw, Val($HX), Val($SXC), Val($SXY), Val($K2V), Val(1), Val($q1), Val($R1), Val(-1), Val(true))))
        m = R1
        ping = false  # data is in scr_off (stride SXC)
        for k in 2:(ns - 1)
            R = FY[k]
            q = K2V ÷ (R * m)
            if ping
                push!(exs, :(_xy15_stage!(buf, scr_off, y_col_off, clen, tw, Val($HX), Val($SXC), Val($SXY), Val($K2V), Val($m), Val($q), Val($R), Val(-1), Val(true))))
            else
                push!(exs, :(_xy15_stage!(buf, y_col_off, scr_off, clen, tw, Val($HX), Val($SXY), Val($SXC), Val($K2V), Val($m), Val($q), Val($R), Val(-1), Val(true))))
            end
            m *= R
            ping = !ping
        end
        Rs = FY[ns]
        if ping
            push!(exs, :(_xy15_y_s2g!(spec, buf, y_col_off, s_base, kx0, clen, tw, Val($HX), Val($SXY), Val($K1hV), Val($K2V), Val($Rs), Val(-1))))
            push!(exs, :(return Val(false))) # scr_off already free after previous sync
        else
            push!(exs, :(_xy15_y_s2g!(spec, buf, scr_off, s_base, kx0, clen, tw, Val($HX), Val($SXC), Val($K1hV), Val($K2V), Val($Rs), Val(-1))))
            push!(exs, :(return Val(true)))  # caller syncs before reusing scr_off
        end
    end
    return Expr(:block, Expr(:meta, :inline), exs...)
end

@generated function _xy15_y_bwd_chunk!(buf, spec, y_col_off::Int32, scr_off::Int32,
                                       s_base::Int32, kx0::Int32, clen::Int32, tw,
                                       ::Val{HX}, ::Val{SXY}, ::Val{SXC}, ::Val{K1hV}, ::Val{K2V}, ::Val{FY},
                                       ::Val{SYNC_LAST}) where {HX,SXY,SXC,K1hV,K2V,FY,SYNC_LAST}
    ns = length(FY)
    exs = Expr[]
    R1 = FY[1]
    if ns == 1
        push!(exs, :(_xy15_y_g2s!(buf, y_col_off, spec, s_base, kx0, clen, tw, Val($HX), Val($SXY), Val($K1hV), Val($K2V), Val($R1), Val(1), Val($SYNC_LAST))))
    else
        # Choose Stage 1 destination parity so Stage ns always lands in y_col_off (stride SXY).
        if isodd(ns)
            push!(exs, :(_xy15_y_g2s!(buf, y_col_off, spec, s_base, kx0, clen, tw, Val($HX), Val($SXY), Val($K1hV), Val($K2V), Val($R1), Val(1), Val(true))))
            ping = true
        else
            push!(exs, :(_xy15_y_g2s!(buf, scr_off, spec, s_base, kx0, clen, tw, Val($HX), Val($SXC), Val($K1hV), Val($K2V), Val($R1), Val(1), Val(true))))
            ping = false
        end
        m = R1
        for k in 2:ns
            R = FY[k]
            q = K2V ÷ (R * m)
            dsync = (k == ns) ? SYNC_LAST : true
            if ping
                push!(exs, :(_xy15_stage!(buf, scr_off, y_col_off, clen, tw, Val($HX), Val($SXC), Val($SXY), Val($K2V), Val($m), Val($q), Val($R), Val(1), Val($dsync))))
            else
                push!(exs, :(_xy15_stage!(buf, y_col_off, scr_off, clen, tw, Val($HX), Val($SXY), Val($SXC), Val($K2V), Val($m), Val($q), Val($R), Val(1), Val($dsync))))
            end
            m *= R
            ping = !ping
        end
    end
    push!(exs, :(return nothing))
    return Expr(:block, Expr(:meta, :inline), exs...)
end

function _compact_fft_xy15_fwd_kernel!(spec::CuDeviceVector{Complex{T}}, grid::CuDeviceVector{GT},
                                       tw_x::CuDeviceVector{Complex{T}}, tw_x_rc::CuDeviceVector{Complex{T}},
                                       tw_y::CuDeviceVector{Complex{T}},
                                       ::Val{FX}, ::Val{FY}, ::Val{K3V}) where {T,GT,FX,FY,K3V}
    vK1, vK1h, vK1f, vK2, vH2, vHX, vSYB, vSXY, vSXC, vOFFY1, vOFFSCR, vTOT = _xy15_layout(Val(FX), Val(FY))
    _xy15_fwd_body!(spec, grid, tw_x, tw_x_rc, tw_y,
                    vK1, vK1h, vK1f, vK2, vH2, vHX, vSYB, vSXY, vSXC, vOFFY1, vOFFSCR, vTOT,
                    Val(FX), Val(FY), Val(K3V))
    return nothing
end

@inline function _xy15_fwd_body!(spec::CuDeviceVector{Complex{T}}, grid::CuDeviceVector{GT},
                                 tw_x, tw_x_rc, tw_y,
                                 ::Val{K1V}, ::Val{K1hV}, ::Val{K1fV}, ::Val{K2V}, ::Val{H2V}, ::Val{HXV},
                                 ::Val{SYBV}, ::Val{SXYV}, ::Val{SXCV}, ::Val{OFFY1V}, ::Val{OFFSCRV}, ::Val{TOTV},
                                 ::Val{FX}, ::Val{FY}, ::Val{K3V}) where {T,GT,K1V,K1hV,K1fV,K2V,H2V,HXV,SYBV,SXYV,SXCV,OFFY1V,OFFSCRV,TOTV,FX,FY,K3V}
    buf = @inbounds CuDynamicSharedArray(Complex{T}, TOTV, 0)
    K1 = Int32(K1V); K1h = Int32(K1hV); K1_fft = Int32(K1fV); K2 = Int32(K2V); K3 = Int32(K3V)
    H2 = Int32(H2V); HX = Int32(HXV)
    sy_b = Int32(SYBV); sx_y = Int32(SXYV)
    off_y1 = Int32(OFFY1V); off_scr = Int32(OFFSCRV)
    bid = blockIdx().x - Int32(1)
    ch = bid ÷ K3
    z = bid - ch * K3
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    g_base = (ch * K3 + z) * K2 * K1
    g_base_c = (ch * K3 + z) * K2 * K1_fft
    s_base = (ch * K3 + z) * K2 * K1h

    # --- X Batch 0: rows y = 0 .. H2-1 (Stage 1 fused G2S with smallest radix first -> larger Q1 coalesced reads) ---
    fx_fwd = _reverse_val(Val(FX))
    even_fx = _is_even_len(Val(FX))
    dst1 = (even_fx === Val(true)) ? off_y1 : off_scr
    oth1 = (even_fx === Val(true)) ? off_scr : off_y1
    _xy15_x_g2s_first!(buf, dst1, grid, g_base_c, g_base, H2, tw_x, Val(SYBV), Val(K1fV), fx_fwd, Val(-1), Val(true))
    _xy15_x_fwd_rest!(buf, dst1, oth1, H2, tw_x, Val(H2V), Val(SYBV), Val(K1fV), fx_fwd, Val(-1))

    # Unpack Batch 0: reads off_scr -> writes buf[0 .. off_y1-1]
    total_u0 = H2 * K1h
    idx = tid
    @inbounds while idx < total_u0
        dy = idx ÷ K1h
        kx = idx - dy * K1h
        if kx == Int32(0)
            z0 = buf[off_scr + dy + Int32(1)]
            v = Complex{T}(real(z0) + imag(z0), zero(T))
        elseif kx == K1_fft
            z0 = buf[off_scr + dy + Int32(1)]
            v = Complex{T}(real(z0) - imag(z0), zero(T))
        else
            zk = buf[off_scr + kx * sy_b + dy + Int32(1)]
            zc = conj(buf[off_scr + (K1_fft - kx) * sy_b + dy + Int32(1)])
            ze = T(0.5) * (zk + zc)
            zo = Complex{T}(T(0.5) * (imag(zk) - imag(zc)), T(-0.5) * (real(zk) - real(zc)))
            v = ze + tw_x_rc[kx + Int32(1)] * zo
        end
        buf[dy * sx_y + kx + Int32(1)] = v
        idx += nthreads
    end

    # --- X Batch 1: rows y = H2 .. K2-1 ---
    # When even_fx, Batch 1 Stage 1 writes off_y1 (disjoint from Batch 0 unpack) -> 1 shared sync!
    nb1 = K2 - H2
    g_off1_c = g_base_c + H2 * K1_fft
    g_off1 = g_base + H2 * K1
    if even_fx === Val(true)
        _xy15_x_g2s_first!(buf, off_y1, grid, g_off1_c, g_off1, nb1, tw_x, Val(SYBV), Val(K1fV), fx_fwd, Val(-1), Val(true))
    else
        sync_threads()
        _xy15_x_g2s_first!(buf, off_scr, grid, g_off1_c, g_off1, nb1, tw_x, Val(SYBV), Val(K1fV), fx_fwd, Val(-1), Val(true))
    end
    _xy15_x_fwd_rest!(buf, dst1, oth1, nb1, tw_x, Val(H2V), Val(SYBV), Val(K1fV), fx_fwd, Val(-1))

    total_u1 = nb1 * K1h
    idx = tid
    @inbounds while idx < total_u1
        dy = idx ÷ K1h
        kx = idx - dy * K1h
        if kx == Int32(0)
            z0 = buf[off_scr + dy + Int32(1)]
            v = Complex{T}(real(z0) + imag(z0), zero(T))
        elseif kx == K1_fft
            z0 = buf[off_scr + dy + Int32(1)]
            v = Complex{T}(real(z0) - imag(z0), zero(T))
        else
            zk = buf[off_scr + kx * sy_b + dy + Int32(1)]
            zc = conj(buf[off_scr + (K1_fft - kx) * sy_b + dy + Int32(1)])
            ze = T(0.5) * (zk + zc)
            zo = Complex{T}(T(0.5) * (imag(zk) - imag(zc)), T(-0.5) * (real(zk) - real(zc)))
            v = ze + tw_x_rc[kx + Int32(1)] * zo
        end
        buf[off_y1 + dy * sx_y + kx + Int32(1)] = v
        idx += nthreads
    end
    sync_threads()

    # --- Y FFT in 2 column chunks (final stage fused directly into global spec store) ---
    need_sync = _xy15_y_fwd_chunk!(spec, buf, Int32(0), off_scr, s_base, Int32(0), HX, tw_y,
                                   Val(HXV), Val(SXYV), Val(SXCV), Val(K1hV), Val(K2V), Val(FY))
    if need_sync === Val(true)
        sync_threads()
    end
    _xy15_y_fwd_chunk!(spec, buf, HX, off_scr, s_base, HX, K1h - HX, tw_y,
                       Val(HXV), Val(SXYV), Val(SXCV), Val(K1hV), Val(K2V), Val(FY))
    return nothing
end

function _compact_fft_xy15_bwd_kernel!(grid::CuDeviceVector{GT}, spec::CuDeviceVector{Complex{T}},
                                       tw_x::CuDeviceVector{Complex{T}}, tw_x_rc::CuDeviceVector{Complex{T}},
                                       tw_y::CuDeviceVector{Complex{T}},
                                       ::Val{FX}, ::Val{FY}, ::Val{K3V}) where {T,GT,FX,FY,K3V}
    vK1, vK1h, vK1f, vK2, vH2, vHX, vSYB, vSXY, vSXC, vOFFY1, vOFFSCR, vTOT = _xy15_layout(Val(FX), Val(FY))
    _xy15_bwd_body!(grid, spec, tw_x, tw_x_rc, tw_y,
                    vK1, vK1h, vK1f, vK2, vH2, vHX, vSYB, vSXY, vSXC, vOFFY1, vOFFSCR, vTOT,
                    Val(FX), Val(FY), Val(K3V))
    return nothing
end

@inline function _xy15_bwd_body!(grid::CuDeviceVector{GT}, spec::CuDeviceVector{Complex{T}},
                                 tw_x, tw_x_rc, tw_y,
                                 ::Val{K1V}, ::Val{K1hV}, ::Val{K1fV}, ::Val{K2V}, ::Val{H2V}, ::Val{HXV},
                                 ::Val{SYBV}, ::Val{SXYV}, ::Val{SXCV}, ::Val{OFFY1V}, ::Val{OFFSCRV}, ::Val{TOTV},
                                 ::Val{FX}, ::Val{FY}, ::Val{K3V}) where {T,GT,K1V,K1hV,K1fV,K2V,H2V,HXV,SYBV,SXYV,SXCV,OFFY1V,OFFSCRV,TOTV,FX,FY,K3V}
    buf = @inbounds CuDynamicSharedArray(Complex{T}, TOTV, 0)
    K1 = Int32(K1V); K1h = Int32(K1hV); K1_fft = Int32(K1fV); K2 = Int32(K2V); K3 = Int32(K3V)
    H2 = Int32(H2V); HX = Int32(HXV)
    sy_b = Int32(SYBV); sx_y = Int32(SXYV)
    off_y1 = Int32(OFFY1V); off_scr = Int32(OFFSCRV)
    bid = blockIdx().x - Int32(1)
    ch = bid ÷ K3
    z = bid - ch * K3
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    s_base = (ch * K3 + z) * K2 * K1h
    g_base = (ch * K3 + z) * K2 * K1
    g_base_c = (ch * K3 + z) * K2 * K1_fft

    # --- Y IFFT in 2 column chunks (Stage 1 fused G2S; when odd length(FY), overlap Chunk 0 end + Chunk 1 Stage 1) ---
    sync_y0 = _is_even_len(Val(FY))
    _xy15_y_bwd_chunk!(buf, spec, Int32(0), off_scr, s_base, Int32(0), HX, tw_y,
                       Val(HXV), Val(SXYV), Val(SXCV), Val(K1hV), Val(K2V), Val(FY), sync_y0)
    _xy15_y_bwd_chunk!(buf, spec, HX, off_scr, s_base, HX, K1h - HX, tw_y,
                       Val(HXV), Val(SXYV), Val(SXCV), Val(K1hV), Val(K2V), Val(FY), Val(true))

    # --- X C2R Batch 1 (rows y = H2 .. K2-1) FIRST, freeing off_y1 as ping-pong partner ---
    nb1 = K2 - H2
    total1 = nb1 * K1_fft
    idx = tid
    @inbounds while idx < total1
        dy = idx ÷ K1_fft
        x = idx - dy * K1_fft
        row_off = off_y1 + dy * sx_y
        if x == Int32(0)
            r0 = real(buf[row_off + Int32(1)])
            rH = real(buf[row_off + K1_fft + Int32(1)])
            v = Complex{T}(r0 + rH, r0 - rH)
        else
            Xk = buf[row_off + x + Int32(1)]
            Xc = conj(buf[row_off + (K1_fft - x) + Int32(1)])
            Xe = Xk + Xc
            Xo = (Xk - Xc) * conj(tw_x_rc[x + Int32(1)])
            v = Complex{T}(real(Xe) - imag(Xo), imag(Xe) + real(Xo))
        end
        buf[off_scr + x * sy_b + dy + Int32(1)] = v
        idx += nthreads
    end
    sync_threads()
    res1 = _xy15_x_bwd_init!(buf, off_scr, off_y1, nb1, tw_x, Val(H2V), Val(SYBV), Val(K1fV), Val(FX), Val(1))
    src1 = (res1 === Val(true)) ? off_scr : off_y1
    g_off1_c = g_base_c + H2 * K1_fft
    g_off1 = g_base + H2 * K1
    _xy15_x_s2g_last!(grid, g_off1_c, g_off1, buf, src1, nb1, tw_x, Val(SYBV), Val(K1fV), Val(FX), Val(1))
    if res1 === Val(true)
        sync_threads() # src1 == off_scr: wait before Batch 0 Pack writes off_scr
    end

    # --- X C2R Batch 0 (rows y = 0 .. H2-1) SECOND ---
    # When res1 == Val(false) (even length(FX)), Batch 1 S2G reads off_y1 while Batch 0 Pack writes off_scr -> disjoint!
    total0 = H2 * K1_fft
    idx = tid
    @inbounds while idx < total0
        dy = idx ÷ K1_fft
        x = idx - dy * K1_fft
        row_off = dy * sx_y
        if x == Int32(0)
            r0 = real(buf[row_off + Int32(1)])
            rH = real(buf[row_off + K1_fft + Int32(1)])
            v = Complex{T}(r0 + rH, r0 - rH)
        else
            Xk = buf[row_off + x + Int32(1)]
            Xc = conj(buf[row_off + (K1_fft - x) + Int32(1)])
            Xe = Xk + Xc
            Xo = (Xk - Xc) * conj(tw_x_rc[x + Int32(1)])
            v = Complex{T}(real(Xe) - imag(Xo), imag(Xe) + real(Xo))
        end
        buf[off_scr + x * sy_b + dy + Int32(1)] = v
        idx += nthreads
    end
    sync_threads()
    res0 = _xy15_x_bwd_init!(buf, off_scr, off_y1, H2, tw_x, Val(H2V), Val(SYBV), Val(K1fV), Val(FX), Val(1))
    src0 = (res0 === Val(true)) ? off_scr : off_y1
    _xy15_x_s2g_last!(grid, g_base_c, g_base, buf, src0, H2, tw_x, Val(SYBV), Val(K1fV), Val(FX), Val(1))
    return nothing
end

@generated function _xy2bcf_layout(::Val{FX}, ::Val{FY}) where {FX,FY}
    k1f = prod(FX)
    k1 = 2 * k1f
    k1h = k1f + 1
    k2 = prod(FY)
    sy = iseven(k2) ? k2 + 1 : k2
    sx_y = iseven(k1h) ? k1h + 1 : k1h
    bufsz = max(k1f * sy, k2 * sx_y)
    return :((Val($k1), Val($k1h), Val($k1f), Val($k2), Val($sy), Val($sx_y), Val($bufsz)))
end

function _compact_fft_xy2bcf_fwd_kernel!(spec::CuDeviceVector{Complex{T}}, grid::CuDeviceVector{GT},
                                         tw_x::CuDeviceVector{Complex{T}}, tw_x_rc::CuDeviceVector{Complex{T}},
                                         tw_y::CuDeviceVector{Complex{T}},
                                         ::Val{FX}, ::Val{FY}, ::Val{K3V}) where {T,GT,FX,FY,K3V}
    vK1, vK1h, vK1f, vK2, vSY, vSXY, vBUF = _xy2bcf_layout(Val(FX), Val(FY))
    _xy2bcf_fwd_body!(spec, grid, tw_x, tw_x_rc, tw_y, vK1, vK1h, vK1f, vK2, vSY, vSXY, vBUF,
                      Val(FX), Val(FY), Val(K3V))
    return nothing
end

@inline function _xy2bcf_fwd_body!(spec::CuDeviceVector{Complex{T}}, grid::CuDeviceVector{GT},
                                   tw_x, tw_x_rc, tw_y,
                                   ::Val{K1V}, ::Val{K1hV}, ::Val{K1fV}, ::Val{K2V},
                                   ::Val{SYV}, ::Val{SXYV}, ::Val{BUFV},
                                   ::Val{FX}, ::Val{FY}, ::Val{K3V}) where {T,GT,K1V,K1hV,K1fV,K2V,SYV,SXYV,BUFV,FX,FY,K3V}
    buf = @inbounds CuDynamicSharedArray(Complex{T}, 2 * BUFV, 0)
    K1 = Int32(K1V); K1h = Int32(K1hV); K1_fft = Int32(K1fV); K2 = Int32(K2V); K3 = Int32(K3V)
    sy = Int32(SYV); sx_y = Int32(SXYV); off1 = Int32(BUFV)
    bid = blockIdx().x - Int32(1)
    ch = bid ÷ K3
    z = bid - ch * K3
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    g_base = (ch * K3 + z) * K2 * K1
    g_base_c = (ch * K3 + z) * K2 * K1_fft
    s_base = (ch * K3 + z) * K2 * K1h

    total_in = K2 * K1_fft
    idx = tid
    @inbounds while idx < total_in
        y = idx ÷ K1_fft
        x = idx - y * K1_fft
        if GT === Complex{T}
            buf[x * sy + y + Int32(1)] = grid[g_base_c + idx + Int32(1)]
        else
            p = g_base + y * K1 + Int32(2) * x + Int32(1)
            buf[x * sy + y + Int32(1)] = Complex{T}(grid[p], grid[p + Int32(1)])
        end
        idx += nthreads
    end
    sync_threads()

    res_x = _xy15_x_run!(buf, Int32(0), off1, K2, tw_x, Val(K2V), Val(SYV), Val(K1fV), Val(FX), Val(-1))
    x_src = (res_x === Val(true)) ? Int32(0) : off1
    y_dst = (res_x === Val(true)) ? off1 : Int32(0)

    total_out = K2 * K1h
    idx = tid
    @inbounds while idx < total_out
        y = idx ÷ K1h
        kx = idx - y * K1h
        if kx == Int32(0)
            z0 = buf[x_src + y + Int32(1)]
            v = Complex{T}(real(z0) + imag(z0), zero(T))
        elseif kx == K1_fft
            z0 = buf[x_src + y + Int32(1)]
            v = Complex{T}(real(z0) - imag(z0), zero(T))
        else
            zk = buf[x_src + kx * sy + y + Int32(1)]
            zc = conj(buf[x_src + (K1_fft - kx) * sy + y + Int32(1)])
            ze = T(0.5) * (zk + zc)
            zo = Complex{T}(T(0.5) * (imag(zk) - imag(zc)), T(-0.5) * (real(zk) - real(zc)))
            v = ze + tw_x_rc[kx + Int32(1)] * zo
        end
        buf[y_dst + y * sx_y + kx + Int32(1)] = v
        idx += nthreads
    end
    sync_threads()

    _xy15_y_fwd_chunk!(spec, buf, y_dst, x_src, s_base, Int32(0), K1h, tw_y,
                       Val(K1hV), Val(SXYV), Val(SXYV), Val(K1hV), Val(K2V), Val(FY))
    return nothing
end

function _compact_fft_xy2bcf_bwd_kernel!(grid::CuDeviceVector{GT}, spec::CuDeviceVector{Complex{T}},
                                         tw_x::CuDeviceVector{Complex{T}}, tw_x_rc::CuDeviceVector{Complex{T}},
                                         tw_y::CuDeviceVector{Complex{T}},
                                         ::Val{FX}, ::Val{FY}, ::Val{K3V}) where {T,GT,FX,FY,K3V}
    vK1, vK1h, vK1f, vK2, vSY, vSXY, vBUF = _xy2bcf_layout(Val(FX), Val(FY))
    _xy2bcf_bwd_body!(grid, spec, tw_x, tw_x_rc, tw_y, vK1, vK1h, vK1f, vK2, vSY, vSXY, vBUF,
                      Val(FX), Val(FY), Val(K3V))
    return nothing
end

@inline function _xy2bcf_bwd_body!(grid::CuDeviceVector{GT}, spec::CuDeviceVector{Complex{T}},
                                   tw_x, tw_x_rc, tw_y,
                                   ::Val{K1V}, ::Val{K1hV}, ::Val{K1fV}, ::Val{K2V},
                                   ::Val{SYV}, ::Val{SXYV}, ::Val{BUFV},
                                   ::Val{FX}, ::Val{FY}, ::Val{K3V}) where {T,GT,K1V,K1hV,K1fV,K2V,SYV,SXYV,BUFV,FX,FY,K3V}
    buf = @inbounds CuDynamicSharedArray(Complex{T}, 2 * BUFV, 0)
    K1 = Int32(K1V); K1h = Int32(K1hV); K1_fft = Int32(K1fV); K2 = Int32(K2V); K3 = Int32(K3V)
    sy = Int32(SYV); sx_y = Int32(SXYV); off1 = Int32(BUFV)
    bid = blockIdx().x - Int32(1)
    ch = bid ÷ K3
    z = bid - ch * K3
    tid = threadIdx().x - Int32(1)
    nthreads = blockDim().x
    s_base = (ch * K3 + z) * K2 * K1h
    g_base = (ch * K3 + z) * K2 * K1
    g_base_c = (ch * K3 + z) * K2 * K1_fft

    _xy15_y_bwd_chunk!(buf, spec, Int32(0), off1, s_base, Int32(0), K1h, tw_y,
                       Val(K1hV), Val(SXYV), Val(SXYV), Val(K1hV), Val(K2V), Val(FY), Val(true))

    total_x = K2 * K1_fft
    idx = tid
    @inbounds while idx < total_x
        y = idx ÷ K1_fft
        x = idx - y * K1_fft
        row_off = y * sx_y
        if x == Int32(0)
            r0 = real(buf[row_off + Int32(1)])
            rH = real(buf[row_off + K1_fft + Int32(1)])
            v = Complex{T}(r0 + rH, r0 - rH)
        else
            Xk = buf[row_off + x + Int32(1)]
            Xc = conj(buf[row_off + (K1_fft - x) + Int32(1)])
            Xe = Xk + Xc
            Xo = (Xk - Xc) * conj(tw_x_rc[x + Int32(1)])
            v = Complex{T}(real(Xe) - imag(Xo), imag(Xe) + real(Xo))
        end
        buf[off1 + x * sy + y + Int32(1)] = v
        idx += nthreads
    end
    sync_threads()

    res_x = _xy15_x_run!(buf, off1, Int32(0), K2, tw_x, Val(K2V), Val(SYV), Val(K1fV), Val(FX), Val(1))
    src_x = (res_x === Val(true)) ? off1 : Int32(0)

    idx = tid
    @inbounds while idx < total_x
        y = idx ÷ K1_fft
        x = idx - y * K1_fft
        v = buf[src_x + x * sy + y + Int32(1)]
        if GT === Complex{T}
            grid[g_base_c + idx + Int32(1)] = v
        else
            p = g_base + y * K1 + Int32(2) * x + Int32(1)
            grid[p] = real(v); grid[p + Int32(1)] = imag(v)
        end
        idx += nthreads
    end
    return nothing
end

function _launch_pencil_solve!(p::CompactPencilFFTPlan{T,EVENX,FX,FY,FZ,TX,SPX,XYMODE,BATCHX},
                               grid_flat, spec_flat, Gq, Vcq, Gd, Vcd, acc,
                               compute_energy::Bool, virial::Bool, ::Val{DUAL}) where {T,EVENX,FX,FY,FZ,TX,SPX,XYMODE,BATCHX,DUAL}
    B = DUAL ? 2 : 1
    K1h = Int(p.K1) ÷ 2 + 1
    ntx = cld(K1h, TX)
    bz = ntx * Int(p.K2) * B
    do_virial = compute_energy && virial
    gv = _grid_view(grid_flat, Val(EVENX))
    compute_energy && fill!(acc, 0.0)

    if XYMODE == 3
        vK3 = _val_k3(Val(FZ))
        bxy = Int(p.K3) * B
        k1 = @cuda launch=false _compact_fft_xy2bcf_fwd_kernel!(
            spec_flat, gv, p.tw_x, p.tw_x_rc, p.tw_y, Val(FX), Val(FY), vK3)
        _configure_compact_smem!(k1, p.smem_xy)
        k1(spec_flat, gv, p.tw_x, p.tw_x_rc, p.tw_y, Val(FX), Val(FY), vK3;
           threads=p.threads_xy, blocks=bxy, shmem=p.smem_xy)

        k2 = @cuda launch=false _pencil_z_solve_bwd_kernel!(
            spec_flat, Gq, Vcq, Gd, Vcd, acc, p.tw_z,
            Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(compute_energy), Val(do_virial), Val(DUAL))
        _configure_compact_smem!(k2, p.smem_z)
        k2(spec_flat, Gq, Vcq, Gd, Vcd, acc, p.tw_z,
           Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(compute_energy), Val(do_virial), Val(DUAL);
           threads=p.threads_z, blocks=bz, shmem=p.smem_z)

        k3 = @cuda launch=false _compact_fft_xy2bcf_bwd_kernel!(
            gv, spec_flat, p.tw_x, p.tw_x_rc, p.tw_y, Val(FX), Val(FY), vK3)
        _configure_compact_smem!(k3, p.smem_xy)
        k3(gv, spec_flat, p.tw_x, p.tw_x_rc, p.tw_y, Val(FX), Val(FY), vK3;
           threads=p.threads_xy, blocks=bxy, shmem=p.smem_xy)
        return nothing
    elseif XYMODE == 2
        vK3 = _val_k3(Val(FZ))
        bxy = Int(p.K3) * B
        k1 = @cuda launch=false _compact_fft_xy15_fwd_kernel!(
            spec_flat, gv, p.tw_x, p.tw_x_rc, p.tw_y, Val(FX), Val(FY), vK3)
        _configure_compact_smem!(k1, p.smem_xy)
        k1(spec_flat, gv, p.tw_x, p.tw_x_rc, p.tw_y, Val(FX), Val(FY), vK3;
           threads=p.threads_xy, blocks=bxy, shmem=p.smem_xy)

        k2 = @cuda launch=false _pencil_z_solve_bwd_kernel!(
            spec_flat, Gq, Vcq, Gd, Vcd, acc, p.tw_z,
            Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(compute_energy), Val(do_virial), Val(DUAL))
        _configure_compact_smem!(k2, p.smem_z)
        k2(spec_flat, Gq, Vcq, Gd, Vcd, acc, p.tw_z,
           Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(compute_energy), Val(do_virial), Val(DUAL);
           threads=p.threads_z, blocks=bz, shmem=p.smem_z)

        k3 = @cuda launch=false _compact_fft_xy15_bwd_kernel!(
            gv, spec_flat, p.tw_x, p.tw_x_rc, p.tw_y, Val(FX), Val(FY), vK3)
        _configure_compact_smem!(k3, p.smem_xy)
        k3(gv, spec_flat, p.tw_x, p.tw_x_rc, p.tw_y, Val(FX), Val(FY), vK3;
           threads=p.threads_xy, blocks=bxy, shmem=p.smem_xy)
        return nothing
    elseif XYMODE == 1
        vK3 = _val_k3(Val(FZ))
        bxy = Int(p.K3) * B
        k1 = @cuda launch=false _compact_fft_xy_fwd_kernel!(
            spec_flat, gv, p.tw_x, p.tw_x_rc, p.tw_y,
            Val(EVENX), Val(FX), Val(FY), vK3, Val(BATCHX))
        _configure_compact_smem!(k1, p.smem_xy)
        k1(spec_flat, gv, p.tw_x, p.tw_x_rc, p.tw_y,
           Val(EVENX), Val(FX), Val(FY), vK3, Val(BATCHX);
           threads=p.threads_xy, blocks=bxy, shmem=p.smem_xy)

        k2 = @cuda launch=false _pencil_z_solve_bwd_kernel!(
            spec_flat, Gq, Vcq, Gd, Vcd, acc, p.tw_z,
            Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(compute_energy), Val(do_virial), Val(DUAL))
        _configure_compact_smem!(k2, p.smem_z)
        k2(spec_flat, Gq, Vcq, Gd, Vcd, acc, p.tw_z,
           Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(compute_energy), Val(do_virial), Val(DUAL);
           threads=p.threads_z, blocks=bz, shmem=p.smem_z)

        k3 = @cuda launch=false _compact_fft_xy_bwd_kernel!(
            gv, spec_flat, p.tw_x, p.tw_x_rc, p.tw_y,
            Val(EVENX), Val(FX), Val(FY), vK3, Val(BATCHX))
        _configure_compact_smem!(k3, p.smem_xy)
        k3(gv, spec_flat, p.tw_x, p.tw_x_rc, p.tw_y,
           Val(EVENX), Val(FX), Val(FY), vK3, Val(BATCHX);
           threads=p.threads_xy, blocks=bxy, shmem=p.smem_xy)
        return nothing
    end

    n_pencils = Int32(Int(p.K2) * Int(p.K3) * B)
    bx = cld(Int(n_pencils), TX)
    by = ntx * Int(p.K3) * B

    k1 = @cuda launch=false _pencil_x_r2c_kernel!(
        spec_flat, gv, p.tw_x, p.tw_x_rc, n_pencils, Val(EVENX), Val(FX), Val(TX), Val(SPX))
    _configure_compact_smem!(k1, p.smem_x)
    k1(spec_flat, gv, p.tw_x, p.tw_x_rc, n_pencils, Val(EVENX), Val(FX), Val(TX), Val(SPX);
       threads=p.threads_x, blocks=bx, shmem=p.smem_x)

    k2 = @cuda launch=false _pencil_y_c2c_fwd_kernel!(
        spec_flat, p.tw_y, Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(DUAL))
    _configure_compact_smem!(k2, p.smem_y)
    k2(spec_flat, p.tw_y, Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(DUAL);
       threads=p.threads_y, blocks=by, shmem=p.smem_y)

    k3 = @cuda launch=false _pencil_z_solve_bwd_kernel!(
        spec_flat, Gq, Vcq, Gd, Vcd, acc, p.tw_z,
        Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(compute_energy), Val(do_virial), Val(DUAL))
    _configure_compact_smem!(k3, p.smem_z)
    k3(spec_flat, Gq, Vcq, Gd, Vcd, acc, p.tw_z,
       Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(compute_energy), Val(do_virial), Val(DUAL);
       threads=p.threads_z, blocks=bz, shmem=p.smem_z)

    k4 = @cuda launch=false _pencil_y_c2c_bwd_kernel!(
        spec_flat, p.tw_y, Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(DUAL))
    _configure_compact_smem!(k4, p.smem_y)
    k4(spec_flat, p.tw_y, Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(DUAL);
       threads=p.threads_y, blocks=by, shmem=p.smem_y)

    k5 = @cuda launch=false _pencil_x_c2r_kernel!(
        gv, spec_flat, p.tw_x, p.tw_x_rc, n_pencils, Val(EVENX), Val(FX), Val(TX), Val(SPX))
    _configure_compact_smem!(k5, p.smem_x)
    k5(gv, spec_flat, p.tw_x, p.tw_x_rc, n_pencils, Val(EVENX), Val(FX), Val(TX), Val(SPX);
       threads=p.threads_x, blocks=bx, shmem=p.smem_x)
    return nothing
end

function _compact_fft_solve_single!(p::CompactPencilFFTPlan, grid_flat, spec_flat,
                                    G, Vc, acc, compute_energy::Bool;
                                    virial::Bool=compute_energy)
    return _launch_pencil_solve!(p, grid_flat, spec_flat, G, Vc, G, Vc, acc,
                                 compute_energy, virial, Val(false))
end

function _compact_fft_solve_dual!(p::CompactPencilFFTPlan, grid2_flat, spec2_flat,
                                  Gq, Vcq, Gd, Vcd, acc, compute_energy::Bool;
                                  virial::Bool=compute_energy)
    return _launch_pencil_solve!(p, grid2_flat, spec2_flat, Gq, Vcq, Gd, Vcd, acc,
                                 compute_energy, virial, Val(true))
end
