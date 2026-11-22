# ==============================================================================
#   Compact Shared-Memory 3D FFT + Fused Spectral Solve (K <= 64)
# ==============================================================================
# Replaces the multi-launch cuFFT R2C + _solve_kernel! + cuFFT C2R pipeline for
# compact 2-3-5-7 smooth grids (4 <= K1, K2, K3 <= 64) with 3 coalesced SMEM kernels:
#   1. _compact_fft_xy_fwd_kernel!      : R2C along X + C2C along Y (per z-slice)
#   2. _compact_fft_z_solve_bwd_kernel! : C2C fwd Z + fused G/Vc solve + C2C bwd Z
#   3. _compact_fft_xy_bwd_kernel!      : C2C bwd Y + C2R along X (per z-slice)
#
# Block-wide Stockham stages keep all threads busy with compile-time radices
# {2,3,4,5,6,7,8,9}, compile-time strides (zero runtime integer division),
# twiddle-free stage 1 (m == 1), and unrolled stage dispatch (zero local spills).
# Supports both single-mesh (B = 1) and fused dual-mesh (B = 2) workspaces.

"""Use the compact shared-memory 3D FFT + fused spectral solve for smooth grids (`≤ 64³`)."""
const COMPACT_FFT = Ref(true)

const _COMPACT_FFT_MAX_DIM = 64
const _COMPACT_FFT_STD_BYTES = 46_500   # leaves >= 2.6 KiB for _block_accumulate7! inside 48 KiB
const _COMPACT_FFT_STATIC_HEADROOM = 2_048

function _compact_fft_factors(n::Int)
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

@inline _fft_pad(n::Integer) = iseven(n) ? n + one(n) : n

function _device_max_dynamic_smem()
    dev = CUDA.device()
    optin = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
    std = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)
    return max(Int(optin), Int(std)) - _COMPACT_FFT_STATIC_HEADROOM
end

struct CompactFFTPlan{T<:AbstractFloat,EVENX,FX,FY,FZ,BATCHX,ZSPLIT}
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

function _make_twiddles(::Type{T}, n::Int) where {T<:AbstractFloat}
    host = Vector{Complex{T}}(undef, n)
    @inbounds for t in 0:(n - 1)
        ang = -2.0 * pi * t / n
        host[t + 1] = Complex{T}(T(cos(ang)), T(sin(ang)))
    end
    return CuArray(host)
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
    (smem_xy <= max_bytes && smem_z <= max_bytes) || return nothing
    threads_xy = (K2 * K1h >= 1600 && T === Float32) ? 512 : ((K2 * K1h >= 512) ? 256 : 128)
    threads_z = (zchunk * K3 >= 1600 && T === Float32) ? 512 : ((zchunk * K3 >= 512) ? 256 : 128)
    tw_x = _make_twiddles(T, K1_fft)
    tw_x_rc = even_x ? _make_twiddles(T, K1) : CuArray(Complex{T}[one(Complex{T})])
    tw_y = _make_twiddles(T, K2)
    tw_z = _make_twiddles(T, K3)
    return CompactFFTPlan{T,even_x,fx,fy,fz,batch_x,zsplit}(
        Int32(K1), Int32(K2), Int32(K3),
        threads_xy, threads_z, smem_xy, smem_z,
        tw_x, tw_x_rc, tw_y, tw_z)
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

# Kernel 1: R2C along X + C2C along Y for z-slices (blocks = K3 * B)
function _compact_fft_xy_fwd_kernel!(spec::CuDeviceVector{Complex{T}}, grid::CuDeviceVector{T},
                                     tw_x::CuDeviceVector{Complex{T}}, tw_x_rc::CuDeviceVector{Complex{T}},
                                     tw_y::CuDeviceVector{Complex{T}},
                                     ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{K3V}, ::Val{BATCHX}) where {T,EVENX,FX,FY,K3V,BATCHX}
    vK1, vK1h, vK1f, vK2, vsx, vsy, vbuf, vbx = _xy_layout(Val(EVENX), Val(FX), Val(FY), Val(BATCHX))
    _xy_fwd_body!(spec, grid, tw_x, tw_x_rc, tw_y, vK1, vK1h, vK1f, vK2, vsx, vsy, vbuf, vbx,
                  Val(EVENX), Val(FX), Val(FY), Val(K3V), Val(BATCHX))
    return nothing
end

@inline function _xy_fwd_body!(spec::CuDeviceVector{Complex{T}}, grid::CuDeviceVector{T},
                               tw_x, tw_x_rc, tw_y,
                               ::Val{K1V}, ::Val{K1hV}, ::Val{K1fV}, ::Val{K2V},
                               ::Val{SXV}, ::Val{SYV}, ::Val{BUFV}, ::Val{BXV},
                               ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{K3V}, ::Val{BATCHX}) where {T,K1V,K1hV,K1fV,K2V,SXV,SYV,BUFV,BXV,EVENX,FX,FY,K3V,BATCHX}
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
    total_out = K1h * K2

    if !BATCHX
        total_in = K1_fft * K2
        idx = tid
        @inbounds while idx < total_in
            y = idx ÷ K1_fft
            x = idx - y * K1_fft
            if EVENX
                p = g_base + y * K1 + Int32(2) * x + Int32(1)
                buf0[y * sx + x + Int32(1)] = Complex{T}(grid[p], grid[p + Int32(1)])
            else
                buf0[y * sx + x + Int32(1)] = Complex{T}(grid[g_base + y * K1 + x + Int32(1)], zero(T))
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

# Kernel 2: Forward Z FFT + fused G/Vc spectral solve + Backward Z IFFT (blocks = K2 * ZSPLIT * B)
function _compact_fft_z_solve_bwd_kernel!(spec::CuDeviceVector{Complex{T}},
                                          Gq::CuDeviceVector{T}, Vcq::CuDeviceMatrix{T},
                                          Gd::CuDeviceVector{T}, Vcd::CuDeviceMatrix{T},
                                          acc::CuDeviceVector{Float64},
                                          tw_z::CuDeviceVector{Complex{T}},
                                          ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{FZ},
                                          ::Val{ZSPLIT}, ::Val{ENERGY}, ::Val{DUAL}) where {T,EVENX,FX,FY,FZ,ZSPLIT,ENERGY,DUAL}
    vK1, vK1h, vK2, vK3, vsz, vzc, vbuf = _z_layout(Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(ZSPLIT))
    _z_solve_body!(spec, Gq, Vcq, Gd, Vcd, acc, tw_z, vK1, vK1h, vK2, vK3, vsz, vzc, vbuf,
                   Val(FZ), Val(ZSPLIT), Val(ENERGY), Val(DUAL))
    return nothing
end

@inline function _z_solve_body!(spec::CuDeviceVector{Complex{T}},
                                Gq, Vcq, Gd, Vcd, acc, tw_z,
                                ::Val{K1V}, ::Val{K1hV}, ::Val{K2V}, ::Val{K3V},
                                ::Val{SZV}, ::Val{ZCV}, ::Val{BUFV},
                                ::Val{FZ}, ::Val{ZSPLIT}, ::Val{ENERGY}, ::Val{DUAL}) where {T,K1V,K1hV,K2V,K3V,SZV,ZCV,BUFV,FZ,ZSPLIT,ENERGY,DUAL}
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
                    if DUAL && ch == Int32(1)
                        v1 += a * Float64(Vcd[1, m]); v2 += a * Float64(Vcd[2, m]); v3 += a * Float64(Vcd[3, m])
                        v4 += a * Float64(Vcd[4, m]); v5 += a * Float64(Vcd[5, m]); v6 += a * Float64(Vcd[6, m])
                    else
                        v1 += a * Float64(Vcq[1, m]); v2 += a * Float64(Vcq[2, m]); v3 += a * Float64(Vcq[3, m])
                        v4 += a * Float64(Vcq[4, m]); v5 += a * Float64(Vcq[5, m]); v6 += a * Float64(Vcq[6, m])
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
                    if DUAL && ch == Int32(1)
                        v1 += a * Float64(Vcd[1, m]); v2 += a * Float64(Vcd[2, m]); v3 += a * Float64(Vcd[3, m])
                        v4 += a * Float64(Vcd[4, m]); v5 += a * Float64(Vcd[5, m]); v6 += a * Float64(Vcd[6, m])
                    else
                        v1 += a * Float64(Vcq[1, m]); v2 += a * Float64(Vcq[2, m]); v3 += a * Float64(Vcq[3, m])
                        v4 += a * Float64(Vcq[4, m]); v5 += a * Float64(Vcq[5, m]); v6 += a * Float64(Vcq[6, m])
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
        _block_accumulate7!(acc, (e, v1, v2, v3, v4, v5, v6))
    end
    return nothing
end

# Kernel 3: Backward Y C2C + Backward X C2R for z-slices (blocks = K3 * B)
function _compact_fft_xy_bwd_kernel!(grid::CuDeviceVector{T}, spec::CuDeviceVector{Complex{T}},
                                     tw_x::CuDeviceVector{Complex{T}}, tw_x_rc::CuDeviceVector{Complex{T}},
                                     tw_y::CuDeviceVector{Complex{T}},
                                     ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{K3V}, ::Val{BATCHX}) where {T,EVENX,FX,FY,K3V,BATCHX}
    vK1, vK1h, vK1f, vK2, vsx, vsy, vbuf, vbx = _xy_layout(Val(EVENX), Val(FX), Val(FY), Val(BATCHX))
    _xy_bwd_body!(grid, spec, tw_x, tw_x_rc, tw_y, vK1, vK1h, vK1f, vK2, vsx, vsy, vbuf, vbx,
                  Val(EVENX), Val(FX), Val(FY), Val(K3V), Val(BATCHX))
    return nothing
end

@inline function _xy_bwd_body!(grid::CuDeviceVector{T}, spec::CuDeviceVector{Complex{T}},
                               tw_x, tw_x_rc, tw_y,
                               ::Val{K1V}, ::Val{K1hV}, ::Val{K1fV}, ::Val{K2V},
                               ::Val{SXV}, ::Val{SYV}, ::Val{BUFV}, ::Val{BXV},
                               ::Val{EVENX}, ::Val{FX}, ::Val{FY}, ::Val{K3V}, ::Val{BATCHX}) where {T,K1V,K1hV,K1fV,K2V,SXV,SYV,BUFV,BXV,EVENX,FX,FY,K3V,BATCHX}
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
                if EVENX
                    p = g_base + y * K1 + Int32(2) * x + Int32(1)
                    grid[p] = real(v); grid[p + Int32(1)] = imag(v)
                else
                    grid[g_base + y * K1 + x + Int32(1)] = real(v)
                end
                idx += nthreads
            end
        else
            @inbounds while idx < total_x
                y = idx ÷ K1_fft
                x = idx - y * K1_fft
                v = buf1[y * sx + x + Int32(1)]
                if EVENX
                    p = g_base + y * K1 + Int32(2) * x + Int32(1)
                    grid[p] = real(v); grid[p + Int32(1)] = imag(v)
                else
                    grid[g_base + y * K1 + x + Int32(1)] = real(v)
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
    smem > 24_000 || return nothing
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

function _compact_fft_solve_single!(p::CompactFFTPlan{T,EVENX,FX,FY,FZ,BATCHX,ZSPLIT}, grid_flat, spec_flat,
                                    G, Vc, acc, compute_energy::Bool) where {T,EVENX,FX,FY,FZ,BATCHX,ZSPLIT}
    vK3 = _val_k3(Val(FZ))
    compute_energy && fill!(acc, 0.0)
    k1 = @cuda launch=false _compact_fft_xy_fwd_kernel!(
        spec_flat, grid_flat, p.tw_x, p.tw_x_rc, p.tw_y,
        Val(EVENX), Val(FX), Val(FY), vK3, Val(BATCHX))
    _configure_compact_smem!(k1, p.smem_xy)
    k1(spec_flat, grid_flat, p.tw_x, p.tw_x_rc, p.tw_y,
       Val(EVENX), Val(FX), Val(FY), vK3, Val(BATCHX);
       threads=p.threads_xy, blocks=Int(p.K3), shmem=p.smem_xy)

    k2 = @cuda launch=false _compact_fft_z_solve_bwd_kernel!(
        spec_flat, G, Vc, G, Vc, acc, p.tw_z,
        Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(ZSPLIT), Val(compute_energy), Val(false))
    _configure_compact_smem!(k2, p.smem_z)
    k2(spec_flat, G, Vc, G, Vc, acc, p.tw_z,
       Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(ZSPLIT), Val(compute_energy), Val(false);
       threads=p.threads_z, blocks=(Int(p.K2) * ZSPLIT), shmem=p.smem_z)

    k3 = @cuda launch=false _compact_fft_xy_bwd_kernel!(
        grid_flat, spec_flat, p.tw_x, p.tw_x_rc, p.tw_y,
        Val(EVENX), Val(FX), Val(FY), vK3, Val(BATCHX))
    _configure_compact_smem!(k3, p.smem_xy)
    k3(grid_flat, spec_flat, p.tw_x, p.tw_x_rc, p.tw_y,
       Val(EVENX), Val(FX), Val(FY), vK3, Val(BATCHX);
       threads=p.threads_xy, blocks=Int(p.K3), shmem=p.smem_xy)
    return nothing
end

function _compact_fft_solve_dual!(p::CompactFFTPlan{T,EVENX,FX,FY,FZ,BATCHX,ZSPLIT}, grid2_flat, spec2_flat,
                                  Gq, Vcq, Gd, Vcd, acc, compute_energy::Bool) where {T,EVENX,FX,FY,FZ,BATCHX,ZSPLIT}
    vK3 = _val_k3(Val(FZ))
    compute_energy && fill!(acc, 0.0)
    k1 = @cuda launch=false _compact_fft_xy_fwd_kernel!(
        spec2_flat, grid2_flat, p.tw_x, p.tw_x_rc, p.tw_y,
        Val(EVENX), Val(FX), Val(FY), vK3, Val(BATCHX))
    _configure_compact_smem!(k1, p.smem_xy)
    k1(spec2_flat, grid2_flat, p.tw_x, p.tw_x_rc, p.tw_y,
       Val(EVENX), Val(FX), Val(FY), vK3, Val(BATCHX);
       threads=p.threads_xy, blocks=(Int(p.K3) * 2), shmem=p.smem_xy)

    k2 = @cuda launch=false _compact_fft_z_solve_bwd_kernel!(
        spec2_flat, Gq, Vcq, Gd, Vcd, acc, p.tw_z,
        Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(ZSPLIT), Val(compute_energy), Val(true))
    _configure_compact_smem!(k2, p.smem_z)
    k2(spec2_flat, Gq, Vcq, Gd, Vcd, acc, p.tw_z,
       Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(ZSPLIT), Val(compute_energy), Val(true);
       threads=p.threads_z, blocks=(Int(p.K2) * ZSPLIT * 2), shmem=p.smem_z)

    k3 = @cuda launch=false _compact_fft_xy_bwd_kernel!(
        grid2_flat, spec2_flat, p.tw_x, p.tw_x_rc, p.tw_y,
        Val(EVENX), Val(FX), Val(FY), vK3, Val(BATCHX))
    _configure_compact_smem!(k3, p.smem_xy)
    k3(grid2_flat, spec2_flat, p.tw_x, p.tw_x_rc, p.tw_y,
       Val(EVENX), Val(FX), Val(FY), vK3, Val(BATCHX);
       threads=p.threads_xy, blocks=(Int(p.K3) * 2), shmem=p.smem_xy)
    return nothing
end
