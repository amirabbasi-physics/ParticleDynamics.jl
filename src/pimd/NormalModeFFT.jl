# ------------------------------------------------------------------
# 2-buffer in-place O(P log P) radix-2/3/4 real normal-mode FFT.
#
# Packs real bead vectors (q, v) into one complex vector z = q + i*v
# stored directly in the two existing buffers (buf_q, buf_v).
#
# Forward DIF produces Z[k] = ∑_{j=0}^{P-1} z[j] exp(+i 2π j k / P)
# at digit-reversed index `pos(k) = _pimd_digit_rev(k, n4, n2, n3)`.
# Conjugate pairs (Z[k], Z[P - k]) separate into the exact orthogonal
# Ceriotti normal modes (q_nm, v_nm) = (C' * q, C' * v) in registers:
#   - k = 0:               centroid 1/√P
#   - 1 <= k <= (P-1)÷2:   cosine k+1, sine P-k+1 (scale 1/√(2P))
#   - k = P÷2 (even P):    Nyquist (-1)^j / √P
#
# Repacking (q_nm, v_nm) back into (pos(k), pos(P - k)) and running
# the exact adjoint DIT inverse FFT returns (q, v) = (C * q_nm, C * v_nm)
# in natural bead order with ZERO extra SMEM buffers, ZERO permutation
# passes inside the fused propagator, and ZERO .local stack spills.
# ------------------------------------------------------------------

@inline _pimd_sqrt3_half(::Type{Float64}) = 0.86602540378443864676372317075294
@inline _pimd_sqrt3_half(::Type{Float32}) = 0.8660254f0
@inline _pimd_sqrt3_half(::Type{T}) where {T<:AbstractFloat} = T(0.86602540378443864676372317075294)

"""
    _pimd_fft_factors(P::Integer) -> (is_smooth::Bool, n4::Int32, n2::Int32, n3::Int32)

Factor `P = 4^n4 * 2^n2 * 3^n3` (`n2 ∈ {0, 1}`). Returns `is_smooth == true`
iff `P` is `{2, 3}`-smooth (`P = 2^a * 3^b`, covering `1, 2, 3, 4, 6, 8, 9,
12, 16, 18, 24, 27, 32, 36, 48, 64, 72, 96, 128, ...`).
"""
@inline function _pimd_fft_factors(P::Integer)
    rem = Int32(P)
    rem >= Int32(1) || return false, Int32(0), Int32(0), Int32(0)
    n2_tot = Int32(0)
    while (rem & Int32(1)) == Int32(0)
        rem >>= Int32(1)
        n2_tot += Int32(1)
    end
    n3 = Int32(0)
    while rem > Int32(1)
        q = rem ÷ Int32(3)
        rem - Int32(3) * q == Int32(0) || return false, Int32(0), Int32(0), Int32(0)
        rem = q
        n3 += Int32(1)
    end
    return true, n2_tot >> Int32(1), n2_tot & Int32(1), n3
end

"""
    _pimd_twiddle_tables(P::Integer, ::Type{T}=Float64) -> (tw_cos, tw_sin)

Precompute exact length-`P` unit-circle twiddle tables `cos(2π j / P)` and
`sin(2π j / P)` for `j = 0 .. P - 1` using `sincospi` in `Float64`.
"""
function _pimd_twiddle_tables(P::Integer, ::Type{T}=Float64) where {T<:AbstractFloat}
    Pi = Int(P)
    tw_c = Vector{T}(undef, Pi)
    tw_s = Vector{T}(undef, Pi)
    @inbounds for j in 0:(Pi - 1)
        s, c = sincospi(2.0 * j / Pi)
        tw_c[j + 1] = T(c)
        tw_s[j + 1] = T(s)
    end
    return tw_c, tw_s
end

"""
    _pimd_digit_rev(k::Int32, n4::Int32, n2::Int32, n3::Int32) -> Int32

Mixed-radix digit-reversal index `pos(k)` matching DIF stage order
(`n4` radix-4 stages -> `n2` radix-2 stage -> `n3` radix-3 stages).
"""
@inline function _pimd_digit_rev(k::Int32, n4::Int32, n2::Int32, n3::Int32)
    rem = k
    pos = Int32(0)
    for _ in Int32(1):n4
        pos = (pos << Int32(2)) | (rem & Int32(3))
        rem >>= Int32(2)
    end
    if n2 != Int32(0)
        pos = (pos << Int32(1)) | (rem & Int32(1))
        rem >>= Int32(1)
    end
    for _ in Int32(1):n3
        q = rem ÷ Int32(3)
        d = rem - Int32(3) * q
        pos = Int32(3) * pos + d
        rem = q
    end
    return pos
end

# ------------------ Forward DIF Complex FFT (exp(+i 2π j k / P)) ------------------

@inline function _pimd_dif_stage4!(buf_q, base_q::Int32, buf_v, base_v::Int32, s_buf::Int32,
                                   tw_c, tw_s, P::Int32, m::Int32, tw_stride::Int32)
    mh = m >> Int32(2)
    base = Int32(0)
    @inbounds while base < P
        for t in Int32(0):(mh - Int32(1))
            j0 = base + t
            j1 = j0 + mh
            j2 = j1 + mh
            j3 = j2 + mh
            iq0 = base_q + j0 * s_buf; iv0 = base_v + j0 * s_buf
            iq1 = base_q + j1 * s_buf; iv1 = base_v + j1 * s_buf
            iq2 = base_q + j2 * s_buf; iv2 = base_v + j2 * s_buf
            iq3 = base_q + j3 * s_buf; iv3 = base_v + j3 * s_buf

            a0r = buf_q[iq0]; a0i = buf_v[iv0]
            a1r = buf_q[iq1]; a1i = buf_v[iv1]
            a2r = buf_q[iq2]; a2i = buf_v[iv2]
            a3r = buf_q[iq3]; a3i = buf_v[iv3]

            t0r = a0r + a2r; t0i = a0i + a2i
            t1r = a0r - a2r; t1i = a0i - a2i
            t2r = a1r + a3r; t2i = a1i + a3i
            t3r = a1r - a3r; t3i = a1i - a3i

            b0r = t0r + t2r; b0i = t0i + t2i
            b2r = t0r - t2r; b2i = t0i - t2i
            b1r = t1r - t3i; b1i = t1i + t3r
            b3r = t1r + t3i; b3i = t1i - t3r

            buf_q[iq0] = b0r; buf_v[iv0] = b0i
            if t == Int32(0)
                buf_q[iq1] = b1r; buf_v[iv1] = b1i
                buf_q[iq2] = b2r; buf_v[iv2] = b2i
                buf_q[iq3] = b3r; buf_v[iv3] = b3i
            else
                k1 = t * tw_stride
                k2 = k1 + k1
                k3 = k2 + k1
                c1 = tw_c[k1 + Int32(1)]; s1 = tw_s[k1 + Int32(1)]
                c2 = tw_c[k2 + Int32(1)]; s2 = tw_s[k2 + Int32(1)]
                c3 = tw_c[k3 + Int32(1)]; s3 = tw_s[k3 + Int32(1)]
                buf_q[iq1] = fma(b1r, c1, -b1i * s1); buf_v[iv1] = fma(b1r, s1, b1i * c1)
                buf_q[iq2] = fma(b2r, c2, -b2i * s2); buf_v[iv2] = fma(b2r, s2, b2i * c2)
                buf_q[iq3] = fma(b3r, c3, -b3i * s3); buf_v[iv3] = fma(b3r, s3, b3i * c3)
            end
        end
        base += m
    end
    return nothing
end

@inline function _pimd_dif_stage2!(buf_q, base_q::Int32, buf_v, base_v::Int32, s_buf::Int32,
                                   tw_c, tw_s, P::Int32, m::Int32, tw_stride::Int32)
    mh = m >> Int32(1)
    base = Int32(0)
    @inbounds while base < P
        for t in Int32(0):(mh - Int32(1))
            j0 = base + t
            j1 = j0 + mh
            iq0 = base_q + j0 * s_buf; iv0 = base_v + j0 * s_buf
            iq1 = base_q + j1 * s_buf; iv1 = base_v + j1 * s_buf
            a0r = buf_q[iq0]; a0i = buf_v[iv0]
            a1r = buf_q[iq1]; a1i = buf_v[iv1]
            buf_q[iq0] = a0r + a1r; buf_v[iv0] = a0i + a1i
            b1r = a0r - a1r; b1i = a0i - a1i
            if t == Int32(0)
                buf_q[iq1] = b1r; buf_v[iv1] = b1i
            else
                k1 = t * tw_stride
                c1 = tw_c[k1 + Int32(1)]; s1 = tw_s[k1 + Int32(1)]
                buf_q[iq1] = fma(b1r, c1, -b1i * s1); buf_v[iv1] = fma(b1r, s1, b1i * c1)
            end
        end
        base += m
    end
    return nothing
end

@inline function _pimd_dif_stage3!(buf_q, base_q::Int32, buf_v, base_v::Int32, s_buf::Int32,
                                   tw_c, tw_s, P::Int32, m::Int32, mh::Int32, tw_stride::Int32,
                                   ::Type{T}) where {T<:AbstractFloat}
    s3 = _pimd_sqrt3_half(T)
    half_t = T(0.5)
    base = Int32(0)
    @inbounds while base < P
        for t in Int32(0):(mh - Int32(1))
            j0 = base + t
            j1 = j0 + mh
            j2 = j1 + mh
            iq0 = base_q + j0 * s_buf; iv0 = base_v + j0 * s_buf
            iq1 = base_q + j1 * s_buf; iv1 = base_v + j1 * s_buf
            iq2 = base_q + j2 * s_buf; iv2 = base_v + j2 * s_buf
            a0r = buf_q[iq0]; a0i = buf_v[iv0]
            a1r = buf_q[iq1]; a1i = buf_v[iv1]
            a2r = buf_q[iq2]; a2i = buf_v[iv2]
            ur = a1r + a2r; ui = a1i + a2i
            vr = a1r - a2r; vi = a1i - a2i
            mr = fma(-half_t, ur, a0r); mi = fma(-half_t, ui, a0i)
            buf_q[iq0] = a0r + ur; buf_v[iv0] = a0i + ui
            b1r = fma(-s3, vi, mr); b1i = fma( s3, vr, mi)
            b2r = fma( s3, vi, mr); b2i = fma(-s3, vr, mi)
            if t == Int32(0)
                buf_q[iq1] = b1r; buf_v[iv1] = b1i
                buf_q[iq2] = b2r; buf_v[iv2] = b2i
            else
                k1 = t * tw_stride
                k2 = k1 + k1
                c1 = tw_c[k1 + Int32(1)]; s1 = tw_s[k1 + Int32(1)]
                c2 = tw_c[k2 + Int32(1)]; s2 = tw_s[k2 + Int32(1)]
                buf_q[iq1] = fma(b1r, c1, -b1i * s1); buf_v[iv1] = fma(b1r, s1, b1i * c1)
                buf_q[iq2] = fma(b2r, c2, -b2i * s2); buf_v[iv2] = fma(b2r, s2, b2i * c2)
            end
        end
        base += m
    end
    return nothing
end

@inline function _pimd_fft_dif_fwd!(buf_q, base_q::Int32, buf_v, base_v::Int32, s_buf::Int32,
                                    tw_c, tw_s, P::Int32, n4::Int32, n2::Int32, n3::Int32,
                                    ::Type{T}) where {T<:AbstractFloat}
    m = P
    tw_stride = Int32(1)
    for _ in Int32(1):n4
        _pimd_dif_stage4!(buf_q, base_q, buf_v, base_v, s_buf, tw_c, tw_s, P, m, tw_stride)
        m >>= Int32(2)
        tw_stride <<= Int32(2)
    end
    if n2 != Int32(0)
        _pimd_dif_stage2!(buf_q, base_q, buf_v, base_v, s_buf, tw_c, tw_s, P, m, tw_stride)
        m >>= Int32(1)
        tw_stride <<= Int32(1)
    end
    for _ in Int32(1):n3
        mh = m ÷ Int32(3)
        _pimd_dif_stage3!(buf_q, base_q, buf_v, base_v, s_buf, tw_c, tw_s, P, m, mh, tw_stride, T)
        m = mh
        tw_stride *= Int32(3)
    end
    return nothing
end

# ------------------ Inverse DIT Complex FFT (exp(-i 2π j k / P)) ------------------

@inline function _pimd_dit_stage3!(buf_q, base_q::Int32, buf_v, base_v::Int32, s_buf::Int32,
                                   tw_c, tw_s, P::Int32, m::Int32, mh::Int32, tw_stride::Int32,
                                   ::Type{T}) where {T<:AbstractFloat}
    s3 = _pimd_sqrt3_half(T)
    half_t = T(0.5)
    base = Int32(0)
    @inbounds while base < P
        for t in Int32(0):(mh - Int32(1))
            j0 = base + t
            j1 = j0 + mh
            j2 = j1 + mh
            iq0 = base_q + j0 * s_buf; iv0 = base_v + j0 * s_buf
            iq1 = base_q + j1 * s_buf; iv1 = base_v + j1 * s_buf
            iq2 = base_q + j2 * s_buf; iv2 = base_v + j2 * s_buf
            a0r = buf_q[iq0]; a0i = buf_v[iv0]
            x1r = buf_q[iq1]; x1i = buf_v[iv1]
            x2r = buf_q[iq2]; x2i = buf_v[iv2]
            if t == Int32(0)
                a1r = x1r; a1i = x1i
                a2r = x2r; a2i = x2i
            else
                k1 = t * tw_stride
                k2 = k1 + k1
                c1 = tw_c[k1 + Int32(1)]; s1 = tw_s[k1 + Int32(1)]
                c2 = tw_c[k2 + Int32(1)]; s2 = tw_s[k2 + Int32(1)]
                a1r = fma(x1r, c1,  x1i * s1); a1i = fma(x1i, c1, -x1r * s1)
                a2r = fma(x2r, c2,  x2i * s2); a2i = fma(x2i, c2, -x2r * s2)
            end
            ur = a1r + a2r; ui = a1i + a2i
            vr = a1r - a2r; vi = a1i - a2i
            mr = fma(-half_t, ur, a0r); mi = fma(-half_t, ui, a0i)
            buf_q[iq0] = a0r + ur; buf_v[iv0] = a0i + ui
            buf_q[iq1] = fma( s3, vi, mr); buf_v[iv1] = fma(-s3, vr, mi)
            buf_q[iq2] = fma(-s3, vi, mr); buf_v[iv2] = fma( s3, vr, mi)
        end
        base += m
    end
    return nothing
end

@inline function _pimd_dit_stage2!(buf_q, base_q::Int32, buf_v, base_v::Int32, s_buf::Int32,
                                   tw_c, tw_s, P::Int32, m::Int32, mh::Int32, tw_stride::Int32)
    base = Int32(0)
    @inbounds while base < P
        for t in Int32(0):(mh - Int32(1))
            j0 = base + t
            j1 = j0 + mh
            iq0 = base_q + j0 * s_buf; iv0 = base_v + j0 * s_buf
            iq1 = base_q + j1 * s_buf; iv1 = base_v + j1 * s_buf
            a0r = buf_q[iq0]; a0i = buf_v[iv0]
            x1r = buf_q[iq1]; x1i = buf_v[iv1]
            if t == Int32(0)
                a1r = x1r; a1i = x1i
            else
                k1 = t * tw_stride
                c1 = tw_c[k1 + Int32(1)]; s1 = tw_s[k1 + Int32(1)]
                a1r = fma(x1r, c1,  x1i * s1); a1i = fma(x1i, c1, -x1r * s1)
            end
            buf_q[iq0] = a0r + a1r; buf_v[iv0] = a0i + a1i
            buf_q[iq1] = a0r - a1r; buf_v[iv1] = a0i - a1i
        end
        base += m
    end
    return nothing
end

@inline function _pimd_dit_stage4!(buf_q, base_q::Int32, buf_v, base_v::Int32, s_buf::Int32,
                                   tw_c, tw_s, P::Int32, m::Int32, mh::Int32, tw_stride::Int32)
    base = Int32(0)
    @inbounds while base < P
        for t in Int32(0):(mh - Int32(1))
            j0 = base + t
            j1 = j0 + mh
            j2 = j1 + mh
            j3 = j2 + mh
            iq0 = base_q + j0 * s_buf; iv0 = base_v + j0 * s_buf
            iq1 = base_q + j1 * s_buf; iv1 = base_v + j1 * s_buf
            iq2 = base_q + j2 * s_buf; iv2 = base_v + j2 * s_buf
            iq3 = base_q + j3 * s_buf; iv3 = base_v + j3 * s_buf

            a0r = buf_q[iq0]; a0i = buf_v[iv0]
            x1r = buf_q[iq1]; x1i = buf_v[iv1]
            x2r = buf_q[iq2]; x2i = buf_v[iv2]
            x3r = buf_q[iq3]; x3i = buf_v[iv3]
            if t == Int32(0)
                a1r = x1r; a1i = x1i
                a2r = x2r; a2i = x2i
                a3r = x3r; a3i = x3i
            else
                k1 = t * tw_stride
                k2 = k1 + k1
                k3 = k2 + k1
                c1 = tw_c[k1 + Int32(1)]; s1 = tw_s[k1 + Int32(1)]
                c2 = tw_c[k2 + Int32(1)]; s2 = tw_s[k2 + Int32(1)]
                c3 = tw_c[k3 + Int32(1)]; s3 = tw_s[k3 + Int32(1)]
                a1r = fma(x1r, c1,  x1i * s1); a1i = fma(x1i, c1, -x1r * s1)
                a2r = fma(x2r, c2,  x2i * s2); a2i = fma(x2i, c2, -x2r * s2)
                a3r = fma(x3r, c3,  x3i * s3); a3i = fma(x3i, c3, -x3r * s3)
            end

            t0r = a0r + a2r; t0i = a0i + a2i
            t1r = a0r - a2r; t1i = a0i - a2i
            t2r = a1r + a3r; t2i = a1i + a3i
            t3r = a1r - a3r; t3i = a1i - a3i

            buf_q[iq0] = t0r + t2r; buf_v[iv0] = t0i + t2i
            buf_q[iq2] = t0r - t2r; buf_v[iv2] = t0i - t2i
            buf_q[iq1] = t1r + t3i; buf_v[iv1] = t1i - t3r
            buf_q[iq3] = t1r - t3i; buf_v[iv3] = t1i + t3r
        end
        base += m
    end
    return nothing
end

@inline function _pimd_fft_dit_inv!(buf_q, base_q::Int32, buf_v, base_v::Int32, s_buf::Int32,
                                    tw_c, tw_s, P::Int32, n4::Int32, n2::Int32, n3::Int32,
                                    ::Type{T}) where {T<:AbstractFloat}
    m = Int32(1)
    tw_stride = P
    for _ in Int32(1):n3
        mh = m
        m = Int32(3) * m
        tw_stride = tw_stride ÷ Int32(3)
        _pimd_dit_stage3!(buf_q, base_q, buf_v, base_v, s_buf, tw_c, tw_s, P, m, mh, tw_stride, T)
    end
    if n2 != Int32(0)
        mh = m
        m <<= Int32(1)
        tw_stride >>= Int32(1)
        _pimd_dit_stage2!(buf_q, base_q, buf_v, base_v, s_buf, tw_c, tw_s, P, m, mh, tw_stride)
    end
    for _ in Int32(1):n4
        mh = m
        m <<= Int32(2)
        tw_stride >>= Int32(2)
        _pimd_dit_stage4!(buf_q, base_q, buf_v, base_v, s_buf, tw_c, tw_s, P, m, mh, tw_stride)
    end
    return nothing
end

# ------------------ Zero-Extra-Memory In-Place Cycle Permutations ------------------

# Applies A_new[k] = A_old[pos(k)] in-place using only 2 scalar registers.
@inline function _pimd_cycle_permute_fwd!(buf_q, base_q::Int32, buf_v, base_v::Int32, s_buf::Int32,
                                          P::Int32, n4::Int32, n2::Int32, n3::Int32)
    @inbounds for j in Int32(0):(P - Int32(1))
        c = _pimd_digit_rev(j, n4, n2, n3)
        c == j && continue
        is_min = true
        while c != j
            if c < j
                is_min = false
                break
            end
            c = _pimd_digit_rev(c, n4, n2, n3)
        end
        is_min || continue
        tmp_r = buf_q[base_q + j * s_buf]
        tmp_i = buf_v[base_v + j * s_buf]
        curr = j
        nxt = _pimd_digit_rev(curr, n4, n2, n3)
        while nxt != j
            buf_q[base_q + curr * s_buf] = buf_q[base_q + nxt * s_buf]
            buf_v[base_v + curr * s_buf] = buf_v[base_v + nxt * s_buf]
            curr = nxt
            nxt = _pimd_digit_rev(curr, n4, n2, n3)
        end
        buf_q[base_q + curr * s_buf] = tmp_r
        buf_v[base_v + curr * s_buf] = tmp_i
    end
    return nothing
end

# Applies A_new[pos(k)] = A_old[k] in-place using only 2 scalar registers.
@inline function _pimd_cycle_permute_inv!(buf_q, base_q::Int32, buf_v, base_v::Int32, s_buf::Int32,
                                          P::Int32, n4::Int32, n2::Int32, n3::Int32)
    @inbounds for j in Int32(0):(P - Int32(1))
        c = _pimd_digit_rev(j, n4, n2, n3)
        c == j && continue
        is_min = true
        while c != j
            if c < j
                is_min = false
                break
            end
            c = _pimd_digit_rev(c, n4, n2, n3)
        end
        is_min || continue
        prev_r = buf_q[base_q + j * s_buf]
        prev_i = buf_v[base_v + j * s_buf]
        nxt = _pimd_digit_rev(j, n4, n2, n3)
        while nxt != j
            iq = base_q + nxt * s_buf
            iv = base_v + nxt * s_buf
            cur_r = buf_q[iq]; cur_i = buf_v[iv]
            buf_q[iq] = prev_r; buf_v[iv] = prev_i
            prev_r = cur_r; prev_i = cur_i
            nxt = _pimd_digit_rev(nxt, n4, n2, n3)
        end
        buf_q[base_q + j * s_buf] = prev_r
        buf_v[base_v + j * s_buf] = prev_i
    end
    return nothing
end

# ------------------ Standalone In-Place Real Normal-Mode Transforms ------------------

"""
    pimd_nm_fft_forward!(q::AbstractVector{T}, v::AbstractVector{T},
                         tw_c::AbstractVector{T}, tw_s::AbstractVector{T}) -> (q, v)

In-place 2-buffer `O(P log P)` real normal-mode forward transform `(q, v) -> (C' * q, C' * v)`
for any `{2, 3}`-smooth `P = length(q)`, matching [`normal_mode_matrix`](@ref) to machine precision.
"""
function pimd_nm_fft_forward!(q::AbstractVector{T}, v::AbstractVector{T},
                              tw_c::AbstractVector{T}, tw_s::AbstractVector{T}) where {T<:AbstractFloat}
    P = Int32(length(q))
    is_sm, n4, n2, n3 = _pimd_fft_factors(P)
    is_sm || throw(ArgumentError("pimd_nm_fft_forward! requires {2,3}-smooth P; got $P."))
    _pimd_fft_dif_fwd!(q, Int32(1), v, Int32(1), Int32(1), tw_c, tw_s, P, n4, n2, n3, T)
    _pimd_cycle_permute_fwd!(q, Int32(1), v, Int32(1), Int32(1), P, n4, n2, n3)
    inv_sP = inv(sqrt(T(P)))
    inv_s2P = inv(sqrt(T(2) * T(P)))
    half = (P - Int32(1)) >> Int32(1)
    @inbounds begin
        q[1] *= inv_sP
        v[1] *= inv_sP
        for k in Int32(1):half
            pk = P - k
            ar = q[k + Int32(1)]; ai = v[k + Int32(1)]
            br = q[pk + Int32(1)]; bi = v[pk + Int32(1)]
            q[k + Int32(1)]  = inv_s2P * (ar + br)
            q[pk + Int32(1)] = inv_s2P * (ai - bi)
            v[k + Int32(1)]  = inv_s2P * (ai + bi)
            v[pk + Int32(1)] = inv_s2P * (br - ar)
        end
        if (P & Int32(1)) == Int32(0)
            nyq = (P >> Int32(1)) + Int32(1)
            q[nyq] *= inv_sP
            v[nyq] *= inv_sP
        end
    end
    return q, v
end

"""
    pimd_nm_fft_inverse!(q::AbstractVector{T}, v::AbstractVector{T},
                         tw_c::AbstractVector{T}, tw_s::AbstractVector{T}) -> (q, v)

In-place 2-buffer `O(P log P)` real normal-mode inverse transform `(q_nm, v_nm) -> (C * q_nm, C * v_nm)`
for any `{2, 3}`-smooth `P = length(q)`, matching [`normal_mode_matrix`](@ref) to machine precision.
"""
function pimd_nm_fft_inverse!(q::AbstractVector{T}, v::AbstractVector{T},
                              tw_c::AbstractVector{T}, tw_s::AbstractVector{T}) where {T<:AbstractFloat}
    P = Int32(length(q))
    is_sm, n4, n2, n3 = _pimd_fft_factors(P)
    is_sm || throw(ArgumentError("pimd_nm_fft_inverse! requires {2,3}-smooth P; got $P."))
    inv_sP = inv(sqrt(T(P)))
    inv_s2P = inv(sqrt(T(2) * T(P)))
    half = (P - Int32(1)) >> Int32(1)
    @inbounds begin
        q[1] *= inv_sP
        v[1] *= inv_sP
        for k in Int32(1):half
            pk = P - k
            qc = q[k + Int32(1)]; qs = q[pk + Int32(1)]
            vc = v[k + Int32(1)]; vs = v[pk + Int32(1)]
            q[k + Int32(1)]  = inv_s2P * (qc - vs)
            v[k + Int32(1)]  = inv_s2P * (qs + vc)
            q[pk + Int32(1)] = inv_s2P * (qc + vs)
            v[pk + Int32(1)] = inv_s2P * (vc - qs)
        end
        if (P & Int32(1)) == Int32(0)
            nyq = (P >> Int32(1)) + Int32(1)
            q[nyq] *= inv_sP
            v[nyq] *= inv_sP
        end
    end
    _pimd_cycle_permute_inv!(q, Int32(1), v, Int32(1), Int32(1), P, n4, n2, n3)
    _pimd_fft_dit_inv!(q, Int32(1), v, Int32(1), Int32(1), tw_c, tw_s, P, n4, n2, n3, T)
    return q, v
end
