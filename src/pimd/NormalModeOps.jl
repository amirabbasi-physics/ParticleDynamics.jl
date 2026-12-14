# ------------------------------------------------------------------
# Counter-based Philox4x32-10 RNG (strict Float64 & fast-SFU Float32
# paired draws), Marsaglia-Tsang CSVR helper, PBC helpers, and shared
# CPU/GPU 2-buffer normal-mode propagation dim helpers (O(P log P)
# radix-2/3/4 butterfly FFT + 2-buffer general-P matvec fallback).
# ------------------------------------------------------------------

# Self-contained counter-based Philox4x32-10 for graph-safe PIMD RNG.
@inline function _pimd_mulhilo32(a::UInt32, b::UInt32)
    p = UInt64(a) * UInt64(b)
    return (p >> 32) % UInt32, p % UInt32
end

@inline function _pimd_philox_round(c0::UInt32, c1::UInt32, c2::UInt32, c3::UInt32, k0::UInt32, k1::UInt32)
    hi0, lo0 = _pimd_mulhilo32(0xD2511F53, c0)
    hi1, lo1 = _pimd_mulhilo32(0xCD9E8D57, c2)
    return hi1 ⊻ c1 ⊻ k0, lo1, hi0 ⊻ c3 ⊻ k1, lo0
end

@inline function _pimd_philox4x32(c0::UInt32, c1::UInt32, c2::UInt32, c3::UInt32, k0::UInt32, k1::UInt32)
    c0, c1, c2, c3 = _pimd_philox_round(c0, c1, c2, c3, k0, k1)
    for _ in 2:10
        k0 += 0x9E3779B9; k1 += 0xBB67AE85
        c0, c1, c2, c3 = _pimd_philox_round(c0, c1, c2, c3, k0, k1)
    end
    return c0, c1, c2, c3
end

@inline _pimd_open01(::Type{Float32}, u::UInt32) = (Float32(u >> 9) + 0.5f0) * Float32(2.0^-23)
@inline _pimd_open01(::Type{Float64}, hi::UInt32, lo::UInt32) =
    (Float64((UInt64(hi) << 20) | (UInt64(lo) >> 12)) + 0.5) * 2.0^-52

@inline _pimd_bm_lg2(x::Float32) = log2(x)
@inline _pimd_bm_cos(x::Float32) = cos(x)
@inline _pimd_bm_sin(x::Float32) = sin(x)
CUDA.CUDACore.@device_override @inline _pimd_bm_lg2(x::Float32) =
    ccall("llvm.nvvm.lg2.approx.ftz.f", llvmcall, Cfloat, (Cfloat,), x)
CUDA.CUDACore.@device_override @inline _pimd_bm_cos(x::Float32) =
    ccall("llvm.nvvm.cos.approx.ftz.f", llvmcall, Cfloat, (Cfloat,), x)
CUDA.CUDACore.@device_override @inline _pimd_bm_sin(x::Float32) =
    ccall("llvm.nvvm.sin.approx.ftz.f", llvmcall, Cfloat, (Cfloat,), x)

const _PIMD_NEG2_LN2_F32 = Float32(-2.0 * log(2.0))
const _PIMD_TWO_PI_F32   = Float32(2.0 * pi)

@inline function _pimd_normal(::Type{Float32}, seed::UInt64, step::UInt64, i::Int32, stream::UInt32)
    w0, w1, _, _ = _pimd_philox4x32(i % UInt32, stream, step % UInt32, (step >> 32) % UInt32,
                                    seed % UInt32, (seed >> 32) % UInt32)
    u1 = _pimd_open01(Float32, w0); u2 = _pimd_open01(Float32, w1)
    r = Base.sqrt_llvm(max(0.0f0, _PIMD_NEG2_LN2_F32 * _pimd_bm_lg2(u1)))
    return r * _pimd_bm_cos(_PIMD_TWO_PI_F32 * u2)
end

@inline function _pimd_normal(::Type{Float64}, seed::UInt64, step::UInt64, i::Int32, stream::UInt32)
    w0, w1, w2, w3 = _pimd_philox4x32(i % UInt32, stream, step % UInt32, (step >> 32) % UInt32,
                                      seed % UInt32, (seed >> 32) % UInt32)
    u1 = _pimd_open01(Float64, w0, w1); u2 = _pimd_open01(Float64, w2, w3)
    return Base.sqrt_llvm(-2.0 * log(u1)) * cospi(2.0 * u2)
end

# Opt-in / :mixed fast-SFU Float32 Philox draw promoted to T (avoids software FP64 log/cospi).
@inline _pimd_normal(::Type{T}, ::Val{true}, seed::UInt64, step::UInt64, i::Int32, stream::UInt32) where {T<:AbstractFloat} =
    T(_pimd_normal(Float32, seed, step, i, stream))
@inline _pimd_normal(::Type{T}, ::Val{false}, seed::UInt64, step::UInt64, i::Int32, stream::UInt32) where {T<:AbstractFloat} =
    _pimd_normal(T, seed, step, i, stream)

# Paired normal draw for conjugate (cosine, sine) modes:
# FAST=true draws 2 independent N(0,1) from ONE Philox4x32-10 + ONE Float32 SFU lg2/sqrt + cos/sin.
# FAST=false preserves exact per-mode strict-precision Philox streams.
@inline function _pimd_normal2(::Type{T}, ::Val{true}, seed::UInt64, step::UInt64, i::Int32,
                               stream_c::UInt32, ::UInt32) where {T<:AbstractFloat}
    w0, w1, _, _ = _pimd_philox4x32(i % UInt32, stream_c, step % UInt32, (step >> 32) % UInt32,
                                    seed % UInt32, (seed >> 32) % UInt32)
    u1 = _pimd_open01(Float32, w0); u2 = _pimd_open01(Float32, w1)
    r = Base.sqrt_llvm(max(0.0f0, _PIMD_NEG2_LN2_F32 * _pimd_bm_lg2(u1)))
    θ = _PIMD_TWO_PI_F32 * u2
    return T(r * _pimd_bm_cos(θ)), T(r * _pimd_bm_sin(θ))
end

@inline function _pimd_normal2(::Type{T}, ::Val{false}, seed::UInt64, step::UInt64, i::Int32,
                               stream_c::UInt32, stream_s::UInt32) where {T<:AbstractFloat}
    return _pimd_normal(T, seed, step, i, stream_c), _pimd_normal(T, seed, step, i, stream_s)
end

# Marsaglia-Tsang chi-squared(dof) draw from Philox (exact for PILE-G centroid CSVR).
@inline function _pimd_gamma_draw(a::Float64, seed::UInt64, step::UInt64)
    a <= 0.0 && return 0.0
    boost = a < 1.0
    aa = boost ? a + 1.0 : a
    d = aa - 1.0 / 3.0
    c = inv(sqrt(9.0 * d))
    ctr = UInt32(1)
    val = 0.0
    while true
        z = _pimd_normal(Float64, seed, step, Int32(0), UInt32(0x4741_0000) + ctr)
        ctr += UInt32(1)
        v = 1.0 + c * z
        v <= 0.0 && continue
        v3 = v * v * v
        w0, w1, _, _ = _pimd_philox4x32(UInt32(0), UInt32(0x4741_0000) + ctr,
                                        step % UInt32, (step >> 32) % UInt32,
                                        seed % UInt32, (seed >> 32) % UInt32)
        ctr += UInt32(1)
        u = _pimd_open01(Float64, w0, w1)
        z2 = z * z
        if (u < 1.0 - 0.0331 * z2 * z2) || (log(u) < 0.5 * z2 + d * (1.0 - v3 + log(v3)))
            val = d * v3
            break
        end
    end
    if boost
        w0, w1, _, _ = _pimd_philox4x32(UInt32(0), UInt32(0x4741_ffff),
                                        step % UInt32, (step >> 32) % UInt32,
                                        seed % UInt32, (seed >> 32) % UInt32)
        u = _pimd_open01(Float64, w0, w1)
        val *= u^(1.0 / a)
    end
    return val
end

@inline function _pimd_csvr_alpha(K0::Float64, Kbar::Float64, c::Float64, Nf::Int, seed::UInt64, step::UInt64)
    (c >= 1.0 || K0 <= 0.0 || Kbar <= 0.0 || Nf <= 0) && return 1.0
    R1 = _pimd_normal(Float64, seed, step, Int32(0), UInt32(0x4353_5652))
    S = Nf > 1 ? 2.0 * _pimd_gamma_draw(0.5 * (Nf - 1), seed, step) : 0.0
    ratio = (1.0 - c) * Kbar / (Nf * K0)
    a2 = max(0.0, c + ratio * (R1 * R1 + S) + 2.0 * R1 * sqrt(c * ratio))
    sgn = (R1 + sqrt(c * Nf * K0 / ((1.0 - c) * Kbar))) < 0.0 ? -1.0 : 1.0
    return sgn * sqrt(a2)
end

@inline _pimd_box_d(box::NTuple{2,T}, d::Int32) where {T} = d == Int32(1) ? box[1] : box[2]
@inline _pimd_box_d(box::NTuple{3,T}, d::Int32) where {T} =
    d == Int32(1) ? box[1] : (d == Int32(2) ? box[2] : box[3])

@inline function _pimd_mic(dx::T, L::T, invL::T) where {T<:AbstractFloat}
    return isfinite(L) ? dx - L * round(dx * invL) : dx
end

@inline function _pimd_wrap(x::T, L::T, invL::T) where {T<:AbstractFloat}
    if !isfinite(L)
        return x
    end
    h = T(0.5) * L
    y = x - L * round(x * invL)
    y = ifelse(y >= h, y - L, y)
    y = ifelse(y < -h, y + L, y)
    return y
end

@inline _pimd_read_step(step::UInt64) = step
@inline _pimd_read_step(step_dev) = @inbounds step_dev[Int32(1)]

# ------------------ Shared CPU/GPU 2-Buffer FFT Normal-Mode Dim Helpers ------------------

# Forward DIF -> register unpack -> A(dt/2) -> O(dt) -> [PHASE==1: store nm & K0 | PHASE==0: A(dt/2) -> repack -> DIT inv -> wrap]
@inline function _pimd_nm_fft_phase01_dim!(q_arr, v_arr, f_arr, buf_q, base_q::Int32, buf_v, base_v::Int32, s_buf::Int32,
                                           tw_c, tw_s, r11, r12, r21, r22, c1, c2,
                                           i::Int32, d::Int32, P::Int32, n4::Int32, n2::Int32, n3::Int32,
                                           Ld::T, invLd::T, h_kick::T, sigma_v::T, m_i::T,
                                           inv_sP::T, inv_s2P::T, seed::UInt64, step_val::UInt64,
                                           ::Val{DO_KICK}, ::Val{PHASE}, ::Val{FAST_RNG}) where {T<:AbstractFloat,DO_KICK,PHASE,FAST_RNG}
    k0_add = 0.0
    @inbounds begin
        qref = q_arr[i, Int32(1)]
        for j in Int32(0):(P - Int32(1))
            b = j + Int32(1)
            qb = j == Int32(0) ? qref : (qref + _pimd_mic(q_arr[i, b] - qref, Ld, invLd))
            vb = v_arr[i, b]
            DO_KICK && (vb = fma(h_kick, f_arr[i, b], vb))
            buf_q[base_q + j * s_buf] = qb
            buf_v[base_v + j * s_buf] = vb
        end
        _pimd_fft_dif_fwd!(buf_q, base_q, buf_v, base_v, s_buf, tw_c, tw_s, P, n4, n2, n3, T)
        d_hi = ((d - Int32(1)) % UInt32) << UInt32(16)

        # k = 0 (centroid, pos(0) == 0, 1-based mode 1)
        q0 = inv_sP * buf_q[base_q]
        v0 = inv_sP * buf_v[base_v]
        r11_0 = r11[Int32(1)]; r12_0 = r12[Int32(1)]; r21_0 = r21[Int32(1)]; r22_0 = r22[Int32(1)]
        q1 = fma(r11_0, q0, r12_0 * v0)
        v1 = fma(r21_0, q0, r22_0 * v0)
        c2_0 = c2[Int32(1)]
        if c2_0 > zero(T)
            ξ0 = _pimd_normal(T, Val(FAST_RNG), seed, step_val, i, d_hi | UInt32(1))
            v1 = fma(c1[Int32(1)], v1, (c2_0 * sigma_v) * ξ0)
        end
        if PHASE == 1
            q_arr[i, Int32(1)] = q1
            v_arr[i, Int32(1)] = v1
            k0_add = 0.5 * Float64(m_i) * Float64(v1) * Float64(v1)
        else
            q2 = fma(r11_0, q1, r12_0 * v1)
            v2 = fma(r21_0, q1, r22_0 * v1)
            buf_q[base_q] = inv_sP * q2
            buf_v[base_v] = inv_sP * v2
        end

        # Conjugate pairs k = 1 .. floor((P-1)/2)
        half = (P - Int32(1)) >> Int32(1)
        for k in Int32(1):half
            pk = P - k
            p_k  = _pimd_digit_rev(k, n4, n2, n3)
            p_pk = _pimd_digit_rev(pk, n4, n2, n3)
            iq_k  = base_q + p_k  * s_buf; iv_k  = base_v + p_k  * s_buf
            iq_pk = base_q + p_pk * s_buf; iv_pk = base_v + p_pk * s_buf
            ar = buf_q[iq_k];  ai = buf_v[iv_k]
            br = buf_q[iq_pk]; bi = buf_v[iv_pk]
            qc = inv_s2P * (ar + br)
            qs = inv_s2P * (ai - bi)
            vc = inv_s2P * (ai + bi)
            vs = inv_s2P * (br - ar)

            mc = k + Int32(1); ms = pk + Int32(1)
            r11c = r11[mc]; r12c = r12[mc]; r21c = r21[mc]; r22c = r22[mc]
            r11s = r11[ms]; r12s = r12[ms]; r21s = r21[ms]; r22s = r22[ms]
            qc1 = fma(r11c, qc, r12c * vc); vc1 = fma(r21c, qc, r22c * vc)
            qs1 = fma(r11s, qs, r12s * vs); vs1 = fma(r21s, qs, r22s * vs)
            c2c = c2[mc]; c2s = c2[ms]
            if c2c > zero(T) || c2s > zero(T)
                ξc, ξs = _pimd_normal2(T, Val(FAST_RNG), seed, step_val, i,
                                       d_hi | (mc % UInt32), d_hi | (ms % UInt32))
                c2c > zero(T) && (vc1 = fma(c1[mc], vc1, (c2c * sigma_v) * ξc))
                c2s > zero(T) && (vs1 = fma(c1[ms], vs1, (c2s * sigma_v) * ξs))
            end
            if PHASE == 1
                q_arr[i, mc] = qc1; v_arr[i, mc] = vc1
                q_arr[i, ms] = qs1; v_arr[i, ms] = vs1
            else
                qc2 = fma(r11c, qc1, r12c * vc1); vc2 = fma(r21c, qc1, r22c * vc1)
                qs2 = fma(r11s, qs1, r12s * vs1); vs2 = fma(r21s, qs1, r22s * vs1)
                buf_q[iq_k]  = inv_s2P * (qc2 - vs2)
                buf_v[iv_k]  = inv_s2P * (qs2 + vc2)
                buf_q[iq_pk] = inv_s2P * (qc2 + vs2)
                buf_v[iv_pk] = inv_s2P * (vc2 - qs2)
            end
        end

        # Nyquist mode k = P ÷ 2 (even P only)
        if (P & Int32(1)) == Int32(0)
            nyq_k = P >> Int32(1)
            nyq_pos = _pimd_digit_rev(nyq_k, n4, n2, n3)
            iq_n = base_q + nyq_pos * s_buf; iv_n = base_v + nyq_pos * s_buf
            qn = inv_sP * buf_q[iq_n]
            vn = inv_sP * buf_v[iv_n]
            mn = nyq_k + Int32(1)
            r11n = r11[mn]; r12n = r12[mn]; r21n = r21[mn]; r22n = r22[mn]
            qn1 = fma(r11n, qn, r12n * vn)
            vn1 = fma(r21n, qn, r22n * vn)
            c2n = c2[mn]
            if c2n > zero(T)
                ξn = _pimd_normal(T, Val(FAST_RNG), seed, step_val, i, d_hi | (mn % UInt32))
                vn1 = fma(c1[mn], vn1, (c2n * sigma_v) * ξn)
            end
            if PHASE == 1
                q_arr[i, mn] = qn1
                v_arr[i, mn] = vn1
            else
                qn2 = fma(r11n, qn1, r12n * vn1)
                vn2 = fma(r21n, qn1, r22n * vn1)
                buf_q[iq_n] = inv_sP * qn2
                buf_v[iv_n] = inv_sP * vn2
            end
        end

        if PHASE == 0
            _pimd_fft_dit_inv!(buf_q, base_q, buf_v, base_v, s_buf, tw_c, tw_s, P, n4, n2, n3, T)
            for j in Int32(0):(P - Int32(1))
                b = j + Int32(1)
                q_arr[i, b] = _pimd_wrap(buf_q[base_q + j * s_buf], Ld, invLd)
                v_arr[i, b] = buf_v[base_v + j * s_buf]
            end
        end
    end
    return k0_add
end

# PILE-G Phase 2 (FFT): read stored normal modes -> scale centroid by alpha -> A(dt/2) -> repack -> DIT inv -> wrap
@inline function _pimd_nm_fft_phase2_dim!(q_arr, v_arr, buf_q, base_q::Int32, buf_v, base_v::Int32, s_buf::Int32,
                                          tw_c, tw_s, r11, r12, r21, r22,
                                          i::Int32, P::Int32, n4::Int32, n2::Int32, n3::Int32,
                                          Ld::T, invLd::T, alpha_cent::T, inv_sP::T, inv_s2P::T) where {T<:AbstractFloat}
    @inbounds begin
        q0 = q_arr[i, Int32(1)]
        v0 = v_arr[i, Int32(1)] * alpha_cent
        buf_q[base_q] = inv_sP * fma(r11[Int32(1)], q0, r12[Int32(1)] * v0)
        buf_v[base_v] = inv_sP * fma(r21[Int32(1)], q0, r22[Int32(1)] * v0)

        half = (P - Int32(1)) >> Int32(1)
        for k in Int32(1):half
            pk = P - k
            mc = k + Int32(1); ms = pk + Int32(1)
            qc = q_arr[i, mc]; vc = v_arr[i, mc]
            qs = q_arr[i, ms]; vs = v_arr[i, ms]
            qc2 = fma(r11[mc], qc, r12[mc] * vc); vc2 = fma(r21[mc], qc, r22[mc] * vc)
            qs2 = fma(r11[ms], qs, r12[ms] * vs); vs2 = fma(r21[ms], qs, r22[ms] * vs)
            p_k  = _pimd_digit_rev(k, n4, n2, n3)
            p_pk = _pimd_digit_rev(pk, n4, n2, n3)
            buf_q[base_q + p_k  * s_buf] = inv_s2P * (qc2 - vs2)
            buf_v[base_v + p_k  * s_buf] = inv_s2P * (qs2 + vc2)
            buf_q[base_q + p_pk * s_buf] = inv_s2P * (qc2 + vs2)
            buf_v[base_v + p_pk * s_buf] = inv_s2P * (vc2 - qs2)
        end

        if (P & Int32(1)) == Int32(0)
            nyq_k = P >> Int32(1)
            mn = nyq_k + Int32(1)
            qn = q_arr[i, mn]; vn = v_arr[i, mn]
            nyq_pos = _pimd_digit_rev(nyq_k, n4, n2, n3)
            buf_q[base_q + nyq_pos * s_buf] = inv_sP * fma(r11[mn], qn, r12[mn] * vn)
            buf_v[base_v + nyq_pos * s_buf] = inv_sP * fma(r21[mn], qn, r22[mn] * vn)
        end

        _pimd_fft_dit_inv!(buf_q, base_q, buf_v, base_v, s_buf, tw_c, tw_s, P, n4, n2, n3, T)
        for j in Int32(0):(P - Int32(1))
            b = j + Int32(1)
            q_arr[i, b] = _pimd_wrap(buf_q[base_q + j * s_buf], Ld, invLd)
            v_arr[i, b] = buf_v[base_v + j * s_buf]
        end
    end
    return nothing
end

# General-P (non-smooth) 2-buffer matvec fallback for all PHASE in (0, 1, 2).
@inline function _pimd_nm_matvec_dim!(q_arr, v_arr, f_arr, buf_q, base_q::Int32, buf_v, base_v::Int32, s_buf::Int32,
                                      C_c, r11, r12, r21, r22, c1, c2,
                                      i::Int32, d::Int32, P::Int32, Ld::T, invLd::T,
                                      h_kick::T, sigma_v::T, m_i::T, alpha_cent::T,
                                      seed::UInt64, step_val::UInt64,
                                      ::Val{DO_KICK}, ::Val{PHASE}, ::Val{FAST_RNG}) where {T<:AbstractFloat,DO_KICK,PHASE,FAST_RNG}
    k0_add = 0.0
    @inbounds begin
        if PHASE == 2
            for k in Int32(1):P
                qk = q_arr[i, k]
                vk = v_arr[i, k]
                k == Int32(1) && (vk *= alpha_cent)
                j = k - Int32(1)
                buf_q[base_q + j * s_buf] = fma(r11[k], qk, r12[k] * vk)
                buf_v[base_v + j * s_buf] = fma(r21[k], qk, r22[k] * vk)
            end
            for b in Int32(1):P
                qb = zero(T); vb = zero(T)
                for k in Int32(1):P
                    cbk = C_c[b, k]
                    j = k - Int32(1)
                    qb = fma(cbk, buf_q[base_q + j * s_buf], qb)
                    vb = fma(cbk, buf_v[base_v + j * s_buf], vb)
                end
                q_arr[i, b] = _pimd_wrap(qb, Ld, invLd)
                v_arr[i, b] = vb
            end
        else
            qref = q_arr[i, Int32(1)]
            for b in Int32(1):P
                j = b - Int32(1)
                qb = b == Int32(1) ? qref : (qref + _pimd_mic(q_arr[i, b] - qref, Ld, invLd))
                vb = v_arr[i, b]
                DO_KICK && (vb = fma(h_kick, f_arr[i, b], vb))
                buf_q[base_q + j * s_buf] = qb
                buf_v[base_v + j * s_buf] = vb
            end
            d_hi = ((d - Int32(1)) % UInt32) << UInt32(16)
            for k in Int32(1):P
                qk = zero(T); vk = zero(T)
                for b in Int32(1):P
                    cbk = C_c[b, k]
                    j = b - Int32(1)
                    qk = fma(cbk, buf_q[base_q + j * s_buf], qk)
                    vk = fma(cbk, buf_v[base_v + j * s_buf], vk)
                end
                q1 = fma(r11[k], qk, r12[k] * vk)
                v1 = fma(r21[k], qk, r22[k] * vk)
                c2k = c2[k]
                if c2k > zero(T)
                    ξ = _pimd_normal(T, Val(FAST_RNG), seed, step_val, i, d_hi | (k % UInt32))
                    v1 = fma(c1[k], v1, (c2k * sigma_v) * ξ)
                end
                if PHASE == 1
                    q_arr[i, k] = q1
                    v_arr[i, k] = v1
                    k == Int32(1) && (k0_add = 0.5 * Float64(m_i) * Float64(v1) * Float64(v1))
                else
                    # 2-buffer Phase 0: stash normal modes in (q_arr, v_arr) before inverse matvec.
                    q_arr[i, k] = fma(r11[k], q1, r12[k] * v1)
                    v_arr[i, k] = fma(r21[k], q1, r22[k] * v1)
                end
            end
            if PHASE == 0
                for k in Int32(1):P
                    j = k - Int32(1)
                    buf_q[base_q + j * s_buf] = q_arr[i, k]
                    buf_v[base_v + j * s_buf] = v_arr[i, k]
                end
                for b in Int32(1):P
                    qb = zero(T); vb = zero(T)
                    for k in Int32(1):P
                        cbk = C_c[b, k]
                        j = k - Int32(1)
                        qb = fma(cbk, buf_q[base_q + j * s_buf], qb)
                        vb = fma(cbk, buf_v[base_v + j * s_buf], vb)
                    end
                    q_arr[i, b] = _pimd_wrap(qb, Ld, invLd)
                    v_arr[i, b] = vb
                end
            end
        end
    end
    return k0_add
end
