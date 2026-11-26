# =========================
#   Influence functions and virial coefficients (GPU kernels)
# =========================
# All coefficients live on the R2C half spectrum `(K₁÷2+1, K₂, K₃)`.
# `G[m]` multiplies the transformed charge grid (it contains C/V) and
# `Vc[ab, m] = −∂G/∂ε_ab` at fixed fractional coordinates, so the global
# reciprocal virial is `W_ab = ½ Σ_m w_m |b̂_m|² Vc[ab, m]`.
#
# Off-diagonal virial coefficients that involve a Nyquist index are set to zero
# (the ±K/2 choices are equivalent modes, and their average carries no shear).

@inline function _mode_indices(idx::Int32, K1h::Int32, K2::Int32)
    z = idx - Int32(1)
    m1 = z % K1h
    rest = z ÷ K1h
    m2 = rest % K2
    m3 = rest ÷ K2
    return m1, m2, m3
end

@inline _signed(m::Int32, K::Int32) = m <= (K >> Int32(1)) ? m : m - K
@inline _is_nyquist(m::Int32, K::Int32) = iseven(K) && m == (K >> Int32(1))

# Unified zero-mode, trace-virial, and full-6-virial writers shared by all three influence kernels.
@inline function _zero_influence_mode!(G, Vc, idx::Int32, ::Val{VMODE}) where {VMODE}
    @inbounds begin
        G[idx] = zero(eltype(G))
        if VMODE === :trace
            z = zero(eltype(Vc))
            Vc[1, idx] = z; Vc[2, idx] = z; Vc[3, idx] = z
        elseif VMODE === :full
            z = zero(eltype(Vc))
            for c in 1:6
                Vc[c, idx] = z
            end
        end
    end
    return nothing
end

@inline function _store_virial_trace!(G, Vc, idx::Int32, Gm, t3)
    @inbounds begin
        G[idx] = Gm
        Vc[1, idx] = t3; Vc[2, idx] = t3; Vc[3, idx] = t3
    end
    return nothing
end

@inline function _store_virial_full!(Vc, idx::Int32, v1, v2, v3, v4, v5, v6,
                                     ny1::Bool, ny2::Bool, ny3::Bool)
    z = zero(eltype(Vc))
    @inbounds begin
        Vc[1, idx] = v1
        Vc[2, idx] = v2
        Vc[3, idx] = v3
        Vc[4, idx] = (ny1 | ny2) ? z : v4
        Vc[5, idx] = (ny1 | ny3) ? z : v5
        Vc[6, idx] = (ny2 | ny3) ? z : v6
    end
    return nothing
end

@inline function _store_virial!(Vc, idx::Int32, Gm, c, kx, ky, kz, ny1::Bool, ny2::Bool, ny3::Bool)
    return _store_virial_full!(Vc, idx,
                               Gm + c * kx * kx, Gm + c * ky * ky, Gm + c * kz * kz,
                               c * kx * ky, c * kx * kz, c * ky * kz,
                               ny1, ny2, ny3)
end

@inline function _accum_sym6(a1, a2, a3, a4, a5, a6, h, q1, q2, q3)
    return (muladd(h, q1 * q1, a1), muladd(h, q2 * q2, a2), muladd(h, q3 * q3, a3),
            muladd(h, q1 * q2, a4), muladd(h, q1 * q3, a5), muladd(h, q2 * q3, a6))
end

# SPME / ESP deconvolution: G = (C/V) g(k) D₁D₂D₃, −∂G/∂ε_ab = G δ_ab + (C/V) D g′(k)/k k_a k_b.
function _influence_ewald_kernel!(G, Vc, D1, D2, D3, K1::Int32, K2::Int32, K3::Int32,
                                  box, C::Float64, spectral, ::Type{R}, ::Val{VMODE}) where {R,VMODE}
    L1, L2, L3 = map(R, Definitions.box_lengths(box, Val(3)))
    CoverV = R(C) / (L1 * L2 * L3)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    K1h = (K1 >> Int32(1)) + Int32(1)
    idx > K1h * K2 * K3 && return
    @inbounds begin
        m1, m2, m3 = _mode_indices(idx, K1h, K2)
        s1 = m1; s2 = _signed(m2, K2); s3 = _signed(m3, K3)
        if (s1 == Int32(0)) & (s2 == Int32(0)) & (s3 == Int32(0))
            _zero_influence_mode!(G, Vc, idx, Val(VMODE))
            return
        end
        kx = (R(2pi) / L1) * R(s1)
        ky = (R(2pi) / L2) * R(s2)
        kz = (R(2pi) / L3) * R(s3)
        k2 = muladd(kx, kx, muladd(ky, ky, kz * kz))
        k = sqrt(k2)
        D = R(D1[m1 + Int32(1)]) * R(D2[m2 + Int32(1)]) * R(D3[m3 + Int32(1)])
        if VMODE === :none
            G[idx] = CoverV * spectral_g_only(spectral, k) * D
        elseif VMODE === :trace
            g, gpk = spectral_g(spectral, k)
            cD = CoverV * D
            Gm = cD * g
            _store_virial_trace!(G, Vc, idx, Gm, muladd(cD * gpk * k2, R(1 / 3), Gm))
        else
            g, gpk = spectral_g(spectral, k)
            cD = CoverV * D
            Gm = cD * g
            G[idx] = Gm
            _store_virial!(Vc, idx, Gm, cD * gpk, kx, ky, kz,
                           _is_nyquist(m1, K1), _is_nyquist(m2, K2), _is_nyquist(m3, K3))
        end
    end
    return
end

# Optimal influence functions (Hockney–Eastwood; Ballenegger, Cerdà & Holm 2012)
# with alias sums |n_d| ≤ nmax, accumulated in R:
#   AD: G = Σ U² g k_n² / (Σ U² · Σ U² k_n²)
#   ik: G = Σ U² g (D̃·k_n) / (|D̃|² (Σ U²)²),  D̃ = k with Nyquist components zeroed
# Virial modes (`VMODE`): :none (G only), :trace (G + Vc[1:3] = tr/3), :full (G + Vc[1:6]).
function _influence_alias_kernel!(G, Vc, U1t, U2t, U3t, K1::Int32, K2::Int32, K3::Int32,
                                  box, C::Float64, spectral, nmax::Int32, ::Val{IK},
                                  ::Type{R}, ::Val{VMODE}) where {IK,R,VMODE}
    L1, L2, L3 = map(R, Definitions.box_lengths(box, Val(3)))
    CoverV = R(C) / (L1 * L2 * L3)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    K1h = (K1 >> Int32(1)) + Int32(1)
    idx > K1h * K2 * K3 && return
    @inbounds begin
        m1, m2, m3 = _mode_indices(idx, K1h, K2)
        s1 = m1; s2 = _signed(m2, K2); s3 = _signed(m3, K3)
        ny1 = _is_nyquist(m1, K1); ny2 = _is_nyquist(m2, K2); ny3 = _is_nyquist(m3, K3)
        inv1 = R(2pi) / L1; inv2 = R(2pi) / L2; inv3 = R(2pi) / L3
        kx = inv1 * R(s1); ky = inv2 * R(s2); kz = inv3 * R(s3)
        dx = ny1 ? zero(R) : kx; dy = ny2 ? zero(R) : ky; dz = ny3 ? zero(R) : kz
        d2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
        zero_mode = (s1 == Int32(0)) & (s2 == Int32(0)) & (s3 == Int32(0))
        if zero_mode | (IK & (d2 == zero(R)))
            _zero_influence_mode!(G, Vc, idx, Val(VMODE))
            return
        end

        # Separable B = (Σ U1²)(Σ U2²)(Σ U3²) — saves an inner-loop register and FMA
        B1 = zero(R); B2 = zero(R); B3 = zero(R)
        for n in -nmax:nmax
            u1 = R(U1t[n + nmax + Int32(1), m1 + Int32(1)])
            u2 = R(U2t[n + nmax + Int32(1), m2 + Int32(1)])
            u3 = R(U3t[n + nmax + Int32(1), m3 + Int32(1)])
            B1 = muladd(u1, u1, B1)
            B2 = muladd(u2, u2, B2)
            B3 = muladd(u3, u3, B3)
        end
        B = B1 * B2 * B3

        A = zero(R); Cc = zero(R); atr = zero(R)
        a1 = zero(R); a2 = zero(R); a3 = zero(R); a4 = zero(R); a5 = zero(R); a6 = zero(R)
        c1 = zero(R); c2 = zero(R); c3 = zero(R); c4 = zero(R); c5 = zero(R); c6 = zero(R)

        for n1 in -nmax:nmax
            u1 = R(U1t[n1 + nmax + Int32(1), m1 + Int32(1)])
            u1sq = u1 * u1
            q1 = inv1 * R(s1 + K1 * n1)
            q1sq = q1 * q1
            for n2 in -nmax:nmax
                u2 = R(U2t[n2 + nmax + Int32(1), m2 + Int32(1)])
                u12sq = u1sq * (u2 * u2)
                q2 = inv2 * R(s2 + K2 * n2)
                qq12 = muladd(q2, q2, q1sq)
                for n3 in -nmax:nmax
                    u3 = R(U3t[n3 + nmax + Int32(1), m3 + Int32(1)])
                    U2tot = u12sq * (u3 * u3)
                    q3 = inv3 * R(s3 + K3 * n3)
                    qq = muladd(q3, q3, qq12)
                    qq == zero(R) && continue
                    k = sqrt(qq)
                    if VMODE === :none
                        g = spectral_g_only(spectral, k)
                        if IK
                            dq = muladd(dx, q1, muladd(dy, q2, dz * q3))
                            A = muladd(U2tot * dq, g, A)
                        else
                            u2qq = U2tot * qq
                            A = muladd(u2qq, g, A)
                            Cc += u2qq
                        end
                    elseif VMODE === :trace
                        g, gpk = spectral_g(spectral, k)
                        if IK
                            dq = muladd(dx, q1, muladd(dy, q2, dz * q3))
                            u2dq = U2tot * dq
                            A = muladd(u2dq, g, A)
                            atr = muladd(u2dq * qq, gpk, atr)
                        else
                            u2qq = U2tot * qq
                            A = muladd(u2qq, g, A)
                            Cc += u2qq
                            atr = muladd(u2qq * qq, gpk, atr)
                        end
                    else
                        g, gpk = spectral_g(spectral, k)
                        if IK
                            dq = muladd(dx, q1, muladd(dy, q2, dz * q3))
                            A = muladd(U2tot * dq, g, A)
                            h = U2tot * gpk * dq
                            ug = U2tot * g
                            a1 += muladd(h, q1 * q1, ug * R(2) * dx * q1)
                            a2 += muladd(h, q2 * q2, ug * R(2) * dy * q2)
                            a3 += muladd(h, q3 * q3, ug * R(2) * dz * q3)
                            a4 += muladd(h, q1 * q2, ug * muladd(dx, q2, q1 * dy))
                            a5 += muladd(h, q1 * q3, ug * muladd(dx, q3, q1 * dz))
                            a6 += muladd(h, q2 * q3, ug * muladd(dy, q3, q2 * dz))
                        else
                            u2qq = U2tot * qq
                            A = muladd(u2qq, g, A)
                            Cc += u2qq
                            h = U2tot * muladd(gpk, qq, R(2) * g)
                            a1, a2, a3, a4, a5, a6 = _accum_sym6(a1, a2, a3, a4, a5, a6, h, q1, q2, q3)
                            c1, c2, c3, c4, c5, c6 = _accum_sym6(c1, c2, c3, c4, c5, c6, R(2) * U2tot, q1, q2, q3)
                        end
                    end
                end
            end
        end

        den = IK ? (d2 * B * B) : (B * Cc)
        if VMODE === :none
            G[idx] = CoverV * A / den
        elseif VMODE === :trace
            f = CoverV / den
            Gm = f * A
            _store_virial_trace!(G, Vc, idx, Gm, muladd(f * atr, R(1 / 3), Gm))
        else
            f = CoverV / den
            Gm = f * A
            G[idx] = Gm
            if IK
                r = CoverV * A / (B * B) * R(2) / (d2 * d2)
                _store_virial_full!(Vc, idx,
                                    Gm + f * a1 - r * dx * dx, Gm + f * a2 - r * dy * dy, Gm + f * a3 - r * dz * dz,
                                    f * a4 - r * dx * dy, f * a5 - r * dx * dz, f * a6 - r * dy * dz,
                                    ny1, ny2, ny3)
            else
                r = Gm / Cc
                _store_virial_full!(Vc, idx,
                                    Gm + f * a1 - r * c1, Gm + f * a2 - r * c2, Gm + f * a3 - r * c3,
                                    f * a4 - r * c4, f * a5 - r * c5, f * a6 - r * c6,
                                    ny1, ny2, ny3)
            end
        end
    end
    return
end

@inline function _c2fast_term(st, U2tot::Float32, q1::Float32, q2::Float32, q3::Float32,
                              qq::Float32, spectral, ::Val{VMODE}) where {VMODE}
    if VMODE === :none
        A, Cc = st
        gk2 = spectral_ad_none(spectral, qq)
        return (muladd(U2tot, gk2, A), muladd(U2tot, qq, Cc))
    elseif VMODE === :trace
        A, Cc, atr = st
        gk2, gpk4 = spectral_ad_trace(spectral, qq)
        return (muladd(U2tot, gk2, A), muladd(U2tot, qq, Cc), muladd(U2tot, gpk4, atr))
    else
        A, Cc, a1, a2, a3, a4, a5, a6, c1, c2, c3, c4, c5, c6 = st
        gk2, t = spectral_ad_full(spectral, qq)
        A = muladd(U2tot, gk2, A)
        Cc = muladd(U2tot, qq, Cc)
        a1, a2, a3, a4, a5, a6 = _accum_sym6(a1, a2, a3, a4, a5, a6, U2tot * t, q1, q2, q3)
        c1, c2, c3, c4, c5, c6 = _accum_sym6(c1, c2, c3, c4, c5, c6, 2.0f0 * U2tot, q1, q2, q3)
        return (A, Cc, a1, a2, a3, a4, a5, a6, c1, c2, c3, c4, c5, c6)
    end
end

@inline function _c2fast_n3(st, u12sq::Float32, q1::Float32, q2::Float32, qq12::Float32,
                            u3_msq::Float32, u3_0sq::Float32, u3_psq::Float32,
                            q3m::Float32, q30::Float32, q3p::Float32, spectral, ::Val{VMODE}) where {VMODE}
    st = _c2fast_term(st, u12sq * u3_msq, q1, q2, q3m, muladd(q3m, q3m, qq12), spectral, Val(VMODE))
    st = _c2fast_term(st, u12sq * u3_0sq, q1, q2, q30, muladd(q30, q30, qq12), spectral, Val(VMODE))
    st = _c2fast_term(st, u12sq * u3_psq, q1, q2, q3p, muladd(q3p, q3p, qq12), spectral, Val(VMODE))
    return st
end

# Fast Float32 C²-ESP AD alias kernel: preloaded U1/U2/U3 in registers, unrolled 27-term
# {-1,0,+1}³ core + gated 12-term symmetric Nyquist-partner |n|=2 faces (zero divisions in
# :none and :trace, < 5e-7 relative error vs exact Float64 alias_order = 2 on all meshes).
function _influence_alias_c2fast_kernel!(G, Vc, U1t, U2t, U3t, K1::Int32, K2::Int32, K3::Int32,
                                         box, C::Float64, spectral, ::Val{VMODE}) where {VMODE}
    L1, L2, L3 = map(Float32, Definitions.box_lengths(box, Val(3)))
    CoverV = Float32(C) / (L1 * L2 * L3)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    K1h = (K1 >> Int32(1)) + Int32(1)
    idx > K1h * K2 * K3 && return
    @inbounds begin
        m1, m2, m3 = _mode_indices(idx, K1h, K2)
        s1 = m1; s2 = _signed(m2, K2); s3 = _signed(m3, K3)
        if (s1 == Int32(0)) & (s2 == Int32(0)) & (s3 == Int32(0))
            _zero_influence_mode!(G, Vc, idx, Val(VMODE))
            return
        end

        inv1 = Float32(2pi) / L1; inv2 = Float32(2pi) / L2; inv3 = Float32(2pi) / L3
        dk1 = inv1 * Float32(K1); dk2 = inv2 * Float32(K2); dk3 = inv3 * Float32(K3)
        kx = inv1 * Float32(s1);  ky = inv2 * Float32(s2);  kz = inv3 * Float32(s3)

        # U tables have nmax = 2: row 1->n=-2, 2->n=-1, 3->n=0, 4->n=+1, 5->n=+2
        c1i = m1 + Int32(1); c2i = m2 + Int32(1); c3i = m3 + Int32(1)
        u1_m = U1t[Int32(2), c1i]; u1_0 = U1t[Int32(3), c1i]; u1_p = U1t[Int32(4), c1i]
        u2_m = U2t[Int32(2), c2i]; u2_0 = U2t[Int32(3), c2i]; u2_p = U2t[Int32(4), c2i]
        u3_m = U3t[Int32(2), c3i]; u3_0 = U3t[Int32(3), c3i]; u3_p = U3t[Int32(4), c3i]
        u1_msq = u1_m * u1_m; u1_0sq = u1_0 * u1_0; u1_psq = u1_p * u1_p
        u2_msq = u2_m * u2_m; u2_0sq = u2_0 * u2_0; u2_psq = u2_p * u2_p
        u3_msq = u3_m * u3_m; u3_0sq = u3_0 * u3_0; u3_psq = u3_p * u3_p

        u1_ex = U1t[Int32(1), c1i]
        u2_ex = s2 >= Int32(0) ? U2t[Int32(1), c2i] : U2t[Int32(5), c2i]
        u3_ex = s3 >= Int32(0) ? U3t[Int32(1), c3i] : U3t[Int32(5), c3i]
        u1_exsq = u1_ex * u1_ex; u2_exsq = u2_ex * u2_ex; u3_exsq = u3_ex * u3_ex
        B = (u1_msq + u1_0sq + u1_psq + u1_exsq) *
            (u2_msq + u2_0sq + u2_psq + u2_exsq) *
            (u3_msq + u3_0sq + u3_psq + u3_exsq)

        st = if VMODE === :none
            (0.0f0, 0.0f0)
        elseif VMODE === :trace
            (0.0f0, 0.0f0, 0.0f0)
        else
            (0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0,
             0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0)
        end

        q3m = kz - dk3; q30 = kz; q3p = kz + dk3
        # Core 27-term {-1, 0, +1}³ loop (zero global U reads)
        for i1 in Int32(-1):Int32(1)
            u1sq = i1 == Int32(-1) ? u1_msq : (i1 == Int32(0) ? u1_0sq : u1_psq)
            q1 = muladd(Float32(i1), dk1, kx)
            q1sq = q1 * q1
            for i2 in Int32(-1):Int32(1)
                u2sq = i2 == Int32(-1) ? u2_msq : (i2 == Int32(0) ? u2_0sq : u2_psq)
                q2 = muladd(Float32(i2), dk2, ky)
                st = _c2fast_n3(st, u1sq * u2sq, q1, q2, muladd(q2, q2, q1sq),
                                u3_msq, u3_0sq, u3_psq, q3m, q30, q3p, spectral, Val(VMODE))
            end
        end

        # Gated symmetric Nyquist-partner |n| = 2 faces (only active near Brillouin boundary)
        if u1_exsq > 1.0f-9
            q1e = kx - 2.0f0 * dk1; q1esq = q1e * q1e
            u2nsq = s2 >= Int32(0) ? u2_msq : u2_psq
            q2n   = s2 >= Int32(0) ? (ky - dk2) : (ky + dk2)
            u3nsq = s3 >= Int32(0) ? u3_msq : u3_psq
            q3n   = s3 >= Int32(0) ? q3m : q3p
            q20sq = muladd(ky, ky, q1esq); q2nsq = muladd(q2n, q2n, q1esq)
            st = _c2fast_term(st, u1_exsq * u2_0sq * u3_0sq, q1e, ky,  q30, muladd(q30, q30, q20sq), spectral, Val(VMODE))
            st = _c2fast_term(st, u1_exsq * u2_0sq * u3nsq,  q1e, ky,  q3n, muladd(q3n, q3n, q20sq), spectral, Val(VMODE))
            st = _c2fast_term(st, u1_exsq * u2nsq  * u3_0sq, q1e, q2n, q30, muladd(q30, q30, q2nsq), spectral, Val(VMODE))
            st = _c2fast_term(st, u1_exsq * u2nsq  * u3nsq,  q1e, q2n, q3n, muladd(q3n, q3n, q2nsq), spectral, Val(VMODE))
        end
        if u2_exsq > 1.0f-9
            q2e = s2 >= Int32(0) ? (ky - 2.0f0 * dk2) : (ky + 2.0f0 * dk2)
            q2esq = q2e * q2e
            q1n = kx - dk1
            u3nsq = s3 >= Int32(0) ? u3_msq : u3_psq
            q3n   = s3 >= Int32(0) ? q3m : q3p
            q10sq = muladd(kx, kx, q2esq); q1nsq = muladd(q1n, q1n, q2esq)
            st = _c2fast_term(st, u1_0sq * u2_exsq * u3_0sq, kx,  q2e, q30, muladd(q30, q30, q10sq), spectral, Val(VMODE))
            st = _c2fast_term(st, u1_0sq * u2_exsq * u3nsq,  kx,  q2e, q3n, muladd(q3n, q3n, q10sq), spectral, Val(VMODE))
            st = _c2fast_term(st, u1_msq * u2_exsq * u3_0sq, q1n, q2e, q30, muladd(q30, q30, q1nsq), spectral, Val(VMODE))
            st = _c2fast_term(st, u1_msq * u2_exsq * u3nsq,  q1n, q2e, q3n, muladd(q3n, q3n, q1nsq), spectral, Val(VMODE))
        end
        if u3_exsq > 1.0f-9
            q3e = s3 >= Int32(0) ? (kz - 2.0f0 * dk3) : (kz + 2.0f0 * dk3)
            q3esq = q3e * q3e
            q1n = kx - dk1
            u2nsq = s2 >= Int32(0) ? u2_msq : u2_psq
            q2n   = s2 >= Int32(0) ? (ky - dk2) : (ky + dk2)
            q10sq = muladd(kx, kx, q3esq); q1nsq = muladd(q1n, q1n, q3esq)
            st = _c2fast_term(st, u1_0sq * u2_0sq * u3_exsq, kx,  ky,  q3e, muladd(ky,  ky,  q10sq), spectral, Val(VMODE))
            st = _c2fast_term(st, u1_0sq * u2nsq  * u3_exsq, kx,  q2n, q3e, muladd(q2n, q2n, q10sq), spectral, Val(VMODE))
            st = _c2fast_term(st, u1_msq * u2_0sq * u3_exsq, q1n, ky,  q3e, muladd(ky,  ky,  q1nsq), spectral, Val(VMODE))
            st = _c2fast_term(st, u1_msq * u2nsq  * u3_exsq, q1n, q2n, q3e, muladd(q2n, q2n, q1nsq), spectral, Val(VMODE))
        end

        if VMODE === :none
            A, Cc = st
            G[idx] = CoverV * A / (B * Cc)
        elseif VMODE === :trace
            A, Cc, atr = st
            f = CoverV / (B * Cc)
            Gm = f * A
            _store_virial_trace!(G, Vc, idx, Gm, muladd(f * atr, Float32(1 / 3), Gm))
        else
            A, Cc, a1, a2, a3, a4, a5, a6, c1, c2, c3, c4, c5, c6 = st
            f = CoverV / (B * Cc)
            Gm = f * A
            r = Gm / Cc
            G[idx] = Gm
            _store_virial_full!(Vc, idx,
                                Gm + f * a1 - r * c1, Gm + f * a2 - r * c2, Gm + f * a3 - r * c3,
                                f * a4 - r * c4, f * a5 - r * c5, f * a6 - r * c6,
                                _is_nyquist(m1, K1), _is_nyquist(m2, K2), _is_nyquist(m3, K3))
        end
    end
    return
end

function _launch_influence_ewald!(G, Vc, D1, D2, D3, K1::Int32, K2::Int32, K3::Int32,
                                  geom, C::Float64, spectral, ::Type{R}, ::Val{VMODE},
                                  launch::Bool, threads::Int, blocks::Int) where {R,VMODE}
    k = @cuda launch=false _influence_ewald_kernel!(G, Vc, D1, D2, D3, K1, K2, K3, geom, C, spectral, R, Val(VMODE))
    launch && k(G, Vc, D1, D2, D3, K1, K2, K3, geom, C, spectral, R, Val(VMODE); threads, blocks)
    return nothing
end

function _launch_influence_alias!(G, Vc, U1, U2, U3, K1::Int32, K2::Int32, K3::Int32,
                                  geom, C::Float64, spectral, nmax::Int32, ::Val{IK},
                                  ::Type{R}, ::Val{VMODE}, launch::Bool, threads::Int, blocks::Int) where {IK,R,VMODE}
    k = @cuda launch=false _influence_alias_kernel!(G, Vc, U1, U2, U3, K1, K2, K3, geom, C, spectral, nmax, Val(IK), R, Val(VMODE))
    launch && k(G, Vc, U1, U2, U3, K1, K2, K3, geom, C, spectral, nmax, Val(IK), R, Val(VMODE); threads, blocks)
    return nothing
end

function _launch_influence_c2fast!(G, Vc, U1, U2, U3, K1::Int32, K2::Int32, K3::Int32,
                                   geom, C::Float64, spectral, ::Val{VMODE},
                                   launch::Bool, threads::Int, blocks::Int) where {VMODE}
    k = @cuda launch=false _influence_alias_c2fast_kernel!(G, Vc, U1, U2, U3, K1, K2, K3, geom, C, spectral, Val(VMODE))
    launch && k(G, Vc, U1, U2, U3, K1, K2, K3, geom, C, spectral, Val(VMODE); threads, blocks)
    return nothing
end
