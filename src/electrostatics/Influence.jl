# =========================
#   Influence functions and virial coefficients (GPU setup kernels)
# =========================
# All coefficients live on the R2C half spectrum `(K₁÷2+1, K₂, K₃)`. Host setup
# (`compute_influence!`) evaluates in Float64 and casts to the solver precision;
# device refreshes (`device_influence!`) run in the solver precision `R` with
# specialized virial modes (`:none`, `:trace`, `:full`).
# `G[m]` multiplies the transformed charge grid (it contains C/V) and
# `Vc[ab, m] = −∂G/∂ε_ab` at fixed fractional coordinates, so the global
# reciprocal virial is `W_ab = ½ Σ_m w_m |b̂_m|² Vc[ab, m]`.
#
# Off-diagonal virial coefficients that involve a Nyquist index are set to zero
# (the ±K/2 choices are equivalent modes, and their average carries no shear).

# Native Float32 Coulomb spectral tables for fast device refreshes (no Float64 quadrature
# fallback compiled into PTX; tables are sized down to 0.70× the initial box).
struct FastGaussianSpectral32
    inv_4a2::Float32
    inv_2a2::Float32
end

@inline function spectral_g_only(s::FastGaussianSpectral32, k::Float32)
    k2 = k * k
    return Float32(4.0 * pi) * exp(-k2 * s.inv_4a2) / k2
end

@inline function spectral_g(s::FastGaussianSpectral32, k::Float32)
    k2 = k * k
    inv_k2 = 1.0f0 / k2
    g = Float32(4.0 * pi) * exp(-k2 * s.inv_4a2) * inv_k2
    return g, g * muladd(-2.0f0, inv_k2, -s.inv_2a2)
end

struct FastTabulatedSpectral32{V}
    rc::Float32
    inv_du::Float32
    rc_inv_du::Float32
    cd::V
end

@inline function spectral_g_only(s::FastTabulatedSpectral32, k::Float32)
    t = k * s.rc_inv_du
    !(t >= 0.0f0) && return 0.0f0
    j = unsafe_trunc(Int32, t)
    (j < Int32(0) || j >= Int32(length(s.cd) - 1)) && return 0.0f0
    θ = t - Float32(j)
    @inbounds begin
        p0 = s.cd[j + Int32(1)]
        p1 = s.cd[j + Int32(2)]
    end
    c0 = p0[1]; d0 = p0[2]
    c1 = p1[1]; d1 = p1[2]
    dc = c1 - c0
    a2 = muladd(3.0f0, dc, -muladd(2.0f0, d0, d1))
    a3 = muladd(-2.0f0, dc, d0 + d1)
    c = muladd(θ, muladd(θ, muladd(θ, a3, a2), d0), c0)
    return Float32(4.0 * pi) * c / (k * k)
end

@inline function spectral_g(s::FastTabulatedSpectral32, k::Float32)
    t = k * s.rc_inv_du
    !(t >= 0.0f0) && return 0.0f0, 0.0f0
    j = unsafe_trunc(Int32, t)
    (j < Int32(0) || j >= Int32(length(s.cd) - 1)) && return 0.0f0, 0.0f0
    θ = t - Float32(j)
    @inbounds begin
        p0 = s.cd[j + Int32(1)]
        p1 = s.cd[j + Int32(2)]
    end
    c0 = p0[1]; d0 = p0[2]
    c1 = p1[1]; d1 = p1[2]
    dc = c1 - c0
    a2 = muladd(3.0f0, dc, -muladd(2.0f0, d0, d1))
    a3 = muladd(-2.0f0, dc, d0 + d1)
    c = muladd(θ, muladd(θ, muladd(θ, a3, a2), d0), c0)
    dc_dθ = muladd(θ, muladd(3.0f0 * θ, a3, 2.0f0 * a2), d0)
    inv_k2 = 1.0f0 / (k * k)
    fourpi_invk2 = Float32(4.0 * pi) * inv_k2
    g = fourpi_invk2 * c
    gpk = fourpi_invk2 * ((dc_dθ * s.rc_inv_du) / k - 2.0f0 * c * inv_k2)
    return g, gpk
end

function _prolate_table_f32_kernel!(cd, xq, wchi, du::Float64)
    j = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j > length(cd) && return
    u = Float64(j - Int32(1)) * du
    a = 0.0; b = 0.0
    @inbounds for q in 1:length(xq)
        x = xq[q]; w = wchi[q]
        sn, cs = sincos(u * x)
        a += w * cs
        b -= w * x * sn
    end
    @inbounds cd[j] = (Float32(a), Float32(b * du))
    return
end

# Division-free AD spectral evaluators given q² = |k|² > 0:
#   spectral_ad_none(s, q2)  -> g(k)·k²
#   spectral_ad_trace(s, q2) -> (g(k)·k², g′(k)/k · k⁴)
#   spectral_ad_full(s, q2)  -> (g(k)·k², g′(k)/k · k² + 2·g(k))
@inline function spectral_ad_none(s::FastGaussianSpectral32, q2::Float32)
    return Float32(4.0 * pi) * exp(-q2 * s.inv_4a2)
end
@inline function spectral_ad_trace(s::FastGaussianSpectral32, q2::Float32)
    gk2 = Float32(4.0 * pi) * exp(-q2 * s.inv_4a2)
    return gk2, muladd(-s.inv_2a2, q2, -2.0f0) * gk2
end
@inline function spectral_ad_full(s::FastGaussianSpectral32, q2::Float32)
    gk2 = Float32(4.0 * pi) * exp(-q2 * s.inv_4a2)
    return gk2, -s.inv_2a2 * gk2
end

@inline function _eval_hermite_f32(tbl, t::Float32)
    !(t >= 0.0f0) && return 0.0f0, 0.0f0
    j = unsafe_trunc(Int32, t)
    (j < Int32(0) || j >= Int32(length(tbl) - 1)) && return 0.0f0, 0.0f0
    θ = t - Float32(j)
    @inbounds begin
        p0 = tbl[j + Int32(1)]
        p1 = tbl[j + Int32(2)]
    end
    c0 = p0[1]; d0 = p0[2]
    c1 = p1[1]; d1 = p1[2]
    dc = c1 - c0
    a2 = muladd(3.0f0, dc, -muladd(2.0f0, d0, d1))
    a3 = muladd(-2.0f0, dc, d0 + d1)
    v = muladd(θ, muladd(θ, muladd(θ, a3, a2), d0), c0)
    dv = muladd(θ, muladd(3.0f0 * θ, a3, 2.0f0 * a2), d0)
    return v, dv
end

@inline function _eval_hermite_val_f32(tbl, t::Float32)
    !(t >= 0.0f0) && return 0.0f0
    j = unsafe_trunc(Int32, t)
    (j < Int32(0) || j >= Int32(length(tbl) - 1)) && return 0.0f0
    θ = t - Float32(j)
    @inbounds begin
        p0 = tbl[j + Int32(1)]
        p1 = tbl[j + Int32(2)]
    end
    c0 = p0[1]; d0 = p0[2]
    c1 = p1[1]; d1 = p1[2]
    dc = c1 - c0
    a2 = muladd(3.0f0, dc, -muladd(2.0f0, d0, d1))
    a3 = muladd(-2.0f0, dc, d0 + d1)
    return muladd(θ, muladd(θ, muladd(θ, a3, a2), d0), c0)
end

@inline function spectral_ad_none(s::FastTabulatedSpectral32, q2::Float32)
    c = _eval_hermite_val_f32(s.cd, sqrt(q2) * s.rc_inv_du)
    return Float32(4.0 * pi) * c
end
@inline function spectral_ad_trace(s::FastTabulatedSpectral32, q2::Float32)
    k = sqrt(q2)
    c, dc_dθ = _eval_hermite_f32(s.cd, k * s.rc_inv_du)
    fp = Float32(4.0 * pi)
    return fp * c, fp * muladd(k * s.rc_inv_du, dc_dθ, -2.0f0 * c)
end
@inline function spectral_ad_full(s::FastTabulatedSpectral32, q2::Float32)
    k = sqrt(q2)
    c, dc_dθ = _eval_hermite_f32(s.cd, k * s.rc_inv_du)
    fp = Float32(4.0 * pi)
    return fp * c, fp * (dc_dθ * s.rc_inv_du) / k
end

@inline function spectral_ad_none(s::FastTabulatedDispersionSpectral32, q2::Float32)
    g = _eval_hermite_val_f32(s.gd, sqrt(q2) * s.rc_inv_du)
    return g * q2
end
@inline function spectral_ad_trace(s::FastTabulatedDispersionSpectral32, q2::Float32)
    k = sqrt(q2)
    g, dg_dθ = _eval_hermite_f32(s.gd, k * s.rc_inv_du)
    return g * q2, (dg_dθ * s.rc_inv_du) * (k * q2)
end
@inline function spectral_ad_full(s::FastTabulatedDispersionSpectral32, q2::Float32)
    k = sqrt(q2)
    g, dg_dθ = _eval_hermite_f32(s.gd, k * s.rc_inv_du)
    return g * q2, muladd(k * s.rc_inv_du, dg_dθ, 2.0f0 * g)
end

@inline function spectral_ad_none(s, q2::R) where {R}
    return spectral_g_only(s, sqrt(q2)) * q2
end
@inline function spectral_ad_trace(s, q2::R) where {R}
    g, gpk = spectral_g(s, sqrt(q2))
    return g * q2, (gpk * q2) * q2
end
@inline function spectral_ad_full(s, q2::R) where {R}
    g, gpk = spectral_g(s, sqrt(q2))
    return g * q2, muladd(gpk, q2, R(2) * g)
end

# For C²-ESP prolate windows (P ≥ 4) in Float32, use the specialized 27-core + gated 12-partner
# symmetric alias kernel (matches exact Float64 alias_order = 2 to < 5e-7 in G and < 5e-6 in Vc).
@inline function _use_c2fast_alias(spec, ::Type{R}) where {R}
    return R === Float32 && spec.influence === :c2_esp && spec.window isa C2ProlateWindow &&
           spec.window.order >= 4 && spec.alias_order >= 2
end

@inline function _device_alias_order(spec, ::Type{R}) where {R}
    return _use_c2fast_alias(spec, R) ? 1 : spec.alias_order
end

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

@inline function _store_virial!(Vc, idx::Int32, Gm, c, kx, ky, kz, ny1::Bool, ny2::Bool, ny3::Bool)
    Vc[1, idx] = Gm + c * kx * kx
    Vc[2, idx] = Gm + c * ky * ky
    Vc[3, idx] = Gm + c * kz * kz
    Vc[4, idx] = (ny1 | ny2) ? zero(eltype(Vc)) : c * kx * ky
    Vc[5, idx] = (ny1 | ny3) ? zero(eltype(Vc)) : c * kx * kz
    Vc[6, idx] = (ny2 | ny3) ? zero(eltype(Vc)) : c * ky * kz
    return nothing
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
        s1 = m1
        s2 = _signed(m2, K2)
        s3 = _signed(m3, K3)
        if (s1 == Int32(0)) & (s2 == Int32(0)) & (s3 == Int32(0))
            G[idx] = zero(eltype(G))
            if VMODE === :trace
                Vc[1, idx] = zero(eltype(Vc))
                Vc[2, idx] = zero(eltype(Vc))
                Vc[3, idx] = zero(eltype(Vc))
            elseif VMODE === :full
                for c in 1:6
                    Vc[c, idx] = zero(eltype(Vc))
                end
            end
            return
        end
        kx = (R(2pi) / L1) * R(s1)
        ky = (R(2pi) / L2) * R(s2)
        kz = (R(2pi) / L3) * R(s3)
        k2 = muladd(kx, kx, muladd(ky, ky, kz * kz))
        k = sqrt(k2)
        D = R(D1[m1 + Int32(1)]) * R(D2[m2 + Int32(1)]) * R(D3[m3 + Int32(1)])
        if VMODE === :none
            g = spectral_g_only(spectral, k)
            G[idx] = CoverV * g * D
        elseif VMODE === :trace
            g, gpk = spectral_g(spectral, k)
            cD = CoverV * D
            Gm = cD * g
            G[idx] = Gm
            t3 = muladd(cD * gpk * k2, R(1 / 3), Gm)
            Vc[1, idx] = t3
            Vc[2, idx] = t3
            Vc[3, idx] = t3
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
# Virial modes (`VMODE`):
#   :none  — G only (zero virial accumulators, zero Vc writes; MonteCarloBarostat)
#   :trace — G + scalar virial trace into Vc[1:3, idx] = tr/3 (1 extra accumulator; isotropic C-rescale)
#   :full  — G + full 6-component Vc[1:6, idx]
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
        s1 = m1
        s2 = _signed(m2, K2)
        s3 = _signed(m3, K3)
        ny1 = _is_nyquist(m1, K1); ny2 = _is_nyquist(m2, K2); ny3 = _is_nyquist(m3, K3)
        inv1 = R(2pi) / L1
        inv2 = R(2pi) / L2
        inv3 = R(2pi) / L3
        kx = inv1 * R(s1)
        ky = inv2 * R(s2)
        kz = inv3 * R(s3)
        dx = ny1 ? zero(R) : kx
        dy = ny2 ? zero(R) : ky
        dz = ny3 ? zero(R) : kz
        d2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
        zero_mode = (s1 == Int32(0)) & (s2 == Int32(0)) & (s3 == Int32(0))
        if zero_mode | (IK & (d2 == zero(R)))
            G[idx] = zero(eltype(G))
            if VMODE === :trace
                Vc[1, idx] = zero(eltype(Vc))
                Vc[2, idx] = zero(eltype(Vc))
                Vc[3, idx] = zero(eltype(Vc))
            elseif VMODE === :full
                for c in 1:6
                    Vc[c, idx] = zero(eltype(Vc))
                end
            end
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
                            a1 = muladd(h, q1 * q1, a1); a2 = muladd(h, q2 * q2, a2); a3 = muladd(h, q3 * q3, a3)
                            a4 = muladd(h, q1 * q2, a4); a5 = muladd(h, q1 * q3, a5); a6 = muladd(h, q2 * q3, a6)
                            h2 = R(2) * U2tot
                            c1 = muladd(h2, q1 * q1, c1); c2 = muladd(h2, q2 * q2, c2); c3 = muladd(h2, q3 * q3, c3)
                            c4 = muladd(h2, q1 * q2, c4); c5 = muladd(h2, q1 * q3, c5); c6 = muladd(h2, q2 * q3, c6)
                        end
                    end
                end
            end
        end

        if VMODE === :none
            den = IK ? (d2 * B * B) : (B * Cc)
            G[idx] = CoverV * A / den
        elseif VMODE === :trace
            den = IK ? (d2 * B * B) : (B * Cc)
            f = CoverV / den
            Gm = f * A
            G[idx] = Gm
            t3 = muladd(f * atr, R(1 / 3), Gm)
            Vc[1, idx] = t3
            Vc[2, idx] = t3
            Vc[3, idx] = t3
        else
            if IK
                den = d2 * B * B
                Gm = CoverV * A / den
                f = CoverV / den
                r = CoverV * A / (B * B) * R(2) / (d2 * d2)
                v1 = Gm + f * a1 - r * dx * dx
                v2 = Gm + f * a2 - r * dy * dy
                v3 = Gm + f * a3 - r * dz * dz
                v4 = f * a4 - r * dx * dy
                v5 = f * a5 - r * dx * dz
                v6 = f * a6 - r * dy * dz
            else
                Gm = CoverV * A / (B * Cc)
                f = CoverV / (B * Cc)
                r = CoverV * A / (B * Cc * Cc)
                v1 = Gm + f * a1 - r * c1
                v2 = Gm + f * a2 - r * c2
                v3 = Gm + f * a3 - r * c3
                v4 = f * a4 - r * c4
                v5 = f * a5 - r * c5
                v6 = f * a6 - r * c6
            end
            G[idx] = Gm
            Vc[1, idx] = v1
            Vc[2, idx] = v2
            Vc[3, idx] = v3
            Vc[4, idx] = (ny1 | ny2) ? zero(R) : v4
            Vc[5, idx] = (ny1 | ny3) ? zero(R) : v5
            Vc[6, idx] = (ny2 | ny3) ? zero(R) : v6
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
        h = U2tot * t
        a1 = muladd(h, q1 * q1, a1); a2 = muladd(h, q2 * q2, a2); a3 = muladd(h, q3 * q3, a3)
        a4 = muladd(h, q1 * q2, a4); a5 = muladd(h, q1 * q3, a5); a6 = muladd(h, q2 * q3, a6)
        h2 = 2.0f0 * U2tot
        c1 = muladd(h2, q1 * q1, c1); c2 = muladd(h2, q2 * q2, c2); c3 = muladd(h2, q3 * q3, c3)
        c4 = muladd(h2, q1 * q2, c4); c5 = muladd(h2, q1 * q3, c5); c6 = muladd(h2, q2 * q3, c6)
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
        s1 = m1
        s2 = _signed(m2, K2)
        s3 = _signed(m3, K3)
        if (s1 == Int32(0)) & (s2 == Int32(0)) & (s3 == Int32(0))
            G[idx] = 0.0f0
            if VMODE === :trace
                Vc[1, idx] = 0.0f0; Vc[2, idx] = 0.0f0; Vc[3, idx] = 0.0f0
            elseif VMODE === :full
                for c in 1:6
                    Vc[c, idx] = 0.0f0
                end
            end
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
            G[idx] = Gm
            t3 = muladd(f * atr, Float32(1 / 3), Gm)
            Vc[1, idx] = t3; Vc[2, idx] = t3; Vc[3, idx] = t3
        else
            A, Cc, a1, a2, a3, a4, a5, a6, c1, c2, c3, c4, c5, c6 = st
            f = CoverV / (B * Cc)
            Gm = f * A
            r = Gm / Cc
            ny1 = _is_nyquist(m1, K1); ny2 = _is_nyquist(m2, K2); ny3 = _is_nyquist(m3, K3)
            G[idx] = Gm
            Vc[1, idx] = Gm + f * a1 - r * c1
            Vc[2, idx] = Gm + f * a2 - r * c2
            Vc[3, idx] = Gm + f * a3 - r * c3
            Vc[4, idx] = (ny1 | ny2) ? 0.0f0 : (f * a4 - r * c4)
            Vc[5, idx] = (ny1 | ny3) ? 0.0f0 : (f * a5 - r * c5)
            Vc[6, idx] = (ny2 | ny3) ? 0.0f0 : (f * a6 - r * c6)
        end
    end
    return
end

function _launch_influence_c2fast!(G, Vc, U1, U2, U3, K1::Int32, K2::Int32, K3::Int32,
                                   geom, C::Float64, spectral, ::Val{VMODE},
                                   launch::Bool, threads::Int, blocks::Int) where {VMODE}
    k = @cuda launch=false _influence_alias_c2fast_kernel!(G, Vc, U1, U2, U3, K1, K2, K3, geom, C, spectral, Val(VMODE))
    launch && k(G, Vc, U1, U2, U3, K1, K2, K3, geom, C, spectral, Val(VMODE); threads, blocks)
    return nothing
end

"""
    compute_influence!(G, Vc, spec, mesh, box, C)

Fill the influence function `G` and virial coefficients `Vc` (Float64 device
arrays on the half spectrum) for the given box. Called at setup and after any
box change; never during ordinary stepping.
"""
function compute_influence!(G::CuArray{Float64}, Vc::CuArray{Float64,2},
                            spec::ElectrostaticsSpec, mesh::NTuple{3,Int},
                            box::NTuple{3,Float64}, C::Float64)
    K1, K2, K3 = mesh
    nmodes = (K1 ÷ 2 + 1) * K2 * K3
    threads = 128
    blocks = cld(nmodes, threads)
    keep = Any[]                       # device arrays referenced by the launched kernel
    spectral = if spec.split isa GaussianSplit
        GaussianSpectral(spec.split.alpha)
    else
        sp = spec.split::AnyProlateSplit
        xq = CuArray(sp.xq); wchi = CuArray(sp.wchi)
        push!(keep, xq, wchi)
        ProlateSpectral(sp.cutoff, cudaconvert(xq), cudaconvert(wchi))
    end
    if spec.influence in (:spme, :esp_deconvolution, :c2_esp_deconvolution)
        D1 = CuArray(window_deconvolution(spec.window, K1))
        D2 = CuArray(window_deconvolution(spec.window, K2))
        D3 = CuArray(window_deconvolution(spec.window, K3))
        push!(keep, D1, D2, D3)
        @cuda threads=threads blocks=blocks _influence_ewald_kernel!(
            G, Vc, D1, D2, D3, Int32(K1), Int32(K2), Int32(K3), box, C, spectral, Float64, Val(:full))
    else
        nmax = spec.alias_order
        U1 = CuArray(window_alias_table(spec.window, K1, nmax))
        U2 = CuArray(window_alias_table(spec.window, K2, nmax))
        U3 = CuArray(window_alias_table(spec.window, K3, nmax))
        push!(keep, U1, U2, U3)
        if spec.influence === :p3m_ik
            @cuda threads=threads blocks=blocks _influence_alias_kernel!(
                G, Vc, U1, U2, U3, Int32(K1), Int32(K2), Int32(K3), box, C, spectral,
                Int32(nmax), Val(true), Float64, Val(:full))
        else
            @cuda threads=threads blocks=blocks _influence_alias_kernel!(
                G, Vc, U1, U2, U3, Int32(K1), Int32(K2), Int32(K3), box, C, spectral,
                Int32(nmax), Val(false), Float64, Val(:full))
        end
    end
    CUDA.synchronize()                 # keep the referenced arrays alive until the kernel has run
    return nothing
end

# ---------------------------------------------------------------------------
# Device-resident refresh (device-resident barostat): the influence function
# and virial coefficients at the box held in a run's device geometry vector, written
# straight into the solver's G and Vc. The window tables and the prolate quadrature
# live in a per-solver cache built once, so a refresh allocates nothing, never touches
# the host and can be captured in a step graph.
const _INFLUENCE_CACHE = WeakKeyDict{Any,Any}()

@inline function _stream_is_capturing()
    if isdefined(CUDA, :is_capturing)
        return CUDA.is_capturing(CUDA.stream())
    elseif isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, :is_capturing)
        return CUDA.CUDACore.is_capturing(CUDA.stream())
    end
    return false
end

@inline function _spectral_kmax_for_box(mesh::NTuple{3,Int}, nmax::Int, box::NTuple{3,Float64})
    return 2pi * sqrt(sum(((mesh[d] ÷ 2 + nmax * mesh[d]) / box[d])^2 for d in 1:3))
end

function _build_influence_entry(s, box_ref::NTuple{3,Float64}, shrink_margin::Float64)
    spec = s.spec; K1, K2, K3 = s.ws.mesh
    T = eltype(s.ws.G)
    ewald = spec.influence in (:spme, :esp_deconvolution, :c2_esp_deconvolution)
    c2fast = !ewald && _use_c2fast_alias(spec, T)
    nmax = ewald ? 0 : (c2fast ? 2 : spec.alias_order)
    keep = Any[]
    kmax_table = Inf
    spectral = if spec.split isa GaussianSplit
        if T === Float32
            a = spec.split.alpha
            FastGaussianSpectral32(Float32(1.0 / (4.0 * a * a)), Float32(1.0 / (2.0 * a * a)))
        else
            GaussianSpectral(spec.split.alpha)
        end
    else
        sp = spec.split::AnyProlateSplit
        xq = CuArray(sp.xq); wchi = CuArray(sp.wchi)
        if T === Float32
            du = 0.05
            lmin = ntuple(d -> min(box_ref[d], max(2.0 * sp.cutoff, shrink_margin * box_ref[d])), 3)
            kmax = _spectral_kmax_for_box(s.ws.mesh, nmax, lmin)
            n = ceil(Int, sp.cutoff * kmax / du) + 4
            cd = CuVector{NTuple{2,Float32}}(undef, n); push!(keep, cd)
            @cuda threads=128 blocks=cld(n, 128) _prolate_table_f32_kernel!(cd, xq, wchi, du)
            CUDA.synchronize()
            CUDA.unsafe_free!(xq); CUDA.unsafe_free!(wchi)
            kmax_table = (n - 2) * du / sp.cutoff
            FastTabulatedSpectral32(Float32(sp.cutoff), Float32(1.0 / du),
                                    Float32(sp.cutoff / du), cudaconvert(cd))
        else
            # Float64: exact quadrature preserves full ~1e-15 accuracy across arbitrary NPT box changes.
            push!(keep, xq, wchi)
            ProlateSpectral(sp.cutoff, cudaconvert(xq), cudaconvert(wchi))
        end
    end
    tables = if ewald
        (CuArray(T.(window_deconvolution(spec.window, K1))),
         CuArray(T.(window_deconvolution(spec.window, K2))),
         CuArray(T.(window_deconvolution(spec.window, K3))))
    else
        (CuArray(T.(window_alias_table(spec.window, K1, nmax))),
         CuArray(T.(window_alias_table(spec.window, K2, nmax))),
         CuArray(T.(window_alias_table(spec.window, K3, nmax))))
    end
    return (spectral=spectral, tables=tables, nmax=Int32(nmax), c2fast=c2fast, kmax_table=kmax_table, keep=keep)
end

function _influence_tables(s)
    get!(_INFLUENCE_CACHE, s) do
        _build_influence_entry(s, s.box, 0.45)
    end
end

"""Ensure the cached device spectral table covers `box`; rebuilds on host if an
anisotropic NPT compression shrank any axis past the table domain. Returns `true`
if the table was rebuilt (captured CUDA graphs should be refreshed)."""
function ensure_influence_table!(s, box::NTuple{3,<:Real})
    c = _influence_tables(s)
    isinf(c.kmax_table) && return false
    boxF = ntuple(d -> Float64(box[d]), 3)
    kneed = _spectral_kmax_for_box(s.ws.mesh, Int(c.nmax), boxF)
    1.02 * kneed <= c.kmax_table && return false
    _INFLUENCE_CACHE[s] = _build_influence_entry(s, boxF, 0.70)
    return true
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

"""
    device_influence!(solver, geom; launch=true, virial_mode=:full)

Influence function (and optionally virial coefficients) of `solver` at the box
in the device vector `geom`, written into the solver's mesh workspace on the device.
`virial_mode` selects `:none` (G only, e.g. Monte Carlo barostat), `:trace`
(G + scalar virial trace in `Vc[1:3, :] = tr/3`, e.g. isotropic C-rescale), or
`:full` (6-component `Vc`). With `launch=false` only compiles the kernel.
"""
function device_influence!(s, geom; launch::Bool=true, virial_mode::Symbol=:full)
    virial_mode in (:none, :trace, :full) || throw(ArgumentError("virial_mode must be :none, :trace, or :full; got $(virial_mode)."))
    c = _influence_tables(s)
    if launch && !isinf(c.kmax_table) && !_stream_is_capturing()
        if geom isa Tuple
            ensure_influence_table!(s, geom) && (c = _influence_tables(s))
        else
            b = Array(view(geom, 1:3))
            ensure_influence_table!(s, (Float64(b[1]), Float64(b[2]), Float64(b[3]))) && (c = _influence_tables(s))
        end
    end
    spec = s.spec; K1, K2, K3 = s.ws.mesh
    nmodes = (K1 ÷ 2 + 1) * K2 * K3; threads = 256; blocks = cld(nmodes, threads)
    D1, D2, D3 = c.tables
    R = eltype(s.ws.G)
    K1i, K2i, K3i = Int32(K1), Int32(K2), Int32(K3)
    C64 = Float64(s.C)
    if spec.influence in (:spme, :esp_deconvolution, :c2_esp_deconvolution)
        if virial_mode === :none
            _launch_influence_ewald!(s.ws.G, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, C64, c.spectral, R, Val(:none), launch, threads, blocks)
        elseif virial_mode === :trace
            _launch_influence_ewald!(s.ws.G, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, C64, c.spectral, R, Val(:trace), launch, threads, blocks)
        else
            _launch_influence_ewald!(s.ws.G, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, C64, c.spectral, R, Val(:full), launch, threads, blocks)
        end
    else
        ik = spec.influence === :p3m_ik
        if ik
            if virial_mode === :none
                _launch_influence_alias!(s.ws.G, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, C64, c.spectral, c.nmax, Val(true), R, Val(:none), launch, threads, blocks)
            elseif virial_mode === :trace
                _launch_influence_alias!(s.ws.G, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, C64, c.spectral, c.nmax, Val(true), R, Val(:trace), launch, threads, blocks)
            else
                _launch_influence_alias!(s.ws.G, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, C64, c.spectral, c.nmax, Val(true), R, Val(:full), launch, threads, blocks)
            end
        elseif c.c2fast
            if virial_mode === :none
                _launch_influence_c2fast!(s.ws.G, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, C64, c.spectral, Val(:none), launch, threads, blocks)
            elseif virial_mode === :trace
                _launch_influence_c2fast!(s.ws.G, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, C64, c.spectral, Val(:trace), launch, threads, blocks)
            else
                _launch_influence_c2fast!(s.ws.G, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, C64, c.spectral, Val(:full), launch, threads, blocks)
            end
        else
            if virial_mode === :none
                _launch_influence_alias!(s.ws.G, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, C64, c.spectral, c.nmax, Val(false), R, Val(:none), launch, threads, blocks)
            elseif virial_mode === :trace
                _launch_influence_alias!(s.ws.G, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, C64, c.spectral, c.nmax, Val(false), R, Val(:trace), launch, threads, blocks)
            else
                _launch_influence_alias!(s.ws.G, s.ws.Vc, D1, D2, D3, K1i, K2i, K3i, geom, C64, c.spectral, c.nmax, Val(false), R, Val(:full), launch, threads, blocks)
            end
        end
    end
    return nothing
end
