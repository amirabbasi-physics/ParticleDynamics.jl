# ==============================================================================
#   Triclinic Full R2C Half-Spectrum Influence Functions & Virial Coefficients
# ==============================================================================
# For a lower-triangular triclinic cell H = [ax 0 0; bx by 0; cx cy cz]
# (rows = lattice vectors a, b, c; column matrix H_col = H^T), the reciprocal
# wavevector satisfying k · r = 2π (m · s) is:
#   k = 2π H_col^{-T} m = 2π H^{-1} m
# Because reflection symmetry (m2 -> -m2, m3 -> -m3) is broken when bx, cx, or cy
# is nonzero, G_full and Vc_full live on the full R2C half-spectrum
# `(K1÷2+1, K2, K3)` (1-to-1 with `spec_flat`), with no octant sign flips needed
# during the spectral solve. Nyquist modes (`m_d == K_d/2` for even `K_d`) average
# symmetrically over `s_d ∈ {+K_d/2, -K_d/2}` so `G_full` and `Vc_full` satisfy
# exact Hermitian R2C/C2R symmetry, exact `Vc_ab = -∂G/∂ε_ab`, and exact parity
# with the orthorhombic octant kernels when `bx = cx = cy = 0`.

@inline function _full_r2c_mode_indices(idx::Int32, K1h::Int32, K2::Int32)
    z = idx - Int32(1)
    m1 = z % K1h
    rest = z ÷ K1h
    m2 = rest % K2
    m3 = rest ÷ K2
    return m1, m2, m3
end

@inline _signed_mode_i32(m::Int32, K::Int32) = m <= (K >> Int32(1)) ? m : m - K

"""
    triclinic_kvec(box::Definitions.TriclinicBox3{R}, s1, s2, s3) -> (kx, ky, kz)

Reciprocal wavevector `k = 2π H_col^{-T} s = 2π H^{-1} s` for signed mode indices
`(s1, s2, s3)` in a lower-triangular triclinic cell `box`.
"""
@inline function triclinic_kvec(box::Definitions.TriclinicBox3{R}, s1::R, s2::R, s3::R) where {R<:AbstractFloat}
    twopi = R(2pi)
    kx = twopi * (box.inv_ax * s1)
    ky = twopi * muladd(box.u21, s1, box.inv_by * s2)
    kz = twopi * muladd(box.u31, s1, muladd(box.u32, s2, box.inv_cz * s3))
    return kx, ky, kz
end

# Exact maximum |k| over the aliased mode box [-M1,M1] × [-M2,M2] × [-M3,M3]
# (attained at one of the 4 antipodal vertex pairs (+M1, ±M2, ±M3) by convexity).
function _spectral_kmax_for_triclinic(mesh::NTuple{3,Int}, nmax::Int, box::Definitions.TriclinicBox3)
    b64 = Definitions.triclinic_box_from_geom(box, Float64)
    M1 = Float64(mesh[1] ÷ 2 + nmax * mesh[1])
    M2 = Float64(mesh[2] ÷ 2 + nmax * mesh[2])
    M3 = Float64(mesh[3] ÷ 2 + nmax * mesh[3])
    k2max = 0.0
    for s2 in (-M2, M2), s3 in (-M3, M3)
        kx, ky, kz = triclinic_kvec(b64, M1, s2, s3)
        k2max = max(k2max, kx * kx + ky * ky + kz * kz)
    end
    return sqrt(k2max)
end

@inline function _store_triclinic_mode!(G_full, Vc_full, idx::Int32,
                                        Gm::R, v1::R, v2::R, v3::R, v4::R, v5::R, v6::R,
                                        ::Val{VMODE}) where {R,VMODE}
    @inbounds begin
        G_full[idx] = Gm
        if VMODE === :trace
            Vc_full[1, idx] = v1; Vc_full[2, idx] = v1; Vc_full[3, idx] = v1
        elseif VMODE === :full
            Vc_full[1, idx] = v1; Vc_full[2, idx] = v2; Vc_full[3, idx] = v3
            Vc_full[4, idx] = v4; Vc_full[5, idx] = v5; Vc_full[6, idx] = v6
        end
    end
    return nothing
end

@inline function _triclinic_ewald_single(box::Definitions.TriclinicBox3{R},
                                         s1::Int32, s2::Int32, s3::Int32,
                                         cD::R, spectral, ::Val{VMODE}) where {R,VMODE}
    kx, ky, kz = triclinic_kvec(box, R(s1), R(s2), R(s3))
    k2 = muladd(kx, kx, muladd(ky, ky, kz * kz))
    z = zero(R)
    k2 == z && return (z, z, z, z, z, z, z)
    k = sqrt(k2)
    if VMODE === :none
        return (cD * spectral_g_only(spectral, k), z, z, z, z, z, z)
    elseif VMODE === :trace
        g, gpk = spectral_g(spectral, k)
        Gm = cD * g
        t3 = muladd(cD * gpk * k2, R(1 / 3), Gm)
        return (Gm, t3, t3, t3, z, z, z)
    else
        g, gpk = spectral_g(spectral, k)
        Gm = cD * g
        c = cD * gpk
        return (Gm,
                muladd(c, kx * kx, Gm), muladd(c, ky * ky, Gm), muladd(c, kz * kz, Gm),
                c * kx * ky, c * kx * kz, c * ky * kz)
    end
end

@inline function _triclinic_ewald_mode(box::Definitions.TriclinicBox3{R},
                                       m1::Int32, m2::Int32, m3::Int32,
                                       K1::Int32, K2::Int32, K3::Int32,
                                       CoverV::R, D::R, spectral, ::Val{VMODE}) where {R,VMODE}
    z = zero(R)
    if (m1 == Int32(0)) & (m2 == Int32(0)) & (m3 == Int32(0))
        return (z, z, z, z, z, z, z)
    end
    s1 = m1
    s2 = _signed_mode_i32(m2, K2)
    s3 = _signed_mode_i32(m3, K3)
    ny1 = _is_nyquist(m1, K1); ny2 = _is_nyquist(m2, K2); ny3 = _is_nyquist(m3, K3)
    cD = CoverV * D
    if !(ny1 | ny2 | ny3)
        return _triclinic_ewald_single(box, s1, s2, s3, cD, spectral, Val(VMODE))
    end
    n1c = ny1 ? Int32(2) : Int32(1)
    n2c = ny2 ? Int32(2) : Int32(1)
    n3c = ny3 ? Int32(2) : Int32(1)
    inv_cnt = one(R) / R(n1c * n2c * n3c)
    gsum = z; v1 = z; v2 = z; v3 = z; v4 = z; v5 = z; v6 = z
    for i1 in Int32(0):(n1c - Int32(1))
        e1 = i1 == Int32(0) ? s1 : -s1
        for i2 in Int32(0):(n2c - Int32(1))
            e2 = i2 == Int32(0) ? s2 : -s2
            for i3 in Int32(0):(n3c - Int32(1))
                e3 = i3 == Int32(0) ? s3 : -s3
                gt, t1, t2, t3, t4, t5, t6 = _triclinic_ewald_single(box, e1, e2, e3, cD, spectral, Val(VMODE))
                gsum += gt; v1 += t1; v2 += t2; v3 += t3; v4 += t4; v5 += t5; v6 += t6
            end
        end
    end
    return (gsum * inv_cnt, v1 * inv_cnt, v2 * inv_cnt, v3 * inv_cnt,
            v4 * inv_cnt, v5 * inv_cnt, v6 * inv_cnt)
end

@inline function _triclinic_alias_single(box::Definitions.TriclinicBox3{R},
                                         m1::Int32, m2::Int32, m3::Int32,
                                         s1::Int32, s2::Int32, s3::Int32,
                                         flip1::Bool, flip2::Bool, flip3::Bool,
                                         ny1::Bool, ny2::Bool, ny3::Bool,
                                         K1::Int32, K2::Int32, K3::Int32,
                                         CoverV::R, B::R, U1t, U2t, U3t, nmax::Int32,
                                         spectral, ::Val{IK}, ::Val{VMODE}) where {R,IK,VMODE}
    z = zero(R)
    dx, dy, dz = triclinic_kvec(box, ny1 ? z : R(s1), ny2 ? z : R(s2), ny3 ? z : R(s3))
    d2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
    if IK & (d2 == z)
        return (z, z, z, z, z, z, z)
    end
    A = z; Cc = z; atr = z
    a1 = z; a2 = z; a3 = z; a4 = z; a5 = z; a6 = z
    c1 = z; c2 = z; c3 = z; c4 = z; c5 = z; c6 = z
    @inbounds for n1 in -nmax:nmax
        r1 = (flip1 ? -n1 : n1) + nmax + Int32(1)
        u1 = R(U1t[r1, m1 + Int32(1)])
        u1sq = u1 * u1
        ms1 = R(s1 + K1 * n1)
        for n2 in -nmax:nmax
            r2 = (flip2 ? -n2 : n2) + nmax + Int32(1)
            u2 = R(U2t[r2, m2 + Int32(1)])
            u12sq = u1sq * (u2 * u2)
            ms2 = R(s2 + K2 * n2)
            for n3 in -nmax:nmax
                r3 = (flip3 ? -n3 : n3) + nmax + Int32(1)
                u3 = R(U3t[r3, m3 + Int32(1)])
                U2tot = u12sq * (u3 * u3)
                ms3 = R(s3 + K3 * n3)
                q1, q2, q3 = triclinic_kvec(box, ms1, ms2, ms3)
                qq = muladd(q1, q1, muladd(q2, q2, q3 * q3))
                qq == z && continue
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
    den == z && return (z, z, z, z, z, z, z)
    f = CoverV / den
    Gm = f * A
    if VMODE === :none
        return (Gm, z, z, z, z, z, z)
    elseif VMODE === :trace
        t3 = muladd(f * atr, R(1 / 3), Gm)
        return (Gm, t3, t3, t3, z, z, z)
    elseif IK
        r = CoverV * A / (B * B) * R(2) / (d2 * d2)
        return (Gm,
                Gm + f * a1 - r * dx * dx, Gm + f * a2 - r * dy * dy, Gm + f * a3 - r * dz * dz,
                f * a4 - r * dx * dy, f * a5 - r * dx * dz, f * a6 - r * dy * dz)
    else
        r = Gm / Cc
        return (Gm,
                Gm + f * a1 - r * c1, Gm + f * a2 - r * c2, Gm + f * a3 - r * c3,
                f * a4 - r * c4, f * a5 - r * c5, f * a6 - r * c6)
    end
end

@inline function _triclinic_alias_mode(box::Definitions.TriclinicBox3{R},
                                       m1::Int32, m2::Int32, m3::Int32,
                                       K1::Int32, K2::Int32, K3::Int32,
                                       CoverV::R, U1t, U2t, U3t, nmax::Int32,
                                       spectral, ::Val{IK}, ::Val{VMODE}) where {R,IK,VMODE}
    z = zero(R)
    if (m1 == Int32(0)) & (m2 == Int32(0)) & (m3 == Int32(0))
        return (z, z, z, z, z, z, z)
    end
    s1 = m1
    s2 = _signed_mode_i32(m2, K2)
    s3 = _signed_mode_i32(m3, K3)
    ny1 = _is_nyquist(m1, K1); ny2 = _is_nyquist(m2, K2); ny3 = _is_nyquist(m3, K3)
    B1 = z; B2 = z; B3 = z
    @inbounds for n in -nmax:nmax
        u1 = R(U1t[n + nmax + Int32(1), m1 + Int32(1)])
        u2 = R(U2t[n + nmax + Int32(1), m2 + Int32(1)])
        u3 = R(U3t[n + nmax + Int32(1), m3 + Int32(1)])
        B1 = muladd(u1, u1, B1)
        B2 = muladd(u2, u2, B2)
        B3 = muladd(u3, u3, B3)
    end
    B = B1 * B2 * B3
    if !(ny1 | ny2 | ny3)
        return _triclinic_alias_single(box, m1, m2, m3, s1, s2, s3, false, false, false,
                                       false, false, false, K1, K2, K3, CoverV, B,
                                       U1t, U2t, U3t, nmax, spectral, Val(IK), Val(VMODE))
    end
    n1c = ny1 ? Int32(2) : Int32(1)
    n2c = ny2 ? Int32(2) : Int32(1)
    n3c = ny3 ? Int32(2) : Int32(1)
    inv_cnt = one(R) / R(n1c * n2c * n3c)
    gsum = z; v1 = z; v2 = z; v3 = z; v4 = z; v5 = z; v6 = z
    for i1 in Int32(0):(n1c - Int32(1))
        f1 = i1 != Int32(0); e1 = f1 ? -s1 : s1
        for i2 in Int32(0):(n2c - Int32(1))
            f2 = i2 != Int32(0); e2 = f2 ? -s2 : s2
            for i3 in Int32(0):(n3c - Int32(1))
                f3 = i3 != Int32(0); e3 = f3 ? -s3 : s3
                gt, t1, t2, t3, t4, t5, t6 = _triclinic_alias_single(
                    box, m1, m2, m3, e1, e2, e3, f1, f2, f3, ny1, ny2, ny3,
                    K1, K2, K3, CoverV, B, U1t, U2t, U3t, nmax, spectral, Val(IK), Val(VMODE))
                gsum += gt; v1 += t1; v2 += t2; v3 += t3; v4 += t4; v5 += t5; v6 += t6
            end
        end
    end
    return (gsum * inv_cnt, v1 * inv_cnt, v2 * inv_cnt, v3 * inv_cnt,
            v4 * inv_cnt, v5 * inv_cnt, v6 * inv_cnt)
end

# ---------------- GPU kernels & launchers ----------------

function _influence_triclinic_ewald_kernel!(G_full, Vc_full, D1, D2, D3,
                                            K1::Int32, K2::Int32, K3::Int32,
                                            geom, C::Float64, spectral,
                                            ::Type{R}, ::Val{VMODE}) where {R,VMODE}
    D1 = _const_ro(D1); D2 = _const_ro(D2); D3 = _const_ro(D3); geom = _const_ro(geom)
    box = Definitions.triclinic_box_from_geom(geom, R)
    CoverV = R(C) / Definitions.triclinic_volume(box)
    K1h = (K1 >> Int32(1)) + Int32(1)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > K1h * K2 * K3 && return
    @inbounds begin
        m1, m2, m3 = _full_r2c_mode_indices(idx, K1h, K2)
        D = R(D1[m1 + Int32(1)]) * R(D2[m2 + Int32(1)]) * R(D3[m3 + Int32(1)])
        Gm, v1, v2, v3, v4, v5, v6 = _triclinic_ewald_mode(
            box, m1, m2, m3, K1, K2, K3, CoverV, D, spectral, Val(VMODE))
        _store_triclinic_mode!(G_full, Vc_full, idx, Gm, v1, v2, v3, v4, v5, v6, Val(VMODE))
    end
    return
end

function _influence_triclinic_alias_kernel!(G_full, Vc_full, U1t, U2t, U3t,
                                            K1::Int32, K2::Int32, K3::Int32,
                                            geom, C::Float64, spectral, nmax::Int32,
                                            ::Val{IK}, ::Type{R}, ::Val{VMODE}) where {IK,R,VMODE}
    U1t = _const_ro(U1t); U2t = _const_ro(U2t); U3t = _const_ro(U3t); geom = _const_ro(geom)
    box = Definitions.triclinic_box_from_geom(geom, R)
    CoverV = R(C) / Definitions.triclinic_volume(box)
    K1h = (K1 >> Int32(1)) + Int32(1)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > K1h * K2 * K3 && return
    @inbounds begin
        m1, m2, m3 = _full_r2c_mode_indices(idx, K1h, K2)
        Gm, v1, v2, v3, v4, v5, v6 = _triclinic_alias_mode(
            box, m1, m2, m3, K1, K2, K3, CoverV, U1t, U2t, U3t, nmax, spectral, Val(IK), Val(VMODE))
        _store_triclinic_mode!(G_full, Vc_full, idx, Gm, v1, v2, v3, v4, v5, v6, Val(VMODE))
    end
    return
end

function _launch_influence_triclinic_ewald!(G_full, Vc_full, D1, D2, D3,
                                            K1::Int32, K2::Int32, K3::Int32,
                                            geom, C::Float64, spectral,
                                            ::Type{R}, ::Val{VMODE},
                                            launch::Bool, threads::Int, blocks::Int) where {R,VMODE}
    k = @cuda launch=false _influence_triclinic_ewald_kernel!(
        G_full, Vc_full, D1, D2, D3, K1, K2, K3, geom, C, spectral, R, Val(VMODE))
    launch && k(G_full, Vc_full, D1, D2, D3, K1, K2, K3, geom, C, spectral, R, Val(VMODE); threads, blocks)
    return nothing
end

function _launch_influence_triclinic_alias!(G_full, Vc_full, U1, U2, U3,
                                            K1::Int32, K2::Int32, K3::Int32,
                                            geom, C::Float64, spectral, nmax::Int32, ::Val{IK},
                                            ::Type{R}, ::Val{VMODE},
                                            launch::Bool, threads::Int, blocks::Int) where {IK,R,VMODE}
    k = @cuda launch=false _influence_triclinic_alias_kernel!(
        G_full, Vc_full, U1, U2, U3, K1, K2, K3, geom, C, spectral, nmax, Val(IK), R, Val(VMODE))
    launch && k(G_full, Vc_full, U1, U2, U3, K1, K2, K3, geom, C, spectral, nmax, Val(IK), R, Val(VMODE); threads, blocks)
    return nothing
end

# ---------------- Host setup, CPU reference & device refresh ----------------

function compute_triclinic_influence_host!(G_full::AbstractVector{R}, Vc_full::AbstractMatrix{R},
                                           T1, T2, T3, mesh::NTuple{3,Int},
                                           box::Definitions.TriclinicBox3, C::Float64, spectral;
                                           ewald::Bool=true, ik::Bool=false, nmax::Int=0,
                                           virial_mode::Symbol=:full) where {R<:AbstractFloat}
    K1, K2, K3 = Int32.(mesh)
    K1h = (K1 >> Int32(1)) + Int32(1)
    nmodes = Int(K1h) * Int(K2) * Int(K3)
    length(G_full) == nmodes || throw(DimensionMismatch("G_full length $(length(G_full)) != $nmodes"))
    bR = Definitions.triclinic_box_from_geom(box, R)
    CoverV = R(C) / Definitions.triclinic_volume(bR)
    vval = virial_mode === :none ? Val(:none) : (virial_mode === :trace ? Val(:trace) : Val(:full))
    nmax32 = Int32(nmax)
    @inbounds for idx in Int32(1):Int32(nmodes)
        m1, m2, m3 = _full_r2c_mode_indices(idx, K1h, K2)
        if ewald
            D = R(T1[m1 + Int32(1)]) * R(T2[m2 + Int32(1)]) * R(T3[m3 + Int32(1)])
            Gm, v1, v2, v3, v4, v5, v6 = _triclinic_ewald_mode(bR, m1, m2, m3, K1, K2, K3, CoverV, D, spectral, vval)
        else
            Gm, v1, v2, v3, v4, v5, v6 = _triclinic_alias_mode(
                bR, m1, m2, m3, K1, K2, K3, CoverV, T1, T2, T3, nmax32, spectral, Val(ik), vval)
        end
        _store_triclinic_mode!(G_full, Vc_full, idx, Gm, v1, v2, v3, v4, v5, v6, vval)
    end
    return nothing
end

"""
    compute_triclinic_influence!(G_full, Vc_full, spec, mesh, box::TriclinicBox3, C)

Fill full R2C half-spectrum `(K1÷2+1, K2, K3)` influence `G_full` and 6-component
virial `Vc_full` (Float64 device arrays) for a triclinic cell `box`.
"""
function compute_triclinic_influence!(G_full::CuArray{Float64}, Vc_full::CuArray{Float64,2},
                                      spec::ElectrostaticsSpec, mesh::NTuple{3,Int},
                                      box::Definitions.TriclinicBox3, C::Float64)
    K1, K2, K3 = mesh
    nmodes = _full_r2c_modes(K1, K2, K3)
    threads = 128
    blocks = cld(nmodes, threads)
    keep = Any[]
    ewald = spec.influence in (:spme, :esp_deconvolution, :c2_esp_deconvolution,
                               :useries_deconvolution, :useries_factored, :useries_separable)
    nmax_q = ewald ? 0 : spec.alias_order
    spectral = if spec.split isa GaussianSplit
        GaussianSpectral(spec.split.alpha)
    elseif spec.split isa USeriesSplit
        useries_spectral(spec.split, Float64)
    else
        sp = spec.split::AnyProlateSplit
        kmax = _spectral_kmax_for_triclinic(mesh, nmax_q, box)
        xq_h, wchi_h = _prolate_quadrature(sp, kmax)
        xq = CuArray(xq_h); wchi = CuArray(wchi_h)
        push!(keep, xq, wchi)
        ProlateSpectral(sp.cutoff, cudaconvert(xq), cudaconvert(wchi))
    end
    b64 = Definitions.triclinic_box_from_geom(box, Float64)
    GC.@preserve keep begin
        if ewald
            D1 = CuArray(window_deconvolution(spec.window, K1))
            D2 = CuArray(window_deconvolution(spec.window, K2))
            D3 = CuArray(window_deconvolution(spec.window, K3))
            push!(keep, D1, D2, D3)
            @cuda threads=threads blocks=blocks _influence_triclinic_ewald_kernel!(
                G_full, Vc_full, D1, D2, D3, Int32(K1), Int32(K2), Int32(K3), b64, C, spectral, Float64, Val(:full))
        else
            nmax = spec.alias_order
            U1 = CuArray(window_alias_table(spec.window, K1, nmax))
            U2 = CuArray(window_alias_table(spec.window, K2, nmax))
            U3 = CuArray(window_alias_table(spec.window, K3, nmax))
            push!(keep, U1, U2, U3)
            @cuda threads=threads blocks=blocks _influence_triclinic_alias_kernel!(
                G_full, Vc_full, U1, U2, U3, Int32(K1), Int32(K2), Int32(K3), b64, C, spectral,
                Int32(nmax), Val(spec.influence === :p3m_ik || spec.influence === :midtown_ik), Float64, Val(:full))
        end
        CUDA.synchronize()
    end
    return nothing
end

function _dispatch_device_triclinic_influence!(s, geom, c, ::Val{VMODE}, launch::Bool,
                                               G_full, Vc_full) where {VMODE}
    spec = s.spec; K1, K2, K3 = s.ws.mesh
    nmodes = _full_r2c_modes(K1, K2, K3); threads = 256; blocks = cld(nmodes, threads)
    D1, D2, D3 = c.tables
    R = eltype(G_full)
    K1i, K2i, K3i = Int32(K1), Int32(K2), Int32(K3)
    C64 = Float64(s.C)
    if spec.influence in (:spme, :esp_deconvolution, :c2_esp_deconvolution,
                          :useries_deconvolution, :useries_factored, :useries_separable)
        _launch_influence_triclinic_ewald!(G_full, Vc_full, D1, D2, D3, K1i, K2i, K3i, geom, C64, c.spectral, R, Val(VMODE), launch, threads, blocks)
    else
        _launch_influence_triclinic_alias!(G_full, Vc_full, D1, D2, D3, K1i, K2i, K3i, geom, C64, c.spectral, c.nmax, Val(spec.influence === :p3m_ik || spec.influence === :midtown_ik), R, Val(VMODE), launch, threads, blocks)
    end
    return nothing
end

"""
    device_triclinic_influence!(solver, geom_triclinic, G_full, Vc_full; launch=true, virial_mode=:full)

Compute full R2C half-spectrum `(K1÷2+1, K2, K3)` influence `G_full` and virial `Vc_full`
at the triclinic cell held in `geom_triclinic` (`TriclinicBox3` or 12-element device buffer).
"""
function device_triclinic_influence!(s, geom, G_full, Vc_full; launch::Bool=true, virial_mode::Symbol=:full)
    virial_mode in (:none, :trace, :full) || throw(ArgumentError("virial_mode must be :none, :trace, or :full; got $(virial_mode)."))
    c = _influence_tables(s)
    if launch && !isinf(c.kmax_table) && !_stream_is_capturing()
        if geom isa Definitions.TriclinicBox3
            ensure_influence_table!(s, geom) && (c = _influence_tables(s))
        elseif geom isa Tuple
            ensure_influence_table!(s, geom) && (c = _influence_tables(s))
        else
            n = min(length(geom), 12)
            h = Array(view(geom, 1:n))
            box = Definitions.triclinic_box_from_geom(h, Float64)
            ensure_influence_table!(s, box) && (c = _influence_tables(s))
        end
    end
    if virial_mode === :none
        _dispatch_device_triclinic_influence!(s, geom, c, Val(:none), launch, G_full, Vc_full)
    elseif virial_mode === :trace
        _dispatch_device_triclinic_influence!(s, geom, c, Val(:trace), launch, G_full, Vc_full)
    else
        _dispatch_device_triclinic_influence!(s, geom, c, Val(:full), launch, G_full, Vc_full)
    end
    return nothing
end

# ---------------- Full R2C Spectral Solve Helpers (PencilKernels & cuFFT fallback) ----------------

# Flat SMEM full R2C triclinic solve pass (called by PencilKernels when Val(TRICLINIC=true)):
# zero octant sign flips because Vc_full[1:6, m_idx] carries exact signed -∂G/∂ε_ab.
@inline function _pencil_z_triclinic_pass!(sbuf::CuDeviceVector{Complex{T}},
                                           m_lx::Int32, g_stride_full::Int32,
                                           lx_s::Int32, tid_s::Int32, kx_l::Int32,
                                           k1half::Int32, even1::Bool, ch::Int32,
                                           Gs, Vcs, ::Val{TX}, ::Val{N},
                                           ::Val{ENERGY}, ::Val{VIRIAL}) where {T,TX,N,ENERGY,VIRIAL}
    shift_x = Int32(trailing_zeros(TX))
    et = zero(T); vt1 = zero(T); vt2 = zero(T); vt3 = zero(T); vt4 = zero(T); vt5 = zero(T); vt6 = zero(T)
    kz = tid_s >> shift_x
    kz_step = blockDim().x >> shift_x
    @inbounds while kz < Int32(N)
        m_idx = m_lx + kz * g_stride_full
        p = (kz << shift_x) + lx_s + Int32(1)
        Gm = _ch_g(Gs, ch, m_idx)
        v = sbuf[p]
        sbuf[p] = v * Gm
        if ENERGY
            a = abs2(v)
            et = muladd(a, Gm, et)
            if VIRIAL
                vt1 = muladd(a, _ch_vc(Vcs, Int32(1), ch, m_idx), vt1)
                vt2 = muladd(a, _ch_vc(Vcs, Int32(2), ch, m_idx), vt2)
                vt3 = muladd(a, _ch_vc(Vcs, Int32(3), ch, m_idx), vt3)
                vt4 = muladd(a, _ch_vc(Vcs, Int32(4), ch, m_idx), vt4)
                vt5 = muladd(a, _ch_vc(Vcs, Int32(5), ch, m_idx), vt5)
                vt6 = muladd(a, _ch_vc(Vcs, Int32(6), ch, m_idx), vt6)
            end
        end
        kz += kz_step
    end
    if ENERGY
        w = (kx_l == Int32(0)) | (even1 & (kx_l == k1half)) ? 0.5 : 1.0
        if VIRIAL
            return (w * Float64(et),
                    w * Float64(vt1), w * Float64(vt2), w * Float64(vt3),
                    w * Float64(vt4), w * Float64(vt5), w * Float64(vt6))
        end
        return (w * Float64(et), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    end
    return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
end

# Standalone full-R2C triclinic solve kernel (cuFFT / non-CompactFFT fallback).
function _solve_triclinic_kernel!(spec::CuDeviceVector{Complex{T}}, G_full::CuDeviceVector{T},
                                  Vc_full::CuDeviceMatrix{T}, acc::CuDeviceVector{Float64},
                                  K1::Int32, K2::Int32, K3::Int32,
                                  ::Val{ENERGY}, ::Val{VIRIAL}) where {T,ENERGY,VIRIAL}
    G_full = _const_ro(G_full); Vc_full = _const_ro(Vc_full)
    K1h = (K1 >> Int32(1)) + Int32(1)
    nmodes = K1h * K2 * K3
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    e = 0.0; v1 = 0.0; v2 = 0.0; v3 = 0.0; v4 = 0.0; v5 = 0.0; v6 = 0.0
    if idx <= nmodes
        @inbounds begin
            z = spec[idx]
            Gm = G_full[idx]
            if ENERGY
                m1 = (idx - Int32(1)) % K1h
                w = (m1 == Int32(0)) | (iseven(K1) & (m1 == (K1 >> Int32(1)))) ? 0.5 : 1.0
                a = w * Float64(abs2(z))
                e = a * Float64(Gm)
                if VIRIAL
                    v1 = a * Float64(Vc_full[1, idx]); v2 = a * Float64(Vc_full[2, idx]); v3 = a * Float64(Vc_full[3, idx])
                    v4 = a * Float64(Vc_full[4, idx]); v5 = a * Float64(Vc_full[5, idx]); v6 = a * Float64(Vc_full[6, idx])
                end
            end
            spec[idx] = z * Gm
        end
    end
    if ENERGY
        VIRIAL ? _block_accumulate7!(acc, (e, v1, v2, v3, v4, v5, v6)) : _block_accumulate1!(acc, e)
    end
    return
end

function _solve_dual_triclinic_kernel!(spec_q::CuDeviceVector{Complex{T}}, spec_d::CuDeviceVector{Complex{T}},
                                       G_q, Vc_q, G_d, Vc_d, acc::CuDeviceVector{Float64},
                                       K1::Int32, K2::Int32, K3::Int32,
                                       ::Val{ENERGY}, ::Val{VIRIAL}) where {T,ENERGY,VIRIAL}
    G_q = _const_ro(G_q); Vc_q = _const_ro(Vc_q); G_d = _const_ro(G_d); Vc_d = _const_ro(Vc_d)
    K1h = (K1 >> Int32(1)) + Int32(1)
    nmodes = K1h * K2 * K3
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    e = 0.0; v1 = 0.0; v2 = 0.0; v3 = 0.0; v4 = 0.0; v5 = 0.0; v6 = 0.0
    if idx <= nmodes
        @inbounds begin
            zq = spec_q[idx]; zd = spec_d[idx]
            Gmq = G_q[idx]; Gmd = G_d[idx]
            if ENERGY
                m1 = (idx - Int32(1)) % K1h
                w = (m1 == Int32(0)) | (iseven(K1) & (m1 == (K1 >> Int32(1)))) ? 0.5 : 1.0
                aq = w * Float64(abs2(zq)); ad = w * Float64(abs2(zd))
                e = aq * Float64(Gmq) + ad * Float64(Gmd)
                if VIRIAL
                    v1 = aq * Float64(Vc_q[1, idx]) + ad * Float64(Vc_d[1, idx])
                    v2 = aq * Float64(Vc_q[2, idx]) + ad * Float64(Vc_d[2, idx])
                    v3 = aq * Float64(Vc_q[3, idx]) + ad * Float64(Vc_d[3, idx])
                    v4 = aq * Float64(Vc_q[4, idx]) + ad * Float64(Vc_d[4, idx])
                    v5 = aq * Float64(Vc_q[5, idx]) + ad * Float64(Vc_d[5, idx])
                    v6 = aq * Float64(Vc_q[6, idx]) + ad * Float64(Vc_d[6, idx])
                end
            end
            spec_q[idx] = zq * Gmq
            spec_d[idx] = zd * Gmd
        end
    end
    if ENERGY
        VIRIAL ? _block_accumulate7!(acc, (e, v1, v2, v3, v4, v5, v6)) : _block_accumulate1!(acc, e)
    end
    return
end

function compute_triclinic_dispersion_influence!(G_full::CuArray{Float64}, Vc_full::CuArray{Float64,2},
                                                 spec, mesh::NTuple{3,Int},
                                                 box::Definitions.TriclinicBox3)
    K1, K2, K3 = mesh
    nmodes = _full_r2c_modes(K1, K2, K3)
    threads = 128; blocks = cld(nmodes, threads)
    keep = Any[]
    ewald = spec.influence in (:spme, :c2_esp_deconvolution, :useries_deconvolution)
    nmax_q = ewald ? 0 : spec.alias_order
    spectral = if spec.split isa GaussianDispersionSplit
        GaussianDispersionSpectral(spec.split.beta)
    elseif spec.split isa USeriesDispersionSplit
        useries_dispersion_spectral(spec.split, Float64)
    else
        sp = spec.split::AnyProlateDispersionSplit
        kmax = _spectral_kmax_for_triclinic(mesh, nmax_q, box)
        rq_h, wd_h = _dispersion_quadrature(sp, kmax)
        rq = CuArray(rq_h); wd = CuArray(wd_h); push!(keep, rq, wd)
        ProlateDispersionSpectral(sp.beta_ref, cudaconvert(rq), cudaconvert(wd))
    end
    b64 = Definitions.triclinic_box_from_geom(box, Float64)
    GC.@preserve keep begin
        if ewald
            D1 = CuArray(window_deconvolution(spec.window, K1))
            D2 = CuArray(window_deconvolution(spec.window, K2))
            D3 = CuArray(window_deconvolution(spec.window, K3))
            push!(keep, D1, D2, D3)
            @cuda threads=threads blocks=blocks _influence_triclinic_ewald_kernel!(
                G_full, Vc_full, D1, D2, D3, Int32(K1), Int32(K2), Int32(K3), b64, -1.0, spectral, Float64, Val(:full))
        else
            nmax = spec.alias_order
            U1 = CuArray(window_alias_table(spec.window, K1, nmax))
            U2 = CuArray(window_alias_table(spec.window, K2, nmax))
            U3 = CuArray(window_alias_table(spec.window, K3, nmax))
            push!(keep, U1, U2, U3)
            @cuda threads=threads blocks=blocks _influence_triclinic_alias_kernel!(
                G_full, Vc_full, U1, U2, U3, Int32(K1), Int32(K2), Int32(K3), b64, -1.0, spectral,
                Int32(nmax), Val(false), Float64, Val(:full))
        end
        CUDA.synchronize()
    end
    return nothing
end

function device_triclinic_dispersion_influence!(s, geom, G_full, Vc_full;
                                                launch::Bool=true, virial_mode::Symbol=:full)
    virial_mode in (:none, :trace, :full) || throw(ArgumentError("virial_mode must be :none, :trace, or :full; got $(virial_mode)."))
    c = _dispersion_influence_tables(s)
    if launch && !isinf(c.kmax_table) && !_stream_is_capturing()
        box = geom isa Definitions.TriclinicBox3 ? geom :
              geom isa Tuple ? Definitions.triclinic_box_from_geom(geom, Float64) :
              Definitions.triclinic_box_from_geom(Array(view(geom, 1:min(length(geom), 12))), Float64)
        ensure_dispersion_influence_table!(s, box) && (c = _dispersion_influence_tables(s))
    end
    spec = s.spec; K1, K2, K3 = s.ws.mesh
    nmodes = _full_r2c_modes(K1, K2, K3); threads = 256; blocks = cld(nmodes, threads)
    D1, D2, D3 = c.tables; R = eltype(G_full); K1i, K2i, K3i = Int32(K1), Int32(K2), Int32(K3)
    vval = virial_mode === :none ? Val(:none) : (virial_mode === :trace ? Val(:trace) : Val(:full))
    if spec.influence in (:spme, :c2_esp_deconvolution, :useries_deconvolution)
        _launch_influence_triclinic_ewald!(G_full, Vc_full, D1, D2, D3, K1i, K2i, K3i, geom, -1.0, c.spectral, R, vval, launch, threads, blocks)
    else
        _launch_influence_triclinic_alias!(G_full, Vc_full, D1, D2, D3, K1i, K2i, K3i, geom, -1.0, c.spectral, c.nmax, Val(false), R, vval, launch, threads, blocks)
    end
    return nothing
end
