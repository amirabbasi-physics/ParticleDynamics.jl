# Unified parametric scalar SETTLE (Float32 / Float64) and water constraint wrappers.

@inline _settle_rsqrt(x::Float64) = _fast_rsqrt64(x)
@inline _settle_rsqrt(x::Float32) = inv(sqrt(x))
@inline _settle_inv(x::Float64) = _fast_inv64(x)
@inline _settle_inv(x::Float32) = inv(x)

@inline function settle_water_core(old::NTuple{3,SVector{3,T}},
                                   trial::NTuple{3,SVector{3,T}},
                                   w::NTuple{3,T},
                                   sc::SettleConsts) where {T<:Union{Float32,Float64}}
    sc.symmetric_geom || return trial, false
    h = T(sc.h)
    if sc.uniform_mass
        fA = T(sc.fA); fB = T(sc.fB)
        ra = T(sc.ra); inv_ra = T(sc.inv_ra); rb = T(sc.rb)
    else
        mass_tol = T === Float64 ? 1e-12 : 1f-6
        abs(w[2] - w[3]) <= mass_tol * max(w[2], w[3]) || return trial, false
        inv_wsum = inv(w[2] + T(2) * w[1])
        fA = w[2] * inv_wsum
        fB = w[1] * inv_wsum
        ra = T(2) * fB * h
        inv_ra = inv(ra)
        rb = fA * h
    end
    rc = T(sc.rc)
    inv_2rc = T(sc.inv_2rc)
    oh4, zn2_min, xn2_min, D_min, cos2_min = _settle_thresholds(T, rc, h, ra)

    a0, b0, c0 = old
    a1, b1, c1 = trial
    b0a = b0 - a0
    c0a = c0 - a0
    zvec = _cross3(b0a, c0a)
    zn2 = _dot3(zvec, zvec)
    (isfinite(zn2) && zn2 > zn2_min) || return trial, false
    ez = zvec * _settle_rsqrt(zn2)

    d0 = fA * a1 + fB * (b1 + c1)
    a1p = a1 - d0
    b1p = b1 - d0
    c1p = c1 - d0

    xvec = _cross3(a1p, ez)
    xn2 = _dot3(xvec, xvec)
    (isfinite(xn2) && xn2 > xn2_min) || return trial, false
    ex = xvec * _settle_rsqrt(xn2)
    ey = _cross3(ez, ex)

    a0p = -fB * (b0a + c0a)
    b0p = a0p + b0a
    c0p = a0p + c0a
    XA0 = _dot3(a0p, ex); YA0 = _dot3(a0p, ey)
    XB0 = _dot3(b0p, ex); YB0 = _dot3(b0p, ey)
    XC0 = _dot3(c0p, ex); YC0 = _dot3(c0p, ey)

    YA1 = _dot3(a1p, ey); ZA1 = _dot3(a1p, ez)
    XB1 = _dot3(b1p, ex); YB1 = _dot3(b1p, ey); ZB1 = _dot3(b1p, ez)
    XC1 = _dot3(c1p, ex); YC1 = _dot3(c1p, ey); ZC1 = _dot3(c1p, ez)

    sphi = ZA1 * inv_ra
    cphi2 = T === Float64 ? muladd(-sphi, sphi, 1.0) : (1.0f0 - sphi * sphi)
    (isfinite(cphi2) && cphi2 > cos2_min) || return trial, false
    inv_cphi = _settle_rsqrt(cphi2)
    cphi = cphi2 * inv_cphi

    spsi = (ZB1 - ZC1) * inv_2rc * inv_cphi
    cpsi2 = T === Float64 ? muladd(-spsi, spsi, 1.0) : (1.0f0 - spsi * spsi)
    (isfinite(cpsi2) && cpsi2 > cos2_min) || return trial, false
    cpsi = T === Float64 ? (cpsi2 * _fast_rsqrt64(cpsi2)) : sqrt(cpsi2)

    yA2 = ra * cphi
    xB2 = -rc * cpsi; yB2 = -rb * cphi - rc * spsi * sphi
    xC2 =  rc * cpsi; yC2 = -rb * cphi + rc * spsi * sphi

    alpha = fA * (YA0 * yA2) + fB * (XB0 * xB2 + YB0 * yB2 + XC0 * xC2 + YC0 * yC2)
    beta  = fA * (XA0 * yA2) + fB * (XB0 * yB2 - YB0 * xB2 + XC0 * yC2 - YC0 * xC2)
    gamma = fA * (XA0 * YA1) + fB * (XB0 * YB1 - YB0 * XB1 + XC0 * YC1 - YC0 * XC1)

    if T === Float64
        D = muladd(alpha, alpha, beta * beta)
        S2 = muladd(-gamma, gamma, D)
    else
        D = alpha * alpha + beta * beta
        S2 = muladd(alpha, alpha, (beta - gamma) * (beta + gamma))
    end
    (isfinite(D) && isfinite(S2) && D > D_min && S2 >= zero(T)) || return trial, false
    S = if T === Float64
        (S2 > 1e-30 * oh4 && 1e-35 < S2 < 1e35) ? (S2 * _fast_rsqrt64(S2)) : sqrt(S2)
    else
        sqrt(S2)
    end
    invD = _settle_inv(D)
    sth = (alpha * gamma - beta * S) * invD
    cth = (beta * gamma + alpha * S) * invD

    xA3 = -yA2 * sth;            yA3 = yA2 * cth
    xB3 = xB2 * cth - yB2 * sth; yB3 = xB2 * sth + yB2 * cth
    xC3 = xC2 * cth - yC2 * sth; yC3 = xC2 * sth + yC2 * cth

    a3_0 = d0 + xA3 * ex + yA3 * ey + ZA1 * ez
    b3_0 = d0 + xB3 * ex + yB3 * ey + ZB1 * ez
    c3_0 = d0 + xC3 * ex + yC3 * ey + ZC1 * ez
    a3, b3, c3 = if T === Float32
        _project_zero_com_impulse(a3_0, b3_0, c3_0, a1, b1, c1, fA, fB)
    else
        (a3_0, b3_0, c3_0)
    end
    ok = isfinite(a3[1]) & isfinite(a3[2]) & isfinite(a3[3]) &
         isfinite(b3[1]) & isfinite(b3[2]) & isfinite(b3[3]) &
         isfinite(c3[1]) & isfinite(c3[2]) & isfinite(c3[3])
    return ok ? ((a3, b3, c3), true) : (trial, false)
end

# Closed-form analytic SETTLE in Float64 or native Float32 (local water frame around O).
# Falls back to shake_water if asymmetric or extreme rotation.
@inline function settle_water_fast(old::NTuple{3,SVector{3,T}},
                                   trial::NTuple{3,SVector{3,T}},
                                   w::NTuple{3,T},
                                   sc::SettleConsts) where {T<:Union{Float32,Float64}}
    return settle_water_core(old, trial, w, sc)
end

"""
    constrain_water_f64(old, trial, inverse_masses, squared_lengths, sc, tolerance, maxiter)

Solve three-site rigid-water position constraints in Float64 using closed-form
analytic `settle_water_fast` for symmetric waters, falling back to Float64 `shake_water`
for asymmetric waters or extreme rotations. Honors `maxiter <= 0`.
"""
@inline function constrain_water_f64(old::NTuple{3,SVector{3,Float64}},
                                     trial::NTuple{3,SVector{3,Float64}},
                                     w::NTuple{3,Float64},
                                     lengths2::NTuple{3,Float64},
                                     sc::SettleConsts,
                                     tolerance::Float64,
                                     maxiter::Int32)
    if maxiter <= Int32(0)
        err = distance_error(trial, lengths2)
        return trial, isfinite(err) && err <= tolerance, Int32(0)
    end
    x, ok = settle_water_fast(old, trial, w, sc)
    ok && return x, true, Int32(0)
    return _shake_water_fallback(old, trial, w, lengths2, tolerance, maxiter)
end

@inline function constrain_water_native(old::NTuple{3,SVector{3,T}},
                                        trial::NTuple{3,SVector{3,T}},
                                        w::NTuple{3,T},
                                        lengths2::NTuple{3,T},
                                        sc::SettleConsts,
                                        tolerance::T,
                                        maxiter::Int32) where {T}
    if maxiter <= Int32(0)
        err = distance_error(trial, lengths2)
        return trial, isfinite(err) && err <= tolerance, Int32(0)
    end
    x, ok = settle_water_fast(old, trial, w, sc)
    ok && return x, true, Int32(0)
    return _shake_water_fallback(old, trial, w, lengths2, tolerance, maxiter)
end

@inline function constrain_water_uniform(old::NTuple{3,SVector{3,P}},
                                         trial::NTuple{3,SVector{3,P}},
                                         w::NTuple{3,P},
                                         lengths2::NTuple{3,P},
                                         sc::SettleConsts,
                                         tolerance::P,
                                         maxiter::Int32,
                                         ::Val{UNIFORM}) where {P,UNIFORM}
    if UNIFORM
        x, ok = settle_water_fast(old, trial, w, sc)
        return x, ok, Int32(0)
    end
    return P === Float64 ?
        constrain_water_f64(old, trial, w, lengths2, sc, tolerance, maxiter) :
        constrain_water_native(old, trial, w, lengths2, sc, tolerance, maxiter)
end
