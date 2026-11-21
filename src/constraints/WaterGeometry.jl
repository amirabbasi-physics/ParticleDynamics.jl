# Allocation-free local algebra shared by the CPU oracle tests and GPU
# kernels. Atom order is (O, H1, H2); edge order is (O-H1, O-H2, H1-H2).
# SHAKE uses the OLD gradients, not a nearest rigid-body fit, which would
# change the constrained velocity-Verlet discretization.

@inline _edges(x::NTuple{3,SVector{3,T}}) where {T} =
    (x[1] - x[2], x[1] - x[3], x[2] - x[3])

@inline _dot3(a::SVector{3,T}, b::SVector{3,T}) where {T} =
    a[1]*b[1] + a[2]*b[2] + a[3]*b[3]

# StaticArrays.cross includes a dynamic size-error path that GPUCompiler
# cannot lower in a device kernel. These operands are always SVector{3}.
@inline function _cross3(a::SVector{3,T}, b::SVector{3,T}) where {T}
    return SVector{3,T}(a[2]*b[3] - a[3]*b[2],
                        a[3]*b[1] - a[1]*b[3],
                        a[1]*b[2] - a[2]*b[1])
end

@inline function _solve3(a::SVector{3,T}, b::SVector{3,T}, c::SVector{3,T},
                         rhs::SVector{3,T}) where {T}
    bc = _cross3(b, c)
    det = _dot3(a, bc)
    scale = sqrt(_dot3(a, a) * _dot3(b, b) * _dot3(c, c))
    ok = isfinite(det) && isfinite(scale) && abs(det) > 16eps(T) * scale
    ok || return SVector{3,T}(zero(T), zero(T), zero(T)), false
    v = (rhs[1] * bc + rhs[2] * _cross3(c, a) + rhs[3] * _cross3(a, b)) / det
    return v, isfinite(v[1]) && isfinite(v[2]) && isfinite(v[3])
end

@inline function _mass_rows(d::NTuple{3,SVector{3,T}}, b::NTuple{3,SVector{3,T}},
                            w::NTuple{3,T}) where {T}
    a = SVector{3,T}((w[1] + w[2]) * _dot3(d[1], b[1]), w[1] * _dot3(d[1], b[2]), -w[2] * _dot3(d[1], b[3]))
    c = SVector{3,T}(w[1] * _dot3(d[2], b[1]), (w[1] + w[3]) * _dot3(d[2], b[2]), w[3] * _dot3(d[2], b[3]))
    e = SVector{3,T}(-w[2] * _dot3(d[3], b[1]), w[3] * _dot3(d[3], b[2]), (w[2] + w[3]) * _dot3(d[3], b[3]))
    return a, c, e
end

@inline function _increments(b::NTuple{3,SVector{3,T}}, w::NTuple{3,T},
                             λ::SVector{3,T}) where {T}
    return (w[1] * (λ[1] * b[1] + λ[2] * b[2]),
            w[2] * (-λ[1] * b[1] + λ[3] * b[3]),
            w[3] * (-λ[2] * b[2] - λ[3] * b[3]))
end

@inline function distance_error(x::NTuple{3,SVector{3,T}}, lengths2::NTuple{3,T}) where {T}
    d = _edges(x)
    e1 = abs(_dot3(d[1], d[1]) / lengths2[1] - one(T))
    e2 = abs(_dot3(d[2], d[2]) / lengths2[2] - one(T))
    e3 = abs(_dot3(d[3], d[3]) / lengths2[3] - one(T))
    return max(max(e1, e2), e3)
end

"""
    shake_water(old, trial, inverse_masses, squared_lengths, tolerance, maxiter)

Return `(positions, converged, iterations)` for one whole, locally unwrapped
molecule. Tolerance is the maximum relative **squared-distance** residual.
No coordinates are published by the GPU caller unless the solve converges.
"""
@inline function shake_water(old::NTuple{3,SVector{3,T}}, trial::NTuple{3,SVector{3,T}},
                             w::NTuple{3,T}, lengths2::NTuple{3,T}, tolerance::T,
                             maxiter::Integer) where {T}
    b = _edges(old)
    x = trial
    for it in 0:maxiter
        err = distance_error(x, lengths2)
        isfinite(err) || return trial, false, it
        err <= tolerance && return x, true, it
        it == maxiter && break
        d = _edges(x)
        rhs = SVector{3,T}((lengths2[1] - _dot3(d[1], d[1])) / T(2),
                           (lengths2[2] - _dot3(d[2], d[2])) / T(2),
                           (lengths2[3] - _dot3(d[3], d[3])) / T(2))
        a, c, e = _mass_rows(d, b, w)
        λ, ok = _solve3(a, c, e, rhs)
        ok || return trial, false, it
        dx = _increments(b, w, λ)
        x = (x[1] + dx[1], x[2] + dx[2], x[3] + dx[3])
    end
    return trial, false, maxiter
end

"""
    rattle_water(positions, velocities, inverse_masses)

Mass-metric velocity projection onto `r_ij ⋅ v_ij = 0`. Returns
`(velocities, success)`. Removes only the three constrained velocity modes.
"""
@inline function rattle_water(x::NTuple{3,SVector{3,T}}, v::NTuple{3,SVector{3,T}},
                              w::NTuple{3,T}) where {T}
    d, dv = _edges(x), _edges(v)
    rhs = SVector{3,T}(-_dot3(d[1], dv[1]), -_dot3(d[2], dv[2]), -_dot3(d[3], dv[3]))
    a, c, e = _mass_rows(d, d, w)
    λ, ok = _solve3(a, c, e, rhs)
    ok || return v, false
    correction = _increments(d, w, λ)
    return (v[1] + correction[1], v[2] + correction[2], v[3] + correction[3]), true
end

@inline _image(v::SVector{3,T}, box::NTuple{3,T}) where {T} =
    SVector{3,T}(v[1] - round(v[1] / box[1]) * box[1],
                 v[2] - round(v[2] / box[2]) * box[2],
                 v[3] - round(v[3] / box[3]) * box[3])

# Relative coordinates near the oxygen avoid subtracting two large absolute
# coordinates during iteration and handle molecules split across the PBC.
@inline function local_water(x::NTuple{3,SVector{3,T}}, origin::SVector{3,T},
                             box::NTuple{3,T}) where {T}
    return (_image(x[1] - origin, box), _image(x[2] - origin, box),
            _image(x[3] - origin, box))
end

"""
    constraint_force_water(x, v, force, inverse_masses)

Instantaneous continuous-time constraint forces. Differentiating each
`dot(rij, vij) = 0` gives `dot(rij, aij) + dot(vij, vij) = 0`.
Solve the mass-metric system for the three multipliers. These forces are
for the pressure estimator only: SHAKE/RATTLE already applies the discrete
constraint impulses in the integrator, so adding them to its kicks would
double count constraints.
"""
@inline function constraint_force_water(x::NTuple{3,SVector{3,T}},
                                        v::NTuple{3,SVector{3,T}},
                                        force::NTuple{3,SVector{3,T}},
                                        w::NTuple{3,T}) where {T}
    d, dv = _edges(x), _edges(v)
    da = _edges((w[1]*force[1], w[2]*force[2], w[3]*force[3]))
    rhs = SVector{3,T}(-_dot3(d[1], da[1]) - _dot3(dv[1], dv[1]),
                       -_dot3(d[2], da[2]) - _dot3(dv[2], dv[2]),
                       -_dot3(d[3], da[3]) - _dot3(dv[3], dv[3]))
    a, c, e = _mass_rows(d, d, w)
    λ, ok = _solve3(a, c, e, rhs)
    f = _increments(d, (one(T), one(T), one(T)), λ)
    return f, ok
end

@inline function constraint_tensor_water(x::NTuple{3,SVector{3,T}},
                                         f::NTuple{3,SVector{3,T}}) where {T}
    # Zero net constraint force makes the tensor origin independent.
    r2, r3 = x[2] - x[1], x[3] - x[1]
    return SVector{6,T}(r2[1]*f[2][1] + r3[1]*f[3][1],
                        r2[2]*f[2][2] + r3[2]*f[3][2],
                        r2[3]*f[2][3] + r3[3]*f[3][3],
                        r2[1]*f[2][2] + r3[1]*f[3][2],
                        r2[1]*f[2][3] + r3[1]*f[3][3],
                        r2[2]*f[2][3] + r3[2]*f[3][3])
end

"""Use Float64 internal arithmetic and closed-form analytic SETTLE for rigid-water
position/velocity constraints even when state buffers are Float32. Set to `false`
for legacy native-precision SHAKE/RATTLE (diagnostic/regression comparisons)."""
const SETTLE_F64 = Ref(true)

@inline _sv64(v::SVector{3,T}) where {T} = SVector{3,Float64}(Float64(v[1]), Float64(v[2]), Float64(v[3]))
@inline _w3_64(x::NTuple{3,SVector{3,T}}) where {T} = (_sv64(x[1]), _sv64(x[2]), _sv64(x[3]))
@inline _t3_64(t::NTuple{3,T}) where {T} = (Float64(t[1]), Float64(t[2]), Float64(t[3]))

"""
    settle_water(old, trial, inverse_masses, squared_lengths)

Closed-form analytic SETTLE (Miyamoto & Kollman 1992) in Float64 for a symmetric
three-site rigid water `(O, H1, H2)` (`w[2] == w[3]`, `lengths2[1] == lengths2[2]`).
Satisfies the exact SHAKE constraint equations (impulses in the old-triangle plane
with zero net force and zero net torque about the old plane normal) to Float64
machine precision without trig calls or iteration. Returns `(positions, success)`.
"""
@inline function settle_water(old::NTuple{3,SVector{3,Float64}},
                              trial::NTuple{3,SVector{3,Float64}},
                              w::NTuple{3,Float64},
                              lengths2::NTuple{3,Float64})
    abs(w[2] - w[3]) <= 1e-12 * max(w[2], w[3]) || return trial, false
    abs(lengths2[1] - lengths2[2]) <= 1e-12 * max(lengths2[1], lengths2[2]) || return trial, false
    a0, b0, c0 = old
    a1, b1, c1 = trial
    mA = inv(w[1])
    mB = inv(w[2])
    M = mA + 2.0 * mB
    invM = inv(M)
    fA = mA * invM
    fB = mB * invM
    rc = 0.5 * sqrt(lengths2[3])
    h2 = lengths2[1] - rc * rc
    h2 > 0.0 || return trial, false
    h = sqrt(h2)
    ra = 2.0 * fB * h
    rb = fA * h

    b0a = b0 - a0
    c0a = c0 - a0
    zvec = _cross3(b0a, c0a)
    zn2 = _dot3(zvec, zvec)
    (isfinite(zn2) && zn2 > 1e-24) || return trial, false
    ez = zvec * inv(sqrt(zn2))

    d0 = fA * a1 + fB * (b1 + c1)
    a1p = a1 - d0
    b1p = b1 - d0
    c1p = c1 - d0

    xvec = _cross3(a1p, ez)
    xn2 = _dot3(xvec, xvec)
    (isfinite(xn2) && xn2 > 1e-24) || return trial, false
    ex = xvec * inv(sqrt(xn2))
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

    sphi = ZA1 / ra
    cphi2 = 1.0 - sphi * sphi
    (isfinite(cphi2) && cphi2 > 1e-12) || return trial, false
    cphi = sqrt(cphi2)

    spsi = (ZB1 - ZC1) / (2.0 * rc * cphi)
    cpsi2 = 1.0 - spsi * spsi
    (isfinite(cpsi2) && cpsi2 > 1e-12) || return trial, false
    cpsi = sqrt(cpsi2)

    yA2 = ra * cphi
    xB2 = -rc * cpsi; yB2 = -rb * cphi - rc * spsi * sphi
    xC2 =  rc * cpsi; yC2 = -rb * cphi + rc * spsi * sphi

    alpha = fA * (YA0 * yA2) + fB * (XB0 * xB2 + YB0 * yB2 + XC0 * xC2 + YC0 * yC2)
    beta  = fA * (XA0 * yA2) + fB * (XB0 * yB2 - YB0 * xB2 + XC0 * yC2 - YC0 * xC2)
    gamma = fA * (XA0 * YA1) + fB * (XB0 * YB1 - YB0 * XB1 + XC0 * YC1 - YC0 * XC1)

    D = alpha * alpha + beta * beta
    S2 = D - gamma * gamma
    (isfinite(D) && isfinite(S2) && D > 1e-24 && S2 >= 0.0) || return trial, false
    S = sqrt(S2)
    invD = inv(D)
    sth = (alpha * gamma - beta * S) * invD
    cth = (beta * gamma + alpha * S) * invD

    xA3 = -yA2 * sth;            yA3 = yA2 * cth
    xB3 = xB2 * cth - yB2 * sth; yB3 = xB2 * sth + yB2 * cth
    xC3 = xC2 * cth - yC2 * sth; yC3 = xC2 * sth + yC2 * cth

    a3 = d0 + xA3 * ex + yA3 * ey + ZA1 * ez
    b3 = d0 + xB3 * ex + yB3 * ey + ZB1 * ez
    c3 = d0 + xC3 * ex + yC3 * ey + ZC1 * ez
    ok = isfinite(a3[1]) & isfinite(a3[2]) & isfinite(a3[3]) &
         isfinite(b3[1]) & isfinite(b3[2]) & isfinite(b3[3]) &
         isfinite(c3[1]) & isfinite(c3[2]) & isfinite(c3[3])
    return ok ? ((a3, b3, c3), true) : (trial, false)
end

"""
    constrain_water_f64(old, trial, inverse_masses, squared_lengths, tolerance, maxiter)

Solve three-site rigid-water position constraints in Float64 using closed-form
analytic `settle_water` for symmetric waters, falling back to Float64 `shake_water`
for asymmetric waters or extreme rotations. Honors `maxiter <= 0`.
"""
@inline function constrain_water_f64(old::NTuple{3,SVector{3,Float64}},
                                     trial::NTuple{3,SVector{3,Float64}},
                                     w::NTuple{3,Float64},
                                     lengths2::NTuple{3,Float64},
                                     tolerance::Float64,
                                     maxiter::Integer)
    if maxiter <= 0
        err = distance_error(trial, lengths2)
        return trial, isfinite(err) && err <= tolerance, Int32(0)
    end
    x, ok = settle_water(old, trial, w, lengths2)
    ok && return x, true, Int32(0)
    return shake_water(old, trial, w, lengths2, min(tolerance, 1e-13), maxiter)
end
