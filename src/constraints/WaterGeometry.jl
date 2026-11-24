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
    scale2 = _dot3(a, a) * _dot3(b, b) * _dot3(c, c)
    if T === Float64
        tol2 = (16.0 * eps(Float64))^2
        ok = isfinite(det) && isfinite(scale2) &&
             ((scale2 > 1e-250 && scale2 < 1e250) ? (det * det > tol2 * scale2) :
              (abs(det) > 16.0 * eps(Float64) * sqrt(_dot3(a, a)) * sqrt(_dot3(b, b)) * sqrt(_dot3(c, c))))
    else
        scale = (scale2 > 1f-30 && scale2 < 1f30) ? sqrt(scale2) :
                (sqrt(_dot3(a, a)) * sqrt(_dot3(b, b)) * sqrt(_dot3(c, c)))
        ok = isfinite(det) && isfinite(scale) && abs(det) > 16eps(T) * scale
    end
    ok || return SVector{3,T}(zero(T), zero(T), zero(T)), false
    inv_det = inv(det)
    v = (rhs[1] * bc + rhs[2] * _cross3(c, a) + rhs[3] * _cross3(a, b)) * inv_det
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
@inline _image_inv(v::SVector{3,T}, box::NTuple{3,T}, inv_box::NTuple{3,T}) where {T} =
    SVector{3,T}(v[1] - round(v[1] * inv_box[1]) * box[1],
                 v[2] - round(v[2] * inv_box[2]) * box[2],
                 v[3] - round(v[3] * inv_box[3]) * box[3])

@inline function local_water(x::NTuple{3,SVector{3,T}}, origin::SVector{3,T},
                             box::NTuple{3,T}) where {T}
    return (_image(x[1] - origin, box), _image(x[2] - origin, box),
            _image(x[3] - origin, box))
end

@inline function local_water_inv(x::NTuple{3,SVector{3,T}}, origin::SVector{3,T},
                                 box::NTuple{3,T}, inv_box::NTuple{3,T}) where {T}
    return (_image_inv(x[1] - origin, box, inv_box),
            _image_inv(x[2] - origin, box, inv_box),
            _image_inv(x[3] - origin, box, inv_box))
end

@inline function local_water_origin1_inv(x::NTuple{3,SVector{3,T}},
                                         box::NTuple{3,T}, inv_box::NTuple{3,T}) where {T}
    o = x[1]
    return (SVector{3,T}(zero(T), zero(T), zero(T)),
            _image_inv(x[2] - o, box, inv_box),
            _image_inv(x[3] - o, box, inv_box))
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
to use `SETTLE_MODE[]` (default `:df64` 3-lane warp-cooperative `FloatFloat`)."""
const SETTLE_F64 = Ref(false)

"""Rigid-water SETTLE/RATTLE arithmetic mode for Float32 states (`Float64` states
always use exact `Float64`):
- `:df64` (default): 3-lane warp-cooperative Dekker-Knuth `FloatFloat` (~48-bit precision
  on 100%-rate FP32 pipes, `max|dOH| < 1e-12`).
- `:f32`: legacy native Float32 SETTLE/RATTLE (diagnostic/regression comparisons).
- `:f64`: exact Float64 SETTLE/RATTLE (equivalent to `SETTLE_F64[] = true`)."""
const SETTLE_MODE = Ref(:df64)

@inline function effective_settle_mode(::Type{T}) where {T}
    T === Float64 && return :f64
    SETTLE_F64[] && return :f64
    m = SETTLE_MODE[]
    (m === :df64 || m === :f32 || m === :f64) ||
        throw(ArgumentError("SETTLE_MODE must be :df64, :f32, or :f64; got :$m"))
    return m
end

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

    oh2 = lengths2[1]
    oh4 = oh2 * oh2
    zn2_min = max(1e-24 * oh4, floatmin(Float64))
    xn2_min = max(1e-24 * ra * ra, floatmin(Float64))
    D_min = max(1e-24 * oh4, floatmin(Float64))

    b0a = b0 - a0
    c0a = c0 - a0
    zvec = _cross3(b0a, c0a)
    zn2 = _dot3(zvec, zvec)
    (isfinite(zn2) && zn2 > zn2_min) || return trial, false
    ez = zvec * inv(sqrt(zn2))

    d0 = fA * a1 + fB * (b1 + c1)
    a1p = a1 - d0
    b1p = b1 - d0
    c1p = c1 - d0

    xvec = _cross3(a1p, ez)
    xn2 = _dot3(xvec, xvec)
    (isfinite(xn2) && xn2 > xn2_min) || return trial, false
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
    (isfinite(D) && isfinite(S2) && D > D_min && S2 >= 0.0) || return trial, false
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
struct SettleConsts
    rc::Float64
    inv_2rc::Float64
    h::Float64
    symmetric_geom::Bool
    uniform_mass::Bool
    fA::Float64
    fB::Float64
    ra::Float64
    inv_ra::Float64
    rb::Float64
    half_mA::Float64
    half_mB::Float64
    # Exact symmetric 3×3 RATTLE mass-metric inverse M = A⁻¹ for uniform rigid waters:
    # λ1 = rm11*r1 + rm12*r2 + rm13*r3, λ2 = rm12*r1 + rm11*r2 + rm13*r3,
    # λ3 = rm13*(r1 + r2) + rm33*r3.
    rm11::Float64
    rm12::Float64
    rm13::Float64
    rm33::Float64
end

function make_settle_consts(lengths2_f64::NTuple{3,Float64}, atoms::AbstractVector{NTuple{3,Int32}}, masses)
    rc = 0.5 * sqrt(lengths2_f64[3])
    h2 = lengths2_f64[1] - rc * rc
    sym_geom = (abs(lengths2_f64[1] - lengths2_f64[2]) <= 1e-12 * max(lengths2_f64[1], lengths2_f64[2])) &&
               (h2 > 0.0) && (rc > 0.0)
    h = sym_geom ? sqrt(h2) : 0.0
    inv_2rc = sym_geom ? inv(2.0 * rc) : 0.0
    if sym_geom && !isempty(atoms)
        mO0 = Float64(masses[atoms[1][1]])
        mH0 = Float64(masses[atoms[1][2]])
        mH1 = Float64(masses[atoms[1][3]])
        unif = (abs(mH1 - mH0) <= 1e-12 * max(mH0, mH1)) && (mO0 > 0.0) && (mH0 > 0.0)
        if unif
            for t in atoms
                if Float64(masses[t[1]]) != mO0 || Float64(masses[t[2]]) != mH0 || Float64(masses[t[3]]) != mH0
                    unif = false
                    break
                end
            end
        end
        if unif
            invM = inv(mO0 + 2.0 * mH0)
            fA = mO0 * invM
            fB = mH0 * invM
            ra = 2.0 * fB * h
            inv_ra = inv(ra)
            rb = fA * h
            wO = inv(mO0); wH = inv(mH0)
            Loh2 = lengths2_f64[1]; Lhh2 = lengths2_f64[3]
            p_r = (wO + wH) * Loh2
            q_r = wO * (Loh2 - 0.5 * Lhh2)
            s_r = 0.5 * wH * Lhh2
            t_r = 2.0 * wH * Lhh2
            Dsym = (p_r + q_r) * t_r - 2.0 * s_r * s_r
            rm11 = 0.5 * (t_r / Dsym + inv(p_r - q_r))
            rm12 = 0.5 * (t_r / Dsym - inv(p_r - q_r))
            rm13 = -s_r / Dsym
            rm33 = (p_r + q_r) / Dsym
            return SettleConsts(rc, inv_2rc, h, true, true, fA, fB, ra, inv_ra, rb, 0.5 * mO0, 0.5 * mH0,
                                rm11, rm12, rm13, rm33)
        end
    end
    return SettleConsts(rc, inv_2rc, h, sym_geom, false, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                        0.0, 0.0, 0.0, 0.0)
end

"""
    rattle_water_fast(positions, velocities, inverse_masses, sc)

Exact rigid-water velocity projection using the precomputed symmetric 3×3
mass-metric inverse stored in `sc::SettleConsts` when the water geometry and
masses are uniform; falls back to general `rattle_water` otherwise.
"""
# Exact 53-bit IEEE Float64 rsqrt and inv seeded from Float32 hardware SFU + 2 Newton steps.
# Pure Julia (identical on CPU and GPU); avoids ~30-op software FP64 div/sqrt on SM 86.
@inline function _fast_rsqrt64(x::Float64)
    if !(1e-35 < x < 1e35)
        return inv(sqrt(x))
    end
    y = Float64(inv(sqrt(Float32(x))))
    h = 0.5 * x
    y = y * muladd(-h, y * y, 1.5)
    y = y * muladd(-h, y * y, 1.5)
    return y
end

@inline function _fast_inv64(x::Float64)
    ax = abs(x)
    if !(1e-35 < ax < 1e35)
        return inv(x)
    end
    y = Float64(inv(Float32(x)))
    y = y * muladd(-x, y, 2.0)
    y = y * muladd(-x, y, 2.0)
    return y
end

@inline function _rattle_water_uniform(x::NTuple{3,SVector{3,T}}, v::NTuple{3,SVector{3,T}},
                                       w::NTuple{3,T}, sc::SettleConsts) where {T}
    d, dv = _edges(x), _edges(v)
    r1 = -_dot3(d[1], dv[1])
    r2 = -_dot3(d[2], dv[2])
    r3 = -_dot3(d[3], dv[3])
    m11 = T(sc.rm11); m12 = T(sc.rm12); m13 = T(sc.rm13); m33 = T(sc.rm33)
    l1 = muladd(m11, r1, muladd(m12, r2, m13 * r3))
    l2 = muladd(m12, r1, muladd(m11, r2, m13 * r3))
    l3 = muladd(m13, r1 + r2, m33 * r3)
    ok = isfinite(l1) & isfinite(l2) & isfinite(l3)
    ok || return v, false
    corr = _increments(d, w, SVector{3,T}(l1, l2, l3))
    return (v[1] + corr[1], v[2] + corr[2], v[3] + corr[3]), true
end

@inline function rattle_water_fast(x::NTuple{3,SVector{3,T}}, v::NTuple{3,SVector{3,T}},
                                   w::NTuple{3,T}, sc::SettleConsts, ::Val{UNIFORM}) where {T,UNIFORM}
    return UNIFORM ? _rattle_water_uniform(x, v, w, sc) : rattle_water(x, v, w)
end

@inline function rattle_water_fast(x::NTuple{3,SVector{3,T}}, v::NTuple{3,SVector{3,T}},
                                   w::NTuple{3,T}, sc::SettleConsts) where {T}
    return (sc.symmetric_geom && sc.uniform_mass) ? _rattle_water_uniform(x, v, w, sc) : rattle_water(x, v, w)
end

@inline function settle_water_fast(old::NTuple{3,SVector{3,Float64}},
                                   trial::NTuple{3,SVector{3,Float64}},
                                   w::NTuple{3,Float64},
                                   sc::SettleConsts)
    sc.symmetric_geom || return trial, false
    if sc.uniform_mass
        fA = sc.fA; fB = sc.fB; ra = sc.ra; inv_ra = sc.inv_ra; rb = sc.rb
    else
        abs(w[2] - w[3]) <= 1e-12 * max(w[2], w[3]) || return trial, false
        inv_wsum = inv(w[2] + 2.0 * w[1])
        fA = w[2] * inv_wsum
        fB = w[1] * inv_wsum
        ra = 2.0 * fB * sc.h
        inv_ra = inv(ra)
        rb = fA * sc.h
    end
    rc = sc.rc
    inv_2rc = sc.inv_2rc
    oh2 = rc * rc + sc.h * sc.h
    oh4 = oh2 * oh2
    zn2_min = max(1e-24 * oh4, floatmin(Float64))
    xn2_min = max(1e-24 * ra * ra, floatmin(Float64))
    D_min = max(1e-24 * oh4, floatmin(Float64))

    a0, b0, c0 = old
    a1, b1, c1 = trial
    b0a = b0 - a0
    c0a = c0 - a0
    zvec = _cross3(b0a, c0a)
    zn2 = _dot3(zvec, zvec)
    (isfinite(zn2) && zn2 > zn2_min) || return trial, false
    ez = zvec * _fast_rsqrt64(zn2)

    d0 = fA * a1 + fB * (b1 + c1)
    a1p = a1 - d0
    b1p = b1 - d0
    c1p = c1 - d0

    xvec = _cross3(a1p, ez)
    xn2 = _dot3(xvec, xvec)
    (isfinite(xn2) && xn2 > xn2_min) || return trial, false
    ex = xvec * _fast_rsqrt64(xn2)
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
    cphi2 = muladd(-sphi, sphi, 1.0)
    (isfinite(cphi2) && cphi2 > 1e-12) || return trial, false
    inv_cphi = _fast_rsqrt64(cphi2)
    cphi = cphi2 * inv_cphi

    spsi = (ZB1 - ZC1) * inv_2rc * inv_cphi
    cpsi2 = muladd(-spsi, spsi, 1.0)
    (isfinite(cpsi2) && cpsi2 > 1e-12) || return trial, false
    cpsi = cpsi2 * _fast_rsqrt64(cpsi2)

    yA2 = ra * cphi
    xB2 = -rc * cpsi; yB2 = -rb * cphi - rc * spsi * sphi
    xC2 =  rc * cpsi; yC2 = -rb * cphi + rc * spsi * sphi

    alpha = fA * (YA0 * yA2) + fB * (XB0 * xB2 + YB0 * yB2 + XC0 * xC2 + YC0 * yC2)
    beta  = fA * (XA0 * yA2) + fB * (XB0 * yB2 - YB0 * xB2 + XC0 * yC2 - YC0 * xC2)
    gamma = fA * (XA0 * YA1) + fB * (XB0 * YB1 - YB0 * XB1 + XC0 * YC1 - YC0 * XC1)

    D = muladd(alpha, alpha, beta * beta)
    S2 = muladd(-gamma, gamma, D)
    (isfinite(D) && isfinite(S2) && D > D_min && S2 >= 0.0) || return trial, false
    S = (S2 > 1e-30 * oh4 && 1e-35 < S2 < 1e35) ? (S2 * _fast_rsqrt64(S2)) : sqrt(S2)
    invD = _fast_inv64(D)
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

@inline function _shake_water_fallback(old::NTuple{3,SVector{3,Float64}},
                                         trial::NTuple{3,SVector{3,Float64}},
                                         w::NTuple{3,Float64},
                                         lengths2::NTuple{3,Float64},
                                         tolerance::Float64,
                                         maxiter::Int32)
    return shake_water(old, trial, w, lengths2, min(tolerance, 1e-13), maxiter)
end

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
    return _shake_water_fallback(old, trial, w, lengths2, tolerance, Int32(maxiter))
end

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

# Closed-form analytic SETTLE in native Float32 (local water frame around O, ~4e-8 nm error,
# 5-15x finer than Float32 coordinate storage). Falls back to @noinline shake_water if
# asymmetric or extreme rotation.
@inline function settle_water_fast(old::NTuple{3,SVector{3,Float32}},
                                   trial::NTuple{3,SVector{3,Float32}},
                                   w::NTuple{3,Float32},
                                   sc::SettleConsts)
    sc.symmetric_geom || return trial, false
    if sc.uniform_mass
        fA = Float32(sc.fA); fB = Float32(sc.fB)
        ra = Float32(sc.ra); inv_ra = Float32(sc.inv_ra); rb = Float32(sc.rb)
    else
        abs(w[2] - w[3]) <= 1f-6 * max(w[2], w[3]) || return trial, false
        inv_wsum = inv(w[2] + 2.0f0 * w[1])
        fA = w[2] * inv_wsum
        fB = w[1] * inv_wsum
        h = Float32(sc.h)
        ra = 2.0f0 * fB * h
        inv_ra = inv(ra)
        rb = fA * h
    end
    rc = Float32(sc.rc)
    inv_2rc = Float32(sc.inv_2rc)
    h32 = Float32(sc.h)
    oh2 = rc * rc + h32 * h32
    oh4 = oh2 * oh2
    zn2_min = max(1f-12 * oh4, floatmin(Float32))
    xn2_min = max(1f-12 * ra * ra, floatmin(Float32))
    D_min = max(1f-12 * oh4, floatmin(Float32))

    a0, b0, c0 = old
    a1, b1, c1 = trial
    b0a = b0 - a0
    c0a = c0 - a0
    zvec = _cross3(b0a, c0a)
    zn2 = _dot3(zvec, zvec)
    (isfinite(zn2) && zn2 > zn2_min) || return trial, false
    ez = zvec * inv(sqrt(zn2))

    d0 = fA * a1 + fB * (b1 + c1)
    a1p = a1 - d0
    b1p = b1 - d0
    c1p = c1 - d0

    xvec = _cross3(a1p, ez)
    xn2 = _dot3(xvec, xvec)
    (isfinite(xn2) && xn2 > xn2_min) || return trial, false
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

    sphi = ZA1 * inv_ra
    cphi2 = 1.0f0 - sphi * sphi
    (isfinite(cphi2) && cphi2 > 1f-6) || return trial, false
    inv_cphi = inv(sqrt(cphi2))
    cphi = cphi2 * inv_cphi

    spsi = (ZB1 - ZC1) * inv_2rc * inv_cphi
    cpsi2 = 1.0f0 - spsi * spsi
    (isfinite(cpsi2) && cpsi2 > 1f-6) || return trial, false
    cpsi = sqrt(cpsi2)

    yA2 = ra * cphi
    xB2 = -rc * cpsi; yB2 = -rb * cphi - rc * spsi * sphi
    xC2 =  rc * cpsi; yC2 = -rb * cphi + rc * spsi * sphi

    alpha = fA * (YA0 * yA2) + fB * (XB0 * xB2 + YB0 * yB2 + XC0 * xC2 + YC0 * yC2)
    beta  = fA * (XA0 * yA2) + fB * (XB0 * yB2 - YB0 * xB2 + XC0 * yC2 - YC0 * xC2)
    gamma = fA * (XA0 * YA1) + fB * (XB0 * YB1 - YB0 * XB1 + XC0 * YC1 - YC0 * XC1)

    D = alpha * alpha + beta * beta
    S2 = muladd(alpha, alpha, (beta - gamma) * (beta + gamma))
    (isfinite(D) && isfinite(S2) && D > D_min && S2 >= 0.0f0) || return trial, false
    S = sqrt(S2)
    invD = inv(D)
    sth = (alpha * gamma - beta * S) * invD
    cth = (beta * gamma + alpha * S) * invD

    xA3 = -yA2 * sth;            yA3 = yA2 * cth
    xB3 = xB2 * cth - yB2 * sth; yB3 = xB2 * sth + yB2 * cth
    xC3 = xC2 * cth - yC2 * sth; yC3 = xC2 * sth + yC2 * cth

    a3_0 = d0 + xA3 * ex + yA3 * ey + ZA1 * ez
    b3_0 = d0 + xB3 * ex + yB3 * ey + ZB1 * ez
    c3_0 = d0 + xC3 * ex + yC3 * ey + ZC1 * ez
    # Project out any Float32 center-of-mass rounding residual uniformly (preserves all
    # three bond lengths identically) and enforce exact zero net linear impulse so
    # dividing (x - trial) / dt does not accumulate COM momentum drift.
    com_err = fA * (a3_0 - a1) + fB * ((b3_0 - b1) + (c3_0 - c1))
    b3 = b3_0 - com_err
    c3 = c3_0 - com_err
    a3 = a1 - (fB / fA) * ((b3 - b1) + (c3 - c1))
    ok = isfinite(a3[1]) & isfinite(a3[2]) & isfinite(a3[3]) &
         isfinite(b3[1]) & isfinite(b3[2]) & isfinite(b3[3]) &
         isfinite(c3[1]) & isfinite(c3[2]) & isfinite(c3[3])
    return ok ? ((a3, b3, c3), true) : (trial, false)
end

@inline function _shake_water_fallback(old::NTuple{3,SVector{3,Float32}},
                                         trial::NTuple{3,SVector{3,Float32}},
                                         w::NTuple{3,Float32},
                                         lengths2::NTuple{3,Float32},
                                         tolerance::Float32,
                                         maxiter::Int32)
    return shake_water(old, trial, w, lengths2, tolerance, maxiter)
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

# ==============================================================================
# Dekker-Knuth FloatFloat (`:df64`) SETTLE + RATTLE (scalar CPU/GPU + 3-lane warp)
# ==============================================================================

struct SettleDF64
    rc::FloatFloat
    inv_2rc::FloatFloat
    fA::FloatFloat
    fB::FloatFloat
    ra::FloatFloat
    inv_ra::FloatFloat
    rb::FloatFloat
    rm11::FloatFloat
    rm12::FloatFloat
    rm13::FloatFloat
    rm33::FloatFloat
    wO::FloatFloat
    wH::FloatFloat
    half_mO::Float32
    half_mH::Float32
end

function make_settle_df64(sc::SettleConsts)
    wO = sc.uniform_mass ? inv(2.0 * sc.half_mA) : 0.0
    wH = sc.uniform_mass ? inv(2.0 * sc.half_mB) : 0.0
    return SettleDF64(
        FloatFloat(sc.rc), FloatFloat(sc.inv_2rc),
        FloatFloat(sc.fA), FloatFloat(sc.fB),
        FloatFloat(sc.ra), FloatFloat(sc.inv_ra), FloatFloat(sc.rb),
        FloatFloat(sc.rm11), FloatFloat(sc.rm12), FloatFloat(sc.rm13), FloatFloat(sc.rm33),
        FloatFloat(wO), FloatFloat(wH),
        Float32(sc.half_mA), Float32(sc.half_mB),
    )
end

@inline function _mic_ff(a::Float32, b::Float32, L::Float32, invL::Float32)
    d = two_diff(a, b)
    k = round(d.hi * invL)
    return d - two_prod(k, L)
end

@inline function _sv_ff(v::SVector{3,Float32})
    return SVector{3,FloatFloat}(FloatFloat(v[1], 0.0f0), FloatFloat(v[2], 0.0f0), FloatFloat(v[3], 0.0f0))
end

@inline function _sv_ff(v::SVector{3,Float64})
    return SVector{3,FloatFloat}(FloatFloat(v[1]), FloatFloat(v[2]), FloatFloat(v[3]))
end

@inline function _sv_f64(v::SVector{3,FloatFloat})
    return SVector{3,Float64}(Float64(v[1]), Float64(v[2]), Float64(v[3]))
end

@inline function _sv_f32(v::SVector{3,FloatFloat})
    return SVector{3,Float32}(Float32(v[1]), Float32(v[2]), Float32(v[3]))
end

@inline function rattle_water_df64(x::NTuple{3,SVector{3,FloatFloat}},
                                   v::NTuple{3,SVector{3,FloatFloat}},
                                   sc_df::SettleDF64)
    d = _edges(x)
    dv = _edges(v)
    r1 = -_dot3(d[1], dv[1])
    r2 = -_dot3(d[2], dv[2])
    r3 = -_dot3(d[3], dv[3])
    l1 = sc_df.rm11 * r1 + sc_df.rm12 * r2 + sc_df.rm13 * r3
    l2 = sc_df.rm12 * r1 + sc_df.rm11 * r2 + sc_df.rm13 * r3
    l3 = sc_df.rm13 * (r1 + r2) + sc_df.rm33 * r3
    ok = isfinite(l1) & isfinite(l2) & isfinite(l3)
    ok || return v, false
    p1 = l1 * d[1]; p2 = l2 * d[2]; p3 = l3 * d[3]
    u1 = v[1] + sc_df.wO * (p1 + p2)
    u2 = v[2] + sc_df.wH * (p3 - p1)
    u3 = v[3] - sc_df.wH * (p2 + p3)
    return (u1, u2, u3), true
end

@inline function settle_water_df64(old::NTuple{3,SVector{3,FloatFloat}},
                                   trial::NTuple{3,SVector{3,FloatFloat}},
                                   sc_df::SettleDF64)
    h_hi = sc_df.ra.hi + sc_df.rb.hi
    oh2_hi = sc_df.rc.hi * sc_df.rc.hi + h_hi * h_hi
    oh4_hi = oh2_hi * oh2_hi
    ra2_hi = sc_df.ra.hi * sc_df.ra.hi
    zn2_min = max(1.0f-24 * oh4_hi, floatmin(Float32))
    xn2_min = max(1.0f-24 * ra2_hi, floatmin(Float32))
    D_min = max(1.0f-24 * oh4_hi, floatmin(Float32))

    a0, b0, c0 = old
    a1, b1, c1 = trial
    b0a = b0 - a0
    c0a = c0 - a0
    zvec = _cross3(b0a, c0a)
    zn2 = _dot3(zvec, zvec)
    (isfinite(zn2) && zn2 > zn2_min) || return trial, false
    ez = zvec * rsqrt(zn2)

    d0 = sc_df.fA * a1 + sc_df.fB * (b1 + c1)
    a1p = a1 - d0
    b1p = b1 - d0
    c1p = c1 - d0

    xvec = _cross3(a1p, ez)
    xn2 = _dot3(xvec, xvec)
    (isfinite(xn2) && xn2 > xn2_min) || return trial, false
    ex = xvec * rsqrt(xn2)
    ey = _cross3(ez, ex)

    a0p = -sc_df.fB * (b0a + c0a)
    b0p = a0p + b0a
    c0p = a0p + c0a
    XA0 = _dot3(a0p, ex); YA0 = _dot3(a0p, ey)
    XB0 = _dot3(b0p, ex); YB0 = _dot3(b0p, ey)
    XC0 = _dot3(c0p, ex); YC0 = _dot3(c0p, ey)

    YA1 = _dot3(a1p, ey); ZA1 = _dot3(a1p, ez)
    XB1 = _dot3(b1p, ex); YB1 = _dot3(b1p, ey); ZB1 = _dot3(b1p, ez)
    XC1 = _dot3(c1p, ex); YC1 = _dot3(c1p, ey); ZC1 = _dot3(c1p, ez)

    sphi = ZA1 * sc_df.inv_ra
    cphi2 = FloatFloat(1.0f0, 0.0f0) - sphi * sphi
    (isfinite(cphi2) && cphi2 > 1.0f-12) || return trial, false
    inv_cphi = rsqrt(cphi2)
    cphi = cphi2 * inv_cphi

    spsi = (ZB1 - ZC1) * sc_df.inv_2rc * inv_cphi
    cpsi2 = FloatFloat(1.0f0, 0.0f0) - spsi * spsi
    (isfinite(cpsi2) && cpsi2 > 1.0f-12) || return trial, false
    cpsi = sqrt(cpsi2)

    yA2 = sc_df.ra * cphi
    xB2 = -sc_df.rc * cpsi; yB2 = -sc_df.rb * cphi - sc_df.rc * spsi * sphi
    xC2 =  sc_df.rc * cpsi; yC2 = -sc_df.rb * cphi + sc_df.rc * spsi * sphi

    alpha = sc_df.fA * (YA0 * yA2) + sc_df.fB * (XB0 * xB2 + YB0 * yB2 + XC0 * xC2 + YC0 * yC2)
    beta  = sc_df.fA * (XA0 * yA2) + sc_df.fB * (XB0 * yB2 - YB0 * xB2 + XC0 * yC2 - YC0 * xC2)
    gamma = sc_df.fA * (XA0 * YA1) + sc_df.fB * (XB0 * YB1 - YB0 * XB1 + XC0 * YC1 - YC0 * XC1)

    D = alpha * alpha + beta * beta
    S2 = alpha * alpha + (beta - gamma) * (beta + gamma)
    (isfinite(D) && isfinite(S2) && D > D_min && S2 >= 0.0f0) || return trial, false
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

# 3-lane warp-cooperative FloatFloat RATTLE on pure scalar components (zero SVector .local spills).
# `sub` ∈ {0, 1, 2} = (O, H1, H2); `L0` is the 1-based lane index of atom O (`L1=L0+1, L2=L0+2`).
# All 32 lanes MUST enter converged with no early returns before shfl_sync.
@inline function rattle_water_warp_df64_s(rx::FloatFloat, ry::FloatFloat, rz::FloatFloat,
                                          ux::FloatFloat, uy::FloatFloat, uz::FloatFloat,
                                          sc_df::SettleDF64, sub::Int32, L0::Int32)
    L1 = L0 + Int32(1)
    L2 = L0 + Int32(2)
    src_a = sub == Int32(2) ? L1 : L0
    src_b = sub == Int32(0) ? L1 : L2
    dax = shfl_ff(rx, src_a) - shfl_ff(rx, src_b)
    day = shfl_ff(ry, src_a) - shfl_ff(ry, src_b)
    daz = shfl_ff(rz, src_a) - shfl_ff(rz, src_b)
    dvx = shfl_ff(ux, src_a) - shfl_ff(ux, src_b)
    dvy = shfl_ff(uy, src_a) - shfl_ff(uy, src_b)
    dvz = shfl_ff(uz, src_a) - shfl_ff(uz, src_b)
    r_my = -ff_dot3(dax, day, daz, dvx, dvy, dvz)
    r1 = shfl_ff(r_my, L0)
    r2 = shfl_ff(r_my, L1)
    r3 = shfl_ff(r_my, L2)
    # 3-lane parallel row solve: each lane computes only its own edge multiplier l_my.
    a1 = sub == Int32(0) ? sc_df.rm11 : (sub == Int32(1) ? sc_df.rm12 : sc_df.rm13)
    a2 = sub == Int32(0) ? sc_df.rm12 : (sub == Int32(1) ? sc_df.rm11 : sc_df.rm13)
    a3 = sub == Int32(2) ? sc_df.rm33 : sc_df.rm13
    l_my = ff_dot3(a1, a2, a3, r1, r2, r3)
    px = l_my * dax; py = l_my * day; pz = l_my * daz
    pax = shfl_ff(px, src_a); pay = shfl_ff(py, src_a); paz = shfl_ff(pz, src_a)
    pbx = shfl_ff(px, src_b); pby = shfl_ff(py, src_b); pbz = shfl_ff(pz, src_b)
    pax_s = sub == Int32(0) ? pax : -pax
    pay_s = sub == Int32(0) ? pay : -pay
    paz_s = sub == Int32(0) ? paz : -paz
    pbx_s = sub == Int32(2) ? -pbx : pbx
    pby_s = sub == Int32(2) ? -pby : pby
    pbz_s = sub == Int32(2) ? -pbz : pbz
    w_my = sub == Int32(0) ? sc_df.wO : sc_df.wH
    unx = ux + w_my * (pax_s + pbx_s)
    uny = uy + w_my * (pay_s + pby_s)
    unz = uz + w_my * (paz_s + pbz_s)
    ok_l = isfinite(l_my) & isfinite(unx) & isfinite(uny) & isfinite(unz)
    ok_i = CUDA.shfl_sync(0xffffffff, Int32(ok_l), L0) &
           CUDA.shfl_sync(0xffffffff, Int32(ok_l), L1) &
           CUDA.shfl_sync(0xffffffff, Int32(ok_l), L2)
    ok = ok_i != Int32(0)
    return (ok ? unx : ux), (ok ? uny : uy), (ok ? unz : uz), ok
end

@inline function rattle_water_warp_df64(old_my::SVector{3,FloatFloat},
                                        u_my::SVector{3,FloatFloat},
                                        sc_df::SettleDF64,
                                        sub::Int32, L0::Int32, L1::Int32, L2::Int32)
    unx, uny, unz, ok = rattle_water_warp_df64_s(
        old_my[1], old_my[2], old_my[3], u_my[1], u_my[2], u_my[3], sc_df, sub, L0)
    return SVector{3,FloatFloat}(unx, uny, unz), ok
end

# 3-lane warp-cooperative FloatFloat SETTLE on pure scalar components (zero SVector .local spills).
# Returns `(nx, ny, nz, dxx32, dxy32, dxz32, ok)` where `(nx, ny, nz)` are exact FloatFloat local
# coordinates and `(dxx32, dxy32, dxz32)` is the Float32 displacement `x_new - trial` in `(ex, ey)`.
# Recomputes `ey = ez × ex` at the end to keep peak register pressure <= 72.
@inline function settle_water_warp_df64_s(ox::FloatFloat, oy::FloatFloat, oz::FloatFloat,
                                          tx::FloatFloat, ty::FloatFloat, tz::FloatFloat,
                                          sc_df::SettleDF64, sub::Int32, L0::Int32)
    L1 = L0 + Int32(1)
    L2 = L0 + Int32(2)
    ff0 = FloatFloat(0.0f0, 0.0f0)
    ff1 = FloatFloat(1.0f0, 0.0f0)
    f_my = sub == Int32(0) ? sc_df.fA : sc_df.fB

    # Trial COM d0 and local COM-shifted trial x1p.
    wtx = f_my * tx; wty = f_my * ty; wtz = f_my * tz
    d0x = ff_sum3(shfl_ff(wtx, L0), shfl_ff(wtx, L1), shfl_ff(wtx, L2))
    d0y = ff_sum3(shfl_ff(wty, L0), shfl_ff(wty, L1), shfl_ff(wty, L2))
    d0z = ff_sum3(shfl_ff(wtz, L0), shfl_ff(wtz, L1), shfl_ff(wtz, L2))
    x1px = tx - d0x; x1py = ty - d0y; x1pz = tz - d0z

    # Old bond vectors b0a = old_H1, c0a = old_H2 (since old_O == 0).
    b0x, b0y, b0z = shfl_ff3(ox, oy, oz, L1)
    c0x, c0y, c0z = shfl_ff3(ox, oy, oz, L2)
    x0px = ox - sc_df.fB * (b0x + c0x)
    x0py = oy - sc_df.fB * (b0y + c0y)
    x0pz = oz - sc_df.fB * (b0z + c0z)

    # Orthonormal frame (ex, ey, ez); ey is discarded after projections to free 6 registers.
    h_hi = sc_df.ra.hi + sc_df.rb.hi
    oh2_hi = sc_df.rc.hi * sc_df.rc.hi + h_hi * h_hi
    oh4_hi = oh2_hi * oh2_hi
    zn2_min = max(1.0f-24 * oh4_hi, floatmin(Float32))
    xn2_min = max(1.0f-24 * (sc_df.ra.hi * sc_df.ra.hi), floatmin(Float32))
    zvx, zvy, zvz = ff_cross3(b0x, b0y, b0z, c0x, c0y, c0z)
    zn2 = ff_dot3(zvx, zvy, zvz, zvx, zvy, zvz)
    ok_zn = isfinite(zn2) & (zn2 > zn2_min)
    izn = rsqrt(ok_zn ? zn2 : ff1)
    ezx = zvx * izn; ezy = zvy * izn; ezz = zvz * izn

    a1px, a1py, a1pz = shfl_ff3(x1px, x1py, x1pz, L0)
    xvx, xvy, xvz = ff_cross3(a1px, a1py, a1pz, ezx, ezy, ezz)
    xn2 = ff_dot3(xvx, xvy, xvz, xvx, xvy, xvz)
    ok_xn = isfinite(xn2) & (xn2 > xn2_min)
    ixn = rsqrt(ok_xn ? xn2 : ff1)
    exx = xvx * ixn; exy = xvy * ixn; exz = xvz * ixn

    eyx, eyy, eyz = ff_cross3(ezx, ezy, ezz, exx, exy, exz)

    # Per-atom projections onto (ex, ey, ez); x0p, x1p, ey die right after this block.
    X0 = ff_dot3(x0px, x0py, x0pz, exx, exy, exz)
    Y0 = ff_dot3(x0px, x0py, x0pz, eyx, eyy, eyz)
    X1 = sub == Int32(0) ? ff0 : ff_dot3(x1px, x1py, x1pz, exx, exy, exz)
    Y1 = ff_dot3(x1px, x1py, x1pz, eyx, eyy, eyz)
    Z1 = ff_dot3(x1px, x1py, x1pz, ezx, ezy, ezz)

    ZA1 = shfl_ff(Z1, L0)
    ZB1 = shfl_ff(Z1, L1)
    ZC1 = shfl_ff(Z1, L2)

    sphi = ZA1 * sc_df.inv_ra
    cphi2 = 1.0f0 - sphi * sphi
    ok_phi = isfinite(cphi2) & (cphi2 > 1.0f-12)
    inv_cphi = rsqrt(ok_phi ? cphi2 : ff1)
    cphi = cphi2 * inv_cphi

    spsi = (ZB1 - ZC1) * sc_df.inv_2rc * inv_cphi
    cpsi2 = 1.0f0 - spsi * spsi
    ok_psi = isfinite(cpsi2) & (cpsi2 > 1.0f-12)
    cpsi = sqrt(ok_psi ? cpsi2 : ff1)

    # Per-atom intermediate triangle coordinates (x2, y2).
    x2 = sub == Int32(0) ? ff0 : (sub == Int32(1) ? (-sc_df.rc * cpsi) : (sc_df.rc * cpsi))
    y2 = if sub == Int32(0)
        sc_df.ra * cphi
    elseif sub == Int32(1)
        -sc_df.rb * cphi - sc_df.rc * spsi * sphi
    else
        -sc_df.rb * cphi + sc_df.rc * spsi * sphi
    end

    # 3-lane parallel sum for (alpha, beta, gamma).
    a_i = f_my * ff_mul_add2(X0, x2, Y0, y2)
    b_i = f_my * ff_mul_sub2(X0, y2, Y0, x2)
    g_i = f_my * ff_mul_sub2(X0, Y1, Y0, X1)
    alpha = ff_sum3(shfl_ff(a_i, L0), shfl_ff(a_i, L1), shfl_ff(a_i, L2))
    beta  = ff_sum3(shfl_ff(b_i, L0), shfl_ff(b_i, L1), shfl_ff(b_i, L2))
    gamma = ff_sum3(shfl_ff(g_i, L0), shfl_ff(g_i, L1), shfl_ff(g_i, L2))

    a2 = alpha * alpha
    D = a2 + beta * beta
    S2 = a2 + (beta - gamma) * (beta + gamma)
    ok_DS = isfinite(D) & isfinite(S2) & (D > zn2_min) & (S2 >= 0.0f0)
    S = sqrt(ok_DS ? S2 : ff0)
    invD = inv(ok_DS ? D : ff1)
    sth = ff_mul_sub2(alpha, gamma, beta, S) * invD
    cth = ff_mul_add2(beta, gamma, alpha, S) * invD

    X3 = ff_mul_sub2(x2, cth, y2, sth)
    Y3 = ff_mul_add2(x2, sth, y2, cth)

    # Recompute ey = ez × ex to avoid holding 6 registers live across the trig block.
    eyx2, eyy2, eyz2 = ff_cross3(ezx, ezy, ezz, exx, exy, exz)
    nx = ff_add_dot3(d0x, X3, Y3, Z1, exx, eyx2, ezx)
    ny = ff_add_dot3(d0y, X3, Y3, Z1, exy, eyy2, ezy)
    nz = ff_add_dot3(d0z, X3, Y3, Z1, exz, eyz2, ezz)

    dX32 = Float32(X3 - X1); dY32 = Float32(Y3 - Y1)
    dxx = fma(dX32, exx.hi, dY32 * eyx2.hi)
    dxy = fma(dX32, exy.hi, dY32 * eyy2.hi)
    dxz = fma(dX32, exz.hi, dY32 * eyz2.hi)

    ok_l = ok_zn & ok_xn & ok_phi & ok_psi & ok_DS &
           isfinite(nx) & isfinite(ny) & isfinite(nz)
    ok_i = CUDA.shfl_sync(0xffffffff, Int32(ok_l), L0) &
           CUDA.shfl_sync(0xffffffff, Int32(ok_l), L1) &
           CUDA.shfl_sync(0xffffffff, Int32(ok_l), L2)
    ok = ok_i != Int32(0)
    return (ok ? nx : tx), (ok ? ny : ty), (ok ? nz : tz),
           (ok ? dxx : 0.0f0), (ok ? dxy : 0.0f0), (ok ? dxz : 0.0f0), ok
end

@inline function settle_water_warp_df64(old_my::SVector{3,FloatFloat},
                                        trial_my::SVector{3,FloatFloat},
                                        sc_df::SettleDF64,
                                        sub::Int32, L0::Int32, L1::Int32, L2::Int32)
    nx, ny, nz, dxx, dxy, dxz, ok = settle_water_warp_df64_s(
        old_my[1], old_my[2], old_my[3], trial_my[1], trial_my[2], trial_my[3], sc_df, sub, L0)
    return SVector{3,FloatFloat}(nx, ny, nz),
           SVector{3,FloatFloat}(FloatFloat(dxx, 0.0f0), FloatFloat(dxy, 0.0f0), FloatFloat(dxz, 0.0f0)), ok
end

# Fast 24-bit IEEE Float32 inverse square root via hardware SFU rsqrt.approx + 1 Newton step.
@inline _rsqrt_approx_f32(x::Float32) = ccall("llvm.nvvm.rsqrt.approx.ftz.f", llvmcall, Cfloat, (Cfloat,), x)
@inline function _rsqrt_f32_nr(x::Float32)
    y = _rsqrt_approx_f32(x)
    return y * fma(-0.5f0 * x, y * y, 1.5f0)
end

# 3-lane warp-cooperative Float32 RATTLE on local water coordinates (~0.1 nm, 1 ULP ≈ 6e-9 nm):
# matches Float32 velocity storage precision with half the shuffles and ~8x fewer FP32 ops than df64.
@inline function rattle_water_warp_f32_s(rx::Float32, ry::Float32, rz::Float32,
                                         ux::Float32, uy::Float32, uz::Float32,
                                         sc_df::SettleDF64, sub::Int32, L0::Int32)
    L1 = L0 + Int32(1)
    L2 = L0 + Int32(2)
    src_a = sub == Int32(2) ? L1 : L0
    src_b = sub == Int32(0) ? L1 : L2
    dax = CUDA.shfl_sync(0xffffffff, rx, src_a) - CUDA.shfl_sync(0xffffffff, rx, src_b)
    day = CUDA.shfl_sync(0xffffffff, ry, src_a) - CUDA.shfl_sync(0xffffffff, ry, src_b)
    daz = CUDA.shfl_sync(0xffffffff, rz, src_a) - CUDA.shfl_sync(0xffffffff, rz, src_b)
    dvx = CUDA.shfl_sync(0xffffffff, ux, src_a) - CUDA.shfl_sync(0xffffffff, ux, src_b)
    dvy = CUDA.shfl_sync(0xffffffff, uy, src_a) - CUDA.shfl_sync(0xffffffff, uy, src_b)
    dvz = CUDA.shfl_sync(0xffffffff, uz, src_a) - CUDA.shfl_sync(0xffffffff, uz, src_b)
    r_my = -fma(dax, dvx, fma(day, dvy, daz * dvz))
    r1 = CUDA.shfl_sync(0xffffffff, r_my, L0)
    r2 = CUDA.shfl_sync(0xffffffff, r_my, L1)
    r3 = CUDA.shfl_sync(0xffffffff, r_my, L2)
    a1 = sub == Int32(0) ? sc_df.rm11.hi : (sub == Int32(1) ? sc_df.rm12.hi : sc_df.rm13.hi)
    a2 = sub == Int32(0) ? sc_df.rm12.hi : (sub == Int32(1) ? sc_df.rm11.hi : sc_df.rm13.hi)
    a3 = sub == Int32(2) ? sc_df.rm33.hi : sc_df.rm13.hi
    l_my = fma(a1, r1, fma(a2, r2, a3 * r3))
    px = l_my * dax; py = l_my * day; pz = l_my * daz
    pax = CUDA.shfl_sync(0xffffffff, px, src_a)
    pay = CUDA.shfl_sync(0xffffffff, py, src_a)
    paz = CUDA.shfl_sync(0xffffffff, pz, src_a)
    pbx = CUDA.shfl_sync(0xffffffff, px, src_b)
    pby = CUDA.shfl_sync(0xffffffff, py, src_b)
    pbz = CUDA.shfl_sync(0xffffffff, pz, src_b)
    pax_s = sub == Int32(0) ? pax : -pax
    pay_s = sub == Int32(0) ? pay : -pay
    paz_s = sub == Int32(0) ? paz : -paz
    pbx_s = sub == Int32(2) ? -pbx : pbx
    pby_s = sub == Int32(2) ? -pby : pby
    pbz_s = sub == Int32(2) ? -pbz : pbz
    w_my = sub == Int32(0) ? sc_df.wO.hi : sc_df.wH.hi
    unx = fma(w_my, pax_s + pbx_s, ux)
    uny = fma(w_my, pay_s + pby_s, uy)
    unz = fma(w_my, paz_s + pbz_s, uz)
    ok_l = isfinite(l_my) & isfinite(unx) & isfinite(uny) & isfinite(unz)
    ok_i = CUDA.shfl_sync(0xffffffff, Int32(ok_l), L0) &
           CUDA.shfl_sync(0xffffffff, Int32(ok_l), L1) &
           CUDA.shfl_sync(0xffffffff, Int32(ok_l), L2)
    ok = ok_i != Int32(0)
    return (ok ? unx : ux), (ok ? uny : uy), (ok ? unz : uz), ok
end

# 3-lane warp-cooperative Float32 SETTLE in exact local water coordinates with zero-COM-impulse
# projection (~4e-8 nm local bond error, ~40 regs/thread, 2x occupancy vs FloatFloat).
@inline function settle_water_warp_f32_s(ox::Float32, oy::Float32, oz::Float32,
                                         tx::Float32, ty::Float32, tz::Float32,
                                         sc_df::SettleDF64, sub::Int32, L0::Int32)
    L1 = L0 + Int32(1)
    L2 = L0 + Int32(2)
    fA = sc_df.fA.hi; fB = sc_df.fB.hi
    f_my = sub == Int32(0) ? fA : fB

    wtx = f_my * tx; wty = f_my * ty; wtz = f_my * tz
    d0x = CUDA.shfl_sync(0xffffffff, wtx, L0) + CUDA.shfl_sync(0xffffffff, wtx, L1) + CUDA.shfl_sync(0xffffffff, wtx, L2)
    d0y = CUDA.shfl_sync(0xffffffff, wty, L0) + CUDA.shfl_sync(0xffffffff, wty, L1) + CUDA.shfl_sync(0xffffffff, wty, L2)
    d0z = CUDA.shfl_sync(0xffffffff, wtz, L0) + CUDA.shfl_sync(0xffffffff, wtz, L1) + CUDA.shfl_sync(0xffffffff, wtz, L2)
    x1px = tx - d0x; x1py = ty - d0y; x1pz = tz - d0z

    b0x = CUDA.shfl_sync(0xffffffff, ox, L1); b0y = CUDA.shfl_sync(0xffffffff, oy, L1); b0z = CUDA.shfl_sync(0xffffffff, oz, L1)
    c0x = CUDA.shfl_sync(0xffffffff, ox, L2); c0y = CUDA.shfl_sync(0xffffffff, oy, L2); c0z = CUDA.shfl_sync(0xffffffff, oz, L2)
    x0px = fma(-fB, b0x + c0x, ox)
    x0py = fma(-fB, b0y + c0y, oy)
    x0pz = fma(-fB, b0z + c0z, oz)

    h_hi = sc_df.ra.hi + sc_df.rb.hi
    oh2_hi = sc_df.rc.hi * sc_df.rc.hi + h_hi * h_hi
    oh4_hi = oh2_hi * oh2_hi
    zn2_min = max(1.0f-12 * oh4_hi, floatmin(Float32))
    xn2_min = max(1.0f-12 * (sc_df.ra.hi * sc_df.ra.hi), floatmin(Float32))

    zvx = fma(b0y, c0z, -b0z * c0y)
    zvy = fma(b0z, c0x, -b0x * c0z)
    zvz = fma(b0x, c0y, -b0y * c0x)
    zn2 = fma(zvx, zvx, fma(zvy, zvy, zvz * zvz))
    ok_zn = isfinite(zn2) & (zn2 > zn2_min)
    izn = _rsqrt_f32_nr(ok_zn ? zn2 : 1.0f0)
    ezx = zvx * izn; ezy = zvy * izn; ezz = zvz * izn

    a1px = CUDA.shfl_sync(0xffffffff, x1px, L0)
    a1py = CUDA.shfl_sync(0xffffffff, x1py, L0)
    a1pz = CUDA.shfl_sync(0xffffffff, x1pz, L0)
    xvx = fma(a1py, ezz, -a1pz * ezy)
    xvy = fma(a1pz, ezx, -a1px * ezz)
    xvz = fma(a1px, ezy, -a1py * ezx)
    xn2 = fma(xvx, xvx, fma(xvy, xvy, xvz * xvz))
    ok_xn = isfinite(xn2) & (xn2 > xn2_min)
    ixn = _rsqrt_f32_nr(ok_xn ? xn2 : 1.0f0)
    exx = xvx * ixn; exy = xvy * ixn; exz = xvz * ixn

    eyx = fma(ezy, exz, -ezz * exy)
    eyy = fma(ezz, exx, -ezx * exz)
    eyz = fma(ezx, exy, -ezy * exx)

    X0 = fma(x0px, exx, fma(x0py, exy, x0pz * exz))
    Y0 = fma(x0px, eyx, fma(x0py, eyy, x0pz * eyz))
    X1 = sub == Int32(0) ? 0.0f0 : fma(x1px, exx, fma(x1py, exy, x1pz * exz))
    Y1 = fma(x1px, eyx, fma(x1py, eyy, x1pz * eyz))
    Z1 = fma(x1px, ezx, fma(x1py, ezy, x1pz * ezz))

    ZA1 = CUDA.shfl_sync(0xffffffff, Z1, L0)
    ZB1 = CUDA.shfl_sync(0xffffffff, Z1, L1)
    ZC1 = CUDA.shfl_sync(0xffffffff, Z1, L2)

    sphi = ZA1 * sc_df.inv_ra.hi
    cphi2 = fma(-sphi, sphi, 1.0f0)
    ok_phi = isfinite(cphi2) & (cphi2 > 1.0f-6)
    inv_cphi = _rsqrt_f32_nr(ok_phi ? cphi2 : 1.0f0)
    cphi = cphi2 * inv_cphi

    spsi = (ZB1 - ZC1) * sc_df.inv_2rc.hi * inv_cphi
    cpsi2 = fma(-spsi, spsi, 1.0f0)
    ok_psi = isfinite(cpsi2) & (cpsi2 > 1.0f-6)
    cpsi = Base.sqrt_llvm(ok_psi ? cpsi2 : 1.0f0)

    rc = sc_df.rc.hi; rb = sc_df.rb.hi
    x2 = sub == Int32(0) ? 0.0f0 : (sub == Int32(1) ? (-rc * cpsi) : (rc * cpsi))
    y2 = if sub == Int32(0)
        sc_df.ra.hi * cphi
    elseif sub == Int32(1)
        fma(-rb, cphi, -rc * spsi * sphi)
    else
        fma(-rb, cphi,  rc * spsi * sphi)
    end

    a_i = f_my * fma(X0, x2, Y0 * y2)
    b_i = f_my * fma(X0, y2, -Y0 * x2)
    g_i = f_my * fma(X0, Y1, -Y0 * X1)
    alpha = CUDA.shfl_sync(0xffffffff, a_i, L0) + CUDA.shfl_sync(0xffffffff, a_i, L1) + CUDA.shfl_sync(0xffffffff, a_i, L2)
    beta  = CUDA.shfl_sync(0xffffffff, b_i, L0) + CUDA.shfl_sync(0xffffffff, b_i, L1) + CUDA.shfl_sync(0xffffffff, b_i, L2)
    gamma = CUDA.shfl_sync(0xffffffff, g_i, L0) + CUDA.shfl_sync(0xffffffff, g_i, L1) + CUDA.shfl_sync(0xffffffff, g_i, L2)

    a2 = alpha * alpha
    D = fma(beta, beta, a2)
    S2 = fma(beta - gamma, beta + gamma, a2)
    ok_DS = isfinite(D) & isfinite(S2) & (D > zn2_min) & (S2 >= 0.0f0)
    S = Base.sqrt_llvm(ok_DS ? S2 : 0.0f0)
    invD = inv(ok_DS ? D : 1.0f0)
    sth = fma(alpha, gamma, -beta * S) * invD
    cth = fma(beta, gamma, alpha * S) * invD

    X3 = fma(x2, cth, -y2 * sth)
    Y3 = fma(x2, sth,  y2 * cth)

    nx0 = fma(X3, exx, fma(Y3, eyx, fma(Z1, ezx, d0x)))
    ny0 = fma(X3, exy, fma(Y3, eyy, fma(Z1, ezy, d0y)))
    nz0 = fma(X3, exz, fma(Y3, eyz, fma(Z1, ezz, d0z)))

    dX = X3 - X1; dY = Y3 - Y1
    dx0 = fma(dX, exx, dY * eyx)
    dy0 = fma(dX, exy, dY * eyy)
    dz0 = fma(dX, exz, dY * eyz)

    # Exact zero net COM impulse projection (preserves all three bond lengths identically).
    wdx = f_my * dx0; wdy = f_my * dy0; wdz = f_my * dz0
    cmx = CUDA.shfl_sync(0xffffffff, wdx, L0) + CUDA.shfl_sync(0xffffffff, wdx, L1) + CUDA.shfl_sync(0xffffffff, wdx, L2)
    cmy = CUDA.shfl_sync(0xffffffff, wdy, L0) + CUDA.shfl_sync(0xffffffff, wdy, L1) + CUDA.shfl_sync(0xffffffff, wdy, L2)
    cmz = CUDA.shfl_sync(0xffffffff, wdz, L0) + CUDA.shfl_sync(0xffffffff, wdz, L1) + CUDA.shfl_sync(0xffffffff, wdz, L2)

    nx = nx0 - cmx; ny = ny0 - cmy; nz = nz0 - cmz
    dxx = dx0 - cmx; dxy = dy0 - cmy; dxz = dz0 - cmz

    ok_l = ok_zn & ok_xn & ok_phi & ok_psi & ok_DS &
           isfinite(nx) & isfinite(ny) & isfinite(nz)
    ok_i = CUDA.shfl_sync(0xffffffff, Int32(ok_l), L0) &
           CUDA.shfl_sync(0xffffffff, Int32(ok_l), L1) &
           CUDA.shfl_sync(0xffffffff, Int32(ok_l), L2)
    ok = ok_i != Int32(0)
    return (ok ? nx : tx), (ok ? ny : ty), (ok ? nz : tz),
           (ok ? dxx : 0.0f0), (ok ? dxy : 0.0f0), (ok ? dxz : 0.0f0), ok
end
