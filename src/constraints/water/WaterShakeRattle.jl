# Allocation-free SHAKE/RATTLE scalar & warp primitives, instantaneous constraint
# forces/virial tensor, and unified zero-COM-impulse projection for rigid waters.
# SHAKE uses the OLD gradients, not a nearest rigid-body fit, which would
# change the constrained velocity-Verlet discretization.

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

@inline function _shake_water_fallback(old::NTuple{3,SVector{3,Float64}},
                                       trial::NTuple{3,SVector{3,Float64}},
                                       w::NTuple{3,Float64},
                                       lengths2::NTuple{3,Float64},
                                       tolerance::Float64,
                                       maxiter::Int32)
    return shake_water(old, trial, w, lengths2, min(tolerance, 1e-13), maxiter)
end

@inline function _shake_water_fallback(old::NTuple{3,SVector{3,Float32}},
                                       trial::NTuple{3,SVector{3,Float32}},
                                       w::NTuple{3,Float32},
                                       lengths2::NTuple{3,Float32},
                                       tolerance::Float32,
                                       maxiter::Int32)
    return shake_water(old, trial, w, lengths2, tolerance, maxiter)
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

"""
    rattle_water_fast(positions, velocities, inverse_masses, sc)

Exact rigid-water velocity projection using the precomputed symmetric 3×3
mass-metric inverse stored in `sc::SettleConsts` when the water geometry and
masses are uniform; falls back to general `rattle_water` otherwise.
"""
@inline function rattle_water_fast(x::NTuple{3,SVector{3,T}}, v::NTuple{3,SVector{3,T}},
                                   w::NTuple{3,T}, sc::SettleConsts, ::Val{UNIFORM}) where {T,UNIFORM}
    return UNIFORM ? _rattle_water_uniform(x, v, w, sc) : rattle_water(x, v, w)
end

@inline function rattle_water_fast(x::NTuple{3,SVector{3,T}}, v::NTuple{3,SVector{3,T}},
                                   w::NTuple{3,T}, sc::SettleConsts) where {T}
    return (sc.symmetric_geom && sc.uniform_mass) ? _rattle_water_uniform(x, v, w, sc) : rattle_water(x, v, w)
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
                                        force::NTuple{3,SVector{3,Tf}},
                                        w::NTuple{3,T}) where {T,Tf}
    d, dv = _edges(x), _edges(v)
    fT = (SVector{3,T}(force[1]), SVector{3,T}(force[2]), SVector{3,T}(force[3]))
    da = _edges((w[1]*fT[1], w[2]*fT[2], w[3]*fT[3]))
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

# Unified zero-COM-impulse projection for Float32 SETTLE (preserves all three bond
# lengths identically while removing Float32 rounding drift in the linear impulse).
@inline function _project_zero_com_impulse(a3_0::SVector{3,Float32}, b3_0::SVector{3,Float32}, c3_0::SVector{3,Float32},
                                           a1::SVector{3,Float32}, b1::SVector{3,Float32}, c1::SVector{3,Float32},
                                           fA::Float32, fB::Float32)
    com_err = fA * (a3_0 - a1) + fB * ((b3_0 - b1) + (c3_0 - c1))
    b3 = b3_0 - com_err
    c3 = c3_0 - com_err
    a3 = a1 - (fB / fA) * ((b3 - b1) + (c3 - c1))
    return a3, b3, c3
end

# 3-lane warp reduction helpers shared by warp-cooperative SETTLE and RATTLE.
@inline _warp_sum3_f32(v::Float32, L0::Int32, L1::Int32, L2::Int32) =
    CUDA.shfl_sync(0xffffffff, v, L0 % UInt32) + CUDA.shfl_sync(0xffffffff, v, L1 % UInt32) + CUDA.shfl_sync(0xffffffff, v, L2 % UInt32)

@inline _warp_all3(ok_l::Bool, L0::Int32, L1::Int32, L2::Int32) =
    (CUDA.shfl_sync(0xffffffff, Int32(ok_l), L0 % UInt32) &
     CUDA.shfl_sync(0xffffffff, Int32(ok_l), L1 % UInt32) &
     CUDA.shfl_sync(0xffffffff, Int32(ok_l), L2 % UInt32)) != Int32(0)

@inline function _project_zero_com_impulse_warp(nx0::Float32, ny0::Float32, nz0::Float32,
                                                dx0::Float32, dy0::Float32, dz0::Float32,
                                                f_my::Float32, L0::Int32, L1::Int32, L2::Int32)
    cmx = _warp_sum3_f32(f_my * dx0, L0, L1, L2)
    cmy = _warp_sum3_f32(f_my * dy0, L0, L1, L2)
    cmz = _warp_sum3_f32(f_my * dz0, L0, L1, L2)
    return nx0 - cmx, ny0 - cmy, nz0 - cmz, dx0 - cmx, dy0 - cmy, dz0 - cmz
end
