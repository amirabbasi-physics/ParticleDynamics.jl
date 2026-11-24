"""
General-purpose holonomic bond-length `ConstraintClusters` (`SHAKE` / `RATTLE`).

Partitions an arbitrary set of distance constraints `[(i, j, d_ij), ...]` into
vertex-disjoint connected components:
  1. **Star clusters (`X–H`, `X–H₂`, `X–H₃`, `X–H₄`)**: 1 central atom `c` +
     `k ∈ {1, 2, 3, 4}` terminal atoms `h_1..h_k`. Stored in flat coalesced SoA
     arrays (sorted by `k_bonds` to eliminate warp divergence), 1 GPU thread per
     cluster, 100% register-resident in `Float64` arithmetic:
       - `k = 1`: exact analytical quadratic (`1 sqrt`, zero iterations).
       - `k = 2, 3, 4`: exact coupled `k×k` Newton-SHAKE and 1-shot exact `k×k`
         RATTLE and instantaneous constraint virial.
  2. **General connected clusters** (fallback for coupled heavy-atom chains,
     rings, or degree `≥ 5` hubs): BFS spanning-tree periodic unwrapping +
     iterative `Float64` Gauss-Seidel SHAKE, RATTLE, and constraint virial.

All constraint algebra runs in `Float64` even for `Float32` simulations.
"""
module ConstraintClusters

using CUDA
using StaticArrays
import ..Definitions

# ==============================================================================
# Allocation-free local algebra (parametric precision P ∈ {Float32, Float64}; CPU & CUDA)
# ==============================================================================

"""Use Float64 internal arithmetic for ConstraintClusters even when state buffers
are Float32. Default `false` uses native `T` (`Float32` in local origin-centered
coordinates ~0.1 nm where 1 ULP ≈ 6e-9 nm, 40× finer than Float32 global coordinate
storage; `Float64` states always run in Float64)."""
const CONSTRAINT_F64 = Ref(false)

@inline function _fma3(a::P, b::SVector{3,P}, c::SVector{3,P}) where {P<:AbstractFloat}
    return SVector{3,P}(fma(a, b[1], c[1]), fma(a, b[2], c[2]), fma(a, b[3], c[3]))
end

@inline function _dot3(a::SVector{3,P}, b::SVector{3,P}) where {P<:AbstractFloat}
    return fma(a[1], b[1], fma(a[2], b[2], a[3] * b[3]))
end

@inline function _cross3(a::SVector{3,P}, b::SVector{3,P}) where {P<:AbstractFloat}
    return SVector{3,P}(
        fma(a[2], b[3], -(a[3] * b[2])),
        fma(a[3], b[1], -(a[1] * b[3])),
        fma(a[1], b[2], -(a[2] * b[1])),
    )
end

@inline function _mic64(dx::Float64, L::Float64)
    return dx - round(dx / L) * L
end

@inline function _mic_inv(dx::P, L::P, invL::P) where {P<:AbstractFloat}
    return fma(-round(dx * invL), L, dx)
end

@inline function _mic3(v::SVector{3,Float64}, box::NTuple{3,Float64})
    return SVector{3,Float64}(
        _mic64(v[1], box[1]),
        _mic64(v[2], box[2]),
        _mic64(v[3], box[3]),
    )
end

@inline function _mic3_inv(v::SVector{3,P}, box::NTuple{3,P}, inv_box::NTuple{3,P}) where {P<:AbstractFloat}
    return SVector{3,P}(
        _mic_inv(v[1], box[1], inv_box[1]),
        _mic_inv(v[2], box[2], inv_box[2]),
        _mic_inv(v[3], box[3], inv_box[3]),
    )
end

@inline function _load_inv_box(L::NTuple{3,P}) where {P<:AbstractFloat}
    sinv = CuStaticSharedArray(P, 3)
    tid = threadIdx().x
    @inbounds if blockDim().x >= Int32(3)
        tid == Int32(1) && (sinv[1] = inv(L[1]))
        tid == Int32(2) && (sinv[2] = inv(L[2]))
        tid == Int32(3) && (sinv[3] = inv(L[3]))
    elseif tid == Int32(1)
        sinv[1] = inv(L[1]); sinv[2] = inv(L[2]); sinv[3] = inv(L[3])
    end
    sync_threads()
    return @inbounds (sinv[1], sinv[2], sinv[3])
end

@inline function _cc_latch!(latch_cfg)
    state, err_idx, err_code = latch_cfg
    @inbounds state[err_idx] == Int64(0) && (state[err_idx] = err_code)
    return nothing
end

@inline function _load3(rx::AbstractVector{T}, ry::AbstractVector{T}, rz::AbstractVector{T}, j::Int32) where {T}
    return SVector{3,Float64}(Float64(rx[j]), Float64(ry[j]), Float64(rz[j]))
end

@inline function _load3p(::Type{P}, rx::AbstractVector{T}, ry::AbstractVector{T}, rz::AbstractVector{T}, j::Int32) where {P<:AbstractFloat,T}
    return SVector{3,P}(P(rx[j]), P(ry[j]), P(rz[j]))
end

@inline function _det_well_conditioned(det::Float64, scale2::Float64)
    return isfinite(det) && isfinite(scale2) && scale2 >= 0.0 &&
           ((scale2 > 1e-250 && scale2 < 1e250) ? (det * det > 1e-28 * scale2) : (abs(det) > 1e-14 * Base.sqrt_llvm(scale2 >= 0.0 ? scale2 : 0.0)))
end

@inline function _det_well_conditioned(det::Float32, scale2::Float32)
    return isfinite(det) && isfinite(scale2) && scale2 >= 0.0f0 &&
           ((scale2 > 1f-30 && scale2 < 1f30) ? (det * det > 1f-12 * scale2) : (abs(det) > 1f-6 * Base.sqrt_llvm(scale2 >= 0.0f0 ? scale2 : 0.0f0)))
end

@inline function _solve2(a11::P, a12::P, a21::P, a22::P,
                         r1::P, r2::P) where {P<:AbstractFloat}
    det = fma(a11, a22, -(a12 * a21))
    scale2 = fma(a11, a11, a12 * a12) * fma(a21, a21, a22 * a22)
    ok = _det_well_conditioned(det, scale2)
    ok || return zero(P), zero(P), false
    invdet = inv(det)
    x1 = fma(a22, r1, -(a12 * r2)) * invdet
    x2 = fma(a11, r2, -(a21 * r1)) * invdet
    return x1, x2, isfinite(x1) && isfinite(x2)
end

@inline function _solve3(r1::SVector{3,P}, r2::SVector{3,P},
                         r3::SVector{3,P}, rhs::SVector{3,P}) where {P<:AbstractFloat}
    c1 = SVector{3,P}(r1[1], r2[1], r3[1])
    c2 = SVector{3,P}(r1[2], r2[2], r3[2])
    c3 = SVector{3,P}(r1[3], r2[3], r3[3])
    c23 = _cross3(c2, c3)
    det = _dot3(c1, c23)
    scale2 = _dot3(r1, r1) * _dot3(r2, r2) * _dot3(r3, r3)
    ok = _det_well_conditioned(det, scale2)
    ok || return SVector{3,P}(zero(P), zero(P), zero(P)), false
    invdet = inv(det)
    x1 = _dot3(rhs, c23) * invdet
    x2 = _dot3(rhs, _cross3(c3, c1)) * invdet
    x3 = _dot3(rhs, _cross3(c1, c2)) * invdet
    return SVector{3,P}(x1, x2, x3), isfinite(x1) && isfinite(x2) && isfinite(x3)
end

@inline function _solve4(r1::SVector{4,P}, r2::SVector{4,P},
                         r3::SVector{4,P}, r4::SVector{4,P},
                         rhs::SVector{4,P}) where {P<:AbstractFloat}
    s0 = r1[1] * r2[2] - r2[1] * r1[2]
    s1 = r1[1] * r2[3] - r2[1] * r1[3]
    s2 = r1[1] * r2[4] - r2[1] * r1[4]
    s3 = r1[2] * r2[3] - r2[2] * r1[3]
    s4 = r1[2] * r2[4] - r2[2] * r1[4]
    s5 = r1[3] * r2[4] - r2[3] * r1[4]

    c5 = r3[3] * r4[4] - r4[3] * r3[4]
    c4 = r3[2] * r4[4] - r4[2] * r3[4]
    c3 = r3[2] * r4[3] - r4[2] * r3[3]
    c2 = r3[1] * r4[4] - r4[1] * r3[4]
    c1 = r3[1] * r4[3] - r4[1] * r3[3]
    c0 = r3[1] * r4[2] - r4[1] * r3[2]

    det = s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0
    n1 = r1[1]*r1[1] + r1[2]*r1[2] + r1[3]*r1[3] + r1[4]*r1[4]
    n2 = r2[1]*r2[1] + r2[2]*r2[2] + r2[3]*r2[3] + r2[4]*r2[4]
    n3 = r3[1]*r3[1] + r3[2]*r3[2] + r3[3]*r3[3] + r3[4]*r3[4]
    n4 = r4[1]*r4[1] + r4[2]*r4[2] + r4[3]*r4[3] + r4[4]*r4[4]
    scale2 = n1 * n2 * n3 * n4
    ok = _det_well_conditioned(det, scale2)
    ok || return SVector{4,P}(zero(P), zero(P), zero(P), zero(P)), false

    invdet = inv(det)
    x1 = (( r2[2]*c5 - r2[3]*c4 + r2[4]*c3) * rhs[1] +
          (-r1[2]*c5 + r1[3]*c4 - r1[4]*c3) * rhs[2] +
          ( r4[2]*s5 - r4[3]*s4 + r4[4]*s3) * rhs[3] +
          (-r3[2]*s5 + r3[3]*s4 - r3[4]*s3) * rhs[4]) * invdet
    x2 = ((-r2[1]*c5 + r2[3]*c2 - r2[4]*c1) * rhs[1] +
          ( r1[1]*c5 - r1[3]*c2 + r1[4]*c1) * rhs[2] +
          (-r4[1]*s5 + r4[3]*s2 - r4[4]*s1) * rhs[3] +
          ( r3[1]*s5 - r3[3]*s2 + r3[4]*s1) * rhs[4]) * invdet
    x3 = (( r2[1]*c4 - r2[2]*c2 + r2[4]*c0) * rhs[1] +
          (-r1[1]*c4 + r1[2]*c2 - r1[4]*c0) * rhs[2] +
          ( r4[1]*s4 - r4[2]*s2 + r4[4]*s0) * rhs[3] +
          (-r3[1]*s4 + r3[2]*s2 - r3[4]*s0) * rhs[4]) * invdet
    x4 = ((-r2[1]*c3 + r2[2]*c1 - r2[3]*c0) * rhs[1] +
          ( r1[1]*c3 - r1[2]*c1 + r1[3]*c0) * rhs[2] +
          (-r4[1]*s3 + r4[2]*s1 - r4[3]*s0) * rhs[3] +
          ( r3[1]*s3 - r3[2]*s1 + r3[3]*s0) * rhs[4]) * invdet
    return SVector{4,P}(x1, x2, x3, x4),
           isfinite(x1) && isfinite(x2) && isfinite(x3) && isfinite(x4)
end

# ------------------------------------------------------------------------------
# Star cluster SHAKE solvers (k = 1, 2, 3, 4) in parametric precision P
# ------------------------------------------------------------------------------

@inline function shake_star1(b1::SVector{3,P},
                             tc::SVector{3,P}, th1::SVector{3,P},
                             wc::P, w1::P, d1_sq::P) where {P<:AbstractFloat}
    d0 = tc - th1
    a = _dot3(b1, b1)
    p = _dot3(d0, b1)
    q = _dot3(d0, d0) - d1_sq
    disc = fma(p, p, -(a * q))
    if !(isfinite(disc) && disc >= zero(P) && p > zero(P) && a > zero(P))
        return tc, th1, false
    end
    s = -q / (p + Base.sqrt_llvm(disc >= zero(P) ? disc : zero(P)))
    lam1 = s / (wc + w1)
    isfinite(lam1) || return tc, th1, false
    xc = _fma3(wc * lam1, b1, tc)
    xh1 = _fma3(-(w1 * lam1), b1, th1)
    return xc, xh1, true
end

@inline function shake_star2(b1::SVector{3,P}, b2::SVector{3,P},
                             tc::SVector{3,P}, th1::SVector{3,P}, th2::SVector{3,P},
                             wc::P, w1::P, w2::P,
                             d1_sq::P, d2_sq::P,
                             tol::P, maxiter::Int32) where {P<:AbstractFloat}
    xc = tc; xh1 = th1; xh2 = th2
    t1 = tol * d1_sq; t2 = tol * d2_sq
    for it in Int32(0):maxiter
        d1 = xc - xh1; d2 = xc - xh2
        r1_sq = _dot3(d1, d1); r2_sq = _dot3(d2, d2)
        e1 = abs(r1_sq - d1_sq); e2 = abs(r2_sq - d2_sq)
        (isfinite(e1) & isfinite(e2)) || return tc, th1, th2, false
        (e1 <= t1 && e2 <= t2) && return xc, xh1, xh2, true
        it == maxiter && break
        rhs1 = P(0.5) * (d1_sq - r1_sq)
        rhs2 = P(0.5) * (d2_sq - r2_sq)
        a11 = (wc + w1) * _dot3(d1, b1); a12 = wc * _dot3(d1, b2)
        a21 = wc * _dot3(d2, b1);        a22 = (wc + w2) * _dot3(d2, b2)
        lam1, lam2, ok = _solve2(a11, a12, a21, a22, rhs1, rhs2)
        ok || return tc, th1, th2, false
        xc  = _fma3(wc, _fma3(lam2, b2, lam1 * b1), xc)
        xh1 = _fma3(-(w1 * lam1), b1, xh1)
        xh2 = _fma3(-(w2 * lam2), b2, xh2)
    end
    return tc, th1, th2, false
end

@inline function shake_star3(b1::SVector{3,P}, b2::SVector{3,P}, b3::SVector{3,P},
                             tc::SVector{3,P}, th1::SVector{3,P},
                             th2::SVector{3,P}, th3::SVector{3,P},
                             wc::P, w1::P, w2::P, w3::P,
                             d1_sq::P, d2_sq::P, d3_sq::P,
                             tol::P, maxiter::Int32) where {P<:AbstractFloat}
    xc = tc; xh1 = th1; xh2 = th2; xh3 = th3
    t1 = tol * d1_sq; t2 = tol * d2_sq; t3 = tol * d3_sq
    for it in Int32(0):maxiter
        d1 = xc - xh1; d2 = xc - xh2; d3 = xc - xh3
        r1_sq = _dot3(d1, d1); r2_sq = _dot3(d2, d2); r3_sq = _dot3(d3, d3)
        e1 = abs(r1_sq - d1_sq); e2 = abs(r2_sq - d2_sq); e3 = abs(r3_sq - d3_sq)
        (isfinite(e1) & isfinite(e2) & isfinite(e3)) || return tc, th1, th2, th3, false
        (e1 <= t1 && e2 <= t2 && e3 <= t3) && return xc, xh1, xh2, xh3, true
        it == maxiter && break
        rhs = SVector{3,P}(P(0.5) * (d1_sq - r1_sq), P(0.5) * (d2_sq - r2_sq), P(0.5) * (d3_sq - r3_sq))
        row1 = SVector{3,P}((wc + w1) * _dot3(d1, b1), wc * _dot3(d1, b2), wc * _dot3(d1, b3))
        row2 = SVector{3,P}(wc * _dot3(d2, b1), (wc + w2) * _dot3(d2, b2), wc * _dot3(d2, b3))
        row3 = SVector{3,P}(wc * _dot3(d3, b1), wc * _dot3(d3, b2), (wc + w3) * _dot3(d3, b3))
        lam, ok = _solve3(row1, row2, row3, rhs)
        ok || return tc, th1, th2, th3, false
        xc  = _fma3(wc, _fma3(lam[3], b3, _fma3(lam[2], b2, lam[1] * b1)), xc)
        xh1 = _fma3(-(w1 * lam[1]), b1, xh1)
        xh2 = _fma3(-(w2 * lam[2]), b2, xh2)
        xh3 = _fma3(-(w3 * lam[3]), b3, xh3)
    end
    return tc, th1, th2, th3, false
end

@inline function shake_star4(b1::SVector{3,P}, b2::SVector{3,P},
                             b3::SVector{3,P}, b4::SVector{3,P},
                             tc::SVector{3,P}, th1::SVector{3,P},
                             th2::SVector{3,P}, th3::SVector{3,P}, th4::SVector{3,P},
                             wc::P, w1::P, w2::P, w3::P, w4::P,
                             d1_sq::P, d2_sq::P, d3_sq::P, d4_sq::P,
                             tol::P, maxiter::Int32) where {P<:AbstractFloat}
    xc = tc; xh1 = th1; xh2 = th2; xh3 = th3; xh4 = th4
    t1 = tol * d1_sq; t2 = tol * d2_sq; t3 = tol * d3_sq; t4 = tol * d4_sq
    for it in Int32(0):maxiter
        d1 = xc - xh1; d2 = xc - xh2; d3 = xc - xh3; d4 = xc - xh4
        r1_sq = _dot3(d1, d1); r2_sq = _dot3(d2, d2); r3_sq = _dot3(d3, d3); r4_sq = _dot3(d4, d4)
        e1 = abs(r1_sq - d1_sq); e2 = abs(r2_sq - d2_sq)
        e3 = abs(r3_sq - d3_sq); e4 = abs(r4_sq - d4_sq)
        (isfinite(e1) & isfinite(e2) & isfinite(e3) & isfinite(e4)) || return tc, th1, th2, th3, th4, false
        (e1 <= t1 && e2 <= t2 && e3 <= t3 && e4 <= t4) && return xc, xh1, xh2, xh3, xh4, true
        it == maxiter && break
        rhs = SVector{4,P}(P(0.5) * (d1_sq - r1_sq), P(0.5) * (d2_sq - r2_sq),
                           P(0.5) * (d3_sq - r3_sq), P(0.5) * (d4_sq - r4_sq))
        row1 = SVector{4,P}((wc + w1) * _dot3(d1, b1), wc * _dot3(d1, b2), wc * _dot3(d1, b3), wc * _dot3(d1, b4))
        row2 = SVector{4,P}(wc * _dot3(d2, b1), (wc + w2) * _dot3(d2, b2), wc * _dot3(d2, b3), wc * _dot3(d2, b4))
        row3 = SVector{4,P}(wc * _dot3(d3, b1), wc * _dot3(d3, b2), (wc + w3) * _dot3(d3, b3), wc * _dot3(d3, b4))
        row4 = SVector{4,P}(wc * _dot3(d4, b1), wc * _dot3(d4, b2), wc * _dot3(d4, b3), (wc + w4) * _dot3(d4, b4))
        lam, ok = _solve4(row1, row2, row3, row4, rhs)
        ok || return tc, th1, th2, th3, th4, false
        xc  = xc  + wc * (lam[1] * b1 + lam[2] * b2 + lam[3] * b3 + lam[4] * b4)
        xh1 = xh1 - (w1 * lam[1]) * b1
        xh2 = xh2 - (w2 * lam[2]) * b2
        xh3 = xh3 - (w3 * lam[3]) * b3
        xh4 = xh4 - (w4 * lam[4]) * b4
    end
    return tc, th1, th2, th3, th4, false
end

# ------------------------------------------------------------------------------
# Star cluster RATTLE solvers (k = 1, 2, 3, 4) in parametric precision P (exact 1-shot)
# ------------------------------------------------------------------------------

@inline function rattle_star1(d1::SVector{3,P},
                              vc::SVector{3,P}, vh1::SVector{3,P},
                              wc::P, w1::P) where {P<:AbstractFloat}
    denom = (wc + w1) * _dot3(d1, d1)
    if !(isfinite(denom) && denom > zero(P))
        return vc, vh1, false
    end
    mu1 = -_dot3(d1, vc - vh1) / denom
    isfinite(mu1) || return vc, vh1, false
    return _fma3(wc * mu1, d1, vc), _fma3(-(w1 * mu1), d1, vh1), true
end

@inline function rattle_star2(d1::SVector{3,P}, d2::SVector{3,P},
                              vc::SVector{3,P}, vh1::SVector{3,P}, vh2::SVector{3,P},
                              wc::P, w1::P, w2::P) where {P<:AbstractFloat}
    d12 = _dot3(d1, d2)
    a11 = (wc + w1) * _dot3(d1, d1); a12 = wc * d12
    a22 = (wc + w2) * _dot3(d2, d2)
    mu1, mu2, ok = _solve2(a11, a12, a12, a22, -_dot3(d1, vc - vh1), -_dot3(d2, vc - vh2))
    ok || return vc, vh1, vh2, false
    return _fma3(wc, _fma3(mu2, d2, mu1 * d1), vc),
           _fma3(-(w1 * mu1), d1, vh1),
           _fma3(-(w2 * mu2), d2, vh2), true
end

@inline function rattle_star3(d1::SVector{3,P}, d2::SVector{3,P}, d3::SVector{3,P},
                              vc::SVector{3,P}, vh1::SVector{3,P},
                              vh2::SVector{3,P}, vh3::SVector{3,P},
                              wc::P, w1::P, w2::P, w3::P) where {P<:AbstractFloat}
    d12 = _dot3(d1, d2); d13 = _dot3(d1, d3); d23 = _dot3(d2, d3)
    row1 = SVector{3,P}((wc + w1) * _dot3(d1, d1), wc * d12, wc * d13)
    row2 = SVector{3,P}(wc * d12, (wc + w2) * _dot3(d2, d2), wc * d23)
    row3 = SVector{3,P}(wc * d13, wc * d23, (wc + w3) * _dot3(d3, d3))
    rhs = SVector{3,P}(-_dot3(d1, vc - vh1), -_dot3(d2, vc - vh2), -_dot3(d3, vc - vh3))
    mu, ok = _solve3(row1, row2, row3, rhs)
    ok || return vc, vh1, vh2, vh3, false
    return _fma3(wc, _fma3(mu[3], d3, _fma3(mu[2], d2, mu[1] * d1)), vc),
           _fma3(-(w1 * mu[1]), d1, vh1),
           _fma3(-(w2 * mu[2]), d2, vh2),
           _fma3(-(w3 * mu[3]), d3, vh3), true
end

@inline function rattle_star4(d1::SVector{3,P}, d2::SVector{3,P},
                              d3::SVector{3,P}, d4::SVector{3,P},
                              vc::SVector{3,P}, vh1::SVector{3,P},
                              vh2::SVector{3,P}, vh3::SVector{3,P}, vh4::SVector{3,P},
                              wc::P, w1::P, w2::P, w3::P, w4::P) where {P<:AbstractFloat}
    d12 = _dot3(d1, d2); d13 = _dot3(d1, d3); d14 = _dot3(d1, d4)
    d23 = _dot3(d2, d3); d24 = _dot3(d2, d4); d34 = _dot3(d3, d4)
    row1 = SVector{4,P}((wc + w1) * _dot3(d1, d1), wc * d12, wc * d13, wc * d14)
    row2 = SVector{4,P}(wc * d12, (wc + w2) * _dot3(d2, d2), wc * d23, wc * d24)
    row3 = SVector{4,P}(wc * d13, wc * d23, (wc + w3) * _dot3(d3, d3), wc * d34)
    row4 = SVector{4,P}(wc * d14, wc * d24, wc * d34, (wc + w4) * _dot3(d4, d4))
    rhs = SVector{4,P}(-_dot3(d1, vc - vh1), -_dot3(d2, vc - vh2),
                       -_dot3(d3, vc - vh3), -_dot3(d4, vc - vh4))
    mu, ok = _solve4(row1, row2, row3, row4, rhs)
    ok || return vc, vh1, vh2, vh3, vh4, false
    return vc + wc * (mu[1] * d1 + mu[2] * d2 + mu[3] * d3 + mu[4] * d4),
           vh1 - (w1 * mu[1]) * d1,
           vh2 - (w2 * mu[2]) * d2,
           vh3 - (w3 * mu[3]) * d3,
           vh4 - (w4 * mu[4]) * d4, true
end

# ------------------------------------------------------------------------------
# Star cluster exact instantaneous constraint virial (k = 1, 2, 3, 4) in Float64
# ------------------------------------------------------------------------------

@inline function _dyad6(lam::Float64, d::SVector{3,Float64})
    return SVector{6,Float64}(
        lam * d[1] * d[1],
        lam * d[2] * d[2],
        lam * d[3] * d[3],
        lam * d[1] * d[2],
        lam * d[1] * d[3],
        lam * d[2] * d[3],
    )
end

@inline function constraint_virial_star1(d1::SVector{3,Float64},
                                         vc::SVector{3,Float64}, vh1::SVector{3,Float64},
                                         fc::SVector{3,Float64}, fh1::SVector{3,Float64},
                                         wc::Float64, w1::Float64)
    denom = (wc + w1) * _dot3(d1, d1)
    if !(isfinite(denom) && denom > 0.0)
        return SVector{6,Float64}(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), false
    end
    dv1 = vc - vh1
    rhs1 = -_dot3(d1, wc * fc - w1 * fh1) - _dot3(dv1, dv1)
    lam1 = rhs1 / denom
    isfinite(lam1) || return SVector{6,Float64}(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), false
    return _dyad6(lam1, d1), true
end

@inline function constraint_virial_star2(d1::SVector{3,Float64}, d2::SVector{3,Float64},
                                         vc::SVector{3,Float64}, vh1::SVector{3,Float64}, vh2::SVector{3,Float64},
                                         fc::SVector{3,Float64}, fh1::SVector{3,Float64}, fh2::SVector{3,Float64},
                                         wc::Float64, w1::Float64, w2::Float64)
    d12 = _dot3(d1, d2)
    a11 = (wc + w1) * _dot3(d1, d1); a12 = wc * d12
    a22 = (wc + w2) * _dot3(d2, d2)
    dv1 = vc - vh1; dv2 = vc - vh2
    ac = wc * fc
    rhs1 = -_dot3(d1, ac - w1 * fh1) - _dot3(dv1, dv1)
    rhs2 = -_dot3(d2, ac - w2 * fh2) - _dot3(dv2, dv2)
    lam1, lam2, ok = _solve2(a11, a12, a12, a22, rhs1, rhs2)
    ok || return SVector{6,Float64}(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), false
    return _dyad6(lam1, d1) + _dyad6(lam2, d2), true
end

@inline function constraint_virial_star3(d1::SVector{3,Float64}, d2::SVector{3,Float64}, d3::SVector{3,Float64},
                                         vc::SVector{3,Float64}, vh1::SVector{3,Float64},
                                         vh2::SVector{3,Float64}, vh3::SVector{3,Float64},
                                         fc::SVector{3,Float64}, fh1::SVector{3,Float64},
                                         fh2::SVector{3,Float64}, fh3::SVector{3,Float64},
                                         wc::Float64, w1::Float64, w2::Float64, w3::Float64)
    d12 = _dot3(d1, d2); d13 = _dot3(d1, d3); d23 = _dot3(d2, d3)
    row1 = SVector{3,Float64}((wc + w1) * _dot3(d1, d1), wc * d12, wc * d13)
    row2 = SVector{3,Float64}(wc * d12, (wc + w2) * _dot3(d2, d2), wc * d23)
    row3 = SVector{3,Float64}(wc * d13, wc * d23, (wc + w3) * _dot3(d3, d3))
    dv1 = vc - vh1; dv2 = vc - vh2; dv3 = vc - vh3
    ac = wc * fc
    rhs = SVector{3,Float64}(
        -_dot3(d1, ac - w1 * fh1) - _dot3(dv1, dv1),
        -_dot3(d2, ac - w2 * fh2) - _dot3(dv2, dv2),
        -_dot3(d3, ac - w3 * fh3) - _dot3(dv3, dv3),
    )
    lam, ok = _solve3(row1, row2, row3, rhs)
    ok || return SVector{6,Float64}(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), false
    return _dyad6(lam[1], d1) + _dyad6(lam[2], d2) + _dyad6(lam[3], d3), true
end

@inline function constraint_virial_star4(d1::SVector{3,Float64}, d2::SVector{3,Float64},
                                         d3::SVector{3,Float64}, d4::SVector{3,Float64},
                                         vc::SVector{3,Float64}, vh1::SVector{3,Float64},
                                         vh2::SVector{3,Float64}, vh3::SVector{3,Float64}, vh4::SVector{3,Float64},
                                         fc::SVector{3,Float64}, fh1::SVector{3,Float64},
                                         fh2::SVector{3,Float64}, fh3::SVector{3,Float64}, fh4::SVector{3,Float64},
                                         wc::Float64, w1::Float64, w2::Float64, w3::Float64, w4::Float64)
    d12 = _dot3(d1, d2); d13 = _dot3(d1, d3); d14 = _dot3(d1, d4)
    d23 = _dot3(d2, d3); d24 = _dot3(d2, d4); d34 = _dot3(d3, d4)
    row1 = SVector{4,Float64}((wc + w1) * _dot3(d1, d1), wc * d12, wc * d13, wc * d14)
    row2 = SVector{4,Float64}(wc * d12, (wc + w2) * _dot3(d2, d2), wc * d23, wc * d24)
    row3 = SVector{4,Float64}(wc * d13, wc * d23, (wc + w3) * _dot3(d3, d3), wc * d34)
    row4 = SVector{4,Float64}(wc * d14, wc * d24, wc * d34, (wc + w4) * _dot3(d4, d4))
    dv1 = vc - vh1; dv2 = vc - vh2; dv3 = vc - vh3; dv4 = vc - vh4
    ac = wc * fc
    rhs = SVector{4,Float64}(
        -_dot3(d1, ac - w1 * fh1) - _dot3(dv1, dv1),
        -_dot3(d2, ac - w2 * fh2) - _dot3(dv2, dv2),
        -_dot3(d3, ac - w3 * fh3) - _dot3(dv3, dv3),
        -_dot3(d4, ac - w4 * fh4) - _dot3(dv4, dv4),
    )
    lam, ok = _solve4(row1, row2, row3, row4, rhs)
    ok || return SVector{6,Float64}(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), false
    return _dyad6(lam[1], d1) + _dyad6(lam[2], d2) + _dyad6(lam[3], d3) + _dyad6(lam[4], d4), true
end

# ==============================================================================
# Host-side topology partitioning & HMR utilities
# ==============================================================================

struct HostStarCluster
    c::Int32
    h::NTuple{4,Int32}
    k::Int32
    d_sq::NTuple{4,Float64}
    inv_mc::Float64
    inv_mh::NTuple{4,Float64}
end

struct HostGeneralCluster
    atoms::Vector{Int32}
    parent::Vector{Int32}
    inv_mass::Vector{Float64}
    e1::Vector{Int32}
    e2::Vector{Int32}
    d_sq::Vector{Float64}
end

function partition_constraints(constraints, masses::AbstractVector{<:Real})
    N = length(masses)
    all(m -> isfinite(m) && m > 0, masses) ||
        throw(ArgumentError("Particle masses must be finite and positive"))

    edges = Tuple{Int32,Int32,Float64}[]
    seen = Set{Tuple{Int32,Int32}}()
    adj = Dict{Int32,Vector{Tuple{Int32,Float64}}}()
    max_dist = 0.0

    for c in constraints
        i_raw, j_raw, d_raw = c[1], c[2], c[3]
        i = Int32(i_raw); j = Int32(j_raw); d = Float64(d_raw)
        (1 <= i <= N && 1 <= j <= N) ||
            throw(ArgumentError("Constraint atom index ($i, $j) out of range 1:$N"))
        i != j || throw(ArgumentError("Self-loop constraint on atom $i"))
        (isfinite(d) && d > 0.0) ||
            throw(ArgumentError("Constraint distance must be finite and positive, got $d"))
        key = i < j ? (i, j) : (j, i)
        key in seen && throw(ArgumentError("Duplicate constraint between atoms $(key[1]) and $(key[2])"))
        push!(seen, key)
        push!(edges, (key[1], key[2], d))
        push!(get!(adj, key[1], Tuple{Int32,Float64}[]), (key[2], d))
        push!(get!(adj, key[2], Tuple{Int32,Float64}[]), (key[1], d))
        max_dist = max(max_dist, d)
    end
    isempty(edges) && throw(ArgumentError("Empty constraint list"))

    visited = Set{Int32}()
    stars = HostStarCluster[]
    generals = HostGeneralCluster[]
    verts = sort!(collect(keys(adj)))

    for start in verts
        start in visited && continue
        comp = Int32[start]
        parent = Int32[1]
        local_idx = Dict{Int32,Int32}(start => Int32(1))
        push!(visited, start)
        head = 1
        while head <= length(comp)
            u = comp[head]
            for (v, _) in adj[u]
                if !(v in visited)
                    push!(visited, v)
                    push!(comp, v)
                    push!(parent, Int32(head))
                    local_idx[v] = Int32(length(comp))
                end
            end
            head += 1
        end

        comp_edges = Tuple{Int32,Int32,Float64}[]
        for u in comp
            for (v, d) in adj[u]
                u < v && push!(comp_edges, (u, v, d))
            end
        end

        na = length(comp)
        ne = length(comp_edges)
        is_star = false
        center = Int32(0)
        if ne == na - 1 && 1 <= ne <= 4
            if ne == 1
                u, v = comp[1], comp[2]
                mu, mv = Float64(masses[u]), Float64(masses[v])
                center = (mu > mv || (mu == mv && u < v)) ? u : v
                is_star = true
            else
                deg_k = Int32[]
                all_leaves = true
                for u in comp
                    du = length(adj[u])
                    if du == ne
                        push!(deg_k, u)
                    elseif du != 1
                        all_leaves = false
                    end
                end
                if length(deg_k) == 1 && all_leaves
                    center = deg_k[1]
                    is_star = true
                end
            end
        end

        if is_star
            nbrs = sort!(copy(adj[center]); by = first)
            k = Int32(length(nbrs))
            h1 = nbrs[1][1]; d1_sq = nbrs[1][2]^2; w1 = inv(Float64(masses[h1]))
            h2 = k >= 2 ? nbrs[2][1] : center; d2_sq = k >= 2 ? nbrs[2][2]^2 : 1.0; w2 = k >= 2 ? inv(Float64(masses[h2])) : 0.0
            h3 = k >= 3 ? nbrs[3][1] : center; d3_sq = k >= 3 ? nbrs[3][2]^2 : 1.0; w3 = k >= 3 ? inv(Float64(masses[h3])) : 0.0
            h4 = k >= 4 ? nbrs[4][1] : center; d4_sq = k >= 4 ? nbrs[4][2]^2 : 1.0; w4 = k >= 4 ? inv(Float64(masses[h4])) : 0.0
            push!(stars, HostStarCluster(
                center, (h1, h2, h3, h4), k,
                (d1_sq, d2_sq, d3_sq, d4_sq),
                inv(Float64(masses[center])), (w1, w2, w3, w4),
            ))
        else
            inv_m = Float64[inv(Float64(masses[u])) for u in comp]
            e1 = Int32[local_idx[e[1]] for e in comp_edges]
            e2 = Int32[local_idx[e[2]] for e in comp_edges]
            dsq = Float64[e[3]^2 for e in comp_edges]
            push!(generals, HostGeneralCluster(comp, parent, inv_m, e1, e2, dsq))
        end
    end

    sort!(stars; by = s -> (s.k, s.c))
    pairs = sort!(collect(seen))
    return stars, generals, pairs, max_dist
end

function extract_hbond_constraints(bonds, masses::AbstractVector{<:Real};
                                   h_mass_cutoff::Real=2.0, exclude_atoms=nothing)
    excl = exclude_atoms === nothing ? Set{Int32}() : Set{Int32}(Int32.(exclude_atoms))
    h_constraints = Tuple{Int32,Int32,Float64}[]
    remaining = eltype(bonds)[]
    for b in bonds
        i = Int32(b[1]); j = Int32(b[2])
        r0 = Float64(b[4])
        if !(i in excl) && !(j in excl) && (masses[i] < h_mass_cutoff || masses[j] < h_mass_cutoff)
            push!(h_constraints, (i, j, r0))
        else
            push!(remaining, b)
        end
    end
    return h_constraints, remaining
end

function apply_hmr(masses::AbstractVector{<:Real}, constraints;
                   hydrogen_mass::Real=1.5, h_mass_cutoff::Real=2.0, exclude_atoms=nothing)
    hm = Float64(hydrogen_mass)
    hm > 0.0 && isfinite(hm) || throw(ArgumentError("hydrogen_mass must be positive and finite"))
    excl = exclude_atoms === nothing ? Set{Int32}() : Set{Int32}(Int32.(exclude_atoms))
    out = Float64.(masses)
    repartitioned = Set{Int32}()
    for c in constraints
        i = Int32(c[1]); j = Int32(c[2])
        (i in excl || j in excl) && continue
        mi = Float64(masses[i]); mj = Float64(masses[j])
        is_hi = mi < h_mass_cutoff
        is_hj = mj < h_mass_cutoff
        is_hi == is_hj && continue
        h, heavy = is_hi ? (i, j) : (j, i)
        h in repartitioned && continue
        dm = hm - out[h]
        out[heavy] - dm > 0.0 ||
            throw(ArgumentError("HMR hydrogen_mass=$hm leaves non-positive mass on heavy atom $heavy"))
        out[h] = hm
        out[heavy] -= dm
        push!(repartitioned, h)
    end
    return out
end

# ==============================================================================
# GPU Workspace (flat coalesced SoA for stars + CSR for general clusters)
# ==============================================================================

struct StarClusterData
    n::Int
    k_offsets::NTuple{5,Int}   # start index (1-based) for k=1,2,3,4 and n+1
    c_idx::CuVector{Int32}
    h1::CuVector{Int32}
    h2::CuVector{Int32}
    h3::CuVector{Int32}
    h4::CuVector{Int32}
    k_bonds::CuVector{Int32}
    d1_sq::CuVector{Float64}
    d2_sq::CuVector{Float64}
    d3_sq::CuVector{Float64}
    d4_sq::CuVector{Float64}
    inv_mc::CuVector{Float64}
    inv_mh1::CuVector{Float64}
    inv_mh2::CuVector{Float64}
    inv_mh3::CuVector{Float64}
    inv_mh4::CuVector{Float64}
    d1_sq32::CuVector{Float32}
    d2_sq32::CuVector{Float32}
    d3_sq32::CuVector{Float32}
    d4_sq32::CuVector{Float32}
    inv_mc32::CuVector{Float32}
    inv_mh1_32::CuVector{Float32}
    inv_mh2_32::CuVector{Float32}
    inv_mh3_32::CuVector{Float32}
    inv_mh4_32::CuVector{Float32}
    ref_x::CuMatrix{Float64}
    ref_y::CuMatrix{Float64}
    ref_z::CuMatrix{Float64}
end

struct GeneralClusterData
    n::Int
    total_atoms::Int
    total_edges::Int
    atom_off::CuVector{Int32}
    atom_len::CuVector{Int32}
    edge_off::CuVector{Int32}
    edge_len::CuVector{Int32}
    atoms::CuVector{Int32}
    parent::CuVector{Int32}
    inv_mass::CuVector{Float64}
    e1::CuVector{Int32}
    e2::CuVector{Int32}
    d_sq::CuVector{Float64}
    ref_x::CuVector{Float64}
    ref_y::CuVector{Float64}
    ref_z::CuVector{Float64}
    ox::CuVector{Float64}
    oy::CuVector{Float64}
    oz::CuVector{Float64}
    lx::CuVector{Float64}
    ly::CuVector{Float64}
    lz::CuVector{Float64}
end

# Compact tuple views keeping every kernel well under Julia's 32-arg varargs limit.
const STAR_THREADS = 32   # 1 warp/block: saturates SMs for ~1k-4k solute star clusters

star_topo(s::StarClusterData)   = (s.c_idx, s.h1, s.h2, s.h3, s.h4, s.k_bonds)
star_dsq(s::StarClusterData)    = (s.d1_sq, s.d2_sq, s.d3_sq, s.d4_sq)
star_invm(s::StarClusterData)   = (s.inv_mc, s.inv_mh1, s.inv_mh2, s.inv_mh3, s.inv_mh4)
star_dsq32(s::StarClusterData)  = (s.d1_sq32, s.d2_sq32, s.d3_sq32, s.d4_sq32)
star_invm32(s::StarClusterData) = (s.inv_mc32, s.inv_mh1_32, s.inv_mh2_32, s.inv_mh3_32, s.inv_mh4_32)
star_refs(s::StarClusterData)   = (s.ref_x, s.ref_y, s.ref_z)
star_range(s::StarClusterData, k::Int) = (s.k_offsets[k], s.k_offsets[k + 1] - s.k_offsets[k])

gen_topo(g::GeneralClusterData) = (g.atom_off, g.atom_len, g.edge_off, g.edge_len,
                                   g.atoms, g.parent, g.inv_mass, g.e1, g.e2, g.d_sq)
gen_bufs(g::GeneralClusterData) = (g.ref_x, g.ref_y, g.ref_z, g.ox, g.oy, g.oz, g.lx, g.ly, g.lz)
gen_refs(g::GeneralClusterData) = (g.ref_x, g.ref_y, g.ref_z)

mutable struct ConstraintClusterWorkspace{T}
    stars::StarClusterData
    general::GeneralClusterData
    status::CuVector{Int32}
    tolerance::Float64
    maxiter::Int32
    max_dist::Float64
    nparticles::Int
    n_constraints::Int
    n_reduced_units::Int
    n_clusters::Int
    reference_ready::Bool
    host_stars::Vector{HostStarCluster}
    host_general::Vector{HostGeneralCluster}
    constrained_pairs::Vector{Tuple{Int32,Int32}}
    free_cache::Any
end

function _build_star_data(stars::Vector{HostStarCluster})
    n = length(stars)
    m = max(n, 1)
    c_idx   = Vector{Int32}(undef, n)
    h1      = Vector{Int32}(undef, n)
    h2      = Vector{Int32}(undef, n)
    h3      = Vector{Int32}(undef, n)
    h4      = Vector{Int32}(undef, n)
    k_bonds = Vector{Int32}(undef, n)
    d1_sq   = Vector{Float64}(undef, n)
    d2_sq   = Vector{Float64}(undef, n)
    d3_sq   = Vector{Float64}(undef, n)
    d4_sq   = Vector{Float64}(undef, n)
    inv_mc  = Vector{Float64}(undef, n)
    inv_mh1 = Vector{Float64}(undef, n)
    inv_mh2 = Vector{Float64}(undef, n)
    inv_mh3 = Vector{Float64}(undef, n)
    inv_mh4 = Vector{Float64}(undef, n)
    for (i, s) in enumerate(stars)
        c_idx[i] = s.c
        h1[i] = s.h[1]; h2[i] = s.h[2]; h3[i] = s.h[3]; h4[i] = s.h[4]
        k_bonds[i] = s.k
        d1_sq[i] = s.d_sq[1]; d2_sq[i] = s.d_sq[2]; d3_sq[i] = s.d_sq[3]; d4_sq[i] = s.d_sq[4]
        inv_mc[i] = s.inv_mc
        inv_mh1[i] = s.inv_mh[1]; inv_mh2[i] = s.inv_mh[2]
        inv_mh3[i] = s.inv_mh[3]; inv_mh4[i] = s.inv_mh[4]
    end
    c1 = 0; c2 = 0; c3 = 0; c4 = 0
    for s in stars
        if s.k == Int32(1); c1 += 1
        elseif s.k == Int32(2); c2 += 1
        elseif s.k == Int32(3); c3 += 1
        else; c4 += 1
        end
    end
    k_offsets = (1, 1 + c1, 1 + c1 + c2, 1 + c1 + c2 + c3, 1 + n)
    return StarClusterData(
        n, k_offsets, CuArray(c_idx), CuArray(h1), CuArray(h2), CuArray(h3), CuArray(h4), CuArray(k_bonds),
        CuArray(d1_sq), CuArray(d2_sq), CuArray(d3_sq), CuArray(d4_sq),
        CuArray(inv_mc), CuArray(inv_mh1), CuArray(inv_mh2), CuArray(inv_mh3), CuArray(inv_mh4),
        CuArray(Float32.(d1_sq)), CuArray(Float32.(d2_sq)), CuArray(Float32.(d3_sq)), CuArray(Float32.(d4_sq)),
        CuArray(Float32.(inv_mc)), CuArray(Float32.(inv_mh1)), CuArray(Float32.(inv_mh2)), CuArray(Float32.(inv_mh3)), CuArray(Float32.(inv_mh4)),
        CUDA.zeros(Float64, m, 5), CUDA.zeros(Float64, m, 5), CUDA.zeros(Float64, m, 5),
    )
end

function _build_general_data(generals::Vector{HostGeneralCluster})
    n = length(generals)
    atom_off = Vector{Int32}(undef, n)
    atom_len = Vector{Int32}(undef, n)
    edge_off = Vector{Int32}(undef, n)
    edge_len = Vector{Int32}(undef, n)
    atoms = Int32[]; parent = Int32[]; inv_mass = Float64[]
    e1 = Int32[]; e2 = Int32[]; d_sq = Float64[]
    for (g, cl) in enumerate(generals)
        atom_off[g] = Int32(length(atoms))
        atom_len[g] = Int32(length(cl.atoms))
        append!(atoms, cl.atoms)
        append!(parent, cl.parent)
        append!(inv_mass, cl.inv_mass)
        edge_off[g] = Int32(length(e1))
        edge_len[g] = Int32(length(cl.e1))
        append!(e1, cl.e1)
        append!(e2, cl.e2)
        append!(d_sq, cl.d_sq)
    end
    na = length(atoms); ne = length(e1)
    ma = max(na, 1)
    return GeneralClusterData(
        n, na, ne,
        CuArray(atom_off), CuArray(atom_len), CuArray(edge_off), CuArray(edge_len),
        CuArray(atoms), CuArray(parent), CuArray(inv_mass),
        CuArray(e1), CuArray(e2), CuArray(d_sq),
        CUDA.zeros(Float64, ma), CUDA.zeros(Float64, ma), CUDA.zeros(Float64, ma),
        CUDA.zeros(Float64, ma), CUDA.zeros(Float64, ma), CUDA.zeros(Float64, ma),
        CUDA.zeros(Float64, ma), CUDA.zeros(Float64, ma), CUDA.zeros(Float64, ma),
    )
end

function ConstraintClusterWorkspace(::Type{T}, constraints, masses::AbstractVector{<:Real};
                                    tolerance::Real=(T === Float32 ? 1e-7 : 1e-13),
                                    maxiter::Integer=100) where {T<:AbstractFloat}
    T in (Float32, Float64) || throw(ArgumentError("ConstraintClusters requires Float32 or Float64"))
    tol = Float64(tolerance)
    (isfinite(tol) && tol > 0.0 && 0 < maxiter <= typemax(Int32)) ||
        throw(ArgumentError("Invalid constraint tolerance/iteration limit"))
    stars, generals, pairs, max_dist = partition_constraints(constraints, masses)
    sdata = _build_star_data(stars)
    gdata = _build_general_data(generals)
    n_clusters = sdata.n + gdata.n
    n_constraints = length(pairs)
    n_reduced = sum(s -> Int(s.k), stars; init=0) + sum(g -> length(g.atoms) - 1, generals; init=0)
    return ConstraintClusterWorkspace{T}(
        sdata, gdata, CUDA.zeros(Int32, n_clusters),
        tol, Int32(maxiter), max_dist, length(masses),
        n_constraints, n_reduced, n_clusters, false,
        stars, generals, pairs, nothing,
    )
end

star_cluster_members(ws::ConstraintClusterWorkspace) = ws.host_stars
general_cluster_members(ws::ConstraintClusterWorkspace) = ws.host_general

function _validate_buffers(ws::ConstraintClusterWorkspace{T}, arrays) where {T}
    all(a -> length(a) == ws.nparticles && eltype(a) === T, arrays) ||
        throw(ArgumentError("Constraint buffers must match the workspace particle count and precision"))
    return nothing
end

function _cluster_box(ws::ConstraintClusterWorkspace{T}, box) where {T}
    length(box) == 3 || throw(ArgumentError("ConstraintClusters requires a 3D orthorhombic box"))
    L = T.(Tuple(box))
    all(x -> isfinite(x) && Float64(x) > 2.0 * ws.max_dist, L) ||
        throw(ArgumentError("Box must be finite and exceed twice the longest constrained distance"))
    return L
end

# ==============================================================================
# CUDA Kernels — Star clusters (<= 12 arguments, 100% registers)
# ==============================================================================

function _save_star_kernel!(refs, topo, r)
    ref_x, ref_y, ref_z = refs
    c_idx, h1, h2, h3, h4, k_bonds = topo
    rx, ry, rz = r
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(c_idx) && return nothing
    @inbounds begin
        ic = c_idx[i]; k = k_bonds[i]
        ref_x[i, 1] = Float64(rx[ic]); ref_y[i, 1] = Float64(ry[ic]); ref_z[i, 1] = Float64(rz[ic])
        j1 = h1[i]
        ref_x[i, 2] = Float64(rx[j1]); ref_y[i, 2] = Float64(ry[j1]); ref_z[i, 2] = Float64(rz[j1])
        if k >= Int32(2)
            j2 = h2[i]
            ref_x[i, 3] = Float64(rx[j2]); ref_y[i, 3] = Float64(ry[j2]); ref_z[i, 3] = Float64(rz[j2])
        end
        if k >= Int32(3)
            j3 = h3[i]
            ref_x[i, 4] = Float64(rx[j3]); ref_y[i, 4] = Float64(ry[j3]); ref_z[i, 4] = Float64(rz[j3])
        end
        if k >= Int32(4)
            j4 = h4[i]
            ref_x[i, 5] = Float64(rx[j4]); ref_y[i, 5] = Float64(ry[j4]); ref_z[i, 5] = Float64(rz[j4])
        end
    end
    return nothing
end

@inline function _write_star_atom!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu,
                                   j::Int32, oc::SVector{3,Float64},
                                   xnew::SVector{3,Float64}, trial::SVector{3,Float64},
                                   L64::NTuple{3,Float64}, inv_h::Float64,
                                   ::Val{UPDATE_V}, ::Val{UNWRAP}) where {UPDATE_V,UNWRAP}
    T = eltype(rx)
    dx = xnew - trial
    p = _mic3(oc + xnew, L64)
    @inbounds begin
        rx[j] = T(p[1]); ry[j] = T(p[2]); rz[j] = T(p[3])
        if UPDATE_V
            vx[j] = T(Float64(vx[j]) + dx[1] * inv_h)
            vy[j] = T(Float64(vy[j]) + dx[2] * inv_h)
            vz[j] = T(Float64(vz[j]) + dx[3] * inv_h)
        end
        if UNWRAP
            rxu[j] = T(Float64(rxu[j]) + dx[1])
            ryu[j] = T(Float64(ryu[j]) + dx[2])
            rzu[j] = T(Float64(rzu[j]) + dx[3])
        end
    end
    return nothing
end

@inline function _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu,
                                       j::Int32, oc::SVector{3,P},
                                       xnew::SVector{3,P}, trial::SVector{3,P},
                                       LP::NTuple{3,P}, invLP::NTuple{3,P}, inv_h::P,
                                       ::Val{UPDATE_V}, ::Val{UNWRAP}) where {P<:AbstractFloat,UPDATE_V,UNWRAP}
    T = eltype(rx)
    dx = xnew - trial
    p = _mic3_inv(oc + xnew, LP, invLP)
    @inbounds begin
        rx[j] = T(p[1]); ry[j] = T(p[2]); rz[j] = T(p[3])
        if UPDATE_V
            vx[j] = T(fma(dx[1], inv_h, P(vx[j])))
            vy[j] = T(fma(dx[2], inv_h, P(vy[j])))
            vz[j] = T(fma(dx[3], inv_h, P(vz[j])))
        end
        if UNWRAP
            rxu[j] = T(P(rxu[j]) + dx[1])
            ryu[j] = T(P(ryu[j]) + dx[2])
            rzu[j] = T(P(rzu[j]) + dx[3])
        end
    end
    return nothing
end

# Single-launch SHAKE kernel for sorted k ∈ {1, 2, 3} star clusters (zero k=4 register
# overhead, near-100% warp homogeneity since stars are sorted by k, block-shared invL,
# native precision P = F64 ? Float64 : eltype(rx), inline device error latch).
function _shake_star123_kernel!(topo, dsqs, invm, refs, status, r, v, u, box,
                                ctrl::Tuple{Float64,Int32,Float64}, latch_cfg,
                                count::Int32,
                                ::Val{F64}, ::Val{UPDATE_V}, ::Val{UNWRAP}, ::Val{LATCH}) where {F64,UPDATE_V,UNWRAP,LATCH}
    c_idx, h1, h2, h3, _, k_bonds = topo
    d1_sq, d2_sq, d3_sq, _ = dsqs
    inv_mc, inv_mh1, inv_mh2, inv_mh3, _ = invm
    ref_x, ref_y, ref_z = refs
    rx, ry, rz = r; vx, vy, vz = v; rxu, ryu, rzu = u
    P = F64 ? Float64 : eltype(rx)
    tol64, maxiter, h64 = ctrl
    tol = P === Float32 ? max(Float32(tol64), 8.0f0 * eps(Float32)) : P(tol64)
    L = Definitions.box_lengths(box, Val(3))
    LP = (P(L[1]), P(L[2]), P(L[3]))
    invLP = _load_inv_box(LP)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > count && return nothing
    inv_h = UPDATE_V ? P(1.0 / h64) : zero(P)
    @inbounds begin
        ic = c_idx[i]; k = k_bonds[i]; wc = P(inv_mc[i])
        oc = SVector{3,P}(P(ref_x[i, 1]), P(ref_y[i, 1]), P(ref_z[i, 1]))
        tc = _mic3_inv(_load3p(P, rx, ry, rz, ic) - oc, LP, invLP)
        if k == Int32(1)
            j1 = h1[i]
            r1_old = SVector{3,P}(P(ref_x[i, 2]), P(ref_y[i, 2]), P(ref_z[i, 2]))
            oh1 = _mic3_inv(r1_old - oc, LP, invLP)
            th1 = oh1 + _mic3_inv(_load3p(P, rx, ry, rz, j1) - r1_old, LP, invLP)
            xc, xh1, ok = shake_star1(-oh1, tc, th1, wc, P(inv_mh1[i]), P(d1_sq[i]))
            status[i] = ok ? Int32(0) : Int32(1)
            if !ok
                LATCH && _cc_latch!(latch_cfg)
                return nothing
            end
            _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, ic, oc, xc,  tc,  LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
            _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j1, oc, xh1, th1, LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
        elseif k == Int32(2)
            j1 = h1[i]; j2 = h2[i]
            r1_old = SVector{3,P}(P(ref_x[i, 2]), P(ref_y[i, 2]), P(ref_z[i, 2]))
            r2_old = SVector{3,P}(P(ref_x[i, 3]), P(ref_y[i, 3]), P(ref_z[i, 3]))
            oh1 = _mic3_inv(r1_old - oc, LP, invLP); oh2 = _mic3_inv(r2_old - oc, LP, invLP)
            th1 = oh1 + _mic3_inv(_load3p(P, rx, ry, rz, j1) - r1_old, LP, invLP)
            th2 = oh2 + _mic3_inv(_load3p(P, rx, ry, rz, j2) - r2_old, LP, invLP)
            xc, xh1, xh2, ok = shake_star2(-oh1, -oh2, tc, th1, th2,
                                           wc, P(inv_mh1[i]), P(inv_mh2[i]), P(d1_sq[i]), P(d2_sq[i]), tol, maxiter)
            status[i] = ok ? Int32(0) : Int32(1)
            if !ok
                LATCH && _cc_latch!(latch_cfg)
                return nothing
            end
            _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, ic, oc, xc,  tc,  LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
            _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j1, oc, xh1, th1, LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
            _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j2, oc, xh2, th2, LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
        else
            j1 = h1[i]; j2 = h2[i]; j3 = h3[i]
            r1_old = SVector{3,P}(P(ref_x[i, 2]), P(ref_y[i, 2]), P(ref_z[i, 2]))
            r2_old = SVector{3,P}(P(ref_x[i, 3]), P(ref_y[i, 3]), P(ref_z[i, 3]))
            r3_old = SVector{3,P}(P(ref_x[i, 4]), P(ref_y[i, 4]), P(ref_z[i, 4]))
            oh1 = _mic3_inv(r1_old - oc, LP, invLP); oh2 = _mic3_inv(r2_old - oc, LP, invLP); oh3 = _mic3_inv(r3_old - oc, LP, invLP)
            th1 = oh1 + _mic3_inv(_load3p(P, rx, ry, rz, j1) - r1_old, LP, invLP)
            th2 = oh2 + _mic3_inv(_load3p(P, rx, ry, rz, j2) - r2_old, LP, invLP)
            th3 = oh3 + _mic3_inv(_load3p(P, rx, ry, rz, j3) - r3_old, LP, invLP)
            xc, xh1, xh2, xh3, ok = shake_star3(-oh1, -oh2, -oh3, tc, th1, th2, th3,
                                                wc, P(inv_mh1[i]), P(inv_mh2[i]), P(inv_mh3[i]),
                                                P(d1_sq[i]), P(d2_sq[i]), P(d3_sq[i]), tol, maxiter)
            status[i] = ok ? Int32(0) : Int32(1)
            if !ok
                LATCH && _cc_latch!(latch_cfg)
                return nothing
            end
            _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, ic, oc, xc,  tc,  LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
            _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j1, oc, xh1, th1, LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
            _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j2, oc, xh2, th2, LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
            _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j3, oc, xh3, th3, LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
        end
    end
    return nothing
end

# Dedicated k = 4 SHAKE kernel (launched only when k = 4 clusters exist).
function _shake_star4_kernel!(topo, dsqs, invm, refs, status, r, v, u, box,
                              ctrl::Tuple{Float64,Int32,Float64}, latch_cfg,
                              start_idx::Int32, count::Int32,
                              ::Val{F64}, ::Val{UPDATE_V}, ::Val{UNWRAP}, ::Val{LATCH}) where {F64,UPDATE_V,UNWRAP,LATCH}
    c_idx, h1, h2, h3, h4, _ = topo
    d1_sq, d2_sq, d3_sq, d4_sq = dsqs
    inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = invm
    ref_x, ref_y, ref_z = refs
    rx, ry, rz = r; vx, vy, vz = v; rxu, ryu, rzu = u
    P = F64 ? Float64 : eltype(rx)
    tol64, maxiter, h64 = ctrl
    tol = P === Float32 ? max(Float32(tol64), 8.0f0 * eps(Float32)) : P(tol64)
    L = Definitions.box_lengths(box, Val(3))
    LP = (P(L[1]), P(L[2]), P(L[3]))
    invLP = _load_inv_box(LP)
    t = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    t > count && return nothing
    i = start_idx + t - Int32(1)
    inv_h = UPDATE_V ? P(1.0 / h64) : zero(P)
    @inbounds begin
        ic = c_idx[i]; wc = P(inv_mc[i])
        oc = SVector{3,P}(P(ref_x[i, 1]), P(ref_y[i, 1]), P(ref_z[i, 1]))
        tc = _mic3_inv(_load3p(P, rx, ry, rz, ic) - oc, LP, invLP)
        j1 = h1[i]; j2 = h2[i]; j3 = h3[i]; j4 = h4[i]
        r1_old = SVector{3,P}(P(ref_x[i, 2]), P(ref_y[i, 2]), P(ref_z[i, 2]))
        r2_old = SVector{3,P}(P(ref_x[i, 3]), P(ref_y[i, 3]), P(ref_z[i, 3]))
        r3_old = SVector{3,P}(P(ref_x[i, 4]), P(ref_y[i, 4]), P(ref_z[i, 4]))
        r4_old = SVector{3,P}(P(ref_x[i, 5]), P(ref_y[i, 5]), P(ref_z[i, 5]))
        oh1 = _mic3_inv(r1_old - oc, LP, invLP); oh2 = _mic3_inv(r2_old - oc, LP, invLP)
        oh3 = _mic3_inv(r3_old - oc, LP, invLP); oh4 = _mic3_inv(r4_old - oc, LP, invLP)
        th1 = oh1 + _mic3_inv(_load3p(P, rx, ry, rz, j1) - r1_old, LP, invLP)
        th2 = oh2 + _mic3_inv(_load3p(P, rx, ry, rz, j2) - r2_old, LP, invLP)
        th3 = oh3 + _mic3_inv(_load3p(P, rx, ry, rz, j3) - r3_old, LP, invLP)
        th4 = oh4 + _mic3_inv(_load3p(P, rx, ry, rz, j4) - r4_old, LP, invLP)
        xc, xh1, xh2, xh3, xh4, ok = shake_star4(-oh1, -oh2, -oh3, -oh4, tc, th1, th2, th3, th4,
                                                 wc, P(inv_mh1[i]), P(inv_mh2[i]), P(inv_mh3[i]), P(inv_mh4[i]),
                                                 P(d1_sq[i]), P(d2_sq[i]), P(d3_sq[i]), P(d4_sq[i]), tol, maxiter)
        status[i] = ok ? Int32(0) : Int32(1)
        if !ok
            LATCH && _cc_latch!(latch_cfg)
            return nothing
        end
        _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, ic, oc, xc,  tc,  LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
        _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j1, oc, xh1, th1, LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
        _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j2, oc, xh2, th2, LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
        _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j3, oc, xh3, th3, LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
        _write_star_atom_inv!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j4, oc, xh4, th4, LP, invLP, inv_h, Val(UPDATE_V), Val(UNWRAP))
    end
    return nothing
end

# Single-launch RATTLE kernel for sorted k ∈ {1, 2, 3} with fused reference save & inline latch.
function _rattle_star123_kernel!(topo, invm, refs, status, r, v, box, latch_cfg,
                                 count::Int32,
                                 ::Val{F64}, ::Val{SAVE_REF}, ::Val{LATCH}) where {F64,SAVE_REF,LATCH}
    c_idx, h1, h2, h3, _, k_bonds = topo
    inv_mc, inv_mh1, inv_mh2, inv_mh3, _ = invm
    ref_x, ref_y, ref_z = refs
    rx, ry, rz = r; vx, vy, vz = v
    T = eltype(vx)
    P = F64 ? Float64 : T
    L = Definitions.box_lengths(box, Val(3))
    LP = (P(L[1]), P(L[2]), P(L[3]))
    invLP = _load_inv_box(LP)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > count && return nothing
    @inbounds begin
        ic = c_idx[i]; k = k_bonds[i]; wc = P(inv_mc[i])
        rc = _load3p(P, rx, ry, rz, ic)
        vc = _load3p(P, vx, vy, vz, ic)
        if SAVE_REF
            ref_x[i, 1] = Float64(rc[1]); ref_y[i, 1] = Float64(rc[2]); ref_z[i, 1] = Float64(rc[3])
        end
        if k == Int32(1)
            j1 = h1[i]
            r1 = _load3p(P, rx, ry, rz, j1)
            if SAVE_REF
                ref_x[i, 2] = Float64(r1[1]); ref_y[i, 2] = Float64(r1[2]); ref_z[i, 2] = Float64(r1[3])
            end
            d1 = _mic3_inv(rc - r1, LP, invLP)
            vh1 = _load3p(P, vx, vy, vz, j1)
            vc_n, vh1_n, ok = rattle_star1(d1, vc, vh1, wc, P(inv_mh1[i]))
            status[i] = ok ? Int32(0) : Int32(2)
            if !ok
                LATCH && _cc_latch!(latch_cfg)
                return nothing
            end
            vx[ic] = T(vc_n[1]);  vy[ic] = T(vc_n[2]);  vz[ic] = T(vc_n[3])
            vx[j1] = T(vh1_n[1]); vy[j1] = T(vh1_n[2]); vz[j1] = T(vh1_n[3])
        elseif k == Int32(2)
            j1 = h1[i]; j2 = h2[i]
            r1 = _load3p(P, rx, ry, rz, j1); r2 = _load3p(P, rx, ry, rz, j2)
            if SAVE_REF
                ref_x[i, 2] = Float64(r1[1]); ref_y[i, 2] = Float64(r1[2]); ref_z[i, 2] = Float64(r1[3])
                ref_x[i, 3] = Float64(r2[1]); ref_y[i, 3] = Float64(r2[2]); ref_z[i, 3] = Float64(r2[3])
            end
            d1 = _mic3_inv(rc - r1, LP, invLP)
            d2 = _mic3_inv(rc - r2, LP, invLP)
            vh1 = _load3p(P, vx, vy, vz, j1); vh2 = _load3p(P, vx, vy, vz, j2)
            vc_n, vh1_n, vh2_n, ok = rattle_star2(d1, d2, vc, vh1, vh2, wc, P(inv_mh1[i]), P(inv_mh2[i]))
            status[i] = ok ? Int32(0) : Int32(2)
            if !ok
                LATCH && _cc_latch!(latch_cfg)
                return nothing
            end
            vx[ic] = T(vc_n[1]);  vy[ic] = T(vc_n[2]);  vz[ic] = T(vc_n[3])
            vx[j1] = T(vh1_n[1]); vy[j1] = T(vh1_n[2]); vz[j1] = T(vh1_n[3])
            vx[j2] = T(vh2_n[1]); vy[j2] = T(vh2_n[2]); vz[j2] = T(vh2_n[3])
        else
            j1 = h1[i]; j2 = h2[i]; j3 = h3[i]
            r1 = _load3p(P, rx, ry, rz, j1); r2 = _load3p(P, rx, ry, rz, j2); r3 = _load3p(P, rx, ry, rz, j3)
            if SAVE_REF
                ref_x[i, 2] = Float64(r1[1]); ref_y[i, 2] = Float64(r1[2]); ref_z[i, 2] = Float64(r1[3])
                ref_x[i, 3] = Float64(r2[1]); ref_y[i, 3] = Float64(r2[2]); ref_z[i, 3] = Float64(r2[3])
                ref_x[i, 4] = Float64(r3[1]); ref_y[i, 4] = Float64(r3[2]); ref_z[i, 4] = Float64(r3[3])
            end
            d1 = _mic3_inv(rc - r1, LP, invLP)
            d2 = _mic3_inv(rc - r2, LP, invLP)
            d3 = _mic3_inv(rc - r3, LP, invLP)
            vh1 = _load3p(P, vx, vy, vz, j1); vh2 = _load3p(P, vx, vy, vz, j2); vh3 = _load3p(P, vx, vy, vz, j3)
            vc_n, vh1_n, vh2_n, vh3_n, ok = rattle_star3(d1, d2, d3, vc, vh1, vh2, vh3,
                                                         wc, P(inv_mh1[i]), P(inv_mh2[i]), P(inv_mh3[i]))
            status[i] = ok ? Int32(0) : Int32(2)
            if !ok
                LATCH && _cc_latch!(latch_cfg)
                return nothing
            end
            vx[ic] = T(vc_n[1]);  vy[ic] = T(vc_n[2]);  vz[ic] = T(vc_n[3])
            vx[j1] = T(vh1_n[1]); vy[j1] = T(vh1_n[2]); vz[j1] = T(vh1_n[3])
            vx[j2] = T(vh2_n[1]); vy[j2] = T(vh2_n[2]); vz[j2] = T(vh2_n[3])
            vx[j3] = T(vh3_n[1]); vy[j3] = T(vh3_n[2]); vz[j3] = T(vh3_n[3])
        end
    end
    return nothing
end

# Dedicated k = 4 RATTLE kernel (launched only when k = 4 clusters exist).
function _rattle_star4_kernel!(topo, invm, refs, status, r, v, box, latch_cfg,
                               start_idx::Int32, count::Int32,
                               ::Val{F64}, ::Val{SAVE_REF}, ::Val{LATCH}) where {F64,SAVE_REF,LATCH}
    c_idx, h1, h2, h3, h4, _ = topo
    inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = invm
    ref_x, ref_y, ref_z = refs
    rx, ry, rz = r; vx, vy, vz = v
    T = eltype(vx)
    P = F64 ? Float64 : T
    L = Definitions.box_lengths(box, Val(3))
    LP = (P(L[1]), P(L[2]), P(L[3]))
    invLP = _load_inv_box(LP)
    t = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    t > count && return nothing
    i = start_idx + t - Int32(1)
    @inbounds begin
        ic = c_idx[i]; wc = P(inv_mc[i])
        rc = _load3p(P, rx, ry, rz, ic)
        vc = _load3p(P, vx, vy, vz, ic)
        j1 = h1[i]; j2 = h2[i]; j3 = h3[i]; j4 = h4[i]
        r1 = _load3p(P, rx, ry, rz, j1); r2 = _load3p(P, rx, ry, rz, j2)
        r3 = _load3p(P, rx, ry, rz, j3); r4 = _load3p(P, rx, ry, rz, j4)
        if SAVE_REF
            ref_x[i, 1] = Float64(rc[1]); ref_y[i, 1] = Float64(rc[2]); ref_z[i, 1] = Float64(rc[3])
            ref_x[i, 2] = Float64(r1[1]); ref_y[i, 2] = Float64(r1[2]); ref_z[i, 2] = Float64(r1[3])
            ref_x[i, 3] = Float64(r2[1]); ref_y[i, 3] = Float64(r2[2]); ref_z[i, 3] = Float64(r2[3])
            ref_x[i, 4] = Float64(r3[1]); ref_y[i, 4] = Float64(r3[2]); ref_z[i, 4] = Float64(r3[3])
            ref_x[i, 5] = Float64(r4[1]); ref_y[i, 5] = Float64(r4[2]); ref_z[i, 5] = Float64(r4[3])
        end
        d1 = _mic3_inv(rc - r1, LP, invLP); d2 = _mic3_inv(rc - r2, LP, invLP)
        d3 = _mic3_inv(rc - r3, LP, invLP); d4 = _mic3_inv(rc - r4, LP, invLP)
        vh1 = _load3p(P, vx, vy, vz, j1); vh2 = _load3p(P, vx, vy, vz, j2)
        vh3 = _load3p(P, vx, vy, vz, j3); vh4 = _load3p(P, vx, vy, vz, j4)
        vc_n, vh1_n, vh2_n, vh3_n, vh4_n, ok = rattle_star4(d1, d2, d3, d4, vc, vh1, vh2, vh3, vh4,
                                                            wc, P(inv_mh1[i]), P(inv_mh2[i]), P(inv_mh3[i]), P(inv_mh4[i]))
        status[i] = ok ? Int32(0) : Int32(2)
        if !ok
            LATCH && _cc_latch!(latch_cfg)
            return nothing
        end
        vx[ic] = T(vc_n[1]);  vy[ic] = T(vc_n[2]);  vz[ic] = T(vc_n[3])
        vx[j1] = T(vh1_n[1]); vy[j1] = T(vh1_n[2]); vz[j1] = T(vh1_n[3])
        vx[j2] = T(vh2_n[1]); vy[j2] = T(vh2_n[2]); vz[j2] = T(vh2_n[3])
        vx[j3] = T(vh3_n[1]); vy[j3] = T(vh3_n[2]); vz[j3] = T(vh3_n[3])
        vx[j4] = T(vh4_n[1]); vy[j4] = T(vh4_n[2]); vz[j4] = T(vh4_n[3])
    end
    return nothing
end

function _shake_star_kernel!(topo, dsqs, invm, refs, status, r, v, u, box,
                             ctrl::Tuple{Float64,Int32,Float64},
                             ::Val{UPDATE_V}, ::Val{UNWRAP}) where {UPDATE_V,UNWRAP}
    c_idx, h1, h2, h3, h4, k_bonds = topo
    d1_sq, d2_sq, d3_sq, d4_sq = dsqs
    inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = invm
    ref_x, ref_y, ref_z = refs
    rx, ry, rz = r; vx, vy, vz = v; rxu, ryu, rzu = u
    tol, maxiter, h = ctrl
    L = Definitions.box_lengths(box, Val(3))
    L64 = (Float64(L[1]), Float64(L[2]), Float64(L[3]))
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(c_idx) && return nothing
    inv_h = UPDATE_V ? (1.0 / h) : 0.0
    @inbounds begin
        ic = c_idx[i]; k = k_bonds[i]; wc = inv_mc[i]
        oc = SVector{3,Float64}(ref_x[i, 1], ref_y[i, 1], ref_z[i, 1])
        tc = _mic3(_load3(rx, ry, rz, ic) - oc, L64)

        if k == Int32(1)
            j1 = h1[i]
            r1_old = SVector{3,Float64}(ref_x[i, 2], ref_y[i, 2], ref_z[i, 2])
            oh1 = _mic3(r1_old - oc, L64)
            b1 = -oh1
            th1 = oh1 + _mic3(_load3(rx, ry, rz, j1) - r1_old, L64)
            xc, xh1, ok = shake_star1(b1, tc, th1, wc, inv_mh1[i], d1_sq[i])
            status[i] = ok ? Int32(0) : Int32(1)
            ok || return nothing
            _write_star_atom!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, ic, oc, xc,  tc,  L64, inv_h, Val(UPDATE_V), Val(UNWRAP))
            _write_star_atom!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j1, oc, xh1, th1, L64, inv_h, Val(UPDATE_V), Val(UNWRAP))
        elseif k == Int32(2)
            j1 = h1[i]; j2 = h2[i]
            r1_old = SVector{3,Float64}(ref_x[i, 2], ref_y[i, 2], ref_z[i, 2])
            r2_old = SVector{3,Float64}(ref_x[i, 3], ref_y[i, 3], ref_z[i, 3])
            oh1 = _mic3(r1_old - oc, L64); oh2 = _mic3(r2_old - oc, L64)
            th1 = oh1 + _mic3(_load3(rx, ry, rz, j1) - r1_old, L64)
            th2 = oh2 + _mic3(_load3(rx, ry, rz, j2) - r2_old, L64)
            xc, xh1, xh2, ok = shake_star2(-oh1, -oh2, tc, th1, th2,
                                           wc, inv_mh1[i], inv_mh2[i], d1_sq[i], d2_sq[i], tol, maxiter)
            status[i] = ok ? Int32(0) : Int32(1)
            ok || return nothing
            _write_star_atom!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, ic, oc, xc,  tc,  L64, inv_h, Val(UPDATE_V), Val(UNWRAP))
            _write_star_atom!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j1, oc, xh1, th1, L64, inv_h, Val(UPDATE_V), Val(UNWRAP))
            _write_star_atom!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j2, oc, xh2, th2, L64, inv_h, Val(UPDATE_V), Val(UNWRAP))
        elseif k == Int32(3)
            j1 = h1[i]; j2 = h2[i]; j3 = h3[i]
            r1_old = SVector{3,Float64}(ref_x[i, 2], ref_y[i, 2], ref_z[i, 2])
            r2_old = SVector{3,Float64}(ref_x[i, 3], ref_y[i, 3], ref_z[i, 3])
            r3_old = SVector{3,Float64}(ref_x[i, 4], ref_y[i, 4], ref_z[i, 4])
            oh1 = _mic3(r1_old - oc, L64); oh2 = _mic3(r2_old - oc, L64); oh3 = _mic3(r3_old - oc, L64)
            th1 = oh1 + _mic3(_load3(rx, ry, rz, j1) - r1_old, L64)
            th2 = oh2 + _mic3(_load3(rx, ry, rz, j2) - r2_old, L64)
            th3 = oh3 + _mic3(_load3(rx, ry, rz, j3) - r3_old, L64)
            xc, xh1, xh2, xh3, ok = shake_star3(-oh1, -oh2, -oh3, tc, th1, th2, th3,
                                                wc, inv_mh1[i], inv_mh2[i], inv_mh3[i],
                                                d1_sq[i], d2_sq[i], d3_sq[i], tol, maxiter)
            status[i] = ok ? Int32(0) : Int32(1)
            ok || return nothing
            _write_star_atom!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, ic, oc, xc,  tc,  L64, inv_h, Val(UPDATE_V), Val(UNWRAP))
            _write_star_atom!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j1, oc, xh1, th1, L64, inv_h, Val(UPDATE_V), Val(UNWRAP))
            _write_star_atom!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j2, oc, xh2, th2, L64, inv_h, Val(UPDATE_V), Val(UNWRAP))
            _write_star_atom!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j3, oc, xh3, th3, L64, inv_h, Val(UPDATE_V), Val(UNWRAP))
        else
            j1 = h1[i]; j2 = h2[i]; j3 = h3[i]; j4 = h4[i]
            r1_old = SVector{3,Float64}(ref_x[i, 2], ref_y[i, 2], ref_z[i, 2])
            r2_old = SVector{3,Float64}(ref_x[i, 3], ref_y[i, 3], ref_z[i, 3])
            r3_old = SVector{3,Float64}(ref_x[i, 4], ref_y[i, 4], ref_z[i, 4])
            r4_old = SVector{3,Float64}(ref_x[i, 5], ref_y[i, 5], ref_z[i, 5])
            oh1 = _mic3(r1_old - oc, L64); oh2 = _mic3(r2_old - oc, L64)
            oh3 = _mic3(r3_old - oc, L64); oh4 = _mic3(r4_old - oc, L64)
            th1 = oh1 + _mic3(_load3(rx, ry, rz, j1) - r1_old, L64)
            th2 = oh2 + _mic3(_load3(rx, ry, rz, j2) - r2_old, L64)
            th3 = oh3 + _mic3(_load3(rx, ry, rz, j3) - r3_old, L64)
            th4 = oh4 + _mic3(_load3(rx, ry, rz, j4) - r4_old, L64)
            xc, xh1, xh2, xh3, xh4, ok = shake_star4(-oh1, -oh2, -oh3, -oh4, tc, th1, th2, th3, th4,
                                                     wc, inv_mh1[i], inv_mh2[i], inv_mh3[i], inv_mh4[i],
                                                     d1_sq[i], d2_sq[i], d3_sq[i], d4_sq[i], tol, maxiter)
            status[i] = ok ? Int32(0) : Int32(1)
            ok || return nothing
            _write_star_atom!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, ic, oc, xc,  tc,  L64, inv_h, Val(UPDATE_V), Val(UNWRAP))
            _write_star_atom!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j1, oc, xh1, th1, L64, inv_h, Val(UPDATE_V), Val(UNWRAP))
            _write_star_atom!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j2, oc, xh2, th2, L64, inv_h, Val(UPDATE_V), Val(UNWRAP))
            _write_star_atom!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j3, oc, xh3, th3, L64, inv_h, Val(UPDATE_V), Val(UNWRAP))
            _write_star_atom!(rx, ry, rz, vx, vy, vz, rxu, ryu, rzu, j4, oc, xh4, th4, L64, inv_h, Val(UPDATE_V), Val(UNWRAP))
        end
    end
    return nothing
end

function _rattle_star_kernel!(topo, invm, status, r, v, box)
    c_idx, h1, h2, h3, h4, k_bonds = topo
    inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = invm
    rx, ry, rz = r; vx, vy, vz = v
    T = eltype(vx)
    L = Definitions.box_lengths(box, Val(3))
    L64 = (Float64(L[1]), Float64(L[2]), Float64(L[3]))
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(c_idx) && return nothing
    @inbounds begin
        ic = c_idx[i]; k = k_bonds[i]; wc = inv_mc[i]
        rc = _load3(rx, ry, rz, ic)
        vc = _load3(vx, vy, vz, ic)

        if k == Int32(1)
            j1 = h1[i]
            d1 = _mic3(rc - _load3(rx, ry, rz, j1), L64)
            vh1 = _load3(vx, vy, vz, j1)
            vc_n, vh1_n, ok = rattle_star1(d1, vc, vh1, wc, inv_mh1[i])
            status[i] = ok ? Int32(0) : Int32(2)
            ok || return nothing
            vx[ic] = T(vc_n[1]);  vy[ic] = T(vc_n[2]);  vz[ic] = T(vc_n[3])
            vx[j1] = T(vh1_n[1]); vy[j1] = T(vh1_n[2]); vz[j1] = T(vh1_n[3])
        elseif k == Int32(2)
            j1 = h1[i]; j2 = h2[i]
            d1 = _mic3(rc - _load3(rx, ry, rz, j1), L64)
            d2 = _mic3(rc - _load3(rx, ry, rz, j2), L64)
            vh1 = _load3(vx, vy, vz, j1); vh2 = _load3(vx, vy, vz, j2)
            vc_n, vh1_n, vh2_n, ok = rattle_star2(d1, d2, vc, vh1, vh2, wc, inv_mh1[i], inv_mh2[i])
            status[i] = ok ? Int32(0) : Int32(2)
            ok || return nothing
            vx[ic] = T(vc_n[1]);  vy[ic] = T(vc_n[2]);  vz[ic] = T(vc_n[3])
            vx[j1] = T(vh1_n[1]); vy[j1] = T(vh1_n[2]); vz[j1] = T(vh1_n[3])
            vx[j2] = T(vh2_n[1]); vy[j2] = T(vh2_n[2]); vz[j2] = T(vh2_n[3])
        elseif k == Int32(3)
            j1 = h1[i]; j2 = h2[i]; j3 = h3[i]
            d1 = _mic3(rc - _load3(rx, ry, rz, j1), L64)
            d2 = _mic3(rc - _load3(rx, ry, rz, j2), L64)
            d3 = _mic3(rc - _load3(rx, ry, rz, j3), L64)
            vh1 = _load3(vx, vy, vz, j1); vh2 = _load3(vx, vy, vz, j2); vh3 = _load3(vx, vy, vz, j3)
            vc_n, vh1_n, vh2_n, vh3_n, ok = rattle_star3(d1, d2, d3, vc, vh1, vh2, vh3,
                                                         wc, inv_mh1[i], inv_mh2[i], inv_mh3[i])
            status[i] = ok ? Int32(0) : Int32(2)
            ok || return nothing
            vx[ic] = T(vc_n[1]);  vy[ic] = T(vc_n[2]);  vz[ic] = T(vc_n[3])
            vx[j1] = T(vh1_n[1]); vy[j1] = T(vh1_n[2]); vz[j1] = T(vh1_n[3])
            vx[j2] = T(vh2_n[1]); vy[j2] = T(vh2_n[2]); vz[j2] = T(vh2_n[3])
            vx[j3] = T(vh3_n[1]); vy[j3] = T(vh3_n[2]); vz[j3] = T(vh3_n[3])
        else
            j1 = h1[i]; j2 = h2[i]; j3 = h3[i]; j4 = h4[i]
            d1 = _mic3(rc - _load3(rx, ry, rz, j1), L64)
            d2 = _mic3(rc - _load3(rx, ry, rz, j2), L64)
            d3 = _mic3(rc - _load3(rx, ry, rz, j3), L64)
            d4 = _mic3(rc - _load3(rx, ry, rz, j4), L64)
            vh1 = _load3(vx, vy, vz, j1); vh2 = _load3(vx, vy, vz, j2)
            vh3 = _load3(vx, vy, vz, j3); vh4 = _load3(vx, vy, vz, j4)
            vc_n, vh1_n, vh2_n, vh3_n, vh4_n, ok = rattle_star4(d1, d2, d3, d4, vc, vh1, vh2, vh3, vh4,
                                                                wc, inv_mh1[i], inv_mh2[i], inv_mh3[i], inv_mh4[i])
            status[i] = ok ? Int32(0) : Int32(2)
            ok || return nothing
            vx[ic] = T(vc_n[1]);  vy[ic] = T(vc_n[2]);  vz[ic] = T(vc_n[3])
            vx[j1] = T(vh1_n[1]); vy[j1] = T(vh1_n[2]); vz[j1] = T(vh1_n[3])
            vx[j2] = T(vh2_n[1]); vy[j2] = T(vh2_n[2]); vz[j2] = T(vh2_n[3])
            vx[j3] = T(vh3_n[1]); vy[j3] = T(vh3_n[2]); vz[j3] = T(vh3_n[3])
            vx[j4] = T(vh4_n[1]); vy[j4] = T(vh4_n[2]); vz[j4] = T(vh4_n[3])
        end
    end
    return nothing
end

@inline function _eval_star_virial(i, c_idx, h1, h2, h3, h4, k_bonds,
                                   inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4,
                                   rx, ry, rz, vx, vy, vz, fx, fy, fz, L64)
    @inbounds begin
        ic = c_idx[i]; k = k_bonds[i]; wc = inv_mc[i]
        rc = _load3(rx, ry, rz, ic)
        vc = _load3(vx, vy, vz, ic)
        fc = _load3(fx, fy, fz, ic)
        if k == Int32(1)
            j1 = h1[i]
            d1 = _mic3(rc - _load3(rx, ry, rz, j1), L64)
            return constraint_virial_star1(d1, vc, _load3(vx, vy, vz, j1), fc, _load3(fx, fy, fz, j1), wc, inv_mh1[i])
        elseif k == Int32(2)
            j1 = h1[i]; j2 = h2[i]
            d1 = _mic3(rc - _load3(rx, ry, rz, j1), L64)
            d2 = _mic3(rc - _load3(rx, ry, rz, j2), L64)
            return constraint_virial_star2(d1, d2, vc, _load3(vx, vy, vz, j1), _load3(vx, vy, vz, j2),
                                           fc, _load3(fx, fy, fz, j1), _load3(fx, fy, fz, j2),
                                           wc, inv_mh1[i], inv_mh2[i])
        elseif k == Int32(3)
            j1 = h1[i]; j2 = h2[i]; j3 = h3[i]
            d1 = _mic3(rc - _load3(rx, ry, rz, j1), L64)
            d2 = _mic3(rc - _load3(rx, ry, rz, j2), L64)
            d3 = _mic3(rc - _load3(rx, ry, rz, j3), L64)
            return constraint_virial_star3(d1, d2, d3, vc,
                                           _load3(vx, vy, vz, j1), _load3(vx, vy, vz, j2), _load3(vx, vy, vz, j3),
                                           fc,
                                           _load3(fx, fy, fz, j1), _load3(fx, fy, fz, j2), _load3(fx, fy, fz, j3),
                                           wc, inv_mh1[i], inv_mh2[i], inv_mh3[i])
        else
            j1 = h1[i]; j2 = h2[i]; j3 = h3[i]; j4 = h4[i]
            d1 = _mic3(rc - _load3(rx, ry, rz, j1), L64)
            d2 = _mic3(rc - _load3(rx, ry, rz, j2), L64)
            d3 = _mic3(rc - _load3(rx, ry, rz, j3), L64)
            d4 = _mic3(rc - _load3(rx, ry, rz, j4), L64)
            return constraint_virial_star4(d1, d2, d3, d4, vc,
                                           _load3(vx, vy, vz, j1), _load3(vx, vy, vz, j2),
                                           _load3(vx, vy, vz, j3), _load3(vx, vy, vz, j4),
                                           fc,
                                           _load3(fx, fy, fz, j1), _load3(fx, fy, fz, j2),
                                           _load3(fx, fy, fz, j3), _load3(fx, fy, fz, j4),
                                           wc, inv_mh1[i], inv_mh2[i], inv_mh3[i], inv_mh4[i])
        end
    end
end

function _virial_star_kernel!(out, topo, invm, status, r, v, f, box, ::Val{BY_ATOM}) where {BY_ATOM}
    c_idx, h1, h2, h3, h4, k_bonds = topo
    inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = invm
    rx, ry, rz = r; vx, vy, vz = v; fx, fy, fz = f
    T = eltype(out)
    L = Definitions.box_lengths(box, Val(3))
    L64 = (Float64(L[1]), Float64(L[2]), Float64(L[3]))
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(c_idx) && return nothing
    @inbounds begin
        w, ok = _eval_star_virial(i, c_idx, h1, h2, h3, h4, k_bonds,
                                  inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4,
                                  rx, ry, rz, vx, vy, vz, fx, fy, fz, L64)
        status[i] = ok ? Int32(0) : Int32(3)
        row = BY_ATOM ? Int(c_idx[i]) : i
        out[row, 1] = T(w[1]); out[row, 2] = T(w[2]); out[row, 3] = T(w[3])
        out[row, 4] = T(w[4]); out[row, 5] = T(w[5]); out[row, 6] = T(w[6])
    end
    return nothing
end

# ==============================================================================
# CUDA Kernels — General connected clusters (<= 13 arguments)
# ==============================================================================

function _save_general_kernel!(refs, atoms, r)
    ref_x, ref_y, ref_z = refs
    rx, ry, rz = r
    k = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    k > length(atoms) && return nothing
    @inbounds begin
        j = atoms[k]
        ref_x[k] = Float64(rx[j]); ref_y[k] = Float64(ry[j]); ref_z[k] = Float64(rz[j])
    end
    return nothing
end

function _shake_general_kernel!(gtopo, gbufs, status, status_offset::Int32,
                                r, v, u, box, ctrl::Tuple{Float64,Int32,Float64},
                                ::Val{UPDATE_V}, ::Val{UNWRAP}) where {UPDATE_V,UNWRAP}
    atom_off, atom_len, edge_off, edge_len, atoms, parent, inv_mass, e1, e2, d_sq = gtopo
    ref_x, ref_y, ref_z, ox, oy, oz, lx, ly, lz = gbufs
    rx, ry, rz = r; vx, vy, vz = v; rxu, ryu, rzu = u
    tol, maxiter, h = ctrl
    T = eltype(rx)
    L = Definitions.box_lengths(box, Val(3))
    L64 = (Float64(L[1]), Float64(L[2]), Float64(L[3]))
    g = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    g > length(atom_off) && return nothing
    inv_h = UPDATE_V ? (1.0 / h) : 0.0
    @inbounds begin
        a0 = Int(atom_off[g]); na = Int(atom_len[g])
        e0 = Int(edge_off[g]); ne = Int(edge_len[g])
        r0x = ref_x[a0 + 1]; r0y = ref_y[a0 + 1]; r0z = ref_z[a0 + 1]
        ox[a0 + 1] = 0.0; oy[a0 + 1] = 0.0; oz[a0 + 1] = 0.0
        for k in 2:na
            p = Int(parent[a0 + k])
            ox[a0 + k] = ox[a0 + p] + _mic64(ref_x[a0 + k] - ref_x[a0 + p], L64[1])
            oy[a0 + k] = oy[a0 + p] + _mic64(ref_y[a0 + k] - ref_y[a0 + p], L64[2])
            oz[a0 + k] = oz[a0 + p] + _mic64(ref_z[a0 + k] - ref_z[a0 + p], L64[3])
        end
        for k in 1:na
            j = atoms[a0 + k]
            lx[a0 + k] = ox[a0 + k] + _mic64(Float64(rx[j]) - ref_x[a0 + k], L64[1])
            ly[a0 + k] = oy[a0 + k] + _mic64(Float64(ry[j]) - ref_y[a0 + k], L64[2])
            lz[a0 + k] = oz[a0 + k] + _mic64(Float64(rz[j]) - ref_z[a0 + k], L64[3])
        end
        ok = false
        for it in Int32(0):maxiter
            max_err = 0.0
            for e in 1:ne
                uu = a0 + Int(e1[e0 + e]); vv = a0 + Int(e2[e0 + e])
                dx = lx[uu] - lx[vv]; dy = ly[uu] - ly[vv]; dz = lz[uu] - lz[vv]
                r2 = dx * dx + dy * dy + dz * dz
                err = abs(r2 / d_sq[e0 + e] - 1.0)
                if !isfinite(err)
                    max_err = Inf
                    break
                end
                err > max_err && (max_err = err)
            end
            isfinite(max_err) || break
            if max_err <= tol
                ok = true
                break
            end
            it == maxiter && break
            step_ok = true
            for e in 1:ne
                uu = a0 + Int(e1[e0 + e]); vv = a0 + Int(e2[e0 + e])
                dx = lx[uu] - lx[vv]; dy = ly[uu] - ly[vv]; dz = lz[uu] - lz[vv]
                bx = ox[uu] - ox[vv]; by = oy[uu] - oy[vv]; bz = oz[uu] - oz[vv]
                dsq = d_sq[e0 + e]
                diff = dsq - (dx * dx + dy * dy + dz * dz)
                wu = inv_mass[uu]; wv = inv_mass[vv]
                denom = 2.0 * (wu + wv) * (dx * bx + dy * by + dz * bz)
                if !(isfinite(denom) && abs(denom) > 1e-14 * dsq * (wu + wv))
                    step_ok = false
                    break
                end
                lam = diff / denom
                lx[uu] += (wu * lam) * bx; ly[uu] += (wu * lam) * by; lz[uu] += (wu * lam) * bz
                lx[vv] -= (wv * lam) * bx; ly[vv] -= (wv * lam) * by; lz[vv] -= (wv * lam) * bz
            end
            step_ok || break
        end
        status[Int(status_offset) + g] = ok ? Int32(0) : Int32(1)
        ok || return nothing
        for k in 1:na
            j = atoms[a0 + k]
            tx = ox[a0 + k] + _mic64(Float64(rx[j]) - ref_x[a0 + k], L64[1])
            ty = oy[a0 + k] + _mic64(Float64(ry[j]) - ref_y[a0 + k], L64[2])
            tz = oz[a0 + k] + _mic64(Float64(rz[j]) - ref_z[a0 + k], L64[3])
            ddx = lx[a0 + k] - tx; ddy = ly[a0 + k] - ty; ddz = lz[a0 + k] - tz
            rx[j] = T(_mic64(r0x + lx[a0 + k], L64[1]))
            ry[j] = T(_mic64(r0y + ly[a0 + k], L64[2]))
            rz[j] = T(_mic64(r0z + lz[a0 + k], L64[3]))
            if UPDATE_V
                vx[j] = T(Float64(vx[j]) + ddx * inv_h)
                vy[j] = T(Float64(vy[j]) + ddy * inv_h)
                vz[j] = T(Float64(vz[j]) + ddz * inv_h)
            end
            if UNWRAP
                rxu[j] = T(Float64(rxu[j]) + ddx)
                ryu[j] = T(Float64(ryu[j]) + ddy)
                rzu[j] = T(Float64(rzu[j]) + ddz)
            end
        end
    end
    return nothing
end

function _rattle_general_kernel!(gtopo, gbufs, status, status_offset::Int32,
                                 r, v, box, tol::Float64, maxiter::Int32)
    atom_off, atom_len, edge_off, edge_len, atoms, parent, inv_mass, e1, e2, d_sq = gtopo
    _, _, _, ox, oy, oz, lx, ly, lz = gbufs
    rx, ry, rz = r; vx, vy, vz = v
    T = eltype(vx)
    L = Definitions.box_lengths(box, Val(3))
    L64 = (Float64(L[1]), Float64(L[2]), Float64(L[3]))
    g = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    g > length(atom_off) && return nothing
    @inbounds begin
        a0 = Int(atom_off[g]); na = Int(atom_len[g])
        e0 = Int(edge_off[g]); ne = Int(edge_len[g])
        ox[a0 + 1] = 0.0; oy[a0 + 1] = 0.0; oz[a0 + 1] = 0.0
        for k in 2:na
            p = Int(parent[a0 + k])
            jk = atoms[a0 + k]; jp = atoms[a0 + p]
            ox[a0 + k] = ox[a0 + p] + _mic64(Float64(rx[jk]) - Float64(rx[jp]), L64[1])
            oy[a0 + k] = oy[a0 + p] + _mic64(Float64(ry[jk]) - Float64(ry[jp]), L64[2])
            oz[a0 + k] = oz[a0 + p] + _mic64(Float64(rz[jk]) - Float64(rz[jp]), L64[3])
        end
        vmax = 0.0
        for k in 1:na
            j = atoms[a0 + k]
            vxk = Float64(vx[j]); vyk = Float64(vy[j]); vzk = Float64(vz[j])
            lx[a0 + k] = vxk; ly[a0 + k] = vyk; lz[a0 + k] = vzk
            vm = sqrt(vxk * vxk + vyk * vyk + vzk * vzk)
            vm > vmax && (vmax = vm)
        end
        vtol = tol * vmax
        ok = false
        for it in Int32(0):maxiter
            max_err = 0.0
            for e in 1:ne
                uu = a0 + Int(e1[e0 + e]); vv = a0 + Int(e2[e0 + e])
                dx = ox[uu] - ox[vv]; dy = oy[uu] - oy[vv]; dz = oz[uu] - oz[vv]
                dvx = lx[uu] - lx[vv]; dvy = ly[uu] - ly[vv]; dvz = lz[uu] - lz[vv]
                dot_rv = dx * dvx + dy * dvy + dz * dvz
                err = abs(dot_rv) / sqrt(d_sq[e0 + e])
                if !isfinite(err)
                    max_err = Inf
                    break
                end
                err > max_err && (max_err = err)
            end
            isfinite(max_err) || break
            if max_err <= vtol
                ok = true
                break
            end
            it == maxiter && break
            step_ok = true
            for e in 1:ne
                uu = a0 + Int(e1[e0 + e]); vv = a0 + Int(e2[e0 + e])
                dx = ox[uu] - ox[vv]; dy = oy[uu] - oy[vv]; dz = oz[uu] - oz[vv]
                dvx = lx[uu] - lx[vv]; dvy = ly[uu] - ly[vv]; dvz = lz[uu] - lz[vv]
                r2 = dx * dx + dy * dy + dz * dz
                wu = inv_mass[uu]; wv = inv_mass[vv]
                denom = (wu + wv) * r2
                if !(isfinite(denom) && denom > 0.0)
                    step_ok = false
                    break
                end
                mu = -(dx * dvx + dy * dvy + dz * dvz) / denom
                lx[uu] += (wu * mu) * dx; ly[uu] += (wu * mu) * dy; lz[uu] += (wu * mu) * dz
                lx[vv] -= (wv * mu) * dx; ly[vv] -= (wv * mu) * dy; lz[vv] -= (wv * mu) * dz
            end
            step_ok || break
        end
        status[Int(status_offset) + g] = ok ? Int32(0) : Int32(2)
        ok || return nothing
        for k in 1:na
            j = atoms[a0 + k]
            vx[j] = T(lx[a0 + k]); vy[j] = T(ly[a0 + k]); vz[j] = T(lz[a0 + k])
        end
    end
    return nothing
end

function _virial_general_kernel!(out, out_offset::Int32, gtopo, gbufs,
                                 status, status_offset::Int32, r, v, f, box,
                                 tol::Float64, maxiter::Int32, ::Val{BY_ATOM}) where {BY_ATOM}
    atom_off, atom_len, edge_off, edge_len, atoms, parent, inv_mass, e1, e2, _ = gtopo
    _, _, _, ox, oy, oz, lx, ly, lz = gbufs
    rx, ry, rz = r; vx, vy, vz = v; fx, fy, fz = f
    T = eltype(out)
    L = Definitions.box_lengths(box, Val(3))
    L64 = (Float64(L[1]), Float64(L[2]), Float64(L[3]))
    g = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    g > length(atom_off) && return nothing
    @inbounds begin
        a0 = Int(atom_off[g]); na = Int(atom_len[g])
        e0 = Int(edge_off[g]); ne = Int(edge_len[g])
        ox[a0 + 1] = 0.0; oy[a0 + 1] = 0.0; oz[a0 + 1] = 0.0
        for k in 2:na
            p = Int(parent[a0 + k])
            jk = atoms[a0 + k]; jp = atoms[a0 + p]
            ox[a0 + k] = ox[a0 + p] + _mic64(Float64(rx[jk]) - Float64(rx[jp]), L64[1])
            oy[a0 + k] = oy[a0 + p] + _mic64(Float64(ry[jk]) - Float64(ry[jp]), L64[2])
            oz[a0 + k] = oz[a0 + p] + _mic64(Float64(rz[jk]) - Float64(rz[jp]), L64[3])
        end
        for k in 1:na
            j = atoms[a0 + k]; w = inv_mass[a0 + k]
            lx[a0 + k] = w * Float64(fx[j])
            ly[a0 + k] = w * Float64(fy[j])
            lz[a0 + k] = w * Float64(fz[j])
        end
        cluster_sc = 0.0
        for e in 1:ne
            uu = a0 + Int(e1[e0 + e]); vv = a0 + Int(e2[e0 + e])
            gu = atoms[uu]; gv = atoms[vv]
            dx = ox[uu] - ox[vv]; dy = oy[uu] - oy[vv]; dz = oz[uu] - oz[vv]
            dax = lx[uu] - lx[vv]; day = ly[uu] - ly[vv]; daz = lz[uu] - lz[vv]
            dvx = Float64(vx[gu]) - Float64(vx[gv])
            dvy = Float64(vy[gu]) - Float64(vy[gv])
            dvz = Float64(vz[gu]) - Float64(vz[gv])
            r_norm = sqrt(dx * dx + dy * dy + dz * dz)
            da_norm = sqrt(dax * dax + day * day + daz * daz)
            sc_e = r_norm * da_norm + (dvx * dvx + dvy * dvy + dvz * dvz)
            sc_e > cluster_sc && (cluster_sc = sc_e)
        end
        ok = false
        for it in Int32(0):maxiter
            max_rel = 0.0
            for e in 1:ne
                uu = a0 + Int(e1[e0 + e]); vv = a0 + Int(e2[e0 + e])
                gu = atoms[uu]; gv = atoms[vv]
                dx = ox[uu] - ox[vv]; dy = oy[uu] - oy[vv]; dz = oz[uu] - oz[vv]
                dax = lx[uu] - lx[vv]; day = ly[uu] - ly[vv]; daz = lz[uu] - lz[vv]
                dvx = Float64(vx[gu]) - Float64(vx[gv])
                dvy = Float64(vy[gu]) - Float64(vy[gv])
                dvz = Float64(vz[gu]) - Float64(vz[gv])
                res = -(dx * dax + dy * day + dz * daz + dvx * dvx + dvy * dvy + dvz * dvz)
                sc = max(sqrt(dx * dx + dy * dy + dz * dz) * sqrt(dax * dax + day * day + daz * daz) +
                         (dvx * dvx + dvy * dvy + dvz * dvz), cluster_sc)
                rel = sc > 0.0 ? (abs(res) / sc) : (res == 0.0 ? 0.0 : Inf)
                if !isfinite(rel)
                    max_rel = Inf
                    break
                end
                rel > max_rel && (max_rel = rel)
            end
            isfinite(max_rel) || break
            if max_rel <= tol
                ok = true
                break
            end
            it == maxiter && break
            step_ok = true
            for e in 1:ne
                uu = a0 + Int(e1[e0 + e]); vv = a0 + Int(e2[e0 + e])
                gu = atoms[uu]; gv = atoms[vv]
                dx = ox[uu] - ox[vv]; dy = oy[uu] - oy[vv]; dz = oz[uu] - oz[vv]
                dax = lx[uu] - lx[vv]; day = ly[uu] - ly[vv]; daz = lz[uu] - lz[vv]
                dvx = Float64(vx[gu]) - Float64(vx[gv])
                dvy = Float64(vy[gu]) - Float64(vy[gv])
                dvz = Float64(vz[gu]) - Float64(vz[gv])
                r2 = dx * dx + dy * dy + dz * dz
                wu = inv_mass[uu]; wv = inv_mass[vv]
                denom = (wu + wv) * r2
                if !(isfinite(denom) && denom > 0.0)
                    step_ok = false
                    break
                end
                dlam = -(dx * dax + dy * day + dz * daz + dvx * dvx + dvy * dvy + dvz * dvz) / denom
                lx[uu] += (wu * dlam) * dx; ly[uu] += (wu * dlam) * dy; lz[uu] += (wu * dlam) * dz
                lx[vv] -= (wv * dlam) * dx; ly[vv] -= (wv * dlam) * dy; lz[vv] -= (wv * dlam) * dz
            end
            step_ok || break
        end
        status[Int(status_offset) + g] = ok ? Int32(0) : Int32(3)
        wxx = 0.0; wyy = 0.0; wzz = 0.0; wxy = 0.0; wxz = 0.0; wyz = 0.0
        if ok
            for k in 2:na
                j = atoms[a0 + k]; w = inv_mass[a0 + k]
                fcx = lx[a0 + k] / w - Float64(fx[j])
                fcy = ly[a0 + k] / w - Float64(fy[j])
                fcz = lz[a0 + k] / w - Float64(fz[j])
                rxk = ox[a0 + k]; ryk = oy[a0 + k]; rzk = oz[a0 + k]
                wxx += rxk * fcx; wyy += ryk * fcy; wzz += rzk * fcz
                wxy += rxk * fcy; wxz += rxk * fcz; wyz += ryk * fcz
            end
        end
        row = BY_ATOM ? Int(atoms[a0 + 1]) : (Int(out_offset) + g)
        out[row, 1] = T(wxx); out[row, 2] = T(wyy); out[row, 3] = T(wzz)
        out[row, 4] = T(wxy); out[row, 5] = T(wxz); out[row, 6] = T(wyz)
    end
    return nothing
end

# ==============================================================================
# Molecular scaling & intramolecular virial kernels (<= 7 arguments)
# ==============================================================================

function _intramolecular_star_kernel!(out, topo, invm, r, f, box)
    c_idx, h1, h2, h3, h4, k_bonds = topo
    inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = invm
    rx, ry, rz = r; fx, fy, fz = f
    L = Definitions.box_lengths(box, Val(3))
    L64 = (Float64(L[1]), Float64(L[2]), Float64(L[3]))
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(c_idx) && return nothing
    @inbounds begin
        ic = c_idx[i]; k = k_bonds[i]
        mc = 1.0 / inv_mc[i]
        rc = _load3(rx, ry, rz, ic)
        fc = _load3(fx, fy, fz, ic)
        mtot = mc
        com_x = 0.0; com_y = 0.0; com_z = 0.0

        j1 = h1[i]; m1 = 1.0 / inv_mh1[i]
        x1 = _mic3(_load3(rx, ry, rz, j1) - rc, L64)
        mtot += m1; com_x += m1 * x1[1]; com_y += m1 * x1[2]; com_z += m1 * x1[3]

        j2 = ic; x2 = SVector{3,Float64}(0.0, 0.0, 0.0)
        if k >= Int32(2)
            j2 = h2[i]; m2 = 1.0 / inv_mh2[i]
            x2 = _mic3(_load3(rx, ry, rz, j2) - rc, L64)
            mtot += m2; com_x += m2 * x2[1]; com_y += m2 * x2[2]; com_z += m2 * x2[3]
        end
        j3 = ic; x3 = SVector{3,Float64}(0.0, 0.0, 0.0)
        if k >= Int32(3)
            j3 = h3[i]; m3 = 1.0 / inv_mh3[i]
            x3 = _mic3(_load3(rx, ry, rz, j3) - rc, L64)
            mtot += m3; com_x += m3 * x3[1]; com_y += m3 * x3[2]; com_z += m3 * x3[3]
        end
        j4 = ic; x4 = SVector{3,Float64}(0.0, 0.0, 0.0)
        if k >= Int32(4)
            j4 = h4[i]; m4 = 1.0 / inv_mh4[i]
            x4 = _mic3(_load3(rx, ry, rz, j4) - rc, L64)
            mtot += m4; com_x += m4 * x4[1]; com_y += m4 * x4[2]; com_z += m4 * x4[3]
        end

        com = SVector{3,Float64}(com_x / mtot, com_y / mtot, com_z / mtot)
        acc = _dot3(-com, fc) + _dot3(x1 - com, _load3(fx, fy, fz, j1))
        k >= Int32(2) && (acc += _dot3(x2 - com, _load3(fx, fy, fz, j2)))
        k >= Int32(3) && (acc += _dot3(x3 - com, _load3(fx, fy, fz, j3)))
        k >= Int32(4) && (acc += _dot3(x4 - com, _load3(fx, fy, fz, j4)))
        out[i] = acc
    end
    return nothing
end

function _intramolecular_general_kernel!(out, out_offset::Int32, gtopo, gbufs, r, f, box)
    atom_off, atom_len, _, _, atoms, parent, inv_mass, _, _, _ = gtopo
    _, _, _, ox, oy, oz, _, _, _ = gbufs
    rx, ry, rz = r; fx, fy, fz = f
    L = Definitions.box_lengths(box, Val(3))
    L64 = (Float64(L[1]), Float64(L[2]), Float64(L[3]))
    g = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    g > length(atom_off) && return nothing
    @inbounds begin
        a0 = Int(atom_off[g]); na = Int(atom_len[g])
        ox[a0 + 1] = 0.0; oy[a0 + 1] = 0.0; oz[a0 + 1] = 0.0
        mtot = 1.0 / inv_mass[a0 + 1]
        cx = 0.0; cy = 0.0; cz = 0.0
        for k in 2:na
            p = Int(parent[a0 + k])
            jk = atoms[a0 + k]; jp = atoms[a0 + p]
            xk = ox[a0 + p] + _mic64(Float64(rx[jk]) - Float64(rx[jp]), L64[1])
            yk = oy[a0 + p] + _mic64(Float64(ry[jk]) - Float64(ry[jp]), L64[2])
            zk = oz[a0 + p] + _mic64(Float64(rz[jk]) - Float64(rz[jp]), L64[3])
            ox[a0 + k] = xk; oy[a0 + k] = yk; oz[a0 + k] = zk
            mk = 1.0 / inv_mass[a0 + k]
            mtot += mk; cx += mk * xk; cy += mk * yk; cz += mk * zk
        end
        cx /= mtot; cy /= mtot; cz /= mtot
        acc = 0.0
        for k in 1:na
            j = atoms[a0 + k]
            acc += (ox[a0 + k] - cx) * Float64(fx[j]) +
                   (oy[a0 + k] - cy) * Float64(fy[j]) +
                   (oz[a0 + k] - cz) * Float64(fz[j])
        end
        out[Int(out_offset) + g] = acc
    end
    return nothing
end

@inline function _wrap_coord64(x::Float64, L::Float64)
    return x - round(x / L) * L
end

function _scale_star_kernel!(r, topo, invm,
                             s::NTuple{3,Float64}, Lold::NTuple{3,Float64}, Lnew::NTuple{3,Float64},
                             ::Val{WRAP}) where {WRAP}
    rx, ry, rz = r
    c_idx, h1, h2, h3, h4, k_bonds = topo
    inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = invm
    T = eltype(rx)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(c_idx) && return nothing
    @inbounds begin
        ic = c_idx[i]; k = k_bonds[i]
        mc = 1.0 / inv_mc[i]
        rc = _load3(rx, ry, rz, ic)
        mtot = mc; cx = 0.0; cy = 0.0; cz = 0.0

        j1 = h1[i]; m1 = 1.0 / inv_mh1[i]
        r1 = _load3(rx, ry, rz, j1)
        x1 = WRAP ? _mic3(r1 - rc, Lold) : (r1 - rc)
        mtot += m1; cx += m1 * x1[1]; cy += m1 * x1[2]; cz += m1 * x1[3]

        j2 = ic; x2 = SVector{3,Float64}(0.0, 0.0, 0.0)
        if k >= Int32(2)
            j2 = h2[i]; m2 = 1.0 / inv_mh2[i]
            r2 = _load3(rx, ry, rz, j2)
            x2 = WRAP ? _mic3(r2 - rc, Lold) : (r2 - rc)
            mtot += m2; cx += m2 * x2[1]; cy += m2 * x2[2]; cz += m2 * x2[3]
        end
        j3 = ic; x3 = SVector{3,Float64}(0.0, 0.0, 0.0)
        if k >= Int32(3)
            j3 = h3[i]; m3 = 1.0 / inv_mh3[i]
            r3 = _load3(rx, ry, rz, j3)
            x3 = WRAP ? _mic3(r3 - rc, Lold) : (r3 - rc)
            mtot += m3; cx += m3 * x3[1]; cy += m3 * x3[2]; cz += m3 * x3[3]
        end
        j4 = ic; x4 = SVector{3,Float64}(0.0, 0.0, 0.0)
        if k >= Int32(4)
            j4 = h4[i]; m4 = 1.0 / inv_mh4[i]
            r4 = _load3(rx, ry, rz, j4)
            x4 = WRAP ? _mic3(r4 - rc, Lold) : (r4 - rc)
            mtot += m4; cx += m4 * x4[1]; cy += m4 * x4[2]; cz += m4 * x4[3]
        end

        com = rc + SVector{3,Float64}(cx / mtot, cy / mtot, cz / mtot)
        d = SVector{3,Float64}((s[1] - 1.0) * com[1], (s[2] - 1.0) * com[2], (s[3] - 1.0) * com[3])
        pc = rc + d
        rx[ic] = T(WRAP ? _wrap_coord64(pc[1], Lnew[1]) : pc[1])
        ry[ic] = T(WRAP ? _wrap_coord64(pc[2], Lnew[2]) : pc[2])
        rz[ic] = T(WRAP ? _wrap_coord64(pc[3], Lnew[3]) : pc[3])
        p1 = rc + x1 + d
        rx[j1] = T(WRAP ? _wrap_coord64(p1[1], Lnew[1]) : p1[1])
        ry[j1] = T(WRAP ? _wrap_coord64(p1[2], Lnew[2]) : p1[2])
        rz[j1] = T(WRAP ? _wrap_coord64(p1[3], Lnew[3]) : p1[3])
        if k >= Int32(2)
            p2 = rc + x2 + d
            rx[j2] = T(WRAP ? _wrap_coord64(p2[1], Lnew[1]) : p2[1])
            ry[j2] = T(WRAP ? _wrap_coord64(p2[2], Lnew[2]) : p2[2])
            rz[j2] = T(WRAP ? _wrap_coord64(p2[3], Lnew[3]) : p2[3])
        end
        if k >= Int32(3)
            p3 = rc + x3 + d
            rx[j3] = T(WRAP ? _wrap_coord64(p3[1], Lnew[1]) : p3[1])
            ry[j3] = T(WRAP ? _wrap_coord64(p3[2], Lnew[2]) : p3[2])
            rz[j3] = T(WRAP ? _wrap_coord64(p3[3], Lnew[3]) : p3[3])
        end
        if k >= Int32(4)
            p4 = rc + x4 + d
            rx[j4] = T(WRAP ? _wrap_coord64(p4[1], Lnew[1]) : p4[1])
            ry[j4] = T(WRAP ? _wrap_coord64(p4[2], Lnew[2]) : p4[2])
            rz[j4] = T(WRAP ? _wrap_coord64(p4[3], Lnew[3]) : p4[3])
        end
    end
    return nothing
end

function _scale_general_kernel!(r, gtopo, gbufs,
                                s::NTuple{3,Float64}, Lold::NTuple{3,Float64},
                                Lnew::NTuple{3,Float64}, ::Val{WRAP}) where {WRAP}
    rx, ry, rz = r
    atom_off, atom_len, _, _, atoms, parent, inv_mass, _, _, _ = gtopo
    _, _, _, ox, oy, oz, _, _, _ = gbufs
    T = eltype(rx)
    g = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    g > length(atom_off) && return nothing
    @inbounds begin
        a0 = Int(atom_off[g]); na = Int(atom_len[g])
        j0 = atoms[a0 + 1]
        r0 = _load3(rx, ry, rz, j0)
        ox[a0 + 1] = 0.0; oy[a0 + 1] = 0.0; oz[a0 + 1] = 0.0
        mtot = 1.0 / inv_mass[a0 + 1]; cx = 0.0; cy = 0.0; cz = 0.0
        for k in 2:na
            p = Int(parent[a0 + k])
            jk = atoms[a0 + k]; jp = atoms[a0 + p]
            dx = Float64(rx[jk]) - Float64(rx[jp])
            dy = Float64(ry[jk]) - Float64(ry[jp])
            dz = Float64(rz[jk]) - Float64(rz[jp])
            xk = ox[a0 + p] + (WRAP ? _mic64(dx, Lold[1]) : dx)
            yk = oy[a0 + p] + (WRAP ? _mic64(dy, Lold[2]) : dy)
            zk = oz[a0 + p] + (WRAP ? _mic64(dz, Lold[3]) : dz)
            ox[a0 + k] = xk; oy[a0 + k] = yk; oz[a0 + k] = zk
            mk = 1.0 / inv_mass[a0 + k]
            mtot += mk; cx += mk * xk; cy += mk * yk; cz += mk * zk
        end
        com_x = r0[1] + cx / mtot; com_y = r0[2] + cy / mtot; com_z = r0[3] + cz / mtot
        dx_s = (s[1] - 1.0) * com_x; dy_s = (s[2] - 1.0) * com_y; dz_s = (s[3] - 1.0) * com_z
        for k in 1:na
            j = atoms[a0 + k]
            px = r0[1] + ox[a0 + k] + dx_s
            py = r0[2] + oy[a0 + k] + dy_s
            pz = r0[3] + oz[a0 + k] + dz_s
            rx[j] = T(WRAP ? _wrap_coord64(px, Lnew[1]) : px)
            ry[j] = T(WRAP ? _wrap_coord64(py, Lnew[2]) : py)
            rz[j] = T(WRAP ? _wrap_coord64(pz, Lnew[3]) : pz)
        end
    end
    return nothing
end

# ==============================================================================
# Host launch wrappers
# ==============================================================================

function check_status(ws::ConstraintClusterWorkspace)
    maximum(ws.status) == 0 ||
        throw(DomainError(:constraint_clusters, "Bond-length constraints failed; configuration is not valid"))
    return nothing
end

function save_reference!(ws::ConstraintClusterWorkspace, rx, ry, rz)
    _validate_buffers(ws, (rx, ry, rz))
    r = (rx, ry, rz)
    s = ws.stars
    if s.n > 0
        @cuda threads=128 blocks=cld(s.n, 128) _save_star_kernel!(star_refs(s), star_topo(s), r)
    end
    g = ws.general
    if g.n > 0
        @cuda threads=128 blocks=cld(g.total_atoms, 128) _save_general_kernel!(gen_refs(g), g.atoms, r)
    end
    ws.reference_ready = true
    return ws
end

function project_positions!(ws::ConstraintClusterWorkspace{T}, rx, ry, rz, box;
                            unwrapped=nothing) where {T}
    _validate_buffers(ws, (rx, ry, rz))
    L = _cluster_box(ws, box)
    u = unwrapped === nothing ? (rx, ry, rz) : unwrapped
    length(u) == 3 || throw(ArgumentError("Expected three unwrapped coordinate buffers"))
    _validate_buffers(ws, u)
    save_reference!(ws, rx, ry, rz)
    r = (rx, ry, rz)
    ctrl = (ws.tolerance, ws.maxiter, 1.0)
    s = ws.stars
    if s.n > 0
        topo = star_topo(s); dsqs = star_dsq(s); invm = star_invm(s); refs = star_refs(s)
        unw = Val(unwrapped !== nothing); f64 = Val(CONSTRAINT_F64[] || T === Float64)
        n123 = s.k_offsets[4] - 1
        if n123 > 0
            @cuda threads=STAR_THREADS blocks=cld(n123, STAR_THREADS) _shake_star123_kernel!(
                topo, dsqs, invm, refs, ws.status, r, r, u, L, ctrl, nothing,
                Int32(n123), f64, Val(false), unw, Val(false))
        end
        s4, n4 = star_range(s, 4)
        if n4 > 0
            @cuda threads=STAR_THREADS blocks=cld(n4, STAR_THREADS) _shake_star4_kernel!(
                topo, dsqs, invm, refs, ws.status, r, r, u, L, ctrl, nothing,
                Int32(s4), Int32(n4), f64, Val(false), unw, Val(false))
        end
    end
    g = ws.general
    if g.n > 0
        @cuda threads=128 blocks=cld(g.n, 128) _shake_general_kernel!(
            gen_topo(g), gen_bufs(g), ws.status, Int32(s.n),
            r, r, u, L, ctrl, Val(false), Val(unwrapped !== nothing))
    end
    ws.reference_ready = false
    check_status(ws)
    return nothing
end

function constrain_positions!(ws::ConstraintClusterWorkspace{T}, rx, ry, rz, vx, vy, vz, box, h;
                              unwrapped=nothing) where {T}
    h64 = Float64(h)
    (h64 > 0.0 && isfinite(h64)) || throw(ArgumentError("Constraint drift interval must be positive and finite"))
    ws.reference_ready || throw(ArgumentError("Save constraint reference coordinates before each drift"))
    _validate_buffers(ws, (rx, ry, rz, vx, vy, vz))
    L = _cluster_box(ws, box)
    u = unwrapped === nothing ? (rx, ry, rz) : unwrapped
    length(u) == 3 || throw(ArgumentError("Expected three unwrapped coordinate buffers"))
    _validate_buffers(ws, u)
    r = (rx, ry, rz); v = (vx, vy, vz)
    ctrl = (ws.tolerance, ws.maxiter, h64)
    s = ws.stars
    if s.n > 0
        topo = star_topo(s); dsqs = star_dsq(s); invm = star_invm(s); refs = star_refs(s)
        unw = Val(unwrapped !== nothing); f64 = Val(CONSTRAINT_F64[] || T === Float64)
        n123 = s.k_offsets[4] - 1
        if n123 > 0
            @cuda threads=STAR_THREADS blocks=cld(n123, STAR_THREADS) _shake_star123_kernel!(
                topo, dsqs, invm, refs, ws.status, r, v, u, L, ctrl, nothing,
                Int32(n123), f64, Val(true), unw, Val(false))
        end
        s4, n4 = star_range(s, 4)
        if n4 > 0
            @cuda threads=STAR_THREADS blocks=cld(n4, STAR_THREADS) _shake_star4_kernel!(
                topo, dsqs, invm, refs, ws.status, r, v, u, L, ctrl, nothing,
                Int32(s4), Int32(n4), f64, Val(true), unw, Val(false))
        end
    end
    g = ws.general
    if g.n > 0
        @cuda threads=128 blocks=cld(g.n, 128) _shake_general_kernel!(
            gen_topo(g), gen_bufs(g), ws.status, Int32(s.n),
            r, v, u, L, ctrl, Val(true), Val(unwrapped !== nothing))
    end
    ws.reference_ready = false
    check_status(ws)
    return nothing
end

function constrain_velocities!(ws::ConstraintClusterWorkspace{T}, rx, ry, rz, vx, vy, vz, box) where {T}
    _validate_buffers(ws, (rx, ry, rz, vx, vy, vz))
    L = _cluster_box(ws, box)
    r = (rx, ry, rz); v = (vx, vy, vz)
    s = ws.stars
    if s.n > 0
        topo = star_topo(s); invm = star_invm(s); refs = star_refs(s)
        f64 = Val(CONSTRAINT_F64[] || T === Float64)
        n123 = s.k_offsets[4] - 1
        if n123 > 0
            @cuda threads=STAR_THREADS blocks=cld(n123, STAR_THREADS) _rattle_star123_kernel!(
                topo, invm, refs, ws.status, r, v, L, nothing,
                Int32(n123), f64, Val(false), Val(false))
        end
        s4, n4 = star_range(s, 4)
        if n4 > 0
            @cuda threads=STAR_THREADS blocks=cld(n4, STAR_THREADS) _rattle_star4_kernel!(
                topo, invm, refs, ws.status, r, v, L, nothing,
                Int32(s4), Int32(n4), f64, Val(false), Val(false))
        end
    end
    g = ws.general
    if g.n > 0
        @cuda threads=128 blocks=cld(g.n, 128) _rattle_general_kernel!(
            gen_topo(g), gen_bufs(g), ws.status, Int32(s.n),
            r, v, L, ws.tolerance, ws.maxiter)
    end
    check_status(ws)
    return nothing
end

function constraint_virial!(out, ws::ConstraintClusterWorkspace, r, v, f, box)
    _validate_buffers(ws, (r..., v..., f...))
    size(out) == (ws.n_clusters, 6) || throw(ArgumentError("Invalid constraint virial buffer"))
    L = _cluster_box(ws, box)
    s = ws.stars
    if s.n > 0
        @cuda threads=128 blocks=cld(s.n, 128) _virial_star_kernel!(
            out, star_topo(s), star_invm(s), ws.status, r, v, f, L, Val(false))
    end
    g = ws.general
    if g.n > 0
        @cuda threads=128 blocks=cld(g.n, 128) _virial_general_kernel!(
            out, Int32(s.n), gen_topo(g), gen_bufs(g), ws.status, Int32(s.n),
            r, v, f, L, ws.tolerance, ws.maxiter, Val(false))
    end
    check_status(ws)
    return out
end

function intramolecular_virial_trace(ws::ConstraintClusterWorkspace, r, f, box)
    _validate_buffers(ws, (r..., f...))
    L = _cluster_box(ws, box)
    out = CUDA.zeros(Float64, ws.n_clusters)
    s = ws.stars
    if s.n > 0
        @cuda threads=128 blocks=cld(s.n, 128) _intramolecular_star_kernel!(
            out, star_topo(s), star_invm(s), r, f, L)
    end
    g = ws.general
    if g.n > 0
        @cuda threads=128 blocks=cld(g.n, 128) _intramolecular_general_kernel!(
            out, Int32(s.n), gen_topo(g), gen_bufs(g), r, f, L)
    end
    return Base.sum(out)
end

function scale_clusters!(ws::ConstraintClusterWorkspace, x, y, z, s_scale, Lold, Lnew, wrap::Bool)
    s64 = (Float64(s_scale[1]), Float64(s_scale[2]), Float64(s_scale[3]))
    Lo64 = (Float64(Lold[1]), Float64(Lold[2]), Float64(Lold[3]))
    Ln64 = (Float64(Lnew[1]), Float64(Lnew[2]), Float64(Lnew[3]))
    r = (x, y, z)
    st = ws.stars
    if st.n > 0
        @cuda threads=128 blocks=cld(st.n, 128) _scale_star_kernel!(
            r, star_topo(st), star_invm(st), s64, Lo64, Ln64, Val(wrap))
    end
    g = ws.general
    if g.n > 0
        @cuda threads=128 blocks=cld(g.n, 128) _scale_general_kernel!(
            r, gen_topo(g), gen_bufs(g), s64, Lo64, Ln64, Val(wrap))
    end
    return nothing
end

end # module ConstraintClusters
