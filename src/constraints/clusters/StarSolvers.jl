# Analytical and coupled Newton SHAKE, exact 1-shot RATTLE, and instantaneous
# constraint virial solvers for star clusters (X–H₁, X–H₂, X–H₃, X–H₄).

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
