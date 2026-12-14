# Included in ParticleDynamics.DeviceEngine. Pure-FP32-FMA double-float (`FloatFloat`)
# warp-cooperative linear solvers, RATTLE/SHAKE steps, and store helpers for Float32
# star-cluster (`k = 1, 2, 3`) constrained integration (`constraint_mode = :df64`).

@inline function _cc_ff_det_ok(det::RWC.FloatFloat, scale2::RWC.FloatFloat)
    d = det.hi; s = scale2.hi
    return isfinite(det) & isfinite(scale2) & (s >= 0.0f0) &
           ((s > 1.0f-30 && s < 1.0f30) ? (d * d > 1.0f-12 * s) :
            (abs(d) > 1.0f-6 * Base.sqrt_llvm(s >= 0.0f0 ? s : 0.0f0)))
end

@inline function _cc_ff_solve2(a11::RWC.FloatFloat, a12::RWC.FloatFloat,
                               a21::RWC.FloatFloat, a22::RWC.FloatFloat,
                               r1::RWC.FloatFloat, r2::RWC.FloatFloat)
    det = RWC.ff_mul_sub2(a11, a22, a12, a21)
    n1 = RWC.ff_mul_add2(a11, a11, a12, a12)
    n2 = RWC.ff_mul_add2(a21, a21, a22, a22)
    scale2 = n1 * n2
    ok = _cc_ff_det_ok(det, scale2)
    z = RWC.FloatFloat(0.0f0, 0.0f0)
    ok || return z, z, false
    invdet = inv(det)
    x1 = RWC.ff_mul_sub2(a22, r1, a12, r2) * invdet
    x2 = RWC.ff_mul_sub2(a11, r2, a21, r1) * invdet
    ok2 = isfinite(x1) & isfinite(x2)
    return (ok2 ? x1 : z), (ok2 ? x2 : z), ok2
end

@inline function _cc_warp_solve3_df64(m1::RWC.FloatFloat, m2::RWC.FloatFloat, m3::RWC.FloatFloat,
                                      rhs::RWC.FloatFloat, L1::Int32, L2::Int32, L3::Int32, sub::Int32)
    n_my = RWC.ff_dot3(m1, m2, m3, m1, m2, m3)
    scale2 = RWC.shfl_ff(n_my, L1) * RWC.shfl_ff(n_my, L2) * RWC.shfl_ff(n_my, L3)
    a11, a12, a13 = RWC.shfl_ff3(m1, m2, m3, L1)
    a21, a22, a23 = RWC.shfl_ff3(m1, m2, m3, L2)
    a31, a32, a33 = RWC.shfl_ff3(m1, m2, m3, L3)
    c23_1 = RWC.ff_mul_sub2(a22, a33, a32, a23)
    c23_2 = RWC.ff_mul_sub2(a32, a13, a12, a33)
    c23_3 = RWC.ff_mul_sub2(a12, a23, a22, a13)
    det = RWC.ff_dot3(a11, a21, a31, c23_1, c23_2, c23_3)
    ok = _cc_ff_det_ok(det, scale2)
    z = RWC.FloatFloat(0.0f0, 0.0f0)
    invdet = ok ? inv(det) : z
    r1 = RWC.shfl_ff(rhs, L1); r2 = RWC.shfl_ff(rhs, L2); r3 = RWC.shfl_ff(rhs, L3)
    num = if sub == Int32(1)
        RWC.ff_dot3(r1, r2, r3, c23_1, c23_2, c23_3)
    elseif sub == Int32(2)
        c31_1 = RWC.ff_mul_sub2(a23, a31, a33, a21)
        c31_2 = RWC.ff_mul_sub2(a33, a11, a13, a31)
        c31_3 = RWC.ff_mul_sub2(a13, a21, a23, a11)
        RWC.ff_dot3(r1, r2, r3, c31_1, c31_2, c31_3)
    elseif sub == Int32(3)
        c12_1 = RWC.ff_mul_sub2(a21, a32, a31, a22)
        c12_2 = RWC.ff_mul_sub2(a31, a12, a11, a32)
        c12_3 = RWC.ff_mul_sub2(a11, a22, a21, a12)
        RWC.ff_dot3(r1, r2, r3, c12_1, c12_2, c12_3)
    else
        z
    end
    lam = num * invdet
    ok_all = ok &
        (CUDA.shfl_sync(0xffffffff, Int32(isfinite(lam)), L1 % UInt32) != Int32(0)) &
        (CUDA.shfl_sync(0xffffffff, Int32(isfinite(lam)), L2 % UInt32) != Int32(0)) &
        (CUDA.shfl_sync(0xffffffff, Int32(isfinite(lam)), L3 % UInt32) != Int32(0))
    return (ok_all ? lam : z), ok_all
end

@inline function _cc_warp_rattle1_df64(ux0::Float32, uy0::Float32, uz0::Float32,
                                       bx::RWC.FloatFloat, by::RWC.FloatFloat, bz::RWC.FloatFloat,
                                       wc::RWC.FloatFloat, w_my::RWC.FloatFloat,
                                       denom::RWC.FloatFloat, ok1::Bool,
                                       sub::Int32, L0::Int32, L1::Int32)
    uL0 = L0 % UInt32
    ucx = CUDA.shfl_sync(0xffffffff, ux0, uL0)
    ucy = CUDA.shfl_sync(0xffffffff, uy0, uL0)
    ucz = CUDA.shfl_sync(0xffffffff, uz0, uL0)
    rhs1 = -RWC.ff_dot3(bx, by, bz, RWC.two_diff(ucx, ux0), RWC.two_diff(ucy, uy0), RWC.two_diff(ucz, uz0))
    z = RWC.FloatFloat(0.0f0, 0.0f0)
    mu1 = ok1 ? (rhs1 / denom) : z
    ok_r = CUDA.shfl_sync(0xffffffff, Int32(ok1 & isfinite(mu1)), L1 % UInt32) != Int32(0)
    mbx = mu1 * bx; mby = mu1 * by; mbz = mu1 * bz
    mb1x, mb1y, mb1z = RWC.shfl_ff3(mbx, mby, mbz, L1)
    ux = sub == Int32(0) ? Float32(RWC.FloatFloat(ux0) + wc * mb1x) : Float32(RWC.FloatFloat(ux0) - w_my * mbx)
    uy = sub == Int32(0) ? Float32(RWC.FloatFloat(uy0) + wc * mb1y) : Float32(RWC.FloatFloat(uy0) - w_my * mby)
    uz = sub == Int32(0) ? Float32(RWC.FloatFloat(uz0) + wc * mb1z) : Float32(RWC.FloatFloat(uz0) - w_my * mbz)
    return ux, uy, uz, ok_r
end

@inline function _cc_warp_rattle2_df64(ux0::Float32, uy0::Float32, uz0::Float32,
                                       bx::RWC.FloatFloat, by::RWC.FloatFloat, bz::RWC.FloatFloat,
                                       wc::RWC.FloatFloat, w_my::RWC.FloatFloat,
                                       sub::Int32, L0::Int32, L1::Int32, L2::Int32)
    uL0 = L0 % UInt32
    ucx = CUDA.shfl_sync(0xffffffff, ux0, uL0)
    ucy = CUDA.shfl_sync(0xffffffff, uy0, uL0)
    ucz = CUDA.shfl_sync(0xffffffff, uz0, uL0)
    b1x, b1y, b1z = RWC.shfl_ff3(bx, by, bz, L1)
    b2x, b2y, b2z = RWC.shfl_ff3(bx, by, bz, L2)
    b2_my = RWC.ff_dot3(bx, by, bz, bx, by, bz)
    a11 = (wc + RWC.shfl_ff(w_my, L1)) * RWC.shfl_ff(b2_my, L1)
    a22 = (wc + RWC.shfl_ff(w_my, L2)) * RWC.shfl_ff(b2_my, L2)
    a12 = wc * RWC.ff_dot3(b1x, b1y, b1z, b2x, b2y, b2z)
    rhs_r = -RWC.ff_dot3(bx, by, bz, RWC.two_diff(ucx, ux0), RWC.two_diff(ucy, uy0), RWC.two_diff(ucz, uz0))
    r1 = RWC.shfl_ff(rhs_r, L1); r2 = RWC.shfl_ff(rhs_r, L2)
    mu1, mu2, ok_r = _cc_ff_solve2(a11, a12, a12, a22, r1, r2)
    mu_my = sub == Int32(1) ? mu1 : mu2
    mbx = mu_my * bx; mby = mu_my * by; mbz = mu_my * bz
    mb1x, mb1y, mb1z = RWC.shfl_ff3(mbx, mby, mbz, L1)
    mb2x, mb2y, mb2z = RWC.shfl_ff3(mbx, mby, mbz, L2)
    ux = sub == Int32(0) ? Float32(RWC.FloatFloat(ux0) + wc * (mb1x + mb2x)) : Float32(RWC.FloatFloat(ux0) - w_my * mbx)
    uy = sub == Int32(0) ? Float32(RWC.FloatFloat(uy0) + wc * (mb1y + mb2y)) : Float32(RWC.FloatFloat(uy0) - w_my * mby)
    uz = sub == Int32(0) ? Float32(RWC.FloatFloat(uz0) + wc * (mb1z + mb2z)) : Float32(RWC.FloatFloat(uz0) - w_my * mbz)
    return ux, uy, uz, ok_r
end

@inline function _cc_warp_rattle3_df64(ux0::Float32, uy0::Float32, uz0::Float32,
                                       bx::RWC.FloatFloat, by::RWC.FloatFloat, bz::RWC.FloatFloat,
                                       wc::RWC.FloatFloat, w_my::RWC.FloatFloat,
                                       sub::Int32, L0::Int32, L1::Int32, L2::Int32, L3::Int32)
    uL0 = L0 % UInt32
    ucx = CUDA.shfl_sync(0xffffffff, ux0, uL0)
    ucy = CUDA.shfl_sync(0xffffffff, uy0, uL0)
    ucz = CUDA.shfl_sync(0xffffffff, uz0, uL0)
    b1x, b1y, b1z = RWC.shfl_ff3(bx, by, bz, L1)
    mr1 = (sub == Int32(1) ? (wc + w_my) : wc) * RWC.ff_dot3(bx, by, bz, b1x, b1y, b1z)
    b2x, b2y, b2z = RWC.shfl_ff3(bx, by, bz, L2)
    mr2 = (sub == Int32(2) ? (wc + w_my) : wc) * RWC.ff_dot3(bx, by, bz, b2x, b2y, b2z)
    b3x, b3y, b3z = RWC.shfl_ff3(bx, by, bz, L3)
    mr3 = (sub == Int32(3) ? (wc + w_my) : wc) * RWC.ff_dot3(bx, by, bz, b3x, b3y, b3z)
    rhs_r = -RWC.ff_dot3(bx, by, bz, RWC.two_diff(ucx, ux0), RWC.two_diff(ucy, uy0), RWC.two_diff(ucz, uz0))
    mu_my, ok_r = _cc_warp_solve3_df64(mr1, mr2, mr3, rhs_r, L1, L2, L3, sub)
    mbx = mu_my * bx; mby = mu_my * by; mbz = mu_my * bz
    smx = RWC.ff_sum3(RWC.shfl_ff(mbx, L1), RWC.shfl_ff(mbx, L2), RWC.shfl_ff(mbx, L3))
    smy = RWC.ff_sum3(RWC.shfl_ff(mby, L1), RWC.shfl_ff(mby, L2), RWC.shfl_ff(mby, L3))
    smz = RWC.ff_sum3(RWC.shfl_ff(mbz, L1), RWC.shfl_ff(mbz, L2), RWC.shfl_ff(mbz, L3))
    ux = sub == Int32(0) ? Float32(RWC.FloatFloat(ux0) + wc * smx) : Float32(RWC.FloatFloat(ux0) - w_my * mbx)
    uy = sub == Int32(0) ? Float32(RWC.FloatFloat(uy0) + wc * smy) : Float32(RWC.FloatFloat(uy0) - w_my * mby)
    uz = sub == Int32(0) ? Float32(RWC.FloatFloat(uz0) + wc * smz) : Float32(RWC.FloatFloat(uz0) - w_my * mbz)
    return ux, uy, uz, ok_r
end

@inline function _cc_warp_thermo_drift_df64!(ohx::RWC.FloatFloat, ohy::RWC.FloatFloat, ohz::RWC.FloatFloat,
                                             v1x::Float32, v1y::Float32, v1z::Float32,
                                             v2x::Float32, v2y::Float32, v2z::Float32,
                                             fx_j::Float32, fy_j::Float32, fz_j::Float32,
                                             bt1::Float32, bt2::Float32, bt3::Float32,
                                             du_b2::Float32, hT::Float32, inv_dt::Float32,
                                             gamma_c, dq, dU, j::Int32, valid::Bool, ok_r::Bool, unwrap,
                                             ::Val{DO_B2}, ::Val{UNWRAP}, ::Val{TRACK}) where {DO_B2,UNWRAP,TRACK}
    if TRACK && valid && ok_r
        @inbounds begin
            du_b1 = fma(v1x, fx_j, fma(v1y, fy_j, v1z * fz_j))
            dU[j] = DO_B2 ? ((dU[j] + du_b2) + du_b1) : (dU[j] + du_b1)
            vb1 = 0.5f0 * (v1x + v2x); vb2 = 0.5f0 * (v1y + v2y); vb3 = 0.5f0 * (v1z + v2z)
            vb2n = fma(vb1, vb1, fma(vb2, vb2, vb3 * vb3))
            vbb = fma(vb1, bt1, fma(vb2, bt2, vb3 * bt3))
            dq[j] += fma(-gamma_c[j], vb2n, vbb * inv_dt)
        end
    end
    dtx = RWC.two_sum(v1x, v2x) * hT
    dty = RWC.two_sum(v1y, v2y) * hT
    dtz = RWC.two_sum(v1z, v2z) * hT
    if UNWRAP && valid && ok_r
        TU = eltype(unwrap[1])
        @inbounds begin
            unwrap[1][j] += TU(dtx)
            unwrap[2][j] += TU(dty)
            unwrap[3][j] += TU(dtz)
        end
    end
    return ohx + dtx, ohy + dty, ohz + dtz
end

@inline function _cc_warp_shake1_df64(trx::RWC.FloatFloat, try_::RWC.FloatFloat, trz::RWC.FloatFloat,
                                      bx::RWC.FloatFloat, by::RWC.FloatFloat, bz::RWC.FloatFloat,
                                      b2_my::RWC.FloatFloat, wc::RWC.FloatFloat, w_my::RWC.FloatFloat,
                                      dsq_my::RWC.FloatFloat, sub::Int32, L0::Int32, L1::Int32)
    tcx, tcy, tcz = RWC.shfl_ff3(trx, try_, trz, L0)
    d0x = tcx - trx; d0y = tcy - try_; d0z = tcz - trz
    p_s = RWC.ff_dot3(d0x, d0y, d0z, bx, by, bz)
    q_s = RWC.ff_dot3(d0x, d0y, d0z, d0x, d0y, d0z) - dsq_my
    disc = RWC.ff_mul_sub2(p_s, p_s, b2_my, q_s)
    ok_s1 = isfinite(disc) & (disc >= 0.0f0) & (p_s > 0.0f0) & (b2_my > 0.0f0)
    z = RWC.FloatFloat(0.0f0, 0.0f0)
    lam1 = ok_s1 ? ((-q_s / (p_s + sqrt(ok_s1 ? disc : z))) / (wc + w_my)) : z
    ok_s = CUDA.shfl_sync(0xffffffff, Int32(ok_s1 & isfinite(lam1)), L1 % UInt32) != Int32(0)
    lbx = lam1 * bx; lby = lam1 * by; lbz = lam1 * bz
    lb1x, lb1y, lb1z = RWC.shfl_ff3(lbx, lby, lbz, L1)
    xnx = sub == Int32(0) ? (trx + wc * lb1x) : (trx - w_my * lbx)
    xny = sub == Int32(0) ? (try_ + wc * lb1y) : (try_ - w_my * lby)
    xnz = sub == Int32(0) ? (trz + wc * lb1z) : (trz - w_my * lbz)
    return xnx, xny, xnz, ok_s
end

# Mixed-Precision DF64 Newton (`Float32` predictor + 1–2 DF64-residual / Float32-Jacobian polish steps):
# preserves full 1e-12/1e-14 DF64 constraint accuracy while eliminating DF64 Jacobian assembly & linear solves.
@inline function _cc_warp_shake2_df64(trx::RWC.FloatFloat, try_::RWC.FloatFloat, trz::RWC.FloatFloat,
                                      bx::RWC.FloatFloat, by::RWC.FloatFloat, bz::RWC.FloatFloat,
                                      wc::RWC.FloatFloat, w_my::RWC.FloatFloat, dsq_my::RWC.FloatFloat,
                                      tol::Float32, maxiter::Int32, valid::Bool, ok_r::Bool,
                                      sub::Int32, L0::Int32, L1::Int32, L2::Int32)
    uL0 = L0 % UInt32; uL1 = L1 % UInt32; uL2 = L2 % UInt32
    bx_f = bx.hi; by_f = by.hi; bz_f = bz.hi; wc_f = wc.hi; w_f = w_my.hi; dsq_f = dsq_my.hi
    b1x = CUDA.shfl_sync(0xffffffff, bx_f, uL1); b1y = CUDA.shfl_sync(0xffffffff, by_f, uL1); b1z = CUDA.shfl_sync(0xffffffff, bz_f, uL1)
    b2x = CUDA.shfl_sync(0xffffffff, bx_f, uL2); b2y = CUDA.shfl_sync(0xffffffff, by_f, uL2); b2z = CUDA.shfl_sync(0xffffffff, bz_f, uL2)
    # Phase 1: Pure Float32 Newton predictor to ~4e-6 (accumulates lam_acc along reference bonds).
    xf = trx.hi; yf = try_.hi; zf = trz.hi
    lam_acc = 0.0f0
    done_p = !(valid & ok_r)
    tol_p = 4.0f-6 * dsq_f
    pred_iters = min(maxiter, Int32(6))
    it_p = Int32(0)
    while it_p < pred_iters
        CUDA.vote_any_sync(0xffffffff, !done_p) || break
        xcf = CUDA.shfl_sync(0xffffffff, xf, uL0); ycf = CUDA.shfl_sync(0xffffffff, yf, uL0); zcf = CUDA.shfl_sync(0xffffffff, zf, uL0)
        dmx = xcf - xf; dmy = ycf - yf; dmz = zcf - zf
        r2f = fma(dmx, dmx, fma(dmy, dmy, dmz * dmz))
        ef = abs(r2f - dsq_f)
        stm = (Int32(isfinite(ef)) << Int32(1)) | Int32(ef <= tol_p)
        sta = CUDA.shfl_sync(0xffffffff, stm, uL1) & CUDA.shfl_sync(0xffffffff, stm, uL2)
        if !done_p && (((sta & Int32(2)) == Int32(0)) | ((sta & Int32(1)) != Int32(0)))
            done_p = true
        end
        CUDA.vote_any_sync(0xffffffff, !done_p) || break
        rhsf = 0.5f0 * (dsq_f - r2f)
        rc1 = (sub == Int32(1) ? (wc_f + w_f) : wc_f) * fma(dmx, b1x, fma(dmy, b1y, dmz * b1z))
        rc2 = (sub == Int32(2) ? (wc_f + w_f) : wc_f) * fma(dmx, b2x, fma(dmy, b2y, dmz * b2z))
        m11 = CUDA.shfl_sync(0xffffffff, rc1, uL1); m12 = CUDA.shfl_sync(0xffffffff, rc2, uL1)
        m21 = CUDA.shfl_sync(0xffffffff, rc1, uL2); m22 = CUDA.shfl_sync(0xffffffff, rc2, uL2)
        rs1 = CUDA.shfl_sync(0xffffffff, rhsf, uL1); rs2 = CUDA.shfl_sync(0xffffffff, rhsf, uL2)
        l1, l2, ok2 = CC._solve2(m11, m12, m21, m22, rs1, rs2)
        dl = sub == Int32(1) ? l1 : l2
        if !done_p
            if !ok2
                done_p = true
            else
                lam_acc += dl
                if sub == Int32(0)
                    xf = fma(wc_f, fma(l2, b2x, l1 * b1x), xf)
                    yf = fma(wc_f, fma(l2, b2y, l1 * b1y), yf)
                    zf = fma(wc_f, fma(l2, b2z, l1 * b1z), zf)
                else
                    xf = fma(-(w_f * dl), bx_f, xf); yf = fma(-(w_f * dl), by_f, yf); zf = fma(-(w_f * dl), bz_f, zf)
                end
            end
        end
        it_p += Int32(1)
    end
    # Apply predictor multiplier ONCE in exact DF64 on the constraint manifold
    lbx0 = RWC.FloatFloat(lam_acc) * bx; lby0 = RWC.FloatFloat(lam_acc) * by; lbz0 = RWC.FloatFloat(lam_acc) * bz
    slx0 = RWC.shfl_ff(lbx0, L1) + RWC.shfl_ff(lbx0, L2)
    sly0 = RWC.shfl_ff(lby0, L1) + RWC.shfl_ff(lby0, L2)
    slz0 = RWC.shfl_ff(lbz0, L1) + RWC.shfl_ff(lbz0, L2)
    xnx = (valid & ok_r) ? (sub == Int32(0) ? (trx + wc * slx0) : (trx - w_my * lbx0)) : trx
    xny = (valid & ok_r) ? (sub == Int32(0) ? (try_ + wc * sly0) : (try_ - w_my * lby0)) : try_
    xnz = (valid & ok_r) ? (sub == Int32(0) ? (trz + wc * slz0) : (trz - w_my * lbz0)) : trz
    # Phase 2: DF64-residual / Float32-Jacobian polish (1-2 steps to 1e-12/1e-14 accuracy).
    done = !(valid & ok_r); ok_s = false
    tol_d = dsq_my * tol
    it = Int32(0)
    while it <= maxiter
        CUDA.vote_any_sync(0xffffffff, !done) || break
        xcx, xcy, xcz = RWC.shfl_ff3(xnx, xny, xnz, L0)
        dm_x = xcx - xnx; dm_y = xcy - xny; dm_z = xcz - xnz
        r2_m = RWC.ff_dot3(dm_x, dm_y, dm_z, dm_x, dm_y, dm_z)
        e_m = abs(r2_m - dsq_my)
        st_m = (Int32(isfinite(e_m)) << Int32(1)) | Int32(e_m <= tol_d)
        st_all = CUDA.shfl_sync(0xffffffff, st_m, uL1) & CUDA.shfl_sync(0xffffffff, st_m, uL2)
        fin_all = (st_all & Int32(2)) != Int32(0)
        conv_all = (st_all & Int32(1)) != Int32(0)
        if !done
            if !fin_all
                done = true; ok_s = false
            elseif conv_all
                done = true; ok_s = true
            elseif it == maxiter
                done = true; ok_s = false
            end
        end
        CUDA.vote_any_sync(0xffffffff, !done) || break
        rhs32 = Float32((dsq_my - r2_m) * 0.5f0)
        dmx = dm_x.hi; dmy = dm_y.hi; dmz = dm_z.hi
        rc1 = (sub == Int32(1) ? (wc_f + w_f) : wc_f) * fma(dmx, b1x, fma(dmy, b1y, dmz * b1z))
        rc2 = (sub == Int32(2) ? (wc_f + w_f) : wc_f) * fma(dmx, b2x, fma(dmy, b2y, dmz * b2z))
        m11 = CUDA.shfl_sync(0xffffffff, rc1, uL1); m12 = CUDA.shfl_sync(0xffffffff, rc2, uL1)
        m21 = CUDA.shfl_sync(0xffffffff, rc1, uL2); m22 = CUDA.shfl_sync(0xffffffff, rc2, uL2)
        rs1 = CUDA.shfl_sync(0xffffffff, rhs32, uL1); rs2 = CUDA.shfl_sync(0xffffffff, rhs32, uL2)
        lam1, lam2, ok2 = CC._solve2(m11, m12, m21, m22, rs1, rs2)
        lam_my = RWC.FloatFloat(sub == Int32(1) ? lam1 : lam2)
        lbx = lam_my * bx; lby = lam_my * by; lbz = lam_my * bz
        slx = RWC.shfl_ff(lbx, L1) + RWC.shfl_ff(lbx, L2)
        sly = RWC.shfl_ff(lby, L1) + RWC.shfl_ff(lby, L2)
        slz = RWC.shfl_ff(lbz, L1) + RWC.shfl_ff(lbz, L2)
        if !done
            if !ok2
                done = true; ok_s = false
            elseif sub == Int32(0)
                xnx = xnx + wc * slx; xny = xny + wc * sly; xnz = xnz + wc * slz
            else
                xnx = xnx - w_my * lbx; xny = xny - w_my * lby; xnz = xnz - w_my * lbz
            end
        end
        it += Int32(1)
    end
    return xnx, xny, xnz, ok_s
end

@inline function _cc_warp_shake3_df64(trx::RWC.FloatFloat, try_::RWC.FloatFloat, trz::RWC.FloatFloat,
                                      bx::RWC.FloatFloat, by::RWC.FloatFloat, bz::RWC.FloatFloat,
                                      wc::RWC.FloatFloat, w_my::RWC.FloatFloat, dsq_my::RWC.FloatFloat,
                                      tol::Float32, maxiter::Int32, valid::Bool, ok_r::Bool,
                                      sub::Int32, L0::Int32, L1::Int32, L2::Int32, L3::Int32)
    uL0 = L0 % UInt32; uL1 = L1 % UInt32; uL2 = L2 % UInt32; uL3 = L3 % UInt32
    bx_f = bx.hi; by_f = by.hi; bz_f = bz.hi; wc_f = wc.hi; w_f = w_my.hi; dsq_f = dsq_my.hi
    b1x = CUDA.shfl_sync(0xffffffff, bx_f, uL1); b1y = CUDA.shfl_sync(0xffffffff, by_f, uL1); b1z = CUDA.shfl_sync(0xffffffff, bz_f, uL1)
    b2x = CUDA.shfl_sync(0xffffffff, bx_f, uL2); b2y = CUDA.shfl_sync(0xffffffff, by_f, uL2); b2z = CUDA.shfl_sync(0xffffffff, bz_f, uL2)
    b3x = CUDA.shfl_sync(0xffffffff, bx_f, uL3); b3y = CUDA.shfl_sync(0xffffffff, by_f, uL3); b3z = CUDA.shfl_sync(0xffffffff, bz_f, uL3)
    # Phase 1: Pure Float32 Newton predictor to ~4e-6.
    xf = trx.hi; yf = try_.hi; zf = trz.hi
    lam_acc = 0.0f0
    done_p = !(valid & ok_r)
    tol_p = 4.0f-6 * dsq_f
    pred_iters = min(maxiter, Int32(6))
    it_p = Int32(0)
    while it_p < pred_iters
        CUDA.vote_any_sync(0xffffffff, !done_p) || break
        xcf = CUDA.shfl_sync(0xffffffff, xf, uL0); ycf = CUDA.shfl_sync(0xffffffff, yf, uL0); zcf = CUDA.shfl_sync(0xffffffff, zf, uL0)
        dmx = xcf - xf; dmy = ycf - yf; dmz = zcf - zf
        r2f = fma(dmx, dmx, fma(dmy, dmy, dmz * dmz))
        ef = abs(r2f - dsq_f)
        stm = (Int32(isfinite(ef)) << Int32(1)) | Int32(ef <= tol_p)
        sta = CUDA.shfl_sync(0xffffffff, stm, uL1) & CUDA.shfl_sync(0xffffffff, stm, uL2) & CUDA.shfl_sync(0xffffffff, stm, uL3)
        if !done_p && (((sta & Int32(2)) == Int32(0)) | ((sta & Int32(1)) != Int32(0)))
            done_p = true
        end
        CUDA.vote_any_sync(0xffffffff, !done_p) || break
        rhsf = 0.5f0 * (dsq_f - r2f)
        ms1 = (sub == Int32(1) ? (wc_f + w_f) : wc_f) * fma(dmx, b1x, fma(dmy, b1y, dmz * b1z))
        ms2 = (sub == Int32(2) ? (wc_f + w_f) : wc_f) * fma(dmx, b2x, fma(dmy, b2y, dmz * b2z))
        ms3 = (sub == Int32(3) ? (wc_f + w_f) : wc_f) * fma(dmx, b3x, fma(dmy, b3y, dmz * b3z))
        dl, ok3 = _cc_warp_solve3(ms1, ms2, ms3, rhsf, L1, L2, L3, sub)
        l1 = CUDA.shfl_sync(0xffffffff, dl, uL1); l2 = CUDA.shfl_sync(0xffffffff, dl, uL2); l3 = CUDA.shfl_sync(0xffffffff, dl, uL3)
        if !done_p
            if !ok3
                done_p = true
            else
                lam_acc += dl
                if sub == Int32(0)
                    xf = fma(wc_f, fma(l3, b3x, fma(l2, b2x, l1 * b1x)), xf)
                    yf = fma(wc_f, fma(l3, b3y, fma(l2, b2y, l1 * b1y)), yf)
                    zf = fma(wc_f, fma(l3, b3z, fma(l2, b2z, l1 * b1z)), zf)
                else
                    xf = fma(-(w_f * dl), bx_f, xf); yf = fma(-(w_f * dl), by_f, yf); zf = fma(-(w_f * dl), bz_f, zf)
                end
            end
        end
        it_p += Int32(1)
    end
    lbx0 = RWC.FloatFloat(lam_acc) * bx; lby0 = RWC.FloatFloat(lam_acc) * by; lbz0 = RWC.FloatFloat(lam_acc) * bz
    slx0 = RWC.ff_sum3(RWC.shfl_ff(lbx0, L1), RWC.shfl_ff(lbx0, L2), RWC.shfl_ff(lbx0, L3))
    sly0 = RWC.ff_sum3(RWC.shfl_ff(lby0, L1), RWC.shfl_ff(lby0, L2), RWC.shfl_ff(lby0, L3))
    slz0 = RWC.ff_sum3(RWC.shfl_ff(lbz0, L1), RWC.shfl_ff(lbz0, L2), RWC.shfl_ff(lbz0, L3))
    xnx = (valid & ok_r) ? (sub == Int32(0) ? (trx + wc * slx0) : (trx - w_my * lbx0)) : trx
    xny = (valid & ok_r) ? (sub == Int32(0) ? (try_ + wc * sly0) : (try_ - w_my * lby0)) : try_
    xnz = (valid & ok_r) ? (sub == Int32(0) ? (trz + wc * slz0) : (trz - w_my * lbz0)) : trz
    # Phase 2: DF64-residual / Float32-Jacobian polish (1-2 steps to 1e-12/1e-14 accuracy).
    done = !(valid & ok_r); ok_s = false
    tol_d = dsq_my * tol
    it = Int32(0)
    while it <= maxiter
        CUDA.vote_any_sync(0xffffffff, !done) || break
        xcx, xcy, xcz = RWC.shfl_ff3(xnx, xny, xnz, L0)
        dm_x = xcx - xnx; dm_y = xcy - xny; dm_z = xcz - xnz
        r2_m = RWC.ff_dot3(dm_x, dm_y, dm_z, dm_x, dm_y, dm_z)
        e_m = abs(r2_m - dsq_my)
        st_m = (Int32(isfinite(e_m)) << Int32(1)) | Int32(e_m <= tol_d)
        st_all = CUDA.shfl_sync(0xffffffff, st_m, uL1) & CUDA.shfl_sync(0xffffffff, st_m, uL2) & CUDA.shfl_sync(0xffffffff, st_m, uL3)
        fin_all = (st_all & Int32(2)) != Int32(0)
        conv_all = (st_all & Int32(1)) != Int32(0)
        if !done
            if !fin_all
                done = true; ok_s = false
            elseif conv_all
                done = true; ok_s = true
            elseif it == maxiter
                done = true; ok_s = false
            end
        end
        CUDA.vote_any_sync(0xffffffff, !done) || break
        rhs32 = Float32((dsq_my - r2_m) * 0.5f0)
        dmx = dm_x.hi; dmy = dm_y.hi; dmz = dm_z.hi
        ms1 = (sub == Int32(1) ? (wc_f + w_f) : wc_f) * fma(dmx, b1x, fma(dmy, b1y, dmz * b1z))
        ms2 = (sub == Int32(2) ? (wc_f + w_f) : wc_f) * fma(dmx, b2x, fma(dmy, b2y, dmz * b2z))
        ms3 = (sub == Int32(3) ? (wc_f + w_f) : wc_f) * fma(dmx, b3x, fma(dmy, b3y, dmz * b3z))
        dl, ok3 = _cc_warp_solve3(ms1, ms2, ms3, rhs32, L1, L2, L3, sub)
        lam_my = RWC.FloatFloat(dl)
        lbx = lam_my * bx; lby = lam_my * by; lbz = lam_my * bz
        slx = RWC.ff_sum3(RWC.shfl_ff(lbx, L1), RWC.shfl_ff(lbx, L2), RWC.shfl_ff(lbx, L3))
        sly = RWC.ff_sum3(RWC.shfl_ff(lby, L1), RWC.shfl_ff(lby, L2), RWC.shfl_ff(lby, L3))
        slz = RWC.ff_sum3(RWC.shfl_ff(lbz, L1), RWC.shfl_ff(lbz, L2), RWC.shfl_ff(lbz, L3))
        if !done
            if !ok3
                done = true; ok_s = false
            elseif sub == Int32(0)
                xnx = xnx + wc * slx; xny = xny + wc * sly; xnz = xnz + wc * slz
            else
                xnx = xnx - w_my * lbx; xny = xny - w_my * lby; xnz = xnz - w_my * lbz
            end
        end
        it += Int32(1)
    end
    return xnx, xny, xnz, ok_s
end

@inline function _cc_warp_store_atom_df64!(rx, ry, rz, vx, vy, vz, unwrap, ref0, pref0, posq_cfg,
                                           Lx::Float32, Ly::Float32, Lz::Float32,
                                           iLx::Float32, iLy::Float32, iLz::Float32,
                                           tb2::Float32, tp2::Float32, j::Int32, s0_j,
                                           ocx::Float32, ocy::Float32, ocz::Float32,
                                           xnx::RWC.FloatFloat, xny::RWC.FloatFloat, xnz::RWC.FloatFloat,
                                           trx::RWC.FloatFloat, try_::RWC.FloatFloat, trz::RWC.FloatFloat,
                                           v2x::Float32, v2y::Float32, v2z::Float32, inv_dt_ff::RWC.FloatFloat,
                                           rb::Float32, rp::Float32, bad::Bool,
                                           ::Val{UNWRAP}, ::Val{FIXED}, ::Val{PACK_POSQ}, ::Val{CHARGED}) where {UNWRAP,FIXED,PACK_POSQ,CHARGED}
    dx = xnx - trx; dy = xny - try_; dz = xnz - trz
    p1 = CC._mic_inv(Float32(RWC.FloatFloat(ocx) + xnx), Lx, iLx)
    p2 = CC._mic_inv(Float32(RWC.FloatFloat(ocy) + xny), Ly, iLy)
    p3 = CC._mic_inv(Float32(RWC.FloatFloat(ocz) + xnz), Lz, iLz)
    @inbounds begin
        rx[j] = p1; ry[j] = p2; rz[j] = p3
        vx[j] = Float32(RWC.FloatFloat(v2x) + dx * inv_dt_ff)
        vy[j] = Float32(RWC.FloatFloat(v2y) + dy * inv_dt_ff)
        vz[j] = Float32(RWC.FloatFloat(v2z) + dz * inv_dt_ff)
        _rw_pack_posq_s0!(posq_cfg, j, s0_j, p1, p2, p3, Lx, Ly, Lz, iLx, iLy, iLz, Val(PACK_POSQ), Val(CHARGED))
        if UNWRAP
            TU = eltype(unwrap[1])
            unwrap[1][j] += TU(dx); unwrap[2][j] += TU(dy); unwrap[3][j] += TU(dz)
        end
        if FIXED
            bad |= !(isfinite(p1) & isfinite(p2) & isfinite(p3))
        else
            rx0, ry0, rz0 = ref0; px0, py0, pz0 = pref0
            d1 = ClusterPairs._mic(p1 - rx0[j], Lx); d2 = ClusterPairs._mic(p2 - ry0[j], Ly); d3 = ClusterPairs._mic(p3 - rz0[j], Lz)
            rt = ClusterPairs._ratio(d1 * d1 + d2 * d2 + d3 * d3, tb2); rb = max(rb, isfinite(rt) ? Float32(rt) : Inf32)
            d1 = ClusterPairs._mic(p1 - px0[j], Lx); d2 = ClusterPairs._mic(p2 - py0[j], Ly); d3 = ClusterPairs._mic(p3 - pz0[j], Lz)
            rp = max(rp, Float32(ClusterPairs._ratio(d1 * d1 + d2 * d2 + d3 * d3, tp2)))
        end
    end
    return rb, rp, bad
end

# Standalone warp-cooperative RATTLE kernel for k ∈ {1, 2, 3} star clusters
# (`constraint_mode = :df64`). Uses the exact same `_rw_mic_ff` and
# `_cc_warp_rattle1_df64` / `_cc_warp_rattle{2,3}_invg` arithmetic as
# `_cc_baoab_warp_body!` so single-step and fused inter-step BAOAB trajectories
# match bit-for-bit (0 ULP), while avoiding FP64 stall on consumer GPUs.
function _cc_rattle_warp_df64_kernel!(topo, invm, refs, status, r, v, geom, lcfg,
                                      counts_w::NTuple{9,Int32},
                                      ::Val{SAVE_REF}, ::Val{LATCH}) where {SAVE_REF,LATCH}
    c_idx = CUDA.Const(topo[1]); h1 = CUDA.Const(topo[2]); h2 = CUDA.Const(topo[3]); h3 = CUDA.Const(topo[4])
    inv_mc = invm[1]; inv_mh1 = invm[2]; inv_mh2 = invm[3]; inv_mh3 = invm[4]
    ref_x, ref_y, ref_z = refs
    rx, ry, rz = r; vx, vy, vz = v
    s1, n1, s2, n2, s3, n3, w1, w2, w3 = counts_w
    sbox = CuStaticSharedArray(Float32, 6)
    tid = threadIdx().x - Int32(1)
    _rw_load_sbox_f32!(sbox, geom, tid)
    @inbounds begin
        Lx = sbox[1]; Ly = sbox[2]; Lz = sbox[3]; iLx = sbox[4]; iLy = sbox[5]; iLz = sbox[6]
    end
    lane = tid & Int32(31)
    warp_global = ((blockIdx().x - Int32(1)) * blockDim().x + tid) >> Int32(5)
    z = RWC.FloatFloat(0.0f0, 0.0f0)
    one_ff = RWC.FloatFloat(1.0f0, 0.0f0)
    if warp_global < w1
        @inbounds begin
            g = lane >> Int32(1); sub = lane & Int32(1)
            L0 = (g << Int32(1)) + Int32(1); L1 = L0 + Int32(1)
            idx = warp_global * Int32(16) + g; valid = idx < n1
            i = valid ? (s1 + idx) : Int32(1)
            j = Int32(1); w_hi = 1.0f0; w_lo = 0.0f0
            rx_j = 0.0f0; ry_j = 0.0f0; rz_j = 0.0f0; vx_j = 0.0f0; vy_j = 0.0f0; vz_j = 0.0f0
            if valid
                if sub == Int32(0)
                    j = c_idx[i]; wt = inv_mc[i]; w_hi = wt.hi; w_lo = wt.lo
                else
                    j = h1[i]; wt = inv_mh1[i]; w_hi = wt.hi; w_lo = wt.lo
                end
                rx_j = rx[j]; ry_j = ry[j]; rz_j = rz[j]; vx_j = vx[j]; vy_j = vy[j]; vz_j = vz[j]
                if SAVE_REF
                    col = sub + Int32(1)
                    ref_x[i, col] = Float64(rx_j); ref_y[i, col] = Float64(ry_j); ref_z[i, col] = Float64(rz_j)
                end
            end
            w_my = RWC.FloatFloat(w_hi, w_lo)
            uL0 = L0 % UInt32
            ocx = CUDA.shfl_sync(0xffffffff, rx_j, uL0); ocy = CUDA.shfl_sync(0xffffffff, ry_j, uL0); ocz = CUDA.shfl_sync(0xffffffff, rz_j, uL0)
            wc = RWC.shfl_ff(w_my, L0)
            bx = sub == Int32(0) ? z : -_rw_mic_ff(rx_j, ocx, Lx, iLx)
            by = sub == Int32(0) ? z : -_rw_mic_ff(ry_j, ocy, Ly, iLy)
            bz = sub == Int32(0) ? z : -_rw_mic_ff(rz_j, ocz, Lz, iLz)
            b2_my = RWC.ff_dot3(bx, by, bz, bx, by, bz)
            denom = (wc + w_my) * b2_my
            ok1 = isfinite(denom) & (denom > 0.0f0)
            ux, uy, uz, ok_r = _cc_warp_rattle1_df64(vx_j, vy_j, vz_j, bx, by, bz, wc, w_my, denom, ok1, sub, L0, L1)
            if valid
                if sub == Int32(0)
                    status[i] = ok_r ? Int32(0) : Int32(2)
                    (!ok_r && LATCH) && CC._cc_latch!(lcfg)
                end
                if ok_r
                    vx[j] = ux; vy[j] = uy; vz[j] = uz
                end
            end
        end
    elseif warp_global < w1 + w2
        @inbounds begin
            active = lane < Int32(30)
            g = active ? ((lane * Int32(11)) >> Int32(5)) : Int32(0)
            sub = active ? (lane - Int32(3) * g) : Int32(0)
            L0 = active ? (Int32(3) * g + Int32(1)) : Int32(1)
            L1 = L0 + Int32(1); L2 = L0 + Int32(2)
            idx = (warp_global - w1) * Int32(10) + g; valid = active & (idx < n2)
            i = valid ? (s2 + idx) : Int32(1)
            j = Int32(1); w_hi = 1.0f0; w_lo = 0.0f0
            rx_j = 0.0f0; ry_j = 0.0f0; rz_j = 0.0f0; vx_j = 0.0f0; vy_j = 0.0f0; vz_j = 0.0f0
            if valid
                if sub == Int32(0)
                    j = c_idx[i]; wt = inv_mc[i]; w_hi = wt.hi; w_lo = wt.lo
                elseif sub == Int32(1)
                    j = h1[i]; wt = inv_mh1[i]; w_hi = wt.hi; w_lo = wt.lo
                else
                    j = h2[i]; wt = inv_mh2[i]; w_hi = wt.hi; w_lo = wt.lo
                end
                rx_j = rx[j]; ry_j = ry[j]; rz_j = rz[j]; vx_j = vx[j]; vy_j = vy[j]; vz_j = vz[j]
                if SAVE_REF
                    col = sub + Int32(1)
                    ref_x[i, col] = Float64(rx_j); ref_y[i, col] = Float64(ry_j); ref_z[i, col] = Float64(rz_j)
                end
            end
            w_my = RWC.FloatFloat(w_hi, w_lo)
            uL0 = L0 % UInt32; uL1 = L1 % UInt32; uL2 = L2 % UInt32
            ocx = CUDA.shfl_sync(0xffffffff, rx_j, uL0); ocy = CUDA.shfl_sync(0xffffffff, ry_j, uL0); ocz = CUDA.shfl_sync(0xffffffff, rz_j, uL0)
            wc = RWC.shfl_ff(w_my, L0)
            ohx = sub == Int32(0) ? z : _rw_mic_ff(rx_j, ocx, Lx, iLx)
            ohy = sub == Int32(0) ? z : _rw_mic_ff(ry_j, ocy, Ly, iLy)
            ohz = sub == Int32(0) ? z : _rw_mic_ff(rz_j, ocz, Lz, iLz)
            bx = -ohx; by = -ohy; bz = -ohz
            bx_f = bx.hi; by_f = by.hi; bz_f = bz.hi; wc_f = wc.hi; w_f = w_my.hi
            b2_my = fma(bx_f, bx_f, fma(by_f, by_f, bz_f * bz_f))
            b1x = CUDA.shfl_sync(0xffffffff, bx_f, uL1); b1y = CUDA.shfl_sync(0xffffffff, by_f, uL1); b1z = CUDA.shfl_sync(0xffffffff, bz_f, uL1)
            b2x = CUDA.shfl_sync(0xffffffff, bx_f, uL2); b2y = CUDA.shfl_sync(0xffffffff, by_f, uL2); b2z = CUDA.shfl_sync(0xffffffff, bz_f, uL2)
            a11 = (wc_f + CUDA.shfl_sync(0xffffffff, w_f, uL1)) * CUDA.shfl_sync(0xffffffff, b2_my, uL1)
            a22 = (wc_f + CUDA.shfl_sync(0xffffffff, w_f, uL2)) * CUDA.shfl_sync(0xffffffff, b2_my, uL2)
            a12 = wc_f * fma(b1x, b2x, fma(b1y, b2y, b1z * b2z))
            g11, g12, g22, ok_g = _cc_f32_inv_gram2(a11, a12, a22)
            ux, uy, uz, ok_r = _cc_warp_rattle2_invg(vx_j, vy_j, vz_j, bx_f, by_f, bz_f, b1x, b1y, b1z, b2x, b2y, b2z, wc_f, w_f, g11, g12, g22, ok_g, sub, L0, L1, L2)
            if valid
                if sub == Int32(0)
                    status[i] = ok_r ? Int32(0) : Int32(2)
                    (!ok_r && LATCH) && CC._cc_latch!(lcfg)
                end
                if ok_r
                    vx[j] = ux; vy[j] = uy; vz[j] = uz
                end
            end
        end
    elseif warp_global < w1 + w2 + w3
        @inbounds begin
            g = lane >> Int32(2); sub = lane & Int32(3)
            L0 = (g << Int32(2)) + Int32(1); L1 = L0 + Int32(1); L2 = L0 + Int32(2); L3 = L0 + Int32(3)
            idx = (warp_global - w1 - w2) * Int32(8) + g; valid = idx < n3
            i = valid ? (s3 + idx) : Int32(1)
            j = Int32(1); w_hi = 1.0f0; w_lo = 0.0f0
            rx_j = 0.0f0; ry_j = 0.0f0; rz_j = 0.0f0; vx_j = 0.0f0; vy_j = 0.0f0; vz_j = 0.0f0
            if valid
                if sub == Int32(0)
                    j = c_idx[i]; wt = inv_mc[i]; w_hi = wt.hi; w_lo = wt.lo
                elseif sub == Int32(1)
                    j = h1[i]; wt = inv_mh1[i]; w_hi = wt.hi; w_lo = wt.lo
                elseif sub == Int32(2)
                    j = h2[i]; wt = inv_mh2[i]; w_hi = wt.hi; w_lo = wt.lo
                else
                    j = h3[i]; wt = inv_mh3[i]; w_hi = wt.hi; w_lo = wt.lo
                end
                rx_j = rx[j]; ry_j = ry[j]; rz_j = rz[j]; vx_j = vx[j]; vy_j = vy[j]; vz_j = vz[j]
                if SAVE_REF
                    col = sub + Int32(1)
                    ref_x[i, col] = Float64(rx_j); ref_y[i, col] = Float64(ry_j); ref_z[i, col] = Float64(rz_j)
                end
            end
            w_my = RWC.FloatFloat(w_hi, w_lo)
            uL0 = L0 % UInt32; uL1 = L1 % UInt32; uL2 = L2 % UInt32; uL3 = L3 % UInt32
            ocx = CUDA.shfl_sync(0xffffffff, rx_j, uL0); ocy = CUDA.shfl_sync(0xffffffff, ry_j, uL0); ocz = CUDA.shfl_sync(0xffffffff, rz_j, uL0)
            wc = RWC.shfl_ff(w_my, L0)
            ohx = sub == Int32(0) ? z : _rw_mic_ff(rx_j, ocx, Lx, iLx)
            ohy = sub == Int32(0) ? z : _rw_mic_ff(ry_j, ocy, Ly, iLy)
            ohz = sub == Int32(0) ? z : _rw_mic_ff(rz_j, ocz, Lz, iLz)
            bx = -ohx; by = -ohy; bz = -ohz
            bx_f = bx.hi; by_f = by.hi; bz_f = bz.hi; wc_f = wc.hi; w_f = w_my.hi
            b1x = CUDA.shfl_sync(0xffffffff, bx_f, uL1); b1y = CUDA.shfl_sync(0xffffffff, by_f, uL1); b1z = CUDA.shfl_sync(0xffffffff, bz_f, uL1)
            b2x = CUDA.shfl_sync(0xffffffff, bx_f, uL2); b2y = CUDA.shfl_sync(0xffffffff, by_f, uL2); b2z = CUDA.shfl_sync(0xffffffff, bz_f, uL2)
            b3x = CUDA.shfl_sync(0xffffffff, bx_f, uL3); b3y = CUDA.shfl_sync(0xffffffff, by_f, uL3); b3z = CUDA.shfl_sync(0xffffffff, bz_f, uL3)
            mr1 = (sub == Int32(1) ? (wc_f + w_f) : wc_f) * fma(bx_f, b1x, fma(by_f, b1y, bz_f * b1z))
            mr2 = (sub == Int32(2) ? (wc_f + w_f) : wc_f) * fma(bx_f, b2x, fma(by_f, b2y, bz_f * b2z))
            mr3 = (sub == Int32(3) ? (wc_f + w_f) : wc_f) * fma(bx_f, b3x, fma(by_f, b3y, bz_f * b3z))
            inv1, inv2, inv3, ok_g = _cc_warp_inv_gram3_f32(mr1, mr2, mr3, L1, L2, L3, sub)
            ux, uy, uz, ok_r = _cc_warp_rattle3_invg(vx_j, vy_j, vz_j, bx_f, by_f, bz_f, b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z, wc_f, w_f, inv1, inv2, inv3, ok_g, sub, L0, L1, L2, L3)
            if valid
                if sub == Int32(0)
                    status[i] = ok_r ? Int32(0) : Int32(2)
                    (!ok_r && LATCH) && CC._cc_latch!(lcfg)
                end
                if ok_r
                    vx[j] = ux; vy[j] = uy; vz[j] = uz
                end
            end
        end
    end
    return nothing
end
