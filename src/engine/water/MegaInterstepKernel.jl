# Included in ParticleDynamics.DeviceEngine (from WaterLaunchers.jl).
# Unified warp-partitioned Mega-Interstep BAOAB star-cluster & main kernel.

@inline function _mega_baoab_star_warp!(
    state, cc_pack, r, v, f_ro, unwrap, sbox, step::UInt64,
    ctrl, lcfg, list_pack, k_deg::Int32, s_off::Int32, n_deg::Int32, local_warp::Int32, lane::Int32,
    ::Val{UNWRAP}, ::Val{FIXED}, ::Val{PACK_POSQ}, ::Val{CHARGED}, ::Val{DF64}
) where {UNWRAP,FIXED,PACK_POSQ,CHARGED,DF64}
    T = eltype(r[1]); MIXED = (T === Float64)
    rx, ry, rz = r; vx, vy, vz = v
    topo, dsqs, invm, status, _, _ = cc_pack
    c_idx, h1, h2, h3, h4, _ = topo
    d1_sq, d2_sq, d3_sq, d4_sq = dsqs
    inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = invm
    tol, maxiter, dtT, dt_df, h_df, inv_dt_df, inv_dt32 = ctrl
    noise_c = CUDA.Const(lcfg[1]); c_arr_c = CUDA.Const(lcfg[2]); rr_arr_c = CUDA.Const(lcfg[3])
    tags = lcfg[4]; seed = lcfg[5]
    _, ref0, pref0, posq_cfg, tb2, tp2 = list_pack
    rb = 0.0f0; rp = 0.0f0; bad = false
    @inbounds begin
        Lx = sbox[1]; Ly = sbox[2]; Lz = sbox[3]; iLx = sbox[4]; iLy = sbox[5]; iLz = sbox[6]
        if k_deg == Int32(1)
            active = true; s_in_w = lane >> Int32(1); sub = lane & Int32(1); L0 = (s_in_w << Int32(1)) + Int32(1)
            i = s_off + local_warp * Int32(16) + s_in_w
        elseif k_deg == Int32(2)
            active = lane < Int32(30); s_in_w = active ? ((lane * Int32(11)) >> Int32(5)) : Int32(0)
            sub = active ? (lane - Int32(3) * s_in_w) : Int32(0); L0 = Int32(3) * s_in_w + Int32(1)
            i = s_off + local_warp * Int32(10) + s_in_w
        elseif k_deg == Int32(3)
            active = true; s_in_w = lane >> Int32(2); sub = lane & Int32(3); L0 = (s_in_w << Int32(2)) + Int32(1)
            i = s_off + local_warp * Int32(8) + s_in_w
        else
            active = lane < Int32(30); s_in_w = active ? ((lane * Int32(13)) >> Int32(6)) : Int32(0)
            sub = active ? (lane - Int32(5) * s_in_w) : Int32(0); L0 = Int32(5) * s_in_w + Int32(1)
            i = s_off + local_warp * Int32(6) + s_in_w
        end
        valid = active & (i < s_off + n_deg)
        L1 = L0 + Int32(1); L2 = L0 + Int32(2); L3 = L0 + Int32(3); L4 = L0 + Int32(4)
        uL0 = L0 % UInt32; uL1 = L1 % UInt32; uL2 = L2 % UInt32; uL3 = L3 % UInt32; uL4 = L4 % UInt32
        j = Int32(1); s0_j = _rw_init_slot(f_ro)
        rx_j = zero(T); ry_j = zero(T); rz_j = zero(T)
        vx_j = zero(T); vy_j = zero(T); vz_j = zero(T)
        fx_j = 0.0f0; fy_j = 0.0f0; fz_j = 0.0f0
        VT = DF64 ? RWC.FloatFloat : Float32
        zV = DF64 ? RWC.FloatFloat(0.0f0, 0.0f0) : 0.0f0
        w_hi = 0.0f0; w_lo = 0.0f0; dsq_hi = 0.0f0; dsq_lo = 0.0f0
        if valid
            if sub == Int32(0)
                j = c_idx[i]; w_hi, w_lo = _load_ff_pair(inv_mc, i)
            elseif sub == Int32(1)
                j = h1[i]; w_hi, w_lo = _load_ff_pair(inv_mh1, i); dsq_hi, dsq_lo = _load_ff_pair(d1_sq, i)
            elseif sub == Int32(2)
                j = h2[i]; w_hi, w_lo = _load_ff_pair(inv_mh2, i); dsq_hi, dsq_lo = _load_ff_pair(d2_sq, i)
            elseif sub == Int32(3)
                j = h3[i]; w_hi, w_lo = _load_ff_pair(inv_mh3, i); dsq_hi, dsq_lo = _load_ff_pair(d3_sq, i)
            else
                j = h4[i]; w_hi, w_lo = _load_ff_pair(inv_mh4, i); dsq_hi, dsq_lo = _load_ff_pair(d4_sq, i)
            end
            rx_j = rx[j]; ry_j = ry[j]; rz_j = rz[j]
            vx_j = vx[j]; vy_j = vy[j]; vz_j = vz[j]
            fx_j, fy_j, fz_j, s0_j = _rw_load_force_slot!(Float32, f_ro, j, Val(false))
        end
        w_my = DF64 ? RWC.FloatFloat(w_hi, w_lo) : w_hi
        dsq_my = DF64 ? RWC.FloatFloat(dsq_hi, dsq_lo) : dsq_hi
        ocx = MIXED ? RWC.shfl_f64(rx_j, L0) : CUDA.shfl_sync(0xffffffff, Float32(rx_j), uL0)
        ocy = MIXED ? RWC.shfl_f64(ry_j, L0) : CUDA.shfl_sync(0xffffffff, Float32(ry_j), uL0)
        ocz = MIXED ? RWC.shfl_f64(rz_j, L0) : CUDA.shfl_sync(0xffffffff, Float32(rz_j), uL0)
        oldx = MIXED ? _rw_local_old_mixed(rx_j, ocx, Lx, iLx, sub) : _rw_local_old(Float32(rx_j), Float32(ocx), Float32(Lx), Float32(iLx), sub, Val(DF64))
        oldy = MIXED ? _rw_local_old_mixed(ry_j, ocy, Ly, iLy, sub) : _rw_local_old(Float32(ry_j), Float32(ocy), Float32(Ly), Float32(iLy), sub, Val(DF64))
        oldz = MIXED ? _rw_local_old_mixed(rz_j, ocz, Lz, iLz, sub) : _rw_local_old(Float32(rz_j), Float32(ocz), Float32(Lz), Float32(iLz), sub, Val(DF64))
        bx = -oldx; by = -oldy; bz = -oldz
        wc = DF64 ? RWC.shfl_ff(w_my, L0) : CUDA.shfl_sync(0xffffffff, Float32(w_my), uL0)
        id = valid ? _noise_id(tags, j) : Int32(1)
        xi = philox_normals(Float32, Val(3), seed, step, id, UInt32(0))
        v0x = DF64 ? RWC.FloatFloat(vx_j) : Float32(vx_j)
        v0y = DF64 ? RWC.FloatFloat(vy_j) : Float32(vy_j)
        v0z = DF64 ? RWC.FloatFloat(vz_j) : Float32(vz_j)
        dw = DF64 ? (dt_df * w_my) : (Float32(dtT) * Float32(w_my))
        v1x0 = DF64 ? (v0x + dw * fx_j) : fma(dw, fx_j, v0x)
        v1y0 = DF64 ? (v0y + dw * fy_j) : fma(dw, fy_j, v0y)
        v1z0 = DF64 ? (v0z + dw * fz_j) : fma(dw, fz_j, v0z)
        c_v = DF64 ? (valid ? RWC.FloatFloat(Float64(c_arr_c[j])) : RWC.FloatFloat(1.0f0, 0.0f0)) : (valid ? Float32(c_arr_c[j]) : 1.0f0)
        rs_v = DF64 ? (valid ? RWC.FloatFloat(Float64(rr_arr_c[j])) * RWC.FloatFloat(Float64(noise_c[j])) : zV) : (valid ? Float32(rr_arr_c[j]) * Float32(noise_c[j]) : 0.0f0)
        b1x = DF64 ? RWC.shfl_ff(bx, L1) : CUDA.shfl_sync(0xffffffff, Float32(bx), uL1)
        b1y = DF64 ? RWC.shfl_ff(by, L1) : CUDA.shfl_sync(0xffffffff, Float32(by), uL1)
        b1z = DF64 ? RWC.shfl_ff(bz, L1) : CUDA.shfl_sync(0xffffffff, Float32(bz), uL1)
        tol_d = tol * (DF64 ? dsq_my.hi : Float32(dsq_my))
        ok_r = true; ok_s = false
        v1x = v1x0; v1y = v1y0; v1z = v1z0
        v2x = v1x0; v2y = v1y0; v2z = v1z0
        trx = oldx; try_ = oldy; trz = oldz
        xnx = oldx; xny = oldy; xnz = oldz
        if k_deg == Int32(1)
            if DF64
                b1n = bx * bx + by * by + bz * bz
                denom = (wc + w_my) * b1n
                ok1 = isfinite(denom.hi) & (denom.hi > 1.0f-30)
                inv_d = ok1 ? inv(denom) : zV
                v1x, v1y, v1z, okr1 = _cc_warp_rattle1_mixed_df64(v1x0, v1y0, v1z0, bx, by, bz, wc, w_my, inv_d, ok1, sub, L0, L1)
                v2x, v2y, v2z, okr2 = _cc_warp_rattle1_mixed_df64(c_v*v1x + rs_v*xi[1], c_v*v1y + rs_v*xi[2], c_v*v1z + rs_v*xi[3],
                    bx, by, bz, wc, w_my, inv_d, ok1, sub, L0, L1)
                ok_r = okr1 & okr2
                trx = oldx + h_df * (v1x + v2x); try_ = oldy + h_df * (v1y + v2y); trz = oldz + h_df * (v1z + v2z)
                xnx = trx; xny = try_; xnz = trz
                done = !valid; it = Int32(0)
                while true
                    xcx = RWC.shfl_ff(xnx, L0); xcy = RWC.shfl_ff(xny, L0); xcz = RWC.shfl_ff(xnz, L0)
                    dmx = xcx - xnx; dmy = xcy - xny; dmz = xcz - xnz
                    r2m = dmx*dmx + dmy*dmy + dmz*dmz; err = abs((r2m - dsq_my).hi)
                    st = (Int32(isfinite(err)) << Int32(1)) | Int32(err <= tol_d)
                    st1 = CUDA.shfl_sync(0xffffffff, st, uL1)
                    if !done
                        if (st1 & Int32(2)) == Int32(0); done = true; ok_s = false
                        elseif (st1 & Int32(1)) != Int32(0); done = true; ok_s = true
                        elseif it == maxiter; done = true; ok_s = false; end
                    end
                    CUDA.vote_any_sync(0xffffffff, !done) || break
                    d_j = (wc + w_my) * (dmx*bx + dmy*by + dmz*bz)
                    okj = isfinite(d_j.hi) & (abs(d_j.hi) > 1.0f-30)
                    lam = okj ? (RWC.FloatFloat(0.5f0, 0.0f0) * (dsq_my - r2m) / d_j) : zV
                    ok1s = CUDA.shfl_sync(0xffffffff, Int32(okj & isfinite(lam.hi)), uL1) != Int32(0)
                    l1c = RWC.shfl_ff(lam, L1)
                    if !done
                        if !ok1s; done = true; ok_s = false
                        elseif sub == Int32(0); wcl = wc * l1c; xnx = xnx + wcl*b1x; xny = xny + wcl*b1y; xnz = xnz + wcl*b1z
                        else; wl = w_my * lam; xnx = xnx - wl*bx; xny = xny - wl*by; xnz = xnz - wl*bz; end
                    end
                    it += Int32(1)
                end
            else
                denom = (wc + w_my) * fma(bx, bx, fma(by, by, bz * bz))
                ok1 = isfinite(denom) & (denom > 1.0f-30)
                v1x, v1y, v1z, okr1 = _cc_warp_rattle1(v1x0, v1y0, v1z0, bx, by, bz, b1x, b1y, b1z, wc, w_my, denom, ok1, sub, L0, L1)
                v2x, v2y, v2z, okr2 = _cc_warp_rattle1(fma(c_v, v1x, rs_v*xi[1]), fma(c_v, v1y, rs_v*xi[2]), fma(c_v, v1z, rs_v*xi[3]),
                    bx, by, bz, b1x, b1y, b1z, wc, w_my, denom, ok1, sub, L0, L1)
                ok_r = okr1 & okr2
                h32 = 0.5f0 * Float32(dtT)
                trx = fma(h32, v1x + v2x, oldx); try_ = fma(h32, v1y + v2y, oldy); trz = fma(h32, v1z + v2z, oldz)
                xnx = trx; xny = try_; xnz = trz
                done = !valid; it = Int32(0)
                while true
                    xcx = CUDA.shfl_sync(0xffffffff, xnx, uL0); xcy = CUDA.shfl_sync(0xffffffff, xny, uL0); xcz = CUDA.shfl_sync(0xffffffff, xnz, uL0)
                    dmx = xcx - xnx; dmy = xcy - xny; dmz = xcz - xnz
                    r2m = fma(dmx, dmx, fma(dmy, dmy, dmz * dmz)); err = abs(r2m - dsq_my)
                    st = (Int32(isfinite(err)) << Int32(1)) | Int32(err <= tol_d)
                    st1 = CUDA.shfl_sync(0xffffffff, st, uL1)
                    if !done
                        if (st1 & Int32(2)) == Int32(0); done = true; ok_s = false
                        elseif (st1 & Int32(1)) != Int32(0); done = true; ok_s = true
                        elseif it == maxiter; done = true; ok_s = false; end
                    end
                    CUDA.vote_any_sync(0xffffffff, !done) || break
                    d_j = (wc + w_my) * fma(dmx, bx, fma(dmy, by, dmz * bz))
                    okj = isfinite(d_j) & (abs(d_j) > 1.0f-30)
                    lam = okj ? (0.5f0 * (dsq_my - r2m) / d_j) : 0.0f0
                    ok1s = CUDA.shfl_sync(0xffffffff, Int32(okj & isfinite(lam)), uL1) != Int32(0)
                    l1c = CUDA.shfl_sync(0xffffffff, lam, uL1)
                    if !done
                        if !ok1s; done = true; ok_s = false
                        elseif sub == Int32(0); xnx = fma(wc*l1c, b1x, xnx); xny = fma(wc*l1c, b1y, xny); xnz = fma(wc*l1c, b1z, xnz)
                        else; xnx = fma(-(w_my*lam), bx, xnx); xny = fma(-(w_my*lam), by, xny); xnz = fma(-(w_my*lam), bz, xnz); end
                    end
                    it += Int32(1)
                end
            end
        elseif k_deg == Int32(2)
            b2x = DF64 ? RWC.shfl_ff(bx, L2) : CUDA.shfl_sync(0xffffffff, Float32(bx), uL2)
            b2y = DF64 ? RWC.shfl_ff(by, L2) : CUDA.shfl_sync(0xffffffff, Float32(by), uL2)
            b2z = DF64 ? RWC.shfl_ff(bz, L2) : CUDA.shfl_sync(0xffffffff, Float32(bz), uL2)
            w1 = DF64 ? RWC.shfl_ff(w_my, L1) : CUDA.shfl_sync(0xffffffff, Float32(w_my), uL1)
            w2 = DF64 ? RWC.shfl_ff(w_my, L2) : CUDA.shfl_sync(0xffffffff, Float32(w_my), uL2)
            if DF64
                a11 = (wc + w1) * (b1x*b1x + b1y*b1y + b1z*b1z)
                a12 = wc * (b1x*b2x + b1y*b2y + b1z*b2z)
                a22 = (wc + w2) * (b2x*b2x + b2y*b2y + b2z*b2z)
                g11, g12, g22, okg = _cc_ff_inv_gram2(a11, a12, a22)
                v1x, v1y, v1z, okr1 = _cc_warp_rattle2_invg_df64(v1x0, v1y0, v1z0, bx, by, bz, wc, w_my, g11, g12, g22, okg, sub, L0, L1, L2)
                v2x, v2y, v2z, okr2 = _cc_warp_rattle2_invg_df64(c_v*v1x + rs_v*xi[1], c_v*v1y + rs_v*xi[2], c_v*v1z + rs_v*xi[3],
                    bx, by, bz, wc, w_my, g11, g12, g22, okg, sub, L0, L1, L2)
                ok_r = okr1 & okr2
                trx = oldx + h_df * (v1x + v2x); try_ = oldy + h_df * (v1y + v2y); trz = oldz + h_df * (v1z + v2z)
                xnx = trx; xny = try_; xnz = trz
                done = !valid; it = Int32(0)
                while true
                    xcx = RWC.shfl_ff(xnx, L0); xcy = RWC.shfl_ff(xny, L0); xcz = RWC.shfl_ff(xnz, L0)
                    dmx = xcx - xnx; dmy = xcy - xny; dmz = xcz - xnz
                    r2m = dmx*dmx + dmy*dmy + dmz*dmz; err = abs((r2m - dsq_my).hi)
                    st = (Int32(isfinite(err)) << Int32(1)) | Int32(err <= tol_d)
                    sta = CUDA.shfl_sync(0xffffffff, st, uL1) & CUDA.shfl_sync(0xffffffff, st, uL2)
                    if !done
                        if (sta & Int32(2)) == Int32(0); done = true; ok_s = false
                        elseif (sta & Int32(1)) != Int32(0); done = true; ok_s = true
                        elseif it == maxiter; done = true; ok_s = false; end
                    end
                    CUDA.vote_any_sync(0xffffffff, !done) || break
                    rhsm = RWC.FloatFloat(0.5f0, 0.0f0) * (dsq_my - r2m)
                    j1 = (sub == Int32(1) ? (wc + w_my) : wc) * (dmx*b1x + dmy*b1y + dmz*b1z)
                    j2 = (sub == Int32(2) ? (wc + w_my) : wc) * (dmx*b2x + dmy*b2y + dmz*b2z)
                    l1, l2, ok2 = _cc_ff_solve2(RWC.shfl_ff(j1, L1), RWC.shfl_ff(j2, L1), RWC.shfl_ff(j1, L2), RWC.shfl_ff(j2, L2), RWC.shfl_ff(rhsm, L1), RWC.shfl_ff(rhsm, L2))
                    if !done
                        if !ok2; done = true; ok_s = false
                        elseif sub == Int32(0); xnx = xnx + wc*(l1*b1x + l2*b2x); xny = xny + wc*(l1*b1y + l2*b2y); xnz = xnz + wc*(l1*b1z + l2*b2z)
                        else; wl = w_my * (sub == Int32(1) ? l1 : l2); xnx = xnx - wl*bx; xny = xny - wl*by; xnz = xnz - wl*bz; end
                    end
                    it += Int32(1)
                end
            else
                a11 = (wc + w1) * fma(b1x, b1x, fma(b1y, b1y, b1z * b1z))
                a12 = wc * fma(b1x, b2x, fma(b1y, b2y, b1z * b2z))
                a22 = (wc + w2) * fma(b2x, b2x, fma(b2y, b2y, b2z * b2z))
                v1x, v1y, v1z, okr1 = _cc_warp_rattle2(v1x0, v1y0, v1z0, bx, by, bz, b1x, b1y, b1z, b2x, b2y, b2z, wc, w_my, a11, a12, a22, sub, L0, L1, L2)
                v2x, v2y, v2z, okr2 = _cc_warp_rattle2(fma(c_v, v1x, rs_v*xi[1]), fma(c_v, v1y, rs_v*xi[2]), fma(c_v, v1z, rs_v*xi[3]),
                    bx, by, bz, b1x, b1y, b1z, b2x, b2y, b2z, wc, w_my, a11, a12, a22, sub, L0, L1, L2)
                ok_r = okr1 & okr2
                h32 = 0.5f0 * Float32(dtT)
                trx = fma(h32, v1x + v2x, oldx); try_ = fma(h32, v1y + v2y, oldy); trz = fma(h32, v1z + v2z, oldz)
                xnx = trx; xny = try_; xnz = trz
                done = !valid; it = Int32(0)
                while true
                    xcx = CUDA.shfl_sync(0xffffffff, xnx, uL0); xcy = CUDA.shfl_sync(0xffffffff, xny, uL0); xcz = CUDA.shfl_sync(0xffffffff, xnz, uL0)
                    dmx = xcx - xnx; dmy = xcy - xny; dmz = xcz - xnz
                    r2m = fma(dmx, dmx, fma(dmy, dmy, dmz * dmz)); err = abs(r2m - dsq_my)
                    st = (Int32(isfinite(err)) << Int32(1)) | Int32(err <= tol_d)
                    sta = CUDA.shfl_sync(0xffffffff, st, uL1) & CUDA.shfl_sync(0xffffffff, st, uL2)
                    if !done
                        if (sta & Int32(2)) == Int32(0); done = true; ok_s = false
                        elseif (sta & Int32(1)) != Int32(0); done = true; ok_s = true
                        elseif it == maxiter; done = true; ok_s = false; end
                    end
                    CUDA.vote_any_sync(0xffffffff, !done) || break
                    rhsm = 0.5f0 * (dsq_my - r2m)
                    j1 = (sub == Int32(1) ? (wc + w_my) : wc) * fma(dmx, b1x, fma(dmy, b1y, dmz * b1z))
                    j2 = (sub == Int32(2) ? (wc + w_my) : wc) * fma(dmx, b2x, fma(dmy, b2y, dmz * b2z))
                    l1, l2, ok2 = CC._solve2(CUDA.shfl_sync(0xffffffff, j1, uL1), CUDA.shfl_sync(0xffffffff, j2, uL1),
                                             CUDA.shfl_sync(0xffffffff, j1, uL2), CUDA.shfl_sync(0xffffffff, j2, uL2),
                                             CUDA.shfl_sync(0xffffffff, rhsm, uL1), CUDA.shfl_sync(0xffffffff, rhsm, uL2))
                    if !done
                        if !ok2; done = true; ok_s = false
                        elseif sub == Int32(0); xnx = fma(wc, fma(l2, b2x, l1*b1x), xnx); xny = fma(wc, fma(l2, b2y, l1*b1y), xny); xnz = fma(wc, fma(l2, b2z, l1*b1z), xnz)
                        else; wl = w_my * (sub == Int32(1) ? l1 : l2); xnx = fma(-wl, bx, xnx); xny = fma(-wl, by, xny); xnz = fma(-wl, bz, xnz); end
                    end
                    it += Int32(1)
                end
            end
        elseif k_deg == Int32(3)
            b2x = DF64 ? RWC.shfl_ff(bx, L2) : CUDA.shfl_sync(0xffffffff, Float32(bx), uL2)
            b2y = DF64 ? RWC.shfl_ff(by, L2) : CUDA.shfl_sync(0xffffffff, Float32(by), uL2)
            b2z = DF64 ? RWC.shfl_ff(bz, L2) : CUDA.shfl_sync(0xffffffff, Float32(bz), uL2)
            b3x = DF64 ? RWC.shfl_ff(bx, L3) : CUDA.shfl_sync(0xffffffff, Float32(bx), uL3)
            b3y = DF64 ? RWC.shfl_ff(by, L3) : CUDA.shfl_sync(0xffffffff, Float32(by), uL3)
            b3z = DF64 ? RWC.shfl_ff(bz, L3) : CUDA.shfl_sync(0xffffffff, Float32(bz), uL3)
            if DF64
                mr1 = (sub == Int32(1) ? (wc + w_my) : wc) * (bx*b1x + by*b1y + bz*b1z)
                mr2 = (sub == Int32(2) ? (wc + w_my) : wc) * (bx*b2x + by*b2y + bz*b2z)
                mr3 = (sub == Int32(3) ? (wc + w_my) : wc) * (bx*b3x + by*b3y + bz*b3z)
                ig1, ig2, ig3, okg = _cc_warp_inv_gram3_df64(mr1, mr2, mr3, L1, L2, L3, sub)
                v1x, v1y, v1z, okr1 = _cc_warp_rattle3_invg_df64(v1x0, v1y0, v1z0, bx, by, bz, wc, w_my, ig1, ig2, ig3, okg, sub, L0, L1, L2, L3)
                v2x, v2y, v2z, okr2 = _cc_warp_rattle3_invg_df64(c_v*v1x + rs_v*xi[1], c_v*v1y + rs_v*xi[2], c_v*v1z + rs_v*xi[3],
                    bx, by, bz, wc, w_my, ig1, ig2, ig3, okg, sub, L0, L1, L2, L3)
                ok_r = okr1 & okr2
                trx = oldx + h_df * (v1x + v2x); try_ = oldy + h_df * (v1y + v2y); trz = oldz + h_df * (v1z + v2z)
                xnx = trx; xny = try_; xnz = trz
                done = !valid; it = Int32(0)
                while true
                    xcx = RWC.shfl_ff(xnx, L0); xcy = RWC.shfl_ff(xny, L0); xcz = RWC.shfl_ff(xnz, L0)
                    dmx = xcx - xnx; dmy = xcy - xny; dmz = xcz - xnz
                    r2m = dmx*dmx + dmy*dmy + dmz*dmz; err = abs((r2m - dsq_my).hi)
                    st = (Int32(isfinite(err)) << Int32(1)) | Int32(err <= tol_d)
                    sta = CUDA.shfl_sync(0xffffffff, st, uL1) & CUDA.shfl_sync(0xffffffff, st, uL2) & CUDA.shfl_sync(0xffffffff, st, uL3)
                    if !done
                        if (sta & Int32(2)) == Int32(0); done = true; ok_s = false
                        elseif (sta & Int32(1)) != Int32(0); done = true; ok_s = true
                        elseif it == maxiter; done = true; ok_s = false; end
                    end
                    CUDA.vote_any_sync(0xffffffff, !done) || break
                    rhsm = RWC.FloatFloat(0.5f0, 0.0f0) * (dsq_my - r2m)
                    ms1 = (sub == Int32(1) ? (wc + w_my) : wc) * (dmx*b1x + dmy*b1y + dmz*b1z)
                    ms2 = (sub == Int32(2) ? (wc + w_my) : wc) * (dmx*b2x + dmy*b2y + dmz*b2z)
                    ms3 = (sub == Int32(3) ? (wc + w_my) : wc) * (dmx*b3x + dmy*b3y + dmz*b3z)
                    lm, ok3 = _cc_warp_solve3_df64(ms1, ms2, ms3, rhsm, L1, L2, L3, sub)
                    l1c = RWC.shfl_ff(lm, L1); l2c = RWC.shfl_ff(lm, L2); l3c = RWC.shfl_ff(lm, L3)
                    if !done
                        if !ok3; done = true; ok_s = false
                        elseif sub == Int32(0); xnx = xnx + wc*(l1c*b1x + l2c*b2x + l3c*b3x); xny = xny + wc*(l1c*b1y + l2c*b2y + l3c*b3y); xnz = xnz + wc*(l1c*b1z + l2c*b2z + l3c*b3z)
                        else; wl = w_my * lm; xnx = xnx - wl*bx; xny = xny - wl*by; xnz = xnz - wl*bz; end
                    end
                    it += Int32(1)
                end
            else
                mr1 = (sub == Int32(1) ? (wc + w_my) : wc) * fma(bx, b1x, fma(by, b1y, bz * b1z))
                mr2 = (sub == Int32(2) ? (wc + w_my) : wc) * fma(bx, b2x, fma(by, b2y, bz * b2z))
                mr3 = (sub == Int32(3) ? (wc + w_my) : wc) * fma(bx, b3x, fma(by, b3y, bz * b3z))
                v1x, v1y, v1z, okr1 = _cc_warp_rattle3(v1x0, v1y0, v1z0, bx, by, bz, b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z, wc, w_my, mr1, mr2, mr3, sub, L0, L1, L2, L3)
                v2x, v2y, v2z, okr2 = _cc_warp_rattle3(fma(c_v, v1x, rs_v*xi[1]), fma(c_v, v1y, rs_v*xi[2]), fma(c_v, v1z, rs_v*xi[3]),
                    bx, by, bz, b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z, wc, w_my, mr1, mr2, mr3, sub, L0, L1, L2, L3)
                ok_r = okr1 & okr2
                h32 = 0.5f0 * Float32(dtT)
                trx = fma(h32, v1x + v2x, oldx); try_ = fma(h32, v1y + v2y, oldy); trz = fma(h32, v1z + v2z, oldz)
                xnx = trx; xny = try_; xnz = trz
                done = !valid; it = Int32(0)
                while true
                    xcx = CUDA.shfl_sync(0xffffffff, xnx, uL0); xcy = CUDA.shfl_sync(0xffffffff, xny, uL0); xcz = CUDA.shfl_sync(0xffffffff, xnz, uL0)
                    dmx = xcx - xnx; dmy = xcy - xny; dmz = xcz - xnz
                    r2m = fma(dmx, dmx, fma(dmy, dmy, dmz * dmz)); err = abs(r2m - dsq_my)
                    st = (Int32(isfinite(err)) << Int32(1)) | Int32(err <= tol_d)
                    sta = CUDA.shfl_sync(0xffffffff, st, uL1) & CUDA.shfl_sync(0xffffffff, st, uL2) & CUDA.shfl_sync(0xffffffff, st, uL3)
                    if !done
                        if (sta & Int32(2)) == Int32(0); done = true; ok_s = false
                        elseif (sta & Int32(1)) != Int32(0); done = true; ok_s = true
                        elseif it == maxiter; done = true; ok_s = false; end
                    end
                    CUDA.vote_any_sync(0xffffffff, !done) || break
                    rhsm = 0.5f0 * (dsq_my - r2m)
                    ms1 = (sub == Int32(1) ? (wc + w_my) : wc) * fma(dmx, b1x, fma(dmy, b1y, dmz * b1z))
                    ms2 = (sub == Int32(2) ? (wc + w_my) : wc) * fma(dmx, b2x, fma(dmy, b2y, dmz * b2z))
                    ms3 = (sub == Int32(3) ? (wc + w_my) : wc) * fma(dmx, b3x, fma(dmy, b3y, dmz * b3z))
                    lm, ok3 = _cc_warp_solve3(ms1, ms2, ms3, rhsm, L1, L2, L3, sub)
                    l1c = CUDA.shfl_sync(0xffffffff, lm, uL1); l2c = CUDA.shfl_sync(0xffffffff, lm, uL2); l3c = CUDA.shfl_sync(0xffffffff, lm, uL3)
                    if !done
                        if !ok3; done = true; ok_s = false
                        elseif sub == Int32(0); xnx = fma(wc, fma(l3c, b3x, fma(l2c, b2x, l1c*b1x)), xnx); xny = fma(wc, fma(l3c, b3y, fma(l2c, b2y, l1c*b1y)), xny); xnz = fma(wc, fma(l3c, b3z, fma(l2c, b2z, l1c*b1z)), xnz)
                        else; wl = w_my * lm; xnx = fma(-wl, bx, xnx); xny = fma(-wl, by, xny); xnz = fma(-wl, bz, xnz); end
                    end
                    it += Int32(1)
                end
            end
        else
            # k_deg == 4 (5 lanes/star, 6 stars/warp, lane < 30)
            b2x = DF64 ? RWC.shfl_ff(bx, L2) : CUDA.shfl_sync(0xffffffff, Float32(bx), uL2)
            b2y = DF64 ? RWC.shfl_ff(by, L2) : CUDA.shfl_sync(0xffffffff, Float32(by), uL2)
            b2z = DF64 ? RWC.shfl_ff(bz, L2) : CUDA.shfl_sync(0xffffffff, Float32(bz), uL2)
            b3x = DF64 ? RWC.shfl_ff(bx, L3) : CUDA.shfl_sync(0xffffffff, Float32(bx), uL3)
            b3y = DF64 ? RWC.shfl_ff(by, L3) : CUDA.shfl_sync(0xffffffff, Float32(by), uL3)
            b3z = DF64 ? RWC.shfl_ff(bz, L3) : CUDA.shfl_sync(0xffffffff, Float32(bz), uL3)
            b4x = DF64 ? RWC.shfl_ff(bx, L4) : CUDA.shfl_sync(0xffffffff, Float32(bx), uL4)
            b4y = DF64 ? RWC.shfl_ff(by, L4) : CUDA.shfl_sync(0xffffffff, Float32(by), uL4)
            b4z = DF64 ? RWC.shfl_ff(bz, L4) : CUDA.shfl_sync(0xffffffff, Float32(bz), uL4)
            if DF64
                mr1 = (sub == Int32(1) ? (wc + w_my) : wc) * (bx*b1x + by*b1y + bz*b1z)
                mr2 = (sub == Int32(2) ? (wc + w_my) : wc) * (bx*b2x + by*b2y + bz*b2z)
                mr3 = (sub == Int32(3) ? (wc + w_my) : wc) * (bx*b3x + by*b3y + bz*b3z)
                mr4 = (sub == Int32(4) ? (wc + w_my) : wc) * (bx*b4x + by*b4y + bz*b4z)
                v1x, v1y, v1z, okr1 = _mega_warp_rattle4_df64(v1x0, v1y0, v1z0, bx, by, bz, b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z, b4x, b4y, b4z, wc, w_my, mr1, mr2, mr3, mr4, sub, L0, L1, L2, L3, L4)
                v2x, v2y, v2z, okr2 = _mega_warp_rattle4_df64(c_v*v1x + rs_v*xi[1], c_v*v1y + rs_v*xi[2], c_v*v1z + rs_v*xi[3],
                    bx, by, bz, b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z, b4x, b4y, b4z, wc, w_my, mr1, mr2, mr3, mr4, sub, L0, L1, L2, L3, L4)
                ok_r = okr1 & okr2
                trx = oldx + h_df * (v1x + v2x); try_ = oldy + h_df * (v1y + v2y); trz = oldz + h_df * (v1z + v2z)
                xnx = trx; xny = try_; xnz = trz
                done = !valid; it = Int32(0)
                while true
                    xcx = RWC.shfl_ff(xnx, L0); xcy = RWC.shfl_ff(xny, L0); xcz = RWC.shfl_ff(xnz, L0)
                    dmx = xcx - xnx; dmy = xcy - xny; dmz = xcz - xnz
                    r2m = dmx*dmx + dmy*dmy + dmz*dmz; err = abs((r2m - dsq_my).hi)
                    st = (Int32(isfinite(err)) << Int32(1)) | Int32(err <= tol_d)
                    sta = CUDA.shfl_sync(0xffffffff, st, uL1) & CUDA.shfl_sync(0xffffffff, st, uL2) &
                          CUDA.shfl_sync(0xffffffff, st, uL3) & CUDA.shfl_sync(0xffffffff, st, uL4)
                    if !done
                        if (sta & Int32(2)) == Int32(0); done = true; ok_s = false
                        elseif (sta & Int32(1)) != Int32(0); done = true; ok_s = true
                        elseif it == maxiter; done = true; ok_s = false; end
                    end
                    CUDA.vote_any_sync(0xffffffff, !done) || break
                    rhsm = RWC.FloatFloat(0.5f0, 0.0f0) * (dsq_my - r2m)
                    ms1 = (sub == Int32(1) ? (wc + w_my) : wc) * (dmx*b1x + dmy*b1y + dmz*b1z)
                    ms2 = (sub == Int32(2) ? (wc + w_my) : wc) * (dmx*b2x + dmy*b2y + dmz*b2z)
                    ms3 = (sub == Int32(3) ? (wc + w_my) : wc) * (dmx*b3x + dmy*b3y + dmz*b3z)
                    ms4 = (sub == Int32(4) ? (wc + w_my) : wc) * (dmx*b4x + dmy*b4y + dmz*b4z)
                    lm, ok4 = _mega_warp_solve4_df64(ms1, ms2, ms3, ms4, rhsm, L1, L2, L3, L4, sub)
                    l1c = RWC.shfl_ff(lm, L1); l2c = RWC.shfl_ff(lm, L2); l3c = RWC.shfl_ff(lm, L3); l4c = RWC.shfl_ff(lm, L4)
                    if !done
                        if !ok4; done = true; ok_s = false
                        elseif sub == Int32(0); xnx = xnx + wc*(l1c*b1x + l2c*b2x + l3c*b3x + l4c*b4x); xny = xny + wc*(l1c*b1y + l2c*b2y + l3c*b3y + l4c*b4y); xnz = xnz + wc*(l1c*b1z + l2c*b2z + l3c*b3z + l4c*b4z)
                        else; wl = w_my * lm; xnx = xnx - wl*bx; xny = xny - wl*by; xnz = xnz - wl*bz; end
                    end
                    it += Int32(1)
                end
            else
                mr1 = (sub == Int32(1) ? (wc + w_my) : wc) * fma(bx, b1x, fma(by, b1y, bz * b1z))
                mr2 = (sub == Int32(2) ? (wc + w_my) : wc) * fma(bx, b2x, fma(by, b2y, bz * b2z))
                mr3 = (sub == Int32(3) ? (wc + w_my) : wc) * fma(bx, b3x, fma(by, b3y, bz * b3z))
                mr4 = (sub == Int32(4) ? (wc + w_my) : wc) * fma(bx, b4x, fma(by, b4y, bz * b4z))
                v1x, v1y, v1z, okr1 = _mega_warp_rattle4(v1x0, v1y0, v1z0, bx, by, bz, b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z, b4x, b4y, b4z, wc, w_my, mr1, mr2, mr3, mr4, sub, L0, L1, L2, L3, L4)
                v2x, v2y, v2z, okr2 = _mega_warp_rattle4(fma(c_v, v1x, rs_v*xi[1]), fma(c_v, v1y, rs_v*xi[2]), fma(c_v, v1z, rs_v*xi[3]),
                    bx, by, bz, b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z, b4x, b4y, b4z, wc, w_my, mr1, mr2, mr3, mr4, sub, L0, L1, L2, L3, L4)
                ok_r = okr1 & okr2
                h32 = 0.5f0 * Float32(dtT)
                trx = fma(h32, v1x + v2x, oldx); try_ = fma(h32, v1y + v2y, oldy); trz = fma(h32, v1z + v2z, oldz)
                xnx = trx; xny = try_; xnz = trz
                done = !valid; it = Int32(0)
                while true
                    xcx = CUDA.shfl_sync(0xffffffff, xnx, uL0); xcy = CUDA.shfl_sync(0xffffffff, xny, uL0); xcz = CUDA.shfl_sync(0xffffffff, xnz, uL0)
                    dmx = xcx - xnx; dmy = xcy - xny; dmz = xcz - xnz
                    r2m = fma(dmx, dmx, fma(dmy, dmy, dmz * dmz)); err = abs(r2m - dsq_my)
                    st = (Int32(isfinite(err)) << Int32(1)) | Int32(err <= tol_d)
                    sta = CUDA.shfl_sync(0xffffffff, st, uL1) & CUDA.shfl_sync(0xffffffff, st, uL2) &
                          CUDA.shfl_sync(0xffffffff, st, uL3) & CUDA.shfl_sync(0xffffffff, st, uL4)
                    if !done
                        if (sta & Int32(2)) == Int32(0); done = true; ok_s = false
                        elseif (sta & Int32(1)) != Int32(0); done = true; ok_s = true
                        elseif it == maxiter; done = true; ok_s = false; end
                    end
                    CUDA.vote_any_sync(0xffffffff, !done) || break
                    rhsm = 0.5f0 * (dsq_my - r2m)
                    ms1 = (sub == Int32(1) ? (wc + w_my) : wc) * fma(dmx, b1x, fma(dmy, b1y, dmz * b1z))
                    ms2 = (sub == Int32(2) ? (wc + w_my) : wc) * fma(dmx, b2x, fma(dmy, b2y, dmz * b2z))
                    ms3 = (sub == Int32(3) ? (wc + w_my) : wc) * fma(dmx, b3x, fma(dmy, b3y, dmz * b3z))
                    ms4 = (sub == Int32(4) ? (wc + w_my) : wc) * fma(dmx, b4x, fma(dmy, b4y, dmz * b4z))
                    lm, ok4 = _mega_warp_solve4(ms1, ms2, ms3, ms4, rhsm, L1, L2, L3, L4, sub)
                    l1c = CUDA.shfl_sync(0xffffffff, lm, uL1); l2c = CUDA.shfl_sync(0xffffffff, lm, uL2)
                    l3c = CUDA.shfl_sync(0xffffffff, lm, uL3); l4c = CUDA.shfl_sync(0xffffffff, lm, uL4)
                    if !done
                        if !ok4; done = true; ok_s = false
                        elseif sub == Int32(0)
                            xnx = fma(wc, fma(l4c, b4x, fma(l3c, b3x, fma(l2c, b2x, l1c*b1x))), xnx)
                            xny = fma(wc, fma(l4c, b4y, fma(l3c, b3y, fma(l2c, b2y, l1c*b1y))), xny)
                            xnz = fma(wc, fma(l4c, b4z, fma(l3c, b3z, fma(l2c, b2z, l1c*b1z))), xnz)
                        else; wl = w_my * lm; xnx = fma(-wl, bx, xnx); xny = fma(-wl, by, xny); xnz = fma(-wl, bz, xnz); end
                    end
                    it += Int32(1)
                end
            end
        end
        if valid
            ok = ok_r & ok_s
            if sub == Int32(0)
                status[i] = ok ? Int32(0) : (ok_r ? Int32(1) : Int32(2))
                ok || _rw_latch!(state)
            end
            if ok
                if MIXED
                    rb, rp, bad = _cc_warp_store_atom_mixed!(rx, ry, rz, vx, vy, vz, unwrap, ref0, pref0, posq_cfg,
                        Lx, Ly, Lz, iLx, iLy, iLz, tb2, tp2, j, s0_j, ocx, ocy, ocz, xnx, xny, xnz, trx, try_, trz, v2x, v2y, v2z, inv_dt_df,
                        rb, rp, bad, Val(UNWRAP), Val(FIXED), Val(PACK_POSQ), Val(CHARGED))
                elseif DF64
                    rb, rp, bad = _cc_warp_store_atom_df64!(rx, ry, rz, vx, vy, vz, unwrap, ref0, pref0, posq_cfg,
                        Lx, Ly, Lz, iLx, iLy, iLz, tb2, tp2, j, s0_j, ocx, ocy, ocz, xnx, xny, xnz, trx, try_, trz,
                        Float32(v2x), Float32(v2y), Float32(v2z), inv_dt_df,
                        rb, rp, bad, Val(UNWRAP), Val(FIXED), Val(PACK_POSQ), Val(CHARGED))
                else
                    rb, rp, bad = _cc_warp_store_atom!(rx, ry, rz, vx, vy, vz, unwrap, ref0, pref0, posq_cfg,
                        Lx, Ly, Lz, iLx, iLy, iLz, tb2, tp2, j, s0_j, ocx, ocy, ocz, xnx, xny, xnz, trx, try_, trz, v2x, v2y, v2z, inv_dt32,
                        rb, rp, bad, Val(UNWRAP), Val(FIXED), Val(PACK_POSQ), Val(CHARGED))
                end
            end
        end
    end
    return rb, rp, bad
end

function _mega_baoab_fused_step_kernel!(state, w_pack, cc_pack, r, v, f, unwrap, geom, ctrl, lcfg, list_pack,
                                        w_counts::NTuple{13,Int32},
                                        ::Val{UNWRAP}, ::Val{FIXED}, ::Val{UNIF_BATH},
                                        ::Val{PACK_POSQ}, ::Val{CHARGED}, ::Val{DF64}) where {UNWRAP,FIXED,UNIF_BATH,PACK_POSQ,CHARGED,DF64}
    _rw_fc_abort_guard!(state, f) && return nothing
    T = eltype(r[1]); MIXED = (T === Float64)
    f_ro = _rw_force_ro(f)
    sbox = CuStaticSharedArray(T, 6)
    s_step = CuStaticSharedArray(UInt64, 1)
    tid = threadIdx().x - Int32(1)
    _mega_load_sbox_step!(sbox, s_step, geom, state, tid)
    step = @inbounds s_step[1]
    lane = tid & Int32(31)
    warp_global = ((blockIdx().x - Int32(1)) * blockDim().x + tid) >> Int32(5)
    w_w, w1, w2, w3, w4, s1, n1, s2, n2, s3, n3, s4, n4 = w_counts
    rb = 0.0f0; rp = 0.0f0; bad = false
    if warp_global < w_w
        w_atoms, w_status, sc_df, wdf = w_pack
        rb, rp, bad = _mega_baoab_water_warp!(state, w_atoms, w_status, sc_df, wdf, r, v, f_ro, unwrap, sbox, step,
            ctrl, lcfg, list_pack, warp_global, lane, Val(UNWRAP), Val(FIXED), Val(UNIF_BATH), Val(PACK_POSQ), Val(CHARGED), Val(DF64))
    elseif warp_global < w_w + w1
        rb, rp, bad = _mega_baoab_star_warp!(state, cc_pack, r, v, f_ro, unwrap, sbox, step, ctrl, lcfg, list_pack,
            Int32(1), s1, n1, warp_global - w_w, lane, Val(UNWRAP), Val(FIXED), Val(PACK_POSQ), Val(CHARGED), Val(DF64))
    elseif warp_global < w_w + w1 + w2
        rb, rp, bad = _mega_baoab_star_warp!(state, cc_pack, r, v, f_ro, unwrap, sbox, step, ctrl, lcfg, list_pack,
            Int32(2), s2, n2, warp_global - w_w - w1, lane, Val(UNWRAP), Val(FIXED), Val(PACK_POSQ), Val(CHARGED), Val(DF64))
    elseif warp_global < w_w + w1 + w2 + w3
        rb, rp, bad = _mega_baoab_star_warp!(state, cc_pack, r, v, f_ro, unwrap, sbox, step, ctrl, lcfg, list_pack,
            Int32(3), s3, n3, warp_global - w_w - w1 - w2, lane, Val(UNWRAP), Val(FIXED), Val(PACK_POSQ), Val(CHARGED), Val(DF64))
    elseif warp_global < w_w + w1 + w2 + w3 + w4
        rb, rp, bad = _mega_baoab_star_warp!(state, cc_pack, r, v, f_ro, unwrap, sbox, step, ctrl, lcfg, list_pack,
            Int32(4), s4, n4, warp_global - w_w - w1 - w2 - w3, lane, Val(UNWRAP), Val(FIXED), Val(PACK_POSQ), Val(CHARGED), Val(DF64))
    else
        # Free solute atoms: 32 atoms/warp
        free_ids_c = CUDA.Const(cc_pack[5]); free_im_c = CUDA.Const(cc_pack[6])
        idx = (warp_global - w_w - w1 - w2 - w3 - w4) * Int32(32) + lane + Int32(1)
        if idx <= length(free_ids_c) % Int32
            rx, ry, rz = r; vx, vy, vz = v
            dtT = ctrl[3]; hT = T(0.5) * dtT
            noise_c = CUDA.Const(lcfg[1]); c_arr_c = CUDA.Const(lcfg[2]); rr_arr_c = CUDA.Const(lcfg[3])
    tags = lcfg[4]; seed = lcfg[5]
            _, ref0, pref0, posq_cfg, tb2, tp2 = list_pack
            @inbounds begin
                Lx = sbox[1]; Ly = sbox[2]; Lz = sbox[3]; iLx = sbox[4]; iLy = sbox[5]; iLz = sbox[6]
                j = free_ids_c[idx]; imj = T(free_im_c[idx]); dti = dtT * imj
                rx_j = rx[j]; ry_j = ry[j]; rz_j = rz[j]
                fx_j, fy_j, fz_j, s0_j = _rw_load_force_slot!(T, f_ro, j, Val(false))
                v1x = fma(dti, fx_j, vx[j]); v1y = fma(dti, fy_j, vy[j]); v1z = fma(dti, fz_j, vz[j])
                xi = philox_normals(Float32, Val(3), seed, step, _noise_id(tags, j), UInt32(0))
                s_j = T(noise_c[j]); c_j = T(c_arr_c[j]); rr_j = T(rr_arr_c[j])
                v2x = fma(c_j, v1x, rr_j * (s_j * T(xi[1])))
                v2y = fma(c_j, v1y, rr_j * (s_j * T(xi[2])))
                v2z = fma(c_j, v1z, rr_j * (s_j * T(xi[3])))
                dpx = hT * (v1x + v2x); dpy = hT * (v1y + v2y); dpz = hT * (v1z + v2z)
                p1 = MIXED ? _rw_wrap_box_fast64(rx_j + dpx, Lx, iLx) : _rw_wrap_box(rx_j + dpx, Lx, iLx)
                p2 = MIXED ? _rw_wrap_box_fast64(ry_j + dpy, Ly, iLy) : _rw_wrap_box(ry_j + dpy, Ly, iLy)
                p3 = MIXED ? _rw_wrap_box_fast64(rz_j + dpz, Lz, iLz) : _rw_wrap_box(rz_j + dpz, Lz, iLz)
                rx[j] = p1; ry[j] = p2; rz[j] = p3; vx[j] = v2x; vy[j] = v2y; vz[j] = v2z
                _rw_pack_posq_s0!(posq_cfg, j, s0_j, Float32(p1), Float32(p2), Float32(p3),
                    Float32(Lx), Float32(Ly), Float32(Lz), Float32(iLx), Float32(iLy), Float32(iLz), Val(PACK_POSQ), Val(CHARGED))
                if UNWRAP
                    TU = eltype(unwrap[1])
                    unwrap[1][j] += TU(dpx); unwrap[2][j] += TU(dpy); unwrap[3][j] += TU(dpz)
                end
                if FIXED
                    bad = !(isfinite(p1) & isfinite(p2) & isfinite(p3))
                else
                    rx0, ry0, rz0 = CUDA.Const(ref0[1]), CUDA.Const(ref0[2]), CUDA.Const(ref0[3])
                    px0, py0, pz0 = CUDA.Const(pref0[1]), CUDA.Const(pref0[2]), CUDA.Const(pref0[3])
                    dx = ClusterPairs._mic(p1 - rx0[j], Lx); dy = ClusterPairs._mic(p2 - ry0[j], Ly); dz = ClusterPairs._mic(p3 - rz0[j], Lz)
                    rt = ClusterPairs._ratio(dx*dx + dy*dy + dz*dz, tb2); rb = max(rb, isfinite(rt) ? Float32(rt) : Inf32)
                    dx = ClusterPairs._mic(p1 - px0[j], Lx); dy = ClusterPairs._mic(p2 - py0[j], Ly); dz = ClusterPairs._mic(p3 - pz0[j], Lz)
                    rp = max(rp, Float32(ClusterPairs._ratio(dx*dx + dy*dy + dz*dz, tp2)))
                end
            end
        end
    end
    _reduce_flags_T!(state, list_pack[1], rb, rp, bad, lane, Val(FIXED))
    return nothing
end

function enqueue_mega_baoab_fused_step!(run, cc::ConstraintClustersFeature;
                                        launch::Bool=true, pack_posq::Bool=false, scatter::Int=0)
    rw = _rw_feature(run); w = rw.ws; cws = cc.ws; s = cws.stars
    T = eltype(run.r[1]); Tf = force_eltype(run); ws = run.neighbors; eng = run.cluster.eng; th = run.thermostat
    MIXED = (T === Float64 && Tf === Float32)
    use_df64 = MIXED || (_rw_settle_mode(T, w, Tf) === :df64) || (_cc_mode(T, cws, Tf) === :df64)
    lflags, lref0, lpref0, tb2, tp2, lfixed = _rw_list_args(T, eng)
    u = _rw_unwrap(run); un = u === nothing ? run.r : u
    f_arg = _rw_scatter_arg(run, scatter)
    dtT = T(run.dt); dt64 = Float64(dtT); inv_dt64 = inv(dt64)
    dt_df = RWC.FloatFloat(dt64); h_df = RWC.FloatFloat(0.5 * dt64); inv_dt_df = RWC.FloatFloat(inv_dt64)
    tol_w = MIXED ? max(Float32(cws.tolerance), 1.0f-13) :
            (use_df64 ? max(Float32(cws.tolerance), 1.0f-11) : max(Float32(cws.tolerance), 8.0f0 * eps(Float32)))
    ctrl = (tol_w, cws.maxiter, dtT, dt_df, h_df, inv_dt_df, Float32(inv_dt64))
    wdf = MIXED ? _make_water_baoab_mixed_df64(th.wconsts) : _make_water_baoab_df64(th.wconsts)
    w_pack = (w.atoms, w.status, RWC.make_settle_df64(w.settle), wdf)
    free_ids, free_imass = _solute_free_atoms(rw.solute_ids, rw.solute_imass, cc)
    dsqs = use_df64 ? CC.star_dsq_ff(s) : CC.star_dsq32(s)
    invm = use_df64 ? CC.star_invm_ff(s) : CC.star_invm32(s)
    cc_pack = (CC.star_topo(s), dsqs, invm, cws.status, free_ids, free_imass)
    c_arr = MIXED ? th.c64 : th.cT
    rr_arr = MIXED ? th.rr64 : th.rrT
    lcfg = (th.noise, c_arr, rr_arr, th.tags, th.seed)
    posq_cfg, charged = _rw_posq_cfg(run, pack_posq)
    list_pack = (lflags, lref0, lpref0, posq_cfg, tb2, tp2)
    nw = length(w.atoms)
    s1, n1 = CC.star_range(s, 1); s2, n2 = CC.star_range(s, 2)
    s3, n3 = CC.star_range(s, 3); s4, n4 = CC.star_range(s, 4)
    nfree = length(free_ids)
    w_w = cld(nw, 10); w1 = cld(n1, 16); w2 = cld(n2, 10); w3 = cld(n3, 8); w4 = cld(n4, 6); wfree = cld(nfree, 32)
    w_counts = (Int32(w_w), Int32(w1), Int32(w2), Int32(w3), Int32(w4),
                Int32(s1), Int32(n1), Int32(s2), Int32(n2), Int32(s3), Int32(n3), Int32(s4), Int32(n4))
    args = (ws.state, w_pack, cc_pack, run.r, run.v, f_arg, un, ws.geom, ctrl, lcfg, list_pack, w_counts,
            Val(u !== nothing), Val(lfixed), Val(th.wconsts.uniform), Val(pack_posq), Val(charged), Val(use_df64))
    k = use_df64 ? (@cuda launch=false maxregs=RW_MEGA_DF64_MAXREGS NL._device_if_valid!(ws.state, _mega_baoab_fused_step_kernel!, args...)) :
                   (@cuda launch=false maxregs=RW_MEGA_MAXREGS NL._device_if_valid!(ws.state, _mega_baoab_fused_step_kernel!, args...))
    if launch
        n_warps = w_w + w1 + w2 + w3 + w4 + wfree
        thr, bl = _cc_warp_launch_cfg(k, max(n_warps, 1))
        k(ws.state, _mega_baoab_fused_step_kernel!, args...; threads=thr, blocks=bl)
    end
    return nothing
end
