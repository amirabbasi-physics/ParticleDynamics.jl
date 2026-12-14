# Included in ParticleDynamics.DeviceEngine (from SoluteConstraintWarpKernels.jl).
# Universal DF64 (`FP32`-ALU) 1-atom-per-lane warp-cooperative star-cluster (k=1..3)
# + free solute kernels for true mixed precision (`Tr = Float64`, `Tf = Float32`):
#   - BAOAB drift & inter-step fused (`_cc_baoab_fused_step_mixed_warp_kernel!`, `_cc_baoab_drift_mixed_warp_kernel!`)
#   - NVE / single-bath CSVR drift & inter-step fused (`_cc_vv_fused_step_mixed_warp_kernel!`, `_cc_vv_drift_mixed_warp_kernel!`)
#   - Standalone warp RATTLE (`_cc_rattle_warp_mixed_df64_kernel!`)
# All preserve exact 53-bit Float64 coordinates, 48-bit FloatFloat velocities & constraint
# residuals (< 1e-13 nm), inline Float32 `posq` packing, fast-SFU Philox noise, and Stage-1 fc_i32 abort guard.

@inline function _cc_baoab_mixed_warp_body!(
    state, topo, dsqs, invm, status, free_ids, free_imass, im_arr, scalar_im::Float64,
    r, v, f, unwrap, geom, ctrl, lcfg_cc, flags, ref0, pref0, posq_cfg,
    tb2::Float64, tp2::Float64, counts_w::NTuple{9,Int32},
    ::Val{DO_B2}, ::Val{PER_MASS}, ::Val{UNWRAP}, ::Val{FIXED}, ::Val{TRACK},
    ::Val{PACK_POSQ}, ::Val{CHARGED}
) where {DO_B2,PER_MASS,UNWRAP,FIXED,TRACK,PACK_POSQ,CHARGED}
    _rw_fc_abort_guard!(state, f) && return nothing
    c_idx = CUDA.Const(topo[1]); h1 = CUDA.Const(topo[2]); h2 = CUDA.Const(topo[3]); h3 = CUDA.Const(topo[4])
    d1_sq = dsqs[1]; d2_sq = dsqs[2]; d3_sq = dsqs[3]
    inv_mc = invm[1]; inv_mh1 = invm[2]; inv_mh2 = invm[3]; inv_mh3 = invm[4]
    rx, ry, rz = r; vx, vy, vz = v
    f_ro = _rw_force_ro(f)
    free_ids_c = CUDA.Const(free_ids); free_im_c = CUDA.Const(free_imass); im_c = CUDA.Const(im_arr)
    tol, maxiter, dt_df, h_df, inv_dt_df, dt64, inv_dt64 = ctrl
    gamma, noise, c64_arr, rr64_arr, _, _, dq, dU, tags, seed = lcfg_cc
    gamma_c = CUDA.Const(gamma); noise_c = CUDA.Const(noise)
    c64_c = CUDA.Const(c64_arr); rr64_c = CUDA.Const(rr64_arr)
    s1, n1, s2, n2, s3, n3, w1, w2, w3 = counts_w
    sbox = CuStaticSharedArray(Float64, 6)
    tid = threadIdx().x - Int32(1)
    _rw_load_sbox_f64!(sbox, geom, tid)
    lane = tid & Int32(31)
    warp_global = ((blockIdx().x - Int32(1)) * blockDim().x + tid) >> Int32(5)
    step = @inbounds state[NL.DN_STEP] % UInt64
    rb = 0.0f0; rp = 0.0f0; bad = false
    z_ff = RWC.FloatFloat(0.0f0, 0.0f0)

    if warp_global < w1
        @inbounds begin
            g = lane >> Int32(1); sub = lane & Int32(1)
            L0 = (g << Int32(1)) + Int32(1); L1 = L0 + Int32(1)
            idx = warp_global * Int32(16) + g; valid = idx < n1
            i = valid ? (s1 + idx) : Int32(1)
            j = Int32(1); s0_j = _rw_init_slot(f_ro); im_my = scalar_im
            w_hi = 1.0f0; w_lo = 0.0f0; dsq_hi = 0.01f0; dsq_lo = 0.0f0
            rx_j = 0.0; ry_j = 0.0; rz_j = 0.0; vx_j = 0.0; vy_j = 0.0; vz_j = 0.0
            fx_j = 0.0f0; fy_j = 0.0f0; fz_j = 0.0f0
            if valid
                if sub == Int32(0)
                    j = c_idx[i]; w_hi, w_lo = _load_ff_pair(inv_mc, i)
                else
                    j = h1[i]; w_hi, w_lo = _load_ff_pair(inv_mh1, i); dsq_hi, dsq_lo = _load_ff_pair(d1_sq, i)
                end
                im_my = PER_MASS ? Float64(im_c[j]) : scalar_im
                rx_j = rx[j]; ry_j = ry[j]; rz_j = rz[j]; vx_j = vx[j]; vy_j = vy[j]; vz_j = vz[j]
                fx_j, fy_j, fz_j, s0_j = _rw_load_force_slot!(Float32, f_ro, j, Val(false))
            end
            w_my = RWC.FloatFloat(w_hi, w_lo); dsq_my = RWC.FloatFloat(dsq_hi, dsq_lo)
            ocx = RWC.shfl_f64(rx_j, L0); ocy = RWC.shfl_f64(ry_j, L0); ocz = RWC.shfl_f64(rz_j, L0)
            wc = RWC.shfl_ff(w_my, L0)
            ohx = sub == Int32(0) ? z_ff : RWC.mic_f64_to_ff(rx_j, ocx, sbox[1], sbox[4])
            ohy = sub == Int32(0) ? z_ff : RWC.mic_f64_to_ff(ry_j, ocy, sbox[2], sbox[5])
            ohz = sub == Int32(0) ? z_ff : RWC.mic_f64_to_ff(rz_j, ocz, sbox[3], sbox[6])
            bx = -ohx; by = -ohy; bz = -ohz
            b2_my = RWC.ff_dot3(bx, by, bz, bx, by, bz)
            denom = (wc + w_my) * b2_my
            ok1 = isfinite(denom) & (denom > 0.0f0)
            inv_denom = ok1 ? inv(denom) : z_ff
            im_ff = RWC.FloatFloat(im_my)
            vx_ff = RWC.FloatFloat(vx_j); vy_ff = RWC.FloatFloat(vy_j); vz_ff = RWC.FloatFloat(vz_j)
            if DO_B2 && !TRACK
                ci2 = dt_df * im_ff
                v1x0 = vx_ff + ci2 * fx_j; v1y0 = vy_ff + ci2 * fy_j; v1z0 = vz_ff + ci2 * fz_j
                v1x, v1y, v1z, ok_r1 = _cc_warp_rattle1_mixed_df64(v1x0, v1y0, v1z0, bx, by, bz, wc, w_my, inv_denom, ok1, sub, L0, L1)
                du_b2 = 0.0; ok_r0 = true
            else
                ci = h_df * im_ff
                if DO_B2
                    ux0 = vx_ff + ci * fx_j; uy0 = vy_ff + ci * fy_j; uz0 = vz_ff + ci * fz_j
                    ux, uy, uz, ok_r0 = _cc_warp_rattle1_mixed_df64(ux0, uy0, uz0, bx, by, bz, wc, w_my, inv_denom, ok1, sub, L0, L1)
                    du_b2 = TRACK ? fma(Float64(ux), Float64(fx_j), fma(Float64(uy), Float64(fy_j), Float64(uz) * Float64(fz_j))) : 0.0
                else
                    ux = vx_ff; uy = vy_ff; uz = vz_ff; du_b2 = 0.0; ok_r0 = true
                end
                v1x0 = ux + ci * fx_j; v1y0 = uy + ci * fy_j; v1z0 = uz + ci * fz_j
                v1x, v1y, v1z, ok_r1 = _cc_warp_rattle1_mixed_df64(v1x0, v1y0, v1z0, bx, by, bz, wc, w_my, inv_denom, ok1, sub, L0, L1)
            end
            v2x0, v2y0, v2z0, bt1, bt2, bt3 = _cc_warp_o_raw_mixed(v1x, v1y, v1z, noise_c, c64_c, rr64_c, tags, seed, step, j, valid)
            v2x, v2y, v2z, ok_r2 = _cc_warp_rattle1_mixed_df64(v2x0, v2y0, v2z0, bx, by, bz, wc, w_my, inv_denom, ok1, sub, L0, L1)
            ok_r = ok_r0 & ok_r1 & ok_r2
            trx, try_, trz = _cc_warp_thermo_drift_mixed!(ohx, ohy, ohz, v1x, v1y, v1z, v2x, v2y, v2z,
                fx_j, fy_j, fz_j, bt1, bt2, bt3, du_b2, h_df, inv_dt64, gamma_c, dq, dU,
                j, valid, ok_r, unwrap, Val(DO_B2), Val(UNWRAP), Val(TRACK))
            xnx, xny, xnz, ok_s = _cc_warp_shake1_df64(trx, try_, trz, bx, by, bz, b2_my, wc, w_my, dsq_my, sub, L0, L1)
            if valid
                ok = ok_r & ok_s
                if sub == Int32(0)
                    status[i] = ok ? Int32(0) : (ok_r ? Int32(1) : Int32(2))
                    ok || _rw_latch!(state)
                end
                if ok
                    rb, rp, bad = _cc_warp_store_atom_mixed!(rx, ry, rz, vx, vy, vz, unwrap, ref0, pref0, posq_cfg,
                        sbox[1], sbox[2], sbox[3], sbox[4], sbox[5], sbox[6], tb2, tp2, j, s0_j,
                        ocx, ocy, ocz, xnx, xny, xnz, trx, try_, trz, v2x, v2y, v2z, inv_dt_df,
                        rb, rp, bad, Val(UNWRAP), Val(FIXED), Val(PACK_POSQ), Val(CHARGED))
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
            j = Int32(1); s0_j = _rw_init_slot(f_ro); im_my = scalar_im
            w_hi = 1.0f0; w_lo = 0.0f0; dsq_hi = 0.01f0; dsq_lo = 0.0f0
            rx_j = 0.0; ry_j = 0.0; rz_j = 0.0; vx_j = 0.0; vy_j = 0.0; vz_j = 0.0
            fx_j = 0.0f0; fy_j = 0.0f0; fz_j = 0.0f0
            if valid
                if sub == Int32(0)
                    j = c_idx[i]; w_hi, w_lo = _load_ff_pair(inv_mc, i)
                elseif sub == Int32(1)
                    j = h1[i]; w_hi, w_lo = _load_ff_pair(inv_mh1, i); dsq_hi, dsq_lo = _load_ff_pair(d1_sq, i)
                else
                    j = h2[i]; w_hi, w_lo = _load_ff_pair(inv_mh2, i); dsq_hi, dsq_lo = _load_ff_pair(d2_sq, i)
                end
                im_my = PER_MASS ? Float64(im_c[j]) : scalar_im
                rx_j = rx[j]; ry_j = ry[j]; rz_j = rz[j]; vx_j = vx[j]; vy_j = vy[j]; vz_j = vz[j]
                fx_j, fy_j, fz_j, s0_j = _rw_load_force_slot!(Float32, f_ro, j, Val(false))
            end
            w_my = RWC.FloatFloat(w_hi, w_lo); dsq_my = RWC.FloatFloat(dsq_hi, dsq_lo)
            ocx = RWC.shfl_f64(rx_j, L0); ocy = RWC.shfl_f64(ry_j, L0); ocz = RWC.shfl_f64(rz_j, L0)
            wc = RWC.shfl_ff(w_my, L0)
            ohx = sub == Int32(0) ? z_ff : RWC.mic_f64_to_ff(rx_j, ocx, sbox[1], sbox[4])
            ohy = sub == Int32(0) ? z_ff : RWC.mic_f64_to_ff(ry_j, ocy, sbox[2], sbox[5])
            ohz = sub == Int32(0) ? z_ff : RWC.mic_f64_to_ff(rz_j, ocz, sbox[3], sbox[6])
            bx = -ohx; by = -ohy; bz = -ohz
            b2_my = RWC.ff_dot3(bx, by, bz, bx, by, bz)
            b1x, b1y, b1z = RWC.shfl_ff3(bx, by, bz, L1)
            b2x, b2y, b2z = RWC.shfl_ff3(bx, by, bz, L2)
            a11 = (wc + RWC.shfl_ff(w_my, L1)) * RWC.shfl_ff(b2_my, L1)
            a22 = (wc + RWC.shfl_ff(w_my, L2)) * RWC.shfl_ff(b2_my, L2)
            a12 = wc * RWC.ff_dot3(b1x, b1y, b1z, b2x, b2y, b2z)
            g11, g12, g22, ok_g = _cc_ff_inv_gram2(a11, a12, a22)
            im_ff = RWC.FloatFloat(im_my)
            vx_ff = RWC.FloatFloat(vx_j); vy_ff = RWC.FloatFloat(vy_j); vz_ff = RWC.FloatFloat(vz_j)
            if DO_B2 && !TRACK
                ci2 = dt_df * im_ff
                v1x0 = vx_ff + ci2 * fx_j; v1y0 = vy_ff + ci2 * fy_j; v1z0 = vz_ff + ci2 * fz_j
                v1x, v1y, v1z, ok_r1 = _cc_warp_rattle2_invg_df64(v1x0, v1y0, v1z0, bx, by, bz, wc, w_my, g11, g12, g22, ok_g, sub, L0, L1, L2)
                du_b2 = 0.0; ok_r0 = true
            else
                ci = h_df * im_ff
                if DO_B2
                    ux0 = vx_ff + ci * fx_j; uy0 = vy_ff + ci * fy_j; uz0 = vz_ff + ci * fz_j
                    ux, uy, uz, ok_r0 = _cc_warp_rattle2_invg_df64(ux0, uy0, uz0, bx, by, bz, wc, w_my, g11, g12, g22, ok_g, sub, L0, L1, L2)
                    du_b2 = TRACK ? fma(Float64(ux), Float64(fx_j), fma(Float64(uy), Float64(fy_j), Float64(uz) * Float64(fz_j))) : 0.0
                else
                    ux = vx_ff; uy = vy_ff; uz = vz_ff; du_b2 = 0.0; ok_r0 = true
                end
                v1x0 = ux + ci * fx_j; v1y0 = uy + ci * fy_j; v1z0 = uz + ci * fz_j
                v1x, v1y, v1z, ok_r1 = _cc_warp_rattle2_invg_df64(v1x0, v1y0, v1z0, bx, by, bz, wc, w_my, g11, g12, g22, ok_g, sub, L0, L1, L2)
            end
            v2x0, v2y0, v2z0, bt1, bt2, bt3 = _cc_warp_o_raw_mixed(v1x, v1y, v1z, noise_c, c64_c, rr64_c, tags, seed, step, j, valid)
            v2x, v2y, v2z, ok_r2 = _cc_warp_rattle2_invg_df64(v2x0, v2y0, v2z0, bx, by, bz, wc, w_my, g11, g12, g22, ok_g, sub, L0, L1, L2)
            ok_r = ok_r0 & ok_r1 & ok_r2
            trx, try_, trz = _cc_warp_thermo_drift_mixed!(ohx, ohy, ohz, v1x, v1y, v1z, v2x, v2y, v2z,
                fx_j, fy_j, fz_j, bt1, bt2, bt3, du_b2, h_df, inv_dt64, gamma_c, dq, dU,
                j, valid, ok_r, unwrap, Val(DO_B2), Val(UNWRAP), Val(TRACK))
            xnx, xny, xnz, ok_s = _cc_warp_shake2_df64(trx, try_, trz, bx, by, bz, wc, w_my, dsq_my, tol, maxiter, valid, ok_r, sub, L0, L1, L2)
            if valid
                ok = ok_r & ok_s
                if sub == Int32(0)
                    status[i] = ok ? Int32(0) : (ok_r ? Int32(1) : Int32(2))
                    ok || _rw_latch!(state)
                end
                if ok
                    rb, rp, bad = _cc_warp_store_atom_mixed!(rx, ry, rz, vx, vy, vz, unwrap, ref0, pref0, posq_cfg,
                        sbox[1], sbox[2], sbox[3], sbox[4], sbox[5], sbox[6], tb2, tp2, j, s0_j,
                        ocx, ocy, ocz, xnx, xny, xnz, trx, try_, trz, v2x, v2y, v2z, inv_dt_df,
                        rb, rp, bad, Val(UNWRAP), Val(FIXED), Val(PACK_POSQ), Val(CHARGED))
                end
            end
        end
    elseif warp_global < w1 + w2 + w3
        @inbounds begin
            g = lane >> Int32(2); sub = lane & Int32(3)
            L0 = (g << Int32(2)) + Int32(1); L1 = L0 + Int32(1); L2 = L0 + Int32(2); L3 = L0 + Int32(3)
            idx = (warp_global - w1 - w2) * Int32(8) + g; valid = idx < n3
            i = valid ? (s3 + idx) : Int32(1)
            j = Int32(1); s0_j = _rw_init_slot(f_ro); im_my = scalar_im
            w_hi = 1.0f0; w_lo = 0.0f0; dsq_hi = 0.01f0; dsq_lo = 0.0f0
            rx_j = 0.0; ry_j = 0.0; rz_j = 0.0; vx_j = 0.0; vy_j = 0.0; vz_j = 0.0
            fx_j = 0.0f0; fy_j = 0.0f0; fz_j = 0.0f0
            if valid
                if sub == Int32(0)
                    j = c_idx[i]; w_hi, w_lo = _load_ff_pair(inv_mc, i)
                elseif sub == Int32(1)
                    j = h1[i]; w_hi, w_lo = _load_ff_pair(inv_mh1, i); dsq_hi, dsq_lo = _load_ff_pair(d1_sq, i)
                elseif sub == Int32(2)
                    j = h2[i]; w_hi, w_lo = _load_ff_pair(inv_mh2, i); dsq_hi, dsq_lo = _load_ff_pair(d2_sq, i)
                else
                    j = h3[i]; w_hi, w_lo = _load_ff_pair(inv_mh3, i); dsq_hi, dsq_lo = _load_ff_pair(d3_sq, i)
                end
                im_my = PER_MASS ? Float64(im_c[j]) : scalar_im
                rx_j = rx[j]; ry_j = ry[j]; rz_j = rz[j]; vx_j = vx[j]; vy_j = vy[j]; vz_j = vz[j]
                fx_j, fy_j, fz_j, s0_j = _rw_load_force_slot!(Float32, f_ro, j, Val(false))
            end
            w_my = RWC.FloatFloat(w_hi, w_lo); dsq_my = RWC.FloatFloat(dsq_hi, dsq_lo)
            ocx = RWC.shfl_f64(rx_j, L0); ocy = RWC.shfl_f64(ry_j, L0); ocz = RWC.shfl_f64(rz_j, L0)
            wc = RWC.shfl_ff(w_my, L0)
            ohx = sub == Int32(0) ? z_ff : RWC.mic_f64_to_ff(rx_j, ocx, sbox[1], sbox[4])
            ohy = sub == Int32(0) ? z_ff : RWC.mic_f64_to_ff(ry_j, ocy, sbox[2], sbox[5])
            ohz = sub == Int32(0) ? z_ff : RWC.mic_f64_to_ff(rz_j, ocz, sbox[3], sbox[6])
            bx = -ohx; by = -ohy; bz = -ohz
            b1x, b1y, b1z = RWC.shfl_ff3(bx, by, bz, L1)
            mr1 = (sub == Int32(1) ? (wc + w_my) : wc) * RWC.ff_dot3(bx, by, bz, b1x, b1y, b1z)
            b2x, b2y, b2z = RWC.shfl_ff3(bx, by, bz, L2)
            mr2 = (sub == Int32(2) ? (wc + w_my) : wc) * RWC.ff_dot3(bx, by, bz, b2x, b2y, b2z)
            b3x, b3y, b3z = RWC.shfl_ff3(bx, by, bz, L3)
            mr3 = (sub == Int32(3) ? (wc + w_my) : wc) * RWC.ff_dot3(bx, by, bz, b3x, b3y, b3z)
            inv1, inv2, inv3, ok_g = _cc_warp_inv_gram3_df64(mr1, mr2, mr3, L1, L2, L3, sub)
            im_ff = RWC.FloatFloat(im_my)
            vx_ff = RWC.FloatFloat(vx_j); vy_ff = RWC.FloatFloat(vy_j); vz_ff = RWC.FloatFloat(vz_j)
            if DO_B2 && !TRACK
                ci2 = dt_df * im_ff
                v1x0 = vx_ff + ci2 * fx_j; v1y0 = vy_ff + ci2 * fy_j; v1z0 = vz_ff + ci2 * fz_j
                v1x, v1y, v1z, ok_r1 = _cc_warp_rattle3_invg_df64(v1x0, v1y0, v1z0, bx, by, bz, wc, w_my, inv1, inv2, inv3, ok_g, sub, L0, L1, L2, L3)
                du_b2 = 0.0; ok_r0 = true
            else
                ci = h_df * im_ff
                if DO_B2
                    ux0 = vx_ff + ci * fx_j; uy0 = vy_ff + ci * fy_j; uz0 = vz_ff + ci * fz_j
                    ux, uy, uz, ok_r0 = _cc_warp_rattle3_invg_df64(ux0, uy0, uz0, bx, by, bz, wc, w_my, inv1, inv2, inv3, ok_g, sub, L0, L1, L2, L3)
                    du_b2 = TRACK ? fma(Float64(ux), Float64(fx_j), fma(Float64(uy), Float64(fy_j), Float64(uz) * Float64(fz_j))) : 0.0
                else
                    ux = vx_ff; uy = vy_ff; uz = vz_ff; du_b2 = 0.0; ok_r0 = true
                end
                v1x0 = ux + ci * fx_j; v1y0 = uy + ci * fy_j; v1z0 = uz + ci * fz_j
                v1x, v1y, v1z, ok_r1 = _cc_warp_rattle3_invg_df64(v1x0, v1y0, v1z0, bx, by, bz, wc, w_my, inv1, inv2, inv3, ok_g, sub, L0, L1, L2, L3)
            end
            v2x0, v2y0, v2z0, bt1, bt2, bt3 = _cc_warp_o_raw_mixed(v1x, v1y, v1z, noise_c, c64_c, rr64_c, tags, seed, step, j, valid)
            v2x, v2y, v2z, ok_r2 = _cc_warp_rattle3_invg_df64(v2x0, v2y0, v2z0, bx, by, bz, wc, w_my, inv1, inv2, inv3, ok_g, sub, L0, L1, L2, L3)
            ok_r = ok_r0 & ok_r1 & ok_r2
            trx, try_, trz = _cc_warp_thermo_drift_mixed!(ohx, ohy, ohz, v1x, v1y, v1z, v2x, v2y, v2z,
                fx_j, fy_j, fz_j, bt1, bt2, bt3, du_b2, h_df, inv_dt64, gamma_c, dq, dU,
                j, valid, ok_r, unwrap, Val(DO_B2), Val(UNWRAP), Val(TRACK))
            xnx, xny, xnz, ok_s = _cc_warp_shake3_df64(trx, try_, trz, bx, by, bz, wc, w_my, dsq_my, tol, maxiter, valid, ok_r, sub, L0, L1, L2, L3)
            if valid
                ok = ok_r & ok_s
                if sub == Int32(0)
                    status[i] = ok ? Int32(0) : (ok_r ? Int32(1) : Int32(2))
                    ok || _rw_latch!(state)
                end
                if ok
                    rb, rp, bad = _cc_warp_store_atom_mixed!(rx, ry, rz, vx, vy, vz, unwrap, ref0, pref0, posq_cfg,
                        sbox[1], sbox[2], sbox[3], sbox[4], sbox[5], sbox[6], tb2, tp2, j, s0_j,
                        ocx, ocy, ocz, xnx, xny, xnz, trx, try_, trz, v2x, v2y, v2z, inv_dt_df,
                        rb, rp, bad, Val(UNWRAP), Val(FIXED), Val(PACK_POSQ), Val(CHARGED))
                end
            end
        end
    else
        idx = (warp_global - w1 - w2 - w3) * Int32(32) + lane + Int32(1)
        if idx <= length(free_ids_c) % Int32
            @inbounds begin
                j = free_ids_c[idx]; imj = Float64(free_im_c[idx])
                h64 = 0.5 * dt64; ci = h64 * imj
                rx_j = rx[j]; ry_j = ry[j]; rz_j = rz[j]
                fx_j, fy_j, fz_j, s0_j = _rw_load_force_slot!(Float64, f_ro, j, Val(false))
                if DO_B2
                    ux = fma(ci, fx_j, vx[j]); uy = fma(ci, fy_j, vy[j]); uz = fma(ci, fz_j, vz[j])
                    du_b2 = TRACK ? fma(ux, fx_j, fma(uy, fy_j, uz * fz_j)) : 0.0
                else
                    ux = vx[j]; uy = vy[j]; uz = vz[j]; du_b2 = 0.0
                end
                v1x = fma(ci, fx_j, ux); v1y = fma(ci, fy_j, uy); v1z = fma(ci, fz_j, uz)
                du_b1 = TRACK ? fma(v1x, fx_j, fma(v1y, fy_j, v1z * fz_j)) : 0.0
                xi = philox_normals(Float32, Val(3), seed, step, _noise_id(tags, j), UInt32(0))
                s_j = Float64(noise_c[j]); c_j = c64_c[j]; rr_j = rr64_c[j]
                bt1 = s_j * Float64(xi[1]); bt2 = s_j * Float64(xi[2]); bt3 = s_j * Float64(xi[3])
                v2x = fma(c_j, v1x, rr_j * bt1); v2y = fma(c_j, v1y, rr_j * bt2); v2z = fma(c_j, v1z, rr_j * bt3)
                if TRACK
                    Tf = eltype(dU)
                    dU[j] = Tf(Float64(dU[j]) + (DO_B2 ? (du_b2 + du_b1) : du_b1))
                    vb1 = 0.5 * (v1x + v2x); vb2 = 0.5 * (v1y + v2y); vb3 = 0.5 * (v1z + v2z)
                    vb2n = fma(vb1, vb1, fma(vb2, vb2, vb3 * vb3))
                    vbb = fma(vb1, bt1, fma(vb2, bt2, vb3 * bt3))
                    dq[j] = Tf(Float64(dq[j]) + fma(-Float64(gamma_c[j]), vb2n, vbb * inv_dt64))
                end
                tx_abs = fma(h64, v2x, fma(h64, v1x, rx_j))
                ty_abs = fma(h64, v2y, fma(h64, v1y, ry_j))
                tz_abs = fma(h64, v2z, fma(h64, v1z, rz_j))
                Lx = sbox[1]; Ly = sbox[2]; Lz = sbox[3]; iLx = sbox[4]; iLy = sbox[5]; iLz = sbox[6]
                p1 = _rw_wrap_box_fast64(tx_abs, Lx, iLx)
                p2 = _rw_wrap_box_fast64(ty_abs, Ly, iLy)
                p3 = _rw_wrap_box_fast64(tz_abs, Lz, iLz)
                rx[j] = p1; ry[j] = p2; rz[j] = p3; vx[j] = v2x; vy[j] = v2y; vz[j] = v2z
                if PACK_POSQ
                    _rw_pack_posq_s0!(posq_cfg, j, s0_j, Float32(p1), Float32(p2), Float32(p3),
                                      Float32(Lx), Float32(Ly), Float32(Lz),
                                      Float32(iLx), Float32(iLy), Float32(iLz), Val(true), Val(CHARGED))
                end
                if UNWRAP
                    TU = eltype(unwrap[1])
                    unwrap[1][j] += TU(tx_abs - rx_j); unwrap[2][j] += TU(ty_abs - ry_j); unwrap[3][j] += TU(tz_abs - rz_j)
                end
                if FIXED
                    bad = !(isfinite(p1) & isfinite(p2) & isfinite(p3))
                else
                    rx0, ry0, rz0 = ref0; px0, py0, pz0 = pref0
                    d1 = ClusterPairs._mic(p1 - rx0[j], Lx); d2 = ClusterPairs._mic(p2 - ry0[j], Ly); d3 = ClusterPairs._mic(p3 - rz0[j], Lz)
                    rt = ClusterPairs._ratio(d1 * d1 + d2 * d2 + d3 * d3, tb2); rb = max(rb, isfinite(rt) ? Float32(rt) : Inf32)
                    d1 = ClusterPairs._mic(p1 - px0[j], Lx); d2 = ClusterPairs._mic(p2 - py0[j], Ly); d3 = ClusterPairs._mic(p3 - pz0[j], Lz)
                    rp = max(rp, Float32(ClusterPairs._ratio(d1 * d1 + d2 * d2 + d3 * d3, tp2)))
                end
            end
        end
    end
    _reduce_flags_T!(state, flags, rb, rp, bad, lane, Val(FIXED))
    return nothing
end

function _cc_baoab_fused_step_mixed_warp_kernel!(
    state, topo, dsqs, invm, status, free_ids, free_imass, im_arr, scalar_im::Float64,
    r, v, f, unwrap, geom, ctrl, lcfg_cc, flags, ref0, pref0, posq_cfg,
    tb2::Float64, tp2::Float64, counts_w::NTuple{9,Int32},
    ::Val{PER_MASS}, ::Val{UNWRAP}, ::Val{FIXED}, ::Val{TRACK},
    ::Val{PACK_POSQ}, ::Val{CHARGED}
) where {PER_MASS,UNWRAP,FIXED,TRACK,PACK_POSQ,CHARGED}
    return _cc_baoab_mixed_warp_body!(
        state, topo, dsqs, invm, status, free_ids, free_imass, im_arr, scalar_im,
        r, v, f, unwrap, geom, ctrl, lcfg_cc, flags, ref0, pref0, posq_cfg, tb2, tp2, counts_w,
        Val(true), Val(PER_MASS), Val(UNWRAP), Val(FIXED), Val(TRACK), Val(PACK_POSQ), Val(CHARGED))
end

function _cc_baoab_drift_mixed_warp_kernel!(
    state, topo, dsqs, invm, status, free_ids, free_imass, im_arr, scalar_im::Float64,
    r, v, f, unwrap, geom, ctrl, lcfg_cc, flags, ref0, pref0, posq_cfg,
    tb2::Float64, tp2::Float64, counts_w::NTuple{9,Int32},
    ::Val{PER_MASS}, ::Val{UNWRAP}, ::Val{FIXED}, ::Val{TRACK},
    ::Val{PACK_POSQ}, ::Val{CHARGED}
) where {PER_MASS,UNWRAP,FIXED,TRACK,PACK_POSQ,CHARGED}
    return _cc_baoab_mixed_warp_body!(
        state, topo, dsqs, invm, status, free_ids, free_imass, im_arr, scalar_im,
        r, v, f, unwrap, geom, ctrl, lcfg_cc, flags, ref0, pref0, posq_cfg, tb2, tp2, counts_w,
        Val(false), Val(PER_MASS), Val(UNWRAP), Val(FIXED), Val(TRACK), Val(PACK_POSQ), Val(CHARGED))
end

