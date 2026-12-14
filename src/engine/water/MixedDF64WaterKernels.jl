# Included in ParticleDynamics.DeviceEngine (from InterstepFusedKernels.jl).
# Universal DF64 (`FP32`-ALU) 3-lane warp-cooperative rigid-water (+ optional free
# solute) kernels for true mixed precision (`Tr = Float64`, `Tf = Float32`):
#   - exact 53-bit Float64 coordinate reconstruction + 48-bit FloatFloat velocity & RATTLE/SETTLE
#   - inline Float32 `posq` packing (eliminates `_pack_posq_f64`)
#   - fast-SFU Float32 Philox normals promoted to FloatFloat/Float64 (zero FP64 transcendentals)
#   - Stage-1 `fc_i32` overflow abort guard before modifying any state.

@inline function _rw_baoab_mixed_df64_body!(
    state, atoms, status, solute_ids, solute_imass, r, v, f, unwrap, geom, dfcfg, lcfg,
    flags, ref0, pref0, posq_cfg, tb2::Float64, tp2::Float64,
    ::Val{DO_B2}, ::Val{UNWRAP}, ::Val{FIXED}, ::Val{SOLUTE}, ::Val{TRACK}, ::Val{UNIF_BATH},
    ::Val{PACK_POSQ}, ::Val{CHARGED}
) where {DO_B2,UNWRAP,FIXED,SOLUTE,TRACK,UNIF_BATH,PACK_POSQ,CHARGED}
    _rw_fc_abort_guard!(state, f) && return nothing
    rx, ry, rz = r; vx, vy, vz = v
    f_ro = _rw_force_ro(f)
    atoms_c = CUDA.Const(atoms); sids_c = CUDA.Const(solute_ids); sim_c = CUDA.Const(solute_imass)
    sc_df, dt_df, h_df, inv_dt_df, dt64, inv_dt64 = dfcfg
    gamma, noise, c64_arr, rr64_arr, _, _, wdf, dq, dU, tags, seed = lcfg
    gamma_c = CUDA.Const(gamma); noise_c = CUDA.Const(noise)
    c64_c = CUDA.Const(c64_arr); rr64_c = CUDA.Const(rr64_arr)
    rx0, ry0, rz0 = CUDA.Const(ref0[1]), CUDA.Const(ref0[2]), CUDA.Const(ref0[3])
    px0, py0, pz0 = CUDA.Const(pref0[1]), CUDA.Const(pref0[2]), CUDA.Const(pref0[3])
    sbox = CuStaticSharedArray(Float64, 6)
    tid = threadIdx().x - Int32(1)
    _rw_load_sbox_f64!(sbox, geom, tid)
    nw = length(atoms_c) % Int32
    n_water_warps = (nw + Int32(9)) ÷ Int32(10)
    lane = tid & Int32(31)
    warp_global = ((blockIdx().x - Int32(1)) * blockDim().x + tid) >> Int32(5)
    rb = 0.0f0; rp = 0.0f0; bad = false
    if warp_global < n_water_warps
        @inbounds begin
            active = lane < Int32(30)
            w_in_warp = active ? ((lane * Int32(11)) >> Int32(5)) : Int32(0)
            sub = active ? (lane - Int32(3) * w_in_warp) : Int32(0)
            L0 = Int32(3) * w_in_warp + Int32(1)
            w = warp_global * Int32(10) + w_in_warp + Int32(1)
            valid = active & (w <= nw)
            j = Int32(1); s0_j = _rw_init_slot(f_ro)
            rx_j = 0.0; ry_j = 0.0; rz_j = 0.0
            vx_j = 0.0; vy_j = 0.0; vz_j = 0.0
            fx_j = 0.0f0; fy_j = 0.0f0; fz_j = 0.0f0
            if valid
                ids = atoms_c[w]
                j = sub == Int32(0) ? ids[1] : (sub == Int32(1) ? ids[2] : ids[3])
                rx_j = rx[j]; ry_j = ry[j]; rz_j = rz[j]
                vx_j = vx[j]; vy_j = vy[j]; vz_j = vz[j]
                fx_j, fy_j, fz_j, s0_j = _rw_load_force_slot!(Float32, f_ro, j, Val(false))
            end
            ox = RWC.shfl_f64(rx_j, L0)
            oy = RWC.shfl_f64(ry_j, L0)
            oz = RWC.shfl_f64(rz_j, L0)
            oldx = _rw_local_old_mixed(rx_j, ox, sbox[1], sbox[4], sub)
            oldy = _rw_local_old_mixed(ry_j, oy, sbox[2], sbox[5], sub)
            oldz = _rw_local_old_mixed(rz_j, oz, sbox[3], sbox[6], sub)
            vx_ff = RWC.FloatFloat(vx_j); vy_ff = RWC.FloatFloat(vy_j); vz_ff = RWC.FloatFloat(vz_j)
            dax, day, daz = RWC.rattle_water_warp_df64_bonds(oldx, oldy, oldz, sub, L0)
            w_my = sub == Int32(0) ? sc_df.wO : sc_df.wH
            if DO_B2 && !TRACK
                dw_ff = dt_df * w_my
                v1x0 = vx_ff + dw_ff * fx_j; v1y0 = vy_ff + dw_ff * fy_j; v1z0 = vz_ff + dw_ff * fz_j
                v1x, v1y, v1z, ok_r1 = RWC.rattle_water_warp_df64_d(dax, day, daz, v1x0, v1y0, v1z0, sc_df, sub, L0)
                ok_r0 = true
            else
                hw_ff = h_df * w_my
                if DO_B2
                    ux0 = vx_ff + hw_ff * fx_j; uy0 = vy_ff + hw_ff * fy_j; uz0 = vz_ff + hw_ff * fz_j
                    u1, u2, u3, ok_r0 = RWC.rattle_water_warp_df64_d(dax, day, daz, ux0, uy0, uz0, sc_df, sub, L0)
                    du_b2 = TRACK ? fma(Float64(u1), Float64(fx_j), fma(Float64(u2), Float64(fy_j), Float64(u3) * Float64(fz_j))) : 0.0
                else
                    u1 = vx_ff; u2 = vy_ff; u3 = vz_ff; du_b2 = 0.0; ok_r0 = true
                end
                v1x0 = u1 + hw_ff * fx_j; v1y0 = u2 + hw_ff * fy_j; v1z0 = u3 + hw_ff * fz_j
                v1x, v1y, v1z, ok_r1 = RWC.rattle_water_warp_df64_d(dax, day, daz, v1x0, v1y0, v1z0, sc_df, sub, L0)
                if TRACK && valid && ok_r0 && ok_r1
                    Tf = eltype(dU)
                    du_b1 = fma(Float64(v1x), Float64(fx_j), fma(Float64(v1y), Float64(fy_j), Float64(v1z) * Float64(fz_j)))
                    dU[j] = Tf(Float64(dU[j]) + (DO_B2 ? (du_b2 + du_b1) : du_b1))
                end
            end
            step = state[NL.DN_STEP] % UInt64
            id = valid ? _noise_id(tags, j) : Int32(1)
            xi = philox_normals(Float32, Val(3), seed, step, id, UInt32(0))
            if UNIF_BATH
                s_my  = sub == Int32(0) ? wdf.sO  : wdf.sH
                c_my  = sub == Int32(0) ? wdf.cO  : wdf.cH
                rr_my = sub == Int32(0) ? wdf.rrO : wdf.rrH
            else
                s_my  = valid ? RWC.FloatFloat(noise_c[j]) : RWC.FloatFloat(0.0f0, 0.0f0)
                c_my  = valid ? RWC.FloatFloat(c64_c[j])   : RWC.FloatFloat(1.0f0, 0.0f0)
                rr_my = valid ? RWC.FloatFloat(rr64_c[j])  : RWC.FloatFloat(0.0f0, 0.0f0)
            end
            b1 = s_my * xi[1]; b2 = s_my * xi[2]; b3 = s_my * xi[3]
            v2x0 = c_my * v1x + rr_my * b1
            v2y0 = c_my * v1y + rr_my * b2
            v2z0 = c_my * v1z + rr_my * b3
            v2x, v2y, v2z, ok_r2 = RWC.rattle_water_warp_df64_d(dax, day, daz, v2x0, v2y0, v2z0, sc_df, sub, L0)
            ok_r = ok_r0 & ok_r1 & ok_r2
            if TRACK && valid && ok_r
                Tf = eltype(dq)
                g_my = UNIF_BATH ? Float64(sub == Int32(0) ? wdf.gO : wdf.gH) : Float64(gamma_c[j])
                vb1 = 0.5 * (Float64(v1x) + Float64(v2x))
                vb2 = 0.5 * (Float64(v1y) + Float64(v2y))
                vb3 = 0.5 * (Float64(v1z) + Float64(v2z))
                vb2n = fma(vb1, vb1, fma(vb2, vb2, vb3 * vb3))
                vbb = fma(vb1, Float64(b1), fma(vb2, Float64(b2), vb3 * Float64(b3)))
                dq[j] = Tf(Float64(dq[j]) + fma(-g_my, vb2n, vbb * inv_dt64))
            end
            # `dax, day, daz` die here before SETTLE!
            p1_raw, p2_raw, p3_raw, du1, du2, du3, dxx, dxy, dxz, ok_s = _rw_settle_baoab_step_mixed(
                ox, oy, oz, oldx, oldy, oldz, v1x, v1y, v1z, v2x, v2y, v2z, h_df, sc_df, sub, L0)
            ok = ok_r & ok_s
            if valid
                if sub == Int32(0)
                    status[w] = ok ? Int32(0) : (ok_r ? Int32(1) : Int32(2))
                    ok || _rw_latch!(state)
                end
                if ok
                    Lx = sbox[1]; Ly = sbox[2]; Lz = sbox[3]; iLx = sbox[4]; iLy = sbox[5]; iLz = sbox[6]
                    p1 = _rw_wrap_box_fast64(p1_raw, Lx, iLx)
                    p2 = _rw_wrap_box_fast64(p2_raw, Ly, iLy)
                    p3 = _rw_wrap_box_fast64(p3_raw, Lz, iLz)
                    rx[j] = p1; ry[j] = p2; rz[j] = p3
                    vx[j] = Float64(v2x + dxx * inv_dt_df)
                    vy[j] = Float64(v2y + dxy * inv_dt_df)
                    vz[j] = Float64(v2z + dxz * inv_dt_df)
                    if PACK_POSQ
                        _rw_pack_posq_s0!(posq_cfg, j, s0_j, Float32(p1), Float32(p2), Float32(p3),
                                          Float32(Lx), Float32(Ly), Float32(Lz),
                                          Float32(iLx), Float32(iLy), Float32(iLz), Val(true), Val(CHARGED))
                    end
                    if UNWRAP
                        TU = eltype(unwrap[1])
                        unwrap[1][j] += TU(du1); unwrap[2][j] += TU(du2); unwrap[3][j] += TU(du3)
                    end
                    if FIXED
                        bad = !(isfinite(p1) & isfinite(p2) & isfinite(p3))
                    else
                        dx = ClusterPairs._mic(p1 - rx0[j], Lx); dy = ClusterPairs._mic(p2 - ry0[j], Ly); dz = ClusterPairs._mic(p3 - rz0[j], Lz)
                        rt = ClusterPairs._ratio(dx * dx + dy * dy + dz * dz, tb2); rb = max(rb, isfinite(rt) ? Float32(rt) : Inf32)
                        dx = ClusterPairs._mic(p1 - px0[j], Lx); dy = ClusterPairs._mic(p2 - py0[j], Ly); dz = ClusterPairs._mic(p3 - pz0[j], Lz)
                        rp = max(rp, Float32(ClusterPairs._ratio(dx * dx + dy * dy + dz * dz, tp2)))
                    end
                end
            end
        end
    elseif SOLUTE
        idx = (warp_global - n_water_warps) * Int32(32) + lane + Int32(1)
        if idx <= length(sids_c) % Int32
            @inbounds begin
                j = sids_c[idx]
                step = state[NL.DN_STEP] % UInt64
                imj = Float64(sim_c[idx])
                h64 = 0.5 * dt64
                ci = h64 * imj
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
                b1 = s_j * Float64(xi[1]); b2 = s_j * Float64(xi[2]); b3 = s_j * Float64(xi[3])
                v2x = fma(c_j, v1x, rr_j * b1); v2y = fma(c_j, v1y, rr_j * b2); v2z = fma(c_j, v1z, rr_j * b3)
                if TRACK
                    Tf = eltype(dU)
                    dU[j] = Tf(Float64(dU[j]) + (DO_B2 ? (du_b2 + du_b1) : du_b1))
                    vb1 = 0.5 * (v1x + v2x); vb2 = 0.5 * (v1y + v2y); vb3 = 0.5 * (v1z + v2z)
                    vb2n = fma(vb1, vb1, fma(vb2, vb2, vb3 * vb3))
                    vbb = fma(vb1, b1, fma(vb2, b2, vb3 * b3))
                    dq[j] = Tf(Float64(dq[j]) + fma(-Float64(gamma_c[j]), vb2n, vbb * inv_dt64))
                end
                tx = fma(h64, v2x, fma(h64, v1x, rx_j))
                ty = fma(h64, v2y, fma(h64, v1y, ry_j))
                tz = fma(h64, v2z, fma(h64, v1z, rz_j))
                Lx = sbox[1]; Ly = sbox[2]; Lz = sbox[3]; iLx = sbox[4]; iLy = sbox[5]; iLz = sbox[6]
                p1 = _rw_wrap_box_fast64(tx, Lx, iLx)
                p2 = _rw_wrap_box_fast64(ty, Ly, iLy)
                p3 = _rw_wrap_box_fast64(tz, Lz, iLz)
                rx[j] = p1; ry[j] = p2; rz[j] = p3
                vx[j] = v2x; vy[j] = v2y; vz[j] = v2z
                if PACK_POSQ
                    _rw_pack_posq_s0!(posq_cfg, j, s0_j, Float32(p1), Float32(p2), Float32(p3),
                                      Float32(Lx), Float32(Ly), Float32(Lz),
                                      Float32(iLx), Float32(iLy), Float32(iLz), Val(true), Val(CHARGED))
                end
                if UNWRAP
                    TU = eltype(unwrap[1])
                    unwrap[1][j] += TU(tx - rx_j); unwrap[2][j] += TU(ty - ry_j); unwrap[3][j] += TU(tz - rz_j)
                end
                if FIXED
                    bad = !(isfinite(p1) & isfinite(p2) & isfinite(p3))
                else
                    dx = ClusterPairs._mic(p1 - rx0[j], Lx); dy = ClusterPairs._mic(p2 - ry0[j], Ly); dz = ClusterPairs._mic(p3 - rz0[j], Lz)
                    rt = ClusterPairs._ratio(dx * dx + dy * dy + dz * dz, tb2); rb = max(rb, isfinite(rt) ? Float32(rt) : Inf32)
                    dx = ClusterPairs._mic(p1 - px0[j], Lx); dy = ClusterPairs._mic(p2 - py0[j], Ly); dz = ClusterPairs._mic(p3 - pz0[j], Lz)
                    rp = max(rp, Float32(ClusterPairs._ratio(dx * dx + dy * dy + dz * dz, tp2)))
                end
            end
        end
    end
    _reduce_flags_T!(state, flags, rb, rp, bad, lane, Val(FIXED))
    return nothing
end

function _rw_baoab_fused_step_mixed_df64_kernel!(
    state, atoms, status, solute_ids, solute_imass, r, v, f, unwrap, geom, dfcfg, lcfg,
    flags, ref0, pref0, posq_cfg, tb2::Float64, tp2::Float64,
    ::Val{UNWRAP}, ::Val{FIXED}, ::Val{SOLUTE}, ::Val{TRACK}, ::Val{UNIF_BATH},
    ::Val{PACK_POSQ}, ::Val{CHARGED}
) where {UNWRAP,FIXED,SOLUTE,TRACK,UNIF_BATH,PACK_POSQ,CHARGED}
    return _rw_baoab_mixed_df64_body!(
        state, atoms, status, solute_ids, solute_imass, r, v, f, unwrap, geom, dfcfg, lcfg,
        flags, ref0, pref0, posq_cfg, tb2, tp2,
        Val(true), Val(UNWRAP), Val(FIXED), Val(SOLUTE), Val(TRACK), Val(UNIF_BATH),
        Val(PACK_POSQ), Val(CHARGED))
end

function _rw_baoab_drift_mixed_df64_kernel!(
    state, atoms, status, solute_ids, solute_imass, r, v, f, unwrap, geom, dfcfg, lcfg,
    flags, ref0, pref0, posq_cfg, tb2::Float64, tp2::Float64,
    ::Val{UNWRAP}, ::Val{FIXED}, ::Val{SOLUTE}, ::Val{TRACK}, ::Val{UNIF_BATH},
    ::Val{PACK_POSQ}, ::Val{CHARGED}
) where {UNWRAP,FIXED,SOLUTE,TRACK,UNIF_BATH,PACK_POSQ,CHARGED}
    return _rw_baoab_mixed_df64_body!(
        state, atoms, status, solute_ids, solute_imass, r, v, f, unwrap, geom, dfcfg, lcfg,
        flags, ref0, pref0, posq_cfg, tb2, tp2,
        Val(false), Val(UNWRAP), Val(FIXED), Val(SOLUTE), Val(TRACK), Val(UNIF_BATH),
        Val(PACK_POSQ), Val(CHARGED))
end

@inline function _rw_vv_mixed_df64_body!(
    state, atoms, status, solute_ids, solute_imass, r, v, f, unwrap, geom, dfcfg, thermo,
    flags, ref0, pref0, posq_cfg, tb2::Float64, tp2::Float64,
    ::Val{DO_B2}, ::Val{CSVR}, ::Val{UNWRAP}, ::Val{FIXED}, ::Val{SOLUTE},
    ::Val{PACK_POSQ}, ::Val{CHARGED}
) where {DO_B2,CSVR,UNWRAP,FIXED,SOLUTE,PACK_POSQ,CHARGED}
    _rw_fc_abort_guard!(state, f) && return nothing
    rx, ry, rz = r; vx, vy, vz = v
    f_ro = _rw_force_ro(f)
    atoms_c = CUDA.Const(atoms); sids_c = CUDA.Const(solute_ids); sim_c = CUDA.Const(solute_imass)
    sc_df, dt_df, h_df, inv_dt_df, dt64, _ = dfcfg
    bath_id, scale_arr, kacc, nacc = thermo
    rx0_c = CUDA.Const(ref0[1]); ry0_c = CUDA.Const(ref0[2]); rz0_c = CUDA.Const(ref0[3])
    px0_c = CUDA.Const(pref0[1]); py0_c = CUDA.Const(pref0[2]); pz0_c = CUDA.Const(pref0[3])
    sbox = CuStaticSharedArray(Float64, 6)
    tid = threadIdx().x - Int32(1)
    _rw_load_sbox_f64!(sbox, geom, tid)
    nw = length(atoms_c) % Int32
    n_water_warps = (nw + Int32(9)) ÷ Int32(10)
    lane = tid & Int32(31)
    warp_global = ((blockIdx().x - Int32(1)) * blockDim().x + tid) >> Int32(5)
    ek = 0.0; nc = 0.0; rb = 0.0f0; rp = 0.0f0; bad = false
    if warp_global < n_water_warps
        @inbounds begin
            active = lane < Int32(30)
            w_in_warp = active ? ((lane * Int32(11)) >> Int32(5)) : Int32(0)
            sub = active ? (lane - Int32(3) * w_in_warp) : Int32(0)
            L0 = Int32(3) * w_in_warp + Int32(1)
            w = warp_global * Int32(10) + w_in_warp + Int32(1)
            valid = active & (w <= nw)
            j = Int32(1); s0_j = _rw_init_slot(f_ro)
            rx_j = 0.0; ry_j = 0.0; rz_j = 0.0
            vx_j = 0.0; vy_j = 0.0; vz_j = 0.0
            fx_j = 0.0f0; fy_j = 0.0f0; fz_j = 0.0f0
            if valid
                ids = atoms_c[w]
                j = sub == Int32(0) ? ids[1] : (sub == Int32(1) ? ids[2] : ids[3])
                rx_j = rx[j]; ry_j = ry[j]; rz_j = rz[j]
                vx_j = vx[j]; vy_j = vy[j]; vz_j = vz[j]
                fx_j, fy_j, fz_j, s0_j = _rw_load_force_slot!(Float32, f_ro, j, Val(false))
            end
            ox = RWC.shfl_f64(rx_j, L0)
            oy = RWC.shfl_f64(ry_j, L0)
            oz = RWC.shfl_f64(rz_j, L0)
            oldx = _rw_local_old_mixed(rx_j, ox, sbox[1], sbox[4], sub)
            oldy = _rw_local_old_mixed(ry_j, oy, sbox[2], sbox[5], sub)
            oldz = _rw_local_old_mixed(rz_j, oz, sbox[3], sbox[6], sub)
            w_my = sub == Int32(0) ? sc_df.wO : sc_df.wH
            kw_ff = (DO_B2 ? dt_df : h_df) * w_my
            s_prev = (DO_B2 && CSVR) ? RWC.FloatFloat(Float64(scale_arr[1])) : RWC.FloatFloat(1.0f0, 0.0f0)
            vhx = s_prev * RWC.FloatFloat(vx_j) + kw_ff * fx_j
            vhy = s_prev * RWC.FloatFloat(vy_j) + kw_ff * fy_j
            vhz = s_prev * RWC.FloatFloat(vz_j) + kw_ff * fz_j
            p1_raw, p2_raw, p3_raw, du1, du2, du3, dxx, dxy, dxz, ok = _rw_settle_vv_step_mixed(
                ox, oy, oz, oldx, oldy, oldz, vhx, vhy, vhz, dt_df, sc_df, sub, L0)
            if valid
                if sub == Int32(0)
                    status[w] = ok ? Int32(0) : Int32(1)
                    ok || _rw_latch!(state)
                end
                if ok
                    vh1 = Float64(vhx + dxx * inv_dt_df)
                    vh2 = Float64(vhy + dxy * inv_dt_df)
                    vh3 = Float64(vhz + dxz * inv_dt_df)
                    Lx = sbox[1]; Ly = sbox[2]; Lz = sbox[3]; iLx = sbox[4]; iLy = sbox[5]; iLz = sbox[6]
                    p1 = _rw_wrap_box_fast64(p1_raw, Lx, iLx)
                    p2 = _rw_wrap_box_fast64(p2_raw, Ly, iLy)
                    p3 = _rw_wrap_box_fast64(p3_raw, Lz, iLz)
                    rx[j] = p1; ry[j] = p2; rz[j] = p3
                    vx[j] = vh1; vy[j] = vh2; vz[j] = vh3
                    if PACK_POSQ
                        _rw_pack_posq_s0!(posq_cfg, j, s0_j, Float32(p1), Float32(p2), Float32(p3),
                                          Float32(Lx), Float32(Ly), Float32(Lz),
                                          Float32(iLx), Float32(iLy), Float32(iLz), Val(true), Val(CHARGED))
                    end
                    if UNWRAP
                        TU = eltype(unwrap[1])
                        unwrap[1][j] += TU(du1); unwrap[2][j] += TU(du2); unwrap[3][j] += TU(du3)
                    end
                    if CSVR && Int(CUDA.Const(bath_id)[j]) > 0
                        hm = Float64(sub == Int32(0) ? sc_df.half_mO : sc_df.half_mH)
                        ek = hm * fma(vh1, vh1, fma(vh2, vh2, vh3 * vh3))
                        nc = 1.0
                    end
                    if FIXED
                        bad = !(isfinite(p1) & isfinite(p2) & isfinite(p3))
                    else
                        dx = ClusterPairs._mic(p1 - rx0_c[j], Lx); dy = ClusterPairs._mic(p2 - ry0_c[j], Ly); dz = ClusterPairs._mic(p3 - rz0_c[j], Lz)
                        rt = ClusterPairs._ratio(dx * dx + dy * dy + dz * dz, tb2); rb = max(rb, isfinite(rt) ? Float32(rt) : Inf32)
                        dx = ClusterPairs._mic(p1 - px0_c[j], Lx); dy = ClusterPairs._mic(p2 - py0_c[j], Ly); dz = ClusterPairs._mic(p3 - pz0_c[j], Lz)
                        rp = max(rp, Float32(ClusterPairs._ratio(dx * dx + dy * dy + dz * dz, tp2)))
                    end
                end
            end
        end
    elseif SOLUTE
        idx = (warp_global - n_water_warps) * Int32(32) + lane + Int32(1)
        if idx <= length(sids_c) % Int32
            @inbounds begin
                j = sids_c[idx]
                imj = Float64(sim_c[idx])
                ci = (0.5 * dt64) * imj
                fx_j, fy_j, fz_j, s0_j = _rw_load_force_slot!(Float64, f_ro, j, Val(false))
                s_prev = (DO_B2 && CSVR) ? Float64(scale_arr[1]) : 1.0
                if DO_B2
                    ux = fma(ci, fx_j, s_prev * vx[j]); uy = fma(ci, fy_j, s_prev * vy[j]); uz = fma(ci, fz_j, s_prev * vz[j])
                    vhx = fma(ci, fx_j, ux); vhy = fma(ci, fy_j, uy); vhz = fma(ci, fz_j, uz)
                else
                    vhx = fma(ci, fx_j, vx[j]); vhy = fma(ci, fy_j, vy[j]); vhz = fma(ci, fz_j, vz[j])
                end
                dpx = dt64 * vhx; dpy = dt64 * vhy; dpz = dt64 * vhz
                Lx = sbox[1]; Ly = sbox[2]; Lz = sbox[3]; iLx = sbox[4]; iLy = sbox[5]; iLz = sbox[6]
                px = _rw_wrap_box_fast64(rx[j] + dpx, Lx, iLx)
                py = _rw_wrap_box_fast64(ry[j] + dpy, Ly, iLy)
                pz = _rw_wrap_box_fast64(rz[j] + dpz, Lz, iLz)
                rx[j] = px; ry[j] = py; rz[j] = pz
                vx[j] = vhx; vy[j] = vhy; vz[j] = vhz
                if PACK_POSQ
                    _rw_pack_posq_s0!(posq_cfg, j, s0_j, Float32(px), Float32(py), Float32(pz),
                                      Float32(Lx), Float32(Ly), Float32(Lz),
                                      Float32(iLx), Float32(iLy), Float32(iLz), Val(true), Val(CHARGED))
                end
                if UNWRAP
                    TU = eltype(unwrap[1])
                    unwrap[1][j] += TU(dpx); unwrap[2][j] += TU(dpy); unwrap[3][j] += TU(dpz)
                end
                if CSVR && Int(CUDA.Const(bath_id)[j]) > 0
                    ek = _half_mass_from_inv(imj) * fma(vhx, vhx, fma(vhy, vhy, vhz * vhz))
                    nc = 1.0
                end
                if FIXED
                    bad = !(isfinite(px) & isfinite(py) & isfinite(pz))
                else
                    dx = ClusterPairs._mic(px - rx0_c[j], Lx); dy = ClusterPairs._mic(py - ry0_c[j], Ly); dz = ClusterPairs._mic(pz - rz0_c[j], Lz)
                    rt = ClusterPairs._ratio(dx * dx + dy * dy + dz * dz, tb2); rb = max(rb, isfinite(rt) ? Float32(rt) : Inf32)
                    dx = ClusterPairs._mic(px - px0_c[j], Lx); dy = ClusterPairs._mic(py - py0_c[j], Ly); dz = ClusterPairs._mic(pz - pz0_c[j], Lz)
                    rp = max(rp, Float32(ClusterPairs._ratio(dx * dx + dy * dy + dz * dz, tp2)))
                end
            end
        end
    end
    _reduce_flags_T!(state, flags, rb, rp, bad, lane, Val(FIXED))
    if CSVR
        sd = CuStaticSharedArray(Float64, 2)
        e = _rw_block_sum(ek, sd, 1)
        n = _rw_block_sum(nc, sd, 2)
        if threadIdx().x == 1 && n > 0
            Definitions.@red kacc[1] += e
            Definitions.@red nacc[1] += unsafe_trunc(Int32, n)
        end
    end
    return nothing
end

function _rw_vv_fused_step_mixed_df64_kernel!(
    state, atoms, status, solute_ids, solute_imass, r, v, f, unwrap, geom, dfcfg, thermo,
    flags, ref0, pref0, posq_cfg, tb2::Float64, tp2::Float64,
    ::Val{CSVR}, ::Val{UNWRAP}, ::Val{FIXED}, ::Val{SOLUTE},
    ::Val{PACK_POSQ}, ::Val{CHARGED}
) where {CSVR,UNWRAP,FIXED,SOLUTE,PACK_POSQ,CHARGED}
    return _rw_vv_mixed_df64_body!(
        state, atoms, status, solute_ids, solute_imass, r, v, f, unwrap, geom, dfcfg, thermo,
        flags, ref0, pref0, posq_cfg, tb2, tp2,
        Val(true), Val(CSVR), Val(UNWRAP), Val(FIXED), Val(SOLUTE), Val(PACK_POSQ), Val(CHARGED))
end

function _rw_drift_mixed_df64_kernel!(
    state, atoms, status, solute_ids, solute_imass, r, v, f, unwrap, geom, dfcfg, thermo,
    flags, ref0, pref0, posq_cfg, tb2::Float64, tp2::Float64,
    ::Val{CSVR}, ::Val{UNWRAP}, ::Val{FIXED}, ::Val{SOLUTE},
    ::Val{PACK_POSQ}, ::Val{CHARGED}
) where {CSVR,UNWRAP,FIXED,SOLUTE,PACK_POSQ,CHARGED}
    return _rw_vv_mixed_df64_body!(
        state, atoms, status, solute_ids, solute_imass, r, v, f, unwrap, geom, dfcfg, thermo,
        flags, ref0, pref0, posq_cfg, tb2, tp2,
        Val(false), Val(CSVR), Val(UNWRAP), Val(FIXED), Val(SOLUTE), Val(PACK_POSQ), Val(CHARGED))
end

# Per-step B2 kick + full 48-bit FloatFloat RATTLE for `:mixed` rigid waters (+ optional free solute).
function _rw_baoab_kick_mixed_df64_kernel!(
    state, atoms, status, solute_ids, solute_imass, r, v, f, geom,
    sc_df::RWC.SettleDF64, h_df::RWC.FloatFloat, dt64::Float64, dU, Ekin,
    ::Val{SOLUTE}, ::Val{WRITE_EKIN}, ::Val{TRACK}
) where {SOLUTE,WRITE_EKIN,TRACK}
    _rw_fc_abort_guard!(state, f) && return nothing
    rx_c = CUDA.Const(r[1]); ry_c = CUDA.Const(r[2]); rz_c = CUDA.Const(r[3])
    vx, vy, vz = v
    f_ro = _rw_force_ro(f)
    atoms_c = CUDA.Const(atoms); sids_c = CUDA.Const(solute_ids); sim_c = CUDA.Const(solute_imass)
    sbox = CuStaticSharedArray(Float64, 6)
    tid = threadIdx().x - Int32(1)
    _rw_load_sbox_f64!(sbox, geom, tid)
    nw = length(atoms_c) % Int32
    n_water_warps = (nw + Int32(9)) ÷ Int32(10)
    lane = tid & Int32(31)
    warp_global = ((blockIdx().x - Int32(1)) * blockDim().x + tid) >> Int32(5)
    if warp_global < n_water_warps
        @inbounds begin
            active = lane < Int32(30)
            w_in_warp = active ? ((lane * Int32(11)) >> Int32(5)) : Int32(0)
            sub = active ? (lane - Int32(3) * w_in_warp) : Int32(0)
            L0 = Int32(3) * w_in_warp + Int32(1)
            w = warp_global * Int32(10) + w_in_warp + Int32(1)
            valid = active & (w <= nw)
            j = Int32(1)
            rx_j = 0.0; ry_j = 0.0; rz_j = 0.0
            vx_j = 0.0; vy_j = 0.0; vz_j = 0.0
            fx_j = 0.0f0; fy_j = 0.0f0; fz_j = 0.0f0
            if valid
                ids = atoms_c[w]
                j = sub == Int32(0) ? ids[1] : (sub == Int32(1) ? ids[2] : ids[3])
                rx_j = rx_c[j]; ry_j = ry_c[j]; rz_j = rz_c[j]
                vx_j = vx[j]; vy_j = vy[j]; vz_j = vz[j]
                fx_j, fy_j, fz_j, _ = _rw_load_force_slot!(Float32, f_ro, j, Val(false))
            end
            ox = RWC.shfl_f64(rx_j, L0); oy = RWC.shfl_f64(ry_j, L0); oz = RWC.shfl_f64(rz_j, L0)
            oldx = _rw_local_old_mixed(rx_j, ox, sbox[1], sbox[4], sub)
            oldy = _rw_local_old_mixed(ry_j, oy, sbox[2], sbox[5], sub)
            oldz = _rw_local_old_mixed(rz_j, oz, sbox[3], sbox[6], sub)
            hw_ff = h_df * (sub == Int32(0) ? sc_df.wO : sc_df.wH)
            ux0 = RWC.FloatFloat(vx_j) + hw_ff * fx_j
            uy0 = RWC.FloatFloat(vy_j) + hw_ff * fy_j
            uz0 = RWC.FloatFloat(vz_j) + hw_ff * fz_j
            u1, u2, u3, ok = RWC.rattle_water_warp_df64_s(oldx, oldy, oldz, ux0, uy0, uz0, sc_df, sub, L0)
            if valid
                if sub == Int32(0)
                    status[w] = ok ? Int32(0) : Int32(2)
                    ok || _rw_latch!(state)
                end
                u1_64 = Float64(u1); u2_64 = Float64(u2); u3_64 = Float64(u3)
                vx[j] = u1_64; vy[j] = u2_64; vz[j] = u3_64
                if TRACK
                    Tf = eltype(dU)
                    dU[j] = Tf(Float64(dU[j]) + fma(u1_64, Float64(fx_j), fma(u2_64, Float64(fy_j), u3_64 * Float64(fz_j))))
                end
                if WRITE_EKIN
                    hm = Float64(sub == Int32(0) ? sc_df.half_mO : sc_df.half_mH)
                    Ekin[j] = hm * fma(u1_64, u1_64, fma(u2_64, u2_64, u3_64 * u3_64))
                end
            end
        end
    elseif SOLUTE
        idx = (warp_global - n_water_warps) * Int32(32) + lane + Int32(1)
        if idx <= length(sids_c) % Int32
            @inbounds begin
                j = sids_c[idx]
                imj = Float64(sim_c[idx])
                ci = (0.5 * dt64) * imj
                fxj, fyj, fzj, _ = _rw_load_force_slot!(Float64, f_ro, j, Val(false))
                ux = fma(ci, fxj, vx[j]); uy = fma(ci, fyj, vy[j]); uz = fma(ci, fzj, vz[j])
                vx[j] = ux; vy[j] = uy; vz[j] = uz
                if TRACK
                    Tf = eltype(dU)
                    dU[j] = Tf(Float64(dU[j]) + fma(ux, fxj, fma(uy, fyj, uz * fzj)))
                end
                if WRITE_EKIN
                    Ekin[j] = _half_mass_from_inv(imj) * fma(ux, ux, fma(uy, uy, uz * uz))
                end
            end
        end
    end
    return nothing
end

function _rw_kick_mixed_df64_kernel!(
    state, atoms, status, solute_ids, solute_imass, r, v, f, geom,
    sc_df::RWC.SettleDF64, h_df::RWC.FloatFloat, dt64::Float64, thermo,
    ::Val{CSVR}, ::Val{SOLUTE}, ::Val{REPORT}=Val(true)
) where {CSVR,SOLUTE,REPORT}
    _rw_fc_abort_guard!(state, f) && return nothing
    rx_c = CUDA.Const(r[1]); ry_c = CUDA.Const(r[2]); rz_c = CUDA.Const(r[3])
    vx, vy, vz = v
    f_ro = _rw_force_ro(f)
    atoms_c = CUDA.Const(atoms); sids_c = CUDA.Const(solute_ids); sim_c = CUDA.Const(solute_imass)
    scale, Ekin, kfull, nfull = thermo
    sbox = CuStaticSharedArray(Float64, 6)
    tid = threadIdx().x - Int32(1)
    _rw_load_sbox_f64!(sbox, geom, tid)
    nw = length(atoms_c) % Int32
    n_water_warps = (nw + Int32(9)) ÷ Int32(10)
    lane = tid & Int32(31)
    warp_global = ((blockIdx().x - Int32(1)) * blockDim().x + tid) >> Int32(5)
    ek = 0.0; n = 0.0
    if warp_global < n_water_warps
        @inbounds begin
            active = lane < Int32(30)
            w_in_warp = active ? ((lane * Int32(11)) >> Int32(5)) : Int32(0)
            sub = active ? (lane - Int32(3) * w_in_warp) : Int32(0)
            L0 = Int32(3) * w_in_warp + Int32(1)
            w = warp_global * Int32(10) + w_in_warp + Int32(1)
            valid = active & (w <= nw)
            j = Int32(1)
            rx_j = 0.0; ry_j = 0.0; rz_j = 0.0
            vx_j = 0.0; vy_j = 0.0; vz_j = 0.0
            fx_j = 0.0f0; fy_j = 0.0f0; fz_j = 0.0f0
            if valid
                ids = atoms_c[w]
                j = sub == Int32(0) ? ids[1] : (sub == Int32(1) ? ids[2] : ids[3])
                rx_j = rx_c[j]; ry_j = ry_c[j]; rz_j = rz_c[j]
                vx_j = vx[j]; vy_j = vy[j]; vz_j = vz[j]
                fx_j, fy_j, fz_j, _ = _rw_load_force_slot!(Float32, f_ro, j, Val(false))
            end
            ox = RWC.shfl_f64(rx_j, L0); oy = RWC.shfl_f64(ry_j, L0); oz = RWC.shfl_f64(rz_j, L0)
            oldx = _rw_local_old_mixed(rx_j, ox, sbox[1], sbox[4], sub)
            oldy = _rw_local_old_mixed(ry_j, oy, sbox[2], sbox[5], sub)
            oldz = _rw_local_old_mixed(rz_j, oz, sbox[3], sbox[6], sub)
            hw_ff = h_df * (sub == Int32(0) ? sc_df.wO : sc_df.wH)
            s_ff = CSVR ? RWC.FloatFloat(Float64(scale[1])) : RWC.FloatFloat(1.0f0, 0.0f0)
            ux0 = s_ff * RWC.FloatFloat(vx_j) + hw_ff * fx_j
            uy0 = s_ff * RWC.FloatFloat(vy_j) + hw_ff * fy_j
            uz0 = s_ff * RWC.FloatFloat(vz_j) + hw_ff * fz_j
            u1, u2, u3, ok = RWC.rattle_water_warp_df64_s(oldx, oldy, oldz, ux0, uy0, uz0, sc_df, sub, L0)
            if valid
                if sub == Int32(0)
                    status[w] = ok ? Int32(0) : Int32(2)
                    ok || _rw_latch!(state)
                end
                u1_64 = Float64(u1); u2_64 = Float64(u2); u3_64 = Float64(u3)
                vx[j] = u1_64; vy[j] = u2_64; vz[j] = u3_64
                if CSVR
                    hm = Float64(sub == Int32(0) ? sc_df.half_mO : sc_df.half_mH)
                    e = hm * fma(u1_64, u1_64, fma(u2_64, u2_64, u3_64 * u3_64))
                    Ekin[j] = e; ek = e; n = 1.0
                end
            end
        end
    elseif SOLUTE
        idx = (warp_global - n_water_warps) * Int32(32) + lane + Int32(1)
        if idx <= length(sids_c) % Int32
            @inbounds begin
                j = sids_c[idx]
                imj = Float64(sim_c[idx])
                s = CSVR ? Float64(scale[1]) : 1.0
                ci = (0.5 * dt64) * imj
                fxj, fyj, fzj, _ = _rw_load_force_slot!(Float64, f_ro, j, Val(false))
                ux = fma(ci, fxj, s * vx[j]); uy = fma(ci, fyj, s * vy[j]); uz = fma(ci, fzj, s * vz[j])
                vx[j] = ux; vy[j] = uy; vz[j] = uz
                if CSVR
                    e = _half_mass_from_inv(imj) * fma(ux, ux, fma(uy, uy, uz * uz))
                    Ekin[j] = e; ek = e; n = 1.0
                end
            end
        end
    end
    if CSVR && REPORT
        sd = CuStaticSharedArray(Float64, 2)
        e = _rw_block_sum(ek, sd, 1)
        nb = _rw_block_sum(n, sd, 2)
        if threadIdx().x == 1 && nb > 0
            Definitions.@red kfull[1] += e
            Definitions.@red nfull[1] += unsafe_trunc(Int32, nb)
        end
    end
    return nothing
end
