# Included in ParticleDynamics.DeviceEngine (from WaterLaunchers.jl).
# Unified warp-partitioned Mega-Interstep NVE / single-bath CSVR kernel
# (Water + Stars k=1..4 + Free Solute) for both `Float32` and `:mixed` DF64,
# plus `_can_mega_interstep(run)` eligibility predicate.

@inline function _can_mega_interstep(run)
    engine_config().use_mega_interstep || return false
    rw_fast_path(run) || return false
    T = eltype(run.r[1]); Tf = force_eltype(run)
    (T === Float32 || (T === Float64 && Tf === Float32)) || return false
    rw = _rw_feature_or_nothing(run); rw === nothing && return false
    _rw_use_warp(T, rw.ws, Tf) || return false
    cc = _cc_feature(run); cc === nothing && return false
    cc.ws.general.n == 0 || return false
    th = run.thermostat
    if th isa LangevinData
        return th.scheme == LANGEVIN_BAOAB && !th.track_thermo
    elseif th === nothing
        return true
    elseif th isa CSVRData
        return nbaths(th) == 1 && _cc_vv_fast_ok(run, cc)
    end
    return false
end

@inline function _mega_vv_water_warp!(
    state, w_atoms, w_status, sc_df, r, v, f_ro, unwrap, sbox, ctrl, thermo, list_pack,
    warp_global::Int32, lane::Int32,
    ::Val{CSVR}, ::Val{UNWRAP}, ::Val{FIXED}, ::Val{PACK_POSQ}, ::Val{CHARGED}, ::Val{DF64}
) where {CSVR,UNWRAP,FIXED,PACK_POSQ,CHARGED,DF64}
    T = eltype(r[1]); MIXED = (T === Float64)
    rx, ry, rz = r; vx, vy, vz = v
    atoms_c = CUDA.Const(w_atoms)
    _, _, dtT, dt_df, inv_dt_df, inv_dt32 = ctrl
    bath_id, scale_arr, _, _ = thermo
    _, ref0, pref0, posq_cfg, tb2, tp2 = list_pack
    nw = length(atoms_c) % Int32
    ek = 0.0; nc = 0.0; rb = 0.0f0; rp = 0.0f0; bad = false
    @inbounds begin
        active = lane < Int32(30)
        w_in_warp = active ? ((lane * Int32(11)) >> Int32(5)) : Int32(0)
        sub = active ? (lane - Int32(3) * w_in_warp) : Int32(0)
        L0 = Int32(3) * w_in_warp + Int32(1)
        w = warp_global * Int32(10) + w_in_warp + Int32(1)
        valid = active & (w <= nw)
        j = Int32(1); s0_j = _rw_init_slot(f_ro)
        rx_j = zero(T); ry_j = zero(T); rz_j = zero(T)
        vx_j = zero(T); vy_j = zero(T); vz_j = zero(T)
        fx_j = 0.0f0; fy_j = 0.0f0; fz_j = 0.0f0
        if valid
            ids = atoms_c[w]
            j = sub == Int32(0) ? ids[1] : (sub == Int32(1) ? ids[2] : ids[3])
            rx_j = rx[j]; ry_j = ry[j]; rz_j = rz[j]
            vx_j = vx[j]; vy_j = vy[j]; vz_j = vz[j]
            fx_j, fy_j, fz_j, s0_j = _rw_load_force_slot!(Float32, f_ro, j, Val(false))
        end
        Lx = sbox[1]; Ly = sbox[2]; Lz = sbox[3]; iLx = sbox[4]; iLy = sbox[5]; iLz = sbox[6]
        if MIXED
            ox = RWC.shfl_f64(rx_j, L0); oy = RWC.shfl_f64(ry_j, L0); oz = RWC.shfl_f64(rz_j, L0)
            oldx = _rw_local_old_mixed(rx_j, ox, Lx, iLx, sub)
            oldy = _rw_local_old_mixed(ry_j, oy, Ly, iLy, sub)
            oldz = _rw_local_old_mixed(rz_j, oz, Lz, iLz, sub)
            dw = dt_df * (sub == Int32(0) ? sc_df.wO : sc_df.wH)
            s_prev = CSVR ? RWC.FloatFloat(Float64(scale_arr[1])) : RWC.FloatFloat(1.0f0, 0.0f0)
            vhx = s_prev * RWC.FloatFloat(vx_j) + dw * fx_j
            vhy = s_prev * RWC.FloatFloat(vy_j) + dw * fy_j
            vhz = s_prev * RWC.FloatFloat(vz_j) + dw * fz_j
            p1_raw, p2_raw, p3_raw, du1, du2, du3, dxx, dxy, dxz, ok = _rw_settle_vv_step_mixed(
                ox, oy, oz, oldx, oldy, oldz, vhx, vhy, vhz, dt_df, sc_df, sub, L0)
            if valid
                if sub == Int32(0)
                    w_status[w] = ok ? Int32(0) : Int32(1)
                    ok || _rw_latch!(state)
                end
                if ok
                    vh1 = vhx + dxx * inv_dt_df; vh2 = vhy + dxy * inv_dt_df; vh3 = vhz + dxz * inv_dt_df
                    v1_64 = Float64(vh1.hi) + Float64(vh1.lo); v2_64 = Float64(vh2.hi) + Float64(vh2.lo); v3_64 = Float64(vh3.hi) + Float64(vh3.lo)
                    p1 = _rw_wrap_box_fast64(p1_raw, Lx, iLx); p2 = _rw_wrap_box_fast64(p2_raw, Ly, iLy); p3 = _rw_wrap_box_fast64(p3_raw, Lz, iLz)
                    rx[j] = p1; ry[j] = p2; rz[j] = p3; vx[j] = v1_64; vy[j] = v2_64; vz[j] = v3_64
                    _rw_pack_posq_s0!(posq_cfg, j, s0_j, Float32(p1), Float32(p2), Float32(p3),
                        Float32(Lx), Float32(Ly), Float32(Lz), Float32(iLx), Float32(iLy), Float32(iLz), Val(PACK_POSQ), Val(CHARGED))
                    if UNWRAP
                        TU = eltype(unwrap[1]); unwrap[1][j] += TU(du1); unwrap[2][j] += TU(du2); unwrap[3][j] += TU(du3)
                    end
                    if CSVR && Int(CUDA.Const(bath_id)[j]) > 0
                        hm = Float64(sub == Int32(0) ? sc_df.half_mO : sc_df.half_mH)
                        ek = hm * fma(v1_64, v1_64, fma(v2_64, v2_64, v3_64 * v3_64)); nc = 1.0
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
        else
            uL0 = L0 % UInt32
            ox = CUDA.shfl_sync(0xffffffff, rx_j, uL0); oy = CUDA.shfl_sync(0xffffffff, ry_j, uL0); oz = CUDA.shfl_sync(0xffffffff, rz_j, uL0)
            oldx = _rw_local_old(rx_j, ox, Lx, iLx, sub, Val(DF64))
            oldy = _rw_local_old(ry_j, oy, Ly, iLy, sub, Val(DF64))
            oldz = _rw_local_old(rz_j, oz, Lz, iLz, sub, Val(DF64))
            dw32 = Float32(dtT) * (sub == Int32(0) ? sc_df.wO.hi : sc_df.wH.hi)
            s_prev = CSVR ? Float32(scale_arr[1]) : 1.0f0
            vhx = muladd(dw32, fx_j, s_prev * vx_j); vhy = muladd(dw32, fy_j, s_prev * vy_j); vhz = muladd(dw32, fz_j, s_prev * vz_j)
            p1_raw, p2_raw, p3_raw, du1, du2, du3, dxx, dxy, dxz, ok = _rw_settle_vv_step(
                ox, oy, oz, oldx, oldy, oldz, vhx, vhy, vhz, dt_df, Float32(dtT), sc_df, sub, L0, Val(DF64))
            if valid
                if sub == Int32(0)
                    w_status[w] = ok ? Int32(0) : Int32(1)
                    ok || _rw_latch!(state)
                end
                if ok
                    vh1 = fma(dxx, inv_dt32, vhx); vh2 = fma(dxy, inv_dt32, vhy); vh3 = fma(dxz, inv_dt32, vhz)
                    p1 = _rw_wrap_box(p1_raw, Lx, iLx); p2 = _rw_wrap_box(p2_raw, Ly, iLy); p3 = _rw_wrap_box(p3_raw, Lz, iLz)
                    rx[j] = p1; ry[j] = p2; rz[j] = p3; vx[j] = vh1; vy[j] = vh2; vz[j] = vh3
                    _rw_pack_posq_s0!(posq_cfg, j, s0_j, p1, p2, p3, Lx, Ly, Lz, iLx, iLy, iLz, Val(PACK_POSQ), Val(CHARGED))
                    if UNWRAP
                        unwrap[1][j] += du1; unwrap[2][j] += du2; unwrap[3][j] += du3
                    end
                    if CSVR && Int(CUDA.Const(bath_id)[j]) > 0
                        hm = sub == Int32(0) ? sc_df.half_mO : sc_df.half_mH
                        ek = Float64(hm * muladd(vh1, vh1, muladd(vh2, vh2, vh3 * vh3))); nc = 1.0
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
    end
    return ek, nc, rb, rp, bad
end

@inline function _mega_vv_star_warp!(
    state, cc_pack, r, v, f_ro, unwrap, sbox, ctrl, thermo, list_pack,
    k_deg::Int32, s_off::Int32, n_deg::Int32, local_warp::Int32, lane::Int32,
    ::Val{CSVR}, ::Val{UNWRAP}, ::Val{FIXED}, ::Val{PACK_POSQ}, ::Val{CHARGED}, ::Val{DF64}
) where {CSVR,UNWRAP,FIXED,PACK_POSQ,CHARGED,DF64}
    T = eltype(r[1]); MIXED = (T === Float64)
    rx, ry, rz = r; vx, vy, vz = v
    topo, dsqs, invm, status, _, _ = cc_pack
    c_idx, h1, h2, h3, h4, _ = topo
    d1_sq, d2_sq, d3_sq, d4_sq = dsqs
    inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = invm
    tol, maxiter, dtT, dt_df, inv_dt_df, inv_dt32 = ctrl
    bath_id, scale_arr, _, _ = thermo
    _, ref0, pref0, posq_cfg, tb2, tp2 = list_pack
    ek = 0.0; nc = 0.0; rb = 0.0f0; rp = 0.0f0; bad = false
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
        s_prev = DF64 ? (CSVR ? RWC.FloatFloat(Float64(scale_arr[1])) : RWC.FloatFloat(1.0f0, 0.0f0)) : (CSVR ? Float32(scale_arr[1]) : 1.0f0)
        dw = DF64 ? (dt_df * w_my) : (Float32(dtT) * Float32(w_my))
        vhx = DF64 ? (s_prev * RWC.FloatFloat(vx_j) + dw * fx_j) : fma(dw, fx_j, s_prev * Float32(vx_j))
        vhy = DF64 ? (s_prev * RWC.FloatFloat(vy_j) + dw * fy_j) : fma(dw, fy_j, s_prev * Float32(vy_j))
        vhz = DF64 ? (s_prev * RWC.FloatFloat(vz_j) + dw * fz_j) : fma(dw, fz_j, s_prev * Float32(vz_j))
        trx = DF64 ? (oldx + dt_df * vhx) : fma(Float32(dtT), vhx, oldx)
        try_ = DF64 ? (oldy + dt_df * vhy) : fma(Float32(dtT), vhy, oldy)
        trz = DF64 ? (oldz + dt_df * vhz) : fma(Float32(dtT), vhz, oldz)
        xnx = trx; xny = try_; xnz = trz
        b1x = DF64 ? RWC.shfl_ff(bx, L1) : CUDA.shfl_sync(0xffffffff, Float32(bx), uL1)
        b1y = DF64 ? RWC.shfl_ff(by, L1) : CUDA.shfl_sync(0xffffffff, Float32(by), uL1)
        b1z = DF64 ? RWC.shfl_ff(bz, L1) : CUDA.shfl_sync(0xffffffff, Float32(bz), uL1)
        b2x = k_deg >= Int32(2) ? (DF64 ? RWC.shfl_ff(bx, L2) : CUDA.shfl_sync(0xffffffff, Float32(bx), uL2)) : zV
        b2y = k_deg >= Int32(2) ? (DF64 ? RWC.shfl_ff(by, L2) : CUDA.shfl_sync(0xffffffff, Float32(by), uL2)) : zV
        b2z = k_deg >= Int32(2) ? (DF64 ? RWC.shfl_ff(bz, L2) : CUDA.shfl_sync(0xffffffff, Float32(bz), uL2)) : zV
        b3x = k_deg >= Int32(3) ? (DF64 ? RWC.shfl_ff(bx, L3) : CUDA.shfl_sync(0xffffffff, Float32(bx), uL3)) : zV
        b3y = k_deg >= Int32(3) ? (DF64 ? RWC.shfl_ff(by, L3) : CUDA.shfl_sync(0xffffffff, Float32(by), uL3)) : zV
        b3z = k_deg >= Int32(3) ? (DF64 ? RWC.shfl_ff(bz, L3) : CUDA.shfl_sync(0xffffffff, Float32(bz), uL3)) : zV
        b4x = k_deg == Int32(4) ? (DF64 ? RWC.shfl_ff(bx, L4) : CUDA.shfl_sync(0xffffffff, Float32(bx), uL4)) : zV
        b4y = k_deg == Int32(4) ? (DF64 ? RWC.shfl_ff(by, L4) : CUDA.shfl_sync(0xffffffff, Float32(by), uL4)) : zV
        b4z = k_deg == Int32(4) ? (DF64 ? RWC.shfl_ff(bz, L4) : CUDA.shfl_sync(0xffffffff, Float32(bz), uL4)) : zV
        tol_d = tol * (DF64 ? dsq_my.hi : Float32(dsq_my))
        done = !valid; ok_s = false; it = Int32(0)
        while true
            xcx = DF64 ? RWC.shfl_ff(xnx, L0) : CUDA.shfl_sync(0xffffffff, Float32(xnx), uL0)
            xcy = DF64 ? RWC.shfl_ff(xny, L0) : CUDA.shfl_sync(0xffffffff, Float32(xny), uL0)
            xcz = DF64 ? RWC.shfl_ff(xnz, L0) : CUDA.shfl_sync(0xffffffff, Float32(xnz), uL0)
            dmx = xcx - xnx; dmy = xcy - xny; dmz = xcz - xnz
            r2m = DF64 ? (dmx*dmx + dmy*dmy + dmz*dmz) : fma(dmx, dmx, fma(dmy, dmy, dmz * dmz))
            err = DF64 ? abs((r2m - dsq_my).hi) : abs(r2m - dsq_my)
            st = (Int32(isfinite(err)) << Int32(1)) | Int32(err <= tol_d)
            sta = CUDA.shfl_sync(0xffffffff, st, uL1)
            k_deg >= Int32(2) && (sta &= CUDA.shfl_sync(0xffffffff, st, uL2))
            k_deg >= Int32(3) && (sta &= CUDA.shfl_sync(0xffffffff, st, uL3))
            k_deg == Int32(4) && (sta &= CUDA.shfl_sync(0xffffffff, st, uL4))
            if !done
                if (sta & Int32(2)) == Int32(0); done = true; ok_s = false
                elseif (sta & Int32(1)) != Int32(0); done = true; ok_s = true
                elseif it == maxiter; done = true; ok_s = false; end
            end
            CUDA.vote_any_sync(0xffffffff, !done) || break
            rhsm = DF64 ? (RWC.FloatFloat(0.5f0, 0.0f0) * (dsq_my - r2m)) : (0.5f0 * (dsq_my - r2m))
            if k_deg == Int32(1)
                dj = (wc + w_my) * (DF64 ? (dmx*bx + dmy*by + dmz*bz) : fma(dmx, bx, fma(dmy, by, dmz * bz)))
                okj = DF64 ? (isfinite(dj.hi) & (abs(dj.hi) > 1.0f-30)) : (isfinite(dj) & (abs(dj) > 1.0f-30))
                lm = okj ? (rhsm / dj) : zV
                ok1s = CUDA.shfl_sync(0xffffffff, Int32(okj & (DF64 ? isfinite(lm.hi) : isfinite(lm))), uL1) != Int32(0)
                l1c = DF64 ? RWC.shfl_ff(lm, L1) : CUDA.shfl_sync(0xffffffff, Float32(lm), uL1)
                if !done
                    if !ok1s; done = true; ok_s = false
                    elseif sub == Int32(0); xnx = DF64 ? (xnx + (wc*l1c)*b1x) : fma(wc*l1c, b1x, xnx); xny = DF64 ? (xny + (wc*l1c)*b1y) : fma(wc*l1c, b1y, xny); xnz = DF64 ? (xnz + (wc*l1c)*b1z) : fma(wc*l1c, b1z, xnz)
                    else; wl = w_my * lm; xnx = DF64 ? (xnx - wl*bx) : fma(-wl, bx, xnx); xny = DF64 ? (xny - wl*by) : fma(-wl, by, xny); xnz = DF64 ? (xnz - wl*bz) : fma(-wl, bz, xnz); end
                end
            elseif k_deg == Int32(2)
                j1 = (sub == Int32(1) ? (wc + w_my) : wc) * (DF64 ? (dmx*b1x + dmy*b1y + dmz*b1z) : fma(dmx, b1x, fma(dmy, b1y, dmz * b1z)))
                j2 = (sub == Int32(2) ? (wc + w_my) : wc) * (DF64 ? (dmx*b2x + dmy*b2y + dmz*b2z) : fma(dmx, b2x, fma(dmy, b2y, dmz * b2z)))
                l1, l2, ok2 = DF64 ?
                    _cc_ff_solve2(RWC.shfl_ff(j1, L1), RWC.shfl_ff(j2, L1), RWC.shfl_ff(j1, L2), RWC.shfl_ff(j2, L2), RWC.shfl_ff(rhsm, L1), RWC.shfl_ff(rhsm, L2)) :
                    CC._solve2(CUDA.shfl_sync(0xffffffff, j1, uL1), CUDA.shfl_sync(0xffffffff, j2, uL1),
                               CUDA.shfl_sync(0xffffffff, j1, uL2), CUDA.shfl_sync(0xffffffff, j2, uL2),
                               CUDA.shfl_sync(0xffffffff, rhsm, uL1), CUDA.shfl_sync(0xffffffff, rhsm, uL2))
                if !done
                    if !ok2; done = true; ok_s = false
                    elseif sub == Int32(0)
                        xnx = DF64 ? (xnx + wc*(l1*b1x + l2*b2x)) : fma(wc, fma(l2, b2x, l1*b1x), xnx)
                        xny = DF64 ? (xny + wc*(l1*b1y + l2*b2y)) : fma(wc, fma(l2, b2y, l1*b1y), xny)
                        xnz = DF64 ? (xnz + wc*(l1*b1z + l2*b2z)) : fma(wc, fma(l2, b2z, l1*b1z), xnz)
                    else
                        wl = w_my * (sub == Int32(1) ? l1 : l2)
                        xnx = DF64 ? (xnx - wl*bx) : fma(-wl, bx, xnx); xny = DF64 ? (xny - wl*by) : fma(-wl, by, xny); xnz = DF64 ? (xnz - wl*bz) : fma(-wl, bz, xnz)
                    end
                end
            elseif k_deg == Int32(3)
                ms1 = (sub == Int32(1) ? (wc + w_my) : wc) * (DF64 ? (dmx*b1x + dmy*b1y + dmz*b1z) : fma(dmx, b1x, fma(dmy, b1y, dmz * b1z)))
                ms2 = (sub == Int32(2) ? (wc + w_my) : wc) * (DF64 ? (dmx*b2x + dmy*b2y + dmz*b2z) : fma(dmx, b2x, fma(dmy, b2y, dmz * b2z)))
                ms3 = (sub == Int32(3) ? (wc + w_my) : wc) * (DF64 ? (dmx*b3x + dmy*b3y + dmz*b3z) : fma(dmx, b3x, fma(dmy, b3y, dmz * b3z)))
                lm, ok3 = DF64 ? _cc_warp_solve3_df64(ms1, ms2, ms3, rhsm, L1, L2, L3, sub) : _cc_warp_solve3(ms1, ms2, ms3, rhsm, L1, L2, L3, sub)
                l1c = DF64 ? RWC.shfl_ff(lm, L1) : CUDA.shfl_sync(0xffffffff, Float32(lm), uL1)
                l2c = DF64 ? RWC.shfl_ff(lm, L2) : CUDA.shfl_sync(0xffffffff, Float32(lm), uL2)
                l3c = DF64 ? RWC.shfl_ff(lm, L3) : CUDA.shfl_sync(0xffffffff, Float32(lm), uL3)
                if !done
                    if !ok3; done = true; ok_s = false
                    elseif sub == Int32(0)
                        xnx = DF64 ? (xnx + wc*(l1c*b1x + l2c*b2x + l3c*b3x)) : fma(wc, fma(l3c, b3x, fma(l2c, b2x, l1c*b1x)), xnx)
                        xny = DF64 ? (xny + wc*(l1c*b1y + l2c*b2y + l3c*b3y)) : fma(wc, fma(l3c, b3y, fma(l2c, b2y, l1c*b1y)), xny)
                        xnz = DF64 ? (xnz + wc*(l1c*b1z + l2c*b2z + l3c*b3z)) : fma(wc, fma(l3c, b3z, fma(l2c, b2z, l1c*b1z)), xnz)
                    else
                        wl = w_my * lm
                        xnx = DF64 ? (xnx - wl*bx) : fma(-wl, bx, xnx); xny = DF64 ? (xny - wl*by) : fma(-wl, by, xny); xnz = DF64 ? (xnz - wl*bz) : fma(-wl, bz, xnz)
                    end
                end
            else
                ms1 = (sub == Int32(1) ? (wc + w_my) : wc) * (DF64 ? (dmx*b1x + dmy*b1y + dmz*b1z) : fma(dmx, b1x, fma(dmy, b1y, dmz * b1z)))
                ms2 = (sub == Int32(2) ? (wc + w_my) : wc) * (DF64 ? (dmx*b2x + dmy*b2y + dmz*b2z) : fma(dmx, b2x, fma(dmy, b2y, dmz * b2z)))
                ms3 = (sub == Int32(3) ? (wc + w_my) : wc) * (DF64 ? (dmx*b3x + dmy*b3y + dmz*b3z) : fma(dmx, b3x, fma(dmy, b3y, dmz * b3z)))
                ms4 = (sub == Int32(4) ? (wc + w_my) : wc) * (DF64 ? (dmx*b4x + dmy*b4y + dmz*b4z) : fma(dmx, b4x, fma(dmy, b4y, dmz * b4z)))
                lm, ok4 = DF64 ? _mega_warp_solve4_df64(ms1, ms2, ms3, ms4, rhsm, L1, L2, L3, L4, sub) : _mega_warp_solve4(ms1, ms2, ms3, ms4, rhsm, L1, L2, L3, L4, sub)
                l1c = DF64 ? RWC.shfl_ff(lm, L1) : CUDA.shfl_sync(0xffffffff, Float32(lm), uL1)
                l2c = DF64 ? RWC.shfl_ff(lm, L2) : CUDA.shfl_sync(0xffffffff, Float32(lm), uL2)
                l3c = DF64 ? RWC.shfl_ff(lm, L3) : CUDA.shfl_sync(0xffffffff, Float32(lm), uL3)
                l4c = DF64 ? RWC.shfl_ff(lm, L4) : CUDA.shfl_sync(0xffffffff, Float32(lm), uL4)
                if !done
                    if !ok4; done = true; ok_s = false
                    elseif sub == Int32(0)
                        xnx = DF64 ? (xnx + wc*(l1c*b1x + l2c*b2x + l3c*b3x + l4c*b4x)) : fma(wc, fma(l4c, b4x, fma(l3c, b3x, fma(l2c, b2x, l1c*b1x))), xnx)
                        xny = DF64 ? (xny + wc*(l1c*b1y + l2c*b2y + l3c*b3y + l4c*b4y)) : fma(wc, fma(l4c, b4y, fma(l3c, b3y, fma(l2c, b2y, l1c*b1y))), xny)
                        xnz = DF64 ? (xnz + wc*(l1c*b1z + l2c*b2z + l3c*b3z + l4c*b4z)) : fma(wc, fma(l4c, b4z, fma(l3c, b3z, fma(l2c, b2z, l1c*b1z))), xnz)
                    else
                        wl = w_my * lm
                        xnx = DF64 ? (xnx - wl*bx) : fma(-wl, bx, xnx); xny = DF64 ? (xny - wl*by) : fma(-wl, by, xny); xnz = DF64 ? (xnz - wl*bz) : fma(-wl, bz, xnz)
                    end
                end
            end
            it += Int32(1)
        end
        if valid
            if sub == Int32(0)
                status[i] = ok_s ? Int32(0) : Int32(1)
                ok_s || _rw_latch!(state)
            end
            if ok_s
                if MIXED
                    rb, rp, bad = _cc_warp_store_atom_mixed!(rx, ry, rz, vx, vy, vz, unwrap, ref0, pref0, posq_cfg,
                        Lx, Ly, Lz, iLx, iLy, iLz, tb2, tp2, j, s0_j, ocx, ocy, ocz, xnx, xny, xnz, trx, try_, trz, vhx, vhy, vhz, inv_dt_df,
                        rb, rp, bad, Val(UNWRAP), Val(FIXED), Val(PACK_POSQ), Val(CHARGED))
                elseif DF64
                    rb, rp, bad = _cc_warp_store_atom_df64!(rx, ry, rz, vx, vy, vz, unwrap, ref0, pref0, posq_cfg,
                        Lx, Ly, Lz, iLx, iLy, iLz, tb2, tp2, j, s0_j, ocx, ocy, ocz, xnx, xny, xnz, trx, try_, trz,
                        Float32(vhx), Float32(vhy), Float32(vhz), inv_dt_df,
                        rb, rp, bad, Val(UNWRAP), Val(FIXED), Val(PACK_POSQ), Val(CHARGED))
                else
                    rb, rp, bad = _cc_warp_store_atom!(rx, ry, rz, vx, vy, vz, unwrap, ref0, pref0, posq_cfg,
                        Lx, Ly, Lz, iLx, iLy, iLz, tb2, tp2, j, s0_j, ocx, ocy, ocz, xnx, xny, xnz, trx, try_, trz, vhx, vhy, vhz, inv_dt32,
                        rb, rp, bad, Val(UNWRAP), Val(FIXED), Val(PACK_POSQ), Val(CHARGED))
                end
                if CSVR && Int(CUDA.Const(bath_id)[j]) > 0
                    v1 = Float64(vx[j]); v2 = Float64(vy[j]); v3 = Float64(vz[j])
                    mj = inv(DF64 ? (Float64(w_my.hi) + Float64(w_my.lo)) : Float64(w_my))
                    ek = 0.5 * mj * fma(v1, v1, fma(v2, v2, v3 * v3)); nc = 1.0
                end
            end
        end
    end
    return ek, nc, rb, rp, bad
end

function _mega_vv_fused_step_kernel!(state, w_pack, cc_pack, r, v, f, unwrap, geom, ctrl, thermo, list_pack,
                                     w_counts::NTuple{13,Int32},
                                     ::Val{CSVR}, ::Val{UNWRAP}, ::Val{FIXED},
                                     ::Val{PACK_POSQ}, ::Val{CHARGED}, ::Val{DF64}) where {CSVR,UNWRAP,FIXED,PACK_POSQ,CHARGED,DF64}
    _rw_fc_abort_guard!(state, f) && return nothing
    T = eltype(r[1]); MIXED = (T === Float64)
    f_ro = _rw_force_ro(f)
    sbox = CuStaticSharedArray(T, 6)
    tid = threadIdx().x - Int32(1)
    if MIXED
        _rw_load_sbox_f64!(sbox, geom, tid)
    else
        _rw_load_sbox_f32!(sbox, geom, tid)
    end
    lane = tid & Int32(31)
    warp_global = ((blockIdx().x - Int32(1)) * blockDim().x + tid) >> Int32(5)
    w_w, w1, w2, w3, w4, s1, n1, s2, n2, s3, n3, s4, n4 = w_counts
    ek = 0.0; nc = 0.0; rb = 0.0f0; rp = 0.0f0; bad = false
    if warp_global < w_w
        w_atoms, w_status, sc_df = w_pack
        ek, nc, rb, rp, bad = _mega_vv_water_warp!(state, w_atoms, w_status, sc_df, r, v, f_ro, unwrap, sbox, ctrl, thermo, list_pack,
            warp_global, lane, Val(CSVR), Val(UNWRAP), Val(FIXED), Val(PACK_POSQ), Val(CHARGED), Val(DF64))
    elseif warp_global < w_w + w1
        ek, nc, rb, rp, bad = _mega_vv_star_warp!(state, cc_pack, r, v, f_ro, unwrap, sbox, ctrl, thermo, list_pack,
            Int32(1), s1, n1, warp_global - w_w, lane, Val(CSVR), Val(UNWRAP), Val(FIXED), Val(PACK_POSQ), Val(CHARGED), Val(DF64))
    elseif warp_global < w_w + w1 + w2
        ek, nc, rb, rp, bad = _mega_vv_star_warp!(state, cc_pack, r, v, f_ro, unwrap, sbox, ctrl, thermo, list_pack,
            Int32(2), s2, n2, warp_global - w_w - w1, lane, Val(CSVR), Val(UNWRAP), Val(FIXED), Val(PACK_POSQ), Val(CHARGED), Val(DF64))
    elseif warp_global < w_w + w1 + w2 + w3
        ek, nc, rb, rp, bad = _mega_vv_star_warp!(state, cc_pack, r, v, f_ro, unwrap, sbox, ctrl, thermo, list_pack,
            Int32(3), s3, n3, warp_global - w_w - w1 - w2, lane, Val(CSVR), Val(UNWRAP), Val(FIXED), Val(PACK_POSQ), Val(CHARGED), Val(DF64))
    elseif warp_global < w_w + w1 + w2 + w3 + w4
        ek, nc, rb, rp, bad = _mega_vv_star_warp!(state, cc_pack, r, v, f_ro, unwrap, sbox, ctrl, thermo, list_pack,
            Int32(4), s4, n4, warp_global - w_w - w1 - w2 - w3, lane, Val(CSVR), Val(UNWRAP), Val(FIXED), Val(PACK_POSQ), Val(CHARGED), Val(DF64))
    else
        free_ids_c = CUDA.Const(cc_pack[5]); free_im_c = CUDA.Const(cc_pack[6])
        idx = (warp_global - w_w - w1 - w2 - w3 - w4) * Int32(32) + lane + Int32(1)
        if idx <= length(free_ids_c) % Int32
            rx, ry, rz = r; vx, vy, vz = v
            dtT = ctrl[3]; bath_id, scale_arr, _, _ = thermo
            _, ref0, pref0, posq_cfg, tb2, tp2 = list_pack
            @inbounds begin
                Lx = sbox[1]; Ly = sbox[2]; Lz = sbox[3]; iLx = sbox[4]; iLy = sbox[5]; iLz = sbox[6]
                j = free_ids_c[idx]; imj = T(free_im_c[idx]); dti = dtT * imj
                s_prev = CSVR ? T(scale_arr[1]) : one(T)
                fx_j, fy_j, fz_j, s0_j = _rw_load_force_slot!(T, f_ro, j, Val(false))
                vhx = fma(dti, fx_j, s_prev * vx[j]); vhy = fma(dti, fy_j, s_prev * vy[j]); vhz = fma(dti, fz_j, s_prev * vz[j])
                dpx = dtT * vhx; dpy = dtT * vhy; dpz = dtT * vhz
                p1 = MIXED ? _rw_wrap_box_fast64(rx[j] + dpx, Lx, iLx) : _rw_wrap_box(rx[j] + dpx, Lx, iLx)
                p2 = MIXED ? _rw_wrap_box_fast64(ry[j] + dpy, Ly, iLy) : _rw_wrap_box(ry[j] + dpy, Ly, iLy)
                p3 = MIXED ? _rw_wrap_box_fast64(rz[j] + dpz, Lz, iLz) : _rw_wrap_box(rz[j] + dpz, Lz, iLz)
                rx[j] = p1; ry[j] = p2; rz[j] = p3; vx[j] = vhx; vy[j] = vhy; vz[j] = vhz
                _rw_pack_posq_s0!(posq_cfg, j, s0_j, Float32(p1), Float32(p2), Float32(p3),
                    Float32(Lx), Float32(Ly), Float32(Lz), Float32(iLx), Float32(iLy), Float32(iLz), Val(PACK_POSQ), Val(CHARGED))
                if UNWRAP
                    TU = eltype(unwrap[1]); unwrap[1][j] += TU(dpx); unwrap[2][j] += TU(dpy); unwrap[3][j] += TU(dpz)
                end
                if CSVR && Int(CUDA.Const(bath_id)[j]) > 0
                    ek = 0.5 * inv(Float64(imj)) * fma(Float64(vhx), Float64(vhx), fma(Float64(vhy), Float64(vhy), Float64(vhz) * Float64(vhz)))
                    nc = 1.0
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
    if CSVR
        ek += CUDA.shfl_down_sync(0xffffffff, ek, UInt32(16)); nc += CUDA.shfl_down_sync(0xffffffff, nc, UInt32(16))
        ek += CUDA.shfl_down_sync(0xffffffff, ek, UInt32(8));  nc += CUDA.shfl_down_sync(0xffffffff, nc, UInt32(8))
        ek += CUDA.shfl_down_sync(0xffffffff, ek, UInt32(4));  nc += CUDA.shfl_down_sync(0xffffffff, nc, UInt32(4))
        ek += CUDA.shfl_down_sync(0xffffffff, ek, UInt32(2));  nc += CUDA.shfl_down_sync(0xffffffff, nc, UInt32(2))
        ek += CUDA.shfl_down_sync(0xffffffff, ek, UInt32(1));  nc += CUDA.shfl_down_sync(0xffffffff, nc, UInt32(1))
        if lane == Int32(0) && (ek != 0.0 || nc != 0.0)
            kacc, nacc = thermo[3], thermo[4]
            @inbounds begin
                Definitions.@red kacc[1] += ek
                Definitions.@red nacc[1] += Int32(nc)
            end
        end
    end
    return nothing
end

function enqueue_mega_vv_fused_step!(run, cc::ConstraintClustersFeature;
                                     launch::Bool=true, pack_posq::Bool=false, scatter::Int=0)
    rw = _rw_feature(run); w = rw.ws; cws = cc.ws; s = cws.stars
    T = eltype(run.r[1]); Tf = force_eltype(run); ws = run.neighbors; eng = run.cluster.eng; th = run.thermostat
    MIXED = (T === Float64 && Tf === Float32)
    use_df64 = MIXED || (_rw_settle_mode(T, w, Tf) === :df64) || (_cc_mode(T, cws, Tf) === :df64)
    csvr = th isa CSVRData
    lflags, lref0, lpref0, tb2, tp2, lfixed = _rw_list_args(T, eng)
    u = _rw_unwrap(run); un = u === nothing ? run.r : u
    f_arg = _rw_scatter_arg(run, scatter)
    dtT = T(run.dt); dt64 = Float64(dtT); inv_dt64 = inv(dt64)
    dt_df = RWC.FloatFloat(dt64); inv_dt_df = RWC.FloatFloat(inv_dt64)
    tol_w = MIXED ? max(Float32(cws.tolerance), 1.0f-13) :
            (use_df64 ? max(Float32(cws.tolerance), 1.0f-11) : max(Float32(cws.tolerance), 8.0f0 * eps(Float32)))
    ctrl = (tol_w, cws.maxiter, dtT, dt_df, inv_dt_df, Float32(inv_dt64))
    w_pack = (w.atoms, w.status, RWC.make_settle_df64(w.settle))
    free_ids, free_imass = _solute_free_atoms(rw.solute_ids, rw.solute_imass, cc)
    dsqs = use_df64 ? CC.star_dsq_ff(s) : CC.star_dsq32(s)
    invm = use_df64 ? CC.star_invm_ff(s) : CC.star_invm32(s)
    cc_pack = (CC.star_topo(s), dsqs, invm, cws.status, free_ids, free_imass)
    thermo = csvr ? (th.bath_id, th.scale, th.kacc, th.nacc) : (w.status, lflags, lflags, w.status)
    posq_cfg, charged = _rw_posq_cfg(run, pack_posq)
    list_pack = (lflags, lref0, lpref0, posq_cfg, tb2, tp2)
    nw = length(w.atoms)
    s1, n1 = CC.star_range(s, 1); s2, n2 = CC.star_range(s, 2)
    s3, n3 = CC.star_range(s, 3); s4, n4 = CC.star_range(s, 4)
    nfree = length(free_ids)
    w_w = cld(nw, 10); w1 = cld(n1, 16); w2 = cld(n2, 10); w3 = cld(n3, 8); w4 = cld(n4, 6); wfree = cld(nfree, 32)
    w_counts = (Int32(w_w), Int32(w1), Int32(w2), Int32(w3), Int32(w4),
                Int32(s1), Int32(n1), Int32(s2), Int32(n2), Int32(s3), Int32(n3), Int32(s4), Int32(n4))
    args = (ws.state, w_pack, cc_pack, run.r, run.v, f_arg, un, ws.geom, ctrl, thermo, list_pack, w_counts,
            Val(csvr), Val(u !== nothing), Val(lfixed), Val(pack_posq), Val(charged), Val(use_df64))
    k = use_df64 ? (@cuda launch=false maxregs=RW_MEGA_DF64_MAXREGS NL._device_if_valid!(ws.state, _mega_vv_fused_step_kernel!, args...)) :
                   (@cuda launch=false maxregs=RW_MEGA_MAXREGS NL._device_if_valid!(ws.state, _mega_vv_fused_step_kernel!, args...))
    if launch
        n_warps = w_w + w1 + w2 + w3 + w4 + wfree
        thr, bl = _cc_warp_launch_cfg(k, max(n_warps, 1))
        k(ws.state, _mega_vv_fused_step_kernel!, args...; threads=thr, blocks=bl)
    end
    return nothing
end
