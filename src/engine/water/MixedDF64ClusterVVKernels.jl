# Included in ParticleDynamics.DeviceEngine (from SoluteVVWarpKernels.jl).
# ---- NVE / single-bath CSVR warp DF64 star-cluster + free solute kernels for `:mixed` ----

@inline function _cc_vv_store_atom_mixed!(
    rx, ry, rz, vx, vy, vz, unwrap, ref0, pref0, posq_cfg, bath_id, sbox,
    tb2::Float64, tp2::Float64, j::Int32, s0_j, im_my::Float64,
    ocx::Float64, ocy::Float64, ocz::Float64,
    ohx::RWC.FloatFloat, ohy::RWC.FloatFloat, ohz::RWC.FloatFloat,
    xnx::RWC.FloatFloat, xny::RWC.FloatFloat, xnz::RWC.FloatFloat,
    inv_dt_ff::RWC.FloatFloat, rb::Float32, rp::Float32, bad::Bool,
    ::Val{CSVR}, ::Val{UNWRAP}, ::Val{FIXED}, ::Val{PACK_POSQ}, ::Val{CHARGED}
) where {CSVR,UNWRAP,FIXED,PACK_POSQ,CHARGED}
    Lx = @inbounds sbox[1]; Ly = @inbounds sbox[2]; Lz = @inbounds sbox[3]
    iLx = @inbounds sbox[4]; iLy = @inbounds sbox[5]; iLz = @inbounds sbox[6]
    p1 = _rw_wrap_box_fast64(RWC.ff_add_f64(ocx, xnx), Lx, iLx)
    p2 = _rw_wrap_box_fast64(RWC.ff_add_f64(ocy, xny), Ly, iLy)
    p3 = _rw_wrap_box_fast64(RWC.ff_add_f64(ocz, xnz), Lz, iLz)
    dux = xnx - ohx; duy = xny - ohy; duz = xnz - ohz
    vnx = Float64(dux * inv_dt_ff); vny = Float64(duy * inv_dt_ff); vnz = Float64(duz * inv_dt_ff)
    ek = 0.0; nc = 0.0
    @inbounds begin
        rx[j] = p1; ry[j] = p2; rz[j] = p3
        vx[j] = vnx; vy[j] = vny; vz[j] = vnz
        if PACK_POSQ
            _rw_pack_posq_s0!(posq_cfg, j, s0_j, Float32(p1), Float32(p2), Float32(p3),
                              Float32(Lx), Float32(Ly), Float32(Lz),
                              Float32(iLx), Float32(iLy), Float32(iLz), Val(true), Val(CHARGED))
        end
        if UNWRAP
            TU = eltype(unwrap[1])
            unwrap[1][j] += TU(Float64(dux)); unwrap[2][j] += TU(Float64(duy)); unwrap[3][j] += TU(Float64(duz))
        end
        if CSVR && Int(CUDA.Const(bath_id)[j]) > 0
            ek = _half_mass_from_inv(im_my) * fma(vnx, vnx, fma(vny, vny, vnz * vnz))
            nc = 1.0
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
    return ek, nc, rb, rp, bad
end

@inline function _cc_vv_mixed_warp_body!(
    state, topo, dsqs, invm, status, free_ids, free_imass, im_arr, scalar_im::Float64,
    r, v, f, unwrap, geom, ctrl, thermo, flags, ref0, pref0, posq_cfg,
    tb2::Float64, tp2::Float64, counts_w::NTuple{9,Int32},
    ::Val{DO_B2}, ::Val{CSVR}, ::Val{PER_MASS}, ::Val{UNWRAP}, ::Val{FIXED},
    ::Val{PACK_POSQ}, ::Val{CHARGED}
) where {DO_B2,CSVR,PER_MASS,UNWRAP,FIXED,PACK_POSQ,CHARGED}
    _rw_fc_abort_guard!(state, f) && return nothing
    c_idx = CUDA.Const(topo[1]); h1 = CUDA.Const(topo[2]); h2 = CUDA.Const(topo[3]); h3 = CUDA.Const(topo[4])
    d1_sq = dsqs[1]; d2_sq = dsqs[2]; d3_sq = dsqs[3]
    inv_mc = invm[1]; inv_mh1 = invm[2]; inv_mh2 = invm[3]; inv_mh3 = invm[4]
    rx, ry, rz = r; vx, vy, vz = v
    f_ro = _rw_force_ro(f)
    free_ids_c = CUDA.Const(free_ids); free_im_c = CUDA.Const(free_imass); im_c = CUDA.Const(im_arr)
    tol, maxiter, dt_ff, h_ff, inv_dt_ff, dt64 = ctrl
    bath_id, scale_arr, kacc, nacc = thermo
    s1, n1, s2, n2, s3, n3, w1, w2, w3 = counts_w
    sbox = CuStaticSharedArray(Float64, 6)
    tid = threadIdx().x - Int32(1)
    _rw_load_sbox_f64!(sbox, geom, tid)
    lane = tid & Int32(31)
    warp_global = ((blockIdx().x - Int32(1)) * blockDim().x + tid) >> Int32(5)
    s_prev_64 = (DO_B2 && CSVR) ? Float64(@inbounds scale_arr[1]) : 1.0
    s_prev_ff = RWC.FloatFloat(s_prev_64)
    ek = 0.0; nc = 0.0; rb = 0.0f0; rp = 0.0f0; bad = false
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
            kw = (DO_B2 ? dt_ff : h_ff) * RWC.FloatFloat(im_my)
            vhx = s_prev_ff * RWC.FloatFloat(vx_j) + kw * fx_j
            vhy = s_prev_ff * RWC.FloatFloat(vy_j) + kw * fy_j
            vhz = s_prev_ff * RWC.FloatFloat(vz_j) + kw * fz_j
            b2_my = RWC.ff_dot3(bx, by, bz, bx, by, bz)
            trx = ohx + dt_ff * vhx; try_ = ohy + dt_ff * vhy; trz = ohz + dt_ff * vhz
            xnx, xny, xnz, ok_s = _cc_warp_shake1_df64(trx, try_, trz, bx, by, bz, b2_my, wc, w_my, dsq_my, sub, L0, L1)
            if valid
                if sub == Int32(0)
                    status[i] = ok_s ? Int32(0) : Int32(1)
                    ok_s || _rw_latch!(state)
                end
                if ok_s
                    ek, nc, rb, rp, bad = _cc_vv_store_atom_mixed!(rx, ry, rz, vx, vy, vz, unwrap, ref0, pref0, posq_cfg, bath_id, sbox,
                        tb2, tp2, j, s0_j, im_my, ocx, ocy, ocz, ohx, ohy, ohz, xnx, xny, xnz, inv_dt_ff,
                        rb, rp, bad, Val(CSVR), Val(UNWRAP), Val(FIXED), Val(PACK_POSQ), Val(CHARGED))
                end
            end
        end
    elseif warp_global < w1 + w2
        @inbounds begin
            active = lane < Int32(30)
            g = active ? ((lane * Int32(11)) >> Int32(5)) : Int32(0)
            sub = active ? (lane - Int32(3) * g) : Int32(0)
            L0 = active ? (Int32(3) * g + Int32(1)) : Int32(1); L1 = L0 + Int32(1); L2 = L0 + Int32(2)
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
            kw = (DO_B2 ? dt_ff : h_ff) * RWC.FloatFloat(im_my)
            vhx = s_prev_ff * RWC.FloatFloat(vx_j) + kw * fx_j
            vhy = s_prev_ff * RWC.FloatFloat(vy_j) + kw * fy_j
            vhz = s_prev_ff * RWC.FloatFloat(vz_j) + kw * fz_j
            trx = ohx + dt_ff * vhx; try_ = ohy + dt_ff * vhy; trz = ohz + dt_ff * vhz
            xnx, xny, xnz, ok_s = _cc_warp_shake2_df64(trx, try_, trz, bx, by, bz, wc, w_my, dsq_my, tol, maxiter, valid, true, sub, L0, L1, L2)
            if valid
                if sub == Int32(0)
                    status[i] = ok_s ? Int32(0) : Int32(1)
                    ok_s || _rw_latch!(state)
                end
                if ok_s
                    ek, nc, rb, rp, bad = _cc_vv_store_atom_mixed!(rx, ry, rz, vx, vy, vz, unwrap, ref0, pref0, posq_cfg, bath_id, sbox,
                        tb2, tp2, j, s0_j, im_my, ocx, ocy, ocz, ohx, ohy, ohz, xnx, xny, xnz, inv_dt_ff,
                        rb, rp, bad, Val(CSVR), Val(UNWRAP), Val(FIXED), Val(PACK_POSQ), Val(CHARGED))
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
            kw = (DO_B2 ? dt_ff : h_ff) * RWC.FloatFloat(im_my)
            vhx = s_prev_ff * RWC.FloatFloat(vx_j) + kw * fx_j
            vhy = s_prev_ff * RWC.FloatFloat(vy_j) + kw * fy_j
            vhz = s_prev_ff * RWC.FloatFloat(vz_j) + kw * fz_j
            trx = ohx + dt_ff * vhx; try_ = ohy + dt_ff * vhy; trz = ohz + dt_ff * vhz
            xnx, xny, xnz, ok_s = _cc_warp_shake3_df64(trx, try_, trz, bx, by, bz, wc, w_my, dsq_my, tol, maxiter, valid, true, sub, L0, L1, L2, L3)
            if valid
                if sub == Int32(0)
                    status[i] = ok_s ? Int32(0) : Int32(1)
                    ok_s || _rw_latch!(state)
                end
                if ok_s
                    ek, nc, rb, rp, bad = _cc_vv_store_atom_mixed!(rx, ry, rz, vx, vy, vz, unwrap, ref0, pref0, posq_cfg, bath_id, sbox,
                        tb2, tp2, j, s0_j, im_my, ocx, ocy, ocz, ohx, ohy, ohz, xnx, xny, xnz, inv_dt_ff,
                        rb, rp, bad, Val(CSVR), Val(UNWRAP), Val(FIXED), Val(PACK_POSQ), Val(CHARGED))
                end
            end
        end
    else
        idx = (warp_global - w1 - w2 - w3) * Int32(32) + lane + Int32(1)
        if idx <= length(free_ids_c) % Int32
            @inbounds begin
                j = free_ids_c[idx]; imj = Float64(free_im_c[idx]); ci = (0.5 * dt64) * imj
                fx_j, fy_j, fz_j, s0_j = _rw_load_force_slot!(Float64, f_ro, j, Val(false))
                if DO_B2
                    ux = fma(ci, fx_j, s_prev_64 * vx[j]); uy = fma(ci, fy_j, s_prev_64 * vy[j]); uz = fma(ci, fz_j, s_prev_64 * vz[j])
                    vhx = fma(ci, fx_j, ux); vhy = fma(ci, fy_j, uy); vhz = fma(ci, fz_j, uz)
                else
                    vhx = fma(ci, fx_j, vx[j]); vhy = fma(ci, fy_j, vy[j]); vhz = fma(ci, fz_j, vz[j])
                end
                dpx = dt64 * vhx; dpy = dt64 * vhy; dpz = dt64 * vhz
                Lx = sbox[1]; Ly = sbox[2]; Lz = sbox[3]; iLx = sbox[4]; iLy = sbox[5]; iLz = sbox[6]
                px = _rw_wrap_box_fast64(rx[j] + dpx, Lx, iLx)
                py = _rw_wrap_box_fast64(ry[j] + dpy, Ly, iLy)
                pz = _rw_wrap_box_fast64(rz[j] + dpz, Lz, iLz)
                rx[j] = px; ry[j] = py; rz[j] = pz; vx[j] = vhx; vy[j] = vhy; vz[j] = vhz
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
                    rx0, ry0, rz0 = ref0; px0, py0, pz0 = pref0
                    d1 = ClusterPairs._mic(px - rx0[j], Lx); d2 = ClusterPairs._mic(py - ry0[j], Ly); d3 = ClusterPairs._mic(pz - rz0[j], Lz)
                    rt = ClusterPairs._ratio(d1 * d1 + d2 * d2 + d3 * d3, tb2); rb = max(rb, isfinite(rt) ? Float32(rt) : Inf32)
                    d1 = ClusterPairs._mic(px - px0[j], Lx); d2 = ClusterPairs._mic(py - py0[j], Ly); d3 = ClusterPairs._mic(pz - pz0[j], Lz)
                    rp = max(rp, Float32(ClusterPairs._ratio(d1 * d1 + d2 * d2 + d3 * d3, tp2)))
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

function _cc_vv_fused_step_mixed_warp_kernel!(
    state, topo, dsqs, invm, status, free_ids, free_imass, im_arr, scalar_im::Float64,
    r, v, f, unwrap, geom, ctrl, thermo, flags, ref0, pref0, posq_cfg,
    tb2::Float64, tp2::Float64, counts_w::NTuple{9,Int32},
    csvr::Val, pm::Val, unw::Val, fix::Val, pq::Val, chg::Val
)
    return _cc_vv_mixed_warp_body!(
        state, topo, dsqs, invm, status, free_ids, free_imass, im_arr, scalar_im,
        r, v, f, unwrap, geom, ctrl, thermo, flags, ref0, pref0, posq_cfg, tb2, tp2, counts_w,
        Val(true), csvr, pm, unw, fix, pq, chg)
end

function _cc_vv_drift_mixed_warp_kernel!(
    state, topo, dsqs, invm, status, free_ids, free_imass, im_arr, scalar_im::Float64,
    r, v, f, unwrap, geom, ctrl, thermo, flags, ref0, pref0, posq_cfg,
    tb2::Float64, tp2::Float64, counts_w::NTuple{9,Int32},
    csvr::Val, pm::Val, unw::Val, fix::Val, pq::Val, chg::Val
)
    return _cc_vv_mixed_warp_body!(
        state, topo, dsqs, invm, status, free_ids, free_imass, im_arr, scalar_im,
        r, v, f, unwrap, geom, ctrl, thermo, flags, ref0, pref0, posq_cfg, tb2, tp2, counts_w,
        Val(false), csvr, pm, unw, fix, pq, chg)
end

# Standalone warp-cooperative 48-bit FloatFloat RATTLE kernel for `:mixed` k=1..3 stars.
function _cc_rattle_warp_mixed_df64_kernel!(topo, invm, refs, status, r, v, geom, lcfg,
                                            counts_w::NTuple{9,Int32},
                                            ::Val{SAVE_REF}, ::Val{LATCH}) where {SAVE_REF,LATCH}
    c_idx = CUDA.Const(topo[1]); h1 = CUDA.Const(topo[2]); h2 = CUDA.Const(topo[3]); h3 = CUDA.Const(topo[4])
    inv_mc = invm[1]; inv_mh1 = invm[2]; inv_mh2 = invm[3]; inv_mh3 = invm[4]
    ref_x, ref_y, ref_z = refs
    rx, ry, rz = r; vx, vy, vz = v
    s1, n1, s2, n2, s3, n3, w1, w2, w3 = counts_w
    sbox = CuStaticSharedArray(Float64, 6)
    tid = threadIdx().x - Int32(1)
    _rw_load_sbox_f64!(sbox, geom, tid)
    lane = tid & Int32(31)
    warp_global = ((blockIdx().x - Int32(1)) * blockDim().x + tid) >> Int32(5)
    z = RWC.FloatFloat(0.0f0, 0.0f0)
    if warp_global < w1
        @inbounds begin
            g = lane >> Int32(1); sub = lane & Int32(1)
            L0 = (g << Int32(1)) + Int32(1); L1 = L0 + Int32(1)
            idx = warp_global * Int32(16) + g; valid = idx < n1
            i = valid ? (s1 + idx) : Int32(1)
            j = Int32(1); w_hi = 1.0f0; w_lo = 0.0f0
            rx_j = 0.0; ry_j = 0.0; rz_j = 0.0; vx_j = 0.0; vy_j = 0.0; vz_j = 0.0
            if valid
                if sub == Int32(0); j = c_idx[i]; w_hi, w_lo = _load_ff_pair(inv_mc, i)
                else; j = h1[i]; w_hi, w_lo = _load_ff_pair(inv_mh1, i)
                end
                rx_j = rx[j]; ry_j = ry[j]; rz_j = rz[j]; vx_j = vx[j]; vy_j = vy[j]; vz_j = vz[j]
                if SAVE_REF
                    col = sub + Int32(1)
                    ref_x[i, col] = rx_j; ref_y[i, col] = ry_j; ref_z[i, col] = rz_j
                end
            end
            w_my = RWC.FloatFloat(w_hi, w_lo)
            ocx = RWC.shfl_f64(rx_j, L0); ocy = RWC.shfl_f64(ry_j, L0); ocz = RWC.shfl_f64(rz_j, L0)
            wc = RWC.shfl_ff(w_my, L0)
            bx = sub == Int32(0) ? z : -RWC.mic_f64_to_ff(rx_j, ocx, sbox[1], sbox[4])
            by = sub == Int32(0) ? z : -RWC.mic_f64_to_ff(ry_j, ocy, sbox[2], sbox[5])
            bz = sub == Int32(0) ? z : -RWC.mic_f64_to_ff(rz_j, ocz, sbox[3], sbox[6])
            denom = (wc + w_my) * RWC.ff_dot3(bx, by, bz, bx, by, bz)
            ok1 = isfinite(denom) & (denom > 0.0f0)
            inv_denom = ok1 ? inv(denom) : z
            ux, uy, uz, ok_r = _cc_warp_rattle1_mixed_df64(RWC.FloatFloat(vx_j), RWC.FloatFloat(vy_j), RWC.FloatFloat(vz_j),
                bx, by, bz, wc, w_my, inv_denom, ok1, sub, L0, L1)
            if valid
                if sub == Int32(0)
                    status[i] = ok_r ? Int32(0) : Int32(2)
                    (!ok_r && LATCH) && CC._cc_latch!(lcfg)
                end
                ok_r && (vx[j] = Float64(ux); vy[j] = Float64(uy); vz[j] = Float64(uz))
            end
        end
    elseif warp_global < w1 + w2
        @inbounds begin
            active = lane < Int32(30)
            g = active ? ((lane * Int32(11)) >> Int32(5)) : Int32(0)
            sub = active ? (lane - Int32(3) * g) : Int32(0)
            L0 = active ? (Int32(3) * g + Int32(1)) : Int32(1); L1 = L0 + Int32(1); L2 = L0 + Int32(2)
            idx = (warp_global - w1) * Int32(10) + g; valid = active & (idx < n2)
            i = valid ? (s2 + idx) : Int32(1)
            j = Int32(1); w_hi = 1.0f0; w_lo = 0.0f0
            rx_j = 0.0; ry_j = 0.0; rz_j = 0.0; vx_j = 0.0; vy_j = 0.0; vz_j = 0.0
            if valid
                if sub == Int32(0); j = c_idx[i]; w_hi, w_lo = _load_ff_pair(inv_mc, i)
                elseif sub == Int32(1); j = h1[i]; w_hi, w_lo = _load_ff_pair(inv_mh1, i)
                else; j = h2[i]; w_hi, w_lo = _load_ff_pair(inv_mh2, i)
                end
                rx_j = rx[j]; ry_j = ry[j]; rz_j = rz[j]; vx_j = vx[j]; vy_j = vy[j]; vz_j = vz[j]
                if SAVE_REF
                    col = sub + Int32(1)
                    ref_x[i, col] = rx_j; ref_y[i, col] = ry_j; ref_z[i, col] = rz_j
                end
            end
            w_my = RWC.FloatFloat(w_hi, w_lo)
            ocx = RWC.shfl_f64(rx_j, L0); ocy = RWC.shfl_f64(ry_j, L0); ocz = RWC.shfl_f64(rz_j, L0)
            wc = RWC.shfl_ff(w_my, L0)
            bx = sub == Int32(0) ? z : -RWC.mic_f64_to_ff(rx_j, ocx, sbox[1], sbox[4])
            by = sub == Int32(0) ? z : -RWC.mic_f64_to_ff(ry_j, ocy, sbox[2], sbox[5])
            bz = sub == Int32(0) ? z : -RWC.mic_f64_to_ff(rz_j, ocz, sbox[3], sbox[6])
            b2_my = RWC.ff_dot3(bx, by, bz, bx, by, bz)
            b1x, b1y, b1z = RWC.shfl_ff3(bx, by, bz, L1)
            b2x, b2y, b2z = RWC.shfl_ff3(bx, by, bz, L2)
            a11 = (wc + RWC.shfl_ff(w_my, L1)) * RWC.shfl_ff(b2_my, L1)
            a22 = (wc + RWC.shfl_ff(w_my, L2)) * RWC.shfl_ff(b2_my, L2)
            a12 = wc * RWC.ff_dot3(b1x, b1y, b1z, b2x, b2y, b2z)
            g11, g12, g22, ok_g = _cc_ff_inv_gram2(a11, a12, a22)
            ux, uy, uz, ok_r = _cc_warp_rattle2_invg_df64(RWC.FloatFloat(vx_j), RWC.FloatFloat(vy_j), RWC.FloatFloat(vz_j),
                bx, by, bz, wc, w_my, g11, g12, g22, ok_g, sub, L0, L1, L2)
            if valid
                if sub == Int32(0)
                    status[i] = ok_r ? Int32(0) : Int32(2)
                    (!ok_r && LATCH) && CC._cc_latch!(lcfg)
                end
                ok_r && (vx[j] = Float64(ux); vy[j] = Float64(uy); vz[j] = Float64(uz))
            end
        end
    elseif warp_global < w1 + w2 + w3
        @inbounds begin
            g = lane >> Int32(2); sub = lane & Int32(3)
            L0 = (g << Int32(2)) + Int32(1); L1 = L0 + Int32(1); L2 = L0 + Int32(2); L3 = L0 + Int32(3)
            idx = (warp_global - w1 - w2) * Int32(8) + g; valid = idx < n3
            i = valid ? (s3 + idx) : Int32(1)
            j = Int32(1); w_hi = 1.0f0; w_lo = 0.0f0
            rx_j = 0.0; ry_j = 0.0; rz_j = 0.0; vx_j = 0.0; vy_j = 0.0; vz_j = 0.0
            if valid
                if sub == Int32(0); j = c_idx[i]; w_hi, w_lo = _load_ff_pair(inv_mc, i)
                elseif sub == Int32(1); j = h1[i]; w_hi, w_lo = _load_ff_pair(inv_mh1, i)
                elseif sub == Int32(2); j = h2[i]; w_hi, w_lo = _load_ff_pair(inv_mh2, i)
                else; j = h3[i]; w_hi, w_lo = _load_ff_pair(inv_mh3, i)
                end
                rx_j = rx[j]; ry_j = ry[j]; rz_j = rz[j]; vx_j = vx[j]; vy_j = vy[j]; vz_j = vz[j]
                if SAVE_REF
                    col = sub + Int32(1)
                    ref_x[i, col] = rx_j; ref_y[i, col] = ry_j; ref_z[i, col] = rz_j
                end
            end
            w_my = RWC.FloatFloat(w_hi, w_lo)
            ocx = RWC.shfl_f64(rx_j, L0); ocy = RWC.shfl_f64(ry_j, L0); ocz = RWC.shfl_f64(rz_j, L0)
            wc = RWC.shfl_ff(w_my, L0)
            bx = sub == Int32(0) ? z : -RWC.mic_f64_to_ff(rx_j, ocx, sbox[1], sbox[4])
            by = sub == Int32(0) ? z : -RWC.mic_f64_to_ff(ry_j, ocy, sbox[2], sbox[5])
            bz = sub == Int32(0) ? z : -RWC.mic_f64_to_ff(rz_j, ocz, sbox[3], sbox[6])
            b1x, b1y, b1z = RWC.shfl_ff3(bx, by, bz, L1)
            mr1 = (sub == Int32(1) ? (wc + w_my) : wc) * RWC.ff_dot3(bx, by, bz, b1x, b1y, b1z)
            b2x, b2y, b2z = RWC.shfl_ff3(bx, by, bz, L2)
            mr2 = (sub == Int32(2) ? (wc + w_my) : wc) * RWC.ff_dot3(bx, by, bz, b2x, b2y, b2z)
            b3x, b3y, b3z = RWC.shfl_ff3(bx, by, bz, L3)
            mr3 = (sub == Int32(3) ? (wc + w_my) : wc) * RWC.ff_dot3(bx, by, bz, b3x, b3y, b3z)
            inv1, inv2, inv3, ok_g = _cc_warp_inv_gram3_df64(mr1, mr2, mr3, L1, L2, L3, sub)
            ux, uy, uz, ok_r = _cc_warp_rattle3_invg_df64(RWC.FloatFloat(vx_j), RWC.FloatFloat(vy_j), RWC.FloatFloat(vz_j),
                bx, by, bz, wc, w_my, inv1, inv2, inv3, ok_g, sub, L0, L1, L2, L3)
            if valid
                if sub == Int32(0)
                    status[i] = ok_r ? Int32(0) : Int32(2)
                    (!ok_r && LATCH) && CC._cc_latch!(lcfg)
                end
                ok_r && (vx[j] = Float64(ux); vy[j] = Float64(uy); vz[j] = Float64(uz))
            end
        end
    end
    return nothing
end
