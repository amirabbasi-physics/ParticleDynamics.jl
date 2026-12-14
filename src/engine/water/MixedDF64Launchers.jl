# Included in ParticleDynamics.DeviceEngine (from WaterLaunchers.jl).
# Host launch dispatchers for `:mixed` (`Tr = Float64`, `Tf = Float32`) DF64 warp
# rigid-water and star-cluster kernels.

function _enqueue_rw_drift_mixed_df64!(run, w, rw, th, nw::Int, nsol::Int, sol::Bool,
                                       f_arg, lflags, lref0, lpref0, tb2::Float64, tp2::Float64,
                                       un, has_unwrap::Bool, lfixed::Bool,
                                       bath::Bool, pack_posq::Bool, launch::Bool)
    ws = run.neighbors
    dt64 = Float64(run.dt); inv_dt64 = inv(dt64)
    sc_df = RWC.make_settle_df64(w.settle)
    dfcfg = (sc_df, RWC.FloatFloat(dt64), RWC.FloatFloat(0.5 * dt64), RWC.FloatFloat(inv_dt64), dt64, inv_dt64)
    posq_cfg, charged = _rw_posq_cfg(run, pack_posq)
    if th isa LangevinData
        wdf = _make_water_baoab_mixed_df64(th.wconsts)
        lcfg = (th.gamma, th.noise, th.c64, th.rr64, th.cT, th.rrT, wdf, th.dq, th.dU, th.tags, th.seed)
        args = (ws.state, w.atoms, w.status, rw.solute_ids, rw.solute_imass, run.r, run.v, f_arg, un, ws.geom,
                dfcfg, lcfg, lflags, lref0, lpref0, posq_cfg, tb2, tp2,
                Val(has_unwrap), Val(lfixed), Val(sol), Val(th.track_thermo), Val(wdf.uniform),
                Val(pack_posq), Val(charged))
        k = @cuda launch=false maxregs=RW_WATER_DF64_MAXREGS NL._device_if_valid!(ws.state, _rw_baoab_drift_mixed_df64_kernel!, args...)
        if launch
            thr, bl = _rw_df64_launch_cfg(k, nw, nsol, sol)
            k(ws.state, _rw_baoab_drift_mixed_df64_kernel!, args...; threads=thr, blocks=bl)
        end
        return nothing
    end
    csvr = th isa CSVRData
    csvr && nbaths(th) != 1 && error("Rigid-water fast path: one CSVR bath")
    bid, sc_arr, kacc, nacc = csvr ? (th.bath_id, th.scale, th.kacc, th.nacc) : (w.status, run.r[1], lflags, w.status)
    args = (ws.state, w.atoms, w.status, rw.solute_ids, rw.solute_imass, run.r, run.v, f_arg, un, ws.geom,
            dfcfg, (bid, sc_arr, kacc, nacc), lflags, lref0, lpref0, posq_cfg,
            tb2, tp2, Val(csvr), Val(has_unwrap), Val(lfixed), Val(sol),
            Val(pack_posq), Val(charged))
    k = @cuda launch=false maxregs=RW_WATER_DF64_MAXREGS NL._device_if_valid!(ws.state, _rw_drift_mixed_df64_kernel!, args...)
    if launch
        thr, bl = _rw_df64_launch_cfg(k, nw, nsol, sol)
        k(ws.state, _rw_drift_mixed_df64_kernel!, args...; threads=thr, blocks=bl)
    end
    if csvr && bath
        a2 = _rw_bath_args(run)
        k2 = @cuda launch=false NL._device_if_valid!(ws.state, _csvr_bath_kernel!, a2...)
        launch && k2(ws.state, _csvr_bath_kernel!, a2...; threads=32, blocks=1)
    end
    return nothing
end

function _enqueue_rw_kick_mixed_df64!(run, w, rw, th, nw::Int, nsol::Int, sol::Bool,
                                      advance::Bool, write_ekin::Bool, report::Bool, emit_report::Bool, launch::Bool)
    ws = run.neighbors
    sc_df = RWC.make_settle_df64(w.settle)
    dt64 = Float64(run.dt); h_df = RWC.FloatFloat(0.5 * dt64)
    if th isa LangevinData
        args = (ws.state, w.atoms, w.status, rw.solute_ids, rw.solute_imass, run.r, run.v, run.f, ws.geom,
                sc_df, h_df, dt64, th.dU, th.Ekin, Val(sol), Val(write_ekin), Val(th.track_thermo))
        wk = advance ? NL._device_if_valid_advance! : NL._device_if_valid!
        k = @cuda launch=false maxregs=RW_WATER_DF64_MAXREGS wk(ws.state, _rw_baoab_kick_mixed_df64_kernel!, args...)
        if launch
            thr, bl = _rw_df64_launch_cfg(k, nw, nsol, sol)
            k(ws.state, _rw_baoab_kick_mixed_df64_kernel!, args...; threads=thr, blocks=bl)
        end
        return advance
    end
    csvr = th isa CSVRData
    sc, ek, kf, nf = csvr ? (th.scale, th.Ekin, th.kfull, th.nfull) : (run.r[1], run.r[1], run.r[1], w.status)
    args = (ws.state, w.atoms, w.status, rw.solute_ids, rw.solute_imass, run.r, run.v, run.f, ws.geom,
            sc_df, h_df, dt64, (sc, ek, kf, nf), Val(csvr), Val(sol), Val(report))
    do_rep = csvr && emit_report
    wk = (advance && !do_rep) ? NL._device_if_valid_advance! : NL._device_if_valid!
    k = @cuda launch=false maxregs=RW_WATER_DF64_MAXREGS wk(ws.state, _rw_kick_mixed_df64_kernel!, args...)
    if launch
        thr, bl = _rw_df64_launch_cfg(k, nw, nsol, sol)
        k(ws.state, _rw_kick_mixed_df64_kernel!, args...; threads=thr, blocks=bl)
    end
    if do_rep
        a2 = (th.kfull, th.nfull, th.kinetic)
        wr = advance ? NL._device_if_valid_advance! : NL._device_if_valid!
        k2 = @cuda launch=false wr(ws.state, _csvr_report_kernel!, a2...)
        launch && k2(ws.state, _csvr_report_kernel!, a2...; threads=32, blocks=1)
    end
    return advance
end

function _enqueue_rw_baoab_fused_mixed_df64!(run, w, rw, th, nw::Int, nsol::Int, sol::Bool,
                                             f_arg, un, has_unwrap::Bool, lflags, lref0, lpref0,
                                             tb2::Float64, tp2::Float64, lfixed::Bool,
                                             pack_posq::Bool, launch::Bool)
    ws = run.neighbors
    dt64 = Float64(run.dt); inv_dt64 = inv(dt64)
    sc_df = RWC.make_settle_df64(w.settle)
    dfcfg = (sc_df, RWC.FloatFloat(dt64), RWC.FloatFloat(0.5 * dt64), RWC.FloatFloat(inv_dt64), dt64, inv_dt64)
    wdf = _make_water_baoab_mixed_df64(th.wconsts)
    lcfg = (th.gamma, th.noise, th.c64, th.rr64, th.cT, th.rrT, wdf, th.dq, th.dU, th.tags, th.seed)
    posq_cfg, charged = _rw_posq_cfg(run, pack_posq)
    args = (ws.state, w.atoms, w.status, rw.solute_ids, rw.solute_imass, run.r, run.v, f_arg, un, ws.geom,
            dfcfg, lcfg, lflags, lref0, lpref0, posq_cfg, tb2, tp2,
            Val(has_unwrap), Val(lfixed), Val(sol), Val(th.track_thermo), Val(wdf.uniform),
            Val(pack_posq), Val(charged))
    k = @cuda launch=false maxregs=RW_WATER_DF64_MAXREGS NL._device_if_valid!(ws.state, _rw_baoab_fused_step_mixed_df64_kernel!, args...)
    if launch
        thr, bl = _rw_df64_launch_cfg(k, nw, nsol, sol)
        k(ws.state, _rw_baoab_fused_step_mixed_df64_kernel!, args...; threads=thr, blocks=bl)
    end
    return nothing
end

function _enqueue_rw_vv_fused_mixed_df64!(run, w, rw, nw::Int, nsol::Int, sol::Bool,
                                          csvr::Bool, f_arg, un, has_unwrap::Bool,
                                          bid, sc_arr, kacc, nacc, lflags, lref0, lpref0,
                                          tb2::Float64, tp2::Float64, lfixed::Bool,
                                          pack_posq::Bool, launch::Bool)
    ws = run.neighbors
    dt64 = Float64(run.dt); inv_dt64 = inv(dt64)
    sc_df = RWC.make_settle_df64(w.settle)
    dfcfg = (sc_df, RWC.FloatFloat(dt64), RWC.FloatFloat(0.5 * dt64), RWC.FloatFloat(inv_dt64), dt64, inv_dt64)
    posq_cfg, charged = _rw_posq_cfg(run, pack_posq)
    args = (ws.state, w.atoms, w.status, rw.solute_ids, rw.solute_imass, run.r, run.v, f_arg, un, ws.geom,
            dfcfg, (bid, sc_arr, kacc, nacc), lflags, lref0, lpref0, posq_cfg, tb2, tp2,
            Val(csvr), Val(has_unwrap), Val(lfixed), Val(sol), Val(pack_posq), Val(charged))
    k = @cuda launch=false maxregs=RW_WATER_DF64_MAXREGS NL._device_if_valid!(ws.state, _rw_vv_fused_step_mixed_df64_kernel!, args...)
    if launch
        thr, bl = _rw_df64_launch_cfg(k, nw, nsol, sol)
        k(ws.state, _rw_vv_fused_step_mixed_df64_kernel!, args...; threads=thr, blocks=bl)
    end
    return nothing
end

function _enqueue_cc_baoab_mixed_warp!(run, cws, s, topo, free_ids, free_imass, im_arr, scalar_im::Float64,
                                       f_arg, un, lcfg_cc, lflags, lref0, lpref0, posq_cfg,
                                       tb2::Float64, tp2::Float64, dt64::Float64, inv_dt64::Float64,
                                       do_b2::Bool, launch::Bool, pmv, unw, fix, trk, pqv, chv)
    ws = run.neighbors
    s1, n1 = CC.star_range(s, 1); s2, n2 = CC.star_range(s, 2); s3, n3 = CC.star_range(s, 3)
    w1 = cld(n1, 16); w2 = cld(n2, 10); w3 = cld(n3, 8); wfree = cld(length(free_ids), 32)
    counts_w = (Int32(s1), Int32(n1), Int32(s2), Int32(n2), Int32(s3), Int32(n3), Int32(w1), Int32(w2), Int32(w3))
    tol_w = max(Float32(cws.tolerance), 1.0f-13)
    ctrl_w = (tol_w, cws.maxiter, RWC.FloatFloat(dt64), RWC.FloatFloat(0.5 * dt64), RWC.FloatFloat(inv_dt64), dt64, inv_dt64)
    args = (ws.state, topo, CC.star_dsq_ff(s), CC.star_invm_ff(s), cws.status, free_ids, free_imass, im_arr, scalar_im,
            run.r, run.v, f_arg, un, ws.geom, ctrl_w, lcfg_cc, lflags,
            lref0, lpref0, posq_cfg, tb2, tp2, counts_w, pmv, unw, fix, trk, pqv, chv)
    wk = do_b2 ? _cc_baoab_fused_step_mixed_warp_kernel! : _cc_baoab_drift_mixed_warp_kernel!
    k = @cuda launch=false maxregs=RW_DF64_MAXREGS NL._device_if_valid!(ws.state, wk, args...)
    if launch
        thr, bl = _cc_warp_launch_cfg(k, w1 + w2 + w3 + wfree)
        k(ws.state, wk, args...; threads=thr, blocks=bl)
    end
    return nothing
end
