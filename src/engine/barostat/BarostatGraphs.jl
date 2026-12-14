# Included in ParticleDynamics.DeviceEngine. NPT CUDA graph builders:
#   - MC energy step (`_append_mc_energy_step!`, `capture_mc_step_graph`)
#   - C-rescale virial step (`_append_crescale_virial_step!`, `capture_crescale_virial_graph`)
#   - Zero-host-sync conditional MC attempt DAG (`_append_mc_fast_body!`, `_capture_mc_fast_graph`)
# Both cluster-step builders delegate section setup and conditional/parallel DAG wiring
# to `_cluster_simple_sections` and `_append_cluster_step_dag!` (unified around `StepCaptureOpts`).

# Lightweight MC-energy step graph (step kind 5): runs a normal integration step computing
# forces + total potential energy into `bar.buf[_MC_UOLD]` (via Stream 1's `E_SCALAR` when
# available + `acc[1]` reciprocal mesh energy), while skipping `_observable_partial_kernel_`,
# `_combine_virial!`, `_store_global_virial!`, per-atom mesh energy gather, and constraint virials.
function _compile_mc_step!(run; warm::Bool=true)
    cb = run.cluster; bar = cb.barostat::DeviceMonteCarloBarostat
    ws = run.neighbors; eng = cb.eng
    compile_integration!(run)
    @cuda launch=false NL._device_neighbor_advance_kernel!(ws.state)
    use_scalar = _mc_use_scalar_energy(eng)
    invar_bonded, invar_14 = _mc_invariance_flags(run, cb, bar)
    skip_bonded_e = use_scalar && invar_bonded
    skip_14_e = use_scalar && invar_14
    bonded_e_flag = !skip_bonded_e
    eff_bonded_e = _mc_has_bonded_energy(run) && !skip_bonded_e
    features_after_force!(run; energy=bonded_e_flag, virial=false, launch=false)
    _respa_active(cb) && _compile_respa_kernels!(run, cb)
    _mc_reduce_total_energy!(bar.buf, _MC_UOLD, bar.reduce_scratch, run, cb, ws.geom;
                             state=ws.state, launch=false, skip_bonded_epot=skip_bonded_e)
    early = _has_mesh(cb) && _gather_sets(cb) && !_respa_active(cb)
    if (use_scalar && eff_bonded_e) || (!use_scalar && early)
        @cuda launch=false NL._device_if_valid!(ws.state, _mc_zero_energy_kernel!, run.energy)
    end
    if warm && use_scalar
        # Warm scalar pair/scatter specializations on scratch/non-mutating pass before capture
        in_rlist = _exclusions_within_rlist(run, cb)
        _mc_enqueue_pairs_energy!(eng)
        f_tmp = (bar.f_save[1], bar.f_save[2], bar.f_save[3])
        _mc_enqueue_scatter_energy!(eng, run.r..., cb.q, cb.typ, f_tmp..., bar.Epot_save, run.virial;
                                    add=early, skip_14_energy=skip_14_e, emit_14=true,
                                    in_rlist, static14=cb.static14)
    end
    return nothing
end

function _append_mc_energy_step!(graph::CUDA.CuGraph, deps, run, b;
                                 resume::Integer=0, fast::Bool=false, known::Symbol=:none,
                                 high::Bool=engine_config().mesh_priority, skip_drift::Bool=false,
                                 skip_pack::Bool=false, streams=nothing,
                                 mesh_clear_deps=NL.ConditionalCUDA.CUgraphNode[],
                                 precleared::Bool=false, respa_role::Symbol=:none)
    eng = b.eng; L = eng.list; ws = run.neighbors; r = run.r; th = run.thermostat; geom = ws.geom
    bar = b.barostat::DeviceMonteCarloBarostat
    is_respa = respa_role !== :none && _respa_active(b)
    M = is_respa ? b.mts_interval : 1
    save_f_slow = is_respa && (_has_mesh(b) || b.has_outer_ext)
    early = _has_mesh(b) && _gather_sets(b) && !save_f_slow
    early_slow = save_f_slow && _gather_sets(b)
    sidebath = rw_fast_path(run) && th isa CSVRData && resume == 0
    par_cc = _rw_cc_parallel(run, false, resume)
    cc = par_cc ? _cc_feature(run) : nothing
    opts = StepCaptureOpts(false, (par_cc || skip_drift) && resume == 0, par_cc)
    sections, do_skip_pack = _cluster_simple_sections(run, b; resume, fast, known, skip_drift, skip_pack,
        allow_self_pack=true, sidebath, opts, label="MC step")
    use_scalar = _mc_use_scalar_energy(eng)
    invar_bonded, invar_14 = _mc_invariance_flags(run, b, bar)
    skip_bonded_e = use_scalar && invar_bonded
    skip_14_e = use_scalar && invar_14
    bonded_e_flag = !skip_bonded_e
    has_bonded_e = _mc_has_bonded_energy(run)
    eff_bonded_e = has_bonded_e && bonded_e_flag
    need_zero_e = (use_scalar && eff_bonded_e) || (!use_scalar && early)
    mp = engine_config().mesh_parallel
    overlap_bonded_mc = early && use_scalar && resume == 0 && mp
    in_rlist = _exclusions_within_rlist(run, b)
    overlap_14_mc = overlap_bonded_mc && skip_14_e && fast && b.static14 !== nothing
    use_posq_mesh = fast && do_skip_pack && CP._use_f32_shift_active(eng) && resume == 0
    m_posq = use_posq_mesh ? L.posq : nothing
    m_s6 = (use_posq_mesh && eng.dispersion) ? L.s6 : nothing
    m_bc = use_posq_mesh ? (L.sbcx, L.sbcy, L.sbcz) : nothing
    nblk_e = cld(max(length(run.energy), 1), 256)
    T = eltype(run.f[1])
    pairs_fn = () -> begin
        if need_zero_e && !overlap_bonded_mc
            @cuda threads=256 blocks=nblk_e NL._device_if_valid!(ws.state, _mc_zero_energy_kernel!, run.energy)
        end
        _mc_enqueue_pairs_energy!(eng)
        if !early
            _mc_enqueue_scatter_energy!(eng, r..., b.q, b.typ, run.f..., run.energy, run.virial;
                                        add=false, skip_14_energy=skip_14_e, emit_14=true,
                                        in_rlist, static14=b.static14)
        end
    end
    mesh_fn = !_has_mesh(b) ? nothing : () -> begin
        _mesh_transform!(b, r, true, b.spread_order; geom, virial=false, precleared, posq=m_posq, s6_slot=m_s6, bc=m_bc, concurrent=mp)
        if early
            _mesh_gather!(b, r, run.f, run.energy, false, b.order; geom, set=true, posq=m_posq, s6_slot=m_s6, bc=m_bc)
        elseif early_slow
            _mesh_gather!(b, r, b.f_slow, run.energy, false, b.order; geom, set=true, posq=m_posq, s6_slot=m_s6, bc=m_bc)
        end
        if overlap_bonded_mc
            if eff_bonded_e
                @cuda threads=256 blocks=nblk_e NL._device_if_valid!(ws.state, _mc_zero_energy_kernel!, run.energy)
            end
            features_after_force!(run; energy=bonded_e_flag, virial=false)
            if overlap_14_mc
                _enqueue_exceptions!(eng, r..., b.q, b.typ, run.f..., run.energy, run.virial, false;
                                     trace=false, in_rlist, static14=b.static14, geom)
            end
        end
        nothing
    end
    side_fn = sidebath ? (() -> enqueue_rw_bath!(run)) : nothing
    join_fn = () -> begin
        if early
            _mc_enqueue_scatter_energy!(eng, r..., b.q, b.typ, run.f..., run.energy, run.virial;
                                        add=true, skip_14_energy=skip_14_e, emit_14=!overlap_14_mc,
                                        in_rlist, static14=b.static14)
        elseif _has_mesh(b) && !early_slow
            if save_f_slow
                _enqueue_respa_zero3!(ws, b.f_slow)
                _mesh_gather!(b, r, b.f_slow, run.energy, false, b.order; geom, posq=m_posq, s6_slot=m_s6, bc=m_bc)
            else
                _mesh_gather!(b, r, run.f, run.energy, false, b.order; geom, posq=m_posq, s6_slot=m_s6, bc=m_bc)
            end
        end
        if _has_mesh(b) && !fast
            _kcopy_mesh_order_perm!(b, known === :build)
        end
        overlap_bonded_mc || features_after_force!(run; energy=bonded_e_flag, virial=false)
        if save_f_slow && b.has_outer_ext
            _has_mesh(b) || _enqueue_respa_zero3!(ws, b.f_slow)
            ext = _ext_feature(run)
            ext !== nothing && enqueue_ext_outer!(_run_with_f(run, b.f_slow), ext; energy=true, virial=false, accum_mode=:add)
        end
        _mc_reduce_total_energy!(bar.buf, _MC_UOLD, bar.reduce_scratch, run, b, geom;
                                 state=ws.state, skip_bonded_epot=skip_bonded_e)
        save_f_slow && _enqueue_respa_axpy3!(ws, run.f, b.f_slow, T(M))
        folded = enqueue_kick!(run; advance=quiet_after_kick(run, false),
                               report=!csvr_lazy_report(run), opts)
        _features_after_kick!(run; energy=false, opts)
        folded || NL.advance_device_neighbor_step!(ws)
    end
    post_step_fn = save_f_slow ? (() -> _enqueue_respa_axpy3!(ws, run.f, b.f_slow, T(-(M - 1)))) : nothing
    return _append_cluster_step_dag!(graph, deps, run, sections, pairs_fn, mesh_fn, join_fn, 1, side_fn, nothing;
        high, resume, event=false, fast, par_cc, cc, skip_drift, defer_kick=false,
        do_skip_pack, kick_energy=false, early_mesh_ok=(resume == 0),
        streams, mesh_clear_deps, post_step_fn)
end

"""Capture the lightweight MC-energy step graph (kind 5) for buffered MonteCarloBarostat runs."""
function capture_mc_step_graph(run; resume::Integer=0, high::Bool=engine_config().mesh_priority,
                               warm::Bool=true, respa_role::Symbol=:none)
    cb = run.cluster
    _compile_mc_step!(run; warm)
    CUDA.synchronize()
    graph = CUDA.CuGraph(); streams = NL._GraphCaptureStreams()
    _append_mc_energy_step!(graph, NL.ConditionalCUDA.CUgraphNode[], run, cb; resume, high, streams, respa_role)
    return CUDA.instantiate(graph, (high || _rw_cc_parallel(run, false, resume)) ? GRAPH_FLAGS() : 0)
end

@inline function _crescale_bonded_vtrace_ok(run)
    bar = run.cluster === nothing ? nothing : run.cluster.barostat
    (bar isa DeviceCRescale && bar.mode != _CR_MODE_ISO) && return false
    any(f -> f isa BondFeature, run.features) && return false
    any(f -> f isa ExternalPotentialFeature && !(f.capturable && _ext_provides_vtrace(f.pot)), run.features) && return false
    return any(f -> f isa BondedTermsFeature, run.features)
end

function _compile_crescale_virial!(run; warm::Bool=true)
    cb = run.cluster; eng = cb.eng
    ws = run.neighbors; r = run.r
    early = _has_mesh(cb) && _gather_sets(cb) && !_respa_active(cb)
    use_bvt = _crescale_bonded_vtrace_ok(run)
    compile_integration!(run)
    _respa_active(cb) && _compile_respa_kernels!(run, cb)
    @cuda launch=false NL._device_neighbor_advance_kernel!(ws.state)
    @cuda launch=false _baro_zero_vtr_kernel!(eng.vtrace)
    use_bvt && features_after_force!(run; energy=false, virial=false, vtrace=eng.vtrace, launch=false)
    enqueue_virial_trace_full_sample!(run, cb; launch=false, skip_vbond_rows=use_bvt)
    if warm
        # Precompile trace=true pair & scatter specializations without mutating run.f or vtrace
        f_tmp = (similar(run.f[1]), similar(run.f[2]), similar(run.f[3]))
        CP.enqueue_pairs!(eng, false, Val(false); trace=true)
        CP.enqueue_scatter!(eng, r..., cb.q, f_tmp..., run.energy, run.virial, false; trace=true, add=early)
        CUDA.synchronize()
        foreach(CUDA.unsafe_free!, f_tmp)
        fill!(eng.vtrace, 0.0)
    end
    return nothing
end

function _append_crescale_virial_step!(graph::CUDA.CuGraph, deps, run, cb;
                                       fast::Bool=false, known::Symbol=:none,
                                       high::Bool=engine_config().mesh_priority,
                                       skip_drift::Bool=false, defer_kick::Bool=false,
                                       skip_pack::Bool=false, streams=nothing,
                                       mesh_clear_deps=NL.ConditionalCUDA.CUgraphNode[],
                                       precleared::Bool=false, emit_next_clear::Bool=false,
                                       return_clear::Bool=false, respa_role::Symbol=:none)
    eng = cb.eng; L = eng.list; ws = run.neighbors; r = run.r; th = run.thermostat; geom = ws.geom
    is_respa = respa_role !== :none && _respa_active(cb)
    M = is_respa ? cb.mts_interval : 1
    save_f_slow = is_respa && _has_mesh(cb)
    early = _has_mesh(cb) && _gather_sets(cb) && !save_f_slow
    early_slow = save_f_slow && _gather_sets(cb)
    sidebath = rw_fast_path(run) && th isa CSVRData
    par_cc = _rw_cc_parallel(run, false, 0)
    cc = par_cc ? _cc_feature(run) : nothing
    opts = StepCaptureOpts(false, par_cc || skip_drift, defer_kick || par_cc)
    sections, do_skip_pack = _cluster_simple_sections(run, cb; resume=0, fast, known, skip_drift, skip_pack,
        allow_self_pack=true, sidebath, opts, label="C-rescale virial step")
    in_rlist = _exclusions_within_rlist(run, cb)
    mp = engine_config().mesh_parallel
    overlap_bonded_v = early && mp
    overlap_14_v = overlap_bonded_v && cb.static14 !== nothing && (fast || known === :prune)
    use_bvt = _crescale_bonded_vtrace_ok(run)
    need_pre_vtr = use_bvt || overlap_14_v
    do_clear = emit_next_clear && _can_hidden_grid_clear(cb) && (early || early_slow) && mp
    use_posq_mesh = (fast || known === :prune) && do_skip_pack && CP._use_f32_shift_active(eng)
    m_posq = use_posq_mesh ? L.posq : nothing
    m_s6 = (use_posq_mesh && eng.dispersion) ? L.s6 : nothing
    m_bc = use_posq_mesh ? (L.sbcx, L.sbcy, L.sbcz) : nothing
    T = eltype(run.f[1])
    need_pre_axpy = is_respa && respa_role === :first && !skip_drift
    pre_step_fn = if need_pre_vtr && need_pre_axpy
        () -> begin
            @cuda threads=1 blocks=1 _baro_zero_vtr_kernel!(eng.vtrace)
            _enqueue_respa_axpy3!(ws, run.f, cb.f_slow, T(M - 1))
        end
    elseif need_pre_vtr
        () -> (@cuda threads=1 blocks=1 _baro_zero_vtr_kernel!(eng.vtrace); nothing)
    elseif need_pre_axpy
        () -> _enqueue_respa_axpy3!(ws, run.f, cb.f_slow, T(M - 1))
    else
        nothing
    end
    bonded_vir_fn = () -> begin
        features_after_force!(run; energy=!use_bvt, virial=!use_bvt,
                              vtrace=use_bvt ? eng.vtrace : nothing)
        overlap_14_v && _enqueue_exceptions!(eng, r..., cb.q, cb.typ, run.f..., run.energy, run.virial, false;
                                             trace=true, in_rlist, static14=cb.static14, geom)
        nothing
    end
    pairs_fn = () -> begin
        need_pre_vtr || (@cuda threads=1 blocks=1 _baro_zero_vtr_kernel!(eng.vtrace))
        CP.enqueue_pairs!(eng, false, Val(false); trace=true)
        if !early
            _enqueue_scatter_only!(eng, r..., cb.q, run.f..., run.energy, run.virial, false; add=false, err_state=ws.state, err_sec=Int64(1))
            _enqueue_exceptions!(eng, r..., cb.q, cb.typ, run.f..., run.energy, run.virial, false; trace=true, in_rlist, static14=cb.static14, geom)
        end
    end
    mesh_fn = if !_has_mesh(cb)
        nothing
    elseif do_clear
        tg_fn = () -> begin
            _mesh_transform!(cb, r, true, cb.spread_order; geom, precleared, posq=m_posq, s6_slot=m_s6, bc=m_bc, concurrent=mp)
            if early
                _mesh_gather!(cb, r, run.f, run.energy, false, cb.order; geom, set=true, posq=m_posq, s6_slot=m_s6, bc=m_bc)
            elseif early_slow
                _mesh_gather!(cb, r, cb.f_slow, run.energy, false, cb.order; geom, set=true, posq=m_posq, s6_slot=m_s6, bc=m_bc)
            end
            nothing
        end
        post_fn = overlap_bonded_v ? (() -> (bonded_vir_fn(); nothing)) : nothing
        (tg_fn, post_fn)
    else
        () -> begin
            _mesh_transform!(cb, r, true, cb.spread_order; geom, precleared, posq=m_posq, s6_slot=m_s6, bc=m_bc, concurrent=mp)
            if early
                _mesh_gather!(cb, r, run.f, run.energy, false, cb.order; geom, set=true, posq=m_posq, s6_slot=m_s6, bc=m_bc)
            elseif early_slow
                _mesh_gather!(cb, r, cb.f_slow, run.energy, false, cb.order; geom, set=true, posq=m_posq, s6_slot=m_s6, bc=m_bc)
            end
            overlap_bonded_v && bonded_vir_fn()
            nothing
        end
    end
    side_fn = sidebath ? (() -> enqueue_rw_bath!(run)) : nothing
    join_fn = () -> begin
        if early
            _enqueue_scatter_only!(eng, r..., cb.q, run.f..., run.energy, run.virial, false; add=true, err_state=ws.state, err_sec=Int64(1))
            overlap_14_v || _enqueue_exceptions!(eng, r..., cb.q, cb.typ, run.f..., run.energy, run.virial, false; trace=true, in_rlist, static14=cb.static14, geom)
        elseif _has_mesh(cb) && !early_slow
            if save_f_slow
                _enqueue_respa_zero3!(ws, cb.f_slow)
                _mesh_gather!(cb, r, cb.f_slow, run.energy, false, cb.order; geom, posq=m_posq, s6_slot=m_s6, bc=m_bc)
            else
                _mesh_gather!(cb, r, run.f, run.energy, false, cb.order; geom, posq=m_posq, s6_slot=m_s6, bc=m_bc)
            end
        end
        if _has_mesh(cb)
            _store_trace_virial!(cb; geom)
            if !fast
                _kcopy_mesh_order_perm!(cb, known === :build)
            end
        end
        overlap_bonded_v || bonded_vir_fn()
        if save_f_slow
            _enqueue_respa_axpy3!(ws, run.f, cb.f_slow, one(T))
            enqueue_virial_trace_full_sample!(run, cb; skip_vbond_rows=use_bvt)
            _enqueue_respa_axpy3!(ws, run.f, cb.f_slow, -one(T))
        else
            enqueue_virial_trace_full_sample!(run, cb; skip_vbond_rows=use_bvt)
        end
        folded = enqueue_kick!(run; advance=quiet_after_kick(run, false),
                               report=!csvr_lazy_report(run), opts)
        _features_after_kick!(run; energy=false, opts)
        folded || NL.advance_device_neighbor_step!(ws)
    end
    next_clear_fn = do_clear ? (() -> _mesh_clear!(cb, r; geom)) : nothing
    return _append_cluster_step_dag!(graph, deps, run, sections, pairs_fn, mesh_fn, join_fn, 1, side_fn, nothing;
        high, resume=0, event=false, fast, par_cc, cc, skip_drift, defer_kick,
        do_skip_pack, kick_energy=false, early_mesh_ok=true,
        streams, mesh_clear_deps, next_clear_fn, return_clear, pre_step_fn)
end

"""Lightweight step-before-event virial graph for `DeviceCRescale` when `virial_trace_ok(run)`
is false (e.g. bonded terms / ConstraintClusters / 1-4 corrections): runs the fast `VTRACE`
pair + 1-4 correction kernels (`E=false, trace=true`),
bonded virials (`Val(:vtrace)` or `vbond`), reciprocal mesh virial trace, and molecular virial
subtraction into `bar.buf[_BARO_W]`, while skipping `E=true` 6-component pair virials,
`enqueue_observables!`, per-atom mesh energy gather, and constraint virials."""
function capture_crescale_virial_graph(run; high::Bool=engine_config().mesh_priority,
                                       warm::Bool=true, respa_role::Symbol=:none)
    cb = run.cluster
    _compile_crescale_virial!(run; warm)
    graph = CUDA.CuGraph(); streams = NL._GraphCaptureStreams()
    _append_crescale_virial_step!(graph, NL.ConditionalCUDA.CUgraphNode[], run, cb; high, streams, respa_role)
    return CUDA.instantiate(graph, (high || _rw_cc_parallel(run, false, 0)) ? GRAPH_FLAGS() : 0)
end

_crescale_fast_virial_ok(run, st) = run.cluster !== nothing && !_host_forces(run) &&
    !run.cluster.replace_pairs && run.cluster.tri === nothing && run.cluster.dw2 === nothing &&
    (st.rigid_water === nothing || rw_fast_path(run)) &&
    !any(needs_neighbors, run.features) &&
    !(run.thermostat isa BrownianData && run.thermostat.midpoint)

function _compile_mc_fast!(run, bar::DeviceMonteCarloBarostat)
    cb = run.cluster
    if _mc_oop_eonly_eligible(run, cb, bar)
        return _compile_mc_oop!(run, bar)
    end
    ws = run.neighbors; geom = ws.geom
    eng = cb.eng; L = eng.list
    max_ds = _mc_max_dscale(eng)
    early = _has_mesh(cb) && _gather_sets(cb)
    ccf = _cc_feature(run)
    has_cc = ccf !== nothing
    use_alt = _CP_HAS_ALT_WLIST
    use_alt && CP.ensure_mc_alt_buffers!(L)
    wsave = use_alt ? nothing : _mc_ensure_wlist_save!(bar, L)
    wlive = (L.sciw, L.cjw, L.m8w, L.xidw)
    use_scalar = _mc_use_scalar_energy(eng)
    invar_bonded, _ = _mc_invariance_flags(run, cb, bar)
    skip_bonded_e = use_scalar && invar_bonded
    bonded_e_flag = !skip_bonded_e
    eff_bonded_e = _mc_has_bonded_energy(run) && !skip_bonded_e
    need_epot = !use_scalar || eff_bonded_e
    need_zero_e = (use_scalar && eff_bonded_e) || (!use_scalar && early)
    features_after_force!(run; energy=bonded_e_flag, virial=false, launch=false)
    _respa_active(cb) && _compile_respa_kernels!(run, cb)

    _mc_reduce_total_energy!(bar.buf, _MC_UNEW, bar.reduce_scratch, run, cb, geom;
                             launch=false, skip_bonded_epot=skip_bonded_e)
    @cuda launch=false _mc_save_state_opt_kernel!(bar.r_save..., bar.f_save..., bar.Epot_save, run.r..., run.f..., run.energy, Val(need_epot), Val(need_zero_e))
    @cuda launch=false _mc_save_state_opt_kernel!(run.r..., run.f..., run.energy, bar.r_save..., bar.f_save..., bar.Epot_save, Val(need_epot), Val(false))
    bar.unwrap !== nothing && (@cuda launch=false _mc_copy3_kernel!(bar.unwrap_save..., bar.unwrap...))
    _copy_infl_dev!(bar.G_save, _solver_influence_bufs(cb.solver); launch=false)
    _copy_infl_dev!(bar.dG_save, _solver_influence_bufs(cb.dsolver); launch=false)
    if use_alt
        CP.enqueue_save_live_wlist_to_alt!(L; launch=false)
        CP.enqueue_restore_alt_wlist_to_live!(L; launch=false)
    else
        _mc_copy_wlist!(wsave, wlive, L.counts; launch=false)
        CP.rebuild_split_from_wlist!(L; launch=false)
    end
    @cuda launch=false _mc_propose_fast_kernel!(ws.state, bar.buf, bar.mc_flags, geom, bar.seed, bar.mode,
                                               bar.min_box_cutoff, CP.GEOMETRY_SHRINK, bar.check_grid, max_ds)
    @cuda launch=false _mc_decide_fast_kernel!(bar.buf, bar.mc_flags, bar.pressure_xy, bar.pressure_z,
                                               bar.kT, bar.n_mol, bar.V0, bar.tune)
    @cuda launch=false _mc_restore_geom_kernel!(geom, bar.buf)
    _enqueue_sync_cluster_geom!(eng, geom; launch=false)
    _enqueue_solver_influence!(cb.solver, geom; launch=false, virial_mode=:none)
    _enqueue_disp_influence!(cb.dsolver, geom; launch=false, virial_mode=:none)
    for (coords, wrap) in ((run.r, Val(true)), (bar.unwrap, Val(false)))
        coords === nothing && continue
        length(bar.free_idx) > 0 && (@cuda launch=false _mc_scale_free_kernel!(coords..., bar.free_idx, bar.buf, geom, wrap))
        if bar.waters !== nothing && length(bar.waters[1]) > 0
            @cuda launch=false _mc_scale_water_fast_kernel!(coords..., bar.waters[1], bar.water_f23, bar.buf, geom, wrap)
        end
        length(bar.mol_off) > 1 && (@cuda launch=false _mc_scale_bonded_mol_kernel!(
            coords..., bar.mol_off, bar.mol_atoms, bar.mol_parent, bar.mol_mass_T,
            bar.whole_x, bar.whole_y, bar.whole_z, bar.buf, geom, wrap))
        length(bar.lmol_atom_off) > 1 && _launch_mc_scale_large!(coords, bar, geom, wrap; launch=false)
    end
    if has_cc
        cws = ccf.ws
        cws.stars.n > 0 && (@cuda launch=false CC._save_star_kernel!(CC.star_refs(cws.stars), CC.star_topo(cws.stars), run.r))
        cws.general.n > 0 && (@cuda launch=false CC._save_general_kernel!(CC.gen_refs(cws.general), cws.general.atoms, run.r))
    end
    _aux_mc_save!(run, bar; launch=false)
    _aux_mc_restore!(run, bar; launch=false)
    _aux_mc_scale!(run, bar, geom; launch=false)
    any_pre_mesh(run) && any_aux_dof(run) && features_pre_mesh!(run; launch=false)
    if _respa_active(cb) && cb.has_outer_ext
        ext = _ext_feature(run)
        ext !== nothing && enqueue_ext_outer!(_run_with_f(run, cb.f_slow), ext; energy=false, virial=false, accum_mode=:add, launch=false)
    end
    return nothing
end

"""Append the zero-host-sync conditional MC barostat attempt DAG onto `graph` after `deps`,
returning its terminal node(s). Shared by standalone `_capture_mc_fast_graph` and full-cycle
NPT-MC super-batch graphs."""
function _append_mc_fast_body!(graph::CUDA.CuGraph, deps, run, bar::DeviceMonteCarloBarostat;
                               high::Bool=engine_config().mesh_priority, streams=nothing,
                               defer_scatter::Bool=false)
    if _mc_oop_eonly_eligible(run, run.cluster, bar)
        return _append_mc_oop_body!(graph, deps, run, bar; high, streams, defer_scatter)
    end
    CCm = NL.ConditionalCUDA
    st = streams === nothing ? NL._GraphCaptureStreams() : streams
    ws = run.neighbors; geom = ws.geom; N = length(run.r[1]); nblk = cld(max(N, 1), 256)
    cb = run.cluster; eng = cb.eng; L = eng.list; r = run.r
    max_ds = _mc_max_dscale(eng)
    early = _has_mesh(cb) && _gather_sets(cb)
    ccf = _cc_feature(run)
    has_cc = ccf !== nothing
    is_respa = _respa_active(cb) && (_has_mesh(cb) || cb.has_outer_ext)
    has_acc = has_cc || is_respa
    use_alt = _CP_HAS_ALT_WLIST
    use_alt && CP.ensure_mc_alt_buffers!(L)
    wsave = use_alt ? nothing : _mc_ensure_wlist_save!(bar, L)
    wlive = (L.sciw, L.cjw, L.m8w, L.xidw)
    use_scalar = _mc_use_scalar_energy(eng)
    invar_bonded, invar_14 = _mc_invariance_flags(run, cb, bar)
    skip_bonded_e = use_scalar && invar_bonded
    skip_14_e = use_scalar && invar_14
    bonded_e_flag = !skip_bonded_e
    has_bonded_e = _mc_has_bonded_energy(run)
    eff_bonded_e = has_bonded_e && bonded_e_flag
    need_epot = !use_scalar || eff_bonded_e
    need_zero_e = (use_scalar && eff_bonded_e) || (!use_scalar && early)
    overlap_bonded_mc = early && use_scalar && engine_config().mesh_parallel
    in_rlist = _exclusions_within_rlist(run, cb)
    overlap_14_mc = overlap_bonded_mc && skip_14_e && cb.static14 !== nothing

    h_trial = Ref{CCm.CUgraphConditionalHandle}()
    h_reject = Ref{CCm.CUgraphConditionalHandle}()
    CCm.cuGraphConditionalHandleCreate(h_trial, graph, graph.ctx, UInt32(0), CCm.CU_GRAPH_COND_ASSIGN_DEFAULT)
    CCm.cuGraphConditionalHandleCreate(h_reject, graph, graph.ctx, UInt32(0), CCm.CU_GRAPH_COND_ASSIGN_DEFAULT)
    @cuda launch=false NL._device_set_flag_condition_kernel!(h_trial[], bar.mc_flags, Int32(1))
    @cuda launch=false NL._device_set_flag_condition_kernel!(h_reject[], bar.mc_flags, Int32(2))
    h_accept = Ref{CCm.CUgraphConditionalHandle}()
    if has_acc
        CCm.cuGraphConditionalHandleCreate(h_accept, graph, graph.ctx, UInt32(0), CCm.CU_GRAPH_COND_ASSIGN_DEFAULT)
        @cuda launch=false NL._device_set_flag_condition_kernel!(h_accept[], bar.mc_flags, Int32(3))
    end
    CUDA.synchronize()

    # Node 1: propose fast (zero state mutation on error/fallback; latches DN_MC_FALLBACK if !small_move)
    n_prep = NL._capture_into!(graph, CCm.CUgraphNode[deps...]; streams=st) do
        @cuda threads=1 blocks=1 _mc_propose_fast_kernel!(
            ws.state, bar.buf, bar.mc_flags, geom, bar.seed, bar.mode,
            bar.min_box_cutoff, CP.GEOMETRY_SHRINK, bar.check_grid, max_ds)
        @cuda threads=1 blocks=1 NL._device_set_flag_condition_kernel!(h_trial[], bar.mc_flags, Int32(1))
    end

    # Conditional Node 1: flattened trial DAG inside one owned `trial_graph` (zero nested child graphs inside)
    cond_trial, body_trial = NL._add_conditional_graph_deps!(graph, h_trial[], n_prep)
    trial_graph = CUDA.CuGraph()
    n_save = NL._capture_into!(trial_graph, CCm.CUgraphNode[]; streams=st) do
        @cuda threads=256 blocks=nblk _mc_save_state_opt_kernel!(
            bar.r_save..., bar.f_save..., bar.Epot_save, run.r..., run.f..., run.energy,
            Val(need_epot), Val(need_zero_e))
        bar.unwrap !== nothing && (@cuda threads=256 blocks=nblk _mc_copy3_kernel!(bar.unwrap_save..., bar.unwrap...))
        _enqueue_sync_cluster_geom!(eng, geom)
        _aux_mc_save!(run, bar)
        _aux_mc_scale!(run, bar, geom)
        any_pre_mesh(run) && any_aux_dof(run) && features_pre_mesh!(run)
    end

    # Disjoint molecular buckets scale concurrently after n_save
    scale_deps = CCm.CUgraphNode[]
    nfree = length(bar.free_idx); nbmol = length(bar.mol_off) - 1; nlarge = length(bar.lmol_atom_off) - 1
    nw_atoms = bar.waters === nothing ? 0 : length(bar.waters[1])
    if nfree > 0
        scale_deps = NL._merge_nodes(scale_deps, NL._capture_into!(trial_graph, n_save; streams=st) do
            for (coords, wrap) in ((run.r, Val(true)), (bar.unwrap, Val(false)))
                coords === nothing && continue
                @cuda threads=256 blocks=cld(nfree, 256) _mc_scale_free_kernel!(coords..., bar.free_idx, bar.buf, geom, wrap)
            end
        end)
    end
    if nw_atoms > 0
        scale_deps = NL._merge_nodes(scale_deps, NL._capture_into!(trial_graph, n_save; streams=st) do
            atoms = bar.waters[1]
            for (coords, wrap) in ((run.r, Val(true)), (bar.unwrap, Val(false)))
                coords === nothing && continue
                @cuda threads=128 blocks=cld(nw_atoms, 128) _mc_scale_water_fast_kernel!(
                    coords..., atoms, bar.water_f23, bar.buf, geom, wrap)
            end
        end)
    end
    if nbmol > 0
        scale_deps = NL._merge_nodes(scale_deps, NL._capture_into!(trial_graph, n_save; streams=st) do
            for (coords, wrap) in ((run.r, Val(true)), (bar.unwrap, Val(false)))
                coords === nothing && continue
                @cuda threads=128 blocks=cld(nbmol, 128) _mc_scale_bonded_mol_kernel!(
                    coords..., bar.mol_off, bar.mol_atoms, bar.mol_parent, bar.mol_mass_T,
                    bar.whole_x, bar.whole_y, bar.whole_z, bar.buf, geom, wrap)
            end
        end)
    end
    if nlarge > 0
        scale_deps = NL._merge_nodes(scale_deps, NL._capture_into!(trial_graph, n_save; streams=st) do
            for (coords, wrap) in ((run.r, Val(true)), (bar.unwrap, Val(false)))
                coords === nothing && continue
                _launch_mc_scale_large!(coords, bar, geom, wrap; launch=true)
            end
        end)
    end
    isempty(scale_deps) && (scale_deps = n_save)

    n_wsave = NL._capture_into!(trial_graph, CCm.CUgraphNode[]; streams=st) do
        use_alt ? CP.enqueue_save_live_wlist_to_alt!(L) : _mc_copy_wlist!(wsave, wlive, L.counts)
    end
    pair_deps = NL._merge_nodes(scale_deps, n_wsave)

    # Submit Mesh BEFORE Pairs; decouple `Spread` from `G_save + device_influence!` when supported
    mesh_deps = CCm.CUgraphNode[]
    if _has_mesh(cb)
        infl_deps = CCm.CUgraphNode[]
        if cb.solver !== nothing
            infl_deps = NL._merge_nodes(infl_deps, NL._capture_into!(trial_graph, CCm.CUgraphNode[]; streams=st) do
                _copy_infl_dev!(bar.G_save, _solver_influence_bufs(cb.solver))
                _enqueue_solver_influence!(cb.solver, geom; virial_mode=:none)
            end)
        end
        if cb.dsolver !== nothing
            infl_deps = NL._merge_nodes(infl_deps, NL._capture_into!(trial_graph, CCm.CUgraphNode[]; streams=st) do
                _copy_infl_dev!(bar.dG_save, _solver_influence_bufs(cb.dsolver))
                _enqueue_disp_influence!(cb.dsolver, geom; virial_mode=:none)
            end)
        end
        if _can_hidden_grid_clear(cb)
            sp_nodes = NL._capture_into!(trial_graph, scale_deps; high, streams=st) do
                _mesh_transform!(cb, r, true, cb.spread_order; geom, virial=false, part=:pre_solve, concurrent=true)
            end
            mesh_deps = NL._capture_into!(trial_graph, NL._merge_nodes(sp_nodes, infl_deps); high, streams=st) do
                _mesh_transform!(cb, r, true, cb.spread_order; geom, virial=false, part=:post_solve, concurrent=true)
                early && _mesh_gather!(cb, r, run.f, run.energy, false, cb.order; geom, set=true)
                if overlap_bonded_mc
                    features_after_force!(run; energy=bonded_e_flag, virial=false)
                    if overlap_14_mc
                        _enqueue_exceptions!(eng, r..., cb.q, cb.typ, run.f..., run.energy, run.virial, false;
                                             trace=false, in_rlist, static14=cb.static14, geom)
                    end
                end
                nothing
            end
        else
            mesh_deps = NL._capture_into!(trial_graph, NL._merge_nodes(scale_deps, infl_deps); high, streams=st) do
                _mesh_transform!(cb, r, true, cb.spread_order; geom, virial=false, concurrent=true)
                early && _mesh_gather!(cb, r, run.f, run.energy, false, cb.order; geom, set=true)
                if overlap_bonded_mc
                    features_after_force!(run; energy=bonded_e_flag, virial=false)
                    if overlap_14_mc
                        _enqueue_exceptions!(eng, r..., cb.q, cb.typ, run.f..., run.energy, run.virial, false;
                                             trace=false, in_rlist, static14=cb.static14, geom)
                    end
                end
                nothing
            end
        end
    end

    n_pairs = NL._capture_into!(trial_graph, pair_deps; streams=st) do
        CP._pack_coords!(eng, r..., cb.q)
        CP.enqueue_prune!(eng, r...; mark=false)
        @cuda threads=1 blocks=1 _cluster_error_kernel!(run.neighbors.state, eng.list.counts, Int64(1))
        _mc_enqueue_pairs_energy!(eng)
        if !early
            _mc_enqueue_scatter_energy!(eng, r..., cb.q, cb.typ, run.f..., run.energy, run.virial;
                                        add=false, skip_14_energy=skip_14_e, emit_14=true,
                                        in_rlist, static14=cb.static14)
        end
    end

    tdeps = NL._merge_nodes(n_pairs, mesh_deps)
    NL._capture_into!(trial_graph, tdeps; streams=st) do
        if early
            _mc_enqueue_scatter_energy!(eng, r..., cb.q, cb.typ, run.f..., run.energy, run.virial;
                                        add=true, skip_14_energy=skip_14_e, emit_14=!overlap_14_mc,
                                        in_rlist, static14=cb.static14)
        elseif _has_mesh(cb)
            _mesh_gather!(cb, r, run.f, run.energy, false, cb.order; geom)
        end
        overlap_bonded_mc || features_after_force!(run; energy=bonded_e_flag, virial=false)
        _mc_reduce_total_energy!(bar.buf, _MC_UNEW, bar.reduce_scratch, run, cb, geom;
                                 skip_bonded_epot=skip_bonded_e)
        @cuda threads=1 blocks=1 _mc_decide_fast_kernel!(
            bar.buf, bar.mc_flags, bar.pressure_xy, bar.pressure_z, bar.kT, bar.n_mol, bar.V0, bar.tune)
    end
    NL._add_child_graph!(body_trial, trial_graph, CCm.CUgraphNode[])

    # Node 2: set h_reject (and h_accept if ConstraintClusters or RESPA is active)
    n_setpost = NL._capture_into!(graph, CCm.CUgraphNode[cond_trial]; streams=st) do
        @cuda threads=1 blocks=1 NL._device_set_flag_condition_kernel!(h_reject[], bar.mc_flags, Int32(2))
        has_acc && (@cuda threads=1 blocks=1 NL._device_set_flag_condition_kernel!(h_accept[], bar.mc_flags, Int32(3)))
    end

    # Conditional Node 2: reject restore
    cond_rej, body_rej = NL._add_conditional_graph_deps!(graph, h_reject[], n_setpost)
    NL._add_child_graph!(body_rej, NL.capture_graph() do
        @cuda threads=1 blocks=1 _mc_restore_geom_kernel!(geom, bar.buf)
        _enqueue_sync_cluster_geom!(eng, geom)
        @cuda threads=256 blocks=nblk _mc_save_state_opt_kernel!(
            run.r..., run.f..., run.energy, bar.r_save..., bar.f_save..., bar.Epot_save,
            Val(need_epot), Val(false))
        bar.unwrap !== nothing && (@cuda threads=256 blocks=nblk _mc_copy3_kernel!(bar.unwrap..., bar.unwrap_save...))
        if cb.solver !== nothing && bar.G_save !== nothing
            _copy_infl_dev!(_solver_influence_bufs(cb.solver), bar.G_save)
        elseif cb.solver !== nothing
            _enqueue_solver_influence!(cb.solver, geom; virial_mode=:none)
        end
        if cb.dsolver !== nothing && bar.dG_save !== nothing
            _copy_infl_dev!(_solver_influence_bufs(cb.dsolver), bar.dG_save)
        elseif cb.dsolver !== nothing
            _enqueue_disp_influence!(cb.dsolver, geom; virial_mode=:none)
        end
        if use_alt
            CP.enqueue_restore_alt_wlist_to_live!(L)
        else
            _mc_copy_wlist!(wlive, wsave, L.counts)
            CP.rebuild_split_from_wlist!(L)
        end
        _aux_mc_restore!(run, bar)
        any_pre_mesh(run) && any_aux_dof(run) && features_pre_mesh!(run)
    end, CCm.CUgraphNode[])

    # Conditional Node 3: accept reference refresh (ConstraintClusters and/or RESPA `f_slow`)
    if has_acc
        cond_acc, body_acc = NL._add_conditional_graph_deps!(graph, h_accept[], n_setpost)
        NL._add_child_graph!(body_acc, NL.capture_graph() do
            has_cc && CC.save_reference!(ccf.ws, run.r...)
            if is_respa
                if _has_mesh(cb)
                    if _gather_sets(cb)
                        _mesh_gather!(cb, r, cb.f_slow, run.energy, false, cb.order; geom, set=true)
                    else
                        _enqueue_respa_zero3!(ws, cb.f_slow; guarded=false)
                        _mesh_gather!(cb, r, cb.f_slow, run.energy, false, cb.order; geom, set=false)
                    end
                else
                    _enqueue_respa_zero3!(ws, cb.f_slow; guarded=false)
                end
                if cb.has_outer_ext
                    ext = _ext_feature(run)
                    ext !== nothing && enqueue_ext_outer!(_run_with_f(run, cb.f_slow), ext; energy=false, virial=false, accum_mode=:add)
                end
            end
        end, CCm.CUgraphNode[])
        return CCm.CUgraphNode[cond_rej, cond_acc]
    end
    return CCm.CUgraphNode[cond_rej]
end

"""Capture one single zero-host-sync conditional CUDA graph for a buffered fast-path MC barostat attempt:
  prep (propose fast -> latch DN_MC_FALLBACK on rare need_grid / large move)
  -> cond(trial: [save+scale || influence(virial_mode=:none) || save working list] ->
                 [mesh_transform+gather(energy=false) || pack+prune+pairs] ->
                 scatter/gather + bonded + reduce U_new + decide)
  -> cond(reject: restore geom/r/f/Epot/G/dG/working-list; zero re-pack, zero re-prune, zero Vc)
  -> cond(accept: CC.save_reference!)."""
function _capture_mc_fast_graph(run, bar::DeviceMonteCarloBarostat; high::Bool=engine_config().mesh_priority)
    _compile_mc_fast!(run, bar)
    graph = CUDA.CuGraph(); streams = NL._GraphCaptureStreams()
    _append_mc_fast_body!(graph, NL.ConditionalCUDA.CUgraphNode[], run, bar; high, streams)
    return CUDA.instantiate(graph, high ? GRAPH_FLAGS() : 0)
end
