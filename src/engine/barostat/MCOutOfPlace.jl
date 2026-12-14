# Included in ParticleDynamics.DeviceEngine.
# Out-of-place zero-restore energy-only Monte Carlo barostat fast path (`MCOutOfPlace`):
#   - Proposes trial box into `bar.geom_trial` leaving live `ws.geom`, `run.r`, `run.f`,
#     `bar.unwrap`, `wlive`, `G`, and `dG` completely untouched.
#   - Scales `run.r` -> `bar.r_save` (`r_trial`), computes `G_trial` -> `bar.G_save`
#     (`dG_trial` -> `bar.dG_save`), prunes directly into `wsave` (`wlist_trial`),
#     and overlaps:
#       * Mesh Energy-Only: `Spread(r_trial) + XY_fwd + PencilZ_fwd_energy!(spec, G_trial, acc)`
#         (leaves unscaled forward 3D spectrum in `ws.spec`; skips Bwd Z, Bwd XY, Gather, Bonded, 1-4)
#       * Pairs Energy-Only: `f32shift_energy_only!` (0 forces, 0 `fc` atomics, `maxregs=48`, 0 B spill)
#   - On REJECT (~50%): ZERO kernels, ZERO restore, ZERO conditional reject node!
#   - On ACCEPT (~50%, `cond_acc`): commits `geom_trial`/`r_trial`/`wlist_trial`/`G_trial`,
#     refreshes `unwrap` and `ConstraintClusters` references, and overlaps:
#       * Mesh Backward Reuse: `PencilZ_bwd_from_spec! + XY_bwd + Gather + Bonded + Static14`
#         (reuses forward 3D spectrum already in `ws.spec` — ZERO Spread, ZERO Fwd FFT!)
#       * Pairs Fast Force-Only: `f32shift_fast!` (reusing already-packed `L.posq` & `wlive`) + `Scatter`!

function _mc_propose_oop_kernel!(state, buf, mc_flags, geom, geom_trial, seed::UInt64, mode::Int32,
                                 min_box::Float64, shrink::Float64, check_grid::Bool,
                                 max_dscale::Float64)
    T = eltype(geom)
    @inbounds begin
        mc_flags[Int32(2)] = Int32(0)
        mc_flags[Int32(3)] = Int32(0)
        if state[NL.DN_ERROR] != Int64(0)
            mc_flags[Int32(1)] = Int32(0)
            return nothing
        end
        L1 = Float64(geom[1]); L2 = Float64(geom[2]); L3 = Float64(geom[3])
        Vold, Vnew, T1, T2, T3, L1n, L2n, L3n, u_acc, axis, ok, need_grid =
            _mc_propose_trial(T, L1, L2, L3, buf, seed, mode, min_box, shrink, check_grid)
        s1 = ok ? (L1n / L1) : 1.0
        s2 = ok ? (L2n / L2) : 1.0
        s3 = ok ? (L3n / L3) : 1.0
        small_move = ok && !need_grid && max_dscale > 0.0 &&
                     abs(s1 - 1.0) <= max_dscale &&
                     abs(s2 - 1.0) <= max_dscale &&
                     abs(s3 - 1.0) <= max_dscale
        if small_move
            buf[_MC_BOX_SAVE] = L1; buf[_MC_BOX_SAVE + Int32(1)] = L2; buf[_MC_BOX_SAVE + Int32(2)] = L3
            buf[_MC_VOLD] = Vold
            geom_trial[1] = T1; geom_trial[2] = T2; geom_trial[3] = T3
            buf[_MC_SX] = s1; buf[_MC_SY] = s2; buf[_MC_SZ] = s3
            buf[_MC_VNEW] = Vnew
            buf[_MC_UACC] = u_acc
            buf[_MC_AXIS] = Float64(axis)
            buf[_MC_PROPOSED_OK] = 1.0
            buf[_MC_NEED_GRID] = 0.0
            mc_flags[Int32(1)] = Int32(1)
        else
            state[NL.DN_ERROR] = DN_MC_FALLBACK
            state[NL.DN_VALID] = Int64(0)
            mc_flags[Int32(1)] = Int32(0)
        end
    end
    return nothing
end

function _mc_commit_geom_kernel!(geom, geom_trial)
    @inbounds begin
        geom[1] = geom_trial[1]
        geom[2] = geom_trial[2]
        geom[3] = geom_trial[3]
    end
    return nothing
end

# Exact Float64 self-energy constant matching `_scatter_scalar_kernel!` (`SlotPackScatter.jl:368-375`).
function _mc_self_energy_const(eng::CP.ClusterPairEngine{T}, q) where {T}
    e_self = 0.0
    if eng.coulomb && q !== nothing
        hc = Float64(T(0.5) * eng.coul.C * eng.selfc)
        qh = Array(q)
        s = 0.0
        @inbounds for qi in qh
            qf = Float64(qi)
            s += qf * qf
        end
        e_self -= hc * s
    end
    if eng.dispersion
        hd = Float64(T(0.5) * eng.dselfc)
        L = eng.list
        perm_h = Array(L.perm)
        s6_h = Array(L.s6)
        ns_live = min(length(perm_h), Int(Array(L.counts)[CP.CL_NS]) * (CP.list_c_size(eng) == 4 ? CP.SUPER_C4 : CP.SUPER))
        s = 0.0
        @inbounds for k in 1:ns_live
            if perm_h[k] != Int32(0)
                s6f = Float64(s6_h[k])
                s += s6f * s6f
            end
        end
        e_self += hd * s
    end
    return e_self
end

@inline _mc_oop_G_live(s) = s === nothing ? nothing : (_solver_is_bcc(s) ? s.ws.green_packed : s.ws.G)
@inline _mc_oop_G_save(s, gs) = (s === nothing || gs === nothing) ? nothing : (_solver_is_bcc(s) && gs isa Tuple ? gs[4] : gs)

function _mc_oop_eonly_eligible(run, cb::ClusterBackend, bar::DeviceMonteCarloBarostat)
    eng = cb.eng
    (bar.mode == _MC_MODE_ANISO || bar.mode == _MC_MODE_TRICLINIC) && return false
    (cb.replace_pairs || cb.tri !== nothing || cb.dw2 !== nothing || eng.list.triclinic) && return false
    _aux_any_scales_in_mc(run) && return false
    eltype(run.r[1]) === eltype(eng.list.geom) || return false
    _mc_use_scalar_energy(eng) || return false
    CP._can_f32shift_mc_fast(eng) || return false
    # External potentials are eligible when volume-invariant OR capturable scalar-energy providers.
    for f in run.features
        if f isa ExternalPotentialFeature && !_mc_ext_oop_ok(f)
            return false
        end
    end
    ext_scalar = _mc_ext_needs_scalar_trial(run)
    invar_bonded, invar_14 = _mc_invariance_flags(run, cb, bar)
    has_nonext_bonded = any(_mc_is_bonded_feature, run.features)
    bonded_ok = ext_scalar !== nothing ? (!has_nonext_bonded || invar_bonded) : (!_mc_has_bonded_energy(run) || invar_bonded)
    c = eng.corrections
    in_rlist = _exclusions_within_rlist(run, cb)
    need_c, need_l = _has_active_exceptions(eng, cb.q, in_rlist)
    need_cshift = c !== nothing && c.coul_shift !== nothing && eng.coul.eshift != zero(eltype(eng.list.geom))
    no_14 = !need_c && !need_l && !need_cshift
    exc_ok = invar_14 || no_14
    (bonded_ok && exc_ok) || return false
    if _has_mesh(cb)
        _mesh_can_split_mc(cb) || return false
        cb.solver !== nothing && bar.G_save === nothing && return false
        cb.dsolver !== nothing && bar.dG_save === nothing && return false
    end
    return true
end

function _compile_mc_oop!(run, bar::DeviceMonteCarloBarostat)
    ws = run.neighbors; geom = ws.geom; gt = bar.geom_trial
    cb = run.cluster; eng = cb.eng; L = eng.list
    max_ds = _mc_max_dscale(eng)
    ccf = _cc_feature(run); has_cc = ccf !== nothing
    if _CP_HAS_ALT_WLIST
        CP.ensure_mc_alt_buffers!(L)
        CP.enqueue_commit_alt_wlist!(L; flag=bar.mc_flags, flag_idx=Int32(6), launch=false)
    end
    wsave = _CP_HAS_ALT_WLIST ? nothing : _mc_ensure_wlist_save!(bar, L)
    wlive = (L.sciw, L.cjw, L.m8w, L.xidw)
    G_live = _mc_oop_G_live(cb.solver); G_save_arg = _mc_oop_G_save(cb.solver, bar.G_save)
    dG_live = _mc_oop_G_live(cb.dsolver); dG_save_arg = _mc_oop_G_save(cb.dsolver, bar.dG_save)

    _mc_reduce_total_energy!(bar.buf, _MC_UNEW, bar.reduce_scratch, run, cb, gt;
                             launch=false, skip_bonded_epot=true)
    @cuda launch=false _mc_copy3_kernel!(bar.r_save..., run.r...)
    @cuda launch=false _mc_commit_geom_kernel!(geom, gt)
    @cuda launch=false _mc_mark_prune_box_kernel!(bar.buf, geom)
    @cuda launch=false _mc_disp_pass1_kernel!(bar.reduce_scratch, bar.mc_flags, bar.r_save..., L.px0, L.py0, L.pz0, bar.buf, gt)
    @cuda launch=false _mc_check_prune_margin_kernel!(bar.buf, bar.mc_flags, bar.reduce_scratch, Int32(1), gt, Float64(eng.rmax), Float64(eng.prune_buffer))
    if _CP_HAS_ALT_WLIST
        @cuda launch=false _mc_oop_commit_alt_kernel!(
            ws.state, bar.buf, bar.mc_flags, geom, gt, run.r..., bar.r_save...,
            L.counts, G_live, G_save_arg, dG_live, dG_save_arg, run.f..., Val(false))
        @cuda launch=false _mc_oop_commit_alt_kernel!(
            ws.state, bar.buf, bar.mc_flags, geom, gt, run.r..., bar.r_save...,
            L.counts, G_live, G_save_arg, dG_live, dG_save_arg, run.f..., Val(true))
    else
        @cuda launch=false _mc_oop_commit_fused_kernel!(
            ws.state, geom, gt, run.r..., bar.r_save..., wlive..., wsave...,
            L.counts, G_live, G_save_arg, dG_live, dG_save_arg, run.f..., Val(false))
        @cuda launch=false _mc_oop_commit_fused_kernel!(
            ws.state, geom, gt, run.r..., bar.r_save..., wlive..., wsave...,
            L.counts, G_live, G_save_arg, dG_live, dG_save_arg, run.f..., Val(true))
        _mc_copy_wlist!(wlive, wsave, L.counts; launch=false)
        CP.rebuild_split_from_wlist!(L; launch=false)
    end
    @cuda launch=false _mc_zero_ext_scalar_kernel!(bar.E_ext_scalar)
    @cuda launch=false _mc_add_ext_scalar_kernel!(bar.buf, _MC_UNEW, bar.E_ext_scalar)
    (G_live !== nothing && G_save_arg !== nothing) && (@cuda launch=false _mc_copy_vec_kernel!(G_live, G_save_arg))
    (dG_live !== nothing && dG_save_arg !== nothing) && (@cuda launch=false _mc_copy_vec_kernel!(dG_live, dG_save_arg))
    @cuda launch=false _mc_propose_oop_v2_kernel!(ws.state, bar.buf, bar.mc_flags, geom, gt, bar.seed, bar.mode,
                                                  bar.min_box_cutoff, CP.GEOMETRY_SHRINK, bar.check_grid, max_ds)
    @cuda launch=false _mc_decide_oop_pred_kernel!(bar.buf, bar.mc_flags, bar.pressure_xy, bar.pressure_z,
                                                   bar.kT, bar.n_mol, bar.V0, bar.tune)
    cb.solver === nothing || _enqueue_solver_influence!(cb.solver, gt; launch=false, virial_mode=:none, G_out=G_save_arg)
    cb.dsolver === nothing || _enqueue_disp_influence!(cb.dsolver, gt; launch=false, virial_mode=:none, G_out=dG_save_arg)
    posq_cfg, charged = _rw_posq_cfg(run, true)
    length(bar.free_idx) > 0 && (@cuda launch=false _mc_scale_free_oop_pred_kernel!(
        bar.mc_flags, bar.r_save..., run.r..., bar.free_idx, bar.buf, gt, posq_cfg, Val(true), Val(true), Val(charged)))
    if bar.waters !== nothing && length(bar.waters[1]) > 0
        @cuda launch=false _mc_scale_water_oop_pred_kernel!(
            bar.mc_flags, bar.r_save..., run.r..., bar.waters[1], bar.water_f23, bar.buf, gt,
            posq_cfg, Val(true), Val(true), Val(charged))
    end
    length(bar.mol_off) > 1 && (@cuda launch=false _mc_scale_bonded_mol_oop_pred_kernel!(
        bar.mc_flags, bar.r_save..., run.r..., bar.mol_off, bar.mol_atoms, bar.mol_parent, bar.mol_mass_T,
        bar.whole_x, bar.whole_y, bar.whole_z, bar.buf, gt, posq_cfg, Val(true), Val(true), Val(charged)))
    if length(bar.lmol_atom_off) > 1
        _launch_mc_scale_large_oop!(bar.r_save, run.r, bar, gt, Val(true); launch=false)
        @cuda launch=false _mc_pack_lmol_posq_pred_kernel!(bar.mc_flags, posq_cfg, bar.r_save..., bar.lmol_atoms, gt, Val(charged))
    end
    if bar.unwrap !== nothing
        coords = bar.unwrap; wrap = Val(false); gbox = gt
        length(bar.free_idx) > 0 && (@cuda launch=false _mc_scale_free_kernel!(coords..., bar.free_idx, bar.buf, gbox, wrap))
        if bar.waters !== nothing && length(bar.waters[1]) > 0
            @cuda launch=false _mc_scale_water_fast_kernel!(coords..., bar.waters[1], bar.water_f23, bar.buf, gbox, wrap)
        end
        length(bar.mol_off) > 1 && (@cuda launch=false _mc_scale_bonded_mol_kernel!(
            coords..., bar.mol_off, bar.mol_atoms, bar.mol_parent, bar.mol_mass_T,
            bar.whole_x, bar.whole_y, bar.whole_z, bar.buf, gbox, wrap))
        length(bar.lmol_atom_off) > 1 && _launch_mc_scale_large!(coords, bar, gbox, wrap; launch=false)
    end
    if _has_mesh(cb)
        m_posq = L.posq
        m_s6 = eng.dispersion ? L.s6 : nothing
        _mesh_gather!(cb, bar.r_save, run.f, run.energy, false, cb.order;
                      geom=gt, set=true, posq=m_posq, s6_slot=m_s6, bc=nothing, launch=false)
        _mesh_gather!(cb, bar.r_save, run.f, run.energy, false, cb.order;
                      geom=gt, set=false, posq=m_posq, s6_slot=m_s6, bc=nothing, launch=false)
    end
    if _respa_active(cb)
        _enqueue_respa_zero3!(ws, cb.f_slow; launch=false, guarded=false)
        _enqueue_respa_axpy3!(ws, run.f, cb.f_slow, one(eltype(run.f[1])); launch=false, guarded=false)
    end
    if has_cc
        cws = ccf.ws
        cws.stars.n > 0 && (@cuda launch=false CC._save_star_kernel!(CC.star_refs(cws.stars), CC.star_topo(cws.stars), bar.r_save))
        cws.general.n > 0 && (@cuda launch=false CC._save_general_kernel!(CC.gen_refs(cws.general), cws.general.atoms, bar.r_save))
    end
    _aux_mc_scale!(run, bar, gt; launch=false)
    return nothing
end

function _append_mc_scale_oop_pack!(g::CUDA.CuGraph, deps, dst, src, run, bar::DeviceMonteCarloBarostat, gbox, st)
    CCm = NL.ConditionalCUDA
    scale_deps = CCm.CUgraphNode[]
    posq_cfg, charged = _rw_posq_cfg(run, true)
    nfree = length(bar.free_idx); nbmol = length(bar.mol_off) - 1; nlarge = length(bar.lmol_atom_off) - 1
    nw_atoms = bar.waters === nothing ? 0 : length(bar.waters[1])
    if nfree > 0
        scale_deps = NL._merge_nodes(scale_deps, NL._capture_into!(g, deps; streams=st) do
            @cuda threads=256 blocks=cld(nfree, 256) _mc_scale_free_oop_pack_kernel!(
                dst..., src..., bar.free_idx, bar.buf, gbox, posq_cfg, Val(true), Val(true), Val(charged))
        end)
    end
    if nw_atoms > 0
        scale_deps = NL._merge_nodes(scale_deps, NL._capture_into!(g, deps; streams=st) do
            @cuda threads=128 blocks=cld(nw_atoms, 128) _mc_scale_water_oop_pack_kernel!(
                dst..., src..., bar.waters[1], bar.water_f23, bar.buf, gbox,
                posq_cfg, Val(true), Val(true), Val(charged))
        end)
    end
    if nbmol > 0
        scale_deps = NL._merge_nodes(scale_deps, NL._capture_into!(g, deps; streams=st) do
            @cuda threads=128 blocks=cld(nbmol, 128) _mc_scale_bonded_mol_oop_pack_kernel!(
                dst..., src..., bar.mol_off, bar.mol_atoms, bar.mol_parent, bar.mol_mass_T,
                bar.whole_x, bar.whole_y, bar.whole_z, bar.buf, gbox,
                posq_cfg, Val(true), Val(true), Val(charged))
        end)
    end
    if nlarge > 0
        nlatoms = length(bar.lmol_atoms)
        scale_deps = NL._merge_nodes(scale_deps, NL._capture_into!(g, deps; streams=st) do
            _launch_mc_scale_large_oop!(dst, src, bar, gbox, Val(true); launch=true)
            nlatoms > 0 && @cuda threads=256 blocks=cld(nlatoms, 256) _mc_pack_lmol_posq_kernel!(
                posq_cfg, dst..., bar.lmol_atoms, gbox, Val(charged))
            nothing
        end)
    end
    return isempty(scale_deps) ? deps : scale_deps
end

function _append_mc_scale_coords!(g::CUDA.CuGraph, deps, coords, bar::DeviceMonteCarloBarostat,
                                  gbox, ::Val{WRAP}, st) where {WRAP}
    CCm = NL.ConditionalCUDA
    scale_deps = CCm.CUgraphNode[]
    nfree = length(bar.free_idx); nbmol = length(bar.mol_off) - 1; nlarge = length(bar.lmol_atom_off) - 1
    nw_atoms = bar.waters === nothing ? 0 : length(bar.waters[1])
    if nfree > 0
        scale_deps = NL._merge_nodes(scale_deps, NL._capture_into!(g, deps; streams=st) do
            @cuda threads=256 blocks=cld(nfree, 256) _mc_scale_free_kernel!(coords..., bar.free_idx, bar.buf, gbox, Val(WRAP))
        end)
    end
    if nw_atoms > 0
        scale_deps = NL._merge_nodes(scale_deps, NL._capture_into!(g, deps; streams=st) do
            @cuda threads=128 blocks=cld(nw_atoms, 128) _mc_scale_water_fast_kernel!(
                coords..., bar.waters[1], bar.water_f23, bar.buf, gbox, Val(WRAP))
        end)
    end
    if nbmol > 0
        scale_deps = NL._merge_nodes(scale_deps, NL._capture_into!(g, deps; streams=st) do
            @cuda threads=128 blocks=cld(nbmol, 128) _mc_scale_bonded_mol_kernel!(
                coords..., bar.mol_off, bar.mol_atoms, bar.mol_parent, bar.mol_mass_T,
                bar.whole_x, bar.whole_y, bar.whole_z, bar.buf, gbox, Val(WRAP))
        end)
    end
    if nlarge > 0
        scale_deps = NL._merge_nodes(scale_deps, NL._capture_into!(g, deps; streams=st) do
            _launch_mc_scale_large!(coords, bar, gbox, Val(WRAP); launch=true)
        end)
    end
    return isempty(scale_deps) ? deps : scale_deps
end

function _append_mc_scale_oop_pack_pred!(g::CUDA.CuGraph, deps, dst, src, run, bar::DeviceMonteCarloBarostat, gbox, st)
    CCm = NL.ConditionalCUDA
    scale_deps = CCm.CUgraphNode[]
    posq_cfg, charged = _rw_posq_cfg(run, true)
    nfree = length(bar.free_idx); nbmol = length(bar.mol_off) - 1; nlarge = length(bar.lmol_atom_off) - 1
    nw_atoms = bar.waters === nothing ? 0 : length(bar.waters[1])
    if nfree > 0
        scale_deps = NL._merge_nodes(scale_deps, NL._capture_into!(g, deps; streams=st) do
            @cuda threads=256 blocks=cld(nfree, 256) _mc_scale_free_oop_pred_kernel!(
                bar.mc_flags, dst..., src..., bar.free_idx, bar.buf, gbox, posq_cfg, Val(true), Val(true), Val(charged))
        end)
    end
    if nw_atoms > 0
        scale_deps = NL._merge_nodes(scale_deps, NL._capture_into!(g, deps; streams=st) do
            @cuda threads=128 blocks=cld(nw_atoms, 128) _mc_scale_water_oop_pred_kernel!(
                bar.mc_flags, dst..., src..., bar.waters[1], bar.water_f23, bar.buf, gbox,
                posq_cfg, Val(true), Val(true), Val(charged))
        end)
    end
    if nbmol > 0
        scale_deps = NL._merge_nodes(scale_deps, NL._capture_into!(g, deps; streams=st) do
            @cuda threads=128 blocks=cld(nbmol, 128) _mc_scale_bonded_mol_oop_pred_kernel!(
                bar.mc_flags, dst..., src..., bar.mol_off, bar.mol_atoms, bar.mol_parent, bar.mol_mass_T,
                bar.whole_x, bar.whole_y, bar.whole_z, bar.buf, gbox,
                posq_cfg, Val(true), Val(true), Val(charged))
        end)
    end
    if nlarge > 0
        nlatoms = length(bar.lmol_atoms)
        scale_deps = NL._merge_nodes(scale_deps, NL._capture_into!(g, deps; streams=st) do
            _launch_mc_scale_large_oop!(dst, src, bar, gbox, Val(true); launch=true)
            nlatoms > 0 && @cuda threads=256 blocks=cld(nlatoms, 256) _mc_pack_lmol_posq_pred_kernel!(
                bar.mc_flags, posq_cfg, dst..., bar.lmol_atoms, gbox, Val(charged))
            nothing
        end)
    end
    return isempty(scale_deps) ? deps : scale_deps
end

function _append_mc_oop_body!(graph::CUDA.CuGraph, deps, run, bar::DeviceMonteCarloBarostat;
                              high::Bool=engine_config().mesh_priority, streams=nothing,
                              defer_scatter::Bool=false)
    CCm = NL.ConditionalCUDA
    st = streams === nothing ? NL._GraphCaptureStreams() : streams
    ws = run.neighbors; geom = ws.geom; gt = bar.geom_trial
    N = length(run.r[1]); nblk = cld(max(N, 1), 256)
    cb = run.cluster; eng = cb.eng; L = eng.list
    r_trial = bar.r_save
    max_ds = _mc_max_dscale(eng)
    is_respa = _respa_active(cb)
    early = _has_mesh(cb) && _gather_sets(cb) && !is_respa
    early_slow = is_respa && _has_mesh(cb) && _gather_sets(cb)
    ccf = _cc_feature(run); has_cc = ccf !== nothing
    ext_scalar = _mc_ext_needs_scalar_trial(run)
    do_defer_scatter = defer_scatter && _mc_oop_can_defer_scatter(run, cb)
    G_live = _mc_oop_G_live(cb.solver); G_save_arg = _mc_oop_G_save(cb.solver, bar.G_save)
    dG_live = _mc_oop_G_live(cb.dsolver); dG_save_arg = _mc_oop_G_save(cb.dsolver, bar.dG_save)
    n_commit_elems = max(N, _CP_HAS_ALT_WLIST ? 0 : max(length(L.cjw), length(L.sciw)),
                         G_live === nothing ? 0 : length(G_live),
                         dG_live === nothing ? 0 : length(dG_live), 1)
    nblk_commit = min(cld(n_commit_elems, 256), 512)
    use_alt = _CP_HAS_ALT_WLIST
    use_elision = use_alt && _CP_PRUNE_HAS_COND && _CP_EONLY_HAS_COND
    use_alt && CP.ensure_mc_alt_buffers!(L)
    wsave = use_alt ? nothing : _mc_ensure_wlist_save!(bar, L)
    wlive = (L.sciw, L.cjw, L.m8w, L.xidw)
    e_self = _mc_self_energy_const(eng, cb.q)
    in_rlist = _exclusions_within_rlist(run, cb)
    mp = engine_config().mesh_parallel
    overlap_bonded_mc = early && mp
    overlap_14_mc = overlap_bonded_mc && cb.static14 !== nothing
    m_posq = L.posq
    m_s6 = eng.dispersion ? L.s6 : nothing

    # Single conditional handle for ACCEPT (~50% rate); TRIAL is 100% flat predicated
    # directly inside `graph` (eliminating `cond_trial` child-graph stall completely!).
    h_accept = Ref{CCm.CUgraphConditionalHandle}()
    CCm.cuGraphConditionalHandleCreate(h_accept, graph, graph.ctx, UInt32(0), CCm.CU_GRAPH_COND_ASSIGN_DEFAULT)
    @cuda launch=false NL._device_set_flag_condition_kernel!(h_accept[], bar.mc_flags, Int32(3))
    CUDA.synchronize()

    # Node 1: propose into `geom_trial` (leaves live `geom` untouched; sets mc_flags[1] & clears [2..6])
    n_prep = NL._capture_into!(graph, CCm.CUgraphNode[deps...]; streams=st) do
        @cuda threads=1 blocks=1 _mc_propose_oop_v2_kernel!(
            ws.state, bar.buf, bar.mc_flags, geom, gt, bar.seed, bar.mode,
            bar.min_box_cutoff, CP.GEOMETRY_SHRINK, bar.check_grid, max_ds)
    end

    # Flat predicated out-of-place ENERGY-ONLY trial (zero conditional child-graph stall!)
    scale_deps = _append_mc_scale_oop_pack_pred!(graph, n_prep, r_trial, run.r, run, bar, gt, st)

    # Submit Mesh Energy-Only (LDG.128 `L.posq`) BEFORE Pairs Energy-Only
    mesh_deps = CCm.CUgraphNode[]
    if _has_mesh(cb)
        infl_deps = CCm.CUgraphNode[]
        if cb.solver !== nothing
            infl_deps = NL._merge_nodes(infl_deps, NL._capture_into!(graph, n_prep; streams=st) do
                _enqueue_solver_influence!(cb.solver, gt; virial_mode=:none, G_out=G_save_arg)
            end)
        end
        if cb.dsolver !== nothing
            infl_deps = NL._merge_nodes(infl_deps, NL._capture_into!(graph, n_prep; streams=st) do
                _enqueue_disp_influence!(cb.dsolver, gt; virial_mode=:none, G_out=dG_save_arg)
            end)
        end
        sp_nodes = NL._capture_into!(graph, scale_deps; high, streams=st) do
            _mesh_transform!(cb, r_trial, true, cb.spread_order; geom=gt, virial=false, part=:pre_solve,
                             posq=m_posq, s6_slot=m_s6, bc=nothing, concurrent=true)
        end
        mesh_deps = NL._capture_into!(graph, NL._merge_nodes(sp_nodes, infl_deps); high, streams=st) do
            _mesh_z_fwd_energy!(cb; Gq=G_save_arg, Gd=dG_save_arg)
        end
    end

    n_pairs = NL._capture_into!(graph, scale_deps; streams=st) do
        if use_elision
            @cuda threads=256 blocks=nblk _mc_disp_pass1_kernel!(
                bar.reduce_scratch, bar.mc_flags, r_trial..., L.px0, L.py0, L.pz0, bar.buf, gt)
            @cuda threads=256 blocks=1 _mc_check_prune_margin_kernel!(
                bar.buf, bar.mc_flags, bar.reduce_scratch, Int32(nblk), gt,
                Float64(eng.rmax), Float64(eng.prune_buffer))
            CP.enqueue_prune!(eng, r_trial...; mark=false, geom=gt, dst_wlist=:alt,
                              cond_flag=bar.mc_flags, cond_idx=Int32(4))
            CP.enqueue_pairs_energy_only!(eng, e_self; lst=:alt, geom=gt,
                                          cond_flag=bar.mc_flags, cond_idx=Int32(4))
            CP.enqueue_pairs_energy_only!(eng, e_self; lst=:live, geom=gt,
                                          cond_flag=bar.mc_flags, cond_idx=Int32(5))
        elseif use_alt
            CP.enqueue_prune!(eng, r_trial...; mark=false, geom=gt, dst_wlist=:alt)
            CP.enqueue_pairs_energy_only!(eng, e_self; lst=:alt, geom=gt)
        else
            CP.enqueue_prune!(eng, r_trial...; mark=false, geom=gt, dst_wlist=wsave)
            CP.enqueue_pairs_energy_only!(eng, e_self; lst=wsave, geom=gt)
        end
    end

    ext_deps = CCm.CUgraphNode[]
    if ext_scalar !== nothing
        ext_deps = NL._capture_into!(graph, scale_deps; streams=st) do
            @cuda threads=1 blocks=1 _mc_zero_ext_scalar_kernel!(bar.E_ext_scalar)
            _enqueue_ext_scalar_energy!(ext_scalar, run, r_trial, gt, bar.E_ext_scalar)
        end
    end

    tdeps = NL._merge_nodes(n_pairs, mesh_deps, ext_deps)
    n_decide = NL._capture_into!(graph, tdeps; streams=st) do
        _mc_reduce_total_energy!(bar.buf, _MC_UNEW, bar.reduce_scratch, run, cb, gt;
                                 skip_bonded_epot=true)
        ext_scalar !== nothing && (@cuda threads=1 blocks=1 _mc_add_ext_scalar_kernel!(bar.buf, _MC_UNEW, bar.E_ext_scalar))
        @cuda threads=1 blocks=1 _mc_decide_oop_pred_kernel!(
            bar.buf, bar.mc_flags, bar.pressure_xy, bar.pressure_z, bar.kT, bar.n_mol, bar.V0, bar.tune)
        @cuda threads=1 blocks=1 NL._device_set_flag_condition_kernel!(h_accept[], bar.mc_flags, Int32(3))
    end

    # Single Conditional Node: ACCEPT commit + fast force completion reusing `L.posq` & `ws.spec`!
    # On REJECT (~50%): 0 kernels, 0 restore. On ACCEPT with prune elision: 0 wlist copy, 0 split rebuild!
    cond_acc, body_acc = NL._add_conditional_graph_deps!(graph, h_accept[], n_decide)
    acc_graph = CUDA.CuGraph()
    acc_bwd_deps = CCm.CUgraphNode[]
    if _has_mesh(cb)
        acc_bwd_deps = NL._capture_into!(acc_graph, CCm.CUgraphNode[]; high, streams=st) do
            _mesh_bwd_from_spec!(cb; Gq=G_save_arg, Gd=dG_save_arg)
            if early
                _mesh_gather!(cb, r_trial, run.f, run.energy, false, cb.order;
                              geom=gt, set=true, posq=m_posq, s6_slot=m_s6, bc=nothing)
            elseif early_slow
                _mesh_gather!(cb, r_trial, cb.f_slow, run.energy, false, cb.order;
                              geom=gt, set=true, posq=m_posq, s6_slot=m_s6, bc=nothing)
            end
            nothing
        end
    end
    n_commit = NL._capture_into!(acc_graph, CCm.CUgraphNode[]; streams=st) do
        if use_alt
            @cuda threads=256 blocks=nblk_commit _mc_oop_commit_alt_kernel!(
                ws.state, bar.buf, bar.mc_flags, geom, gt, run.r..., r_trial...,
                L.counts, G_live, G_save_arg, dG_live, dG_save_arg, run.f..., Val(!early && do_defer_scatter))
            CP.enqueue_commit_alt_wlist!(L; flag=bar.mc_flags, flag_idx=(use_elision ? Int32(6) : Int32(3)))
        else
            @cuda threads=256 blocks=nblk_commit _mc_oop_commit_fused_kernel!(
                ws.state, geom, gt, run.r..., r_trial..., wlive..., wsave...,
                L.counts, G_live, G_save_arg, dG_live, dG_save_arg, run.f..., Val(!early && do_defer_scatter))
            CP.rebuild_split_from_wlist!(L)
        end
        _aux_mc_scale!(run, bar, gt)
    end
    cc_ref_deps = !has_cc ? CCm.CUgraphNode[] : NL._capture_into!(acc_graph, CCm.CUgraphNode[]; streams=st) do
        CC.save_reference!(ccf.ws, r_trial...)
    end
    unwrap_deps = bar.unwrap === nothing ? CCm.CUgraphNode[] :
        _append_mc_scale_coords!(acc_graph, CCm.CUgraphNode[], bar.unwrap, bar, gt, Val(false), st)

    acc_mesh_deps = acc_bwd_deps
    if _has_mesh(cb) && overlap_bonded_mc
        acc_mesh_deps = NL._capture_into!(acc_graph, NL._merge_nodes(acc_bwd_deps, n_commit); high, streams=st) do
            features_after_force!(run; energy=false, virial=false)
            if overlap_14_mc
                _enqueue_exceptions!(eng, run.r..., cb.q, cb.typ, run.f..., run.energy, run.virial, false;
                                     trace=false, in_rlist, static14=cb.static14)
            end
            nothing
        end
    end

    acc_pair_deps = NL._capture_into!(acc_graph, n_commit; streams=st) do
        CP.enqueue_pairs!(eng, false, Val(false))
        if !early
            do_defer_scatter || _enqueue_scatter_only!(eng, run.r..., cb.q, run.f..., run.energy, run.virial, false; add=false)
            _enqueue_exceptions!(eng, run.r..., cb.q, cb.typ, run.f..., run.energy, run.virial, false;
                                 trace=false, in_rlist, static14=cb.static14)
        end
    end

    acc_join_deps = NL._merge_nodes(acc_pair_deps, acc_mesh_deps, unwrap_deps, cc_ref_deps)
    NL._capture_into!(acc_graph, acc_join_deps; streams=st) do
        if early
            do_defer_scatter || _enqueue_scatter_only!(eng, run.r..., cb.q, run.f..., run.energy, run.virial, false; add=true)
            if !overlap_14_mc
                _enqueue_exceptions!(eng, run.r..., cb.q, cb.typ, run.f..., run.energy, run.virial, false;
                                     trace=false, in_rlist, static14=cb.static14)
            end
        elseif _has_mesh(cb) && !early_slow
            if is_respa
                _enqueue_respa_zero3!(ws, cb.f_slow; guarded=false)
                _mesh_gather!(cb, run.r, cb.f_slow, run.energy, false, cb.order;
                              geom, posq=m_posq, s6_slot=m_s6, bc=nothing)
            else
                _mesh_gather!(cb, run.r, run.f, run.energy, false, cb.order;
                              geom, posq=m_posq, s6_slot=m_s6, bc=nothing)
            end
        end
        overlap_bonded_mc || features_after_force!(run; energy=false, virial=false)
        if is_respa && cb.has_outer_ext
            _has_mesh(cb) || _enqueue_respa_zero3!(ws, cb.f_slow; guarded=false)
            ext = _ext_feature(run)
            ext !== nothing && enqueue_ext_outer!(_run_with_f(run, cb.f_slow), ext; energy=false, virial=false, accum_mode=:add)
        end
        (is_respa && (_has_mesh(cb) || cb.has_outer_ext)) && _enqueue_respa_axpy3!(ws, run.f, cb.f_slow, one(eltype(run.f[1])); guarded=false)
        nothing
    end
    NL._add_child_graph!(body_acc, acc_graph, CCm.CUgraphNode[])

    return CCm.CUgraphNode[cond_acc]
end

include("AnisotropicBarostat.jl")
