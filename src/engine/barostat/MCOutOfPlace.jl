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
        ns_live = min(length(perm_h), Int(Array(L.counts)[CP.CL_NS]) * CP.SUPER)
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

function _mc_oop_eonly_eligible(run, cb::ClusterBackend, bar::DeviceMonteCarloBarostat)
    eng = cb.eng
    _mc_use_scalar_energy(eng) || return false
    CP._can_f32shift_mc_fast(eng) || return false
    invar_bonded, invar_14 = _mc_invariance_flags(run, cb, bar)
    bonded_ok = !_mc_has_bonded_energy(run) || invar_bonded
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
    wsave = _mc_ensure_wlist_save!(bar, L)
    wlive = (L.sciw, L.cjw, L.m8w, L.xidw)

    _mc_reduce_total_energy!(bar.buf, _MC_UNEW, bar.reduce_scratch, run, cb, gt;
                             launch=false, skip_bonded_epot=true)
    @cuda launch=false _mc_copy3_kernel!(bar.r_save..., run.r...)
    @cuda launch=false _mc_commit_geom_kernel!(geom, gt)
    (cb.solver !== nothing && bar.G_save !== nothing) && (@cuda launch=false _mc_copy_vec_kernel!(cb.solver.ws.G, bar.G_save))
    (cb.dsolver !== nothing && bar.dG_save !== nothing) && (@cuda launch=false _mc_copy_vec_kernel!(cb.dsolver.ws.G, bar.dG_save))
    _mc_copy_wlist!(wlive, wsave, L.counts; launch=false)
    CP.rebuild_split_from_wlist!(L; launch=false)
    @cuda launch=false _mc_propose_oop_kernel!(ws.state, bar.buf, bar.mc_flags, geom, gt, bar.seed, bar.mode,
                                               bar.min_box_cutoff, CP.GEOMETRY_SHRINK, bar.check_grid, max_ds)
    @cuda launch=false _mc_decide_fast_kernel!(bar.buf, bar.mc_flags, bar.pressure_xy, bar.pressure_z,
                                               bar.kT, bar.n_mol, bar.V0, bar.tune)
    cb.solver === nothing || ES.device_influence!(cb.solver, gt; launch=false, virial_mode=:none, G_out=bar.G_save)
    cb.dsolver === nothing || ES.device_dispersion_influence!(cb.dsolver, gt; launch=false, virial_mode=:none, G_out=bar.dG_save)
    for (coords, wrap, gbox) in ((bar.r_save, Val(true), gt), (bar.unwrap, Val(false), geom))
        coords === nothing && continue
        length(bar.free_idx) > 0 && (@cuda launch=false _mc_scale_free_kernel!(coords..., bar.free_idx, bar.buf, gbox, wrap))
        if bar.waters !== nothing && length(bar.waters[1]) > 0
            @cuda launch=false _mc_scale_water_fast_kernel!(coords..., bar.waters[1], bar.water_f23, bar.buf, gbox, wrap)
        end
        length(bar.mol_off) > 1 && (@cuda launch=false _mc_scale_bonded_mol_kernel!(
            coords..., bar.mol_off, bar.mol_atoms, bar.mol_parent, bar.mol_mass_T,
            bar.whole_x, bar.whole_y, bar.whole_z, bar.buf, gbox, wrap))
        length(bar.lmol_atom_off) > 1 && _launch_mc_scale_large!(coords, bar, gbox, wrap; launch=false)
    end
    if has_cc
        cws = ccf.ws
        cws.stars.n > 0 && (@cuda launch=false CC._save_star_kernel!(CC.star_refs(cws.stars), CC.star_topo(cws.stars), bar.r_save))
        cws.general.n > 0 && (@cuda launch=false CC._save_general_kernel!(CC.gen_refs(cws.general), cws.general.atoms, bar.r_save))
    end
    return nothing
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

function _append_mc_oop_body!(graph::CUDA.CuGraph, deps, run, bar::DeviceMonteCarloBarostat;
                              high::Bool=engine_config().mesh_priority, streams=nothing)
    CCm = NL.ConditionalCUDA
    st = streams === nothing ? NL._GraphCaptureStreams() : streams
    ws = run.neighbors; geom = ws.geom; gt = bar.geom_trial
    N = length(run.r[1]); nblk = cld(max(N, 1), 256)
    cb = run.cluster; eng = cb.eng; L = eng.list
    r_trial = bar.r_save
    max_ds = _mc_max_dscale(eng)
    early = _has_mesh(cb) && _gather_sets(cb)
    ccf = _cc_feature(run); has_cc = ccf !== nothing
    wsave = _mc_ensure_wlist_save!(bar, L)
    wlive = (L.sciw, L.cjw, L.m8w, L.xidw)
    e_self = _mc_self_energy_const(eng, cb.q)
    in_rlist = _exclusions_within_rlist(run, cb)
    overlap_bonded_mc = early && engine_config().mesh_parallel
    overlap_14_mc = overlap_bonded_mc && cb.static14 !== nothing

    h_trial = Ref{CCm.CUgraphConditionalHandle}()
    h_accept = Ref{CCm.CUgraphConditionalHandle}()
    CCm.cuGraphConditionalHandleCreate(h_trial, graph, graph.ctx, UInt32(0), CCm.CU_GRAPH_COND_ASSIGN_DEFAULT)
    CCm.cuGraphConditionalHandleCreate(h_accept, graph, graph.ctx, UInt32(0), CCm.CU_GRAPH_COND_ASSIGN_DEFAULT)
    @cuda launch=false NL._device_set_flag_condition_kernel!(h_trial[], bar.mc_flags, Int32(1))
    @cuda launch=false NL._device_set_flag_condition_kernel!(h_accept[], bar.mc_flags, Int32(3))
    CUDA.synchronize()

    # Node 1: propose into `geom_trial` (leaves live `geom` untouched!)
    n_prep = NL._capture_into!(graph, CCm.CUgraphNode[deps...]; streams=st) do
        @cuda threads=1 blocks=1 _mc_propose_oop_kernel!(
            ws.state, bar.buf, bar.mc_flags, geom, gt, bar.seed, bar.mode,
            bar.min_box_cutoff, CP.GEOMETRY_SHRINK, bar.check_grid, max_ds)
        @cuda threads=1 blocks=1 NL._device_set_flag_condition_kernel!(h_trial[], bar.mc_flags, Int32(1))
    end

    # Conditional Node 1: Out-of-place ENERGY-ONLY trial (zero forces, zero live-state mutation!)
    cond_trial, body_trial = NL._add_conditional_graph_deps!(graph, h_trial[], n_prep)
    trial_graph = CUDA.CuGraph()
    n_copy_r = NL._capture_into!(trial_graph, CCm.CUgraphNode[]; streams=st) do
        @cuda threads=256 blocks=nblk _mc_copy3_kernel!(r_trial..., run.r...)
    end
    scale_deps = _append_mc_scale_coords!(trial_graph, n_copy_r, r_trial, bar, gt, Val(true), st)

    # Submit Mesh Energy-Only BEFORE Pairs Energy-Only
    mesh_deps = CCm.CUgraphNode[]
    if _has_mesh(cb)
        infl_deps = CCm.CUgraphNode[]
        if cb.solver !== nothing
            infl_deps = NL._merge_nodes(infl_deps, NL._capture_into!(trial_graph, CCm.CUgraphNode[]; streams=st) do
                ES.device_influence!(cb.solver, gt; virial_mode=:none, G_out=bar.G_save)
            end)
        end
        if cb.dsolver !== nothing
            infl_deps = NL._merge_nodes(infl_deps, NL._capture_into!(trial_graph, CCm.CUgraphNode[]; streams=st) do
                ES.device_dispersion_influence!(cb.dsolver, gt; virial_mode=:none, G_out=bar.dG_save)
            end)
        end
        sp_nodes = NL._capture_into!(trial_graph, scale_deps; high, streams=st) do
            _mesh_transform!(cb, r_trial, true, cb.spread_order; geom=gt, virial=false, part=:pre_solve)
        end
        mesh_deps = NL._capture_into!(trial_graph, NL._merge_nodes(sp_nodes, infl_deps); high, streams=st) do
            _mesh_z_fwd_energy!(cb; Gq=bar.G_save, Gd=bar.dG_save)
        end
    end

    n_pairs = NL._capture_into!(trial_graph, scale_deps; streams=st) do
        CP._pack_coords!(eng, r_trial..., cb.q; geom=gt)
        CP.enqueue_prune!(eng, r_trial...; mark=false, geom=gt, dst_wlist=wsave)
        CP.enqueue_pairs_energy_only!(eng, e_self; lst=wsave, geom=gt)
    end

    tdeps = NL._merge_nodes(n_pairs, mesh_deps)
    NL._capture_into!(trial_graph, tdeps; streams=st) do
        _mc_reduce_total_energy!(bar.buf, _MC_UNEW, bar.reduce_scratch, run, cb, gt;
                                 skip_bonded_epot=true)
        @cuda threads=1 blocks=1 _mc_decide_fast_kernel!(
            bar.buf, bar.mc_flags, bar.pressure_xy, bar.pressure_z, bar.kT, bar.n_mol, bar.V0, bar.tune)
    end
    NL._add_child_graph!(body_trial, trial_graph, CCm.CUgraphNode[])

    # Node 2: set h_accept ONLY (ZERO conditional reject node — 0 us on 50% rejects!)
    n_setacc = NL._capture_into!(graph, CCm.CUgraphNode[cond_trial]; streams=st) do
        @cuda threads=1 blocks=1 NL._device_set_flag_condition_kernel!(h_accept[], bar.mc_flags, Int32(3))
    end

    # Conditional Node 2: ACCEPT commit + fast force completion reusing `L.posq`, `wsave`, and `ws.spec`!
    cond_acc, body_acc = NL._add_conditional_graph_deps!(graph, h_accept[], n_setacc)
    acc_graph = CUDA.CuGraph()
    n_commit = NL._capture_into!(acc_graph, CCm.CUgraphNode[]; streams=st) do
        @cuda threads=1 blocks=1 _mc_commit_geom_kernel!(geom, gt)
        @cuda threads=256 blocks=nblk _mc_copy3_kernel!(run.r..., r_trial...)
        _mc_copy_wlist!(wlive, wsave, L.counts)
        CP.rebuild_split_from_wlist!(L)
        @cuda threads=1 blocks=1 _cluster_error_kernel!(run.neighbors.state, L.counts, Int64(1))
        cb.solver !== nothing && _mc_copy_vec!(cb.solver.ws.G, bar.G_save)
        cb.dsolver !== nothing && _mc_copy_vec!(cb.dsolver.ws.G, bar.dG_save)
        has_cc && CC.save_reference!(ccf.ws, r_trial...)
    end
    unwrap_deps = bar.unwrap === nothing ? CCm.CUgraphNode[] :
        _append_mc_scale_coords!(acc_graph, n_commit, bar.unwrap, bar, geom, Val(false), st)

    # Submit Mesh Backward Reuse + Gather (+ Bonded + 1-4) BEFORE fast force-only Pairs!
    acc_mesh_deps = CCm.CUgraphNode[]
    if _has_mesh(cb)
        acc_mesh_deps = NL._capture_into!(acc_graph, n_commit; high, streams=st) do
            _mesh_bwd_from_spec!(cb)
            early && _mesh_gather!(cb, run.r, run.f, run.energy, false, cb.order; geom, set=true)
            if overlap_bonded_mc
                features_after_force!(run; energy=false)
                if overlap_14_mc
                    _enqueue_exceptions!(eng, run.r..., cb.q, cb.typ, run.f..., run.energy, run.virial, false;
                                         trace=false, in_rlist, static14=cb.static14)
                end
            end
            nothing
        end
    end

    acc_pair_deps = NL._capture_into!(acc_graph, n_commit; streams=st) do
        CP.enqueue_pairs!(eng, false, Val(false))
        if !early
            _enqueue_scatter_only!(eng, run.r..., cb.q, run.f..., run.energy, run.virial, false; add=false)
            _enqueue_exceptions!(eng, run.r..., cb.q, cb.typ, run.f..., run.energy, run.virial, false;
                                 trace=false, in_rlist, static14=cb.static14)
        end
    end

    acc_join_deps = NL._merge_nodes(acc_pair_deps, acc_mesh_deps, unwrap_deps)
    NL._capture_into!(acc_graph, acc_join_deps; streams=st) do
        if early
            _enqueue_scatter_only!(eng, run.r..., cb.q, run.f..., run.energy, run.virial, false; add=true)
            if !overlap_14_mc
                _enqueue_exceptions!(eng, run.r..., cb.q, cb.typ, run.f..., run.energy, run.virial, false;
                                     trace=false, in_rlist, static14=cb.static14)
            end
        elseif _has_mesh(cb)
            _mesh_gather!(cb, run.r, run.f, run.energy, false, cb.order; geom)
        end
        overlap_bonded_mc || features_after_force!(run; energy=false)
        nothing
    end
    NL._add_child_graph!(body_acc, acc_graph, CCm.CUgraphNode[])

    return CCm.CUgraphNode[cond_acc]
end
