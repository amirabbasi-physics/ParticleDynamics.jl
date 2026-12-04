# Included in ParticleDynamics.DeviceEngine. Host-synced Monte Carlo barostat
# attempt entry point (`device_mc_barostat_attempt!`) and fallback handler
# (`_device_mc_barostat_fallback_core!`) covering grid crossings, large volume
# moves, domain rejects, ELL backend, host forces, and `compute_energy=true` steps.

"""Execute one device-resident Monte Carlo barostat attempt at a completed step boundary.
When `use_fast=true` and eligible, launches the async conditional CUDA graph with zero host
synchronization (rare grid-crossings / large moves latch `DN_MC_FALLBACK` and recover cleanly
at the next host boundary)."""
function device_mc_barostat_attempt!(e, st; use_fast::Bool=true)
    run = e.run
    b = _baro_ctx(run)
    bar = b.barostat
    bar isa DeviceMonteCarloBarostat || return false

    if use_fast && _mc_fast_graph_eligible(run, st)
        g = bar.mc_fast_graph[]
        if g === nothing
            g = _capture_mc_fast_graph(run, bar; high=_fast_high(e))
            bar.mc_fast_graph[] = g
        end
        CUDA.launch(g)
        st.force_valid = true
        st.energy_valid = false
        e.moved = false
        return false
    end

    SC._engine_boundary!(e, st)
    return _device_mc_barostat_fallback_core!(e, st; full_virial=!use_fast)
end

# Exact Float64 total potential energy evaluation (`E_scalar` + mesh `acc[1]` + `ubg_v/V` + bonded)
# used for both `U_old` and `U_new` on `:cluster` fallback MC attempts, eliminating Float32 `st.Epot`
# summation cancellation while keeping `U_old` and `U_new` on the exact same estimator.
function _mc_fallback_eval_u64!(bar::DeviceMonteCarloBarostat, slot::Int32, run, cb::ClusterBackend, geom;
                                with_forces::Bool=true)
    eng = cb.eng; r = run.r
    has_bonded = _mc_has_bonded_energy(run)
    if has_bonded
        nblk = cld(max(length(run.energy), 1), 256)
        @cuda threads=256 blocks=nblk _mc_zero_energy_kernel!(run.energy)
    end
    _mc_enqueue_pairs_energy!(eng)
    in_rlist = _exclusions_within_rlist(run, cb)
    _mc_enqueue_scatter_energy!(eng, r..., cb.q, cb.typ, run.f..., run.energy, run.virial;
                                add=false, skip_14_energy=false, emit_14=true,
                                in_rlist, static14=cb.static14)
    if _has_mesh(cb)
        _mesh_transform!(cb, r, true, cb.spread_order; geom, virial=false)
        with_forces && _mesh_gather!(cb, r, run.f, run.energy, false, cb.order; geom)
    end
    if with_forces || has_bonded
        features_after_force!(run; energy=has_bonded, virial=false)
    end
    _mc_reduce_total_energy!(bar.buf, slot, bar.reduce_scratch, run, cb, geom; skip_bonded_epot=false)
    return nothing
end

"""Host-assisted fallback MC barostat attempt at an already-synchronized step boundary.
Handles `need_grid`, large moves (`|s - 1| > max_dscale`), domain rejects, ELL backend,
host forces, and explicit `compute_energy=true` MC steps."""
function _device_mc_barostat_fallback_core!(e, st; full_virial::Bool=true)
    run = e.run
    b = _baro_ctx(run)
    bar = b.barostat::DeviceMonteCarloBarostat
    ws = run.neighbors; geom = ws.geom; N = length(run.r[1])
    old_box = st.box3
    vmode = full_virial ? :full : :none
    use_f64_u = run.cluster !== nothing && !_host_forces(run) && _mc_use_scalar_energy(run.cluster.eng)

    # 1. Save current (r, unwrap, f, Epot, Vglobal) on GPU
    nblk = cld(max(N, 1), 256)
    @cuda threads=256 blocks=nblk _mc_save_state_kernel!(
        bar.r_save..., bar.f_save..., bar.Epot_save, run.r..., run.f..., run.energy)
    if bar.unwrap !== nothing
        @cuda threads=256 blocks=nblk _mc_copy3_kernel!(bar.unwrap_save..., bar.unwrap...)
    end
    if full_virial && bar.Vglobal_save !== nothing && b.Vglobal !== nothing
        @cuda threads=6 blocks=1 _mc_copy_vglobal_kernel!(bar.Vglobal_save, b.Vglobal)
    end

    # 2. Deterministic Float64 U_old (exact E_scalar + mesh acc[1] on :cluster, or Σ Epot on ELL/host)
    if use_f64_u
        cb = run.cluster
        CP._pack_coords!(cb.eng, run.r..., cb.q)
        _mc_fallback_eval_u64!(bar, _MC_UOLD, run, cb, geom; with_forces=false)
    else
        _mc_reduce_energy!(bar.buf, _MC_UOLD, bar.reduce_scratch, run.energy)
    end

    # 3. Propose trial volume & box using counter-based Philox RNG on GPU
    @cuda threads=1 blocks=1 _mc_propose_kernel!(
        bar.buf, geom, bar.seed, bar.mode, bar.min_box_cutoff, CP.GEOMETRY_SHRINK, bar.check_grid)

    # Single D2H read of proposal metadata (sx, sy, sz, proposed_ok, need_grid)
    hbuf = Array(bar.buf)
    proposed_ok = hbuf[Int(_MC_PROPOSED_OK)] != 0.0
    need_grid = hbuf[Int(_MC_NEED_GRID)] != 0.0
    sx = hbuf[Int(_MC_SX)]; sy = hbuf[Int(_MC_SY)]; sz = hbuf[Int(_MC_SZ)]

    if !proposed_ok
        if use_f64_u
            @cuda threads=256 blocks=nblk _mc_save_state_kernel!(
                run.r..., run.f..., run.energy, bar.r_save..., bar.f_save..., bar.Epot_save)
        end
        @cuda threads=1 blocks=1 _mc_decide_kernel!(
            bar.buf, bar.pressure_xy, bar.pressure_z, bar.kT, bar.n_mol, bar.V0, bar.tune, Val(true))
        _sync_pressure_control!(e, st)
        return false
    end

    Tbox = eltype(geom)
    trial_box = (Tbox(sx * Float64(old_box[1])), Tbox(sy * Float64(old_box[2])), Tbox(sz * Float64(old_box[3])))

    # 4. If trial box shrank beyond GEOMETRY_SHRINK * L_ref, re-center neighbor grid cleanly
    if need_grid
        trial_box = Tuple(Array(geom))
        if run.cluster !== nothing
            realloc = CP.setup!(run.cluster.eng, trial_box)
            realloc && _sync_mesh_perm!(run.cluster)
            copyto!(view(bar.buf, Int(_MC_REF):Int(_MC_REF + 2)), Float64.(collect(trial_box)))
            e.stale = true
            realloc && (e.stale_storage = true)
        elseif _list_needed(run)
            realloc = NL.set_device_box!(ws, trial_box, run.r)
            copyto!(view(bar.buf, Int(_MC_REF):Int(_MC_REF + 2)), Float64.(collect(trial_box)))
            e.stale = true
            realloc && (e.stale_storage = true)
        end
    end

    # 5. Save mesh influence arrays (O(1) D2D copy for fast reject), scale molecules & refresh influence
    if b.solver !== nothing && bar.G_save !== nothing
        copyto!(bar.G_save, b.solver.ws.G)
        full_virial && copyto!(bar.Vc_save, b.solver.ws.Vc)
    end
    if b.dsolver !== nothing && bar.dG_save !== nothing
        copyto!(bar.dG_save, b.dsolver.ws.G)
        full_virial && copyto!(bar.dVc_save, b.dsolver.ws.Vc)
    end
    _mc_scale_all!(run, bar, geom)
    if b.solver !== nothing
        ES.ensure_influence_table!(b.solver, trial_box) && (e.stale = true)
        ES.device_influence!(b.solver, geom; virial_mode=vmode)
    end
    if b.dsolver !== nothing
        ES.ensure_dispersion_influence_table!(b.dsolver, trial_box) && (e.stale = true)
        ES.device_dispersion_influence!(b.dsolver, geom; virial_mode=vmode)
    end

    # 6. Evaluate trial energy U_new = U(r_new, box_new) on GPU
    ws.box = trial_box
    old_sig = run.cluster === nothing ? nothing : CP.engine_capacity_sig(run.cluster.eng)
    max_ds_fb = run.cluster === nothing ? 0.0 : _mc_max_dscale(run.cluster.eng)
    fast_buffered = run.cluster !== nothing && !_host_forces(run) && !need_grid &&
                    max_ds_fb > 0.0 &&
                    (run.cluster.eng.list.nstlist > 0) &&
                    abs(sx - 1.0) <= min(0.005, max_ds_fb) &&
                    abs(sy - 1.0) <= min(0.005, max_ds_fb) &&
                    abs(sz - 1.0) <= min(0.005, max_ds_fb)
    if fast_buffered
        cb = run.cluster; eng = cb.eng; r = run.r; L = eng.list
        CP._pack_coords!(eng, r..., cb.q)
        CP.enqueue_prune!(eng, r...; mark=false)
        if CP.ensure_capacity!(L)
            CP.enqueue_build!(eng, r...)
            while CP.ensure_capacity!(L)
                CP.enqueue_build!(eng, r...)
            end
            _validate_static_14!(cb)
            CP._pack!(eng, r..., cb.q, cb.typ)
            CP.enqueue_prune!(eng, r...; mark=false)
        end
        if use_f64_u
            _mc_fallback_eval_u64!(bar, _MC_UNEW, run, cb, geom; with_forces=!full_virial)
        else
            CP.enqueue_pairs!(eng, true, Val(false))
            CP.enqueue_scatter!(eng, r..., cb.q, run.f..., run.energy, run.virial, true)
            if _has_mesh(cb)
                _mesh_transform!(cb, r, true, cb.spread_order; geom=ws.geom, virial=full_virial)
                _mesh_gather!(cb, r, run.f, run.energy, true, cb.order; geom=ws.geom)
            end
            features_after_force!(run; energy=true)
            _mc_reduce_energy!(bar.buf, _MC_UNEW, bar.reduce_scratch, run.energy)
        end
    elseif use_f64_u
        cb = run.cluster; eng = cb.eng; L = eng.list
        CP.enqueue_build!(eng, run.r...)
        while CP.ensure_capacity!(L)
            CP.enqueue_build!(eng, run.r...)
        end
        _validate_static_14!(cb)
        CP._pack!(eng, run.r..., cb.q, cb.typ)
        CP.enqueue_prune!(eng, run.r...; mark=true)
        while CP.ensure_capacity!(L)
            CP.enqueue_build!(eng, run.r...)
            while CP.ensure_capacity!(L)
                CP.enqueue_build!(eng, run.r...)
            end
            _validate_static_14!(cb)
            CP._pack!(eng, run.r..., cb.q, cb.typ)
            CP.enqueue_prune!(eng, run.r...; mark=true)
        end
        if _has_mesh(cb)
            copyto!(cb.order, CP.mesh_order(eng))
            _sync_mesh_perm!(cb)
        end
        _mc_fallback_eval_u64!(bar, _MC_UNEW, run, cb, geom; with_forces=!full_virial)
    else
        if run.cluster !== nothing
            CP.request_rebuild!(run.cluster.eng)
        elseif _list_needed(run)
            nb = ws.list
            if nb.rref_z !== nothing && length(nb.rref_x) == N
                @cuda threads=256 blocks=nblk _mc_invalidate_refs_kernel!((nb.rref_x, nb.rref_y, nb.rref_z), run.r, geom)
            end
            _evaluation_list!(e)
        end

        if _host_forces(run)
            st.box3 = trial_box
            e.host_call = true
            try
                host_force!(_host_feature(run), st, true)
            finally
                e.host_call = false
            end
            features_after_force!(run; energy=true)
        else
            enqueue_force!(run; energy=true)
        end
        _mc_reduce_energy!(bar.buf, _MC_UNEW, bar.reduce_scratch, run.energy)
    end

    if run.cluster !== nothing && CP.engine_capacity_sig(run.cluster.eng) != old_sig
        e.stale_storage = true; e.stale = true
    end

    # 7. Exact Float64 Metropolis decision + OpenMM adaptive tuning on GPU
    @cuda threads=1 blocks=1 _mc_decide_kernel!(
        bar.buf, bar.pressure_xy, bar.pressure_z, bar.kT, bar.n_mol, bar.V0, bar.tune, Val(false))

    accepted = Array(view(bar.buf, Int(_MC_ACCEPTED):Int(_MC_ACCEPTED)))[1] != 0.0

    if accepted
        if use_f64_u && full_virial
            enqueue_force!(run; energy=true)
            if CP.engine_capacity_sig(run.cluster.eng) != old_sig
                e.stale_storage = true; e.stale = true
            end
        end
        if st.rigid_water !== nothing
            RWC.save_reference!(st.rigid_water.workspace, run.r...)
        end
        if st.constraint_clusters !== nothing
            CC.save_reference!(st.constraint_clusters.workspace, run.r...)
        end
        full_virial && run.sample_hook !== nothing && run.sample_hook()
    else
        @cuda threads=1 blocks=1 _mc_restore_geom_kernel!(geom, bar.buf)
        @cuda threads=256 blocks=nblk _mc_save_state_kernel!(
            run.r..., run.f..., run.energy, bar.r_save..., bar.f_save..., bar.Epot_save)
        if bar.unwrap !== nothing
            @cuda threads=256 blocks=nblk _mc_copy3_kernel!(bar.unwrap..., bar.unwrap_save...)
        end
        if full_virial && bar.Vglobal_save !== nothing && b.Vglobal !== nothing
            @cuda threads=6 blocks=1 _mc_copy_vglobal_kernel!(b.Vglobal, bar.Vglobal_save)
        end
        if b.solver !== nothing && bar.G_save !== nothing
            copyto!(b.solver.ws.G, bar.G_save)
            full_virial && copyto!(b.solver.ws.Vc, bar.Vc_save)
        elseif b.solver !== nothing
            ES.device_influence!(b.solver, geom; virial_mode=vmode)
        end
        if b.dsolver !== nothing && bar.dG_save !== nothing
            copyto!(b.dsolver.ws.G, bar.dG_save)
            full_virial && copyto!(b.dsolver.ws.Vc, bar.dVc_save)
        elseif b.dsolver !== nothing
            ES.device_dispersion_influence!(b.dsolver, geom; virial_mode=vmode)
        end

        if _host_forces(run)
            st.box3 = old_box
        end
        ws.box = old_box
        if need_grid && run.cluster !== nothing
            CP.set_engine_box!(run.cluster.eng, old_box)
        end

        if run.cluster !== nothing
            eng = run.cluster.eng
            L = eng.list
            if fast_buffered
                CP._pack_coords!(eng, run.r..., run.cluster.q)
                CP.enqueue_prune!(eng, run.r...; mark=false)
                while CP.ensure_capacity!(L)
                    CP.enqueue_build!(eng, run.r...)
                    while CP.ensure_capacity!(L)
                        CP.enqueue_build!(eng, run.r...)
                    end
                    _validate_static_14!(run.cluster)
                    CP._pack!(eng, run.r..., run.cluster.q, run.cluster.typ)
                    CP.enqueue_prune!(eng, run.r...; mark=false)
                end
                if CP.engine_capacity_sig(eng) != old_sig
                    e.stale_storage = true; e.stale = true
                end
            elseif L.nstlist > 0
                CP.enqueue_build!(eng, run.r...)
                while CP.ensure_capacity!(L)
                    CP.enqueue_build!(eng, run.r...)
                end
                _validate_static_14!(run.cluster)
                CP._pack!(eng, run.r..., run.cluster.q, run.cluster.typ)
                CP.enqueue_prune!(eng, run.r...; mark=true)
                while CP.ensure_capacity!(L)
                    CP.enqueue_build!(eng, run.r...)
                    while CP.ensure_capacity!(L)
                        CP.enqueue_build!(eng, run.r...)
                    end
                    _validate_static_14!(run.cluster)
                    CP._pack!(eng, run.r..., run.cluster.q, run.cluster.typ)
                    CP.enqueue_prune!(eng, run.r...; mark=true)
                end
                if CP.engine_capacity_sig(eng) != old_sig
                    e.stale_storage = true; e.stale = true
                end
                if _has_mesh(run.cluster)
                    copyto!(run.cluster.order, CP.mesh_order(eng))
                    _sync_mesh_perm!(run.cluster)
                end
            else
                CP.request_build!(L)
            end
        elseif _list_needed(run)
            nb = ws.list
            if nb.rref_z !== nothing && length(nb.rref_x) == N
                @cuda threads=256 blocks=nblk _mc_invalidate_refs_kernel!((nb.rref_x, nb.rref_y, nb.rref_z), run.r, geom)
            end
        end
    end

    st.force_valid = true
    st.energy_valid = full_virial
    e.moved = false
    _sync_pressure_control!(e, st)
    return accepted
end
