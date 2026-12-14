# Included in ParticleDynamics.DeviceEngine. Host-synced Monte Carlo barostat
# attempt entry point (`device_mc_barostat_attempt!`) and fallback handler
# (`_device_mc_barostat_fallback_core!`) covering grid crossings, large volume
# moves, domain rejects, ELL backend, host forces, and `compute_energy=true` steps.

# 1-thread GPU proposal kernel for fallback `:anisotropic` & `:triclinic` MC moves
# (matches `_mc_aniso_propose_kernel!` RNG/math without latching `DN_MC_FALLBACK`).
function _mc_aniso_propose_fallback_kernel!(buf, mc_flags, geom, geom_tri, geom_tri_trial,
                                            m_aff, dV_axes, seed::UInt64, mode::Int32,
                                            min_height::Float64, shrink::Float64, check_grid::Bool)
    T = eltype(geom)
    @inbounds begin
        k = unsafe_trunc(UInt64, buf[_MC_ATTEMPTS])
        w0, w1, w2, w3 = _philox_words(seed, k, 0, _MC_STREAM)
        u_move = _open01(Float64, w0, w1)
        u_acc = _open01(Float64, w2, w3)
        n_axes = mode == _MC_MODE_TRICLINIC ? 6 : 3
        axis = Int(k % UInt64(n_axes)) + 1
        tb = Definitions.triclinic_box_from_geom(geom_tri, Float64)
        dVm = axis <= 3 ? dV_axes[axis] : 0.0
        dSm = axis > 3 ? dV_axes[axis] : 0.0
        new_tb, M, V_old, V_new, d_gamma, ok =
            _mc_aniso_propose_move(tb, axis, u_move, dVm, dSm, min_height)
        h1, h2, h3 = mode == _MC_MODE_TRICLINIC ? Definitions.triclinic_perp_heights(new_tb) :
                     (Float64(new_tb.ax), Float64(new_tb.by), Float64(new_tb.cz))
        need_grid = ok && check_grid && (
            h1 < shrink * buf[_MC_REF] ||
            h2 < shrink * buf[_MC_REF + Int32(1)] ||
            h3 < shrink * buf[_MC_REF + Int32(2)])
        buf[_MC_BOX_SAVE] = Float64(tb.ax); buf[_MC_BOX_SAVE + Int32(1)] = Float64(tb.by); buf[_MC_BOX_SAVE + Int32(2)] = Float64(tb.cz)
        buf[_MC_VOLD] = V_old; buf[_MC_VNEW] = V_new
        buf[_MC_UACC] = u_acc; buf[_MC_AXIS] = Float64(axis)
        buf[_MC_NEED_GRID] = need_grid ? 1.0 : 0.0
        mc_flags[Int32(1)] = ok ? Int32(1) : Int32(0)
        if ok
            geom[1] = T(new_tb.ax); geom[2] = T(new_tb.by); geom[3] = T(new_tb.cz)
            _dev_store_geom_tri!(geom_tri_trial, Float64(new_tb.ax), Float64(new_tb.by), Float64(new_tb.cz),
                                 Float64(new_tb.bx), Float64(new_tb.cx), Float64(new_tb.cy))
            m_aff[1] = M[1]; m_aff[2] = M[2]; m_aff[3] = M[3]
            m_aff[4] = M[4]; m_aff[5] = M[5]; m_aff[6] = M[6]
            buf[_MC_SX] = M[1]; buf[_MC_SY] = M[4]; buf[_MC_SZ] = M[6]
            buf[_MC_PROPOSED_OK] = d_gamma
        else
            buf[_MC_SX] = 1.0; buf[_MC_SY] = 1.0; buf[_MC_SZ] = 1.0
            buf[_MC_PROPOSED_OK] = 0.0
            buf[_MC_ATTEMPTS] += 1.0; buf[_MC_REJECTED_DOM] += 1.0; buf[_MC_ACCEPTED] = 0.0
        end
    end
    return nothing
end

function _mc_scale_triclinic_free_idx_kernel!(rx, ry, rz, idx, m_aff, geom_tri, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    k > length(idx) && return nothing
    @inbounds begin
        i = idx[k]
        m11 = m_aff[1]; m12 = m_aff[2]; m13 = m_aff[3]; m22 = m_aff[4]; m23 = m_aff[5]; m33 = m_aff[6]
        x0 = Float64(rx[i]); y0 = Float64(ry[i]); z0 = Float64(rz[i])
        x = muladd(m11, x0, muladd(m12, y0, m13 * z0)); y = muladd(m22, y0, m23 * z0); z = m33 * z0
        if WRAP
            tb = Definitions.triclinic_box_from_geom(geom_tri, Float64)
            x, y, z = Definitions.triclinic_wrap(tb, x, y, z)
        end
        rx[i] = T(x); ry[i] = T(y); rz[i] = T(z)
    end
    return nothing
end

function _mc_scale_triclinic_mol_kernel!(rx, ry, rz, mol_off, mol_atoms, mol_parent, mol_mass,
                                         wx, wy, wz, m_aff, geom_tri_old, geom_tri_new, ::Val{WRAP}) where {WRAP}
    T = eltype(rx)
    m = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    nmol = length(mol_off) - Int32(1)
    m > nmol && return nothing
    @inbounds begin
        s0 = mol_off[m]; s1 = mol_off[m + Int32(1)] - Int32(1)
        m11 = m_aff[1]; m12 = m_aff[2]; m13 = m_aff[3]; m22 = m_aff[4]; m23 = m_aff[5]; m33 = m_aff[6]
        tb_old = Definitions.triclinic_box_from_geom(geom_tri_old, Float64)
        tb_new = Definitions.triclinic_box_from_geom(geom_tri_new, Float64)
        Mtot = 0.0; cx = 0.0; cy = 0.0; cz = 0.0
        for k in s0:s1
            idx = mol_atoms[k]
            xk = Float64(rx[idx]); yk = Float64(ry[idx]); zk = Float64(rz[idx])
            if WRAP
                p = mol_parent[k]
                if p > Int32(0)
                    px = Float64(wx[p]); py = Float64(wy[p]); pz = Float64(wz[p])
                    d = Definitions.triclinic_delta(tb_old, xk - px, yk - py, zk - pz)
                    xk = px + d[1]; yk = py + d[2]; zk = pz + d[3]
                end
            end
            wx[k] = eltype(wx)(xk); wy[k] = eltype(wy)(yk); wz[k] = eltype(wz)(zk)
            mk = Float64(mol_mass[k]); Mtot += mk; cx += mk * xk; cy += mk * yk; cz += mk * zk
        end
        invM = 1.0 / Mtot; cx *= invM; cy *= invM; cz *= invM
        dx = (m11 - 1.0) * cx + m12 * cy + m13 * cz
        dy = (m22 - 1.0) * cy + m23 * cz
        dz = (m33 - 1.0) * cz
        for k in s0:s1
            idx = mol_atoms[k]
            xk = Float64(wx[k]) + dx; yk = Float64(wy[k]) + dy; zk = Float64(wz[k]) + dz
            if WRAP
                xk, yk, zk = Definitions.triclinic_wrap(tb_new, xk, yk, zk)
            end
            rx[idx] = T(xk); ry[idx] = T(yk); rz[idx] = T(zk)
        end
    end
    return nothing
end

function _mc_scale_triclinic_all!(run, bar::DeviceMonteCarloBarostat)
    nfree = length(bar.free_idx); nbmol = length(bar.mol_off) - 1; nlarge = length(bar.lmol_atom_off) - 1
    for (coords, wrap) in ((run.r, Val(true)), (bar.unwrap, Val(false)))
        coords === nothing && continue
        if nfree > 0
            @cuda threads=256 blocks=cld(nfree, 256) _mc_scale_triclinic_free_idx_kernel!(
                coords..., bar.free_idx, bar.m_affine, bar.geom_triclinic_trial, wrap)
        end
        if bar.waters !== nothing && length(bar.waters[1]) > 0
            atoms = bar.waters[1]
            @cuda threads=128 blocks=cld(length(atoms), 128) _baro_scale_triclinic_water_kernel!(
                coords..., atoms, bar.water_f23, bar.m_affine, bar.geom_triclinic, bar.geom_triclinic_trial, wrap)
        end
        if nbmol > 0
            @cuda threads=128 blocks=cld(nbmol, 128) _mc_scale_triclinic_mol_kernel!(
                coords..., bar.mol_off, bar.mol_atoms, bar.mol_parent, bar.mol_mass,
                bar.whole_x, bar.whole_y, bar.whole_z, bar.m_affine, bar.geom_triclinic, bar.geom_triclinic_trial, wrap)
        end
        if nlarge > 0
            @cuda threads=32 blocks=cld(nlarge, 32) _mc_scale_triclinic_mol_kernel!(
                coords..., bar.lmol_atom_off, bar.lmol_atoms, bar.lmol_parent, bar.lmol_mass,
                bar.lwhole_x, bar.lwhole_y, bar.lwhole_z, bar.m_affine, bar.geom_triclinic, bar.geom_triclinic_trial, wrap)
        end
    end
    return nothing
end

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
    old_tb = st.triclinic_box
    is_aniso = (bar.mode == _MC_MODE_ANISO || bar.mode == _MC_MODE_TRICLINIC)
    is_tri = (bar.mode == _MC_MODE_TRICLINIC)
    vmode = full_virial ? :full : :none
    use_f64_u = run.cluster !== nothing && !_host_forces(run) &&
                !run.cluster.replace_pairs && run.cluster.tri === nothing && run.cluster.dw2 === nothing &&
                _mc_use_scalar_energy(run.cluster.eng)

    # 1. Save current (r, unwrap, f, Epot, Vglobal, aux DOFs) on GPU
    nblk = cld(max(N, 1), 256)
    @cuda threads=256 blocks=nblk _mc_save_state_kernel!(
        bar.r_save..., bar.f_save..., bar.Epot_save, run.r..., run.f..., run.energy)
    if bar.unwrap !== nothing
        @cuda threads=256 blocks=nblk _mc_copy3_kernel!(bar.unwrap_save..., bar.unwrap...)
    end
    if full_virial && bar.Vglobal_save !== nothing && b.Vglobal !== nothing
        @cuda threads=6 blocks=1 _mc_copy_vglobal_kernel!(bar.Vglobal_save, b.Vglobal)
    end
    _aux_mc_save!(run, bar)

    # 2. Deterministic Float64 U_old (exact E_scalar + mesh acc[1] on :cluster, or Σ Epot on ELL/host)
    if use_f64_u
        cb = run.cluster
        CP._pack_coords!(cb.eng, run.r..., cb.q)
        _mc_fallback_eval_u64!(bar, _MC_UOLD, run, cb, geom; with_forces=false)
    else
        _mc_reduce_energy!(bar.buf, _MC_UOLD, bar.reduce_scratch, run.energy)
    end

    # 3. Propose trial volume & box using counter-based Philox RNG on GPU
    if is_aniso
        @cuda threads=1 blocks=1 _mc_aniso_propose_fallback_kernel!(
            bar.buf, bar.mc_flags, geom, bar.geom_triclinic, bar.geom_triclinic_trial,
            bar.m_affine, bar.dV_max_axes, bar.seed, bar.mode, bar.min_box_cutoff,
            CP.GEOMETRY_SHRINK, bar.check_grid)
        hbuf = Array(bar.buf)
        proposed_ok = Array(view(bar.mc_flags, 1:1))[1] != Int32(0)
    else
        @cuda threads=1 blocks=1 _mc_propose_kernel!(
            bar.buf, geom, bar.seed, bar.mode, bar.min_box_cutoff, CP.GEOMETRY_SHRINK, bar.check_grid)
        hbuf = Array(bar.buf)
        proposed_ok = hbuf[Int(_MC_PROPOSED_OK)] != 0.0
    end

    need_grid = hbuf[Int(_MC_NEED_GRID)] != 0.0
    sx = hbuf[Int(_MC_SX)]; sy = hbuf[Int(_MC_SY)]; sz = hbuf[Int(_MC_SZ)]

    if !proposed_ok
        if use_f64_u
            @cuda threads=256 blocks=nblk _mc_save_state_kernel!(
                run.r..., run.f..., run.energy, bar.r_save..., bar.f_save..., bar.Epot_save)
        end
        if !is_aniso
            @cuda threads=1 blocks=1 _mc_decide_kernel!(
                bar.buf, bar.pressure_xy, bar.pressure_z, bar.kT, bar.n_mol, bar.V0, bar.tune, Val(true))
        end
        _sync_pressure_control!(e, st)
        return false
    end

    Tbox = eltype(geom)
    trial_tb = nothing
    if is_aniso
        gt_new = Array(bar.geom_triclinic_trial)
        trial_tb = Definitions.TriclinicBox3{Tbox}(gt_new[1], gt_new[2], gt_new[3], gt_new[4], gt_new[5], gt_new[6])
        trial_box = (trial_tb.ax, trial_tb.by, trial_tb.cz)
    else
        trial_box = (Tbox(sx * Float64(old_box[1])), Tbox(sy * Float64(old_box[2])), Tbox(sz * Float64(old_box[3])))
    end

    # 4. If trial box shrank beyond GEOMETRY_SHRINK * L_ref (or triclinic shear changed), re-center neighbor grid cleanly
    if need_grid || is_tri
        box_setup = is_tri ? trial_tb : Tuple(Array(geom))
        ref_new = is_tri ? collect(Definitions.triclinic_perp_heights(Definitions.triclinic_box_from_geom(trial_tb, Float64))) :
                           Float64.(collect(trial_box))
        if !is_tri
            trial_box = box_setup
        end
        if run.cluster !== nothing
            realloc = CP.setup!(run.cluster.eng, box_setup)
            realloc && _sync_mesh_perm!(run.cluster)
            need_grid && copyto!(view(bar.buf, Int(_MC_REF):Int(_MC_REF + 2)), ref_new)
            need_grid && (e.stale = true)
            realloc && (e.stale = true; e.stale_storage = true)
        elseif _list_needed(run)
            realloc = NL.set_device_box!(ws, trial_box, run.r)
            copyto!(view(bar.buf, Int(_MC_REF):Int(_MC_REF + 2)), ref_new)
            e.stale = true
            realloc && (e.stale_storage = true)
        end
    end

    # 5. Save mesh influence arrays (O(1) D2D copy for fast reject), scale molecules & refresh influence
    if b.solver !== nothing && bar.G_save !== nothing
        _copy_infl_host!(bar.G_save, _solver_influence_bufs(b.solver))
        full_virial && _copy_infl_host!(bar.Vc_save, _solver_vc_bufs(b.solver))
    end
    if b.dsolver !== nothing && bar.dG_save !== nothing
        _copy_infl_host!(bar.dG_save, _solver_influence_bufs(b.dsolver))
        full_virial && _copy_infl_host!(bar.dVc_save, _solver_vc_bufs(b.dsolver))
    end
    is_tri ? _mc_scale_triclinic_all!(run, bar) : _mc_scale_all!(run, bar, geom)
    _aux_mc_scale!(run, bar, geom)
    any_pre_mesh(run) && any_aux_dof(run) && features_pre_mesh!(run)
    run.cluster !== nothing && _enqueue_sync_cluster_geom!(run.cluster.eng, is_tri ? bar.geom_triclinic_trial : geom)
    if b.solver !== nothing
        if _solver_is_bcc(b.solver)
            b.solver.box = Float64.(trial_box)
            ES._refresh_background!(b.solver)
            ES._ensure_bcc_influence_table!(b.solver, Float64.(trial_box)) && (e.stale = true)
            ES.device_influence!(b.solver, geom; virial_mode=vmode)
        else
            ES.ensure_influence_table!(b.solver, trial_box) && (e.stale = true)
            ES.device_influence!(b.solver, geom; virial_mode=vmode)
        end
    end
    if b.dsolver !== nothing
        if _solver_is_bcc(b.dsolver)
            b.dsolver.box = Float64.(trial_box)
            ES._refresh_dispersion_zero_mode!(b.dsolver)
            ES._ensure_bcc_influence_table!(b.dsolver, Float64.(trial_box)) && (e.stale = true)
            ES.device_dispersion_influence!(b.dsolver, geom; virial_mode=vmode)
        else
            ES.ensure_dispersion_influence_table!(b.dsolver, trial_box) && (e.stale = true)
            ES.device_dispersion_influence!(b.dsolver, geom; virial_mode=vmode)
        end
    end

    # 6. Evaluate trial energy U_new = U(r_new, box_new) on GPU
    ws.box = trial_box
    old_sig = run.cluster === nothing ? nothing : CP.engine_capacity_sig(run.cluster.eng)
    max_ds_fb = run.cluster === nothing ? 0.0 : _mc_max_dscale(run.cluster.eng)
    fast_buffered = run.cluster !== nothing && !_host_forces(run) && !need_grid && !is_tri &&
                    !run.cluster.replace_pairs && run.cluster.tri === nothing && run.cluster.dw2 === nothing &&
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
        @cuda threads=1 blocks=1 _mc_mark_prune_box_kernel!(bar.buf, geom)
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
    if is_aniso
        @cuda threads=1 blocks=1 _mc_aniso_decide_kernel!(
            bar.buf, bar.mc_flags, bar.pressure_tensor, bar.kT, bar.n_mol)
    else
        @cuda threads=1 blocks=1 _mc_decide_kernel!(
            bar.buf, bar.pressure_xy, bar.pressure_z, bar.kT, bar.n_mol, bar.V0, bar.tune, Val(false))
    end

    accepted = Array(view(bar.buf, Int(_MC_ACCEPTED):Int(_MC_ACCEPTED)))[1] != 0.0

    if accepted
        if is_aniso
            copyto!(bar.geom_triclinic, bar.geom_triclinic_trial)
            (is_tri || old_tb !== nothing) && (st.triclinic_box = trial_tb)
        end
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
        run.cluster !== nothing && _enqueue_sync_cluster_geom!(run.cluster.eng, is_tri ? bar.geom_triclinic : geom)
        @cuda threads=256 blocks=nblk _mc_save_state_kernel!(
            run.r..., run.f..., run.energy, bar.r_save..., bar.f_save..., bar.Epot_save)
        if bar.unwrap !== nothing
            @cuda threads=256 blocks=nblk _mc_copy3_kernel!(bar.unwrap..., bar.unwrap_save...)
        end
        _aux_mc_restore!(run, bar)
        any_pre_mesh(run) && any_aux_dof(run) && features_pre_mesh!(run)
        if full_virial && bar.Vglobal_save !== nothing && b.Vglobal !== nothing
            @cuda threads=6 blocks=1 _mc_copy_vglobal_kernel!(b.Vglobal, bar.Vglobal_save)
        end
        if b.solver !== nothing && bar.G_save !== nothing
            _copy_infl_host!(_solver_influence_bufs(b.solver), bar.G_save)
            full_virial && _copy_infl_host!(_solver_vc_bufs(b.solver), bar.Vc_save)
            if _solver_is_bcc(b.solver)
                b.solver.box = Float64.(old_box)
                ES._refresh_background!(b.solver)
            end
        elseif b.solver !== nothing
            if _solver_is_bcc(b.solver)
                b.solver.box = Float64.(old_box)
                ES._refresh_background!(b.solver)
            end
            ES.device_influence!(b.solver, geom; virial_mode=vmode)
        end
        if b.dsolver !== nothing && bar.dG_save !== nothing
            _copy_infl_host!(_solver_influence_bufs(b.dsolver), bar.dG_save)
            full_virial && _copy_infl_host!(_solver_vc_bufs(b.dsolver), bar.dVc_save)
            if _solver_is_bcc(b.dsolver)
                b.dsolver.box = Float64.(old_box)
                ES._refresh_dispersion_zero_mode!(b.dsolver)
            end
        elseif b.dsolver !== nothing
            if _solver_is_bcc(b.dsolver)
                b.dsolver.box = Float64.(old_box)
                ES._refresh_dispersion_zero_mode!(b.dsolver)
            end
            ES.device_dispersion_influence!(b.dsolver, geom; virial_mode=vmode)
        end

        if _host_forces(run)
            st.box3 = old_box
        end
        ws.box = old_box
        st.triclinic_box = old_tb
        if (need_grid || is_tri) && run.cluster !== nothing
            if is_tri
                CP.setup!(run.cluster.eng, old_tb !== nothing ? old_tb : old_box)
            else
                CP.set_engine_box!(run.cluster.eng, old_box)
            end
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
                @cuda threads=1 blocks=1 _mc_mark_prune_box_kernel!(bar.buf, geom)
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
