# Included in ParticleDynamics.DeviceEngine. Device-resident isotropic C-rescale
# barostat (Bernetti & Bussi 2020): event & grid-check kernels, virial/event
# launchers, host-boundary box synchronization, and `DN_CRESCALE_FALLBACK` recovery.

# ---- C-rescale event & grid-check kernels (one thread) -------------------------------
function _baro_event_kernel!(buf, geom, vglobal, state, P0::Float64, kT::Float64, kappa::Float64, tau::Float64,
                             h::Float64, units::Float64, seed::UInt64, shrink::Float64)
    T = eltype(geom)
    @inbounds begin
        W = buf[_BARO_W]
        if vglobal !== nothing
            W += Float64(vglobal[1]) + Float64(vglobal[2]) + Float64(vglobal[3])
        end
        Lold1 = Float64(geom[1]); Lold2 = Float64(geom[2]); Lold3 = Float64(geom[3])
        L1 = buf[_BARO_L64]; L2 = buf[_BARO_L64 + 1]; L3 = buf[_BARO_L64 + 2]
        V = L1 * L2 * L3
        P = units * kT / V + W / (3V)
        lam = sqrt(V)
        drift = kappa * lam / (2tau) * (P - P0 + kT / (2V))
        amp = sqrt(kT * kappa / (2tau))
        k = unsafe_trunc(UInt64, buf[_BARO_EVENTS])
        w0, w1, w2, _ = _philox_words(seed, k, 0, _BARO_STREAM)
        R, _ = _box_muller(_open01(Float64, w0, w1), (Float64(w2) + 0.5) * 2.0^-32)
        lam2 = lam + h * drift + sqrt(h) * amp * R
        s = lam2 > 0 ? cbrt(lam2 * lam2 / V) : -1.0
        L1_64 = s * L1; L2_64 = s * L2; L3_64 = s * L3
        T1 = T(L1_64); T2 = T(L2_64); T3 = T(L3_64)
        L1n = Float64(T1); L2n = Float64(T2); L3n = Float64(T3)
        valid_vol = isfinite(s) && s > 0.0 && isfinite(L1n) && isfinite(L2n) && isfinite(L3n) &&
                    L1n > 0.0 && L2n > 0.0 && L3n > 0.0
        if !valid_vol
            if state[NL.DN_ERROR] == Int64(0)
                state[NL.DN_ERROR] = DN_BAROSTAT_ERROR
                state[NL.DN_VALID] = Int64(0)
            end
            buf[_BARO_S] = 1.0
            buf[_BARO_SX] = 1.0; buf[_BARO_SY] = 1.0; buf[_BARO_SZ] = 1.0
            buf[_BARO_LOLD] = Lold1; buf[_BARO_LOLD + 1] = Lold2; buf[_BARO_LOLD + 2] = Lold3
            buf[_BARO_NEED_GRID] = 0.0
            return nothing
        end
        # The cluster/cell grid covers boxes down to `shrink` × the box of its host setup.
        # Valid shrinkage past `shrink` applies the box & coordinate scaling, then latches
        # `DN_CRESCALE_FALLBACK` right after scaling so the host boundary re-centers the grid,
        # recaptures graphs, and resumes this step cleanly from its rebuild section.
        need_grid = (L1n < shrink * buf[_BARO_REF]) ||
                    (L2n < shrink * buf[_BARO_REF + 1]) ||
                    (L3n < shrink * buf[_BARO_REF + 2])
        buf[_BARO_L64] = L1_64; buf[_BARO_L64 + 1] = L2_64; buf[_BARO_L64 + 2] = L3_64
        buf[_BARO_LOLD] = Lold1; buf[_BARO_LOLD + 1] = Lold2; buf[_BARO_LOLD + 2] = Lold3
        geom[1] = T1; geom[2] = T2; geom[3] = T3
        buf[_BARO_SX] = L1n / Lold1; buf[_BARO_SY] = L2n / Lold2; buf[_BARO_SZ] = L3n / Lold3
        buf[_BARO_S] = s
        buf[_BARO_P] = P
        buf[_BARO_DV] += (s^3 - 1) * V
        buf[_BARO_EVENTS] += 1
        buf[_BARO_NEED_GRID] = need_grid ? 1.0 : 0.0
    end
    return nothing
end

function _baro_check_grid_kernel!(buf, state, counts)
    @inbounds if buf[_BARO_NEED_GRID] != 0.0
        if state[NL.DN_ERROR] == Int64(0)
            state[NL.DN_ERROR] = DN_CRESCALE_FALLBACK
            state[NL.DN_VALID] = Int64(0)
            state[NL.DN_SECTION] = Int64(1)
        end
        if counts !== nothing && counts[CP.CL_ERR] == Int32(0)
            counts[CP.CL_ERR] = CP.CL_ERR_CAPACITY
        end
    end
    return nothing
end

# Helper to launch fused orthorhombic virial body (`rows/vbond + water_f23 + stars` in 1 launch).
function _enqueue_fused_virial_body!(run, bar::DeviceCRescale, geom, ::Val{ROW_MODE}; launch::Bool=true) where {ROW_MODE}
    ws = run.neighbors; state = ws.state; N = length(run.r[1])
    has_w_fast = bar.waters !== nothing && bar.water_f23 !== nothing && length(bar.waters[1]) > 0
    has_w_slow = bar.waters !== nothing && bar.water_f23 === nothing && length(bar.waters[1]) > 0
    cs = bar.clusters === nothing ? nothing : bar.clusters.stars
    cg = bar.clusters === nothing ? nothing : bar.clusters.general
    has_s = cs !== nothing && cs.n > 0
    nb_row = ROW_MODE === :none ? Int32(0) : Int32(cld(max(N, 1), 256))
    nb_w = has_w_fast ? Int32(cld(length(bar.waters[1]), 256)) : Int32(0)
    nb_s = has_s ? Int32(cld(cs.n, 256)) : Int32(0)
    nb_tot = nb_row + nb_w + nb_s
    if nb_tot > Int32(0)
        atoms_a = has_w_fast ? bar.waters[1] : nothing
        wf23_a = has_w_fast ? bar.water_f23 : nothing
        st_a = has_s ? CC.star_topo(cs) : nothing
        si_a = has_s ? CC.star_invm(cs) : nothing
        f32_rel = (force_eltype(run) === Float32)
        args = (state, _baro_fused_virial_body_kernel!, bar.buf, run.virial, run.fx, run.r, run.f,
                atoms_a, wf23_a, st_a, si_a, geom, Int32(N), nb_row, nb_w,
                Val(ROW_MODE), Val(has_w_fast), Val(has_s), Val(f32_rel))
        kf = @cuda launch=false NL._device_if_valid!(args...)
        launch && kf(args...; threads=256, blocks=Int(nb_tot))
    end
    if has_w_slow
        atoms, im = bar.waters
        k2 = @cuda launch=false NL._device_if_valid!(state, _baro_water_kernel!, bar.buf, run.r..., run.f..., atoms, im, geom)
        launch && k2(state, _baro_water_kernel!, bar.buf, run.r..., run.f..., atoms, im, geom;
                     threads=256, blocks=cld(length(atoms), 256))
    end
    if cg !== nothing && cg.n > 0
        a2g = (state, _baro_general_cluster_kernel!, bar.buf, run.r, run.f, CC.gen_topo(cg), CC.gen_bufs(cg), geom)
        k2g = @cuda launch=false NL._device_if_valid!(a2g...)
        launch && k2g(a2g...; threads=256, blocks=cld(cg.n, 256))
    end
    return nothing
end

# Helper to launch fused orthorhombic scale (`free + water_f23 + stars + unwrap + optional posq` in 1 launch).
function _enqueue_fused_ortho_scale!(run, bar::DeviceCRescale, geom; launch::Bool=true, pack_posq::Bool=false)
    ws = run.neighbors; state = ws.state; N = length(run.r[1])
    has_w_fast = bar.waters !== nothing && bar.water_f23 !== nothing && length(bar.waters[1]) > 0
    has_w_slow = bar.waters !== nothing && bar.water_f23 === nothing && length(bar.waters[1]) > 0
    cs = bar.clusters === nothing ? nothing : bar.clusters.stars
    cg = bar.clusters === nothing ? nothing : bar.clusters.general
    has_s = cs !== nothing && cs.n > 0
    has_unw = bar.unwrap !== nothing
    nb_free = bar.has_free ? Int32(cld(max(N, 1), 256)) : Int32(0)
    nb_w = has_w_fast ? Int32(cld(length(bar.waters[1]), 256)) : Int32(0)
    nb_s = has_s ? Int32(cld(cs.n, 256)) : Int32(0)
    nb_tot = nb_free + nb_w + nb_s
    if nb_tot > Int32(0)
        posq_cfg, charged = pack_posq ? _rw_posq_cfg(run, true) : (nothing, false)
        un_a = has_unw ? bar.unwrap : nothing
        atoms_a = has_w_fast ? bar.waters[1] : nothing
        wf23_a = has_w_fast ? bar.water_f23 : nothing
        st_a = has_s ? CC.star_topo(cs) : nothing
        si_a = has_s ? CC.star_invm(cs) : nothing
        args = (state, _baro_fused_scale_kernel!, run.r, un_a, bar.in_water, atoms_a, wf23_a,
                st_a, si_a, bar.buf, geom, posq_cfg, nb_free, nb_w,
                Val(bar.has_free), Val(has_w_fast), Val(has_s), Val(has_unw), Val(pack_posq), Val(charged))
        ks = @cuda launch=false NL._device_if_valid!(args...)
        launch && ks(args...; threads=256, blocks=Int(nb_tot))
    end
    if has_w_slow
        atoms = bar.waters[1]
        for (coords, wrap) in ((run.r, Val(true)), (bar.unwrap, Val(false)))
            coords === nothing && continue
            k5 = @cuda launch=false NL._device_if_valid!(state, _baro_scale_water_kernel!, coords..., atoms, bar.water_f23, bar.buf, geom, wrap)
            launch && k5(state, _baro_scale_water_kernel!, coords..., atoms, bar.water_f23, bar.buf, geom, wrap; threads=128, blocks=cld(length(atoms), 128))
        end
    end
    if cg !== nothing && cg.n > 0
        for (coords, wrap) in ((run.r, Val(true)), (bar.unwrap, Val(false)))
            coords === nothing && continue
            a5g = (state, _baro_scale_general_cluster_kernel!, coords, CC.gen_topo(cg), CC.gen_bufs(cg), bar.buf, geom, wrap)
            k5g = @cuda launch=false NL._device_if_valid!(a5g...)
            launch && k5g(a5g...; threads=256, blocks=cld(cg.n, 256))
        end
    end
    return nothing
end

# ---- Virial & C-rescale launchers ----------------------------------------------------
"""Molecular virial of the completed step into the barostat buffer (end of every sampled
step of a run with device pressure control); `launch=false` compiles only."""
function enqueue_virial_sample!(run, b; launch::Bool=true)
    bar = b.barostat; bar isa DeviceCRescale || return nothing
    if bar.mode != _CR_MODE_ISO
        return enqueue_virial_tensor_sample!(run, b; launch)
    end
    ws = run.neighbors; geom = ws.geom; state = ws.state
    k0 = @cuda launch=false NL._device_if_valid!(state, _baro_zero_kernel!, bar.buf)
    launch && k0(state, _baro_zero_kernel!, bar.buf; threads=1, blocks=1)
    _enqueue_fused_virial_body!(run, bar, geom, Val(:full); launch)
    return nothing
end

"""Molecular virial from the pairs' virial trace of a trace step (no energies, no per-particle
virial rows): Σ r·f of the pair kernels, minus the rigid waters' intramolecular term; the event
adds the mesh's global virial. `launch=false` compiles only."""
function enqueue_virial_trace_sample!(run, b; launch::Bool=true)
    bar = b.barostat; bar isa DeviceCRescale || return nothing
    ws = run.neighbors; geom = ws.geom; state = ws.state; vtr = b.eng.vtrace
    k0 = @cuda launch=false NL._device_if_valid!(state, _baro_trace_kernel!, bar.buf, vtr)
    launch && k0(state, _baro_trace_kernel!, bar.buf, vtr; threads=1, blocks=1)
    _enqueue_fused_virial_body!(run, bar, geom, Val(:none); launch)
    return nothing
end

"""Full molecular virial sample using the fast `VTRACE` pair kernels (`E=false, trace=true`)
plus bonded virial rows (`vbond`, skipped when bonded families reduced directly into `vtrace`)
and intramolecular rigid-water & constraint-cluster virials."""
function enqueue_virial_trace_full_sample!(run, b; launch::Bool=true, skip_vbond_rows::Bool=false)
    bar = b.barostat; bar isa DeviceCRescale || return nothing
    ws = run.neighbors; geom = ws.geom; state = ws.state; vtr = b.eng.vtrace
    k0 = @cuda launch=false NL._device_if_valid!(state, _baro_trace_kernel!, bar.buf, vtr)
    launch && k0(state, _baro_trace_kernel!, bar.buf, vtr; threads=1, blocks=1)
    has_vb = !skip_vbond_rows && _find(run.fx, Val(:vbond)) !== nothing
    if has_vb
        _enqueue_fused_virial_body!(run, bar, geom, Val(:vbond); launch)
    else
        _enqueue_fused_virial_body!(run, bar, geom, Val(:none); launch)
    end
    return nothing
end

"""Can the step before an event use a trace step? Requires isotropic C-rescale, no LJ
bond-exclusion corrections, and features without per-particle virial rows (external
potentials with `provides_vtrace(pot)` and `AuxiliaryDOFFeature` are supported)."""
function virial_trace_ok(run)
    run.cluster === nothing && return false
    bar = run.cluster.barostat
    (bar isa DeviceCRescale && bar.mode != _CR_MODE_ISO) && return false
    run.cluster.eng.corrections === nothing || return false
    return all(f -> f isa Union{UnwrapFeature,MassFeature,RigidWaterFeature,COMRemoverFeature} ||
                    (f isa ExternalPotentialFeature && f.capturable && _ext_provides_vtrace(f.pot)) ||
                    _is_aux_dof_feature(f), run.features)
end

"""Refresh reciprocal influence tables for C-rescale `:trace` mode (may run in parallel
with direct-space pairs and mesh spreading after box scaling)."""
function _enqueue_crescale_influence!(b, geom; launch::Bool=true)
    _enqueue_solver_influence!(b.solver, geom; launch, virial_mode=:trace)
    hasproperty(b, :dsolver) && _enqueue_disp_influence!(b.dsolver, geom; launch, virial_mode=:trace)
    return nothing
end

function _sync_geom_cast_kernel!(dst, src)
    t = threadIdx().x
    if t <= length(dst) && t <= length(src)
        @inbounds dst[t] = eltype(dst)(src[t])
    end
    return nothing
end

function _enqueue_sync_cluster_geom!(eng, geom; state=nothing, launch::Bool=true)
    eng === nothing && return nothing
    lg = eng.list.geom
    lg === geom && return nothing
    nt = min(length(lg), length(geom))
    nt > 0 || return nothing
    if state === nothing
        k = @cuda launch=false _sync_geom_cast_kernel!(lg, geom)
        launch && k(lg, geom; threads=32, blocks=1)
    else
        k = @cuda launch=false NL._device_if_valid!(state, _sync_geom_cast_kernel!, lg, geom)
        launch && k(state, _sync_geom_cast_kernel!, lg, geom; threads=32, blocks=1)
    end
    return nothing
end

"""Enqueue one device C-rescale event (inside a capture or eagerly) after the drift and
the position constraints of an event step; it reads the virial of the sampled step
before. `launch=false` compiles only; `influence=false` defers reciprocal table refresh
so a parallel graph branch can overlap it with direct-space pairs and mesh spread."""
function enqueue_crescale!(run, b; launch::Bool=true, influence::Bool=true, pack_posq::Bool=false)
    bar = b.barostat; bar isa DeviceCRescale || return nothing
    if bar.mode != _CR_MODE_ISO
        return enqueue_aniso_crescale!(run, b; launch, influence)
    end
    ws = run.neighbors; geom = ws.geom; N = length(run.r[1]); state = ws.state
    vg = b.Vglobal
    k3 = @cuda launch=false NL._device_if_valid!(state, _baro_event_kernel!, bar.buf, geom, vg, state, bar.pressure, bar.kT,
        bar.compressibility, bar.tau, bar.h, bar.units, bar.seed, CP.GEOMETRY_SHRINK)
    launch && k3(state, _baro_event_kernel!, bar.buf, geom, vg, state, bar.pressure, bar.kT, bar.compressibility, bar.tau,
                 bar.h, bar.units, bar.seed, CP.GEOMETRY_SHRINK; threads=1, blocks=1)
    _enqueue_sync_cluster_geom!(b.eng, geom; state, launch)
    _enqueue_fused_ortho_scale!(run, bar, geom; launch, pack_posq)
    for refs in _exact_list_refs(run, b)
        k6 = @cuda launch=false NL._device_if_valid!(state, _baro_invalidate_refs_kernel!, refs, run.r, bar.buf, geom)
        launch && k6(state, _baro_invalidate_refs_kernel!, refs, run.r, bar.buf, geom; threads=256, blocks=cld(max(N, 1), 256))
    end
    cnts = b.eng === nothing ? nothing : CP.engine_counts(b.eng)
    k7 = @cuda launch=false NL._device_if_valid!(state, _baro_check_grid_kernel!, bar.buf, state, cnts)
    launch && k7(state, _baro_check_grid_kernel!, bar.buf, state, cnts; threads=1, blocks=1)
    influence && _enqueue_crescale_influence!(b, geom; launch)
    return nothing
end

# Reference positions of the run's exact lists: the ELL rows (always displacement-triggered) and
# a cluster list without fixed intervals.
function _exact_list_refs(run, b)
    out = Any[]
    nb = run.neighbors.list
    (nb.rref_z !== nothing && length(nb.rref_x) == length(run.r[1])) && push!(out, (nb.rref_x, nb.rref_y, nb.rref_z))
    eng = b.eng
    (eng isa CP.ClusterPairEngine && eng.list.nstlist == 0) && push!(out, (eng.list.rx0, eng.list.ry0, eng.list.rz0))
    return out
end

"""Refresh full 6-component reciprocal virial coefficients at the current device box
(needed only when full tensor observables or explicit host evaluations run after fast
`:trace`/`:none` barostat refreshes)."""
function _refresh_baro_full_virial!(run)
    _has_barostat(run) || return nothing
    geom = run.neighbors.geom
    if run.cluster === nothing
        run.mesh === nothing || _enqueue_solver_influence!(run.mesh.solver, geom; virial_mode=:full)
        return nothing
    end
    b = run.cluster
    _enqueue_solver_influence!(b.solver, geom; virial_mode=:full)
    _enqueue_disp_influence!(b.dsolver, geom; virial_mode=:full)
    return nothing
end

"""Host mirrors of the device box after device events (boundaries only: one small read)."""
function sync_device_box!(e, st)
    _has_barostat(e.run) || return nothing
    if e.run.cluster === nothing   # ELL run
        g = Array(e.run.neighbors.geom); box = (g[1], g[2], g[3])
        box == st.box3 && return nothing
        st.box3 = box; e.run.neighbors.box = box; e.graph_box = box
        if e.run.mesh !== nothing
            _sync_solver_box_host!(e.run.mesh.solver, box, e.run.neighbors.geom; disp=false, virial_mode=:full) && (e.stale = true)
        end
        bar = e.run.barostat
        if bar isa DeviceCRescale && _list_needed(e.run)
            ref = Array(view(bar.buf, _BARO_REF:_BARO_REF + 2))
            if any(d -> Float64(box[d]) < (CP.GEOMETRY_SHRINK + 0.005) * ref[d], 1:3)
                realloc = NL.set_device_box!(e.run.neighbors, box, e.run.r)
                copyto!(view(bar.buf, _BARO_REF:_BARO_REF + 2), Float64.(collect(box)))
                e.stale = true
                realloc && (e.stale_storage = true)
            end
        end
        return nothing
    end
    b = e.run.cluster
    g = Array(e.run.neighbors.geom)
    box = (g[1], g[2], g[3])
    bar = b.barostat
    tri_bar = bar isa DeviceCRescale && bar.mode == _CR_MODE_TRI
    if box == st.box3
        if tri_bar
            gt = Array(bar.geom_triclinic)
            Tst = SC.coord_eltype(st)
            st.triclinic_box = Definitions.TriclinicBox3{Tst}(gt[1], gt[2], gt[3], gt[4], gt[5], gt[6])
        end
        return nothing
    end
    st.box3 = box
    e.run.neighbors.box = box
    CP.set_engine_box!(b.eng, box)
    if b.solver !== nothing
        _sync_solver_box_host!(b.solver, box, e.run.neighbors.geom; disp=false, virial_mode=:full) && (e.stale = true)
    end
    if b.dsolver !== nothing
        _sync_solver_box_host!(b.dsolver, box, e.run.neighbors.geom; disp=true, virial_mode=:full) && (e.stale = true)
    end
    bar = b.barostat
    if bar isa DeviceCRescale
        if bar.mode == _CR_MODE_TRI
            gt = Array(bar.geom_triclinic)
            Tst = SC.coord_eltype(st)
            st.triclinic_box = Definitions.TriclinicBox3{Tst}(gt[1], gt[2], gt[3], gt[4], gt[5], gt[6])
        end
        ref = Array(view(bar.buf, _BARO_REF:_BARO_REF + 2))
        chk_len = (bar.mode == _CR_MODE_TRI && st.triclinic_box !== nothing) ?
            Definitions.triclinic_perp_heights(Definitions.triclinic_box_from_geom(st.triclinic_box, Float64)) :
            Float64.(box)
        if any(d -> chk_len[d] < (CP.GEOMETRY_SHRINK + 0.005) * ref[d], 1:3)
            box_setup = (bar.mode == _CR_MODE_TRI && st.triclinic_box !== nothing) ? st.triclinic_box : box
            realloc = CP.setup!(b.eng, box_setup)
            realloc && _sync_mesh_perm!(b)
            copyto!(view(bar.buf, _BARO_REF:_BARO_REF + 2), collect(chk_len))
            e.stale = true
            realloc && (e.stale_storage = true)
        end
    end
    e.graph_box = box   # the graphs read the device box: no recapture unless stale
    return nothing
end

"""Recover cleanly from a `DeviceCRescale` box shrinkage past `CP.GEOMETRY_SHRINK * L_ref`:
re-center the neighbor grid and spectral tables at the already-scaled device box, recapture
graphs, finish the interrupted event step from its rebuild section (without re-running drift
or the barostat event), and replay any skipped steps."""
function _recover_crescale_fallback!(e, st, status)
    run = e.run; ws = run.neighbors
    b = _baro_ctx(run); bar = b.barostat::DeviceCRescale
    lost = e.launched - (status.step - e.device_step0)
    1 <= lost <= length(e.flags) ||
        error("Device engine C-rescale fallback recovery: $lost skipped steps, $(length(e.flags)) recorded")
    flags = copy(e.flags[end - lost + 1:end]); section = NL.section_of(ws)
    g = Array(ws.geom)
    box = (g[1], g[2], g[3])
    tb_rec = nothing
    if bar.mode == _CR_MODE_TRI
        gt = Array(bar.geom_triclinic)
        Tst = SC.coord_eltype(st)
        tb_rec = Definitions.TriclinicBox3{Tst}(gt[1], gt[2], gt[3], gt[4], gt[5], gt[6])
        st.triclinic_box = tb_rec
        box = (tb_rec.ax, tb_rec.by, tb_rec.cz)
    end
    ref_vec = tb_rec !== nothing ?
        collect(Definitions.triclinic_perp_heights(Definitions.triclinic_box_from_geom(tb_rec, Float64))) :
        Float64.(collect(box))

    if run.cluster !== nothing
        eng = run.cluster.eng
        _zero_slot_forces!(eng)
        fill!(CP.engine_counts(eng), Int32(0))
        realloc = CP.setup!(eng, tb_rec !== nothing ? tb_rec : box)
        realloc && _sync_mesh_perm!(run.cluster)
        _sync_solver_box_host!(b.solver, box, ws.geom; disp=false, virial_mode=:full)
        _sync_solver_box_host!(b.dsolver, box, ws.geom; disp=true, virial_mode=:full)
    else
        NL.set_device_box!(ws, box, run.r)
        run.mesh !== nothing && _sync_solver_box_host!(run.mesh.solver, box, ws.geom; disp=false, virial_mode=:full)
    end

    copyto!(view(bar.buf, _BARO_REF:_BARO_REF + 2), ref_vec)
    copyto!(view(bar.buf, _BARO_NEED_GRID:_BARO_NEED_GRID), Float64[0.0])
    st.box3 = box
    ws.box = box
    e.graph_box = box
    e.stale = false
    e.stale_storage = false

    @info "Device engine: C-rescale box shrank past grid margin → re-centered grid at $box; replaying $lost step(s)"
    control_valid!(ws)
    _recapture!(e; warm=false)

    if run.cluster !== nothing
        eng = run.cluster.eng
        CP.request_build!(eng.list)
        M = _engine_respa_interval(e)
        M > 1 && (run.cluster.respa_phase = (status.step - e.device_step0) % M)
        role = M > 1 ? _respa_role_for_phase(run.cluster.respa_phase, M) : :none
        vtr_rec = flags[1] == 3 && virial_trace_ok(run)
        en_rec = flags[1] == 1 || flags[1] == 6 || (flags[1] == 3 && !vtr_rec)
        CUDA.launch(CUDA.instantiate(cluster_step_graph(run, run.cluster; energy=en_rec, virial=vtr_rec, resume=section, respa_role=role)))
        M > 1 && (run.cluster.respa_phase = (run.cluster.respa_phase + 1) % M)
        e.build_pending = false
        _replay_cluster_flags!(e, st, view(flags, 2:length(flags)))
    else
        NL.rearm_capacity_rebuild!(ws)
        en1 = flags[1] == 1
        sections, suffix = step_plan(run)
        CUDA.launch(resume_graph(run, sections, section, suffix(en1)))
        enqueue_csvr_draws_now!(run)
        for f in view(flags, 2:length(flags))
            g_step = f == 4 ? e.sort : f == 2 ? e.event : f == 1 ? e.sampled : e.plain
            g_step isa SplitStep ? _launch_split!(g_step, e, st) : CUDA.launch(g_step)
        end
    end
    e.recoveries += 1
    return nothing
end

# ---- Triclinic general-cluster virial & cluster scaling kernels (used by AnisotropicBarostat.jl) ----
function _baro_tensor_general_cluster_kernel!(wt, r, f, gtopo, gbufs, geom_tri)
    rx, ry, rz = r; fx, fy, fz = f
    atom_off, atom_len, _, _, atoms, parent, inv_mass, _, _, _ = gtopo
    _, _, _, ox, oy, oz, _, _, _ = gbufs
    tb = @inbounds Definitions.triclinic_box_from_geom(geom_tri, Float64)
    g = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    w1 = 0.0; w2 = 0.0; w3 = 0.0; w4 = 0.0; w5 = 0.0; w6 = 0.0
    if g <= length(atom_off)
        @inbounds begin
            a0 = Int(atom_off[g]); na = Int(atom_len[g])
            ox[a0 + 1] = 0.0; oy[a0 + 1] = 0.0; oz[a0 + 1] = 0.0
            mtot = 1.0 / inv_mass[a0 + 1]; cx = 0.0; cy = 0.0; cz = 0.0
            for k in 2:na
                p = Int(parent[a0 + k])
                jk = atoms[a0 + k]; jp = atoms[a0 + p]
                d = Definitions.triclinic_delta(tb, Float64(rx[jk]) - Float64(rx[jp]),
                                                    Float64(ry[jk]) - Float64(ry[jp]),
                                                    Float64(rz[jk]) - Float64(rz[jp]))
                xk = ox[a0 + p] + d[1]; yk = oy[a0 + p] + d[2]; zk = oz[a0 + p] + d[3]
                ox[a0 + k] = xk; oy[a0 + k] = yk; oz[a0 + k] = zk
                mk = 1.0 / inv_mass[a0 + k]
                mtot += mk; cx += mk * xk; cy += mk * yk; cz += mk * zk
            end
            invM = inv(mtot); cx *= invM; cy *= invM; cz *= invM
            for k in 1:na
                j = atoms[a0 + k]
                dx = ox[a0 + k] - cx; dy = oy[a0 + k] - cy; dz = oz[a0 + k] - cz
                fxk = Float64(fx[j]); fyk = Float64(fy[j]); fzk = Float64(fz[j])
                w1 += dx * fxk; w2 += dy * fyk; w3 += dz * fzk
                w4 += 0.5 * (dx * fyk + dy * fxk); w5 += 0.5 * (dx * fzk + dz * fxk); w6 += 0.5 * (dy * fzk + dz * fyk)
            end
        end
    end
    w1, w2, w3, w4, w5, w6 = _block_sum6(w1, w2, w3, w4, w5, w6)
    if threadIdx().x == Int32(1)
        Definitions.@red wt[1] -= w1; Definitions.@red wt[2] -= w2; Definitions.@red wt[3] -= w3
        Definitions.@red wt[4] -= w4; Definitions.@red wt[5] -= w5; Definitions.@red wt[6] -= w6
    end
    return nothing
end

function _baro_scale_triclinic_star_cluster_kernel!(r, topo, invm, m_aff, geom_tri_old, geom_tri, ::Val{WRAP}) where {WRAP}
    rx, ry, rz = r
    c_idx, h1, h2, h3, h4, k_bonds = topo
    inv_mc, inv_mh1, inv_mh2, inv_mh3, inv_mh4 = invm
    T = eltype(rx)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(c_idx) && return nothing
    @inbounds begin
        m11 = m_aff[1]; m12 = m_aff[2]; m13 = m_aff[3]
        m22 = m_aff[4]; m23 = m_aff[5]; m33 = m_aff[6]
        (m11 == 1.0 && m12 == 0.0 && m13 == 0.0 && m22 == 1.0 && m23 == 0.0 && m33 == 1.0) && return nothing
        tb_old = Definitions.triclinic_box_from_geom(geom_tri_old, Float64)
        tb_new = Definitions.triclinic_box_from_geom(geom_tri, Float64)
        ic = c_idx[i]; k = k_bonds[i]
        mc = 1.0 / inv_mc[i]
        rcx = Float64(rx[ic]); rcy = Float64(ry[ic]); rcz = Float64(rz[ic])
        mtot = mc; cx = 0.0; cy = 0.0; cz = 0.0
        j1 = h1[i]; m1 = 1.0 / inv_mh1[i]
        dx1 = Float64(rx[j1]) - rcx; dy1 = Float64(ry[j1]) - rcy; dz1 = Float64(rz[j1]) - rcz
        x1 = WRAP ? Definitions.triclinic_delta(tb_old, dx1, dy1, dz1) : (dx1, dy1, dz1)
        mtot += m1; cx += m1 * x1[1]; cy += m1 * x1[2]; cz += m1 * x1[3]
        j2 = ic; x2 = x1; j3 = ic; x3 = x1; j4 = ic; x4 = x1
        if k >= Int32(2)
            j2 = h2[i]; m2 = 1.0 / inv_mh2[i]
            dx2 = Float64(rx[j2]) - rcx; dy2 = Float64(ry[j2]) - rcy; dz2 = Float64(rz[j2]) - rcz
            x2 = WRAP ? Definitions.triclinic_delta(tb_old, dx2, dy2, dz2) : (dx2, dy2, dz2)
            mtot += m2; cx += m2 * x2[1]; cy += m2 * x2[2]; cz += m2 * x2[3]
        end
        if k >= Int32(3)
            j3 = h3[i]; m3 = 1.0 / inv_mh3[i]
            dx3 = Float64(rx[j3]) - rcx; dy3 = Float64(ry[j3]) - rcy; dz3 = Float64(rz[j3]) - rcz
            x3 = WRAP ? Definitions.triclinic_delta(tb_old, dx3, dy3, dz3) : (dx3, dy3, dz3)
            mtot += m3; cx += m3 * x3[1]; cy += m3 * x3[2]; cz += m3 * x3[3]
        end
        if k >= Int32(4)
            j4 = h4[i]; m4 = 1.0 / inv_mh4[i]
            dx4 = Float64(rx[j4]) - rcx; dy4 = Float64(ry[j4]) - rcy; dz4 = Float64(rz[j4]) - rcz
            x4 = WRAP ? Definitions.triclinic_delta(tb_old, dx4, dy4, dz4) : (dx4, dy4, dz4)
            mtot += m4; cx += m4 * x4[1]; cy += m4 * x4[2]; cz += m4 * x4[3]
        end
        invM = inv(mtot)
        comx = rcx + cx * invM; comy = rcy + cy * invM; comz = rcz + cz * invM
        shx = (m11 - 1.0) * comx + m12 * comy + m13 * comz
        shy = (m22 - 1.0) * comy + m23 * comz
        shz = (m33 - 1.0) * comz
        px = rcx + shx; py = rcy + shy; pz = rcz + shz
        WRAP && ((px, py, pz) = Definitions.triclinic_wrap(tb_new, px, py, pz))
        rx[ic] = T(px); ry[ic] = T(py); rz[ic] = T(pz)
        p1x = rcx + x1[1] + shx; p1y = rcy + x1[2] + shy; p1z = rcz + x1[3] + shz
        WRAP && ((p1x, p1y, p1z) = Definitions.triclinic_wrap(tb_new, p1x, p1y, p1z))
        rx[j1] = T(p1x); ry[j1] = T(p1y); rz[j1] = T(p1z)
        if k >= Int32(2)
            p2x = rcx + x2[1] + shx; p2y = rcy + x2[2] + shy; p2z = rcz + x2[3] + shz
            WRAP && ((p2x, p2y, p2z) = Definitions.triclinic_wrap(tb_new, p2x, p2y, p2z))
            rx[j2] = T(p2x); ry[j2] = T(p2y); rz[j2] = T(p2z)
        end
        if k >= Int32(3)
            p3x = rcx + x3[1] + shx; p3y = rcy + x3[2] + shy; p3z = rcz + x3[3] + shz
            WRAP && ((p3x, p3y, p3z) = Definitions.triclinic_wrap(tb_new, p3x, p3y, p3z))
            rx[j3] = T(p3x); ry[j3] = T(p3y); rz[j3] = T(p3z)
        end
        if k >= Int32(4)
            p4x = rcx + x4[1] + shx; p4y = rcy + x4[2] + shy; p4z = rcz + x4[3] + shz
            WRAP && ((p4x, p4y, p4z) = Definitions.triclinic_wrap(tb_new, p4x, p4y, p4z))
            rx[j4] = T(p4x); ry[j4] = T(p4y); rz[j4] = T(p4z)
        end
    end
    return nothing
end

function _baro_scale_triclinic_general_cluster_kernel!(r, gtopo, gbufs, m_aff, geom_tri_old, geom_tri, ::Val{WRAP}) where {WRAP}
    rx, ry, rz = r
    atom_off, atom_len, _, _, atoms, parent, inv_mass, _, _, _ = gtopo
    _, _, _, ox, oy, oz, _, _, _ = gbufs
    T = eltype(rx)
    g = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    g > length(atom_off) && return nothing
    @inbounds begin
        m11 = m_aff[1]; m12 = m_aff[2]; m13 = m_aff[3]
        m22 = m_aff[4]; m23 = m_aff[5]; m33 = m_aff[6]
        (m11 == 1.0 && m12 == 0.0 && m13 == 0.0 && m22 == 1.0 && m23 == 0.0 && m33 == 1.0) && return nothing
        tb_old = Definitions.triclinic_box_from_geom(geom_tri_old, Float64)
        tb_new = Definitions.triclinic_box_from_geom(geom_tri, Float64)
        a0 = Int(atom_off[g]); na = Int(atom_len[g])
        j0 = atoms[a0 + 1]
        r0x = Float64(rx[j0]); r0y = Float64(ry[j0]); r0z = Float64(rz[j0])
        ox[a0 + 1] = 0.0; oy[a0 + 1] = 0.0; oz[a0 + 1] = 0.0
        mtot = 1.0 / inv_mass[a0 + 1]; cx = 0.0; cy = 0.0; cz = 0.0
        for k in 2:na
            p = Int(parent[a0 + k])
            jk = atoms[a0 + k]; jp = atoms[a0 + p]
            dx = Float64(rx[jk]) - Float64(rx[jp]); dy = Float64(ry[jk]) - Float64(ry[jp]); dz = Float64(rz[jk]) - Float64(rz[jp])
            d = WRAP ? Definitions.triclinic_delta(tb_old, dx, dy, dz) : (dx, dy, dz)
            xk = ox[a0 + p] + d[1]; yk = oy[a0 + p] + d[2]; zk = oz[a0 + p] + d[3]
            ox[a0 + k] = xk; oy[a0 + k] = yk; oz[a0 + k] = zk
            mk = 1.0 / inv_mass[a0 + k]
            mtot += mk; cx += mk * xk; cy += mk * yk; cz += mk * zk
        end
        invM = inv(mtot)
        comx = r0x + cx * invM; comy = r0y + cy * invM; comz = r0z + cz * invM
        shx = (m11 - 1.0) * comx + m12 * comy + m13 * comz
        shy = (m22 - 1.0) * comy + m23 * comz
        shz = (m33 - 1.0) * comz
        for k in 1:na
            j = atoms[a0 + k]
            px = r0x + ox[a0 + k] + shx; py = r0y + oy[a0 + k] + shy; pz = r0z + oz[a0 + k] + shz
            WRAP && ((px, py, pz) = Definitions.triclinic_wrap(tb_new, px, py, pz))
            rx[j] = T(px); ry[j] = T(py); rz[j] = T(pz)
        end
    end
    return nothing
end

function _baro_invalidate_triclinic_refs_kernel!(refs, r, m_aff, geom)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(r[1]) && return nothing
    @inbounds begin
        (m_aff[1] == 1.0 && m_aff[2] == 0.0 && m_aff[3] == 0.0 &&
         m_aff[4] == 1.0 && m_aff[5] == 0.0 && m_aff[6] == 1.0) && return nothing
        L = Definitions.box_lengths(geom, Val(3)); T = eltype(r[1])
        refs[1][i] = r[1][i] + T(0.25) * L[1]
        refs[2][i] = r[2][i] + T(0.25) * L[2]
        refs[3][i] = r[3][i] + T(0.25) * L[3]
    end
    return nothing
end
