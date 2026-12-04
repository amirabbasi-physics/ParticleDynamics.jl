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

# ---- Virial & C-rescale launchers ----------------------------------------------------
"""Molecular virial of the completed step into the barostat buffer (end of every sampled
step of a run with device pressure control); `launch=false` compiles only."""
function enqueue_virial_sample!(run, b; launch::Bool=true)
    bar = b.barostat; bar isa DeviceCRescale || return nothing
    ws = run.neighbors; geom = ws.geom; N = length(run.r[1]); state = ws.state
    kw(k, args, n; threads=256) = (launch ? k(args...; threads, blocks=cld(max(n, 1), threads)) : nothing)
    k0 = @cuda launch=false NL._device_if_valid!(state, _baro_zero_kernel!, bar.buf)
    launch && k0(state, _baro_zero_kernel!, bar.buf; threads=1, blocks=1)
    k1 = @cuda launch=false NL._device_if_valid!(state, _baro_rows_kernel!, bar.buf, run.virial, run.fx)
    kw(k1, (state, _baro_rows_kernel!, bar.buf, run.virial, run.fx), N)
    if bar.waters !== nothing
        atoms, im = bar.waters
        if bar.water_f23 !== nothing
            k2 = @cuda launch=false NL._device_if_valid!(state, _baro_water_fast_kernel!, bar.buf, run.r..., run.f..., atoms, bar.water_f23, geom)
            kw(k2, (state, _baro_water_fast_kernel!, bar.buf, run.r..., run.f..., atoms, bar.water_f23, geom), length(atoms))
        else
            k2 = @cuda launch=false NL._device_if_valid!(state, _baro_water_kernel!, bar.buf, run.r..., run.f..., atoms, im, geom)
            kw(k2, (state, _baro_water_kernel!, bar.buf, run.r..., run.f..., atoms, im, geom), length(atoms))
        end
    end
    if bar.clusters !== nothing
        cws = bar.clusters; cs = cws.stars; cg = cws.general
        if cs.n > 0
            a2s = (state, _baro_star_cluster_kernel!, bar.buf, run.r, run.f, CC.star_topo(cs), CC.star_invm(cs), geom)
            k2s = @cuda launch=false NL._device_if_valid!(a2s...)
            kw(k2s, a2s, cs.n)
        end
        if cg.n > 0
            a2g = (state, _baro_general_cluster_kernel!, bar.buf, run.r, run.f, CC.gen_topo(cg), CC.gen_bufs(cg), geom)
            k2g = @cuda launch=false NL._device_if_valid!(a2g...)
            kw(k2g, a2g, cg.n)
        end
    end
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
    if bar.waters !== nothing
        atoms, im = bar.waters
        if bar.water_f23 !== nothing
            k2 = @cuda launch=false NL._device_if_valid!(state, _baro_water_fast_kernel!, bar.buf, run.r..., run.f..., atoms, bar.water_f23, geom)
            launch && k2(state, _baro_water_fast_kernel!, bar.buf, run.r..., run.f..., atoms, bar.water_f23, geom;
                         threads=256, blocks=cld(max(length(atoms), 1), 256))
        else
            k2 = @cuda launch=false NL._device_if_valid!(state, _baro_water_kernel!, bar.buf, run.r..., run.f..., atoms, im, geom)
            launch && k2(state, _baro_water_kernel!, bar.buf, run.r..., run.f..., atoms, im, geom;
                         threads=256, blocks=cld(max(length(atoms), 1), 256))
        end
    end
    return nothing
end

"""Full molecular virial sample using the fast `VTRACE` pair kernels (`E=false, trace=true`)
plus bonded virial rows (`vbond`, skipped when bonded families reduced directly into `vtrace`)
and intramolecular rigid-water & constraint-cluster virials."""
function enqueue_virial_trace_full_sample!(run, b; launch::Bool=true, skip_vbond_rows::Bool=false)
    bar = b.barostat; bar isa DeviceCRescale || return nothing
    ws = run.neighbors; geom = ws.geom; N = length(run.r[1]); state = ws.state; vtr = b.eng.vtrace
    kw(k, args, n; threads=256) = (launch ? k(args...; threads, blocks=cld(max(n, 1), threads)) : nothing)
    k0 = @cuda launch=false NL._device_if_valid!(state, _baro_trace_kernel!, bar.buf, vtr)
    launch && k0(state, _baro_trace_kernel!, bar.buf, vtr; threads=1, blocks=1)
    if !skip_vbond_rows && _find(run.fx, Val(:vbond)) !== nothing
        k1 = @cuda launch=false NL._device_if_valid!(state, _baro_vbond_rows_kernel!, bar.buf, run.fx, Int32(N))
        kw(k1, (state, _baro_vbond_rows_kernel!, bar.buf, run.fx, Int32(N)), N)
    end
    if bar.waters !== nothing
        atoms, im = bar.waters
        if bar.water_f23 !== nothing
            k2 = @cuda launch=false NL._device_if_valid!(state, _baro_water_fast_kernel!, bar.buf, run.r..., run.f..., atoms, bar.water_f23, geom)
            kw(k2, (state, _baro_water_fast_kernel!, bar.buf, run.r..., run.f..., atoms, bar.water_f23, geom), length(atoms))
        else
            k2 = @cuda launch=false NL._device_if_valid!(state, _baro_water_kernel!, bar.buf, run.r..., run.f..., atoms, im, geom)
            kw(k2, (state, _baro_water_kernel!, bar.buf, run.r..., run.f..., atoms, im, geom), length(atoms))
        end
    end
    if bar.clusters !== nothing
        cws = bar.clusters; cs = cws.stars; cg = cws.general
        if cs.n > 0
            a2s = (state, _baro_star_cluster_kernel!, bar.buf, run.r, run.f, CC.star_topo(cs), CC.star_invm(cs), geom)
            k2s = @cuda launch=false NL._device_if_valid!(a2s...)
            kw(k2s, a2s, cs.n)
        end
        if cg.n > 0
            a2g = (state, _baro_general_cluster_kernel!, bar.buf, run.r, run.f, CC.gen_topo(cg), CC.gen_bufs(cg), geom)
            k2g = @cuda launch=false NL._device_if_valid!(a2g...)
            kw(k2g, a2g, cg.n)
        end
    end
    return nothing
end

"""Can the step before an event use a trace step? Not with bonded virial rows or LJ
bond-exclusion corrections (they keep per-particle virial rows only)."""
virial_trace_ok(run) = run.cluster !== nothing &&
    run.cluster.eng.corrections === nothing &&
    all(f -> f isa Union{UnwrapFeature,MassFeature,RigidWaterFeature}, run.features)

"""Refresh reciprocal influence tables for C-rescale `:trace` mode (may run in parallel
with direct-space pairs and mesh spreading after box scaling)."""
function _enqueue_crescale_influence!(b, geom; launch::Bool=true)
    b.solver === nothing || ES.device_influence!(b.solver, geom; launch, virial_mode=:trace)
    (hasproperty(b, :dsolver) && b.dsolver !== nothing) && ES.device_dispersion_influence!(b.dsolver, geom; launch, virial_mode=:trace)
    return nothing
end

"""Enqueue one device C-rescale event (inside a capture or eagerly) after the drift and
the position constraints of an event step; it reads the virial of the sampled step
before. `launch=false` compiles only; `influence=false` defers reciprocal table refresh
so a parallel graph branch can overlap it with direct-space pairs and mesh spread."""
function enqueue_crescale!(run, b; launch::Bool=true, influence::Bool=true)
    bar = b.barostat; bar isa DeviceCRescale || return nothing
    ws = run.neighbors; geom = ws.geom; N = length(run.r[1]); state = ws.state
    kw(k, args, n; threads=256) = (launch ? k(args...; threads, blocks=cld(max(n, 1), threads)) : nothing)
    vg = b.Vglobal
    k3 = @cuda launch=false NL._device_if_valid!(state, _baro_event_kernel!, bar.buf, geom, vg, state, bar.pressure, bar.kT,
        bar.compressibility, bar.tau, bar.h, bar.units, bar.seed, CP.GEOMETRY_SHRINK)
    launch && k3(state, _baro_event_kernel!, bar.buf, geom, vg, state, bar.pressure, bar.kT, bar.compressibility, bar.tau,
                 bar.h, bar.units, bar.seed, CP.GEOMETRY_SHRINK; threads=1, blocks=1)
    for (coords, wrap) in ((run.r, Val(true)), (bar.unwrap, Val(false)))
        coords === nothing && continue
        if bar.has_free
            k4 = @cuda launch=false NL._device_if_valid!(state, _baro_scale_free_kernel!, coords..., bar.in_water, bar.buf, geom, wrap)
            kw(k4, (state, _baro_scale_free_kernel!, coords..., bar.in_water, bar.buf, geom, wrap), N)
        end
        if bar.waters !== nothing
            atoms = bar.waters[1]
            k5 = @cuda launch=false NL._device_if_valid!(state, _baro_scale_water_kernel!, coords..., atoms, bar.water_f23, bar.buf, geom, wrap)
            kw(k5, (state, _baro_scale_water_kernel!, coords..., atoms, bar.water_f23, bar.buf, geom, wrap), length(atoms); threads=128)
        end
        if bar.clusters !== nothing
            cws = bar.clusters; cs = cws.stars; cg = cws.general
            if cs.n > 0
                a5s = (state, _baro_scale_star_cluster_kernel!, coords, CC.star_topo(cs), CC.star_invm(cs), bar.buf, geom, wrap)
                k5s = @cuda launch=false NL._device_if_valid!(a5s...)
                kw(k5s, a5s, cs.n)
            end
            if cg.n > 0
                a5g = (state, _baro_scale_general_cluster_kernel!, coords, CC.gen_topo(cg), CC.gen_bufs(cg), bar.buf, geom, wrap)
                k5g = @cuda launch=false NL._device_if_valid!(a5g...)
                kw(k5g, a5g, cg.n)
            end
        end
    end
    for refs in _exact_list_refs(run, b)
        k6 = @cuda launch=false NL._device_if_valid!(state, _baro_invalidate_refs_kernel!, refs, run.r, bar.buf, geom)
        kw(k6, (state, _baro_invalidate_refs_kernel!, refs, run.r, bar.buf, geom), N)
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
        run.mesh === nothing || ES.device_influence!(run.mesh.solver, geom; virial_mode=:full)
        return nothing
    end
    b = run.cluster
    b.solver === nothing || ES.device_influence!(b.solver, geom; virial_mode=:full)
    b.dsolver === nothing || ES.device_dispersion_influence!(b.dsolver, geom; virial_mode=:full)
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
            e.run.mesh.solver.box = Float64.(box); ES._refresh_background!(e.run.mesh.solver)
            ES.ensure_influence_table!(e.run.mesh.solver, box) && (e.stale = true)
            ES.device_influence!(e.run.mesh.solver, e.run.neighbors.geom; virial_mode=:full)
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
    box == st.box3 && return nothing
    st.box3 = box
    e.run.neighbors.box = box
    CP.set_engine_box!(b.eng, box)
    if b.solver !== nothing
        b.solver.box = Float64.(box); ES._refresh_background!(b.solver)
        ES.ensure_influence_table!(b.solver, box) && (e.stale = true)
        ES.device_influence!(b.solver, e.run.neighbors.geom; virial_mode=:full)
    end
    if b.dsolver !== nothing
        b.dsolver.box = Float64.(box); ES._refresh_dispersion_zero_mode!(b.dsolver)
        ES.ensure_dispersion_influence_table!(b.dsolver, box) && (e.stale = true)
        ES.device_dispersion_influence!(b.dsolver, e.run.neighbors.geom; virial_mode=:full)
    end
    bar = b.barostat
    if bar isa DeviceCRescale
        ref = Array(view(bar.buf, _BARO_REF:_BARO_REF + 2))
        if any(d -> Float64(box[d]) < (CP.GEOMETRY_SHRINK + 0.005) * ref[d], 1:3)
            realloc = CP.setup!(b.eng, box)
            realloc && _sync_mesh_perm!(b)
            copyto!(view(bar.buf, _BARO_REF:_BARO_REF + 2), Float64.(collect(box)))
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

    if run.cluster !== nothing
        eng = run.cluster.eng
        fill!(CP.engine_counts(eng), Int32(0))
        realloc = CP.setup!(eng, box)
        realloc && _sync_mesh_perm!(run.cluster)
        if b.solver !== nothing
            b.solver.box = Float64.(box)
            ES._refresh_background!(b.solver)
            ES.ensure_influence_table!(b.solver, box)
            ES.device_influence!(b.solver, ws.geom; virial_mode=:full)
        end
        if b.dsolver !== nothing
            b.dsolver.box = Float64.(box)
            ES._refresh_dispersion_zero_mode!(b.dsolver)
            ES.ensure_dispersion_influence_table!(b.dsolver, box)
            ES.device_dispersion_influence!(b.dsolver, ws.geom; virial_mode=:full)
        end
    else
        NL.set_device_box!(ws, box, run.r)
        if run.mesh !== nothing
            run.mesh.solver.box = Float64.(box)
            ES._refresh_background!(run.mesh.solver)
            ES.ensure_influence_table!(run.mesh.solver, box)
            ES.device_influence!(run.mesh.solver, ws.geom; virial_mode=:full)
        end
    end

    copyto!(view(bar.buf, _BARO_REF:_BARO_REF + 2), Float64.(collect(box)))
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
