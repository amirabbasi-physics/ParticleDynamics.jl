# Included in ParticleDynamics.DeviceEngine. Host boundary synchronization,
# ELL & cluster capacity overflow recovery, MC fallback recovery, public
# configuration evaluation, box changes, and capacity test hooks.

"""Check device status at a host boundary: a neighbor-capacity overflow is repaired
(`_recover_capacity!`), other latched errors throw here, and the device step
counter must match the graph launches issued since capture."""
function SC._engine_boundary!(e::StateEngine,st)
    CUDA.device_synchronize()
    while true
        status=NL.device_neighbor_status(e.run.neighbors;check=false)
        if status.error==NL.DN_CAPACITY_ERROR
            e.run.cluster===nothing ? _recover_capacity!(e,st,status) : _recover_cluster!(e,st,status)
        elseif status.error==DN_MC_FALLBACK
            _recover_mc_fallback!(e,st,status)
        elseif status.error==DN_CRESCALE_FALLBACK
            _recover_crescale_fallback!(e,st,status)
        else
            break
        end
    end
    features_at_boundary!(e.run)   # e.g. OU active_idx back to storage slots
    status=NL.device_neighbor_status(e.run.neighbors) # throws on latched errors
    status.step==e.device_step0+e.launched ||
        error("Device engine step counter $(status.step) differs from launches $(e.device_step0+e.launched)")
    # Ordinary cluster steps may leave bath totals lazy; public observations and
    # state hand-offs must see the completed-step K, including after recovery.
    csvr_lazy_report(e.run) && !st.energy_valid && enqueue_csvr_report!(e.run,e.run.thermostat)
    !st.energy_valid && refresh_rw_ekin!(e.run)
    empty!(e.flags)
    sync_ordering_state!(e.run,st)
    _sync_pressure_control!(e,st)
    return nothing
end

"""Device pressure control at a host boundary: the host box mirrors and the barostat
counters follow the device (one small read); the fingerprint follows the box, so no
recapture is triggered."""
function _sync_pressure_control!(e::StateEngine,st)
    _has_barostat(e.run) || return nothing
    bar=_baro_ctx(e.run).barostat
    sync_device_box!(e,st)
    buf=Array(bar.buf); pc=st.pressure_control
    if pc!==nothing
        if bar isa DeviceCRescale && pc.control isa SC.StochasticCellRescalingState
            cr=pc.control
            cr.events=Int(buf[_BARO_EVENTS]); cr.volume_change=buf[_BARO_DV]
            cr.last_pressure=buf[_BARO_EVENTS]>0 ? buf[_BARO_P] : NaN
        elseif bar isa DeviceMonteCarloBarostat && pc.control isa SC.MonteCarloBarostatSpec
            mc=pc.control
            mc.attempts=Int(buf[_MC_ATTEMPTS]); mc.accepts=Int(buf[_MC_ACCEPTS])
            mc.rejected_domain=Int(buf[_MC_REJECTED_DOM])
            mc.attempts_xy=Int(buf[_MC_ATTEMPTS_XY]); mc.accepts_xy=Int(buf[_MC_ACCEPTS_XY])
            mc.attempts_z=Int(buf[_MC_ATTEMPTS_Z]); mc.accepts_z=Int(buf[_MC_ACCEPTS_Z])
            mc.batch_attempts_xy=Int(buf[_MC_BATCH_ATT_XY]); mc.batch_accepts_xy=Int(buf[_MC_BATCH_ACC_XY])
            mc.batch_attempts_z=Int(buf[_MC_BATCH_ATT_Z]); mc.batch_accepts_z=Int(buf[_MC_BATCH_ACC_Z])
            mc.dV_max_xy=buf[_MC_DVMAX_XY]; mc.dV_max_z=buf[_MC_DVMAX_Z]
            mc.volume_change=buf[_MC_DV_CUM]; mc.energy_change=buf[_MC_DU_CUM]; mc.pv_work=buf[_MC_PV_CUM]
            mc.last_dH=buf[_MC_LAST_DH]; mc.last_accepted=(buf[_MC_ACCEPTED]!=0.0)
        end
    end
    e.fingerprint=_engine_fingerprint(st,e)
    return nothing
end

"""Capacity recovery. A list that overflowed since the last
boundary stopped the device in the failed step's rebuild: after that step's drift
(and any due sort), with every later launch skipped. Grow the list from the
device-reported requirement, recapture the graphs on the same run (seeds,
thermostat and feature state and the sorting schedule are unchanged), redo the
failed rebuild and finish that step from its section, then replay the skipped
steps with their recorded energy flags. Noise is keyed on the device step, so the
trajectory is the one an ample list would have produced."""
function _recover_capacity!(e::StateEngine,st,status)
    run=e.run; ws=run.neighbors
    lost=e.launched-(status.step-e.device_step0)
    1<=lost<=length(e.flags) ||
        error("Device engine capacity recovery: $lost skipped steps, $(length(e.flags)) recorded")
    run.traversal.packed===nothing || error("Capacity recovery supports the ELL layout")
    flags=e.flags[end-lost+1:end]; section=NL.section_of(ws)
    old=Int(ws.list.cap); cap=max(ceil(Int,1.3*status.required)+16,ceil(Int,1.25*old))
    @info "Device engine: neighbor capacity $old → $cap (the system densified); replaying $lost step(s)"
    NL.resize_capacity!(ws,cap)
    _recapture!(e)   # the graphs captured the old storage
    NL.rearm_capacity_rebuild!(ws)
    sampled(f)=f in (1,2)   # 4: the sort step (no energies), replayed as captured
    g=sampled(flags[1]) ? e.sampled : e.plain
    if g isa SplitStep
        segs,_,_=split_plan(run); j,k=split_section(segs,section)
        _launch_split!(g,e,st;first=j,resume=resume_graph(run,segs[j][1],k,segs[j][2]))
    else
        sections,suffix=step_plan(run)
        CUDA.launch(resume_graph(run,sections,section,suffix(sampled(flags[1]))))
    end
    enqueue_csvr_draws_now!(run)
    for f in flags[2:end]
        g=f==4 ? e.sort : sampled(f) ? e.sampled : e.plain
        g isa SplitStep ? _launch_split!(g,e,st) : CUDA.launch(g)
    end
    e.recoveries+=1
    return nothing
end

function _launch_mc_fast_async!(e::StateEngine)
    bar=_baro_ctx(e.run).barostat::DeviceMonteCarloBarostat
    g=bar.mc_fast_graph[]
    if g===nothing
        g=_capture_mc_fast_graph(e.run,bar;high=_fast_high(e))
        bar.mc_fast_graph[]=g
    end
    CUDA.launch(g)
    return nothing
end

function _replay_cluster_flags!(e::StateEngine,st,flags)
    ws=e.run.neighbors; M=_engine_respa_interval(e); b=e.run.cluster
    for f in flags
        role=M>1 ? _respa_role_for_phase(b.respa_phase,M) : :none
        if f==5
            CUDA.launch(M>1 ? _get_respa_single_graph!(e,Int8(5),role,false,:none) : e.mc_step)
            _launch_mc_fast_async!(e)
        elseif f==6
            NL.device_neighbor_status(ws;check=false).error!=0 && break
            CUDA.launch(M>1 ? _get_respa_single_graph!(e,Int8(6),role,false,:none) : e.sampled)
            NL.device_neighbor_status(ws;check=false).error!=0 && break
            _device_mc_barostat_fallback_core!(e,st;full_virial=true)
            M>1 && _respa_sync_f_slow_after_mc!(e.run,b)
            if e.stale
                _recapture!(e); e.graph_box=st.box3; e.stale=false; e.stale_storage=false
            end
        else
            g=M>1 ? _get_respa_single_graph!(e,f,role,false,:none) :
                (f==3 ? e.virial : f==2 ? e.event : f==1 ? e.sampled : e.plain)
            CUDA.launch(g)
        end
        M>1 && (b.respa_phase=(b.respa_phase+1)%M)
    end
    return nothing
end

"""Cluster-pair capacity recovery: the outer list overflowed in the rebuild of the
failed step (after its drift). Grow it from the required entries, recapture, redo
that step from its decision (the drift already ran) and replay the skipped steps."""
function _recover_cluster!(e::StateEngine,st,status)
    run=e.run; ws=run.neighbors; eng=run.cluster.eng
    lost=e.launched-(status.step-e.device_step0)
    1<=lost<=length(e.flags) ||
        error("Device engine capacity recovery: $lost skipped steps, $(length(e.flags)) recorded")
    flags=copy(e.flags[end-lost+1:end]); section=NL.section_of(ws)
    L=eng.list
    c=Array(L.counts)
    if c[CP.CL_ERR]==CP.CL_ERR_CAPACITY   # the cluster outer list overflowed
        old=L.necap; need=max(Int(status.required),Int(c[CP.CL_REQ]))
        CP._alloc_entries!(L,ceil(Int,1.25*need)+1024)
        @info "Device engine: cluster-pair list capacity $old → $(L.necap) entries; replaying $lost step(s)"
        CP.request_build!(L)
        control_valid!(ws)
        _recapture!(e)
    elseif c[CP.CL_ERR]==CP.CL_ERR_SLOW_CAPACITY   # split-tile slow buffer overflowed
        old=L.slow_cap; need=max(Int(status.required),Int(c[CP.CL_REQ]),Int(c[CP.CL_NSLOW]))
        CP._alloc_entries!(L,L.necap;slow_cap=ceil(Int,1.5*need)+1024)
        @info "Device engine: split slow-tile capacity $old → $(L.slow_cap); replaying $lost step(s)"
        CP.request_build!(L)
        control_valid!(ws)
        _recapture!(e)
    else                                   # the ELL contact rows (collision counting)
        old=Int(ws.list.cap); cap=max(ceil(Int,1.3*status.required)+16,ceil(Int,1.25*old))
        @info "Device engine: contact-row capacity $old → $cap; replaying $lost step(s)"
        NL.resize_capacity!(ws,cap)
        _recapture!(e)
        NL.rearm_capacity_rebuild!(ws)
    end
    # If a concurrent-branch capacity overflow skipped the guarded CSVR side bath on the
    # failed step, finish consuming its pending half-step K before the resume kick reads scale[1].
    if rw_fast_path(run) && run.thermostat isa CSVRData && Int(only(Array(run.thermostat.nacc)))>0
        enqueue_rw_bath!(run)
    end
    # the failed step resumes at its rebuild section (a pressure event before it already ran)
    M=_engine_respa_interval(e); b=run.cluster
    M>1 && (b.respa_phase=(status.step-e.device_step0)%M)
    role=M>1 ? _respa_role_for_phase(b.respa_phase,M) : :none
    if flags[1]==5 && e.mc_step!==nothing
        CUDA.launch(capture_mc_step_graph(run;resume=section,high=_fast_high(e),warm=false,respa_role=role))
        _launch_mc_fast_async!(e)
    else
        vtr_rec = flags[1]==3 && virial_trace_ok(run)
        en_rec  = flags[1]==1 || flags[1]==6 || (flags[1]==3 && !vtr_rec)
        CUDA.launch(CUDA.instantiate(cluster_step_graph(run,b;energy=en_rec,virial=vtr_rec,resume=section,respa_role=role)))
        if flags[1]==6 && NL.device_neighbor_status(ws;check=false).error==0
            _device_mc_barostat_fallback_core!(e,st;full_virial=true)
            M>1 && _respa_sync_f_slow_after_mc!(run,b)
            if e.stale
                _recapture!(e); e.graph_box=st.box3; e.stale=false; e.stale_storage=false
            end
        end
    end
    M>1 && (b.respa_phase=(b.respa_phase+1)%M)
    _replay_cluster_flags!(e,st,view(flags,2:length(flags)))
    e.recoveries+=1
    return nothing
end

"""Async MonteCarloBarostat fallback recovery: an async MC attempt hit a rare grid
crossing (`need_grid`), large move (`|s-1| > max_dscale`), or domain reject and latched
`DN_MC_FALLBACK`, pausing all subsequent integration steps. Clear the latch, restore exact
forces/energies at the frozen state, run the host-assisted fallback attempt, recapture if
storage changed, and replay any skipped steps."""
function _recover_mc_fallback!(e::StateEngine,st,status)
    run=e.run; ws=run.neighbors
    lost=e.launched-(status.step-e.device_step0)
    0<=lost<=length(e.flags) ||
        error("Device engine MC fallback recovery: $lost skipped steps, $(length(e.flags)) recorded")
    flags=lost>0 ? copy(e.flags[end-lost+1:end]) : Int8[]
    control_valid!(ws)
    sync_device_box!(e,st)
    _refresh_baro_full_virial!(run)
    old_sig=run.cluster===nothing ? nothing : CP.engine_capacity_sig(run.cluster.eng)
    enqueue_force!(run;energy=true)
    if run.cluster!==nothing && CP.engine_capacity_sig(run.cluster.eng)!=old_sig
        e.stale_storage=true; e.stale=true
    end
    _device_mc_barostat_fallback_core!(e,st;full_virial=false)
    _engine_respa_interval(e)>1 && _respa_sync_f_slow_after_mc!(run,run.cluster)
    if e.stale
        _recapture!(e); e.graph_box=st.box3; e.stale=false; e.stale_storage=false
    end
    !isempty(flags) && _replay_cluster_flags!(e,st,flags)
    return nothing
end

"""Evaluate forces and optionally energies/virials at the current coordinates using
the engine that owns the state. The captured fingerprint and tether must match;
invalidated forces require a known coordinate-only move or an evaluation engine.
Otherwise the caller creates a new evaluation engine. The list is checked and
rebuilt when needed without sorting, so slot-indexed data remains valid.
Device errors (for example the FENE domain check) surface at the closing boundary."""
function SC._engine_evaluate!(e::StateEngine,st::SC.SimulationState,energy::Bool,spring::Bool;
                              moved::Bool=false,create::Bool=false)
    run=e.run
    # Evaluation-only engines (configuration evaluation): invalid forces only mean moved coordinates; the
    # fingerprint covers every structural change that also invalidates forces.
    ((moved || e.moved || st.force_valid || e.spec===nothing) && !e.host_call && spring==_tether_active(run) &&
        e.fingerprint==_engine_fingerprint(st,e)) || return false
    e.spec===nothing && !st.force_valid && _wrap_into_box!(st)   # evaluation-only: user edits
    try
        SC._engine_boundary!(e,st)    # earlier steps: device status, capacity recovery
        energy && _has_barostat(run) && _refresh_baro_full_virial!(run)
        run.cluster===nothing && _list_needed(run) && _evaluation_list!(e)
        if _host_forces(run)
            e.host_call=true          # a provider must not evaluate through the state
            try
                host_force!(_host_feature(run),st,energy)
            finally
                e.host_call=false
            end
            features_after_force!(run;energy)
            energy && st.external_potential!==nothing &&
                (SC.external_force_mode(st.external_potential)===:additive || SC.provides_virial(st.external_potential)) &&
                SC._combine_virial!(st)
        else
            enqueue_force!(run;energy)
            run.cluster!==nothing && (e.build_pending=false)
            energy && run.sample_hook!==nothing && run.sample_hook()
        end
        SC._engine_boundary!(e,st)    # device checks (e.g. the FENE domain) throw here, as staged
    catch
        _abandon_engine!(e,st)        # latched device state: the next evaluation starts afresh
        rethrow()
    end
    st.force_valid=true; st.energy_valid=energy; st.force_freeze_spring=spring; e.moved=false
    return true
end

"""Public evaluations of a state without an engine create an evaluation-only engine
(configuration evaluation; `create`, the default of `evaluate_current_configuration!`): no graphs,
no sorting, slot order unchanged. No staged fallback: coordinates a user
placed outside the box are wrapped to their image inside it first (`_wrap_into_box!`)."""
function SC._engine_evaluate!(::Nothing,st::SC.SimulationState{T},energy::Bool,spring::Bool;
                              moved::Bool=false,create::Bool=false) where {T}
    # Untethered forces of a tethered state (the tether is a restraint): an evaluation
    # engine captured with the freeze control off (its fingerprint differs, so the next
    # tethered evaluation or step captures again).
    if create && !spring && _freeze_active(st) && st.freeze_mode==SC.FREEZE_SPRING
        mode=st.freeze_mode; st.freeze_mode=SC.FREEZE_NONE
        try
            return SC._engine_evaluate!(nothing,st,energy,false;moved,create)
        finally
            st.freeze_mode=mode
        end
    end
    (create && _evaluation_eligible(st,spring)) || return false
    _wrap_into_box!(st)
    st.engine=_capture_engine(st,T(st.dt),SC.nve(st);evaluation=true)
    return SC._engine_evaluate!(st.engine,st,energy,spring;moved=true)
end

_needs_engine_eval(st)=st.external_potential===nothing ||
    SC.is_device_capturable(st.external_potential) ||
    SC.external_force_mode(st.external_potential)===:additive ||
    SC.needs_neighbor_list(st.external_potential)

_evaluation_eligible(st,spring)=isfinite(st.dt) && st.dt>0 && _needs_engine_eval(st) &&
    spring==(_freeze_active(st) && st.freeze_mode==SC.FREEZE_SPRING) && engine_supported(st,SC.nve(st))

"""Box change on the engine (`set_box!`, e.g. barostat events): the device
geometry follows and the next coverage check rebuilds the list. Graphs hold the box
in their kernel arguments, so they are re-instantiated lazily at the next `step!`; a
rejected trial restores the captured box and needs none, unless cell storage was
reallocated. Collision counting follows: the requested rebuild re-initializes the
contact flags from the re-snapshot positions. A box the engine's cell grid cannot
take drops the engine (the next step captures one with a smaller skin or all-pairs
rows)."""
function SC._engine_set_box!(e::StateEngine,st,box)
    try
        SC._engine_boundary!(e,st)    # earlier steps settle first (recovery replays them in the old box)
        if e.run.cluster!==nothing   # cluster list geometry; the control block keeps the volume
            realloc=CP.setup!(e.run.cluster.eng,box)
            realloc && _sync_mesh_perm!(e.run.cluster)
            e.build_pending=true
            bar=e.run.cluster.barostat   # device pressure control: grid reference = this setup
            if bar isa DeviceCRescale
                copyto!(view(bar.buf,_BARO_REF:_BARO_REF+2),Float64.(collect(box)))
            elseif bar isa DeviceMonteCarloBarostat
                copyto!(view(bar.buf,Int(_MC_REF):Int(_MC_REF+2)),Float64.(collect(box)))
            end
            NL.set_device_box!(e.run.neighbors,box,_coords(st))
        else
            realloc=NL.set_device_box!(e.run.neighbors,box,_coords(st))
            bar=e.run.barostat
            if bar isa DeviceCRescale
                copyto!(view(bar.buf,_BARO_REF:_BARO_REF+2),Float64.(collect(box)))
            elseif bar isa DeviceMonteCarloBarostat
                copyto!(view(bar.buf,Int(_MC_REF):Int(_MC_REF+2)),Float64.(collect(box)))
            end
        end
        e.stale_storage|=realloc
        e.stale=e.stale_storage || box!=e.graph_box
        e.fingerprint=_engine_fingerprint(st,e)
        e.moved=!st.force_valid
    catch err
        err isa ArgumentError || rethrow()
        _abandon_engine!(e,st)
    end
    return nothing
end

"""List maintenance for an evaluation outside `step!`: the displacement check at the
current coordinates and, when it requests one, a rebuild without sorting. An
overflow here is outside any step (step recovery cannot replay it), so it is
repaired here: grow the list, recapture the graphs, rebuild again."""
function _evaluation_list!(e::StateEngine)
    run=e.run; ws=run.neighbors
    decide_policy!(ws,run.r,Val(run.rebuild_policy))
    NL.device_neighbor_status(ws;check=false).requested || return nothing
    enqueue_rebuild!(run;reorder=false)
    status=NL.device_neighbor_status(ws;check=false)
    status.error==NL.DN_CAPACITY_ERROR || return nothing
    old=Int(ws.list.cap); cap=max(ceil(Int,1.3*status.required)+16,ceil(Int,1.25*old))
    @info "Device engine: neighbor capacity $old → $cap (the system densified; evaluation outside step!)"
    NL.resize_capacity!(ws,cap)
    e.plain===nothing || _recapture!(e)   # evaluation-only engines have none
    NL.rearm_capacity_rebuild!(ws)
    enqueue_rebuild!(run;reorder=false)
    return nothing
end

"""Test hook: shrink the list to the current maximum row and rebuild it now, so the
next growth of a row overflows (capacity recovery tests). The first rebuild measures
the rows at the current positions (the last build's maximum may be smaller, and a
rebuild that overflows outside a step cannot be recovered); the second fills the
tightened list. Graphs are recaptured."""
function tighten_capacity!(st)
    e=st.engine; run=e.run; ws=run.neighbors
    NL.rearm_capacity_rebuild!(ws); enqueue_rebuild!(run)
    NL.resize_capacity!(ws,max(1,NL.device_neighbor_status(ws).required))
    NL.rearm_capacity_rebuild!(ws); enqueue_rebuild!(run)
    _recapture!(e)
    return st
end
"""Test hook (cluster-pair runs): shrink the outer list to half the current need, so
the next rebuild (requested here) overflows and is recovered at the next boundary.
Graphs are recaptured."""
function tighten_cluster_capacity!(st)
    e=st.engine; L=e.run.cluster.eng.list
    need=Int(Array(L.counts)[CP.CL_NE])
    CP._alloc_entries!(L,max(1,need÷2)); CP.request_build!(L)
    _recapture!(e;warm=false)   # no eager build: the graph overflows
    e.build_pending=true
    return st
end

"""Test hook: the same two extra rebuilds as `tighten_capacity!`, without shrinking."""
function force_rebuild!(st)
    e=st.engine; run=e.run
    for _ in 1:2
        NL.rearm_capacity_rebuild!(run.neighbors); enqueue_rebuild!(run)
    end
    return st
end

"""Explicit host boundary for a state advanced by the device engine (no-op otherwise)."""
synchronize_state!(st::SC.SimulationState)=(SC._engine_boundary!(st.engine,st); st)

# Direct integrator-observable reads need the same freshness as full step samples.
function SC._ensure_csvr_report_sample!(e::StateEngine,st,spec)
    csvr_lazy_report(e.run) && SC._engine_boundary!(e,st)
    return nothing
end
