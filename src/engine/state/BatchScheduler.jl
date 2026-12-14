# Included in ParticleDynamics.DeviceEngine. Public `SimulationCore.step!`,
# `step_graph!`, and `step_many!` hooks, single-step dispatch (`_engine_step!`),
# split-step launcher, and K-step / NPT super-batch graph scheduler.

@inline _engine_respa_interval(e::StateEngine)=
    (e.run.cluster!==nothing && _respa_active(e.run.cluster)) ? e.run.cluster.mts_interval : 1
@inline function _respa_role_for_phase(p::Int,M::Int)
    M<=1 && return :none
    p==0 && return :first
    p==M-1 && return :last
    return :mid
end

function _get_respa_single_graph!(e::StateEngine,kind::Int8,role::Symbol,fast::Bool,known::Symbol)
    hi=_fast_high(e)
    rs=e.respa_singles::Dict{Any,Any}
    key=(kind,role,fast,known,hi)
    return get!(rs,key) do
        if kind==Int8(5)
            capture_mc_step_graph(e.run;high=hi,warm=false,respa_role=role)
        elseif kind==Int8(2)
            capture_step(e.run;conditional=true,energy=false,warm=false,event=true,high=hi,respa_role=role)
        elseif kind==Int8(3)
            virial_trace_ok(e.run) ? capture_step(e.run;conditional=true,energy=false,warm=false,virial=true,high=hi,respa_role=role) :
                capture_crescale_virial_graph(e.run;high=hi,warm=false,respa_role=role)
        elseif kind==Int8(1) || kind==Int8(6)
            capture_step(e.run;conditional=true,energy=true,warm=false,high=hi,respa_role=role)
        else
            capture_step(e.run;conditional=true,energy=false,warm=false,fast,known,high=hi,respa_role=role)
        end
    end
end

SC.step!(st::SC.SimulationState{T},spec::SC.NVESpec{T},dt::Real;compute_energy::Bool=true) where {T<:AbstractFloat}=
    _engine_step!(st,spec,dt,compute_energy)
SC.step!(st::SC.SimulationState{T},spec::Union{SC.BAOABSpec{T},SC.GSMSpec{T},SC.BAOASpec{T},SC.VVSpec{T},SC.CSVRSpec{T},SC.NHCSpec{T},SC.BrownianSpec{T},SC.EMSpec{T}},dt::Real;compute_energy::Bool=true) where {T<:AbstractFloat}=
    _engine_step!(st,spec,dt,compute_energy)

function _engine_step!(st::SC.SimulationState{T},spec,dt::Real,compute_energy::Bool) where {T<:AbstractFloat}
    dtT=T(dt)
    all_before_step!(st)   # host-only feature hooks (e.g. an expired freeze turns off, as staged)
    isfinite(dtT) && dtT>zero(T) || throw(ArgumentError("dt must be finite and positive"))
    e=st.engine
    e isa StateEngine && e.host_call && error(_REENTRANT_PROVIDER)
    e isa StateEngine && _flush_pending_kick!(e,st)
    # A cell change (`set_box!`) only moved the cell and coordinates the engine follows:
    # forces at the new cell come from the engine instead of a recapture.
    (e isa StateEngine && e.moved && !st.force_valid && e.fingerprint==_fingerprint(st,dtT,spec)) &&
        SC._engine_evaluate!(e,st,false,_tether_active(e.run))
    e=st.engine
    # Fast path: host-only fingerprint (addresses, parameters, feature signature).
    # The support check (which may reduce coefficient arrays on the GPU) runs only
    # when the fingerprint changes, i.e. when a capture is due anyway.
    # `invalidate_forces!` (manual position/velocity edits) also recaptures: the
    # graph's first kick would otherwise consume forces of the old positions.
    if !(e isa StateEngine) || !st.force_valid || e.fingerprint!=_fingerprint(st,dtT,spec)
        # Staged input checks (e.g. a Langevin spec's noise is built for its own dt)
        # throw before anything changes; dt is in the fingerprint, so they run on each change.
        SC.validate_integrator_inputs!(spec,st,dtT)
        if !engine_supported(st,spec)   # no staged fallback
            r=engine_unsupported_reason(st,spec)
            throw(ArgumentError("The device engine does not run this state: " * something(r,"unsupported configuration")))
        end
        e===nothing || (SC._engine_boundary!(e,st); _dispose!(e))
        st.engine=nothing
        # Staged NVE/CSVR clear the stochastic heat/work channels after another integrator.
        if spec isa Union{SC.NVESpec,SC.CSVRSpec,SC.NHCSpec} && st.last_integrator!=SC.integrator_id(spec)
            fill!(st.dq,zero(T)); fill!(st.dU,zero(T))
        end
        st.engine=e=_capture_engine(st,dtT,spec)
    end
    e.stale && _refresh_graphs!(e,st)  # the box changed since capture (barostat event)
    # A periodic boundary bounds how long a latched overflow can wait for its recovery
    # (later launches are no-ops until then) and the recorded flags of a long run.
    length(e.flags)>=BOUNDARY_LAUNCHES && SC._engine_boundary!(e,st)
    kind=_launch_kind(st,e,compute_energy)
    compute_energy && _has_barostat(e.run) && _refresh_baro_full_virial!(e.run)
    M=_engine_respa_interval(e)
    if M>1
        b=e.run.cluster
        role=_respa_role_for_phase(b.respa_phase,M)
        use_fast=(kind==0 && !e.build_pending && e.fast!==nothing && !scheduled_step(e.run,e.device_step0+e.launched))
        use_known=(kind==0 && !e.build_pending && !use_fast && e.prune!==nothing) ?
            (build_step(e.run,e.device_step0+e.launched) ? :build : :prune) : :none
        g=_get_respa_single_graph!(e,kind,role,use_fast,use_known)
        CUDA.launch(g)
        e.launched+=1; e.moved=false
        b.respa_phase=(b.respa_phase+1)%M
        e.build_pending && !use_fast && (e.build_pending=false)
    else
        g=kind==5 ? e.mc_step : kind==6 ? e.sampled : kind==3 ? e.virial : kind==2 ? e.event : kind==1 ? e.sampled : e.plain
        # host-scheduled fixed intervals: plain steps between scheduled ones need no list decision
        (kind==0 && !e.build_pending && e.fast!==nothing && !scheduled_step(e.run,e.device_step0+e.launched)) && (g=e.fast)
        # host-scheduled known decisions: a scheduled plain step prunes, a build step also rebuilds
        (kind==0 && !e.build_pending && g===e.plain && e.prune!==nothing) && (g=build_step(e.run,e.device_step0+e.launched) ? e.build : e.prune)
        # host-scheduled sorting: a plain step at or past the due step is the sort step (flag 4)
        if kind==0 && e.sort!==nothing && e.device_step0+e.launched>=e.sort_due
            g=e.sort; kind=Int8(4); e.sort_due=e.device_step0+e.launched+e.run.ordering.interval
            st.last_reorder_step=max(st.last_reorder_step,st.step)
        end
        if g===e.fast && e.tune!==nothing && !e.tune.decided
            _tuned_launch!(e.tune,e)   # the first fast steps choose the mesh priority
        else
            g isa SplitStep ? _launch_split!(g,e,st) : CUDA.launch(g)
        end
        e.launched+=1; e.moved=false
        e.build_pending && g!==e.fast && (e.build_pending=false)
    end
    push!(e.flags,kind)
    # Device steps end with forces (and, when sampled, energies) at the new positions.
    st.force_valid=true
    st.energy_valid=(kind==1 || kind==6)
    # an event step's graph computes no energies (the barostat read its virial a step
    # earlier); energies requested on it come from one evaluation at the new positions
    kind==2 && compute_energy && SC._engine_evaluate!(e,st,true,_tether_active(e.run))
    # device Monte Carlo barostat: attempt one volume move at completed step boundaries
    if _is_mc_barostat(st.pressure_control) && (st.step+1)%st.pressure_control.interval==0
        device_mc_barostat_attempt!(e,st;use_fast=(kind==Int8(5)))
        M>1 && kind!=Int8(5) && _respa_sync_f_slow_after_mc!(e.run,e.run.cluster)
    end
    all_after_step!(st)
    st.step+=1
    st.last_integrator=SC.integrator_id(spec)
    return nothing
end

"""Graph of the next launch: 2 for a device C-rescale event (every `interval` steps of the
host step counter), 5 for a lightweight MC-energy step (skipping observables/virials),
6 for a full sampled step followed by an MC attempt, 1 for a sampled step (requested or
the step before a C-rescale event whose end-of-step virial the event reads), 3 for a
virial-trace step before C-rescale, 0 otherwise. Host bookkeeping only."""
function _launch_kind(st,e,compute_energy::Bool)
    pc=st.pressure_control
    pc===nothing && return Int8(compute_energy)
    if _is_mc_barostat(pc)
        if (st.step+1)%pc.interval==0
            return (!compute_energy && e.mc_step!==nothing) ? Int8(5) : Int8(6)
        end
        return Int8(compute_energy)
    end
    e.event===nothing && return Int8(compute_energy)
    (st.step+1)%pc.interval==0 && return Int8(2)
    compute_energy && return Int8(1)
    (st.step+2)%pc.interval==0 && return e.virial===nothing ? Int8(1) : Int8(3)
    return Int8(0)
end

"""Launch the segments of a split step with the host force hook between them.
If the hook throws, the step stops after its drift, as on the staged path: forces
are marked invalid, so the next step recaptures from the current positions (the
device step counter has not advanced)."""
function _launch_split!(g::SplitStep,e::StateEngine,st;first::Int=1,resume=nothing)
    f=_host_feature(e.run); n=length(g.segments)
    for k in first:n
        CUDA.launch(k==first && resume!==nothing ? resume : g.segments[k])
        k==n && break
        e.host_call=true
        try
            host_force!(f,st,g.energy && k==n-1)
        catch
            st.force_valid=false; st.energy_valid=false
            rethrow()
        finally
            e.host_call=false
        end
    end
    return nothing
end

SC.step_graph!(st::SC.SimulationState{T},spec::Union{SC.NVESpec{T},SC.BAOABSpec{T},SC.GSMSpec{T},SC.BAOASpec{T},SC.VVSpec{T},SC.CSVRSpec{T},SC.NHCSpec{T},SC.BrownianSpec{T},SC.EMSpec{T}},dt::Real;compute_energy::Bool=true) where {T<:AbstractFloat}=
    SC.step!(st,spec,dt;compute_energy)

# Maximum consecutive plain (kind==0, no barostat event/virial/MC, no freeze expiry, no sort due)
# steps starting at `st.step` within `limit`.
function _plain_batch_limit(st,e::StateEngine,limit::Int)
    cap=min(limit,BOUNDARY_LAUNCHES-length(e.flags))
    cap<=0 && return 0
    if st.freeze_mode!=SC.FREEZE_NONE && st.freeze_until>=0
        cap=min(cap,max(0,st.freeze_until-st.step))
    end
    if e.sort!==nothing
        dstep=e.device_step0+e.launched
        cap=min(cap,max(0,e.sort_due-dstep))
    end
    if SC._com_removal_active(st)
        ivc=st.com_remove_interval
        cap=min(cap,ivc-(st.step%ivc))
    end
    pc=st.pressure_control
    if pc!==nothing && (_is_mc_barostat(pc) || e.event!==nothing)
        iv=pc.interval
        r=(st.step+1)%iv
        to_ev=r==0 ? 0 : (iv-r)
        if _is_mc_barostat(pc)
            cap=min(cap,to_ev)
        else
            cap=min(cap,max(0,to_ev-1))
        end
    end
    return cap
end

# Build a plain host-scheduled step-kind vector of length K starting at device phase `pl = dstep % nl`.
function _plain_schedule_kinds(pl::Integer,K::Integer,nl::Integer,np::Integer,known::Bool)
    pli=Int(pl); Ki=Int(K); nli=Int(nl); npi=Int(np)
    kinds=Vector{Symbol}(undef,Ki)
    @inbounds for k in 0:(Ki-1)
        p=(pli+k)%nli
        kinds[k+1]=p==0 ? (known ? :build : :plain) :
                   (p%npi==0 ? (known ? :prune : :plain) : :fast)
    end
    return kinds
end

# Choose full-cycle barostat super-batch `(key, K, mode, kinds_or_nothing, cached_g)` covering
# `ncyc >= 1` full `iv`-step NPT-MC or NPT-CR cycles (`K = ncyc * iv <= max_super_batch_steps`)
# in one CUDA graph.
function _select_super_batch_plan(st,e::StateEngine,rem::Int;need_kinds::Bool=false)
    run=e.run
    M=_engine_respa_interval(e)
    (run.cluster!==nothing && !e.build_pending && (M==1 || run.cluster.respa_phase==0)) || return nothing
    pc=st.pressure_control
    pc===nothing && return nothing
    cfg=engine_config()
    iv=pc.interval
    (2<=iv<=cfg.max_super_batch_steps && rem>=iv && (st.step%iv)==0 && iv%M==0) || return nothing
    avail_ev=rem
    if st.freeze_mode!=SC.FREEZE_NONE && st.freeze_until>=0
        avail_ev=min(avail_ev,max(0,st.freeze_until-st.step))
    end
    if e.sort!==nothing
        avail_ev=min(avail_ev,max(0,e.sort_due-(e.device_step0+e.launched)))
    end
    if SC._com_removal_active(st)
        ivc=st.com_remove_interval
        ivc<iv && return nothing
        avail_ev=min(avail_ev,ivc-(st.step%ivc))
    end
    avail_ev<iv && return nothing
    ncyc=need_kinds ? 1 : min(cfg.max_super_batch_steps÷iv,avail_ev÷iv)
    K=ncyc*iv
    is_mc=_is_mc_barostat(pc)
    if is_mc
        e.mc_step!==nothing || return nothing
    else
        (e.event!==nothing && e.virial!==nothing) || return nothing
    end
    mode=is_mc ? :mc : :cr
    eng=run.cluster.eng
    if e.fast!==nothing
        nl=Int(CP.engine_nstlist(eng)); np=Int(CP.engine_nstprune(eng))
        dstep=e.device_step0+e.launched
        pl=dstep%nl; known=e.prune!==nothing
        key=M==1 ? (is_mc ? (:npt_mc_cycle,K,iv,pl,nl,np,known) : (:npt_cr_cycle,K,iv,pl,nl,np,known)) :
                   (is_mc ? (:npt_mc_cycle,K,iv,pl,nl,np,known,M) : (:npt_cr_cycle,K,iv,pl,nl,np,known,M))
        if !need_kinds
            g=get(e.batches,key,nothing)
            g!==nothing && return (key,K,mode,nothing,g)
        end
        (need_kinds || length(e.batches)<cfg.max_cached_batches) || return nothing
        kinds=Vector{Symbol}(undef,K)
        if is_mc
            @inbounds for cyc in 0:(ncyc-1)
                off=cyc*iv
                for k in 0:(iv-2)
                    p=(pl+off+k)%nl
                    kinds[off+k+1]=p==0 ? (known ? :build : :plain) :
                                   (p%np==0 ? (known ? :prune : :plain) : :fast)
                end
                pm=(pl+off+iv-1)%nl
                kinds[off+iv]=pm==0 ? (known ? :mc_build : :mc_step) :
                              (pm%np==0 ? (known ? :mc_prune : :mc_step) : :mc_fast)
            end
        else
            @inbounds for cyc in 0:(ncyc-1)
                off=cyc*iv
                for k in 0:(iv-3)
                    p=(pl+off+k)%nl
                    kinds[off+k+1]=p==0 ? (known ? :build : :plain) :
                                   (p%np==0 ? (known ? :prune : :plain) : :fast)
                end
                pv=(pl+off+iv-2)%nl
                kinds[off+iv-1]=pv==0 ? (known ? :virial_build : :virial) :
                                (pv%np==0 ? (known ? :virial_prune : :virial) : :virial_fast)
                pe=(pl+off+iv-1)%nl
                kinds[off+iv]=pe==0 ? (known ? :event_build : :event) :
                              (pe%np==0 ? (known ? :event_prune : :event) : :event_fast)
            end
        end
        return (key,K,mode,kinds,nothing)
    end
    key=M==1 ? (is_mc ? (:npt_mc_plain,K,iv) : (:npt_cr_plain,K,iv)) :
               (is_mc ? (:npt_mc_plain,K,iv,M) : (:npt_cr_plain,K,iv,M))
    if !need_kinds
        g=get(e.batches,key,nothing)
        g!==nothing && return (key,K,mode,nothing,g)
    end
    (need_kinds || length(e.batches)<cfg.max_cached_batches) || return nothing
    kinds=Vector{Symbol}(undef,K)
    @inbounds for cyc in 0:(ncyc-1)
        off=cyc*iv
        if is_mc
            for k in 1:(iv-1); kinds[off+k]=:plain; end
            kinds[off+iv]=:mc_step
        else
            for k in 1:(iv-2); kinds[off+k]=:plain; end
            kinds[off+iv-1]=:virial; kinds[off+iv]=:event
        end
    end
    return (key,K,mode,kinds,nothing)
end

function _select_respa_batch_plan(e::StateEngine,avail::Int,M::Int;need_kinds::Bool=false)
    run=e.run; b=run.cluster
    (b.respa_phase==0 && avail>=M) || return nothing
    cfg=engine_config()
    maxb=max(M,cfg.max_batch_steps)
    maxc=cfg.max_cached_batches
    if e.fast!==nothing
        nl=Int(CP.engine_nstlist(b.eng)); np=Int(CP.engine_nstprune(b.eng))
        dstep=e.device_step0+e.launched
        pl=dstep%nl; pp=dstep%np
        known=e.prune!==nothing
        pending=e.build_pending
        step_u=lcm(nl,M)
        if !pending && step_u<=maxb && avail>=step_u
            ncyc=need_kinds ? 1 : min(maxb÷step_u,avail÷step_u)
            K=ncyc*step_u
            key=(:list_cycle,pl,K,nl,np,known,M)
            if !need_kinds
                g=get(e.batches,key,nothing)
                g!==nothing && return (key,K,pl!=0 && pp!=0,nothing,g)
            end
            if pl==0 || need_kinds || length(e.batches)<maxc
                kinds=_plain_schedule_kinds(pl,K,nl,np,known)
                return (key,K,kinds[1]===:fast,kinds,nothing)
            end
        end
        step_p=lcm(np,M)
        if pp==0 && !pending && step_p<=maxb && avail>=step_p
            K=step_p
            key=(:respa_prune_cycle,pl,K,nl,np,known,M)
            if !need_kinds
                g=get(e.batches,key,nothing)
                g!==nothing && return (key,K,false,nothing,g)
            end
            if need_kinds || length(e.batches)<maxc
                kinds=_plain_schedule_kinds(pl,K,nl,np,known)
                return (key,K,false,kinds,nothing)
            end
        end
        K=(min(avail,maxb)÷M)*M
        if K>=M
            key=(:respa_sched,pl,K,nl,np,known,pending,M)
            if !need_kinds
                g=get(e.batches,key,nothing)
                g!==nothing && return (key,K,!pending && pl!=0 && pp!=0,nothing,g)
            end
            if need_kinds || length(e.batches)<maxc
                kinds=_plain_schedule_kinds(pl,K,nl,np,known)
                pending && (kinds[1]=:plain)
                return (key,K,kinds[1]===:fast,kinds,nothing)
            end
        end
        return nothing
    end
    for k0 in (min(40,maxb),min(20,maxb),min(10,maxb),min(4,maxb),M)
        K=(min(k0,avail)÷M)*M
        if K>=M
            key=(:plain_batch,K,M)
            if !need_kinds
                g=get(e.batches,key,nothing)
                g!==nothing && return (key,K,false,nothing,g)
            end
            if need_kinds || length(e.batches)<maxc
                return (key,K,false,fill(:plain,K),nothing)
            end
        end
    end
    return nothing
end

# Choose canonical plain batch `(key, K, first_is_fast, kinds_or_nothing, cached_g)` of length K in 2..avail.
# Returns cached graph directly on hit with zero `Vector{Symbol}` allocation!
function _select_batch_plan(e::StateEngine,avail::Int;need_kinds::Bool=false)
    M=_engine_respa_interval(e)
    M>1 && return _select_respa_batch_plan(e,avail,M;need_kinds)
    avail<2 && return nothing
    cfg=engine_config()
    maxb=max(2,cfg.max_batch_steps)
    maxc=cfg.max_cached_batches
    run=e.run
    if run.cluster!==nothing && e.fast!==nothing
        nl=Int(CP.engine_nstlist(run.cluster.eng)); np=Int(CP.engine_nstprune(run.cluster.eng))
        dstep=e.device_step0+e.launched
        pl=dstep%nl; pp=dstep%np
        known=e.prune!==nothing
        pending=e.build_pending
        if !pending && nl<=maxb && avail>=nl
            ncyc=need_kinds ? 1 : min(maxb÷nl,avail÷nl)
            K=ncyc*nl
            key=(:list_cycle,pl,K,nl,np,known)
            if !need_kinds
                g=get(e.batches,key,nothing)
                g!==nothing && return (key,K,pl!=0 && pp!=0,nothing,g)
            end
            if pl==0 || need_kinds || length(e.batches)<maxc
                kinds=_plain_schedule_kinds(pl,K,nl,np,known)
                return (key,K,kinds[1]===:fast,kinds,nothing)
            end
        end
        if pp==0 && np>=2 && np<=maxb && avail>=np
            first_k=pl==0 ? (known ? :build : :plain) : ((known && !pending) ? :prune : :plain)
            key=(:prune_cycle,first_k,np)
            if !need_kinds
                g=get(e.batches,key,nothing)
                g!==nothing && return (key,np,false,nothing,g)
            end
            if need_kinds || length(e.batches)<maxc
                kinds=Symbol[first_k,fill(:fast,np-1)...]
                return (key,np,false,kinds,nothing)
            end
        end
        if pp>0
            kf=min(avail,np-pp,maxb)
            if kf>=2
                key=pending ? (:pending_fast,kf) : (:fast_only,kf)
                if !need_kinds
                    g=get(e.batches,key,nothing)
                    g!==nothing && return (key,kf,!pending,nothing,g)
                end
                if need_kinds || length(e.batches)<maxc
                    kinds=pending ? Symbol[:plain,fill(:fast,kf-1)...] : fill(:fast,kf)
                    return (key,kf,!pending,kinds,nothing)
                end
            end
        end
        return nothing
    end
    for K in (min(40,maxb),min(20,maxb),min(10,maxb),min(4,maxb))
        if K>=2 && avail>=K
            key=(:plain_batch,K)
            if !need_kinds
                g=get(e.batches,key,nothing)
                g!==nothing && return (key,K,false,nothing,g)
            end
            if need_kinds || length(e.batches)<maxc
                return (key,K,false,fill(:plain,K),nothing)
            end
        end
    end
    return nothing
end

function _materialize_batch_kinds(key,K::Int,kinds)
    kinds!==nothing && return kinds
    tag=key[1]
    tag===:list_cycle && return _plain_schedule_kinds(key[2],K,key[4],key[5],key[6])
    tag===:prune_cycle && return Symbol[key[2],fill(:fast,K-1)...]
    tag===:fast_only && return fill(:fast,K)
    tag===:pending_fast && return Symbol[:plain,fill(:fast,K-1)...]
    return fill(:plain,K)
end

function _engine_step_many!(st::SC.SimulationState{T},spec,dt::Real,nsteps::Int,compute_energy::Bool) where {T<:AbstractFloat}
    nsteps<=0 && return nothing
    if nsteps==1 || compute_energy || !engine_config().batch_graph
        for _ in 1:nsteps
            _engine_step!(st,spec,dt,compute_energy)
        end
        return nothing
    end
    dtT=T(dt)
    isfinite(dtT) && dtT>zero(T) || throw(ArgumentError("dt must be finite and positive"))
    done=0
    all_before_step!(st)
    if !(st.engine isa StateEngine) || !st.force_valid || st.engine.stale ||
       st.engine.fingerprint!=_fingerprint(st,dtT,spec)
        _engine_step!(st,spec,dt,false)
        done+=1
        done>=nsteps && return nothing
    end
    e=st.engine
    if e.plain isa SplitStep
        while done<nsteps
            _engine_step!(st,spec,dt,false)
            done+=1
        end
        return nothing
    end
    integ_id=SC.integrator_id(spec)
    fp_dirty=false
    try
    while done<nsteps
        has_host_hooks=(st.freeze_mode!=SC.FREEZE_NONE) || st.force_freeze_spring ||
                       (st.external_potential!==nothing && SC.has_host_step_hooks(st.external_potential))
        if has_host_hooks
            _flush_pending_kick!(st.engine,st)
            all_before_step!(st)
        end
        e=st.engine
        if !(e isa StateEngine) || !st.force_valid || e.stale ||
           ((fp_dirty || has_host_hooks) && e.fingerprint!=_fingerprint(st,dtT,spec))
            _flush_pending_kick!(e,st)
            _engine_step!(st,spec,dt,false)
            fp_dirty=true
            done+=1
            continue
        end
        fp_dirty=false
        if length(e.flags)>=BOUNDARY_LAUNCHES
            SC._engine_boundary!(e,st)
            fp_dirty=true
            continue
        end
        rem=nsteps-done
        tuning=e.tune!==nothing && !e.tune.decided
        splan=_select_super_batch_plan(st,e,rem;need_kinds=tuning)
        if splan!==nothing
            _flush_pending_kick!(e,st)
            skey,K,smode,skinds,sg=splan
            if !isempty(e.flags) && length(e.flags)+K>BOUNDARY_LAUNCHES
                SC._engine_boundary!(e,st)
                fp_dirty=true
                (e.stale || e.build_pending) && continue
                tuning=e.tune!==nothing && !e.tune.decided
                splan=_select_super_batch_plan(st,e,rem;need_kinds=tuning)
                splan===nothing && continue
                skey,K,smode,skinds,sg=splan
            end
            if tuning
                _tuned_batch_launch!(e.tune,e,skey,skinds;warm=false)
            else
                if sg===nothing
                    sg=capture_batch_steps(e.run,skinds;high=_fast_high(e),warm=false)
                    e.batches[skey]=sg
                end
                CUDA.launch(sg)
            end
            e.launched+=K; e.moved=false
            nold=length(e.flags); resize!(e.flags,nold+K)
            @inbounds for j in (nold+1):(nold+K)
                e.flags[j]=Int8(0)
            end
            iv_sb=st.pressure_control.interval
            ncyc_sb=K÷iv_sb
            if smode===:mc
                @inbounds for cyc in 1:ncyc_sb
                    e.flags[nold+cyc*iv_sb]=Int8(5)
                end
            else
                @inbounds for cyc in 1:ncyc_sb
                    e.flags[nold+cyc*iv_sb-1]=Int8(3)
                    e.flags[nold+cyc*iv_sb]=Int8(2)
                end
            end
            st.force_valid=true
            st.energy_valid=false
            has_host_hooks && all_after_step!(st)
            st.step+=K
            st.last_integrator=integ_id
            done+=K
            continue
        end
        if !isempty(e.flags) && e.fast!==nothing && !e.build_pending && e.run.cluster!==nothing
            M_p=_engine_respa_interval(e)
            nl_p=lcm(Int(CP.engine_nstlist(e.run.cluster.eng)),M_p)
            if nl_p<=max(2,engine_config().max_batch_steps) && rem>=nl_p && length(e.flags)+nl_p>BOUNDARY_LAUNCHES
                SC._engine_boundary!(e,st)
                fp_dirty=true
                (e.stale || e.build_pending) && continue
                tuning=e.tune!==nothing && !e.tune.decided
            end
        end
        avail=_plain_batch_limit(st,e,rem)
        plan=avail>=2 ? _select_batch_plan(e,avail;need_kinds=tuning) : nothing
        if plan===nothing
            _flush_pending_kick!(e,st)
            _engine_step!(st,spec,dt,false)
            fp_dirty=true
            done+=1
            continue
        end
        key,K,first_fast,kinds,g=plan
        if tuning
            _flush_pending_kick!(e,st)
            _tuned_batch_launch!(e.tune,e,key,kinds;warm=true)
        else
            kp_ok=(e.run.cluster!==nothing) && !has_host_hooks && (_engine_respa_interval(e)==1) &&
                  (_baoab_interstep_fusable(e.run) || _vv_interstep_fusable(e.run))
            fuse_in_b=e.kick_pending && kp_ok
            sc_in_b=fuse_in_b ? e.kick_pending_scatter : 0
            e.kick_pending && !fuse_in_b && _flush_pending_kick!(e,st)
            defer_out_b=kp_ok && (avail>K) && (length(e.flags)+K<BOUNDARY_LAUNCHES)
            if fuse_in_b || defer_out_b
                kp_key=(key,fuse_in_b,sc_in_b,defer_out_b)
                entry=get(e.batches,kp_key,nothing)
                if entry===nothing
                    kinds_kp=_materialize_batch_kinds(key,K,kinds)
                    g_kp,sc_ex=_capture_batch_steps_kp(e.run,kinds_kp;high=_fast_high(e),warm=!fuse_in_b,
                                                       fuse_entry=fuse_in_b,entry_scatter=sc_in_b,defer_exit=defer_out_b)
                    entry=(g_kp,sc_ex)
                    length(e.batches)<engine_config().max_cached_batches && (e.batches[kp_key]=entry)
                end
                CUDA.launch(entry[1])
                e.kick_pending=defer_out_b
                e.kick_pending_scatter=defer_out_b ? entry[2] : 0
            else
                if g===nothing
                    g=capture_batch_steps(e.run,kinds;high=_fast_high(e))
                    e.batches[key]=g
                end
                CUDA.launch(g)
            end
        end
        e.launched+=K; e.moved=false
        e.build_pending && !first_fast && (e.build_pending=false)
        nold=length(e.flags); resize!(e.flags,nold+K)
        @inbounds for j in (nold+1):(nold+K)
            e.flags[j]=Int8(0)
        end
        st.force_valid=true
        st.energy_valid=false
        has_host_hooks && all_after_step!(st)
        st.step+=K
        st.last_integrator=integ_id
        done+=K
    end
    finally
        st.engine isa StateEngine && _flush_pending_kick!(st.engine,st)
    end
    return nothing
end

SC.step_many!(st::SC.SimulationState{T},spec::SC.NVESpec{T},dt::Real,nsteps::Integer;compute_energy::Bool=false) where {T<:AbstractFloat}=
    _engine_step_many!(st,spec,dt,Int(nsteps),compute_energy)
SC.step_many!(st::SC.SimulationState{T},spec::Union{SC.BAOABSpec{T},SC.GSMSpec{T},SC.BAOASpec{T},SC.VVSpec{T},SC.CSVRSpec{T},SC.NHCSpec{T},SC.BrownianSpec{T},SC.EMSpec{T}},dt::Real,nsteps::Integer;compute_energy::Bool=false) where {T<:AbstractFloat}=
    _engine_step_many!(st,spec,dt,Int(nsteps),compute_energy)
