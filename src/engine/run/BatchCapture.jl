# Included in ParticleDynamics.DeviceEngine. Multi-step & super-batch CUDA graph
# capture (`capture_graphs`, `capture_batch_steps`, ELL step appender).

# Append one plain non-host-force ELL step onto `graph` starting after `deps`.
function _append_ell_step!(graph::CUDA.CuGraph,deps,run;streams=nothing)
    CC_G=NL.ConditionalCUDA; ws=run.neighbors
    st=streams===nothing ? NL._GraphCaptureStreams() : streams
    cur=NL._dedup_nodes(CC_G.CUgraphNode[deps...])
    if _ell_mesh_parallel(run)
        m=run.mesh; th=run.thermostat
        handle=Ref{CC_G.CUgraphConditionalHandle}()
        CC_G.cuGraphConditionalHandleCreate(handle,graph,graph.ctx,UInt32(0),CC_G.CU_GRAPH_COND_ASSIGN_DEFAULT)
        CUDA.@cuda launch=false NL._device_set_rebuild_condition_kernel!(handle[],ws.state)
        CUDA.synchronize()
        first=NL._capture_into!(graph,cur;streams=st) do
            enqueue_drift!(run;csvr=false); decide_policy!(ws,run.r,Val(run.rebuild_policy))
            CUDA.@cuda threads=1 blocks=1 NL._device_set_rebuild_condition_kernel!(handle[],ws.state)
        end
        cond,body=NL._add_conditional_graph_deps!(graph,handle[],first)
        NL._add_child_graph!(body,NL.capture_graph(() -> enqueue_rebuild!(run)),CC_G.CUgraphNode[])
        cdeps=CC_G.CUgraphNode[cond]
        pairs=NL._capture_into!(graph,() -> (features_position_sample!(run);
            _enqueue_pair_force!(run;energy=false)),cdeps;streams=st)
        mesh=NL._capture_into!(graph,() -> ES.mesh_transform!(m.solver,run.r...,m.q,false,m.order;
            geom=ws.geom,concurrent=(th isa CSVRData)),pairs;streams=st)
        joins=mesh
        if th isa CSVRData
            joins=NL._merge_nodes(joins,NL._capture_into!(graph,() -> enqueue_csvr_half!(run,th),cdeps;streams=st))
        end
        return NL._capture_into!(graph,() -> (ES.mesh_gather!(m.solver,run.r...,m.q,run.f...,run.energy,
            m.Vglobal,false,m.order;geom=ws.geom); features_after_force!(run;energy=false); _finish_after_force!(run;energy=false)),joins;streams=st)
    elseif run.fusion!==nothing
        free=host_sorted(run)
        handle=Ref{CC_G.CUgraphConditionalHandle}()
        CC_G.cuGraphConditionalHandleCreate(handle,graph,graph.ctx,UInt32(0),CC_G.CU_GRAPH_COND_ASSIGN_DEFAULT)
        compile_fused_prefix!(run,UInt64(handle[]),Val(true))
        has_fcsvr=_fused_csvr(run)!==nothing
        has_fcsvr && enqueue_csvr_draws!(run;launch=false)
        CUDA.synchronize()
        first=NL._capture_into!(graph,() -> enqueue_fused_prefix!(run,UInt64(handle[]),Val(true)),cur;streams=st)
        cond,body=NL._add_conditional_graph_deps!(graph,handle[],first)
        NL._add_child_graph!(body,NL.capture_graph(() -> enqueue_rebuild!(run;reorder=!free)),CC_G.CUgraphNode[])
        fin=NL._capture_into!(graph,() -> fused_suffix!(run;energy=false),CC_G.CUgraphNode[cond];streams=st)
        if has_fcsvr
            dr=NL._capture_into!(graph,() -> enqueue_csvr_draws!(run),first;streams=st)
            return NL._merge_nodes(fin,dr)
        end
        return fin
    else
        sections,suffix=step_plan(run;event=false)
        for (prefix,rebuild) in sections
            handle=Ref{CC_G.CUgraphConditionalHandle}()
            CC_G.cuGraphConditionalHandleCreate(handle,graph,graph.ctx,UInt32(0),CC_G.CU_GRAPH_COND_ASSIGN_DEFAULT)
            CUDA.@cuda launch=false NL._device_set_rebuild_condition_kernel!(handle[],ws.state)
            CUDA.synchronize()
            first=NL._capture_into!(graph,cur;streams=st) do
                prefix()
                CUDA.@cuda threads=1 blocks=1 NL._device_set_rebuild_condition_kernel!(handle[],ws.state)
            end
            cond,body=NL._add_conditional_graph_deps!(graph,handle[],first)
            NL._add_child_graph!(body,NL.capture_graph(rebuild),CC_G.CUgraphNode[])
            cur=CC_G.CUgraphNode[cond]
        end
        return NL._capture_into!(graph,suffix(false),cur;streams=st)
    end
end

@inline _is_mc_batch_kind(k::Symbol)=k===:mc_step || k===:mc_fast || k===:mc_prune || k===:mc_build
@inline _is_virial_batch_kind(k::Symbol)=k===:virial || k===:virial_fast || k===:virial_prune || k===:virial_build
@inline _is_event_batch_kind(k::Symbol)=k===:event || k===:event_fast || k===:event_prune || k===:event_build
@inline function _batch_kind_schedule(k::Symbol)
    (k===:fast || k===:mc_fast || k===:virial_fast || k===:event_fast) && return true,:none
    (k===:prune || k===:mc_prune || k===:virial_prune || k===:event_prune) && return false,:prune
    (k===:build || k===:mc_build || k===:virial_build || k===:event_build) && return false,:build
    return false,:none
end

function _flush_fc_abort_kernel!(state,fc)
    if _fc_has_stage1_overflow(fc) && blockIdx().x==Int32(1) && threadIdx().x==Int32(1)
        @inbounds if state[NL.DN_ERROR]==Int64(0)
            state[NL.DN_VALID]=Int64(0)
            state[NL.DN_ERROR]=NL.DN_CAPACITY_ERROR
            state[NL.DN_SECTION]=Int64(99)
        end
    end
    return nothing
end

function _enqueue_guarded_scatter_only!(ws,eng::CP.ClusterPairEngine{T},q,fx,fy,fz,Epot,V;
                                        add::Bool=false,launch::Bool=true) where {T}
    L=eng.list
    th,bl=CP._launch1(L.nslot)
    charged=eng.coulomb && q!==nothing
    args=(fx,fy,fz,Epot,V,CP._slot_forces(eng),eng.Ec,eng.Vc,L.perm,
          charged ? q : L.qs,T(0.5)*eng.coul.C*eng.selfc,
          Val(false),Val(charged),Val(add),
          L.s6,T(0.5)*eng.dselfc,Val(eng.dispersion),L.counts,ws.state,Int64(99))
    k=@cuda launch=false NL._device_if_valid!(ws.state,CP._scatter_kernel!,args...)
    launch && k(ws.state,CP._scatter_kernel!,args...;threads=th,blocks=bl)
    return nothing
end

"""Capture a lightweight CUDA graph that flushes a cross-batch deferred final half-kick
(optional guarded `fc` scatter + Stage-1 `fc_i32` abort guard + `enqueue_kick!(advance=false)`
+ `aux_kick!` + `_features_after_kick!`) without advancing `DN_STEP`."""
function _capture_flush_kick_graph(run::Run,scatter::Int)
    ws=run.neighbors; b=run.cluster
    compile_integration!(run)
    cc=rw_fast_path(run) ? _cc_feature(run) : nothing
    split_cc=cc!==nothing && !(run.thermostat isa CSVRData)
    rep=!csvr_lazy_report(run)
    if scatter!=0 && b!==nothing
        fc_out=CP._slot_forces(b.eng)
        @cuda launch=false _flush_fc_abort_kernel!(ws.state,fc_out)
        _enqueue_guarded_scatter_only!(ws,b.eng,b.q,run.f...,run.energy,run.virial;add=(scatter==1),launch=false)
    end
    if split_cc
        enqueue_rw_kick!(run;launch=false,advance=false,solute=false,write_ekin=false,report=rep)
        enqueue_rw_solute_kick!(run;launch=false,write_ekin=false)
        (run.thermostat isa LangevinData && run.thermostat.track_thermo) || after_kick!(run,cc;energy=false,launch=false)
    end
    any_aux_dof(run) && features_aux_kick!(run,run.dt;launch=false)
    CUDA.synchronize()
    g=NL.capture_graph() do
        if scatter!=0 && b!==nothing
            fc_out=CP._slot_forces(b.eng)
            @cuda threads=1 blocks=1 _flush_fc_abort_kernel!(ws.state,fc_out)
            _enqueue_guarded_scatter_only!(ws,b.eng,b.q,run.f...,run.energy,run.virial;add=(scatter==1))
        end
        if split_cc
            enqueue_rw_kick!(run;advance=false,solute=false,write_ekin=false,report=rep)
            enqueue_rw_solute_kick!(run;write_ekin=false)
            (run.thermostat isa LangevinData && run.thermostat.track_thermo) || after_kick!(run,cc;energy=false)
            any_aux_dof(run) && features_aux_kick!(run,run.dt)
            _features_after_kick!(run;energy=false,opts=StepCaptureOpts(false,false,true))
        else
            enqueue_kick!(run;advance=false,report=rep)
            any_aux_dof(run) && features_aux_kick!(run,run.dt)
            _features_after_kick!(run;energy=false)
        end
    end
    exec=CUDA.instantiate(g)
    isdefined(CUDA,:upload) && hasmethod(CUDA.upload,Tuple{typeof(exec)}) && CUDA.upload(exec)
    return exec
end

"""Capture a single CUDA graph executing `length(kinds)` consecutive steps without host
intervention (`kinds` entries in plain `(:fast, :prune, :build, :plain)`, MC
`(:mc_fast, :mc_prune, :mc_build, :mc_step)` with inline MC trial, C-rescale virial
`(:virial_fast, :virial_prune, :virial_build, :virial)`, and C-rescale event
`(:event_fast, :event_prune, :event_build, :event)` for cluster runs, or `:plain` for ELL runs).
Every step's nodes and conditional handles live directly on the root `CuGraph`."""
function _mc_oop_can_defer_scatter_batch(run,b)
    bar=b.barostat
    bar isa DeviceMonteCarloBarostat || return false
    _mc_oop_eonly_eligible(run,b,bar) || return false
    _mc_oop_can_defer_scatter(run,b) || return false
    if rw_fast_path(run)
        T=eltype(run.r[1]); Tf=force_eltype(run); w=_rw_feature(run).ws
        return _rw_use_warp(T,w,Tf) || _rw_use_mixed_df64(T,w,Tf)
    end
    return _cc_feature(run)!==nothing
end

function _capture_batch_steps_kp(run::Run,kinds::AbstractVector{Symbol};high::Bool=engine_config().mesh_priority,
                                 warm::Bool=true,fuse_entry::Bool=false,entry_scatter::Int=0,
                                 defer_exit::Bool=false)
    _host_forces(run) && throw(ArgumentError("Host-force runs cannot use batched CUDA graphs"))
    isempty(kinds) && throw(ArgumentError("Batch must contain at least one step"))
    compile_integration!(run)
    @cuda launch=false NL._device_neighbor_advance_kernel!(run.neighbors.state)
    mts_M=(run.cluster!==nothing && _respa_active(run.cluster)) ? run.cluster.mts_interval : 1
    mts_M>1 && (length(kinds)%mts_M==0 ||
        throw(ArgumentError("RESPA batch length $(length(kinds)) must be a multiple of mts_mesh_interval $(mts_M)")))
    can_fuse_pre=run.cluster!==nothing && (length(kinds)>=2 || fuse_entry || defer_exit) &&
                 (_baoab_interstep_fusable(run) || _vv_interstep_fusable(run))
    scatter_mode_pre=can_fuse_pre ? _step_scatter_fuse_mode(run,run.cluster;no_build=false) : 0
    _compile_batch_fused!(run,scatter_mode_pre)
    if can_fuse_pre
        sm_nb=_step_scatter_fuse_mode(run,run.cluster;no_build=true)
        sm_nb!=scatter_mode_pre && sm_nb!=0 && _compile_batch_fused!(run,sm_nb)
        fuse_entry && entry_scatter!=0 && entry_scatter!=scatter_mode_pre && entry_scatter!=sm_nb &&
            _compile_batch_fused!(run,entry_scatter)
        if !_has_mesh(run.cluster) && (scatter_mode_pre==1 || sm_nb==1)
            _enqueue_respa_zero3!(run.neighbors,run.f;launch=false,guarded=true)
        end
    end
    if mts_M>1
        _compile_respa_kernels!(run,run.cluster)
        if can_fuse_pre
            sm_in=_step_scatter_fuse_mode(run,run.cluster;skip_mesh=true,no_build=false)
            sm_in!=scatter_mode_pre && sm_in!=0 && _compile_batch_fused!(run,sm_in)
            sm_in_nb=_step_scatter_fuse_mode(run,run.cluster;skip_mesh=true,no_build=true)
            sm_in_nb!=sm_in && sm_in_nb!=scatter_mode_pre && sm_in_nb!=0 && _compile_batch_fused!(run,sm_in_nb)
        end
    end
    run.cluster!==nothing && _compile_cluster_ext_kernels!(run,run.cluster)
    has_mc=any(_is_mc_batch_kind,kinds)
    has_virial=any(_is_virial_batch_kind,kinds)
    has_event=any(_is_event_batch_kind,kinds)
    if run.cluster!==nothing
        b=run.cluster
        if has_mc
            _compile_mc_step!(run;warm)
            _compile_mc_fast!(run,b.barostat::DeviceMonteCarloBarostat)
            if _mc_oop_can_defer_scatter_batch(run,b)
                fp_mc=_can_fuse_posq(run,b)
                cc_mc=_cc_feature(run)
                if rw_fast_path(run)
                    sol_mc=cc_mc===nothing
                    enqueue_rw_drift!(run;launch=false,bath=true,solute=sol_mc,pack_posq=false,scatter=1)
                    fp_mc && enqueue_rw_drift!(run;launch=false,bath=true,solute=sol_mc,pack_posq=true,scatter=1)
                end
                if cc_mc!==nothing
                    if _vv_interstep_fusable(run)
                        enqueue_cc_vv_step!(run,cc_mc;do_b2=false,launch=false,pack_posq=false,scatter=1)
                        fp_mc && enqueue_cc_vv_step!(run,cc_mc;do_b2=false,launch=false,pack_posq=true,scatter=1)
                    elseif _baoab_interstep_fusable(run)
                        enqueue_cc_baoab_fused_step!(run,cc_mc;do_b2=false,launch=false,pack_posq=false,scatter=1)
                        fp_mc && enqueue_cc_baoab_fused_step!(run,cc_mc;do_b2=false,launch=false,pack_posq=true,scatter=1)
                    end
                end
            end
        end
        if has_virial
            if virial_trace_ok(run)
                enqueue_virial_trace_sample!(run,b;launch=false)
                if warm
                    eng=b.eng
                    if !(b.replace_pairs && b.replaces_sr_coul)
                        sdata=CP._is_custom_pair(eng) ? CP.cluster_pair_step_data(eng.pf,run) : nothing
                        CP.enqueue_pairs!(eng,false,Val(false);trace=true,step_data=sdata)
                        _zero_slot_forces!(eng)
                    end
                    fill!(eng.vtrace,0.0)
                end
            else
                _compile_crescale_virial!(run;warm)
            end
        end
        if has_event
            enqueue_crescale!(run,b;launch=false)
            if b.barostat isa DeviceCRescale && _can_fuse_posq(run,b) && _crescale_can_pack_posq(b.barostat)
                enqueue_crescale!(run,b;launch=false,pack_posq=true)
            end
        end
    elseif has_mc || has_virial || has_event
        throw(ArgumentError("ELL batch graphs support only :plain steps"))
    end
    CUDA.synchronize()
    run.fusion!==nothing && enqueue_csvr_draws_now!(run)
    graph=CUDA.CuGraph()
    streams=NL._GraphCaptureStreams()
    deps=NL.ConditionalCUDA.CUgraphNode[]
    use_cc_high=false
    use_infl_high=false
    use_bonded_high=false
    exit_scatter=0
    if run.cluster!==nothing
        b=run.cluster
        vtr_ok=has_virial && virial_trace_ok(run)
        K=length(kinds)
        can_f=(K>=2 || fuse_entry || defer_exit)
        use_baoab=can_f && _baoab_interstep_fusable(run)
        use_vv=!use_baoab && can_f && _vv_interstep_fusable(run)
        use_fused=use_baoab || use_vv
        has_rw=use_fused && rw_fast_path(run)
        cc=(use_baoab || use_vv) ? _cc_feature(run) : nothing
        use_mega=has_rw && cc!==nothing && _can_mega_interstep(run)
        use_cc_high=has_rw && cc!==nothing && !use_mega
        use_infl_high=has_event && _has_mesh(b) && b.barostat isa DeviceCRescale && engine_config().mesh_parallel
        use_bonded_high=engine_config().mesh_parallel && (any(f->f isa Union{BondFeature,BondedTermsFeature},run.features) || b.static14!==nothing)
        fuse_posq_ok=_can_fuse_posq(run,b)
        heun=run.thermostat isa BrownianData && run.thermostat.midpoint
        keep=any(needs_neighbors,run.features)
        has_aux=any_aux_dof(run)
        aux_iq_ok=has_aux && _aux_can_inline_q(run)
        k_check=_plain_check_cadence(run,b,heun,keep)
        can_clear=K>=2 && _can_hidden_grid_clear(b) && _gather_sets(b) && !b.replace_pairs &&
                  engine_config().mesh_parallel && !heun && !keep
        CC_G=NL.ConditionalCUDA
        mc_defer_ok=has_mc && mts_M==1 && use_fused && _mc_oop_can_defer_scatter_batch(run,b)
        prev_scatter=fuse_entry ? entry_scatter : 0
        prev_mc_defer=false
        pending_clear=CC_G.CUgraphNode[]
        for (step_i,kind) in enumerate(kinds)
            is_mc=_is_mc_batch_kind(kind)
            is_vir=_is_virial_batch_kind(kind)
            is_ev=_is_event_batch_kind(kind)
            prev_mc=step_i>1 && _is_mc_batch_kind(kinds[step_i-1])
            fuse_in=use_fused && (step_i>1 || fuse_entry) && !prev_mc
            do_mc_defer_in=prev_mc_defer
            skip_drift_in=fuse_in || do_mc_defer_in
            scatter_in=fuse_in ? prev_scatter : 0
            fast,known=_batch_kind_schedule(kind)
            pack_in=skip_drift_in && fuse_posq_ok && !is_ev && known!==:build
            prune_no_build=(known===:prune) && skip_drift_in && !is_ev && !is_mc && !is_vir
            skip_check_step=(k_check>1) && (kind===:plain) && !is_mc && !is_vir && !is_ev &&
                            (step_i>1) && (step_i<K) && ((step_i-1)%k_check!=0)
            no_build_step=fast || prune_no_build || skip_check_step
            aux_iq_step=aux_iq_ok && no_build_step && !is_ev && !is_mc && !is_vir && !heun && !keep && !do_mc_defer_in
            if do_mc_defer_in
                in_deps=deps
                naux=has_aux ? NL._capture_into!(graph,() -> features_aux_drift!(run,run.dt),in_deps;streams) : CC_G.CUgraphNode[]
                if use_vv
                    if cc!==nothing
                        ns=NL._capture_into!(graph,() -> enqueue_cc_vv_step!(run,cc;do_b2=false,pack_posq=pack_in,scatter=1),in_deps;high=true,streams)
                        nw=NL._capture_into!(graph,() -> enqueue_rw_drift!(run;bath=true,solute=false,pack_posq=pack_in,scatter=1),in_deps;streams)
                        deps=NL._merge_nodes(ns,nw,naux)
                    else
                        np=NL._capture_into!(graph,() -> enqueue_rw_drift!(run;bath=true,solute=true,pack_posq=pack_in,scatter=1),in_deps;streams)
                        deps=NL._merge_nodes(np,naux)
                    end
                elseif has_rw && cc!==nothing
                    ns=NL._capture_into!(graph,() -> enqueue_cc_baoab_fused_step!(run,cc;do_b2=false,pack_posq=pack_in,scatter=1),in_deps;high=true,streams)
                    nw=NL._capture_into!(graph,() -> enqueue_rw_drift!(run;solute=false,pack_posq=pack_in,scatter=1),in_deps;streams)
                    deps=NL._merge_nodes(ns,nw,naux)
                elseif has_rw
                    np=NL._capture_into!(graph,() -> enqueue_rw_drift!(run;solute=true,pack_posq=pack_in,scatter=1),in_deps;streams)
                    deps=NL._merge_nodes(np,naux)
                else
                    np=NL._capture_into!(graph,() -> enqueue_cc_baoab_fused_step!(run,cc;do_b2=false,pack_posq=pack_in,scatter=1),in_deps;streams)
                    deps=NL._merge_nodes(np,naux)
                end
            elseif fuse_in
                in_deps=deps
                aux_fn=aux_iq_step ? (() -> features_aux_fused_step_reduce!(run,run.dt;inline_q=true)) :
                                     (() -> features_aux_fused_step!(run,run.dt))
                naux=has_aux ? NL._capture_into!(graph,aux_fn,in_deps;streams) : CC_G.CUgraphNode[]
                if use_mega
                    mfn=use_vv ? (() -> enqueue_mega_vv_fused_step!(run,cc;pack_posq=pack_in,scatter=scatter_in)) :
                                 (() -> enqueue_mega_baoab_fused_step!(run,cc;pack_posq=pack_in,scatter=scatter_in))
                    nm=NL._capture_into!(graph,mfn,in_deps;streams)
                    deps=NL._merge_nodes(nm,naux)
                elseif use_vv
                    if cc!==nothing
                        ns=NL._capture_into!(graph,() -> enqueue_cc_vv_step!(run,cc;do_b2=true,pack_posq=pack_in,scatter=scatter_in),in_deps;high=true,streams)
                        nw=NL._capture_into!(graph,() -> enqueue_rw_vv_fused_step!(run;solute=false,pack_posq=pack_in,scatter=scatter_in),in_deps;streams)
                        deps=NL._merge_nodes(ns,nw,naux)
                    else
                        np=NL._capture_into!(graph,() -> enqueue_rw_vv_fused_step!(run;solute=true,pack_posq=pack_in,scatter=scatter_in),in_deps;streams)
                        deps=NL._merge_nodes(np,naux)
                    end
                elseif has_rw && cc!==nothing
                    # Submit tiny high-priority solute/CC kernel before larger water kernel
                    ns=NL._capture_into!(graph,() -> enqueue_cc_baoab_fused_step!(run,cc;pack_posq=pack_in,scatter=scatter_in),in_deps;high=true,streams)
                    nw=NL._capture_into!(graph,() -> enqueue_rw_baoab_fused_step!(run;solute=false,pack_posq=pack_in,scatter=scatter_in),in_deps;streams)
                    deps=NL._merge_nodes(ns,nw,naux)
                elseif has_rw
                    np=NL._capture_into!(graph,() -> enqueue_rw_baoab_fused_step!(run;solute=true,pack_posq=pack_in,scatter=scatter_in),in_deps;streams)
                    deps=NL._merge_nodes(np,naux)
                elseif cc!==nothing
                    np=NL._capture_into!(graph,() -> enqueue_cc_baoab_fused_step!(run,cc;pack_posq=pack_in,scatter=scatter_in),in_deps;streams)
                    deps=NL._merge_nodes(np,naux)
                else
                    np=NL._capture_into!(graph,() -> enqueue_dry_baoab_fused_step!(run;pack_posq=pack_in,scatter=scatter_in),in_deps;streams)
                    deps=NL._merge_nodes(np,naux)
                end
                if aux_iq_step
                    deps=NL._capture_into!(graph,() -> features_aux_fused_step_apply!(run,run.dt;inline_q=true),deps;streams)
                end
            end
            is_outer=(mts_M==1) || (step_i%mts_M==0)
            respa_role=if mts_M==1
                :none
            elseif step_i==1 || (prev_mc && !is_outer)
                :first
            elseif !is_outer
                :mid
            elseif step_i<K && !is_mc
                :internal_outer
            else
                :last
            end
            defer=use_fused && (step_i<K || (defer_exit && mts_M==1 && !is_vir && !is_ev)) && !is_mc
            step_does_mesh=_has_mesh(b) && (is_outer || is_vir || is_mc)
            sc_cur=use_fused ? _step_scatter_fuse_mode(run,b;skip_mesh=!step_does_mesh,no_build=no_build_step) : 0
            skip_sc_out=defer && sc_cur!=0 && !is_vir && respa_role!==:last && !(is_outer && b.has_outer_ext)
            precleared=step_does_mesh && !isempty(pending_clear)
            has_next_mesh=_has_mesh(b) && ((mts_M==1) ? (step_i<K) : ((step_i+mts_M<=K) ||
                (step_i<K && any(j -> _is_virial_batch_kind(kinds[j]) || _is_mc_batch_kind(kinds[j]),(step_i+1):K))))
            emit_clear=can_clear && step_does_mesh && has_next_mesh && !is_mc
            if is_mc
                deps=_append_mc_energy_step!(graph,deps,run,b;resume=0,fast,known,high,
                    skip_drift=skip_drift_in,skip_pack=pack_in,streams,
                    mesh_clear_deps=pending_clear,precleared,respa_role)
                pending_clear=CC_G.CUgraphNode[]
                mc_defer_out=mc_defer_ok && (step_i<K) && !_is_mc_batch_kind(kinds[step_i+1])
                deps=_append_mc_fast_body!(graph,deps,run,b.barostat::DeviceMonteCarloBarostat;high,streams,defer_scatter=mc_defer_out)
                prev_mc_defer=mc_defer_out
            elseif is_vir
                prev_mc_defer=false
                if vtr_ok
                    deps,pending_clear=_append_cluster_step!(graph,deps,run,b;energy=false,resume=0,event=false,virial=true,fast,high,known,
                        skip_drift=skip_drift_in,defer_kick=defer,skip_pack=pack_in,streams,
                        mesh_clear_deps=pending_clear,precleared,emit_next_clear=emit_clear,return_clear=true,respa_role)
                else
                    deps,pending_clear=_append_crescale_virial_step!(graph,deps,run,b;fast,known,high,
                        skip_drift=skip_drift_in,defer_kick=defer,skip_pack=pack_in,streams,
                        mesh_clear_deps=pending_clear,precleared,emit_next_clear=emit_clear,return_clear=true,respa_role)
                end
            elseif is_ev
                prev_mc_defer=false
                deps,pending_clear=_append_cluster_step!(graph,deps,run,b;energy=false,resume=0,event=true,virial=false,fast,high,known,
                    skip_drift=skip_drift_in,defer_kick=defer,skip_pack=false,skip_scatter=skip_sc_out,streams,
                    mesh_clear_deps=pending_clear,precleared,emit_next_clear=emit_clear,return_clear=true,respa_role)
            else
                prev_mc_defer=false
                (kind===:fast || kind===:prune || kind===:build || kind===:plain) ||
                    throw(ArgumentError("Unknown cluster batch step kind: $kind"))
                if step_does_mesh
                    deps,pending_clear=_append_cluster_step!(graph,deps,run,b;energy=false,resume=0,event=false,virial=false,fast,high,known,
                        skip_drift=skip_drift_in,defer_kick=defer,skip_pack=pack_in,skip_scatter=skip_sc_out,streams,
                        mesh_clear_deps=pending_clear,precleared,emit_next_clear=emit_clear,return_clear=true,respa_role,
                        prune_no_build,skip_check=skip_check_step,aux_inline_q=aux_iq_step)
                else
                    deps=_append_cluster_step!(graph,deps,run,b;energy=false,resume=0,event=false,virial=false,fast,high,known,
                        skip_drift=skip_drift_in,defer_kick=defer,skip_pack=pack_in,skip_scatter=skip_sc_out,streams,
                        mesh_clear_deps=CC_G.CUgraphNode[],precleared=false,emit_next_clear=false,return_clear=false,respa_role,
                        prune_no_build,skip_check=skip_check_step,aux_inline_q=aux_iq_step)
                end
            end
            prev_scatter=skip_sc_out ? sc_cur : 0
        end
        exit_scatter=(defer_exit && use_fused && mts_M==1) ? prev_scatter : 0
    else
        for kind in kinds
            kind===:plain || throw(ArgumentError("ELL batch graphs support only :plain steps; got $kind"))
            deps=_append_ell_step!(graph,deps,run;streams)
        end
    end
    exec=CUDA.instantiate(graph,(run.cluster!==nothing && (high || use_cc_high || use_infl_high || use_bonded_high)) ? GRAPH_FLAGS() : 0)
    isdefined(CUDA,:upload) && hasmethod(CUDA.upload,Tuple{typeof(exec)}) && CUDA.upload(exec)
    return exec,exit_scatter
end

capture_batch_steps(run::Run,kinds::AbstractVector{Symbol};high::Bool=engine_config().mesh_priority,
                    warm::Bool=true,fuse_entry::Bool=false,entry_scatter::Int=0,defer_exit::Bool=false)=
    _capture_batch_steps_kp(run,kinds;high,warm,fuse_entry,entry_scatter,defer_exit)[1]

"""Regular and observable step graphs of `run` (split steps for host-force runs)."""
function capture_graphs(run;warm::Bool=true,high::Bool=engine_config().mesh_priority)
    _host_forces(run) && return capture_split_steps(run)
    if run.cluster!==nothing
        # The eager energy evaluation that compiles the sampled kernels may rebuild and
        # grow the cluster list; it runs before either graph captures list storage.
        warm && enqueue_force!(run;energy=true)
        role=_respa_active(run.cluster) ? :last : :none
        return capture_step(run;conditional=true,warm=false,high,respa_role=role),
               capture_step(run;conditional=true,energy=true,warm=false,high,respa_role=role)
    end
    return capture_step(run;conditional=true),capture_step(run;conditional=true,energy=true)
end
