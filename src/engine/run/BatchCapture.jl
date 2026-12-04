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
            geom=ws.geom),pairs;streams=st)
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

"""Capture a single CUDA graph executing `length(kinds)` consecutive steps without host
intervention (`kinds` entries in plain `(:fast, :prune, :build, :plain)`, MC
`(:mc_fast, :mc_prune, :mc_build, :mc_step)` with inline MC trial, C-rescale virial
`(:virial_fast, :virial_prune, :virial_build, :virial)`, and C-rescale event
`(:event_fast, :event_prune, :event_build, :event)` for cluster runs, or `:plain` for ELL runs).
Every step's nodes and conditional handles live directly on the root `CuGraph`."""
function capture_batch_steps(run::Run,kinds::AbstractVector{Symbol};high::Bool=engine_config().mesh_priority,warm::Bool=true)
    _host_forces(run) && throw(ArgumentError("Host-force runs cannot use batched CUDA graphs"))
    isempty(kinds) && throw(ArgumentError("Batch must contain at least one step"))
    compile_integration!(run)
    @cuda launch=false NL._device_neighbor_advance_kernel!(run.neighbors.state)
    mts_M=(run.cluster!==nothing && _respa_active(run.cluster)) ? run.cluster.mts_interval : 1
    mts_M>1 && (length(kinds)%mts_M==0 ||
        throw(ArgumentError("RESPA batch length $(length(kinds)) must be a multiple of mts_mesh_interval $(mts_M)")))
    can_fuse_pre=run.cluster!==nothing && length(kinds)>=2 &&
                 (_baoab_interstep_fusable(run) || _vv_interstep_fusable(run))
    scatter_mode_pre=can_fuse_pre ? _cluster_scatter_fuse_mode(run,run.cluster) : 0
    _compile_batch_fused!(run,scatter_mode_pre)
    if can_fuse_pre && scatter_mode_pre==1 && !_has_mesh(run.cluster)
        _enqueue_respa_zero3!(run.neighbors,run.f;launch=false,guarded=true)
    end
    if mts_M>1
        _compile_respa_kernels!(run,run.cluster)
        if can_fuse_pre
            sm_in=_cluster_scatter_fuse_mode(run,run.cluster;skip_mesh=true)
            sm_in!=scatter_mode_pre && sm_in!=0 && _compile_batch_fused!(run,sm_in)
        end
    end
    has_mc=any(_is_mc_batch_kind,kinds)
    has_virial=any(_is_virial_batch_kind,kinds)
    has_event=any(_is_event_batch_kind,kinds)
    if run.cluster!==nothing
        b=run.cluster
        if has_mc
            _compile_mc_step!(run;warm)
            _compile_mc_fast!(run,b.barostat::DeviceMonteCarloBarostat)
        end
        if has_virial
            if virial_trace_ok(run)
                enqueue_virial_trace_sample!(run,b;launch=false)
                if warm
                    CP.enqueue_pairs!(b.eng,false,Val(false);trace=true)
                    fill!(b.eng.vtrace,0.0)
                end
            else
                _compile_crescale_virial!(run;warm)
            end
        end
        has_event && enqueue_crescale!(run,b;launch=false)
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
    if run.cluster!==nothing
        b=run.cluster
        vtr_ok=has_virial && virial_trace_ok(run)
        K=length(kinds)
        use_baoab=K>=2 && _baoab_interstep_fusable(run)
        use_vv=!use_baoab && K>=2 && _vv_interstep_fusable(run)
        use_fused=use_baoab || use_vv
        has_rw=use_fused && rw_fast_path(run)
        cc=(use_baoab || use_vv) ? _cc_feature(run) : nothing
        use_cc_high=has_rw && cc!==nothing
        use_infl_high=has_event && _has_mesh(b) && b.barostat isa DeviceCRescale && engine_config().mesh_parallel
        fuse_posq_ok=_can_fuse_posq(run,b)
        scatter_mode=use_fused ? _cluster_scatter_fuse_mode(run,b) : 0
        scatter_mode_inner=(use_fused && mts_M>1) ? _cluster_scatter_fuse_mode(run,b;skip_mesh=true) : scatter_mode
        heun=run.thermostat isa BrownianData && run.thermostat.midpoint
        keep=any(needs_neighbors,run.features)
        can_clear=K>=2 && _can_hidden_grid_clear(b) && _gather_sets(b) && engine_config().mesh_parallel && !heun && !keep
        CC_G=NL.ConditionalCUDA
        prev_scatter=0
        pending_clear=CC_G.CUgraphNode[]
        for (step_i,kind) in enumerate(kinds)
            is_mc=_is_mc_batch_kind(kind)
            is_vir=_is_virial_batch_kind(kind)
            is_ev=_is_event_batch_kind(kind)
            prev_mc=step_i>1 && _is_mc_batch_kind(kinds[step_i-1])
            fuse_in=use_fused && step_i>1 && !prev_mc
            scatter_in=fuse_in ? prev_scatter : 0
            fast,known=_batch_kind_schedule(kind)
            pack_in=fuse_in && fuse_posq_ok && !is_ev && known!==:build
            prune_no_build=(known===:prune) && fuse_in && !is_ev && !is_mc && !is_vir
            if fuse_in
                if use_vv
                    if cc!==nothing
                        ns=NL._capture_into!(graph,() -> enqueue_cc_vv_step!(run,cc;do_b2=true,pack_posq=pack_in,scatter=scatter_in),deps;high=true,streams)
                        nw=NL._capture_into!(graph,() -> enqueue_rw_vv_fused_step!(run;solute=false,pack_posq=pack_in,scatter=scatter_in),deps;streams)
                        deps=NL._merge_nodes(ns,nw)
                    else
                        deps=NL._capture_into!(graph,() -> enqueue_rw_vv_fused_step!(run;solute=true,pack_posq=pack_in,scatter=scatter_in),deps;streams)
                    end
                elseif has_rw && cc!==nothing
                    # Submit tiny high-priority solute/CC kernel before larger water kernel
                    ns=NL._capture_into!(graph,() -> enqueue_cc_baoab_fused_step!(run,cc;pack_posq=pack_in,scatter=scatter_in),deps;high=true,streams)
                    nw=NL._capture_into!(graph,() -> enqueue_rw_baoab_fused_step!(run;solute=false,pack_posq=pack_in,scatter=scatter_in),deps;streams)
                    deps=NL._merge_nodes(ns,nw)
                elseif has_rw
                    deps=NL._capture_into!(graph,() -> enqueue_rw_baoab_fused_step!(run;solute=true,pack_posq=pack_in,scatter=scatter_in),deps;streams)
                elseif cc!==nothing
                    deps=NL._capture_into!(graph,() -> enqueue_cc_baoab_fused_step!(run,cc;pack_posq=pack_in,scatter=scatter_in),deps;streams)
                else
                    deps=NL._capture_into!(graph,() -> enqueue_dry_baoab_fused_step!(run;pack_posq=pack_in,scatter=scatter_in),deps;streams)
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
            defer=use_fused && step_i<K && !is_mc
            sc_cur=is_outer ? scatter_mode : scatter_mode_inner
            skip_sc_out=defer && sc_cur!=0 && !is_vir && !is_ev && respa_role!==:last
            step_does_mesh=is_outer || is_vir || is_mc
            precleared=step_does_mesh && !isempty(pending_clear)
            has_next_mesh=(mts_M==1) ? (step_i<K) : ((step_i+mts_M<=K) ||
                (step_i<K && any(j -> _is_virial_batch_kind(kinds[j]) || _is_mc_batch_kind(kinds[j]),(step_i+1):K)))
            emit_clear=can_clear && step_does_mesh && has_next_mesh && !is_mc
            if is_mc
                deps=_append_mc_energy_step!(graph,deps,run,b;resume=0,fast,known,high,
                    skip_drift=fuse_in,skip_pack=pack_in,streams,
                    mesh_clear_deps=pending_clear,precleared,respa_role)
                pending_clear=CC_G.CUgraphNode[]
                deps=_append_mc_fast_body!(graph,deps,run,b.barostat::DeviceMonteCarloBarostat;high,streams)
            elseif is_vir
                if vtr_ok
                    deps,pending_clear=_append_cluster_step!(graph,deps,run,b;energy=false,resume=0,event=false,virial=true,fast,high,known,
                        skip_drift=fuse_in,defer_kick=defer,skip_pack=pack_in,streams,
                        mesh_clear_deps=pending_clear,precleared,emit_next_clear=emit_clear,return_clear=true,respa_role)
                else
                    deps,pending_clear=_append_crescale_virial_step!(graph,deps,run,b;fast,known,high,
                        skip_drift=fuse_in,defer_kick=defer,skip_pack=pack_in,streams,
                        mesh_clear_deps=pending_clear,precleared,emit_next_clear=emit_clear,return_clear=true,respa_role)
                end
            elseif is_ev
                deps,pending_clear=_append_cluster_step!(graph,deps,run,b;energy=false,resume=0,event=true,virial=false,fast,high,known,
                    skip_drift=fuse_in,defer_kick=defer,skip_pack=false,streams,
                    mesh_clear_deps=pending_clear,precleared,emit_next_clear=emit_clear,return_clear=true,respa_role)
            else
                (kind===:fast || kind===:prune || kind===:build || kind===:plain) ||
                    throw(ArgumentError("Unknown cluster batch step kind: $kind"))
                if step_does_mesh
                    deps,pending_clear=_append_cluster_step!(graph,deps,run,b;energy=false,resume=0,event=false,virial=false,fast,high,known,
                        skip_drift=fuse_in,defer_kick=defer,skip_pack=pack_in,skip_scatter=skip_sc_out,streams,
                        mesh_clear_deps=pending_clear,precleared,emit_next_clear=emit_clear,return_clear=true,respa_role,
                        prune_no_build)
                else
                    deps=_append_cluster_step!(graph,deps,run,b;energy=false,resume=0,event=false,virial=false,fast,high,known,
                        skip_drift=fuse_in,defer_kick=defer,skip_pack=pack_in,skip_scatter=skip_sc_out,streams,
                        mesh_clear_deps=CC_G.CUgraphNode[],precleared=false,emit_next_clear=false,return_clear=false,respa_role,
                        prune_no_build)
                end
            end
            prev_scatter=skip_sc_out ? sc_cur : 0
        end
    else
        for kind in kinds
            kind===:plain || throw(ArgumentError("ELL batch graphs support only :plain steps; got $kind"))
            deps=_append_ell_step!(graph,deps,run;streams)
        end
    end
    exec=CUDA.instantiate(graph,(run.cluster!==nothing && (high || use_cc_high || use_infl_high)) ? GRAPH_FLAGS() : 0)
    isdefined(CUDA,:upload) && hasmethod(CUDA.upload,Tuple{typeof(exec)}) && CUDA.upload(exec)
    return exec
end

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
