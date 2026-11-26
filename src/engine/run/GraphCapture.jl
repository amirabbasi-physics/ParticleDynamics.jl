# Included in ParticleDynamics.DeviceEngine. Single-step & split-step CUDA graph
# capture (`capture_step`, `capture_event_graph`, `capture_split_steps`,
# `cluster_step_graph`) and the unified cluster-step DAG builder shared by
# standard cluster steps, MC energy steps, and C-rescale virial steps.

"""Capture one whole fixed-cell uniform-LJ NVE step, without moving particles.

The constructor warmed the list/force kernels. Compile the two integration
kernels and counter without launching them before entering capture. Force
buffers never swap, so odd/even graph replay uses the same physical state.
Retain `run` while using the graph; do not mutate its arrays externally.
With `energy=true`, the force stage writes per-particle potential/virial and
the completed step reduces global U/W and time-centered kinetic/thermodynamic
observables into persistent Float64 buffers (see `OBS_CONVENTION`).
Build separate regular and observable graphs, then select them at the desired
output cadence. Their device counters and physical buffers remain shared.
With `spatial_reorder=true`, sorting runs at rebuild boundaries after at least
`reorder_interval` device steps. Persistent scratch and copyback preserve
captured addresses; `run.ordering.tags` maps storage slots to original ids.
Per-particle data must be sorted with the particles (features register theirs);
bonded runs are not sorted (topology indices are storage slots).
"""
function capture_step(run::Run{T,G,L,D};conditional::Bool=true,energy::Bool=false,warm::Bool=true,
                      event::Bool=false,virial::Bool=false,fast::Bool=false,high::Bool=engine_config().mesh_priority,
                      known::Symbol=:none) where {T,G,L,D}
    _host_forces(run) && error("Runs with host forces use capture_split_steps")
    # pressure events of fused ELL runs are unfused steps (rare: every `interval` steps)
    (run.fusion===nothing || event) || return capture_fused_step(run;conditional,energy)
    ws=run.neighbors
    compile_integration!(run)
    @cuda launch=false NL._device_neighbor_advance_kernel!(ws.state)
    # Compile the observable specialization before capture. This refreshes
    # forces/observables at unchanged coordinates and does not advance a step.
    energy && warm && enqueue_force!(run;energy=true)
    energy && compile_observables!(run)
    CUDA.synchronize()
    graph=if run.cluster!==nothing
        event && enqueue_crescale!(run,run.cluster;launch=false)   # compile the event kernels before capture
        energy && enqueue_virial_sample!(run,run.cluster;launch=false)
        if virial   # compile the trace kernels (pairs, scatter) before capture
            enqueue_virial_trace_sample!(run,run.cluster;launch=false)
            CP.enqueue_pairs!(run.cluster.eng,false,Val(false);trace=true)
            fill!(run.cluster.eng.vtrace,0.0)
            CUDA.synchronize()
        end
        cluster_step_graph(run,run.cluster;energy,event,virial,fast,high,known)
    elseif conditional && !event && _ell_mesh_parallel(run)
        energy && run.barostat!==nothing && enqueue_virial_sample!(run,_baro_ctx(run);launch=false)
        CUDA.synchronize()
        ell_mesh_graph(run;energy)
    elseif conditional
        event && enqueue_crescale!(run,_baro_ctx(run);launch=false)
        energy && run.barostat!==nothing && enqueue_virial_sample!(run,_baro_ctx(run);launch=false)
        CUDA.synchronize()
        sections,suffix=step_plan(run;event)
        length(sections)==1 ? NL.device_conditional_graph(sections[1]...,suffix(energy),ws.state) :
            chained_conditional_graph(sections,suffix(energy),ws.state)
    else
        (run.thermostat isa BrownianData && run.thermostat.midpoint ||
         run.thermostat isa LangevinData && _split_baoa(run,run.thermostat)) &&
            throw(ArgumentError("Euler–Heun runs need the conditional graph"))
        NL.capture_graph() do
            enqueue_step!(run;energy)
        end
    end
    return CUDA.instantiate(graph,(run.cluster!==nothing && high) ? GRAPH_FLAGS() : 0)
end

"""Sections of one captured step: `(prefix, rebuild)` pairs, each prefix ending with
the rebuild decision, and the suffix as a function of the energy flag. Capture
builds the step's graph from it, and capacity recovery builds `resume_graph` from
it, so both always agree. Steps with several list checks (BAOAB family sampling
after A1, Euler–Heun) mark their section on the device before rebuilding. Fused
runs set their own condition in the fused prefix kernel; their plan serves
recovery only."""
function step_plan(run;event::Bool=false)
    ws=run.neighbors; th=run.thermostat
    decide=() -> decide_policy!(ws,run.r,Val(run.rebuild_policy))
    marked(k)=() -> (NL.mark_section!(ws,k); enqueue_rebuild!(run))
    suffix(energy)=() -> enqueue_finish!(run;energy)
    # an ELL pressure event: the unfused step with the event after the move
    event && return [(() -> (enqueue_drift!(run); enqueue_crescale!(run,_baro_ctx(run)); decide()),
                      () -> enqueue_rebuild!(run))],suffix
    run.fusion===nothing ||
        return [(() -> nothing,() -> enqueue_rebuild!(run))],energy -> (() -> fused_suffix!(run;energy))
    if th isa LangevinData && _split_baoa(run,th)
        # B·A, check, sample, O·A, check, sample at the start of the suffix (staged collisions)
        ba=() -> (enqueue_ba!(run,th); features_after_position!(run); decide())
        oa=() -> (features_position_sample!(run); enqueue_oa!(run,th); features_after_position!(run); decide())
        return [(ba,marked(1)),(oa,marked(2))],suffix
    elseif th isa BrownianData && th.midpoint
        # Euler–Heun: midpoint move and check, midpoint force, final move and check
        final=() -> (enqueue_force!(run;energy=false); enqueue_bd_step!(run,th); features_after_position!(run); decide())
        return [(() -> (enqueue_drift!(run); decide()),marked(1)),(final,marked(2))],suffix
    end
    if _ell_mesh_parallel(run)   # same order as ell_mesh_graph (sequential: recovery, eager steps)
        msuffix(energy)=() -> (th isa CSVRData && enqueue_csvr_half!(run,th); enqueue_finish!(run;energy))
        return [(() -> (enqueue_drift!(run;csvr=false); decide()),() -> enqueue_rebuild!(run))],msuffix
    end
    return [(() -> (enqueue_drift!(run); decide()),() -> enqueue_rebuild!(run))],suffix
end

# ELL charged steps with parallel branches (15 Oct 2026): not for pressure events (their
# box change sits between the drift and the list check) nor host-force runs.
_ell_mesh_parallel(run)=run.mesh!==nothing && run.cluster===nothing && run.fusion===nothing &&
    !_host_forces(run) && !rw_fast_path(run)

"""Step graph of an ELL charged run: after the drift, the list check and the conditional
rebuild (which may sort the storage, so every branch follows it), the CSVR half-step update
(latency-bound: one thread draws the Bussi random numbers) runs parallel to the pair force
and the mesh transform (spread, FFT, solve, inverse FFT); the gather (adds the mesh force to
the pair force) and the kick join them."""
function ell_mesh_graph(run;energy::Bool=false)
    CC_G=NL.ConditionalCUDA; ws=run.neighbors; m=run.mesh; th=run.thermostat
    graph=CUDA.CuGraph()
    handle=Ref{CC_G.CUgraphConditionalHandle}()
    CC_G.cuGraphConditionalHandleCreate(handle,graph,graph.ctx,UInt32(0),CC_G.CU_GRAPH_COND_ASSIGN_DEFAULT)
    CUDA.@cuda launch=false NL._device_set_rebuild_condition_kernel!(handle[],ws.state)
    CUDA.synchronize()
    before=NL.capture_graph() do
        enqueue_drift!(run;csvr=false); decide_policy!(ws,run.r,Val(run.rebuild_policy))
        CUDA.@cuda threads=1 blocks=1 NL._device_set_rebuild_condition_kernel!(handle[],ws.state)
    end
    first=NL._add_child_graph!(graph,before,CC_G.CUgraphNode[])
    cond,body=NL._add_conditional_graph!(graph,handle[],first)
    NL._add_child_graph!(body,NL.capture_graph(()->enqueue_rebuild!(run)),CC_G.CUgraphNode[])
    deps=CC_G.CUgraphNode[cond]
    pairs=NL._add_child_graph!(graph,NL.capture_graph(()->(features_position_sample!(run);
        _enqueue_pair_force!(run;energy))),deps)
    # the mesh follows the pair force: run concurrently, both slow down (L2 traffic of the
    # spread atomics and the pair loads; salt 10k: pair 27 → 51 µs, spread 11 → 42 µs)
    mesh=NL._add_child_graph!(graph,NL.capture_graph(()->ES.mesh_transform!(m.solver,run.r...,m.q,energy,m.order;
        geom=ws.geom)),CC_G.CUgraphNode[pairs])
    joins=CC_G.CUgraphNode[mesh]
    th isa CSVRData && push!(joins,NL._add_child_graph!(graph,NL.capture_graph(()->enqueue_csvr_half!(run,th)),deps))
    NL._add_child_graph!(graph,NL.capture_graph(()->(ES.mesh_gather!(m.solver,run.r...,m.q,run.f...,run.energy,
        m.Vglobal,energy,m.order;geom=ws.geom); features_after_force!(run;energy); _finish_after_force!(run;energy))),joins)
    return graph
end

"""Graph that redoes the rebuild of section `k` (requested again on the device after
a capacity overflow) and runs the remaining sections and `suffix` (`nothing`: none)."""
resume_graph(run,sections,k::Integer,suffix)=CUDA.instantiate(chained_conditional_graph(
    [(() -> nothing,sections[k][2]),sections[k+1:end]...],suffix,run.neighbors.state))

_rw_cc_parallel(run,event::Bool,resume::Integer)=rw_fast_path(run) &&
    _cc_feature(run)!==nothing && resume==0 && !any(needs_neighbors,run.features) &&
    !(run.thermostat isa BrownianData && run.thermostat.midpoint) && !(run.thermostat isa CSVRData)

# Shared 2-section front-end (build + prune) for specialized barostat cluster steps
# (MC energy step & C-rescale virial step), deduplicating section setup around `StepCaptureOpts`.
function _cluster_simple_sections(run,b::ClusterBackend;resume::Integer=0,fast::Bool=false,
                                  known::Symbol=:none,skip_drift::Bool=false,skip_pack::Bool=false,
                                  allow_self_pack::Bool=false,sidebath::Bool=false,
                                  opts::StepCaptureOpts=DEFAULT_CAPTURE_OPTS,label::String="cluster step")
    eng=b.eng; L=eng.list; ws=run.neighbors; r=run.r
    hs=host_scheduled(run)
    (fast && !(hs && resume==0)) && throw(ArgumentError("fast $label needs host-scheduled non-resume step"))
    known in (:none,:prune,:build) || throw(ArgumentError("known must be :none, :prune or :build"))
    (known!==:none && !(hs && !fast && resume==0)) &&
        throw(ArgumentError("known-schedule $label needs host-scheduled non-fast step"))
    self_pack=allow_self_pack && !skip_drift && !skip_pack && rw_fast_path(run) && _can_fuse_posq(run,b) &&
              _cc_feature(run)===nothing && resume==0 && known!==:build
    do_skip_pack=skip_pack || self_pack
    hstep=hs ? (ws.state,NL.DN_STEP) : nothing
    decide=() -> CP.enqueue_decide!(eng,r...;step=hstep)
    fused_disp=(rw_fast_path(run) && (_cc_feature(run)===nothing || L.nstlist>0 || skip_drift)) ||
               (skip_drift && _dry_cluster_baoab_ok(run))
    d0=fused_disp ? () -> CP.enqueue_decide_only!(eng;step=hstep) : decide
    dstep=fast ? (() -> nothing) : d0
    build1=() -> begin
        NL.mark_section!(ws,1)
        CP.enqueue_build!(eng,r...)
        CP._pack_static!(eng,b.q,b.typ)
        do_skip_pack && CP._pack_coords!(eng,r...,b.q)
        _validate_static_14!(b)
        @cuda threads=1 blocks=1 _cluster_error_kernel!(ws.state,L.counts)
        features_after_rebuild!(run)
    end
    pack1=() -> begin
        features_position_sample!(run)
        do_skip_pack || CP._pack_coords!(eng,r...,b.q)
    end
    prune1=() -> CP.enqueue_prune!(eng,r...)
    prefix1=resume==1 ? decide : (() -> (enqueue_drift!(run;csvr=!sidebath,pack_posq=self_pack,opts); dstep()))
    sections=Any[
        (prefix1,known===:build ? nothing : L.counts,CP.CL_BUILD,fast ? nothing : build1),
        (pack1,known===:none ? L.counts : nothing,CP.CL_PRUNE,fast ? nothing : prune1),
    ]
    return sections,do_skip_pack
end

function _set_dual_flag_condition_kernel!(h1::UInt64,h2::UInt64,flags,idx::Int32)
    v=UInt32((@inbounds flags[idx])!=zero(eltype(flags)))
    ccall("extern cudaGraphSetConditional",llvmcall,Cvoid,(UInt64,UInt32),h1,v)
    ccall("extern cudaGraphSetConditional",llvmcall,Cvoid,(UInt64,UInt32),h2,v)
    return nothing
end

function _add_conditional_graph_deps!(parent::CUDA.CuGraph,handle,deps::Vector{NL.ConditionalCUDA.CUgraphNode})
    CC_G=NL.ConditionalCUDA
    params=Ref(CC_G.CUgraphNodeParams(ntuple(_->UInt8(0),256)))
    node=Ref{CC_G.CUgraphNode}()
    GC.@preserve params parent deps begin
        p=Base.unsafe_convert(Ptr{CC_G.CUgraphNodeParams},params)
        p.type=CC_G.CU_GRAPH_NODE_TYPE_CONDITIONAL
        p.conditional=CC_G.CUDA_CONDITIONAL_NODE_PARAMS(handle,CC_G.CU_GRAPH_COND_TYPE_IF,
            UInt32(1),C_NULL,Base.unsafe_convert(CC_G.CUcontext,parent.ctx))
        CC_G.cuGraphAddNode_v2(node,parent,deps,C_NULL,length(deps),params)
        body=unsafe_load(params[].conditional.phGraph_out)
        return node[],body
    end
end

# Unified cluster-step CUDA Graph DAG appender shared by `_append_cluster_step!`,
# `_append_mc_energy_step!`, and `_append_crescale_virial_step!`.
# Emits conditional build/prune nodes, concurrent WaterFastPath || (Solute+CC) drift/kick
# branches, parallel mesh/side-bath/post-build-exception/hoisted-kcopy branches, and deferred
# inter-step kick advancement.
function _append_cluster_step_dag!(graph::CUDA.CuGraph,deps,run,sections,suffix,parallel,join,
                                   after::Int,side,exc_post;high::Bool,resume::Integer,
                                   event::Bool,fast::Bool,par_cc::Bool,cc,skip_drift::Bool,
                                   defer_kick::Bool,do_skip_pack::Bool,kick_energy::Bool,
                                   early_mesh_ok::Bool,heun::Bool=false,keep::Bool=false,
                                   kcopy_fn=nothing,kcopy_cond::Bool=false)
    CC_G=NL.ConditionalCUDA
    if parallel!==nothing && !engine_config().mesh_parallel
        mesh=parallel; pairs=suffix
        suffix=() -> (mesh(); pairs())
        parallel=nothing
    end
    cur=CC_G.CUgraphNode[deps...]
    firsts=Vector{Vector{CC_G.CUgraphNode}}()
    build_done=CC_G.CUgraphNode[]
    drift_done=CC_G.CUgraphNode[]
    kcopy_handle=nothing

    for (si,(prefix,flags,idx,body)) in enumerate(sections)
        empty_p1=!event && fast && body===nothing && si==1 && resume==0
        empty_p2=do_skip_pack && !heun && !keep && si==2 && resume==0
        if par_cc && !skip_drift && si==1 && resume==0
            nw=NL._add_child_graph!(graph,NL.capture_graph(() -> enqueue_rw_drift!(run;solute=false)),cur)
            ns=NL._add_child_graph!(graph,NL.capture_graph(() -> (enqueue_rw_solute_drift!(run); after_position!(run,cc))),cur)
            cur=CC_G.CUgraphNode[nw,ns]
            drift_done=cur
            if empty_p1
                push!(firsts,cur)
                si==after && (build_done=cur)
                continue
            end
        elseif skip_drift && si==1 && resume==0
            drift_done=cur
            if empty_p1
                push!(firsts,cur)
                si==after && (build_done=cur)
                continue
            end
        end
        if empty_p2 && body===nothing
            push!(firsts,cur)
            si==after && (build_done=cur)
            continue
        end
        if body===nothing
            first=NL._add_child_graph!(graph,NL.capture_graph(prefix),cur)
            push!(firsts,CC_G.CUgraphNode[first]); cur=CC_G.CUgraphNode[first]
            si==after && (build_done=cur)
            continue
        end
        if flags===nothing
            if empty_p2
                push!(firsts,cur)
                cur=CC_G.CUgraphNode[NL._add_child_graph!(graph,NL.capture_graph(body),cur)]
            else
                first=NL._add_child_graph!(graph,NL.capture_graph(prefix),cur)
                push!(firsts,CC_G.CUgraphNode[first])
                cur=CC_G.CUgraphNode[NL._add_child_graph!(graph,NL.capture_graph(body),CC_G.CUgraphNode[first])]
            end
            si==after && (build_done=cur)
            continue
        end
        handle=Ref{CC_G.CUgraphConditionalHandle}()
        CC_G.cuGraphConditionalHandleCreate(handle,graph,graph.ctx,UInt32(0),CC_G.CU_GRAPH_COND_ASSIGN_DEFAULT)
        use_dual=si==after && kcopy_fn!==nothing && kcopy_cond && parallel!==nothing
        if use_dual
            kh=Ref{CC_G.CUgraphConditionalHandle}()
            CC_G.cuGraphConditionalHandleCreate(kh,graph,graph.ctx,UInt32(0),CC_G.CU_GRAPH_COND_ASSIGN_DEFAULT)
            CUDA.@cuda launch=false _set_dual_flag_condition_kernel!(handle[],kh[],flags,Int32(idx))
            CUDA.synchronize()
            before=NL.capture_graph() do
                prefix()
                CUDA.@cuda threads=1 blocks=1 _set_dual_flag_condition_kernel!(handle[],kh[],flags,Int32(idx))
            end
            kcopy_handle=kh[]
        else
            CUDA.@cuda launch=false NL._device_set_flag_condition_kernel!(handle[],flags,Int32(idx))
            CUDA.synchronize()
            before=NL.capture_graph() do
                prefix()
                CUDA.@cuda threads=1 blocks=1 NL._device_set_flag_condition_kernel!(handle[],flags,Int32(idx))
            end
        end
        first=NL._add_child_graph!(graph,before,cur)
        push!(firsts,CC_G.CUgraphNode[first])
        conditional,bgraph=NL._add_conditional_graph!(graph,handle[],first)
        NL._add_child_graph!(bgraph,NL.capture_graph(body),CC_G.CUgraphNode[])
        cur=CC_G.CUgraphNode[conditional]
        si==after && (build_done=cur)
    end

    suffix===nothing || (cur=CC_G.CUgraphNode[NL._add_child_graph!(graph,NL.capture_graph(suffix),cur)])
    pnode_saved=nothing
    if parallel!==nothing
        early_mesh=early_mesh_ok && !isempty(drift_done)
        pdeps=early_mesh ? drift_done : (after>0 ? firsts[after] : CC_G.CUgraphNode[deps...])
        pnode=NL._add_child_graph!(graph,NL.capture_graph(parallel;high),pdeps)
        pnode_saved=pnode
        if exc_post!==nothing
            edeps=CC_G.CUgraphNode[pnode,build_done...]
            push!(cur,NL._add_child_graph!(graph,NL.capture_graph(exc_post;high),edeps))
        else
            push!(cur,pnode)
        end
        if kcopy_fn!==nothing
            kdeps=CC_G.CUgraphNode[pnode,build_done...]
            if kcopy_handle!==nothing
                knode,kbody=_add_conditional_graph_deps!(graph,kcopy_handle,kdeps)
                NL._add_child_graph!(kbody,NL.capture_graph(kcopy_fn),CC_G.CUgraphNode[])
                push!(cur,knode)
            else
                push!(cur,NL._add_child_graph!(graph,NL.capture_graph(kcopy_fn),kdeps))
            end
        end
    end
    if side!==nothing
        sdeps=after>0 ? firsts[after] : CC_G.CUgraphNode[deps...]
        push!(cur,NL._add_child_graph!(graph,NL.capture_graph(side),sdeps))
    end
    if join!==nothing
        if defer_kick && !kick_energy
            jpre=NL._add_child_graph!(graph,NL.capture_graph(join),cur)
            # Advance DN_STEP concurrently with join so fused inter-step boundary kernel(s)
            # observe exact step = t+1 with zero race and zero extra latency.
            adv=NL._add_child_graph!(graph,NL.capture_graph(() -> NL.advance_device_neighbor_step!(run.neighbors)),cur)
            cur=CC_G.CUgraphNode[jpre,adv]
        elseif par_cc && !kick_energy
            jpre=NL._add_child_graph!(graph,NL.capture_graph(join),cur)
            kw=NL._add_child_graph!(graph,NL.capture_graph(() -> enqueue_rw_kick!(run;advance=true,solute=false,write_ekin=false)),CC_G.CUgraphNode[jpre])
            ks=NL._add_child_graph!(graph,NL.capture_graph(() -> (enqueue_rw_solute_kick!(run;write_ekin=false); after_kick!(run,cc;energy=false))),CC_G.CUgraphNode[jpre])
            cur=CC_G.CUgraphNode[kw,ks]
        else
            jnode=NL._add_child_graph!(graph,NL.capture_graph(join),cur)
            cur=CC_G.CUgraphNode[jnode]
        end
    elseif defer_kick && !kick_energy
        # Empty join (scatter fused into next step's BAOAB kernel, kcopy hoisted/skipped):
        # advance DN_STEP concurrently with pairs (and mesh when no error-latching bonded terms).
        has_err_bonded=any(f -> (f isa BondFeature && f.fene) || f isa BondedTermsFeature,run.features)
        adv_deps=if has_err_bonded
            pnode_saved!==nothing ? CC_G.CUgraphNode[pnode_saved,build_done...] : cur
        else
            !isempty(build_done) ? build_done : CC_G.CUgraphNode[deps...]
        end
        adv=NL._add_child_graph!(graph,NL.capture_graph(() -> NL.advance_device_neighbor_step!(run.neighbors)),adv_deps)
        push!(cur,adv)
    end
    return cur
end

# Append one cluster step onto an existing root `graph` starting after `deps`, returning the
# terminal dependency node(s) of the step. Supports concurrent WaterFastPath || (Solute+CC)
# and multi-step K-step batching while reusing `cluster_step_parts` directly (zero duplication).
function _append_cluster_step!(graph::CUDA.CuGraph,deps,run,b;energy::Bool=false,resume::Integer=0,
                               event::Bool=false,virial::Bool=false,fast::Bool=false,
                               high::Bool=engine_config().mesh_priority,known::Symbol=:none,
                               skip_drift::Bool=false,defer_kick::Bool=false,skip_pack::Bool=false,
                               skip_scatter::Bool=false)
    par_cc=_rw_cc_parallel(run,event,resume)
    cc=par_cc ? _cc_feature(run) : nothing
    opts=StepCaptureOpts(energy,par_cc || skip_drift,(defer_kick || par_cc) && !energy)
    heun=run.thermostat isa BrownianData && run.thermostat.midpoint
    keep=any(needs_neighbors,run.features)
    early=_has_mesh(b) && _gather_sets(b)
    hoist_kcopy=_has_mesh(b) && !fast && early && !heun && !keep && resume==0 && engine_config().mesh_parallel
    sections,suffix,parallel,join,after,side,exc_post=cluster_step_parts(run,b;energy,resume,event,virial,fast,known,
        allow_exc_post=true,skip_pack,skip_drift,skip_scatter,hoist_kcopy,opts)
    self_pack=!skip_drift && !skip_pack && rw_fast_path(run) && _can_fuse_posq(run,b) && _cc_feature(run)===nothing && !event && !heun && !keep && resume==0 && known!==:build
    do_skip_pack=skip_pack || self_pack
    kcopy_fn=hoist_kcopy ? (() -> _kcopy_mesh_order_perm!(b,true)) : nothing
    return _append_cluster_step_dag!(graph,deps,run,sections,suffix,parallel,join,after,side,exc_post;
        high,resume,event,fast,par_cc,cc,skip_drift,defer_kick,do_skip_pack,
        kick_energy=energy,early_mesh_ok=!event && !heun && !keep && resume==0,heun,keep,
        kcopy_fn,kcopy_cond=known!==:build)
end

function cluster_step_graph(run,b;energy::Bool=false,resume::Integer=0,event::Bool=false,virial::Bool=false,
                            fast::Bool=false,high::Bool=engine_config().mesh_priority,known::Symbol=:none)
    graph=CUDA.CuGraph()
    _append_cluster_step!(graph,NL.ConditionalCUDA.CUgraphNode[],run,b;energy,resume,event,virial,fast,high,known)
    return graph
end

"""Graph of a step with a device pressure event: the event after the move; no energies
(the virial it reads comes from the step before)."""
capture_event_graph(run;high::Bool=engine_config().mesh_priority)=capture_step(run;conditional=true,energy=false,warm=false,event=true,high)
"""Graph of a plain step between scheduled steps of a host-scheduled run: no list decision."""
capture_fast_graph(run;high::Bool=engine_config().mesh_priority)=capture_step(run;conditional=true,energy=false,warm=false,fast=true,high)
"""Graph of a scheduled plain step of a host-scheduled run: the pruning pass without a
conditional node (`known=:prune`; the rebuild stays conditional) or, on a build step, the rebuild and the
pruning pass without conditional nodes (`known=:build`)."""
capture_known_graph(run,known::Symbol;high::Bool=engine_config().mesh_priority)=capture_step(run;conditional=true,energy=false,warm=false,known,high)
"""Graph of the step before an event when no energies are requested: pairs in virial-trace mode."""
capture_virial_graph(run;high::Bool=engine_config().mesh_priority)=capture_step(run;conditional=true,energy=false,warm=false,virial=true,high)

"""Capture the regular and the observable split step of a host-force run. The
segments mirror `capture_step`: the drift (and, when the list is kept, its check
and conditional rebuild) and the position sample end at the force evaluation;
the last segment is the after-force hooks, the kick, the step counter and,
sampled, the observables.
Euler–Heun has two force evaluations (midpoint, final), hence three segments.
Without a feature that reads the neighbor list, no list maintenance is captured:
the list built at construction stays valid and unused."""
function capture_split_steps(run)
    ws=run.neighbors
    compile_integration!(run)
    @cuda launch=false NL._device_neighbor_advance_kernel!(ws.state)
    compile_observables!(run)
    CUDA.synchronize()
    segs,finish,check=split_plan(run)
    graph(sections,suffix)=check ? chained_conditional_graph(sections,suffix,ws.state) :
        NL.capture_graph(() -> (foreach(sec -> sec[1](),sections); suffix===nothing || suffix()))
    pre=[CUDA.instantiate(graph(sections,suffix)) for (sections,suffix) in segs]
    return SplitStep([pre...,CUDA.instantiate(NL.capture_graph(finish(false)))],false),
           SplitStep([pre...,CUDA.instantiate(NL.capture_graph(finish(true)))],true)
end

"""Segments of a split step as `(sections, suffix)` pairs (host force calls fall
between consecutive segments), the finish closure (energy flag) and whether the
list is kept. Kept lists are checked after each move, and sections are numbered
across segments for capacity recovery. Without a list reader no list maintenance
is captured: the list built at construction stays valid and unused. After-force
hooks (the freeze tether, a user restraint on top of the host forces) open the
segment that follows each host force call."""
function split_plan(run)
    ws=run.neighbors; th=run.thermostat; check=_list_needed(run)
    decide=() -> decide_policy!(ws,run.r,Val(run.rebuild_policy))
    marked(k)=() -> (NL.mark_section!(ws,k); enqueue_rebuild!(run))
    sample=() -> features_position_sample!(run)
    sec(move,k)=check ? (() -> (move(); decide()),marked(k)) : (move,nothing)
    segs=if th isa BrownianData && th.midpoint
        # midpoint move | f(x_m) on the host | tether, final move | f(x) on the host
        [([sec(() -> enqueue_drift!(run),1)],nothing),
         ([sec(() -> (features_after_force!(run;energy=false); enqueue_bd_step!(run,th);
             features_after_position!(run)),2)],sample)]
    elseif th isa LangevinData && _split_baoa(run,th)
        # a feature samples after A1 (collisions, which keep the list)
        ba=() -> (enqueue_ba!(run,th); features_after_position!(run); decide())
        oa=() -> (features_position_sample!(run); enqueue_oa!(run,th); features_after_position!(run); decide())
        [([(ba,marked(1)),(oa,marked(2))],sample)]
    else
        [([sec(() -> enqueue_drift!(run),1)],sample)]
    end
    finish(energy)=() -> begin
        features_after_force!(run;energy)
        enqueue_kick!(run)
        NL.advance_device_neighbor_step!(ws)
        energy && enqueue_observables!(run)
    end
    return segs,finish,check
end

"""Segment and local section of the split-step section `k` (numbered across segments)."""
function split_section(segs,k::Integer)
    for (j,(sections,_)) in enumerate(segs)
        k<=length(sections) && return j,k
        k-=length(sections)
    end
    error("Section index beyond the split step")
end
