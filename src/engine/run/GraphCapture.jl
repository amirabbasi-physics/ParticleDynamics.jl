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
                      known::Symbol=:none,respa_role::Symbol=:none) where {T,G,L,D}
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
    run.cluster!==nothing && _respa_active(run.cluster) && _compile_respa_kernels!(run,run.cluster)
    run.cluster!==nothing && _compile_cluster_ext_kernels!(run,run.cluster)
    CUDA.synchronize()
    graph=if run.cluster!==nothing
        if event
            enqueue_crescale!(run,run.cluster;launch=false)   # compile the event kernels before capture
            if run.cluster.barostat isa DeviceCRescale && _can_fuse_posq(run,run.cluster) && _crescale_can_pack_posq(run.cluster.barostat)
                enqueue_crescale!(run,run.cluster;launch=false,pack_posq=true)
            end
        end
        energy && enqueue_virial_sample!(run,run.cluster;launch=false)
        if virial   # compile the trace kernels (pairs, scatter) before capture
            eng=run.cluster.eng
            enqueue_virial_trace_sample!(run,run.cluster;launch=false)
            if !(run.cluster.replace_pairs && run.cluster.replaces_sr_coul)
                sdata=CP._is_custom_pair(eng) ? CP.cluster_pair_step_data(eng.pf,run) : nothing
                CP.enqueue_pairs!(eng,false,Val(false);trace=true,step_data=sdata)
                _zero_slot_forces!(eng)
            end
            fill!(eng.vtrace,0.0)
            CUDA.synchronize()
        end
        cluster_step_graph(run,run.cluster;energy,event,virial,fast,high,known,respa_role)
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
    use_prio=run.cluster!==nothing && (high || _rw_cc_parallel(run,event,0) ||
        any(f->f isa Union{BondFeature,BondedTermsFeature},run.features) || run.cluster.static14!==nothing ||
        (event && _has_mesh(run.cluster) && run.cluster.barostat isa DeviceCRescale))
    return CUDA.instantiate(graph,use_prio ? GRAPH_FLAGS() : 0)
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
    graph=CUDA.CuGraph(); streams=NL._GraphCaptureStreams()
    handle=Ref{CC_G.CUgraphConditionalHandle}()
    CC_G.cuGraphConditionalHandleCreate(handle,graph,graph.ctx,UInt32(0),CC_G.CU_GRAPH_COND_ASSIGN_DEFAULT)
    CUDA.@cuda launch=false NL._device_set_rebuild_condition_kernel!(handle[],ws.state)
    CUDA.synchronize()
    first=NL._capture_into!(graph,CC_G.CUgraphNode[];streams) do
        enqueue_drift!(run;csvr=false); decide_policy!(ws,run.r,Val(run.rebuild_policy))
        CUDA.@cuda threads=1 blocks=1 NL._device_set_rebuild_condition_kernel!(handle[],ws.state)
    end
    cond,body=NL._add_conditional_graph_deps!(graph,handle[],first)
    NL._add_child_graph!(body,NL.capture_graph(()->enqueue_rebuild!(run)),CC_G.CUgraphNode[])
    deps=CC_G.CUgraphNode[cond]
    pairs=NL._capture_into!(graph,()->(features_position_sample!(run);
        _enqueue_pair_force!(run;energy)),deps;streams)
    # the mesh follows the pair force: run concurrently, both slow down (L2 traffic of the
    # spread atomics and the pair loads; salt 10k: pair 27 → 51 µs, spread 11 → 42 µs)
    mesh=NL._capture_into!(graph,()->ES.mesh_transform!(m.solver,run.r...,m.q,energy,m.order;
        geom=ws.geom,concurrent=(th isa CSVRData)),pairs;streams)
    joins=mesh
    if th isa CSVRData
        joins=NL._merge_nodes(joins,NL._capture_into!(graph,()->enqueue_csvr_half!(run,th),deps;streams))
    end
    NL._capture_into!(graph,()->(ES.mesh_gather!(m.solver,run.r...,m.q,run.f...,run.energy,
        m.Vglobal,energy,m.order;geom=ws.geom); features_after_force!(run;energy); _finish_after_force!(run;energy)),joins;streams)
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
              _rw_self_pack_ok(run) && resume==0 && known!==:build
    do_skip_pack=skip_pack || self_pack
    hstep=hs ? (ws.state,NL.DN_STEP) : nothing
    decide=() -> CP.enqueue_decide!(eng,r...;step=hstep)
    fused_disp=(rw_fast_path(run) && (_cc_feature(run)===nothing || L.nstlist>0 || skip_drift)) ||
               (skip_drift && _dry_cluster_baoab_ok(run))
    d0=fused_disp ? () -> CP.enqueue_decide_only!(eng;step=hstep) : decide
    dstep=fast ? (() -> nothing) : d0
    build1=() -> begin
        NL.mark_section!(ws,1)
        CP.enqueue_build!(eng,r...;save_ref=(L.nstlist==0))
        CP._pack_static!(eng,b.q,b.typ)
        do_skip_pack && CP._pack_coords!(eng,r...,b.q)
        _validate_static_14!(b)
        @cuda threads=1 blocks=1 _cluster_error_kernel!(ws.state,L.counts,Int64(0))
        features_after_rebuild!(run)
    end
    pack1=() -> begin
        features_position_sample!(run)
        do_skip_pack || CP._pack_coords!(eng,r...,b.q)
    end
    mc_baro1=b.barostat isa DeviceMonteCarloBarostat ? b.barostat : nothing
    prune1=() -> (CP.enqueue_prune!(eng,r...;mark=(mc_baro1!==nothing ? true : nothing)); mc_baro1!==nothing && (@cuda threads=1 blocks=1 _mc_mark_prune_box_kernel!(mc_baro1.buf,ws.geom)); @cuda threads=1 blocks=1 _cluster_error_kernel!(ws.state,L.counts,Int64(1)))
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

_add_conditional_graph_deps!(parent::CUDA.CuGraph,handle,deps::Vector{NL.ConditionalCUDA.CUgraphNode})=
    NL._add_conditional_graph_deps!(parent,handle,deps)

# Only FENE bonds latch finite-stretch domain errors (`DN_FEATURE_ERROR`) in regular MD;
# standard harmonic/angle/dihedral/improper force fields allow `DN_STEP` advancement to
# run concurrently with Pairs & Mesh instead of waiting serially behind Static14.
_bonded_has_fene(f::BondFeature)=f.fene
_bonded_has_fene(f::BondedTermsFeature)=any(fam -> BondedForces.bonded_can_fail(fam.kind),f.terms.families)
_bonded_has_fene(::EngineFeature)=false

function _run_mesh_branch!(m)
    if m isa Tuple
        for fn in m
            fn===nothing || fn()
        end
    elseif m!==nothing
        m()
    end
    return nothing
end

# Unified cluster-step CUDA Graph DAG appender shared by `_append_cluster_step!`,
# `_append_mc_energy_step!`, and `_append_crescale_virial_step!`.
# Captures unconditional operations flat into `graph` via `NL._capture_into!` (zero nested
# child-graph wrappers on the root graph), submits latency-critical Mesh before Pairs to
# prevent CTA starvation, supports hidden inter-step grid clear and decoupled C-rescale
# influence overlap, and keeps conditional nodes strictly where device branching requires them.
function _append_cluster_step_dag!(graph::CUDA.CuGraph,deps,run,sections,suffix,parallel,join,
                                   after::Int,side,exc_post;high::Bool,resume::Integer,
                                   event::Bool,fast::Bool,par_cc::Bool,cc,skip_drift::Bool,
                                   defer_kick::Bool,do_skip_pack::Bool,kick_energy::Bool,
                                   early_mesh_ok::Bool,heun::Bool=false,keep::Bool=false,
                                   kcopy_fn=nothing,kcopy_cond::Bool=false,
                                   streams=nothing,mesh_clear_deps=NL.ConditionalCUDA.CUgraphNode[],
                                   next_clear_fn=nothing,crescale_infl_fn=nothing,
                                   return_clear::Bool=false,pre_step_fn=nothing,post_step_fn=nothing,
                                   bonded_fc_fn=nothing,bonded_after_build::Bool=false,
                                   mesh_after_build::Bool=false,mesh_after_pack::Bool=false,
                                   ext_add_fn=nothing,aux_inline_q::Bool=false)
    CC_G=NL.ConditionalCUDA
    st=streams===nothing ? NL._GraphCaptureStreams() : streams
    if parallel!==nothing && !engine_config().mesh_parallel
        mesh=parallel; pairs=suffix; infl=crescale_infl_fn; exc=exc_post
        suffix=() -> (infl===nothing || infl(); _run_mesh_branch!(mesh); exc===nothing || exc(); pairs===nothing || pairs())
        parallel=nothing; exc_post=nothing; crescale_infl_fn=nothing; next_clear_fn=nothing
    end
    cur=NL._dedup_nodes(CC_G.CUgraphNode[deps...])
    if pre_step_fn!==nothing
        cur=NL._capture_into!(graph,pre_step_fn,cur;streams=st)
    end
    firsts=Vector{Vector{CC_G.CUgraphNode}}()
    build_done=CC_G.CUgraphNode[]
    drift_done=CC_G.CUgraphNode[]
    kcopy_handle=nothing
    do_aux_drift=any_aux_dof(run) && !skip_drift && resume==0
    aux_drift_nodes=CC_G.CUgraphNode[]
    if do_aux_drift
        aux_fn=aux_inline_q ? (() -> features_aux_drift_reduce!(run,run.dt;inline_q=true)) :
                              (() -> features_aux_drift!(run,run.dt))
        aux_drift_nodes=NL._capture_into!(graph,aux_fn,cur;streams=st)
    end
    _join_aux_drift!(nodes)=begin
        isempty(aux_drift_nodes) && return nodes
        m=NL._merge_nodes(nodes,aux_drift_nodes); aux_drift_nodes=CC_G.CUgraphNode[]
        return aux_inline_q ? NL._capture_into!(graph,() -> features_aux_drift_apply!(run,run.dt;inline_q=true),m;streams=st) : m
    end

    si=1; ns_sec=length(sections)
    while si<=ns_sec
        prefix,flags,idx,body=sections[si]
        empty_p1=!event && fast && body===nothing && si==1 && resume==0
        empty_p2=do_skip_pack && !heun && !keep && !mesh_after_pack && si==2 && resume==0
        if par_cc && !skip_drift && si==1 && resume==0
            sp_cc=!event && !heun && !keep && do_skip_pack && _rw_self_pack_ok(run)
            if run.thermostat isa LangevinData && run.thermostat.scheme==LANGEVIN_BAOAB
                ns=NL._capture_into!(graph,() -> enqueue_cc_baoab_drift!(run,cc;pack_posq=sp_cc),cur;high=true,streams=st)
            elseif (run.thermostat===nothing || run.thermostat isa CSVRData) && _cc_vv_fast_ok(run,cc)
                ns=NL._capture_into!(graph,() -> enqueue_cc_vv_step!(run,cc;do_b2=false,pack_posq=sp_cc),cur;high=true,streams=st)
            else
                ns=NL._capture_into!(graph,() -> (enqueue_rw_solute_drift!(run); after_position!(run,cc)),cur;high=true,streams=st)
            end
            nw=NL._capture_into!(graph,() -> enqueue_rw_drift!(run;bath=false,solute=false,pack_posq=sp_cc),cur;streams=st)
            cur=_join_aux_drift!(NL._merge_nodes(ns,nw))
            if run.thermostat isa CSVRData && side===nothing
                cur=NL._capture_into!(graph,() -> enqueue_rw_bath!(run),cur;streams=st)
            end
            drift_done=cur
            if empty_p1
                push!(firsts,cur)
                si==after && (build_done=cur)
                si+=1; continue
            end
        elseif skip_drift && si==1 && resume==0
            drift_done=cur
            if empty_p1
                push!(firsts,cur)
                si==after && (build_done=cur)
                si+=1; continue
            end
        end
        if empty_p2 && body===nothing
            push!(firsts,cur)
            si==after && (build_done=cur)
            si+=1; continue
        end
        if body===nothing
            first=NL._capture_into!(graph,prefix,cur;streams=st)
            si==1 && (first=_join_aux_drift!(first))
            push!(firsts,first); cur=first
            si==1 && isempty(drift_done) && (drift_done=cur)
            si==after && (build_done=cur)
            si+=1; continue
        end
        if flags===nothing
            if empty_p2
                push!(firsts,cur)
                cur=NL._capture_into!(graph,body,cur;streams=st)
            else
                first=NL._capture_into!(graph,prefix,cur;streams=st)
                si==1 && (first=_join_aux_drift!(first))
                push!(firsts,first)
                cur=NL._capture_into!(graph,body,first;streams=st)
            end
            si==after && (build_done=cur)
            si+=1; continue
        end
        if si==1 && si<ns_sec && isempty(aux_drift_nodes) && do_skip_pack && !heun && !keep &&
           !mesh_after_pack && resume==0 && !any_pre_mesh(run)
            _,f2,i2,b2=sections[2]
            if f2!==nothing && b2!==nothing && flags===f2 && idx==CP.CL_BUILD && i2==CP.CL_PRUNE
                use_dual=si==after && kcopy_fn!==nothing && kcopy_cond && parallel!==nothing
                if use_dual
                    kh=Ref{CC_G.CUgraphConditionalHandle}()
                    CC_G.cuGraphConditionalHandleCreate(kh,graph,graph.ctx,UInt32(0),CC_G.CU_GRAPH_COND_ASSIGN_DEFAULT)
                    kcopy_handle=kh[]
                end
                first,mdeps=NL._add_nested_maint_node!(graph,cur,st,prefix,flags,idx,body,f2,i2,b2;
                                                       build_implies_prune=true,
                                                       extra_handle=(use_dual ? kcopy_handle : nothing),
                                                       allow_nested=true)
                push!(firsts,first); push!(firsts,mdeps)
                cur=mdeps
                si==after && (build_done=cur)
                si+=2; continue
            end
        end
        handle=Ref{CC_G.CUgraphConditionalHandle}()
        CC_G.cuGraphConditionalHandleCreate(handle,graph,graph.ctx,UInt32(0),CC_G.CU_GRAPH_COND_ASSIGN_DEFAULT)
        use_dual=si==after && kcopy_fn!==nothing && kcopy_cond && parallel!==nothing
        if use_dual
            kh=Ref{CC_G.CUgraphConditionalHandle}()
            CC_G.cuGraphConditionalHandleCreate(kh,graph,graph.ctx,UInt32(0),CC_G.CU_GRAPH_COND_ASSIGN_DEFAULT)
            CUDA.@cuda launch=false _set_dual_flag_condition_kernel!(handle[],kh[],flags,Int32(idx))
            CUDA.synchronize()
            first=NL._capture_into!(graph,cur;streams=st) do
                prefix()
                CUDA.@cuda threads=1 blocks=1 _set_dual_flag_condition_kernel!(handle[],kh[],flags,Int32(idx))
            end
            kcopy_handle=kh[]
        else
            CUDA.@cuda launch=false NL._device_set_flag_condition_kernel!(handle[],flags,Int32(idx))
            CUDA.synchronize()
            first=NL._capture_into!(graph,cur;streams=st) do
                prefix()
                CUDA.@cuda threads=1 blocks=1 NL._device_set_flag_condition_kernel!(handle[],flags,Int32(idx))
            end
        end
        si==1 && (first=_join_aux_drift!(first))
        push!(firsts,first)
        conditional,bgraph=NL._add_conditional_graph_deps!(graph,handle[],first)
        NL._add_child_graph!(bgraph,NL.capture_graph(body),CC_G.CUgraphNode[])
        cur=CC_G.CUgraphNode[conditional]
        si==after && (build_done=cur)
        si+=1
    end
    cur=_join_aux_drift!(cur)

    pairs_deps=cur
    pnodes_saved=CC_G.CUgraphNode[]
    mesh_term=CC_G.CUgraphNode[]
    extra_term=CC_G.CUgraphNode[]
    bfnodes=CC_G.CUgraphNode[]
    next_clear_out=CC_G.CUgraphNode[]

    # Submit low-block-count Mesh BEFORE high-block-count Pairs so hardware CTA tie-breaking
    # launches Mesh immediately alongside Pairs instead of starving Mesh behind Pairs waves.
    if parallel!==nothing
        early_mesh=early_mesh_ok && !isempty(drift_done) && !mesh_after_build && !mesh_after_pack
        pdeps_base=if mesh_after_pack
            !isempty(firsts) ? firsts[end] : cur
        elseif mesh_after_build
            !isempty(build_done) ? build_done : cur
        elseif early_mesh
            drift_done
        else
            after>0 ? firsts[after] : CC_G.CUgraphNode[deps...]
        end
        pdeps=NL._merge_nodes(pdeps_base,mesh_clear_deps)
        if crescale_infl_fn!==nothing
            ideps=after>0 ? firsts[after] : CC_G.CUgraphNode[deps...]
            infl_nodes=NL._capture_into!(graph,crescale_infl_fn,ideps;high=true,streams=st)
            if parallel isa Tuple && length(parallel)==3
                sp_nodes=NL._capture_into!(graph,parallel[1],pdeps;high,streams=st)
                tg_nodes=NL._capture_into!(graph,parallel[2],NL._merge_nodes(sp_nodes,infl_nodes);high,streams=st)
                next_clear_fn!==nothing && (next_clear_out=NL._capture_into!(graph,next_clear_fn,tg_nodes;high=false,streams=st))
                pnodes=parallel[3]===nothing ? tg_nodes : NL._capture_into!(graph,parallel[3],tg_nodes;high,streams=st)
            else
                pdeps_i=NL._merge_nodes(pdeps,infl_nodes)
                if parallel isa Tuple
                    tg_nodes=NL._capture_into!(graph,parallel[1],pdeps_i;high,streams=st)
                    next_clear_fn!==nothing && (next_clear_out=NL._capture_into!(graph,next_clear_fn,tg_nodes;high=false,streams=st))
                    pnodes=parallel[2]===nothing ? tg_nodes : NL._capture_into!(graph,parallel[2],tg_nodes;high,streams=st)
                else
                    pnodes=NL._capture_into!(graph,parallel,pdeps_i;high,streams=st)
                    next_clear_fn!==nothing && (next_clear_out=NL._capture_into!(graph,next_clear_fn,pnodes;high=false,streams=st))
                end
            end
        elseif parallel isa Tuple
            tg_nodes=NL._capture_into!(graph,parallel[1],pdeps;high,streams=st)
            next_clear_fn!==nothing && (next_clear_out=NL._capture_into!(graph,next_clear_fn,tg_nodes;high=false,streams=st))
            pnodes=parallel[2]===nothing ? tg_nodes : NL._capture_into!(graph,parallel[2],tg_nodes;high,streams=st)
        else
            pnodes=NL._capture_into!(graph,parallel,pdeps;high,streams=st)
            next_clear_fn!==nothing && (next_clear_out=NL._capture_into!(graph,next_clear_fn,pnodes;high=false,streams=st))
        end
        pnodes_saved=pnodes
        if exc_post!==nothing
            edeps=NL._merge_nodes(pnodes,build_done)
            mesh_term=NL._capture_into!(graph,exc_post,edeps;high,streams=st)
        else
            mesh_term=pnodes
        end
        if kcopy_fn!==nothing
            kdeps=NL._merge_nodes(pnodes,build_done)
            if kcopy_handle!==nothing
                knode,kbody=NL._add_conditional_graph_deps!(graph,kcopy_handle,kdeps)
                NL._add_child_graph!(kbody,NL.capture_graph(kcopy_fn),CC_G.CUgraphNode[])
                push!(extra_term,knode)
            else
                extra_term=NL._merge_nodes(extra_term,NL._capture_into!(graph,kcopy_fn,kdeps;streams=st))
            end
        end
    end

    eanodes=CC_G.CUgraphNode[]
    if bonded_fc_fn!==nothing || ext_add_fn!==nothing
        bfdeps=mesh_after_pack ? (!isempty(firsts) ? firsts[end] : cur) :
               bonded_after_build ? (!isempty(build_done) ? build_done : cur) :
               (early_mesh_ok && !isempty(drift_done) ? drift_done : (after>0 ? firsts[after] : CC_G.CUgraphNode[deps...]))
        bonded_fc_fn!==nothing && (bfnodes=NL._capture_into!(graph,bonded_fc_fn,bfdeps;high=true,streams=st))
        ext_add_fn!==nothing && (eanodes=NL._capture_into!(graph,ext_add_fn,bfdeps;high=false,streams=st))
    end

    snodes=suffix===nothing ? pairs_deps : NL._capture_into!(graph,suffix,pairs_deps;streams=st)
    cur=NL._merge_nodes(snodes,mesh_term,extra_term,bfnodes,eanodes)

    side_nodes=CC_G.CUgraphNode[]
    if side!==nothing
        sdeps=after>0 ? firsts[after] : CC_G.CUgraphNode[deps...]
        side_nodes=NL._capture_into!(graph,side,sdeps;streams=st)
        cur=NL._merge_nodes(cur,side_nodes)
    end
    if join!==nothing
        if defer_kick && !kick_energy
            jpre=NL._capture_into!(graph,join,cur;streams=st)
            # Sequence DN_STEP after join when Fixed32 scatter can latch DN_VALID=0 on overflow.
            adv_deps=(run.cluster!==nothing && CP._slot_forces(run.cluster.eng) isa CP.Fixed32ForceMatrix) ? jpre : cur
            adv=NL._capture_into!(graph,() -> NL.advance_device_neighbor_step!(run.neighbors),adv_deps;streams=st)
            cur=NL._merge_nodes(jpre,adv)
        elseif par_cc && !kick_energy
            jpre=NL._capture_into!(graph,join,cur;streams=st)
            aux_k=any_aux_dof(run) ? NL._capture_into!(graph,() -> features_aux_kick!(run,run.dt),jpre;streams=st) : CC_G.CUgraphNode[]
            if run.thermostat isa CSVRData
                rep=!csvr_lazy_report(run)
                ks=NL._capture_into!(graph,() -> enqueue_cc_csvr_kick!(run,cc;advance=false,report=rep,emit_report=false),jpre;high=true,streams=st)
                kw=NL._capture_into!(graph,() -> enqueue_rw_kick!(run;advance=false,solute=false,report=rep,emit_report=false),jpre;streams=st)
                kj=NL._merge_nodes(ks,kw,aux_k)
                cur=NL._capture_into!(graph,() -> begin
                    if rep
                        th_c=run.thermostat::CSVRData
                        @cuda threads=32 blocks=1 NL._device_if_valid_advance!(run.neighbors.state,_csvr_report_kernel!,th_c.kfull,th_c.nfull,th_c.kinetic)
                    else
                        NL.advance_device_neighbor_step!(run.neighbors)
                    end
                end,kj;streams=st)
            else
                ks=NL._capture_into!(graph,() -> begin
                    enqueue_rw_solute_kick!(run;write_ekin=false)
                    (run.thermostat isa LangevinData && run.thermostat.track_thermo) || after_kick!(run,cc;energy=false)
                end,jpre;high=true,streams=st)
                kw=NL._capture_into!(graph,() -> enqueue_rw_kick!(run;advance=true,solute=false,write_ekin=false),jpre;streams=st)
                cur=NL._merge_nodes(ks,kw,aux_k)
            end
        else
            cur=NL._capture_into!(graph,join,cur;streams=st)
        end
    elseif defer_kick && !kick_energy
        # Empty join (scatter fused into next step's BAOAB/VV kernel, kcopy hoisted/skipped):
        # advance DN_STEP concurrently with pairs & mesh unless FENE/fallible bonds can latch DN_ERROR
        # or a CSVR side-bath kernel needs to read DN_STEP == t-1 first.
        has_err_bonded=any(_bonded_has_fene,run.features)
        adv_deps=if has_err_bonded
            d0=!isempty(pnodes_saved) ? NL._merge_nodes(pnodes_saved,pairs_deps) : cur
            !isempty(bfnodes) ? NL._merge_nodes(d0,bfnodes) : d0
        else
            !isempty(pairs_deps) ? pairs_deps : CC_G.CUgraphNode[deps...]
        end
        isempty(side_nodes) || (adv_deps=NL._merge_nodes(adv_deps,side_nodes))
        adv=NL._capture_into!(graph,() -> NL.advance_device_neighbor_step!(run.neighbors),adv_deps;streams=st)
        cur=NL._merge_nodes(cur,adv)
    end
    if post_step_fn!==nothing
        cur=NL._capture_into!(graph,post_step_fn,cur;streams=st)
    end
    return return_clear ? (cur,next_clear_out) : cur
end

# Append one cluster step onto an existing root `graph` starting after `deps`, returning the
# terminal dependency node(s) of the step. Supports concurrent WaterFastPath || (Solute+CC)
# and multi-step K-step batching while reusing `cluster_step_parts` directly (zero duplication).
function _append_cluster_step!(graph::CUDA.CuGraph,deps,run,b;energy::Bool=false,resume::Integer=0,
                               event::Bool=false,virial::Bool=false,fast::Bool=false,
                               high::Bool=engine_config().mesh_priority,known::Symbol=:none,
                               skip_drift::Bool=false,defer_kick::Bool=false,skip_pack::Bool=false,
                               skip_scatter::Bool=false,streams=nothing,
                               mesh_clear_deps=NL.ConditionalCUDA.CUgraphNode[],
                               precleared::Bool=false,emit_next_clear::Bool=false,
                               return_clear::Bool=false,respa_role::Symbol=:none,
                               prune_no_build::Bool=false,skip_check::Bool=false,
                               aux_inline_q::Bool=false)
    par_cc=_rw_cc_parallel(run,event,resume)
    cc=par_cc ? _cc_feature(run) : nothing
    opts=StepCaptureOpts(energy,par_cc || skip_drift,(defer_kick || par_cc) && !energy)
    heun=run.thermostat isa BrownianData && run.thermostat.midpoint
    keep=any(needs_neighbors,run.features)
    is_respa=respa_role!==:none && _respa_active(b)
    M=is_respa ? b.mts_interval : 1
    inner_step=is_respa && (respa_role===:first || respa_role===:mid)
    outer_int=is_respa && respa_role===:internal_outer
    do_mesh=_has_mesh(b) && (!inner_step || energy || virial)
    do_outer_ext=b.has_outer_ext && (!inner_step || energy || virial)
    save_f_slow=is_respa && (do_mesh || do_outer_ext) && (!outer_int || do_outer_ext)
    fast_eff=fast || (skip_check && b.eng.list.nstlist==0 && !event && !heun && !keep && resume==0 && known===:none)
    no_build_eff=fast_eff || (prune_no_build && known===:prune)
    aux_iq=aux_inline_q || (no_build_eff && !skip_drift && !energy && !virial && !event && !heun && !keep && resume==0 && _aux_can_inline_q(run))
    has_pre_mesh=aux_iq ? any_nonaux_pre_mesh(run) : any_pre_mesh(run)
    dg_fc_pre=do_mesh && _gather_sets(b) && !save_f_slow && (!b.replace_pairs || b.replaces_sr_coul) &&
              no_build_eff && !energy && !virial && _mesh_gather_fc_ok(b) && !heun && !keep && resume==0 &&
              engine_config().mesh_parallel && !any_post_mesh(run)
    early=do_mesh && _gather_sets(b) && (!b.replace_pairs || dg_fc_pre) && (!save_f_slow || !energy)
    self_pack=!skip_drift && !skip_pack && rw_fast_path(run) && _can_fuse_posq(run,b) && _rw_self_pack_ok(run) && !event && !heun && !keep && resume==0 && known!==:build
    do_skip_pack=skip_pack || self_pack
    use_posq_mesh=(no_build_eff || (b.eng.list.nstlist==0 && known===:none)) && do_skip_pack &&
                  CP._use_f32_shift_active(b.eng) && !event && !heun && !keep && resume==0
    mesh_after_build_pre=do_mesh && use_posq_mesh && !no_build_eff && !has_pre_mesh
    hoist_kcopy=do_mesh && !no_build_eff && !mesh_after_build_pre && early && !heun && !keep && resume==0 && engine_config().mesh_parallel
    split_infl=event && do_mesh && b.barostat isa DeviceCRescale && !heun && !keep && resume==0 && engine_config().mesh_parallel
    do_clear=emit_next_clear && do_mesh && _can_hidden_grid_clear(b) && early && !energy && !heun && !keep && resume==0 && engine_config().mesh_parallel
    sections,suffix,parallel,join,after,side,exc_post,bonded_fc_fn,mesh_after_build,ext_add_fn=cluster_step_parts(run,b;energy,resume,event,virial,fast,known,
        allow_exc_post=true,skip_pack,skip_drift,skip_scatter,hoist_kcopy,
        precleared,split_mesh_post=do_clear,split_crescale_infl=split_infl,respa_role,opts,prune_no_build,skip_check,aux_inline_q=aux_iq)
    kcopy_fn=hoist_kcopy ? (() -> _kcopy_mesh_order_perm!(b,true)) : nothing
    next_clear_fn=do_clear ? (() -> _mesh_clear!(b,run.r;geom=run.neighbors.geom)) : nothing
    crescale_infl_fn=split_infl ? (() -> _enqueue_crescale_influence!(b,run.neighbors.geom)) : nothing
    T=eltype(run.f[1])
    pre_step_fn=(is_respa && respa_role===:first && resume==0 && !skip_drift) ?
        (() -> _enqueue_respa_axpy3!(run.neighbors,run.f,b.f_slow,T(M-1))) : nothing
    post_step_fn=(is_respa && respa_role===:last && !energy) ?
        (() -> _enqueue_respa_axpy3!(run.neighbors,run.f,b.f_slow,T(-(M-1)))) : nothing
    return _append_cluster_step_dag!(graph,deps,run,sections,suffix,parallel,join,after,side,exc_post;
        high,resume,event,fast=no_build_eff,par_cc,cc,skip_drift,defer_kick,do_skip_pack,
        kick_energy=energy,early_mesh_ok=!event && !heun && !keep && resume==0,heun,keep,
        kcopy_fn,kcopy_cond=known!==:build,streams,mesh_clear_deps,next_clear_fn,crescale_infl_fn,return_clear,
        pre_step_fn,post_step_fn,bonded_fc_fn,bonded_after_build=!no_build_eff,
        mesh_after_build,mesh_after_pack=has_pre_mesh,ext_add_fn,aux_inline_q=aux_iq)
end

function cluster_step_graph(run,b;energy::Bool=false,resume::Integer=0,event::Bool=false,virial::Bool=false,
                            fast::Bool=false,high::Bool=engine_config().mesh_priority,known::Symbol=:none,
                            respa_role::Symbol=:none)
    graph=CUDA.CuGraph(); streams=NL._GraphCaptureStreams()
    _append_cluster_step!(graph,NL.ConditionalCUDA.CUgraphNode[],run,b;energy,resume,event,virial,fast,high,known,streams,respa_role)
    return graph
end

"""Graph of a step with a device pressure event: the event after the move; no energies
(the virial it reads comes from the step before)."""
capture_event_graph(run;high::Bool=engine_config().mesh_priority,respa_role::Symbol=:none)=
    capture_step(run;conditional=true,energy=false,warm=false,event=true,high,respa_role)
"""Graph of a plain step between scheduled steps of a host-scheduled run: no list decision."""
capture_fast_graph(run;high::Bool=engine_config().mesh_priority,respa_role::Symbol=:none)=
    capture_step(run;conditional=true,energy=false,warm=false,fast=true,high,respa_role)
"""Graph of a scheduled plain step of a host-scheduled run: the pruning pass without a
conditional node (`known=:prune`; the rebuild stays conditional) or, on a build step, the rebuild and the
pruning pass without conditional nodes (`known=:build`)."""
capture_known_graph(run,known::Symbol;high::Bool=engine_config().mesh_priority,respa_role::Symbol=:none)=
    capture_step(run;conditional=true,energy=false,warm=false,known,high,respa_role)
"""Graph of the step before an event when no energies are requested: pairs in virial-trace mode."""
capture_virial_graph(run;high::Bool=engine_config().mesh_priority,respa_role::Symbol=:none)=
    capture_step(run;conditional=true,energy=false,warm=false,virial=true,high,respa_role)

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
