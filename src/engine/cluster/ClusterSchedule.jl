# Included in ParticleDynamics.DeviceEngine. Cluster-pair backend scheduling:
# mesh transform/gather wrappers, eager `cluster_forces!`, step section builder
# `cluster_step_parts`, and host-scheduled fixed-interval predicates.
#
# One step (`cluster_step_parts`), as flag-conditional graph sections:
#   drift → device decide │ [rebuild, error → control block] │ position sample, pack
#   │ [pruning pass] │ plain pass, scatter │ ‖ mesh transform (after the drift) │
#   gather, after-force features, kick, step counter, observables
# A cluster outer-list overflow stops the step like an ELL overflow: the control block
# latches DN_CAPACITY_ERROR with the required entries, later integration kernels do
# nothing, and the boundary grows the list and replays (`_recover_cluster!`).

# Mesh transforms (Coulomb, then dispersion) and gathers. With both meshes the dispersion gather adds
# to the Coulomb one (`set` applies to the first gather only) and adds its virial to the global one.
function _mesh_transform!(b::ClusterBackend,r,e::Bool,order;geom=nothing,virial::Bool=e)
    perm=b.perm; nsup=b.nsup
    b.dual===nothing || return ES.dual_mesh_transform!(b.dual,b.solver,b.dsolver,r...,b.q,b.dw,e,order;geom,perm,nsup,virial)
    b.solver===nothing || ES.mesh_transform!(b.solver,r...,b.q,e,order;geom,perm,nsup,virial)
    b.dsolver===nothing || ES.mesh_transform!(b.dsolver,r...,b.dw,e,order;geom,perm,nsup,virial)
    return nothing
end
function _mesh_gather!(b::ClusterBackend,r,f,energy,e::Bool,order;geom=nothing,set::Bool=false)
    perm=b.perm; nsup=b.nsup
    b.dual===nothing || return ES.dual_mesh_gather!(b.dual,b.solver,b.dsolver,r...,b.q,b.dw,f...,energy,b.Vglobal,e,order;
                                                    geom,set,perm,nsup)
    b.solver===nothing || ES.mesh_gather!(b.solver,r...,b.q,f...,energy,b.Vglobal,e,order;geom,set,perm,nsup)
    b.dsolver===nothing || ES.mesh_gather!(b.dsolver,r...,b.dw,f...,energy,b.Vglobal,e,order;geom,
                                           set=set && b.solver===nothing,add_virial=b.solver!==nothing,perm,nsup)
    return nothing
end
_gather_sets(b::ClusterBackend)=b.solver===nothing || ES.gather_sets(b.solver)
# trace steps (barostat sampling without energies): the global virial from the solves' reductions
function _store_trace_virial!(b::ClusterBackend;geom=nothing)
    b.dual===nothing || return ES._store_dual_global_virial!(b.Vglobal,b.dual,b.solver,b.dsolver,geom)
    b.solver===nothing || ES._store_global_virial!(b.Vglobal,b.solver,geom)
    b.dsolver===nothing || ES._update_dispersion_global_virial!(b.Vglobal,b.dsolver,geom;add=b.solver!==nothing)
    return nothing
end

"""Short- and long-range forces at the current coordinates, eager (construction,
evaluation outside `step!`): the device decision is read back, the outer list grows
here if it overflowed. Ends with forces (energies, virials) in the run's buffers."""
function cluster_forces!(run,b::ClusterBackend;energy::Bool=false)
    eng=b.eng; r=run.r; L=eng.list
    CP.enqueue_decide!(eng,r...;fixed=false)   # outside the step schedule: exact triggers
    c=Array(L.counts)
    if c[CP.CL_BUILD]!=0
        CP.enqueue_build!(eng,r...)
        while CP.ensure_capacity!(L)
            CP.enqueue_build!(eng,r...)
        end
    end
    _validate_static_14!(b)
    CP._pack!(eng,r...,b.q,b.typ)
    if c[CP.CL_PRUNE]!=0
        CP.enqueue_prune!(eng,r...;mark=true)   # the next eager decision measures from here
    end
    # The prune updates the working list only; as in the graph suffix, the pair pass on that
    # list follows before the scatter.
    CP.enqueue_pairs!(eng,energy,Val(false))
    _enqueue_scatter_only!(eng,r...,b.q,run.f...,run.energy,run.virial,energy;add=false)
    in_rlist=_exclusions_within_rlist(run,b)
    _enqueue_exceptions!(eng,r...,b.q,b.typ,run.f...,run.energy,run.virial,energy;trace=false,in_rlist,static14=b.static14)
    if _has_mesh(b)
        order=CP.mesh_order(eng)
        _sync_mesh_perm!(b)
        copyto!(b.order,order)
        _mesh_transform!(b,r,energy,b.spread_order;geom=run.neighbors.geom)
        _mesh_gather!(b,r,run.f,run.energy,energy,order;geom=run.neighbors.geom)
    end
    return nothing
end

"""Graph parts of one step: `(sections, suffix, parallel, join, parallel_after)` for
`NL.flag_conditional_graph`. One force evaluation per step, or two for Euler–Heun
(midpoint force, then the final one). Each evaluation is a cluster rebuild section and
a prune section; with collision counting an ELL contact-row check precedes the
cluster decision after every physical move (two for the split BAOAB family, which
samples after A1). Rebuild sections are numbered in step order on the device. The
final evaluation's mesh runs as a parallel node after the last move; the midpoint mesh
runs in sequence. With `resume = k` the step restarts at rebuild section `k` (capacity
recovery: the moves before it already ran) — a cluster section from its decision, an
ELL section from its re-armed request."""
function _cluster_scatter_fuse_mode(run,b::ClusterBackend)
    eng=b.eng
    in_rlist=_exclusions_within_rlist(run,b)
    need_coul,need_lj=_has_active_exceptions(eng,b.q,in_rlist)
    has_exc=need_coul || need_lj
    if _has_mesh(b)
        (_gather_sets(b) && engine_config().mesh_parallel) ? 1 : 0
    else
        has_bonded=any(f->f isa Union{BondFeature,BondedTermsFeature},run.features)
        (!has_bonded && !has_exc) ? 2 : 0
    end
end

function cluster_step_parts(run,b::ClusterBackend;energy::Bool,resume::Integer=0,event::Bool=false,virial::Bool=false,
                            fast::Bool=false,known::Symbol=:none,allow_exc_post::Bool=false,
                            skip_pack::Bool=false,skip_drift::Bool=false,skip_scatter::Bool=false,
                            hoist_kcopy::Bool=false,opts::StepCaptureOpts=DEFAULT_CAPTURE_OPTS)
    eng=b.eng; L=eng.list; ws=run.neighbors; r=run.r; th=run.thermostat
    heun=th isa BrownianData && th.midpoint
    # Collision counting keeps ELL contact rows in the control block: an ELL check
    # after every physical move (and after A1 when the BAOAB family samples there).
    keep=any(needs_neighbors,run.features)
    split=keep && th isa LangevinData && _split_baoa(run,th)
    # host-scheduled fixed intervals: decisions follow the device step counter, which the host
    # mirrors, so between scheduled steps it launches `fast` graphs without any decision
    hs=host_scheduled(run)
    (fast && !hs) && throw(ArgumentError("fast cluster steps need host-scheduled fixed list intervals"))
    # known schedule: on a scheduled step the decision prunes (`:prune`), on a build step
    # it also rebuilds (`:build`); those bodies run without conditional nodes. A `:prune` step keeps the
    # rebuild conditional for host requests and non-finite motion.
    known in (:none,:prune,:build) || throw(ArgumentError("known must be :none, :prune or :build"))
    (known!==:none && !(hs && !fast && resume==0 && !heun && !keep)) &&
        throw(ArgumentError("known-schedule cluster steps need host-scheduled steps"))
    # Fused posq packing: on non-build Float32 cluster steps where the integrator already wrote L.posq,
    # omit the separate `_pack_posq_f32_kernel!` launch and repack only inside a conditional build.
    self_pack=!skip_drift && !skip_pack && rw_fast_path(run) && _can_fuse_posq(run,b) && _cc_feature(run)===nothing && !event && !heun && !keep && resume==0 && known!==:build
    do_skip_pack=skip_pack || self_pack
    hstep=hs ? (ws.state,NL.DN_STEP) : nothing
    decide=() -> CP.enqueue_decide!(eng,r...;step=hstep)
    # fast path (W1/fused step reduced the displacements): only the decision, except after a pressure
    # event (positions scaled after drift) and on recovery resumes, which re-measure.
    # With fixed intervals (`nstlist > 0`), `_decide_kernel!` only checks non-finite `br`,
    # which the fast-path kernels already reduce even when ConstraintClusters are attached.
    fused_disp=(rw_fast_path(run) && (_cc_feature(run)===nothing || L.nstlist>0 || skip_drift)) ||
               (skip_drift && _dry_cluster_baoab_ok(run))
    d0=fused_disp && !event ? () -> CP.enqueue_decide_only!(eng;step=hstep) : decide
    dstep=fast ? (() -> nothing) : d0
    edecide=() -> decide_policy!(ws,r,Val(run.rebuild_policy))
    build(k)=() -> begin
        NL.mark_section!(ws,k)
        CP.enqueue_build!(eng,r...)
        CP._pack_static!(eng,b.q,b.typ)
        do_skip_pack && CP._pack_coords!(eng,r...,b.q)
        _validate_static_14!(b)
        @cuda threads=1 blocks=1 _cluster_error_kernel!(ws.state,L.counts)
        features_after_rebuild!(run)
    end
    ebuild(k)=() -> (NL.mark_section!(ws,k); enqueue_rebuild!(run;reorder=false))
    pack(sample::Bool)=() -> begin
        sample && features_position_sample!(run)   # physical positions only (not the Heun midpoint)
        do_skip_pack || CP._pack_coords!(eng,r...,b.q)
    end
    prune=() -> CP.enqueue_prune!(eng,r...)
    # virial: a barostat sampling step accumulates only the virial trace Σ r·f of the
    # pairs (one register per thread) instead of energies and per-particle virial tensors.
    # Early gather: the final mesh gather writes the forces in the parallel node, beside the
    # pair pass; the pair scatter (in the join) adds to them.
    in_rlist=_exclusions_within_rlist(run,b)
    need_coul,need_lj=_has_active_exceptions(eng,b.q,in_rlist)
    has_exc=need_coul || need_lj
    early=_has_mesh(b) && _gather_sets(b)
    overlap_ok=early && !energy && !virial && !heun && !keep && resume==0 && engine_config().mesh_parallel
    overlap_bonded=overlap_ok
    overlap_exc_inline=overlap_ok && fast && has_exc
    overlap_exc_post_build=overlap_ok && !fast && has_exc && allow_exc_post
    has_bonded=any(f->f isa Union{BondFeature,BondedTermsFeature},run.features)
    do_skip_scatter=skip_scatter && !energy && !virial && !heun && !keep && resume==0 &&
                    (overlap_ok || (!_has_mesh(b) && !has_bonded && !has_exc))
    do_hoist_kcopy=hoist_kcopy && _has_mesh(b) && !fast && early && !heun && !keep && resume==0 &&
                   engine_config().mesh_parallel
    exc_pass=() -> _enqueue_exceptions!(eng,r...,b.q,b.typ,run.f...,run.energy,run.virial,false;trace=false,in_rlist,static14=b.static14)
    scatter(e::Bool;add::Bool=false)=() -> begin
        _enqueue_scatter_only!(eng,r...,b.q,run.f...,run.energy,run.virial,e;add)
        if !(overlap_exc_inline || overlap_exc_post_build)
            _enqueue_exceptions!(eng,r...,b.q,b.typ,run.f...,run.energy,run.virial,e;trace=virial,in_rlist,static14=b.static14)
        end
        nothing
    end
    pairs(e::Bool;scattered::Bool=true)=() -> begin
        CP.enqueue_pairs!(eng,e,Val(false);trace=virial)
        scattered && scatter(e)()
    end
    # The mesh gather traverses its own copy of the cluster order (a rebuild may rewrite
    # the order while the parallel mesh runs; any permutation gives the same result),
    # refreshed after the final gather. Spread uses `b.spread_order` (a fixed coprime
    # stride when the grid fits L2 to reduce warp-level atomic contention, else `b.order`).
    geom=run.neighbors.geom   # the device box
    # the mesh virial of a trace step: the solve's energy/virial reduction, stored as the global virial
    gather(e::Bool;set::Bool=false)=() -> (_has_mesh(b) && begin
        _mesh_gather!(b,r,run.f,run.energy,e,b.order;geom,set)
        (virial && !e) && _store_trace_virial!(b;geom)
    end; nothing)
    transform(e::Bool)=() -> _mesh_transform!(b,r,e || virial,b.spread_order;geom)
    mesh(e::Bool;final::Bool=false)=!_has_mesh(b) ? nothing :
        (final && early) ? () -> begin
            transform(e)()
            gather(e;set=true)()
            overlap_bonded && features_after_force!(run;energy=false)
            overlap_exc_inline && exc_pass()
            nothing
        end : transform(e)
    # Rebuild sections are numbered k = 1, 2, … in step order (marked on the device), so
    # capacity recovery resumes at the failed one: a cluster section from its decision,
    # an ELL section from its re-armed request.
    sections=Any[]; marks=Int[]; resumes=Any[]
    function rebuild!(prefix,kind)
        n=count(!iszero,marks)+1
        if kind===:cluster   # fast steps: the prefix alone (no decision, no conditional body)
            push!(sections,(prefix,known===:build ? nothing : L.counts,CP.CL_BUILD,fast ? nothing : build(n)))
            push!(resumes,decide)
        else
            push!(sections,(prefix,ws.state,NL.DN_REQUEST,ebuild(n))); push!(resumes,() -> nothing)
        end
        push!(marks,n)
    end
    pruning!(prefix)=begin
        push!(sections,(prefix,known===:none ? L.counts : nothing,CP.CL_PRUNE,fast ? nothing : prune))
        push!(marks,0); push!(resumes,nothing)
    end
    # Rigid-water CSVR bath as a side branch beside the step's force work (not on
    # pressure-event steps, whose cell scaling follows the bath, nor in recovery graphs)
    sidebath=rw_fast_path(run) && th isa CSVRData && !event && !split && !keep && !heun && resume==0
    event && (split || keep) && throw(ArgumentError(
        "Device pressure control does not support collision counting or the split BAOA family"))
    if split
        # B·A, ELL check | sample, O·A, ELL check | cluster decision (staged collisions)
        rebuild!(() -> (enqueue_ba!(run,th); features_after_position!(run); edecide()),:ell)
        rebuild!(() -> (features_position_sample!(run); enqueue_oa!(run,th); features_after_position!(run); edecide()),:ell)
        rebuild!(decide,:cluster)
    elseif keep && !heun
        rebuild!(() -> (enqueue_drift!(run;opts); edecide()),:ell)
        rebuild!(decide,:cluster)
    else
        # a pressure event scales the cell after the move and its constraints, before
        # the list decision (it requests a rebuild) and the forces of the step
        event && (heun && throw(ArgumentError("Device pressure control does not support Euler–Heun runs")))
        rebuild!(() -> (enqueue_drift!(run;csvr=!sidebath,pack_posq=self_pack,opts); event && enqueue_crescale!(run,b); dstep()),:cluster)   # Heun: the midpoint move
    end
    pruning!(pack(!heun))
    if heun
        midpoint_force=() -> begin
            pairs(false)()
            m=mesh(false); m===nothing || m()
            gather(false)()
            features_after_force!(run;energy=false)
        end
        final_move=() -> (enqueue_bd_step!(run,th); features_after_position!(run))
        if keep
            rebuild!(() -> (midpoint_force(); final_move(); edecide()),:ell)
            rebuild!(decide,:cluster)
        else
            rebuild!(() -> (midpoint_force(); final_move(); decide()),:cluster)
        end
        pruning!(pack(true))
    end
    after=length(sections)-1   # the final evaluation's cluster rebuild section
    if resume>0
        i=findfirst(==(resume),marks)
        i===nothing && error("Device engine recovery: no rebuild section $resume in this step")
        sections=[(resumes[i],sections[i][2],sections[i][3],sections[i][4]),sections[i+1:end]...]
        after-=i-1
    end
    empty_join=do_skip_scatter && opts.cc_skip_kick && !energy && !virial &&
               (!_has_mesh(b) || fast || do_hoist_kcopy) && (overlap_bonded || !has_bonded)
    join=empty_join ? nothing : () -> begin
        if early
            do_skip_scatter || scatter(energy;add=true)()
        else
            gather(energy)()
        end
        # the mesh's copy of the cluster order/perm changes only at a build: skip on fast steps,
        # hoist out of join when parallel early-gather is active, or guard on `counts[CL_BUILD] != 0`.
        if _has_mesh(b) && !fast && !do_hoist_kcopy
            _kcopy_mesh_order_perm!(b,known===:build)
        end
        overlap_bonded || features_after_force!(run;energy)
        energy && enqueue_virial_sample!(run,b)   # device pressure control: virial for the next event
        virial && !energy && enqueue_virial_trace_sample!(run,b)
        # Fold tail: the kick's last kernel advances the step counter when no after-kick work follows
        folded=enqueue_kick!(run;advance=quiet_after_kick(run,energy),
            report=energy || !csvr_lazy_report(run),opts)
        _features_after_kick!(run;energy,opts)
        folded || NL.advance_device_neighbor_step!(ws)
        if energy
            enqueue_observables!(run)
            run.sample_hook!==nothing && run.sample_hook()
        end
    end
    side=sidebath ? (() -> enqueue_rw_bath!(run)) : nothing
    exc_post=overlap_exc_post_build ? exc_pass : nothing
    return sections,pairs(energy;scattered=!early && !do_skip_scatter),mesh(energy;final=true),join,after,side,exc_post
end

# Keep per-particle Ekin current, but reduce full-step bath totals only on sampled
# steps and host boundaries. Capture this choice in Run: pressure control, constraints
# and other feature hooks retain eager reporting.
_csvr_lazy_report(cluster,thermostat,features)=cluster!==nothing &&
    cluster.barostat===nothing && thermostat isa CSVRData &&
    all(f->f isa MassFeature || f isa UnwrapFeature,features)
csvr_lazy_report(run)=run.csvr_lazy_report

# no after-kick kernels: no features, or only features without after-kick work
# (Unwrap/Mass/Bond/BondedTerms have none; RigidWater has none on fast-path non-energy steps)
quiet_after_kick(run,energy::Bool)=all(f->f isa RigidWaterFeature ? (rw_fast_path(run) && !energy) :
    f isa Union{UnwrapFeature,MassFeature,BondFeature,BondedTermsFeature},run.features)

"""Host-scheduled fixed list intervals: with `list_intervals` (nstlist a multiple of nstprune), the
rebuild/prune schedule follows the device step counter, and the host launches a `fast` graph without
list decisions or conditional nodes on the steps between scheduled ones."""
host_scheduled(run)=run.cluster!==nothing &&
    (nl=CP.engine_nstlist(run.cluster.eng); np=CP.engine_nstprune(run.cluster.eng); nl>0 && np>0 && nl%np==0) &&
    !any(needs_neighbors,run.features) && !(run.thermostat isa BrownianData && run.thermostat.midpoint)
"""Whether a launch at device step `device_step` of a host-scheduled run is a scheduled (decision) step."""
scheduled_step(run,device_step::Integer)=device_step%CP.engine_nstprune(run.cluster.eng)==0
"""Whether a scheduled launch at `device_step` of a host-scheduled run rebuilds the list."""
build_step(run,device_step::Integer)=device_step%CP.engine_nstlist(run.cluster.eng)==0
