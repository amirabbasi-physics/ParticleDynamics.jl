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

const _DUAL_MESH_HAS_PART = any(m -> :part in Base.kwarg_decl(m), methods(ES.dual_mesh_transform!))
_can_hidden_grid_clear(b::ClusterBackend) = _has_mesh(b) && (b.dual === nothing || _DUAL_MESH_HAS_PART)

function _mesh_clear!(b::ClusterBackend,r;geom=nothing)
    perm=b.perm; nsup=b.nsup
    if b.dual!==nothing
        _DUAL_MESH_HAS_PART && ES.dual_mesh_transform!(b.dual,b.solver,b.dsolver,r...,b.q,b.dw,false,b.spread_order;
                                                       geom,perm,nsup,virial=false,part=:clear)
        return nothing
    end
    b.solver===nothing || ES.mesh_transform!(b.solver,r...,b.q,false,b.spread_order;geom,perm,nsup,virial=false,part=:clear)
    b.dsolver===nothing || ES.mesh_transform!(b.dsolver,r...,b.dw,false,b.spread_order;geom,perm,nsup,virial=false,part=:clear)
    return nothing
end

# Mesh transforms (Coulomb, then dispersion) and gathers. With both meshes the dispersion gather adds
# to the Coulomb one (`set` applies to the first gather only) and adds its virial to the global one.
function _mesh_transform!(b::ClusterBackend,r,e::Bool,order;geom=nothing,virial::Bool=e,
                          precleared::Bool=false,part::Symbol=:all,posq=nothing,s6_slot=nothing,bc=nothing)
    perm=b.perm; nsup=b.nsup
    if b.dual!==nothing
        if part!==:all
            _DUAL_MESH_HAS_PART || throw(ArgumentError("Dual mesh does not support part=:$part"))
            return ES.dual_mesh_transform!(b.dual,b.solver,b.dsolver,r...,b.q,b.dw,e,order;geom,perm,nsup,virial,part,posq,s6_slot,bc)
        elseif precleared && _DUAL_MESH_HAS_PART
            ES.dual_mesh_transform!(b.dual,b.solver,b.dsolver,r...,b.q,b.dw,e,order;geom,perm,nsup,virial,part=:spread_only,posq,s6_slot,bc)
            return ES.dual_mesh_transform!(b.dual,b.solver,b.dsolver,r...,b.q,b.dw,e,order;geom,perm,nsup,virial,part=:fft)
        end
        return ES.dual_mesh_transform!(b.dual,b.solver,b.dsolver,r...,b.q,b.dw,e,order;geom,perm,nsup,virial,posq,s6_slot,bc)
    end
    if part!==:all
        b.solver===nothing || ES.mesh_transform!(b.solver,r...,b.q,e,order;geom,perm,nsup,virial,part,posq,bc)
        b.dsolver===nothing || ES.mesh_transform!(b.dsolver,r...,b.dw,e,order;geom,perm,nsup,virial,part,posq,s6_slot,bc)
        return nothing
    elseif precleared
        if b.solver!==nothing
            ES.mesh_transform!(b.solver,r...,b.q,e,order;geom,perm,nsup,virial,part=:spread_only,posq,bc)
            ES.mesh_transform!(b.solver,r...,b.q,e,order;geom,perm,nsup,virial,part=:fft)
        end
        if b.dsolver!==nothing
            ES.mesh_transform!(b.dsolver,r...,b.dw,e,order;geom,perm,nsup,virial,part=:spread_only,posq,s6_slot,bc)
            ES.mesh_transform!(b.dsolver,r...,b.dw,e,order;geom,perm,nsup,virial,part=:fft)
        end
        return nothing
    end
    b.solver===nothing || ES.mesh_transform!(b.solver,r...,b.q,e,order;geom,perm,nsup,virial,posq,bc)
    b.dsolver===nothing || ES.mesh_transform!(b.dsolver,r...,b.dw,e,order;geom,perm,nsup,virial,posq,s6_slot,bc)
    return nothing
end
function _mesh_gather!(b::ClusterBackend,r,f,energy,e::Bool,order;geom=nothing,set::Bool=false,
                       posq=nothing,s6_slot=nothing,bc=nothing,f_scale::Real=1,launch::Bool=true)
    perm=b.perm; nsup=b.nsup
    b.dual===nothing || return ES.dual_mesh_gather!(b.dual,b.solver,b.dsolver,r...,b.q,b.dw,f...,energy,b.Vglobal,e,order;
                                                    geom,set,perm,nsup,posq,s6_slot,bc,f_scale,launch)
    b.solver===nothing || ES.mesh_gather!(b.solver,r...,b.q,f...,energy,b.Vglobal,e,order;geom,set,perm,nsup,posq,bc,f_scale,launch)
    b.dsolver===nothing || ES.mesh_gather!(b.dsolver,r...,b.dw,f...,energy,b.Vglobal,e,order;geom,
                                           set=set && b.solver===nothing,add_virial=b.solver!==nothing,perm,nsup,posq,s6_slot,bc,f_scale,launch)
    return nothing
end

function _respa_zero3_kernel!(ax,ay,az)
    i=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    if i<=length(ax)
        z=zero(eltype(ax))
        @inbounds begin
            ax[i]=z; ay[i]=z; az[i]=z
        end
    end
    return nothing
end

function _respa_axpy3_kernel!(fx,fy,fz,sx,sy,sz,alpha::T) where {T}
    i=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    if i<=length(fx)
        @inbounds begin
            fx[i]=muladd(alpha,sx[i],fx[i])
            fy[i]=muladd(alpha,sy[i],fy[i])
            fz[i]=muladd(alpha,sz[i],fz[i])
        end
    end
    return nothing
end

function _enqueue_respa_zero3!(ws,fs::NTuple{3,CuVector{T}};launch::Bool=true,guarded::Bool=true) where {T}
    N=length(fs[1]); N==0 && return nothing
    bl=cld(N,256)
    if guarded
        k=@cuda launch=false NL._device_if_valid!(ws.state,_respa_zero3_kernel!,fs...)
        launch && k(ws.state,_respa_zero3_kernel!,fs...;threads=256,blocks=bl)
    else
        k=@cuda launch=false _respa_zero3_kernel!(fs...)
        launch && k(fs...;threads=256,blocks=bl)
    end
    return nothing
end

function _enqueue_respa_axpy3!(ws,f::NTuple{3,CuVector{T}},fs::NTuple{3,CuVector{T}},alpha::T;
                               launch::Bool=true,guarded::Bool=true) where {T}
    N=length(f[1]); N==0 && return nothing
    bl=cld(N,256)
    if guarded
        k=@cuda launch=false NL._device_if_valid!(ws.state,_respa_axpy3_kernel!,f...,fs...,alpha)
        launch && k(ws.state,_respa_axpy3_kernel!,f...,fs...,alpha;threads=256,blocks=bl)
    else
        k=@cuda launch=false _respa_axpy3_kernel!(f...,fs...,alpha)
        launch && k(f...,fs...,alpha;threads=256,blocks=bl)
    end
    return nothing
end

function _compile_respa_kernels!(run,b::ClusterBackend)
    _respa_active(b) || return nothing
    T=eltype(run.f[1]); ws=run.neighbors; r=run.r; geom=ws.geom; M=b.mts_interval
    _enqueue_respa_zero3!(ws,b.f_slow;launch=false,guarded=true)
    _enqueue_respa_axpy3!(ws,run.f,b.f_slow,one(T);launch=false,guarded=true)
    L=b.eng.list
    pq_pairs=CP._use_f32_shift_active(b.eng) ?
        ((nothing,nothing,nothing),(L.posq,b.eng.dispersion ? L.s6 : nothing,(L.sbcx,L.sbcy,L.sbcz))) : ((nothing,nothing,nothing),)
    sets=_gather_sets(b) ? (false,true) : (false,)
    for (pq,s6,bcv) in pq_pairs, sc in (1,M), st in sets, en in (false,true)
        _mesh_gather!(b,r,run.f,run.energy,en,b.order;geom,set=st,posq=pq,s6_slot=s6,bc=bcv,f_scale=sc,launch=false)
    end
    return nothing
end

function _respa_sync_f_slow_after_mc!(run,b::ClusterBackend)
    _respa_active(b) || return nothing
    r=run.r; geom=run.neighbors.geom
    _mesh_transform!(b,r,false,b.spread_order;geom,virial=false)
    if _gather_sets(b)
        _mesh_gather!(b,r,b.f_slow,run.energy,false,b.order;geom,set=true)
    else
        _enqueue_respa_zero3!(run.neighbors,b.f_slow;guarded=false)
        _mesh_gather!(b,r,b.f_slow,run.energy,false,b.order;geom,set=false)
    end
    b.respa_phase=0
    return nothing
end
_gather_sets(b::ClusterBackend)=b.solver===nothing || ES.gather_sets(b.solver)
function _mesh_can_split_mc(b::ClusterBackend)
    if b.dual !== nothing
        return b.dual.use_compact_fft && b.dual.compact_fft !== nothing
    end
    ok_q = b.solver === nothing || (!ES.is_ik(b.solver) && b.solver.compact_fft && b.solver.ws.compact_fft !== nothing)
    ok_d = b.dsolver === nothing || (b.dsolver.compact_fft && b.dsolver.ws.compact_fft !== nothing)
    return ok_q && ok_d
end
function _mesh_z_fwd_energy!(b::ClusterBackend; Gq=nothing, Gd=nothing)
    if b.dual !== nothing
        g_q = Gq === nothing ? b.solver.ws.G : Gq
        g_d = Gd === nothing ? b.dsolver.ws.G : Gd
        ES._compact_fft_z_fwd_energy_dual!(b.dual.compact_fft, b.dual.spec2_flat,
                                           g_q, b.solver.ws.Vc, g_d, b.dsolver.ws.Vc, b.dual.acc, true; virial=false)
        return nothing
    end
    if b.solver !== nothing
        g_q = Gq === nothing ? b.solver.ws.G : Gq
        ES._compact_fft_z_fwd_energy!(b.solver.ws.compact_fft, b.solver.ws.spec_flat,
                                      g_q, b.solver.ws.Vc, b.solver.ws.acc, true; virial=false)
    end
    if b.dsolver !== nothing
        g_d = Gd === nothing ? b.dsolver.ws.G : Gd
        ES._compact_fft_z_fwd_energy!(b.dsolver.ws.compact_fft, b.dsolver.ws.spec_flat,
                                      g_d, b.dsolver.ws.Vc, b.dsolver.ws.acc, true; virial=false)
    end
    return nothing
end
function _mesh_bwd_from_spec!(b::ClusterBackend; Gq=nothing, Gd=nothing)
    if b.dual !== nothing
        g_q = Gq === nothing ? b.solver.ws.G : Gq
        g_d = Gd === nothing ? b.dsolver.ws.G : Gd
        ES._compact_fft_bwd_from_spec_dual!(b.dual.compact_fft, b.dual.grid2_flat, b.dual.spec2_flat, g_q, g_d)
        return nothing
    end
    if b.solver !== nothing
        g_q = Gq === nothing ? b.solver.ws.G : Gq
        ES._compact_fft_bwd_from_spec!(b.solver.ws.compact_fft, b.solver.ws.grid_flat, b.solver.ws.spec_flat, g_q)
    end
    if b.dsolver !== nothing
        g_d = Gd === nothing ? b.dsolver.ws.G : Gd
        ES._compact_fft_bwd_from_spec!(b.dsolver.ws.compact_fft, b.dsolver.ws.grid_flat, b.dsolver.ws.spec_flat, g_d)
    end
    return nothing
end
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
        while CP.ensure_capacity!(L)
            CP.enqueue_build!(eng,r...)
            while CP.ensure_capacity!(L)
                CP.enqueue_build!(eng,r...)
            end
            _validate_static_14!(b)
            CP._pack!(eng,r...,b.q,b.typ)
            CP.enqueue_prune!(eng,r...;mark=true)
        end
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
        if _respa_active(b)
            if !energy && _gather_sets(b)
                _mesh_gather!(b,r,b.f_slow,run.energy,false,order;geom=run.neighbors.geom,set=true)
            else
                _enqueue_respa_zero3!(run.neighbors,b.f_slow;guarded=false)
                _mesh_gather!(b,r,b.f_slow,run.energy,energy,order;geom=run.neighbors.geom,set=false)
            end
            _enqueue_respa_axpy3!(run.neighbors,run.f,b.f_slow,one(eltype(run.f[1]));guarded=false)
        else
            _mesh_gather!(b,r,run.f,run.energy,energy,order;geom=run.neighbors.geom)
        end
    end
    b.respa_phase=0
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
function _cluster_scatter_fuse_mode(run,b::ClusterBackend;skip_mesh::Bool=false)
    eng=b.eng
    in_rlist=_exclusions_within_rlist(run,b)
    need_coul,need_lj=_has_active_exceptions(eng,b.q,in_rlist)
    has_exc=need_coul || need_lj
    if _has_mesh(b) && !skip_mesh
        (_gather_sets(b) && engine_config().mesh_parallel) ? 1 : 0
    else
        has_bonded=any(f->f isa Union{BondFeature,BondedTermsFeature},run.features)
        if !has_bonded && !has_exc
            return 2
        elseif engine_config().mesh_parallel && !any(f->f isa ExternalPotentialFeature,run.features)
            return 1
        end
        return 0
    end
end

function cluster_step_parts(run,b::ClusterBackend;energy::Bool,resume::Integer=0,event::Bool=false,virial::Bool=false,
                            fast::Bool=false,known::Symbol=:none,allow_exc_post::Bool=false,
                            skip_pack::Bool=false,skip_drift::Bool=false,skip_scatter::Bool=false,
                            hoist_kcopy::Bool=false,precleared::Bool=false,split_mesh_post::Bool=false,
                            split_crescale_infl::Bool=false,respa_role::Symbol=:none,
                            opts::StepCaptureOpts=DEFAULT_CAPTURE_OPTS,prune_no_build::Bool=false)
    eng=b.eng; L=eng.list; ws=run.neighbors; r=run.r; th=run.thermostat
    heun=th isa BrownianData && th.midpoint
    respa_role in (:none,:first,:mid,:internal_outer,:last) ||
        throw(ArgumentError("Unknown respa_role: :$respa_role"))
    is_respa=respa_role!==:none && _respa_active(b)
    M=is_respa ? b.mts_interval : 1
    inner_step=is_respa && (respa_role===:first || respa_role===:mid)
    outer_int=is_respa && respa_role===:internal_outer
    do_mesh=_has_mesh(b) && (!inner_step || energy || virial)
    save_f_slow=is_respa && do_mesh && !outer_int
    inner_mesh_only=inner_step && do_mesh
    mesh_f_scale=outer_int ? M : 1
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
    no_build=fast || (prune_no_build && known===:prune)
    # Fused posq packing: on non-build Float32 cluster steps where the integrator already wrote L.posq,
    # omit the separate `_pack_posq_f32_kernel!` launch and repack only inside a conditional build.
    self_pack=!skip_drift && !skip_pack && rw_fast_path(run) && _can_fuse_posq(run,b) && _rw_self_pack_ok(run) && !event && !heun && !keep && resume==0 && known!==:build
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
    dstep=no_build ? (() -> nothing) : d0
    edecide=() -> decide_policy!(ws,r,Val(run.rebuild_policy))
    build(k)=() -> begin
        NL.mark_section!(ws,k)
        CP.enqueue_build!(eng,r...)
        CP._pack_static!(eng,b.q,b.typ)
        do_skip_pack && CP._pack_coords!(eng,r...,b.q)
        !do_mesh && _has_mesh(b) && _kcopy_mesh_order_perm!(b,true)
        _validate_static_14!(b)
        @cuda threads=1 blocks=1 _cluster_error_kernel!(ws.state,L.counts,Int64(0))
        features_after_rebuild!(run)
    end
    ebuild(k)=() -> (NL.mark_section!(ws,k); enqueue_rebuild!(run;reorder=false))
    pack(sample::Bool)=() -> begin
        sample && features_position_sample!(run)   # physical positions only (not the Heun midpoint)
        do_skip_pack || CP._pack_coords!(eng,r...,b.q)
    end
    prune(sec::Int)=() -> (CP.enqueue_prune!(eng,r...); @cuda threads=1 blocks=1 _cluster_error_kernel!(ws.state,L.counts,Int64(sec)))
    # virial: a barostat sampling step accumulates only the virial trace Σ r·f of the
    # pairs (one register per thread) instead of energies and per-particle virial tensors.
    # Early gather: the final mesh gather writes the forces in the parallel node, beside the
    # pair pass; the pair scatter (in the join) adds to them.
    in_rlist=_exclusions_within_rlist(run,b)
    need_coul,need_lj=_has_active_exceptions(eng,b.q,in_rlist)
    has_exc=need_coul || need_lj
    early=do_mesh && _gather_sets(b) && !save_f_slow
    early_slow=save_f_slow && _gather_sets(b) && !energy
    early_any=early || early_slow
    overlap_ok=early && !energy && !virial && !heun && !keep && resume==0 && engine_config().mesh_parallel
    has_bonded=any(f->f isa Union{BondFeature,BondedTermsFeature},run.features)
    inner_fused_bio=skip_scatter && !do_mesh && (has_bonded || has_exc) && !energy && !virial && !event &&
                    !heun && !keep && resume==0 && engine_config().mesh_parallel &&
                    !any(f->f isa ExternalPotentialFeature,run.features) &&
                    (!has_exc || no_build || allow_exc_post)
    overlap_bonded=overlap_ok || inner_fused_bio
    overlap_exc_inline=(overlap_ok || inner_fused_bio) && no_build && has_exc
    overlap_exc_post_build=(overlap_ok || inner_fused_bio) && !no_build && has_exc && allow_exc_post
    do_skip_scatter=skip_scatter && !save_f_slow && !energy && !virial && !heun && !keep && resume==0 &&
                    (overlap_ok || inner_fused_bio || (!do_mesh && !has_bonded && !has_exc))
    do_hoist_kcopy=hoist_kcopy && do_mesh && !no_build && early_any && !heun && !keep && resume==0 &&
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
    # Coalesced LDG.128 L.posq + LDG.32 L.s6 direct mesh input on race-free fast steps
    # where L.posq is already freshly packed before Mesh forks and L.perm == b.perm is immutable.
    use_posq_mesh=no_build && do_skip_pack && CP._use_f32_shift_active(eng) && !event && !heun && !keep && resume==0
    m_posq=use_posq_mesh ? L.posq : nothing
    m_s6=(use_posq_mesh && eng.dispersion) ? L.s6 : nothing
    m_bc=use_posq_mesh ? (L.sbcx,L.sbcy,L.sbcz) : nothing
    # the mesh virial of a trace step: the solve's energy/virial reduction, stored as the global virial
    gather(e::Bool;set::Bool=false)=() -> (do_mesh && begin
        if save_f_slow
            set || _enqueue_respa_zero3!(ws,b.f_slow)
            _mesh_gather!(b,r,b.f_slow,run.energy,e,b.order;geom,set,posq=m_posq,s6_slot=m_s6,bc=m_bc)
        else
            _mesh_gather!(b,r,run.f,run.energy,e,b.order;geom,set,posq=m_posq,s6_slot=m_s6,bc=m_bc,f_scale=mesh_f_scale)
        end
        (virial && !e) && _store_trace_virial!(b;geom)
    end; nothing)
    transform(e::Bool)=() -> _mesh_transform!(b,r,e || virial,b.spread_order;geom,precleared,posq=m_posq,s6_slot=m_s6,bc=m_bc)
    mesh_post_fn=(overlap_bonded || overlap_exc_inline) ? (() -> begin
        overlap_bonded && features_after_force!(run;energy=false)
        overlap_exc_inline && exc_pass()
        nothing
    end) : nothing
    function mesh(e::Bool;final::Bool=false)
        if !do_mesh
            return (final && inner_fused_bio) ? (() -> begin
                _enqueue_respa_zero3!(ws,run.f)
                mesh_post_fn===nothing || mesh_post_fn()
                nothing
            end) : nothing
        end
        (final && early_any) || return transform(e)
        if split_crescale_infl && event && _can_hidden_grid_clear(b)
            # Overlap Spread + XY_fwd (`:pre_solve`) with `device_influence!`; join at Z-solve (`:post_solve`).
            sp_fn=() -> _mesh_transform!(b,r,e || virial,b.spread_order;geom,part=:pre_solve)
            fg_fn=() -> (_mesh_transform!(b,r,e || virial,b.spread_order;geom,part=:post_solve); gather(e;set=true)(); nothing)
            return (sp_fn,fg_fn,mesh_post_fn)
        elseif split_mesh_post
            tg_fn=() -> (transform(e)(); gather(e;set=true)(); nothing)
            return (tg_fn,mesh_post_fn)
        end
        return () -> begin
            transform(e)()
            gather(e;set=true)()
            mesh_post_fn===nothing || mesh_post_fn()
            nothing
        end
    end
    # Rebuild sections are numbered k = 1, 2, … in step order (marked on the device), so
    # capacity recovery resumes at the failed one: a cluster section from its decision,
    # an ELL section from its re-armed request.
    sections=Any[]; marks=Int[]; resumes=Any[]
    function rebuild!(prefix,kind)
        n=count(!iszero,marks)+1
        if kind===:cluster   # fast / internal-prune steps: no decision, no conditional body
            push!(sections,(prefix,known===:build ? nothing : L.counts,CP.CL_BUILD,no_build ? nothing : build(n)))
            push!(resumes,decide)
        else
            push!(sections,(prefix,ws.state,NL.DN_REQUEST,ebuild(n))); push!(resumes,() -> nothing)
        end
        push!(marks,n)
    end
    pruning!(prefix)=begin
        sec=max(count(!iszero,marks),1)
        push!(sections,(prefix,known===:none ? L.counts : nothing,CP.CL_PRUNE,fast ? nothing : prune(sec)))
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
        cr_infl=!(split_crescale_infl && do_mesh && b.barostat isa DeviceCRescale)
        rebuild!(() -> (enqueue_drift!(run;csvr=!sidebath,pack_posq=self_pack,opts); (skip_drift && event && rw_fast_path(run) && th isa CSVRData) && enqueue_rw_bath!(run); event && enqueue_crescale!(run,b;influence=cr_infl); dstep()),:cluster)   # Heun: the midpoint move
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
    empty_join=do_skip_scatter && opts.cc_skip_kick && !save_f_slow && !energy && !virial &&
               (!do_mesh || no_build || do_hoist_kcopy) && (overlap_bonded || !has_bonded)
    T=eltype(run.f[1])
    join=empty_join ? nothing : () -> begin
        if early
            do_skip_scatter || scatter(energy;add=true)()
        elseif do_mesh && !early_slow
            gather(energy)()
        end
        # the mesh's copy of the cluster order/perm changes only at a build: skip on fast/internal-prune steps,
        # hoist out of join when parallel early-gather is active, or guard on `counts[CL_BUILD] != 0`.
        if do_mesh && !no_build && !do_hoist_kcopy
            _kcopy_mesh_order_perm!(b,known===:build)
        end
        overlap_bonded || features_after_force!(run;energy)
        if save_f_slow
            has_vir_obs=(energy || virial) && _has_barostat(run)
            if inner_mesh_only
                if has_vir_obs
                    _enqueue_respa_axpy3!(ws,run.f,b.f_slow,one(T))
                    energy && enqueue_virial_sample!(run,b)
                    virial && !energy && enqueue_virial_trace_sample!(run,b)
                    _enqueue_respa_axpy3!(ws,run.f,b.f_slow,-one(T))
                end
            else
                if has_vir_obs
                    _enqueue_respa_axpy3!(ws,run.f,b.f_slow,one(T))
                    energy && enqueue_virial_sample!(run,b)
                    virial && !energy && enqueue_virial_trace_sample!(run,b)
                    _enqueue_respa_axpy3!(ws,run.f,b.f_slow,T(M-1))
                else
                    _enqueue_respa_axpy3!(ws,run.f,b.f_slow,T(M))
                end
            end
        else
            energy && enqueue_virial_sample!(run,b)   # device pressure control: virial for the next event
            virial && !energy && enqueue_virial_trace_sample!(run,b)
        end
        # Fold tail: the kick's last kernel advances the step counter when no after-kick work follows
        folded=enqueue_kick!(run;advance=quiet_after_kick(run,energy),
            report=energy || !csvr_lazy_report(run),opts)
        _features_after_kick!(run;energy,opts)
        folded || NL.advance_device_neighbor_step!(ws)
        if energy
            if save_f_slow
                if inner_mesh_only
                    _enqueue_respa_axpy3!(ws,run.f,b.f_slow,one(T))
                    enqueue_observables!(run)
                    run.sample_hook!==nothing && run.sample_hook()
                    _enqueue_respa_axpy3!(ws,run.f,b.f_slow,-one(T))
                else
                    _enqueue_respa_axpy3!(ws,run.f,b.f_slow,T(-(M-1)))
                    enqueue_observables!(run)
                    run.sample_hook!==nothing && run.sample_hook()
                end
            else
                enqueue_observables!(run)
                run.sample_hook!==nothing && run.sample_hook()
            end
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
