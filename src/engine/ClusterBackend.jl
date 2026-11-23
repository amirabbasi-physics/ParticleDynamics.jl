# Included in ParticleDynamics.DeviceEngine. Cluster-pair backend. A run with a
# `ClusterBackend` takes its short-range forces from `ClusterPairs` (Lennard-Jones and
# the real-space Coulomb term, exclusions and scaled pairs included) and, when the
# state carries an electrostatics solver, its long-range forces from the mesh. The
# engine's ELL workspace stays the run's control block (step counter, validity,
# latched errors, capacity sections); its list is never built.
#
# One step (`cluster_step_parts`), as flag-conditional graph sections:
#   drift → device decide │ [rebuild, error → control block] │ position sample, pack
#   │ [pruning pass] │ plain pass, scatter │ ‖ mesh transform (after the drift) │
#   gather, after-force features, kick, step counter, observables
# A cluster outer-list overflow stops the step like an ELL overflow: the control block
# latches DN_CAPACITY_ERROR with the required entries, later integration kernels do
# nothing, and the boundary grows the list and replays (`_recover_cluster!`).

const CP = ClusterPairs
const ES = Electrostatics

mutable struct ClusterBackend
    eng::Any        # CP.ClusterPairEngine (shared with the state: `st.cluster`)
    solver::Any     # ES.ElectrostaticsSolver or nothing
    q::Any          # charges, or nothing
    typ::Any        # type ids
    order::Any      # mesh gather traversal order (copy of the cluster order; see cluster_step_parts)
    spread_order::Any # mesh spread traversal order (coprime stride when grid fits L2, else `order`)
    perm::Any       # snapshot of `eng.list.perm` for race-free parallel super-cluster SMEM spread
    nsup::Any       # 1-element device snapshot of `eng.list.counts[CL_NS]`
    Vglobal::Any    # mesh global virial (st.virial_global), or nothing
    barostat::Any   # DeviceCRescale (device-resident pressure control), or nothing
    dsolver::Any    # ES.DispersionSolver (1/r⁶ lattice dispersion), or nothing
    dw::Any         # device per-particle √c6 weights (SC.TypeWeights), or nothing
    dual::Any       # ES.DualMeshWorkspace: Coulomb and dispersion share mesh and stencil (one fused
                    # spread, one batched FFT pair, one gather), or nothing
    ex_in_rlist::Int8 # cached: -1 unchecked, 0 false, 1 all exclusions strictly inside rlist
end

"""Fuse the Coulomb and dispersion meshes when both solvers use the same mesh and window
(`DUAL_MESH[]`, default on); otherwise they run one after the other."""
const DUAL_MESH=Ref(true)
"""Overlap bonded forces and 1-4 exceptions onto the parallel Mesh branch right after
`_mesh_gather!(set=true)` on non-energy, non-virial steps (`MESH_OVERLAP_BONDED[]`, default on)."""
const MESH_OVERLAP_BONDED=Ref(true)
"""Super-cluster shared-memory tile spread (alias of `Electrostatics.SPREAD_SMEM`)."""
const SPREAD_SMEM=ES.SPREAD_SMEM
"""Super-cluster shared-memory tile gather (alias of `Electrostatics.GATHER_SMEM`)."""
const GATHER_SMEM=ES.GATHER_SMEM

function _mesh_grid_bytes(solver,dsolver,dual)
    dual!==nothing && return 2*prod(dual.mesh)*sizeof(eltype(dual.grid2))
    qb=solver===nothing ? 0 : prod(solver.ws.mesh)*sizeof(eltype(solver.ws.grid))
    db=dsolver===nothing ? 0 : prod(dsolver.ws.mesh)*sizeof(eltype(dsolver.ws.grid))
    return max(qb,db)
end

function ClusterBackend(eng,solver,q,typ,Vglobal;barostat=nothing,dsolver=nothing,dw=nothing)
    meshed=solver!==nothing || dsolver!==nothing
    order=meshed ? copy(CP.mesh_order(eng)) : nothing
    perm=meshed ? copy(CP.mesh_perm(eng)) : nothing
    nsup=meshed ? CUDA.zeros(Int32,1) : nothing
    dual=(DUAL_MESH[] && solver!==nothing && dsolver!==nothing && q!==nothing &&
          ES.dual_mesh_compatible(solver,dsolver)) ? ES.get_dual_workspace(solver,dsolver) : nothing
    spread_order=if order===nothing
        nothing
    else
        gb=_mesh_grid_bytes(solver,dsolver,dual)
        (SPREAD_STRIDE[] && length(order)>2 && gb<=SPREAD_STRIDE_BYTES) ?
            CuArray(_spread_order(length(order),gb)) : order
    end
    return ClusterBackend(eng,solver,q,typ,order,spread_order,perm,nsup,Vglobal,barostat,dsolver,dw,dual,Int8(-1))
end

_has_mesh(b::ClusterBackend)=b.solver!==nothing || b.dsolver!==nothing

# Check once (cached on `b.ex_in_rlist`) whether every excluded pair belongs to a rigid water
# triangle strictly inside `L.rlist`, guaranteeing zero out-of-list exception entries when
# `n_coul_nz == 0` / `n_lj_nz == 0`.
function _exclusions_within_rlist(run,b::ClusterBackend)
    b.ex_in_rlist>=Int8(0) && return b.ex_in_rlist==Int8(1)
    eng=b.eng
    if eng isa CP.CellMatrixEngine
        b.ex_in_rlist=Int8(1)
        return true
    end
    L=eng.list
    if eng.exo===nothing || L.npmax==0
        b.ex_in_rlist=Int8(1)
        return true
    end
    if eng.n_coul_nz>Int32(0) && eng.n_lj_nz>Int32(0)
        b.ex_in_rlist=Int8(0)
        return false
    end
    i_rw=findfirst(f->f isa RigidWaterFeature,run.features)
    if i_rw===nothing
        b.ex_in_rlist=Int8(0)
        return false
    end
    w=run.features[i_rw].ws
    nw=length(w.atoms)
    max_edge=sqrt(maximum(w.lengths2_f64))
    if !(max_edge<0.5*Float64(L.rlist)) || L.npmax!=6*nw
        b.ex_in_rlist=Int8(0)
        return false
    end
    atoms_h=Array(w.atoms)
    mol_of=zeros(Int32,L.N)
    @inbounds for (m,t) in enumerate(atoms_h)
        mol_of[t[1]]=Int32(m); mol_of[t[2]]=Int32(m); mol_of[t[3]]=Int32(m)
    end
    exo_h=Array(eng.exo); exj_h=Array(eng.exj)
    ok=true
    @inbounds for i in 1:L.N
        mi=mol_of[i]
        p0=Int(exo_h[i]); p1=Int(exo_h[i+1])-1
        if p0<=p1
            if mi==Int32(0)
                ok=false; break
            end
            for p in p0:p1
                if mol_of[Int(exj_h[p])]!=mi
                    ok=false; break
                end
            end
            ok || break
        end
    end
    b.ex_in_rlist=ok ? Int8(1) : Int8(0)
    return ok
end

@inline function _has_active_exceptions(eng::CP.ClusterPairEngine,q,in_rlist::Bool)
    L=eng.list
    charged=eng.coulomb && q!==nothing
    need_coul=charged && L.npmax>0 && (eng.n_coul_nz>Int32(0) || !in_rlist)
    need_lj=eng.lj_excluded && eng.ljk!=CP.LJ_NONE && L.npmax>0 &&
            (eng.n_lj_nz>Int32(0) || (eng.dispersion && !in_rlist))
    return need_coul,need_lj
end

@inline function _has_active_exceptions(cm::CP.CellMatrixEngine,q,::Bool)
    charged=cm.coulomb && q!==nothing
    return (charged && cm.n_waters>0), (cm.n_sol_atoms>0)
end

function _enqueue_scatter_only!(eng::CP.ClusterPairEngine{T},rx,ry,rz,q,fx,fy,fz,Epot,V,
                                compute_energy::Bool;add::Bool=false) where {T}
    L=eng.list
    th,bl=CP._launch1(L.nslot)
    charged=eng.coulomb && q!==nothing
    @cuda threads=th blocks=bl CP._scatter_kernel!(fx,fy,fz,Epot,V,CP._slot_forces(eng),eng.Ec,eng.Vc,L.perm,
                                                   charged ? q : L.qs,T(0.5)*eng.coul.C*eng.selfc,
                                                   Val(compute_energy),Val(charged),Val(add),
                                                   L.s6,T(0.5)*eng.dselfc,Val(eng.dispersion))
    return nothing
end

function _enqueue_scatter_only!(cm::CP.CellMatrixEngine,rx,ry,rz,q,fx,fy,fz,Epot,V,
                                compute_energy::Bool;add::Bool=false)
    CP.enqueue_unsort_scatter!(cm,rx,ry,rz,q,fx,fy,fz,Epot,V,compute_energy ? Val(:full) : Val(:none);add)
    return nothing
end

function _enqueue_exceptions!(eng::CP.ClusterPairEngine{T},rx,ry,rz,q,typ,fx,fy,fz,Epot,V,
                              compute_energy::Bool;trace::Bool=false,in_rlist::Bool=false) where {T}
    L=eng.list
    charged=eng.coulomb && q!==nothing
    need_coul,need_lj=_has_active_exceptions(eng,q,in_rlist)
    if need_coul
        th,bl=CP._launch1(min(L.npmax,max(Int(eng.n_coul_nz),256)))
        @cuda threads=th blocks=bl CP._scaled_pairs_kernel!(fx,fy,fz,Epot,V,L.pi,L.pj,L.pc,rx,ry,rz,q,
                                                            eng.coul.C,L.geom,L.counts,Val(compute_energy),
                                                            trace ? eng.vtrace : nothing)
    end
    c=eng.corrections
    if need_lj
        th,bl=CP._launch1(min(L.npmax,max(Int(eng.n_lj_nz),256)))
        typ_arr=c!==nothing ? c.typ : L.ones
        ljk_restore=eng.ljk==CP.LJ_LB_SHARED ? CP.LJ_TABLE_GLOBAL : eng.ljk
        @cuda threads=th blocks=bl CP._lj_restore_kernel!(fx,fy,fz,Epot,V,
                                                          L.lji,L.ljj,L.ljs,L.ljin,rx,ry,rz,
                                                          typ_arr,eng.s6t,eng.ljp,eng.ntypes,L.geom,L.counts,
                                                          eng.disp,eng.ljsw,Val(ljk_restore),Val(compute_energy),
                                                          Val(eng.dispersion),trace ? eng.vtrace : nothing)
    end
    if c!==nothing && compute_energy && charged && c.coul_shift!==nothing && eng.coul.eshift!=zero(T)
        th,bl=CP._launch1(length(c.coul_shift[1]))
        @cuda threads=th blocks=bl CP._coulomb_shift_kernel!(Epot,c.coul_shift...,rx,ry,rz,q,eng.coul.C,
                                                             eng.coul.rc2,eng.coul.eshift,L.geom,L.counts)
    end
    return nothing
end

function _enqueue_exceptions!(cm::CP.CellMatrixEngine,rx,ry,rz,q,typ,fx,fy,fz,Epot,V,
                              compute_energy::Bool;trace::Bool=false,in_rlist::Bool=false)
    CP.enqueue_exclusions!(cm,rx,ry,rz,q,typ,fx,fy,fz,Epot,V,compute_energy ? Val(:full) : Val(:none);trace)
    return nothing
end

function _copy_mesh_perm_kernel!(dst_perm,src_perm,dst_nsup,src_nsup,nsup_idx::Int32)
    i=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    @inbounds begin
        i==Int32(1) && (dst_nsup[1]=src_nsup[nsup_idx])
        i<=length(dst_perm) && (dst_perm[i]=src_perm[i])
    end
    return nothing
end
function _kcopy_mesh_perm!(b::ClusterBackend)
    src_perm=CP.mesh_perm(b.eng)
    src_nsup,nsup_idx=CP.mesh_nsup_src(b.eng)
    n=max(length(b.perm),1)
    @cuda threads=256 blocks=cld(n,256) _copy_mesh_perm_kernel!(b.perm,src_perm,b.nsup,src_nsup,Int32(nsup_idx))
    return nothing
end
function _sync_mesh_perm!(b::ClusterBackend)
    _has_mesh(b) || return nothing
    src_perm=CP.mesh_perm(b.eng)
    if b.perm===nothing || length(b.perm)!=length(src_perm)
        b.perm===nothing || (CUDA.synchronize(); CUDA.unsafe_free!(b.perm))
        b.perm=copy(src_perm)
    end
    b.nsup===nothing && (b.nsup=CUDA.zeros(Int32,1))
    _kcopy_mesh_perm!(b)
    return nothing
end

# Mesh transforms (Coulomb, then dispersion) and gathers. With both meshes the dispersion gather adds
# to the Coulomb one (`set` applies to the first gather only) and adds its virial to the global one.
function _mesh_transform!(b::ClusterBackend,r,e::Bool,order;geom=nothing,virial::Bool=e)
    perm=ES.SPREAD_SMEM[] ? b.perm : nothing
    nsup=ES.SPREAD_SMEM[] ? b.nsup : nothing
    b.dual===nothing || return ES.dual_mesh_transform!(b.dual,b.solver,b.dsolver,r...,b.q,b.dw,e,order;geom,perm,nsup,virial)
    b.solver===nothing || ES.mesh_transform!(b.solver,r...,b.q,e,order;geom,perm,nsup,virial)
    b.dsolver===nothing || ES.mesh_transform!(b.dsolver,r...,b.dw,e,order;geom,perm,nsup,virial)
    return nothing
end
function _mesh_gather!(b::ClusterBackend,r,f,energy,e::Bool,order;geom=nothing,set::Bool=false)
    perm=ES.GATHER_SMEM[] ? b.perm : nothing
    nsup=ES.GATHER_SMEM[] ? b.nsup : nothing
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

function _cluster_error_kernel!(state,counts)
    @inbounds begin
        state[NL.DN_ERROR]!=Int64(0) && return nothing
        err=counts[CP.CL_ERR]
        if err==CP.CL_ERR_CAPACITY || err==CP.CL_ERR_BAND_CROSS
            state[NL.DN_ERROR]=NL.DN_CAPACITY_ERROR
            state[NL.DN_VALID]=0
            state[NL.DN_REQUIRED]=Int64(counts[CP.CL_REQ])
        elseif err!=Int32(0)
            state[NL.DN_ERROR]=NL.DN_COORDINATE_ERROR
            state[NL.DN_VALID]=0
        end
    end
    return nothing
end
function _control_valid_kernel!(state)
    @inbounds begin state[NL.DN_ERROR]=0; state[NL.DN_VALID]=1; state[NL.DN_REQUEST]=0 end
    return nothing
end
"""Mark the control block valid (construction, recovery): cluster runs build no ELL list."""
control_valid!(ws)=(@cuda threads=1 blocks=1 _control_valid_kernel!(ws.state); nothing)

"""Short- and long-range forces at the current coordinates, eager (construction,
evaluation outside `step!`): the device decision is read back, the outer list grows
here if it overflowed. Ends with forces (energies, virials) in the run's buffers."""
function cluster_forces!(run,b::ClusterBackend;energy::Bool=false)
    eng=b.eng; r=run.r
    if eng isa CP.CellMatrixEngine
        CP.enqueue_prepare!(eng,r...,b.q,b.typ)
        while CP.ensure_capacity!(eng)
            CP.enqueue_prepare!(eng,r...,b.q,b.typ)
        end
        CP.compute_forces!(eng,r...,b.q,b.typ,run.f...,run.energy,run.virial,energy)
    else
        L=eng.list
        CP.enqueue_decide!(eng,r...;fixed=false)   # outside the step schedule: exact triggers
        c=Array(L.counts)
        if c[CP.CL_BUILD]!=0
            CP.enqueue_build!(eng,r...)
            while CP.ensure_capacity!(L)
                CP.enqueue_build!(eng,r...)
            end
        end
        CP._pack!(eng,r...,b.q,b.typ)
        if c[CP.CL_PRUNE]!=0
            CP.enqueue_prune!(eng,r...;mark=true)   # the next eager decision measures from here
        end
        # The prune updates the working list only; as in the graph suffix, the pair pass on that
        # list follows before the scatter.
        CP.enqueue_pairs!(eng,energy,Val(false))
        CP.enqueue_scatter!(eng,r...,b.q,run.f...,run.energy,run.virial,energy)
    end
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
function cluster_step_parts(run,b::ClusterBackend;energy::Bool,resume::Integer=0,event::Bool=false,virial::Bool=false,
                            fast::Bool=false,known::Symbol=:none,allow_exc_post::Bool=false)
    eng=b.eng; is_cm=eng isa CP.CellMatrixEngine; ws=run.neighbors; r=run.r; th=run.thermostat
    L=is_cm ? nothing : eng.list
    heun=th isa BrownianData && th.midpoint
    # Collision counting keeps ELL contact rows in the control block: an ELL check
    # after every physical move (and after A1 when the BAOAB family samples there).
    keep=any(needs_neighbors,run.features)
    split=keep && th isa LangevinData && _split_baoa(run,th)
    # host-scheduled fixed intervals: decisions follow the device step counter, which the host
    # mirrors, so between scheduled steps it launches `fast` graphs without any decision
    hs=host_scheduled(run)
    fold=FOLD_TAIL[]
    (fast && !hs) && throw(ArgumentError("fast cluster steps need host-scheduled fixed list intervals"))
    # known schedule (KNOWN_SCHEDULE): on a scheduled step the decision prunes (`:prune`), on a build step
    # it also rebuilds (`:build`); those bodies run without conditional nodes. A `:prune` step keeps the
    # rebuild conditional for host requests and non-finite motion.
    known in (:none,:prune,:build) || throw(ArgumentError("known must be :none, :prune or :build"))
    (known!==:none && !(hs && !fast && resume==0 && !heun && !keep)) &&
        throw(ArgumentError("known-schedule cluster steps need host-scheduled steps"))
    hstep=hs ? (ws.state,NL.DN_STEP) : nothing
    decide=is_cm ?
        (() -> (CP.enqueue_refresh_check!(eng,r...,b.q); nothing)) :
        (() -> CP.enqueue_decide!(eng,r...;step=hstep))
    # fast path (W1 reduced the displacements): only the decision, except after a pressure
    # event (positions scaled after W1) and on recovery resumes, which re-measure.
    # With fixed intervals (`nstlist > 0`), `_decide_kernel!` only checks non-finite `br`,
    # which the fast-path kernels already reduce even when ConstraintClusters are attached.
    dstep=if is_cm
        if fast
            () -> (CP.enqueue_refresh_posq!(eng,r...,b.q); @cuda threads=1 blocks=1 _cluster_error_kernel!(ws.state,eng.counts))
        elseif known===:build
            () -> nothing
        else
            decide
        end
    else
        d0=rw_fast_path(run) && !event && (_cc_feature(run)===nothing || L.nstlist>0) ? () -> CP.enqueue_decide_only!(eng;step=hstep) : decide
        fast ? (() -> nothing) : d0
    end
    edecide=() -> decide_policy!(ws,r,Val(run.rebuild_policy))
    build(k)=if is_cm
        () -> begin
            NL.mark_section!(ws,k)
            CP.enqueue_build_only!(eng,r...,b.q,b.typ;save_ref=(eng.skin_eff>zero(eltype(r[1])) && known!==:build))
            @cuda threads=1 blocks=1 _cluster_error_kernel!(ws.state,eng.counts)
            features_after_rebuild!(run)
        end
    else
        () -> begin
            NL.mark_section!(ws,k)
            CP.enqueue_build!(eng,r...)
            CP._pack_static!(eng,b.q,b.typ)
            @cuda threads=1 blocks=1 _cluster_error_kernel!(ws.state,L.counts)
            features_after_rebuild!(run)
        end
    end
    ebuild(k)=() -> (NL.mark_section!(ws,k); enqueue_rebuild!(run;reorder=false))
    pack(sample::Bool)=is_cm ?
        (() -> (sample && features_position_sample!(run); nothing)) :
        (() -> begin
            sample && features_position_sample!(run)   # physical positions only (not the Heun midpoint)
            CP._pack_coords!(eng,r...,b.q)
        end)
    prune=is_cm ? (() -> nothing) : (() -> CP.enqueue_prune!(eng,r...))
    # virial: a barostat sampling step accumulates only the virial trace Σ r·f of the
    # pairs (one register per thread) instead of energies and per-particle virial tensors
    # GATHER_EARLY: the final mesh gather writes the forces in the parallel node, beside the
    # pair pass; the pair scatter (in the join) adds to them
    in_rlist=_exclusions_within_rlist(run,b)
    need_coul,need_lj=_has_active_exceptions(eng,b.q,in_rlist)
    has_exc=need_coul || need_lj
    early=GATHER_EARLY[] && _has_mesh(b) && _gather_sets(b)
    overlap_ok=MESH_OVERLAP_BONDED[] && early && !energy && !virial && !heun && !keep && resume==0 && MESH_PARALLEL[]
    overlap_bonded=overlap_ok
    overlap_exc_inline=overlap_ok && fast && has_exc
    overlap_exc_post_build=overlap_ok && !fast && has_exc && allow_exc_post
    exc_pass=() -> _enqueue_exceptions!(eng,r...,b.q,b.typ,run.f...,run.energy,run.virial,false;trace=false,in_rlist)
    scatter(e::Bool;add::Bool=false)=() -> begin
        _enqueue_scatter_only!(eng,r...,b.q,run.f...,run.energy,run.virial,e;add)
        if !(overlap_exc_inline || overlap_exc_post_build)
            _enqueue_exceptions!(eng,r...,b.q,b.typ,run.f...,run.energy,run.virial,e;trace=virial,in_rlist)
        end
        nothing
    end
    pairs(e::Bool;scattered::Bool=true)=() -> begin
        if is_cm
            CP.enqueue_pairs!(eng,e ? Val(:full) : Val(:none);trace=virial)
        else
            CP.enqueue_pairs!(eng,e,Val(false);trace=virial)
        end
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
            if is_cm
                push!(sections,(prefix,known===:build ? nothing : eng.need_rebuild,Int32(1),fast ? nothing : build(n)))
            else
                push!(sections,(prefix,known===:build ? nothing : L.counts,CP.CL_BUILD,fast ? nothing : build(n)))
            end
            push!(resumes,decide)
        else
            push!(sections,(prefix,ws.state,NL.DN_REQUEST,ebuild(n))); push!(resumes,() -> nothing)
        end
        push!(marks,n)
    end
    pruning!(prefix)=if is_cm
        nothing
    else
        push!(sections,(prefix,known===:none ? L.counts : nothing,CP.CL_PRUNE,fast ? nothing : prune))
        push!(marks,0); push!(resumes,nothing)
    end
    # RW_BATH_SIDE: the rigid-water CSVR bath as a side branch beside the step's force work (not on
    # pressure-event steps, whose cell scaling follows the bath, nor in recovery graphs)
    sidebath=RW_BATH_SIDE[] && rw_fast_path(run) && th isa CSVRData && !event && !split && !keep && !heun && resume==0
    event && (split || keep) && throw(ArgumentError(
        "Device pressure control does not support collision counting or the split BAOA family"))
    if split
        # B·A, ELL check | sample, O·A, ELL check | cluster decision (staged collisions)
        rebuild!(() -> (enqueue_ba!(run,th); features_after_position!(run); edecide()),:ell)
        rebuild!(() -> (features_position_sample!(run); enqueue_oa!(run,th); features_after_position!(run); edecide()),:ell)
        rebuild!(is_cm ? (() -> (features_position_sample!(run); decide())) : decide,:cluster)
    elseif keep && !heun
        rebuild!(() -> (enqueue_drift!(run); edecide()),:ell)
        rebuild!(is_cm ? (() -> (features_position_sample!(run); decide())) : decide,:cluster)
    else
        # a pressure event scales the cell after the move and its constraints, before
        # the list decision (it requests a rebuild) and the forces of the step
        event && (heun && throw(ArgumentError("Device pressure control does not support Euler–Heun runs")))
        rebuild!(() -> (enqueue_drift!(run;csvr=!sidebath); event && enqueue_crescale!(run,b); is_cm && !heun && features_position_sample!(run); dstep()),:cluster)   # Heun: the midpoint move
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
            rebuild!(is_cm ? (() -> (features_position_sample!(run); decide())) : decide,:cluster)
        else
            rebuild!(() -> (midpoint_force(); final_move(); is_cm && features_position_sample!(run); decide()),:cluster)
        end
        pruning!(pack(true))
    end
    after=is_cm ? length(sections) : length(sections)-1   # the final evaluation's cluster rebuild section
    if resume>0
        i=findfirst(==(resume),marks)
        i===nothing && error("Device engine recovery: no rebuild section $resume in this step")
        sections=[(resumes[i],sections[i][2],sections[i][3],sections[i][4]),sections[i+1:end]...]
        after-=i-1
    end
    join=() -> begin
        early ? scatter(energy;add=true)() : gather(energy)()
        # the mesh's copy of the cluster order/perm changes only at a build: not on fast steps (FOLD_TAIL)
        if _has_mesh(b) && !(fold && fast)
            is_cm || CP.kcopy!(b.order,CP.mesh_order(eng))
            (ES.SPREAD_SMEM[] || ES.GATHER_SMEM[]) && _kcopy_mesh_perm!(b)
        end
        overlap_bonded || features_after_force!(run;energy)
        energy && enqueue_virial_sample!(run,b)   # device pressure control: virial for the next event
        virial && !energy && enqueue_virial_trace_sample!(run,b)
        # FOLD_TAIL: the kick's last kernel advances the step counter when no after-kick work follows
        folded=enqueue_kick!(run;advance=fold && quiet_after_kick(run,energy),
            report=energy || !csvr_lazy_report(run))
        features_after_kick!(run;energy)
        folded || NL.advance_device_neighbor_step!(ws)
        if energy
            enqueue_observables!(run)
            run.sample_hook!==nothing && run.sample_hook()
        end
    end
    side=sidebath ? (() -> enqueue_rw_bath!(run)) : nothing
    exc_post=overlap_exc_post_build ? exc_pass : nothing
    return sections,pairs(energy;scattered=!early),mesh(energy;final=true),join,after,side,exc_post
end

"""Fewer tail kernels in cluster steps: the kick's last kernel advances the device step counter when
no after-kick work follows (`quiet_after_kick`), and fast steps skip the copy of the cluster order for
the mesh (unchanged without a build). Five paired runs with buffered fixed-interval lists: salt 10.6k NVE 1.014×, NVT10 1.012×."""
const FOLD_TAIL=Ref(true)

# Keep per-particle Ekin current, but reduce full-step bath totals only on sampled
# steps and host boundaries. Capture this choice in Run: later switch changes must
# not make boundary reporting disagree with the already captured step graphs.
# Pressure control, constraints and other feature hooks retain eager reporting.
const CSVR_LAZY_REPORT=Ref(true)
_csvr_lazy_report(cluster,thermostat,features)=CSVR_LAZY_REPORT[] && cluster!==nothing &&
    cluster.barostat===nothing && thermostat isa CSVRData &&
    all(f->f isa MassFeature || f isa UnwrapFeature,features)
csvr_lazy_report(run)=run.csvr_lazy_report

"""The mesh branch of cluster step graphs at high stream priority: its blocks go ahead of the pair
kernel's pending ones. `true` forces it in every step graph. Otherwise, with `MESH_PRIORITY_TUNE`,
host-scheduled runs with a mesh time both variants of the fast step graph on their first fast steps
(`MeshTune`) and keep the faster: it pays when the mesh chain is the critical path (salt 10.6k, five
paired runs: NVE 1.078×, NVT10 1.080×) and costs when the pair kernel is (10k water: 0.968×)."""
const MESH_PRIORITY=Ref(false)
const MESH_PRIORITY_TUNE=Ref(true)
# no after-kick kernels: no features, or only features without after-kick work
# (Unwrap/Mass/Bond/BondedTerms have none; RigidWater has none on fast-path non-energy steps)
quiet_after_kick(run,energy::Bool)=all(f->f isa RigidWaterFeature ? (rw_fast_path(run) && !energy) :
    f isa Union{UnwrapFeature,MassFeature,BondFeature,BondedTermsFeature},run.features)

"""Run the mesh transform as a parallel graph node (default) or in sequence before the
pair pass (diagnostics: `MESH_PARALLEL[] = false`)."""
const MESH_PARALLEL=Ref(true)
"""Host-scheduled fixed list intervals: with `list_intervals` (nstlist a multiple of nstprune), the
rebuild/prune schedule follows the device step counter, and the host launches a `fast` graph without
list decisions or conditional nodes on the steps between scheduled ones. Five paired runs, buffered
fixed-interval lists: salt 10.6k NVE 1.10×, NVT10 1.10×, 10k water NPT 1.03× faster."""
const HOST_SCHEDULE=Ref(true)
host_scheduled(run)=HOST_SCHEDULE[] && run.cluster!==nothing &&
    (nl=CP.engine_nstlist(run.cluster.eng); np=CP.engine_nstprune(run.cluster.eng); nl>0 && np>0 && nl%np==0) &&
    !any(needs_neighbors,run.features) && !(run.thermostat isa BrownianData && run.thermostat.midpoint)
"""Whether a launch at device step `device_step` of a host-scheduled run is a scheduled (decision) step."""
scheduled_step(run,device_step::Integer)=device_step%CP.engine_nstprune(run.cluster.eng)==0
"""The final mesh gather runs in the parallel mesh node, beside the pair pass, writing the mesh
forces; the pair scatter in the join adds to them (`early` in `cluster_step_parts`; not for P3M-ik,
`ES.gather_sets`). `false` restores the gather after the scatter. 10k water NPT, five paired
runs: 1.028× faster."""
const GATHER_EARLY=Ref(true)
"""The rigid-water CSVR bath update as a side branch beside the list decision, mesh and pair
force (`enqueue_rw_bath!`): only the final kick reads its scale. `false` keeps it in the drift.
10k water NPT, five paired runs: 1.02× faster."""
const RW_BATH_SIDE=Ref(true)

"""Host-scheduled plain steps whose list decision the host knows: on a scheduled step (`nstprune`) the
pruning pass, on a build step (`nstlist`) the rebuild as well, run without conditional nodes
(`known` in `cluster_step_parts`; graphs `e.prune` and `e.build`). Same kernels as the conditional step."""
const KNOWN_SCHEDULE=Ref(true)
"""Whether a scheduled launch at `device_step` of a host-scheduled run rebuilds the list."""
build_step(run,device_step::Integer)=device_step%CP.engine_nstlist(run.cluster.eng)==0

function cluster_step_graph(run,b::ClusterBackend;energy::Bool,resume::Integer=0,event::Bool=false,virial::Bool=false,
                            fast::Bool=false,high::Bool=MESH_PRIORITY[],known::Symbol=:none)
    sections,suffix,parallel,join,after,side,_=cluster_step_parts(run,b;energy,resume,event,virial,fast,known)
    if parallel!==nothing && !MESH_PARALLEL[]
        mesh=parallel; pairs=suffix
        return NL.flag_conditional_graph(sections,() -> (mesh(); pairs());join,parallel_after=after,side)
    end
    return NL.flag_conditional_graph(sections,suffix;parallel,join,parallel_after=after,side,parallel_high=high)
end
