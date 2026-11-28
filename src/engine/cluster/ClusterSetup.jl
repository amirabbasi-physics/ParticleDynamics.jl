# Included in ParticleDynamics.DeviceEngine. Cluster-pair backend configuration,
# `EngineConfig`, `Static14Table`, `ClusterBackend` construction, spread-order
# generation, and exclusion-in-rlist predicates.

const CP = ClusterPairs
const ES = Electrostatics

# Spread visit order of ELL and ClusterBackend mesh runs: particle t → ((t−1)·S mod N) + 1 with S coprime to N
# near N/φ, for grids that stay in L2 (≤ SPREAD_STRIDE_BYTES); identity otherwise.
# Sorted storage puts the particles of one warp and block next to each other, so their atomics
# contend for the same nodes; on a grid larger than L2 the strided order loses the locality instead
# (salt, ms/step: ESP 24³ at 10k 0.1169 → 0.1117, ESP 48³ at 97k 0.635 → 0.609, PME 144³ (12 MB)
# at 97k 0.737 → 0.909, PME 64³ at 10k unchanged).
const SPREAD_STRIDE_BYTES=2^21
function _spread_order(N,grid_bytes=0)
    N>2 && grid_bytes<=SPREAD_STRIDE_BYTES || return Int32.(1:N)
    S=round(Int,N/1.618033988749895)
    while gcd(S,N)!=1; S+=1; end
    return Int32[mod((t-1)*S,N)+1 for t in 1:N]
end

"""
    EngineConfig(; skin=NaN, cell_sub=0, mesh_priority=false, mesh_parallel=true,
                   batch_graph=true, max_batch_steps=40, max_super_batch_steps=50,
                   max_cached_batches=16, diagnostics=false, mts_mesh_interval=1)

Immutable tuning and diagnostic configuration for `DeviceEngine`.
Hashed into `StateEngine._fingerprint` so cached graphs never desync with active knobs.
Set `mts_mesh_interval > 1` to enable symplectic reciprocal-space multiple time stepping
(`BAOAB-RESPA` / `r-RESPA`), evaluating the reciprocal mesh every `mts_mesh_interval` steps.
"""
struct EngineConfig
    skin::Float64
    cell_sub::Int
    mesh_priority::Bool
    mesh_parallel::Bool
    batch_graph::Bool
    max_batch_steps::Int
    max_super_batch_steps::Int
    max_cached_batches::Int
    diagnostics::Bool
    mts_mesh_interval::Int
end

function EngineConfig(; skin::Real=NaN,
                      cell_sub::Integer=0,
                      mesh_priority::Bool=false,
                      mesh_parallel::Bool=true,
                      batch_graph::Bool=true,
                      max_batch_steps::Integer=40,
                      max_super_batch_steps::Integer=50,
                      max_cached_batches::Integer=16,
                      diagnostics::Bool=false,
                      mts_mesh_interval::Integer=1)
    mts = Int(mts_mesh_interval)
    mts >= 1 || throw(ArgumentError("mts_mesh_interval must be >= 1; got $(mts_mesh_interval)"))
    return EngineConfig(Float64(skin), Int(cell_sub), mesh_priority, mesh_parallel,
                        batch_graph, Int(max_batch_steps), Int(max_super_batch_steps),
                        Int(max_cached_batches), diagnostics, mts)
end

function Base.:(==)(a::EngineConfig, b::EngineConfig)
    return isequal(a.skin, b.skin) &&
           a.cell_sub == b.cell_sub &&
           a.mesh_priority == b.mesh_priority &&
           a.mesh_parallel == b.mesh_parallel &&
           a.batch_graph == b.batch_graph &&
           a.max_batch_steps == b.max_batch_steps &&
           a.max_super_batch_steps == b.max_super_batch_steps &&
           a.max_cached_batches == b.max_cached_batches &&
           a.diagnostics == b.diagnostics &&
           a.mts_mesh_interval == b.mts_mesh_interval
end

function Base.hash(a::EngineConfig, h::UInt)
    h = hash(:EngineConfig, h)
    h = hash(a.skin, h)
    h = hash(a.cell_sub, h)
    h = hash(a.mesh_priority, h)
    h = hash(a.mesh_parallel, h)
    h = hash(a.batch_graph, h)
    h = hash(a.max_batch_steps, h)
    h = hash(a.max_super_batch_steps, h)
    h = hash(a.max_cached_batches, h)
    h = hash(a.diagnostics, h)
    h = hash(a.mts_mesh_interval, h)
    return h
end

const DEFAULT_ENGINE_CONFIG = Ref(EngineConfig())

"""Return the active `EngineConfig`, or a copy updated with the given keyword overrides."""
function engine_config(base::EngineConfig;
                       skin::Real=base.skin,
                       cell_sub::Integer=base.cell_sub,
                       mesh_priority::Bool=base.mesh_priority,
                       mesh_parallel::Bool=base.mesh_parallel,
                       batch_graph::Bool=base.batch_graph,
                       max_batch_steps::Integer=base.max_batch_steps,
                       max_super_batch_steps::Integer=base.max_super_batch_steps,
                       max_cached_batches::Integer=base.max_cached_batches,
                       diagnostics::Bool=base.diagnostics,
                       mts_mesh_interval::Integer=base.mts_mesh_interval)
    return EngineConfig(; skin, cell_sub, mesh_priority, mesh_parallel,
                        batch_graph, max_batch_steps, max_super_batch_steps,
                        max_cached_batches, diagnostics, mts_mesh_interval)
end
@inline function engine_config(; kwargs...)
    isempty(kwargs) && return DEFAULT_ENGINE_CONFIG[]
    return engine_config(DEFAULT_ENGINE_CONFIG[]; kwargs...)
end

"""Execute `f()` with `DEFAULT_ENGINE_CONFIG[]` temporarily overridden by `kwargs...`,
restoring the previous configuration in a `finally` block."""
function with_engine_config(f; kwargs...)
    prev = DEFAULT_ENGINE_CONFIG[]
    DEFAULT_ENGINE_CONFIG[] = engine_config(prev; kwargs...)
    try
        return f()
    finally
        DEFAULT_ENGINE_CONFIG[] = prev
    end
end

struct Static14Table{T<:AbstractFloat}
    ij::CuVector{NTuple{2,VecElement{Int32}}}
    c0::CuVector{NTuple{4,VecElement{T}}}    # (qq, 6*slj*c6, 12*slj*c12, lrc2)
    ce::CuVector{NTuple{4,VecElement{T}}}    # (slj*c6, slj*c12, slj*c6m, slj*esh)
    n_coul_exp::Int32
    n_lj_exp::Int32
    check_coul::Bool
    check_lj::Bool
    static_ok::CuVector{Int32}               # 1-element device flag: 1 iff validated all-in-list on last build
end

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
    static14::Any   # Static14Table{T} or nothing (pre-baked fused static 1-4 exceptions)
    f_slow::Any     # NTuple{3,CuVector{T}} slow reciprocal forces when mts_interval > 1, else nothing
    mts_interval::Int # reciprocal-space RESPA interval M >= 1 (1 when unmeshed or disabled)
    respa_phase::Int  # current substep phase in 0:(mts_interval - 1) (0 at outer boundaries)
end

function _build_static_14_table(eng::CP.ClusterPairEngine{T},q,typ) where {T}
    L=eng.list
    (eng.exo===nothing || eng.exj===nothing || eng.exs===nothing || L.npmax==0) && return nothing
    coul_active=eng.coulomb && q!==nothing
    lj_active=eng.lj_excluded && eng.ljk!=CP.LJ_NONE && eng.exlj!==nothing
    (!coul_active && !lj_active) && return nothing
    # Only build when there are actual nonzero 1-4 pairs (pure water has n_coul_nz == n_lj_nz == 0)
    (eng.n_coul_nz==Int32(0) && eng.n_lj_nz==Int32(0)) && return nothing

    exo_h=Array(eng.exo); exj_h=Array(eng.exj); exs_h=Array(eng.exs)
    exlj_h=lj_active ? Array(eng.exlj) : nothing
    q_h=coul_active ? Array(q) : nothing
    c=eng.corrections
    ljp_h=lj_active ? Array(eng.ljp) : nothing
    s6t_h=(lj_active && (eng.dispersion || eng.ljk==CP.LJ_MIXED)) ? Array(eng.s6t) : nothing
    typ_h=(lj_active && eng.ljk!=CP.LJ_MIXED) ? Array(c!==nothing ? c.typ : L.ones) : nothing
    nt=Int(eng.ntypes)
    C_coul=eng.coul.C

    ij_h=NTuple{2,VecElement{Int32}}[]
    c0_h=NTuple{4,VecElement{T}}[]
    ce_h=NTuple{4,VecElement{T}}[]
    est=max(Int(eng.n_coul_nz),Int(eng.n_lj_nz))
    sizehint!(ij_h,est); sizehint!(c0_h,est); sizehint!(ce_h,est)
    n_coul_exp=Int32(0); n_lj_exp=Int32(0)
    @inbounds for i in 1:L.N
        p0=Int(exo_h[i]); p1=Int(exo_h[i+1])-1
        for p in p0:p1
            j=Int(exj_h[p])
            i<j || continue
            sc=exs_h[p]
            slj=lj_active ? exlj_h[p] : zero(T)
            if !(zero(T)<=sc<=one(T)) || !(zero(T)<=slj<=one(T))
                return nothing
            end
            has_c=coul_active && sc!=zero(T)
            has_l=lj_active && slj!=zero(T)
            has_c && (n_coul_exp+=Int32(1))
            has_l && (n_lj_exp+=Int32(1))
            (has_c || has_l) || continue
            qq=has_c ? (((sc*C_coul)*q_h[i])*q_h[j]) : zero(T)
            c6=zero(T); c12=zero(T); lrc2=zero(T); esh=zero(T); c6m=zero(T)
            if has_l
                if eng.ljk==CP.LJ_MIXED
                    m4e,_,mf2,esh_v=ljp_h[1]
                    sij=T(0.5)*(s6t_h[i]+s6t_h[j]); s2=sij*sij; s6v=s2*s2*s2
                    c6=m4e*s6v; c12=c6*s6v; lrc2=mf2*s2; esh=esh_v; c6m=c6
                else
                    ti=Int(typ_h[i]); tj=Int(typ_h[j])
                    c6,c12,lrc2,esh=ljp_h[(ti-1)*nt+tj]
                    c6m=eng.dispersion ? (s6t_h[ti]*s6t_h[tj]) : c6
                end
            end
            c6_s=slj*c6; c12_s=slj*c12; c6m_s=slj*c6m; esh_s=slj*esh
            (qq==zero(T) && c6_s==zero(T) && c12_s==zero(T) && c6m_s==zero(T) && esh_s==zero(T)) && continue
            push!(ij_h,(VecElement(Int32(i)),VecElement(Int32(j))))
            push!(c0_h,(VecElement(qq),VecElement(T(6)*c6_s),VecElement(T(12)*c12_s),VecElement(lrc2)))
            push!(ce_h,(VecElement(c6_s),VecElement(c12_s),VecElement(c6m_s),VecElement(esh_s)))
        end
    end
    isempty(ij_h) && return nothing
    return Static14Table{T}(CuArray(ij_h),CuArray(c0_h),CuArray(ce_h),
                            n_coul_exp,n_lj_exp,coul_active,lj_active,CUDA.zeros(Int32,1))
end

function _mesh_grid_bytes(solver,dsolver,dual)
    dual!==nothing && return 2*prod(dual.mesh)*sizeof(eltype(dual.grid2))
    qb=solver===nothing ? 0 : prod(solver.ws.mesh)*sizeof(eltype(solver.ws.grid))
    db=dsolver===nothing ? 0 : prod(dsolver.ws.mesh)*sizeof(eltype(dsolver.ws.grid))
    return max(qb,db)
end

_cluster_eltype(::CP.ClusterPairEngine{T}) where {T}=T

function ClusterBackend(eng,solver,q,typ,Vglobal;barostat=nothing,dsolver=nothing,dw=nothing,mts_interval::Integer=1)
    meshed=solver!==nothing || dsolver!==nothing
    order=meshed ? copy(CP.mesh_order(eng)) : nothing
    perm=meshed ? copy(CP.mesh_perm(eng)) : nothing
    nsup=meshed ? CUDA.zeros(Int32,1) : nothing
    dual=(solver!==nothing && dsolver!==nothing && q!==nothing &&
          ES.dual_mesh_compatible(solver,dsolver)) ? ES.get_dual_workspace(solver,dsolver) : nothing
    spread_order=if order===nothing
        nothing
    else
        gb=_mesh_grid_bytes(solver,dsolver,dual)
        (length(order)>2 && gb<=SPREAD_STRIDE_BYTES) ?
            CuArray(_spread_order(length(order),gb)) : order
    end
    static14=_build_static_14_table(eng,q,typ)
    mts=meshed ? Int(mts_interval) : 1
    mts>=1 || throw(ArgumentError("mts_interval must be >= 1; got $(mts_interval)"))
    T=_cluster_eltype(eng)
    N=eng.list.N
    f_slow=mts>1 ? (CUDA.zeros(T,N),CUDA.zeros(T,N),CUDA.zeros(T,N)) : nothing
    return ClusterBackend(eng,solver,q,typ,order,spread_order,perm,nsup,Vglobal,barostat,dsolver,dw,dual,Int8(-1),static14,f_slow,mts,0)
end

_has_mesh(b::ClusterBackend)=b.solver!==nothing || b.dsolver!==nothing
@inline _respa_interval(b::ClusterBackend)=b.mts_interval
@inline _respa_active(b::ClusterBackend)=b.mts_interval>1 && b.f_slow!==nothing

# Check once (cached on `b.ex_in_rlist`) whether every excluded pair belongs to a rigid water
# triangle strictly inside `L.rlist`, guaranteeing zero out-of-list exception entries when
# `n_coul_nz == 0` / `n_lj_nz == 0`.
function _exclusions_within_rlist(run,b::ClusterBackend)
    b.ex_in_rlist>=Int8(0) && return b.ex_in_rlist==Int8(1)
    eng=b.eng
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
