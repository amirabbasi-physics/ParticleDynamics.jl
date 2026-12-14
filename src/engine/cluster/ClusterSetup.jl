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
                   batch_graph=true, max_batch_steps=20, max_super_batch_steps=50,
                   max_cached_batches=16, diagnostics=false, mts_mesh_interval=1,
                   use_bonded_owner_tiles=:auto, use_mega_interstep=false)

Immutable tuning and diagnostic configuration for `DeviceEngine`.
Hashed into `StateEngine._fingerprint` so cached graphs never desync with active knobs.
Set `mts_mesh_interval > 1` to enable symplectic reciprocal-space multiple time stepping
(`BAOAB-RESPA` / `r-RESPA`), evaluating the reciprocal mesh every `mts_mesh_interval` steps.
Set `use_bonded_owner_tiles=:auto` (default) or `true` to route 3D force-only bonded (and
fused Static14) evaluation through the per-tile SMEM owner-tile kernel (`BondedOwnerTiles`),
or `false` to force the grouped-bonded fallback.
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
    use_bonded_owner_tiles::Union{Bool,Symbol}
    use_mega_interstep::Bool
end

@inline _owner_tiles_enabled(cfg::EngineConfig) = cfg.use_bonded_owner_tiles !== false

function EngineConfig(; skin::Real=NaN,
                      cell_sub::Integer=0,
                      mesh_priority::Bool=false,
                      mesh_parallel::Bool=true,
                      batch_graph::Bool=true,
                      max_batch_steps::Integer=20,
                      max_super_batch_steps::Integer=50,
                      max_cached_batches::Integer=16,
                      diagnostics::Bool=false,
                      mts_mesh_interval::Integer=1,
                      use_bonded_owner_tiles::Union{Bool,Symbol}=:auto,
                      use_mega_interstep::Bool=false)
    mts = Int(mts_mesh_interval)
    mts >= 1 || throw(ArgumentError("mts_mesh_interval must be >= 1; got $(mts_mesh_interval)"))
    (use_bonded_owner_tiles isa Bool || use_bonded_owner_tiles === :auto) ||
        throw(ArgumentError("use_bonded_owner_tiles must be Bool or :auto; got $(repr(use_bonded_owner_tiles))"))
    return EngineConfig(Float64(skin), Int(cell_sub), mesh_priority, mesh_parallel,
                        batch_graph, Int(max_batch_steps), Int(max_super_batch_steps),
                        Int(max_cached_batches), diagnostics, mts, use_bonded_owner_tiles,
                        use_mega_interstep)
end

function Base.:(==)(a::EngineConfig, b::EngineConfig)
    return isequal(a.skin, b.skin) && a.cell_sub == b.cell_sub && a.mesh_priority == b.mesh_priority &&
           a.mesh_parallel == b.mesh_parallel && a.batch_graph == b.batch_graph &&
           a.max_batch_steps == b.max_batch_steps && a.max_super_batch_steps == b.max_super_batch_steps &&
           a.max_cached_batches == b.max_cached_batches && a.diagnostics == b.diagnostics &&
           a.mts_mesh_interval == b.mts_mesh_interval &&
           a.use_bonded_owner_tiles === b.use_bonded_owner_tiles && a.use_mega_interstep == b.use_mega_interstep
end

function Base.hash(a::EngineConfig, h::UInt)
    return hash((a.skin, a.cell_sub, a.mesh_priority, a.mesh_parallel, a.batch_graph,
                 a.max_batch_steps, a.max_super_batch_steps, a.max_cached_batches,
                 a.diagnostics, a.mts_mesh_interval, a.use_bonded_owner_tiles,
                 a.use_mega_interstep), hash(:EngineConfig, h))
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
                       mts_mesh_interval::Integer=base.mts_mesh_interval,
                       use_bonded_owner_tiles::Union{Bool,Symbol}=base.use_bonded_owner_tiles,
                       use_mega_interstep::Bool=base.use_mega_interstep)
    return EngineConfig(; skin, cell_sub, mesh_priority, mesh_parallel,
                        batch_graph, max_batch_steps, max_super_batch_steps,
                        max_cached_batches, diagnostics, mts_mesh_interval,
                        use_bonded_owner_tiles, use_mega_interstep)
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
    f_slow::Any     # NTuple{3,CuVector{T}} slow reciprocal/outer forces when mts_interval > 1, else nothing
    mts_interval::Int # reciprocal-space / outer RESPA interval M >= 1 (1 when disabled)
    respa_phase::Int  # current substep phase in 0:(mts_interval - 1) (0 at outer boundaries)
    dw2::Any          # Rank-2 dispersion 2nd-channel weights s6_2, or nothing
    tri::Any          # ES.TriMeshWorkspace (Coulomb + Rank-2 dispersion fused 3-channel mesh), or nothing
    replace_pairs::Bool    # true when external_force_mode === :replace_pairs
    replaces_sr_coul::Bool # true when :replace_pairs also replaces real-space Coulomb
    has_outer_ext::Bool    # true when an external potential has respa_level === :outer
    owner_s14_plan::Any    # _OwnerStatic14Bundle (fused Bonded+Static14 owner-tile plan) or nothing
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

@inline function _solver_lattice(s)::Symbol
    s===nothing && return :sc
    if hasfield(typeof(s),:spec) && hasfield(typeof(s.spec),:lattice)
        return Symbol(getfield(s.spec,:lattice))
    end
    hasfield(typeof(s),:lattice) && return Symbol(getfield(s,:lattice))
    return :sc
end
@inline _solver_is_bcc(s)::Bool=_solver_lattice(s)===:bcc

function _solver_grid_bytes(s)
    s===nothing && return 0
    ws=s.ws
    hasproperty(ws,:grid) && return length(ws.grid)*sizeof(eltype(ws.grid))
    hasproperty(ws,:grid0) && return 2*prod(ws.mesh)*sizeof(eltype(ws.grid0))
    hasproperty(ws,:zgrid) && return prod(ws.mesh)*sizeof(eltype(ws.zgrid))
    return 2*prod(ws.mesh)*sizeof(Float32)
end

function _solver_influence_bufs(s)
    s===nothing && return nothing
    ws=s.ws
    ws isa ES.BccMeshWorkspace && return (ws.G_plus,ws.G_minus,ws.green_nat,ws.green_packed)
    hasproperty(ws,:G) && getproperty(ws,:G)!==nothing && return getproperty(ws,:G)
    hasproperty(ws,:G_plus) && hasproperty(ws,:G_minus) && return (getproperty(ws,:G_plus),getproperty(ws,:G_minus))
    return nothing
end

function _solver_vc_bufs(s)
    s===nothing && return nothing
    ws=s.ws
    hasproperty(ws,:Vc) && getproperty(ws,:Vc)!==nothing && return getproperty(ws,:Vc)
    hasproperty(ws,:Vc_plus) && hasproperty(ws,:Vc_minus) && return (getproperty(ws,:Vc_plus),getproperty(ws,:Vc_minus))
    return nothing
end

_alloc_infl_save(::Nothing)=nothing
_alloc_infl_save(a::CuArray{NTuple{2,T}}) where {T}=CUDA.fill((zero(T),zero(T)),size(a))
_alloc_infl_save(a::CuArray)=CUDA.zeros(eltype(a),size(a))
_alloc_infl_save(t::Tuple)=map(_alloc_infl_save,t)
_alloc_infl_save(a::AbstractArray)=zero(a)

function _copy_infl_host!(dst,src)
    (dst===nothing || src===nothing) && return nothing
    if dst isa Tuple
        for (d,s) in zip(dst,src); _copy_infl_host!(d,s); end
    else
        copyto!(dst,src)
    end
    return nothing
end

function _copy_infl_dev!(dst,src;launch::Bool=true)
    (dst===nothing || src===nothing) && return nothing
    if dst isa Tuple
        for (d,s) in zip(dst,src); _copy_infl_dev!(d,s;launch); end
    else
        n=length(dst); n==0 && return nothing
        k=@cuda launch=false _mc_copy_vec_kernel!(dst,src)
        launch && k(dst,src;threads=256,blocks=cld(n,256))
    end
    return nothing
end

function _enqueue_solver_influence!(s,geom;launch::Bool=true,virial_mode::Symbol=:trace,G_out=nothing)
    s===nothing && return nothing
    if G_out!==nothing
        ES.device_influence!(s,geom;launch,virial_mode,G_out)
    else
        ES.device_influence!(s,geom;launch,virial_mode)
    end
    return nothing
end

function _enqueue_disp_influence!(ds,geom;launch::Bool=true,virial_mode::Symbol=:trace,G_out=nothing)
    ds===nothing && return nothing
    if G_out!==nothing
        ES.device_dispersion_influence!(ds,geom;launch,virial_mode,G_out)
    else
        ES.device_dispersion_influence!(ds,geom;launch,virial_mode)
    end
    return nothing
end

function _sync_solver_box_host!(s,box,geom;disp::Bool=false,virial_mode::Symbol=:full)::Bool
    s===nothing && return false
    box64=Float64.(box)
    s.box=box64
    is_bcc=_solver_is_bcc(s)
    if disp
        ES._refresh_dispersion_zero_mode!(s)
        stale=is_bcc ? ES._ensure_bcc_influence_table!(s,box64) : ES.ensure_dispersion_influence_table!(s,box)
        ES.device_dispersion_influence!(s,geom;virial_mode)
        return stale
    else
        ES._refresh_background!(s)
        stale=is_bcc ? ES._ensure_bcc_influence_table!(s,box64) : ES.ensure_influence_table!(s,box)
        ES.device_influence!(s,geom;virial_mode)
        return stale
    end
end

function _mesh_grid_bytes(solver,dsolver,dual,tri=nothing)
    tri!==nothing && return 3*prod(tri.mesh)*sizeof(eltype(tri.grids))
    dual!==nothing && return 2*prod(dual.mesh)*sizeof(eltype(dual.grid2))
    return max(_solver_grid_bytes(solver),_solver_grid_bytes(dsolver))
end

@inline _solver_dyn_weights(s)=s!==nothing && hasfield(typeof(s),:dynamic_weights) && Bool(getfield(s,:dynamic_weights))
@inline _dynamic_weights_active(solver,dsolver)=_solver_dyn_weights(solver) || _solver_dyn_weights(dsolver)
@inline _has_exact_edge_lists(eng::CP.ClusterPairEngine)=!isempty(eng.list.edge_lists) &&
    any(e -> e.r_skin == zero(e.r_skin), eng.list.edge_lists)

_cluster_eltype(::CP.ClusterPairEngine{T}) where {T}=T

function ClusterBackend(eng,solver,q,typ,Vglobal;barostat=nothing,dsolver=nothing,dw=nothing,
                        mts_interval::Integer=1,dw2=nothing,replace_pairs::Bool=false,
                        replaces_sr_coul::Bool=false,has_outer_ext::Bool=false)
    meshed=solver!==nothing || dsolver!==nothing
    order=meshed ? copy(CP.mesh_order(eng)) : nothing
    perm=meshed ? copy(CP.mesh_perm(eng)) : nothing
    nsup=meshed ? CUDA.zeros(Int32,1) : nothing
    is_rank2=dsolver!==nothing && dw2!==nothing && hasfield(typeof(dsolver),:spec) && dsolver.spec.lb_rank==2
    tri=(is_rank2 && solver!==nothing && q!==nothing &&
         ES.tri_mesh_compatible(solver,dsolver)) ? ES.get_tri_workspace(solver,dsolver) : nothing
    dual=(tri===nothing && !is_rank2 && solver!==nothing && dsolver!==nothing && q!==nothing &&
          ES.dual_mesh_compatible(solver,dsolver)) ? ES.get_dual_workspace(solver,dsolver) : nothing
    spread_order=if order===nothing
        nothing
    else
        gb=_mesh_grid_bytes(solver,dsolver,dual,tri)
        (length(order)>2 && gb<=SPREAD_STRIDE_BYTES) ?
            CuArray(_spread_order(length(order),gb)) : order
    end
    # Disable host-baked Static14 when dynamic weights can mutate per-step q/s6, pairs are replaced, or custom pair functor is active.
    static14=(_dynamic_weights_active(solver,dsolver) || replace_pairs || CP._is_custom_pair(eng)) ?
        nothing : _build_static_14_table(eng,q,typ)
    mts=(meshed || has_outer_ext) ? Int(mts_interval) : 1
    mts>=1 || throw(ArgumentError("mts_interval must be >= 1; got $(mts_interval)"))
    T=_cluster_eltype(eng)
    N=eng.list.N
    f_slow=mts>1 ? (CUDA.zeros(T,N),CUDA.zeros(T,N),CUDA.zeros(T,N)) : nothing
    return ClusterBackend(eng,solver,q,typ,order,spread_order,perm,nsup,Vglobal,barostat,dsolver,dw,dual,
                          Int8(-1),static14,f_slow,mts,0,dw2,tri,replace_pairs,replaces_sr_coul,has_outer_ext,nothing)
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
    need_lj=eng.lj_excluded && L.npmax>0 &&
            (CP._is_custom_pair(eng) ? (eng.n_lj_nz>Int32(0)) :
             (eng.ljk!=CP.LJ_NONE && (eng.n_lj_nz>Int32(0) || (eng.dispersion && !in_rlist))))
    return need_coul,need_lj
end

# ---------- Mesh transform / gather wrappers (single, dual, TriMesh Rank-2, direct fc_i64) ----------

@inline function _method_has_kwarg(f,kw::Symbol,::Type{T1}) where {T1}
    for m in methods(f)
        kw in Base.kwarg_decl(m) || continue
        sig=Base.unwrap_unionall(m.sig)
        length(sig.parameters)>=2 && (sig.parameters[2]<:T1) && return true
    end
    return false
end

const _DUAL_MESH_HAS_PART = any(m -> :part in Base.kwarg_decl(m), methods(ES.dual_mesh_transform!))
const _COUL_GATHER_HAS_FC = _method_has_kwarg(ES.mesh_gather!, :fc_out, ES.ElectrostaticsSolver)
const _DISP_GATHER_HAS_FC = isdefined(ES, :mesh_gather_slot!) && _method_has_kwarg(ES.mesh_gather_slot!, :fc_out, ES.DispersionSolver)
const _DUAL_GATHER_HAS_FC = any(m -> :fc_out in Base.kwarg_decl(m), methods(ES.dual_mesh_gather!))
const _TRI_GATHER_HAS_FC = isdefined(ES, :tri_mesh_gather!) && any(m -> :fc_out in Base.kwarg_decl(m), methods(ES.tri_mesh_gather!))
const _TRI_TRANSFORM_HAS_POSQ = isdefined(ES, :tri_mesh_transform!) && any(m -> :posq in Base.kwarg_decl(m), methods(ES.tri_mesh_transform!))
const _TRI_HAS_CONCURRENT = isdefined(ES, :tri_mesh_transform!) && any(m -> :concurrent in Base.kwarg_decl(m), methods(ES.tri_mesh_transform!))
const _MESH_HAS_CONCURRENT = _method_has_kwarg(ES.mesh_transform!, :concurrent, ES.ElectrostaticsSolver)
const _DISP_HAS_CONCURRENT = _method_has_kwarg(ES.mesh_transform!, :concurrent, ES.DispersionSolver)
const _DUAL_HAS_CONCURRENT = any(m -> :concurrent in Base.kwarg_decl(m), methods(ES.dual_mesh_transform!))
const _BCC_HAS_SPLIT_MC = isdefined(ES, :_bcc_fft_z_energy!) && isdefined(ES, :_bcc_fft_bwd_from_spec!)
const _BCC_HAS_FWD_XY = isdefined(ES, :_bcc_fft_fwd_xy!)
const _MESH_HAS_SBH = _method_has_kwarg(ES.mesh_transform!, :sbh, ES.ElectrostaticsSolver)
const _DISP_HAS_SBH = _method_has_kwarg(ES.mesh_transform!, :sbh, ES.DispersionSolver)
const _DISP_SLOT_HAS_SBH = isdefined(ES, :mesh_gather_slot!) && _method_has_kwarg(ES.mesh_gather_slot!, :sbh, ES.DispersionSolver)
const _DUAL_HAS_SBH = any(m -> :sbh in Base.kwarg_decl(m), methods(ES.dual_mesh_transform!))
_can_hidden_grid_clear(b::ClusterBackend)=_has_mesh(b) && (b.dual===nothing || _DUAL_MESH_HAS_PART)
_gather_sets(b::ClusterBackend)=b.solver===nothing || ES.gather_sets(b.solver)
@inline _slot_force_scale(eng)=isdefined(CP,:_slot_force_scale) ? CP._slot_force_scale(eng) : eng.fixed_scale
function _zero_slot_forces!(eng)
    isdefined(CP,:zero_slot_forces!) ? CP.zero_slot_forces!(eng) :
        (eng.use_fixed64 ? fill!(eng.fc_i64,Int64(0)) : fill!(eng.fc,zero(eltype(eng.fc))))
    return nothing
end
@inline _list_s6_2(L)=hasproperty(L,:s6_2) ? getproperty(L,:s6_2) : nothing

@inline function _solver_fc_ok(s,pmin::Int,pmax::Int)::Bool
    s===nothing && return true
    (s.ws isa ES.BccMeshWorkspace || s.stencil isa ES.AbstractMidtownCubeSStencil) && return true
    P=ES._stencil_order(s.stencil)
    return P>=pmin && P<=pmax && !(s isa ES.ElectrostaticsSolver && ES.is_ik(s))
end

@inline function _mesh_gather_fc_ok(b::ClusterBackend)
    (b.perm!==nothing && b.nsup!==nothing && _gather_sets(b) && _mesh_any_smem(b)) || return false
    b.tri!==nothing && return _TRI_GATHER_HAS_FC && _solver_fc_ok(b.solver,4,6) && _solver_fc_ok(b.dsolver,4,6)
    b.dual!==nothing && return _DUAL_GATHER_HAS_FC && _solver_fc_ok(b.solver,4,6) && _solver_fc_ok(b.dsolver,4,6)
    return (b.solver===nothing || (_COUL_GATHER_HAS_FC && _solver_fc_ok(b.solver,1,8))) &&
           (b.dsolver===nothing || (_DISP_GATHER_HAS_FC && b.dw2===nothing && _solver_fc_ok(b.dsolver,1,8)))
end

function _mesh_clear!(b::ClusterBackend,r;geom=nothing)
    perm=b.perm; nsup=b.nsup
    if b.tri!==nothing
        ES.tri_mesh_transform!(b.tri,b.solver,b.dsolver,r...,b.q,b.dw,b.dw2,false,b.spread_order;geom,perm,nsup,part=:clear)
        return nothing
    elseif b.dual!==nothing
        _DUAL_MESH_HAS_PART && ES.dual_mesh_transform!(b.dual,b.solver,b.dsolver,r...,b.q,b.dw,false,b.spread_order;geom,perm,nsup,virial=false,part=:clear)
        return nothing
    end
    b.solver===nothing || ES.mesh_transform!(b.solver,r...,b.q,false,b.spread_order;geom,perm,nsup,virial=false,part=:clear)
    b.dsolver===nothing || ES.mesh_transform!(b.dsolver,r...,b.dw,false,b.spread_order;geom,perm,nsup,virial=false,part=:clear)
    return nothing
end

function _mesh_transform!(b::ClusterBackend,r,e::Bool,order;geom=nothing,virial::Bool=e,
                          precleared::Bool=false,part::Symbol=:all,posq=nothing,s6_slot=nothing,
                          s6_2_slot=nothing,bc=nothing,sbh=nothing,concurrent::Bool=false)
    perm=b.perm; nsup=b.nsup
    if b.tri!==nothing
        tkw=_TRI_TRANSFORM_HAS_POSQ ? (;virial,posq,s6_1_slot=s6_slot,s6_2_slot,s6_slot,bc,sbh) : (;)
        tckw=_TRI_HAS_CONCURRENT ? (;concurrent) : (;)
        if part!==:all
            return ES.tri_mesh_transform!(b.tri,b.solver,b.dsolver,r...,b.q,b.dw,b.dw2,e,order;geom,perm,nsup,part,tkw...,tckw...)
        elseif precleared
            ES.tri_mesh_transform!(b.tri,b.solver,b.dsolver,r...,b.q,b.dw,b.dw2,e,order;geom,perm,nsup,part=:spread_only,tkw...,tckw...)
            return ES.tri_mesh_transform!(b.tri,b.solver,b.dsolver,r...,b.q,b.dw,b.dw2,e,order;geom,perm,nsup,part=:fft,tkw...,tckw...)
        end
        return ES.tri_mesh_transform!(b.tri,b.solver,b.dsolver,r...,b.q,b.dw,b.dw2,e,order;geom,perm,nsup,tkw...,tckw...)
    end
    if b.dual!==nothing
        skw=_DUAL_HAS_SBH ? (;sbh) : (;)
        ckw=_DUAL_HAS_CONCURRENT ? (;concurrent) : (;)
        if part!==:all
            _DUAL_MESH_HAS_PART || throw(ArgumentError("Dual mesh does not support part=:$part"))
            return ES.dual_mesh_transform!(b.dual,b.solver,b.dsolver,r...,b.q,b.dw,e,order;geom,perm,nsup,virial,part,posq,s6_slot,bc,skw...,ckw...)
        elseif precleared && _DUAL_MESH_HAS_PART
            ES.dual_mesh_transform!(b.dual,b.solver,b.dsolver,r...,b.q,b.dw,e,order;geom,perm,nsup,virial,part=:spread_only,posq,s6_slot,bc,skw...,ckw...)
            return ES.dual_mesh_transform!(b.dual,b.solver,b.dsolver,r...,b.q,b.dw,e,order;geom,perm,nsup,virial,part=:fft,ckw...)
        end
        return ES.dual_mesh_transform!(b.dual,b.solver,b.dsolver,r...,b.q,b.dw,e,order;geom,perm,nsup,virial,posq,s6_slot,bc,skw...,ckw...)
    end
    qskw=_MESH_HAS_SBH ? (;sbh) : (;); dskw=_DISP_HAS_SBH ? (;sbh) : (;)
    qckw=_MESH_HAS_CONCURRENT ? (;concurrent) : (;); dckw=_DISP_HAS_CONCURRENT ? (;concurrent) : (;)
    if part!==:all
        if part===:pre_solve && _BCC_HAS_FWD_XY
            if b.solver!==nothing
                if _solver_is_bcc(b.solver)
                    ES.mesh_transform!(b.solver,r...,b.q,e,order;geom,perm,nsup,virial,part=:spread,posq,bc,qskw...,qckw...)
                    ES._bcc_fft_fwd_xy!(b.solver.ws)
                else
                    ES.mesh_transform!(b.solver,r...,b.q,e,order;geom,perm,nsup,virial,part,posq,bc,qskw...,qckw...)
                end
            end
            if b.dsolver!==nothing
                if _solver_is_bcc(b.dsolver)
                    ES.mesh_transform!(b.dsolver,r...,b.dw,e,order;geom,perm,nsup,virial,part=:spread,posq,s6_slot,bc,dskw...,dckw...)
                    ES._bcc_fft_fwd_xy!(b.dsolver.ws)
                else
                    ES.mesh_transform!(b.dsolver,r...,b.dw,e,order;geom,perm,nsup,virial,part,posq,s6_slot,bc,dskw...,dckw...)
                end
            end
            return nothing
        end
        b.solver===nothing || ES.mesh_transform!(b.solver,r...,b.q,e,order;geom,perm,nsup,virial,part,posq,bc,qskw...,qckw...)
        b.dsolver===nothing || ES.mesh_transform!(b.dsolver,r...,b.dw,e,order;geom,perm,nsup,virial,part,posq,s6_slot,bc,dskw...,dckw...)
        return nothing
    elseif precleared
        if b.solver!==nothing
            ES.mesh_transform!(b.solver,r...,b.q,e,order;geom,perm,nsup,virial,part=:spread_only,posq,bc,qskw...,qckw...)
            ES.mesh_transform!(b.solver,r...,b.q,e,order;geom,perm,nsup,virial,part=:fft,qckw...)
        end
        if b.dsolver!==nothing
            ES.mesh_transform!(b.dsolver,r...,b.dw,e,order;geom,perm,nsup,virial,part=:spread_only,posq,s6_slot,bc,dskw...,dckw...)
            ES.mesh_transform!(b.dsolver,r...,b.dw,e,order;geom,perm,nsup,virial,part=:fft,dckw...)
        end
        return nothing
    end
    b.solver===nothing || ES.mesh_transform!(b.solver,r...,b.q,e,order;geom,perm,nsup,virial,posq,bc,qskw...,qckw...)
    b.dsolver===nothing || ES.mesh_transform!(b.dsolver,r...,b.dw,e,order;geom,perm,nsup,virial,posq,s6_slot,bc,dskw...,dckw...)
    return nothing
end

function _disp_rank2_pass2!(b::ClusterBackend,r,f,energy,e::Bool,order;geom=nothing,f_scale::Real=1,launch::Bool=true)
    ds=b.dsolver; s6_2=b.dw2
    (ds===nothing || s6_2===nothing) && return nothing
    perm=b.perm; nsup=b.nsup; T=eltype(ds.ws.grid); sgn=ds.sign2
    dckw=_DISP_HAS_CONCURRENT ? (;concurrent=engine_config().mesh_parallel) : (;)
    launch && ES.mesh_transform!(ds,r...,s6_2,e,b.spread_order;geom,perm,nsup,virial=e,dckw...)
    if launch && sgn!=1.0
        ng=length(ds.ws.grid)
        @cuda threads=256 blocks=cld(ng,256) _scale_arr_kernel!(ds.ws.grid,T(sgn))
        e && (@cuda threads=32 blocks=1 _scale_arr_kernel!(ds.ws.acc,Float64(sgn)))
    end
    ES.mesh_gather!(ds,r...,s6_2,f...,energy,b.Vglobal,e,order;geom,set=false,add_virial=true,perm,nsup,f_scale,launch)
    if e && launch
        Lb=geom===nothing ? T.(ds.box) : geom
        N=length(r[1])
        delta_bg=(-sgn*ds.zcoef*ds.s6_2total)+(ds.zcoef*ds.s6total)
        N>0 && delta_bg!=0.0 && (@cuda threads=256 blocks=cld(N,256) _fix_rank2_pass2_kernel!(energy,s6_2,Lb,delta_bg))
        zsum=ds.zcoef*(ds.s6total^2+sgn*(ds.s6_2total^2))
        b.Vglobal!==nothing && zsum!=0.0 && (@cuda threads=32 blocks=1 _fix_rank2_virial_kernel!(b.Vglobal,Lb,zsum))
    end
    return nothing
end

function _mesh_gather!(b::ClusterBackend,r,f,energy,e::Bool,order;geom=nothing,set::Bool=false,
                       posq=nothing,s6_slot=nothing,s6_2_slot=nothing,bc=nothing,sbh=nothing,f_scale::Real=1,
                       fc_out=nothing,fc_scale::Real=0,launch::Bool=true)
    perm=b.perm; nsup=b.nsup
    if b.tri!==nothing
        tkw=_TRI_GATHER_HAS_FC ? (;posq,s6_1_slot=s6_slot,s6_2_slot,s6_slot,bc,sbh,
                                   (fc_out!==nothing ? (;fc_out,fc_scale) : (;))...) : (;)
        ES.tri_mesh_gather!(b.tri,b.solver,b.dsolver,r...,b.q,b.dw,b.dw2,f...,energy,b.Vglobal,e,order;
                            geom,set,perm,nsup,f_scale,launch,tkw...)
        return nothing
    end
    if b.dual!==nothing
        skw=_DUAL_HAS_SBH ? (;sbh) : (;)
        fkw=(_DUAL_GATHER_HAS_FC && fc_out!==nothing) ? (;fc_out,fc_scale) : (;)
        return ES.dual_mesh_gather!(b.dual,b.solver,b.dsolver,r...,b.q,b.dw,f...,energy,b.Vglobal,e,order;
                                    geom,set,perm,nsup,posq,s6_slot,bc,f_scale,launch,skw...,fkw...)
    end
    if b.solver!==nothing
        qskw=_MESH_HAS_SBH ? (;sbh) : (;)
        qfkw=(_COUL_GATHER_HAS_FC && fc_out!==nothing) ? (;fc_out,fc_scale) : (;)
        ES.mesh_gather!(b.solver,r...,b.q,f...,energy,b.Vglobal,e,order;geom,set,perm,nsup,posq,bc,f_scale,launch,qskw...,qfkw...)
    end
    if b.dsolver!==nothing
        if _DISP_GATHER_HAS_FC && fc_out!==nothing && b.dw2===nothing
            dslot_skw=_DISP_SLOT_HAS_SBH ? (;sbh) : (;)
            ES.mesh_gather_slot!(b.dsolver,r...,b.dw,f...,energy,b.Vglobal,e,order;geom,
                                 set=set && b.solver===nothing,add_virial=b.solver!==nothing,
                                 perm,nsup,posq,s6_slot,bc,f_scale,launch,dslot_skw...,fc_out,fc_scale)
        else
            dskw=_DISP_HAS_SBH ? (;sbh) : (;)
            ES.mesh_gather!(b.dsolver,r...,b.dw,f...,energy,b.Vglobal,e,order;geom,
                            set=set && b.solver===nothing,add_virial=b.solver!==nothing,perm,nsup,posq,s6_slot,bc,f_scale,launch,dskw...)
            b.dw2!==nothing && _disp_rank2_pass2!(b,r,f,energy,e,order;geom,f_scale,launch)
        end
    end
    return nothing
end

function _mesh_can_split_mc(b::ClusterBackend)
    b.tri!==nothing && return false
    b.dual!==nothing && return b.dual.use_compact_fft && b.dual.compact_fft!==nothing
    ok_q=b.solver===nothing || (_solver_is_bcc(b.solver) ?
        (_BCC_HAS_SPLIT_MC && !ES.is_ik(b.solver) && b.solver.ws isa ES.BccMeshWorkspace && b.solver.ws.fft_plan!==nothing) :
        (!ES.is_ik(b.solver) && !ES._is_useries_special_influence(b.solver.spec.influence) && b.solver.compact_fft && b.solver.ws.compact_fft!==nothing))
    ok_d=b.dsolver===nothing || (_solver_is_bcc(b.dsolver) ?
        (_BCC_HAS_SPLIT_MC && b.dw2===nothing && b.dsolver.ws isa ES.BccMeshWorkspace && b.dsolver.ws.fft_plan!==nothing) :
        (b.dw2===nothing && b.dsolver.compact_fft && b.dsolver.ws.compact_fft!==nothing))
    return ok_q && ok_d
end
@inline _bcc_green_packed(ws,G)=G isa Tuple ? G[4] : (G===nothing ? ws.green_packed : G)
@inline function _single_z_fwd_energy!(s,G)
    (_BCC_HAS_SPLIT_MC && _solver_is_bcc(s)) ?
        ES._bcc_fft_z_energy!(s.ws,_bcc_green_packed(s.ws,G),s.ws.acc) :
        ES._compact_fft_z_fwd_energy!(s.ws.compact_fft,s.ws.spec_flat,G===nothing ? s.ws.G : G,s.ws.Vc,s.ws.acc,true;virial=false)
end
@inline function _single_bwd_from_spec!(s,G)
    (_BCC_HAS_SPLIT_MC && _solver_is_bcc(s)) ?
        ES._bcc_fft_bwd_from_spec!(s.ws,_bcc_green_packed(s.ws,G)) :
        ES._compact_fft_bwd_from_spec!(s.ws.compact_fft,s.ws.grid_flat,s.ws.spec_flat,G===nothing ? s.ws.G : G)
end
function _mesh_z_fwd_energy!(b::ClusterBackend; Gq=nothing, Gd=nothing)
    if b.dual!==nothing
        ES._compact_fft_z_fwd_energy_dual!(b.dual.compact_fft,b.dual.spec2_flat,
            Gq===nothing ? b.solver.ws.G : Gq,b.solver.ws.Vc,Gd===nothing ? b.dsolver.ws.G : Gd,b.dsolver.ws.Vc,b.dual.acc,true;virial=false)
        return nothing
    end
    b.solver===nothing || _single_z_fwd_energy!(b.solver,Gq)
    b.dsolver===nothing || _single_z_fwd_energy!(b.dsolver,Gd)
    return nothing
end
function _mesh_bwd_from_spec!(b::ClusterBackend; Gq=nothing, Gd=nothing)
    if b.dual!==nothing
        ES._compact_fft_bwd_from_spec_dual!(b.dual.compact_fft,b.dual.grid2_flat,b.dual.spec2_flat,
            Gq===nothing ? b.solver.ws.G : Gq,Gd===nothing ? b.dsolver.ws.G : Gd)
        return nothing
    end
    b.solver===nothing || _single_bwd_from_spec!(b.solver,Gq)
    b.dsolver===nothing || _single_bwd_from_spec!(b.dsolver,Gd)
    return nothing
end
function _store_trace_virial!(b::ClusterBackend;geom=nothing)
    if b.tri!==nothing
        sq=b.solver; sd=b.dsolver
        Lb=geom===nothing ? eltype(b.tri.grids).(sq.box) : geom
        ubg_q=sq.spec.net_charge===:background ? (-Float64(sq.C)*sq.bgcoef*(sq.qtotal^2)) : 0.0
        ubg_d=-sd.zcoef*(sd.s6total^2+sd.sign2*(sd.s6_2total^2))
        @cuda threads=32 blocks=1 ES._store_dual_global_virial_kernel!(b.Vglobal,b.tri.acc,Lb,ubg_q+ubg_d)
        return nothing
    end
    b.dual===nothing || return ES._store_dual_global_virial!(b.Vglobal,b.dual,b.solver,b.dsolver,geom)
    b.solver===nothing || ES._store_global_virial!(b.Vglobal,b.solver,geom)
    b.dsolver===nothing || ES._update_dispersion_global_virial!(b.Vglobal,b.dsolver,geom;add=b.solver!==nothing)
    return nothing
end
