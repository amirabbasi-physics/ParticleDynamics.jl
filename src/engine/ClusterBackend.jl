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

"""
    EngineConfig(; skin=NaN, cell_sub=0, mesh_priority=false, mesh_parallel=true,
                   batch_graph=true, max_batch_steps=20, max_super_batch_steps=50,
                   max_cached_batches=16, diagnostics=false)

Immutable tuning and diagnostic configuration for `DeviceEngine`.
Hashed into `StateEngine._fingerprint` so cached graphs never desync with active knobs.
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
end

function EngineConfig(; skin::Real=NaN,
                      cell_sub::Integer=0,
                      mesh_priority::Bool=false,
                      mesh_parallel::Bool=true,
                      batch_graph::Bool=true,
                      max_batch_steps::Integer=20,
                      max_super_batch_steps::Integer=50,
                      max_cached_batches::Integer=16,
                      diagnostics::Bool=false)
    return EngineConfig(Float64(skin), Int(cell_sub), mesh_priority, mesh_parallel,
                        batch_graph, Int(max_batch_steps), Int(max_super_batch_steps),
                        Int(max_cached_batches), diagnostics)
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
           a.diagnostics == b.diagnostics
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
                       diagnostics::Bool=base.diagnostics)
    return EngineConfig(; skin, cell_sub, mesh_priority, mesh_parallel,
                        batch_graph, max_batch_steps, max_super_batch_steps,
                        max_cached_batches, diagnostics)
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

function ClusterBackend(eng,solver,q,typ,Vglobal;barostat=nothing,dsolver=nothing,dw=nothing)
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
    return ClusterBackend(eng,solver,q,typ,order,spread_order,perm,nsup,Vglobal,barostat,dsolver,dw,dual,Int8(-1),static14)
end

_has_mesh(b::ClusterBackend)=b.solver!==nothing || b.dsolver!==nothing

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

@inline _cb_rsqrt_approx_f32(x::Float32)=ccall("llvm.nvvm.rsqrt.approx.ftz.f",llvmcall,Cfloat,(Cfloat,),x)
@inline function _cb_rsqrt(x::Float32)
    y=_cb_rsqrt_approx_f32(x)
    return y*fma(-0.5f0*x,y*y,1.5f0)
end
@inline _cb_rsqrt(x::Float64)=CUDA.rsqrt(x)

function _validate_static_14_kernel!(static_ok,counts,pc,ljin,
                                     n_coul_exp::Int32,n_lj_exp::Int32,
                                     ::Val{CHECK_COUL},::Val{CHECK_LJ}) where {CHECK_COUL,CHECK_LJ}
    tid=threadIdx().x
    bdim=blockDim().x
    pc_c=CUDA.Const(pc); ljin_c=CUDA.Const(ljin)
    @inbounds begin
        ok=counts[CP.CL_ERR]==Int32(0)
        if CHECK_COUL
            ok&=(counts[CP.CL_NP]==n_coul_exp)
        end
        if CHECK_LJ
            ok&=(counts[CP.CL_NLJ]==n_lj_exp)
        end
        if ok && CHECK_COUL
            k=tid
            while k<=n_coul_exp
                if !(pc_c[k]>zero(eltype(pc)))
                    ok=false; break
                end
                k+=bdim
            end
        end
        if ok && CHECK_LJ
            k=tid
            while k<=n_lj_exp
                if ljin_c[k]==UInt8(0)
                    ok=false; break
                end
                k+=bdim
            end
        end
        sh=CuStaticSharedArray(Int32,32)
        lane=(tid-Int32(1)) & Int32(31)
        wid=(tid-Int32(1))>>Int32(5)
        w_ok=CUDA.vote_all_sync(0xffffffff,ok)
        lane==Int32(0) && (sh[wid+Int32(1)]=w_ok ? Int32(1) : Int32(0))
        sync_threads()
        if wid==Int32(0)
            nwarps=(bdim+Int32(31))>>Int32(5)
            v=lane<nwarps ? (sh[lane+Int32(1)]!=Int32(0)) : true
            all_ok=CUDA.vote_all_sync(0xffffffff,v)
            lane==Int32(0) && (static_ok[1]=all_ok ? Int32(1) : Int32(0))
        end
    end
    return nothing
end

function _validate_static_14!(b::ClusterBackend)
    s14=b.static14
    s14===nothing && return nothing
    L=b.eng.list
    @cuda threads=256 blocks=1 _validate_static_14_kernel!(
        s14.static_ok,L.counts,L.pc,L.ljin,s14.n_coul_exp,s14.n_lj_exp,
        Val(s14.check_coul),Val(s14.check_lj))
    return nothing
end

@inline function _emit_14_pair!(fx,fy,fz,Epot,V,vtr,i::Int32,j::Int32,
                                dx::T,dy::T,dz::T,r2::T,f::T,u::T,::Val{E}) where {T,E}
    @inbounds begin
        if f!=zero(T)
            fxij=f*dx; fyij=f*dy; fzij=f*dz
            Definitions.@red fx[i]+=fxij; Definitions.@red fy[i]+=fyij; Definitions.@red fz[i]+=fzij
            Definitions.@red fx[j]-=fxij; Definitions.@red fy[j]-=fyij; Definitions.@red fz[j]-=fzij
            vtr===nothing || Definitions.@red vtr[1]+=Float64(f*r2)
            if E
                w1=T(0.5)*fxij*dx; w2=T(0.5)*fyij*dy; w3=T(0.5)*fzij*dz
                w4=T(0.5)*fxij*dy; w5=T(0.5)*fxij*dz; w6=T(0.5)*fyij*dz
                Definitions.@red V[i,1]+=w1; Definitions.@red V[j,1]+=w1
                Definitions.@red V[i,2]+=w2; Definitions.@red V[j,2]+=w2
                Definitions.@red V[i,3]+=w3; Definitions.@red V[j,3]+=w3
                Definitions.@red V[i,4]+=w4; Definitions.@red V[j,4]+=w4
                Definitions.@red V[i,5]+=w5; Definitions.@red V[j,5]+=w5
                Definitions.@red V[i,6]+=w6; Definitions.@red V[j,6]+=w6
            end
        end
        if E && u!=zero(T)
            h=T(0.5)*u
            Definitions.@red Epot[i]+=h
            Definitions.@red Epot[j]+=h
        end
    end
    return nothing
end

function _fused_static_14_kernel!(fx,fy,fz,Epot,V,ij,c0,ce,static_ok,dyn,
                                  rx,ry,rz,box::Union{NTuple{3,T},AbstractVector{T}},counts,
                                  disp::DPL,ljsw::CP.LJClusterSwitch{T,VDWMOD},
                                  ::Val{LJK},::Val{E},::Val{DISP},::Val{CHECK_COUL},::Val{CHECK_LJ},vtr) where {T,DPL,VDWMOD,LJK,E,DISP,CHECK_COUL,CHECK_LJ}
    @inbounds counts[CP.CL_ERR]!=Int32(0) && return nothing
    Lx,Ly,Lz=Definitions.box_lengths(box,Val(3))
    hx=T(0.5)*Lx; hy=T(0.5)*Ly; hz=T(0.5)*Lz
    rx_c=CUDA.Const(rx); ry_c=CUDA.Const(ry); rz_c=CUDA.Const(rz)
    tid0=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    if @inbounds static_ok[1]==Int32(1)
        M=length(ij)%Int32
        tid0>M && return nothing
        ij_c=CUDA.Const(ij); c0_c=CUDA.Const(c0); ce_c=CUDA.Const(ce)
        @inbounds begin
            pij=ij_c[tid0]
            i=pij[1].value; j=pij[2].value
            v4=c0_c[tid0]
            qq=v4[1].value; c6_6=v4[2].value; c12_12=v4[3].value; lrc2=v4[4].value
            dx=Definitions.periodic_delta(rx_c[i],rx_c[j],hx,Lx)
            dy=Definitions.periodic_delta(ry_c[i],ry_c[j],hy,Ly)
            dz=Definitions.periodic_delta(rz_c[i],rz_c[j],hz,Lz)
            r2=fma(dx,dx,fma(dy,dy,dz*dz))
            rinv=_cb_rsqrt(r2)
            rinv2=rinv*rinv
            f=qq*rinv2*rinv
            u=E ? (qq*rinv) : zero(T)
            if DISP
                e4=ce_c[tid0]
                c6_s=e4[1].value; c12_s=e4[2].value; c6m_s=e4[3].value; esh_s=e4[4].value
                if c6_s!=zero(T) || c12_s!=zero(T) || c6m_s!=zero(T) || esh_s!=zero(T)
                    ir6=rinv2*rinv2*rinv2
                    if r2<lrc2
                        flj=fma(c12_12,ir6,-T(6)*c6m_s)*ir6*rinv2
                        E && (u+=(c12_s*ir6*ir6-esh_s)-c6m_s*ir6)
                        if LJK!=CP.LJ_SEPARABLE && LJK!=CP.LJ_UNIFORM
                            dc6_s=c6_s-c6m_s
                            if dc6_s!=zero(T)
                                t=clamp((r2*rinv-disp.rsw)*disp.inv_dw,zero(T),one(T))
                                t2=t*t
                                sw=one(T)+(t2*t)*muladd(t,muladd(T(-6),t,T(15)),T(-10))
                                om=one(T)-t
                                dsw=T(-30)*t2*om*om*disp.inv_dw
                                u0_dc=-dc6_s*ir6
                                f0_dc=-T(6)*dc6_s*ir6*rinv2
                                flj+=sw*f0_dc-(dsw*rinv)*u0_dc
                                E && (u+=sw*u0_dc)
                            end
                        end
                        f+=flj
                    else
                        f+=-T(6)*c6m_s*ir6*rinv2
                        E && (u+=-c6m_s*ir6)
                    end
                end
            elseif r2<lrc2
                ir6=rinv2*rinv2*rinv2
                if VDWMOD==1
                    r=r2*rinv
                    xs=max(r-ljsw.rsw,zero(T))
                    xs2=xs*xs; xs3=xs2*xs; xs4=xs2*xs2
                    f0=fma(c12_12,ir6,-c6_6)*ir6*rinv2
                    df=c12_12*muladd(ljsw.B12,xs3,ljsw.A12*xs2)-c6_6*muladd(ljsw.B6,xs3,ljsw.A6*xs2)
                    f+=f0-df*rinv
                    if E
                        e4=ce_c[tid0]
                        c6_s=e4[1].value; c12_s=e4[2].value
                        u0=c12_s*(ir6*ir6-ljsw.C12)-c6_s*(ir6-ljsw.C6)
                        du=c12_12*muladd(ljsw.B12/T(4),xs4,(ljsw.A12/T(3))*xs3)-
                           c6_6*muladd(ljsw.B6/T(4),xs4,(ljsw.A6/T(3))*xs3)
                        u+=u0+du
                    end
                elseif VDWMOD==2
                    t=clamp((r2*rinv-ljsw.rsw)*ljsw.inv_d,zero(T),one(T))
                    t2=t*t
                    sw=one(T)+(t2*t)*muladd(t,muladd(T(-6),t,T(15)),T(-10))
                    om=one(T)-t
                    dsw=T(-30)*t2*om*om*ljsw.inv_d
                    e4=ce_c[tid0]
                    c6_s=e4[1].value; c12_s=e4[2].value
                    f0=fma(c12_12,ir6,-c6_6)*ir6*rinv2
                    u0=fma(c12_s,ir6,-c6_s)*ir6
                    f+=sw*f0-(dsw*rinv)*u0
                    E && (u+=sw*u0)
                else
                    f=fma(fma(c12_12,ir6,-c6_6),ir6*rinv2,f)
                    if E
                        e4=ce_c[tid0]
                        c6_s=e4[1].value; c12_s=e4[2].value; esh_s=e4[4].value
                        u+=fma(c12_s,ir6,-c6_s)*ir6-esh_s
                    end
                end
            end
            _emit_14_pair!(fx,fy,fz,Epot,V,vtr,i,j,dx,dy,dz,r2,f,u,Val(E))
        end
        return nothing
    end
    # Rare out-of-list fallback: exact dynamic traversal over L.pi/pj/pc and L.lji/ljj/ljs/ljin
    pi_a,pj_a,pc_a,q_a,C_coul,li_a,lj_a,ls_a,lin_a,typ_a,s6t_a,ljp_a,ntypes=dyn
    stride=gridDim().x*blockDim().x
    if CHECK_COUL
        n_sp=@inbounds counts[CP.CL_NP]
        k=tid0
        while k<=n_sp
            @inbounds begin
                i=pi_a[k]; j=pj_a[k]
                dx=Definitions.periodic_delta(rx_c[i],rx_c[j],hx,Lx)
                dy=Definitions.periodic_delta(ry_c[i],ry_c[j],hy,Ly)
                dz=Definitions.periodic_delta(rz_c[i],rz_c[j],hz,Lz)
                r2=fma(dx,dx,fma(dy,dy,dz*dz))
                rinv=_cb_rsqrt(r2)
                s=pc_a[k]*C_coul*q_a[i]*q_a[j]
                f=s*rinv*rinv*rinv
                u=E ? (s*rinv) : zero(T)
                _emit_14_pair!(fx,fy,fz,Epot,V,vtr,i,j,dx,dy,dz,r2,f,u,Val(E))
            end
            k+=stride
        end
    end
    if CHECK_LJ
        n_lj=@inbounds counts[CP.CL_NLJ]
        k=tid0
        while k<=n_lj
            @inbounds begin
                i=li_a[k]; j=lj_a[k]; sc=ls_a[k]; inl=lin_a[k]!=UInt8(0)
                dx=Definitions.periodic_delta(rx_c[i],rx_c[j],hx,Lx)
                dy=Definitions.periodic_delta(ry_c[i],ry_c[j],hy,Ly)
                dz=Definitions.periodic_delta(rz_c[i],rz_c[j],hz,Lz)
                r2=fma(dx,dx,fma(dy,dy,dz*dz))
                if LJK==CP.LJ_MIXED
                    m4e,_,mf2,esh=ljp_a[1]
                    sij=T(0.5)*(s6t_a[i]+s6t_a[j]); s2=sij*sij; s6v=s2*s2*s2
                    c6=m4e*s6v; c12=c6*s6v; lrc2=mf2*s2; c6m=c6
                else
                    ti=typ_a[i]; tj=typ_a[j]
                    c6,c12,lrc2,esh=ljp_a[(ti-Int32(1))*ntypes+tj]
                    c6m=DISP ? (s6t_a[ti]*s6t_a[tj]) : c6
                end
                f=zero(T); u=zero(T)
                if DISP
                    rinv2=one(T)/r2
                    ir6=rinv2*rinv2*rinv2
                    if inl
                        if r2<lrc2
                            f=(T(12)*c12*ir6-T(6)*c6m)*ir6*rinv2
                            E && (u=(c12*ir6*ir6-esh)-c6m*ir6)
                            if LJK!=CP.LJ_SEPARABLE && LJK!=CP.LJ_UNIFORM
                                dc6=c6-c6m
                                rinv=_cb_rsqrt(r2)
                                t=clamp((r2*rinv-disp.rsw)*disp.inv_dw,zero(T),one(T))
                                t2=t*t
                                sw=one(T)+(t2*t)*muladd(t,muladd(T(-6),t,T(15)),T(-10))
                                om=one(T)-t
                                dsw=T(-30)*t2*om*om*disp.inv_dw
                                u0_dc=-dc6*ir6
                                f0_dc=-T(6)*dc6*ir6*rinv2
                                f+=sw*f0_dc-(dsw*rinv)*u0_dc
                                E && (u+=sw*u0_dc)
                            end
                        else
                            f=-T(6)*c6m*ir6*rinv2
                            E && (u=-c6m*ir6)
                        end
                        f*=sc; E && (u*=sc)
                    else
                        d=one(T)-sc
                        f=T(6)*d*c6m*ir6*rinv2
                        E && (u=d*c6m*ir6)
                    end
                    _emit_14_pair!(fx,fy,fz,Epot,V,vtr,i,j,dx,dy,dz,r2,f,u,Val(E))
                elseif inl && r2<lrc2
                    rinv2=one(T)/r2
                    ir6=rinv2*rinv2*rinv2
                    if VDWMOD==1
                        rinv=_cb_rsqrt(r2)
                        r=r2*rinv
                        xs=max(r-ljsw.rsw,zero(T))
                        xs2=xs*xs; xs3=xs2*xs; xs4=xs2*xs2
                        f0=(T(12)*c12*ir6-T(6)*c6)*ir6*rinv2
                        df=c12*T(12)*muladd(ljsw.B12,xs3,ljsw.A12*xs2)-c6*T(6)*muladd(ljsw.B6,xs3,ljsw.A6*xs2)
                        f=sc*(f0-df*rinv)
                        if E
                            u0=c12*(ir6*ir6-ljsw.C12)-c6*(ir6-ljsw.C6)
                            du=c12*T(12)*muladd(ljsw.B12/T(4),xs4,(ljsw.A12/T(3))*xs3)-
                               c6*T(6)*muladd(ljsw.B6/T(4),xs4,(ljsw.A6/T(3))*xs3)
                            u=sc*(u0+du)
                        end
                    elseif VDWMOD==2
                        rinv=_cb_rsqrt(r2)
                        t=clamp((r2*rinv-ljsw.rsw)*ljsw.inv_d,zero(T),one(T))
                        t2=t*t
                        sw=one(T)+(t2*t)*muladd(t,muladd(T(-6),t,T(15)),T(-10))
                        om=one(T)-t
                        dsw=T(-30)*t2*om*om*ljsw.inv_d
                        f0=(T(12)*c12*ir6-T(6)*c6)*ir6*rinv2
                        u0=(c12*ir6-c6)*ir6
                        f=sc*(sw*f0-(dsw*rinv)*u0)
                        E && (u=sc*(sw*u0))
                    else
                        f=sc*((T(12)*c12*ir6-T(6)*c6)*ir6*rinv2)
                        E && (u=sc*((c12*ir6-c6)*ir6-esh))
                    end
                    _emit_14_pair!(fx,fy,fz,Epot,V,vtr,i,j,dx,dy,dz,r2,f,u,Val(E))
                end
            end
            k+=stride
        end
    end
    return nothing
end

function _enqueue_exceptions!(eng::CP.ClusterPairEngine{T},rx,ry,rz,q,typ,fx,fy,fz,Epot,V,
                              compute_energy::Bool;trace::Bool=false,in_rlist::Bool=false,static14=nothing) where {T}
    L=eng.list
    charged=eng.coulomb && q!==nothing
    need_coul,need_lj=_has_active_exceptions(eng,q,in_rlist)
    c=eng.corrections
    if static14!==nothing && (need_coul || need_lj)
        s14=static14::Static14Table{T}
        M=length(s14.ij)
        th,bl=CP._launch1(max(M,256))
        typ_arr=c!==nothing ? c.typ : L.ones
        q_arg=charged ? q : L.qs
        ljk_restore=eng.ljk==CP.LJ_LB_SHARED ? CP.LJ_TABLE_GLOBAL : eng.ljk
        dyn=(L.pi,L.pj,L.pc,q_arg,eng.coul.C,L.lji,L.ljj,L.ljs,L.ljin,typ_arr,eng.s6t,eng.ljp,eng.ntypes)
        @cuda threads=th blocks=bl _fused_static_14_kernel!(
            fx,fy,fz,Epot,V,s14.ij,s14.c0,s14.ce,s14.static_ok,dyn,
            rx,ry,rz,L.geom,L.counts,eng.disp,eng.ljsw,
            Val(ljk_restore),Val(compute_energy),Val(eng.dispersion),
            Val(s14.check_coul),Val(s14.check_lj),trace ? eng.vtrace : nothing)
    else
        if need_coul
            th,bl=CP._launch1(min(L.npmax,max(Int(eng.n_coul_nz),256)))
            @cuda threads=th blocks=bl CP._scaled_pairs_kernel!(fx,fy,fz,Epot,V,L.pi,L.pj,L.pc,rx,ry,rz,q,
                                                                eng.coul.C,L.geom,L.counts,Val(compute_energy),
                                                                trace ? eng.vtrace : nothing)
        end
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
    end
    if c!==nothing && compute_energy && charged && c.coul_shift!==nothing && eng.coul.eshift!=zero(T)
        th,bl=CP._launch1(length(c.coul_shift[1]))
        @cuda threads=th blocks=bl CP._coulomb_shift_kernel!(Epot,c.coul_shift...,rx,ry,rz,q,eng.coul.C,
                                                             eng.coul.rc2,eng.coul.eshift,L.geom,L.counts)
    end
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
function _copy_mesh_order_perm_kernel!(dst_order,src_order,dst_perm,src_perm,dst_nsup,src_nsup,
                                       nsup_idx::Int32,counts,::Val{COPY_PERM},::Val{ALWAYS}) where {COPY_PERM,ALWAYS}
    ALWAYS || (@inbounds counts[CP.CL_BUILD]==Int32(0) && return nothing)
    i=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    @inbounds begin
        i<=length(dst_order) && (dst_order[i]=src_order[i])
        if COPY_PERM
            i==Int32(1) && (dst_nsup[1]=src_nsup[nsup_idx])
            i<=length(dst_perm) && (dst_perm[i]=src_perm[i])
        end
    end
    return nothing
end
@inline function _solver_smem_mesh(s)
    s===nothing && return false
    hasfield(typeof(s),:smem_mesh) && return Bool(getfield(s,:smem_mesh))
    hasfield(typeof(s),:ws) && hasfield(typeof(s.ws),:smem_mesh) && return Bool(getfield(s.ws,:smem_mesh))
    return true
end
@inline _mesh_any_smem(b::ClusterBackend)=_solver_smem_mesh(b.solver) || _solver_smem_mesh(b.dsolver)

function _kcopy_mesh_order_perm!(b::ClusterBackend,always::Bool)
    eng=b.eng
    copy_perm=_mesh_any_smem(b)
    src_order=CP.mesh_order(eng)
    if copy_perm
        src_perm=CP.mesh_perm(eng)
        src_nsup,nsup_idx=CP.mesh_nsup_src(eng)
        n=max(length(b.order),length(b.perm),1)
        @cuda threads=256 blocks=cld(n,256) _copy_mesh_order_perm_kernel!(
            b.order,src_order,b.perm,src_perm,b.nsup,src_nsup,Int32(nsup_idx),eng.list.counts,Val(true),Val(always))
    else
        n=max(length(b.order),1)
        @cuda threads=256 blocks=cld(n,256) _copy_mesh_order_perm_kernel!(
            b.order,src_order,b.order,src_order,b.order,src_order,Int32(1),eng.list.counts,Val(false),Val(always))
    end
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
function cluster_step_parts(run,b::ClusterBackend;energy::Bool,resume::Integer=0,event::Bool=false,virial::Bool=false,
                            fast::Bool=false,known::Symbol=:none,allow_exc_post::Bool=false,
                            skip_pack::Bool=false,skip_drift::Bool=false,
                            opts::StepCaptureOpts=DEFAULT_CAPTURE_OPTS)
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
    self_pack=!skip_drift && !skip_pack && _can_fuse_posq(run,b) && _cc_feature(run)===nothing && !event && !heun && !keep && resume==0 && known!==:build
    do_skip_pack=skip_pack || self_pack
    hstep=hs ? (ws.state,NL.DN_STEP) : nothing
    decide=() -> CP.enqueue_decide!(eng,r...;step=hstep)
    # fast path (W1 reduced the displacements): only the decision, except after a pressure
    # event (positions scaled after W1) and on recovery resumes, which re-measure.
    # With fixed intervals (`nstlist > 0`), `_decide_kernel!` only checks non-finite `br`,
    # which the fast-path kernels already reduce even when ConstraintClusters are attached.
    d0=rw_fast_path(run) && !event && (_cc_feature(run)===nothing || L.nstlist>0) ? () -> CP.enqueue_decide_only!(eng;step=hstep) : decide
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
    join=() -> begin
        early ? scatter(energy;add=true)() : gather(energy)()
        # the mesh's copy of the cluster order/perm changes only at a build: skip on fast steps
        # and guard on `counts[CL_BUILD] != 0` on prune/plain steps.
        if _has_mesh(b) && !fast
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
    return sections,pairs(energy;scattered=!early),mesh(energy;final=true),join,after,side,exc_post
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
