# Included in ParticleDynamics.DeviceEngine. Water & solute fast-path policy:
# `StepCaptureOpts`, eligibility predicates, occupancy-aware warp launch sizing,
# and immutable per-step BAOAB Float32 constants (`WaterBaoabDF64`).

const RW_FAST_FEATURES=(UnwrapFeature,MassFeature,BondFeature,BondedTermsFeature,RigidWaterFeature,ConstraintClustersFeature,COMRemoverFeature)
"""Compile-time register cap constant for 3-lane warp-cooperative `:df64` rigid-water kernels."""
const RW_DF64_MAXREGS=96

"""Explicit capture-time control options for step graph construction (immutable, reentrant).
- `write_ekin`: plain BAOAB steps skip per-atom `Ekin` stores (refreshed at boundaries).
- `cc_skip_drift` / `cc_skip_kick`: place water and solute+ConstraintClusters on concurrent child-graph branches."""
struct StepCaptureOpts
    write_ekin::Bool
    cc_skip_drift::Bool
    cc_skip_kick::Bool
end
const DEFAULT_CAPTURE_OPTS=StepCaptureOpts(true,false,false)

function _features_after_kick!(run;energy::Bool,opts::StepCaptureOpts=DEFAULT_CAPTURE_OPTS,launch::Bool=true)
    for f in run.features
        opts.cc_skip_kick && f isa ConstraintClustersFeature && continue
        after_kick!(run,f;energy,launch)
    end
    return nothing
end

@inline function _rw_settle_mode(::Type{T},ws) where {T}
    T===Float64 && return :f64
    return (isdefined(RWC,:effective_settle_mode) && applicable(RWC.effective_settle_mode,ws)) ?
        RWC.effective_settle_mode(ws) : RWC.effective_settle_mode(T)
end
@inline function _cc_use_f64(::Type{T},ws) where {T}
    T===Float64 && return true
    return (isdefined(CC,:use_constraint_f64) && applicable(CC.use_constraint_f64,ws)) ?
        CC.use_constraint_f64(ws) : CC.CONSTRAINT_F64[]
end
@inline function _cc_mode(::Type{T},ws) where {T}
    T===Float64 && return :f64
    return (isdefined(CC,:effective_constraint_mode) && applicable(CC.effective_constraint_mode,ws)) ?
        CC.effective_constraint_mode(ws) : (_cc_use_f64(T,ws) ? :f64 : :f32)
end

_cc_feature(run)=(i=findfirst(f->f isa ConstraintClustersFeature,run.features); i===nothing ? nothing : run.features[i])
_rw_feature_or_nothing(run)=(i=findfirst(f->f isa RigidWaterFeature,run.features); i===nothing ? nothing : run.features[i])

@inline function _cc_vv_fast_ok(run,cc)
    cc===nothing && return true
    T=eltype(run.r[1])
    T===Float32 || return false
    cws=cc.ws
    _,n4=CC.star_range(cws.stars,4)
    return n4==0 && cws.general.n==0 && _cc_mode(T,cws) in (:df64,:f32)
end

@inline function _rw_self_pack_ok(run)
    cc=_cc_feature(run)
    cc===nothing && return true
    th=run.thermostat
    return (th isa LangevinData && th.scheme==LANGEVIN_BAOAB) ||
           ((th===nothing || th isa CSVRData) && _cc_vv_fast_ok(run,cc))
end

"""Does `run` take the rigid-water fast path (cluster pairs, rigid water + optional solute
with masses/bonded terms/unwrapping, NVE, single-bath CSVR with or without warp-compatible
star constraint clusters, or BAOAB with or without constraint clusters)?"""
function rw_fast_path(run)
    run.cluster===nothing && return false
    th=run.thermostat
    cc=_cc_feature(run)
    th_ok=(th===nothing) ||
          (th isa LangevinData && th.scheme==LANGEVIN_BAOAB) ||
          (th isa CSVRData && nbaths(th)==1 && th.all_bath1 && _cc_vv_fast_ok(run,cc))
    th_ok || return false
    i=findfirst(f->f isa RigidWaterFeature,run.features)
    i===nothing && return false
    all(f->any(F->f isa F,RW_FAST_FEATURES),run.features) || return false
    nw=length(run.features[i].ws.atoms)
    0<3*nw<=length(run.r[1]) || return false
    return true
end
_rw_feature(run)=run.features[findfirst(f->f isa RigidWaterFeature,run.features)]

struct WaterBaoabDF64
    uniform::Bool
    gO::Float32; sO::Float32; cO::Float32; rrO::Float32
    gH::Float32; sH::Float32; cH::Float32; rrH::Float32
end
@inline function _make_water_baoab_df64(wc::WaterBaoabConsts)
    return WaterBaoabDF64(
        wc.uniform,
        Float32(wc.gO), Float32(wc.sO), Float32(wc.cO), Float32(wc.rrO),
        Float32(wc.gH), Float32(wc.sH), Float32(wc.cH), Float32(wc.rrH),
    )
end

_rw_unwrap(run)=(i=findfirst(f->f isa UnwrapFeature,run.features); i===nothing ? nothing : run.features[i].arrays)
_rw_uniform(w)=w.maxiter>Int32(0) && w.settle.symmetric_geom && w.settle.uniform_mass
_rw_use_df64(::Type{T},w) where {T}=(T===Float32) && (_rw_settle_mode(T,w)===:df64) && _rw_uniform(w)
_rw_use_warp(::Type{T},w) where {T}=(T===Float32) && (_rw_settle_mode(T,w) in (:df64,:f32)) && _rw_uniform(w)
_rw_df64_blocks(nw::Int,nsol::Int,sol::Bool)=cld(cld(nw,10)+(sol ? cld(nsol,32) : 0),4)

# Dynamic occupancy-aware `(threads, blocks)` for 3-lane warp-cooperative rigid-water kernels
# (queries `CUDA.attribute` and compiled `CUDA.registers(k)` on the active GPU; zero hardcoded device constants).
function _rw_df64_launch_cfg(nw::Int,nsol::Int,sol::Bool,reg_est::Int=48)
    dev=CUDA.device()
    warp_sz=CUDA.attribute(dev,CUDA.DEVICE_ATTRIBUTE_WARP_SIZE)
    max_regs_sm=CUDA.attribute(dev,CUDA.DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR)
    max_blks_sm=CUDA.attribute(dev,CUDA.DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR)
    max_thr_sm=CUDA.attribute(dev,CUDA.DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR)
    regs=max(reg_est,1)
    best_thr=4*warp_sz; best_occ=0
    for thr in (2*warp_sz,3*warp_sz,4*warp_sz)
        blks_reg=max_regs_sm÷(regs*thr)
        blks=min(max_blks_sm,max_thr_sm÷thr,blks_reg)
        occ=blks*thr
        if occ>best_occ
            best_occ=occ; best_thr=thr
        end
    end
    total_warps=cld(nw,10)+(sol ? cld(nsol,warp_sz) : 0)
    bl=cld(total_warps,best_thr÷warp_sz)
    return best_thr,bl
end
_rw_df64_launch_cfg(k::CUDA.HostKernel,nw::Int,nsol::Int,sol::Bool)=
    _rw_df64_launch_cfg(nw,nsol,sol,Int(CUDA.registers(k)))

function _cc_warp_launch_cfg(total_warps::Int,reg_est::Int=64)
    dev=CUDA.device()
    warp_sz=CUDA.attribute(dev,CUDA.DEVICE_ATTRIBUTE_WARP_SIZE)
    max_regs_sm=CUDA.attribute(dev,CUDA.DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR)
    max_blks_sm=CUDA.attribute(dev,CUDA.DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR)
    max_thr_sm=CUDA.attribute(dev,CUDA.DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR)
    regs=max(reg_est,1)
    best_thr=2*warp_sz; best_occ=0
    for thr in (2*warp_sz,4*warp_sz)
        blks_reg=max_regs_sm÷(regs*thr)
        blks=min(max_blks_sm,max_thr_sm÷thr,blks_reg)
        occ=blks*thr
        if occ>best_occ
            best_occ=occ; best_thr=thr
        end
    end
    return best_thr,cld(max(total_warps,1),best_thr÷warp_sz)
end
_cc_warp_launch_cfg(k::CUDA.HostKernel,total_warps::Int)=
    _cc_warp_launch_cfg(total_warps,Int(CUDA.registers(k)))

function _dry_cluster_baoab_ok(run)
    run.cluster===nothing && return false
    _rw_feature_or_nothing(run)===nothing || return false
    th=run.thermostat
    (th isa LangevinData && th.scheme==LANGEVIN_BAOAB) || return false
    all(f->any(F->f isa F,RW_FAST_FEATURES),run.features) || return false
    any(needs_neighbors,run.features) && return false
    return length(run.r[1])>0
end

function _can_fuse_posq(run,b)
    b===nothing && return false
    eng=b.eng
    ClusterPairs._use_f32_shift_active(eng) || return false
    if rw_fast_path(run)
        return _rw_use_warp(eltype(run.r[1]),_rw_feature(run).ws)
    end
    return _dry_cluster_baoab_ok(run) && eltype(run.r[1])===Float32
end

function _baoab_interstep_fusable(run)
    run.cluster===nothing && return false
    th=run.thermostat
    (th isa LangevinData && th.scheme==LANGEVIN_BAOAB) || return false
    any(needs_neighbors,run.features) && return false
    return rw_fast_path(run) || _dry_cluster_baoab_ok(run)
end

function _vv_interstep_fusable(run)
    run.cluster===nothing && return false
    th=run.thermostat
    vv_th=(th===nothing) || (th isa CSVRData && nbaths(th)==1 && th.all_bath1)
    vv_th || return false
    any(needs_neighbors,run.features) && return false
    return rw_fast_path(run) && _cc_vv_fast_ok(run,_cc_feature(run))
end

@inline _rw_init_slot(::NTuple{3,Any})=nothing
@inline _rw_init_slot(::Tuple{Any,Any,Any,Any,Any,Val{M}}) where {M}=Int32(0)

@inline function _rw_list_args(::Type{T},eng::ClusterPairs.ClusterPairEngine) where {T}
    L=eng.list
    return L.flags,(L.rx0,L.ry0,L.rz0),(L.px0,L.py0,L.pz0),T(eng.skin/2)^2,T(eng.prune_buffer/2)^2,L.nstlist>0
end

_rw_bath_args(run)=(th=run.thermostat; (th.kacc,th.nacc,th.target,th.tau,th.kinetic,th.exchange,th.exchange_f64,th.scale,th.dof,
    run.neighbors.state,th.seed,Float64(run.dt),3.0,th.cdof,th.interval))

# Compile-time-specialized inline scatter helpers for inter-step fused BAOAB kernels:
# - `f::NTuple{3,Any}`: normal unfused `(fx, fy, fz)` (zero overhead, exact signature compatibility).
# - `f::Tuple{Any,Any,Any,Any,Any,Val{1}}`: meshed fused add-scatter (`f[j] + fc[slot_of[j]+1]`, zeroes `fc`).
# - `f::Tuple{Any,Any,Any,Any,Any,Val{2}}`: dry pure-pair fused replace-scatter (`fc[slot_of[j]+1]`, zeroes `fc`).
@inline _rw_force_ro(f::NTuple{3,Any})=(CUDA.Const(f[1]),CUDA.Const(f[2]),CUDA.Const(f[3]))
@inline _rw_force_ro(f::Tuple{Any,Any,Any,Any,Any,Val{M}}) where {M}=
    (CUDA.Const(f[1]),CUDA.Const(f[2]),CUDA.Const(f[3]),f[4],CUDA.Const(f[5]),f[6])

@inline _rw_force_rw(f::NTuple{3,Any})=f
@inline _rw_force_rw(f::Tuple{Any,Any,Any,Any,Any,Val{M}}) where {M}=
    (f[1],f[2],f[3],f[4],CUDA.Const(f[5]),f[6])

@inline function _rw_load_force_slot!(::Type{T},f::NTuple{3,Any},j::Int32,::Val{WRITE_BACK}) where {T,WRITE_BACK}
    @inbounds return f[1][j],f[2][j],f[3][j],nothing
end

@inline function _rw_load_force_slot!(::Type{T},f::Tuple{Any,Any,Any,Any,Any,Val{M}},j::Int32,
                                      ::Val{WRITE_BACK}) where {T,M,WRITE_BACK}
    fx,fy,fz,fc,slot_of,_=f
    Z=eltype(fc)
    @inbounds begin
        s0=slot_of[j]
        s=s0+Int32(1)
        if ClusterPairs._fixed64_error(fc)
            fxs=T(NaN); fys=T(NaN); fzs=T(NaN)
        else
            fxs=ClusterPairs._read_force(fc,s,1,T)
            fys=ClusterPairs._read_force(fc,s,2,T)
            fzs=ClusterPairs._read_force(fc,s,3,T)
        end
        fc[s,1]=zero(Z); fc[s,2]=zero(Z); fc[s,3]=zero(Z)
        if M==1
            fxj=fx[j]+fxs; fyj=fy[j]+fys; fzj=fz[j]+fzs
        else
            fxj=fxs; fyj=fys; fzj=fzs
        end
        if WRITE_BACK
            fx[j]=fxj; fy[j]=fyj; fz[j]=fzj
        end
        return fxj,fyj,fzj,s0
    end
end

@inline function _rw_load_force!(::Type{T},f,j::Int32,wb::Val{WRITE_BACK}) where {T,WRITE_BACK}
    fxj,fyj,fzj,_=_rw_load_force_slot!(T,f,j,wb)
    return fxj,fyj,fzj
end

@inline function _rw_load_water_force!(::Type{T},f,ids) where {T}
    f1x,f1y,f1z=_rw_load_force!(T,f,Int32(ids[1]),Val(false))
    f2x,f2y,f2z=_rw_load_force!(T,f,Int32(ids[2]),Val(false))
    f3x,f3y,f3z=_rw_load_force!(T,f,Int32(ids[3]),Val(false))
    return (RWC.SVector{3,T}(f1x,f1y,f1z),RWC.SVector{3,T}(f2x,f2y,f2z),RWC.SVector{3,T}(f3x,f3y,f3z))
end

@inline _rw_scatter_force_arg(run,::Val{0})=run.f
@inline function _rw_scatter_force_arg(run,::Val{M}) where {M}
    eng=run.cluster.eng
    return (run.f[1],run.f[2],run.f[3],ClusterPairs._slot_forces(eng),eng.list.slot_of,Val(M))
end
