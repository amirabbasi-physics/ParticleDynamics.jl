# Included in ParticleDynamics.DeviceEngine. Water & solute fast-path policy:
# `StepCaptureOpts`, eligibility predicates, occupancy-aware warp launch sizing,
# and immutable per-step BAOAB Float32 constants (`WaterBaoabDF64`).

const _RW_CP_HAS_F32_MAT=isdefined(ClusterPairs,:Fixed32ForceMatrix)
const _RW_CP_HAS_F32_ERR=isdefined(ClusterPairs,:_fixed32_stage1_error)
const RW_FAST_FEATURES=(UnwrapFeature,MassFeature,BondFeature,BondedTermsFeature,RigidWaterFeature,ConstraintClustersFeature,COMRemoverFeature)
const RW_DF64_MAXREGS=96
const RW_WATER_DF64_MAXREGS=96

"""Dynamic feature eligibility predicate for rigid-water and universal slot-ordered
cluster fast paths (unlocks capturable `ExternalPotentialFeature` and `AuxiliaryDOFFeature`)."""
@inline function _feature_fast_ok(f)
    any(F -> f isa F, RW_FAST_FEATURES) && return true
    if f isa ExternalPotentialFeature
        return f.capturable && !needs_neighbors(f)
    end
    if isdefined(@__MODULE__, :AuxiliaryDOFFeature) && (f isa getfield(@__MODULE__, :AuxiliaryDOFFeature))
        return true
    end
    return false
end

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

@inline function _rw_settle_mode(::Type{T},ws,::Type{Tf}=T) where {T,Tf}
    (T===Float64 && Tf===Float64) && return :f64
    if isdefined(RWC,:effective_settle_mode)
        applicable(RWC.effective_settle_mode,ws,Tf) && return RWC.effective_settle_mode(ws,Tf)
        applicable(RWC.effective_settle_mode,ws) && return RWC.effective_settle_mode(ws)
    end
    hasproperty(ws,:settle_mode) && return (getproperty(ws,:settle_mode)===:f64 ? :f64 : :df64)
    return RWC.effective_settle_mode(T,Tf)
end
@inline function _cc_use_f64(::Type{T},ws,::Type{Tf}=T) where {T,Tf}
    (T===Float64 && Tf===Float64) && return true
    if isdefined(CC,:use_constraint_f64)
        applicable(CC.use_constraint_f64,ws,Tf) && return CC.use_constraint_f64(ws,Tf)
        applicable(CC.use_constraint_f64,ws) && return CC.use_constraint_f64(ws)
    end
    hasproperty(ws,:constraint_f64) && return Bool(getproperty(ws,:constraint_f64))
    hasproperty(ws,:constraint_mode) && return getproperty(ws,:constraint_mode)===:f64
    return false
end
@inline function _cc_mode(::Type{T},ws,::Type{Tf}=T) where {T,Tf}
    (T===Float64 && Tf===Float64) && return :f64
    if isdefined(CC,:effective_constraint_mode)
        applicable(CC.effective_constraint_mode,ws,Tf) && return CC.effective_constraint_mode(ws,Tf)
        applicable(CC.effective_constraint_mode,ws) && return CC.effective_constraint_mode(ws)
    end
    hasproperty(ws,:constraint_mode) && return (getproperty(ws,:constraint_mode)===:f64 ? :f64 : :df64)
    return _cc_use_f64(T,ws,Tf) ? :f64 : :df64
end

_cc_feature(run)=(i=findfirst(f->f isa ConstraintClustersFeature,run.features); i===nothing ? nothing : run.features[i])
_rw_feature_or_nothing(run)=(i=findfirst(f->f isa RigidWaterFeature,run.features); i===nothing ? nothing : run.features[i])

@inline function _cc_vv_fast_ok(run,cc)
    cc===nothing && return true
    T=eltype(run.r[1]); Tf=force_eltype(run)
    (T===Float32 || (T===Float64 && Tf===Float32)) || return false
    cws=cc.ws
    _,n4=CC.star_range(cws.stars,4)
    return n4==0 && cws.general.n==0 && _cc_mode(T,cws,Tf) in (:df64,:f32)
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
    all(_feature_fast_ok,run.features) || return false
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
_rw_use_df64(::Type{T},w,::Type{Tf}=T) where {T,Tf}=((T===Float32) || (T===Float64 && Tf===Float32)) && (_rw_settle_mode(T,w,Tf)===:df64) && _rw_uniform(w)
_rw_use_warp(::Type{T},w,::Type{Tf}=T) where {T,Tf}=((T===Float32) || (T===Float64 && Tf===Float32)) && (_rw_settle_mode(T,w,Tf) in (:df64,:f32)) && _rw_uniform(w)
_rw_use_mixed_df64(::Type{T},w,::Type{Tf}=T) where {T,Tf}=(T===Float64) && (Tf===Float32) && (_rw_settle_mode(T,w,Tf)===:df64) && _rw_uniform(w)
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

function _dry_cluster_unconstrained_ok(run)
    run.cluster===nothing && return false
    _rw_feature_or_nothing(run)===nothing || return false
    _cc_feature(run)===nothing || return false
    all(_feature_fast_ok,run.features) || return false
    any(needs_neighbors,run.features) && return false
    return length(run.r[1])>0
end

function _dry_cluster_baoab_ok(run)
    run.cluster===nothing && return false
    _rw_feature_or_nothing(run)===nothing || return false
    th=run.thermostat
    (th isa LangevinData && th.scheme==LANGEVIN_BAOAB) || return false
    all(_feature_fast_ok,run.features) || return false
    any(needs_neighbors,run.features) && return false
    return length(run.r[1])>0
end

_dry_cluster_nve_ok(run)=_dry_cluster_unconstrained_ok(run) && run.thermostat===nothing
_dry_cluster_csvr_ok(run)=_dry_cluster_unconstrained_ok(run) && (run.thermostat isa CSVRData) && (1<=nbaths(run.thermostat)<=CSVR_MAX_BATHS)
_dry_cluster_nhc_ok(run)=_dry_cluster_unconstrained_ok(run) && (run.thermostat isa NHCData) && (1<=nbaths(run.thermostat)<=CSVR_MAX_BATHS)

function _can_fuse_posq(run,b)
    b===nothing && return false
    eng=b.eng
    eng.list.triclinic && return false
    ClusterPairs._use_f32_shift_active(eng) || return false
    T=eltype(run.r[1]); Tf=force_eltype(run)
    if rw_fast_path(run)
        return _rw_use_warp(T,_rw_feature(run).ws,Tf)
    end
    # Slot-ordered & warp-DF64 inter-step kernels pack Float32 `posq` inline in both `:f32` and `:mixed` (`Float64/Float32`)!
    if _dry_cluster_baoab_ok(run)
        return T===Float32 || Tf===Float32 || _cc_feature(run)===nothing
    end
    return _dry_cluster_nve_ok(run) || _dry_cluster_csvr_ok(run) || _dry_cluster_nhc_ok(run)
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
    any(needs_neighbors,run.features) && return false
    if _dry_cluster_nve_ok(run) || _dry_cluster_csvr_ok(run) || _dry_cluster_nhc_ok(run)
        return true
    end
    th=run.thermostat
    vv_th=(th===nothing) || (th isa CSVRData && nbaths(th)==1 && th.all_bath1)
    vv_th || return false
    return rw_fast_path(run) && _cc_vv_fast_ok(run,_cc_feature(run))
end

@inline _cluster_super_size(eng)=Int32(8*(isdefined(ClusterPairs,:list_c_size) ? ClusterPairs.list_c_size(eng) : 8))

@inline _rw_init_slot(::NTuple{3,Any})=nothing
@inline _rw_init_slot(::Tuple{Any,Any,Any,Any,Any,Val{M}}) where {M}=Int32(0)

@inline function _rw_list_args(::Type{T},eng::ClusterPairs.ClusterPairEngine) where {T}
    L=eng.list
    return L.flags,(L.rx0,L.ry0,L.rz0),(L.px0,L.py0,L.pz0),T(eng.skin/2)^2,T(eng.prune_buffer/2)^2,L.nstlist>0
end

_rw_bath_args(run)=(th=run.thermostat; (th.kacc,th.nacc,th.target,th.tau,th.kinetic,th.exchange,th.exchange_f64,th.scale,th.dof,
    run.neighbors.state,th.seed,Float64(run.dt),3.0,th.cdof,th.interval))

# Compile-time-specialized inline scatter helpers for inter-step fused kernels:
# - `f::NTuple{3,Any}`: normal unfused `(fx, fy, fz)` (zero overhead, exact signature compatibility).
# - `f::Tuple{...,Val{1}}`: meshed fused add-scatter (`T(f[j]) + fc[s]`, zeroes `fc`).
# - `f::Tuple{...,Val{2}}`: pure-`fc_i64` fused replace-scatter (`fc[s]`, zeroes `fc`; never touches `run.f`).
# - `f::Tuple{...,Val{3}}`: fused add-scatter + inline `run.f` zeroing (`T(f[j]) + fc[s]`, zeroes `fc` AND `run.f[j]`).
@inline _rw_force_ro(f::NTuple{3,Any})=(CUDA.Const(f[1]),CUDA.Const(f[2]),CUDA.Const(f[3]))
@inline _rw_force_ro(f::Tuple{Any,Any,Any,Any,Any,Val{3}})=(f[1],f[2],f[3],f[4],CUDA.Const(f[5]),f[6])
@inline _rw_force_ro(f::Tuple{Any,Any,Any,Any,Any,Val{M}}) where {M}=
    (CUDA.Const(f[1]),CUDA.Const(f[2]),CUDA.Const(f[3]),f[4],CUDA.Const(f[5]),f[6])

@inline _rw_force_rw(f::NTuple{3,Any})=f
@inline _rw_force_rw(f::Tuple{Any,Any,Any,Any,Any,Val{M}}) where {M}=
    (f[1],f[2],f[3],f[4],CUDA.Const(f[5]),f[6])

@inline function _rw_read_fc(fc,s::Integer,d::Integer,::Type{T}) where {T}
    if T===Float32 && !(fc isa AbstractMatrix{Int32})
        return ClusterPairs._read_force(fc,s,d,Float32)
    elseif fc isa ClusterPairs.Fixed64ForceMatrix
        return T(Float64(@inbounds fc.data[s,d])*fc.inv_scale)
    elseif _RW_CP_HAS_F32_MAT && (fc isa ClusterPairs.Fixed32ForceMatrix)
        return T(Float64(@inbounds fc.data[s,d])*fc.inv_scale)
    else
        return T(@inbounds fc[s,d])
    end
end

@inline function _rw_read_fc_xyz!(fc,s::Integer,::Type{T}) where {T}
    Z=eltype(fc)
    @inbounds begin
        if _RW_CP_HAS_F32_MAT && (fc isa ClusterPairs.Fixed32ForceMatrix)
            fxs,fys,fzs,ovf=ClusterPairs._read_fc_slot(fc,Int32(s),T)
            ovf && ClusterPairs._latch_fixed32_promote!(fc)
        elseif ClusterPairs._fixed64_error(fc)
            fxs=T(NaN); fys=T(NaN); fzs=T(NaN)
        else
            fxs=_rw_read_fc(fc,s,1,T)
            fys=_rw_read_fc(fc,s,2,T)
            fzs=_rw_read_fc(fc,s,3,T)
        end
        fc[s,1]=zero(Z); fc[s,2]=zero(Z); fc[s,3]=zero(Z)
        return fxs,fys,fzs
    end
end

@inline function _rw_load_force_slot!(::Type{T},f::NTuple{3,Any},j::Int32,::Val{WRITE_BACK}) where {T,WRITE_BACK}
    @inbounds return T(f[1][j]),T(f[2][j]),T(f[3][j]),nothing
end

@inline function _rw_load_force_slot!(::Type{T},f::Tuple{Any,Any,Any,Any,Any,Val{M}},j::Int32,
                                      ::Val{WRITE_BACK}) where {T,M,WRITE_BACK}
    fx,fy,fz,fc,slot_of,_=f
    Tf=eltype(fx)
    @inbounds begin
        s0=slot_of[j]
        s=s0+Int32(1)
        fxs,fys,fzs=_rw_read_fc_xyz!(fc,s,T)
        if M==1 || M==3
            fxj=T(fx[j])+fxs; fyj=T(fy[j])+fys; fzj=T(fz[j])+fzs
            if M==3 && !WRITE_BACK
                fx[j]=zero(Tf); fy[j]=zero(Tf); fz[j]=zero(Tf)
            end
        else
            fxj=fxs; fyj=fys; fzj=fzs
        end
        if WRITE_BACK
            fx[j]=Tf(fxj); fy[j]=Tf(fyj); fz[j]=Tf(fzj)
        end
        return fxj,fyj,fzj,s0
    end
end

# Direct slot-indexed force read (zero `slot_of` indirection; coalesced SoA `fc` load & zero).
@inline function _rw_load_force_at_slot!(::Type{T},f::NTuple{3,Any},j::Int32,::Int32,::Val{WRITE_BACK}) where {T,WRITE_BACK}
    @inbounds return T(f[1][j]),T(f[2][j]),T(f[3][j])
end

@inline function _rw_load_force_at_slot!(::Type{T},f::Tuple{Any,Any,Any,Any,Any,Val{M}},j::Int32,s::Int32,
                                         ::Val{WRITE_BACK}) where {T,M,WRITE_BACK}
    fx,fy,fz,fc,_,_=f
    Tf=eltype(fx)
    @inbounds begin
        fxs,fys,fzs=_rw_read_fc_xyz!(fc,s,T)
        if M==1 || M==3
            fxj=T(fx[j])+fxs; fyj=T(fy[j])+fys; fzj=T(fz[j])+fzs
            if M==3 && !WRITE_BACK
                fx[j]=zero(Tf); fy[j]=zero(Tf); fz[j]=zero(Tf)
            end
        else
            fxj=fxs; fyj=fys; fzj=fzs
        end
        if WRITE_BACK
            fx[j]=Tf(fxj); fy[j]=Tf(fyj); fz[j]=Tf(fzj)
        end
        return fxj,fyj,fzj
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

@inline function _rw_scatter_arg(run,scatter::Int)
    scatter==0 && return _rw_scatter_force_arg(run,Val(0))
    scatter==1 && return _rw_scatter_force_arg(run,Val(1))
    scatter==2 && return _rw_scatter_force_arg(run,Val(2))
    return _rw_scatter_force_arg(run,Val(3))
end

# ==============================================================================
# Component 11.1: Universal Slot-Ordered Fused Inter-Step Kernels (NVE, CSVR, NHC)
# Supports both Float32 and true mixed precision (`Float64` coords/vels, `Float32`
# forces/posq), both `C_4` and `C_8`, `Val(0/1/2/3)` scatter, and 1..16 baths.
# ==============================================================================

function _slot_nve_csvr_fused_step_kernel!(state,perm,counts,super_size::Int32,
                                           m_arr,scalar_m::T,im_arr,scalar_im::T,
                                           r,v,f,unwrap,geom,dtT::T,
                                           bath_id,scale_arr,kacc,nacc,interval::Int32,
                                           flags,ref0,pref0,posq_cfg,tb2::T,tp2::T,
                                           ::Val{CSVR},::Val{B},::Val{PER_MASS},::Val{UNWRAP},
                                           ::Val{FIXED},::Val{PACK_POSQ},::Val{CHARGED}) where {T,CSVR,B,PER_MASS,UNWRAP,FIXED,PACK_POSQ,CHARGED}
    _rw_fc_abort_guard!(state,f) && return nothing
    rx,ry,rz=r; vx,vy,vz=v
    f_ro=_rw_force_ro(f)
    perm_c=CUDA.Const(perm)
    sbox=CuStaticSharedArray(T,6)
    tid=threadIdx().x-Int32(1)
    _load_sbox_T!(sbox,geom,tid)
    @inbounds begin Lx=sbox[1]; Ly=sbox[2]; Lz=sbox[3]; iLx=sbox[4]; iLy=sbox[5]; iLz=sbox[6] end
    do_k=CSVR && (interval==Int32(1) || UInt64(@inbounds state[NL.DN_STEP])%UInt64(interval)==UInt64(0))
    ks=CuStaticSharedArray(Float64,CSVR ? CSVR_MAX_BATHS : 1)
    ns=CuStaticSharedArray(Int32,CSVR ? CSVR_MAX_BATHS : 1)
    if do_k && threadIdx().x<=B
        @inbounds begin ks[threadIdx().x]=0.0; ns[threadIdx().x]=Int32(0) end
    end
    do_k && sync_threads()
    lane=tid & Int32(31)
    s=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    n_live=min(unsafe_trunc(Int32,length(perm_c)),(@inbounds counts[ClusterPairs.CL_NS])*super_size)
    hT=T(0.5)*dtT
    rb=0.0f0; rp=0.0f0; bad=false
    ek=0.0; bj=0; nj=Int32(0)
    if s<=n_live
        @inbounds begin
            j=perm_c[s]
            if j>Int32(0)
                imj=PER_MASS ? CUDA.Const(im_arr)[j] : scalar_im
                ci=hT*imj
                fx_j,fy_j,fz_j=_rw_load_force_at_slot!(T,f_ro,j,s,Val(false))
                s_prev=one(T)
                if CSVR
                    bj=Int(CUDA.Const(bath_id)[j])
                    (1<=bj<=B) && (s_prev=T(CUDA.Const(scale_arr)[bj]))
                end
                ux=fma(ci,fx_j,s_prev*vx[j]); uy=fma(ci,fy_j,s_prev*vy[j]); uz=fma(ci,fz_j,s_prev*vz[j])
                vhx=fma(ci,fx_j,ux); vhy=fma(ci,fy_j,uy); vhz=fma(ci,fz_j,uz)
                dpx=dtT*vhx; dpy=dtT*vhy; dpz=dtT*vhz
                p1=_rw_wrap_box(rx[j]+dpx,Lx,iLx); p2=_rw_wrap_box(ry[j]+dpy,Ly,iLy); p3=_rw_wrap_box(rz[j]+dpz,Lz,iLz)
                rx[j]=p1; ry[j]=p2; rz[j]=p3
                vx[j]=vhx; vy[j]=vhy; vz[j]=vhz
                if PACK_POSQ
                    _rw_pack_posq_s0!(posq_cfg,j,s-Int32(1),Float32(p1),Float32(p2),Float32(p3),
                                      Float32(Lx),Float32(Ly),Float32(Lz),
                                      Float32(iLx),Float32(iLy),Float32(iLz),Val(true),Val(CHARGED))
                end
                if UNWRAP
                    TU=eltype(unwrap[1])
                    unwrap[1][j]+=TU(dpx); unwrap[2][j]+=TU(dpy); unwrap[3][j]+=TU(dpz)
                end
                if do_k && 1<=bj<=B
                    mj=PER_MASS ? CUDA.Const(m_arr)[j] : scalar_m
                    ek=Float64(T(0.5)*mj*fma(vhx,vhx,fma(vhy,vhy,vhz*vhz)))
                    nj=Int32(1)
                end
                if FIXED
                    bad=!(isfinite(p1) & isfinite(p2) & isfinite(p3))
                else
                    rx0=CUDA.Const(ref0[1]); ry0=CUDA.Const(ref0[2]); rz0=CUDA.Const(ref0[3])
                    px0=CUDA.Const(pref0[1]); py0=CUDA.Const(pref0[2]); pz0=CUDA.Const(pref0[3])
                    d1=ClusterPairs._mic(p1-rx0[j],Lx); d2=ClusterPairs._mic(p2-ry0[j],Ly); d3=ClusterPairs._mic(p3-rz0[j],Lz)
                    rt=ClusterPairs._ratio(d1*d1+d2*d2+d3*d3,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                    d1=ClusterPairs._mic(p1-px0[j],Lx); d2=ClusterPairs._mic(p2-py0[j],Ly); d3=ClusterPairs._mic(p3-pz0[j],Lz)
                    rp=max(rp,Float32(ClusterPairs._ratio(d1*d1+d2*d2+d3*d3,tp2)))
                end
            end
        end
    end
    _reduce_flags_T!(state,flags,rb,rp,bad,lane,Val(FIXED))
    if do_k
        for bb in 1:B
            x=ifelse(bj==bb,ek,0.0); cnt=ifelse(bj==bb,nj,Int32(0))
            x+=CUDA.shfl_down_sync(0xffffffff,x,UInt32(16)); cnt+=CUDA.shfl_down_sync(0xffffffff,cnt,UInt32(16))
            x+=CUDA.shfl_down_sync(0xffffffff,x,UInt32(8));  cnt+=CUDA.shfl_down_sync(0xffffffff,cnt,UInt32(8))
            x+=CUDA.shfl_down_sync(0xffffffff,x,UInt32(4));  cnt+=CUDA.shfl_down_sync(0xffffffff,cnt,UInt32(4))
            x+=CUDA.shfl_down_sync(0xffffffff,x,UInt32(2));  cnt+=CUDA.shfl_down_sync(0xffffffff,cnt,UInt32(2))
            x+=CUDA.shfl_down_sync(0xffffffff,x,UInt32(1));  cnt+=CUDA.shfl_down_sync(0xffffffff,cnt,UInt32(1))
            if lane==Int32(0) && (x!=0.0 || cnt!=Int32(0))
                Definitions.@red ks[bb]+=x
                Definitions.@red ns[bb]+=cnt
            end
        end
        sync_threads()
        if threadIdx().x<=B
            @inbounds if ks[threadIdx().x]!=0.0 || ns[threadIdx().x]!=Int32(0)
                Definitions.@red kacc[threadIdx().x]+=ks[threadIdx().x]
                Definitions.@red nacc[threadIdx().x]+=ns[threadIdx().x]
            end
        end
    end
    return nothing
end

function _slot_nhc_kick2_kernel!(perm,counts,super_size::Int32,
                                 m_arr,scalar_m::T,im_arr,scalar_im::T,
                                 v,f,Ekin,bath_id,kacc,nacc,hT::T,
                                 ::Val{B},::Val{PER_MASS},::Val{WRITE_BACK}) where {T,B,PER_MASS,WRITE_BACK}
    vx,vy,vz=v
    f_rw=_rw_force_rw(f)
    perm_c=CUDA.Const(perm)
    ks=CuStaticSharedArray(Float64,CSVR_MAX_BATHS)
    ns=CuStaticSharedArray(Int32,CSVR_MAX_BATHS)
    tid=threadIdx().x-Int32(1)
    if threadIdx().x<=B
        @inbounds begin ks[threadIdx().x]=0.0; ns[threadIdx().x]=Int32(0) end
    end
    sync_threads()
    lane=tid & Int32(31)
    s=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    n_live=min(unsafe_trunc(Int32,length(perm_c)),(@inbounds counts[ClusterPairs.CL_NS])*super_size)
    ek=0.0; bj=0; nj=Int32(0)
    if s<=n_live
        @inbounds begin
            j=perm_c[s]
            if j>Int32(0)
                imj=PER_MASS ? CUDA.Const(im_arr)[j] : scalar_im
                mj=PER_MASS ? CUDA.Const(m_arr)[j] : scalar_m
                ci=hT*imj
                fx_j,fy_j,fz_j=_rw_load_force_at_slot!(T,f_rw,j,s,Val(WRITE_BACK))
                ux=fma(ci,fx_j,vx[j]); uy=fma(ci,fy_j,vy[j]); uz=fma(ci,fz_j,vz[j])
                vx[j]=ux; vy[j]=uy; vz[j]=uz
                ekT=T(0.5)*mj*fma(ux,ux,fma(uy,uy,uz*uz))
                Ekin[j]=ekT
                bj=Int(CUDA.Const(bath_id)[j])
                if 1<=bj<=B
                    ek=Float64(ekT); nj=Int32(1)
                end
            end
        end
    end
    for bb in 1:B
        x=ifelse(bj==bb,ek,0.0); cnt=ifelse(bj==bb,nj,Int32(0))
        x+=CUDA.shfl_down_sync(0xffffffff,x,UInt32(16)); cnt+=CUDA.shfl_down_sync(0xffffffff,cnt,UInt32(16))
        x+=CUDA.shfl_down_sync(0xffffffff,x,UInt32(8));  cnt+=CUDA.shfl_down_sync(0xffffffff,cnt,UInt32(8))
        x+=CUDA.shfl_down_sync(0xffffffff,x,UInt32(4));  cnt+=CUDA.shfl_down_sync(0xffffffff,cnt,UInt32(4))
        x+=CUDA.shfl_down_sync(0xffffffff,x,UInt32(2));  cnt+=CUDA.shfl_down_sync(0xffffffff,cnt,UInt32(2))
        x+=CUDA.shfl_down_sync(0xffffffff,x,UInt32(1));  cnt+=CUDA.shfl_down_sync(0xffffffff,cnt,UInt32(1))
        if lane==Int32(0) && (x!=0.0 || cnt!=Int32(0))
            Definitions.@red ks[bb]+=x
            Definitions.@red ns[bb]+=cnt
        end
    end
    sync_threads()
    if threadIdx().x<=B
        @inbounds if ks[threadIdx().x]!=0.0 || ns[threadIdx().x]!=Int32(0)
            Definitions.@red kacc[threadIdx().x]+=ks[threadIdx().x]
            Definitions.@red nacc[threadIdx().x]+=ns[threadIdx().x]
        end
    end
    return nothing
end

function _nhc_save_scale_kernel!(dst,src)
    b=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    b<=length(dst) && (@inbounds dst[b]=src[b])
    return nothing
end

function _nhc_mul_scale_kernel!(s64,sT,s1_buf)
    b=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    if b<=length(s64)
        @inbounds begin
            stot=s1_buf[b]*s64[b]
            s64[b]=stot
            sT!==nothing && (sT[b]=eltype(sT)(stot))
            s1_buf[b]=0.0
        end
    end
    return nothing
end

function _slot_nhc_scale_drift_kernel!(state,perm,counts,super_size::Int32,
                                       im_arr,scalar_im::T,r,v,f,unwrap,geom,dtT::T,
                                       bath_id,scale_arr,flags,ref0,pref0,posq_cfg,tb2::T,tp2::T,
                                       ::Val{B},::Val{PER_MASS},::Val{UNWRAP},::Val{FIXED},
                                       ::Val{PACK_POSQ},::Val{CHARGED},::Val{ZERO_F}) where {T,B,PER_MASS,UNWRAP,FIXED,PACK_POSQ,CHARGED,ZERO_F}
    rx,ry,rz=r; vx,vy,vz=v; fx,fy,fz=f
    perm_c=CUDA.Const(perm)
    sbox=CuStaticSharedArray(T,6)
    tid=threadIdx().x-Int32(1)
    _load_sbox_T!(sbox,geom,tid)
    @inbounds begin Lx=sbox[1]; Ly=sbox[2]; Lz=sbox[3]; iLx=sbox[4]; iLy=sbox[5]; iLz=sbox[6] end
    lane=tid & Int32(31)
    s=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    n_live=min(unsafe_trunc(Int32,length(perm_c)),(@inbounds counts[ClusterPairs.CL_NS])*super_size)
    hT=T(0.5)*dtT; Tf=eltype(fx)
    rb=0.0f0; rp=0.0f0; bad=false
    if s<=n_live
        @inbounds begin
            j=perm_c[s]
            if j>Int32(0)
                imj=PER_MASS ? CUDA.Const(im_arr)[j] : scalar_im
                ci=hT*imj
                bj=Int(CUDA.Const(bath_id)[j])
                stot=(1<=bj<=B) ? T(CUDA.Const(scale_arr)[bj]) : one(T)
                fx_j=T(fx[j]); fy_j=T(fy[j]); fz_j=T(fz[j])
                if ZERO_F
                    fx[j]=zero(Tf); fy[j]=zero(Tf); fz[j]=zero(Tf)
                end
                vhx=fma(ci,fx_j,stot*vx[j]); vhy=fma(ci,fy_j,stot*vy[j]); vhz=fma(ci,fz_j,stot*vz[j])
                dpx=dtT*vhx; dpy=dtT*vhy; dpz=dtT*vhz
                p1=_rw_wrap_box(rx[j]+dpx,Lx,iLx); p2=_rw_wrap_box(ry[j]+dpy,Ly,iLy); p3=_rw_wrap_box(rz[j]+dpz,Lz,iLz)
                rx[j]=p1; ry[j]=p2; rz[j]=p3
                vx[j]=vhx; vy[j]=vhy; vz[j]=vhz
                if PACK_POSQ
                    _rw_pack_posq_s0!(posq_cfg,j,s-Int32(1),Float32(p1),Float32(p2),Float32(p3),
                                      Float32(Lx),Float32(Ly),Float32(Lz),
                                      Float32(iLx),Float32(iLy),Float32(iLz),Val(true),Val(CHARGED))
                end
                if UNWRAP
                    TU=eltype(unwrap[1])
                    unwrap[1][j]+=TU(dpx); unwrap[2][j]+=TU(dpy); unwrap[3][j]+=TU(dpz)
                end
                if FIXED
                    bad=!(isfinite(p1) & isfinite(p2) & isfinite(p3))
                else
                    rx0=CUDA.Const(ref0[1]); ry0=CUDA.Const(ref0[2]); rz0=CUDA.Const(ref0[3])
                    px0=CUDA.Const(pref0[1]); py0=CUDA.Const(pref0[2]); pz0=CUDA.Const(pref0[3])
                    d1=ClusterPairs._mic(p1-rx0[j],Lx); d2=ClusterPairs._mic(p2-ry0[j],Ly); d3=ClusterPairs._mic(p3-rz0[j],Lz)
                    rt=ClusterPairs._ratio(d1*d1+d2*d2+d3*d3,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                    d1=ClusterPairs._mic(p1-px0[j],Lx); d2=ClusterPairs._mic(p2-py0[j],Ly); d3=ClusterPairs._mic(p3-pz0[j],Lz)
                    rp=max(rp,Float32(ClusterPairs._ratio(d1*d1+d2*d2+d3*d3,tp2)))
                end
            end
        end
    end
    _reduce_flags_T!(state,flags,rb,rp,bad,lane,Val(FIXED))
    return nothing
end

function enqueue_dry_vv_fused_step!(run;launch::Bool=true,pack_posq::Bool=false,scatter::Int=0)
    N=length(run.r[1]); N==0 && return nothing
    T=eltype(run.r[1]); ws=run.neighbors; eng=run.cluster.eng; L=eng.list; th=run.thermostat
    csvr=th isa CSVRData
    B=csvr ? nbaths(th) : 1
    lflags,lref0,lpref0,tb2,tp2,lfixed=_rw_list_args(T,eng)
    u=_rw_unwrap(run); un=u===nothing ? run.r : u
    f_arg=_rw_scatter_arg(run,scatter)
    mi=findfirst(f->f isa MassFeature,run.features)
    per_mass=mi!==nothing
    m_arr=per_mass ? run.features[mi].m : run.r[1]
    im_arr=per_mass ? run.features[mi].im : run.r[1]
    scalar_m=T(run.mass); scalar_im=inv(scalar_m)
    bid,sc_arr,kacc,nacc,iv=csvr ? (th.bath_id,th.scale,th.kacc,th.nacc,th.interval) :
        (L.perm,run.r[1],lflags,L.perm,Int32(1))
    posq_cfg,charged=_rw_posq_cfg(run,pack_posq)
    sup=_cluster_super_size(eng)
    args=(ws.state,L.perm,L.counts,sup,m_arr,scalar_m,im_arr,scalar_im,
          run.r,run.v,f_arg,un,ws.geom,T(run.dt),
          bid,sc_arr,kacc,nacc,iv,lflags,lref0,lpref0,posq_cfg,tb2,tp2,
          Val(csvr),Val(B),Val(per_mass),Val(u!==nothing),Val(lfixed),Val(pack_posq),Val(charged))
    k=@cuda launch=false NL._device_if_valid!(ws.state,_slot_nve_csvr_fused_step_kernel!,args...)
    launch && k(ws.state,_slot_nve_csvr_fused_step_kernel!,args...;threads=256,blocks=cld(max(L.nslot,1),256))
    if csvr
        ba=_rw_bath_args(run)
        kb=@cuda launch=false NL._device_if_valid!(ws.state,_csvr_bath_kernel!,ba...)
        launch && kb(ws.state,_csvr_bath_kernel!,ba...;threads=32,blocks=1)
    end
    return nothing
end

function enqueue_dry_nhc_fused_step!(run;launch::Bool=true,pack_posq::Bool=false,scatter::Int=0)
    N=length(run.r[1]); N==0 && return nothing
    T=eltype(run.r[1]); ws=run.neighbors; eng=run.cluster.eng; L=eng.list; c=run.thermostat::NHCData
    w=c.spec.workspace; B=nbaths(c); s=ws.state
    lflags,lref0,lpref0,tb2,tp2,lfixed=_rw_list_args(T,eng)
    u=_rw_unwrap(run); un=u===nothing ? run.r : u
    f_arg=_rw_scatter_arg(run,scatter)
    mi=findfirst(f->f isa MassFeature,run.features)
    per_mass=mi!==nothing
    m_arr=per_mass ? run.features[mi].m : run.r[1]
    im_arr=per_mass ? run.features[mi].im : run.r[1]
    scalar_m=T(run.mass); scalar_im=inv(scalar_m)
    posq_cfg,charged=_rw_posq_cfg(run,pack_posq)
    sup=_cluster_super_size(eng)
    bl_s=cld(max(L.nslot,1),256); bl_b=cld(B,32)
    sync_t=T!==Float64
    # 1. Slot-ordered kick2 + per-bath K/count reduction (writes combined force to run.f if scatter!=0)
    a1=(L.perm,L.counts,sup,m_arr,scalar_m,im_arr,scalar_im,run.v,f_arg,c.Ekin,
        w.particle_bath_id,c.kacc,c.nacc,T(0.5)*T(run.dt),Val(B),Val(per_mass),Val(scatter!=0))
    k1=@cuda launch=false NL._device_if_valid!(s,_slot_nhc_kick2_kernel!,a1...)
    launch && k1(s,_slot_nhc_kick2_kernel!,a1...;threads=256,blocks=bl_s)
    # 2. Double-stage NHC chain (post-stage dt/2 + pre-stage dt/2, fusing velocity scales s1*s2)
    ak=(w.kinetic_total_f64,sync_t ? w.kinetic_total_per_bath : nothing,
        w.dof_per_bath_f64,sync_t ? w.dof_per_bath : nothing,c.kacc,c.nacc,c.cdof,Int32(3))
    chain,cargs=_nhc_chain_args(c.spec,Float64(run.dt)*0.5)
    ast=(w.kinetic_stage_start_f64,sync_t ? w.kinetic_stage_start_per_bath : nothing,w.kinetic_total_f64)
    aen=(w.cumulative_energy_exchange_f64,sync_t ? w.cumulative_energy_exchange_per_bath : nothing,
         w.kinetic_stage_start_f64,w.kinetic_total_f64)
    asv=(c.kacc,w.last_velocity_scale_f64)
    aml=(w.last_velocity_scale_f64,sync_t ? w.last_velocity_scale_per_bath : nothing,c.kacc)
    kk=@cuda launch=false NL._device_if_valid!(s,_nhc_kinetic_kernel!,ak...)
    kst=@cuda launch=false NL._device_if_valid!(s,_nhc_stage_start_kernel!,ast...)
    kch=@cuda launch=false NL._device_if_valid!(s,chain,cargs...)
    ken=@cuda launch=false NL._device_if_valid!(s,_nhc_stage_end_kernel!,aen...)
    ksv=@cuda launch=false NL._device_if_valid!(s,_nhc_save_scale_kernel!,asv...)
    kml=@cuda launch=false NL._device_if_valid!(s,_nhc_mul_scale_kernel!,aml...)
    if launch
        kk(s,_nhc_kinetic_kernel!,ak...;threads=32,blocks=bl_b)
        kst(s,_nhc_stage_start_kernel!,ast...;threads=32,blocks=bl_b)
        kch(s,chain,cargs...;threads=32,blocks=bl_b)
        ken(s,_nhc_stage_end_kernel!,aen...;threads=32,blocks=bl_b)
        ksv(s,_nhc_save_scale_kernel!,asv...;threads=32,blocks=bl_b)
        kst(s,_nhc_stage_start_kernel!,ast...;threads=32,blocks=bl_b)
        kch(s,chain,cargs...;threads=32,blocks=bl_b)
        ken(s,_nhc_stage_end_kernel!,aen...;threads=32,blocks=bl_b)
        kml(s,_nhc_mul_scale_kernel!,aml...;threads=32,blocks=bl_b)
    end
    # 3. Slot-ordered combined scale + kick1 + drift + inline posq pack (+ inline run.f zero for scatter==3)
    sc_src=sync_t ? w.last_velocity_scale_per_bath : w.last_velocity_scale_f64
    a3=(s,L.perm,L.counts,sup,im_arr,scalar_im,run.r,run.v,run.f,un,ws.geom,T(run.dt),
        w.particle_bath_id,sc_src,lflags,lref0,lpref0,posq_cfg,tb2,tp2,
        Val(B),Val(per_mass),Val(u!==nothing),Val(lfixed),Val(pack_posq),Val(charged),Val(scatter==3))
    k3=@cuda launch=false NL._device_if_valid!(s,_slot_nhc_scale_drift_kernel!,a3...)
    launch && k3(s,_slot_nhc_scale_drift_kernel!,a3...;threads=256,blocks=bl_s)
    return nothing
end
