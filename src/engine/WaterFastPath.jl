# Included in ParticleDynamics.DeviceEngine. Fused integration kernels for cluster-backend
# runs with rigid three-site waters (pure water or mixed solute + rigid water), with
# per-particle masses, bonded terms, optional constraint clusters (under NVE or BAOAB),
# and unwrapped coordinates as the only other features, under NVE, single-bath CSVR
# (all particles in bath 1, without constraint clusters), or BAOAB (LangevinMiddle).
# One thread per rigid water plus one thread per non-water solute atom (zero solute threads
# / dead-code-eliminated branch for pure water); when paired with ConstraintClusters, water
# and solute kernels launch on concurrent graph branches so solute SHAKE/RATTLE overlap
# rigid-water SETTLE/RATTLE.
#   W1 `_rw_drift_kernel!` — kick v(t)+h/2m·f(t), drift, SETTLE/SHAKE against the entry
#      positions (r(t); no saved reference) for waters and free kick-drift for solute atoms,
#      velocity correction, unwrapped coordinates, the CSVR half-step kinetic energy, and
#      the cluster-list displacement ratios (build/prune triggers, as `_displacement_kernel!`).
#   W1-BAOAB `_rw_baoab_drift_kernel!` — constrained LangevinMiddle (Zhang, Liu & Tuckerman
#      2019): B1(dt/2) · A1(dt/2) · O(dt, Philox) · A2(dt/2) · SETTLE(r(t), r_trial) for
#      waters (and free BAOAB for solute atoms) · unwrapped coordinates · cluster displacement
#      ratios.
#   W2 `_rw_kick_kernel!` / `_rw_baoab_kick_kernel!` — final half-kick + RATTLE (waters) +
#      optional Ekin (and CSVR full-step kinetic energy per bath, or BAOAB power dU).
# Same arithmetic as the generic path (`constrain_water_f64`/`shake_water`, `rattle_water`,
# the CSVR bath kernel, and `Langevin.jl` Philox BAOAB); reductions are warp shuffles plus
# one atomic per warp and block.

const RW_FAST_FEATURES=(UnwrapFeature,MassFeature,BondFeature,BondedTermsFeature,RigidWaterFeature,ConstraintClustersFeature)
"""Use the fast path when it applies (diagnostics: `RW_FAST[] = false` for the generic path)."""
const RW_FAST=Ref(true)
"""Fuse inter-step `kick(t) + drift(t+1)` across interior boundaries of K-step cluster BAOAB
batches (diagnostics: `RW_INTERSTEP_FUSE[] = false` keeps per-step separate kick & drift)."""
const RW_INTERSTEP_FUSE=Ref(true)
"""Register cap for 3-lane warp-cooperative `:df64` rigid-water kernels (`0` disables the cap;
negative values derive a cap dynamically from `CUDA.attribute`). Defaults to `80` so
64K-register SMs sustain 24 warps/SM with minimal local traffic."""
const RW_DF64_MAXREGS=Ref(80)
"""Use 3-lane warp-cooperative native Float32 SETTLE (with exact PBC `_mic_ff` + zero-COM-impulse
projection) and Float32 RATTLE in Float32 rigid-water fast-path kernels (`false` keeps full FloatFloat
SETTLE with Float32 RATTLE)."""
const RW_WARP_F32=Ref(true)
"""Use 1-atom-per-lane warp-cooperative star-cluster BAOAB kernel for Float32 ConstraintClusters
(`false` falls back to 1-thread-per-cluster `_cc_baoab_fused_step_kernel!`)."""
const CC_WARP_FUSE=Ref(true)
"""Fuse `L.posq` coordinate packing directly into rigid-water & ConstraintClusters integrator kernels
on non-build Float32 cluster steps (`false` keeps separate `_pack_posq_f32_kernel!`)."""
const FUSED_POSQ=Ref(true)

# Capture-time control flags (always restored in try...finally during graph capture):
# - `_RW_WRITE_EKIN`: plain BAOAB steps skip per-atom `Ekin` stores (refreshed at boundaries).
# - `_RW_CC_SKIP_DRIFT` / `_RW_CC_SKIP_KICK`: allow `_append_cluster_step!` to place water
#   and solute+ConstraintClusters on concurrent child-graph branches without editing ClusterBackend.
const _RW_WRITE_EKIN=Ref(true)
const _RW_CC_SKIP_DRIFT=Ref(false)
const _RW_CC_SKIP_KICK=Ref(false)

_cc_feature(run)=(i=findfirst(f->f isa ConstraintClustersFeature,run.features); i===nothing ? nothing : run.features[i])

"""Does `run` take the rigid-water fast path (cluster pairs, rigid water + optional solute
with masses/bonded terms/unwrapping, NVE, single-bath CSVR without constraint clusters,
or BAOAB with or without constraint clusters)?"""
function rw_fast_path(run)
    RW_FAST[] || return false
    run.cluster===nothing && return false
    th=run.thermostat
    has_cc=_cc_feature(run)!==nothing
    th_ok=(th===nothing) ||
          (th isa LangevinData && th.scheme==LANGEVIN_BAOAB) ||
          (!has_cc && th isa CSVRData && nbaths(th)==1 && th.all_bath1)
    th_ok || return false
    i=findfirst(f->f isa RigidWaterFeature,run.features)
    i===nothing && return false
    all(f->any(F->f isa F,RW_FAST_FEATURES),run.features) || return false
    nw=length(run.features[i].ws.atoms)
    0<3*nw<=length(run.r[1]) || return false
    return true
end
_rw_feature(run)=run.features[findfirst(f->f isa RigidWaterFeature,run.features)]

# Block reductions (blockDim a multiple of 32): warp shuffles, one shared atomic per warp
# into the caller's slot, every thread returns the block total. Distinct calls use distinct
# slots, so a slot is never cleared while another thread still reads it.
@inline function _rw_block_sum(x::Float64,sh,slot::Int)
    threadIdx().x==1 && (@inbounds sh[slot]=0.0)
    sync_threads()
    for off in (16,8,4,2,1)
        x+=CUDA.shfl_down_sync(0xffffffff,x,off)
    end
    ((threadIdx().x-1)&31)==0 && x!=0.0 && Definitions.@red sh[slot]+=x
    sync_threads()
    return @inbounds sh[slot]
end
# Max of non-negative Float32 values as their UInt32 bit patterns (ordered alike).
@inline function _rw_block_max(x::Float32,sh,slot::Int)
    threadIdx().x==1 && (@inbounds sh[slot]=UInt32(0))
    sync_threads()
    for off in (16,8,4,2,1)
        x=max(x,CUDA.shfl_down_sync(0xffffffff,x,off))
    end
    ((threadIdx().x-1)&31)==0 && CUDA.atomic_max!(pointer(sh,slot),reinterpret(UInt32,x))
    sync_threads()
    return @inbounds sh[slot]
end
@inline function _rw_latch!(state)
    @inbounds state[NL.DN_ERROR]==0 && (state[NL.DN_ERROR]=NL.DN_FEATURE_ERROR)
    return nothing
end

# Zero-mass (virtual/dummy) sites have inverse mass 0; return 0 instead of 0.5/0 = Inf/NaN.
@inline _half_mass_from_inv(im::T) where {T<:AbstractFloat}=im>zero(T) ? T(0.5)/im : zero(T)

@inline function _rw_baoab_cr(g::Float64,imk::Float64,dt64::Float64)
    gdt=g*dt64
    c=exp(-gdt*imk)
    rr=sqrt((1.0-c*c)*imk/(2.0*gdt))
    return c,rr
end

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

@inline function _rw_baoab_atom_cr(oldk::RWC.SVector{3,Float64},v0k::RWC.SVector{3,Float64},
                                   f0k::RWC.SVector{3,Float64},imk::Float64,g::Float64,s::Float64,
                                   c::Float64,rr::Float64,h64::Float64,inv_dt64::Float64,
                                   seed::UInt64,step::UInt64,id::Integer,::Type{T},::Val{TRACK}) where {T,TRACK}
    v1=v0k+(h64*imk)*f0k
    xmid=oldk+h64*v1
    xi=philox_normals(T,Val(3),seed,step,id,UInt32(0))
    b1=T(s)*xi[1]; b2=T(s)*xi[2]; b3=T(s)*xi[3]
    beta=RWC.SVector{3,Float64}(Float64(b1),Float64(b2),Float64(b3))
    v2=c*v1+rr*beta
    trial=xmid+h64*v2
    if !TRACK
        return v2,trial,zero(T),zero(T)
    end
    if T===Float32
        v1T=RWC.SVector{3,Float32}(Float32(v1[1]),Float32(v1[2]),Float32(v1[3]))
        v2T=RWC.SVector{3,Float32}(Float32(v2[1]),Float32(v2[2]),Float32(v2[3]))
        f0T=RWC.SVector{3,Float32}(Float32(f0k[1]),Float32(f0k[2]),Float32(f0k[3]))
        bT=RWC.SVector{3,Float32}(b1,b2,b3)
        du=RWC._dot3(v1T,f0T)
        vbar=0.5f0*(v1T+v2T)
        dq=-Float32(g)*RWC._dot3(vbar,vbar)+RWC._dot3(vbar,bT)*Float32(inv_dt64)
        return v2,trial,du,dq
    else
        du=RWC._dot3(v1,f0k)
        vbar=0.5*(v1+v2)
        dq=-g*RWC._dot3(vbar,vbar)+RWC._dot3(vbar,beta)*inv_dt64
        return v2,trial,du,dq
    end
end

@inline function _rw_baoab_atom_T(oldk::RWC.SVector{3,T},v0k::RWC.SVector{3,T},
                                  f0k::RWC.SVector{3,T},imk::T,g::T,s::T,
                                  c::T,rr::T,hT::T,inv_dtT::T,
                                  seed::UInt64,step::UInt64,id::Integer,::Val{TRACK}) where {T,TRACK}
    ci=hT*imk
    v1=RWC.SVector{3,T}(fma(ci,f0k[1],v0k[1]),fma(ci,f0k[2],v0k[2]),fma(ci,f0k[3],v0k[3]))
    du=TRACK ? fma(v1[1],f0k[1],fma(v1[2],f0k[2],v1[3]*f0k[3])) : zero(T)
    xmid=RWC.SVector{3,T}(fma(hT,v1[1],oldk[1]),fma(hT,v1[2],oldk[2]),fma(hT,v1[3],oldk[3]))
    xi=philox_normals(T,Val(3),seed,step,id,UInt32(0))
    bt1=s*xi[1]; bt2=s*xi[2]; bt3=s*xi[3]
    v2=RWC.SVector{3,T}(fma(c,v1[1],rr*bt1),fma(c,v1[2],rr*bt2),fma(c,v1[3],rr*bt3))
    dq=if TRACK
        vb1=T(0.5)*(v1[1]+v2[1]); vb2=T(0.5)*(v1[2]+v2[2]); vb3=T(0.5)*(v1[3]+v2[3])
        vb2n=fma(vb1,vb1,fma(vb2,vb2,vb3*vb3))
        vbb=fma(vb1,bt1,fma(vb2,bt2,vb3*bt3))
        fma(-g,vb2n,vbb*inv_dtT)
    else
        zero(T)
    end
    trial=RWC.SVector{3,T}(fma(hT,v2[1],xmid[1]),fma(hT,v2[2],xmid[2]),fma(hT,v2[3],xmid[3]))
    return v2,trial,du,dq
end

@inline function _rw_wrap_box(p::T,L::T,invL::T) where {T}
    return _wrap(fma(-L,round(p*invL),p),L)
end

function _rw_drift_kernel!(state,atoms,weights,status,solute_ids,solute_imass,r,v,f,unwrap,geom,wcfg,thermo,flags,
                           ref0,pref0,tb2::T,tp2::T,
                           ::Val{CSVR},::Val{UNWRAP},::Val{FIXED},::Val{F64},::Val{SOLUTE},::Val{UNIFORM}) where {T,CSVR,UNWRAP,FIXED,F64,SOLUTE,UNIFORM}
    rx,ry,rz=r; vx,vy,vz=v; fx,fy,fz=f; bath_id,kacc,nacc=thermo
    lengths2,lengths2_f64,sc,tol,maxiter,dt,dt64,inv_dt64=wcfg
    rx0,ry0,rz0=ref0; px0,py0,pz0=pref0
    box=@inbounds Definitions.box_lengths(geom,Val(3))
    sinv=CuStaticSharedArray(Float64,F64 ? 3 : 1)
    if F64
        tid=threadIdx().x
        @inbounds if blockDim().x>=3
            tid==Int32(1) && (sinv[1]=inv(Float64(box[1])))
            tid==Int32(2) && (sinv[2]=inv(Float64(box[2])))
            tid==Int32(3) && (sinv[3]=inv(Float64(box[3])))
        elseif tid==Int32(1)
            sinv[1]=inv(Float64(box[1])); sinv[2]=inv(Float64(box[2])); sinv[3]=inv(Float64(box[3]))
        end
        sync_threads()
    end
    nw=length(atoms)
    ntotal=SOLUTE ? nw+length(solute_ids) : nw
    w=(blockIdx().x-1)*blockDim().x+threadIdx().x
    ek=0.0; nc=0.0; rb=0.0f0; rp=0.0f0
    if w<=nw
        @inbounds begin
            ids=atoms[w]; im=weights[w]
            raw=RWC._load_water(rx,ry,rz,ids)
            v0=RWC._load_water(vx,vy,vz,ids); f0=RWC._load_water(fx,fy,fz,ids)
            if F64
                box64=RWC._t3_64(box); inv_box64=(sinv[1],sinv[2],sinv[3]); im64=RWC._t3_64(im)
                raw64=RWC._w3_64(raw); origin64=raw64[1]
                old64=RWC.local_water_origin1_inv(raw64,box64,inv_box64)
                v64=RWC._w3_64(v0); f64=RWC._w3_64(f0)
                h64=0.5*dt64
                vh64=(v64[1]+(h64*im64[1])*f64[1],v64[2]+(h64*im64[2])*f64[2],v64[3]+(h64*im64[3])*f64[3])
                trial64=(old64[1]+dt64*vh64[1],old64[2]+dt64*vh64[2],old64[3]+dt64*vh64[3])
                x64,ok,_=RWC.constrain_water_uniform(old64,trial64,im64,lengths2_f64,sc,Float64(tol),maxiter,Val(UNIFORM))
                status[w]=ok ? Int32(0) : Int32(1)
                if !ok
                    _rw_latch!(state)
                else
                    inv_boxT=(T(inv_box64[1]),T(inv_box64[2]),T(inv_box64[3]))
                    for k in 1:3
                        j=ids[k]
                        vk64=vh64[k]+(x64[k]-trial64[k])*inv_dt64
                        p1=_rw_wrap_box(T(origin64[1]+x64[k][1]),box[1],inv_boxT[1])
                        p2=_rw_wrap_box(T(origin64[2]+x64[k][2]),box[2],inv_boxT[2])
                        p3=_rw_wrap_box(T(origin64[3]+x64[k][3]),box[3],inv_boxT[3])
                        rx[j]=p1; ry[j]=p2; rz[j]=p3
                        vx[j]=T(vk64[1]); vy[j]=T(vk64[2]); vz[j]=T(vk64[3])
                        if UNWRAP
                            d=x64[k]-old64[k]
                            unwrap[1][j]=T(Float64(unwrap[1][j])+d[1])
                            unwrap[2][j]=T(Float64(unwrap[2][j])+d[2])
                            unwrap[3][j]=T(Float64(unwrap[3][j])+d[3])
                        end
                        if CSVR
                            hm=sc.uniform_mass ? (k==1 ? sc.half_mA : sc.half_mB) : _half_mass_from_inv(im64[k])
                            ek+=hm*RWC._dot3(vk64,vk64)
                        end
                        if FIXED
                            (isfinite(p1) & isfinite(p2) & isfinite(p3)) || (rb=Inf32)
                        else
                            dx=ClusterPairs._mic(p1-rx0[j],box[1]); dy=ClusterPairs._mic(p2-ry0[j],box[2]); dz=ClusterPairs._mic(p3-rz0[j],box[3])
                            rt=ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                            dx=ClusterPairs._mic(p1-px0[j],box[1]); dy=ClusterPairs._mic(p2-py0[j],box[2]); dz=ClusterPairs._mic(p3-pz0[j],box[3])
                            rp=max(rp,Float32(ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tp2)))
                        end
                    end
                    if CSVR
                        Int(bath_id[ids[1]])>0 ? (nc=3.0) : (ek=0.0)
                    end
                end
            else
                origin=raw[1]
                inv_box=(inv(box[1]),inv(box[2]),inv(box[3]))
                old=RWC.local_water_origin1_inv(raw,box,inv_box)
                h=dt*T(0.5); inv_dt=T(inv_dt64)
                vh=(v0[1]+(h*im[1])*f0[1],v0[2]+(h*im[2])*f0[2],v0[3]+(h*im[3])*f0[3])
                trial=(old[1]+dt*vh[1],old[2]+dt*vh[2],old[3]+dt*vh[3])
                x,ok,_=RWC.constrain_water_uniform(old,trial,im,lengths2,sc,tol,maxiter,Val(UNIFORM))
                status[w]=ok ? Int32(0) : Int32(1)
                if !ok
                    _rw_latch!(state)
                else
                    Base.Cartesian.@nexprs 3 k -> begin
                        j=ids[k]
                        vk=vh[k]+(x[k]-trial[k])*inv_dt
                        p1=_rw_wrap_box(origin[1]+x[k][1],box[1],inv_box[1])
                        p2=_rw_wrap_box(origin[2]+x[k][2],box[2],inv_box[2])
                        p3=_rw_wrap_box(origin[3]+x[k][3],box[3],inv_box[3])
                        rx[j]=p1; ry[j]=p2; rz[j]=p3
                        vx[j]=vk[1]; vy[j]=vk[2]; vz[j]=vk[3]
                        if UNWRAP
                            d=x[k]-old[k]
                            unwrap[1][j]+=d[1]; unwrap[2][j]+=d[2]; unwrap[3][j]+=d[3]
                        end
                        if CSVR
                            hm=sc.uniform_mass ? (k==1 ? T(sc.half_mA) : T(sc.half_mB)) : _half_mass_from_inv(im[k])
                            ek+=Float64(hm*RWC._dot3(vk,vk))
                        end
                        if FIXED
                            (isfinite(p1) & isfinite(p2) & isfinite(p3)) || (rb=Inf32)
                        else
                            dx=ClusterPairs._mic(p1-rx0[j],box[1]); dy=ClusterPairs._mic(p2-ry0[j],box[2]); dz=ClusterPairs._mic(p3-rz0[j],box[3])
                            rt=ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                            dx=ClusterPairs._mic(p1-px0[j],box[1]); dy=ClusterPairs._mic(p2-py0[j],box[2]); dz=ClusterPairs._mic(p3-pz0[j],box[3])
                            rp=max(rp,Float32(ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tp2)))
                        end
                    end
                    if CSVR
                        Int(bath_id[ids[1]])>0 ? (nc=3.0) : (ek=0.0)
                    end
                end
            end
        end
    elseif SOLUTE && w<=ntotal
        @inbounds begin
            idx=w-nw
            j=solute_ids[idx]
            imj=solute_imass[idx]
            ci=(dt/T(2))*imj
            vhx=muladd(ci,fx[j],vx[j]); vhy=muladd(ci,fy[j],vy[j]); vhz=muladd(ci,fz[j],vz[j])
            dpx=dt*vhx; dpy=dt*vhy; dpz=dt*vhz
            px=_wrap(rx[j]+dpx,box[1]); py=_wrap(ry[j]+dpy,box[2]); pz=_wrap(rz[j]+dpz,box[3])
            rx[j]=px; ry[j]=py; rz[j]=pz
            vx[j]=vhx; vy[j]=vhy; vz[j]=vhz
            if UNWRAP
                unwrap[1][j]+=dpx; unwrap[2][j]+=dpy; unwrap[3][j]+=dpz
            end
            if CSVR && Int(bath_id[j])>0
                ek=Float64(_half_mass_from_inv(imj)*(vhx*vhx+vhy*vhy+vhz*vhz))
                nc=1.0
            end
            if FIXED
                (isfinite(px) & isfinite(py) & isfinite(pz)) || (rb=Inf32)
            else
                dx=ClusterPairs._mic(px-rx0[j],box[1]); dy=ClusterPairs._mic(py-ry0[j],box[2]); dz=ClusterPairs._mic(pz-rz0[j],box[3])
                rt=ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                dx=ClusterPairs._mic(px-px0[j],box[1]); dy=ClusterPairs._mic(py-py0[j],box[2]); dz=ClusterPairs._mic(pz-pz0[j],box[3])
                rp=max(rp,Float32(ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tp2)))
            end
        end
    end
    sh=CuStaticSharedArray(UInt32,2)
    ra=_rw_block_max(max(rb,rp),sh,1)
    rbb=_rw_block_max(rb,sh,2)
    if threadIdx().x==1
        CUDA.atomic_max!(pointer(flags,1),ra)
        CUDA.atomic_max!(pointer(flags,2),rbb)
    end
    if CSVR
        sd=CuStaticSharedArray(Float64,2)
        e=_rw_block_sum(ek,sd,1)
        n=_rw_block_sum(nc,sd,2)
        if threadIdx().x==1 && n>0
            Definitions.@red kacc[1]+=e
            Definitions.@red nacc[1]+=Int32(n)
        end
    end
    return nothing
end

function _rw_baoab_drift_kernel!(state,atoms,weights,status,solute_ids,solute_imass,r,v,f,unwrap,geom,wcfg,lcfg,
                                 flags,ref0,pref0,tb2::T,tp2::T,::Val{UNWRAP},::Val{FIXED},::Val{F64},::Val{SOLUTE},::Val{UNIFORM},::Val{TRACK}) where {T,UNWRAP,FIXED,F64,SOLUTE,UNIFORM,TRACK}
    rx,ry,rz=r; vx,vy,vz=v; fx,fy,fz=f
    lengths2,lengths2_f64,sc,tol,maxiter,dt,dt64,inv_dt64=wcfg
    gamma,noise,c64_arr,rr64_arr,cT_arr,rrT_arr,wc,dq,dU,tags,seed=lcfg
    rx0,ry0,rz0=ref0; px0,py0,pz0=pref0
    box=@inbounds Definitions.box_lengths(geom,Val(3))
    sinv=CuStaticSharedArray(Float64,F64 ? 3 : 1)
    if F64
        tid=threadIdx().x
        @inbounds if blockDim().x>=3
            tid==Int32(1) && (sinv[1]=inv(Float64(box[1])))
            tid==Int32(2) && (sinv[2]=inv(Float64(box[2])))
            tid==Int32(3) && (sinv[3]=inv(Float64(box[3])))
        elseif tid==Int32(1)
            sinv[1]=inv(Float64(box[1])); sinv[2]=inv(Float64(box[2])); sinv[3]=inv(Float64(box[3]))
        end
        sync_threads()
    end
    nw=length(atoms)
    ntotal=SOLUTE ? nw+length(solute_ids) : nw
    w=(blockIdx().x-1)*blockDim().x+threadIdx().x
    rb=0.0f0; rp=0.0f0
    if w<=nw
        @inbounds begin
            ids=atoms[w]; im=weights[w]
            raw=RWC._load_water(rx,ry,rz,ids)
            v0=RWC._load_water(vx,vy,vz,ids); f0=RWC._load_water(fx,fy,fz,ids)
            step=state[NL.DN_STEP]%UInt64
            j1,j2,j3=ids[1],ids[2],ids[3]
            if F64
                box64=RWC._t3_64(box); inv_box64=(sinv[1],sinv[2],sinv[3]); im64=RWC._t3_64(im)
                raw64=RWC._w3_64(raw); origin64=raw64[1]
                old64=RWC.local_water_origin1_inv(raw64,box64,inv_box64)
                h64=0.5*dt64
                if wc.uniform
                    g1=wc.gO; s1=wc.sO; c1=wc.cO; rr1=wc.rrO
                    g2=wc.gH; s2=wc.sH; c2=wc.cH; rr2=wc.rrH
                    g3=g2;    s3=s2;    c3=c2;    rr3=rr2
                else
                    g1=Float64(gamma[j1]); s1=Float64(noise[j1]); c1=c64_arr[j1]; rr1=rr64_arr[j1]
                    g2=Float64(gamma[j2]); s2=Float64(noise[j2]); c2=c64_arr[j2]; rr2=rr64_arr[j2]
                    g3=Float64(gamma[j3]); s3=Float64(noise[j3]); c3=c64_arr[j3]; rr3=rr64_arr[j3]
                end
                v2_1,tr1,du1,dq1=_rw_baoab_atom_cr(old64[1],RWC._sv64(v0[1]),RWC._sv64(f0[1]),im64[1],
                    g1,s1,c1,rr1,h64,inv_dt64,seed,step,_noise_id(tags,j1),T,Val(TRACK))
                v2_2,tr2,du2,dq2=_rw_baoab_atom_cr(old64[2],RWC._sv64(v0[2]),RWC._sv64(f0[2]),im64[2],
                    g2,s2,c2,rr2,h64,inv_dt64,seed,step,_noise_id(tags,j2),T,Val(TRACK))
                v2_3,tr3,du3,dq3=_rw_baoab_atom_cr(old64[3],RWC._sv64(v0[3]),RWC._sv64(f0[3]),im64[3],
                    g3,s3,c3,rr3,h64,inv_dt64,seed,step,_noise_id(tags,j3),T,Val(TRACK))
                if TRACK
                    dU[j1]+=du1; dU[j2]+=du2; dU[j3]+=du3
                    dq[j1]+=dq1; dq[j2]+=dq2; dq[j3]+=dq3
                end
                v2=(v2_1,v2_2,v2_3); trial64=(tr1,tr2,tr3)
                x64,ok,_=RWC.constrain_water_uniform(old64,trial64,im64,lengths2_f64,sc,Float64(tol),maxiter,Val(UNIFORM))
                status[w]=ok ? Int32(0) : Int32(1)
                if !ok
                    _rw_latch!(state)
                else
                    inv_boxT=(T(inv_box64[1]),T(inv_box64[2]),T(inv_box64[3]))
                    for k in 1:3
                        j=ids[k]
                        vk64=v2[k]+(x64[k]-trial64[k])*inv_dt64
                        p1=_rw_wrap_box(T(origin64[1]+x64[k][1]),box[1],inv_boxT[1])
                        p2=_rw_wrap_box(T(origin64[2]+x64[k][2]),box[2],inv_boxT[2])
                        p3=_rw_wrap_box(T(origin64[3]+x64[k][3]),box[3],inv_boxT[3])
                        rx[j]=p1; ry[j]=p2; rz[j]=p3
                        vx[j]=T(vk64[1]); vy[j]=T(vk64[2]); vz[j]=T(vk64[3])
                        if UNWRAP
                            d=x64[k]-old64[k]
                            unwrap[1][j]=T(Float64(unwrap[1][j])+d[1])
                            unwrap[2][j]=T(Float64(unwrap[2][j])+d[2])
                            unwrap[3][j]=T(Float64(unwrap[3][j])+d[3])
                        end
                        if FIXED
                            (isfinite(p1) & isfinite(p2) & isfinite(p3)) || (rb=Inf32)
                        else
                            dx=ClusterPairs._mic(p1-rx0[j],box[1]); dy=ClusterPairs._mic(p2-ry0[j],box[2]); dz=ClusterPairs._mic(p3-rz0[j],box[3])
                            rt=ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                            dx=ClusterPairs._mic(p1-px0[j],box[1]); dy=ClusterPairs._mic(p2-py0[j],box[2]); dz=ClusterPairs._mic(p3-pz0[j],box[3])
                            rp=max(rp,Float32(ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tp2)))
                        end
                    end
                end
            else
                origin=raw[1]
                inv_box=(inv(box[1]),inv(box[2]),inv(box[3]))
                oldT=RWC.local_water_origin1_inv(raw,box,inv_box)
                hT=dt*T(0.5); inv_dtT=T(inv_dt64)
                if wc.uniform
                    g1=T(wc.gO); s1=T(wc.sO); c1=T(wc.cO); rr1=T(wc.rrO)
                    g2=T(wc.gH); s2=T(wc.sH); c2=T(wc.cH); rr2=T(wc.rrH)
                    g3=g2;       s3=s2;       c3=c2;       rr3=rr2
                else
                    g1=gamma[j1]; s1=noise[j1]; c1=cT_arr[j1]; rr1=rrT_arr[j1]
                    g2=gamma[j2]; s2=noise[j2]; c2=cT_arr[j2]; rr2=rrT_arr[j2]
                    g3=gamma[j3]; s3=noise[j3]; c3=cT_arr[j3]; rr3=rrT_arr[j3]
                end
                v2_1,tr1,du1,dq1=_rw_baoab_atom_T(oldT[1],v0[1],f0[1],im[1],
                    g1,s1,c1,rr1,hT,inv_dtT,seed,step,_noise_id(tags,j1),Val(TRACK))
                v2_2,tr2,du2,dq2=_rw_baoab_atom_T(oldT[2],v0[2],f0[2],im[2],
                    g2,s2,c2,rr2,hT,inv_dtT,seed,step,_noise_id(tags,j2),Val(TRACK))
                v2_3,tr3,du3,dq3=_rw_baoab_atom_T(oldT[3],v0[3],f0[3],im[3],
                    g3,s3,c3,rr3,hT,inv_dtT,seed,step,_noise_id(tags,j3),Val(TRACK))
                if TRACK
                    dU[j1]+=du1; dU[j2]+=du2; dU[j3]+=du3
                    dq[j1]+=dq1; dq[j2]+=dq2; dq[j3]+=dq3
                end
                v2T=(v2_1,v2_2,v2_3); trialT=(tr1,tr2,tr3)
                xT,ok,_=RWC.constrain_water_uniform(oldT,trialT,im,lengths2,sc,tol,maxiter,Val(UNIFORM))
                status[w]=ok ? Int32(0) : Int32(1)
                if !ok
                    _rw_latch!(state)
                else
                    Base.Cartesian.@nexprs 3 k -> begin
                        j=ids[k]
                        vk=v2T[k]+(xT[k]-trialT[k])*inv_dtT
                        p1=_rw_wrap_box(origin[1]+xT[k][1],box[1],inv_box[1])
                        p2=_rw_wrap_box(origin[2]+xT[k][2],box[2],inv_box[2])
                        p3=_rw_wrap_box(origin[3]+xT[k][3],box[3],inv_box[3])
                        rx[j]=p1; ry[j]=p2; rz[j]=p3
                        vx[j]=vk[1]; vy[j]=vk[2]; vz[j]=vk[3]
                        if UNWRAP
                            d=xT[k]-oldT[k]
                            unwrap[1][j]+=d[1]; unwrap[2][j]+=d[2]; unwrap[3][j]+=d[3]
                        end
                        if FIXED
                            (isfinite(p1) & isfinite(p2) & isfinite(p3)) || (rb=Inf32)
                        else
                            dx=ClusterPairs._mic(p1-rx0[j],box[1]); dy=ClusterPairs._mic(p2-ry0[j],box[2]); dz=ClusterPairs._mic(p3-rz0[j],box[3])
                            rt=ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                            dx=ClusterPairs._mic(p1-px0[j],box[1]); dy=ClusterPairs._mic(p2-py0[j],box[2]); dz=ClusterPairs._mic(p3-pz0[j],box[3])
                            rp=max(rp,Float32(ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tp2)))
                        end
                    end
                end
            end
        end
    elseif SOLUTE && w<=ntotal
        @inbounds begin
            idx=w-nw
            j=solute_ids[idx]
            step=state[NL.DN_STEP]%UInt64
            if F64
                box64=RWC._t3_64(box); inv_box64=(sinv[1],sinv[2],sinv[3])
                imj=Float64(solute_imass[idx])
                h64=0.5*dt64
                old64=RWC.SVector{3,Float64}(Float64(rx[j]),Float64(ry[j]),Float64(rz[j]))
                v0_64=RWC.SVector{3,Float64}(Float64(vx[j]),Float64(vy[j]),Float64(vz[j]))
                f0_64=RWC.SVector{3,Float64}(Float64(fx[j]),Float64(fy[j]),Float64(fz[j]))
                v2,trial,du_j,dq_j=_rw_baoab_atom_cr(old64,v0_64,f0_64,imj,
                    Float64(gamma[j]),Float64(noise[j]),c64_arr[j],rr64_arr[j],h64,inv_dt64,seed,step,_noise_id(tags,j),T,Val(TRACK))
                if TRACK
                    dU[j]+=du_j; dq[j]+=dq_j
                end
                inv_boxT=(T(inv_box64[1]),T(inv_box64[2]),T(inv_box64[3]))
                p1=_rw_wrap_box(T(trial[1]),box[1],inv_boxT[1])
                p2=_rw_wrap_box(T(trial[2]),box[2],inv_boxT[2])
                p3=_rw_wrap_box(T(trial[3]),box[3],inv_boxT[3])
                rx[j]=p1; ry[j]=p2; rz[j]=p3
                vx[j]=T(v2[1]); vy[j]=T(v2[2]); vz[j]=T(v2[3])
                if UNWRAP
                    d=trial-old64
                    unwrap[1][j]=T(Float64(unwrap[1][j])+d[1])
                    unwrap[2][j]=T(Float64(unwrap[2][j])+d[2])
                    unwrap[3][j]=T(Float64(unwrap[3][j])+d[3])
                end
            else
                inv_box=(inv(box[1]),inv(box[2]),inv(box[3]))
                imj=solute_imass[idx]
                hT=dt*T(0.5); inv_dtT=T(inv_dt64)
                oldT=RWC.SVector{3,T}(rx[j],ry[j],rz[j])
                v0T=RWC.SVector{3,T}(vx[j],vy[j],vz[j])
                f0T=RWC.SVector{3,T}(fx[j],fy[j],fz[j])
                v2T,trialT,du_j,dq_j=_rw_baoab_atom_T(oldT,v0T,f0T,imj,
                    gamma[j],noise[j],cT_arr[j],rrT_arr[j],hT,inv_dtT,seed,step,_noise_id(tags,j),Val(TRACK))
                if TRACK
                    dU[j]+=du_j; dq[j]+=dq_j
                end
                p1=_rw_wrap_box(trialT[1],box[1],inv_box[1])
                p2=_rw_wrap_box(trialT[2],box[2],inv_box[2])
                p3=_rw_wrap_box(trialT[3],box[3],inv_box[3])
                rx[j]=p1; ry[j]=p2; rz[j]=p3
                vx[j]=v2T[1]; vy[j]=v2T[2]; vz[j]=v2T[3]
                if UNWRAP
                    d=trialT-oldT
                    unwrap[1][j]+=d[1]; unwrap[2][j]+=d[2]; unwrap[3][j]+=d[3]
                end
            end
            if FIXED
                (isfinite(p1) & isfinite(p2) & isfinite(p3)) || (rb=Inf32)
            else
                dx=ClusterPairs._mic(p1-rx0[j],box[1]); dy=ClusterPairs._mic(p2-ry0[j],box[2]); dz=ClusterPairs._mic(p3-rz0[j],box[3])
                rt=ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                dx=ClusterPairs._mic(p1-px0[j],box[1]); dy=ClusterPairs._mic(p2-py0[j],box[2]); dz=ClusterPairs._mic(p3-pz0[j],box[3])
                rp=max(rp,Float32(ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tp2)))
            end
        end
    end
    sh=CuStaticSharedArray(UInt32,2)
    ra=_rw_block_max(max(rb,rp),sh,1)
    rbb=_rw_block_max(rb,sh,2)
    if threadIdx().x==1
        CUDA.atomic_max!(pointer(flags,1),ra)
        CUDA.atomic_max!(pointer(flags,2),rbb)
    end
    return nothing
end

# Dedicated lightweight solute-only drift kernels for concurrent WaterFastPath || (Solute + CC)
function _rw_solute_drift_kernel!(state,solute_ids,solute_imass,r,v,f,unwrap,geom,dt::T,flags,
                                  ref0,pref0,tb2::T,tp2::T,::Val{UNWRAP},::Val{FIXED}) where {T,UNWRAP,FIXED}
    rx,ry,rz=r; vx,vy,vz=v; fx,fy,fz=f
    rx0,ry0,rz0=ref0; px0,py0,pz0=pref0
    box=@inbounds Definitions.box_lengths(geom,Val(3))
    idx=(blockIdx().x-1)*blockDim().x+threadIdx().x
    rb=0.0f0; rp=0.0f0
    if idx<=length(solute_ids)
        @inbounds begin
            j=solute_ids[idx]
            imj=solute_imass[idx]
            ci=(dt*T(0.5))*imj
            vhx=muladd(ci,fx[j],vx[j]); vhy=muladd(ci,fy[j],vy[j]); vhz=muladd(ci,fz[j],vz[j])
            dpx=dt*vhx; dpy=dt*vhy; dpz=dt*vhz
            px=_wrap(rx[j]+dpx,box[1]); py=_wrap(ry[j]+dpy,box[2]); pz=_wrap(rz[j]+dpz,box[3])
            rx[j]=px; ry[j]=py; rz[j]=pz
            vx[j]=vhx; vy[j]=vhy; vz[j]=vhz
            if UNWRAP
                unwrap[1][j]+=dpx; unwrap[2][j]+=dpy; unwrap[3][j]+=dpz
            end
            if FIXED
                (isfinite(px) & isfinite(py) & isfinite(pz)) || (rb=Inf32)
            else
                dx=ClusterPairs._mic(px-rx0[j],box[1]); dy=ClusterPairs._mic(py-ry0[j],box[2]); dz=ClusterPairs._mic(pz-rz0[j],box[3])
                rt=ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                dx=ClusterPairs._mic(px-px0[j],box[1]); dy=ClusterPairs._mic(py-py0[j],box[2]); dz=ClusterPairs._mic(pz-pz0[j],box[3])
                rp=max(rp,Float32(ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tp2)))
            end
        end
    end
    sh=CuStaticSharedArray(UInt32,2)
    ra=_rw_block_max(max(rb,rp),sh,1)
    rbb=_rw_block_max(rb,sh,2)
    if threadIdx().x==1
        CUDA.atomic_max!(pointer(flags,1),ra)
        CUDA.atomic_max!(pointer(flags,2),rbb)
    end
    return nothing
end

function _rw_baoab_solute_drift_kernel!(state,solute_ids,solute_imass,r,v,f,unwrap,geom,dt::T,dt64::Float64,inv_dt64::Float64,
                                        lcfg,flags,ref0,pref0,tb2::T,tp2::T,::Val{UNWRAP},::Val{FIXED},::Val{F64},::Val{TRACK}) where {T,UNWRAP,FIXED,F64,TRACK}
    rx,ry,rz=r; vx,vy,vz=v; fx,fy,fz=f
    gamma,noise,c64_arr,rr64_arr,cT_arr,rrT_arr,_,dq,dU,tags,seed=lcfg
    rx0,ry0,rz0=ref0; px0,py0,pz0=pref0
    box=@inbounds Definitions.box_lengths(geom,Val(3))
    inv_box=(inv(box[1]),inv(box[2]),inv(box[3]))
    idx=(blockIdx().x-1)*blockDim().x+threadIdx().x
    rb=0.0f0; rp=0.0f0
    if idx<=length(solute_ids)
        @inbounds begin
            j=solute_ids[idx]
            step=state[NL.DN_STEP]%UInt64
            if F64
                imj=Float64(solute_imass[idx])
                h64=0.5*dt64
                old64=RWC.SVector{3,Float64}(Float64(rx[j]),Float64(ry[j]),Float64(rz[j]))
                v0_64=RWC.SVector{3,Float64}(Float64(vx[j]),Float64(vy[j]),Float64(vz[j]))
                f0_64=RWC.SVector{3,Float64}(Float64(fx[j]),Float64(fy[j]),Float64(fz[j]))
                v2,trial,du_j,dq_j=_rw_baoab_atom_cr(old64,v0_64,f0_64,imj,
                    Float64(gamma[j]),Float64(noise[j]),c64_arr[j],rr64_arr[j],h64,inv_dt64,seed,step,_noise_id(tags,j),T,Val(TRACK))
                if TRACK
                    dU[j]+=du_j; dq[j]+=dq_j
                end
                p1=_rw_wrap_box(T(trial[1]),box[1],inv_box[1])
                p2=_rw_wrap_box(T(trial[2]),box[2],inv_box[2])
                p3=_rw_wrap_box(T(trial[3]),box[3],inv_box[3])
                rx[j]=p1; ry[j]=p2; rz[j]=p3
                vx[j]=T(v2[1]); vy[j]=T(v2[2]); vz[j]=T(v2[3])
                if UNWRAP
                    d=trial-old64
                    unwrap[1][j]=T(Float64(unwrap[1][j])+d[1])
                    unwrap[2][j]=T(Float64(unwrap[2][j])+d[2])
                    unwrap[3][j]=T(Float64(unwrap[3][j])+d[3])
                end
            else
                imj=solute_imass[idx]
                hT=dt*T(0.5); inv_dtT=T(inv_dt64)
                oldT=RWC.SVector{3,T}(rx[j],ry[j],rz[j])
                v0T=RWC.SVector{3,T}(vx[j],vy[j],vz[j])
                f0T=RWC.SVector{3,T}(fx[j],fy[j],fz[j])
                v2T,trialT,du_j,dq_j=_rw_baoab_atom_T(oldT,v0T,f0T,imj,
                    gamma[j],noise[j],cT_arr[j],rrT_arr[j],hT,inv_dtT,seed,step,_noise_id(tags,j),Val(TRACK))
                if TRACK
                    dU[j]+=du_j; dq[j]+=dq_j
                end
                p1=_rw_wrap_box(trialT[1],box[1],inv_box[1])
                p2=_rw_wrap_box(trialT[2],box[2],inv_box[2])
                p3=_rw_wrap_box(trialT[3],box[3],inv_box[3])
                rx[j]=p1; ry[j]=p2; rz[j]=p3
                vx[j]=v2T[1]; vy[j]=v2T[2]; vz[j]=v2T[3]
                if UNWRAP
                    d=trialT-oldT
                    unwrap[1][j]+=d[1]; unwrap[2][j]+=d[2]; unwrap[3][j]+=d[3]
                end
            end
            if FIXED
                (isfinite(p1) & isfinite(p2) & isfinite(p3)) || (rb=Inf32)
            else
                dx=ClusterPairs._mic(p1-rx0[j],box[1]); dy=ClusterPairs._mic(p2-ry0[j],box[2]); dz=ClusterPairs._mic(p3-rz0[j],box[3])
                rt=ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                dx=ClusterPairs._mic(p1-px0[j],box[1]); dy=ClusterPairs._mic(p2-py0[j],box[2]); dz=ClusterPairs._mic(p3-pz0[j],box[3])
                rp=max(rp,Float32(ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tp2)))
            end
        end
    end
    sh=CuStaticSharedArray(UInt32,2)
    ra=_rw_block_max(max(rb,rp),sh,1)
    rbb=_rw_block_max(rb,sh,2)
    if threadIdx().x==1
        CUDA.atomic_max!(pointer(flags,1),ra)
        CUDA.atomic_max!(pointer(flags,2),rbb)
    end
    return nothing
end

function _rw_kick_kernel!(state,atoms,weights,status,solute_ids,solute_imass,r,v,f,geom,sc::RWC.SettleConsts,dt::T,thermo,
                          ::Val{CSVR},::Val{F64},::Val{SOLUTE},::Val{UNIFORM}) where {T,CSVR,F64,SOLUTE,UNIFORM}
    rx,ry,rz=r; vx,vy,vz=v; fx,fy,fz=f; scale,Ekin,kfull,nfull=thermo
    box=@inbounds Definitions.box_lengths(geom,Val(3))
    sinv=CuStaticSharedArray(Float64,F64 ? 3 : 1)
    if F64
        tid=threadIdx().x
        @inbounds if blockDim().x>=3
            tid==Int32(1) && (sinv[1]=inv(Float64(box[1])))
            tid==Int32(2) && (sinv[2]=inv(Float64(box[2])))
            tid==Int32(3) && (sinv[3]=inv(Float64(box[3])))
        elseif tid==Int32(1)
            sinv[1]=inv(Float64(box[1])); sinv[2]=inv(Float64(box[2])); sinv[3]=inv(Float64(box[3]))
        end
        sync_threads()
    end
    nw=length(atoms)
    ntotal=SOLUTE ? nw+length(solute_ids) : nw
    w=(blockIdx().x-1)*blockDim().x+threadIdx().x
    ek=0.0; n=0.0
    if w<=nw
        @inbounds begin
            ids=atoms[w]; im=weights[w]
            raw=RWC._load_water(rx,ry,rz,ids)
            v0=RWC._load_water(vx,vy,vz,ids); f0=RWC._load_water(fx,fy,fz,ids)
            if F64
                box64=RWC._t3_64(box); inv_box64=(sinv[1],sinv[2],sinv[3]); im64=RWC._t3_64(im)
                raw64=RWC._w3_64(raw)
                x64=RWC.local_water_origin1_inv(raw64,box64,inv_box64)
                v64=RWC._w3_64(v0); f64=RWC._w3_64(f0)
                s64=CSVR ? Float64(scale[1]) : 1.0
                h64=0.5*Float64(dt)
                u64=(s64*v64[1]+(h64*im64[1])*f64[1],s64*v64[2]+(h64*im64[2])*f64[2],s64*v64[3]+(h64*im64[3])*f64[3])
                u64,ok=RWC.rattle_water_fast(x64,u64,im64,sc,Val(UNIFORM))
                status[w]=ok ? Int32(0) : Int32(2)
                ok || _rw_latch!(state)
                for k in 1:3
                    j=ids[k]
                    vx[j]=T(u64[k][1]); vy[j]=T(u64[k][2]); vz[j]=T(u64[k][3])
                    if CSVR
                        hm=sc.uniform_mass ? (k==1 ? sc.half_mA : sc.half_mB) : _half_mass_from_inv(im64[k])
                        e=hm*RWC._dot3(u64[k],u64[k])
                        Ekin[j]=T(e)
                        ek+=e
                    end
                end
                CSVR && (n=3.0)
            else
                inv_box=(inv(box[1]),inv(box[2]),inv(box[3]))
                x=RWC.local_water_origin1_inv(raw,box,inv_box)
                s=CSVR ? scale[1] : one(T)
                h=dt*T(0.5)
                u=(s*v0[1]+(h*im[1])*f0[1],s*v0[2]+(h*im[2])*f0[2],s*v0[3]+(h*im[3])*f0[3])
                u,ok=RWC.rattle_water_fast(x,u,im,sc,Val(UNIFORM))
                status[w]=ok ? Int32(0) : Int32(2)
                ok || _rw_latch!(state)
                Base.Cartesian.@nexprs 3 k -> begin
                    j=ids[k]
                    vx[j]=u[k][1]; vy[j]=u[k][2]; vz[j]=u[k][3]
                    if CSVR
                        hm=sc.uniform_mass ? (k==1 ? T(sc.half_mA) : T(sc.half_mB)) : _half_mass_from_inv(im[k])
                        e=hm*RWC._dot3(u[k],u[k])
                        Ekin[j]=e
                        ek+=Float64(e)
                    end
                end
                CSVR && (n=3.0)
            end
        end
    elseif SOLUTE && w<=ntotal
        @inbounds begin
            idx=w-nw
            j=solute_ids[idx]
            imj=solute_imass[idx]
            s=CSVR ? scale[1] : one(T)
            ci=(dt/T(2))*imj
            ux=muladd(ci,fx[j],s*vx[j]); uy=muladd(ci,fy[j],s*vy[j]); uz=muladd(ci,fz[j],s*vz[j])
            vx[j]=ux; vy[j]=uy; vz[j]=uz
            if CSVR
                e=_half_mass_from_inv(imj)*(ux*ux+uy*uy+uz*uz)
                Ekin[j]=e
                ek=Float64(e)
                n=1.0
            end
        end
    end
    if CSVR
        sd=CuStaticSharedArray(Float64,2)
        e=_rw_block_sum(ek,sd,1)
        nb=_rw_block_sum(n,sd,2)
        if threadIdx().x==1 && nb>0
            Definitions.@red kfull[1]+=e
            Definitions.@red nfull[1]+=Int32(nb)
        end
    end
    return nothing
end

function _rw_baoab_kick_kernel!(state,atoms,weights,status,solute_ids,solute_imass,r,v,f,geom,sc::RWC.SettleConsts,dt::T,dU,Ekin,
                                ::Val{F64},::Val{SOLUTE},::Val{UNIFORM},::Val{WRITE_EKIN},::Val{TRACK}) where {T,F64,SOLUTE,UNIFORM,WRITE_EKIN,TRACK}
    rx,ry,rz=r; vx,vy,vz=v; fx,fy,fz=f
    box=@inbounds Definitions.box_lengths(geom,Val(3))
    sinv=CuStaticSharedArray(Float64,F64 ? 3 : 1)
    if F64
        tid=threadIdx().x
        @inbounds if blockDim().x>=3
            tid==Int32(1) && (sinv[1]=inv(Float64(box[1])))
            tid==Int32(2) && (sinv[2]=inv(Float64(box[2])))
            tid==Int32(3) && (sinv[3]=inv(Float64(box[3])))
        elseif tid==Int32(1)
            sinv[1]=inv(Float64(box[1])); sinv[2]=inv(Float64(box[2])); sinv[3]=inv(Float64(box[3]))
        end
        sync_threads()
    end
    nw=length(atoms)
    ntotal=SOLUTE ? nw+length(solute_ids) : nw
    w=(blockIdx().x-1)*blockDim().x+threadIdx().x
    if w<=nw
        @inbounds begin
            ids=atoms[w]; im=weights[w]
            raw=RWC._load_water(rx,ry,rz,ids)
            v0=RWC._load_water(vx,vy,vz,ids); f0=RWC._load_water(fx,fy,fz,ids)
            if F64
                box64=RWC._t3_64(box); inv_box64=(sinv[1],sinv[2],sinv[3]); im64=RWC._t3_64(im)
                raw64=RWC._w3_64(raw)
                x64=RWC.local_water_origin1_inv(raw64,box64,inv_box64)
                h64=0.5*Float64(dt)
                u64=(RWC._sv64(v0[1])+(h64*im64[1])*RWC._sv64(f0[1]),
                     RWC._sv64(v0[2])+(h64*im64[2])*RWC._sv64(f0[2]),
                     RWC._sv64(v0[3])+(h64*im64[3])*RWC._sv64(f0[3]))
                u64,ok=RWC.rattle_water_fast(x64,u64,im64,sc,Val(UNIFORM))
                status[w]=ok ? Int32(0) : Int32(2)
                ok || _rw_latch!(state)
                for k in 1:3
                    j=ids[k]
                    u1=T(u64[k][1]); u2=T(u64[k][2]); u3=T(u64[k][3])
                    vx[j]=u1; vy[j]=u2; vz[j]=u3
                    if TRACK
                        fk=f0[k]
                        dU[j]+=muladd(u1,fk[1],muladd(u2,fk[2],u3*fk[3]))
                    end
                    if WRITE_EKIN
                        hm=sc.uniform_mass ? (k==1 ? T(sc.half_mA) : T(sc.half_mB)) : _half_mass_from_inv(im[k])
                        Ekin[j]=hm*muladd(u1,u1,muladd(u2,u2,u3*u3))
                    end
                end
            else
                inv_box=(inv(box[1]),inv(box[2]),inv(box[3]))
                x=RWC.local_water_origin1_inv(raw,box,inv_box)
                h=dt*T(0.5)
                u=(v0[1]+(h*im[1])*f0[1],v0[2]+(h*im[2])*f0[2],v0[3]+(h*im[3])*f0[3])
                u,ok=RWC.rattle_water_fast(x,u,im,sc,Val(UNIFORM))
                status[w]=ok ? Int32(0) : Int32(2)
                ok || _rw_latch!(state)
                Base.Cartesian.@nexprs 3 k -> begin
                    j=ids[k]
                    vx[j]=u[k][1]; vy[j]=u[k][2]; vz[j]=u[k][3]
                    if TRACK
                        dU[j]+=RWC._dot3(u[k],f0[k])
                    end
                    if WRITE_EKIN
                        hm=sc.uniform_mass ? (k==1 ? T(sc.half_mA) : T(sc.half_mB)) : _half_mass_from_inv(im[k])
                        Ekin[j]=hm*RWC._dot3(u[k],u[k])
                    end
                end
            end
        end
    elseif SOLUTE && w<=ntotal
        @inbounds begin
            idx=w-nw
            j=solute_ids[idx]
            if F64
                imj=Float64(solute_imass[idx])
                h64=0.5*Float64(dt)
                fxj=fx[j]; fyj=fy[j]; fzj=fz[j]
                u1=T(Float64(vx[j])+(h64*imj)*Float64(fxj))
                u2=T(Float64(vy[j])+(h64*imj)*Float64(fyj))
                u3=T(Float64(vz[j])+(h64*imj)*Float64(fzj))
                vx[j]=u1; vy[j]=u2; vz[j]=u3
                if TRACK
                    dU[j]+=muladd(u1,fxj,muladd(u2,fyj,u3*fzj))
                end
                if WRITE_EKIN
                    Ekin[j]=T(_half_mass_from_inv(imj))*muladd(u1,u1,muladd(u2,u2,u3*u3))
                end
            else
                imj=solute_imass[idx]
                ci=(dt*T(0.5))*imj
                fxj=fx[j]; fyj=fy[j]; fzj=fz[j]
                ux=muladd(ci,fxj,vx[j]); uy=muladd(ci,fyj,vy[j]); uz=muladd(ci,fzj,vz[j])
                vx[j]=ux; vy[j]=uy; vz[j]=uz
                if TRACK
                    dU[j]+=muladd(ux,fxj,muladd(uy,fyj,uz*fzj))
                end
                if WRITE_EKIN
                    Ekin[j]=_half_mass_from_inv(imj)*muladd(ux,ux,muladd(uy,uy,uz*uz))
                end
            end
        end
    end
    return nothing
end

# Dedicated lightweight solute-only kick kernels for concurrent WaterFastPath || (Solute + CC)
function _rw_solute_kick_kernel!(solute_ids,solute_imass,v,f,dt::T) where {T}
    vx,vy,vz=v; fx,fy,fz=f
    idx=(blockIdx().x-1)*blockDim().x+threadIdx().x
    idx>length(solute_ids) && return nothing
    @inbounds begin
        j=solute_ids[idx]
        ci=(dt*T(0.5))*solute_imass[idx]
        vx[j]=muladd(ci,fx[j],vx[j]); vy[j]=muladd(ci,fy[j],vy[j]); vz[j]=muladd(ci,fz[j],vz[j])
    end
    return nothing
end

function _rw_baoab_solute_kick_kernel!(solute_ids,solute_imass,v,f,dt::T,dU,Ekin,
                                       ::Val{F64},::Val{WRITE_EKIN},::Val{TRACK}) where {T,F64,WRITE_EKIN,TRACK}
    vx,vy,vz=v; fx,fy,fz=f
    idx=(blockIdx().x-1)*blockDim().x+threadIdx().x
    idx>length(solute_ids) && return nothing
    @inbounds begin
        j=solute_ids[idx]
        fxj=fx[j]; fyj=fy[j]; fzj=fz[j]
        if F64
            imj=Float64(solute_imass[idx])
            h64=0.5*Float64(dt)
            u1=T(Float64(vx[j])+(h64*imj)*Float64(fxj))
            u2=T(Float64(vy[j])+(h64*imj)*Float64(fyj))
            u3=T(Float64(vz[j])+(h64*imj)*Float64(fzj))
            vx[j]=u1; vy[j]=u2; vz[j]=u3
            if TRACK
                dU[j]+=muladd(u1,fxj,muladd(u2,fyj,u3*fzj))
            end
            if WRITE_EKIN
                Ekin[j]=T(_half_mass_from_inv(imj))*muladd(u1,u1,muladd(u2,u2,u3*u3))
            end
        else
            imj=solute_imass[idx]
            ci=(dt*T(0.5))*imj
            ux=fma(ci,fxj,vx[j]); uy=fma(ci,fyj,vy[j]); uz=fma(ci,fzj,vz[j])
            vx[j]=ux; vy[j]=uy; vz[j]=uz
            if TRACK
                dU[j]+=fma(ux,fxj,fma(uy,fyj,uz*fzj))
            end
            if WRITE_EKIN
                Ekin[j]=_half_mass_from_inv(imj)*muladd(ux,ux,muladd(uy,uy,uz*uz))
            end
        end
    end
    return nothing
end

# Refresh per-particle Ekin at a host boundary when plain BAOAB steps skipped Ekin writes
function _refresh_rw_ekin_kernel!(Ekin,vx,vy,vz,mass_arr,scalar_mass::T,::Val{PER_MASS}) where {T,PER_MASS}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(Ekin) && return nothing
    @inbounds begin
        m=PER_MASS ? mass_arr[i] : scalar_mass
        u1=vx[i]; u2=vy[i]; u3=vz[i]
        Ekin[i]=T(0.5)*m*muladd(u1,u1,muladd(u2,u2,u3*u3))
    end
    return nothing
end

function refresh_rw_ekin!(run)
    th=run.thermostat
    (rw_fast_path(run) && th isa LangevinData) || return nothing
    N=length(run.v[1]); N==0 && return nothing
    mi=findfirst(f->f isa MassFeature,run.features)
    if mi!==nothing
        @cuda threads=256 blocks=cld(N,256) _refresh_rw_ekin_kernel!(
            th.Ekin,run.v...,run.features[mi].m,run.mass,Val(true))
    else
        @cuda threads=256 blocks=cld(N,256) _refresh_rw_ekin_kernel!(
            th.Ekin,run.v...,th.Ekin,run.mass,Val(false))
    end
    return nothing
end

_rw_unwrap(run)=(i=findfirst(f->f isa UnwrapFeature,run.features); i===nothing ? nothing : run.features[i].arrays)
_rw_uniform(w)=w.maxiter>Int32(0) && w.settle.symmetric_geom && w.settle.uniform_mass
_rw_use_df64(::Type{T},w) where {T}=(T===Float32) && (RWC.effective_settle_mode(T)===:df64) && _rw_uniform(w)
_rw_df64_blocks(nw::Int,nsol::Int,sol::Bool)=cld(cld(nw,10)+(sol ? cld(nsol,32) : 0),4)

# Dynamic occupancy-aware `(maxregs, threads, blocks)` for 3-lane rigid-water kernels
# (queries `CUDA.attribute` on the active GPU; zero hardcoded device constants).
function _rw_df64_launch_cfg(nw::Int,nsol::Int,sol::Bool,fast_f32::Bool)
    dev=CUDA.device()
    warp_sz=CUDA.attribute(dev,CUDA.DEVICE_ATTRIBUTE_WARP_SIZE)
    max_regs_sm=CUDA.attribute(dev,CUDA.DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR)
    max_blks_sm=CUDA.attribute(dev,CUDA.DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR)
    max_thr_sm=CUDA.attribute(dev,CUDA.DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR)
    mr=fast_f32 ? 0 : RW_DF64_MAXREGS[]
    if !fast_f32 && mr<0
        target_warps=max(16,(max_thr_sm÷warp_sz)÷2)
        mr=min(80,(max_regs_sm÷(target_warps*warp_sz)) & ~7)
    end
    reg_est=fast_f32 ? 48 : (mr>0 ? mr : 88)
    best_thr=4*warp_sz; best_occ=0
    for thr in (2*warp_sz,3*warp_sz,4*warp_sz)
        blks_reg=max_regs_sm÷(reg_est*thr)
        blks=min(max_blks_sm,max_thr_sm÷thr,blks_reg)
        occ=blks*thr
        if occ>best_occ
            best_occ=occ; best_thr=thr
        end
    end
    total_warps=cld(nw,10)+(sol ? cld(nsol,warp_sz) : 0)
    bl=cld(total_warps,best_thr÷warp_sz)
    return mr,best_thr,bl
end

function _cc_warp_launch_cfg(total_warps::Int)
    dev=CUDA.device()
    warp_sz=CUDA.attribute(dev,CUDA.DEVICE_ATTRIBUTE_WARP_SIZE)
    max_regs_sm=CUDA.attribute(dev,CUDA.DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR)
    max_blks_sm=CUDA.attribute(dev,CUDA.DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR)
    max_thr_sm=CUDA.attribute(dev,CUDA.DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR)
    reg_est=64
    best_thr=2*warp_sz; best_occ=0
    for thr in (2*warp_sz,4*warp_sz)
        blks_reg=max_regs_sm÷(reg_est*thr)
        blks=min(max_blks_sm,max_thr_sm÷thr,blks_reg)
        occ=blks*thr
        if occ>best_occ
            best_occ=occ; best_thr=thr
        end
    end
    return best_thr,cld(max(total_warps,1),best_thr÷warp_sz)
end

# True 16-byte aligned 128-bit vector global store (NVPTX STG.E.128) for packed Float32 `posq`.
@inline function _rw_stg_v4f32!(a,idx::Int32,x::Float32,y::Float32,z::Float32,w::Float32)
    p=pointer(a,idx)
    Base.llvmcall(("""
    define void @entry(ptr addrspace(1) %p, float %x, float %y, float %z, float %w) #0 {
        %v0 = insertelement <4 x float> undef, float %x, i32 0
        %v1 = insertelement <4 x float> %v0, float %y, i32 1
        %v2 = insertelement <4 x float> %v1, float %z, i32 2
        %v3 = insertelement <4 x float> %v2, float %w, i32 3
        store <4 x float> %v3, ptr addrspace(1) %p, align 16
        ret void
    }
    attributes #0 = { alwaysinline nounwind }
    """, "entry"), Cvoid, Tuple{Core.LLVMPtr{NTuple{4,Float32},1},Float32,Float32,Float32,Float32}, p, x, y, z, w)
    return nothing
end

@inline function _rw_pack_posq!(posq_cfg,j::Int32,p1::Float32,p2::Float32,p3::Float32,
                                Lx::Float32,Ly::Float32,Lz::Float32,
                                iLx::Float32,iLy::Float32,iLz::Float32,
                                ::Val{PACK_POSQ},::Val{CHARGED}) where {PACK_POSQ,CHARGED}
    PACK_POSQ || return nothing
    posq,slot_of,bcx_f,bcy_f,bcz_f,q_arr=posq_cfg
    @inbounds begin
        s0=CUDA.Const(slot_of)[j]
        s=s0+Int32(1)
        c=(s0>>Int32(3))+Int32(1)
        kx=round((p1-CUDA.Const(bcx_f)[c]*Lx)*iLx)
        ky=round((p2-CUDA.Const(bcy_f)[c]*Ly)*iLy)
        kz=round((p3-CUDA.Const(bcz_f)[c]*Lz)*iLz)
        _rw_stg_v4f32!(posq,s,muladd(-kx,Lx,p1),muladd(-ky,Ly,p2),muladd(-kz,Lz,p3),
                       CHARGED ? CUDA.Const(q_arr)[j] : 0.0f0)
    end
    return nothing
end

@inline function _rw_posq_cfg(run,pack_posq::Bool)
    pack_posq || return nothing,false
    b=run.cluster; eng=b.eng; L=eng.list
    charged=eng.coulomb && b.q!==nothing
    return (L.posq,L.slot_of,L.bcx_f,L.bcy_f,L.bcz_f,charged ? b.q : L.qs),charged
end

@inline function _rw_load_sbox_f32!(sbox,geom,tid::Int32)
    @inbounds if tid<Int32(3)
        b=Definitions.box_lengths(geom,Val(3))
        L=tid==Int32(0) ? Float32(b[1]) : (tid==Int32(1) ? Float32(b[2]) : Float32(b[3]))
        sbox[tid+Int32(1)]=L
        sbox[tid+Int32(4)]=inv(L)
    end
    sync_threads()
    return nothing
end

# ==============================================================================
# 3-lane warp-cooperative FloatFloat (`:df64`) rigid-water kernels
# (10 rigid waters per 32-lane warp, lane < 30, sub ∈ {0,1,2} = {O, H1, H2};
#  optional warp-aligned solute warps for mixed systems without ConstraintClusters)
# ==============================================================================

function _rw_drift_df64_kernel!(state,atoms,status,solute_ids,solute_imass,r,v,f,unwrap,geom,dfcfg,thermo,flags,
                                ref0,pref0,posq_cfg,tb2::Float32,tp2::Float32,
                                ::Val{CSVR},::Val{UNWRAP},::Val{FIXED},::Val{SOLUTE},
                                ::Val{FAST_F32},::Val{PACK_POSQ},::Val{CHARGED}) where {CSVR,UNWRAP,FIXED,SOLUTE,FAST_F32,PACK_POSQ,CHARGED}
    rx,ry,rz=r; vx,vy,vz=v
    fx_c=CUDA.Const(f[1]); fy_c=CUDA.Const(f[2]); fz_c=CUDA.Const(f[3])
    atoms_c=CUDA.Const(atoms); sids_c=CUDA.Const(solute_ids); sim_c=CUDA.Const(solute_imass)
    bath_id,kacc,nacc=thermo
    sc_df,dt_df,_,_,dtT,inv_dt_f32=dfcfg
    rx0,ry0,rz0=ref0; px0,py0,pz0=pref0
    sbox=CuStaticSharedArray(Float32,6)
    tid=threadIdx().x-Int32(1)
    _rw_load_sbox_f32!(sbox,geom,tid)
    nw=length(atoms_c)%Int32
    n_water_warps=(nw+Int32(9))÷Int32(10)
    lane=tid & Int32(31)
    warp_global=((blockIdx().x-Int32(1))*blockDim().x+tid)>>Int32(5)
    ek=0.0; nc=0.0; rb=0.0f0; rp=0.0f0; bad=false
    if warp_global<n_water_warps
        @inbounds begin
            active=lane<Int32(30)
            w_in_warp=active ? ((lane*Int32(11))>>Int32(5)) : Int32(0)
            sub=active ? (lane-Int32(3)*w_in_warp) : Int32(0)
            L0=Int32(3)*w_in_warp+Int32(1)
            w=warp_global*Int32(10)+w_in_warp+Int32(1)
            valid=active & (w<=nw)
            j=Int32(1)
            rx_j=0.0f0; ry_j=0.0f0; rz_j=0.0f0
            vx_j=0.0f0; vy_j=0.0f0; vz_j=0.0f0
            fx_j=0.0f0; fy_j=0.0f0; fz_j=0.0f0
            if valid
                ids=atoms_c[w]
                j=sub==Int32(0) ? ids[1] : (sub==Int32(1) ? ids[2] : ids[3])
                rx_j=rx[j]; ry_j=ry[j]; rz_j=rz[j]
                vx_j=vx[j]; vy_j=vy[j]; vz_j=vz[j]
                fx_j=fx_c[j]; fy_j=fy_c[j]; fz_j=fz_c[j]
            end
            ox=CUDA.shfl_sync(0xffffffff,rx_j,L0)
            oy=CUDA.shfl_sync(0xffffffff,ry_j,L0)
            oz=CUDA.shfl_sync(0xffffffff,rz_j,L0)
            hw32=(0.5f0*dtT)*(sub==Int32(0) ? sc_df.wO.hi : sc_df.wH.hi)
            vhx=muladd(hw32,fx_j,vx_j); vhy=muladd(hw32,fy_j,vy_j); vhz=muladd(hw32,fz_j,vz_j)
            if FAST_F32
                oldx32=sub==Int32(0) ? 0.0f0 : Float32(RWC._mic_ff(rx_j,ox,sbox[1],sbox[4]))
                oldy32=sub==Int32(0) ? 0.0f0 : Float32(RWC._mic_ff(ry_j,oy,sbox[2],sbox[5]))
                oldz32=sub==Int32(0) ? 0.0f0 : Float32(RWC._mic_ff(rz_j,oz,sbox[3],sbox[6]))
                tx32=fma(dtT,vhx,oldx32); ty32=fma(dtT,vhy,oldy32); tz32=fma(dtT,vhz,oldz32)
                nx32,ny32,nz32,dxx,dxy,dxz,ok=RWC.settle_water_warp_f32_s(oldx32,oldy32,oldz32,tx32,ty32,tz32,sc_df,sub,L0)
                p1_raw=ox+nx32; p2_raw=oy+ny32; p3_raw=oz+nz32
                du1=nx32-oldx32; du2=ny32-oldy32; du3=nz32-oldz32
            else
                ff0=RWC.FloatFloat(0.0f0,0.0f0)
                oldx=sub==Int32(0) ? ff0 : RWC._mic_ff(rx_j,ox,sbox[1],sbox[4])
                oldy=sub==Int32(0) ? ff0 : RWC._mic_ff(ry_j,oy,sbox[2],sbox[5])
                oldz=sub==Int32(0) ? ff0 : RWC._mic_ff(rz_j,oz,sbox[3],sbox[6])
                tx=oldx+dt_df*vhx; ty=oldy+dt_df*vhy; tz=oldz+dt_df*vhz
                nx,ny,nz,dxx,dxy,dxz,ok=RWC.settle_water_warp_df64_s(oldx,oldy,oldz,tx,ty,tz,sc_df,sub,L0)
                p1_raw=Float32(ox+nx); p2_raw=Float32(oy+ny); p3_raw=Float32(oz+nz)
                du1=Float32(nx-oldx); du2=Float32(ny-oldy); du3=Float32(nz-oldz)
            end
            if valid
                if sub==Int32(0)
                    status[w]=ok ? Int32(0) : Int32(1)
                    ok || _rw_latch!(state)
                end
                if ok
                    u1=fma(dxx,inv_dt_f32,vhx); u2=fma(dxy,inv_dt_f32,vhy); u3=fma(dxz,inv_dt_f32,vhz)
                    Lx=sbox[1]; Ly=sbox[2]; Lz=sbox[3]; iLx=sbox[4]; iLy=sbox[5]; iLz=sbox[6]
                    p1=_rw_wrap_box(p1_raw,Lx,iLx)
                    p2=_rw_wrap_box(p2_raw,Ly,iLy)
                    p3=_rw_wrap_box(p3_raw,Lz,iLz)
                    rx[j]=p1; ry[j]=p2; rz[j]=p3
                    vx[j]=u1; vy[j]=u2; vz[j]=u3
                    _rw_pack_posq!(posq_cfg,j,p1,p2,p3,Lx,Ly,Lz,iLx,iLy,iLz,Val(PACK_POSQ),Val(CHARGED))
                    if UNWRAP
                        unwrap[1][j]+=du1
                        unwrap[2][j]+=du2
                        unwrap[3][j]+=du3
                    end
                    if CSVR && Int(bath_id[j])>0
                        hm=sub==Int32(0) ? sc_df.half_mO : sc_df.half_mH
                        ek=Float64(hm*muladd(u1,u1,muladd(u2,u2,u3*u3)))
                        nc=1.0
                    end
                    if FIXED
                        bad=!(isfinite(p1) & isfinite(p2) & isfinite(p3))
                    else
                        dx=ClusterPairs._mic(p1-rx0[j],Lx); dy=ClusterPairs._mic(p2-ry0[j],Ly); dz=ClusterPairs._mic(p3-rz0[j],Lz)
                        rt=ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                        dx=ClusterPairs._mic(p1-px0[j],Lx); dy=ClusterPairs._mic(p2-py0[j],Ly); dz=ClusterPairs._mic(p3-pz0[j],Lz)
                        rp=max(rp,Float32(ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tp2)))
                    end
                end
            end
        end
    elseif SOLUTE
        idx=(warp_global-n_water_warps)*Int32(32)+lane+Int32(1)
        if idx<=length(sids_c)%Int32
            @inbounds begin
                j=sids_c[idx]
                imj=sim_c[idx]
                ci=(dtT*0.5f0)*imj
                vhx=muladd(ci,fx_c[j],vx[j]); vhy=muladd(ci,fy_c[j],vy[j]); vhz=muladd(ci,fz_c[j],vz[j])
                dpx=dtT*vhx; dpy=dtT*vhy; dpz=dtT*vhz
                Lx=sbox[1]; Ly=sbox[2]; Lz=sbox[3]; iLx=sbox[4]; iLy=sbox[5]; iLz=sbox[6]
                px=_rw_wrap_box(rx[j]+dpx,Lx,iLx); py=_rw_wrap_box(ry[j]+dpy,Ly,iLy); pz=_rw_wrap_box(rz[j]+dpz,Lz,iLz)
                rx[j]=px; ry[j]=py; rz[j]=pz
                vx[j]=vhx; vy[j]=vhy; vz[j]=vhz
                _rw_pack_posq!(posq_cfg,j,px,py,pz,Lx,Ly,Lz,iLx,iLy,iLz,Val(PACK_POSQ),Val(CHARGED))
                if UNWRAP
                    unwrap[1][j]+=dpx; unwrap[2][j]+=dpy; unwrap[3][j]+=dpz
                end
                if CSVR && Int(bath_id[j])>0
                    ek=Float64(_half_mass_from_inv(imj)*muladd(vhx,vhx,muladd(vhy,vhy,vhz*vhz)))
                    nc=1.0
                end
                if FIXED
                    bad=!(isfinite(px) & isfinite(py) & isfinite(pz))
                else
                    dx=ClusterPairs._mic(px-rx0[j],Lx); dy=ClusterPairs._mic(py-ry0[j],Ly); dz=ClusterPairs._mic(pz-rz0[j],Lz)
                    rt=ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                    dx=ClusterPairs._mic(px-px0[j],Lx); dy=ClusterPairs._mic(py-py0[j],Ly); dz=ClusterPairs._mic(pz-pz0[j],Lz)
                    rp=max(rp,Float32(ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tp2)))
                end
            end
        end
    end
    if FIXED
        if CUDA.vote_any_sync(0xffffffff,bad) && lane==Int32(0)
            infu=reinterpret(UInt32,Inf32)
            CUDA.atomic_max!(pointer(flags,1),infu)
            CUDA.atomic_max!(pointer(flags,2),infu)
        end
    else
        sh=CuStaticSharedArray(UInt32,2)
        ra=_rw_block_max(max(rb,rp),sh,1)
        rbb=_rw_block_max(rb,sh,2)
        if threadIdx().x==1
            ra!=UInt32(0) && CUDA.atomic_max!(pointer(flags,1),ra)
            rbb!=UInt32(0) && CUDA.atomic_max!(pointer(flags,2),rbb)
        end
    end
    if CSVR
        sd=CuStaticSharedArray(Float64,2)
        e=_rw_block_sum(ek,sd,1)
        n=_rw_block_sum(nc,sd,2)
        if threadIdx().x==1 && n>0
            Definitions.@red kacc[1]+=e
            Definitions.@red nacc[1]+=Int32(n)
        end
    end
    return nothing
end

function _rw_kick_df64_kernel!(state,atoms,status,solute_ids,solute_imass,r,v,f,geom,sc_df::RWC.SettleDF64,
                               h_df::RWC.FloatFloat,dt::Float32,thermo,::Val{CSVR},::Val{SOLUTE}) where {CSVR,SOLUTE}
    rx_c=CUDA.Const(r[1]); ry_c=CUDA.Const(r[2]); rz_c=CUDA.Const(r[3])
    vx,vy,vz=v
    fx_c=CUDA.Const(f[1]); fy_c=CUDA.Const(f[2]); fz_c=CUDA.Const(f[3])
    atoms_c=CUDA.Const(atoms); sids_c=CUDA.Const(solute_ids); sim_c=CUDA.Const(solute_imass)
    scale,Ekin,kfull,nfull=thermo
    sbox=CuStaticSharedArray(Float32,6)
    tid=threadIdx().x-Int32(1)
    _rw_load_sbox_f32!(sbox,geom,tid)
    nw=length(atoms_c)%Int32
    n_water_warps=(nw+Int32(9))÷Int32(10)
    lane=tid & Int32(31)
    warp_global=((blockIdx().x-Int32(1))*blockDim().x+tid)>>Int32(5)
    ek=0.0; n=0.0
    if warp_global<n_water_warps
        @inbounds begin
            active=lane<Int32(30)
            w_in_warp=active ? ((lane*Int32(11))>>Int32(5)) : Int32(0)
            sub=active ? (lane-Int32(3)*w_in_warp) : Int32(0)
            L0=Int32(3)*w_in_warp+Int32(1)
            w=warp_global*Int32(10)+w_in_warp+Int32(1)
            valid=active & (w<=nw)
            j=Int32(1)
            rx_j=0.0f0; ry_j=0.0f0; rz_j=0.0f0
            vx_j=0.0f0; vy_j=0.0f0; vz_j=0.0f0
            fx_j=0.0f0; fy_j=0.0f0; fz_j=0.0f0
            if valid
                ids=atoms_c[w]
                j=sub==Int32(0) ? ids[1] : (sub==Int32(1) ? ids[2] : ids[3])
                rx_j=rx_c[j]; ry_j=ry_c[j]; rz_j=rz_c[j]
                vx_j=vx[j]; vy_j=vy[j]; vz_j=vz[j]
                fx_j=fx_c[j]; fy_j=fy_c[j]; fz_j=fz_c[j]
            end
            ox=CUDA.shfl_sync(0xffffffff,rx_j,L0)
            oy=CUDA.shfl_sync(0xffffffff,ry_j,L0)
            oz=CUDA.shfl_sync(0xffffffff,rz_j,L0)
            oldx32=sub==Int32(0) ? 0.0f0 : Float32(RWC._mic_ff(rx_j,ox,sbox[1],sbox[4]))
            oldy32=sub==Int32(0) ? 0.0f0 : Float32(RWC._mic_ff(ry_j,oy,sbox[2],sbox[5]))
            oldz32=sub==Int32(0) ? 0.0f0 : Float32(RWC._mic_ff(rz_j,oz,sbox[3],sbox[6]))
            hw32=(0.5f0*dt)*(sub==Int32(0) ? sc_df.wO.hi : sc_df.wH.hi)
            s=CSVR ? scale[1] : 1.0f0
            ux0=muladd(hw32,fx_j,s*vx_j); uy0=muladd(hw32,fy_j,s*vy_j); uz0=muladd(hw32,fz_j,s*vz_j)
            u1,u2,u3,ok=RWC.rattle_water_warp_f32_s(oldx32,oldy32,oldz32,ux0,uy0,uz0,sc_df,sub,L0)
            if valid
                if sub==Int32(0)
                    status[w]=ok ? Int32(0) : Int32(2)
                    ok || _rw_latch!(state)
                end
                vx[j]=u1; vy[j]=u2; vz[j]=u3
                if CSVR
                    hm=sub==Int32(0) ? sc_df.half_mO : sc_df.half_mH
                    e=hm*muladd(u1,u1,muladd(u2,u2,u3*u3))
                    Ekin[j]=e
                    ek=Float64(e)
                    n=1.0
                end
            end
        end
    elseif SOLUTE
        idx=(warp_global-n_water_warps)*Int32(32)+lane+Int32(1)
        if idx<=length(sids_c)%Int32
            @inbounds begin
                j=sids_c[idx]
                imj=sim_c[idx]
                s=CSVR ? scale[1] : 1.0f0
                ci=(dt*0.5f0)*imj
                ux=muladd(ci,fx_c[j],s*vx[j]); uy=muladd(ci,fy_c[j],s*vy[j]); uz=muladd(ci,fz_c[j],s*vz[j])
                vx[j]=ux; vy[j]=uy; vz[j]=uz
                if CSVR
                    e=_half_mass_from_inv(imj)*muladd(ux,ux,muladd(uy,uy,uz*uz))
                    Ekin[j]=e
                    ek=Float64(e)
                    n=1.0
                end
            end
        end
    end
    if CSVR
        sd=CuStaticSharedArray(Float64,2)
        e=_rw_block_sum(ek,sd,1)
        nb=_rw_block_sum(n,sd,2)
        if threadIdx().x==1 && nb>0
            Definitions.@red kfull[1]+=e
            Definitions.@red nfull[1]+=Int32(nb)
        end
    end
    return nothing
end

function _rw_baoab_drift_df64_kernel!(state,atoms,status,solute_ids,solute_imass,r,v,f,unwrap,geom,dfcfg,lcfg,
                                      flags,ref0,pref0,posq_cfg,tb2::Float32,tp2::Float32,
                                      ::Val{UNWRAP},::Val{FIXED},::Val{SOLUTE},::Val{TRACK},::Val{UNIF_BATH},
                                      ::Val{FAST_F32},::Val{PACK_POSQ},::Val{CHARGED}) where {UNWRAP,FIXED,SOLUTE,TRACK,UNIF_BATH,FAST_F32,PACK_POSQ,CHARGED}
    rx,ry,rz=r; vx,vy,vz=v
    fx_c=CUDA.Const(f[1]); fy_c=CUDA.Const(f[2]); fz_c=CUDA.Const(f[3])
    atoms_c=CUDA.Const(atoms); sids_c=CUDA.Const(solute_ids); sim_c=CUDA.Const(solute_imass)
    sc_df,_,h_df,_,dtT,inv_dt_f32=dfcfg
    gamma,noise,_,_,cT_arr,rrT_arr,wdf,dq,dU,tags,seed=lcfg
    gamma_c=CUDA.Const(gamma); noise_c=CUDA.Const(noise); cT_c=CUDA.Const(cT_arr); rrT_c=CUDA.Const(rrT_arr)
    rx0,ry0,rz0=ref0; px0,py0,pz0=pref0
    sbox=CuStaticSharedArray(Float32,6)
    tid=threadIdx().x-Int32(1)
    _rw_load_sbox_f32!(sbox,geom,tid)
    nw=length(atoms_c)%Int32
    n_water_warps=(nw+Int32(9))÷Int32(10)
    lane=tid & Int32(31)
    warp_global=((blockIdx().x-Int32(1))*blockDim().x+tid)>>Int32(5)
    rb=0.0f0; rp=0.0f0; bad=false
    if warp_global<n_water_warps
        @inbounds begin
            active=lane<Int32(30)
            w_in_warp=active ? ((lane*Int32(11))>>Int32(5)) : Int32(0)
            sub=active ? (lane-Int32(3)*w_in_warp) : Int32(0)
            L0=Int32(3)*w_in_warp+Int32(1)
            w=warp_global*Int32(10)+w_in_warp+Int32(1)
            valid=active & (w<=nw)
            j=Int32(1)
            rx_j=0.0f0; ry_j=0.0f0; rz_j=0.0f0
            vx_j=0.0f0; vy_j=0.0f0; vz_j=0.0f0
            fx_j=0.0f0; fy_j=0.0f0; fz_j=0.0f0
            if valid
                ids=atoms_c[w]
                j=sub==Int32(0) ? ids[1] : (sub==Int32(1) ? ids[2] : ids[3])
                rx_j=rx[j]; ry_j=ry[j]; rz_j=rz[j]
                vx_j=vx[j]; vy_j=vy[j]; vz_j=vz[j]
                fx_j=fx_c[j]; fy_j=fy_c[j]; fz_j=fz_c[j]
            end
            ox=CUDA.shfl_sync(0xffffffff,rx_j,L0)
            oy=CUDA.shfl_sync(0xffffffff,ry_j,L0)
            oz=CUDA.shfl_sync(0xffffffff,rz_j,L0)
            hw32=(0.5f0*dtT)*(sub==Int32(0) ? sc_df.wO.hi : sc_df.wH.hi)
            v1x=muladd(hw32,fx_j,vx_j); v1y=muladd(hw32,fy_j,vy_j); v1z=muladd(hw32,fz_j,vz_j)
            if TRACK && valid
                dU[j]+=muladd(v1x,fx_j,muladd(v1y,fy_j,v1z*fz_j))
            end
            step=state[NL.DN_STEP]%UInt64
            id=valid ? _noise_id(tags,j) : Int32(1)
            xi=philox_normals(Float32,Val(3),seed,step,id,UInt32(0))
            if UNIF_BATH
                s_my=sub==Int32(0) ? wdf.sO : wdf.sH
                c_my=sub==Int32(0) ? wdf.cO : wdf.cH
                rr_my=sub==Int32(0) ? wdf.rrO : wdf.rrH
            else
                s_my=valid ? noise_c[j] : 0.0f0
                c_my=valid ? cT_c[j] : 1.0f0
                rr_my=valid ? rrT_c[j] : 0.0f0
            end
            b1=s_my*xi[1]; b2=s_my*xi[2]; b3=s_my*xi[3]
            v2x=fma(c_my,v1x,rr_my*b1); v2y=fma(c_my,v1y,rr_my*b2); v2z=fma(c_my,v1z,rr_my*b3)
            if TRACK && valid
                g_my=UNIF_BATH ? (sub==Int32(0) ? wdf.gO : wdf.gH) : gamma_c[j]
                vb1=0.5f0*(v1x+v2x); vb2=0.5f0*(v1y+v2y); vb3=0.5f0*(v1z+v2z)
                vb2n=muladd(vb1,vb1,muladd(vb2,vb2,vb3*vb3))
                vbb=muladd(vb1,b1,muladd(vb2,b2,vb3*b3))
                dq[j]+=muladd(-g_my,vb2n,vbb*inv_dt_f32)
            end
            if FAST_F32
                oldx32=sub==Int32(0) ? 0.0f0 : Float32(RWC._mic_ff(rx_j,ox,sbox[1],sbox[4]))
                oldy32=sub==Int32(0) ? 0.0f0 : Float32(RWC._mic_ff(ry_j,oy,sbox[2],sbox[5]))
                oldz32=sub==Int32(0) ? 0.0f0 : Float32(RWC._mic_ff(rz_j,oz,sbox[3],sbox[6]))
                h32=0.5f0*dtT
                tx32=fma(h32,v1x+v2x,oldx32); ty32=fma(h32,v1y+v2y,oldy32); tz32=fma(h32,v1z+v2z,oldz32)
                nx32,ny32,nz32,dxx,dxy,dxz,ok=RWC.settle_water_warp_f32_s(oldx32,oldy32,oldz32,tx32,ty32,tz32,sc_df,sub,L0)
                p1_raw=ox+nx32; p2_raw=oy+ny32; p3_raw=oz+nz32
                du1=nx32-oldx32; du2=ny32-oldy32; du3=nz32-oldz32
            else
                ff0=RWC.FloatFloat(0.0f0,0.0f0)
                oldx=sub==Int32(0) ? ff0 : RWC._mic_ff(rx_j,ox,sbox[1],sbox[4])
                oldy=sub==Int32(0) ? ff0 : RWC._mic_ff(ry_j,oy,sbox[2],sbox[5])
                oldz=sub==Int32(0) ? ff0 : RWC._mic_ff(rz_j,oz,sbox[3],sbox[6])
                tx=oldx+h_df*(v1x+v2x); ty=oldy+h_df*(v1y+v2y); tz=oldz+h_df*(v1z+v2z)
                nx,ny,nz,dxx,dxy,dxz,ok=RWC.settle_water_warp_df64_s(oldx,oldy,oldz,tx,ty,tz,sc_df,sub,L0)
                p1_raw=Float32(ox+nx); p2_raw=Float32(oy+ny); p3_raw=Float32(oz+nz)
                du1=Float32(nx-oldx); du2=Float32(ny-oldy); du3=Float32(nz-oldz)
            end
            if valid
                if sub==Int32(0)
                    status[w]=ok ? Int32(0) : Int32(1)
                    ok || _rw_latch!(state)
                end
                if ok
                    Lx=sbox[1]; Ly=sbox[2]; Lz=sbox[3]; iLx=sbox[4]; iLy=sbox[5]; iLz=sbox[6]
                    p1=_rw_wrap_box(p1_raw,Lx,iLx)
                    p2=_rw_wrap_box(p2_raw,Ly,iLy)
                    p3=_rw_wrap_box(p3_raw,Lz,iLz)
                    rx[j]=p1; ry[j]=p2; rz[j]=p3
                    vx[j]=fma(dxx,inv_dt_f32,v2x); vy[j]=fma(dxy,inv_dt_f32,v2y); vz[j]=fma(dxz,inv_dt_f32,v2z)
                    _rw_pack_posq!(posq_cfg,j,p1,p2,p3,Lx,Ly,Lz,iLx,iLy,iLz,Val(PACK_POSQ),Val(CHARGED))
                    if UNWRAP
                        unwrap[1][j]+=du1
                        unwrap[2][j]+=du2
                        unwrap[3][j]+=du3
                    end
                    if FIXED
                        bad=!(isfinite(p1) & isfinite(p2) & isfinite(p3))
                    else
                        dx=ClusterPairs._mic(p1-rx0[j],Lx); dy=ClusterPairs._mic(p2-ry0[j],Ly); dz=ClusterPairs._mic(p3-rz0[j],Lz)
                        rt=ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                        dx=ClusterPairs._mic(p1-px0[j],Lx); dy=ClusterPairs._mic(p2-py0[j],Ly); dz=ClusterPairs._mic(p3-pz0[j],Lz)
                        rp=max(rp,Float32(ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tp2)))
                    end
                end
            end
        end
    elseif SOLUTE
        idx=(warp_global-n_water_warps)*Int32(32)+lane+Int32(1)
        if idx<=length(sids_c)%Int32
            @inbounds begin
                j=sids_c[idx]
                step=state[NL.DN_STEP]%UInt64
                imj=sim_c[idx]
                hT=dtT*0.5f0
                oldT=RWC.SVector{3,Float32}(rx[j],ry[j],rz[j])
                v0T=RWC.SVector{3,Float32}(vx[j],vy[j],vz[j])
                f0T=RWC.SVector{3,Float32}(fx_c[j],fy_c[j],fz_c[j])
                v2T,trialT,du_j,dq_j=_rw_baoab_atom_T(oldT,v0T,f0T,imj,
                    gamma_c[j],noise_c[j],cT_c[j],rrT_c[j],hT,inv_dt_f32,seed,step,_noise_id(tags,j),Val(TRACK))
                if TRACK
                    dU[j]+=du_j; dq[j]+=dq_j
                end
                Lx=sbox[1]; Ly=sbox[2]; Lz=sbox[3]; iLx=sbox[4]; iLy=sbox[5]; iLz=sbox[6]
                p1=_rw_wrap_box(trialT[1],Lx,iLx)
                p2=_rw_wrap_box(trialT[2],Ly,iLy)
                p3=_rw_wrap_box(trialT[3],Lz,iLz)
                rx[j]=p1; ry[j]=p2; rz[j]=p3
                vx[j]=v2T[1]; vy[j]=v2T[2]; vz[j]=v2T[3]
                _rw_pack_posq!(posq_cfg,j,p1,p2,p3,Lx,Ly,Lz,iLx,iLy,iLz,Val(PACK_POSQ),Val(CHARGED))
                if UNWRAP
                    d=trialT-oldT
                    unwrap[1][j]+=d[1]; unwrap[2][j]+=d[2]; unwrap[3][j]+=d[3]
                end
                if FIXED
                    bad=!(isfinite(p1) & isfinite(p2) & isfinite(p3))
                else
                    dx=ClusterPairs._mic(p1-rx0[j],Lx); dy=ClusterPairs._mic(p2-ry0[j],Ly); dz=ClusterPairs._mic(p3-rz0[j],Lz)
                    rt=ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                    dx=ClusterPairs._mic(p1-px0[j],Lx); dy=ClusterPairs._mic(p2-py0[j],Ly); dz=ClusterPairs._mic(p3-pz0[j],Lz)
                    rp=max(rp,Float32(ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tp2)))
                end
            end
        end
    end
    if FIXED
        if CUDA.vote_any_sync(0xffffffff,bad) && lane==Int32(0)
            infu=reinterpret(UInt32,Inf32)
            CUDA.atomic_max!(pointer(flags,1),infu)
            CUDA.atomic_max!(pointer(flags,2),infu)
        end
    else
        sh=CuStaticSharedArray(UInt32,2)
        ra=_rw_block_max(max(rb,rp),sh,1)
        rbb=_rw_block_max(rb,sh,2)
        if threadIdx().x==1
            ra!=UInt32(0) && CUDA.atomic_max!(pointer(flags,1),ra)
            rbb!=UInt32(0) && CUDA.atomic_max!(pointer(flags,2),rbb)
        end
    end
    return nothing
end

function _rw_baoab_kick_df64_kernel!(state,atoms,status,solute_ids,solute_imass,r,v,f,geom,
                                     sc_df::RWC.SettleDF64,h_df::RWC.FloatFloat,dt::Float32,dU,Ekin,
                                     ::Val{SOLUTE},::Val{WRITE_EKIN},::Val{TRACK}) where {SOLUTE,WRITE_EKIN,TRACK}
    rx_c=CUDA.Const(r[1]); ry_c=CUDA.Const(r[2]); rz_c=CUDA.Const(r[3])
    vx,vy,vz=v
    fx_c=CUDA.Const(f[1]); fy_c=CUDA.Const(f[2]); fz_c=CUDA.Const(f[3])
    atoms_c=CUDA.Const(atoms); sids_c=CUDA.Const(solute_ids); sim_c=CUDA.Const(solute_imass)
    sbox=CuStaticSharedArray(Float32,6)
    tid=threadIdx().x-Int32(1)
    _rw_load_sbox_f32!(sbox,geom,tid)
    nw=length(atoms_c)%Int32
    n_water_warps=(nw+Int32(9))÷Int32(10)
    lane=tid & Int32(31)
    warp_global=((blockIdx().x-Int32(1))*blockDim().x+tid)>>Int32(5)
    if warp_global<n_water_warps
        @inbounds begin
            active=lane<Int32(30)
            w_in_warp=active ? ((lane*Int32(11))>>Int32(5)) : Int32(0)
            sub=active ? (lane-Int32(3)*w_in_warp) : Int32(0)
            L0=Int32(3)*w_in_warp+Int32(1)
            w=warp_global*Int32(10)+w_in_warp+Int32(1)
            valid=active & (w<=nw)
            j=Int32(1)
            rx_j=0.0f0; ry_j=0.0f0; rz_j=0.0f0
            vx_j=0.0f0; vy_j=0.0f0; vz_j=0.0f0
            fx_j=0.0f0; fy_j=0.0f0; fz_j=0.0f0
            if valid
                ids=atoms_c[w]
                j=sub==Int32(0) ? ids[1] : (sub==Int32(1) ? ids[2] : ids[3])
                rx_j=rx_c[j]; ry_j=ry_c[j]; rz_j=rz_c[j]
                vx_j=vx[j]; vy_j=vy[j]; vz_j=vz[j]
                fx_j=fx_c[j]; fy_j=fy_c[j]; fz_j=fz_c[j]
            end
            ox=CUDA.shfl_sync(0xffffffff,rx_j,L0)
            oy=CUDA.shfl_sync(0xffffffff,ry_j,L0)
            oz=CUDA.shfl_sync(0xffffffff,rz_j,L0)
            oldx32=sub==Int32(0) ? 0.0f0 : Float32(RWC._mic_ff(rx_j,ox,sbox[1],sbox[4]))
            oldy32=sub==Int32(0) ? 0.0f0 : Float32(RWC._mic_ff(ry_j,oy,sbox[2],sbox[5]))
            oldz32=sub==Int32(0) ? 0.0f0 : Float32(RWC._mic_ff(rz_j,oz,sbox[3],sbox[6]))
            hw32=(0.5f0*dt)*(sub==Int32(0) ? sc_df.wO.hi : sc_df.wH.hi)
            ux0=muladd(hw32,fx_j,vx_j); uy0=muladd(hw32,fy_j,vy_j); uz0=muladd(hw32,fz_j,vz_j)
            u1,u2,u3,ok=RWC.rattle_water_warp_f32_s(oldx32,oldy32,oldz32,ux0,uy0,uz0,sc_df,sub,L0)
            if valid
                if sub==Int32(0)
                    status[w]=ok ? Int32(0) : Int32(2)
                    ok || _rw_latch!(state)
                end
                vx[j]=u1; vy[j]=u2; vz[j]=u3
                if TRACK
                    dU[j]+=muladd(u1,fx_j,muladd(u2,fy_j,u3*fz_j))
                end
                if WRITE_EKIN
                    hm=sub==Int32(0) ? sc_df.half_mO : sc_df.half_mH
                    Ekin[j]=hm*muladd(u1,u1,muladd(u2,u2,u3*u3))
                end
            end
        end
    elseif SOLUTE
        idx=(warp_global-n_water_warps)*Int32(32)+lane+Int32(1)
        if idx<=length(sids_c)%Int32
            @inbounds begin
                j=sids_c[idx]
                imj=sim_c[idx]
                ci=(dt*0.5f0)*imj
                fxj=fx_c[j]; fyj=fy_c[j]; fzj=fz_c[j]
                ux=muladd(ci,fxj,vx[j]); uy=muladd(ci,fyj,vy[j]); uz=muladd(ci,fzj,vz[j])
                vx[j]=ux; vy[j]=uy; vz[j]=uz
                if TRACK
                    dU[j]+=muladd(ux,fxj,muladd(uy,fyj,uz*fzj))
                end
                if WRITE_EKIN
                    Ekin[j]=_half_mass_from_inv(imj)*muladd(ux,ux,muladd(uy,uy,uz*uz))
                end
            end
        end
    end
    return nothing
end

# Fused inter-step BAOAB water (+ optional free solute) kernel in 3-lane warp-cooperative mode:
# loads (r, v, f) ONCE -> B2(t-1) + RATTLE(t-1) -> B1(t) + A1(t) + O(t, DN_STEP) + A2(t) + SETTLE(t)
# -> stores (r(t+1), v_half(t)) [+ optional packed posq(t+1)] ONCE!
function _rw_baoab_fused_step_df64_kernel!(state,atoms,status,solute_ids,solute_imass,r,v,f,unwrap,geom,dfcfg,lcfg,
                                           flags,ref0,pref0,posq_cfg,tb2::Float32,tp2::Float32,
                                           ::Val{UNWRAP},::Val{FIXED},::Val{SOLUTE},::Val{TRACK},::Val{UNIF_BATH},
                                           ::Val{FAST_F32},::Val{PACK_POSQ},::Val{CHARGED}) where {UNWRAP,FIXED,SOLUTE,TRACK,UNIF_BATH,FAST_F32,PACK_POSQ,CHARGED}
    rx,ry,rz=r; vx,vy,vz=v
    fx_c=CUDA.Const(f[1]); fy_c=CUDA.Const(f[2]); fz_c=CUDA.Const(f[3])
    atoms_c=CUDA.Const(atoms); sids_c=CUDA.Const(solute_ids); sim_c=CUDA.Const(solute_imass)
    sc_df,_,h_df,_,dtT,inv_dt_f32=dfcfg
    gamma,noise,_,_,cT_arr,rrT_arr,wdf,dq,dU,tags,seed=lcfg
    gamma_c=CUDA.Const(gamma); noise_c=CUDA.Const(noise); cT_c=CUDA.Const(cT_arr); rrT_c=CUDA.Const(rrT_arr)
    rx0,ry0,rz0=ref0; px0,py0,pz0=pref0
    sbox=CuStaticSharedArray(Float32,6)
    tid=threadIdx().x-Int32(1)
    _rw_load_sbox_f32!(sbox,geom,tid)
    nw=length(atoms_c)%Int32
    n_water_warps=(nw+Int32(9))÷Int32(10)
    lane=tid & Int32(31)
    warp_global=((blockIdx().x-Int32(1))*blockDim().x+tid)>>Int32(5)
    rb=0.0f0; rp=0.0f0; bad=false
    if warp_global<n_water_warps
        @inbounds begin
            active=lane<Int32(30)
            w_in_warp=active ? ((lane*Int32(11))>>Int32(5)) : Int32(0)
            sub=active ? (lane-Int32(3)*w_in_warp) : Int32(0)
            L0=Int32(3)*w_in_warp+Int32(1)
            w=warp_global*Int32(10)+w_in_warp+Int32(1)
            valid=active & (w<=nw)
            j=Int32(1)
            rx_j=0.0f0; ry_j=0.0f0; rz_j=0.0f0
            vx_j=0.0f0; vy_j=0.0f0; vz_j=0.0f0
            fx_j=0.0f0; fy_j=0.0f0; fz_j=0.0f0
            if valid
                ids=atoms_c[w]
                j=sub==Int32(0) ? ids[1] : (sub==Int32(1) ? ids[2] : ids[3])
                rx_j=rx[j]; ry_j=ry[j]; rz_j=rz[j]
                vx_j=vx[j]; vy_j=vy[j]; vz_j=vz[j]
                fx_j=fx_c[j]; fy_j=fy_c[j]; fz_j=fz_c[j]
            end
            ox=CUDA.shfl_sync(0xffffffff,rx_j,L0)
            oy=CUDA.shfl_sync(0xffffffff,ry_j,L0)
            oz=CUDA.shfl_sync(0xffffffff,rz_j,L0)
            ff0=RWC.FloatFloat(0.0f0,0.0f0)
            oldx_ff=sub==Int32(0) ? ff0 : RWC._mic_ff(rx_j,ox,sbox[1],sbox[4])
            oldy_ff=sub==Int32(0) ? ff0 : RWC._mic_ff(ry_j,oy,sbox[2],sbox[5])
            oldz_ff=sub==Int32(0) ? ff0 : RWC._mic_ff(rz_j,oz,sbox[3],sbox[6])
            oldx32=Float32(oldx_ff); oldy32=Float32(oldy_ff); oldz32=Float32(oldz_ff)
            # B2(t-1) + RATTLE(t-1)
            hw32=(0.5f0*dtT)*(sub==Int32(0) ? sc_df.wO.hi : sc_df.wH.hi)
            ux0=muladd(hw32,fx_j,vx_j); uy0=muladd(hw32,fy_j,vy_j); uz0=muladd(hw32,fz_j,vz_j)
            u1,u2,u3,ok_r=RWC.rattle_water_warp_f32_s(oldx32,oldy32,oldz32,ux0,uy0,uz0,sc_df,sub,L0)
            du_b2=TRACK ? muladd(u1,fx_j,muladd(u2,fy_j,u3*fz_j)) : 0.0f0
            # B1(t) using the exact same f(t) still in registers
            v1x=muladd(hw32,fx_j,u1); v1y=muladd(hw32,fy_j,u2); v1z=muladd(hw32,fz_j,u3)
            if TRACK && valid && ok_r
                du_b1=muladd(v1x,fx_j,muladd(v1y,fy_j,v1z*fz_j))
                dU[j]=(dU[j]+du_b2)+du_b1
            end
            # O(t, DN_STEP) + A1(t)+A2(t) combined as old + (dt/2)*(v1 + v2)
            step=state[NL.DN_STEP]%UInt64
            id=valid ? _noise_id(tags,j) : Int32(1)
            xi=philox_normals(Float32,Val(3),seed,step,id,UInt32(0))
            if UNIF_BATH
                s_my=sub==Int32(0) ? wdf.sO : wdf.sH
                c_my=sub==Int32(0) ? wdf.cO : wdf.cH
                rr_my=sub==Int32(0) ? wdf.rrO : wdf.rrH
            else
                s_my=valid ? noise_c[j] : 0.0f0
                c_my=valid ? cT_c[j] : 1.0f0
                rr_my=valid ? rrT_c[j] : 0.0f0
            end
            b1=s_my*xi[1]; b2=s_my*xi[2]; b3=s_my*xi[3]
            v2x=fma(c_my,v1x,rr_my*b1); v2y=fma(c_my,v1y,rr_my*b2); v2z=fma(c_my,v1z,rr_my*b3)
            if TRACK && valid && ok_r
                g_my=UNIF_BATH ? (sub==Int32(0) ? wdf.gO : wdf.gH) : gamma_c[j]
                vb1=0.5f0*(v1x+v2x); vb2=0.5f0*(v1y+v2y); vb3=0.5f0*(v1z+v2z)
                vb2n=muladd(vb1,vb1,muladd(vb2,vb2,vb3*vb3))
                vbb=muladd(vb1,b1,muladd(vb2,b2,vb3*b3))
                dq[j]+=muladd(-g_my,vb2n,vbb*inv_dt_f32)
            end
            if FAST_F32
                h32=0.5f0*dtT
                tx32=fma(h32,v1x+v2x,oldx32); ty32=fma(h32,v1y+v2y,oldy32); tz32=fma(h32,v1z+v2z,oldz32)
                nx32,ny32,nz32,dxx,dxy,dxz,ok_s=RWC.settle_water_warp_f32_s(oldx32,oldy32,oldz32,tx32,ty32,tz32,sc_df,sub,L0)
                p1_raw=ox+nx32; p2_raw=oy+ny32; p3_raw=oz+nz32
                du1=nx32-oldx32; du2=ny32-oldy32; du3=nz32-oldz32
            else
                tx=oldx_ff+h_df*(v1x+v2x); ty=oldy_ff+h_df*(v1y+v2y); tz=oldz_ff+h_df*(v1z+v2z)
                nx,ny,nz,dxx,dxy,dxz,ok_s=RWC.settle_water_warp_df64_s(oldx_ff,oldy_ff,oldz_ff,tx,ty,tz,sc_df,sub,L0)
                p1_raw=Float32(ox+nx); p2_raw=Float32(oy+ny); p3_raw=Float32(oz+nz)
                du1=Float32(nx-oldx_ff); du2=Float32(ny-oldy_ff); du3=Float32(nz-oldz_ff)
            end
            ok=ok_r & ok_s
            if valid
                if sub==Int32(0)
                    status[w]=ok ? Int32(0) : (ok_r ? Int32(1) : Int32(2))
                    ok || _rw_latch!(state)
                end
                if ok
                    Lx=sbox[1]; Ly=sbox[2]; Lz=sbox[3]; iLx=sbox[4]; iLy=sbox[5]; iLz=sbox[6]
                    p1=_rw_wrap_box(p1_raw,Lx,iLx)
                    p2=_rw_wrap_box(p2_raw,Ly,iLy)
                    p3=_rw_wrap_box(p3_raw,Lz,iLz)
                    rx[j]=p1; ry[j]=p2; rz[j]=p3
                    vx[j]=fma(dxx,inv_dt_f32,v2x); vy[j]=fma(dxy,inv_dt_f32,v2y); vz[j]=fma(dxz,inv_dt_f32,v2z)
                    _rw_pack_posq!(posq_cfg,j,p1,p2,p3,Lx,Ly,Lz,iLx,iLy,iLz,Val(PACK_POSQ),Val(CHARGED))
                    if UNWRAP
                        unwrap[1][j]+=du1
                        unwrap[2][j]+=du2
                        unwrap[3][j]+=du3
                    end
                    if FIXED
                        bad=!(isfinite(p1) & isfinite(p2) & isfinite(p3))
                    else
                        dx=ClusterPairs._mic(p1-rx0[j],Lx); dy=ClusterPairs._mic(p2-ry0[j],Ly); dz=ClusterPairs._mic(p3-rz0[j],Lz)
                        rt=ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                        dx=ClusterPairs._mic(p1-px0[j],Lx); dy=ClusterPairs._mic(p2-py0[j],Ly); dz=ClusterPairs._mic(p3-pz0[j],Lz)
                        rp=max(rp,Float32(ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tp2)))
                    end
                end
            end
        end
    elseif SOLUTE
        idx=(warp_global-n_water_warps)*Int32(32)+lane+Int32(1)
        if idx<=length(sids_c)%Int32
            @inbounds begin
                j=sids_c[idx]
                step=state[NL.DN_STEP]%UInt64
                imj=sim_c[idx]
                hT=dtT*0.5f0
                ci=hT*imj
                oldT=RWC.SVector{3,Float32}(rx[j],ry[j],rz[j])
                f0T=RWC.SVector{3,Float32}(fx_c[j],fy_c[j],fz_c[j])
                uT=RWC.SVector{3,Float32}(muladd(ci,f0T[1],vx[j]),muladd(ci,f0T[2],vy[j]),muladd(ci,f0T[3],vz[j]))
                du_b2=TRACK ? RWC._dot3(uT,f0T) : 0.0f0
                v2T,trialT,du_b1,dq_j=_rw_baoab_atom_T(oldT,uT,f0T,imj,
                    gamma_c[j],noise_c[j],cT_c[j],rrT_c[j],hT,inv_dt_f32,seed,step,_noise_id(tags,j),Val(TRACK))
                if TRACK
                    dU[j]=(dU[j]+du_b2)+du_b1
                    dq[j]+=dq_j
                end
                Lx=sbox[1]; Ly=sbox[2]; Lz=sbox[3]; iLx=sbox[4]; iLy=sbox[5]; iLz=sbox[6]
                p1=_rw_wrap_box(trialT[1],Lx,iLx)
                p2=_rw_wrap_box(trialT[2],Ly,iLy)
                p3=_rw_wrap_box(trialT[3],Lz,iLz)
                rx[j]=p1; ry[j]=p2; rz[j]=p3
                vx[j]=v2T[1]; vy[j]=v2T[2]; vz[j]=v2T[3]
                _rw_pack_posq!(posq_cfg,j,p1,p2,p3,Lx,Ly,Lz,iLx,iLy,iLz,Val(PACK_POSQ),Val(CHARGED))
                if UNWRAP
                    d=trialT-oldT
                    unwrap[1][j]+=d[1]; unwrap[2][j]+=d[2]; unwrap[3][j]+=d[3]
                end
                if FIXED
                    bad=!(isfinite(p1) & isfinite(p2) & isfinite(p3))
                else
                    dx=ClusterPairs._mic(p1-rx0[j],Lx); dy=ClusterPairs._mic(p2-ry0[j],Ly); dz=ClusterPairs._mic(p3-rz0[j],Lz)
                    rt=ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                    dx=ClusterPairs._mic(p1-px0[j],Lx); dy=ClusterPairs._mic(p2-py0[j],Ly); dz=ClusterPairs._mic(p3-pz0[j],Lz)
                    rp=max(rp,Float32(ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tp2)))
                end
            end
        end
    end
    if FIXED
        if CUDA.vote_any_sync(0xffffffff,bad) && lane==Int32(0)
            infu=reinterpret(UInt32,Inf32)
            CUDA.atomic_max!(pointer(flags,1),infu)
            CUDA.atomic_max!(pointer(flags,2),infu)
        end
    else
        sh=CuStaticSharedArray(UInt32,2)
        ra=_rw_block_max(max(rb,rp),sh,1)
        rbb=_rw_block_max(rb,sh,2)
        if threadIdx().x==1
            ra!=UInt32(0) && CUDA.atomic_max!(pointer(flags,1),ra)
            rbb!=UInt32(0) && CUDA.atomic_max!(pointer(flags,2),rbb)
        end
    end
    return nothing
end

# 1-thread-per-water fused inter-step BAOAB kernel for `:f32`, `:f64`, `Float64`, or non-uniform waters.
function _rw_baoab_fused_step_kernel!(state,atoms,weights,status,solute_ids,solute_imass,r,v,f,unwrap,geom,wcfg,lcfg,
                                      flags,ref0,pref0,tb2::T,tp2::T,
                                      ::Val{UNWRAP},::Val{FIXED},::Val{F64},::Val{SOLUTE},::Val{UNIFORM},::Val{TRACK}) where {T,UNWRAP,FIXED,F64,SOLUTE,UNIFORM,TRACK}
    rx,ry,rz=r; vx,vy,vz=v; fx,fy,fz=f
    lengths2,lengths2_f64,sc,tol,maxiter,dt,dt64,inv_dt64=wcfg
    gamma,noise,c64_arr,rr64_arr,cT_arr,rrT_arr,wc,dq,dU,tags,seed=lcfg
    rx0,ry0,rz0=ref0; px0,py0,pz0=pref0
    box=@inbounds Definitions.box_lengths(geom,Val(3))
    sinv=CuStaticSharedArray(Float64,F64 ? 3 : 1)
    if F64
        tid=threadIdx().x
        @inbounds if blockDim().x>=3
            tid==Int32(1) && (sinv[1]=inv(Float64(box[1])))
            tid==Int32(2) && (sinv[2]=inv(Float64(box[2])))
            tid==Int32(3) && (sinv[3]=inv(Float64(box[3])))
        elseif tid==Int32(1)
            sinv[1]=inv(Float64(box[1])); sinv[2]=inv(Float64(box[2])); sinv[3]=inv(Float64(box[3]))
        end
        sync_threads()
    end
    nw=length(atoms)
    ntotal=SOLUTE ? nw+length(solute_ids) : nw
    w=(blockIdx().x-1)*blockDim().x+threadIdx().x
    rb=0.0f0; rp=0.0f0
    if w<=nw
        @inbounds begin
            ids=atoms[w]; im=weights[w]
            raw=RWC._load_water(rx,ry,rz,ids)
            v0=RWC._load_water(vx,vy,vz,ids); f0=RWC._load_water(fx,fy,fz,ids)
            step=state[NL.DN_STEP]%UInt64
            j1,j2,j3=ids[1],ids[2],ids[3]
            if F64
                box64=RWC._t3_64(box); inv_box64=(sinv[1],sinv[2],sinv[3]); im64=RWC._t3_64(im)
                raw64=RWC._w3_64(raw); origin64=raw64[1]
                old64=RWC.local_water_origin1_inv(raw64,box64,inv_box64)
                h64=0.5*dt64
                f64_1=RWC._sv64(f0[1]); f64_2=RWC._sv64(f0[2]); f64_3=RWC._sv64(f0[3])
                u64=(RWC._sv64(v0[1])+(h64*im64[1])*f64_1,
                     RWC._sv64(v0[2])+(h64*im64[2])*f64_2,
                     RWC._sv64(v0[3])+(h64*im64[3])*f64_3)
                u64,ok_r=RWC.rattle_water_fast(old64,u64,im64,sc,Val(UNIFORM))
                if !ok_r
                    status[w]=Int32(2)
                    _rw_latch!(state)
                else
                    u1T=RWC.SVector{3,T}(T(u64[1][1]),T(u64[1][2]),T(u64[1][3]))
                    u2T=RWC.SVector{3,T}(T(u64[2][1]),T(u64[2][2]),T(u64[2][3]))
                    u3T=RWC.SVector{3,T}(T(u64[3][1]),T(u64[3][2]),T(u64[3][3]))
                    if wc.uniform
                        g1=wc.gO; s1=wc.sO; c1=wc.cO; rr1=wc.rrO
                        g2=wc.gH; s2=wc.sH; c2=wc.cH; rr2=wc.rrH
                        g3=g2;    s3=s2;    c3=c2;    rr3=rr2
                    else
                        g1=Float64(gamma[j1]); s1=Float64(noise[j1]); c1=c64_arr[j1]; rr1=rr64_arr[j1]
                        g2=Float64(gamma[j2]); s2=Float64(noise[j2]); c2=c64_arr[j2]; rr2=rr64_arr[j2]
                        g3=Float64(gamma[j3]); s3=Float64(noise[j3]); c3=c64_arr[j3]; rr3=rr64_arr[j3]
                    end
                    v2_1,tr1,du1,dq1=_rw_baoab_atom_cr(old64[1],RWC._sv64(u1T),f64_1,im64[1],
                        g1,s1,c1,rr1,h64,inv_dt64,seed,step,_noise_id(tags,j1),T,Val(TRACK))
                    v2_2,tr2,du2,dq2=_rw_baoab_atom_cr(old64[2],RWC._sv64(u2T),f64_2,im64[2],
                        g2,s2,c2,rr2,h64,inv_dt64,seed,step,_noise_id(tags,j2),T,Val(TRACK))
                    v2_3,tr3,du3,dq3=_rw_baoab_atom_cr(old64[3],RWC._sv64(u3T),f64_3,im64[3],
                        g3,s3,c3,rr3,h64,inv_dt64,seed,step,_noise_id(tags,j3),T,Val(TRACK))
                    if TRACK
                        dU[j1]=(dU[j1]+muladd(u1T[1],f0[1][1],muladd(u1T[2],f0[1][2],u1T[3]*f0[1][3])))+du1
                        dU[j2]=(dU[j2]+muladd(u2T[1],f0[2][1],muladd(u2T[2],f0[2][2],u2T[3]*f0[2][3])))+du2
                        dU[j3]=(dU[j3]+muladd(u3T[1],f0[3][1],muladd(u3T[2],f0[3][2],u3T[3]*f0[3][3])))+du3
                        dq[j1]+=dq1; dq[j2]+=dq2; dq[j3]+=dq3
                    end
                    v2=(v2_1,v2_2,v2_3); trial64=(tr1,tr2,tr3)
                    x64,ok_s,_=RWC.constrain_water_uniform(old64,trial64,im64,lengths2_f64,sc,Float64(tol),maxiter,Val(UNIFORM))
                    status[w]=ok_s ? Int32(0) : Int32(1)
                    if !ok_s
                        _rw_latch!(state)
                    else
                        inv_boxT=(T(inv_box64[1]),T(inv_box64[2]),T(inv_box64[3]))
                        for k in 1:3
                            j=ids[k]
                            vk64=v2[k]+(x64[k]-trial64[k])*inv_dt64
                            p1=_rw_wrap_box(T(origin64[1]+x64[k][1]),box[1],inv_boxT[1])
                            p2=_rw_wrap_box(T(origin64[2]+x64[k][2]),box[2],inv_boxT[2])
                            p3=_rw_wrap_box(T(origin64[3]+x64[k][3]),box[3],inv_boxT[3])
                            rx[j]=p1; ry[j]=p2; rz[j]=p3
                            vx[j]=T(vk64[1]); vy[j]=T(vk64[2]); vz[j]=T(vk64[3])
                            if UNWRAP
                                d=x64[k]-old64[k]
                                unwrap[1][j]=T(Float64(unwrap[1][j])+d[1])
                                unwrap[2][j]=T(Float64(unwrap[2][j])+d[2])
                                unwrap[3][j]=T(Float64(unwrap[3][j])+d[3])
                            end
                            if FIXED
                                (isfinite(p1) & isfinite(p2) & isfinite(p3)) || (rb=Inf32)
                            else
                                dx=ClusterPairs._mic(p1-rx0[j],box[1]); dy=ClusterPairs._mic(p2-ry0[j],box[2]); dz=ClusterPairs._mic(p3-rz0[j],box[3])
                                rt=ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                                dx=ClusterPairs._mic(p1-px0[j],box[1]); dy=ClusterPairs._mic(p2-py0[j],box[2]); dz=ClusterPairs._mic(p3-pz0[j],box[3])
                                rp=max(rp,Float32(ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tp2)))
                            end
                        end
                    end
                end
            else
                origin=raw[1]
                inv_box=(inv(box[1]),inv(box[2]),inv(box[3]))
                oldT=RWC.local_water_origin1_inv(raw,box,inv_box)
                hT=dt*T(0.5); inv_dtT=T(inv_dt64)
                uT=(v0[1]+(hT*im[1])*f0[1],v0[2]+(hT*im[2])*f0[2],v0[3]+(hT*im[3])*f0[3])
                uT,ok_r=RWC.rattle_water_fast(oldT,uT,im,sc,Val(UNIFORM))
                if !ok_r
                    status[w]=Int32(2)
                    _rw_latch!(state)
                else
                    if wc.uniform
                        g1=T(wc.gO); s1=T(wc.sO); c1=T(wc.cO); rr1=T(wc.rrO)
                        g2=T(wc.gH); s2=T(wc.sH); c2=T(wc.cH); rr2=T(wc.rrH)
                        g3=g2;       s3=s2;       c3=c2;       rr3=rr2
                    else
                        g1=gamma[j1]; s1=noise[j1]; c1=cT_arr[j1]; rr1=rrT_arr[j1]
                        g2=gamma[j2]; s2=noise[j2]; c2=cT_arr[j2]; rr2=rrT_arr[j2]
                        g3=gamma[j3]; s3=noise[j3]; c3=cT_arr[j3]; rr3=rrT_arr[j3]
                    end
                    v2_1,tr1,du1,dq1=_rw_baoab_atom_T(oldT[1],uT[1],f0[1],im[1],
                        g1,s1,c1,rr1,hT,inv_dtT,seed,step,_noise_id(tags,j1),Val(TRACK))
                    v2_2,tr2,du2,dq2=_rw_baoab_atom_T(oldT[2],uT[2],f0[2],im[2],
                        g2,s2,c2,rr2,hT,inv_dtT,seed,step,_noise_id(tags,j2),Val(TRACK))
                    v2_3,tr3,du3,dq3=_rw_baoab_atom_T(oldT[3],uT[3],f0[3],im[3],
                        g3,s3,c3,rr3,hT,inv_dtT,seed,step,_noise_id(tags,j3),Val(TRACK))
                    if TRACK
                        dU[j1]=(dU[j1]+RWC._dot3(uT[1],f0[1]))+du1
                        dU[j2]=(dU[j2]+RWC._dot3(uT[2],f0[2]))+du2
                        dU[j3]=(dU[j3]+RWC._dot3(uT[3],f0[3]))+du3
                        dq[j1]+=dq1; dq[j2]+=dq2; dq[j3]+=dq3
                    end
                    v2T=(v2_1,v2_2,v2_3); trialT=(tr1,tr2,tr3)
                    xT,ok_s,_=RWC.constrain_water_uniform(oldT,trialT,im,lengths2,sc,tol,maxiter,Val(UNIFORM))
                    status[w]=ok_s ? Int32(0) : Int32(1)
                    if !ok_s
                        _rw_latch!(state)
                    else
                        Base.Cartesian.@nexprs 3 k -> begin
                            j=ids[k]
                            vk=v2T[k]+(xT[k]-trialT[k])*inv_dtT
                            p1=_rw_wrap_box(origin[1]+xT[k][1],box[1],inv_box[1])
                            p2=_rw_wrap_box(origin[2]+xT[k][2],box[2],inv_box[2])
                            p3=_rw_wrap_box(origin[3]+xT[k][3],box[3],inv_box[3])
                            rx[j]=p1; ry[j]=p2; rz[j]=p3
                            vx[j]=vk[1]; vy[j]=vk[2]; vz[j]=vk[3]
                            if UNWRAP
                                d=xT[k]-oldT[k]
                                unwrap[1][j]+=d[1]; unwrap[2][j]+=d[2]; unwrap[3][j]+=d[3]
                            end
                            if FIXED
                                (isfinite(p1) & isfinite(p2) & isfinite(p3)) || (rb=Inf32)
                            else
                                dx=ClusterPairs._mic(p1-rx0[j],box[1]); dy=ClusterPairs._mic(p2-ry0[j],box[2]); dz=ClusterPairs._mic(p3-rz0[j],box[3])
                                rt=ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                                dx=ClusterPairs._mic(p1-px0[j],box[1]); dy=ClusterPairs._mic(p2-py0[j],box[2]); dz=ClusterPairs._mic(p3-pz0[j],box[3])
                                rp=max(rp,Float32(ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tp2)))
                            end
                        end
                    end
                end
            end
        end
    elseif SOLUTE && w<=ntotal
        @inbounds begin
            idx=w-nw
            j=solute_ids[idx]
            step=state[NL.DN_STEP]%UInt64
            if F64
                box64=RWC._t3_64(box); inv_box64=(sinv[1],sinv[2],sinv[3])
                imj=Float64(solute_imass[idx])
                h64=0.5*dt64
                old64=RWC.SVector{3,Float64}(Float64(rx[j]),Float64(ry[j]),Float64(rz[j]))
                f0T=RWC.SVector{3,T}(fx[j],fy[j],fz[j])
                f0_64=RWC._sv64(f0T)
                u1=T(Float64(vx[j])+(h64*imj)*f0_64[1])
                u2=T(Float64(vy[j])+(h64*imj)*f0_64[2])
                u3=T(Float64(vz[j])+(h64*imj)*f0_64[3])
                du_b2=TRACK ? muladd(u1,f0T[1],muladd(u2,f0T[2],u3*f0T[3])) : zero(T)
                v2,trial,du_b1,dq_j=_rw_baoab_atom_cr(old64,RWC.SVector{3,Float64}(Float64(u1),Float64(u2),Float64(u3)),f0_64,imj,
                    Float64(gamma[j]),Float64(noise[j]),c64_arr[j],rr64_arr[j],h64,inv_dt64,seed,step,_noise_id(tags,j),T,Val(TRACK))
                if TRACK
                    dU[j]=(dU[j]+du_b2)+du_b1; dq[j]+=dq_j
                end
                inv_boxT=(T(inv_box64[1]),T(inv_box64[2]),T(inv_box64[3]))
                p1=_rw_wrap_box(T(trial[1]),box[1],inv_boxT[1])
                p2=_rw_wrap_box(T(trial[2]),box[2],inv_boxT[2])
                p3=_rw_wrap_box(T(trial[3]),box[3],inv_boxT[3])
                rx[j]=p1; ry[j]=p2; rz[j]=p3
                vx[j]=T(v2[1]); vy[j]=T(v2[2]); vz[j]=T(v2[3])
                if UNWRAP
                    d=trial-old64
                    unwrap[1][j]=T(Float64(unwrap[1][j])+d[1])
                    unwrap[2][j]=T(Float64(unwrap[2][j])+d[2])
                    unwrap[3][j]=T(Float64(unwrap[3][j])+d[3])
                end
            else
                inv_box=(inv(box[1]),inv(box[2]),inv(box[3]))
                imj=solute_imass[idx]
                hT=dt*T(0.5); inv_dtT=T(inv_dt64)
                oldT=RWC.SVector{3,T}(rx[j],ry[j],rz[j])
                f0T=RWC.SVector{3,T}(fx[j],fy[j],fz[j])
                ci=hT*imj
                uT=RWC.SVector{3,T}(muladd(ci,f0T[1],vx[j]),muladd(ci,f0T[2],vy[j]),muladd(ci,f0T[3],vz[j]))
                du_b2=TRACK ? RWC._dot3(uT,f0T) : zero(T)
                v2T,trialT,du_b1,dq_j=_rw_baoab_atom_T(oldT,uT,f0T,imj,
                    gamma[j],noise[j],cT_arr[j],rrT_arr[j],hT,inv_dtT,seed,step,_noise_id(tags,j),Val(TRACK))
                if TRACK
                    dU[j]=(dU[j]+du_b2)+du_b1; dq[j]+=dq_j
                end
                p1=_rw_wrap_box(trialT[1],box[1],inv_box[1])
                p2=_rw_wrap_box(trialT[2],box[2],inv_box[2])
                p3=_rw_wrap_box(trialT[3],box[3],inv_box[3])
                rx[j]=p1; ry[j]=p2; rz[j]=p3
                vx[j]=v2T[1]; vy[j]=v2T[2]; vz[j]=v2T[3]
                if UNWRAP
                    d=trialT-oldT
                    unwrap[1][j]+=d[1]; unwrap[2][j]+=d[2]; unwrap[3][j]+=d[3]
                end
            end
            if FIXED
                (isfinite(p1) & isfinite(p2) & isfinite(p3)) || (rb=Inf32)
            else
                dx=ClusterPairs._mic(p1-rx0[j],box[1]); dy=ClusterPairs._mic(p2-ry0[j],box[2]); dz=ClusterPairs._mic(p3-rz0[j],box[3])
                rt=ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                dx=ClusterPairs._mic(p1-px0[j],box[1]); dy=ClusterPairs._mic(p2-py0[j],box[2]); dz=ClusterPairs._mic(p3-pz0[j],box[3])
                rp=max(rp,Float32(ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tp2)))
            end
        end
    end
    sh=CuStaticSharedArray(UInt32,2)
    ra=_rw_block_max(max(rb,rp),sh,1)
    rbb=_rw_block_max(rb,sh,2)
    if threadIdx().x==1
        CUDA.atomic_max!(pointer(flags,1),ra)
        CUDA.atomic_max!(pointer(flags,2),rbb)
    end
    return nothing
end

# ==============================================================================
# Fused inter-step solute + star ConstraintClusters BAOAB kernel
# Replaces 4 tiny solute kernels (kick + rattle_star + drift + shake_star) with 1,
# matching the unfused 4-kernel sequence bit-for-bit (0 ULP in Float32)!
# ==============================================================================

@inline _cc_solute_im(im_arr,scalar_im::T,j::Int32,::Val{PER_MASS}) where {T,PER_MASS}=
    PER_MASS ? (@inbounds im_arr[j]) : scalar_im

@inline function _cc_b2_kick(::Type{P},vx,vy,vz,fx,fy,fz,imj::T,dtT::T,h64::Float64,j::Int32,
                             ::Val{SOL_F64},::Val{TRACK}) where {P,T,SOL_F64,TRACK}
    @inbounds begin
        fxj=fx[j]; fyj=fy[j]; fzj=fz[j]
        if SOL_F64
            im64=Float64(imj)
            u1=T(Float64(vx[j])+(h64*im64)*Float64(fxj))
            u2=T(Float64(vy[j])+(h64*im64)*Float64(fyj))
            u3=T(Float64(vz[j])+(h64*im64)*Float64(fzj))
        else
            ci=(dtT*T(0.5))*imj
            u1=fma(ci,fxj,vx[j]); u2=fma(ci,fyj,vy[j]); u3=fma(ci,fzj,vz[j])
        end
        du=TRACK ? fma(u1,fxj,fma(u2,fyj,u3*fzj)) : zero(T)
    end
    return RWC.SVector{3,P}(P(u1),P(u2),P(u3)),du
end

@inline function _cc_baoab_atom_step(r_oldT::RWC.SVector{3,T},old_rel::RWC.SVector{3,P},
                                     u_p::RWC.SVector{3,P},fx,fy,fz,du_b2::T,imj::T,
                                     dtT::T,dt64::Float64,inv_dt64::Float64,
                                     box,inv_boxT,LP,invLP,lcfg_cc,step::UInt64,j::Int32,unwrap,
                                     ::Val{SOL_F64},::Val{UNWRAP},::Val{TRACK}) where {P,T,SOL_F64,UNWRAP,TRACK}
    gamma,noise,c64_arr,rr64_arr,cT_arr,rrT_arr,dq,dU,tags,seed=lcfg_cc
    @inbounds fT=RWC.SVector{3,T}(fx[j],fy[j],fz[j])
    uT=RWC.SVector{3,T}(T(u_p[1]),T(u_p[2]),T(u_p[3]))
    if SOL_F64
        h64=0.5*dt64
        old64=RWC._sv64(r_oldT)
        @inbounds v2_64,trial64,du_b1,dq_j=_rw_baoab_atom_cr(old64,RWC._sv64(uT),RWC._sv64(fT),Float64(imj),
            Float64(gamma[j]),Float64(noise[j]),c64_arr[j],rr64_arr[j],h64,inv_dt64,seed,step,_noise_id(tags,j),T,Val(TRACK))
        if TRACK
            @inbounds begin dU[j]=(dU[j]+du_b2)+du_b1; dq[j]+=dq_j end
        end
        p1=_rw_wrap_box(T(trial64[1]),box[1],inv_boxT[1])
        p2=_rw_wrap_box(T(trial64[2]),box[2],inv_boxT[2])
        p3=_rw_wrap_box(T(trial64[3]),box[3],inv_boxT[3])
        v2T=RWC.SVector{3,T}(T(v2_64[1]),T(v2_64[2]),T(v2_64[3]))
        if UNWRAP
            d=trial64-old64
            @inbounds begin
                unwrap[1][j]=T(Float64(unwrap[1][j])+d[1])
                unwrap[2][j]=T(Float64(unwrap[2][j])+d[2])
                unwrap[3][j]=T(Float64(unwrap[3][j])+d[3])
            end
        end
    else
        hT=dtT*T(0.5); inv_dtT=T(inv_dt64)
        @inbounds v2T,trialT,du_b1,dq_j=_rw_baoab_atom_T(r_oldT,uT,fT,imj,
            gamma[j],noise[j],cT_arr[j],rrT_arr[j],hT,inv_dtT,seed,step,_noise_id(tags,j),Val(TRACK))
        if TRACK
            @inbounds begin dU[j]=(dU[j]+du_b2)+du_b1; dq[j]+=dq_j end
        end
        p1=_rw_wrap_box(trialT[1],box[1],inv_boxT[1])
        p2=_rw_wrap_box(trialT[2],box[2],inv_boxT[2])
        p3=_rw_wrap_box(trialT[3],box[3],inv_boxT[3])
        if UNWRAP
            d=trialT-r_oldT
            @inbounds begin unwrap[1][j]+=d[1]; unwrap[2][j]+=d[2]; unwrap[3][j]+=d[3] end
        end
    end
    pP=RWC.SVector{3,P}(P(p1),P(p2),P(p3))
    r_oldP=RWC.SVector{3,P}(P(r_oldT[1]),P(r_oldT[2]),P(r_oldT[3]))
    trial_rel=old_rel+CC._mic3_inv(pP-r_oldP,LP,invLP)
    return v2T,trial_rel
end

@inline function _cc_fused_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,
                                       ref0,pref0,posq_cfg,box,inv_boxT,LP,invLP,tb2::T,tp2::T,
                                       j::Int32,oc::RWC.SVector{3,P},
                                       xnew::RWC.SVector{3,P},trial_rel::RWC.SVector{3,P},
                                       v2T::RWC.SVector{3,T},inv_dtP::P,
                                       rb::Float32,rp::Float32,bad::Bool,
                                       ::Val{UNWRAP},::Val{FIXED},::Val{PACK_POSQ},::Val{CHARGED}) where {P,T,UNWRAP,FIXED,PACK_POSQ,CHARGED}
    dx=xnew-trial_rel
    p=CC._mic3_inv(oc+xnew,LP,invLP)
    p1=T(p[1]); p2=T(p[2]); p3=T(p[3])
    @inbounds begin
        rx[j]=p1; ry[j]=p2; rz[j]=p3
        vx[j]=T(fma(dx[1],inv_dtP,P(v2T[1])))
        vy[j]=T(fma(dx[2],inv_dtP,P(v2T[2])))
        vz[j]=T(fma(dx[3],inv_dtP,P(v2T[3])))
        if T===Float32 && PACK_POSQ
            _rw_pack_posq!(posq_cfg,j,p1,p2,p3,box[1],box[2],box[3],inv_boxT[1],inv_boxT[2],inv_boxT[3],Val(true),Val(CHARGED))
        end
        if UNWRAP
            unwrap[1][j]=T(P(unwrap[1][j])+dx[1])
            unwrap[2][j]=T(P(unwrap[2][j])+dx[2])
            unwrap[3][j]=T(P(unwrap[3][j])+dx[3])
        end
        if FIXED
            bad|=!(isfinite(p1) & isfinite(p2) & isfinite(p3))
        else
            rx0,ry0,rz0=ref0; px0,py0,pz0=pref0
            d1=ClusterPairs._mic(p1-rx0[j],box[1]); d2=ClusterPairs._mic(p2-ry0[j],box[2]); d3=ClusterPairs._mic(p3-rz0[j],box[3])
            rt=ClusterPairs._ratio(d1*d1+d2*d2+d3*d3,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
            d1=ClusterPairs._mic(p1-px0[j],box[1]); d2=ClusterPairs._mic(p2-py0[j],box[2]); d3=ClusterPairs._mic(p3-pz0[j],box[3])
            rp=max(rp,Float32(ClusterPairs._ratio(d1*d1+d2*d2+d3*d3,tp2)))
        end
    end
    return rb,rp,bad
end

function _cc_baoab_fused_step_kernel!(state,topo,dsqs,invm,status,free_ids,free_imass,im_arr,scalar_im::T,
                                      r,v,f,unwrap,geom,ctrl,lcfg_cc,flags,ref0,pref0,posq_cfg,
                                      tb2::T,tp2::T,n123::Int32,pad123::Int32,
                                      ::Val{F64},::Val{SOL_F64},::Val{PER_MASS},::Val{UNWRAP},::Val{FIXED},::Val{TRACK},
                                      ::Val{PACK_POSQ},::Val{CHARGED}) where {T,F64,SOL_F64,PER_MASS,UNWRAP,FIXED,TRACK,PACK_POSQ,CHARGED}
    c_idx,h1,h2,h3,_,k_bonds=topo
    d1_sq,d2_sq,d3_sq,_=dsqs
    inv_mc,inv_mh1,inv_mh2,inv_mh3,_=invm
    rx,ry,rz=r; vx,vy,vz=v; fx,fy,fz=f
    tol,maxiter,dtT,dt64,inv_dt64,inv_dtP=ctrl
    gamma,noise,c64_arr,rr64_arr,cT_arr,rrT_arr,dq,dU,tags,seed=lcfg_cc
    P=F64 ? Float64 : T
    h64=0.5*dt64
    sboxT=CuStaticSharedArray(T,6)
    sboxP=CuStaticSharedArray(P,F64 ? 6 : 1)
    tid_b=threadIdx().x-Int32(1)
    @inbounds if tid_b<Int32(3)
        b=Definitions.box_lengths(geom,Val(3))
        Lt=tid_b==Int32(0) ? b[1] : (tid_b==Int32(1) ? b[2] : b[3])
        sboxT[tid_b+Int32(1)]=Lt
        sboxT[tid_b+Int32(4)]=inv(Lt)
        if F64
            Lp=P(Lt)
            sboxP[tid_b+Int32(1)]=Lp
            sboxP[tid_b+Int32(4)]=inv(Lp)
        end
    end
    sync_threads()
    @inbounds begin
        box=(sboxT[1],sboxT[2],sboxT[3])
        inv_boxT=(sboxT[4],sboxT[5],sboxT[6])
        LP=F64 ? (sboxP[1],sboxP[2],sboxP[3]) : box
        invLP=F64 ? (sboxP[4],sboxP[5],sboxP[6]) : inv_boxT
    end
    t=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    rb=0.0f0; rp=0.0f0; bad=false
    if t<=n123
        @inbounds begin
            i=t
            ic=c_idx[i]; k=k_bonds[i]; wc=P(inv_mc[i])
            imc=_cc_solute_im(im_arr,scalar_im,ic,Val(PER_MASS))
            step=state[NL.DN_STEP]%UInt64
            rcT=RWC.SVector{3,T}(rx[ic],ry[ic],rz[ic])
            oc=RWC.SVector{3,P}(P(rcT[1]),P(rcT[2]),P(rcT[3]))
            uc0,duc_b2=_cc_b2_kick(P,vx,vy,vz,fx,fy,fz,imc,dtT,h64,ic,Val(SOL_F64),Val(TRACK))
            z3P=RWC.SVector{3,P}(zero(P),zero(P),zero(P))
            if k==Int32(1)
                j1=h1[i]; w1=P(inv_mh1[i])
                im1=_cc_solute_im(im_arr,scalar_im,j1,Val(PER_MASS))
                r1T=RWC.SVector{3,T}(rx[j1],ry[j1],rz[j1])
                r1P=RWC.SVector{3,P}(P(r1T[1]),P(r1T[2]),P(r1T[3]))
                d1=CC._mic3_inv(oc-r1P,LP,invLP)
                oh1=CC._mic3_inv(r1P-oc,LP,invLP)
                u10,du1_b2=_cc_b2_kick(P,vx,vy,vz,fx,fy,fz,im1,dtT,h64,j1,Val(SOL_F64),Val(TRACK))
                uc,u1,ok_r=CC.rattle_star1(d1,uc0,u10,wc,w1)
                if !ok_r
                    status[i]=Int32(2); _rw_latch!(state)
                else
                    v2c,tc=_cc_baoab_atom_step(rcT,z3P,uc,fx,fy,fz,duc_b2,imc,dtT,dt64,inv_dt64,
                        box,inv_boxT,LP,invLP,lcfg_cc,step,ic,unwrap,Val(SOL_F64),Val(UNWRAP),Val(TRACK))
                    v21,th1=_cc_baoab_atom_step(r1T,oh1,u1,fx,fy,fz,du1_b2,im1,dtT,dt64,inv_dt64,
                        box,inv_boxT,LP,invLP,lcfg_cc,step,j1,unwrap,Val(SOL_F64),Val(UNWRAP),Val(TRACK))
                    xc,xh1,ok_s=CC.shake_star1(-oh1,tc,th1,wc,w1,P(d1_sq[i]))
                    status[i]=ok_s ? Int32(0) : Int32(1)
                    if !ok_s
                        _rw_latch!(state)
                    else
                        rb,rp,bad=_cc_fused_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,ref0,pref0,posq_cfg,box,inv_boxT,LP,invLP,tb2,tp2,
                            ic,oc,xc,tc,v2c,inv_dtP,rb,rp,bad,Val(UNWRAP),Val(FIXED),Val(PACK_POSQ),Val(CHARGED))
                        rb,rp,bad=_cc_fused_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,ref0,pref0,posq_cfg,box,inv_boxT,LP,invLP,tb2,tp2,
                            j1,oc,xh1,th1,v21,inv_dtP,rb,rp,bad,Val(UNWRAP),Val(FIXED),Val(PACK_POSQ),Val(CHARGED))
                    end
                end
            elseif k==Int32(2)
                j1=h1[i]; j2=h2[i]; w1=P(inv_mh1[i]); w2=P(inv_mh2[i])
                im1=_cc_solute_im(im_arr,scalar_im,j1,Val(PER_MASS))
                im2=_cc_solute_im(im_arr,scalar_im,j2,Val(PER_MASS))
                r1T=RWC.SVector{3,T}(rx[j1],ry[j1],rz[j1]); r1P=RWC.SVector{3,P}(P(r1T[1]),P(r1T[2]),P(r1T[3]))
                r2T=RWC.SVector{3,T}(rx[j2],ry[j2],rz[j2]); r2P=RWC.SVector{3,P}(P(r2T[1]),P(r2T[2]),P(r2T[3]))
                d1=CC._mic3_inv(oc-r1P,LP,invLP); d2=CC._mic3_inv(oc-r2P,LP,invLP)
                oh1=CC._mic3_inv(r1P-oc,LP,invLP); oh2=CC._mic3_inv(r2P-oc,LP,invLP)
                u10,du1_b2=_cc_b2_kick(P,vx,vy,vz,fx,fy,fz,im1,dtT,h64,j1,Val(SOL_F64),Val(TRACK))
                u20,du2_b2=_cc_b2_kick(P,vx,vy,vz,fx,fy,fz,im2,dtT,h64,j2,Val(SOL_F64),Val(TRACK))
                uc,u1,u2,ok_r=CC.rattle_star2(d1,d2,uc0,u10,u20,wc,w1,w2)
                if !ok_r
                    status[i]=Int32(2); _rw_latch!(state)
                else
                    v2c,tc=_cc_baoab_atom_step(rcT,z3P,uc,fx,fy,fz,duc_b2,imc,dtT,dt64,inv_dt64,
                        box,inv_boxT,LP,invLP,lcfg_cc,step,ic,unwrap,Val(SOL_F64),Val(UNWRAP),Val(TRACK))
                    v21,th1=_cc_baoab_atom_step(r1T,oh1,u1,fx,fy,fz,du1_b2,im1,dtT,dt64,inv_dt64,
                        box,inv_boxT,LP,invLP,lcfg_cc,step,j1,unwrap,Val(SOL_F64),Val(UNWRAP),Val(TRACK))
                    v22,th2=_cc_baoab_atom_step(r2T,oh2,u2,fx,fy,fz,du2_b2,im2,dtT,dt64,inv_dt64,
                        box,inv_boxT,LP,invLP,lcfg_cc,step,j2,unwrap,Val(SOL_F64),Val(UNWRAP),Val(TRACK))
                    xc,xh1,xh2,ok_s=CC.shake_star2(-oh1,-oh2,tc,th1,th2,wc,w1,w2,P(d1_sq[i]),P(d2_sq[i]),tol,maxiter)
                    status[i]=ok_s ? Int32(0) : Int32(1)
                    if !ok_s
                        _rw_latch!(state)
                    else
                        rb,rp,bad=_cc_fused_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,ref0,pref0,posq_cfg,box,inv_boxT,LP,invLP,tb2,tp2,
                            ic,oc,xc,tc,v2c,inv_dtP,rb,rp,bad,Val(UNWRAP),Val(FIXED),Val(PACK_POSQ),Val(CHARGED))
                        rb,rp,bad=_cc_fused_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,ref0,pref0,posq_cfg,box,inv_boxT,LP,invLP,tb2,tp2,
                            j1,oc,xh1,th1,v21,inv_dtP,rb,rp,bad,Val(UNWRAP),Val(FIXED),Val(PACK_POSQ),Val(CHARGED))
                        rb,rp,bad=_cc_fused_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,ref0,pref0,posq_cfg,box,inv_boxT,LP,invLP,tb2,tp2,
                            j2,oc,xh2,th2,v22,inv_dtP,rb,rp,bad,Val(UNWRAP),Val(FIXED),Val(PACK_POSQ),Val(CHARGED))
                    end
                end
            else
                j1=h1[i]; j2=h2[i]; j3=h3[i]
                w1=P(inv_mh1[i]); w2=P(inv_mh2[i]); w3=P(inv_mh3[i])
                im1=_cc_solute_im(im_arr,scalar_im,j1,Val(PER_MASS))
                im2=_cc_solute_im(im_arr,scalar_im,j2,Val(PER_MASS))
                im3=_cc_solute_im(im_arr,scalar_im,j3,Val(PER_MASS))
                r1T=RWC.SVector{3,T}(rx[j1],ry[j1],rz[j1]); r1P=RWC.SVector{3,P}(P(r1T[1]),P(r1T[2]),P(r1T[3]))
                r2T=RWC.SVector{3,T}(rx[j2],ry[j2],rz[j2]); r2P=RWC.SVector{3,P}(P(r2T[1]),P(r2T[2]),P(r2T[3]))
                r3T=RWC.SVector{3,T}(rx[j3],ry[j3],rz[j3]); r3P=RWC.SVector{3,P}(P(r3T[1]),P(r3T[2]),P(r3T[3]))
                d1=CC._mic3_inv(oc-r1P,LP,invLP); d2=CC._mic3_inv(oc-r2P,LP,invLP); d3=CC._mic3_inv(oc-r3P,LP,invLP)
                oh1=CC._mic3_inv(r1P-oc,LP,invLP); oh2=CC._mic3_inv(r2P-oc,LP,invLP); oh3=CC._mic3_inv(r3P-oc,LP,invLP)
                u10,du1_b2=_cc_b2_kick(P,vx,vy,vz,fx,fy,fz,im1,dtT,h64,j1,Val(SOL_F64),Val(TRACK))
                u20,du2_b2=_cc_b2_kick(P,vx,vy,vz,fx,fy,fz,im2,dtT,h64,j2,Val(SOL_F64),Val(TRACK))
                u30,du3_b2=_cc_b2_kick(P,vx,vy,vz,fx,fy,fz,im3,dtT,h64,j3,Val(SOL_F64),Val(TRACK))
                uc,u1,u2,u3,ok_r=CC.rattle_star3(d1,d2,d3,uc0,u10,u20,u30,wc,w1,w2,w3)
                if !ok_r
                    status[i]=Int32(2); _rw_latch!(state)
                else
                    v2c,tc=_cc_baoab_atom_step(rcT,z3P,uc,fx,fy,fz,duc_b2,imc,dtT,dt64,inv_dt64,
                        box,inv_boxT,LP,invLP,lcfg_cc,step,ic,unwrap,Val(SOL_F64),Val(UNWRAP),Val(TRACK))
                    v21,th1=_cc_baoab_atom_step(r1T,oh1,u1,fx,fy,fz,du1_b2,im1,dtT,dt64,inv_dt64,
                        box,inv_boxT,LP,invLP,lcfg_cc,step,j1,unwrap,Val(SOL_F64),Val(UNWRAP),Val(TRACK))
                    v22,th2=_cc_baoab_atom_step(r2T,oh2,u2,fx,fy,fz,du2_b2,im2,dtT,dt64,inv_dt64,
                        box,inv_boxT,LP,invLP,lcfg_cc,step,j2,unwrap,Val(SOL_F64),Val(UNWRAP),Val(TRACK))
                    v23,th3=_cc_baoab_atom_step(r3T,oh3,u3,fx,fy,fz,du3_b2,im3,dtT,dt64,inv_dt64,
                        box,inv_boxT,LP,invLP,lcfg_cc,step,j3,unwrap,Val(SOL_F64),Val(UNWRAP),Val(TRACK))
                    xc,xh1,xh2,xh3,ok_s=CC.shake_star3(-oh1,-oh2,-oh3,tc,th1,th2,th3,
                        wc,w1,w2,w3,P(d1_sq[i]),P(d2_sq[i]),P(d3_sq[i]),tol,maxiter)
                    status[i]=ok_s ? Int32(0) : Int32(1)
                    if !ok_s
                        _rw_latch!(state)
                    else
                        rb,rp,bad=_cc_fused_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,ref0,pref0,posq_cfg,box,inv_boxT,LP,invLP,tb2,tp2,
                            ic,oc,xc,tc,v2c,inv_dtP,rb,rp,bad,Val(UNWRAP),Val(FIXED),Val(PACK_POSQ),Val(CHARGED))
                        rb,rp,bad=_cc_fused_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,ref0,pref0,posq_cfg,box,inv_boxT,LP,invLP,tb2,tp2,
                            j1,oc,xh1,th1,v21,inv_dtP,rb,rp,bad,Val(UNWRAP),Val(FIXED),Val(PACK_POSQ),Val(CHARGED))
                        rb,rp,bad=_cc_fused_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,ref0,pref0,posq_cfg,box,inv_boxT,LP,invLP,tb2,tp2,
                            j2,oc,xh2,th2,v22,inv_dtP,rb,rp,bad,Val(UNWRAP),Val(FIXED),Val(PACK_POSQ),Val(CHARGED))
                        rb,rp,bad=_cc_fused_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,ref0,pref0,posq_cfg,box,inv_boxT,LP,invLP,tb2,tp2,
                            j3,oc,xh3,th3,v23,inv_dtP,rb,rp,bad,Val(UNWRAP),Val(FIXED),Val(PACK_POSQ),Val(CHARGED))
                    end
                end
            end
        end
    elseif t>pad123
        idx=t-pad123
        if idx<=length(free_ids)%Int32
            @inbounds begin
                j=free_ids[idx]
                imj=free_imass[idx]
                step=state[NL.DN_STEP]%UInt64
                fT=RWC.SVector{3,T}(fx[j],fy[j],fz[j])
                r_oldT=RWC.SVector{3,T}(rx[j],ry[j],rz[j])
                if SOL_F64
                    im64=Float64(imj)
                    u1=T(Float64(vx[j])+(h64*im64)*Float64(fT[1]))
                    u2=T(Float64(vy[j])+(h64*im64)*Float64(fT[2]))
                    u3=T(Float64(vz[j])+(h64*im64)*Float64(fT[3]))
                    du_b2=TRACK ? muladd(u1,fT[1],muladd(u2,fT[2],u3*fT[3])) : zero(T)
                    old64=RWC._sv64(r_oldT)
                    v2_64,trial64,du_b1,dq_j=_rw_baoab_atom_cr(old64,RWC.SVector{3,Float64}(Float64(u1),Float64(u2),Float64(u3)),
                        RWC._sv64(fT),im64,Float64(gamma[j]),Float64(noise[j]),c64_arr[j],rr64_arr[j],h64,inv_dt64,seed,step,_noise_id(tags,j),T,Val(TRACK))
                    if TRACK
                        dU[j]=(dU[j]+du_b2)+du_b1; dq[j]+=dq_j
                    end
                    p1=_rw_wrap_box(T(trial64[1]),box[1],inv_boxT[1])
                    p2=_rw_wrap_box(T(trial64[2]),box[2],inv_boxT[2])
                    p3=_rw_wrap_box(T(trial64[3]),box[3],inv_boxT[3])
                    rx[j]=p1; ry[j]=p2; rz[j]=p3
                    vx[j]=T(v2_64[1]); vy[j]=T(v2_64[2]); vz[j]=T(v2_64[3])
                    if UNWRAP
                        d=trial64-old64
                        unwrap[1][j]=T(Float64(unwrap[1][j])+d[1])
                        unwrap[2][j]=T(Float64(unwrap[2][j])+d[2])
                        unwrap[3][j]=T(Float64(unwrap[3][j])+d[3])
                    end
                else
                    hT=dtT*T(0.5); ci=hT*imj
                    u1=muladd(ci,fT[1],vx[j]); u2=muladd(ci,fT[2],vy[j]); u3=muladd(ci,fT[3],vz[j])
                    du_b2=TRACK ? muladd(u1,fT[1],muladd(u2,fT[2],u3*fT[3])) : zero(T)
                    v2T,trialT,du_b1,dq_j=_rw_baoab_atom_T(r_oldT,RWC.SVector{3,T}(u1,u2,u3),fT,imj,
                        gamma[j],noise[j],cT_arr[j],rrT_arr[j],hT,T(inv_dt64),seed,step,_noise_id(tags,j),Val(TRACK))
                    if TRACK
                        dU[j]=(dU[j]+du_b2)+du_b1; dq[j]+=dq_j
                    end
                    p1=_rw_wrap_box(trialT[1],box[1],inv_boxT[1])
                    p2=_rw_wrap_box(trialT[2],box[2],inv_boxT[2])
                    p3=_rw_wrap_box(trialT[3],box[3],inv_boxT[3])
                    rx[j]=p1; ry[j]=p2; rz[j]=p3
                    vx[j]=v2T[1]; vy[j]=v2T[2]; vz[j]=v2T[3]
                    if UNWRAP
                        d=trialT-r_oldT
                        unwrap[1][j]+=d[1]; unwrap[2][j]+=d[2]; unwrap[3][j]+=d[3]
                    end
                end
                if T===Float32 && PACK_POSQ
                    _rw_pack_posq!(posq_cfg,j,p1,p2,p3,box[1],box[2],box[3],inv_boxT[1],inv_boxT[2],inv_boxT[3],Val(true),Val(CHARGED))
                end
                if FIXED
                    bad=!(isfinite(p1) & isfinite(p2) & isfinite(p3))
                else
                    rx0,ry0,rz0=ref0; px0,py0,pz0=pref0
                    d1=ClusterPairs._mic(p1-rx0[j],box[1]); d2=ClusterPairs._mic(p2-ry0[j],box[2]); d3=ClusterPairs._mic(p3-rz0[j],box[3])
                    rt=ClusterPairs._ratio(d1*d1+d2*d2+d3*d3,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                    d1=ClusterPairs._mic(p1-px0[j],box[1]); d2=ClusterPairs._mic(p2-py0[j],box[2]); d3=ClusterPairs._mic(p3-pz0[j],box[3])
                    rp=max(rp,Float32(ClusterPairs._ratio(d1*d1+d2*d2+d3*d3,tp2)))
                end
            end
        end
    end
    if FIXED
        if CUDA.vote_any_sync(0xffffffff,bad) && ((threadIdx().x-Int32(1)) & Int32(31))==Int32(0)
            infu=reinterpret(UInt32,Inf32)
            CUDA.atomic_max!(pointer(flags,1),infu)
            CUDA.atomic_max!(pointer(flags,2),infu)
        end
    else
        sh=CuStaticSharedArray(UInt32,2)
        ra=_rw_block_max(max(rb,rp),sh,1)
        rbb=_rw_block_max(rb,sh,2)
        if threadIdx().x==1
            ra!=UInt32(0) && CUDA.atomic_max!(pointer(flags,1),ra)
            rbb!=UInt32(0) && CUDA.atomic_max!(pointer(flags,2),rbb)
        end
    end
    return nothing
end

function _cc_baoab_fused_star4_kernel!(state,topo,dsqs,invm,status,im_arr,scalar_im::T,
                                       r,v,f,unwrap,geom,ctrl,lcfg_cc,flags,ref0,pref0,posq_cfg,
                                       tb2::T,tp2::T,start_idx::Int32,count::Int32,
                                       ::Val{F64},::Val{SOL_F64},::Val{PER_MASS},::Val{UNWRAP},::Val{FIXED},::Val{TRACK},
                                       ::Val{PACK_POSQ},::Val{CHARGED}) where {T,F64,SOL_F64,PER_MASS,UNWRAP,FIXED,TRACK,PACK_POSQ,CHARGED}
    c_idx,h1,h2,h3,h4,_=topo
    d1_sq,d2_sq,d3_sq,d4_sq=dsqs
    inv_mc,inv_mh1,inv_mh2,inv_mh3,inv_mh4=invm
    rx,ry,rz=r; vx,vy,vz=v; fx,fy,fz=f
    tol,maxiter,dtT,dt64,inv_dt64,inv_dtP=ctrl
    P=F64 ? Float64 : T
    h64=0.5*dt64
    sboxT=CuStaticSharedArray(T,6)
    sboxP=CuStaticSharedArray(P,F64 ? 6 : 1)
    tid_b=threadIdx().x-Int32(1)
    @inbounds if tid_b<Int32(3)
        b=Definitions.box_lengths(geom,Val(3))
        Lt=tid_b==Int32(0) ? b[1] : (tid_b==Int32(1) ? b[2] : b[3])
        sboxT[tid_b+Int32(1)]=Lt
        sboxT[tid_b+Int32(4)]=inv(Lt)
        if F64
            Lp=P(Lt)
            sboxP[tid_b+Int32(1)]=Lp
            sboxP[tid_b+Int32(4)]=inv(Lp)
        end
    end
    sync_threads()
    @inbounds begin
        box=(sboxT[1],sboxT[2],sboxT[3])
        inv_boxT=(sboxT[4],sboxT[5],sboxT[6])
        LP=F64 ? (sboxP[1],sboxP[2],sboxP[3]) : box
        invLP=F64 ? (sboxP[4],sboxP[5],sboxP[6]) : inv_boxT
    end
    t=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    rb=0.0f0; rp=0.0f0; bad=false
    if t<=count
        @inbounds begin
            i=start_idx+t-Int32(1)
            ic=c_idx[i]; j1=h1[i]; j2=h2[i]; j3=h3[i]; j4=h4[i]
            wc=P(inv_mc[i]); w1=P(inv_mh1[i]); w2=P(inv_mh2[i]); w3=P(inv_mh3[i]); w4=P(inv_mh4[i])
            imc=_cc_solute_im(im_arr,scalar_im,ic,Val(PER_MASS))
            im1=_cc_solute_im(im_arr,scalar_im,j1,Val(PER_MASS))
            im2=_cc_solute_im(im_arr,scalar_im,j2,Val(PER_MASS))
            im3=_cc_solute_im(im_arr,scalar_im,j3,Val(PER_MASS))
            im4=_cc_solute_im(im_arr,scalar_im,j4,Val(PER_MASS))
            step=state[NL.DN_STEP]%UInt64
            rcT=RWC.SVector{3,T}(rx[ic],ry[ic],rz[ic]); oc=RWC.SVector{3,P}(P(rcT[1]),P(rcT[2]),P(rcT[3]))
            r1T=RWC.SVector{3,T}(rx[j1],ry[j1],rz[j1]); r1P=RWC.SVector{3,P}(P(r1T[1]),P(r1T[2]),P(r1T[3]))
            r2T=RWC.SVector{3,T}(rx[j2],ry[j2],rz[j2]); r2P=RWC.SVector{3,P}(P(r2T[1]),P(r2T[2]),P(r2T[3]))
            r3T=RWC.SVector{3,T}(rx[j3],ry[j3],rz[j3]); r3P=RWC.SVector{3,P}(P(r3T[1]),P(r3T[2]),P(r3T[3]))
            r4T=RWC.SVector{3,T}(rx[j4],ry[j4],rz[j4]); r4P=RWC.SVector{3,P}(P(r4T[1]),P(r4T[2]),P(r4T[3]))
            d1=CC._mic3_inv(oc-r1P,LP,invLP); d2=CC._mic3_inv(oc-r2P,LP,invLP)
            d3=CC._mic3_inv(oc-r3P,LP,invLP); d4=CC._mic3_inv(oc-r4P,LP,invLP)
            oh1=CC._mic3_inv(r1P-oc,LP,invLP); oh2=CC._mic3_inv(r2P-oc,LP,invLP)
            oh3=CC._mic3_inv(r3P-oc,LP,invLP); oh4=CC._mic3_inv(r4P-oc,LP,invLP)
            uc0,duc_b2=_cc_b2_kick(P,vx,vy,vz,fx,fy,fz,imc,dtT,h64,ic,Val(SOL_F64),Val(TRACK))
            u10,du1_b2=_cc_b2_kick(P,vx,vy,vz,fx,fy,fz,im1,dtT,h64,j1,Val(SOL_F64),Val(TRACK))
            u20,du2_b2=_cc_b2_kick(P,vx,vy,vz,fx,fy,fz,im2,dtT,h64,j2,Val(SOL_F64),Val(TRACK))
            u30,du3_b2=_cc_b2_kick(P,vx,vy,vz,fx,fy,fz,im3,dtT,h64,j3,Val(SOL_F64),Val(TRACK))
            u40,du4_b2=_cc_b2_kick(P,vx,vy,vz,fx,fy,fz,im4,dtT,h64,j4,Val(SOL_F64),Val(TRACK))
            uc,u1,u2,u3,u4,ok_r=CC.rattle_star4(d1,d2,d3,d4,uc0,u10,u20,u30,u40,wc,w1,w2,w3,w4)
            z3P=RWC.SVector{3,P}(zero(P),zero(P),zero(P))
            if !ok_r
                status[i]=Int32(2); _rw_latch!(state)
            else
                v2c,tc=_cc_baoab_atom_step(rcT,z3P,uc,fx,fy,fz,duc_b2,imc,dtT,dt64,inv_dt64,
                    box,inv_boxT,LP,invLP,lcfg_cc,step,ic,unwrap,Val(SOL_F64),Val(UNWRAP),Val(TRACK))
                v21,th1=_cc_baoab_atom_step(r1T,oh1,u1,fx,fy,fz,du1_b2,im1,dtT,dt64,inv_dt64,
                    box,inv_boxT,LP,invLP,lcfg_cc,step,j1,unwrap,Val(SOL_F64),Val(UNWRAP),Val(TRACK))
                v22,th2=_cc_baoab_atom_step(r2T,oh2,u2,fx,fy,fz,du2_b2,im2,dtT,dt64,inv_dt64,
                    box,inv_boxT,LP,invLP,lcfg_cc,step,j2,unwrap,Val(SOL_F64),Val(UNWRAP),Val(TRACK))
                v23,th3=_cc_baoab_atom_step(r3T,oh3,u3,fx,fy,fz,du3_b2,im3,dtT,dt64,inv_dt64,
                    box,inv_boxT,LP,invLP,lcfg_cc,step,j3,unwrap,Val(SOL_F64),Val(UNWRAP),Val(TRACK))
                v24,th4=_cc_baoab_atom_step(r4T,oh4,u4,fx,fy,fz,du4_b2,im4,dtT,dt64,inv_dt64,
                    box,inv_boxT,LP,invLP,lcfg_cc,step,j4,unwrap,Val(SOL_F64),Val(UNWRAP),Val(TRACK))
                xc,xh1,xh2,xh3,xh4,ok_s=CC.shake_star4(-oh1,-oh2,-oh3,-oh4,tc,th1,th2,th3,th4,
                    wc,w1,w2,w3,w4,P(d1_sq[i]),P(d2_sq[i]),P(d3_sq[i]),P(d4_sq[i]),tol,maxiter)
                status[i]=ok_s ? Int32(0) : Int32(1)
                if !ok_s
                    _rw_latch!(state)
                else
                    rb,rp,bad=_cc_fused_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,ref0,pref0,posq_cfg,box,inv_boxT,LP,invLP,tb2,tp2,
                        ic,oc,xc,tc,v2c,inv_dtP,rb,rp,bad,Val(UNWRAP),Val(FIXED),Val(PACK_POSQ),Val(CHARGED))
                    rb,rp,bad=_cc_fused_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,ref0,pref0,posq_cfg,box,inv_boxT,LP,invLP,tb2,tp2,
                        j1,oc,xh1,th1,v21,inv_dtP,rb,rp,bad,Val(UNWRAP),Val(FIXED),Val(PACK_POSQ),Val(CHARGED))
                    rb,rp,bad=_cc_fused_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,ref0,pref0,posq_cfg,box,inv_boxT,LP,invLP,tb2,tp2,
                        j2,oc,xh2,th2,v22,inv_dtP,rb,rp,bad,Val(UNWRAP),Val(FIXED),Val(PACK_POSQ),Val(CHARGED))
                    rb,rp,bad=_cc_fused_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,ref0,pref0,posq_cfg,box,inv_boxT,LP,invLP,tb2,tp2,
                        j3,oc,xh3,th3,v23,inv_dtP,rb,rp,bad,Val(UNWRAP),Val(FIXED),Val(PACK_POSQ),Val(CHARGED))
                    rb,rp,bad=_cc_fused_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,ref0,pref0,posq_cfg,box,inv_boxT,LP,invLP,tb2,tp2,
                        j4,oc,xh4,th4,v24,inv_dtP,rb,rp,bad,Val(UNWRAP),Val(FIXED),Val(PACK_POSQ),Val(CHARGED))
                end
            end
        end
    end
    if FIXED
        if CUDA.vote_any_sync(0xffffffff,bad) && ((threadIdx().x-Int32(1)) & Int32(31))==Int32(0)
            infu=reinterpret(UInt32,Inf32)
            CUDA.atomic_max!(pointer(flags,1),infu)
            CUDA.atomic_max!(pointer(flags,2),infu)
        end
    else
        sh=CuStaticSharedArray(UInt32,2)
        ra=_rw_block_max(max(rb,rp),sh,1)
        rbb=_rw_block_max(rb,sh,2)
        if threadIdx().x==1
            ra!=UInt32(0) && CUDA.atomic_max!(pointer(flags,1),ra)
            rbb!=UInt32(0) && CUDA.atomic_max!(pointer(flags,2),rbb)
        end
    end
    return nothing
end

# ==============================================================================
# 1-atom-per-lane warp-cooperative Float32 star-cluster + free solute BAOAB kernel
# Replaces the 193-reg 1-thread-per-cluster kernel on Float32 runs:
#   - k=1: 2 lanes/star (16 stars/warp, 100% lane utilization)
#   - k=2: 3 lanes/star (10 stars/warp, lane < 30)
#   - k=3: 4 lanes/star ( 8 stars/warp, 100% lane utilization)
#   - free: 1 lane/atom (32 atoms/warp, 100% lane utilization)
# Each lane owns 1 atom (1 Philox call/thread instead of 4x sequential), ~56 regs, 0 B spills.
# ==============================================================================

@inline function _cc_warp_solve3(m1::Float32,m2::Float32,m3::Float32,rhs::Float32,
                                 L1::Int32,L2::Int32,L3::Int32,sub::Int32)
    a11=CUDA.shfl_sync(0xffffffff,m1,L1); a12=CUDA.shfl_sync(0xffffffff,m2,L1); a13=CUDA.shfl_sync(0xffffffff,m3,L1)
    a21=CUDA.shfl_sync(0xffffffff,m1,L2); a22=CUDA.shfl_sync(0xffffffff,m2,L2); a23=CUDA.shfl_sync(0xffffffff,m3,L2)
    a31=CUDA.shfl_sync(0xffffffff,m1,L3); a32=CUDA.shfl_sync(0xffffffff,m2,L3); a33=CUDA.shfl_sync(0xffffffff,m3,L3)
    r1=CUDA.shfl_sync(0xffffffff,rhs,L1); r2=CUDA.shfl_sync(0xffffffff,rhs,L2); r3=CUDA.shfl_sync(0xffffffff,rhs,L3)
    n_my=fma(m1,m1,fma(m2,m2,m3*m3))
    scale2=CUDA.shfl_sync(0xffffffff,n_my,L1)*CUDA.shfl_sync(0xffffffff,n_my,L2)*CUDA.shfl_sync(0xffffffff,n_my,L3)
    c23_1=fma(a22,a33,-(a32*a23))
    c23_2=fma(a32,a13,-(a12*a33))
    c23_3=fma(a12,a23,-(a22*a13))
    det=fma(a11,c23_1,fma(a21,c23_2,a31*c23_3))
    ok=CC._det_well_conditioned(det,scale2)
    invdet=ok ? inv(det) : 0.0f0
    num=if sub==Int32(1)
        fma(r1,c23_1,fma(r2,c23_2,r3*c23_3))
    elseif sub==Int32(2)
        c31_1=fma(a23,a31,-(a33*a21))
        c31_2=fma(a33,a11,-(a13*a31))
        c31_3=fma(a13,a21,-(a23*a11))
        fma(r1,c31_1,fma(r2,c31_2,r3*c31_3))
    elseif sub==Int32(3)
        c12_1=fma(a21,a32,-(a31*a22))
        c12_2=fma(a31,a12,-(a11*a32))
        c12_3=fma(a11,a22,-(a21*a12))
        fma(r1,c12_1,fma(r2,c12_2,r3*c12_3))
    else
        0.0f0
    end
    lam=num*invdet
    ok_all=ok & (CUDA.shfl_sync(0xffffffff,Int32(isfinite(lam)),L1)!=Int32(0)) &
                (CUDA.shfl_sync(0xffffffff,Int32(isfinite(lam)),L2)!=Int32(0)) &
                (CUDA.shfl_sync(0xffffffff,Int32(isfinite(lam)),L3)!=Int32(0))
    return (ok_all ? lam : 0.0f0),ok_all
end

@inline function _cc_warp_baoab_atom(rx_j::Float32,ry_j::Float32,rz_j::Float32,
                                     ohx::Float32,ohy::Float32,ohz::Float32,
                                     ux::Float32,uy::Float32,uz::Float32,
                                     fx_j::Float32,fy_j::Float32,fz_j::Float32,
                                     du_b2::Float32,ci::Float32,hT::Float32,inv_dt::Float32,
                                     Lx::Float32,Ly::Float32,Lz::Float32,iLx::Float32,iLy::Float32,iLz::Float32,
                                     gamma_c,noise_c,cT_c,rrT_c,dq,dU,tags,seed::UInt64,step::UInt64,
                                     j::Int32,valid::Bool,ok_r::Bool,unwrap,
                                     ::Val{UNWRAP},::Val{TRACK}) where {UNWRAP,TRACK}
    v1x=fma(ci,fx_j,ux); v1y=fma(ci,fy_j,uy); v1z=fma(ci,fz_j,uz)
    du_b1=TRACK ? fma(v1x,fx_j,fma(v1y,fy_j,v1z*fz_j)) : 0.0f0
    id=valid ? _noise_id(tags,j) : Int32(1)
    xi=philox_normals(Float32,Val(3),seed,step,id,UInt32(0))
    @inbounds begin
        s_j=valid ? noise_c[j] : 0.0f0
        c_j=valid ? cT_c[j] : 1.0f0
        rr_j=valid ? rrT_c[j] : 0.0f0
    end
    bt1=s_j*xi[1]; bt2=s_j*xi[2]; bt3=s_j*xi[3]
    v2x=fma(c_j,v1x,rr_j*bt1); v2y=fma(c_j,v1y,rr_j*bt2); v2z=fma(c_j,v1z,rr_j*bt3)
    if TRACK && valid && ok_r
        @inbounds begin
            dU[j]=(dU[j]+du_b2)+du_b1
            vb1=0.5f0*(v1x+v2x); vb2=0.5f0*(v1y+v2y); vb3=0.5f0*(v1z+v2z)
            vb2n=fma(vb1,vb1,fma(vb2,vb2,vb3*vb3))
            vbb=fma(vb1,bt1,fma(vb2,bt2,vb3*bt3))
            dq[j]+=fma(-gamma_c[j],vb2n,vbb*inv_dt)
        end
    end
    tx_abs=fma(hT,v2x,fma(hT,v1x,rx_j))
    ty_abs=fma(hT,v2y,fma(hT,v1y,ry_j))
    tz_abs=fma(hT,v2z,fma(hT,v1z,rz_j))
    if UNWRAP && valid && ok_r
        @inbounds begin
            unwrap[1][j]+=tx_abs-rx_j
            unwrap[2][j]+=ty_abs-ry_j
            unwrap[3][j]+=tz_abs-rz_j
        end
    end
    px0=_rw_wrap_box(tx_abs,Lx,iLx)
    py0=_rw_wrap_box(ty_abs,Ly,iLy)
    pz0=_rw_wrap_box(tz_abs,Lz,iLz)
    trx=ohx+CC._mic_inv(px0-rx_j,Lx,iLx)
    try_=ohy+CC._mic_inv(py0-ry_j,Ly,iLy)
    trz=ohz+CC._mic_inv(pz0-rz_j,Lz,iLz)
    return v2x,v2y,v2z,trx,try_,trz
end

@inline function _cc_warp_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,ref0,pref0,posq_cfg,
                                      Lx::Float32,Ly::Float32,Lz::Float32,iLx::Float32,iLy::Float32,iLz::Float32,
                                      tb2::Float32,tp2::Float32,j::Int32,
                                      ocx::Float32,ocy::Float32,ocz::Float32,
                                      xnx::Float32,xny::Float32,xnz::Float32,
                                      trx::Float32,try_::Float32,trz::Float32,
                                      v2x::Float32,v2y::Float32,v2z::Float32,inv_dt::Float32,
                                      rb::Float32,rp::Float32,bad::Bool,
                                      ::Val{UNWRAP},::Val{FIXED},::Val{PACK_POSQ},::Val{CHARGED}) where {UNWRAP,FIXED,PACK_POSQ,CHARGED}
    dx=xnx-trx; dy=xny-try_; dz=xnz-trz
    p1=CC._mic_inv(ocx+xnx,Lx,iLx)
    p2=CC._mic_inv(ocy+xny,Ly,iLy)
    p3=CC._mic_inv(ocz+xnz,Lz,iLz)
    @inbounds begin
        rx[j]=p1; ry[j]=p2; rz[j]=p3
        vx[j]=fma(dx,inv_dt,v2x); vy[j]=fma(dy,inv_dt,v2y); vz[j]=fma(dz,inv_dt,v2z)
        _rw_pack_posq!(posq_cfg,j,p1,p2,p3,Lx,Ly,Lz,iLx,iLy,iLz,Val(PACK_POSQ),Val(CHARGED))
        if UNWRAP
            unwrap[1][j]+=dx; unwrap[2][j]+=dy; unwrap[3][j]+=dz
        end
        if FIXED
            bad|=!(isfinite(p1) & isfinite(p2) & isfinite(p3))
        else
            rx0,ry0,rz0=ref0; px0,py0,pz0=pref0
            d1=ClusterPairs._mic(p1-rx0[j],Lx); d2=ClusterPairs._mic(p2-ry0[j],Ly); d3=ClusterPairs._mic(p3-rz0[j],Lz)
            rt=ClusterPairs._ratio(d1*d1+d2*d2+d3*d3,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
            d1=ClusterPairs._mic(p1-px0[j],Lx); d2=ClusterPairs._mic(p2-py0[j],Ly); d3=ClusterPairs._mic(p3-pz0[j],Lz)
            rp=max(rp,Float32(ClusterPairs._ratio(d1*d1+d2*d2+d3*d3,tp2)))
        end
    end
    return rb,rp,bad
end

function _cc_baoab_fused_step_warp_kernel!(state,topo,dsqs,invm,status,free_ids,free_imass,im_arr,scalar_im::Float32,
                                           r,v,f,unwrap,geom,ctrl,lcfg_cc,flags,ref0,pref0,posq_cfg,
                                           tb2::Float32,tp2::Float32,counts_w::NTuple{9,Int32},
                                           ::Val{PER_MASS},::Val{UNWRAP},::Val{FIXED},::Val{TRACK},
                                           ::Val{PACK_POSQ},::Val{CHARGED}) where {PER_MASS,UNWRAP,FIXED,TRACK,PACK_POSQ,CHARGED}
    c_idx=CUDA.Const(topo[1]); h1=CUDA.Const(topo[2]); h2=CUDA.Const(topo[3]); h3=CUDA.Const(topo[4])
    d1_sq=CUDA.Const(dsqs[1]); d2_sq=CUDA.Const(dsqs[2]); d3_sq=CUDA.Const(dsqs[3])
    inv_mc=CUDA.Const(invm[1]); inv_mh1=CUDA.Const(invm[2]); inv_mh2=CUDA.Const(invm[3]); inv_mh3=CUDA.Const(invm[4])
    rx,ry,rz=r; vx,vy,vz=v
    fx_c=CUDA.Const(f[1]); fy_c=CUDA.Const(f[2]); fz_c=CUDA.Const(f[3])
    free_ids_c=CUDA.Const(free_ids); free_im_c=CUDA.Const(free_imass); im_c=CUDA.Const(im_arr)
    tol,maxiter,dtT,_,_,inv_dt=ctrl
    gamma,noise,_,_,cT_arr,rrT_arr,dq,dU,tags,seed=lcfg_cc
    gamma_c=CUDA.Const(gamma); noise_c=CUDA.Const(noise); cT_c=CUDA.Const(cT_arr); rrT_c=CUDA.Const(rrT_arr)
    s1,n1,s2,n2,s3,n3,w1,w2,w3=counts_w
    sbox=CuStaticSharedArray(Float32,6)
    tid=threadIdx().x-Int32(1)
    _rw_load_sbox_f32!(sbox,geom,tid)
    @inbounds begin
        Lx=sbox[1]; Ly=sbox[2]; Lz=sbox[3]; iLx=sbox[4]; iLy=sbox[5]; iLz=sbox[6]
    end
    lane=tid & Int32(31)
    warp_global=((blockIdx().x-Int32(1))*blockDim().x+tid)>>Int32(5)
    hT=0.5f0*dtT
    step=@inbounds state[NL.DN_STEP]%UInt64
    rb=0.0f0; rp=0.0f0; bad=false

    if warp_global<w1
        # k=1 stars: 2 lanes/star, 16 stars/warp
        @inbounds begin
            g=lane>>Int32(1)
            sub=lane & Int32(1)
            L0=(g<<Int32(1))+Int32(1)
            L1=L0+Int32(1)
            idx=warp_global*Int32(16)+g
            valid=idx<n1
            i=valid ? (s1+idx) : Int32(1)
            j=Int32(1); w_my=1.0f0; dsq_my=0.01f0; im_my=scalar_im
            rx_j=0.0f0; ry_j=0.0f0; rz_j=0.0f0
            vx_j=0.0f0; vy_j=0.0f0; vz_j=0.0f0
            fx_j=0.0f0; fy_j=0.0f0; fz_j=0.0f0
            if valid
                j=sub==Int32(0) ? c_idx[i] : h1[i]
                w_my=sub==Int32(0) ? inv_mc[i] : inv_mh1[i]
                dsq_my=sub==Int32(1) ? d1_sq[i] : 0.01f0
                im_my=PER_MASS ? im_c[j] : scalar_im
                rx_j=rx[j]; ry_j=ry[j]; rz_j=rz[j]
                vx_j=vx[j]; vy_j=vy[j]; vz_j=vz[j]
                fx_j=fx_c[j]; fy_j=fy_c[j]; fz_j=fz_c[j]
            end
            ocx=CUDA.shfl_sync(0xffffffff,rx_j,L0); ocy=CUDA.shfl_sync(0xffffffff,ry_j,L0); ocz=CUDA.shfl_sync(0xffffffff,rz_j,L0)
            wc=CUDA.shfl_sync(0xffffffff,w_my,L0)
            ohx=sub==Int32(0) ? 0.0f0 : CC._mic_inv(rx_j-ocx,Lx,iLx)
            ohy=sub==Int32(0) ? 0.0f0 : CC._mic_inv(ry_j-ocy,Ly,iLy)
            ohz=sub==Int32(0) ? 0.0f0 : CC._mic_inv(rz_j-ocz,Lz,iLz)
            bx=-ohx; by=-ohy; bz=-ohz
            ci=hT*im_my
            ux0=fma(ci,fx_j,vx_j); uy0=fma(ci,fy_j,vy_j); uz0=fma(ci,fz_j,vz_j)
            du_b2=TRACK ? fma(ux0,fx_j,fma(uy0,fy_j,uz0*fz_j)) : 0.0f0
            # RATTLE k=1
            ucx=CUDA.shfl_sync(0xffffffff,ux0,L0); ucy=CUDA.shfl_sync(0xffffffff,uy0,L0); ucz=CUDA.shfl_sync(0xffffffff,uz0,L0)
            b2_my=fma(bx,bx,fma(by,by,bz*bz))
            denom=(wc+w_my)*b2_my
            ok1=isfinite(denom) & (denom>0.0f0)
            rhs1=-fma(bx,ucx-ux0,fma(by,ucy-uy0,bz*(ucz-uz0)))
            mu1=ok1 ? (rhs1/denom) : 0.0f0
            ok_r=CUDA.shfl_sync(0xffffffff,Int32(ok1 & isfinite(mu1)),L1)!=Int32(0)
            b1x=CUDA.shfl_sync(0xffffffff,bx,L1); b1y=CUDA.shfl_sync(0xffffffff,by,L1); b1z=CUDA.shfl_sync(0xffffffff,bz,L1)
            mu1_c=CUDA.shfl_sync(0xffffffff,mu1,L1)
            ux=sub==Int32(0) ? fma(wc*mu1_c,b1x,ux0) : fma(-(w_my*mu1),bx,ux0)
            uy=sub==Int32(0) ? fma(wc*mu1_c,b1y,uy0) : fma(-(w_my*mu1),by,uy0)
            uz=sub==Int32(0) ? fma(wc*mu1_c,b1z,uz0) : fma(-(w_my*mu1),bz,uz0)
            # BAOAB B1+O+A1+A2
            v2x,v2y,v2z,trx,try_,trz=_cc_warp_baoab_atom(rx_j,ry_j,rz_j,ohx,ohy,ohz,ux,uy,uz,fx_j,fy_j,fz_j,
                du_b2,ci,hT,inv_dt,Lx,Ly,Lz,iLx,iLy,iLz,gamma_c,noise_c,cT_c,rrT_c,dq,dU,tags,seed,step,j,valid,ok_r,unwrap,Val(UNWRAP),Val(TRACK))
            # Exact analytical SHAKE k=1 (0 iterations)
            tcx=CUDA.shfl_sync(0xffffffff,trx,L0); tcy=CUDA.shfl_sync(0xffffffff,try_,L0); tcz=CUDA.shfl_sync(0xffffffff,trz,L0)
            d0x=tcx-trx; d0y=tcy-try_; d0z=tcz-trz
            p_s=fma(d0x,bx,fma(d0y,by,d0z*bz))
            q_s=fma(d0x,d0x,fma(d0y,d0y,d0z*d0z))-dsq_my
            disc=fma(p_s,p_s,-(b2_my*q_s))
            ok_s1=isfinite(disc) & (disc>=0.0f0) & (p_s>0.0f0) & (b2_my>0.0f0)
            lam1=ok_s1 ? ((-q_s/(p_s+Base.sqrt_llvm(ok_s1 ? disc : 0.0f0)))/(wc+w_my)) : 0.0f0
            ok_s=CUDA.shfl_sync(0xffffffff,Int32(ok_s1 & isfinite(lam1)),L1)!=Int32(0)
            lam1_c=CUDA.shfl_sync(0xffffffff,lam1,L1)
            xnx=sub==Int32(0) ? fma(wc*lam1_c,b1x,trx) : fma(-(w_my*lam1),bx,trx)
            xny=sub==Int32(0) ? fma(wc*lam1_c,b1y,try_) : fma(-(w_my*lam1),by,try_)
            xnz=sub==Int32(0) ? fma(wc*lam1_c,b1z,trz) : fma(-(w_my*lam1),bz,trz)
            if valid
                ok=ok_r & ok_s
                if sub==Int32(0)
                    status[i]=ok ? Int32(0) : (ok_r ? Int32(1) : Int32(2))
                    ok || _rw_latch!(state)
                end
                if ok
                    rb,rp,bad=_cc_warp_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,ref0,pref0,posq_cfg,
                        Lx,Ly,Lz,iLx,iLy,iLz,tb2,tp2,j,ocx,ocy,ocz,xnx,xny,xnz,trx,try_,trz,v2x,v2y,v2z,inv_dt,
                        rb,rp,bad,Val(UNWRAP),Val(FIXED),Val(PACK_POSQ),Val(CHARGED))
                end
            end
        end
    elseif warp_global<w1+w2
        # k=2 stars: 3 lanes/star, 10 stars/warp (lane < 30)
        @inbounds begin
            active=lane<Int32(30)
            g=active ? ((lane*Int32(11))>>Int32(5)) : Int32(0)
            sub=active ? (lane-Int32(3)*g) : Int32(0)
            L0=active ? (Int32(3)*g+Int32(1)) : Int32(1)
            L1=L0+Int32(1); L2=L0+Int32(2)
            idx=(warp_global-w1)*Int32(10)+g
            valid=active & (idx<n2)
            i=valid ? (s2+idx) : Int32(1)
            j=Int32(1); w_my=1.0f0; dsq_my=0.01f0; im_my=scalar_im
            rx_j=0.0f0; ry_j=0.0f0; rz_j=0.0f0
            vx_j=0.0f0; vy_j=0.0f0; vz_j=0.0f0
            fx_j=0.0f0; fy_j=0.0f0; fz_j=0.0f0
            if valid
                j=sub==Int32(0) ? c_idx[i] : (sub==Int32(1) ? h1[i] : h2[i])
                w_my=sub==Int32(0) ? inv_mc[i] : (sub==Int32(1) ? inv_mh1[i] : inv_mh2[i])
                dsq_my=sub==Int32(1) ? d1_sq[i] : (sub==Int32(2) ? d2_sq[i] : 0.01f0)
                im_my=PER_MASS ? im_c[j] : scalar_im
                rx_j=rx[j]; ry_j=ry[j]; rz_j=rz[j]
                vx_j=vx[j]; vy_j=vy[j]; vz_j=vz[j]
                fx_j=fx_c[j]; fy_j=fy_c[j]; fz_j=fz_c[j]
            end
            ocx=CUDA.shfl_sync(0xffffffff,rx_j,L0); ocy=CUDA.shfl_sync(0xffffffff,ry_j,L0); ocz=CUDA.shfl_sync(0xffffffff,rz_j,L0)
            wc=CUDA.shfl_sync(0xffffffff,w_my,L0)
            ohx=sub==Int32(0) ? 0.0f0 : CC._mic_inv(rx_j-ocx,Lx,iLx)
            ohy=sub==Int32(0) ? 0.0f0 : CC._mic_inv(ry_j-ocy,Ly,iLy)
            ohz=sub==Int32(0) ? 0.0f0 : CC._mic_inv(rz_j-ocz,Lz,iLz)
            bx=-ohx; by=-ohy; bz=-ohz
            ci=hT*im_my
            ux0=fma(ci,fx_j,vx_j); uy0=fma(ci,fy_j,vy_j); uz0=fma(ci,fz_j,vz_j)
            du_b2=TRACK ? fma(ux0,fx_j,fma(uy0,fy_j,uz0*fz_j)) : 0.0f0
            # RATTLE k=2
            ucx=CUDA.shfl_sync(0xffffffff,ux0,L0); ucy=CUDA.shfl_sync(0xffffffff,uy0,L0); ucz=CUDA.shfl_sync(0xffffffff,uz0,L0)
            rhs_r=-fma(bx,ucx-ux0,fma(by,ucy-uy0,bz*(ucz-uz0)))
            b2_my=fma(bx,bx,fma(by,by,bz*bz))
            b1x=CUDA.shfl_sync(0xffffffff,bx,L1); b1y=CUDA.shfl_sync(0xffffffff,by,L1); b1z=CUDA.shfl_sync(0xffffffff,bz,L1)
            b2x=CUDA.shfl_sync(0xffffffff,bx,L2); b2y=CUDA.shfl_sync(0xffffffff,by,L2); b2z=CUDA.shfl_sync(0xffffffff,bz,L2)
            a11=(wc+CUDA.shfl_sync(0xffffffff,w_my,L1))*CUDA.shfl_sync(0xffffffff,b2_my,L1)
            a22=(wc+CUDA.shfl_sync(0xffffffff,w_my,L2))*CUDA.shfl_sync(0xffffffff,b2_my,L2)
            a12=wc*fma(b1x,b2x,fma(b1y,b2y,b1z*b2z))
            r1=CUDA.shfl_sync(0xffffffff,rhs_r,L1); r2=CUDA.shfl_sync(0xffffffff,rhs_r,L2)
            mu1,mu2,ok_r=CC._solve2(a11,a12,a12,a22,r1,r2)
            mu_my=sub==Int32(1) ? mu1 : mu2
            ux=sub==Int32(0) ? fma(wc,fma(mu2,b2x,mu1*b1x),ux0) : fma(-(w_my*mu_my),bx,ux0)
            uy=sub==Int32(0) ? fma(wc,fma(mu2,b2y,mu1*b1y),uy0) : fma(-(w_my*mu_my),by,uy0)
            uz=sub==Int32(0) ? fma(wc,fma(mu2,b2z,mu1*b1z),uz0) : fma(-(w_my*mu_my),bz,uz0)
            # BAOAB B1+O+A1+A2
            v2x,v2y,v2z,trx,try_,trz=_cc_warp_baoab_atom(rx_j,ry_j,rz_j,ohx,ohy,ohz,ux,uy,uz,fx_j,fy_j,fz_j,
                du_b2,ci,hT,inv_dt,Lx,Ly,Lz,iLx,iLy,iLz,gamma_c,noise_c,cT_c,rrT_c,dq,dU,tags,seed,step,j,valid,ok_r,unwrap,Val(UNWRAP),Val(TRACK))
            # Coupled 2x2 Newton-SHAKE (warp-converged loop)
            xnx=trx; xny=try_; xnz=trz
            done=!(valid & ok_r)
            ok_s=false
            tol_d=tol*dsq_my
            it=Int32(0)
            while it<=maxiter
                CUDA.vote_any_sync(0xffffffff,!done) || break
                xcx=CUDA.shfl_sync(0xffffffff,xnx,L0); xcy=CUDA.shfl_sync(0xffffffff,xny,L0); xcz=CUDA.shfl_sync(0xffffffff,xnz,L0)
                dm_x=xcx-xnx; dm_y=xcy-xny; dm_z=xcz-xnz
                r2_m=fma(dm_x,dm_x,fma(dm_y,dm_y,dm_z*dm_z))
                e_m=abs(r2_m-dsq_my)
                fin_all=(CUDA.shfl_sync(0xffffffff,Int32(isfinite(e_m)),L1) &
                         CUDA.shfl_sync(0xffffffff,Int32(isfinite(e_m)),L2))!=Int32(0)
                conv_all=(CUDA.shfl_sync(0xffffffff,Int32(e_m<=tol_d),L1) &
                          CUDA.shfl_sync(0xffffffff,Int32(e_m<=tol_d),L2))!=Int32(0)
                if !done
                    if !fin_all
                        done=true; ok_s=false
                    elseif conv_all
                        done=true; ok_s=true
                    elseif it==maxiter
                        done=true; ok_s=false
                    end
                end
                CUDA.vote_any_sync(0xffffffff,!done) || break
                rhs_m=0.5f0*(dsq_my-r2_m)
                b1x=CUDA.shfl_sync(0xffffffff,bx,L1); b1y=CUDA.shfl_sync(0xffffffff,by,L1); b1z=CUDA.shfl_sync(0xffffffff,bz,L1)
                b2x=CUDA.shfl_sync(0xffffffff,bx,L2); b2y=CUDA.shfl_sync(0xffffffff,by,L2); b2z=CUDA.shfl_sync(0xffffffff,bz,L2)
                rc1=(sub==Int32(1) ? (wc+w_my) : wc)*fma(dm_x,b1x,fma(dm_y,b1y,dm_z*b1z))
                rc2=(sub==Int32(2) ? (wc+w_my) : wc)*fma(dm_x,b2x,fma(dm_y,b2y,dm_z*b2z))
                m11=CUDA.shfl_sync(0xffffffff,rc1,L1); m12=CUDA.shfl_sync(0xffffffff,rc2,L1)
                m21=CUDA.shfl_sync(0xffffffff,rc1,L2); m22=CUDA.shfl_sync(0xffffffff,rc2,L2)
                rs1=CUDA.shfl_sync(0xffffffff,rhs_m,L1); rs2=CUDA.shfl_sync(0xffffffff,rhs_m,L2)
                lam1,lam2,ok2=CC._solve2(m11,m12,m21,m22,rs1,rs2)
                lam_my=sub==Int32(1) ? lam1 : lam2
                if !done
                    if !ok2
                        done=true; ok_s=false
                    elseif sub==Int32(0)
                        xnx=fma(wc,fma(lam2,b2x,lam1*b1x),xnx)
                        xny=fma(wc,fma(lam2,b2y,lam1*b1y),xny)
                        xnz=fma(wc,fma(lam2,b2z,lam1*b1z),xnz)
                    else
                        xnx=fma(-(w_my*lam_my),bx,xnx); xny=fma(-(w_my*lam_my),by,xny); xnz=fma(-(w_my*lam_my),bz,xnz)
                    end
                end
                it+=Int32(1)
            end
            if valid
                ok=ok_r & ok_s
                if sub==Int32(0)
                    status[i]=ok ? Int32(0) : (ok_r ? Int32(1) : Int32(2))
                    ok || _rw_latch!(state)
                end
                if ok
                    rb,rp,bad=_cc_warp_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,ref0,pref0,posq_cfg,
                        Lx,Ly,Lz,iLx,iLy,iLz,tb2,tp2,j,ocx,ocy,ocz,xnx,xny,xnz,trx,try_,trz,v2x,v2y,v2z,inv_dt,
                        rb,rp,bad,Val(UNWRAP),Val(FIXED),Val(PACK_POSQ),Val(CHARGED))
                end
            end
        end
    elseif warp_global<w1+w2+w3
        # k=3 stars: 4 lanes/star, 8 stars/warp
        @inbounds begin
            g=lane>>Int32(2)
            sub=lane & Int32(3)
            L0=(g<<Int32(2))+Int32(1)
            L1=L0+Int32(1); L2=L0+Int32(2); L3=L0+Int32(3)
            idx=(warp_global-w1-w2)*Int32(8)+g
            valid=idx<n3
            i=valid ? (s3+idx) : Int32(1)
            j=Int32(1); w_my=1.0f0; dsq_my=0.01f0; im_my=scalar_im
            rx_j=0.0f0; ry_j=0.0f0; rz_j=0.0f0
            vx_j=0.0f0; vy_j=0.0f0; vz_j=0.0f0
            fx_j=0.0f0; fy_j=0.0f0; fz_j=0.0f0
            if valid
                j=sub==Int32(0) ? c_idx[i] : (sub==Int32(1) ? h1[i] : (sub==Int32(2) ? h2[i] : h3[i]))
                w_my=sub==Int32(0) ? inv_mc[i] : (sub==Int32(1) ? inv_mh1[i] : (sub==Int32(2) ? inv_mh2[i] : inv_mh3[i]))
                dsq_my=sub==Int32(1) ? d1_sq[i] : (sub==Int32(2) ? d2_sq[i] : (sub==Int32(3) ? d3_sq[i] : 0.01f0))
                im_my=PER_MASS ? im_c[j] : scalar_im
                rx_j=rx[j]; ry_j=ry[j]; rz_j=rz[j]
                vx_j=vx[j]; vy_j=vy[j]; vz_j=vz[j]
                fx_j=fx_c[j]; fy_j=fy_c[j]; fz_j=fz_c[j]
            end
            ocx=CUDA.shfl_sync(0xffffffff,rx_j,L0); ocy=CUDA.shfl_sync(0xffffffff,ry_j,L0); ocz=CUDA.shfl_sync(0xffffffff,rz_j,L0)
            wc=CUDA.shfl_sync(0xffffffff,w_my,L0)
            ohx=sub==Int32(0) ? 0.0f0 : CC._mic_inv(rx_j-ocx,Lx,iLx)
            ohy=sub==Int32(0) ? 0.0f0 : CC._mic_inv(ry_j-ocy,Ly,iLy)
            ohz=sub==Int32(0) ? 0.0f0 : CC._mic_inv(rz_j-ocz,Lz,iLz)
            bx=-ohx; by=-ohy; bz=-ohz
            ci=hT*im_my
            ux0=fma(ci,fx_j,vx_j); uy0=fma(ci,fy_j,vy_j); uz0=fma(ci,fz_j,vz_j)
            du_b2=TRACK ? fma(ux0,fx_j,fma(uy0,fy_j,uz0*fz_j)) : 0.0f0
            # RATTLE k=3
            ucx=CUDA.shfl_sync(0xffffffff,ux0,L0); ucy=CUDA.shfl_sync(0xffffffff,uy0,L0); ucz=CUDA.shfl_sync(0xffffffff,uz0,L0)
            rhs_r=-fma(bx,ucx-ux0,fma(by,ucy-uy0,bz*(ucz-uz0)))
            b1x=CUDA.shfl_sync(0xffffffff,bx,L1); b1y=CUDA.shfl_sync(0xffffffff,by,L1); b1z=CUDA.shfl_sync(0xffffffff,bz,L1)
            b2x=CUDA.shfl_sync(0xffffffff,bx,L2); b2y=CUDA.shfl_sync(0xffffffff,by,L2); b2z=CUDA.shfl_sync(0xffffffff,bz,L2)
            b3x=CUDA.shfl_sync(0xffffffff,bx,L3); b3y=CUDA.shfl_sync(0xffffffff,by,L3); b3z=CUDA.shfl_sync(0xffffffff,bz,L3)
            mr1=(sub==Int32(1) ? (wc+w_my) : wc)*fma(bx,b1x,fma(by,b1y,bz*b1z))
            mr2=(sub==Int32(2) ? (wc+w_my) : wc)*fma(bx,b2x,fma(by,b2y,bz*b2z))
            mr3=(sub==Int32(3) ? (wc+w_my) : wc)*fma(bx,b3x,fma(by,b3y,bz*b3z))
            mu_my,ok_r=_cc_warp_solve3(mr1,mr2,mr3,rhs_r,L1,L2,L3,sub)
            mu1_c=CUDA.shfl_sync(0xffffffff,mu_my,L1)
            mu2_c=CUDA.shfl_sync(0xffffffff,mu_my,L2)
            mu3_c=CUDA.shfl_sync(0xffffffff,mu_my,L3)
            ux=sub==Int32(0) ? fma(wc,fma(mu3_c,b3x,fma(mu2_c,b2x,mu1_c*b1x)),ux0) : fma(-(w_my*mu_my),bx,ux0)
            uy=sub==Int32(0) ? fma(wc,fma(mu3_c,b3y,fma(mu2_c,b2y,mu1_c*b1y)),uy0) : fma(-(w_my*mu_my),by,uy0)
            uz=sub==Int32(0) ? fma(wc,fma(mu3_c,b3z,fma(mu2_c,b2z,mu1_c*b1z)),uz0) : fma(-(w_my*mu_my),bz,uz0)
            # BAOAB B1+O+A1+A2
            v2x,v2y,v2z,trx,try_,trz=_cc_warp_baoab_atom(rx_j,ry_j,rz_j,ohx,ohy,ohz,ux,uy,uz,fx_j,fy_j,fz_j,
                du_b2,ci,hT,inv_dt,Lx,Ly,Lz,iLx,iLy,iLz,gamma_c,noise_c,cT_c,rrT_c,dq,dU,tags,seed,step,j,valid,ok_r,unwrap,Val(UNWRAP),Val(TRACK))
            # Coupled 3x3 Newton-SHAKE (warp-converged loop)
            xnx=trx; xny=try_; xnz=trz
            done=!(valid & ok_r)
            ok_s=false
            tol_d=tol*dsq_my
            it=Int32(0)
            while it<=maxiter
                CUDA.vote_any_sync(0xffffffff,!done) || break
                xcx=CUDA.shfl_sync(0xffffffff,xnx,L0); xcy=CUDA.shfl_sync(0xffffffff,xny,L0); xcz=CUDA.shfl_sync(0xffffffff,xnz,L0)
                dm_x=xcx-xnx; dm_y=xcy-xny; dm_z=xcz-xnz
                r2_m=fma(dm_x,dm_x,fma(dm_y,dm_y,dm_z*dm_z))
                e_m=abs(r2_m-dsq_my)
                fin_all=(CUDA.shfl_sync(0xffffffff,Int32(isfinite(e_m)),L1) &
                         CUDA.shfl_sync(0xffffffff,Int32(isfinite(e_m)),L2) &
                         CUDA.shfl_sync(0xffffffff,Int32(isfinite(e_m)),L3))!=Int32(0)
                conv_all=(CUDA.shfl_sync(0xffffffff,Int32(e_m<=tol_d),L1) &
                          CUDA.shfl_sync(0xffffffff,Int32(e_m<=tol_d),L2) &
                          CUDA.shfl_sync(0xffffffff,Int32(e_m<=tol_d),L3))!=Int32(0)
                if !done
                    if !fin_all
                        done=true; ok_s=false
                    elseif conv_all
                        done=true; ok_s=true
                    elseif it==maxiter
                        done=true; ok_s=false
                    end
                end
                CUDA.vote_any_sync(0xffffffff,!done) || break
                rhs_m=0.5f0*(dsq_my-r2_m)
                b1x=CUDA.shfl_sync(0xffffffff,bx,L1); b1y=CUDA.shfl_sync(0xffffffff,by,L1); b1z=CUDA.shfl_sync(0xffffffff,bz,L1)
                b2x=CUDA.shfl_sync(0xffffffff,bx,L2); b2y=CUDA.shfl_sync(0xffffffff,by,L2); b2z=CUDA.shfl_sync(0xffffffff,bz,L2)
                b3x=CUDA.shfl_sync(0xffffffff,bx,L3); b3y=CUDA.shfl_sync(0xffffffff,by,L3); b3z=CUDA.shfl_sync(0xffffffff,bz,L3)
                ms1=(sub==Int32(1) ? (wc+w_my) : wc)*fma(dm_x,b1x,fma(dm_y,b1y,dm_z*b1z))
                ms2=(sub==Int32(2) ? (wc+w_my) : wc)*fma(dm_x,b2x,fma(dm_y,b2y,dm_z*b2z))
                ms3=(sub==Int32(3) ? (wc+w_my) : wc)*fma(dm_x,b3x,fma(dm_y,b3y,dm_z*b3z))
                lam_my,ok3=_cc_warp_solve3(ms1,ms2,ms3,rhs_m,L1,L2,L3,sub)
                l1_c=CUDA.shfl_sync(0xffffffff,lam_my,L1)
                l2_c=CUDA.shfl_sync(0xffffffff,lam_my,L2)
                l3_c=CUDA.shfl_sync(0xffffffff,lam_my,L3)
                if !done
                    if !ok3
                        done=true; ok_s=false
                    elseif sub==Int32(0)
                        xnx=fma(wc,fma(l3_c,b3x,fma(l2_c,b2x,l1_c*b1x)),xnx)
                        xny=fma(wc,fma(l3_c,b3y,fma(l2_c,b2y,l1_c*b1y)),xny)
                        xnz=fma(wc,fma(l3_c,b3z,fma(l2_c,b2z,l1_c*b1z)),xnz)
                    else
                        xnx=fma(-(w_my*lam_my),bx,xnx); xny=fma(-(w_my*lam_my),by,xny); xnz=fma(-(w_my*lam_my),bz,xnz)
                    end
                end
                it+=Int32(1)
            end
            if valid
                ok=ok_r & ok_s
                if sub==Int32(0)
                    status[i]=ok ? Int32(0) : (ok_r ? Int32(1) : Int32(2))
                    ok || _rw_latch!(state)
                end
                if ok
                    rb,rp,bad=_cc_warp_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,ref0,pref0,posq_cfg,
                        Lx,Ly,Lz,iLx,iLy,iLz,tb2,tp2,j,ocx,ocy,ocz,xnx,xny,xnz,trx,try_,trz,v2x,v2y,v2z,inv_dt,
                        rb,rp,bad,Val(UNWRAP),Val(FIXED),Val(PACK_POSQ),Val(CHARGED))
                end
            end
        end
    else
        # Free solute atoms: 32 atoms/warp
        idx=(warp_global-w1-w2-w3)*Int32(32)+lane+Int32(1)
        if idx<=length(free_ids_c)%Int32
            @inbounds begin
                j=free_ids_c[idx]
                imj=free_im_c[idx]
                ci=hT*imj
                rx_j=rx[j]; ry_j=ry[j]; rz_j=rz[j]
                fx_j=fx_c[j]; fy_j=fy_c[j]; fz_j=fz_c[j]
                ux=fma(ci,fx_j,vx[j]); uy=fma(ci,fy_j,vy[j]); uz=fma(ci,fz_j,vz[j])
                du_b2=TRACK ? fma(ux,fx_j,fma(uy,fy_j,uz*fz_j)) : 0.0f0
                v1x=fma(ci,fx_j,ux); v1y=fma(ci,fy_j,uy); v1z=fma(ci,fz_j,uz)
                du_b1=TRACK ? fma(v1x,fx_j,fma(v1y,fy_j,v1z*fz_j)) : 0.0f0
                xi=philox_normals(Float32,Val(3),seed,step,_noise_id(tags,j),UInt32(0))
                s_j=noise_c[j]; c_j=cT_c[j]; rr_j=rrT_c[j]
                bt1=s_j*xi[1]; bt2=s_j*xi[2]; bt3=s_j*xi[3]
                v2x=fma(c_j,v1x,rr_j*bt1); v2y=fma(c_j,v1y,rr_j*bt2); v2z=fma(c_j,v1z,rr_j*bt3)
                if TRACK
                    dU[j]=(dU[j]+du_b2)+du_b1
                    vb1=0.5f0*(v1x+v2x); vb2=0.5f0*(v1y+v2y); vb3=0.5f0*(v1z+v2z)
                    vb2n=fma(vb1,vb1,fma(vb2,vb2,vb3*vb3))
                    vbb=fma(vb1,bt1,fma(vb2,bt2,vb3*bt3))
                    dq[j]+=fma(-gamma_c[j],vb2n,vbb*inv_dt)
                end
                tx_abs=fma(hT,v2x,fma(hT,v1x,rx_j))
                ty_abs=fma(hT,v2y,fma(hT,v1y,ry_j))
                tz_abs=fma(hT,v2z,fma(hT,v1z,rz_j))
                p1=_rw_wrap_box(tx_abs,Lx,iLx)
                p2=_rw_wrap_box(ty_abs,Ly,iLy)
                p3=_rw_wrap_box(tz_abs,Lz,iLz)
                rx[j]=p1; ry[j]=p2; rz[j]=p3
                vx[j]=v2x; vy[j]=v2y; vz[j]=v2z
                _rw_pack_posq!(posq_cfg,j,p1,p2,p3,Lx,Ly,Lz,iLx,iLy,iLz,Val(PACK_POSQ),Val(CHARGED))
                if UNWRAP
                    unwrap[1][j]+=tx_abs-rx_j; unwrap[2][j]+=ty_abs-ry_j; unwrap[3][j]+=tz_abs-rz_j
                end
                if FIXED
                    bad=!(isfinite(p1) & isfinite(p2) & isfinite(p3))
                else
                    rx0,ry0,rz0=ref0; px0,py0,pz0=pref0
                    d1=ClusterPairs._mic(p1-rx0[j],Lx); d2=ClusterPairs._mic(p2-ry0[j],Ly); d3=ClusterPairs._mic(p3-rz0[j],Lz)
                    rt=ClusterPairs._ratio(d1*d1+d2*d2+d3*d3,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                    d1=ClusterPairs._mic(p1-px0[j],Lx); d2=ClusterPairs._mic(p2-py0[j],Ly); d3=ClusterPairs._mic(p3-pz0[j],Lz)
                    rp=max(rp,Float32(ClusterPairs._ratio(d1*d1+d2*d2+d3*d3,tp2)))
                end
            end
        end
    end

    if FIXED
        if CUDA.vote_any_sync(0xffffffff,bad) && lane==Int32(0)
            infu=reinterpret(UInt32,Inf32)
            CUDA.atomic_max!(pointer(flags,1),infu)
            CUDA.atomic_max!(pointer(flags,2),infu)
        end
    else
        sh=CuStaticSharedArray(UInt32,2)
        ra=_rw_block_max(max(rb,rp),sh,1)
        rbb=_rw_block_max(rb,sh,2)
        if threadIdx().x==1
            ra!=UInt32(0) && CUDA.atomic_max!(pointer(flags,1),ra)
            rbb!=UInt32(0) && CUDA.atomic_max!(pointer(flags,2),rbb)
        end
    end
    return nothing
end

function _can_fuse_posq(run,b)
    FUSED_POSQ[] || return false
    b===nothing && return false
    eng=b.eng
    eng isa ClusterPairs.CellMatrixEngine && return false
    ClusterPairs._use_f32_shift_active(eng) || return false
    rw_fast_path(run) || return false
    return _rw_use_df64(eltype(run.r[1]),_rw_feature(run).ws)
end

function _get_cc_free_solute(rw::RigidWaterFeature,cc::ConstraintClustersFeature)
    ws=cc.ws
    cache=ws.free_cache
    if cache!==nothing && cache[1]===rw.solute_ids
        return cache[2],cache[3]
    end
    sids_h=Array(rw.solute_ids)
    sim_h=Array(rw.solute_imass)
    in_cc=falses(ws.nparticles)
    for st in ws.host_stars
        in_cc[Int(st.c)]=true
        for m in 1:Int(st.k)
            in_cc[Int(st.h[m])]=true
        end
    end
    for g in ws.host_general
        for a in g.atoms
            in_cc[Int(a)]=true
        end
    end
    f_ids=Int32[]
    f_im=eltype(sim_h)[]
    @inbounds for i in eachindex(sids_h)
        a=sids_h[i]
        if !in_cc[Int(a)]
            push!(f_ids,a)
            push!(f_im,sim_h[i])
        end
    end
    free_ids=CuArray(f_ids)
    free_im=CuArray(f_im)
    ws.free_cache=(rw.solute_ids,free_ids,free_im)
    return free_ids,free_im
end

function _baoab_interstep_fusable(run)
    RW_INTERSTEP_FUSE[] || return false
    run.cluster===nothing && return false
    rw_fast_path(run) || return false
    th=run.thermostat
    (th isa LangevinData && th.scheme==LANGEVIN_BAOAB) || return false
    any(needs_neighbors,run.features) && return false
    cc=_cc_feature(run)
    if cc!==nothing
        (RW_CC_PARALLEL[] && cc.ws.general.n==0) || return false
    end
    return true
end

@inline function _rw_list_args(::Type{T},eng::ClusterPairs.ClusterPairEngine) where {T}
    L=eng.list
    return L.flags,(L.rx0,L.ry0,L.rz0),(L.px0,L.py0,L.pz0),T(eng.skin/2)^2,T(eng.prune_buffer/2)^2,L.nstlist>0
end
@inline function _rw_list_args(::Type{T},cm::ClusterPairs.CellMatrixEngine) where {T}
    r=(cm.ref_x,cm.ref_y,cm.ref_z)
    return cm.rw_flags,r,r,zero(T),zero(T),true
end

"""W1 (+ the CSVR bath update unless `bath=false`): the whole drift phase of a fast-path step."""
function enqueue_rw_drift!(run;launch::Bool=true,bath::Bool=true,solute::Bool=true,pack_posq::Bool=false)
    T=eltype(run.r[1]); ws=run.neighbors; rw=_rw_feature(run); w=rw.ws
    sol=solute && !isempty(rw.solute_ids)
    nw=length(w.atoms); nsol=length(rw.solute_ids)
    ntotal=sol ? nw+nsol : nw
    eng=run.cluster.eng; th=run.thermostat
    lflags,lref0,lpref0,tb2,tp2,lfixed=_rw_list_args(T,eng)
    u=_rw_unwrap(run)
    un=u===nothing ? run.r : u
    use_df64=_rw_use_df64(T,w)
    f64=Val(RWC.effective_settle_mode(T)===:f64); unif=Val(_rw_uniform(w))
    dtT=T(run.dt); dt64=Float64(dtT); inv_dt64=inv(dt64)
    if use_df64
        sc_df=RWC.make_settle_df64(w.settle)
        dfcfg=(sc_df,RWC.FloatFloat(dt64),RWC.FloatFloat(0.5*dt64),RWC.FloatFloat(inv_dt64),dtT,Float32(inv_dt64))
        fast_f32=RW_WARP_F32[]
        posq_cfg,charged=_rw_posq_cfg(run,pack_posq)
        mr,thr,bl=_rw_df64_launch_cfg(nw,nsol,sol,fast_f32)
        if th isa LangevinData
            wdf=_make_water_baoab_df64(th.wconsts)
            lcfg=(th.gamma,th.noise,th.c64,th.rr64,th.cT,th.rrT,wdf,th.dq,th.dU,th.tags,th.seed)
            args=(ws.state,w.atoms,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,un,ws.geom,
                  dfcfg,lcfg,lflags,lref0,lpref0,posq_cfg,Float32(tb2),Float32(tp2),
                  Val(u!==nothing),Val(lfixed),Val(sol),Val(th.track_thermo),Val(wdf.uniform),
                  Val(fast_f32),Val(pack_posq),Val(charged))
            k=mr>0 ? (@cuda launch=false maxregs=mr NL._device_if_valid!(ws.state,_rw_baoab_drift_df64_kernel!,args...)) :
                     (@cuda launch=false NL._device_if_valid!(ws.state,_rw_baoab_drift_df64_kernel!,args...))
            launch && k(ws.state,_rw_baoab_drift_df64_kernel!,args...;threads=thr,blocks=bl)
            return nothing
        end
        csvr=th isa CSVRData
        csvr && nbaths(th)!=1 && error("Rigid-water fast path: one CSVR bath")
        bid,kacc,nacc=csvr ? (th.bath_id,th.kacc,th.nacc) : (w.status,lflags,w.status)
        args=(ws.state,w.atoms,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,un,ws.geom,
              dfcfg,(bid,kacc,nacc),lflags,lref0,lpref0,posq_cfg,
              Float32(tb2),Float32(tp2),Val(csvr),Val(u!==nothing),Val(lfixed),Val(sol),
              Val(fast_f32),Val(pack_posq),Val(charged))
        k=mr>0 ? (@cuda launch=false maxregs=mr NL._device_if_valid!(ws.state,_rw_drift_df64_kernel!,args...)) :
                 (@cuda launch=false NL._device_if_valid!(ws.state,_rw_drift_df64_kernel!,args...))
        launch && k(ws.state,_rw_drift_df64_kernel!,args...;threads=thr,blocks=bl)
        if csvr && bath
            a2=_rw_bath_args(run)
            k2=@cuda launch=false NL._device_if_valid!(ws.state,_csvr_bath_kernel!,a2...)
            launch && k2(ws.state,_csvr_bath_kernel!,a2...;threads=32,blocks=1)
        end
        return nothing
    end
    wcfg=(w.lengths2,w.lengths2_f64,w.settle,w.tolerance,w.maxiter,dtT,dt64,inv_dt64)
    if th isa LangevinData
        lcfg=(th.gamma,th.noise,th.c64,th.rr64,th.cT,th.rrT,th.wconsts,th.dq,th.dU,th.tags,th.seed)
        args=(ws.state,w.atoms,w.inverse_masses,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,un,ws.geom,
              wcfg,lcfg,lflags,lref0,lpref0,tb2,tp2,
              Val(u!==nothing),Val(lfixed),f64,Val(sol),unif,Val(th.track_thermo))
        k=@cuda launch=false NL._device_if_valid!(ws.state,_rw_baoab_drift_kernel!,args...)
        launch && k(ws.state,_rw_baoab_drift_kernel!,args...;threads=128,blocks=cld(ntotal,128))
        return nothing
    end
    csvr=th isa CSVRData
    csvr && nbaths(th)!=1 && error("Rigid-water fast path: one CSVR bath")
    bid,kacc,nacc=csvr ? (th.bath_id,th.kacc,th.nacc) : (w.status,lflags,w.status)
    args=(ws.state,w.atoms,w.inverse_masses,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,un,ws.geom,
          wcfg,(bid,kacc,nacc),lflags,lref0,
          lpref0,tb2,tp2,Val(csvr),Val(u!==nothing),
          Val(lfixed),f64,Val(sol),unif)
    k=@cuda launch=false NL._device_if_valid!(ws.state,_rw_drift_kernel!,args...)
    launch && k(ws.state,_rw_drift_kernel!,args...;threads=128,blocks=cld(ntotal,128))
    if csvr && bath
        a2=_rw_bath_args(run)
        k2=@cuda launch=false NL._device_if_valid!(ws.state,_csvr_bath_kernel!,a2...)
        launch && k2(ws.state,_csvr_bath_kernel!,a2...;threads=32,blocks=1)
    end
    return nothing
end

function enqueue_rw_solute_drift!(run;launch::Bool=true)
    rw=_rw_feature(run); nsol=length(rw.solute_ids)
    nsol==0 && return nothing
    T=eltype(run.r[1]); ws=run.neighbors; eng=run.cluster.eng; th=run.thermostat
    lflags,lref0,lpref0,tb2,tp2,lfixed=_rw_list_args(T,eng)
    u=_rw_unwrap(run); un=u===nothing ? run.r : u
    dtT=T(run.dt); dt64=Float64(dtT); inv_dt64=inv(dt64)
    if th isa LangevinData
        lcfg=(th.gamma,th.noise,th.c64,th.rr64,th.cT,th.rrT,th.wconsts,th.dq,th.dU,th.tags,th.seed)
        f64=Val(RWC.effective_settle_mode(T)===:f64)
        args=(ws.state,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,un,ws.geom,dtT,dt64,inv_dt64,
              lcfg,lflags,lref0,lpref0,tb2,tp2,
              Val(u!==nothing),Val(lfixed),f64,Val(th.track_thermo))
        k=@cuda launch=false NL._device_if_valid!(ws.state,_rw_baoab_solute_drift_kernel!,args...)
        launch && k(ws.state,_rw_baoab_solute_drift_kernel!,args...;threads=128,blocks=cld(nsol,128))
    else
        args=(ws.state,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,un,ws.geom,dtT,
              lflags,lref0,lpref0,tb2,tp2,
              Val(u!==nothing),Val(lfixed))
        k=@cuda launch=false NL._device_if_valid!(ws.state,_rw_solute_drift_kernel!,args...)
        launch && k(ws.state,_rw_solute_drift_kernel!,args...;threads=128,blocks=cld(nsol,128))
    end
    return nothing
end

_rw_bath_args(run)=(th=run.thermostat; (th.kacc,th.nacc,th.target,th.tau,th.kinetic,th.exchange,th.scale,th.dof,
    run.neighbors.state,th.seed,Float64(run.dt),3.0,th.cdof,th.interval))

"""The CSVR bath update of a fast-path step as its own graph branch (`RW_BATH_SIDE`): it only
produces the scale the final kick applies, so it runs beside the list decision, mesh and pair
force. Guarded by `_device_if_valid!` so a capacity overflow in a multi-step batch never runs
subsequent steps' bath updates with zeroed `kacc`/`nacc` and corrupts `scale[1]`."""
function enqueue_rw_bath!(run;launch::Bool=true)
    ws=run.neighbors
    a2=_rw_bath_args(run)
    k2=@cuda launch=false NL._device_if_valid!(ws.state,_csvr_bath_kernel!,a2...)
    launch && k2(ws.state,_csvr_bath_kernel!,a2...;threads=32,blocks=1)
    return nothing
end

"""W2 (+ the CSVR report): the final kick of a fast-path step."""
function enqueue_rw_kick!(run;launch::Bool=true,advance::Bool=false,solute::Bool=true,write_ekin::Bool=_RW_WRITE_EKIN[])
    T=eltype(run.r[1]); ws=run.neighbors; rw=_rw_feature(run); w=rw.ws
    sol=solute && !isempty(rw.solute_ids)
    nw=length(w.atoms); nsol=length(rw.solute_ids)
    ntotal=sol ? nw+nsol : nw
    th=run.thermostat; use_df64=_rw_use_df64(T,w)
    f64=Val(RWC.effective_settle_mode(T)===:f64); unif=Val(_rw_uniform(w))
    if use_df64
        sc_df=RWC.make_settle_df64(w.settle)
        dtT=T(run.dt); h_df=RWC.FloatFloat(0.5*Float64(dtT))
        _,thr,bl=_rw_df64_launch_cfg(nw,nsol,sol,true)
        if th isa LangevinData
            args=(ws.state,w.atoms,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,ws.geom,
                  sc_df,h_df,dtT,th.dU,th.Ekin,Val(sol),Val(write_ekin),Val(th.track_thermo))
            wk=advance ? NL._device_if_valid_advance! : NL._device_if_valid!
            k=@cuda launch=false wk(ws.state,_rw_baoab_kick_df64_kernel!,args...)
            launch && k(ws.state,_rw_baoab_kick_df64_kernel!,args...;threads=thr,blocks=bl)
            return advance
        end
        csvr=th isa CSVRData
        sc,ek,kf,nf=csvr ? (th.scale,th.Ekin,th.kfull,th.nfull) : (run.r[1],run.r[1],run.r[1],w.status)
        args=(ws.state,w.atoms,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,ws.geom,
              sc_df,h_df,dtT,(sc,ek,kf,nf),Val(csvr),Val(sol))
        wk=(advance && !csvr) ? NL._device_if_valid_advance! : NL._device_if_valid!
        k=@cuda launch=false wk(ws.state,_rw_kick_df64_kernel!,args...)
        launch && k(ws.state,_rw_kick_df64_kernel!,args...;threads=thr,blocks=bl)
        if csvr
            a2=(th.kfull,th.nfull,th.kinetic)
            wr=advance ? NL._device_if_valid_advance! : NL._device_if_valid!
            k2=@cuda launch=false wr(ws.state,_csvr_report_kernel!,a2...)
            launch && k2(ws.state,_csvr_report_kernel!,a2...;threads=32,blocks=1)
        end
        return advance
    end
    if th isa LangevinData
        args=(ws.state,w.atoms,w.inverse_masses,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,ws.geom,
              w.settle,T(run.dt),th.dU,th.Ekin,f64,Val(sol),unif,Val(write_ekin),Val(th.track_thermo))
        wk=advance ? NL._device_if_valid_advance! : NL._device_if_valid!
        k=@cuda launch=false wk(ws.state,_rw_baoab_kick_kernel!,args...)
        launch && k(ws.state,_rw_baoab_kick_kernel!,args...;threads=128,blocks=cld(ntotal,128))
        return advance
    end
    csvr=th isa CSVRData
    sc,ek,kf,nf=csvr ? (th.scale,th.Ekin,th.kfull,th.nfull) : (run.r[1],run.r[1],run.r[1],w.status)
    args=(ws.state,w.atoms,w.inverse_masses,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,ws.geom,
          w.settle,T(run.dt),(sc,ek,kf,nf),Val(csvr),f64,Val(sol),unif)
    wk=(advance && !csvr) ? NL._device_if_valid_advance! : NL._device_if_valid!
    k=@cuda launch=false wk(ws.state,_rw_kick_kernel!,args...)
    launch && k(ws.state,_rw_kick_kernel!,args...;threads=128,blocks=cld(ntotal,128))
    if csvr
        a2=(th.kfull,th.nfull,th.kinetic)
        wr=advance ? NL._device_if_valid_advance! : NL._device_if_valid!
        k2=@cuda launch=false wr(ws.state,_csvr_report_kernel!,a2...)
        launch && k2(ws.state,_csvr_report_kernel!,a2...;threads=32,blocks=1)
    end
    return advance
end

function enqueue_rw_solute_kick!(run;launch::Bool=true,write_ekin::Bool=_RW_WRITE_EKIN[])
    rw=_rw_feature(run); nsol=length(rw.solute_ids)
    nsol==0 && return nothing
    T=eltype(run.r[1]); ws=run.neighbors; th=run.thermostat
    if th isa LangevinData
        f64=Val(RWC.effective_settle_mode(T)===:f64)
        args=(rw.solute_ids,rw.solute_imass,run.v,run.f,T(run.dt),th.dU,th.Ekin,f64,Val(write_ekin),Val(th.track_thermo))
        k=@cuda launch=false NL._device_if_valid!(ws.state,_rw_baoab_solute_kick_kernel!,args...)
        launch && k(ws.state,_rw_baoab_solute_kick_kernel!,args...;threads=128,blocks=cld(nsol,128))
    else
        args=(rw.solute_ids,rw.solute_imass,run.v,run.f,T(run.dt))
        k=@cuda launch=false NL._device_if_valid!(ws.state,_rw_solute_kick_kernel!,args...)
        launch && k(ws.state,_rw_solute_kick_kernel!,args...;threads=128,blocks=cld(nsol,128))
    end
    return nothing
end

"""Inter-step fused BAOAB water (+ optional free solute) kernel: executes `kick(t-1) + drift(t)`
in a single kernel launch (`DN_STEP` must already be advanced to `t`)."""
function enqueue_rw_baoab_fused_step!(run;launch::Bool=true,solute::Bool=true,pack_posq::Bool=false)
    T=eltype(run.r[1]); ws=run.neighbors; rw=_rw_feature(run); w=rw.ws
    sol=solute && !isempty(rw.solute_ids)
    nw=length(w.atoms); nsol=length(rw.solute_ids)
    ntotal=sol ? nw+nsol : nw
    eng=run.cluster.eng; th=run.thermostat
    lflags,lref0,lpref0,tb2,tp2,lfixed=_rw_list_args(T,eng)
    u=_rw_unwrap(run)
    un=u===nothing ? run.r : u
    dtT=T(run.dt); dt64=Float64(dtT); inv_dt64=inv(dt64)
    if _rw_use_df64(T,w)
        sc_df=RWC.make_settle_df64(w.settle)
        dfcfg=(sc_df,RWC.FloatFloat(dt64),RWC.FloatFloat(0.5*dt64),RWC.FloatFloat(inv_dt64),dtT,Float32(inv_dt64))
        wdf=_make_water_baoab_df64(th.wconsts)
        lcfg=(th.gamma,th.noise,th.c64,th.rr64,th.cT,th.rrT,wdf,th.dq,th.dU,th.tags,th.seed)
        fast_f32=RW_WARP_F32[]
        posq_cfg,charged=_rw_posq_cfg(run,pack_posq)
        mr,thr,bl=_rw_df64_launch_cfg(nw,nsol,sol,fast_f32)
        args=(ws.state,w.atoms,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,un,ws.geom,
              dfcfg,lcfg,lflags,lref0,lpref0,posq_cfg,Float32(tb2),Float32(tp2),
              Val(u!==nothing),Val(lfixed),Val(sol),Val(th.track_thermo),Val(wdf.uniform),
              Val(fast_f32),Val(pack_posq),Val(charged))
        k=mr>0 ? (@cuda launch=false maxregs=mr NL._device_if_valid!(ws.state,_rw_baoab_fused_step_df64_kernel!,args...)) :
                 (@cuda launch=false NL._device_if_valid!(ws.state,_rw_baoab_fused_step_df64_kernel!,args...))
        launch && k(ws.state,_rw_baoab_fused_step_df64_kernel!,args...;threads=thr,blocks=bl)
        return nothing
    end
    f64=Val(RWC.effective_settle_mode(T)===:f64); unif=Val(_rw_uniform(w))
    wcfg=(w.lengths2,w.lengths2_f64,w.settle,w.tolerance,w.maxiter,dtT,dt64,inv_dt64)
    lcfg=(th.gamma,th.noise,th.c64,th.rr64,th.cT,th.rrT,th.wconsts,th.dq,th.dU,th.tags,th.seed)
    args=(ws.state,w.atoms,w.inverse_masses,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,un,ws.geom,
          wcfg,lcfg,lflags,lref0,lpref0,tb2,tp2,
          Val(u!==nothing),Val(lfixed),f64,Val(sol),unif,Val(th.track_thermo))
    k=@cuda launch=false NL._device_if_valid!(ws.state,_rw_baoab_fused_step_kernel!,args...)
    launch && k(ws.state,_rw_baoab_fused_step_kernel!,args...;threads=128,blocks=cld(ntotal,128))
    return nothing
end

"""Inter-step fused solute + star ConstraintClusters BAOAB kernel: fuses
`solute_kick + rattle_star + solute_drift + shake_star` into one kernel launch (plus an optional
k=4 launch only when k=4 star clusters exist)."""
function enqueue_cc_baoab_fused_step!(run,cc::ConstraintClustersFeature;launch::Bool=true,pack_posq::Bool=false)
    rw=_rw_feature(run); cws=cc.ws; s=cws.stars
    free_ids,free_imass=_get_cc_free_solute(rw,cc)
    n123=s.k_offsets[4]-1
    s4,n4=CC.star_range(s,4)
    nfree=length(free_ids)
    (n123==0 && nfree==0 && n4==0) && return nothing
    T=eltype(run.r[1]); ws=run.neighbors; eng=run.cluster.eng; th=run.thermostat
    lflags,lref0,lpref0,tb2,tp2,lfixed=_rw_list_args(T,eng)
    u=_rw_unwrap(run); un=u===nothing ? run.r : u
    dtT=T(run.dt); dt64=Float64(dtT); inv_dt64=inv(dt64)
    use_f64=CC.CONSTRAINT_F64[] || T===Float64
    sol_f64=(RWC.effective_settle_mode(T)===:f64)
    P=use_f64 ? Float64 : T
    tolP=P===Float32 ? max(Float32(cws.tolerance),8.0f0*eps(Float32)) : P(cws.tolerance)
    ctrl=(tolP,cws.maxiter,dtT,dt64,inv_dt64,P(inv_dt64))
    dsqs=use_f64 ? CC.star_dsq(s) : CC.star_dsq32(s)
    invm=use_f64 ? CC.star_invm(s) : CC.star_invm32(s)
    mi=findfirst(f->f isa MassFeature,run.features)
    per_mass=mi!==nothing
    im_arr=per_mass ? run.features[mi].im : run.r[1]
    scalar_im=inv(T(run.mass))
    lcfg_cc=(th.gamma,th.noise,th.c64,th.rr64,th.cT,th.rrT,th.dq,th.dU,th.tags,th.seed)
    topo=CC.star_topo(s)
    posq_cfg,charged=_rw_posq_cfg(run,pack_posq)
    unw=Val(u!==nothing); fix=Val(lfixed); f64v=Val(use_f64); sf64v=Val(sol_f64); pmv=Val(per_mass); trk=Val(th.track_thermo)
    pqv=Val(pack_posq); chv=Val(charged)
    if n123>0 || nfree>0
        if CC_WARP_FUSE[] && T===Float32 && !use_f64 && !sol_f64
            s1,n1=CC.star_range(s,1); s2,n2=CC.star_range(s,2); s3,n3=CC.star_range(s,3)
            w1=cld(n1,16); w2=cld(n2,10); w3=cld(n3,8); wfree=cld(nfree,32)
            counts_w=(Int32(s1),Int32(n1),Int32(s2),Int32(n2),Int32(s3),Int32(n3),Int32(w1),Int32(w2),Int32(w3))
            thr,bl=_cc_warp_launch_cfg(w1+w2+w3+wfree)
            args=(ws.state,topo,dsqs,invm,cws.status,free_ids,free_imass,im_arr,scalar_im,
                  run.r,run.v,run.f,un,ws.geom,ctrl,lcfg_cc,lflags,
                  lref0,lpref0,posq_cfg,Float32(tb2),Float32(tp2),counts_w,
                  pmv,unw,fix,trk,pqv,chv)
            k=@cuda launch=false NL._device_if_valid!(ws.state,_cc_baoab_fused_step_warp_kernel!,args...)
            launch && k(ws.state,_cc_baoab_fused_step_warp_kernel!,args...;threads=thr,blocks=bl)
        else
            pad123=cld(n123,32)*32
            ntot=pad123+nfree
            args=(ws.state,topo,dsqs,invm,cws.status,free_ids,free_imass,im_arr,scalar_im,
                  run.r,run.v,run.f,un,ws.geom,ctrl,lcfg_cc,lflags,
                  lref0,lpref0,posq_cfg,tb2,tp2,Int32(n123),Int32(pad123),
                  f64v,sf64v,pmv,unw,fix,trk,pqv,chv)
            k=@cuda launch=false NL._device_if_valid!(ws.state,_cc_baoab_fused_step_kernel!,args...)
            launch && k(ws.state,_cc_baoab_fused_step_kernel!,args...;threads=CC.STAR_THREADS,blocks=cld(ntot,CC.STAR_THREADS))
        end
    end
    if n4>0
        args4=(ws.state,topo,dsqs,invm,cws.status,im_arr,scalar_im,
               run.r,run.v,run.f,un,ws.geom,ctrl,lcfg_cc,lflags,
               lref0,lpref0,posq_cfg,tb2,tp2,Int32(s4),Int32(n4),
               f64v,sf64v,pmv,unw,fix,trk,pqv,chv)
        k4=@cuda launch=false NL._device_if_valid!(ws.state,_cc_baoab_fused_star4_kernel!,args4...)
        launch && k4(ws.state,_cc_baoab_fused_star4_kernel!,args4...;threads=CC.STAR_THREADS,blocks=cld(n4,CC.STAR_THREADS))
    end
    return nothing
end

function _compile_batch_fused!(run)
    _baoab_interstep_fusable(run) || return nothing
    cc=_cc_feature(run)
    fp=_can_fuse_posq(run,run.cluster)
    if cc!==nothing
        enqueue_rw_baoab_fused_step!(run;launch=false,solute=false,pack_posq=false)
        enqueue_cc_baoab_fused_step!(run,cc;launch=false,pack_posq=false)
        if fp
            enqueue_rw_baoab_fused_step!(run;launch=false,solute=false,pack_posq=true)
            enqueue_cc_baoab_fused_step!(run,cc;launch=false,pack_posq=true)
        end
    else
        enqueue_rw_baoab_fused_step!(run;launch=false,solute=true,pack_posq=false)
        fp && enqueue_rw_baoab_fused_step!(run;launch=false,solute=true,pack_posq=true)
    end
    return nothing
end
