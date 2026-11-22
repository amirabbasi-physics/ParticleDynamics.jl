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

@inline function _rw_baoab_cr(g::Float64,imk::Float64,dt64::Float64)
    gdt=g*dt64
    c=exp(-gdt*imk)
    rr=sqrt((1.0-c*c)*imk/(2.0*gdt))
    return c,rr
end

@inline function _rw_baoab_atom_cr(oldk::RWC.SVector{3,Float64},v0k::RWC.SVector{3,Float64},
                                   f0k::RWC.SVector{3,Float64},imk::Float64,g::Float64,s::Float64,
                                   c::Float64,rr::Float64,h64::Float64,inv_dt64::Float64,
                                   seed::UInt64,step::UInt64,id::Integer,::Type{T}) where {T}
    v1=v0k+(h64*imk)*f0k
    xmid=oldk+h64*v1
    xi=philox_normals(T,Val(3),seed,step,id,UInt32(0))
    b1=T(s)*xi[1]; b2=T(s)*xi[2]; b3=T(s)*xi[3]
    beta=RWC.SVector{3,Float64}(Float64(b1),Float64(b2),Float64(b3))
    v2=c*v1+rr*beta
    trial=xmid+h64*v2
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
                                  seed::UInt64,step::UInt64,id::Integer) where {T}
    v1=v0k+(hT*imk)*f0k
    du=RWC._dot3(v1,f0k)
    xmid=oldk+hT*v1
    xi=philox_normals(T,Val(3),seed,step,id,UInt32(0))
    beta=RWC.SVector{3,T}(s*xi[1],s*xi[2],s*xi[3])
    v2=c*v1+rr*beta
    vbar=T(0.5)*(v1+v2)
    dq=-g*RWC._dot3(vbar,vbar)+RWC._dot3(vbar,beta)*inv_dtT
    trial=xmid+hT*v2
    return v2,trial,du,dq
end

@inline function _rw_wrap_box(p::T,L::T,invL::T) where {T}
    return _wrap(p-L*round(p*invL),L)
end

function _rw_drift_kernel!(state,atoms,weights,status,solute_ids,solute_imass,r,v,f,unwrap,geom,wcfg,thermo,flags,
                           ref0,pref0,tb2::T,tp2::T,
                           ::Val{CSVR},::Val{UNWRAP},::Val{FIXED},::Val{F64},::Val{SOLUTE},::Val{UNIFORM}) where {T,CSVR,UNWRAP,FIXED,F64,SOLUTE,UNIFORM}
    rx,ry,rz=r; vx,vy,vz=v; fx,fy,fz=f; bath_id,kacc,nacc=thermo
    lengths2,lengths2_f64,sc,tol,maxiter,dt,dt64,inv_dt64=wcfg
    rx0,ry0,rz0=ref0; px0,py0,pz0=pref0
    box=Definitions.box_lengths(geom,Val(3))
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
                            hm=sc.uniform_mass ? (k==1 ? sc.half_mA : sc.half_mB) : (0.5/im64[k])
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
                            hm=sc.uniform_mass ? (k==1 ? T(sc.half_mA) : T(sc.half_mB)) : (T(0.5)/im[k])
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
                ek=Float64(T(0.5)/imj*(vhx*vhx+vhy*vhy+vhz*vhz))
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
                                 flags,ref0,pref0,tb2::T,tp2::T,::Val{UNWRAP},::Val{FIXED},::Val{F64},::Val{SOLUTE},::Val{UNIFORM}) where {T,UNWRAP,FIXED,F64,SOLUTE,UNIFORM}
    rx,ry,rz=r; vx,vy,vz=v; fx,fy,fz=f
    lengths2,lengths2_f64,sc,tol,maxiter,dt,dt64,inv_dt64=wcfg
    gamma,noise,c64_arr,rr64_arr,cT_arr,rrT_arr,wc,dq,dU,tags,seed=lcfg
    rx0,ry0,rz0=ref0; px0,py0,pz0=pref0
    box=Definitions.box_lengths(geom,Val(3))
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
            step=UInt64(state[NL.DN_STEP])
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
                    g1,s1,c1,rr1,h64,inv_dt64,seed,step,_noise_id(tags,j1),T)
                v2_2,tr2,du2,dq2=_rw_baoab_atom_cr(old64[2],RWC._sv64(v0[2]),RWC._sv64(f0[2]),im64[2],
                    g2,s2,c2,rr2,h64,inv_dt64,seed,step,_noise_id(tags,j2),T)
                v2_3,tr3,du3,dq3=_rw_baoab_atom_cr(old64[3],RWC._sv64(v0[3]),RWC._sv64(f0[3]),im64[3],
                    g3,s3,c3,rr3,h64,inv_dt64,seed,step,_noise_id(tags,j3),T)
                dU[j1]+=du1; dU[j2]+=du2; dU[j3]+=du3
                dq[j1]+=dq1; dq[j2]+=dq2; dq[j3]+=dq3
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
                    g1,s1,c1,rr1,hT,inv_dtT,seed,step,_noise_id(tags,j1))
                v2_2,tr2,du2,dq2=_rw_baoab_atom_T(oldT[2],v0[2],f0[2],im[2],
                    g2,s2,c2,rr2,hT,inv_dtT,seed,step,_noise_id(tags,j2))
                v2_3,tr3,du3,dq3=_rw_baoab_atom_T(oldT[3],v0[3],f0[3],im[3],
                    g3,s3,c3,rr3,hT,inv_dtT,seed,step,_noise_id(tags,j3))
                dU[j1]+=du1; dU[j2]+=du2; dU[j3]+=du3
                dq[j1]+=dq1; dq[j2]+=dq2; dq[j3]+=dq3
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
            step=UInt64(state[NL.DN_STEP])
            if F64
                box64=RWC._t3_64(box); inv_box64=(sinv[1],sinv[2],sinv[3])
                imj=Float64(solute_imass[idx])
                h64=0.5*dt64
                old64=RWC.SVector{3,Float64}(Float64(rx[j]),Float64(ry[j]),Float64(rz[j]))
                v0_64=RWC.SVector{3,Float64}(Float64(vx[j]),Float64(vy[j]),Float64(vz[j]))
                f0_64=RWC.SVector{3,Float64}(Float64(fx[j]),Float64(fy[j]),Float64(fz[j]))
                v2,trial,du_j,dq_j=_rw_baoab_atom_cr(old64,v0_64,f0_64,imj,
                    Float64(gamma[j]),Float64(noise[j]),c64_arr[j],rr64_arr[j],h64,inv_dt64,seed,step,_noise_id(tags,j),T)
                dU[j]+=du_j; dq[j]+=dq_j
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
                    gamma[j],noise[j],cT_arr[j],rrT_arr[j],hT,inv_dtT,seed,step,_noise_id(tags,j))
                dU[j]+=du_j; dq[j]+=dq_j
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
    box=Definitions.box_lengths(geom,Val(3))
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
                                        lcfg,flags,ref0,pref0,tb2::T,tp2::T,::Val{UNWRAP},::Val{FIXED},::Val{F64}) where {T,UNWRAP,FIXED,F64}
    rx,ry,rz=r; vx,vy,vz=v; fx,fy,fz=f
    gamma,noise,c64_arr,rr64_arr,cT_arr,rrT_arr,_,dq,dU,tags,seed=lcfg
    rx0,ry0,rz0=ref0; px0,py0,pz0=pref0
    box=Definitions.box_lengths(geom,Val(3))
    inv_box=(inv(box[1]),inv(box[2]),inv(box[3]))
    idx=(blockIdx().x-1)*blockDim().x+threadIdx().x
    rb=0.0f0; rp=0.0f0
    if idx<=length(solute_ids)
        @inbounds begin
            j=solute_ids[idx]
            step=UInt64(state[NL.DN_STEP])
            if F64
                imj=Float64(solute_imass[idx])
                h64=0.5*dt64
                old64=RWC.SVector{3,Float64}(Float64(rx[j]),Float64(ry[j]),Float64(rz[j]))
                v0_64=RWC.SVector{3,Float64}(Float64(vx[j]),Float64(vy[j]),Float64(vz[j]))
                f0_64=RWC.SVector{3,Float64}(Float64(fx[j]),Float64(fy[j]),Float64(fz[j]))
                v2,trial,du_j,dq_j=_rw_baoab_atom_cr(old64,v0_64,f0_64,imj,
                    Float64(gamma[j]),Float64(noise[j]),c64_arr[j],rr64_arr[j],h64,inv_dt64,seed,step,_noise_id(tags,j),T)
                dU[j]+=du_j; dq[j]+=dq_j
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
                    gamma[j],noise[j],cT_arr[j],rrT_arr[j],hT,inv_dtT,seed,step,_noise_id(tags,j))
                dU[j]+=du_j; dq[j]+=dq_j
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
    box=Definitions.box_lengths(geom,Val(3))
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
                        hm=sc.uniform_mass ? (k==1 ? sc.half_mA : sc.half_mB) : (0.5/im64[k])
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
                        hm=sc.uniform_mass ? (k==1 ? T(sc.half_mA) : T(sc.half_mB)) : (T(0.5)/im[k])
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
                e=T(0.5)/imj*(ux*ux+uy*uy+uz*uz)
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
                                ::Val{F64},::Val{SOLUTE},::Val{UNIFORM},::Val{WRITE_EKIN}) where {T,F64,SOLUTE,UNIFORM,WRITE_EKIN}
    rx,ry,rz=r; vx,vy,vz=v; fx,fy,fz=f
    box=Definitions.box_lengths(geom,Val(3))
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
                    fk=f0[k]
                    dU[j]+=muladd(u1,fk[1],muladd(u2,fk[2],u3*fk[3]))
                    if WRITE_EKIN
                        hm=sc.uniform_mass ? (k==1 ? T(sc.half_mA) : T(sc.half_mB)) : (T(0.5)/im[k])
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
                    dU[j]+=RWC._dot3(u[k],f0[k])
                    if WRITE_EKIN
                        hm=sc.uniform_mass ? (k==1 ? T(sc.half_mA) : T(sc.half_mB)) : (T(0.5)/im[k])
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
                dU[j]+=muladd(u1,fxj,muladd(u2,fyj,u3*fzj))
                if WRITE_EKIN
                    Ekin[j]=T(0.5/imj)*muladd(u1,u1,muladd(u2,u2,u3*u3))
                end
            else
                imj=solute_imass[idx]
                ci=(dt*T(0.5))*imj
                fxj=fx[j]; fyj=fy[j]; fzj=fz[j]
                ux=muladd(ci,fxj,vx[j]); uy=muladd(ci,fyj,vy[j]); uz=muladd(ci,fzj,vz[j])
                vx[j]=ux; vy[j]=uy; vz[j]=uz
                dU[j]+=muladd(ux,fxj,muladd(uy,fyj,uz*fzj))
                if WRITE_EKIN
                    Ekin[j]=(T(0.5)/imj)*muladd(ux,ux,muladd(uy,uy,uz*uz))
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
                                       ::Val{F64},::Val{WRITE_EKIN}) where {T,F64,WRITE_EKIN}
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
            dU[j]+=muladd(u1,fxj,muladd(u2,fyj,u3*fzj))
            if WRITE_EKIN
                Ekin[j]=T(0.5/imj)*muladd(u1,u1,muladd(u2,u2,u3*u3))
            end
        else
            imj=solute_imass[idx]
            ci=(dt*T(0.5))*imj
            ux=muladd(ci,fxj,vx[j]); uy=muladd(ci,fyj,vy[j]); uz=muladd(ci,fzj,vz[j])
            vx[j]=ux; vy[j]=uy; vz[j]=uz
            dU[j]+=muladd(ux,fxj,muladd(uy,fyj,uz*fzj))
            if WRITE_EKIN
                Ekin[j]=(T(0.5)/imj)*muladd(ux,ux,muladd(uy,uy,uz*uz))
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

"""W1 (+ the CSVR bath update unless `bath=false`): the whole drift phase of a fast-path step."""
function enqueue_rw_drift!(run;launch::Bool=true,bath::Bool=true,solute::Bool=true)
    T=eltype(run.r[1]); ws=run.neighbors; rw=_rw_feature(run); w=rw.ws
    sol=solute && !isempty(rw.solute_ids)
    ntotal=sol ? length(w.atoms)+length(rw.solute_ids) : length(w.atoms)
    eng=run.cluster.eng; L=eng.list; th=run.thermostat
    u=_rw_unwrap(run)
    un=u===nothing ? run.r : u
    f64=Val(RWC.SETTLE_F64[]); unif=Val(_rw_uniform(w))
    dtT=T(run.dt); dt64=Float64(dtT); inv_dt64=inv(dt64)
    wcfg=(w.lengths2,w.lengths2_f64,w.settle,w.tolerance,w.maxiter,dtT,dt64,inv_dt64)
    if th isa LangevinData
        lcfg=(th.gamma,th.noise,th.c64,th.rr64,th.cT,th.rrT,th.wconsts,th.dq,th.dU,th.tags,th.seed)
        args=(ws.state,w.atoms,w.inverse_masses,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,un,ws.geom,
              wcfg,lcfg,L.flags,(L.rx0,L.ry0,L.rz0),(L.px0,L.py0,L.pz0),T(eng.skin/2)^2,T(eng.prune_buffer/2)^2,
              Val(u!==nothing),Val(L.nstlist>0),f64,Val(sol),unif)
        k=@cuda launch=false NL._device_if_valid!(ws.state,_rw_baoab_drift_kernel!,args...)
        launch && k(ws.state,_rw_baoab_drift_kernel!,args...;threads=128,blocks=cld(ntotal,128))
        return nothing
    end
    csvr=th isa CSVRData
    csvr && nbaths(th)!=1 && error("Rigid-water fast path: one CSVR bath")
    bid,kacc,nacc=csvr ? (th.bath_id,th.kacc,th.nacc) : (w.status,L.flags,w.status)
    args=(ws.state,w.atoms,w.inverse_masses,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,un,ws.geom,
          wcfg,(bid,kacc,nacc),L.flags,(L.rx0,L.ry0,L.rz0),
          (L.px0,L.py0,L.pz0),T(eng.skin/2)^2,T(eng.prune_buffer/2)^2,Val(csvr),Val(u!==nothing),
          Val(L.nstlist>0),f64,Val(sol),unif)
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
    T=eltype(run.r[1]); ws=run.neighbors; eng=run.cluster.eng; L=eng.list; th=run.thermostat
    u=_rw_unwrap(run); un=u===nothing ? run.r : u
    dtT=T(run.dt); dt64=Float64(dtT); inv_dt64=inv(dt64)
    if th isa LangevinData
        lcfg=(th.gamma,th.noise,th.c64,th.rr64,th.cT,th.rrT,th.wconsts,th.dq,th.dU,th.tags,th.seed)
        args=(ws.state,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,un,ws.geom,dtT,dt64,inv_dt64,
              lcfg,L.flags,(L.rx0,L.ry0,L.rz0),(L.px0,L.py0,L.pz0),T(eng.skin/2)^2,T(eng.prune_buffer/2)^2,
              Val(u!==nothing),Val(L.nstlist>0),Val(RWC.SETTLE_F64[]))
        k=@cuda launch=false NL._device_if_valid!(ws.state,_rw_baoab_solute_drift_kernel!,args...)
        launch && k(ws.state,_rw_baoab_solute_drift_kernel!,args...;threads=128,blocks=cld(nsol,128))
    else
        args=(ws.state,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,un,ws.geom,dtT,
              L.flags,(L.rx0,L.ry0,L.rz0),(L.px0,L.py0,L.pz0),T(eng.skin/2)^2,T(eng.prune_buffer/2)^2,
              Val(u!==nothing),Val(L.nstlist>0))
        k=@cuda launch=false NL._device_if_valid!(ws.state,_rw_solute_drift_kernel!,args...)
        launch && k(ws.state,_rw_solute_drift_kernel!,args...;threads=128,blocks=cld(nsol,128))
    end
    return nothing
end

_rw_bath_args(run)=(th=run.thermostat; (th.kacc,th.nacc,th.target,th.tau,th.kinetic,th.exchange,th.scale,th.dof,
    run.neighbors.state,th.seed,Float64(run.dt),3.0,th.cdof,th.interval))

"""The CSVR bath update of a fast-path step as its own graph branch (`RW_BATH_SIDE`): it only
produces the scale the final kick applies, so it runs beside the list decision, mesh and pair
force. Unguarded: it runs exactly once per step even when a list build fails in the same step
(the recovery graph resumes after the drift and does not repeat it)."""
function enqueue_rw_bath!(run;launch::Bool=true)
    a2=_rw_bath_args(run)
    k2=@cuda launch=false _csvr_bath_kernel!(a2...)
    launch && k2(a2...;threads=32,blocks=1)
    return nothing
end

"""W2 (+ the CSVR report): the final kick of a fast-path step."""
function enqueue_rw_kick!(run;launch::Bool=true,advance::Bool=false,solute::Bool=true,write_ekin::Bool=_RW_WRITE_EKIN[])
    T=eltype(run.r[1]); ws=run.neighbors; rw=_rw_feature(run); w=rw.ws
    sol=solute && !isempty(rw.solute_ids)
    ntotal=sol ? length(w.atoms)+length(rw.solute_ids) : length(w.atoms)
    th=run.thermostat; f64=Val(RWC.SETTLE_F64[]); unif=Val(_rw_uniform(w))
    if th isa LangevinData
        args=(ws.state,w.atoms,w.inverse_masses,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,ws.geom,
              w.settle,T(run.dt),th.dU,th.Ekin,f64,Val(sol),unif,Val(write_ekin))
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
        args=(rw.solute_ids,rw.solute_imass,run.v,run.f,T(run.dt),th.dU,th.Ekin,Val(RWC.SETTLE_F64[]),Val(write_ekin))
        k=@cuda launch=false NL._device_if_valid!(ws.state,_rw_baoab_solute_kick_kernel!,args...)
        launch && k(ws.state,_rw_baoab_solute_kick_kernel!,args...;threads=128,blocks=cld(nsol,128))
    else
        args=(rw.solute_ids,rw.solute_imass,run.v,run.f,T(run.dt))
        k=@cuda launch=false NL._device_if_valid!(ws.state,_rw_solute_kick_kernel!,args...)
        launch && k(ws.state,_rw_solute_kick_kernel!,args...;threads=128,blocks=cld(nsol,128))
    end
    return nothing
end
