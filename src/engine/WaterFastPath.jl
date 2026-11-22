# Included in ParticleDynamics.DeviceEngine. Fused integration kernels for cluster-backend
# runs with rigid three-site waters (pure water or mixed solute + rigid water), with
# per-particle masses, bonded terms, optional constraint clusters (under NVE or BAOAB),
# and unwrapped coordinates as the only other features, under NVE, single-bath CSVR
# (all particles in bath 1, without constraint clusters), or BAOAB (LangevinMiddle).
# One thread per rigid water plus one thread per non-water solute atom (zero solute threads
# / dead-code-eliminated branch for pure water).
#   W1 `_rw_drift_kernel!` — kick v(t)+h/2m·f(t), drift, SETTLE/SHAKE against the entry
#      positions (r(t); no saved reference) for waters and free kick-drift for solute atoms,
#      velocity correction, unwrapped coordinates, the CSVR half-step kinetic energy, and
#      the cluster-list displacement ratios (build/prune triggers, as `_displacement_kernel!`).
#   W1-BAOAB `_rw_baoab_drift_kernel!` — constrained LangevinMiddle (Zhang, Liu & Tuckerman
#      2019): B1(dt/2) · A1(dt/2) · O(dt, Philox) · A2(dt/2) · SETTLE(r(t), r_trial) for
#      waters (and free BAOAB for solute atoms) · unwrapped coordinates · cluster displacement
#      ratios.
#   W2 `_rw_kick_kernel!` / `_rw_baoab_kick_kernel!` — final half-kick + RATTLE (waters) +
#      Ekin (and CSVR full-step kinetic energy per bath, or BAOAB power dU).
# Same arithmetic as the generic path (`constrain_water_f64`/`shake_water`, `rattle_water`,
# the CSVR bath kernel, and `Langevin.jl` Philox BAOAB); reductions are warp shuffles plus
# one atomic per warp and block.

const RW_FAST_FEATURES=(UnwrapFeature,MassFeature,BondFeature,BondedTermsFeature,RigidWaterFeature,ConstraintClustersFeature)
"""Use the fast path when it applies (diagnostics: `RW_FAST[] = false` for the generic path)."""
const RW_FAST=Ref(true)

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
    du=RWC._dot3(v1,f0k)
    xmid=oldk+h64*v1
    xi=philox_normals(T,Val(3),seed,step,id,UInt32(0))
    beta=RWC.SVector{3,Float64}(Float64(T(s)*xi[1]),Float64(T(s)*xi[2]),Float64(T(s)*xi[3]))
    v2=c*v1+rr*beta
    vbar=0.5*(v1+v2)
    dq=-g*RWC._dot3(vbar,vbar)+RWC._dot3(vbar,beta)*inv_dt64
    trial=xmid+h64*v2
    return v2,trial,du,dq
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

function _rw_drift_kernel!(state,atoms,weights,status,solute_ids,solute_imass,r,v,f,unwrap,geom,wcfg,thermo,flags,
                           ref0,pref0,tb2::T,tp2::T,
                           ::Val{CSVR},::Val{UNWRAP},::Val{FIXED},::Val{F64},::Val{SOLUTE}) where {T,CSVR,UNWRAP,FIXED,F64,SOLUTE}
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
                x64,ok,_=RWC.constrain_water_f64(old64,trial64,im64,lengths2_f64,sc,Float64(tol),maxiter)
                status[w]=ok ? Int32(0) : Int32(1)
                if !ok
                    _rw_latch!(state)
                else
                    for k in 1:3
                        j=ids[k]
                        vk64=vh64[k]+(x64[k]-trial64[k])*inv_dt64
                        p64=RWC._image_inv(origin64+x64[k],box64,inv_box64)
                        p1=_wrap(T(p64[1]),box[1]); p2=_wrap(T(p64[2]),box[2]); p3=_wrap(T(p64[3]),box[3])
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
                x,ok,_=RWC.constrain_water_native(old,trial,im,lengths2,sc,tol,maxiter)
                status[w]=ok ? Int32(0) : Int32(1)
                if !ok
                    _rw_latch!(state)
                else
                    Base.Cartesian.@nexprs 3 k -> begin
                        j=ids[k]
                        vk=vh[k]+(x[k]-trial[k])*inv_dt
                        p0=RWC._image_inv(origin+x[k],box,inv_box)
                        p1=_wrap(p0[1],box[1]); p2=_wrap(p0[2],box[2]); p3=_wrap(p0[3],box[3])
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
                        if FIXED   # fixed list intervals: the decision reads only non-finite motion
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
            box=Definitions.box_lengths(geom,Val(3))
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
        # one bath for every particle of the fast path (checked on the host)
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
                                 flags,ref0,pref0,tb2::T,tp2::T,::Val{UNWRAP},::Val{FIXED},::Val{F64},::Val{SOLUTE}) where {T,UNWRAP,FIXED,F64,SOLUTE}
    rx,ry,rz=r; vx,vy,vz=v; fx,fy,fz=f
    lengths2,lengths2_f64,sc,tol,maxiter,dt,dt64,inv_dt64=wcfg
    gamma,noise,dq,dU,tags,seed=lcfg
    rx0,ry0,rz0=ref0; px0,py0,pz0=pref0
    box=Definitions.box_lengths(geom,Val(3))
    sinv=CuStaticSharedArray(Float64,3)
    tid=threadIdx().x
    @inbounds if blockDim().x>=3
        tid==Int32(1) && (sinv[1]=inv(Float64(box[1])))
        tid==Int32(2) && (sinv[2]=inv(Float64(box[2])))
        tid==Int32(3) && (sinv[3]=inv(Float64(box[3])))
    elseif tid==Int32(1)
        sinv[1]=inv(Float64(box[1])); sinv[2]=inv(Float64(box[2])); sinv[3]=inv(Float64(box[3]))
    end
    sync_threads()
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
                g1=Float64(gamma[j1]); g2=Float64(gamma[j2]); g3=Float64(gamma[j3])
                c1,rr1=_rw_baoab_cr(g1,im64[1],dt64)
                c2,rr2=_rw_baoab_cr(g2,im64[2],dt64)
                c3,rr3=(g3==g2 && im64[3]==im64[2]) ? (c2,rr2) : _rw_baoab_cr(g3,im64[3],dt64)
                v2_1,tr1,du1,dq1=_rw_baoab_atom_cr(old64[1],RWC._sv64(v0[1]),RWC._sv64(f0[1]),im64[1],
                    g1,Float64(noise[j1]),c1,rr1,h64,inv_dt64,seed,step,_noise_id(tags,j1),T)
                v2_2,tr2,du2,dq2=_rw_baoab_atom_cr(old64[2],RWC._sv64(v0[2]),RWC._sv64(f0[2]),im64[2],
                    g2,Float64(noise[j2]),c2,rr2,h64,inv_dt64,seed,step,_noise_id(tags,j2),T)
                v2_3,tr3,du3,dq3=_rw_baoab_atom_cr(old64[3],RWC._sv64(v0[3]),RWC._sv64(f0[3]),im64[3],
                    g3,Float64(noise[j3]),c3,rr3,h64,inv_dt64,seed,step,_noise_id(tags,j3),T)
                dU[j1]+=T(du1); dU[j2]+=T(du2); dU[j3]+=T(du3)
                dq[j1]+=T(dq1); dq[j2]+=T(dq2); dq[j3]+=T(dq3)
                v2=(v2_1,v2_2,v2_3); trial64=(tr1,tr2,tr3)
                x64,ok,_=RWC.constrain_water_f64(old64,trial64,im64,lengths2_f64,sc,Float64(tol),maxiter)
                status[w]=ok ? Int32(0) : Int32(1)
                if !ok
                    _rw_latch!(state)
                else
                    for k in 1:3
                        j=ids[k]
                        vk64=v2[k]+(x64[k]-trial64[k])*inv_dt64
                        p64=RWC._image_inv(origin64+x64[k],box64,inv_box64)
                        p1=_wrap(T(p64[1]),box[1]); p2=_wrap(T(p64[2]),box[2]); p3=_wrap(T(p64[3]),box[3])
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
                g1=gamma[j1]; g2=gamma[j2]; g3=gamma[j3]
                c1d,rr1d=_rw_baoab_cr(Float64(g1),Float64(im[1]),dt64)
                c2d,rr2d=_rw_baoab_cr(Float64(g2),Float64(im[2]),dt64)
                c3d,rr3d=(g3==g2 && im[3]==im[2]) ? (c2d,rr2d) : _rw_baoab_cr(Float64(g3),Float64(im[3]),dt64)
                v2_1,tr1,du1,dq1=_rw_baoab_atom_T(oldT[1],v0[1],f0[1],im[1],g1,noise[j1],T(c1d),T(rr1d),hT,inv_dtT,seed,step,_noise_id(tags,j1))
                v2_2,tr2,du2,dq2=_rw_baoab_atom_T(oldT[2],v0[2],f0[2],im[2],g2,noise[j2],T(c2d),T(rr2d),hT,inv_dtT,seed,step,_noise_id(tags,j2))
                v2_3,tr3,du3,dq3=_rw_baoab_atom_T(oldT[3],v0[3],f0[3],im[3],g3,noise[j3],T(c3d),T(rr3d),hT,inv_dtT,seed,step,_noise_id(tags,j3))
                dU[j1]+=du1; dU[j2]+=du2; dU[j3]+=du3
                dq[j1]+=dq1; dq[j2]+=dq2; dq[j3]+=dq3
                v2T=(v2_1,v2_2,v2_3); trT=(tr1,tr2,tr3)
                xT,ok,_=RWC.constrain_water_native(oldT,trT,im,lengths2,sc,tol,maxiter)
                status[w]=ok ? Int32(0) : Int32(1)
                if !ok
                    _rw_latch!(state)
                else
                    Base.Cartesian.@nexprs 3 k -> begin
                        j=ids[k]
                        vk=v2T[k]+(xT[k]-trT[k])*inv_dtT
                        p0=RWC._image_inv(origin+xT[k],box,inv_box)
                        p1=_wrap(p0[1],box[1]); p2=_wrap(p0[2],box[2]); p3=_wrap(p0[3],box[3])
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
            box64=RWC._t3_64(box); inv_box64=(sinv[1],sinv[2],sinv[3])
            idx=w-nw
            j=solute_ids[idx]
            imj=Float64(solute_imass[idx])
            h64=0.5*dt64
            step=UInt64(state[NL.DN_STEP])
            old64=RWC.SVector{3,Float64}(Float64(rx[j]),Float64(ry[j]),Float64(rz[j]))
            v0_64=RWC.SVector{3,Float64}(Float64(vx[j]),Float64(vy[j]),Float64(vz[j]))
            f0_64=RWC.SVector{3,Float64}(Float64(fx[j]),Float64(fy[j]),Float64(fz[j]))
            gj=Float64(gamma[j])
            cj,rrj=_rw_baoab_cr(gj,imj,dt64)
            v2,trial,du_j,dq_j=_rw_baoab_atom_cr(old64,v0_64,f0_64,imj,
                gj,Float64(noise[j]),cj,rrj,h64,inv_dt64,seed,step,_noise_id(tags,j),T)
            dU[j]+=T(du_j); dq[j]+=T(dq_j)
            p64=RWC._image_inv(trial,box64,inv_box64)
            p1=_wrap(T(p64[1]),box[1]); p2=_wrap(T(p64[2]),box[2]); p3=_wrap(T(p64[3]),box[3])
            rx[j]=p1; ry[j]=p2; rz[j]=p3
            vx[j]=T(v2[1]); vy[j]=T(v2[2]); vz[j]=T(v2[3])
            if UNWRAP
                d=trial-old64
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
                          ::Val{CSVR},::Val{F64},::Val{SOLUTE}) where {T,CSVR,F64,SOLUTE}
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
                u64,ok=RWC.rattle_water(x64,u64,im64)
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
            else
                inv_box=(inv(box[1]),inv(box[2]),inv(box[3]))
                x=RWC.local_water_origin1_inv(raw,box,inv_box)
                s=CSVR ? T(scale[1]) : one(T)
                h=dt*T(0.5)
                u=(s*v0[1]+(h*im[1])*f0[1],s*v0[2]+(h*im[2])*f0[2],s*v0[3]+(h*im[3])*f0[3])
                u,ok=RWC.rattle_water(x,u,im)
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
            end
            n=3.0
        end
    elseif SOLUTE && w<=ntotal
        @inbounds begin
            idx=w-nw
            j=solute_ids[idx]
            imj=solute_imass[idx]
            s=CSVR ? T(scale[1]) : one(T)
            ci=(dt/T(2))*imj
            ux=muladd(ci,fx[j],s*vx[j])
            uy=muladd(ci,fy[j],s*vy[j])
            uz=muladd(ci,fz[j],s*vz[j])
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
                                ::Val{F64},::Val{SOLUTE}) where {T,F64,SOLUTE}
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
                v64=RWC._w3_64(v0); f64=RWC._w3_64(f0)
                h64=0.5*Float64(dt)
                u64=(v64[1]+(h64*im64[1])*f64[1],v64[2]+(h64*im64[2])*f64[2],v64[3]+(h64*im64[3])*f64[3])
                u64,ok=RWC.rattle_water(x64,u64,im64)
                status[w]=ok ? Int32(0) : Int32(2)
                ok || _rw_latch!(state)
                for k in 1:3
                    j=ids[k]
                    vx[j]=T(u64[k][1]); vy[j]=T(u64[k][2]); vz[j]=T(u64[k][3])
                    dU[j]+=T(RWC._dot3(u64[k],f64[k]))
                    hm=sc.uniform_mass ? (k==1 ? sc.half_mA : sc.half_mB) : (0.5/im64[k])
                    Ekin[j]=T(hm*RWC._dot3(u64[k],u64[k]))
                end
            else
                inv_box=(inv(box[1]),inv(box[2]),inv(box[3]))
                x=RWC.local_water_origin1_inv(raw,box,inv_box)
                h=dt*T(0.5)
                u=(v0[1]+(h*im[1])*f0[1],v0[2]+(h*im[2])*f0[2],v0[3]+(h*im[3])*f0[3])
                u,ok=RWC.rattle_water(x,u,im)
                status[w]=ok ? Int32(0) : Int32(2)
                ok || _rw_latch!(state)
                Base.Cartesian.@nexprs 3 k -> begin
                    j=ids[k]
                    vx[j]=u[k][1]; vy[j]=u[k][2]; vz[j]=u[k][3]
                    dU[j]+=RWC._dot3(u[k],f0[k])
                    hm=sc.uniform_mass ? (k==1 ? T(sc.half_mA) : T(sc.half_mB)) : (T(0.5)/im[k])
                    Ekin[j]=hm*RWC._dot3(u[k],u[k])
                end
            end
        end
    elseif SOLUTE && w<=ntotal
        @inbounds begin
            idx=w-nw
            j=solute_ids[idx]
            imj=Float64(solute_imass[idx])
            h64=0.5*Float64(dt)
            v64=RWC.SVector{3,Float64}(Float64(vx[j]),Float64(vy[j]),Float64(vz[j]))
            f64=RWC.SVector{3,Float64}(Float64(fx[j]),Float64(fy[j]),Float64(fz[j]))
            u64=v64+(h64*imj)*f64
            vx[j]=T(u64[1]); vy[j]=T(u64[2]); vz[j]=T(u64[3])
            dU[j]+=T(RWC._dot3(u64,f64))
            Ekin[j]=T(0.5/imj*RWC._dot3(u64,u64))
        end
    end
    return nothing
end

_rw_unwrap(run)=(i=findfirst(f->f isa UnwrapFeature,run.features); i===nothing ? nothing : run.features[i].arrays)

"""W1 (+ the CSVR bath update unless `bath=false`): the whole drift phase of a fast-path step."""
function enqueue_rw_drift!(run;launch::Bool=true,bath::Bool=true)
    T=eltype(run.r[1]); ws=run.neighbors; rw=_rw_feature(run); w=rw.ws
    sol=!isempty(rw.solute_ids); ntotal=length(w.atoms)+length(rw.solute_ids)
    eng=run.cluster.eng; L=eng.list; th=run.thermostat
    u=_rw_unwrap(run)
    un=u===nothing ? run.r : u                                   # unused without unwrapping
    f64=Val(RWC.SETTLE_F64[])
    dtT=T(run.dt); dt64=Float64(dtT); inv_dt64=inv(dt64)
    wcfg=(w.lengths2,w.lengths2_f64,w.settle,w.tolerance,w.maxiter,dtT,dt64,inv_dt64)
    if th isa LangevinData
        lcfg=(th.gamma,th.noise,th.dq,th.dU,th.tags,th.seed)
        args=(ws.state,w.atoms,w.inverse_masses,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,un,ws.geom,
              wcfg,lcfg,L.flags,(L.rx0,L.ry0,L.rz0),(L.px0,L.py0,L.pz0),T(eng.skin/2)^2,T(eng.prune_buffer/2)^2,
              Val(u!==nothing),Val(L.nstlist>0),f64,Val(sol))
        k=@cuda launch=false NL._device_if_valid!(ws.state,_rw_baoab_drift_kernel!,args...)
        launch && k(ws.state,_rw_baoab_drift_kernel!,args...;threads=128,blocks=cld(ntotal,128))
        return nothing
    end
    csvr=th isa CSVRData
    csvr && nbaths(th)!=1 && error("Rigid-water fast path: one CSVR bath")
    bid,kacc,nacc=csvr ? (th.bath_id,th.kacc,th.nacc) : (w.status,L.flags,w.status)   # unused under NVE
    args=(ws.state,w.atoms,w.inverse_masses,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,un,ws.geom,
          wcfg,(bid,kacc,nacc),L.flags,(L.rx0,L.ry0,L.rz0),
          (L.px0,L.py0,L.pz0),T(eng.skin/2)^2,T(eng.prune_buffer/2)^2,Val(csvr),Val(u!==nothing),
          Val(L.nstlist>0),f64,Val(sol))
    k=@cuda launch=false NL._device_if_valid!(ws.state,_rw_drift_kernel!,args...)
    launch && k(ws.state,_rw_drift_kernel!,args...;threads=128,blocks=cld(ntotal,128))
    if csvr && bath
        a2=_rw_bath_args(run)
        k2=@cuda launch=false NL._device_if_valid!(ws.state,_csvr_bath_kernel!,a2...)
        launch && k2(ws.state,_csvr_bath_kernel!,a2...;threads=32,blocks=1)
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
# `advance`: the last kernel also advances the device step counter (returns true)
function enqueue_rw_kick!(run;launch::Bool=true,advance::Bool=false)
    T=eltype(run.r[1]); ws=run.neighbors; rw=_rw_feature(run); w=rw.ws
    sol=!isempty(rw.solute_ids); ntotal=length(w.atoms)+length(rw.solute_ids)
    th=run.thermostat; f64=Val(RWC.SETTLE_F64[])
    if th isa LangevinData
        args=(ws.state,w.atoms,w.inverse_masses,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,ws.geom,
              w.settle,T(run.dt),th.dU,th.Ekin,f64,Val(sol))
        wk=advance ? NL._device_if_valid_advance! : NL._device_if_valid!
        k=@cuda launch=false wk(ws.state,_rw_baoab_kick_kernel!,args...)
        launch && k(ws.state,_rw_baoab_kick_kernel!,args...;threads=128,blocks=cld(ntotal,128))
        return advance
    end
    csvr=th isa CSVRData
    sc,ek,kf,nf=csvr ? (th.scale,th.Ekin,th.kfull,th.nfull) : (run.r[1],run.r[1],run.r[1],w.status)   # unused under NVE
    args=(ws.state,w.atoms,w.inverse_masses,w.status,rw.solute_ids,rw.solute_imass,run.r,run.v,run.f,ws.geom,
          w.settle,T(run.dt),(sc,ek,kf,nf),Val(csvr),f64,Val(sol))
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
