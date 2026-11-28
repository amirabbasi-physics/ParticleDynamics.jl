# Included in ParticleDynamics.DeviceEngine. Per-step 1-thread-per-water drift
# and kick kernels (NVE, CSVR, BAOAB) for `:f32`, `:f64`, `Float64`, and
# non-uniform rigid waters, plus boundary `Ekin` refresh kernel.

function _rw_drift_kernel!(state,atoms,weights,status,solute_ids,solute_imass,r,v,f,unwrap,geom,wcfg,thermo,flags,
                           ref0,pref0,tb2::T,tp2::T,
                           ::Val{CSVR},::Val{UNWRAP},::Val{FIXED},::Val{F64},::Val{SOLUTE},::Val{UNIFORM}) where {T,CSVR,UNWRAP,FIXED,F64,SOLUTE,UNIFORM}
    rx,ry,rz=r; vx,vy,vz=v; fx,fy,fz=CUDA.Const(f[1]),CUDA.Const(f[2]),CUDA.Const(f[3]); bath_id,kacc,nacc=thermo
    atoms=CUDA.Const(atoms); weights=CUDA.Const(weights)
    solute_ids=CUDA.Const(solute_ids); solute_imass=CUDA.Const(solute_imass)
    lengths2,lengths2_f64,sc,tol,maxiter,dt,dt64,inv_dt64=wcfg
    rx0,ry0,rz0=CUDA.Const(ref0[1]),CUDA.Const(ref0[2]),CUDA.Const(ref0[3])
    px0,py0,pz0=CUDA.Const(pref0[1]),CUDA.Const(pref0[2]),CUDA.Const(pref0[3])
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
    rx,ry,rz=r; vx,vy,vz=v; fx,fy,fz=CUDA.Const(f[1]),CUDA.Const(f[2]),CUDA.Const(f[3])
    atoms=CUDA.Const(atoms); weights=CUDA.Const(weights)
    solute_ids=CUDA.Const(solute_ids); solute_imass=CUDA.Const(solute_imass)
    lengths2,lengths2_f64,sc,tol,maxiter,dt,dt64,inv_dt64=wcfg
    gamma,noise,c64_arr,rr64_arr,cT_arr,rrT_arr,wc,dq,dU,tags,seed=lcfg
    gamma=CUDA.Const(gamma); noise=CUDA.Const(noise)
    c64_arr=CUDA.Const(c64_arr); rr64_arr=CUDA.Const(rr64_arr)
    cT_arr=CUDA.Const(cT_arr); rrT_arr=CUDA.Const(rrT_arr)
    rx0,ry0,rz0=CUDA.Const(ref0[1]),CUDA.Const(ref0[2]),CUDA.Const(ref0[3])
    px0,py0,pz0=CUDA.Const(pref0[1]),CUDA.Const(pref0[2]),CUDA.Const(pref0[3])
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
                v2,trial64,dus,dqs,ok_r=_rw_baoab_water_f64(old64,RWC._w3_64(v0),RWC._w3_64(f0),f0,im64,sc,
                    g1,s1,c1,rr1,g2,s2,c2,rr2,g3,s3,c3,rr3,h64,inv_dt64,
                    seed,step,_noise_id(tags,j1),_noise_id(tags,j2),_noise_id(tags,j3),T,Val(UNIFORM),Val(TRACK))
                if !ok_r
                    status[w]=Int32(2)
                    _rw_latch!(state)
                else
                    if TRACK
                        dU[j1]+=dus[1]; dU[j2]+=dus[2]; dU[j3]+=dus[3]
                        dq[j1]+=dqs[1]; dq[j2]+=dqs[2]; dq[j3]+=dqs[3]
                    end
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
                v2T,trialT,dus,dqs,ok_r=_rw_baoab_water_T(oldT,v0,f0,im,sc,
                    g1,s1,c1,rr1,g2,s2,c2,rr2,g3,s3,c3,rr3,hT,inv_dtT,
                    seed,step,_noise_id(tags,j1),_noise_id(tags,j2),_noise_id(tags,j3),Val(UNIFORM),Val(TRACK))
                if !ok_r
                    status[w]=Int32(2)
                    _rw_latch!(state)
                else
                    if TRACK
                        dU[j1]+=dus[1]; dU[j2]+=dus[2]; dU[j3]+=dus[3]
                        dq[j1]+=dqs[1]; dq[j2]+=dqs[2]; dq[j3]+=dqs[3]
                    end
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

function _rw_kick_kernel!(state,atoms,weights,status,solute_ids,solute_imass,r,v,f,geom,sc::RWC.SettleConsts,dt::T,thermo,
                          ::Val{CSVR},::Val{F64},::Val{SOLUTE},::Val{UNIFORM}) where {T,CSVR,F64,SOLUTE,UNIFORM}
    rx,ry,rz=CUDA.Const(r[1]),CUDA.Const(r[2]),CUDA.Const(r[3]); vx,vy,vz=v
    fx,fy,fz=CUDA.Const(f[1]),CUDA.Const(f[2]),CUDA.Const(f[3]); scale,Ekin,kfull,nfull=thermo
    atoms=CUDA.Const(atoms); weights=CUDA.Const(weights)
    solute_ids=CUDA.Const(solute_ids); solute_imass=CUDA.Const(solute_imass)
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
    rx,ry,rz=CUDA.Const(r[1]),CUDA.Const(r[2]),CUDA.Const(r[3]); vx,vy,vz=v
    fx,fy,fz=CUDA.Const(f[1]),CUDA.Const(f[2]),CUDA.Const(f[3])
    atoms=CUDA.Const(atoms); weights=CUDA.Const(weights)
    solute_ids=CUDA.Const(solute_ids); solute_imass=CUDA.Const(solute_imass)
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

# Refresh per-particle Ekin at a host boundary when plain BAOAB steps skipped Ekin writes
function _refresh_rw_ekin_kernel!(Ekin,vx,vy,vz,mass_arr,scalar_mass::T,::Val{PER_MASS}) where {T,PER_MASS}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(Ekin) && return nothing
    vx_c=CUDA.Const(vx); vy_c=CUDA.Const(vy); vz_c=CUDA.Const(vz)
    @inbounds begin
        m=PER_MASS ? CUDA.Const(mass_arr)[i] : scalar_mass
        u1=vx_c[i]; u2=vy_c[i]; u3=vz_c[i]
        Ekin[i]=T(0.5)*m*muladd(u1,u1,muladd(u2,u2,u3*u3))
    end
    return nothing
end
