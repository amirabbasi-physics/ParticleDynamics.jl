# Included in ParticleDynamics.DeviceEngine. Decoupled solute + constraint-cluster
# integration kernels (zero dependency on `RigidWaterConstraints` / `RigidWaterFeature`):
#   - per-step free-solute drift & kick kernels (NVE and BAOAB)
#   - inter-step fused B2 + RATTLE + B1 + O + A1 + A2 + SHAKE star-cluster (k=1..4)
#     and free-solute kernels ready for dry-system and general-cluster extensions.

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
                old64=CC.SVector{3,Float64}(Float64(rx[j]),Float64(ry[j]),Float64(rz[j]))
                v0_64=CC.SVector{3,Float64}(Float64(vx[j]),Float64(vy[j]),Float64(vz[j]))
                f0_64=CC.SVector{3,Float64}(Float64(fx[j]),Float64(fy[j]),Float64(fz[j]))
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
                oldT=CC.SVector{3,T}(rx[j],ry[j],rz[j])
                v0T=CC.SVector{3,T}(vx[j],vy[j],vz[j])
                f0T=CC.SVector{3,T}(fx[j],fy[j],fz[j])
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

# ==============================================================================
# Fused inter-step solute + star ConstraintClusters BAOAB kernels
# Replaces 4 tiny solute kernels (kick + rattle_star + drift + shake_star) with 1,
# matching the unfused 4-kernel sequence bit-for-bit (0 ULP in Float32)!
# ==============================================================================

@inline _cc_solute_im(im_arr,scalar_im::T,j::Int32,::Val{PER_MASS}) where {T,PER_MASS}=
    PER_MASS ? (@inbounds im_arr[j]) : scalar_im

@inline function _cc_b2_kick(::Type{P},vx,vy,vz,f_rw,imj::T,dtT::T,h64::Float64,j::Int32,
                             ::Val{SOL_F64},::Val{TRACK}) where {P,T,SOL_F64,TRACK}
    @inbounds begin
        fxj,fyj,fzj=_rw_load_force!(T,f_rw,j,Val(true))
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
    return CC.SVector{3,P}(P(u1),P(u2),P(u3)),du
end

@inline function _cc_baoab_atom_step(r_oldT::CC.SVector{3,T},old_rel::CC.SVector{3,P},
                                     u_p::CC.SVector{3,P},fx,fy,fz,du_b2::T,imj::T,
                                     dtT::T,dt64::Float64,inv_dt64::Float64,
                                     box,inv_boxT,LP,invLP,lcfg_cc,step::UInt64,j::Int32,unwrap,
                                     ::Val{SOL_F64},::Val{UNWRAP},::Val{TRACK}) where {P,T,SOL_F64,UNWRAP,TRACK}
    gamma,noise,c64_arr,rr64_arr,cT_arr,rrT_arr,dq,dU,tags,seed=lcfg_cc
    @inbounds fT=CC.SVector{3,T}(fx[j],fy[j],fz[j])
    uT=CC.SVector{3,T}(T(u_p[1]),T(u_p[2]),T(u_p[3]))
    if SOL_F64
        h64=0.5*dt64
        old64=_fp_sv64(r_oldT)
        @inbounds v2_64,trial64,du_b1,dq_j=_rw_baoab_atom_cr(old64,_fp_sv64(uT),_fp_sv64(fT),Float64(imj),
            Float64(gamma[j]),Float64(noise[j]),c64_arr[j],rr64_arr[j],h64,inv_dt64,seed,step,_noise_id(tags,j),T,Val(TRACK))
        if TRACK
            @inbounds begin dU[j]=(dU[j]+du_b2)+du_b1; dq[j]+=dq_j end
        end
        p1=_rw_wrap_box(T(trial64[1]),box[1],inv_boxT[1])
        p2=_rw_wrap_box(T(trial64[2]),box[2],inv_boxT[2])
        p3=_rw_wrap_box(T(trial64[3]),box[3],inv_boxT[3])
        v2T=CC.SVector{3,T}(T(v2_64[1]),T(v2_64[2]),T(v2_64[3]))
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
    pP=CC.SVector{3,P}(P(p1),P(p2),P(p3))
    r_oldP=CC.SVector{3,P}(P(r_oldT[1]),P(r_oldT[2]),P(r_oldT[3]))
    trial_rel=old_rel+CC._mic3_inv(pP-r_oldP,LP,invLP)
    return v2T,trial_rel
end

@inline function _cc_fused_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,
                                       ref0,pref0,posq_cfg,box,inv_boxT,LP,invLP,tb2::T,tp2::T,
                                       j::Int32,oc::CC.SVector{3,P},
                                       xnew::CC.SVector{3,P},trial_rel::CC.SVector{3,P},
                                       v2T::CC.SVector{3,T},inv_dtP::P,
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
    rx,ry,rz=r; vx,vy,vz=v; fx=f[1]; fy=f[2]; fz=f[3]; f_rw=_rw_force_rw(f)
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
            rcT=CC.SVector{3,T}(rx[ic],ry[ic],rz[ic])
            oc=CC.SVector{3,P}(P(rcT[1]),P(rcT[2]),P(rcT[3]))
            uc0,duc_b2=_cc_b2_kick(P,vx,vy,vz,f_rw,imc,dtT,h64,ic,Val(SOL_F64),Val(TRACK))
            z3P=CC.SVector{3,P}(zero(P),zero(P),zero(P))
            if k==Int32(1)
                j1=h1[i]; w1=P(inv_mh1[i])
                im1=_cc_solute_im(im_arr,scalar_im,j1,Val(PER_MASS))
                r1T=CC.SVector{3,T}(rx[j1],ry[j1],rz[j1])
                r1P=CC.SVector{3,P}(P(r1T[1]),P(r1T[2]),P(r1T[3]))
                d1=CC._mic3_inv(oc-r1P,LP,invLP)
                oh1=CC._mic3_inv(r1P-oc,LP,invLP)
                u10,du1_b2=_cc_b2_kick(P,vx,vy,vz,f_rw,im1,dtT,h64,j1,Val(SOL_F64),Val(TRACK))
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
                r1T=CC.SVector{3,T}(rx[j1],ry[j1],rz[j1]); r1P=CC.SVector{3,P}(P(r1T[1]),P(r1T[2]),P(r1T[3]))
                r2T=CC.SVector{3,T}(rx[j2],ry[j2],rz[j2]); r2P=CC.SVector{3,P}(P(r2T[1]),P(r2T[2]),P(r2T[3]))
                d1=CC._mic3_inv(oc-r1P,LP,invLP); d2=CC._mic3_inv(oc-r2P,LP,invLP)
                oh1=CC._mic3_inv(r1P-oc,LP,invLP); oh2=CC._mic3_inv(r2P-oc,LP,invLP)
                u10,du1_b2=_cc_b2_kick(P,vx,vy,vz,f_rw,im1,dtT,h64,j1,Val(SOL_F64),Val(TRACK))
                u20,du2_b2=_cc_b2_kick(P,vx,vy,vz,f_rw,im2,dtT,h64,j2,Val(SOL_F64),Val(TRACK))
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
                r1T=CC.SVector{3,T}(rx[j1],ry[j1],rz[j1]); r1P=CC.SVector{3,P}(P(r1T[1]),P(r1T[2]),P(r1T[3]))
                r2T=CC.SVector{3,T}(rx[j2],ry[j2],rz[j2]); r2P=CC.SVector{3,P}(P(r2T[1]),P(r2T[2]),P(r2T[3]))
                r3T=CC.SVector{3,T}(rx[j3],ry[j3],rz[j3]); r3P=CC.SVector{3,P}(P(r3T[1]),P(r3T[2]),P(r3T[3]))
                d1=CC._mic3_inv(oc-r1P,LP,invLP); d2=CC._mic3_inv(oc-r2P,LP,invLP); d3=CC._mic3_inv(oc-r3P,LP,invLP)
                oh1=CC._mic3_inv(r1P-oc,LP,invLP); oh2=CC._mic3_inv(r2P-oc,LP,invLP); oh3=CC._mic3_inv(r3P-oc,LP,invLP)
                u10,du1_b2=_cc_b2_kick(P,vx,vy,vz,f_rw,im1,dtT,h64,j1,Val(SOL_F64),Val(TRACK))
                u20,du2_b2=_cc_b2_kick(P,vx,vy,vz,f_rw,im2,dtT,h64,j2,Val(SOL_F64),Val(TRACK))
                u30,du3_b2=_cc_b2_kick(P,vx,vy,vz,f_rw,im3,dtT,h64,j3,Val(SOL_F64),Val(TRACK))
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
                fxj,fyj,fzj=_rw_load_force!(T,f_rw,j,Val(false))
                fT=CC.SVector{3,T}(fxj,fyj,fzj)
                r_oldT=CC.SVector{3,T}(rx[j],ry[j],rz[j])
                if SOL_F64
                    im64=Float64(imj)
                    u1=T(Float64(vx[j])+(h64*im64)*Float64(fT[1]))
                    u2=T(Float64(vy[j])+(h64*im64)*Float64(fT[2]))
                    u3=T(Float64(vz[j])+(h64*im64)*Float64(fT[3]))
                    du_b2=TRACK ? muladd(u1,fT[1],muladd(u2,fT[2],u3*fT[3])) : zero(T)
                    old64=_fp_sv64(r_oldT)
                    v2_64,trial64,du_b1,dq_j=_rw_baoab_atom_cr(old64,CC.SVector{3,Float64}(Float64(u1),Float64(u2),Float64(u3)),
                        _fp_sv64(fT),im64,Float64(gamma[j]),Float64(noise[j]),c64_arr[j],rr64_arr[j],h64,inv_dt64,seed,step,_noise_id(tags,j),T,Val(TRACK))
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
                    v2T,trialT,du_b1,dq_j=_rw_baoab_atom_T(r_oldT,CC.SVector{3,T}(u1,u2,u3),fT,imj,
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
    rx,ry,rz=r; vx,vy,vz=v; fx=f[1]; fy=f[2]; fz=f[3]; f_rw=_rw_force_rw(f)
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
            rcT=CC.SVector{3,T}(rx[ic],ry[ic],rz[ic]); oc=CC.SVector{3,P}(P(rcT[1]),P(rcT[2]),P(rcT[3]))
            r1T=CC.SVector{3,T}(rx[j1],ry[j1],rz[j1]); r1P=CC.SVector{3,P}(P(r1T[1]),P(r1T[2]),P(r1T[3]))
            r2T=CC.SVector{3,T}(rx[j2],ry[j2],rz[j2]); r2P=CC.SVector{3,P}(P(r2T[1]),P(r2T[2]),P(r2T[3]))
            r3T=CC.SVector{3,T}(rx[j3],ry[j3],rz[j3]); r3P=CC.SVector{3,P}(P(r3T[1]),P(r3T[2]),P(r3T[3]))
            r4T=CC.SVector{3,T}(rx[j4],ry[j4],rz[j4]); r4P=CC.SVector{3,P}(P(r4T[1]),P(r4T[2]),P(r4T[3]))
            d1=CC._mic3_inv(oc-r1P,LP,invLP); d2=CC._mic3_inv(oc-r2P,LP,invLP)
            d3=CC._mic3_inv(oc-r3P,LP,invLP); d4=CC._mic3_inv(oc-r4P,LP,invLP)
            oh1=CC._mic3_inv(r1P-oc,LP,invLP); oh2=CC._mic3_inv(r2P-oc,LP,invLP)
            oh3=CC._mic3_inv(r3P-oc,LP,invLP); oh4=CC._mic3_inv(r4P-oc,LP,invLP)
            uc0,duc_b2=_cc_b2_kick(P,vx,vy,vz,f_rw,imc,dtT,h64,ic,Val(SOL_F64),Val(TRACK))
            u10,du1_b2=_cc_b2_kick(P,vx,vy,vz,f_rw,im1,dtT,h64,j1,Val(SOL_F64),Val(TRACK))
            u20,du2_b2=_cc_b2_kick(P,vx,vy,vz,f_rw,im2,dtT,h64,j2,Val(SOL_F64),Val(TRACK))
            u30,du3_b2=_cc_b2_kick(P,vx,vy,vz,f_rw,im3,dtT,h64,j3,Val(SOL_F64),Val(TRACK))
            u40,du4_b2=_cc_b2_kick(P,vx,vy,vz,f_rw,im4,dtT,h64,j4,Val(SOL_F64),Val(TRACK))
            uc,u1,u2,u3,u4,ok_r=CC.rattle_star4(d1,d2,d3,d4,uc0,u10,u20,u30,u40,wc,w1,w2,w3,w4)
            z3P=CC.SVector{3,P}(zero(P),zero(P),zero(P))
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
