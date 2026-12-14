# Included in ParticleDynamics.DeviceEngine. Decoupled solute + constraint-cluster
# integration kernels (zero dependency on `RigidWaterConstraints` / `RigidWaterFeature`):
#   - per-step free-solute drift & kick kernels (NVE and BAOAB)
#   - constrained-BAOAB star-cluster (k=1..3) + free-solute drift & inter-step fused
#     kernels (B1+RATTLE -> O+RATTLE -> A1+A2+SHAKE; k=4 in SoluteConstraintStar4Kernel.jl).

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
                    d=trial-old64; TU=eltype(unwrap[1])
                    unwrap[1][j]+=TU(d[1])
                    unwrap[2][j]+=TU(d[2])
                    unwrap[3][j]+=TU(d[3])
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

function _rw_baoab_solute_post_rattle_kernel!(solute_ids,solute_imass,v,f,dU,Ekin,
                                              ::Val{WRITE_EKIN},::Val{TRACK}) where {WRITE_EKIN,TRACK}
    vx,vy,vz=v; fx,fy,fz=f
    idx=(blockIdx().x-1)*blockDim().x+threadIdx().x
    idx>length(solute_ids) && return nothing
    @inbounds begin
        j=solute_ids[idx]
        ux=vx[j]; uy=vy[j]; uz=vz[j]
        if TRACK
            dU[j]+=fma(ux,fx[j],fma(uy,fy[j],uz*fz[j]))
        end
        if WRITE_EKIN
            Ekin[j]=_half_mass_from_inv(solute_imass[idx])*muladd(ux,ux,muladd(uy,uy,uz*uz))
        end
    end
    return nothing
end

# ==============================================================================
# Constrained-BAOAB star ConstraintClusters helpers (shared by k=1..3 & k=4)
# ==============================================================================

@inline _cc_solute_im(im_arr,scalar_im::T,j::Int32,::Val{PER_MASS}) where {T,PER_MASS}=
    PER_MASS ? (@inbounds im_arr[j]) : scalar_im

@inline function _cc_load_v_f(::Type{P},vx,vy,vz,f_rw,imj::T,dtT::T,h64::Float64,j::Int32,
                              ::Val{KICK_MULT},::Val{SOL_F64}) where {P,T,KICK_MULT,SOL_F64}
    @inbounds begin
        fxj,fyj,fzj=_rw_load_force!(T,f_rw,j,Val(true))
        fT=CC.SVector{3,T}(fxj,fyj,fzj)
        if KICK_MULT > 0
            if SOL_F64
                im64=Float64(imj)
                hm=(KICK_MULT == 2 ? 2.0 : 1.0)*h64*im64
                u1=T(Float64(vx[j])+hm*Float64(fxj))
                u2=T(Float64(vy[j])+hm*Float64(fyj))
                u3=T(Float64(vz[j])+hm*Float64(fzj))
            else
                ci=(KICK_MULT == 2 ? dtT : dtT*T(0.5))*imj
                u1=fma(ci,fxj,vx[j]); u2=fma(ci,fyj,vy[j]); u3=fma(ci,fzj,vz[j])
            end
            return CC.SVector{3,P}(P(u1),P(u2),P(u3)),fT
        else
            return CC.SVector{3,P}(P(vx[j]),P(vy[j]),P(vz[j])),fT
        end
    end
end

@inline _cc_du_post(::Type{T},u::CC.SVector{3,P},fT::CC.SVector{3,T},::Val{TRACK}) where {P,T,TRACK}=
    TRACK ? fma(T(u[1]),fT[1],fma(T(u[2]),fT[2],T(u[3])*fT[3])) : zero(T)

@inline function _cc_b1_kick(::Type{P},u_p::CC.SVector{3,P},fT::CC.SVector{3,T},imj::T,
                             dtT::T,h64::Float64,::Val{SOL_F64}) where {P,T,SOL_F64}
    uT=CC.SVector{3,T}(T(u_p[1]),T(u_p[2]),T(u_p[3]))
    if SOL_F64
        v1=_fp_sv64(uT)+(h64*Float64(imj))*_fp_sv64(fT)
        return CC.SVector{3,P}(P(v1[1]),P(v1[2]),P(v1[3]))
    else
        ci=(dtT*T(0.5))*imj
        v1x=fma(ci,fT[1],uT[1]); v1y=fma(ci,fT[2],uT[2]); v1z=fma(ci,fT[3],uT[3])
        return CC.SVector{3,P}(P(v1x),P(v1y),P(v1z))
    end
end

@inline function _cc_o_kick(::Type{P},v1_p::CC.SVector{3,P},lcfg_cc,step::UInt64,j::Int32,
                            ::Type{T},::Val{SOL_F64}) where {P,T,SOL_F64}
    _,noise,c64_arr,rr64_arr,cT_arr,rrT_arr,_,_,tags,seed=lcfg_cc
    @inbounds begin
        xi=philox_normals(T,Val(3),seed,step,_noise_id(tags,j),UInt32(0))
        sj=noise[j]
        bt=CC.SVector{3,T}(sj*xi[1],sj*xi[2],sj*xi[3])
        if SOL_F64
            c64=c64_arr[j]; rr64=rr64_arr[j]
            v2=c64*_fp_sv64(v1_p)+rr64*_fp_sv64(bt)
            return CC.SVector{3,P}(P(v2[1]),P(v2[2]),P(v2[3])),bt
        else
            cj=cT_arr[j]; rrj=rrT_arr[j]
            v1x=T(v1_p[1]); v1y=T(v1_p[2]); v1z=T(v1_p[3])
            v2x=fma(cj,v1x,rrj*bt[1]); v2y=fma(cj,v1y,rrj*bt[2]); v2z=fma(cj,v1z,rrj*bt[3])
            return CC.SVector{3,P}(P(v2x),P(v2y),P(v2z)),bt
        end
    end
end

@inline function _cc_finish_atom_step(r_oldT::CC.SVector{3,T},old_rel::CC.SVector{3,P},
                                      v1_p::CC.SVector{3,P},v2_p::CC.SVector{3,P},
                                      fT::CC.SVector{3,T},bt::CC.SVector{3,T},du_b2::T,
                                      dtT::T,dt64::Float64,inv_dt64::Float64,
                                      box,inv_boxT,LP,invLP,lcfg_cc,j::Int32,unwrap,
                                      ::Val{DO_B2},::Val{SOL_F64},::Val{UNWRAP},::Val{TRACK}) where {P,T,DO_B2,SOL_F64,UNWRAP,TRACK}
    gamma,_,_,_,_,_,dq,dU,_,_=lcfg_cc
    v1T=CC.SVector{3,T}(T(v1_p[1]),T(v1_p[2]),T(v1_p[3]))
    v2T=CC.SVector{3,T}(T(v2_p[1]),T(v2_p[2]),T(v2_p[3]))
    if TRACK
        @inbounds begin
            du_b1=_fp_dot3(v1T,fT)
            dU[j]=DO_B2 ? ((dU[j]+du_b2)+du_b1) : (dU[j]+du_b1)
            vb=T(0.5)*(v1T+v2T)
            dq[j]+=fma(-gamma[j],_fp_dot3(vb,vb),_fp_dot3(vb,bt)*T(inv_dt64))
        end
    end
    if SOL_F64
        h64=0.5*dt64
        old64=_fp_sv64(r_oldT)
        trial64=(old64+h64*_fp_sv64(v1_p))+h64*_fp_sv64(v2_p)
        p1=_rw_wrap_box(T(trial64[1]),box[1],inv_boxT[1])
        p2=_rw_wrap_box(T(trial64[2]),box[2],inv_boxT[2])
        p3=_rw_wrap_box(T(trial64[3]),box[3],inv_boxT[3])
        if UNWRAP
            d=trial64-old64; TU=eltype(unwrap[1])
            @inbounds begin
                unwrap[1][j]+=TU(d[1])
                unwrap[2][j]+=TU(d[2])
                unwrap[3][j]+=TU(d[3])
            end
        end
    else
        hT=dtT*T(0.5)
        tx=fma(hT,v2T[1],fma(hT,v1T[1],r_oldT[1]))
        ty=fma(hT,v2T[2],fma(hT,v1T[2],r_oldT[2]))
        tz=fma(hT,v2T[3],fma(hT,v1T[3],r_oldT[3]))
        p1=_rw_wrap_box(tx,box[1],inv_boxT[1])
        p2=_rw_wrap_box(ty,box[2],inv_boxT[2])
        p3=_rw_wrap_box(tz,box[3],inv_boxT[3])
        if UNWRAP
            @inbounds begin unwrap[1][j]+=tx-r_oldT[1]; unwrap[2][j]+=ty-r_oldT[2]; unwrap[3][j]+=tz-r_oldT[3] end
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
        if PACK_POSQ
            _rw_pack_posq!(posq_cfg,j,Float32(p1),Float32(p2),Float32(p3),
                           Float32(box[1]),Float32(box[2]),Float32(box[3]),
                           Float32(inv_boxT[1]),Float32(inv_boxT[2]),Float32(inv_boxT[3]),Val(true),Val(CHARGED))
        end
        if UNWRAP
            TU=eltype(unwrap[1])
            unwrap[1][j]+=TU(dx[1])
            unwrap[2][j]+=TU(dx[2])
            unwrap[3][j]+=TU(dx[3])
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

@inline function _cc_baoab_star123_body!(state,topo,dsqs,invm,status,free_ids,free_imass,im_arr,scalar_im::T,
                                         r,v,f,unwrap,geom,ctrl,lcfg_cc,flags,ref0,pref0,posq_cfg,
                                         tb2::T,tp2::T,n123::Int32,pad123::Int32,
                                         ::Val{DO_B2},::Val{F64},::Val{SOL_F64},::Val{PER_MASS},::Val{UNWRAP},::Val{FIXED},::Val{TRACK},
                                         ::Val{PACK_POSQ},::Val{CHARGED}) where {T,DO_B2,F64,SOL_F64,PER_MASS,UNWRAP,FIXED,TRACK,PACK_POSQ,CHARGED}
    c_idx,h1,h2,h3,_,k_bonds=topo
    d1_sq,d2_sq,d3_sq,_=dsqs
    inv_mc,inv_mh1,inv_mh2,inv_mh3,_=invm
    rx,ry,rz=r; vx,vy,vz=v; f_rw=_rw_force_rw(f)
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
            FUSE_B21=DO_B2 && !TRACK
            KICK0=Val(FUSE_B21 ? 2 : (DO_B2 ? 1 : 0))
            uc0,fcT=_cc_load_v_f(P,vx,vy,vz,f_rw,imc,dtT,h64,ic,KICK0,Val(SOL_F64))
            z3P=CC.SVector{3,P}(zero(P),zero(P),zero(P))
            if k==Int32(1)
                j1=h1[i]; w1=P(inv_mh1[i])
                im1=_cc_solute_im(im_arr,scalar_im,j1,Val(PER_MASS))
                r1T=CC.SVector{3,T}(rx[j1],ry[j1],rz[j1])
                r1P=CC.SVector{3,P}(P(r1T[1]),P(r1T[2]),P(r1T[3]))
                d1=CC._mic3_inv(oc-r1P,LP,invLP)
                oh1=CC._mic3_inv(r1P-oc,LP,invLP)
                u10,f1T=_cc_load_v_f(P,vx,vy,vz,f_rw,im1,dtT,h64,j1,KICK0,Val(SOL_F64))
                if FUSE_B21
                    v1c,v11,ok1=CC.rattle_star1(d1,uc0,u10,wc,w1)
                    duc_b2=zero(T); du1_b2=zero(T); ok0=true
                else
                    uc,u1,ok0=DO_B2 ? CC.rattle_star1(d1,uc0,u10,wc,w1) : (uc0,u10,true)
                    duc_b2=DO_B2 ? _cc_du_post(T,uc,fcT,Val(TRACK)) : zero(T)
                    du1_b2=DO_B2 ? _cc_du_post(T,u1,f1T,Val(TRACK)) : zero(T)
                    v1c0=_cc_b1_kick(P,uc,fcT,imc,dtT,h64,Val(SOL_F64))
                    v110=_cc_b1_kick(P,u1,f1T,im1,dtT,h64,Val(SOL_F64))
                    v1c,v11,ok1=CC.rattle_star1(d1,v1c0,v110,wc,w1)
                end
                v2c0,btc=_cc_o_kick(P,v1c,lcfg_cc,step,ic,T,Val(SOL_F64))
                v210,bt1=_cc_o_kick(P,v11,lcfg_cc,step,j1,T,Val(SOL_F64))
                v2cp,v21p,ok2=CC.rattle_star1(d1,v2c0,v210,wc,w1)
                ok_r=ok0 & ok1 & ok2
                if !ok_r
                    status[i]=Int32(2); _rw_latch!(state)
                else
                    v2c,tc=_cc_finish_atom_step(rcT,z3P,v1c,v2cp,fcT,btc,duc_b2,dtT,dt64,inv_dt64,
                        box,inv_boxT,LP,invLP,lcfg_cc,ic,unwrap,Val(DO_B2),Val(SOL_F64),Val(UNWRAP),Val(TRACK))
                    v21,th1=_cc_finish_atom_step(r1T,oh1,v11,v21p,f1T,bt1,du1_b2,dtT,dt64,inv_dt64,
                        box,inv_boxT,LP,invLP,lcfg_cc,j1,unwrap,Val(DO_B2),Val(SOL_F64),Val(UNWRAP),Val(TRACK))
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
                u10,f1T=_cc_load_v_f(P,vx,vy,vz,f_rw,im1,dtT,h64,j1,KICK0,Val(SOL_F64))
                u20,f2T=_cc_load_v_f(P,vx,vy,vz,f_rw,im2,dtT,h64,j2,KICK0,Val(SOL_F64))
                if FUSE_B21
                    v1c,v11,v12,ok1=CC.rattle_star2(d1,d2,uc0,u10,u20,wc,w1,w2)
                    duc_b2=zero(T); du1_b2=zero(T); du2_b2=zero(T); ok0=true
                else
                    uc,u1,u2,ok0=DO_B2 ? CC.rattle_star2(d1,d2,uc0,u10,u20,wc,w1,w2) : (uc0,u10,u20,true)
                    duc_b2=DO_B2 ? _cc_du_post(T,uc,fcT,Val(TRACK)) : zero(T)
                    du1_b2=DO_B2 ? _cc_du_post(T,u1,f1T,Val(TRACK)) : zero(T)
                    du2_b2=DO_B2 ? _cc_du_post(T,u2,f2T,Val(TRACK)) : zero(T)
                    v1c0=_cc_b1_kick(P,uc,fcT,imc,dtT,h64,Val(SOL_F64))
                    v110=_cc_b1_kick(P,u1,f1T,im1,dtT,h64,Val(SOL_F64))
                    v120=_cc_b1_kick(P,u2,f2T,im2,dtT,h64,Val(SOL_F64))
                    v1c,v11,v12,ok1=CC.rattle_star2(d1,d2,v1c0,v110,v120,wc,w1,w2)
                end
                v2c0,btc=_cc_o_kick(P,v1c,lcfg_cc,step,ic,T,Val(SOL_F64))
                v210,bt1=_cc_o_kick(P,v11,lcfg_cc,step,j1,T,Val(SOL_F64))
                v220,bt2=_cc_o_kick(P,v12,lcfg_cc,step,j2,T,Val(SOL_F64))
                v2cp,v21p,v22p,ok2=CC.rattle_star2(d1,d2,v2c0,v210,v220,wc,w1,w2)
                ok_r=ok0 & ok1 & ok2
                if !ok_r
                    status[i]=Int32(2); _rw_latch!(state)
                else
                    v2c,tc=_cc_finish_atom_step(rcT,z3P,v1c,v2cp,fcT,btc,duc_b2,dtT,dt64,inv_dt64,
                        box,inv_boxT,LP,invLP,lcfg_cc,ic,unwrap,Val(DO_B2),Val(SOL_F64),Val(UNWRAP),Val(TRACK))
                    v21,th1=_cc_finish_atom_step(r1T,oh1,v11,v21p,f1T,bt1,du1_b2,dtT,dt64,inv_dt64,
                        box,inv_boxT,LP,invLP,lcfg_cc,j1,unwrap,Val(DO_B2),Val(SOL_F64),Val(UNWRAP),Val(TRACK))
                    v22,th2=_cc_finish_atom_step(r2T,oh2,v12,v22p,f2T,bt2,du2_b2,dtT,dt64,inv_dt64,
                        box,inv_boxT,LP,invLP,lcfg_cc,j2,unwrap,Val(DO_B2),Val(SOL_F64),Val(UNWRAP),Val(TRACK))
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
                u10,f1T=_cc_load_v_f(P,vx,vy,vz,f_rw,im1,dtT,h64,j1,KICK0,Val(SOL_F64))
                u20,f2T=_cc_load_v_f(P,vx,vy,vz,f_rw,im2,dtT,h64,j2,KICK0,Val(SOL_F64))
                u30,f3T=_cc_load_v_f(P,vx,vy,vz,f_rw,im3,dtT,h64,j3,KICK0,Val(SOL_F64))
                if FUSE_B21
                    v1c,v11,v12,v13,ok1=CC.rattle_star3(d1,d2,d3,uc0,u10,u20,u30,wc,w1,w2,w3)
                    duc_b2=zero(T); du1_b2=zero(T); du2_b2=zero(T); du3_b2=zero(T); ok0=true
                else
                    uc,u1,u2,u3,ok0=DO_B2 ? CC.rattle_star3(d1,d2,d3,uc0,u10,u20,u30,wc,w1,w2,w3) : (uc0,u10,u20,u30,true)
                    duc_b2=DO_B2 ? _cc_du_post(T,uc,fcT,Val(TRACK)) : zero(T)
                    du1_b2=DO_B2 ? _cc_du_post(T,u1,f1T,Val(TRACK)) : zero(T)
                    du2_b2=DO_B2 ? _cc_du_post(T,u2,f2T,Val(TRACK)) : zero(T)
                    du3_b2=DO_B2 ? _cc_du_post(T,u3,f3T,Val(TRACK)) : zero(T)
                    v1c0=_cc_b1_kick(P,uc,fcT,imc,dtT,h64,Val(SOL_F64))
                    v110=_cc_b1_kick(P,u1,f1T,im1,dtT,h64,Val(SOL_F64))
                    v120=_cc_b1_kick(P,u2,f2T,im2,dtT,h64,Val(SOL_F64))
                    v130=_cc_b1_kick(P,u3,f3T,im3,dtT,h64,Val(SOL_F64))
                    v1c,v11,v12,v13,ok1=CC.rattle_star3(d1,d2,d3,v1c0,v110,v120,v130,wc,w1,w2,w3)
                end
                v2c0,btc=_cc_o_kick(P,v1c,lcfg_cc,step,ic,T,Val(SOL_F64))
                v210,bt1=_cc_o_kick(P,v11,lcfg_cc,step,j1,T,Val(SOL_F64))
                v220,bt2=_cc_o_kick(P,v12,lcfg_cc,step,j2,T,Val(SOL_F64))
                v230,bt3=_cc_o_kick(P,v13,lcfg_cc,step,j3,T,Val(SOL_F64))
                v2cp,v21p,v22p,v23p,ok2=CC.rattle_star3(d1,d2,d3,v2c0,v210,v220,v230,wc,w1,w2,w3)
                ok_r=ok0 & ok1 & ok2
                if !ok_r
                    status[i]=Int32(2); _rw_latch!(state)
                else
                    v2c,tc=_cc_finish_atom_step(rcT,z3P,v1c,v2cp,fcT,btc,duc_b2,dtT,dt64,inv_dt64,
                        box,inv_boxT,LP,invLP,lcfg_cc,ic,unwrap,Val(DO_B2),Val(SOL_F64),Val(UNWRAP),Val(TRACK))
                    v21,th1=_cc_finish_atom_step(r1T,oh1,v11,v21p,f1T,bt1,du1_b2,dtT,dt64,inv_dt64,
                        box,inv_boxT,LP,invLP,lcfg_cc,j1,unwrap,Val(DO_B2),Val(SOL_F64),Val(UNWRAP),Val(TRACK))
                    v22,th2=_cc_finish_atom_step(r2T,oh2,v12,v22p,f2T,bt2,du2_b2,dtT,dt64,inv_dt64,
                        box,inv_boxT,LP,invLP,lcfg_cc,j2,unwrap,Val(DO_B2),Val(SOL_F64),Val(UNWRAP),Val(TRACK))
                    v23,th3=_cc_finish_atom_step(r3T,oh3,v13,v23p,f3T,bt3,du3_b2,dtT,dt64,inv_dt64,
                        box,inv_boxT,LP,invLP,lcfg_cc,j3,unwrap,Val(DO_B2),Val(SOL_F64),Val(UNWRAP),Val(TRACK))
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
                    if DO_B2
                        u1=T(Float64(vx[j])+(h64*im64)*Float64(fT[1]))
                        u2=T(Float64(vy[j])+(h64*im64)*Float64(fT[2]))
                        u3=T(Float64(vz[j])+(h64*im64)*Float64(fT[3]))
                        du_b2=TRACK ? muladd(u1,fT[1],muladd(u2,fT[2],u3*fT[3])) : zero(T)
                    else
                        u1=vx[j]; u2=vy[j]; u3=vz[j]; du_b2=zero(T)
                    end
                    old64=_fp_sv64(r_oldT)
                    v2_64,trial64,du_b1,dq_j=_rw_baoab_atom_cr(old64,CC.SVector{3,Float64}(Float64(u1),Float64(u2),Float64(u3)),
                        _fp_sv64(fT),im64,Float64(gamma[j]),Float64(noise[j]),c64_arr[j],rr64_arr[j],h64,inv_dt64,seed,step,_noise_id(tags,j),T,Val(TRACK))
                    if TRACK
                        dU[j]=DO_B2 ? ((dU[j]+du_b2)+du_b1) : (dU[j]+du_b1); dq[j]+=dq_j
                    end
                    p1=_rw_wrap_box(T(trial64[1]),box[1],inv_boxT[1])
                    p2=_rw_wrap_box(T(trial64[2]),box[2],inv_boxT[2])
                    p3=_rw_wrap_box(T(trial64[3]),box[3],inv_boxT[3])
                    rx[j]=p1; ry[j]=p2; rz[j]=p3
                    vx[j]=T(v2_64[1]); vy[j]=T(v2_64[2]); vz[j]=T(v2_64[3])
                    if UNWRAP
                        d=trial64-old64; TU=eltype(unwrap[1])
                        unwrap[1][j]+=TU(d[1])
                        unwrap[2][j]+=TU(d[2])
                        unwrap[3][j]+=TU(d[3])
                    end
                else
                    hT=dtT*T(0.5); ci=hT*imj
                    if DO_B2
                        u1=muladd(ci,fT[1],vx[j]); u2=muladd(ci,fT[2],vy[j]); u3=muladd(ci,fT[3],vz[j])
                        du_b2=TRACK ? muladd(u1,fT[1],muladd(u2,fT[2],u3*fT[3])) : zero(T)
                    else
                        u1=vx[j]; u2=vy[j]; u3=vz[j]; du_b2=zero(T)
                    end
                    v2T,trialT,du_b1,dq_j=_rw_baoab_atom_T(r_oldT,CC.SVector{3,T}(u1,u2,u3),fT,imj,
                        gamma[j],noise[j],cT_arr[j],rrT_arr[j],hT,T(inv_dt64),seed,step,_noise_id(tags,j),Val(TRACK))
                    if TRACK
                        dU[j]=DO_B2 ? ((dU[j]+du_b2)+du_b1) : (dU[j]+du_b1); dq[j]+=dq_j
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
                if PACK_POSQ
                    _rw_pack_posq!(posq_cfg,j,Float32(p1),Float32(p2),Float32(p3),
                                   Float32(box[1]),Float32(box[2]),Float32(box[3]),
                                   Float32(inv_boxT[1]),Float32(inv_boxT[2]),Float32(inv_boxT[3]),Val(true),Val(CHARGED))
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
    _reduce_flags_T!(state,flags,rb,rp,bad,(threadIdx().x-Int32(1)) & Int32(31),Val(FIXED))
    return nothing
end

function _cc_baoab_fused_step_kernel!(state,topo,dsqs,invm,status,free_ids,free_imass,im_arr,scalar_im::T,
                                      r,v,f,unwrap,geom,ctrl,lcfg_cc,flags,ref0,pref0,posq_cfg,
                                      tb2::T,tp2::T,n123::Int32,pad123::Int32,
                                      ::Val{F64},::Val{SOL_F64},::Val{PER_MASS},::Val{UNWRAP},::Val{FIXED},::Val{TRACK},
                                      ::Val{PACK_POSQ},::Val{CHARGED}) where {T,F64,SOL_F64,PER_MASS,UNWRAP,FIXED,TRACK,PACK_POSQ,CHARGED}
    return _cc_baoab_star123_body!(state,topo,dsqs,invm,status,free_ids,free_imass,im_arr,scalar_im,
        r,v,f,unwrap,geom,ctrl,lcfg_cc,flags,ref0,pref0,posq_cfg,tb2,tp2,n123,pad123,
        Val(true),Val(F64),Val(SOL_F64),Val(PER_MASS),Val(UNWRAP),Val(FIXED),Val(TRACK),Val(PACK_POSQ),Val(CHARGED))
end

function _cc_baoab_drift_step_kernel!(state,topo,dsqs,invm,status,free_ids,free_imass,im_arr,scalar_im::T,
                                      r,v,f,unwrap,geom,ctrl,lcfg_cc,flags,ref0,pref0,posq_cfg,
                                      tb2::T,tp2::T,n123::Int32,pad123::Int32,
                                      ::Val{F64},::Val{SOL_F64},::Val{PER_MASS},::Val{UNWRAP},::Val{FIXED},::Val{TRACK},
                                      ::Val{PACK_POSQ},::Val{CHARGED}) where {T,F64,SOL_F64,PER_MASS,UNWRAP,FIXED,TRACK,PACK_POSQ,CHARGED}
    return _cc_baoab_star123_body!(state,topo,dsqs,invm,status,free_ids,free_imass,im_arr,scalar_im,
        r,v,f,unwrap,geom,ctrl,lcfg_cc,flags,ref0,pref0,posq_cfg,tb2,tp2,n123,pad123,
        Val(false),Val(F64),Val(SOL_F64),Val(PER_MASS),Val(UNWRAP),Val(FIXED),Val(TRACK),Val(PACK_POSQ),Val(CHARGED))
end
