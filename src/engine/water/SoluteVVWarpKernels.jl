# Included in ParticleDynamics.DeviceEngine.
# ==============================================================================
# Warp-cooperative Float32 / FloatFloat (DF64) NVE & single-bath CSVR kernels
# for k ∈ {1, 2, 3} star ConstraintClusters + free solute (exact Leapfrog-SHAKE
# identity on inter-step fusion: DO_B2=true skips intermediate RATTLE cleanly).
# ==============================================================================

@inline function _cc_vv_shake2_f32(trx::Float32,try_::Float32,trz::Float32,
                                   bx::Float32,by::Float32,bz::Float32,
                                   b1x::Float32,b1y::Float32,b1z::Float32,
                                   b2x::Float32,b2y::Float32,b2z::Float32,
                                   wc::Float32,w_my::Float32,dsq_my::Float32,
                                   tol::Float32,maxiter::Int32,valid::Bool,
                                   sub::Int32,uL0::UInt32,uL1::UInt32,uL2::UInt32)
    xnx=trx; xny=try_; xnz=trz; done=!valid; ok_s=false; tol_d=tol*dsq_my; it=Int32(0)
    while it<=maxiter
        CUDA.vote_any_sync(0xffffffff,!done) || break
        xcx=CUDA.shfl_sync(0xffffffff,xnx,uL0); xcy=CUDA.shfl_sync(0xffffffff,xny,uL0); xcz=CUDA.shfl_sync(0xffffffff,xnz,uL0)
        dm_x=xcx-xnx; dm_y=xcy-xny; dm_z=xcz-xnz
        r2_m=fma(dm_x,dm_x,fma(dm_y,dm_y,dm_z*dm_z))
        e_m=abs(r2_m-dsq_my)
        st_m=(Int32(isfinite(e_m))<<Int32(1)) | Int32(e_m<=tol_d)
        st_all=CUDA.shfl_sync(0xffffffff,st_m,uL1) & CUDA.shfl_sync(0xffffffff,st_m,uL2)
        fin_all=(st_all & Int32(2))!=Int32(0); conv_all=(st_all & Int32(1))!=Int32(0)
        if !done
            if !fin_all || (it==maxiter && !conv_all)
                done=true; ok_s=false
            elseif conv_all
                done=true; ok_s=true
            end
        end
        CUDA.vote_any_sync(0xffffffff,!done) || break
        rhs_m=0.5f0*(dsq_my-r2_m)
        rc1=(sub==Int32(1) ? (wc+w_my) : wc)*fma(dm_x,b1x,fma(dm_y,b1y,dm_z*b1z))
        rc2=(sub==Int32(2) ? (wc+w_my) : wc)*fma(dm_x,b2x,fma(dm_y,b2y,dm_z*b2z))
        m11=CUDA.shfl_sync(0xffffffff,rc1,uL1); m12=CUDA.shfl_sync(0xffffffff,rc2,uL1)
        m21=CUDA.shfl_sync(0xffffffff,rc1,uL2); m22=CUDA.shfl_sync(0xffffffff,rc2,uL2)
        rs1=CUDA.shfl_sync(0xffffffff,rhs_m,uL1); rs2=CUDA.shfl_sync(0xffffffff,rhs_m,uL2)
        lam1,lam2,ok2=CC._solve2(m11,m12,m21,m22,rs1,rs2)
        lam_my=sub==Int32(1) ? lam1 : lam2
        if !done
            if !ok2
                done=true; ok_s=false
            elseif sub==Int32(0)
                xnx=fma(wc,fma(lam2,b2x,lam1*b1x),xnx); xny=fma(wc,fma(lam2,b2y,lam1*b1y),xny); xnz=fma(wc,fma(lam2,b2z,lam1*b1z),xnz)
            else
                xnx=fma(-(w_my*lam_my),bx,xnx); xny=fma(-(w_my*lam_my),by,xny); xnz=fma(-(w_my*lam_my),bz,xnz)
            end
        end
        it+=Int32(1)
    end
    return xnx,xny,xnz,ok_s
end

@inline function _cc_vv_shake3_f32(trx::Float32,try_::Float32,trz::Float32,
                                   bx::Float32,by::Float32,bz::Float32,
                                   b1x::Float32,b1y::Float32,b1z::Float32,
                                   b2x::Float32,b2y::Float32,b2z::Float32,
                                   b3x::Float32,b3y::Float32,b3z::Float32,
                                   wc::Float32,w_my::Float32,dsq_my::Float32,
                                   tol::Float32,maxiter::Int32,valid::Bool,
                                   sub::Int32,L0::Int32,L1::Int32,L2::Int32,L3::Int32)
    uL0=L0%UInt32; uL1=L1%UInt32; uL2=L2%UInt32; uL3=L3%UInt32
    xnx=trx; xny=try_; xnz=trz; done=!valid; ok_s=false; tol_d=tol*dsq_my; it=Int32(0)
    while it<=maxiter
        CUDA.vote_any_sync(0xffffffff,!done) || break
        xcx=CUDA.shfl_sync(0xffffffff,xnx,uL0); xcy=CUDA.shfl_sync(0xffffffff,xny,uL0); xcz=CUDA.shfl_sync(0xffffffff,xnz,uL0)
        dm_x=xcx-xnx; dm_y=xcy-xny; dm_z=xcz-xnz
        r2_m=fma(dm_x,dm_x,fma(dm_y,dm_y,dm_z*dm_z))
        e_m=abs(r2_m-dsq_my)
        st_m=(Int32(isfinite(e_m))<<Int32(1)) | Int32(e_m<=tol_d)
        st_all=CUDA.shfl_sync(0xffffffff,st_m,uL1) & CUDA.shfl_sync(0xffffffff,st_m,uL2) & CUDA.shfl_sync(0xffffffff,st_m,uL3)
        fin_all=(st_all & Int32(2))!=Int32(0); conv_all=(st_all & Int32(1))!=Int32(0)
        if !done
            if !fin_all || (it==maxiter && !conv_all)
                done=true; ok_s=false
            elseif conv_all
                done=true; ok_s=true
            end
        end
        CUDA.vote_any_sync(0xffffffff,!done) || break
        rhs_m=0.5f0*(dsq_my-r2_m)
        ms1=(sub==Int32(1) ? (wc+w_my) : wc)*fma(dm_x,b1x,fma(dm_y,b1y,dm_z*b1z))
        ms2=(sub==Int32(2) ? (wc+w_my) : wc)*fma(dm_x,b2x,fma(dm_y,b2y,dm_z*b2z))
        ms3=(sub==Int32(3) ? (wc+w_my) : wc)*fma(dm_x,b3x,fma(dm_y,b3y,dm_z*b3z))
        lam_my,ok3=_cc_warp_solve3(ms1,ms2,ms3,rhs_m,L1,L2,L3,sub)
        lam1_c=CUDA.shfl_sync(0xffffffff,lam_my,uL1)
        lam2_c=CUDA.shfl_sync(0xffffffff,lam_my,uL2)
        lam3_c=CUDA.shfl_sync(0xffffffff,lam_my,uL3)
        if !done
            if !ok3
                done=true; ok_s=false
            elseif sub==Int32(0)
                xnx=fma(wc,fma(lam3_c,b3x,fma(lam2_c,b2x,lam1_c*b1x)),xnx)
                xny=fma(wc,fma(lam3_c,b3y,fma(lam2_c,b2y,lam1_c*b1y)),xny)
                xnz=fma(wc,fma(lam3_c,b3z,fma(lam2_c,b2z,lam1_c*b1z)),xnz)
            else
                xnx=fma(-(w_my*lam_my),bx,xnx); xny=fma(-(w_my*lam_my),by,xny); xnz=fma(-(w_my*lam_my),bz,xnz)
            end
        end
        it+=Int32(1)
    end
    return xnx,xny,xnz,ok_s
end

@inline function _cc_vv_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,ref0,pref0,posq_cfg,bath_id,sbox,
                                    tb2::Float32,tp2::Float32,j::Int32,s0_j,im_my::Float32,
                                    ocx::Float32,ocy::Float32,ocz::Float32,
                                    ohx,ohy,ohz,xnx,xny,xnz,trx,try_,trz,
                                    du_abs_x::Float32,du_abs_y::Float32,du_abs_z::Float32,
                                    vhx::Float32,vhy::Float32,vhz::Float32,inv_dt_ff::RWC.FloatFloat,inv_dt::Float32,
                                    rb::Float32,rp::Float32,bad::Bool,
                                    ::Val{DF64},::Val{CSVR},::Val{UNWRAP},::Val{FIXED},::Val{PACK_POSQ},::Val{CHARGED}) where {DF64,CSVR,UNWRAP,FIXED,PACK_POSQ,CHARGED}
    Lx=@inbounds sbox[1]; Ly=@inbounds sbox[2]; Lz=@inbounds sbox[3]
    iLx=@inbounds sbox[4]; iLy=@inbounds sbox[5]; iLz=@inbounds sbox[6]
    p1=DF64 ? CC._mic_inv(Float32(RWC.FloatFloat(ocx)+xnx),Lx,iLx) : CC._mic_inv(ocx+xnx,Lx,iLx)
    p2=DF64 ? CC._mic_inv(Float32(RWC.FloatFloat(ocy)+xny),Ly,iLy) : CC._mic_inv(ocy+xny,Ly,iLy)
    p3=DF64 ? CC._mic_inv(Float32(RWC.FloatFloat(ocz)+xnz),Lz,iLz) : CC._mic_inv(ocz+xnz,Lz,iLz)
    if DF64
        # Exact identity: trx = ohx + dt*vhx => vhx + (xnx - trx)/dt == (xnx - ohx)/dt
        # Frees trx/try_/trz (6 regs) & vhx/vhy/vhz (3 regs) from being live across SHAKE!
        dux=xnx-ohx; duy=xny-ohy; duz=xnz-ohz
        vnx=Float32(dux*inv_dt_ff); vny=Float32(duy*inv_dt_ff); vnz=Float32(duz*inv_dt_ff)
    else
        dx=xnx-trx; dy=xny-try_; dz=xnz-trz
        vnx=fma(dx,inv_dt,vhx); vny=fma(dy,inv_dt,vhy); vnz=fma(dz,inv_dt,vhz)
    end
    ek=0.0; nc=0.0
    @inbounds begin
        rx[j]=p1; ry[j]=p2; rz[j]=p3
        vx[j]=vnx; vy[j]=vny; vz[j]=vnz
        _rw_pack_posq_s0!(posq_cfg,j,s0_j,p1,p2,p3,Lx,Ly,Lz,iLx,iLy,iLz,Val(PACK_POSQ),Val(CHARGED))
        if UNWRAP
            TU=eltype(unwrap[1])
            if DF64
                unwrap[1][j]+=TU(xnx-ohx); unwrap[2][j]+=TU(xny-ohy); unwrap[3][j]+=TU(xnz-ohz)
            else
                unwrap[1][j]+=TU(du_abs_x)+TU(xnx-trx); unwrap[2][j]+=TU(du_abs_y)+TU(xny-try_); unwrap[3][j]+=TU(du_abs_z)+TU(xnz-trz)
            end
        end
        if CSVR && Int(CUDA.Const(bath_id)[j])>0
            ek=Float64(_half_mass_from_inv(im_my)*fma(vnx,vnx,fma(vny,vny,vnz*vnz)))
            nc=1.0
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
    return ek,nc,rb,rp,bad
end

@inline function _cc_vv_warp_body!(state,topo,dsqs,invm,status,free_ids,free_imass,im_arr,scalar_im::Float32,
                                   r,v,f,unwrap,geom,ctrl,thermo,flags,ref0,pref0,posq_cfg,
                                   tb2::Float32,tp2::Float32,counts_w::NTuple{9,Int32},
                                   ::Val{DO_B2},::Val{CSVR},::Val{PER_MASS},::Val{UNWRAP},::Val{FIXED},
                                   ::Val{PACK_POSQ},::Val{CHARGED}) where {DO_B2,CSVR,PER_MASS,UNWRAP,FIXED,PACK_POSQ,CHARGED}
    _rw_fc_abort_guard!(state,f) && return nothing
    DF64=eltype(dsqs[1])===RWC.FloatFloat
    c_idx=CUDA.Const(topo[1]); h1=CUDA.Const(topo[2]); h2=CUDA.Const(topo[3]); h3=CUDA.Const(topo[4])
    d1_sq=DF64 ? dsqs[1] : CUDA.Const(dsqs[1]); d2_sq=DF64 ? dsqs[2] : CUDA.Const(dsqs[2]); d3_sq=DF64 ? dsqs[3] : CUDA.Const(dsqs[3])
    inv_mc=DF64 ? invm[1] : CUDA.Const(invm[1]); inv_mh1=DF64 ? invm[2] : CUDA.Const(invm[2]); inv_mh2=DF64 ? invm[3] : CUDA.Const(invm[3]); inv_mh3=DF64 ? invm[4] : CUDA.Const(invm[4])
    rx,ry,rz=r; vx,vy,vz=v
    f_ro=_rw_force_ro(f)
    free_ids_c=CUDA.Const(free_ids); free_im_c=CUDA.Const(free_imass); im_c=CUDA.Const(im_arr)
    tol,maxiter,dtT,dt_ff,inv_dt_ff,inv_dt=ctrl
    bath_id,scale_arr,kacc,nacc=thermo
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
    s_prev=(DO_B2 && CSVR) ? Float32(@inbounds scale_arr[1]) : 1.0f0
    ek=0.0; nc=0.0; rb=0.0f0; rp=0.0f0; bad=false
    z_ff=RWC.FloatFloat(0.0f0,0.0f0); one_ff=RWC.FloatFloat(1.0f0,0.0f0)

    if warp_global<w1
        @inbounds begin
            g=lane>>Int32(1); sub=lane & Int32(1)
            L0=(g<<Int32(1))+Int32(1); L1=L0+Int32(1); uL0=L0%UInt32; uL1=L1%UInt32
            idx=warp_global*Int32(16)+g; valid=idx<n1
            i=valid ? (s1+idx) : Int32(1)
            j=Int32(1); s0_j=_rw_init_slot(f_ro); im_my=scalar_im
            w_hi=1.0f0; w_lo=0.0f0; dsq_hi=0.01f0; dsq_lo=0.0f0
            rx_j=0.0f0; ry_j=0.0f0; rz_j=0.0f0; vx_j=0.0f0; vy_j=0.0f0; vz_j=0.0f0; fx_j=0.0f0; fy_j=0.0f0; fz_j=0.0f0
            if valid
                if sub==Int32(0)
                    j=c_idx[i]; wt=inv_mc[i]; w_hi=DF64 ? wt.hi : wt; w_lo=DF64 ? wt.lo : 0.0f0
                else
                    j=h1[i]; wt=inv_mh1[i]; w_hi=DF64 ? wt.hi : wt; w_lo=DF64 ? wt.lo : 0.0f0
                    dtmp=d1_sq[i]; dsq_hi=DF64 ? dtmp.hi : dtmp; dsq_lo=DF64 ? dtmp.lo : 0.0f0
                end
                im_my=PER_MASS ? im_c[j] : scalar_im
                rx_j=rx[j]; ry_j=ry[j]; rz_j=rz[j]; vx_j=vx[j]; vy_j=vy[j]; vz_j=vz[j]
                fx_j,fy_j,fz_j,s0_j=_rw_load_force_slot!(Float32,f_ro,j,Val(false))
            end
            w_my=DF64 ? RWC.FloatFloat(w_hi,w_lo) : w_hi
            dsq_my=DF64 ? RWC.FloatFloat(dsq_hi,dsq_lo) : dsq_hi
            ocx=CUDA.shfl_sync(0xffffffff,rx_j,uL0); ocy=CUDA.shfl_sync(0xffffffff,ry_j,uL0); ocz=CUDA.shfl_sync(0xffffffff,rz_j,uL0)
            wc=DF64 ? RWC.shfl_ff(w_my,L0) : CUDA.shfl_sync(0xffffffff,w_my,uL0)
            ohx=DF64 ? (sub==Int32(0) ? z_ff : _rw_mic_ff(rx_j,ocx,Lx,iLx)) : (sub==Int32(0) ? 0.0f0 : CC._mic_inv(rx_j-ocx,Lx,iLx))
            ohy=DF64 ? (sub==Int32(0) ? z_ff : _rw_mic_ff(ry_j,ocy,Ly,iLy)) : (sub==Int32(0) ? 0.0f0 : CC._mic_inv(ry_j-ocy,Ly,iLy))
            ohz=DF64 ? (sub==Int32(0) ? z_ff : _rw_mic_ff(rz_j,ocz,Lz,iLz)) : (sub==Int32(0) ? 0.0f0 : CC._mic_inv(rz_j-ocz,Lz,iLz))
            bx=-ohx; by=-ohy; bz=-ohz
            ci=(DO_B2 ? dtT : hT)*im_my
            vhx=fma(ci,fx_j,s_prev*vx_j); vhy=fma(ci,fy_j,s_prev*vy_j); vhz=fma(ci,fz_j,s_prev*vz_j)
            duax=0.0f0; duay=0.0f0; duaz=0.0f0
            if DF64
                b2_my=RWC.ff_dot3(bx,by,bz,bx,by,bz)
                trx=ohx+dt_ff*RWC.FloatFloat(vhx,0.0f0); try_=ohy+dt_ff*RWC.FloatFloat(vhy,0.0f0); trz=ohz+dt_ff*RWC.FloatFloat(vhz,0.0f0)
                xnx,xny,xnz,ok_s=_cc_warp_shake1_df64(trx,try_,trz,bx,by,bz,b2_my,wc,w_my,dsq_my,sub,L0,L1)
            else
                txa=fma(dtT,vhx,rx_j); tya=fma(dtT,vhy,ry_j); tza=fma(dtT,vhz,rz_j)
                duax=txa-rx_j; duay=tya-ry_j; duaz=tza-rz_j
                trx=ohx+CC._mic_inv(_rw_wrap_box(txa,Lx,iLx)-rx_j,Lx,iLx)
                try_=ohy+CC._mic_inv(_rw_wrap_box(tya,Ly,iLy)-ry_j,Ly,iLy)
                trz=ohz+CC._mic_inv(_rw_wrap_box(tza,Lz,iLz)-rz_j,Lz,iLz)
                b2_my=fma(bx,bx,fma(by,by,bz*bz))
                b1x=CUDA.shfl_sync(0xffffffff,bx,uL1); b1y=CUDA.shfl_sync(0xffffffff,by,uL1); b1z=CUDA.shfl_sync(0xffffffff,bz,uL1)
                tcx=CUDA.shfl_sync(0xffffffff,trx,uL0); tcy=CUDA.shfl_sync(0xffffffff,try_,uL0); tcz=CUDA.shfl_sync(0xffffffff,trz,uL0)
                d0x=tcx-trx; d0y=tcy-try_; d0z=tcz-trz
                p_s=fma(d0x,bx,fma(d0y,by,d0z*bz)); q_s=fma(d0x,d0x,fma(d0y,d0y,d0z*d0z))-dsq_my
                disc=fma(p_s,p_s,-(b2_my*q_s))
                ok_s1=isfinite(disc) & (disc>=0.0f0) & (p_s>0.0f0) & (b2_my>0.0f0)
                lam1=ok_s1 ? ((-q_s/(p_s+Base.sqrt_llvm(ok_s1 ? disc : 0.0f0)))/(wc+w_my)) : 0.0f0
                ok_s=CUDA.shfl_sync(0xffffffff,Int32(ok_s1 & isfinite(lam1)),uL1)!=Int32(0)
                lam1_c=CUDA.shfl_sync(0xffffffff,lam1,uL1)
                xnx=sub==Int32(0) ? fma(wc*lam1_c,b1x,trx) : fma(-(w_my*lam1),bx,trx)
                xny=sub==Int32(0) ? fma(wc*lam1_c,b1y,try_) : fma(-(w_my*lam1),by,try_)
                xnz=sub==Int32(0) ? fma(wc*lam1_c,b1z,trz) : fma(-(w_my*lam1),bz,trz)
            end
            if valid
                if sub==Int32(0)
                    status[i]=ok_s ? Int32(0) : Int32(1)
                    ok_s || _rw_latch!(state)
                end
                if ok_s
                    ek,nc,rb,rp,bad=_cc_vv_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,ref0,pref0,posq_cfg,bath_id,sbox,
                        tb2,tp2,j,s0_j,im_my,ocx,ocy,ocz,ohx,ohy,ohz,xnx,xny,xnz,trx,try_,trz,
                        duax,duay,duaz,vhx,vhy,vhz,inv_dt_ff,inv_dt,rb,rp,bad,
                        Val(DF64),Val(CSVR),Val(UNWRAP),Val(FIXED),Val(PACK_POSQ),Val(CHARGED))
                end
            end
        end
    elseif warp_global<w1+w2
        @inbounds begin
            active=lane<Int32(30); g=active ? ((lane*Int32(11))>>Int32(5)) : Int32(0); sub=active ? (lane-Int32(3)*g) : Int32(0)
            L0=active ? (Int32(3)*g+Int32(1)) : Int32(1); L1=L0+Int32(1); L2=L0+Int32(2)
            uL0=L0%UInt32; uL1=L1%UInt32; uL2=L2%UInt32
            idx=(warp_global-w1)*Int32(10)+g; valid=active & (idx<n2)
            i=valid ? (s2+idx) : Int32(1)
            j=Int32(1); s0_j=_rw_init_slot(f_ro); im_my=scalar_im
            w_hi=1.0f0; w_lo=0.0f0; dsq_hi=0.01f0; dsq_lo=0.0f0
            rx_j=0.0f0; ry_j=0.0f0; rz_j=0.0f0; vx_j=0.0f0; vy_j=0.0f0; vz_j=0.0f0; fx_j=0.0f0; fy_j=0.0f0; fz_j=0.0f0
            if valid
                if sub==Int32(0)
                    j=c_idx[i]; wt=inv_mc[i]; w_hi=DF64 ? wt.hi : wt; w_lo=DF64 ? wt.lo : 0.0f0
                elseif sub==Int32(1)
                    j=h1[i]; wt=inv_mh1[i]; w_hi=DF64 ? wt.hi : wt; w_lo=DF64 ? wt.lo : 0.0f0
                    dtmp=d1_sq[i]; dsq_hi=DF64 ? dtmp.hi : dtmp; dsq_lo=DF64 ? dtmp.lo : 0.0f0
                else
                    j=h2[i]; wt=inv_mh2[i]; w_hi=DF64 ? wt.hi : wt; w_lo=DF64 ? wt.lo : 0.0f0
                    dtmp=d2_sq[i]; dsq_hi=DF64 ? dtmp.hi : dtmp; dsq_lo=DF64 ? dtmp.lo : 0.0f0
                end
                im_my=PER_MASS ? im_c[j] : scalar_im
                rx_j=rx[j]; ry_j=ry[j]; rz_j=rz[j]; vx_j=vx[j]; vy_j=vy[j]; vz_j=vz[j]
                fx_j,fy_j,fz_j,s0_j=_rw_load_force_slot!(Float32,f_ro,j,Val(false))
            end
            w_my=DF64 ? RWC.FloatFloat(w_hi,w_lo) : w_hi
            dsq_my=DF64 ? RWC.FloatFloat(dsq_hi,dsq_lo) : dsq_hi
            ocx=CUDA.shfl_sync(0xffffffff,rx_j,uL0); ocy=CUDA.shfl_sync(0xffffffff,ry_j,uL0); ocz=CUDA.shfl_sync(0xffffffff,rz_j,uL0)
            wc=DF64 ? RWC.shfl_ff(w_my,L0) : CUDA.shfl_sync(0xffffffff,w_my,uL0)
            ohx=DF64 ? (sub==Int32(0) ? z_ff : _rw_mic_ff(rx_j,ocx,Lx,iLx)) : (sub==Int32(0) ? 0.0f0 : CC._mic_inv(rx_j-ocx,Lx,iLx))
            ohy=DF64 ? (sub==Int32(0) ? z_ff : _rw_mic_ff(ry_j,ocy,Ly,iLy)) : (sub==Int32(0) ? 0.0f0 : CC._mic_inv(ry_j-ocy,Ly,iLy))
            ohz=DF64 ? (sub==Int32(0) ? z_ff : _rw_mic_ff(rz_j,ocz,Lz,iLz)) : (sub==Int32(0) ? 0.0f0 : CC._mic_inv(rz_j-ocz,Lz,iLz))
            bx=-ohx; by=-ohy; bz=-ohz
            ci=(DO_B2 ? dtT : hT)*im_my
            vhx=fma(ci,fx_j,s_prev*vx_j); vhy=fma(ci,fy_j,s_prev*vy_j); vhz=fma(ci,fz_j,s_prev*vz_j)
            duax=0.0f0; duay=0.0f0; duaz=0.0f0
            if DF64
                trx=ohx+dt_ff*RWC.FloatFloat(vhx,0.0f0); try_=ohy+dt_ff*RWC.FloatFloat(vhy,0.0f0); trz=ohz+dt_ff*RWC.FloatFloat(vhz,0.0f0)
                xnx,xny,xnz,ok_s=_cc_warp_shake2_df64(trx,try_,trz,bx,by,bz,wc,w_my,dsq_my,tol,maxiter,valid,true,sub,L0,L1,L2)
            else
                txa=fma(dtT,vhx,rx_j); tya=fma(dtT,vhy,ry_j); tza=fma(dtT,vhz,rz_j)
                duax=txa-rx_j; duay=tya-ry_j; duaz=tza-rz_j
                trx=ohx+CC._mic_inv(_rw_wrap_box(txa,Lx,iLx)-rx_j,Lx,iLx)
                try_=ohy+CC._mic_inv(_rw_wrap_box(tya,Ly,iLy)-ry_j,Ly,iLy)
                trz=ohz+CC._mic_inv(_rw_wrap_box(tza,Lz,iLz)-rz_j,Lz,iLz)
                b1x=CUDA.shfl_sync(0xffffffff,bx,uL1); b1y=CUDA.shfl_sync(0xffffffff,by,uL1); b1z=CUDA.shfl_sync(0xffffffff,bz,uL1)
                b2x=CUDA.shfl_sync(0xffffffff,bx,uL2); b2y=CUDA.shfl_sync(0xffffffff,by,uL2); b2z=CUDA.shfl_sync(0xffffffff,bz,uL2)
                xnx,xny,xnz,ok_s=_cc_vv_shake2_f32(trx,try_,trz,bx,by,bz,b1x,b1y,b1z,b2x,b2y,b2z,wc,w_my,dsq_my,tol,maxiter,valid,sub,uL0,uL1,uL2)
            end
            if valid
                if sub==Int32(0)
                    status[i]=ok_s ? Int32(0) : Int32(1)
                    ok_s || _rw_latch!(state)
                end
                if ok_s
                    ek,nc,rb,rp,bad=_cc_vv_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,ref0,pref0,posq_cfg,bath_id,sbox,
                        tb2,tp2,j,s0_j,im_my,ocx,ocy,ocz,ohx,ohy,ohz,xnx,xny,xnz,trx,try_,trz,
                        duax,duay,duaz,vhx,vhy,vhz,inv_dt_ff,inv_dt,rb,rp,bad,
                        Val(DF64),Val(CSVR),Val(UNWRAP),Val(FIXED),Val(PACK_POSQ),Val(CHARGED))
                end
            end
        end
    elseif warp_global<w1+w2+w3
        @inbounds begin
            g=lane>>Int32(2); sub=lane & Int32(3)
            L0=(g<<Int32(2))+Int32(1); L1=L0+Int32(1); L2=L0+Int32(2); L3=L0+Int32(3)
            uL0=L0%UInt32; uL1=L1%UInt32; uL2=L2%UInt32; uL3=L3%UInt32
            idx=(warp_global-w1-w2)*Int32(8)+g; valid=idx<n3
            i=valid ? (s3+idx) : Int32(1)
            j=Int32(1); s0_j=_rw_init_slot(f_ro); im_my=scalar_im
            w_hi=1.0f0; w_lo=0.0f0; dsq_hi=0.01f0; dsq_lo=0.0f0
            rx_j=0.0f0; ry_j=0.0f0; rz_j=0.0f0; vx_j=0.0f0; vy_j=0.0f0; vz_j=0.0f0; fx_j=0.0f0; fy_j=0.0f0; fz_j=0.0f0
            if valid
                if sub==Int32(0)
                    j=c_idx[i]; wt=inv_mc[i]; w_hi=DF64 ? wt.hi : wt; w_lo=DF64 ? wt.lo : 0.0f0
                elseif sub==Int32(1)
                    j=h1[i]; wt=inv_mh1[i]; w_hi=DF64 ? wt.hi : wt; w_lo=DF64 ? wt.lo : 0.0f0
                    dtmp=d1_sq[i]; dsq_hi=DF64 ? dtmp.hi : dtmp; dsq_lo=DF64 ? dtmp.lo : 0.0f0
                elseif sub==Int32(2)
                    j=h2[i]; wt=inv_mh2[i]; w_hi=DF64 ? wt.hi : wt; w_lo=DF64 ? wt.lo : 0.0f0
                    dtmp=d2_sq[i]; dsq_hi=DF64 ? dtmp.hi : dtmp; dsq_lo=DF64 ? dtmp.lo : 0.0f0
                else
                    j=h3[i]; wt=inv_mh3[i]; w_hi=DF64 ? wt.hi : wt; w_lo=DF64 ? wt.lo : 0.0f0
                    dtmp=d3_sq[i]; dsq_hi=DF64 ? dtmp.hi : dtmp; dsq_lo=DF64 ? dtmp.lo : 0.0f0
                end
                im_my=PER_MASS ? im_c[j] : scalar_im
                rx_j=rx[j]; ry_j=ry[j]; rz_j=rz[j]; vx_j=vx[j]; vy_j=vy[j]; vz_j=vz[j]
                fx_j,fy_j,fz_j,s0_j=_rw_load_force_slot!(Float32,f_ro,j,Val(false))
            end
            w_my=DF64 ? RWC.FloatFloat(w_hi,w_lo) : w_hi
            dsq_my=DF64 ? RWC.FloatFloat(dsq_hi,dsq_lo) : dsq_hi
            ocx=CUDA.shfl_sync(0xffffffff,rx_j,uL0); ocy=CUDA.shfl_sync(0xffffffff,ry_j,uL0); ocz=CUDA.shfl_sync(0xffffffff,rz_j,uL0)
            wc=DF64 ? RWC.shfl_ff(w_my,L0) : CUDA.shfl_sync(0xffffffff,w_my,uL0)
            ohx=DF64 ? (sub==Int32(0) ? z_ff : _rw_mic_ff(rx_j,ocx,Lx,iLx)) : (sub==Int32(0) ? 0.0f0 : CC._mic_inv(rx_j-ocx,Lx,iLx))
            ohy=DF64 ? (sub==Int32(0) ? z_ff : _rw_mic_ff(ry_j,ocy,Ly,iLy)) : (sub==Int32(0) ? 0.0f0 : CC._mic_inv(ry_j-ocy,Ly,iLy))
            ohz=DF64 ? (sub==Int32(0) ? z_ff : _rw_mic_ff(rz_j,ocz,Lz,iLz)) : (sub==Int32(0) ? 0.0f0 : CC._mic_inv(rz_j-ocz,Lz,iLz))
            bx=-ohx; by=-ohy; bz=-ohz
            ci=(DO_B2 ? dtT : hT)*im_my
            vhx=fma(ci,fx_j,s_prev*vx_j); vhy=fma(ci,fy_j,s_prev*vy_j); vhz=fma(ci,fz_j,s_prev*vz_j)
            duax=0.0f0; duay=0.0f0; duaz=0.0f0
            if DF64
                trx=ohx+dt_ff*RWC.FloatFloat(vhx,0.0f0); try_=ohy+dt_ff*RWC.FloatFloat(vhy,0.0f0); trz=ohz+dt_ff*RWC.FloatFloat(vhz,0.0f0)
                xnx,xny,xnz,ok_s=_cc_warp_shake3_df64(trx,try_,trz,bx,by,bz,wc,w_my,dsq_my,tol,maxiter,valid,true,sub,L0,L1,L2,L3)
            else
                txa=fma(dtT,vhx,rx_j); tya=fma(dtT,vhy,ry_j); tza=fma(dtT,vhz,rz_j)
                duax=txa-rx_j; duay=tya-ry_j; duaz=tza-rz_j
                trx=ohx+CC._mic_inv(_rw_wrap_box(txa,Lx,iLx)-rx_j,Lx,iLx)
                try_=ohy+CC._mic_inv(_rw_wrap_box(tya,Ly,iLy)-ry_j,Ly,iLy)
                trz=ohz+CC._mic_inv(_rw_wrap_box(tza,Lz,iLz)-rz_j,Lz,iLz)
                b1x=CUDA.shfl_sync(0xffffffff,bx,uL1); b1y=CUDA.shfl_sync(0xffffffff,by,uL1); b1z=CUDA.shfl_sync(0xffffffff,bz,uL1)
                b2x=CUDA.shfl_sync(0xffffffff,bx,uL2); b2y=CUDA.shfl_sync(0xffffffff,by,uL2); b2z=CUDA.shfl_sync(0xffffffff,bz,uL2)
                b3x=CUDA.shfl_sync(0xffffffff,bx,uL3); b3y=CUDA.shfl_sync(0xffffffff,by,uL3); b3z=CUDA.shfl_sync(0xffffffff,bz,uL3)
                xnx,xny,xnz,ok_s=_cc_vv_shake3_f32(trx,try_,trz,bx,by,bz,b1x,b1y,b1z,b2x,b2y,b2z,b3x,b3y,b3z,wc,w_my,dsq_my,tol,maxiter,valid,sub,L0,L1,L2,L3)
            end
            if valid
                if sub==Int32(0)
                    status[i]=ok_s ? Int32(0) : Int32(1)
                    ok_s || _rw_latch!(state)
                end
                if ok_s
                    ek,nc,rb,rp,bad=_cc_vv_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,ref0,pref0,posq_cfg,bath_id,sbox,
                        tb2,tp2,j,s0_j,im_my,ocx,ocy,ocz,ohx,ohy,ohz,xnx,xny,xnz,trx,try_,trz,
                        duax,duay,duaz,vhx,vhy,vhz,inv_dt_ff,inv_dt,rb,rp,bad,
                        Val(DF64),Val(CSVR),Val(UNWRAP),Val(FIXED),Val(PACK_POSQ),Val(CHARGED))
                end
            end
        end
    else
        idx=(warp_global-w1-w2-w3)*Int32(32)+lane+Int32(1)
        if idx<=length(free_ids_c)%Int32
            @inbounds begin
                j=free_ids_c[idx]; imj=free_im_c[idx]; ci=hT*imj
                fx_j,fy_j,fz_j,s0_j=_rw_load_force_slot!(Float32,f_ro,j,Val(false))
                if DO_B2
                    ux=fma(ci,fx_j,s_prev*vx[j]); uy=fma(ci,fy_j,s_prev*vy[j]); uz=fma(ci,fz_j,s_prev*vz[j])
                    vhx=fma(ci,fx_j,ux); vhy=fma(ci,fy_j,uy); vhz=fma(ci,fz_j,uz)
                else
                    vhx=fma(ci,fx_j,vx[j]); vhy=fma(ci,fy_j,vy[j]); vhz=fma(ci,fz_j,vz[j])
                end
                dpx=dtT*vhx; dpy=dtT*vhy; dpz=dtT*vhz
                px=_rw_wrap_box(rx[j]+dpx,Lx,iLx); py=_rw_wrap_box(ry[j]+dpy,Ly,iLy); pz=_rw_wrap_box(rz[j]+dpz,Lz,iLz)
                rx[j]=px; ry[j]=py; rz[j]=pz; vx[j]=vhx; vy[j]=vhy; vz[j]=vhz
                _rw_pack_posq_s0!(posq_cfg,j,s0_j,px,py,pz,Lx,Ly,Lz,iLx,iLy,iLz,Val(PACK_POSQ),Val(CHARGED))
                if UNWRAP
                    TU=eltype(unwrap[1])
                    unwrap[1][j]+=TU(dpx); unwrap[2][j]+=TU(dpy); unwrap[3][j]+=TU(dpz)
                end
                if CSVR && Int(CUDA.Const(bath_id)[j])>0
                    ek=Float64(_half_mass_from_inv(imj)*fma(vhx,vhx,fma(vhy,vhy,vhz*vhz)))
                    nc=1.0
                end
                if FIXED
                    bad=!(isfinite(px) & isfinite(py) & isfinite(pz))
                else
                    rx0,ry0,rz0=ref0; px0,py0,pz0=pref0
                    d1=ClusterPairs._mic(px-rx0[j],Lx); d2=ClusterPairs._mic(py-ry0[j],Ly); d3=ClusterPairs._mic(pz-rz0[j],Lz)
                    rt=ClusterPairs._ratio(d1*d1+d2*d2+d3*d3,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                    d1=ClusterPairs._mic(px-px0[j],Lx); d2=ClusterPairs._mic(py-py0[j],Ly); d3=ClusterPairs._mic(pz-pz0[j],Lz)
                    rp=max(rp,Float32(ClusterPairs._ratio(d1*d1+d2*d2+d3*d3,tp2)))
                end
            end
        end
    end
    _reduce_flags_T!(state,flags,rb,rp,bad,lane,Val(FIXED))
    if CSVR
        sd=CuStaticSharedArray(Float64,2)
        e=_rw_block_sum(ek,sd,1)
        n=_rw_block_sum(nc,sd,2)
        if threadIdx().x==1 && n>0
            Definitions.@red kacc[1]+=e
            Definitions.@red nacc[1]+=unsafe_trunc(Int32,n)
        end
    end
    return nothing
end

function _cc_vv_fused_step_warp_kernel!(state,topo,dsqs,invm,status,free_ids,free_imass,im_arr,scalar_im::Float32,
                                        r,v,f,unwrap,geom,ctrl,thermo,flags,ref0,pref0,posq_cfg,
                                        tb2::Float32,tp2::Float32,counts_w::NTuple{9,Int32},
                                        csvr::Val,pm::Val,unw::Val,fix::Val,pq::Val,chg::Val)
    return _cc_vv_warp_body!(state,topo,dsqs,invm,status,free_ids,free_imass,im_arr,scalar_im,
                             r,v,f,unwrap,geom,ctrl,thermo,flags,ref0,pref0,posq_cfg,tb2,tp2,counts_w,
                             Val(true),csvr,pm,unw,fix,pq,chg)
end

function _cc_vv_drift_warp_kernel!(state,topo,dsqs,invm,status,free_ids,free_imass,im_arr,scalar_im::Float32,
                                   r,v,f,unwrap,geom,ctrl,thermo,flags,ref0,pref0,posq_cfg,
                                   tb2::Float32,tp2::Float32,counts_w::NTuple{9,Int32},
                                   csvr::Val,pm::Val,unw::Val,fix::Val,pq::Val,chg::Val)
    return _cc_vv_warp_body!(state,topo,dsqs,invm,status,free_ids,free_imass,im_arr,scalar_im,
                             r,v,f,unwrap,geom,ctrl,thermo,flags,ref0,pref0,posq_cfg,tb2,tp2,counts_w,
                             Val(false),csvr,pm,unw,fix,pq,chg)
end

function _rw_solute_csvr_kick_kernel!(solute_ids,solute_imass,v,f,scale_arr,dt::T) where {T}
    vx,vy,vz=v; fx,fy,fz=f
    idx=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    idx>length(solute_ids) && return nothing
    @inbounds begin
        j=solute_ids[idx]
        s=scale_arr[1]
        ci=(dt*T(0.5))*solute_imass[idx]
        vx[j]=muladd(ci,fx[j],s*vx[j]); vy[j]=muladd(ci,fy[j],s*vy[j]); vz[j]=muladd(ci,fz[j],s*vz[j])
    end
    return nothing
end

function _rw_solute_csvr_measure_kernel!(solute_ids,solute_imass,v,Ekin,bath_id,kfull,nfull,::Val{REPORT}) where {REPORT}
    vx,vy,vz=v
    idx=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    ek=0.0; nc=0.0
    if idx<=length(solute_ids)
        @inbounds begin
            j=solute_ids[idx]
            ux=vx[j]; uy=vy[j]; uz=vz[j]
            e=_half_mass_from_inv(solute_imass[idx])*muladd(ux,ux,muladd(uy,uy,uz*uz))
            Ekin[j]=e
            if REPORT && Int(CUDA.Const(bath_id)[j])>0
                ek=Float64(e); nc=1.0
            end
        end
    end
    if REPORT
        sd=CuStaticSharedArray(Float64,2)
        e=_rw_block_sum(ek,sd,1)
        nb=_rw_block_sum(nc,sd,2)
        if threadIdx().x==1 && nb>0
            Definitions.@red kfull[1]+=e
            Definitions.@red nfull[1]+=unsafe_trunc(Int32,nb)
        end
    end
    return nothing
end

function enqueue_cc_vv_step!(run,cc::ConstraintClustersFeature;do_b2::Bool=true,launch::Bool=true,
                             pack_posq::Bool=false,scatter::Int=0)
    cws=cc.ws; s=cws.stars
    rw=_rw_feature(run)
    free_ids,free_imass=_solute_free_atoms(rw.solute_ids,rw.solute_imass,cc)
    s1,n1=CC.star_range(s,1); s2,n2=CC.star_range(s,2); s3,n3=CC.star_range(s,3)
    nfree=length(free_ids)
    w1=cld(n1,16); w2=cld(n2,10); w3=cld(n3,8); wfree=cld(nfree,32)
    tw=w1+w2+w3+wfree
    tw==0 && return nothing
    T=eltype(run.r[1]); Tf=force_eltype(run); ws=run.neighbors; eng=run.cluster.eng; th=run.thermostat
    csvr=th isa CSVRData
    lflags,lref0,lpref0,tb2,tp2,lfixed=_rw_list_args(T,eng)
    u=_rw_unwrap(run); un=u===nothing ? run.r : u
    f_arg=scatter==0 ? _rw_scatter_force_arg(run,Val(0)) : (scatter==1 ? _rw_scatter_force_arg(run,Val(1)) : (scatter==2 ? _rw_scatter_force_arg(run,Val(2)) : _rw_scatter_force_arg(run,Val(3))))
    bid,sc_arr,kacc,nacc=csvr ? (th.bath_id,th.scale,th.kacc,th.nacc) : (cws.status,run.r[1],lflags,cws.status)
    mi=findfirst(f->f isa MassFeature,run.features)
    per_mass=mi!==nothing
    im_arr=per_mass ? run.features[mi].im : run.r[1]
    posq_cfg,charged=_rw_posq_cfg(run,pack_posq)
    counts_w=(Int32(s1),Int32(n1),Int32(s2),Int32(n2),Int32(s3),Int32(n3),Int32(w1),Int32(w2),Int32(w3))
    if T===Float64 && Tf===Float32
        dt64=Float64(run.dt); inv_dt64=inv(dt64)
        dsqs_w=CC.star_dsq_ff(s); invm_w=CC.star_invm_ff(s)
        tol_w=max(Float32(cws.tolerance),1.0f-13)
        ctrl_w=(tol_w,cws.maxiter,RWC.FloatFloat(dt64),RWC.FloatFloat(0.5*dt64),RWC.FloatFloat(inv_dt64),dt64)
        args=(ws.state,CC.star_topo(s),dsqs_w,invm_w,cws.status,free_ids,free_imass,im_arr,inv(Float64(run.mass)),
              run.r,run.v,f_arg,un,ws.geom,ctrl_w,(bid,sc_arr,kacc,nacc),lflags,
              lref0,lpref0,posq_cfg,Float64(tb2),Float64(tp2),counts_w,
              Val(csvr),Val(per_mass),Val(u!==nothing),Val(lfixed),Val(pack_posq),Val(charged))
        wk=do_b2 ? _cc_vv_fused_step_mixed_warp_kernel! : _cc_vv_drift_mixed_warp_kernel!
        k=@cuda launch=false maxregs=RW_DF64_MAXREGS NL._device_if_valid!(ws.state,wk,args...)
        if launch
            thr,bl=_cc_warp_launch_cfg(k,tw)
            k(ws.state,wk,args...;threads=thr,blocks=bl)
        end
        return nothing
    end
    dtT=Float32(run.dt); dt64=Float64(dtT); inv_dt64=inv(dt64)
    use_df64=(_cc_mode(T,cws,Tf)===:df64)
    dsqs_w=use_df64 ? CC.star_dsq_ff(s) : CC.star_dsq32(s)
    invm_w=use_df64 ? CC.star_invm_ff(s) : CC.star_invm32(s)
    tol_w=use_df64 ? max(Float32(cws.tolerance),1.0f-11) : max(Float32(cws.tolerance),8.0f0*eps(Float32))
    ctrl_w=(tol_w,cws.maxiter,dtT,RWC.FloatFloat(dt64),RWC.FloatFloat(inv_dt64),Float32(inv_dt64))
    scalar_im=inv(Float32(run.mass))
    args=(ws.state,CC.star_topo(s),dsqs_w,invm_w,cws.status,free_ids,free_imass,im_arr,scalar_im,
          run.r,run.v,f_arg,un,ws.geom,ctrl_w,(bid,sc_arr,kacc,nacc),lflags,
          lref0,lpref0,posq_cfg,Float32(tb2),Float32(tp2),counts_w,
          Val(csvr),Val(per_mass),Val(u!==nothing),Val(lfixed),Val(pack_posq),Val(charged))
    wk=do_b2 ? _cc_vv_fused_step_warp_kernel! : _cc_vv_drift_warp_kernel!
    k=use_df64 ? (@cuda launch=false maxregs=RW_DF64_MAXREGS NL._device_if_valid!(ws.state,wk,args...)) :
                 (@cuda launch=false NL._device_if_valid!(ws.state,wk,args...))
    if launch
        thr,bl=_cc_warp_launch_cfg(k,tw)
        k(ws.state,wk,args...;threads=thr,blocks=bl)
    end
    return nothing
end

function enqueue_cc_csvr_kick!(run,cc::ConstraintClustersFeature;launch::Bool=true,advance::Bool=false,
                               report::Bool=true,emit_report::Bool=true)
    rw=_rw_feature(run); ws=run.neighbors; th=run.thermostat::CSVRData
    nsol=length(rw.solute_ids)
    a0=(rw.solute_ids,rw.solute_imass,run.v,run.f,th.scale,eltype(run.r[1])(run.dt))
    k0=@cuda launch=false NL._device_if_valid!(ws.state,_rw_solute_csvr_kick_kernel!,a0...)
    do_rep=report && emit_report
    wm=(advance && !do_rep) ? NL._device_if_valid_advance! : NL._device_if_valid!
    am=(rw.solute_ids,rw.solute_imass,run.v,th.Ekin,th.bath_id,th.kfull,th.nfull,Val(report))
    km=@cuda launch=false wm(ws.state,_rw_solute_csvr_measure_kernel!,am...)
    ar=(th.kfull,th.nfull,th.kinetic)
    wr=advance ? NL._device_if_valid_advance! : NL._device_if_valid!
    kr=@cuda launch=false wr(ws.state,_csvr_report_kernel!,ar...)
    if !launch
        _rattle_clusters!(run,cc;save_ref=true,launch=false)
        return advance
    end
    if nsol>0
        k0(ws.state,_rw_solute_csvr_kick_kernel!,a0...;threads=128,blocks=cld(nsol,128))
        _rattle_clusters!(run,cc;save_ref=true,launch=true)
        km(ws.state,_rw_solute_csvr_measure_kernel!,am...;threads=128,blocks=cld(nsol,128))
    end
    do_rep && kr(ws.state,_csvr_report_kernel!,ar...;threads=32,blocks=1)
    return advance
end

include("MixedDF64ClusterVVKernels.jl")
