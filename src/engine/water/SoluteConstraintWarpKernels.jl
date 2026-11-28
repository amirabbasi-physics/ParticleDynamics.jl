# Included in ParticleDynamics.DeviceEngine. 1-atom-per-lane warp-cooperative
# Float32 star-cluster + free solute constrained-BAOAB kernels (zero dependency
# on `RigidWaterConstraints` / `RigidWaterFeature`):
#   - k=1: 2 lanes/star (16 stars/warp, 100% lane utilization)
#   - k=2: 3 lanes/star (10 stars/warp, lane < 30)
#   - k=3: 4 lanes/star ( 8 stars/warp, 100% lane utilization)
#   - free: 1 lane/atom (32 atoms/warp, 100% lane utilization)
# Projects velocities onto the cotangent space at r_n after B2 (when DO_B2),
# after B1, and after O before A1+A2+SHAKE. ~56-64 regs, 0 B spills.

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

@inline function _cc_warp_rattle1(ux0::Float32,uy0::Float32,uz0::Float32,
                                  bx::Float32,by::Float32,bz::Float32,
                                  b1x::Float32,b1y::Float32,b1z::Float32,
                                  wc::Float32,w_my::Float32,denom::Float32,ok1::Bool,
                                  sub::Int32,L0::Int32,L1::Int32)
    ucx=CUDA.shfl_sync(0xffffffff,ux0,L0); ucy=CUDA.shfl_sync(0xffffffff,uy0,L0); ucz=CUDA.shfl_sync(0xffffffff,uz0,L0)
    rhs1=-fma(bx,ucx-ux0,fma(by,ucy-uy0,bz*(ucz-uz0)))
    mu1=ok1 ? (rhs1/denom) : 0.0f0
    ok_r=CUDA.shfl_sync(0xffffffff,Int32(ok1 & isfinite(mu1)),L1)!=Int32(0)
    mu1_c=CUDA.shfl_sync(0xffffffff,mu1,L1)
    ux=sub==Int32(0) ? fma(wc*mu1_c,b1x,ux0) : fma(-(w_my*mu1),bx,ux0)
    uy=sub==Int32(0) ? fma(wc*mu1_c,b1y,uy0) : fma(-(w_my*mu1),by,uy0)
    uz=sub==Int32(0) ? fma(wc*mu1_c,b1z,uz0) : fma(-(w_my*mu1),bz,uz0)
    return ux,uy,uz,ok_r
end

@inline function _cc_warp_rattle2(ux0::Float32,uy0::Float32,uz0::Float32,
                                  bx::Float32,by::Float32,bz::Float32,
                                  b1x::Float32,b1y::Float32,b1z::Float32,
                                  b2x::Float32,b2y::Float32,b2z::Float32,
                                  wc::Float32,w_my::Float32,
                                  a11::Float32,a12::Float32,a22::Float32,
                                  sub::Int32,L0::Int32,L1::Int32,L2::Int32)
    ucx=CUDA.shfl_sync(0xffffffff,ux0,L0); ucy=CUDA.shfl_sync(0xffffffff,uy0,L0); ucz=CUDA.shfl_sync(0xffffffff,uz0,L0)
    rhs_r=-fma(bx,ucx-ux0,fma(by,ucy-uy0,bz*(ucz-uz0)))
    r1=CUDA.shfl_sync(0xffffffff,rhs_r,L1); r2=CUDA.shfl_sync(0xffffffff,rhs_r,L2)
    mu1,mu2,ok_r=CC._solve2(a11,a12,a12,a22,r1,r2)
    mu_my=sub==Int32(1) ? mu1 : mu2
    ux=sub==Int32(0) ? fma(wc,fma(mu2,b2x,mu1*b1x),ux0) : fma(-(w_my*mu_my),bx,ux0)
    uy=sub==Int32(0) ? fma(wc,fma(mu2,b2y,mu1*b1y),uy0) : fma(-(w_my*mu_my),by,uy0)
    uz=sub==Int32(0) ? fma(wc,fma(mu2,b2z,mu1*b1z),uz0) : fma(-(w_my*mu_my),bz,uz0)
    return ux,uy,uz,ok_r
end

@inline function _cc_warp_rattle3(ux0::Float32,uy0::Float32,uz0::Float32,
                                  bx::Float32,by::Float32,bz::Float32,
                                  b1x::Float32,b1y::Float32,b1z::Float32,
                                  b2x::Float32,b2y::Float32,b2z::Float32,
                                  b3x::Float32,b3y::Float32,b3z::Float32,
                                  wc::Float32,w_my::Float32,
                                  mr1::Float32,mr2::Float32,mr3::Float32,
                                  sub::Int32,L0::Int32,L1::Int32,L2::Int32,L3::Int32)
    ucx=CUDA.shfl_sync(0xffffffff,ux0,L0); ucy=CUDA.shfl_sync(0xffffffff,uy0,L0); ucz=CUDA.shfl_sync(0xffffffff,uz0,L0)
    rhs_r=-fma(bx,ucx-ux0,fma(by,ucy-uy0,bz*(ucz-uz0)))
    mu_my,ok_r=_cc_warp_solve3(mr1,mr2,mr3,rhs_r,L1,L2,L3,sub)
    mu1_c=CUDA.shfl_sync(0xffffffff,mu_my,L1)
    mu2_c=CUDA.shfl_sync(0xffffffff,mu_my,L2)
    mu3_c=CUDA.shfl_sync(0xffffffff,mu_my,L3)
    ux=sub==Int32(0) ? fma(wc,fma(mu3_c,b3x,fma(mu2_c,b2x,mu1_c*b1x)),ux0) : fma(-(w_my*mu_my),bx,ux0)
    uy=sub==Int32(0) ? fma(wc,fma(mu3_c,b3y,fma(mu2_c,b2y,mu1_c*b1y)),uy0) : fma(-(w_my*mu_my),by,uy0)
    uz=sub==Int32(0) ? fma(wc,fma(mu3_c,b3z,fma(mu2_c,b2z,mu1_c*b1z)),uz0) : fma(-(w_my*mu_my),bz,uz0)
    return ux,uy,uz,ok_r
end

@inline function _cc_warp_o_raw(v1x::Float32,v1y::Float32,v1z::Float32,
                                noise_c,cT_c,rrT_c,tags,seed::UInt64,step::UInt64,
                                j::Int32,valid::Bool)
    id=valid ? _noise_id(tags,j) : Int32(1)
    xi=philox_normals(Float32,Val(3),seed,step,id,UInt32(0))
    @inbounds begin
        s_j=valid ? noise_c[j] : 0.0f0
        c_j=valid ? cT_c[j] : 1.0f0
        rr_j=valid ? rrT_c[j] : 0.0f0
    end
    bt1=s_j*xi[1]; bt2=s_j*xi[2]; bt3=s_j*xi[3]
    return fma(c_j,v1x,rr_j*bt1),fma(c_j,v1y,rr_j*bt2),fma(c_j,v1z,rr_j*bt3),bt1,bt2,bt3
end

@inline function _cc_warp_thermo_drift!(rx_j::Float32,ry_j::Float32,rz_j::Float32,
                                        ohx::Float32,ohy::Float32,ohz::Float32,
                                        v1x::Float32,v1y::Float32,v1z::Float32,
                                        v2x::Float32,v2y::Float32,v2z::Float32,
                                        fx_j::Float32,fy_j::Float32,fz_j::Float32,
                                        bt1::Float32,bt2::Float32,bt3::Float32,
                                        du_b2::Float32,hT::Float32,inv_dt::Float32,
                                        Lx::Float32,Ly::Float32,Lz::Float32,
                                        iLx::Float32,iLy::Float32,iLz::Float32,
                                        gamma_c,dq,dU,j::Int32,valid::Bool,ok_r::Bool,unwrap,
                                        ::Val{DO_B2},::Val{UNWRAP},::Val{TRACK}) where {DO_B2,UNWRAP,TRACK}
    if TRACK && valid && ok_r
        @inbounds begin
            du_b1=fma(v1x,fx_j,fma(v1y,fy_j,v1z*fz_j))
            dU[j]=DO_B2 ? ((dU[j]+du_b2)+du_b1) : (dU[j]+du_b1)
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
    return trx,try_,trz
end

@inline function _cc_warp_store_atom!(rx,ry,rz,vx,vy,vz,unwrap,ref0,pref0,posq_cfg,
                                      Lx::Float32,Ly::Float32,Lz::Float32,iLx::Float32,iLy::Float32,iLz::Float32,
                                      tb2::Float32,tp2::Float32,j::Int32,s0_j,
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
        _rw_pack_posq_s0!(posq_cfg,j,s0_j,p1,p2,p3,Lx,Ly,Lz,iLx,iLy,iLz,Val(PACK_POSQ),Val(CHARGED))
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

@inline function _cc_baoab_warp_body!(state,topo,dsqs,invm,status,free_ids,free_imass,im_arr,scalar_im::Float32,
                                      r,v,f,unwrap,geom,ctrl,lcfg_cc,flags,ref0,pref0,posq_cfg,
                                      tb2::Float32,tp2::Float32,counts_w::NTuple{9,Int32},
                                      ::Val{DO_B2},::Val{PER_MASS},::Val{UNWRAP},::Val{FIXED},::Val{TRACK},
                                      ::Val{PACK_POSQ},::Val{CHARGED}) where {DO_B2,PER_MASS,UNWRAP,FIXED,TRACK,PACK_POSQ,CHARGED}
    c_idx=CUDA.Const(topo[1]); h1=CUDA.Const(topo[2]); h2=CUDA.Const(topo[3]); h3=CUDA.Const(topo[4])
    d1_sq=CUDA.Const(dsqs[1]); d2_sq=CUDA.Const(dsqs[2]); d3_sq=CUDA.Const(dsqs[3])
    inv_mc=CUDA.Const(invm[1]); inv_mh1=CUDA.Const(invm[2]); inv_mh2=CUDA.Const(invm[3]); inv_mh3=CUDA.Const(invm[4])
    rx,ry,rz=r; vx,vy,vz=v
    f_ro=_rw_force_ro(f)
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
            j=Int32(1); s0_j=_rw_init_slot(f_ro); w_my=1.0f0; dsq_my=0.01f0; im_my=scalar_im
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
                fx_j,fy_j,fz_j,s0_j=_rw_load_force_slot!(Float32,f_ro,j,Val(false))
            end
            ocx=CUDA.shfl_sync(0xffffffff,rx_j,L0); ocy=CUDA.shfl_sync(0xffffffff,ry_j,L0); ocz=CUDA.shfl_sync(0xffffffff,rz_j,L0)
            wc=CUDA.shfl_sync(0xffffffff,w_my,L0)
            ohx=sub==Int32(0) ? 0.0f0 : CC._mic_inv(rx_j-ocx,Lx,iLx)
            ohy=sub==Int32(0) ? 0.0f0 : CC._mic_inv(ry_j-ocy,Ly,iLy)
            ohz=sub==Int32(0) ? 0.0f0 : CC._mic_inv(rz_j-ocz,Lz,iLz)
            bx=-ohx; by=-ohy; bz=-ohz
            b2_my=fma(bx,bx,fma(by,by,bz*bz))
            denom=(wc+w_my)*b2_my
            ok1=isfinite(denom) & (denom>0.0f0)
            b1x=CUDA.shfl_sync(0xffffffff,bx,L1); b1y=CUDA.shfl_sync(0xffffffff,by,L1); b1z=CUDA.shfl_sync(0xffffffff,bz,L1)
            ci=hT*im_my
            if DO_B2
                ux0=fma(ci,fx_j,vx_j); uy0=fma(ci,fy_j,vy_j); uz0=fma(ci,fz_j,vz_j)
                du_b2=TRACK ? fma(ux0,fx_j,fma(uy0,fy_j,uz0*fz_j)) : 0.0f0
                ux,uy,uz,ok_r0=_cc_warp_rattle1(ux0,uy0,uz0,bx,by,bz,b1x,b1y,b1z,wc,w_my,denom,ok1,sub,L0,L1)
            else
                ux=vx_j; uy=vy_j; uz=vz_j; du_b2=0.0f0; ok_r0=true
            end
            # B1 + RATTLE(r_n)
            v1x0=fma(ci,fx_j,ux); v1y0=fma(ci,fy_j,uy); v1z0=fma(ci,fz_j,uz)
            v1x,v1y,v1z,ok_r1=_cc_warp_rattle1(v1x0,v1y0,v1z0,bx,by,bz,b1x,b1y,b1z,wc,w_my,denom,ok1,sub,L0,L1)
            # O + RATTLE(r_n)
            v2x0,v2y0,v2z0,bt1,bt2,bt3=_cc_warp_o_raw(v1x,v1y,v1z,noise_c,cT_c,rrT_c,tags,seed,step,j,valid)
            v2x,v2y,v2z,ok_r2=_cc_warp_rattle1(v2x0,v2y0,v2z0,bx,by,bz,b1x,b1y,b1z,wc,w_my,denom,ok1,sub,L0,L1)
            ok_r=ok_r0 & ok_r1 & ok_r2
            # dU/dq + A1 + A2
            trx,try_,trz=_cc_warp_thermo_drift!(rx_j,ry_j,rz_j,ohx,ohy,ohz,v1x,v1y,v1z,v2x,v2y,v2z,
                fx_j,fy_j,fz_j,bt1,bt2,bt3,du_b2,hT,inv_dt,Lx,Ly,Lz,iLx,iLy,iLz,gamma_c,dq,dU,
                j,valid,ok_r,unwrap,Val(DO_B2),Val(UNWRAP),Val(TRACK))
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
                        Lx,Ly,Lz,iLx,iLy,iLz,tb2,tp2,j,s0_j,ocx,ocy,ocz,xnx,xny,xnz,trx,try_,trz,v2x,v2y,v2z,inv_dt,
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
            j=Int32(1); s0_j=_rw_init_slot(f_ro); w_my=1.0f0; dsq_my=0.01f0; im_my=scalar_im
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
                fx_j,fy_j,fz_j,s0_j=_rw_load_force_slot!(Float32,f_ro,j,Val(false))
            end
            ocx=CUDA.shfl_sync(0xffffffff,rx_j,L0); ocy=CUDA.shfl_sync(0xffffffff,ry_j,L0); ocz=CUDA.shfl_sync(0xffffffff,rz_j,L0)
            wc=CUDA.shfl_sync(0xffffffff,w_my,L0)
            ohx=sub==Int32(0) ? 0.0f0 : CC._mic_inv(rx_j-ocx,Lx,iLx)
            ohy=sub==Int32(0) ? 0.0f0 : CC._mic_inv(ry_j-ocy,Ly,iLy)
            ohz=sub==Int32(0) ? 0.0f0 : CC._mic_inv(rz_j-ocz,Lz,iLz)
            bx=-ohx; by=-ohy; bz=-ohz
            b2_my=fma(bx,bx,fma(by,by,bz*bz))
            b1x=CUDA.shfl_sync(0xffffffff,bx,L1); b1y=CUDA.shfl_sync(0xffffffff,by,L1); b1z=CUDA.shfl_sync(0xffffffff,bz,L1)
            b2x=CUDA.shfl_sync(0xffffffff,bx,L2); b2y=CUDA.shfl_sync(0xffffffff,by,L2); b2z=CUDA.shfl_sync(0xffffffff,bz,L2)
            a11=(wc+CUDA.shfl_sync(0xffffffff,w_my,L1))*CUDA.shfl_sync(0xffffffff,b2_my,L1)
            a22=(wc+CUDA.shfl_sync(0xffffffff,w_my,L2))*CUDA.shfl_sync(0xffffffff,b2_my,L2)
            a12=wc*fma(b1x,b2x,fma(b1y,b2y,b1z*b2z))
            ci=hT*im_my
            if DO_B2
                ux0=fma(ci,fx_j,vx_j); uy0=fma(ci,fy_j,vy_j); uz0=fma(ci,fz_j,vz_j)
                du_b2=TRACK ? fma(ux0,fx_j,fma(uy0,fy_j,uz0*fz_j)) : 0.0f0
                ux,uy,uz,ok_r0=_cc_warp_rattle2(ux0,uy0,uz0,bx,by,bz,b1x,b1y,b1z,b2x,b2y,b2z,wc,w_my,a11,a12,a22,sub,L0,L1,L2)
            else
                ux=vx_j; uy=vy_j; uz=vz_j; du_b2=0.0f0; ok_r0=true
            end
            # B1 + RATTLE(r_n)
            v1x0=fma(ci,fx_j,ux); v1y0=fma(ci,fy_j,uy); v1z0=fma(ci,fz_j,uz)
            v1x,v1y,v1z,ok_r1=_cc_warp_rattle2(v1x0,v1y0,v1z0,bx,by,bz,b1x,b1y,b1z,b2x,b2y,b2z,wc,w_my,a11,a12,a22,sub,L0,L1,L2)
            # O + RATTLE(r_n)
            v2x0,v2y0,v2z0,bt1,bt2,bt3=_cc_warp_o_raw(v1x,v1y,v1z,noise_c,cT_c,rrT_c,tags,seed,step,j,valid)
            v2x,v2y,v2z,ok_r2=_cc_warp_rattle2(v2x0,v2y0,v2z0,bx,by,bz,b1x,b1y,b1z,b2x,b2y,b2z,wc,w_my,a11,a12,a22,sub,L0,L1,L2)
            ok_r=ok_r0 & ok_r1 & ok_r2
            # dU/dq + A1 + A2
            trx,try_,trz=_cc_warp_thermo_drift!(rx_j,ry_j,rz_j,ohx,ohy,ohz,v1x,v1y,v1z,v2x,v2y,v2z,
                fx_j,fy_j,fz_j,bt1,bt2,bt3,du_b2,hT,inv_dt,Lx,Ly,Lz,iLx,iLy,iLz,gamma_c,dq,dU,
                j,valid,ok_r,unwrap,Val(DO_B2),Val(UNWRAP),Val(TRACK))
            # Coupled 2x2 Newton-SHAKE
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
                st_m=(Int32(isfinite(e_m))<<Int32(1)) | Int32(e_m<=tol_d)
                st_all=CUDA.shfl_sync(0xffffffff,st_m,L1) & CUDA.shfl_sync(0xffffffff,st_m,L2)
                fin_all=(st_all & Int32(2))!=Int32(0)
                conv_all=(st_all & Int32(1))!=Int32(0)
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
                        Lx,Ly,Lz,iLx,iLy,iLz,tb2,tp2,j,s0_j,ocx,ocy,ocz,xnx,xny,xnz,trx,try_,trz,v2x,v2y,v2z,inv_dt,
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
            j=Int32(1); s0_j=_rw_init_slot(f_ro); w_my=1.0f0; dsq_my=0.01f0; im_my=scalar_im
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
                fx_j,fy_j,fz_j,s0_j=_rw_load_force_slot!(Float32,f_ro,j,Val(false))
            end
            ocx=CUDA.shfl_sync(0xffffffff,rx_j,L0); ocy=CUDA.shfl_sync(0xffffffff,ry_j,L0); ocz=CUDA.shfl_sync(0xffffffff,rz_j,L0)
            wc=CUDA.shfl_sync(0xffffffff,w_my,L0)
            ohx=sub==Int32(0) ? 0.0f0 : CC._mic_inv(rx_j-ocx,Lx,iLx)
            ohy=sub==Int32(0) ? 0.0f0 : CC._mic_inv(ry_j-ocy,Ly,iLy)
            ohz=sub==Int32(0) ? 0.0f0 : CC._mic_inv(rz_j-ocz,Lz,iLz)
            bx=-ohx; by=-ohy; bz=-ohz
            b1x=CUDA.shfl_sync(0xffffffff,bx,L1); b1y=CUDA.shfl_sync(0xffffffff,by,L1); b1z=CUDA.shfl_sync(0xffffffff,bz,L1)
            b2x=CUDA.shfl_sync(0xffffffff,bx,L2); b2y=CUDA.shfl_sync(0xffffffff,by,L2); b2z=CUDA.shfl_sync(0xffffffff,bz,L2)
            b3x=CUDA.shfl_sync(0xffffffff,bx,L3); b3y=CUDA.shfl_sync(0xffffffff,by,L3); b3z=CUDA.shfl_sync(0xffffffff,bz,L3)
            mr1=(sub==Int32(1) ? (wc+w_my) : wc)*fma(bx,b1x,fma(by,b1y,bz*b1z))
            mr2=(sub==Int32(2) ? (wc+w_my) : wc)*fma(bx,b2x,fma(by,b2y,bz*b2z))
            mr3=(sub==Int32(3) ? (wc+w_my) : wc)*fma(bx,b3x,fma(by,b3y,bz*b3z))
            ci=hT*im_my
            if DO_B2
                ux0=fma(ci,fx_j,vx_j); uy0=fma(ci,fy_j,vy_j); uz0=fma(ci,fz_j,vz_j)
                du_b2=TRACK ? fma(ux0,fx_j,fma(uy0,fy_j,uz0*fz_j)) : 0.0f0
                ux,uy,uz,ok_r0=_cc_warp_rattle3(ux0,uy0,uz0,bx,by,bz,b1x,b1y,b1z,b2x,b2y,b2z,b3x,b3y,b3z,wc,w_my,mr1,mr2,mr3,sub,L0,L1,L2,L3)
            else
                ux=vx_j; uy=vy_j; uz=vz_j; du_b2=0.0f0; ok_r0=true
            end
            # B1 + RATTLE(r_n)
            v1x0=fma(ci,fx_j,ux); v1y0=fma(ci,fy_j,uy); v1z0=fma(ci,fz_j,uz)
            v1x,v1y,v1z,ok_r1=_cc_warp_rattle3(v1x0,v1y0,v1z0,bx,by,bz,b1x,b1y,b1z,b2x,b2y,b2z,b3x,b3y,b3z,wc,w_my,mr1,mr2,mr3,sub,L0,L1,L2,L3)
            # O + RATTLE(r_n)
            v2x0,v2y0,v2z0,bt1,bt2,bt3=_cc_warp_o_raw(v1x,v1y,v1z,noise_c,cT_c,rrT_c,tags,seed,step,j,valid)
            v2x,v2y,v2z,ok_r2=_cc_warp_rattle3(v2x0,v2y0,v2z0,bx,by,bz,b1x,b1y,b1z,b2x,b2y,b2z,b3x,b3y,b3z,wc,w_my,mr1,mr2,mr3,sub,L0,L1,L2,L3)
            ok_r=ok_r0 & ok_r1 & ok_r2
            # dU/dq + A1 + A2
            trx,try_,trz=_cc_warp_thermo_drift!(rx_j,ry_j,rz_j,ohx,ohy,ohz,v1x,v1y,v1z,v2x,v2y,v2z,
                fx_j,fy_j,fz_j,bt1,bt2,bt3,du_b2,hT,inv_dt,Lx,Ly,Lz,iLx,iLy,iLz,gamma_c,dq,dU,
                j,valid,ok_r,unwrap,Val(DO_B2),Val(UNWRAP),Val(TRACK))
            # Coupled 3x3 Newton-SHAKE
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
                st_m=(Int32(isfinite(e_m))<<Int32(1)) | Int32(e_m<=tol_d)
                st_all=CUDA.shfl_sync(0xffffffff,st_m,L1) & CUDA.shfl_sync(0xffffffff,st_m,L2) & CUDA.shfl_sync(0xffffffff,st_m,L3)
                fin_all=(st_all & Int32(2))!=Int32(0)
                conv_all=(st_all & Int32(1))!=Int32(0)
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
                        Lx,Ly,Lz,iLx,iLy,iLz,tb2,tp2,j,s0_j,ocx,ocy,ocz,xnx,xny,xnz,trx,try_,trz,v2x,v2y,v2z,inv_dt,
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
                fx_j,fy_j,fz_j,s0_j=_rw_load_force_slot!(Float32,f_ro,j,Val(false))
                if DO_B2
                    ux=fma(ci,fx_j,vx[j]); uy=fma(ci,fy_j,vy[j]); uz=fma(ci,fz_j,vz[j])
                    du_b2=TRACK ? fma(ux,fx_j,fma(uy,fy_j,uz*fz_j)) : 0.0f0
                else
                    ux=vx[j]; uy=vy[j]; uz=vz[j]; du_b2=0.0f0
                end
                v1x=fma(ci,fx_j,ux); v1y=fma(ci,fy_j,uy); v1z=fma(ci,fz_j,uz)
                du_b1=TRACK ? fma(v1x,fx_j,fma(v1y,fy_j,v1z*fz_j)) : 0.0f0
                xi=philox_normals(Float32,Val(3),seed,step,_noise_id(tags,j),UInt32(0))
                s_j=noise_c[j]; c_j=cT_c[j]; rr_j=rrT_c[j]
                bt1=s_j*xi[1]; bt2=s_j*xi[2]; bt3=s_j*xi[3]
                v2x=fma(c_j,v1x,rr_j*bt1); v2y=fma(c_j,v1y,rr_j*bt2); v2z=fma(c_j,v1z,rr_j*bt3)
                if TRACK
                    dU[j]=DO_B2 ? ((dU[j]+du_b2)+du_b1) : (dU[j]+du_b1)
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
                _rw_pack_posq_s0!(posq_cfg,j,s0_j,p1,p2,p3,Lx,Ly,Lz,iLx,iLy,iLz,Val(PACK_POSQ),Val(CHARGED))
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

function _cc_baoab_fused_step_warp_kernel!(state,topo,dsqs,invm,status,free_ids,free_imass,im_arr,scalar_im::Float32,
                                           r,v,f,unwrap,geom,ctrl,lcfg_cc,flags,ref0,pref0,posq_cfg,
                                           tb2::Float32,tp2::Float32,counts_w::NTuple{9,Int32},
                                           ::Val{PER_MASS},::Val{UNWRAP},::Val{FIXED},::Val{TRACK},
                                           ::Val{PACK_POSQ},::Val{CHARGED}) where {PER_MASS,UNWRAP,FIXED,TRACK,PACK_POSQ,CHARGED}
    return _cc_baoab_warp_body!(state,topo,dsqs,invm,status,free_ids,free_imass,im_arr,scalar_im,
        r,v,f,unwrap,geom,ctrl,lcfg_cc,flags,ref0,pref0,posq_cfg,tb2,tp2,counts_w,
        Val(true),Val(PER_MASS),Val(UNWRAP),Val(FIXED),Val(TRACK),Val(PACK_POSQ),Val(CHARGED))
end

function _cc_baoab_drift_warp_kernel!(state,topo,dsqs,invm,status,free_ids,free_imass,im_arr,scalar_im::Float32,
                                      r,v,f,unwrap,geom,ctrl,lcfg_cc,flags,ref0,pref0,posq_cfg,
                                      tb2::Float32,tp2::Float32,counts_w::NTuple{9,Int32},
                                      ::Val{PER_MASS},::Val{UNWRAP},::Val{FIXED},::Val{TRACK},
                                      ::Val{PACK_POSQ},::Val{CHARGED}) where {PER_MASS,UNWRAP,FIXED,TRACK,PACK_POSQ,CHARGED}
    return _cc_baoab_warp_body!(state,topo,dsqs,invm,status,free_ids,free_imass,im_arr,scalar_im,
        r,v,f,unwrap,geom,ctrl,lcfg_cc,flags,ref0,pref0,posq_cfg,tb2,tp2,counts_w,
        Val(false),Val(PER_MASS),Val(UNWRAP),Val(FIXED),Val(TRACK),Val(PACK_POSQ),Val(CHARGED))
end
