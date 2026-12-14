# Included in ParticleDynamics.DeviceEngine. 3-lane warp-cooperative FloatFloat
# (`:df64`) per-step rigid-water drift & kick kernels (10 waters per 32-lane warp,
# lane < 30, sub ∈ {0,1,2} = {O, H1, H2}; optional warp-aligned solute warps).

@inline function _rw_drift_df64_kernel!(state,atoms,status,solute_ids,solute_imass,r,v,f,unwrap,geom,dfcfg,thermo,flags,
                                ref0,pref0,posq_cfg,tb2::Float32,tp2::Float32,
                                ::Val{CSVR},::Val{UNWRAP},::Val{FIXED},::Val{SOLUTE},
                                ::Val{PACK_POSQ},::Val{CHARGED},::Val{DF64}=Val(true)) where {CSVR,UNWRAP,FIXED,SOLUTE,PACK_POSQ,CHARGED,DF64}
    _rw_fc_abort_guard!(state,f) && return nothing
    rx,ry,rz=r; vx,vy,vz=v
    f_ro=_rw_force_ro(f)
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
            uL0=L0%UInt32
            w=warp_global*Int32(10)+w_in_warp+Int32(1)
            valid=active & (w<=nw)
            j=Int32(1); s0_j=_rw_init_slot(f_ro)
            rx_j=0.0f0; ry_j=0.0f0; rz_j=0.0f0
            vx_j=0.0f0; vy_j=0.0f0; vz_j=0.0f0
            fx_j=0.0f0; fy_j=0.0f0; fz_j=0.0f0
            if valid
                ids=atoms_c[w]
                j=sub==Int32(0) ? ids[1] : (sub==Int32(1) ? ids[2] : ids[3])
                rx_j=rx[j]; ry_j=ry[j]; rz_j=rz[j]
                vx_j=vx[j]; vy_j=vy[j]; vz_j=vz[j]
                fx_j,fy_j,fz_j,s0_j=_rw_load_force_slot!(Float32,f_ro,j,Val(false))
            end
            ox=CUDA.shfl_sync(0xffffffff,rx_j,uL0)
            oy=CUDA.shfl_sync(0xffffffff,ry_j,uL0)
            oz=CUDA.shfl_sync(0xffffffff,rz_j,uL0)
            hw32=(0.5f0*dtT)*(sub==Int32(0) ? sc_df.wO.hi : sc_df.wH.hi)
            vhx=muladd(hw32,fx_j,vx_j); vhy=muladd(hw32,fy_j,vy_j); vhz=muladd(hw32,fz_j,vz_j)
            oldx=_rw_local_old(rx_j,ox,sbox[1],sbox[4],sub,Val(DF64))
            oldy=_rw_local_old(ry_j,oy,sbox[2],sbox[5],sub,Val(DF64))
            oldz=_rw_local_old(rz_j,oz,sbox[3],sbox[6],sub,Val(DF64))
            p1_raw,p2_raw,p3_raw,du1,du2,du3,dxx,dxy,dxz,ok=_rw_settle_vv_step(
                ox,oy,oz,oldx,oldy,oldz,vhx,vhy,vhz,dt_df,dtT,sc_df,sub,L0,Val(DF64))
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
                    _rw_pack_posq_s0!(posq_cfg,j,s0_j,p1,p2,p3,Lx,Ly,Lz,iLx,iLy,iLz,Val(PACK_POSQ),Val(CHARGED))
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
                fx_j,fy_j,fz_j,s0_j=_rw_load_force_slot!(Float32,f_ro,j,Val(false))
                vhx=muladd(ci,fx_j,vx[j]); vhy=muladd(ci,fy_j,vy[j]); vhz=muladd(ci,fz_j,vz[j])
                dpx=dtT*vhx; dpy=dtT*vhy; dpz=dtT*vhz
                Lx=sbox[1]; Ly=sbox[2]; Lz=sbox[3]; iLx=sbox[4]; iLy=sbox[5]; iLz=sbox[6]
                px=_rw_wrap_box(rx[j]+dpx,Lx,iLx); py=_rw_wrap_box(ry[j]+dpy,Ly,iLy); pz=_rw_wrap_box(rz[j]+dpz,Lz,iLz)
                rx[j]=px; ry[j]=py; rz[j]=pz
                vx[j]=vhx; vy[j]=vhy; vz[j]=vhz
                _rw_pack_posq_s0!(posq_cfg,j,s0_j,px,py,pz,Lx,Ly,Lz,iLx,iLy,iLz,Val(PACK_POSQ),Val(CHARGED))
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

@inline function _rw_kick_df64_kernel!(state,atoms,status,solute_ids,solute_imass,r,v,f,geom,sc_df::RWC.SettleDF64,
                               h_df::RWC.FloatFloat,dt::Float32,thermo,::Val{CSVR},::Val{SOLUTE},::Val{DF64}=Val(true),::Val{REPORT}=Val(true)) where {CSVR,SOLUTE,DF64,REPORT}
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
            uL0=L0%UInt32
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
            ox=CUDA.shfl_sync(0xffffffff,rx_j,uL0)
            oy=CUDA.shfl_sync(0xffffffff,ry_j,uL0)
            oz=CUDA.shfl_sync(0xffffffff,rz_j,uL0)
            oldx=_rw_local_old(rx_j,ox,sbox[1],sbox[4],sub,Val(DF64))
            oldy=_rw_local_old(ry_j,oy,sbox[2],sbox[5],sub,Val(DF64))
            oldz=_rw_local_old(rz_j,oz,sbox[3],sbox[6],sub,Val(DF64))
            hw32=(0.5f0*dt)*(sub==Int32(0) ? sc_df.wO.hi : sc_df.wH.hi)
            s=CSVR ? scale[1] : 1.0f0
            ux0=muladd(hw32,fx_j,s*vx_j); uy0=muladd(hw32,fy_j,s*vy_j); uz0=muladd(hw32,fz_j,s*vz_j)
            dax,day,daz=RWC.rattle_water_warp_f32_bonds(Float32(oldx),Float32(oldy),Float32(oldz),sub,L0)
            u1,u2,u3,ok=RWC.rattle_water_warp_f32_d(dax,day,daz,ux0,uy0,uz0,sc_df,sub,L0)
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
    if CSVR && REPORT
        sd=CuStaticSharedArray(Float64,2)
        e=_rw_block_sum(ek,sd,1)
        nb=_rw_block_sum(n,sd,2)
        if threadIdx().x==1 && nb>0
            Definitions.@red kfull[1]+=e
            Definitions.@red nfull[1]+=unsafe_trunc(Int32,nb)
        end
    end
    return nothing
end

@inline function _rw_baoab_drift_df64_kernel!(state,atoms,status,solute_ids,solute_imass,r,v,f,unwrap,geom,dfcfg,lcfg,
                                      flags,ref0,pref0,posq_cfg,tb2::Float32,tp2::Float32,
                                      ::Val{UNWRAP},::Val{FIXED},::Val{SOLUTE},::Val{TRACK},::Val{UNIF_BATH},
                                      ::Val{PACK_POSQ},::Val{CHARGED},::Val{DF64}=Val(true)) where {UNWRAP,FIXED,SOLUTE,TRACK,UNIF_BATH,PACK_POSQ,CHARGED,DF64}
    _rw_fc_abort_guard!(state,f) && return nothing
    rx,ry,rz=r; vx,vy,vz=v
    f_ro=_rw_force_ro(f)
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
            uL0=L0%UInt32
            w=warp_global*Int32(10)+w_in_warp+Int32(1)
            valid=active & (w<=nw)
            j=Int32(1); s0_j=_rw_init_slot(f_ro)
            rx_j=0.0f0; ry_j=0.0f0; rz_j=0.0f0
            vx_j=0.0f0; vy_j=0.0f0; vz_j=0.0f0
            fx_j=0.0f0; fy_j=0.0f0; fz_j=0.0f0
            if valid
                ids=atoms_c[w]
                j=sub==Int32(0) ? ids[1] : (sub==Int32(1) ? ids[2] : ids[3])
                rx_j=rx[j]; ry_j=ry[j]; rz_j=rz[j]
                vx_j=vx[j]; vy_j=vy[j]; vz_j=vz[j]
                fx_j,fy_j,fz_j,s0_j=_rw_load_force_slot!(Float32,f_ro,j,Val(false))
            end
            ox=CUDA.shfl_sync(0xffffffff,rx_j,uL0)
            oy=CUDA.shfl_sync(0xffffffff,ry_j,uL0)
            oz=CUDA.shfl_sync(0xffffffff,rz_j,uL0)
            Lx=sbox[1]; Ly=sbox[2]; Lz=sbox[3]; iLx=sbox[4]; iLy=sbox[5]; iLz=sbox[6]
            oldx=_rw_local_old(rx_j,ox,Lx,iLx,sub,Val(DF64))
            oldy=_rw_local_old(ry_j,oy,Ly,iLy,sub,Val(DF64))
            oldz=_rw_local_old(rz_j,oz,Lz,iLz,sub,Val(DF64))
            # B1(t) + RATTLE(r_n): use fast Float32 RATTLE for Float32 intermediate BAOAB velocities
            # while keeping SETTLE 100% DF64 (drops live regs 96 -> <=64, 0 B spill).
            dax,day,daz=RWC.rattle_water_warp_f32_bonds(Float32(oldx),Float32(oldy),Float32(oldz),sub,L0)
            hw32=(0.5f0*dtT)*(sub==Int32(0) ? sc_df.wO.hi : sc_df.wH.hi)
            v1x0=muladd(hw32,fx_j,vx_j); v1y0=muladd(hw32,fy_j,vy_j); v1z0=muladd(hw32,fz_j,vz_j)
            v1x,v1y,v1z,ok_r1=RWC.rattle_water_warp_f32_d(dax,day,daz,v1x0,v1y0,v1z0,sc_df,sub,L0)
            if TRACK && valid && ok_r1
                dU[j]+=muladd(v1x,fx_j,muladd(v1y,fy_j,v1z*fz_j))
            end
            # O(t, DN_STEP) + RATTLE(r_n)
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
            v2x0=fma(c_my,v1x,rr_my*b1); v2y0=fma(c_my,v1y,rr_my*b2); v2z0=fma(c_my,v1z,rr_my*b3)
            v2x,v2y,v2z,ok_r2=RWC.rattle_water_warp_f32_d(dax,day,daz,v2x0,v2y0,v2z0,sc_df,sub,L0)
            ok_r=ok_r1 & ok_r2
            if TRACK && valid && ok_r
                g_my=UNIF_BATH ? (sub==Int32(0) ? wdf.gO : wdf.gH) : gamma_c[j]
                vb1=0.5f0*(v1x+v2x); vb2=0.5f0*(v1y+v2y); vb3=0.5f0*(v1z+v2z)
                vb2n=muladd(vb1,vb1,muladd(vb2,vb2,vb3*vb3))
                vbb=muladd(vb1,b1,muladd(vb2,b2,vb3*b3))
                dq[j]+=muladd(-g_my,vb2n,vbb*inv_dt_f32)
            end
            p1_raw,p2_raw,p3_raw,du1,du2,du3,dxx,dxy,dxz,ok_s=_rw_settle_baoab_step(
                ox,oy,oz,oldx,oldy,oldz,v1x,v1y,v1z,v2x,v2y,v2z,h_df,dtT,sc_df,sub,L0,Val(DF64))
            ok=ok_r & ok_s
            if valid
                if sub==Int32(0)
                    status[w]=ok ? Int32(0) : (ok_r ? Int32(1) : Int32(2))
                    ok || _rw_latch!(state)
                end
                if ok
                    p1=_rw_wrap_box(p1_raw,Lx,iLx)
                    p2=_rw_wrap_box(p2_raw,Ly,iLy)
                    p3=_rw_wrap_box(p3_raw,Lz,iLz)
                    rx[j]=p1; ry[j]=p2; rz[j]=p3
                    vx[j]=fma(dxx,inv_dt_f32,v2x); vy[j]=fma(dxy,inv_dt_f32,v2y); vz[j]=fma(dxz,inv_dt_f32,v2z)
                    _rw_pack_posq_s0!(posq_cfg,j,s0_j,p1,p2,p3,Lx,Ly,Lz,iLx,iLy,iLz,Val(PACK_POSQ),Val(CHARGED))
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
                oldT=CC.SVector{3,Float32}(rx[j],ry[j],rz[j])
                v0T=CC.SVector{3,Float32}(vx[j],vy[j],vz[j])
                fx_j,fy_j,fz_j,s0_j=_rw_load_force_slot!(Float32,f_ro,j,Val(false))
                f0T=CC.SVector{3,Float32}(fx_j,fy_j,fz_j)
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
                _rw_pack_posq_s0!(posq_cfg,j,s0_j,p1,p2,p3,Lx,Ly,Lz,iLx,iLy,iLz,Val(PACK_POSQ),Val(CHARGED))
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
    _reduce_flags_T!(state,flags,rb,rp,bad,lane,Val(FIXED))
    return nothing
end

@inline function _rw_baoab_kick_df64_kernel!(state,atoms,status,solute_ids,solute_imass,r,v,f,geom,
                                     sc_df::RWC.SettleDF64,h_df::RWC.FloatFloat,dt::Float32,dU,Ekin,
                                     ::Val{SOLUTE},::Val{WRITE_EKIN},::Val{TRACK},::Val{DF64}=Val(true)) where {SOLUTE,WRITE_EKIN,TRACK,DF64}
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
            uL0=L0%UInt32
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
            ox=CUDA.shfl_sync(0xffffffff,rx_j,uL0)
            oy=CUDA.shfl_sync(0xffffffff,ry_j,uL0)
            oz=CUDA.shfl_sync(0xffffffff,rz_j,uL0)
            oldx=_rw_local_old(rx_j,ox,sbox[1],sbox[4],sub,Val(DF64))
            oldy=_rw_local_old(ry_j,oy,sbox[2],sbox[5],sub,Val(DF64))
            oldz=_rw_local_old(rz_j,oz,sbox[3],sbox[6],sub,Val(DF64))
            hw32=(0.5f0*dt)*(sub==Int32(0) ? sc_df.wO.hi : sc_df.wH.hi)
            ux0=muladd(hw32,fx_j,vx_j); uy0=muladd(hw32,fy_j,vy_j); uz0=muladd(hw32,fz_j,vz_j)
            dax,day,daz=RWC.rattle_water_warp_f32_bonds(Float32(oldx),Float32(oldy),Float32(oldz),sub,L0)
            u1,u2,u3,ok=RWC.rattle_water_warp_f32_d(dax,day,daz,ux0,uy0,uz0,sc_df,sub,L0)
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

# ---- Hoisted 2×2 / 3×3 inverse Gram matrix projectors & mixed-precision DF64 CPU verifier ----
@inline function _cc_f32_inv_gram2(a11::Float32,a12::Float32,a22::Float32)
    det=fma(a11,a22,-(a12*a12))
    scale2=fma(a11,a11,a12*a12)*fma(a12,a12,a22*a22)
    ok=CC._det_well_conditioned(det,scale2)
    invdet=ok ? inv(det) : 0.0f0
    return a22*invdet,-(a12*invdet),a11*invdet,ok
end

@inline function _cc_warp_rattle2_invg(ux0::Float32,uy0::Float32,uz0::Float32,
                                       bx::Float32,by::Float32,bz::Float32,
                                       b1x::Float32,b1y::Float32,b1z::Float32,
                                       b2x::Float32,b2y::Float32,b2z::Float32,
                                       wc::Float32,w_my::Float32,
                                       g11::Float32,g12::Float32,g22::Float32,ok_g::Bool,
                                       sub::Int32,L0::Int32,L1::Int32,L2::Int32)
    u0=L0%UInt32; u1=L1%UInt32; u2=L2%UInt32
    ucx=CUDA.shfl_sync(0xffffffff,ux0,u0); ucy=CUDA.shfl_sync(0xffffffff,uy0,u0); ucz=CUDA.shfl_sync(0xffffffff,uz0,u0)
    rhs_r=-fma(bx,ucx-ux0,fma(by,ucy-uy0,bz*(ucz-uz0)))
    r1=CUDA.shfl_sync(0xffffffff,rhs_r,u1); r2=CUDA.shfl_sync(0xffffffff,rhs_r,u2)
    mu1=ok_g ? fma(g11,r1,g12*r2) : 0.0f0
    mu2=ok_g ? fma(g12,r1,g22*r2) : 0.0f0
    ok_r=ok_g & isfinite(mu1) & isfinite(mu2)
    mu_my=sub==Int32(1) ? mu1 : mu2
    ux=sub==Int32(0) ? fma(wc,fma(mu2,b2x,mu1*b1x),ux0) : fma(-(w_my*mu_my),bx,ux0)
    uy=sub==Int32(0) ? fma(wc,fma(mu2,b2y,mu1*b1y),uy0) : fma(-(w_my*mu_my),by,uy0)
    uz=sub==Int32(0) ? fma(wc,fma(mu2,b2z,mu1*b1z),uz0) : fma(-(w_my*mu_my),bz,uz0)
    return ux,uy,uz,ok_r
end

@inline function _cc_warp_inv_gram3_f32(m1::Float32,m2::Float32,m3::Float32,
                                        L1::Int32,L2::Int32,L3::Int32,sub::Int32)
    u1=L1%UInt32; u2=L2%UInt32; u3=L3%UInt32
    a11=CUDA.shfl_sync(0xffffffff,m1,u1); a12=CUDA.shfl_sync(0xffffffff,m2,u1); a13=CUDA.shfl_sync(0xffffffff,m3,u1)
    a21=CUDA.shfl_sync(0xffffffff,m1,u2); a22=CUDA.shfl_sync(0xffffffff,m2,u2); a23=CUDA.shfl_sync(0xffffffff,m3,u2)
    a31=CUDA.shfl_sync(0xffffffff,m1,u3); a32=CUDA.shfl_sync(0xffffffff,m2,u3); a33=CUDA.shfl_sync(0xffffffff,m3,u3)
    n_my=fma(m1,m1,fma(m2,m2,m3*m3))
    scale2=CUDA.shfl_sync(0xffffffff,n_my,u1)*CUDA.shfl_sync(0xffffffff,n_my,u2)*CUDA.shfl_sync(0xffffffff,n_my,u3)
    c23_1=fma(a22,a33,-(a32*a23)); c23_2=fma(a32,a13,-(a12*a33)); c23_3=fma(a12,a23,-(a22*a13))
    det=fma(a11,c23_1,fma(a21,c23_2,a31*c23_3))
    ok=CC._det_well_conditioned(det,scale2)
    invdet=ok ? inv(det) : 0.0f0
    if sub==Int32(1)
        return c23_1*invdet,c23_2*invdet,c23_3*invdet,ok
    elseif sub==Int32(2)
        return fma(a23,a31,-(a33*a21))*invdet,fma(a33,a11,-(a13*a31))*invdet,fma(a13,a21,-(a23*a11))*invdet,ok
    elseif sub==Int32(3)
        return fma(a21,a32,-(a31*a22))*invdet,fma(a31,a12,-(a11*a32))*invdet,fma(a11,a22,-(a21*a12))*invdet,ok
    else
        return 0.0f0,0.0f0,0.0f0,ok
    end
end

@inline function _cc_warp_rattle3_invg(ux0::Float32,uy0::Float32,uz0::Float32,
                                       bx::Float32,by::Float32,bz::Float32,
                                       b1x::Float32,b1y::Float32,b1z::Float32,
                                       b2x::Float32,b2y::Float32,b2z::Float32,
                                       b3x::Float32,b3y::Float32,b3z::Float32,
                                       wc::Float32,w_my::Float32,
                                       inv1::Float32,inv2::Float32,inv3::Float32,ok_g::Bool,
                                       sub::Int32,L0::Int32,L1::Int32,L2::Int32,L3::Int32)
    u0=L0%UInt32; u1=L1%UInt32; u2=L2%UInt32; u3=L3%UInt32
    ucx=CUDA.shfl_sync(0xffffffff,ux0,u0); ucy=CUDA.shfl_sync(0xffffffff,uy0,u0); ucz=CUDA.shfl_sync(0xffffffff,uz0,u0)
    rhs_r=-fma(bx,ucx-ux0,fma(by,ucy-uy0,bz*(ucz-uz0)))
    r1=CUDA.shfl_sync(0xffffffff,rhs_r,u1); r2=CUDA.shfl_sync(0xffffffff,rhs_r,u2); r3=CUDA.shfl_sync(0xffffffff,rhs_r,u3)
    mu_my=ok_g ? fma(inv1,r1,fma(inv2,r2,inv3*r3)) : 0.0f0
    ok_r=ok_g & (CUDA.shfl_sync(0xffffffff,Int32(isfinite(mu_my)),u1)!=Int32(0)) &
                (CUDA.shfl_sync(0xffffffff,Int32(isfinite(mu_my)),u2)!=Int32(0)) &
                (CUDA.shfl_sync(0xffffffff,Int32(isfinite(mu_my)),u3)!=Int32(0))
    mu1_c=CUDA.shfl_sync(0xffffffff,mu_my,u1); mu2_c=CUDA.shfl_sync(0xffffffff,mu_my,u2); mu3_c=CUDA.shfl_sync(0xffffffff,mu_my,u3)
    ux=sub==Int32(0) ? fma(wc,fma(mu3_c,b3x,fma(mu2_c,b2x,mu1_c*b1x)),ux0) : fma(-(w_my*mu_my),bx,ux0)
    uy=sub==Int32(0) ? fma(wc,fma(mu3_c,b3y,fma(mu2_c,b2y,mu1_c*b1y)),uy0) : fma(-(w_my*mu_my),by,uy0)
    uz=sub==Int32(0) ? fma(wc,fma(mu3_c,b3z,fma(mu2_c,b2z,mu1_c*b1z)),uz0) : fma(-(w_my*mu_my),bz,uz0)
    return ux,uy,uz,ok_r
end

function _mixed_df64_star_shake_cpu(b_ref::Vector{NTuple{3,RWC.FloatFloat}},
                                    x_tr::Vector{NTuple{3,RWC.FloatFloat}},
                                    inv_m::Vector{RWC.FloatFloat},
                                    dsq::Vector{RWC.FloatFloat};
                                    tol::Float32=1.0f-12,maxiter::Int=20)
    k=length(dsq); FF=RWC.FloatFloat; wc=inv_m[1]; wcf=wc.hi
    bf=[(b_ref[m][1].hi,b_ref[m][2].hi,b_ref[m][3].hi) for m in 1:k]
    wf=[inv_m[m+1].hi for m in 1:k]
    xf=[(x_tr[a][1].hi,x_tr[a][2].hi,x_tr[a][3].hi) for a in 1:(k+1)]
    lam_acc=zeros(Float32,k)
    for _ in 1:min(maxiter,6)
        r2f=[sum(abs2,xf[1].-xf[m+1]) for m in 1:k]
        all(m->abs(r2f[m]-dsq[m].hi)<=4.0f-6*dsq[m].hi,1:k) && break
        J=Matrix{Float32}(undef,k,k); rhs=Vector{Float32}(undef,k)
        for m in 1:k
            dm=xf[1].-xf[m+1]; rhs[m]=0.5f0*(dsq[m].hi-r2f[m])
            for n in 1:k
                J[m,n]=(m==n ? (wcf+wf[m]) : wcf)*(dm[1]*bf[n][1]+dm[2]*bf[n][2]+dm[3]*bf[n][3])
            end
        end
        dl=J\rhs; lam_acc.+=dl
        for m in 1:k
            xf[1]=xf[1].+(wcf*dl[m]).*bf[m]; xf[m+1]=xf[m+1].-(wf[m]*dl[m]).*bf[m]
        end
    end
    xn=copy(x_tr)
    for m in 1:k
        lm=FF(lam_acc[m]); lb=(lm*b_ref[m][1],lm*b_ref[m][2],lm*b_ref[m][3])
        xn[1]=(xn[1][1]+wc*lb[1],xn[1][2]+wc*lb[2],xn[1][3]+wc*lb[3])
        xn[m+1]=(xn[m+1][1]-inv_m[m+1]*lb[1],xn[m+1][2]-inv_m[m+1]*lb[2],xn[m+1][3]-inv_m[m+1]*lb[3])
    end
    polish_steps=0
    for it in 0:maxiter
        dm=[(xn[1][1]-xn[m+1][1],xn[1][2]-xn[m+1][2],xn[1][3]-xn[m+1][3]) for m in 1:k]
        r2=[RWC.ff_dot3(dm[m][1],dm[m][2],dm[m][3],dm[m][1],dm[m][2],dm[m][3]) for m in 1:k]
        all(m->abs(r2[m]-dsq[m])<=dsq[m]*tol,1:k) && return xn,true,polish_steps
        it==maxiter && return xn,false,polish_steps
        J=Matrix{Float32}(undef,k,k); rhs=Vector{Float32}(undef,k)
        for m in 1:k
            rhs[m]=Float32((dsq[m]-r2[m])*0.5f0)
            dmx,dmy,dmz=dm[m][1].hi,dm[m][2].hi,dm[m][3].hi
            for n in 1:k
                J[m,n]=(m==n ? (wcf+wf[m]) : wcf)*(dmx*bf[n][1]+dmy*bf[n][2]+dmz*bf[n][3])
            end
        end
        dl=J\rhs
        for m in 1:k
            lm=FF(dl[m]); lb=(lm*b_ref[m][1],lm*b_ref[m][2],lm*b_ref[m][3])
            xn[1]=(xn[1][1]+wc*lb[1],xn[1][2]+wc*lb[2],xn[1][3]+wc*lb[3])
            xn[m+1]=(xn[m+1][1]-inv_m[m+1]*lb[1],xn[m+1][2]-inv_m[m+1]*lb[2],xn[m+1][3]-inv_m[m+1]*lb[3])
        end
        polish_steps+=1
    end
    return xn,false,polish_steps
end
