# Included in ParticleDynamics.DeviceEngine (from InterstepFusedKernels.jl).
# Inter-step fused NVE and single-bath CSVR rigid-water (+ optional free solute)
# kernels: executes `B2(t-1) + RATTLE(t-1) + B1(t) + A(t) + SETTLE(t)` (+ CSVR
# half-step kinetic accumulation, optional Float32 `posq` packing, and displacement
# flag reduction) in a single kernel launch with deduplicated `slot_of` loads and
# 0-ULP branch-skip `_rw_mic_f32`.

function _rw_vv_fused_step_df64_kernel!(state,atoms,status,solute_ids,solute_imass,r,v,f,unwrap,geom,dfcfg,thermo,
                                        flags,ref0,pref0,posq_cfg,tb2::Float32,tp2::Float32,
                                        ::Val{CSVR},::Val{UNWRAP},::Val{FIXED},::Val{SOLUTE},
                                        ::Val{PACK_POSQ},::Val{CHARGED}) where {CSVR,UNWRAP,FIXED,SOLUTE,PACK_POSQ,CHARGED}
    rx,ry,rz=r; vx,vy,vz=v
    f_ro=_rw_force_ro(f)
    atoms_c=CUDA.Const(atoms); sids_c=CUDA.Const(solute_ids); sim_c=CUDA.Const(solute_imass)
    sc_df,_,_,_,dtT,inv_dt_f32=dfcfg
    bath_id,scale_arr,kacc,nacc=thermo
    rx0_c=CUDA.Const(ref0[1]); ry0_c=CUDA.Const(ref0[2]); rz0_c=CUDA.Const(ref0[3])
    px0_c=CUDA.Const(pref0[1]); py0_c=CUDA.Const(pref0[2]); pz0_c=CUDA.Const(pref0[3])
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
            ox=CUDA.shfl_sync(0xffffffff,rx_j,L0)
            oy=CUDA.shfl_sync(0xffffffff,ry_j,L0)
            oz=CUDA.shfl_sync(0xffffffff,rz_j,L0)
            Lx=sbox[1]; Ly=sbox[2]; Lz=sbox[3]; iLx=sbox[4]; iLy=sbox[5]; iLz=sbox[6]
            oldx32=sub==Int32(0) ? 0.0f0 : _rw_mic_f32(rx_j,ox,Lx,iLx)
            oldy32=sub==Int32(0) ? 0.0f0 : _rw_mic_f32(ry_j,oy,Ly,iLy)
            oldz32=sub==Int32(0) ? 0.0f0 : _rw_mic_f32(rz_j,oz,Lz,iLz)
            # B2(t-1) (scaled by CSVR scale[1] from step t-1 when CSVR) + RATTLE(t-1)
            hw32=(0.5f0*dtT)*(sub==Int32(0) ? sc_df.wO.hi : sc_df.wH.hi)
            s_prev=CSVR ? Float32(scale_arr[1]) : 1.0f0
            ux0=muladd(hw32,fx_j,s_prev*vx_j)
            uy0=muladd(hw32,fy_j,s_prev*vy_j)
            uz0=muladd(hw32,fz_j,s_prev*vz_j)
            u1,u2,u3,ok_r=RWC.rattle_water_warp_f32_s(oldx32,oldy32,oldz32,ux0,uy0,uz0,sc_df,sub,L0)
            # B1(t) + A(t) + SETTLE(t) using the exact same f(t) still in registers
            vhx=muladd(hw32,fx_j,u1); vhy=muladd(hw32,fy_j,u2); vhz=muladd(hw32,fz_j,u3)
            tx32=fma(dtT,vhx,oldx32); ty32=fma(dtT,vhy,oldy32); tz32=fma(dtT,vhz,oldz32)
            nx32,ny32,nz32,dxx,dxy,dxz,ok_s=RWC.settle_water_warp_f32_s(oldx32,oldy32,oldz32,tx32,ty32,tz32,sc_df,sub,L0)
            p1_raw=ox+nx32; p2_raw=oy+ny32; p3_raw=oz+nz32
            du1=nx32-oldx32; du2=ny32-oldy32; du3=nz32-oldz32
            ok=ok_r & ok_s
            if valid
                if sub==Int32(0)
                    status[w]=ok ? Int32(0) : (ok_r ? Int32(1) : Int32(2))
                    ok || _rw_latch!(state)
                end
                if ok
                    vh1=fma(dxx,inv_dt_f32,vhx); vh2=fma(dxy,inv_dt_f32,vhy); vh3=fma(dxz,inv_dt_f32,vhz)
                    p1=_rw_wrap_box(p1_raw,Lx,iLx)
                    p2=_rw_wrap_box(p2_raw,Ly,iLy)
                    p3=_rw_wrap_box(p3_raw,Lz,iLz)
                    rx[j]=p1; ry[j]=p2; rz[j]=p3
                    vx[j]=vh1; vy[j]=vh2; vz[j]=vh3
                    _rw_pack_posq_s0!(posq_cfg,j,s0_j,p1,p2,p3,Lx,Ly,Lz,iLx,iLy,iLz,Val(PACK_POSQ),Val(CHARGED))
                    if UNWRAP
                        unwrap[1][j]+=du1; unwrap[2][j]+=du2; unwrap[3][j]+=du3
                    end
                    if CSVR && Int(CUDA.Const(bath_id)[j])>0
                        hm=sub==Int32(0) ? sc_df.half_mO : sc_df.half_mH
                        ek=Float64(hm*muladd(vh1,vh1,muladd(vh2,vh2,vh3*vh3)))
                        nc=1.0
                    end
                    if FIXED
                        bad=!(isfinite(p1) & isfinite(p2) & isfinite(p3))
                    else
                        dx=ClusterPairs._mic(p1-rx0_c[j],Lx); dy=ClusterPairs._mic(p2-ry0_c[j],Ly); dz=ClusterPairs._mic(p3-rz0_c[j],Lz)
                        rt=ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                        dx=ClusterPairs._mic(p1-px0_c[j],Lx); dy=ClusterPairs._mic(p2-py0_c[j],Ly); dz=ClusterPairs._mic(p3-pz0_c[j],Lz)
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
                s_prev=CSVR ? Float32(scale_arr[1]) : 1.0f0
                ux=muladd(ci,fx_j,s_prev*vx[j]); uy=muladd(ci,fy_j,s_prev*vy[j]); uz=muladd(ci,fz_j,s_prev*vz[j])
                vhx=muladd(ci,fx_j,ux); vhy=muladd(ci,fy_j,uy); vhz=muladd(ci,fz_j,uz)
                dpx=dtT*vhx; dpy=dtT*vhy; dpz=dtT*vhz
                Lx=sbox[1]; Ly=sbox[2]; Lz=sbox[3]; iLx=sbox[4]; iLy=sbox[5]; iLz=sbox[6]
                px=_rw_wrap_box(rx[j]+dpx,Lx,iLx); py=_rw_wrap_box(ry[j]+dpy,Ly,iLy); pz=_rw_wrap_box(rz[j]+dpz,Lz,iLz)
                rx[j]=px; ry[j]=py; rz[j]=pz
                vx[j]=vhx; vy[j]=vhy; vz[j]=vhz
                _rw_pack_posq_s0!(posq_cfg,j,s0_j,px,py,pz,Lx,Ly,Lz,iLx,iLy,iLz,Val(PACK_POSQ),Val(CHARGED))
                if UNWRAP
                    unwrap[1][j]+=dpx; unwrap[2][j]+=dpy; unwrap[3][j]+=dpz
                end
                if CSVR && Int(CUDA.Const(bath_id)[j])>0
                    ek=Float64(_half_mass_from_inv(imj)*muladd(vhx,vhx,muladd(vhy,vhy,vhz*vhz)))
                    nc=1.0
                end
                if FIXED
                    bad=!(isfinite(px) & isfinite(py) & isfinite(pz))
                else
                    dx=ClusterPairs._mic(px-rx0_c[j],Lx); dy=ClusterPairs._mic(py-ry0_c[j],Ly); dz=ClusterPairs._mic(pz-rz0_c[j],Lz)
                    rt=ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                    dx=ClusterPairs._mic(px-px0_c[j],Lx); dy=ClusterPairs._mic(py-py0_c[j],Ly); dz=ClusterPairs._mic(pz-pz0_c[j],Lz)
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
            Definitions.@red nacc[1]+=Int32(n)
        end
    end
    return nothing
end

# 1-thread-per-water inter-step fused NVE / single-bath CSVR fallback for `:f32`, `:f64`,
# `Float64`, or non-uniform rigid waters.
function _rw_vv_fused_step_kernel!(state,atoms,weights,status,solute_ids,solute_imass,r,v,f,unwrap,geom,wcfg,thermo,
                                   flags,ref0,pref0,tb2::T,tp2::T,
                                   ::Val{CSVR},::Val{UNWRAP},::Val{FIXED},::Val{F64},::Val{SOLUTE},::Val{UNIFORM}) where {T,CSVR,UNWRAP,FIXED,F64,SOLUTE,UNIFORM}
    rx,ry,rz=r; vx,vy,vz=v; f_ro=_rw_force_ro(f)
    atoms_c=CUDA.Const(atoms); weights_c=CUDA.Const(weights)
    sids_c=CUDA.Const(solute_ids); sim_c=CUDA.Const(solute_imass)
    lengths2,lengths2_f64,sc,tol,maxiter,dt,dt64,inv_dt64=wcfg
    bath_id,scale_arr,kacc,nacc=thermo
    rx0_c=CUDA.Const(ref0[1]); ry0_c=CUDA.Const(ref0[2]); rz0_c=CUDA.Const(ref0[3])
    px0_c=CUDA.Const(pref0[1]); py0_c=CUDA.Const(pref0[2]); pz0_c=CUDA.Const(pref0[3])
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
    nw=length(atoms_c)
    ntotal=SOLUTE ? nw+length(sids_c) : nw
    w=(blockIdx().x-1)*blockDim().x+threadIdx().x
    ek=0.0; nc=0.0; rb=0.0f0; rp=0.0f0
    if w<=nw
        @inbounds begin
            ids=atoms_c[w]; im=weights_c[w]
            raw=RWC._load_water(rx,ry,rz,ids)
            v0=RWC._load_water(vx,vy,vz,ids); f0=_rw_load_water_force!(T,f_ro,ids)
            if F64
                box64=RWC._t3_64(box); inv_box64=(sinv[1],sinv[2],sinv[3]); im64=RWC._t3_64(im)
                raw64=RWC._w3_64(raw); origin64=raw64[1]
                old64=RWC.local_water_origin1_inv(raw64,box64,inv_box64)
                s64=CSVR ? Float64(scale_arr[1]) : 1.0
                h64=0.5*dt64
                f64_1=RWC._sv64(f0[1]); f64_2=RWC._sv64(f0[2]); f64_3=RWC._sv64(f0[3])
                u64=(s64*RWC._sv64(v0[1])+(h64*im64[1])*f64_1,
                     s64*RWC._sv64(v0[2])+(h64*im64[2])*f64_2,
                     s64*RWC._sv64(v0[3])+(h64*im64[3])*f64_3)
                u64,ok_r=RWC.rattle_water_fast(old64,u64,im64,sc,Val(UNIFORM))
                if !ok_r
                    status[w]=Int32(2)
                    _rw_latch!(state)
                else
                    vh64=(u64[1]+(h64*im64[1])*f64_1,u64[2]+(h64*im64[2])*f64_2,u64[3]+(h64*im64[3])*f64_3)
                    trial64=(old64[1]+dt64*vh64[1],old64[2]+dt64*vh64[2],old64[3]+dt64*vh64[3])
                    x64,ok_s,_=RWC.constrain_water_uniform(old64,trial64,im64,lengths2_f64,sc,Float64(tol),maxiter,Val(UNIFORM))
                    status[w]=ok_s ? Int32(0) : Int32(1)
                    if !ok_s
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
                                dx=ClusterPairs._mic(p1-rx0_c[j],box[1]); dy=ClusterPairs._mic(p2-ry0_c[j],box[2]); dz=ClusterPairs._mic(p3-rz0_c[j],box[3])
                                rt=ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                                dx=ClusterPairs._mic(p1-px0_c[j],box[1]); dy=ClusterPairs._mic(p2-py0_c[j],box[2]); dz=ClusterPairs._mic(p3-pz0_c[j],box[3])
                                rp=max(rp,Float32(ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tp2)))
                            end
                        end
                        if CSVR
                            Int(CUDA.Const(bath_id)[ids[1]])>0 ? (nc=3.0) : (ek=0.0)
                        end
                    end
                end
            else
                origin=raw[1]
                inv_box=(inv(box[1]),inv(box[2]),inv(box[3]))
                oldT=RWC.local_water_origin1_inv(raw,box,inv_box)
                sT=CSVR ? scale_arr[1] : one(T)
                hT=dt*T(0.5); inv_dtT=T(inv_dt64)
                uT=(sT*v0[1]+(hT*im[1])*f0[1],sT*v0[2]+(hT*im[2])*f0[2],sT*v0[3]+(hT*im[3])*f0[3])
                uT,ok_r=RWC.rattle_water_fast(oldT,uT,im,sc,Val(UNIFORM))
                if !ok_r
                    status[w]=Int32(2)
                    _rw_latch!(state)
                else
                    vh=(uT[1]+(hT*im[1])*f0[1],uT[2]+(hT*im[2])*f0[2],uT[3]+(hT*im[3])*f0[3])
                    trial=(oldT[1]+dt*vh[1],oldT[2]+dt*vh[2],oldT[3]+dt*vh[3])
                    xT,ok_s,_=RWC.constrain_water_uniform(oldT,trial,im,lengths2,sc,tol,maxiter,Val(UNIFORM))
                    status[w]=ok_s ? Int32(0) : Int32(1)
                    if !ok_s
                        _rw_latch!(state)
                    else
                        Base.Cartesian.@nexprs 3 k -> begin
                            j=ids[k]
                            vk=vh[k]+(xT[k]-trial[k])*inv_dtT
                            p1=_rw_wrap_box(origin[1]+xT[k][1],box[1],inv_box[1])
                            p2=_rw_wrap_box(origin[2]+xT[k][2],box[2],inv_box[2])
                            p3=_rw_wrap_box(origin[3]+xT[k][3],box[3],inv_box[3])
                            rx[j]=p1; ry[j]=p2; rz[j]=p3
                            vx[j]=vk[1]; vy[j]=vk[2]; vz[j]=vk[3]
                            if UNWRAP
                                d=xT[k]-oldT[k]
                                unwrap[1][j]+=d[1]; unwrap[2][j]+=d[2]; unwrap[3][j]+=d[3]
                            end
                            if CSVR
                                hm=sc.uniform_mass ? (k==1 ? T(sc.half_mA) : T(sc.half_mB)) : _half_mass_from_inv(im[k])
                                ek+=Float64(hm*RWC._dot3(vk,vk))
                            end
                            if FIXED
                                (isfinite(p1) & isfinite(p2) & isfinite(p3)) || (rb=Inf32)
                            else
                                dx=ClusterPairs._mic(p1-rx0_c[j],box[1]); dy=ClusterPairs._mic(p2-ry0_c[j],box[2]); dz=ClusterPairs._mic(p3-rz0_c[j],box[3])
                                rt=ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                                dx=ClusterPairs._mic(p1-px0_c[j],box[1]); dy=ClusterPairs._mic(p2-py0_c[j],box[2]); dz=ClusterPairs._mic(p3-pz0_c[j],box[3])
                                rp=max(rp,Float32(ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tp2)))
                            end
                        end
                        if CSVR
                            Int(CUDA.Const(bath_id)[ids[1]])>0 ? (nc=3.0) : (ek=0.0)
                        end
                    end
                end
            end
        end
    elseif SOLUTE && w<=ntotal
        @inbounds begin
            idx=w-nw
            j=sids_c[idx]
            imj=sim_c[idx]
            ci=(dt*T(0.5))*imj
            fxj,fyj,fzj=_rw_load_force!(T,f_ro,Int32(j),Val(false))
            sT=CSVR ? scale_arr[1] : one(T)
            ux=muladd(ci,fxj,sT*vx[j]); uy=muladd(ci,fyj,sT*vy[j]); uz=muladd(ci,fzj,sT*vz[j])
            vhx=muladd(ci,fxj,ux); vhy=muladd(ci,fyj,uy); vhz=muladd(ci,fzj,uz)
            dpx=dt*vhx; dpy=dt*vhy; dpz=dt*vhz
            px=_wrap(rx[j]+dpx,box[1]); py=_wrap(ry[j]+dpy,box[2]); pz=_wrap(rz[j]+dpz,box[3])
            rx[j]=px; ry[j]=py; rz[j]=pz
            vx[j]=vhx; vy[j]=vhy; vz[j]=vhz
            if UNWRAP
                unwrap[1][j]+=dpx; unwrap[2][j]+=dpy; unwrap[3][j]+=dpz
            end
            if CSVR && Int(CUDA.Const(bath_id)[j])>0
                ek=Float64(_half_mass_from_inv(imj)*(vhx*vhx+vhy*vhy+vhz*vhz))
                nc=1.0
            end
            if FIXED
                (isfinite(px) & isfinite(py) & isfinite(pz)) || (rb=Inf32)
            else
                dx=ClusterPairs._mic(px-rx0_c[j],box[1]); dy=ClusterPairs._mic(py-ry0_c[j],box[2]); dz=ClusterPairs._mic(pz-rz0_c[j],box[3])
                rt=ClusterPairs._ratio(dx*dx+dy*dy+dz*dz,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                dx=ClusterPairs._mic(px-px0_c[j],box[1]); dy=ClusterPairs._mic(py-py0_c[j],box[2]); dz=ClusterPairs._mic(pz-pz0_c[j],box[3])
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
