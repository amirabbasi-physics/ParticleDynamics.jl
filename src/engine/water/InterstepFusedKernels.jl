# Included in ParticleDynamics.DeviceEngine. Inter-step fused BAOAB water
# (+ optional free solute) kernels: B2(t-1) + RATTLE(t-1) + B1(t) + A1(t) +
# O(t, DN_STEP) + A2(t) + SETTLE(t) + optional fused Float32 `posq` packing
# in a single kernel launch.

# Fused inter-step BAOAB water (+ optional free solute) kernel in 3-lane warp-cooperative mode:
# loads (r, v, f) ONCE -> B2(t-1) + RATTLE(t-1) -> B1(t) + A1(t) + O(t, DN_STEP) + A2(t) + SETTLE(t)
# -> stores (r(t+1), v_half(t)) [+ optional packed posq(t+1)] ONCE!
@inline function _rw_baoab_fused_step_df64_kernel!(state,atoms,status,solute_ids,solute_imass,r,v,f,unwrap,geom,dfcfg,lcfg,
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
    rx0,ry0,rz0=CUDA.Const(ref0[1]),CUDA.Const(ref0[2]),CUDA.Const(ref0[3])
    px0,py0,pz0=CUDA.Const(pref0[1]),CUDA.Const(pref0[2]),CUDA.Const(pref0[3])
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
            # Hoist Float32 water bond vectors once across intermediate BAOAB RATTLE projections
            # while keeping SETTLE 100% DF64 (drops live regs 96 -> <=64, 0 B spill).
            # When !TRACK, linearity/idempotence of RATTLE P gives P(P(v + h·w·f) + h·w·f) == P(v + dt·w·f).
            dax,day,daz=RWC.rattle_water_warp_f32_bonds(Float32(oldx),Float32(oldy),Float32(oldz),sub,L0)
            w_my=sub==Int32(0) ? sc_df.wO.hi : sc_df.wH.hi
            if TRACK
                hw32=(0.5f0*dtT)*w_my
                ux0=muladd(hw32,fx_j,vx_j); uy0=muladd(hw32,fy_j,vy_j); uz0=muladd(hw32,fz_j,vz_j)
                u1,u2,u3,ok_r0=RWC.rattle_water_warp_f32_d(dax,day,daz,ux0,uy0,uz0,sc_df,sub,L0)
                du_b2=muladd(u1,fx_j,muladd(u2,fy_j,u3*fz_j))
                v1x0=muladd(hw32,fx_j,u1); v1y0=muladd(hw32,fy_j,u2); v1z0=muladd(hw32,fz_j,u3)
                v1x,v1y,v1z,ok_r1=RWC.rattle_water_warp_f32_d(dax,day,daz,v1x0,v1y0,v1z0,sc_df,sub,L0)
                if valid && ok_r0 && ok_r1
                    du_b1=muladd(v1x,fx_j,muladd(v1y,fy_j,v1z*fz_j))
                    dU[j]=(dU[j]+du_b2)+du_b1
                end
            else
                dw32=dtT*w_my
                v1x0=muladd(dw32,fx_j,vx_j); v1y0=muladd(dw32,fy_j,vy_j); v1z0=muladd(dw32,fz_j,vz_j)
                v1x,v1y,v1z,ok_r1=RWC.rattle_water_warp_f32_d(dax,day,daz,v1x0,v1y0,v1z0,sc_df,sub,L0)
                ok_r0=true
            end
            # O(t, DN_STEP) + RATTLE(r_n) + A1(t)+A2(t) combined as old + (dt/2)*(v1 + v2)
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
            ok_r=ok_r0 & ok_r1 & ok_r2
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
                ci=hT*imj
                oldT=CC.SVector{3,Float32}(rx[j],ry[j],rz[j])
                fx_j,fy_j,fz_j,s0_j=_rw_load_force_slot!(Float32,f_ro,j,Val(false))
                f0T=CC.SVector{3,Float32}(fx_j,fy_j,fz_j)
                uT=CC.SVector{3,Float32}(muladd(ci,f0T[1],vx[j]),muladd(ci,f0T[2],vy[j]),muladd(ci,f0T[3],vz[j]))
                du_b2=TRACK ? _fp_dot3(uT,f0T) : 0.0f0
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

# 1-thread-per-water fused inter-step BAOAB kernel for `:f32`, `:f64`, `Float64`, or non-uniform waters.
function _rw_baoab_fused_step_kernel!(state,atoms,weights,status,solute_ids,solute_imass,r,v,f,unwrap,geom,wcfg,lcfg,
                                      flags,ref0,pref0,tb2::T,tp2::T,
                                      ::Val{UNWRAP},::Val{FIXED},::Val{F64},::Val{SOLUTE},::Val{UNIFORM},::Val{TRACK}) where {T,UNWRAP,FIXED,F64,SOLUTE,UNIFORM,TRACK}
    _rw_fc_abort_guard!(state,f) && return nothing
    rx,ry,rz=r; vx,vy,vz=v; f_ro=_rw_force_ro(f)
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
            v0=RWC._load_water(vx,vy,vz,ids); f0=_rw_load_water_force!(T,f_ro,ids)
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
                    v2,trial64,dus,dqs,ok_bo=_rw_baoab_water_f64(old64,
                        (RWC._sv64(u1T),RWC._sv64(u2T),RWC._sv64(u3T)),(f64_1,f64_2,f64_3),f0,im64,sc,
                        g1,s1,c1,rr1,g2,s2,c2,rr2,g3,s3,c3,rr3,h64,inv_dt64,
                        seed,step,_noise_id(tags,j1),_noise_id(tags,j2),_noise_id(tags,j3),T,Val(UNIFORM),Val(TRACK))
                    if !ok_bo
                        status[w]=Int32(2)
                        _rw_latch!(state)
                    else
                        if TRACK
                            dU[j1]=(dU[j1]+muladd(u1T[1],f0[1][1],muladd(u1T[2],f0[1][2],u1T[3]*f0[1][3])))+dus[1]
                            dU[j2]=(dU[j2]+muladd(u2T[1],f0[2][1],muladd(u2T[2],f0[2][2],u2T[3]*f0[2][3])))+dus[2]
                            dU[j3]=(dU[j3]+muladd(u3T[1],f0[3][1],muladd(u3T[2],f0[3][2],u3T[3]*f0[3][3])))+dus[3]
                            dq[j1]+=dqs[1]; dq[j2]+=dqs[2]; dq[j3]+=dqs[3]
                        end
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
                                    d=x64[k]-old64[k]; TU=eltype(unwrap[1])
                                    unwrap[1][j]+=TU(d[1])
                                    unwrap[2][j]+=TU(d[2])
                                    unwrap[3][j]+=TU(d[3])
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
                    v2T,trialT,dus,dqs,ok_bo=_rw_baoab_water_T(oldT,uT,f0,im,sc,
                        g1,s1,c1,rr1,g2,s2,c2,rr2,g3,s3,c3,rr3,hT,inv_dtT,
                        seed,step,_noise_id(tags,j1),_noise_id(tags,j2),_noise_id(tags,j3),Val(UNIFORM),Val(TRACK))
                    if !ok_bo
                        status[w]=Int32(2)
                        _rw_latch!(state)
                    else
                        if TRACK
                            dU[j1]=(dU[j1]+RWC._dot3(uT[1],f0[1]))+dus[1]
                            dU[j2]=(dU[j2]+RWC._dot3(uT[2],f0[2]))+dus[2]
                            dU[j3]=(dU[j3]+RWC._dot3(uT[3],f0[3]))+dus[3]
                            dq[j1]+=dqs[1]; dq[j2]+=dqs[2]; dq[j3]+=dqs[3]
                        end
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
                fxj,fyj,fzj=_rw_load_force!(T,f_ro,Int32(j),Val(false))
                f0T=RWC.SVector{3,T}(fxj,fyj,fzj)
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
                    d=trial-old64; TU=eltype(unwrap[1])
                    unwrap[1][j]+=TU(d[1])
                    unwrap[2][j]+=TU(d[2])
                    unwrap[3][j]+=TU(d[3])
                end
            else
                inv_box=(inv(box[1]),inv(box[2]),inv(box[3]))
                imj=solute_imass[idx]
                hT=dt*T(0.5); inv_dtT=T(inv_dt64)
                oldT=RWC.SVector{3,T}(rx[j],ry[j],rz[j])
                fxj,fyj,fzj=_rw_load_force!(T,f_ro,Int32(j),Val(false))
                f0T=RWC.SVector{3,T}(fxj,fyj,fzj)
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

@inline function _load_sbox_T!(sbox,geom,tid::Int32)
    @inbounds if tid<Int32(3)
        b=Definitions.box_lengths(geom,Val(3))
        Lt=tid==Int32(0) ? b[1] : (tid==Int32(1) ? b[2] : b[3])
        sbox[tid+Int32(1)]=Lt
        sbox[tid+Int32(4)]=inv(Lt)
    end
    sync_threads()
    return nothing
end

# ==============================================================================
# Universal slot-ordered unconstrained fused inter-step BAOAB kernel:
# traverses slots `s = 1..n_live` (`j = perm[s]`) for coalesced SoA `fc_i64`
# read+zero and coalesced Float32 `posq[s]` pack across both `:f32` and `:mixed`
# (`Float64` coords/vels, `Float32` forces), `Val(0/1/2/3)`, and `C_4`/`C_8`.
# ==============================================================================
@inline function _dry_baoab_step_body!(state,perm,counts,super_size::Int32,
                                       im_arr,scalar_im::T,r,v,f,unwrap,geom,
                                       dtT::T,inv_dtT::T,lcfg_cc,flags,ref0,pref0,posq_cfg,
                                       tb2::T,tp2::T,::Val{SLOT_ORD},::Val{PER_MASS},::Val{UNWRAP},::Val{FIXED},
                                       ::Val{TRACK},::Val{PACK_POSQ},::Val{CHARGED}) where {T,SLOT_ORD,PER_MASS,UNWRAP,FIXED,TRACK,PACK_POSQ,CHARGED}
    _rw_fc_abort_guard!(state,f) && return nothing
    rx,ry,rz=r; vx,vy,vz=v
    f_ro=_rw_force_ro(f)
    perm_c=SLOT_ORD ? CUDA.Const(perm) : nothing
    gamma,noise,_,_,cT_arr,rrT_arr,dq,dU,tags,seed=lcfg_cc
    gamma_c=CUDA.Const(gamma); noise_c=CUDA.Const(noise); cT_c=CUDA.Const(cT_arr); rrT_c=CUDA.Const(rrT_arr)
    sbox=CuStaticSharedArray(T,6)
    tid=threadIdx().x-Int32(1)
    _load_sbox_T!(sbox,geom,tid)
    @inbounds begin Lx=sbox[1]; Ly=sbox[2]; Lz=sbox[3]; iLx=sbox[4]; iLy=sbox[5]; iLz=sbox[6] end
    lane=tid & Int32(31)
    s=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    n_lim=SLOT_ORD ? min(unsafe_trunc(Int32,length(perm_c)),(@inbounds counts[ClusterPairs.CL_NS])*super_size) : (length(rx)%Int32)
    hT=T(0.5)*dtT
    rb=0.0f0; rp=0.0f0; bad=false
    if s<=n_lim
        @inbounds begin
            j=SLOT_ORD ? perm_c[s] : s
            if !SLOT_ORD || j>Int32(0)
                step=state[NL.DN_STEP]%UInt64
                imj=PER_MASS ? CUDA.Const(im_arr)[j] : scalar_im
                ci=hT*imj
                rx_j=rx[j]; ry_j=ry[j]; rz_j=rz[j]
                if SLOT_ORD
                    fx_j,fy_j,fz_j=_rw_load_force_at_slot!(T,f_ro,j,s,Val(false))
                    s0_j=s-Int32(1)
                else
                    fx_j,fy_j,fz_j,s0_j=_rw_load_force_slot!(T,f_ro,j,Val(false))
                end
                ux=fma(ci,fx_j,vx[j]); uy=fma(ci,fy_j,vy[j]); uz=fma(ci,fz_j,vz[j])
                du_b2=TRACK ? fma(ux,fx_j,fma(uy,fy_j,uz*fz_j)) : zero(T)
                v1x=fma(ci,fx_j,ux); v1y=fma(ci,fy_j,uy); v1z=fma(ci,fz_j,uz)
                du_b1=TRACK ? fma(v1x,fx_j,fma(v1y,fy_j,v1z*fz_j)) : zero(T)
                Tf_n=eltype(f[1])
                xi=philox_normals_fast(T,Val(3),seed,step,_noise_id(tags,j),UInt32(0),Tf_n)
                s_j=noise_c[j]; c_j=cT_c[j]; rr_j=rrT_c[j]
                bt1=s_j*xi[1]; bt2=s_j*xi[2]; bt3=s_j*xi[3]
                v2x=fma(c_j,v1x,rr_j*bt1); v2y=fma(c_j,v1y,rr_j*bt2); v2z=fma(c_j,v1z,rr_j*bt3)
                if TRACK
                    Tf=eltype(dU)
                    dU[j]=Tf(T(dU[j])+du_b2+du_b1)
                    vb1=T(0.5)*(v1x+v2x); vb2=T(0.5)*(v1y+v2y); vb3=T(0.5)*(v1z+v2z)
                    vb2n=fma(vb1,vb1,fma(vb2,vb2,vb3*vb3))
                    vbb=fma(vb1,bt1,fma(vb2,bt2,vb3*bt3))
                    dq[j]=Tf(T(dq[j])+fma(-gamma_c[j],vb2n,vbb*inv_dtT))
                end
                tx_abs=fma(hT,v2x,fma(hT,v1x,rx_j))
                ty_abs=fma(hT,v2y,fma(hT,v1y,ry_j))
                tz_abs=fma(hT,v2z,fma(hT,v1z,rz_j))
                p1=_rw_wrap_box(tx_abs,Lx,iLx); p2=_rw_wrap_box(ty_abs,Ly,iLy); p3=_rw_wrap_box(tz_abs,Lz,iLz)
                rx[j]=p1; ry[j]=p2; rz[j]=p3
                vx[j]=v2x; vy[j]=v2y; vz[j]=v2z
                if PACK_POSQ
                    _rw_pack_posq_s0!(posq_cfg,j,s0_j,Float32(p1),Float32(p2),Float32(p3),
                                      Float32(Lx),Float32(Ly),Float32(Lz),
                                      Float32(iLx),Float32(iLy),Float32(iLz),Val(true),Val(CHARGED))
                end
                if UNWRAP
                    TU=eltype(unwrap[1])
                    unwrap[1][j]+=TU(tx_abs-rx_j); unwrap[2][j]+=TU(ty_abs-ry_j); unwrap[3][j]+=TU(tz_abs-rz_j)
                end
                if FIXED
                    bad=!(isfinite(p1) & isfinite(p2) & isfinite(p3))
                else
                    rx0=CUDA.Const(ref0[1]); ry0=CUDA.Const(ref0[2]); rz0=CUDA.Const(ref0[3])
                    px0=CUDA.Const(pref0[1]); py0=CUDA.Const(pref0[2]); pz0=CUDA.Const(pref0[3])
                    d1=ClusterPairs._mic(p1-rx0[j],Lx); d2=ClusterPairs._mic(p2-ry0[j],Ly); d3=ClusterPairs._mic(p3-rz0[j],Lz)
                    rt=ClusterPairs._ratio(d1*d1+d2*d2+d3*d3,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                    d1=ClusterPairs._mic(p1-px0[j],Lx); d2=ClusterPairs._mic(p2-py0[j],Ly); d3=ClusterPairs._mic(p3-pz0[j],Lz)
                    rp=max(rp,Float32(ClusterPairs._ratio(d1*d1+d2*d2+d3*d3,tp2)))
                end
            end
        end
    end
    _reduce_flags_T!(state,flags,rb,rp,bad,lane,Val(FIXED))
    return nothing
end

function _dry_baoab_fused_step_kernel!(state,perm,counts,super_size::Int32,
                                       im_arr,scalar_im::T,r,v,f,unwrap,geom,
                                       dtT::T,inv_dtT::T,lcfg_cc,flags,ref0,pref0,posq_cfg,
                                       tb2::T,tp2::T,pm::Val,unw::Val,fix::Val,trk::Val,pq::Val,chg::Val) where {T}
    return _dry_baoab_step_body!(state,perm,counts,super_size,im_arr,scalar_im,r,v,f,unwrap,geom,
                                 dtT,inv_dtT,lcfg_cc,flags,ref0,pref0,posq_cfg,tb2,tp2,
                                 Val(true),pm,unw,fix,trk,pq,chg)
end

function _dry_baoab_fused_step_kernel!(state,im_arr,scalar_im::T,r,v,f,unwrap,geom,
                                       dtT::T,inv_dtT::T,lcfg_cc,flags,ref0,pref0,posq_cfg,
                                       tb2::T,tp2::T,pm::Val,unw::Val,fix::Val,trk::Val,pq::Val,chg::Val) where {T}
    return _dry_baoab_step_body!(state,nothing,nothing,Int32(0),im_arr,scalar_im,r,v,f,unwrap,geom,
                                 dtT,inv_dtT,lcfg_cc,flags,ref0,pref0,posq_cfg,tb2,tp2,
                                 Val(false),pm,unw,fix,trk,pq,chg)
end

# Disjoint general-cluster (rings/chains/deg>=5) inter-step BAOAB kernels (G1, G3, G5;
# G2=CC._rattle_general_kernel!, G4=CC._shake_general_kernel!).
function _cc_general_kick_save_kernel!(g_atoms,g_refs,im_arr,scalar_im::T,r,v,f,dtT::T,
                                       ::Val{SOL_F64},::Val{PER_MASS},::Val{FULL_DT}) where {T,SOL_F64,PER_MASS,FULL_DT}
    g_atoms=CUDA.Const(g_atoms)
    (f isa Tuple && length(f)==6 && _fc_has_stage1_overflow(f[4])) && return nothing
    rx,ry,rz=r; vx,vy,vz=v
    f_rw=_rw_force_rw(f)
    ref_x,ref_y,ref_z=g_refs
    idx=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    idx>length(g_atoms)%Int32 && return nothing
    @inbounds begin
        j=g_atoms[idx]
        ref_x[idx]=Float64(rx[j]); ref_y[idx]=Float64(ry[j]); ref_z[idx]=Float64(rz[j])
        imj=PER_MASS ? CUDA.Const(im_arr)[j] : scalar_im
        fxj,fyj,fzj=_rw_load_force!(T,f_rw,j,Val(true))
        if SOL_F64
            im64=Float64(imj); hm=(FULL_DT ? Float64(dtT) : 0.5*Float64(dtT))*im64
            vx[j]=T(Float64(vx[j])+hm*Float64(fxj))
            vy[j]=T(Float64(vy[j])+hm*Float64(fyj))
            vz[j]=T(Float64(vz[j])+hm*Float64(fzj))
        else
            ci=(FULL_DT ? dtT : dtT*T(0.5))*imj
            vx[j]=fma(ci,fxj,vx[j]); vy[j]=fma(ci,fyj,vy[j]); vz[j]=fma(ci,fzj,vz[j])
        end
    end
    return nothing
end

function _cc_general_baoab_drift_kernel!(state,status,s_offset::Int32,gn::Int32,g_atoms,im_arr,scalar_im::T,
                                         r,v,f,unwrap,geom,dtT::T,dt64::Float64,inv_dt64::Float64,lcfg_cc,
                                         ::Val{SOL_F64},::Val{PER_MASS},::Val{UNWRAP},::Val{TRACK}) where {T,SOL_F64,PER_MASS,UNWRAP,TRACK}
    g_atoms=CUDA.Const(g_atoms)
    _rw_fc_abort_guard!(state,f) && return nothing
    rx,ry,rz=r; vx,vy,vz=v
    fx_c=CUDA.Const(f[1]); fy_c=CUDA.Const(f[2]); fz_c=CUDA.Const(f[3])
    gamma,noise,c64_arr,rr64_arr,cT_arr,rrT_arr,dq,dU,tags,seed=lcfg_cc
    gamma=CUDA.Const(gamma); noise=CUDA.Const(noise)
    c64_arr=CUDA.Const(c64_arr); rr64_arr=CUDA.Const(rr64_arr)
    cT_arr=CUDA.Const(cT_arr); rrT_arr=CUDA.Const(rrT_arr)
    sbox=CuStaticSharedArray(T,6)
    tid=threadIdx().x-Int32(1)
    _load_sbox_T!(sbox,geom,tid)
    @inbounds begin Lx=sbox[1]; Ly=sbox[2]; Lz=sbox[3]; iLx=sbox[4]; iLy=sbox[5]; iLz=sbox[6] end
    idx=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    @inbounds if idx<=gn && status[s_offset+idx]!=Int32(0)
        _rw_latch!(state)
    end
    idx>length(g_atoms)%Int32 && return nothing
    @inbounds begin
        j=g_atoms[idx]
        step=state[NL.DN_STEP]%UInt64
        imj=PER_MASS ? CUDA.Const(im_arr)[j] : scalar_im
        if SOL_F64
            im64=Float64(imj); h64=0.5*dt64
            old64=CC.SVector{3,Float64}(Float64(rx[j]),Float64(ry[j]),Float64(rz[j]))
            v0_64=CC.SVector{3,Float64}(Float64(vx[j]),Float64(vy[j]),Float64(vz[j]))
            f0_64=CC.SVector{3,Float64}(Float64(fx_c[j]),Float64(fy_c[j]),Float64(fz_c[j]))
            v2,trial,du_j,dq_j=_rw_baoab_atom_cr(old64,v0_64,f0_64,im64,
                Float64(gamma[j]),Float64(noise[j]),c64_arr[j],rr64_arr[j],h64,inv_dt64,seed,step,_noise_id(tags,j),T,Val(TRACK))
            if TRACK; dU[j]+=du_j; dq[j]+=dq_j; end
            rx[j]=_rw_wrap_box(T(trial[1]),Lx,iLx); ry[j]=_rw_wrap_box(T(trial[2]),Ly,iLy); rz[j]=_rw_wrap_box(T(trial[3]),Lz,iLz)
            vx[j]=T(v2[1]); vy[j]=T(v2[2]); vz[j]=T(v2[3])
            if UNWRAP
                d=trial-old64; TU=eltype(unwrap[1])
                unwrap[1][j]+=TU(d[1]); unwrap[2][j]+=TU(d[2]); unwrap[3][j]+=TU(d[3])
            end
        else
            hT=dtT*T(0.5); inv_dtT=T(inv_dt64); ci=hT*imj
            rx_j=rx[j]; ry_j=ry[j]; rz_j=rz[j]
            fx_j=fx_c[j]; fy_j=fy_c[j]; fz_j=fz_c[j]
            v1x=fma(ci,fx_j,vx[j]); v1y=fma(ci,fy_j,vy[j]); v1z=fma(ci,fz_j,vz[j])
            du_j=TRACK ? fma(v1x,fx_j,fma(v1y,fy_j,v1z*fz_j)) : zero(T)
            xi=philox_normals(T,Val(3),seed,step,_noise_id(tags,j),UInt32(0))
            s_j=noise[j]; c_j=cT_arr[j]; rr_j=rrT_arr[j]
            bt1=s_j*xi[1]; bt2=s_j*xi[2]; bt3=s_j*xi[3]
            v2x=fma(c_j,v1x,rr_j*bt1); v2y=fma(c_j,v1y,rr_j*bt2); v2z=fma(c_j,v1z,rr_j*bt3)
            if TRACK
                dU[j]+=du_j
                vb1=T(0.5)*(v1x+v2x); vb2=T(0.5)*(v1y+v2y); vb3=T(0.5)*(v1z+v2z)
                vb2n=fma(vb1,vb1,fma(vb2,vb2,vb3*vb3))
                vbb=fma(vb1,bt1,fma(vb2,bt2,vb3*bt3))
                dq[j]+=fma(-gamma[j],vb2n,vbb*inv_dtT)
            end
            tx=fma(hT,v2x,fma(hT,v1x,rx_j)); ty=fma(hT,v2y,fma(hT,v1y,ry_j)); tz=fma(hT,v2z,fma(hT,v1z,rz_j))
            rx[j]=_rw_wrap_box(tx,Lx,iLx); ry[j]=_rw_wrap_box(ty,Ly,iLy); rz[j]=_rw_wrap_box(tz,Lz,iLz)
            vx[j]=v2x; vy[j]=v2y; vz[j]=v2z
            if UNWRAP
                unwrap[1][j]+=tx-rx_j; unwrap[2][j]+=ty-ry_j; unwrap[3][j]+=tz-rz_j
            end
        end
    end
    return nothing
end

function _cc_general_post_shake_kernel!(state,status,s_offset::Int32,gn::Int32,g_atoms,r,geom,
                                        flags,ref0,pref0,posq_cfg,tb2::T,tp2::T,
                                        ::Val{FIXED},::Val{PACK_POSQ},::Val{CHARGED}) where {T,FIXED,PACK_POSQ,CHARGED}
    g_atoms=CUDA.Const(g_atoms)
    rx,ry,rz=r
    sbox=CuStaticSharedArray(T,6)
    tid=threadIdx().x-Int32(1)
    _load_sbox_T!(sbox,geom,tid)
    @inbounds begin Lx=sbox[1]; Ly=sbox[2]; Lz=sbox[3]; iLx=sbox[4]; iLy=sbox[5]; iLz=sbox[6] end
    lane=tid & Int32(31)
    idx=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    rb=0.0f0; rp=0.0f0; bad=false
    @inbounds if idx<=gn && status[s_offset+idx]!=Int32(0)
        _rw_latch!(state)
    end
    if idx<=length(g_atoms)%Int32
        @inbounds begin
            j=g_atoms[idx]
            p1=rx[j]; p2=ry[j]; p3=rz[j]
            if PACK_POSQ
                _rw_pack_posq!(posq_cfg,j,Float32(p1),Float32(p2),Float32(p3),
                               Float32(Lx),Float32(Ly),Float32(Lz),
                               Float32(iLx),Float32(iLy),Float32(iLz),Val(true),Val(CHARGED))
            end
            if FIXED
                bad=!(isfinite(p1) & isfinite(p2) & isfinite(p3))
            else
                rx0=CUDA.Const(ref0[1]); ry0=CUDA.Const(ref0[2]); rz0=CUDA.Const(ref0[3])
                px0=CUDA.Const(pref0[1]); py0=CUDA.Const(pref0[2]); pz0=CUDA.Const(pref0[3])
                d1=ClusterPairs._mic(p1-rx0[j],Lx); d2=ClusterPairs._mic(p2-ry0[j],Ly); d3=ClusterPairs._mic(p3-rz0[j],Lz)
                rt=ClusterPairs._ratio(d1*d1+d2*d2+d3*d3,tb2); rb=max(rb,isfinite(rt) ? Float32(rt) : Inf32)
                d1=ClusterPairs._mic(p1-px0[j],Lx); d2=ClusterPairs._mic(p2-py0[j],Ly); d3=ClusterPairs._mic(p3-pz0[j],Lz)
                rp=max(rp,Float32(ClusterPairs._ratio(d1*d1+d2*d2+d3*d3,tp2)))
            end
        end
    end
    _reduce_flags_T!(state,flags,rb,rp,bad,lane,Val(FIXED))
    return nothing
end

include("GeneralInterstepKernel.jl")
include("WaterNveCsvrKernels.jl")
include("MixedDF64WaterKernels.jl")
