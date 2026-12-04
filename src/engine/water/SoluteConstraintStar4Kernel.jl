# Included in ParticleDynamics.DeviceEngine. Constrained-BAOAB k=4 star-cluster
# drift & inter-step fused kernels (B1+RATTLE -> O+RATTLE -> A1+A2+SHAKE).

@inline function _cc_baoab_star4_body!(state,topo,dsqs,invm,status,im_arr,scalar_im::T,
                                       r,v,f,unwrap,geom,ctrl,lcfg_cc,flags,ref0,pref0,posq_cfg,
                                       tb2::T,tp2::T,start_idx::Int32,count::Int32,
                                       ::Val{DO_B2},::Val{F64},::Val{SOL_F64},::Val{PER_MASS},::Val{UNWRAP},::Val{FIXED},::Val{TRACK},
                                       ::Val{PACK_POSQ},::Val{CHARGED}) where {T,DO_B2,F64,SOL_F64,PER_MASS,UNWRAP,FIXED,TRACK,PACK_POSQ,CHARGED}
    c_idx,h1,h2,h3,h4,_=topo
    d1_sq,d2_sq,d3_sq,d4_sq=dsqs
    inv_mc,inv_mh1,inv_mh2,inv_mh3,inv_mh4=invm
    rx,ry,rz=r; vx,vy,vz=v; f_rw=_rw_force_rw(f)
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
            FUSE_B21=DO_B2 && !TRACK
            KICK0=Val(FUSE_B21 ? 2 : (DO_B2 ? 1 : 0))
            uc0,fcT=_cc_load_v_f(P,vx,vy,vz,f_rw,imc,dtT,h64,ic,KICK0,Val(SOL_F64))
            u10,f1T=_cc_load_v_f(P,vx,vy,vz,f_rw,im1,dtT,h64,j1,KICK0,Val(SOL_F64))
            u20,f2T=_cc_load_v_f(P,vx,vy,vz,f_rw,im2,dtT,h64,j2,KICK0,Val(SOL_F64))
            u30,f3T=_cc_load_v_f(P,vx,vy,vz,f_rw,im3,dtT,h64,j3,KICK0,Val(SOL_F64))
            u40,f4T=_cc_load_v_f(P,vx,vy,vz,f_rw,im4,dtT,h64,j4,KICK0,Val(SOL_F64))
            if FUSE_B21
                v1c,v11,v12,v13,v14,ok1=CC.rattle_star4(d1,d2,d3,d4,uc0,u10,u20,u30,u40,wc,w1,w2,w3,w4)
                duc_b2=zero(T); du1_b2=zero(T); du2_b2=zero(T); du3_b2=zero(T); du4_b2=zero(T); ok0=true
            else
                uc,u1,u2,u3,u4,ok0=DO_B2 ? CC.rattle_star4(d1,d2,d3,d4,uc0,u10,u20,u30,u40,wc,w1,w2,w3,w4) : (uc0,u10,u20,u30,u40,true)
                duc_b2=DO_B2 ? _cc_du_post(T,uc,fcT,Val(TRACK)) : zero(T)
                du1_b2=DO_B2 ? _cc_du_post(T,u1,f1T,Val(TRACK)) : zero(T)
                du2_b2=DO_B2 ? _cc_du_post(T,u2,f2T,Val(TRACK)) : zero(T)
                du3_b2=DO_B2 ? _cc_du_post(T,u3,f3T,Val(TRACK)) : zero(T)
                du4_b2=DO_B2 ? _cc_du_post(T,u4,f4T,Val(TRACK)) : zero(T)
                v1c0=_cc_b1_kick(P,uc,fcT,imc,dtT,h64,Val(SOL_F64))
                v110=_cc_b1_kick(P,u1,f1T,im1,dtT,h64,Val(SOL_F64))
                v120=_cc_b1_kick(P,u2,f2T,im2,dtT,h64,Val(SOL_F64))
                v130=_cc_b1_kick(P,u3,f3T,im3,dtT,h64,Val(SOL_F64))
                v140=_cc_b1_kick(P,u4,f4T,im4,dtT,h64,Val(SOL_F64))
                v1c,v11,v12,v13,v14,ok1=CC.rattle_star4(d1,d2,d3,d4,v1c0,v110,v120,v130,v140,wc,w1,w2,w3,w4)
            end
            v2c0,btc=_cc_o_kick(P,v1c,lcfg_cc,step,ic,T,Val(SOL_F64))
            v210,bt1=_cc_o_kick(P,v11,lcfg_cc,step,j1,T,Val(SOL_F64))
            v220,bt2=_cc_o_kick(P,v12,lcfg_cc,step,j2,T,Val(SOL_F64))
            v230,bt3=_cc_o_kick(P,v13,lcfg_cc,step,j3,T,Val(SOL_F64))
            v240,bt4=_cc_o_kick(P,v14,lcfg_cc,step,j4,T,Val(SOL_F64))
            v2cp,v21p,v22p,v23p,v24p,ok2=CC.rattle_star4(d1,d2,d3,d4,v2c0,v210,v220,v230,v240,wc,w1,w2,w3,w4)
            ok_r=ok0 & ok1 & ok2
            z3P=CC.SVector{3,P}(zero(P),zero(P),zero(P))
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
                v24,th4=_cc_finish_atom_step(r4T,oh4,v14,v24p,f4T,bt4,du4_b2,dtT,dt64,inv_dt64,
                    box,inv_boxT,LP,invLP,lcfg_cc,j4,unwrap,Val(DO_B2),Val(SOL_F64),Val(UNWRAP),Val(TRACK))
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
    _reduce_flags_T!(state,flags,rb,rp,bad,(threadIdx().x-Int32(1)) & Int32(31),Val(FIXED))
    return nothing
end

function _cc_baoab_fused_star4_kernel!(state,topo,dsqs,invm,status,im_arr,scalar_im::T,
                                       r,v,f,unwrap,geom,ctrl,lcfg_cc,flags,ref0,pref0,posq_cfg,
                                       tb2::T,tp2::T,start_idx::Int32,count::Int32,
                                       ::Val{F64},::Val{SOL_F64},::Val{PER_MASS},::Val{UNWRAP},::Val{FIXED},::Val{TRACK},
                                       ::Val{PACK_POSQ},::Val{CHARGED}) where {T,F64,SOL_F64,PER_MASS,UNWRAP,FIXED,TRACK,PACK_POSQ,CHARGED}
    return _cc_baoab_star4_body!(state,topo,dsqs,invm,status,im_arr,scalar_im,
        r,v,f,unwrap,geom,ctrl,lcfg_cc,flags,ref0,pref0,posq_cfg,tb2,tp2,start_idx,count,
        Val(true),Val(F64),Val(SOL_F64),Val(PER_MASS),Val(UNWRAP),Val(FIXED),Val(TRACK),Val(PACK_POSQ),Val(CHARGED))
end

function _cc_baoab_drift_star4_kernel!(state,topo,dsqs,invm,status,im_arr,scalar_im::T,
                                       r,v,f,unwrap,geom,ctrl,lcfg_cc,flags,ref0,pref0,posq_cfg,
                                       tb2::T,tp2::T,start_idx::Int32,count::Int32,
                                       ::Val{F64},::Val{SOL_F64},::Val{PER_MASS},::Val{UNWRAP},::Val{FIXED},::Val{TRACK},
                                       ::Val{PACK_POSQ},::Val{CHARGED}) where {T,F64,SOL_F64,PER_MASS,UNWRAP,FIXED,TRACK,PACK_POSQ,CHARGED}
    return _cc_baoab_star4_body!(state,topo,dsqs,invm,status,im_arr,scalar_im,
        r,v,f,unwrap,geom,ctrl,lcfg_cc,flags,ref0,pref0,posq_cfg,tb2,tp2,start_idx,count,
        Val(false),Val(F64),Val(SOL_F64),Val(PER_MASS),Val(UNWRAP),Val(FIXED),Val(TRACK),Val(PACK_POSQ),Val(CHARGED))
end
