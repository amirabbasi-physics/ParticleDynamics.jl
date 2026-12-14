# Included in ParticleDynamics.DeviceEngine. Cluster-pair backend GPU kernels:
# fused static/dynamic 1-4 exception kernels, scatter/exception launchers,
# mesh order/perm snapshot kernels, and cluster-to-control error latching.

function _enqueue_scatter_only!(eng::CP.ClusterPairEngine{T},rx,ry,rz,q,fx,fy,fz,Epot,V,
                                compute_energy::Bool;add::Bool=false,err_state=nothing,err_sec::Int64=Int64(0)) where {T}
    L=eng.list
    th,bl=CP._launch1(L.nslot)
    charged=eng.coulomb && q!==nothing
    if err_state===nothing
        @cuda threads=th blocks=bl CP._scatter_kernel!(fx,fy,fz,Epot,V,CP._slot_forces(eng),eng.Ec,eng.Vc,L.perm,
                                                       charged ? q : L.qs,T(0.5)*eng.coul.C*eng.selfc,
                                                       Val(compute_energy),Val(charged),Val(add),
                                                       L.s6,T(0.5)*eng.dselfc,Val(eng.dispersion))
    else
        @cuda threads=th blocks=bl CP._scatter_kernel!(fx,fy,fz,Epot,V,CP._slot_forces(eng),eng.Ec,eng.Vc,L.perm,
                                                       charged ? q : L.qs,T(0.5)*eng.coul.C*eng.selfc,
                                                       Val(compute_energy),Val(charged),Val(add),
                                                       L.s6,T(0.5)*eng.dselfc,Val(eng.dispersion),L.counts,err_state,err_sec)
    end
    return nothing
end

@inline _cb_rsqrt_approx_f32(x::Float32)=ccall("llvm.nvvm.rsqrt.approx.ftz.f",llvmcall,Cfloat,(Cfloat,),x)
@inline function _cb_rsqrt(x::Float32)
    y=_cb_rsqrt_approx_f32(x)
    return y*fma(-0.5f0*x,y*y,1.5f0)
end
@inline _cb_rsqrt(x::Float64)=CUDA.rsqrt(x)

function _init_static_14_ok_kernel!(static_ok,counts,n_coul_exp::Int32,n_lj_exp::Int32,
                                    ::Val{CHECK_COUL},::Val{CHECK_LJ}) where {CHECK_COUL,CHECK_LJ}
    @inbounds begin
        ok=(counts[CP.CL_ERR]==Int32(0)) &
           (!CHECK_COUL || (counts[CP.CL_NP]==n_coul_exp)) &
           (!CHECK_LJ || (counts[CP.CL_NLJ]==n_lj_exp))
        static_ok[1]=ok ? Int32(1) : Int32(0)
    end
    return nothing
end

# Multi-block grid-stride static 1-4 validator (eliminates single-block serialization on large
# biomolecules): only writes monotonic `static_ok[1] = Int32(0)` on mismatch (zero read-write
# races, no device atomics).
function _validate_static_14_kernel!(static_ok,counts,pc,ljin,
                                     n_coul_exp::Int32,n_lj_exp::Int32,
                                     ::Val{CHECK_COUL},::Val{CHECK_LJ}) where {CHECK_COUL,CHECK_LJ}
    @inbounds begin
        hdr_ok=(counts[CP.CL_ERR]==Int32(0)) &
               (!CHECK_COUL || (counts[CP.CL_NP]==n_coul_exp)) &
               (!CHECK_LJ || (counts[CP.CL_NLJ]==n_lj_exp))
        hdr_ok || return nothing
    end
    tid0=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    stride=gridDim().x*blockDim().x
    pc_c=CUDA.Const(pc); ljin_c=CUDA.Const(ljin)
    ok=true
    @inbounds begin
        if CHECK_COUL
            k=tid0
            while k<=n_coul_exp
                if !(pc_c[k]>zero(eltype(pc)))
                    ok=false; break
                end
                k+=stride
            end
        end
        if ok && CHECK_LJ
            k=tid0
            while k<=n_lj_exp
                if ljin_c[k]==UInt8(0)
                    ok=false; break
                end
                k+=stride
            end
        end
    end
    if !CUDA.vote_all_sync(0xffffffff,ok)
        ((threadIdx().x-Int32(1)) & Int32(31))==Int32(0) && (@inbounds static_ok[1]=Int32(0))
    end
    return nothing
end

function _validate_static_14!(b::ClusterBackend)
    s14=b.static14
    s14===nothing && return nothing
    L=b.eng.list
    @cuda threads=1 blocks=1 _init_static_14_ok_kernel!(
        s14.static_ok,L.counts,s14.n_coul_exp,s14.n_lj_exp,
        Val(s14.check_coul),Val(s14.check_lj))
    nmax=max(s14.check_coul ? Int(s14.n_coul_exp) : 0, s14.check_lj ? Int(s14.n_lj_exp) : 0)
    if nmax>0
        bl=min(cld(nmax,256),1024)
        @cuda threads=256 blocks=bl _validate_static_14_kernel!(
            s14.static_ok,L.counts,L.pc,L.ljin,s14.n_coul_exp,s14.n_lj_exp,
            Val(s14.check_coul),Val(s14.check_lj))
    end
    return nothing
end

@inline function _emit_14_pair!(fx,fy,fz,Epot,V,vtr,i::Int32,j::Int32,
                                dx::T,dy::T,dz::T,r2::T,f::T,u::T,::Val{E}) where {T,E}
    @inbounds begin
        if f!=zero(T)
            fxij=f*dx; fyij=f*dy; fzij=f*dz
            Definitions.@red fx[i]+=fxij; Definitions.@red fy[i]+=fyij; Definitions.@red fz[i]+=fzij
            Definitions.@red fx[j]-=fxij; Definitions.@red fy[j]-=fyij; Definitions.@red fz[j]-=fzij
            vtr===nothing || Definitions.@red vtr[1]+=Float64(f*r2)
            if E
                w1=T(0.5)*fxij*dx; w2=T(0.5)*fyij*dy; w3=T(0.5)*fzij*dz
                w4=T(0.5)*fxij*dy; w5=T(0.5)*fxij*dz; w6=T(0.5)*fyij*dz
                Definitions.@red V[i,1]+=w1; Definitions.@red V[j,1]+=w1
                Definitions.@red V[i,2]+=w2; Definitions.@red V[j,2]+=w2
                Definitions.@red V[i,3]+=w3; Definitions.@red V[j,3]+=w3
                Definitions.@red V[i,4]+=w4; Definitions.@red V[j,4]+=w4
                Definitions.@red V[i,5]+=w5; Definitions.@red V[j,5]+=w5
                Definitions.@red V[i,6]+=w6; Definitions.@red V[j,6]+=w6
            end
        end
        if E && u!=zero(T)
            h=T(0.5)*u
            Definitions.@red Epot[i]+=h
            Definitions.@red Epot[j]+=h
        end
    end
    return nothing
end

# Slot-ordered `fc_i64` accumulation overload for concurrent non-energy Static14.
@inline function _emit_14_pair!(fc_out::AbstractMatrix,slot_of,::Nothing,Epot,V,vtr,i::Int32,j::Int32,
                                dx::T,dy::T,dz::T,r2::T,f::T,u::T,::Val{false}) where {T}
    @inbounds if f!=zero(T)
        fxij=f*dx; fyij=f*dy; fzij=f*dz
        slot_c=CUDA.Const(slot_of)
        si=Int(slot_c[i])+1
        sj=Int(slot_c[j])+1
        _add_bond_fc3!(fc_out,si,fxij,fyij,fzij)
        _add_bond_fc3!(fc_out,sj,-fxij,-fyij,-fzij)
    end
    return nothing
end

@inline function _s14_mic_delta(::Type{T}, rx_i::Tr, ry_i::Tr, rz_i::Tr,
                                rx_j::Tr, ry_j::Tr, rz_j::Tr, box,
                                hx_r::Tr, hy_r::Tr, hz_r::Tr, Lx_r::Tr, Ly_r::Tr, Lz_r::Tr,
                                is_tri::Bool) where {T,Tr}
    if T === Float32 && Tr === Float64
        if is_tri
            dx, dy, dz = Definitions.triclinic_delta(
                Definitions.triclinic_box_from_geom(box, Float32),
                Float32(rx_i - rx_j), Float32(ry_i - ry_j), Float32(rz_i - rz_j))
            return dx, dy, dz
        end
        return BondedForces._mic_f32_from_f64(rx_i, rx_j, Float32(hx_r), Lx_r),
               BondedForces._mic_f32_from_f64(ry_i, ry_j, Float32(hy_r), Ly_r),
               BondedForces._mic_f32_from_f64(rz_i, rz_j, Float32(hz_r), Lz_r)
    end
    if is_tri
        dx_r, dy_r, dz_r = Definitions.triclinic_delta(
            Definitions.triclinic_box_from_geom(box, Tr), rx_i - rx_j, ry_i - ry_j, rz_i - rz_j)
        return T(dx_r), T(dy_r), T(dz_r)
    end
    return T(Definitions.periodic_delta(rx_i, rx_j, hx_r, Lx_r)),
           T(Definitions.periodic_delta(ry_i, ry_j, hy_r, Ly_r)),
           T(Definitions.periodic_delta(rz_i, rz_j, hz_r, Lz_r))
end

function _fused_static_14_kernel!(fx,fy,fz,Epot,V,ij,c0,ce,static_ok,dyn,
                                  rx,ry,rz,box::Union{NTuple{3,Tb},AbstractVector{Tb}},counts,
                                  disp::DPL,ljsw::CP.LJClusterSwitch{T,VDWMOD},
                                  ::Val{LJK},::Val{EM},::Val{DISP},::Val{CHECK_COUL},::Val{CHECK_LJ},vtr) where {T,Tb,DPL,VDWMOD,LJK,EM,DISP,CHECK_COUL,CHECK_LJ}
    E_FULL=(EM===true) || (EM===:full)
    E_SC=(EM===:scalar)
    E=E_FULL || E_SC
    @inbounds counts[CP.CL_ERR]!=Int32(0) && return nothing
    Tr=eltype(rx)
    Lxb,Lyb,Lzb=Definitions.box_lengths(box,Val(3))
    Lx_r=Tr(Lxb); Ly_r=Tr(Lyb); Lz_r=Tr(Lzb)
    hx_r=Tr(0.5)*Lx_r; hy_r=Tr(0.5)*Ly_r; hz_r=Tr(0.5)*Lz_r
    is_tri=(box isa AbstractVector) && (length(box)>=12)
    rx_c=CUDA.Const(rx); ry_c=CUDA.Const(ry); rz_c=CUDA.Const(rz)
    tid0=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    lane=(threadIdx().x-Int32(1)) & Int32(31)
    if @inbounds static_ok[1]==Int32(1)
        M=length(ij)%Int32
        if !E_SC && tid0>M
            return nothing
        end
        u_acc=0.0
        if tid0<=M
            ij_c=CUDA.Const(ij); c0_c=CUDA.Const(c0); ce_c=CUDA.Const(ce)
            @inbounds begin
                pij=ij_c[tid0]
                i=pij[1].value; j=pij[2].value
                v4=c0_c[tid0]
                qq=v4[1].value; c6_6=v4[2].value; c12_12=v4[3].value; lrc2=v4[4].value
                dx,dy,dz=_s14_mic_delta(T,rx_c[i],ry_c[i],rz_c[i],rx_c[j],ry_c[j],rz_c[j],
                                        box,hx_r,hy_r,hz_r,Lx_r,Ly_r,Lz_r,is_tri)
                r2=fma(dx,dx,fma(dy,dy,dz*dz))
                rinv=_cb_rsqrt(r2)
                rinv2=rinv*rinv
                f=qq*rinv2*rinv
                u=E ? (qq*rinv) : zero(T)
                if DISP
                    e4=ce_c[tid0]
                    c6_s=e4[1].value; c12_s=e4[2].value; c6m_s=e4[3].value; esh_s=e4[4].value
                    if c6_s!=zero(T) || c12_s!=zero(T) || c6m_s!=zero(T) || esh_s!=zero(T)
                        ir6=rinv2*rinv2*rinv2
                        if r2<lrc2
                            flj=fma(c12_12,ir6,-T(6)*c6m_s)*ir6*rinv2
                            E && (u+=(c12_s*ir6*ir6-esh_s)-c6m_s*ir6)
                            if LJK!=CP.LJ_SEPARABLE && LJK!=CP.LJ_UNIFORM
                                dc6_s=c6_s-c6m_s
                                if dc6_s!=zero(T)
                                    t=clamp((r2*rinv-disp.rsw)*disp.inv_dw,zero(T),one(T))
                                    t2=t*t
                                    sw=one(T)+(t2*t)*muladd(t,muladd(T(-6),t,T(15)),T(-10))
                                    om=one(T)-t
                                    dsw=T(-30)*t2*om*om*disp.inv_dw
                                    u0_dc=-dc6_s*ir6
                                    f0_dc=-T(6)*dc6_s*ir6*rinv2
                                    flj+=sw*f0_dc-(dsw*rinv)*u0_dc
                                    E && (u+=sw*u0_dc)
                                end
                            end
                            f+=flj
                        else
                            f+=-T(6)*c6m_s*ir6*rinv2
                            E && (u+=-c6m_s*ir6)
                        end
                    end
                elseif r2<lrc2
                    ir6=rinv2*rinv2*rinv2
                    if VDWMOD==1
                        r=r2*rinv
                        xs=max(r-ljsw.rsw,zero(T))
                        xs2=xs*xs; xs3=xs2*xs; xs4=xs2*xs2
                        f0=fma(c12_12,ir6,-c6_6)*ir6*rinv2
                        df=c12_12*muladd(ljsw.B12,xs3,ljsw.A12*xs2)-c6_6*muladd(ljsw.B6,xs3,ljsw.A6*xs2)
                        f+=f0-df*rinv
                        if E
                            e4=ce_c[tid0]
                            c6_s=e4[1].value; c12_s=e4[2].value
                            u0=c12_s*(ir6*ir6-ljsw.C12)-c6_s*(ir6-ljsw.C6)
                            du=c12_12*muladd(ljsw.B12/T(4),xs4,(ljsw.A12/T(3))*xs3)-
                               c6_6*muladd(ljsw.B6/T(4),xs4,(ljsw.A6/T(3))*xs3)
                            u+=u0+du
                        end
                    elseif VDWMOD==2
                        t=clamp((r2*rinv-ljsw.rsw)*ljsw.inv_d,zero(T),one(T))
                        t2=t*t
                        sw=one(T)+(t2*t)*muladd(t,muladd(T(-6),t,T(15)),T(-10))
                        om=one(T)-t
                        dsw=T(-30)*t2*om*om*ljsw.inv_d
                        e4=ce_c[tid0]
                        c6_s=e4[1].value; c12_s=e4[2].value
                        f0=fma(c12_12,ir6,-c6_6)*ir6*rinv2
                        u0=fma(c12_s,ir6,-c6_s)*ir6
                        f+=sw*f0-(dsw*rinv)*u0
                        E && (u+=sw*u0)
                    else
                        f=fma(fma(c12_12,ir6,-c6_6),ir6*rinv2,f)
                        if E
                            e4=ce_c[tid0]
                            c6_s=e4[1].value; c12_s=e4[2].value; esh_s=e4[4].value
                            u+=fma(c12_s,ir6,-c6_s)*ir6-esh_s
                        end
                    end
                end
                _emit_14_pair!(fx,fy,fz,Epot,V,vtr,i,j,dx,dy,dz,r2,f,u,Val(E_FULL))
                E_SC && (u_acc=Float64(u))
            end
        end
        if E_SC
            e64=CP._warp_sum_f64(u_acc)
            lane==Int32(0) && e64!=0.0 && (@inbounds Definitions.@red Epot[1]+=e64)
        end
        return nothing
    end
    # Rare out-of-list fallback: exact dynamic traversal over L.pi/pj/pc and L.lji/ljj/ljs/ljin
    pi_a,pj_a,pc_a,q_a,C_coul,li_a,lj_a,ls_a,lin_a,typ_a,s6t_a,ljp_a,ntypes=dyn
    stride=gridDim().x*blockDim().x
    u_acc=0.0
    if CHECK_COUL
        n_sp=@inbounds counts[CP.CL_NP]
        k=tid0
        while k<=n_sp
            @inbounds begin
                i=pi_a[k]; j=pj_a[k]
                dx,dy,dz=_s14_mic_delta(T,rx_c[i],ry_c[i],rz_c[i],rx_c[j],ry_c[j],rz_c[j],
                                        box,hx_r,hy_r,hz_r,Lx_r,Ly_r,Lz_r,is_tri)
                r2=fma(dx,dx,fma(dy,dy,dz*dz))
                rinv=_cb_rsqrt(r2)
                s=pc_a[k]*C_coul*q_a[i]*q_a[j]
                f=s*rinv*rinv*rinv
                u=E ? (s*rinv) : zero(T)
                _emit_14_pair!(fx,fy,fz,Epot,V,vtr,i,j,dx,dy,dz,r2,f,u,Val(E_FULL))
                E_SC && (u_acc+=Float64(u))
            end
            k+=stride
        end
    end
    if CHECK_LJ
        n_lj=@inbounds counts[CP.CL_NLJ]
        k=tid0
        while k<=n_lj
            @inbounds begin
                i=li_a[k]; j=lj_a[k]; sc=ls_a[k]; inl=lin_a[k]!=UInt8(0)
                dx,dy,dz=_s14_mic_delta(T,rx_c[i],ry_c[i],rz_c[i],rx_c[j],ry_c[j],rz_c[j],
                                        box,hx_r,hy_r,hz_r,Lx_r,Ly_r,Lz_r,is_tri)
                r2=fma(dx,dx,fma(dy,dy,dz*dz))
                if LJK==CP.LJ_MIXED
                    m4e,_,mf2,esh=ljp_a[1]
                    sij=T(0.5)*(s6t_a[i]+s6t_a[j]); s2=sij*sij; s6v=s2*s2*s2
                    c6=m4e*s6v; c12=c6*s6v; lrc2=mf2*s2; c6m=c6
                else
                    ti=typ_a[i]; tj=typ_a[j]
                    c6,c12,lrc2,esh=ljp_a[(ti-Int32(1))*ntypes+tj]
                    c6m=DISP ? (s6t_a[ti]*s6t_a[tj]) : c6
                end
                f=zero(T); u=zero(T)
                if DISP
                    rinv2=one(T)/r2
                    ir6=rinv2*rinv2*rinv2
                    if inl
                        if r2<lrc2
                            f=(T(12)*c12*ir6-T(6)*c6m)*ir6*rinv2
                            E && (u=(c12*ir6*ir6-esh)-c6m*ir6)
                            if LJK!=CP.LJ_SEPARABLE && LJK!=CP.LJ_UNIFORM
                                dc6=c6-c6m
                                rinv=_cb_rsqrt(r2)
                                t=clamp((r2*rinv-disp.rsw)*disp.inv_dw,zero(T),one(T))
                                t2=t*t
                                sw=one(T)+(t2*t)*muladd(t,muladd(T(-6),t,T(15)),T(-10))
                                om=one(T)-t
                                dsw=T(-30)*t2*om*om*disp.inv_dw
                                u0_dc=-dc6*ir6
                                f0_dc=-T(6)*dc6*ir6*rinv2
                                f+=sw*f0_dc-(dsw*rinv)*u0_dc
                                E && (u+=sw*u0_dc)
                            end
                        else
                            f=-T(6)*c6m*ir6*rinv2
                            E && (u=-c6m*ir6)
                        end
                        f*=sc; E && (u*=sc)
                    else
                        d=one(T)-sc
                        f=T(6)*d*c6m*ir6*rinv2
                        E && (u=d*c6m*ir6)
                    end
                    _emit_14_pair!(fx,fy,fz,Epot,V,vtr,i,j,dx,dy,dz,r2,f,u,Val(E_FULL))
                    E_SC && (u_acc+=Float64(u))
                elseif inl && r2<lrc2
                    rinv2=one(T)/r2
                    ir6=rinv2*rinv2*rinv2
                    if VDWMOD==1
                        rinv=_cb_rsqrt(r2)
                        r=r2*rinv
                        xs=max(r-ljsw.rsw,zero(T))
                        xs2=xs*xs; xs3=xs2*xs; xs4=xs2*xs2
                        f0=(T(12)*c12*ir6-T(6)*c6)*ir6*rinv2
                        df=c12*T(12)*muladd(ljsw.B12,xs3,ljsw.A12*xs2)-c6*T(6)*muladd(ljsw.B6,xs3,ljsw.A6*xs2)
                        f=sc*(f0-df*rinv)
                        if E
                            u0=c12*(ir6*ir6-ljsw.C12)-c6*(ir6-ljsw.C6)
                            du=c12*T(12)*muladd(ljsw.B12/T(4),xs4,(ljsw.A12/T(3))*xs3)-
                               c6*T(6)*muladd(ljsw.B6/T(4),xs4,(ljsw.A6/T(3))*xs3)
                            u=sc*(u0+du)
                        end
                    elseif VDWMOD==2
                        rinv=_cb_rsqrt(r2)
                        t=clamp((r2*rinv-ljsw.rsw)*ljsw.inv_d,zero(T),one(T))
                        t2=t*t
                        sw=one(T)+(t2*t)*muladd(t,muladd(T(-6),t,T(15)),T(-10))
                        om=one(T)-t
                        dsw=T(-30)*t2*om*om*ljsw.inv_d
                        f0=(T(12)*c12*ir6-T(6)*c6)*ir6*rinv2
                        u0=(c12*ir6-c6)*ir6
                        f=sc*(sw*f0-(dsw*rinv)*u0)
                        E && (u=sc*(sw*u0))
                    else
                        f=sc*((T(12)*c12*ir6-T(6)*c6)*ir6*rinv2)
                        E && (u=sc*((c12*ir6-c6)*ir6-esh))
                    end
                    _emit_14_pair!(fx,fy,fz,Epot,V,vtr,i,j,dx,dy,dz,r2,f,u,Val(E_FULL))
                    E_SC && (u_acc+=Float64(u))
                end
            end
            k+=stride
        end
    end
    if E_SC
        e64=CP._warp_sum_f64(u_acc)
        lane==Int32(0) && e64!=0.0 && (@inbounds Definitions.@red Epot[1]+=e64)
    end
    return nothing
end

function _enqueue_exceptions!(eng::CP.ClusterPairEngine{T},rx,ry,rz,q,typ,fx,fy,fz,Epot,V,
                              compute_energy::Bool;trace::Bool=false,in_rlist::Bool=false,static14=nothing,step_data=nothing,geom=eng.list.geom) where {T}
    L=eng.list
    charged=eng.coulomb && q!==nothing
    need_coul,need_lj=_has_active_exceptions(eng,q,in_rlist)
    c=eng.corrections
    if static14!==nothing && (need_coul || need_lj) && !CP._is_custom_pair(eng)
        s14=static14::Static14Table{T}
        M=length(s14.ij)
        th,bl=CP._launch1(max(M,256))
        typ_arr=c!==nothing ? c.typ : L.ones
        q_arg=charged ? q : L.qs
        ljk_restore=eng.ljk==CP.LJ_LB_SHARED ? CP.LJ_TABLE_GLOBAL : eng.ljk
        dyn=(L.pi,L.pj,L.pc,q_arg,eng.coul.C,L.lji,L.ljj,L.ljs,L.ljin,typ_arr,eng.s6t,eng.ljp,eng.ntypes)
        @cuda threads=th blocks=bl _fused_static_14_kernel!(
            fx,fy,fz,Epot,V,s14.ij,s14.c0,s14.ce,s14.static_ok,dyn,
            rx,ry,rz,geom,L.counts,eng.disp,eng.ljsw,
            Val(ljk_restore),Val(compute_energy),Val(eng.dispersion),
            Val(s14.check_coul),Val(s14.check_lj),trace ? eng.vtrace : nothing)
    else
        if need_coul
            th,bl=CP._launch1(min(L.npmax,max(Int(eng.n_coul_nz),256)))
            @cuda threads=th blocks=bl CP._scaled_pairs_kernel!(fx,fy,fz,Epot,V,L.pi,L.pj,L.pc,rx,ry,rz,q,
                                                                eng.coul.C,L.geom,L.counts,Val(compute_energy),
                                                                trace ? eng.vtrace : nothing)
        end
        if CP._is_custom_pair(eng)
            need_lj && CP._enqueue_custom_restore!(eng,rx,ry,rz,fx,fy,fz,Epot,V,
                                                   compute_energy ? Val(:full) : Val(:none);trace,step_data)
        elseif need_lj
            th,bl=CP._launch1(min(L.npmax,max(Int(eng.n_lj_nz),256)))
            typ_arr=c!==nothing ? c.typ : L.ones
            ljk_restore=eng.ljk==CP.LJ_LB_SHARED ? CP.LJ_TABLE_GLOBAL : eng.ljk
            @cuda threads=th blocks=bl CP._lj_restore_kernel!(fx,fy,fz,Epot,V,
                                                              L.lji,L.ljj,L.ljs,L.ljin,rx,ry,rz,
                                                              typ_arr,eng.s6t,eng.ljp,eng.ntypes,L.geom,L.counts,
                                                              eng.disp,eng.ljsw,Val(ljk_restore),Val(compute_energy),
                                                              Val(eng.dispersion),trace ? eng.vtrace : nothing)
        end
    end
    if c!==nothing && compute_energy && charged && c.coul_shift!==nothing && eng.coul.eshift!=zero(T)
        th,bl=CP._launch1(length(c.coul_shift[1]))
        @cuda threads=th blocks=bl CP._coulomb_shift_kernel!(Epot,c.coul_shift...,rx,ry,rz,q,eng.coul.C,
                                                             eng.coul.rc2,eng.coul.eshift,L.geom,L.counts)
    end
    return nothing
end

function _enqueue_exceptions!(eng::CP.ClusterPairEngine{T},rx,ry,rz,q,typ,fx,fy,fz,Epot,V,
                              ::Val{EM};trace::Bool=false,in_rlist::Bool=false,static14=nothing,step_data=nothing,geom=eng.list.geom) where {T,EM}
    EM===:none && return _enqueue_exceptions!(eng,rx,ry,rz,q,typ,fx,fy,fz,Epot,V,false;trace,in_rlist,static14,step_data,geom)
    EM===:full && return _enqueue_exceptions!(eng,rx,ry,rz,q,typ,fx,fy,fz,Epot,V,true;trace,in_rlist,static14,step_data,geom)
    EM===:scalar || throw(ArgumentError("Exception energy mode must be :none, :scalar or :full (got :$EM)."))
    L=eng.list
    charged=eng.coulomb && q!==nothing
    need_coul,need_lj=_has_active_exceptions(eng,q,in_rlist)
    c=eng.corrections
    if static14!==nothing && (need_coul || need_lj) && !CP._is_custom_pair(eng)
        s14=static14::Static14Table{T}
        M=length(s14.ij)
        th,bl=CP._launch1(max(M,256))
        typ_arr=c!==nothing ? c.typ : L.ones
        q_arg=charged ? q : L.qs
        ljk_restore=eng.ljk==CP.LJ_LB_SHARED ? CP.LJ_TABLE_GLOBAL : eng.ljk
        dyn=(L.pi,L.pj,L.pc,q_arg,eng.coul.C,L.lji,L.ljj,L.ljs,L.ljin,typ_arr,eng.s6t,eng.ljp,eng.ntypes)
        @cuda threads=th blocks=bl _fused_static_14_kernel!(
            fx,fy,fz,eng.E_scalar,V,s14.ij,s14.c0,s14.ce,s14.static_ok,dyn,
            rx,ry,rz,geom,L.counts,eng.disp,eng.ljsw,
            Val(ljk_restore),Val(:scalar),Val(eng.dispersion),
            Val(s14.check_coul),Val(s14.check_lj),trace ? eng.vtrace : nothing)
    else
        if need_coul
            th,bl=CP._launch1(min(L.npmax,max(Int(eng.n_coul_nz),256)))
            @cuda threads=th blocks=bl CP._scaled_pairs_scalar_kernel!(fx,fy,fz,eng.E_scalar,L.pi,L.pj,L.pc,rx,ry,rz,q,
                                                                       eng.coul.C,L.geom,L.counts,
                                                                       trace ? eng.vtrace : nothing)
        end
        if CP._is_custom_pair(eng)
            need_lj && CP._enqueue_custom_restore!(eng,rx,ry,rz,fx,fy,fz,Epot,V,Val(:scalar);trace,step_data)
        elseif need_lj
            th,bl=CP._launch1(min(L.npmax,max(Int(eng.n_lj_nz),256)))
            typ_arr=c!==nothing ? c.typ : L.ones
            ljk_restore=eng.ljk==CP.LJ_LB_SHARED ? CP.LJ_TABLE_GLOBAL : eng.ljk
            @cuda threads=th blocks=bl CP._lj_restore_scalar_kernel!(fx,fy,fz,eng.E_scalar,
                                                                     L.lji,L.ljj,L.ljs,L.ljin,rx,ry,rz,
                                                                     typ_arr,eng.s6t,eng.ljp,eng.ntypes,L.geom,L.counts,
                                                                     eng.disp,eng.ljsw,Val(ljk_restore),
                                                                     Val(eng.dispersion),trace ? eng.vtrace : nothing)
        end
    end
    if c!==nothing && charged && c.coul_shift!==nothing && eng.coul.eshift!=zero(T)
        th,bl=CP._launch1(length(c.coul_shift[1]))
        @cuda threads=th blocks=bl CP._coulomb_shift_scalar_kernel!(eng.E_scalar,c.coul_shift...,rx,ry,rz,q,eng.coul.C,
                                                                    eng.coul.rc2,eng.coul.eshift,L.geom,L.counts)
    end
    return nothing
end

function _enqueue_static14_fc!(eng::CP.ClusterPairEngine{T},rx,ry,rz,q,typ,static14::Static14Table{T};
                               launch::Bool=true,geom=eng.list.geom) where {T}
    L=eng.list; c=eng.corrections
    charged=eng.coulomb && q!==nothing
    M=length(static14.ij)
    th,bl=CP._launch1(max(M,256))
    typ_arr=c!==nothing ? c.typ : L.ones
    q_arg=charged ? q : L.qs
    ljk_restore=eng.ljk==CP.LJ_LB_SHARED ? CP.LJ_TABLE_GLOBAL : eng.ljk
    dyn=(L.pi,L.pj,L.pc,q_arg,eng.coul.C,L.lji,L.ljj,L.ljs,L.ljin,typ_arr,eng.s6t,eng.ljp,eng.ntypes)
    fc_out=CP._slot_forces(eng)
    k=@cuda launch=false _fused_static_14_kernel!(
        fc_out,L.slot_of,nothing,nothing,nothing,static14.ij,static14.c0,static14.ce,static14.static_ok,dyn,
        rx,ry,rz,geom,L.counts,eng.disp,eng.ljsw,
        Val(ljk_restore),Val(false),Val(eng.dispersion),
        Val(static14.check_coul),Val(static14.check_lj),nothing)
    launch && k(fc_out,L.slot_of,nothing,nothing,nothing,static14.ij,static14.c0,static14.ce,static14.static_ok,dyn,
                rx,ry,rz,geom,L.counts,eng.disp,eng.ljsw,
                Val(ljk_restore),Val(false),Val(eng.dispersion),
                Val(static14.check_coul),Val(static14.check_lj),nothing;threads=th,blocks=bl)
    return nothing
end

function _copy_mesh_perm_kernel!(dst_perm,src_perm,dst_nsup,src_nsup,nsup_idx::Int32)
    i=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    @inbounds begin
        i==Int32(1) && (dst_nsup[1]=src_nsup[nsup_idx])
        i<=length(dst_perm) && (dst_perm[i]=src_perm[i])
    end
    return nothing
end
function _kcopy_mesh_perm!(b::ClusterBackend)
    src_perm=CP.mesh_perm(b.eng)
    src_nsup,nsup_idx=CP.mesh_nsup_src(b.eng)
    n=max(length(b.perm),1)
    @cuda threads=256 blocks=cld(n,256) _copy_mesh_perm_kernel!(b.perm,src_perm,b.nsup,src_nsup,Int32(nsup_idx))
    return nothing
end
function _copy_mesh_order_perm_kernel!(dst_order,src_order,dst_perm,src_perm,dst_nsup,src_nsup,
                                       nsup_idx::Int32,counts,::Val{COPY_PERM},::Val{ALWAYS}) where {COPY_PERM,ALWAYS}
    ALWAYS || (@inbounds counts[CP.CL_BUILD]==Int32(0) && return nothing)
    i=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    @inbounds begin
        i<=length(dst_order) && (dst_order[i]=src_order[i])
        if COPY_PERM
            i==Int32(1) && (dst_nsup[1]=src_nsup[nsup_idx])
            i<=length(dst_perm) && (dst_perm[i]=src_perm[i])
        end
    end
    return nothing
end
@inline function _solver_smem_mesh(s)
    s===nothing && return false
    hasfield(typeof(s),:smem_mesh) && return Bool(getfield(s,:smem_mesh))
    hasfield(typeof(s),:ws) && hasfield(typeof(s.ws),:smem_mesh) && return Bool(getfield(s.ws,:smem_mesh))
    return true
end
@inline _mesh_any_smem(b::ClusterBackend)=_solver_smem_mesh(b.solver) || _solver_smem_mesh(b.dsolver)

function _kcopy_mesh_order_perm!(b::ClusterBackend,always::Bool)
    eng=b.eng
    copy_perm=_mesh_any_smem(b)
    src_order=CP.mesh_order(eng)
    if copy_perm
        src_perm=CP.mesh_perm(eng)
        src_nsup,nsup_idx=CP.mesh_nsup_src(eng)
        n=max(length(b.order),length(b.perm),1)
        @cuda threads=256 blocks=cld(n,256) _copy_mesh_order_perm_kernel!(
            b.order,src_order,b.perm,src_perm,b.nsup,src_nsup,Int32(nsup_idx),eng.list.counts,Val(true),Val(always))
    else
        n=max(length(b.order),1)
        @cuda threads=256 blocks=cld(n,256) _copy_mesh_order_perm_kernel!(
            b.order,src_order,b.order,src_order,b.order,src_order,Int32(1),eng.list.counts,Val(false),Val(always))
    end
    return nothing
end
function _sync_mesh_perm!(b::ClusterBackend)
    _has_mesh(b) || return nothing
    src_perm=CP.mesh_perm(b.eng)
    if b.perm===nothing || length(b.perm)!=length(src_perm)
        b.perm===nothing || (CUDA.synchronize(); CUDA.unsafe_free!(b.perm))
        b.perm=copy(src_perm)
    end
    b.nsup===nothing && (b.nsup=CUDA.zeros(Int32,1))
    _kcopy_mesh_perm!(b)
    return nothing
end

function _cluster_error_kernel!(state,counts,sec::Int64=Int64(0))
    @inbounds begin
        state[NL.DN_ERROR]!=Int64(0) && return nothing
        err=counts[CP.CL_ERR]
        if err==CP.CL_ERR_CAPACITY || err==CP.CL_ERR_SLOW_CAPACITY || err==CP.CL_ERR_EDGE_CAPACITY ||
           err==Int32(8) || err==Int32(9)
            state[NL.DN_ERROR]=NL.DN_CAPACITY_ERROR
            state[NL.DN_VALID]=0
            req=err==CP.CL_ERR_SLOW_CAPACITY ? max(counts[CP.CL_REQ],counts[CP.CL_NSLOW]) :
                (err==CP.CL_ERR_EDGE_CAPACITY ? max(counts[CP.CL_REQ],counts[CP.CL_NEDGE]) : counts[CP.CL_REQ])
            state[NL.DN_REQUIRED]=Int64(req)
            (sec>Int64(0) && err!=Int32(9)) && (state[NL.DN_SECTION]=sec)
        elseif err!=Int32(0) && err!=CP.CL_ERR_FIXED64_OVERFLOW
            state[NL.DN_ERROR]=NL.DN_COORDINATE_ERROR
            state[NL.DN_VALID]=0
        end
    end
    return nothing
end
function _control_valid_kernel!(state)
    @inbounds begin state[NL.DN_ERROR]=0; state[NL.DN_VALID]=1; state[NL.DN_REQUEST]=0 end
    return nothing
end
"""Mark the control block valid (construction, recovery): cluster runs build no ELL list."""
control_valid!(ws)=(@cuda threads=1 blocks=1 _control_valid_kernel!(ws.state); nothing)

function _respa_zero3_kernel!(ax,ay,az)
    i=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    if i<=length(ax)
        z=zero(eltype(ax))
        @inbounds (ax[i]=z; ay[i]=z; az[i]=z)
    end
    return nothing
end

function _respa_axpy3_kernel!(fx,fy,fz,sx,sy,sz,alpha::T) where {T}
    i=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    if i<=length(fx)
        @inbounds (fx[i]=muladd(alpha,sx[i],fx[i]); fy[i]=muladd(alpha,sy[i],fy[i]); fz[i]=muladd(alpha,sz[i],fz[i]))
    end
    return nothing
end

function _enqueue_respa_zero3!(ws,fs::NTuple{3,CuVector{T}};launch::Bool=true,guarded::Bool=true) where {T}
    N=length(fs[1]); N==0 && return nothing; bl=cld(N,256)
    if guarded
        k=@cuda launch=false NL._device_if_valid!(ws.state,_respa_zero3_kernel!,fs...)
        launch && k(ws.state,_respa_zero3_kernel!,fs...;threads=256,blocks=bl)
    else
        k=@cuda launch=false _respa_zero3_kernel!(fs...)
        launch && k(fs...;threads=256,blocks=bl)
    end
    return nothing
end

function _enqueue_respa_axpy3!(ws,f::NTuple{3,CuVector{T}},fs::NTuple{3,CuVector{T}},alpha::T;
                               launch::Bool=true,guarded::Bool=true) where {T}
    N=length(f[1]); N==0 && return nothing; bl=cld(N,256)
    if guarded
        k=@cuda launch=false NL._device_if_valid!(ws.state,_respa_axpy3_kernel!,f...,fs...,alpha)
        launch && k(ws.state,_respa_axpy3_kernel!,f...,fs...,alpha;threads=256,blocks=bl)
    else
        k=@cuda launch=false _respa_axpy3_kernel!(f...,fs...,alpha)
        launch && k(f...,fs...,alpha;threads=256,blocks=bl)
    end
    return nothing
end

function _zero_ev_kernel!(Epot,V)
    i=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    if i<=length(Epot)
        z=zero(eltype(Epot))
        @inbounds (Epot[i]=z; for c in 1:size(V,2); V[i,c]=z; end)
    end
    return nothing
end

function _enqueue_zero_f_ev!(ws,f,Epot,V,energy::Bool;launch::Bool=true,guarded::Bool=true)
    _enqueue_respa_zero3!(ws,f;launch,guarded)
    if energy && length(Epot)>0
        bl=cld(length(Epot),256)
        if guarded
            k=@cuda launch=false NL._device_if_valid!(ws.state,_zero_ev_kernel!,Epot,V)
            launch && k(ws.state,_zero_ev_kernel!,Epot,V;threads=256,blocks=bl)
        else
            k=@cuda launch=false _zero_ev_kernel!(Epot,V)
            launch && k(Epot,V;threads=256,blocks=bl)
        end
    end
    return nothing
end

function _scale_arr_kernel!(a,s)
    i=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    i<=length(a) && (@inbounds a[i]*=s)
    return nothing
end

function _fix_rank2_pass2_kernel!(Epot,s6_2,geom,delta_bg::Float64)
    i=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    i<=length(Epot) || return nothing
    L1,L2,L3=map(Float64,Definitions.box_lengths(geom,Val(3)))
    @inbounds Epot[i]+=eltype(Epot)((delta_bg/(L1*L2*L3))*Float64(s6_2[i]))
    return nothing
end

function _fix_rank2_virial_kernel!(Vg,geom,zsum::Float64)
    i=threadIdx().x
    if i<=3
        L1,L2,L3=map(Float64,Definitions.box_lengths(geom,Val(3)))
        @inbounds Vg[i]+=eltype(Vg)(zsum/(L1*L2*L3))
    end
    return nothing
end
