# Included in ParticleDynamics.DeviceEngine. Low-level device math, warp/block
# reductions, BAOAB atom step primitives, box-wrapping, and 128-bit packed `posq`
# store helpers shared by water and solute/constraint fast-path kernels.

@inline _fp_dot3(a::CC.SVector{3,T},b::CC.SVector{3,T}) where {T}=a[1]*b[1]+a[2]*b[2]+a[3]*b[3]
@inline _fp_sv64(v::CC.SVector{3,T}) where {T}=CC.SVector{3,Float64}(Float64(v[1]),Float64(v[2]),Float64(v[3]))

# Block reductions (blockDim a multiple of 32): warp shuffles, one shared atomic per warp
# into the caller's slot, every thread returns the block total. Distinct calls use distinct
# slots, so a slot is never cleared while another thread still reads it.
@inline function _rw_block_sum(x::Float64,sh,slot::Int)
    threadIdx().x==1 && (@inbounds sh[slot]=0.0)
    sync_threads()
    x+=CUDA.shfl_down_sync(0xffffffff,x,UInt32(16))
    x+=CUDA.shfl_down_sync(0xffffffff,x,UInt32(8))
    x+=CUDA.shfl_down_sync(0xffffffff,x,UInt32(4))
    x+=CUDA.shfl_down_sync(0xffffffff,x,UInt32(2))
    x+=CUDA.shfl_down_sync(0xffffffff,x,UInt32(1))
    ((threadIdx().x-1)&31)==0 && x!=0.0 && Definitions.@red sh[slot]+=x
    sync_threads()
    return @inbounds sh[slot]
end
# Max of non-negative Float32 values as their UInt32 bit patterns (ordered alike).
@inline function _rw_block_max(x::Float32,sh,slot::Int)
    threadIdx().x==1 && (@inbounds sh[slot]=UInt32(0))
    sync_threads()
    x=max(x,CUDA.shfl_down_sync(0xffffffff,x,UInt32(16)))
    x=max(x,CUDA.shfl_down_sync(0xffffffff,x,UInt32(8)))
    x=max(x,CUDA.shfl_down_sync(0xffffffff,x,UInt32(4)))
    x=max(x,CUDA.shfl_down_sync(0xffffffff,x,UInt32(2)))
    x=max(x,CUDA.shfl_down_sync(0xffffffff,x,UInt32(1)))
    ((threadIdx().x-1)&31)==0 && CUDA.atomic_max!(pointer(sh,slot),reinterpret(UInt32,x))
    sync_threads()
    return @inbounds sh[slot]
end
@inline function _rw_latch!(state)
    @inbounds state[NL.DN_ERROR]==0 && (state[NL.DN_ERROR]=NL.DN_FEATURE_ERROR)
    return nothing
end

# Zero-mass (virtual/dummy) sites have inverse mass 0; return 0 instead of 0.5/0 = Inf/NaN.
@inline _half_mass_from_inv(im::T) where {T<:AbstractFloat}=im>zero(T) ? T(0.5)/im : zero(T)

@inline function _rw_baoab_cr(g::Float64,imk::Float64,dt64::Float64)
    gdt=g*dt64
    c=exp(-gdt*imk)
    rr=sqrt((1.0-c*c)*imk/(2.0*gdt))
    return c,rr
end

@inline function _rw_baoab_atom_cr(oldk::CC.SVector{3,Float64},v0k::CC.SVector{3,Float64},
                                   f0k::CC.SVector{3,Float64},imk::Float64,g::Float64,s::Float64,
                                   c::Float64,rr::Float64,h64::Float64,inv_dt64::Float64,
                                   seed::UInt64,step::UInt64,id::Integer,::Type{T},::Val{TRACK}) where {T,TRACK}
    v1=v0k+(h64*imk)*f0k
    xmid=oldk+h64*v1
    xi=philox_normals(T,Val(3),seed,step,id,UInt32(0))
    b1=T(s)*xi[1]; b2=T(s)*xi[2]; b3=T(s)*xi[3]
    beta=CC.SVector{3,Float64}(Float64(b1),Float64(b2),Float64(b3))
    v2=c*v1+rr*beta
    trial=xmid+h64*v2
    if !TRACK
        return v2,trial,zero(T),zero(T)
    end
    if T===Float32
        v1T=CC.SVector{3,Float32}(Float32(v1[1]),Float32(v1[2]),Float32(v1[3]))
        v2T=CC.SVector{3,Float32}(Float32(v2[1]),Float32(v2[2]),Float32(v2[3]))
        f0T=CC.SVector{3,Float32}(Float32(f0k[1]),Float32(f0k[2]),Float32(f0k[3]))
        bT=CC.SVector{3,Float32}(b1,b2,b3)
        du=_fp_dot3(v1T,f0T)
        vbar=0.5f0*(v1T+v2T)
        dq=-Float32(g)*_fp_dot3(vbar,vbar)+_fp_dot3(vbar,bT)*Float32(inv_dt64)
        return v2,trial,du,dq
    else
        du=_fp_dot3(v1,f0k)
        vbar=0.5*(v1+v2)
        dq=-g*_fp_dot3(vbar,vbar)+_fp_dot3(vbar,beta)*inv_dt64
        return v2,trial,du,dq
    end
end

@inline function _rw_baoab_atom_T(oldk::CC.SVector{3,T},v0k::CC.SVector{3,T},
                                  f0k::CC.SVector{3,T},imk::T,g::T,s::T,
                                  c::T,rr::T,hT::T,inv_dtT::T,
                                  seed::UInt64,step::UInt64,id::Integer,::Val{TRACK}) where {T,TRACK}
    ci=hT*imk
    v1=CC.SVector{3,T}(fma(ci,f0k[1],v0k[1]),fma(ci,f0k[2],v0k[2]),fma(ci,f0k[3],v0k[3]))
    du=TRACK ? fma(v1[1],f0k[1],fma(v1[2],f0k[2],v1[3]*f0k[3])) : zero(T)
    xmid=CC.SVector{3,T}(fma(hT,v1[1],oldk[1]),fma(hT,v1[2],oldk[2]),fma(hT,v1[3],oldk[3]))
    xi=philox_normals(T,Val(3),seed,step,id,UInt32(0))
    bt1=s*xi[1]; bt2=s*xi[2]; bt3=s*xi[3]
    v2=CC.SVector{3,T}(fma(c,v1[1],rr*bt1),fma(c,v1[2],rr*bt2),fma(c,v1[3],rr*bt3))
    dq=if TRACK
        vb1=T(0.5)*(v1[1]+v2[1]); vb2=T(0.5)*(v1[2]+v2[2]); vb3=T(0.5)*(v1[3]+v2[3])
        vb2n=fma(vb1,vb1,fma(vb2,vb2,vb3*vb3))
        vbb=fma(vb1,bt1,fma(vb2,bt2,vb3*bt3))
        fma(-g,vb2n,vbb*inv_dtT)
    else
        zero(T)
    end
    trial=CC.SVector{3,T}(fma(hT,v2[1],xmid[1]),fma(hT,v2[2],xmid[2]),fma(hT,v2[3],xmid[3]))
    return v2,trial,du,dq
end

# Constrained-BAOAB water drift step (B1+RATTLE -> O+RATTLE -> A1+A2) at r_n in Float64
# intermediates, matching warp-cooperative DF64 and unfused constrained-BAOAB.
@inline function _rw_baoab_water_f64(old64,u64,f64,f0T,im64,sc,
                                     g1::Float64,s1::Float64,c1::Float64,rr1::Float64,
                                     g2::Float64,s2::Float64,c2::Float64,rr2::Float64,
                                     g3::Float64,s3::Float64,c3::Float64,rr3::Float64,
                                     h64::Float64,inv_dt64::Float64,
                                     seed::UInt64,step::UInt64,id1::Integer,id2::Integer,id3::Integer,
                                     ::Type{T},::Val{UNIFORM},::Val{TRACK}) where {T,UNIFORM,TRACK}
    v1_0=(u64[1]+(h64*im64[1])*f64[1],u64[2]+(h64*im64[2])*f64[2],u64[3]+(h64*im64[3])*f64[3])
    v1,ok1=RWC.rattle_water_fast(old64,v1_0,im64,sc,Val(UNIFORM))
    xi1=philox_normals(T,Val(3),seed,step,id1,UInt32(0))
    xi2=philox_normals(T,Val(3),seed,step,id2,UInt32(0))
    xi3=philox_normals(T,Val(3),seed,step,id3,UInt32(0))
    b11=T(s1)*xi1[1]; b12=T(s1)*xi1[2]; b13=T(s1)*xi1[3]
    b21=T(s2)*xi2[1]; b22=T(s2)*xi2[2]; b23=T(s2)*xi2[3]
    b31=T(s3)*xi3[1]; b32=T(s3)*xi3[2]; b33=T(s3)*xi3[3]
    be1=CC.SVector{3,Float64}(Float64(b11),Float64(b12),Float64(b13))
    be2=CC.SVector{3,Float64}(Float64(b21),Float64(b22),Float64(b23))
    be3=CC.SVector{3,Float64}(Float64(b31),Float64(b32),Float64(b33))
    v2_0=(c1*v1[1]+rr1*be1,c2*v1[2]+rr2*be2,c3*v1[3]+rr3*be3)
    v2,ok2=RWC.rattle_water_fast(old64,v2_0,im64,sc,Val(UNIFORM))
    tr1=(old64[1]+h64*v1[1])+h64*v2[1]
    tr2=(old64[2]+h64*v1[2])+h64*v2[2]
    tr3=(old64[3]+h64*v1[3])+h64*v2[3]
    if !TRACK
        z=zero(T)
        return v2,(tr1,tr2,tr3),(z,z,z),(z,z,z),ok1 & ok2
    end
    if T===Float32
        v1T1=CC.SVector{3,Float32}(Float32(v1[1][1]),Float32(v1[1][2]),Float32(v1[1][3]))
        v1T2=CC.SVector{3,Float32}(Float32(v1[2][1]),Float32(v1[2][2]),Float32(v1[2][3]))
        v1T3=CC.SVector{3,Float32}(Float32(v1[3][1]),Float32(v1[3][2]),Float32(v1[3][3]))
        v2T1=CC.SVector{3,Float32}(Float32(v2[1][1]),Float32(v2[1][2]),Float32(v2[1][3]))
        v2T2=CC.SVector{3,Float32}(Float32(v2[2][1]),Float32(v2[2][2]),Float32(v2[2][3]))
        v2T3=CC.SVector{3,Float32}(Float32(v2[3][1]),Float32(v2[3][2]),Float32(v2[3][3]))
        du1=_fp_dot3(v1T1,f0T[1]); du2=_fp_dot3(v1T2,f0T[2]); du3=_fp_dot3(v1T3,f0T[3])
        vb1=0.5f0*(v1T1+v2T1); vb2=0.5f0*(v1T2+v2T2); vb3=0.5f0*(v1T3+v2T3)
        idt=Float32(inv_dt64)
        dq1=-Float32(g1)*_fp_dot3(vb1,vb1)+_fp_dot3(vb1,CC.SVector{3,Float32}(b11,b12,b13))*idt
        dq2=-Float32(g2)*_fp_dot3(vb2,vb2)+_fp_dot3(vb2,CC.SVector{3,Float32}(b21,b22,b23))*idt
        dq3=-Float32(g3)*_fp_dot3(vb3,vb3)+_fp_dot3(vb3,CC.SVector{3,Float32}(b31,b32,b33))*idt
        return v2,(tr1,tr2,tr3),(du1,du2,du3),(dq1,dq2,dq3),ok1 & ok2
    else
        du1=_fp_dot3(v1[1],f64[1]); du2=_fp_dot3(v1[2],f64[2]); du3=_fp_dot3(v1[3],f64[3])
        vb1=0.5*(v1[1]+v2[1]); vb2=0.5*(v1[2]+v2[2]); vb3=0.5*(v1[3]+v2[3])
        dq1=-g1*_fp_dot3(vb1,vb1)+_fp_dot3(vb1,be1)*inv_dt64
        dq2=-g2*_fp_dot3(vb2,vb2)+_fp_dot3(vb2,be2)*inv_dt64
        dq3=-g3*_fp_dot3(vb3,vb3)+_fp_dot3(vb3,be3)*inv_dt64
        return v2,(tr1,tr2,tr3),(du1,du2,du3),(dq1,dq2,dq3),ok1 & ok2
    end
end

@inline function _rw_baoab_water_T(oldT,uT,f0T,im,sc,
                                   g1::T,s1::T,c1::T,rr1::T,
                                   g2::T,s2::T,c2::T,rr2::T,
                                   g3::T,s3::T,c3::T,rr3::T,
                                   hT::T,inv_dtT::T,
                                   seed::UInt64,step::UInt64,id1::Integer,id2::Integer,id3::Integer,
                                   ::Val{UNIFORM},::Val{TRACK}) where {T,UNIFORM,TRACK}
    c1i=hT*im[1]; c2i=hT*im[2]; c3i=hT*im[3]
    v1_0=(CC.SVector{3,T}(fma(c1i,f0T[1][1],uT[1][1]),fma(c1i,f0T[1][2],uT[1][2]),fma(c1i,f0T[1][3],uT[1][3])),
          CC.SVector{3,T}(fma(c2i,f0T[2][1],uT[2][1]),fma(c2i,f0T[2][2],uT[2][2]),fma(c2i,f0T[2][3],uT[2][3])),
          CC.SVector{3,T}(fma(c3i,f0T[3][1],uT[3][1]),fma(c3i,f0T[3][2],uT[3][2]),fma(c3i,f0T[3][3],uT[3][3])))
    v1,ok1=RWC.rattle_water_fast(oldT,v1_0,im,sc,Val(UNIFORM))
    xi1=philox_normals(T,Val(3),seed,step,id1,UInt32(0))
    xi2=philox_normals(T,Val(3),seed,step,id2,UInt32(0))
    xi3=philox_normals(T,Val(3),seed,step,id3,UInt32(0))
    bt1=CC.SVector{3,T}(s1*xi1[1],s1*xi1[2],s1*xi1[3])
    bt2=CC.SVector{3,T}(s2*xi2[1],s2*xi2[2],s2*xi2[3])
    bt3=CC.SVector{3,T}(s3*xi3[1],s3*xi3[2],s3*xi3[3])
    v2_0=(CC.SVector{3,T}(fma(c1,v1[1][1],rr1*bt1[1]),fma(c1,v1[1][2],rr1*bt1[2]),fma(c1,v1[1][3],rr1*bt1[3])),
          CC.SVector{3,T}(fma(c2,v1[2][1],rr2*bt2[1]),fma(c2,v1[2][2],rr2*bt2[2]),fma(c2,v1[2][3],rr2*bt2[3])),
          CC.SVector{3,T}(fma(c3,v1[3][1],rr3*bt3[1]),fma(c3,v1[3][2],rr3*bt3[2]),fma(c3,v1[3][3],rr3*bt3[3])))
    v2,ok2=RWC.rattle_water_fast(oldT,v2_0,im,sc,Val(UNIFORM))
    tr1=CC.SVector{3,T}(fma(hT,v2[1][1],fma(hT,v1[1][1],oldT[1][1])),fma(hT,v2[1][2],fma(hT,v1[1][2],oldT[1][2])),fma(hT,v2[1][3],fma(hT,v1[1][3],oldT[1][3])))
    tr2=CC.SVector{3,T}(fma(hT,v2[2][1],fma(hT,v1[2][1],oldT[2][1])),fma(hT,v2[2][2],fma(hT,v1[2][2],oldT[2][2])),fma(hT,v2[2][3],fma(hT,v1[2][3],oldT[2][3])))
    tr3=CC.SVector{3,T}(fma(hT,v2[3][1],fma(hT,v1[3][1],oldT[3][1])),fma(hT,v2[3][2],fma(hT,v1[3][2],oldT[3][2])),fma(hT,v2[3][3],fma(hT,v1[3][3],oldT[3][3])))
    if !TRACK
        z=zero(T)
        return v2,(tr1,tr2,tr3),(z,z,z),(z,z,z),ok1 & ok2
    end
    du1=_fp_dot3(v1[1],f0T[1]); du2=_fp_dot3(v1[2],f0T[2]); du3=_fp_dot3(v1[3],f0T[3])
    vb1=T(0.5)*(v1[1]+v2[1]); vb2=T(0.5)*(v1[2]+v2[2]); vb3=T(0.5)*(v1[3]+v2[3])
    dq1=fma(-g1,_fp_dot3(vb1,vb1),_fp_dot3(vb1,bt1)*inv_dtT)
    dq2=fma(-g2,_fp_dot3(vb2,vb2),_fp_dot3(vb2,bt2)*inv_dtT)
    dq3=fma(-g3,_fp_dot3(vb3,vb3),_fp_dot3(vb3,bt3)*inv_dtT)
    return v2,(tr1,tr2,tr3),(du1,du2,du3),(dq1,dq2,dq3),ok1 & ok2
end

@inline function _rw_wrap_box(p::T,L::T,invL::T) where {T}
    return _wrap(fma(-L,round(p*invL),p),L)
end

# 0-ULP branch-skip fast path for Float32(RWC._mic_ff(a, b, L, invL)):
# for |a - b| <= 0.499*L, round((a - b) * invL) == 0 is mathematically guaranteed,
# so Float32(two_diff(a, b)) === a - b identically (~98%+ of water H atoms skip _mic_ff).
@inline function _rw_mic_f32(a::Float32,b::Float32,L::Float32,invL::Float32)
    dx=a-b
    return abs(dx)<=0.499f0*L ? dx : Float32(RWC._mic_ff(a,b,L,invL))
end

@inline function _rw_mic_ff(a::Float32,b::Float32,L::Float32,invL::Float32)
    dx=a-b
    return abs(dx)<=0.499f0*L ? RWC.two_diff(a,b) : RWC._mic_ff(a,b,L,invL)
end

# True 16-byte aligned 128-bit vector global store (NVPTX STG.E.128) for packed Float32 `posq`.
let (sig, cast, ptr) = VERSION >= v"1.12-" ?
        ("ptr addrspace(1) %p", "", "ptr addrspace(1) %p") :
        ("i8 addrspace(1)* %p", "%q = bitcast i8 addrspace(1)* %p to <4 x float> addrspace(1)*\n        ", "<4 x float> addrspace(1)* %q")
    ir = """
    define void @entry($sig, float %x, float %y, float %z, float %w) #0 {
        $(cast)%v0 = insertelement <4 x float> undef, float %x, i32 0
        %v1 = insertelement <4 x float> %v0, float %y, i32 1
        %v2 = insertelement <4 x float> %v1, float %z, i32 2
        %v3 = insertelement <4 x float> %v2, float %w, i32 3
        store <4 x float> %v3, $ptr, align 16
        ret void
    }
    attributes #0 = { alwaysinline nounwind }
    """
    @eval @inline function _rw_stg_v4f32!(a,idx::Int32,x::Float32,y::Float32,z::Float32,w::Float32)
        p=pointer(a,idx)
        Base.llvmcall(($ir, "entry"), Cvoid, Tuple{Core.LLVMPtr{NTuple{4,Float32},1},Float32,Float32,Float32,Float32}, p, x, y, z, w)
        return nothing
    end
end

@inline function _rw_pack_posq_s0!(posq_cfg,j::Int32,s0::Int32,p1::Float32,p2::Float32,p3::Float32,
                                   Lx::Float32,Ly::Float32,Lz::Float32,
                                   iLx::Float32,iLy::Float32,iLz::Float32,
                                   ::Val{PACK_POSQ},::Val{CHARGED}) where {PACK_POSQ,CHARGED}
    PACK_POSQ || return nothing
    posq,_,bcx_f,bcy_f,bcz_f,q_arr=posq_cfg
    @inbounds begin
        s=s0+Int32(1)
        c=(s0>>Int32(3))+Int32(1)
        kx=round((p1-CUDA.Const(bcx_f)[c]*Lx)*iLx)
        ky=round((p2-CUDA.Const(bcy_f)[c]*Ly)*iLy)
        kz=round((p3-CUDA.Const(bcz_f)[c]*Lz)*iLz)
        _rw_stg_v4f32!(posq,s,muladd(-kx,Lx,p1),muladd(-ky,Ly,p2),muladd(-kz,Lz,p3),
                       CHARGED ? Float32(CUDA.Const(q_arr)[j]) : 0.0f0)
    end
    return nothing
end

@inline function _rw_pack_posq_s0!(posq_cfg,j::Int32,::Nothing,p1::Float32,p2::Float32,p3::Float32,
                                   Lx::Float32,Ly::Float32,Lz::Float32,
                                   iLx::Float32,iLy::Float32,iLz::Float32,
                                   ::Val{PACK_POSQ},::Val{CHARGED}) where {PACK_POSQ,CHARGED}
    PACK_POSQ || return nothing
    s0=@inbounds CUDA.Const(posq_cfg[2])[j]
    return _rw_pack_posq_s0!(posq_cfg,j,s0,p1,p2,p3,Lx,Ly,Lz,iLx,iLy,iLz,Val(PACK_POSQ),Val(CHARGED))
end

@inline function _rw_pack_posq!(posq_cfg,j::Int32,p1::Float32,p2::Float32,p3::Float32,
                                Lx::Float32,Ly::Float32,Lz::Float32,
                                iLx::Float32,iLy::Float32,iLz::Float32,
                                ::Val{PACK_POSQ},::Val{CHARGED}) where {PACK_POSQ,CHARGED}
    return _rw_pack_posq_s0!(posq_cfg,j,nothing,p1,p2,p3,Lx,Ly,Lz,iLx,iLy,iLz,Val(PACK_POSQ),Val(CHARGED))
end

@inline function _rw_posq_cfg(run,pack_posq::Bool)
    pack_posq || return nothing,false
    b=run.cluster; eng=b.eng; L=eng.list
    charged=eng.coulomb && b.q!==nothing
    return (L.posq,L.slot_of,L.bcx_f,L.bcy_f,L.bcz_f,charged ? b.q : L.qs),charged
end

@inline function _rw_load_sbox_f32!(sbox,geom,tid::Int32)
    @inbounds if tid<Int32(3)
        b=Definitions.box_lengths(geom,Val(3))
        L=tid==Int32(0) ? Float32(b[1]) : (tid==Int32(1) ? Float32(b[2]) : Float32(b[3]))
        sbox[tid+Int32(1)]=L
        sbox[tid+Int32(4)]=inv(L)
    end
    sync_threads()
    return nothing
end

@inline function _reduce_flags_T!(state,flags,rb::Float32,rp::Float32,bad::Bool,lane::Int32,::Val{FIXED}) where {FIXED}
    if FIXED
        if CUDA.vote_any_sync(0xffffffff,bad) && lane==Int32(0)
            infu=reinterpret(UInt32,Inf32)
            CUDA.atomic_max!(pointer(flags,1),infu)
            CUDA.atomic_max!(pointer(flags,2),infu)
            @inbounds state[NL.DN_ERROR]=NL.DN_COORDINATE_ERROR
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

# Compile-time dispatch between real Dekker-Knuth FloatFloat (`:df64`, `Val(true)`) and
# native Float32 (`:f32`, `Val(false)`) 3-lane warp-cooperative SETTLE + RATTLE.
@inline _rw_local_old(r::Float32,o::Float32,L::Float32,iL::Float32,sub::Int32,::Val{true})=
    sub==Int32(0) ? RWC.FloatFloat(0.0f0,0.0f0) : _rw_mic_ff(r,o,L,iL)
@inline _rw_local_old(r::Float32,o::Float32,L::Float32,iL::Float32,sub::Int32,::Val{false})=
    sub==Int32(0) ? 0.0f0 : _rw_mic_f32(r,o,L,iL)
@inline _rw_rattle_bonds(ox,oy,oz,sub::Int32,L0::Int32,::Val{true})=
    RWC.rattle_water_warp_df64_bonds(ox,oy,oz,sub,L0)
@inline _rw_rattle_bonds(ox,oy,oz,sub::Int32,L0::Int32,::Val{false})=
    RWC.rattle_water_warp_f32_bonds(ox,oy,oz,sub,L0)
@inline _rw_rattle_d(dax,day,daz,ux::Float32,uy::Float32,uz::Float32,sc_df,sub::Int32,L0::Int32,::Val{true})=
    RWC.rattle_water_warp_df64_d(dax,day,daz,ux,uy,uz,sc_df,sub,L0)
@inline _rw_rattle_d(dax,day,daz,ux::Float32,uy::Float32,uz::Float32,sc_df,sub::Int32,L0::Int32,::Val{false})=
    RWC.rattle_water_warp_f32_d(dax,day,daz,ux,uy,uz,sc_df,sub,L0)
@inline _rw_rattle_s(ox,oy,oz,ux::Float32,uy::Float32,uz::Float32,sc_df,sub::Int32,L0::Int32,::Val{true})=
    RWC.rattle_water_warp_df64_s(ox,oy,oz,ux,uy,uz,sc_df,sub,L0)
@inline _rw_rattle_s(ox,oy,oz,ux::Float32,uy::Float32,uz::Float32,sc_df,sub::Int32,L0::Int32,::Val{false})=
    RWC.rattle_water_warp_f32_s(ox,oy,oz,ux,uy,uz,sc_df,sub,L0)

@inline function _rw_settle_vv_step(ox::Float32,oy::Float32,oz::Float32,oldx,oldy,oldz,
                                    vhx::Float32,vhy::Float32,vhz::Float32,
                                    dt_df::RWC.FloatFloat,dtT::Float32,sc_df::RWC.SettleDF64,
                                    sub::Int32,L0::Int32,::Val{true})
    tx=oldx+dt_df*RWC.FloatFloat(vhx,0.0f0)
    ty=oldy+dt_df*RWC.FloatFloat(vhy,0.0f0)
    tz=oldz+dt_df*RWC.FloatFloat(vhz,0.0f0)
    nx,ny,nz,dxx,dxy,dxz,ok=RWC.settle_water_warp_df64_s(oldx,oldy,oldz,tx,ty,tz,sc_df,sub,L0)
    p1=Float32(RWC.FloatFloat(ox,0.0f0)+nx); p2=Float32(RWC.FloatFloat(oy,0.0f0)+ny); p3=Float32(RWC.FloatFloat(oz,0.0f0)+nz)
    return p1,p2,p3,Float32(nx-oldx),Float32(ny-oldy),Float32(nz-oldz),dxx,dxy,dxz,ok
end
@inline function _rw_settle_vv_step(ox::Float32,oy::Float32,oz::Float32,oldx::Float32,oldy::Float32,oldz::Float32,
                                    vhx::Float32,vhy::Float32,vhz::Float32,
                                    ::RWC.FloatFloat,dtT::Float32,sc_df::RWC.SettleDF64,
                                    sub::Int32,L0::Int32,::Val{false})
    tx=fma(dtT,vhx,oldx); ty=fma(dtT,vhy,oldy); tz=fma(dtT,vhz,oldz)
    nx,ny,nz,dxx,dxy,dxz,ok=RWC.settle_water_warp_f32_s(oldx,oldy,oldz,tx,ty,tz,sc_df,sub,L0)
    return ox+nx,oy+ny,oz+nz,nx-oldx,ny-oldy,nz-oldz,dxx,dxy,dxz,ok
end

@inline function _rw_settle_baoab_step(ox::Float32,oy::Float32,oz::Float32,oldx,oldy,oldz,
                                       v1x::Float32,v1y::Float32,v1z::Float32,
                                       v2x::Float32,v2y::Float32,v2z::Float32,
                                       h_df::RWC.FloatFloat,dtT::Float32,sc_df::RWC.SettleDF64,
                                       sub::Int32,L0::Int32,::Val{true})
    tx=oldx+h_df*RWC.two_sum(v1x,v2x)
    ty=oldy+h_df*RWC.two_sum(v1y,v2y)
    tz=oldz+h_df*RWC.two_sum(v1z,v2z)
    nx,ny,nz,dxx,dxy,dxz,ok=RWC.settle_water_warp_df64_s(oldx,oldy,oldz,tx,ty,tz,sc_df,sub,L0)
    p1=Float32(RWC.FloatFloat(ox,0.0f0)+nx); p2=Float32(RWC.FloatFloat(oy,0.0f0)+ny); p3=Float32(RWC.FloatFloat(oz,0.0f0)+nz)
    return p1,p2,p3,Float32(nx-oldx),Float32(ny-oldy),Float32(nz-oldz),dxx,dxy,dxz,ok
end
@inline function _rw_settle_baoab_step(ox::Float32,oy::Float32,oz::Float32,oldx::Float32,oldy::Float32,oldz::Float32,
                                       v1x::Float32,v1y::Float32,v1z::Float32,
                                       v2x::Float32,v2y::Float32,v2z::Float32,
                                       ::RWC.FloatFloat,dtT::Float32,sc_df::RWC.SettleDF64,
                                       sub::Int32,L0::Int32,::Val{false})
    h32=0.5f0*dtT
    tx=fma(h32,v1x+v2x,oldx); ty=fma(h32,v1y+v2y,oldy); tz=fma(h32,v1z+v2z,oldz)
    nx,ny,nz,dxx,dxy,dxz,ok=RWC.settle_water_warp_f32_s(oldx,oldy,oldz,tx,ty,tz,sc_df,sub,L0)
    return ox+nx,oy+ny,oz+nz,nx-oldx,ny-oldy,nz-oldz,dxx,dxy,dxz,ok
end

include("MixedDF64Helpers.jl")
