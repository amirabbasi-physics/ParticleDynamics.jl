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
    for off in (16,8,4,2,1)
        x+=CUDA.shfl_down_sync(0xffffffff,x,off)
    end
    ((threadIdx().x-1)&31)==0 && x!=0.0 && Definitions.@red sh[slot]+=x
    sync_threads()
    return @inbounds sh[slot]
end
# Max of non-negative Float32 values as their UInt32 bit patterns (ordered alike).
@inline function _rw_block_max(x::Float32,sh,slot::Int)
    threadIdx().x==1 && (@inbounds sh[slot]=UInt32(0))
    sync_threads()
    for off in (16,8,4,2,1)
        x=max(x,CUDA.shfl_down_sync(0xffffffff,x,off))
    end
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

@inline function _rw_wrap_box(p::T,L::T,invL::T) where {T}
    return _wrap(fma(-L,round(p*invL),p),L)
end

# True 16-byte aligned 128-bit vector global store (NVPTX STG.E.128) for packed Float32 `posq`.
@inline function _rw_stg_v4f32!(a,idx::Int32,x::Float32,y::Float32,z::Float32,w::Float32)
    p=pointer(a,idx)
    Base.llvmcall(("""
    define void @entry(ptr addrspace(1) %p, float %x, float %y, float %z, float %w) #0 {
        %v0 = insertelement <4 x float> undef, float %x, i32 0
        %v1 = insertelement <4 x float> %v0, float %y, i32 1
        %v2 = insertelement <4 x float> %v1, float %z, i32 2
        %v3 = insertelement <4 x float> %v2, float %w, i32 3
        store <4 x float> %v3, ptr addrspace(1) %p, align 16
        ret void
    }
    attributes #0 = { alwaysinline nounwind }
    """, "entry"), Cvoid, Tuple{Core.LLVMPtr{NTuple{4,Float32},1},Float32,Float32,Float32,Float32}, p, x, y, z, w)
    return nothing
end

@inline function _rw_pack_posq!(posq_cfg,j::Int32,p1::Float32,p2::Float32,p3::Float32,
                                Lx::Float32,Ly::Float32,Lz::Float32,
                                iLx::Float32,iLy::Float32,iLz::Float32,
                                ::Val{PACK_POSQ},::Val{CHARGED}) where {PACK_POSQ,CHARGED}
    PACK_POSQ || return nothing
    posq,slot_of,bcx_f,bcy_f,bcz_f,q_arr=posq_cfg
    @inbounds begin
        s0=CUDA.Const(slot_of)[j]
        s=s0+Int32(1)
        c=(s0>>Int32(3))+Int32(1)
        kx=round((p1-CUDA.Const(bcx_f)[c]*Lx)*iLx)
        ky=round((p2-CUDA.Const(bcy_f)[c]*Ly)*iLy)
        kz=round((p3-CUDA.Const(bcz_f)[c]*Lz)*iLz)
        _rw_stg_v4f32!(posq,s,muladd(-kx,Lx,p1),muladd(-ky,Ly,p2),muladd(-kz,Lz,p3),
                       CHARGED ? CUDA.Const(q_arr)[j] : 0.0f0)
    end
    return nothing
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
