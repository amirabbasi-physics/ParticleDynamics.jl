# BAOAB (and GSM, whose staged stages are identical)
# inside the captured step graph. One kernel runs B1·A1·O·A2 per particle (no
# force is needed between them); B2 follows the force evaluation. Noise is
# Philox keyed on the particle tag and the device step, so it is graph-safe and
# independent of spatial sorting.
#
# The former staged BAOAB bookkeeping is reproduced exactly:
#   B (both halves): v += dt/(2m)·f;  dU += v·f (power, after the kick)
#   O: c = exp(-γ dt/m), β = noise·ξ (noise = √(2γT·dt_spec)),
#      v' = c v + √((1-c²)/(2γ dt m))·β,  v̄ = (v+v')/2,
#      dq += -γ|v̄|² + v̄·β/dt
#   B2 also writes Ekin = m|v|²/2.
# O-step coefficients (c, rr) and GJF velocity updates use Float64 intermediates;
# BAOAB/BAOA/GSM velocity, position, and heat arithmetic runs in state precision T.
# BAOA kicks B1 with the full dt (staged passes 2dt to the B kernel); its
# `power` + `kinetic_refresh` stages equal a B2 with zero kick (dU += v·f, Ekin).
# VV/GJF (Grønbech-Jensen–Farago, `_vv_pos*`/`_vv_vel*`): positions from v, the
# old force and β; the old force is saved into the state's f0 slots (sorted with
# the particles) before the force kernel overwrites f; the velocity update uses
# f0, f and the same β (Philox redrawn), with the staged heat sign dq −= ….

const LANGEVIN_BAOAB=UInt8(1) # also GSM
const LANGEVIN_BAOA=UInt8(2)
const LANGEVIN_GJF=UInt8(3)

# Scalar water BAOAB constants when every rigid water shares identical O and H
# friction/noise/mass parameters (eliminates per-atom gamma/noise/c/rr global loads).
struct WaterBaoabConsts
    uniform::Bool
    gO::Float64; sO::Float64; cO::Float64; rrO::Float64
    gH::Float64; sH::Float64; cH::Float64; rrH::Float64
end
WaterBaoabConsts() = WaterBaoabConsts(false, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

struct LangevinData{T,V<:CuArray{T,1},Vf<:CuArray,I,F,B}
    scheme::UInt8
    f0::F           # GJF: the state's old-force slots (NTuple); otherwise nothing
    gamma::V        # spec-owned, permuted in place by sorting
    noise::V        # spec-owned noise scale √(2γT dt_spec), permuted in place
    dq::Vf
    dU::Vf
    Ekin::V
    tags::I         # Int32 particle ids (SimulationState.tag) or `nothing` (slot = id)
    seed::UInt64
    c64::CuVector{Float64}     # precomputed exp(-γ dt / m) in Float64 (empty for GJF)
    rr64::CuVector{Float64}    # precomputed √((1 - c²)/(2 γ dt m)) in Float64 (empty for GJF)
    cT::V                      # precomputed c in T (empty for GJF)
    rrT::V                     # precomputed rr in T (empty for GJF)
    wconsts::WaterBaoabConsts  # uniform rigid-water scalar BAOAB parameters
    track_thermo::Bool         # false for baoab_fast (omits per-step dU/dq accumulation)
    uniform_cr::Bool           # true when gamma, c, rr are uniform across all particles
    g0::T                      # uniform scalar gamma (valid when uniform_cr)
    c0::T                      # uniform scalar c = exp(-γ dt/m) in T (valid when uniform_cr)
    rr0::T                     # uniform scalar rr = √((1-c²)/(2γ dt m)) in T (valid when uniform_cr)
    v1_buf::B                  # scratch NTuple{D,CuVector{T}} for constrained BAOAB/BAOA (or nothing)
end
function LangevinData(scheme::UInt8, f0, gamma::V, noise::V, dq::Vf, dU::Vf, Ekin::V, tags, seed::UInt64,
                      c64::CuVector{Float64}, rr64::CuVector{Float64}, cT::V, rrT::V,
                      wconsts::WaterBaoabConsts, track_thermo::Bool, v1_buf=nothing) where {T,V<:CuArray{T,1},Vf<:CuArray}
    if !isempty(c64) && !isempty(gamma)
        cmin, cmax = extrema(c64)
        rrmin, rrmax = extrema(rr64)
        gmin, gmax = extrema(gamma)
        uniform_cr = (cmin == cmax) && (rrmin == rrmax) && (gmin == gmax)
        g0 = T(gmin); c0 = T(cmin); rr0 = T(rrmin)
    else
        uniform_cr = false
        g0 = zero(T); c0 = zero(T); rr0 = zero(T)
    end
    return LangevinData{T,V,Vf,typeof(tags),typeof(f0),typeof(v1_buf)}(scheme, f0, gamma, noise, dq, dU, Ekin, tags, seed,
                                                     c64, rr64, cT, rrT, wconsts, track_thermo,
                                                     uniform_cr, g0, c0, rr0, v1_buf)
end
LangevinData(scheme::UInt8, f0, gamma::V, noise::V, dq::Vf, dU::Vf, Ekin::V, tags, seed::UInt64,
             c64::CuVector{Float64}, rr64::CuVector{Float64}, cT::V, rrT::V,
             wconsts::WaterBaoabConsts) where {T,V<:CuArray{T,1},Vf<:CuArray} =
    LangevinData(scheme, f0, gamma, noise, dq, dU, Ekin, tags, seed, c64, rr64, cT, rrT, wconsts, true, nothing)

@inline _noise_id(tags::Nothing,i)=i
@inline _noise_id(tags,i)=@inbounds tags[i]

@inline _baoab_gamma(g::T,i) where {T}=g
@inline _baoab_gamma(g::CuDeviceVector{T},i) where {T}=@inbounds g[i]

@inline _baoab_cr(cr::Tuple{T,T},g::T,dt::T,mass::T,fx,i) where {T}=cr
@inline _baoab_cr(cr::Tuple{<:CuDeviceVector{T},<:CuDeviceVector{T}},g::T,dt::T,mass::T,fx,i) where {T}=
    (@inbounds cr[1][i],@inbounds cr[2][i])
@inline function _baoab_cr(::Nothing,g::T,dt::T,mass::T,fx,i) where {T}
    dtA=Float64(dt); mA=Float64(mass)
    imA=inv_mass64(fx,mA,mass,i)
    gA=Float64(g); gdt=gA*dtA
    c64=exp(-gdt*imA)
    rr64=(gdt>0.0 && imA>0.0) ? sqrt(max(-expm1(-2.0*gdt*imA),0.0)*imA/(2.0*gdt)) : 0.0
    return T(c64),T(rr64)
end

# Precomputed (c, rr) selection (host, outside stream capture):
# - uniform (gamma, c, rr): pass scalars (zero global loads, immune to spatial sorting)
# - non-uniform without spatial sorting: pass precomputed (cT, rrT) device arrays
# - non-uniform with spatial sorting (cT/rrT are not permuted by OrderingWorkspace) or empty cT:
#   pass `nothing` to compute from permuted gamma/inv_mass
function _langevin_cr(run,th::LangevinData)
    th.uniform_cr && return (th.c0,th.rr0)
    (!isempty(th.cT) && run.ordering===nothing) && return (th.cT,th.rrT)
    return nothing
end
_langevin_gamma(th::LangevinData)=th.uniform_cr ? th.g0 : th.gamma

@inline _get(t::NTuple{D},i) where {D}=ntuple(d->@inbounds(t[d][i]),Val(D))
@inline function _put!(t::NTuple{D},i,x) where {D}
    for d in 1:D; @inbounds t[d][i]=x[d]; end
    return nothing
end
@inline _dot(a::NTuple{D},b::NTuple{D}) where {D}=sum(ntuple(d->a[d]*b[d],Val(D)))
@inline function _wrap(x::T,L::T) where {T}
    h=T(0.5)*L
    y=x-L*round(x/L)
    y=ifelse(y>=h,y-L,y)
    y=ifelse(y< -h,y+L,y)
    return y
end

function _baoa_kernel!(r::NTuple{D,<:CuDeviceVector{T}},v::NTuple{D,<:CuDeviceVector{T}},
                       f::NTuple{D,<:CuDeviceVector{Tf}},gamma,noise,cr,dq,dU,tags,state,
                       seed::UInt64,dt::T,inv_dt::T,mass::T,box,kick::T,fx,::Val{TRACK}) where {D,T,Tf,TRACK}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(r[1]) && return nothing
    @inbounds begin
        h=kick_coef(fx,(kick/T(2))/mass,kick,mass,i)               # kick = dt (BAOAB) or 2dt (BAOA)
        fi=map(T,_get(f,i))
        v1=map((a,b)->muladd(h,b,a),_get(v,i),fi)                  # B1
        if TRACK
            dU[i]+=eltype(dU)(_dot(v1,fi))
        end
        g=_baoab_gamma(gamma,i)
        c,rr=_baoab_cr(cr,g,dt,mass,fx,i)
        s=noise[i]
        step=UInt64(state[NL.DN_STEP]); id=_noise_id(tags,i)
        xi=philox_normals_fast(T,Val(D),seed,step,id,UInt32(0),Tf)         # fast-SFU F32 in :mixed, strict FP64 in :f64
        beta=noise_add(fx,map(z->s*z,xi),T,Val(D),seed,step,id,i,true)
        v2=map((a,b)->muladd(c,a,rr*b),v1,beta)                    # O
        vbar=map((a,b)->T(0.5)*(a+b),v1,v2)
        if TRACK
            dq[i]+=eltype(dq)(muladd(-g,_dot(vbar,vbar),_dot(vbar,beta)*inv_dt))
        end
        _put!(v,i,v2)
        r0=_get(r,i)
        x2=map((a,b)->muladd(dt,b,a),r0,vbar)                      # A1 + A2
        displace!(fx,i,map((a,b)->a-b,x2,r0))
        _put!(r,i,map((a,L)->_wrap(a,L),x2,Definitions.box_lengths(box,Val(D))))
    end
    return nothing
end

# Split BAOAB/BAOA: when a feature samples positions after A1 (collision
# counting, as staged), B1·A1 and O·A2 run as two kernels with a neighbor check
# and a sample in between. Positions and velocities are rounded to T between
# the halves (staged rounds after every stage as well); the noise draw is the
# same (Philox counter per step and particle).
_split_baoa(run,th::LangevinData)=th.scheme!=LANGEVIN_GJF && any_half_drift_sample(run)

function _ba_kernel!(r::NTuple{D,<:CuDeviceVector{T}},v::NTuple{D,<:CuDeviceVector{T}},
                     f::NTuple{D,<:CuDeviceVector{Tf}},dU,dt::T,mass::T,box,kick::T,fx,::Val{TRACK}) where {D,T,Tf,TRACK}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(r[1]) && return nothing
    @inbounds begin
        h=kick_coef(fx,(kick/T(2))/mass,kick,mass,i)
        fi=map(T,_get(f,i))
        v1=map((a,b)->muladd(h,b,a),_get(v,i),fi)                  # B1
        if TRACK
            dU[i]+=eltype(dU)(_dot(v1,fi))
        end
        r0=_get(r,i)
        half_dt=T(0.5)*dt
        x=map((a,b)->muladd(half_dt,b,a),r0,v1)                    # A1
        displace!(fx,i,map((a,b)->a-b,x,r0))
        _put!(v,i,v1)
        _put!(r,i,map((a,L)->_wrap(a,L),x,Definitions.box_lengths(box,Val(D))))
    end
    return nothing
end

function _oa_kernel!(r::NTuple{D,<:CuDeviceVector{T}},v::NTuple{D,<:CuDeviceVector{T}},gamma,noise,cr,dq,tags,state,
                     seed::UInt64,dt::T,inv_dt::T,mass::T,box,fx,::Val{TRACK}) where {D,T,TRACK}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(r[1]) && return nothing
    @inbounds begin
        v1=_get(v,i)
        g=_baoab_gamma(gamma,i)
        c,rr=_baoab_cr(cr,g,dt,mass,fx,i)
        s=noise[i]
        step=UInt64(state[NL.DN_STEP]); id=_noise_id(tags,i)
        Tf_n=dq===nothing ? T : eltype(dq)
        xi=philox_normals_fast(T,Val(D),seed,step,id,UInt32(0),Tf_n)
        beta=noise_add(fx,map(z->s*z,xi),T,Val(D),seed,step,id,i,true)
        v2=map((a,b)->muladd(c,a,rr*b),v1,beta)                    # O
        if TRACK
            vbar=map((a,b)->T(0.5)*(a+b),v1,v2)
            dq[i]+=eltype(dq)(muladd(-g,_dot(vbar,vbar),_dot(vbar,beta)*inv_dt))
        end
        r0=_get(r,i)
        half_dt=T(0.5)*dt
        x2=map((a,b)->muladd(half_dt,b,a),r0,v2)                   # A2
        displace!(fx,i,map((a,b)->a-b,x2,r0))
        _put!(v,i,v2)
        _put!(r,i,map((a,L)->_wrap(a,L),x2,Definitions.box_lengths(box,Val(D))))
    end
    return nothing
end

_ba_args(run,th::LangevinData)=(run.r,run.v,run.f,th.track_thermo ? th.dU : nothing,run.dt,run.mass,
    run.neighbors.geom,th.scheme==LANGEVIN_BAOA ? 2*run.dt : run.dt,run.fx,Val(th.track_thermo))
_oa_args(run,th::LangevinData)=(run.r,run.v,_langevin_gamma(th),th.noise,_langevin_cr(run,th),
    th.track_thermo ? th.dq : nothing,th.tags,run.neighbors.state,th.seed,run.dt,inv(run.dt),
    run.mass,run.neighbors.geom,run.fx,Val(th.track_thermo))
function enqueue_ba!(run,th::LangevinData)
    s=run.neighbors.state; N=length(run.r[1])
    @cuda threads=256 blocks=cld(N,256) NL._device_if_valid!(s,_ba_kernel!,_ba_args(run,th)...)
    return nothing
end
function enqueue_oa!(run,th::LangevinData)
    s=run.neighbors.state; N=length(run.r[1])
    @cuda threads=256 blocks=cld(N,256) NL._device_if_valid!(s,_oa_kernel!,_oa_args(run,th)...)
    return nothing
end

# Unfused constrained BAOAB/BAOA drift: B1 -> RATTLE(r_n) -> O -> RATTLE(r_n) -> A1+A2.
# Keeps r fixed at r_n until both B1 and O velocities have been projected onto the cotangent
# space of active holonomic constraints (`RigidWaterFeature`, `ConstraintClustersFeature`).
_constrained_baoa(run,th)=false
_constrained_baoa(run,th::LangevinData)=
    th.scheme!=LANGEVIN_GJF && th.v1_buf!==nothing && any(constrains_velocities,run.features)

function _baoa_b1_kernel!(v::NTuple{D,<:CuDeviceVector{T}},f::NTuple{D,<:CuDeviceVector{Tf}},
                          mass::T,kick::T,fx) where {D,T,Tf}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(v[1]) && return nothing
    @inbounds begin
        h=kick_coef(fx,(kick/T(2))/mass,kick,mass,i)
        _put!(v,i,map((a,b)->muladd(h,T(b),a),_get(v,i),_get(f,i)))
    end
    return nothing
end

function _baoa_o_kernel!(v::NTuple{D,<:CuDeviceVector{T}},v1_buf::NTuple{D,<:CuDeviceVector{T}},
                         f::NTuple{D,<:CuDeviceVector{Tf}},gamma,noise,cr,dU,tags,state,
                         seed::UInt64,dt::T,mass::T,fx,::Val{TRACK}) where {D,T,Tf,TRACK}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(v[1]) && return nothing
    @inbounds begin
        v1=_get(v,i)
        _put!(v1_buf,i,v1)
        if TRACK
            dU[i]+=eltype(dU)(_dot(v1,map(T,_get(f,i))))
        end
        g=_baoab_gamma(gamma,i)
        c,rr=_baoab_cr(cr,g,dt,mass,fx,i)
        s=noise[i]
        step=UInt64(state[NL.DN_STEP]); id=_noise_id(tags,i)
        xi=philox_normals_fast(T,Val(D),seed,step,id,UInt32(0),Tf)
        beta=noise_add(fx,map(z->s*z,xi),T,Val(D),seed,step,id,i,true)
        _put!(v,i,map((a,b)->muladd(c,a,rr*b),v1,beta))
    end
    return nothing
end

function _baoa_a12_kernel!(r::NTuple{D,<:CuDeviceVector{T}},v::NTuple{D,<:CuDeviceVector{T}},
                           v1_buf::NTuple{D,<:CuDeviceVector{T}},gamma,noise,dq,tags,state,
                           seed::UInt64,dt::T,inv_dt::T,box,fx,::Val{TRACK}) where {D,T,TRACK}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(r[1]) && return nothing
    @inbounds begin
        v1=_get(v1_buf,i)
        v2=_get(v,i)
        vbar=map((a,b)->T(0.5)*(a+b),v1,v2)
        if TRACK
            g=_baoab_gamma(gamma,i)
            s=noise[i]
            step=UInt64(state[NL.DN_STEP]); id=_noise_id(tags,i)
            Tf_n=dq===nothing ? T : eltype(dq)
            xi=philox_normals_fast(T,Val(D),seed,step,id,UInt32(0),Tf_n)
            beta=noise_add(fx,map(z->s*z,xi),T,Val(D),seed,step,id,i,false)
            dq[i]+=eltype(dq)(muladd(-g,_dot(vbar,vbar),_dot(vbar,beta)*inv_dt))
        end
        r0=_get(r,i)
        x2=map((a,b)->muladd(dt,b,a),r0,vbar)
        displace!(fx,i,map((a,b)->a-b,x2,r0))
        _put!(r,i,map((a,L)->_wrap(a,L),x2,Definitions.box_lengths(box,Val(D))))
    end
    return nothing
end

function enqueue_constrained_baoa_drift!(run,th::LangevinData;launch::Bool=true)
    s=run.neighbors.state; N=length(run.r[1])
    kick=th.scheme==LANGEVIN_BAOA ? 2*run.dt : run.dt
    track=th.track_thermo
    a1=(run.v,run.f,run.mass,kick,run.fx)
    k1=@cuda launch=false NL._device_if_valid!(s,_baoa_b1_kernel!,a1...)
    launch && k1(s,_baoa_b1_kernel!,a1...;threads=256,blocks=cld(N,256))
    for feat in run.features
        constrains_velocities(feat) && constrain_velocities!(run,feat;launch)
    end
    a2=(run.v,th.v1_buf,run.f,_langevin_gamma(th),th.noise,_langevin_cr(run,th),
        track ? th.dU : nothing,th.tags,s,th.seed,run.dt,run.mass,run.fx,Val(track))
    k2=@cuda launch=false NL._device_if_valid!(s,_baoa_o_kernel!,a2...)
    launch && k2(s,_baoa_o_kernel!,a2...;threads=256,blocks=cld(N,256))
    for feat in run.features
        constrains_velocities(feat) && constrain_velocities!(run,feat;launch)
    end
    a3=(run.r,run.v,th.v1_buf,_langevin_gamma(th),th.noise,
        track ? th.dq : nothing,th.tags,s,th.seed,run.dt,inv(run.dt),run.neighbors.geom,run.fx,Val(track))
    k3=@cuda launch=false NL._device_if_valid!(s,_baoa_a12_kernel!,a3...)
    launch && k3(s,_baoa_a12_kernel!,a3...;threads=256,blocks=cld(N,256))
    return nothing
end

function _b2_kick_only_kernel!(v::NTuple{D,<:CuDeviceVector{T}},f::NTuple{D,<:CuDeviceVector{Tf}},
                                dt::T,mass::T,fx) where {D,T,Tf}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(v[1]) && return nothing
    @inbounds begin
        h=kick_coef(fx,(dt/T(2))/mass,dt,mass,i)
        _put!(v,i,map((a,b)->muladd(h,T(b),a),_get(v,i),_get(f,i)))
    end
    return nothing
end

function _b2_post_rattle_kernel!(v::NTuple{D,<:CuDeviceVector{T}},f::NTuple{D,<:CuDeviceVector{Tf}},
                                 dU,Ekin,mass::T,fx,::Val{TRACK}) where {D,T,Tf,TRACK}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(v[1]) && return nothing
    @inbounds begin
        v1=_get(v,i)
        if TRACK
            dU[i]+=eltype(dU)(_dot(v1,map(T,_get(f,i))))
        end
        Ekin[i]=T(0.5)*mass_of(fx,mass,i)*_dot(v1,v1)
    end
    return nothing
end

function enqueue_constrained_b2_kick!(run,th::LangevinData;launch::Bool=true)
    s=run.neighbors.state; N=length(run.r[1])
    dt_k=th.scheme==LANGEVIN_BAOA ? zero(run.dt) : run.dt
    a1=(run.v,run.f,dt_k,run.mass,run.fx)
    k1=@cuda launch=false NL._device_if_valid!(s,_b2_kick_only_kernel!,a1...)
    launch && k1(s,_b2_kick_only_kernel!,a1...;threads=256,blocks=cld(N,256))
    for feat in run.features
        constrains_velocities(feat) && constrain_velocities!(run,feat;launch)
    end
    track=th.track_thermo
    a2=(run.v,run.f,track ? th.dU : nothing,th.Ekin,run.mass,run.fx,Val(track))
    k2=@cuda launch=false NL._device_if_valid!(s,_b2_post_rattle_kernel!,a2...)
    launch && k2(s,_b2_post_rattle_kernel!,a2...;threads=256,blocks=cld(N,256))
    return nothing
end

function _b2_kernel!(v::NTuple{D,<:CuDeviceVector{T}},f::NTuple{D,<:CuDeviceVector{Tf}},
                     dU,Ekin,dt::T,mass::T,fx,::Val{TRACK}) where {D,T,Tf,TRACK}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(v[1]) && return nothing
    @inbounds begin
        h=kick_coef(fx,(dt/T(2))/mass,dt,mass,i)                   # dt = 0: BAOA power + refresh
        fi=map(T,_get(f,i))
        v1=map((a,b)->muladd(h,b,a),_get(v,i),fi)
        if TRACK
            dU[i]+=eltype(dU)(_dot(v1,fi))
        end
        _put!(v,i,v1)
        Ekin[i]=T(0.5)*mass_of(fx,mass,i)*_dot(v1,v1)
    end
    return nothing
end

# GJF positions; saves the current force as the old force for the velocity update.
function _gjf_pos_kernel!(r::NTuple{D,<:CuDeviceVector{T}},v::NTuple{D,<:CuDeviceVector{T}},
                          f::NTuple{D,<:CuDeviceVector{Tf}},f0::NTuple{D,<:CuDeviceVector{Tf}},gamma,noise,tags,
                          state,seed::UInt64,dt::T,mass::T,box,fx) where {D,T,Tf}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(r[1]) && return nothing
    @inbounds begin
        g=gamma[i]
        b,coef=gjf_pos_coefs(fx,g,dt,mass,i)    # single assignment: no boxed closure captures
        s=noise[i]; step=UInt64(state[NL.DN_STEP]); id=_noise_id(tags,i)
        β=noise_add(fx,map(z->s*z,philox_normals_fast(T,Val(D),seed,step,id,UInt32(0),Tf)),T,Val(D),seed,step,id,i,true)
        fi_raw=_get(f,i)
        fi=map(T,fi_raw)
        dp=map((u,c,e)->b*dt*u+coef*(dt*c+e),_get(v,i),fi,β)
        x=map((a,p,L)->_bd_wrap(a+p,L),_get(r,i),dp,Definitions.box_lengths(box,Val(D)))
        displace!(fx,i,dp)
        _put!(f0,i,fi_raw); _put!(r,i,x)
    end
    return nothing
end

function _gjf_vel_kernel!(v::NTuple{D,<:CuDeviceVector{T}},f0::NTuple{D,<:CuDeviceVector{Tf}},
                          f::NTuple{D,<:CuDeviceVector{Tf}},gamma,noise,dq,dU,Ekin,tags,state,
                          seed::UInt64,dt::T,mass::T,fx) where {D,T,Tf}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(v[1]) && return nothing
    @inbounds begin
        g=gamma[i]
        q=gjf_q(fx,g,dt,mass,i)
        a=(one(T)-q)/(one(T)+q); b=one(T)/(one(T)+q)
        s=noise[i]; step=UInt64(state[NL.DN_STEP]); id=_noise_id(tags,i)
        # same β as the position kernel: white redrawn, OU states already advanced
        β=map(Float64,noise_add(fx,map(z->s*z,philox_normals_fast(T,Val(D),seed,step,id,UInt32(0),Tf)),T,Val(D),seed,step,id,i,false))
        aA=Float64(a); bA=Float64(b); dtA=Float64(dt); gA=Float64(g); mA=Float64(mass)
        vp=map(Float64,_get(v,i)); f0i=map(Float64,_get(f0,i)); fi=map(Float64,_get(f,i))
        kf,nf=gjf_vel_coefs(fx,dtA,mA,bA,mass,i)
        vn=map((u,c0,c,e)->aA*u+kf*(aA*c0+c)+nf*e,vp,f0i,fi,β)
        v2=_dot(vn,vn); vbar=map((x,y)->0.5*(x+y),vp,vn)
        P_diss=-gA*v2; P_sto=_dot(vbar,map(e->e/bA,β))/dtA; P_cons=_dot(vn,fi)
        Ekin[i]=T(0.5)*mass_of(fx,mass,i)*T(v2)
        dq[i]=dq[i]-eltype(dq)(P_diss+P_sto)
        dU[i]=dU[i]+eltype(dU)(P_cons)
        _put!(v,i,map(T,vn))
    end
    return nothing
end

function _drift_args(run,th::LangevinData)
    th.scheme==LANGEVIN_GJF && return (run.r,run.v,run.f,th.f0,th.gamma,th.noise,th.tags,run.neighbors.state,
        th.seed,run.dt,run.mass,run.neighbors.geom,run.fx)
    kick=th.scheme==LANGEVIN_BAOA ? 2*run.dt : run.dt
    track=th.track_thermo
    return (run.r,run.v,run.f,_langevin_gamma(th),th.noise,_langevin_cr(run,th),
        track ? th.dq : nothing,track ? th.dU : nothing,th.tags,run.neighbors.state,
        th.seed,run.dt,inv(run.dt),run.mass,run.neighbors.geom,kick,run.fx,Val(track))
end
function _kick_args(run,th::LangevinData)
    th.scheme==LANGEVIN_GJF && return (run.v,th.f0,run.f,th.gamma,th.noise,th.dq,th.dU,th.Ekin,th.tags,
        run.neighbors.state,th.seed,run.dt,run.mass,run.fx)
    track=th.track_thermo
    return (run.v,run.f,track ? th.dU : nothing,th.Ekin,th.scheme==LANGEVIN_BAOA ? zero(run.dt) : run.dt,
        run.mass,run.fx,Val(track))
end
_drift_kernel(th::LangevinData)=th.scheme==LANGEVIN_GJF ? _gjf_pos_kernel! : _baoa_kernel!
_b2_kernel(th::LangevinData)=th.scheme==LANGEVIN_GJF ? _gjf_vel_kernel! : _b2_kernel!
