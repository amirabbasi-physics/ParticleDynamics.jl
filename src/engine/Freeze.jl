# Feature: frozen particles (SimulationCore `Freeze.jl`).
#   hold   — after every position update, masked particles return to their
#            anchors and their velocities are zeroed so held atoms never
#            accumulate runaway kinetic energy; unwrapped coordinates move back
#            by the same minimum-image displacement, so they stay continuous
#            (for the Euler–Heun midpoint only the midpoint positions are held,
#            leaving saved coordinates in `run.v` untouched). After the final
#            kick, held velocities (and `Ekin` when owned by the thermostat) are
#            zeroed again.
#   spring — every force evaluation adds f −= k·d, d = mic(r − anchor), for
#            masked particles and, with energy and `freeze_include_energy`,
#            Epot += k|d|²/2. Tethered particles remain mobile and keep full DOF.
#   dof    — CSVR/NHC and global observables exclude `FREEZE_HOLD` particles
#            from both kinetic energy and DOF; `FREEZE_SPRING` particles keep
#            full kinetic energy and DOF.
# Expiry (`freeze_until`) is a host decision before each step
# (`SC._freeze_active!`); it changes the fingerprint and recaptures. The mask and
# anchors are sorted with the particles whenever they exist, active or not.

const FREEZE_HOLD_ENGINE=SC.FREEZE_HOLD
const FREEZE_SPRING_ENGINE=SC.FREEZE_SPRING

struct FreezeFeature{T,M,A,U} <: EngineFeature
    active::Bool
    mode::UInt8
    mask::M           # UInt8 per particle (state-owned)
    anchors::A        # NTuple{D} anchor positions (state-owned)
    unwrap::U         # unwrapped coordinates held with the positions, or nothing
    k::T
    energy::Bool      # spring energy included in Epot on energy evaluations
    n_held::Int       # number of held particles (nonzero only when active && mode == FREEZE_HOLD)
    dim::Int          # spatial dimension D (2 or 3)
end

_freeze_active(st)=st.freeze_mode!=SC.FREEZE_NONE && st.freeze_mask!==nothing
_freeze_anchors(st)=st.rz===nothing ? (st.freeze_rx,st.freeze_ry) : (st.freeze_rx,st.freeze_ry,st.freeze_rz)

function make_feature(::Type{FreezeFeature},st::SC.SimulationState{T},spec) where {T}
    st.freeze_mask===nothing && return nothing
    unwrap=st.rx_unwrap===nothing ? nothing : _unwrap_arrays(st)
    act=_freeze_active(st)
    dim=st.rz===nothing ? 2 : 3
    n_held=(act && st.freeze_mode==FREEZE_HOLD_ENGINE) ?
        Int(CUDA.mapreduce(x->Int32(x!=UInt8(0)),+,st.freeze_mask::CuArray{UInt8,1})) : 0
    return FreezeFeature(act,st.freeze_mode,st.freeze_mask,_freeze_anchors(st),unwrap,T(st.freeze_k),
        st.freeze_include_energy,n_held,dim)
end
feature_signature(::Type{FreezeFeature},st,spec)=(st.freeze_mode,st.freeze_k,st.freeze_include_energy,
    st.freeze_mask===nothing ? nothing : map(pointer,(st.freeze_mask,_freeze_anchors(st)...)))
before_step!(::Type{FreezeFeature},st)=(SC._freeze_active!(st); nothing) # expiry, as staged
after_step!(::Type{FreezeFeature},st)=(st.force_freeze_spring=_freeze_active(st) && st.freeze_mode==SC.FREEZE_SPRING; nothing)
device_part(f::FreezeFeature)=(f.active && f.mode==FREEZE_HOLD_ENGINE) ? (frozen=f.mask,) : nothing
sorted_real(f::FreezeFeature)=f.anchors
sorted_int(f::FreezeFeature)=(f.mask,)
feature_active(f::FreezeFeature)=f.active
fusable(f::FreezeFeature)=!f.active          # an expired freeze does not block the fused NVE path
constrained_dof(f::FreezeFeature)=(f.active && f.mode==FREEZE_HOLD_ENGINE) ? f.dim*f.n_held : 0

"""Thermostat & observable dof: is particle `i` mobile (not `FREEZE_HOLD`)?"""
@inline counted(fx::Tuple,i)=_counted(_find(fx,Val(:frozen)),i)
@inline _counted(::Nothing,i)=true
@inline _counted(p,i)=@inbounds p.frozen[i]==0

@inline _mic_tuple(d::NTuple{D},box::NTuple{D},half::NTuple{D}) where {D}=map((x,L,h)->NL.mic_fast(x,h,L),d,box,half)

function _hold_kernel!(r::NTuple{D,<:CuDeviceVector{T}},v,unwrap,mask,anchors::NTuple{D},geom) where {D,T}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(r[1]) && return nothing
    @inbounds if mask[i]!=0
        box=Definitions.box_lengths(geom,Val(D))
        half=map(L->T(0.5)*L,box)
        a=_get(anchors,i)
        unwrap===nothing || _put!(unwrap,i,map(+,_get(unwrap,i),_mic_tuple(map(-,a,_get(r,i)),box,half)))
        _put!(r,i,a)
        v===nothing || _put!(v,i,ntuple(_->zero(T),Val(D)))
    end
    return nothing
end

function _hold_zero_vel_kernel!(v::NTuple{D,<:CuDeviceVector{T}},Ekin,mask) where {D,T}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(v[1]) && return nothing
    @inbounds if mask[i]!=0
        _put!(v,i,ntuple(_->zero(T),Val(D)))
        Ekin===nothing || (Ekin[i]=zero(T))
    end
    return nothing
end

function _spring_kernel!(r::NTuple{D,<:CuDeviceVector{T}},f::NTuple{D,<:CuDeviceVector{Tf}},energy,mask,
                         anchors::NTuple{D},k::T,geom) where {D,T,Tf}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(r[1]) && return nothing
    @inbounds if mask[i]!=0
        box=Definitions.box_lengths(geom,Val(D))
        half=map(L->T(0.5)*L,box)
        d=_mic_tuple(map(-,_get(r,i),_get(anchors,i)),box,half)
        _put!(f,i,map((a,b)->a-Tf(k*b),_get(f,i),d))
        energy===nothing || (energy[i]+=eltype(energy)(T(0.5)*k*_dot(d,d)))
    end
    return nothing
end

"""Hold: masked particles back to their anchors and zero velocities after a position update
(the Heun midpoint holds positions only, preserving saved coordinates in `run.v`)."""
function after_position!(run,fz::FreezeFeature;midpoint::Bool=false,launch::Bool=true)
    (fz.active && fz.mode==FREEZE_HOLD_ENGINE) || return nothing
    s=run.neighbors.state; N=length(run.r[1])
    u=midpoint ? nothing : fz.unwrap
    v=(midpoint || run.thermostat isa BrownianData) ? nothing : run.v
    geom=run.neighbors.geom
    k=@cuda launch=false NL._device_if_valid!(s,_hold_kernel!,run.r,v,u,fz.mask,fz.anchors,geom)
    launch && k(s,_hold_kernel!,run.r,v,u,fz.mask,fz.anchors,geom;threads=256,blocks=cld(N,256))
    return nothing
end

"""Hold: zero velocities (and thermostat `Ekin` when present) on held particles after kick2."""
function after_kick!(run,fz::FreezeFeature;energy::Bool,launch::Bool=true)
    (fz.active && fz.mode==FREEZE_HOLD_ENGINE && !(run.thermostat isa BrownianData)) || return nothing
    s=run.neighbors.state; N=length(run.r[1])
    th=run.thermostat
    ekin=(th!==nothing && hasproperty(th,:Ekin)) ? th.Ekin : nothing
    k=@cuda launch=false NL._device_if_valid!(s,_hold_zero_vel_kernel!,run.v,ekin,fz.mask)
    launch && k(s,_hold_zero_vel_kernel!,run.v,ekin,fz.mask;threads=256,blocks=cld(N,256))
    return nothing
end

"""Spring: tether force (and energy) after a force evaluation."""
function after_force!(run,fz::FreezeFeature;energy::Bool,virial::Bool=energy,vtrace=nothing,launch::Bool=true)
    (fz.active && fz.mode==FREEZE_SPRING_ENGINE) || return nothing
    s=run.neighbors.state; N=length(run.r[1])
    e=energy && fz.energy ? run.energy : nothing
    geom=run.neighbors.geom
    k=@cuda launch=false NL._device_if_valid!(s,_spring_kernel!,run.r,run.f,e,fz.mask,fz.anchors,fz.k,geom)
    launch && k(s,_spring_kernel!,run.r,run.f,e,fz.mask,fz.anchors,fz.k,geom;threads=256,blocks=cld(N,256))
    return nothing
end
