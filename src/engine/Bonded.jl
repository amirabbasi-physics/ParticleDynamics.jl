# Features: bonded interactions and bonded exclusions on the device engine.
# Staged order (`evaluate_forces_into_f!`): nonbonded pairs (bonded pairs skipped
# when `exclude_bonded`) → legacy harmonic/FENE bonds → typed bonded families →
# freeze spring → virial combination. The registry lists these features before
# `FreezeFeature`, so the after-force launches keep that order. Sorted bonded states
# Topology tables keep build-time particle ids; the shared kernels read rows
# through `tag` (slot → id) and partners through `slot_of` (id → slot), which the
# ordering refreshes at every sort (`nothing`: unsorted, slot = id, the staged path).
# Staged domain checks (FENE r ≥ R0, invalid typed geometry) read device flags on
# the host and throw. A graph cannot, so the flags are evaluated on the device:
# a failure latches the engine error state (every guarded kernel then skips, so
# the flags keep the failing values) and the feature's `at_boundary!` throws the
# staged error at the next host boundary.

function _latch_kernel!(state,flags,ok)
    if threadIdx().x==1 && blockIdx().x==1
        @inbounds for k in 1:length(flags)
            flags[k]!=ok && state[NL.DN_ERROR]==0 && (state[NL.DN_ERROR]=NL.DN_FEATURE_ERROR)
        end
    end
    return nothing
end
function _fill_kernel!(a,value)
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i<=length(a) && (@inbounds a[i]=value)
    return nothing
end

"""Guarded launch over `n` threads (compile only with `launch=false`)."""
function _feature_launch!(run,kernel,args,n;launch::Bool,threads::Int=256)
    s=run.neighbors.state
    k=@cuda launch=false NL._device_if_valid!(s,kernel,args...)
    if launch && n>0
        t=min(threads,n)
        k(s,kernel,args...;threads=t,blocks=cld(n,t))
    end
    return nothing
end

"""Bonded configurations the engine runs: legacy harmonic/FENE bonds, typed
families and bonded exclusions, sorted or not."""
bonded_supported(st)=(st.bonds===nothing && st.bonded===nothing) ||
    ((st.bonding===nothing || st.bonding isa Union{Definitions.HarmonicBond,Definitions.FENEBond}) &&
     (st.bonded===nothing || st.bonded isa BondedForces.BondedTerms))

"""`(tag, slot_of)` for kernels of a sorted state with topology, else `(nothing, nothing)`."""
_topology_map(st)=st.tag===nothing || !SC._has_topology(st) ? (nothing,nothing) : (st.tag,SC._slot_of!(st))
# host-only (checked every step): pointers, no device work
_map_signature(st)=st.tag===nothing || !SC._has_topology(st) ? nothing :
    (pointer(st.tag),st.slot_of===nothing ? nothing : pointer(st.slot_of))

"""Engine observables: virial component `c` of particle `i`, plus the bonded rows
when a bonded feature writes them (staged `_combine_virial!` adds them too)."""
@inline obs_virial(fx::Tuple,virial,i,c)=_obs_virial(_find(fx,Val(:vbond)),virial,i,c)+
    _obs_cvir(_find(fx,Val(:vcons)),i,c)+_obs_cclust(_find(fx,Val(:vclust)),i,c)
@inline _obs_cvir(::Nothing,i,c)=0.0
@inline _obs_cvir(p,i,c)=Float64(@inbounds p.vcons[i,c])   # rigid-water constraint virial
@inline _obs_cclust(::Nothing,i,c)=0.0
@inline _obs_cclust(p,i,c)=Float64(@inbounds p.vclust[i,c]) # constraint-cluster virial
@inline _obs_virial(::Nothing,virial,i,c)=Float64(@inbounds virial[i,c])
@inline _obs_virial(p,virial,i,c)=Float64(@inbounds virial[i,c])+Float64(@inbounds p.vbond[i,c])

# ---------------------------------------------------------------------------
# Bonded exclusions: bonded pairs feel no nonbonded potential (staged
# `BondExclusions`, per pair through the symmetric bond list).
struct BondExclusionFeature{I,G} <: EngineFeature
    index::I
    flat::I
    counts::I
    tag::G          # slot → particle id (sorted states) or nothing
end
BondExclusionFeature(index,flat,counts)=BondExclusionFeature(index,flat,counts,nothing)   # unsorted (slot = id)
make_feature(::Type{BondExclusionFeature},st,spec)=st.bonds!==nothing && st.exclude_bonded && st.nonbonded_backend!==:cluster ?
    BondExclusionFeature(st.bonds.index,st.bonds.flat,st.bonds.counts,_topology_map(st)[1]) : nothing
feature_signature(::Type{BondExclusionFeature},st,spec)=st.bonds===nothing ? nothing :
    (st.exclude_bonded,map(pointer,(st.bonds.index,st.bonds.flat,st.bonds.counts)),_map_signature(st))
device_part(f::BondExclusionFeature)=(bidx=f.index,bflat=f.flat,bcnt=f.counts,btag=f.tag)
generic_pairs(::BondExclusionFeature)=true   # the tuned uniform-LJ kernels have no exclusion hook

"""Pair kernels: is the pair (i, j) excluded from the nonbonded potential?"""
@inline excluded(fx::Tuple,i,j)=_excluded(_find(fx,Val(:bidx)),i,j)
@inline _excluded(::Nothing,i,j)=false
@inline function _excluded(p,i,j)
    r=BondedForces._brow(i,p.btag); idj=BondedForces._brow(j,p.btag)   # rows and entries are particle ids
    base=@inbounds p.bidx[r]; n=@inbounds p.bcnt[r]
    t=zero(n)
    while t<n
        (@inbounds p.bflat[base+t+1])==idj && return true
        t+=one(t)
    end
    return false
end

# ---------------------------------------------------------------------------
# Uniform bonds (`st.bonds` + `st.bonding`): harmonic or FENE. With energies they
# add the bond energy and overwrite the bonded virial rows. FENE first checks every bond for r ≥ R0 or a nonfinite length.
struct BondFeature{T,B,V,G,S} <: EngineFeature
    bonds::B
    fene::Bool
    k::T
    r0::T          # r0 (harmonic) or R0 (FENE)
    invalid::CuArray{Int32,1}
    virial::V      # st.virial_bonded
    tag::G         # slot → id, or nothing (unsorted)
    slot_of::S     # id → slot, or nothing
end
function make_feature(::Type{BondFeature},st::SC.SimulationState{T},spec) where {T}
    (st.bonds===nothing || st.bonding===nothing) && return nothing
    p=st.bonding.params; fene=st.bonding isa Definitions.FENEBond
    if fene   # staged parameter checks (`_require_fene_domain!`), once per capture
        R02=p.R0*p.R0
        isfinite(p.k) && p.k>=0 || throw(ArgumentError("FENE k must be finite and nonnegative"))
        isfinite(p.R0) && p.R0>0 && isfinite(R02) && R02>0 ||
            throw(ArgumentError("FENE R0 and its square must be finite and positive"))
    end
    return BondFeature(st.bonds,fene,T(p.k),T(fene ? p.R0 : p.r0),CUDA.fill(typemax(Int32),1),st.virial_bonded,
        _topology_map(st)...)
end
feature_signature(::Type{BondFeature},st,spec)=st.bonds===nothing || st.bonding===nothing ? nothing :
    (typeof(st.bonding),st.bonding.params,map(pointer,(st.bonds.index,st.bonds.flat,st.bonds.counts)),_map_signature(st))
device_part(f::BondFeature)=(vbond=f.virial,)

_bond_kernel(fene::Bool,::Val{2},energy::Bool,virial::Bool)=fene ?
    (energy ? (virial ? BondedForces._fene2_EV_checked! : BondedForces._fene2_E_checked!) : BondedForces._fene2_noE_checked!) :
    (energy ? (virial ? BondedForces._harmonic2_EV! : BondedForces._harmonic2_E!) : BondedForces._harmonic2_noE!)
_bond_kernel(fene::Bool,::Val{3},energy::Bool,virial::Bool)=fene ?
    (energy ? (virial ? BondedForces._fene3_EV_checked! : BondedForces._fene3_E_checked!) : BondedForces._fene3_noE_checked!) :
    (energy ? (virial ? BondedForces._harmonic3_EV! : BondedForces._harmonic3_E!) : BondedForces._harmonic3_noE!)
_bond_kernel(fene::Bool,vd::Val,energy::Bool)=_bond_kernel(fene,vd,energy,energy)

function after_force!(run,f::BondFeature;energy::Bool,virial::Bool=energy,vtrace=nothing,launch::Bool=true)
    N=length(run.r[1]); D=length(run.r); geom=run.neighbors.geom
    b=f.bonds; threads=BondedForces._bond_threads(N)
    do_v=energy && virial
    kernel=_bond_kernel(f.fene,Val(D),energy,do_v)
    if f.fene
        state=run.neighbors.state
        err_idx=Int(NL.DN_ERROR); err_code=Int64(NL.DN_FEATURE_ERROR)
        inv_arg=isempty(b.flat) ? nothing : f.invalid
        args=if do_v
            (run.r...,run.f...,run.energy,f.virial,b.index,b.flat,b.counts,geom,f.k,f.r0,f.tag,f.slot_of,inv_arg,state,err_idx,err_code)
        elseif energy
            (run.r...,run.f...,run.energy,b.index,b.flat,b.counts,geom,f.k,f.r0,f.tag,f.slot_of,inv_arg,state,err_idx,err_code)
        else
            (run.r...,run.f...,b.index,b.flat,b.counts,geom,f.k,f.r0,f.tag,f.slot_of,inv_arg,state,err_idx,err_code)
        end
    else
        args=if do_v
            (run.r...,run.f...,run.energy,f.virial,b.index,b.flat,b.counts,geom,f.k,f.r0,f.tag,f.slot_of)
        elseif energy
            (run.r...,run.f...,run.energy,b.index,b.flat,b.counts,geom,f.k,f.r0,f.tag,f.slot_of)
        else
            (run.r...,run.f...,b.index,b.flat,b.counts,geom,f.k,f.r0,f.tag,f.slot_of)
        end
    end
    _feature_launch!(run,kernel,args,N;launch,threads)
    return nothing
end

function at_boundary!(f::BondFeature)
    f.fene || return nothing
    first_invalid=only(Array(f.invalid))
    if first_invalid!=typemax(Int32)
        fill!(f.invalid,typemax(Int32))
        throw(DomainError(first_invalid,
            "FENE bond incident on particle $first_invalid has nonfinite length or r >= R0=$(f.r0). Reduce the timestep or correct the configuration; forces are not clamped."))
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Typed bonded families (`st.bonded::BondedForces.BondedTerms`).
# Single-pass direct-accumulation grouped kernel (up to 4 families in one launch,
# fence-free monotonic atomics, inline error latch, device box). Without legacy
# bonds the path zeroes the bonded virial rows on energy evaluations before the
# families add to them.

struct BondedTermsFeature{B,V,G,S,P} <: EngineFeature
    terms::B
    zero_virial::Bool   # no legacy bonds
    virial::V           # st.virial_bonded
    tag::G              # slot → id, or nothing (unsorted)
    slot_of::S          # id → slot, or nothing
    owner_plan::P       # BondedForces.BondedOwnerTilePlan or nothing
end
BondedTermsFeature(terms,zero_virial::Bool,virial,tag,slot_of)=
    BondedTermsFeature(terms,zero_virial,virial,tag,slot_of,nothing)
function make_feature(::Type{BondedTermsFeature},st,spec)
    st.bonded===nothing && return nothing
    isempty(st.bonded) || fill!(st.bonded.status,typemax(Int32))
    tag,slot_of=_topology_map(st)
    ot_cfg=engine_config().use_bonded_owner_tiles
    oplan=(ot_cfg!==false && tag===nothing && st.rz!==nothing && !isempty(st.bonded)) ?
        BondedForces.build_bonded_owner_tile_v2_plan(st.bonded,length(st.rx);
            auto_mode=(ot_cfg===:auto),force_eltype=eltype(st.fx)) : nothing
    return BondedTermsFeature(st.bonded,st.bonds===nothing || st.bonding===nothing,st.virial_bonded,tag,slot_of,oplan)
end
feature_signature(::Type{BondedTermsFeature},st,spec)=st.bonded===nothing ? nothing :
    (objectid(st.bonded),_map_signature(st))
device_part(f::BondedTermsFeature)=f.zero_virial ? (vbond=f.virial,) : nothing   # else BondFeature exposes the rows

function _families_direct_launch!(run,f,terms,ev::Val{EV};launch::Bool,vtrace=nothing) where {EV}
    D=length(run.r)
    rz=D==3 ? run.r[3] : run.r[1]; fz=D==3 ? run.f[3] : run.f[1]
    do_e=BondedForces._bonded_do_e(ev)
    do_v=BondedForces._bonded_do_v(ev)
    do_vtr=BondedForces._bonded_do_vtr(ev)
    E_arg=do_e ? run.energy : nothing
    V_arg=do_vtr ? vtrace : (do_v ? f.virial : nothing)
    geom=run.neighbors.geom
    state=run.neighbors.state
    err_idx=Int(NL.DN_ERROR); err_code=Int64(NL.DN_FEATURE_ERROR)
    threads=BondedForces._BONDED_DIRECT_THREADS
    for chunk in BondedForces._bonded_direct_chunks(terms.families,threads,do_e)
        if chunk[1]
            fams_t,ends_t,total_blocks=chunk[2],chunk[3],chunk[4]
            args=(fams_t,ends_t,run.r[1],run.r[2],rz,geom,run.f[1],run.f[2],fz,E_arg,V_arg,
                  terms.status,state,err_idx,err_code,f.slot_of,Val(D),ev)
            _feature_launch!(run,BondedForces._grouped_bonded_kernel!,args,total_blocks*threads;launch,threads)
        else
            payload,n=chunk[2],chunk[3]
            kind,coeffs,atoms,ptype,lE,fam_idx=payload
            args=(kind,coeffs,atoms,ptype,lE,run.r[1],run.r[2],rz,geom,run.f[1],run.f[2],fz,E_arg,V_arg,
                  terms.status,state,err_idx,err_code,fam_idx,f.slot_of,Val(D),ev)
            n_launch=do_vtr ? cld(n,threads)*threads : n
            _feature_launch!(run,BondedForces._bonded_direct_kernel!,args,n_launch;launch,threads)
        end
    end
    return nothing
end

function after_force!(run,f::BondedTermsFeature;energy::Bool,virial::Bool=energy,vtrace=nothing,launch::Bool=true)
    use_vtr=vtrace!==nothing && !energy
    do_v=energy && virial && !use_vtr
    do_v && f.zero_virial && _feature_launch!(run,_fill_kernel!,(f.virial,zero(eltype(f.virial))),length(f.virial);launch)
    terms=f.terms
    isempty(terms) && return nothing
    if !energy && !use_vtr && f.owner_plan!==nothing && f.slot_of===nothing && length(run.r)==3
        return BondedForces.enqueue_bonded_owner_tiles!(
            f.owner_plan,terms,run.r[1],run.r[2],run.r[3],run.neighbors.geom,
            run.f[1],run.f[2],run.f[3];
            state=run.neighbors.state,err_idx=Int(NL.DN_ERROR),err_code=Int64(NL.DN_FEATURE_ERROR),
            guard_fn=NL._device_if_valid!,launch)
    end
    ev=use_vtr ? Val(:vtrace) : (do_v ? Val(true) : (energy ? Val(:energy) : Val(false)))
    return _families_direct_launch!(run,f,terms,ev;launch,vtrace)
end

at_boundary!(f::BondedTermsFeature)=isempty(f.terms) ? nothing : BondedForces.check_bonded_status(f.terms)

# ---------------------------------------------------------------------------
# Concurrent Bonded + BondFeature accumulation into ClusterPairs SoA `fc_i64`.
# Runs concurrently with Direct Pairs & Mesh on non-energy cluster steps,
# taking bonded evaluation off the critical path.

const _DEAdapt = isdefined(CUDA, :Adapt) ? CUDA.Adapt : CUDA.CUDACore.Adapt

# Zero-copy device adapter mapping 0-based `ClusterPairList.slot_of` (0..nslot-1)
# to 1-based `fc_i64` row indices (1..nslot) for `BondedForces._bslot`.
struct _SlotPlusOne{V<:AbstractVector{Int32}} <: AbstractVector{Int32}
    slot0::V
end
_DEAdapt.adapt_structure(to, s::_SlotPlusOne) = _SlotPlusOne(_DEAdapt.adapt(to, s.slot0))
Base.size(s::_SlotPlusOne) = size(s.slot0)
Base.IndexStyle(::Type{<:_SlotPlusOne}) = IndexLinear()
@inline Base.getindex(s::_SlotPlusOne, i::Int) = (@inbounds s.slot0[i]) + Int32(1)
@inline Base.getindex(s::_SlotPlusOne, i::Int32) = (@inbounds s.slot0[i]) + Int32(1)
@inline Base.getindex(s::_SlotPlusOne{<:CUDA.CuDeviceVector}, i::Int) =
    (@inbounds CUDA.Const(s.slot0)[i]) + Int32(1)
@inline Base.getindex(s::_SlotPlusOne{<:CUDA.CuDeviceVector}, i::Int32) =
    (@inbounds CUDA.Const(s.slot0)[i]) + Int32(1)

@inline function _add_bond_fc3!(fc_out::AbstractMatrix{Int32}, s::Int, fx::T, fy::T, fz::T) where {T<:AbstractFloat}
    BondedForces._add_force_fc!(fc_out, s, SVector{3,T}(fx, fy, fz))
    return nothing
end
@inline function _add_bond_fc3!(fc_out::AbstractMatrix{Int64}, s::Int, fx::T, fy::T, fz::T) where {T<:AbstractFloat}
    @inbounds begin
        Definitions.@red fc_out[s, 1] += BondedForces._bonded_to_fixed64(fc_out, fx)
        Definitions.@red fc_out[s, 2] += BondedForces._bonded_to_fixed64(fc_out, fy)
        Definitions.@red fc_out[s, 3] += BondedForces._bonded_to_fixed64(fc_out, fz)
    end
    return nothing
end
@inline function _add_bond_fc3!(fc_out::AbstractMatrix{Tf}, s::Int, fx::T, fy::T, fz::T) where {Tf<:AbstractFloat,T<:AbstractFloat}
    @inbounds begin
        Definitions.@red fc_out[s, 1] += Tf(fx)
        Definitions.@red fc_out[s, 2] += Tf(fy)
        Definitions.@red fc_out[s, 3] += Tf(fz)
    end
    return nothing
end

function _harmonic3_fc_kernel!(rx, ry, rz, fc_out, fc_slot_of, index, flat, counts,
                               box, k::Tf, r0::Tf, tag, slot_of) where {Tf<:AbstractFloat}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(rx)
    i > N && return nothing
    Tr = eltype(rx)
    Lxb, Lyb, Lzb = @inbounds Definitions.box_lengths(box, Val(3))
    Lx = Tr(Lxb); Ly = Tr(Lyb); Lz = Tr(Lzb)
    hx = Tr(0.5) * Lx; hy = Tr(0.5) * Ly; hz = Tr(0.5) * Lz
    kT = Tr(k); r0T = Tr(r0); kr0 = kT * r0T
    rx_c = CUDA.Const(rx); ry_c = CUDA.Const(ry); rz_c = CUDA.Const(rz)
    idx_c = CUDA.Const(index); flat_c = CUDA.Const(flat); cnt_c = CUDA.Const(counts)
    @inbounds begin
        row = BondedForces._brow(i, tag)
        nb = cnt_c[row]
        nb > Int32(0) || return nothing
        xi = rx_c[i]; yi = ry_c[i]; zi = rz_c[i]
        accx = zero(Tr); accy = zero(Tr); accz = zero(Tr)
        base = idx_c[row]
        for t in 0:Int(nb - 1)
            j = BondedForces._bslot(flat_c[base + t + 1], slot_of)
            dx = Definitions.periodic_delta(xi, rx_c[j], hx, Lx)
            dy = Definitions.periodic_delta(yi, ry_c[j], hy, Ly)
            dz = Definitions.periodic_delta(zi, rz_c[j], hz, Lz)
            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
            if r2 > zero(Tr)
                f_over_r = Tr === Float64 ? (-kT * (sqrt(r2) - r0T) / sqrt(r2)) :
                    muladd(kr0, BondedForces._gpu_rsqrt(r2), -kT)
                accx += f_over_r * dx
                accy += f_over_r * dy
                accz += f_over_r * dz
            end
        end
        _add_bond_fc3!(fc_out, Int(fc_slot_of[i]), accx, accy, accz)
    end
    return nothing
end

function _fene3_fc_checked_kernel!(rx, ry, rz, fc_out, fc_slot_of, index, flat, counts,
                                   box, k::Tf, R0::Tf, tag, slot_of, invalid, state,
                                   err_idx::Int, err_code::Int64) where {Tf<:AbstractFloat}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(rx)
    i > N && return nothing
    Tr = eltype(rx)
    Lxb, Lyb, Lzb = @inbounds Definitions.box_lengths(box, Val(3))
    Lx = Tr(Lxb); Ly = Tr(Lyb); Lz = Tr(Lzb)
    hx = Tr(0.5) * Lx; hy = Tr(0.5) * Ly; hz = Tr(0.5) * Lz
    kT = Tr(k); R0T = Tr(R0)
    R02 = R0T * R0T; kR02 = -kT * R02
    rx_c = CUDA.Const(rx); ry_c = CUDA.Const(ry); rz_c = CUDA.Const(rz)
    idx_c = CUDA.Const(index); flat_c = CUDA.Const(flat); cnt_c = CUDA.Const(counts)
    @inbounds begin
        row = BondedForces._brow(i, tag)
        nb = cnt_c[row]
        nb > Int32(0) || return nothing
        xi = rx_c[i]; yi = ry_c[i]; zi = rz_c[i]
        accx = zero(Tr); accy = zero(Tr); accz = zero(Tr)
        base = idx_c[row]
        ok = true
        for t in 0:Int(nb - 1)
            j = BondedForces._bslot(flat_c[base + t + 1], slot_of)
            dx = Definitions.periodic_delta(xi, rx_c[j], hx, Lx)
            dy = Definitions.periodic_delta(yi, ry_c[j], hy, Ly)
            dz = Definitions.periodic_delta(zi, rz_c[j], hz, Lz)
            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
            if invalid !== nothing && !(isfinite(r2) && r2 < R02)
                BondedForces._fene_record_invalid!(invalid, state, err_idx, err_code, Int32(row))
                ok = false
                break
            end
            if r2 > zero(Tr)
                f_over_r = kR02 / (R02 - r2)
                accx += f_over_r * dx
                accy += f_over_r * dy
                accz += f_over_r * dz
            end
        end
        ok && _add_bond_fc3!(fc_out, Int(fc_slot_of[i]), accx, accy, accz)
    end
    return nothing
end

function enqueue_bond_fc!(run, f::BondFeature, fc_out, fc_slot_of; launch::Bool=true)
    N = length(run.r[1]); geom = run.neighbors.geom
    b = f.bonds; threads = BondedForces._bond_threads(N)
    if f.fene
        state = run.neighbors.state
        err_idx = Int(NL.DN_ERROR); err_code = Int64(NL.DN_FEATURE_ERROR)
        inv_arg = isempty(b.flat) ? nothing : f.invalid
        args = (run.r[1], run.r[2], run.r[3], fc_out, fc_slot_of, b.index, b.flat, b.counts,
                geom, f.k, f.r0, f.tag, f.slot_of, inv_arg, state, err_idx, err_code)
        _feature_launch!(run, _fene3_fc_checked_kernel!, args, N; launch, threads)
    else
        args = (run.r[1], run.r[2], run.r[3], fc_out, fc_slot_of, b.index, b.flat, b.counts,
                geom, f.k, f.r0, f.tag, f.slot_of)
        _feature_launch!(run, _harmonic3_fc_kernel!, args, N; launch, threads)
    end
    return nothing
end

struct _OwnerStatic14Bundle{P,S,E}
    plan::P
    payload::S
    empty_ij::E
    disp::Bool
    vdwmod::Int
end

@inline _ljsw_vdwmod(::ClusterPairs.LJClusterSwitch{T,V}) where {T,V} = Int(V)

function _build_s14_owner_payload(eng::ClusterPairs.ClusterPairEngine{T}, s14) where {T}
    ljk_restore = eng.ljk == ClusterPairs.LJ_LB_SHARED ? ClusterPairs.LJ_TABLE_GLOBAL : eng.ljk
    disp_rsw = eng.dispersion ? T(eng.disp.rsw) : zero(T)
    disp_inv_dw = eng.dispersion ? T(eng.disp.inv_dw) : zero(T)
    disp_dc6 = eng.dispersion && (ljk_restore != ClusterPairs.LJ_SEPARABLE && ljk_restore != ClusterPairs.LJ_UNIFORM)
    sw = eng.ljsw
    vmod = _ljsw_vdwmod(sw)
    payload = BondedForces.OwnerStatic14Payload(
        s14.ij, s14.c0, s14.ce, s14.static_ok,
        disp_rsw, disp_inv_dw, disp_dc6,
        T(sw.rsw), T(sw.inv_d), T(sw.A6), T(sw.B6), T(sw.A12), T(sw.B12))
    return payload, eng.dispersion, vmod
end

function _build_owner_s14_bundle(eng::ClusterPairs.ClusterPairEngine{T}, bonded::BondedForces.BondedTerms,
                                 s14, N::Int,
                                 force_eltype::Type{<:AbstractFloat}; auto_mode::Bool=true) where {T}
    plan = BondedForces.build_bonded_owner_tile_v2_plan(bonded, N; static14_ij=s14.ij, auto_mode, force_eltype)
    plan === nothing && return nothing
    payload, disp, vmod = _build_s14_owner_payload(eng, s14)
    empty_ij = CuVector{NTuple{2,VecElement{Int32}}}(undef, 0)
    return _OwnerStatic14Bundle(plan, payload, empty_ij, disp, vmod)
end

function _enqueue_static14_dyn_guard_fc!(eng::ClusterPairs.ClusterPairEngine{T}, rx, ry, rz, q, typ,
                                         s14, empty_ij;
                                         geom=eng.list.geom, launch::Bool=true) where {T}
    L = eng.list; c = eng.corrections
    charged = eng.coulomb && q !== nothing
    n_dyn = max(s14.check_coul ? Int(s14.n_coul_exp) : 0, s14.check_lj ? Int(s14.n_lj_exp) : 0, 256)
    bl = min(cld(n_dyn, 256), 16)
    typ_arr = c !== nothing ? c.typ : L.ones
    q_arg = charged ? q : L.qs
    ljk_restore = eng.ljk == ClusterPairs.LJ_LB_SHARED ? ClusterPairs.LJ_TABLE_GLOBAL : eng.ljk
    dyn = (L.pi, L.pj, L.pc, q_arg, eng.coul.C, L.lji, L.ljj, L.ljs, L.ljin, typ_arr, eng.s6t, eng.ljp, eng.ntypes)
    fc_out = ClusterPairs._slot_forces(eng)
    k = @cuda launch=false _fused_static_14_kernel!(
        fc_out, L.slot_of, nothing, nothing, nothing, empty_ij, s14.c0, s14.ce, s14.static_ok, dyn,
        rx, ry, rz, geom, L.counts, eng.disp, eng.ljsw,
        Val(ljk_restore), Val(false), Val(eng.dispersion),
        Val(s14.check_coul), Val(s14.check_lj), nothing)
    launch && k(fc_out, L.slot_of, nothing, nothing, nothing, empty_ij, s14.c0, s14.ce, s14.static_ok, dyn,
                rx, ry, rz, geom, L.counts, eng.disp, eng.ljsw,
                Val(ljk_restore), Val(false), Val(eng.dispersion),
                Val(s14.check_coul), Val(s14.check_lj), nothing; threads=256, blocks=bl)
    return nothing
end

function enqueue_bonded_terms_fc!(run, f::BondedTermsFeature, fc_out, fc_slot_of; launch::Bool=true)
    terms = f.terms
    isempty(terms) && return nothing
    geom = run.neighbors.geom; state = run.neighbors.state
    err_idx = Int(NL.DN_ERROR); err_code = Int64(NL.DN_FEATURE_ERROR)
    if f.owner_plan !== nothing && f.slot_of === nothing
        return BondedForces.enqueue_bonded_owner_tiles!(
            f.owner_plan, terms, run.r[1], run.r[2], run.r[3], geom,
            run.f[1], run.f[2], run.f[3];
            fc_out, fc_slot_of, state, err_idx, err_code,
            guard_fn=NL._device_if_valid!, launch)
    end
    threads = BondedForces._BONDED_DIRECT_THREADS
    for chunk in BondedForces._bonded_direct_chunks(terms.families, threads, false)
        if chunk[1]
            fams_t, ends_t, total_blocks = chunk[2], chunk[3], chunk[4]
            args = (fams_t, ends_t, run.r[1], run.r[2], run.r[3], geom,
                    run.f[1], run.f[2], run.f[3], nothing, nothing,
                    terms.status, state, err_idx, err_code, f.slot_of,
                    Val(3), Val(:fc_i64), fc_out, fc_slot_of)
            _feature_launch!(run, BondedForces._grouped_bonded_kernel!, args, total_blocks * threads; launch, threads)
        else
            payload, n = chunk[2], chunk[3]
            kind, coeffs, atoms, ptype, lE, fam_idx = payload
            args = (kind, coeffs, atoms, ptype, lE, run.r[1], run.r[2], run.r[3], geom,
                    run.f[1], run.f[2], run.f[3], nothing, nothing,
                    terms.status, state, err_idx, err_code, fam_idx, f.slot_of,
                    Val(3), Val(:fc_i64), fc_out, fc_slot_of)
            _feature_launch!(run, BondedForces._bonded_direct_kernel!, args, n; launch, threads)
        end
    end
    return nothing
end

function _enqueue_bonded_grouped_s14_fc!(run, b, f::BondedTermsFeature, fc_out, fc_slot_of; launch::Bool=true)
    terms = f.terms
    (isempty(terms) || b.static14 === nothing) && return false
    threads = BondedForces._BONDED_DIRECT_THREADS
    chunks = BondedForces._bonded_direct_chunks(terms.families, threads, false)
    (length(chunks) == 1 && chunks[1][1]) || return false
    fams_t, ends_t, b_blocks = chunks[1][2], chunks[1][3], chunks[1][4]
    s14_blocks = cld(length(b.static14.ij), threads)
    s14_blocks > 0 || return false
    payload, disp, vmod = _build_s14_owner_payload(b.eng, b.static14)
    geom = run.neighbors.geom; state = run.neighbors.state
    err_idx = Int(NL.DN_ERROR); err_code = Int64(NL.DN_FEATURE_ERROR); s14_err_code = Int64(NL.DN_CAPACITY_ERROR)
    vd = disp ? Val(true) : Val(false)
    vm = vmod == 1 ? Val(1) : (vmod == 2 ? Val(2) : Val(0))
    args = (fams_t, ends_t, run.r[1], run.r[2], run.r[3], geom,
            run.f[1], run.f[2], run.f[3],
            terms.status, state, err_idx, err_code, s14_err_code,
            f.slot_of, fc_out, fc_slot_of, payload, vd, vm)
    _feature_launch!(run, BondedForces._grouped_bonded_s14_kernel!, args, (b_blocks + s14_blocks) * threads; launch, threads)
    return true
end

function enqueue_bonded_fc_all!(run, b; launch::Bool=true, include_static14::Bool=false)
    eng = b.eng
    fc_out = ClusterPairs._slot_forces(eng)
    fc_slot_of = _SlotPlusOne(eng.list.slot_of)
    s14_done = false
    bundle = include_static14 ? b.owner_s14_plan : nothing
    for f in run.features
        if f isa BondFeature
            enqueue_bond_fc!(run, f, fc_out, fc_slot_of; launch)
        elseif f isa BondedTermsFeature
            if bundle !== nothing && f.slot_of === nothing && !isempty(f.terms)
                geom = run.neighbors.geom; state = run.neighbors.state
                BondedForces.enqueue_bonded_owner_tiles!(
                    bundle.plan, f.terms, run.r[1], run.r[2], run.r[3], geom,
                    run.f[1], run.f[2], run.f[3];
                    fc_out, fc_slot_of, state,
                    err_idx=Int(NL.DN_ERROR), err_code=Int64(NL.DN_FEATURE_ERROR),
                    s14_err_code=Int64(NL.DN_CAPACITY_ERROR),
                    s14=bundle.payload, disp=bundle.disp, vdwmod=bundle.vdwmod,
                    guard_fn=NL._device_if_valid!, launch)
                s14_done = true
            elseif include_static14 && !s14_done && b.static14 !== nothing && f.owner_plan === nothing &&
                   _enqueue_bonded_grouped_s14_fc!(run, b, f, fc_out, fc_slot_of; launch)
                s14_done = true
            else
                enqueue_bonded_terms_fc!(run, f, fc_out, fc_slot_of; launch)
            end
        end
    end
    return s14_done
end

function _features_after_force_nonbonded!(run; energy::Bool, virial::Bool=energy,
                                          vtrace=nothing, skip_ext::Bool=false, launch::Bool=true)
    for f in run.features
        (f isa BondFeature || f isa BondedTermsFeature) && continue
        (skip_ext && f isa ExternalPotentialFeature) && continue
        after_force!(run, f; energy, virial, vtrace, launch)
    end
    return nothing
end

@inline _has_freeze_spring_af(run) =
    any(f -> f isa FreezeFeature && f.active && f.mode == FREEZE_SPRING_ENGINE, run.features)
@inline _has_nonbonded_after_force(run) =
    any(f -> f isa ExternalPotentialFeature || (f isa FreezeFeature && f.active && f.mode == FREEZE_SPRING_ENGINE),
        run.features)
