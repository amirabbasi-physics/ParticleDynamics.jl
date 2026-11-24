# Included in ParticleDynamics.DeviceEngine. Water & solute fast-path policy:
# `StepCaptureOpts`, eligibility predicates, occupancy-aware warp launch sizing,
# and immutable per-step BAOAB Float32 constants (`WaterBaoabDF64`).

const RW_FAST_FEATURES=(UnwrapFeature,MassFeature,BondFeature,BondedTermsFeature,RigidWaterFeature,ConstraintClustersFeature)
"""Compile-time register cap constant for 3-lane warp-cooperative `:df64` rigid-water kernels."""
const RW_DF64_MAXREGS=80

"""Explicit capture-time control options for step graph construction (immutable, reentrant).
- `write_ekin`: plain BAOAB steps skip per-atom `Ekin` stores (refreshed at boundaries).
- `cc_skip_drift` / `cc_skip_kick`: place water and solute+ConstraintClusters on concurrent child-graph branches."""
struct StepCaptureOpts
    write_ekin::Bool
    cc_skip_drift::Bool
    cc_skip_kick::Bool
end
const DEFAULT_CAPTURE_OPTS=StepCaptureOpts(true,false,false)

function _features_after_kick!(run;energy::Bool,opts::StepCaptureOpts=DEFAULT_CAPTURE_OPTS,launch::Bool=true)
    for f in run.features
        opts.cc_skip_kick && f isa ConstraintClustersFeature && continue
        after_kick!(run,f;energy,launch)
    end
    return nothing
end

@inline function _rw_settle_mode(::Type{T},ws) where {T}
    T===Float64 && return :f64
    return (isdefined(RWC,:effective_settle_mode) && applicable(RWC.effective_settle_mode,ws)) ?
        RWC.effective_settle_mode(ws) : RWC.effective_settle_mode(T)
end
@inline function _cc_use_f64(::Type{T},ws) where {T}
    T===Float64 && return true
    return (isdefined(CC,:use_constraint_f64) && applicable(CC.use_constraint_f64,ws)) ?
        CC.use_constraint_f64(ws) : CC.CONSTRAINT_F64[]
end

_cc_feature(run)=(i=findfirst(f->f isa ConstraintClustersFeature,run.features); i===nothing ? nothing : run.features[i])
_rw_feature_or_nothing(run)=(i=findfirst(f->f isa RigidWaterFeature,run.features); i===nothing ? nothing : run.features[i])

"""Does `run` take the rigid-water fast path (cluster pairs, rigid water + optional solute
with masses/bonded terms/unwrapping, NVE, single-bath CSVR without constraint clusters,
or BAOAB with or without constraint clusters)?"""
function rw_fast_path(run)
    run.cluster===nothing && return false
    th=run.thermostat
    has_cc=_cc_feature(run)!==nothing
    th_ok=(th===nothing) ||
          (th isa LangevinData && th.scheme==LANGEVIN_BAOAB) ||
          (!has_cc && th isa CSVRData && nbaths(th)==1 && th.all_bath1)
    th_ok || return false
    i=findfirst(f->f isa RigidWaterFeature,run.features)
    i===nothing && return false
    all(f->any(F->f isa F,RW_FAST_FEATURES),run.features) || return false
    nw=length(run.features[i].ws.atoms)
    0<3*nw<=length(run.r[1]) || return false
    return true
end
_rw_feature(run)=run.features[findfirst(f->f isa RigidWaterFeature,run.features)]

struct WaterBaoabDF64
    uniform::Bool
    gO::Float32; sO::Float32; cO::Float32; rrO::Float32
    gH::Float32; sH::Float32; cH::Float32; rrH::Float32
end
@inline function _make_water_baoab_df64(wc::WaterBaoabConsts)
    return WaterBaoabDF64(
        wc.uniform,
        Float32(wc.gO), Float32(wc.sO), Float32(wc.cO), Float32(wc.rrO),
        Float32(wc.gH), Float32(wc.sH), Float32(wc.cH), Float32(wc.rrH),
    )
end

_rw_unwrap(run)=(i=findfirst(f->f isa UnwrapFeature,run.features); i===nothing ? nothing : run.features[i].arrays)
_rw_uniform(w)=w.maxiter>Int32(0) && w.settle.symmetric_geom && w.settle.uniform_mass
_rw_use_df64(::Type{T},w) where {T}=(T===Float32) && (_rw_settle_mode(T,w)===:df64) && _rw_uniform(w)
_rw_df64_blocks(nw::Int,nsol::Int,sol::Bool)=cld(cld(nw,10)+(sol ? cld(nsol,32) : 0),4)

# Dynamic occupancy-aware `(threads, blocks)` for 3-lane warp-cooperative rigid-water kernels
# (queries `CUDA.attribute` on the active GPU; zero hardcoded device constants).
function _rw_df64_launch_cfg(nw::Int,nsol::Int,sol::Bool)
    dev=CUDA.device()
    warp_sz=CUDA.attribute(dev,CUDA.DEVICE_ATTRIBUTE_WARP_SIZE)
    max_regs_sm=CUDA.attribute(dev,CUDA.DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR)
    max_blks_sm=CUDA.attribute(dev,CUDA.DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR)
    max_thr_sm=CUDA.attribute(dev,CUDA.DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR)
    reg_est=48
    best_thr=4*warp_sz; best_occ=0
    for thr in (2*warp_sz,3*warp_sz,4*warp_sz)
        blks_reg=max_regs_sm÷(reg_est*thr)
        blks=min(max_blks_sm,max_thr_sm÷thr,blks_reg)
        occ=blks*thr
        if occ>best_occ
            best_occ=occ; best_thr=thr
        end
    end
    total_warps=cld(nw,10)+(sol ? cld(nsol,warp_sz) : 0)
    bl=cld(total_warps,best_thr÷warp_sz)
    return best_thr,bl
end

function _cc_warp_launch_cfg(total_warps::Int)
    dev=CUDA.device()
    warp_sz=CUDA.attribute(dev,CUDA.DEVICE_ATTRIBUTE_WARP_SIZE)
    max_regs_sm=CUDA.attribute(dev,CUDA.DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR)
    max_blks_sm=CUDA.attribute(dev,CUDA.DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR)
    max_thr_sm=CUDA.attribute(dev,CUDA.DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR)
    reg_est=64
    best_thr=2*warp_sz; best_occ=0
    for thr in (2*warp_sz,4*warp_sz)
        blks_reg=max_regs_sm÷(reg_est*thr)
        blks=min(max_blks_sm,max_thr_sm÷thr,blks_reg)
        occ=blks*thr
        if occ>best_occ
            best_occ=occ; best_thr=thr
        end
    end
    return best_thr,cld(max(total_warps,1),best_thr÷warp_sz)
end

function _dry_cluster_baoab_ok(run)
    run.cluster===nothing && return false
    _rw_feature_or_nothing(run)===nothing || return false
    th=run.thermostat
    (th isa LangevinData && th.scheme==LANGEVIN_BAOAB) || return false
    all(f->any(F->f isa F,RW_FAST_FEATURES),run.features) || return false
    any(needs_neighbors,run.features) && return false
    return length(run.r[1])>0
end

function _can_fuse_posq(run,b)
    b===nothing && return false
    eng=b.eng
    ClusterPairs._use_f32_shift_active(eng) || return false
    if rw_fast_path(run)
        return _rw_use_df64(eltype(run.r[1]),_rw_feature(run).ws)
    end
    return _dry_cluster_baoab_ok(run) && eltype(run.r[1])===Float32
end

function _baoab_interstep_fusable(run)
    run.cluster===nothing && return false
    th=run.thermostat
    (th isa LangevinData && th.scheme==LANGEVIN_BAOAB) || return false
    any(needs_neighbors,run.features) && return false
    return rw_fast_path(run) || _dry_cluster_baoab_ok(run)
end

@inline function _rw_list_args(::Type{T},eng::ClusterPairs.ClusterPairEngine) where {T}
    L=eng.list
    return L.flags,(L.rx0,L.ry0,L.rz0),(L.px0,L.py0,L.pz0),T(eng.skin/2)^2,T(eng.prune_buffer/2)^2,L.nstlist>0
end

_rw_bath_args(run)=(th=run.thermostat; (th.kacc,th.nacc,th.target,th.tau,th.kinetic,th.exchange,th.scale,th.dof,
    run.neighbors.state,th.seed,Float64(run.dt),3.0,th.cdof,th.interval))
