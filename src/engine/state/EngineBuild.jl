# Included in ParticleDynamics.DeviceEngine. `StateEngine` and `MeshTune` types,
# engine capture (`_capture_engine`, `_capture_cluster_engine`), graph recapture,
# box wrapping, and deterministic GPU workspace disposal (`_dispose!`).

mutable struct StateEngine
    run::Any
    plain::Any
    sampled::Any
    fingerprint::Any
    spec::Any          # integrator spec of the capture (fingerprint checks outside step!)
    settings::NamedTuple
    launched::Int      # graph launches since capture
    device_step0::Int  # device step counter at capture
    host_call::Bool    # inside the host force call of a split step
    flags::Vector{Int8} # graph of every launch since the last boundary: 0 plain, 1 sampled, 2 pressure event
                        # (capacity recovery replays them)
    recoveries::Int    # capacity recoveries so far
    graph_box::Any     # box the graphs captured (box changes)
    stale::Bool        # the box differs from graph_box, or list storage was reallocated since capture
    stale_storage::Bool
    moved::Bool        # forces invalid only because `set_box!` moved the cell (and scaled coordinates) on the engine
    event::Any         # step graph with a device pressure event, or nothing
    virial::Any        # step graph before an event: virial trace only (kind 3), or nothing
    fast::Any          # plain step without list decisions between scheduled steps, or nothing
    sort::Any          # host-scheduled sort step of a fused ELL run, or nothing
    sort_due::Int      # device step of the next sort step
    tune::Any          # mesh-priority choice of the fast graph (MeshTune), or nothing
    prune::Any         # scheduled plain step with its pruning pass unconditional, or nothing
    build::Any         # scheduled plain build step without conditional nodes, or nothing
    mc_step::Any       # lightweight MC-energy step graph (kind 5: skips observables/virials), or nothing
    batches::Dict{Any,Any} # lazy K-step batched CUDA graph cache (cleared on recapture/dispose)
    build_pending::Bool    # pending cluster request_build! must not be skipped by :fast/:prune
    respa_singles::Any     # lazy Dict for mts_mesh_interval > 1 single-step graphs, or nothing
end

"""Choice of mesh priority (`high=false` vs `high=true`):
- In `step_many!` (production path), tunes directly on the actual K-step batched CUDA graph
  by alternating `high=true` and `high=false` on matched-workload batches (after 1 warm batch),
  timed with `CuEvent`s, picking the lower median in ~5–7 batches (<15 ms on typical systems).
- In single-step `step!`, alternates `e.fast` and `t.alt` after `MESH_TUNE_WARM` launches.
The physics is identical either way."""
mutable struct MeshTune
    alt::Any                    # high-priority single-step fast graph (lazy; until decided)
    n::Int                      # single-step fast launches seen
    samples::Vector{Any}        # (start event, stop event, high) for single-step tuning
    decided::Bool
    high::Bool                  # the choice once decided
    bn::Int                     # batch launches seen during batch tuning
    bsig::Any                   # matched batch workload signature (K, nbuilds, nprunes)
    bsamples::Vector{Any}       # (start event, stop event, high) for batch tuning
    bcache::Dict{Any,Any}       # (key, high) => CuGraphExec during batch tuning
    brepeat::Bool               # true when batch key repeats every launch
end
MeshTune(alt=nothing)=MeshTune(alt,0,Any[],false,false,0,nothing,Any[],Dict{Any,Any}(),false)
const MESH_TUNE_WARM=40
const MESH_TUNE_BLOCK=8
const MESH_TUNE_ROUNDS=4

_fast_high(e)=e.tune===nothing ? engine_config().mesh_priority : e.tune.decided && e.tune.high

function _clear_batch_tune!(t::MeshTune)
    t.bn=0; t.bsig=nothing; empty!(t.bsamples); empty!(t.bcache); t.brepeat=false
    return nothing
end

function _apply_mesh_tune_winner!(e,t::MeshTune;from_batch::Bool=false)
    if t.high
        if !from_batch
            r_ev=_respa_default_role(e.run,:event); r_vi=_respa_default_role(e.run,:virial); r_f=_respa_default_role(e.run,:fast)
            e.fast=t.alt!==nothing ? t.alt : capture_fast_graph(e.run;high=true,respa_role=r_f)
            e.prune===nothing || (e.prune=capture_known_graph(e.run,:prune;high=true,respa_role=r_f))
            e.build===nothing || (e.build=capture_known_graph(e.run,:build;high=true,respa_role=r_f))
            e.event===nothing || (e.event=capture_event_graph(e.run;high=true,respa_role=r_ev))
            e.virial===nothing || (e.virial=virial_trace_ok(e.run) ? capture_virial_graph(e.run;high=true,respa_role=r_vi) : capture_crescale_virial_graph(e.run;high=true,warm=false,respa_role=r_vi))
            e.mc_step===nothing || (e.mc_step=capture_mc_step_graph(e.run;high=true,warm=false,respa_role=r_ev))
        end
        e.respa_singles===nothing || empty!(e.respa_singles)
        if _has_barostat(e.run)
            bar=_baro_ctx(e.run).barostat
            bar isa DeviceMonteCarloBarostat && (bar.mc_fast_graph[]=nothing)
        end
    end
    t.alt=nothing; empty!(t.samples); _clear_batch_tune!(t); t.decided=true
    return nothing
end

@inline function _respa_default_role(run,kind::Symbol)
    (run.cluster===nothing || !_respa_active(run.cluster)) && return :none
    kind===:event && return :last
    kind===:virial && return run.cluster.mts_interval==2 ? :first : :mid
    return :first
end

function _batch_tune_sig(kinds::AbstractVector{Symbol})
    nb=0; np=0
    @inbounds for k in kinds
        if k===:build || k===:mc_build || k===:virial_build || k===:event_build
            nb+=1
        elseif k===:prune || k===:mc_prune || k===:virial_prune || k===:event_prune
            np+=1
        end
    end
    return (length(kinds),nb,np)
end

@inline function _batch_key_repeating(key)
    key isa Tuple || return false
    tag=key[1]
    (tag===:list_cycle || tag===:plain_batch) && return true
    if (tag===:npt_mc_cycle || tag===:npt_cr_cycle) && length(key)>=5
        return key[2]%key[5]==0
    end
    return false
end

@inline function _batch_tune_eligible(key)
    key isa Tuple || return false
    tag=key[1]
    return tag===:list_cycle || tag===:npt_mc_cycle || tag===:npt_cr_cycle ||
           tag===:npt_mc_plain || tag===:npt_cr_plain || tag===:plain_batch
end

function _tuned_batch_launch!(t::MeshTune,e,key,kinds::AbstractVector{Symbol};warm::Bool=true)
    if t.bn==0
        g=get!(t.bcache,(key,false)) do
            capture_batch_steps(e.run,kinds;high=false,warm)
        end
        CUDA.launch(g)
        t.bn+=1
        return nothing
    end
    if !_batch_tune_eligible(key)
        g=get!(t.bcache,(key,false)) do
            capture_batch_steps(e.run,kinds;high=false,warm)
        end
        CUDA.launch(g)
        t.bn+=1
        return nothing
    end
    sig=_batch_tune_sig(kinds)
    if t.bsig===nothing
        t.bsig=sig
        t.brepeat=_batch_key_repeating(key)
    end
    if sig!=t.bsig
        g=get!(t.bcache,(key,false)) do
            capture_batch_steps(e.run,kinds;high=false,warm)
        end
        CUDA.launch(g)
        t.bn+=1
        return nothing
    end
    if t.brepeat
        # Ensure both `(key, false)` and `(key, true)` execute at least once untimed on the matched
        # workload before recording timed samples (eliminates first-launch graph cold bias).
        if !haskey(t.bcache,(key,false))
            g=capture_batch_steps(e.run,kinds;high=false,warm)
            t.bcache[(key,false)]=g
            CUDA.launch(g)
            t.bn+=1
            return nothing
        elseif !haskey(t.bcache,(key,true))
            g=capture_batch_steps(e.run,kinds;high=true,warm)
            t.bcache[(key,true)]=g
            CUDA.launch(g)
            t.bn+=1
            return nothing
        end
    end
    sidx=length(t.bsamples)+1
    h=iseven(sidx)
    g=get!(()->capture_batch_steps(e.run,kinds;high=h,warm),t.bcache,(key,h))
    a=CUDA.CuEvent(); b=CUDA.CuEvent()
    CUDA.record(a); CUDA.launch(g); CUDA.record(b)
    push!(t.bsamples,(a,b,h))
    t.bn+=1
    target_pairs=3
    length(t.bsamples)<2*target_pairs && return nothing
    CUDA.device_synchronize()
    med_hi(hi)=(xs=sort!([CUDA.elapsed(s[1],s[2]) for s in t.bsamples if s[3]==hi]); xs[cld(length(xs),2)])
    t.high=med_hi(true)<0.996*med_hi(false)
    maxc=engine_config().max_cached_batches
    empty!(e.batches)
    for ((bk,bh),bg) in t.bcache
        bh==t.high && length(e.batches)<maxc && (e.batches[bk]=bg)
    end
    _apply_mesh_tune_winner!(e,t;from_batch=true)
    return nothing
end

function _tuned_launch!(t::MeshTune,e)
    t.n+=1
    k=t.n-MESH_TUNE_WARM
    k<=0 && (CUDA.launch(e.fast); return nothing)
    t.alt===nothing && (t.alt=capture_fast_graph(e.run;high=true))
    high=isodd(cld(k,MESH_TUNE_BLOCK))
    a=CUDA.CuEvent(); b=CUDA.CuEvent()
    CUDA.record(a); CUDA.launch(high ? t.alt : e.fast); CUDA.record(b)
    push!(t.samples,(a,b,high))
    k<2*MESH_TUNE_BLOCK*MESH_TUNE_ROUNDS && return nothing
    CUDA.device_synchronize()
    med(h)=(x=sort([CUDA.elapsed(s[1],s[2]) for s in t.samples if s[3]==h]); x[cld(length(x),2)])
    t.high=med(true)<med(false)
    _apply_mesh_tune_winner!(e,t)
    return nothing
end

# Periodic image inside the engine's centered box [-L/2, L/2] for coordinates outside it
# (user edits between evaluations); coordinates already inside are untouched. Cluster-pair
# states take any image, so they are left as they are.
function _wrap_into_box_kernel!(x,L::T) where {T}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(x) && return nothing
    @inbounds begin
        v=x[i]; h=T(0.5)*L
        if isfinite(v) && (v<-h || v>h)
            w=v-L*round(v/L)
            w<-h && (w+=L)
            w>h && (w-=L)
            x[i]=clamp(w,-h,h)
        end
    end
    return nothing
end
function _wrap_into_box!(st;contact_rows::Bool=false)
    # cluster pairs take any image; their ELL contact rows (collision counting) do not
    st.nonbonded_backend===:cluster && !contact_rows && return nothing
    for (x,L) in zip(_coords(st),_box(st))
        @cuda threads=256 blocks=cld(length(x),256) _wrap_into_box_kernel!(x,eltype(x)(L))
    end
    return nothing
end

"""The user's list capacity (`build_simulation(cap=…)`, sized for the staged radius
rc + skin), scaled to the engine's list radius `reach`. This is a floor, so
users who expect their system to densify can reserve room."""
_user_cap(st,reach,D)=st.nbh isa NL.NeighborMatrix ?
    ceil(Int,Int(st.nbh.cap)*(reach/(Float64(st.nbh.cutoff)+Float64(st.nbh.skin)))^D) : 0

# Required capacity after a failed estimate: build a throwaway list with ample
# capacity at the same radius (construction-time host boundary only).
function cap_required(st,cutoff,skin,box;allpairs::Bool=false)
    N=length(st.rx); T=eltype(st.rx)
    ws=NL.DeviceNeighborWorkspace(T,N,box;cutoff,skin=T(skin),cap=N,step=st.step,allpairs)
    NL.decide_device_neighbors!(ws,_coords(st)...)
    refs=_refs(ws.list,Val(length(box)))
    NL._device_rebuild!(ws,_coords(st),refs)
    return NL.device_neighbor_status(ws).required
end

function _split_custom_sorted_arrays(st::SC.SimulationState, base_real::Tuple, base_int::Tuple, base_mat::Tuple)
    pot = st.pair_potential
    pot === nothing && return (), (), ()
    arrs = SC.sorted_particle_arrays(pot, st)
    isempty(arrs) && return (), (), ()
    N = length(st.rx)
    seen = IdDict{Any,Bool}()
    for a in (_coords(st)..., _velocities(st)..., _forces(st)..., st.Epot, st.virial_nonbonded, st.tag,
              base_real..., base_int..., base_mat...)
        a === nothing || (seen[a] = true)
    end
    creal = Any[]; cint = Any[]; cmat = Any[]
    for a in arrs
        a === nothing && continue
        a isa CuArray || throw(ArgumentError("sorted_particle_arrays entries must be CuArrays; got $(typeof(a))"))
        haskey(seen, a) && continue
        seen[a] = true
        if ndims(a) == 1
            length(a) == N || throw(DimensionMismatch("sorted_particle_arrays vector must have length N=$(N); got $(length(a))"))
            if eltype(a) <: AbstractFloat
                push!(creal, a)
            else
                push!(cint, a)
            end
        elseif ndims(a) == 2
            size(a, 1) == N || throw(DimensionMismatch("sorted_particle_arrays matrix must have N=$(N) rows; got $(size(a, 1))"))
            push!(cmat, a)
        else
            throw(ArgumentError("sorted_particle_arrays supports 1D and 2D CuArrays; got $(ndims(a))D"))
        end
    end
    return Tuple(creal), Tuple(cint), Tuple(cmat)
end

"""Capture an engine for `st`. With `evaluation=true` the engine only evaluates
forces outside `step!`: no graphs, no fusion and no spatial sorting (callers such as
the minimizer keep slot-indexed data), NVE features, and a fingerprint that never
matches a stepping spec, so the first `step!` captures a stepping engine."""
function _capture_engine(st::SC.SimulationState{T},dt::T,spec=SC.nve(st);evaluation::Bool=false) where {T}
    st.nonbonded_backend===:cluster && return _capture_cluster_engine(st,dt,spec;evaluation)
    !evaluation && engine_config().mts_mesh_interval>1 && st.electrostatics!==nothing &&
        throw(ArgumentError("mts_mesh_interval > 1 requires the :cluster nonbonded backend (set_nonbonded_backend!(st, :cluster))"))
    N=length(st.rx); box=_box(st); D=length(box); density=N/prod(Float64.(box))
    model,model_data,list_cutoff=pair_model(st)
    s=engine_settings(N,density;cutoff=list_cutoff,dims=D)
    policy_skin=s.skin
    cfg=engine_config()
    evaluation && (s=merge(s,(;fused=false)))
    s=merge(s,(;skin=_desired_skin(st,policy_skin)))
    cfg.cell_sub>0 && (s=merge(s,(;cell_sub=cfg.cell_sub)))
    thermostat=_thermostat(st,spec,dt)
    features=make_features(st,spec)  # Features.jl registry (unwrap, masses, freeze, OU, …)
    host=any(host_forces,features)   # forces from the host between graph segments
    # fusable thermostats (NVE, single-bath CSVR, and single-bath BAOAB)
    (_thermostat_fusable(thermostat,D) &&
        all(f->fusable(f) || (model isa ChargedPairs && f isa MassFeature),features) && !(model isa NoPairs)) ||
        (s=merge(s,(;fused=false))) # other thermostats, most features and pair-free states run unfused
    # the fused gather-kick differentiates the potential grid (analytic-differentiation gather):
    # P3M-ik runs unfused, through `mesh_gather!`
    (st.electrostatics===nothing || ES.gather_sets(st.electrostatics)) || (s=merge(s,(;fused=false)))
    # Spec-owned per-particle arrays are permuted with the particles by sorting.
    spec_real=thermostat isa Union{LangevinData,BrownianData} ? (thermostat.gamma,thermostat.noise) : ()
    spec_int=thermostat isa CSVRData ? (thermostat.bath_id,) :
        thermostat isa NHCData ? (spec.workspace.particle_bath_id,) : ()
    lj=st.pair_lj
    allpairs,skin_=_list_mode(st,s.skin,policy_skin)            # small boxes: all-pairs rows
    allpairs && st.pressure_control!==nothing && !_is_mc_barostat(st.pressure_control) && !evaluation &&
        throw(ArgumentError("Device pressure control needs a cell grid (the box is too small for the list radius)"))
    s=merge(s,(;skin=skin_)); allpairs && (s=merge(s,(;build_lanes=1)))
    skin=T(s.skin)
    reach=list_cutoff+s.skin
    # Uniform-density estimate; the user's `cap` (scaled to this radius) is a floor.
    cap=max(ceil(Int,1.5*(D==3 ? 4pi/3*reach^3 : pi*reach^2)*density+64),_user_cap(st,reach,D))
    combine=()->SC._combine_virial!(st)
    base_real=(_old_forces(st)...,st.dq,st.dU,st.Ekin,st.virial,st.Epot_accum,st.Ekin_accum,st.virial_accum,
        (st.sigma_particle===nothing ? () : (st.sigma_particle,))...,(st.charge===nothing ? () : (st.charge,))...,
        spec_real...,features_sorted_real(features)...)
    base_int=(st.typeid,spec_int...,features_sorted_int(features)...)
    base_mat=(st.virial_bonded,st.virial_tensor,st.virial_tensor_accum)
    c_real,c_int,c_mat=_split_custom_sorted_arrays(st,base_real,base_int,base_mat)
    shared=(f=_forces(st),energy=st.Epot,virial=st.virial_nonbonded,virial_global=st.virial_global,tags=st.tag,
        extra_real=(base_real...,c_real...),
        extra_int=(base_int...,c_int...),extra_mat=(base_mat...,c_mat...),
        slot_of=_topology_map(st)[2])   # sorted bonded states: id → slot, refreshed at every sort
    pc=st.pressure_control
    baro=if evaluation || pc===nothing
        nothing
    elseif pc.control isa SC.MonteCarloBarostatSpec
        solver_rc=st.electrostatics===nothing ? 0.0 : 2.0*Float64(st.electrostatics.spec.real_cutoff)
        rlist=Float64(list_cutoff)+Float64(skin)
        min_box,chk_grid=if allpairs
            (max(max(2.0*rlist,solver_rc)*(1.0+1e-4),floatmin(Float64)),false)
        else
            (max(max(3.0*rlist,solver_rc)*(1.0+1e-4),floatmin(Float64)),true)
        end
        DeviceMonteCarloBarostat(st,pc.control;min_box_cutoff=min_box,check_grid=chk_grid)
    else
        DeviceCRescale(st,pc.control,pc.interval,dt)
    end
    mesh=(st.electrostatics===nothing || st.nonbonded_backend===:cluster) ? nothing :
        (solver=st.electrostatics,q=st.charge,Vglobal=st.virial_global,order=CuArray(Int32.(1:N)),
         sorder=CuArray(_spread_order(N,prod(st.electrostatics.ws.mesh)*sizeof(T))),   # spread visit order
         xq=CuArray{NTuple{4,VecElement{T}}}(undef,N))   # packed (x, y, z, q), written by the spread
    _wrap_into_box!(st)   # guard initial ELL binning against 1-ulp out-of-box coordinates (e.g. InitGenerators)
    make(cap)=Run(_coords(st),_velocities(st),box;cutoff=T(list_cutoff),skin,cap,dt,mass=st.mass,barostat=baro,mesh,
        sigma=lj.σ,epsilon=lj.ϵ,step=st.step,spatial_reorder=!evaluation && st.tag!==nothing && !allpairs,allpairs,
        reorder_interval=st.reorder_interval,force_lanes=s.force_lanes,build_lanes=s.build_lanes,
        rebuild_policy=:displacement,fused=s.fused,shared,sample_hook=host ? nothing : combine,model,model_data,
        thermostat,features,cell_sub=s.cell_sub,diagnostics=cfg.diagnostics)
    # Size capacity from the measured maximum row, with headroom for later
    # density fluctuations; the estimate assumes uniform density. A row that
    # still overflows during a run latches an error reported at the next boundary.
    run=try
        make(cap)
    catch err
        err isa NL.NeighborCapacityError || rethrow()
        nothing
    end
    required=run===nothing ? cap_required(st,T(list_cutoff),skin,box;allpairs) : NL.device_neighbor_status(run.neighbors;check=false).required
    target=max(cap,ceil(Int,1.3*required)+16)
    if run===nothing || target>cap
        run=nothing; GC.gc(); CUDA.reclaim()
        run=make(target)
    end
    ext=_ext_feature(run)
    ext===nothing || (ext.run_ref[]=run)
    # Compile the hook's kernel outside capture (recomputes st.virial; harmless). The
    # staged provider path never combines the virial, so host-force runs have no hook;
    # their first forces (and energies) come from the provider at the current positions.
    if host
        if !evaluation
            host_force!(_host_feature(run),st,true)
            if ext!==nothing && ext.mode===:additive
                features_after_force!(run;energy=true)
                combine()
            end
        end
    else
        combine()
    end
    CUDA.synchronize()
    plain,sampled=evaluation ? (nothing,nothing) : capture_graphs(run)
    event=(evaluation || host || !(baro isa DeviceCRescale)) ? nothing : capture_event_graph(run)
    sortg=(evaluation || !host_sorted(run)) ? nothing : capture_sort_graph(run)
    status=NL.device_neighbor_status(run.neighbors)
    sync_ordering_state!(run,st)
    fp=evaluation ? _evaluation_fingerprint(st,dt) : _fingerprint(st,dt,spec)
    due=sortg===nothing ? 0 : status.step+run.ordering.interval
    flags=Int8[]; sizehint!(flags,BOUNDARY_LAUNCHES)
    return StateEngine(run,plain,sampled,fp,evaluation ? nothing : spec,s,0,status.step,false,flags,0,box,false,false,false,event,nothing,nothing,
        sortg,due,nothing,nothing,nothing,nothing,Dict{Any,Any}(),false,nothing)
end

"""Cluster-pair runs: the cluster backend supplies pair (and mesh) forces; the ELL
workspace is the control block. Its list is built only when a feature reads contact
rows (collision counting, the vdW cutoff plus the cluster skin)."""
function _capture_cluster_engine(st::SC.SimulationState{T},dt::T,spec;evaluation::Bool=false) where {T}
    N=length(st.rx); box=st.box3
    eng=_with_additive_hidden(() -> SC._cluster_engine!(st), st)
    CP.setup!(eng,box;rz=st.rz)
    pc=st.pressure_control
    baro=if evaluation || pc===nothing
        nothing
    elseif pc.control isa SC.MonteCarloBarostatSpec
        solver_rc=st.electrostatics===nothing ? 0.0 : 2.0*Float64(st.electrostatics.spec.real_cutoff)
        dsolver_rc=st.dispersion===nothing ? 0.0 : 2.0*Float64(st.dispersion.spec.real_cutoff)
        min_box=max(max(2.0*Float64(CP.engine_rlist(eng)),solver_rc,dsolver_rc)*(1.0+1e-4),floatmin(Float64))
        DeviceMonteCarloBarostat(st,pc.control;min_box_cutoff=min_box,check_grid=true)
    else
        DeviceCRescale(st,pc.control,pc.interval,dt)
    end
    meshed=st.electrostatics!==nothing || st.dispersion!==nothing
    mts=(!evaluation && meshed) ? engine_config().mts_mesh_interval : 1
    if mts>1
        spec isa Union{SC.NVESpec,SC.BAOABSpec,SC.GSMSpec,SC.CSVRSpec,SC.NHCSpec} ||
            throw(ArgumentError("mts_mesh_interval > 1 supports NVE, BAOAB, GSM, CSVR, and NHC integrators; got $(nameof(typeof(spec)))"))
        pc!==nothing && (pc.interval%mts==0 ||
            throw(ArgumentError("Barostat interval $(pc.interval) must be a multiple of mts_mesh_interval $(mts)")))
    end
    backend=ClusterBackend(eng,st.electrostatics,st.charge,st.typeid,meshed ? st.virial_global : nothing;
        barostat=baro,dsolver=st.dispersion,dw=st.dispersion===nothing ? nothing : SC.dispersion_weights(st),mts_interval=mts)
    thermostat=_thermostat(st,spec,dt)
    features=make_features(st,spec)
    host=any(host_forces,features)
    spec_real=thermostat isa Union{LangevinData,BrownianData} ? (thermostat.gamma,thermostat.noise) : ()
    spec_int=thermostat isa CSVRData ? (thermostat.bath_id,) :
        thermostat isa NHCData ? (spec.workspace.particle_bath_id,) : ()
    combine=()->SC._combine_virial!(st)
    shared=(f=_forces(st),energy=st.Epot,virial=st.virial_nonbonded,virial_global=st.virial_global,tags=st.tag,
        extra_real=(_old_forces(st)...,st.dq,st.dU,st.Ekin,st.virial,st.Epot_accum,st.Ekin_accum,st.virial_accum,
            spec_real...,features_sorted_real(features)...),
        extra_int=(st.typeid,spec_int...,features_sorted_int(features)...),extra_mat=(st.virial_bonded,st.virial_tensor,st.virial_tensor_accum))
    lj=st.pair_lj
    keep=any(needs_neighbors,features)   # collision counting / ELL neighbor consumers: real ELL rows
    if keep
        ccut=Float64(st.rcut_pair===nothing ? st.pair_lj.rcut : maximum(Array(st.rcut_pair)))
        cskin=Float64(eng.skin); reach=ccut+cskin; density=N/prod(Float64.(box))
        lap=any(L->floor(L/reach)<3,Float64.(box))   # small boxes: all-pairs contact rows
        lap && 2reach>minimum(Float64.(box)) && throw(ArgumentError(
            "Collision counting needs the contact radius $(reach) within half the box $(box)"))
        lcut,lskin=T(ccut),T(cskin); lcap=min(N,ceil(Int,1.5*4pi/3*reach^3*density+64))
    else
        lcut,lskin,lcap,lap=T(minimum(Float64.(box))/4),zero(T),1,false   # control block only: any valid cell grid
    end
    run=Run(_coords(st),_velocities(st),box;cutoff=lcut,skin=lskin,cap=lcap,dt,mass=st.mass,
        sigma=lj===nothing ? one(T) : lj.σ,epsilon=lj===nothing ? one(T) : lj.ϵ,step=st.step,
        spatial_reorder=false,rebuild_policy=:displacement,fused=false,shared,sample_hook=host ? nothing : combine,
        thermostat,features,cluster=backend,allpairs=lap)
    ext=_ext_feature(run)
    ext===nothing || (ext.run_ref[]=run)
    # one device box for the run: the cluster list reads the workspace's geometry
    CP.set_engine_geom!(eng,run.neighbors.geom)
    if keep   # first contact rows (grown here if the estimate is short), then the flags
        ws=run.neighbors
        _wrap_into_box!(st;contact_rows=true)   # rows need centered coordinates; drifts keep them so
        # every reference defined (the control block is marked valid; request_device_rebuild!
        # offsets only x): uninitialized y/z references could read as NaN in the decision
        foreach(copyto!,_refs(ws.list,Val(length(box))),_coords(st))
        for _ in 1:4
            NL.request_device_rebuild!(ws,_coords(st)); decide_policy!(ws,run.r,Val(:displacement))
            enqueue_rebuild!(run;reorder=false)
            status=NL.device_neighbor_status(ws;check=false)
            status.error==NL.DN_CAPACITY_ERROR || break
            NL.resize_capacity!(ws,ceil(Int,1.3*status.required)+16); NL.rearm_capacity_rebuild!(ws)
        end
        NL.device_neighbor_status(ws)   # any other latched error throws here, at capture
    end
    if host
        if !evaluation
            host_force!(_host_feature(run),st,true)
            features_after_force!(run;energy=true)
            combine()
        end
    else
        enqueue_force!(run;energy=false)   # first list (sized here) and forces
        combine()
    end
    CUDA.synchronize()
    r_ev=_respa_default_role(run,:event); r_vi=_respa_default_role(run,:virial); r_f=_respa_default_role(run,:fast)
    plain,sampled=evaluation ? (nothing,nothing) : capture_graphs(run)
    event=(!evaluation && !host && baro isa DeviceCRescale) ? capture_event_graph(run;respa_role=r_ev) : nothing
    virial=(!evaluation && !host && baro isa DeviceCRescale && st.external_potential===nothing) ?
        (virial_trace_ok(run) ? capture_virial_graph(run;respa_role=r_vi) :
         (_crescale_fast_virial_ok(run,st) ? capture_crescale_virial_graph(run;respa_role=r_vi) : nothing)) : nothing
    mc_step=(!evaluation && !host && baro isa DeviceMonteCarloBarostat && _mc_fast_graph_eligible(run,st)) ?
        capture_mc_step_graph(run;respa_role=r_ev) : nothing
    status=NL.device_neighbor_status(run.neighbors)
    fp=evaluation ? _evaluation_fingerprint(st,dt) : _fingerprint(st,dt,spec)
    fast=(evaluation || host || !host_scheduled(run)) ? nothing : capture_fast_graph(run;respa_role=r_f)
    tune=(fast===nothing || engine_config().mesh_priority || !_has_mesh(run.cluster)) ? nothing : MeshTune(nothing)
    pruneg=fast!==nothing ? capture_known_graph(run,:prune;respa_role=r_f) : nothing
    buildg=fast!==nothing ? capture_known_graph(run,:build;respa_role=r_f) : nothing
    s=(;build_lanes=1,force_lanes=1,skin=Float64(eng.skin),fused=false,cell_sub=1)
    flags=Int8[]; sizehint!(flags,BOUNDARY_LAUNCHES)
    rs=_respa_active(backend) ? Dict{Any,Any}() : nothing
    return StateEngine(run,plain,sampled,fp,evaluation ? nothing : spec,s,0,status.step,false,flags,0,box,false,false,false,event,virial,fast,
        nothing,0,tune,pruneg,buildg,mc_step,Dict{Any,Any}(),false,rs)
end

"""Drop an engine whose device state latched an error (or that cannot follow a new
cell): the next step or evaluation captures afresh from the state, whose arrays the
engine shared; forces are invalid."""
function _abandon_engine!(e::StateEngine,st)
    st.engine===e || return nothing
    st.engine=nothing; _dispose!(e)
    st.force_valid=false; st.energy_valid=false
    return nothing
end
SC._engine_invalidated!(e::StateEngine)=(e.moved=false; nothing)
"""Settle the engine's pending steps and discard it (no staged list is rebuilt)."""
const _REENTRANT_PROVIDER="An external force provider must not evaluate forces through the state or step it " *
    "(called from `external_forces!` during a device-engine step)"
function SC._drop_engine!(e::StateEngine,st)
    st.engine===e || return nothing
    e.host_call && error(_REENTRANT_PROVIDER)
    try
        SC._engine_boundary!(e,st)
    finally
        st.engine=nothing; _dispose!(e)
    end
    return nothing
end
function SC._evaluation_refusal(st::SC.SimulationState,spring::Bool)
    (isfinite(st.dt) && st.dt>0) || return "the state's dt must be finite and positive"
    spring==(_freeze_active(st) && st.freeze_mode==SC.FREEZE_SPRING) ||
        return "the requested freeze tether ($(spring)) differs from the state's freeze control"
    return something(engine_unsupported_reason(st,SC.nve(st)),"unsupported configuration")
end
_tether_active(run)=any(f->f isa FreezeFeature && f.active && f.mode==FREEZE_SPRING_ENGINE,run.features)
SC._engine_neighbor_rows(e::StateEngine)=(e.run.neighbors.list.neighbors_flat,e.run.neighbors.list.counts)

"""Recapture every step graph of `e` (regular, sampled and the pressure-event graph)."""
function _recapture!(e;warm::Bool=true)
    hi=_fast_high(e)
    r_ev=_respa_default_role(e.run,:event); r_vi=_respa_default_role(e.run,:virial); r_f=_respa_default_role(e.run,:fast)
    e.plain,e.sampled=capture_graphs(e.run;warm,high=hi)
    e.event===nothing || (e.event=capture_event_graph(e.run;high=hi,respa_role=r_ev))
    e.virial===nothing || (e.virial=virial_trace_ok(e.run) ? capture_virial_graph(e.run;high=hi,respa_role=r_vi) : capture_crescale_virial_graph(e.run;high=hi,warm,respa_role=r_vi))
    e.fast===nothing || (e.fast=capture_fast_graph(e.run;high=hi,respa_role=r_f))
    if e.tune!==nothing && !e.tune.decided   # restart the choice on the new graphs
        e.tune.alt=nothing; e.tune.n=0; empty!(e.tune.samples); _clear_batch_tune!(e.tune)
    end
    e.sort===nothing || (e.sort=capture_sort_graph(e.run))
    e.prune===nothing || (e.prune=capture_known_graph(e.run,:prune;high=hi,respa_role=r_f))
    e.build===nothing || (e.build=capture_known_graph(e.run,:build;high=hi,respa_role=r_f))
    e.mc_step===nothing || (e.mc_step=capture_mc_step_graph(e.run;high=hi,warm,respa_role=r_ev))
    empty!(e.batches)
    e.respa_singles===nothing || empty!(e.respa_singles)
    if _has_barostat(e.run)
        bar=_baro_ctx(e.run).barostat
        if bar isa DeviceMonteCarloBarostat
            bar.mc_fast_graph[]=nothing
        end
    end
    warm && (e.build_pending=false)
    return nothing
end

function _refresh_graphs!(e::StateEngine,st)
    SC._engine_boundary!(e,st)
    _recapture!(e)
    e.graph_box=_box(st); e.stale=false; e.stale_storage=false
    return nothing
end

_dispose_ordering!(::Nothing)=nothing
function _dispose_ordering!(ow::OrderingWorkspace)
    _safe_free!(ow.scratch)
    _safe_free!(ow.virial_scratch)
    _safe_free!(ow.tag_scratch)
    _safe_free!(ow.cell_scratch)
    _safe_free!(ow.state)
    _safe_free!(ow.extra_real_scratch)
    _safe_free!(ow.extra_int_scratch)
    _safe_free!(ow.extra_mat_scratch)
    return nothing
end

_dispose_feature!(::EngineFeature)=nothing
function _dispose_feature!(f::RigidWaterFeature)
    _safe_free!(f.vcons)
    _safe_free!(f.solute_ids)
    _safe_free!(f.solute_imass)
    return nothing
end
function _dispose_feature!(f::ConstraintClustersFeature)
    _safe_free!(f.vclust)
    if f.ws.free_cache!==nothing
        _,fids,fim=f.ws.free_cache
        _safe_free!(fids)
        _safe_free!(fim)
        f.ws.free_cache=nothing
    end
    return nothing
end
_dispose_feature!(f::OUFeature)=(_safe_free!(f.col); nothing)
_dispose_feature!(f::BondFeature)=(_safe_free!(f.invalid); nothing)
_dispose_feature!(f::ExternalPotentialFeature)=(f.run_ref[]=nothing; nothing)

_dispose_thermostat!(::Any)=nothing
function _dispose_thermostat!(th::LangevinData)
    _safe_free!(th.c64)
    _safe_free!(th.rr64)
    th.cT!==th.c64 && _safe_free!(th.cT)
    th.rrT!==th.rr64 && _safe_free!(th.rrT)
    return nothing
end
function _dispose_thermostat!(th::CSVRData)
    _safe_free!(th.kacc)
    _safe_free!(th.nacc)
    _safe_free!(th.cdof)
    _safe_free!(th.kfull)
    _safe_free!(th.nfull)
    return nothing
end
function _dispose_thermostat!(th::NHCData)
    _safe_free!(th.kacc)
    _safe_free!(th.nacc)
    hasproperty(th,:cdof) && _safe_free!(getproperty(th,:cdof))
    return nothing
end

"""Free the GPU workspaces a replaced engine owns (never the state's arrays), in stream
order on the task stream. Otherwise their finalizers run later on other threads and can
land inside a graph capture of the replacing engine, invalidating it (seen 13 Oct once R3
phase 2 made every first evaluation create an evaluation-only engine)."""
function _dispose!(e::StateEngine)
    CUDA.device_synchronize()
    run=e.run
    # the state's cluster list outlives the run: it keeps its own copy of the device box
    if run.cluster!==nothing && CP.engine_geom(run.cluster.eng)===run.neighbors.geom
        CP.set_engine_geom!(run.cluster.eng,copy(run.neighbors.geom))
    end
    for x in (run.neighbors,run.neighbors.list,run.traversal,run.observables,run.fusion)
        x===nothing || _free_fields!(x)
    end
    _dispose_ordering!(run.ordering)
    foreach(_dispose_feature!,run.features)
    _dispose_thermostat!(run.thermostat)
    if run.mesh!==nothing
        _safe_free!(run.mesh.order)
        run.mesh.sorder!==run.mesh.order && _safe_free!(run.mesh.sorder)
        _safe_free!(run.mesh.xq)
    end
    run.barostat!==nothing && _dispose_barostat!(run.barostat)
    if run.cluster!==nothing
        if run.cluster.barostat!==nothing && run.cluster.barostat!==run.barostat
            _dispose_barostat!(run.cluster.barostat)
        end
        run.cluster.barostat=nothing
        run.cluster.spread_order!==nothing && run.cluster.spread_order!==run.cluster.order &&
            _safe_free!(run.cluster.spread_order)
        _safe_free!(run.cluster.order)
        _safe_free!(run.cluster.perm)
        _safe_free!(run.cluster.nsup)
        run.cluster.spread_order=nothing; run.cluster.order=nothing
        run.cluster.perm=nothing; run.cluster.nsup=nothing
        if run.cluster.static14!==nothing
            s14=run.cluster.static14
            _safe_free!(s14.ij); _safe_free!(s14.c0)
            _safe_free!(s14.ce); _safe_free!(s14.static_ok)
            run.cluster.static14=nothing
        end
        if run.cluster.f_slow!==nothing
            foreach(_safe_free!,run.cluster.f_slow)
            run.cluster.f_slow=nothing
        end
    end
    empty!(e.batches)
    e.respa_singles===nothing || empty!(e.respa_singles)
    e.tune===nothing || (e.tune.alt=nothing; empty!(e.tune.samples); _clear_batch_tune!(e.tune))
    e.plain=nothing; e.sampled=nothing; e.event=nothing; e.virial=nothing; e.fast=nothing; e.sort=nothing; e.tune=nothing
    e.prune=nothing; e.build=nothing; e.mc_step=nothing
    CUDA.device_synchronize()
    return nothing
end
function _free_fields!(x)
    for f in fieldnames(typeof(x))
        _safe_free!(getfield(x,f))
    end
    return nothing
end
