# Included in ParticleDynamics.DeviceEngine. Core `Run` and `SplitStep` types,
# basic NVE/generic drift & kick kernels, force/rebuild/step enqueue helpers,
# and kernel precompilation (`compile_integration!`).

struct Run{T,G,L,D,Tf}
    r::NTuple{D,CuArray{T,1}}
    v::NTuple{D,CuArray{T,1}}
    f::NTuple{D,CuArray{Tf,1}}
    energy::CuArray{Tf,1}
    virial::CuArray{Tf,2}
    virial_global::Union{Nothing,CuArray{Tf,1}}
    neighbors::NL.DeviceNeighborWorkspace{T,D}
    dt::T
    mass::T
    sigma::T
    epsilon::T
    ordering::Union{Nothing,OrderingWorkspace{T}}
    observables::ObservableWorkspace
    traversal::TraversalWorkspace{G,L}
    build_lanes::Int
    rebuild_policy::Symbol
    fusion::Union{Nothing,FusionWorkspace}
    sample_hook::Any # optional capture-safe callable run at the end of sampled steps
    model::Any       # PairModel (isbits) for the cooperative traversal
    model_data::Any  # tuple of coefficient arrays read by the model
    thermostat::Any  # nothing (NVE) or LangevinData (BAOAB/GSM)
    features::Tuple  # active EngineFeatures (host); see Features.jl
    fx::Tuple        # their device parts, passed to kernels as one bundle
    cluster::Any     # nothing (ELL pairs) or ClusterBackend (cluster pairs + mesh)
    barostat::Any    # DeviceCRescale of an ELL run (device pressure control), or nothing (cluster runs: cluster.barostat)
    mesh::Any        # ELL charged runs: (solver, q, Vglobal, order) of the long-range mesh, or nothing
    csvr_lazy_report::Bool # immutable choice shared by graph capture, recovery and host observations
end

@inline coord_eltype(::Run{T,G,L,D,Tf}) where {T,G,L,D,Tf} = T
@inline coord_eltype(::Type{<:Run{T}}) where {T} = T
@inline force_eltype(::Run{T,G,L,D,Tf}) where {T,G,L,D,Tf} = Tf
@inline force_eltype(::Type{<:Run{T,G,L,D,Tf}}) where {T,G,L,D,Tf} = Tf
@inline is_mixed_precision(::Run{T,G,L,D,Tf}) where {T,G,L,D,Tf} = T !== Tf
@inline is_mixed_precision(::Type{<:Run{T,G,L,D,Tf}}) where {T,G,L,D,Tf} = T !== Tf

"""One step of a run whose forces come from the host: graph segments that end
at the step's force evaluations. `step!` launches them in order and calls the
host force hook between consecutive segments; only the final evaluation of a
sampled step (`energy`) computes energies."""
struct SplitStep{G}
    segments::Vector{G}   # instantiated graphs (CUDA graph execs)
    energy::Bool
end

function Run(r::NTuple{D,CuArray{T,1}},v::NTuple{D,CuArray{T,1}},box::NTuple{D,T};
             cutoff,skin,cap,dt,mass=1,sigma=1,epsilon=1,step=0,
             spatial_reorder::Bool=false,reorder_interval::Integer=500,
             row_threads::Integer=256,diagnostics::Bool=true,
             force_lanes::Integer=1,force_layout::Symbol=:ell,build_lanes::Integer=1,
             rebuild_policy::Symbol=:adaptive,fused::Bool=false,shared=nothing,
             sample_hook=nothing,model=nothing,model_data::Tuple=(),thermostat=nothing,features::Tuple=(),
             cluster=nothing,allpairs::Bool=false,barostat=nothing,mesh=nothing,cell_sub::Integer=1,
             force_type::Type{<:AbstractFloat}=T) where {T,D}
    validate_traversal(force_lanes,force_layout)
    D in (2,3) || throw(ArgumentError("The device engine supports 2D and 3D"))
    validate_builder(build_lanes)
    validate_policy(rebuild_policy)
    fused && !_thermostat_fusable(thermostat,D) &&
        throw(ArgumentError("Thermostatted runs other than fusable single-bath CSVR/BAOAB are unfused"))
    # charged (mesh) runs fuse with per-particle masses: their prefix and gather-kick take the masses
    fused && !all(f->fusable(f) || (mesh!==nothing && f isa MassFeature),features) &&
        throw(ArgumentError("A feature of this run requires the unfused path"))
    fused && (rebuild_policy===:displacement && force_layout===:ell ||
        throw(ArgumentError("Control-kernel fusion requires the displacement policy and ELL layout")))
    cluster===nothing || (D==3 && !fused && !spatial_reorder ||
        throw(ArgumentError("Cluster-pair runs are 3D, unfused and unsorted (the list orders clusters itself)")))
    allpairs && (build_lanes==1 && !spatial_reorder ||
        throw(ArgumentError("All-pairs rows (small boxes) use the serial builder and no sorting")))
    N=length(r[1])
    all(length(x)==N for x in (r...,v...)) || throw(DimensionMismatch("Position and velocity arrays differ in length"))
    dt,mass,sigma,epsilon=T.((dt,mass,sigma,epsilon))
    isfinite(dt) && dt>0 || throw(ArgumentError("dt must be positive and finite; got $(dt)"))
    # Zero mass is valid for force evaluation and overdamped dynamics (kinetic energy 0);
    # `compile_integration!` rejects it for inertial integrators.
    isfinite(mass) && mass>=0 || throw(ArgumentError("mass must be nonnegative and finite; got $(mass)"))
    isfinite(sigma) && sigma>0 || throw(ArgumentError("sigma must be positive and finite; got $(sigma)"))
    # ε = 0 is a non-interacting system (pure stochastic dynamics).
    isfinite(epsilon) && epsilon>=0 || throw(ArgumentError("epsilon must be nonnegative and finite; got $(epsilon)"))
    # a device barostat: cells for a box up to 2% smaller (fractional device binning follows the box)
    nb=NL.DeviceNeighborWorkspace(T,N,box;cutoff,skin,cap,step,row_threads,diagnostics,allpairs,
        margin=barostat===nothing ? 1.0 : CP.GEOMETRY_SHRINK,sub=cell_sub)
    traversal=TraversalWorkspace(N,cap,Val(Int(force_lanes)),Val(force_layout))
    if shared===nothing # standalone run: own copies
        Tf=force_type
        rr=map(copy,r); vv=map(copy,v); ff=ntuple(_->CUDA.zeros(Tf,N),D)
        energy=CUDA.zeros(Tf,N); virial=CUDA.zeros(Tf,N,_virial_width(D)); virial_global=nothing
        ordering=spatial_reorder ? OrderingWorkspace(T,N,reorder_interval;dims=D,force_type=Tf) : nothing
    else # aliases another owner's arrays (SimulationState); sorting permutes them in place
        rr=r; vv=v; ff=shared.f; energy=shared.energy; virial=shared.virial
        Tf=eltype(ff[1])
        virial_global=get(shared,:virial_global,nothing)
        all(length(x)==N for x in (ff...,energy)) && size(virial)==(N,_virial_width(D)) ||
            throw(DimensionMismatch("Shared force/energy/virial arrays must have N rows"))
        ordering=spatial_reorder ? OrderingWorkspace(T,N,reorder_interval;dims=D,tags=shared.tags,
            extra_real=shared.extra_real,extra_int=shared.extra_int,extra_mat=shared.extra_mat,
            slot_of=get(shared,:slot_of,nothing),force_type=Tf) : nothing
    end
    run=Run{T,Int(force_lanes),force_layout,D,Tf}(rr,vv,ff,energy,virial,virial_global,nb,dt,mass,sigma,epsilon,
        ordering,ObservableWorkspace(N),traversal,Int(build_lanes),rebuild_policy,
        fused ? FusionWorkspace(T,N) : nothing,sample_hook,
        model===nothing ? UniformLJ{Tf}(Tf(epsilon),Tf(sigma),Tf(cutoff)^2) : model,model_data,thermostat,features,
        device_bundle(features),cluster,barostat,mesh,_csvr_lazy_report(cluster,thermostat,features))
    if cluster===nothing
        decide_policy!(nb,run.r,Val(rebuild_policy))
        enqueue_rebuild!(run)
    else
        control_valid!(nb)   # cluster runs keep the ELL workspace as control block only
        CP.request_rebuild!(cluster.eng)
    end
    _host_forces(run) || enqueue_force!(run)   # host-force runs: the state's owner supplies forces
    features_at_boundary!(run)    # feature checks (e.g. FENE domain) report their own errors first
    enqueue_csvr_draws_now!(run)
    NL.device_neighbor_status(nb) # constructor boundary; throws on invalid input
    return run
end

_virial_width(D)=D==3 ? 6 : 3
_refs(nb,::Val{3})=(nb.rref_x,nb.rref_y,nb.rref_z)
_refs(nb,::Val{2})=(nb.rref_x,nb.rref_y)

# SimulationCore has a fused kick-drift kernel for 3D only; 2D uses the same
# arithmetic without z. Mixed-precision runs (`T !== Tf`) cast `Tf` forces to `T`.
function _kick_drift2_kernel!(rx::CuDeviceVector{T},ry::CuDeviceVector{T},vx::CuDeviceVector{T},
                              vy::CuDeviceVector{T},fx::CuDeviceVector{Tf},fy::CuDeviceVector{Tf},
                              c::T,dt::T,box) where {T,Tf}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(rx) && return nothing
    @inbounds begin
        ux=muladd(c,T(fx[i]),vx[i]); uy=muladd(c,T(fy[i]),vy[i])
        vx[i]=ux; vy[i]=uy
        x=muladd(dt,ux,rx[i]); y=muladd(dt,uy,ry[i])
        Lx,Ly=Definitions.box_lengths(box,Val(2))
        x-=(x>=T(0.5)*Lx)*Lx; x+=(x< -T(0.5)*Lx)*Lx
        y-=(y>=T(0.5)*Ly)*Ly; y+=(y< -T(0.5)*Ly)*Ly
        rx[i]=x; ry[i]=y
    end
    return nothing
end
function _kick_drift3_mixed_kernel!(rx::CuDeviceVector{T},ry::CuDeviceVector{T},rz::CuDeviceVector{T},
                                    vx::CuDeviceVector{T},vy::CuDeviceVector{T},vz::CuDeviceVector{T},
                                    fx::CuDeviceVector{Tf},fy::CuDeviceVector{Tf},fz::CuDeviceVector{Tf},
                                    c::T,dt::T,box) where {T,Tf}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(rx) && return nothing
    @inbounds begin
        ux=muladd(c,T(fx[i]),vx[i]); uy=muladd(c,T(fy[i]),vy[i]); uz=muladd(c,T(fz[i]),vz[i])
        vx[i]=ux; vy[i]=uy; vz[i]=uz
        x=muladd(dt,ux,rx[i]); y=muladd(dt,uy,ry[i]); z=muladd(dt,uz,rz[i])
        Lx,Ly,Lz=Definitions.box_lengths(box,Val(3))
        rx[i]=_wrap(x,Lx); ry[i]=_wrap(y,Ly); rz[i]=_wrap(z,Lz)
    end
    return nothing
end
function _kick3_mixed_kernel!(vx::CuDeviceVector{T},vy::CuDeviceVector{T},vz::CuDeviceVector{T},
                              fx::CuDeviceVector{Tf},fy::CuDeviceVector{Tf},fz::CuDeviceVector{Tf},
                              c::T) where {T,Tf}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(vx) && return nothing
    @inbounds begin
        vx[i]=muladd(c,T(fx[i]),vx[i])
        vy[i]=muladd(c,T(fy[i]),vy[i])
        vz[i]=muladd(c,T(fz[i]),vz[i])
    end
    return nothing
end
function _kick2_mixed_kernel!(vx::CuDeviceVector{T},vy::CuDeviceVector{T},
                              fx::CuDeviceVector{Tf},fy::CuDeviceVector{Tf},c::T) where {T,Tf}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(vx) && return nothing
    @inbounds begin
        vx[i]=muladd(c,T(fx[i]),vx[i])
        vy[i]=muladd(c,T(fy[i]),vy[i])
    end
    return nothing
end
# Generic kick-drift for features that change the NVE integration (e.g. unwrapped
# coordinates: unwrap += dt·v; per-particle masses: dt/(2m_i)). The tuned NVE
# kernels stay in use otherwise.
function _kick_drift_unwrap_kernel!(r::NTuple{D,<:CuDeviceVector{T}},v::NTuple{D,<:CuDeviceVector{T}},
                                    f::NTuple{D,<:CuDeviceVector{Tf}},c::T,dt::T,box,fx,mass::T) where {D,T,Tf}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(r[1]) && return nothing
    @inbounds begin
        ci=kick_coef(fx,c,dt,mass,i)
        u=map((a,b)->muladd(ci,T(b),a),_get(v,i),_get(f,i))
        _put!(v,i,u)
        dp=map(a->dt*a,u)
        displace!(fx,i,dp)
        _put!(r,i,map((a,p,L)->_wrap(a+p,L),_get(r,i),dp,Definitions.box_lengths(box,Val(D))))
    end
    return nothing
end
function _kick_generic_kernel!(v::NTuple{D,<:CuDeviceVector{T}},f::NTuple{D,<:CuDeviceVector{Tf}},c::T,dt::T,
                               fx,mass::T) where {D,T,Tf}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(v[1]) && return nothing
    @inbounds begin
        ci=kick_coef(fx,c,dt,mass,i)
        _put!(v,i,map((a,b)->muladd(ci,T(b),a),_get(v,i),_get(f,i)))
    end
    return nothing
end
_generic_nve(run)=any(generic_integration,run.features)
_generic_kick(run)=any(generic_kick,run.features)
_generic_pairs(run)=any(generic_pairs,run.features)
_host_forces(run)=any(host_forces,run.features)
_host_feature(run)=run.features[findfirst(host_forces,run.features)]
# The list feeds the pair forces; with host forces only features that read it keep it.
_list_needed(run)=!_host_forces(run) || any(needs_neighbors,run.features)
_kick_drift_kernel(::Val{3},::Val{true})=SC._nve_kick_drift3_kernel!
_kick_drift_kernel(::Val{3},::Val{false})=_kick_drift3_mixed_kernel!
_kick_drift_kernel(::Val{2},::Val{true})=_kick_drift2_kernel!
_kick_drift_kernel(::Val{2},::Val{false})=_kick_drift2_kernel!
_kick_drift_kernel(v::Val)=_kick_drift_kernel(v,Val(true))
_kick_kernel(::Val{3},::Val{true})=SC._nve_kick3_kernel!
_kick_kernel(::Val{3},::Val{false})=_kick3_mixed_kernel!
_kick_kernel(::Val{2},::Val{true})=SC._nve_kick2_kernel!
_kick_kernel(::Val{2},::Val{false})=_kick2_mixed_kernel!
_kick_kernel(v::Val)=_kick_kernel(v,Val(true))

# `always`: sort at this rebuild whatever the interval (the host-scheduled sort step)
function enqueue_rebuild!(run::Run{T,G,L,D};reorder::Bool=true,always::Bool=false) where {T,G,L,D}
    ws=run.neighbors; nb=ws.list
    NL._device_bin!(ws,run.r)
    reorder && enqueue_ordering!(run,run.ordering;always,live_only=true)   # evaluations outside step! never sort
    refs=_refs(nb,Val(D))
    if run.build_lanes==1
        NL._device_finish_rebuild!(ws,run.r,refs)
    else
        finish_rebuild_cooperative!(ws,run.r,refs,Val(run.build_lanes))
    end
    enqueue_packing!(run)
    features_after_rebuild!(run)   # e.g. collision contact flags for the new rows
    return nothing
end

function _enqueue_after_force_ordered!(run;energy::Bool)
    ext=_ext_feature(run)
    if ext!==nothing && ext.capturable && ext.mode===:replace
        # Run :replace external potential before user restraints (e.g. FreezeFeature spring)
        # so overwriting run.f/run.energy inside enqueue_external_forces! never clobbers restraints.
        after_force!(run,ext;energy)
        for f in run.features
            f===ext && continue
            after_force!(run,f;energy)
        end
        return nothing
    end
    features_after_force!(run;energy)
    return nothing
end

"""Pair forces, then the after-force features in registry order (bonds, typed
bonded terms, freeze tether, external potentials), as on the staged path."""
function enqueue_force!(run::Run;energy::Bool=false)
    _host_forces(run) && error("Forces of this run come from the host between graph segments (capture_split_steps)")
    if run.cluster!==nothing   # eager cluster pairs + mesh (inside steps: cluster_step_graph)
        cluster_forces!(run,run.cluster;energy)
        features_after_force!(run;energy)
        return nothing
    end
    _enqueue_pair_force!(run;energy)
    run.mesh===nothing || enqueue_ell_mesh!(run;energy)
    _enqueue_after_force_ordered!(run;energy)
    return nothing
end

"""Long-range mesh of an ELL charged run after its pair forces (the pair kernel overwrites
the force slot; the gather adds to it). The storage order is spatially sorted, so the mesh
traverses it directly."""
function enqueue_ell_mesh!(run;energy::Bool=false)
    m=run.mesh; geom=run.neighbors.geom
    ES.mesh_transform!(m.solver,run.r...,m.q,energy,m.order;geom)
    ES.mesh_gather!(m.solver,run.r...,m.q,run.f...,run.energy,m.Vglobal,energy,m.order;geom)
    return nothing
end

function _zero_pairs_kernel!(f::NTuple{D},energy,virial,::Val{E}) where {D,E}
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>length(f[1]) && return nothing
    @inbounds begin
        ntuple(d->(f[d][i]=zero(eltype(f[d]))),Val(D))
        if E
            energy[i]=zero(eltype(energy))
            for c in 1:size(virial,2); virial[i,c]=zero(eltype(virial)); end
        end
    end
    return nothing
end

function _enqueue_pair_force!(run::Run{T,G,L,D};energy::Bool=false) where {T,G,L,D}
    if run.model isa NoPairs   # bonded-only systems: the after-force features add every force
        ext=_ext_feature(run)
        if !energy && run.mesh===nothing && ext!==nothing && ext.capturable && ext.mode===:replace
            return nothing   # capturable :replace external potential overwrites run.f directly
        end
        N=length(run.r[1])
        @cuda threads=256 blocks=cld(N,256) NL._device_if_valid!(run.neighbors.state,_zero_pairs_kernel!,
            run.f,run.energy,run.virial,Val(energy))
        return nothing
    end
    if D!=3 || G!=1 || L!==:ell || !(run.model isa UniformLJ) || _generic_pairs(run) || run.barostat!==nothing
        return enqueue_cooperative_force!(run,run.traversal,Val(energy))
    end
    ws=run.neighbors; nb=ws.list; box=ws.box; half=map(x->T(0.5)*x,box)
    Tf=eltype(run.f[1])
    N=length(run.r[1]); threads=N<50000 ? 64 : N<200000 ? 128 : 256
    if energy
        @cuda threads=threads blocks=cld(N,threads) NL._device_if_valid!(ws.state,
            NB._lj3_ell_kernel_virial!,run.r...,run.f...,run.energy,run.virial,
            nb.neighbors_index,nb.neighbors_flat,nb.counts,nb.cap,box...,half...,
            Tf(run.epsilon),Tf(run.sigma),run.model.rc2,run.model.eshift)
    else
        @cuda threads=threads blocks=cld(N,threads) NL._device_if_valid!(ws.state,
            NB._lj3_ell_noE_kernel!,run.r...,run.f...,nb.neighbors_index,
            nb.neighbors_flat,nb.counts,nb.cap,box...,half...,Tf(run.epsilon),Tf(run.sigma),run.model.rc2)
    end
    return nothing
end

function traversal_status(run::Run{T,G,L}) where {T,G,L}
    status=NL.device_neighbor_status(run.neighbors)
    packs=only(Array(run.traversal.packs))
    (L===:tiled ? packs==status.builds : packs==0) || error("Packing/build count mismatch")
    return (;lanes=G,layout=String(L),packs,packed_entries=run.traversal.packed===nothing ? 0 : length(run.traversal.packed))
end

function enqueue_drift!(run::Run{T,G,L,D};csvr::Bool=true,pack_posq::Bool=false,
                        opts::StepCaptureOpts=DEFAULT_CAPTURE_OPTS) where {T,G,L,D}
    opts.cc_skip_drift && return nothing
    ws=run.neighbors; N=length(run.r[1]); c=(run.dt/T(2))/run.mass
    th=run.thermostat
    if rw_fast_path(run)
        cc=_cc_feature(run)
        if cc!==nothing && th isa LangevinData && th.scheme==LANGEVIN_BAOAB
            enqueue_rw_drift!(run;bath=csvr,solute=false,pack_posq)
            enqueue_cc_baoab_drift!(run,cc;pack_posq)
        elseif cc!==nothing && (th===nothing || th isa CSVRData) && _cc_vv_fast_ok(run,cc)
            enqueue_rw_drift!(run;bath=false,solute=false,pack_posq)
            enqueue_cc_vv_step!(run,cc;do_b2=false,pack_posq)
            th isa CSVRData && csvr && enqueue_rw_bath!(run)
        else
            enqueue_rw_drift!(run;bath=csvr,pack_posq)   # fused rigid-water (+ optional solute) drift
            cc!==nothing && after_position!(run,cc)
        end
        return nothing
    end
    th isa NHCData && _nhc_stage!(run,th) # NHC pre-stage (dt/2) before kick1
    if th isa BrownianData
        th.midpoint ? enqueue_bd_midpoint!(run,th) : enqueue_bd_step!(run,th)
        # Heun midpoint: features see the midpoint move (hold: positions only, as staged)
        features_after_position!(run;midpoint=th.midpoint)
        return nothing
    elseif _nve_drift(th) && _generic_nve(run)
        @cuda threads=256 blocks=cld(N,256) NL._device_if_valid!(ws.state,
            _kick_drift_unwrap_kernel!,run.r,run.v,run.f,c,run.dt,ws.geom,run.fx,run.mass)
    elseif _nve_drift(th)
        @cuda threads=256 blocks=cld(N,256) NL._device_if_valid!(ws.state,
            _kick_drift_kernel(Val(D),Val(T===force_eltype(run))),run.r...,run.v...,run.f...,c,run.dt,ws.geom)
    elseif _dry_cluster_baoab_ok(run) && _cc_feature(run)!==nothing
        enqueue_cc_baoab_drift!(run,_cc_feature(run);pack_posq)
        return nothing
    elseif _constrained_baoa(run,th)
        enqueue_constrained_baoa_drift!(run,th)
    else
        @cuda threads=256 blocks=cld(N,256) NL._device_if_valid!(ws.state,_drift_kernel(th),_drift_args(run,th)...)
    end
    features_after_position!(run) # e.g. frozen particles back to their anchors
    th isa CSVRData && csvr && enqueue_csvr_half!(run,th)   # CSVR on the half-step velocities
    return nothing
end

# `advance`: the kick's last kernel also advances the device step counter where
# it can; returns whether it did (otherwise the caller launches the advance kernel).
function enqueue_kick!(run::Run{T,G,L,D};advance::Bool=false,report::Bool=true,
                       opts::StepCaptureOpts=DEFAULT_CAPTURE_OPTS) where {T,G,L,D}
    opts.cc_skip_kick && return true
    ws=run.neighbors; N=length(run.r[1]); c=(run.dt/T(2))/run.mass
    th=run.thermostat
    w=advance ? NL._device_if_valid_advance! : NL._device_if_valid!
    if rw_fast_path(run)
        cc=_cc_feature(run)
        if cc!==nothing && th isa CSVRData
            enqueue_rw_kick!(run;advance=false,solute=false,report,emit_report=false)
            return enqueue_cc_csvr_kick!(run,cc;advance,report)
        end
        return enqueue_rw_kick!(run;advance,write_ekin=opts.write_ekin,report)    # fused rigid-water kick
    end
    if th===nothing && _generic_kick(run)
        @cuda threads=256 blocks=cld(N,256) w(ws.state,_kick_generic_kernel!,run.v,run.f,c,run.dt,run.fx,run.mass)
        return advance
    elseif th===nothing
        @cuda threads=256 blocks=cld(N,256) w(ws.state,_kick_kernel(Val(D),Val(T===force_eltype(run))),run.v...,run.f...,c)
        return advance
    elseif th isa CSVRData
        return _csvr_kick!(run,th;advance,report)
    elseif th isa NHCData
        _nhc_kick!(run,th)
    elseif th isa BrownianData
        # overdamped: no velocity update after the force
    elseif _constrained_baoa(run,th)
        enqueue_constrained_b2_kick!(run,th)
    else
        @cuda threads=256 blocks=cld(N,256) NL._device_if_valid!(ws.state,_b2_kernel(th),_kick_args(run,th)...)
    end
    return false
end

_nve_drift(th)=th===nothing || th isa Union{CSVRData,NHCData}

function compile_integration!(run::Run{T,G,L,D}) where {T,G,L,D}
    ws=run.neighbors; c=(run.dt/T(2))/run.mass; th=run.thermostat
    run.mass>0 || th isa BrownianData || throw(ArgumentError("Inertial integrators require mass > 0"))
    _nve_drift(th) && _generic_nve(run) && (@cuda launch=false NL._device_if_valid!(ws.state,
        _kick_drift_unwrap_kernel!,run.r,run.v,run.f,c,run.dt,ws.geom,run.fx,run.mass))
    th===nothing && _generic_kick(run) && (@cuda launch=false NL._device_if_valid!(ws.state,
        _kick_generic_kernel!,run.v,run.f,c,run.dt,run.fx,run.mass))
    features_after_position!(run;launch=false); features_after_position!(run;midpoint=true,launch=false)
    features_after_force!(run;energy=true,launch=false); features_after_force!(run;energy=false,launch=false)
    features_after_kick!(run;energy=true,launch=false); features_after_kick!(run;energy=false,launch=false)
    features_after_rebuild!(run;launch=false); features_position_sample!(run;launch=false)
    @cuda launch=false NL._mark_section_kernel!(ws.state,Int64(1))   # section markers (capacity recovery)
    run.cluster!==nothing && (@cuda launch=false _cluster_error_kernel!(ws.state,run.cluster.eng.list.counts,Int64(0)))
    if th isa LangevinData && _split_baoa(run,th)
        @cuda launch=false NL._device_if_valid!(ws.state,_ba_kernel!,_ba_args(run,th)...)
        @cuda launch=false NL._device_if_valid!(ws.state,_oa_kernel!,_oa_args(run,th)...)
    end
    if th===nothing
        @cuda launch=false NL._device_if_valid!(ws.state,
            _kick_drift_kernel(Val(D),Val(T===force_eltype(run))),run.r...,run.v...,run.f...,c,run.dt,ws.geom)
        @cuda launch=false NL._device_if_valid!(ws.state,_kick_kernel(Val(D),Val(T===force_eltype(run))),run.v...,run.f...,c)
    elseif th isa BrownianData
        enqueue_bd_step!(run,th;launch=false)
        th.midpoint && enqueue_bd_midpoint!(run,th;launch=false)
    elseif th isa Union{CSVRData,NHCData}
        @cuda launch=false NL._device_if_valid!(ws.state,
            _kick_drift_kernel(Val(D),Val(T===force_eltype(run))),run.r...,run.v...,run.f...,c,run.dt,ws.geom)
        th isa CSVRData ? _csvr_kick!(run,th;launch=false) : _nhc_kick!(run,th;launch=false)
        th isa CSVRData && enqueue_csvr_half!(run,th;launch=false)
    else
        @cuda launch=false NL._device_if_valid!(ws.state,_drift_kernel(th),_drift_args(run,th)...)
        @cuda launch=false NL._device_if_valid!(ws.state,_b2_kernel(th),_kick_args(run,th)...)
        if _constrained_baoa(run,th)
            enqueue_constrained_baoa_drift!(run,th;launch=false)
            enqueue_constrained_b2_kick!(run,th;launch=false)
        end
    end
    if rw_fast_path(run)
        fp=_can_fuse_posq(run,run.cluster)
        cc=_cc_feature(run)
        enqueue_rw_drift!(run;launch=false)
        if cc===nothing && fp
            enqueue_rw_drift!(run;launch=false,pack_posq=true)
        end
        enqueue_rw_kick!(run;launch=false,write_ekin=true)
        enqueue_rw_kick!(run;launch=false,write_ekin=false)
        enqueue_rw_kick!(run;launch=false,advance=true,write_ekin=false)
        if th isa CSVRData
            enqueue_rw_kick!(run;launch=false,report=false)
            enqueue_rw_kick!(run;launch=false,advance=true,report=false)
        end
        if cc!==nothing
            enqueue_rw_drift!(run;launch=false,solute=false)
            fp && enqueue_rw_drift!(run;launch=false,solute=false,pack_posq=true)
            enqueue_rw_solute_drift!(run;launch=false)
            enqueue_rw_kick!(run;launch=false,advance=true,solute=false,write_ekin=false)
            enqueue_rw_solute_kick!(run;launch=false,write_ekin=false)
            if th isa LangevinData && th.scheme==LANGEVIN_BAOAB
                enqueue_cc_baoab_drift!(run,cc;launch=false)
                fp && enqueue_cc_baoab_drift!(run,cc;launch=false,pack_posq=true)
            elseif (th===nothing || th isa CSVRData) && _cc_vv_fast_ok(run,cc)
                enqueue_rw_drift!(run;launch=false,bath=false,solute=false)
                fp && enqueue_rw_drift!(run;launch=false,bath=false,solute=false,pack_posq=true)
                enqueue_cc_vv_step!(run,cc;do_b2=false,launch=false)
                fp && enqueue_cc_vv_step!(run,cc;do_b2=false,launch=false,pack_posq=true)
                if th isa CSVRData
                    for rep in (false,true)
                        enqueue_rw_kick!(run;launch=false,advance=false,solute=false,report=rep,emit_report=false)
                        enqueue_cc_csvr_kick!(run,cc;launch=false,advance=false,report=rep,emit_report=false)
                        enqueue_cc_csvr_kick!(run,cc;launch=false,advance=false,report=rep)
                        enqueue_cc_csvr_kick!(run,cc;launch=false,advance=true,report=rep)
                    end
                    @cuda launch=false NL._device_if_valid_advance!(ws.state,_csvr_report_kernel!,th.kfull,th.nfull,th.kinetic)
                end
            end
        end
        run.thermostat isa CSVRData && enqueue_rw_bath!(run;launch=false)
    elseif _dry_cluster_baoab_ok(run) && _cc_feature(run)!==nothing
        enqueue_cc_baoab_drift!(run,_cc_feature(run);launch=false)
        _can_fuse_posq(run,run.cluster) && enqueue_cc_baoab_drift!(run,_cc_feature(run);launch=false,pack_posq=true)
    end
    return nothing
end

function enqueue_finish!(run::Run{T,G,L,D};energy::Bool=false) where {T,G,L,D}
    features_position_sample!(run) # position sample with a list valid at these coordinates
    enqueue_force!(run;energy)
    _finish_after_force!(run;energy)
    return nothing
end

function _finish_after_force!(run;energy::Bool=false)
    ws=run.neighbors
    energy && run.barostat!==nothing && enqueue_virial_sample!(run,_baro_ctx(run))   # device pressure control
    enqueue_kick!(run)
    features_after_kick!(run;energy)
    NL.advance_device_neighbor_step!(ws)
    energy && enqueue_observables!(run)
    energy && run.sample_hook!==nothing && run.sample_hook()
    return nothing
end

function enqueue_step!(run::Run;energy::Bool=false)
    if run.fusion!==nothing
        enqueue_csvr_draws_now!(run)
        enqueue_fused_prefix!(run,UInt64(0),Val(false))
        enqueue_rebuild!(run)
        return fused_suffix!(run;energy)
    end
    mp=_ell_mesh_parallel(run)
    enqueue_drift!(run;csvr=!mp)
    decide_policy!(run.neighbors,run.r,Val(run.rebuild_policy))
    enqueue_rebuild!(run)
    mp && run.thermostat isa CSVRData && enqueue_csvr_half!(run,run.thermostat)
    enqueue_finish!(run;energy)
    return nothing
end

"""Replay a batch; synchronize/error-check once at its boundary."""
function run_steps!(run::Run,graph,n::Integer)
    n>=0 || throw(ArgumentError("Step count must be nonnegative"))
    for _ in 1:n
        CUDA.launch(graph)
    end
    return NL.device_neighbor_status(run.neighbors)
end
