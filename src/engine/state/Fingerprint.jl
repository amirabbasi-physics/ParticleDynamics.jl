# Included in ParticleDynamics.DeviceEngine. State fingerprinting (`_fingerprint`,
# `_spec_signature`, `_feature_signature`) and device thermostat builders (`_thermostat`).

_particle_arrays(st)=(st.rx,st.ry,st.rz,st.vx,st.vy,st.vz,st.fx,st.fy,st.fz,st.f0x,st.f0y,st.f0z,
    st.Epot,st.dq,st.dU,st.Ekin,st.virial,st.Epot_accum,st.Ekin_accum,st.virial_accum,
    st.virial_nonbonded,st.virial_bonded,st.virial_tensor,st.virial_tensor_accum,st.typeid,st.tag)

# Anything a captured graph depends on: buffer addresses and physical/graph
# parameters, and the integrator (its kind and, for Langevin, its arrays).
_param_ver(spec)=isdefined(SC,:_param_version) ? SC._param_version(spec) : UInt64(0)
_spec_signature(spec::SC.NVESpec)=(:nve,)
# Keyed on the parameter arrays, not the spec object: `step!(st, ::BAOABParams, dt)`
# wraps the same parameters in a new spec on every call.
_spec_signature(spec::LangevinSpec)=(typeof(spec).name.name,pointer(spec.params.gamma),
    pointer(spec.params.noise_scale),spec.params.mass,spec.params.dt,
    spec.params isa SC.BAOABParams ? spec.params.track_thermo : true,_param_ver(spec))
function _spec_signature(spec::SC.CSVRSpec)
    ws=spec.workspace; p=spec.params
    return (:csvr,map(pointer,(ws.particle_bath_id,ws.target_temperature,ws.tau,ws.kinetic_total_per_bath,
        ws.cumulative_energy_exchange_per_bath,ws.cumulative_energy_exchange_f64,ws.last_velocity_scale_per_bath,ws.dof_per_bath)),
        Tuple(p.target_temperature),Tuple(p.tau),p.mass,p.interval,_param_ver(spec))
end
function _spec_signature(spec::SC.NHCSpec)
    ws=spec.workspace; p=spec.params
    return (:nhc,map(pointer,(ws.xi,ws.eta,ws.chain_force,ws.chain_masses,ws.target_temperature,ws.particle_bath_id,
        ws.dof_per_bath,ws.kinetic_total_per_bath,ws.kinetic_stage_start_per_bath,ws.cumulative_energy_exchange_per_bath,
        ws.thermostat_kinetic_per_bath,ws.thermostat_potential_per_bath,ws.last_velocity_scale_per_bath)),
        Tuple(p.target_temperature),Tuple(p.tau),p.substeps,p.chain_length,Tuple(p.chain_masses),p.propagator,p.mass,_param_ver(spec))
end
_spec_signature(spec::BrownianFamily)=(typeof(spec).name.name,pointer(spec.params.gamma),
    pointer(spec.params.noise_scale),spec.params.dt,_param_ver(spec))
_spec_signature(spec)=(:unsupported,objectid(spec))
@inline function _es_solver_sig(s)
    s===nothing && return nothing
    cf=hasfield(typeof(s),:compact_fft) ? getfield(s,:compact_fft) : true
    sm=hasfield(typeof(s),:smem_mesh) ? getfield(s,:smem_mesh) : true
    dw=hasfield(typeof(s),:dynamic_weights) ? getfield(s,:dynamic_weights) : false
    lr=(hasfield(typeof(s),:spec) && hasfield(typeof(s.spec),:lb_rank)) ? getfield(s.spec,:lb_rank) : 1
    lat=_solver_lattice(s)
    return (cf,sm,dw,lr,lat)
end
_fingerprint(st,dt,spec)=(_spec_signature(spec),feature_signatures(st,spec),_fingerprint(st,dt))
_fingerprint(st,dt)=(map(a->a===nothing ? nothing : pointer(a),_particle_arrays(st)),
    map(a->a===nothing ? nothing : pointer(a),(st.sigma_particle,st.sigma_pair,st.epsilon_pair,st.rcut_pair)),
    (length(st.rx),_box(st),st.triclinic_box,st.pair_lj,st.nb_kind,st.softrep,st.rcut_factor,st.vdw_modifier,st.vdw_switch_distance,
     st.force_accumulation,st.mass,dt,st.reorder_interval,DEFAULT_ENGINE_CONFIG[],
     _es_solver_sig(st.electrostatics),_es_solver_sig(st.dispersion),
     st.rigid_water===nothing ? nothing : _rw_settle_mode(eltype(st.rx),st.rigid_water.workspace),
     st.constraint_clusters===nothing ? nothing : _cc_mode(eltype(st.rx),st.constraint_clusters.workspace)),
    _feature_signature(st))

@inline _array_sig_item(a) = a isa CuArray ? pointer(a) : (a isa AbstractArray ? objectid(a) : a)
function _pair_potential_sig(st)
    p = st.pair_potential
    p === nothing && return nothing
    if p isa ClusterPairs.AbstractClusterPairFunctor
        return (ClusterPairs.cluster_pair_fingerprint(p, st),
                Float64(ClusterPairs.cluster_pair_cutoff(p, st)),
                typeof(p))
    end
    data = SC.pair_data(p, st)
    sarr = SC.sorted_particle_arrays(p, st)
    return (SC.pair_fingerprint(p), Float64(SC.pair_cutoff(p)),
            map(_array_sig_item, data), map(_array_sig_item, sarr))
end

# Everything `engine_supported` inspects besides coefficients: attaching any of
# these changes the fingerprint and forces a fresh support check.
_aux_dofs_sig(st) = (au = SC.auxiliary_dofs(st); isempty(au) ? nothing : Tuple(objectid(a) for a in au))

_feature_signature(st)=((st.rz===nothing,st.nonbonded_backend,typeof(st.nbh),st.mass_particle===nothing,
    st.bonds===nothing,st.bonding===nothing,st.bonded===nothing,st.charge===nothing,st.electrostatics===nothing,
    st.dispersion===nothing,st.external_potential===nothing,st.pair_potential===nothing,st.freeze_mask===nothing),
    (st.coll_enabled,st.rigid_water===nothing,st.constraint_clusters===nothing,st.rx_unwrap===nothing,st.cluster===nothing,
     st.cluster===nothing ? nothing : objectid(st.cluster),
     st.electrostatics===nothing ? nothing : (objectid(st.electrostatics),st.electrostatics.qtotal),
     st.dispersion===nothing ? nothing : objectid(st.dispersion),
     st.pressure_control===nothing ? nothing : objectid(st.pressure_control),
     _pair_potential_sig(st),
     _aux_dofs_sig(st),
     objectid(st.lj_exceptions),length(st.lj_exceptions),
     hasproperty(st.nbh,:skin) ? st.nbh.skin : nothing))

_evaluation_fingerprint(st,dt)=(:evaluation,feature_signatures(st,SC.nve(st)),_fingerprint(st,dt)...)
"""The fingerprint the engine was captured with, recomputed for the current state."""
_engine_fingerprint(st,e)=e.spec===nothing ? _evaluation_fingerprint(st,e.run.dt) : _fingerprint(st,e.run.dt,e.spec)

_thermostat(st,spec::SC.NVESpec)=nothing
function _thermostat(st,spec::SC.CSVRSpec)
    SC.ensure_integrator_workspace!(spec,st) # sizes/copies the per-bath arrays, as each staged step does
    ws=spec.workspace; B=length(spec.params.target_temperature)
    all_bath1=B==1 && all(==(Int32(1)),Array(ws.particle_bath_id))
    return CSVRData(ws.particle_bath_id,ws.target_temperature,ws.tau,ws.kinetic_total_per_bath,
        ws.cumulative_energy_exchange_per_bath,ws.cumulative_energy_exchange_f64,ws.last_velocity_scale_per_bath,ws.dof_per_bath,st.Ekin,
        CUDA.zeros(Float64,B),CUDA.zeros(Int32,B),rand(UInt64),CuArray(_constraint_dof_per_bath(st,ws.particle_bath_id,B)),
        CUDA.zeros(Float64,B),CUDA.zeros(Int32,B),Int32(spec.params.interval),all_bath1)
end

# 3 constraints per rigid water, counted in the bath of its atoms (a water split across
# baths is rejected because each constrained molecule must belong to one bath).
function _constraint_dof_per_bath(st,bath_id,B)
    c=zeros(Float64,B)
    (st.rigid_water===nothing && st.constraint_clusters===nothing && !SC._com_removal_active(st)) && return c
    ids=Array(bath_id)
    if st.rigid_water!==nothing
        for (o,h1,h2) in Array(st.rigid_water.workspace.atoms)
            b=ids[o]
            ids[h1]==b && ids[h2]==b || throw(ArgumentError("A rigid water's atoms must share one thermostat bath"))
            1<=b<=B && (c[b]+=3)
        end
    end
    if st.constraint_clusters!==nothing
        ws=st.constraint_clusters.workspace
        for sc in CC.star_cluster_members(ws)
            b=ids[sc.c]
            for m in 1:Int(sc.k)
                ids[sc.h[m]]==b || throw(ArgumentError("A constraint cluster's atoms must share one thermostat bath"))
            end
            1<=b<=B && (c[b]+=Int(sc.k))
        end
        for gc in CC.general_cluster_members(ws)
            b=ids[gc.atoms[1]]
            for a in gc.atoms
                ids[a]==b || throw(ArgumentError("A constraint cluster's atoms must share one thermostat bath"))
            end
            1<=b<=B && (c[b]+=length(gc.e1))
        end
    end
    SC._add_com_dof_per_bath!(c,st,ids,B)
    return c
end
function _nhc_cdof_arg(st,bath_id,B)
    hasfield(NHCData,:cdof) || return nothing
    (st.rigid_water===nothing && st.constraint_clusters===nothing && !SC._com_removal_active(st)) && return nothing
    cd=_constraint_dof_per_bath(st,bath_id,B)
    ft=fieldtype(NHCData,:cdof)
    et=if ft isa Union
        nn=Base.typesplit(ft,Nothing)
        nn<:AbstractArray ? eltype(nn) : Float64
    elseif ft<:AbstractArray
        eltype(ft)
    else
        Float64
    end
    return CuArray(et<:Integer ? et.(round.(Int,cd)) : et.(cd))
end
function _thermostat(st,spec::SC.NHCSpec)
    SC.ensure_integrator_workspace!(spec,st)
    SC._nhc_update_dof_per_bath!(spec,st)        # dof for the first pre-stage
    SC._ensure_nhc_kinetic_initialized!(spec,st) # K for the first pre-stage (host flag, once)
    B=length(spec.params.target_temperature)
    kacc=CUDA.zeros(Float64,B); nacc=CUDA.zeros(Int32,B)
    if hasfield(NHCData,:cdof)
        cdof=_nhc_cdof_arg(st,spec.workspace.particle_bath_id,B)
        if applicable(NHCData,spec,st.Ekin,kacc,nacc,cdof)
            return NHCData(spec,st.Ekin,kacc,nacc,cdof)
        end
        return NHCData(spec,st.Ekin,kacc,nacc;cdof=cdof)
    end
    return NHCData(spec,st.Ekin,kacc,nacc)
end
_thermostat(st,spec::BrownianFamily)=BrownianData(spec isa SC.BrownianSpec,spec.params.gamma,
    spec.params.noise_scale,st.dq,st.dU,st.tag,rand(UInt64))
_scheme(::Union{SC.BAOABSpec,SC.GSMSpec})=LANGEVIN_BAOAB
_scheme(::SC.BAOASpec)=LANGEVIN_BAOA
_scheme(::SC.VVSpec)=LANGEVIN_GJF
_thermostat(st,spec,dt)=_thermostat(st,spec)
function _thermostat(st::SC.SimulationState{T},spec::LangevinSpec,dt::T) where {T}
    sch=_scheme(spec)
    N=length(st.rx)
    if sch==LANGEVIN_GJF
        c64=CuVector{Float64}(undef,0); rr64=CuVector{Float64}(undef,0)
        cT=CuVector{T}(undef,0); rrT=CuVector{T}(undef,0)
        wc=WaterBaoabConsts()
    else
        dt64=Float64(dt)
        g_h=Array(spec.params.gamma); s_h=Array(spec.params.noise_scale)
        im_h=st.inv_mass_particle===nothing ? fill(inv(T(st.mass)),N) : Array(st.inv_mass_particle)
        c64_h=Vector{Float64}(undef,N); rr64_h=Vector{Float64}(undef,N)
        @inbounds for i in 1:N
            g64=Float64(g_h[i]); im64=Float64(im_h[i])
            gdt=g64*dt64
            ci=exp(-gdt*im64)
            rri=(gdt>0.0 && im64>0.0) ? sqrt(max(1.0-ci*ci,0.0)*im64/(2.0*gdt)) : 0.0
            c64_h[i]=ci; rr64_h[i]=rri
        end
        wc=WaterBaoabConsts()
        if st.rigid_water!==nothing
            wat=Array(st.rigid_water.workspace.atoms)
            if !isempty(wat)
                o0,h10,h20=wat[1]
                gO=Float64(g_h[o0]); sO=Float64(s_h[o0]); cO=c64_h[o0]; rrO=rr64_h[o0]
                gH=Float64(g_h[h10]); sH=Float64(s_h[h10]); cH=c64_h[h10]; rrH=rr64_h[h10]
                unif=(Float64(g_h[h20])==gH && Float64(s_h[h20])==sH && c64_h[h20]==cH && rr64_h[h20]==rrH)
                if unif
                    @inbounds for (o,h1,h2) in wat
                        if Float64(g_h[o])!=gO || Float64(s_h[o])!=sO || c64_h[o]!=cO || rr64_h[o]!=rrO ||
                           Float64(g_h[h1])!=gH || Float64(s_h[h1])!=sH || c64_h[h1]!=cH || rr64_h[h1]!=rrH ||
                           Float64(g_h[h2])!=gH || Float64(s_h[h2])!=sH || c64_h[h2]!=cH || rr64_h[h2]!=rrH
                            unif=false; break
                        end
                    end
                end
                unif && (wc=WaterBaoabConsts(true,gO,sO,cO,rrO,gH,sH,cH,rrH))
            end
        end
        c64=CuArray(c64_h); rr64=CuArray(rr64_h)
        cT=T===Float64 ? c64 : CuArray(T.(c64_h))
        rrT=T===Float64 ? rr64 : CuArray(T.(rr64_h))
    end
    track = spec.params isa SC.BAOABParams ? spec.params.track_thermo : true
    v1_buf = if sch != LANGEVIN_GJF && (st.rigid_water !== nothing || st.constraint_clusters !== nothing)
        st.rz === nothing ? (similar(st.vx), similar(st.vy)) : (similar(st.vx), similar(st.vy), similar(st.vz))
    else
        nothing
    end
    return LangevinData(sch,spec isa SC.VVSpec ? _old_forces(st) : nothing,
        spec.params.gamma,spec.params.noise_scale,st.dq,st.dU,st.Ekin,
        st.tag,rand(UInt64),c64,rr64,cT,rrT,wc,track,v1_buf) # seed from the host RNG: `Random.seed!` makes runs reproducible
end
