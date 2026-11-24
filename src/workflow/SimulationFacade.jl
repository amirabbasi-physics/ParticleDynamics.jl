"""
    Simulation(system; groups=Groups(), integrator=nothing, observables=Observable[],
               writers=Writer[], device=nothing, precision=Float64, seed=nothing,
               spatial_reorder=nothing, reorder_interval=nothing, metadata=Dict())

Assemble a particle system, groups, integrator, observables and writers into a
simulation. Call [`run!`](@ref) to prepare it and run one or more stages.

Set `spatial_reorder=true` (or `:auto`) to opt into ELL spatial particle
reordering (every `reorder_interval` steps, default 500) when the configuration
does not require fixed storage order (`:cluster`, `ExternalPotentialForce`,
barostats, constraints, or `FreezeGroup`).
"""
@kwdef mutable struct Simulation
    system::ParticleSystem
    groups::Groups = Groups()
    integrator = nothing
    observables::Vector{Observable} = Observable[]
    writers::Vector{Writer} = Writer[]
    device = nothing
    precision = Float64
    seed = nothing
    state::Union{Nothing,SimulationState} = nothing
    lowlevel_integrator = nothing
    prepared::Bool = false
    metadata::Dict{Symbol,Any} = Dict{Symbol,Any}()
    spatial_reorder::Union{Nothing,Bool,Symbol} = nothing
    reorder_interval::Union{Nothing,Int} = nothing
end

function Simulation(system::ParticleSystem,
                    groups::Groups,
                    integrator,
                    observables::Vector{Observable},
                    writers::Vector{Writer},
                    device,
                    precision,
                    seed,
                    state::Union{Nothing,SimulationState},
                    lowlevel_integrator,
                    prepared::Bool,
                    metadata::Dict{Symbol,Any})
    return Simulation(system, groups, integrator, observables, writers,
                      device, precision, seed, state, lowlevel_integrator,
                      prepared, metadata, nothing, nothing)
end

function Simulation(system::ParticleSystem;
                    groups::Groups=Groups(),
                    integrator=nothing,
                    observables=Observable[],
                    writers=Writer[],
                    device=nothing,
                    precision=Float64,
                    seed=nothing,
                    state::Union{Nothing,SimulationState}=nothing,
                    lowlevel_integrator=nothing,
                    prepared::Bool=false,
                    metadata::Dict{Symbol,Any}=Dict{Symbol,Any}(),
                    spatial_reorder::Union{Nothing,Bool,Symbol}=nothing,
                    reorder_interval::Union{Nothing,Integer}=nothing)
    (spatial_reorder === nothing || spatial_reorder isa Bool || spatial_reorder === :auto) ||
        throw(ArgumentError("Simulation spatial_reorder must be nothing, Bool, or :auto; got $(repr(spatial_reorder))."))
    reord_iv = if reorder_interval === nothing
        nothing
    else
        iv = Int(reorder_interval)
        iv > 0 || throw(ArgumentError("Simulation reorder_interval must be positive; got $(iv)."))
        iv
    end
    observables_norm = observables isa Observable ? Observable[observables] : Observable[collect(observables)...]
    writers_norm = writers isa Writer ? Writer[writers] : Writer[collect(writers)...]
    return Simulation(system,
                      groups,
                      integrator,
                      observables_norm,
                      writers_norm,
                      device,
                      precision,
                      seed,
                      state,
                      lowlevel_integrator,
                      prepared,
                      metadata,
                      spatial_reorder,
                      reord_iv)
end

# ------------------------------------------------------------------
# Spatial reordering policy & workflow constraint/freeze attachment
# ------------------------------------------------------------------

function _resolve_spatial_reorder(sim, compiled_forces)
    is_cluster = compiled_forces !== nothing &&
                 get(compiled_forces.build_kwargs, :nonbonded_backend, :ell) === :cluster
    has_ext = compiled_forces !== nothing && haskey(compiled_forces.metadata, :external_potential)
    has_baro = sim.integrator !== nothing && sim.integrator.barostat !== nothing
    has_constr = sim.integrator !== nothing && hasproperty(sim.integrator, :constraints) &&
                 !isempty(sim.integrator.constraints)
    uses_nl = compiled_forces !== nothing &&
              get(compiled_forces.build_kwargs, :use_neighborlist, false) === true
    fixed_reason = is_cluster ? ":cluster backend" :
                   has_ext ? "ExternalPotentialForce" :
                   has_baro ? "barostat" :
                   has_constr ? "constraints/FreezeGroup" : nothing

    sim_sr = sim.spatial_reorder
    cl_sr = compiled_forces === nothing ? nothing : get(compiled_forces.build_kwargs, :spatial_reorder, nothing)
    if sim_sr !== nothing && cl_sr !== nothing && sim_sr != cl_sr
        throw(ArgumentError("Conflicting spatial_reorder settings on Simulation ($(repr(sim_sr))) and CellList ($(repr(cl_sr)))."))
    end
    pref = sim_sr !== nothing ? sim_sr : cl_sr
    if pref === true
        fixed_reason === nothing ||
            throw(ArgumentError("spatial_reorder=true is not supported with $(fixed_reason) (fixed storage order is required)."))
        return true
    elseif pref === :auto
        return fixed_reason === nothing && uses_nl
    else
        return false
    end
end

function _resolve_reorder_interval(sim, compiled_forces)
    sim.reorder_interval !== nothing && return sim.reorder_interval
    compiled_forces === nothing && return nothing
    return get(compiled_forces.build_kwargs, :reorder_interval, nothing)
end

function _system_masses_host(system::ParticleSystem)
    N = length(system)
    masses = system.masses
    masses === nothing && return nothing
    if masses isa Real
        return fill(Float64(masses), N)
    elseif masses isa AbstractDict
        return Float64[Float64(masses[system.types[Int(id)]]) for id in system.typeids]
    elseif masses isa AbstractVector
        return Float64.(collect(masses))
    end
    return nothing
end

function _mic_distance(p1, p2, box::PeriodicBox)
    d2 = 0.0
    for k in 1:length(box)
        L = Float64(box[k])
        dk = Float64(p1[k]) - Float64(p2[k])
        dk -= L * round(dk / L)
        d2 += dk * dk
    end
    return sqrt(d2)
end

function _resolve_hbond_pairs(sim, hc::HBondConstraints)
    hc.pairs !== nothing && return hc.pairs
    sys = sim.system
    topo = sys.topology
    isempty(topo.bonds) &&
        throw(ArgumentError("HBondConstraints without explicit `pairs` requires `system.topology.bonds` to be populated."))
    N = length(sys)
    is_h = if hc.hydrogen_types !== nothing
        hset = Set(hc.hydrogen_types)
        BitVector([sys.types[Int(sys.typeids[i])] in hset for i in 1:N])
    else
        mhost = _system_masses_host(sys)
        if mhost !== nothing
            BitVector([0.0 < mhost[i] <= hc.mass_cutoff for i in 1:N])
        else
            BitVector([startswith(uppercase(String(sys.types[Int(sys.typeids[i])])), "H") for i in 1:N])
        end
    end
    in_w = (sim.state !== nothing && sim.state.rigid_water !== nothing) ?
        Bool.(Array(sim.state.rigid_water.in_water)) : falses(N)
    r0_by_type = Dict{Symbol,Float64}()
    if sim.integrator !== nothing
        for f in sim.integrator.forces
            f isa HarmonicBondForce && (r0_by_type[Symbol(f.type)] = Float64(f.r0))
        end
    end
    resolved = Tuple{Int32,Int32,Float64}[]
    for (idx, (i, j)) in pairs(topo.bonds)
        (in_w[i] || in_w[j]) && continue
        (is_h[i] || is_h[j]) || continue
        btype = isempty(topo.bond_types) ? :default : topo.bond_types[idx]
        d = if hc.bond_lengths isa Real
            Float64(hc.bond_lengths)
        elseif hc.bond_lengths isa AbstractDict
            ti = sys.types[Int(sys.typeids[i])]
            tj = sys.types[Int(sys.typeids[j])]
            if haskey(hc.bond_lengths, btype)
                Float64(hc.bond_lengths[btype])
            elseif haskey(hc.bond_lengths, (ti, tj))
                Float64(hc.bond_lengths[(ti, tj)])
            elseif haskey(hc.bond_lengths, (tj, ti))
                Float64(hc.bond_lengths[(tj, ti)])
            else
                throw(ArgumentError("HBondConstraints bond_lengths has no entry for bond type :$(btype) or types ($(ti), $(tj))."))
            end
        elseif haskey(r0_by_type, btype)
            r0_by_type[btype]
        else
            _mic_distance(sys.positions[i], sys.positions[j], sys.box)
        end
        (isfinite(d) && d > 0.0) || throw(ArgumentError("HBondConstraints resolved nonpositive bond length $(d) for pair ($(i), $(j))."))
        push!(resolved, (Int32(i), Int32(j), d))
    end
    isempty(resolved) &&
        throw(ArgumentError("HBondConstraints matched no non-water hydrogen bonds in system.topology.bonds."))
    return resolved
end

function _prepare_constraints!(sim, materialized::Dict{Symbol,Any})
    st = sim.state
    st === nothing && return nothing
    constraints = (sim.integrator !== nothing && hasproperty(sim.integrator, :constraints)) ?
                  sim.integrator.constraints : Constraint[]
    rw_list = RigidWaterConstraint[]
    cc_list = Union{ConstraintClusterSpec,HBondConstraints}[]
    fg_list = FreezeGroup[]
    for c in constraints
        if c isa RigidWaterConstraint
            push!(rw_list, c)
        elseif c isa Union{ConstraintClusterSpec,HBondConstraints}
            push!(cc_list, c)
        elseif c isa FreezeGroup
            push!(fg_list, c)
        else
            throw(ArgumentError("Unsupported workflow constraint type $(typeof(c))."))
        end
    end
    length(rw_list) <= 1 || throw(ArgumentError("Only one RigidWaterConstraint descriptor may be attached per simulation."))
    length(cc_list) <= 1 || throw(ArgumentError("Only one ConstraintClusterSpec/HBondConstraints descriptor may be attached per simulation."))

    if !isempty(rw_list)
        rw = only(rw_list)
        if st.rigid_water !== nothing
            get(sim.metadata, :workflow_rigid_water_descriptor, nothing) == rw ||
                throw(ArgumentError("A different RigidWaterConstraint cannot replace already-attached rigid water constraints."))
        else
            if rw.tolerance === nothing
                SimulationCore.attach_rigid_water!(st, rw.triples; oh=rw.oh, hh=rw.hh,
                    maxiter=rw.maxiter, settle_mode=rw.settle_mode)
            else
                SimulationCore.attach_rigid_water!(st, rw.triples; oh=rw.oh, hh=rw.hh,
                    tolerance=rw.tolerance, maxiter=rw.maxiter, settle_mode=rw.settle_mode)
            end
            sim.metadata[:workflow_rigid_water_descriptor] = rw
        end
    end

    if !isempty(cc_list)
        cc = only(cc_list)
        if st.constraint_clusters !== nothing
            get(sim.metadata, :workflow_constraint_clusters_descriptor, nothing) == cc ||
                throw(ArgumentError("A different ConstraintClusterSpec/HBondConstraints cannot replace already-attached constraint clusters."))
        else
            cpairs = cc isa HBondConstraints ? _resolve_hbond_pairs(sim, cc) : cc.pairs
            if cc.tolerance === nothing
                SimulationCore.attach_constraint_clusters!(st, cpairs; maxiter=cc.maxiter,
                    project_initial=cc.project_initial, constraint_f64=cc.constraint_f64)
            else
                SimulationCore.attach_constraint_clusters!(st, cpairs; tolerance=cc.tolerance,
                    maxiter=cc.maxiter, project_initial=cc.project_initial, constraint_f64=cc.constraint_f64)
            end
            sim.metadata[:workflow_constraint_clusters_descriptor] = cc
        end
    end

    if isempty(fg_list)
        if get(sim.metadata, :workflow_freeze_applied, false)
            Filters.unfreeze_particles!(st)
            pop!(sim.metadata, :workflow_freeze_applied, nothing)
            pop!(sim.metadata, :workflow_freeze_descriptors, nothing)
        end
    else
        if get(sim.metadata, :workflow_freeze_descriptors, nothing) == fg_list &&
           st.freeze_mode != SimulationCore.FREEZE_NONE
            return nothing
        end
        fg0 = fg_list[1]
        for fg in view(fg_list, 2:length(fg_list))
            (fg.mode === fg0.mode && fg.k == fg0.k && fg.steps == fg0.steps && fg.include_energy == fg0.include_energy) ||
                throw(ArgumentError("Multiple FreezeGroup descriptors must share identical mode, k, steps, and include_energy."))
        end
        flt = if length(fg_list) == 1
            _materialized_group_filter(sim.system, materialized, fg0.group)
        else
            ids = Int[]
            for fg in fg_list
                sub = _materialized_group_filter(sim.system, materialized, fg.group)
                append!(ids, Filters.resolve(sub, st))
            end
            Filters.Indices(sort!(unique!(ids)))
        end
        Filters.freeze_particles!(st; filter=flt, mode=fg0.mode, steps=fg0.steps,
                                  k=fg0.k, include_energy=fg0.include_energy)
        sim.metadata[:workflow_freeze_applied] = true
        sim.metadata[:workflow_freeze_descriptors] = copy(fg_list)
    end
    return nothing
end
