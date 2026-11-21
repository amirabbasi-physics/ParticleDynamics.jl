using CUDA
using ..Definitions
using ..SimulationCore
using ..NeighborLists

"""
    Force

Abstract workflow force descriptor. Concrete force objects describe physical
interactions to include in an integrator.
"""
abstract type Force end

"""
    ForceField(; forces=Force[])

Container for a set of workflow force objects.
"""
@kwdef mutable struct ForceField
    forces::Vector{Force} = Force[]
end

Base.length(ff::ForceField) = length(ff.forces)
Base.iterate(ff::ForceField, state::Int=1) =
    state > length(ff.forces) ? nothing : (ff.forces[state], state + 1)

function add!(ff::ForceField, force::Force)
    push!(ff.forces, force)
    return ff
end

"""
    CellList(; buffer=0.4, capacity=96, rebuild_interval=20)

Neighbor-list policy for workflow nonbonded forces.
"""
@kwdef struct CellList
    buffer::Float64 = 0.4
    capacity::Int = 96
    rebuild_interval::Int = 20
end

"""
    ClusterPairList(; buffer=0.1, prune_buffer=nothing, force_accumulation=:float32)

Cluster-pair traversal for 3D Lennard-Jones (uniform or pair table) and
real-space Coulomb: one fused kernel over a Newton-3 list of 8×8 particle
tiles. The list radius is the largest
interaction cutoff plus `buffer`; between rebuilds the list is pruned to the
cutoff plus `prune_buffer` (default `buffer/2`). Bond exclusions of the vdW
term are not supported (use `CellList`). `force_accumulation=:fixed64` (Float32 states)
accumulates the pair forces of each slot in 64-bit fixed point (`2⁻³⁰` resolution), so the
summation is associative and the forces are bitwise reproducible across launches.
"""
@kwdef struct ClusterPairList
    buffer::Float64 = 0.1
    prune_buffer::Union{Nothing,Float64} = nothing
    force_accumulation::Symbol = :float32
end

"""
    PairTable(; sigma, epsilon, cutoff, type_names)

Per-type parameter table for workflow Lennard-Jones and WCA forces.
"""
struct PairTable
    sigma
    epsilon
    cutoff
    type_names::Vector{Symbol}
end

function PairTable(; sigma, epsilon, cutoff, type_names)
    names = Symbol.(collect(type_names))
    isempty(names) && throw(ArgumentError("PairTable.type_names must not be empty."))
    return PairTable(sigma, epsilon, cutoff, names)
end

"""
    LennardJones(; epsilon, sigma, cutoff, pairs=:all, mode=:standard, pair_table=nothing, neighborlist=nothing,
                   vdw_modifier=:none, switch_distance=nothing)

Workflow Lennard-Jones force descriptor. `vdw_modifier` sets the convention at the cutoff:
`:none` truncates, `:potential_shift` uses `u(r) − u(r_c)` (the GROMACS default; forces
unchanged), `:force_switch` / `:potential_switch` smoothly switch the force or potential to zero
between `switch_distance` (default `0.85·cutoff`) and `cutoff` (C², no force jump at the cutoff).
"""
@kwdef struct LennardJones <: Force
    epsilon = nothing
    sigma = nothing
    cutoff = nothing
    pairs = :all
    mode = :standard
    pair_table = nothing
    neighborlist = nothing
    vdw_modifier::Symbol = :none
    switch_distance = nothing
    scaled_pairs = ()
end

"""
    WCA(; epsilon, sigma, cutoff=nothing, pairs=:all, mode=:standard, pair_table=nothing, neighborlist=nothing)

Workflow Weeks-Chandler-Andersen force descriptor.
"""
@kwdef struct WCA <: Force
    epsilon = nothing
    sigma = nothing
    cutoff = nothing
    pairs = :all
    mode = :standard
    pair_table = nothing
    neighborlist = nothing
end

"""
    SoftRepulsive(; epsilon, sigma, cutoff, params=nothing, pairs=:all, pair_table=nothing, neighborlist=nothing)

Workflow soft-repulsive force descriptor.
"""
@kwdef struct SoftRepulsive <: Force
    epsilon = nothing
    sigma = nothing
    cutoff = nothing
    params = nothing
    pairs = :all
    pair_table = nothing
    neighborlist = nothing
end

"""
    HarmonicBondForce(; k, r0, type=:default)

Workflow harmonic bond force descriptor.
"""
@kwdef struct HarmonicBondForce <: Force
    k
    r0
    type = :default
end

"""
    FENEBondForce(; k, R0, type=:default)

Workflow FENE bond force descriptor.
"""
@kwdef struct FENEBondForce <: Force
    k
    R0
    type = :default
end

struct CompiledForces
    build_kwargs::Dict{Symbol,Any}
    post_build!::Function
    metadata::Dict{Symbol,Any}
end

function post_build!(compiled::CompiledForces, st)
    SimulationCore.invalidate_forces!(st)
    return compiled.post_build!(st)
end

_wca_cutoff(sigma) = sigma * SimulationCore.WCA_RC_FACTOR

function _force_list(forces)
    if forces === nothing
        return Force[]
    elseif forces isa ForceField
        return collect(forces.forces)
    elseif forces isa Force
        return Force[forces]
    else
        host = collect(forces)
        all(force -> force isa Force, host) ||
            throw(ArgumentError("forces must be a Force, a ForceField, or a collection of Force objects."))
        return Force[host...]
    end
end

function _precision_type(precision)
    if precision === :f32 || precision === Float32
        return Float32
    elseif precision === :f64 || precision === Float64
        return Float64
    else
        throw(ArgumentError("Unsupported workflow precision $(precision). Use :f32, :f64, Float32, or Float64."))
    end
end

function _pair_table_dimension(x, ntypes::Int, label::AbstractString)
    if x isa AbstractMatrix
        size(x) == (ntypes, ntypes) ||
            throw(ArgumentError("PairTable $(label) matrix must have size ($(ntypes), $(ntypes))."))
        return :matrix
    elseif x isa AbstractVector
        length(x) == ntypes ||
            throw(ArgumentError("PairTable $(label) vector must have length $(ntypes)."))
        return :vector
    elseif x isa Real
        return :scalar
    else
        throw(ArgumentError("Unsupported PairTable $(label) container $(typeof(x))."))
    end
end

function _matrix_from_pair_data(values, ntypes::Int, ::Type{T}, label::AbstractString) where {T<:AbstractFloat}
    shape = _pair_table_dimension(values, ntypes, label)
    if shape === :matrix
        return T.(Matrix(values))
    elseif shape === :vector
        vec = T.(collect(values))
        return T.(0.5) .* (vec .+ permutedims(vec))
    else
        return fill(T(values), ntypes, ntypes)
    end
end

function _pair_table_for_system(table::PairTable, types::Vector{Symbol}, ::Type{T}) where {T<:AbstractFloat}
    nsys = length(types)
    ntable = length(table.type_names)
    nsys == ntable ||
        throw(ArgumentError("PairTable defines $(ntable) types, but the ParticleSystem uses $(nsys)."))

    sigma_src = _matrix_from_pair_data(table.sigma, ntable, T, "sigma")
    epsilon_src = _matrix_from_pair_data(table.epsilon, ntable, T, "epsilon")
    cutoff_src = _matrix_from_pair_data(table.cutoff, ntable, T, "cutoff")

    order = Vector{Int}(undef, nsys)
    for (idx, name) in pairs(types)
        match = findfirst(==(name), table.type_names)
        match === nothing &&
            throw(ArgumentError("PairTable is missing an entry for particle type $(name). Known types: $(join(string.(table.type_names), ", "))."))
        order[idx] = match
    end

    sigma = sigma_src[order, order]
    epsilon = epsilon_src[order, order]
    cutoff = cutoff_src[order, order]
    return sigma, epsilon, cutoff
end

function _effective_pair_cutoff(cutoff_pair::AbstractMatrix{T},
                                epsilon_pair::AbstractMatrix{T}) where {T<:AbstractFloat}
    size(cutoff_pair) == size(epsilon_pair) ||
        throw(ArgumentError("Pair cutoff and epsilon matrices must have the same shape."))
    effective = Matrix{T}(cutoff_pair)
    @inbounds for j in axes(effective, 2), i in axes(effective, 1)
        epsilon_pair[i, j] > zero(T) || (effective[i, j] = zero(T))
    end
    return effective
end

function _neighbor_kwargs(force)
    kwargs = Dict{Symbol,Any}()
    if force.pairs === :all
        kwargs[:use_neighborlist] = false
        return kwargs, false
    elseif force.pairs === :neighborlist
        kwargs[:use_neighborlist] = true
    else
        throw(ArgumentError("Unsupported force traversal mode $(force.pairs). Use :all or :neighborlist."))
    end

    spec = force.neighborlist
    if spec isa ClusterPairList
        spec.buffer > 0 || throw(ArgumentError("ClusterPairList buffer must be positive."))
        kwargs[:skin] = Float64(spec.buffer)
        kwargs[:nonbonded_backend] = :cluster
        kwargs[:prune_buffer] = spec.prune_buffer
        spec.force_accumulation in (:float32, :fixed64, :auto) ||
            throw(ArgumentError("ClusterPairList force_accumulation must be :float32, :fixed64 or :auto."))
        kwargs[:force_accumulation] = spec.force_accumulation
        # the cluster engine keeps its own list; no typed stencil list is built
        return kwargs, false
    end
    if spec === nothing
        spec = CellList()
    elseif !(spec isa CellList)
        throw(ArgumentError("Neighbor specification must be CellList or ClusterPairList; got $(typeof(spec))."))
    end
    spec.capacity > 0 || throw(ArgumentError("CellList capacity must be positive."))
    spec.buffer >= 0 || throw(ArgumentError("CellList buffer must be nonnegative."))
    spec.rebuild_interval > 0 || throw(ArgumentError("CellList rebuild_interval must be positive."))

    kwargs[:skin] = Float64(spec.buffer)
    kwargs[:cap] = Int32(spec.capacity)
    kwargs[:neigh_interval] = Int(spec.rebuild_interval)
    return kwargs, true
end

function _uniform_lj_kwargs(force, nonbonded::Symbol, ::Type{T}) where {T<:AbstractFloat}
    force.mode == :standard ||
        throw(ArgumentError("Only mode=:standard is supported for $(typeof(force))."))
    force.pair_table === nothing ||
        throw(ArgumentError("Use PairTable through the `pair_table=` keyword only for type-dependent mappings."))
    force.epsilon === nothing && throw(ArgumentError("$(typeof(force)) requires `epsilon` unless `pair_table` is provided."))
    force.sigma === nothing && throw(ArgumentError("$(typeof(force)) requires `sigma` unless `pair_table` is provided."))

    epsilon = T(force.epsilon)
    sigma = T(force.sigma)
    cutoff = if nonbonded === :wca
        force.cutoff === nothing ? _wca_cutoff(sigma) : T(force.cutoff)
    else
        force.cutoff === nothing && throw(ArgumentError("LennardJones requires an explicit `cutoff`."))
        T(force.cutoff)
    end

    kwargs = Dict{Symbol,Any}(
        :nonbonded => nonbonded,
        :epsilon => epsilon,
        :sigma => sigma,
        :cutoff => cutoff,
    )
    merge!(kwargs, _neighbor_kwargs(force)[1])
    return kwargs, (st -> st), Dict{Symbol,Any}(:pair_style => :uniform)
end

function _pair_table_kwargs(system::ParticleSystem, force, nonbonded::Symbol, ::Type{T};
                            list_floor::Real=0) where {T<:AbstractFloat}
    table = force.pair_table
    table isa PairTable || throw(ArgumentError("Type-dependent $(typeof(force)) requires `pair_table=PairTable(...)`."))
    sigma_pair, epsilon_pair, cutoff_pair = _pair_table_for_system(table, system.types, T)
    effective_cutoff_pair = _effective_pair_cutoff(cutoff_pair, epsilon_pair)
    # Neighbor radii also cover a longer real-space Coulomb cutoff, if any;
    # the vdW kernel keeps applying `effective_cutoff_pair`.
    list_cutoff_pair = max.(effective_cutoff_pair, T(list_floor))
    kwargs, use_typed_neighbors = _neighbor_kwargs(force)
    kwargs[:nonbonded] = nonbonded
    kwargs[:epsilon] = maximum(epsilon_pair)
    kwargs[:sigma] = maximum(sigma_pair)
    kwargs[:cutoff] = maximum(effective_cutoff_pair)

    if use_typed_neighbors
        kwargs[:use_neighborlist] = true
    end

    system_typeids = copy(system.typeids)
    box_tuple = Tuple(system.box)
    cap = get(kwargs, :cap, Int32(96))
    skin = get(kwargs, :skin, 0.4)

    function _post_build(st)
        copyto!(st.typeid, system_typeids)
        st.sigma_pair = CuArray(T.(sigma_pair))
        st.epsilon_pair = CuArray(T.(epsilon_pair))
        st.rcut_pair = CuArray(T.(effective_cutoff_pair))
        if use_typed_neighbors
            if length(box_tuple) == 2
                st.nbh = NeighborLists.build_neighbors_stencil_by_types!(st.rx, st.ry;
                                                                         box=st.box2,
                                                                         typeid=st.typeid,
                                                                         rcut_pair=list_cutoff_pair,
                                                                         cap=cap,
                                                                         skin=skin)
            else
                st.nbh = NeighborLists.build_neighbors_stencil_by_types!(st.rx, st.ry, st.rz;
                                                                         box=st.box3,
                                                                         typeid=st.typeid,
                                                                         rcut_pair=list_cutoff_pair,
                                                                         cap=cap,
                                                                         skin=skin)
            end
        end
        return st
    end

    return kwargs, _post_build, Dict{Symbol,Any}(
        :pair_style => :pair_table,
        :sigma_pair => sigma_pair,
        :epsilon_pair => epsilon_pair,
        :cutoff_pair => effective_cutoff_pair,
    )
end

function _compile_nonbonded(system::ParticleSystem, force::LennardJones, ::Type{T}; list_floor::Real=0) where {T<:AbstractFloat}
    force.vdw_modifier in SimulationCore.VDW_MODIFIERS ||
        throw(ArgumentError("LennardJones vdw_modifier must be one of $(SimulationCore.VDW_MODIFIERS); got :$(force.vdw_modifier)."))
    compiled = force.pair_table === nothing ? _uniform_lj_kwargs(force, :lj, T) :
                                             _pair_table_kwargs(system, force, :lj, T; list_floor)
    kwargs, post, meta = compiled
    modifier = force.vdw_modifier
    rsw = force.switch_distance
    (rsw === nothing || modifier in (:force_switch, :potential_switch)) ||
        throw(ArgumentError("LennardJones switch_distance only applies to vdw_modifier=:force_switch or :potential_switch."))
    kwargs[:vdw_modifier] = modifier
    rsw === nothing || (kwargs[:vdw_switch_distance] = Float64(rsw))
    sp = force.scaled_pairs
    has_sp = !isempty(sp)
    modifier === :none && !has_sp && return kwargs, post, meta
    # A supplied state (`state=`) is not rebuilt, so the post-build hook applies modifier and scaled pairs.
    shifted_post = st -> begin
        post(st)
        if modifier !== :none
            want = rsw === nothing ? nothing : Float64(rsw)
            same = st.vdw_modifier === modifier && (want === nothing || st.vdw_switch_distance == want)
            same || SimulationCore.set_vdw_modifier!(st, modifier; switch_distance=want)
        end
        has_sp && SimulationCore.set_lj_exceptions!(st, sp)
        st
    end
    return kwargs, shifted_post, meta
end

function _compile_nonbonded(system::ParticleSystem, force::WCA, ::Type{T}; list_floor::Real=0) where {T<:AbstractFloat}
    if force.pair_table === nothing
        return _uniform_lj_kwargs(force, :wca, T)
    end
    return _pair_table_kwargs(system, force, :wca, T; list_floor)
end

function _compile_nonbonded(system::ParticleSystem, force::SoftRepulsive, ::Type{T}; list_floor::Real=0) where {T<:AbstractFloat}
    force.pair_table === nothing || throw(ArgumentError("SoftRepulsive pair tables are not implemented yet."))
    force.epsilon === nothing && throw(ArgumentError("SoftRepulsive requires `epsilon`."))
    force.sigma === nothing && throw(ArgumentError("SoftRepulsive requires `sigma`."))
    force.cutoff === nothing && throw(ArgumentError("SoftRepulsive requires an explicit `cutoff`."))

    params = if force.params === nothing
        Definitions.SoftRepulsiveParams{T}(T(force.epsilon), T(force.sigma))
    elseif force.params isa Definitions.SoftRepulsiveParams
        Definitions.SoftRepulsiveParams{T}(T(force.params.ϵ), T(force.params.σ))
    else
        throw(ArgumentError("SoftRepulsive params must be a Definitions.SoftRepulsiveParams or `nothing`."))
    end

    kwargs = Dict{Symbol,Any}(
        :nonbonded => :soft_repulsive,
        :epsilon => T(force.epsilon),
        :sigma => T(force.sigma),
        :cutoff => T(force.cutoff),
        :softrep_params => params,
    )
    merge!(kwargs, _neighbor_kwargs(force)[1])
    return kwargs, (st -> st), Dict{Symbol,Any}(:pair_style => :uniform)
end

function _compile_bonded(system::ParticleSystem, force::HarmonicBondForce, ::Type{T}) where {T<:AbstractFloat}
    force.type == :default || throw(ArgumentError("Type-specific harmonic bond parameters are not implemented yet."))
    isempty(system.topology.bonds) &&
        throw(ArgumentError("HarmonicBondForce requires `system.topology.bonds` to be populated."))
    unique_types = unique(system.topology.bond_types)
    isempty(unique_types) || length(unique_types) == 1 ||
        throw(ArgumentError("Multiple bond types are not implemented yet; current engine supports one bonded parameter set per simulation."))
    return Dict{Symbol,Any}(
        :bonds => system.topology.bonds,
        :bonding => Definitions.HarmonicBond{T}(Definitions.HarmonicBondParams{T}(T(force.k), T(force.r0))),
    ), Dict{Symbol,Any}(:bond_style => :harmonic)
end

function _compile_bonded(system::ParticleSystem, force::FENEBondForce, ::Type{T}) where {T<:AbstractFloat}
    force.type == :default || throw(ArgumentError("Type-specific FENE bond parameters are not implemented yet."))
    isempty(system.topology.bonds) &&
        throw(ArgumentError("FENEBondForce requires `system.topology.bonds` to be populated."))
    unique_types = unique(system.topology.bond_types)
    isempty(unique_types) || length(unique_types) == 1 ||
        throw(ArgumentError("Multiple bond types are not implemented yet; current engine supports one bonded parameter set per simulation."))
    return Dict{Symbol,Any}(
        :bonds => system.topology.bonds,
        :bonding => Definitions.FENEBond{T}(Definitions.FENEParams{T}(T(force.k), T(force.R0))),
    ), Dict{Symbol,Any}(:bond_style => :fene)
end

_no_nonbonded_kwargs(::Type{T}) where {T<:AbstractFloat} = Dict{Symbol,Any}(
    :nonbonded => :none,
    :epsilon => zero(T),
    :sigma => one(T),
    :cutoff => T(SimulationCore.WCA_RC_FACTOR),
    :use_neighborlist => false,
)

function compile_forces(system::ParticleSystem, forces; precision=:f64)
    T = _precision_type(precision)
    force_list = _force_list(forces)

    nonbonded = Force[]
    bonded = Force[]
    electrostatic = Force[]
    dispersion = Force[]
    for force in force_list
        if force isa Union{LennardJones,WCA,SoftRepulsive}
            push!(nonbonded, force)
        elseif force isa BondedSectionForce
            push!(bonded, force)
        elseif force isa ElectrostaticsForce
            push!(electrostatic, force)
        elseif force isa DispersionForce
            push!(dispersion, force)
        else
            throw(ArgumentError("Unsupported workflow force type $(typeof(force))."))
        end
    end

    length(nonbonded) <= 1 ||
        throw(ArgumentError("Only one nonbonded force family may be active per simulation with the current engine."))
    length(electrostatic) <= 1 ||
        throw(ArgumentError("Only one long-range electrostatics force may be active per simulation."))
    length(dispersion) <= 1 ||
        throw(ArgumentError("Only one lattice-dispersion force may be active per simulation."))
    isempty(dispersion) || (length(nonbonded) == 1 && only(nonbonded) isa LennardJones) ||
        throw(ArgumentError("$(nameof(typeof(only(dispersion)))) complements a LennardJones force; add exactly one."))

    build_kwargs = Dict{Symbol,Any}()
    post_build_hooks = Function[]
    metadata = Dict{Symbol,Any}()

    elec_spec = isempty(electrostatic) ? nothing : electrostatics_spec(only(electrostatic), T)
    rc_coulomb = elec_spec === nothing ? 0.0 : elec_spec.real_cutoff

    if !isempty(nonbonded)
        nb_kwargs, nb_post, nb_meta = _compile_nonbonded(system, only(nonbonded), T; list_floor=rc_coulomb)
        merge!(build_kwargs, nb_kwargs)
        push!(post_build_hooks, nb_post)
        merge!(metadata, nb_meta)
    end

    if elec_spec !== nothing
        force = only(electrostatic)
        length(system.box) == 3 ||
            throw(ArgumentError("Long-range electrostatics requires a 3D ParticleSystem."))
        system.charges === nothing &&
            throw(ArgumentError("$(nameof(typeof(force))) requires `ParticleSystem(...; charges=...)`."))
        if isempty(nonbonded)
            # Pure Coulomb (plus bonds): no vdW kernel, list sized for real space.
            merge!(build_kwargs, Dict{Symbol,Any}(:nonbonded => :none, :cutoff => T(rc_coulomb),
                                                  :epsilon => zero(T), :sigma => one(T)))
            merge!(build_kwargs, _neighbor_kwargs(force)[1])
        else
            build_kwargs[:neighbor_cutoff] = T(rc_coulomb)
        end
        exc = electrostatic_exceptions(system, force)
        q = copy(system.charges)
        push!(post_build_hooks, st -> SimulationCore.attach_electrostatics!(st, elec_spec; charges=q, exceptions=exc))
        metadata[:electrostatics] = elec_spec
        metadata[:electrostatic_exceptions] = exc
    end

    if !isempty(dispersion)
        length(system.box) == 3 || throw(ArgumentError("Lattice dispersion requires a 3D ParticleSystem."))
        dforce = only(dispersion)
        disp_spec = dispersion_spec(dforce, T)
        # Co-grid C² ESP + DispersionESP automatically when neither pins conflicting mesh/window,
        # activating the fused dual-mesh (q, √c6) pipeline in ClusterBackend.
        if elec_spec !== nothing && dforce isa DispersionESP
            eforce = only(electrostatic)
            if eforce isa ESP && eforce.continuity === :c2 &&
               eforce.mesh === nothing && dforce.mesh === nothing &&
               eforce.order === nothing && dforce.order === nothing &&
               eforce.window_shape === nothing && dforce.window_shape === nothing
                Kq = Electrostatics.resolve_mesh(elec_spec, system.box.lengths)
                Kd = Electrostatics.resolve_mesh(disp_spec, system.box.lengths)
                K = max.(Kq, Kd)
                P = max(elec_spec.window.order, disp_spec.window.order)
                c1 = max(elec_spec.window.shape, disp_spec.window.shape)
                win = Electrostatics.C2ProlateWindow(P, c1)
                elec_spec = Electrostatics.ElectrostaticsSpec(;
                    coulomb_prefactor=elec_spec.coulomb_prefactor,
                    relative_permittivity=elec_spec.relative_permittivity,
                    real_cutoff=elec_spec.real_cutoff, split=elec_spec.split, window=win,
                    mesh=K, influence=elec_spec.influence, alias_order=elec_spec.alias_order,
                    net_charge=elec_spec.net_charge, boundary=elec_spec.boundary,
                    real_space_modifier=elec_spec.real_space_modifier,
                    net_charge_tolerance=elec_spec.net_charge_tolerance)
                disp_spec = Electrostatics.DispersionSpec(;
                    real_cutoff=disp_spec.real_cutoff, split=disp_spec.split, window=win,
                    mesh=K, influence=disp_spec.influence, alias_order=disp_spec.alias_order,
                    real_space_modifier=disp_spec.real_space_modifier,
                    lb_switch_fraction=disp_spec.lb_switch_fraction)
                exc = metadata[:electrostatic_exceptions]
                q = copy(system.charges)
                # Replace the electrostatics attachment hook so the co-gridded spec is attached.
                pop!(post_build_hooks)
                push!(post_build_hooks, st -> SimulationCore.attach_electrostatics!(st, elec_spec; charges=q, exceptions=exc))
                metadata[:electrostatics] = elec_spec
            end
        end
        push!(post_build_hooks, st -> SimulationCore.attach_dispersion!(st, disp_spec))
        metadata[:dispersion] = disp_spec
    end

    if isempty(nonbonded) && elec_spec === nothing
        # No pair term was requested: build an explicit no-vdW state instead
        # of falling back to the low-level builder's default LJ.
        merge!(build_kwargs, _no_nonbonded_kwargs(T))
    end

    if !isempty(bonded)
        bond_kwargs, bond_post, bond_meta = _compile_bonded_forces(system, bonded, T)
        merge!(build_kwargs, bond_kwargs)
        merge!(metadata, bond_meta)
        bond_post === nothing || push!(post_build_hooks, bond_post)
    end

    function _post_build(st)
        for hook in post_build_hooks
            hook(st)
        end
        return st
    end

    return CompiledForces(build_kwargs, _post_build, metadata)
end
