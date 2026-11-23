using CUDA
using ..SimulationCore
using ..Collisions

"""
    Observable

Abstract workflow observable descriptor.
"""
abstract type Observable end

"""
    ThermodynamicObservable(group; name=:thermo)

Compute thermodynamic quantities for a workflow group.
"""
@kwdef struct ThermodynamicObservable <: Observable
    group
    name::Symbol = :thermo
end
ThermodynamicObservable(group; name::Symbol=:thermo) = ThermodynamicObservable(group=group, name=name)

"""
    BathExchangeObservable(; name=:bath)

Compute bath heat and entropy-exchange diagnostics.
"""
@kwdef struct BathExchangeObservable <: Observable
    name::Symbol = :bath
end

"""
    VirialObservable(group; name=:virial)

Compute scalar virial diagnostics for a workflow group.
"""
@kwdef struct VirialObservable <: Observable
    group
    name::Symbol = :virial
end
VirialObservable(group; name::Symbol=:virial) = VirialObservable(group=group, name=name)

"""
    CollisionObservable(; name=:collisions)

Compute collision counts and rates for the simulation.
"""
@kwdef struct CollisionObservable <: Observable
    name::Symbol = :collisions
end

"""
    MSDObservable(group; name=:msd, reference=:start)

Mean-squared-displacement observable for a workflow group.
"""
@kwdef struct MSDObservable <: Observable
    group
    name::Symbol = :msd
    reference = :start
end
MSDObservable(group; name::Symbol=:msd, reference=:start) = MSDObservable(group=group, name=name, reference=reference)

"""
    VACFObservable(group; name=:vacf, reference=:start)

Velocity-autocorrelation observable for a workflow group.
"""
@kwdef struct VACFObservable <: Observable
    group
    name::Symbol = :vacf
    reference = :start
end
VACFObservable(group; name::Symbol=:vacf, reference=:start) = VACFObservable(group=group, name=name, reference=reference)

observable_name(obs::Observable) = getfield(obs, :name)

observable_default_fields(::ThermodynamicObservable) = (
    :temperature,
    :kinetic_energy,
    :potential_energy,
    :total_energy,
    :virial,
)
observable_default_fields(::BathExchangeObservable) = (
    :heat,
    :entropy,
    :entropy_production_rate,
    :temperature_error,
    :extended_hamiltonian,
)
observable_default_fields(::VirialObservable) = (:virial,)
observable_default_fields(::CollisionObservable) = (:counts, :rate, :pair_counts, :pair_rates)
observable_default_fields(::MSDObservable) = (:msd, :elapsed_time, :elapsed_steps)
observable_default_fields(::VACFObservable) = (:vacf, :elapsed_time, :elapsed_steps)

function observable_requires_energy(obs::Observable, fields::AbstractVector{Symbol})
    return any(field -> _observable_field_requires_energy(obs, field), fields)
end

_observable_field_requires_energy(::ThermodynamicObservable, field::Symbol) =
    !(field in (:temperature, :kinetic_energy, :kinetic_energy_accumulated))
_observable_field_requires_energy(::VirialObservable, ::Symbol) = true
_observable_field_requires_energy(::BathExchangeObservable, field::Symbol) =
    field === :extended_hamiltonian
_observable_field_requires_energy(::CollisionObservable, ::Symbol) = false
_observable_field_requires_energy(::MSDObservable, ::Symbol) = false
_observable_field_requires_energy(::VACFObservable, ::Symbol) = false

function observable_has_interval_fields(obs::Observable, fields::AbstractVector{Symbol})
    return any(field -> _observable_field_is_interval(obs, field), fields)
end

_observable_field_is_interval(::ThermodynamicObservable, field::Symbol) =
    field in (:kinetic_energy_accumulated, :potential_energy_accumulated, :virial_accumulated)
_observable_field_is_interval(::BathExchangeObservable, field::Symbol) =
    field in (:heat, :entropy, :entropy_production_rate)
_observable_field_is_interval(::VirialObservable, field::Symbol) =
    field in (:virial_accumulated,)
_observable_field_is_interval(::CollisionObservable, ::Symbol) = true
_observable_field_is_interval(::MSDObservable, ::Symbol) = false
_observable_field_is_interval(::VACFObservable, ::Symbol) = false

function observable_needs_energy_accumulation(obs::Observable, fields::AbstractVector{Symbol})
    obs isa ThermodynamicObservable &&
        return any(f -> f in (:kinetic_energy_accumulated, :potential_energy_accumulated, :virial_accumulated), fields)
    obs isa VirialObservable && return (:virial_accumulated in fields)
    return false
end

_observable_key(obs::Observable) = (
    Symbol(nameof(typeof(obs))),
    observable_name(obs),
    hasproperty(obs, :group) ? _workflow_group_key(getfield(obs, :group)) : nothing,
)

_workflow_group_key(group::Group) = (group.domain, group.name)
_workflow_group_key(group::Symbol) = (:particles, group)

function _ensure_observable_registry!(sim)
    return get!(sim.metadata, :workflow_observables) do
        Dict{Any,Dict{Symbol,Any}}()
    end
end

_workflow_time(sim) = get(sim.metadata, :workflow_time, sim.state === nothing ? 0.0 : Float64(sim.state.step) * _current_dt(sim))

function _set_interval_reference!(sim)
    sim.metadata[:workflow_interval_reference_step] = sim.state === nothing ? 0 : sim.state.step
    sim.metadata[:workflow_interval_reference_time] = _workflow_time(sim)
    return sim
end

function _interval_elapsed(sim)
    dt = _current_dt(sim)
    current_time = _workflow_time(sim)
    reference_time = get(sim.metadata, :workflow_interval_reference_time, current_time - dt)
    elapsed = current_time - reference_time
    return elapsed > 0 ? elapsed : dt
end

function _current_dt(sim)
    if sim.integrator !== nothing && hasproperty(sim.integrator, :dt)
        return Float64(sim.integrator.dt)
    elseif sim.state !== nothing
        return Float64(sim.state.dt)
    else
        return 0.0
    end
end

_is_3d_state(st::SimulationState) = st.rz !== nothing
_state_dimension(st::SimulationState) = _is_3d_state(st) ? 3 : 2

function _position_views(st::SimulationState)
    rx = st.rx_unwrap === nothing ? st.rx : st.rx_unwrap
    ry = st.ry_unwrap === nothing ? st.ry : st.ry_unwrap
    rz = if st.rz === nothing
        nothing
    elseif st.rz_unwrap === nothing
        st.rz
    else
        st.rz_unwrap
    end
    return rx, ry, rz
end

function _group_filter(sim, ref)
    materialized = get(sim.metadata, :materialized_groups, nothing)
    materialized === nothing && throw(ArgumentError("Workflow groups are not prepared. Call prepare!(sim) first."))
    if ref isa Group
        return get(materialized, ref.name) do
            materialize_group(sim.system, ref)
        end
    elseif ref isa Symbol
        return get(materialized, ref) do
            throw(ArgumentError("Unknown workflow group $(ref)."))
        end
    else
        throw(ArgumentError("Workflow observables require a Group or Symbol group reference; got $(typeof(ref))."))
    end
end

function _group_count(sim, filter)
    st = sim.state::SimulationState
    return Filters.count(st, filter)
end

function _ensure_observable_context!(sim, obs::Observable)
    registry = _ensure_observable_registry!(sim)
    key = _observable_key(obs)
    ctx = get!(registry, key) do
        Dict{Symbol,Any}(:observable => obs)
    end
    if sim.state !== nothing
        if obs isa Union{MSDObservable,VACFObservable}
            if !haskey(ctx, :reference_step)
                _refresh_reference_observable!(sim, obs, ctx)
            end
        elseif obs isa CollisionObservable
            st = sim.state
            if !st.coll_enabled
                Collisions.enable_collision_counting!(st; ntypes=length(sim.system.types))
            end
            compiled = get(sim.metadata, :compiled_forces, nothing)
            if compiled isa CompiledForces && haskey(compiled.metadata, :cutoff_pair)
                Collisions.set_collision_pair_cutoffs!(st, compiled.metadata[:cutoff_pair])
            end
        end
    end
    return ctx
end

function prepare_observables!(sim, observables=sim.observables)
    for obs in observables
        _ensure_observable_context!(sim, obs)
    end
    _set_interval_reference!(sim)
    return sim
end

# The engine reorders particle storage (slot k holds particle `st.tag[k]`), so
# references kept across steps are stored in particle-id order and gathered back
# into the current slot order when evaluated.
_by_particle_id(st, x) = x === nothing ? nothing : (st.tag === nothing ? copy(x) : (y = similar(x); y[st.tag] = x; y))
_in_slot_order(st, ref) = ref === nothing ? nothing : (st.tag === nothing ? ref : ref[st.tag])

function _refresh_reference_observable!(sim, obs::Observable, ctx::Dict{Symbol,Any})
    st = sim.state
    st === nothing && return ctx
    rx, ry, rz = _position_views(st)
    if obs isa MSDObservable
        ctx[:reference_step] = st.step
        ctx[:reference_time] = _workflow_time(sim)
        ctx[:reference_rx] = _by_particle_id(st, rx)
        ctx[:reference_ry] = _by_particle_id(st, ry)
        ctx[:reference_rz] = _by_particle_id(st, rz)
    elseif obs isa VACFObservable
        ctx[:reference_step] = st.step
        ctx[:reference_time] = _workflow_time(sim)
        ctx[:reference_vx] = _by_particle_id(st, st.vx)
        ctx[:reference_vy] = _by_particle_id(st, st.vy)
        ctx[:reference_vz] = _by_particle_id(st, st.vz)
    end
    return ctx
end

function _filter_sum_f64(src::CuArray{T,1}, st::SimulationState, filter) where {T<:Real}
    if filter isa Filters.All
        return CUDA.mapreduce(Float64, +, src; init=0.0)
    end
    sel = Filters.selection(st, filter)
    N = length(sel.device)
    N == 0 && return 0.0
    tmp = CuArray{T}(undef, N)
    threads = min(256, N)
    blocks = cld(N, threads)
    k = CUDA.@cuda launch=false Filters._gather_kernel!(tmp, src, sel.device)
    CUDA.@sync k(tmp, src, sel.device; threads, blocks)
    return CUDA.mapreduce(Float64, +, tmp; init=0.0)
end

function _frozen_hold_count(st::SimulationState, filter)
    (st.freeze_mode == SimulationCore.FREEZE_HOLD && st.freeze_mask !== nothing) || return 0
    SimulationCore._freeze_active!(st) || return 0
    frozen_flags = Int32.(st.freeze_mask .!= UInt8(0))
    return Int(Filters.sum(frozen_flags, st, filter))
end

function _ensure_interval_ledger!(sim)
    return get!(sim.metadata, :workflow_interval_ledger) do
        Dict{Symbol,Any}(
            :bath_heat => 0.0,
            :bath_entropy => 0.0,
            :coll_counts => Int64[],
            :group_ekin => Dict{Any,Float64}(),
            :group_epot => Dict{Any,Float64}(),
            :group_virial => Dict{Any,Float64}(),
        )
    end
end

function _clear_interval_ledger!(sim)
    ledger = _ensure_interval_ledger!(sim)
    ledger[:bath_heat] = 0.0
    ledger[:bath_entropy] = 0.0
    empty!(ledger[:coll_counts])
    empty!(ledger[:group_ekin])
    empty!(ledger[:group_epot])
    empty!(ledger[:group_virial])
    return ledger
end

function _zero_gpu_interval_buffers!(sim)
    st = sim.state
    st === nothing && return sim
    T = eltype(st.rx)
    fill!(st.Epot_accum, zero(T))
    fill!(st.Ekin_accum, zero(T))
    fill!(st.virial_accum, zero(T))
    fill!(st.virial_tensor_accum, zero(T))
    fill!(st.virial_global_accum, zero(T))
    st.rigid_water === nothing || fill!(st.rigid_water.virial_accum, zero(T))
    st.constraint_clusters === nothing || fill!(st.constraint_clusters.virial_accum, zero(T))
    if sim.lowlevel_integrator !== nothing
        SimulationCore.reset_bath_exchange_accumulators!(st, sim.lowlevel_integrator)
    else
        fill!(st.dq, zero(T))
        fill!(st.dU, zero(T))
    end
    if st.coll_enabled
        Collisions.collisions_reset_counts!(st)
    end
    _set_interval_reference!(sim)
    return sim
end

function _flush_and_reset_interval_buffers!(sim)
    st = sim.state
    st === nothing && return sim
    ledger = _ensure_interval_ledger!(sim)
    # Flush bath exchange accumulators
    if sim.lowlevel_integrator !== nothing
        bath_raw = SimulationCore._collect_bath_observables(sim.lowlevel_integrator, st)
        if hasproperty(bath_raw, :bath_heat_total)
            ledger[:bath_heat] = Float64(ledger[:bath_heat]) + Float64(bath_raw.bath_heat_total)
        end
        if hasproperty(bath_raw, :bath_entropy_total)
            ledger[:bath_entropy] = Float64(ledger[:bath_entropy]) + Float64(bath_raw.bath_entropy_total)
        end
    end
    # Flush collision counts
    if st.coll_enabled
        counts = Collisions.collisions_read_counts!(st)
        acc = ledger[:coll_counts]::Vector{Int64}
        if length(acc) < length(counts)
            old_len = length(acc)
            resize!(acc, length(counts))
            @inbounds for i in (old_len + 1):length(counts)
                acc[i] = Int64(0)
            end
        end
        @inbounds for i in eachindex(counts)
            acc[i] += Int64(counts[i])
        end
    end
    # Flush group accumulated energy/virial buffers for any group tracked by writers
    tracked_groups = get(sim.metadata, :workflow_accum_tracked_groups, nothing)
    if tracked_groups !== nothing
        ge = ledger[:group_ekin]::Dict{Any,Float64}
        gp = ledger[:group_epot]::Dict{Any,Float64}
        gv = ledger[:group_virial]::Dict{Any,Float64}
        for (gkey, info) in tracked_groups
            filter = _group_filter(sim, info.group)
            n = _group_count(sim, filter)
            if info.ekin
                ge[gkey] = get(ge, gkey, 0.0) + _filter_sum_f64(st.Ekin_accum, st, filter)
            end
            if info.epot
                gp[gkey] = get(gp, gkey, 0.0) + _filter_sum_f64(st.Epot_accum, st, filter)
            end
            if info.virial
                gv[gkey] = get(gv, gkey, 0.0) + _group_virial(st, filter, n, true)
            end
        end
    end
    return _zero_gpu_interval_buffers!(sim)
end

function _reset_interval_buffers!(sim)
    _clear_interval_ledger!(sim)
    _zero_gpu_interval_buffers!(sim)
    _reset_writer_interval_snapshots!(sim)
    return sim
end

"""
    reset_observables!(sim) -> sim

Start a new observation interval: zero the accumulated energies, virials,
bath-exchange sums and collision counts, and take the current step as the
reference for interval averages and for MSD and VACF observables.
"""
function reset_observables!(sim)
    _reset_interval_buffers!(sim)
    registry = get(sim.metadata, :workflow_observables, Dict{Any,Dict{Symbol,Any}}())
    for ctx in values(registry)
        obs = ctx[:observable]
        if obs isa Union{MSDObservable,VACFObservable}
            _refresh_reference_observable!(sim, obs, ctx)
        end
    end
    return sim
end

function _thermodynamic_data(sim, obs::ThermodynamicObservable,
                             fields=observable_default_fields(obs);
                             writer_ctx=nothing)
    st = sim.state::SimulationState
    need_kin = (:temperature in fields) || (:kinetic_energy in fields) || (:total_energy in fields)
    need_pot = (:potential_energy in fields) || (:total_energy in fields)
    need_temp = :temperature in fields
    need_vir = :virial in fields
    need_kin_acc = :kinetic_energy_accumulated in fields
    need_pot_acc = :potential_energy_accumulated in fields
    need_vir_acc = :virial_accumulated in fields

    if need_kin && sim.lowlevel_integrator !== nothing
        SimulationCore._ensure_sample_buffers!(st, sim.lowlevel_integrator)
    end
    filter = _group_filter(sim, obs.group)
    dim = _state_dimension(st)
    n = _group_count(sim, filter)

    kinetic = need_kin ? _filter_sum_f64(st.Ekin, st, filter) : 0.0
    potential = need_pot ? _filter_sum_f64(st.Epot, st, filter) : 0.0
    virial = need_vir ? _group_virial(st, filter, n, false) : 0.0

    temperature = 0.0
    if need_temp
        nfrozen = _frozen_hold_count(st, filter)
        if st.rigid_water !== nothing || st.constraint_clusters !== nothing
            n == length(st.rx) || throw(ArgumentError("Constrained temperature requires a whole-system group"))
            nc = (st.rigid_water === nothing ? 0 : 3 * length(st.rigid_water.workspace.atoms)) +
                 (st.constraint_clusters === nothing ? 0 : st.constraint_clusters.workspace.n_constraints)
            dof = max(0, dim * (n - nfrozen) - nc)
        else
            dof = max(0, dim * (n - nfrozen))
        end
        temperature = dof == 0 ? 0.0 : (2.0 * kinetic / dof)
    end

    gkey = _workflow_group_key(obs.group)
    ledger = writer_ctx === nothing ? nothing : _ensure_interval_ledger!(sim)

    kinetic_acc = 0.0
    if need_kin_acc
        gpu_val = _filter_sum_f64(st.Ekin_accum, st, filter)
        if writer_ctx === nothing
            kinetic_acc = gpu_val
        else
            tot = get(ledger[:group_ekin]::Dict{Any,Float64}, gkey, 0.0) + gpu_val
            skey = (:group_ekin, gkey)
            kinetic_acc = tot - get(writer_ctx.interval_snapshots, skey, 0.0)
            writer_ctx.pending_snapshots[skey] = tot
        end
    end

    potential_acc = 0.0
    if need_pot_acc
        gpu_val = _filter_sum_f64(st.Epot_accum, st, filter)
        if writer_ctx === nothing
            potential_acc = gpu_val
        else
            tot = get(ledger[:group_epot]::Dict{Any,Float64}, gkey, 0.0) + gpu_val
            skey = (:group_epot, gkey)
            potential_acc = tot - get(writer_ctx.interval_snapshots, skey, 0.0)
            writer_ctx.pending_snapshots[skey] = tot
        end
    end

    virial_acc = 0.0
    if need_vir_acc
        gpu_val = _group_virial(st, filter, n, true)
        if writer_ctx === nothing
            virial_acc = gpu_val
        else
            tot = get(ledger[:group_virial]::Dict{Any,Float64}, gkey, 0.0) + gpu_val
            skey = (:group_virial, gkey)
            virial_acc = tot - get(writer_ctx.interval_snapshots, skey, 0.0)
            writer_ctx.pending_snapshots[skey] = tot
        end
    end

    return (
        temperature = temperature,
        kinetic_energy = kinetic,
        potential_energy = potential,
        total_energy = kinetic + potential,
        virial = virial,
        kinetic_energy_accumulated = kinetic_acc,
        potential_energy_accumulated = potential_acc,
        virial_accumulated = virial_acc,
    )
end

function _bath_exchange_data(sim, ::BathExchangeObservable,
                             fields=observable_default_fields(BathExchangeObservable());
                             writer_ctx=nothing)
    st = sim.state
    st === nothing && throw(ArgumentError("BathExchangeObservable requires a prepared SimulationState."))
    spec = sim.lowlevel_integrator
    spec === nothing && throw(ArgumentError("BathExchangeObservable requires a prepared low-level integrator."))
    obs = SimulationCore.collect_step_observables(st, spec)
    gpu_heat = hasproperty(obs, :bath_heat_total) ? Float64(obs.bath_heat_total) : 0.0
    gpu_entropy = hasproperty(obs, :bath_entropy_total) ? Float64(obs.bath_entropy_total) : 0.0
    ledger = _ensure_interval_ledger!(sim)
    if writer_ctx === nothing
        elapsed = _interval_elapsed(sim)
        heat = gpu_heat
        entropy = gpu_entropy
    else
        elapsed = _writer_interval_elapsed(sim, writer_ctx)
        tot_heat = Float64(ledger[:bath_heat]) + gpu_heat
        tot_entropy = Float64(ledger[:bath_entropy]) + gpu_entropy
        heat = tot_heat - get(writer_ctx.interval_snapshots, :bath_heat, 0.0)
        entropy = tot_entropy - get(writer_ctx.interval_snapshots, :bath_entropy, 0.0)
        if (:heat in fields) || (:entropy in fields) || (:entropy_production_rate in fields)
            writer_ctx.pending_snapshots[:bath_heat] = tot_heat
            writer_ctx.pending_snapshots[:bath_entropy] = tot_entropy
        end
    end
    ext_h = hasproperty(obs, :extended_hamiltonian) ? Float64(obs.extended_hamiltonian) : Float64(obs.Etot)
    if spec isa SimulationCore.CSVRSpec
        ext_h += Float64(ledger[:bath_heat])
    end
    return (
        heat = heat,
        entropy = entropy,
        entropy_production_rate = elapsed > 0 ? entropy / elapsed : 0.0,
        temperature_error = hasproperty(obs, :thermostat_temperature_error) ? Float64(obs.thermostat_temperature_error) : 0.0,
        extended_hamiltonian = ext_h,
        thermostat_kinetic = hasproperty(obs, :thermostat_kinetic) ? Float64(obs.thermostat_kinetic) : 0.0,
        thermostat_potential = hasproperty(obs, :thermostat_potential) ? Float64(obs.thermostat_potential) : 0.0,
    )
end

function _virial_data(sim, obs::VirialObservable,
                      fields=observable_default_fields(obs);
                      writer_ctx=nothing)
    st = sim.state::SimulationState
    filter = _group_filter(sim, obs.group)
    n = _group_count(sim, filter)
    vir = (:virial in fields) ? _group_virial(st, filter, n, false) : 0.0
    vir_acc = 0.0
    if :virial_accumulated in fields
        gpu_val = _group_virial(st, filter, n, true)
        if writer_ctx === nothing
            vir_acc = gpu_val
        else
            ledger = _ensure_interval_ledger!(sim)
            gkey = _workflow_group_key(obs.group)
            tot = get(ledger[:group_virial]::Dict{Any,Float64}, gkey, 0.0) + gpu_val
            skey = (:group_virial, gkey)
            vir_acc = tot - get(writer_ctx.interval_snapshots, skey, 0.0)
            writer_ctx.pending_snapshots[skey] = tot
        end
    end
    return (
        virial = vir,
        virial_accumulated = vir_acc,
    )
end

# Per-particle virial sum of a group. The global (reciprocal electrostatic)
# virial has no per-particle decomposition: it is added for groups covering
# every particle, and the value is NaN for strict subgroups (requests for it
# are rejected in `sample_observable`).
function _group_virial(st::SimulationState, filter, n::Integer, accumulated::Bool)
    local_sum = _filter_sum_f64(accumulated ? st.virial_accum : st.virial, st, filter)
    if st.rigid_water !== nothing || st.constraint_clusters !== nothing
        n == length(st.rx) || return NaN
        local_sum += Float64(SimulationCore.constraint_virial_trace(st; accumulated))
    end
    SimulationCore.has_global_virial(st) || return local_sum
    n == length(st.rx) || return NaN
    return local_sum + Float64(SimulationCore.global_virial_trace(st; accumulated=accumulated))
end

# Energies/virials sampled from stale buffers would silently describe earlier
# coordinates; refresh them for the current configuration first.
function _refresh_energies_for!(sim, obs::Observable, fields)
    st = sim.state::SimulationState
    st.energy_valid && return nothing
    fields_sym = collect(Symbol, fields)
    observable_requires_energy(obs, fields_sym) || return nothing
    SimulationCore.ensure_energies!(st)
    return nothing
end

_observable_field_uses_virial(::ThermodynamicObservable, field::Symbol) = field in (:virial, :virial_accumulated)
_observable_field_uses_virial(::VirialObservable, ::Symbol) = true
_observable_field_uses_virial(::Observable, ::Symbol) = false

function _reject_subgroup_global_virial(sim, obs::Observable, fields)
    st = sim.state::SimulationState
    (SimulationCore.has_global_virial(st) || st.rigid_water !== nothing || st.constraint_clusters !== nothing) || return nothing
    hasproperty(obs, :group) || return nothing
    any(field -> _observable_field_uses_virial(obs, field), fields) || return nothing
    filter = _group_filter(sim, getfield(obs, :group))
    _group_count(sim, filter) == length(st.rx) && return nothing
    throw(ArgumentError("Observable $(observable_name(obs)) requests a subgroup virial, but electrostatic or rigid-water virials require a whole-system group. Use all particles or omit the virial fields."))
end

function _collision_pair_labels(sim)
    labels = Symbol[]
    for i in eachindex(sim.system.types)
        for j in i:length(sim.system.types)
            push!(labels, Symbol(string(sim.system.types[i], "_", sim.system.types[j])))
        end
    end
    return labels
end

function _collision_data(sim, ::CollisionObservable,
                         fields=observable_default_fields(CollisionObservable());
                         writer_ctx=nothing)
    st = sim.state
    st === nothing && throw(ArgumentError("CollisionObservable requires a prepared SimulationState."))
    gpu_counts = Int64.(Collisions.collisions_read_counts!(st))
    labels = _collision_pair_labels(sim)
    nc = max(length(gpu_counts), length(labels))
    counts = if writer_ctx === nothing
        gpu_counts
    else
        ledger = _ensure_interval_ledger!(sim)
        base = ledger[:coll_counts]::Vector{Int64}
        tot = Vector{Int64}(undef, nc)
        @inbounds for i in 1:nc
            tot[i] = (i <= length(base) ? base[i] : Int64(0)) + (i <= length(gpu_counts) ? gpu_counts[i] : Int64(0))
        end
        prev = get(writer_ctx.interval_snapshots, :coll_counts, nothing)
        delta = Vector{Int64}(undef, nc)
        @inbounds for i in 1:nc
            delta[i] = tot[i] - (prev !== nothing && i <= length(prev) ? prev[i] : Int64(0))
        end
        writer_ctx.pending_snapshots[:coll_counts] = tot
        delta
    end
    named = Dict{Symbol,Int64}()
    rate_named = Dict{Symbol,Float64}()
    elapsed = writer_ctx === nothing ? _interval_elapsed(sim) : _writer_interval_elapsed(sim, writer_ctx)
    for (idx, label) in pairs(labels)
        count = idx <= length(counts) ? counts[idx] : Int64(0)
        named[label] = count
        rate_named[label] = elapsed > 0 ? count / elapsed : 0.0
    end
    total = Base.sum(counts)
    return (
        counts = total,
        rate = elapsed > 0 ? total / elapsed : 0.0,
        pair_counts = named,
        pair_rates = rate_named,
    )
end

function _msd_data(sim, obs::MSDObservable,
                   fields=observable_default_fields(obs);
                   writer_ctx=nothing)
    st = sim.state
    st === nothing && throw(ArgumentError("MSDObservable requires a prepared SimulationState."))
    ctx = _ensure_observable_context!(sim, obs)
    filter = _group_filter(sim, obs.group)
    count = _group_count(sim, filter)
    count == 0 && throw(ArgumentError("MSDObservable group $(observable_name(obs)) selects no particles."))
    rx, ry, rz = _position_views(st)
    x0, y0, z0 = (_in_slot_order(st, ctx[k]) for k in (:reference_rx, :reference_ry, :reference_rz))
    dr2 = if rz === nothing
        (rx .- x0).^2 .+ (ry .- y0).^2
    else
        (rx .- x0).^2 .+ (ry .- y0).^2 .+ (rz .- z0).^2
    end
    elapsed_steps = st.step - get(ctx, :reference_step, st.step)
    elapsed_time = _workflow_time(sim) - get(ctx, :reference_time, _workflow_time(sim))
    return (
        msd = _filter_sum_f64(dr2, st, filter) / count,
        elapsed_time = elapsed_time,
        elapsed_steps = elapsed_steps,
    )
end

function _vacf_data(sim, obs::VACFObservable,
                    fields=observable_default_fields(obs);
                    writer_ctx=nothing)
    st = sim.state
    st === nothing && throw(ArgumentError("VACFObservable requires a prepared SimulationState."))
    ctx = _ensure_observable_context!(sim, obs)
    filter = _group_filter(sim, obs.group)
    count = _group_count(sim, filter)
    count == 0 && throw(ArgumentError("VACFObservable group $(observable_name(obs)) selects no particles."))
    vx0, vy0, vz0 = (_in_slot_order(st, ctx[k]) for k in (:reference_vx, :reference_vy, :reference_vz))
    corr = if st.vz === nothing
        st.vx .* vx0 .+ st.vy .* vy0
    else
        st.vx .* vx0 .+ st.vy .* vy0 .+ st.vz .* vz0
    end
    elapsed_steps = st.step - get(ctx, :reference_step, st.step)
    elapsed_time = _workflow_time(sim) - get(ctx, :reference_time, _workflow_time(sim))
    return (
        vacf = _filter_sum_f64(corr, st, filter) / count,
        elapsed_time = elapsed_time,
        elapsed_steps = elapsed_steps,
    )
end

_observable_data(sim, obs::ThermodynamicObservable, fields=observable_default_fields(obs); writer_ctx=nothing) =
    _thermodynamic_data(sim, obs, fields; writer_ctx=writer_ctx)
_observable_data(sim, obs::BathExchangeObservable, fields=observable_default_fields(obs); writer_ctx=nothing) =
    _bath_exchange_data(sim, obs, fields; writer_ctx=writer_ctx)
_observable_data(sim, obs::VirialObservable, fields=observable_default_fields(obs); writer_ctx=nothing) =
    _virial_data(sim, obs, fields; writer_ctx=writer_ctx)
_observable_data(sim, obs::CollisionObservable, fields=observable_default_fields(obs); writer_ctx=nothing) =
    _collision_data(sim, obs, fields; writer_ctx=writer_ctx)
_observable_data(sim, obs::MSDObservable, fields=observable_default_fields(obs); writer_ctx=nothing) =
    _msd_data(sim, obs, fields; writer_ctx=writer_ctx)
_observable_data(sim, obs::VACFObservable, fields=observable_default_fields(obs); writer_ctx=nothing) =
    _vacf_data(sim, obs, fields; writer_ctx=writer_ctx)

function _normalize_observable_fields(obs::Observable, fields)
    if fields === nothing
        return collect(observable_default_fields(obs))
    end
    host = Symbol.(collect(fields))
    isempty(host) && throw(ArgumentError("Observable field list must not be empty."))
    return host
end

function sample_observable(sim, obs::Observable; fields=nothing, writer_ctx=nothing)
    sim.state === nothing && throw(ArgumentError("Workflow observables require a prepared SimulationState."))
    selected = _normalize_observable_fields(obs, fields)
    _reject_subgroup_global_virial(sim, obs, selected)
    _refresh_energies_for!(sim, obs, selected)
    data = _observable_data(sim, obs, selected; writer_ctx=writer_ctx)
    values = map(field -> begin
        hasproperty(data, field) || throw(ArgumentError("Observable $(observable_name(obs)) does not provide field $(field)."))
        getproperty(data, field)
    end, selected)
    return NamedTuple{Tuple(selected)}(values)
end
