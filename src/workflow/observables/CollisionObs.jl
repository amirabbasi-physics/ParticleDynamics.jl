"""
    CollisionObservable(; name=:collisions)

Compute collision counts and rates for the simulation.
"""
@kwdef struct CollisionObservable <: Observable
    name::Symbol = :collisions
end

observable_default_fields(::CollisionObservable) = (:counts, :rate, :pair_counts, :pair_rates)
_observable_field_is_interval(::CollisionObservable, ::Symbol) = true

function _prepare_observable!(sim, ::CollisionObservable, ctx::Dict{Symbol,Any})
    st = sim.state
    st === nothing && return ctx
    if !st.coll_enabled
        Collisions.enable_collision_counting!(st; ntypes=length(sim.system.types))
    end
    compiled = get(sim.metadata, :compiled_forces, nothing)
    if compiled isa CompiledForces && haskey(compiled.metadata, :cutoff_pair)
        Collisions.set_collision_pair_cutoffs!(st, compiled.metadata[:cutoff_pair])
    end
    return ctx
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

function _collision_data(sim, obs::CollisionObservable,
                         fields=observable_default_fields(obs);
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

_observable_data(sim, obs::CollisionObservable, fields=observable_default_fields(obs); writer_ctx=nothing) =
    _collision_data(sim, obs, fields; writer_ctx=writer_ctx)
