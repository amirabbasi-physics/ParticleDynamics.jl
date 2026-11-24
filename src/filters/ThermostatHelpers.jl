# -----------------------------------------------------------------------------
# Shared multi-bath thermostat helpers (bath validation, DOF dirty flags,
# particle-bath buffer management, and GPU companion buffer allocation).
# -----------------------------------------------------------------------------

function _thermostat_ensure_particle_bath_buffer!(ws, N::Int)
    if length(ws.particle_bath_id) != N
        ws.particle_bath_id = CUDA.fill(Int32(1), N)
        ws.kinetic_initialized = false
        ws.dof_dirty = true
    end
    return ws.particle_bath_id
end

function _thermostat_selected_baths(spec, st::SimulationState, filter::Filter)
    idx = resolve_gpu(filter, st)
    length(idx) == 0 && return Int[]
    _thermostat_ensure_particle_bath_buffer!(spec.workspace, length(st.rx))
    selected = gather(spec.workspace.particle_bath_id, idx)
    return unique(Int.(selected))
end

function _thermostat_assign_bath_ids!(ws,
                                      st::SimulationState,
                                      pairs::Tuple{Vararg{Pair{<:Filter,<:Integer}}},
                                      nbaths::Int,
                                      label::AbstractString)
    fill!(ws.particle_bath_id, Int32(0))
    for (f, bath_id) in pairs
        0 <= bath_id <= nbaths ||
            throw(ArgumentError("$(label) bath id $(bath_id) out of range 0:$(nbaths)."))
        idx = resolve_gpu(f, st)
        assign_scalar!(ws.particle_bath_id, idx, Int32(bath_id))
    end
    return ws.particle_bath_id
end

function _thermostat_assign_temperature_partition!(spec,
                                                   st::SimulationState,
                                                   pairs::Tuple{Vararg{Pair{<:Filter,<:Real}}},
                                                   ::Type{T},
                                                   label::AbstractString) where {T<:AbstractFloat}
    nbaths = length(pairs)
    ws = spec.workspace
    fill!(ws.particle_bath_id, Int32(0))

    @inbounds for b in 1:nbaths
        Tb = T(pairs[b].second)
        Tb > zero(T) || throw(ArgumentError("$(label) target temperature for bath $(b) must be > 0."))
        spec.params.target_temperature[b] = Tb
    end

    @inbounds for b in 1:nbaths
        f = pairs[b].first
        idx = resolve_gpu(f, st)
        assign_scalar!(ws.particle_bath_id, idx, Int32(b))
    end

    n_unassigned = Int(CUDA.sum(Int32.(ws.particle_bath_id .== Int32(0))))
    n_unassigned == 0 ||
        throw(ArgumentError("$(label) temperature assignment left $(n_unassigned) particles unassigned. Provide a complete filter partition."))
    return ws
end

function _thermostat_dual_zeros(::Type{T}, dims...) where {T<:AbstractFloat}
    a = CUDA.zeros(T, dims...)
    return a, (T === Float64 ? a : CUDA.zeros(Float64, dims...))
end

function _thermostat_dual_fill(::Type{T}, val, n::Int) where {T<:AbstractFloat}
    a = CUDA.fill(T(val), n)
    return a, (T === Float64 ? a : CUDA.fill(Float64(val), n))
end

function _thermostat_resize_host_params!(target::Vector{T}, tau::Vector{T}, nbaths::Int) where {T<:AbstractFloat}
    old_nbaths = length(target)
    new_target = Vector{T}(undef, nbaths)
    new_tau = Vector{T}(undef, nbaths)
    @inbounds for b in 1:nbaths
        src = min(b, old_nbaths)
        new_target[b] = target[src]
        new_tau[b] = tau[src]
    end
    return new_target, new_tau
end
