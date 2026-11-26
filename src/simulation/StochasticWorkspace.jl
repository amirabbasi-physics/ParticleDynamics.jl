"""
    StochasticWorkspace{T}

Integrator-local scratch buffers for stochastic updates (optional OU state and
parameter version). These buffers are carried by integrator specs so the shared
step engine remains integrator-agnostic.
"""
mutable struct StochasticWorkspace{T<:AbstractFloat}
    ou_x::Union{Nothing,CuArray{T,2}}
    ou_y::Union{Nothing,CuArray{T,2}}
    ou_z::Union{Nothing,CuArray{T,2}}
    param_version::UInt64
end

StochasticWorkspace{T}(ou_x::Union{Nothing,CuArray{T,2}}, ou_y::Union{Nothing,CuArray{T,2}},
                       ou_z::Union{Nothing,CuArray{T,2}}) where {T<:AbstractFloat} =
    StochasticWorkspace{T}(ou_x, ou_y, ou_z, UInt64(0))

"""
    _empty_workspace(T)

Construct an empty stochastic workspace used by compatibility constructors
that receive parameter objects without a simulation state.
"""
function _empty_workspace(::Type{T}) where {T<:AbstractFloat}
    return StochasticWorkspace{T}(nothing, nothing, nothing, UInt64(0))
end
