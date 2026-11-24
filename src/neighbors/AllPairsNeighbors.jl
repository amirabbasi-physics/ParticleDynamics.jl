# ============================================================================
# All-pairs "neighbor list" (sentinel for O(N^2) interactions)
# ============================================================================

"""
AllPairsNeighborMatrix

Lightweight sentinel type indicating that all-to-all interactions should be
computed (no neighbor list), using periodic MIC and excluding i==j.

Fields are kept minimal but include `skin` so existing calls that read
`st.nbh.skin` continue to work without changes. Useful for validating a force
path without a cell list.
"""
struct AllPairsNeighborMatrix{T<:AbstractFloat} <: AbstractNeighborMatrix
    skin::T
    N::Int32
    D::Int32
end

@inline require_valid_neighbors(::AllPairsNeighborMatrix) = nothing

"""
    build_neighbors_allpairs!(rx, ry[ , rz]; box, cutoff, cap, skin)

Construct an `AllPairsNeighborMatrix` sentinel. Arguments mirror the dense
builders to keep call-sites uniform.
"""
function _validate_allpairs_args(N::Int, box::NTuple{D,T}, cutoff::T, skin::T) where {D,T<:AbstractFloat}
    0 <= N < typemax(Int32) || throw(ArgumentError("All-pairs neighbor list requires 0 <= N < typemax(Int32); got N=$(N)."))
    all(x -> isfinite(x) && x > zero(T), box) ||
        throw(ArgumentError("All-pairs neighbor box lengths must be finite and positive; got box=$(box)."))
    isfinite(cutoff) && cutoff >= zero(T) ||
        throw(ArgumentError("All-pairs neighbor cutoff must be finite and nonnegative; got cutoff=$(cutoff)."))
    isfinite(skin) && skin >= zero(T) ||
        throw(ArgumentError("All-pairs neighbor skin must be finite and nonnegative; got skin=$(skin)."))
    minimum(box) >= T(2) * cutoff ||
        throw(ArgumentError("All-pairs neighbor list requires minimum(box) >= 2 * cutoff for minimum-image convention; got cutoff=$(cutoff) for box=$(box)."))
    return nothing
end

function build_neighbors_allpairs!(rx::CuArray{T,1}, ry::CuArray{T,1};
                                   box::NTuple{2,T}, cutoff::T, cap::Int32, skin::T) where {T<:AbstractFloat}
    N = length(rx)
    length(ry) == N || throw(DimensionMismatch("Coordinate arrays rx and ry must have equal length."))
    _validate_allpairs_args(N, box, cutoff, skin)
    return AllPairsNeighborMatrix{T}(skin, Int32(N), Int32(2))
end

function build_neighbors_allpairs!(rx::CuArray{T,1}, ry::CuArray{T,1}, rz::CuArray{T,1};
                                   box::NTuple{3,T}, cutoff::T, cap::Int32, skin::T) where {T<:AbstractFloat}
    N = length(rx)
    (length(ry) == N && length(rz) == N) ||
        throw(DimensionMismatch("Coordinate arrays rx, ry, and rz must have equal length."))
    _validate_allpairs_args(N, box, cutoff, skin)
    return AllPairsNeighborMatrix{T}(skin, Int32(N), Int32(3))
end

# No-op update hooks so existing NL maintenance code paths remain valid
function update_neighbors_inplace!(nbh::AllPairsNeighborMatrix{T}, args...; kwargs...) where {T<:AbstractFloat}
    return nbh
end

function update_needed!(nbh::AllPairsNeighborMatrix{T}, args...; kwargs...) where {T<:AbstractFloat}
    return false
end
