function _validate_neighbor_arrays(nb::CellListNeighborMatrix, coords...)
    length(coords) == nb.D && all(x -> length(x) == nb.N, coords) ||
        throw(DimensionMismatch("Position components must match the neighbor list particle count and dimension."))
    return nothing
end

# ============================================================================
# Update kernels
# ============================================================================

# Store the coordinates used for the last successful rebuild.
function _kernel_copy_refs_2d!(rx::CuDeviceVector{T}, ry::CuDeviceVector{T},
                               rref_x::CuDeviceVector{T}, rref_y::CuDeviceVector{T}) where {T<:AbstractFloat}
    i = (blockIdx().x-1)*blockDim().x + threadIdx().x
    N = length(rx); if i > N; return; end
    @inbounds begin
        rref_x[i] = rx[i]
        rref_y[i] = ry[i]
    end
    return
end

function _kernel_copy_refs_3d!(rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz::CuDeviceVector{T},
                               rref_x::CuDeviceVector{T}, rref_y::CuDeviceVector{T},
                               rref_z::CuDeviceVector{T}) where {T<:AbstractFloat}
    i = (blockIdx().x-1)*blockDim().x + threadIdx().x
    N = length(rx); if i > N; return; end
    @inbounds begin
        rref_x[i] = rx[i]
        rref_y[i] = ry[i]
        rref_z[i] = rz[i]
    end
    return
end

# Accumulate the squared displacement from the reference coordinates.


# ============================================================================
# Update in place
# ============================================================================

"""
    update_neighbors_inplace!(nbh, rx, ry[, rz]; box, step=0)

Re-bin particles into cells, rebuild the ELL neighbor rows, and record the
reference coordinates used by [`update_needed!`](@ref). Called by `step!`
whenever the accumulated displacement exceeds `skin/2` or when the user forces
an update (e.g. after randomizing the configuration).
"""
function update_neighbors_inplace!(nbh::NeighborMatrix{T},
                                   rx::CuArray{T,1}, ry::CuArray{T,1};
                                   box::Tuple{T,T}, step::Int=0) where {T<:AbstractFloat}
    _validate_neighbor_arrays(nbh, rx, ry)
    nbh.valid = false
    _bin_particles!(nbh, rx, ry, box)
    _finish_rebuild!(nbh, rx, ry, box, step)
    return nbh
end

function update_neighbors_inplace!(nbh::NeighborMatrix{T},
                                   rx::CuArray{T,1}, ry::CuArray{T,1}, rz::CuArray{T,1};
                                   box::Tuple{T,T,T}, step::Int=0) where {T<:AbstractFloat}
    _validate_neighbor_arrays(nbh, rx, ry, rz)
    nbh.valid = false
    _bin_particles!(nbh, rx, ry, rz, box)
    _finish_rebuild!(nbh, rx, ry, rz, box, step)
    return nbh
end

# Rebuild the neighbor rows from an existing binning (`_bin_particles!`) and
# record the reference coordinates. Split out so callers that permute particle
# storage between binning and row construction (spatial reordering) can reuse
# the pipeline.
function _finish_rebuild!(nbh::NeighborMatrix{T},
                          rx::CuArray{T,1}, ry::CuArray{T,1},
                          box::Tuple{T,T}, step::Int) where {T<:AbstractFloat}
    nbh.valid = false
    fill!(nbh.counts, Int32(0))
    halfLx = T(0.5)*box[1]; halfLy = T(0.5)*box[2]
    threads, blocks = _launchdims(Int(nbh.N))
    rl2 = (nbh.cutoff + nbh.skin) * (nbh.cutoff + nbh.skin)
    knei = CUDA.@cuda launch=false _kernel_neighbors2!(rx, ry,
        nbh.neighbors_index, nbh.neighbors_flat, nbh.counts,
        nbh.cell_offsets, nbh.particle_ids_sorted, nbh.cell_of_particle,
        box[1], box[2], halfLx, halfLy,
        nbh.nx, nbh.ny, rl2, nbh.cap)
    knei(rx, ry,
         nbh.neighbors_index, nbh.neighbors_flat, nbh.counts,
         nbh.cell_offsets, nbh.particle_ids_sorted, nbh.cell_of_particle,
         box[1], box[2], halfLx, halfLy,
         nbh.nx, nbh.ny, rl2, nbh.cap; threads, blocks)

    _check_neighbor_capacity!(nbh)
    kcopy = CUDA.@cuda launch=false _kernel_copy_refs_2d!(rx, ry, nbh.rref_x, nbh.rref_y)
    kcopy(rx, ry, nbh.rref_x, nbh.rref_y; threads, blocks)
    nbh.last_build_step = step
    nbh.valid = true
    return nbh
end

function _finish_rebuild!(nbh::NeighborMatrix{T},
                          rx::CuArray{T,1}, ry::CuArray{T,1}, rz::CuArray{T,1},
                          box::Tuple{T,T,T}, step::Int) where {T<:AbstractFloat}
    nbh.valid = false
    fill!(nbh.counts, Int32(0))
    threads, blocks = _launchdims(Int(nbh.N))
    halfLx = T(0.5)*box[1]; halfLy = T(0.5)*box[2]; halfLz = T(0.5)*box[3]
    rl2 = (nbh.cutoff + nbh.skin) * (nbh.cutoff + nbh.skin)
    knei = CUDA.@cuda launch=false _kernel_neighbors3!(rx, ry, rz,
        nbh.neighbors_index, nbh.neighbors_flat, nbh.counts,
        nbh.cell_offsets, nbh.particle_ids_sorted, nbh.cell_of_particle,
        box[1], box[2], box[3],
        halfLx, halfLy, halfLz,
        nbh.nx, nbh.ny, nbh.nz, rl2, nbh.cap)
    knei(rx, ry, rz,
         nbh.neighbors_index, nbh.neighbors_flat, nbh.counts,
         nbh.cell_offsets, nbh.particle_ids_sorted, nbh.cell_of_particle,
         box[1], box[2], box[3],
         halfLx, halfLy, halfLz,
         nbh.nx, nbh.ny, nbh.nz, rl2, nbh.cap; threads, blocks)

    if nbh.rref_z === nothing
        nbh.rref_z = CUDA.CuArray{T}(undef, Int(nbh.N))
    end
    _check_neighbor_capacity!(nbh)
    kcopy = CUDA.@cuda launch=false _kernel_copy_refs_3d!(rx, ry, rz, nbh.rref_x, nbh.rref_y, nbh.rref_z::CuArray{T,1})
    kcopy(rx, ry, rz, nbh.rref_x, nbh.rref_y, nbh.rref_z::CuArray{T,1}; threads, blocks)
    nbh.last_build_step = step
    nbh.valid = true
    return nbh
end

function update_neighbors_inplace!(nbh::StencilNeighborMatrix{T},
                                   rx::CuArray{T,1}, ry::CuArray{T,1};
                                   box::Tuple{T,T}, step::Int=0) where {T<:AbstractFloat}
    _validate_neighbor_arrays(nbh, rx, ry)
    nbh.valid = false
    _bin_particles!(nbh, rx, ry, box)
    nbh.valid = false
    fill!(nbh.counts, Int32(0))
    threads, blocks = _launchdims(Int(nbh.N))
    halfLx = T(0.5)*box[1]; halfLy = T(0.5)*box[2]
    knei = CUDA.@cuda launch=false _kernel_neighbors_stencil2!(rx, ry,
        nbh.rlist, nbh.rlist2,
        nbh.neighbors_index, nbh.neighbors_flat, nbh.counts,
        nbh.cell_offsets, nbh.particle_ids_sorted,
        box[1], box[2], halfLx, halfLy,
        nbh.nx, nbh.ny, nbh.cell_size, nbh.cap)
    knei(rx, ry,
         nbh.rlist, nbh.rlist2,
         nbh.neighbors_index, nbh.neighbors_flat, nbh.counts,
         nbh.cell_offsets, nbh.particle_ids_sorted,
         box[1], box[2], halfLx, halfLy,
         nbh.nx, nbh.ny, nbh.cell_size, nbh.cap; threads, blocks)

    _check_neighbor_capacity!(nbh)
    kcopy = CUDA.@cuda launch=false _kernel_copy_refs_2d!(rx, ry, nbh.rref_x, nbh.rref_y)
    kcopy(rx, ry, nbh.rref_x, nbh.rref_y; threads, blocks)
    nbh.last_build_step = step
    nbh.valid = true
    return nbh
end

function update_neighbors_inplace!(nbh::StencilNeighborMatrix{T},
                                   rx::CuArray{T,1}, ry::CuArray{T,1}, rz::CuArray{T,1};
                                   box::Tuple{T,T,T}, step::Int=0) where {T<:AbstractFloat}
    _validate_neighbor_arrays(nbh, rx, ry, rz)
    nbh.valid = false
    _bin_particles!(nbh, rx, ry, rz, box)
    nbh.valid = false
    fill!(nbh.counts, Int32(0))
    threads, blocks = _launchdims(Int(nbh.N))
    halfLx = T(0.5)*box[1]; halfLy = T(0.5)*box[2]; halfLz = T(0.5)*box[3]
    knei = CUDA.@cuda launch=false _kernel_neighbors_stencil3!(rx, ry, rz,
        nbh.rlist, nbh.rlist2,
        nbh.neighbors_index, nbh.neighbors_flat, nbh.counts,
        nbh.cell_offsets, nbh.particle_ids_sorted,
        box[1], box[2], box[3], halfLx, halfLy, halfLz,
        nbh.nx, nbh.ny, nbh.nz, nbh.cell_size, nbh.cap)
    knei(rx, ry, rz,
         nbh.rlist, nbh.rlist2,
         nbh.neighbors_index, nbh.neighbors_flat, nbh.counts,
         nbh.cell_offsets, nbh.particle_ids_sorted,
         box[1], box[2], box[3], halfLx, halfLy, halfLz,
         nbh.nx, nbh.ny, nbh.nz, nbh.cell_size, nbh.cap; threads, blocks)

    if nbh.rref_z === nothing
        nbh.rref_z = CUDA.CuArray{T}(undef, Int(nbh.N))
    end
    _check_neighbor_capacity!(nbh)
    kcopy = CUDA.@cuda launch=false _kernel_copy_refs_3d!(rx, ry, rz, nbh.rref_x, nbh.rref_y, nbh.rref_z::CuArray{T,1})
    kcopy(rx, ry, rz, nbh.rref_x, nbh.rref_y, nbh.rref_z::CuArray{T,1}; threads, blocks)
    nbh.last_build_step = step
    nbh.valid = true
    return nbh
end

# ============================================================================
# Update needed? logic
# ============================================================================

# All 256 threads participate, including threads beyond the particle count.
# Two-stage warp-shuffle reduction (1 sync_threads instead of 8).
@inline function _warp_max_val(v::T) where {T}
    v = max(v, CUDA.shfl_down_sync(0xffffffff, v, UInt32(16)))
    v = max(v, CUDA.shfl_down_sync(0xffffffff, v, UInt32(8)))
    v = max(v, CUDA.shfl_down_sync(0xffffffff, v, UInt32(4)))
    v = max(v, CUDA.shfl_down_sync(0xffffffff, v, UInt32(2)))
    v = max(v, CUDA.shfl_down_sync(0xffffffff, v, UInt32(1)))
    return v
end

@inline function _displacement_block_max(value::T) where {T}
    partial = CUDA.CuStaticSharedArray(T, 8)
    tid = threadIdx().x - Int32(1)
    lane = tid & Int32(31)
    wid = tid >> Int32(5)
    v = _warp_max_val(value)
    if lane == Int32(0)
        @inbounds partial[wid + Int32(1)] = v
    end
    sync_threads()
    if wid == Int32(0)
        w = lane < Int32(8) ? (@inbounds partial[lane + Int32(1)]) : zero(T)
        w = max(w, CUDA.shfl_down_sync(0xffffffff, w, UInt32(4)))
        w = max(w, CUDA.shfl_down_sync(0xffffffff, w, UInt32(2)))
        w = max(w, CUDA.shfl_down_sync(0xffffffff, w, UInt32(1)))
        if lane == Int32(0)
            @inbounds partial[1] = w
        end
    end
    sync_threads()
    @inbounds return partial[1]
end

function _displacement_partial_kernel!(scratch::CuDeviceVector{T}, coords, refs,
                                       box::NTuple{D,T}) where {D,T}
    i = (blockIdx().x - 1)*blockDim().x + threadIdx().x
    value = zero(T)
    if i <= length(coords[1])
        @inbounds begin
            Tr = eltype(coords[1])
            L1 = Tr(box[1]); L2 = Tr(box[2])
            dx = T(mic_fast(coords[1][i] - Tr(refs[1][i]), Tr(0.5)*L1, L1))
            dy = T(mic_fast(coords[2][i] - Tr(refs[2][i]), Tr(0.5)*L2, L2))
            if D == 3
                L3 = Tr(box[3])
                dz = T(mic_fast(coords[3][i] - Tr(refs[3][i]), Tr(0.5)*L3, L3))
                value = muladd(dx, dx, muladd(dy, dy, dz*dz))
            else
                value = muladd(dx, dx, dy*dy)
            end
        end
    end
    largest = _displacement_block_max(value)
    if threadIdx().x == 1
        @inbounds scratch[blockIdx().x] = largest
    end
    return
end

function _displacement_finish_kernel!(scratch::CuDeviceVector{T}, count::Int32) where {T}
    value = zero(T)
    i = threadIdx().x
    while i <= count
        @inbounds value = max(value, scratch[i])
        i += blockDim().x
    end
    # The block barrier in the reduction ensures every input has been read
    # before thread 1 overwrites scratch[1] with the final result.
    largest = _displacement_block_max(value)
    if threadIdx().x == 1
        @inbounds scratch[1] = largest
    end
    return
end

function _max_displacement2!(scratch::CuArray{T,1}, coords::Tuple, refs::Tuple,
                              box::NTuple{D,T}) where {D,T}
    blocks = cld(length(coords[1]), 256)
    CUDA.@cuda threads=256 blocks=blocks _displacement_partial_kernel!(scratch, coords, refs, box)
    if blocks > 1
        CUDA.@cuda threads=256 blocks=1 _displacement_finish_kernel!(scratch, Int32(blocks))
    end
    # Reuse the neighbor workspace rather than allocating reduction outputs
    # and partials every force evaluation. The scalar transfer is still needed
    # for the host's rebuild decision, with no weakening of list coverage.
    return CUDA.@allowscalar scratch[1]
end

"""
    update_needed!(nbh, rx, ry[, rz]; skin, Lx, Ly[, Lz], step)

Check whether the maximum displacement since the last rebuild exceeds
`skin/2`, or whether the adaptive rebuild interval (`target_interval`) has
elapsed. Simulation force evaluation checks the actual force-time coordinates,
including temporary midpoint positions. The step-boundary maintenance check is
also controlled by `neigh_interval`; it cannot disable force-time safety checks.
"""
function update_needed!(nbh::CellListNeighborMatrix{T}, rx::CuArray{T,1}, ry::CuArray{T,1};
                        skin::Real, Lx::T, Ly::T, step::Int) where {T<:AbstractFloat}
    nbh.valid || return true
    max_dr2 = _max_displacement2!(nbh.dr2, (rx, ry), (nbh.rref_x, nbh.rref_y), (Lx, Ly))
    threshold = T(0.25) * T(skin) * T(skin)
    rebuild_needed = (max_dr2 > threshold) || ((step - nbh.last_build_step) >= nbh.target_interval)
    if rebuild_needed
        if max_dr2 > threshold
            nbh.target_interval = max(5, Int(round(T(0.9) * nbh.target_interval)))
        elseif max_dr2 < T(0.1) * threshold
            nbh.target_interval = min(100, Int(round(T(1.1) * nbh.target_interval)))
        end
    end
    return rebuild_needed
end

function update_needed!(nbh::CellListNeighborMatrix{T}, rx::CuArray{T,1}, ry::CuArray{T,1}, rz::CuArray{T,1};
                        skin::Real, Lx::T, Ly::T, Lz::T, step::Int) where {T<:AbstractFloat}
    nbh.valid || return true
    max_dr2 = _max_displacement2!(nbh.dr2, (rx, ry, rz),
                                 (nbh.rref_x, nbh.rref_y, nbh.rref_z::CuArray{T,1}), (Lx, Ly, Lz))
    threshold = T(0.25) * T(skin) * T(skin)
    rebuild_needed = (max_dr2 > threshold) || ((step - nbh.last_build_step) >= nbh.target_interval)
    if rebuild_needed
        if max_dr2 > threshold
            nbh.target_interval = max(5, Int(round(T(0.9) * nbh.target_interval)))
        elseif max_dr2 < T(0.1) * threshold
            nbh.target_interval = min(100, Int(round(T(1.1) * nbh.target_interval)))
        end
    end
    return rebuild_needed
end
