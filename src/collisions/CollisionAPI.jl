# -----------------------------------------------------------------------------
# Public collision-counting API and Simulation.step! integration hooks.
# -----------------------------------------------------------------------------

"""
    enable_collision_counting!(st; ntypes=nothing, bins=:all_pairs)

Attach GPU buffers that count contact-entry events (pairs whose separation
crosses below the collision cutoff). With `ntypes=2`, a two-temperature run
logs `cold/cold`, `cold/hot`, and `hot/hot` encounters.

# Arguments
- `ntypes`: Number of particle types; defaults to `maximum(Array(st.typeid))`.
- `bins`: Currently only `:all_pairs`, which bins every unordered type pair.

# Examples
```julia
enable_collision_counting!(st; ntypes=2, bins=:all_pairs)
vv = velocityverlet(st; gamma=gamma, temperature=temperature, dt=dt)
for _ in 1:1_000_000
    step!(st, vv, dt; compute_energy=false)
end
counts = collisions_read_counts!(st) ./ (dt * 1_000_000)
```
"""
function enable_collision_counting!(st; ntypes::Union{Nothing,Int}=nothing, bins::Symbol=:all_pairs)
    nt = if ntypes === nothing
        tid_host = Vector{Int32}(undef, length(st.typeid))
        copyto!(tid_host, st.typeid)
        CUDA.synchronize()
        maximum(tid_host)
    else
        ntypes
    end
    @assert bins == :all_pairs "Only bins=:all_pairs is implemented in this version"

    # Build bin LUT (nt x nt), -1 = ignore. Assign bins for unordered pairs (i<=j)
    lut_h = fill(Int32(-1), nt, nt)
    bin = Int32(0)
    for i in 1:nt
        for j in i:nt
            lut_h[i, j] = bin
            lut_h[j, i] = bin
            bin += 1
        end
    end
    nbins = Int(bin)
    st.coll_bins = CuArray(lut_h)
    st.coll_counts = CUDA.fill(Int64(0), nbins)

    if st.nonbonded_backend === :cluster
        # Cluster backend: the device engine keeps the contact rows and sizes and
        # initializes their flags from this snapshot at its first rebuild.
        st.coll_prev = nothing
        st.coll_enabled = true
        _snapshot_collision_positions!(st)
        return st
    end
    # Allocate contact_prev with current neighbor capacity
    neighbors_flat = _collision_neighbor_matrix(st.nbh).neighbors_flat
    st.coll_prev = CUDA.fill(UInt8(0), length(neighbors_flat))
    st.coll_enabled = true

    # Initialize contact_prev with current contacts so that the first counted step
    # does not register pre-existing overlaps as entries.
    _collisions_reinit_on_rebuild!(st)
    return st
end

@inline function _collision_neighbor_matrix(nb::NeighborLists.CellListNeighborMatrix)
    NeighborLists.require_valid_neighbors(nb)
    return nb
end
function _collision_neighbor_matrix(nb)
    throw(ArgumentError("Collision counting requires a neighbor-list-backed simulation state; got $(typeof(nb))."))
end

"""
    disable_collision_counting!(st)

Tear down all collision-counting buffers.
"""
function disable_collision_counting!(st)
    st.coll_enabled = false
    st.coll_prev = nothing
    st.coll_counts = nothing
    st.coll_bins = nothing
    st.coll_ref_x = st.coll_ref_y = st.coll_ref_z = nothing
    return st
end

"""
    collisions_reset_counts!(st)

Clear the histogram without reinitializing the contact state. Handy after a
warmup period.
"""
function collisions_reset_counts!(st)
    if st.coll_enabled && st.coll_counts !== nothing
        fill!(st.coll_counts, 0)
    end
    return nothing
end

"""
    collisions_read_counts!(st) -> Vector{Int64}

Copy device counters to host. The vector ordering matches the bin assignment
printed by `enable_collision_counting!` (unordered type pairs).
"""
function collisions_read_counts!(st)
    if !st.coll_enabled || st.coll_counts === nothing
        return Int64[]
    end
    host = Vector{Int64}(undef, length(st.coll_counts))
    copyto!(host, st.coll_counts)
    CUDA.synchronize()
    return host
end

"""
    set_collision_pair_cutoffs!(st, rcut_pair)

Override the contact cutoff used for counting with an `ntypes×ntypes` matrix.
Each entry stores the distance (not squared).
"""
function set_collision_pair_cutoffs!(st, rcut_pair::AbstractMatrix{<:Real})
    T = eltype(st.rx)
    st.rcut_pair = CuArray(T.(rcut_pair))  # store distances; kernels square internally
    # Contact flags were initialized with the previous cutoff; without this a pair
    # flagged "in contact" under the old cutoff would not count when it enters the
    # new one (missed entries until the next neighbor rebuild).
    st.coll_enabled && _collisions_reinit_on_rebuild!(st)
    return st
end

# Hooks called from Simulation.step! -----------------------------------------

"""Re-snapshot the contact reference positions (cell changes, restored trials, minimization)."""
_collisions_snapshot!(st) = (st.coll_enabled && _snapshot_collision_positions!(st); nothing)

function _snapshot_collision_positions!(st)
    if st.coll_ref_x === nothing
        st.coll_ref_x = similar(st.rx)
        st.coll_ref_y = similar(st.ry)
        st.coll_ref_z = st.rz === nothing ? nothing : similar(st.rz)
    end
    copyto!(st.coll_ref_x, st.rx)
    copyto!(st.coll_ref_y, st.ry)
    st.rz === nothing || copyto!(st.coll_ref_z, st.rz)
    return nothing
end

"""
Called when the neighbor list is rebuilt. Resizes and reinitializes
`coll_prev` to reflect current contacts by default. Internal force-time rebuilds
use `preserve_history=true` to reconstruct rows from the last sampled physical
coordinates, retaining entry events even when a previously absent pair enters.
"""
function _collisions_reinit_on_rebuild!(st; preserve_history::Bool=false)
    T = eltype(st.rx)
    st.coll_enabled || return
    st.nonbonded_backend === :cluster && return   # contact rows live in the device engine
    nb = _collision_neighbor_matrix(st.nbh)
    if !preserve_history || st.coll_ref_x === nothing
        _snapshot_collision_positions!(st)
    end
    rx, ry, rz = st.coll_ref_x, st.coll_ref_y, st.coll_ref_z
    # Ensure coll_prev matches neighbors_flat length
    if (st.coll_prev === nothing) || (length(st.coll_prev) != length(nb.neighbors_flat))
        st.coll_prev = CUDA.fill(UInt8(0), length(nb.neighbors_flat))
    else
        fill!(st.coll_prev, 0)
    end
    # Initialize new rows at the last sampled physical contact coordinates.
    N = length(rx)
    N == 0 && return nothing
    threads = min(256, N)
    blocks = cld(N, threads)
    if rz === nothing
        Lx, Ly = st.box2[1], st.box2[2]
        if st.rcut_pair === nothing
            cutoff2 = T(st.pair_lj.rcut) * T(st.pair_lj.rcut)
            k = CUDA.@cuda launch=false _init_prev2!(rx, ry, nb.neighbors_index, nb.neighbors_flat, nb.counts, st.coll_prev, cutoff2, Lx, Ly)
            k(rx, ry, nb.neighbors_index, nb.neighbors_flat, nb.counts, st.coll_prev, cutoff2, Lx, Ly; threads, blocks)
        else
            k = CUDA.@cuda launch=false _init_prev2_pair!(rx, ry, st.typeid, nb.neighbors_index, nb.neighbors_flat, nb.counts, st.coll_prev, st.rcut_pair, Lx, Ly)
            k(rx, ry, st.typeid, nb.neighbors_index, nb.neighbors_flat, nb.counts, st.coll_prev, st.rcut_pair, Lx, Ly; threads, blocks)
        end
    else
        Lx, Ly, Lz = st.box3[1], st.box3[2], st.box3[3]
        if st.rcut_pair === nothing
            cutoff2 = T(st.pair_lj.rcut) * T(st.pair_lj.rcut)
            k = CUDA.@cuda launch=false _init_prev3!(rx, ry, rz, nb.neighbors_index, nb.neighbors_flat, nb.counts, st.coll_prev, cutoff2, Lx, Ly, Lz)
            k(rx, ry, rz, nb.neighbors_index, nb.neighbors_flat, nb.counts, st.coll_prev, cutoff2, Lx, Ly, Lz; threads, blocks)
        else
            k = CUDA.@cuda launch=false _init_prev3_pair!(rx, ry, rz, st.typeid, nb.neighbors_index, nb.neighbors_flat, nb.counts, st.coll_prev, st.rcut_pair, Lx, Ly, Lz)
            k(rx, ry, rz, st.typeid, nb.neighbors_index, nb.neighbors_flat, nb.counts, st.coll_prev, st.rcut_pair, Lx, Ly, Lz; threads, blocks)
        end
    end
    return nothing
end

"""
Called after a physical position stage and any required neighbor rebuild. Split
integrators can sample more than once per step; temporary midpoint force probes
are not samples. Detects entry events and increments per-bin counters.
"""
function _collisions_update_after_positions!(st)
    T = eltype(st.rx)
    st.coll_enabled || return
    st.nonbonded_backend === :cluster &&
        throw(ArgumentError("Collision counting on the cluster backend runs on the device engine (step! with a supported integrator)"))
    nb = _collision_neighbor_matrix(st.nbh)
    N = length(st.rx)
    N == 0 && return nothing
    threads = min(256, N)
    blocks = cld(N, threads)
    has_bonds = st.bonds !== nothing
    if st.rz === nothing
        Lx, Ly = st.box2[1], st.box2[2]
        if st.rcut_pair === nothing
            cutoff2 = T(st.pair_lj.rcut) * T(st.pair_lj.rcut)
            if has_bonds
                k = CUDA.@cuda launch=false _events2_excl!(st.rx, st.ry, st.typeid, nb.neighbors_index, nb.neighbors_flat, nb.counts,
                    st.coll_prev, st.bonds.index, st.bonds.flat, st.bonds.counts, st.coll_bins, st.coll_counts, cutoff2, Lx, Ly)
                k(st.rx, st.ry, st.typeid, nb.neighbors_index, nb.neighbors_flat, nb.counts,
                  st.coll_prev, st.bonds.index, st.bonds.flat, st.bonds.counts, st.coll_bins, st.coll_counts, cutoff2, Lx, Ly; threads, blocks)
            else
                k = CUDA.@cuda launch=false _events2!(st.rx, st.ry, st.typeid, nb.neighbors_index, nb.neighbors_flat, nb.counts,
                    st.coll_prev, st.coll_bins, st.coll_counts, cutoff2, Lx, Ly)
                k(st.rx, st.ry, st.typeid, nb.neighbors_index, nb.neighbors_flat, nb.counts,
                  st.coll_prev, st.coll_bins, st.coll_counts, cutoff2, Lx, Ly; threads, blocks)
            end
        else
            if has_bonds
                k = CUDA.@cuda launch=false _events2_pair_excl!(st.rx, st.ry, st.typeid, nb.neighbors_index, nb.neighbors_flat, nb.counts,
                    st.coll_prev, st.bonds.index, st.bonds.flat, st.bonds.counts, st.coll_bins, st.coll_counts, st.rcut_pair, Lx, Ly)
                k(st.rx, st.ry, st.typeid, nb.neighbors_index, nb.neighbors_flat, nb.counts,
                  st.coll_prev, st.bonds.index, st.bonds.flat, st.bonds.counts, st.coll_bins, st.coll_counts, st.rcut_pair, Lx, Ly; threads, blocks)
            else
                k = CUDA.@cuda launch=false _events2_pair!(st.rx, st.ry, st.typeid, nb.neighbors_index, nb.neighbors_flat, nb.counts,
                    st.coll_prev, st.coll_bins, st.coll_counts, st.rcut_pair, Lx, Ly)
                k(st.rx, st.ry, st.typeid, nb.neighbors_index, nb.neighbors_flat, nb.counts,
                  st.coll_prev, st.coll_bins, st.coll_counts, st.rcut_pair, Lx, Ly; threads, blocks)
            end
        end
    else
        Lx, Ly, Lz = st.box3[1], st.box3[2], st.box3[3]
        if st.rcut_pair === nothing
            cutoff2 = T(st.pair_lj.rcut) * T(st.pair_lj.rcut)
            if has_bonds
                k = CUDA.@cuda launch=false _events3_excl!(st.rx, st.ry, st.rz, st.typeid, nb.neighbors_index, nb.neighbors_flat, nb.counts,
                    st.coll_prev, st.bonds.index, st.bonds.flat, st.bonds.counts, st.coll_bins, st.coll_counts, cutoff2, Lx, Ly, Lz)
                k(st.rx, st.ry, st.rz, st.typeid, nb.neighbors_index, nb.neighbors_flat, nb.counts,
                  st.coll_prev, st.bonds.index, st.bonds.flat, st.bonds.counts, st.coll_bins, st.coll_counts, cutoff2, Lx, Ly, Lz; threads, blocks)
            else
                k = CUDA.@cuda launch=false _events3!(st.rx, st.ry, st.rz, st.typeid, nb.neighbors_index, nb.neighbors_flat, nb.counts,
                    st.coll_prev, st.coll_bins, st.coll_counts, cutoff2, Lx, Ly, Lz)
                k(st.rx, st.ry, st.rz, st.typeid, nb.neighbors_index, nb.neighbors_flat, nb.counts,
                  st.coll_prev, st.coll_bins, st.coll_counts, cutoff2, Lx, Ly, Lz; threads, blocks)
            end
        else
            if has_bonds
                k = CUDA.@cuda launch=false _events3_pair_excl!(st.rx, st.ry, st.rz, st.typeid, nb.neighbors_index, nb.neighbors_flat, nb.counts,
                    st.coll_prev, st.bonds.index, st.bonds.flat, st.bonds.counts, st.coll_bins, st.coll_counts, st.rcut_pair, Lx, Ly, Lz)
                k(st.rx, st.ry, st.rz, st.typeid, nb.neighbors_index, nb.neighbors_flat, nb.counts,
                  st.coll_prev, st.bonds.index, st.bonds.flat, st.bonds.counts, st.coll_bins, st.coll_counts, st.rcut_pair, Lx, Ly, Lz; threads, blocks)
            else
                k = CUDA.@cuda launch=false _events3_pair!(st.rx, st.ry, st.rz, st.typeid, nb.neighbors_index, nb.neighbors_flat, nb.counts,
                    st.coll_prev, st.coll_bins, st.coll_counts, st.rcut_pair, Lx, Ly, Lz)
                k(st.rx, st.ry, st.rz, st.typeid, nb.neighbors_index, nb.neighbors_flat, nb.counts,
                  st.coll_prev, st.coll_bins, st.coll_counts, st.rcut_pair, Lx, Ly, Lz; threads, blocks)
            end
        end
    end
    _snapshot_collision_positions!(st)
    return nothing
end
