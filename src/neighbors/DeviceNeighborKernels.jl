# =========================
#   Device-Resident ELL Kernels & Pipeline Launchers
# =========================

# The predicate is uniform across the grid and cannot change during a launch.
# Wrapped kernels may safely contain block barriers. Kernel boundaries provide
# the global ordering; never write the predicate from one of these consumers.
function _device_if_requested!(state, f::F, args...) where {F}
    if _device_rebuild_requested(state)
        # Call-site inlining keeps CuDeviceArray descriptors in kernel
        # parameters instead of copying them to a per-thread local stack.
        @inline f(args...)
    end
    return
end

function _device_if_valid!(state, f::F, args...) where {F}
    if _device_list_valid(state)
        @inline f(args...)
    end
    return
end

# `_device_if_valid!` that also advances the device step counter (block 1, thread 1, after its own
# work), for the last kernel of a step: no separate one-thread launch. The wrapped kernel must not
# read the step counter (other blocks may run after the increment).
function _device_if_valid_advance!(state, f::F, args...) where {F}
    if _device_list_valid(state)
        @inline f(args...)
        (blockIdx().x == 1 && threadIdx().x == 1) && (@inbounds state[DN_STEP] += 1)
    end
    return
end

function _device_displacement_kernel!(scratch::CuDeviceVector{T}, state, coords::NTuple{D},
                                      refs, box) where {T,D}
    box = _boxlen(box, Val(D))
    @inbounds state[DN_ERROR] != 0 && return
    i = (blockIdx().x-1)*blockDim().x + threadIdx().x
    value = zero(T)
    if i <= length(coords[1])
        @inbounds begin
            valid = state[DN_VALID] != 0
            # Match the existing nested muladd order, including threshold ties.
            Tr = eltype(coords[1])
            for d in D:-1:1
                x = coords[d][i]
                Ld = Tr(box[d]); h = Tr(0.5)*Ld
                if !(isfinite(x) && -h <= x <= h)
                    value = T(Inf)
                elseif valid
                    dx = T(mic_fast(x - Tr(refs[d][i]), h, Ld))
                    value = muladd(dx,dx,value)
                end
            end
        end
    end
    largest = _displacement_block_max(value)
    if threadIdx().x == 1
        @inbounds scratch[blockIdx().x] = largest
    end
    return
end

function _device_decide_kernel!(state, scratch::CuDeviceVector{T}, threshold::T) where {T}
    @inbounds state[DN_ERROR] != 0 && return
    value = zero(T)
    i = threadIdx().x
    while i <= length(scratch)
        @inbounds value = max(value,scratch[i])
        i += blockDim().x
    end
    largest = _displacement_block_max(value)
    if threadIdx().x == 1
        @inbounds begin
            scratch[1] = largest
            state[DN_CHECKS] += 1
            state[DN_REQUEST] = 0
            diagnostic = state[DN_DIAGNOSTICS] != 0
            diagnostic && (state[DN_REASON] = 0)
            if !isfinite(largest)
                state[DN_ERROR] = DN_COORDINATE_ERROR
                state[DN_VALID] = 0
            elseif state[DN_VALID] == 0
                state[DN_REQUEST] = 1
                diagnostic && (state[DN_REASON] = DN_REASON_INVALID)
            elseif largest > threshold || state[DN_STEP]-state[DN_LAST_BUILD] >= state[DN_INTERVAL]
                state[DN_REQUEST] = 1
                state[DN_VALID] = 0
                if diagnostic
                    state[DN_REASON] = (largest > threshold ? DN_REASON_DISPLACEMENT : 0) |
                        (state[DN_STEP]-state[DN_LAST_BUILD] >= state[DN_INTERVAL] ? DN_REASON_AGE : 0)
                end
                if largest > threshold
                    state[DN_INTERVAL] = max(Int64(5), round(Int64,T(0.9)*state[DN_INTERVAL]))
                elseif largest < T(0.1)*threshold
                    state[DN_INTERVAL] = min(Int64(100), round(Int64,T(1.1)*state[DN_INTERVAL]))
                end
            end
        end
    end
    return
end

function _device_zero_kernel!(values)
    i = (blockIdx().x-1)*blockDim().x + threadIdx().x
    if i <= length(values)
        @inbounds values[i] = zero(eltype(values))
    end
    return
end

# Persistent hierarchical 2-barrier warp-shuffle inclusive scan (256 threads/block,
# 32 B SMEM). Each level has its own values and block totals, allocated once.
# No CUDA.accumulate! temporary storage, views, dynamic launch sizes, or host reads
# are needed during graph capture/replay.
function _device_scan_tiles_kernel!(values, totals, input)
    t = threadIdx().x - Int32(1)
    lane = t & Int32(31)
    wid = t >> Int32(5)
    i = (blockIdx().x - Int32(1)) * blockDim().x + t + Int32(1)
    wtot = CUDA.CuStaticSharedArray(Int32, 8)
    @inbounds begin
        x = i <= length(input) ? input[i] : Int32(0)
        for off in (UInt32(1), UInt32(2), UInt32(4), UInt32(8), UInt32(16))
            y = CUDA.shfl_up_sync(0xffffffff, x, off)
            lane >= unsafe_trunc(Int32, off) && (x += y)
        end
        lane == Int32(31) && (wtot[wid + Int32(1)] = x)
        sync_threads()
        if wid == Int32(0)
            w = lane < Int32(8) ? wtot[lane + Int32(1)] : Int32(0)
            for off in (UInt32(1), UInt32(2), UInt32(4))
                y = CUDA.shfl_up_sync(0xffffffff, w, off)
                lane >= unsafe_trunc(Int32, off) && (w += y)
            end
            lane < Int32(8) && (wtot[lane + Int32(1)] = w)
        end
        sync_threads()
        woff = wid > Int32(0) ? wtot[wid] : Int32(0)
        v = woff + x
        i <= length(input) && (values[i] = v)
        t == Int32(255) && (totals[blockIdx().x] = v)
    end
    return
end

function _device_scan_add_kernel!(values, scanned_totals)
    i = (blockIdx().x-1)*blockDim().x + threadIdx().x
    if i <= length(values) && blockIdx().x > 1
        @inbounds values[i] += scanned_totals[blockIdx().x-1]
    end
    return
end

function _device_offsets_kernel!(offsets, counts, scanned)
    i = (blockIdx().x-1)*blockDim().x + threadIdx().x
    if i <= length(offsets)
        @inbounds offsets[i] = i == 1 ? Int32(1) : scanned[i-1]+Int32(1)
    end
    if i <= length(counts)
        @inbounds counts[i] = Int32(0) # scatter cursors reuse histogram storage
    end
    return
end

@inline function _block_sum2_i64(a::Int64, b::Int64)
    sums = CUDA.CuStaticSharedArray(Int64, (256, 2))
    t = threadIdx().x
    @inbounds (sums[t, 1] = a; sums[t, 2] = b)
    sync_threads()
    stride = Int32(128)
    while stride > 0
        if t <= stride
            @inbounds (sums[t, 1] += sums[t + stride, 1]; sums[t, 2] += sums[t + stride, 2])
        end
        sync_threads()
        stride >>= 1
    end
    return (@inbounds sums[1, 1]), (@inbounds sums[1, 2])
end

function _device_capacity_partial_kernel!(scratch, counts, candidates, totals)
    i = (blockIdx().x-1)*blockDim().x + threadIdx().x
    @inbounds value = i <= length(counts) ? counts[i] : Int32(0)
    largest = _displacement_block_max(value)
    if totals !== nothing
        c_val = @inbounds (i <= length(counts) ? candidates[i] : Int64(0))
        s1, s2 = _block_sum2_i64(c_val, Int64(value))
        if threadIdx().x == 1
            @inbounds (totals[blockIdx().x, 1] = s1; totals[blockIdx().x, 2] = s2)
        end
    end
    if threadIdx().x == 1
        @inbounds scratch[blockIdx().x] = largest
    end
    return
end

function _device_capacity_partial_kernel!(scratch, counts)
    @inline _device_capacity_partial_kernel!(scratch, counts, nothing, nothing)
    return
end

function _device_commit_kernel!(state, scratch, cap::Int32, statistics)
    _device_rebuild_requested(state) || return
    value = Int32(0)
    i = threadIdx().x
    while i <= length(scratch)
        @inbounds value = max(value,scratch[i])
        i += blockDim().x
    end
    largest = _displacement_block_max(value)
    candidate_total = Int64(0); accepted_total = Int64(0)
    if statistics !== nothing
        j = threadIdx().x
        @inbounds while j <= size(statistics, 1)
            candidate_total += statistics[j, 1]; accepted_total += statistics[j, 2]
            j += blockDim().x
        end
        candidate_total, accepted_total = _block_sum2_i64(candidate_total, accepted_total)
    end
    if threadIdx().x == 1
        @inbounds begin
            state[DN_REQUIRED] = largest
            if statistics !== nothing
                state[DN_ATTEMPTS]+=1
                state[DN_LAST_CANDIDATES]=candidate_total
                state[DN_TOTAL_CANDIDATES]+=candidate_total
                state[DN_LAST_ACCEPTED]=accepted_total
                state[DN_TOTAL_ACCEPTED]+=accepted_total
                state[DN_MAX_ROW]=max(state[DN_MAX_ROW],Int64(largest))
            end
            if largest > cap
                state[DN_ERROR] = DN_CAPACITY_ERROR
                state[DN_VALID] = 0
            else
                state[DN_VALID] = 1
                state[DN_LAST_BUILD] = state[DN_STEP]
                state[DN_BUILDS] += 1
                if statistics !== nothing
                    reason=state[DN_REASON]
                    if reason & DN_REASON_INVALID != 0
                        state[DN_INVALID_BUILDS]+=1
                    elseif reason & DN_REASON_DISPLACEMENT != 0
                        state[DN_DISPLACEMENT_BUILDS]+=1
                    else
                        state[DN_AGE_BUILDS]+=1
                    end
                    state[DN_SORT_BUILDS]+=Int64(reason & DN_REASON_SORT != 0)
                    state[DN_OVERLAP_BUILDS]+=Int64(reason & (DN_REASON_DISPLACEMENT|DN_REASON_AGE) == (DN_REASON_DISPLACEMENT|DN_REASON_AGE))
                end
            end
        end
    end
    return
end

function _device_commit_kernel!(state, scratch, cap::Int32)
    @inline _device_commit_kernel!(state, scratch, cap, nothing)
    return
end

function _device_neighbor_advance_kernel!(state)
    if _device_list_valid(state)
        @inbounds state[DN_STEP] += 1
    end
    return
end

function advance_device_neighbor_step!(ws::DeviceNeighborWorkspace)
    CUDA.@cuda threads=1 blocks=1 _device_neighbor_advance_kernel!(ws.state)
    return nothing
end

# ---------- device-box binning & cell-row stencil kernels ----------

# Device-box 2D binning: fractional cells ⌊x·n/L⌋ with the current box lengths.
function _kernel_cell_ids2g!(rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, geom,
                             nx::Int32, ny::Int32, cell_of_particle) where {T}
    i = (blockIdx().x-1)*blockDim().x + threadIdx().x
    i > length(rx) && return
    @inbounds begin
        Lx, Ly = _boxlen(geom, Val(2))
        x = rx[i] + T(0.5)*Lx; x -= floor(x/Lx)*Lx
        y = ry[i] + T(0.5)*Ly; y -= floor(y/Ly)*Ly
        cx = unsafe_trunc(Int32, floor(x * (T(nx)/Lx))); cx = clamp(cx, Int32(0), nx-Int32(1))
        cy = unsafe_trunc(Int32, floor(y * (T(ny)/Ly))); cy = clamp(cy, Int32(0), ny-Int32(1))
        cell_of_particle[i] = cy*nx + cx
    end
    return
end

# Device-box 3D binning: fractional cells ⌊x·n/L⌋ with the current box lengths, so the
# grid follows a barostat's box (cells stay ≥ the list radius while L ≥ margin·L_setup).
function _kernel_cell_ids3g!(rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz::CuDeviceVector{T}, geom,
                             nx::Int32, ny::Int32, nz::Int32, cell_of_particle) where {T}
    i = (blockIdx().x-1)*blockDim().x + threadIdx().x
    i > length(rx) && return
    @inbounds begin
        Lx, Ly, Lz = _boxlen(geom, Val(3))
        x = rx[i] + T(0.5)*Lx; x -= floor(x/Lx)*Lx
        y = ry[i] + T(0.5)*Ly; y -= floor(y/Ly)*Ly
        z = rz[i] + T(0.5)*Lz; z -= floor(z/Lz)*Lz
        cx = unsafe_trunc(Int32, floor(x * (T(nx)/Lx))); cx = clamp(cx, Int32(0), nx-Int32(1))
        cy = unsafe_trunc(Int32, floor(y * (T(ny)/Ly))); cy = clamp(cy, Int32(0), ny-Int32(1))
        cz = unsafe_trunc(Int32, floor(z * (T(nz)/Lz))); cz = clamp(cz, Int32(0), nz-Int32(1))
        cell_of_particle[i] = (cz*ny + cy)*nx + cx
    end
    return
end

# Device-box all-pairs rows: reads the live box lengths from `geom`.
function _kernel_neighbors_allpairs_g!(r::NTuple{D}, neighbors_flat, counts, geom,
                                       rl2::T, cap::Int32, candidates) where {D,T}
    L = _boxlen(geom, Val(D))
    h = ntuple(d -> T(0.5) * L[d], Val(D))
    @inline _kernel_neighbors_allpairs!(r, neighbors_flat, counts, L, h, rl2, cap, candidates)
    return
end

# Device-box 2D rows: reads the live box lengths from `geom`, falling back to a dynamic
# cell-row stencil if a barostat shrinks the box below `rl * n`.
function _kernel_neighbors2g!(rx::CuDeviceVector{T}, ry, neighbors_index, neighbors_flat, counts, cell_offsets,
                              particle_ids_sorted, cell_of_particle, geom, nx::Int32, ny::Int32, rl2::T,
                              cap::Int32, candidates) where {T}
    Lx, Ly = _boxlen(geom, Val(2))
    rl = sqrt(rl2)
    if (rl * T(nx) <= Lx) && (rl * T(ny) <= Ly)
        @inline _kernel_neighbors2!(rx, ry, neighbors_index, neighbors_flat, counts, cell_offsets, particle_ids_sorted,
                                    cell_of_particle, Lx, Ly, T(0.5)*Lx, T(0.5)*Ly, nx, ny, rl2, cap, candidates)
        return
    end
    halfLx = T(0.5) * Lx; halfLy = T(0.5) * Ly
    i1 = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(rx); i1 > N && return
    @inbounds begin
        hx = Lx / T(nx); hy = Ly / T(ny)
        Sx = _stencil_reach(rl, Lx, nx); Sy = _stencil_reach(rl, Ly, ny)
        c0 = cell_of_particle[i1]
        cx = c0 % nx; cy = c0 ÷ nx
        xi = rx[i1]; yi = ry[i1]
        found = Int32(0); tested = Int64(0)
        for oy in _stencil_range(Sy, ny)
            cy2 = _wrap_cell(cy + oy, ny); gy = _stencil_gap(oy, hy)
            g2 = gy * gy
            g2 > rl2 && continue
            row = cy2 * nx
            rg1, rg2 = _row_ranges(cx, g2, rl2, hx, Sx, nx)
            for seg in 1:2
                a, b = seg == 1 ? rg1 : rg2
                a > b && continue
                for k in cell_offsets[row + a + 1]:(cell_offsets[row + b + 2] - 1)
                    j = particle_ids_sorted[k]
                    if j != i1
                        candidates === nothing || (tested += 1)
                        dx = mic_fast(rx[j] - xi, halfLx, Lx)
                        dy = mic_fast(ry[j] - yi, halfLy, Ly)
                        r2 = muladd(dx, dx, dy * dy)
                        if r2 <= rl2
                            found < cap && (neighbors_flat[_ell_index(i1, found, N)] = j)
                            found += 1
                        end
                    end
                end
            end
        end
        counts[i1] = found
        candidates === nothing || (candidates[i1] = tested)
    end
    return
end

# Device-box rows: one thread per particle, the cell-row stencil with the current box lengths
# (one cell per list radius, the 27-cell kernel when `rl * n <= L` on all axes).
function _kernel_neighbors3g!(rx::CuDeviceVector{T}, ry, rz, neighbors_index, neighbors_flat, counts, cell_offsets,
                              particle_ids_sorted, cell_of_particle, geom, nx::Int32, ny::Int32, nz::Int32, rl2::T,
                              cap::Int32, candidates, ::Val{S1}) where {T,S1}
    Lx, Ly, Lz = _boxlen(geom, Val(3))
    rl = sqrt(rl2)
    if S1 && (rl * T(nx) <= Lx) && (rl * T(ny) <= Ly) && (rl * T(nz) <= Lz)
        @inline _kernel_neighbors3!(rx, ry, rz, neighbors_index, neighbors_flat, counts, cell_offsets, particle_ids_sorted,
                                    cell_of_particle, Lx, Ly, Lz, T(0.5)*Lx, T(0.5)*Ly, T(0.5)*Lz, nx, ny, nz, rl2, cap, candidates)
        return
    end
    halfLx = T(0.5) * Lx; halfLy = T(0.5) * Ly; halfLz = T(0.5) * Lz
    i1 = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(rx); i1 > N && return
    @inbounds begin
        hx = Lx / T(nx); hy = Ly / T(ny); hz = Lz / T(nz)
        Sx = _stencil_reach(rl, Lx, nx); Sy = _stencil_reach(rl, Ly, ny); Sz = _stencil_reach(rl, Lz, nz)
        c0 = cell_of_particle[i1]
        cx = c0 % nx; tmp = c0 ÷ nx; cy = tmp % ny; cz = tmp ÷ ny
        xi = rx[i1]; yi = ry[i1]; zi = rz[i1]
        found = Int32(0); tested = Int64(0)
        for oz in _stencil_range(Sz, nz)
            cz2 = _wrap_cell(cz + oz, nz); gz = _stencil_gap(oz, hz)
            for oy in _stencil_range(Sy, ny)
                cy2 = _wrap_cell(cy + oy, ny); gy = _stencil_gap(oy, hy)
                g2 = muladd(gy, gy, gz * gz)
                g2 > rl2 && continue
                row = (cz2 * ny + cy2) * nx
                rg1, rg2 = _row_ranges(cx, g2, rl2, hx, Sx, nx)
                for seg in 1:2
                    a, b = seg == 1 ? rg1 : rg2
                    a > b && continue
                    for k in cell_offsets[row + a + 1]:(cell_offsets[row + b + 2] - 1)
                        j = particle_ids_sorted[k]
                        if j != i1
                            candidates === nothing || (tested += 1)
                            dx = mic_fast(rx[j] - xi, halfLx, Lx)
                            dy = mic_fast(ry[j] - yi, halfLy, Ly)
                            dz = mic_fast(rz[j] - zi, halfLz, Lz)
                            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                            if r2 <= rl2
                                found < cap && (neighbors_flat[_ell_index(i1, found, N)] = j)
                                found += 1
                            end
                        end
                    end
                end
            end
        end
        counts[i1] = found
        candidates === nothing || (candidates[i1] = tested)
    end
    return
end

function _kernel_neighbors3g!(rx::CuDeviceVector{T}, ry, rz, neighbors_index, neighbors_flat, counts, cell_offsets,
                              particle_ids_sorted, cell_of_particle, geom, nx::Int32, ny::Int32, nz::Int32, rl2::T,
                              cap::Int32, candidates) where {T}
    @inline _kernel_neighbors3g!(rx, ry, rz, neighbors_index, neighbors_flat, counts, cell_offsets,
                                 particle_ids_sorted, cell_of_particle, geom, nx, ny, nz, rl2,
                                 cap, candidates, Val(true))
    return
end

# ---------- pipeline launchers & capacity recovery hooks ----------

"""Enqueue coverage check and guarded rebuild; never reads a GPU flag on host.

All kernels are submitted, with the rebuild kernels returning immediately when
the device says keep. This is the predicated reference path. The experimental
Argon graph instead puts `_device_rebuild!` inside a CUDA conditional node.
Coordinates and workspace must stay alive, unmodified and at stable addresses
for the lifetime of any graph that captures this call.
"""
function update_device_neighbors!(ws::DeviceNeighborWorkspace{T,D}, coords::Vararg{CuArray{T,1},D}) where {T,D}
    decide_device_neighbors!(ws,coords...)
    nb = ws.list
    refs = D == 2 ? (nb.rref_x,nb.rref_y) : (nb.rref_x,nb.rref_y,nb.rref_z::CuArray{T,1})
    _device_rebuild!(ws,coords,refs)
    return nothing
end

function decide_device_neighbors!(ws::DeviceNeighborWorkspace{T,D}, coords::Vararg{CuArray{T,1},D}) where {T,D}
    nb = ws.list
    _validate_neighbor_arrays(nb, coords...)
    refs = D == 2 ? (nb.rref_x,nb.rref_y) : (nb.rref_x,nb.rref_y,nb.rref_z::CuArray{T,1})
    blocks = cld(Int(nb.N),256)
    CUDA.@cuda threads=256 blocks=blocks _device_displacement_kernel!(ws.displacement,ws.state,coords,refs,ws.geom)
    CUDA.@cuda threads=256 blocks=1 _device_decide_kernel!(ws.state,ws.displacement,T(0.25)*nb.skin*nb.skin)
    return nothing
end

function _device_bin!(ws::DeviceNeighborWorkspace{T,D}, coords) where {T,D}
    ws.allpairs && return nothing   # all-pairs rows need no cells
    nb = ws.list; s = ws.state
    blocks = cld(Int(nb.N),256)
    CUDA.@cuda threads=256 blocks=cld(length(nb.cell_counts),256) _device_if_requested!(s,_device_zero_kernel!,nb.cell_counts)
    if D == 2
        CUDA.@cuda threads=256 blocks=blocks _device_if_requested!(s,_kernel_cell_ids2g!,coords...,ws.geom,nb.nx,nb.ny,nb.cell_of_particle)
    else
        CUDA.@cuda threads=256 blocks=blocks _device_if_requested!(s,_kernel_cell_ids3g!,coords...,ws.geom,nb.nx,nb.ny,nb.nz,nb.cell_of_particle)
    end
    CUDA.@cuda threads=256 blocks=blocks _device_if_requested!(s,_kernel_cell_histogram!,nb.cell_of_particle,nb.cell_counts)
    for level in eachindex(ws.scan_values)
        input = level == 1 ? nb.cell_counts : ws.scan_totals[level-1]
        CUDA.@cuda threads=256 blocks=cld(length(input),256) _device_if_requested!(s,_device_scan_tiles_kernel!,ws.scan_values[level],ws.scan_totals[level],input)
    end
    for level in (length(ws.scan_values)-1):-1:1
        CUDA.@cuda threads=256 blocks=cld(length(ws.scan_values[level]),256) _device_if_requested!(s,_device_scan_add_kernel!,ws.scan_values[level],ws.scan_values[level+1])
    end
    CUDA.@cuda threads=256 blocks=cld(length(nb.cell_offsets),256) _device_if_requested!(s,_device_offsets_kernel!,nb.cell_offsets,nb.cell_counts,ws.scan_values[1])
    CUDA.@cuda threads=256 blocks=blocks _device_if_requested!(s,_kernel_scatter_by_cell!,nb.cell_of_particle,nb.cell_offsets,nb.cell_counts,nb.particle_ids_sorted)
    return nothing
end

# Separate binning from row construction so an owning graph can permute
# particle storage in-place at this boundary, before any new rows exist.
function _device_finish_rebuild!(ws::DeviceNeighborWorkspace{T,D}, coords, refs) where {T,D}
    nb = ws.list; s = ws.state
    blocks = cld(Int(nb.N),256)
    rl2 = (nb.cutoff+nb.skin)^2
    row_threads=ws.row_threads; row_blocks=cld(Int(nb.N),row_threads)
    candidates=ws.diagnostics ? ws.candidates : nothing
    statistics=ws.diagnostics ? ws.statistics_partial : nothing
    if ws.allpairs
        CUDA.@cuda threads=row_threads blocks=row_blocks _device_if_requested!(s,_kernel_neighbors_allpairs_g!,coords,nb.neighbors_flat,nb.counts,ws.geom,rl2,nb.cap,candidates)
    elseif D == 2
        CUDA.@cuda threads=row_threads blocks=row_blocks _device_if_requested!(s,_kernel_neighbors2g!,coords...,nb.neighbors_index,nb.neighbors_flat,nb.counts,nb.cell_offsets,nb.particle_ids_sorted,nb.cell_of_particle,ws.geom,nb.nx,nb.ny,rl2,nb.cap,candidates)
    else
        CUDA.@cuda threads=row_threads blocks=row_blocks _device_if_requested!(s,_kernel_neighbors3g!,coords...,nb.neighbors_index,nb.neighbors_flat,nb.counts,nb.cell_offsets,nb.particle_ids_sorted,nb.cell_of_particle,ws.geom,nb.nx,nb.ny,nb.nz,rl2,nb.cap,candidates,Val(_cell_sub(nb)==1))
    end
    CUDA.@cuda threads=256 blocks=blocks _device_if_requested!(s,_device_capacity_partial_kernel!,ws.capacity,nb.counts,candidates,statistics)
    CUDA.@cuda threads=256 blocks=1 _device_commit_kernel!(s,ws.capacity,nb.cap,statistics)
    if D == 2
        CUDA.@cuda threads=256 blocks=blocks _device_if_requested!(s,_kernel_copy_refs_2d!,coords...,refs...)
    else
        CUDA.@cuda threads=256 blocks=blocks _device_if_requested!(s,_kernel_copy_refs_3d!,coords...,refs...)
    end
    return nothing
end

function _device_rebuild!(ws::DeviceNeighborWorkspace, coords, refs)
    _device_bin!(ws,coords)
    _device_finish_rebuild!(ws,coords,refs)
    return nothing
end

# Capacity recovery (device engine): sections mark themselves before rebuilding;
# after a capacity overflow the error is cleared and the failed rebuild requested again.
function _mark_section_kernel!(state, k::Int64)
    threadIdx().x==1 && blockIdx().x==1 && (@inbounds state[DN_VALID]!=Int64(0) && (state[DN_SECTION]=k))
    return nothing
end
mark_section!(ws::DeviceNeighborWorkspace, k::Integer) = (CUDA.@cuda threads=1 blocks=1 _mark_section_kernel!(ws.state, Int64(k)); nothing)

function _rearm_rebuild_kernel!(state)
    if threadIdx().x==1 && blockIdx().x==1
        @inbounds begin state[DN_ERROR]=0; state[DN_REQUEST]=1 end
    end
    return nothing
end

"""Clear a latched capacity error and request the failed rebuild again (host, at a boundary)."""
function rearm_capacity_rebuild!(ws::DeviceNeighborWorkspace)
    CUDA.@cuda threads=1 blocks=1 _rearm_rebuild_kernel!(ws.state)
    return nothing
end
