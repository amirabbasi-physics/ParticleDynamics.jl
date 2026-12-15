# ============================================================================
# Core kernels
# ============================================================================
#
# Binning is a counting sort by cell id:
#   1. `_kernel_cell_ids{2,3}!`     — cell id per particle;
#   2. `_kernel_cell_histogram!`    — particles per cell (atomic);
#   3. prefix scan (host-driven)    — `cell_offsets` from the histogram;
#   4. `_kernel_scatter_by_cell!`   — cell-sorted particle ids.
# This is O(N) with two light passes and replaces the previous global
# `CUDA.sort!` of packed 64-bit keys plus per-cell binary searches, which
# dominated rebuild time at large N. The order of particles within one cell
# is nondeterministic (atomic cursor), which is physically irrelevant but
# changes floating-point summation order between runs.

import ..Definitions

# Relaxed (monotonic) device-scope Int32 fetch-add (`atom.relaxed.gpu.global.add.s32`):
# returns the previous slot without `MEMBAR.ALL.GPU` / `CCTL.IVALL` fencing.
let ir = VERSION >= v"1.12-" ? """
    define i32 @entry(ptr addrspace(1) %p, i32 %v) #0 {
        %old = atomicrmw add ptr addrspace(1) %p, i32 %v syncscope("device") monotonic
        ret i32 %old
    }
    attributes #0 = { alwaysinline }
    """ : """
    define i32 @entry(i8 addrspace(1)* %p, i32 %v) #0 {
        %q = bitcast i8 addrspace(1)* %p to i32 addrspace(1)*
        %old = atomicrmw add i32 addrspace(1)* %q, i32 %v syncscope("device") monotonic
        ret i32 %old
    }
    attributes #0 = { alwaysinline }
    """
    @eval @inline _fetch_add_i32!(p::Core.LLVMPtr{Int32,1}, v::Int32) =
        Base.llvmcall(($ir, "entry"), Int32, Tuple{Core.LLVMPtr{Int32,1},Int32}, p, v)
end

function _kernel_cell_ids2!(rx::CuDeviceVector{T}, ry::CuDeviceVector{T},
                            Lx::T, Ly::T, inv_cs::T,
                            nx::Int32, ny::Int32,
                            cell_of_particle::CuDeviceVector{Int32}) where {T<:AbstractFloat}
    i = (blockIdx().x-1)*blockDim().x + threadIdx().x
    N = length(rx); if i > N; return; end
    @inbounds begin
        x = rx[i] + T(0.5)*Lx; x -= floor(x/Lx)*Lx
        y = ry[i] + T(0.5)*Ly; y -= floor(y/Ly)*Ly
        cx = clamp(unsafe_trunc(Int32, floor(x * inv_cs)), Int32(0), nx - Int32(1))
        cy = clamp(unsafe_trunc(Int32, floor(y * inv_cs)), Int32(0), ny - Int32(1))
        cell_of_particle[i] = cy*nx + cx
    end
    return
end

function _kernel_cell_ids3!(rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz::CuDeviceVector{T},
                            Lx::T, Ly::T, Lz::T, inv_cs::T,
                            nx::Int32, ny::Int32, nz::Int32,
                            cell_of_particle::CuDeviceVector{Int32}) where {T<:AbstractFloat}
    i = (blockIdx().x-1)*blockDim().x + threadIdx().x
    N = length(rx); if i > N; return; end
    @inbounds begin
        x = rx[i] + T(0.5)*Lx; x -= floor(x/Lx)*Lx
        y = ry[i] + T(0.5)*Ly; y -= floor(y/Ly)*Ly
        z = rz[i] + T(0.5)*Lz; z -= floor(z/Lz)*Lz
        cx = clamp(unsafe_trunc(Int32, floor(x * inv_cs)), Int32(0), nx - Int32(1))
        cy = clamp(unsafe_trunc(Int32, floor(y * inv_cs)), Int32(0), ny - Int32(1))
        cz = clamp(unsafe_trunc(Int32, floor(z * inv_cs)), Int32(0), nz - Int32(1))
        cell_of_particle[i] = (cz*ny + cy)*nx + cx
    end
    return
end

function _kernel_cell_histogram!(cell_of_particle::CuDeviceVector{Int32},
                                 cell_counts::CuDeviceVector{Int32})
    i = (blockIdx().x-1)*blockDim().x + threadIdx().x
    N = length(cell_of_particle); if i > N; return; end
    @inbounds begin
        c = cell_of_particle[i]
        Definitions.@red cell_counts[c+1] += Int32(1)
    end
    return
end

function _kernel_scatter_by_cell!(cell_of_particle::CuDeviceVector{Int32},
                                  cell_offsets::CuDeviceVector{Int32},
                                  cursors::CuDeviceVector{Int32},
                                  particle_ids_sorted::CuDeviceVector{Int32})
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    N = length(cell_of_particle); if i > N; return; end
    @inbounds begin
        c = cell_of_particle[i]
        slot = _fetch_add_i32!(pointer(cursors, c + Int32(1)), Int32(1))
        particle_ids_sorted[cell_offsets[c + Int32(1)] + slot] = i
    end
    return
end

# Scan the 3×3 neighborhood around the cell containing particle `i1`
# (with periodic wrapping) and append neighbors that satisfy the cutoff² test.
function _kernel_neighbors2!(rx::CuDeviceVector{T}, ry::CuDeviceVector{T},
                             neighbors_index::CuDeviceVector{Int32},
                             neighbors_flat::CuDeviceVector{Int32},
                             counts::CuDeviceVector{Int32},
                             cell_offsets::CuDeviceVector{Int32},
                             particle_ids_sorted::CuDeviceVector{Int32},
                             cell_of_particle::CuDeviceVector{Int32},
                             Lx::T, Ly::T, halfLx::T, halfLy::T,
                             nx::Int32, ny::Int32,
                             cutoff2::T, cap::Int32, candidates) where {T<:AbstractFloat}
    i1 = (blockIdx().x-1)*blockDim().x + threadIdx().x
    N = length(rx); if i1 > N; return; end
    rx_c = CUDA.Const(rx); ry_c = CUDA.Const(ry)
    cell_offsets_c = CUDA.Const(cell_offsets)
    pids_c = CUDA.Const(particle_ids_sorted)
    @inbounds begin
        xi = rx_c[i1]; yi = ry_c[i1]
        c0 = cell_of_particle[i1]
        cx = c0 % nx
        cy = c0 ÷ nx
        found = Int32(0)
        tested = Int64(0)
        for oy in Int32(-1):Int32(1)
            cy2 = cy + oy; cy2 -= (cy2 >= ny)*ny; cy2 += (cy2 < 0)*ny
            for ox in Int32(-1):Int32(1)
                cx2 = cx + ox; cx2 -= (cx2 >= nx)*nx; cx2 += (cx2 < 0)*nx
                c = cy2*nx + cx2
                s = cell_offsets_c[c+1]
                e = cell_offsets_c[c+2]
                for k in s:(e-1)
                    j = pids_c[k]
                    if j != i1
                        candidates === nothing || (tested += 1)
                        dx = mic_fast(rx_c[j] - xi, halfLx, Lx)
                        dy = mic_fast(ry_c[j] - yi, halfLy, Ly)
                        r2 = muladd(dx, dx, dy*dy)
                        if r2 <= cutoff2
                            if found < cap
                                neighbors_flat[_ell_index(i1, found, N)] = j
                            end
                            found += Int32(1)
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

function _kernel_neighbors2!(rx::CuDeviceVector{T}, ry::CuDeviceVector{T},
                             neighbors_index::CuDeviceVector{Int32},
                             neighbors_flat::CuDeviceVector{Int32},
                             counts::CuDeviceVector{Int32},
                             cell_offsets::CuDeviceVector{Int32},
                             particle_ids_sorted::CuDeviceVector{Int32},
                             cell_of_particle::CuDeviceVector{Int32},
                             Lx::T, Ly::T, halfLx::T, halfLy::T,
                             nx::Int32, ny::Int32,
                             cutoff2::T, cap::Int32) where {T<:AbstractFloat}
    @inline _kernel_neighbors2!(rx, ry, neighbors_index, neighbors_flat, counts,
                                cell_offsets, particle_ids_sorted, cell_of_particle,
                                Lx, Ly, halfLx, halfLy, nx, ny, cutoff2, cap, nothing)
    return
end

# All-pairs rows (small boxes): every other particle within the list radius, one
# minimum image (the radius is at most half the box), in the same ELL layout.
function _kernel_neighbors_allpairs!(r::NTuple{D}, neighbors_flat, counts, L::NTuple{D,T}, h::NTuple{D,T},
                                     rl2::T, cap::Int32, candidates) where {D,T}
    i1 = (blockIdx().x-1)*blockDim().x + threadIdx().x
    N = length(r[1]); if i1 > N; return; end
    @inbounds begin
        xi = ntuple(d -> @inbounds(r[d][i1]), Val(D))
        found = Int32(0)
        N32 = unsafe_trunc(Int32, N)
        for j in Int32(1):N32
            j == i1 && continue
            Tr = eltype(r[1])
            r2 = zero(T)
            for d in 1:D
                dd = T(mic_fast(r[d][j] - xi[d], Tr(h[d]), Tr(L[d])))
                r2 = muladd(dd, dd, r2)
            end
            if r2 <= rl2
                found < cap && (neighbors_flat[_ell_index(i1, found, N)] = j)
                found += Int32(1)
            end
        end
        counts[i1] = found
        candidates === nothing || (candidates[i1] = Int64(N - 1))
    end
    return
end

function _kernel_neighbors_allpairs!(r::NTuple{D}, neighbors_flat, counts, L::NTuple{D,T}, h::NTuple{D,T},
                                     rl2::T, cap::Int32) where {D,T}
    @inline _kernel_neighbors_allpairs!(r, neighbors_flat, counts, L, h, rl2, cap, nothing)
    return
end

# 3D version of `_kernel_neighbors2!`, looping over 27 neighboring cells.
function _kernel_neighbors3!(rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz::CuDeviceVector{T},
                             neighbors_index::CuDeviceVector{Int32},
                             neighbors_flat::CuDeviceVector{Int32},
                             counts::CuDeviceVector{Int32},
                             cell_offsets::CuDeviceVector{Int32},
                             particle_ids_sorted::CuDeviceVector{Int32},
                             cell_of_particle::CuDeviceVector{Int32},
                             Lx::T, Ly::T, Lz::T,
                             halfLx::T, halfLy::T, halfLz::T,
                             nx::Int32, ny::Int32, nz::Int32,
                             rl2::T, cap::Int32, candidates) where {T<:AbstractFloat}
    i1 = (blockIdx().x-1)*blockDim().x + threadIdx().x
    N = length(rx); if i1 > N; return; end
    rx_c = CUDA.Const(rx); ry_c = CUDA.Const(ry); rz_c = CUDA.Const(rz)
    cell_offsets_c = CUDA.Const(cell_offsets)
    pids_c = CUDA.Const(particle_ids_sorted)
    @inbounds begin
        xi = rx_c[i1]; yi = ry_c[i1]; zi = rz_c[i1]
        c0 = cell_of_particle[i1]
        cx = c0 % nx
        tmp = c0 ÷ nx
        cy = tmp % ny
        cz = tmp ÷ ny
        found = Int32(0)
        tested = Int64(0)
        for oz in Int32(-1):Int32(1)
            cz2 = cz + oz; cz2 -= (cz2 >= nz)*nz; cz2 += (cz2 < 0)*nz
            for oy in Int32(-1):Int32(1)
                cy2 = cy + oy; cy2 -= (cy2 >= ny)*ny; cy2 += (cy2 < 0)*ny
                for ox in Int32(-1):Int32(1)
                    cx2 = cx + ox; cx2 -= (cx2 >= nx)*nx; cx2 += (cx2 < 0)*nx
                    c = (cz2*ny + cy2)*nx + cx2
                    s = cell_offsets_c[c+1]
                    e = cell_offsets_c[c+2]
                    for k in s:(e-1)
                        j = pids_c[k]
                        if j != i1
                            candidates === nothing || (tested += 1)
                            dx = mic_fast(rx_c[j] - xi, halfLx, Lx)
                            dy = mic_fast(ry_c[j] - yi, halfLy, Ly)
                            dz = mic_fast(rz_c[j] - zi, halfLz, Lz)
                            r2 = muladd(dx, dx, muladd(dy, dy, dz*dz))
                            if r2 <= rl2
                                if found < cap
                                    neighbors_flat[_ell_index(i1, found, N)] = j
                                end
                                found += Int32(1)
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

function _kernel_neighbors3!(rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz::CuDeviceVector{T},
                             neighbors_index::CuDeviceVector{Int32},
                             neighbors_flat::CuDeviceVector{Int32},
                             counts::CuDeviceVector{Int32},
                             cell_offsets::CuDeviceVector{Int32},
                             particle_ids_sorted::CuDeviceVector{Int32},
                             cell_of_particle::CuDeviceVector{Int32},
                             Lx::T, Ly::T, Lz::T,
                             halfLx::T, halfLy::T, halfLz::T,
                             nx::Int32, ny::Int32, nz::Int32,
                             rl2::T, cap::Int32) where {T<:AbstractFloat}
    @inline _kernel_neighbors3!(rx, ry, rz, neighbors_index, neighbors_flat, counts,
                                cell_offsets, particle_ids_sorted, cell_of_particle,
                                Lx, Ly, Lz, halfLx, halfLy, halfLz, nx, ny, nz, rl2, cap, nothing)
    return
end
