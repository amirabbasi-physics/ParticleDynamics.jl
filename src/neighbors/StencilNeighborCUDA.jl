# ============================================================================
# R-list kernel for stencil
# ============================================================================

function _kernel_set_rlist!(rlist::CuDeviceVector{T}, rlist2::CuDeviceVector{T},
                            rcut::CuDeviceVector{T}, skin::T) where {T<:AbstractFloat}
    i = (blockIdx().x-1)*blockDim().x + threadIdx().x
    N = length(rlist); if i > N; return; end
    @inbounds begin
        rl = rcut[i] + skin
        rlist[i]  = rl
        rlist2[i] = rl * rl
    end
    return
end

# ============================================================================
# Stencil neighbor kernels
# ============================================================================

# Stencil neighbor search: expand the search radius based on each particle's rlist.
function _kernel_neighbors_stencil2!(rx::CuDeviceVector{T}, ry::CuDeviceVector{T},
                                     rlist::CuDeviceVector{T}, rlist2::CuDeviceVector{T},
                                     neighbors_index::CuDeviceVector{Int32},
                                     neighbors_flat::CuDeviceVector{Int32},
                                     counts::CuDeviceVector{Int32},
                                     cell_offsets::CuDeviceVector{Int32},
                                     particle_ids_sorted::CuDeviceVector{Int32},
                                     Lx::T, Ly::T, halfLx::T, halfLy::T,
                                     nx::Int32, ny::Int32, cell_size::T, cap::Int32) where {T<:AbstractFloat}
    i1 = (blockIdx().x-1)*blockDim().x + threadIdx().x
    N = length(rx); if i1 > N; return; end
    rx_c = CUDA.Const(rx); ry_c = CUDA.Const(ry)
    cell_offsets_c = CUDA.Const(cell_offsets)
    pids_c = CUDA.Const(particle_ids_sorted)
    @inbounds begin
        xi = rx_c[i1]; yi = ry_c[i1]
        x = xi + halfLx; x -= floor(x / Lx)*Lx
        y = yi + halfLy; y -= floor(y / Ly)*Ly
        inv_cs = one(T) / cell_size
        cx = clamp(unsafe_trunc(Int32, floor(x * inv_cs)), Int32(0), nx - Int32(1))
        cy = clamp(unsafe_trunc(Int32, floor(y * inv_cs)), Int32(0), ny - Int32(1))
        found = Int32(0)
        rl    = rlist[i1]
        rl2   = rlist2[i1]
        Rmax  = Int32(ceil(rl * inv_cs))
        for oy in _stencil_offsets(Rmax, ny)
            cy2 = cy + Int32(oy)
            cy2 -= (cy2 >= ny)*ny
            cy2 += (cy2 < 0)*ny
            for ox in _stencil_offsets(Rmax, nx)
                cx2 = cx + Int32(ox)
                cx2 -= (cx2 >= nx)*nx
                cx2 += (cx2 < 0)*nx
                c = cy2*nx + cx2
                s = cell_offsets_c[c+1]
                e = cell_offsets_c[c+2]
                for k in s:(e-1)
                    j = pids_c[k]
                    if j != i1
                        dx = mic_fast(rx_c[j] - xi, halfLx, Lx)
                        dy = mic_fast(ry_c[j] - yi, halfLy, Ly)
                        r2 = muladd(dx, dx, dy*dy)
                        if r2 <= rl2
                            if found < cap
                                neighbors_flat[_ell_index(i1, found, N)] = j
                            end
                            found += 1
                        end
                    end
                end
            end
        end
        counts[i1] = found
    end
    return
end

# 3D stencil neighbor builder with per-particle cutoff radii.
function _kernel_neighbors_stencil3!(rx::CuDeviceVector{T}, ry::CuDeviceVector{T}, rz::CuDeviceVector{T},
                                     rlist::CuDeviceVector{T}, rlist2::CuDeviceVector{T},
                                     neighbors_index::CuDeviceVector{Int32},
                                     neighbors_flat::CuDeviceVector{Int32},
                                     counts::CuDeviceVector{Int32},
                                     cell_offsets::CuDeviceVector{Int32},
                                     particle_ids_sorted::CuDeviceVector{Int32},
                                     Lx::T, Ly::T, Lz::T,
                                     halfLx::T, halfLy::T, halfLz::T,
                                     nx::Int32, ny::Int32, nz::Int32,
                                     cell_size::T, cap::Int32) where {T<:AbstractFloat}
    i1 = (blockIdx().x-1)*blockDim().x + threadIdx().x
    N = length(rx); if i1 > N; return; end
    rx_c = CUDA.Const(rx); ry_c = CUDA.Const(ry); rz_c = CUDA.Const(rz)
    cell_offsets_c = CUDA.Const(cell_offsets)
    pids_c = CUDA.Const(particle_ids_sorted)
    @inbounds begin
        xi = rx_c[i1]; yi = ry_c[i1]; zi = rz_c[i1]
        x = xi + halfLx; x -= floor(x / Lx)*Lx
        y = yi + halfLy; y -= floor(y / Ly)*Ly
        z = zi + halfLz; z -= floor(z / Lz)*Lz
        inv_cs = one(T) / cell_size
        cx = clamp(unsafe_trunc(Int32, floor(x * inv_cs)), Int32(0), nx - Int32(1))
        cy = clamp(unsafe_trunc(Int32, floor(y * inv_cs)), Int32(0), ny - Int32(1))
        cz = clamp(unsafe_trunc(Int32, floor(z * inv_cs)), Int32(0), nz - Int32(1))
        found = Int32(0)
        rl    = rlist[i1]
        rl2   = rlist2[i1]
        Rmax  = Int32(ceil(rl * inv_cs))
        for oz in _stencil_offsets(Rmax, nz)
            cz2 = cz + Int32(oz); cz2 -= (cz2 >= nz)*nz; cz2 += (cz2 < 0)*nz
            for oy in _stencil_offsets(Rmax, ny)
                cy2 = cy + Int32(oy); cy2 -= (cy2 >= ny)*ny; cy2 += (cy2 < 0)*ny
                for ox in _stencil_offsets(Rmax, nx)
                    cx2 = cx + Int32(ox); cx2 -= (cx2 >= nx)*nx; cx2 += (cx2 < 0)*nx
                    c = (cz2*ny + cy2)*nx + cx2
                    s = cell_offsets_c[c+1]
                    e = cell_offsets_c[c+2]
                    for k in s:(e-1)
                        j = pids_c[k]
                        if j != i1
                            dx = mic_fast(rx_c[j] - xi, halfLx, Lx)
                            dy = mic_fast(ry_c[j] - yi, halfLy, Ly)
                            dz = mic_fast(rz_c[j] - zi, halfLz, Lz)
                            r2 = muladd(dx, dx, muladd(dy, dy, dz*dz))
                            if r2 <= rl2
                                if found < cap
                                    neighbors_flat[_ell_index(i1, found, N)] = j
                                end
                                found += 1
                            end
                        end
                    end
                end
            end
        end
        counts[i1] = found
    end
    return
end
