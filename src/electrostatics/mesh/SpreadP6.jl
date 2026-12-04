# ==============================================================================
#   Specialized P = 6 Single-Mesh Super-Cluster Int32-SMEM Spread Kernels
# ==============================================================================
# Kept in a dedicated file (included right after PiecewiseMeshOps.jl) so
# SpreadSmem.jl stays strictly <= 700 LOC while giving P = 6 (`DispersionESP(1e-4)`
# / `ESP(1e-5)`) the exact same 64-thread tpa1 Int32-SMEM + posq/s6_slot + bc +
# warp-rotated fast path as P = 4 and P = 5.

@generated _spread_p6_tpa1_tile_i32!(tile, base0::Int32,
                                     q1::Float32, q2::Float32, q3::Float32, q4::Float32, q5::Float32, q6::Float32,
                                     xoff::NTuple{6,Int32}, w2::NTuple{6,Float32}, yoff::NTuple{6,Int32},
                                     w3::NTuple{6,Float32}, zoff::NTuple{6,Int32}) = _gen_spread_tpa1(6, true)

@generated _spread_p6_tpa1_tile!(tile, base0::Int32,
                                 q1::T, q2::T, q3::T, q4::T, q5::T, q6::T,
                                 xoff::NTuple{6,Int32}, w2::NTuple{6,T}, yoff::NTuple{6,Int32},
                                 w3::NTuple{6,T}, zoff::NTuple{6,Int32}) where {T} = _gen_spread_tpa1(6, false)

@inline function _spread_p6_tpa1_glob!(grid, b1::Int32, b2::Int32, b3::Int32,
                                       K1::Int32, K2::Int32, K3::Int32, k1k2::Int32,
                                       q1::T, q2::T, q3::T, q4::T, q5::T, q6::T,
                                       w2::NTuple{6,T}, w3::NTuple{6,T}) where {T}
    x1 = _wrap_node(b1, K1) + Int32(1)
    x2 = _wrap_node(b1 + Int32(1), K1) + Int32(1)
    x3 = _wrap_node(b1 + Int32(2), K1) + Int32(1)
    x4 = _wrap_node(b1 + Int32(3), K1) + Int32(1)
    x5 = _wrap_node(b1 + Int32(4), K1) + Int32(1)
    x6 = _wrap_node(b1 + Int32(5), K1) + Int32(1)
    for k3 in Int32(0):Int32(5)
        zk = k1k2 * _wrap_node(b3 + k3, K3)
        w3k = _tsel(w3, k3)
        for k2 in Int32(0):Int32(5)
            yz = zk + K1 * _wrap_node(b2 + k2, K2)
            w23 = _tsel(w2, k2) * w3k
            Definitions.@red grid[yz + x1] += q1 * w23
            Definitions.@red grid[yz + x2] += q2 * w23
            Definitions.@red grid[yz + x3] += q3 * w23
            Definitions.@red grid[yz + x4] += q4 * w23
            Definitions.@red grid[yz + x5] += q5 * w23
            Definitions.@red grid[yz + x6] += q6 * w23
        end
    end
    return nothing
end

# Shared P = 6 single-mesh super-cluster SMEM spread body (64 threads/block, Int32-SMEM for F32).
@inline function _spread_p6_tpa1_body!(grid, xi::T, yi::T, zi::T, qi::T, active::Bool,
                                       inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                       K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                       S_id::Int32, tid0::Int32, warp_id::Int32, lane::Int32,
                                       bc, ::Val{CAP}) where {T,S,CAP}
    tile = CuStaticSharedArray(T === Float32 ? Int32 : T, CAP)

    b1, t1 = active ? _grid_cell_p6(stencil, xi, inv_Lx, K1) : (Int32(0), zero(T))
    b2, t2 = active ? _grid_cell_p6(stencil, yi, inv_Ly, K2) : (Int32(0), zero(T))
    b3, t3 = active ? _grid_cell_p6(stencil, zi, inv_Lz, K3) : (Int32(0), zero(T))

    ref1, ref2, ref3 = _smem_ref_or_pick(bc, b1, b2, b3, active, inv_Lx, inv_Ly, inv_Lz,
                                         K1, K2, K3, stencil, S_id, lane, warp_id, Val(2))
    ref1 < Int32(0) && return nothing

    qm = (T === Float32 && active) ? abs(Float32(qi)) : 0.0f0
    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, qmax, _ = _smem_tile_bbox(
        b1, b2, b3, ref1, ref2, ref3, active, K1, K2, K3, Int32(6), lane, warp_id,
        qm, 0.0f0, Val(2), Val(1), Val(T === Float32 ? 1 : 0))
    nx <= Int32(0) && return nothing

    scale_ok = T === Float32 ? ((qmax > 1.0f-20) & (qmax < 1.0f20)) : true
    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(CAP)) & scale_ok
    scale_q = (T === Float32 && use_smem) ? (16777216.0f0 / qmax) : 1.0f0

    if use_smem
        _smem_zero_tile!(tile, unsafe_trunc(Int32, nvox64), tid0, Val(SPREAD_P4_SINGLE_SMEM_THREADS), Val(true))
    end

    w1 = _weights_p6_tpa1(stencil, t1)
    w2 = _weights_p6_tpa1(stencil, t2)
    w3 = _weights_p6_tpa1(stencil, t3)

    if use_smem
        sync_threads()
        nvox = unsafe_trunc(Int32, nvox64)
        nxy = nx * ny
        if active
            base0 = (d1 - dmin1) + nx * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
            q6 = (lane * Int32(11)) >> Int32(6)
            x_rot = lane - Int32(6) * q6
            y_rot = q6
            z_rot = (lane >> Int32(4)) * Int32(3)
            w1_r = _rot6(w1, x_rot); w2_r = _rot6(w2, y_rot); w3_r = _rot6(w3, z_rot)
            xoff = _rot6((Int32(0), Int32(1), Int32(2), Int32(3), Int32(4), Int32(5)), x_rot)
            yoff = _rot6((Int32(0), nx, nx + nx, Int32(3) * nx, Int32(4) * nx, Int32(5) * nx), y_rot)
            zoff = _rot6((Int32(0), nxy, nxy + nxy, Int32(3) * nxy, Int32(4) * nxy, Int32(5) * nxy), z_rot)
            if T === Float32
                qs = qi * scale_q
                _spread_p6_tpa1_tile_i32!(tile, base0, qs * w1_r[1], qs * w1_r[2], qs * w1_r[3],
                                          qs * w1_r[4], qs * w1_r[5], qs * w1_r[6],
                                          xoff, w2_r, yoff, w3_r, zoff)
            else
                _spread_p6_tpa1_tile!(tile, base0, qi * w1_r[1], qi * w1_r[2], qi * w1_r[3],
                                      qi * w1_r[4], qi * w1_r[5], qi * w1_r[6],
                                      xoff, w2_r, yoff, w3_r, zoff)
            end
        end
        sync_threads()
        inv_scale_q = T === Float32 ? (qmax * 5.9604645f-8) : 1.0f0
        _smem_flush_tile!(grid, tile, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nxy, nvox,
                          K1, K2, K3, tid0, inv_scale_q, Val(SPREAD_P4_SINGLE_SMEM_THREADS), Val(T === Float32))
    elseif active
        _spread_p6_tpa1_glob!(grid, b1, b2, b3, K1, K2, K3, K1 * K2,
                              qi * w1[1], qi * w1[2], qi * w1[3], qi * w1[4], qi * w1[5], qi * w1[6], w2, w3)
    end
    return nothing
end

function _spread_p6_supercluster_kernel!(grid, rx, ry, rz, q, perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                         box, K1::Int32, K2::Int32, K3::Int32, stencil::S, ::Val{CAP}) where {S,CAP}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q)
    perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return
    T = eltype(rx)
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    inv_Lx = one(T) / Lx; inv_Ly = one(T) / Ly; inv_Lz = one(T) / Lz
    tid0 = threadIdx().x - Int32(1)
    warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    @inbounds i = perm[slot]
    xi = zero(T); yi = zero(T); zi = zero(T); qi = zero(T)
    if i != Int32(0)
        @inbounds begin
            xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = q[i]
        end
    end
    active = (i != Int32(0)) & (qi != zero(T))
    _spread_p6_tpa1_body!(grid, xi, yi, zi, qi, active, inv_Lx, inv_Ly, inv_Lz,
                          K1, K2, K3, stencil, S_id, tid0, warp_id, lane, nothing, Val(CAP))
    return
end

function _spread_p6_posq_supercluster_kernel!(grid, posq, nsup::CuDeviceVector{Int32}, box,
                                              K1::Int32, K2::Int32, K3::Int32, stencil::S, bc, ::Val{CAP}) where {S,CAP}
    nsup = _const_ro(nsup); box = _const_ro(box)
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return
    tid0 = threadIdx().x - Int32(1)
    warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    xi, yi, zi, qi = _ldg_posq(posq, slot)
    T = typeof(xi)
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    inv_Lx = one(T) / Lx; inv_Ly = one(T) / Ly; inv_Lz = one(T) / Lz
    active = isfinite(xi) & (qi != zero(T))
    _spread_p6_tpa1_body!(grid, xi, yi, zi, qi, active, inv_Lx, inv_Ly, inv_Lz,
                          K1, K2, K3, stencil, S_id, tid0, warp_id, lane, bc, Val(CAP))
    return
end

function _spread_p6_posq_s6_supercluster_kernel!(grid, posq, s6_slot, nsup::CuDeviceVector{Int32}, box,
                                                 K1::Int32, K2::Int32, K3::Int32, stencil::S, bc, ::Val{CAP}) where {S,CAP}
    s6_slot = _const_ro(s6_slot); nsup = _const_ro(nsup); box = _const_ro(box)
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return
    tid0 = threadIdx().x - Int32(1)
    warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    xi, yi, zi, _ = _ldg_posq(posq, slot)
    @inbounds wi = s6_slot[slot]
    T = typeof(xi)
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    inv_Lx = one(T) / Lx; inv_Ly = one(T) / Ly; inv_Lz = one(T) / Lz
    active = isfinite(xi) & (wi != zero(T))
    _spread_p6_tpa1_body!(grid, xi, yi, zi, wi, active, inv_Lx, inv_Ly, inv_Lz,
                          K1, K2, K3, stencil, S_id, tid0, warp_id, lane, bc, Val(CAP))
    return
end

@inline function _p6_single_tile_tier(N::Integer, K1::Integer, K2::Integer, K3::Integer)
    M = Float64(K1) * Float64(K2) * Float64(K3)
    side = cbrt(64.0 * M / Float64(max(N, 1))) + 5.0
    v = side * side * side
    v <= 1350.0 && return 1
    v <= 1650.0 && return 2
    return 3
end

function _launch_spread_p6_cap!(grid, rx, ry, rz, q, perm, nsup, box,
                                K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int, ::Val{CAP};
                                posq=nothing, s6_slot=nothing, bc=nothing) where {CAP}
    bc_use = (bc !== nothing && length(bc[1]) >= nsmax) ? bc : nothing
    if posq !== nothing && s6_slot !== nothing
        k = @cuda launch=false _spread_p6_posq_s6_supercluster_kernel!(
            grid, posq, s6_slot, nsup, box, K1, K2, K3, stencil, bc_use, Val(CAP))
        _configure_mesh_smem!(k)
        k(grid, posq, s6_slot, nsup, box, K1, K2, K3, stencil, bc_use, Val(CAP);
          threads=SPREAD_P4_SINGLE_SMEM_THREADS, blocks=nsmax)
    elseif posq !== nothing
        k = @cuda launch=false _spread_p6_posq_supercluster_kernel!(
            grid, posq, nsup, box, K1, K2, K3, stencil, bc_use, Val(CAP))
        _configure_mesh_smem!(k)
        k(grid, posq, nsup, box, K1, K2, K3, stencil, bc_use, Val(CAP);
          threads=SPREAD_P4_SINGLE_SMEM_THREADS, blocks=nsmax)
    else
        k = @cuda launch=false _spread_p6_supercluster_kernel!(
            grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, Val(CAP))
        _configure_mesh_smem!(k)
        k(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, Val(CAP);
          threads=SPREAD_P4_SINGLE_SMEM_THREADS, blocks=nsmax)
    end
    return nothing
end

function _launch_spread_p6_supercluster!(grid, rx, ry, rz, q, perm, nsup, box,
                                         K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int;
                                         posq=nothing, s6_slot=nothing, bc=nothing)
    T = eltype(rx)
    if T === Float32
        tier = _p6_single_tile_tier(length(rx), K1, K2, K3)
        if tier == 1
            _launch_spread_p6_cap!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, Val(SPREAD_P4_LARGE_TILE_CAP_F32); posq, s6_slot, bc)
        elseif tier == 2
            _launch_spread_p6_cap!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, Val(SPREAD_TILE_CAP_F32); posq, s6_slot, bc)
        else
            _launch_spread_p6_cap!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, Val(SPREAD_P6_TILE_CAP_F32); posq, s6_slot, bc)
        end
    else
        _launch_spread_p6_cap!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, _spread_tile_cap(T); posq, s6_slot, bc)
    end
    return nothing
end
