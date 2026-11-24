# =========================
#   Super-cluster shared-memory tiled spread kernels & launchers
# =========================
# Accumulates all 64 slot atoms of one super-cluster into a tight periodic-aware
# shared-memory tile using block-scoped relaxed atomics, then flushes each
# non-zero voxel once to the global grid. Super-clusters whose tile exceeds the
# static SMEM budget (or wraps a full box axis) fall back inline to direct
# global relaxed atomics with zero host round-trips.

@inline function _spread_weights4(stencil, u1::T, u2::T, u3::T, sub::Int32) where {T}
    P = _stencil_order(stencil)
    u = ifelse(sub == Int32(0), u1, ifelse(sub == Int32(1), u2, u3))
    _, w = window_weights(stencil, u)
    w1 = ntuple(j -> shfl_sync(0xffffffff, w[j], Int32(1), 4), Val(P))
    w2 = ntuple(j -> shfl_sync(0xffffffff, w[j], Int32(2), 4), Val(P))
    w3 = ntuple(j -> shfl_sync(0xffffffff, w[j], Int32(3), 4), Val(P))
    return w1, w2, w3
end

# P = 4 tpa1 weight evaluation from `_grid_cell_p4` local offset (tau for ProlatePolyStencil, u otherwise).
@inline function _weights_p4_tpa1(s::ProlatePolyStencil{4,T,D,2}, tau::T) where {T,D}
    p0, p3 = _node_poly_val_pair(s.c, tau, Val(1))
    p1, p2 = _node_poly_val_pair(s.c, tau, Val(2))
    return (p0, p1, p2, p3)
end
@inline _weights_p4_tpa1(s, u::T) where {T} = window_weights(s, u)[2]

# P = 4 tpa2 weight evaluation (2 threads/atom) from `_grid_cell_p4` local offset:
# sub=0 evaluates outer mirror pair (0, 3), sub=1 evaluates inner mirror pair (1, 2)
# in lockstep with zero divergence, needing only 4 shfl_xor_sync calls.
@inline function _spread_weights2_cell(s::ProlatePolyStencil{4,T,D,2}, tau1::T, tau2::T, tau3::T, sub::Int32) where {T,D}
    is0 = (sub == Int32(0))
    wx_a, wx_b = _node_poly_val2_pair(s.c, tau1, is0)
    y_a, y_b = _node_poly_val2_pair(s.c, tau2, is0)
    z_a, z_b = _node_poly_val2_pair(s.c, tau3, is0)
    y_pa = shfl_xor_sync(0xffffffff, y_a, Int32(1))
    y_pb = shfl_xor_sync(0xffffffff, y_b, Int32(1))
    z_pa = shfl_xor_sync(0xffffffff, z_a, Int32(1))
    z_pb = shfl_xor_sync(0xffffffff, z_b, Int32(1))
    w2 = (ifelse(is0, y_a, y_pa), ifelse(is0, y_pa, y_a), ifelse(is0, y_pb, y_b), ifelse(is0, y_b, y_pb))
    w3 = (ifelse(is0, z_a, z_pa), ifelse(is0, z_pa, z_a), ifelse(is0, z_pb, z_b), ifelse(is0, z_b, z_pb))
    return wx_a, wx_b, w2, w3
end
@inline function _spread_weights2_cell(s, u1::T, u2::T, u3::T, sub::Int32) where {T}
    is0 = (sub == Int32(0))
    _, w1 = window_weights(s, u1)
    _, w2 = window_weights(s, u2)
    _, w3 = window_weights(s, u3)
    return ifelse(is0, w1[1], w1[2]), ifelse(is0, w1[4], w1[3]), w2, w3
end

# 40-mul factored tpa2 tile spread (hoists qak = qa*w3k, qbk = qb*w3k per z-plane).
function _gen_spread_p4_tpa2(i32_quant::Bool)
    ex = Expr(:block, Expr(:meta, :inline))
    for k3 in 1:4
        push!(ex.args, :(bz = base_a + zoff[$k3]), :(w3k = w3[$k3]),
              :(qak = qa * w3k), :(qbk = qb * w3k))
        for k2 in 1:4
            va = i32_quant ? :(_f32_to_i32_rn(qak * w2k)) : :(qak * w2k)
            vb = i32_quant ? :(_f32_to_i32_rn(qbk * w2k)) : :(qbk * w2k)
            push!(ex.args,
                  :(b23 = bz + yoff[$k2]),
                  :(w2k = w2[$k2]),
                  :(Definitions.@red tile[b23] += $va),
                  :(Definitions.@red tile[b23 + dx_ab] += $vb))
        end
    end
    push!(ex.args, :(return nothing))
    return ex
end

@generated _spread_p4_tile!(tile, base_a::Int32, dx_ab::Int32, qa::T, qb::T,
                            w2::NTuple{4,T}, yoff::NTuple{4,Int32},
                            w3::NTuple{4,T}, zoff::NTuple{4,Int32}) where {T} = _gen_spread_p4_tpa2(false)

@generated _spread_p4_tile_i32!(tile, base_a::Int32, dx_ab::Int32, qa::Float32, qb::Float32,
                                w2::NTuple{4,Float32}, yoff::NTuple{4,Int32},
                                w3::NTuple{4,Float32}, zoff::NTuple{4,Int32}) = _gen_spread_p4_tpa2(true)

# Cold global fallback for tpa2 P=4 spread: looped with on-the-fly periodic wrap
# so it never inflates the hot SMEM path's register count.
@inline function _spread_p4_glob!(grid, b1::Int32, b2::Int32, b3::Int32,
                                  K1::Int32, K2::Int32, K3::Int32, k1k2::Int32,
                                  j1a::Int32, j1b::Int32, qa::T, qb::T,
                                  w2::NTuple{4,T}, w3::NTuple{4,T}) where {T}
    base_a = _wrap_node(b1 + j1a, K1) + Int32(1)
    base_b = _wrap_node(b1 + j1b, K1) + Int32(1)
    for k3 in Int32(0):Int32(3)
        zk = k1k2 * _wrap_node(b3 + k3, K3)
        w3k = _tsel(w3, k3)
        qak = qa * w3k; qbk = qb * w3k
        for k2 in Int32(0):Int32(3)
            yz = zk + K1 * _wrap_node(b2 + k2, K2)
            w2k = _tsel(w2, k2)
            Definitions.@red grid[base_a + yz] += qak * w2k
            Definitions.@red grid[base_b + yz] += qbk * w2k
        end
    end
    return nothing
end

function _gen_spread_p4_tpa1(i32_quant::Bool)
    ex = Expr(:block, Expr(:meta, :inline))
    for k3 in 1:4
        push!(ex.args, :(bz = base0 + zoff[$k3]), :(w3k = w3[$k3]))
        for k2 in 1:4
            push!(ex.args, :(b23 = bz + yoff[$k2]), :(w23 = w2[$k2] * w3k))
            for k1 in 1:4
                qsym = Symbol(:q, k1)
                v = i32_quant ? :(_f32_to_i32_rn($qsym * w23)) : :($qsym * w23)
                push!(ex.args, :(Definitions.@red tile[b23 + xoff[$k1]] += $v))
            end
        end
    end
    push!(ex.args, :(return nothing))
    return ex
end

@generated _spread_p4_tpa1_tile_i32!(tile, base0::Int32,
                                     q1::Float32, q2::Float32, q3::Float32, q4::Float32,
                                     xoff::NTuple{4,Int32}, w2::NTuple{4,Float32}, yoff::NTuple{4,Int32},
                                     w3::NTuple{4,Float32}, zoff::NTuple{4,Int32}) = _gen_spread_p4_tpa1(true)

@generated _spread_p4_tpa1_tile!(tile, base0::Int32,
                                 q1::T, q2::T, q3::T, q4::T,
                                 xoff::NTuple{4,Int32}, w2::NTuple{4,T}, yoff::NTuple{4,Int32},
                                 w3::NTuple{4,T}, zoff::NTuple{4,Int32}) where {T} = _gen_spread_p4_tpa1(false)

# Looped global fallback for tpa1 spread so cold overflow path never inflates hot SMEM register count.
@inline function _spread_p4_tpa1_glob!(grid, xoff::NTuple{4,Int32}, yoff::NTuple{4,Int32}, zoff::NTuple{4,Int32},
                                       q1::T, q2::T, q3::T, q4::T,
                                       w2::NTuple{4,T}, w3::NTuple{4,T}) where {T}
    for k3 in Int32(0):Int32(3)
        zk = _tsel(zoff, k3) + Int32(1)
        w3k = _tsel(w3, k3)
        for k2 in Int32(0):Int32(3)
            yz = zk + _tsel(yoff, k2)
            w23 = _tsel(w2, k2) * w3k
            Definitions.@red grid[yz + xoff[1]] += q1 * w23
            Definitions.@red grid[yz + xoff[2]] += q2 * w23
            Definitions.@red grid[yz + xoff[3]] += q3 * w23
            Definitions.@red grid[yz + xoff[4]] += q4 * w23
        end
    end
    return nothing
end

@inline _zspread_smem!(tile, base::Int32, stride::Int32, q12, w3::NTuple{P}) where {P} =
    (ntuple(j -> (Definitions.@red tile[base + Int32(j - 1) * stride] += q12 * w3[j]; nothing), Val(P)); nothing)

@inline function _smem_zero_tile!(tile, nvox::Int32, tid0::Int32,
                                  ::Val{THREADS}, ::Val{UNROLL4}) where {THREADS,UNROLL4}
    z = zero(eltype(tile))
    idx = tid0 + Int32(1)
    if UNROLL4
        s1 = Int32(THREADS); s2 = Int32(2 * THREADS); s3 = Int32(3 * THREADS); s4 = Int32(4 * THREADS)
        while idx + s3 <= nvox
            @inbounds begin
                tile[idx] = z; tile[idx + s1] = z; tile[idx + s2] = z; tile[idx + s3] = z
            end
            idx += s4
        end
    end
    while idx <= nvox
        @inbounds tile[idx] = z
        idx += Int32(THREADS)
    end
    return nothing
end

@inline function _smem_flush_tile!(grid, tile, ref1::Int32, ref2::Int32, ref3::Int32,
                                   dmin1::Int32, dmin2::Int32, dmin3::Int32,
                                   nx::Int32, ny::Int32, nz::Int32, nxy::Int32, nvox::Int32,
                                   K1::Int32, K2::Int32, K3::Int32, tid0::Int32,
                                   inv_scale_q::Float32, ::Val{THREADS}, ::Val{I32_SCALED}) where {THREADS,I32_SCALED}
    ox = _wrap_node(ref1 + dmin1, K1)
    oy = _wrap_node(ref2 + dmin2, K2)
    oz = _wrap_node(ref3 + dmin3, K3)
    k1k2 = K1 * K2
    z_tile = I32_SCALED ? Int32(0) : zero(eltype(tile))
    dx, dy, dz, sdx, sdy, sdz = _init_tile_cursor(tid0, Int32(THREADS), nx, nxy)
    idx0 = tid0
    if (ox + nx <= K1) & (oy + ny <= K2) & (oz + nz <= K3)
        gidx = ox + K1 * oy + k1k2 * oz + Int32(1) + dx + K1 * dy + k1k2 * dz
        gstep = sdx + K1 * sdy + k1k2 * sdz
        gx_wrap = K1 - nx; gy_wrap = k1k2 - K1 * ny
        while idx0 < nvox
            @inbounds raw = tile[idx0 + Int32(1)]
            if raw != z_tile
                val = I32_SCALED ? (Float32(raw) * inv_scale_q) : raw
                Definitions.@red grid[gidx] += val
            end
            idx0 += Int32(THREADS)
            gidx, dx, dy = _step_nowrap_gidx(gidx, dx, dy, gstep, sdx, sdy, nx, ny, gx_wrap, gy_wrap)
        end
    else
        while idx0 < nvox
            @inbounds raw = tile[idx0 + Int32(1)]
            if raw != z_tile
                gx = ox + dx; gx = ifelse(gx >= K1, gx - K1, gx)
                gy = oy + dy; gy = ifelse(gy >= K2, gy - K2, gy)
                gz = oz + dz; gz = ifelse(gz >= K3, gz - K3, gz)
                val = I32_SCALED ? (Float32(raw) * inv_scale_q) : raw
                Definitions.@red grid[gx + K1 * gy + k1k2 * gz + Int32(1)] += val
            end
            idx0 += Int32(THREADS)
            dx, dy, dz = _step_tile_cursor(dx, dy, dz, sdx, sdy, sdz, nx, ny)
        end
    end
    return nothing
end

# Specialized P = 4 single-mesh super-cluster SMEM spread (64 threads/block = 1 thread/atom, 2 warps/block).
# Rotates 32-way across (x_rot in 0..3, y_rot in 0..3, z_rot in {0, 2}) for collision-free SMEM ATOMS.ADD,
# and uses incremental 3D tile cursor + branchless NOWRAP flush.
function _spread_p4_tpa1_supercluster_kernel!(grid, rx, ry, rz, q,
                                              perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                              box, K1::Int32, K2::Int32, K3::Int32,
                                              stencil::S, ::Val{CAP}) where {S,CAP}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q)
    perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return

    T = eltype(rx)
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    inv_Lx = one(T) / Lx; inv_Ly = one(T) / Ly; inv_Lz = one(T) / Lz

    tid0 = threadIdx().x - Int32(1)
    warp_id = tid0 >> Int32(5)
    lane = tid0 & Int32(31)

    tile = CuStaticSharedArray(T === Float32 ? Int32 : T, CAP)

    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    @inbounds i = perm[slot]
    xi = zero(T); yi = zero(T); zi = zero(T); qi = zero(T)
    if i != Int32(0)
        @inbounds begin
            xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = q[i]
        end
    end
    active = (i != Int32(0)) & (qi != zero(T))

    b1, t1 = active ? _grid_cell_p4(stencil, xi, inv_Lx, K1) : (Int32(0), zero(T))
    b2, t2 = active ? _grid_cell_p4(stencil, yi, inv_Ly, K2) : (Int32(0), zero(T))
    b3, t3 = active ? _grid_cell_p4(stencil, zi, inv_Lz, K3) : (Int32(0), zero(T))

    ref1, ref2, ref3 = _smem_pick_ref(b1, b2, b3, active, lane, warp_id, Val(2))
    ref1 < Int32(0) && return

    qm = (T === Float32 && active) ? abs(Float32(qi)) : 0.0f0
    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, qmax, _ = _smem_tile_bbox(
        b1, b2, b3, ref1, ref2, ref3, active, K1, K2, K3, Int32(4), lane, warp_id,
        qm, 0.0f0, Val(2), Val(1), Val(T === Float32 ? 1 : 0))

    scale_ok = T === Float32 ? ((qmax > 1.0f-20) & (qmax < 1.0f20)) : true
    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(CAP)) & scale_ok
    scale_q = (T === Float32 && use_smem) ? (16777216.0f0 / qmax) : 1.0f0

    if use_smem
        _smem_zero_tile!(tile, unsafe_trunc(Int32, nvox64), tid0, Val(SPREAD_P4_SINGLE_SMEM_THREADS), Val(true))
    end

    w1 = _weights_p4_tpa1(stencil, t1)
    w2 = _weights_p4_tpa1(stencil, t2)
    w3 = _weights_p4_tpa1(stencil, t3)
    x_rot = lane & Int32(3)
    y_rot = (lane >> Int32(2)) & Int32(3)
    z_rot = (lane >> Int32(3)) & Int32(2)
    w1_r = _rot4(w1, x_rot)
    w2_r = _rot4(w2, y_rot)
    w3_r = _rot4(w3, z_rot)

    if use_smem
        sync_threads()
        nvox = unsafe_trunc(Int32, nvox64)
        nxy = nx * ny
        if active
            base0 = (d1 - dmin1) + nx * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
            xoff = _rot4((Int32(0), Int32(1), Int32(2), Int32(3)), x_rot)
            yoff = _rot4((Int32(0), nx, nx + nx, Int32(3) * nx), y_rot)
            zoff = _rot4((Int32(0), nxy, nxy + nxy, Int32(3) * nxy), z_rot)
            if T === Float32
                qs = qi * scale_q
                _spread_p4_tpa1_tile_i32!(tile, base0, qs * w1_r[1], qs * w1_r[2], qs * w1_r[3], qs * w1_r[4],
                                          xoff, w2_r, yoff, w3_r, zoff)
            else
                _spread_p4_tpa1_tile!(tile, base0, qi * w1_r[1], qi * w1_r[2], qi * w1_r[3], qi * w1_r[4],
                                      xoff, w2_r, yoff, w3_r, zoff)
            end
        end
        sync_threads()
        inv_scale_q = T === Float32 ? (qmax * 5.9604645f-8) : 1.0f0
        _smem_flush_tile!(grid, tile, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nxy, nvox,
                          K1, K2, K3, tid0, inv_scale_q, Val(SPREAD_P4_SINGLE_SMEM_THREADS), Val(T === Float32))
    else
        if active
            k1k2 = K1 * K2
            xoff = _rot4(_gather_offsets(Int32(1), b1, K1, Val(4)), x_rot)
            yoff = _rot4(_gather_offsets(K1, b2, K2, Val(4)), y_rot)
            zoff = _rot4(_gather_offsets(k1k2, b3, K3, Val(4)), z_rot)
            _spread_p4_tpa1_glob!(grid, xoff, yoff, zoff,
                                  qi * w1_r[1], qi * w1_r[2], qi * w1_r[3], qi * w1_r[4], w2_r, w3_r)
        end
    end
    return
end

function _spread_supercluster_kernel!(grid, rx, ry, rz, q,
                                      perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                      box, K1::Int32, K2::Int32, K3::Int32,
                                      stencil::S, ::Val{CAP}) where {S,CAP}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q)
    perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return

    T = eltype(rx)
    P = _stencil_order(stencil)
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    inv_Lx = one(T) / Lx; inv_Ly = one(T) / Ly; inv_Lz = one(T) / Lz

    tid0 = threadIdx().x - Int32(1)
    atom = tid0 >> Int32(2)
    sub = tid0 & Int32(3)
    warp_id = tid0 >> Int32(5)
    lane = tid0 & Int32(31)

    tile = CuStaticSharedArray(T, CAP)

    slot = (S_id - Int32(1)) * Int32(64) + atom + Int32(1)
    @inbounds i = perm[slot]
    xi = zero(T); yi = zero(T); zi = zero(T); qi = zero(T)
    if i != Int32(0)
        @inbounds begin
            xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = q[i]
        end
    end
    active = (i != Int32(0)) & (qi != zero(T))

    u1 = active ? _grid_coordinate_inv(xi, inv_Lx, K1) : zero(T)
    u2 = active ? _grid_coordinate_inv(yi, inv_Ly, K2) : zero(T)
    u3 = active ? _grid_coordinate_inv(zi, inv_Lz, K3) : zero(T)
    b1 = active ? _wrap_node(_window_base(stencil, u1), K1) : Int32(0)
    b2 = active ? _wrap_node(_window_base(stencil, u2), K2) : Int32(0)
    b3 = active ? _wrap_node(_window_base(stencil, u3), K3) : Int32(0)

    ref1, ref2, ref3 = _smem_pick_ref(b1, b2, b3, active & (sub == Int32(0)), lane, warp_id, Val(8))
    ref1 < Int32(0) && return

    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, _, _ = _smem_tile_bbox(
        b1, b2, b3, ref1, ref2, ref3, active, K1, K2, K3, Int32(P), lane, warp_id,
        0.0f0, 0.0f0, Val(8), Val(4), Val(0))

    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(CAP))

    # Zero only the active tile region before evaluating weights so SMEM stores hide behind FP math.
    if use_smem
        _smem_zero_tile!(tile, unsafe_trunc(Int32, nvox64), tid0, Val(SPREAD_SMEM_THREADS), Val(false))
    end

    w1, w2, w3 = _spread_weights4(stencil, u1, u2, u3, sub)

    if use_smem
        sync_threads()
        nvox = unsafe_trunc(Int32, nvox64)
        nxy = nx * ny
        lx = d1 - dmin1; ly = d2 - dmin2; lz = d3 - dmin3
        for r in 0:cld(P * P, 4) - 1
            l = sub + Int32(4 * r)
            if active & (l < Int32(P * P))
                j1 = l % Int32(P)
                j2 = l ÷ Int32(P)
                q12 = qi * _tsel(w1, j1) * _tsel(w2, j2)
                base = (lx + j1) + nx * ((ly + j2) + ny * lz) + Int32(1)
                _zspread_smem!(tile, base, nxy, q12, w3)
            end
        end
        sync_threads()
        _smem_flush_tile!(grid, tile, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nxy, nvox,
                          K1, K2, K3, tid0, 1.0f0, Val(SPREAD_SMEM_THREADS), Val(false))
    else
        k1k2 = K1 * K2
        for r in 0:cld(P * P, 4) - 1
            l = sub + Int32(4 * r)
            if active & (l < Int32(P * P))
                j1 = l % Int32(P)
                j2 = l ÷ Int32(P)
                n1 = _wrap_node(b1 + j1, K1)
                n2 = _wrap_node(b2 + j2, K2)
                _zspread!(grid, n1 + K1 * n2 + Int32(1), k1k2, b3, K3, qi * _tsel(w1, j1) * _tsel(w2, j2), w3)
            end
        end
    end
    return
end

function _launch_spread_p4_cap!(grid, rx, ry, rz, q, perm, nsup, box,
                                K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int, ::Val{CAP}) where {CAP}
    k = @cuda launch=false _spread_p4_tpa1_supercluster_kernel!(
        grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, Val(CAP))
    _configure_mesh_smem!(k)
    k(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, Val(CAP);
      threads=SPREAD_P4_SINGLE_SMEM_THREADS, blocks=nsmax)
    return nothing
end

function _launch_spread_supercluster!(grid, rx, ry, rz, q, perm, nsup, box,
                                      K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int)
    T = eltype(rx)
    if _stencil_order(stencil) == 4
        if T === Float32
            tier = _p4_single_tile_tier(length(rx), K1, K2, K3)
            if tier == 1
                _launch_spread_p4_cap!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, Val(SPREAD_P4_SMALL_TILE_CAP_F32))
            elseif tier == 2
                _launch_spread_p4_cap!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, Val(SPREAD_P4_TILE_CAP_F32))
            else
                _launch_spread_p4_cap!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, Val(SPREAD_P4_LARGE_TILE_CAP_F32))
            end
        else
            _launch_spread_p4_cap!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, _spread_tile_cap(T, Val(4)))
        end
    else
        cap = _spread_tile_cap(T)
        k = @cuda launch=false _spread_supercluster_kernel!(
            grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, cap)
        _configure_mesh_smem!(k)
        k(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, cap;
          threads=SPREAD_SMEM_THREADS, blocks=nsmax)
    end
    return nothing
end
