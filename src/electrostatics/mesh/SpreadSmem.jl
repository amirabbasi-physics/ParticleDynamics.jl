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

# Fused single-floor grid cell + local offset for P = 5 ProlatePolyStencil (odd stencil centered on nearest node).
@inline function _grid_cell_p5(::ProlatePolyStencil{5,T,D,3}, x::T, inv_L::T, K::Int32) where {T,D}
    fr = x * inv_L
    fr -= floor(fr)
    u = fr * T(K)
    u = isfinite(u) ? (u >= T(K) ? u - T(K) : u) : zero(T)
    fl = floor(u + T(0.5))
    k0 = unsafe_trunc(Int32, fl) - Int32(2)
    return _wrap_node(k0, K), u - fl
end
@inline function _grid_cell_p5(s, x::T, inv_L::T, K::Int32) where {T}
    u = _grid_coordinate_inv(x, inv_L, K)
    return _wrap_node(_window_base(s, u), K), u
end

# P = 5 tpa1 weight evaluation from `_grid_cell_p5` local offset (mirror-pair Horner + even center node).
@inline function _weights_p5_tpa1(s::ProlatePolyStencil{5,T,D,3}, tau::T) where {T,D}
    p0, p4 = _node_poly_val_pair(s.c, tau, Val(1))
    p1, p3 = _node_poly_val_pair(s.c, tau, Val(2))
    p2 = _node_poly_val(s.c, tau, Val(3))
    return (p0, p1, p2, p3, p4)
end
@inline _weights_p5_tpa1(s, u::T) where {T} = window_weights(s, u)[2]

# Cyclic 5-tuple rotation by r in 0..4 (branchless 3-stage select, 0 B local spill).
@inline function _rot5(t::NTuple{5,T}, r::Int32) where {T}
    t = (r & Int32(1)) != Int32(0) ? (t[2], t[3], t[4], t[5], t[1]) : t
    t = (r & Int32(2)) != Int32(0) ? (t[3], t[4], t[5], t[1], t[2]) : t
    t = (r & Int32(4)) != Int32(0) ? (t[5], t[1], t[2], t[3], t[4]) : t
    return t
end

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

function _gen_spread_tpa1(P::Int, i32_quant::Bool)
    ex = Expr(:block, Expr(:meta, :inline))
    for k3 in 1:P
        push!(ex.args, :(bz = base0 + zoff[$k3]), :(w3k = w3[$k3]))
        for k2 in 1:P
            push!(ex.args, :(b23 = bz + yoff[$k2]), :(w23 = w2[$k2] * w3k))
            for k1 in 1:P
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
                                     w3::NTuple{4,Float32}, zoff::NTuple{4,Int32}) = _gen_spread_tpa1(4, true)

@generated _spread_p4_tpa1_tile!(tile, base0::Int32,
                                 q1::T, q2::T, q3::T, q4::T,
                                 xoff::NTuple{4,Int32}, w2::NTuple{4,T}, yoff::NTuple{4,Int32},
                                 w3::NTuple{4,T}, zoff::NTuple{4,Int32}) where {T} = _gen_spread_tpa1(4, false)

@generated _spread_p5_tpa1_tile_i32!(tile, base0::Int32,
                                     q1::Float32, q2::Float32, q3::Float32, q4::Float32, q5::Float32,
                                     xoff::NTuple{5,Int32}, w2::NTuple{5,Float32}, yoff::NTuple{5,Int32},
                                     w3::NTuple{5,Float32}, zoff::NTuple{5,Int32}) = _gen_spread_tpa1(5, true)

@generated _spread_p5_tpa1_tile!(tile, base0::Int32,
                                 q1::T, q2::T, q3::T, q4::T, q5::T,
                                 xoff::NTuple{5,Int32}, w2::NTuple{5,T}, yoff::NTuple{5,Int32},
                                 w3::NTuple{5,T}, zoff::NTuple{5,Int32}) where {T} = _gen_spread_tpa1(5, false)

# Looped global fallback for tpa1 P = 5 spread (cold overflow / scale_ok=false path, 0 B spill).
@inline function _spread_p5_tpa1_glob!(grid, b1::Int32, b2::Int32, b3::Int32,
                                       K1::Int32, K2::Int32, K3::Int32, k1k2::Int32,
                                       q1::T, q2::T, q3::T, q4::T, q5::T,
                                       w2::NTuple{5,T}, w3::NTuple{5,T}) where {T}
    x1 = _wrap_node(b1, K1) + Int32(1)
    x2 = _wrap_node(b1 + Int32(1), K1) + Int32(1)
    x3 = _wrap_node(b1 + Int32(2), K1) + Int32(1)
    x4 = _wrap_node(b1 + Int32(3), K1) + Int32(1)
    x5 = _wrap_node(b1 + Int32(4), K1) + Int32(1)
    for k3 in Int32(0):Int32(4)
        zk = k1k2 * _wrap_node(b3 + k3, K3)
        w3k = _tsel(w3, k3)
        for k2 in Int32(0):Int32(4)
            yz = zk + K1 * _wrap_node(b2 + k2, K2)
            w23 = _tsel(w2, k2) * w3k
            Definitions.@red grid[yz + x1] += q1 * w23
            Definitions.@red grid[yz + x2] += q2 * w23
            Definitions.@red grid[yz + x3] += q3 * w23
            Definitions.@red grid[yz + x4] += q4 * w23
            Definitions.@red grid[yz + x5] += q5 * w23
        end
    end
    return nothing
end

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
                                   inv_scale_q::Float32, ::Val{THREADS}, ::Val{I32_SCALED},
                                   nx_s::Int32=nx) where {THREADS,I32_SCALED}
    ox = _wrap_node(ref1 + dmin1, K1)
    oy = _wrap_node(ref2 + dmin2, K2)
    oz = _wrap_node(ref3 + dmin3, K3)
    k1k2 = K1 * K2
    z_tile = I32_SCALED ? Int32(0) : zero(eltype(tile))
    dx, dy, dz, sdx, sdy, sdz = _init_tile_cursor(tid0, Int32(THREADS), nx_s, nxy)
    idx0 = tid0
    if (ox + nx <= K1) & (oy + ny <= K2) & (oz + nz <= K3)
        gidx = ox + K1 * oy + k1k2 * oz + Int32(1) + dx + K1 * dy + k1k2 * dz
        gstep = sdx + K1 * sdy + k1k2 * sdz
        gx_wrap = K1 - nx_s; gy_wrap = k1k2 - K1 * ny
        while idx0 < nvox
            @inbounds raw = tile[idx0 + Int32(1)]
            if raw != z_tile
                val = I32_SCALED ? (Float32(raw) * inv_scale_q) : raw
                Definitions.@red grid[gidx] += val
            end
            idx0 += Int32(THREADS)
            gidx, dx, dy = _step_nowrap_gidx(gidx, dx, dy, gstep, sdx, sdy, nx_s, ny, gx_wrap, gy_wrap)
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
            dx, dy, dz = _step_tile_cursor(dx, dy, dz, sdx, sdy, sdz, nx_s, ny)
        end
    end
    return nothing
end

# Shared P ∈ {4, 5} single-mesh super-cluster SMEM spread body (64 threads/block = 1 thread/atom, 2 warps).
# Uses dynamic 16B-aligned SMEM (or legacy Val{CAP}), native Int32 fixed-point SMEM `ATOMS.ADD`
# (`scale = 16777216.0f0 / qmax`, 0 B spill) for Float32, odd-stride bank-conflict padding,
# lane-rotated coordinates, and branchless NOWRAP flush.
@inline function _spread_tpa1_body!(grid, xi::Tr, yi::Tr, zi::Tr, qi::T, active::Bool,
                                    box, inv_Lx_r::Tr, inv_Ly_r::Tr, inv_Lz_r::Tr,
                                    inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                    K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                    S_id::Int32, tid0::Int32, warp_id::Int32, lane::Int32,
                                    bc, ::Val{P}, cap) where {Tr,T,S,P}
    tile = _mesh_smem_tile(T === Float32 ? Int32 : T, cap)
    cap_i32 = _cap_i32(cap)

    b1, t1, b2, t2, b3, t3 = active ? _mesh_xyz_cells(stencil, xi, yi, zi, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T) :
                                      (Int32(0), zero(T), Int32(0), zero(T), Int32(0), zero(T))

    ref1, ref2, ref3 = _smem_ref_or_pick_box(bc, b1, b2, b3, active, box, inv_Lx, inv_Ly, inv_Lz,
                                             K1, K2, K3, stencil, S_id, lane, warp_id, Val(2))
    ref1 < Int32(0) && return

    qm = (T === Float32 && active) ? abs(Float32(qi)) : 0.0f0
    qmn = (T === Float32 && active) ? qm : _DR_MIN_SENTINEL
    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, qmax, qmin = _smem_tile_bbox(
        b1, b2, b3, ref1, ref2, ref3, active, K1, K2, K3, Int32(P), lane, warp_id,
        qm, qmn, Val(2), Val(1), Val(T === Float32 ? 1 : 0))
    nx <= Int32(0) && return

    scale_ok = T === Float32 ? _smem_i32_scale_ok(qmax, qmin) : true
    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(cap_i32)) & scale_ok
    scale_q = (T === Float32 && use_smem) ? (16777216.0f0 / qmax) : 1.0f0

    nx_s = nx; nxy_s = nx * ny; nvox_s = unsafe_trunc(Int32, nvox64)
    if use_smem
        nx_s, nxy_s, nvox_s = _spread_pad_x(nx, ny, nz, K1, cap_i32)
        _smem_zero_tile!(tile, nvox_s, tid0, Val(SPREAD_P4_SINGLE_SMEM_THREADS), Val(true))
    end

    w1 = P == 4 ? _weights_p4_tpa1(stencil, t1) : _weights_p5_tpa1(stencil, t1)
    w2 = P == 4 ? _weights_p4_tpa1(stencil, t2) : _weights_p5_tpa1(stencil, t2)
    w3 = P == 4 ? _weights_p4_tpa1(stencil, t3) : _weights_p5_tpa1(stencil, t3)

    if use_smem
        sync_threads()
        if active
            base0 = (d1 - dmin1) + nx_s * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
            if P == 4
                x_rot = lane & Int32(3)
                y_rot = (lane >> Int32(2)) & Int32(3)
                z_rot = (lane >> Int32(3)) & Int32(2)
                w1_r = _rot4(w1, x_rot); w2_r = _rot4(w2, y_rot); w3_r = _rot4(w3, z_rot)
                xoff = _rot4((Int32(0), Int32(1), Int32(2), Int32(3)), x_rot)
                yoff = _rot4((Int32(0), nx_s, nx_s + nx_s, Int32(3) * nx_s), y_rot)
                zoff = _rot4((Int32(0), nxy_s, nxy_s + nxy_s, Int32(3) * nxy_s), z_rot)
                if T === Float32
                    qs = qi * scale_q
                    _spread_p4_tpa1_tile_i32!(tile, base0, qs * w1_r[1], qs * w1_r[2], qs * w1_r[3], qs * w1_r[4],
                                              xoff, w2_r, yoff, w3_r, zoff)
                else
                    _spread_p4_tpa1_tile!(tile, base0, qi * w1_r[1], qi * w1_r[2], qi * w1_r[3], qi * w1_r[4],
                                          xoff, w2_r, yoff, w3_r, zoff)
                end
            else
                q5 = (lane * Int32(13)) >> Int32(6)
                x_rot = lane - Int32(5) * q5
                y_rot = ifelse(q5 >= Int32(5), q5 - Int32(5), q5)
                z_rot = (lane >> Int32(4)) << Int32(1)
                w1_r = _rot5(w1, x_rot); w2_r = _rot5(w2, y_rot); w3_r = _rot5(w3, z_rot)
                xoff = _rot5((Int32(0), Int32(1), Int32(2), Int32(3), Int32(4)), x_rot)
                yoff = _rot5((Int32(0), nx_s, nx_s + nx_s, Int32(3) * nx_s, Int32(4) * nx_s), y_rot)
                zoff = _rot5((Int32(0), nxy_s, nxy_s + nxy_s, Int32(3) * nxy_s, Int32(4) * nxy_s), z_rot)
                if T === Float32
                    qs = qi * scale_q
                    _spread_p5_tpa1_tile_i32!(tile, base0, qs * w1_r[1], qs * w1_r[2], qs * w1_r[3], qs * w1_r[4], qs * w1_r[5],
                                              xoff, w2_r, yoff, w3_r, zoff)
                else
                    _spread_p5_tpa1_tile!(tile, base0, qi * w1_r[1], qi * w1_r[2], qi * w1_r[3], qi * w1_r[4], qi * w1_r[5],
                                          xoff, w2_r, yoff, w3_r, zoff)
                end
            end
        end
        sync_threads()
        inv_scale_q = T === Float32 ? (qmax * 5.9604645f-8) : 1.0f0
        _smem_flush_tile!(grid, tile, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nxy_s, nvox_s,
                          K1, K2, K3, tid0, inv_scale_q, Val(SPREAD_P4_SINGLE_SMEM_THREADS), Val(T === Float32), nx_s)
    else
        if active
            k1k2 = K1 * K2
            if P == 4
                x_rot = lane & Int32(3); y_rot = (lane >> Int32(2)) & Int32(3); z_rot = (lane >> Int32(3)) & Int32(2)
                w1_r = _rot4(w1, x_rot); w2_r = _rot4(w2, y_rot); w3_r = _rot4(w3, z_rot)
                xoff = _rot4(_gather_offsets(Int32(1), b1, K1, Val(4)), x_rot)
                yoff = _rot4(_gather_offsets(K1, b2, K2, Val(4)), y_rot)
                zoff = _rot4(_gather_offsets(k1k2, b3, K3, Val(4)), z_rot)
                _spread_p4_tpa1_glob!(grid, xoff, yoff, zoff,
                                      qi * w1_r[1], qi * w1_r[2], qi * w1_r[3], qi * w1_r[4], w2_r, w3_r)
            else
                _spread_p5_tpa1_glob!(grid, b1, b2, b3, K1, K2, K3, k1k2,
                                      qi * w1[1], qi * w1[2], qi * w1[3], qi * w1[4], qi * w1[5], w2, w3)
            end
        end
    end
    return nothing
end

# Shared tpa1 kernel entry helpers (atom-ordered, coalesced LDG.128 `posq`, and `posq` + `s6_slot`).
@inline function _tpa1_atom_entry!(grid, rx, ry, rz, q, perm, nsup, box,
                                   K1::Int32, K2::Int32, K3::Int32, stencil, ::Val{P}, cap) where {P}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q)
    perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return nothing
    T = eltype(grid); Tr = eltype(rx)
    tid0 = threadIdx().x - Int32(1); warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, Tr, T, lane)
    @inbounds i = perm[(S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)]
    xi = zero(Tr); yi = zero(Tr); zi = zero(Tr); qi = zero(T)
    if i != Int32(0)
        @inbounds (xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = T(q[i]))
    end
    _spread_tpa1_body!(grid, xi, yi, zi, qi, (i != Int32(0)) & (qi != zero(T)),
                       box, inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz,
                       K1, K2, K3, stencil, S_id, tid0, warp_id, lane, nothing, Val(P), cap)
    return nothing
end

@inline function _tpa1_posq_entry!(grid, posq, nsup, box, K1::Int32, K2::Int32, K3::Int32,
                                   stencil, bc, ::Val{P}, cap) where {P}
    nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return nothing
    tid0 = threadIdx().x - Int32(1); warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    xi, yi, zi, qi = _ldg_posq(posq, (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1))
    T = typeof(xi)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, T, T, lane)
    _spread_tpa1_body!(grid, xi, yi, zi, qi, isfinite(xi) & (qi != zero(T)),
                       box, inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz,
                       K1, K2, K3, stencil, S_id, tid0, warp_id, lane, bc, Val(P), cap)
    return nothing
end

@inline function _tpa1_posq_s6_entry!(grid, posq, s6_slot, nsup, box, K1::Int32, K2::Int32, K3::Int32,
                                      stencil, bc, ::Val{P}, cap) where {P}
    s6_slot = _const_ro(s6_slot); nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return nothing
    tid0 = threadIdx().x - Int32(1); warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    xi, yi, zi, _ = _ldg_posq(posq, slot)
    @inbounds wi = s6_slot[slot]
    T = typeof(xi)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, T, T, lane)
    _spread_tpa1_body!(grid, xi, yi, zi, wi, isfinite(xi) & (wi != zero(T)),
                       box, inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz,
                       K1, K2, K3, stencil, S_id, tid0, warp_id, lane, bc, Val(P), cap)
    return nothing
end

# Specialized P = 4 single-mesh super-cluster Int32 SMEM spread kernels.
function _spread_p4_tpa1_supercluster_kernel!(grid, rx, ry, rz, q, perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                              box, K1::Int32, K2::Int32, K3::Int32, stencil::S, cap) where {S}
    _tpa1_atom_entry!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, Val(4), cap)
    return
end

function _spread_p4_tpa1_posq_supercluster_kernel!(grid, posq, nsup::CuDeviceVector{Int32}, box,
                                                   K1::Int32, K2::Int32, K3::Int32, stencil::S, bc, cap) where {S}
    _tpa1_posq_entry!(grid, posq, nsup, box, K1, K2, K3, stencil, bc, Val(4), cap)
    return
end

function _spread_p4_tpa1_posq_s6_supercluster_kernel!(grid, posq, s6_slot, nsup::CuDeviceVector{Int32}, box,
                                                      K1::Int32, K2::Int32, K3::Int32, stencil::S, bc, cap) where {S}
    _tpa1_posq_s6_entry!(grid, posq, s6_slot, nsup, box, K1, K2, K3, stencil, bc, Val(4), cap)
    return
end

# Specialized P = 5 single-mesh super-cluster Int32 SMEM spread kernels (atom-ordered & coalesced posq).
function _spread_p5_supercluster_kernel!(grid, rx, ry, rz, q, perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                         box, K1::Int32, K2::Int32, K3::Int32, stencil::S, cap) where {S}
    _tpa1_atom_entry!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, Val(5), cap)
    return
end

function _spread_p5_posq_supercluster_kernel!(grid, posq, nsup::CuDeviceVector{Int32}, box,
                                              K1::Int32, K2::Int32, K3::Int32, stencil::S, bc, cap) where {S}
    _tpa1_posq_entry!(grid, posq, nsup, box, K1, K2, K3, stencil, bc, Val(5), cap)
    return
end

function _spread_p5_posq_s6_supercluster_kernel!(grid, posq, s6_slot, nsup::CuDeviceVector{Int32}, box,
                                                 K1::Int32, K2::Int32, K3::Int32, stencil::S, bc, cap) where {S}
    _tpa1_posq_s6_entry!(grid, posq, s6_slot, nsup, box, K1, K2, K3, stencil, bc, Val(5), cap)
    return
end

function _spread_supercluster_kernel!(grid, rx, ry, rz, q,
                                      perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                      box, K1::Int32, K2::Int32, K3::Int32,
                                      stencil::S, cap) where {S}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q)
    perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return

    T = eltype(grid); Tr = eltype(rx)
    P = _stencil_order(stencil)
    tid0 = threadIdx().x - Int32(1)
    atom = tid0 >> Int32(2)
    sub = tid0 & Int32(3)
    warp_id = tid0 >> Int32(5)
    lane = tid0 & Int32(31)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, _, _, _ = _mesh_box_inv_warp(box, Tr, T, lane)

    tile = _mesh_smem_tile(T, cap)
    cap_i32 = _cap_i32(cap)

    slot = (S_id - Int32(1)) * Int32(64) + atom + Int32(1)
    @inbounds i = perm[slot]
    xi = zero(Tr); yi = zero(Tr); zi = zero(Tr); qi = zero(T)
    if i != Int32(0)
        @inbounds (xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = T(q[i]))
    end
    active = (i != Int32(0)) & (qi != zero(T))

    u1, u2, u3 = active ? _mesh_xyz_grid_u(xi, yi, zi, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T) : (zero(T), zero(T), zero(T))
    b1 = active ? _wrap_node(_window_base(stencil, u1), K1) : Int32(0)
    b2 = active ? _wrap_node(_window_base(stencil, u2), K2) : Int32(0)
    b3 = active ? _wrap_node(_window_base(stencil, u3), K3) : Int32(0)

    ref1, ref2, ref3 = _smem_pick_ref(b1, b2, b3, active & (sub == Int32(0)), lane, warp_id, Val(8))
    ref1 < Int32(0) && return

    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, _, _ = _smem_tile_bbox(
        b1, b2, b3, ref1, ref2, ref3, active, K1, K2, K3, Int32(P), lane, warp_id,
        0.0f0, 0.0f0, Val(8), Val(4), Val(0))

    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(cap_i32))
    nx_s = nx; nxy_s = nx * ny; nvox_s = unsafe_trunc(Int32, nvox64)
    if use_smem
        nx_s, nxy_s, nvox_s = _spread_pad_x(nx, ny, nz, K1, cap_i32)
        _smem_zero_tile!(tile, nvox_s, tid0, Val(SPREAD_SMEM_THREADS), Val(false))
    end

    w1, w2, w3 = _spread_weights4(stencil, u1, u2, u3, sub)

    if use_smem
        sync_threads()
        lx = d1 - dmin1; ly = d2 - dmin2; lz = d3 - dmin3
        for r in 0:cld(P * P, 4) - 1
            l = sub + Int32(4 * r)
            if active & (l < Int32(P * P))
                j1 = l % Int32(P)
                j2 = l ÷ Int32(P)
                q12 = qi * _tsel(w1, j1) * _tsel(w2, j2)
                base = (lx + j1) + nx_s * ((ly + j2) + ny * lz) + Int32(1)
                _zspread_smem!(tile, base, nxy_s, q12, w3)
            end
        end
        sync_threads()
        _smem_flush_tile!(grid, tile, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nxy_s, nvox_s,
                          K1, K2, K3, tid0, 1.0f0, Val(SPREAD_SMEM_THREADS), Val(false), nx_s)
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
                                K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int, cap::Integer;
                                posq=nothing, s6_slot=nothing, bc=nothing)
    T = eltype(grid); ElemT = T === Float32 ? Int32 : T
    cap_i32 = Int32(cap); shmem = _mesh_tile_shmem_bytes(ElemT, cap_i32, 1)
    bc_use = (bc !== nothing && length(bc[1]) >= nsmax) ? (bc[1], bc[2], bc[3]) : nothing
    if posq !== nothing && s6_slot !== nothing
        box_d = _prep_mesh_box(box, T, T)
        k = @cuda launch=false _spread_p4_tpa1_posq_s6_supercluster_kernel!(
            grid, posq, s6_slot, nsup, box_d, K1, K2, K3, stencil, bc_use, cap_i32)
        _configure_mesh_smem!(k, shmem)
        k(grid, posq, s6_slot, nsup, box_d, K1, K2, K3, stencil, bc_use, cap_i32;
          threads=SPREAD_P4_SINGLE_SMEM_THREADS, blocks=nsmax, shmem)
    elseif posq !== nothing
        box_d = _prep_mesh_box(box, T, T)
        k = @cuda launch=false _spread_p4_tpa1_posq_supercluster_kernel!(
            grid, posq, nsup, box_d, K1, K2, K3, stencil, bc_use, cap_i32)
        _configure_mesh_smem!(k, shmem)
        k(grid, posq, nsup, box_d, K1, K2, K3, stencil, bc_use, cap_i32;
          threads=SPREAD_P4_SINGLE_SMEM_THREADS, blocks=nsmax, shmem)
    else
        box_d = _prep_mesh_box(box, eltype(rx), T)
        k = @cuda launch=false _spread_p4_tpa1_supercluster_kernel!(
            grid, rx, ry, rz, q, perm, nsup, box_d, K1, K2, K3, stencil, cap_i32)
        _configure_mesh_smem!(k, shmem)
        k(grid, rx, ry, rz, q, perm, nsup, box_d, K1, K2, K3, stencil, cap_i32;
          threads=SPREAD_P4_SINGLE_SMEM_THREADS, blocks=nsmax, shmem)
    end
    return nothing
end
_launch_spread_p4_cap!(grid, rx, ry, rz, q, perm, nsup, box,
                       K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int, ::Val{CAP};
                       posq=nothing, s6_slot=nothing, bc=nothing) where {CAP} =
    _launch_spread_p4_cap!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, CAP; posq, s6_slot, bc)

@inline function _p5_single_tile_tier(N::Integer, K1::Integer, K2::Integer, K3::Integer)
    M = Float64(K1) * Float64(K2) * Float64(K3)
    side = cbrt(64.0 * M / Float64(max(N, 1))) + 4.0
    v = side * side * side
    v <= 1060.0 && return 1
    v <= 1350.0 && return 2
    return 3
end

function _launch_spread_p5_cap!(grid, rx, ry, rz, q, perm, nsup, box,
                                K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int, cap::Integer;
                                posq=nothing, s6_slot=nothing, bc=nothing)
    T = eltype(grid); ElemT = T === Float32 ? Int32 : T
    cap_i32 = Int32(cap); shmem = _mesh_tile_shmem_bytes(ElemT, cap_i32, 1)
    bc_use = (bc !== nothing && length(bc[1]) >= nsmax) ? (bc[1], bc[2], bc[3]) : nothing
    if posq !== nothing && s6_slot !== nothing
        box_d = _prep_mesh_box(box, T, T)
        k = @cuda launch=false _spread_p5_posq_s6_supercluster_kernel!(
            grid, posq, s6_slot, nsup, box_d, K1, K2, K3, stencil, bc_use, cap_i32)
        _configure_mesh_smem!(k, shmem)
        k(grid, posq, s6_slot, nsup, box_d, K1, K2, K3, stencil, bc_use, cap_i32;
          threads=SPREAD_P4_SINGLE_SMEM_THREADS, blocks=nsmax, shmem)
    elseif posq !== nothing
        box_d = _prep_mesh_box(box, T, T)
        k = @cuda launch=false _spread_p5_posq_supercluster_kernel!(
            grid, posq, nsup, box_d, K1, K2, K3, stencil, bc_use, cap_i32)
        _configure_mesh_smem!(k, shmem)
        k(grid, posq, nsup, box_d, K1, K2, K3, stencil, bc_use, cap_i32;
          threads=SPREAD_P4_SINGLE_SMEM_THREADS, blocks=nsmax, shmem)
    else
        box_d = _prep_mesh_box(box, eltype(rx), T)
        k = @cuda launch=false _spread_p5_supercluster_kernel!(
            grid, rx, ry, rz, q, perm, nsup, box_d, K1, K2, K3, stencil, cap_i32)
        _configure_mesh_smem!(k, shmem)
        k(grid, rx, ry, rz, q, perm, nsup, box_d, K1, K2, K3, stencil, cap_i32;
          threads=SPREAD_P4_SINGLE_SMEM_THREADS, blocks=nsmax, shmem)
    end
    return nothing
end
_launch_spread_p5_cap!(grid, rx, ry, rz, q, perm, nsup, box,
                       K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int, ::Val{CAP};
                       posq=nothing, s6_slot=nothing, bc=nothing) where {CAP} =
    _launch_spread_p5_cap!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, CAP; posq, s6_slot, bc)

function _launch_spread_tpa1_dispatch!(grid, rx, ry, rz, q, perm, nsup, box,
                                       K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int,
                                       ::Val{P}, cap::Int; posq=nothing, s6_slot=nothing, bc=nothing) where {P}
    P == 4 ? _launch_spread_p4_cap!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, cap; posq, s6_slot, bc) :
    P == 5 ? _launch_spread_p5_cap!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, cap; posq, s6_slot, bc) :
             _launch_spread_p6_cap!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, cap; posq, s6_slot, bc)
    return nothing
end

function _launch_spread_supercluster!(grid, rx, ry, rz, q, perm, nsup, box,
                                      K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int;
                                      posq=nothing, s6_slot=nothing, bc=nothing, nvox_act=nothing)
    T = eltype(grid)
    P = _stencil_order(stencil)
    N = rx !== nothing ? length(rx) : (perm !== nothing ? length(perm) : length(posq))
    cap = _mesh_dyn_cap(P, T, N, K1, K2, K3, nvox_act)
    if P == 4 || P == 5 || P == 6
        tpa = _select_mesh_tpa_v15_dev(P, cld(N, 64), cap, T)
        if tpa == 1
            if P == 4
                _launch_spread_tpa1_dispatch!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, Val(4), cap; posq, s6_slot, bc)
            elseif P == 5
                _launch_spread_tpa1_dispatch!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, Val(5), cap; posq, s6_slot, bc)
            else
                _launch_spread_tpa1_dispatch!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, Val(6), cap; posq, s6_slot, bc)
            end
        elseif P == 4
            _launch_spread_tpa_dispatch!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, Val(4), cap, tpa; posq, s6_slot, bc)
        elseif P == 5
            _launch_spread_tpa_dispatch!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, Val(5), cap, tpa; posq, s6_slot, bc)
        else
            _launch_spread_tpa_dispatch!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, Val(6), cap, tpa; posq, s6_slot, bc)
        end
    else
        cap_i32 = Int32(cap); shmem = _mesh_tile_shmem_bytes(T, cap_i32, 1)
        box_d = _prep_mesh_box(box, eltype(rx), T)
        k = @cuda launch=false _spread_supercluster_kernel!(
            grid, rx, ry, rz, q, perm, nsup, box_d, K1, K2, K3, stencil, cap_i32)
        _configure_mesh_smem!(k, shmem)
        k(grid, rx, ry, rz, q, perm, nsup, box_d, K1, K2, K3, stencil, cap_i32;
          threads=SPREAD_SMEM_THREADS, blocks=nsmax, shmem)
    end
    return nothing
end
