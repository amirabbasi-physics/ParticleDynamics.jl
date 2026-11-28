# ==============================================================================
#   Fused Dual-Mesh Spread, Spectral Solve, and Transform Launchers
# ==============================================================================

@inline _zoffsets(stride::Int32, k3::Int32, K3::Int32, ::Val{P}) where {P} =
    ntuple(j -> stride * _wrap_node(k3 + Int32(j - 1), K3), Val(P))

@inline _zspread_off!(grid, base, zoff::NTuple{P,Int32}, q12, w3::NTuple{P}) where {P} =
    (ntuple(j -> (Definitions.@red grid[base + zoff[j]] += q12 * w3[j]; nothing), Val(P)); nothing)

@inline function _smem_zero_dual_tile!(tile_q, tile_d, nvox::Int32, tid0::Int32,
                                       ::Val{THREADS}, ::Val{UNROLL4}) where {THREADS,UNROLL4}
    z = zero(eltype(tile_q))
    idx = tid0 + Int32(1)
    if UNROLL4
        s1 = Int32(THREADS); s2 = Int32(2 * THREADS); s3 = Int32(3 * THREADS); s4 = Int32(4 * THREADS)
        while idx + s3 <= nvox
            @inbounds begin
                tile_q[idx] = z; tile_d[idx] = z
                tile_q[idx + s1] = z; tile_d[idx + s1] = z
                tile_q[idx + s2] = z; tile_d[idx + s2] = z
                tile_q[idx + s3] = z; tile_d[idx + s3] = z
            end
            idx += s4
        end
    end
    while idx <= nvox
        @inbounds begin
            tile_q[idx] = z; tile_d[idx] = z
        end
        idx += Int32(THREADS)
    end
    return nothing
end

@inline function _smem_flush_dual_tile!(grid_q, grid_d, tile_q, tile_d,
                                        ref1::Int32, ref2::Int32, ref3::Int32,
                                        dmin1::Int32, dmin2::Int32, dmin3::Int32,
                                        nx::Int32, ny::Int32, nz::Int32, nxy::Int32, nvox::Int32,
                                        K1::Int32, K2::Int32, K3::Int32, tid0::Int32,
                                        inv_scale_q::Float32, inv_scale_d::Float32,
                                        ::Val{THREADS}, ::Val{I32_SCALED}) where {THREADS,I32_SCALED}
    ox = _wrap_node(ref1 + dmin1, K1)
    oy = _wrap_node(ref2 + dmin2, K2)
    oz = _wrap_node(ref3 + dmin3, K3)
    k1k2 = K1 * K2
    z_tile = I32_SCALED ? Int32(0) : zero(eltype(tile_q))
    dx, dy, dz, sdx, sdy, sdz = _init_tile_cursor(tid0, Int32(THREADS), nx, nxy)
    idx0 = tid0
    if (ox + nx <= K1) & (oy + ny <= K2) & (oz + nz <= K3)
        gidx = ox + K1 * oy + k1k2 * oz + Int32(1) + dx + K1 * dy + k1k2 * dz
        gstep = sdx + K1 * sdy + k1k2 * sdz
        gx_wrap = K1 - nx; gy_wrap = k1k2 - K1 * ny
        while idx0 < nvox
            @inbounds begin
                rq = tile_q[idx0 + Int32(1)]
                rd = tile_d[idx0 + Int32(1)]
            end
            if rq != z_tile
                vq = I32_SCALED ? (Float32(rq) * inv_scale_q) : rq
                Definitions.@red grid_q[gidx] += vq
            end
            if rd != z_tile
                vd = I32_SCALED ? (Float32(rd) * inv_scale_d) : rd
                Definitions.@red grid_d[gidx] += vd
            end
            idx0 += Int32(THREADS)
            gidx, dx, dy = _step_nowrap_gidx(gidx, dx, dy, gstep, sdx, sdy, nx, ny, gx_wrap, gy_wrap)
        end
    else
        while idx0 < nvox
            @inbounds begin
                rq = tile_q[idx0 + Int32(1)]
                rd = tile_d[idx0 + Int32(1)]
            end
            if (rq != z_tile) | (rd != z_tile)
                gx = ox + dx; gx = ifelse(gx >= K1, gx - K1, gx)
                gy = oy + dy; gy = ifelse(gy >= K2, gy - K2, gy)
                gz = oz + dz; gz = ifelse(gz >= K3, gz - K3, gz)
                gidx = gx + K1 * gy + k1k2 * gz + Int32(1)
                if rq != z_tile
                    vq = I32_SCALED ? (Float32(rq) * inv_scale_q) : rq
                    Definitions.@red grid_q[gidx] += vq
                end
                if rd != z_tile
                    vd = I32_SCALED ? (Float32(rd) * inv_scale_d) : rd
                    Definitions.@red grid_d[gidx] += vd
                end
            end
            idx0 += Int32(THREADS)
            dx, dy, dz = _step_tile_cursor(dx, dy, dz, sdx, sdy, sdz, nx, ny)
        end
    end
    return nothing
end

function _spread_dual_lines_kernel!(grid_q, grid_d, rx, ry, rz, q, s6, order,
                                    box, K1::Int32, K2::Int32, K3::Int32, stencil::S) where {S}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    q = _const_ro(q); s6 = _const_ro(s6); order = _const_ro(order); box = _const_ro(box)
    T = eltype(rx)
    P = _stencil_order(stencil)
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    inv_Lx = one(T) / Lx; inv_Ly = one(T) / Ly; inv_Lz = one(T) / Lz
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x - Int32(1)
    t = tid ÷ Int32(MESH_LANES) + Int32(1); lane = tid % Int32(MESH_LANES)
    active = t <= length(order)
    @inbounds begin
        i = order[active ? t : Int32(1)]
        qi = active ? q[i] : zero(T)
        s6i = active ? s6[i] : zero(T)
        xi = rx[i]; yi = ry[i]; zi = rz[i]
        u1 = _grid_coordinate_inv(xi, inv_Lx, K1); u2 = _grid_coordinate_inv(yi, inv_Ly, K2); u3 = _grid_coordinate_inv(zi, inv_Lz, K3)
        wl, o = _lane_weights_val(stencil, u1, u2, u3, lane)
        k1 = _window_base(stencil, u1); k2 = _window_base(stencil, u2); k3 = _window_base(stencil, u3)
        w3 = ntuple(k -> _lane_shfl(wl[3], o[3] + Int32(k)), Val(P))
        zoff = _zoffsets(K1 * K2, k3, K3, Val(P))
        for r in 0:cld(P * P, MESH_LANES) - 1
            l = lane + Int32(r * MESH_LANES)
            j1 = P == 4 ? (l & Int32(3)) : (l % Int32(P))
            j2 = P == 4 ? (l >> Int32(2)) : min(l ÷ Int32(P), Int32(P - 1))
            wx = _lane_shfl(wl[1], o[1] + j1 + Int32(1)); wy = _lane_shfl(wl[2], o[2] + j2 + Int32(1))
            if active && (P == 4 || l < Int32(P * P))
                n1 = _wrap_node(k1 + j1, K1); n2 = _wrap_node(k2 + j2, K2)
                base = n1 + K1 * n2 + Int32(1)
                wxy = wx * wy
                qi != zero(T) && _zspread_off!(grid_q, base, zoff, qi * wxy, w3)
                s6i != zero(T) && _zspread_off!(grid_d, base, zoff, s6i * wxy, w3)
            end
        end
    end
    return
end

function _spread_dual_supercluster_kernel!(grid_q, grid_d, rx, ry, rz, q, s6,
                                           perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                           box, K1::Int32, K2::Int32, K3::Int32,
                                           stencil::S, ::Val{CAP}) where {S,CAP}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    q = _const_ro(q); s6 = _const_ro(s6); perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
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

    tile_q = CuStaticSharedArray(T, CAP)
    tile_d = CuStaticSharedArray(T, CAP)

    slot = (S_id - Int32(1)) * Int32(64) + atom + Int32(1)
    @inbounds i = perm[slot]
    xi = zero(T); yi = zero(T); zi = zero(T); qi = zero(T); s6i = zero(T)
    if i != Int32(0)
        @inbounds begin
            xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = q[i]; s6i = s6[i]
        end
    end
    active = (i != Int32(0)) & ((qi != zero(T)) | (s6i != zero(T)))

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

    if use_smem
        _smem_zero_dual_tile!(tile_q, tile_d, unsafe_trunc(Int32, nvox64), tid0, Val(SPREAD_SMEM_THREADS), Val(false))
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
                wxy = _tsel(w1, j1) * _tsel(w2, j2)
                base = (lx + j1) + nx * ((ly + j2) + ny * lz) + Int32(1)
                qi != zero(T) && _zspread_smem!(tile_q, base, nxy, qi * wxy, w3)
                s6i != zero(T) && _zspread_smem!(tile_d, base, nxy, s6i * wxy, w3)
            end
        end
        sync_threads()
        _smem_flush_dual_tile!(grid_q, grid_d, tile_q, tile_d, ref1, ref2, ref3,
                               dmin1, dmin2, dmin3, nx, ny, nz, nxy, nvox,
                               K1, K2, K3, tid0, 1.0f0, 1.0f0, Val(SPREAD_SMEM_THREADS), Val(false))
    else
        zoff = _zoffsets(K1 * K2, b3, K3, Val(P))
        for r in 0:cld(P * P, 4) - 1
            l = sub + Int32(4 * r)
            if active & (l < Int32(P * P))
                j1 = l % Int32(P)
                j2 = l ÷ Int32(P)
                n1 = _wrap_node(b1 + j1, K1)
                n2 = _wrap_node(b2 + j2, K2)
                base = n1 + K1 * n2 + Int32(1)
                wxy = _tsel(w1, j1) * _tsel(w2, j2)
                qi != zero(T) && _zspread_off!(grid_q, base, zoff, qi * wxy, w3)
                s6i != zero(T) && _zspread_off!(grid_d, base, zoff, s6i * wxy, w3)
            end
        end
    end
    return
end

# Shared P = 4 dual-mesh super-cluster SMEM spread body (128 threads/block = tpa2,
# 32-way collision-free warp rotation across (sub, y_rot, z_rot), complete skip when
# `!block_has_d` / `!block_has_q`, 4x unrolled tile zeroing, hoisted scale factors,
# 40-mul tile spread, incremental NOWRAP flush, 0 B local spills).
@inline function _spread_dual_p4_body!(grid_q, grid_d, xi::T, yi::T, zi::T, qi::T, s6i::T,
                                       has_q::Bool, has_d::Bool, inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                       K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                       S_id::Int32, tid0::Int32, sub::Int32, warp_id::Int32,
                                       lane::Int32, atom_w::Int32, bc, ::Val{CAP}) where {T,S,CAP}
    tile_q = CuStaticSharedArray(T === Float32 ? Int32 : T, CAP)
    tile_d = CuStaticSharedArray(T === Float32 ? Int32 : T, CAP)
    active = has_q | has_d

    b1, t1 = active ? _grid_cell_p4(stencil, xi, inv_Lx, K1) : (Int32(0), zero(T))
    b2, t2 = active ? _grid_cell_p4(stencil, yi, inv_Ly, K2) : (Int32(0), zero(T))
    b3, t3 = active ? _grid_cell_p4(stencil, zi, inv_Lz, K3) : (Int32(0), zero(T))

    ref1, ref2, ref3 = _smem_ref_or_pick(bc, b1, b2, b3, active & (sub == Int32(0)), inv_Lx, inv_Ly, inv_Lz,
                                         K1, K2, K3, stencil, S_id, lane, warp_id, Val(4))
    ref1 < Int32(0) && return

    qm = (T === Float32 && has_q) ? abs(Float32(qi)) : 0.0f0
    dm = (T === Float32 && has_d) ? abs(Float32(s6i)) : 0.0f0
    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, block_has_q, block_has_d, qmax, dmax = _smem_dual_tile_bbox(
        b1, b2, b3, ref1, ref2, ref3, has_q, has_d, K1, K2, K3, Int32(4), lane, warp_id,
        qm, dm, Val(T === Float32 ? 2 : 0))
    !(block_has_q | block_has_d) && return

    q_ok = !block_has_q | ((qmax > 1.0f-20) & (qmax < 1.0f20))
    d_ok = !block_has_d | ((dmax > 1.0f-20) & (dmax < 1.0f20))
    scale_ok = T === Float32 ? (q_ok & d_ok) : true
    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(CAP)) & scale_ok
    scale_q = (T === Float32 && use_smem && block_has_q) ? (16777216.0f0 / qmax) : 0.0f0
    scale_d = (T === Float32 && use_smem && block_has_d) ? (16777216.0f0 / dmax) : 0.0f0

    if use_smem
        nvox = unsafe_trunc(Int32, nvox64)
        if block_has_q & block_has_d
            _smem_zero_dual_tile!(tile_q, tile_d, nvox, tid0, Val(SPREAD_P4_SMEM_THREADS), Val(true))
        elseif block_has_q
            _smem_zero_tile!(tile_q, nvox, tid0, Val(SPREAD_P4_SMEM_THREADS), Val(true))
        else
            _smem_zero_tile!(tile_d, nvox, tid0, Val(SPREAD_P4_SMEM_THREADS), Val(true))
        end
    end

    wx_a, wx_b, w2, w3 = _spread_weights2_cell(stencil, t1, t2, t3, sub)
    j1a = sub
    j1b = Int32(3) - sub

    if use_smem
        sync_threads()
        nvox = unsafe_trunc(Int32, nvox64)
        nxy = nx * ny
        if active
            y_rot = atom_w & Int32(3)
            z_rot = (atom_w >> Int32(2)) & Int32(3)
            w2_r = _rot4(w2, y_rot)
            w3_r = _rot4(w3, z_rot)
            dx_ab = j1b - j1a
            base = (d1 - dmin1 + j1a) + nx * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
            yoff = _rot4((Int32(0), nx, nx + nx, Int32(3) * nx), y_rot)
            zoff = _rot4((Int32(0), nxy, nxy + nxy, Int32(3) * nxy), z_rot)
            if has_q
                if T === Float32
                    qs = qi * scale_q
                    _spread_p4_tile_i32!(tile_q, base, dx_ab, qs * wx_a, qs * wx_b, w2_r, yoff, w3_r, zoff)
                else
                    _spread_p4_tile!(tile_q, base, dx_ab, qi * wx_a, qi * wx_b, w2_r, yoff, w3_r, zoff)
                end
            end
            if has_d
                if T === Float32
                    ds = s6i * scale_d
                    _spread_p4_tile_i32!(tile_d, base, dx_ab, ds * wx_a, ds * wx_b, w2_r, yoff, w3_r, zoff)
                else
                    _spread_p4_tile!(tile_d, base, dx_ab, s6i * wx_a, s6i * wx_b, w2_r, yoff, w3_r, zoff)
                end
            end
        end
        sync_threads()
        inv_scale_q = T === Float32 ? (qmax * 5.9604645f-8) : 1.0f0
        inv_scale_d = T === Float32 ? (dmax * 5.9604645f-8) : 1.0f0
        if block_has_q & block_has_d
            _smem_flush_dual_tile!(grid_q, grid_d, tile_q, tile_d, ref1, ref2, ref3,
                                   dmin1, dmin2, dmin3, nx, ny, nz, nxy, nvox,
                                   K1, K2, K3, tid0, inv_scale_q, inv_scale_d,
                                   Val(SPREAD_P4_SMEM_THREADS), Val(T === Float32))
        elseif block_has_q
            _smem_flush_tile!(grid_q, tile_q, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nxy, nvox,
                              K1, K2, K3, tid0, inv_scale_q, Val(SPREAD_P4_SMEM_THREADS), Val(T === Float32))
        else
            _smem_flush_tile!(grid_d, tile_d, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nxy, nvox,
                              K1, K2, K3, tid0, inv_scale_d, Val(SPREAD_P4_SMEM_THREADS), Val(T === Float32))
        end
    else
        if active
            k1k2_g = K1 * K2
            has_q && _spread_p4_glob!(grid_q, b1, b2, b3, K1, K2, K3, k1k2_g, j1a, j1b, qi * wx_a, qi * wx_b, w2, w3)
            has_d && _spread_p4_glob!(grid_d, b1, b2, b3, K1, K2, K3, k1k2_g, j1a, j1b, s6i * wx_a, s6i * wx_b, w2, w3)
        end
    end
    return nothing
end

# Specialized P = 4 dual-mesh super-cluster SMEM spread (atom-ordered rx, ry, rz, q, s6 + perm).
function _spread_dual_p4_supercluster_kernel!(grid_q, grid_d, rx, ry, rz, q, s6,
                                              perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                              box, K1::Int32, K2::Int32, K3::Int32,
                                              stencil::S, ::Val{CAP}) where {S,CAP}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    q = _const_ro(q); s6 = _const_ro(s6); perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return

    T = eltype(rx)
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    inv_Lx = one(T) / Lx; inv_Ly = one(T) / Ly; inv_Lz = one(T) / Lz
    tid0 = threadIdx().x - Int32(1)
    atom = tid0 >> Int32(1); sub = tid0 & Int32(1)
    warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31); atom_w = lane >> Int32(1)

    slot_off = _remap_c8(atom)
    @inbounds i = perm[(S_id - Int32(1)) * Int32(64) + slot_off + Int32(1)]
    xi = zero(T); yi = zero(T); zi = zero(T); qi = zero(T); s6i = zero(T)
    if i != Int32(0)
        @inbounds begin
            xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = q[i]; s6i = s6[i]
        end
    end
    has_q = (i != Int32(0)) & (qi != zero(T))
    has_d = (i != Int32(0)) & (s6i != zero(T))
    _spread_dual_p4_body!(grid_q, grid_d, xi, yi, zi, qi, s6i, has_q, has_d,
                          inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil,
                          S_id, tid0, sub, warp_id, lane, atom_w, nothing, Val(CAP))
    return
end

# Coalesced LDG.128 `posq` + LDG.32 `s6_slot` P = 4 dual-mesh spread (zero `perm` load).
function _spread_dual_p4_posq_supercluster_kernel!(grid_q, grid_d, posq, s6_slot,
                                                   nsup::CuDeviceVector{Int32},
                                                   box, K1::Int32, K2::Int32, K3::Int32,
                                                   stencil::S, bc, ::Val{CAP}) where {S,CAP}
    s6_slot = _const_ro(s6_slot); nsup = _const_ro(nsup); box = _const_ro(box)
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return

    tid0 = threadIdx().x - Int32(1)
    atom = tid0 >> Int32(1); sub = tid0 & Int32(1)
    warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31); atom_w = lane >> Int32(1)

    slot = (S_id - Int32(1)) * Int32(64) + _remap_c8(atom) + Int32(1)
    xi, yi, zi, qi = _ldg_posq(posq, slot)
    @inbounds s6i = s6_slot[slot]
    T = typeof(xi)
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    inv_Lx = one(T) / Lx; inv_Ly = one(T) / Ly; inv_Lz = one(T) / Lz
    live = isfinite(xi)
    has_q = live & (qi != zero(T))
    has_d = live & (s6i != zero(T))
    _spread_dual_p4_body!(grid_q, grid_d, xi, yi, zi, qi, s6i, has_q, has_d,
                          inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil,
                          S_id, tid0, sub, warp_id, lane, atom_w, bc, Val(CAP))
    return
end

function _solve_dual_kernel!(spec_q, spec_d, G_q, Vc_q, G_d, Vc_d, acc::CuDeviceVector{Float64},
                             K1::Int32, K2::Int32, K3::Int32, ::Val{ENERGY}) where {ENERGY}
    G_q = _const_ro(G_q); Vc_q = _const_ro(Vc_q); G_d = _const_ro(G_d); Vc_d = _const_ro(Vc_d)
    K1h = (K1 >> Int32(1)) + Int32(1)
    K2h = (K2 >> Int32(1)) + Int32(1)
    nmodes = K1h * K2 * K3
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    e = 0.0; v1 = 0.0; v2 = 0.0; v3 = 0.0; v4 = 0.0; v5 = 0.0; v6 = 0.0
    if idx <= nmodes
        @inbounds begin
            zq = spec_q[idx]; zd = spec_d[idx]
            z0 = idx - Int32(1)
            m1 = z0 % K1h
            rest = z0 ÷ K1h
            m2 = rest % K2
            m3 = rest ÷ K2
            neg2 = m2 > (K2 >> Int32(1))
            neg3 = m3 > (K3 >> Int32(1))
            ky_o = neg2 ? (K2 - m2) : m2
            kz_o = neg3 ? (K3 - m3) : m3
            oct = m1 + K1h * (ky_o + K2h * kz_o) + Int32(1)
            Gmq = G_q[oct]; Gmd = G_d[oct]
            if ENERGY
                w = (m1 == Int32(0)) | (iseven(K1) & (m1 == (K1 >> Int32(1)))) ? 0.5 : 1.0
                aq = w * Float64(abs2(zq)); ad = w * Float64(abs2(zd))
                aq2 = neg2 ? -aq : aq; ad2 = neg2 ? -ad : ad
                aq3 = neg3 ? -aq : aq; ad3 = neg3 ? -ad : ad
                aq23 = (neg2 != neg3) ? -aq : aq; ad23 = (neg2 != neg3) ? -ad : ad
                e = aq * Float64(Gmq) + ad * Float64(Gmd)
                v1 = aq * Float64(Vc_q[1, oct]) + ad * Float64(Vc_d[1, oct])
                v2 = aq * Float64(Vc_q[2, oct]) + ad * Float64(Vc_d[2, oct])
                v3 = aq * Float64(Vc_q[3, oct]) + ad * Float64(Vc_d[3, oct])
                v4 = aq2 * Float64(Vc_q[4, oct]) + ad2 * Float64(Vc_d[4, oct])
                v5 = aq3 * Float64(Vc_q[5, oct]) + ad3 * Float64(Vc_d[5, oct])
                v6 = aq23 * Float64(Vc_q[6, oct]) + ad23 * Float64(Vc_d[6, oct])
            end
            spec_q[idx] = zq * Gmq
            spec_d[idx] = zd * Gmd
        end
    end
    ENERGY && _block_accumulate7!(acc, (e, v1, v2, v3, v4, v5, v6))
    return
end

function _launch_spread_dual_p4_cap!(grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box,
                                     K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int,
                                     ::Val{CAP}; posq=nothing, s6_slot=nothing, bc=nothing) where {CAP}
    bc_use = (bc !== nothing && length(bc[1]) >= nsmax) ? bc : nothing
    if posq !== nothing && s6_slot !== nothing
        k = @cuda launch=false _spread_dual_p4_posq_supercluster_kernel!(
            grid_q, grid_d, posq, s6_slot, nsup, box, K1, K2, K3, stencil, bc_use, Val(CAP))
        _configure_mesh_smem!(k)
        k(grid_q, grid_d, posq, s6_slot, nsup, box, K1, K2, K3, stencil, bc_use, Val(CAP);
          threads=SPREAD_P4_SMEM_THREADS, blocks=nsmax)
    else
        k = @cuda launch=false _spread_dual_p4_supercluster_kernel!(
            grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box, K1, K2, K3, stencil, Val(CAP))
        _configure_mesh_smem!(k)
        k(grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box, K1, K2, K3, stencil, Val(CAP);
          threads=SPREAD_P4_SMEM_THREADS, blocks=nsmax)
    end
    return nothing
end

function dual_mesh_transform!(dw::DualMeshWorkspace{T}, sq::ElectrostaticsSolver{T}, sd::DispersionSolver{T},
                              rx, ry, rz, q, s6, compute_energy::Bool, order;
                              geom=nothing, part::Symbol=:all, perm=nothing, nsup=nothing,
                              virial::Bool=compute_energy, posq=nothing, s6_slot=nothing, bc=nothing) where {T}
    K1, K2, K3 = Int32.(dw.mesh)
    Lb = geom === nothing ? T.(sq.box) : geom
    N = length(rx)
    part === :clear && (fill!(dw.grid2, zero(T)); return nothing)
    (part === :fft || part === :post_solve) && @goto transforms
    part === :spread_only || fill!(dw.grid2, zero(T))
    P = _stencil_order(sq.stencil)
    nref = perm !== nothing ? length(perm) : (posq !== nothing ? length(posq) : 0)
    use_posq = posq !== nothing && s6_slot !== nothing && eltype(posq) === NTuple{4,T} && eltype(s6_slot) === T &&
               P == 4 && nref >= 64 && length(posq) >= nref && length(s6_slot) >= nref
    if sq.smem_mesh && sd.smem_mesh && nsup !== nothing && (perm !== nothing || use_posq) &&
       _smem_mesh_dense(N, K1, K2, K3, P, _spread_dual_tile_cap_int(T, P))
        nsmax = nref ÷ 64
        if nsmax > 0
            if P == 4
                posq_u = use_posq ? posq : nothing
                s6_u = use_posq ? s6_slot : nothing
                if T === Float32
                    tier = _p4_dual_tile_tier(N, K1, K2, K3)
                    if tier == 1
                        _launch_spread_dual_p4_cap!(dw.grid_q_flat, dw.grid_d_flat, rx, ry, rz, q, s6, perm, nsup,
                                                    Lb, K1, K2, K3, sq.stencil, nsmax, Val(SPREAD_P4_DUAL_SMALL_TILE_CAP_F32);
                                                    posq=posq_u, s6_slot=s6_u, bc=bc)
                    elseif tier == 2
                        _launch_spread_dual_p4_cap!(dw.grid_q_flat, dw.grid_d_flat, rx, ry, rz, q, s6, perm, nsup,
                                                    Lb, K1, K2, K3, sq.stencil, nsmax, Val(SPREAD_P4_DUAL_MED_TILE_CAP_F32);
                                                    posq=posq_u, s6_slot=s6_u, bc=bc)
                    else
                        _launch_spread_dual_p4_cap!(dw.grid_q_flat, dw.grid_d_flat, rx, ry, rz, q, s6, perm, nsup,
                                                    Lb, K1, K2, K3, sq.stencil, nsmax, Val(SPREAD_P4_DUAL_TILE_CAP_F32);
                                                    posq=posq_u, s6_slot=s6_u, bc=bc)
                    end
                else
                    _launch_spread_dual_p4_cap!(dw.grid_q_flat, dw.grid_d_flat, rx, ry, rz, q, s6, perm, nsup,
                                                Lb, K1, K2, K3, sq.stencil, nsmax, _spread_dual_tile_cap(T, Val(4));
                                                posq=posq_u, s6_slot=s6_u, bc=bc)
                end
            else
                cap = _spread_dual_tile_cap(T)
                k = @cuda launch=false _spread_dual_supercluster_kernel!(
                    dw.grid_q_flat, dw.grid_d_flat, rx, ry, rz, q, s6, perm, nsup,
                    Lb, K1, K2, K3, sq.stencil, cap)
                _configure_mesh_smem!(k)
                k(dw.grid_q_flat, dw.grid_d_flat, rx, ry, rz, q, s6, perm, nsup,
                  Lb, K1, K2, K3, sq.stencil, cap;
                  threads=SPREAD_SMEM_THREADS, blocks=nsmax)
            end
        end
    else
        @cuda threads=128 blocks=cld(N * MESH_LANES, 128) _spread_dual_lines_kernel!(
            dw.grid_q_flat, dw.grid_d_flat, rx, ry, rz, q, s6, order, Lb, K1, K2, K3, sq.stencil)
    end
    (part === :spread || part === :spread_only) && return nothing
    @label transforms
    if dw.use_compact_fft && dw.compact_fft !== nothing
        if part === :pre_solve
            _compact_fft_fwd_dual!(dw.compact_fft, dw.grid2_flat, dw.spec2_flat)
        elseif part === :post_solve
            _compact_fft_solve_bwd_dual!(dw.compact_fft, dw.grid2_flat, dw.spec2_flat,
                                         sq.ws.G, sq.ws.Vc, sd.ws.G, sd.ws.Vc, dw.acc, compute_energy; virial)
        else
            _compact_fft_solve_dual!(dw.compact_fft, dw.grid2_flat, dw.spec2_flat,
                                     sq.ws.G, sq.ws.Vc, sd.ws.G, sd.ws.Vc, dw.acc, compute_energy; virial)
        end
        return nothing
    end
    part === :post_solve || mul!(dw.spec2, dw.plan_fwd, dw.grid2)
    part === :pre_solve && return nothing
    nmodes = Int32(length(dw.spec_q_flat))
    compute_energy && fill!(dw.acc, 0.0)
    mthreads, mblocks = _launch1d(nmodes, 256)
    @cuda threads=mthreads blocks=mblocks _solve_dual_kernel!(
        dw.spec_q_flat, dw.spec_d_flat, sq.ws.G, sq.ws.Vc, sd.ws.G, sd.ws.Vc,
        dw.acc, K1, K2, K3, Val(compute_energy))
    _c2r!(dw.grid2, dw.plan_bwd, dw.spec2)
    return nothing
end
