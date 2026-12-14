# ==============================================================================
#   Fused Dual-Mesh Gather Kernels, Global Virial Store, and Launchers
# ==============================================================================

@inline function _zgather_dual_off(grid_q, grid_d, base::Int32, zoff::NTuple{P,Int32},
                                   qi::T, s6i::T, has_q::Bool, has_d::Bool,
                                   w3::NTuple{P,T}, d3::NTuple{P,T}) where {P,T}
    c = ntuple(Val(P)) do j
        l = base + zoff[j]
        v = has_q ? qi * (@inbounds grid_q[l]) : zero(T)
        has_d ? muladd(s6i, (@inbounds grid_d[l]), v) : v
    end
    return sum(ntuple(j -> w3[j] * c[j], Val(P))), sum(ntuple(j -> d3[j] * c[j], Val(P)))
end

@inline function _write_dual_gather_out!(fx, fy, fz, Epot, i::Int32, qi::T, s6i::T, active::Bool,
                                         fx_acc::T, fy_acc::T, fz_acc::T, em_acc::T,
                                         K1::Int32, K2::Int32, K3::Int32,
                                         Lx::T, Ly::T, Lz::T, inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                         bgq_v::Float64, bgd_v::Float64, f_scale,
                                         ::Val{ENERGY}, ::Val{SET}, box=nothing) where {T,ENERGY,SET}
    @inbounds begin
        cx, cy, cz = _mesh_grad_to_cart(_apply_fscale(fx_acc, f_scale), _apply_fscale(fy_acc, f_scale),
                                        _apply_fscale(fz_acc, f_scale), K1, K2, K3, box, inv_Lx, inv_Ly, inv_Lz)
        fmx = -cx; fmy = -cy; fmz = -cz
        if SET
            fx[i] = fmx; fy[i] = fmy; fz[i] = fmz
        elseif active
            fx[i] += fmx; fy[i] += fmy; fz[i] += fmz
        end
        if ENERGY && (SET || active)
            invV = 1.0 / (Float64(Lx) * Float64(Ly) * Float64(Lz))
            em = T(0.5) * em_acc + T(bgq_v * invV) * qi + T(bgd_v * invV) * s6i
            Epot[i] = SET ? em : (Epot[i] + em)
        end
    end
    return nothing
end

@inline function _gather_ad_dual_lines_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6, order,
                                       grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32,
                                       stencil::S, bgq_v::Float64, bgd_v::Float64,
                                       ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,ENERGY,SET}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    q = _const_ro(q); s6 = _const_ro(s6); order = _const_ro(order)
    grid_q = _const_ro(grid_q); grid_d = _const_ro(grid_d); box = _const_ro(box)
    T = eltype(grid_q); Tr = eltype(rx)
    P = _stencil_order(stencil)
    @inbounds Lx_b, Ly_b, Lz_b = _mesh_box_lengths(box)
    Lx = T(Lx_b); Ly = T(Ly_b); Lz = T(Lz_b)
    wlane = (threadIdx().x - Int32(1)) & Int32(31)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, Tr, T, wlane)
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x - Int32(1)
    t = tid ÷ Int32(MESH_LANES) + Int32(1); lane = tid % Int32(MESH_LANES)
    active = t <= length(order)
    em_acc = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    @inbounds begin
        i = order[active ? t : Int32(1)]
        qi = active ? T(q[i]) : zero(T)
        s6i = active ? T(s6[i]) : zero(T)
        u1, u2, u3 = _mesh_xyz_grid_u(rx[i], ry[i], rz[i], box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T)
        wl, dl, o = _lane_weights(stencil, u1, u2, u3, lane)
        k1 = _window_base(stencil, u1); k2 = _window_base(stencil, u2); k3 = _window_base(stencil, u3)
        w3 = ntuple(k -> _lane_shfl(wl[3], o[3] + Int32(k)), Val(P))
        d3 = ntuple(k -> _lane_shfl(dl[3], o[3] + Int32(k)), Val(P))
        zoff = _zoffsets(K1 * K2, k3, K3, Val(P))
        has_q = qi != zero(T)
        has_d = s6i != zero(T)
        has_any = active && (has_q | has_d)
        for r in 0:cld(P * P, MESH_LANES) - 1
            l = lane + Int32(r * MESH_LANES)
            j1 = P == 4 ? (l & Int32(3)) : (l % Int32(P))
            j2 = P == 4 ? (l >> Int32(2)) : min(l ÷ Int32(P), Int32(P - 1))
            wx = _lane_shfl(wl[1], o[1] + j1 + Int32(1)); dx = _lane_shfl(dl[1], o[1] + j1 + Int32(1))
            wy = _lane_shfl(wl[2], o[2] + j2 + Int32(1)); dy = _lane_shfl(dl[2], o[2] + j2 + Int32(1))
            if has_any && (P == 4 || l < Int32(P * P))
                n1 = _wrap_node(k1 + j1, K1); n2 = _wrap_node(k2 + j2, K2)
                base = n1 + K1 * n2 + Int32(1)
                s0, sz = _zgather_dual_off(grid_q, grid_d, base, zoff, qi, s6i, has_q, has_d, w3, d3)
                w12 = wx * wy
                ENERGY && (em_acc = muladd(w12, s0, em_acc))
                gz = muladd(w12, sz, gz)
                gx = muladd(dx * wy, s0, gx); gy = muladd(wx * dy, s0, gy)
            end
        end
        gx = _sum16(gx); gy = _sum16(gy); gz = _sum16(gz)
        ENERGY && (em_acc = _sum16(em_acc))
        if lane == Int32(0) && active
            _write_dual_gather_out!(fx, fy, fz, Epot, i, qi, s6i, has_q | has_d,
                                    gx, gy, gz, em_acc, K1, K2, K3, Lx, Ly, Lz, inv_Lx, inv_Ly, inv_Lz,
                                    bgq_v, bgd_v, f_scale, Val(ENERGY), Val(SET), box)
        end
    end
    return
end
function _gather_ad_dual_lines_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6, order, grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32, stencil::S, bgq_v::Float64, bgd_v::Float64, ::Val{ENERGY}, ::Val{SET}) where {S,ENERGY,SET}
    _gather_ad_dual_lines_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6, order, grid_q, grid_d, box, K1, K2, K3, stencil, bgq_v, bgd_v, Val(ENERGY), Val(SET), nothing); return
end

# Linearity-fused branchless 3D dual gather: forms c = q_i * tile_q[l] + s6_i * tile_d[l]
# per voxel and loops over j3 so only one xy-plane is live in registers at a time (<= 64 regs,
# 0 B local spill, 2-4x higher occupancy on SM86).
@generated function _xgather_dual_smem(tile_q, tile_d, base::Int32, qi::T, s6i::T,
                                       w1::NTuple{P,T}, d1::NTuple{P,T}) where {P,T}
    ex = Expr(:block, Expr(:meta, :inline), :(sx0 = zero(T)), :(sxx = zero(T)))
    for j in 1:P
        push!(ex.args,
              :(l = base + Int32($(j - 1))),
              :(c = muladd(s6i, (@inbounds tile_d[l]), qi * (@inbounds tile_q[l]))),
              :(sx0 = muladd(w1[$j], c, sx0)),
              :(sxx = muladd(d1[$j], c, sxx)))
    end
    push!(ex.args, :(return sx0, sxx))
    return ex
end

@generated function _xgather_dual_glob(grid_q, grid_d, yzbase::Int32, xoff::NTuple{P,Int32},
                                       qi::T, s6i::T, w1::NTuple{P,T}, d1::NTuple{P,T}) where {P,T}
    ex = Expr(:block, Expr(:meta, :inline), :(sx0 = zero(T)), :(sxx = zero(T)))
    for j in 1:P
        push!(ex.args,
              :(l = yzbase + xoff[$j]),
              :(c = muladd(s6i, (@inbounds grid_d[l]), qi * (@inbounds grid_q[l]))),
              :(sx0 = muladd(w1[$j], c, sx0)),
              :(sxx = muladd(d1[$j], c, sxx)))
    end
    push!(ex.args, :(return sx0, sxx))
    return ex
end

@generated function _xygather_dual_smem(tile_q, tile_d, bz::Int32, nx::Int32, qi::T, s6i::T,
                                        w1::NTuple{P,T}, dw1::NTuple{P,T},
                                        w2::NTuple{P,T}, dw2::NTuple{P,T}) where {P,T}
    ex = Expr(:block, Expr(:meta, :inline), :(sy0 = zero(T)), :(syx = zero(T)), :(syy = zero(T)))
    for j2 in 1:P
        push!(ex.args,
              :((sx0, sxx) = _xgather_dual_smem(tile_q, tile_d, bz + Int32($(j2 - 1)) * nx, qi, s6i, w1, dw1)),
              :(sy0 = muladd(w2[$j2], sx0, sy0)),
              :(syx = muladd(w2[$j2], sxx, syx)),
              :(syy = muladd(dw2[$j2], sx0, syy)))
    end
    push!(ex.args, :(return sy0, syx, syy))
    return ex
end

@inline function _gather3d_dual_smem(tile_q, tile_d, base0::Int32, nx::Int32, nxy::Int32,
                                     qi::T, s6i::T,
                                     w1::NTuple{P,T}, dw1::NTuple{P,T},
                                     w2::NTuple{P,T}, dw2::NTuple{P,T},
                                     w3::NTuple{P,T}, dw3::NTuple{P,T},
                                     ::Val{ENERGY}) where {P,T,ENERGY}
    phi = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    bz = base0
    for j3 in Int32(0):Int32(P - 1)
        sy0, syx, syy = _xygather_dual_smem(tile_q, tile_d, bz, nx, qi, s6i, w1, dw1, w2, dw2)
        w3j = _tsel(w3, j3); dw3j = _tsel(dw3, j3)
        ENERGY && (phi = muladd(w3j, sy0, phi))
        gx = muladd(w3j, syx, gx)
        gy = muladd(w3j, syy, gy)
        gz = muladd(dw3j, sy0, gz)
        bz += nxy
    end
    return phi, gx, gy, gz
end

@inline function _gather3d_dual_glob(grid_q, grid_d, xoff::NTuple{P,Int32}, yoff::NTuple{P,Int32}, zoff::NTuple{P,Int32},
                                     qi::T, s6i::T,
                                     w1::NTuple{P,T}, dw1::NTuple{P,T},
                                     w2::NTuple{P,T}, dw2::NTuple{P,T},
                                     w3::NTuple{P,T}, dw3::NTuple{P,T},
                                     ::Val{ENERGY}) where {P,T,ENERGY}
    phi = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    for j3 in Int32(0):Int32(P - 1)
        sy0 = zero(T); syx = zero(T); syy = zero(T)
        zj = _tsel(zoff, j3) + Int32(1)
        for j2 in Int32(0):Int32(P - 1)
            sx0, sxx = _xgather_dual_glob(grid_q, grid_d, zj + _tsel(yoff, j2), xoff, qi, s6i, w1, dw1)
            w2j = _tsel(w2, j2); dw2j = _tsel(dw2, j2)
            sy0 = muladd(w2j, sx0, sy0)
            syx = muladd(w2j, sxx, syx)
            syy = muladd(dw2j, sx0, syy)
        end
        w3j = _tsel(w3, j3); dw3j = _tsel(dw3, j3)
        ENERGY && (phi = muladd(w3j, sy0, phi))
        gx = muladd(w3j, syx, gx)
        gy = muladd(w3j, syy, gy)
        gz = muladd(dw3j, sy0, gz)
    end
    return phi, gx, gy, gz
end

@inline function _smem_load_dual_tile!(tile_q, tile_d, grid_q, grid_d,
                                       ref1::Int32, ref2::Int32, ref3::Int32,
                                       dmin1::Int32, dmin2::Int32, dmin3::Int32,
                                       nx::Int32, ny::Int32, nz::Int32, nxy::Int32, nvox::Int32,
                                       K1::Int32, K2::Int32, K3::Int32, k1k2::Int32,
                                       tid0::Int32, ::Val{THREADS}) where {THREADS}
    ox = _wrap_node(ref1 + dmin1, K1)
    oy = _wrap_node(ref2 + dmin2, K2)
    oz = _wrap_node(ref3 + dmin3, K3)
    step = Int32(THREADS)
    tx, ty, tz, sdx, sdy, sdz = _init_tile_cursor(tid0, step, nx, nxy)
    idx0 = tid0
    if (ox + nx <= K1) & (oy + ny <= K2) & (oz + nz <= K3)
        gidx = ox + K1 * oy + k1k2 * oz + Int32(1) + tx + K1 * ty + k1k2 * tz
        gstep = sdx + K1 * sdy + k1k2 * sdz
        gx_wrap = K1 - nx; gy_wrap = k1k2 - K1 * ny
        while idx0 < nvox
            @inbounds begin
                tile_q[idx0 + Int32(1)] = grid_q[gidx]
                tile_d[idx0 + Int32(1)] = grid_d[gidx]
            end
            idx0 += step
            gidx, tx, ty = _step_nowrap_gidx(gidx, tx, ty, gstep, sdx, sdy, nx, ny, gx_wrap, gy_wrap)
        end
    else
        while idx0 < nvox
            ix = ox + tx; ix = ifelse(ix >= K1, ix - K1, ix)
            iy = oy + ty; iy = ifelse(iy >= K2, iy - K2, iy)
            iz = oz + tz; iz = ifelse(iz >= K3, iz - K3, iz)
            gidx = ix + K1 * iy + k1k2 * iz + Int32(1)
            @inbounds begin
                tile_q[idx0 + Int32(1)] = grid_q[gidx]
                tile_d[idx0 + Int32(1)] = grid_d[gidx]
            end
            idx0 += step
            tx, ty, tz = _step_tile_cursor(tx, ty, tz, sdx, sdy, sdz, nx, ny)
        end
    end
    return nothing
end

@inline function _gather_dual_ad_lines_smem_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6,
                                            perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                            grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32,
                                            stencil::S, bgq_v::Float64, bgd_v::Float64,
                                            cap, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,ENERGY,SET}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    q = _const_ro(q); s6 = _const_ro(s6); perm = _const_ro(perm); nsup = _const_ro(nsup)
    grid_q = _const_ro(grid_q); grid_d = _const_ro(grid_d); box = _const_ro(box)
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return

    T = eltype(grid_q); Tr = eltype(rx)
    P = _stencil_order(stencil)
    @inbounds Lx_b, Ly_b, Lz_b = _mesh_box_lengths(box)
    Lx = T(Lx_b); Ly = T(Ly_b); Lz = T(Lz_b)
    tid0 = threadIdx().x - Int32(1); warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, Tr, T, lane)
    tile_q, tile_d = _mesh_smem_2tiles(T, cap)
    cap_i32 = _cap_i32(cap)
    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    @inbounds i = perm[slot]
    xi = zero(Tr); yi = zero(Tr); zi = zero(Tr); qi = zero(T); s6i = zero(T)
    if i != Int32(0)
        @inbounds (xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = T(q[i]); s6i = T(s6[i]))
    end
    active = (i != Int32(0)) & ((qi != zero(T)) | (s6i != zero(T)))
    u1, u2, u3 = active ? _mesh_xyz_grid_u(xi, yi, zi, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T) : (zero(T), zero(T), zero(T))
    b1 = active ? _wrap_node(_window_base(stencil, u1), K1) : Int32(0)
    b2 = active ? _wrap_node(_window_base(stencil, u2), K2) : Int32(0)
    b3 = active ? _wrap_node(_window_base(stencil, u3), K3) : Int32(0)

    ref1, ref2, ref3 = _smem_pick_ref(b1, b2, b3, active, lane, warp_id, Val(2))
    if ref1 < Int32(0)
        if SET && i != Int32(0)
            @inbounds begin
                fx[i] = zero(T); fy[i] = zero(T); fz[i] = zero(T)
                ENERGY && (Epot[i] = zero(T))
            end
        end
        return
    end

    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, _, _ = _smem_tile_bbox(
        b1, b2, b3, ref1, ref2, ref3, active, K1, K2, K3, Int32(P), lane, warp_id,
        0.0f0, 0.0f0, Val(2), Val(1), Val(0))

    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(cap_i32))
    nxy = nx * ny
    k1k2 = K1 * K2

    if use_smem
        _smem_load_dual_tile!(tile_q, tile_d, grid_q, grid_d, ref1, ref2, ref3,
                              dmin1, dmin2, dmin3, nx, ny, nz, nxy, unsafe_trunc(Int32, nvox64),
                              K1, K2, K3, k1k2, tid0, Val(GATHER_SMEM_THREADS))
    end

    _, w1, dw1 = window_stencil(stencil, u1)
    _, w2, dw2 = window_stencil(stencil, u2)
    _, w3, dw3 = window_stencil(stencil, u3)

    fx_acc = zero(T); fy_acc = zero(T); fz_acc = zero(T); em_acc = zero(T)
    if use_smem
        sync_threads()
        if active
            base0 = (d1 - dmin1) + nx * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
            em_acc, fx_acc, fy_acc, fz_acc = _gather3d_dual_smem(
                tile_q, tile_d, base0, nx, nxy, qi, s6i,
                w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
        end
    else
        if active
            xoff = _gather_offsets(Int32(1), b1, K1, Val(P))
            yoff = _gather_offsets(K1, b2, K2, Val(P))
            zoff = _gather_offsets(k1k2, b3, K3, Val(P))
            em_acc, fx_acc, fy_acc, fz_acc = _gather3d_dual_glob(
                grid_q, grid_d, xoff, yoff, zoff, qi, s6i,
                w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
        end
    end

    if i != Int32(0)
        _write_dual_gather_out!(fx, fy, fz, Epot, i, qi, s6i, active,
                                fx_acc, fy_acc, fz_acc, em_acc, K1, K2, K3, Lx, Ly, Lz, inv_Lx, inv_Ly, inv_Lz,
                                bgq_v, bgd_v, f_scale, Val(ENERGY), Val(SET), box)
    end
    return
end
function _gather_dual_ad_lines_smem_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32}, grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32, stencil::S, bgq_v::Float64, bgd_v::Float64, cap, ::Val{ENERGY}, ::Val{SET}) where {S,ENERGY,SET}
    _gather_dual_ad_lines_smem_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box, K1, K2, K3, stencil, bgq_v, bgd_v, cap, Val(ENERGY), Val(SET), nothing); return
end

@inline function _xygather_dual_glob_p4(grid_q, grid_d, zj::Int32, b1::Int32, b2::Int32, K1::Int32, K2::Int32,
                                        qi::T, s6i::T, w1::NTuple{4,T}, dw1::NTuple{4,T},
                                        w2::NTuple{4,T}, dw2::NTuple{4,T}) where {T}
    sy0 = zero(T); syx = zero(T); syy = zero(T)
    for j2 in Int32(0):Int32(3)
        yz = zj + K1 * _wrap_node(b2 + j2, K2)
        sx0 = zero(T); sxx = zero(T)
        for j1 in Int32(0):Int32(3)
            l = yz + _wrap_node(b1 + j1, K1)
            c = muladd(s6i, (@inbounds grid_d[l]), qi * (@inbounds grid_q[l]))
            sx0 = muladd(_tsel(w1, j1), c, sx0)
            sxx = muladd(_tsel(dw1, j1), c, sxx)
        end
        w2j = _tsel(w2, j2); dw2j = _tsel(dw2, j2)
        sy0 = muladd(w2j, sx0, sy0)
        syx = muladd(w2j, sxx, syx)
        syy = muladd(dw2j, sx0, syy)
    end
    return sy0, syx, syy
end

@inline function _gather_2z_single_p4(tile, bz::Int32, nx::Int32, nxy::Int32, scale::T,
                                      w1::NTuple{4,T}, dw1::NTuple{4,T}, w2::NTuple{4,T}, dw2::NTuple{4,T},
                                      w3_lo::T, w3_hi::T, dw3_lo::T, dw3_hi::T, ::Val{ENERGY}) where {T,ENERGY}
    s0, sx, sy = _xygather_smem_p4(tile, bz, nx, w1, dw1, w2, dw2)
    em = ENERGY ? w3_lo * s0 : zero(T)
    fx = w3_lo * sx; fy = w3_lo * sy; fz = dw3_lo * s0
    s0, sx, sy = _xygather_smem_p4(tile, bz + nxy, nx, w1, dw1, w2, dw2)
    ENERGY && (em = muladd(w3_hi, s0, em) * scale)
    return em, muladd(w3_hi, sx, fx) * scale, muladd(w3_hi, sy, fy) * scale, muladd(dw3_hi, s0, fz) * scale
end

@inline function _gather_2z_dual_p4(tile_q, tile_d, bz::Int32, nx::Int32, nxy::Int32,
                                    qi::T, s6i::T,
                                    w1::NTuple{4,T}, dw1::NTuple{4,T}, w2::NTuple{4,T}, dw2::NTuple{4,T},
                                    w3_lo::T, w3_hi::T, dw3_lo::T, dw3_hi::T, ::Val{ENERGY}) where {T,ENERGY}
    s0, sx, sy = _xygather_dual_smem(tile_q, tile_d, bz, nx, qi, s6i, w1, dw1, w2, dw2)
    em = ENERGY ? w3_lo * s0 : zero(T)
    fx = w3_lo * sx; fy = w3_lo * sy; fz = dw3_lo * s0
    s0, sx, sy = _xygather_dual_smem(tile_q, tile_d, bz + nxy, nx, qi, s6i, w1, dw1, w2, dw2)
    ENERGY && (em = muladd(w3_hi, s0, em))
    return em, muladd(w3_hi, sx, fx), muladd(w3_hi, sy, fy), muladd(dw3_hi, s0, fz)
end

# Shared P = 4 dual-mesh super-cluster SMEM gather body (128 threads/block = tpa2, 2 z-planes/thread).
# Uses single shared bbox + full skip when `!block_has_d` or `!block_has_q` + fused dual-tile load
# + warp-uniform `vote_any_sync(has_d)` single-mesh fast path (<= 56 regs, 0 B local spill).
@inline function _gather_dual_p4_body!(fx, fy, fz, Epot, i::Int32, xi::T, yi::T, zi::T, qi::T, s6i::T,
                                       has_q::Bool, has_d::Bool, grid_q, grid_d,
                                       Lx::T, Ly::T, Lz::T, inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                       K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                       bgq_v::Float64, bgd_v::Float64,
                                       S_id::Int32, tid0::Int32, sub::Int32, warp_id::Int32, lane::Int32,
                                       bc, f_scale, ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}) where {T,S,CAP,ENERGY,SET}
    tile_q = CuStaticSharedArray(T, CAP)
    tile_d = CuStaticSharedArray(T, CAP)
    active = has_q | has_d

    b1, t1 = active ? _grid_cell_p4(stencil, xi, inv_Lx, K1) : (Int32(0), zero(T))
    b2, t2 = active ? _grid_cell_p4(stencil, yi, inv_Ly, K2) : (Int32(0), zero(T))
    b3, t3 = active ? _grid_cell_p4(stencil, zi, inv_Lz, K3) : (Int32(0), zero(T))

    ref1, ref2, ref3 = _smem_ref_or_pick(bc, b1, b2, b3, active & (sub == Int32(0)), inv_Lx, inv_Ly, inv_Lz,
                                         K1, K2, K3, stencil, S_id, lane, warp_id, Val(4))
    if ref1 < Int32(0)
        if SET && sub == Int32(0) && i != Int32(0)
            @inbounds begin
                fx[i] = zero(T); fy[i] = zero(T); fz[i] = zero(T)
                ENERGY && (Epot[i] = zero(T))
            end
        end
        return nothing
    end

    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, block_has_q, block_has_d, _, _ = _smem_dual_tile_bbox(
        b1, b2, b3, ref1, ref2, ref3, has_q, has_d, K1, K2, K3, Int32(4), lane, warp_id,
        0.0f0, 0.0f0, Val(0))
    if !(block_has_q | block_has_d)
        if SET && sub == Int32(0) && i != Int32(0)
            @inbounds begin
                fx[i] = zero(T); fy[i] = zero(T); fz[i] = zero(T)
                ENERGY && (Epot[i] = zero(T))
            end
        end
        return nothing
    end

    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(CAP))
    nxy = nx * ny
    k1k2 = K1 * K2

    if use_smem
        nvox = unsafe_trunc(Int32, nvox64)
        if block_has_q & block_has_d
            _smem_load_dual_tile!(tile_q, tile_d, grid_q, grid_d, ref1, ref2, ref3,
                                  dmin1, dmin2, dmin3, nx, ny, nz, nxy, nvox,
                                  K1, K2, K3, k1k2, tid0, Val(GATHER_P4_SMEM_THREADS))
        elseif block_has_q
            _smem_load_tile!(tile_q, grid_q, ref1, ref2, ref3, dmin1, dmin2, dmin3,
                             nx, ny, nz, nxy, nvox, K1, K2, K3, k1k2, tid0, Val(GATHER_P4_SMEM_THREADS))
        else
            _smem_load_tile!(tile_d, grid_d, ref1, ref2, ref3, dmin1, dmin2, dmin3,
                             nx, ny, nz, nxy, nvox, K1, K2, K3, k1k2, tid0, Val(GATHER_P4_SMEM_THREADS))
        end
    end

    w1, dw1, w2, dw2, w3_lo, w3_hi, dw3_lo, dw3_hi = _gather_weights2_cell(stencil, t1, t2, t3, sub)
    fx_acc = zero(T); fy_acc = zero(T); fz_acc = zero(T); em_acc = zero(T)

    if use_smem
        sync_threads()
        zshift = sub << Int32(1)
        bz = (d1 - dmin1) + nx * ((d2 - dmin2) + ny * ((d3 - dmin3) + zshift)) + Int32(1)
        warp_has_d = block_has_d && vote_any_sync(0xffffffff, has_d)
        if !warp_has_d
            if active
                em_acc, fx_acc, fy_acc, fz_acc = _gather_2z_single_p4(
                    tile_q, bz, nx, nxy, qi, w1, dw1, w2, dw2, w3_lo, w3_hi, dw3_lo, dw3_hi, Val(ENERGY))
            end
        elseif !block_has_q
            if has_d
                em_acc, fx_acc, fy_acc, fz_acc = _gather_2z_single_p4(
                    tile_d, bz, nx, nxy, s6i, w1, dw1, w2, dw2, w3_lo, w3_hi, dw3_lo, dw3_hi, Val(ENERGY))
            end
        elseif active
            em_acc, fx_acc, fy_acc, fz_acc = _gather_2z_dual_p4(
                tile_q, tile_d, bz, nx, nxy, qi, s6i,
                w1, dw1, w2, dw2, w3_lo, w3_hi, dw3_lo, dw3_hi, Val(ENERGY))
        end
    else
        zshift = sub << Int32(1)
        if active
            z_lo = k1k2 * _wrap_node(b3 + zshift, K3) + Int32(1)
            z_hi = k1k2 * _wrap_node(b3 + zshift + Int32(1), K3) + Int32(1)
            s0, sx, sy = _xygather_dual_glob_p4(grid_q, grid_d, z_lo, b1, b2, K1, K2, qi, s6i, w1, dw1, w2, dw2)
            ENERGY && (em_acc = w3_lo * s0)
            fx_acc = w3_lo * sx; fy_acc = w3_lo * sy; fz_acc = dw3_lo * s0
            s0, sx, sy = _xygather_dual_glob_p4(grid_q, grid_d, z_hi, b1, b2, K1, K2, qi, s6i, w1, dw1, w2, dw2)
            ENERGY && (em_acc = muladd(w3_hi, s0, em_acc))
            fx_acc = muladd(w3_hi, sx, fx_acc); fy_acc = muladd(w3_hi, sy, fy_acc); fz_acc = muladd(dw3_hi, s0, fz_acc)
        end
    end

    fx_acc += shfl_xor_sync(0xffffffff, fx_acc, Int32(1))
    fy_acc += shfl_xor_sync(0xffffffff, fy_acc, Int32(1))
    fz_acc += shfl_xor_sync(0xffffffff, fz_acc, Int32(1))
    ENERGY && (em_acc += shfl_xor_sync(0xffffffff, em_acc, Int32(1)))

    if sub == Int32(0) && i != Int32(0)
        _write_dual_gather_out!(fx, fy, fz, Epot, i, qi, s6i, active,
                                fx_acc, fy_acc, fz_acc, em_acc, K1, K2, K3, Lx, Ly, Lz, inv_Lx, inv_Ly, inv_Lz,
                                bgq_v, bgd_v, f_scale, Val(ENERGY), Val(SET))
    end
    return nothing
end

# Specialized P = 4 dual-mesh super-cluster SMEM gather (atom-ordered rx, ry, rz, q, s6 + perm).
@inline function _gather_dual_p4_ad_lines_smem_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6,
                                               perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                               grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32,
                                               stencil::S, bgq_v::Float64, bgd_v::Float64,
                                               ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,CAP,ENERGY,SET}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    q = _const_ro(q); s6 = _const_ro(s6); perm = _const_ro(perm); nsup = _const_ro(nsup)
    grid_q = _const_ro(grid_q); grid_d = _const_ro(grid_d); box = _const_ro(box)
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return

    T = eltype(grid_q); Tr = eltype(rx)
    @inbounds Lx_b, Ly_b, Lz_b = Definitions.box_lengths(box, Val(3))
    Lx_r = Tr(Lx_b); Ly_r = Tr(Ly_b); Lz_r = Tr(Lz_b)
    inv_Lx_r = one(Tr) / Lx_r; inv_Ly_r = one(Tr) / Ly_r; inv_Lz_r = one(Tr) / Lz_r
    Lx = T(Lx_b); Ly = T(Ly_b); Lz = T(Lz_b)
    inv_Lx = T(inv_Lx_r); inv_Ly = T(inv_Ly_r); inv_Lz = T(inv_Lz_r)
    tid0 = threadIdx().x - Int32(1)
    atom = tid0 >> Int32(1); sub = tid0 & Int32(1)
    warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)

    @inbounds i = perm[(S_id - Int32(1)) * Int32(64) + _remap_c8(atom) + Int32(1)]
    xi = zero(T); yi = zero(T); zi = zero(T); qi = zero(T); s6i = zero(T)
    if i != Int32(0)
        @inbounds begin
            xi = _wrap_atom_coord(T, rx[i], Lx_r, inv_Lx_r); yi = _wrap_atom_coord(T, ry[i], Ly_r, inv_Ly_r)
            zi = _wrap_atom_coord(T, rz[i], Lz_r, inv_Lz_r); qi = T(q[i]); s6i = T(s6[i])
        end
    end
    has_q = (i != Int32(0)) & (qi != zero(T))
    has_d = (i != Int32(0)) & (s6i != zero(T))
    _gather_dual_p4_body!(fx, fy, fz, Epot, i, xi, yi, zi, qi, s6i, has_q, has_d, grid_q, grid_d,
                          Lx, Ly, Lz, inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil, bgq_v, bgd_v,
                          S_id, tid0, sub, warp_id, lane, nothing, f_scale, Val(CAP), Val(ENERGY), Val(SET))
    return
end
function _gather_dual_p4_ad_lines_smem_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32}, grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32, stencil::S, bgq_v::Float64, bgd_v::Float64, ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}) where {S,CAP,ENERGY,SET}
    _gather_dual_p4_ad_lines_smem_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box, K1, K2, K3, stencil, bgq_v, bgd_v, Val(CAP), Val(ENERGY), Val(SET), nothing); return
end

# Coalesced LDG.128 `posq` + LDG.32 `s6_slot` P = 4 dual-mesh SMEM gather (perm only for force writeback).
@inline function _gather_dual_p4_posq_ad_lines_smem_kernel!(fx, fy, fz, Epot, posq, s6_slot,
                                                    perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                                    grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32,
                                                    stencil::S, bgq_v::Float64, bgd_v::Float64, bc,
                                                    ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,CAP,ENERGY,SET}
    s6_slot = _const_ro(s6_slot); perm = _const_ro(perm); nsup = _const_ro(nsup)
    grid_q = _const_ro(grid_q); grid_d = _const_ro(grid_d); box = _const_ro(box)
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return

    tid0 = threadIdx().x - Int32(1)
    atom = tid0 >> Int32(1); sub = tid0 & Int32(1)
    warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)

    slot = (S_id - Int32(1)) * Int32(64) + _remap_c8(atom) + Int32(1)
    xi, yi, zi, qi = _ldg_posq(posq, slot)
    @inbounds s6i = s6_slot[slot]
    @inbounds i = perm[slot]
    T = typeof(xi)
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    inv_Lx = one(T) / Lx; inv_Ly = one(T) / Ly; inv_Lz = one(T) / Lz
    live = (i != Int32(0)) & isfinite(xi)
    has_q = live & (qi != zero(T))
    has_d = live & (s6i != zero(T))
    _gather_dual_p4_body!(fx, fy, fz, Epot, i, xi, yi, zi, qi, s6i, has_q, has_d, grid_q, grid_d,
                          Lx, Ly, Lz, inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil, bgq_v, bgd_v,
                          S_id, tid0, sub, warp_id, lane, bc, f_scale, Val(CAP), Val(ENERGY), Val(SET))
    return
end
function _gather_dual_p4_posq_ad_lines_smem_kernel!(fx, fy, fz, Epot, posq, s6_slot, perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32}, grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32, stencil::S, bgq_v::Float64, bgd_v::Float64, bc, ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}) where {S,CAP,ENERGY,SET}
    _gather_dual_p4_posq_ad_lines_smem_kernel!(fx, fy, fz, Epot, posq, s6_slot, perm, nsup, grid_q, grid_d, box, K1, K2, K3, stencil, bgq_v, bgd_v, bc, Val(CAP), Val(ENERGY), Val(SET), nothing); return
end

function _store_dual_global_virial_kernel!(Vg, acc, geom, ubg_v::Float64)
    i = threadIdx().x
    if i <= 6
        @inbounds L1, L2, L3 = map(Float64, Definitions.box_lengths(geom, Val(3)))
        ubg = ubg_v / (L1 * L2 * L3)
        @inbounds Vg[i] = eltype(Vg)(acc[i + 1] + (i <= 3 ? ubg : 0.0))
    end
    return
end

function _store_dual_global_virial!(Vglobal, dw::DualMeshWorkspace, sq::ElectrostaticsSolver,
                                    sd::DispersionSolver, geom)
    Lb = geom === nothing ? sq.box : geom
    ubg_q_v = sq.spec.net_charge === :background ? (-Float64(sq.C) * sq.bgcoef * (sq.qtotal^2)) : 0.0
    ubg_d_v = -sd.zcoef * (sd.s6total^2)
    @cuda threads=6 blocks=1 _store_dual_global_virial_kernel!(Vglobal, dw.acc, Lb, ubg_q_v + ubg_d_v)
    return nothing
end

function _launch_gather_dual_p4_cap!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup,
                                     grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32,
                                     stencil, bgq_v::Float64, bgd_v::Float64, nsmax::Int,
                                     ::Val{CAP}, ::Val{ENERGY}, ::Val{SET};
                                     posq=nothing, s6_slot=nothing, bc=nothing,
                                     f_scale=nothing, launch::Bool=true) where {CAP,ENERGY,SET}
    bc_use = (bc !== nothing && length(bc[1]) >= nsmax) ? bc : nothing
    fs_tail = f_scale === nothing ? () : (f_scale,)
    if posq !== nothing && s6_slot !== nothing
        k = @cuda launch=false _gather_dual_p4_posq_ad_lines_smem_kernel!(
            fx, fy, fz, Epot, posq, s6_slot, perm, nsup, grid_q, grid_d, box,
            K1, K2, K3, stencil, bgq_v, bgd_v, bc_use, Val(CAP), Val(ENERGY), Val(SET), fs_tail...)
        _configure_mesh_smem!(k)
        launch && k(fx, fy, fz, Epot, posq, s6_slot, perm, nsup, grid_q, grid_d, box,
                    K1, K2, K3, stencil, bgq_v, bgd_v, bc_use, Val(CAP), Val(ENERGY), Val(SET), fs_tail...;
                    threads=GATHER_P4_SMEM_THREADS, blocks=nsmax)
    else
        k = @cuda launch=false _gather_dual_p4_ad_lines_smem_kernel!(
            fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box,
            K1, K2, K3, stencil, bgq_v, bgd_v, Val(CAP), Val(ENERGY), Val(SET), fs_tail...)
        _configure_mesh_smem!(k)
        launch && k(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box,
                    K1, K2, K3, stencil, bgq_v, bgd_v, Val(CAP), Val(ENERGY), Val(SET), fs_tail...;
                    threads=GATHER_P4_SMEM_THREADS, blocks=nsmax)
    end
    return nothing
end

function dual_mesh_gather!(dw::DualMeshWorkspace{T}, sq::ElectrostaticsSolver{T}, sd::DispersionSolver{T},
                           rx, ry, rz, q, s6, fx, fy, fz, Epot, Vglobal,
                           compute_energy::Bool, order; geom=nothing, set::Bool=false,
                           perm=nothing, nsup=nothing, posq=nothing, s6_slot=nothing, bc=nothing,
                           sbh=nothing, f_scale::Real=1, launch::Bool=true,
                           fc_out=nothing, fc_scale::Real=0.0) where {T}
    if sq.ws isa BccMeshWorkspace && sd.ws isa BccMeshWorkspace
        return bcc_dual_gather!(sq, sd, rx, ry, rz, q, s6, fx, fy, fz, Epot, Vglobal, compute_energy, order;
                                geom, set, perm, nsup, posq, s6_slot, f_scale, launch, fc_out, fc_scale)
    elseif sq.stencil isa AbstractMidtownCubeSStencil
        return _midtown_dual_gather_full!(dw, sq, sd, rx, ry, rz, q, s6, fx, fy, fz, Epot, Vglobal, compute_energy, order;
                                          geom, set, perm, nsup, posq, s6_slot, bc, sbh, f_scale, launch, fc_out, fc_scale)
    end
    fs = f_scale == 1 ? nothing : T(f_scale)
    fs_tail = fs === nothing ? () : (fs,)
    K1, K2, K3 = Int32.(dw.mesh)
    Lb = _solver_box(sq, geom, T)
    bgq_v = sq.spec.net_charge === :background ? (-Float64(sq.C) * sq.bgcoef * sq.qtotal) : 0.0
    bgd_v = -sd.zcoef * sd.s6total
    P = _stencil_order(sq.stencil)
    bc3, sbh3 = _unpack_bc_sbh(bc, sbh)
    N = rx !== nothing ? length(rx) : (perm !== nothing ? length(perm) : (posq !== nothing ? length(posq) : 0))
    nref = perm !== nothing ? length(perm) : (posq !== nothing ? length(posq) : 0)
    use_posq = posq !== nothing && s6_slot !== nothing && eltype(posq) === NTuple{4,T} && eltype(s6_slot) === T &&
               nref >= 64 && length(posq) >= nref && length(s6_slot) >= nref
    cap_g = _mesh_max_dyn_cap_int(T, P)
    box_h = _get_triclinic_box(sq) !== nothing ? _get_triclinic_box(sq) : sq.box
    nvox_act = (sq.smem_mesh && sd.smem_mesh && nsup !== nothing && (perm !== nothing || use_posq) && P <= 8) ?
               _resolve_actual_nvox(sbh3, bc3, nsup, N, box_h, K1, K2, K3, P;
                                    allow_bc_fallback=!_smem_mesh_dense(N, K1, K2, K3, P, cap_g)) : nothing
    fc_smem = fc_out !== nothing && nsup !== nothing && (perm !== nothing || use_posq) && (P == 4 || P == 5 || P == 6)
    fc_out !== nothing && !fc_smem &&
        throw(ArgumentError("Direct fc_out dual_mesh_gather! requires slot data (nsup and perm/posq, P ∈ 4..6)."))
    if fc_smem || (sq.smem_mesh && sd.smem_mesh && perm !== nothing && nsup !== nothing && P <= 8 &&
                   _smem_mesh_dense_bbox(N, K1, K2, K3, P, cap_g, nvox_act))
        nsmax = nref ÷ 64
        if nsmax > 0
            posq_u = use_posq ? posq : nothing; s6_u = use_posq ? s6_slot : nothing
            mode_d, cap_d = _dual_mode_cap_v15_dev(P, T, N, K1, K2, K3, nvox_act)
            use_tpa2 = _select_mesh_tpa_v15_dev(P, cld(N, 64), cap_d, T; ntiles=(mode_d === :two_tile ? 2 : 1)) >= 2
            if P == 4
                use_tpa2 ?
                    _launch_gather_dual_tpa2!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, dw.grid_q_flat, dw.grid_d_flat, Lb, K1, K2, K3, sq.stencil, bgq_v, bgd_v, nsmax, Val(4), Val(compute_energy), Val(set); posq=posq_u, s6_slot=s6_u, bc=bc3, nvox_act, f_scale=fs, launch, fc_out, fc_scale) :
                    _launch_gather_dual_seq_dispatch!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, dw.grid_q_flat, dw.grid_d_flat, Lb, K1, K2, K3, sq.stencil, bgq_v, bgd_v, nsmax, Val(4), Val(compute_energy), Val(set); posq=posq_u, s6_slot=s6_u, bc=bc3, nvox_act, f_scale=fs, launch, fc_out, fc_scale)
            elseif P == 5
                use_tpa2 ?
                    _launch_gather_dual_tpa2!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, dw.grid_q_flat, dw.grid_d_flat, Lb, K1, K2, K3, sq.stencil, bgq_v, bgd_v, nsmax, Val(5), Val(compute_energy), Val(set); posq=posq_u, s6_slot=s6_u, bc=bc3, nvox_act, f_scale=fs, launch, fc_out, fc_scale) :
                    _launch_gather_dual_seq_dispatch!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, dw.grid_q_flat, dw.grid_d_flat, Lb, K1, K2, K3, sq.stencil, bgq_v, bgd_v, nsmax, Val(5), Val(compute_energy), Val(set); posq=posq_u, s6_slot=s6_u, bc=bc3, nvox_act, f_scale=fs, launch, fc_out, fc_scale)
            elseif P == 6
                use_tpa2 ?
                    _launch_gather_dual_tpa2!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, dw.grid_q_flat, dw.grid_d_flat, Lb, K1, K2, K3, sq.stencil, bgq_v, bgd_v, nsmax, Val(6), Val(compute_energy), Val(set); posq=posq_u, s6_slot=s6_u, bc=bc3, nvox_act, f_scale=fs, launch, fc_out, fc_scale) :
                    _launch_gather_dual_seq_dispatch!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, dw.grid_q_flat, dw.grid_d_flat, Lb, K1, K2, K3, sq.stencil, bgq_v, bgd_v, nsmax, Val(6), Val(compute_energy), Val(set); posq=posq_u, s6_slot=s6_u, bc=bc3, nvox_act, f_scale=fs, launch, fc_out, fc_scale)
            else
                cap2 = min(_mesh_dyn_cap(P, T, N, K1, K2, K3, nvox_act), T === Float32 ? MESH_DYN_DUAL2_MAX_CAP_F32 : MESH_DYN_DUAL2_MAX_CAP_F64)
                cap_i32 = Int32(cap2); shmem = _mesh_tile_shmem_bytes(T, cap_i32, 2)
                box_d = _prep_mesh_box(Lb, eltype(rx), T)
                k = @cuda launch=false _gather_dual_ad_lines_smem_kernel!(
                    fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, dw.grid_q_flat, dw.grid_d_flat,
                    box_d, K1, K2, K3, sq.stencil, bgq_v, bgd_v, cap_i32, Val(compute_energy), Val(set), fs_tail...)
                _configure_mesh_smem!(k, shmem)
                launch && k(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, dw.grid_q_flat, dw.grid_d_flat,
                            box_d, K1, K2, K3, sq.stencil, bgq_v, bgd_v, cap_i32, Val(compute_energy), Val(set), fs_tail...;
                            threads=GATHER_SMEM_THREADS, blocks=nsmax, shmem)
            end
        end
    else
        box_d = _prep_mesh_box(Lb, eltype(rx), T)
        k = @cuda launch=false _gather_ad_dual_lines_kernel!(
            fx, fy, fz, Epot, rx, ry, rz, q, s6, order, dw.grid_q_flat, dw.grid_d_flat,
            box_d, K1, K2, K3, sq.stencil, bgq_v, bgd_v, Val(compute_energy), Val(set), fs_tail...)
        launch && k(fx, fy, fz, Epot, rx, ry, rz, q, s6, order, dw.grid_q_flat, dw.grid_d_flat,
            box_d, K1, K2, K3, sq.stencil, bgq_v, bgd_v, Val(compute_energy), Val(set), fs_tail...;
            threads=128, blocks=cld(N * MESH_LANES, 128))
    end
    compute_energy && launch && Vglobal !== nothing && _store_dual_global_virial!(Vglobal, dw, sq, sd, geom)
    return nothing
end
