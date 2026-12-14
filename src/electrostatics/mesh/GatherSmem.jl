# =========================
#   Super-cluster shared-memory tiled gather kernels & launchers
# =========================
# 1 block of 64 threads (1 thread/atom, 2 warps) per super-cluster: cooperatively
# loads the tight periodic-aware 3D potential tile into shared memory once
# (coalesced x-fastest reads, zero SMEM atomics), hides load latency behind
# compile-time unrolled `window_stencil` evaluation, then runs a fully unrolled
# factored 1D→2D→3D contraction (stride-1 along x in SMEM, zero shuffles, zero
# dynamic tuple indexing). Wide super-clusters exceeding the SMEM tile cap (or
# wrapping a full box axis) fall back inline to factored global reads.

@inline function _stencil_p4_tpa1(s::ProlatePolyStencil{4,T,D,2}, tau::T) where {T,D}
    p0, d0, p3, d3 = _node_poly_pair(s.c, tau, Val(1))
    p1, d1, p2, d2 = _node_poly_pair(s.c, tau, Val(2))
    return (p0, p1, p2, p3), (d0, d1, d2, d3)
end
@inline function _stencil_p4_tpa1(s, u::T) where {T}
    _, w, dw = window_stencil(s, u)
    return w, dw
end

@generated function _xgather_smem(tile, base::Int32, w1::NTuple{P,T}, d1::NTuple{P,T}) where {P,T}
    ex = Expr(:block, Expr(:meta, :inline),
              :(c1 = @inbounds tile[base]),
              :(sx0 = w1[1] * c1), :(sxx = d1[1] * c1))
    for j in 2:P
        push!(ex.args,
              :(cj = @inbounds tile[base + Int32($(j - 1))]),
              :(sx0 = muladd(w1[$j], cj, sx0)),
              :(sxx = muladd(d1[$j], cj, sxx)))
    end
    push!(ex.args, :(return sx0, sxx))
    return ex
end

@generated function _xygather_smem(tile, bz::Int32, nx::Int32,
                                   w1::NTuple{P,T}, dw1::NTuple{P,T},
                                   w2::NTuple{P,T}, dw2::NTuple{P,T}) where {P,T}
    ex = Expr(:block, Expr(:meta, :inline), :(sy0 = zero(T)), :(syx = zero(T)), :(syy = zero(T)))
    for j2 in 1:P
        push!(ex.args,
              :((sx0, sxx) = _xgather_smem(tile, bz + Int32($(j2 - 1)) * nx, w1, dw1)),
              :(sy0 = muladd(w2[$j2], sx0, sy0)),
              :(syx = muladd(w2[$j2], sxx, syx)),
              :(syy = muladd(dw2[$j2], sx0, syy)))
    end
    push!(ex.args, :(return sy0, syx, syy))
    return ex
end

# Looped over j3 so only one xy-plane is live in registers at a time (0 B local spill for P = 4..8).
@inline function _gather3d_smem(tile, base0::Int32, nx::Int32, nxy::Int32,
                                w1::NTuple{P,T}, dw1::NTuple{P,T},
                                w2::NTuple{P,T}, dw2::NTuple{P,T},
                                w3::NTuple{P,T}, dw3::NTuple{P,T},
                                ::Val{ENERGY}) where {P,T,ENERGY}
    phi = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    bz = base0
    for j3 in Int32(0):Int32(P - 1)
        sy0, syx, syy = _xygather_smem(tile, bz, nx, w1, dw1, w2, dw2)
        w3j = _tsel(w3, j3); dw3j = _tsel(dw3, j3)
        ENERGY && (phi = muladd(w3j, sy0, phi))
        gx = muladd(w3j, syx, gx)
        gy = muladd(w3j, syy, gy)
        gz = muladd(dw3j, sy0, gz)
        bz += nxy
    end
    return phi, gx, gy, gz
end

# Half-z-plane gather for compacted tpa2 heavy-atom pass (`sub == 0` -> 0..half-1, `sub == 1` -> half..P-1).
@inline function _gather3d_smem_half(tile, base0::Int32, nx::Int32, nxy::Int32,
                                     w1::NTuple{P,T}, dw1::NTuple{P,T},
                                     w2::NTuple{P,T}, dw2::NTuple{P,T},
                                     w3::NTuple{P,T}, dw3::NTuple{P,T},
                                     sub::Int32, ::Val{ENERGY}) where {P,T,ENERGY}
    half = Int32((P + 1) ÷ 2)
    j3_lo = ifelse(sub == Int32(0), Int32(0), half)
    j3_hi = ifelse(sub == Int32(0), half - Int32(1), Int32(P - 1))
    phi = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    bz = base0 + j3_lo * nxy
    j3 = j3_lo
    while j3 <= j3_hi
        sy0, syx, syy = _xygather_smem(tile, bz, nx, w1, dw1, w2, dw2)
        w3j = _tsel(w3, j3); dw3j = _tsel(dw3, j3)
        ENERGY && (phi = muladd(w3j, sy0, phi))
        gx = muladd(w3j, syx, gx)
        gy = muladd(w3j, syy, gy)
        gz = muladd(dw3j, sy0, gz)
        bz += nxy
        j3 += Int32(1)
    end
    return phi, gx, gy, gz
end

# Cold global fallback for SMEM gather: fully looped with on-the-fly periodic wrap
# so it never allocates P-tuple offset registers or inflates hot SMEM register count.
@inline function _gather3d_glob(grid, b1::Int32, b2::Int32, b3::Int32,
                                K1::Int32, K2::Int32, K3::Int32, k1k2::Int32,
                                w1::NTuple{P,T}, dw1::NTuple{P,T},
                                w2::NTuple{P,T}, dw2::NTuple{P,T},
                                w3::NTuple{P,T}, dw3::NTuple{P,T},
                                ::Val{ENERGY}) where {P,T,ENERGY}
    phi = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    for j3 in Int32(0):Int32(P - 1)
        sy0 = zero(T); syx = zero(T); syy = zero(T)
        zj = k1k2 * _wrap_node(b3 + j3, K3) + Int32(1)
        for j2 in Int32(0):Int32(P - 1)
            yz = zj + K1 * _wrap_node(b2 + j2, K2)
            sx0 = zero(T); sxx = zero(T)
            for j1 in Int32(0):Int32(P - 1)
                c = @inbounds grid[yz + _wrap_node(b1 + j1, K1)]
                sx0 = muladd(_tsel(w1, j1), c, sx0)
                sxx = muladd(_tsel(dw1, j1), c, sxx)
            end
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

@inline function _smem_load_tile!(tile, grid, ref1::Int32, ref2::Int32, ref3::Int32,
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
        while idx0 + Int32(3) * step < nvox
            g0 = gidx; gidx, tx, ty = _step_nowrap_gidx(gidx, tx, ty, gstep, sdx, sdy, nx, ny, gx_wrap, gy_wrap)
            g1 = gidx; gidx, tx, ty = _step_nowrap_gidx(gidx, tx, ty, gstep, sdx, sdy, nx, ny, gx_wrap, gy_wrap)
            g2 = gidx; gidx, tx, ty = _step_nowrap_gidx(gidx, tx, ty, gstep, sdx, sdy, nx, ny, gx_wrap, gy_wrap)
            g3 = gidx; gidx, tx, ty = _step_nowrap_gidx(gidx, tx, ty, gstep, sdx, sdy, nx, ny, gx_wrap, gy_wrap)
            @inbounds begin
                v0 = grid[g0]; v1 = grid[g1]; v2 = grid[g2]; v3 = grid[g3]
                tile[idx0 + Int32(1)] = v0
                tile[idx0 + step + Int32(1)] = v1
                tile[idx0 + Int32(2) * step + Int32(1)] = v2
                tile[idx0 + Int32(3) * step + Int32(1)] = v3
            end
            idx0 += Int32(4) * step
        end
        while idx0 < nvox
            @inbounds tile[idx0 + Int32(1)] = grid[gidx]
            idx0 += step
            gidx, tx, ty = _step_nowrap_gidx(gidx, tx, ty, gstep, sdx, sdy, nx, ny, gx_wrap, gy_wrap)
        end
    else
        while idx0 < nvox
            ix = ox + tx; ix = ifelse(ix >= K1, ix - K1, ix)
            iy = oy + ty; iy = ifelse(iy >= K2, iy - K2, iy)
            iz = oz + tz; iz = ifelse(iz >= K3, iz - K3, iz)
            @inbounds tile[idx0 + Int32(1)] = grid[ix + K1 * iy + k1k2 * iz + Int32(1)]
            idx0 += step
            tx, ty, tz = _step_tile_cursor(tx, ty, tz, sdx, sdy, sdz, nx, ny)
        end
    end
    return nothing
end

@inline function _gather_ad_smem_body(i::Int32, xi::Tr, yi::Tr, zi::Tr, qi::T, active::Bool,
                                      grid, box, inv_Lx_r::Tr, inv_Ly_r::Tr, inv_Lz_r::Tr,
                                      inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                      K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                      S_id::Int32, tid0::Int32, warp_id::Int32, lane::Int32,
                                      bc, cap, ::Val{ENERGY}) where {Tr,T,S,ENERGY}
    P = _stencil_order(stencil)
    cp_v = _grid_cpasync_val(grid); grid_raw = _unwrap_grid_raw(grid); grid_ro = _const_ro(grid_raw)
    tile = _gather_smem_tile_alloc(T, cap, cp_v)

    b1, t1, b2, t2, b3, t3 = active ? _mesh_xyz_cells(stencil, xi, yi, zi, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T) :
                                      (Int32(0), zero(T), Int32(0), zero(T), Int32(0), zero(T))

    ref1, ref2, ref3 = _smem_ref_or_pick_box(bc, b1, b2, b3, active, box, inv_Lx, inv_Ly, inv_Lz,
                                             K1, K2, K3, stencil, S_id, lane, warp_id, Val(2))
    if ref1 < Int32(0)
        return i, zero(T), zero(T), zero(T), zero(T), zero(T), inv_Lx, inv_Ly, inv_Lz
    end

    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, _, _ = _smem_tile_bbox(
        b1, b2, b3, ref1, ref2, ref3, active, K1, K2, K3, Int32(P), lane, warp_id,
        0.0f0, 0.0f0, Val(2), Val(1), Val(0))
    if nx <= Int32(0)
        return i, zero(T), zero(T), zero(T), zero(T), zero(T), inv_Lx, inv_Ly, inv_Lz
    end

    k1k2 = K1 * K2
    use_smem, use_cp, x_shift, nx_t, nxy_t = _smem_preload_gather_tile!(
        tile, grid_raw, grid_ro, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64,
        K1, K2, K3, k1k2, tid0, Val(GATHER_SMEM_THREADS), cap, cp_v)

    w1, dw1 = _stencil_tpa1(stencil, t1)
    w2, dw2 = _stencil_tpa1(stencil, t2)
    w3, dw3 = _stencil_tpa1(stencil, t3)

    phi = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    if use_smem
        use_cp && _cp_async_wait_all!()
        sync_threads()
        if active
            base0 = (d1 - dmin1 + x_shift) + nx_t * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
            phi, gx, gy, gz = _gather3d_smem(tile, base0, nx_t, nxy_t, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
        end
    elseif active
        phi, gx, gy, gz = _gather3d_glob(grid_ro, b1, b2, b3, K1, K2, K3, k1k2, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
    end
    return i, qi, phi, gx, gy, gz, inv_Lx, inv_Ly, inv_Lz
end

@inline function _gather_ad_smem_sums(rx, ry, rz, q, perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                      grid, box, K1::Int32, K2::Int32, K3::Int32,
                                      stencil::S, cap, ::Val{ENERGY}) where {S,ENERGY}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q)
    perm = _const_ro(perm); nsup = _const_ro(nsup); grid = _const_ro(grid); box = _const_ro(box)
    T = eltype(grid); Tr = eltype(rx)
    tid0 = threadIdx().x - Int32(1)
    warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, Tr, T, lane)
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    if S_id > ns
        return Int32(0), zero(T), zero(T), zero(T), zero(T), zero(T), inv_Lx, inv_Ly, inv_Lz
    end
    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    @inbounds i = perm[slot]
    xi = zero(Tr); yi = zero(Tr); zi = zero(Tr); qi = zero(T)
    if i != Int32(0)
        @inbounds (xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = T(q[i]))
    end
    active = (i != Int32(0)) & (qi != zero(T))
    return _gather_ad_smem_body(i, xi, yi, zi, qi, active, grid, box, inv_Lx_r, inv_Ly_r, inv_Lz_r,
                                inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil, S_id, tid0, warp_id, lane, nothing, cap, Val(ENERGY))
end

@inline function _write_single_gather_out!(fx, fy, fz, Epot, i::Int32, qi::T, phi::T,
                                           gx::T, gy::T, gz::T, K1::Int32, K2::Int32, K3::Int32,
                                           inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                           bg_v::Float64, f_scale, ::Val{ENERGY}, ::Val{SET},
                                           box=nothing) where {T,ENERGY,SET}
    bg = (ENERGY && bg_v != 0.0) ? T(bg_v * (Float64(inv_Lx) * Float64(inv_Ly) * Float64(inv_Lz))) : zero(T)
    qfs = _apply_fscale(qi, f_scale)
    cx, cy, cz = _mesh_grad_to_cart(qfs * gx, qfs * gy, qfs * gz, K1, K2, K3, box, inv_Lx, inv_Ly, inv_Lz)
    @inbounds if SET && i != Int32(0)
        fx[i] = -cx; fy[i] = -cy; fz[i] = -cz
        ENERGY && (Epot[i] = T(0.5) * qi * phi + bg * qi)
    elseif !SET && i != Int32(0) && qi != zero(T)
        fx[i] -= cx; fy[i] -= cy; fz[i] -= cz
        ENERGY && (Epot[i] += T(0.5) * qi * phi + bg * qi)
    end
    return nothing
end

@inline function _gather_ad_lines_smem_kernel!(fx, fy, fz, Epot, rx, ry, rz, q,
                                       perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                       grid, box, K1::Int32, K2::Int32, K3::Int32,
                                       stencil::S, bg_v::Float64, cap, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,ENERGY,SET}
    i, qi, phi, gx, gy, gz, inv_Lx, inv_Ly, inv_Lz = _gather_ad_smem_sums(
        rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3, stencil, cap, Val(ENERGY))
    _write_single_gather_out!(fx, fy, fz, Epot, i, qi, phi, gx, gy, gz, K1, K2, K3,
                              inv_Lx, inv_Ly, inv_Lz, bg_v, f_scale, Val(ENERGY), Val(SET), box)
    return
end
function _gather_ad_lines_smem_kernel!(fx, fy, fz, Epot, rx, ry, rz, q,
                                       perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                       grid, box, K1::Int32, K2::Int32, K3::Int32,
                                       stencil::S, bg_v::Float64, cap, ::Val{ENERGY}, ::Val{SET}) where {S,ENERGY,SET}
    _gather_ad_lines_smem_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3, stencil, bg_v, cap, Val(ENERGY), Val(SET), nothing)
    return
end

# Coalesced LDG.128 slot-ordered `posq` single-mesh SMEM gather (perm used only for force scatter).
@inline function _gather_ad_lines_posq_smem_kernel!(fx, fy, fz, Epot, posq,
                                            perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                            grid, box, K1::Int32, K2::Int32, K3::Int32,
                                            stencil::S, bg_v::Float64, bc,
                                            cap, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,ENERGY,SET}
    perm = _const_ro(perm); nsup = _const_ro(nsup); grid = _const_ro(grid); box = _const_ro(box)
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return

    tid0 = threadIdx().x - Int32(1)
    warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    xi, yi, zi, qi = _ldg_posq(posq, slot)
    @inbounds i = perm[slot]
    T = typeof(xi)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, T, T, lane)
    active = (i != Int32(0)) & isfinite(xi) & (qi != zero(T))
    i, qi, phi, gx, gy, gz, inv_Lx, inv_Ly, inv_Lz = _gather_ad_smem_body(
        i, xi, yi, zi, qi, active, grid, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz,
        K1, K2, K3, stencil, S_id, tid0, warp_id, lane, bc, cap, Val(ENERGY))
    _write_single_gather_out!(fx, fy, fz, Epot, i, qi, phi, gx, gy, gz, K1, K2, K3,
                              inv_Lx, inv_Ly, inv_Lz, bg_v, f_scale, Val(ENERGY), Val(SET), box)
    return
end
function _gather_ad_lines_posq_smem_kernel!(fx, fy, fz, Epot, posq,
                                            perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                            grid, box, K1::Int32, K2::Int32, K3::Int32,
                                            stencil::S, bg_v::Float64, bc,
                                            cap, ::Val{ENERGY}, ::Val{SET}) where {S,ENERGY,SET}
    _gather_ad_lines_posq_smem_kernel!(fx, fy, fz, Epot, posq, perm, nsup, grid, box, K1, K2, K3, stencil, bg_v, bc, cap, Val(ENERGY), Val(SET), nothing)
    return
end

# Coalesced LDG.128 `posq` + LDG.32 `s6_slot` single-mesh SMEM gather (DispersionSolver path).
@inline function _gather_ad_lines_posq_s6_smem_kernel!(fx, fy, fz, Epot, posq, s6_slot,
                                               perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                               grid, box, K1::Int32, K2::Int32, K3::Int32,
                                               stencil::S, bg_v::Float64, bc,
                                               cap, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,ENERGY,SET}
    s6_slot = _const_ro(s6_slot); perm = _const_ro(perm); nsup = _const_ro(nsup)
    grid = _const_ro(grid); box = _const_ro(box)
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return

    tid0 = threadIdx().x - Int32(1)
    warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    xi, yi, zi, _ = _ldg_posq(posq, slot)
    @inbounds wi = s6_slot[slot]
    @inbounds i = perm[slot]
    T = typeof(xi)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, T, T, lane)
    active = (i != Int32(0)) & isfinite(xi) & (wi != zero(T))
    i, wi, phi, gx, gy, gz, inv_Lx, inv_Ly, inv_Lz = _gather_ad_smem_body(
        i, xi, yi, zi, wi, active, grid, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz,
        K1, K2, K3, stencil, S_id, tid0, warp_id, lane, bc, cap, Val(ENERGY))
    _write_single_gather_out!(fx, fy, fz, Epot, i, wi, phi, gx, gy, gz, K1, K2, K3,
                              inv_Lx, inv_Ly, inv_Lz, bg_v, f_scale, Val(ENERGY), Val(SET), box)
    return
end
function _gather_ad_lines_posq_s6_smem_kernel!(fx, fy, fz, Epot, posq, s6_slot,
                                               perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                               grid, box, K1::Int32, K2::Int32, K3::Int32,
                                               stencil::S, bg_v::Float64, bc,
                                               cap, ::Val{ENERGY}, ::Val{SET}) where {S,ENERGY,SET}
    _gather_ad_lines_posq_s6_smem_kernel!(fx, fy, fz, Epot, posq, s6_slot, perm, nsup, grid, box, K1, K2, K3, stencil, bg_v, bc, cap, Val(ENERGY), Val(SET), nothing)
    return
end

function _gather_ad_lines_smem_fc_kernel!(fc_out, fc_scale::Float32, Epot, rx, ry, rz, q,
                                          perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                          grid, box, K1::Int32, K2::Int32, K3::Int32,
                                          stencil::S, bg_v::Float64, cap, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,ENERGY,SET}
    S_id = blockIdx().x
    S_id > (@inbounds _const_ro(nsup)[1]) && return
    tid0 = threadIdx().x - Int32(1)
    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    i, qi, phi, gx, gy, gz, inv_Lx, inv_Ly, inv_Lz = _gather_ad_smem_sums(
        rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3, stencil, cap, Val(ENERGY))
    active = (i != Int32(0)) & (qi != zero(eltype(grid)))
    _write_single_fc_out!(fc_out, fc_scale, Epot, perm, slot, qi, active, phi, gx, gy, gz,
                          K1, K2, K3, inv_Lx, inv_Ly, inv_Lz, bg_v, f_scale, Val(ENERGY), Val(SET), box)
    return
end

function _gather_ad_lines_posq_smem_fc_kernel!(fc_out, fc_scale::Float32, Epot, posq, s6_slot, perm,
                                               nsup::CuDeviceVector{Int32}, grid, box, K1::Int32, K2::Int32, K3::Int32,
                                               stencil::S, bg_v::Float64, bc, cap, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,ENERGY,SET}
    nsup = _const_ro(nsup); grid = _const_ro(grid); box = _const_ro(box)
    s6_slot !== nothing && (s6_slot = _const_ro(s6_slot))
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return
    tid0 = threadIdx().x - Int32(1); warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    xi, yi, zi, q_raw = _ldg_posq(posq, slot)
    wi = s6_slot === nothing ? q_raw : (@inbounds s6_slot[slot])
    T = typeof(xi)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, T, T, lane)
    active = isfinite(xi) & (wi != zero(T))
    _, wi, phi, gx, gy, gz, inv_Lx, inv_Ly, inv_Lz = _gather_ad_smem_body(
        Int32(0), xi, yi, zi, wi, active, grid, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz,
        K1, K2, K3, stencil, S_id, tid0, warp_id, lane, bc, cap, Val(ENERGY))
    _write_single_fc_out!(fc_out, fc_scale, Epot, perm, slot, wi, active, phi, gx, gy, gz,
                          K1, K2, K3, inv_Lx, inv_Ly, inv_Lz, bg_v, f_scale, Val(ENERGY), Val(SET), box)
    return
end

function _launch_gather_cap!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup,
                             grid, box, K1::Int32, K2::Int32, K3::Int32,
                             stencil, bg_v::Float64, nsmax::Int,
                             cap::Integer, ::Val{ENERGY}, ::Val{SET};
                             posq=nothing, s6_slot=nothing, bc=nothing,
                             f_scale=nothing, launch::Bool=true,
                             fc_out=nothing, fc_scale::Real=0.0) where {ENERGY,SET}
    T = eltype(grid); cap_i32 = Int32(cap); shmem = _mesh_tile_shmem_bytes(T, cap_i32, 1)
    bc_use = (bc !== nothing && length(bc[1]) >= nsmax) ? (bc[1], bc[2], bc[3]) : nothing
    grid = _maybe_cpasync_grid(grid, K1)
    if fc_out !== nothing
        fcs = _resolve_fc_scale(fc_out, fc_scale)
        perm_e = ENERGY ? perm : nothing
        if posq !== nothing
            box_d = _prep_mesh_box(box, T, T)
            k = @cuda launch=false _gather_ad_lines_posq_smem_fc_kernel!(
                fc_out, fcs, Epot, posq, s6_slot, perm_e, nsup, grid, box_d, K1, K2, K3,
                stencil, bg_v, bc_use, cap_i32, Val(ENERGY), Val(SET), f_scale)
            _configure_mesh_smem!(k, shmem)
            launch && k(fc_out, fcs, Epot, posq, s6_slot, perm_e, nsup, grid, box_d, K1, K2, K3,
                        stencil, bg_v, bc_use, cap_i32, Val(ENERGY), Val(SET), f_scale;
                        threads=GATHER_SMEM_THREADS, blocks=nsmax, shmem)
        else
            box_d = _prep_mesh_box(box, eltype(rx), T)
            k = @cuda launch=false _gather_ad_lines_smem_fc_kernel!(
                fc_out, fcs, Epot, rx, ry, rz, q, perm, nsup, grid, box_d, K1, K2, K3,
                stencil, bg_v, cap_i32, Val(ENERGY), Val(SET), f_scale)
            _configure_mesh_smem!(k, shmem)
            launch && k(fc_out, fcs, Epot, rx, ry, rz, q, perm, nsup, grid, box_d, K1, K2, K3,
                        stencil, bg_v, cap_i32, Val(ENERGY), Val(SET), f_scale;
                        threads=GATHER_SMEM_THREADS, blocks=nsmax, shmem)
        end
        return nothing
    end
    fs_tail = f_scale === nothing ? () : (f_scale,)
    if posq !== nothing && s6_slot !== nothing
        box_d = _prep_mesh_box(box, T, T)
        k = @cuda launch=false _gather_ad_lines_posq_s6_smem_kernel!(
            fx, fy, fz, Epot, posq, s6_slot, perm, nsup, grid, box_d, K1, K2, K3,
            stencil, bg_v, bc_use, cap_i32, Val(ENERGY), Val(SET), fs_tail...)
        _configure_mesh_smem!(k, shmem)
        launch && k(fx, fy, fz, Epot, posq, s6_slot, perm, nsup, grid, box_d, K1, K2, K3,
                    stencil, bg_v, bc_use, cap_i32, Val(ENERGY), Val(SET), fs_tail...;
                    threads=GATHER_SMEM_THREADS, blocks=nsmax, shmem)
    elseif posq !== nothing
        box_d = _prep_mesh_box(box, T, T)
        k = @cuda launch=false _gather_ad_lines_posq_smem_kernel!(
            fx, fy, fz, Epot, posq, perm, nsup, grid, box_d, K1, K2, K3,
            stencil, bg_v, bc_use, cap_i32, Val(ENERGY), Val(SET), fs_tail...)
        _configure_mesh_smem!(k, shmem)
        launch && k(fx, fy, fz, Epot, posq, perm, nsup, grid, box_d, K1, K2, K3,
                    stencil, bg_v, bc_use, cap_i32, Val(ENERGY), Val(SET), fs_tail...;
                    threads=GATHER_SMEM_THREADS, blocks=nsmax, shmem)
    else
        box_d = _prep_mesh_box(box, eltype(rx), T)
        k = @cuda launch=false _gather_ad_lines_smem_kernel!(
            fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box_d, K1, K2, K3,
            stencil, bg_v, cap_i32, Val(ENERGY), Val(SET), fs_tail...)
        _configure_mesh_smem!(k, shmem)
        launch && k(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box_d, K1, K2, K3,
                    stencil, bg_v, cap_i32, Val(ENERGY), Val(SET), fs_tail...;
                    threads=GATHER_SMEM_THREADS, blocks=nsmax, shmem)
    end
    return nothing
end
_launch_gather_cap!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup,
                    grid, box, K1::Int32, K2::Int32, K3::Int32,
                    stencil, bg_v::Float64, nsmax::Int,
                    ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}; kwargs...) where {CAP,ENERGY,SET} =
    _launch_gather_cap!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
                        stencil, bg_v, nsmax, CAP, Val(ENERGY), Val(SET); kwargs...)

function _launch_gather_tpa1_dispatch!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup,
                                       grid, box, K1::Int32, K2::Int32, K3::Int32,
                                       stencil, bg_v::Float64, nsmax::Int, cap::Int,
                                       ::Val{ENERGY}, ::Val{SET};
                                       posq=nothing, s6_slot=nothing, bc=nothing,
                                       f_scale=nothing, launch::Bool=true,
                                       fc_out=nothing, fc_scale::Real=0.0) where {ENERGY,SET}
    return _launch_gather_cap!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
                               stencil, bg_v, nsmax, cap, Val(ENERGY), Val(SET);
                               posq, s6_slot, bc, f_scale, launch, fc_out, fc_scale)
end

function _launch_gather_supercluster!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup,
                                      grid, box, K1::Int32, K2::Int32, K3::Int32,
                                      stencil, bg_v::Float64, nsmax::Int,
                                      ::Val{ENERGY}, ::Val{SET};
                                      posq=nothing, s6_slot=nothing, bc=nothing, nvox_act=nothing,
                                      f_scale=nothing, launch::Bool=true,
                                      fc_out=nothing, fc_scale::Real=0.0) where {ENERGY,SET}
    T = eltype(grid)
    P = _stencil_order(stencil)
    N = rx !== nothing ? length(rx) : (perm !== nothing ? length(perm) : length(posq))
    cap = _mesh_dyn_cap(P, T, N, K1, K2, K3, nvox_act)
    if P == 4 || P == 5 || P == 6
        tpa = _select_mesh_tpa_v15_dev(P, cld(N, 64), cap, T)
        if tpa == 1
            _launch_gather_tpa1_dispatch!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
                                          stencil, bg_v, nsmax, cap, Val(ENERGY), Val(SET);
                                          posq, s6_slot, bc, f_scale, launch, fc_out, fc_scale)
        elseif P == 4
            _launch_gather_tpa_dispatch!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
                                         stencil, bg_v, nsmax, Val(4), cap, tpa, Val(ENERGY), Val(SET);
                                         posq, s6_slot, bc, f_scale, launch, fc_out, fc_scale)
        elseif P == 5
            _launch_gather_tpa_dispatch!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
                                         stencil, bg_v, nsmax, Val(5), cap, tpa, Val(ENERGY), Val(SET);
                                         posq, s6_slot, bc, f_scale, launch, fc_out, fc_scale)
        else
            _launch_gather_tpa_dispatch!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
                                         stencil, bg_v, nsmax, Val(6), cap, tpa, Val(ENERGY), Val(SET);
                                         posq, s6_slot, bc, f_scale, launch, fc_out, fc_scale)
        end
    else
        _launch_gather_cap!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
                            stencil, bg_v, nsmax, cap, Val(ENERGY), Val(SET);
                            posq, s6_slot, bc, f_scale, launch, fc_out, fc_scale)
    end
    return nothing
end

# P = 4 tpa2 gather weights (2 threads/atom) from `_grid_cell_p4` local offset:
# each thread evaluates half the mirror pairs in lockstep, exchanges x/y via 8 shfl_xor_sync
# and exchanges only the single needed z-plane pair via 2 shfl_xor_sync (10 shuffles total).
@inline function _gather_weights2_cell(s::ProlatePolyStencil{4,T,D,2}, tau1::T, tau2::T, tau3::T, sub::Int32) where {T,D}
    is0 = (sub == Int32(0))
    xa, dxa, xb, dxb = _node_poly_pair2(s.c, tau1, is0)
    ya, dya, yb, dyb = _node_poly_pair2(s.c, tau2, is0)
    za, dza, zb, dzb = _node_poly_pair2(s.c, tau3, is0)

    xpa = shfl_xor_sync(0xffffffff, xa, Int32(1)); dxpa = shfl_xor_sync(0xffffffff, dxa, Int32(1))
    xpb = shfl_xor_sync(0xffffffff, xb, Int32(1)); dxpb = shfl_xor_sync(0xffffffff, dxb, Int32(1))
    ypa = shfl_xor_sync(0xffffffff, ya, Int32(1)); dypa = shfl_xor_sync(0xffffffff, dya, Int32(1))
    ypb = shfl_xor_sync(0xffffffff, yb, Int32(1)); dypb = shfl_xor_sync(0xffffffff, dyb, Int32(1))
    z_hi = shfl_xor_sync(0xffffffff, ifelse(is0, zb, za), Int32(1))
    dz_hi = shfl_xor_sync(0xffffffff, ifelse(is0, dzb, dza), Int32(1))

    w1 = (ifelse(is0, xa, xpa), ifelse(is0, xpa, xa), ifelse(is0, xpb, xb), ifelse(is0, xb, xpb))
    dw1 = (ifelse(is0, dxa, dxpa), ifelse(is0, dxpa, dxa), ifelse(is0, dxpb, dxb), ifelse(is0, dxb, dxpb))
    w2 = (ifelse(is0, ya, ypa), ifelse(is0, ypa, ya), ifelse(is0, ypb, yb), ifelse(is0, yb, ypb))
    dw2 = (ifelse(is0, dya, dypa), ifelse(is0, dypa, dya), ifelse(is0, dypb, dyb), ifelse(is0, dyb, dypb))
    w3_lo = ifelse(is0, za, zb)
    dw3_lo = ifelse(is0, dza, dzb)
    return w1, dw1, w2, dw2, w3_lo, z_hi, dw3_lo, dz_hi
end
@inline function _gather_weights2_cell(s, u1::T, u2::T, u3::T, sub::Int32) where {T}
    is0 = (sub == Int32(0))
    _, w1, dw1 = window_stencil(s, u1)
    _, w2, dw2 = window_stencil(s, u2)
    _, w3, dw3 = window_stencil(s, u3)
    return w1, dw1, w2, dw2,
           ifelse(is0, w3[1], w3[3]), ifelse(is0, w3[2], w3[4]),
           ifelse(is0, dw3[1], dw3[3]), ifelse(is0, dw3[2], dw3[4])
end

@generated function _xygather_smem_p4(tile, bz::Int32, nx::Int32,
                                      w1::NTuple{4,T}, dw1::NTuple{4,T},
                                      w2::NTuple{4,T}, dw2::NTuple{4,T}) where {T}
    ex = Expr(:block, Expr(:meta, :inline), :(sy0 = zero(T)), :(syx = zero(T)), :(syy = zero(T)))
    for j2 in 1:4
        push!(ex.args,
              :((sx0, sxx) = _xgather_smem(tile, bz + Int32($(j2 - 1)) * nx, w1, dw1)),
              :(sy0 = muladd(w2[$j2], sx0, sy0)),
              :(syx = muladd(w2[$j2], sxx, syx)),
              :(syy = muladd(dw2[$j2], sx0, syy)))
    end
    push!(ex.args, :(return sy0, syx, syy))
    return ex
end

# Actual-bbox slab tiering (`sbhx/y/z`) with zero-stall device probe cache.
const _SBH_BBOX_CACHE = Dict{Tuple{UInt,NTuple{3,Int},Int},Union{Nothing,Float64}}()

@inline function _unpack_bc_sbh(bc, sbh)
    bc isa NTuple{6,Any} && return (bc[1], bc[2], bc[3]), (sbh === nothing ? (bc[4], bc[5], bc[6]) : sbh)
    return bc, sbh
end

function _actual_bbox_nvox(sbhx::AbstractVector, sbhy::AbstractVector, sbhz::AbstractVector,
                           ns::Int, Lx::Float64, Ly::Float64, Lz::Float64,
                           K1::Integer, K2::Integer, K3::Integer, P::Integer)
    n = min(ns, length(sbhx), length(sbhy), length(sbhz))
    n <= 0 && return nothing
    kx = 2.0 * Float64(K1) / Lx; ky = 2.0 * Float64(K2) / Ly; kz = 2.0 * Float64(K3) / Lz
    p1 = Float64(P) + 1.0
    vals = Float64[]; sizehint!(vals, n)
    @inbounds for s in 1:n
        hx = Float64(sbhx[s]); hy = Float64(sbhy[s]); hz = Float64(sbhz[s])
        (isfinite(hx) && isfinite(hy) && isfinite(hz) && (hx > 0.0 || hy > 0.0 || hz > 0.0)) || continue
        (hx < 0.35 * Lx && hy < 0.35 * Ly && hz < 0.35 * Lz) || continue
        push!(vals, (hx * kx + p1) * (hy * ky + p1) * (hz * kz + p1))
    end
    isempty(vals) && return nothing
    sort!(vals)
    return vals[clamp(ceil(Int, 0.95 * length(vals)), 1, length(vals))]
end

@inline function _actual_bbox_nvox(hx::Real, hy::Real, hz::Real,
                                   Lx::Float64, Ly::Float64, Lz::Float64,
                                   K1::Integer, K2::Integer, K3::Integer, P::Integer)
    (isfinite(hx) && isfinite(hy) && isfinite(hz) && hx >= 0 && hy >= 0 && hz >= 0) || return nothing
    p1 = Float64(P) + 1.0
    return (2.0 * Float64(hx) * Float64(K1) / Lx + p1) *
           (2.0 * Float64(hy) * Float64(K2) / Ly + p1) *
           (2.0 * Float64(hz) * Float64(K3) / Lz + p1)
end

function _occupied_nvox_from_bc(bcx::AbstractVector, bcy::AbstractVector, bcz::AbstractVector,
                                ns::Int, N::Int, Lx::Float64, Ly::Float64, Lz::Float64,
                                K1::Integer, K2::Integer, K3::Integer, P::Integer)
    n = min(ns, length(bcx), length(bcy), length(bcz))
    (n <= 0 || N <= 0) && return nothing
    mnx = Inf; mxx = -Inf; mny = Inf; mxy = -Inf; mnz = Inf; mxz = -Inf; cnt = 0
    @inbounds for s in 1:n
        x = Float64(bcx[s]); y = Float64(bcy[s]); z = Float64(bcz[s])
        (isfinite(x) && isfinite(y) && isfinite(z)) || continue
        mnx = min(mnx, x); mxx = max(mxx, x); mny = min(mny, y); mxy = max(mxy, y)
        mnz = min(mnz, z); mxz = max(mxz, z); cnt += 1
    end
    cnt == 0 && return nothing
    pad = cbrt((Lx * Ly * Lz) / max(Float64(cnt), 1.0)) * 0.5
    focc = clamp((mxx - mnx + pad) / Lx, 0.05, 1.0) * clamp((mxy - mny + pad) / Ly, 0.05, 1.0) *
           clamp((mxz - mnz + pad) / Lz, 0.05, 1.0)
    focc >= 0.80 && return nothing
    side = cbrt(64.0 * focc * Float64(K1) * Float64(K2) * Float64(K3) / Float64(N)) + Float64(P - 1)
    return 1.35 * side * side * side
end

function _resolve_actual_nvox(sbh, bc, nsup, N::Int, box_h::Union{NTuple{3,<:Real},Definitions.TriclinicBox3},
                              K1::Integer, K2::Integer, K3::Integer, P::Integer;
                              allow_bc_fallback::Bool=false)
    Lx, Ly, Lz = _host_box_lengths(box_h); v = nothing
    if sbh isa NTuple{3,<:Real}
        v = _actual_bbox_nvox(sbh[1], sbh[2], sbh[3], Lx, Ly, Lz, K1, K2, K3, P)
    elseif sbh isa NTuple{3,<:AbstractVector}
        if sbh[1] isa CuArray
            key = (objectid(sbh[1]), (Int(K1), Int(K2), Int(K3)), Int(P))
            if haskey(_SBH_BBOX_CACHE, key)
                v = _SBH_BBOX_CACHE[key]
            elseif !_stream_is_capturing()
                ns = min(nsup !== nothing ? Int(Array(view(nsup, 1:1))[1]) : length(sbh[1]),
                         length(sbh[1]), length(sbh[2]), length(sbh[3]))
                if ns > 0
                    v = _actual_bbox_nvox(Array(view(sbh[1], 1:ns)), Array(view(sbh[2], 1:ns)),
                                          Array(view(sbh[3], 1:ns)), ns, Lx, Ly, Lz, K1, K2, K3, P)
                    _SBH_BBOX_CACHE[key] = v
                end
            end
        else
            ns = nsup isa AbstractVector ? Int(nsup[1]) : length(sbh[1])
            v = _actual_bbox_nvox(sbh[1], sbh[2], sbh[3], ns, Lx, Ly, Lz, K1, K2, K3, P)
        end
    end
    v !== nothing && return v
    if allow_bc_fallback && bc isa NTuple{3,<:AbstractVector}
        if bc[1] isa CuArray
            key = (objectid(bc[1]), (Int(K1), Int(K2), Int(K3)), Int(P))
            haskey(_SBH_BBOX_CACHE, key) && return _SBH_BBOX_CACHE[key]
            _stream_is_capturing() && return nothing
            ns = min(nsup !== nothing ? Int(Array(view(nsup, 1:1))[1]) : length(bc[1]),
                     length(bc[1]), length(bc[2]), length(bc[3]))
            ns <= 0 && return nothing
            v = _occupied_nvox_from_bc(Array(view(bc[1], 1:ns)), Array(view(bc[2], 1:ns)),
                                       Array(view(bc[3], 1:ns)), ns, N, Lx, Ly, Lz, K1, K2, K3, P)
            _SBH_BBOX_CACHE[key] = v
            return v
        end
        ns = nsup isa AbstractVector ? Int(nsup[1]) : length(bc[1])
        return _occupied_nvox_from_bc(bc[1], bc[2], bc[3], ns, N, Lx, Ly, Lz, K1, K2, K3, P)
    end
    return nothing
end

@inline function _smem_mesh_dense_bbox(N::Integer, K1::Integer, K2::Integer, K3::Integer,
                                       P::Integer, cap::Integer, nvox_act::Union{Nothing,Float64})
    nvox_act !== nothing && return nvox_act <= 1.05 * Float64(cap)
    return _smem_mesh_dense(N, K1, K2, K3, P, cap)
end
