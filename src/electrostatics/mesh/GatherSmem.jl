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

@inline function _gather_ad_smem_body(i::Int32, xi::T, yi::T, zi::T, qi::T, active::Bool,
                                      grid, inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                      K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                      S_id::Int32, tid0::Int32, warp_id::Int32, lane::Int32,
                                      bc, ::Val{CAP}, ::Val{ENERGY}) where {T,S,CAP,ENERGY}
    P = _stencil_order(stencil)
    tile = CuStaticSharedArray(T, CAP)

    b1, t1 = active ? _grid_cell_tpa1(stencil, xi, inv_Lx, K1) : (Int32(0), zero(T))
    b2, t2 = active ? _grid_cell_tpa1(stencil, yi, inv_Ly, K2) : (Int32(0), zero(T))
    b3, t3 = active ? _grid_cell_tpa1(stencil, zi, inv_Lz, K3) : (Int32(0), zero(T))

    ref1, ref2, ref3 = _smem_ref_or_pick(bc, b1, b2, b3, active, inv_Lx, inv_Ly, inv_Lz,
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

    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(CAP))
    nxy = nx * ny
    k1k2 = K1 * K2

    # Issue global tile loads before window evaluation so load latency hides behind Hermite/Horner math.
    if use_smem
        _smem_load_tile!(tile, grid, ref1, ref2, ref3, dmin1, dmin2, dmin3,
                         nx, ny, nz, nxy, unsafe_trunc(Int32, nvox64),
                         K1, K2, K3, k1k2, tid0, Val(GATHER_SMEM_THREADS))
    end

    w1, dw1 = _stencil_tpa1(stencil, t1)
    w2, dw2 = _stencil_tpa1(stencil, t2)
    w3, dw3 = _stencil_tpa1(stencil, t3)

    phi = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    if use_smem
        sync_threads()
        if active
            base0 = (d1 - dmin1) + nx * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
            phi, gx, gy, gz = _gather3d_smem(tile, base0, nx, nxy, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
        end
    else
        if active
            phi, gx, gy, gz = _gather3d_glob(grid, b1, b2, b3, K1, K2, K3, k1k2, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
        end
    end
    return i, qi, phi, gx, gy, gz, inv_Lx, inv_Ly, inv_Lz
end

@inline function _gather_ad_smem_sums(rx, ry, rz, q, perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                      grid, box, K1::Int32, K2::Int32, K3::Int32,
                                      stencil::S, ::Val{CAP}, ::Val{ENERGY}) where {S,CAP,ENERGY}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q)
    perm = _const_ro(perm); nsup = _const_ro(nsup); grid = _const_ro(grid); box = _const_ro(box)
    T = eltype(rx)
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    inv_Lx = one(T) / Lx; inv_Ly = one(T) / Ly; inv_Lz = one(T) / Lz
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    if S_id > ns
        return Int32(0), zero(T), zero(T), zero(T), zero(T), zero(T), inv_Lx, inv_Ly, inv_Lz
    end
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
    return _gather_ad_smem_body(i, xi, yi, zi, qi, active, grid, inv_Lx, inv_Ly, inv_Lz,
                                K1, K2, K3, stencil, S_id, tid0, warp_id, lane, nothing, Val(CAP), Val(ENERGY))
end

@inline function _write_single_gather_out!(fx, fy, fz, Epot, i::Int32, qi::T, phi::T,
                                           gx::T, gy::T, gz::T, K1::Int32, K2::Int32, K3::Int32,
                                           inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                           bg_v::Float64, f_scale, ::Val{ENERGY}, ::Val{SET}) where {T,ENERGY,SET}
    bg = (ENERGY && bg_v != 0.0) ? T(bg_v * (Float64(inv_Lx) * Float64(inv_Ly) * Float64(inv_Lz))) : zero(T)
    qfs = _apply_fscale(qi, f_scale)
    @inbounds if SET && i != Int32(0)
        fx[i] = -(qfs * gx * (T(K1) * inv_Lx))
        fy[i] = -(qfs * gy * (T(K2) * inv_Ly))
        fz[i] = -(qfs * gz * (T(K3) * inv_Lz))
        ENERGY && (Epot[i] = T(0.5) * qi * phi + bg * qi)
    elseif !SET && i != Int32(0) && qi != zero(T)
        fx[i] -= qfs * gx * (T(K1) * inv_Lx)
        fy[i] -= qfs * gy * (T(K2) * inv_Ly)
        fz[i] -= qfs * gz * (T(K3) * inv_Lz)
        ENERGY && (Epot[i] += T(0.5) * qi * phi + bg * qi)
    end
    return nothing
end

@inline function _gather_ad_lines_smem_kernel!(fx, fy, fz, Epot, rx, ry, rz, q,
                                       perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                       grid, box, K1::Int32, K2::Int32, K3::Int32,
                                       stencil::S, bg_v::Float64, ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,CAP,ENERGY,SET}
    i, qi, phi, gx, gy, gz, inv_Lx, inv_Ly, inv_Lz = _gather_ad_smem_sums(
        rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3, stencil, Val(CAP), Val(ENERGY))
    _write_single_gather_out!(fx, fy, fz, Epot, i, qi, phi, gx, gy, gz, K1, K2, K3,
                              inv_Lx, inv_Ly, inv_Lz, bg_v, f_scale, Val(ENERGY), Val(SET))
    return
end
function _gather_ad_lines_smem_kernel!(fx, fy, fz, Epot, rx, ry, rz, q,
                                       perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                       grid, box, K1::Int32, K2::Int32, K3::Int32,
                                       stencil::S, bg_v::Float64, ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}) where {S,CAP,ENERGY,SET}
    _gather_ad_lines_smem_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3, stencil, bg_v, Val(CAP), Val(ENERGY), Val(SET), nothing)
    return
end

# Coalesced LDG.128 slot-ordered `posq` single-mesh SMEM gather (perm used only for force scatter).
@inline function _gather_ad_lines_posq_smem_kernel!(fx, fy, fz, Epot, posq,
                                            perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                            grid, box, K1::Int32, K2::Int32, K3::Int32,
                                            stencil::S, bg_v::Float64, bc,
                                            ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,CAP,ENERGY,SET}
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
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    inv_Lx = one(T) / Lx; inv_Ly = one(T) / Ly; inv_Lz = one(T) / Lz
    active = (i != Int32(0)) & isfinite(xi) & (qi != zero(T))
    i, qi, phi, gx, gy, gz, inv_Lx, inv_Ly, inv_Lz = _gather_ad_smem_body(
        i, xi, yi, zi, qi, active, grid, inv_Lx, inv_Ly, inv_Lz,
        K1, K2, K3, stencil, S_id, tid0, warp_id, lane, bc, Val(CAP), Val(ENERGY))
    _write_single_gather_out!(fx, fy, fz, Epot, i, qi, phi, gx, gy, gz, K1, K2, K3,
                              inv_Lx, inv_Ly, inv_Lz, bg_v, f_scale, Val(ENERGY), Val(SET))
    return
end
function _gather_ad_lines_posq_smem_kernel!(fx, fy, fz, Epot, posq,
                                            perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                            grid, box, K1::Int32, K2::Int32, K3::Int32,
                                            stencil::S, bg_v::Float64, bc,
                                            ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}) where {S,CAP,ENERGY,SET}
    _gather_ad_lines_posq_smem_kernel!(fx, fy, fz, Epot, posq, perm, nsup, grid, box, K1, K2, K3, stencil, bg_v, bc, Val(CAP), Val(ENERGY), Val(SET), nothing)
    return
end

# Coalesced LDG.128 `posq` + LDG.32 `s6_slot` single-mesh SMEM gather (DispersionSolver path).
@inline function _gather_ad_lines_posq_s6_smem_kernel!(fx, fy, fz, Epot, posq, s6_slot,
                                               perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                               grid, box, K1::Int32, K2::Int32, K3::Int32,
                                               stencil::S, bg_v::Float64, bc,
                                               ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,CAP,ENERGY,SET}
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
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    inv_Lx = one(T) / Lx; inv_Ly = one(T) / Ly; inv_Lz = one(T) / Lz
    active = (i != Int32(0)) & isfinite(xi) & (wi != zero(T))
    i, wi, phi, gx, gy, gz, inv_Lx, inv_Ly, inv_Lz = _gather_ad_smem_body(
        i, xi, yi, zi, wi, active, grid, inv_Lx, inv_Ly, inv_Lz,
        K1, K2, K3, stencil, S_id, tid0, warp_id, lane, bc, Val(CAP), Val(ENERGY))
    _write_single_gather_out!(fx, fy, fz, Epot, i, wi, phi, gx, gy, gz, K1, K2, K3,
                              inv_Lx, inv_Ly, inv_Lz, bg_v, f_scale, Val(ENERGY), Val(SET))
    return
end
function _gather_ad_lines_posq_s6_smem_kernel!(fx, fy, fz, Epot, posq, s6_slot,
                                               perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                               grid, box, K1::Int32, K2::Int32, K3::Int32,
                                               stencil::S, bg_v::Float64, bc,
                                               ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}) where {S,CAP,ENERGY,SET}
    _gather_ad_lines_posq_s6_smem_kernel!(fx, fy, fz, Epot, posq, s6_slot, perm, nsup, grid, box, K1, K2, K3, stencil, bg_v, bc, Val(CAP), Val(ENERGY), Val(SET), nothing)
    return
end

function _launch_gather_cap!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup,
                             grid, box, K1::Int32, K2::Int32, K3::Int32,
                             stencil, bg_v::Float64, nsmax::Int,
                             ::Val{CAP}, ::Val{ENERGY}, ::Val{SET};
                             posq=nothing, s6_slot=nothing, bc=nothing,
                             f_scale=nothing, launch::Bool=true) where {CAP,ENERGY,SET}
    bc_use = (bc !== nothing && length(bc[1]) >= nsmax) ? bc : nothing
    fs_tail = f_scale === nothing ? () : (f_scale,)
    if posq !== nothing && s6_slot !== nothing
        k = @cuda launch=false _gather_ad_lines_posq_s6_smem_kernel!(
            fx, fy, fz, Epot, posq, s6_slot, perm, nsup, grid, box, K1, K2, K3,
            stencil, bg_v, bc_use, Val(CAP), Val(ENERGY), Val(SET), fs_tail...)
        _configure_mesh_smem!(k)
        launch && k(fx, fy, fz, Epot, posq, s6_slot, perm, nsup, grid, box, K1, K2, K3,
                    stencil, bg_v, bc_use, Val(CAP), Val(ENERGY), Val(SET), fs_tail...;
                    threads=GATHER_SMEM_THREADS, blocks=nsmax)
    elseif posq !== nothing
        k = @cuda launch=false _gather_ad_lines_posq_smem_kernel!(
            fx, fy, fz, Epot, posq, perm, nsup, grid, box, K1, K2, K3,
            stencil, bg_v, bc_use, Val(CAP), Val(ENERGY), Val(SET), fs_tail...)
        _configure_mesh_smem!(k)
        launch && k(fx, fy, fz, Epot, posq, perm, nsup, grid, box, K1, K2, K3,
                    stencil, bg_v, bc_use, Val(CAP), Val(ENERGY), Val(SET), fs_tail...;
                    threads=GATHER_SMEM_THREADS, blocks=nsmax)
    else
        k = @cuda launch=false _gather_ad_lines_smem_kernel!(
            fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
            stencil, bg_v, Val(CAP), Val(ENERGY), Val(SET), fs_tail...)
        _configure_mesh_smem!(k)
        launch && k(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
                    stencil, bg_v, Val(CAP), Val(ENERGY), Val(SET), fs_tail...;
                    threads=GATHER_SMEM_THREADS, blocks=nsmax)
    end
    return nothing
end

function _launch_gather_supercluster!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup,
                                      grid, box, K1::Int32, K2::Int32, K3::Int32,
                                      stencil, bg_v::Float64, nsmax::Int,
                                      ::Val{ENERGY}, ::Val{SET};
                                      posq=nothing, s6_slot=nothing, bc=nothing,
                                      f_scale=nothing, launch::Bool=true) where {ENERGY,SET}
    T = eltype(rx)
    P = _stencil_order(stencil)
    if T === Float32 && P == 4
        tier = _p4_single_tile_tier(length(rx), K1, K2, K3)
        if tier == 1
            _launch_gather_cap!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
                                stencil, bg_v, nsmax, Val(GATHER_P4_SMALL_TILE_CAP_F32), Val(ENERGY), Val(SET); posq, s6_slot, bc, f_scale, launch)
        elseif tier == 2
            _launch_gather_cap!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
                                stencil, bg_v, nsmax, Val(GATHER_TILE_CAP_F32), Val(ENERGY), Val(SET); posq, s6_slot, bc, f_scale, launch)
        else
            _launch_gather_cap!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
                                stencil, bg_v, nsmax, Val(GATHER_P4_LARGE_TILE_CAP_F32), Val(ENERGY), Val(SET); posq, s6_slot, bc, f_scale, launch)
        end
    elseif T === Float32 && P == 5
        tier = _p5_single_tile_tier(length(rx), K1, K2, K3)
        if tier == 1
            _launch_gather_cap!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
                                stencil, bg_v, nsmax, Val(GATHER_TILE_CAP_F32), Val(ENERGY), Val(SET); posq, s6_slot, bc, f_scale, launch)
        elseif tier == 2
            _launch_gather_cap!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
                                stencil, bg_v, nsmax, Val(GATHER_P4_LARGE_TILE_CAP_F32), Val(ENERGY), Val(SET); posq, s6_slot, bc, f_scale, launch)
        else
            _launch_gather_cap!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
                                stencil, bg_v, nsmax, Val(GATHER_LARGE_TILE_CAP_F32), Val(ENERGY), Val(SET); posq, s6_slot, bc, f_scale, launch)
        end
    elseif T === Float32 && P >= 6
        tier = _p6_single_tile_tier(length(rx), K1, K2, K3)
        if tier == 1
            _launch_gather_cap!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
                                stencil, bg_v, nsmax, Val(GATHER_P4_LARGE_TILE_CAP_F32), Val(ENERGY), Val(SET); posq, s6_slot, bc, f_scale, launch)
        elseif tier == 2
            _launch_gather_cap!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
                                stencil, bg_v, nsmax, Val(GATHER_LARGE_TILE_CAP_F32), Val(ENERGY), Val(SET); posq, s6_slot, bc, f_scale, launch)
        else
            _launch_gather_cap!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
                                stencil, bg_v, nsmax, Val(GATHER_P6_TILE_CAP_F32), Val(ENERGY), Val(SET); posq, s6_slot, bc, f_scale, launch)
        end
    else
        _launch_gather_cap!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
                            stencil, bg_v, nsmax, _gather_tile_cap(T), Val(ENERGY), Val(SET); posq, s6_slot, bc, f_scale, launch)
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
