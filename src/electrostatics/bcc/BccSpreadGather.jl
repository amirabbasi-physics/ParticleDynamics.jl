#   BCC Two-Coset P=4 Spread/Gather & Dual (q, s6)
# Uses shared `cp.async.ca.shared.global` 8B SMEM tile preload from `MeshHelpers.jl`,
# two-coset P=4 SMEM spread (Int32 DR guard), paired-lane SMEM gather (`fc_out`
# including `Fixed32ForceMatrix`, mixed `Tr=Float64`, and co-gridded dual `(q, s6)`).

# --- BccSI4Stencil Coordinate & Adapter Helpers ---

@inline function _bcc_cell_coord(x::Tr, inv_L_r::Tr, K::Int32, off::T, ::Type{T}) where {Tr,T}
    s = x * inv_L_r; s -= floor(s); u = T(s * Tr(K))
    u = isfinite(u) ? (u >= T(K) ? u - T(K) : u) : zero(T)
    ug = u - off; fl = floor(ug)
    return _wrap_node(unsafe_trunc(Int32, fl) - Int32(1), K), ug - fl
end

@inline _grid_cell_p4(::BccSI4Stencil{T}, x::T, inv_L::T, K::Int32) where {T} = _bcc_cell_coord(x, inv_L, K, zero(T), T)
@inline _grid_cell_tpa1(::BccSI4Stencil{T}, x::T, inv_L::T, K::Int32) where {T} = _bcc_cell_coord(x, inv_L, K, zero(T), T)
@inline _grid_cell_mixed(::BccSI4Stencil{T}, x::Tr, inv_L::Tr, K::Int32, ::Type{T}) where {T,Tr} = _bcc_cell_coord(x, inv_L, K, zero(T), T)
@inline _weights_p4_tpa1(s::BccSI4Stencil{T}, t::T) where {T} = bcc_si4_weights(s.c, t)
@inline _weights_tpa1(s::BccSI4Stencil{T}, t::T) where {T} = bcc_si4_weights(s.c, t)
@inline _stencil_p4_tpa1(s::BccSI4Stencil{T}, t::T) where {T} = bcc_si4_stencil(s.c, t)
@inline _stencil_tpa1(s::BccSI4Stencil{T}, t::T) where {T} = bcc_si4_stencil(s.c, t)
@inline _window_node(s::BccSI4Stencil{T}, u::T, j::Integer) where {T} = ((k0, w, dw) = window_stencil(s, u); (k0, _tsel(w, Int32(j)), _tsel(dw, Int32(j))))
@inline _window_node_val(s::BccSI4Stencil{T}, u::T, j::Integer) where {T} = ((k0, w) = window_weights(s, u); (k0, _tsel(w, Int32(j))))

# --- Two-Coset P=4 BCC Spread Kernels (Single + Dual, SMEM DR Guard) ---

@inline function _bcc_reduce_minmax_2w(mx::Float32, mn::Float32, lane::Int32, warp_id::Int32)
    for off in (UInt32(16), UInt32(8), UInt32(4), UInt32(2), UInt32(1))
        mx = max(mx, shfl_down_sync(0xffffffff, mx, off)); mn = min(mn, shfl_down_sync(0xffffffff, mn, off))
    end
    sd = CuStaticSharedArray(Float32, (2, 2))
    lane == Int32(0) && (@inbounds (sd[1, warp_id + Int32(1)] = mx; sd[2, warp_id + Int32(1)] = mn))
    sync_threads()
    return (@inbounds max(sd[1, 1], sd[1, 2])), (@inbounds min(sd[2, 1], sd[2, 2]))
end

@inline function _bcc_flush_tile!(grid, grid_off::Int32, tile, ref1::Int32, ref2::Int32, ref3::Int32,
                                  dmin1::Int32, dmin2::Int32, dmin3::Int32, nx::Int32, ny::Int32, nz::Int32,
                                  nxy::Int32, nvox::Int32, K1::Int32, K2::Int32, K3::Int32, tid0::Int32,
                                  inv_scale::Float32, ::Val{I32_SCALED}) where {I32_SCALED}
    ox = _wrap_node(ref1 + dmin1, K1); oy = _wrap_node(ref2 + dmin2, K2); oz = _wrap_node(ref3 + dmin3, K3)
    k1k2 = K1 * K2; z_t = I32_SCALED ? Int32(0) : zero(eltype(tile))
    dx, dy, dz, sdx, sdy, sdz = _init_tile_cursor(tid0, Int32(64), nx, nxy); idx0 = tid0
    while idx0 < nvox
        @inbounds raw = tile[idx0 + Int32(1)]
        if raw != z_t
            gx = ox + dx; gx = ifelse(gx >= K1, gx - K1, gx)
            gy = oy + dy; gy = ifelse(gy >= K2, gy - K2, gy)
            gz = oz + dz; gz = ifelse(gz >= K3, gz - K3, gz)
            Definitions.@red grid[grid_off + gx + K1 * gy + k1k2 * gz + Int32(1)] += I32_SCALED ? (Float32(raw) * inv_scale) : raw
        end
        idx0 += Int32(64); dx, dy, dz = _step_tile_cursor(dx, dy, dz, sdx, sdy, sdz, nx, ny)
    end
    return nothing
end

@inline function _bcc_spread_glob_one!(grid, grid_off::Int32, b1::Int32, b2::Int32, b3::Int32,
                                       K1::Int32, K2::Int32, K3::Int32, k1k2::Int32,
                                       qval::T, w1::NTuple{4,T}, w2::NTuple{4,T}, w3::NTuple{4,T}) where {T}
    for k3 in Int32(0):Int32(3)
        zk = grid_off + k1k2 * _wrap_node(b3 + k3, K3) + Int32(1); w3k = _tsel(w3, k3)
        for k2 in Int32(0):Int32(3)
            yz = zk + K1 * _wrap_node(b2 + k2, K2); q23 = qval * _tsel(w2, k2) * w3k
            for k1 in Int32(0):Int32(3)
                Definitions.@red grid[yz + _wrap_node(b1 + k1, K1)] += q23 * _tsel(w1, k1)
            end
        end
    end
    return nothing
end

@inline function _bcc_spread_channel!(grid, tile, grid_off::Int32, qval::T, has_val::Bool, fits::Bool,
                                      qmax::Float32, qmin::Float32, b1::Int32, b2::Int32, b3::Int32,
                                      ref1::Int32, ref2::Int32, ref3::Int32, d1::Int32, d2::Int32, d3::Int32,
                                      dmin1::Int32, dmin2::Int32, dmin3::Int32, nx::Int32, ny::Int32, nz::Int32,
                                      nxy::Int32, nvox::Int32, K1::Int32, K2::Int32, K3::Int32,
                                      w1::NTuple{4,T}, w2::NTuple{4,T}, w3::NTuple{4,T}, tid0::Int32) where {T}
    if fits & (T === Float32 ? _smem_i32_scale_ok(qmax, qmin) : true)
        _smem_zero_tile!(tile, nvox, tid0, Val(64), Val(true))
        sync_threads()
        if has_val
            base0 = (d1 - dmin1) + nx * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
            qv = T === Float32 ? (qval * (16777216.0f0 / qmax)) : qval
            xr = tid0 & Int32(3); yr = (tid0 >> Int32(2)) & Int32(3); zr = (tid0 >> Int32(4)) & Int32(3)
            w1r = _rot4(w1, xr); xoff = _rot4((Int32(0), Int32(1), Int32(2), Int32(3)), xr)
            w2r = _rot4(w2, yr); yoff = _rot4((Int32(0), nx, nx + nx, Int32(3) * nx), yr)
            w3r = _rot4(w3, zr); zoff = _rot4((Int32(0), nxy, nxy + nxy, Int32(3) * nxy), zr)
            if T === Float32
                _spread_p4_tpa1_tile_i32!(tile, base0, qv * w1r[1], qv * w1r[2], qv * w1r[3], qv * w1r[4], xoff, w2r, yoff, w3r, zoff)
            else
                _spread_p4_tpa1_tile!(tile, base0, qv * w1r[1], qv * w1r[2], qv * w1r[3], qv * w1r[4], xoff, w2r, yoff, w3r, zoff)
            end
        end
        sync_threads()
        _bcc_flush_tile!(grid, grid_off, tile, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nxy, nvox,
                         K1, K2, K3, tid0, T === Float32 ? (qmax * 5.9604645f-8) : 1.0f0, Val(T === Float32))
    elseif has_val
        _bcc_spread_glob_one!(grid, grid_off, b1, b2, b3, K1, K2, K3, K1 * K2, qval, w1, w2, w3)
    end
    return nothing
end

@inline function _bcc_spread_smem_body!(grid_q, grid_d, xi::Tr, yi::Tr, zi::Tr, qi::T, s6i::T,
                                        has_q::Bool, has_d::Bool, inv_Lx_r::Tr, inv_Ly_r::Tr, inv_Lz_r::Tr,
                                        K1::Int32, K2::Int32, K3::Int32, stencil::BccSI4Stencil{T},
                                        cos::Int32, tid0::Int32, warp_id::Int32, lane::Int32,
                                        ::Val{CAP}, ::Val{DUAL}) where {Tr,T,CAP,DUAL}
    tile = CuStaticSharedArray(T === Float32 ? Int32 : T, CAP)
    off = ifelse(cos == Int32(0), zero(T), T(0.5)); grid_off = cos * (K1 * K2 * K3)
    active = DUAL ? (has_q | has_d) : has_q
    b1, t1 = active ? _bcc_cell_coord(xi, inv_Lx_r, K1, off, T) : (Int32(0), zero(T))
    b2, t2 = active ? _bcc_cell_coord(yi, inv_Ly_r, K2, off, T) : (Int32(0), zero(T))
    b3, t3 = active ? _bcc_cell_coord(zi, inv_Lz_r, K3, off, T) : (Int32(0), zero(T))
    ref1, ref2, ref3 = _smem_pick_ref(b1, b2, b3, active, lane, warp_id, Val(2))
    ref1 < Int32(0) && return nothing
    qm = (T === Float32 && has_q) ? abs(Float32(qi)) : 0.0f0
    qmn = (T === Float32 && has_q) ? qm : _DR_MIN_SENTINEL
    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, qmax, qmin = _smem_tile_bbox(
        b1, b2, b3, ref1, ref2, ref3, active, K1, K2, K3, Int32(4), lane, warp_id, qm, qmn, Val(2), Val(1), Val(T === Float32 ? 1 : 0))
    nx <= Int32(0) && return nothing
    fits = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(CAP))
    nvox = unsafe_trunc(Int32, nvox64); nxy = nx * ny
    w1 = bcc_si4_weights(stencil.c, t1); w2 = bcc_si4_weights(stencil.c, t2); w3 = bcc_si4_weights(stencil.c, t3)
    _bcc_spread_channel!(grid_q, tile, grid_off, qi, has_q, fits, qmax, qmin, b1, b2, b3, ref1, ref2, ref3,
                         d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nxy, nvox, K1, K2, K3, w1, w2, w3, tid0)
    if DUAL
        dm = (T === Float32 && has_d) ? abs(Float32(s6i)) : 0.0f0
        dmax, dmin = T === Float32 ? _bcc_reduce_minmax_2w(dm, has_d ? dm : _DR_MIN_SENTINEL, lane, warp_id) : (1.0f0, 1.0f0)
        sync_threads()
        _bcc_spread_channel!(grid_d, tile, grid_off, s6i, has_d, fits, dmax, dmin, b1, b2, b3, ref1, ref2, ref3,
                             d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nxy, nvox, K1, K2, K3, w1, w2, w3, tid0)
    end
    return nothing
end

function _bcc_spread_posq_smem_kernel!(grid_q, grid_d, posq, s6_slot, nsup::CuDeviceVector{Int32}, box,
                                       K1::Int32, K2::Int32, K3::Int32, stencil::BccSI4Stencil{T},
                                       ::Val{CAP}, ::Val{DUAL}) where {T,CAP,DUAL}
    nsup = _const_ro(nsup); box = _const_ro(box); s6_slot !== nothing && (s6_slot = _const_ro(s6_slot))
    bid0 = blockIdx().x - Int32(1); cos = bid0 & Int32(1); S_id = (bid0 >> Int32(1)) + Int32(1)
    S_id > (@inbounds nsup[1]) && return
    tid0 = threadIdx().x - Int32(1); warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    xi, yi, zi, q_raw = _ldg_posq(posq, slot)
    wi = (!DUAL && s6_slot !== nothing) ? (@inbounds s6_slot[slot]) : q_raw
    s6i = DUAL ? (@inbounds s6_slot[slot]) : zero(T)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, _, _, _ = _mesh_box_inv(box, T, T); ok = isfinite(xi)
    _bcc_spread_smem_body!(grid_q, grid_d, xi, yi, zi, wi, s6i, ok & (wi != zero(T)), ok & (s6i != zero(T)),
                           inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, stencil, cos, tid0, warp_id, lane, Val(CAP), Val(DUAL))
    return
end

function _bcc_spread_atom_smem_kernel!(grid_q, grid_d, rx, ry, rz, q, s6, perm::CuDeviceVector{Int32},
                                       nsup::CuDeviceVector{Int32}, box, K1::Int32, K2::Int32, K3::Int32,
                                       stencil::BccSI4Stencil{T}, ::Val{CAP}, ::Val{DUAL}) where {T,CAP,DUAL}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q)
    s6 !== nothing && (s6 = _const_ro(s6)); perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
    bid0 = blockIdx().x - Int32(1); cos = bid0 & Int32(1); S_id = (bid0 >> Int32(1)) + Int32(1)
    S_id > (@inbounds nsup[1]) && return
    Tr = eltype(rx); inv_Lx_r, inv_Ly_r, inv_Lz_r, _, _, _ = _mesh_box_inv(box, Tr, T)
    tid0 = threadIdx().x - Int32(1); warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    @inbounds i = perm[(S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)]
    xi = zero(Tr); yi = zero(Tr); zi = zero(Tr); qi = zero(T); s6i = zero(T)
    i != Int32(0) && (@inbounds (xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = T(q[i]); DUAL && (s6i = T(s6[i]))))
    ok = i != Int32(0)
    _bcc_spread_smem_body!(grid_q, grid_d, xi, yi, zi, qi, s6i, ok & (qi != zero(T)), ok & (s6i != zero(T)),
                           inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, stencil, cos, tid0, warp_id, lane, Val(CAP), Val(DUAL))
    return
end

function _bcc_spread_atoms_kernel!(grid, rx, ry, rz, q, order::CuDeviceVector{Int32}, box,
                                   K1::Int32, K2::Int32, K3::Int32, stencil::BccSI4Stencil{T}) where {T}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q); order = _const_ro(order); box = _const_ro(box)
    gid0 = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x - Int32(1)
    cos = gid0 & Int32(1); idx = (gid0 >> Int32(1)) + Int32(1); idx > length(order) && return
    @inbounds (i = order[idx]; qi = T(q[i])); qi == zero(T) && return
    Tr = eltype(rx); inv_Lx_r, inv_Ly_r, inv_Lz_r, _, _, _ = _mesh_box_inv(box, Tr, T)
    off = ifelse(cos == Int32(0), zero(T), T(0.5))
    @inbounds (xi = rx[i]; yi = ry[i]; zi = rz[i])
    b1, t1 = _bcc_cell_coord(xi, inv_Lx_r, K1, off, T); b2, t2 = _bcc_cell_coord(yi, inv_Ly_r, K2, off, T); b3, t3 = _bcc_cell_coord(zi, inv_Lz_r, K3, off, T)
    _bcc_spread_glob_one!(grid, cos * (K1 * K2 * K3), b1, b2, b3, K1, K2, K3, K1 * K2, qi,
                          bcc_si4_weights(stencil.c, t1), bcc_si4_weights(stencil.c, t2), bcc_si4_weights(stencil.c, t3))
    return
end

# --- Paired-Lane Two-Coset P=4 BCC Gather Kernels (`cp.async` + `fc_out` + Dual) ---

@inline function _bcc_load_2cosets!(tile_a, tile_b, grid_raw, grid_ro, ref1::Int32, ref2::Int32, ref3::Int32,
                                    dmin1::Int32, dmin2::Int32, dmin3::Int32, nx::Int32, ny::Int32, nz::Int32,
                                    nvox64::Int64, K1::Int32, K2::Int32, K3::Int32, k1k2::Int32, tid0::Int32,
                                    ::Val{CAP}, ::Val{CPASYNC}) where {CAP,CPASYNC}
    n3 = k1k2 * K3
    if CPASYNC && (eltype(tile_a) === Float32) && ((K1 & Int32(1)) == Int32(0)) && (grid_raw isa CuDeviceVector{Float32,1})
        ox = _wrap_node(ref1 + dmin1, K1); x_odd = ox & Int32(1); ox_even = ox - x_odd
        nxp = (nx + x_odd + Int32(1)) >> Int32(1); nx_al = nxp << Int32(1)
        if (nx_al <= K1) & (ny <= K2) & (nz <= K3) & (Int64(nx_al) * Int64(ny) * Int64(nz) <= Int64(CAP))
            oy = _wrap_node(ref2 + dmin2, K2); oz = _wrap_node(ref3 + dmin3, K3)
            _smem_load_tile_cpasync!(tile_a, grid_raw, Int32(0), ox_even, oy, oz, nxp, ny, nz, K1, K2, K3, k1k2, tid0, Val(128))
            _smem_load_tile_cpasync!(tile_b, grid_raw, n3,       ox_even, oy, oz, nxp, ny, nz, K1, K2, K3, k1k2, tid0, Val(128))
            return true, true, x_odd, nx_al, nx_al * ny
        end
    end
    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(CAP)); nxy = nx * ny
    if use_smem
        nvox = unsafe_trunc(Int32, nvox64)
        ox = _wrap_node(ref1 + dmin1, K1); oy = _wrap_node(ref2 + dmin2, K2); oz = _wrap_node(ref3 + dmin3, K3)
        tx, ty, tz, sdx, sdy, sdz = _init_tile_cursor(tid0, Int32(128), nx, nxy); idx0 = tid0
        while idx0 < nvox
            ix = ox + tx; ix = ifelse(ix >= K1, ix - K1, ix); iy = oy + ty; iy = ifelse(iy >= K2, iy - K2, iy); iz = oz + tz; iz = ifelse(iz >= K3, iz - K3, iz)
            g1 = ix + K1 * iy + k1k2 * iz + Int32(1)
            @inbounds (tile_a[idx0 + Int32(1)] = grid_ro[g1]; tile_b[idx0 + Int32(1)] = grid_ro[g1 + n3])
            idx0 += Int32(128); tx, ty, tz = _step_tile_cursor(tx, ty, tz, sdx, sdy, sdz, nx, ny)
        end
    end
    return use_smem, false, Int32(0), nx, nxy
end

@inline function _bcc_gather_glob_coset(grid_ro, grid_off::Int32, b1::Int32, b2::Int32, b3::Int32,
                                        K1::Int32, K2::Int32, K3::Int32, k1k2::Int32,
                                        w1::NTuple{4,T}, dw1::NTuple{4,T}, w2::NTuple{4,T}, dw2::NTuple{4,T},
                                        w3::NTuple{4,T}, dw3::NTuple{4,T}, ::Val{ENERGY}) where {T,ENERGY}
    phi = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    for j3 in Int32(0):Int32(3)
        sy0 = zero(T); syx = zero(T); syy = zero(T); zj = grid_off + k1k2 * _wrap_node(b3 + j3, K3) + Int32(1)
        for j2 in Int32(0):Int32(3)
            yz = zj + K1 * _wrap_node(b2 + j2, K2); sx0 = zero(T); sxx = zero(T)
            for j1 in Int32(0):Int32(3)
                c = @inbounds grid_ro[yz + _wrap_node(b1 + j1, K1)]
                sx0 = muladd(_tsel(w1, j1), c, sx0); sxx = muladd(_tsel(dw1, j1), c, sxx)
            end
            w2j = _tsel(w2, j2); dw2j = _tsel(dw2, j2)
            sy0 = muladd(w2j, sx0, sy0); syx = muladd(w2j, sxx, syx); syy = muladd(dw2j, sx0, syy)
        end
        w3j = _tsel(w3, j3); dw3j = _tsel(dw3, j3)
        ENERGY && (phi = muladd(w3j, sy0, phi))
        gx = muladd(w3j, syx, gx); gy = muladd(w3j, syy, gy); gz = muladd(dw3j, sy0, gz)
    end
    return phi, gx, gy, gz
end

@inline function _bcc_gather_paired_body(xi::Tr, yi::Tr, zi::Tr, qi::T, s6i::T, has_q::Bool, has_d::Bool,
                                         grid_q_raw, grid_d_raw, inv_Lx_r::Tr, inv_Ly_r::Tr, inv_Lz_r::Tr,
                                         K1::Int32, K2::Int32, K3::Int32, stencil::BccSI4Stencil{T},
                                         tid0::Int32, cos::Int32, warp_id::Int32, lane::Int32,
                                         ::Val{CAP}, ::Val{ENERGY}, ::Val{CPASYNC}, ::Val{DUAL}) where {Tr,T,CAP,ENERGY,CPASYNC,DUAL}
    gq_ro = _const_ro(grid_q_raw); gd_ro = DUAL ? _const_ro(grid_d_raw) : gq_ro
    tile_a, tile_b = _bcc_alloc_2tiles(T, Val(CAP), Val(CPASYNC))
    active = DUAL ? (has_q | has_d) : has_q; off = ifelse(cos == Int32(0), zero(T), T(0.5))
    b1, t1 = active ? _bcc_cell_coord(xi, inv_Lx_r, K1, off, T) : (Int32(0), zero(T))
    b2, t2 = active ? _bcc_cell_coord(yi, inv_Ly_r, K2, off, T) : (Int32(0), zero(T))
    b3, t3 = active ? _bcc_cell_coord(zi, inv_Lz_r, K3, off, T) : (Int32(0), zero(T))
    ref1, ref2, ref3 = _smem_pick_ref(b1, b2, b3, active, lane, warp_id, Val(4))
    ref1 < Int32(0) && return zero(T), zero(T), zero(T), zero(T)
    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, _, _ = _smem_tile_bbox(
        b1, b2, b3, ref1, ref2, ref3, active, K1, K2, K3, Int32(4), lane, warp_id, 0.0f0, 0.0f0, Val(4), Val(1), Val(0))
    nx <= Int32(0) && return zero(T), zero(T), zero(T), zero(T)
    k1k2 = K1 * K2
    use_smem, use_cp, x_shift, nx_t, nxy_t = _bcc_load_2cosets!(
        tile_a, tile_b, grid_q_raw, gq_ro, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, K1, K2, K3, k1k2, tid0, Val(CAP), Val(CPASYNC))
    w1, dw1 = bcc_si4_stencil(stencil.c, t1); w2, dw2 = bcc_si4_stencil(stencil.c, t2); w3, dw3 = bcc_si4_stencil(stencil.c, t3)
    acc0 = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    if use_smem
        use_cp && _cp_async_wait_all!(); sync_threads()
        base0 = (d1 - dmin1 + x_shift) + nx_t * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
        if has_q
            p, x1, y1, z1 = cos == Int32(0) ? _gather3d_smem(tile_a, base0, nx_t, nxy_t, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY)) :
                                              _gather3d_smem(tile_b, base0, nx_t, nxy_t, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
            if DUAL; ENERGY && (acc0 = muladd(qi, p, acc0)); gx = muladd(qi, x1, gx); gy = muladd(qi, y1, gy); gz = muladd(qi, z1, gz)
            else; acc0 = p; gx = x1; gy = y1; gz = z1; end
        end
        if DUAL
            sync_threads()
            _, use_cpd, _, _, _ = _bcc_load_2cosets!(
                tile_a, tile_b, grid_d_raw, gd_ro, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, K1, K2, K3, k1k2, tid0, Val(CAP), Val(CPASYNC))
            use_cpd && _cp_async_wait_all!(); sync_threads()
            if has_d
                pd, xd, yd, zd = cos == Int32(0) ? _gather3d_smem(tile_a, base0, nx_t, nxy_t, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY)) :
                                                   _gather3d_smem(tile_b, base0, nx_t, nxy_t, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
                ENERGY && (acc0 = muladd(s6i, pd, acc0)); gx = muladd(s6i, xd, gx); gy = muladd(s6i, yd, gy); gz = muladd(s6i, zd, gz)
            end
        end
    else
        goff = cos * (k1k2 * K3)
        if has_q
            p, x1, y1, z1 = _bcc_gather_glob_coset(gq_ro, goff, b1, b2, b3, K1, K2, K3, k1k2, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
            if DUAL; ENERGY && (acc0 = muladd(qi, p, acc0)); gx = muladd(qi, x1, gx); gy = muladd(qi, y1, gy); gz = muladd(qi, z1, gz)
            else; acc0 = p; gx = x1; gy = y1; gz = z1; end
        end
        if DUAL && has_d
            pd, xd, yd, zd = _bcc_gather_glob_coset(gd_ro, goff, b1, b2, b3, K1, K2, K3, k1k2, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
            ENERGY && (acc0 = muladd(s6i, pd, acc0)); gx = muladd(s6i, xd, gx); gy = muladd(s6i, yd, gy); gz = muladd(s6i, zd, gz)
        end
    end
    gx += shfl_xor_sync(0xffffffff, gx, Int32(1)); gy += shfl_xor_sync(0xffffffff, gy, Int32(1))
    gz += shfl_xor_sync(0xffffffff, gz, Int32(1)); ENERGY && (acc0 += shfl_xor_sync(0xffffffff, acc0, Int32(1)))
    return T(0.5) * acc0, T(0.5) * gx, T(0.5) * gy, T(0.5) * gz
end

@inline function _bcc_write_paired_out!(fx, fy, fz, fc_out, fc_scale::Float32, Epot, perm, slot::Int32, i::Int32,
                                        qi::T, s6i::T, active::Bool, acc0::T, gx::T, gy::T, gz::T,
                                        K1::Int32, K2::Int32, K3::Int32, Lx::T, Ly::T, Lz::T,
                                        inv_Lx::T, inv_Ly::T, inv_Lz::T, bgq_v::Float64, bgd_v::Float64,
                                        f_scale, ::Val{ENERGY}, ::Val{SET}, ::Val{DUAL}) where {T,ENERGY,SET,DUAL}
    if DUAL
        if fc_out !== nothing
            active && _accum_fc_slot!(fc_out, slot, -_apply_fscale(gx, f_scale) * (T(K1) * inv_Lx),
                                      -_apply_fscale(gy, f_scale) * (T(K2) * inv_Ly), -_apply_fscale(gz, f_scale) * (T(K3) * inv_Lz), fc_scale)
            if ENERGY && Epot !== nothing && i != Int32(0)
                invV = 1.0 / (Float64(Lx) * Float64(Ly) * Float64(Lz))
                ev = T(0.5) * acc0 + T(bgq_v * invV) * qi + T(bgd_v * invV) * s6i
                @inbounds (SET ? (Epot[i] = ev) : (active && (Epot[i] += ev)))
            end
        elseif i != Int32(0)
            _write_dual_gather_out!(fx, fy, fz, Epot, i, qi, s6i, active, gx, gy, gz, acc0,
                                    K1, K2, K3, Lx, Ly, Lz, inv_Lx, inv_Ly, inv_Lz, bgq_v, bgd_v, f_scale, Val(ENERGY), Val(SET))
        end
    elseif fc_out !== nothing
        _write_single_fc_out!(fc_out, fc_scale, Epot, perm, slot, qi, active, acc0, gx, gy, gz, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz, bgq_v, f_scale, Val(ENERGY), Val(SET))
    else
        _write_single_gather_out!(fx, fy, fz, Epot, i, qi, acc0, gx, gy, gz, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz, bgq_v, f_scale, Val(ENERGY), Val(SET))
    end
    return nothing
end

function _bcc_gather_posq_smem_kernel!(fx, fy, fz, fc_out, fc_scale::Float32, Epot, posq, s6_slot, perm,
                                       nsup::CuDeviceVector{Int32}, grid_q, grid_d, box,
                                       K1::Int32, K2::Int32, K3::Int32, stencil::BccSI4Stencil{T},
                                       bgq_v::Float64, bgd_v::Float64, ::Val{CAP}, ::Val{ENERGY},
                                       ::Val{SET}, ::Val{CPASYNC}, ::Val{DUAL}, f_scale) where {T,CAP,ENERGY,SET,CPASYNC,DUAL}
    nsup = _const_ro(nsup); box = _const_ro(box); s6_slot !== nothing && (s6_slot = _const_ro(s6_slot)); perm !== nothing && (perm = _const_ro(perm))
    S_id = blockIdx().x; S_id > (@inbounds nsup[1]) && return
    @inbounds Lx_b, Ly_b, Lz_b = Definitions.box_lengths(box, Val(3))
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv(box, T, T)
    tid0 = threadIdx().x - Int32(1); atom = tid0 >> Int32(1); cos = tid0 & Int32(1); warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    slot = (S_id - Int32(1)) * Int32(64) + atom + Int32(1); xi, yi, zi, q_raw = _ldg_posq(posq, slot)
    wi = (!DUAL && s6_slot !== nothing) ? (@inbounds s6_slot[slot]) : q_raw
    s6i = DUAL ? (@inbounds s6_slot[slot]) : zero(T)
    i = (fc_out === nothing || ENERGY) && perm !== nothing ? (@inbounds perm[slot]) : Int32(0)
    ok = isfinite(xi) & (fc_out !== nothing || i != Int32(0)); hq = ok & (wi != zero(T)); hd = DUAL ? (ok & (s6i != zero(T))) : false
    acc0, gx, gy, gz = _bcc_gather_paired_body(xi, yi, zi, wi, s6i, hq, hd, grid_q, grid_d, inv_Lx_r, inv_Ly_r, inv_Lz_r,
                                               K1, K2, K3, stencil, tid0, cos, warp_id, lane, Val(CAP), Val(ENERGY), Val(CPASYNC), Val(DUAL))
    cos == Int32(0) && _bcc_write_paired_out!(fx, fy, fz, fc_out, fc_scale, Epot, perm, slot, i, wi, s6i, hq | hd,
                                              acc0, gx, gy, gz, K1, K2, K3, T(Lx_b), T(Ly_b), T(Lz_b),
                                              inv_Lx, inv_Ly, inv_Lz, bgq_v, bgd_v, f_scale, Val(ENERGY), Val(SET), Val(DUAL))
    return
end

function _bcc_gather_atom_smem_kernel!(fx, fy, fz, fc_out, fc_scale::Float32, Epot, rx, ry, rz, q, s6,
                                       perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                       grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32,
                                       stencil::BccSI4Stencil{T}, bgq_v::Float64, bgd_v::Float64,
                                       ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}, ::Val{CPASYNC}, ::Val{DUAL},
                                       f_scale) where {T,CAP,ENERGY,SET,CPASYNC,DUAL}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q)
    s6 !== nothing && (s6 = _const_ro(s6)); perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x; S_id > (@inbounds nsup[1]) && return
    @inbounds Lx_b, Ly_b, Lz_b = Definitions.box_lengths(box, Val(3))
    Tr = eltype(rx); inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv(box, Tr, T)
    tid0 = threadIdx().x - Int32(1); atom = tid0 >> Int32(1); cos = tid0 & Int32(1); warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    slot = (S_id - Int32(1)) * Int32(64) + atom + Int32(1); @inbounds i = perm[slot]
    xi = zero(Tr); yi = zero(Tr); zi = zero(Tr); qi = zero(T); s6i = zero(T)
    i != Int32(0) && (@inbounds (xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = T(q[i]); DUAL && (s6i = T(s6[i]))))
    hq = (i != Int32(0)) & (qi != zero(T)); hd = DUAL ? ((i != Int32(0)) & (s6i != zero(T))) : false
    acc0, gx, gy, gz = _bcc_gather_paired_body(xi, yi, zi, qi, s6i, hq, hd, grid_q, grid_d, inv_Lx_r, inv_Ly_r, inv_Lz_r,
                                               K1, K2, K3, stencil, tid0, cos, warp_id, lane, Val(CAP), Val(ENERGY), Val(CPASYNC), Val(DUAL))
    cos == Int32(0) && _bcc_write_paired_out!(fx, fy, fz, fc_out, fc_scale, Epot, perm, slot, i, qi, s6i, hq | hd,
                                              acc0, gx, gy, gz, K1, K2, K3, T(Lx_b), T(Ly_b), T(Lz_b),
                                              inv_Lx, inv_Ly, inv_Lz, bgq_v, bgd_v, f_scale, Val(ENERGY), Val(SET), Val(DUAL))
    return
end

function _bcc_gather_atoms_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, order::CuDeviceVector{Int32}, grid, box,
                                   K1::Int32, K2::Int32, K3::Int32, stencil::BccSI4Stencil{T}, bg_v::Float64,
                                   ::Val{ENERGY}, ::Val{SET}, f_scale) where {T,ENERGY,SET}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q); order = _const_ro(order); grid_ro = _const_ro(grid); box = _const_ro(box)
    t = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x; t > length(order) && return
    @inbounds (i = order[t]; qi = T(q[i]))
    Tr = eltype(rx); inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv(box, Tr, T)
    phi = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    if qi != zero(T)
        @inbounds (xi = rx[i]; yi = ry[i]; zi = rz[i]); k1k2 = K1 * K2; n3 = k1k2 * K3
        for cos in Int32(0):Int32(1)
            off = ifelse(cos == Int32(0), zero(T), T(0.5))
            b1, t1 = _bcc_cell_coord(xi, inv_Lx_r, K1, off, T); b2, t2 = _bcc_cell_coord(yi, inv_Ly_r, K2, off, T); b3, t3 = _bcc_cell_coord(zi, inv_Lz_r, K3, off, T)
            w1, dw1 = bcc_si4_stencil(stencil.c, t1); w2, dw2 = bcc_si4_stencil(stencil.c, t2); w3, dw3 = bcc_si4_stencil(stencil.c, t3)
            p, x1, y1, z1 = _bcc_gather_glob_coset(grid_ro, cos * n3, b1, b2, b3, K1, K2, K3, k1k2, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
            phi += p; gx += x1; gy += y1; gz += z1
        end
    end
    _write_single_gather_out!(fx, fy, fz, Epot, i, qi, T(0.5) * phi, T(0.5) * gx, T(0.5) * gy, T(0.5) * gz,
                              K1, K2, K3, inv_Lx, inv_Ly, inv_Lz, bg_v, f_scale, Val(ENERGY), Val(SET))
    return
end

# --- Launchers & Solver Delegates ---

@inline _bcc_tile_cap(::Type{Float32}) = Val(1024)
@inline _bcc_tile_cap(::Type{Float64}) = Val(768)
@inline _bcc_use_posq(::Type{T}, posq, s6_slot, perm, dual::Bool) where {T} =
    posq !== nothing && eltype(posq) === NTuple{4,T} &&
    ((!dual && (s6_slot === nothing || eltype(s6_slot) === T)) || (dual && s6_slot !== nothing && eltype(s6_slot) === T)) &&
    (perm === nothing ? length(posq) >= 64 : length(posq) >= length(perm))

function _launch_bcc_spread!(grid_q::CuArray{T,1}, rx, ry, rz, q, order, box, K1::Int32, K2::Int32, K3::Int32,
                             stencil::BccSI4Stencil{T}; grid_d=nothing, s6=nothing, perm=nothing, nsup=nothing,
                             posq=nothing, s6_slot=nothing, smem_mesh::Bool=true) where {T}
    dual = grid_d !== nothing; use_posq = _bcc_use_posq(T, posq, s6_slot, perm, dual)
    if smem_mesh && nsup !== nothing && (perm !== nothing || use_posq)
        nsmax = (perm !== nothing ? length(perm) : length(posq)) ÷ 64
        if nsmax > 0
            cap = _bcc_tile_cap(T); vd = dual ? Val(true) : Val(false)
            args = use_posq ? (grid_q, grid_d, posq, s6_slot, nsup, box, K1, K2, K3, stencil, cap, vd) :
                              (grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box, K1, K2, K3, stencil, cap, vd)
            k = use_posq ? (@cuda launch=false _bcc_spread_posq_smem_kernel!(args...)) :
                           (@cuda launch=false _bcc_spread_atom_smem_kernel!(args...))
            _configure_mesh_smem!(k); k(args...; threads=64, blocks=2 * nsmax); return nothing
        end
    end
    N = length(order); N == 0 && return nothing; thr = 128; blk = cld(2 * N, thr)
    @cuda threads=thr blocks=blk _bcc_spread_atoms_kernel!(grid_q, rx, ry, rz, q, order, box, K1, K2, K3, stencil)
    dual && (@cuda threads=thr blocks=blk _bcc_spread_atoms_kernel!(grid_d, rx, ry, rz, s6, order, box, K1, K2, K3, stencil))
    return nothing
end

function _launch_bcc_gather!(fx, fy, fz, Epot, rx, ry, rz, q, order, grid_q::CuArray{T,1}, box,
                             K1::Int32, K2::Int32, K3::Int32, stencil::BccSI4Stencil{T}, bgq_v::Float64,
                             ::Val{ENERGY}, ::Val{SET}; grid_d=nothing, s6=nothing, bgd_v::Float64=0.0,
                             perm=nothing, nsup=nothing, posq=nothing, s6_slot=nothing, f_scale=nothing,
                             launch::Bool=true, fc_out=nothing, fc_scale::Real=0.0, smem_mesh::Bool=true) where {T,ENERGY,SET}
    dual = grid_d !== nothing; use_posq = _bcc_use_posq(T, posq, s6_slot, perm, dual)
    cp_v = ((T === Float32) && iseven(Int(K1)) && _device_supports_cpasync()) ? Val(true) : Val(false)
    cap = _bcc_tile_cap(T); vd = dual ? Val(true) : Val(false)
    if (fc_out !== nothing || smem_mesh) && nsup !== nothing && (perm !== nothing || use_posq)
        nsmax = (perm !== nothing ? length(perm) : length(posq)) ÷ 64
        if nsmax > 0
            fcs = fc_out !== nothing ? _resolve_fc_scale(fc_out, fc_scale) : 0.0f0
            perm_u = (fc_out !== nothing && !ENERGY) ? nothing : perm
            args = use_posq ? (fx, fy, fz, fc_out, fcs, Epot, posq, s6_slot, perm_u, nsup, grid_q, grid_d, box, K1, K2, K3, stencil, bgq_v, bgd_v, cap, Val(ENERGY), Val(SET), cp_v, vd, f_scale) :
                              (fx, fy, fz, fc_out, fcs, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box, K1, K2, K3, stencil, bgq_v, bgd_v, cap, Val(ENERGY), Val(SET), cp_v, vd, f_scale)
            k = use_posq ? (@cuda launch=false _bcc_gather_posq_smem_kernel!(args...)) :
                           (@cuda launch=false _bcc_gather_atom_smem_kernel!(args...))
            _configure_mesh_smem!(k); launch && k(args...; threads=128, blocks=nsmax); return nothing
        end
    end
    N = length(order); N == 0 && return nothing; thr = 128; blk = cld(N, thr)
    k = @cuda launch=false _bcc_gather_atoms_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, order, grid_q, box, K1, K2, K3, stencil, bgq_v, Val(ENERGY), Val(SET), f_scale)
    launch && k(fx, fy, fz, Epot, rx, ry, rz, q, order, grid_q, box, K1, K2, K3, stencil, bgq_v, Val(ENERGY), Val(SET), f_scale; threads=thr, blocks=blk)
    if dual
        kd = @cuda launch=false _bcc_gather_atoms_kernel!(fx, fy, fz, Epot, rx, ry, rz, s6, order, grid_d, box, K1, K2, K3, stencil, bgd_v, Val(ENERGY), Val(false), f_scale)
        launch && kd(fx, fy, fz, Epot, rx, ry, rz, s6, order, grid_d, box, K1, K2, K3, stencil, bgd_v, Val(ENERGY), Val(false), f_scale; threads=thr, blocks=blk)
    end
    return nothing
end

"""
    bcc_dual_spread!(sq::ElectrostaticsSolver, sd::DispersionSolver, rx, ry, rz, q, s6, order; ...)

Co-gridded BCC two-coset spread for simultaneous Coulomb (`q`) and `1/r⁶` dispersion (`s6`).
"""
function bcc_dual_spread!(sq::ElectrostaticsSolver{T}, sd::DispersionSolver{T}, rx, ry, rz, q, s6, order;
                          geom=nothing, part::Symbol=:all, perm=nothing, nsup=nothing, posq=nothing, s6_slot=nothing) where {T}
    wsq = sq.ws::BccMeshWorkspace{T}; wsd = sd.ws::BccMeshWorkspace{T}
    wsq.mesh == wsd.mesh || throw(ArgumentError("bcc_dual_spread! requires matching BCC meshes."))
    part === :clear && (fill!(wsq.grid, zero(T)); fill!(wsd.grid, zero(T)); return nothing)
    part === :spread_only || (fill!(wsq.grid, zero(T)); fill!(wsd.grid, zero(T)))
    K1, K2, K3 = Int32.(wsq.mesh); Lb = geom === nothing ? T.(sq.box) : geom
    _launch_bcc_spread!(wsq.grid_flat, rx, ry, rz, q, order, Lb, K1, K2, K3, sq.stencil::BccSI4Stencil{T};
                        grid_d=wsd.grid_flat, s6, perm, nsup, posq, s6_slot, smem_mesh=sq.smem_mesh)
    return nothing
end

"""
    bcc_dual_gather!(sq::ElectrostaticsSolver, sd::DispersionSolver, rx, ry, rz, q, s6, fx, fy, fz, Epot, Vglobal, compute_energy, order; ...)

Co-gridded BCC paired-lane gather combining Coulomb and `1/r⁶` dispersion in one traversal.
"""
function bcc_dual_gather!(sq::ElectrostaticsSolver{T}, sd::DispersionSolver{T}, rx, ry, rz, q, s6,
                          fx, fy, fz, Epot, Vglobal, compute_energy::Bool, order; geom=nothing, set::Bool=false,
                          perm=nothing, nsup=nothing, posq=nothing, s6_slot=nothing, f_scale::Real=1,
                          launch::Bool=true, fc_out=nothing, fc_scale::Real=0.0) where {T}
    wsq = sq.ws::BccMeshWorkspace{T}; wsd = sd.ws::BccMeshWorkspace{T}
    wsq.mesh == wsd.mesh || throw(ArgumentError("bcc_dual_gather! requires matching BCC meshes."))
    K1, K2, K3 = Int32.(wsq.mesh); Lb = geom === nothing ? T.(sq.box) : geom
    bgq_v = (sq.dynamic_weights && compute_energy && sq.spec.net_charge === :background) ? 0.0 : _bg_v(sq)
    bgd_v = (sd.dynamic_weights && compute_energy) ? 0.0 : -(sd.zcoef * sd.s6total)
    _launch_bcc_gather!(fx, fy, fz, Epot, rx, ry, rz, q, order, wsq.grid_flat, Lb, K1, K2, K3, sq.stencil::BccSI4Stencil{T},
                        bgq_v, Val(compute_energy), Val(set); grid_d=wsd.grid_flat, s6, bgd_v, perm, nsup, posq, s6_slot,
                        f_scale=(f_scale == 1 ? nothing : T(f_scale)), launch, fc_out, fc_scale, smem_mesh=sq.smem_mesh)
    if compute_energy && launch && Vglobal !== nothing
        _store_global_virial!(Vglobal, sq, geom); _update_dispersion_global_virial!(Vglobal, sd, geom; add=true)
    end
    return nothing
end

# Solver-level BCC refresh / transform / gather delegates.
function _resolve_bcc_electrostatics_spec(spec::ElectrostaticsSpec, boxF::NTuple{3,Float64})
    spec.split isa BccCoulombSplit && return spec
    mesh = resolve_mesh(spec, boxF); w = spec.window isa BccSI4Window ? spec.window : BccSI4Window()
    sp = make_bcc_coulomb_split(boxF, spec.real_cutoff, mesh; window=w, alias_order=spec.alias_order)
    return ElectrostaticsSpec(spec.coulomb_prefactor, spec.relative_permittivity, spec.real_cutoff, sp, w, sp.mesh,
                              spec.mesh_spacing, :bcc, spec.alias_order, spec.net_charge, spec.boundary,
                              spec.real_space_modifier, spec.net_charge_tolerance, :bcc)
end

function _resolve_bcc_dispersion_spec(spec::DispersionSpec, boxF::NTuple{3,Float64})
    spec.split isa BccDispersionSplit && return spec
    mesh = resolve_mesh(spec, boxF); w = spec.window isa BccSI4Window ? spec.window : BccSI4Window()
    sp = make_bcc_dispersion_split(boxF, spec.real_cutoff, mesh; base_split=spec.split, window=w, alias_order=spec.alias_order)
    return DispersionSpec(spec.real_cutoff, sp, w, sp.mesh, spec.mesh_spacing, :bcc, spec.alias_order,
                          spec.real_space_modifier, spec.lb_switch_fraction, spec.lb_rank, :bcc)
end

function _refresh_bcc_electrostatics!(s::ElectrostaticsSolver{T}, boxF::NTuple{3,Float64}) where {T}
    ws = s.ws::BccMeshWorkspace{T}; sp = s.spec.split::BccCoulombSplit
    Gp, Gm, Vp, Vm, self_off = bcc_coulomb_influence(sp, boxF, Float64(s.C); virial=true)
    upload_bcc_influence!(ws, Gp, Gm, Vp, Vm); s.selfc = T(sp.far_at_zero - 2.0 * self_off)
    s.influence_cache = nothing; _refresh_background!(s); return s
end

function _refresh_bcc_dispersion!(s::DispersionSolver{T}, boxF::NTuple{3,Float64}) where {T}
    ws = s.ws::BccMeshWorkspace{T}; sp = s.spec.split::BccDispersionSplit
    Gp, Gm, Vp, Vm, _, _, sc = bcc_dispersion_influence(sp.base, ws.mesh, boxF, sp.window; alias_order=sp.alias_order, virial=true)
    upload_bcc_influence!(ws, Gp, Gm, Vp, Vm); s.selfc = T(sc); s.influence_cache = nothing
    _refresh_dispersion_zero_mode!(s); return s
end

function _bcc_single_transform!(s, rx, ry, rz, w, compute_energy::Bool, order;
                                geom=nothing, part::Symbol=:all, perm=nothing, nsup=nothing,
                                virial::Bool=compute_energy, posq=nothing, s6_slot=nothing)
    T = typeof(s.selfc); ws = s.ws::BccMeshWorkspace{T}; K1, K2, K3 = Int32.(ws.mesh); Lb = geom === nothing ? T.(s.box) : geom
    part === :clear && (fill!(ws.grid, zero(T)); return nothing)
    if part !== :fft && part !== :post_solve
        part === :spread_only || fill!(ws.grid, zero(T))
        _launch_bcc_spread!(ws.grid_flat, rx, ry, rz, w, order, Lb, K1, K2, K3, s.stencil::BccSI4Stencil{T}; perm, nsup, posq, s6_slot, smem_mesh=s.smem_mesh)
        (part === :spread || part === :spread_only) && return nothing
    end
    part === :pre_solve && return nothing
    bcc_fft_convolve!(ws, compute_energy; virial)
    return nothing
end

function _bcc_mesh_gather!(s::ElectrostaticsSolver{T}, rx, ry, rz, q, fx, fy, fz, Epot, Vglobal,
                           compute_energy::Bool, order; geom=nothing, set::Bool=false, perm=nothing, nsup=nothing,
                           posq=nothing, f_scale::Real=1, launch::Bool=true, fc_out=nothing, fc_scale::Real=0.0) where {T}
    ws = s.ws::BccMeshWorkspace{T}; K1, K2, K3 = Int32.(ws.mesh); Lb = geom === nothing ? T.(s.box) : geom
    use_dyn = s.dynamic_weights && compute_energy && s.spec.net_charge === :background
    _launch_bcc_gather!(fx, fy, fz, Epot, rx, ry, rz, q, order, ws.grid_flat, Lb, K1, K2, K3, s.stencil::BccSI4Stencil{T},
                        use_dyn ? 0.0 : _bg_v(s), Val(compute_energy), Val(set); perm, nsup, posq,
                        f_scale=(f_scale == 1 ? nothing : T(f_scale)), launch, fc_out, fc_scale, smem_mesh=s.smem_mesh)
    if use_dyn && launch && Epot !== nothing && q !== nothing && length(Epot) > 0
        bt, bb = _launch1d(length(Epot), 256); @cuda threads=bt blocks=bb _add_dyn_bg_epot_kernel!(Epot, q, s.bg_buf, Lb, -Float64(s.C) * s.bgcoef)
    end
    compute_energy && launch && Vglobal !== nothing && _store_global_virial!(Vglobal, s, geom)
    return nothing
end

function _bcc_dispersion_gather!(s::DispersionSolver{T}, rx, ry, rz, s6, fx, fy, fz, Epot, Vglobal,
                                 compute_energy::Bool, order; geom=nothing, set::Bool=false, add_virial::Bool=false,
                                 perm=nothing, nsup=nothing, posq=nothing, s6_slot=nothing, f_scale::Real=1,
                                 launch::Bool=true, fc_out=nothing, fc_scale::Real=0.0) where {T}
    ws = s.ws::BccMeshWorkspace{T}; K1, K2, K3 = Int32.(ws.mesh); Lb = geom === nothing ? T.(s.box) : geom
    use_dyn = s.dynamic_weights && compute_energy
    _launch_bcc_gather!(fx, fy, fz, Epot, rx, ry, rz, s6, order, ws.grid_flat, Lb, K1, K2, K3, s.stencil::BccSI4Stencil{T},
                        use_dyn ? 0.0 : -(s.zcoef * s.s6total), Val(compute_energy), Val(set); perm, nsup, posq, s6_slot,
                        f_scale=(f_scale == 1 ? nothing : T(f_scale)), launch, fc_out, fc_scale, smem_mesh=s.smem_mesh)
    if use_dyn && launch && Epot !== nothing && s6 !== nothing && length(Epot) > 0
        bt, bb = _launch1d(length(Epot), 256); @cuda threads=bt blocks=bb _add_dyn_bg_epot_kernel!(Epot, s6, s.bg_buf, Lb, -s.zcoef)
    end
    compute_energy && launch && Vglobal !== nothing && _update_dispersion_global_virial!(Vglobal, s, geom; add=add_virial)
    return nothing
end
