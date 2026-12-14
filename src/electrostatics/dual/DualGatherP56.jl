# ==============================================================================
#   Single-Tile Sequential SMEM Dual-Mesh Gather with `has_d` Atom Compaction
# ==============================================================================
# Covers P ∈ {4, 5, 6} (64 threads/block = 2 warps, tpa1):
#   - Uses ONE shared tile `tile[CAP]` sequentially (Pass 1: load `grid_q` ->
#     gather `q`, sync, Pass 2: load `grid_d` -> gather `s6` on compacted heavy
#     atoms only), halving SMEM footprint and unlocking 100% SMEM hit for P=5,6.
#   - Eliminates wasted `tile_d` loads on zero-`s6` hydrogens (~67% of atoms in
#     water/biomolecules): when `1 <= nd <= 32`, Pass 2 assigns 2 threads per
#     heavy atom (`tpa2`, disjoint z-plane halves reduced via `shfl_xor_sync`).
#   - Drops redundant `(Lx, Ly, Lz)` live registers (`invV = inv_Lx*inv_Ly*inv_Lz`).

@inline function _write_dual_gather_inv_out!(fx, fy, fz, Epot, i::Int32, qi::T, s6i::T, active::Bool,
                                             fx_acc::T, fy_acc::T, fz_acc::T, em_acc::T,
                                             K1::Int32, K2::Int32, K3::Int32,
                                             inv_Lx::T, inv_Ly::T, inv_Lz::T,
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
            invV = Float64(inv_Lx) * Float64(inv_Ly) * Float64(inv_Lz)
            em = T(0.5) * em_acc + T(bgq_v * invV) * qi + T(bgd_v * invV) * s6i
            Epot[i] = SET ? em : (Epot[i] + em)
        end
    end
    return nothing
end

@inline function _write_dual_fc_out!(fc_out, fc_scale::Float32, Epot, perm, slot::Int32,
                                     qi::T, s6i::T, active::Bool,
                                     fx_acc::T, fy_acc::T, fz_acc::T, em_acc::T,
                                     K1::Int32, K2::Int32, K3::Int32,
                                     inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                     bgq_v::Float64, bgd_v::Float64, f_scale,
                                     ::Val{ENERGY}, ::Val{SET}, box=nothing) where {T,ENERGY,SET}
    if active
        cx, cy, cz = _mesh_grad_to_cart(_apply_fscale(fx_acc, f_scale), _apply_fscale(fy_acc, f_scale),
                                        _apply_fscale(fz_acc, f_scale), K1, K2, K3, box, inv_Lx, inv_Ly, inv_Lz)
        _accum_fc_slot!(fc_out, slot, -cx, -cy, -cz, fc_scale)
    end
    if ENERGY && Epot !== nothing && perm !== nothing
        @inbounds i = perm[slot]
        if i != Int32(0) && (SET || active)
            invV = Float64(inv_Lx) * Float64(inv_Ly) * Float64(inv_Lz)
            em = active ? (T(0.5) * em_acc + T(bgq_v * invV) * qi + T(bgd_v * invV) * s6i) : zero(T)
            @inbounds (SET ? (Epot[i] = em) : (Epot[i] += em))
        end
    end
    return nothing
end

# Unified P ∈ {4, 5, 6} single-tile sequential SMEM dual-mesh gather body (64 threads/block)
# with dynamic SMEM, `cp.async.8B` preload + bank-conflict stride padding, and `TriclinicBox3`.
@inline function _gather_dual_seq_body(xi::Tr, yi::Tr, zi::Tr, qi::T, s6i::T,
                                       has_q::Bool, has_d::Bool, grid_q, grid_d, box,
                                       inv_Lx_r::Tr, inv_Ly_r::Tr, inv_Lz_r::Tr,
                                       inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                       K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                       S_id::Int32, tid0::Int32, warp_id::Int32, lane::Int32,
                                       bc, ::Val{P}, cap, ::Val{ENERGY}) where {Tr,T,S,P,ENERGY}
    cp_v = _grid_cpasync_val(grid_q)
    gq_raw = _unwrap_grid_raw(grid_q); gq_ro = _const_ro(gq_raw)
    gd_raw = _unwrap_grid_raw(grid_d); gd_ro = _const_ro(gd_raw)
    tile = _gather_smem_tile_alloc(T, cap, cp_v)
    cap_i32 = _cap_i32(cap)
    d_orig = CuStaticSharedArray(Int32, 64)
    d_base = CuStaticSharedArray(Int32, 64)
    d_s6 = CuStaticSharedArray(T, 64)
    d_t1 = CuStaticSharedArray(T, 64)
    d_t2 = CuStaticSharedArray(T, 64)
    d_t3 = CuStaticSharedArray(T, 64)
    s_dfx = CuStaticSharedArray(T, 64)
    s_dfy = CuStaticSharedArray(T, 64)
    s_dfz = CuStaticSharedArray(T, 64)
    s_dem = ENERGY ? CuStaticSharedArray(T, 64) : nothing

    active = has_q | has_d
    b1, t1, b2, t2, b3, t3 = active ? _mesh_xyz_cells(stencil, xi, yi, zi, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T) :
                                      (Int32(0), zero(T), Int32(0), zero(T), Int32(0), zero(T))

    ref1, ref2, ref3 = _smem_ref_or_pick_box(bc, b1, b2, b3, active, box, inv_Lx, inv_Ly, inv_Lz,
                                             K1, K2, K3, stencil, S_id, lane, warp_id, Val(2))
    ref1 < Int32(0) && return zero(T), zero(T), zero(T), zero(T)

    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, block_has_q, block_has_d, nd, d_idx, _, _ =
        _smem_dual_tpa1_bbox(b1, b2, b3, ref1, ref2, ref3, has_q, has_d, K1, K2, K3,
                             Int32(P), lane, warp_id, 0.0f0, 0.0f0, Val(0))
    !(block_has_q | block_has_d) && return zero(T), zero(T), zero(T), zero(T)

    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(cap_i32))
    k1k2 = K1 * K2
    fx_acc = zero(T); fy_acc = zero(T); fz_acc = zero(T); em_acc = zero(T)

    if use_smem
        compact_d = block_has_d & (nd <= Int32(32))

        if block_has_q
            _, use_cp_q, x_sh_q, nx_tq, nxy_tq = _smem_preload_gather_tile!(
                tile, gq_raw, gq_ro, ref1, ref2, ref3, dmin1, dmin2, dmin3,
                nx, ny, nz, nvox64, K1, K2, K3, k1k2, tid0, Val(GATHER_SMEM_THREADS), cap, cp_v)
            base_q = (d1 - dmin1 + x_sh_q) + nx_tq * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
            w1, dw1 = _stencil_tpa1(stencil, t1)
            w2, dw2 = _stencil_tpa1(stencil, t2)
            w3, dw3 = _stencil_tpa1(stencil, t3)
            if compact_d & has_d
                @inbounds begin
                    d_orig[d_idx] = tid0 + Int32(1)
                    d_base[d_idx] = base_q; d_s6[d_idx] = s6i
                    d_t1[d_idx] = t1; d_t2[d_idx] = t2; d_t3[d_idx] = t3
                end
            end
            use_cp_q && _cp_async_wait_all!()
            sync_threads()
            if has_q
                em_q, gx_q, gy_q, gz_q = _gather3d_smem(tile, base_q, nx_tq, nxy_tq, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
                ENERGY && (em_acc = qi * em_q)
                fx_acc = qi * gx_q; fy_acc = qi * gy_q; fz_acc = qi * gz_q
            end
        end

        if block_has_d
            block_has_q && sync_threads()
            _, use_cp_d, x_sh_d, nx_td, nxy_td = _smem_preload_gather_tile!(
                tile, gd_raw, gd_ro, ref1, ref2, ref3, dmin1, dmin2, dmin3,
                nx, ny, nz, nvox64, K1, K2, K3, k1k2, tid0, Val(GATHER_SMEM_THREADS), cap, cp_v)
            base_d = (d1 - dmin1 + x_sh_d) + nx_td * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
            if !block_has_q && (compact_d & has_d)
                @inbounds begin
                    d_orig[d_idx] = tid0 + Int32(1)
                    d_base[d_idx] = base_d; d_s6[d_idx] = s6i
                    d_t1[d_idx] = t1; d_t2[d_idx] = t2; d_t3[d_idx] = t3
                end
            end
            use_cp_d && _cp_async_wait_all!()
            sync_threads()
            if compact_d
                k = (tid0 >> Int32(1)) + Int32(1)
                sub = tid0 & Int32(1)
                in_d = k <= nd
                em_d = zero(T); gx_d = zero(T); gy_d = zero(T); gz_d = zero(T)
                orig = Int32(1); ds6 = zero(T)
                if in_d
                    @inbounds begin
                        orig = d_orig[k]; db = d_base[k]; ds6 = d_s6[k]
                        dt1 = d_t1[k]; dt2 = d_t2[k]; dt3 = d_t3[k]
                    end
                    dw1_w, dw1_d = _stencil_tpa1(stencil, dt1)
                    dw2_w, dw2_d = _stencil_tpa1(stencil, dt2)
                    dw3_w, dw3_d = _stencil_tpa1(stencil, dt3)
                    em_d, gx_d, gy_d, gz_d = _gather3d_smem_half(
                        tile, db, nx_td, nxy_td, dw1_w, dw1_d, dw2_w, dw2_d, dw3_w, dw3_d, sub, Val(ENERGY))
                end
                gx_d += shfl_xor_sync(0xffffffff, gx_d, Int32(1))
                gy_d += shfl_xor_sync(0xffffffff, gy_d, Int32(1))
                gz_d += shfl_xor_sync(0xffffffff, gz_d, Int32(1))
                ENERGY && (em_d += shfl_xor_sync(0xffffffff, em_d, Int32(1)))
                if in_d & (sub == Int32(0))
                    @inbounds begin
                        s_dfx[orig] = ds6 * gx_d; s_dfy[orig] = ds6 * gy_d; s_dfz[orig] = ds6 * gz_d
                        ENERGY && (s_dem[orig] = ds6 * em_d)
                    end
                end
                sync_threads()
                if has_d
                    @inbounds begin
                        fx_acc += s_dfx[tid0 + Int32(1)]; fy_acc += s_dfy[tid0 + Int32(1)]; fz_acc += s_dfz[tid0 + Int32(1)]
                        ENERGY && (em_acc += s_dem[tid0 + Int32(1)])
                    end
                end
            elseif has_d
                dw1_w, dw1_d = _stencil_tpa1(stencil, t1)
                dw2_w, dw2_d = _stencil_tpa1(stencil, t2)
                dw3_w, dw3_d = _stencil_tpa1(stencil, t3)
                em_d, gx_d, gy_d, gz_d = _gather3d_smem(
                    tile, base_d, nx_td, nxy_td, dw1_w, dw1_d, dw2_w, dw2_d, dw3_w, dw3_d, Val(ENERGY))
                fx_acc = muladd(s6i, gx_d, fx_acc); fy_acc = muladd(s6i, gy_d, fy_acc); fz_acc = muladd(s6i, gz_d, fz_acc)
                ENERGY && (em_acc = muladd(s6i, em_d, em_acc))
            end
        end
    elseif active
        w1, dw1 = _stencil_tpa1(stencil, t1)
        w2, dw2 = _stencil_tpa1(stencil, t2)
        w3, dw3 = _stencil_tpa1(stencil, t3)
        if has_q
            em_q, gx_q, gy_q, gz_q = _gather3d_glob(gq_ro, b1, b2, b3, K1, K2, K3, k1k2, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
            fx_acc = qi * gx_q; fy_acc = qi * gy_q; fz_acc = qi * gz_q
            ENERGY && (em_acc = qi * em_q)
        end
        if has_d
            em_d, gx_d, gy_d, gz_d = _gather3d_glob(gd_ro, b1, b2, b3, K1, K2, K3, k1k2, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
            fx_acc = muladd(s6i, gx_d, fx_acc); fy_acc = muladd(s6i, gy_d, fy_acc); fz_acc = muladd(s6i, gz_d, fz_acc)
            ENERGY && (em_acc = muladd(s6i, em_d, em_acc))
        end
    end
    return em_acc, fx_acc, fy_acc, fz_acc
end

@inline function _gather_dual_seq_atom_entry!(fx, fy, fz, fc_out, fc_scale::Float32, Epot,
                                              rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box,
                                              K1::Int32, K2::Int32, K3::Int32, stencil, bgq_v::Float64, bgd_v::Float64,
                                              ::Val{P}, cap, ::Val{ENERGY}, ::Val{SET}, f_scale) where {P,ENERGY,SET}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    q = _const_ro(q); s6 = _const_ro(s6); perm = _const_ro(perm); nsup = _const_ro(nsup)
    grid_q = _const_ro(grid_q); grid_d = _const_ro(grid_d); box = _const_ro(box)
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return nothing
    T = eltype(grid_q); Tr = eltype(rx)
    tid0 = threadIdx().x - Int32(1); warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, Tr, T, lane)
    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    @inbounds i = perm[slot]
    xi = zero(Tr); yi = zero(Tr); zi = zero(Tr); qi = zero(T); s6i = zero(T)
    if i != Int32(0)
        @inbounds (xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = T(q[i]); s6i = T(s6[i]))
    end
    has_q = (i != Int32(0)) & (qi != zero(T)); has_d = (i != Int32(0)) & (s6i != zero(T))
    em_acc, fx_acc, fy_acc, fz_acc = _gather_dual_seq_body(
        xi, yi, zi, qi, s6i, has_q, has_d, grid_q, grid_d, box, inv_Lx_r, inv_Ly_r, inv_Lz_r,
        inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil, S_id, tid0, warp_id, lane, nothing, Val(P), cap, Val(ENERGY))
    if fc_out !== nothing
        _write_dual_fc_out!(fc_out, fc_scale, Epot, perm, slot, qi, s6i, has_q | has_d,
                            fx_acc, fy_acc, fz_acc, em_acc, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz,
                            bgq_v, bgd_v, f_scale, Val(ENERGY), Val(SET), box)
    elseif i != Int32(0)
        _write_dual_gather_inv_out!(fx, fy, fz, Epot, i, qi, s6i, has_q | has_d,
                                    fx_acc, fy_acc, fz_acc, em_acc, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz,
                                    bgq_v, bgd_v, f_scale, Val(ENERGY), Val(SET), box)
    end
    return nothing
end

@inline function _gather_dual_seq_posq_entry!(fx, fy, fz, fc_out, fc_scale::Float32, Epot,
                                              posq, s6_slot, perm, nsup, grid_q, grid_d, box,
                                              K1::Int32, K2::Int32, K3::Int32, stencil, bgq_v::Float64, bgd_v::Float64, bc,
                                              ::Val{P}, cap, ::Val{ENERGY}, ::Val{SET}, f_scale) where {P,ENERGY,SET}
    s6_slot = _const_ro(s6_slot); nsup = _const_ro(nsup)
    grid_q = _const_ro(grid_q); grid_d = _const_ro(grid_d); box = _const_ro(box)
    perm !== nothing && (perm = _const_ro(perm))
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return nothing
    tid0 = threadIdx().x - Int32(1); warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    xi, yi, zi, qi = _ldg_posq(posq, slot)
    @inbounds s6i = s6_slot[slot]
    T = typeof(xi)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, T, T, lane)
    if fc_out !== nothing
        live = isfinite(xi)
        has_q = live & (qi != zero(T)); has_d = live & (s6i != zero(T))
        em_acc, fx_acc, fy_acc, fz_acc = _gather_dual_seq_body(
            xi, yi, zi, qi, s6i, has_q, has_d, grid_q, grid_d, box, inv_Lx_r, inv_Ly_r, inv_Lz_r,
            inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil, S_id, tid0, warp_id, lane, bc, Val(P), cap, Val(ENERGY))
        _write_dual_fc_out!(fc_out, fc_scale, Epot, perm, slot, qi, s6i, has_q | has_d,
                            fx_acc, fy_acc, fz_acc, em_acc, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz,
                            bgq_v, bgd_v, f_scale, Val(ENERGY), Val(SET), box)
    else
        @inbounds i = perm[slot]
        live = (i != Int32(0)) & isfinite(xi)
        has_q = live & (qi != zero(T)); has_d = live & (s6i != zero(T))
        em_acc, fx_acc, fy_acc, fz_acc = _gather_dual_seq_body(
            xi, yi, zi, qi, s6i, has_q, has_d, grid_q, grid_d, box, inv_Lx_r, inv_Ly_r, inv_Lz_r,
            inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil, S_id, tid0, warp_id, lane, bc, Val(P), cap, Val(ENERGY))
        i != Int32(0) && _write_dual_gather_inv_out!(
            fx, fy, fz, Epot, i, qi, s6i, has_q | has_d, fx_acc, fy_acc, fz_acc, em_acc,
            K1, K2, K3, inv_Lx, inv_Ly, inv_Lz, bgq_v, bgd_v, f_scale, Val(ENERGY), Val(SET), box)
    end
    return nothing
end

@inline function _gather_dual_seq_ad_lines_smem_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6,
                                                        perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                                        grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32,
                                                        stencil::S, bgq_v::Float64, bgd_v::Float64,
                                                        ::Val{P}, cap, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,P,ENERGY,SET}
    _gather_dual_seq_atom_entry!(fx, fy, fz, nothing, 0.0f0, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box,
                                 K1, K2, K3, stencil, bgq_v, bgd_v, Val(P), cap, Val(ENERGY), Val(SET), f_scale); return
end
function _gather_dual_seq_ad_lines_smem_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32}, grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32, stencil::S, bgq_v::Float64, bgd_v::Float64, ::Val{P}, cap, ::Val{ENERGY}, ::Val{SET}) where {S,P,ENERGY,SET}
    _gather_dual_seq_ad_lines_smem_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box, K1, K2, K3, stencil, bgq_v, bgd_v, Val(P), cap, Val(ENERGY), Val(SET), nothing); return
end

@inline function _gather_dual_seq_posq_ad_lines_smem_kernel!(fx, fy, fz, Epot, posq, s6_slot,
                                                             perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                                             grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32,
                                                             stencil::S, bgq_v::Float64, bgd_v::Float64, bc,
                                                             ::Val{P}, cap, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,P,ENERGY,SET}
    _gather_dual_seq_posq_entry!(fx, fy, fz, nothing, 0.0f0, Epot, posq, s6_slot, perm, nsup, grid_q, grid_d, box,
                                 K1, K2, K3, stencil, bgq_v, bgd_v, bc, Val(P), cap, Val(ENERGY), Val(SET), f_scale); return
end
function _gather_dual_seq_posq_ad_lines_smem_kernel!(fx, fy, fz, Epot, posq, s6_slot, perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32}, grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32, stencil::S, bgq_v::Float64, bgd_v::Float64, bc, ::Val{P}, cap, ::Val{ENERGY}, ::Val{SET}) where {S,P,ENERGY,SET}
    _gather_dual_seq_posq_ad_lines_smem_kernel!(fx, fy, fz, Epot, posq, s6_slot, perm, nsup, grid_q, grid_d, box, K1, K2, K3, stencil, bgq_v, bgd_v, bc, Val(P), cap, Val(ENERGY), Val(SET), nothing); return
end

function _gather_dual_seq_fc_kernel!(fc_out, fc_scale::Float32, Epot, rx, ry, rz, q, s6,
                                     perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                     grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32,
                                     stencil::S, bgq_v::Float64, bgd_v::Float64,
                                     ::Val{P}, cap, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,P,ENERGY,SET}
    _gather_dual_seq_atom_entry!(nothing, nothing, nothing, fc_out, fc_scale, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box,
                                 K1, K2, K3, stencil, bgq_v, bgd_v, Val(P), cap, Val(ENERGY), Val(SET), f_scale); return
end

function _gather_dual_seq_posq_fc_kernel!(fc_out, fc_scale::Float32, Epot, posq, s6_slot, perm,
                                          nsup::CuDeviceVector{Int32}, grid_q, grid_d, box,
                                          K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                          bgq_v::Float64, bgd_v::Float64, bc,
                                          ::Val{P}, cap, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,P,ENERGY,SET}
    _gather_dual_seq_posq_entry!(nothing, nothing, nothing, fc_out, fc_scale, Epot, posq, s6_slot, perm, nsup, grid_q, grid_d, box,
                                 K1, K2, K3, stencil, bgq_v, bgd_v, bc, Val(P), cap, Val(ENERGY), Val(SET), f_scale); return
end

function _launch_gather_dual_seq_cap!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup,
                                      grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32,
                                      stencil, bgq_v::Float64, bgd_v::Float64, nsmax::Int,
                                      ::Val{P}, cap::Integer, ::Val{ENERGY}, ::Val{SET};
                                      posq=nothing, s6_slot=nothing, bc=nothing,
                                      f_scale=nothing, launch::Bool=true,
                                      fc_out=nothing, fc_scale::Real=0.0) where {P,ENERGY,SET}
    T = eltype(grid_q); cap_i32 = Int32(cap); shmem = _mesh_tile_shmem_bytes(T, cap_i32, 1)
    bc_use = (bc !== nothing && length(bc[1]) >= nsmax) ? (bc[1], bc[2], bc[3]) : nothing
    grid_q = _maybe_cpasync_grid(grid_q, K1); grid_d = _maybe_cpasync_grid(grid_d, K1)
    if fc_out !== nothing
        fcs = _resolve_fc_scale(fc_out, fc_scale)
        perm_e = ENERGY ? perm : nothing
        if posq !== nothing && s6_slot !== nothing
            box_d = _prep_mesh_box(box, T, T)
            k = @cuda launch=false _gather_dual_seq_posq_fc_kernel!(fc_out, fcs, Epot, posq, s6_slot, perm_e, nsup, grid_q, grid_d, box_d, K1, K2, K3, stencil, bgq_v, bgd_v, bc_use, Val(P), cap_i32, Val(ENERGY), Val(SET), f_scale)
            _configure_mesh_smem!(k, shmem)
            launch && k(fc_out, fcs, Epot, posq, s6_slot, perm_e, nsup, grid_q, grid_d, box_d, K1, K2, K3, stencil, bgq_v, bgd_v, bc_use, Val(P), cap_i32, Val(ENERGY), Val(SET), f_scale; threads=GATHER_SMEM_THREADS, blocks=nsmax, shmem)
        else
            box_d = _prep_mesh_box(box, eltype(rx), T)
            k = @cuda launch=false _gather_dual_seq_fc_kernel!(fc_out, fcs, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box_d, K1, K2, K3, stencil, bgq_v, bgd_v, Val(P), cap_i32, Val(ENERGY), Val(SET), f_scale)
            _configure_mesh_smem!(k, shmem)
            launch && k(fc_out, fcs, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box_d, K1, K2, K3, stencil, bgq_v, bgd_v, Val(P), cap_i32, Val(ENERGY), Val(SET), f_scale; threads=GATHER_SMEM_THREADS, blocks=nsmax, shmem)
        end
        return nothing
    end
    fs_tail = f_scale === nothing ? () : (f_scale,)
    if posq !== nothing && s6_slot !== nothing
        box_d = _prep_mesh_box(box, T, T)
        k = @cuda launch=false _gather_dual_seq_posq_ad_lines_smem_kernel!(
            fx, fy, fz, Epot, posq, s6_slot, perm, nsup, grid_q, grid_d, box_d,
            K1, K2, K3, stencil, bgq_v, bgd_v, bc_use, Val(P), cap_i32, Val(ENERGY), Val(SET), fs_tail...)
        _configure_mesh_smem!(k, shmem)
        launch && k(fx, fy, fz, Epot, posq, s6_slot, perm, nsup, grid_q, grid_d, box_d,
                    K1, K2, K3, stencil, bgq_v, bgd_v, bc_use, Val(P), cap_i32, Val(ENERGY), Val(SET), fs_tail...;
                    threads=GATHER_SMEM_THREADS, blocks=nsmax, shmem)
    else
        box_d = _prep_mesh_box(box, eltype(rx), T)
        k = @cuda launch=false _gather_dual_seq_ad_lines_smem_kernel!(
            fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box_d,
            K1, K2, K3, stencil, bgq_v, bgd_v, Val(P), cap_i32, Val(ENERGY), Val(SET), fs_tail...)
        _configure_mesh_smem!(k, shmem)
        launch && k(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box_d,
                    K1, K2, K3, stencil, bgq_v, bgd_v, Val(P), cap_i32, Val(ENERGY), Val(SET), fs_tail...;
                    threads=GATHER_SMEM_THREADS, blocks=nsmax, shmem)
    end
    return nothing
end
_launch_gather_dual_seq_cap!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup,
                             grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32,
                             stencil, bgq_v::Float64, bgd_v::Float64, nsmax::Int,
                             ::Val{P}, ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}; kwargs...) where {P,CAP,ENERGY,SET} =
    _launch_gather_dual_seq_cap!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box,
                                 K1, K2, K3, stencil, bgq_v, bgd_v, nsmax, Val(P), CAP, Val(ENERGY), Val(SET); kwargs...)

function _launch_gather_dual_seq_dispatch!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup,
                                           grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32,
                                           stencil, bgq_v::Float64, bgd_v::Float64, nsmax::Int,
                                           ::Val{P}, ::Val{ENERGY}, ::Val{SET};
                                           posq=nothing, s6_slot=nothing, bc=nothing, nvox_act=nothing,
                                           f_scale=nothing, launch::Bool=true,
                                           fc_out=nothing, fc_scale::Real=0.0) where {P,ENERGY,SET}
    T = eltype(grid_q)
    N = rx !== nothing ? length(rx) : (perm !== nothing ? length(perm) : length(posq))
    cap = _mesh_dyn_cap(P, T, N, K1, K2, K3, nvox_act)
    return _launch_gather_dual_seq_cap!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box,
                                        K1, K2, K3, stencil, bgq_v, bgd_v, nsmax, Val(P), cap, Val(ENERGY), Val(SET);
                                        posq, s6_slot, bc, f_scale, launch, fc_out, fc_scale)
end

function _launch_gather_dual_seq!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup,
                                  grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32,
                                  stencil, bgq_v::Float64, bgd_v::Float64, nsmax::Int,
                                  ::Val{P}, ::Val{ENERGY}, ::Val{SET};
                                  posq=nothing, s6_slot=nothing, bc=nothing,
                                  f_scale=nothing, launch::Bool=true,
                                  fc_out=nothing, fc_scale::Real=0.0) where {P,ENERGY,SET}
    return _launch_gather_dual_seq_dispatch!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup,
                                             grid_q, grid_d, box, K1, K2, K3, stencil, bgq_v, bgd_v, nsmax,
                                             Val(P), Val(ENERGY), Val(SET); posq, s6_slot, bc, f_scale, launch, fc_out, fc_scale)
end

# ==============================================================================
#   Slot-Ordered `mesh_gather_slot!`, `reciprocal_forces!`, & Mixed `r::AbstractMatrix`
# ==============================================================================

"""
    mesh_gather_slot!(solver, posq, nsup, fc_out; fc_scale=0.0, ...)
    mesh_gather_slot!(solver, rx, ry, rz, w, fx, fy, fz, Epot, Vglobal, compute_energy, order;
                      fc_out=nothing, fc_scale=0.0, ...)

Slot-ordered reciprocal mesh gather supporting direct accumulation into `ClusterPairs`'s
SoA `(nslot, 3)` `fc_out` (`Fixed64ForceMatrix` or `CuMatrix{Int64}`/`CuMatrix{T}`).
When `fc_out !== nothing` with `posq` and `!compute_energy`, skips both `perm[slot]` loads
and `run.f` writes. When `fc_out === nothing`, falls back cleanly to standard `mesh_gather!`.
"""
function mesh_gather_slot!(s::ElectrostaticsSolver{T}, posq, nsup, fc_out;
                           fc_scale::Real=0.0, perm=nothing, Epot=nothing, Vglobal=nothing,
                           compute_energy::Bool=false, geom=nothing, set::Bool=false,
                           bc=nothing, sbh=nothing, f_scale::Real=1, launch::Bool=true) where {T}
    return mesh_gather!(s, nothing, nothing, nothing, nothing, nothing, nothing, nothing,
                        Epot, Vglobal, compute_energy, s.identity_order;
                        geom, set, perm, nsup, posq, bc, sbh, f_scale, launch, fc_out, fc_scale)
end

function mesh_gather_slot!(s::ElectrostaticsSolver{T}, rx::AbstractVector, ry::AbstractVector, rz::AbstractVector, q,
                           fx, fy, fz, Epot, Vglobal, compute_energy::Bool, order;
                           geom=nothing, set::Bool=false, perm=nothing, nsup=nothing,
                           posq=nothing, s6_slot=nothing, bc=nothing, sbh=nothing,
                           f_scale::Real=1, launch::Bool=true,
                           fc_out=nothing, fc_scale::Real=0.0) where {T}
    return mesh_gather!(s, rx, ry, rz, q, fx, fy, fz, Epot, Vglobal, compute_energy, order;
                        geom, set, perm, nsup, posq, s6_slot, bc, sbh, f_scale, launch, fc_out, fc_scale)
end

function mesh_gather_slot!(s::DispersionSolver{T}, posq, nsup, fc_out;
                           s6_slot, fc_scale::Real=0.0, perm=nothing, Epot=nothing, Vglobal=nothing,
                           compute_energy::Bool=false, geom=nothing, set::Bool=false,
                           add_virial::Bool=false, bc=nothing, sbh=nothing,
                           f_scale::Real=1, launch::Bool=true) where {T}
    return mesh_gather_slot!(s, nothing, nothing, nothing, nothing, nothing, nothing, nothing,
                             Epot, Vglobal, compute_energy, s.identity_order;
                             geom, set, add_virial, perm, nsup, posq, s6_slot, bc, sbh, f_scale, launch, fc_out, fc_scale)
end

function mesh_gather_slot!(s::DispersionSolver{T}, rx, ry, rz, s6, fx, fy, fz, Epot, Vglobal,
                           compute_energy::Bool, order; geom=nothing, set::Bool=false, add_virial::Bool=false,
                           perm=nothing, nsup=nothing, posq=nothing, s6_slot=nothing, bc=nothing, sbh=nothing,
                           f_scale::Real=1, launch::Bool=true,
                           fc_out=nothing, fc_scale::Real=0.0) where {T}
    if s.ws isa BccMeshWorkspace || s.stencil isa AbstractMidtownCubeSStencil
        return mesh_gather!(s, rx, ry, rz, s6, fx, fy, fz, Epot, Vglobal, compute_energy, order;
                            geom, set, add_virial, perm, nsup, posq, s6_slot, bc, f_scale, launch, fc_out, fc_scale)
    end
    if fc_out === nothing
        rx_a, ry_a, rz_a = rx === nothing ? (rx, ry, rz) : _adapt_line_coords(T, rx, ry, rz, geom === nothing ? T.(s.box) : geom)
        return mesh_gather!(s, rx_a, ry_a, rz_a, s6, fx, fy, fz, Epot, Vglobal, compute_energy, order;
                            geom=geom === nothing ? nothing : _adapt_line_box(T, geom),
                            set, add_virial, perm, nsup, posq, s6_slot, bc, f_scale, launch)
    end
    fs = f_scale == 1 ? nothing : T(f_scale)
    ws = s.ws
    K1, K2, K3 = Int32.(ws.mesh)
    Lb = geom === nothing ? T.(s.box) : geom
    use_dyn_bg = s.dynamic_weights && compute_energy
    bg_v = use_dyn_bg ? 0.0 : -(s.zcoef * s.s6total)
    P = _stencil_order(s.stencil)
    bc3, sbh3 = _unpack_bc_sbh(bc, sbh)
    nref = perm !== nothing ? length(perm) : (posq !== nothing ? length(posq) : 0)
    use_posq = posq !== nothing && s6_slot !== nothing && eltype(posq) === NTuple{4,T} && eltype(s6_slot) === T &&
               nref >= 64 && length(posq) >= nref && length(s6_slot) >= nref
    (nsup !== nothing && (perm !== nothing || use_posq) && P <= 8) ||
        throw(ArgumentError("Direct fc_out DispersionSolver gather requires slot data (nsup and perm/posq, P <= 8)."))
    nsmax = nref ÷ 64
    N = rx !== nothing ? length(rx) : nref
    nvox_act = _resolve_actual_nvox(sbh3, bc3, nsup, N, s.box, K1, K2, K3, P;
                                    allow_bc_fallback=!_smem_mesh_dense(N, K1, K2, K3, P, _gather_tile_cap_int(T, P)))
    if nsmax > 0
        _launch_gather_supercluster!(fx, fy, fz, Epot, rx, ry, rz, s6, perm, nsup, ws.grid_flat,
            Lb, K1, K2, K3, s.stencil, bg_v, nsmax, Val(compute_energy), Val(set);
            posq=use_posq ? posq : nothing, s6_slot=use_posq ? s6_slot : nothing,
            bc=bc3, nvox_act, f_scale=fs, launch, fc_out, fc_scale)
    end
    if use_dyn_bg && launch && Epot !== nothing && s6 !== nothing && N > 0
        bthreads, bblocks = _launch1d(N, 256)
        @cuda threads=bthreads blocks=bblocks _add_dyn_bg_epot_kernel!(Epot, s6, s.bg_buf, Lb, -s.zcoef)
    end
    compute_energy && launch && Vglobal !== nothing && _update_dispersion_global_virial!(Vglobal, s, geom; add=add_virial)
    return nothing
end

"""
    reciprocal_forces!(solver, rx, ry, rz, q, fx, fy, fz, Epot=nothing, Vglobal=nothing;
                       fc_out=nothing, fc_scale=0.0, ...)
    reciprocal_forces!(dw, sq, sd, rx, ry, rz, q, s6, fx, fy, fz, Epot=nothing, Vglobal=nothing;
                       fc_out=nothing, fc_scale=0.0, ...)

Run reciprocal spread + FFT + solve + inverse FFT + gather on `(rx, ry, rz)` (or mixed-precision
`r::AbstractMatrix`), accumulating forces into `(fx, fy, fz)` or directly into SoA `(nslot, 3)`
`fc_out` when `fc_out !== nothing`.
"""
function reciprocal_forces!(s::ElectrostaticsSolver{T}, rx::AbstractVector, ry::AbstractVector, rz::AbstractVector,
                            q, fx, fy, fz, Epot=nothing, Vglobal=nothing;
                            order=s.identity_order, geom=nothing, set::Bool=false,
                            perm=nothing, nsup=nothing, posq=nothing, bc=nothing, sbh=nothing,
                            compute_energy::Bool=false, virial::Bool=compute_energy,
                            f_scale::Real=1, launch::Bool=true,
                            fc_out=nothing, fc_scale::Real=0.0) where {T}
    launch && mesh_transform!(s, rx, ry, rz, q, compute_energy || virial, order;
                              geom, perm, nsup, virial, posq, bc, sbh)
    return mesh_gather!(s, rx, ry, rz, q, fx, fy, fz, Epot, Vglobal, compute_energy, order;
                        geom, set, perm, nsup, posq, bc, sbh, f_scale, launch, fc_out, fc_scale)
end

function reciprocal_forces!(s::DispersionSolver{T}, rx::AbstractVector, ry::AbstractVector, rz::AbstractVector,
                            s6, fx, fy, fz, Epot=nothing, Vglobal=nothing;
                            order=s.identity_order, geom=nothing, set::Bool=false, add_virial::Bool=false,
                            perm=nothing, nsup=nothing, posq=nothing, s6_slot=nothing, bc=nothing, sbh=nothing,
                            compute_energy::Bool=false, virial::Bool=compute_energy,
                            f_scale::Real=1, launch::Bool=true,
                            fc_out=nothing, fc_scale::Real=0.0) where {T}
    Lb = geom === nothing ? T.(s.box) : geom
    rx_a, ry_a, rz_a = _adapt_line_coords(T, rx, ry, rz, Lb)
    launch && mesh_transform!(s, rx_a, ry_a, rz_a, s6, compute_energy || virial, order;
                              geom=geom === nothing ? nothing : _adapt_line_box(T, geom),
                              perm, nsup, virial, posq, s6_slot, bc)
    return mesh_gather_slot!(s, rx, ry, rz, s6, fx, fy, fz, Epot, Vglobal, compute_energy, order;
                             geom, set, add_virial, perm, nsup, posq, s6_slot, bc, sbh, f_scale, launch, fc_out, fc_scale)
end

function reciprocal_forces!(dw::DualMeshWorkspace{T}, sq::ElectrostaticsSolver{T}, sd::DispersionSolver{T},
                            rx::AbstractVector, ry::AbstractVector, rz::AbstractVector,
                            q, s6, fx, fy, fz, Epot=nothing, Vglobal=nothing;
                            order=sq.identity_order, geom=nothing, set::Bool=false,
                            perm=nothing, nsup=nothing, posq=nothing, s6_slot=nothing, bc=nothing, sbh=nothing,
                            compute_energy::Bool=false, virial::Bool=compute_energy,
                            f_scale::Real=1, launch::Bool=true,
                            fc_out=nothing, fc_scale::Real=0.0) where {T}
    launch && dual_mesh_transform!(dw, sq, sd, rx, ry, rz, q, s6, compute_energy || virial, order;
                                   geom, perm, nsup, virial, posq, s6_slot, bc, sbh)
    return dual_mesh_gather!(dw, sq, sd, rx, ry, rz, q, s6, fx, fy, fz, Epot, Vglobal, compute_energy, order;
                             geom, set, perm, nsup, posq, s6_slot, bc, sbh, f_scale, launch, fc_out, fc_scale)
end

# Mixed-precision `r::AbstractMatrix` (size `(N, 3)`) coordinate wrappers.
function mesh_transform!(s::ElectrostaticsSolver{T}, r::AbstractMatrix, q, compute_energy::Bool, order; kwargs...) where {T}
    rx, ry, rz = _split_coord_matrix(r)
    return mesh_transform!(s, rx, ry, rz, q, compute_energy, order; kwargs...)
end

function mesh_transform!(s::DispersionSolver{T}, r::AbstractMatrix, s6, compute_energy::Bool, order; geom=nothing, kwargs...) where {T}
    rx, ry, rz = _split_coord_matrix(r)
    Lb = geom === nothing ? T.(s.box) : geom
    rx_a, ry_a, rz_a = _adapt_line_coords(T, rx, ry, rz, Lb)
    return mesh_transform!(s, rx_a, ry_a, rz_a, s6, compute_energy, order;
                           geom=geom === nothing ? nothing : _adapt_line_box(T, geom), kwargs...)
end

function mesh_gather!(s::ElectrostaticsSolver{T}, r::AbstractMatrix, q, fx, fy, fz, Epot, Vglobal,
                      compute_energy::Bool, order; kwargs...) where {T}
    rx, ry, rz = _split_coord_matrix(r)
    return mesh_gather!(s, rx, ry, rz, q, fx, fy, fz, Epot, Vglobal, compute_energy, order; kwargs...)
end

function mesh_gather!(s::DispersionSolver{T}, r::AbstractMatrix, s6, fx, fy, fz, Epot, Vglobal,
                      compute_energy::Bool, order; kwargs...) where {T}
    rx, ry, rz = _split_coord_matrix(r)
    return mesh_gather_slot!(s, rx, ry, rz, s6, fx, fy, fz, Epot, Vglobal, compute_energy, order; kwargs...)
end

function mesh_gather_slot!(s::Union{ElectrostaticsSolver,DispersionSolver}, r::AbstractMatrix, w,
                           fx, fy, fz, Epot, Vglobal, compute_energy::Bool, order; kwargs...)
    rx, ry, rz = _split_coord_matrix(r)
    return mesh_gather_slot!(s, rx, ry, rz, w, fx, fy, fz, Epot, Vglobal, compute_energy, order; kwargs...)
end

function reciprocal_forces!(s::Union{ElectrostaticsSolver,DispersionSolver}, r::AbstractMatrix, w,
                            fx, fy, fz, Epot=nothing, Vglobal=nothing; kwargs...)
    rx, ry, rz = _split_coord_matrix(r)
    return reciprocal_forces!(s, rx, ry, rz, w, fx, fy, fz, Epot, Vglobal; kwargs...)
end

function dual_mesh_transform!(dw::DualMeshWorkspace{T}, sq::ElectrostaticsSolver{T}, sd::DispersionSolver{T},
                              r::AbstractMatrix, q, s6, compute_energy::Bool, order; kwargs...) where {T}
    rx, ry, rz = _split_coord_matrix(r)
    return dual_mesh_transform!(dw, sq, sd, rx, ry, rz, q, s6, compute_energy, order; kwargs...)
end

function dual_mesh_gather!(dw::DualMeshWorkspace{T}, sq::ElectrostaticsSolver{T}, sd::DispersionSolver{T},
                           r::AbstractMatrix, q, s6, fx, fy, fz, Epot, Vglobal, compute_energy::Bool, order; kwargs...) where {T}
    rx, ry, rz = _split_coord_matrix(r)
    return dual_mesh_gather!(dw, sq, sd, rx, ry, rz, q, s6, fx, fy, fz, Epot, Vglobal, compute_energy, order; kwargs...)
end

function reciprocal_forces!(dw::DualMeshWorkspace{T}, sq::ElectrostaticsSolver{T}, sd::DispersionSolver{T},
                            r::AbstractMatrix, q, s6, fx, fy, fz, Epot=nothing, Vglobal=nothing; kwargs...) where {T}
    rx, ry, rz = _split_coord_matrix(r)
    return reciprocal_forces!(dw, sq, sd, rx, ry, rz, q, s6, fx, fy, fz, Epot, Vglobal; kwargs...)
end
