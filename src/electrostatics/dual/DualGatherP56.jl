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
                                             ::Val{ENERGY}, ::Val{SET}) where {T,ENERGY,SET}
    @inbounds begin
        fmx = -_apply_fscale(fx_acc, f_scale) * (T(K1) * inv_Lx)
        fmy = -_apply_fscale(fy_acc, f_scale) * (T(K2) * inv_Ly)
        fmz = -_apply_fscale(fz_acc, f_scale) * (T(K3) * inv_Lz)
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

# Unified P ∈ {4, 5, 6} single-tile sequential SMEM dual-mesh gather body (64 threads/block).
@inline function _gather_dual_seq_body!(fx, fy, fz, Epot, i::Int32, xi::T, yi::T, zi::T, qi::T, s6i::T,
                                        has_q::Bool, has_d::Bool, grid_q, grid_d,
                                        inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                        K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                        bgq_v::Float64, bgd_v::Float64,
                                        S_id::Int32, tid0::Int32, warp_id::Int32, lane::Int32,
                                        bc, f_scale, ::Val{P}, ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}) where {T,S,P,CAP,ENERGY,SET}
    tile = CuStaticSharedArray(T, CAP)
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
    b1, t1 = active ? _grid_cell_tpa1(stencil, xi, inv_Lx, K1) : (Int32(0), zero(T))
    b2, t2 = active ? _grid_cell_tpa1(stencil, yi, inv_Ly, K2) : (Int32(0), zero(T))
    b3, t3 = active ? _grid_cell_tpa1(stencil, zi, inv_Lz, K3) : (Int32(0), zero(T))

    ref1, ref2, ref3 = _smem_ref_or_pick(bc, b1, b2, b3, active, inv_Lx, inv_Ly, inv_Lz,
                                         K1, K2, K3, stencil, S_id, lane, warp_id, Val(2))
    if ref1 < Int32(0)
        if SET && i != Int32(0)
            @inbounds begin
                fx[i] = zero(T); fy[i] = zero(T); fz[i] = zero(T)
                ENERGY && (Epot[i] = zero(T))
            end
        end
        return nothing
    end

    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, block_has_q, block_has_d, nd, d_idx, _, _ =
        _smem_dual_tpa1_bbox(b1, b2, b3, ref1, ref2, ref3, has_q, has_d, K1, K2, K3,
                             Int32(P), lane, warp_id, 0.0f0, 0.0f0, Val(0))
    if !(block_has_q | block_has_d)
        if SET && i != Int32(0)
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
    fx_acc = zero(T); fy_acc = zero(T); fz_acc = zero(T); em_acc = zero(T)

    if use_smem
        nvox = unsafe_trunc(Int32, nvox64)
        base0 = (d1 - dmin1) + nx * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
        compact_d = block_has_d & (nd <= Int32(32))

        # Pass 1: load `grid_q` -> `tile` -> gather Coulomb `q`
        if block_has_q
            _smem_load_tile!(tile, grid_q, ref1, ref2, ref3, dmin1, dmin2, dmin3,
                             nx, ny, nz, nxy, nvox, K1, K2, K3, k1k2, tid0, Val(GATHER_SMEM_THREADS))
            w1, dw1 = _stencil_tpa1(stencil, t1)
            w2, dw2 = _stencil_tpa1(stencil, t2)
            w3, dw3 = _stencil_tpa1(stencil, t3)
            if compact_d & has_d
                @inbounds begin
                    d_orig[d_idx] = tid0 + Int32(1)
                    d_base[d_idx] = base0; d_s6[d_idx] = s6i
                    d_t1[d_idx] = t1; d_t2[d_idx] = t2; d_t3[d_idx] = t3
                end
            end
            sync_threads()
            if has_q
                em_q, gx_q, gy_q, gz_q = _gather3d_smem(tile, base0, nx, nxy, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
                ENERGY && (em_acc = qi * em_q)
                fx_acc = qi * gx_q; fy_acc = qi * gy_q; fz_acc = qi * gz_q
            end
        end

        # Pass 2: reuse `tile` for `grid_d` -> gather dispersion `s6` on compacted heavy atoms
        if block_has_d
            if block_has_q
                sync_threads()
            elseif compact_d & has_d
                @inbounds begin
                    d_orig[d_idx] = tid0 + Int32(1)
                    d_base[d_idx] = base0; d_s6[d_idx] = s6i
                    d_t1[d_idx] = t1; d_t2[d_idx] = t2; d_t3[d_idx] = t3
                end
            end
            _smem_load_tile!(tile, grid_d, ref1, ref2, ref3, dmin1, dmin2, dmin3,
                             nx, ny, nz, nxy, nvox, K1, K2, K3, k1k2, tid0, Val(GATHER_SMEM_THREADS))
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
                        tile, db, nx, nxy, dw1_w, dw1_d, dw2_w, dw2_d, dw3_w, dw3_d, sub, Val(ENERGY))
                end
                gx_d += shfl_xor_sync(0xffffffff, gx_d, Int32(1))
                gy_d += shfl_xor_sync(0xffffffff, gy_d, Int32(1))
                gz_d += shfl_xor_sync(0xffffffff, gz_d, Int32(1))
                ENERGY && (em_d += shfl_xor_sync(0xffffffff, em_d, Int32(1)))
                if in_d & (sub == Int32(0))
                    @inbounds begin
                        s_dfx[orig] = ds6 * gx_d
                        s_dfy[orig] = ds6 * gy_d
                        s_dfz[orig] = ds6 * gz_d
                        ENERGY && (s_dem[orig] = ds6 * em_d)
                    end
                end
                sync_threads()
                if has_d
                    @inbounds begin
                        fx_acc += s_dfx[tid0 + Int32(1)]
                        fy_acc += s_dfy[tid0 + Int32(1)]
                        fz_acc += s_dfz[tid0 + Int32(1)]
                        ENERGY && (em_acc += s_dem[tid0 + Int32(1)])
                    end
                end
            elseif has_d
                dw1_w, dw1_d = _stencil_tpa1(stencil, t1)
                dw2_w, dw2_d = _stencil_tpa1(stencil, t2)
                dw3_w, dw3_d = _stencil_tpa1(stencil, t3)
                em_d, gx_d, gy_d, gz_d = _gather3d_smem(
                    tile, base0, nx, nxy, dw1_w, dw1_d, dw2_w, dw2_d, dw3_w, dw3_d, Val(ENERGY))
                fx_acc = muladd(s6i, gx_d, fx_acc)
                fy_acc = muladd(s6i, gy_d, fy_acc)
                fz_acc = muladd(s6i, gz_d, fz_acc)
                ENERGY && (em_acc = muladd(s6i, em_d, em_acc))
            end
        end
    elseif active
        w1, dw1 = _stencil_tpa1(stencil, t1)
        w2, dw2 = _stencil_tpa1(stencil, t2)
        w3, dw3 = _stencil_tpa1(stencil, t3)
        if has_q
            em_q, gx_q, gy_q, gz_q = _gather3d_glob(grid_q, b1, b2, b3, K1, K2, K3, k1k2, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
            fx_acc = qi * gx_q; fy_acc = qi * gy_q; fz_acc = qi * gz_q
            ENERGY && (em_acc = qi * em_q)
        end
        if has_d
            em_d, gx_d, gy_d, gz_d = _gather3d_glob(grid_d, b1, b2, b3, K1, K2, K3, k1k2, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
            fx_acc = muladd(s6i, gx_d, fx_acc)
            fy_acc = muladd(s6i, gy_d, fy_acc)
            fz_acc = muladd(s6i, gz_d, fz_acc)
            ENERGY && (em_acc = muladd(s6i, em_d, em_acc))
        end
    end

    if i != Int32(0)
        _write_dual_gather_inv_out!(fx, fy, fz, Epot, i, qi, s6i, active,
                                    fx_acc, fy_acc, fz_acc, em_acc, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz,
                                    bgq_v, bgd_v, f_scale, Val(ENERGY), Val(SET))
    end
    return nothing
end

@inline function _gather_dual_seq_ad_lines_smem_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6,
                                                        perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                                        grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32,
                                                        stencil::S, bgq_v::Float64, bgd_v::Float64,
                                                        ::Val{P}, ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,P,CAP,ENERGY,SET}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    q = _const_ro(q); s6 = _const_ro(s6); perm = _const_ro(perm); nsup = _const_ro(nsup)
    grid_q = _const_ro(grid_q); grid_d = _const_ro(grid_d); box = _const_ro(box)
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return
    T = eltype(rx)
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    inv_Lx = one(T) / Lx; inv_Ly = one(T) / Ly; inv_Lz = one(T) / Lz
    tid0 = threadIdx().x - Int32(1)
    warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    @inbounds i = perm[(S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)]
    xi = zero(T); yi = zero(T); zi = zero(T); qi = zero(T); s6i = zero(T)
    if i != Int32(0)
        @inbounds begin
            xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = q[i]; s6i = s6[i]
        end
    end
    has_q = (i != Int32(0)) & (qi != zero(T))
    has_d = (i != Int32(0)) & (s6i != zero(T))
    _gather_dual_seq_body!(fx, fy, fz, Epot, i, xi, yi, zi, qi, s6i, has_q, has_d, grid_q, grid_d,
                           inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil, bgq_v, bgd_v,
                           S_id, tid0, warp_id, lane, nothing, f_scale, Val(P), Val(CAP), Val(ENERGY), Val(SET))
    return
end
function _gather_dual_seq_ad_lines_smem_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32}, grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32, stencil::S, bgq_v::Float64, bgd_v::Float64, ::Val{P}, ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}) where {S,P,CAP,ENERGY,SET}
    _gather_dual_seq_ad_lines_smem_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box, K1, K2, K3, stencil, bgq_v, bgd_v, Val(P), Val(CAP), Val(ENERGY), Val(SET), nothing); return
end

@inline function _gather_dual_seq_posq_ad_lines_smem_kernel!(fx, fy, fz, Epot, posq, s6_slot,
                                                             perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                                             grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32,
                                                             stencil::S, bgq_v::Float64, bgd_v::Float64, bc,
                                                             ::Val{P}, ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,P,CAP,ENERGY,SET}
    s6_slot = _const_ro(s6_slot); perm = _const_ro(perm); nsup = _const_ro(nsup)
    grid_q = _const_ro(grid_q); grid_d = _const_ro(grid_d); box = _const_ro(box)
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return
    tid0 = threadIdx().x - Int32(1)
    warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    xi, yi, zi, qi = _ldg_posq(posq, slot)
    @inbounds s6i = s6_slot[slot]
    @inbounds i = perm[slot]
    T = typeof(xi)
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    inv_Lx = one(T) / Lx; inv_Ly = one(T) / Ly; inv_Lz = one(T) / Lz
    live = (i != Int32(0)) & isfinite(xi)
    has_q = live & (qi != zero(T))
    has_d = live & (s6i != zero(T))
    _gather_dual_seq_body!(fx, fy, fz, Epot, i, xi, yi, zi, qi, s6i, has_q, has_d, grid_q, grid_d,
                           inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil, bgq_v, bgd_v,
                           S_id, tid0, warp_id, lane, bc, f_scale, Val(P), Val(CAP), Val(ENERGY), Val(SET))
    return
end
function _gather_dual_seq_posq_ad_lines_smem_kernel!(fx, fy, fz, Epot, posq, s6_slot, perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32}, grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32, stencil::S, bgq_v::Float64, bgd_v::Float64, bc, ::Val{P}, ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}) where {S,P,CAP,ENERGY,SET}
    _gather_dual_seq_posq_ad_lines_smem_kernel!(fx, fy, fz, Epot, posq, s6_slot, perm, nsup, grid_q, grid_d, box, K1, K2, K3, stencil, bgq_v, bgd_v, bc, Val(P), Val(CAP), Val(ENERGY), Val(SET), nothing); return
end

function _launch_gather_dual_seq_cap!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup,
                                      grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32,
                                      stencil, bgq_v::Float64, bgd_v::Float64, nsmax::Int,
                                      ::Val{P}, ::Val{CAP}, ::Val{ENERGY}, ::Val{SET};
                                      posq=nothing, s6_slot=nothing, bc=nothing,
                                      f_scale=nothing, launch::Bool=true) where {P,CAP,ENERGY,SET}
    bc_use = (bc !== nothing && length(bc[1]) >= nsmax) ? bc : nothing
    fs_tail = f_scale === nothing ? () : (f_scale,)
    if posq !== nothing && s6_slot !== nothing
        k = @cuda launch=false _gather_dual_seq_posq_ad_lines_smem_kernel!(
            fx, fy, fz, Epot, posq, s6_slot, perm, nsup, grid_q, grid_d, box,
            K1, K2, K3, stencil, bgq_v, bgd_v, bc_use, Val(P), Val(CAP), Val(ENERGY), Val(SET), fs_tail...)
        _configure_mesh_smem!(k)
        launch && k(fx, fy, fz, Epot, posq, s6_slot, perm, nsup, grid_q, grid_d, box,
                    K1, K2, K3, stencil, bgq_v, bgd_v, bc_use, Val(P), Val(CAP), Val(ENERGY), Val(SET), fs_tail...;
                    threads=GATHER_SMEM_THREADS, blocks=nsmax)
    else
        k = @cuda launch=false _gather_dual_seq_ad_lines_smem_kernel!(
            fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box,
            K1, K2, K3, stencil, bgq_v, bgd_v, Val(P), Val(CAP), Val(ENERGY), Val(SET), fs_tail...)
        _configure_mesh_smem!(k)
        launch && k(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box,
                    K1, K2, K3, stencil, bgq_v, bgd_v, Val(P), Val(CAP), Val(ENERGY), Val(SET), fs_tail...;
                    threads=GATHER_SMEM_THREADS, blocks=nsmax)
    end
    return nothing
end

function _launch_gather_dual_seq!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup,
                                  grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32,
                                  stencil, bgq_v::Float64, bgd_v::Float64, nsmax::Int,
                                  ::Val{P}, ::Val{ENERGY}, ::Val{SET};
                                  posq=nothing, s6_slot=nothing, bc=nothing,
                                  f_scale=nothing, launch::Bool=true) where {P,ENERGY,SET}
    T = eltype(rx)
    if T === Float32
        if P == 4
            tier = _p4_single_tile_tier(length(rx), K1, K2, K3)
            cap_v = tier == 1 ? Val(GATHER_P4_SMALL_TILE_CAP_F32) :
                    (tier == 2 ? Val(GATHER_TILE_CAP_F32) : Val(GATHER_P4_DUAL_TILE_CAP_F32))
            _launch_gather_dual_seq_cap!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box,
                                         K1, K2, K3, stencil, bgq_v, bgd_v, nsmax, Val(4), cap_v, Val(ENERGY), Val(SET);
                                         posq, s6_slot, bc, f_scale, launch)
        elseif P == 5
            tier = _p5_single_tile_tier(length(rx), K1, K2, K3)
            cap_v = tier == 1 ? Val(GATHER_TILE_CAP_F32) :
                    (tier == 2 ? Val(GATHER_P4_LARGE_TILE_CAP_F32) : Val(GATHER_DUAL_TILE_CAP_F32))
            _launch_gather_dual_seq_cap!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box,
                                         K1, K2, K3, stencil, bgq_v, bgd_v, nsmax, Val(5), cap_v, Val(ENERGY), Val(SET);
                                         posq, s6_slot, bc, f_scale, launch)
        else
            tier = _p6_single_tile_tier(length(rx), K1, K2, K3)
            cap_v = tier == 1 ? Val(GATHER_P4_LARGE_TILE_CAP_F32) :
                    (tier == 2 ? Val(GATHER_DUAL_TILE_CAP_F32) : Val(GATHER_DUAL_LARGE_TILE_CAP_F32))
            _launch_gather_dual_seq_cap!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box,
                                         K1, K2, K3, stencil, bgq_v, bgd_v, nsmax, Val(6), cap_v, Val(ENERGY), Val(SET);
                                         posq, s6_slot, bc, f_scale, launch)
        end
    else
        _launch_gather_dual_seq_cap!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box,
                                     K1, K2, K3, stencil, bgq_v, bgd_v, nsmax, Val(P), _gather_dual_tile_cap(T), Val(ENERGY), Val(SET);
                                     posq, s6_slot, bc, f_scale, launch)
    end
    return nothing
end
