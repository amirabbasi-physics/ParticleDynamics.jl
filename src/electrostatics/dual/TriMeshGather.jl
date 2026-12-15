# ==============================================================================
#   Rank-2 Tri-Mesh Gather Kernels & Launcher (q, s6_1, s6_2)
# ==============================================================================
# Covers P ∈ {4, 5, 6} (64 threads/block = 2 warps, tpa1):
#   - Dynamic SMEM tiering up to 4096 F32 / 2048 F64 + `cp.async.8B` preload &
#     bank-conflict stride padding.
#   - Fused 2-tile `(d1, d2)` dispersion gather when `TWODISP=true` (issues both
#     `cp.async.8B` preloads in flight, evaluates dispersion stencils ONCE, and
#     uses linearity fusion `c = s1i*tile1 + s2i*tile2` across both full & compacted
#     heavy-atom passes).
#   - Direct `fc_out` (`fc_i32`/`fc_i64` via `_accum_fc_slot!`), `posq` (`LDG.128`),
#     `s6_1_slot`/`s6_2_slot`, `bc`/`sbh`, `TriclinicBox3`, and single fused 3-field
#     cold global fallback (`0 B` spill).

@inline function _gather_tri_disp_pass!(tile, grid_raw, grid_ro, d_orig, d_base, d_sc, d_t1, d_t2, d_t3,
                                        s_dfx, s_dfy, s_dfz, s_dem, d1::Int32, d2::Int32, d3::Int32,
                                        t1::T, t2::T, t3::T, sc_i::T, has_c::Bool,
                                        ref1::Int32, ref2::Int32, ref3::Int32, dmin1::Int32, dmin2::Int32, dmin3::Int32,
                                        nx::Int32, ny::Int32, nz::Int32, nvox64::Int64,
                                        K1::Int32, K2::Int32, K3::Int32, k1k2::Int32,
                                        stencil, tid0::Int32, nd::Int32, compact_d::Bool,
                                        need_stage::Bool, d_idx::Int32, s1i::T, s2i::T, has_d::Bool,
                                        d_s1, d_s2, cap, cp_v,
                                        fx_acc::T, fy_acc::T, fz_acc::T, em_acc::T, ::Val{ENERGY}) where {T,ENERGY}
    _, use_cp, x_sh, nx_t, nxy_t = _smem_preload_gather_tile!(
        tile, grid_raw, grid_ro, ref1, ref2, ref3, dmin1, dmin2, dmin3,
        nx, ny, nz, nvox64, K1, K2, K3, k1k2, tid0, Val(GATHER_SMEM_THREADS), cap, cp_v)
    base_d = (d1 - dmin1 + x_sh) + nx_t * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
    if need_stage & compact_d & has_d
        @inbounds (d_orig[d_idx] = tid0 + Int32(1); d_base[d_idx] = base_d; d_s1[d_idx] = s1i; d_s2[d_idx] = s2i;
                   d_t1[d_idx] = t1; d_t2[d_idx] = t2; d_t3[d_idx] = t3)
    end
    use_cp && _cp_async_wait_all!()
    sync_threads()
    if compact_d
        k = (tid0 >> Int32(1)) + Int32(1); sub = tid0 & Int32(1); in_d = k <= nd
        em_d = zero(T); gx_d = zero(T); gy_d = zero(T); gz_d = zero(T); orig = Int32(1); dsc = zero(T)
        if in_d
            @inbounds (orig = d_orig[k]; db = d_base[k]; dsc = d_sc[k]; dt1 = d_t1[k]; dt2 = d_t2[k]; dt3 = d_t3[k])
            if dsc != zero(T)
                dw1_w, dw1_d = _stencil_tpa1(stencil, dt1); dw2_w, dw2_d = _stencil_tpa1(stencil, dt2); dw3_w, dw3_d = _stencil_tpa1(stencil, dt3)
                em_d, gx_d, gy_d, gz_d = _gather3d_smem_half(tile, db, nx_t, nxy_t, dw1_w, dw1_d, dw2_w, dw2_d, dw3_w, dw3_d, sub, Val(ENERGY))
            end
        end
        gx_d += shfl_xor_sync(0xffffffff, gx_d, Int32(1)); gy_d += shfl_xor_sync(0xffffffff, gy_d, Int32(1))
        gz_d += shfl_xor_sync(0xffffffff, gz_d, Int32(1)); ENERGY && (em_d += shfl_xor_sync(0xffffffff, em_d, Int32(1)))
        if in_d & (sub == Int32(0))
            @inbounds (s_dfx[orig] = dsc * gx_d; s_dfy[orig] = dsc * gy_d; s_dfz[orig] = dsc * gz_d; ENERGY && (s_dem[orig] = dsc * em_d))
        end
        sync_threads()
        if has_c
            @inbounds (fx_acc += s_dfx[tid0 + Int32(1)]; fy_acc += s_dfy[tid0 + Int32(1)]; fz_acc += s_dfz[tid0 + Int32(1)]; ENERGY && (em_acc += s_dem[tid0 + Int32(1)]))
        end
    elseif has_c
        dw1_w, dw1_d = _stencil_tpa1(stencil, t1); dw2_w, dw2_d = _stencil_tpa1(stencil, t2); dw3_w, dw3_d = _stencil_tpa1(stencil, t3)
        em_d, gx_d, gy_d, gz_d = _gather3d_smem(tile, base_d, nx_t, nxy_t, dw1_w, dw1_d, dw2_w, dw2_d, dw3_w, dw3_d, Val(ENERGY))
        fx_acc = muladd(sc_i, gx_d, fx_acc); fy_acc = muladd(sc_i, gy_d, fy_acc); fz_acc = muladd(sc_i, gz_d, fz_acc)
        ENERGY && (em_acc = muladd(sc_i, em_d, em_acc))
    end
    return fx_acc, fy_acc, fz_acc, em_acc
end

# Fused 2-tile `(d1, d2)` dispersion gather with overlapped `cp.async.8B` preload and linearity fusion
# `c = s1i * tile1[l] + s2i * tile2[l]` (1 stencil eval, 1 contraction, 1 barrier).
@inline function _gather_tri_disp_2tile!(tile1, tile2, gd1_raw, gd1_ro, gd2_raw, gd2_ro,
                                         d_orig, d_base, d_s1, d_s2, d_t1, d_t2, d_t3,
                                         s_dfx, s_dfy, s_dfz, s_dem, d1::Int32, d2::Int32, d3::Int32,
                                         t1::T, t2::T, t3::T, s1i::T, s2i::T, has_d::Bool,
                                         ref1::Int32, ref2::Int32, ref3::Int32, dmin1::Int32, dmin2::Int32, dmin3::Int32,
                                         nx::Int32, ny::Int32, nz::Int32, nvox64::Int64,
                                         K1::Int32, K2::Int32, K3::Int32, k1k2::Int32,
                                         stencil, tid0::Int32, nd::Int32, compact_d::Bool,
                                         need_stage::Bool, d_idx::Int32, cap, cp_v,
                                         fx_acc::T, fy_acc::T, fz_acc::T, em_acc::T,
                                         ::Val{P}, ::Val{ENERGY}) where {T,P,ENERGY}
    _, use_cp1, x_sh, nx_t, nxy_t = _smem_preload_gather_tile!(
        tile1, gd1_raw, gd1_ro, ref1, ref2, ref3, dmin1, dmin2, dmin3,
        nx, ny, nz, nvox64, K1, K2, K3, k1k2, tid0, Val(GATHER_SMEM_THREADS), cap, cp_v)
    _, use_cp2, _, _, _ = _smem_preload_gather_tile!(
        tile2, gd2_raw, gd2_ro, ref1, ref2, ref3, dmin1, dmin2, dmin3,
        nx, ny, nz, nvox64, K1, K2, K3, k1k2, tid0, Val(GATHER_SMEM_THREADS), cap, cp_v)
    base_d = (d1 - dmin1 + x_sh) + nx_t * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
    if need_stage & compact_d & has_d
        @inbounds (d_orig[d_idx] = tid0 + Int32(1); d_base[d_idx] = base_d; d_s1[d_idx] = s1i; d_s2[d_idx] = s2i;
                   d_t1[d_idx] = t1; d_t2[d_idx] = t2; d_t3[d_idx] = t3)
    end
    (use_cp1 | use_cp2) && _cp_async_wait_all!()
    sync_threads()
    if compact_d
        k = (tid0 >> Int32(1)) + Int32(1); sub = tid0 & Int32(1); in_d = k <= nd
        em_d = zero(T); gx_d = zero(T); gy_d = zero(T); gz_d = zero(T); orig = Int32(1)
        if in_d
            @inbounds (orig = d_orig[k]; db = d_base[k]; ds1 = d_s1[k]; ds2 = d_s2[k];
                       dt1 = d_t1[k]; dt2 = d_t2[k]; dt3 = d_t3[k])
            if (ds1 != zero(T)) | (ds2 != zero(T))
                dw1_w, dw1_d = _stencil_tpa1(stencil, dt1); dw2_w, dw2_d = _stencil_tpa1(stencil, dt2); dw3_w, dw3_d = _stencil_tpa1(stencil, dt3)
                mid = Int32(P >> 1)
                k3_lo = ifelse(sub == Int32(0), Int32(0), mid)
                k3_hi = ifelse(sub == Int32(0), mid - Int32(1), Int32(P - 1))
                em_d, gx_d, gy_d, gz_d = _gather3d_dual_smem_zslice(
                    tile1, tile2, db, nx_t, nxy_t, ds1, ds2,
                    dw1_w, dw1_d, dw2_w, dw2_d, dw3_w, dw3_d, k3_lo, k3_hi, Val(ENERGY))
            end
        end
        gx_d += shfl_xor_sync(0xffffffff, gx_d, Int32(1)); gy_d += shfl_xor_sync(0xffffffff, gy_d, Int32(1))
        gz_d += shfl_xor_sync(0xffffffff, gz_d, Int32(1)); ENERGY && (em_d += shfl_xor_sync(0xffffffff, em_d, Int32(1)))
        if in_d & (sub == Int32(0))
            @inbounds (s_dfx[orig] = gx_d; s_dfy[orig] = gy_d; s_dfz[orig] = gz_d; ENERGY && (s_dem[orig] = em_d))
        end
        sync_threads()
        if has_d
            @inbounds (fx_acc += s_dfx[tid0 + Int32(1)]; fy_acc += s_dfy[tid0 + Int32(1)]; fz_acc += s_dfz[tid0 + Int32(1)]; ENERGY && (em_acc += s_dem[tid0 + Int32(1)]))
        end
    elseif has_d
        dw1_w, dw1_d = _stencil_tpa1(stencil, t1); dw2_w, dw2_d = _stencil_tpa1(stencil, t2); dw3_w, dw3_d = _stencil_tpa1(stencil, t3)
        em_d, gx_d, gy_d, gz_d = _gather3d_dual_smem(tile1, tile2, base_d, nx_t, nxy_t, s1i, s2i,
                                                     dw1_w, dw1_d, dw2_w, dw2_d, dw3_w, dw3_d, Val(ENERGY))
        fx_acc += gx_d; fy_acc += gy_d; fz_acc += gz_d; ENERGY && (em_acc += em_d)
    end
    return fx_acc, fy_acc, fz_acc, em_acc
end

# Compact single fused 3-field global fallback (evaluates stencils ONCE -> low regs, 0 B spill).
@inline function _gather3d_tri_glob(grid_q, grid_d1, grid_d2, b1::Int32, b2::Int32, b3::Int32,
                                    K1::Int32, K2::Int32, K3::Int32, k1k2::Int32,
                                    qi::T, s1i::T, s2i::T,
                                    w1::NTuple{P,T}, dw1::NTuple{P,T},
                                    w2::NTuple{P,T}, dw2::NTuple{P,T},
                                    w3::NTuple{P,T}, dw3::NTuple{P,T}, ::Val{ENERGY}) where {P,T,ENERGY}
    hq = qi != zero(T); h1 = s1i != zero(T); h2 = s2i != zero(T)
    phi = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    for j3 in Int32(0):Int32(P - 1)
        sy0 = zero(T); syx = zero(T); syy = zero(T)
        zj = k1k2 * _wrap_node(b3 + j3, K3) + Int32(1)
        for j2 in Int32(0):Int32(P - 1)
            yz = zj + K1 * _wrap_node(b2 + j2, K2)
            sx0 = zero(T); sxx = zero(T)
            for j1 in Int32(0):Int32(P - 1)
                l = yz + _wrap_node(b1 + j1, K1)
                c = hq ? qi * (@inbounds grid_q[l]) : zero(T)
                h1 && (c = muladd(s1i, (@inbounds grid_d1[l]), c))
                h2 && (c = muladd(s2i, (@inbounds grid_d2[l]), c))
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

@inline function _write_tri_gather_out!(fx, fy, fz, Epot, i::Int32, qi::T, s1i::T, s2i::T, active::Bool,
                                        fx_acc::T, fy_acc::T, fz_acc::T, em_acc::T,
                                        K1::Int32, K2::Int32, K3::Int32, inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                        bgq_v::Float64, bgd1_v::Float64, bgd2_v::Float64, f_scale,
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
            em = T(0.5) * em_acc + T(bgq_v * invV) * qi + T(bgd1_v * invV) * s1i + T(bgd2_v * invV) * s2i
            Epot[i] = SET ? em : (Epot[i] + em)
        end
    end
    return nothing
end

@inline function _write_tri_fc_out!(fc_out, fc_scale::Float32, Epot, perm, slot::Int32,
                                    qi::T, s1i::T, s2i::T, active::Bool,
                                    fx_acc::T, fy_acc::T, fz_acc::T, em_acc::T,
                                    K1::Int32, K2::Int32, K3::Int32, inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                    bgq_v::Float64, bgd1_v::Float64, bgd2_v::Float64, f_scale,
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
            em = active ? (T(0.5) * em_acc + T(bgq_v * invV) * qi + T(bgd1_v * invV) * s1i + T(bgd2_v * invV) * s2i) : zero(T)
            @inbounds (SET ? (Epot[i] = em) : (Epot[i] += em))
        end
    end
    return nothing
end

@inline function _gather_tri_body(xi::Tr, yi::Tr, zi::Tr, qi::T, s1i::T, s2i::T,
                                  has_q::Bool, has_d1::Bool, has_d2::Bool,
                                  grid_q, grid_d1, grid_d2, box,
                                  inv_Lx_r::Tr, inv_Ly_r::Tr, inv_Lz_r::Tr,
                                  inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                  K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                  S_id::Int32, tid0::Int32, warp_id::Int32, lane::Int32, bc,
                                  ::Val{P}, cap, ::Val{TWODISP}, ::Val{ENERGY}) where {Tr,T,S,P,TWODISP,ENERGY}
    cp_v = _grid_cpasync_val(grid_q)
    gq_raw = _unwrap_grid_raw(grid_q); gq_ro = _const_ro(gq_raw)
    gd1_raw = _unwrap_grid_raw(grid_d1); gd1_ro = _const_ro(gd1_raw)
    gd2_raw = _unwrap_grid_raw(grid_d2); gd2_ro = _const_ro(gd2_raw)
    tile1, tile2 = TWODISP ? _bcc_alloc_2tiles(T, cap, cp_v) : (_gather_smem_tile_alloc(T, cap, cp_v), nothing)
    cap_i32 = _cap_i32(cap)
    d_orig = CuStaticSharedArray(Int32, 64); d_base = CuStaticSharedArray(Int32, 64)
    d_s1 = CuStaticSharedArray(T, 64); d_s2 = CuStaticSharedArray(T, 64)
    d_t1 = CuStaticSharedArray(T, 64); d_t2 = CuStaticSharedArray(T, 64); d_t3 = CuStaticSharedArray(T, 64)
    s_dfx = CuStaticSharedArray(T, 64); s_dfy = CuStaticSharedArray(T, 64); s_dfz = CuStaticSharedArray(T, 64)
    s_dem = ENERGY ? CuStaticSharedArray(T, 64) : nothing
    has_d = has_d1 | has_d2; active = has_q | has_d
    b1, t1, b2, t2, b3, t3 = active ? _mesh_xyz_cells(stencil, xi, yi, zi, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T) :
                                      (Int32(0), zero(T), Int32(0), zero(T), Int32(0), zero(T))
    ref1, ref2, ref3 = _smem_ref_or_pick_box(bc, b1, b2, b3, active, box, inv_Lx, inv_Ly, inv_Lz,
                                             K1, K2, K3, stencil, S_id, lane, warp_id, Val(2))
    ref1 < Int32(0) && return zero(T), zero(T), zero(T), zero(T)
    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, bq, bd1, bd2, nd, d_idx, _, _, _, _, _, _ =
        _smem_tri_tpa1_bbox(b1, b2, b3, ref1, ref2, ref3, has_q, has_d1, has_d2, K1, K2, K3, Int32(P), lane, warp_id,
                            0.0f0, _DR_MIN_SENTINEL, 0.0f0, _DR_MIN_SENTINEL, 0.0f0, _DR_MIN_SENTINEL, Val(false))
    !(bq | bd1 | bd2) && return zero(T), zero(T), zero(T), zero(T)
    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(cap_i32))
    k1k2 = K1 * K2
    fx_acc = zero(T); fy_acc = zero(T); fz_acc = zero(T); em_acc = zero(T)
    if use_smem
        compact_d = (bd1 | bd2) & (nd <= Int32(32))
        staged = false
        if bq
            _, use_cp_q, x_sh_q, nx_tq, nxy_tq = _smem_preload_gather_tile!(
                tile1, gq_raw, gq_ro, ref1, ref2, ref3, dmin1, dmin2, dmin3,
                nx, ny, nz, nvox64, K1, K2, K3, k1k2, tid0, Val(GATHER_SMEM_THREADS), cap, cp_v)
            base_q = (d1 - dmin1 + x_sh_q) + nx_tq * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
            w1, dw1 = _stencil_tpa1(stencil, t1); w2, dw2 = _stencil_tpa1(stencil, t2); w3, dw3 = _stencil_tpa1(stencil, t3)
            if compact_d & has_d
                @inbounds (d_orig[d_idx] = tid0 + Int32(1); d_base[d_idx] = base_q; d_s1[d_idx] = s1i; d_s2[d_idx] = s2i;
                           d_t1[d_idx] = t1; d_t2[d_idx] = t2; d_t3[d_idx] = t3)
            end
            staged = true
            use_cp_q && _cp_async_wait_all!()
            sync_threads()
            if has_q
                em_q, gx_q, gy_q, gz_q = _gather3d_smem(tile1, base_q, nx_tq, nxy_tq, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
                ENERGY && (em_acc = qi * em_q); fx_acc = qi * gx_q; fy_acc = qi * gy_q; fz_acc = qi * gz_q
            end
        end
        if TWODISP && (bd1 & bd2)
            bq && sync_threads()
            fx_acc, fy_acc, fz_acc, em_acc = _gather_tri_disp_2tile!(
                tile1, tile2, gd1_raw, gd1_ro, gd2_raw, gd2_ro,
                d_orig, d_base, d_s1, d_s2, d_t1, d_t2, d_t3, s_dfx, s_dfy, s_dfz, s_dem,
                d1, d2, d3, t1, t2, t3, s1i, s2i, has_d, ref1, ref2, ref3, dmin1, dmin2, dmin3,
                nx, ny, nz, nvox64, K1, K2, K3, k1k2, stencil, tid0, nd, compact_d,
                !staged, d_idx, cap, cp_v, fx_acc, fy_acc, fz_acc, em_acc, Val(P), Val(ENERGY))
        else
            if bd1
                bq && sync_threads()
                fx_acc, fy_acc, fz_acc, em_acc = _gather_tri_disp_pass!(
                    tile1, gd1_raw, gd1_ro, d_orig, d_base, d_s1, d_t1, d_t2, d_t3, s_dfx, s_dfy, s_dfz, s_dem,
                    d1, d2, d3, t1, t2, t3, s1i, has_d1, ref1, ref2, ref3, dmin1, dmin2, dmin3,
                    nx, ny, nz, nvox64, K1, K2, K3, k1k2, stencil, tid0, nd, compact_d,
                    !staged, d_idx, s1i, s2i, has_d, d_s1, d_s2, cap, cp_v, fx_acc, fy_acc, fz_acc, em_acc, Val(ENERGY))
                staged = true
            end
            if bd2
                (bq | bd1) && sync_threads()
                fx_acc, fy_acc, fz_acc, em_acc = _gather_tri_disp_pass!(
                    tile1, gd2_raw, gd2_ro, d_orig, d_base, d_s2, d_t1, d_t2, d_t3, s_dfx, s_dfy, s_dfz, s_dem,
                    d1, d2, d3, t1, t2, t3, s2i, has_d2, ref1, ref2, ref3, dmin1, dmin2, dmin3,
                    nx, ny, nz, nvox64, K1, K2, K3, k1k2, stencil, tid0, nd, compact_d,
                    !staged, d_idx, s1i, s2i, has_d, d_s1, d_s2, cap, cp_v, fx_acc, fy_acc, fz_acc, em_acc, Val(ENERGY))
            end
        end
    elseif active
        w1, dw1 = _stencil_tpa1(stencil, t1); w2, dw2 = _stencil_tpa1(stencil, t2); w3, dw3 = _stencil_tpa1(stencil, t3)
        em_acc, fx_acc, fy_acc, fz_acc = _gather3d_tri_glob(
            gq_ro, gd1_ro, gd2_ro, b1, b2, b3, K1, K2, K3, k1k2, qi, s1i, s2i, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
    end
    return em_acc, fx_acc, fy_acc, fz_acc
end

@inline function _gather_tri_atom_entry!(fx, fy, fz, fc_out, fc_scale::Float32, Epot,
                                         rx, ry, rz, q, s6_1, s6_2, perm, nsup,
                                         grid_q, grid_d1, grid_d2, box, K1::Int32, K2::Int32, K3::Int32,
                                         stencil, bgq_v::Float64, bgd1_v::Float64, bgd2_v::Float64,
                                         ::Val{P}, cap, ::Val{TWODISP}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {P,TWODISP,ENERGY,SET}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    q = _const_ro(q); s6_1 = _const_ro(s6_1); s6_2 = _const_ro(s6_2)
    perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return nothing
    T = eltype(grid_q); Tr = eltype(rx)
    tid0 = threadIdx().x - Int32(1); warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, Tr, T, lane)
    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    @inbounds i = perm[slot]
    xi = zero(Tr); yi = zero(Tr); zi = zero(Tr); qi = zero(T); s1i = zero(T); s2i = zero(T)
    i != Int32(0) && (@inbounds (xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = T(q[i]); s1i = T(s6_1[i]); s2i = T(s6_2[i])))
    has_q = (i != Int32(0)) & (qi != zero(T))
    has_d1 = (i != Int32(0)) & (s1i != zero(T)); has_d2 = (i != Int32(0)) & (s2i != zero(T))
    em_acc, fx_acc, fy_acc, fz_acc = _gather_tri_body(
        xi, yi, zi, qi, s1i, s2i, has_q, has_d1, has_d2, grid_q, grid_d1, grid_d2, box,
        inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil,
        S_id, tid0, warp_id, lane, nothing, Val(P), cap, Val(TWODISP), Val(ENERGY))
    if fc_out !== nothing
        _write_tri_fc_out!(fc_out, fc_scale, Epot, perm, slot, qi, s1i, s2i, has_q | has_d1 | has_d2,
                           fx_acc, fy_acc, fz_acc, em_acc, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz,
                           bgq_v, bgd1_v, bgd2_v, f_scale, Val(ENERGY), Val(SET), box)
    else
        i != Int32(0) && _write_tri_gather_out!(fx, fy, fz, Epot, i, qi, s1i, s2i, has_q | has_d1 | has_d2,
                                                fx_acc, fy_acc, fz_acc, em_acc, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz,
                                                bgq_v, bgd1_v, bgd2_v, f_scale, Val(ENERGY), Val(SET), box)
    end
    return nothing
end

@inline function _gather_tri_posq_entry!(fx, fy, fz, fc_out, fc_scale::Float32, Epot,
                                         posq, s6_1_slot, s6_2_slot, perm, nsup,
                                         grid_q, grid_d1, grid_d2, box, K1::Int32, K2::Int32, K3::Int32,
                                         stencil, bgq_v::Float64, bgd1_v::Float64, bgd2_v::Float64, bc,
                                         ::Val{P}, cap, ::Val{TWODISP}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {P,TWODISP,ENERGY,SET}
    s6_1_slot = _const_ro(s6_1_slot); s6_2_slot = _const_ro(s6_2_slot)
    nsup = _const_ro(nsup); box = _const_ro(box)
    perm !== nothing && (perm = _const_ro(perm))
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return nothing
    tid0 = threadIdx().x - Int32(1); warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    xi, yi, zi, qi = _ldg_posq(posq, slot)
    @inbounds (s1i = s6_1_slot[slot]; s2i = s6_2_slot[slot])
    T = typeof(xi)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, T, T, lane)
    if fc_out !== nothing
        live = isfinite(xi)
        has_q = live & (qi != zero(T)); has_d1 = live & (s1i != zero(T)); has_d2 = live & (s2i != zero(T))
        em_acc, fx_acc, fy_acc, fz_acc = _gather_tri_body(
            xi, yi, zi, qi, s1i, s2i, has_q, has_d1, has_d2, grid_q, grid_d1, grid_d2, box,
            inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil,
            S_id, tid0, warp_id, lane, bc, Val(P), cap, Val(TWODISP), Val(ENERGY))
        _write_tri_fc_out!(fc_out, fc_scale, Epot, perm, slot, qi, s1i, s2i, has_q | has_d1 | has_d2,
                           fx_acc, fy_acc, fz_acc, em_acc, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz,
                           bgq_v, bgd1_v, bgd2_v, f_scale, Val(ENERGY), Val(SET), box)
    else
        @inbounds i = perm[slot]
        live = (i != Int32(0)) & isfinite(xi)
        has_q = live & (qi != zero(T)); has_d1 = live & (s1i != zero(T)); has_d2 = live & (s2i != zero(T))
        em_acc, fx_acc, fy_acc, fz_acc = _gather_tri_body(
            xi, yi, zi, qi, s1i, s2i, has_q, has_d1, has_d2, grid_q, grid_d1, grid_d2, box,
            inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil,
            S_id, tid0, warp_id, lane, bc, Val(P), cap, Val(TWODISP), Val(ENERGY))
        i != Int32(0) && _write_tri_gather_out!(fx, fy, fz, Epot, i, qi, s1i, s2i, has_q | has_d1 | has_d2,
                                                fx_acc, fy_acc, fz_acc, em_acc, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz,
                                                bgq_v, bgd1_v, bgd2_v, f_scale, Val(ENERGY), Val(SET), box)
    end
    return nothing
end

function _gather_tri_seq_supercluster_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6_1, s6_2,
                                              perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                              grid_q, grid_d1, grid_d2, box, K1::Int32, K2::Int32, K3::Int32,
                                              stencil::S, bgq_v::Float64, bgd1_v::Float64, bgd2_v::Float64,
                                              ::Val{P}, cap, ::Val{TWODISP}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,P,TWODISP,ENERGY,SET}
    _gather_tri_atom_entry!(fx, fy, fz, nothing, 0.0f0, Epot, rx, ry, rz, q, s6_1, s6_2, perm, nsup,
                            grid_q, grid_d1, grid_d2, box, K1, K2, K3, stencil, bgq_v, bgd1_v, bgd2_v,
                            Val(P), cap, Val(TWODISP), Val(ENERGY), Val(SET), f_scale); return
end
function _gather_tri_seq_supercluster_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6_1, s6_2,
                                              perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                              grid_q, grid_d1, grid_d2, box, K1::Int32, K2::Int32, K3::Int32,
                                              stencil::S, bgq_v::Float64, bgd1_v::Float64, bgd2_v::Float64,
                                              ::Val{P}, cap, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,P,ENERGY,SET}
    _gather_tri_atom_entry!(fx, fy, fz, nothing, 0.0f0, Epot, rx, ry, rz, q, s6_1, s6_2, perm, nsup,
                            grid_q, grid_d1, grid_d2, box, K1, K2, K3, stencil, bgq_v, bgd1_v, bgd2_v,
                            Val(P), cap, Val(false), Val(ENERGY), Val(SET), f_scale); return
end

function _gather_tri_posq_supercluster_kernel!(fx, fy, fz, Epot, posq, s6_1_slot, s6_2_slot,
                                               perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                               grid_q, grid_d1, grid_d2, box, K1::Int32, K2::Int32, K3::Int32,
                                               stencil::S, bgq_v::Float64, bgd1_v::Float64, bgd2_v::Float64, bc,
                                               ::Val{P}, cap, ::Val{TWODISP}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,P,TWODISP,ENERGY,SET}
    _gather_tri_posq_entry!(fx, fy, fz, nothing, 0.0f0, Epot, posq, s6_1_slot, s6_2_slot, perm, nsup,
                            grid_q, grid_d1, grid_d2, box, K1, K2, K3, stencil, bgq_v, bgd1_v, bgd2_v, bc,
                            Val(P), cap, Val(TWODISP), Val(ENERGY), Val(SET), f_scale); return
end

function _gather_tri_fc_kernel!(fc_out, fc_scale::Float32, Epot, rx, ry, rz, q, s6_1, s6_2,
                                perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                grid_q, grid_d1, grid_d2, box, K1::Int32, K2::Int32, K3::Int32,
                                stencil::S, bgq_v::Float64, bgd1_v::Float64, bgd2_v::Float64,
                                ::Val{P}, cap, ::Val{TWODISP}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,P,TWODISP,ENERGY,SET}
    _gather_tri_atom_entry!(nothing, nothing, nothing, fc_out, fc_scale, Epot, rx, ry, rz, q, s6_1, s6_2, perm, nsup,
                            grid_q, grid_d1, grid_d2, box, K1, K2, K3, stencil, bgq_v, bgd1_v, bgd2_v,
                            Val(P), cap, Val(TWODISP), Val(ENERGY), Val(SET), f_scale); return
end

function _gather_tri_posq_fc_kernel!(fc_out, fc_scale::Float32, Epot, posq, s6_1_slot, s6_2_slot,
                                     perm, nsup::CuDeviceVector{Int32},
                                     grid_q, grid_d1, grid_d2, box, K1::Int32, K2::Int32, K3::Int32,
                                     stencil::S, bgq_v::Float64, bgd1_v::Float64, bgd2_v::Float64, bc,
                                     ::Val{P}, cap, ::Val{TWODISP}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,P,TWODISP,ENERGY,SET}
    _gather_tri_posq_entry!(nothing, nothing, nothing, fc_out, fc_scale, Epot, posq, s6_1_slot, s6_2_slot, perm, nsup,
                            grid_q, grid_d1, grid_d2, box, K1, K2, K3, stencil, bgq_v, bgd1_v, bgd2_v, bc,
                            Val(P), cap, Val(TWODISP), Val(ENERGY), Val(SET), f_scale); return
end

function _gather_ad_tri_lines_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6_1, s6_2, order,
                                      grid_q, grid_d1, grid_d2, box, K1::Int32, K2::Int32, K3::Int32,
                                      stencil::S, bgq_v::Float64, bgd1_v::Float64, bgd2_v::Float64,
                                      ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,ENERGY,SET}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    q = _const_ro(q); s6_1 = _const_ro(s6_1); s6_2 = _const_ro(s6_2); order = _const_ro(order)
    grid_q = _const_ro(grid_q); grid_d1 = _const_ro(grid_d1); grid_d2 = _const_ro(grid_d2); box = _const_ro(box)
    T = eltype(grid_q); Tr = eltype(rx); P = _stencil_order(stencil)
    wlane = (threadIdx().x - Int32(1)) & Int32(31)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, Tr, T, wlane)
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x - Int32(1)
    t = tid ÷ Int32(MESH_LANES) + Int32(1); lane = tid % Int32(MESH_LANES)
    active = t <= length(order)
    em_acc = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    @inbounds begin
        i = order[active ? t : Int32(1)]
        qi = active ? T(q[i]) : zero(T); s1i = active ? T(s6_1[i]) : zero(T); s2i = active ? T(s6_2[i]) : zero(T)
        u1, u2, u3 = _mesh_xyz_grid_u(rx[i], ry[i], rz[i], box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T)
        wl, dl, o = _lane_weights(stencil, u1, u2, u3, lane)
        k1 = _window_base(stencil, u1); k2 = _window_base(stencil, u2); k3 = _window_base(stencil, u3)
        w3 = ntuple(k -> _lane_shfl(wl[3], o[3] + Int32(k)), Val(P))
        d3 = ntuple(k -> _lane_shfl(dl[3], o[3] + Int32(k)), Val(P))
        zoff = _zoffsets(K1 * K2, k3, K3, Val(P))
        has_q = qi != zero(T); has_d1 = s1i != zero(T); has_d2 = s2i != zero(T)
        has_any = active && (has_q | has_d1 | has_d2)
        for r in 0:cld(P * P, MESH_LANES) - 1
            l = lane + Int32(r * MESH_LANES)
            j1 = P == 4 ? (l & Int32(3)) : (l % Int32(P))
            j2 = P == 4 ? (l >> Int32(2)) : min(l ÷ Int32(P), Int32(P - 1))
            wx = _lane_shfl(wl[1], o[1] + j1 + Int32(1)); dx = _lane_shfl(dl[1], o[1] + j1 + Int32(1))
            wy = _lane_shfl(wl[2], o[2] + j2 + Int32(1)); dy = _lane_shfl(dl[2], o[2] + j2 + Int32(1))
            if has_any && (P == 4 || l < Int32(P * P))
                base = _wrap_node(k1 + j1, K1) + K1 * _wrap_node(k2 + j2, K2) + Int32(1)
                c = ntuple(Val(P)) do j
                    @inbounds begin
                        idx = base + zoff[j]
                        v = has_q ? qi * grid_q[idx] : zero(qi)
                        v = has_d1 ? muladd(s1i, grid_d1[idx], v) : v
                        has_d2 ? muladd(s2i, grid_d2[idx], v) : v
                    end
                end
                s0 = sum(ntuple(j -> w3[j] * c[j], Val(P))); sz = sum(ntuple(j -> d3[j] * c[j], Val(P)))
                w12 = wx * wy
                ENERGY && (em_acc = muladd(w12, s0, em_acc))
                gz = muladd(w12, sz, gz); gx = muladd(dx * wy, s0, gx); gy = muladd(wx * dy, s0, gy)
            end
        end
        gx = _sum16(gx); gy = _sum16(gy); gz = _sum16(gz); ENERGY && (em_acc = _sum16(em_acc))
        if lane == Int32(0) && active
            _write_tri_gather_out!(fx, fy, fz, Epot, i, qi, s1i, s2i, has_q | has_d1 | has_d2,
                                   gx, gy, gz, em_acc, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz,
                                   bgq_v, bgd1_v, bgd2_v, f_scale, Val(ENERGY), Val(SET), box)
        end
    end
    return
end

function _launch_gather_tri_seq!(fx, fy, fz, Epot, rx, ry, rz, q, s6_1, s6_2, perm, nsup,
                                 grid_q, grid_d1, grid_d2, box, K1::Int32, K2::Int32, K3::Int32,
                                 stencil, bgq_v::Float64, bgd1_v::Float64, bgd2_v::Float64, nsmax::Int,
                                 ::Val{P}, ::Val{ENERGY}, ::Val{SET};
                                 posq=nothing, s6_1_slot=nothing, s6_2_slot=nothing, bc=nothing,
                                 nvox_act::Union{Nothing,Float64}=nothing,
                                 f_scale=nothing, launch::Bool=true, fc_out=nothing, fc_scale::Real=0.0) where {P,ENERGY,SET}
    T = eltype(grid_q)
    N_est = rx !== nothing ? length(rx) : (nsmax * 64)
    mode_t, cap_t = _dual_mode_cap_v15_dev(P, T, N_est, K1, K2, K3, nvox_act; allow_two_tile=true)
    twodisp = mode_t === :two_tile
    cap_i32 = Int32(cap_t)
    shmem = _mesh_tile_shmem_bytes(T, cap_i32, twodisp ? 2 : 1)
    bc_use = (bc !== nothing && length(bc[1]) >= nsmax) ? bc : nothing
    gq = _maybe_cpasync_grid(grid_q, K1); gd1 = _maybe_cpasync_grid(grid_d1, K1); gd2 = _maybe_cpasync_grid(grid_d2, K1)
    if fc_out !== nothing
        fcs = _resolve_fc_scale(fc_out, fc_scale)
        ep_arg = ENERGY ? Epot : nothing
        perm_arg = ENERGY ? perm : nothing
        if posq !== nothing && s6_1_slot !== nothing && s6_2_slot !== nothing
            box_d = _prep_mesh_box(box, T, T)
            k = @cuda launch=false _gather_tri_posq_fc_kernel!(
                fc_out, fcs, ep_arg, posq, s6_1_slot, s6_2_slot, perm_arg, nsup, gq, gd1, gd2,
                box_d, K1, K2, K3, stencil, bgq_v, bgd1_v, bgd2_v, bc_use, Val(P), cap_i32, Val(twodisp), Val(ENERGY), Val(SET), f_scale)
            _configure_mesh_smem!(k, shmem)
            launch && k(fc_out, fcs, ep_arg, posq, s6_1_slot, s6_2_slot, perm_arg, nsup, gq, gd1, gd2,
                        box_d, K1, K2, K3, stencil, bgq_v, bgd1_v, bgd2_v, bc_use, Val(P), cap_i32, Val(twodisp), Val(ENERGY), Val(SET), f_scale;
                        threads=GATHER_SMEM_THREADS, blocks=nsmax, shmem)
        else
            box_d = _prep_mesh_box(box, eltype(rx), T)
            k = @cuda launch=false _gather_tri_fc_kernel!(
                fc_out, fcs, ep_arg, rx, ry, rz, q, s6_1, s6_2, perm, nsup, gq, gd1, gd2,
                box_d, K1, K2, K3, stencil, bgq_v, bgd1_v, bgd2_v, Val(P), cap_i32, Val(twodisp), Val(ENERGY), Val(SET), f_scale)
            _configure_mesh_smem!(k, shmem)
            launch && k(fc_out, fcs, ep_arg, rx, ry, rz, q, s6_1, s6_2, perm, nsup, gq, gd1, gd2,
                        box_d, K1, K2, K3, stencil, bgq_v, bgd1_v, bgd2_v, Val(P), cap_i32, Val(twodisp), Val(ENERGY), Val(SET), f_scale;
                        threads=GATHER_SMEM_THREADS, blocks=nsmax, shmem)
        end
    elseif posq !== nothing && s6_1_slot !== nothing && s6_2_slot !== nothing
        box_d = _prep_mesh_box(box, T, T)
        k = @cuda launch=false _gather_tri_posq_supercluster_kernel!(
            fx, fy, fz, Epot, posq, s6_1_slot, s6_2_slot, perm, nsup, gq, gd1, gd2,
            box_d, K1, K2, K3, stencil, bgq_v, bgd1_v, bgd2_v, bc_use, Val(P), cap_i32, Val(twodisp), Val(ENERGY), Val(SET), f_scale)
        _configure_mesh_smem!(k, shmem)
        launch && k(fx, fy, fz, Epot, posq, s6_1_slot, s6_2_slot, perm, nsup, gq, gd1, gd2,
                    box_d, K1, K2, K3, stencil, bgq_v, bgd1_v, bgd2_v, bc_use, Val(P), cap_i32, Val(twodisp), Val(ENERGY), Val(SET), f_scale;
                    threads=GATHER_SMEM_THREADS, blocks=nsmax, shmem)
    else
        box_d = _prep_mesh_box(box, eltype(rx), T)
        k = @cuda launch=false _gather_tri_seq_supercluster_kernel!(
            fx, fy, fz, Epot, rx, ry, rz, q, s6_1, s6_2, perm, nsup, gq, gd1, gd2,
            box_d, K1, K2, K3, stencil, bgq_v, bgd1_v, bgd2_v, Val(P), cap_i32, Val(twodisp), Val(ENERGY), Val(SET), f_scale)
        _configure_mesh_smem!(k, shmem)
        launch && k(fx, fy, fz, Epot, rx, ry, rz, q, s6_1, s6_2, perm, nsup, gq, gd1, gd2,
                    box_d, K1, K2, K3, stencil, bgq_v, bgd1_v, bgd2_v, Val(P), cap_i32, Val(twodisp), Val(ENERGY), Val(SET), f_scale;
                    threads=GATHER_SMEM_THREADS, blocks=nsmax, shmem)
    end
    return nothing
end

"""
    tri_mesh_gather!(tw::TriMeshWorkspace, sq::ElectrostaticsSolver, sd::DispersionSolver,
                     rx, ry, rz, q, s6_1, s6_2, fx, fy, fz, Epot, Vglobal,
                     compute_energy, order; geom=nothing, set=false, perm=nothing, nsup=nothing,
                     posq=nothing, s6_1_slot=nothing, s6_2_slot=nothing, s6_slot=nothing,
                     bc=nothing, sbh=nothing, f_scale=1, launch=true,
                     fc_out=nothing, fc_scale=0.0)

Gather combined Coulomb + Rank-2 dispersion forces, per-particle energies, and
global virial from `tw` with fused 2-tile dispersion gather, `cp.async.8B`, and
optional direct `fc_out` (`fc_i32`/`fc_i64`) accumulation.
"""
function tri_mesh_gather!(tw::TriMeshWorkspace{T}, sq::ElectrostaticsSolver{T}, sd::DispersionSolver{T},
                          rx, ry, rz, q, s6_1, s6_2, fx, fy, fz, Epot, Vglobal,
                          compute_energy::Bool, order; geom=nothing, set::Bool=false,
                          perm=nothing, nsup=nothing,
                          posq=nothing, s6_1_slot=nothing, s6_2_slot=nothing, s6_slot=nothing,
                          bc=nothing, sbh=nothing, f_scale::Real=1, launch::Bool=true,
                          fc_out=nothing, fc_scale::Real=0.0) where {T}
    N = rx !== nothing ? length(rx) : (perm !== nothing ? length(perm) : (posq !== nothing ? length(posq) : 0))
    N == 0 && return nothing
    K1, K2, K3 = Int32.(tw.mesh)
    Lb = _solver_box(sq, geom, T)
    fs = f_scale == 1 ? nothing : T(f_scale)
    bgq_v = sq.spec.net_charge === :background ? (-Float64(sq.C) * sq.bgcoef * sq.qtotal) : 0.0
    bgd1_v = -sd.zcoef * sd.s6total
    bgd2_v = -sd.sign2 * sd.zcoef * sd.s6_2total
    P = _stencil_order(sq.stencil)
    bc3, sbh3 = _unpack_bc_sbh(bc, sbh)
    s6_1_sl = s6_1_slot === nothing ? s6_slot : s6_1_slot
    nref = perm !== nothing ? length(perm) : (posq !== nothing ? length(posq) : 0)
    use_posq = posq !== nothing && s6_1_sl !== nothing && s6_2_slot !== nothing &&
               eltype(posq) === NTuple{4,T} && eltype(s6_1_sl) === T && eltype(s6_2_slot) === T &&
               (P == 4 || P == 5 || P == 6) && nref >= 64 &&
               length(posq) >= nref && length(s6_1_sl) >= nref && length(s6_2_slot) >= nref
    cap_g = _mesh_max_dyn_cap_int(T, P)
    box_h = _get_triclinic_box(sq) !== nothing ? _get_triclinic_box(sq) : sq.box
    nvox_act = (sq.smem_mesh && sd.smem_mesh && nsup !== nothing && (perm !== nothing || use_posq) && (P == 4 || P == 5 || P == 6)) ?
               _resolve_actual_nvox(sbh3, bc3, nsup, N, box_h, K1, K2, K3, P;
                                    allow_bc_fallback=!_smem_mesh_dense(N, K1, K2, K3, P, cap_g)) : nothing
    fc_smem = fc_out !== nothing && nsup !== nothing && (perm !== nothing || use_posq) && (P == 4 || P == 5 || P == 6)
    fc_out !== nothing && !fc_smem &&
        throw(ArgumentError("Direct fc_out tri_mesh_gather! requires slot data (nsup and perm/posq, P ∈ 4..6)."))
    if fc_smem || (sq.smem_mesh && sd.smem_mesh && nsup !== nothing && (perm !== nothing || use_posq) &&
                   (P == 4 || P == 5 || P == 6) && _smem_mesh_dense_bbox(N, K1, K2, K3, P, cap_g, nvox_act))
        nsmax = nref ÷ 64
        if nsmax > 0
            vP = P == 4 ? Val(4) : (P == 5 ? Val(5) : Val(6))
            _launch_gather_tri_seq!(fx, fy, fz, Epot, rx, ry, rz, q, s6_1, s6_2, perm, nsup,
                tw.grid_q_flat, tw.grid_d1_flat, tw.grid_d2_flat, Lb, K1, K2, K3,
                sq.stencil, bgq_v, bgd1_v, bgd2_v, nsmax, vP, Val(compute_energy), Val(set);
                posq=(use_posq ? posq : nothing),
                s6_1_slot=(use_posq ? s6_1_sl : nothing),
                s6_2_slot=(use_posq ? s6_2_slot : nothing),
                bc=bc3, nvox_act, f_scale=fs, launch, fc_out, fc_scale)
        end
    else
        box_d = _prep_mesh_box(Lb, eltype(rx), T)
        k = @cuda launch=false _gather_ad_tri_lines_kernel!(
            fx, fy, fz, Epot, rx, ry, rz, q, s6_1, s6_2, order,
            tw.grid_q_flat, tw.grid_d1_flat, tw.grid_d2_flat, box_d, K1, K2, K3,
            sq.stencil, bgq_v, bgd1_v, bgd2_v, Val(compute_energy), Val(set), fs)
        launch && k(fx, fy, fz, Epot, rx, ry, rz, q, s6_1, s6_2, order,
            tw.grid_q_flat, tw.grid_d1_flat, tw.grid_d2_flat, box_d, K1, K2, K3,
            sq.stencil, bgq_v, bgd1_v, bgd2_v, Val(compute_energy), Val(set), fs;
            threads=128, blocks=cld(N * MESH_LANES, 128))
    end
    if compute_energy && launch && Vglobal !== nothing
        ubg_q_v = sq.spec.net_charge === :background ? (-Float64(sq.C) * sq.bgcoef * (sq.qtotal^2)) : 0.0
        ubg_d_v = -sd.zcoef * (sd.s6total^2 + sd.sign2 * (sd.s6_2total^2))
        @cuda threads=6 blocks=1 _store_dual_global_virial_kernel!(Vglobal, tw.acc, Lb, ubg_q_v + ubg_d_v)
    end
    return nothing
end
