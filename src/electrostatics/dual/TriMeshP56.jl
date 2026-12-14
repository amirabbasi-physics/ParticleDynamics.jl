# ==============================================================================
#   Rank-2 Tri-Mesh Spread, Spectral Solve, and Transform Launcher (q, s6_1, s6_2)
# ==============================================================================
# Covers Rank-2 SVD C₆ dispersion co-gridded with Coulomb electrostatics for
# P ∈ {4, 5, 6} (64 threads/block = 2 warps, tpa1):
#   - Dynamic SMEM tiering up to 4096 F32 / 2048 F64 (16 KiB) + odd-stride
#     bank-conflict padding (`_spread_pad_x`).
#   - Fused 2-tile `(d1, d2)` dispersion pass when `TWODISP=true` (evaluates
#     dispersion weights ONCE, spreads `(s6_1, s6_2)` into `(tile1, tile2)`,
#     and flushes both grids in one fused cursor loop).
#   - Single trailing cold global fallback evaluating weights ONCE for all 3
#     fields (`0 B` spill, low register count).
#   - Zero-VRAM `NegatedTable` unlocks 3-channel `CompactFFT`/`SmallMeshFFT`
#     (`Val(3)`) with `virial`, `triclinic`, `concurrent`, `:pre_solve`/`:post_solve`.

@inline function _warp_tri_dr_step(qm::Float32, qmn::Float32, d1m::Float32, d1mn::Float32,
                                   d2m::Float32, d2mn::Float32, off::UInt32)
    return max(qm,  shfl_down_sync(0xffffffff, qm,  off)), min(qmn,  shfl_down_sync(0xffffffff, qmn,  off)),
           max(d1m, shfl_down_sync(0xffffffff, d1m, off)), min(d1mn, shfl_down_sync(0xffffffff, d1mn, off)),
           max(d2m, shfl_down_sync(0xffffffff, d2m, off)), min(d2mn, shfl_down_sync(0xffffffff, d2mn, off))
end

@inline function _smem_tri_tpa1_bbox(b1::Int32, b2::Int32, b3::Int32, ref1::Int32, ref2::Int32, ref3::Int32,
                                     has_q::Bool, has_d1::Bool, has_d2::Bool, K1::Int32, K2::Int32, K3::Int32,
                                     P::Int32, lane::Int32, warp_id::Int32,
                                     qm::Float32, qmn::Float32, d1m::Float32, d1mn::Float32,
                                     d2m::Float32, d2mn::Float32, ::Val{DO_DR}) where {DO_DR}
    has_d = has_d1 | has_d2; active = has_q | has_d
    d1 = active ? _mic_idx(b1, ref1, K1) : Int32(0)
    d2 = active ? _mic_idx(b2, ref2, K2) : Int32(0)
    d3 = active ? _mic_idx(b3, ref3, K3) : Int32(0)
    mn1 = active ? d1 : _BBOX_INF; mx1 = active ? d1 : -_BBOX_INF
    mn2 = active ? d2 : _BBOX_INF; mx2 = active ? d2 : -_BBOX_INF
    mn3 = active ? d3 : _BBOX_INF; mx3 = active ? d3 : -_BBOX_INF
    mask_d = vote_ballot_sync(0xffffffff, has_d)
    w_nd = count_ones(mask_d) % Int32
    lane_off_d = count_ones(mask_d & ((UInt32(1) << (lane % UInt32)) - UInt32(1))) % Int32
    wmeta = (w_nd << Int32(3)) | (vote_any_sync(0xffffffff, has_q) ? Int32(1) : Int32(0)) |
            (vote_any_sync(0xffffffff, has_d1) ? Int32(2) : Int32(0)) |
            (vote_any_sync(0xffffffff, has_d2) ? Int32(4) : Int32(0))
    for off in (UInt32(16), UInt32(8), UInt32(4), UInt32(2), UInt32(1))
        mn1 = min(mn1, shfl_down_sync(0xffffffff, mn1, off)); mx1 = max(mx1, shfl_down_sync(0xffffffff, mx1, off))
        mn2 = min(mn2, shfl_down_sync(0xffffffff, mn2, off)); mx2 = max(mx2, shfl_down_sync(0xffffffff, mx2, off))
        mn3 = min(mn3, shfl_down_sync(0xffffffff, mn3, off)); mx3 = max(mx3, shfl_down_sync(0xffffffff, mx3, off))
        DO_DR && ((qm, qmn, d1m, d1mn, d2m, d2mn) = _warp_tri_dr_step(qm, qmn, d1m, d1mn, d2m, d2mn, off))
    end
    sbb = CuStaticSharedArray(Int32, (7, 2))
    sqm = DO_DR ? CuStaticSharedArray(Float32, (6, 2)) : nothing
    if lane == Int32(0)
        w = warp_id + Int32(1)
        @inbounds begin
            sbb[1, w] = mn1; sbb[2, w] = mx1; sbb[3, w] = mn2; sbb[4, w] = mx2
            sbb[5, w] = mn3; sbb[6, w] = mx3; sbb[7, w] = wmeta
            if DO_DR
                sqm[1, w] = qm; sqm[2, w] = qmn; sqm[3, w] = d1m; sqm[4, w] = d1mn; sqm[5, w] = d2m; sqm[6, w] = d2mn
            end
        end
    end
    sync_threads()
    @inbounds begin
        dmin1 = min(sbb[1, 1], sbb[1, 2]); dmax1 = max(sbb[2, 1], sbb[2, 2])
        dmin2 = min(sbb[3, 1], sbb[3, 2]); dmax2 = max(sbb[4, 1], sbb[4, 2])
        dmin3 = min(sbb[5, 1], sbb[5, 2]); dmax3 = max(sbb[6, 1], sbb[6, 2])
        m0 = sbb[7, 1]; m1 = sbb[7, 2]; nd0 = m0 >> Int32(3); nd = nd0 + (m1 >> Int32(3)); mf = m0 | m1
        bq = (mf & Int32(1)) != Int32(0); bd1 = (mf & Int32(2)) != Int32(0); bd2 = (mf & Int32(4)) != Int32(0)
        d_idx = (warp_id == Int32(0) ? Int32(0) : nd0) + lane_off_d + Int32(1)
        qmax  = DO_DR ? max(sqm[1, 1], sqm[1, 2]) : 1.0f0; qmin  = DO_DR ? min(sqm[2, 1], sqm[2, 2]) : 1.0f0
        d1max = DO_DR ? max(sqm[3, 1], sqm[3, 2]) : 1.0f0; d1min = DO_DR ? min(sqm[4, 1], sqm[4, 2]) : 1.0f0
        d2max = DO_DR ? max(sqm[5, 1], sqm[5, 2]) : 1.0f0; d2min = DO_DR ? min(sqm[6, 1], sqm[6, 2]) : 1.0f0
    end
    nx = (dmax1 - dmin1) + P; ny = (dmax2 - dmin2) + P; nz = (dmax3 - dmin3) + P
    return d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, Int64(nx) * Int64(ny) * Int64(nz),
           bq, bd1, bd2, nd, d_idx, qmax, qmin, d1max, d1min, d2max, d2min
end

# Fused 2-tile xy-plane spread: computes `w123 = w1[k1] * w2[k2] * w3k` ONCE for `(tile1, tile2)`.
function _gen_spread_xy_plane_2(P::Int, i32_quant::Bool)
    ex = Expr(:block, Expr(:meta, :inline))
    for k2 in 1:P
        push!(ex.args, :(b23 = bz + yoff[$k2]), :(w23 = w2[$k2] * w3k))
        for k1 in 1:P
            v1 = i32_quant ? :(_f32_to_i32_rn(s1v * w123)) : :(s1v * w123)
            v2 = i32_quant ? :(_f32_to_i32_rn(s2v * w123)) : :(s2v * w123)
            push!(ex.args,
                  :(off = b23 + xoff[$k1]),
                  :(w123 = w1[$k1] * w23),
                  :(has1 && (Definitions.@red tile1[off] += $v1)),
                  :(has2 && (Definitions.@red tile2[off] += $v2)))
        end
    end
    push!(ex.args, :(return nothing))
    return ex
end

@generated _spread_xy_plane_2_i32!(tile1, tile2, bz::Int32, s1v::Float32, s2v::Float32,
                                   has1::Bool, has2::Bool, w1::NTuple{P,Float32}, xoff::NTuple{P,Int32},
                                   w2::NTuple{P,Float32}, yoff::NTuple{P,Int32}, w3k::Float32) where {P} =
    _gen_spread_xy_plane_2(P, true)

@generated _spread_xy_plane_2_fp!(tile1, tile2, bz::Int32, s1v::T, s2v::T,
                                  has1::Bool, has2::Bool, w1::NTuple{P,T}, xoff::NTuple{P,Int32},
                                  w2::NTuple{P,T}, yoff::NTuple{P,Int32}, w3k::T) where {P,T} =
    _gen_spread_xy_plane_2(P, false)

@inline function _spread_tile_2_full!(tile1, tile2, base0::Int32, nx_s::Int32, nxy_s::Int32,
                                      s1v::T, s2v::T, has1::Bool, has2::Bool,
                                      w1::NTuple{P,T}, w2::NTuple{P,T}, w3::NTuple{P,T},
                                      lane::Int32, ::Val{P}) where {P,T}
    w1_r, xoff, w2_r, yoff = _rot_lane_xy(Val(P), lane, nx_s, w1, w2)
    w3_r, zoff = _rot_z(Val(P), lane, nxy_s, w3)
    for k3 in Int32(0):Int32(P - 1)
        bz = base0 + _tsel(zoff, k3)
        w3k = _tsel(w3_r, k3)
        if T === Float32
            _spread_xy_plane_2_i32!(tile1, tile2, bz, s1v, s2v, has1, has2, w1_r, xoff, w2_r, yoff, w3k)
        else
            _spread_xy_plane_2_fp!(tile1, tile2, bz, s1v, s2v, has1, has2, w1_r, xoff, w2_r, yoff, w3k)
        end
    end
    return nothing
end

@inline function _spread_tile_2_half!(tile1, tile2, base0::Int32, nx_s::Int32, nxy_s::Int32,
                                      s1v::T, s2v::T, has1::Bool, has2::Bool,
                                      w1::NTuple{P,T}, w2::NTuple{P,T}, w3::NTuple{P,T},
                                      lane::Int32, sub::Int32, ::Val{P}) where {P,T}
    w1_r, xoff, w2_r, yoff = _rot_lane_xy(Val(P), lane, nx_s, w1, w2)
    half = Int32((P + 1) ÷ 2)
    k3_lo = ifelse(sub == Int32(0), Int32(0), half)
    k3_hi = ifelse(sub == Int32(0), half - Int32(1), Int32(P - 1))
    bz = base0 + k3_lo * nxy_s
    k3 = k3_lo
    while k3 <= k3_hi
        w3k = _tsel(w3, k3)
        if T === Float32
            _spread_xy_plane_2_i32!(tile1, tile2, bz, s1v, s2v, has1, has2, w1_r, xoff, w2_r, yoff, w3k)
        else
            _spread_xy_plane_2_fp!(tile1, tile2, bz, s1v, s2v, has1, has2, w1_r, xoff, w2_r, yoff, w3k)
        end
        bz += nxy_s; k3 += Int32(1)
    end
    return nothing
end

# Single-tile SMEM dispersion pass (zero inline global fallback -> keeps register count low).
@inline function _spread_tri_disp_pass!(grid_c, tile, d_base, d_sc, d_t1, d_t2, d_t3,
                                        base0::Int32, t1::T, t2::T, t3::T, sc_i::T, has_c::Bool,
                                        ref1::Int32, ref2::Int32, ref3::Int32, dmin1::Int32, dmin2::Int32, dmin3::Int32,
                                        nx::Int32, ny::Int32, nz::Int32, nx_s::Int32, nxy_s::Int32, nvox_s::Int32,
                                        K1::Int32, K2::Int32, K3::Int32, stencil, tid0::Int32, lane::Int32, nd::Int32,
                                        compact_d::Bool, cmax::Float32, ::Val{P}) where {T,P}
    _smem_zero_tile!(tile, nvox_s, tid0, Val(SPREAD_P4_SINGLE_SMEM_THREADS), Val(true))
    sync_threads()
    scale_c = T === Float32 ? (16777216.0f0 / cmax) : one(T)
    if compact_d
        k = (tid0 >> Int32(1)) + Int32(1); sub = tid0 & Int32(1)
        if k <= nd
            @inbounds (db = d_base[k]; dsc = d_sc[k]; dt1 = d_t1[k]; dt2 = d_t2[k]; dt3 = d_t3[k])
            if dsc != zero(T)
                dw1 = _weights_tpa1(stencil, dt1); dw2 = _weights_tpa1(stencil, dt2); dw3 = _weights_tpa1(stencil, dt3)
                _spread_tile_half!(tile, db, nx_s, nxy_s, T === Float32 ? (dsc * scale_c) : dsc, dw1, dw2, dw3, lane, sub, Val(P))
            end
        end
    elseif has_c
        dw1 = _weights_tpa1(stencil, t1); dw2 = _weights_tpa1(stencil, t2); dw3 = _weights_tpa1(stencil, t3)
        _spread_tile_full!(tile, base0, nx_s, nxy_s, T === Float32 ? (sc_i * scale_c) : sc_i, dw1, dw2, dw3, lane, Val(P))
    end
    sync_threads()
    _smem_flush_tile!(grid_c, tile, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nxy_s, nvox_s,
                      K1, K2, K3, tid0, T === Float32 ? (cmax * 5.9604645f-8) : 1.0f0,
                      Val(SPREAD_P4_SINGLE_SMEM_THREADS), Val(T === Float32), nx_s)
    return nothing
end

# Fused 2-tile SMEM dispersion pass for `(d1, d2)`: evaluates weights ONCE, flushes both grids together.
@inline function _spread_tri_disp_2tile!(grid_d1, grid_d2, tile1, tile2, d_base, d_s1, d_s2, d_t1, d_t2, d_t3,
                                         base0::Int32, t1::T, t2::T, t3::T, s1i::T, s2i::T, has_d1::Bool, has_d2::Bool,
                                         ref1::Int32, ref2::Int32, ref3::Int32, dmin1::Int32, dmin2::Int32, dmin3::Int32,
                                         nx::Int32, ny::Int32, nz::Int32, nx_s::Int32, nxy_s::Int32, nvox_s::Int32,
                                         K1::Int32, K2::Int32, K3::Int32, stencil, tid0::Int32, lane::Int32, nd::Int32,
                                         compact_d::Bool, d1max::Float32, d2max::Float32, ::Val{P}) where {T,P}
    _smem_zero_dual_tile!(tile1, tile2, nvox_s, tid0, Val(SPREAD_P4_SINGLE_SMEM_THREADS), Val(true))
    sync_threads()
    sc1 = T === Float32 ? (16777216.0f0 / d1max) : one(T)
    sc2 = T === Float32 ? (16777216.0f0 / d2max) : one(T)
    if compact_d
        k = (tid0 >> Int32(1)) + Int32(1); sub = tid0 & Int32(1)
        if k <= nd
            @inbounds (db = d_base[k]; ds1 = d_s1[k]; ds2 = d_s2[k]; dt1 = d_t1[k]; dt2 = d_t2[k]; dt3 = d_t3[k])
            h1 = ds1 != zero(T); h2 = ds2 != zero(T)
            if h1 | h2
                dw1 = _weights_tpa1(stencil, dt1); dw2 = _weights_tpa1(stencil, dt2); dw3 = _weights_tpa1(stencil, dt3)
                _spread_tile_2_half!(tile1, tile2, db, nx_s, nxy_s,
                                     T === Float32 ? (ds1 * sc1) : ds1, T === Float32 ? (ds2 * sc2) : ds2,
                                     h1, h2, dw1, dw2, dw3, lane, sub, Val(P))
            end
        end
    elseif has_d1 | has_d2
        dw1 = _weights_tpa1(stencil, t1); dw2 = _weights_tpa1(stencil, t2); dw3 = _weights_tpa1(stencil, t3)
        _spread_tile_2_full!(tile1, tile2, base0, nx_s, nxy_s,
                             T === Float32 ? (s1i * sc1) : s1i, T === Float32 ? (s2i * sc2) : s2i,
                             has_d1, has_d2, dw1, dw2, dw3, lane, Val(P))
    end
    sync_threads()
    _smem_flush_dual_tile!(grid_d1, grid_d2, tile1, tile2, ref1, ref2, ref3, dmin1, dmin2, dmin3,
                           nx, ny, nz, nxy_s, nvox_s, K1, K2, K3, tid0,
                           T === Float32 ? (d1max * 5.9604645f-8) : 1.0f0,
                           T === Float32 ? (d2max * 5.9604645f-8) : 1.0f0,
                           Val(SPREAD_P4_SINGLE_SMEM_THREADS), Val(T === Float32), nx_s)
    return nothing
end

# Single trailing cold global fallback for all 3 fields (evaluates weights ONCE, compact loops -> low regs).
@inline function _spread_tri_glob_any!(grid_q, grid_d1, grid_d2, b1::Int32, b2::Int32, b3::Int32,
                                       K1::Int32, K2::Int32, K3::Int32,
                                       qv::T, s1v::T, s2v::T,
                                       w1::NTuple{P,T}, w2::NTuple{P,T}, w3::NTuple{P,T}) where {P,T}
    k1k2 = K1 * K2
    hq = qv != zero(T); h1 = s1v != zero(T); h2 = s2v != zero(T)
    for k3 in Int32(0):Int32(P - 1)
        zk = k1k2 * _wrap_node(b3 + k3, K3) + Int32(1)
        w3k = _tsel(w3, k3)
        for k2 in Int32(0):Int32(P - 1)
            yz = zk + K1 * _wrap_node(b2 + k2, K2)
            w23 = _tsel(w2, k2) * w3k
            for k1 in Int32(0):Int32(P - 1)
                idx = yz + _wrap_node(b1 + k1, K1)
                w123 = _tsel(w1, k1) * w23
                hq && (Definitions.@red grid_q[idx] += qv * w123)
                h1 && (Definitions.@red grid_d1[idx] += s1v * w123)
                h2 && (Definitions.@red grid_d2[idx] += s2v * w123)
            end
        end
    end
    return nothing
end

@inline function _spread_tri_body!(grid_q, grid_d1, grid_d2, xi::Tr, yi::Tr, zi::Tr, qi::T, s1i::T, s2i::T,
                                   has_q::Bool, has_d1::Bool, has_d2::Bool, box,
                                   inv_Lx_r::Tr, inv_Ly_r::Tr, inv_Lz_r::Tr,
                                   inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                   K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                   S_id::Int32, tid0::Int32, warp_id::Int32, lane::Int32, bc,
                                   ::Val{P}, cap, ::Val{TWODISP}) where {Tr,T,S,P,TWODISP}
    ElemT = T === Float32 ? Int32 : T
    tile1, tile2 = TWODISP ? _mesh_smem_2tiles(ElemT, cap) : (_mesh_smem_tile(ElemT, cap), nothing)
    cap_i32 = _cap_i32(cap)
    d_base = CuStaticSharedArray(Int32, 64)
    d_s1 = CuStaticSharedArray(T, 64); d_s2 = CuStaticSharedArray(T, 64)
    d_t1 = CuStaticSharedArray(T, 64); d_t2 = CuStaticSharedArray(T, 64); d_t3 = CuStaticSharedArray(T, 64)
    has_d = has_d1 | has_d2; active = has_q | has_d
    b1, t1, b2, t2, b3, t3 = active ? _mesh_xyz_cells(stencil, xi, yi, zi, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T) :
                                      (Int32(0), zero(T), Int32(0), zero(T), Int32(0), zero(T))
    ref1, ref2, ref3 = _smem_ref_or_pick_box(bc, b1, b2, b3, active, box, inv_Lx, inv_Ly, inv_Lz,
                                             K1, K2, K3, stencil, S_id, lane, warp_id, Val(2))
    ref1 < Int32(0) && return nothing
    qm  = (T === Float32 && has_q)  ? abs(Float32(qi))  : 0.0f0; qmn  = (T === Float32 && has_q)  ? qm  : _DR_MIN_SENTINEL
    d1m = (T === Float32 && has_d1) ? abs(Float32(s1i)) : 0.0f0; d1mn = (T === Float32 && has_d1) ? d1m : _DR_MIN_SENTINEL
    d2m = (T === Float32 && has_d2) ? abs(Float32(s2i)) : 0.0f0; d2mn = (T === Float32 && has_d2) ? d2m : _DR_MIN_SENTINEL
    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, bq, bd1, bd2, nd, d_idx,
        qmax, qmin, d1max, d1min, d2max, d2min = _smem_tri_tpa1_bbox(
            b1, b2, b3, ref1, ref2, ref3, has_q, has_d1, has_d2, K1, K2, K3,
            Int32(P), lane, warp_id, qm, qmn, d1m, d1mn, d2m, d2mn, Val(T === Float32))
    !(bq | bd1 | bd2) && return nothing
    tile_fits = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(cap_i32))
    nx_s, nxy_s, nvox_s = tile_fits ? _spread_pad_x(nx, ny, nz, K1, cap_i32) : (nx, nx * ny, unsafe_trunc(Int32, nvox64))
    base0 = (d1 - dmin1) + nx_s * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
    q_smem  = tile_fits & (T === Float32 ? _smem_i32_scale_ok(qmax, qmin)   : true)
    d1_smem = tile_fits & (T === Float32 ? _smem_i32_scale_ok(d1max, d1min) : true)
    d2_smem = tile_fits & (T === Float32 ? _smem_i32_scale_ok(d2max, d2min) : true)
    compact_d = (bd1 | bd2) & (nd <= Int32(32)) & (d1_smem | d2_smem)
    if compact_d & has_d
        @inbounds (d_base[d_idx] = base0; d_s1[d_idx] = s1i; d_s2[d_idx] = s2i; d_t1[d_idx] = t1; d_t2[d_idx] = t2; d_t3[d_idx] = t3)
    end
    did_smem = false
    if bq & q_smem
        _smem_zero_tile!(tile1, nvox_s, tid0, Val(SPREAD_P4_SINGLE_SMEM_THREADS), Val(true))
        w1 = _weights_tpa1(stencil, t1); w2 = _weights_tpa1(stencil, t2); w3 = _weights_tpa1(stencil, t3)
        sync_threads()
        has_q && _spread_tile_full!(tile1, base0, nx_s, nxy_s, T === Float32 ? (qi * (16777216.0f0 / qmax)) : qi, w1, w2, w3, lane, Val(P))
        sync_threads()
        _smem_flush_tile!(grid_q, tile1, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nxy_s, nvox_s,
                          K1, K2, K3, tid0, T === Float32 ? (qmax * 5.9604645f-8) : 1.0f0,
                          Val(SPREAD_P4_SINGLE_SMEM_THREADS), Val(T === Float32), nx_s)
        did_smem = true
    end
    if TWODISP && (bd1 & bd2 & d1_smem & d2_smem)
        did_smem && sync_threads()
        _spread_tri_disp_2tile!(grid_d1, grid_d2, tile1, tile2, d_base, d_s1, d_s2, d_t1, d_t2, d_t3,
                                base0, t1, t2, t3, s1i, s2i, has_d1, has_d2,
                                ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nx_s, nxy_s, nvox_s,
                                K1, K2, K3, stencil, tid0, lane, nd, compact_d, d1max, d2max, Val(P))
    else
        if bd1 & d1_smem
            did_smem && sync_threads()
            _spread_tri_disp_pass!(grid_d1, tile1, d_base, d_s1, d_t1, d_t2, d_t3, base0, t1, t2, t3, s1i, has_d1,
                                   ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nx_s, nxy_s, nvox_s,
                                   K1, K2, K3, stencil, tid0, lane, nd, compact_d, d1max, Val(P))
            did_smem = true
        end
        if bd2 & d2_smem
            did_smem && sync_threads()
            _spread_tri_disp_pass!(grid_d2, tile1, d_base, d_s2, d_t1, d_t2, d_t3, base0, t1, t2, t3, s2i, has_d2,
                                   ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nx_s, nxy_s, nvox_s,
                                   K1, K2, K3, stencil, tid0, lane, nd, compact_d, d2max, Val(P))
        end
    end
    gq_f = has_q & !q_smem; gd1_f = has_d1 & !d1_smem; gd2_f = has_d2 & !d2_smem
    if gq_f | gd1_f | gd2_f
        w1 = _weights_tpa1(stencil, t1); w2 = _weights_tpa1(stencil, t2); w3 = _weights_tpa1(stencil, t3)
        _spread_tri_glob_any!(grid_q, grid_d1, grid_d2, b1, b2, b3, K1, K2, K3,
                              gq_f ? qi : zero(T), gd1_f ? s1i : zero(T), gd2_f ? s2i : zero(T), w1, w2, w3)
    end
    return nothing
end

function _spread_tri_seq_supercluster_kernel!(grid_q, grid_d1, grid_d2, rx, ry, rz, q, s6_1, s6_2,
                                              perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                              box, K1::Int32, K2::Int32, K3::Int32,
                                              stencil::S, ::Val{P}, cap, ::Val{TWODISP}) where {S,P,TWODISP}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    q = _const_ro(q); s6_1 = _const_ro(s6_1); s6_2 = _const_ro(s6_2)
    perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return
    T = eltype(grid_q); Tr = eltype(rx)
    tid0 = threadIdx().x - Int32(1); warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, Tr, T, lane)
    @inbounds i = perm[(S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)]
    xi = zero(Tr); yi = zero(Tr); zi = zero(Tr); qi = zero(T); s1i = zero(T); s2i = zero(T)
    i != Int32(0) && (@inbounds (xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = T(q[i]); s1i = T(s6_1[i]); s2i = T(s6_2[i])))
    has_q = (i != Int32(0)) & (qi != zero(T))
    has_d1 = (i != Int32(0)) & (s1i != zero(T)); has_d2 = (i != Int32(0)) & (s2i != zero(T))
    _spread_tri_body!(grid_q, grid_d1, grid_d2, xi, yi, zi, qi, s1i, s2i, has_q, has_d1, has_d2, box,
                      inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil,
                      S_id, tid0, warp_id, lane, nothing, Val(P), cap, Val(TWODISP))
    return
end
function _spread_tri_seq_supercluster_kernel!(grid_q, grid_d1, grid_d2, rx, ry, rz, q, s6_1, s6_2,
                                              perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                              box, K1::Int32, K2::Int32, K3::Int32,
                                              stencil::S, ::Val{P}, cap) where {S,P}
    _spread_tri_seq_supercluster_kernel!(grid_q, grid_d1, grid_d2, rx, ry, rz, q, s6_1, s6_2,
                                         perm, nsup, box, K1, K2, K3, stencil, Val(P), cap, Val(false)); return
end

function _spread_tri_posq_supercluster_kernel!(grid_q, grid_d1, grid_d2, posq, s6_1_slot, s6_2_slot,
                                               nsup::CuDeviceVector{Int32}, box, K1::Int32, K2::Int32, K3::Int32,
                                               stencil::S, bc, ::Val{P}, cap, ::Val{TWODISP}) where {S,P,TWODISP}
    s6_1_slot = _const_ro(s6_1_slot); s6_2_slot = _const_ro(s6_2_slot)
    nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return
    tid0 = threadIdx().x - Int32(1); warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    xi, yi, zi, qi = _ldg_posq(posq, slot)
    @inbounds (s1i = s6_1_slot[slot]; s2i = s6_2_slot[slot])
    T = typeof(xi)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, T, T, lane)
    live = isfinite(xi)
    has_q = live & (qi != zero(T)); has_d1 = live & (s1i != zero(T)); has_d2 = live & (s2i != zero(T))
    _spread_tri_body!(grid_q, grid_d1, grid_d2, xi, yi, zi, qi, s1i, s2i, has_q, has_d1, has_d2, box,
                      inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil,
                      S_id, tid0, warp_id, lane, bc, Val(P), cap, Val(TWODISP))
    return
end

function _spread_tri_lines_kernel!(grid_q, grid_d1, grid_d2, rx, ry, rz, q, s6_1, s6_2, order,
                                   box, K1::Int32, K2::Int32, K3::Int32, stencil::S) where {S}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    q = _const_ro(q); s6_1 = _const_ro(s6_1); s6_2 = _const_ro(s6_2); order = _const_ro(order); box = _const_ro(box)
    T = eltype(grid_q); Tr = eltype(rx); P = _stencil_order(stencil)
    wlane = (threadIdx().x - Int32(1)) & Int32(31)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, _, _, _ = _mesh_box_inv_warp(box, Tr, T, wlane)
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x - Int32(1)
    t = tid ÷ Int32(MESH_LANES) + Int32(1); lane = tid % Int32(MESH_LANES)
    active = t <= length(order)
    @inbounds begin
        i = order[active ? t : Int32(1)]
        qi = active ? T(q[i]) : zero(T); s1i = active ? T(s6_1[i]) : zero(T); s2i = active ? T(s6_2[i]) : zero(T)
        u1, u2, u3 = _mesh_xyz_grid_u(rx[i], ry[i], rz[i], box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T)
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
                base = _wrap_node(k1 + j1, K1) + K1 * _wrap_node(k2 + j2, K2) + Int32(1); wxy = wx * wy
                qi  != zero(T) && _zspread_off!(grid_q,  base, zoff, qi  * wxy, w3)
                s1i != zero(T) && _zspread_off!(grid_d1, base, zoff, s1i * wxy, w3)
                s2i != zero(T) && _zspread_off!(grid_d2, base, zoff, s2i * wxy, w3)
            end
        end
    end
    return
end

function _solve_tri_kernel!(spec_q, spec_d1, spec_d2, G_q, Vc_q, G_d, Vc_d, sign2::Float64,
                            acc::CuDeviceVector{Float64}, K1::Int32, K2::Int32, K3::Int32, ::Val{ENERGY}) where {ENERGY}
    G_q = _const_ro(G_q); Vc_q = _const_ro(Vc_q); G_d = _const_ro(G_d); Vc_d = _const_ro(Vc_d)
    s2T = eltype(G_q)(sign2)
    K1h = (K1 >> Int32(1)) + Int32(1); K2h = (K2 >> Int32(1)) + Int32(1); nmodes = K1h * K2 * K3
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    e = 0.0; v1 = 0.0; v2 = 0.0; v3 = 0.0; v4 = 0.0; v5 = 0.0; v6 = 0.0
    if idx <= nmodes
        @inbounds begin
            zq = spec_q[idx]; zd1 = spec_d1[idx]; zd2 = spec_d2[idx]
            z0u = reinterpret(UInt32, idx - Int32(1)); k1hu = reinterpret(UInt32, K1h); k2u = reinterpret(UInt32, K2)
            m1 = reinterpret(Int32, Base.urem_int(z0u, k1hu)); restu = Base.udiv_int(z0u, k1hu)
            m2 = reinterpret(Int32, Base.urem_int(restu, k2u)); m3 = reinterpret(Int32, Base.udiv_int(restu, k2u))
            neg2 = m2 > (K2 >> Int32(1)); neg3 = m3 > (K3 >> Int32(1))
            oct = m1 + K1h * ((neg2 ? (K2 - m2) : m2) + K2h * (neg3 ? (K3 - m3) : m3)) + Int32(1)
            Gmq = G_q[oct]; Gmd = G_d[oct]
            if ENERGY
                w = (m1 == Int32(0)) | (iseven(K1) & (m1 == (K1 >> Int32(1)))) ? 0.5 : 1.0
                aq = w * Float64(abs2(zq)); ad = w * (Float64(abs2(zd1)) + sign2 * Float64(abs2(zd2)))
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
            spec_q[idx] = zq * Gmq; spec_d1[idx] = zd1 * Gmd; spec_d2[idx] = zd2 * (s2T * Gmd)
        end
    end
    ENERGY && _block_accumulate7!(acc, (e, v1, v2, v3, v4, v5, v6))
    return
end

function _solve_tri_triclinic_kernel!(spec_q, spec_d1, spec_d2, G_q, Vc_q, G_d, Vc_d, sign2::Float64,
                                      acc::CuDeviceVector{Float64}, K1::Int32, K2::Int32, K3::Int32,
                                      ::Val{ENERGY}, ::Val{VIRIAL}) where {ENERGY,VIRIAL}
    G_q = _const_ro(G_q); Vc_q = _const_ro(Vc_q); G_d = _const_ro(G_d); Vc_d = _const_ro(Vc_d)
    s2T = eltype(G_q)(sign2)
    K1h = (K1 >> Int32(1)) + Int32(1); nmodes = K1h * K2 * K3
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    e = 0.0; v1 = 0.0; v2 = 0.0; v3 = 0.0; v4 = 0.0; v5 = 0.0; v6 = 0.0
    if idx <= nmodes
        @inbounds begin
            zq = spec_q[idx]; zd1 = spec_d1[idx]; zd2 = spec_d2[idx]
            Gmq = G_q[idx]; Gmd = G_d[idx]
            if ENERGY
                m1 = reinterpret(Int32, Base.urem_int(reinterpret(UInt32, idx - Int32(1)), reinterpret(UInt32, K1h)))
                w = (m1 == Int32(0)) | (iseven(K1) & (m1 == (K1 >> Int32(1)))) ? 0.5 : 1.0
                aq = w * Float64(abs2(zq)); ad = w * (Float64(abs2(zd1)) + sign2 * Float64(abs2(zd2)))
                e = aq * Float64(Gmq) + ad * Float64(Gmd)
                if VIRIAL
                    v1 = aq * Float64(Vc_q[1, idx]) + ad * Float64(Vc_d[1, idx])
                    v2 = aq * Float64(Vc_q[2, idx]) + ad * Float64(Vc_d[2, idx])
                    v3 = aq * Float64(Vc_q[3, idx]) + ad * Float64(Vc_d[3, idx])
                    v4 = aq * Float64(Vc_q[4, idx]) + ad * Float64(Vc_d[4, idx])
                    v5 = aq * Float64(Vc_q[5, idx]) + ad * Float64(Vc_d[5, idx])
                    v6 = aq * Float64(Vc_q[6, idx]) + ad * Float64(Vc_d[6, idx])
                end
            end
            spec_q[idx] = zq * Gmq; spec_d1[idx] = zd1 * Gmd; spec_d2[idx] = zd2 * (s2T * Gmd)
        end
    end
    if ENERGY
        VIRIAL ? _block_accumulate7!(acc, (e, v1, v2, v3, v4, v5, v6)) : _block_accumulate1!(acc, e)
    end
    return
end

function _launch_spread_tri_seq!(grid_q, grid_d1, grid_d2, rx, ry, rz, q, s6_1, s6_2, perm, nsup, box,
                                 K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int, ::Val{P};
                                 posq=nothing, s6_1_slot=nothing, s6_2_slot=nothing, bc=nothing,
                                 nvox_act::Union{Nothing,Float64}=nothing) where {P}
    T = eltype(grid_q)
    N_est = rx !== nothing ? length(rx) : (nsmax * 64)
    mode_t, cap_t = _dual_mode_cap_v15_dev(P, T, N_est, K1, K2, K3, nvox_act; allow_two_tile=true)
    twodisp = mode_t === :two_tile
    cap_i32 = Int32(cap_t)
    shmem = _mesh_tile_shmem_bytes(T, cap_i32, twodisp ? 2 : 1)
    bc_use = (bc !== nothing && length(bc[1]) >= nsmax) ? bc : nothing
    if posq !== nothing && s6_1_slot !== nothing && s6_2_slot !== nothing
        box_d = _prep_mesh_box(box, T, T)
        k = @cuda launch=false _spread_tri_posq_supercluster_kernel!(
            grid_q, grid_d1, grid_d2, posq, s6_1_slot, s6_2_slot, nsup, box_d, K1, K2, K3, stencil, bc_use, Val(P), cap_i32, Val(twodisp))
        _configure_mesh_smem!(k, shmem)
        k(grid_q, grid_d1, grid_d2, posq, s6_1_slot, s6_2_slot, nsup, box_d, K1, K2, K3, stencil, bc_use, Val(P), cap_i32, Val(twodisp);
          threads=SPREAD_P4_SINGLE_SMEM_THREADS, blocks=nsmax, shmem)
    else
        box_d = _prep_mesh_box(box, eltype(rx), T)
        k = @cuda launch=false _spread_tri_seq_supercluster_kernel!(
            grid_q, grid_d1, grid_d2, rx, ry, rz, q, s6_1, s6_2, perm, nsup, box_d, K1, K2, K3, stencil, Val(P), cap_i32, Val(twodisp))
        _configure_mesh_smem!(k, shmem)
        k(grid_q, grid_d1, grid_d2, rx, ry, rz, q, s6_1, s6_2, perm, nsup, box_d, K1, K2, K3, stencil, Val(P), cap_i32, Val(twodisp);
          threads=SPREAD_P4_SINGLE_SMEM_THREADS, blocks=nsmax, shmem)
    end
    return nothing
end

"""
    tri_mesh_transform!(tw::TriMeshWorkspace, sq::ElectrostaticsSolver, sd::DispersionSolver,
                        rx, ry, rz, q, s6_1, s6_2, compute_energy, order;
                        geom=nothing, part=:all, perm=nothing, nsup=nothing,
                        virial=compute_energy, posq=nothing, s6_1_slot=nothing,
                        s6_2_slot=nothing, s6_slot=nothing, bc=nothing, sbh=nothing,
                        concurrent=false)

Spread `(q, s6_1, s6_2)` onto `tw`, run the batched 3-field R2C FFT (using
3-channel `CompactFFT`/`SmallMeshFFT` with zero-VRAM `NegatedTable` when
available), apply `(G_q, G_d, sign2 * G_d)` spectral solve, and inverse transform.
"""
function tri_mesh_transform!(tw::TriMeshWorkspace{T}, sq::ElectrostaticsSolver{T}, sd::DispersionSolver{T},
                             rx, ry, rz, q, s6_1, s6_2, compute_energy::Bool, order;
                             geom=nothing, part::Symbol=:all, perm=nothing, nsup=nothing,
                             virial::Bool=compute_energy,
                             posq=nothing, s6_1_slot=nothing, s6_2_slot=nothing, s6_slot=nothing,
                             bc=nothing, sbh=nothing, concurrent::Bool=false) where {T}
    K1, K2, K3 = Int32.(tw.mesh)
    Lb = _solver_box(sq, geom, T)
    tric = _is_triclinic_mesh_box(Lb) || (_get_triclinic_box(sq) !== nothing)
    N = rx !== nothing ? length(rx) : (perm !== nothing ? length(perm) : (posq !== nothing ? length(posq) : 0))
    part === :clear && (fill!(tw.grids, zero(T)); return nothing)
    (part === :fft || part === :post_solve) && @goto transforms
    part === :spread_only || fill!(tw.grids, zero(T))
    P = _stencil_order(sq.stencil)
    if N > 0
        bc3, sbh3 = _unpack_bc_sbh(bc, sbh)
        s6_1_sl = s6_1_slot === nothing ? s6_slot : s6_1_slot
        nref = perm !== nothing ? length(perm) : (posq !== nothing ? length(posq) : 0)
        use_posq = posq !== nothing && s6_1_sl !== nothing && s6_2_slot !== nothing &&
                   eltype(posq) === NTuple{4,T} && eltype(s6_1_sl) === T && eltype(s6_2_slot) === T &&
                   (P == 4 || P == 5 || P == 6) && nref >= 64 &&
                   length(posq) >= nref && length(s6_1_sl) >= nref && length(s6_2_slot) >= nref
        cap_s = _mesh_max_dyn_cap_int(T, P)
        box_h = _get_triclinic_box(sq) !== nothing ? _get_triclinic_box(sq) : sq.box
        nvox_act = (sq.smem_mesh && sd.smem_mesh && nsup !== nothing && (perm !== nothing || use_posq) && (P == 4 || P == 5 || P == 6)) ?
                   _resolve_actual_nvox(sbh3, bc3, nsup, N, box_h, K1, K2, K3, P;
                                        allow_bc_fallback=!_smem_mesh_dense(N, K1, K2, K3, P, cap_s)) : nothing
        if sq.smem_mesh && sd.smem_mesh && nsup !== nothing && (perm !== nothing || use_posq) &&
           (P == 4 || P == 5 || P == 6) && _smem_mesh_dense_bbox(N, K1, K2, K3, P, cap_s, nvox_act)
            nsmax = nref ÷ 64
            if nsmax > 0
                vP = P == 4 ? Val(4) : (P == 5 ? Val(5) : Val(6))
                _launch_spread_tri_seq!(tw.grid_q_flat, tw.grid_d1_flat, tw.grid_d2_flat,
                                        rx, ry, rz, q, s6_1, s6_2, perm, nsup, Lb, K1, K2, K3, sq.stencil, nsmax, vP;
                                        posq=(use_posq ? posq : nothing),
                                        s6_1_slot=(use_posq ? s6_1_sl : nothing),
                                        s6_2_slot=(use_posq ? s6_2_slot : nothing),
                                        bc=bc3, nvox_act)
            end
        else
            box_d = _prep_mesh_box(Lb, eltype(rx), T)
            @cuda threads=128 blocks=cld(N * MESH_LANES, 128) _spread_tri_lines_kernel!(
                tw.grid_q_flat, tw.grid_d1_flat, tw.grid_d2_flat,
                rx, ry, rz, q, s6_1, s6_2, order, box_d, K1, K2, K3, sq.stencil)
        end
    end
    (part === :spread || part === :spread_only) && return nothing
    @label transforms
    if tw.use_compact_fft && tw.compact_fft !== nothing
        G_d2 = sd.sign2 < 0 ? NegatedTable(sd.ws.G) : sd.ws.G
        Vc_d2 = sd.sign2 < 0 ? NegatedTable(sd.ws.Vc) : sd.ws.Vc
        Gs = (sq.ws.G, sd.ws.G, G_d2)
        Vcs = (sq.ws.Vc, sd.ws.Vc, Vc_d2)
        if part === :pre_solve
            _compact_fft_fwd_batch!(tw.compact_fft, tw.grids_flat, tw.specs_flat, Val(3))
        elseif part === :post_solve
            _compact_fft_solve_bwd_batch!(tw.compact_fft, tw.grids_flat, tw.specs_flat, Gs, Vcs, tw.acc,
                                          compute_energy, Val(3); virial, triclinic=tric)
        else
            _compact_fft_solve_batch!(tw.compact_fft, tw.grids_flat, tw.specs_flat, Gs, Vcs, tw.acc,
                                      compute_energy, Val(3); virial, triclinic=tric, concurrent)
        end
        return nothing
    end
    part === :post_solve || mul!(tw.specs, tw.plan_fwd, tw.grids)
    part === :pre_solve && return nothing
    nmodes = Int32(length(tw.spec_q_flat))
    compute_energy && fill!(tw.acc, 0.0)
    mthreads, mblocks = _launch1d(nmodes, 256)
    if tric
        @cuda threads=mthreads blocks=mblocks _solve_tri_triclinic_kernel!(
            tw.spec_q_flat, tw.spec_d1_flat, tw.spec_d2_flat,
            sq.ws.G, sq.ws.Vc, sd.ws.G, sd.ws.Vc, sd.sign2, tw.acc, K1, K2, K3, Val(compute_energy), Val(virial))
    else
        @cuda threads=mthreads blocks=mblocks _solve_tri_kernel!(
            tw.spec_q_flat, tw.spec_d1_flat, tw.spec_d2_flat,
            sq.ws.G, sq.ws.Vc, sd.ws.G, sd.ws.Vc, sd.sign2, tw.acc, K1, K2, K3, Val(compute_energy))
    end
    _c2r!(tw.grids, tw.plan_bwd, tw.specs)
    return nothing
end
