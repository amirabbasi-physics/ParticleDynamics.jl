# ==============================================================================
#   Single-Tile Sequential SMEM Dual-Mesh Spread with `has_d` Atom Compaction
# ==============================================================================
# Covers P ∈ {4, 5, 6} (64 threads/block = 2 warps, tpa1):
#   - Uses ONE shared tile `tile[CAP]` sequentially (Pass 1: `q` -> `grid_q`,
#     sync, Pass 2: `s6` -> `grid_d`), halving SMEM footprint vs two-tile dual
#     spread and raising Float32 CAP up to 2197–2560 (100% SMEM hit for P = 5, 6).
#   - Compacts the `nd` dispersion-active atoms (`s6 != 0`, ~21/64 in water &
#     biomolecules) via a warp ballot + POPC prefix sum fused into the single
#     bbox barrier; when `1 <= nd <= 32`, Pass 2 assigns 2 threads per heavy
#     atom (`tpa2`, disjoint z-plane halves) across both warps so zero hydrogen
#     lanes sit idle and effective dual-mesh work drops from 2.0·P³ to ~1.33·P³.
#   - Float32 uses native Int32 fixed-point SMEM `ATOMS.ADD` + lane rotation.

@inline function _smem_dual_tpa1_bbox_dr(b1::Int32, b2::Int32, b3::Int32,
                                         ref1::Int32, ref2::Int32, ref3::Int32,
                                         has_q::Bool, has_d::Bool, K1::Int32, K2::Int32, K3::Int32,
                                         P::Int32, lane::Int32, warp_id::Int32,
                                         qm::Float32, qmn::Float32, dm::Float32, dmn::Float32,
                                         ::Val{NMAX}) where {NMAX}
    active = has_q | has_d
    d1 = active ? _mic_idx(b1, ref1, K1) : Int32(0)
    d2 = active ? _mic_idx(b2, ref2, K2) : Int32(0)
    d3 = active ? _mic_idx(b3, ref3, K3) : Int32(0)
    mn1 = active ? d1 : _BBOX_INF; mx1 = active ? d1 : -_BBOX_INF
    mn2 = active ? d2 : _BBOX_INF; mx2 = active ? d2 : -_BBOX_INF
    mn3 = active ? d3 : _BBOX_INF; mx3 = active ? d3 : -_BBOX_INF

    mask_d = vote_ballot_sync(0xffffffff, has_d)
    w_nd = count_ones(mask_d) % Int32
    lane_mask = (UInt32(1) << (lane % UInt32)) - UInt32(1)
    lane_off_d = count_ones(mask_d & lane_mask) % Int32
    wmeta = (w_nd << Int32(1)) | (vote_any_sync(0xffffffff, has_q) ? Int32(1) : Int32(0))

    mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn = _warp_bbox_step(mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn, UInt32(16), Val(NMAX))
    mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn = _warp_bbox_step(mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn, UInt32(8),  Val(NMAX))
    mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn = _warp_bbox_step(mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn, UInt32(4),  Val(NMAX))
    mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn = _warp_bbox_step(mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn, UInt32(2),  Val(NMAX))
    mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn = _warp_bbox_step(mn1, mx1, mn2, mx2, mn3, mx3, qm, qmn, dm, dmn, UInt32(1),  Val(NMAX))

    sbb = CuStaticSharedArray(Int32, (7, 2))
    sqm = NMAX == 2 ? CuStaticSharedArray(Float32, (4, 2)) : nothing
    if lane == Int32(0)
        w = warp_id + Int32(1)
        @inbounds begin
            sbb[1, w] = mn1; sbb[2, w] = mx1
            sbb[3, w] = mn2; sbb[4, w] = mx2
            sbb[5, w] = mn3; sbb[6, w] = mx3
            sbb[7, w] = wmeta
            if NMAX == 2
                sqm[1, w] = qm; sqm[2, w] = qmn; sqm[3, w] = dm; sqm[4, w] = dmn
            end
        end
    end
    sync_threads()
    @inbounds begin
        dmin1 = min(sbb[1, 1], sbb[1, 2]); dmax1 = max(sbb[2, 1], sbb[2, 2])
        dmin2 = min(sbb[3, 1], sbb[3, 2]); dmax2 = max(sbb[4, 1], sbb[4, 2])
        dmin3 = min(sbb[5, 1], sbb[5, 2]); dmax3 = max(sbb[6, 1], sbb[6, 2])
        m0 = sbb[7, 1]; m1 = sbb[7, 2]
        nd0 = m0 >> Int32(1); nd1 = m1 >> Int32(1)
        nd = nd0 + nd1
        block_has_q = ((m0 | m1) & Int32(1)) != Int32(0)
        block_has_d = nd > Int32(0)
        d_idx = (warp_id == Int32(0) ? Int32(0) : nd0) + lane_off_d + Int32(1)
        qmax = NMAX == 2 ? max(sqm[1, 1], sqm[1, 2]) : 1.0f0
        qmin = NMAX == 2 ? min(sqm[2, 1], sqm[2, 2]) : 1.0f0
        dmax = NMAX == 2 ? max(sqm[3, 1], sqm[3, 2]) : 1.0f0
        dmin = NMAX == 2 ? min(sqm[4, 1], sqm[4, 2]) : 1.0f0
    end
    nx = (dmax1 - dmin1) + P
    ny = (dmax2 - dmin2) + P
    nz = (dmax3 - dmin3) + P
    nvox64 = Int64(nx) * Int64(ny) * Int64(nz)
    return d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, block_has_q, block_has_d, nd, d_idx, qmax, qmin, dmax, dmin
end

# Backward-compatible 16-tuple wrapper (used by gather kernels passing Val(0)).
@inline function _smem_dual_tpa1_bbox(b1::Int32, b2::Int32, b3::Int32,
                                      ref1::Int32, ref2::Int32, ref3::Int32,
                                      has_q::Bool, has_d::Bool, K1::Int32, K2::Int32, K3::Int32,
                                      P::Int32, lane::Int32, warp_id::Int32,
                                      qm::Float32, dm::Float32, ::Val{NMAX}) where {NMAX}
    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, block_has_q, block_has_d, nd, d_idx, qmax, _, dmax, _ =
        _smem_dual_tpa1_bbox_dr(b1, b2, b3, ref1, ref2, ref3, has_q, has_d, K1, K2, K3,
                                P, lane, warp_id, qm, _DR_MIN_SENTINEL, dm, _DR_MIN_SENTINEL, Val(NMAX))
    return d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, block_has_q, block_has_d, nd, d_idx, qmax, dmax
end

# Single xy-plane unrolled spread for looped z-plane spreading (keeps PTX compact and 0 B local spill).
function _gen_spread_xy_plane(P::Int, i32_quant::Bool)
    ex = Expr(:block, Expr(:meta, :inline))
    for k2 in 1:P
        push!(ex.args, :(b23 = bz + yoff[$k2]), :(w23 = w2[$k2] * w3k))
        for k1 in 1:P
            v = i32_quant ? :(_f32_to_i32_rn(qw1[$k1] * w23)) : :(qw1[$k1] * w23)
            push!(ex.args, :(Definitions.@red tile[b23 + xoff[$k1]] += $v))
        end
    end
    push!(ex.args, :(return nothing))
    return ex
end

@generated _spread_xy_plane_i32!(tile, bz::Int32, qw1::NTuple{P,Float32}, xoff::NTuple{P,Int32},
                                 w2::NTuple{P,Float32}, yoff::NTuple{P,Int32}, w3k::Float32) where {P} =
    _gen_spread_xy_plane(P, true)

@generated _spread_xy_plane_fp!(tile, bz::Int32, qw1::NTuple{P,T}, xoff::NTuple{P,Int32},
                                w2::NTuple{P,T}, yoff::NTuple{P,Int32}, w3k::T) where {P,T} =
    _gen_spread_xy_plane(P, false)

@inline function _rot_lane_xy(::Val{4}, lane::Int32, nx::Int32, w1::NTuple{4,T}, w2::NTuple{4,T}) where {T}
    xr = lane & Int32(3)
    yr = (lane >> Int32(2)) & Int32(3)
    return _rot4(w1, xr), _rot4((Int32(0), Int32(1), Int32(2), Int32(3)), xr),
           _rot4(w2, yr), _rot4((Int32(0), nx, nx + nx, Int32(3) * nx), yr)
end
@inline function _rot_lane_xy(::Val{5}, lane::Int32, nx::Int32, w1::NTuple{5,T}, w2::NTuple{5,T}) where {T}
    q5 = (lane * Int32(13)) >> Int32(6)
    xr = lane - Int32(5) * q5
    yr = ifelse(q5 >= Int32(5), q5 - Int32(5), q5)
    return _rot5(w1, xr), _rot5((Int32(0), Int32(1), Int32(2), Int32(3), Int32(4)), xr),
           _rot5(w2, yr), _rot5((Int32(0), nx, nx + nx, Int32(3) * nx, Int32(4) * nx), yr)
end
@inline function _rot_lane_xy(::Val{6}, lane::Int32, nx::Int32, w1::NTuple{6,T}, w2::NTuple{6,T}) where {T}
    q6 = (lane * Int32(11)) >> Int32(6)
    xr = lane - Int32(6) * q6
    yr = q6
    return _rot6(w1, xr), _rot6((Int32(0), Int32(1), Int32(2), Int32(3), Int32(4), Int32(5)), xr),
           _rot6(w2, yr), _rot6((Int32(0), nx, nx + nx, Int32(3) * nx, Int32(4) * nx, Int32(5) * nx), yr)
end

@inline function _rot_z(::Val{4}, lane::Int32, nxy::Int32, w3::NTuple{4,T}) where {T}
    zr = (lane >> Int32(3)) & Int32(2)
    return _rot4(w3, zr), _rot4((Int32(0), nxy, nxy + nxy, Int32(3) * nxy), zr)
end
@inline function _rot_z(::Val{5}, lane::Int32, nxy::Int32, w3::NTuple{5,T}) where {T}
    zr = (lane >> Int32(4)) << Int32(1)
    return _rot5(w3, zr), _rot5((Int32(0), nxy, nxy + nxy, Int32(3) * nxy, Int32(4) * nxy), zr)
end
@inline function _rot_z(::Val{6}, lane::Int32, nxy::Int32, w3::NTuple{6,T}) where {T}
    zr = (lane >> Int32(4)) * Int32(3)
    return _rot6(w3, zr), _rot6((Int32(0), nxy, nxy + nxy, Int32(3) * nxy, Int32(4) * nxy, Int32(5) * nxy), zr)
end

# Full P-plane rotated spread into single SMEM tile (Int32-scaled for Float32, native T for Float64).
@inline function _spread_tile_full!(tile, base0::Int32, nx::Int32, nxy::Int32, qval::T,
                                    w1::NTuple{P,T}, w2::NTuple{P,T}, w3::NTuple{P,T},
                                    lane::Int32, ::Val{P}) where {P,T}
    w1_r, xoff, w2_r, yoff = _rot_lane_xy(Val(P), lane, nx, w1, w2)
    w3_r, zoff = _rot_z(Val(P), lane, nxy, w3)
    qw1 = ntuple(j -> qval * w1_r[j], Val(P))
    for k3 in Int32(0):Int32(P - 1)
        bz = base0 + _tsel(zoff, k3)
        w3k = _tsel(w3_r, k3)
        if T === Float32
            _spread_xy_plane_i32!(tile, bz, qw1, xoff, w2_r, yoff, w3k)
        else
            _spread_xy_plane_fp!(tile, bz, qw1, xoff, w2_r, yoff, w3k)
        end
    end
    return nothing
end

# Half-z-plane spread for compacted tpa2 dispersion pass (`sub == 0` -> 0..half-1, `sub == 1` -> half..P-1).
@inline function _spread_tile_half!(tile, base0::Int32, nx::Int32, nxy::Int32, qval::T,
                                    w1::NTuple{P,T}, w2::NTuple{P,T}, w3::NTuple{P,T},
                                    lane::Int32, sub::Int32, ::Val{P}) where {P,T}
    w1_r, xoff, w2_r, yoff = _rot_lane_xy(Val(P), lane, nx, w1, w2)
    qw1 = ntuple(j -> qval * w1_r[j], Val(P))
    half = Int32((P + 1) ÷ 2)
    k3_lo = ifelse(sub == Int32(0), Int32(0), half)
    k3_hi = ifelse(sub == Int32(0), half - Int32(1), Int32(P - 1))
    bz = base0 + k3_lo * nxy
    k3 = k3_lo
    while k3 <= k3_hi
        w3k = _tsel(w3, k3)
        if T === Float32
            _spread_xy_plane_i32!(tile, bz, qw1, xoff, w2_r, yoff, w3k)
        else
            _spread_xy_plane_fp!(tile, bz, qw1, xoff, w2_r, yoff, w3k)
        end
        bz += nxy
        k3 += Int32(1)
    end
    return nothing
end

# Cold global fallback for single-tile sequential dual spread (zero register inflation).
@inline function _spread_seq_glob!(grid, b1::Int32, b2::Int32, b3::Int32,
                                   K1::Int32, K2::Int32, K3::Int32, k1k2::Int32,
                                   qval::T, w1::NTuple{P,T}, w2::NTuple{P,T}, w3::NTuple{P,T}) where {P,T}
    for k3 in Int32(0):Int32(P - 1)
        zk = k1k2 * _wrap_node(b3 + k3, K3) + Int32(1)
        w3k = _tsel(w3, k3)
        for k2 in Int32(0):Int32(P - 1)
            yz = zk + K1 * _wrap_node(b2 + k2, K2)
            q23 = qval * _tsel(w2, k2) * w3k
            for k1 in Int32(0):Int32(P - 1)
                Definitions.@red grid[yz + _wrap_node(b1 + k1, K1)] += q23 * _tsel(w1, k1)
            end
        end
    end
    return nothing
end

# Unified P ∈ {4, 5, 6} single-tile sequential SMEM dual-mesh spread body (64 threads/block).
@inline function _spread_dual_seq_body!(grid_q, grid_d, xi::Tr, yi::Tr, zi::Tr, qi::T, s6i::T,
                                        has_q::Bool, has_d::Bool, box,
                                        inv_Lx_r::Tr, inv_Ly_r::Tr, inv_Lz_r::Tr,
                                        inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                        K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                        S_id::Int32, tid0::Int32, warp_id::Int32, lane::Int32,
                                        bc, ::Val{P}, cap) where {Tr,T,S,P}
    tile = _mesh_smem_tile(T === Float32 ? Int32 : T, cap)
    cap_i32 = _cap_i32(cap)
    d_base = CuStaticSharedArray(Int32, 64)
    d_s6 = CuStaticSharedArray(T, 64)
    d_t1 = CuStaticSharedArray(T, 64)
    d_t2 = CuStaticSharedArray(T, 64)
    d_t3 = CuStaticSharedArray(T, 64)

    active = has_q | has_d
    b1, t1, b2, t2, b3, t3 = active ? _mesh_xyz_cells(stencil, xi, yi, zi, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T) :
                                      (Int32(0), zero(T), Int32(0), zero(T), Int32(0), zero(T))

    ref1, ref2, ref3 = _smem_ref_or_pick_box(bc, b1, b2, b3, active, box, inv_Lx, inv_Ly, inv_Lz,
                                             K1, K2, K3, stencil, S_id, lane, warp_id, Val(2))
    ref1 < Int32(0) && return nothing

    qm = (T === Float32 && has_q) ? abs(Float32(qi)) : 0.0f0
    qmn = (T === Float32 && has_q) ? qm : _DR_MIN_SENTINEL
    dm = (T === Float32 && has_d) ? abs(Float32(s6i)) : 0.0f0
    dmn = (T === Float32 && has_d) ? dm : _DR_MIN_SENTINEL
    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, block_has_q, block_has_d, nd, d_idx, qmax, qmin, dmax, dmin =
        _smem_dual_tpa1_bbox_dr(b1, b2, b3, ref1, ref2, ref3, has_q, has_d, K1, K2, K3,
                                Int32(P), lane, warp_id, qm, qmn, dm, dmn, Val(T === Float32 ? 2 : 0))
    !(block_has_q | block_has_d) && return nothing

    q_ok = !block_has_q | _smem_i32_scale_ok(qmax, qmin)
    d_ok = !block_has_d | _smem_i32_scale_ok(dmax, dmin)
    scale_ok = T === Float32 ? (q_ok & d_ok) : true
    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(cap_i32)) & scale_ok

    if use_smem
        nx_s, nxy_s, nvox_s = _spread_pad_x(nx, ny, nz, K1, cap_i32)
        base0 = (d1 - dmin1) + nx_s * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
        compact_d = block_has_d & (nd <= Int32(32))

        # Pass 1: Coulomb `q` -> `tile` -> `grid_q`
        if block_has_q
            _smem_zero_tile!(tile, nvox_s, tid0, Val(SPREAD_P4_SINGLE_SMEM_THREADS), Val(true))
            w1 = _weights_tpa1(stencil, t1)
            w2 = _weights_tpa1(stencil, t2)
            w3 = _weights_tpa1(stencil, t3)
            if compact_d & has_d
                @inbounds begin
                    d_base[d_idx] = base0; d_s6[d_idx] = s6i
                    d_t1[d_idx] = t1; d_t2[d_idx] = t2; d_t3[d_idx] = t3
                end
            end
            sync_threads()
            if has_q
                qval = T === Float32 ? (qi * (16777216.0f0 / qmax)) : qi
                _spread_tile_full!(tile, base0, nx_s, nxy_s, qval, w1, w2, w3, lane, Val(P))
            end
            sync_threads()
            inv_scale_q = T === Float32 ? (qmax * 5.9604645f-8) : 1.0f0
            _smem_flush_tile!(grid_q, tile, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nxy_s, nvox_s,
                              K1, K2, K3, tid0, inv_scale_q, Val(SPREAD_P4_SINGLE_SMEM_THREADS), Val(T === Float32), nx_s)
        end

        # Pass 2: Dispersion `s6` -> reuse same `tile` -> `grid_d`
        if block_has_d
            if block_has_q
                sync_threads()
            elseif compact_d & has_d
                @inbounds begin
                    d_base[d_idx] = base0; d_s6[d_idx] = s6i
                    d_t1[d_idx] = t1; d_t2[d_idx] = t2; d_t3[d_idx] = t3
                end
            end
            _smem_zero_tile!(tile, nvox_s, tid0, Val(SPREAD_P4_SINGLE_SMEM_THREADS), Val(true))
            sync_threads()
            scale_d = T === Float32 ? (16777216.0f0 / dmax) : one(T)
            if compact_d
                k = (tid0 >> Int32(1)) + Int32(1)
                sub = tid0 & Int32(1)
                if k <= nd
                    @inbounds begin
                        db = d_base[k]; ds6 = d_s6[k]
                        dt1 = d_t1[k]; dt2 = d_t2[k]; dt3 = d_t3[k]
                    end
                    dw1 = _weights_tpa1(stencil, dt1)
                    dw2 = _weights_tpa1(stencil, dt2)
                    dw3 = _weights_tpa1(stencil, dt3)
                    dval = T === Float32 ? (ds6 * scale_d) : ds6
                    _spread_tile_half!(tile, db, nx_s, nxy_s, dval, dw1, dw2, dw3, lane, sub, Val(P))
                end
            elseif has_d
                dw1 = _weights_tpa1(stencil, t1)
                dw2 = _weights_tpa1(stencil, t2)
                dw3 = _weights_tpa1(stencil, t3)
                dval = T === Float32 ? (s6i * scale_d) : s6i
                _spread_tile_full!(tile, base0, nx_s, nxy_s, dval, dw1, dw2, dw3, lane, Val(P))
            end
            sync_threads()
            inv_scale_d = T === Float32 ? (dmax * 5.9604645f-8) : 1.0f0
            _smem_flush_tile!(grid_d, tile, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nxy_s, nvox_s,
                              K1, K2, K3, tid0, inv_scale_d, Val(SPREAD_P4_SINGLE_SMEM_THREADS), Val(T === Float32), nx_s)
        end
    elseif active
        w1 = _weights_tpa1(stencil, t1)
        w2 = _weights_tpa1(stencil, t2)
        w3 = _weights_tpa1(stencil, t3)
        k1k2 = K1 * K2
        has_q && _spread_seq_glob!(grid_q, b1, b2, b3, K1, K2, K3, k1k2, qi, w1, w2, w3)
        has_d && _spread_seq_glob!(grid_d, b1, b2, b3, K1, K2, K3, k1k2, s6i, w1, w2, w3)
    end
    return nothing
end

function _spread_dual_seq_supercluster_kernel!(grid_q, grid_d, rx, ry, rz, q, s6,
                                               perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                               box, K1::Int32, K2::Int32, K3::Int32,
                                               stencil::S, ::Val{P}, cap) where {S,P}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    q = _const_ro(q); s6 = _const_ro(s6); perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return
    T = eltype(grid_q); Tr = eltype(rx)
    tid0 = threadIdx().x - Int32(1)
    warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, Tr, T, lane)
    @inbounds i = perm[(S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)]
    xi = zero(Tr); yi = zero(Tr); zi = zero(Tr); qi = zero(T); s6i = zero(T)
    if i != Int32(0)
        @inbounds (xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = T(q[i]); s6i = T(s6[i]))
    end
    has_q = (i != Int32(0)) & (qi != zero(T))
    has_d = (i != Int32(0)) & (s6i != zero(T))
    _spread_dual_seq_body!(grid_q, grid_d, xi, yi, zi, qi, s6i, has_q, has_d, box,
                           inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil,
                           S_id, tid0, warp_id, lane, nothing, Val(P), cap)
    return
end

function _spread_dual_seq_posq_supercluster_kernel!(grid_q, grid_d, posq, s6_slot,
                                                    nsup::CuDeviceVector{Int32},
                                                    box, K1::Int32, K2::Int32, K3::Int32,
                                                    stencil::S, bc, ::Val{P}, cap) where {S,P}
    s6_slot = _const_ro(s6_slot); nsup = _const_ro(nsup); box = _const_ro(box)
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return
    tid0 = threadIdx().x - Int32(1)
    warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    xi, yi, zi, qi = _ldg_posq(posq, slot)
    @inbounds s6i = s6_slot[slot]
    T = typeof(xi)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, T, T, lane)
    live = isfinite(xi)
    has_q = live & (qi != zero(T))
    has_d = live & (s6i != zero(T))
    _spread_dual_seq_body!(grid_q, grid_d, xi, yi, zi, qi, s6i, has_q, has_d, box,
                           inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil,
                           S_id, tid0, warp_id, lane, bc, Val(P), cap)
    return
end

function _launch_spread_dual_seq_cap!(grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box,
                                      K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int,
                                      ::Val{P}, cap::Integer; posq=nothing, s6_slot=nothing, bc=nothing) where {P}
    T = eltype(grid_q); ElemT = T === Float32 ? Int32 : T
    cap_i32 = Int32(cap); shmem = _mesh_tile_shmem_bytes(ElemT, cap_i32, 1)
    bc_use = (bc !== nothing && length(bc[1]) >= nsmax) ? (bc[1], bc[2], bc[3]) : nothing
    if posq !== nothing && s6_slot !== nothing
        box_d = _prep_mesh_box(box, T, T)
        k = @cuda launch=false _spread_dual_seq_posq_supercluster_kernel!(
            grid_q, grid_d, posq, s6_slot, nsup, box_d, K1, K2, K3, stencil, bc_use, Val(P), cap_i32)
        _configure_mesh_smem!(k, shmem)
        k(grid_q, grid_d, posq, s6_slot, nsup, box_d, K1, K2, K3, stencil, bc_use, Val(P), cap_i32;
          threads=SPREAD_P4_SINGLE_SMEM_THREADS, blocks=nsmax, shmem)
    else
        box_d = _prep_mesh_box(box, eltype(rx), T)
        k = @cuda launch=false _spread_dual_seq_supercluster_kernel!(
            grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box_d, K1, K2, K3, stencil, Val(P), cap_i32)
        _configure_mesh_smem!(k, shmem)
        k(grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box_d, K1, K2, K3, stencil, Val(P), cap_i32;
          threads=SPREAD_P4_SINGLE_SMEM_THREADS, blocks=nsmax, shmem)
    end
    return nothing
end
_launch_spread_dual_seq_cap!(grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box,
                             K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int,
                             ::Val{P}, ::Val{CAP}; kwargs...) where {P,CAP} =
    _launch_spread_dual_seq_cap!(grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box, K1, K2, K3, stencil, nsmax, Val(P), CAP; kwargs...)

function _launch_spread_dual_seq!(grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box,
                                  K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int,
                                  ::Val{P}; posq=nothing, s6_slot=nothing, bc=nothing) where {P}
    T = eltype(grid_q)
    N = rx !== nothing ? length(rx) : (perm !== nothing ? length(perm) : length(posq))
    cap = _mesh_dyn_cap(P, T, N, K1, K2, K3, nothing)
    _launch_spread_dual_seq_cap!(grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box,
                                 K1, K2, K3, stencil, nsmax, Val(P), cap; posq, s6_slot, bc)
    return nothing
end
