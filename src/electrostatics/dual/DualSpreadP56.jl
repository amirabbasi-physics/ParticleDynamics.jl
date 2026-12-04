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

@inline function _smem_dual_tpa1_bbox(b1::Int32, b2::Int32, b3::Int32,
                                      ref1::Int32, ref2::Int32, ref3::Int32,
                                      has_q::Bool, has_d::Bool, K1::Int32, K2::Int32, K3::Int32,
                                      P::Int32, lane::Int32, warp_id::Int32,
                                      qm::Float32, dm::Float32, ::Val{NMAX}) where {NMAX}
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

    mn1, mx1, mn2, mx2, mn3, mx3, qm, dm = _warp_bbox_step(mn1, mx1, mn2, mx2, mn3, mx3, qm, dm, UInt32(16), Val(NMAX))
    mn1, mx1, mn2, mx2, mn3, mx3, qm, dm = _warp_bbox_step(mn1, mx1, mn2, mx2, mn3, mx3, qm, dm, UInt32(8),  Val(NMAX))
    mn1, mx1, mn2, mx2, mn3, mx3, qm, dm = _warp_bbox_step(mn1, mx1, mn2, mx2, mn3, mx3, qm, dm, UInt32(4),  Val(NMAX))
    mn1, mx1, mn2, mx2, mn3, mx3, qm, dm = _warp_bbox_step(mn1, mx1, mn2, mx2, mn3, mx3, qm, dm, UInt32(2),  Val(NMAX))
    mn1, mx1, mn2, mx2, mn3, mx3, qm, dm = _warp_bbox_step(mn1, mx1, mn2, mx2, mn3, mx3, qm, dm, UInt32(1),  Val(NMAX))

    sbb = CuStaticSharedArray(Int32, (7, 2))
    sqm = NMAX == 2 ? CuStaticSharedArray(Float32, (2, 2)) : nothing
    if lane == Int32(0)
        w = warp_id + Int32(1)
        @inbounds begin
            sbb[1, w] = mn1; sbb[2, w] = mx1
            sbb[3, w] = mn2; sbb[4, w] = mx2
            sbb[5, w] = mn3; sbb[6, w] = mx3
            sbb[7, w] = wmeta
            if NMAX == 2
                sqm[1, w] = qm; sqm[2, w] = dm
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
        dmax = NMAX == 2 ? max(sqm[2, 1], sqm[2, 2]) : 1.0f0
    end
    nx = (dmax1 - dmin1) + P
    ny = (dmax2 - dmin2) + P
    nz = (dmax3 - dmin3) + P
    nvox64 = Int64(nx) * Int64(ny) * Int64(nz)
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
@inline function _spread_dual_seq_body!(grid_q, grid_d, xi::T, yi::T, zi::T, qi::T, s6i::T,
                                        has_q::Bool, has_d::Bool, inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                        K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                        S_id::Int32, tid0::Int32, warp_id::Int32, lane::Int32,
                                        bc, ::Val{P}, ::Val{CAP}) where {T,S,P,CAP}
    tile = CuStaticSharedArray(T === Float32 ? Int32 : T, CAP)
    d_base = CuStaticSharedArray(Int32, 64)
    d_s6 = CuStaticSharedArray(T, 64)
    d_t1 = CuStaticSharedArray(T, 64)
    d_t2 = CuStaticSharedArray(T, 64)
    d_t3 = CuStaticSharedArray(T, 64)

    active = has_q | has_d
    b1, t1 = active ? _grid_cell_tpa1(stencil, xi, inv_Lx, K1) : (Int32(0), zero(T))
    b2, t2 = active ? _grid_cell_tpa1(stencil, yi, inv_Ly, K2) : (Int32(0), zero(T))
    b3, t3 = active ? _grid_cell_tpa1(stencil, zi, inv_Lz, K3) : (Int32(0), zero(T))

    ref1, ref2, ref3 = _smem_ref_or_pick(bc, b1, b2, b3, active, inv_Lx, inv_Ly, inv_Lz,
                                         K1, K2, K3, stencil, S_id, lane, warp_id, Val(2))
    ref1 < Int32(0) && return nothing

    qm = (T === Float32 && has_q) ? abs(Float32(qi)) : 0.0f0
    dm = (T === Float32 && has_d) ? abs(Float32(s6i)) : 0.0f0
    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, block_has_q, block_has_d, nd, d_idx, qmax, dmax =
        _smem_dual_tpa1_bbox(b1, b2, b3, ref1, ref2, ref3, has_q, has_d, K1, K2, K3,
                             Int32(P), lane, warp_id, qm, dm, Val(T === Float32 ? 2 : 0))
    !(block_has_q | block_has_d) && return nothing

    q_ok = !block_has_q | ((qmax > 1.0f-20) & (qmax < 1.0f20))
    d_ok = !block_has_d | ((dmax > 1.0f-20) & (dmax < 1.0f20))
    scale_ok = T === Float32 ? (q_ok & d_ok) : true
    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(CAP)) & scale_ok

    if use_smem
        nvox = unsafe_trunc(Int32, nvox64)
        nxy = nx * ny
        base0 = (d1 - dmin1) + nx * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
        compact_d = block_has_d & (nd <= Int32(32))

        # Pass 1: Coulomb `q` -> `tile` -> `grid_q`
        if block_has_q
            _smem_zero_tile!(tile, nvox, tid0, Val(SPREAD_P4_SINGLE_SMEM_THREADS), Val(true))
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
                _spread_tile_full!(tile, base0, nx, nxy, qval, w1, w2, w3, lane, Val(P))
            end
            sync_threads()
            inv_scale_q = T === Float32 ? (qmax * 5.9604645f-8) : 1.0f0
            _smem_flush_tile!(grid_q, tile, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nxy, nvox,
                              K1, K2, K3, tid0, inv_scale_q, Val(SPREAD_P4_SINGLE_SMEM_THREADS), Val(T === Float32))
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
            _smem_zero_tile!(tile, nvox, tid0, Val(SPREAD_P4_SINGLE_SMEM_THREADS), Val(true))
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
                    _spread_tile_half!(tile, db, nx, nxy, dval, dw1, dw2, dw3, lane, sub, Val(P))
                end
            elseif has_d
                dw1 = _weights_tpa1(stencil, t1)
                dw2 = _weights_tpa1(stencil, t2)
                dw3 = _weights_tpa1(stencil, t3)
                dval = T === Float32 ? (s6i * scale_d) : s6i
                _spread_tile_full!(tile, base0, nx, nxy, dval, dw1, dw2, dw3, lane, Val(P))
            end
            sync_threads()
            inv_scale_d = T === Float32 ? (dmax * 5.9604645f-8) : 1.0f0
            _smem_flush_tile!(grid_d, tile, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nxy, nvox,
                              K1, K2, K3, tid0, inv_scale_d, Val(SPREAD_P4_SINGLE_SMEM_THREADS), Val(T === Float32))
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
                                               stencil::S, ::Val{P}, ::Val{CAP}) where {S,P,CAP}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    q = _const_ro(q); s6 = _const_ro(s6); perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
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
    _spread_dual_seq_body!(grid_q, grid_d, xi, yi, zi, qi, s6i, has_q, has_d,
                           inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil,
                           S_id, tid0, warp_id, lane, nothing, Val(P), Val(CAP))
    return
end

function _spread_dual_seq_posq_supercluster_kernel!(grid_q, grid_d, posq, s6_slot,
                                                    nsup::CuDeviceVector{Int32},
                                                    box, K1::Int32, K2::Int32, K3::Int32,
                                                    stencil::S, bc, ::Val{P}, ::Val{CAP}) where {S,P,CAP}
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
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    inv_Lx = one(T) / Lx; inv_Ly = one(T) / Ly; inv_Lz = one(T) / Lz
    live = isfinite(xi)
    has_q = live & (qi != zero(T))
    has_d = live & (s6i != zero(T))
    _spread_dual_seq_body!(grid_q, grid_d, xi, yi, zi, qi, s6i, has_q, has_d,
                           inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil,
                           S_id, tid0, warp_id, lane, bc, Val(P), Val(CAP))
    return
end

function _launch_spread_dual_seq_cap!(grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box,
                                      K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int,
                                      ::Val{P}, ::Val{CAP}; posq=nothing, s6_slot=nothing, bc=nothing) where {P,CAP}
    bc_use = (bc !== nothing && length(bc[1]) >= nsmax) ? bc : nothing
    if posq !== nothing && s6_slot !== nothing
        k = @cuda launch=false _spread_dual_seq_posq_supercluster_kernel!(
            grid_q, grid_d, posq, s6_slot, nsup, box, K1, K2, K3, stencil, bc_use, Val(P), Val(CAP))
        _configure_mesh_smem!(k)
        k(grid_q, grid_d, posq, s6_slot, nsup, box, K1, K2, K3, stencil, bc_use, Val(P), Val(CAP);
          threads=SPREAD_P4_SINGLE_SMEM_THREADS, blocks=nsmax)
    else
        k = @cuda launch=false _spread_dual_seq_supercluster_kernel!(
            grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box, K1, K2, K3, stencil, Val(P), Val(CAP))
        _configure_mesh_smem!(k)
        k(grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box, K1, K2, K3, stencil, Val(P), Val(CAP);
          threads=SPREAD_P4_SINGLE_SMEM_THREADS, blocks=nsmax)
    end
    return nothing
end

function _launch_spread_dual_seq!(grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box,
                                  K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int,
                                  ::Val{P}; posq=nothing, s6_slot=nothing, bc=nothing) where {P}
    T = eltype(rx)
    if T === Float32
        if P == 4
            tier = _p4_single_tile_tier(length(rx), K1, K2, K3)
            cap_v = tier == 1 ? Val(SPREAD_P4_SMALL_TILE_CAP_F32) :
                    (tier == 2 ? Val(SPREAD_P4_TILE_CAP_F32) : Val(SPREAD_P4_DUAL_TILE_CAP_F32))
            _launch_spread_dual_seq_cap!(grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box,
                                         K1, K2, K3, stencil, nsmax, Val(4), cap_v; posq, s6_slot, bc)
        elseif P == 5
            tier = _p5_single_tile_tier(length(rx), K1, K2, K3)
            cap_v = tier == 1 ? Val(SPREAD_P4_TILE_CAP_F32) :
                    (tier == 2 ? Val(SPREAD_P4_LARGE_TILE_CAP_F32) : Val(SPREAD_DUAL_TILE_CAP_F32))
            _launch_spread_dual_seq_cap!(grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box,
                                         K1, K2, K3, stencil, nsmax, Val(5), cap_v; posq, s6_slot, bc)
        else
            tier = _p6_single_tile_tier(length(rx), K1, K2, K3)
            cap_v = tier == 1 ? Val(SPREAD_P4_LARGE_TILE_CAP_F32) :
                    (tier == 2 ? Val(SPREAD_DUAL_TILE_CAP_F32) : Val(SPREAD_DUAL_LARGE_TILE_CAP_F32))
            _launch_spread_dual_seq_cap!(grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box,
                                         K1, K2, K3, stencil, nsmax, Val(6), cap_v; posq, s6_slot, bc)
        end
    else
        _launch_spread_dual_seq_cap!(grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box,
                                     K1, K2, K3, stencil, nsmax, Val(P), _spread_dual_tile_cap(T); posq, s6_slot, bc)
    end
    return nothing
end
