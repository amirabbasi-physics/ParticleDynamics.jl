# ==============================================================================
#   Two-Tile Fused TPA2 (P = 4, 5) & Sequential TPA2 (P = 6) Dual-Mesh Kernels
# ==============================================================================
# 128 threads/block (4 warps = 2 threads/atom, z-planes split across sub ∈ {0, 1}):
#   - P ∈ {4, 5} (`nvox <= 1280`, Float32 tiers `1024`/`1280` = 8/10 KiB; Float64 `1000`):
#     holds both `tile_q[CAP]` and `tile_d[CAP]` concurrently, evaluates `(w1, w2, w3)` /
#     `(dw1, dw2, dw3)` ONCE via shared `ProlatePiecewiseStencil` `shfl_xor_sync(..., 1)`,
#     drops all staging arrays & 3 of 5 barriers, uses linearity fusion
#     `c = qi * tile_q + s6i * tile_d` in DualGather, preserves Batch 1's Int32 SMEM
#     dynamic-range guard on both tiles, and supports direct `Gather -> fc_out`.
#   - P = 6 (and large-tile P = 4, 5 with `nvox > 1280`):
#     single-tile sequential TPA2 (`128` thr), still evaluating weights/stencils ONCE
#     with zero compaction staging arrays and full actual-bbox (`sbhx/y/z`) slab tiering.

const DUAL_TPA2_THREADS = 128
const DUAL_TWO_TILE_CAP_SMALL_F32 = 1024
const DUAL_TWO_TILE_CAP_MAX_F32 = 1280
const DUAL_TWO_TILE_CAP_F64 = 1000

# Hardware-general wave-underfill gate: 128-thr TPA2 wins on genuinely low-ns launches
# (`ns <= 2 * nsm`, e.g. Slab 2,700 / Bulk 4k), while normal/large ns use 64-thr
# `has_d`-compacted sequential `DualSpreadP56`/`DualGatherP56` for 2x block occupancy.
@inline _use_dual_tpa2(ns_est::Integer, ::Type{T}, nsm::Integer) where {T} =
    (T === Float32) && (ns_est > 0) && (ns_est <= 2 * Int(nsm))

@inline function _use_dual_tpa2_dev(ns_est::Integer, ::Type{T}) where {T}
    T === Float32 || return false
    nsm, _, _, _, _, _ = _device_caps()
    return _use_dual_tpa2(ns_est, T, nsm)
end

# Pure CPU-testable dual-mesh mode (`:two_tile` vs `:seq_tpa2`) and SMEM tile capacity selector.
@inline function _dual_mesh_mode_cap(P::Integer, ::Type{T}, N::Integer,
                                     K1::Integer, K2::Integer, K3::Integer,
                                     nvox_act::Union{Nothing,Float64}=nothing) where {T<:AbstractFloat}
    if T === Float32
        if P == 4 || P == 5
            if nvox_act !== nothing
                nvox_act <= 870.0 && return :two_tile, DUAL_TWO_TILE_CAP_SMALL_F32
                nvox_act <= 1088.0 && return :two_tile, DUAL_TWO_TILE_CAP_MAX_F32
                nvox_act <= 1305.0 && return :seq_tpa2, SPREAD_P4_TILE_CAP_F32
                (P == 4 || nvox_act <= 1523.0) && return :seq_tpa2, SPREAD_P4_LARGE_TILE_CAP_F32
                return :seq_tpa2, SPREAD_DUAL_TILE_CAP_F32
            end
            side = cbrt(64.0 * Float64(K1) * Float64(K2) * Float64(K3) / Float64(max(N, 1))) + Float64(P - 1)
            v = side * side * side
            v <= 500.0 && return :two_tile, DUAL_TWO_TILE_CAP_SMALL_F32
            v <= 630.0 && return :two_tile, DUAL_TWO_TILE_CAP_MAX_F32
            v <= 760.0 && return :seq_tpa2, SPREAD_P4_TILE_CAP_F32
            (P == 4 || v <= 890.0) && return :seq_tpa2, SPREAD_P4_LARGE_TILE_CAP_F32
            return :seq_tpa2, SPREAD_DUAL_TILE_CAP_F32
        end
        return :seq_tpa2, _single_mesh_cap_f32(6, N, K1, K2, K3, nvox_act)
    else
        if P == 4 || P == 5
            small = nvox_act !== nothing ? (nvox_act <= 850.0) :
                    (((cbrt(64.0 * Float64(K1) * Float64(K2) * Float64(K3) / Float64(max(N, 1))) + Float64(P - 1))^3) <= 480.0)
            small && return :two_tile, DUAL_TWO_TILE_CAP_F64
        end
        return :seq_tpa2, SPREAD_DUAL_TILE_CAP_F64
    end
end

@inline function _dual_mode_cap_dev(P::Integer, ::Type{T}, N::Integer,
                                    K1::Integer, K2::Integer, K3::Integer,
                                    nvox_act::Union{Nothing,Float64}=nothing) where {T<:AbstractFloat}
    mode, cap = _dual_mesh_mode_cap(P, T, N, K1, K2, K3, nvox_act)
    if mode === :two_tile
        _, max_bytes, _, _, _, _ = _device_caps()
        if 2 * sizeof(T) * cap + 1024 > max_bytes
            return :seq_tpa2, T === Float32 ? cap : SPREAD_DUAL_TILE_CAP_F64
        end
    end
    return mode, cap
end

# -------------------------
# Shared rotated z-slice spread & linearity-fused z-slice dual gather helpers
# -------------------------
@inline function _spread_tile_zslice_rot!(tile, base0::Int32, nxy::Int32, qval::T,
                                          w1_r::NTuple{P,T}, xoff::NTuple{P,Int32},
                                          w2_r::NTuple{P,T}, yoff::NTuple{P,Int32},
                                          w3::NTuple{P,T}, k3_lo::Int32, k3_hi::Int32, ::Val{P}) where {P,T}
    qw1 = ntuple(j -> qval * w1_r[j], Val(P))
    bz = base0 + k3_lo * nxy
    k3 = k3_lo
    while k3 <= k3_hi
        w3k = _tsel(w3, k3)
        if T === Float32
            _spread_tpa_xy_i32!(tile, bz, qw1, xoff, w2_r, yoff, w3k)
        else
            _spread_tpa_xy_fp!(tile, bz, qw1, xoff, w2_r, yoff, w3k)
        end
        bz += nxy; k3 += Int32(1)
    end
    return nothing
end

@inline function _gather3d_dual_smem_zslice(tile_q, tile_d, base0::Int32, nx::Int32, nxy::Int32,
                                            qi::T, s6i::T,
                                            w1::NTuple{P,T}, dw1::NTuple{P,T},
                                            w2::NTuple{P,T}, dw2::NTuple{P,T},
                                            w3::NTuple{P,T}, dw3::NTuple{P,T},
                                            k3_lo::Int32, k3_hi::Int32, ::Val{ENERGY}) where {P,T,ENERGY}
    phi = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    bz = base0 + k3_lo * nxy
    j3 = k3_lo
    while j3 <= k3_hi
        sy0, syx, syy = _xygather_dual_smem(tile_q, tile_d, bz, nx, qi, s6i, w1, dw1, w2, dw2)
        w3j = _tsel(w3, j3); dw3j = _tsel(dw3, j3)
        ENERGY && (phi = muladd(w3j, sy0, phi))
        gx = muladd(w3j, syx, gx); gy = muladd(w3j, syy, gy); gz = muladd(dw3j, sy0, gz)
        bz += nxy; j3 += Int32(1)
    end
    return phi, gx, gy, gz
end

@inline function _gather3d_dual_glob_zslice(grid_q, grid_d, b1::Int32, b2::Int32, b3::Int32,
                                            K1::Int32, K2::Int32, K3::Int32, k1k2::Int32,
                                            qi::T, s6i::T,
                                            w1::NTuple{P,T}, dw1::NTuple{P,T},
                                            w2::NTuple{P,T}, dw2::NTuple{P,T},
                                            w3::NTuple{P,T}, dw3::NTuple{P,T},
                                            k3_lo::Int32, k3_hi::Int32, ::Val{ENERGY}) where {P,T,ENERGY}
    phi = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    j3 = k3_lo
    while j3 <= k3_hi
        sy0 = zero(T); syx = zero(T); syy = zero(T)
        zj = k1k2 * _wrap_node(b3 + j3, K3) + Int32(1)
        for j2 in Int32(0):Int32(P - 1)
            yz = zj + K1 * _wrap_node(b2 + j2, K2)
            sx0 = zero(T); sxx = zero(T)
            for j1 in Int32(0):Int32(P - 1)
                l = yz + _wrap_node(b1 + j1, K1)
                c = muladd(s6i, (@inbounds grid_d[l]), qi * (@inbounds grid_q[l]))
                sx0 = muladd(_tsel(w1, j1), c, sx0); sxx = muladd(_tsel(dw1, j1), c, sxx)
            end
            w2j = _tsel(w2, j2); dw2j = _tsel(dw2, j2)
            sy0 = muladd(w2j, sx0, sy0); syx = muladd(w2j, sxx, syx); syy = muladd(dw2j, sx0, syy)
        end
        w3j = _tsel(w3, j3); dw3j = _tsel(dw3, j3)
        ENERGY && (phi = muladd(w3j, sy0, phi))
        gx = muladd(w3j, syx, gx); gy = muladd(w3j, syy, gy); gz = muladd(dw3j, sy0, gz)
        j3 += Int32(1)
    end
    return phi, gx, gy, gz
end

# -------------------------
# Two-Tile Fused TPA2 DualSpread (`P ∈ {4, 5}`) & Sequential TPA2 DualSpread (`P ∈ {4, 5, 6}`)
# -------------------------
@inline function _spread_dual_tpa2_body!(grid_q, grid_d, xi::Tr, yi::Tr, zi::Tr, qi::T, s6i::T,
                                         has_q::Bool, has_d::Bool, box,
                                         inv_Lx_r::Tr, inv_Ly_r::Tr, inv_Lz_r::Tr,
                                         inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                         K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                         S_id::Int32, tid0::Int32, sub::Int32, warp_id::Int32,
                                         lane::Int32, atom_w::Int32, bc,
                                         ::Val{P}, cap, ::Val{TWOTILE}) where {Tr,T,S,P,TWOTILE}
    ElemT = T === Float32 ? Int32 : T
    tile_q, tile_d = TWOTILE ? _mesh_smem_2tiles(ElemT, cap) : (_mesh_smem_tile(ElemT, cap), nothing)
    cap_i32 = _cap_i32(cap)
    active = has_q | has_d

    b1, t1, b2, t2, b3, t3 = active ? _mesh_xyz_cells(stencil, xi, yi, zi, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T) :
                                      (Int32(0), zero(T), Int32(0), zero(T), Int32(0), zero(T))

    ref1, ref2, ref3 = _smem_ref_or_pick_box(bc, b1, b2, b3, active & (sub == Int32(0)), box, inv_Lx, inv_Ly, inv_Lz,
                                             K1, K2, K3, stencil, S_id, lane, warp_id, Val(4))
    ref1 < Int32(0) && return nothing

    qm = (T === Float32 && has_q) ? abs(Float32(qi)) : 0.0f0
    qmn = (T === Float32 && has_q) ? qm : _DR_MIN_SENTINEL
    dm = (T === Float32 && has_d) ? abs(Float32(s6i)) : 0.0f0
    dmn = (T === Float32 && has_d) ? dm : _DR_MIN_SENTINEL
    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, block_has_q, block_has_d, qmax, qmin, dmax, dmin =
        _smem_dual_tile_bbox_dr(b1, b2, b3, ref1, ref2, ref3, has_q, has_d, K1, K2, K3,
                                Int32(P), lane, warp_id, qm, qmn, dm, dmn, Val(T === Float32 ? 2 : 0))
    !(block_has_q | block_has_d) && return nothing

    q_ok = !block_has_q | _smem_i32_scale_ok(qmax, qmin)
    d_ok = !block_has_d | _smem_i32_scale_ok(dmax, dmin)
    scale_ok = T === Float32 ? (q_ok & d_ok) : true
    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(cap_i32)) & scale_ok

    nx_s = nx; nxy_s = nx * ny; nvox_s = unsafe_trunc(Int32, nvox64)
    if use_smem
        nx_s, nxy_s, nvox_s = _spread_pad_x(nx, ny, nz, K1, cap_i32)
        if TWOTILE
            if block_has_q & block_has_d
                _smem_zero_dual_tile!(tile_q, tile_d, nvox_s, tid0, Val(DUAL_TPA2_THREADS), Val(true))
            elseif block_has_q
                _smem_zero_tile!(tile_q, nvox_s, tid0, Val(DUAL_TPA2_THREADS), Val(true))
            else
                _smem_zero_tile!(tile_d, nvox_s, tid0, Val(DUAL_TPA2_THREADS), Val(true))
            end
        elseif block_has_q
            _smem_zero_tile!(tile_q, nvox_s, tid0, Val(DUAL_TPA2_THREADS), Val(true))
        end
    end

    # Evaluate weights ONCE for both q and s6 (shared LUT across thread pairs via shfl_xor_sync).
    w1, w2, w3 = _tpa_weights(stencil, t1, t2, t3, sub)
    k3_lo, k3_hi = _zslice_bounds(Val(P), Val(2), sub)

    if use_smem
        base0 = (d1 - dmin1) + nx_s * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
        w1_r, xoff, w2_r, yoff = _rot_tpa_xy(Val(P), atom_w, nx_s, w1, w2)
        if TWOTILE
            sync_threads()
            if has_q
                qval = T === Float32 ? (qi * (16777216.0f0 / qmax)) : qi
                _spread_tile_zslice_rot!(tile_q, base0, nxy_s, qval, w1_r, xoff, w2_r, yoff, w3, k3_lo, k3_hi, Val(P))
            end
            if has_d
                dval = T === Float32 ? (s6i * (16777216.0f0 / dmax)) : s6i
                _spread_tile_zslice_rot!(tile_d, base0, nxy_s, dval, w1_r, xoff, w2_r, yoff, w3, k3_lo, k3_hi, Val(P))
            end
            sync_threads()
            inv_sq = T === Float32 ? (qmax * 5.9604645f-8) : 1.0f0
            inv_sd = T === Float32 ? (dmax * 5.9604645f-8) : 1.0f0
            if block_has_q & block_has_d
                _smem_flush_dual_tile!(grid_q, grid_d, tile_q, tile_d, ref1, ref2, ref3,
                                       dmin1, dmin2, dmin3, nx, ny, nz, nxy_s, nvox_s,
                                       K1, K2, K3, tid0, inv_sq, inv_sd, Val(DUAL_TPA2_THREADS), Val(T === Float32), nx_s)
            elseif block_has_q
                _smem_flush_tile!(grid_q, tile_q, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nxy_s, nvox_s,
                                  K1, K2, K3, tid0, inv_sq, Val(DUAL_TPA2_THREADS), Val(T === Float32), nx_s)
            else
                _smem_flush_tile!(grid_d, tile_d, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nxy_s, nvox_s,
                                  K1, K2, K3, tid0, inv_sd, Val(DUAL_TPA2_THREADS), Val(T === Float32), nx_s)
            end
        else
            if block_has_q
                sync_threads()
                if has_q
                    qval = T === Float32 ? (qi * (16777216.0f0 / qmax)) : qi
                    _spread_tile_zslice_rot!(tile_q, base0, nxy_s, qval, w1_r, xoff, w2_r, yoff, w3, k3_lo, k3_hi, Val(P))
                end
                sync_threads()
                inv_sq = T === Float32 ? (qmax * 5.9604645f-8) : 1.0f0
                _smem_flush_tile!(grid_q, tile_q, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nxy_s, nvox_s,
                                  K1, K2, K3, tid0, inv_sq, Val(DUAL_TPA2_THREADS), Val(T === Float32), nx_s)
            end
            if block_has_d
                block_has_q && sync_threads()
                _smem_zero_tile!(tile_q, nvox_s, tid0, Val(DUAL_TPA2_THREADS), Val(true))
                sync_threads()
                if has_d
                    dval = T === Float32 ? (s6i * (16777216.0f0 / dmax)) : s6i
                    _spread_tile_zslice_rot!(tile_q, base0, nxy_s, dval, w1_r, xoff, w2_r, yoff, w3, k3_lo, k3_hi, Val(P))
                end
                sync_threads()
                inv_sd = T === Float32 ? (dmax * 5.9604645f-8) : 1.0f0
                _smem_flush_tile!(grid_d, tile_q, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nxy_s, nvox_s,
                                  K1, K2, K3, tid0, inv_sd, Val(DUAL_TPA2_THREADS), Val(T === Float32), nx_s)
            end
        end
    elseif active
        k1k2 = K1 * K2
        has_q && _spread_glob_zslice!(grid_q, b1, b2, b3, K1, K2, K3, k1k2, qi, w1, w2, w3, k3_lo, k3_hi)
        has_d && _spread_glob_zslice!(grid_d, b1, b2, b3, K1, K2, K3, k1k2, s6i, w1, w2, w3, k3_lo, k3_hi)
    end
    return nothing
end

function _spread_dual_tpa2_atom_kernel!(grid_q, grid_d, rx, ry, rz, q, s6,
                                        perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                        box, K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                        ::Val{P}, cap, ::Val{TWOTILE}) where {S,P,TWOTILE}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    q = _const_ro(q); s6 = _const_ro(s6); perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return
    T = eltype(grid_q); Tr = eltype(rx)
    tid0, atom, sub, warp_id, lane, atom_w = _tpa_tid_decode(Val(2))
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, Tr, T, lane)
    @inbounds i = perm[(S_id - Int32(1)) * Int32(64) + atom + Int32(1)]
    xi = zero(Tr); yi = zero(Tr); zi = zero(Tr); qi = zero(T); s6i = zero(T)
    if i != Int32(0)
        @inbounds (xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = T(q[i]); s6i = T(s6[i]))
    end
    _spread_dual_tpa2_body!(grid_q, grid_d, xi, yi, zi, qi, s6i,
                            (i != Int32(0)) & (qi != zero(T)), (i != Int32(0)) & (s6i != zero(T)), box,
                            inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz,
                            K1, K2, K3, stencil, S_id, tid0, sub, warp_id, lane, atom_w, nothing,
                            Val(P), cap, Val(TWOTILE))
    return
end

function _spread_dual_tpa2_posq_kernel!(grid_q, grid_d, posq, s6_slot, nsup::CuDeviceVector{Int32},
                                        box, K1::Int32, K2::Int32, K3::Int32, stencil::S, bc,
                                        ::Val{P}, cap, ::Val{TWOTILE}) where {S,P,TWOTILE}
    s6_slot = _const_ro(s6_slot); nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return
    tid0, atom, sub, warp_id, lane, atom_w = _tpa_tid_decode(Val(2))
    slot = (S_id - Int32(1)) * Int32(64) + atom + Int32(1)
    xi, yi, zi, qi = _ldg_posq(posq, slot)
    @inbounds s6i = s6_slot[slot]
    T = typeof(xi)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, T, T, lane)
    live = isfinite(xi)
    _spread_dual_tpa2_body!(grid_q, grid_d, xi, yi, zi, qi, s6i,
                            live & (qi != zero(T)), live & (s6i != zero(T)), box,
                            inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz,
                            K1, K2, K3, stencil, S_id, tid0, sub, warp_id, lane, atom_w, bc,
                            Val(P), cap, Val(TWOTILE))
    return
end

# -------------------------
# Two-Tile Fused TPA2 & Sequential TPA2 DualGather (Standard + Direct `fc_out` + `cp.async.8B`)
# -------------------------
@inline function _gather_dual_tpa2_body(xi::Tr, yi::Tr, zi::Tr, qi::T, s6i::T,
                                        has_q::Bool, has_d::Bool, grid_q, grid_d, box,
                                        inv_Lx_r::Tr, inv_Ly_r::Tr, inv_Lz_r::Tr,
                                        inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                        K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                        S_id::Int32, tid0::Int32, sub::Int32, warp_id::Int32, lane::Int32,
                                        bc, ::Val{P}, cap, ::Val{TWOTILE}, ::Val{ENERGY}) where {Tr,T,S,P,TWOTILE,ENERGY}
    cp_v = _grid_cpasync_val(grid_q)
    gq_raw = _unwrap_grid_raw(grid_q); gq_ro = _const_ro(gq_raw)
    gd_raw = _unwrap_grid_raw(grid_d); gd_ro = _const_ro(gd_raw)
    tile_q, tile_d = TWOTILE ? _bcc_alloc_2tiles(T, cap, cp_v) : (_gather_smem_tile_alloc(T, cap, cp_v), nothing)
    cap_i32 = _cap_i32(cap)
    active = has_q | has_d

    b1, t1, b2, t2, b3, t3 = active ? _mesh_xyz_cells(stencil, xi, yi, zi, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T) :
                                      (Int32(0), zero(T), Int32(0), zero(T), Int32(0), zero(T))

    ref1, ref2, ref3 = _smem_ref_or_pick_box(bc, b1, b2, b3, active & (sub == Int32(0)), box, inv_Lx, inv_Ly, inv_Lz,
                                             K1, K2, K3, stencil, S_id, lane, warp_id, Val(4))
    ref1 < Int32(0) && return zero(T), zero(T), zero(T), zero(T)

    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, block_has_q, block_has_d, _, _ =
        _smem_dual_tile_bbox(b1, b2, b3, ref1, ref2, ref3, has_q, has_d, K1, K2, K3,
                             Int32(P), lane, warp_id, 0.0f0, 0.0f0, Val(0))
    !(block_has_q | block_has_d) && return zero(T), zero(T), zero(T), zero(T)

    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(cap_i32))
    k1k2 = K1 * K2
    use_cp = false; x_sh = Int32(0); nx_t = nx; nxy_t = nx * ny

    if TWOTILE && use_smem
        if block_has_q
            _, use_cp, x_sh, nx_t, nxy_t = _smem_preload_gather_tile!(
                tile_q, gq_raw, gq_ro, ref1, ref2, ref3, dmin1, dmin2, dmin3,
                nx, ny, nz, nvox64, K1, K2, K3, k1k2, tid0, Val(DUAL_TPA2_THREADS), cap, cp_v)
        end
        if block_has_d
            _, use_cp_d, x_sh_d, nx_td, nxy_td = _smem_preload_gather_tile!(
                tile_d, gd_raw, gd_ro, ref1, ref2, ref3, dmin1, dmin2, dmin3,
                nx, ny, nz, nvox64, K1, K2, K3, k1k2, tid0, Val(DUAL_TPA2_THREADS), cap, cp_v)
            if !block_has_q
                use_cp = use_cp_d; x_sh = x_sh_d; nx_t = nx_td; nxy_t = nxy_td
            end
        end
    elseif !TWOTILE && use_smem && block_has_q
        _, use_cp, x_sh, nx_t, nxy_t = _smem_preload_gather_tile!(
            tile_q, gq_raw, gq_ro, ref1, ref2, ref3, dmin1, dmin2, dmin3,
            nx, ny, nz, nvox64, K1, K2, K3, k1k2, tid0, Val(DUAL_TPA2_THREADS), cap, cp_v)
    end

    # Evaluate stencils ONCE for both q and s6 (shared LUT across thread pairs via shfl_xor_sync).
    w1, dw1, w2, dw2, w3, dw3 = _tpa_stencil(stencil, t1, t2, t3, sub)
    k3_lo, k3_hi = _zslice_bounds(Val(P), Val(2), sub)
    em_acc = zero(T); fx_acc = zero(T); fy_acc = zero(T); fz_acc = zero(T)

    if use_smem
        if TWOTILE
            use_cp && _cp_async_wait_all!()
            sync_threads()
            base0 = (d1 - dmin1 + x_sh) + nx_t * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
            warp_has_d = block_has_d && vote_any_sync(0xffffffff, has_d)
            if !warp_has_d
                if active
                    e0, gx, gy, gz = _gather3d_smem_zslice(tile_q, base0, nx_t, nxy_t, w1, dw1, w2, dw2, w3, dw3, k3_lo, k3_hi, Val(ENERGY))
                    ENERGY && (em_acc = qi * e0)
                    fx_acc = qi * gx; fy_acc = qi * gy; fz_acc = qi * gz
                end
            elseif !block_has_q
                if has_d
                    e0, gx, gy, gz = _gather3d_smem_zslice(tile_d, base0, nx_t, nxy_t, w1, dw1, w2, dw2, w3, dw3, k3_lo, k3_hi, Val(ENERGY))
                    ENERGY && (em_acc = s6i * e0)
                    fx_acc = s6i * gx; fy_acc = s6i * gy; fz_acc = s6i * gz
                end
            elseif active
                em_acc, fx_acc, fy_acc, fz_acc = _gather3d_dual_smem_zslice(
                    tile_q, tile_d, base0, nx_t, nxy_t, qi, s6i, w1, dw1, w2, dw2, w3, dw3, k3_lo, k3_hi, Val(ENERGY))
            end
        else
            if block_has_q
                use_cp && _cp_async_wait_all!()
                sync_threads()
                base0 = (d1 - dmin1 + x_sh) + nx_t * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
                if has_q
                    e0, gx, gy, gz = _gather3d_smem_zslice(tile_q, base0, nx_t, nxy_t, w1, dw1, w2, dw2, w3, dw3, k3_lo, k3_hi, Val(ENERGY))
                    ENERGY && (em_acc = qi * e0)
                    fx_acc = qi * gx; fy_acc = qi * gy; fz_acc = qi * gz
                end
            end
            if block_has_d
                block_has_q && sync_threads()
                _, use_cp_d, x_sh_d, nx_td, nxy_td = _smem_preload_gather_tile!(
                    tile_q, gd_raw, gd_ro, ref1, ref2, ref3, dmin1, dmin2, dmin3,
                    nx, ny, nz, nvox64, K1, K2, K3, k1k2, tid0, Val(DUAL_TPA2_THREADS), cap, cp_v)
                use_cp_d && _cp_async_wait_all!()
                sync_threads()
                base_d = (d1 - dmin1 + x_sh_d) + nx_td * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
                if has_d
                    e0, gx, gy, gz = _gather3d_smem_zslice(tile_q, base_d, nx_td, nxy_td, w1, dw1, w2, dw2, w3, dw3, k3_lo, k3_hi, Val(ENERGY))
                    ENERGY && (em_acc = muladd(s6i, e0, em_acc))
                    fx_acc = muladd(s6i, gx, fx_acc); fy_acc = muladd(s6i, gy, fy_acc); fz_acc = muladd(s6i, gz, fz_acc)
                end
            end
        end
    elseif active
        em_acc, fx_acc, fy_acc, fz_acc = _gather3d_dual_glob_zslice(
            gq_ro, gd_ro, b1, b2, b3, K1, K2, K3, k1k2, qi, s6i, w1, dw1, w2, dw2, w3, dw3, k3_lo, k3_hi, Val(ENERGY))
    end

    fx_acc += shfl_xor_sync(0xffffffff, fx_acc, Int32(1))
    fy_acc += shfl_xor_sync(0xffffffff, fy_acc, Int32(1))
    fz_acc += shfl_xor_sync(0xffffffff, fz_acc, Int32(1))
    ENERGY && (em_acc += shfl_xor_sync(0xffffffff, em_acc, Int32(1)))
    return em_acc, fx_acc, fy_acc, fz_acc
end

@inline function _gather_dual_tpa2_atom_entry!(fx, fy, fz, fc_out, fc_scale::Float32, Epot,
                                               rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box,
                                               K1::Int32, K2::Int32, K3::Int32, stencil, bgq_v::Float64, bgd_v::Float64,
                                               ::Val{P}, cap, ::Val{TWOTILE}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {P,TWOTILE,ENERGY,SET}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    q = _const_ro(q); s6 = _const_ro(s6); perm = _const_ro(perm); nsup = _const_ro(nsup)
    grid_q = _const_ro(grid_q); grid_d = _const_ro(grid_d); box = _const_ro(box)
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return nothing
    T = eltype(grid_q); Tr = eltype(rx)
    tid0, atom, sub, warp_id, lane, _ = _tpa_tid_decode(Val(2))
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, Tr, T, lane)
    slot = (S_id - Int32(1)) * Int32(64) + atom + Int32(1)
    @inbounds i = perm[slot]
    xi = zero(Tr); yi = zero(Tr); zi = zero(Tr); qi = zero(T); s6i = zero(T)
    if i != Int32(0)
        @inbounds (xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = T(q[i]); s6i = T(s6[i]))
    end
    has_q = (i != Int32(0)) & (qi != zero(T)); has_d = (i != Int32(0)) & (s6i != zero(T))
    em_acc, fx_acc, fy_acc, fz_acc = _gather_dual_tpa2_body(
        xi, yi, zi, qi, s6i, has_q, has_d, grid_q, grid_d, box,
        inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz,
        K1, K2, K3, stencil, S_id, tid0, sub, warp_id, lane, nothing,
        Val(P), cap, Val(TWOTILE), Val(ENERGY))
    if sub == Int32(0)
        if fc_out !== nothing
            _write_dual_fc_out!(fc_out, fc_scale, Epot, perm, slot, qi, s6i, has_q | has_d,
                                fx_acc, fy_acc, fz_acc, em_acc, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz,
                                bgq_v, bgd_v, f_scale, Val(ENERGY), Val(SET), box)
        elseif i != Int32(0)
            _write_dual_gather_inv_out!(fx, fy, fz, Epot, i, qi, s6i, has_q | has_d,
                                        fx_acc, fy_acc, fz_acc, em_acc, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz,
                                        bgq_v, bgd_v, f_scale, Val(ENERGY), Val(SET), box)
        end
    end
    return nothing
end

@inline function _gather_dual_tpa2_posq_entry!(fx, fy, fz, fc_out, fc_scale::Float32, Epot,
                                               posq, s6_slot, perm, nsup, grid_q, grid_d, box,
                                               K1::Int32, K2::Int32, K3::Int32, stencil, bgq_v::Float64, bgd_v::Float64, bc,
                                               ::Val{P}, cap, ::Val{TWOTILE}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {P,TWOTILE,ENERGY,SET}
    s6_slot = _const_ro(s6_slot); nsup = _const_ro(nsup)
    grid_q = _const_ro(grid_q); grid_d = _const_ro(grid_d); box = _const_ro(box)
    perm !== nothing && (perm = _const_ro(perm))
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return nothing
    tid0, atom, sub, warp_id, lane, _ = _tpa_tid_decode(Val(2))
    slot = (S_id - Int32(1)) * Int32(64) + atom + Int32(1)
    xi, yi, zi, qi = _ldg_posq(posq, slot)
    @inbounds s6i = s6_slot[slot]
    T = typeof(xi)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, T, T, lane)
    if fc_out !== nothing
        live = isfinite(xi)
        has_q = live & (qi != zero(T)); has_d = live & (s6i != zero(T))
        em_acc, fx_acc, fy_acc, fz_acc = _gather_dual_tpa2_body(
            xi, yi, zi, qi, s6i, has_q, has_d, grid_q, grid_d, box,
            inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz,
            K1, K2, K3, stencil, S_id, tid0, sub, warp_id, lane, bc,
            Val(P), cap, Val(TWOTILE), Val(ENERGY))
        sub == Int32(0) && _write_dual_fc_out!(fc_out, fc_scale, Epot, perm, slot, qi, s6i, has_q | has_d,
                                               fx_acc, fy_acc, fz_acc, em_acc, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz,
                                               bgq_v, bgd_v, f_scale, Val(ENERGY), Val(SET), box)
    else
        @inbounds i = perm[slot]
        live = (i != Int32(0)) & isfinite(xi)
        has_q = live & (qi != zero(T)); has_d = live & (s6i != zero(T))
        em_acc, fx_acc, fy_acc, fz_acc = _gather_dual_tpa2_body(
            xi, yi, zi, qi, s6i, has_q, has_d, grid_q, grid_d, box,
            inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz,
            K1, K2, K3, stencil, S_id, tid0, sub, warp_id, lane, bc,
            Val(P), cap, Val(TWOTILE), Val(ENERGY))
        (sub == Int32(0) && i != Int32(0)) && _write_dual_gather_inv_out!(
            fx, fy, fz, Epot, i, qi, s6i, has_q | has_d, fx_acc, fy_acc, fz_acc, em_acc,
            K1, K2, K3, inv_Lx, inv_Ly, inv_Lz, bgq_v, bgd_v, f_scale, Val(ENERGY), Val(SET), box)
    end
    return nothing
end

# Non-default-arg GPU kernel entrypoints (0 B PTX .local ABI spill).
function _gather_dual_tpa2_atom_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                        grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32, stencil::S, bgq_v::Float64, bgd_v::Float64,
                                        ::Val{P}, cap, ::Val{TWOTILE}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,P,TWOTILE,ENERGY,SET}
    _gather_dual_tpa2_atom_entry!(fx, fy, fz, nothing, 0.0f0, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box,
                                  K1, K2, K3, stencil, bgq_v, bgd_v, Val(P), cap, Val(TWOTILE), Val(ENERGY), Val(SET), f_scale)
    return
end

function _gather_dual_tpa2_posq_kernel!(fx, fy, fz, Epot, posq, s6_slot, perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                        grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32, stencil::S, bgq_v::Float64, bgd_v::Float64, bc,
                                        ::Val{P}, cap, ::Val{TWOTILE}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,P,TWOTILE,ENERGY,SET}
    _gather_dual_tpa2_posq_entry!(fx, fy, fz, nothing, 0.0f0, Epot, posq, s6_slot, perm, nsup, grid_q, grid_d, box,
                                  K1, K2, K3, stencil, bgq_v, bgd_v, bc, Val(P), cap, Val(TWOTILE), Val(ENERGY), Val(SET), f_scale)
    return
end

function _gather_dual_tpa2_atom_fc_kernel!(fc_out, fc_scale::Float32, Epot, rx, ry, rz, q, s6, perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                           grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32, stencil::S, bgq_v::Float64, bgd_v::Float64,
                                           ::Val{P}, cap, ::Val{TWOTILE}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,P,TWOTILE,ENERGY,SET}
    _gather_dual_tpa2_atom_entry!(nothing, nothing, nothing, fc_out, fc_scale, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box,
                                  K1, K2, K3, stencil, bgq_v, bgd_v, Val(P), cap, Val(TWOTILE), Val(ENERGY), Val(SET), f_scale)
    return
end

function _gather_dual_tpa2_posq_fc_kernel!(fc_out, fc_scale::Float32, Epot, posq, s6_slot, perm, nsup::CuDeviceVector{Int32},
                                           grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32, stencil::S, bgq_v::Float64, bgd_v::Float64, bc,
                                           ::Val{P}, cap, ::Val{TWOTILE}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,P,TWOTILE,ENERGY,SET}
    _gather_dual_tpa2_posq_entry!(nothing, nothing, nothing, fc_out, fc_scale, Epot, posq, s6_slot, perm, nsup, grid_q, grid_d, box,
                                  K1, K2, K3, stencil, bgq_v, bgd_v, bc, Val(P), cap, Val(TWOTILE), Val(ENERGY), Val(SET), f_scale)
    return
end

# -------------------------
# Launchers (dynamic SMEM `cap::Int32` + `shmem` for two-tile P = 4, 5 & sequential TPA2 P = 4, 5, 6)
# -------------------------
function _launch_spread_dual_tpa2_cap!(grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box,
                                       K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int,
                                       ::Val{P}, cap::Integer, ::Val{TWOTILE};
                                       posq=nothing, s6_slot=nothing, bc=nothing) where {P,TWOTILE}
    T = eltype(grid_q); ElemT = T === Float32 ? Int32 : T
    cap_i32 = Int32(cap); shmem = _mesh_tile_shmem_bytes(ElemT, cap_i32, TWOTILE ? 2 : 1)
    bc_use = (bc !== nothing && length(bc[1]) >= nsmax) ? (bc[1], bc[2], bc[3]) : nothing
    if posq !== nothing && s6_slot !== nothing
        box_d = _prep_mesh_box(box, T, T)
        k = @cuda launch=false _spread_dual_tpa2_posq_kernel!(grid_q, grid_d, posq, s6_slot, nsup, box_d, K1, K2, K3, stencil, bc_use, Val(P), cap_i32, Val(TWOTILE))
        _configure_mesh_smem!(k, shmem)
        k(grid_q, grid_d, posq, s6_slot, nsup, box_d, K1, K2, K3, stencil, bc_use, Val(P), cap_i32, Val(TWOTILE); threads=DUAL_TPA2_THREADS, blocks=nsmax, shmem)
    else
        box_d = _prep_mesh_box(box, eltype(rx), T)
        k = @cuda launch=false _spread_dual_tpa2_atom_kernel!(grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box_d, K1, K2, K3, stencil, Val(P), cap_i32, Val(TWOTILE))
        _configure_mesh_smem!(k, shmem)
        k(grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box_d, K1, K2, K3, stencil, Val(P), cap_i32, Val(TWOTILE); threads=DUAL_TPA2_THREADS, blocks=nsmax, shmem)
    end
    return nothing
end
_launch_spread_dual_tpa2_cap!(grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box,
                              K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int,
                              ::Val{P}, ::Val{CAP}, ::Val{TWOTILE}; kwargs...) where {P,CAP,TWOTILE} =
    _launch_spread_dual_tpa2_cap!(grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box, K1, K2, K3, stencil, nsmax, Val(P), CAP, Val(TWOTILE); kwargs...)

function _launch_spread_dual_tpa2!(grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box,
                                   K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int, ::Val{P};
                                   posq=nothing, s6_slot=nothing, bc=nothing, nvox_act=nothing) where {P}
    T = eltype(grid_q)
    N = rx !== nothing ? length(rx) : (perm !== nothing ? length(perm) : length(posq))
    mode, cap = _dual_mode_cap_v15_dev(P, T, N, K1, K2, K3, nvox_act)
    if mode === :two_tile
        _launch_spread_dual_tpa2_cap!(grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box, K1, K2, K3, stencil, nsmax, Val(P), cap, Val(true); posq, s6_slot, bc)
    else
        _launch_spread_dual_tpa2_cap!(grid_q, grid_d, rx, ry, rz, q, s6, perm, nsup, box, K1, K2, K3, stencil, nsmax, Val(P), cap, Val(false); posq, s6_slot, bc)
    end
    return nothing
end

function _launch_gather_dual_tpa2_cap!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup,
                                       grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32,
                                       stencil, bgq_v::Float64, bgd_v::Float64, nsmax::Int,
                                       ::Val{P}, cap::Integer, ::Val{TWOTILE}, ::Val{ENERGY}, ::Val{SET};
                                       posq=nothing, s6_slot=nothing, bc=nothing,
                                       f_scale=nothing, launch::Bool=true,
                                       fc_out=nothing, fc_scale::Real=0.0) where {P,TWOTILE,ENERGY,SET}
    T = eltype(grid_q); cap_i32 = Int32(cap); shmem = _mesh_tile_shmem_bytes(T, cap_i32, TWOTILE ? 2 : 1)
    bc_use = (bc !== nothing && length(bc[1]) >= nsmax) ? (bc[1], bc[2], bc[3]) : nothing
    grid_q = _maybe_cpasync_grid(grid_q, K1); grid_d = _maybe_cpasync_grid(grid_d, K1)
    if fc_out !== nothing
        fcs = _resolve_fc_scale(fc_out, fc_scale)
        perm_e = ENERGY ? perm : nothing
        if posq !== nothing && s6_slot !== nothing
            box_d = _prep_mesh_box(box, T, T)
            k = @cuda launch=false _gather_dual_tpa2_posq_fc_kernel!(fc_out, fcs, Epot, posq, s6_slot, perm_e, nsup, grid_q, grid_d, box_d, K1, K2, K3, stencil, bgq_v, bgd_v, bc_use, Val(P), cap_i32, Val(TWOTILE), Val(ENERGY), Val(SET), f_scale)
            _configure_mesh_smem!(k, shmem)
            launch && k(fc_out, fcs, Epot, posq, s6_slot, perm_e, nsup, grid_q, grid_d, box_d, K1, K2, K3, stencil, bgq_v, bgd_v, bc_use, Val(P), cap_i32, Val(TWOTILE), Val(ENERGY), Val(SET), f_scale; threads=DUAL_TPA2_THREADS, blocks=nsmax, shmem)
        else
            box_d = _prep_mesh_box(box, eltype(rx), T)
            k = @cuda launch=false _gather_dual_tpa2_atom_fc_kernel!(fc_out, fcs, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box_d, K1, K2, K3, stencil, bgq_v, bgd_v, Val(P), cap_i32, Val(TWOTILE), Val(ENERGY), Val(SET), f_scale)
            _configure_mesh_smem!(k, shmem)
            launch && k(fc_out, fcs, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box_d, K1, K2, K3, stencil, bgq_v, bgd_v, Val(P), cap_i32, Val(TWOTILE), Val(ENERGY), Val(SET), f_scale; threads=DUAL_TPA2_THREADS, blocks=nsmax, shmem)
        end
        return nothing
    end
    if posq !== nothing && s6_slot !== nothing
        box_d = _prep_mesh_box(box, T, T)
        k = @cuda launch=false _gather_dual_tpa2_posq_kernel!(fx, fy, fz, Epot, posq, s6_slot, perm, nsup, grid_q, grid_d, box_d, K1, K2, K3, stencil, bgq_v, bgd_v, bc_use, Val(P), cap_i32, Val(TWOTILE), Val(ENERGY), Val(SET), f_scale)
        _configure_mesh_smem!(k, shmem)
        launch && k(fx, fy, fz, Epot, posq, s6_slot, perm, nsup, grid_q, grid_d, box_d, K1, K2, K3, stencil, bgq_v, bgd_v, bc_use, Val(P), cap_i32, Val(TWOTILE), Val(ENERGY), Val(SET), f_scale; threads=DUAL_TPA2_THREADS, blocks=nsmax, shmem)
    else
        box_d = _prep_mesh_box(box, eltype(rx), T)
        k = @cuda launch=false _gather_dual_tpa2_atom_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box_d, K1, K2, K3, stencil, bgq_v, bgd_v, Val(P), cap_i32, Val(TWOTILE), Val(ENERGY), Val(SET), f_scale)
        _configure_mesh_smem!(k, shmem)
        launch && k(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box_d, K1, K2, K3, stencil, bgq_v, bgd_v, Val(P), cap_i32, Val(TWOTILE), Val(ENERGY), Val(SET), f_scale; threads=DUAL_TPA2_THREADS, blocks=nsmax, shmem)
    end
    return nothing
end
_launch_gather_dual_tpa2_cap!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup,
                              grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32,
                              stencil, bgq_v::Float64, bgd_v::Float64, nsmax::Int,
                              ::Val{P}, ::Val{CAP}, ::Val{TWOTILE}, ::Val{ENERGY}, ::Val{SET}; kwargs...) where {P,CAP,TWOTILE,ENERGY,SET} =
    _launch_gather_dual_tpa2_cap!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box,
                                  K1, K2, K3, stencil, bgq_v, bgd_v, nsmax, Val(P), CAP, Val(TWOTILE), Val(ENERGY), Val(SET); kwargs...)

function _launch_gather_dual_tpa2!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup,
                                   grid_q, grid_d, box, K1::Int32, K2::Int32, K3::Int32,
                                   stencil, bgq_v::Float64, bgd_v::Float64, nsmax::Int,
                                   ::Val{P}, ::Val{ENERGY}, ::Val{SET};
                                   posq=nothing, s6_slot=nothing, bc=nothing, nvox_act=nothing,
                                   f_scale=nothing, launch::Bool=true,
                                   fc_out=nothing, fc_scale::Real=0.0) where {P,ENERGY,SET}
    T = eltype(grid_q)
    N = rx !== nothing ? length(rx) : (perm !== nothing ? length(perm) : length(posq))
    mode, cap = _dual_mode_cap_v15_dev(P, T, N, K1, K2, K3, nvox_act)
    if mode === :two_tile
        _launch_gather_dual_tpa2_cap!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box, K1, K2, K3, stencil, bgq_v, bgd_v, nsmax, Val(P), cap, Val(true), Val(ENERGY), Val(SET); posq, s6_slot, bc, f_scale, launch, fc_out, fc_scale)
    else
        _launch_gather_dual_tpa2_cap!(fx, fy, fz, Epot, rx, ry, rz, q, s6, perm, nsup, grid_q, grid_d, box, K1, K2, K3, stencil, bgq_v, bgd_v, nsmax, Val(P), cap, Val(false), Val(ENERGY), Val(SET); posq, s6_slot, bc, f_scale, launch, fc_out, fc_scale)
    end
    return nothing
end
