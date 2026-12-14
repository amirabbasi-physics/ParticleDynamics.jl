# ==============================================================================
#   Single-Mesh TPA2 / TPA4 SMEM Spread & Gather + Direct Gather -> fc_i64
# ==============================================================================
# Splits z-planes across TPA ∈ {2, 4} threads/atom (`128` / `256` threads/block)
# for P ∈ {4, 5, 6}, sharing `ProlatePiecewiseStencil` LDG.128 LUT evaluations
# across thread pairs via `shfl_xor_sync(0xffffffff, ..., Int32(1))`.
# Preserves Batch 1's Int32 SMEM dynamic-range guard (`_smem_i32_scale_ok`),
# supports `tier 0` (`CAP = 1024`, 4 KiB) + actual-bbox (`sbhx/y/z`) tiering,
# mixed-precision `Tr -> T` coordinates, and direct slot-ordered `Gather -> fc_out`.

# Non-recursive closed-form Horner + pair-shuffle specialization for `BSplineStencil{6}`:
# eliminates the 5-deep recursive `_bspline_upto` tuple allocas (0 B PTX `.local` spill)
# and halves quintic B-spline polynomial work across `(sub & 1)` thread pairs.
@inline function _bspline6_half_val(u::T, is0::Bool) where {T}
    t = u - floor(u)
    x = ifelse(is0, one(T) - t, t)
    inv120 = T(1 / 120)
    x2 = x * x
    a0 = (x2 * x2 * x) * inv120
    a1 = muladd(muladd(muladd(muladd(muladd(T(-5), x, T(5)), x, T(10)), x, T(10)), x, T(5)), x, one(T)) * inv120
    a2 = muladd(muladd(muladd(muladd(muladd(T(10), x, T(-20)), x, T(-20)), x, T(20)), x, T(50)), x, T(26)) * inv120
    return a0, a1, a2
end

@inline function _bspline6_half_both(u::T, is0::Bool) where {T}
    t = u - floor(u)
    x = ifelse(is0, one(T) - t, t)
    inv120 = T(1 / 120); sgn24 = ifelse(is0, T(-1 / 24), T(1 / 24))
    x2 = x * x; x4 = x2 * x2
    a0 = (x4 * x) * inv120
    a1 = muladd(muladd(muladd(muladd(muladd(T(-5), x, T(5)), x, T(10)), x, T(10)), x, T(5)), x, one(T)) * inv120
    a2 = muladd(muladd(muladd(muladd(muladd(T(10), x, T(-20)), x, T(-20)), x, T(20)), x, T(50)), x, T(26)) * inv120
    d0 = x4 * sgn24
    d1 = muladd(muladd(muladd(muladd(T(-5), x, T(4)), x, T(6)), x, T(4)), x, one(T)) * sgn24
    d2 = muladd(muladd(muladd(muladd(T(10), x, T(-16)), x, T(-12)), x, T(8)), x, T(10)) * sgn24
    return a0, a1, a2, d0, d1, d2
end

@inline function _shfl_bs6_recon(a0::T, a1::T, a2::T, is0::Bool) where {T}
    p0 = shfl_xor_sync(0xffffffff, a0, Int32(1))
    p1 = shfl_xor_sync(0xffffffff, a1, Int32(1))
    p2 = shfl_xor_sync(0xffffffff, a2, Int32(1))
    return (ifelse(is0, a0, p0), ifelse(is0, a1, p1), ifelse(is0, a2, p2),
            ifelse(is0, p2, a2), ifelse(is0, p1, a1), ifelse(is0, p0, a0))
end

@inline function _tpa_weights(::BSplineStencil{6}, u1::T, u2::T, u3::T, sub::Int32) where {T}
    is0 = (sub & Int32(1)) == Int32(0)
    x0, x1, x2 = _bspline6_half_val(u1, is0)
    y0, y1, y2 = _bspline6_half_val(u2, is0)
    z0, z1, z2 = _bspline6_half_val(u3, is0)
    return _shfl_bs6_recon(x0, x1, x2, is0), _shfl_bs6_recon(y0, y1, y2, is0), _shfl_bs6_recon(z0, z1, z2, is0)
end

@inline function _tpa_stencil(::BSplineStencil{6}, u1::T, u2::T, u3::T, sub::Int32) where {T}
    is0 = (sub & Int32(1)) == Int32(0)
    x0, x1, x2, dx0, dx1, dx2 = _bspline6_half_both(u1, is0)
    y0, y1, y2, dy0, dy1, dy2 = _bspline6_half_both(u2, is0)
    z0, z1, z2, dz0, dz1, dz2 = _bspline6_half_both(u3, is0)
    return _shfl_bs6_recon(x0, x1, x2, is0), _shfl_bs6_recon(dx0, dx1, dx2, is0),
           _shfl_bs6_recon(y0, y1, y2, is0), _shfl_bs6_recon(dy0, dy1, dy2, is0),
           _shfl_bs6_recon(z0, z1, z2, is0), _shfl_bs6_recon(dz0, dz1, dz2, is0)
end

@inline function _weights_tpa1(::BSplineStencil{6}, u::T) where {T}
    a0, a1, a2 = _bspline6_half_val(u, true)
    b0, b1, b2 = _bspline6_half_val(u, false)
    return (a0, a1, a2, b2, b1, b0)
end
@inline _weights_p6_tpa1(s::BSplineStencil{6}, u::T) where {T} = _weights_tpa1(s, u)
@inline function _stencil_tpa1(::BSplineStencil{6}, u::T) where {T}
    a0, a1, a2, da0, da1, da2 = _bspline6_half_both(u, true)
    b0, b1, b2, db0, db1, db2 = _bspline6_half_both(u, false)
    return (a0, a1, a2, b2, b1, b0), (da0, da1, da2, db2, db1, db0)
end

@inline function _tpa_tid_decode(::Val{TPA}) where {TPA}
    tid0 = threadIdx().x - Int32(1)
    sh = TPA == 2 ? Int32(1) : Int32(2)
    lane = tid0 & Int32(31)
    return tid0, tid0 >> sh, tid0 & Int32(TPA - 1), tid0 >> Int32(5), lane, lane >> sh
end

@inline function _zslice_bounds(::Val{P}, ::Val{TPA}, sub::Int32) where {P,TPA}
    if TPA == 2
        half = Int32((P + 1) ÷ 2)
        return ifelse(sub == Int32(0), Int32(0), half), ifelse(sub == Int32(0), half - Int32(1), Int32(P - 1))
    elseif P == 4
        return sub, sub
    elseif P == 5
        return ifelse(sub == Int32(0), Int32(0), sub + Int32(1)), sub + Int32(1)
    else
        lo = ifelse(sub < Int32(2), sub << Int32(1), sub + Int32(2))
        return lo, ifelse(sub < Int32(2), lo + Int32(1), lo)
    end
end

function _gen_tpa_xy_spread(P::Int, i32_quant::Bool)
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

@generated _spread_tpa_xy_i32!(tile, bz::Int32, qw1::NTuple{P,Float32}, xoff::NTuple{P,Int32},
                               w2::NTuple{P,Float32}, yoff::NTuple{P,Int32}, w3k::Float32) where {P} =
    _gen_tpa_xy_spread(P, true)
@generated _spread_tpa_xy_fp!(tile, bz::Int32, qw1::NTuple{P,T}, xoff::NTuple{P,Int32},
                              w2::NTuple{P,T}, yoff::NTuple{P,Int32}, w3k::T) where {P,T} =
    _gen_tpa_xy_spread(P, false)

@inline function _rot_tpa_xy(::Val{4}, atom_w::Int32, nx::Int32, w1::NTuple{4,T}, w2::NTuple{4,T}) where {T}
    xr = atom_w & Int32(3); yr = (atom_w >> Int32(2)) & Int32(3)
    return _rot4(w1, xr), _rot4((Int32(0), Int32(1), Int32(2), Int32(3)), xr),
           _rot4(w2, yr), _rot4((Int32(0), nx, nx + nx, Int32(3) * nx), yr)
end
@inline function _rot_tpa_xy(::Val{5}, atom_w::Int32, nx::Int32, w1::NTuple{5,T}, w2::NTuple{5,T}) where {T}
    q5 = (atom_w * Int32(13)) >> Int32(6)
    xr = atom_w - Int32(5) * q5
    yr = ifelse(q5 >= Int32(5), q5 - Int32(5), q5)
    return _rot5(w1, xr), _rot5((Int32(0), Int32(1), Int32(2), Int32(3), Int32(4)), xr),
           _rot5(w2, yr), _rot5((Int32(0), nx, nx + nx, Int32(3) * nx, Int32(4) * nx), yr)
end
@inline function _rot_tpa_xy(::Val{6}, atom_w::Int32, nx::Int32, w1::NTuple{6,T}, w2::NTuple{6,T}) where {T}
    q6 = (atom_w * Int32(11)) >> Int32(6)
    xr = atom_w - Int32(6) * q6
    return _rot6(w1, xr), _rot6((Int32(0), Int32(1), Int32(2), Int32(3), Int32(4), Int32(5)), xr),
           _rot6(w2, q6), _rot6((Int32(0), nx, nx + nx, Int32(3) * nx, Int32(4) * nx, Int32(5) * nx), q6)
end

@inline function _spread_tile_zslice!(tile, base0::Int32, nx::Int32, nxy::Int32, qval::T,
                                      w1::NTuple{P,T}, w2::NTuple{P,T}, w3::NTuple{P,T},
                                      atom_w::Int32, k3_lo::Int32, k3_hi::Int32, ::Val{P}) where {P,T}
    w1_r, xoff, w2_r, yoff = _rot_tpa_xy(Val(P), atom_w, nx, w1, w2)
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

@inline function _spread_glob_zslice!(grid, b1::Int32, b2::Int32, b3::Int32,
                                      K1::Int32, K2::Int32, K3::Int32, k1k2::Int32,
                                      qval::T, w1::NTuple{P,T}, w2::NTuple{P,T}, w3::NTuple{P,T},
                                      k3_lo::Int32, k3_hi::Int32) where {P,T}
    k3 = k3_lo
    while k3 <= k3_hi
        zk = k1k2 * _wrap_node(b3 + k3, K3) + Int32(1)
        w3k = _tsel(w3, k3)
        for k2 in Int32(0):Int32(P - 1)
            yz = zk + K1 * _wrap_node(b2 + k2, K2)
            q23 = qval * _tsel(w2, k2) * w3k
            for k1 in Int32(0):Int32(P - 1)
                Definitions.@red grid[yz + _wrap_node(b1 + k1, K1)] += q23 * _tsel(w1, k1)
            end
        end
        k3 += Int32(1)
    end
    return nothing
end

@inline function _gather3d_smem_zslice(tile, base0::Int32, nx::Int32, nxy::Int32,
                                       w1::NTuple{P,T}, dw1::NTuple{P,T},
                                       w2::NTuple{P,T}, dw2::NTuple{P,T},
                                       w3::NTuple{P,T}, dw3::NTuple{P,T},
                                       k3_lo::Int32, k3_hi::Int32, ::Val{ENERGY}) where {P,T,ENERGY}
    phi = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    bz = base0 + k3_lo * nxy
    j3 = k3_lo
    while j3 <= k3_hi
        sy0, syx, syy = _xygather_smem(tile, bz, nx, w1, dw1, w2, dw2)
        w3j = _tsel(w3, j3); dw3j = _tsel(dw3, j3)
        ENERGY && (phi = muladd(w3j, sy0, phi))
        gx = muladd(w3j, syx, gx); gy = muladd(w3j, syy, gy); gz = muladd(dw3j, sy0, gz)
        bz += nxy; j3 += Int32(1)
    end
    return phi, gx, gy, gz
end

@inline function _gather3d_glob_zslice(grid, b1::Int32, b2::Int32, b3::Int32,
                                       K1::Int32, K2::Int32, K3::Int32, k1k2::Int32,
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
                c = @inbounds grid[yz + _wrap_node(b1 + j1, K1)]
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
# Single-mesh TPA2 / TPA4 Spread body & kernels
# -------------------------
@inline function _spread_tpa_body!(grid, xi::Tr, yi::Tr, zi::Tr, qi::T, active::Bool,
                                   box, inv_Lx_r::Tr, inv_Ly_r::Tr, inv_Lz_r::Tr,
                                   inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                   K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                   S_id::Int32, tid0::Int32, sub::Int32, warp_id::Int32,
                                   lane::Int32, atom_w::Int32, bc,
                                   ::Val{P}, cap, ::Val{TPA}) where {Tr,T,S,P,TPA}
    NWARPS = TPA == 2 ? 4 : 8
    THREADS = TPA == 2 ? SPREAD_TPA2_THREADS : SPREAD_TPA4_THREADS
    tile = _mesh_smem_tile(T === Float32 ? Int32 : T, cap)
    cap_i32 = _cap_i32(cap)

    b1, t1, b2, t2, b3, t3 = active ? _mesh_xyz_cells(stencil, xi, yi, zi, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T) :
                                      (Int32(0), zero(T), Int32(0), zero(T), Int32(0), zero(T))

    ref1, ref2, ref3 = _smem_ref_or_pick_box(bc, b1, b2, b3, active & (sub == Int32(0)), box, inv_Lx, inv_Ly, inv_Lz,
                                             K1, K2, K3, stencil, S_id, lane, warp_id, Val(NWARPS))
    ref1 < Int32(0) && return nothing

    qm = (T === Float32 && active) ? abs(Float32(qi)) : 0.0f0
    qmn = (T === Float32 && active) ? qm : _DR_MIN_SENTINEL
    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, qmax, qmin = _smem_tile_bbox(
        b1, b2, b3, ref1, ref2, ref3, active, K1, K2, K3, Int32(P), lane, warp_id,
        qm, qmn, Val(NWARPS), Val(TPA), Val(T === Float32 ? 1 : 0))
    nx <= Int32(0) && return nothing

    scale_ok = T === Float32 ? _smem_i32_scale_ok(qmax, qmin) : true
    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(cap_i32)) & scale_ok
    scale_q = (T === Float32 && use_smem) ? (16777216.0f0 / qmax) : 1.0f0

    nx_s = nx; nxy_s = nx * ny; nvox_s = unsafe_trunc(Int32, nvox64)
    if use_smem
        nx_s, nxy_s, nvox_s = _spread_pad_x(nx, ny, nz, K1, cap_i32)
        _smem_zero_tile!(tile, nvox_s, tid0, Val(THREADS), Val(true))
    end
    w1, w2, w3 = _tpa_weights(stencil, t1, t2, t3, sub)
    k3_lo, k3_hi = _zslice_bounds(Val(P), Val(TPA), sub)

    if use_smem
        sync_threads()
        if active
            base0 = (d1 - dmin1) + nx_s * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
            _spread_tile_zslice!(tile, base0, nx_s, nxy_s, T === Float32 ? (qi * scale_q) : qi,
                                 w1, w2, w3, atom_w, k3_lo, k3_hi, Val(P))
        end
        sync_threads()
        inv_scale_q = T === Float32 ? (qmax * 5.9604645f-8) : 1.0f0
        _smem_flush_tile!(grid, tile, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nxy_s, nvox_s,
                          K1, K2, K3, tid0, inv_scale_q, Val(THREADS), Val(T === Float32), nx_s)
    elseif active
        _spread_glob_zslice!(grid, b1, b2, b3, K1, K2, K3, K1 * K2, qi, w1, w2, w3, k3_lo, k3_hi)
    end
    return nothing
end

function _spread_tpa_atom_kernel!(grid, rx, ry, rz, q, perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                  box, K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                  ::Val{P}, cap, ::Val{TPA}) where {S,P,TPA}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q)
    perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return
    T = eltype(grid); Tr = eltype(rx)
    tid0, atom, sub, warp_id, lane, atom_w = _tpa_tid_decode(Val(TPA))
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, Tr, T, lane)
    @inbounds i = perm[(S_id - Int32(1)) * Int32(64) + atom + Int32(1)]
    xi = zero(Tr); yi = zero(Tr); zi = zero(Tr); qi = zero(T)
    if i != Int32(0)
        @inbounds (xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = T(q[i]))
    end
    _spread_tpa_body!(grid, xi, yi, zi, qi, (i != Int32(0)) & (qi != zero(T)),
                      box, inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz,
                      K1, K2, K3, stencil, S_id, tid0, sub, warp_id, lane, atom_w, nothing, Val(P), cap, Val(TPA))
    return
end

function _spread_tpa_posq_kernel!(grid, posq, nsup::CuDeviceVector{Int32}, box,
                                  K1::Int32, K2::Int32, K3::Int32, stencil::S, bc,
                                  ::Val{P}, cap, ::Val{TPA}) where {S,P,TPA}
    nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return
    tid0, atom, sub, warp_id, lane, atom_w = _tpa_tid_decode(Val(TPA))
    xi, yi, zi, qi = _ldg_posq(posq, (S_id - Int32(1)) * Int32(64) + atom + Int32(1))
    T = typeof(xi)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, T, T, lane)
    _spread_tpa_body!(grid, xi, yi, zi, qi, isfinite(xi) & (qi != zero(T)),
                      box, inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz,
                      K1, K2, K3, stencil, S_id, tid0, sub, warp_id, lane, atom_w, bc, Val(P), cap, Val(TPA))
    return
end

function _spread_tpa_posq_s6_kernel!(grid, posq, s6_slot, nsup::CuDeviceVector{Int32}, box,
                                     K1::Int32, K2::Int32, K3::Int32, stencil::S, bc,
                                     ::Val{P}, cap, ::Val{TPA}) where {S,P,TPA}
    s6_slot = _const_ro(s6_slot); nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return
    tid0, atom, sub, warp_id, lane, atom_w = _tpa_tid_decode(Val(TPA))
    slot = (S_id - Int32(1)) * Int32(64) + atom + Int32(1)
    xi, yi, zi, _ = _ldg_posq(posq, slot)
    @inbounds wi = s6_slot[slot]
    T = typeof(xi)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, T, T, lane)
    _spread_tpa_body!(grid, xi, yi, zi, wi, isfinite(xi) & (wi != zero(T)),
                      box, inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz,
                      K1, K2, K3, stencil, S_id, tid0, sub, warp_id, lane, atom_w, bc, Val(P), cap, Val(TPA))
    return
end

# -------------------------
# Single-mesh TPA2 / TPA4 Gather body & kernels (standard + direct `fc_out`)
# -------------------------
@inline function _gather_tpa_body(xi::Tr, yi::Tr, zi::Tr, active::Bool, grid,
                                  box, inv_Lx_r::Tr, inv_Ly_r::Tr, inv_Lz_r::Tr,
                                  inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                  K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                  S_id::Int32, tid0::Int32, sub::Int32, warp_id::Int32, lane::Int32,
                                  bc, ::Val{P}, cap, ::Val{TPA}, ::Val{ENERGY}) where {Tr,T,S,P,TPA,ENERGY}
    NWARPS = TPA == 2 ? 4 : 8
    THREADS = TPA == 2 ? GATHER_TPA2_THREADS : GATHER_TPA4_THREADS
    cp_v = _grid_cpasync_val(grid); grid_raw = _unwrap_grid_raw(grid); grid_ro = _const_ro(grid_raw)
    tile = _gather_smem_tile_alloc(T, cap, cp_v)

    b1, t1, b2, t2, b3, t3 = active ? _mesh_xyz_cells(stencil, xi, yi, zi, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T) :
                                      (Int32(0), zero(T), Int32(0), zero(T), Int32(0), zero(T))

    ref1, ref2, ref3 = _smem_ref_or_pick_box(bc, b1, b2, b3, active & (sub == Int32(0)), box, inv_Lx, inv_Ly, inv_Lz,
                                             K1, K2, K3, stencil, S_id, lane, warp_id, Val(NWARPS))
    ref1 < Int32(0) && return zero(T), zero(T), zero(T), zero(T)

    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, _, _ = _smem_tile_bbox(
        b1, b2, b3, ref1, ref2, ref3, active, K1, K2, K3, Int32(P), lane, warp_id,
        0.0f0, 0.0f0, Val(NWARPS), Val(TPA), Val(0))
    nx <= Int32(0) && return zero(T), zero(T), zero(T), zero(T)

    k1k2 = K1 * K2
    use_smem, use_cp, x_shift, nx_t, nxy_t = _smem_preload_gather_tile!(
        tile, grid_raw, grid_ro, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64,
        K1, K2, K3, k1k2, tid0, Val(THREADS), cap, cp_v)

    w1, dw1, w2, dw2, w3, dw3 = _tpa_stencil(stencil, t1, t2, t3, sub)
    k3_lo, k3_hi = _zslice_bounds(Val(P), Val(TPA), sub)

    phi = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    if use_smem
        use_cp && _cp_async_wait_all!()
        sync_threads()
        if active
            base0 = (d1 - dmin1 + x_shift) + nx_t * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
            phi, gx, gy, gz = _gather3d_smem_zslice(tile, base0, nx_t, nxy_t, w1, dw1, w2, dw2, w3, dw3, k3_lo, k3_hi, Val(ENERGY))
        end
    elseif active
        phi, gx, gy, gz = _gather3d_glob_zslice(grid_ro, b1, b2, b3, K1, K2, K3, k1k2, w1, dw1, w2, dw2, w3, dw3, k3_lo, k3_hi, Val(ENERGY))
    end

    gx += shfl_xor_sync(0xffffffff, gx, Int32(1)); gy += shfl_xor_sync(0xffffffff, gy, Int32(1))
    gz += shfl_xor_sync(0xffffffff, gz, Int32(1)); ENERGY && (phi += shfl_xor_sync(0xffffffff, phi, Int32(1)))
    if TPA == 4
        gx += shfl_xor_sync(0xffffffff, gx, Int32(2)); gy += shfl_xor_sync(0xffffffff, gy, Int32(2))
        gz += shfl_xor_sync(0xffffffff, gz, Int32(2)); ENERGY && (phi += shfl_xor_sync(0xffffffff, phi, Int32(2)))
    end
    return phi, gx, gy, gz
end

@inline function _write_single_fc_out!(fc_out, fc_scale::Float32, Epot, perm, slot::Int32,
                                       qi::T, active::Bool, phi::T, gx::T, gy::T, gz::T,
                                       K1::Int32, K2::Int32, K3::Int32, inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                       bg_v::Float64, f_scale, ::Val{ENERGY}, ::Val{SET},
                                       box=nothing) where {T,ENERGY,SET}
    if active
        qfs = _apply_fscale(qi, f_scale)
        cx, cy, cz = _mesh_grad_to_cart(qfs * gx, qfs * gy, qfs * gz, K1, K2, K3, box, inv_Lx, inv_Ly, inv_Lz)
        _accum_fc_slot!(fc_out, slot, -cx, -cy, -cz, fc_scale)
    end
    if ENERGY && Epot !== nothing && perm !== nothing
        @inbounds i = perm[slot]
        if i != Int32(0)
            bg = bg_v != 0.0 ? T(bg_v * (Float64(inv_Lx) * Float64(inv_Ly) * Float64(inv_Lz))) : zero(T)
            em = active ? (T(0.5) * qi * phi + bg * qi) : zero(T)
            @inbounds (SET ? (Epot[i] = em) : (active && (Epot[i] += em)))
        end
    end
    return nothing
end

@inline function _gather_tpa_atom_entry!(fx, fy, fz, fc_out, fc_scale::Float32, Epot,
                                         rx, ry, rz, q, perm, nsup, grid, box,
                                         K1::Int32, K2::Int32, K3::Int32, stencil, bg_v::Float64,
                                         ::Val{P}, cap, ::Val{TPA}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {P,TPA,ENERGY,SET}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q)
    perm = _const_ro(perm); nsup = _const_ro(nsup); grid = _const_ro(grid); box = _const_ro(box)
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return nothing
    T = eltype(grid); Tr = eltype(rx)
    tid0, atom, sub, warp_id, lane, _ = _tpa_tid_decode(Val(TPA))
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, Tr, T, lane)
    slot = (S_id - Int32(1)) * Int32(64) + atom + Int32(1)
    @inbounds i = perm[slot]
    xi = zero(Tr); yi = zero(Tr); zi = zero(Tr); qi = zero(T)
    if i != Int32(0)
        @inbounds (xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = T(q[i]))
    end
    active = (i != Int32(0)) & (qi != zero(T))
    phi, gx, gy, gz = _gather_tpa_body(xi, yi, zi, active, grid, box, inv_Lx_r, inv_Ly_r, inv_Lz_r,
                                       inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil,
                                       S_id, tid0, sub, warp_id, lane, nothing, Val(P), cap, Val(TPA), Val(ENERGY))
    if sub == Int32(0)
        if fc_out !== nothing
            _write_single_fc_out!(fc_out, fc_scale, Epot, perm, slot, qi, active, phi, gx, gy, gz,
                                  K1, K2, K3, inv_Lx, inv_Ly, inv_Lz, bg_v, f_scale, Val(ENERGY), Val(SET), box)
        else
            _write_single_gather_out!(fx, fy, fz, Epot, i, qi, phi, gx, gy, gz, K1, K2, K3,
                                      inv_Lx, inv_Ly, inv_Lz, bg_v, f_scale, Val(ENERGY), Val(SET), box)
        end
    end
    return nothing
end

@inline function _gather_tpa_posq_entry!(fx, fy, fz, fc_out, fc_scale::Float32, Epot,
                                         posq, s6_slot, perm, nsup, grid, box,
                                         K1::Int32, K2::Int32, K3::Int32, stencil, bg_v::Float64, bc,
                                         ::Val{P}, cap, ::Val{TPA}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {P,TPA,ENERGY,SET}
    nsup = _const_ro(nsup); grid = _const_ro(grid); box = _const_ro(box)
    s6_slot !== nothing && (s6_slot = _const_ro(s6_slot))
    perm !== nothing && (perm = _const_ro(perm))
    S_id = blockIdx().x
    S_id > (@inbounds nsup[1]) && return nothing
    tid0, atom, sub, warp_id, lane, _ = _tpa_tid_decode(Val(TPA))
    slot = (S_id - Int32(1)) * Int32(64) + atom + Int32(1)
    xi, yi, zi, q_raw = _ldg_posq(posq, slot)
    wi = s6_slot === nothing ? q_raw : (@inbounds s6_slot[slot])
    T = typeof(xi)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, T, T, lane)
    if fc_out !== nothing
        active = isfinite(xi) & (wi != zero(T))
        phi, gx, gy, gz = _gather_tpa_body(xi, yi, zi, active, grid, box, inv_Lx_r, inv_Ly_r, inv_Lz_r,
                                           inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil,
                                           S_id, tid0, sub, warp_id, lane, bc, Val(P), cap, Val(TPA), Val(ENERGY))
        sub == Int32(0) && _write_single_fc_out!(fc_out, fc_scale, Epot, perm, slot, wi, active, phi, gx, gy, gz,
                                                 K1, K2, K3, inv_Lx, inv_Ly, inv_Lz, bg_v, f_scale, Val(ENERGY), Val(SET), box)
    else
        @inbounds i = perm[slot]
        active = (i != Int32(0)) & isfinite(xi) & (wi != zero(T))
        phi, gx, gy, gz = _gather_tpa_body(xi, yi, zi, active, grid, box, inv_Lx_r, inv_Ly_r, inv_Lz_r,
                                           inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil,
                                           S_id, tid0, sub, warp_id, lane, bc, Val(P), cap, Val(TPA), Val(ENERGY))
        sub == Int32(0) && _write_single_gather_out!(fx, fy, fz, Epot, i, wi, phi, gx, gy, gz, K1, K2, K3,
                                                     inv_Lx, inv_Ly, inv_Lz, bg_v, f_scale, Val(ENERGY), Val(SET), box)
    end
    return nothing
end

# Non-default-arg GPU kernel entrypoints (0 B PTX .local ABI spill).
function _gather_tpa_atom_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                  grid, box, K1::Int32, K2::Int32, K3::Int32, stencil::S, bg_v::Float64,
                                  ::Val{P}, cap, ::Val{TPA}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,P,TPA,ENERGY,SET}
    _gather_tpa_atom_entry!(fx, fy, fz, nothing, 0.0f0, Epot, rx, ry, rz, q, perm, nsup, grid, box,
                            K1, K2, K3, stencil, bg_v, Val(P), cap, Val(TPA), Val(ENERGY), Val(SET), f_scale)
    return
end

function _gather_tpa_posq_kernel!(fx, fy, fz, Epot, posq, perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                  grid, box, K1::Int32, K2::Int32, K3::Int32, stencil::S, bg_v::Float64, bc,
                                  ::Val{P}, cap, ::Val{TPA}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,P,TPA,ENERGY,SET}
    _gather_tpa_posq_entry!(fx, fy, fz, nothing, 0.0f0, Epot, posq, nothing, perm, nsup, grid, box,
                            K1, K2, K3, stencil, bg_v, bc, Val(P), cap, Val(TPA), Val(ENERGY), Val(SET), f_scale)
    return
end

function _gather_tpa_posq_s6_kernel!(fx, fy, fz, Epot, posq, s6_slot, perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                     grid, box, K1::Int32, K2::Int32, K3::Int32, stencil::S, bg_v::Float64, bc,
                                     ::Val{P}, cap, ::Val{TPA}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,P,TPA,ENERGY,SET}
    _gather_tpa_posq_entry!(fx, fy, fz, nothing, 0.0f0, Epot, posq, s6_slot, perm, nsup, grid, box,
                            K1, K2, K3, stencil, bg_v, bc, Val(P), cap, Val(TPA), Val(ENERGY), Val(SET), f_scale)
    return
end

function _gather_tpa_atom_fc_kernel!(fc_out, fc_scale::Float32, Epot, rx, ry, rz, q, perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                     grid, box, K1::Int32, K2::Int32, K3::Int32, stencil::S, bg_v::Float64,
                                     ::Val{P}, cap, ::Val{TPA}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,P,TPA,ENERGY,SET}
    _gather_tpa_atom_entry!(nothing, nothing, nothing, fc_out, fc_scale, Epot, rx, ry, rz, q, perm, nsup, grid, box,
                            K1, K2, K3, stencil, bg_v, Val(P), cap, Val(TPA), Val(ENERGY), Val(SET), f_scale)
    return
end

function _gather_tpa_posq_fc_kernel!(fc_out, fc_scale::Float32, Epot, posq, perm, nsup::CuDeviceVector{Int32},
                                     grid, box, K1::Int32, K2::Int32, K3::Int32, stencil::S, bg_v::Float64, bc,
                                     ::Val{P}, cap, ::Val{TPA}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,P,TPA,ENERGY,SET}
    _gather_tpa_posq_entry!(nothing, nothing, nothing, fc_out, fc_scale, Epot, posq, nothing, perm, nsup, grid, box,
                            K1, K2, K3, stencil, bg_v, bc, Val(P), cap, Val(TPA), Val(ENERGY), Val(SET), f_scale)
    return
end

function _gather_tpa_posq_s6_fc_kernel!(fc_out, fc_scale::Float32, Epot, posq, s6_slot, perm, nsup::CuDeviceVector{Int32},
                                        grid, box, K1::Int32, K2::Int32, K3::Int32, stencil::S, bg_v::Float64, bc,
                                        ::Val{P}, cap, ::Val{TPA}, ::Val{ENERGY}, ::Val{SET}, f_scale) where {S,P,TPA,ENERGY,SET}
    _gather_tpa_posq_entry!(nothing, nothing, nothing, fc_out, fc_scale, Epot, posq, s6_slot, perm, nsup, grid, box,
                            K1, K2, K3, stencil, bg_v, bc, Val(P), cap, Val(TPA), Val(ENERGY), Val(SET), f_scale)
    return
end

# -------------------------
# Single-mesh TPA launchers (dynamic SMEM `cap::Int32` + `shmem`)
# -------------------------
function _launch_spread_tpa_cap!(grid, rx, ry, rz, q, perm, nsup, box,
                                 K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int,
                                 ::Val{P}, cap::Integer, ::Val{TPA};
                                 posq=nothing, s6_slot=nothing, bc=nothing) where {P,TPA}
    T = eltype(grid); ElemT = T === Float32 ? Int32 : T
    cap_i32 = Int32(cap); shmem = _mesh_tile_shmem_bytes(ElemT, cap_i32, 1)
    thr = TPA == 2 ? SPREAD_TPA2_THREADS : SPREAD_TPA4_THREADS
    bc_use = (bc !== nothing && length(bc[1]) >= nsmax) ? (bc[1], bc[2], bc[3]) : nothing
    if posq !== nothing && s6_slot !== nothing
        box_d = _prep_mesh_box(box, T, T)
        k = @cuda launch=false _spread_tpa_posq_s6_kernel!(grid, posq, s6_slot, nsup, box_d, K1, K2, K3, stencil, bc_use, Val(P), cap_i32, Val(TPA))
        _configure_mesh_smem!(k, shmem)
        k(grid, posq, s6_slot, nsup, box_d, K1, K2, K3, stencil, bc_use, Val(P), cap_i32, Val(TPA); threads=thr, blocks=nsmax, shmem)
    elseif posq !== nothing
        box_d = _prep_mesh_box(box, T, T)
        k = @cuda launch=false _spread_tpa_posq_kernel!(grid, posq, nsup, box_d, K1, K2, K3, stencil, bc_use, Val(P), cap_i32, Val(TPA))
        _configure_mesh_smem!(k, shmem)
        k(grid, posq, nsup, box_d, K1, K2, K3, stencil, bc_use, Val(P), cap_i32, Val(TPA); threads=thr, blocks=nsmax, shmem)
    else
        box_d = _prep_mesh_box(box, eltype(rx), T)
        k = @cuda launch=false _spread_tpa_atom_kernel!(grid, rx, ry, rz, q, perm, nsup, box_d, K1, K2, K3, stencil, Val(P), cap_i32, Val(TPA))
        _configure_mesh_smem!(k, shmem)
        k(grid, rx, ry, rz, q, perm, nsup, box_d, K1, K2, K3, stencil, Val(P), cap_i32, Val(TPA); threads=thr, blocks=nsmax, shmem)
    end
    return nothing
end
_launch_spread_tpa_cap!(grid, rx, ry, rz, q, perm, nsup, box,
                        K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int,
                        ::Val{P}, ::Val{CAP}, ::Val{TPA}; kwargs...) where {P,CAP,TPA} =
    _launch_spread_tpa_cap!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, Val(P), CAP, Val(TPA); kwargs...)

function _launch_spread_tpa_dispatch!(grid, rx, ry, rz, q, perm, nsup, box,
                                      K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int,
                                      ::Val{P}, cap::Int, tpa::Int;
                                      posq=nothing, s6_slot=nothing, bc=nothing) where {P}
    if tpa == 4
        _launch_spread_tpa_cap!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, Val(P), cap, Val(4); posq, s6_slot, bc)
    else
        _launch_spread_tpa_cap!(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, nsmax, Val(P), cap, Val(2); posq, s6_slot, bc)
    end
    return nothing
end

function _launch_gather_tpa_cap!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup,
                                 grid, box, K1::Int32, K2::Int32, K3::Int32,
                                 stencil, bg_v::Float64, nsmax::Int,
                                 ::Val{P}, cap::Integer, ::Val{TPA}, ::Val{ENERGY}, ::Val{SET};
                                 posq=nothing, s6_slot=nothing, bc=nothing,
                                 f_scale=nothing, launch::Bool=true,
                                 fc_out=nothing, fc_scale::Real=0.0) where {P,TPA,ENERGY,SET}
    T = eltype(grid); cap_i32 = Int32(cap); shmem = _mesh_tile_shmem_bytes(T, cap_i32, 1)
    thr = TPA == 2 ? GATHER_TPA2_THREADS : GATHER_TPA4_THREADS
    bc_use = (bc !== nothing && length(bc[1]) >= nsmax) ? (bc[1], bc[2], bc[3]) : nothing
    grid = _maybe_cpasync_grid(grid, K1)
    if fc_out !== nothing
        fcs = _resolve_fc_scale(fc_out, fc_scale)
        perm_e = ENERGY ? perm : nothing
        if posq !== nothing && s6_slot !== nothing
            box_d = _prep_mesh_box(box, T, T)
            k = @cuda launch=false _gather_tpa_posq_s6_fc_kernel!(fc_out, fcs, Epot, posq, s6_slot, perm_e, nsup, grid, box_d, K1, K2, K3, stencil, bg_v, bc_use, Val(P), cap_i32, Val(TPA), Val(ENERGY), Val(SET), f_scale)
            _configure_mesh_smem!(k, shmem)
            launch && k(fc_out, fcs, Epot, posq, s6_slot, perm_e, nsup, grid, box_d, K1, K2, K3, stencil, bg_v, bc_use, Val(P), cap_i32, Val(TPA), Val(ENERGY), Val(SET), f_scale; threads=thr, blocks=nsmax, shmem)
        elseif posq !== nothing
            box_d = _prep_mesh_box(box, T, T)
            k = @cuda launch=false _gather_tpa_posq_fc_kernel!(fc_out, fcs, Epot, posq, perm_e, nsup, grid, box_d, K1, K2, K3, stencil, bg_v, bc_use, Val(P), cap_i32, Val(TPA), Val(ENERGY), Val(SET), f_scale)
            _configure_mesh_smem!(k, shmem)
            launch && k(fc_out, fcs, Epot, posq, perm_e, nsup, grid, box_d, K1, K2, K3, stencil, bg_v, bc_use, Val(P), cap_i32, Val(TPA), Val(ENERGY), Val(SET), f_scale; threads=thr, blocks=nsmax, shmem)
        else
            box_d = _prep_mesh_box(box, eltype(rx), T)
            k = @cuda launch=false _gather_tpa_atom_fc_kernel!(fc_out, fcs, Epot, rx, ry, rz, q, perm, nsup, grid, box_d, K1, K2, K3, stencil, bg_v, Val(P), cap_i32, Val(TPA), Val(ENERGY), Val(SET), f_scale)
            _configure_mesh_smem!(k, shmem)
            launch && k(fc_out, fcs, Epot, rx, ry, rz, q, perm, nsup, grid, box_d, K1, K2, K3, stencil, bg_v, Val(P), cap_i32, Val(TPA), Val(ENERGY), Val(SET), f_scale; threads=thr, blocks=nsmax, shmem)
        end
        return nothing
    end
    if posq !== nothing && s6_slot !== nothing
        box_d = _prep_mesh_box(box, T, T)
        k = @cuda launch=false _gather_tpa_posq_s6_kernel!(fx, fy, fz, Epot, posq, s6_slot, perm, nsup, grid, box_d, K1, K2, K3, stencil, bg_v, bc_use, Val(P), cap_i32, Val(TPA), Val(ENERGY), Val(SET), f_scale)
        _configure_mesh_smem!(k, shmem)
        launch && k(fx, fy, fz, Epot, posq, s6_slot, perm, nsup, grid, box_d, K1, K2, K3, stencil, bg_v, bc_use, Val(P), cap_i32, Val(TPA), Val(ENERGY), Val(SET), f_scale; threads=thr, blocks=nsmax, shmem)
    elseif posq !== nothing
        box_d = _prep_mesh_box(box, T, T)
        k = @cuda launch=false _gather_tpa_posq_kernel!(fx, fy, fz, Epot, posq, perm, nsup, grid, box_d, K1, K2, K3, stencil, bg_v, bc_use, Val(P), cap_i32, Val(TPA), Val(ENERGY), Val(SET), f_scale)
        _configure_mesh_smem!(k, shmem)
        launch && k(fx, fy, fz, Epot, posq, perm, nsup, grid, box_d, K1, K2, K3, stencil, bg_v, bc_use, Val(P), cap_i32, Val(TPA), Val(ENERGY), Val(SET), f_scale; threads=thr, blocks=nsmax, shmem)
    else
        box_d = _prep_mesh_box(box, eltype(rx), T)
        k = @cuda launch=false _gather_tpa_atom_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box_d, K1, K2, K3, stencil, bg_v, Val(P), cap_i32, Val(TPA), Val(ENERGY), Val(SET), f_scale)
        _configure_mesh_smem!(k, shmem)
        launch && k(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box_d, K1, K2, K3, stencil, bg_v, Val(P), cap_i32, Val(TPA), Val(ENERGY), Val(SET), f_scale; threads=thr, blocks=nsmax, shmem)
    end
    return nothing
end
_launch_gather_tpa_cap!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup,
                        grid, box, K1::Int32, K2::Int32, K3::Int32,
                        stencil, bg_v::Float64, nsmax::Int,
                        ::Val{P}, ::Val{CAP}, ::Val{TPA}, ::Val{ENERGY}, ::Val{SET}; kwargs...) where {P,CAP,TPA,ENERGY,SET} =
    _launch_gather_tpa_cap!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
                            stencil, bg_v, nsmax, Val(P), CAP, Val(TPA), Val(ENERGY), Val(SET); kwargs...)

function _launch_gather_tpa_dispatch!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup,
                                      grid, box, K1::Int32, K2::Int32, K3::Int32,
                                      stencil, bg_v::Float64, nsmax::Int,
                                      ::Val{P}, cap::Int, tpa::Int, ::Val{ENERGY}, ::Val{SET};
                                      posq=nothing, s6_slot=nothing, bc=nothing,
                                      f_scale=nothing, launch::Bool=true,
                                      fc_out=nothing, fc_scale::Real=0.0) where {P,ENERGY,SET}
    if tpa == 4
        _launch_gather_tpa_cap!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3, stencil, bg_v, nsmax, Val(P), cap, Val(4), Val(ENERGY), Val(SET); posq, s6_slot, bc, f_scale, launch, fc_out, fc_scale)
    else
        _launch_gather_tpa_cap!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3, stencil, bg_v, nsmax, Val(P), cap, Val(2), Val(ENERGY), Val(SET); posq, s6_slot, bc, f_scale, launch, fc_out, fc_scale)
    end
    return nothing
end
