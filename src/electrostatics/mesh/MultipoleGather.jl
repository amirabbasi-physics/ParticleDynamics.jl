# ==============================================================================
#   L = 0, 1, 2 Reciprocal Multipole Separable Gather & Site EFT
# ==============================================================================
# Included immediately after `MultipoleMesh.jl`; shares stencil evaluators and
# orthorhombic/triclinic metric transforms. Implements Lin (2015) separable 1D
# contraction (4 -> 10 -> 20) with dynamic SMEM, cp.async.8B, TPA2, @generated
# j1 unrolling, on-the-fly j3 streaming, posq, and TriclinicBox3, plus separate
# `multipole_energy_forces_torques!` (fused gather+EFT lives in `MultipoleEFT.jl`).

# @generated unrolled j1 gather lines for SMEM and global paths.
@generated function _gather_mp_x_smem(src, by::Int32,
                                      w1::NTuple{P,T}, dw1::NTuple{P,T},
                                      d2w1::NTuple{P,T}, d3w1::NTuple{P,T}, ::Val{L}) where {P,T,L}
    ex = Expr(:block, Expr(:meta, :inline), :(a0 = zero(T)), :(a1 = zero(T)), :(a2 = zero(T)), :(a3 = zero(T)))
    for j in 1:P
        push!(ex.args, :(val = @inbounds src[by + Int32($(j - 1))]),
              :(a0 = muladd(w1[$j], val, a0)), :(a1 = muladd(dw1[$j], val, a1)))
        L >= 1 && push!(ex.args, :(a2 = muladd(d2w1[$j], val, a2)))
        L >= 2 && push!(ex.args, :(a3 = muladd(d3w1[$j], val, a3)))
    end
    push!(ex.args, :(return a0, a1, a2, a3))
    return ex
end

@generated function _gather_mp_x_glob(src, yz::Int32, xoff::NTuple{P,Int32},
                                      w1::NTuple{P,T}, dw1::NTuple{P,T},
                                      d2w1::NTuple{P,T}, d3w1::NTuple{P,T}, ::Val{L}) where {P,T,L}
    ex = Expr(:block, Expr(:meta, :inline), :(a0 = zero(T)), :(a1 = zero(T)), :(a2 = zero(T)), :(a3 = zero(T)))
    for j in 1:P
        push!(ex.args, :(val = @inbounds src[yz + xoff[$j]]),
              :(a0 = muladd(w1[$j], val, a0)), :(a1 = muladd(dw1[$j], val, a1)))
        L >= 1 && push!(ex.args, :(a2 = muladd(d2w1[$j], val, a2)))
        L >= 2 && push!(ex.args, :(a3 = muladd(d3w1[$j], val, a3)))
    end
    push!(ex.args, :(return a0, a1, a2, a3))
    return ex
end

# Separable 1D contraction gather (4 -> 10 -> 20) with @generated j1 unroll and on-the-fly j3 streaming.
@inline function _gather_mp_contract(src, base0::Int32, nx::Int32, nxy::Int32,
                                     b1::Int32, b2::Int32, b3::Int32,
                                     K1::Int32, K2::Int32, K3::Int32, k1k2::Int32,
                                     w1::NTuple{P,T}, dw1::NTuple{P,T}, d2w1::NTuple{P,T}, d3w1::NTuple{P,T},
                                     w2::NTuple{P,T}, dw2::NTuple{P,T}, d2w2::NTuple{P,T}, d3w2::NTuple{P,T},
                                     stencil, u3::T, k3_lo::Int32, k3_hi::Int32,
                                     ::Val{L}, ::Val{USE_SMEM}) where {P,T,L,USE_SMEM}
    c000 = zero(T); c100 = zero(T); c010 = zero(T); c001 = zero(T)
    c200 = zero(T); c020 = zero(T); c002 = zero(T); c110 = zero(T); c101 = zero(T); c011 = zero(T)
    c300 = zero(T); c030 = zero(T); c003 = zero(T); c210 = zero(T); c201 = zero(T)
    c120 = zero(T); c021 = zero(T); c102 = zero(T); c012 = zero(T); c111 = zero(T)
    xoff = USE_SMEM ? ntuple(j -> Int32(0), Val(P)) : ntuple(j -> _wrap_node(b1 + Int32(j - 1), K1), Val(P))
    bz = base0 + k3_lo * nxy
    j3 = k3_lo
    while j3 <= k3_hi
        zk = USE_SMEM ? Int32(0) : (k1k2 * _wrap_node(b3 + j3, K3) + Int32(1))
        b00 = zero(T); b10 = zero(T); b01 = zero(T); b20 = zero(T); b11 = zero(T); b02 = zero(T)
        b30 = zero(T); b21 = zero(T); b12 = zero(T); b03 = zero(T)
        by = bz
        for j2 in Int32(0):Int32(P - 1)
            a0, a1, a2, a3 = if USE_SMEM
                _gather_mp_x_smem(src, by, w1, dw1, d2w1, d3w1, Val(L))
            else
                _gather_mp_x_glob(src, zk + K1 * _wrap_node(b2 + j2, K2), xoff, w1, dw1, d2w1, d3w1, Val(L))
            end
            w2j = _tsel(w2, j2); dw2j = _tsel(dw2, j2)
            b00 = muladd(w2j, a0, b00); b10 = muladd(w2j, a1, b10); b01 = muladd(dw2j, a0, b01)
            if L >= 1
                d2w2j = _tsel(d2w2, j2)
                b20 = muladd(w2j, a2, b20); b11 = muladd(dw2j, a1, b11); b02 = muladd(d2w2j, a0, b02)
            end
            if L >= 2
                d2w2j = _tsel(d2w2, j2); d3w2j = _tsel(d3w2, j2)
                b30 = muladd(w2j, a3, b30); b21 = muladd(dw2j, a2, b21)
                b12 = muladd(d2w2j, a1, b12); b03 = muladd(d3w2j, a0, b03)
            end
            by += nx
        end
        w3j, dw3j, d2w3j, d3w3j = _mp_z_node_gather(stencil, u3, j3, Val(L))
        c000 = muladd(w3j, b00, c000); c100 = muladd(w3j, b10, c100)
        c010 = muladd(w3j, b01, c010); c001 = muladd(dw3j, b00, c001)
        if L >= 1
            c200 = muladd(w3j, b20, c200); c020 = muladd(w3j, b02, c020); c002 = muladd(d2w3j, b00, c002)
            c110 = muladd(w3j, b11, c110); c101 = muladd(dw3j, b10, c101); c011 = muladd(dw3j, b01, c011)
        end
        if L >= 2
            c300 = muladd(w3j, b30, c300); c030 = muladd(w3j, b03, c030); c003 = muladd(d3w3j, b00, c003)
            c210 = muladd(w3j, b21, c210); c201 = muladd(dw3j, b20, c201)
            c120 = muladd(w3j, b12, c120); c021 = muladd(dw3j, b02, c021)
            c102 = muladd(d2w3j, b10, c102); c012 = muladd(d2w3j, b01, c012); c111 = muladd(dw3j, b11, c111)
        end
        bz += nxy; j3 += Int32(1)
    end
    return c000, (c100, c010, c001), (c200, c020, c002, c110, c101, c011),
           (c300, c030, c003, c210, c201, c120, c021, c102, c012, c111)
end

@inline function _mp_shfl_xor_tuple(t::NTuple{N,T}, mask::Int32) where {N,T}
    return ntuple(k -> t[k] + shfl_xor_sync(0xffffffff, t[k], mask), Val(N))
end

@inline function _mp_reduce_tpa2(c000::T, g1c::NTuple{3,T}, g2c::NTuple{6,T}, g3c::NTuple{10,T}, ::Val{L}) where {T,L}
    c000 += shfl_xor_sync(0xffffffff, c000, Int32(1))
    g1c = _mp_shfl_xor_tuple(g1c, Int32(1))
    g2c = L >= 1 ? _mp_shfl_xor_tuple(g2c, Int32(1)) : g2c
    g3c = L >= 2 ? _mp_shfl_xor_tuple(g3c, Int32(1)) : g3c
    return c000, g1c, g2c, g3c
end

@inline function _write_mp_gather_cart_out!(phi_out, g1_out, g2_out, g3_out, i::Int32,
                                            c000::T, g1::NTuple{3,T}, g2::NTuple{6,T}, g3::NTuple{10,T},
                                            ::Val{L}, ::Val{SET}) where {T,L,SET}
    phi_out !== nothing && _mp_set1!(phi_out, i, c000, Val(SET))
    if g1_out !== nothing
        _mp_set2!(g1_out, 1, i, g1[1], Val(SET)); _mp_set2!(g1_out, 2, i, g1[2], Val(SET)); _mp_set2!(g1_out, 3, i, g1[3], Val(SET))
    end
    if L >= 1 && g2_out !== nothing
        _mp_set2!(g2_out, 1, i, g2[1], Val(SET)); _mp_set2!(g2_out, 2, i, g2[2], Val(SET)); _mp_set2!(g2_out, 3, i, g2[3], Val(SET))
        _mp_set2!(g2_out, 4, i, g2[4], Val(SET)); _mp_set2!(g2_out, 5, i, g2[5], Val(SET)); _mp_set2!(g2_out, 6, i, g2[6], Val(SET))
    end
    if L >= 2 && g3_out !== nothing
        _mp_set2!(g3_out, 1, i, g3[1], Val(SET)); _mp_set2!(g3_out, 2, i, g3[2], Val(SET)); _mp_set2!(g3_out, 3, i, g3[3], Val(SET))
        _mp_set2!(g3_out, 4, i, g3[4], Val(SET)); _mp_set2!(g3_out, 5, i, g3[5], Val(SET)); _mp_set2!(g3_out, 6, i, g3[6], Val(SET))
        _mp_set2!(g3_out, 7, i, g3[7], Val(SET)); _mp_set2!(g3_out, 8, i, g3[8], Val(SET)); _mp_set2!(g3_out, 9, i, g3[9], Val(SET))
        _mp_set2!(g3_out, 10, i, g3[10], Val(SET))
    end
    return nothing
end

@inline function _gather_mp_smem_body(xi::Tr, yi::Tr, zi::Tr, active::Bool, grid, box,
                                      inv_Lx_r::Tr, inv_Ly_r::Tr, inv_Lz_r::Tr,
                                      inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                      K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                      S_id::Int32, tid0::Int32, sub::Int32, warp_id::Int32, lane::Int32,
                                      bc, ::Val{L}, cap, ::Val{TPA}) where {Tr,T,S,L,TPA}
    P = _stencil_order(stencil)
    NWARPS = TPA == 2 ? 4 : 2
    THREADS = TPA == 2 ? GATHER_TPA2_THREADS : GATHER_SMEM_THREADS
    cp_v = _grid_cpasync_val(grid); grid_raw = _unwrap_grid_raw(grid); grid_ro = _const_ro(grid_raw)
    tile = _gather_smem_tile_alloc(T, cap, cp_v)
    z0 = zero(T); z3 = (z0, z0, z0); z6 = (z0, z0, z0, z0, z0, z0); z10 = (z0, z0, z0, z0, z0, z0, z0, z0, z0, z0)
    u1, u2, u3 = active ? _mesh_xyz_grid_u(xi, yi, zi, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T) : (z0, z0, z0)
    b1 = active ? _wrap_node(_window_base(stencil, u1), K1) : Int32(0)
    b2 = active ? _wrap_node(_window_base(stencil, u2), K2) : Int32(0)
    b3 = active ? _wrap_node(_window_base(stencil, u3), K3) : Int32(0)
    ref1, ref2, ref3 = _smem_ref_or_pick_box(bc, b1, b2, b3, active & (sub == Int32(0)), box, inv_Lx, inv_Ly, inv_Lz,
                                             K1, K2, K3, stencil, S_id, lane, warp_id, Val(NWARPS))
    ref1 < Int32(0) && return z0, z3, z6, z10
    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, _, _ = _smem_tile_bbox(
        b1, b2, b3, ref1, ref2, ref3, active, K1, K2, K3, Int32(P), lane, warp_id,
        0.0f0, _DR_MIN_SENTINEL, Val(NWARPS), Val(TPA), Val(0))
    nx <= Int32(0) && return z0, z3, z6, z10
    k1k2 = K1 * K2
    use_smem, use_cp, x_shift, nx_t, nxy_t = _smem_preload_gather_tile!(
        tile, grid_raw, grid_ro, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64,
        K1, K2, K3, k1k2, tid0, Val(THREADS), cap, cp_v)
    _, w1, dw1, d2w1, d3w1 = _mp_gather_stencil(stencil, u1, Val(L))
    _, w2, dw2, d2w2, d3w2 = _mp_gather_stencil(stencil, u2, Val(L))
    mid = Int32(P >> 1)
    k3_lo = TPA == 2 ? ifelse(sub == Int32(0), Int32(0), mid) : Int32(0)
    k3_hi = TPA == 2 ? ifelse(sub == Int32(0), mid - Int32(1), Int32(P - 1)) : Int32(P - 1)
    c000 = z0; g1c = z3; g2c = z6; g3c = z10
    if use_smem
        use_cp && _cp_async_wait_all!()
        sync_threads()
        if active
            base0 = (d1 - dmin1 + x_shift) + nx_t * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
            c000, g1c, g2c, g3c = _gather_mp_contract(
                tile, base0, nx_t, nxy_t, b1, b2, b3, K1, K2, K3, k1k2,
                w1, dw1, d2w1, d3w1, w2, dw2, d2w2, d3w2, stencil, u3, k3_lo, k3_hi, Val(L), Val(true))
        end
    elseif active
        c000, g1c, g2c, g3c = _gather_mp_contract(
            grid_ro, Int32(0), Int32(0), Int32(0), b1, b2, b3, K1, K2, K3, k1k2,
            w1, dw1, d2w1, d3w1, w2, dw2, d2w2, d3w2, stencil, u3, k3_lo, k3_hi, Val(L), Val(false))
    end
    TPA == 2 && ((c000, g1c, g2c, g3c) = _mp_reduce_tpa2(c000, g1c, g2c, g3c, Val(L)))
    return c000, g1c, g2c, g3c
end

# -------------------------
# GPU Kernels (Bare Gather & Separate EFT)
# -------------------------
function _gather_multipole_smem_kernel!(phi_out, g1_out, g2_out, g3_out, rx, ry, rz,
                                        perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                        grid, box, K1::Int32, K2::Int32, K3::Int32,
                                        stencil::S, ::Val{L}, cap, ::Val{SET}, ::Val{TPA}) where {S,L,SET,TPA}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x; S_id > (@inbounds nsup[1]) && return
    T = eltype(grid); Tr = eltype(rx)
    tid0 = threadIdx().x - Int32(1)
    atom = TPA == 2 ? (tid0 >> Int32(1)) : tid0
    sub = TPA == 2 ? (tid0 & Int32(1)) : Int32(0)
    warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, Tr, T, lane)
    @inbounds i = perm[(S_id - Int32(1)) * Int32(64) + atom + Int32(1)]
    xi = zero(Tr); yi = zero(Tr); zi = zero(Tr)
    i != Int32(0) && (@inbounds (xi = rx[i]; yi = ry[i]; zi = rz[i]))
    active = i != Int32(0)
    c000, g1c, g2c, g3c = _gather_mp_smem_body(
        xi, yi, zi, active, grid, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz,
        K1, K2, K3, stencil, S_id, tid0, sub, warp_id, lane, nothing, Val(L), cap, Val(TPA))
    if active && sub == Int32(0)
        met = _mp_metric(box, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz)
        g1, g2, g3 = _mp_gather_to_cart(g1c, g2c, g3c, met, Val(L))
        _write_mp_gather_cart_out!(phi_out, g1_out, g2_out, g3_out, i, c000, g1, g2, g3, Val(L), Val(SET))
    end
    return
end
function _gather_multipole_smem_kernel!(phi_out, g1_out, g2_out, g3_out, rx, ry, rz,
                                        perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                        grid, box, K1::Int32, K2::Int32, K3::Int32,
                                        stencil::S, ::Val{L}, cap, ::Val{SET}) where {S,L,SET}
    _gather_multipole_smem_kernel!(phi_out, g1_out, g2_out, g3_out, rx, ry, rz, perm, nsup, grid, box, K1, K2, K3,
                                   stencil, Val(L), cap, Val(SET), Val(1)); return
end

function _gather_multipole_posq_smem_kernel!(phi_out, g1_out, g2_out, g3_out, posq,
                                             perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                             grid, box, K1::Int32, K2::Int32, K3::Int32,
                                             stencil::S, bc, ::Val{L}, cap, ::Val{SET}, ::Val{TPA}) where {S,L,SET,TPA}
    perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x; S_id > (@inbounds nsup[1]) && return
    tid0 = threadIdx().x - Int32(1)
    atom = TPA == 2 ? (tid0 >> Int32(1)) : tid0
    sub = TPA == 2 ? (tid0 & Int32(1)) : Int32(0)
    warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    slot = (S_id - Int32(1)) * Int32(64) + atom + Int32(1)
    xi, yi, zi, _ = _ldg_posq(posq, slot)
    @inbounds i = perm[slot]
    T = typeof(xi)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, T, T, lane)
    active = (i != Int32(0)) & isfinite(xi)
    c000, g1c, g2c, g3c = _gather_mp_smem_body(
        xi, yi, zi, active, grid, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz,
        K1, K2, K3, stencil, S_id, tid0, sub, warp_id, lane, bc, Val(L), cap, Val(TPA))
    if active && sub == Int32(0)
        met = _mp_metric(box, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz)
        g1, g2, g3 = _mp_gather_to_cart(g1c, g2c, g3c, met, Val(L))
        _write_mp_gather_cart_out!(phi_out, g1_out, g2_out, g3_out, i, c000, g1, g2, g3, Val(L), Val(SET))
    end
    return
end

function _gather_multipole_global_kernel!(phi_out, g1_out, g2_out, g3_out, rx, ry, rz, order, n::Int32,
                                          grid, box, K1::Int32, K2::Int32, K3::Int32,
                                          stencil::S, ::Val{L}, ::Val{SET}) where {S,L,SET}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); grid = _const_ro(grid); box = _const_ro(box)
    t = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    t > n && return
    T = eltype(grid); Tr = eltype(rx); P = _stencil_order(stencil)
    wlane = (threadIdx().x - Int32(1)) & Int32(31)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, Tr, T, wlane)
    i = _field_site_index(order, t)
    @inbounds u1, u2, u3 = _mesh_xyz_grid_u(rx[i], ry[i], rz[i], box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T)
    k1, w1, dw1, d2w1, d3w1 = _mp_gather_stencil(stencil, u1, Val(L))
    k2, w2, dw2, d2w2, d3w2 = _mp_gather_stencil(stencil, u2, Val(L))
    k3 = _window_base(stencil, u3)
    c000, g1c, g2c, g3c = _gather_mp_contract(
        grid, Int32(0), Int32(0), Int32(0), _wrap_node(k1, K1), _wrap_node(k2, K2), _wrap_node(k3, K3),
        K1, K2, K3, K1 * K2, w1, dw1, d2w1, d3w1, w2, dw2, d2w2, d3w2, stencil, u3, Int32(0), Int32(P - 1), Val(L), Val(false))
    met = _mp_metric(box, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz)
    g1, g2, g3 = _mp_gather_to_cart(g1c, g2c, g3c, met, Val(L))
    _write_mp_gather_cart_out!(phi_out, g1_out, g2_out, g3_out, i, c000, g1, g2, g3, Val(L), Val(SET))
    return
end

# -------------------------
# Exact Multipole Energy, Forces, and Torques (Device + Host)
# -------------------------
"""
    multipole_site_eft(q, mu, theta, phi, g1, g2, g3; energy_scale=0.5)
        -> (E, Fx, Fy, Fz, Tx, Ty, Tz)

Compute exact reciprocal site energy, conservative Cartesian force `F = -∂U/∂r`,
and Cartesian torque `τ = -∂U/∂ω` for a point multipole `(q, μ, Θ)` in a potential
field with derivatives `(phi, g1[3], g2[6], g3[10])`.
"""
@inline function multipole_site_eft(q::T, mu::Union{Nothing,NTuple{3,T}}, theta::Union{Nothing,NTuple{6,T}},
                                    phi::T, g1::NTuple{3,T},
                                    g2::Union{Nothing,NTuple{6,T}}=nothing,
                                    g3::Union{Nothing,NTuple{10,T}}=nothing;
                                    energy_scale::T=T(0.5)) where {T<:AbstractFloat}
    en = q * phi
    fx = -(q * g1[1]); fy = -(q * g1[2]); fz = -(q * g1[3])
    tx = zero(T); ty = zero(T); tz = zero(T)
    if mu !== nothing
        mx, my, mz = mu
        en += muladd(mx, g1[1], muladd(my, g1[2], mz * g1[3]))
        tx += -(my * g1[3] - mz * g1[2]); ty += -(mz * g1[1] - mx * g1[3]); tz += -(mx * g1[2] - my * g1[1])
        if g2 !== nothing
            gxx, gyy, gzz, gxy, gxz, gyz = g2
            fx -= muladd(mx, gxx, muladd(my, gxy, mz * gxz))
            fy -= muladd(mx, gxy, muladd(my, gyy, mz * gyz))
            fz -= muladd(mx, gxz, muladd(my, gyz, mz * gzz))
        end
    end
    if theta !== nothing && g2 !== nothing
        qxx, qyy, qzz, qxy, qxz, qyz = theta
        gxx, gyy, gzz, gxy, gxz, gyz = g2
        en += qxx * gxx + qyy * gyy + qzz * gzz + T(2) * (qxy * gxy + qxz * gxz + qyz * gyz)
        myz = qxy * gxz + qyy * gyz + qyz * gzz; mzy = qxz * gxy + qyz * gyy + qzz * gyz
        mzx = qxz * gxx + qyz * gxy + qzz * gxz; mxz = qxx * gxz + qxy * gyz + qxz * gzz
        mxy = qxx * gxy + qxy * gyy + qxz * gyz; myx = qxy * gxx + qyy * gxy + qyz * gxz
        tx += T(2) * (mzy - myz); ty += T(2) * (mxz - mzx); tz += T(2) * (myx - mxy)
        if g3 !== nothing
            gxxx, gyyy, gzzz, gxxy, gxxz, gxyy, gyyz, gxzz, gyzz, gxyz = g3
            qxy2 = qxy + qxy; qxz2 = qxz + qxz; qyz2 = qyz + qyz
            fx -= qxx * gxxx + qyy * gxyy + qzz * gxzz + qxy2 * gxxy + qxz2 * gxxz + qyz2 * gxyz
            fy -= qxx * gxxy + qyy * gyyy + qzz * gyzz + qxy2 * gxyy + qxz2 * gxyz + qyz2 * gyyz
            fz -= qxx * gxxz + qyy * gyyz + qzz * gzzz + qxy2 * gxyz + qxz2 * gxzz + qyz2 * gyzz
        end
    end
    return energy_scale * en, fx, fy, fz, tx, ty, tz
end

@inline function _eval_write_site_eft!(Epot, fx, fy, fz, tx, ty, tz, q, mu, theta,
                                       phi, g1, g2, g3, i::Int32, escale::T, ::Val{SET}) where {T,SET}
    @inbounds begin
        qi = q === nothing ? zero(T) : q[i]
        mui = mu === nothing ? nothing : (mu[1, i], mu[2, i], mu[3, i])
        thi = theta === nothing ? nothing : (theta[1, i], theta[2, i], theta[3, i], theta[4, i], theta[5, i], theta[6, i])
        phii = phi === nothing ? zero(T) : phi[i]
        g1i = (g1[1, i], g1[2, i], g1[3, i])
        g2i = g2 === nothing ? nothing : (g2[1, i], g2[2, i], g2[3, i], g2[4, i], g2[5, i], g2[6, i])
        g3i = g3 === nothing ? nothing : (g3[1, i], g3[2, i], g3[3, i], g3[4, i], g3[5, i],
                                          g3[6, i], g3[7, i], g3[8, i], g3[9, i], g3[10, i])
        en, fxi, fyi, fzi, txi, tyi, tzi = multipole_site_eft(qi, mui, thi, phii, g1i, g2i, g3i; energy_scale=escale)
        Epot !== nothing && _mp_set1!(Epot, i, en, Val(SET))
        _mp_set1!(fx, i, fxi, Val(SET)); _mp_set1!(fy, i, fyi, Val(SET)); _mp_set1!(fz, i, fzi, Val(SET))
        if tx !== nothing
            _mp_set1!(tx, i, txi, Val(SET)); _mp_set1!(ty, i, tyi, Val(SET)); _mp_set1!(tz, i, tzi, Val(SET))
        end
    end
    return nothing
end

function _multipole_eft_kernel!(Epot, fx, fy, fz, tx, ty, tz, q, mu, theta,
                                phi, g1, g2, g3, n::Int32, escale::T, ::Val{SET}) where {T,SET}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > n && return
    _eval_write_site_eft!(Epot, fx, fy, fz, tx, ty, tz, q, mu, theta, phi, g1, g2, g3, i, escale, Val(SET))
    return
end

# -------------------------
# Public Gather & Separate EFT Launchers + CPU Reference Paths
# -------------------------
"""
    mesh_gather_multipole!(phi, g1, g2, g3, grid, rx, ry, rz, box, mesh, stencil;
                           order=nothing, perm=nothing, nsup=nothing, posq=nothing,
                           bc=nothing, sbh=nothing, set=true)
    mesh_gather_multipole!(solver::ElectrostaticsSolver, phi, g1, g2, g3, rx, ry, rz;
                           geom=nothing, order=solver.identity_order, perm=nothing, nsup=nothing,
                           posq=nothing, bc=nothing, sbh=nothing, set=true)

Gather potential `phi` and Cartesian spatial derivatives `g1[3,N]`, `g2[6,N]`, and
`g3[10,N]` from `grid` using Lin (2015) separable 1D contraction (`4 -> 10 -> 20`).
"""
function mesh_gather_multipole!(phi, g1, g2, g3, grid::AbstractVector{T}, rx, ry, rz,
                                box, mesh::NTuple{3,Integer}, stencil;
                                order=nothing, perm=nothing, nsup=nothing,
                                posq=nothing, bc=nothing, sbh=nothing, set::Bool=true) where {T<:AbstractFloat}
    L = g3 !== nothing ? 2 : (g2 !== nothing ? 1 : 0)
    _validate_multipole_stencil(stencil, L)
    N = rx !== nothing ? length(rx) : (perm !== nothing ? length(perm) : 0)
    N == 0 && return nothing
    K1, K2, K3 = Int32.(mesh)
    if grid isa CuArray
        Lb = box isa Tuple ? T.(box) : box
        P = _stencil_order(stencil)
        bc3, sbh3 = _unpack_bc_sbh(bc, sbh)
        cap_max = _mesh_max_dyn_cap_int(T, P)
        nvox_act = (perm !== nothing && nsup !== nothing && P <= 8) ?
                   _resolve_actual_nvox(sbh3, bc3, nsup, N, box, K1, K2, K3, P;
                                        allow_bc_fallback=!_smem_mesh_dense(N, K1, K2, K3, P, cap_max)) : nothing
        if perm !== nothing && nsup !== nothing && P <= 8 && _smem_mesh_dense_bbox(N, K1, K2, K3, P, cap_max, nvox_act)
            nsmax = length(perm) ÷ 64
            if nsmax > 0
                cap_i = _mesh_dyn_cap(P, T, N, K1, K2, K3, nvox_act)
                cap_i32 = Int32(cap_i); shmem = _mesh_tile_shmem_bytes(T, cap_i32, 1)
                use_tpa2 = _select_mesh_tpa_v15_dev(P, cld(N, 64), cap_i, T) >= 2
                vTPA = use_tpa2 ? Val(2) : Val(1)
                thr = use_tpa2 ? GATHER_TPA2_THREADS : GATHER_SMEM_THREADS
                grid_c = _maybe_cpasync_grid(grid, K1)
                use_posq = posq !== nothing && eltype(posq) === NTuple{4,T} && length(posq) >= length(perm)
                bc_use = (bc3 !== nothing && length(bc3[1]) >= nsmax) ? bc3 : nothing
                if use_posq
                    box_d = _prep_mesh_box(Lb, T, T)
                    k = @cuda launch=false _gather_multipole_posq_smem_kernel!(
                        phi, g1, g2, g3, posq, perm, nsup, grid_c, box_d, K1, K2, K3, stencil, bc_use, Val(L), cap_i32, Val(set), vTPA)
                    _configure_mesh_smem!(k, shmem)
                    k(phi, g1, g2, g3, posq, perm, nsup, grid_c, box_d, K1, K2, K3, stencil, bc_use, Val(L), cap_i32, Val(set), vTPA;
                      threads=thr, blocks=nsmax, shmem)
                else
                    box_d = _prep_mesh_box(Lb, eltype(rx), T)
                    k = @cuda launch=false _gather_multipole_smem_kernel!(
                        phi, g1, g2, g3, rx, ry, rz, perm, nsup, grid_c, box_d, K1, K2, K3, stencil, Val(L), cap_i32, Val(set), vTPA)
                    _configure_mesh_smem!(k, shmem)
                    k(phi, g1, g2, g3, rx, ry, rz, perm, nsup, grid_c, box_d, K1, K2, K3, stencil, Val(L), cap_i32, Val(set), vTPA;
                      threads=thr, blocks=nsmax, shmem)
                end
                return nothing
            end
        end
        t, b = _launch1d(N, 128)
        box_d = _prep_mesh_box(Lb, eltype(rx), T)
        @cuda threads=t blocks=b _gather_multipole_global_kernel!(
            phi, g1, g2, g3, rx, ry, rz, order, Int32(N), grid, box_d, K1, K2, K3, stencil, Val(L), Val(set))
    else
        Tr = eltype(rx); P = _stencil_order(stencil)
        inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv(box, Tr, T)
        met = _mp_metric(box, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz)
        k1k2 = K1 * K2
        @inbounds for i in Int32(1):Int32(N)
            u1, u2, u3 = _mesh_xyz_grid_u(rx[i], ry[i], rz[i], box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T)
            k1, w1, dw1, d2w1, d3w1 = _mp_gather_stencil(stencil, u1, Val(L))
            k2, w2, dw2, d2w2, d3w2 = _mp_gather_stencil(stencil, u2, Val(L))
            k3 = _window_base(stencil, u3)
            c000, g1c, g2c, g3c = _gather_mp_contract(
                grid, Int32(0), Int32(0), Int32(0), _wrap_node(k1, K1), _wrap_node(k2, K2), _wrap_node(k3, K3),
                K1, K2, K3, k1k2, w1, dw1, d2w1, d3w1, w2, dw2, d2w2, d3w2, stencil, u3, Int32(0), Int32(P - 1), Val(L), Val(false))
            g1v, g2v, g3v = _mp_gather_to_cart(g1c, g2c, g3c, met, Val(L))
            _write_mp_gather_cart_out!(phi, g1, g2, g3, i, c000, g1v, g2v, g3v, Val(L), Val(set))
        end
    end
    return nothing
end

function mesh_gather_multipole!(s::ElectrostaticsSolver{T}, phi, g1, g2, g3, rx, ry, rz;
                                geom=nothing, order=s.identity_order, perm=nothing, nsup=nothing,
                                posq=nothing, bc=nothing, sbh=nothing, set::Bool=true) where {T}
    return mesh_gather_multipole!(phi, g1, g2, g3, s.ws.grid_flat, rx, ry, rz,
                                  _solver_box(s, geom, T), s.ws.mesh, s.stencil;
                                  order, perm, nsup, posq, bc, sbh, set)
end

"""
    multipole_energy_forces_torques!(Epot, fx, fy, fz, tx, ty, tz,
                                     q, mu, theta, phi, g1, g2, g3;
                                     set=true, energy_scale=0.5)

Compute per-site multipole energies (`Epot`, optional), forces (`fx, fy, fz`),
and torques (`tx, ty, tz`, optional) from gathered potential derivatives.
"""
function multipole_energy_forces_torques!(Epot, fx::AbstractVector{T}, fy::AbstractVector{T}, fz::AbstractVector{T},
                                          tx, ty, tz, q, mu, theta, phi, g1, g2, g3;
                                          set::Bool=true, energy_scale::Real=0.5) where {T<:AbstractFloat}
    N = length(fx)
    N == 0 && return nothing
    esc = T(energy_scale)
    if fx isa CuArray
        t, b = _launch1d(N, 256)
        @cuda threads=t blocks=b _multipole_eft_kernel!(
            Epot, fx, fy, fz, tx, ty, tz, q, mu, theta, phi, g1, g2, g3, Int32(N), esc, Val(set))
    else
        vset = Val(set)
        for i in Int32(1):Int32(N)
            _eval_write_site_eft!(Epot, fx, fy, fz, tx, ty, tz, q, mu, theta, phi, g1, g2, g3, i, esc, vset)
        end
    end
    return nothing
end
