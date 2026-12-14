# =========================
#   Spectral solve, ik-differentiation, and 16-lane global line spread/gather kernels
# =========================

@inline _apply_fscale(v::T, ::Nothing) where {T} = v
@inline _apply_fscale(v::T, s::T) where {T} = v * s

# Multiply the transformed charge grid by octant G in place. With ENERGY, also reduce
# the mesh energy ½ Σ w |b̂|² G (acc[1]) and the six virial components
# ½ Σ w |b̂|² Vc[ab] (acc[2:7]) with exact orthorhombic octant sign parity on shear terms;
# w is the Hermitian weight of the R2C axis.
function _solve_kernel!(spec::CuDeviceVector{Complex{T}}, G::CuDeviceVector{T},
                        Vc::CuDeviceMatrix{T}, acc::CuDeviceVector{Float64},
                        K1::Int32, K2::Int32, K3::Int32, ::Val{ENERGY}) where {T,ENERGY}
    G = _const_ro(G); Vc = _const_ro(Vc)
    K1h = (K1 >> Int32(1)) + Int32(1)
    K2h = (K2 >> Int32(1)) + Int32(1)
    nmodes = K1h * K2 * K3
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    e = 0.0; v1 = 0.0; v2 = 0.0; v3 = 0.0; v4 = 0.0; v5 = 0.0; v6 = 0.0
    if idx <= nmodes
        @inbounds begin
            z = spec[idx]
            z0 = idx - Int32(1)
            m1 = z0 % K1h
            rest = z0 ÷ K1h
            m2 = rest % K2
            m3 = rest ÷ K2
            neg2 = m2 > (K2 >> Int32(1))
            neg3 = m3 > (K3 >> Int32(1))
            ky_o = neg2 ? (K2 - m2) : m2
            kz_o = neg3 ? (K3 - m3) : m3
            oct = m1 + K1h * (ky_o + K2h * kz_o) + Int32(1)
            Gm = G[oct]
            if ENERGY
                w = (m1 == Int32(0)) | (iseven(K1) & (m1 == (K1 >> Int32(1)))) ? 0.5 : 1.0
                a = w * Float64(abs2(z))
                a2 = neg2 ? -a : a
                a3 = neg3 ? -a : a
                a23 = (neg2 != neg3) ? -a : a
                e = a * Float64(Gm)
                v1 = a * Float64(Vc[1, oct]); v2 = a * Float64(Vc[2, oct]); v3 = a * Float64(Vc[3, oct])
                v4 = a2 * Float64(Vc[4, oct]); v5 = a3 * Float64(Vc[5, oct]); v6 = a23 * Float64(Vc[6, oct])
            end
            spec[idx] = z * Gm
        end
    end
    if ENERGY
        _block_accumulate7!(acc, (e, v1, v2, v3, v4, v5, v6))
    end
    return
end

# ik: out = −i k_d spec (Nyquist component of the derivative operator zeroed).
function _ik_field_kernel!(out::CuDeviceVector{Complex{T}}, spec::CuDeviceVector{Complex{T}},
                           K1::Int32, K2::Int32, K3::Int32, box, dim::Int32) where {T}
    spec = _const_ro(spec); box = _const_ro(box)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    K1h = K1 ÷ Int32(2) + Int32(1)
    idx > K1h * K2 * K3 && return
    @inbounds begin
        m1 = (idx - Int32(1)) % K1h
        rest = (idx - Int32(1)) ÷ K1h
        m2 = rest % K2
        m3 = rest ÷ K2
        kd = if box isa Definitions.TriclinicBox3 || box isa _TriclinicGeomVec
            tb = _load_triclinic_mesh_box(box, T)
            s1 = (iseven(K1) & (m1 == K1 ÷ Int32(2))) ? zero(T) : T(m1)
            s2 = (iseven(K2) & (m2 == K2 ÷ Int32(2))) ? zero(T) : T(m2 <= K2 ÷ Int32(2) ? m2 : m2 - K2)
            s3 = (iseven(K3) & (m3 == K3 ÷ Int32(2))) ? zero(T) : T(m3 <= K3 ÷ Int32(2) ? m3 : m3 - K3)
            kx, ky, kz = triclinic_kvec(tb, s1, s2, s3)
            dim == Int32(1) ? kx : (dim == Int32(2) ? ky : kz)
        else
            _, _, _, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv(box, T, T)
            inv_L = dim == Int32(1) ? inv_Lx : (dim == Int32(2) ? inv_Ly : inv_Lz)
            m, K = dim == Int32(1) ? (m1, K1) : (dim == Int32(2) ? (m2, K2) : (m3, K3))
            s = (iseven(K) & (m == K ÷ Int32(2))) ? Int32(0) : (m <= K ÷ Int32(2) ? m : m - K)
            T(2pi) * T(s) * inv_L
        end
        z = spec[idx]
        out[idx] = Complex{T}(imag(z) * kd, -real(z) * kd)
    end
    return
end

# ik gather: F_i = q_i Σ W E_ℓ; with ENERGY, E_i += ½ q_i u_i + bg q_i.
@inline function _gather_ik_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, order,
                            ex::CuDeviceVector{T}, ey::CuDeviceVector{T}, ez::CuDeviceVector{T},
                            pot::CuDeviceVector{T},
                            box, K1::Int32, K2::Int32, K3::Int32,
                            stencil::S, bg_v::Float64, ::Val{ENERGY}, f_scale) where {T,S,ENERGY}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q); order = _const_ro(order)
    ex = _const_ro(ex); ey = _const_ro(ey); ez = _const_ro(ez); pot = _const_ro(pot); box = _const_ro(box)
    Tr = eltype(rx)
    lane = (threadIdx().x - Int32(1)) & Int32(31)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, Tr, T, lane)
    t = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    t > length(rx) && return
    @inbounds begin
        i = order[t]
        qi = T(q[i])
        qi == zero(T) && return
        u1, u2, u3 = _mesh_xyz_grid_u(rx[i], ry[i], rz[i], box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T)
        k1, w1, _ = window_stencil(stencil, u1)
        k2, w2, _ = window_stencil(stencil, u2)
        k3, w3, _ = window_stencil(stencil, u3)
        P = length(w1)
        sx = zero(T); sy = zero(T); sz = zero(T); phi = zero(T)
        for j3 in 1:P
            n3 = _wrap_node(k3 + Int32(j3 - 1), K3)
            for j2 in 1:P
                n2 = _wrap_node(k2 + Int32(j2 - 1), K2)
                base = K1 * (n2 + K2 * n3)
                w23 = w2[j2] * w3[j3]
                for j1 in 1:P
                    n1 = _wrap_node(k1 + Int32(j1 - 1), K1)
                    l = base + n1 + Int32(1)
                    w = w23 * w1[j1]
                    sx += w * ex[l]
                    sy += w * ey[l]
                    sz += w * ez[l]
                    ENERGY && (phi += w * pot[l])
                end
            end
        end
        qfs = _apply_fscale(qi, f_scale)
        fx[i] += qfs * sx
        fy[i] += qfs * sy
        fz[i] += qfs * sz
        if ENERGY
            bg = bg_v != 0.0 ? T(bg_v * (Float64(inv_Lx) * Float64(inv_Ly) * Float64(inv_Lz))) : zero(T)
            Epot[i] += T(0.5) * qi * phi + bg * qi
        end
    end
    return
end
function _gather_ik_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, order,
                            ex::CuDeviceVector{T}, ey::CuDeviceVector{T}, ez::CuDeviceVector{T},
                            pot::CuDeviceVector{T},
                            box, K1::Int32, K2::Int32, K3::Int32,
                            stencil::S, bg_v::Float64, ::Val{ENERGY}) where {T,S,ENERGY}
    _gather_ik_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, order, ex, ey, ez, pot, box, K1, K2, K3, stencil, bg_v, Val(ENERGY), nothing)
    return
end

# =========================
#   Line kernels: 16 threads per particle (GROMACS-like)
# =========================
# Lane l of a particle's 16-lane group takes the (x, y) node pairs l, l+16, … of its P×P
# stencil (x fastest: lanes of one line touch adjacent grid words) and walks the P nodes
# along z. Each lane evaluates at most one window weight per round and exchanges across the
# 16-lane group via warp shuffles.

# Weight and derivative of node j (0-based) of the stencil at u: (k0, w, dw)
@inline function _window_node(s::BSplineStencil{P}, u::T, j::Integer) where {P,T}
    k0, w, dw = window_stencil(s, u)
    return k0, _tsel(w, j), _tsel(dw, j)
end
@inline function _window_node(s::ProlateStencil{P,T}, u::T, j::Integer) where {P,T}
    k0 = _window_base(s, u)
    scale = T(2) / T(P)
    y = (T(k0 + Int32(j)) - u) * scale
    inside = abs(y) <= one(T)
    return k0, inside ? clenshaw(s.c, y) : zero(T), inside ? -scale * clenshaw(s.dc, y) : zero(T)
end
@inline function _window_node(s::ProlatePolyStencil{P,T,D,H}, u::T, j::Integer) where {P,T,D,H}
    k0, tau = _prolate_cell(Val(P), u)
    mirror = j >= H                                              # node P − 1 − j at −τ
    p, dp = _node_poly(s.c, ifelse(mirror, -tau, tau), ifelse(mirror, Int32(P - 1) - Int32(j), Int32(j)))
    return k0, p, ifelse(mirror, -dp, dp)
end

@inline function _window_node_val(s::BSplineStencil{P}, u::T, j::Integer) where {P,T}
    k0, w, _ = window_stencil(s, u)
    return k0, _tsel(w, j)
end
@inline function _window_node_val(s::ProlateStencil{P,T}, u::T, j::Integer) where {P,T}
    k0 = _window_base(s, u)
    scale = T(2) / T(P)
    y = (T(k0 + Int32(j)) - u) * scale
    return k0, abs(y) <= one(T) ? clenshaw(s.c, y) : zero(T)
end
@inline function _window_node_val(s::ProlatePolyStencil{P,T,D,H}, u::T, j::Integer) where {P,T,D,H}
    k0, tau = _prolate_cell(Val(P), u)
    mirror = j >= H
    p = _node_poly_val(s.c, ifelse(mirror, -tau, tau), ifelse(mirror, Int32(P - 1) - Int32(j), Int32(j)))
    return k0, p
end

# The P z nodes of one (x, y) line, unrolled (static tuple indices).
@inline _zspread!(grid, base, stride, k3, K3, q12, w3::NTuple{P}) where {P} =
    (ntuple(j -> (Definitions.@red grid[base + stride * _wrap_node(k3 + Int32(j - 1), K3)] += q12 * w3[j]; nothing), Val(P)); nothing)
@inline function _zgather(grid, base, stride, k3, K3, w3::NTuple{P,T}, d3::NTuple{P,T}) where {P,T}
    c = ntuple(j -> (@inbounds grid[base + stride * _wrap_node(k3 + Int32(j - 1), K3)]), Val(P))
    return sum(ntuple(j -> w3[j] * c[j], Val(P))), sum(ntuple(j -> d3[j] * c[j], Val(P)))
end

@inline function _sum16(v)
    v += shfl_down_sync(0xffffffff, v, UInt32(8), 16)
    v += shfl_down_sync(0xffffffff, v, UInt32(4), 16)
    v += shfl_down_sync(0xffffffff, v, UInt32(2), 16)
    v += shfl_down_sync(0xffffffff, v, UInt32(1), 16)
    return v
end

@inline _lane_shfl(x, src) = shfl_sync(0xffffffff, x, src, MESH_LANES)   # src: 1-based lane of the group

# Weight and derivative this lane evaluates for each dimension's round, and the first lane o_d
# of each dimension: ((w1, w2, w3), (d1, d2, d3), (o1, o2, o3)).
@inline function _lane_weights(stencil, u1::T, u2::T, u3::T, lane::Int32) where {T}
    P = _stencil_order(stencil)
    if P == 4
        d = lane >> Int32(2); j = lane & Int32(3)
        _, w, dw = _window_node(stencil, d == Int32(0) ? u1 : d == Int32(1) ? u2 : u3, j)
        return (w, w, w), (dw, dw, dw), (Int32(0), Int32(4), Int32(8))
    elseif 3P <= MESH_LANES
        d = lane ÷ Int32(P); j = lane - d * Int32(P)
        _, w, dw = _window_node(stencil, d == Int32(0) ? u1 : d == Int32(1) ? u2 : u3, min(j, Int32(P - 1)))
        return (w, w, w), (dw, dw, dw), (Int32(0), Int32(P), Int32(2P))
    elseif 2P <= MESH_LANES
        second = lane >= Int32(P)
        _, w, dw = _window_node(stencil, second ? u2 : u1, min(second ? lane - Int32(P) : lane, Int32(P - 1)))
        _, w3, d3 = _window_node(stencil, u3, min(lane, Int32(P - 1)))
        return (w, w, w3), (dw, dw, d3), (Int32(0), Int32(P), Int32(0))
    else
        j = min(lane, Int32(P - 1))
        _, w1, d1 = _window_node(stencil, u1, j)
        _, w2, d2 = _window_node(stencil, u2, j)
        _, w3, d3 = _window_node(stencil, u3, j)
        return (w1, w2, w3), (d1, d2, d3), (Int32(0), Int32(0), Int32(0))
    end
end

@inline function _lane_weights_val(stencil, u1::T, u2::T, u3::T, lane::Int32) where {T}
    P = _stencil_order(stencil)
    if P == 4
        d = lane >> Int32(2); j = lane & Int32(3)
        _, w = _window_node_val(stencil, d == Int32(0) ? u1 : d == Int32(1) ? u2 : u3, j)
        return (w, w, w), (Int32(0), Int32(4), Int32(8))
    elseif 3P <= MESH_LANES
        d = lane ÷ Int32(P); j = lane - d * Int32(P)
        _, w = _window_node_val(stencil, d == Int32(0) ? u1 : d == Int32(1) ? u2 : u3, min(j, Int32(P - 1)))
        return (w, w, w), (Int32(0), Int32(P), Int32(2P))
    elseif 2P <= MESH_LANES
        second = lane >= Int32(P)
        _, w = _window_node_val(stencil, second ? u2 : u1, min(second ? lane - Int32(P) : lane, Int32(P - 1)))
        _, w3 = _window_node_val(stencil, u3, min(lane, Int32(P - 1)))
        return (w, w, w3), (Int32(0), Int32(P), Int32(0))
    else
        j = min(lane, Int32(P - 1))
        _, w1 = _window_node_val(stencil, u1, j)
        _, w2 = _window_node_val(stencil, u2, j)
        _, w3 = _window_node_val(stencil, u3, j)
        return (w1, w2, w3), (Int32(0), Int32(0), Int32(0))
    end
end

function _spread_lines_kernel!(grid::CuDeviceVector{T}, rx, ry, rz, q, order,
                               box, K1::Int32, K2::Int32, K3::Int32,
                               stencil::S, xq) where {T,S}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q); order = _const_ro(order); box = _const_ro(box)
    P = _stencil_order(stencil); Tr = eltype(rx)
    wlane = (threadIdx().x - Int32(1)) & Int32(31)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, _, _, _ = _mesh_box_inv_warp(box, Tr, T, wlane)
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x - Int32(1)
    t = tid ÷ Int32(MESH_LANES) + Int32(1); lane = tid % Int32(MESH_LANES)
    active = t <= length(order)
    @inbounds begin
        i = order[active ? t : Int32(1)]
        qi = active ? T(q[i]) : zero(T)
        xi = rx[i]; yi = ry[i]; zi = rz[i]
        # packed (x, y, z, q) for the device engine's pair kernel (it follows the spread)
        (xq !== nothing && active && lane == Int32(0)) && (xq[i] = (VecElement(T(xi)), VecElement(T(yi)), VecElement(T(zi)), VecElement(qi)))
        u1, u2, u3 = _mesh_xyz_grid_u(xi, yi, zi, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T)
        wl, o = _lane_weights_val(stencil, u1, u2, u3, lane)
        k1 = _window_base(stencil, u1); k2 = _window_base(stencil, u2); k3 = _window_base(stencil, u3)
        w3 = ntuple(k -> _lane_shfl(wl[3], o[3] + Int32(k)), Val(P))
        for r in 0:cld(P * P, MESH_LANES) - 1
            l = lane + Int32(r * MESH_LANES)
            j1 = P == 4 ? (l & Int32(3)) : (l % Int32(P))
            j2 = P == 4 ? (l >> Int32(2)) : min(l ÷ Int32(P), Int32(P - 1))
            wx = _lane_shfl(wl[1], o[1] + j1 + Int32(1)); wy = _lane_shfl(wl[2], o[2] + j2 + Int32(1))
            if active && qi != zero(T) && (P == 4 || l < Int32(P * P))
                n1 = _wrap_node(k1 + j1, K1); n2 = _wrap_node(k2 + j2, K2)
                _zspread!(grid, n1 + K1 * n2 + Int32(1), K1 * K2, k3, K3, qi * wx * wy, w3)
            end
        end
    end
    return
end

# Lane partial sums of one particle's gather (16-lane group): (t, lane, i, qi, phi, gx, gy, gz,
# Lx, Ly, Lz); the caller reduces them over the group (`_sum16`). Shared by the gather kernel
# and the device engine's fused gather + kick.
@inline function _gather_ad_lines_sums(rx, ry, rz, q, order, grid::CuDeviceVector{T},
                                       box, K1::Int32, K2::Int32, K3::Int32, stencil::S) where {T,S}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q)
    order = _const_ro(order); grid = _const_ro(grid); box = _const_ro(box)
    P = _stencil_order(stencil); Tr = eltype(rx)
    wlane = (threadIdx().x - Int32(1)) & Int32(31)
    @inbounds Lx_b, Ly_b, Lz_b = _mesh_box_lengths(box)
    Lx = T(Lx_b); Ly = T(Ly_b); Lz = T(Lz_b)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, _, _, _ = _mesh_box_inv_warp(box, Tr, T, wlane)
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x - Int32(1)
    t = tid ÷ Int32(MESH_LANES) + Int32(1); lane = tid % Int32(MESH_LANES)
    active = t <= length(order)
    phi = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    @inbounds begin
        i = order[active ? t : Int32(1)]
        qi = active ? T(q[i]) : zero(T)
        u1, u2, u3 = _mesh_xyz_grid_u(rx[i], ry[i], rz[i], box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T)
        wl, dl, o = _lane_weights(stencil, u1, u2, u3, lane)
        k1 = _window_base(stencil, u1); k2 = _window_base(stencil, u2); k3 = _window_base(stencil, u3)
        w3 = ntuple(k -> _lane_shfl(wl[3], o[3] + Int32(k)), Val(P)); d3 = ntuple(k -> _lane_shfl(dl[3], o[3] + Int32(k)), Val(P))
        for r in 0:cld(P * P, MESH_LANES) - 1
            l = lane + Int32(r * MESH_LANES)
            j1 = P == 4 ? (l & Int32(3)) : (l % Int32(P))
            j2 = P == 4 ? (l >> Int32(2)) : min(l ÷ Int32(P), Int32(P - 1))
            wx = _lane_shfl(wl[1], o[1] + j1 + Int32(1)); dx = _lane_shfl(dl[1], o[1] + j1 + Int32(1))
            wy = _lane_shfl(wl[2], o[2] + j2 + Int32(1)); dy = _lane_shfl(dl[2], o[2] + j2 + Int32(1))
            if active && qi != zero(T) && (P == 4 || l < Int32(P * P))
                n1 = _wrap_node(k1 + j1, K1); n2 = _wrap_node(k2 + j2, K2)
                s0, sz = _zgather(grid, n1 + K1 * n2 + Int32(1), K1 * K2, k3, K3, w3, d3)
                w12 = wx * wy
                phi = muladd(w12, s0, phi); gz = muladd(w12, sz, gz)
                gx = muladd(dx * wy, s0, gx); gy = muladd(wx * dy, s0, gy)
            end
        end
    end
    return t, lane, i, qi, phi, gx, gy, gz, Lx, Ly, Lz
end

@inline function _gather_ad_lines_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, order, grid::CuDeviceVector{T},
                                  box, K1::Int32, K2::Int32, K3::Int32,
                                  stencil::S, bg_v::Float64, ::Val{ENERGY}, ::Val{SET}, f_scale) where {T,S,ENERGY,SET}
    t, lane, i, qi, phi, gx, gy, gz, Lx, Ly, Lz = _gather_ad_lines_sums(rx, ry, rz, q, order, grid, box, K1, K2, K3, stencil)
    gx = _sum16(gx); gy = _sum16(gy); gz = _sum16(gz)
    ENERGY && (phi = _sum16(phi))
    _, _, _, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv(box, T, T)
    bg = (ENERGY && bg_v != 0.0) ? T(bg_v / (Float64(Lx) * Float64(Ly) * Float64(Lz))) : zero(T)
    qfs = _apply_fscale(qi, f_scale)
    cx, cy, cz = _mesh_grad_to_cart(qfs * gx, qfs * gy, qfs * gz, K1, K2, K3, box, inv_Lx, inv_Ly, inv_Lz)
    # SET: the mesh force (and energy) replaces the slot, for every particle of `order`
    # (zero when uncharged); the pair scatter then adds to it
    @inbounds if SET && lane == Int32(0) && t <= length(order)
        fx[i] = -cx
        fy[i] = -cy
        fz[i] = -cz
        ENERGY && (Epot[i] = T(0.5) * qi * phi + bg * qi)
    elseif !SET && lane == Int32(0) && t <= length(order) && qi != zero(T)
        fx[i] -= cx
        fy[i] -= cy
        fz[i] -= cz
        ENERGY && (Epot[i] += T(0.5) * qi * phi + bg * qi)
    end
    return
end
function _gather_ad_lines_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, order, grid::CuDeviceVector{T},
                                  box, K1::Int32, K2::Int32, K3::Int32,
                                  stencil::S, bg_v::Float64, ::Val{ENERGY}, ::Val{SET}) where {T,S,ENERGY,SET}
    _gather_ad_lines_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, order, grid, box, K1, K2, K3, stencil, bg_v, Val(ENERGY), Val(SET), nothing)
    return
end
