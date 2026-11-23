# =========================
#   Mesh kernels: spread, spectral solve, gathers
# =========================
# Grids are column-major `(K₁, K₂, K₃)` arrays addressed through a flat view:
# node (n₁, n₂, n₃) (0-based) lives at n₁ + K₁ (n₂ + K₂ n₃) + 1.

# Read-only device array wrapper (`CUDA.Const` for `CuDeviceArray`, pass-through for tuples/custom wrappers).
@inline _const_ro(a::CuDeviceArray) = CUDA.Const(a)
@inline _const_ro(a) = a

# 2-bit bijection on 0..63 matching C_8 low-4/high-4 packing:
# warps 0..1 (atom 0..31) visit low-4 slots 0..3 of all 8 C_8 clusters;
# warps 2..3 (atom 32..63) visit high-4 slots 4..7 of all 8 C_8 clusters.
@inline _remap_c8(atom::Int32) =
    ((atom & Int32(28)) << Int32(1)) | ((atom >> Int32(3)) & Int32(4)) | (atom & Int32(3))

# Non-finite coordinates map to node 0, so spread/gather stay in bounds; the run
# is invalid and the neighbor/cluster list check reports it at the next boundary.
@inline function _grid_coordinate(x::T, L::T, K::Int32) where {T<:AbstractFloat}
    s = x / L
    s -= floor(s)
    u = s * T(K)
    isfinite(u) || return zero(T)
    return u >= T(K) ? u - T(K) : u
end

@inline function _grid_coordinate_inv(x::T, inv_L::T, K::Int32) where {T<:AbstractFloat}
    s = x * inv_L
    s -= floor(s)
    u = s * T(K)
    isfinite(u) || return zero(T)
    return u >= T(K) ? u - T(K) : u
end

# Fused single-floor grid cell + local offset for P = 4 ProlatePolyStencil (avoids
# duplicate floor/trunc and eliminates the redundant upper wrap branch since fl <= K - 1).
@inline function _grid_cell_p4(::ProlatePolyStencil{4,T,D,2}, x::T, inv_L::T, K::Int32) where {T,D}
    fr = x * inv_L
    fr -= floor(fr)
    u = fr * T(K)
    u = isfinite(u) ? (u >= T(K) ? u - T(K) : u) : zero(T)
    fl = floor(u)
    k0 = unsafe_trunc(Int32, fl) - Int32(1)
    b = k0 < Int32(0) ? k0 + K : k0
    return b, (u - fl) - T(0.5)
end
@inline function _grid_cell_p4(s, x::T, inv_L::T, K::Int32) where {T}
    u = _grid_coordinate_inv(x, inv_L, K)
    return _wrap_node(_window_base(s, u), K), u
end

@inline function _wrap_node(n::Int32, K::Int32)
    n < Int32(0) && return n + K
    n >= K && return n - K
    return n
end

@inline function _warp_sum(v::Float64)
    v += shfl_down_sync(0xffffffff, v, 16)
    v += shfl_down_sync(0xffffffff, v, 8)
    v += shfl_down_sync(0xffffffff, v, 4)
    v += shfl_down_sync(0xffffffff, v, 2)
    v += shfl_down_sync(0xffffffff, v, 1)
    return v
end

# Block-level reduction of 7 Float64 partials into `acc[1:7]` with one atomic
# per component per block. Every thread of the block must call it.
# Explicitly unrolled (no closure, no runtime tuple indexing -> 0 B local spill).
@inline function _block_accumulate7!(acc, vals::NTuple{7,Float64})
    shared = CuStaticSharedArray(Float64, (7, 32))
    tid0 = threadIdx().x - Int32(1)
    lane = (tid0 & Int32(31)) + Int32(1)
    warp = (tid0 >> Int32(5)) + Int32(1)
    nwarps = (blockDim().x + Int32(31)) >> Int32(5)
    s1 = _warp_sum(vals[1]); s2 = _warp_sum(vals[2]); s3 = _warp_sum(vals[3]); s4 = _warp_sum(vals[4])
    s5 = _warp_sum(vals[5]); s6 = _warp_sum(vals[6]); s7 = _warp_sum(vals[7])
    if lane == Int32(1)
        @inbounds begin
            shared[1, warp] = s1; shared[2, warp] = s2; shared[3, warp] = s3; shared[4, warp] = s4
            shared[5, warp] = s5; shared[6, warp] = s6; shared[7, warp] = s7
        end
    end
    sync_threads()
    if warp == Int32(1)
        ok = lane <= nwarps
        @inbounds begin
            t1 = _warp_sum(ok ? shared[1, lane] : 0.0)
            t2 = _warp_sum(ok ? shared[2, lane] : 0.0)
            t3 = _warp_sum(ok ? shared[3, lane] : 0.0)
            t4 = _warp_sum(ok ? shared[4, lane] : 0.0)
            t5 = _warp_sum(ok ? shared[5, lane] : 0.0)
            t6 = _warp_sum(ok ? shared[6, lane] : 0.0)
            t7 = _warp_sum(ok ? shared[7, lane] : 0.0)
        end
        if lane == Int32(1)
            Definitions.@red acc[1] += t1
            Definitions.@red acc[2] += t2
            Definitions.@red acc[3] += t3
            Definitions.@red acc[4] += t4
            Definitions.@red acc[5] += t5
            Definitions.@red acc[6] += t6
            Definitions.@red acc[7] += t7
        end
    end
    return nothing
end

# Multiply the transformed charge grid by G in place. With ENERGY, also reduce
# the mesh energy ½ Σ w |b̂|² G (acc[1]) and the six virial components
# ½ Σ w |b̂|² Vc[ab] (acc[2:7]); w is the Hermitian weight of the R2C axis.
function _solve_kernel!(spec::CuDeviceVector{Complex{T}}, G::CuDeviceVector{T},
                        Vc::CuDeviceMatrix{T}, acc::CuDeviceVector{Float64},
                        K1::Int32, K1h::Int32, nmodes::Int32, ::Val{ENERGY}) where {T,ENERGY}
    G = _const_ro(G); Vc = _const_ro(Vc)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    e = 0.0; v1 = 0.0; v2 = 0.0; v3 = 0.0; v4 = 0.0; v5 = 0.0; v6 = 0.0
    if idx <= nmodes
        @inbounds begin
            z = spec[idx]
            Gm = G[idx]
            if ENERGY
                m1 = (idx - Int32(1)) % K1h
                w = (m1 == Int32(0)) | (iseven(K1) & (m1 == K1 ÷ Int32(2))) ? 0.5 : 1.0
                a = w * Float64(abs2(z))
                e = a * Float64(Gm)
                v1 = a * Float64(Vc[1, idx]); v2 = a * Float64(Vc[2, idx]); v3 = a * Float64(Vc[3, idx])
                v4 = a * Float64(Vc[4, idx]); v5 = a * Float64(Vc[5, idx]); v6 = a * Float64(Vc[6, idx])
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
                           K1::Int32, K2::Int32, K3::Int32, box::Union{NTuple{3,T},AbstractVector{T}}, dim::Int32) where {T}
    spec = _const_ro(spec); box = _const_ro(box)
    @inbounds L = Definitions.box_lengths(box, Val(3))[dim]   # tuple or device geometry
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    K1h = K1 ÷ Int32(2) + Int32(1)
    idx > K1h * K2 * K3 && return
    @inbounds begin
        m1 = (idx - Int32(1)) % K1h
        rest = (idx - Int32(1)) ÷ K1h
        m2 = rest % K2
        m3 = rest ÷ K2
        m, K = dim == Int32(1) ? (m1, K1) : (dim == Int32(2) ? (m2, K2) : (m3, K3))
        s = (iseven(K) & (m == K ÷ Int32(2))) ? Int32(0) : (m <= K ÷ Int32(2) ? m : m - K)
        kd = T(2pi) * T(s) / L
        z = spec[idx]
        out[idx] = Complex{T}(imag(z) * kd, -real(z) * kd)
    end
    return
end

# ik gather: F_i = q_i Σ W E_ℓ; with ENERGY, E_i += ½ q_i u_i + bg q_i.
function _gather_ik_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, order,
                            ex::CuDeviceVector{T}, ey::CuDeviceVector{T}, ez::CuDeviceVector{T},
                            pot::CuDeviceVector{T},
                            box::Union{NTuple{3,T},AbstractVector{T}}, K1::Int32, K2::Int32, K3::Int32,
                            stencil::S, bg_v::Float64, ::Val{ENERGY}) where {T,S,ENERGY}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q); order = _const_ro(order)
    ex = _const_ro(ex); ey = _const_ro(ey); ez = _const_ro(ez); pot = _const_ro(pot); box = _const_ro(box)
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))   # tuple or device geometry
    t = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    t > length(rx) && return
    @inbounds begin
        i = order[t]
        qi = q[i]
        qi == zero(T) && return
        k1, w1, _ = window_stencil(stencil, _grid_coordinate(rx[i], Lx, K1))
        k2, w2, _ = window_stencil(stencil, _grid_coordinate(ry[i], Ly, K2))
        k3, w3, _ = window_stencil(stencil, _grid_coordinate(rz[i], Lz, K3))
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
        fx[i] += qi * sx
        fy[i] += qi * sy
        fz[i] += qi * sz
        if ENERGY
            bg = bg_v != 0.0 ? T(bg_v / (Float64(Lx) * Float64(Ly) * Float64(Lz))) : zero(T)
            Epot[i] += T(0.5) * qi * phi + bg * qi
        end
    end
    return
end

# =========================
#   Line kernels: 16 threads per particle (GROMACS-like)
# =========================
# Lane l of a particle's 16-lane group takes the (x, y) node pairs l, l+16, … of its P×P
# stencil (x fastest: lanes of one line touch adjacent grid words, a few sectors per warp
# access, as GROMACS's spread) and walks the P nodes along z. Spread: the P atomics of a
# line in parallel with the other lines (one thread per particle issued P³ sequential
# atomics). Gather: line partial sums reduced over the group with width-16 shuffles.
# Each lane needs all P z weights, but only its x and y node weights.
# `order[t]` is the particle of group t: a spatially sorted traversal (the neighbor list's cell
# order or the cluster order), so that a warp deposits into (and reads from) nearby grid nodes
# whatever the particle storage order.
const MESH_LANES = 16

@inline _stencil_order(::BSplineStencil{P}) where {P} = P
@inline _stencil_order(::ProlateStencil{P}) where {P} = P
@inline _stencil_order(::ProlatePolyStencil{P}) where {P} = P

# Element j (0-based, lane-dependent) of a tuple by an unrolled select: a dynamic tuple
# index would place the tuple in local memory (96 bytes per thread in the gather).
@inline function _tsel(t::NTuple{K,T}, j) where {K,T}
    r = t[1]
    for k in 2:K
        r = ifelse(j == k - 1, t[k], r)
    end
    return r
end
# weight and derivative of node j (0-based) of the stencil at u: (k0, w, dw)
@inline function _window_node(s::BSplineStencil{P}, u::T, j::Integer) where {P,T}
    k0, w, dw = window_stencil(s, u)
    return k0, _tsel(w, j), _tsel(dw, j)
end
# The P z nodes of one (x, y) line, unrolled (static tuple indices): spread q12·w3 into
# them; gather (Σ w3·c, Σ d3·c).
@inline _zspread!(grid, base, stride, k3, K3, q12, w3::NTuple{P}) where {P} =
    (ntuple(j -> (Definitions.@red grid[base + stride * _wrap_node(k3 + Int32(j - 1), K3)] += q12 * w3[j]; nothing), Val(P)); nothing)
@inline function _zgather(grid, base, stride, k3, K3, w3::NTuple{P,T}, d3::NTuple{P,T}) where {P,T}
    c = ntuple(j -> (@inbounds grid[base + stride * _wrap_node(k3 + Int32(j - 1), K3)]), Val(P))
    return sum(ntuple(j -> w3[j] * c[j], Val(P))), sum(ntuple(j -> d3[j] * c[j], Val(P)))
end
@inline function _window_node(s::ProlateStencil{P,T}, u::T, j::Integer) where {P,T}
    k0 = iseven(P) ? unsafe_trunc(Int32, floor(u)) - Int32(P ÷ 2 - 1) :
                     unsafe_trunc(Int32, floor(u + T(0.5))) - Int32((P - 1) ÷ 2)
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
    k0 = iseven(P) ? unsafe_trunc(Int32, floor(u)) - Int32(P ÷ 2 - 1) :
                     unsafe_trunc(Int32, floor(u + T(0.5))) - Int32((P - 1) ÷ 2)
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

@inline function _sum16(v)
    for off in (8, 4, 2, 1)
        v += shfl_down_sync(0xffffffff, v, off, 16)
    end
    return v
end

# Shared-weight lines. The 3P window weights (and derivatives) of a particle are evaluated once on
# the lanes of its group, one weight per lane and round, and the lines read theirs by warp
# shuffles; a line that evaluated its own weights needed up to P + 2·⌈P²/16⌉ of them. Dimension d
# sits on lanes o_d … o_d + P − 1 of its round: one round for all three dimensions when
# 3P ≤ MESH_LANES (P ≤ 5), two rounds ((x, y), then z) when 2P ≤ MESH_LANES (P ≤ 8), otherwise one
# round per dimension (P ≤ MESH_LANES, the largest window order). No lane leaves before the
# shuffles: groups past N (or uncharged particles) shuffle and skip the work.
@inline _window_base(::BSplineStencil{P}, u::T) where {P,T} = unsafe_trunc(Int32, floor(u)) - Int32(P - 1)
@inline _window_base(::ProlateStencil{P}, u::T) where {P,T} =
    iseven(P) ? unsafe_trunc(Int32, floor(u)) - Int32(P ÷ 2 - 1) : unsafe_trunc(Int32, floor(u + T(0.5))) - Int32((P - 1) ÷ 2)
@inline _window_base(::ProlatePolyStencil{P}, u::T) where {P,T} = first(_prolate_cell(Val(P), u))
@inline _lane_shfl(x, src) = shfl_sync(0xffffffff, x, src, MESH_LANES)   # src: 1-based lane of the group

# Weight and derivative this lane evaluates for each dimension's round, and the first lane o_d
# of each dimension: ((w1, w2, w3), (d1, d2, d3), (o1, o2, o3)). Rounds that hold two or three
# dimensions return the same value for them.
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
                               box::Union{NTuple{3,T},AbstractVector{T}}, K1::Int32, K2::Int32, K3::Int32,
                               stencil::S, xq=nothing) where {T,S}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q); order = _const_ro(order); box = _const_ro(box)
    P = _stencil_order(stencil)
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    inv_Lx = one(T) / Lx; inv_Ly = one(T) / Ly; inv_Lz = one(T) / Lz
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x - Int32(1)
    t = tid ÷ Int32(MESH_LANES) + Int32(1); lane = tid % Int32(MESH_LANES)
    active = t <= length(order)
    @inbounds begin
        i = order[active ? t : Int32(1)]
        qi = active ? q[i] : zero(T)
        xi = rx[i]; yi = ry[i]; zi = rz[i]
        # packed (x, y, z, q) for the device engine's pair kernel (it follows the spread)
        (xq !== nothing && active && lane == Int32(0)) && (xq[i] = (VecElement(xi), VecElement(yi), VecElement(zi), VecElement(qi)))
        u1 = _grid_coordinate_inv(xi, inv_Lx, K1); u2 = _grid_coordinate_inv(yi, inv_Ly, K2); u3 = _grid_coordinate_inv(zi, inv_Lz, K3)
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

# =========================
#   Super-cluster shared-memory tile spread (CP3b)
# =========================
# Accumulates all 64 slot atoms of one super-cluster into a tight periodic-aware
# shared-memory tile using block-scoped relaxed atomics, then flushes each
# non-zero voxel once to the global grid. Super-clusters whose tile exceeds the
# static SMEM budget (or wraps a full box axis) fall back inline to direct
# global relaxed atomics with zero host round-trips.
const SPREAD_SMEM = Ref(true)
const SPREAD_SMEM_THREADS = 256
const SPREAD_P4_SMEM_THREADS = 128       # tpa2 (2 threads/atom, 4 warps/block; dual-mesh & compat)
const SPREAD_P4_SINGLE_SMEM_THREADS = 64 # tpa1 (1 thread/atom, 2 warps/block; single-mesh P=4)
const SPREAD_TILE_CAP_F32 = 2197         # 13³ (8.6 KiB Float32)
const SPREAD_TILE_CAP_F64 = 1331         # 11³ (10.4 KiB Float64)
const SPREAD_P4_SMALL_TILE_CAP_F32 = 1280 # 5.0 KiB Float32 (max active blocks/SM on standard P=4 meshes)
const SPREAD_P4_TILE_CAP_F32 = 1536      # 6.0 KiB Float32 (medium-density P=4 meshes)
const SPREAD_P4_LARGE_TILE_CAP_F32 = 1792 # 7.0 KiB Float32 (dense P=4 meshes up to 12³ = 1728 voxels)
const SPREAD_P4_TILE_CAP_F64 = 1331      # 11³ (10.4 KiB Float64)
const SPREAD_DUAL_TILE_CAP_F32 = 1728    # 12³ × 2 (13.5 KiB Float32)
const SPREAD_DUAL_TILE_CAP_F64 = 1000    # 10³ × 2 (15.6 KiB Float64)
const SPREAD_P4_DUAL_TILE_CAP_F32 = 1728 # 12³ × 2 (13.5 KiB Float32, covers 80³ tiles)
const SPREAD_P4_DUAL_TILE_CAP_F64 = 1000

@inline _spread_tile_cap(::Type{Float32}) = Val(SPREAD_TILE_CAP_F32)
@inline _spread_tile_cap(::Type{Float64}) = Val(SPREAD_TILE_CAP_F64)
@inline _spread_tile_cap(::Type{Float32}, ::Val{4}) = Val(SPREAD_P4_TILE_CAP_F32)
@inline _spread_tile_cap(::Type{Float64}, ::Val{4}) = Val(SPREAD_P4_TILE_CAP_F64)
@inline _spread_tile_cap(::Type{T}, ::Val{P}) where {T,P} = _spread_tile_cap(T)

@inline _spread_dual_tile_cap(::Type{Float32}) = Val(SPREAD_DUAL_TILE_CAP_F32)
@inline _spread_dual_tile_cap(::Type{Float64}) = Val(SPREAD_DUAL_TILE_CAP_F64)
@inline _spread_dual_tile_cap(::Type{Float32}, ::Val{4}) = Val(SPREAD_P4_DUAL_TILE_CAP_F32)
@inline _spread_dual_tile_cap(::Type{Float64}, ::Val{4}) = Val(SPREAD_P4_DUAL_TILE_CAP_F64)
@inline _spread_dual_tile_cap(::Type{T}, ::Val{P}) where {T,P} = _spread_dual_tile_cap(T)

@inline _spread_tile_cap_int(::Type{Float32}) = SPREAD_TILE_CAP_F32
@inline _spread_tile_cap_int(::Type{Float64}) = SPREAD_TILE_CAP_F64
@inline _spread_tile_cap_int(::Type{Float32}, P::Integer) = P == 4 ? SPREAD_P4_LARGE_TILE_CAP_F32 : SPREAD_TILE_CAP_F32
@inline _spread_tile_cap_int(::Type{Float64}, P::Integer) = P == 4 ? SPREAD_P4_TILE_CAP_F64 : SPREAD_TILE_CAP_F64
@inline _spread_dual_tile_cap_int(::Type{Float32}) = SPREAD_DUAL_TILE_CAP_F32
@inline _spread_dual_tile_cap_int(::Type{Float64}) = SPREAD_DUAL_TILE_CAP_F64
@inline _spread_dual_tile_cap_int(::Type{Float32}, P::Integer) = P == 4 ? SPREAD_P4_DUAL_TILE_CAP_F32 : SPREAD_DUAL_TILE_CAP_F32
@inline _spread_dual_tile_cap_int(::Type{Float64}, P::Integer) = P == 4 ? SPREAD_P4_DUAL_TILE_CAP_F64 : SPREAD_DUAL_TILE_CAP_F64
@inline _gather_tile_cap_int(::Type{Float32}) = GATHER_TILE_CAP_F32
@inline _gather_tile_cap_int(::Type{Float64}) = GATHER_TILE_CAP_F64
@inline _gather_tile_cap_int(::Type{Float32}, P::Integer) = P == 4 ? GATHER_P4_LARGE_TILE_CAP_F32 : GATHER_TILE_CAP_F32
@inline _gather_tile_cap_int(::Type{T}, ::Integer) where {T} = _gather_tile_cap_int(T)
@inline _gather_dual_tile_cap_int(::Type{Float32}) = GATHER_DUAL_TILE_CAP_F32
@inline _gather_dual_tile_cap_int(::Type{Float64}) = GATHER_DUAL_TILE_CAP_F64
@inline _gather_dual_tile_cap_int(::Type{Float32}, P::Integer) = P == 4 ? GATHER_P4_DUAL_TILE_CAP_F32 : GATHER_DUAL_TILE_CAP_F32
@inline _gather_dual_tile_cap_int(::Type{Float64}, ::Integer) = GATHER_DUAL_TILE_CAP_F64

# Mesh-density tier for single-mesh P = 4 Float32 static SMEM tile capacity (100% hardware-general).
@inline function _p4_single_tile_tier(N::Integer, K1::Integer, K2::Integer, K3::Integer)
    M = Float64(K1) * Float64(K2) * Float64(K3)
    side = cbrt(64.0 * M / Float64(max(N, 1))) + 3.0
    v = side * side * side
    v <= 720.0 && return 1
    v <= 920.0 && return 2
    return 3
end

# Bit-exact idiv-free quotient/remainder for small tile indices (0 <= idx < 65536, 1 <= d < 65536).
@inline function _fast_divmod_small(idx::Int32, d::Int32, inv_d::Float32)
    q = unsafe_trunc(Int32, Float32(idx) * inv_d)
    r = idx - q * d
    if r >= d
        q += Int32(1)
        r -= d
    elseif r < Int32(0)
        q -= Int32(1)
        r += d
    end
    return q, r
end

# Incremental 3D tile cursor: computes (dx, dy, dz) and stride increments (sdx, sdy, sdz) once
# before the tile loop, eliminating per-voxel divmod inside both NOWRAP and WRAP tile passes.
@inline function _init_tile_cursor(tid0::Int32, step::Int32, nx::Int32, nxy::Int32)
    inv_nxy = 1.0f0 / Float32(nxy)
    inv_nx = 1.0f0 / Float32(nx)
    dz, rem = _fast_divmod_small(tid0, nxy, inv_nxy)
    dy, dx = _fast_divmod_small(rem, nx, inv_nx)
    sdz, srem = _fast_divmod_small(step, nxy, inv_nxy)
    sdy, sdx = _fast_divmod_small(srem, nx, inv_nx)
    return dx, dy, dz, sdx, sdy, sdz
end

@inline function _step_tile_cursor(dx::Int32, dy::Int32, dz::Int32,
                                   sdx::Int32, sdy::Int32, sdz::Int32,
                                   nx::Int32, ny::Int32)
    dx += sdx
    if dx >= nx
        dx -= nx
        dy += Int32(1)
    end
    dy += sdy
    if dy >= ny
        dy -= ny
        dz += Int32(1)
    end
    dz += sdz
    return dx, dy, dz
end

const _MESH_SMEM_CONFIGURED = Dict{UInt,Bool}()

# Prefer maximum shared-memory carveout once per compiled super-cluster tile kernel so
# multi-block SMEM occupancy is not capped by the default split carveout (hardware-general,
# one-time driver attribute before kernel launch -> 100% CUDA-graph safe).
@inline function _configure_mesh_smem!(k)
    key = UInt(k.fun.handle)
    haskey(_MESH_SMEM_CONFIGURED, key) && return nothing
    CUDA.attributes(k.fun)[CUDA.FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT] = 100
    _MESH_SMEM_CONFIGURED[key] = true
    return nothing
end

# Branchless incremental global grid index step for NOWRAP 3D SMEM tile loops.
@inline function _step_nowrap_gidx(gidx::Int32, dx::Int32, dy::Int32,
                                   gstep::Int32, sdx::Int32, sdy::Int32,
                                   nx::Int32, ny::Int32, gx_wrap::Int32, gy_wrap::Int32)
    gidx += gstep
    dx += sdx
    cx = dx >= nx
    dx = ifelse(cx, dx - nx, dx)
    dy += ifelse(cx, Int32(1), Int32(0))
    gidx += ifelse(cx, gx_wrap, Int32(0))
    dy += sdy
    cy = dy >= ny
    dy = ifelse(cy, dy - ny, dy)
    gidx += ifelse(cy, gy_wrap, Int32(0))
    return gidx, dx, dy
end

# Cyclic 4-tuple rotation by r in 0..3 (branchless 2-stage select).
@inline function _rot4(t::NTuple{4,T}, r::Int32) where {T}
    t = (r & Int32(1)) != Int32(0) ? (t[2], t[3], t[4], t[1]) : t
    t = (r & Int32(2)) != Int32(0) ? (t[3], t[4], t[1], t[2]) : t
    return t
end

# Single-instruction round-to-nearest-even Float32 -> Int32 (for Int32 fixed-point SMEM tiles;
# enables native single-instruction SMEM ATOMS.ADD instead of emulated Float32 CAS spin-loops).
@inline function _f32_to_i32_rn(x::Float32)
    return Base.llvmcall(
        """%r = call i32 asm "cvt.rni.s32.f32 \$0, \$1;", "=r,f"(float %0)
           ret i32 %r""",
        Int32, Tuple{Float32}, x)
end

# Super-cluster SMEM spread/gather requires the typical 64-atom tile (plus stencil margin)
# to fit inside the shared-memory tile cap. On sparse meshes (e.g. molten salt or tall
# vacuum slabs with low N / (K1*K2*K3)), super-clusters overflow `cap` and fall back to
# low-occupancy global writes/reads; skip the SMEM kernels and use the fast 16-lane strided
# line kernels directly.
@inline function _smem_mesh_dense(N::Integer, K1::Integer, K2::Integer, K3::Integer,
                                  P::Integer, cap::Integer)
    N > 0 || return false
    M = Float64(K1) * Float64(K2) * Float64(K3)
    side = cbrt(64.0 * M / Float64(N)) + Float64(P - 1)
    return (side * side * side) <= 0.78 * Float64(cap)
end

@inline function _mic_idx(b::Int32, ref::Int32, K::Int32)
    d = b - ref
    half = K >> Int32(1)
    d = ifelse(d > half, d - K, d)
    d = ifelse(d < -half, d + K, d)
    return d
end

@inline function _spread_weights4(stencil, u1::T, u2::T, u3::T, sub::Int32) where {T}
    P = _stencil_order(stencil)
    u = ifelse(sub == Int32(0), u1, ifelse(sub == Int32(1), u2, u3))
    _, w = window_weights(stencil, u)
    w1 = ntuple(j -> shfl_sync(0xffffffff, w[j], Int32(1), 4), Val(P))
    w2 = ntuple(j -> shfl_sync(0xffffffff, w[j], Int32(2), 4), Val(P))
    w3 = ntuple(j -> shfl_sync(0xffffffff, w[j], Int32(3), 4), Val(P))
    return w1, w2, w3
end

# P = 4 tpa1 weight/stencil evaluation from `_grid_cell_p4` local offset (tau for ProlatePolyStencil, u otherwise).
@inline function _weights_p4_tpa1(s::ProlatePolyStencil{4,T,D,2}, tau::T) where {T,D}
    p0, p3 = _node_poly_val_pair(s.c, tau, Val(1))
    p1, p2 = _node_poly_val_pair(s.c, tau, Val(2))
    return (p0, p1, p2, p3)
end
@inline _weights_p4_tpa1(s, u::T) where {T} = window_weights(s, u)[2]

@inline function _stencil_p4_tpa1(s::ProlatePolyStencil{4,T,D,2}, tau::T) where {T,D}
    p0, d0, p3, d3 = _node_poly_pair(s.c, tau, Val(1))
    p1, d1, p2, d2 = _node_poly_pair(s.c, tau, Val(2))
    return (p0, p1, p2, p3), (d0, d1, d2, d3)
end
@inline function _stencil_p4_tpa1(s, u::T) where {T}
    _, w, dw = window_stencil(s, u)
    return w, dw
end

# P = 4 tpa2 weight evaluation (2 threads/atom) from `_grid_cell_p4` local offset:
# sub=0 evaluates outer mirror pair (0, 3), sub=1 evaluates inner mirror pair (1, 2)
# in lockstep with zero divergence, needing only 4 shfl_xor_sync calls.
@inline function _spread_weights2_cell(s::ProlatePolyStencil{4,T,D,2}, tau1::T, tau2::T, tau3::T, sub::Int32) where {T,D}
    is0 = (sub == Int32(0))
    wx_a, wx_b = _node_poly_val2_pair(s.c, tau1, is0)
    y_a, y_b = _node_poly_val2_pair(s.c, tau2, is0)
    z_a, z_b = _node_poly_val2_pair(s.c, tau3, is0)
    y_pa = shfl_xor_sync(0xffffffff, y_a, Int32(1))
    y_pb = shfl_xor_sync(0xffffffff, y_b, Int32(1))
    z_pa = shfl_xor_sync(0xffffffff, z_a, Int32(1))
    z_pb = shfl_xor_sync(0xffffffff, z_b, Int32(1))
    w2 = (ifelse(is0, y_a, y_pa), ifelse(is0, y_pa, y_a), ifelse(is0, y_pb, y_b), ifelse(is0, y_b, y_pb))
    w3 = (ifelse(is0, z_a, z_pa), ifelse(is0, z_pa, z_a), ifelse(is0, z_pb, z_b), ifelse(is0, z_b, z_pb))
    return wx_a, wx_b, w2, w3
end
@inline function _spread_weights2_cell(s, u1::T, u2::T, u3::T, sub::Int32) where {T}
    is0 = (sub == Int32(0))
    _, w1 = window_weights(s, u1)
    _, w2 = window_weights(s, u2)
    _, w3 = window_weights(s, u3)
    return ifelse(is0, w1[1], w1[2]), ifelse(is0, w1[4], w1[3]), w2, w3
end

@inline function _spread_weights2(s::ProlatePolyStencil{4,T,D,2}, u1::T, u2::T, u3::T, sub::Int32) where {T,D}
    _, tau1 = _prolate_cell(Val(4), u1)
    _, tau2 = _prolate_cell(Val(4), u2)
    _, tau3 = _prolate_cell(Val(4), u3)
    return _spread_weights2_cell(s, tau1, tau2, tau3, sub)
end
@inline _spread_weights2(s, u1::T, u2::T, u3::T, sub::Int32) where {T} = _spread_weights2_cell(s, u1, u2, u3, sub)

# 40-mul factored tpa2 tile spread (hoists qak = qa*w3k, qbk = qb*w3k per z-plane).
@generated function _spread_p4_tile!(tile, base_a::Int32, dx_ab::Int32, qa::T, qb::T,
                                     w2::NTuple{4,T}, yoff::NTuple{4,Int32},
                                     w3::NTuple{4,T}, zoff::NTuple{4,Int32}) where {T}
    ex = Expr(:block, Expr(:meta, :inline))
    for k3 in 1:4
        push!(ex.args, :(bz = base_a + zoff[$k3]), :(w3k = w3[$k3]),
              :(qak = qa * w3k), :(qbk = qb * w3k))
        for k2 in 1:4
            push!(ex.args,
                  :(b23 = bz + yoff[$k2]),
                  :(w2k = w2[$k2]),
                  :(Definitions.@red tile[b23] += qak * w2k),
                  :(Definitions.@red tile[b23 + dx_ab] += qbk * w2k))
        end
    end
    push!(ex.args, :(return nothing))
    return ex
end

@generated function _spread_p4_tile_i32!(tile, base_a::Int32, dx_ab::Int32, qa::Float32, qb::Float32,
                                         w2::NTuple{4,Float32}, yoff::NTuple{4,Int32},
                                         w3::NTuple{4,Float32}, zoff::NTuple{4,Int32})
    ex = Expr(:block, Expr(:meta, :inline))
    for k3 in 1:4
        push!(ex.args, :(bz = base_a + zoff[$k3]), :(w3k = w3[$k3]),
              :(qak = qa * w3k), :(qbk = qb * w3k))
        for k2 in 1:4
            push!(ex.args,
                  :(b23 = bz + yoff[$k2]),
                  :(w2k = w2[$k2]),
                  :(Definitions.@red tile[b23] += _f32_to_i32_rn(qak * w2k)),
                  :(Definitions.@red tile[b23 + dx_ab] += _f32_to_i32_rn(qbk * w2k)))
        end
    end
    push!(ex.args, :(return nothing))
    return ex
end

# Cold global fallback for tpa2 P=4 spread: looped with on-the-fly periodic wrap
# so it never inflates the hot SMEM path's register count.
@inline function _spread_p4_glob!(grid, b1::Int32, b2::Int32, b3::Int32,
                                  K1::Int32, K2::Int32, K3::Int32, k1k2::Int32,
                                  j1a::Int32, j1b::Int32, qa::T, qb::T,
                                  w2::NTuple{4,T}, w3::NTuple{4,T}) where {T}
    base_a = _wrap_node(b1 + j1a, K1) + Int32(1)
    base_b = _wrap_node(b1 + j1b, K1) + Int32(1)
    for k3 in Int32(0):Int32(3)
        zk = k1k2 * _wrap_node(b3 + k3, K3)
        w3k = _tsel(w3, k3)
        qak = qa * w3k; qbk = qb * w3k
        for k2 in Int32(0):Int32(3)
            yz = zk + K1 * _wrap_node(b2 + k2, K2)
            w2k = _tsel(w2, k2)
            Definitions.@red grid[base_a + yz] += qak * w2k
            Definitions.@red grid[base_b + yz] += qbk * w2k
        end
    end
    return nothing
end

@generated function _spread_p4_tpa1_tile_i32!(tile, base0::Int32,
                                              q1::Float32, q2::Float32, q3::Float32, q4::Float32,
                                              xoff::NTuple{4,Int32}, w2::NTuple{4,Float32}, yoff::NTuple{4,Int32},
                                              w3::NTuple{4,Float32}, zoff::NTuple{4,Int32})
    ex = Expr(:block, Expr(:meta, :inline))
    for k3 in 1:4
        push!(ex.args, :(bz = base0 + zoff[$k3]), :(w3k = w3[$k3]))
        for k2 in 1:4
            push!(ex.args,
                  :(b23 = bz + yoff[$k2]),
                  :(w23 = w2[$k2] * w3k),
                  :(Definitions.@red tile[b23 + xoff[1]] += _f32_to_i32_rn(q1 * w23)),
                  :(Definitions.@red tile[b23 + xoff[2]] += _f32_to_i32_rn(q2 * w23)),
                  :(Definitions.@red tile[b23 + xoff[3]] += _f32_to_i32_rn(q3 * w23)),
                  :(Definitions.@red tile[b23 + xoff[4]] += _f32_to_i32_rn(q4 * w23)))
        end
    end
    push!(ex.args, :(return nothing))
    return ex
end

@generated function _spread_p4_tpa1_tile!(tile, base0::Int32,
                                          q1::T, q2::T, q3::T, q4::T,
                                          xoff::NTuple{4,Int32}, w2::NTuple{4,T}, yoff::NTuple{4,Int32},
                                          w3::NTuple{4,T}, zoff::NTuple{4,Int32}) where {T}
    ex = Expr(:block, Expr(:meta, :inline))
    for k3 in 1:4
        push!(ex.args, :(bz = base0 + zoff[$k3]), :(w3k = w3[$k3]))
        for k2 in 1:4
            push!(ex.args,
                  :(b23 = bz + yoff[$k2]),
                  :(w23 = w2[$k2] * w3k),
                  :(Definitions.@red tile[b23 + xoff[1]] += q1 * w23),
                  :(Definitions.@red tile[b23 + xoff[2]] += q2 * w23),
                  :(Definitions.@red tile[b23 + xoff[3]] += q3 * w23),
                  :(Definitions.@red tile[b23 + xoff[4]] += q4 * w23))
        end
    end
    push!(ex.args, :(return nothing))
    return ex
end

# Looped global fallback for tpa1 spread so cold overflow path never inflates hot SMEM register count.
@inline function _spread_p4_tpa1_glob!(grid, xoff::NTuple{4,Int32}, yoff::NTuple{4,Int32}, zoff::NTuple{4,Int32},
                                       q1::T, q2::T, q3::T, q4::T,
                                       w2::NTuple{4,T}, w3::NTuple{4,T}) where {T}
    for k3 in Int32(0):Int32(3)
        zk = _tsel(zoff, k3) + Int32(1)
        w3k = _tsel(w3, k3)
        for k2 in Int32(0):Int32(3)
            yz = zk + _tsel(yoff, k2)
            w23 = _tsel(w2, k2) * w3k
            Definitions.@red grid[yz + xoff[1]] += q1 * w23
            Definitions.@red grid[yz + xoff[2]] += q2 * w23
            Definitions.@red grid[yz + xoff[3]] += q3 * w23
            Definitions.@red grid[yz + xoff[4]] += q4 * w23
        end
    end
    return nothing
end

# Specialized P = 4 single-mesh super-cluster SMEM spread (64 threads/block = 1 thread/atom, 2 warps/block).
# Halves bbox prologue work vs 128-thr, eliminates all weight shuffles, rotates 32-way across
# (x_rot in 0..3, y_rot in 0..3, z_rot in {0, 2}) for collision-free SMEM ATOMS.ADD, and uses
# incremental 3D tile cursor + branchless NOWRAP flush.
function _spread_p4_tpa1_supercluster_kernel!(grid, rx, ry, rz, q,
                                              perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                              box, K1::Int32, K2::Int32, K3::Int32,
                                              stencil::S, ::Val{CAP}) where {S,CAP}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q)
    perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return

    T = eltype(rx)
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    inv_Lx = one(T) / Lx; inv_Ly = one(T) / Ly; inv_Lz = one(T) / Lz

    tid0 = threadIdx().x - Int32(1)
    warp_id = tid0 >> Int32(5)
    lane = tid0 & Int32(31)

    tile = CuStaticSharedArray(T === Float32 ? Int32 : T, CAP)
    sref = CuStaticSharedArray(Int32, (3, 2))
    sbb = CuStaticSharedArray(Int32, (6, 2))
    sqm = CuStaticSharedArray(Float32, 2)

    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    @inbounds i = perm[slot]
    xi = zero(T); yi = zero(T); zi = zero(T); qi = zero(T)
    if i != Int32(0)
        @inbounds begin
            xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = q[i]
        end
    end
    active = (i != Int32(0)) & (qi != zero(T))

    b1, t1 = active ? _grid_cell_p4(stencil, xi, inv_Lx, K1) : (Int32(0), zero(T))
    b2, t2 = active ? _grid_cell_p4(stencil, yi, inv_Ly, K2) : (Int32(0), zero(T))
    b3, t3 = active ? _grid_cell_p4(stencil, zi, inv_Lz, K3) : (Int32(0), zero(T))

    mask = vote_ballot_sync(0xffffffff, active)
    src = ifelse(mask != UInt32(0), Int32(trailing_zeros(mask)) + Int32(1), Int32(1))
    wb1 = shfl_sync(0xffffffff, b1, src)
    wb2 = shfl_sync(0xffffffff, b2, src)
    wb3 = shfl_sync(0xffffffff, b3, src)
    if lane == Int32(0)
        @inbounds begin
            sref[1, warp_id + Int32(1)] = ifelse(mask != UInt32(0), wb1, Int32(-1))
            sref[2, warp_id + Int32(1)] = wb2
            sref[3, warp_id + Int32(1)] = wb3
        end
    end
    sync_threads()

    @inbounds begin
        r10 = sref[1, 1]
        use0 = r10 >= Int32(0)
        ref1 = ifelse(use0, r10, sref[1, 2])
        ref2 = ifelse(use0, sref[2, 1], sref[2, 2])
        ref3 = ifelse(use0, sref[3, 1], sref[3, 2])
    end
    ref1 < Int32(0) && return

    d1 = active ? _mic_idx(b1, ref1, K1) : Int32(0)
    d2 = active ? _mic_idx(b2, ref2, K2) : Int32(0)
    d3 = active ? _mic_idx(b3, ref3, K3) : Int32(0)

    mn1 = d1; mx1 = d1; mn2 = d2; mx2 = d2; mn3 = d3; mx3 = d3
    qm = (T === Float32 && active) ? abs(Float32(qi)) : 0.0f0
    for off in (Int32(16), Int32(8), Int32(4), Int32(2), Int32(1))
        mn1 = min(mn1, shfl_down_sync(0xffffffff, mn1, off))
        mx1 = max(mx1, shfl_down_sync(0xffffffff, mx1, off))
        mn2 = min(mn2, shfl_down_sync(0xffffffff, mn2, off))
        mx2 = max(mx2, shfl_down_sync(0xffffffff, mx2, off))
        mn3 = min(mn3, shfl_down_sync(0xffffffff, mn3, off))
        mx3 = max(mx3, shfl_down_sync(0xffffffff, mx3, off))
        T === Float32 && (qm = max(qm, shfl_down_sync(0xffffffff, qm, off)))
    end
    if lane == Int32(0)
        @inbounds begin
            sbb[1, warp_id + Int32(1)] = mn1; sbb[2, warp_id + Int32(1)] = mx1
            sbb[3, warp_id + Int32(1)] = mn2; sbb[4, warp_id + Int32(1)] = mx2
            sbb[5, warp_id + Int32(1)] = mn3; sbb[6, warp_id + Int32(1)] = mx3
            T === Float32 && (sqm[warp_id + Int32(1)] = qm)
        end
    end
    sync_threads()

    @inbounds begin
        dmin1 = min(sbb[1, 1], sbb[1, 2]); dmax1 = max(sbb[2, 1], sbb[2, 2])
        dmin2 = min(sbb[3, 1], sbb[3, 2]); dmax2 = max(sbb[4, 1], sbb[4, 2])
        dmin3 = min(sbb[5, 1], sbb[5, 2]); dmax3 = max(sbb[6, 1], sbb[6, 2])
        qmax = T === Float32 ? max(sqm[1], sqm[2]) : 1.0f0
    end

    nx = (dmax1 - dmin1) + Int32(4)
    ny = (dmax2 - dmin2) + Int32(4)
    nz = (dmax3 - dmin3) + Int32(4)
    nvox64 = Int64(nx) * Int64(ny) * Int64(nz)
    scale_ok = T === Float32 ? ((qmax > 1.0f-20) & (qmax < 1.0f20)) : true
    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(CAP)) & scale_ok
    scale_q = (T === Float32 && use_smem) ? (16777216.0f0 / qmax) : 1.0f0

    if use_smem
        nvox = unsafe_trunc(Int32, nvox64)
        idx = tid0 + Int32(1)
        z_tile = T === Float32 ? Int32(0) : zero(T)
        while idx + Int32(192) <= nvox
            @inbounds begin
                tile[idx] = z_tile
                tile[idx + Int32(64)] = z_tile
                tile[idx + Int32(128)] = z_tile
                tile[idx + Int32(192)] = z_tile
            end
            idx += Int32(256)
        end
        while idx <= nvox
            @inbounds tile[idx] = z_tile
            idx += Int32(SPREAD_P4_SINGLE_SMEM_THREADS)
        end
    end

    w1 = _weights_p4_tpa1(stencil, t1)
    w2 = _weights_p4_tpa1(stencil, t2)
    w3 = _weights_p4_tpa1(stencil, t3)
    x_rot = lane & Int32(3)
    y_rot = (lane >> Int32(2)) & Int32(3)
    z_rot = (lane >> Int32(3)) & Int32(2)
    w1_r = _rot4(w1, x_rot)
    w2_r = _rot4(w2, y_rot)
    w3_r = _rot4(w3, z_rot)

    if use_smem
        sync_threads()
        nvox = unsafe_trunc(Int32, nvox64)
        nxy = nx * ny
        if active
            base0 = (d1 - dmin1) + nx * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
            xoff = _rot4((Int32(0), Int32(1), Int32(2), Int32(3)), x_rot)
            yoff = _rot4((Int32(0), nx, nx + nx, Int32(3) * nx), y_rot)
            zoff = _rot4((Int32(0), nxy, nxy + nxy, Int32(3) * nxy), z_rot)
            if T === Float32
                qs = qi * scale_q
                _spread_p4_tpa1_tile_i32!(tile, base0, qs * w1_r[1], qs * w1_r[2], qs * w1_r[3], qs * w1_r[4],
                                          xoff, w2_r, yoff, w3_r, zoff)
            else
                _spread_p4_tpa1_tile!(tile, base0, qi * w1_r[1], qi * w1_r[2], qi * w1_r[3], qi * w1_r[4],
                                      xoff, w2_r, yoff, w3_r, zoff)
            end
        end
        sync_threads()

        ox = _wrap_node(ref1 + dmin1, K1)
        oy = _wrap_node(ref2 + dmin2, K2)
        oz = _wrap_node(ref3 + dmin3, K3)
        k1k2 = K1 * K2
        inv_scale_q = T === Float32 ? (qmax * 5.9604645f-8) : 1.0f0
        z_tile = T === Float32 ? Int32(0) : zero(T)
        dx, dy, dz, sdx, sdy, sdz = _init_tile_cursor(tid0, Int32(SPREAD_P4_SINGLE_SMEM_THREADS), nx, nxy)
        idx0 = tid0
        if (ox + nx <= K1) & (oy + ny <= K2) & (oz + nz <= K3)
            gidx = ox + K1 * oy + k1k2 * oz + Int32(1) + dx + K1 * dy + k1k2 * dz
            gstep = sdx + K1 * sdy + k1k2 * sdz
            gx_wrap = K1 - nx; gy_wrap = k1k2 - K1 * ny
            while idx0 < nvox
                @inbounds raw = tile[idx0 + Int32(1)]
                if raw != z_tile
                    val = T === Float32 ? (Float32(raw) * inv_scale_q) : raw
                    Definitions.@red grid[gidx] += val
                end
                idx0 += Int32(SPREAD_P4_SINGLE_SMEM_THREADS)
                gidx, dx, dy = _step_nowrap_gidx(gidx, dx, dy, gstep, sdx, sdy, nx, ny, gx_wrap, gy_wrap)
            end
        else
            while idx0 < nvox
                @inbounds raw = tile[idx0 + Int32(1)]
                if raw != z_tile
                    gx = ox + dx; gx = ifelse(gx >= K1, gx - K1, gx)
                    gy = oy + dy; gy = ifelse(gy >= K2, gy - K2, gy)
                    gz = oz + dz; gz = ifelse(gz >= K3, gz - K3, gz)
                    val = T === Float32 ? (Float32(raw) * inv_scale_q) : raw
                    Definitions.@red grid[gx + K1 * gy + k1k2 * gz + Int32(1)] += val
                end
                idx0 += Int32(SPREAD_P4_SINGLE_SMEM_THREADS)
                dx, dy, dz = _step_tile_cursor(dx, dy, dz, sdx, sdy, sdz, nx, ny)
            end
        end
    else
        if active
            k1k2 = K1 * K2
            xoff = _rot4(_gather_offsets(Int32(1), b1, K1, Val(4)), x_rot)
            yoff = _rot4(_gather_offsets(K1, b2, K2, Val(4)), y_rot)
            zoff = _rot4(_gather_offsets(k1k2, b3, K3, Val(4)), z_rot)
            _spread_p4_tpa1_glob!(grid, xoff, yoff, zoff,
                                  qi * w1_r[1], qi * w1_r[2], qi * w1_r[3], qi * w1_r[4], w2_r, w3_r)
        end
    end
    return
end

# Backwards-compatible 128-thread P = 4 super-cluster SMEM spread (2 threads/atom, 16 atoms/warp).
function _spread_p4_supercluster_kernel!(grid, rx, ry, rz, q,
                                         perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                         box, K1::Int32, K2::Int32, K3::Int32,
                                         stencil::S, ::Val{CAP}) where {S,CAP}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q)
    perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return

    T = eltype(rx)
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    inv_Lx = one(T) / Lx; inv_Ly = one(T) / Ly; inv_Lz = one(T) / Lz

    tid0 = threadIdx().x - Int32(1)
    atom = tid0 >> Int32(1)
    sub = tid0 & Int32(1)
    warp_id = tid0 >> Int32(5)
    lane = tid0 & Int32(31)
    atom_w = lane >> Int32(1)

    tile = CuStaticSharedArray(T === Float32 ? Int32 : T, CAP)
    sref = CuStaticSharedArray(Int32, (3, 4))
    sbb = CuStaticSharedArray(Int32, (6, 4))
    sqm = CuStaticSharedArray(Float32, 4)

    slot = (S_id - Int32(1)) * Int32(64) + atom + Int32(1)
    @inbounds i = perm[slot]
    xi = zero(T); yi = zero(T); zi = zero(T); qi = zero(T)
    if i != Int32(0)
        @inbounds begin
            xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = q[i]
        end
    end
    active = (i != Int32(0)) & (qi != zero(T))

    b1, t1 = active ? _grid_cell_p4(stencil, xi, inv_Lx, K1) : (Int32(0), zero(T))
    b2, t2 = active ? _grid_cell_p4(stencil, yi, inv_Ly, K2) : (Int32(0), zero(T))
    b3, t3 = active ? _grid_cell_p4(stencil, zi, inv_Lz, K3) : (Int32(0), zero(T))

    mask = vote_ballot_sync(0xffffffff, active & (sub == Int32(0)))
    src = ifelse(mask != UInt32(0), Int32(trailing_zeros(mask)) + Int32(1), Int32(1))
    wb1 = shfl_sync(0xffffffff, b1, src)
    wb2 = shfl_sync(0xffffffff, b2, src)
    wb3 = shfl_sync(0xffffffff, b3, src)
    if lane == Int32(0)
        @inbounds begin
            sref[1, warp_id + Int32(1)] = ifelse(mask != UInt32(0), wb1, Int32(-1))
            sref[2, warp_id + Int32(1)] = wb2
            sref[3, warp_id + Int32(1)] = wb3
        end
    end
    sync_threads()

    ref1 = Int32(-1); ref2 = Int32(0); ref3 = Int32(0)
    @inbounds for w in Int32(1):Int32(4)
        r1 = sref[1, w]
        if (ref1 < Int32(0)) & (r1 >= Int32(0))
            ref1 = r1; ref2 = sref[2, w]; ref3 = sref[3, w]
        end
    end
    ref1 < Int32(0) && return

    d1 = active ? _mic_idx(b1, ref1, K1) : Int32(0)
    d2 = active ? _mic_idx(b2, ref2, K2) : Int32(0)
    d3 = active ? _mic_idx(b3, ref3, K3) : Int32(0)

    mn1 = d1; mx1 = d1; mn2 = d2; mx2 = d2; mn3 = d3; mx3 = d3
    qm = (T === Float32 && active) ? abs(Float32(qi)) : 0.0f0
    for off in (Int32(16), Int32(8), Int32(4), Int32(2))
        mn1 = min(mn1, shfl_down_sync(0xffffffff, mn1, off))
        mx1 = max(mx1, shfl_down_sync(0xffffffff, mx1, off))
        mn2 = min(mn2, shfl_down_sync(0xffffffff, mn2, off))
        mx2 = max(mx2, shfl_down_sync(0xffffffff, mx2, off))
        mn3 = min(mn3, shfl_down_sync(0xffffffff, mn3, off))
        mx3 = max(mx3, shfl_down_sync(0xffffffff, mx3, off))
        T === Float32 && (qm = max(qm, shfl_down_sync(0xffffffff, qm, off)))
    end
    if lane == Int32(0)
        @inbounds begin
            sbb[1, warp_id + Int32(1)] = mn1; sbb[2, warp_id + Int32(1)] = mx1
            sbb[3, warp_id + Int32(1)] = mn2; sbb[4, warp_id + Int32(1)] = mx2
            sbb[5, warp_id + Int32(1)] = mn3; sbb[6, warp_id + Int32(1)] = mx3
            T === Float32 && (sqm[warp_id + Int32(1)] = qm)
        end
    end
    sync_threads()

    @inbounds begin
        dmin1 = min(min(sbb[1, 1], sbb[1, 2]), min(sbb[1, 3], sbb[1, 4]))
        dmax1 = max(max(sbb[2, 1], sbb[2, 2]), max(sbb[2, 3], sbb[2, 4]))
        dmin2 = min(min(sbb[3, 1], sbb[3, 2]), min(sbb[3, 3], sbb[3, 4]))
        dmax2 = max(max(sbb[4, 1], sbb[4, 2]), max(sbb[4, 3], sbb[4, 4]))
        dmin3 = min(min(sbb[5, 1], sbb[5, 2]), min(sbb[5, 3], sbb[5, 4]))
        dmax3 = max(max(sbb[6, 1], sbb[6, 2]), max(sbb[6, 3], sbb[6, 4]))
        qmax = T === Float32 ? max(max(sqm[1], sqm[2]), max(sqm[3], sqm[4])) : 1.0f0
    end

    nx = (dmax1 - dmin1) + Int32(4)
    ny = (dmax2 - dmin2) + Int32(4)
    nz = (dmax3 - dmin3) + Int32(4)
    nvox64 = Int64(nx) * Int64(ny) * Int64(nz)
    scale_ok = T === Float32 ? ((qmax > 1.0f-20) & (qmax < 1.0f20)) : true
    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(CAP)) & scale_ok
    scale_q = (T === Float32 && use_smem) ? (16777216.0f0 / qmax) : 1.0f0

    if use_smem
        nvox = unsafe_trunc(Int32, nvox64)
        idx = tid0 + Int32(1)
        z_tile = T === Float32 ? Int32(0) : zero(T)
        while idx + Int32(384) <= nvox
            @inbounds begin
                tile[idx] = z_tile
                tile[idx + Int32(128)] = z_tile
                tile[idx + Int32(256)] = z_tile
                tile[idx + Int32(384)] = z_tile
            end
            idx += Int32(512)
        end
        while idx <= nvox
            @inbounds tile[idx] = z_tile
            idx += Int32(SPREAD_P4_SMEM_THREADS)
        end
    end

    wx_a, wx_b, w2, w3 = _spread_weights2_cell(stencil, t1, t2, t3, sub)
    j1a = sub
    j1b = Int32(3) - sub

    if use_smem
        sync_threads()
        nvox = unsafe_trunc(Int32, nvox64)
        nxy = nx * ny
        if active
            y_rot = atom_w & Int32(3)
            z_rot = (atom_w >> Int32(2)) & Int32(3)
            w2_r = _rot4(w2, y_rot)
            w3_r = _rot4(w3, z_rot)
            base_a = (d1 - dmin1 + j1a) + nx * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
            dx_ab = j1b - j1a
            yoff = _rot4((Int32(0), nx, nx + nx, Int32(3) * nx), y_rot)
            zoff = _rot4((Int32(0), nxy, nxy + nxy, Int32(3) * nxy), z_rot)
            if T === Float32
                qs = qi * scale_q
                _spread_p4_tile_i32!(tile, base_a, dx_ab, qs * wx_a, qs * wx_b, w2_r, yoff, w3_r, zoff)
            else
                _spread_p4_tile!(tile, base_a, dx_ab, qi * wx_a, qi * wx_b, w2_r, yoff, w3_r, zoff)
            end
        end
        sync_threads()

        ox = _wrap_node(ref1 + dmin1, K1)
        oy = _wrap_node(ref2 + dmin2, K2)
        oz = _wrap_node(ref3 + dmin3, K3)
        k1k2 = K1 * K2
        inv_scale_q = T === Float32 ? (qmax * 5.9604645f-8) : 1.0f0
        z_tile = T === Float32 ? Int32(0) : zero(T)
        dx, dy, dz, sdx, sdy, sdz = _init_tile_cursor(tid0, Int32(SPREAD_P4_SMEM_THREADS), nx, nxy)
        idx0 = tid0
        if (ox + nx <= K1) & (oy + ny <= K2) & (oz + nz <= K3)
            gidx = ox + K1 * oy + k1k2 * oz + Int32(1) + dx + K1 * dy + k1k2 * dz
            gstep = sdx + K1 * sdy + k1k2 * sdz
            gx_wrap = K1 - nx; gy_wrap = k1k2 - K1 * ny
            while idx0 < nvox
                @inbounds raw = tile[idx0 + Int32(1)]
                if raw != z_tile
                    val = T === Float32 ? (Float32(raw) * inv_scale_q) : raw
                    Definitions.@red grid[gidx] += val
                end
                idx0 += Int32(SPREAD_P4_SMEM_THREADS)
                gidx += gstep
                dx += sdx
                if dx >= nx; dx -= nx; dy += Int32(1); gidx += gx_wrap; end
                dy += sdy
                if dy >= ny; dy -= ny; gidx += gy_wrap; end
            end
        else
            while idx0 < nvox
                @inbounds raw = tile[idx0 + Int32(1)]
                if raw != z_tile
                    gx = ox + dx; gx = ifelse(gx >= K1, gx - K1, gx)
                    gy = oy + dy; gy = ifelse(gy >= K2, gy - K2, gy)
                    gz = oz + dz; gz = ifelse(gz >= K3, gz - K3, gz)
                    val = T === Float32 ? (Float32(raw) * inv_scale_q) : raw
                    Definitions.@red grid[gx + K1 * gy + k1k2 * gz + Int32(1)] += val
                end
                idx0 += Int32(SPREAD_P4_SMEM_THREADS)
                dx, dy, dz = _step_tile_cursor(dx, dy, dz, sdx, sdy, sdz, nx, ny)
            end
        end
    else
        if active
            _spread_p4_glob!(grid, b1, b2, b3, K1, K2, K3, K1 * K2, j1a, j1b, qi * wx_a, qi * wx_b, w2, w3)
        end
    end
    return
end

function _launch_spread_supercluster!(grid, rx, ry, rz, q, perm, nsup, box,
                                      K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int)
    T = eltype(rx)
    if _stencil_order(stencil) == 4
        if T === Float32
            tier = _p4_single_tile_tier(length(rx), K1, K2, K3)
            if tier == 1
                k = @cuda launch=false _spread_p4_tpa1_supercluster_kernel!(
                    grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, Val(SPREAD_P4_SMALL_TILE_CAP_F32))
                _configure_mesh_smem!(k)
                k(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, Val(SPREAD_P4_SMALL_TILE_CAP_F32);
                  threads=SPREAD_P4_SINGLE_SMEM_THREADS, blocks=nsmax)
            elseif tier == 2
                k = @cuda launch=false _spread_p4_tpa1_supercluster_kernel!(
                    grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, Val(SPREAD_P4_TILE_CAP_F32))
                _configure_mesh_smem!(k)
                k(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, Val(SPREAD_P4_TILE_CAP_F32);
                  threads=SPREAD_P4_SINGLE_SMEM_THREADS, blocks=nsmax)
            else
                k = @cuda launch=false _spread_p4_tpa1_supercluster_kernel!(
                    grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, Val(SPREAD_P4_LARGE_TILE_CAP_F32))
                _configure_mesh_smem!(k)
                k(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, Val(SPREAD_P4_LARGE_TILE_CAP_F32);
                  threads=SPREAD_P4_SINGLE_SMEM_THREADS, blocks=nsmax)
            end
        else
            cap = _spread_tile_cap(T, Val(4))
            k = @cuda launch=false _spread_p4_tpa1_supercluster_kernel!(
                grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, cap)
            _configure_mesh_smem!(k)
            k(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, cap;
              threads=SPREAD_P4_SINGLE_SMEM_THREADS, blocks=nsmax)
        end
    else
        cap = _spread_tile_cap(T)
        k = @cuda launch=false _spread_supercluster_kernel!(
            grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, cap)
        _configure_mesh_smem!(k)
        k(grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, cap;
          threads=SPREAD_SMEM_THREADS, blocks=nsmax)
    end
    return nothing
end

@inline _zspread_smem!(tile, base::Int32, stride::Int32, q12, w3::NTuple{P}) where {P} =
    (ntuple(j -> (Definitions.@red tile[base + Int32(j - 1) * stride] += q12 * w3[j]; nothing), Val(P)); nothing)

function _spread_supercluster_kernel!(grid, rx, ry, rz, q,
                                      perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                      box, K1::Int32, K2::Int32, K3::Int32,
                                      stencil::S, ::Val{CAP}) where {S,CAP}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q)
    perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return

    T = eltype(rx)
    P = _stencil_order(stencil)
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    inv_Lx = one(T) / Lx; inv_Ly = one(T) / Ly; inv_Lz = one(T) / Lz

    tid0 = threadIdx().x - Int32(1)
    atom = tid0 >> Int32(2)
    sub = tid0 & Int32(3)
    warp_id = tid0 >> Int32(5)
    lane = tid0 & Int32(31)

    tile = CuStaticSharedArray(T, CAP)
    sref = CuStaticSharedArray(Int32, (3, 8))
    sbb = CuStaticSharedArray(Int32, (6, 8))

    slot = (S_id - Int32(1)) * Int32(64) + atom + Int32(1)
    @inbounds i = perm[slot]
    xi = zero(T); yi = zero(T); zi = zero(T); qi = zero(T)
    if i != Int32(0)
        @inbounds begin
            xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = q[i]
        end
    end
    active = (i != Int32(0)) & (qi != zero(T))

    u1 = active ? _grid_coordinate_inv(xi, inv_Lx, K1) : zero(T)
    u2 = active ? _grid_coordinate_inv(yi, inv_Ly, K2) : zero(T)
    u3 = active ? _grid_coordinate_inv(zi, inv_Lz, K3) : zero(T)
    b1 = active ? _wrap_node(_window_base(stencil, u1), K1) : Int32(0)
    b2 = active ? _wrap_node(_window_base(stencil, u2), K2) : Int32(0)
    b3 = active ? _wrap_node(_window_base(stencil, u3), K3) : Int32(0)

    # Pick a deterministic active reference atom across the 8 warps.
    mask = vote_ballot_sync(0xffffffff, active & (sub == Int32(0)))
    first_lane = Int32(trailing_zeros(mask))
    src = ifelse(mask != UInt32(0), first_lane + Int32(1), Int32(1))
    wb1 = shfl_sync(0xffffffff, b1, src)
    wb2 = shfl_sync(0xffffffff, b2, src)
    wb3 = shfl_sync(0xffffffff, b3, src)
    if lane == Int32(0)
        @inbounds begin
            sref[1, warp_id + Int32(1)] = ifelse(mask != UInt32(0), wb1, Int32(-1))
            sref[2, warp_id + Int32(1)] = wb2
            sref[3, warp_id + Int32(1)] = wb3
        end
    end
    sync_threads()

    ref1 = Int32(-1); ref2 = Int32(0); ref3 = Int32(0)
    @inbounds for w in Int32(1):Int32(8)
        r1 = sref[1, w]
        if (ref1 < Int32(0)) & (r1 >= Int32(0))
            ref1 = r1; ref2 = sref[2, w]; ref3 = sref[3, w]
        end
    end
    ref1 < Int32(0) && return

    # Compute periodic-aware tight bounding box relative to (ref1, ref2, ref3).
    d1 = active ? _mic_idx(b1, ref1, K1) : Int32(0)
    d2 = active ? _mic_idx(b2, ref2, K2) : Int32(0)
    d3 = active ? _mic_idx(b3, ref3, K3) : Int32(0)

    mn1 = d1; mx1 = d1; mn2 = d2; mx2 = d2; mn3 = d3; mx3 = d3
    for off in (Int32(16), Int32(8), Int32(4))
        mn1 = min(mn1, shfl_down_sync(0xffffffff, mn1, off))
        mx1 = max(mx1, shfl_down_sync(0xffffffff, mx1, off))
        mn2 = min(mn2, shfl_down_sync(0xffffffff, mn2, off))
        mx2 = max(mx2, shfl_down_sync(0xffffffff, mx2, off))
        mn3 = min(mn3, shfl_down_sync(0xffffffff, mn3, off))
        mx3 = max(mx3, shfl_down_sync(0xffffffff, mx3, off))
    end
    if lane == Int32(0)
        @inbounds begin
            sbb[1, warp_id + Int32(1)] = mn1; sbb[2, warp_id + Int32(1)] = mx1
            sbb[3, warp_id + Int32(1)] = mn2; sbb[4, warp_id + Int32(1)] = mx2
            sbb[5, warp_id + Int32(1)] = mn3; sbb[6, warp_id + Int32(1)] = mx3
        end
    end
    sync_threads()

    @inbounds begin
        dmin1 = sbb[1, 1]; dmax1 = sbb[2, 1]
        dmin2 = sbb[3, 1]; dmax2 = sbb[4, 1]
        dmin3 = sbb[5, 1]; dmax3 = sbb[6, 1]
        for w in Int32(2):Int32(8)
            dmin1 = min(dmin1, sbb[1, w]); dmax1 = max(dmax1, sbb[2, w])
            dmin2 = min(dmin2, sbb[3, w]); dmax2 = max(dmax2, sbb[4, w])
            dmin3 = min(dmin3, sbb[5, w]); dmax3 = max(dmax3, sbb[6, w])
        end
    end

    nx = (dmax1 - dmin1) + Int32(P)
    ny = (dmax2 - dmin2) + Int32(P)
    nz = (dmax3 - dmin3) + Int32(P)
    nvox64 = Int64(nx) * Int64(ny) * Int64(nz)
    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(CAP))

    # Zero only the active tile region before evaluating weights so SMEM stores hide behind FP math.
    if use_smem
        nvox = unsafe_trunc(Int32, nvox64)
        idx = tid0 + Int32(1)
        while idx <= nvox
            @inbounds tile[idx] = zero(T)
            idx += Int32(SPREAD_SMEM_THREADS)
        end
    end

    w1, w2, w3 = _spread_weights4(stencil, u1, u2, u3, sub)

    if use_smem
        sync_threads()
        nvox = unsafe_trunc(Int32, nvox64)
        nxy = nx * ny
        lx = d1 - dmin1
        ly = d2 - dmin2
        lz = d3 - dmin3
        for r in 0:cld(P * P, 4) - 1
            l = sub + Int32(4 * r)
            if active & (l < Int32(P * P))
                j1 = l % Int32(P)
                j2 = l ÷ Int32(P)
                q12 = qi * _tsel(w1, j1) * _tsel(w2, j2)
                base = (lx + j1) + nx * ((ly + j2) + ny * lz) + Int32(1)
                _zspread_smem!(tile, base, nxy, q12, w3)
            end
        end
        sync_threads()

        ox = _wrap_node(ref1 + dmin1, K1)
        oy = _wrap_node(ref2 + dmin2, K2)
        oz = _wrap_node(ref3 + dmin3, K3)
        k1k2 = K1 * K2
        dx, dy, dz, sdx, sdy, sdz = _init_tile_cursor(tid0, Int32(SPREAD_SMEM_THREADS), nx, nxy)
        idx0 = tid0
        if (ox + nx <= K1) & (oy + ny <= K2) & (oz + nz <= K3)
            gidx = ox + K1 * oy + k1k2 * oz + Int32(1) + dx + K1 * dy + k1k2 * dz
            gstep = sdx + K1 * sdy + k1k2 * sdz
            gx_wrap = K1 - nx; gy_wrap = k1k2 - K1 * ny
            while idx0 < nvox
                @inbounds val = tile[idx0 + Int32(1)]
                val != zero(T) && (Definitions.@red grid[gidx] += val)
                idx0 += Int32(SPREAD_SMEM_THREADS)
                gidx += gstep
                dx += sdx
                if dx >= nx; dx -= nx; dy += Int32(1); gidx += gx_wrap; end
                dy += sdy
                if dy >= ny; dy -= ny; gidx += gy_wrap; end
            end
        else
            while idx0 < nvox
                @inbounds val = tile[idx0 + Int32(1)]
                if val != zero(T)
                    gx = ox + dx; gx = ifelse(gx >= K1, gx - K1, gx)
                    gy = oy + dy; gy = ifelse(gy >= K2, gy - K2, gy)
                    gz = oz + dz; gz = ifelse(gz >= K3, gz - K3, gz)
                    Definitions.@red grid[gx + K1 * gy + k1k2 * gz + Int32(1)] += val
                end
                idx0 += Int32(SPREAD_SMEM_THREADS)
                dx, dy, dz = _step_tile_cursor(dx, dy, dz, sdx, sdy, sdz, nx, ny)
            end
        end
    else
        k1k2 = K1 * K2
        for r in 0:cld(P * P, 4) - 1
            l = sub + Int32(4 * r)
            if active & (l < Int32(P * P))
                j1 = l % Int32(P)
                j2 = l ÷ Int32(P)
                n1 = _wrap_node(b1 + j1, K1)
                n2 = _wrap_node(b2 + j2, K2)
                _zspread!(grid, n1 + K1 * n2 + Int32(1), k1k2, b3, K3, qi * _tsel(w1, j1) * _tsel(w2, j2), w3)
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
    P = _stencil_order(stencil)
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    inv_Lx = one(T) / Lx; inv_Ly = one(T) / Ly; inv_Lz = one(T) / Lz
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x - Int32(1)
    t = tid ÷ Int32(MESH_LANES) + Int32(1); lane = tid % Int32(MESH_LANES)
    active = t <= length(order)
    phi = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    @inbounds begin
        i = order[active ? t : Int32(1)]
        qi = active ? q[i] : zero(T)
        u1 = _grid_coordinate_inv(rx[i], inv_Lx, K1); u2 = _grid_coordinate_inv(ry[i], inv_Ly, K2); u3 = _grid_coordinate_inv(rz[i], inv_Lz, K3)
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

function _gather_ad_lines_kernel!(fx, fy, fz, Epot, rx, ry, rz, q, order, grid::CuDeviceVector{T},
                                  box::Union{NTuple{3,T},AbstractVector{T}}, K1::Int32, K2::Int32, K3::Int32,
                                  stencil::S, bg_v::Float64, ::Val{ENERGY}, ::Val{SET}) where {T,S,ENERGY,SET}
    t, lane, i, qi, phi, gx, gy, gz, Lx, Ly, Lz = _gather_ad_lines_sums(rx, ry, rz, q, order, grid, box, K1, K2, K3, stencil)
    gx = _sum16(gx); gy = _sum16(gy); gz = _sum16(gz)
    ENERGY && (phi = _sum16(phi))
    bg = (ENERGY && bg_v != 0.0) ? T(bg_v / (Float64(Lx) * Float64(Ly) * Float64(Lz))) : zero(T)
    # SET: the mesh force (and energy) replaces the slot, for every particle of `order`
    # (zero when uncharged); the pair scatter then adds to it
    @inbounds if SET && lane == Int32(0) && t <= length(order)
        fx[i] = -(qi * gx * (T(K1) / Lx))
        fy[i] = -(qi * gy * (T(K2) / Ly))
        fz[i] = -(qi * gz * (T(K3) / Lz))
        ENERGY && (Epot[i] = T(0.5) * qi * phi + bg * qi)
    elseif !SET && lane == Int32(0) && t <= length(order) && qi != zero(T)
        fx[i] -= qi * gx * (T(K1) / Lx)
        fy[i] -= qi * gy * (T(K2) / Ly)
        fz[i] -= qi * gz * (T(K3) / Lz)
        ENERGY && (Epot[i] += T(0.5) * qi * phi + bg * qi)
    end
    return
end

# =========================
#   Super-cluster shared-memory tile gather (CP3c)
# =========================
# 1 block of 64 threads (1 thread/atom, 2 warps) per super-cluster: cooperatively
# loads the tight periodic-aware 3D potential tile into shared memory once
# (coalesced x-fastest reads, zero SMEM atomics), hides load latency behind
# compile-time unrolled `window_stencil` evaluation, then runs a fully unrolled
# factored 1D→2D→3D contraction (stride-1 along x in SMEM, zero shuffles, zero
# dynamic tuple indexing). Wide super-clusters exceeding the SMEM tile cap (or
# wrapping a full box axis) fall back inline to factored global reads.
const GATHER_SMEM = Ref(true)
const GATHER_SMEM_THREADS = 64
const GATHER_P4_SMEM_THREADS = 128       # tpa2 (2 threads/atom, 4 warps/block; dual-mesh P=4)
const GATHER_P4_SMALL_TILE_CAP_F32 = 1280 # 5.0 KiB Float32 (max active blocks/SM on standard P=4 meshes)
const GATHER_TILE_CAP_F32 = 1536         # 6.0 KiB Float32 (medium-density P=4 & generic meshes)
const GATHER_P4_LARGE_TILE_CAP_F32 = 1792 # 7.0 KiB Float32 (dense P=4 meshes up to 12³ = 1728 voxels)
const GATHER_TILE_CAP_F64 = 1331         # 11³ = 10.4 KiB Float64
const GATHER_DUAL_TILE_CAP_F32 = 1331    # 2 × 11³ × 4 = 10.4 KiB Float32
const GATHER_P4_DUAL_TILE_CAP_F32 = 1728 # 12³ × 2 × 4 = 13.5 KiB Float32 (covers 80³ tiles)
const GATHER_DUAL_TILE_CAP_F64 = 1152    # 2 × 1152 × 8 = 18.0 KiB Float64

@inline _gather_tile_cap(::Type{Float32}) = Val(GATHER_TILE_CAP_F32)
@inline _gather_tile_cap(::Type{Float64}) = Val(GATHER_TILE_CAP_F64)
@inline _gather_tile_cap(::Type{T}, ::Val{P}) where {T,P} = _gather_tile_cap(T)
@inline _gather_dual_tile_cap(::Type{Float32}) = Val(GATHER_DUAL_TILE_CAP_F32)
@inline _gather_dual_tile_cap(::Type{Float64}) = Val(GATHER_DUAL_TILE_CAP_F64)
@inline _gather_dual_tile_cap(::Type{Float32}, ::Val{4}) = Val(GATHER_P4_DUAL_TILE_CAP_F32)
@inline _gather_dual_tile_cap(::Type{T}, ::Val{P}) where {T,P} = _gather_dual_tile_cap(T)

@inline _gather_offsets(stride::Int32, b::Int32, K::Int32, ::Val{P}) where {P} =
    ntuple(j -> stride * _wrap_node(b + Int32(j - 1), K), Val(P))

@generated function _xgather_smem(tile, base::Int32, w1::NTuple{P,T}, d1::NTuple{P,T}) where {P,T}
    ex = Expr(:block, Expr(:meta, :inline),
              :(c1 = @inbounds tile[base]),
              :(sx0 = w1[1] * c1), :(sxx = d1[1] * c1))
    for j in 2:P
        push!(ex.args,
              :(cj = @inbounds tile[base + Int32($(j - 1))]),
              :(sx0 = muladd(w1[$j], cj, sx0)),
              :(sxx = muladd(d1[$j], cj, sxx)))
    end
    push!(ex.args, :(return sx0, sxx))
    return ex
end

@generated function _xgather_glob(grid, yzbase::Int32, xoff::NTuple{P,Int32}, w1::NTuple{P,T}, d1::NTuple{P,T}) where {P,T}
    ex = Expr(:block, Expr(:meta, :inline),
              :(c1 = @inbounds grid[yzbase + xoff[1]]),
              :(sx0 = w1[1] * c1), :(sxx = d1[1] * c1))
    for j in 2:P
        push!(ex.args,
              :(cj = @inbounds grid[yzbase + xoff[$j]]),
              :(sx0 = muladd(w1[$j], cj, sx0)),
              :(sxx = muladd(d1[$j], cj, sxx)))
    end
    push!(ex.args, :(return sx0, sxx))
    return ex
end

@generated function _gather3d_smem(tile, base0::Int32, nx::Int32, nxy::Int32,
                                   w1::NTuple{P,T}, dw1::NTuple{P,T},
                                   w2::NTuple{P,T}, dw2::NTuple{P,T},
                                   w3::NTuple{P,T}, dw3::NTuple{P,T},
                                   ::Val{ENERGY}) where {P,T,ENERGY}
    ex = Expr(:block, Expr(:meta, :inline),
              :(phi = zero(T)), :(gx = zero(T)), :(gy = zero(T)), :(gz = zero(T)))
    for j3 in 1:P
        push!(ex.args, :(sy0 = zero(T)), :(syx = zero(T)), :(syy = zero(T)),
              :(bz = base0 + Int32($(j3 - 1)) * nxy))
        for j2 in 1:P
            push!(ex.args,
                  :((sx0, sxx) = _xgather_smem(tile, bz + Int32($(j2 - 1)) * nx, w1, dw1)),
                  :(sy0 = muladd(w2[$j2], sx0, sy0)),
                  :(syx = muladd(w2[$j2], sxx, syx)),
                  :(syy = muladd(dw2[$j2], sx0, syy)))
        end
        if ENERGY
            push!(ex.args, :(phi = muladd(w3[$j3], sy0, phi)))
        end
        push!(ex.args,
              :(gx = muladd(w3[$j3], syx, gx)),
              :(gy = muladd(w3[$j3], syy, gy)),
              :(gz = muladd(dw3[$j3], sy0, gz)))
    end
    push!(ex.args, :(return phi, gx, gy, gz))
    return ex
end

# Cold global fallback for SMEM gather: fully looped with on-the-fly periodic wrap
# so it never allocates P-tuple offset registers or inflates hot SMEM register count.
@inline function _gather3d_glob(grid, b1::Int32, b2::Int32, b3::Int32,
                                K1::Int32, K2::Int32, K3::Int32, k1k2::Int32,
                                w1::NTuple{P,T}, dw1::NTuple{P,T},
                                w2::NTuple{P,T}, dw2::NTuple{P,T},
                                w3::NTuple{P,T}, dw3::NTuple{P,T},
                                ::Val{ENERGY}) where {P,T,ENERGY}
    phi = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    for j3 in Int32(0):Int32(P - 1)
        sy0 = zero(T); syx = zero(T); syy = zero(T)
        zj = k1k2 * _wrap_node(b3 + j3, K3) + Int32(1)
        for j2 in Int32(0):Int32(P - 1)
            yz = zj + K1 * _wrap_node(b2 + j2, K2)
            sx0 = zero(T); sxx = zero(T)
            for j1 in Int32(0):Int32(P - 1)
                c = @inbounds grid[yz + _wrap_node(b1 + j1, K1)]
                sx0 = muladd(_tsel(w1, j1), c, sx0)
                sxx = muladd(_tsel(dw1, j1), c, sxx)
            end
            w2j = _tsel(w2, j2); dw2j = _tsel(dw2, j2)
            sy0 = muladd(w2j, sx0, sy0)
            syx = muladd(w2j, sxx, syx)
            syy = muladd(dw2j, sx0, syy)
        end
        w3j = _tsel(w3, j3); dw3j = _tsel(dw3, j3)
        ENERGY && (phi = muladd(w3j, sy0, phi))
        gx = muladd(w3j, syx, gx)
        gy = muladd(w3j, syy, gy)
        gz = muladd(dw3j, sy0, gz)
    end
    return phi, gx, gy, gz
end

@inline function _gather_ad_smem_sums(rx, ry, rz, q, perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                      grid, box, K1::Int32, K2::Int32, K3::Int32,
                                      stencil::S, ::Val{CAP}, ::Val{ENERGY}) where {S,CAP,ENERGY}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz); q = _const_ro(q)
    perm = _const_ro(perm); nsup = _const_ro(nsup); grid = _const_ro(grid); box = _const_ro(box)
    T = eltype(rx)
    @inbounds Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    inv_Lx = one(T) / Lx; inv_Ly = one(T) / Ly; inv_Lz = one(T) / Lz
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    if S_id > ns
        return Int32(0), zero(T), zero(T), zero(T), zero(T), zero(T), Lx, Ly, Lz, inv_Lx, inv_Ly, inv_Lz
    end

    P = _stencil_order(stencil)
    tid0 = threadIdx().x - Int32(1)       # 0..63
    warp_id = tid0 >> Int32(5)            # 0..1
    lane = tid0 & Int32(31)               # 0..31

    tile = CuStaticSharedArray(T, CAP)
    sref = CuStaticSharedArray(Int32, (3, 2))
    sbb = CuStaticSharedArray(Int32, (6, 2))

    slot = (S_id - Int32(1)) * Int32(64) + tid0 + Int32(1)
    @inbounds i = perm[slot]
    xi = zero(T); yi = zero(T); zi = zero(T); qi = zero(T)
    if i != Int32(0)
        @inbounds begin
            xi = rx[i]; yi = ry[i]; zi = rz[i]; qi = q[i]
        end
    end
    active = (i != Int32(0)) & (qi != zero(T))

    b1, t1 = active ? _grid_cell_p4(stencil, xi, inv_Lx, K1) : (Int32(0), zero(T))
    b2, t2 = active ? _grid_cell_p4(stencil, yi, inv_Ly, K2) : (Int32(0), zero(T))
    b3, t3 = active ? _grid_cell_p4(stencil, zi, inv_Lz, K3) : (Int32(0), zero(T))

    mask = vote_ballot_sync(0xffffffff, active)
    src = ifelse(mask != UInt32(0), Int32(trailing_zeros(mask)) + Int32(1), Int32(1))
    wb1 = shfl_sync(0xffffffff, b1, src)
    wb2 = shfl_sync(0xffffffff, b2, src)
    wb3 = shfl_sync(0xffffffff, b3, src)
    if lane == Int32(0)
        @inbounds begin
            sref[1, warp_id + Int32(1)] = ifelse(mask != UInt32(0), wb1, Int32(-1))
            sref[2, warp_id + Int32(1)] = wb2
            sref[3, warp_id + Int32(1)] = wb3
        end
    end
    sync_threads()

    @inbounds begin
        r10 = sref[1, 1]
        use0 = r10 >= Int32(0)
        ref1 = ifelse(use0, r10, sref[1, 2])
        ref2 = ifelse(use0, sref[2, 1], sref[2, 2])
        ref3 = ifelse(use0, sref[3, 1], sref[3, 2])
    end
    if ref1 < Int32(0)
        return i, zero(T), zero(T), zero(T), zero(T), zero(T), Lx, Ly, Lz, inv_Lx, inv_Ly, inv_Lz
    end

    d1 = active ? _mic_idx(b1, ref1, K1) : Int32(0)
    d2 = active ? _mic_idx(b2, ref2, K2) : Int32(0)
    d3 = active ? _mic_idx(b3, ref3, K3) : Int32(0)

    mn1 = d1; mx1 = d1; mn2 = d2; mx2 = d2; mn3 = d3; mx3 = d3
    for off in (Int32(16), Int32(8), Int32(4), Int32(2), Int32(1))
        mn1 = min(mn1, shfl_down_sync(0xffffffff, mn1, off))
        mx1 = max(mx1, shfl_down_sync(0xffffffff, mx1, off))
        mn2 = min(mn2, shfl_down_sync(0xffffffff, mn2, off))
        mx2 = max(mx2, shfl_down_sync(0xffffffff, mx2, off))
        mn3 = min(mn3, shfl_down_sync(0xffffffff, mn3, off))
        mx3 = max(mx3, shfl_down_sync(0xffffffff, mx3, off))
    end
    if lane == Int32(0)
        @inbounds begin
            sbb[1, warp_id + Int32(1)] = mn1; sbb[2, warp_id + Int32(1)] = mx1
            sbb[3, warp_id + Int32(1)] = mn2; sbb[4, warp_id + Int32(1)] = mx2
            sbb[5, warp_id + Int32(1)] = mn3; sbb[6, warp_id + Int32(1)] = mx3
        end
    end
    sync_threads()

    @inbounds begin
        dmin1 = min(sbb[1, 1], sbb[1, 2]); dmax1 = max(sbb[2, 1], sbb[2, 2])
        dmin2 = min(sbb[3, 1], sbb[3, 2]); dmax2 = max(sbb[4, 1], sbb[4, 2])
        dmin3 = min(sbb[5, 1], sbb[5, 2]); dmax3 = max(sbb[6, 1], sbb[6, 2])
    end

    nx = (dmax1 - dmin1) + Int32(P)
    ny = (dmax2 - dmin2) + Int32(P)
    nz = (dmax3 - dmin3) + Int32(P)
    nvox64 = Int64(nx) * Int64(ny) * Int64(nz)
    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(CAP))
    nxy = nx * ny
    k1k2 = K1 * K2

    # Issue global tile loads before window evaluation so load latency hides behind Horner math.
    if use_smem
        nvox = unsafe_trunc(Int32, nvox64)
        ox = _wrap_node(ref1 + dmin1, K1)
        oy = _wrap_node(ref2 + dmin2, K2)
        oz = _wrap_node(ref3 + dmin3, K3)
        tx, ty, tz, sdx, sdy, sdz = _init_tile_cursor(tid0, Int32(GATHER_SMEM_THREADS), nx, nxy)
        idx0 = tid0
        if (ox + nx <= K1) & (oy + ny <= K2) & (oz + nz <= K3)
            gidx = ox + K1 * oy + k1k2 * oz + Int32(1) + tx + K1 * ty + k1k2 * tz
            gstep = sdx + K1 * sdy + k1k2 * sdz
            gx_wrap = K1 - nx; gy_wrap = k1k2 - K1 * ny
            step = Int32(GATHER_SMEM_THREADS)
            while idx0 + Int32(3) * step < nvox
                g0 = gidx; gidx, tx, ty = _step_nowrap_gidx(gidx, tx, ty, gstep, sdx, sdy, nx, ny, gx_wrap, gy_wrap)
                g1 = gidx; gidx, tx, ty = _step_nowrap_gidx(gidx, tx, ty, gstep, sdx, sdy, nx, ny, gx_wrap, gy_wrap)
                g2 = gidx; gidx, tx, ty = _step_nowrap_gidx(gidx, tx, ty, gstep, sdx, sdy, nx, ny, gx_wrap, gy_wrap)
                g3 = gidx; gidx, tx, ty = _step_nowrap_gidx(gidx, tx, ty, gstep, sdx, sdy, nx, ny, gx_wrap, gy_wrap)
                @inbounds begin
                    v0 = grid[g0]; v1 = grid[g1]; v2 = grid[g2]; v3 = grid[g3]
                    tile[idx0 + Int32(1)] = v0
                    tile[idx0 + step + Int32(1)] = v1
                    tile[idx0 + Int32(2) * step + Int32(1)] = v2
                    tile[idx0 + Int32(3) * step + Int32(1)] = v3
                end
                idx0 += Int32(4) * step
            end
            while idx0 < nvox
                @inbounds tile[idx0 + Int32(1)] = grid[gidx]
                idx0 += step
                gidx, tx, ty = _step_nowrap_gidx(gidx, tx, ty, gstep, sdx, sdy, nx, ny, gx_wrap, gy_wrap)
            end
        else
            while idx0 < nvox
                ix = ox + tx; ix = ifelse(ix >= K1, ix - K1, ix)
                iy = oy + ty; iy = ifelse(iy >= K2, iy - K2, iy)
                iz = oz + tz; iz = ifelse(iz >= K3, iz - K3, iz)
                @inbounds tile[idx0 + Int32(1)] = grid[ix + K1 * iy + k1k2 * iz + Int32(1)]
                idx0 += Int32(GATHER_SMEM_THREADS)
                tx, ty, tz = _step_tile_cursor(tx, ty, tz, sdx, sdy, sdz, nx, ny)
            end
        end
    end

    w1, dw1 = _stencil_p4_tpa1(stencil, t1)
    w2, dw2 = _stencil_p4_tpa1(stencil, t2)
    w3, dw3 = _stencil_p4_tpa1(stencil, t3)

    phi = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    if use_smem
        sync_threads()
        if active
            base0 = (d1 - dmin1) + nx * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
            phi, gx, gy, gz = _gather3d_smem(tile, base0, nx, nxy, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
        end
    else
        if active
            phi, gx, gy, gz = _gather3d_glob(grid, b1, b2, b3, K1, K2, K3, k1k2, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
        end
    end
    return i, qi, phi, gx, gy, gz, Lx, Ly, Lz, inv_Lx, inv_Ly, inv_Lz
end

function _gather_ad_lines_smem_kernel!(fx, fy, fz, Epot, rx, ry, rz, q,
                                       perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                       grid, box, K1::Int32, K2::Int32, K3::Int32,
                                       stencil::S, bg_v::Float64, ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}) where {S,CAP,ENERGY,SET}
    T = eltype(rx)
    i, qi, phi, gx, gy, gz, Lx, Ly, Lz, inv_Lx, inv_Ly, inv_Lz = _gather_ad_smem_sums(
        rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3, stencil, Val(CAP), Val(ENERGY))
    bg = (ENERGY && bg_v != 0.0) ? T(bg_v / (Float64(Lx) * Float64(Ly) * Float64(Lz))) : zero(T)
    @inbounds if SET && i != Int32(0)
        fx[i] = -(qi * gx * (T(K1) * inv_Lx))
        fy[i] = -(qi * gy * (T(K2) * inv_Ly))
        fz[i] = -(qi * gz * (T(K3) * inv_Lz))
        ENERGY && (Epot[i] = T(0.5) * qi * phi + bg * qi)
    elseif !SET && i != Int32(0) && qi != zero(T)
        fx[i] -= qi * gx * (T(K1) * inv_Lx)
        fy[i] -= qi * gy * (T(K2) * inv_Ly)
        fz[i] -= qi * gz * (T(K3) * inv_Lz)
        ENERGY && (Epot[i] += T(0.5) * qi * phi + bg * qi)
    end
    return
end

function _launch_gather_supercluster!(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup,
                                      grid, box, K1::Int32, K2::Int32, K3::Int32,
                                      stencil, bg_v::Float64, nsmax::Int,
                                      ::Val{ENERGY}, ::Val{SET}) where {ENERGY,SET}
    T = eltype(rx)
    if _stencil_order(stencil) == 4 && T === Float32
        tier = _p4_single_tile_tier(length(rx), K1, K2, K3)
        if tier == 1
            k = @cuda launch=false _gather_ad_lines_smem_kernel!(
                fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
                stencil, bg_v, Val(GATHER_P4_SMALL_TILE_CAP_F32), Val(ENERGY), Val(SET))
            _configure_mesh_smem!(k)
            k(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
              stencil, bg_v, Val(GATHER_P4_SMALL_TILE_CAP_F32), Val(ENERGY), Val(SET);
              threads=GATHER_SMEM_THREADS, blocks=nsmax)
        elseif tier == 2
            k = @cuda launch=false _gather_ad_lines_smem_kernel!(
                fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
                stencil, bg_v, Val(GATHER_TILE_CAP_F32), Val(ENERGY), Val(SET))
            _configure_mesh_smem!(k)
            k(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
              stencil, bg_v, Val(GATHER_TILE_CAP_F32), Val(ENERGY), Val(SET);
              threads=GATHER_SMEM_THREADS, blocks=nsmax)
        else
            k = @cuda launch=false _gather_ad_lines_smem_kernel!(
                fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
                stencil, bg_v, Val(GATHER_P4_LARGE_TILE_CAP_F32), Val(ENERGY), Val(SET))
            _configure_mesh_smem!(k)
            k(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
              stencil, bg_v, Val(GATHER_P4_LARGE_TILE_CAP_F32), Val(ENERGY), Val(SET);
              threads=GATHER_SMEM_THREADS, blocks=nsmax)
        end
    else
        cap = _gather_tile_cap(T)
        k = @cuda launch=false _gather_ad_lines_smem_kernel!(
            fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
            stencil, bg_v, cap, Val(ENERGY), Val(SET))
        _configure_mesh_smem!(k)
        k(fx, fy, fz, Epot, rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3,
          stencil, bg_v, cap, Val(ENERGY), Val(SET);
          threads=GATHER_SMEM_THREADS, blocks=nsmax)
    end
    return nothing
end

# P = 4 tpa2 gather weights (2 threads/atom) from `_grid_cell_p4` local offset:
# each thread evaluates half the mirror pairs in lockstep, exchanges x/y via 8 shfl_xor_sync
# and exchanges only the single needed z-plane pair via 2 shfl_xor_sync (10 shuffles total).
@inline function _gather_weights2_cell(s::ProlatePolyStencil{4,T,D,2}, tau1::T, tau2::T, tau3::T, sub::Int32) where {T,D}
    is0 = (sub == Int32(0))
    xa, dxa, xb, dxb = _node_poly_pair2(s.c, tau1, is0)
    ya, dya, yb, dyb = _node_poly_pair2(s.c, tau2, is0)
    za, dza, zb, dzb = _node_poly_pair2(s.c, tau3, is0)

    xpa = shfl_xor_sync(0xffffffff, xa, Int32(1)); dxpa = shfl_xor_sync(0xffffffff, dxa, Int32(1))
    xpb = shfl_xor_sync(0xffffffff, xb, Int32(1)); dxpb = shfl_xor_sync(0xffffffff, dxb, Int32(1))
    ypa = shfl_xor_sync(0xffffffff, ya, Int32(1)); dypa = shfl_xor_sync(0xffffffff, dya, Int32(1))
    ypb = shfl_xor_sync(0xffffffff, yb, Int32(1)); dypb = shfl_xor_sync(0xffffffff, dyb, Int32(1))
    z_hi = shfl_xor_sync(0xffffffff, ifelse(is0, zb, za), Int32(1))
    dz_hi = shfl_xor_sync(0xffffffff, ifelse(is0, dzb, dza), Int32(1))

    w1 = (ifelse(is0, xa, xpa), ifelse(is0, xpa, xa), ifelse(is0, xpb, xb), ifelse(is0, xb, xpb))
    dw1 = (ifelse(is0, dxa, dxpa), ifelse(is0, dxpa, dxa), ifelse(is0, dxpb, dxb), ifelse(is0, dxb, dxpb))
    w2 = (ifelse(is0, ya, ypa), ifelse(is0, ypa, ya), ifelse(is0, ypb, yb), ifelse(is0, yb, ypb))
    dw2 = (ifelse(is0, dya, dypa), ifelse(is0, dypa, dya), ifelse(is0, dypb, dyb), ifelse(is0, dyb, dypb))
    w3_lo = ifelse(is0, za, zb)
    dw3_lo = ifelse(is0, dza, dzb)
    return w1, dw1, w2, dw2, w3_lo, z_hi, dw3_lo, dz_hi
end
@inline function _gather_weights2_cell(s, u1::T, u2::T, u3::T, sub::Int32) where {T}
    is0 = (sub == Int32(0))
    _, w1, dw1 = window_stencil(s, u1)
    _, w2, dw2 = window_stencil(s, u2)
    _, w3, dw3 = window_stencil(s, u3)
    return w1, dw1, w2, dw2,
           ifelse(is0, w3[1], w3[3]), ifelse(is0, w3[2], w3[4]),
           ifelse(is0, dw3[1], dw3[3]), ifelse(is0, dw3[2], dw3[4])
end

@inline function _gather_weights2(s::ProlatePolyStencil{4,T,D,2}, u1::T, u2::T, u3::T, sub::Int32) where {T,D}
    _, tau1 = _prolate_cell(Val(4), u1)
    _, tau2 = _prolate_cell(Val(4), u2)
    _, tau3 = _prolate_cell(Val(4), u3)
    return _gather_weights2_cell(s, tau1, tau2, tau3, sub)
end
@inline _gather_weights2(s, u1::T, u2::T, u3::T, sub::Int32) where {T} = _gather_weights2_cell(s, u1, u2, u3, sub)

@generated function _xygather_smem_p4(tile, bz::Int32, nx::Int32,
                                      w1::NTuple{4,T}, dw1::NTuple{4,T},
                                      w2::NTuple{4,T}, dw2::NTuple{4,T}) where {T}
    ex = Expr(:block, Expr(:meta, :inline), :(sy0 = zero(T)), :(syx = zero(T)), :(syy = zero(T)))
    for j2 in 1:4
        push!(ex.args,
              :((sx0, sxx) = _xgather_smem(tile, bz + Int32($(j2 - 1)) * nx, w1, dw1)),
              :(sy0 = muladd(w2[$j2], sx0, sy0)),
              :(syx = muladd(w2[$j2], sxx, syx)),
              :(syy = muladd(dw2[$j2], sx0, syy)))
    end
    push!(ex.args, :(return sy0, syx, syy))
    return ex
end
