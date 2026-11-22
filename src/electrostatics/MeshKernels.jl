# =========================
#   Mesh kernels: spread, spectral solve, gathers
# =========================
# Grids are column-major `(K₁, K₂, K₃)` arrays addressed through a flat view:
# node (n₁, n₂, n₃) (0-based) lives at n₁ + K₁ (n₂ + K₂ n₃) + 1.

# Non-finite coordinates map to node 0, so spread/gather stay in bounds; the run
# is invalid and the neighbor/cluster list check reports it at the next boundary.
@inline function _grid_coordinate(x::T, L::T, K::Int32) where {T<:AbstractFloat}
    s = x / L
    s -= floor(s)
    u = s * T(K)
    isfinite(u) || return zero(T)
    return u >= T(K) ? u - T(K) : u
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
    L = Definitions.box_lengths(box, Val(3))[dim]   # tuple or device geometry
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
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))   # tuple or device geometry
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
    P = _stencil_order(stencil)
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x - Int32(1)
    t = tid ÷ Int32(MESH_LANES) + Int32(1); lane = tid % Int32(MESH_LANES)
    active = t <= length(order)
    @inbounds begin
        i = order[active ? t : Int32(1)]
        qi = active ? q[i] : zero(T)
        xi = rx[i]; yi = ry[i]; zi = rz[i]
        # packed (x, y, z, q) for the device engine's pair kernel (it follows the spread)
        (xq !== nothing && active && lane == Int32(0)) && (xq[i] = (VecElement(xi), VecElement(yi), VecElement(zi), VecElement(qi)))
        u1 = _grid_coordinate(xi, Lx, K1); u2 = _grid_coordinate(yi, Ly, K2); u3 = _grid_coordinate(zi, Lz, K3)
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
const SPREAD_P4_SMEM_THREADS = 128     # tpa2 (2 threads/atom, 4 warps/block)
const SPREAD_TILE_CAP_F32 = 2197       # 13³ (8.6 KiB Float32)
const SPREAD_TILE_CAP_F64 = 1331       # 11³ (10.4 KiB Float64)
const SPREAD_P4_TILE_CAP_F32 = 1536    # 6.0 KiB Float32 (100% hit on dense P=4 meshes, up to 16 blk/SM)
const SPREAD_P4_TILE_CAP_F64 = 1331    # 11³ (10.4 KiB Float64)
const SPREAD_DUAL_TILE_CAP_F32 = 1728  # 12³ × 2 (13.5 KiB Float32)
const SPREAD_DUAL_TILE_CAP_F64 = 1000  # 10³ × 2 (15.6 KiB Float64)
const SPREAD_P4_DUAL_TILE_CAP_F32 = 1728 # 12³ × 2 (13.5 KiB Float32, 7 blk/SM on SM86, covers 80³ tiles)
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
@inline _spread_tile_cap_int(::Type{Float32}, P::Integer) = P == 4 ? SPREAD_P4_TILE_CAP_F32 : SPREAD_TILE_CAP_F32
@inline _spread_tile_cap_int(::Type{Float64}, P::Integer) = P == 4 ? SPREAD_P4_TILE_CAP_F64 : SPREAD_TILE_CAP_F64
@inline _spread_dual_tile_cap_int(::Type{Float32}) = SPREAD_DUAL_TILE_CAP_F32
@inline _spread_dual_tile_cap_int(::Type{Float64}) = SPREAD_DUAL_TILE_CAP_F64
@inline _spread_dual_tile_cap_int(::Type{Float32}, P::Integer) = P == 4 ? SPREAD_P4_DUAL_TILE_CAP_F32 : SPREAD_DUAL_TILE_CAP_F32
@inline _spread_dual_tile_cap_int(::Type{Float64}, P::Integer) = P == 4 ? SPREAD_P4_DUAL_TILE_CAP_F64 : SPREAD_DUAL_TILE_CAP_F64
@inline _gather_tile_cap_int(::Type{Float32}) = GATHER_TILE_CAP_F32
@inline _gather_tile_cap_int(::Type{Float64}) = GATHER_TILE_CAP_F64
@inline _gather_tile_cap_int(::Type{T}, ::Integer) where {T} = _gather_tile_cap_int(T)
@inline _gather_dual_tile_cap_int(::Type{Float32}) = GATHER_DUAL_TILE_CAP_F32
@inline _gather_dual_tile_cap_int(::Type{Float64}) = GATHER_DUAL_TILE_CAP_F64
@inline _gather_dual_tile_cap_int(::Type{Float32}, P::Integer) = P == 4 ? GATHER_P4_DUAL_TILE_CAP_F32 : GATHER_DUAL_TILE_CAP_F32
@inline _gather_dual_tile_cap_int(::Type{Float64}, ::Integer) = GATHER_DUAL_TILE_CAP_F64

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

# P = 4 tpa2 weight evaluation (2 threads/atom): sub=0 evaluates outer mirror pair (0, 3),
# sub=1 evaluates inner mirror pair (1, 2) in lockstep with zero divergence, needing only
# 4 shfl_xor_sync calls to assemble w2, w3 and zero shuffles for x-weights.
@inline function _spread_weights2(s::ProlatePolyStencil{4,T,D,2}, u1::T, u2::T, u3::T, sub::Int32) where {T,D}
    _, tau1 = _prolate_cell(Val(4), u1)
    _, tau2 = _prolate_cell(Val(4), u2)
    _, tau3 = _prolate_cell(Val(4), u3)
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
@inline function _spread_weights2(s, u1::T, u2::T, u3::T, sub::Int32) where {T}
    is0 = (sub == Int32(0))
    _, w1 = window_weights(s, u1)
    _, w2 = window_weights(s, u2)
    _, w3 = window_weights(s, u3)
    return ifelse(is0, w1[1], w1[2]), ifelse(is0, w1[4], w1[3]), w2, w3
end

@generated function _spread_p4_tile!(tile, base_a::Int32, dx_ab::Int32, qa::T, qb::T,
                                     w2::NTuple{4,T}, yoff::NTuple{4,Int32},
                                     w3::NTuple{4,T}, zoff::NTuple{4,Int32}) where {T}
    ex = Expr(:block, Expr(:meta, :inline))
    for k3 in 1:4
        push!(ex.args, :(bz = base_a + zoff[$k3]), :(w3k = w3[$k3]))
        for k2 in 1:4
            push!(ex.args,
                  :(b23 = bz + yoff[$k2]),
                  :(w23 = w2[$k2] * w3k),
                  :(Definitions.@red tile[b23] += qa * w23),
                  :(Definitions.@red tile[b23 + dx_ab] += qb * w23))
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
        push!(ex.args, :(bz = base_a + zoff[$k3]), :(w3k = w3[$k3]))
        for k2 in 1:4
            push!(ex.args,
                  :(b23 = bz + yoff[$k2]),
                  :(w23 = w2[$k2] * w3k),
                  :(Definitions.@red tile[b23] += _f32_to_i32_rn(qa * w23)),
                  :(Definitions.@red tile[b23 + dx_ab] += _f32_to_i32_rn(qb * w23)))
        end
    end
    push!(ex.args, :(return nothing))
    return ex
end

@generated function _spread_p4_glob!(grid, base_a::Int32, base_b::Int32, qa::T, qb::T,
                                     w2::NTuple{4,T}, yoff::NTuple{4,Int32},
                                     w3::NTuple{4,T}, zoff::NTuple{4,Int32}) where {T}
    ex = Expr(:block, Expr(:meta, :inline))
    for k3 in 1:4
        push!(ex.args, :(zk = zoff[$k3]), :(w3k = w3[$k3]))
        for k2 in 1:4
            push!(ex.args,
                  :(yz = zk + yoff[$k2]),
                  :(w23 = w2[$k2] * w3k),
                  :(Definitions.@red grid[base_a + yz] += qa * w23),
                  :(Definitions.@red grid[base_b + yz] += qb * w23))
        end
    end
    push!(ex.args, :(return nothing))
    return ex
end

# Specialized P = 4 super-cluster SMEM spread (128 threads/block = 2 threads/atom, 16 atoms/warp).
# Each warp's 32 threads rotate across (sub in {0,1}, y_rot in 0..3, z_rot in 0..3) so every
# SMEM atomic instruction targets 32 distinct voxels with zero intra-warp serialization.
function _spread_p4_supercluster_kernel!(grid, rx, ry, rz, q,
                                         perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                         box, K1::Int32, K2::Int32, K3::Int32,
                                         stencil::S, ::Val{CAP}) where {S,CAP}
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return

    T = eltype(rx)
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))

    tid0 = threadIdx().x - Int32(1)
    atom = tid0 >> Int32(1)
    sub = tid0 & Int32(1)
    warp_id = tid0 >> Int32(5)
    lane = tid0 & Int32(31)
    atom_w = lane >> Int32(1)

    # For Float32, accumulate into a per-block scaled Int32 tile (scale = 2^24 / qmax):
    # preserves full 24-bit Float32 mantissa with provably zero overflow (64 * 2^24 = 2^30 < 2^31)
    # and uses single-instruction hardware SMEM ATOMS.ADD instead of Float32 CAS spin-loops.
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

    u1 = active ? _grid_coordinate(xi, Lx, K1) : zero(T)
    u2 = active ? _grid_coordinate(yi, Ly, K2) : zero(T)
    u3 = active ? _grid_coordinate(zi, Lz, K3) : zero(T)
    b1 = active ? _wrap_node(_window_base(stencil, u1), K1) : Int32(0)
    b2 = active ? _wrap_node(_window_base(stencil, u2), K2) : Int32(0)
    b3 = active ? _wrap_node(_window_base(stencil, u3), K3) : Int32(0)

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

    if use_smem
        nvox = unsafe_trunc(Int32, nvox64)
        idx = tid0 + Int32(1)
        z_tile = T === Float32 ? Int32(0) : zero(T)
        while idx <= nvox
            @inbounds tile[idx] = z_tile
            idx += Int32(SPREAD_P4_SMEM_THREADS)
        end
    end

    wx_a, wx_b, w2, w3 = _spread_weights2(stencil, u1, u2, u3, sub)
    y_rot = atom_w & Int32(3)
    z_rot = (atom_w >> Int32(2)) & Int32(3)
    w2_r = _rot4(w2, y_rot)
    w3_r = _rot4(w3, z_rot)
    j1a = sub
    j1b = Int32(3) - sub

    if use_smem
        sync_threads()
        nvox = unsafe_trunc(Int32, nvox64)
        nxy = nx * ny
        if active
            lx = d1 - dmin1
            ly = d2 - dmin2
            lz = d3 - dmin3
            base_a = (lx + j1a) + nx * (ly + ny * lz) + Int32(1)
            dx_ab = j1b - j1a
            yoff = _rot4((Int32(0), nx, nx + nx, Int32(3) * nx), y_rot)
            zoff = _rot4((Int32(0), nxy, nxy + nxy, Int32(3) * nxy), z_rot)
            if T === Float32
                scale_q = 16777216.0f0 / qmax
                qa_s = (qi * scale_q) * wx_a
                qb_s = (qi * scale_q) * wx_b
                _spread_p4_tile_i32!(tile, base_a, dx_ab, qa_s, qb_s, w2_r, yoff, w3_r, zoff)
            else
                _spread_p4_tile!(tile, base_a, dx_ab, qi * wx_a, qi * wx_b, w2_r, yoff, w3_r, zoff)
            end
        end
        sync_threads()

        ox = _wrap_node(ref1 + dmin1, K1)
        oy = _wrap_node(ref2 + dmin2, K2)
        oz = _wrap_node(ref3 + dmin3, K3)
        k1k2 = K1 * K2
        inv_nxy = 1.0f0 / Float32(nxy)
        inv_nx = 1.0f0 / Float32(nx)
        inv_scale_q = T === Float32 ? (qmax * 5.9604645f-8) : 1.0f0
        idx0 = tid0
        while idx0 < nvox
            @inbounds raw = tile[idx0 + Int32(1)]
            if raw != (T === Float32 ? Int32(0) : zero(T))
                dz, rem = _fast_divmod_small(idx0, nxy, inv_nxy)
                dy, dx = _fast_divmod_small(rem, nx, inv_nx)
                gx = ox + dx; gx = ifelse(gx >= K1, gx - K1, gx)
                gy = oy + dy; gy = ifelse(gy >= K2, gy - K2, gy)
                gz = oz + dz; gz = ifelse(gz >= K3, gz - K3, gz)
                gidx = gx + K1 * gy + k1k2 * gz + Int32(1)
                val = T === Float32 ? (Float32(raw) * inv_scale_q) : raw
                Definitions.@red grid[gidx] += val
            end
            idx0 += Int32(SPREAD_P4_SMEM_THREADS)
        end
    else
        if active
            k1k2 = K1 * K2
            base_a = _wrap_node(b1 + j1a, K1) + Int32(1)
            base_b = _wrap_node(b1 + j1b, K1) + Int32(1)
            yoff = _rot4(_gather_offsets(K1, b2, K2, Val(4)), y_rot)
            zoff = _rot4(_gather_offsets(k1k2, b3, K3, Val(4)), z_rot)
            _spread_p4_glob!(grid, base_a, base_b, qi * wx_a, qi * wx_b, w2_r, yoff, w3_r, zoff)
        end
    end
    return
end

function _launch_spread_supercluster!(grid, rx, ry, rz, q, perm, nsup, box,
                                      K1::Int32, K2::Int32, K3::Int32, stencil, nsmax::Int)
    T = eltype(rx)
    if _stencil_order(stencil) == 4
        @cuda threads=SPREAD_P4_SMEM_THREADS blocks=nsmax _spread_p4_supercluster_kernel!(
            grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, _spread_tile_cap(T, Val(4)))
    else
        @cuda threads=SPREAD_SMEM_THREADS blocks=nsmax _spread_supercluster_kernel!(
            grid, rx, ry, rz, q, perm, nsup, box, K1, K2, K3, stencil, _spread_tile_cap(T))
    end
    return nothing
end

@inline _zspread_smem!(tile, base::Int32, stride::Int32, q12, w3::NTuple{P}) where {P} =
    (ntuple(j -> (Definitions.@red tile[base + Int32(j - 1) * stride] += q12 * w3[j]; nothing), Val(P)); nothing)

function _spread_supercluster_kernel!(grid, rx, ry, rz, q,
                                      perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                      box, K1::Int32, K2::Int32, K3::Int32,
                                      stencil::S, ::Val{CAP}) where {S,CAP}
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    S_id > ns && return

    T = eltype(rx)
    P = _stencil_order(stencil)
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))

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

    u1 = active ? _grid_coordinate(xi, Lx, K1) : zero(T)
    u2 = active ? _grid_coordinate(yi, Ly, K2) : zero(T)
    u3 = active ? _grid_coordinate(zi, Lz, K3) : zero(T)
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
        inv_nxy = 1.0f0 / Float32(nxy)
        inv_nx = 1.0f0 / Float32(nx)
        idx0 = tid0
        while idx0 < nvox
            @inbounds val = tile[idx0 + Int32(1)]
            if val != zero(T)
                dz, rem = _fast_divmod_small(idx0, nxy, inv_nxy)
                dy, dx = _fast_divmod_small(rem, nx, inv_nx)
                gx = ox + dx; gx = ifelse(gx >= K1, gx - K1, gx)
                gy = oy + dy; gy = ifelse(gy >= K2, gy - K2, gy)
                gz = oz + dz; gz = ifelse(gz >= K3, gz - K3, gz)
                gidx = gx + K1 * gy + k1k2 * gz + Int32(1)
                Definitions.@red grid[gidx] += val
            end
            idx0 += Int32(SPREAD_SMEM_THREADS)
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
    P = _stencil_order(stencil)
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x - Int32(1)
    t = tid ÷ Int32(MESH_LANES) + Int32(1); lane = tid % Int32(MESH_LANES)
    active = t <= length(order)
    phi = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    @inbounds begin
        i = order[active ? t : Int32(1)]
        qi = active ? q[i] : zero(T)
        u1 = _grid_coordinate(rx[i], Lx, K1); u2 = _grid_coordinate(ry[i], Ly, K2); u3 = _grid_coordinate(rz[i], Lz, K3)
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
const GATHER_P4_SMEM_THREADS = 128     # tpa2 (2 threads/atom, 4 warps/block; 2 z-planes/thread)
const GATHER_TILE_CAP_F32 = 1536       # 6.0 KiB Float32 (16 blocks/SM on SM86)
const GATHER_TILE_CAP_F64 = 1331       # 11³ = 10.4 KiB Float64
const GATHER_DUAL_TILE_CAP_F32 = 1331  # 2 × 11³ × 4 = 10.4 KiB Float32
const GATHER_P4_DUAL_TILE_CAP_F32 = 1728 # 12³ × 2 × 4 = 13.5 KiB Float32 (7 blk/SM × 128 thr = 896 thr/SM)
const GATHER_DUAL_TILE_CAP_F64 = 1152  # 2 × 1152 × 8 = 18.0 KiB Float64

@inline _gather_tile_cap(::Type{Float32}) = Val(GATHER_TILE_CAP_F32)
@inline _gather_tile_cap(::Type{Float64}) = Val(GATHER_TILE_CAP_F64)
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

# Keep the cold global fallback looped over (j3, j2) so it never inflates SMEM gather register count.
@inline function _gather3d_glob(grid, xoff::NTuple{P,Int32}, yoff::NTuple{P,Int32}, zoff::NTuple{P,Int32},
                                w1::NTuple{P,T}, dw1::NTuple{P,T},
                                w2::NTuple{P,T}, dw2::NTuple{P,T},
                                w3::NTuple{P,T}, dw3::NTuple{P,T},
                                ::Val{ENERGY}) where {P,T,ENERGY}
    phi = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    for j3 in Int32(0):Int32(P - 1)
        sy0 = zero(T); syx = zero(T); syy = zero(T)
        zj = _tsel(zoff, j3) + Int32(1)
        for j2 in Int32(0):Int32(P - 1)
            sx0, sxx = _xgather_glob(grid, zj + _tsel(yoff, j2), xoff, w1, dw1)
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
    T = eltype(rx)
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    @inbounds ns = nsup[1]
    S_id = blockIdx().x
    if S_id > ns
        return Int32(0), zero(T), zero(T), zero(T), zero(T), zero(T), Lx, Ly, Lz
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

    u1 = active ? _grid_coordinate(xi, Lx, K1) : zero(T)
    u2 = active ? _grid_coordinate(yi, Ly, K2) : zero(T)
    u3 = active ? _grid_coordinate(zi, Lz, K3) : zero(T)
    b1 = active ? _wrap_node(_window_base(stencil, u1), K1) : Int32(0)
    b2 = active ? _wrap_node(_window_base(stencil, u2), K2) : Int32(0)
    b3 = active ? _wrap_node(_window_base(stencil, u3), K3) : Int32(0)

    mask = vote_ballot_sync(0xffffffff, active)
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

    @inbounds begin
        r10 = sref[1, 1]
        use0 = r10 >= Int32(0)
        ref1 = ifelse(use0, r10, sref[1, 2])
        ref2 = ifelse(use0, sref[2, 1], sref[2, 2])
        ref3 = ifelse(use0, sref[3, 1], sref[3, 2])
    end
    if ref1 < Int32(0)
        return i, zero(T), zero(T), zero(T), zero(T), zero(T), Lx, Ly, Lz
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
        inv_nxy = 1.0f0 / Float32(nxy)
        inv_nx = 1.0f0 / Float32(nx)
        idx0 = tid0
        while idx0 < nvox
            tz, rem = _fast_divmod_small(idx0, nxy, inv_nxy)
            ty, tx = _fast_divmod_small(rem, nx, inv_nx)
            ix = ox + tx; ix = ifelse(ix >= K1, ix - K1, ix)
            iy = oy + ty; iy = ifelse(iy >= K2, iy - K2, iy)
            iz = oz + tz; iz = ifelse(iz >= K3, iz - K3, iz)
            @inbounds tile[idx0 + Int32(1)] = grid[ix + K1 * iy + k1k2 * iz + Int32(1)]
            idx0 += Int32(GATHER_SMEM_THREADS)
        end
    end

    _, w1, dw1 = window_stencil(stencil, u1)
    _, w2, dw2 = window_stencil(stencil, u2)
    _, w3, dw3 = window_stencil(stencil, u3)

    phi = zero(T); gx = zero(T); gy = zero(T); gz = zero(T)
    if use_smem
        sync_threads()
        if active
            base0 = (d1 - dmin1) + nx * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
            phi, gx, gy, gz = _gather3d_smem(tile, base0, nx, nxy, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
        end
    else
        if active
            xoff = _gather_offsets(Int32(1), b1, K1, Val(P))
            yoff = _gather_offsets(K1, b2, K2, Val(P))
            zoff = _gather_offsets(k1k2, b3, K3, Val(P))
            phi, gx, gy, gz = _gather3d_glob(grid, xoff, yoff, zoff, w1, dw1, w2, dw2, w3, dw3, Val(ENERGY))
        end
    end
    return i, qi, phi, gx, gy, gz, Lx, Ly, Lz
end

function _gather_ad_lines_smem_kernel!(fx, fy, fz, Epot, rx, ry, rz, q,
                                       perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                       grid, box, K1::Int32, K2::Int32, K3::Int32,
                                       stencil::S, bg_v::Float64, ::Val{CAP}, ::Val{ENERGY}, ::Val{SET}) where {S,CAP,ENERGY,SET}
    T = eltype(rx)
    i, qi, phi, gx, gy, gz, Lx, Ly, Lz = _gather_ad_smem_sums(
        rx, ry, rz, q, perm, nsup, grid, box, K1, K2, K3, stencil, Val(CAP), Val(ENERGY))
    bg = (ENERGY && bg_v != 0.0) ? T(bg_v / (Float64(Lx) * Float64(Ly) * Float64(Lz))) : zero(T)
    @inbounds if SET && i != Int32(0)
        fx[i] = -(qi * gx * (T(K1) / Lx))
        fy[i] = -(qi * gy * (T(K2) / Ly))
        fz[i] = -(qi * gz * (T(K3) / Lz))
        ENERGY && (Epot[i] = T(0.5) * qi * phi + bg * qi)
    elseif !SET && i != Int32(0) && qi != zero(T)
        fx[i] -= qi * gx * (T(K1) / Lx)
        fy[i] -= qi * gy * (T(K2) / Ly)
        fz[i] -= qi * gz * (T(K3) / Lz)
        ENERGY && (Epot[i] += T(0.5) * qi * phi + bg * qi)
    end
    return
end

# P = 4 tpa2 gather weights (2 threads/atom): each thread evaluates half the mirror pairs
# in lockstep, exchanges x/y via shfl_xor_sync, and keeps only its own two z-planes
# (sub=0: j3 in {0, 1}; sub=1: j3 in {2, 3}).
@inline function _gather_weights2(s::ProlatePolyStencil{4,T,D,2}, u1::T, u2::T, u3::T, sub::Int32) where {T,D}
    _, tau1 = _prolate_cell(Val(4), u1)
    _, tau2 = _prolate_cell(Val(4), u2)
    _, tau3 = _prolate_cell(Val(4), u3)
    is0 = (sub == Int32(0))
    xa, dxa, xb, dxb = _node_poly_pair2(s.c, tau1, is0)
    ya, dya, yb, dyb = _node_poly_pair2(s.c, tau2, is0)
    za, dza, zb, dzb = _node_poly_pair2(s.c, tau3, is0)

    xpa = shfl_xor_sync(0xffffffff, xa, Int32(1)); dxpa = shfl_xor_sync(0xffffffff, dxa, Int32(1))
    xpb = shfl_xor_sync(0xffffffff, xb, Int32(1)); dxpb = shfl_xor_sync(0xffffffff, dxb, Int32(1))
    ypa = shfl_xor_sync(0xffffffff, ya, Int32(1)); dypa = shfl_xor_sync(0xffffffff, dya, Int32(1))
    ypb = shfl_xor_sync(0xffffffff, yb, Int32(1)); dypb = shfl_xor_sync(0xffffffff, dyb, Int32(1))
    zpa = shfl_xor_sync(0xffffffff, za, Int32(1)); dzpa = shfl_xor_sync(0xffffffff, dza, Int32(1))
    zpb = shfl_xor_sync(0xffffffff, zb, Int32(1)); dzpb = shfl_xor_sync(0xffffffff, dzb, Int32(1))

    w1 = (ifelse(is0, xa, xpa), ifelse(is0, xpa, xa), ifelse(is0, xpb, xb), ifelse(is0, xb, xpb))
    dw1 = (ifelse(is0, dxa, dxpa), ifelse(is0, dxpa, dxa), ifelse(is0, dxpb, dxb), ifelse(is0, dxb, dxpb))
    w2 = (ifelse(is0, ya, ypa), ifelse(is0, ypa, ya), ifelse(is0, ypb, yb), ifelse(is0, yb, ypb))
    dw2 = (ifelse(is0, dya, dypa), ifelse(is0, dypa, dya), ifelse(is0, dypb, dyb), ifelse(is0, dyb, dypb))
    w3_lo = ifelse(is0, za, zb)
    w3_hi = ifelse(is0, zpa, zpb)
    dw3_lo = ifelse(is0, dza, dzb)
    dw3_hi = ifelse(is0, dzpa, dzpb)
    return w1, dw1, w2, dw2, w3_lo, w3_hi, dw3_lo, dw3_hi
end
@inline function _gather_weights2(s, u1::T, u2::T, u3::T, sub::Int32) where {T}
    is0 = (sub == Int32(0))
    _, w1, dw1 = window_stencil(s, u1)
    _, w2, dw2 = window_stencil(s, u2)
    _, w3, dw3 = window_stencil(s, u3)
    return w1, dw1, w2, dw2,
           ifelse(is0, w3[1], w3[3]), ifelse(is0, w3[2], w3[4]),
           ifelse(is0, dw3[1], dw3[3]), ifelse(is0, dw3[2], dw3[4])
end
