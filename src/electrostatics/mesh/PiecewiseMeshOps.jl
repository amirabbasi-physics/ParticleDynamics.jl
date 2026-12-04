# ==============================================================================
#   Mesh-Kernel Adapters for `ProlatePiecewiseStencil` (B₂ * g Quintic Tables)
# ==============================================================================
# Kept in a dedicated file (included after GatherSmem.jl) so SpreadSmem.jl and
# DualGather.jl stay comfortably below the 700 LOC static hygiene gate while
# exposing all fast paths (P = 4/5 tpa1 Int32-SMEM, P = 4 dual tpa2, and 16-lane
# line kernels) to `ProlatePiecewiseStencil`.

@inline _stencil_order(::ProlatePiecewiseStencil{P}) where {P} = P
@inline _window_base(::ProlatePiecewiseStencil{P}, u::T) where {P,T} = first(_prolate_cell(Val(P), u))

# Single-node evaluation for 16-lane global line kernels (`LineKernels.jl`, `DualSpread.jl`, `DualGather.jl`).
@inline function _window_node(s::ProlatePiecewiseStencil{P,T,M}, u::T, j::Integer) where {P,T,M}
    k0, tau = _prolate_cell(Val(P), u)
    b, v, br, vr = _pw_sub_bin(tau, Val(M))
    j2 = Int32(2) * Int32(j)
    mh = Int32(M ÷ 2)
    left = (j2 < Int32(P - 1)) | ((j2 == Int32(P - 1)) & (b >= mh))
    k = ifelse(left,
               (Int32(P - 2) - j2) * mh + b + Int32(1),
               (j2 - Int32(P)) * mh + br + Int32(1))
    p, dp = _pw_eval_both(s.tab, k, ifelse(left, v, vr), Val(M))
    return k0, p, ifelse(left, dp, -dp)
end

@inline function _window_node_val(s::ProlatePiecewiseStencil{P,T,M}, u::T, j::Integer) where {P,T,M}
    k0, tau = _prolate_cell(Val(P), u)
    b, v, br, vr = _pw_sub_bin(tau, Val(M))
    j2 = Int32(2) * Int32(j)
    mh = Int32(M ÷ 2)
    left = (j2 < Int32(P - 1)) | ((j2 == Int32(P - 1)) & (b >= mh))
    k = ifelse(left,
               (Int32(P - 2) - j2) * mh + b + Int32(1),
               (j2 - Int32(P)) * mh + br + Int32(1))
    return k0, _pw_eval_val(s.tab, k, ifelse(left, v, vr))
end

# Fused single-floor cell + local offset for P = 4, 5, 6 and general tpa1/tpa2 SMEM fast paths.
@inline function _grid_cell_p4(::ProlatePiecewiseStencil{4,T,M}, x::T, inv_L::T, K::Int32) where {T,M}
    fr = x * inv_L
    fr -= floor(fr)
    u = fr * T(K)
    u = isfinite(u) ? (u >= T(K) ? u - T(K) : u) : zero(T)
    fl = floor(u)
    k0 = unsafe_trunc(Int32, fl) - Int32(1)
    b = k0 < Int32(0) ? k0 + K : k0
    return b, (u - fl) - T(0.5)
end

@inline function _grid_cell_p5(::ProlatePiecewiseStencil{5,T,M}, x::T, inv_L::T, K::Int32) where {T,M}
    fr = x * inv_L
    fr -= floor(fr)
    u = fr * T(K)
    u = isfinite(u) ? (u >= T(K) ? u - T(K) : u) : zero(T)
    fl = floor(u + T(0.5))
    k0 = unsafe_trunc(Int32, fl) - Int32(2)
    return _wrap_node(k0, K), u - fl
end

@inline function _grid_cell_p6(::ProlatePiecewiseStencil{6,T,M}, x::T, inv_L::T, K::Int32) where {T,M}
    fr = x * inv_L
    fr -= floor(fr)
    u = fr * T(K)
    u = isfinite(u) ? (u >= T(K) ? u - T(K) : u) : zero(T)
    fl = floor(u)
    k0 = unsafe_trunc(Int32, fl) - Int32(2)
    return _wrap_node(k0, K), (u - fl) - T(0.5)
end

@inline function _grid_cell_p6(::ProlatePolyStencil{6,T,D,3}, x::T, inv_L::T, K::Int32) where {T,D}
    fr = x * inv_L
    fr -= floor(fr)
    u = fr * T(K)
    u = isfinite(u) ? (u >= T(K) ? u - T(K) : u) : zero(T)
    fl = floor(u)
    k0 = unsafe_trunc(Int32, fl) - Int32(2)
    return _wrap_node(k0, K), (u - fl) - T(0.5)
end

@inline function _grid_cell_p6(s, x::T, inv_L::T, K::Int32) where {T}
    u = _grid_coordinate_inv(x, inv_L, K)
    return _wrap_node(_window_base(s, u), K), u
end

# Unified fused single-floor grid cell + local offset for any stencil order P.
@inline function _grid_cell_tpa1(s::ProlatePiecewiseStencil{P,T,M}, x::T, inv_L::T, K::Int32) where {P,T,M}
    fr = x * inv_L
    fr -= floor(fr)
    u = fr * T(K)
    u = isfinite(u) ? (u >= T(K) ? u - T(K) : u) : zero(T)
    if iseven(P)
        fl = floor(u)
        k0 = unsafe_trunc(Int32, fl) - Int32(P ÷ 2 - 1)
        return _wrap_node(k0, K), (u - fl) - T(0.5)
    else
        fl = floor(u + T(0.5))
        k0 = unsafe_trunc(Int32, fl) - Int32((P - 1) ÷ 2)
        return _wrap_node(k0, K), u - fl
    end
end

@inline function _grid_cell_tpa1(s::ProlatePolyStencil{P,T,D,H}, x::T, inv_L::T, K::Int32) where {P,T,D,H}
    fr = x * inv_L
    fr -= floor(fr)
    u = fr * T(K)
    u = isfinite(u) ? (u >= T(K) ? u - T(K) : u) : zero(T)
    if iseven(P)
        fl = floor(u)
        k0 = unsafe_trunc(Int32, fl) - Int32(P ÷ 2 - 1)
        return _wrap_node(k0, K), (u - fl) - T(0.5)
    else
        fl = floor(u + T(0.5))
        k0 = unsafe_trunc(Int32, fl) - Int32((P - 1) ÷ 2)
        return _wrap_node(k0, K), u - fl
    end
end

@inline function _grid_cell_tpa1(s, x::T, inv_L::T, K::Int32) where {T}
    u = _grid_coordinate_inv(x, inv_L, K)
    return _wrap_node(_window_base(s, u), K), u
end

@inline _weights_p4_tpa1(s::ProlatePiecewiseStencil{4,T,M}, tau::T) where {T,M} = _pw_weights_tau(s, tau)
@inline _weights_p5_tpa1(s::ProlatePiecewiseStencil{5,T,M}, tau::T) where {T,M} = _pw_weights_tau(s, tau)
@inline _weights_p6_tpa1(s::ProlatePiecewiseStencil{6,T,M}, tau::T) where {T,M} = _pw_weights_tau(s, tau)
@inline function _weights_p6_tpa1(s::ProlatePolyStencil{6,T,D,3}, tau::T) where {T,D}
    p0, p5 = _node_poly_val_pair(s.c, tau, Val(1))
    p1, p4 = _node_poly_val_pair(s.c, tau, Val(2))
    p2, p3 = _node_poly_val_pair(s.c, tau, Val(3))
    return (p0, p1, p2, p3, p4, p5)
end
@inline _weights_p6_tpa1(s, u::T) where {T} = window_weights(s, u)[2]

@inline _stencil_p4_tpa1(s::ProlatePiecewiseStencil{4,T,M}, tau::T) where {T,M} = _pw_stencil_tau(s, tau)

@generated function _weights_poly_tau(s::ProlatePolyStencil{P,T,D,H}, tau::T) where {P,T,D,H}
    ex = Expr(:block, Expr(:meta, :inline))
    ws = Vector{Symbol}(undef, P)
    np = P ÷ 2
    for j in 0:(np - 1)
        jm = P - 1 - j
        pa, pb = Symbol(:p, j), Symbol(:p, jm)
        push!(ex.args, :(($pa, $pb) = _node_poly_val_pair(s.c, tau, Val($(j + 1)))))
        ws[j + 1] = pa; ws[jm + 1] = pb
    end
    if isodd(P)
        pc = Symbol(:p, np)
        push!(ex.args, :($pc = _node_poly_val(s.c, tau, Val($(np + 1)))))
        ws[np + 1] = pc
    end
    push!(ex.args, :(return $(Expr(:tuple, ws...))))
    return ex
end

@generated function _stencil_poly_tau(s::ProlatePolyStencil{P,T,D,H}, tau::T) where {P,T,D,H}
    ex = Expr(:block, Expr(:meta, :inline))
    ws = Vector{Symbol}(undef, P)
    ds = Vector{Symbol}(undef, P)
    np = P ÷ 2
    for j in 0:(np - 1)
        jm = P - 1 - j
        pa, da, pb, db = Symbol(:p, j), Symbol(:d, j), Symbol(:p, jm), Symbol(:d, jm)
        push!(ex.args, :(($pa, $da, $pb, $db) = _node_poly_pair(s.c, tau, Val($(j + 1)))))
        ws[j + 1] = pa; ds[j + 1] = da
        ws[jm + 1] = pb; ds[jm + 1] = db
    end
    if isodd(P)
        pc, dc = Symbol(:p, np), Symbol(:d, np)
        push!(ex.args, :(($pc, $dc) = _node_poly(s.c, tau, Val($(np + 1)))))
        ws[np + 1] = pc; ds[np + 1] = dc
    end
    push!(ex.args, :(return $(Expr(:tuple, ws...)), $(Expr(:tuple, ds...))))
    return ex
end

@inline _weights_tpa1(s::ProlatePiecewiseStencil{P,T,M}, tau::T) where {P,T,M} = _pw_weights_tau(s, tau)
@inline _weights_tpa1(s::ProlatePolyStencil{P,T,D,H}, tau::T) where {P,T,D,H} = _weights_poly_tau(s, tau)
@inline _weights_tpa1(s, u::T) where {T} = window_weights(s, u)[2]

@inline _stencil_tpa1(s::ProlatePiecewiseStencil{P,T,M}, tau::T) where {P,T,M} = _pw_stencil_tau(s, tau)
@inline _stencil_tpa1(s::ProlatePolyStencil{P,T,D,H}, tau::T) where {P,T,D,H} = _stencil_poly_tau(s, tau)
@inline function _stencil_tpa1(s, u::T) where {T}
    _, w, dw = window_stencil(s, u)
    return w, dw
end

# Cyclic 6-tuple rotation by r in 0..5 (branchless 3-stage select, 0 B local spill).
@inline function _rot6(t::NTuple{6,T}, r::Int32) where {T}
    t = (r & Int32(1)) != Int32(0) ? (t[2], t[3], t[4], t[5], t[6], t[1]) : t
    t = (r & Int32(2)) != Int32(0) ? (t[3], t[4], t[5], t[6], t[1], t[2]) : t
    t = (r & Int32(4)) != Int32(0) ? (t[5], t[6], t[1], t[2], t[3], t[4]) : t
    return t
end

# Lockstep branchless P = 4 tpa2 (2 threads/atom) for DualSpread / DualGather:
# sub=0 evaluates outer mirror pair (0, 3) at bin offset M + {b, br};
# sub=1 evaluates inner mirror pair (1, 2) at bin offset 0 + {b, br}.
@inline function _pw_p4_pair_val(s::ProlatePiecewiseStencil{4,T,M}, tau::T, is0::Bool) where {T,M}
    b, v, br, vr = _pw_sub_bin(tau, Val(M))
    off = ifelse(is0, Int32(M + 1), Int32(1))
    return _pw_eval_val(s.tab, off + b, v), _pw_eval_val(s.tab, off + br, vr)
end

@inline function _pw_p4_pair_both(s::ProlatePiecewiseStencil{4,T,M}, tau::T, is0::Bool) where {T,M}
    b, v, br, vr = _pw_sub_bin(tau, Val(M))
    off = ifelse(is0, Int32(M + 1), Int32(1))
    wa, da = _pw_eval_both(s.tab, off + b, v, Val(M))
    wb, db = _pw_eval_both(s.tab, off + br, vr, Val(M))
    return wa, da, wb, -db
end

@inline function _spread_weights2_cell(s::ProlatePiecewiseStencil{4,T,M}, tau1::T, tau2::T, tau3::T, sub::Int32) where {T,M}
    is0 = (sub == Int32(0))
    wx_a, wx_b = _pw_p4_pair_val(s, tau1, is0)
    y_a, y_b = _pw_p4_pair_val(s, tau2, is0)
    z_a, z_b = _pw_p4_pair_val(s, tau3, is0)
    y_pa = shfl_xor_sync(0xffffffff, y_a, Int32(1))
    y_pb = shfl_xor_sync(0xffffffff, y_b, Int32(1))
    z_pa = shfl_xor_sync(0xffffffff, z_a, Int32(1))
    z_pb = shfl_xor_sync(0xffffffff, z_b, Int32(1))
    w2 = (ifelse(is0, y_a, y_pa), ifelse(is0, y_pa, y_a), ifelse(is0, y_pb, y_b), ifelse(is0, y_b, y_pb))
    w3 = (ifelse(is0, z_a, z_pa), ifelse(is0, z_pa, z_a), ifelse(is0, z_pb, z_b), ifelse(is0, z_b, z_pb))
    return wx_a, wx_b, w2, w3
end

@inline function _gather_weights2_cell(s::ProlatePiecewiseStencil{4,T,M}, tau1::T, tau2::T, tau3::T, sub::Int32) where {T,M}
    is0 = (sub == Int32(0))
    xa, dxa, xb, dxb = _pw_p4_pair_both(s, tau1, is0)
    ya, dya, yb, dyb = _pw_p4_pair_both(s, tau2, is0)
    za, dza, zb, dzb = _pw_p4_pair_both(s, tau3, is0)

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
