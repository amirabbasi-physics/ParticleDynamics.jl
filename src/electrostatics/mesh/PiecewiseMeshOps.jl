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

# Fused single-floor cell + local offset for P = 4 and P = 5 tpa1/tpa2 SMEM fast paths.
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

@inline _weights_p4_tpa1(s::ProlatePiecewiseStencil{4,T,M}, tau::T) where {T,M} = _pw_weights_tau(s, tau)
@inline _weights_p5_tpa1(s::ProlatePiecewiseStencil{5,T,M}, tau::T) where {T,M} = _pw_weights_tau(s, tau)
@inline _stencil_p4_tpa1(s::ProlatePiecewiseStencil{4,T,M}, tau::T) where {T,M} = _pw_stencil_tau(s, tau)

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
