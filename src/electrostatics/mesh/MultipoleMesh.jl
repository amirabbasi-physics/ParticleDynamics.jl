# ==============================================================================
#   L = 0, 1, 2 Reciprocal Multipole Mesh Spreading, Separable Gather & EFT
# ==============================================================================
# Physics-agnostic Cartesian multipole reciprocal mesh primitives:
#   - Monopole q, dipole μ = (μx, μy, μz), symmetric Cartesian quadrupole
#     Θ = (Θxx, Θyy, Θzz, Θxy, Θxz, Θyz) with Θ_{αβ} = ½ Σ q r_α r_β.
#   - Spreading (`mesh_spread_multipole!`): dynamic SMEM (<= 4096), odd-stride
#     bank-conflict padding, cyclic (x, y) lane rotation, hoisted scale, @generated
#     j1 unrolling, on-the-fly j3 streaming, TPA2, posq/mu_slot, TriclinicBox3.
#   - Gathering (`mesh_gather_multipole!`): Lin (2015) separable 1D contraction
#     (4 -> 10 -> 20) with dynamic SMEM, cp.async.8B, TPA2, @generated j1 unroll,
#     on-the-fly j3 streaming (0 B spill even on L=2!), posq, and TriclinicBox3.
#   - Exact conservative energies, forces, and torques (`multipole_energy_forces_torques!`;
#     fused `mesh_gather_multipole_eft!` lives in `MultipoleEFT.jl`).
#
# Component ordering (column-major per-site matrices):
#   g1 (3×N):  (x, y, z)
#   g2 (6×N):  (xx, yy, zz, xy, xz, yz)
#   g3 (10×N): (xxx, yyy, zzz, xxy, xxz, xyy, yyz, xzz, yzz, xyz)

@inline _mp_stencil(stencil, u::T, ::Val{0}) where {T} = ((k0, w) = window_weights(stencil, u); (k0, w, w, w))
@inline _mp_stencil(stencil, u::T, ::Val{1}) where {T} = ((k0, w, dw) = window_stencil(stencil, u); (k0, w, dw, dw))
@inline _mp_stencil(stencil, u::T, ::Val{2}) where {T} = window_stencil_d2(stencil, u)

@inline _mp_gather_stencil(stencil, u::T, ::Val{0}) where {T} = ((k0, w, dw) = window_stencil(stencil, u); (k0, w, dw, dw, dw))
@inline _mp_gather_stencil(stencil, u::T, ::Val{1}) where {T} = ((k0, w, dw, d2w) = window_stencil_d2(stencil, u); (k0, w, dw, d2w, d2w))
@inline _mp_gather_stencil(stencil, u::T, ::Val{2}) where {T} = window_stencil_d3(stencil, u)

# On-the-fly single-node j3 stencil evaluators (saves up to 4*P = 24 live registers for L=2).
@inline function _pw_node_eval_spread(s::ProlatePiecewiseStencil{P,T,M}, u::T, j::Int32, ::Val{L}) where {P,T,M,L}
    _, tau = _prolate_cell(Val(P), u)
    b, v, br, vr = _pw_sub_bin(tau, Val(M))
    j2 = Int32(2) * j; mh = Int32(M ÷ 2)
    left = (j2 < Int32(P - 1)) | ((j2 == Int32(P - 1)) & (b >= mh))
    k = ifelse(left, (Int32(P - 2) - j2) * mh + b + Int32(1), (j2 - Int32(P)) * mh + br + Int32(1))
    vv = ifelse(left, v, vr)
    if L == 0
        return _pw_eval_val(s.tab, k, vv), zero(T), zero(T)
    elseif L == 1
        w, d1 = _pw_eval_both(s.tab, k, vv, Val(M))
        return w, ifelse(left, d1, -d1), zero(T)
    else
        w, d1, d2 = _pw_eval_val_d1_d2(s.tab, k, vv, Val(M))
        return w, ifelse(left, d1, -d1), d2
    end
end

@inline function _pw_node_eval_gather(s::ProlatePiecewiseStencil{P,T,M}, u::T, j::Int32, ::Val{L}) where {P,T,M,L}
    _, tau = _prolate_cell(Val(P), u)
    b, v, br, vr = _pw_sub_bin(tau, Val(M))
    j2 = Int32(2) * j; mh = Int32(M ÷ 2)
    left = (j2 < Int32(P - 1)) | ((j2 == Int32(P - 1)) & (b >= mh))
    k = ifelse(left, (Int32(P - 2) - j2) * mh + b + Int32(1), (j2 - Int32(P)) * mh + br + Int32(1))
    vv = ifelse(left, v, vr)
    if L == 0
        w, d1 = _pw_eval_both(s.tab, k, vv, Val(M))
        return w, ifelse(left, d1, -d1), zero(T), zero(T)
    elseif L == 1
        w, d1, d2 = _pw_eval_val_d1_d2(s.tab, k, vv, Val(M))
        return w, ifelse(left, d1, -d1), d2, zero(T)
    else
        w, d1, d2, d3 = _pw_eval_val_d1_d2_d3(s.tab, k, vv, Val(M))
        return w, ifelse(left, d1, -d1), d2, ifelse(left, d3, -d3)
    end
end

@inline function _mp_z_node_spread(stencil, u::T, j::Int32, ::Val{L}) where {T,L}
    _, w, dw, d2w = _mp_stencil(stencil, u, Val(L))
    return _tsel(w, j), (L >= 1 ? _tsel(dw, j) : zero(T)), (L >= 2 ? _tsel(d2w, j) : zero(T))
end
@inline _mp_z_node_spread(s::ProlatePiecewiseStencil, u::T, j::Int32, ::Val{L}) where {T,L} =
    _pw_node_eval_spread(s, u, j, Val(L))

@inline function _mp_z_node_gather(stencil, u::T, j::Int32, ::Val{L}) where {T,L}
    _, w, dw, d2w, d3w = _mp_gather_stencil(stencil, u, Val(L))
    return _tsel(w, j), _tsel(dw, j), (L >= 1 ? _tsel(d2w, j) : zero(T)), (L >= 2 ? _tsel(d3w, j) : zero(T))
end
@inline _mp_z_node_gather(s::ProlatePiecewiseStencil, u::T, j::Int32, ::Val{L}) where {T,L} =
    _pw_node_eval_gather(s, u, j, Val(L))

@inline _mp_set1!(A, i::Int32, v, ::Val{SET}) where {SET} = (@inbounds A[i] = SET ? v : (A[i] + v); nothing)
@inline _mp_set2!(A, r::Int, c::Int32, v, ::Val{SET}) where {SET} = (@inbounds A[r, c] = SET ? v : (A[r, c] + v); nothing)

# -------------------------
# Orthorhombic & TriclinicBox3 Multipole Metric Transforms (M = diag(K) H^{-T})
# -------------------------
@inline _mp_metric(box, K1::Int32, K2::Int32, K3::Int32, inv_Lx::T, inv_Ly::T, inv_Lz::T) where {T} =
    (T(K1) * inv_Lx, T(K2) * inv_Ly, T(K3) * inv_Lz)

@inline function _mp_metric(box::Union{Definitions.TriclinicBox3,_TriclinicGeomVec},
                            K1::Int32, K2::Int32, K3::Int32, inv_Lx::T, inv_Ly::T, inv_Lz::T) where {T}
    k1 = T(K1); k2 = T(K2); k3 = T(K3)
    if box isa Definitions.TriclinicBox3
        return (k1 * T(box.inv_ax), k1 * T(box.u21), k1 * T(box.u31),
                k2 * T(box.inv_by), k2 * T(box.u32), k3 * T(box.inv_cz))
    end
    @inbounds begin
        ia = T(box.g[7]); ib = T(box.g[8]); ic = T(box.g[9])
        u21 = T(box.g[10]); u31 = T(box.g[11]); u32 = T(box.g[12])
    end
    return (k1 * ia, k1 * u21, k1 * u31, k2 * ib, k2 * u32, k3 * ic)
end

@inline function _mp_scale_moments(qi::T, mx::T, my::T, mz::T,
                                   txx::T, tyy::T, tzz::T, txy::T, txz::T, tyz::T,
                                   met::NTuple{3,T}, ::Val{L}) where {T,L}
    sx, sy, sz = met
    mux = L >= 1 ? sx * mx : zero(T); muy = L >= 1 ? sy * my : zero(T); muz = L >= 1 ? sz * mz : zero(T)
    uxx = zero(T); uyy = zero(T); uzz = zero(T); uxy = zero(T); uxz = zero(T); uyz = zero(T)
    if L >= 2
        uxx = (sx * sx) * txx; uyy = (sy * sy) * tyy; uzz = (sz * sz) * tzz
        uxy = (sx * sy) * txy; uxz = (sx * sz) * txz; uyz = (sy * sz) * tyz
    end
    mag = abs(qi)
    L >= 1 && (mag += T(2) * (abs(mux) + abs(muy) + abs(muz)))
    L >= 2 && (mag += T(4) * (abs(uxx) + abs(uyy) + abs(uzz) + T(2) * (abs(uxy) + abs(uxz) + abs(uyz))))
    return qi, mux, muy, muz, uxx, uyy, uzz, uxy, uxz, uyz, mag
end

@inline function _mp_scale_moments(qi::T, mx::T, my::T, mz::T,
                                   txx::T, tyy::T, tzz::T, txy::T, txz::T, tyz::T,
                                   met::NTuple{6,T}, ::Val{L}) where {T,L}
    m11, m12, m13, m22, m23, m33 = met
    mux = zero(T); muy = zero(T); muz = zero(T)
    uxx = zero(T); uyy = zero(T); uzz = zero(T); uxy = zero(T); uxz = zero(T); uyz = zero(T)
    if L >= 1
        mux = muladd(m11, mx, muladd(m12, my, m13 * mz))
        muy = muladd(m22, my, m23 * mz)
        muz = m33 * mz
    end
    if L >= 2
        q11 = muladd(m11, txx, muladd(m12, txy, m13 * txz))
        q12 = muladd(m11, txy, muladd(m12, tyy, m13 * tyz))
        q13 = muladd(m11, txz, muladd(m12, tyz, m13 * tzz))
        q22 = muladd(m22, tyy, m23 * tyz)
        q23 = muladd(m22, tyz, m23 * tzz)
        q33 = m33 * tzz
        uxx = muladd(q11, m11, muladd(q12, m12, q13 * m13))
        uxy = muladd(q12, m22, q13 * m23)
        uxz = q13 * m33
        uyy = muladd(q22, m22, q23 * m23)
        uyz = q23 * m33
        uzz = q33 * m33
    end
    mag = abs(qi)
    L >= 1 && (mag += T(2) * (abs(mux) + abs(muy) + abs(muz)))
    L >= 2 && (mag += T(4) * (abs(uxx) + abs(uyy) + abs(uzz) + T(2) * (abs(uxy) + abs(uxz) + abs(uyz))))
    return qi, mux, muy, muz, uxx, uyy, uzz, uxy, uxz, uyz, mag
end

@inline function _load_raw_multipole(q, mu, theta, i::Int32, ::Type{T}, ::Val{L}) where {T,L}
    qi = q === nothing ? zero(T) : (@inbounds T(q[i]))
    mx = zero(T); my = zero(T); mz = zero(T)
    txx = zero(T); tyy = zero(T); tzz = zero(T); txy = zero(T); txz = zero(T); tyz = zero(T)
    if L >= 1 && mu !== nothing
        @inbounds (mx = T(mu[1, i]); my = T(mu[2, i]); mz = T(mu[3, i]))
    end
    if L >= 2 && theta !== nothing
        @inbounds (txx = T(theta[1, i]); tyy = T(theta[2, i]); tzz = T(theta[3, i]);
                   txy = T(theta[4, i]); txz = T(theta[5, i]); tyz = T(theta[6, i]))
    end
    return qi, mx, my, mz, txx, tyy, tzz, txy, txz, tyz
end

@inline function _load_scaled_multipole(q, mu, theta, i::Int32, met, ::Type{T}, ::Val{L}) where {T,L}
    qi, mx, my, mz, txx, tyy, tzz, txy, txz, tyz = _load_raw_multipole(q, mu, theta, i, T, Val(L))
    return _mp_scale_moments(qi, mx, my, mz, txx, tyy, tzz, txy, txz, tyz, met, Val(L))
end

@inline function _mp_gather_to_cart(g1c::NTuple{3,T}, g2c::NTuple{6,T}, g3c::NTuple{10,T},
                                    met::NTuple{3,T}, ::Val{L}) where {T,L}
    sx, sy, sz = met
    g1 = (sx * g1c[1], sy * g1c[2], sz * g1c[3])
    g2 = if L >= 1
        sx2 = sx * sx; sy2 = sy * sy; sz2 = sz * sz
        (sx2 * g2c[1], sy2 * g2c[2], sz2 * g2c[3], (sx * sy) * g2c[4], (sx * sz) * g2c[5], (sy * sz) * g2c[6])
    else
        g2c
    end
    g3 = if L >= 2
        sx2 = sx * sx; sy2 = sy * sy; sz2 = sz * sz; sxy = sx * sy
        ((sx2 * sx) * g3c[1], (sy2 * sy) * g3c[2], (sz2 * sz) * g3c[3],
         (sx2 * sy) * g3c[4], (sx2 * sz) * g3c[5], (sx * sy2) * g3c[6],
         (sy2 * sz) * g3c[7], (sx * sz2) * g3c[8], (sy * sz2) * g3c[9], (sxy * sz) * g3c[10])
    else
        g3c
    end
    return g1, g2, g3
end

@inline function _mp_gather_to_cart(g1c::NTuple{3,T}, g2c::NTuple{6,T}, g3c::NTuple{10,T},
                                    met::NTuple{6,T}, ::Val{L}) where {T,L}
    m11, m12, m13, m22, m23, m33 = met
    g1 = (m11 * g1c[1],
          muladd(m12, g1c[1], m22 * g1c[2]),
          muladd(m13, g1c[1], muladd(m23, g1c[2], m33 * g1c[3])))
    g2 = if L >= 1
        u11, u22, u33, u12, u13, u23 = g2c
        p11 = m11 * u11; p12 = m11 * u12; p13 = m11 * u13
        p21 = muladd(m12, u11, m22 * u12); p22 = muladd(m12, u12, m22 * u22); p23 = muladd(m12, u13, m22 * u23)
        p31 = muladd(m13, u11, muladd(m23, u12, m33 * u13))
        p32 = muladd(m13, u12, muladd(m23, u22, m33 * u23))
        p33 = muladd(m13, u13, muladd(m23, u23, m33 * u33))
        (p11 * m11,
         muladd(p21, m12, p22 * m22),
         muladd(p31, m13, muladd(p32, m23, p33 * m33)),
         muladd(p11, m12, p12 * m22),
         muladd(p11, m13, muladd(p12, m23, p13 * m33)),
         muladd(p21, m13, muladd(p22, m23, p23 * m33)))
    else
        g2c
    end
    g3 = if L >= 2
        c300, c030, c003, c210, c201, c120, c021, c102, c012, c111 = g3c
        # Step 1: A(a, jk) = Σ_i M[i, a] * G3_u(i, jk)
        a1_11 = m11 * c300; a2_11 = muladd(m12, c300, m22 * c210); a3_11 = muladd(m13, c300, muladd(m23, c210, m33 * c201))
        a1_22 = m11 * c120; a2_22 = muladd(m12, c120, m22 * c030); a3_22 = muladd(m13, c120, muladd(m23, c030, m33 * c021))
        a1_33 = m11 * c102; a2_33 = muladd(m12, c102, m22 * c012); a3_33 = muladd(m13, c102, muladd(m23, c012, m33 * c003))
        a1_12 = m11 * c210; a2_12 = muladd(m12, c210, m22 * c120); a3_12 = muladd(m13, c210, muladd(m23, c120, m33 * c111))
        a1_13 = m11 * c201; a2_13 = muladd(m12, c201, m22 * c111); a3_13 = muladd(m13, c201, muladd(m23, c111, m33 * c102))
        a1_23 = m11 * c111; a2_23 = muladd(m12, c111, m22 * c021); a3_23 = muladd(m13, c111, muladd(m23, c021, m33 * c012))
        # Step 2: B(ab, k) = Σ_j M[j, b] * A(a, j, k)
        b11_1 = m11 * a1_11; b11_2 = m11 * a1_12; b11_3 = m11 * a1_13
        b12_1 = muladd(m12, a1_11, m22 * a1_12); b12_2 = muladd(m12, a1_12, m22 * a1_22); b12_3 = muladd(m12, a1_13, m22 * a1_23)
        b13_1 = muladd(m13, a1_11, muladd(m23, a1_12, m33 * a1_13))
        b13_2 = muladd(m13, a1_12, muladd(m23, a1_22, m33 * a1_23))
        b13_3 = muladd(m13, a1_13, muladd(m23, a1_23, m33 * a1_33))
        b22_1 = muladd(m12, a2_11, m22 * a2_12); b22_2 = muladd(m12, a2_12, m22 * a2_22); b22_3 = muladd(m12, a2_13, m22 * a2_23)
        b23_1 = muladd(m13, a2_11, muladd(m23, a2_12, m33 * a2_13))
        b23_2 = muladd(m13, a2_12, muladd(m23, a2_22, m33 * a2_23))
        b23_3 = muladd(m13, a2_13, muladd(m23, a2_23, m33 * a2_33))
        b33_1 = muladd(m13, a3_11, muladd(m23, a3_12, m33 * a3_13))
        b33_2 = muladd(m13, a3_12, muladd(m23, a3_22, m33 * a3_23))
        b33_3 = muladd(m13, a3_13, muladd(m23, a3_23, m33 * a3_33))
        # Step 3: C(abc) = Σ_k M[k, c] * B(ab, k)
        (m11 * b11_1,
         muladd(m12, b22_1, m22 * b22_2),
         muladd(m13, b33_1, muladd(m23, b33_2, m33 * b33_3)),
         muladd(m12, b11_1, m22 * b11_2),
         muladd(m13, b11_1, muladd(m23, b11_2, m33 * b11_3)),
         muladd(m12, b12_1, m22 * b12_2),
         muladd(m13, b22_1, muladd(m23, b22_2, m33 * b22_3)),
         muladd(m13, b13_1, muladd(m23, b13_2, m33 * b13_3)),
         muladd(m13, b23_1, muladd(m23, b23_2, m33 * b23_3)),
         muladd(m13, b12_1, muladd(m23, b12_2, m33 * b12_3)))
    else
        g3c
    end
    return g1, g2, g3
end

# -------------------------
# @generated Unrolled j1 Lines + Cyclic (x, y) Lane Rotation + Streamed j3 Core
# -------------------------
@inline _rot_mp_t(::Val{4}, t::NTuple{4}, r::Int32) = _rot4(t, r)
@inline _rot_mp_t(::Val{5}, t::NTuple{5}, r::Int32) = _rot5(t, r)
@inline _rot_mp_t(::Val{6}, t::NTuple{6}, r::Int32) = _rot6(t, r)
@inline _rot_mp_t(::Val{P}, t::NTuple{P}, ::Int32) where {P} = t

@inline function _rot_mp_xy_idx(::Val{P}, lane::Int32) where {P}
    if P == 4
        return lane & Int32(3), (lane >> Int32(2)) & Int32(3)
    elseif P == 5
        q5 = (lane * Int32(13)) >> Int32(6)
        return lane - Int32(5) * q5, ifelse(q5 >= Int32(5), q5 - Int32(5), q5)
    elseif P == 6
        q6 = (lane * Int32(11)) >> Int32(6)
        return lane - Int32(6) * q6, q6
    end
    return Int32(0), Int32(0)
end

@generated function _spread_mp_x_line!(dst, by::Int32, C0::T, C1::T, C2::T,
                                       w1::NTuple{P,T}, dw1::NTuple{P,T}, d2w1::NTuple{P,T},
                                       xoff::NTuple{P,Int32}, ::Val{L}, ::Val{MODE}) where {P,T,L,MODE}
    ex = Expr(:block, Expr(:meta, :inline))
    for j in 1:P
        vexpr = :(C0 * w1[$j])
        L >= 1 && (vexpr = :(muladd(C1, dw1[$j], $vexpr)))
        L >= 2 && (vexpr = :(muladd(C2, d2w1[$j], $vexpr)))
        if MODE === :smem_i32
            push!(ex.args, :(Definitions.@red dst[by + xoff[$j]] += _f32_to_i32_rn(Float32($vexpr))))
        elseif MODE === :smem_fp || MODE === :glob_atomic
            push!(ex.args, :(Definitions.@red dst[by + xoff[$j]] += $vexpr))
        else
            push!(ex.args, :(@inbounds dst[by + xoff[$j]] += $vexpr))
        end
    end
    push!(ex.args, :(return nothing))
    return ex
end

# Unified separable z -> y -> x multipole spread (scale ALREADY hoisted onto moments;
# j3 streamed on-the-fly over k3_lo:k3_hi; @generated j1 unroll + cyclic (x, y) rotation).
@inline function _spread_mp_core!(dst, base0::Int32, nx_s::Int32, nxy_s::Int32,
                                  b1::Int32, b2::Int32, b3::Int32,
                                  K1::Int32, K2::Int32, K3::Int32, k1k2::Int32,
                                  qi::T, mux::T, muy::T, muz::T,
                                  txx::T, tyy::T, tzz::T, txy::T, txz::T, tyz::T,
                                  w1::NTuple{P,T}, dw1::NTuple{P,T}, d2w1::NTuple{P,T},
                                  w2::NTuple{P,T}, dw2::NTuple{P,T}, d2w2::NTuple{P,T},
                                  stencil, u3::T, lane::Int32, k3_lo::Int32, k3_hi::Int32,
                                  ::Val{L}, ::Val{MODE}) where {P,T,L,MODE}
    use_smem = (MODE === :smem_i32) || (MODE === :smem_fp)
    txy2 = txy + txy; txz2 = txz + txz; tyz2 = tyz + tyz
    if use_smem
        xr, yr = _rot_mp_xy_idx(Val(P), lane)
        w1_u = _rot_mp_t(Val(P), w1, xr)
        dw1_u = L >= 1 ? _rot_mp_t(Val(P), dw1, xr) : w1_u
        d2w1_u = L >= 2 ? _rot_mp_t(Val(P), d2w1, xr) : w1_u
        xoff = _rot_mp_t(Val(P), ntuple(j -> Int32(j - 1), Val(P)), xr)
        w2_u = _rot_mp_t(Val(P), w2, yr)
        dw2_u = L >= 1 ? _rot_mp_t(Val(P), dw2, yr) : w2_u
        d2w2_u = L >= 2 ? _rot_mp_t(Val(P), d2w2, yr) : w2_u
        yoff = _rot_mp_t(Val(P), ntuple(j -> Int32(j - 1) * nx_s, Val(P)), yr)
    else
        w1_u = w1; dw1_u = dw1; d2w1_u = d2w1
        xoff = ntuple(j -> _wrap_node(b1 + Int32(j - 1), K1), Val(P))
        w2_u = w2; dw2_u = dw2; d2w2_u = d2w2
        yoff = ntuple(j -> Int32(0), Val(P))
    end
    bz = base0 + k3_lo * nxy_s
    j3 = k3_lo
    while j3 <= k3_hi
        zk = use_smem ? Int32(0) : (k1k2 * _wrap_node(b3 + j3, K3) + Int32(1))
        w3j, dw3j, d2w3j = _mp_z_node_spread(stencil, u3, j3, Val(L))
        A0 = qi * w3j; Ax = zero(T); Ay = zero(T); Axx = zero(T); Axy = zero(T); Ayy = zero(T)
        if L >= 1
            A0 = muladd(muz, dw3j, A0); Ax = mux * w3j; Ay = muy * w3j
        end
        if L >= 2
            A0 = muladd(tzz, d2w3j, A0); Ax = muladd(txz2, dw3j, Ax); Ay = muladd(tyz2, dw3j, Ay)
            Axx = txx * w3j; Axy = txy2 * w3j; Ayy = tyy * w3j
        end
        for j2 in Int32(0):Int32(P - 1)
            by = use_smem ? (bz + _tsel(yoff, j2)) : (zk + K1 * _wrap_node(b2 + j2, K2))
            w2j = _tsel(w2_u, j2)
            C0 = A0 * w2j; C1 = zero(T); C2 = zero(T)
            if L >= 1
                dw2j = _tsel(dw2_u, j2)
                C0 = muladd(Ay, dw2j, C0); C1 = Ax * w2j
            end
            if L >= 2
                dw2j = _tsel(dw2_u, j2); d2w2j = _tsel(d2w2_u, j2)
                C0 = muladd(Ayy, d2w2j, C0); C1 = muladd(Axy, dw2j, C1); C2 = Axx * w2j
            end
            _spread_mp_x_line!(dst, by, C0, C1, C2, w1_u, dw1_u, d2w1_u, xoff, Val(L), Val(MODE))
        end
        bz += nxy_s; j3 += Int32(1)
    end
    return nothing
end

# -------------------------
# Shared SMEM Spread Body (TPA1 = 64 thr, TPA2 = 128 thr)
# -------------------------
@inline function _spread_mp_smem_body!(grid, xi::Tr, yi::Tr, zi::Tr,
                                       qi::T, mux::T, muy::T, muz::T,
                                       txx::T, tyy::T, tzz::T, txy::T, txz::T, tyz::T,
                                       mag::T, active::Bool, box,
                                       inv_Lx_r::Tr, inv_Ly_r::Tr, inv_Lz_r::Tr,
                                       inv_Lx::T, inv_Ly::T, inv_Lz::T,
                                       K1::Int32, K2::Int32, K3::Int32, stencil::S,
                                       S_id::Int32, tid0::Int32, sub::Int32, warp_id::Int32, lane::Int32,
                                       bc, ::Val{L}, cap, ::Val{TPA}) where {Tr,T,S,L,TPA}
    P = _stencil_order(stencil)
    NWARPS = TPA == 2 ? 4 : 2
    THREADS = TPA == 2 ? SPREAD_TPA2_THREADS : SPREAD_P4_SINGLE_SMEM_THREADS
    tile = _mesh_smem_tile(T === Float32 ? Int32 : T, cap)
    cap_i32 = _cap_i32(cap)
    u1, u2, u3 = active ? _mesh_xyz_grid_u(xi, yi, zi, box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T) : (zero(T), zero(T), zero(T))
    b1 = active ? _wrap_node(_window_base(stencil, u1), K1) : Int32(0)
    b2 = active ? _wrap_node(_window_base(stencil, u2), K2) : Int32(0)
    b3 = active ? _wrap_node(_window_base(stencil, u3), K3) : Int32(0)
    ref1, ref2, ref3 = _smem_ref_or_pick_box(bc, b1, b2, b3, active & (sub == Int32(0)), box, inv_Lx, inv_Ly, inv_Lz,
                                             K1, K2, K3, stencil, S_id, lane, warp_id, Val(NWARPS))
    ref1 < Int32(0) && return nothing
    qm = (T === Float32 && active) ? Float32(mag) : 0.0f0
    qmn = (T === Float32 && active) ? qm : _DR_MIN_SENTINEL
    d1, d2, d3, dmin1, dmin2, dmin3, nx, ny, nz, nvox64, mmax, mmin = _smem_tile_bbox(
        b1, b2, b3, ref1, ref2, ref3, active, K1, K2, K3, Int32(P), lane, warp_id,
        qm, qmn, Val(NWARPS), Val(TPA), Val(T === Float32 ? 1 : 0))
    nx <= Int32(0) && return nothing
    scale_ok = T === Float32 ? _smem_i32_scale_ok(mmax, mmin) : true
    use_smem = (nx <= K1) & (ny <= K2) & (nz <= K3) & (nvox64 <= Int64(cap_i32)) & scale_ok
    nx_s = nx; nxy_s = nx * ny; nvox_s = unsafe_trunc(Int32, nvox64)
    if use_smem
        nx_s, nxy_s, nvox_s = _spread_pad_x(nx, ny, nz, K1, cap_i32)
        _smem_zero_tile!(tile, nvox_s, tid0, Val(THREADS), Val(true))
    end
    # Evaluate x, y stencils AFTER bbox + SMEM zeroing (hides SMEM zeroing and minimizes live ranges).
    _, w1, dw1, d2w1 = _mp_stencil(stencil, u1, Val(L))
    _, w2, dw2, d2w2 = _mp_stencil(stencil, u2, Val(L))
    mid = Int32(P >> 1)
    k3_lo = TPA == 2 ? ifelse(sub == Int32(0), Int32(0), mid) : Int32(0)
    k3_hi = TPA == 2 ? ifelse(sub == Int32(0), mid - Int32(1), Int32(P - 1)) : Int32(P - 1)
    if use_smem
        sync_threads()
        if active
            sc = T === Float32 ? T(16777216.0f0 / mmax) : one(T)
            base0 = (d1 - dmin1) + nx_s * ((d2 - dmin2) + ny * (d3 - dmin3)) + Int32(1)
            _spread_mp_core!(tile, base0, nx_s, nxy_s, b1, b2, b3, K1, K2, K3, Int32(0),
                             qi * sc, mux * sc, muy * sc, muz * sc,
                             txx * sc, tyy * sc, tzz * sc, txy * sc, txz * sc, tyz * sc,
                             w1, dw1, d2w1, w2, dw2, d2w2, stencil, u3, lane, k3_lo, k3_hi,
                             Val(L), Val(T === Float32 ? :smem_i32 : :smem_fp))
        end
        sync_threads()
        inv_scale_m = T === Float32 ? (mmax * 5.9604645f-8) : 1.0f0
        _smem_flush_tile!(grid, tile, ref1, ref2, ref3, dmin1, dmin2, dmin3, nx, ny, nz, nxy_s, nvox_s,
                          K1, K2, K3, tid0, inv_scale_m, Val(THREADS), Val(T === Float32), nx_s)
    elseif active
        _spread_mp_core!(grid, Int32(0), Int32(0), Int32(0), b1, b2, b3, K1, K2, K3, K1 * K2,
                         qi, mux, muy, muz, txx, tyy, tzz, txy, txz, tyz,
                         w1, dw1, d2w1, w2, dw2, d2w2, stencil, u3, lane, k3_lo, k3_hi,
                         Val(L), Val(:glob_atomic))
    end
    return nothing
end

# -------------------------
# GPU Kernels (Spread — Polymorphic cap + TPA1/TPA2 + posq/mu_slot)
# -------------------------
function _spread_multipole_smem_kernel!(grid, rx, ry, rz, q, mu, theta,
                                        perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                        box, K1::Int32, K2::Int32, K3::Int32,
                                        stencil::S, ::Val{L}, cap, ::Val{TPA}) where {S,L,TPA}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    q = _const_ro(q); mu = _const_ro(mu); theta = _const_ro(theta)
    perm = _const_ro(perm); nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x; S_id > (@inbounds nsup[1]) && return
    T = eltype(grid); Tr = eltype(rx)
    tid0 = threadIdx().x - Int32(1)
    atom = TPA == 2 ? (tid0 >> Int32(1)) : tid0
    sub = TPA == 2 ? (tid0 & Int32(1)) : Int32(0)
    warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, Tr, T, lane)
    met = _mp_metric(box, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz)
    @inbounds i = perm[(S_id - Int32(1)) * Int32(64) + atom + Int32(1)]
    xi = zero(Tr); yi = zero(Tr); zi = zero(Tr)
    qi = zero(T); mux = zero(T); muy = zero(T); muz = zero(T)
    txx = zero(T); tyy = zero(T); tzz = zero(T); txy = zero(T); txz = zero(T); tyz = zero(T); mag = zero(T)
    if i != Int32(0)
        @inbounds (xi = rx[i]; yi = ry[i]; zi = rz[i])
        qi, mux, muy, muz, txx, tyy, tzz, txy, txz, tyz, mag = _load_scaled_multipole(q, mu, theta, i, met, T, Val(L))
    end
    _spread_mp_smem_body!(grid, xi, yi, zi, qi, mux, muy, muz, txx, tyy, tzz, txy, txz, tyz, mag,
                          (i != Int32(0)) & (mag > zero(T)), box, inv_Lx_r, inv_Ly_r, inv_Lz_r,
                          inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil, S_id, tid0, sub, warp_id, lane, nothing, Val(L), cap, Val(TPA))
    return
end
function _spread_multipole_smem_kernel!(grid, rx, ry, rz, q, mu, theta,
                                        perm::CuDeviceVector{Int32}, nsup::CuDeviceVector{Int32},
                                        box, K1::Int32, K2::Int32, K3::Int32,
                                        stencil::S, ::Val{L}, cap) where {S,L}
    _spread_multipole_smem_kernel!(grid, rx, ry, rz, q, mu, theta, perm, nsup, box, K1, K2, K3, stencil, Val(L), cap, Val(1)); return
end

function _spread_multipole_posq_smem_kernel!(grid, posq, mu_slot, mu, theta, perm, nsup::CuDeviceVector{Int32},
                                             box, K1::Int32, K2::Int32, K3::Int32,
                                             stencil::S, bc, ::Val{L}, cap, ::Val{TPA}) where {S,L,TPA}
    mu !== nothing && (mu = _const_ro(mu))
    theta !== nothing && (theta = _const_ro(theta))
    perm !== nothing && (perm = _const_ro(perm))
    nsup = _const_ro(nsup); box = _const_ro(box)
    S_id = blockIdx().x; S_id > (@inbounds nsup[1]) && return
    tid0 = threadIdx().x - Int32(1)
    atom = TPA == 2 ? (tid0 >> Int32(1)) : tid0
    sub = TPA == 2 ? (tid0 & Int32(1)) : Int32(0)
    warp_id = tid0 >> Int32(5); lane = tid0 & Int32(31)
    slot = (S_id - Int32(1)) * Int32(64) + atom + Int32(1)
    xi, yi, zi, qi = _ldg_posq(posq, slot)
    T = typeof(xi)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, T, T, lane)
    met = _mp_metric(box, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz)
    live = isfinite(xi)
    mx = zero(T); my = zero(T); mz = zero(T)
    txx = zero(T); tyy = zero(T); tzz = zero(T); txy = zero(T); txz = zero(T); tyz = zero(T)
    if live
        if L >= 1
            if mu_slot !== nothing
                mx, my, mz, _ = _ldg_posq(mu_slot, slot)
            elseif mu !== nothing && perm !== nothing
                @inbounds (i = perm[slot]; i != Int32(0) && (mx = T(mu[1, i]); my = T(mu[2, i]); mz = T(mu[3, i])))
            end
        end
        if L >= 2 && theta !== nothing && perm !== nothing
            @inbounds (i = perm[slot]; i != Int32(0) && (txx = T(theta[1, i]); tyy = T(theta[2, i]); tzz = T(theta[3, i]);
                                                          txy = T(theta[4, i]); txz = T(theta[5, i]); tyz = T(theta[6, i])))
        end
    end
    qi, mux, muy, muz, uxx, uyy, uzz, uxy, uxz, uyz, mag =
        _mp_scale_moments(live ? qi : zero(T), mx, my, mz, txx, tyy, tzz, txy, txz, tyz, met, Val(L))
    _spread_mp_smem_body!(grid, xi, yi, zi, qi, mux, muy, muz, uxx, uyy, uzz, uxy, uxz, uyz, mag,
                          live & (mag > zero(T)), box, inv_Lx_r, inv_Ly_r, inv_Lz_r,
                          inv_Lx, inv_Ly, inv_Lz, K1, K2, K3, stencil, S_id, tid0, sub, warp_id, lane, bc, Val(L), cap, Val(TPA))
    return
end

function _spread_multipole_global_kernel!(grid, rx, ry, rz, q, mu, theta, order, n::Int32,
                                          box, K1::Int32, K2::Int32, K3::Int32,
                                          stencil::S, ::Val{L}) where {S,L}
    rx = _const_ro(rx); ry = _const_ro(ry); rz = _const_ro(rz)
    q = _const_ro(q); mu = _const_ro(mu); theta = _const_ro(theta); box = _const_ro(box)
    t = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    t > n && return
    T = eltype(grid); Tr = eltype(rx); P = _stencil_order(stencil)
    wlane = (threadIdx().x - Int32(1)) & Int32(31)
    inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv_warp(box, Tr, T, wlane)
    met = _mp_metric(box, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz)
    i = _field_site_index(order, t)
    qi, mux, muy, muz, txx, tyy, tzz, txy, txz, tyz, mag = _load_scaled_multipole(q, mu, theta, i, met, T, Val(L))
    mag > zero(T) || return
    @inbounds u1, u2, u3 = _mesh_xyz_grid_u(rx[i], ry[i], rz[i], box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T)
    k1, w1, dw1, d2w1 = _mp_stencil(stencil, u1, Val(L))
    k2, w2, dw2, d2w2 = _mp_stencil(stencil, u2, Val(L))
    k3 = _window_base(stencil, u3)
    _spread_mp_core!(grid, Int32(0), Int32(0), Int32(0), _wrap_node(k1, K1), _wrap_node(k2, K2), _wrap_node(k3, K3),
                     K1, K2, K3, K1 * K2, qi, mux, muy, muz, txx, tyy, tzz, txy, txz, tyz,
                     w1, dw1, d2w1, w2, dw2, d2w2, stencil, u3, wlane, Int32(0), Int32(P - 1), Val(L), Val(:glob_atomic))
    return
end

# -------------------------
# Public Spread Launcher & CPU Reference Path
# -------------------------
function _validate_multipole_stencil(stencil, L::Int)
    L == 0 && return nothing
    if L == 1
        ok = (stencil isa BSplineStencil && _stencil_order(stencil) >= 4) || (stencil isa ProlatePiecewiseStencil)
        ok || throw(ArgumentError("L = 1 dipole mesh requires BSplineWindow(P >= 4) or B2/B4ProlateWindow; got $(typeof(stencil))."))
    elseif L == 2
        ok = (stencil isa BSplineStencil && _stencil_order(stencil) >= 5) ||
             (stencil isa ProlatePiecewiseStencil && eltype(stencil.tab) <: NTuple{8} && stencil.kernel_id <= Int32(0))
        ok || throw(ArgumentError("L = 2 quadrupole mesh requires BSplineWindow(P >= 5) or B4ProlateWindow; got $(typeof(stencil))."))
    end
    return nothing
end

"""
    mesh_spread_multipole!(grid, rx, ry, rz, q, mu, theta, box, mesh, stencil;
                           order=nothing, perm=nothing, nsup=nothing, posq=nothing,
                           mu_slot=nothing, bc=nothing, sbh=nothing, clear=true)
    mesh_spread_multipole!(solver::ElectrostaticsSolver, rx, ry, rz, q, mu=nothing, theta=nothing;
                           geom=nothing, order=solver.identity_order, perm=nothing, nsup=nothing,
                           posq=nothing, mu_slot=nothing, bc=nothing, sbh=nothing, clear=true)

Spread `L ∈ {0, 1, 2}` point multipoles `(q, mu[3,N], theta[6,N])` onto `grid`
with dynamic SMEM, `TPA2`, `posq`/`mu_slot`, `TriclinicBox3`, and `Int32` SMEM dynamic-range guard.
"""
function mesh_spread_multipole!(grid::AbstractVector{T}, rx, ry, rz, q, mu, theta,
                                box, mesh::NTuple{3,Integer}, stencil;
                                order=nothing, perm=nothing, nsup=nothing,
                                posq=nothing, mu_slot=nothing, bc=nothing, sbh=nothing,
                                clear::Bool=true) where {T<:AbstractFloat}
    L = theta !== nothing ? 2 : ((mu !== nothing || mu_slot !== nothing) ? 1 : 0)
    _validate_multipole_stencil(stencil, L)
    clear && fill!(grid, zero(T))
    N = rx !== nothing ? length(rx) : (perm !== nothing ? length(perm) : (posq !== nothing ? length(posq) : 0))
    N == 0 && return nothing
    K1, K2, K3 = Int32.(mesh)
    if grid isa CuArray
        Lb = box isa Tuple ? T.(box) : box
        P = _stencil_order(stencil)
        bc3, sbh3 = _unpack_bc_sbh(bc, sbh)
        nref = perm !== nothing ? length(perm) : (posq !== nothing ? length(posq) : 0)
        use_posq = posq !== nothing && eltype(posq) === NTuple{4,T} && nref >= 64 && length(posq) >= nref &&
                   (L == 0 || (mu_slot !== nothing && eltype(mu_slot) === NTuple{4,T} && length(mu_slot) >= nref) || perm !== nothing)
        mu_sl = (use_posq && mu_slot !== nothing && eltype(mu_slot) === NTuple{4,T} && length(mu_slot) >= nref) ? mu_slot : nothing
        cap_max = _mesh_max_dyn_cap_int(T, P)
        nvox_act = (nsup !== nothing && (perm !== nothing || use_posq) && P <= 8) ?
                   _resolve_actual_nvox(sbh3, bc3, nsup, N, box, K1, K2, K3, P;
                                        allow_bc_fallback=!_smem_mesh_dense(N, K1, K2, K3, P, cap_max)) : nothing
        if nsup !== nothing && (perm !== nothing || use_posq) && P <= 8 && _smem_mesh_dense_bbox(N, K1, K2, K3, P, cap_max, nvox_act)
            nsmax = nref ÷ 64
            if nsmax > 0
                cap_i = _mesh_dyn_cap(P, T, N, K1, K2, K3, nvox_act)
                cap_i32 = Int32(cap_i); shmem = _mesh_tile_shmem_bytes(T, cap_i32, 1)
                use_tpa2 = _select_mesh_tpa_v15_dev(P, cld(N, 64), cap_i, T) >= 2
                vTPA = use_tpa2 ? Val(2) : Val(1)
                thr = use_tpa2 ? SPREAD_TPA2_THREADS : SPREAD_P4_SINGLE_SMEM_THREADS
                bc_use = (bc3 !== nothing && length(bc3[1]) >= nsmax) ? bc3 : nothing
                if use_posq
                    box_d = _prep_mesh_box(Lb, T, T)
                    k = @cuda launch=false _spread_multipole_posq_smem_kernel!(
                        grid, posq, mu_sl, mu, theta, perm, nsup, box_d, K1, K2, K3, stencil, bc_use, Val(L), cap_i32, vTPA)
                    _configure_mesh_smem!(k, shmem)
                    k(grid, posq, mu_sl, mu, theta, perm, nsup, box_d, K1, K2, K3, stencil, bc_use, Val(L), cap_i32, vTPA;
                      threads=thr, blocks=nsmax, shmem)
                else
                    box_d = _prep_mesh_box(Lb, eltype(rx), T)
                    k = @cuda launch=false _spread_multipole_smem_kernel!(
                        grid, rx, ry, rz, q, mu, theta, perm, nsup, box_d, K1, K2, K3, stencil, Val(L), cap_i32, vTPA)
                    _configure_mesh_smem!(k, shmem)
                    k(grid, rx, ry, rz, q, mu, theta, perm, nsup, box_d, K1, K2, K3, stencil, Val(L), cap_i32, vTPA;
                      threads=thr, blocks=nsmax, shmem)
                end
                return nothing
            end
        end
        t, b = _launch1d(N, 128)
        box_d = _prep_mesh_box(Lb, eltype(rx), T)
        @cuda threads=t blocks=b _spread_multipole_global_kernel!(
            grid, rx, ry, rz, q, mu, theta, order, Int32(N), box_d, K1, K2, K3, stencil, Val(L))
    else
        Tr = eltype(rx); P = _stencil_order(stencil)
        inv_Lx_r, inv_Ly_r, inv_Lz_r, inv_Lx, inv_Ly, inv_Lz = _mesh_box_inv(box, Tr, T)
        met = _mp_metric(box, K1, K2, K3, inv_Lx, inv_Ly, inv_Lz)
        k1k2 = K1 * K2
        @inbounds for i in Int32(1):Int32(N)
            qi, mux, muy, muz, txx, tyy, tzz, txy, txz, tyz, mag =
                _load_scaled_multipole(q, mu, theta, i, met, T, Val(L))
            mag > zero(T) || continue
            u1, u2, u3 = _mesh_xyz_grid_u(rx[i], ry[i], rz[i], box, inv_Lx_r, inv_Ly_r, inv_Lz_r, K1, K2, K3, T)
            k1, w1, dw1, d2w1 = _mp_stencil(stencil, u1, Val(L))
            k2, w2, dw2, d2w2 = _mp_stencil(stencil, u2, Val(L))
            k3 = _window_base(stencil, u3)
            _spread_mp_core!(grid, Int32(0), Int32(0), Int32(0), _wrap_node(k1, K1), _wrap_node(k2, K2), _wrap_node(k3, K3),
                             K1, K2, K3, k1k2, qi, mux, muy, muz, txx, tyy, tzz, txy, txz, tyz,
                             w1, dw1, d2w1, w2, dw2, d2w2, stencil, u3, Int32(0), Int32(0), Int32(P - 1), Val(L), Val(:glob_cpu))
        end
    end
    return nothing
end

function mesh_spread_multipole!(s::ElectrostaticsSolver{T}, rx, ry, rz, q, mu=nothing, theta=nothing;
                                geom=nothing, order=s.identity_order, perm=nothing, nsup=nothing,
                                posq=nothing, mu_slot=nothing, bc=nothing, sbh=nothing, clear::Bool=true) where {T}
    return mesh_spread_multipole!(s.ws.grid_flat, rx, ry, rz, q, mu, theta,
                                  _solver_box(s, geom, T), s.ws.mesh, s.stencil;
                                  order, perm, nsup, posq, mu_slot, bc, sbh, clear)
end
