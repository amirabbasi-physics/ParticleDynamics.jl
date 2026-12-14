# 3-lane warp-cooperative Dekker-Knuth FloatFloat (`:df64`) and native Float32 (`:f32`)
# SETTLE + RATTLE primitives on pure scalar components (zero SVector `.local` spills).

# 3-lane-split DF64 cross product across sub ∈ (0, 1, 2): each lane evaluates
# one component `(x, y, z)` using a single `ff_mul_sub2` instead of three.
@inline function _warp_ff_cross3_comp(ux::FloatFloat, uy::FloatFloat, uz::FloatFloat,
                                      vx::FloatFloat, vy::FloatFloat, vz::FloatFloat,
                                      sub::Int32)
    a1 = sub == Int32(0) ? uy : (sub == Int32(1) ? uz : ux)
    b1 = sub == Int32(0) ? vz : (sub == Int32(1) ? vx : vy)
    a2 = sub == Int32(0) ? uz : (sub == Int32(1) ? ux : uy)
    b2 = sub == Int32(0) ? vy : (sub == Int32(1) ? vz : vx)
    return ff_mul_sub2(a1, b1, a2, b2)
end

@inline function _warp_ff_cross3_unit(ux::FloatFloat, uy::FloatFloat, uz::FloatFloat,
                                      vx::FloatFloat, vy::FloatFloat, vz::FloatFloat,
                                      n2_min::Float32, sub::Int32, L0::Int32, L1::Int32, L2::Int32)
    c_my = _warp_ff_cross3_comp(ux, uy, uz, vx, vy, vz, sub)
    p_my, e_my = _ff_sqr_raw(c_my)
    u0 = L0 % UInt32; u1 = L1 % UInt32; u2 = L2 % UInt32
    p0 = CUDA.shfl_sync(0xffffffff, p_my, u0); e0 = CUDA.shfl_sync(0xffffffff, e_my, u0)
    p1 = CUDA.shfl_sync(0xffffffff, p_my, u1); e1 = CUDA.shfl_sync(0xffffffff, e_my, u1)
    p2 = CUDA.shfl_sync(0xffffffff, p_my, u2); e2 = CUDA.shfl_sync(0xffffffff, e_my, u2)
    s1 = two_sum(p0, p1)
    s2 = two_sum(s1.hi, p2)
    n2 = quick_two_sum(s2.hi, ((s1.lo + s2.lo) + (e0 + e1)) + e2)
    ok = isfinite(n2) & (n2 > n2_min)
    inv_n = ff_rsqrt(ok ? n2 : FloatFloat(1.0f0, 0.0f0))
    unit_my = c_my * inv_n
    return unit_my, shfl_ff(unit_my, L0), shfl_ff(unit_my, L1), shfl_ff(unit_my, L2), ok
end

# 3-lane warp-cooperative FloatFloat SETTLE on pure scalar components (zero SVector .local spills).
# Returns `(nx, ny, nz, dxx32, dxy32, dxz32, ok)` where `(nx, ny, nz)` are exact FloatFloat local
# coordinates and `(dxx32, dxy32, dxz32)` is the Float32 displacement `x_new - trial` in `(ex, ey)`.
# Distributes frame axes `(ex, ey, ez)` across the 3 lanes `(0, 1, 2)` (6 registers live across
# the trig block) so `ey` is computed once with zero duplicate cross product.
@inline function settle_water_warp_df64_s(ox::FloatFloat, oy::FloatFloat, oz::FloatFloat,
                                          tx::FloatFloat, ty::FloatFloat, tz::FloatFloat,
                                          sc_df::SettleDF64, sub::Int32, L0::Int32,
                                          ::Val{FF_DX}=Val(false)) where {FF_DX}
    L1 = L0 + Int32(1)
    L2 = L0 + Int32(2)
    ff0 = FloatFloat(0.0f0, 0.0f0)
    ff1 = FloatFloat(1.0f0, 0.0f0)
    f_my = sub == Int32(0) ? sc_df.fA : sc_df.fB

    # Trial COM d0 and local COM-shifted trial x1p.
    wtx = f_my * tx; wty = f_my * ty; wtz = f_my * tz
    d0x = ff_sum3(shfl_ff(wtx, L0), shfl_ff(wtx, L1), shfl_ff(wtx, L2))
    d0y = ff_sum3(shfl_ff(wty, L0), shfl_ff(wty, L1), shfl_ff(wty, L2))
    d0z = ff_sum3(shfl_ff(wtz, L0), shfl_ff(wtz, L1), shfl_ff(wtz, L2))
    x1px = tx - d0x; x1py = ty - d0y; x1pz = tz - d0z

    # Old bond vectors b0a = old_H1, c0a = old_H2 (since old_O == 0).
    b0x, b0y, b0z = shfl_ff3(ox, oy, oz, L1)
    c0x, c0y, c0z = shfl_ff3(ox, oy, oz, L2)
    x0px = ox - sc_df.fB * (b0x + c0x)
    x0py = oy - sc_df.fB * (b0y + c0y)
    x0pz = oz - sc_df.fB * (b0z + c0z)

    # 3-lane-split orthonormal frame (ex, ey, ez); only 1 component per axis stays live across trig.
    zn2_min, xn2_min = _settle_warp_thresholds(sc_df, Val(true))
    ez_my, ezx, ezy, ezz, ok_zn = _warp_ff_cross3_unit(b0x, b0y, b0z, c0x, c0y, c0z, zn2_min, sub, L0, L1, L2)

    a1px, a1py, a1pz = shfl_ff3(x1px, x1py, x1pz, L0)
    ex_my, exx, exy, exz, ok_xn = _warp_ff_cross3_unit(a1px, a1py, a1pz, ezx, ezy, ezz, xn2_min, sub, L0, L1, L2)

    ey_my = _warp_ff_cross3_comp(ezx, ezy, ezz, exx, exy, exz, sub)
    eyx = shfl_ff(ey_my, L0); eyy = shfl_ff(ey_my, L1); eyz = shfl_ff(ey_my, L2)

    # Per-atom projections onto (ex, ey, ez); full axis triples die right after this block.
    X0 = ff_dot3(x0px, x0py, x0pz, exx, exy, exz)
    Y0 = ff_dot3(x0px, x0py, x0pz, eyx, eyy, eyz)
    X1 = sub == Int32(0) ? ff0 : ff_dot3(x1px, x1py, x1pz, exx, exy, exz)
    Y1 = ff_dot3(x1px, x1py, x1pz, eyx, eyy, eyz)
    Z1 = ff_dot3(x1px, x1py, x1pz, ezx, ezy, ezz)

    ZA1 = shfl_ff(Z1, L0)
    ZB1 = shfl_ff(Z1, L1)
    ZC1 = shfl_ff(Z1, L2)

    sphi = ZA1 * sc_df.inv_ra
    cphi2 = 1.0f0 - ff_sqr(sphi)
    ok_phi = isfinite(cphi2) & (cphi2 > 1.0f-12)
    inv_cphi = ff_rsqrt(ok_phi ? cphi2 : ff1)
    cphi = cphi2 * inv_cphi

    spsi = (ZB1 - ZC1) * sc_df.inv_2rc * inv_cphi
    cpsi2 = 1.0f0 - ff_sqr(spsi)
    ok_psi = isfinite(cpsi2) & (cpsi2 > 1.0f-12)
    cpsi = ff_sqrt(ok_psi ? cpsi2 : ff1)

    # Per-atom intermediate triangle coordinates (x2, y2).
    x2 = sub == Int32(0) ? ff0 : (sub == Int32(1) ? (-sc_df.rc * cpsi) : (sc_df.rc * cpsi))
    y2 = if sub == Int32(0)
        sc_df.ra * cphi
    elseif sub == Int32(1)
        -sc_df.rb * cphi - sc_df.rc * spsi * sphi
    else
        -sc_df.rb * cphi + sc_df.rc * spsi * sphi
    end

    # 3-lane parallel sum for (alpha, beta, gamma).
    a_i = f_my * ff_mul_add2(X0, x2, Y0, y2)
    b_i = f_my * ff_mul_sub2(X0, y2, Y0, x2)
    g_i = f_my * ff_mul_sub2(X0, Y1, Y0, X1)
    alpha = ff_sum3(shfl_ff(a_i, L0), shfl_ff(a_i, L1), shfl_ff(a_i, L2))
    beta  = ff_sum3(shfl_ff(b_i, L0), shfl_ff(b_i, L1), shfl_ff(b_i, L2))
    gamma = ff_sum3(shfl_ff(g_i, L0), shfl_ff(g_i, L1), shfl_ff(g_i, L2))

    a2 = ff_sqr(alpha)
    D = a2 + ff_sqr(beta)
    S2 = a2 + (beta - gamma) * (beta + gamma)
    ok_DS = isfinite(D) & isfinite(S2) & (D > zn2_min) & (S2 >= 0.0f0)
    S = ff_sqrt(ok_DS ? S2 : ff0)
    invD = inv(ok_DS ? D : ff1)
    sth = ff_mul_sub2(alpha, gamma, beta, S) * invD
    cth = ff_mul_add2(beta, gamma, alpha, S) * invD

    X3 = ff_mul_sub2(x2, cth, y2, sth)
    Y3 = ff_mul_add2(x2, sth, y2, cth)

    # Recover (ex, ey, ez) one coordinate at a time from 3-lane storage (zero duplicate ey cross).
    dX_ff = X3 - X1; dY_ff = Y3 - Y1
    dX32 = Float32(dX_ff); dY32 = Float32(dY_ff)
    ex0 = shfl_ff(ex_my, L0); ey0 = shfl_ff(ey_my, L0); ez0 = shfl_ff(ez_my, L0)
    nx = ff_add_dot3(d0x, X3, Y3, Z1, ex0, ey0, ez0)
    dxx = FF_DX ? ff_mul_add2(dX_ff, ex0, dY_ff, ey0) : fma(dX32, ex0.hi, dY32 * ey0.hi)

    ex1 = shfl_ff(ex_my, L1); ey1 = shfl_ff(ey_my, L1); ez1 = shfl_ff(ez_my, L1)
    ny = ff_add_dot3(d0y, X3, Y3, Z1, ex1, ey1, ez1)
    dxy = FF_DX ? ff_mul_add2(dX_ff, ex1, dY_ff, ey1) : fma(dX32, ex1.hi, dY32 * ey1.hi)

    ex2 = shfl_ff(ex_my, L2); ey2 = shfl_ff(ey_my, L2); ez2 = shfl_ff(ez_my, L2)
    nz = ff_add_dot3(d0z, X3, Y3, Z1, ex2, ey2, ez2)
    dxz = FF_DX ? ff_mul_add2(dX_ff, ex2, dY_ff, ey2) : fma(dX32, ex2.hi, dY32 * ey2.hi)

    ok_l = ok_zn & ok_xn & ok_phi & ok_psi & ok_DS &
           isfinite(nx) & isfinite(ny) & isfinite(nz)
    ok = _warp_all3(ok_l, L0, L1, L2)
    zdx = FF_DX ? ff0 : 0.0f0
    return (ok ? nx : tx), (ok ? ny : ty), (ok ? nz : tz),
           (ok ? dxx : zdx), (ok ? dxy : zdx), (ok ? dxz : zdx), ok
end

@inline function settle_water_warp_df64(old_my::SVector{3,FloatFloat},
                                        trial_my::SVector{3,FloatFloat},
                                        sc_df::SettleDF64,
                                        sub::Int32, L0::Int32, L1::Int32, L2::Int32)
    nx, ny, nz, dxx, dxy, dxz, ok = settle_water_warp_df64_s(
        old_my[1], old_my[2], old_my[3], trial_my[1], trial_my[2], trial_my[3], sc_df, sub, L0)
    return SVector{3,FloatFloat}(nx, ny, nz),
           SVector{3,FloatFloat}(FloatFloat(dxx, 0.0f0), FloatFloat(dxy, 0.0f0), FloatFloat(dxz, 0.0f0)), ok
end

# 3-lane warp-cooperative FloatFloat (`:df64`) RATTLE on exact FloatFloat local water coordinates
# (~1e-13 constraint velocity orthogonality, pure FP32 FMAs, zero FP64 throughput penalty).
@inline function rattle_water_warp_df64_bonds(rx::FloatFloat, ry::FloatFloat, rz::FloatFloat,
                                              sub::Int32, L0::Int32)
    L1 = L0 + Int32(1)
    L2 = L0 + Int32(2)
    src_a = sub == Int32(2) ? L1 : L0
    src_b = sub == Int32(0) ? L1 : L2
    dax = shfl_ff(rx, src_a) - shfl_ff(rx, src_b)
    day = shfl_ff(ry, src_a) - shfl_ff(ry, src_b)
    daz = shfl_ff(rz, src_a) - shfl_ff(rz, src_b)
    return dax, day, daz
end

@inline function rattle_water_warp_df64_d(dax::FloatFloat, day::FloatFloat, daz::FloatFloat,
                                          ux::Float32, uy::Float32, uz::Float32,
                                          sc_df::SettleDF64, sub::Int32, L0::Int32)
    L1 = L0 + Int32(1)
    L2 = L0 + Int32(2)
    src_a = sub == Int32(2) ? L1 : L0
    src_b = sub == Int32(0) ? L1 : L2
    ua = src_a % UInt32
    ub = src_b % UInt32
    dvx = two_diff(CUDA.shfl_sync(0xffffffff, ux, ua), CUDA.shfl_sync(0xffffffff, ux, ub))
    dvy = two_diff(CUDA.shfl_sync(0xffffffff, uy, ua), CUDA.shfl_sync(0xffffffff, uy, ub))
    dvz = two_diff(CUDA.shfl_sync(0xffffffff, uz, ua), CUDA.shfl_sync(0xffffffff, uz, ub))
    r_my = -ff_dot3(dax, day, daz, dvx, dvy, dvz)
    r1 = shfl_ff(r_my, L0)
    r2 = shfl_ff(r_my, L1)
    r3 = shfl_ff(r_my, L2)
    a1 = sub == Int32(0) ? sc_df.rm11 : (sub == Int32(1) ? sc_df.rm12 : sc_df.rm13)
    a2 = sub == Int32(0) ? sc_df.rm12 : (sub == Int32(1) ? sc_df.rm11 : sc_df.rm13)
    a3 = sub == Int32(2) ? sc_df.rm33 : sc_df.rm13
    l_my = ff_dot3(a1, a2, a3, r1, r2, r3)
    px = l_my * dax; py = l_my * day; pz = l_my * daz
    pax, pay, paz = shfl_ff3(px, py, pz, src_a)
    pbx, pby, pbz = shfl_ff3(px, py, pz, src_b)
    pax_s = sub == Int32(0) ? pax : -pax
    pay_s = sub == Int32(0) ? pay : -pay
    paz_s = sub == Int32(0) ? paz : -paz
    pbx_s = sub == Int32(2) ? -pbx : pbx
    pby_s = sub == Int32(2) ? -pby : pby
    pbz_s = sub == Int32(2) ? -pbz : pbz
    w_my = sub == Int32(0) ? sc_df.wO : sc_df.wH
    unx = Float32(FloatFloat(ux, 0.0f0) + w_my * (pax_s + pbx_s))
    uny = Float32(FloatFloat(uy, 0.0f0) + w_my * (pay_s + pby_s))
    unz = Float32(FloatFloat(uz, 0.0f0) + w_my * (paz_s + pbz_s))
    ok_l = isfinite(l_my) & isfinite(unx) & isfinite(uny) & isfinite(unz)
    ok = _warp_all3(ok_l, L0, L1, L2)
    return (ok ? unx : ux), (ok ? uny : uy), (ok ? unz : uz), ok
end

@inline function rattle_water_warp_df64_s(rx::FloatFloat, ry::FloatFloat, rz::FloatFloat,
                                          ux::Float32, uy::Float32, uz::Float32,
                                          sc_df::SettleDF64, sub::Int32, L0::Int32)
    dax, day, daz = rattle_water_warp_df64_bonds(rx, ry, rz, sub, L0)
    return rattle_water_warp_df64_d(dax, day, daz, ux, uy, uz, sc_df, sub, L0)
end

# Full 48-bit FloatFloat velocity overload of 3-lane warp RATTLE for `:mixed` (`Float64` `r,v`).
@inline function rattle_water_warp_df64_d(dax::FloatFloat, day::FloatFloat, daz::FloatFloat,
                                          ux::FloatFloat, uy::FloatFloat, uz::FloatFloat,
                                          sc_df::SettleDF64, sub::Int32, L0::Int32)
    L1 = L0 + Int32(1)
    L2 = L0 + Int32(2)
    src_a = sub == Int32(2) ? L1 : L0
    src_b = sub == Int32(0) ? L1 : L2
    dvx = shfl_ff(ux, src_a) - shfl_ff(ux, src_b)
    dvy = shfl_ff(uy, src_a) - shfl_ff(uy, src_b)
    dvz = shfl_ff(uz, src_a) - shfl_ff(uz, src_b)
    r_my = -ff_dot3(dax, day, daz, dvx, dvy, dvz)
    r1 = shfl_ff(r_my, L0)
    r2 = shfl_ff(r_my, L1)
    r3 = shfl_ff(r_my, L2)
    a1 = sub == Int32(0) ? sc_df.rm11 : (sub == Int32(1) ? sc_df.rm12 : sc_df.rm13)
    a2 = sub == Int32(0) ? sc_df.rm12 : (sub == Int32(1) ? sc_df.rm11 : sc_df.rm13)
    a3 = sub == Int32(2) ? sc_df.rm33 : sc_df.rm13
    l_my = ff_dot3(a1, a2, a3, r1, r2, r3)
    px = l_my * dax; py = l_my * day; pz = l_my * daz
    pax, pay, paz = shfl_ff3(px, py, pz, src_a)
    pbx, pby, pbz = shfl_ff3(px, py, pz, src_b)
    pax_s = sub == Int32(0) ? pax : -pax
    pay_s = sub == Int32(0) ? pay : -pay
    paz_s = sub == Int32(0) ? paz : -paz
    pbx_s = sub == Int32(2) ? -pbx : pbx
    pby_s = sub == Int32(2) ? -pby : pby
    pbz_s = sub == Int32(2) ? -pbz : pbz
    w_my = sub == Int32(0) ? sc_df.wO : sc_df.wH
    unx = ux + w_my * (pax_s + pbx_s)
    uny = uy + w_my * (pay_s + pby_s)
    unz = uz + w_my * (paz_s + pbz_s)
    ok_l = isfinite(l_my) & isfinite(unx) & isfinite(uny) & isfinite(unz)
    ok = _warp_all3(ok_l, L0, L1, L2)
    return (ok ? unx : ux), (ok ? uny : uy), (ok ? unz : uz), ok
end

@inline function rattle_water_warp_df64_s(rx::FloatFloat, ry::FloatFloat, rz::FloatFloat,
                                          ux::FloatFloat, uy::FloatFloat, uz::FloatFloat,
                                          sc_df::SettleDF64, sub::Int32, L0::Int32)
    dax, day, daz = rattle_water_warp_df64_bonds(rx, ry, rz, sub, L0)
    return rattle_water_warp_df64_d(dax, day, daz, ux, uy, uz, sc_df, sub, L0)
end

# 3-lane warp-cooperative Float32 RATTLE on local water coordinates (~0.1 nm, 1 ULP ≈ 6e-9 nm):
# matches Float32 velocity storage precision with half the shuffles and ~8x fewer FP32 ops than df64.
@inline function rattle_water_warp_f32_bonds(rx::Float32, ry::Float32, rz::Float32,
                                             sub::Int32, L0::Int32)
    L1 = L0 + Int32(1)
    L2 = L0 + Int32(2)
    ua = (sub == Int32(2) ? L1 : L0) % UInt32
    ub = (sub == Int32(0) ? L1 : L2) % UInt32
    dax = CUDA.shfl_sync(0xffffffff, rx, ua) - CUDA.shfl_sync(0xffffffff, rx, ub)
    day = CUDA.shfl_sync(0xffffffff, ry, ua) - CUDA.shfl_sync(0xffffffff, ry, ub)
    daz = CUDA.shfl_sync(0xffffffff, rz, ua) - CUDA.shfl_sync(0xffffffff, rz, ub)
    return dax, day, daz
end

@inline function rattle_water_warp_f32_d(dax::Float32, day::Float32, daz::Float32,
                                         ux::Float32, uy::Float32, uz::Float32,
                                         sc_df::SettleDF64, sub::Int32, L0::Int32)
    L1 = L0 + Int32(1)
    L2 = L0 + Int32(2)
    ua = (sub == Int32(2) ? L1 : L0) % UInt32
    ub = (sub == Int32(0) ? L1 : L2) % UInt32
    dvx = CUDA.shfl_sync(0xffffffff, ux, ua) - CUDA.shfl_sync(0xffffffff, ux, ub)
    dvy = CUDA.shfl_sync(0xffffffff, uy, ua) - CUDA.shfl_sync(0xffffffff, uy, ub)
    dvz = CUDA.shfl_sync(0xffffffff, uz, ua) - CUDA.shfl_sync(0xffffffff, uz, ub)
    r_my = -fma(dax, dvx, fma(day, dvy, daz * dvz))
    r1 = CUDA.shfl_sync(0xffffffff, r_my, L0 % UInt32)
    r2 = CUDA.shfl_sync(0xffffffff, r_my, L1 % UInt32)
    r3 = CUDA.shfl_sync(0xffffffff, r_my, L2 % UInt32)
    a1 = sub == Int32(0) ? sc_df.rm11.hi : (sub == Int32(1) ? sc_df.rm12.hi : sc_df.rm13.hi)
    a2 = sub == Int32(0) ? sc_df.rm12.hi : (sub == Int32(1) ? sc_df.rm11.hi : sc_df.rm13.hi)
    a3 = sub == Int32(2) ? sc_df.rm33.hi : sc_df.rm13.hi
    l_my = fma(a1, r1, fma(a2, r2, a3 * r3))
    px = l_my * dax; py = l_my * day; pz = l_my * daz
    pax = CUDA.shfl_sync(0xffffffff, px, ua)
    pay = CUDA.shfl_sync(0xffffffff, py, ua)
    paz = CUDA.shfl_sync(0xffffffff, pz, ua)
    pbx = CUDA.shfl_sync(0xffffffff, px, ub)
    pby = CUDA.shfl_sync(0xffffffff, py, ub)
    pbz = CUDA.shfl_sync(0xffffffff, pz, ub)
    pax_s = sub == Int32(0) ? pax : -pax
    pay_s = sub == Int32(0) ? pay : -pay
    paz_s = sub == Int32(0) ? paz : -paz
    pbx_s = sub == Int32(2) ? -pbx : pbx
    pby_s = sub == Int32(2) ? -pby : pby
    pbz_s = sub == Int32(2) ? -pbz : pbz
    w_my = sub == Int32(0) ? sc_df.wO.hi : sc_df.wH.hi
    unx = fma(w_my, pax_s + pbx_s, ux)
    uny = fma(w_my, pay_s + pby_s, uy)
    unz = fma(w_my, paz_s + pbz_s, uz)
    ok_l = isfinite(l_my) & isfinite(unx) & isfinite(uny) & isfinite(unz)
    ok = _warp_all3(ok_l, L0, L1, L2)
    return (ok ? unx : ux), (ok ? uny : uy), (ok ? unz : uz), ok
end

@inline function rattle_water_warp_f32_s(rx::Float32, ry::Float32, rz::Float32,
                                         ux::Float32, uy::Float32, uz::Float32,
                                         sc_df::SettleDF64, sub::Int32, L0::Int32)
    dax, day, daz = rattle_water_warp_f32_bonds(rx, ry, rz, sub, L0)
    return rattle_water_warp_f32_d(dax, day, daz, ux, uy, uz, sc_df, sub, L0)
end

# 3-lane warp-cooperative Float32 SETTLE in exact local water coordinates with zero-COM-impulse
# projection (~4e-8 nm local bond error, ~40 regs/thread, 2x occupancy vs FloatFloat).
@inline function settle_water_warp_f32_s(ox::Float32, oy::Float32, oz::Float32,
                                         tx::Float32, ty::Float32, tz::Float32,
                                         sc_df::SettleDF64, sub::Int32, L0::Int32)
    L1 = L0 + Int32(1)
    L2 = L0 + Int32(2)
    fA = sc_df.fA.hi; fB = sc_df.fB.hi
    f_my = sub == Int32(0) ? fA : fB

    d0x = _warp_sum3_f32(f_my * tx, L0, L1, L2)
    d0y = _warp_sum3_f32(f_my * ty, L0, L1, L2)
    d0z = _warp_sum3_f32(f_my * tz, L0, L1, L2)
    x1px = tx - d0x; x1py = ty - d0y; x1pz = tz - d0z

    uL0 = L0 % UInt32
    uL1 = L1 % UInt32
    uL2 = L2 % UInt32
    b0x = CUDA.shfl_sync(0xffffffff, ox, uL1); b0y = CUDA.shfl_sync(0xffffffff, oy, uL1); b0z = CUDA.shfl_sync(0xffffffff, oz, uL1)
    c0x = CUDA.shfl_sync(0xffffffff, ox, uL2); c0y = CUDA.shfl_sync(0xffffffff, oy, uL2); c0z = CUDA.shfl_sync(0xffffffff, oz, uL2)
    x0px = fma(-fB, b0x + c0x, ox)
    x0py = fma(-fB, b0y + c0y, oy)
    x0pz = fma(-fB, b0z + c0z, oz)

    zn2_min, xn2_min = _settle_warp_thresholds(sc_df, Val(false))

    zvx = fma(b0y, c0z, -b0z * c0y)
    zvy = fma(b0z, c0x, -b0x * c0z)
    zvz = fma(b0x, c0y, -b0y * c0x)
    zn2 = fma(zvx, zvx, fma(zvy, zvy, zvz * zvz))
    ok_zn = isfinite(zn2) & (zn2 > zn2_min)
    izn = _rsqrt_f32_nr(ok_zn ? zn2 : 1.0f0)
    ezx = zvx * izn; ezy = zvy * izn; ezz = zvz * izn

    a1px = CUDA.shfl_sync(0xffffffff, x1px, uL0)
    a1py = CUDA.shfl_sync(0xffffffff, x1py, uL0)
    a1pz = CUDA.shfl_sync(0xffffffff, x1pz, uL0)
    xvx = fma(a1py, ezz, -a1pz * ezy)
    xvy = fma(a1pz, ezx, -a1px * ezz)
    xvz = fma(a1px, ezy, -a1py * ezx)
    xn2 = fma(xvx, xvx, fma(xvy, xvy, xvz * xvz))
    ok_xn = isfinite(xn2) & (xn2 > xn2_min)
    ixn = _rsqrt_f32_nr(ok_xn ? xn2 : 1.0f0)
    exx = xvx * ixn; exy = xvy * ixn; exz = xvz * ixn

    eyx = fma(ezy, exz, -ezz * exy)
    eyy = fma(ezz, exx, -ezx * exz)
    eyz = fma(ezx, exy, -ezy * exx)

    X0 = fma(x0px, exx, fma(x0py, exy, x0pz * exz))
    Y0 = fma(x0px, eyx, fma(x0py, eyy, x0pz * eyz))
    X1 = sub == Int32(0) ? 0.0f0 : fma(x1px, exx, fma(x1py, exy, x1pz * exz))
    Y1 = fma(x1px, eyx, fma(x1py, eyy, x1pz * eyz))
    Z1 = fma(x1px, ezx, fma(x1py, ezy, x1pz * ezz))

    ZA1 = CUDA.shfl_sync(0xffffffff, Z1, uL0)
    ZB1 = CUDA.shfl_sync(0xffffffff, Z1, uL1)
    ZC1 = CUDA.shfl_sync(0xffffffff, Z1, uL2)

    sphi = ZA1 * sc_df.inv_ra.hi
    cphi2 = fma(-sphi, sphi, 1.0f0)
    ok_phi = isfinite(cphi2) & (cphi2 > 1.0f-6)
    inv_cphi = _rsqrt_f32_nr(ok_phi ? cphi2 : 1.0f0)
    cphi = cphi2 * inv_cphi

    spsi = (ZB1 - ZC1) * sc_df.inv_2rc.hi * inv_cphi
    cpsi2 = fma(-spsi, spsi, 1.0f0)
    ok_psi = isfinite(cpsi2) & (cpsi2 > 1.0f-6)
    cpsi = Base.sqrt_llvm(ok_psi ? cpsi2 : 1.0f0)

    rc = sc_df.rc.hi; rb = sc_df.rb.hi
    x2 = sub == Int32(0) ? 0.0f0 : (sub == Int32(1) ? (-rc * cpsi) : (rc * cpsi))
    y2 = if sub == Int32(0)
        sc_df.ra.hi * cphi
    elseif sub == Int32(1)
        fma(-rb, cphi, -rc * spsi * sphi)
    else
        fma(-rb, cphi,  rc * spsi * sphi)
    end

    a_i = f_my * fma(X0, x2, Y0 * y2)
    b_i = f_my * fma(X0, y2, -Y0 * x2)
    g_i = f_my * fma(X0, Y1, -Y0 * X1)
    alpha = _warp_sum3_f32(a_i, L0, L1, L2)
    beta  = _warp_sum3_f32(b_i, L0, L1, L2)
    gamma = _warp_sum3_f32(g_i, L0, L1, L2)

    a2 = alpha * alpha
    D = fma(beta, beta, a2)
    S2 = fma(beta - gamma, beta + gamma, a2)
    ok_DS = isfinite(D) & isfinite(S2) & (D > zn2_min) & (S2 >= 0.0f0)
    S = Base.sqrt_llvm(ok_DS ? S2 : 0.0f0)
    invD = inv(ok_DS ? D : 1.0f0)
    sth = fma(alpha, gamma, -beta * S) * invD
    cth = fma(beta, gamma, alpha * S) * invD

    X3 = fma(x2, cth, -y2 * sth)
    Y3 = fma(x2, sth,  y2 * cth)

    nx0 = fma(X3, exx, fma(Y3, eyx, fma(Z1, ezx, d0x)))
    ny0 = fma(X3, exy, fma(Y3, eyy, fma(Z1, ezy, d0y)))
    nz0 = fma(X3, exz, fma(Y3, eyz, fma(Z1, ezz, d0z)))

    dX = X3 - X1; dY = Y3 - Y1
    dx0 = fma(dX, exx, dY * eyx)
    dy0 = fma(dX, exy, dY * eyy)
    dz0 = fma(dX, exz, dY * eyz)

    nx, ny, nz, dxx, dxy, dxz = _project_zero_com_impulse_warp(nx0, ny0, nz0, dx0, dy0, dz0, f_my, L0, L1, L2)

    ok_l = ok_zn & ok_xn & ok_phi & ok_psi & ok_DS &
           isfinite(nx) & isfinite(ny) & isfinite(nz)
    ok = _warp_all3(ok_l, L0, L1, L2)
    return (ok ? nx : tx), (ok ? ny : ty), (ok ? nz : tz),
           (ok ? dxx : 0.0f0), (ok ? dxy : 0.0f0), (ok ? dxz : 0.0f0), ok
end
