# Included in ParticleDynamics.DeviceEngine (from WaterLaunchers.jl).
# Unified warp-partitioned Mega-Interstep BAOAB kernel merging:
#   - Rigid Water   (10/warp, 3 lanes/water, lane < 30)
#   - Stars k=1..3  (16/10/8 per warp, 2/3/4 lanes/star)
#   - Stars k=4     ( 6/warp, 5 lanes/star, lane < 30, warp-shuffle 4x4 Gauss-Jordan)
#   - Free Solute   (32/warp, 1 lane/atom)
# Supports both `Float32` (F32 & DF64) and true `:mixed` (`Tr=Float64, Tf=Float32` DF64)
# with exact 53-bit Float64 coordinate reconstruction, inline `posq` packing, SMEM `sbox`
# & `s_step`, `maxregs = 72`, and race-free Stage-1 `fc_i32` overflow abort guard.

const RW_MEGA_MAXREGS = 72
const RW_MEGA_DF64_MAXREGS = 128

@inline function _mega_gj4_step(a1::Float32, a2::Float32, a3::Float32, a4::Float32, rhs::Float32,
                                Lp::Int32, p::Int32, sub::Int32, ok::Bool)
    up = Lp % UInt32
    p1 = CUDA.shfl_sync(0xffffffff, a1, up); p2 = CUDA.shfl_sync(0xffffffff, a2, up)
    p3 = CUDA.shfl_sync(0xffffffff, a3, up); p4 = CUDA.shfl_sync(0xffffffff, a4, up)
    pr = CUDA.shfl_sync(0xffffffff, rhs, up)
    piv = p == Int32(1) ? p1 : (p == Int32(2) ? p2 : (p == Int32(3) ? p3 : p4))
    rn2 = fma(p1, p1, fma(p2, p2, fma(p3, p3, p4 * p4)))
    ok_p = ok & isfinite(piv) & (piv * piv > 1.0f-16 * rn2)
    ip = ok_p ? inv(piv) : 0.0f0
    if sub == p
        return a1 * ip, a2 * ip, a3 * ip, a4 * ip, rhs * ip, ok_p
    else
        col = p == Int32(1) ? a1 : (p == Int32(2) ? a2 : (p == Int32(3) ? a3 : a4))
        fac = col * ip
        return fma(-fac, p1, a1), fma(-fac, p2, a2), fma(-fac, p3, a3), fma(-fac, p4, a4), fma(-fac, pr, rhs), ok_p
    end
end

@inline function _mega_warp_solve4(a1::Float32, a2::Float32, a3::Float32, a4::Float32, rhs::Float32,
                                   L1::Int32, L2::Int32, L3::Int32, L4::Int32, sub::Int32)
    a1, a2, a3, a4, rhs, ok = _mega_gj4_step(a1, a2, a3, a4, rhs, L1, Int32(1), sub, true)
    a1, a2, a3, a4, rhs, ok = _mega_gj4_step(a1, a2, a3, a4, rhs, L2, Int32(2), sub, ok)
    a1, a2, a3, a4, rhs, ok = _mega_gj4_step(a1, a2, a3, a4, rhs, L3, Int32(3), sub, ok)
    a1, a2, a3, a4, rhs, ok = _mega_gj4_step(a1, a2, a3, a4, rhs, L4, Int32(4), sub, ok)
    fin = Int32(ok & isfinite(rhs))
    ok_all = (CUDA.shfl_sync(0xffffffff, fin, L1 % UInt32) &
              CUDA.shfl_sync(0xffffffff, fin, L2 % UInt32) &
              CUDA.shfl_sync(0xffffffff, fin, L3 % UInt32) &
              CUDA.shfl_sync(0xffffffff, fin, L4 % UInt32)) != Int32(0)
    return (ok_all ? rhs : 0.0f0), ok_all
end

@inline function _mega_gj4_step_df64(a1::RWC.FloatFloat, a2::RWC.FloatFloat, a3::RWC.FloatFloat,
                                     a4::RWC.FloatFloat, rhs::RWC.FloatFloat,
                                     Lp::Int32, p::Int32, sub::Int32, ok::Bool)
    p1 = RWC.shfl_ff(a1, Lp); p2 = RWC.shfl_ff(a2, Lp)
    p3 = RWC.shfl_ff(a3, Lp); p4 = RWC.shfl_ff(a4, Lp)
    pr = RWC.shfl_ff(rhs, Lp)
    piv = p == Int32(1) ? p1 : (p == Int32(2) ? p2 : (p == Int32(3) ? p3 : p4))
    rn2 = fma(p1.hi, p1.hi, fma(p2.hi, p2.hi, fma(p3.hi, p3.hi, p4.hi * p4.hi)))
    ok_p = ok & isfinite(piv.hi) & (piv.hi * piv.hi > 1.0f-18 * rn2)
    ip = ok_p ? inv(piv) : RWC.FloatFloat(0.0f0, 0.0f0)
    if sub == p
        return a1 * ip, a2 * ip, a3 * ip, a4 * ip, rhs * ip, ok_p
    else
        col = p == Int32(1) ? a1 : (p == Int32(2) ? a2 : (p == Int32(3) ? a3 : a4))
        fac = col * ip
        return a1 - fac * p1, a2 - fac * p2, a3 - fac * p3, a4 - fac * p4, rhs - fac * pr, ok_p
    end
end

@inline function _mega_warp_solve4_df64(a1::RWC.FloatFloat, a2::RWC.FloatFloat, a3::RWC.FloatFloat,
                                        a4::RWC.FloatFloat, rhs::RWC.FloatFloat,
                                        L1::Int32, L2::Int32, L3::Int32, L4::Int32, sub::Int32)
    a1, a2, a3, a4, rhs, ok = _mega_gj4_step_df64(a1, a2, a3, a4, rhs, L1, Int32(1), sub, true)
    a1, a2, a3, a4, rhs, ok = _mega_gj4_step_df64(a1, a2, a3, a4, rhs, L2, Int32(2), sub, ok)
    a1, a2, a3, a4, rhs, ok = _mega_gj4_step_df64(a1, a2, a3, a4, rhs, L3, Int32(3), sub, ok)
    a1, a2, a3, a4, rhs, ok = _mega_gj4_step_df64(a1, a2, a3, a4, rhs, L4, Int32(4), sub, ok)
    fin = Int32(ok & isfinite(rhs.hi))
    ok_all = (CUDA.shfl_sync(0xffffffff, fin, L1 % UInt32) &
              CUDA.shfl_sync(0xffffffff, fin, L2 % UInt32) &
              CUDA.shfl_sync(0xffffffff, fin, L3 % UInt32) &
              CUDA.shfl_sync(0xffffffff, fin, L4 % UInt32)) != Int32(0)
    z = RWC.FloatFloat(0.0f0, 0.0f0)
    return (ok_all ? rhs : z), ok_all
end

@inline function _mega_warp_rattle4(ux0::Float32, uy0::Float32, uz0::Float32,
                                    bx::Float32, by::Float32, bz::Float32,
                                    b1x::Float32, b1y::Float32, b1z::Float32,
                                    b2x::Float32, b2y::Float32, b2z::Float32,
                                    b3x::Float32, b3y::Float32, b3z::Float32,
                                    b4x::Float32, b4y::Float32, b4z::Float32,
                                    wc::Float32, w_my::Float32,
                                    m1::Float32, m2::Float32, m3::Float32, m4::Float32,
                                    sub::Int32, L0::Int32, L1::Int32, L2::Int32, L3::Int32, L4::Int32)
    u0 = L0 % UInt32
    ucx = CUDA.shfl_sync(0xffffffff, ux0, u0); ucy = CUDA.shfl_sync(0xffffffff, uy0, u0); ucz = CUDA.shfl_sync(0xffffffff, uz0, u0)
    rhs = -fma(bx, ucx - ux0, fma(by, ucy - uy0, bz * (ucz - uz0)))
    mu, ok_r = _mega_warp_solve4(m1, m2, m3, m4, rhs, L1, L2, L3, L4, sub)
    mu1 = CUDA.shfl_sync(0xffffffff, mu, L1 % UInt32); mu2 = CUDA.shfl_sync(0xffffffff, mu, L2 % UInt32)
    mu3 = CUDA.shfl_sync(0xffffffff, mu, L3 % UInt32); mu4 = CUDA.shfl_sync(0xffffffff, mu, L4 % UInt32)
    ux = sub == Int32(0) ? fma(wc, fma(mu4, b4x, fma(mu3, b3x, fma(mu2, b2x, mu1 * b1x))), ux0) : fma(-(w_my * mu), bx, ux0)
    uy = sub == Int32(0) ? fma(wc, fma(mu4, b4y, fma(mu3, b3y, fma(mu2, b2y, mu1 * b1y))), uy0) : fma(-(w_my * mu), by, uy0)
    uz = sub == Int32(0) ? fma(wc, fma(mu4, b4z, fma(mu3, b3z, fma(mu2, b2z, mu1 * b1z))), uz0) : fma(-(w_my * mu), bz, uz0)
    return ux, uy, uz, ok_r
end

@inline function _mega_warp_rattle4_df64(ux0::RWC.FloatFloat, uy0::RWC.FloatFloat, uz0::RWC.FloatFloat,
                                         bx::RWC.FloatFloat, by::RWC.FloatFloat, bz::RWC.FloatFloat,
                                         b1x::RWC.FloatFloat, b1y::RWC.FloatFloat, b1z::RWC.FloatFloat,
                                         b2x::RWC.FloatFloat, b2y::RWC.FloatFloat, b2z::RWC.FloatFloat,
                                         b3x::RWC.FloatFloat, b3y::RWC.FloatFloat, b3z::RWC.FloatFloat,
                                         b4x::RWC.FloatFloat, b4y::RWC.FloatFloat, b4z::RWC.FloatFloat,
                                         wc::RWC.FloatFloat, w_my::RWC.FloatFloat,
                                         m1::RWC.FloatFloat, m2::RWC.FloatFloat, m3::RWC.FloatFloat, m4::RWC.FloatFloat,
                                         sub::Int32, L0::Int32, L1::Int32, L2::Int32, L3::Int32, L4::Int32)
    ucx = RWC.shfl_ff(ux0, L0); ucy = RWC.shfl_ff(uy0, L0); ucz = RWC.shfl_ff(uz0, L0)
    rhs = -(bx * (ucx - ux0) + by * (ucy - uy0) + bz * (ucz - uz0))
    mu, ok_r = _mega_warp_solve4_df64(m1, m2, m3, m4, rhs, L1, L2, L3, L4, sub)
    mu1 = RWC.shfl_ff(mu, L1); mu2 = RWC.shfl_ff(mu, L2)
    mu3 = RWC.shfl_ff(mu, L3); mu4 = RWC.shfl_ff(mu, L4)
    if sub == Int32(0)
        ux = ux0 + wc * (mu1 * b1x + mu2 * b2x + mu3 * b3x + mu4 * b4x)
        uy = uy0 + wc * (mu1 * b1y + mu2 * b2y + mu3 * b3y + mu4 * b4y)
        uz = uz0 + wc * (mu1 * b1z + mu2 * b2z + mu3 * b3z + mu4 * b4z)
    else
        wm = w_my * mu
        ux = ux0 - wm * bx; uy = uy0 - wm * by; uz = uz0 - wm * bz
    end
    return ux, uy, uz, ok_r
end

@inline function _mega_load_sbox_step!(sbox, s_step, geom, state, tid::Int32)
    T = eltype(sbox)
    @inbounds begin
        if tid < Int32(3)
            b = Definitions.box_lengths(geom, Val(3))
            L = tid == Int32(0) ? T(b[1]) : (tid == Int32(1) ? T(b[2]) : T(b[3]))
            sbox[tid + Int32(1)] = L
            sbox[tid + Int32(4)] = inv(L)
        end
        tid == Int32(0) && (s_step[1] = state[NL.DN_STEP] % UInt64)
    end
    sync_threads()
    return nothing
end

@inline function _mega_baoab_water_warp!(
    state, w_atoms, w_status, sc_df, wdf, r, v, f_ro, unwrap, sbox, step::UInt64,
    ctrl, lcfg, list_pack, warp_global::Int32, lane::Int32,
    ::Val{UNWRAP}, ::Val{FIXED}, ::Val{UNIF_BATH}, ::Val{PACK_POSQ}, ::Val{CHARGED}, ::Val{DF64}
) where {UNWRAP,FIXED,UNIF_BATH,PACK_POSQ,CHARGED,DF64}
    T = eltype(r[1]); MIXED = (T === Float64)
    rx, ry, rz = r; vx, vy, vz = v
    atoms_c = CUDA.Const(w_atoms)
    _, _, dtT, dt_df, h_df, inv_dt_df, inv_dt32 = ctrl
    noise_c = CUDA.Const(lcfg[1]); c_arr_c = CUDA.Const(lcfg[2]); rr_arr_c = CUDA.Const(lcfg[3])
    tags = lcfg[4]; seed = lcfg[5]
    _, ref0, pref0, posq_cfg, tb2, tp2 = list_pack
    nw = length(atoms_c) % Int32
    rb = 0.0f0; rp = 0.0f0; bad = false
    @inbounds begin
        active = lane < Int32(30)
        w_in_warp = active ? ((lane * Int32(11)) >> Int32(5)) : Int32(0)
        sub = active ? (lane - Int32(3) * w_in_warp) : Int32(0)
        L0 = Int32(3) * w_in_warp + Int32(1)
        w = warp_global * Int32(10) + w_in_warp + Int32(1)
        valid = active & (w <= nw)
        j = Int32(1); s0_j = _rw_init_slot(f_ro)
        rx_j = zero(T); ry_j = zero(T); rz_j = zero(T)
        vx_j = zero(T); vy_j = zero(T); vz_j = zero(T)
        fx_j = 0.0f0; fy_j = 0.0f0; fz_j = 0.0f0
        if valid
            ids = atoms_c[w]
            j = sub == Int32(0) ? ids[1] : (sub == Int32(1) ? ids[2] : ids[3])
            rx_j = rx[j]; ry_j = ry[j]; rz_j = rz[j]
            vx_j = vx[j]; vy_j = vy[j]; vz_j = vz[j]
            fx_j, fy_j, fz_j, s0_j = _rw_load_force_slot!(Float32, f_ro, j, Val(false))
        end
        Lx = sbox[1]; Ly = sbox[2]; Lz = sbox[3]; iLx = sbox[4]; iLy = sbox[5]; iLz = sbox[6]
        id = valid ? _noise_id(tags, j) : Int32(1)
        xi = philox_normals(Float32, Val(3), seed, step, id, UInt32(0))
        if MIXED
            ox = RWC.shfl_f64(rx_j, L0); oy = RWC.shfl_f64(ry_j, L0); oz = RWC.shfl_f64(rz_j, L0)
            oldx = _rw_local_old_mixed(rx_j, ox, Lx, iLx, sub)
            oldy = _rw_local_old_mixed(ry_j, oy, Ly, iLy, sub)
            oldz = _rw_local_old_mixed(rz_j, oz, Lz, iLz, sub)
            vx_ff = RWC.FloatFloat(vx_j); vy_ff = RWC.FloatFloat(vy_j); vz_ff = RWC.FloatFloat(vz_j)
            w_my = sub == Int32(0) ? sc_df.wO : sc_df.wH
            dw_ff = dt_df * w_my
            if UNIF_BATH
                s_my = sub == Int32(0) ? wdf.sO : wdf.sH
                c_my = sub == Int32(0) ? wdf.cO : wdf.cH
                rr_my = sub == Int32(0) ? wdf.rrO : wdf.rrH
            else
                s_my = valid ? RWC.FloatFloat(Float64(noise_c[j])) : RWC.FloatFloat(0.0f0, 0.0f0)
                c_my = valid ? RWC.FloatFloat(Float64(c_arr_c[j])) : RWC.FloatFloat(1.0f0, 0.0f0)
                rr_my = valid ? RWC.FloatFloat(Float64(rr_arr_c[j])) : RWC.FloatFloat(0.0f0, 0.0f0)
            end
            # Keep bond vectors local to RATTLE block so dax..daz die before SETTLE (saves 6+ regs)
            v1x, v1y, v1z, v2x, v2y, v2z, ok_r = let
                dax, day, daz = RWC.rattle_water_warp_df64_bonds(oldx, oldy, oldz, sub, L0)
                u1, u2, u3, ok1 = RWC.rattle_water_warp_df64_d(dax, day, daz,
                    vx_ff + dw_ff * fx_j, vy_ff + dw_ff * fy_j, vz_ff + dw_ff * fz_j, sc_df, sub, L0)
                r1, r2, r3, ok2 = RWC.rattle_water_warp_df64_d(dax, day, daz,
                    c_my * u1 + (rr_my * s_my) * xi[1],
                    c_my * u2 + (rr_my * s_my) * xi[2],
                    c_my * u3 + (rr_my * s_my) * xi[3], sc_df, sub, L0)
                u1, u2, u3, r1, r2, r3, (ok1 & ok2)
            end
            p1_raw, p2_raw, p3_raw, du1, du2, du3, dxx, dxy, dxz, ok_s = _rw_settle_baoab_step_mixed(
                ox, oy, oz, oldx, oldy, oldz, v1x, v1y, v1z, v2x, v2y, v2z, h_df, sc_df, sub, L0)
            ok = ok_r & ok_s
            if valid
                if sub == Int32(0)
                    w_status[w] = ok ? Int32(0) : (ok_r ? Int32(1) : Int32(2))
                    ok || _rw_latch!(state)
                end
                if ok
                    p1 = _rw_wrap_box_fast64(p1_raw, Lx, iLx); p2 = _rw_wrap_box_fast64(p2_raw, Ly, iLy); p3 = _rw_wrap_box_fast64(p3_raw, Lz, iLz)
                    rx[j] = p1; ry[j] = p2; rz[j] = p3
                    nvx = v2x + dxx * inv_dt_df; nvy = v2y + dxy * inv_dt_df; nvz = v2z + dxz * inv_dt_df
                    vx[j] = Float64(nvx.hi) + Float64(nvx.lo); vy[j] = Float64(nvy.hi) + Float64(nvy.lo); vz[j] = Float64(nvz.hi) + Float64(nvz.lo)
                    _rw_pack_posq_s0!(posq_cfg, j, s0_j, Float32(p1), Float32(p2), Float32(p3),
                        Float32(Lx), Float32(Ly), Float32(Lz), Float32(iLx), Float32(iLy), Float32(iLz), Val(PACK_POSQ), Val(CHARGED))
                    if UNWRAP
                        TU = eltype(unwrap[1])
                        unwrap[1][j] += TU(du1); unwrap[2][j] += TU(du2); unwrap[3][j] += TU(du3)
                    end
                    if FIXED
                        bad = !(isfinite(p1) & isfinite(p2) & isfinite(p3))
                    else
                        rx0, ry0, rz0 = CUDA.Const(ref0[1]), CUDA.Const(ref0[2]), CUDA.Const(ref0[3])
                        px0, py0, pz0 = CUDA.Const(pref0[1]), CUDA.Const(pref0[2]), CUDA.Const(pref0[3])
                        dx = ClusterPairs._mic(p1 - rx0[j], Lx); dy = ClusterPairs._mic(p2 - ry0[j], Ly); dz = ClusterPairs._mic(p3 - rz0[j], Lz)
                        rt = ClusterPairs._ratio(dx*dx + dy*dy + dz*dz, tb2); rb = max(rb, isfinite(rt) ? Float32(rt) : Inf32)
                        dx = ClusterPairs._mic(p1 - px0[j], Lx); dy = ClusterPairs._mic(p2 - py0[j], Ly); dz = ClusterPairs._mic(p3 - pz0[j], Lz)
                        rp = max(rp, Float32(ClusterPairs._ratio(dx*dx + dy*dy + dz*dz, tp2)))
                    end
                end
            end
        else
            uL0 = L0 % UInt32
            ox = CUDA.shfl_sync(0xffffffff, rx_j, uL0); oy = CUDA.shfl_sync(0xffffffff, ry_j, uL0); oz = CUDA.shfl_sync(0xffffffff, rz_j, uL0)
            oldx = _rw_local_old(rx_j, ox, Lx, iLx, sub, Val(DF64))
            oldy = _rw_local_old(ry_j, oy, Ly, iLy, sub, Val(DF64))
            oldz = _rw_local_old(rz_j, oz, Lz, iLz, sub, Val(DF64))
            dw32 = Float32(dtT) * (sub == Int32(0) ? sc_df.wO.hi : sc_df.wH.hi)
            if UNIF_BATH
                s_my = sub == Int32(0) ? wdf.sO : wdf.sH
                c_my = sub == Int32(0) ? wdf.cO : wdf.cH
                rr_my = sub == Int32(0) ? wdf.rrO : wdf.rrH
            else
                s_my = valid ? Float32(noise_c[j]) : 0.0f0
                c_my = valid ? Float32(c_arr_c[j]) : 1.0f0
                rr_my = valid ? Float32(rr_arr_c[j]) : 0.0f0
            end
            v1x, v1y, v1z, v2x, v2y, v2z, ok_r = let
                dax, day, daz = RWC.rattle_water_warp_f32_bonds(Float32(oldx), Float32(oldy), Float32(oldz), sub, L0)
                u1, u2, u3, ok1 = RWC.rattle_water_warp_f32_d(dax, day, daz,
                    muladd(dw32, fx_j, vx_j), muladd(dw32, fy_j, vy_j), muladd(dw32, fz_j, vz_j), sc_df, sub, L0)
                r1, r2, r3, ok2 = RWC.rattle_water_warp_f32_d(dax, day, daz,
                    fma(c_my, u1, (rr_my * s_my) * xi[1]),
                    fma(c_my, u2, (rr_my * s_my) * xi[2]),
                    fma(c_my, u3, (rr_my * s_my) * xi[3]), sc_df, sub, L0)
                u1, u2, u3, r1, r2, r3, (ok1 & ok2)
            end
            p1_raw, p2_raw, p3_raw, du1, du2, du3, dxx, dxy, dxz, ok_s = _rw_settle_baoab_step(
                ox, oy, oz, oldx, oldy, oldz, v1x, v1y, v1z, v2x, v2y, v2z, h_df, Float32(dtT), sc_df, sub, L0, Val(DF64))
            ok = ok_r & ok_s
            if valid
                if sub == Int32(0)
                    w_status[w] = ok ? Int32(0) : (ok_r ? Int32(1) : Int32(2))
                    ok || _rw_latch!(state)
                end
                if ok
                    p1 = _rw_wrap_box(p1_raw, Lx, iLx); p2 = _rw_wrap_box(p2_raw, Ly, iLy); p3 = _rw_wrap_box(p3_raw, Lz, iLz)
                    rx[j] = p1; ry[j] = p2; rz[j] = p3
                    vx[j] = fma(dxx, inv_dt32, v2x); vy[j] = fma(dxy, inv_dt32, v2y); vz[j] = fma(dxz, inv_dt32, v2z)
                    _rw_pack_posq_s0!(posq_cfg, j, s0_j, p1, p2, p3, Lx, Ly, Lz, iLx, iLy, iLz, Val(PACK_POSQ), Val(CHARGED))
                    if UNWRAP
                        unwrap[1][j] += du1; unwrap[2][j] += du2; unwrap[3][j] += du3
                    end
                    if FIXED
                        bad = !(isfinite(p1) & isfinite(p2) & isfinite(p3))
                    else
                        rx0, ry0, rz0 = CUDA.Const(ref0[1]), CUDA.Const(ref0[2]), CUDA.Const(ref0[3])
                        px0, py0, pz0 = CUDA.Const(pref0[1]), CUDA.Const(pref0[2]), CUDA.Const(pref0[3])
                        dx = ClusterPairs._mic(p1 - rx0[j], Lx); dy = ClusterPairs._mic(p2 - ry0[j], Ly); dz = ClusterPairs._mic(p3 - rz0[j], Lz)
                        rt = ClusterPairs._ratio(dx*dx + dy*dy + dz*dz, tb2); rb = max(rb, isfinite(rt) ? Float32(rt) : Inf32)
                        dx = ClusterPairs._mic(p1 - px0[j], Lx); dy = ClusterPairs._mic(p2 - py0[j], Ly); dz = ClusterPairs._mic(p3 - pz0[j], Lz)
                        rp = max(rp, Float32(ClusterPairs._ratio(dx*dx + dy*dy + dz*dz, tp2)))
                    end
                end
            end
        end
    end
    return rb, rp, bad
end

