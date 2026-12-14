# Included in ParticleDynamics.DeviceEngine (from DF64Math.jl).
# Universal DF64 (`FP32`-ALU `FloatFloat`) helpers for true mixed precision
# (`Tr = Float64`, `Tf = Float32`): exact 53-bit Float64 coordinate reconstruction,
# full 48-bit FloatFloat velocity & hoisted-Gram RATTLE projectors, and fast-SFU
# Float32 Philox noise promotion (zero FP64 transcendentals / div / sqrt).

struct WaterBaoabMixedDF64
    uniform::Bool
    gO::RWC.FloatFloat; sO::RWC.FloatFloat; cO::RWC.FloatFloat; rrO::RWC.FloatFloat
    gH::RWC.FloatFloat; sH::RWC.FloatFloat; cH::RWC.FloatFloat; rrH::RWC.FloatFloat
end

@inline function _make_water_baoab_mixed_df64(wc::WaterBaoabConsts)
    return WaterBaoabMixedDF64(
        wc.uniform,
        RWC.FloatFloat(wc.gO), RWC.FloatFloat(wc.sO), RWC.FloatFloat(wc.cO), RWC.FloatFloat(wc.rrO),
        RWC.FloatFloat(wc.gH), RWC.FloatFloat(wc.sH), RWC.FloatFloat(wc.cH), RWC.FloatFloat(wc.rrH),
    )
end

# Branch-skipping 53-bit exact Float64 box wrap: avoids FP64 multiply+round for ~99.9% of atoms.
@inline function _rw_wrap_box_fast64(p::Float64, L::Float64, invL::Float64)
    h = 0.5 * L
    (-h <= p && p < h) && return p
    return _rw_wrap_box(p, L, invL)
end

@inline function _rw_load_sbox_f64!(sbox, geom, tid::Int32)
    @inbounds if tid < Int32(3)
        b = Definitions.box_lengths(geom, Val(3))
        L = tid == Int32(0) ? Float64(b[1]) : (tid == Int32(1) ? Float64(b[2]) : Float64(b[3]))
        sbox[tid + Int32(1)] = L
        sbox[tid + Int32(4)] = inv(L)
    end
    sync_threads()
    return nothing
end

# Race-free Stage-1 fixed32 overflow abort guard for fused interstep / kick_pending kernels.
# Checks `CL_ERR == CL_ERR_FIXED32_OVERFLOW` (8) strictly BEFORE mutating `r`, `v`, or `aux`.
@inline function _fc_has_stage1_overflow(fc)
    return _RW_CP_HAS_F32_ERR && ClusterPairs._fixed32_stage1_error(fc)
end

@inline function _rw_fc_abort_guard!(state, f::Tuple{Any,Any,Any,Any,Any,Val{M}}) where {M}
    fc = f[4]
    if _fc_has_stage1_overflow(fc)
        if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
            @inbounds if state[NL.DN_ERROR] == Int64(0)
                state[NL.DN_VALID] = Int64(0)
                state[NL.DN_ERROR] = NL.DN_CAPACITY_ERROR
                state[NL.DN_SECTION] = Int64(99)
            end
        end
        return true
    end
    return false
end
@inline _rw_fc_abort_guard!(state, ::NTuple{3,Any}) = false

@inline _rw_local_old_mixed(r::Float64, o::Float64, L::Float64, iL::Float64, sub::Int32) =
    sub == Int32(0) ? RWC.FloatFloat(0.0f0, 0.0f0) : RWC.mic_f64_to_ff(r, o, L, iL)

# Scalar-component FloatFloat loader avoiding LLVM `[2 x float]` / `[2 x i32]` allocas across branches.
@inline function _load_ff_pair(arr::CUDA.CuDeviceVector{RWC.FloatFloat,A}, idx::Integer) where {A}
    p = reinterpret(Core.LLVMPtr{Float32,A}, pointer(arr, idx))
    return unsafe_load(p, 1), unsafe_load(p, 2)
end
@inline function _load_ff_pair(arr::AbstractVector{RWC.FloatFloat}, idx::Integer)
    v = @inbounds arr[idx]
    return v.hi, v.lo
end
@inline function _load_ff_pair(arr::AbstractVector{Float32}, idx::Integer)
    return @inbounds(arr[idx]), 0.0f0
end

@inline function _rw_settle_vv_step_mixed(ox::Float64, oy::Float64, oz::Float64,
                                          oldx::RWC.FloatFloat, oldy::RWC.FloatFloat, oldz::RWC.FloatFloat,
                                          vhx::RWC.FloatFloat, vhy::RWC.FloatFloat, vhz::RWC.FloatFloat,
                                          dt_df::RWC.FloatFloat, sc_df::RWC.SettleDF64,
                                          sub::Int32, L0::Int32)
    tx = oldx + dt_df * vhx
    ty = oldy + dt_df * vhy
    tz = oldz + dt_df * vhz
    nx, ny, nz, dxx, dxy, dxz, ok = RWC.settle_water_warp_df64_s(
        oldx, oldy, oldz, tx, ty, tz, sc_df, sub, L0, Val(true))
    p1 = RWC.ff_add_f64(ox, nx); p2 = RWC.ff_add_f64(oy, ny); p3 = RWC.ff_add_f64(oz, nz)
    du1 = Float64(nx - oldx); du2 = Float64(ny - oldy); du3 = Float64(nz - oldz)
    return p1, p2, p3, du1, du2, du3, dxx, dxy, dxz, ok
end

@inline function _rw_settle_baoab_step_mixed(ox::Float64, oy::Float64, oz::Float64,
                                             oldx::RWC.FloatFloat, oldy::RWC.FloatFloat, oldz::RWC.FloatFloat,
                                             v1x::RWC.FloatFloat, v1y::RWC.FloatFloat, v1z::RWC.FloatFloat,
                                             v2x::RWC.FloatFloat, v2y::RWC.FloatFloat, v2z::RWC.FloatFloat,
                                             h_df::RWC.FloatFloat, sc_df::RWC.SettleDF64,
                                             sub::Int32, L0::Int32)
    tx = oldx + h_df * (v1x + v2x)
    ty = oldy + h_df * (v1y + v2y)
    tz = oldz + h_df * (v1z + v2z)
    nx, ny, nz, dxx, dxy, dxz, ok = RWC.settle_water_warp_df64_s(
        oldx, oldy, oldz, tx, ty, tz, sc_df, sub, L0, Val(true))
    p1 = RWC.ff_add_f64(ox, nx); p2 = RWC.ff_add_f64(oy, ny); p3 = RWC.ff_add_f64(oz, nz)
    du1 = Float64(nx - oldx); du2 = Float64(ny - oldy); du3 = Float64(nz - oldz)
    return p1, p2, p3, du1, du2, du3, dxx, dxy, dxz, ok
end

# ---- Full 48-bit FloatFloat hoisted Gram inverses & RATTLE for `:mixed` stars ----

@inline function _cc_warp_rattle1_mixed_df64(ux0::RWC.FloatFloat, uy0::RWC.FloatFloat, uz0::RWC.FloatFloat,
                                             bx::RWC.FloatFloat, by::RWC.FloatFloat, bz::RWC.FloatFloat,
                                             wc::RWC.FloatFloat, w_my::RWC.FloatFloat,
                                             inv_denom::RWC.FloatFloat, ok1::Bool,
                                             sub::Int32, L0::Int32, L1::Int32)
    ucx, ucy, ucz = RWC.shfl_ff3(ux0, uy0, uz0, L0)
    rhs1 = -RWC.ff_dot3(bx, by, bz, ucx - ux0, ucy - uy0, ucz - uz0)
    z = RWC.FloatFloat(0.0f0, 0.0f0)
    mu1 = ok1 ? (rhs1 * inv_denom) : z
    ok_r = CUDA.shfl_sync(0xffffffff, Int32(ok1 & isfinite(mu1)), L1 % UInt32) != Int32(0)
    mbx = mu1 * bx; mby = mu1 * by; mbz = mu1 * bz
    mb1x, mb1y, mb1z = RWC.shfl_ff3(mbx, mby, mbz, L1)
    ux = sub == Int32(0) ? (ux0 + wc * mb1x) : (ux0 - w_my * mbx)
    uy = sub == Int32(0) ? (uy0 + wc * mb1y) : (uy0 - w_my * mby)
    uz = sub == Int32(0) ? (uz0 + wc * mb1z) : (uz0 - w_my * mbz)
    return ux, uy, uz, ok_r
end

@inline function _cc_ff_inv_gram2(a11::RWC.FloatFloat, a12::RWC.FloatFloat, a22::RWC.FloatFloat)
    det = RWC.ff_mul_sub2(a11, a22, a12, a12)
    n1 = RWC.ff_mul_add2(a11, a11, a12, a12)
    n2 = RWC.ff_mul_add2(a12, a12, a22, a22)
    scale2 = n1 * n2
    ok = _cc_ff_det_ok(det, scale2)
    z = RWC.FloatFloat(0.0f0, 0.0f0)
    invdet = ok ? inv(det) : z
    return a22 * invdet, -(a12 * invdet), a11 * invdet, ok
end

@inline function _cc_warp_rattle2_invg_df64(ux0::RWC.FloatFloat, uy0::RWC.FloatFloat, uz0::RWC.FloatFloat,
                                            bx::RWC.FloatFloat, by::RWC.FloatFloat, bz::RWC.FloatFloat,
                                            wc::RWC.FloatFloat, w_my::RWC.FloatFloat,
                                            g11::RWC.FloatFloat, g12::RWC.FloatFloat, g22::RWC.FloatFloat,
                                            ok_g::Bool, sub::Int32, L0::Int32, L1::Int32, L2::Int32)
    ucx, ucy, ucz = RWC.shfl_ff3(ux0, uy0, uz0, L0)
    rhs_r = -RWC.ff_dot3(bx, by, bz, ucx - ux0, ucy - uy0, ucz - uz0)
    r1 = RWC.shfl_ff(rhs_r, L1); r2 = RWC.shfl_ff(rhs_r, L2)
    z = RWC.FloatFloat(0.0f0, 0.0f0)
    mu1 = ok_g ? RWC.ff_mul_add2(g11, r1, g12, r2) : z
    mu2 = ok_g ? RWC.ff_mul_add2(g12, r1, g22, r2) : z
    ok_r = ok_g & isfinite(mu1) & isfinite(mu2)
    mu_my = sub == Int32(1) ? mu1 : mu2
    mbx = mu_my * bx; mby = mu_my * by; mbz = mu_my * bz
    smx = RWC.shfl_ff(mbx, L1) + RWC.shfl_ff(mbx, L2)
    smy = RWC.shfl_ff(mby, L1) + RWC.shfl_ff(mby, L2)
    smz = RWC.shfl_ff(mbz, L1) + RWC.shfl_ff(mbz, L2)
    ux = sub == Int32(0) ? (ux0 + wc * smx) : (ux0 - w_my * mbx)
    uy = sub == Int32(0) ? (uy0 + wc * smy) : (uy0 - w_my * mby)
    uz = sub == Int32(0) ? (uz0 + wc * smz) : (uz0 - w_my * mbz)
    return ux, uy, uz, ok_r
end

@inline function _cc_warp_inv_gram3_df64(m1::RWC.FloatFloat, m2::RWC.FloatFloat, m3::RWC.FloatFloat,
                                         L1::Int32, L2::Int32, L3::Int32, sub::Int32)
    n_my = RWC.ff_dot3(m1, m2, m3, m1, m2, m3)
    scale2 = RWC.shfl_ff(n_my, L1) * RWC.shfl_ff(n_my, L2) * RWC.shfl_ff(n_my, L3)
    a11, a12, a13 = RWC.shfl_ff3(m1, m2, m3, L1)
    a21, a22, a23 = RWC.shfl_ff3(m1, m2, m3, L2)
    a31, a32, a33 = RWC.shfl_ff3(m1, m2, m3, L3)
    c23_1 = RWC.ff_mul_sub2(a22, a33, a32, a23)
    c23_2 = RWC.ff_mul_sub2(a32, a13, a12, a33)
    c23_3 = RWC.ff_mul_sub2(a12, a23, a22, a13)
    det = RWC.ff_dot3(a11, a21, a31, c23_1, c23_2, c23_3)
    ok = _cc_ff_det_ok(det, scale2)
    z = RWC.FloatFloat(0.0f0, 0.0f0)
    invdet = ok ? inv(det) : z
    if sub == Int32(1)
        return c23_1 * invdet, c23_2 * invdet, c23_3 * invdet, ok
    elseif sub == Int32(2)
        c31_1 = RWC.ff_mul_sub2(a23, a31, a33, a21)
        c31_2 = RWC.ff_mul_sub2(a33, a11, a13, a31)
        c31_3 = RWC.ff_mul_sub2(a13, a21, a23, a11)
        return c31_1 * invdet, c31_2 * invdet, c31_3 * invdet, ok
    elseif sub == Int32(3)
        c12_1 = RWC.ff_mul_sub2(a21, a32, a31, a22)
        c12_2 = RWC.ff_mul_sub2(a31, a12, a11, a32)
        c12_3 = RWC.ff_mul_sub2(a11, a22, a21, a12)
        return c12_1 * invdet, c12_2 * invdet, c12_3 * invdet, ok
    else
        return z, z, z, ok
    end
end

@inline function _cc_warp_rattle3_invg_df64(ux0::RWC.FloatFloat, uy0::RWC.FloatFloat, uz0::RWC.FloatFloat,
                                            bx::RWC.FloatFloat, by::RWC.FloatFloat, bz::RWC.FloatFloat,
                                            wc::RWC.FloatFloat, w_my::RWC.FloatFloat,
                                            inv1::RWC.FloatFloat, inv2::RWC.FloatFloat, inv3::RWC.FloatFloat,
                                            ok_g::Bool, sub::Int32, L0::Int32, L1::Int32, L2::Int32, L3::Int32)
    ucx, ucy, ucz = RWC.shfl_ff3(ux0, uy0, uz0, L0)
    rhs_r = -RWC.ff_dot3(bx, by, bz, ucx - ux0, ucy - uy0, ucz - uz0)
    r1 = RWC.shfl_ff(rhs_r, L1); r2 = RWC.shfl_ff(rhs_r, L2); r3 = RWC.shfl_ff(rhs_r, L3)
    z = RWC.FloatFloat(0.0f0, 0.0f0)
    mu_my = ok_g ? RWC.ff_dot3(inv1, inv2, inv3, r1, r2, r3) : z
    ok_r = ok_g &
        (CUDA.shfl_sync(0xffffffff, Int32(isfinite(mu_my)), L1 % UInt32) != Int32(0)) &
        (CUDA.shfl_sync(0xffffffff, Int32(isfinite(mu_my)), L2 % UInt32) != Int32(0)) &
        (CUDA.shfl_sync(0xffffffff, Int32(isfinite(mu_my)), L3 % UInt32) != Int32(0))
    mbx = mu_my * bx; mby = mu_my * by; mbz = mu_my * bz
    smx = RWC.ff_sum3(RWC.shfl_ff(mbx, L1), RWC.shfl_ff(mbx, L2), RWC.shfl_ff(mbx, L3))
    smy = RWC.ff_sum3(RWC.shfl_ff(mby, L1), RWC.shfl_ff(mby, L2), RWC.shfl_ff(mby, L3))
    smz = RWC.ff_sum3(RWC.shfl_ff(mbz, L1), RWC.shfl_ff(mbz, L2), RWC.shfl_ff(mbz, L3))
    ux = sub == Int32(0) ? (ux0 + wc * smx) : (ux0 - w_my * mbx)
    uy = sub == Int32(0) ? (uy0 + wc * smy) : (uy0 - w_my * mby)
    uz = sub == Int32(0) ? (uz0 + wc * smz) : (uz0 - w_my * mbz)
    return ux, uy, uz, ok_r
end

@inline function _cc_warp_o_raw_mixed(v1x::RWC.FloatFloat, v1y::RWC.FloatFloat, v1z::RWC.FloatFloat,
                                      noise_c, c64_c, rr64_c, tags, seed::UInt64, step::UInt64,
                                      j::Int32, valid::Bool)
    id = valid ? _noise_id(tags, j) : Int32(1)
    xi = philox_normals(Float32, Val(3), seed, step, id, UInt32(0))
    @inbounds begin
        s_ff  = valid ? RWC.FloatFloat(noise_c[j]) : RWC.FloatFloat(0.0f0, 0.0f0)
        c_ff  = valid ? RWC.FloatFloat(c64_c[j])   : RWC.FloatFloat(1.0f0, 0.0f0)
        rr_ff = valid ? RWC.FloatFloat(rr64_c[j])  : RWC.FloatFloat(0.0f0, 0.0f0)
    end
    bt1 = s_ff * xi[1]; bt2 = s_ff * xi[2]; bt3 = s_ff * xi[3]
    return c_ff * v1x + rr_ff * bt1, c_ff * v1y + rr_ff * bt2, c_ff * v1z + rr_ff * bt3, bt1, bt2, bt3
end

@inline function _cc_warp_thermo_drift_mixed!(ohx::RWC.FloatFloat, ohy::RWC.FloatFloat, ohz::RWC.FloatFloat,
                                              v1x::RWC.FloatFloat, v1y::RWC.FloatFloat, v1z::RWC.FloatFloat,
                                              v2x::RWC.FloatFloat, v2y::RWC.FloatFloat, v2z::RWC.FloatFloat,
                                              fx_j::Float32, fy_j::Float32, fz_j::Float32,
                                              bt1::RWC.FloatFloat, bt2::RWC.FloatFloat, bt3::RWC.FloatFloat,
                                              du_b2::Float64, h_df::RWC.FloatFloat, inv_dt64::Float64,
                                              gamma_c, dq, dU, j::Int32, valid::Bool, ok_r::Bool, unwrap,
                                              ::Val{DO_B2}, ::Val{UNWRAP}, ::Val{TRACK}) where {DO_B2,UNWRAP,TRACK}
    if TRACK && valid && ok_r
        @inbounds begin
            Tf = eltype(dU)
            v1x64 = Float64(v1x); v1y64 = Float64(v1y); v1z64 = Float64(v1z)
            v2x64 = Float64(v2x); v2y64 = Float64(v2y); v2z64 = Float64(v2z)
            du_b1 = fma(v1x64, Float64(fx_j), fma(v1y64, Float64(fy_j), v1z64 * Float64(fz_j)))
            dU[j] = Tf(Float64(dU[j]) + (DO_B2 ? (du_b2 + du_b1) : du_b1))
            vb1 = 0.5 * (v1x64 + v2x64); vb2 = 0.5 * (v1y64 + v2y64); vb3 = 0.5 * (v1z64 + v2z64)
            vb2n = fma(vb1, vb1, fma(vb2, vb2, vb3 * vb3))
            vbb = fma(vb1, Float64(bt1), fma(vb2, Float64(bt2), vb3 * Float64(bt3)))
            dq[j] = Tf(Float64(dq[j]) + fma(-Float64(gamma_c[j]), vb2n, vbb * inv_dt64))
        end
    end
    dtx = h_df * (v1x + v2x)
    dty = h_df * (v1y + v2y)
    dtz = h_df * (v1z + v2z)
    if UNWRAP && valid && ok_r
        TU = eltype(unwrap[1])
        @inbounds begin
            unwrap[1][j] += TU(Float64(dtx))
            unwrap[2][j] += TU(Float64(dty))
            unwrap[3][j] += TU(Float64(dtz))
        end
    end
    return ohx + dtx, ohy + dty, ohz + dtz
end

@inline function _cc_warp_store_atom_mixed!(rx, ry, rz, vx, vy, vz, unwrap, ref0, pref0, posq_cfg,
                                            Lx::Float64, Ly::Float64, Lz::Float64,
                                            iLx::Float64, iLy::Float64, iLz::Float64,
                                            tb2::Float64, tp2::Float64, j::Int32, s0_j,
                                            ocx::Float64, ocy::Float64, ocz::Float64,
                                            xnx::RWC.FloatFloat, xny::RWC.FloatFloat, xnz::RWC.FloatFloat,
                                            trx::RWC.FloatFloat, try_::RWC.FloatFloat, trz::RWC.FloatFloat,
                                            v2x::RWC.FloatFloat, v2y::RWC.FloatFloat, v2z::RWC.FloatFloat,
                                            inv_dt_ff::RWC.FloatFloat,
                                            rb::Float32, rp::Float32, bad::Bool,
                                            ::Val{UNWRAP}, ::Val{FIXED}, ::Val{PACK_POSQ}, ::Val{CHARGED}) where {UNWRAP,FIXED,PACK_POSQ,CHARGED}
    dx = xnx - trx; dy = xny - try_; dz = xnz - trz
    p1 = _rw_wrap_box_fast64(RWC.ff_add_f64(ocx, xnx), Lx, iLx)
    p2 = _rw_wrap_box_fast64(RWC.ff_add_f64(ocy, xny), Ly, iLy)
    p3 = _rw_wrap_box_fast64(RWC.ff_add_f64(ocz, xnz), Lz, iLz)
    vnx = Float64(v2x + dx * inv_dt_ff)
    vny = Float64(v2y + dy * inv_dt_ff)
    vnz = Float64(v2z + dz * inv_dt_ff)
    @inbounds begin
        rx[j] = p1; ry[j] = p2; rz[j] = p3
        vx[j] = vnx; vy[j] = vny; vz[j] = vnz
        if PACK_POSQ
            _rw_pack_posq_s0!(posq_cfg, j, s0_j, Float32(p1), Float32(p2), Float32(p3),
                              Float32(Lx), Float32(Ly), Float32(Lz),
                              Float32(iLx), Float32(iLy), Float32(iLz), Val(true), Val(CHARGED))
        end
        if UNWRAP
            TU = eltype(unwrap[1])
            unwrap[1][j] += TU(Float64(dx)); unwrap[2][j] += TU(Float64(dy)); unwrap[3][j] += TU(Float64(dz))
        end
        if FIXED
            bad |= !(isfinite(p1) & isfinite(p2) & isfinite(p3))
        else
            rx0, ry0, rz0 = ref0; px0, py0, pz0 = pref0
            d1 = ClusterPairs._mic(p1 - rx0[j], Lx); d2 = ClusterPairs._mic(p2 - ry0[j], Ly); d3 = ClusterPairs._mic(p3 - rz0[j], Lz)
            rt = ClusterPairs._ratio(d1 * d1 + d2 * d2 + d3 * d3, tb2); rb = max(rb, isfinite(rt) ? Float32(rt) : Inf32)
            d1 = ClusterPairs._mic(p1 - px0[j], Lx); d2 = ClusterPairs._mic(p2 - py0[j], Ly); d3 = ClusterPairs._mic(p3 - pz0[j], Lz)
            rp = max(rp, Float32(ClusterPairs._ratio(d1 * d1 + d2 * d2 + d3 * d3, tp2)))
        end
    end
    return rb, rp, bad
end
