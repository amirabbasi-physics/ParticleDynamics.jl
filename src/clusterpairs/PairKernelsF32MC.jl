# =========================
#   Dedicated Lean F32 Direct-Space Kernels for NPT-MC (`f32shift_fast_scalar!` & `f32shift_energy_only!`)
# =========================
# Compile-time specialized for `VT=false`, `COUL=true`, `SAME_RC=true`, `SWM=0`,
# `LJK ∈ {LJ_UNIFORM, LJ_TABLE_SHARED}` (with `sljp2_scalar_ok == true` for `LJ_TABLE_SHARED`):
# 1. `_cluster_pair_kernel_f32shift_fast_scalar!`:
#    Interleaved forces + Float64 scalar energy (replaces heavy general `v3!` on MC energy steps).
# 2. `_cluster_pair_kernel_f32shift_energy_only!`:
#    Zero-force, zero-`fc`-atomic, zero-`f_i`-register scalar energy kernel (`maxregs=48`, 0 B spill)
#    for out-of-place zero-restore NPT-MC volume trials (~2.2x faster than `v3!`).

@inline function _f32_mc_eval_slow_en(r2::Float32, qi::Float32, qj::Float32, excluded::Bool,
                                      ti_off::Int32, tyj::Int32, s6i::Float32,
                                      c6m_u::Float32, c12m_u::Float32, esh_u::Float32, irc6::Float32,
                                      ljp2, ss6t, coul::CP, disp::DPL,
                                      ::Val{LJK}, ::Val{LJEXCL}, ::Val{DISP}, ::Val{SHIFT}) where {CP,DPL,LJK,LJEXCL,DISP,SHIFT}
    pos = r2 > 0.0f0
    rinv = pos ? _rsqrt_ftz(r2) : 0.0f0
    ir2 = rinv * rinv
    inr_c = r2 < coul.rc2
    inr_c_pos = pos & inr_c
    x_c = inr_c ? _f32_coul_x(coul, r2) : 0.0f0
    pe = inr_c ? poly_eval(coul, coul.pe, x_c, Val(false)) : 0.0f0
    ex = ifelse(excluded, ifelse(inr_c, pe, ifelse(coul.has_mesh & pos, -rinv, 0.0f0)),
                ifelse(inr_c_pos, rinv + pe - coul.eshift, 0.0f0))
    en = (qi * qj) * ex
    if (ti_off >= Int32(0)) & (tyj != Int32(0))
        exl = LJEXCL & excluded
        if DISP
            if LJK == LJ_UNIFORM
                c6 = c6m_u; c12_raw = c12m_u; esh = esh_u; c6m = c6m_u
            else
                p6, p12 = _read_sljp2(ljp2, ti_off + tyj)
                c6 = p6; c12_raw = p12 * (1.0f0 / 12.0f0)
                esh = c12_raw * irc6 * irc6
                c6m = s6i * (@inbounds ss6t[tyj])
            end
            use = inr_c_pos & !exl
            if (c6m != 0.0f0) | (c12_raw != 0.0f0) | (c6 != 0.0f0)
                ir6 = ir2 * ir2 * ir2
                pe6 = inr_c ? poly_eval(disp, disp.pe, x_c, Val(false)) : 0.0f0
                en += ifelse(use, c12_raw * ir6 * ir6 - esh, 0.0f0)
                en += ifelse(exl, ifelse(inr_c, c6m * pe6, ifelse(pos, c6m * ir6, 0.0f0)),
                             ifelse(inr_c_pos, -c6m * (ir6 - pe6), 0.0f0))
                if LJK != LJ_UNIFORM && use
                    dc6 = c6 - c6m
                    if abs(dc6) > 5.0f-7 * c6m
                        t = clamp((r2 * rinv - disp.rsw) * disp.inv_dw, 0.0f0, 1.0f0)
                        t2 = t * t
                        sw = 1.0f0 + (t2 * t) * muladd(t, muladd(-6.0f0, t, 15.0f0), -10.0f0)
                        en += sw * (-dc6 * ir6)
                    end
                end
            end
        elseif !exl && inr_c_pos
            if LJK == LJ_UNIFORM
                c6_raw = c6m_u; c12_raw = c12m_u; esh = esh_u
            else
                p6, p12 = _read_sljp2(ljp2, ti_off + tyj)
                c6_raw = p6 * (1.0f0 / 6.0f0); c12_raw = p12 * (1.0f0 / 12.0f0)
                esh = SHIFT ? muladd(c12_raw, irc6, -c6_raw) * irc6 : 0.0f0
            end
            ir6 = ir2 * ir2 * ir2
            en += muladd(c12_raw, ir6, -c6_raw) * ir6 - esh
        end
    end
    return en
end

@inline function _f32_mc_eval_slow_fe(r2::Float32, qi::Float32, qj::Float32, excluded::Bool,
                                      ti_off::Int32, tyj::Int32, s6i::Float32,
                                      c6_u::Float32, c12_u::Float32, c6m_u::Float32, c12m_u::Float32,
                                      esh_u::Float32, irc6::Float32,
                                      ljp2, ss6t, coul::CP, disp::DPL,
                                      ::Val{LJK}, ::Val{LJEXCL}, ::Val{DISP}, ::Val{SHIFT}) where {CP,DPL,LJK,LJEXCL,DISP,SHIFT}
    pos = r2 > 0.0f0
    rinv = pos ? _rsqrt_ftz(r2) : 0.0f0
    ir2 = rinv * rinv
    inr_c = r2 < coul.rc2
    inr_c_pos = pos & inr_c
    x_c = inr_c ? _f32_coul_x(coul, r2) : 0.0f0
    pf = inr_c ? _f32_eval_coul_pf(coul, r2, x_c, Val(false)) : 0.0f0
    pe = inr_c ? poly_eval(coul, coul.pe, x_c, Val(false)) : 0.0f0
    r3 = rinv * ir2
    fx = ifelse(excluded, ifelse(inr_c, -pf, ifelse(coul.has_mesh & pos, -r3, 0.0f0)),
                ifelse(inr_c_pos, r3 - pf, 0.0f0))
    ex = ifelse(excluded, ifelse(inr_c, pe, ifelse(coul.has_mesh & pos, -rinv, 0.0f0)),
                ifelse(inr_c_pos, rinv + pe - coul.eshift, 0.0f0))
    cq = qi * qj
    f = cq * fx
    en = cq * ex
    if (ti_off >= Int32(0)) & (tyj != Int32(0))
        exl = LJEXCL & excluded
        if DISP
            if LJK == LJ_UNIFORM
                c6 = c6m_u; c12_p = c12_u; c12_raw = c12m_u; esh = esh_u; c6m = c6m_u
            else
                p6, p12 = _read_sljp2(ljp2, ti_off + tyj)
                c6 = p6; c12_p = p12; c12_raw = p12 * (1.0f0 / 12.0f0)
                esh = c12_raw * irc6 * irc6
                c6m = s6i * (@inbounds ss6t[tyj])
            end
            use = inr_c_pos & !exl
            if (c6m != 0.0f0) | (c12_raw != 0.0f0) | (c6 != 0.0f0)
                ir6 = ir2 * ir2 * ir2; ir8 = ir6 * ir2
                pf6 = inr_c ? _f32_eval_disp_pf(disp, r2, x_c, Val(true), Val(false)) : 0.0f0
                pe6 = inr_c ? poly_eval(disp, disp.pe, x_c, Val(false)) : 0.0f0
                f += ifelse(use, c12_p * ir6 * ir8, 0.0f0)
                f += ifelse(exl, ifelse(inr_c, c6m * pf6, ifelse(pos, 6.0f0 * c6m * ir8, 0.0f0)),
                            ifelse(inr_c_pos, -c6m * muladd(6.0f0, ir8, -pf6), 0.0f0))
                en += ifelse(use, c12_raw * ir6 * ir6 - esh, 0.0f0)
                en += ifelse(exl, ifelse(inr_c, c6m * pe6, ifelse(pos, c6m * ir6, 0.0f0)),
                             ifelse(inr_c_pos, -c6m * (ir6 - pe6), 0.0f0))
                if LJK != LJ_UNIFORM && use
                    dc6 = c6 - c6m
                    if abs(dc6) > 5.0f-7 * c6m
                        t = clamp((r2 * rinv - disp.rsw) * disp.inv_dw, 0.0f0, 1.0f0)
                        t2 = t * t; om = 1.0f0 - t
                        sw = 1.0f0 + (t2 * t) * muladd(t, muladd(-6.0f0, t, 15.0f0), -10.0f0)
                        dsw = -30.0f0 * t2 * om * om * disp.inv_dw
                        f += sw * (-6.0f0 * dc6 * ir8) - (dsw * rinv) * (-dc6 * ir6)
                        en += sw * (-dc6 * ir6)
                    end
                end
            end
        elseif !exl && inr_c_pos
            if LJK == LJ_UNIFORM
                p6 = c6_u; p12 = c12_u; c6_raw = c6m_u; c12_raw = c12m_u; esh = esh_u
            else
                p6, p12 = _read_sljp2(ljp2, ti_off + tyj)
                c6_raw = p6 * (1.0f0 / 6.0f0); c12_raw = p12 * (1.0f0 / 12.0f0)
                esh = SHIFT ? muladd(c12_raw, irc6, -c6_raw) * irc6 : 0.0f0
            end
            ir6 = ir2 * ir2 * ir2
            f = muladd(muladd(p12, ir6, -p6), ir6 * ir2, f)
            en += muladd(c12_raw, ir6, -c6_raw) * ir6 - esh
        end
    end
    return f, en
end

function _set_scalar_energy_kernel!(E_scalar, v::Float64)
    @inbounds E_scalar[1] = v
    return nothing
end

# ------------------------------------------------------------------------------
# 1. Zero-Force, Zero-`fc`-Atomic Energy-Only Kernel (`f32shift_energy_only!`)
# ------------------------------------------------------------------------------
function _cluster_pair_kernel_f32shift_energy_only!(E_scalar, posq, ts, s6, sci, cjl, m8, xid, masks, counts,
                                                    box::Union{NTuple{3,Float32},AbstractVector{Float32}},
                                                    ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, irc6::Float32,
                                                    coul::CP, disp::DPL, rp2::Float32,
                                                    ::Val{LJK}, ::Val{LJEXCL}, ::Val{DISP},
                                                    ::Val{SHIFT}) where {CP,DPL,LJK,LJEXCL,DISP,SHIFT}
    NWARP = (LJK == LJ_UNIFORM) ? 2 : 4
    S = blockIdx().y - Int32(1)
    part = blockIdx().x - Int32(1)
    @inbounds begin
        (S >= counts[CL_NS] || _list_invalid(counts)) && return
        e0 = sci[S + Int32(1)]
        eb = sci[S + Int32(2)]
    end
    tid = threadIdx().x - Int32(1)
    wid = tid >> Int32(5); lane = tid & Int32(31)
    ti = lane & Int32(7); tj_loc = lane >> Int32(3)
    if NWARP == 2
        wj = wid
        e = e0 + Int32(1) + part
        e > eb && return
    else
        wp = wid >> Int32(1); wj = wid & Int32(1)
        e_cta = e0 + Int32(1) + (part << Int32(1))
        e_cta > eb && return
        e = e_cta + wp
    end

    OFF_SXQ  = 0
    OFF_SSH  = 16 * SUPER
    OFF_STB  = OFF_SSH + 16 * 29
    OFF_SS6  = OFF_STB + (LJK == LJ_UNIFORM ? 0 : 4 * SUPER)
    OFF_SS6T = OFF_SS6 + ((DISP && LJK == LJ_TABLE_SHARED) ? 4 * SUPER : 0)
    TOTAL_U128 = cld(OFF_SS6T + ((DISP && LJK == LJ_TABLE_SHARED) ? 4 * 32 : 0), 16)

    smem = CuStaticSharedArray(UInt128, TOTAL_U128)
    sxq  = _smem_vec(smem, UInt128, OFF_SXQ, SUPER)
    ssh  = _smem_vec(smem, UInt128, OFF_SSH, 29)
    stb  = _smem_vec(smem, Int32, LJK == LJ_UNIFORM ? 0 : OFF_STB, LJK == LJ_UNIFORM ? 1 : SUPER)
    ss6  = _smem_vec(smem, Float32, (DISP && LJK == LJ_TABLE_SHARED) ? OFF_SS6 : 0,
                     (DISP && LJK == LJ_TABLE_SHARED) ? SUPER : 1)
    ss6t = _smem_vec(smem, Float32, (DISP && LJK == LJ_TABLE_SHARED) ? OFF_SS6T : 0,
                     (DISP && LJK == LJ_TABLE_SHARED) ? 32 : 1)

    ts = CUDA.Const(ts); s6 = CUDA.Const(s6); s6t = CUDA.Const(s6t)
    cjl = CUDA.Const(cjl); m8 = CUDA.Const(m8); masks = CUDA.Const(masks); xid = CUDA.Const(xid)

    i_lj_bits = UInt32(0)
    @inbounds begin
        if (NWARP == 2) || (tid < Int32(SUPER))
            a_loc = tid + Int32(1)
            a = S * Int32(SUPER) + a_loc
            pq = _ldg_v4f32(posq, a)
            _sts_v4f32!(sxq, a_loc, (pq[1], pq[2], pq[3], coul.C * pq[4]))
            if LJK != LJ_UNIFORM
                ty_a = ts[a]
                stb[a_loc] = ty_a != Int32(0) ? (ty_a - Int32(1)) * ntypes : Int32(-1)
                DISP && (ss6[a_loc] = s6[a])
            end
        elseif tid < Int32(SUPER + 29)
            k_sh = tid - Int32(SUPER)
            Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
            sv = k_sh < Int32(27) ? _shift_vec(k_sh, Lx, Ly, Lz) :
                 (k_sh == Int32(27) ? (0.0f0, 0.0f0, 0.0f0, 0.0f0) : (Lx, Ly, Lz, 0.0f0))
            _sts_v4f32!(ssh, k_sh + Int32(1), sv)
        end
        if NWARP == 2 && tid < Int32(29)
            Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
            sv = tid < Int32(27) ? _shift_vec(tid, Lx, Ly, Lz) :
                 (tid == Int32(27) ? (0.0f0, 0.0f0, 0.0f0, 0.0f0) : (Lx, Ly, Lz, 0.0f0))
            _sts_v4f32!(ssh, tid + Int32(1), sv)
        end
        if LJK == LJ_UNIFORM
            base_a = S * Int32(SUPER) + ti + Int32(1)
            Base.Cartesian.@nexprs 8 c -> begin
                if ts[base_a + Int32((c - 1) * 8)] != Int32(0)
                    i_lj_bits |= (UInt32(1) << Int32(c - 1))
                end
            end
        elseif DISP && tid < ntypes
            ss6t[tid + Int32(1)] = s6t[tid + Int32(1)]
        end
    end
    sync_threads()
    c6m_u = lj_u[1]; c12m_u = lj_u[2]; esh_u = lj_u[4]; rc2 = coul.rc2; e_acc = 0.0

    @inbounds begin
        while e <= eb
            imask = UInt32(m8[Int32(2) * e - Int32(1) + wj])
            if imask != UInt32(0)
                ent = cjl[e]
                cj = Int32(ent >> Int32(6))
                sh_id = Int32((ent >> Int32(1)) & UInt32(31))
                js = cj * Int32(CLUSTER) + ((wj << Int32(2)) + tj_loc) + Int32(1)
                jpq = _ldg_v4f32(posq, js)
                tyj = ts[js]
                ij_lj = (LJK == LJ_UNIFORM && tyj != Int32(0)) ? i_lj_bits : UInt32(0)
                sm = _compute_slow_mask_f32(imask, ent, cj, sh_id, S, wj, lane, e, xid, masks)
                fmask = imask & (~sm)
                sh = _lds_v4f32(ssh, sh_id + Int32(1))
                xj = jpq[1] + sh[1]; yj = jpq[2] + sh[2]; zj = jpq[3] + sh[3]; qj = jpq[4]
                e_tile = 0.0f0

                if fmask != UInt32(0)
                    Base.Cartesian.@nexprs 8 c -> begin
                        if ((fmask >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                            ii = Int32((c - 1) * 8) + ti + Int32(1)
                            xi, yi, zi, qi = _lds_v4f32(sxq, ii)
                            dx = xi - xj; dy = yi - yj; dz = zi - zj
                            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                            if (r2 > 0.0f0) & (r2 < rc2)
                                rinv = _rsqrt_ftz(r2)
                                x_c = _f32_coul_x(coul, r2)
                                pe = poly_eval(coul, coul.pe, x_c, Val(false))
                                en = (qi * qj) * (rinv + pe - coul.eshift)
                                if LJK == LJ_UNIFORM
                                    if ((ij_lj >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                                        ir2 = rinv * rinv; ir6 = ir2 * ir2 * ir2
                                        if DISP
                                            pe6 = poly_eval(disp, disp.pe, x_c, Val(false))
                                            en += (c12m_u * ir6 * ir6 - esh_u) - c6m_u * (ir6 - pe6)
                                        else
                                            en += muladd(c12m_u, ir6, -c6m_u) * ir6 - esh_u
                                        end
                                    end
                                elseif tyj != Int32(0)
                                    ti_off = stb[ii]
                                    if ti_off >= Int32(0)
                                        ir2 = rinv * rinv; ir6 = ir2 * ir2 * ir2
                                        p6, p12 = _ldg_v2f32(ljp2, ti_off + tyj)
                                        if DISP
                                            c12_raw = p12 * (1.0f0 / 12.0f0)
                                            c6m = ss6[ii] * ss6t[tyj]
                                            pe6 = poly_eval(disp, disp.pe, x_c, Val(false))
                                            en += (c12_raw * ir6 * ir6 - c12_raw * irc6 * irc6) - c6m * (ir6 - pe6)
                                            dc6 = p6 - c6m
                                            if abs(dc6) > 5.0f-7 * c6m
                                                t = clamp((r2 * rinv - disp.rsw) * disp.inv_dw, 0.0f0, 1.0f0)
                                                t2 = t * t
                                                sw = 1.0f0 + (t2 * t) * muladd(t, muladd(-6.0f0, t, 15.0f0), -10.0f0)
                                                en += sw * (-dc6 * ir6)
                                            end
                                        else
                                            c6_raw = p6 * (1.0f0 / 6.0f0); c12_raw = p12 * (1.0f0 / 12.0f0)
                                            esh = SHIFT ? muladd(c12_raw, irc6, -c6_raw) * irc6 : 0.0f0
                                            en += muladd(c12_raw, ir6, -c6_raw) * ir6 - esh
                                        end
                                    end
                                end
                                e_tile += en
                            end
                        end
                    end
                end

                if sm != UInt32(0)
                    hasx2 = (ent & UInt32(1)) != UInt32(0)
                    xb = hasx2 ? (xid[e] - Int32(1)) * Int32(8) : Int32(0)
                    S8 = S * Int32(8)
                    tj_s = (wj << Int32(2)) + tj_loc
                    sm_u = sm
                    while sm_u != UInt32(0)
                        c0 = unsafe_trunc(Int32, trailing_zeros(sm_u))
                        sm_u &= sm_u - UInt32(1)
                        ii = (c0 << Int32(3)) + ti + Int32(1)
                        xi, yi, zi, qi = _lds_v4f32(sxq, ii)
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        if sh_id == Int32(27)
                            bx, by, bz, _ = _lds_v4f32(ssh, Int32(29))
                            dx = muladd(-bx, round(dx / bx), dx)
                            dy = muladd(-by, round(dy / by), dy)
                            dz = muladd(-bz, round(dz / bz), dz)
                        end
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        excluded = hasx2 ? (((masks[xb + c0 + Int32(1)] >> (ti * Int32(8) + tj_s)) & UInt64(1)) != UInt64(0)) : false
                        ok = ((cj != S8 + c0) | (tj_s > ti)) & (r2 < Inf32) & ((r2 > 0.0f0) | excluded)
                        if ok & ((r2 < rp2) | excluded)
                            ti_off = (LJK == LJ_UNIFORM) ? ((((i_lj_bits >> c0) & UInt32(1)) != UInt32(0)) ? Int32(0) : Int32(-1)) :
                                     (tyj != Int32(0) ? stb[ii] : Int32(-1))
                            s6i = (DISP && LJK == LJ_TABLE_SHARED && ti_off >= Int32(0)) ? ss6[ii] : 0.0f0
                            e_tile += _f32_mc_eval_slow_en(r2, qi, qj, excluded, ti_off, tyj, s6i,
                                                           c6m_u, c12m_u, esh_u, irc6, ljp2, ss6t, coul, disp,
                                                           Val(LJK), Val(LJEXCL), Val(DISP), Val(SHIFT))
                        end
                    end
                end
                e_acc += Float64(e_tile)
            end
            e += (NWARP == 2) ? gridDim().x : (gridDim().x << Int32(1))
            wj = wj ⊻ Int32(1)
        end
        wsum = _warp_sum_f64(e_acc)
        if (lane == Int32(0)) & (wsum != 0.0)
            Definitions.@red E_scalar[1] += wsum
        end
    end
    return
end

# ------------------------------------------------------------------------------
# 2. Lean Interleaved Forces + Scalar Energy Kernel (`f32shift_fast_scalar!`)
# ------------------------------------------------------------------------------
function _cluster_pair_kernel_f32shift_fast_scalar!(fc, E_scalar, posq, ts, s6, sci, cjl, m8, xid, masks, counts,
                                                    box::Union{NTuple{3,Float32},AbstractVector{Float32}},
                                                    ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, irc6::Float32,
                                                    coul::CP, disp::DPL, rp2::Float32,
                                                    ::Val{LJK}, ::Val{LJEXCL}, ::Val{DISP},
                                                    ::Val{SHIFT}) where {CP,DPL,LJK,LJEXCL,DISP,SHIFT}
    NWARP = (LJK == LJ_UNIFORM) ? 2 : 4
    S = blockIdx().y - Int32(1)
    part = blockIdx().x - Int32(1)
    @inbounds begin
        (S >= counts[CL_NS] || _list_invalid(counts)) && return
        e0 = sci[S + Int32(1)]
        eb = sci[S + Int32(2)]
    end
    tid = threadIdx().x - Int32(1)
    wid = tid >> Int32(5); lane = tid & Int32(31)
    ti = lane & Int32(7); tj_loc = lane >> Int32(3)
    if NWARP == 2
        wj = wid
        e = e0 + Int32(1) + part
        e > eb && return
    else
        wp = wid >> Int32(1); wj = wid & Int32(1)
        e_cta = e0 + Int32(1) + (part << Int32(1))
        e_cta > eb && return
        e = e_cta + wp
    end

    OFF_SXQ  = 0
    OFF_SSH  = 16 * SUPER
    OFF_STB  = OFF_SSH + 16 * 29
    OFF_SS6  = OFF_STB + (LJK == LJ_UNIFORM ? 0 : 4 * SUPER)
    OFF_SS6T = OFF_SS6 + ((DISP && LJK == LJ_TABLE_SHARED) ? 4 * SUPER : 0)
    OFF_SE   = cld(OFF_SS6T + ((DISP && LJK == LJ_TABLE_SHARED) ? 4 * 32 : 0), 8) * 8
    OFF_SEB  = OFF_SE + 8 * NWARP
    PAIR_BYTES = OFF_SEB + 4
    OFF_SF   = (NWARP == 2) ? 0 : cld(PAIR_BYTES, 16) * 16
    TOTAL_U128 = cld(max(PAIR_BYTES, OFF_SF + 3 * NWARP * SUPER * 4), 16)

    smem = CuStaticSharedArray(UInt128, TOTAL_U128)
    sxq  = _smem_vec(smem, UInt128, OFF_SXQ, SUPER)
    ssh  = _smem_vec(smem, UInt128, OFF_SSH, 29)
    stb  = _smem_vec(smem, Int32, LJK == LJ_UNIFORM ? 0 : OFF_STB, LJK == LJ_UNIFORM ? 1 : SUPER)
    ss6  = _smem_vec(smem, Float32, (DISP && LJK == LJ_TABLE_SHARED) ? OFF_SS6 : 0,
                     (DISP && LJK == LJ_TABLE_SHARED) ? SUPER : 1)
    ss6t = _smem_vec(smem, Float32, (DISP && LJK == LJ_TABLE_SHARED) ? OFF_SS6T : 0,
                     (DISP && LJK == LJ_TABLE_SHARED) ? 32 : 1)
    s_e  = _smem_vec(smem, Float64, OFF_SE, NWARP)
    s_eb = _smem_vec(smem, Int32, OFF_SEB, 1)

    ts = CUDA.Const(ts); s6 = CUDA.Const(s6); s6t = CUDA.Const(s6t)
    cjl = CUDA.Const(cjl); m8 = CUDA.Const(m8); masks = CUDA.Const(masks); xid = CUDA.Const(xid)

    i_lj_bits = UInt32(0)
    @inbounds begin
        if (NWARP == 2) || (tid < Int32(SUPER))
            a_loc = tid + Int32(1)
            a = S * Int32(SUPER) + a_loc
            pq = _ldg_v4f32(posq, a)
            _sts_v4f32!(sxq, a_loc, (pq[1], pq[2], pq[3], coul.C * pq[4]))
            if LJK != LJ_UNIFORM
                ty_a = ts[a]
                stb[a_loc] = ty_a != Int32(0) ? (ty_a - Int32(1)) * ntypes : Int32(-1)
                DISP && (ss6[a_loc] = s6[a])
            end
        elseif tid < Int32(SUPER + 29)
            k_sh = tid - Int32(SUPER)
            Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
            sv = k_sh < Int32(27) ? _shift_vec(k_sh, Lx, Ly, Lz) :
                 (k_sh == Int32(27) ? (0.0f0, 0.0f0, 0.0f0, 0.0f0) : (Lx, Ly, Lz, 0.0f0))
            _sts_v4f32!(ssh, k_sh + Int32(1), sv)
        end
        if NWARP == 2 && tid < Int32(29)
            Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
            sv = tid < Int32(27) ? _shift_vec(tid, Lx, Ly, Lz) :
                 (tid == Int32(27) ? (0.0f0, 0.0f0, 0.0f0, 0.0f0) : (Lx, Ly, Lz, 0.0f0))
            _sts_v4f32!(ssh, tid + Int32(1), sv)
        end
        if LJK == LJ_UNIFORM
            base_a = S * Int32(SUPER) + ti + Int32(1)
            Base.Cartesian.@nexprs 8 c -> begin
                if ts[base_a + Int32((c - 1) * 8)] != Int32(0)
                    i_lj_bits |= (UInt32(1) << Int32(c - 1))
                end
            end
        elseif DISP && tid < ntypes
            ss6t[tid + Int32(1)] = s6t[tid + Int32(1)]
        end
        if tid < Int32(NWARP)
            s_e[tid + Int32(1)] = 0.0
        end
        tid == Int32(0) && (s_eb[1] = eb)
    end
    sync_threads()
    Base.Cartesian.@nexprs 8 c -> (fxi_c = 0.0f0; fyi_c = 0.0f0; fzi_c = 0.0f0)

    @inbounds begin
        while e <= s_eb[1]
            imask = UInt32(m8[Int32(2) * e - Int32(1) + wj])
            if imask != UInt32(0)
                ent = cjl[e]
                cj = Int32(ent >> Int32(6))
                sh_id = Int32((ent >> Int32(1)) & UInt32(31))
                js = cj * Int32(CLUSTER) + ((wj << Int32(2)) + tj_loc) + Int32(1)
                jpq = _ldg_v4f32(posq, js)
                tyj = ts[js]
                ij_lj = (LJK == LJ_UNIFORM && tyj != Int32(0)) ? i_lj_bits : UInt32(0)
                sm = _compute_slow_mask_f32(imask, ent, cj, sh_id, S, wj, lane, e, xid, masks)
                fmask = imask & (~sm)
                sh = _lds_v4f32(ssh, sh_id + Int32(1))
                xj = jpq[1] + sh[1]; yj = jpq[2] + sh[2]; zj = jpq[3] + sh[3]; qj = jpq[4]
                fjx = 0.0f0; fjy = 0.0f0; fjz = 0.0f0; e_tile = 0.0f0

                if fmask != UInt32(0)
                    Base.Cartesian.@nexprs 8 c -> begin
                        if ((fmask >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                            ii = Int32((c - 1) * 8) + ti + Int32(1)
                            xi, yi, zi, qi = _lds_v4f32(sxq, ii)
                            dx = xi - xj; dy = yi - yj; dz = zi - zj
                            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                            if (r2 > 0.0f0) & (r2 < coul.rc2)
                                rinv = _rsqrt_ftz(r2)
                                ir2 = rinv * rinv
                                x_c = _f32_coul_x(coul, r2)
                                pf = _f32_eval_coul_pf(coul, r2, x_c, Val(false))
                                pe = poly_eval(coul, coul.pe, x_c, Val(false))
                                cq = qi * qj
                                f = cq * muladd(rinv, ir2, -pf)
                                en = cq * (rinv + pe - coul.eshift)
                                if LJK == LJ_UNIFORM
                                    if ((ij_lj >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                                        ir6 = ir2 * ir2 * ir2
                                        if DISP
                                            ir8 = ir6 * ir2
                                            pf6 = _f32_eval_disp_pf(disp, r2, x_c, Val(true), Val(false))
                                            pe6 = poly_eval(disp, disp.pe, x_c, Val(false))
                                            f = muladd((12.0f0 * lj_u[2]) * ir6, ir8, muladd(-lj_u[1], muladd(6.0f0, ir8, -pf6), f))
                                            en += (lj_u[2] * ir6 * ir6 - lj_u[4]) - lj_u[1] * (ir6 - pe6)
                                        else
                                            f = muladd(muladd(12.0f0 * lj_u[2], ir6, -6.0f0 * lj_u[1]), ir6 * ir2, f)
                                            en += muladd(lj_u[2], ir6, -lj_u[1]) * ir6 - lj_u[4]
                                        end
                                    end
                                elseif tyj != Int32(0)
                                    ti_off = stb[ii]
                                    if ti_off >= Int32(0)
                                        ir6 = ir2 * ir2 * ir2
                                        p6, p12 = _ldg_v2f32(ljp2, ti_off + tyj)
                                        if DISP
                                            c6m = ss6[ii] * ss6t[tyj]
                                            ir8 = ir6 * ir2
                                            pf6 = _f32_eval_disp_pf(disp, r2, x_c, Val(true), Val(false))
                                            pe6 = poly_eval(disp, disp.pe, x_c, Val(false))
                                            c12_raw = p12 * (1.0f0 / 12.0f0)
                                            f = muladd(p12 * ir6, ir8, muladd(-c6m, muladd(6.0f0, ir8, -pf6), f))
                                            en += (c12_raw * ir6 * ir6 - c12_raw * irc6 * irc6) - c6m * (ir6 - pe6)
                                            dc6 = p6 - c6m
                                            if abs(dc6) > 5.0f-7 * c6m
                                                t = clamp((r2 * rinv - disp.rsw) * disp.inv_dw, 0.0f0, 1.0f0)
                                                t2 = t * t; om = 1.0f0 - t
                                                sw = 1.0f0 + (t2 * t) * muladd(t, muladd(-6.0f0, t, 15.0f0), -10.0f0)
                                                dsw = -30.0f0 * t2 * om * om * disp.inv_dw
                                                f += sw * (-6.0f0 * dc6 * ir8) - (dsw * rinv) * (-dc6 * ir6)
                                                en += sw * (-dc6 * ir6)
                                            end
                                        else
                                            f = muladd(muladd(p12, ir6, -p6), ir6 * ir2, f)
                                            c6_raw = p6 * (1.0f0 / 6.0f0); c12_raw = p12 * (1.0f0 / 12.0f0)
                                            esh = SHIFT ? muladd(c12_raw, irc6, -c6_raw) * irc6 : 0.0f0
                                            en += muladd(c12_raw, ir6, -c6_raw) * ir6 - esh
                                        end
                                    end
                                end
                                fxp = f * dx; fyp = f * dy; fzp = f * dz
                                fxi_c += fxp; fyi_c += fyp; fzi_c += fzp
                                fjx -= fxp; fjy -= fyp; fjz -= fzp
                                e_tile += en
                            end
                        end
                    end
                end

                if sm != UInt32(0)
                    hasx2 = (ent & UInt32(1)) != UInt32(0)
                    xb = hasx2 ? (xid[e] - Int32(1)) * Int32(8) : Int32(0)
                    S8 = S * Int32(8)
                    tj_s = (wj << Int32(2)) + tj_loc
                    sm_u = sm
                    while sm_u != UInt32(0)
                        c0 = unsafe_trunc(Int32, trailing_zeros(sm_u))
                        sm_u &= sm_u - UInt32(1)
                        ii = (c0 << Int32(3)) + ti + Int32(1)
                        xi, yi, zi, qi = _lds_v4f32(sxq, ii)
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        if sh_id == Int32(27)
                            bx, by, bz, _ = _lds_v4f32(ssh, Int32(29))
                            dx = muladd(-bx, round(dx / bx), dx)
                            dy = muladd(-by, round(dy / by), dy)
                            dz = muladd(-bz, round(dz / bz), dz)
                        end
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        excluded = hasx2 ? (((masks[xb + c0 + Int32(1)] >> (ti * Int32(8) + tj_s)) & UInt64(1)) != UInt64(0)) : false
                        ok = ((cj != S8 + c0) | (tj_s > ti)) & (r2 < Inf32) & ((r2 > 0.0f0) | excluded)
                        if ok & ((r2 < rp2) | excluded)
                            ti_off = (LJK == LJ_UNIFORM) ? ((((i_lj_bits >> c0) & UInt32(1)) != UInt32(0)) ? Int32(0) : Int32(-1)) :
                                     (tyj != Int32(0) ? stb[ii] : Int32(-1))
                            s6i = (DISP && LJK == LJ_TABLE_SHARED && ti_off >= Int32(0)) ? ss6[ii] : 0.0f0
                            f, en = _f32_mc_eval_slow_fe(r2, qi, qj, excluded, ti_off, tyj, s6i,
                                                         6.0f0 * lj_u[1], 12.0f0 * lj_u[2], lj_u[1], lj_u[2], lj_u[4],
                                                         irc6, ljp2, ss6t, coul, disp,
                                                         Val(LJK), Val(LJEXCL), Val(DISP), Val(SHIFT))
                            fxp = f * dx; fyp = f * dy; fzp = f * dz
                            Base.Cartesian.@nif 8 d -> (c0 == Int32(d - 1)) d -> (fxi_d += fxp; fyi_d += fyp; fzi_d += fzp)
                            fjx -= fxp; fjy -= fyp; fjz -= fzp
                            e_tile += en
                        end
                    end
                end

                r = _reduce3(fjx, fjy, fjz, ti)
                if (ti < Int32(3)) & (r != 0.0f0)
                    Definitions.@red fc[js, ti + Int32(1)] += _acc_force(fc, r)
                end
                wsum_t = _warp_sum_f64(Float64(e_tile))
                lane == Int32(0) && (s_e[wid + Int32(1)] += wsum_t)
            end
            e += (NWARP == 2) ? gridDim().x : (gridDim().x << Int32(1))
            wj = wj ⊻ Int32(1)
        end

        if lane == Int32(0)
            wsum = s_e[wid + Int32(1)]
            wsum != 0.0 && (Definitions.@red E_scalar[1] += wsum)
        end

        Base.Cartesian.@nexprs 8 c -> begin
            fxi_c = _reduce_i(fxi_c); fyi_c = _reduce_i(fyi_c); fzi_c = _reduce_i(fzi_c)
        end
        NWARP == 2 && sync_threads()
        s_fx = _smem_mat(smem, Float32, OFF_SF, SUPER, NWARP)
        s_fy = _smem_mat(smem, Float32, OFF_SF + 4 * SUPER * NWARP, SUPER, NWARP)
        s_fz = _smem_mat(smem, Float32, OFF_SF + 8 * SUPER * NWARP, SUPER, NWARP)
        tid_e = threadIdx().x - Int32(1)
        lane_e = tid_e & Int32(31)
        wid_e = tid_e >> Int32(5)
        if lane_e < Int32(8)
            Base.Cartesian.@nexprs 8 c -> begin
                ii = Int32((c - 1) * 8) + lane_e + Int32(1)
                s_fx[ii, wid_e + Int32(1)] = fxi_c
                s_fy[ii, wid_e + Int32(1)] = fyi_c
                s_fz[ii, wid_e + Int32(1)] = fzi_c
            end
        end
        sync_threads()
        if (NWARP == 2) || (tid_e < Int32(SUPER))
            ai = (blockIdx().y - Int32(1)) * Int32(SUPER) + tid_e + Int32(1)
            if NWARP == 2
                fx_t = s_fx[tid_e + Int32(1), 1] + s_fx[tid_e + Int32(1), 2]
                fy_t = s_fy[tid_e + Int32(1), 1] + s_fy[tid_e + Int32(1), 2]
                fz_t = s_fz[tid_e + Int32(1), 1] + s_fz[tid_e + Int32(1), 2]
            else
                fx_t = (s_fx[tid_e + Int32(1), 1] + s_fx[tid_e + Int32(1), 2]) + (s_fx[tid_e + Int32(1), 3] + s_fx[tid_e + Int32(1), 4])
                fy_t = (s_fy[tid_e + Int32(1), 1] + s_fy[tid_e + Int32(1), 2]) + (s_fy[tid_e + Int32(1), 3] + s_fy[tid_e + Int32(1), 4])
                fz_t = (s_fz[tid_e + Int32(1), 1] + s_fz[tid_e + Int32(1), 2]) + (s_fz[tid_e + Int32(1), 3] + s_fz[tid_e + Int32(1), 4])
            end
            fx_t != 0.0f0 && (Definitions.@red fc[ai, 1] += _acc_force(fc, fx_t))
            fy_t != 0.0f0 && (Definitions.@red fc[ai, 2] += _acc_force(fc, fy_t))
            fz_t != 0.0f0 && (Definitions.@red fc[ai, 3] += _acc_force(fc, fz_t))
        end
    end
    return
end

# ---------- Eligibility & Launch Helpers ----------

@inline function _can_f32shift_mc_fast(eng::ClusterPairEngine{Float32})
    _use_f32_shift_active(eng) || return false
    eng.coulomb || return false
    _lj_switch_mode(eng.ljsw) == 0 || return false
    (eng.same_rc || (eng.ljk == LJ_UNIFORM && eng.lj_uniform[3] == eng.coul.rc2)) || return false
    ljk = eng.ljk_act
    if ljk == LJ_UNIFORM
        return true
    elseif ljk == LJ_TABLE_SHARED
        return eng.sljp2_scalar_ok
    end
    return false
end
@inline _can_f32shift_mc_fast(::ClusterPairEngine) = false

function _launch_f32shift_fast_scalar!(eng::ClusterPairEngine{Float32}, lst, rp2::Float32,
                                       mr::Int, ljk_use::Int, n_arg::Int32)
    L = eng.list
    fc = _slot_forces(eng)
    sciw, cjw, m8w, xidw = lst
    sh = eng.irc6 != 0.0f0
    th = (ljk_use == LJ_UNIFORM) ? SUPER : (2 * SUPER)
    mr_u = mr
    ks = (ljk_use == LJ_UNIFORM) ? Int(_split_factor_64(L.NSmax, mr_u)) : Int(_split_factor_128_interleaved(L.NSmax, mr_u))
    vlj = (ljk_use == LJ_UNIFORM) ? Val(LJ_UNIFORM) : Val(LJ_TABLE_SHARED)
    args = (fc, eng.E_scalar, L.posq, L.ts, L.s6, sciw, cjw, m8w, xidw, L.masks, L.counts, L.geom,
            eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, eng.irc6, eng.coul, eng.disp, rp2,
            vlj, Val(eng.lj_excluded), Val(eng.dispersion), Val(sh))
    if mr_u == 64
        @cuda threads=th blocks=(ks, L.NSmax) maxregs=64 _cluster_pair_kernel_f32shift_fast_scalar!(args...)
    elseif mr_u == 72
        @cuda threads=th blocks=(ks, L.NSmax) maxregs=72 _cluster_pair_kernel_f32shift_fast_scalar!(args...)
    elseif mr_u > 0
        @cuda threads=th blocks=(ks, L.NSmax) maxregs=mr_u _cluster_pair_kernel_f32shift_fast_scalar!(args...)
    else
        @cuda threads=th blocks=(ks, L.NSmax) _cluster_pair_kernel_f32shift_fast_scalar!(args...)
    end
    return nothing
end

function enqueue_pairs_energy_only!(eng::ClusterPairEngine{Float32}, E_self::Float64;
                                    lst=(eng.list.sciw, eng.list.cjw, eng.list.m8w, eng.list.xidw),
                                    geom=eng.list.geom)
    L = eng.list
    @cuda threads=1 blocks=1 _set_scalar_energy_kernel!(eng.E_scalar, E_self)
    L.NSmax == 0 && return nothing
    sciw, cjw, m8w, xidw = lst
    rp2 = Float32((eng.rmax + eng.prune_buffer)^2)
    sh = eng.irc6 != 0.0f0
    ljk_use = eng.ljk_act
    n_arg = eng.n_act
    if ljk_use == LJ_UNIFORM
        ks = Int(_split_factor_64(L.NSmax, 48))
        @cuda threads=SUPER blocks=(ks, L.NSmax) maxregs=48 _cluster_pair_kernel_f32shift_energy_only!(
            eng.E_scalar, L.posq, L.ts, L.s6, sciw, cjw, m8w, xidw, L.masks, L.counts, geom,
            eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, eng.irc6, eng.coul, eng.disp, rp2,
            Val(LJ_UNIFORM), Val(eng.lj_excluded), Val(eng.dispersion), Val(sh))
    else
        ks = Int(_split_factor_128_interleaved(L.NSmax, 48))
        @cuda threads=2*SUPER blocks=(ks, L.NSmax) maxregs=48 _cluster_pair_kernel_f32shift_energy_only!(
            eng.E_scalar, L.posq, L.ts, L.s6, sciw, cjw, m8w, xidw, L.masks, L.counts, geom,
            eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, eng.irc6, eng.coul, eng.disp, rp2,
            Val(LJ_TABLE_SHARED), Val(eng.lj_excluded), Val(eng.dispersion), Val(sh))
    end
    return nothing
end
