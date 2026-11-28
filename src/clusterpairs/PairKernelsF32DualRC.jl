# =========================
#   Dedicated Lean Dual-Cutoff Production F32 Direct-Space Force Kernel (`f32shift_dualrc!`)
# =========================
# Compile-time specialized for `EM === :none`, `VT=false`, `COUL=true`, `SAME_RC=false`, `SWM=0`,
# `LJK ∈ {LJ_UNIFORM, LJ_TABLE_SHARED}` with a single uniform active LJ cutoff `lrc2u`:
# - Supports BOTH `rc_coul < rc_vdw` (`COUL_LT_LJ = true`) AND `rc_coul > rc_vdw` (`COUL_LT_LJ = false`).
# - Skips Coulomb polynomial evaluation whenever `r2 >= coul.rc2` (and skips `_rsqrt_ftz` + force
#   accumulation completely for zero-LJ pairs in `[rc_coul, rc_vdw]`).
# - Skips LJ/dispersion table lookup and evaluation whenever `r2 >= lrc2u`.
# - `LJ_UNIFORM`: 64-thread (2-warp) CTA, `maxregs=64`, `1.5 KB` aliased SMEM (`0 B` spill)
# - `LJ_TABLE_SHARED`: 128-thread (4-warp) CTA, `maxregs=72`, L1/RO `LDG.64` `ljp2`, `4.8 KB` 1-sync SMEM (`0 B` spill)

# Dedicated slow-path evaluator for `SAME_RC=false`, `COUL=true`, `EM=:none`, `SWM=0`,
# `LJK ∈ {LJ_UNIFORM, LJ_TABLE_SHARED}` (distinct Coulomb cutoff `coul.rc2` vs LJ/dispersion cutoff `lrc2u`).
@inline function _f32_eval_dualrc_slow(r2::Float32, qi::Float32, qj::Float32, excluded::Bool,
                                       ti_off::Int32, tyj::Int32, s6i::Float32,
                                       c6_u::Float32, c12_u::Float32, c6m_u::Float32,
                                       lrc2u::Float32, ljp2, ss6t, coul::CP, disp::DPL,
                                       ::Val{LJK}, ::Val{LJEXCL}, ::Val{DISP}) where {CP,DPL,LJK,LJEXCL,DISP}
    pos = r2 > 0.0f0
    rinv = pos ? _rsqrt_ftz(r2) : 0.0f0
    ir2 = rinv * rinv
    inr_c = r2 < coul.rc2
    inr_c_pos = pos & inr_c
    x_c = inr_c ? _f32_coul_x(coul, r2) : 0.0f0
    pf = inr_c ? _f32_eval_coul_pf(coul, r2, x_c, Val(false)) : 0.0f0
    r3 = rinv * ir2
    fx = ifelse(excluded, ifelse(inr_c, -pf, ifelse(coul.has_mesh & pos, -r3, 0.0f0)),
                ifelse(inr_c_pos, r3 - pf, 0.0f0))
    f = (qi * qj) * fx
    if (ti_off >= Int32(0)) & (tyj != Int32(0))
        exl = LJEXCL & excluded
        if DISP
            if LJK == LJ_UNIFORM
                c6 = c6m_u; c12 = c12_u; c6m = c6m_u
            else
                c6, c12 = _read_sljp2(ljp2, ti_off + tyj)
                c6m = s6i * (@inbounds ss6t[tyj])
            end
            inr6 = r2 < disp.rc2
            inr6_pos = pos & inr6
            use = pos & (r2 < lrc2u) & !exl
            if (c6m != 0.0f0) | (c12 != 0.0f0) | (c6 != 0.0f0)
                ir6 = ir2 * ir2 * ir2; ir8 = ir6 * ir2
                pf6 = inr6 ? _f32_eval_disp_pf(disp, r2, 0.0f0, Val(false), Val(false)) : 0.0f0
                f += ifelse(use, c12 * ir6 * ir8, 0.0f0)
                f += ifelse(exl, ifelse(inr6, c6m * pf6, ifelse(pos, 6.0f0 * c6m * ir8, 0.0f0)),
                            ifelse(inr6_pos, -c6m * muladd(6.0f0, ir8, -pf6), 0.0f0))
                if LJK != LJ_UNIFORM && (use & inr6_pos)
                    dc6 = c6 - c6m
                    if abs(dc6) > 5.0f-7 * c6m
                        t = clamp((r2 * rinv - disp.rsw) * disp.inv_dw, 0.0f0, 1.0f0)
                        t2 = t * t; om = 1.0f0 - t
                        sw = 1.0f0 + (t2 * t) * muladd(t, muladd(-6.0f0, t, 15.0f0), -10.0f0)
                        dsw = -30.0f0 * t2 * om * om * disp.inv_dw
                        f += sw * (-6.0f0 * dc6 * ir8) - (dsw * rinv) * (-dc6 * ir6)
                    end
                end
            end
        elseif !exl && pos && (r2 < lrc2u)
            if LJK == LJ_UNIFORM
                c6 = c6_u; c12 = c12_u
            else
                c6, c12 = _read_sljp2(ljp2, ti_off + tyj)
            end
            ir6 = ir2 * ir2 * ir2
            f = muladd(muladd(c12, ir6, -c6), ir6 * ir2, f)
        end
    end
    return f
end

function _cluster_pair_kernel_f32shift_dualrc!(fc, posq, ts, s6, sci, cjl, m8, xid, masks, counts,
                                               box::Union{NTuple{3,Float32},AbstractVector{Float32}},
                                               ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, lrc2u::Float32,
                                               coul::CP, disp::DPL, _nsplit_shift::Int32, rp2::Float32,
                                               ::Val{LJK}, ::Val{LJEXCL}, ::Val{DISP},
                                               ::Val{COUL_LT_LJ}, ::Val{SLJP_CAP}) where {CP,DPL,LJK,LJEXCL,DISP,COUL_LT_LJ,SLJP_CAP}
    NWARP = (LJK == LJ_UNIFORM) ? 2 : 4
    USE_EO = (NWARP == 2) ? false : !DISP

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
    PAIR_BYTES = OFF_SS6T + ((DISP && LJK == LJ_TABLE_SHARED) ? 4 * 32 : 0)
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

    c6_u = (LJK == LJ_UNIFORM) ? 6.0f0 * lj_u[1] : 0.0f0
    c12_u = (LJK == LJ_UNIFORM) ? 12.0f0 * lj_u[2] : 0.0f0
    c6m_u = (LJK == LJ_UNIFORM) ? lj_u[1] : 0.0f0
    rc_coul2 = coul.rc2
    Base.Cartesian.@nexprs 8 c -> (fxi_c = 0.0f0; fyi_c = 0.0f0; fzi_c = 0.0f0)

    @inbounds begin
        while e <= eb
            imask = UInt32(m8[Int32(2) * e - Int32(1) + wj])
            if imask != UInt32(0)
                ent = cjl[e]
                cj = Int32(ent >> Int32(6))
                sh_id = Int32((ent >> Int32(1)) & UInt32(31))
                lane_u = (NWARP == 2) ? ((threadIdx().x - Int32(1)) & Int32(31)) : lane
                js = cj * Int32(CLUSTER) + ((wj << Int32(2)) + ((NWARP == 2) ? (lane_u >> Int32(3)) : tj_loc)) + Int32(1)
                jpq = _ldg_v4f32(posq, js)
                tyj = ts[js]
                ij_lj = (LJK == LJ_UNIFORM) ? ((tyj != Int32(0)) ? i_lj_bits : UInt32(0)) : UInt32(0)
                sm = _compute_slow_mask_f32(imask, ent, cj, sh_id, (NWARP == 2) ? (blockIdx().y - Int32(1)) : S, wj, lane_u, e, xid, masks)
                fsm = (NWARP == 2) ? ((imask & (~sm)) | (sm << Int32(8))) : (imask & (~sm))

                sh = _lds_v4f32(ssh, sh_id + Int32(1))
                xj = jpq[1] + sh[1]; yj = jpq[2] + sh[2]; zj = jpq[3] + sh[3]; qj = jpq[4]
                fjx = 0.0f0; fjy = 0.0f0; fjz = 0.0f0

                if ((NWARP == 2) ? ((fsm & UInt32(0xff)) != UInt32(0)) : (fsm != UInt32(0)))
                    Base.Cartesian.@nexprs 8 c -> begin
                        if ((fsm >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                            ii = Int32((c - 1) * 8) + ti + Int32(1)
                            xi, yi, zi, qi = _lds_v4f32(sxq, ii)
                            dx = xi - xj; dy = yi - yj; dz = zi - zj
                            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                            if COUL_LT_LJ
                                # rc_coul < rc_vdw: outer radius is lrc2u; skip Coulomb when r2 >= rc_coul2
                                # and skip _rsqrt_ftz + forces altogether for zero-LJ pairs outside rc_coul2.
                                if (r2 > 0.0f0) & (r2 < lrc2u)
                                    do_coul = r2 < rc_coul2
                                    if LJK == LJ_UNIFORM
                                        do_lj = ((ij_lj >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                                        if do_coul | do_lj
                                            rinv = _rsqrt_ftz(r2)
                                            ir2 = rinv * rinv
                                            f = 0.0f0
                                            if do_coul
                                                x_c = _f32_coul_x(coul, r2)
                                                pf = _f32_eval_coul_pf(coul, r2, x_c, Val(USE_EO))
                                                f = (qi * qj) * muladd(rinv, ir2, -pf)
                                            end
                                            if do_lj
                                                f += _f32_eval_fast_lj(r2, rinv, ir2, 0.0f0, Int32(0), Int32(0), 0.0f0,
                                                                       c6_u, c12_u, c6m_u, ljp2, ss6t, disp,
                                                                       Val(LJ_UNIFORM), Val(DISP), Val(USE_EO), Val(false))
                                            end
                                            fxp = f * dx; fyp = f * dy; fzp = f * dz
                                            fxi_c += fxp; fyi_c += fyp; fzi_c += fzp
                                            fjx -= fxp; fjy -= fyp; fjz -= fzp
                                        end
                                    else
                                        ti_off = (tyj != Int32(0)) ? stb[ii] : Int32(-1)
                                        do_lj = ti_off >= Int32(0)
                                        if do_coul | do_lj
                                            rinv = _rsqrt_ftz(r2)
                                            ir2 = rinv * rinv
                                            f = 0.0f0
                                            if do_coul
                                                x_c = _f32_coul_x(coul, r2)
                                                pf = _f32_eval_coul_pf(coul, r2, x_c, Val(USE_EO))
                                                f = (qi * qj) * muladd(rinv, ir2, -pf)
                                            end
                                            if do_lj
                                                s6i = DISP ? ss6[ii] : 0.0f0
                                                f += _f32_eval_fast_lj(r2, rinv, ir2, 0.0f0, ti_off, tyj, s6i,
                                                                       c6_u, c12_u, c6m_u, ljp2, ss6t, disp,
                                                                       Val(LJ_TABLE_SHARED), Val(DISP), Val(USE_EO), Val(false))
                                            end
                                            fxp = f * dx; fyp = f * dy; fzp = f * dz
                                            fxi_c += fxp; fyi_c += fyp; fzi_c += fzp
                                            fjx -= fxp; fjy -= fyp; fjz -= fzp
                                        end
                                    end
                                end
                            else
                                # rc_coul > rc_vdw: outer radius is rc_coul2; skip LJ when r2 >= lrc2u.
                                if (r2 > 0.0f0) & (r2 < rc_coul2)
                                    f, rinv, ir2, _ = _f32_eval_fast_coul(r2, qi, qj, coul, Val(USE_EO))
                                    if r2 < lrc2u
                                        if LJK == LJ_UNIFORM
                                            if ((ij_lj >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                                                f += _f32_eval_fast_lj(r2, rinv, ir2, 0.0f0, Int32(0), Int32(0), 0.0f0,
                                                                       c6_u, c12_u, c6m_u, ljp2, ss6t, disp,
                                                                       Val(LJ_UNIFORM), Val(DISP), Val(USE_EO), Val(false))
                                            end
                                        else
                                            ti_off = (tyj != Int32(0)) ? stb[ii] : Int32(-1)
                                            if ti_off >= Int32(0)
                                                s6i = DISP ? ss6[ii] : 0.0f0
                                                f += _f32_eval_fast_lj(r2, rinv, ir2, 0.0f0, ti_off, tyj, s6i,
                                                                       c6_u, c12_u, c6m_u, ljp2, ss6t, disp,
                                                                       Val(LJ_TABLE_SHARED), Val(DISP), Val(USE_EO), Val(false))
                                            end
                                        end
                                    end
                                    fxp = f * dx; fyp = f * dy; fzp = f * dz
                                    fxi_c += fxp; fyi_c += fyp; fzi_c += fzp
                                    fjx -= fxp; fjy -= fyp; fjz -= fzp
                                end
                            end
                        end
                    end
                end

                sm_u = (NWARP == 2) ? (fsm >> Int32(8)) : sm
                if sm_u != UInt32(0)
                    ent2 = cjl[e]
                    cj2 = Int32(ent2 >> Int32(6))
                    sh2 = Int32((ent2 >> Int32(1)) & UInt32(31))
                    hasx2 = (ent2 & UInt32(1)) != UInt32(0)
                    xb = hasx2 ? (xid[e] - Int32(1)) * Int32(8) : Int32(0)
                    S8 = ((NWARP == 2) ? (blockIdx().y - Int32(1)) : S) * Int32(8)
                    tj_s = (wj << Int32(2)) + ((NWARP == 2) ? (((threadIdx().x - Int32(1)) & Int32(31)) >> Int32(3)) : tj_loc)
                    tyj_s = (NWARP == 2) ? ts[js] : tyj
                    while sm_u != UInt32(0)
                        c0 = unsafe_trunc(Int32, trailing_zeros(sm_u))
                        sm_u &= sm_u - UInt32(1)
                        ii = (c0 << Int32(3)) + ti + Int32(1)
                        xi, yi, zi, qi = _lds_v4f32(sxq, ii)
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        if sh2 == Int32(27)
                            bx, by, bz, _ = _lds_v4f32(ssh, Int32(29))
                            dx = muladd(-bx, round(dx / bx), dx)
                            dy = muladd(-by, round(dy / by), dy)
                            dz = muladd(-bz, round(dz / bz), dz)
                        end
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        excluded = hasx2 ? (((masks[xb + c0 + Int32(1)] >> (ti * Int32(8) + tj_s)) & UInt64(1)) != UInt64(0)) : false
                        ok = ((cj2 != S8 + c0) | (tj_s > ti)) & (r2 < Inf32) & ((r2 > 0.0f0) | excluded)
                        if ok & ((r2 < rp2) | excluded)
                            ti_off = (LJK == LJ_UNIFORM) ? ((((i_lj_bits >> c0) & UInt32(1)) != UInt32(0)) ? Int32(0) : Int32(-1)) :
                                     (tyj_s != Int32(0) ? stb[ii] : Int32(-1))
                            s6i = (DISP && LJK == LJ_TABLE_SHARED && ti_off >= Int32(0)) ? ss6[ii] : 0.0f0
                            f = _f32_eval_dualrc_slow(r2, qi, qj, excluded, ti_off, tyj_s, s6i,
                                                      c6_u, c12_u, c6m_u, lrc2u, ljp2, ss6t, coul, disp,
                                                      Val(LJK), Val(LJEXCL), Val(DISP))
                            fxp = f * dx; fyp = f * dy; fzp = f * dz
                            Base.Cartesian.@nif 8 d -> (c0 == Int32(d - 1)) d -> (fxi_d += fxp; fyi_d += fyp; fzi_d += fzp)
                            fjx -= fxp; fjy -= fyp; fjz -= fzp
                        end
                    end
                end

                r = _reduce3(fjx, fjy, fjz, ti)
                if (ti < Int32(3)) & (r != 0.0f0)
                    Definitions.@red fc[js, ti + Int32(1)] += _acc_force(fc, r)
                end
            end
            e += (NWARP == 2) ? gridDim().x : (gridDim().x << Int32(1))
            wj = wj ⊻ Int32(1)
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

# ---------- Dual-cutoff uniform LJ cutoff cache & launch helpers ----------

const _DUALRC_LRC2_CACHE = WeakKeyDict{Any,Float32}()

# Return the single uniform active LJ cutoff² (`> 0.0f0`) if all active entries in `eng` share one
# cutoff, or `0.0f0` if per-pair cutoffs are heterogeneous (e.g. mixed-σ WCA, falling back to `v3!`).
# Graph-capture safe: returns `eng.lrc2u` immediately when populated (`LJ_UNIFORM`, `LJ_SEPARABLE`,
# `LJ_LB_SHARED`, or `dispersion=true`), and caches the one-time check for direct `LJ_TABLE_SHARED`.
function _dualrc_uniform_lrc2(eng)
    eng.lrc2u > 0.0f0 && return eng.lrc2u
    eng.ljk_act == LJ_UNIFORM && return eng.lj_uniform[3]
    eng.ljk_act == LJ_TABLE_SHARED || return 0.0f0
    cached = get(_DUALRC_LRC2_CACHE, eng, -1.0f0)
    cached >= 0.0f0 && return cached
    ES._stream_is_capturing() && return 0.0f0
    tab = Array(eng.ljp_act)
    ref = 0.0f0
    for e in tab
        if e[1] != 0.0f0 || e[2] != 0.0f0 || e[4] != 0.0f0
            e[3] > 0.0f0 || (ref = 0.0f0; break)
            if ref == 0.0f0
                ref = e[3]
            elseif !isapprox(Float64(e[3]), Float64(ref); rtol=1e-6, atol=0.0)
                ref = 0.0f0
                break
            end
        end
    end
    _DUALRC_LRC2_CACHE[eng] = ref
    return ref
end

function _launch_f32shift_dualrc_k!(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                                    ljp2, s6t, lj_u, n_arg, lrc2u::Float32, coul, disp, ks_sh, rp2,
                                    ns::Int, ks::Int, mr::Int, high_carve::Bool,
                                    vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP},
                                    vclt::Val{COUL_LT_LJ}, vcap::Val{CAP}) where {LJK,LJEXCL,DISP,COUL_LT_LJ,CAP}
    th = (LJK == LJ_UNIFORM) ? SUPER : (2 * SUPER)
    if high_carve
        kobj = mr == 64 ? (@cuda launch=false maxregs=64 _cluster_pair_kernel_f32shift_dualrc!(
                              fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                              ljp2, s6t, lj_u, n_arg, lrc2u, coul, disp, ks_sh, rp2, vlj, vljx, vd, vclt, vcap)) :
               mr == 72 ? (@cuda launch=false maxregs=72 _cluster_pair_kernel_f32shift_dualrc!(
                              fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                              ljp2, s6t, lj_u, n_arg, lrc2u, coul, disp, ks_sh, rp2, vlj, vljx, vd, vclt, vcap)) :
               mr > 0   ? (@cuda launch=false maxregs=mr _cluster_pair_kernel_f32shift_dualrc!(
                              fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                              ljp2, s6t, lj_u, n_arg, lrc2u, coul, disp, ks_sh, rp2, vlj, vljx, vd, vclt, vcap)) :
                          (@cuda launch=false _cluster_pair_kernel_f32shift_dualrc!(
                              fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                              ljp2, s6t, lj_u, n_arg, lrc2u, coul, disp, ks_sh, rp2, vlj, vljx, vd, vclt, vcap))
        _configure_f32shift_carveout!(kobj)
        kobj(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
             ljp2, s6t, lj_u, n_arg, lrc2u, coul, disp, ks_sh, rp2, vlj, vljx, vd, vclt, vcap;
             threads=th, blocks=(ks, ns))
    elseif mr == 64
        @cuda threads=th blocks=(ks, ns) maxregs=64 _cluster_pair_kernel_f32shift_dualrc!(
            fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
            ljp2, s6t, lj_u, n_arg, lrc2u, coul, disp, ks_sh, rp2, vlj, vljx, vd, vclt, vcap)
    elseif mr == 72
        @cuda threads=th blocks=(ks, ns) maxregs=72 _cluster_pair_kernel_f32shift_dualrc!(
            fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
            ljp2, s6t, lj_u, n_arg, lrc2u, coul, disp, ks_sh, rp2, vlj, vljx, vd, vclt, vcap)
    elseif mr > 0
        @cuda threads=th blocks=(ks, ns) maxregs=mr _cluster_pair_kernel_f32shift_dualrc!(
            fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
            ljp2, s6t, lj_u, n_arg, lrc2u, coul, disp, ks_sh, rp2, vlj, vljx, vd, vclt, vcap)
    else
        @cuda threads=th blocks=(ks, ns) _cluster_pair_kernel_f32shift_dualrc!(
            fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
            ljp2, s6t, lj_u, n_arg, lrc2u, coul, disp, ks_sh, rp2, vlj, vljx, vd, vclt, vcap)
    end
    return nothing
end

function _launch_f32shift_dualrc_disp!(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                                       ljp2, s6t, lj_u, n_arg, lrc2u::Float32, coul, disp, ks_sh, rp2,
                                       ns::Int, ks::Int, mr::Int, high_carve::Bool,
                                       vlj::Val{LJK}, ljx::Bool, is_disp::Bool, vcap::Val{CAP}) where {LJK,CAP}
    coul_lt_lj = coul.rc2 < lrc2u
    if coul_lt_lj
        if ljx
            if is_disp
                _launch_f32shift_dualrc_k!(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                                           ljp2, s6t, lj_u, n_arg, lrc2u, coul, disp, ks_sh, rp2,
                                           ns, ks, mr, high_carve, vlj, Val(true), Val(true), Val(true), vcap)
            else
                _launch_f32shift_dualrc_k!(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                                           ljp2, s6t, lj_u, n_arg, lrc2u, coul, disp, ks_sh, rp2,
                                           ns, ks, mr, high_carve, vlj, Val(true), Val(false), Val(true), vcap)
            end
        else
            if is_disp
                _launch_f32shift_dualrc_k!(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                                           ljp2, s6t, lj_u, n_arg, lrc2u, coul, disp, ks_sh, rp2,
                                           ns, ks, mr, high_carve, vlj, Val(false), Val(true), Val(true), vcap)
            else
                _launch_f32shift_dualrc_k!(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                                           ljp2, s6t, lj_u, n_arg, lrc2u, coul, disp, ks_sh, rp2,
                                           ns, ks, mr, high_carve, vlj, Val(false), Val(false), Val(true), vcap)
            end
        end
    else
        if ljx
            if is_disp
                _launch_f32shift_dualrc_k!(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                                           ljp2, s6t, lj_u, n_arg, lrc2u, coul, disp, ks_sh, rp2,
                                           ns, ks, mr, high_carve, vlj, Val(true), Val(true), Val(false), vcap)
            else
                _launch_f32shift_dualrc_k!(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                                           ljp2, s6t, lj_u, n_arg, lrc2u, coul, disp, ks_sh, rp2,
                                           ns, ks, mr, high_carve, vlj, Val(true), Val(false), Val(false), vcap)
            end
        else
            if is_disp
                _launch_f32shift_dualrc_k!(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                                           ljp2, s6t, lj_u, n_arg, lrc2u, coul, disp, ks_sh, rp2,
                                           ns, ks, mr, high_carve, vlj, Val(false), Val(true), Val(false), vcap)
            else
                _launch_f32shift_dualrc_k!(fc, posq, ts, s6, sciw, cjw, m8w, xidw, masks, counts, geom,
                                           ljp2, s6t, lj_u, n_arg, lrc2u, coul, disp, ks_sh, rp2,
                                           ns, ks, mr, high_carve, vlj, Val(false), Val(false), Val(false), vcap)
            end
        end
    end
    return nothing
end

# Engine-level launcher hook for `EngineLaunch.jl`: returns `true` when launched on the dedicated
# dual-cutoff fast path, or `false` if active LJ cutoffs are non-uniform (caller falls through to `v3!`).
function _launch_f32shift_dualrc_disp!(eng, lst, rp2::Float32, mr::Int, ljk_use::Int, n_arg::Int32)
    lrc2u = _dualrc_uniform_lrc2(eng)
    lrc2u > 0.0f0 || return false
    if eng.dispersion && !isapprox(Float64(eng.disp.rc2), Float64(lrc2u); rtol=1e-6, atol=0.0)
        return false
    end
    L = eng.list
    fc = _slot_forces(eng)
    sciw, cjw, m8w, xidw = lst
    c_fast = _fast_coul_arg(eng.coul)
    d_fast = eng.dispersion ? _fast_disp_arg(eng.disp) : eng.disp
    if ljk_use == LJ_UNIFORM
        mr_fast = mr > 0 ? min(64, mr) : 0
        ks_fast = Int(_split_factor_64(L.NSmax, mr_fast))
        _launch_f32shift_dualrc_disp!(fc, L.posq, L.ts, L.s6, sciw, cjw, m8w, xidw, L.masks, L.counts, L.geom,
                                      eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, lrc2u, c_fast, d_fast,
                                      Int32(0), rp2, L.NSmax, ks_fast, mr_fast, false,
                                      Val(LJ_UNIFORM), eng.lj_excluded, eng.dispersion, Val(256))
    else
        ks_fast = Int(_split_factor_128_interleaved(L.NSmax, mr))
        _launch_f32shift_dualrc_disp!(fc, L.posq, L.ts, L.s6, sciw, cjw, m8w, xidw, L.masks, L.counts, L.geom,
                                      eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, lrc2u, c_fast, d_fast,
                                      Int32(0), rp2, L.NSmax, ks_fast, mr, false,
                                      Val(LJ_TABLE_SHARED), eng.lj_excluded, eng.dispersion, Val(256))
    end
    return true
end
