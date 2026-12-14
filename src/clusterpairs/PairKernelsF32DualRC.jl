# =========================
#   Dedicated Lean Dual-Cutoff Production F32 Direct-Space Force Kernels (`dualrc_clean!` + `dualrc_slow_flat!` + legacy)
# =========================
# Compile-time specialized for `EM === :none`, `VT=false`, `COUL=true`, `SAME_RC=false`,
# `SWM ∈ {0, 1, 2}` (plain, `:force_switch`, branchless OpenMM `:potential_switch`),
# `LJK ∈ {LJ_UNIFORM, LJ_TABLE_SHARED}` with uniform active LJ cutoff `lrc2u`:
# - Supports BOTH `rc_coul < rc_vdw` (`COUL_LT_LJ = true`) AND `rc_coul > rc_vdw` (`COUL_LT_LJ = false`).
# - Warp-uniform `CoulombOnly` fast path (`cl_lj8` + `vote_any_sync(tyj != 0)`): whenever an
#   `i`-cluster OR `J_4` half-cluster is pure zero-LJ, skips ALL `stb`/`ljp2`/`ss6` loads,
#   `ir6`/`ir12`, LJ switch, and `r2 >= coul.rc2`.
# - Full `_FastCoulSqCubic` (5-FMA), `_FastCoulTab`, `_FastCoulR2`, `ts8`, `ljp2_const`, triclinic
#   box, and branchless `fc_i64` support; tile-split 2-warp `maxregs=64` + concurrent `slow_stream`.

@inline function _f32_eval_dualrc_slow(r2::Float32, qi::Float32, qj::Float32, excluded::Bool,
                                       ti_off::Int32, tyj::Int32, s6i::Float32,
                                       c6_u::Float32, c12_u::Float32, c6m_u::Float32,
                                       lrc2u::Float32, ljp2, ss6t, coul::CP, disp::DPL,
                                       ljsw::LJClusterSwitch{Float32,VDWMOD},
                                       ::Val{LJK}, ::Val{LJEXCL}, ::Val{DISP},
                                       ::Val{HAS_DC6}=Val(true)) where {CP,DPL,VDWMOD,LJK,LJEXCL,DISP,HAS_DC6}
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
                c6m = HAS_DC6 ? (s6i * (@inbounds ss6t[tyj])) : c6
            end
            inr6 = r2 < disp.rc2; inr6_pos = pos & inr6
            use = pos & (r2 < lrc2u) & !exl
            if (c6m != 0.0f0) | (c12 != 0.0f0) | (c6 != 0.0f0)
                ir6 = ir2 * ir2 * ir2; ir8 = ir6 * ir2
                pf6 = inr6 ? _f32_eval_disp_pf(disp, r2, 0.0f0, Val(false), Val(false)) : 0.0f0
                f += ifelse(use, c12 * ir6 * ir8, 0.0f0)
                f += ifelse(exl, ifelse(inr6, c6m * pf6, ifelse(pos, 6.0f0 * c6m * ir8, 0.0f0)),
                            ifelse(inr6_pos, -c6m * muladd(6.0f0, ir8, -pf6), 0.0f0))
                if HAS_DC6 && LJK != LJ_UNIFORM && (use & inr6_pos)
                    dc6 = c6 - c6m
                    abs(dc6) > 5.0f-7 * c6m && (f += _dc6_switch_f(dc6, r2, rinv, ir6, ir8, disp))
                end
            end
        elseif !exl && pos && (r2 < lrc2u)
            c6, c12 = (LJK == LJ_UNIFORM) ? (c6_u, c12_u) : _read_sljp2(ljp2, ti_off + tyj)
            ir6 = ir2 * ir2 * ir2
            flj = muladd(c12, ir6, -c6) * (ir6 * ir2)
            f += (VDWMOD == 0 ? flj : _f32_apply_ljsw(flj, r2, rinv, ir6, c6, c12, ljsw))
        end
    end
    return f
end

@inline function _dualrc_eval_lj(r2::Float32, rinv::Float32, ir2::Float32, ii::Int32, tyj::Int32,
                                 stb, ss6, c6_u::Float32, c12_u::Float32, c6m_u::Float32, ljp2, ss6t,
                                 disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD},
                                 ::Val{LJK}, ::Val{DISP}, ::Val{HAS_DC6}) where {DPL,VDWMOD,LJK,DISP,HAS_DC6}
    ti_off = (LJK == LJ_UNIFORM) ? Int32(0) : (@inbounds stb[ii])
    s6i = (DISP && HAS_DC6 && LJK == LJ_TABLE_SHARED) ? (@inbounds ss6[ii]) : 0.0f0
    return _f32_eval_fast_lj_ex(r2, rinv, ir2, 0.0f0, Int32(0), 0.0f0, ti_off,
                                (LJK == LJ_UNIFORM) ? Int32(0) : tyj, s6i, c6_u, c12_u, c6m_u,
                                ljp2, ss6t, disp, nothing, ljsw, 0.0f0,
                                Val(LJK), Val(DISP), Val(false), Val(false), Val(HAS_DC6), Val(false), Val(false))
end

# Shared inline dual-cutoff pair force evaluator with warp-uniform `CoulombOnly` fast path.
@inline function _dualrc_eval_pair(r2::Float32, qi::Float32, qj::Float32, tile_has_lj::Bool, pair_has_lj::Bool,
                                   ii::Int32, tyj::Int32, stb, ss6, c6_u::Float32, c12_u::Float32, c6m_u::Float32,
                                   ljp2, ss6t, rc_coul2::Float32, lrc2u::Float32, coul::CP, s_ctab, disp::DPL,
                                   ljsw::LJClusterSwitch{Float32,VDWMOD}, ::Val{LJK}, ::Val{DISP}, veo::Val{USE_EO},
                                   ::Val{COUL_LT_LJ}, ::Val{HAS_DC6}, ::Val{SMEM_C}) where {CP,DPL,VDWMOD,LJK,DISP,USE_EO,COUL_LT_LJ,HAS_DC6,SMEM_C}
    if !tile_has_lj
        if (r2 > 0.0f0) & (r2 < rc_coul2)
            f, _, _, _, _, _ = _f32_eval_fast_coul_smem(r2, qi, qj, coul, s_ctab, veo, Val(SMEM_C), Val(false))
            return true, f
        end
        return false, 0.0f0
    elseif COUL_LT_LJ
        if (r2 > 0.0f0) & (r2 < lrc2u)
            do_coul = r2 < rc_coul2
            if do_coul | pair_has_lj
                rinv = _rsqrt_ftz(r2); ir2 = rinv * rinv; f = 0.0f0
                if do_coul
                    if coul isa _FastCoulTab
                        pf = SMEM_C ? _eval_cubic_tab(s_ctab, coul.nbins, coul.inv_h, r2) : _eval_cubic_tab(coul.tab, coul.nbins, coul.inv_h, r2)
                        f = (qi * qj) * muladd(rinv, ir2, -pf)
                    else
                        fx_c, _ = _f32_eval_coul_fx(coul, r2, rinv, ir2, veo)
                        f = (qi * qj) * fx_c
                    end
                end
                pair_has_lj && (f += _dualrc_eval_lj(r2, rinv, ir2, ii, tyj, stb, ss6, c6_u, c12_u, c6m_u, ljp2, ss6t, disp, ljsw, Val(LJK), Val(DISP), Val(HAS_DC6)))
                return true, f
            end
        end
        return false, 0.0f0
    else
        if (r2 > 0.0f0) & (r2 < rc_coul2)
            f, rinv, ir2, _, _, _ = _f32_eval_fast_coul_smem(r2, qi, qj, coul, s_ctab, veo, Val(SMEM_C), Val(false))
            if (r2 < lrc2u) & pair_has_lj
                f += _dualrc_eval_lj(r2, rinv, ir2, ii, tyj, stb, ss6, c6_u, c12_u, c6m_u, ljp2, ss6t, disp, ljsw, Val(LJK), Val(DISP), Val(HAS_DC6))
            end
            return true, f
        end
        return false, 0.0f0
    end
end

@inline function _warp_cluster_lj8(i_lj_bits::UInt32)
    m = i_lj_bits
    m |= shfl_xor_sync(0xffffffff, m, UInt32(1))
    m |= shfl_xor_sync(0xffffffff, m, UInt32(2))
    m |= shfl_xor_sync(0xffffffff, m, UInt32(4))
    return m
end

# ---------- Tile-Split 2-Warp DualRC Clean Fast Kernel (64 thr, maxregs=64->72 spill-checked) ----------

@inline function _dualrc_clean_body!(fc_data, fc_scale::Float32, fc_stride::Int32,
                                     posq, ts, s6, sci, cjl, m8_fast, counts, box,
                                     ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32,
                                     lrc2u::Float32, coul::CP, disp::DPL,
                                     ljsw::LJClusterSwitch{Float32,VDWMOD},
                                     ::Val{LJK}, ::Val{DISP}, ::Val{ACC},
                                     ::Val{COUL_LT_LJ}, ::Val{HAS_DC6},
                                     ::Val{CTAB_CAP}, vtr, ::Val{VT}) where {CP,DPL,VDWMOD,LJK,DISP,ACC,COUL_LT_LJ,HAS_DC6,CTAB_CAP,VT}
    USE_EO = _f32_coul_use_eo(coul)
    NEED_SS6 = DISP && HAS_DC6 && (LJK == LJ_TABLE_SHARED)
    SMEM_C = (CTAB_CAP > 0) && (coul isa _FastCoulTab)
    rc_coul2 = coul.rc2

    S = blockIdx().y - Int32(1); part = blockIdx().x - Int32(1)
    @inbounds begin
        (S >= counts[CL_NS] || _list_invalid_or_promote!(counts)) && return
        e0, eb = _sci_range(sci, S + Int32(1))
    end
    e = e0 + Int32(1) + part
    e > eb && return

    tid = threadIdx().x - Int32(1)
    wj = tid >> Int32(5); lane = tid & Int32(31)
    ti = lane & Int32(7); tj_loc = lane >> Int32(3)

    OFF_SXQ  = 0
    OFF_SSH  = 16 * SUPER
    OFF_CTAB = OFF_SSH + 16 * 27
    OFF_STB  = OFF_CTAB + (SMEM_C ? 16 * CTAB_CAP : 0)
    OFF_SS6  = OFF_STB + (LJK == LJ_UNIFORM ? 0 : 4 * SUPER)
    OFF_SS6T = OFF_SS6 + (NEED_SS6 ? 4 * SUPER : 0)
    PAIR_BYTES = OFF_SS6T + (NEED_SS6 ? 4 * 32 : 0)
    TOTAL_U128 = cld(max(PAIR_BYTES, 3 * 2 * SUPER * 4), 16)

    smem   = CuStaticSharedArray(UInt128, TOTAL_U128)
    sxq    = _smem_vec(smem, UInt128, OFF_SXQ, SUPER)
    ssh    = _smem_vec(smem, UInt128, OFF_SSH, 27)
    s_ctab = _smem_vec(smem, UInt128, SMEM_C ? OFF_CTAB : 0, SMEM_C ? CTAB_CAP : 1)
    stb    = _smem_vec(smem, Int32, LJK == LJ_UNIFORM ? 0 : OFF_STB, LJK == LJ_UNIFORM ? 1 : SUPER)
    ss6    = _smem_vec(smem, Float32, NEED_SS6 ? OFF_SS6 : 0, NEED_SS6 ? SUPER : 1)
    ss6t   = _smem_vec(smem, Float32, NEED_SS6 ? OFF_SS6T : 0, NEED_SS6 ? 32 : 1)

    ts = CUDA.Const(ts); s6 = CUDA.Const(s6); s6t = CUDA.Const(s6t)
    cjl = CUDA.Const(cjl); m8_fast = CUDA.Const(m8_fast)

    i_lj_bits = UInt32(0)
    @inbounds begin
        a_loc = tid + Int32(1); a = S * Int32(SUPER) + a_loc
        pq = _ldg_v4f32(posq, a)
        _sts_v4f32!(sxq, a_loc, (pq[1], pq[2], pq[3], coul.C * pq[4]))
        if LJK != LJ_UNIFORM
            ty_a = Int32(ts[a])
            stb[a_loc] = ty_a != Int32(0) ? (ty_a - Int32(1)) * ntypes : Int32(-1)
            NEED_SS6 && (ss6[a_loc] = s6[a])
        end
        tid < Int32(27) && _sts_v4f32!(ssh, tid + Int32(1), _shift_vec_box(Float32, tid, box))
        if SMEM_C
            k = tid
            while k < coul.nbins
                _sts_v4f32!(s_ctab, k + Int32(1), _ldg_v4f32(coul.tab, k + Int32(1)))
                k += Int32(SUPER)
            end
        end
        if LJK == LJ_UNIFORM
            base_a = S * Int32(SUPER) + ti + Int32(1)
            Base.Cartesian.@nexprs 8 c -> begin
                Int32(ts[base_a + Int32((c - 1) * 8)]) != Int32(0) && (i_lj_bits |= (UInt32(1) << Int32(c - 1)))
            end
        elseif NEED_SS6 && tid < ntypes
            ss6t[tid + Int32(1)] = s6t[tid + Int32(1)]
        end
    end
    sync_threads()
    if LJK != LJ_UNIFORM
        @inbounds Base.Cartesian.@nexprs 8 c -> begin
            stb[Int32((c - 1) * 8) + ti + Int32(1)] >= Int32(0) && (i_lj_bits |= (UInt32(1) << Int32(c - 1)))
        end
    end
    cl_lj8 = _warp_cluster_lj8(i_lj_bits)

    c6_u = (LJK == LJ_UNIFORM) ? 6.0f0 * lj_u[1] : 0.0f0
    c12_u = (LJK == LJ_UNIFORM) ? 12.0f0 * lj_u[2] : 0.0f0
    c6m_u = (LJK == LJ_UNIFORM) ? lj_u[1] : 0.0f0; r_chk = 0.0f0; wt_acc = 0.0
    Base.Cartesian.@nexprs 8 c -> (fxi_c = 0.0f0; fyi_c = 0.0f0; fzi_c = 0.0f0)

    @inbounds begin
        while e <= eb
            imask = UInt32(m8_fast[Int32(2) * e - Int32(1) + wj])
            if imask != UInt32(0)
                ent = cjl[e]; cj = Int32(ent >> Int32(6)); sh_id = Int32((ent >> Int32(1)) & UInt32(31))
                js = cj * Int32(CLUSTER) + ((wj << Int32(2)) + tj_loc) + Int32(1)
                jpq = _ldg_v4f32(posq, js); tyj = Int32(ts[js])
                j_has_lj_warp = vote_any_sync(0xffffffff, tyj != Int32(0))
                ij_lj = (tyj != Int32(0)) ? i_lj_bits : UInt32(0)
                sh = _lds_v4f32(ssh, sh_id + Int32(1))
                xj = jpq[1] + sh[1]; yj = jpq[2] + sh[2]; zj = jpq[3] + sh[3]; qj = jpq[4]
                fjx = 0.0f0; fjy = 0.0f0; fjz = 0.0f0; wt_tile = 0.0f0

                Base.Cartesian.@nexprs 8 c -> begin
                    if ((imask >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                        ii = Int32((c - 1) * 8) + ti + Int32(1)
                        xi, yi, zi, qi = _lds_v4f32(sxq, ii)
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        tile_lj = j_has_lj_warp & (((cl_lj8 >> Int32(c - 1)) & UInt32(1)) != UInt32(0))
                        pair_lj = ((ij_lj >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                        act, f = _dualrc_eval_pair(r2, qi, qj, tile_lj, pair_lj, ii, tyj, stb, ss6,
                                                   c6_u, c12_u, c6m_u, ljp2, ss6t, rc_coul2, lrc2u,
                                                   coul, s_ctab, disp, ljsw, Val(LJK), Val(DISP),
                                                   Val(USE_EO), Val(COUL_LT_LJ), Val(HAS_DC6), Val(SMEM_C))
                        if act
                            VT && (wt_tile = muladd(f, r2, wt_tile))
                            fxp = f * dx; fyp = f * dy; fzp = f * dz
                            fxi_c += fxp; fyi_c += fyp; fzi_c += fzp
                            fjx -= fxp; fjy -= fyp; fjz -= fzp
                        end
                    end
                end
                VT && (wt_acc += Float64(wt_tile))

                r = _reduce3(fjx, fjy, fjz, ti)
                if (ti < Int32(3)) & (r != 0.0f0)
                    r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, js, ti, fc_stride), r, fc_scale, r_chk)
                end
            end
            e += gridDim().x
            wj = wj ⊻ Int32(1)
        end

        Base.Cartesian.@nexprs 8 c -> begin
            fxi_c = _reduce_i(fxi_c); fyi_c = _reduce_i(fyi_c); fzi_c = _reduce_i(fzi_c)
        end
        sync_threads()
        s_fx = _smem_mat(smem, Float32, 0, SUPER, 2)
        s_fy = _smem_mat(smem, Float32, 4 * SUPER * 2, SUPER, 2)
        s_fz = _smem_mat(smem, Float32, 8 * SUPER * 2, SUPER, 2)
        tid_e = threadIdx().x - Int32(1); lane_e = tid_e & Int32(31); wid_e = tid_e >> Int32(5)
        if lane_e < Int32(8)
            Base.Cartesian.@nexprs 8 c -> begin
                ii = Int32((c - 1) * 8) + lane_e + Int32(1)
                s_fx[ii, wid_e + Int32(1)] = fxi_c; s_fy[ii, wid_e + Int32(1)] = fyi_c; s_fz[ii, wid_e + Int32(1)] = fzi_c
            end
        end
        sync_threads()
        ai = (blockIdx().y - Int32(1)) * Int32(SUPER) + tid_e + Int32(1)
        fx_t = s_fx[tid_e + Int32(1), 1] + s_fx[tid_e + Int32(1), 2]
        fy_t = s_fy[tid_e + Int32(1), 1] + s_fy[tid_e + Int32(1), 2]
        fz_t = s_fz[tid_e + Int32(1), 1] + s_fz[tid_e + Int32(1), 2]
        fx_t != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(0), fc_stride), fx_t, fc_scale, r_chk))
        fy_t != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(1), fc_stride), fy_t, fc_scale, r_chk))
        fz_t != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(2), fc_stride), fz_t, fc_scale, r_chk))
        VT && (w64 = _warp_sum_f64(wt_acc); lane_e == Int32(0) && w64 != 0.0 && (Definitions.@red vtr[1] += w64))
        _latch_fixed_rchk!(counts, r_chk, fc_scale, Val(ACC))
    end
    return
end
function _cluster_pair_kernel_f32shift_dualrc_clean!(fc_data, fc_scale::Float32, fc_stride::Int32, posq, ts, s6, sci, cjl, m8_fast, counts, box, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, lrc2u::Float32, coul::CP, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD}, vlj::Val{LJK}, vd::Val{DISP}, vacc::Val{ACC}, vclt::Val{COUL_LT_LJ}, vh::Val{HAS_DC6}, vct::Val{CTAB_CAP}) where {CP,DPL,VDWMOD,LJK,DISP,ACC,COUL_LT_LJ,HAS_DC6,CTAB_CAP}
    _dualrc_clean_body!(fc_data, fc_scale, fc_stride, posq, ts, s6, sci, cjl, m8_fast, counts, box, ljp2, s6t, lj_u, ntypes, lrc2u, coul, disp, ljsw, vlj, vd, vacc, vclt, vh, vct, nothing, Val(false)); return
end
function _cluster_pair_kernel_f32shift_dualrc_clean!(fc_data, fc_scale::Float32, fc_stride::Int32, posq, ts, s6, sci, cjl, m8_fast, counts, box, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, lrc2u::Float32, coul::CP, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD}, vlj::Val{LJK}, vd::Val{DISP}, vacc::Val{ACC}, vclt::Val{COUL_LT_LJ}, vh::Val{HAS_DC6}, vct::Val{CTAB_CAP}, vtr, vvt::Val{VT}) where {CP,DPL,VDWMOD,LJK,DISP,ACC,COUL_LT_LJ,HAS_DC6,CTAB_CAP,VT}
    _dualrc_clean_body!(fc_data, fc_scale, fc_stride, posq, ts, s6, sci, cjl, m8_fast, counts, box, ljp2, s6t, lj_u, ntypes, lrc2u, coul, disp, ljsw, vlj, vd, vacc, vclt, vh, vct, vtr, vvt); return
end

@inline function _dualrc_slow_flat_body!(fc_data, fc_scale::Float32, fc_stride::Int32,
                                         posq, ts, s6, slow_tiles, counts, box,
                                         ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32,
                                         lrc2u::Float32, coul::CP, disp::DPL,
                                         ljsw::LJClusterSwitch{Float32,VDWMOD},
                                         ::Val{LJK}, ::Val{LJEXCL}, ::Val{DISP},
                                         ::Val{ACC}, ::Val{COUL_LT_LJ},
                                         ::Val{HAS_DC6}, vtr, ::Val{VT}) where {CP,DPL,VDWMOD,LJK,LJEXCL,DISP,ACC,COUL_LT_LJ,HAS_DC6,VT}
    @inbounds _list_invalid_or_promote!(counts) && return
    nslow = @inbounds counts[CL_NSLOW]
    tid = threadIdx().x - Int32(1); t = ((blockIdx().x - Int32(1)) * blockDim().x + tid) >> Int32(5)
    t >= nslow && return
    stride_t = (gridDim().x * blockDim().x) >> Int32(5)
    lane = tid & Int32(31); ti = lane & Int32(7); tj_loc = lane >> Int32(3)
    c6_u = (LJK == LJ_UNIFORM) ? 6.0f0 * lj_u[1] : 0.0f0
    c12_u = (LJK == LJ_UNIFORM) ? 12.0f0 * lj_u[2] : 0.0f0
    c6m_u = (LJK == LJ_UNIFORM) ? lj_u[1] : 0.0f0
    rc2_max = COUL_LT_LJ ? lrc2u : coul.rc2; r_chk = 0.0f0; wt_acc = 0.0
    b_self = (ti + Int32(1) + tj_loc) & Int32(7)
    src_minus = (((ti - Int32(1) - tj_loc) & Int32(7)) + (tj_loc << Int32(3)) + Int32(1)) % UInt32
    self_active = (tj_loc < Int32(3)) | (ti < Int32(4))
    mbit_self = min(ti, b_self) * Int32(8) + max(ti, b_self)
    ts = CUDA.Const(ts); s6 = CUDA.Const(s6); s6t = CUDA.Const(s6t)
    @inbounds begin
        while t < nslow
            w0, m64 = _ldg_v2u64(slow_tiles, t + Int32(1))
            ci = Int32(w0 & UInt64(0x0fffffff)); sh_id = Int32(w0 >> Int32(56))
            ai = ci * Int32(8) + ti + Int32(1)
            if sh_id == Int32(28)
                bi = ci * Int32(8) + b_self + Int32(1)
                ipq = _ldg_v4f32(posq, ai); jpq = _ldg_v4f32(posq, bi)
                dx = ipq[1] - jpq[1]; dy = ipq[2] - jpq[2]; dz = ipq[3] - jpq[3]
                r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                excluded = ((m64 >> mbit_self) & UInt64(1)) != UInt64(0)
                ok = self_active & (r2 < Inf32) & ((r2 > 0.0f0) | excluded)
                fxp = 0.0f0; fyp = 0.0f0; fzp = 0.0f0
                if ok & ((r2 < rc2_max) | excluded)
                    tyi = Int32(ts[ai]); tyj = Int32(ts[bi])
                    ti_off = tyi != Int32(0) ? (LJK == LJ_UNIFORM ? Int32(0) : (tyi - Int32(1)) * ntypes) : Int32(-1)
                    s6i = (DISP && HAS_DC6 && LJK == LJ_TABLE_SHARED && ti_off >= Int32(0)) ? s6[ai] : 0.0f0
                    f = _f32_eval_dualrc_slow(r2, coul.C * ipq[4], jpq[4], excluded, ti_off, tyj, s6i,
                                              c6_u, c12_u, c6m_u, lrc2u, ljp2, s6t, coul, disp, ljsw,
                                              Val(LJK), Val(LJEXCL), Val(DISP), Val(HAS_DC6))
                    VT && (wt_acc += Float64(f * r2))
                    fxp = f * dx; fyp = f * dy; fzp = f * dz
                end
                fxi = _reduce_i(fxp - shfl_sync(0xffffffff, fxp, src_minus))
                fyi = _reduce_i(fyp - shfl_sync(0xffffffff, fyp, src_minus))
                fzi = _reduce_i(fzp - shfl_sync(0xffffffff, fzp, src_minus))
                if tj_loc == Int32(0)
                    fxi != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(0), fc_stride), fxi, fc_scale, r_chk))
                    fyi != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(1), fc_stride), fyi, fc_scale, r_chk))
                    fzi != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(2), fc_stride), fzi, fc_scale, r_chk))
                end
            else
                j4 = Int32((w0 >> Int32(28)) & UInt64(0x0fffffff))
                cj = j4 >> Int32(1); wj = j4 & Int32(1); tj_s = (wj << Int32(2)) + tj_loc
                js = cj * Int32(8) + tj_s + Int32(1)
                ipq = _ldg_v4f32(posq, ai); jpq = _ldg_v4f32(posq, js)
                dx = ipq[1] - jpq[1]; dy = ipq[2] - jpq[2]; dz = ipq[3] - jpq[3]
                if sh_id != Int32(13)
                    if sh_id < Int32(27)
                        sh = _shift_vec_box(Float32, sh_id, box)
                        dx -= sh[1]; dy -= sh[2]; dz -= sh[3]
                    else
                        dx, dy, dz = _mic_vec_box_fast(Float32, dx, dy, dz, box)
                    end
                end
                r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                excluded = ((m64 >> (ti * Int32(8) + tj_s)) & UInt64(1)) != UInt64(0)
                ok = ((cj != ci) | (tj_s > ti)) & (r2 < Inf32) & ((r2 > 0.0f0) | excluded)
                fxp = 0.0f0; fyp = 0.0f0; fzp = 0.0f0
                if ok & ((r2 < rc2_max) | excluded)
                    tyi = Int32(ts[ai]); tyj = Int32(ts[js])
                    ti_off = tyi != Int32(0) ? (LJK == LJ_UNIFORM ? Int32(0) : (tyi - Int32(1)) * ntypes) : Int32(-1)
                    s6i = (DISP && HAS_DC6 && LJK == LJ_TABLE_SHARED && ti_off >= Int32(0)) ? s6[ai] : 0.0f0
                    f = _f32_eval_dualrc_slow(r2, coul.C * ipq[4], jpq[4], excluded, ti_off, tyj, s6i,
                                              c6_u, c12_u, c6m_u, lrc2u, ljp2, s6t, coul, disp, ljsw,
                                              Val(LJK), Val(LJEXCL), Val(DISP), Val(HAS_DC6))
                    VT && (wt_acc += Float64(f * r2))
                    fxp = f * dx; fyp = f * dy; fzp = f * dz
                end
                rj = _reduce3(-fxp, -fyp, -fzp, ti)
                if (ti < Int32(3)) & (rj != 0.0f0)
                    r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, js, ti, fc_stride), rj, fc_scale, r_chk)
                end
                fxi = _reduce_i(fxp); fyi = _reduce_i(fyp); fzi = _reduce_i(fzp)
                if tj_loc == Int32(0)
                    fxi != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(0), fc_stride), fxi, fc_scale, r_chk))
                    fyi != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(1), fc_stride), fyi, fc_scale, r_chk))
                    fzi != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(2), fc_stride), fzi, fc_scale, r_chk))
                end
            end
            t += stride_t
        end
        VT && (w64 = _warp_sum_f64(wt_acc); lane == Int32(0) && w64 != 0.0 && (Definitions.@red vtr[1] += w64))
        _latch_fixed_rchk!(counts, r_chk, fc_scale, Val(ACC))
    end
    return
end
function _cluster_pair_kernel_f32shift_dualrc_slow_flat!(fc_data, fc_scale::Float32, fc_stride::Int32, posq, ts, s6, slow_tiles, counts, box, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, lrc2u::Float32, coul::CP, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD}, vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP}, vacc::Val{ACC}, vclt::Val{COUL_LT_LJ}, vh::Val{HAS_DC6}) where {CP,DPL,VDWMOD,LJK,LJEXCL,DISP,ACC,COUL_LT_LJ,HAS_DC6}
    _dualrc_slow_flat_body!(fc_data, fc_scale, fc_stride, posq, ts, s6, slow_tiles, counts, box, ljp2, s6t, lj_u, ntypes, lrc2u, coul, disp, ljsw, vlj, vljx, vd, vacc, vclt, vh, nothing, Val(false)); return
end
function _cluster_pair_kernel_f32shift_dualrc_slow_flat!(fc_data, fc_scale::Float32, fc_stride::Int32, posq, ts, s6, slow_tiles, counts, box, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, lrc2u::Float32, coul::CP, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD}, vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP}, vacc::Val{ACC}, vclt::Val{COUL_LT_LJ}, vh::Val{HAS_DC6}, vtr, vvt::Val{VT}) where {CP,DPL,VDWMOD,LJK,LJEXCL,DISP,ACC,COUL_LT_LJ,HAS_DC6,VT}
    _dualrc_slow_flat_body!(fc_data, fc_scale, fc_stride, posq, ts, s6, slow_tiles, counts, box, ljp2, s6t, lj_u, ntypes, lrc2u, coul, disp, ljsw, vlj, vljx, vd, vacc, vclt, vh, vtr, vvt); return
end

# ---------- Non-Split DualRC Kernel (legacy signature preserved for `test_w2_dualrc_p5_gpu.jl`) ----------

@inline function _dualrc_legacy_body!(fc, posq, ts, s6, sci, cjl, m8, xid, masks, counts, box,
                                      ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, lrc2u::Float32,
                                      coul::CP, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD},
                                      rp2::Float32, ::Val{LJK}, ::Val{LJEXCL}, ::Val{DISP},
                                      ::Val{COUL_LT_LJ}, ::Val{TRI}) where {CP,DPL,VDWMOD,LJK,LJEXCL,DISP,COUL_LT_LJ,TRI}
    NWARP = (LJK == LJ_UNIFORM) ? 2 : 4
    USE_EO = (NWARP == 2) ? false : (!DISP && _f32_coul_use_eo(coul))
    S = blockIdx().y - Int32(1); part = blockIdx().x - Int32(1)
    @inbounds begin
        (S >= counts[CL_NS] || _list_invalid_or_promote!(counts)) && return
        e0, eb = _sci_range(sci, S + Int32(1))
    end
    tid = threadIdx().x - Int32(1); wid = tid >> Int32(5); lane = tid & Int32(31)
    ti = lane & Int32(7); tj_loc = lane >> Int32(3)
    if NWARP == 2
        wj = wid; e = e0 + Int32(1) + part; e > eb && return
    else
        wp = wid >> Int32(1); wj = wid & Int32(1)
        e_cta = e0 + Int32(1) + (part << Int32(1)); e_cta > eb && return
        e = e_cta + wp
    end

    OFF_SXQ = 0; OFF_SSH = 16 * SUPER; OFF_STB = OFF_SSH + 16 * 30
    OFF_SS6 = OFF_STB + (LJK == LJ_UNIFORM ? 0 : 4 * SUPER)
    OFF_SS6T = OFF_SS6 + ((DISP && LJK == LJ_TABLE_SHARED) ? 4 * SUPER : 0)
    OFF_SEB = OFF_SS6T + ((DISP && LJK == LJ_TABLE_SHARED) ? 4 * 32 : 0)
    PAIR_BYTES = OFF_SEB + 4
    OFF_SF = (NWARP == 2) ? 0 : cld(PAIR_BYTES, 16) * 16
    TOTAL_U128 = cld(max(PAIR_BYTES, OFF_SF + 3 * NWARP * SUPER * 4), 16)

    smem = CuStaticSharedArray(UInt128, TOTAL_U128)
    sxq  = _smem_vec(smem, UInt128, OFF_SXQ, SUPER)
    ssh  = _smem_vec(smem, UInt128, OFF_SSH, 30)
    stb  = _smem_vec(smem, Int32, LJK == LJ_UNIFORM ? 0 : OFF_STB, LJK == LJ_UNIFORM ? 1 : SUPER)
    ss6  = _smem_vec(smem, Float32, (DISP && LJK == LJ_TABLE_SHARED) ? OFF_SS6 : 0, (DISP && LJK == LJ_TABLE_SHARED) ? SUPER : 1)
    ss6t = _smem_vec(smem, Float32, (DISP && LJK == LJ_TABLE_SHARED) ? OFF_SS6T : 0, (DISP && LJK == LJ_TABLE_SHARED) ? 32 : 1)
    s_eb = _smem_vec(smem, Int32, OFF_SEB, 1)
    ts = CUDA.Const(ts); s6 = CUDA.Const(s6); s6t = CUDA.Const(s6t)
    cjl = CUDA.Const(cjl); m8 = CUDA.Const(m8); masks = CUDA.Const(masks); xid = CUDA.Const(xid)

    i_lj_bits = UInt32(0)
    @inbounds begin
        if (NWARP == 2) || (tid < Int32(SUPER))
            a_loc = tid + Int32(1); a = S * Int32(SUPER) + a_loc
            pq = _ldg_v4f32(posq, a)
            _sts_v4f32!(sxq, a_loc, (pq[1], pq[2], pq[3], coul.C * pq[4]))
            if LJK != LJ_UNIFORM
                ty_a = Int32(ts[a])
                stb[a_loc] = ty_a != Int32(0) ? (ty_a - Int32(1)) * ntypes : Int32(-1)
                DISP && (ss6[a_loc] = s6[a])
            end
        end
        if ((NWARP == 2) && tid < Int32(30)) || ((NWARP != 2) && tid >= Int32(SUPER) && tid < Int32(SUPER + 30))
            k_sh = (NWARP == 2) ? tid : (tid - Int32(SUPER))
            _sts_v4f32!(ssh, k_sh + Int32(1), _ssh_box_slot(Float32, k_sh, box))
        end
        if LJK == LJ_UNIFORM
            base_a = S * Int32(SUPER) + ti + Int32(1)
            Base.Cartesian.@nexprs 8 c -> begin
                Int32(ts[base_a + Int32((c - 1) * 8)]) != Int32(0) && (i_lj_bits |= (UInt32(1) << Int32(c - 1)))
            end
        elseif DISP && tid < ntypes
            ss6t[tid + Int32(1)] = s6t[tid + Int32(1)]
        end
        tid == Int32(0) && (s_eb[1] = eb)
    end
    sync_threads()
    if LJK != LJ_UNIFORM
        @inbounds Base.Cartesian.@nexprs 8 c -> begin
            stb[Int32((c - 1) * 8) + ti + Int32(1)] >= Int32(0) && (i_lj_bits |= (UInt32(1) << Int32(c - 1)))
        end
    end
    Base.Cartesian.@nexprs 8 c -> (fxi_c = 0.0f0; fyi_c = 0.0f0; fzi_c = 0.0f0)

    @inbounds begin
        while e <= s_eb[1]
            imask = UInt32(m8[Int32(2) * e - Int32(1) + wj])
            if imask != UInt32(0)
                ent = cjl[e]; cj = Int32(ent >> Int32(6)); sh_id = Int32((ent >> Int32(1)) & UInt32(31))
                lane_u = (NWARP == 2) ? ((threadIdx().x - Int32(1)) & Int32(31)) : lane
                js = cj * Int32(CLUSTER) + ((wj << Int32(2)) + ((NWARP == 2) ? (lane_u >> Int32(3)) : tj_loc)) + Int32(1)
                jpq = _ldg_v4f32(posq, js); tyj = Int32(ts[js])
                ij_lj = (tyj != Int32(0)) ? i_lj_bits : UInt32(0)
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
                            pair_lj = ((ij_lj >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                            tyj_use = (LJK == LJ_UNIFORM) ? Int32(0) : tyj
                            if COUL_LT_LJ
                                if (r2 > 0.0f0) & (r2 < lrc2u)
                                    do_coul = r2 < coul.rc2
                                    if do_coul | pair_lj
                                        rinv = _rsqrt_ftz(r2); ir2 = rinv * rinv; f = 0.0f0
                                        do_coul && (f = (qi * qj) * _f32_eval_coul_fx(coul, r2, rinv, ir2, Val(USE_EO))[1])
                                        pair_lj && (f += _dualrc_eval_lj(r2, rinv, ir2, ii, tyj_use, stb, ss6, 6.0f0 * lj_u[1], 12.0f0 * lj_u[2], lj_u[1], ljp2, ss6t, disp, ljsw, Val(LJK), Val(DISP), Val(true)))
                                        fxp = f * dx; fyp = f * dy; fzp = f * dz
                                        fxi_c += fxp; fyi_c += fyp; fzi_c += fzp; fjx -= fxp; fjy -= fyp; fjz -= fzp
                                    end
                                end
                            elseif (r2 > 0.0f0) & (r2 < coul.rc2)
                                f, rinv, ir2, _ = _f32_eval_fast_coul(r2, qi, qj, coul, Val(USE_EO))
                                (r2 < lrc2u) & pair_lj && (f += _dualrc_eval_lj(r2, rinv, ir2, ii, tyj_use, stb, ss6, 6.0f0 * lj_u[1], 12.0f0 * lj_u[2], lj_u[1], ljp2, ss6t, disp, ljsw, Val(LJK), Val(DISP), Val(true)))
                                fxp = f * dx; fyp = f * dy; fzp = f * dz
                                fxi_c += fxp; fyi_c += fyp; fzi_c += fzp; fjx -= fxp; fjy -= fyp; fjz -= fzp
                            end
                        end
                    end
                end
                sm_u = (NWARP == 2) ? (fsm >> Int32(8)) : sm
                if sm_u != UInt32(0)
                    ent2 = cjl[e]
                    xb = (ent2 & UInt32(1)) != UInt32(0) ? (xid[e] - Int32(1)) * Int32(8) : Int32(-1)
                    tyj_s = (NWARP == 2) ? Int32(ts[js]) : tyj
                    while sm_u != UInt32(0)
                        c0 = unsafe_trunc(Int32, trailing_zeros(sm_u)); sm_u &= sm_u - UInt32(1)
                        ii = (c0 << Int32(3)) + ti + Int32(1)
                        xi, yi, zi, qi = _lds_v4f32(sxq, ii)
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        if Int32((ent2 >> Int32(1)) & UInt32(31)) == Int32(27)
                            dx, dy, dz = TRI ? _mic_from_ssh(dx, dy, dz, ssh) : _mic_ortho_from_ssh(dx, dy, dz, ssh)
                        end
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        tj_s = (wj << Int32(2)) + ((NWARP == 2) ? (((threadIdx().x - Int32(1)) & Int32(31)) >> Int32(3)) : tj_loc)
                        excluded = xb >= Int32(0) ? (((masks[xb + c0 + Int32(1)] >> (ti * Int32(8) + tj_s)) & UInt64(1)) != UInt64(0)) : false
                        ok = ((Int32(ent2 >> Int32(6)) != ((NWARP == 2) ? (blockIdx().y - Int32(1)) : S) * Int32(8) + c0) | (tj_s > ti)) & (r2 < Inf32) & ((r2 > 0.0f0) | excluded)
                        if ok & ((r2 < rp2) | excluded)
                            ti_off = (LJK == LJ_UNIFORM) ? ((((i_lj_bits >> c0) & UInt32(1)) != UInt32(0)) ? Int32(0) : Int32(-1)) :
                                     (tyj_s != Int32(0) ? stb[ii] : Int32(-1))
                            s6i = (DISP && LJK == LJ_TABLE_SHARED && ti_off >= Int32(0)) ? ss6[ii] : 0.0f0
                            f = _f32_eval_dualrc_slow(r2, qi, qj, excluded, ti_off, tyj_s, s6i,
                                                      6.0f0 * lj_u[1], 12.0f0 * lj_u[2], lj_u[1], lrc2u, ljp2, ss6t, coul, disp, ljsw,
                                                      Val(LJK), Val(LJEXCL), Val(DISP))
                            fxp = f * dx; fyp = f * dy; fzp = f * dz
                            Base.Cartesian.@nif 8 d -> (c0 == Int32(d - 1)) d -> (fxi_d += fxp; fyi_d += fyp; fzi_d += fzp)
                            fjx -= fxp; fjy -= fyp; fjz -= fzp
                        end
                    end
                end
                r = _reduce3(fjx, fjy, fjz, ti)
                (ti < Int32(3)) & (r != 0.0f0) && (Definitions.@red fc[js, ti + Int32(1)] += _acc_force(fc, r))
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
        tid_e = threadIdx().x - Int32(1); lane_e = tid_e & Int32(31); wid_e = tid_e >> Int32(5)
        if lane_e < Int32(8)
            Base.Cartesian.@nexprs 8 c -> begin
                ii = Int32((c - 1) * 8) + lane_e + Int32(1)
                s_fx[ii, wid_e + Int32(1)] = fxi_c; s_fy[ii, wid_e + Int32(1)] = fyi_c; s_fz[ii, wid_e + Int32(1)] = fzi_c
            end
        end
        sync_threads()
        if (NWARP == 2) || (tid_e < Int32(SUPER))
            ai = (blockIdx().y - Int32(1)) * Int32(SUPER) + tid_e + Int32(1); k1 = tid_e + Int32(1)
            fx_t = NWARP == 2 ? (s_fx[k1, 1] + s_fx[k1, 2]) : ((s_fx[k1, 1] + s_fx[k1, 2]) + (s_fx[k1, 3] + s_fx[k1, 4]))
            fy_t = NWARP == 2 ? (s_fy[k1, 1] + s_fy[k1, 2]) : ((s_fy[k1, 1] + s_fy[k1, 2]) + (s_fy[k1, 3] + s_fy[k1, 4]))
            fz_t = NWARP == 2 ? (s_fz[k1, 1] + s_fz[k1, 2]) : ((s_fz[k1, 1] + s_fz[k1, 2]) + (s_fz[k1, 3] + s_fz[k1, 4]))
            fx_t != 0.0f0 && (Definitions.@red fc[ai, 1] += _acc_force(fc, fx_t))
            fy_t != 0.0f0 && (Definitions.@red fc[ai, 2] += _acc_force(fc, fy_t))
            fz_t != 0.0f0 && (Definitions.@red fc[ai, 3] += _acc_force(fc, fz_t))
        end
    end
    return nothing
end

function _cluster_pair_kernel_f32shift_dualrc!(fc, posq, ts, s6, sci, cjl, m8, xid, masks, counts, box::Union{NTuple{3,Float32},AbstractVector{Float32}}, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, lrc2u::Float32, coul::CP, disp::DPL, _nsplit_shift::Int32, rp2::Float32, vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP}, vclt::Val{COUL_LT_LJ}, ::Val{SLJP_CAP}) where {CP,DPL,LJK,LJEXCL,DISP,COUL_LT_LJ,SLJP_CAP}
    _dualrc_legacy_body!(fc, posq, ts, s6, sci, cjl, m8, xid, masks, counts, box, ljp2, s6t, lj_u, ntypes, lrc2u, coul, disp, no_lj_switch(Float32), rp2, vlj, vljx, vd, vclt, Val(false)); return
end
function _cluster_pair_kernel_f32shift_dualrc!(fc, posq, ts, s6, sci, cjl, m8, xid, masks, counts, box::Union{NTuple{3,Float32},TriclinicBox3{Float32},AbstractVector{Float32}}, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, lrc2u::Float32, coul::CP, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD}, _nsplit_shift::Int32, rp2::Float32, vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP}, vclt::Val{COUL_LT_LJ}, ::Val{SLJP_CAP}, vtri::Val{TRI}) where {CP,DPL,VDWMOD,LJK,LJEXCL,DISP,COUL_LT_LJ,SLJP_CAP,TRI}
    _dualrc_legacy_body!(fc, posq, ts, s6, sci, cjl, m8, xid, masks, counts, box, ljp2, s6t, lj_u, ntypes, lrc2u, coul, disp, ljsw, rp2, vlj, vljx, vd, vclt, vtri); return
end

# ---------- Dual-Cutoff Uniform LJ Cutoff Cache & Spill-Checked Launchers ----------

const _DUALRC_LRC2_CACHE = WeakKeyDict{Any,Float32}()
const _DUALRC_CLEAN_MR64_OK = Dict{Any,Bool}()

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
                ref = 0.0f0; break
            end
        end
    end
    _DUALRC_LRC2_CACHE[eng] = ref
    return ref
end

function _launch_dualrc_clean_mr!(fargs, ks::Int, ns::Int, mr::Int)
    if mr == 64
        k64 = @cuda launch=false maxregs=64 _cluster_pair_kernel_f32shift_dualrc_clean!(fargs...)
        ok = get!(_DUALRC_CLEAN_MR64_OK, k64.fun) do; CUDA.memory(k64).local == 0; end
        ok && (k64(fargs...; threads=SUPER, blocks=(ks, ns)); return nothing)
        mr = 72
    end
    mr == 72 ? (@cuda threads=SUPER blocks=(ks, ns) maxregs=72 _cluster_pair_kernel_f32shift_dualrc_clean!(fargs...)) :
    mr > 0 ? (@cuda threads=SUPER blocks=(ks, ns) maxregs=mr _cluster_pair_kernel_f32shift_dualrc_clean!(fargs...)) :
             (@cuda threads=SUPER blocks=(ks, ns) _cluster_pair_kernel_f32shift_dualrc_clean!(fargs...))
    return nothing
end

function _launch_f32shift_dualrc_split!(eng, lrc2u::Float32, mr::Int, ljk_use::Int, n_arg::Int32; trace::Bool=false)
    L = eng.list; _ensure_slow_stream!(eng)
    fc_data = _slot_fc_data(eng); fc_scale = _slot_force_scale(eng); fc_stride = Int32(size(fc_data, 1))
    c_fast = _select_f32_coul(eng.coul, eng.coul_tab, eng.dispersion, true, eng.coul_sq)
    d_fast = eng.dispersion ? _select_f32_disp(eng.disp, eng.disp_tab, true) : eng.disp
    ljp2_arg = (ljk_use == LJ_TABLE_SHARED && eng.ljp2_const !== nothing) ? eng.ljp2_const : eng.ljp2_act
    ts_arg = _use_ts8(eng) ? L.ts8 : L.ts; sci_arg = _wlist_sci(L)
    mr_clean = mr <= 0 ? 0 : min(64, mr); ks_clean = Int(_split_factor_64(L.NSmax, mr_clean))
    bl_slow = min(max(1, cld(L.slow_cap, 4)), 12 * Int(_device_caps()[1]))
    vct = (ljk_use == LJ_UNIFORM && c_fast isa _FastCoulTab && c_fast.nbins <= Int32(32)) ? Val(32) : Val(0)
    vlj = ljk_use == LJ_UNIFORM ? Val(LJ_UNIFORM) : Val(LJ_TABLE_SHARED)
    vljx = Val(eng.lj_excluded); vd = Val(eng.dispersion); vacc = _slot_accum_val(eng)
    vclt = Val(eng.coul.rc2 < lrc2u); vh = Val(eng.dispersion && eng.has_dc6)
    fargs = trace ? (fc_data, fc_scale, fc_stride, L.posq, ts_arg, L.s6, sci_arg, L.cjw, L.m8w_fast, L.counts, L.geom,
                     ljp2_arg, eng.s6t_act, eng.lj_uniform, n_arg, lrc2u, c_fast, d_fast, eng.ljsw, vlj, vd, vacc, vclt, vh, vct, eng.vtrace, Val(true)) :
                    (fc_data, fc_scale, fc_stride, L.posq, ts_arg, L.s6, sci_arg, L.cjw, L.m8w_fast, L.counts, L.geom,
                     ljp2_arg, eng.s6t_act, eng.lj_uniform, n_arg, lrc2u, c_fast, d_fast, eng.ljsw, vlj, vd, vacc, vclt, vh, vct)
    if eng.slow_stream !== nothing && eng.slow_ev_start !== nothing && eng.slow_ev_done !== nothing
        main_s = CUDA.stream()
        CUDA.record(eng.slow_ev_start, main_s); CUDA.wait(eng.slow_ev_start, eng.slow_stream)
        _launch_dualrc_clean_mr!(fargs, ks_clean, L.NSmax, mr_clean)
        GC.@preserve fc_data L ljp2_arg eng c_fast d_fast ts_arg begin
            sargs = (CUDA.cudaconvert(fc_data), fc_scale, fc_stride, CUDA.cudaconvert(L.posq), CUDA.cudaconvert(ts_arg),
                     CUDA.cudaconvert(L.s6), CUDA.cudaconvert(L.slow_tiles), CUDA.cudaconvert(L.counts),
                     CUDA.cudaconvert(L.geom), CUDA.cudaconvert(ljp2_arg), CUDA.cudaconvert(eng.s6t_act),
                     eng.lj_uniform, n_arg, lrc2u, CUDA.cudaconvert(c_fast), CUDA.cudaconvert(d_fast), eng.ljsw,
                     vlj, vljx, vd, vacc, vclt, vh)
            trace ? (@cuda threads=128 blocks=bl_slow stream=eng.slow_stream _cluster_pair_kernel_f32shift_dualrc_slow_flat!(sargs..., CUDA.cudaconvert(eng.vtrace), Val(true))) :
                    (@cuda threads=128 blocks=bl_slow stream=eng.slow_stream _cluster_pair_kernel_f32shift_dualrc_slow_flat!(sargs...))
        end
        CUDA.record(eng.slow_ev_done, eng.slow_stream); CUDA.wait(eng.slow_ev_done, main_s)
    else
        _launch_dualrc_clean_mr!(fargs, ks_clean, L.NSmax, mr_clean)
        sargs = (fc_data, fc_scale, fc_stride, L.posq, ts_arg, L.s6, L.slow_tiles, L.counts, L.geom,
                 ljp2_arg, eng.s6t_act, eng.lj_uniform, n_arg, lrc2u, c_fast, d_fast, eng.ljsw, vlj, vljx, vd, vacc, vclt, vh)
        trace ? (@cuda threads=128 blocks=bl_slow _cluster_pair_kernel_f32shift_dualrc_slow_flat!(sargs..., eng.vtrace, Val(true))) :
                (@cuda threads=128 blocks=bl_slow _cluster_pair_kernel_f32shift_dualrc_slow_flat!(sargs...))
    end
    return nothing
end

function _launch_f32shift_dualrc_disp!(eng, lst, rp2::Float32, mr::Int, ljk_use::Int, n_arg::Int32; trace::Bool=false)
    lrc2u = _dualrc_uniform_lrc2(eng); lrc2u > 0.0f0 || return false
    eng.dispersion && !isapprox(Float64(eng.disp.rc2), Float64(lrc2u); rtol=1e-6, atol=0.0) && return false
    L = eng.list; sciw, cjw, m8w, xidw = lst
    if m8w === L.m8w && L.slow_cap > 0
        _launch_f32shift_dualrc_split!(eng, lrc2u, mr, ljk_use, n_arg; trace); return true
    end
    trace && return false
    fc = _slot_forces(eng)
    c_fast = _select_f32_coul(eng.coul, eng.coul_tab, eng.dispersion, true, eng.coul_sq)
    d_fast = eng.dispersion ? _select_f32_disp(eng.disp, eng.disp_tab, true) : eng.disp
    ljp2_arg = (ljk_use == LJ_TABLE_SHARED && eng.ljp2_const !== nothing) ? eng.ljp2_const : eng.ljp2_act
    ts_arg = _use_ts8(eng) ? L.ts8 : L.ts
    vlj = ljk_use == LJ_UNIFORM ? Val(LJ_UNIFORM) : Val(LJ_TABLE_SHARED)
    vljx = Val(eng.lj_excluded); vd = Val(eng.dispersion); vclt = Val(eng.coul.rc2 < lrc2u)
    th = (ljk_use == LJ_UNIFORM) ? SUPER : (2 * SUPER)
    mr_u = (ljk_use == LJ_UNIFORM && mr > 0) ? min(L.triclinic ? 72 : 64, mr) : mr
    ks = (ljk_use == LJ_UNIFORM) ? Int(_split_factor_64(L.NSmax, mr_u)) : Int(_split_factor_128_interleaved(L.NSmax, mr_u))
    vtri = L.triclinic ? Val(true) : Val(false)
    args = (fc, L.posq, ts_arg, L.s6, sciw, cjw, m8w, xidw, L.masks, L.counts, L.geom, ljp2_arg, eng.s6t_act,
            eng.lj_uniform, n_arg, lrc2u, c_fast, d_fast, eng.ljsw, Int32(0), rp2, vlj, vljx, vd, vclt, Val(256), vtri)
    mr_u == 64 ? (@cuda threads=th blocks=(ks, L.NSmax) maxregs=64 _cluster_pair_kernel_f32shift_dualrc!(args...)) :
    mr_u == 72 ? (@cuda threads=th blocks=(ks, L.NSmax) maxregs=72 _cluster_pair_kernel_f32shift_dualrc!(args...)) :
    mr_u > 0 ? (@cuda threads=th blocks=(ks, L.NSmax) maxregs=mr_u _cluster_pair_kernel_f32shift_dualrc!(args...)) :
               (@cuda threads=th blocks=(ks, L.NSmax) _cluster_pair_kernel_f32shift_dualrc!(args...))
    return true
end
