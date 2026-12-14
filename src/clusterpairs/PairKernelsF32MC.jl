# =========================
#   Dedicated Lean F32 Direct-Space Kernels for NPT-MC (`f32shift_fast_scalar!` & `f32shift_energy_only!`)
# =========================
# Compile-time specialized for `VT=false`, `VDWMOD ∈ {0,1,2}`, `SAME_RC ∈ {true,false}`,
# `LJK ∈ {LJ_UNIFORM, LJ_TABLE_SHARED}` (with `sljp2_scalar_ok == true` for `LJ_TABLE_SHARED`):
# 1. `_cluster_pair_kernel_f32shift_fast_scalar!`: interleaved forces + Float64 scalar energy.
# 2. `_cluster_pair_kernel_f32shift_energy_only!`: zero-force scalar energy for OOP MC trials (`cond_flag`-safe).

@inline function _f32_mc_lj_en(r2::Float32, rinv::Float32, ir6::Float32,
                               c6_raw::Float32, c12_raw::Float32, esh::Float32,
                               ljsw::LJClusterSwitch{Float32,VDWMOD}) where {VDWMOD}
    if VDWMOD == 0
        return muladd(c12_raw, ir6, -c6_raw) * ir6 - esh
    elseif VDWMOD == 1
        u0 = c12_raw * (ir6 * ir6 - ljsw.C12) - c6_raw * (ir6 - ljsw.C6)
        rsw_lo = prevfloat(prevfloat(ljsw.rsw))
        _warp_any(r2 > rsw_lo * rsw_lo) || return u0
        xs = _fmax(muladd(r2, rinv, -ljsw.rsw), 0.0f0)
        xs2 = xs * xs; xs3 = xs2 * xs; xs4 = xs2 * xs2
        du = (12.0f0 * c12_raw) * muladd(0.25f0 * ljsw.B12, xs4, (1.0f0 / 3.0f0) * ljsw.A12 * xs3) -
             (6.0f0 * c6_raw) * muladd(0.25f0 * ljsw.B6, xs4, (1.0f0 / 3.0f0) * ljsw.A6 * xs3)
        return u0 + du
    else
        u0 = muladd(c12_raw, ir6, -c6_raw) * ir6
        rsw_lo = prevfloat(prevfloat(ljsw.rsw))
        _warp_any(r2 > rsw_lo * rsw_lo) || return u0
        t = _fmin(_fmax(muladd(r2, rinv, -ljsw.rsw) * ljsw.inv_d, 0.0f0), 1.0f0)
        t2 = t * t
        sw = muladd(t2 * t, muladd(t, muladd(-6.0f0, t, 15.0f0), -10.0f0), 1.0f0)
        return sw * u0
    end
end

@inline function _f32_mc_lj_fe(r2::Float32, rinv::Float32, ir2::Float32, ir6::Float32,
                               p6::Float32, p12::Float32, c6_raw::Float32, c12_raw::Float32,
                               esh::Float32, ljsw::LJClusterSwitch{Float32,VDWMOD}) where {VDWMOD}
    f0 = muladd(p12, ir6, -p6) * (ir6 * ir2)
    if VDWMOD == 0
        return f0, muladd(c12_raw, ir6, -c6_raw) * ir6 - esh
    elseif VDWMOD == 1
        u0 = c12_raw * (ir6 * ir6 - ljsw.C12) - c6_raw * (ir6 - ljsw.C6)
        rsw_lo = prevfloat(prevfloat(ljsw.rsw))
        _warp_any(r2 > rsw_lo * rsw_lo) || return f0, u0
        xs = _fmax(muladd(r2, rinv, -ljsw.rsw), 0.0f0)
        xs2 = xs * xs; xs3 = xs2 * xs; xs4 = xs2 * xs2
        df = p12 * muladd(ljsw.B12, xs3, ljsw.A12 * xs2) - p6 * muladd(ljsw.B6, xs3, ljsw.A6 * xs2)
        du = p12 * muladd(0.25f0 * ljsw.B12, xs4, (1.0f0 / 3.0f0) * ljsw.A12 * xs3) -
             p6 * muladd(0.25f0 * ljsw.B6, xs4, (1.0f0 / 3.0f0) * ljsw.A6 * xs3)
        return muladd(-df, rinv, f0), u0 + du
    else
        u0 = muladd(c12_raw, ir6, -c6_raw) * ir6
        rsw_lo = prevfloat(prevfloat(ljsw.rsw))
        _warp_any(r2 > rsw_lo * rsw_lo) || return f0, u0
        t = _fmin(_fmax(muladd(r2, rinv, -ljsw.rsw) * ljsw.inv_d, 0.0f0), 1.0f0)
        t2 = t * t; om = 1.0f0 - t
        sw = muladd(t2 * t, muladd(t, muladd(-6.0f0, t, 15.0f0), -10.0f0), 1.0f0)
        dsw = -30.0f0 * t2 * om * om * ljsw.inv_d
        return muladd(sw, f0, -(dsw * rinv) * u0), sw * u0
    end
end

@inline function _f32_mc_eval_slow_en(r2::Float32, qi::Float32, qj::Float32, excluded::Bool,
                                      ti_off::Int32, tyj::Int32, s6i::Float32,
                                      c6m_u::Float32, c12m_u::Float32, esh_u::Float32, irc6::Float32,
                                      rc_coul2::Float32, rc_lj2::Float32,
                                      ljp2, ss6t, coul::CP, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD},
                                      ::Val{LJK}, ::Val{LJEXCL}, ::Val{DISP}, ::Val{SHIFT},
                                      ::Val{COUL}, ::Val{HAS_DC6}, ::Val{SAME_RC}) where {CP,DPL,VDWMOD,LJK,LJEXCL,DISP,SHIFT,COUL,HAS_DC6,SAME_RC}
    pos = r2 > 0.0f0
    need_rinv = COUL || (VDWMOD != 0) || (DISP && HAS_DC6)
    rinv = (need_rinv && pos) ? _rsqrt_ftz(r2) : 0.0f0
    ir2 = need_rinv ? (rinv * rinv) : (pos ? _rcp_ftz(r2) : 0.0f0)
    inr_c = r2 < rc_coul2
    inr_c_pos = pos & inr_c
    inr_lj = (COUL && SAME_RC) ? inr_c : (r2 < rc_lj2)
    x_c = 0.0f0; en = 0.0f0
    if COUL
        x_c = inr_c ? _f32_coul_x(coul, r2) : 0.0f0
        pe = inr_c ? _f32_eval_coul_pe(coul, r2, x_c) : 0.0f0
        ex = ifelse(excluded, ifelse(inr_c, pe, ifelse(coul.has_mesh & pos, -rinv, 0.0f0)),
                    ifelse(inr_c_pos, rinv + pe - coul.eshift, 0.0f0))
        en = (qi * qj) * ex
    end
    if (ti_off >= Int32(0)) & (tyj != Int32(0))
        exl = LJEXCL & excluded
        if DISP
            if LJK == LJ_UNIFORM
                c6 = c6m_u; c12_raw = c12m_u; esh = esh_u; c6m = c6m_u
            else
                p6, p12 = _read_sljp2(ljp2, ti_off + tyj)
                c6 = p6; c12_raw = p12 * (1.0f0 / 12.0f0); esh = c12_raw * irc6 * irc6
                c6m = HAS_DC6 ? (s6i * (@inbounds ss6t[tyj])) : c6
            end
            inr_d = (COUL && SAME_RC) ? inr_c : (r2 < disp.rc2)
            use = pos & inr_lj & !exl
            if (c6m != 0.0f0) | (c12_raw != 0.0f0) | (c6 != 0.0f0)
                ir6 = ir2 * ir2 * ir2
                x_d = (_has_disp_x(disp) && inr_d) ? ((COUL && SAME_RC && _has_coul_x(coul)) ? x_c : muladd(r2, disp.sx, -1.0f0)) : 0.0f0
                pe6 = inr_d ? _f32_eval_disp_pe(disp, r2, x_d) : 0.0f0
                en += ifelse(use, c12_raw * ir6 * ir6 - esh, 0.0f0)
                en += ifelse(exl, ifelse(inr_d, c6m * pe6, ifelse(pos, c6m * ir6, 0.0f0)),
                             ifelse(pos & inr_d, -c6m * (ir6 - pe6), 0.0f0))
                if HAS_DC6 && LJK != LJ_UNIFORM && use
                    dc6 = c6 - c6m
                    abs(dc6) > 5.0f-7 * c6m && (en += _dc6_switch_e(dc6, r2, rinv, ir6, disp))
                end
            end
        elseif !exl && pos && inr_lj
            if LJK == LJ_UNIFORM
                c6_raw = c6m_u; c12_raw = c12m_u; esh = esh_u
            else
                p6, p12 = _read_sljp2(ljp2, ti_off + tyj)
                c6_raw = p6 * (1.0f0 / 6.0f0); c12_raw = p12 * (1.0f0 / 12.0f0)
                esh = (SHIFT && VDWMOD == 0) ? muladd(c12_raw, irc6, -c6_raw) * irc6 : 0.0f0
            end
            ir6 = ir2 * ir2 * ir2
            en += _f32_mc_lj_en(r2, rinv, ir6, c6_raw, c12_raw, esh, ljsw)
        end
    end
    return en
end

@inline function _f32_mc_eval_slow_fe(r2::Float32, qi::Float32, qj::Float32, excluded::Bool,
                                      ti_off::Int32, tyj::Int32, s6i::Float32,
                                      c6_u::Float32, c12_u::Float32, c6m_u::Float32, c12m_u::Float32,
                                      esh_u::Float32, irc6::Float32, rc_coul2::Float32, rc_lj2::Float32,
                                      ljp2, ss6t, coul::CP, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD},
                                      ::Val{LJK}, ::Val{LJEXCL}, ::Val{DISP}, ::Val{SHIFT},
                                      ::Val{COUL}, ::Val{HAS_DC6}, ::Val{SAME_RC}) where {CP,DPL,VDWMOD,LJK,LJEXCL,DISP,SHIFT,COUL,HAS_DC6,SAME_RC}
    pos = r2 > 0.0f0
    need_rinv = COUL || (VDWMOD != 0) || (DISP && HAS_DC6)
    rinv = (need_rinv && pos) ? _rsqrt_ftz(r2) : 0.0f0
    ir2 = need_rinv ? (rinv * rinv) : (pos ? _rcp_ftz(r2) : 0.0f0)
    inr_c = r2 < rc_coul2
    inr_c_pos = pos & inr_c
    inr_lj = (COUL && SAME_RC) ? inr_c : (r2 < rc_lj2)
    x_c = 0.0f0; f = 0.0f0; en = 0.0f0
    if COUL
        x_c = inr_c ? _f32_coul_x(coul, r2) : 0.0f0
        pf, pe = inr_c ? _f32_eval_coul_fe(coul, r2, x_c, Val(false)) : (0.0f0, 0.0f0)
        r3 = rinv * ir2
        fx = ifelse(excluded, ifelse(inr_c, -pf, ifelse(coul.has_mesh & pos, -r3, 0.0f0)),
                    ifelse(inr_c_pos, r3 - pf, 0.0f0))
        ex = ifelse(excluded, ifelse(inr_c, pe, ifelse(coul.has_mesh & pos, -rinv, 0.0f0)),
                    ifelse(inr_c_pos, rinv + pe - coul.eshift, 0.0f0))
        cq = qi * qj; f = cq * fx; en = cq * ex
    end
    if (ti_off >= Int32(0)) & (tyj != Int32(0))
        exl = LJEXCL & excluded
        if DISP
            if LJK == LJ_UNIFORM
                c6 = c6m_u; c12_p = c12_u; c12_raw = c12m_u; esh = esh_u; c6m = c6m_u
            else
                p6, p12 = _read_sljp2(ljp2, ti_off + tyj)
                c6 = p6; c12_p = p12; c12_raw = p12 * (1.0f0 / 12.0f0); esh = c12_raw * irc6 * irc6
                c6m = HAS_DC6 ? (s6i * (@inbounds ss6t[tyj])) : c6
            end
            inr_d = (COUL && SAME_RC) ? inr_c : (r2 < disp.rc2)
            use = pos & inr_lj & !exl
            if (c6m != 0.0f0) | (c12_raw != 0.0f0) | (c6 != 0.0f0)
                ir6 = ir2 * ir2 * ir2; ir8 = ir6 * ir2
                x_d = (_has_disp_x(disp) && inr_d) ? ((COUL && SAME_RC && _has_coul_x(coul)) ? x_c : muladd(r2, disp.sx, -1.0f0)) : 0.0f0
                pf6, pe6 = inr_d ? _f32_eval_disp_fe(disp, r2, x_d, Val(false)) : (0.0f0, 0.0f0)
                f += ifelse(use, c12_p * ir6 * ir8, 0.0f0)
                f += ifelse(exl, ifelse(inr_d, c6m * pf6, ifelse(pos, 6.0f0 * c6m * ir8, 0.0f0)),
                            ifelse(pos & inr_d, -c6m * muladd(6.0f0, ir8, -pf6), 0.0f0))
                en += ifelse(use, c12_raw * ir6 * ir6 - esh, 0.0f0)
                en += ifelse(exl, ifelse(inr_d, c6m * pe6, ifelse(pos, c6m * ir6, 0.0f0)),
                             ifelse(pos & inr_d, -c6m * (ir6 - pe6), 0.0f0))
                if HAS_DC6 && LJK != LJ_UNIFORM && use
                    dc6 = c6 - c6m
                    if abs(dc6) > 5.0f-7 * c6m
                        df_dc, de_dc = _dc6_switch_fe(dc6, r2, rinv, ir6, ir8, disp)
                        f += df_dc; en += de_dc
                    end
                end
            end
        elseif !exl && pos && inr_lj
            if LJK == LJ_UNIFORM
                p6 = c6_u; p12 = c12_u; c6_raw = c6m_u; c12_raw = c12m_u; esh = esh_u
            else
                p6, p12 = _read_sljp2(ljp2, ti_off + tyj)
                c6_raw = p6 * (1.0f0 / 6.0f0); c12_raw = p12 * (1.0f0 / 12.0f0)
                esh = (SHIFT && VDWMOD == 0) ? muladd(c12_raw, irc6, -c6_raw) * irc6 : 0.0f0
            end
            ir6 = ir2 * ir2 * ir2
            flj, elj = _f32_mc_lj_fe(r2, rinv, ir2, ir6, p6, p12, c6_raw, c12_raw, esh, ljsw)
            f += flj; en += elj
        end
    end
    return f, en
end

@inline _fill_ssh_30!(ssh, box, k_sh::Int32) = (@inbounds _sts_v4f32!(ssh, k_sh + Int32(1), _ssh_box_slot(Float32, k_sh, box)); nothing)
function _set_scalar_energy_kernel!(E_scalar, v::Float64); @inbounds E_scalar[1] = v; return nothing; end
function _set_scalar_energy_cond_kernel!(E_scalar, v::Float64, cond_flag, cond_idx::Int32)
    _cond_skip(cond_flag, cond_idx) && return
    @inbounds E_scalar[1] = v
    return nothing
end

# 1. Zero-Force, Zero-`fc`-Atomic Energy-Only Kernel (`f32shift_energy_only!`)
@inline function _f32shift_energy_only_body!(E_scalar, posq, ts, s6, sci, cjl, m8, xid, masks, counts,
                                            box::Union{NTuple{3,Float32},TriclinicBox3{Float32},AbstractVector{Float32}},
                                            ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, irc6::Float32,
                                            coul::CP, disp::DPL, rp2::Float32, ljsw::LJClusterSwitch{Float32,VDWMOD},
                                            lrc2u::Float32, ::Val{LJK}, ::Val{LJEXCL}, ::Val{DISP},
                                            ::Val{SHIFT}, ::Val{COUL}, ::Val{HAS_DC6}, ::Val{TRI},
                                            ::Val{SAME_RC}, cond_flag, cond_idx::Int32) where {CP,DPL,VDWMOD,LJK,LJEXCL,DISP,SHIFT,COUL,HAS_DC6,TRI,SAME_RC}
    _cond_skip(cond_flag, cond_idx) && return
    NWARP = (LJK == LJ_UNIFORM) ? 2 : 4; NEED_SS6 = DISP && HAS_DC6 && (LJK == LJ_TABLE_SHARED)
    DIRECT_IR2 = !COUL && (VDWMOD == 0) && !(DISP && HAS_DC6); SHARE_CX = COUL && _has_coul_x(coul)
    S = blockIdx().y - Int32(1); part = blockIdx().x - Int32(1)
    @inbounds begin
        (S >= counts[CL_NS] || _list_invalid(counts)) && return
        e0, eb = _sci_range(sci, S + Int32(1))
    end
    tid = threadIdx().x - Int32(1); wid = tid >> Int32(5); lane = tid & Int32(31)
    ti = lane & Int32(7); tj_loc = lane >> Int32(3)
    if NWARP == 2
        wj = wid; e = e0 + Int32(1) + part; e > eb && return
    else
        wp = wid >> Int32(1); wj = wid & Int32(1); e_cta = e0 + Int32(1) + (part << Int32(1)); e_cta > eb && return; e = e_cta + wp
    end
    OFF_SXQ = 0; OFF_SSH = 16 * SUPER; OFF_STB = OFF_SSH + 16 * 30
    OFF_SS6 = OFF_STB + (LJK == LJ_UNIFORM ? 0 : 4 * SUPER); OFF_SS6T = OFF_SS6 + (NEED_SS6 ? 4 * SUPER : 0)
    OFF_SE = cld(OFF_SS6T + (NEED_SS6 ? 4 * 32 : 0), 8) * 8; TOTAL_U128 = cld(OFF_SE + 8 * 4, 16)

    smem = CuStaticSharedArray(UInt128, TOTAL_U128)
    sxq = _smem_vec(smem, UInt128, OFF_SXQ, SUPER); ssh = _smem_vec(smem, UInt128, OFF_SSH, 30)
    stb = _smem_vec(smem, Int32, LJK == LJ_UNIFORM ? 0 : OFF_STB, LJK == LJ_UNIFORM ? 1 : SUPER)
    ss6 = _smem_vec(smem, Float32, NEED_SS6 ? OFF_SS6 : 0, NEED_SS6 ? SUPER : 1)
    ss6t = _smem_vec(smem, Float32, NEED_SS6 ? OFF_SS6T : 0, NEED_SS6 ? 32 : 1)
    s_e = _smem_vec(smem, Float64, OFF_SE, 4)
    ts = CUDA.Const(ts); s6 = CUDA.Const(s6); s6t = CUDA.Const(s6t)
    cjl = CUDA.Const(cjl); m8 = CUDA.Const(m8); masks = CUDA.Const(masks); xid = CUDA.Const(xid)

    i_lj_bits = UInt32(0)
    @inbounds begin
        if (NWARP == 2) || (tid < Int32(SUPER))
            a_loc = tid + Int32(1); a = S * Int32(SUPER) + a_loc
            pq = _ldg_v4f32(posq, a)
            _sts_v4f32!(sxq, a_loc, (pq[1], pq[2], pq[3], COUL ? coul.C * pq[4] : 0.0f0))
            if LJK != LJ_UNIFORM
                ty_a = ts[a]; stb[a_loc] = ty_a != Int32(0) ? (ty_a - Int32(1)) * ntypes : Int32(-1)
                NEED_SS6 && (ss6[a_loc] = s6[a])
            end
        elseif tid < Int32(SUPER + 30)
            _fill_ssh_30!(ssh, box, tid - Int32(SUPER))
        end
        (NWARP == 2 && tid < Int32(30)) && _fill_ssh_30!(ssh, box, tid)
        if LJK == LJ_UNIFORM
            base_a = S * Int32(SUPER) + ti + Int32(1)
            Base.Cartesian.@nexprs 8 c -> (ts[base_a + Int32((c - 1) * 8)] != Int32(0) && (i_lj_bits |= (UInt32(1) << Int32(c - 1))))
        elseif NEED_SS6 && tid < ntypes
            ss6t[tid + Int32(1)] = s6t[tid + Int32(1)]
        end
        tid < Int32(NWARP) && (s_e[tid + Int32(1)] = 0.0)
    end
    sync_threads()
    if LJK != LJ_UNIFORM
        @inbounds Base.Cartesian.@nexprs 8 c -> (stb[Int32((c - 1) * 8) + ti + Int32(1)] >= Int32(0) && (i_lj_bits |= (UInt32(1) << Int32(c - 1))))
    end
    c6m_u = lj_u[1]; c12m_u = lj_u[2]; esh_u = lj_u[4]
    rc_coul2 = COUL ? coul.rc2 : 0.0f0
    rc_lj2 = (LJK == LJ_UNIFORM) ? lj_u[3] : lrc2u
    rc2_max = SAME_RC ? (COUL ? rc_coul2 : rc_lj2) : max(rc_coul2, rc_lj2)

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
                ij_lj = (tyj != Int32(0)) ? i_lj_bits : UInt32(0)
                sm = _compute_slow_mask_f32(imask, ent, cj, sh_id, S, wj, lane, e, xid, masks)
                fmask = imask & (~sm)
                eff_fmask = COUL ? fmask : (fmask & ij_lj)
                fsm = eff_fmask | (sm << Int32(8)) | (ij_lj << Int32(16))
                sh = _lds_v4f32(ssh, sh_id + Int32(1))
                xj = jpq[1] + sh[1]; yj = jpq[2] + sh[2]; zj = jpq[3] + sh[3]; qj = jpq[4]
                e_tile = 0.0f0

                if (fsm & UInt32(0xff)) != UInt32(0)
                    Base.Cartesian.@nexprs 8 c -> begin
                        if ((fsm >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                            ii = Int32((c - 1) * 8) + ti + Int32(1)
                            xi, yi, zi, qi = _lds_v4f32(sxq, ii)
                            dx = xi - xj; dy = yi - yj; dz = zi - zj
                            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                            if (r2 > 0.0f0) & (r2 < rc2_max)
                                rinv = DIRECT_IR2 ? 0.0f0 : _rsqrt_ftz(r2)
                                x_c = 0.0f0; en = 0.0f0
                                if COUL && (SAME_RC || (r2 < rc_coul2))
                                    x_c = _f32_coul_x(coul, r2)
                                    en = (qi * qj) * (rinv + _f32_eval_coul_pe(coul, r2, x_c) - coul.eshift)
                                end
                                if (((fsm >> Int32(16 + c - 1)) & UInt32(1)) != UInt32(0)) && (SAME_RC || (r2 < rc_lj2))
                                    ir2 = DIRECT_IR2 ? _rcp_ftz(r2) : (rinv * rinv)
                                    ir6 = ir2 * ir2 * ir2
                                    if LJK == LJ_UNIFORM
                                        if DISP
                                            x_d = _has_disp_x(disp) ? ((SHARE_CX && SAME_RC) ? x_c : muladd(r2, disp.sx, -1.0f0)) : 0.0f0
                                            pe6 = _f32_eval_disp_pe(disp, r2, x_d)
                                            en += (c12m_u * ir6 * ir6 - esh_u) - c6m_u * (ir6 - pe6)
                                        else
                                            en += _f32_mc_lj_en(r2, rinv, ir6, c6m_u, c12m_u, esh_u, ljsw)
                                        end
                                    else
                                        p6, p12 = _ldg_v2f32(ljp2, stb[ii] + tyj)
                                        if DISP
                                            c12_raw = p12 * (1.0f0 / 12.0f0)
                                            c6m = HAS_DC6 ? (ss6[ii] * ss6t[tyj]) : p6
                                            x_d = _has_disp_x(disp) ? ((SHARE_CX && SAME_RC) ? x_c : muladd(r2, disp.sx, -1.0f0)) : 0.0f0
                                            pe6 = _f32_eval_disp_pe(disp, r2, x_d)
                                            en += (c12_raw * ir6 * ir6 - c12_raw * irc6 * irc6) - c6m * (ir6 - pe6)
                                            if HAS_DC6
                                                dc6 = p6 - c6m
                                                abs(dc6) > 5.0f-7 * c6m && (en += _dc6_switch_e(dc6, r2, rinv, ir6, disp))
                                            end
                                        else
                                            c6_raw = p6 * (1.0f0 / 6.0f0); c12_raw = p12 * (1.0f0 / 12.0f0)
                                            esh = (SHIFT && VDWMOD == 0) ? muladd(c12_raw, irc6, -c6_raw) * irc6 : 0.0f0
                                            en += _f32_mc_lj_en(r2, rinv, ir6, c6_raw, c12_raw, esh, ljsw)
                                        end
                                    end
                                end
                                e_tile += en
                            end
                        end
                    end
                end

                sm_u = (fsm >> Int32(8)) & UInt32(0xff)
                if sm_u != UInt32(0)
                    hasx2 = (ent & UInt32(1)) != UInt32(0)
                    xb = hasx2 ? (xid[e] - Int32(1)) * Int32(8) : Int32(0)
                    S8 = S * Int32(8); tj_s = (wj << Int32(2)) + tj_loc
                    while sm_u != UInt32(0)
                        c0 = unsafe_trunc(Int32, trailing_zeros(sm_u)); sm_u &= sm_u - UInt32(1)
                        ii = (c0 << Int32(3)) + ti + Int32(1)
                        xi, yi, zi, qi = _lds_v4f32(sxq, ii)
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        sh_id == Int32(27) && ((dx, dy, dz) = TRI ? _mic_from_ssh(dx, dy, dz, ssh) : _mic_ortho_from_ssh(dx, dy, dz, ssh))
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        excluded = hasx2 ? (((masks[xb + c0 + Int32(1)] >> (ti * Int32(8) + tj_s)) & UInt64(1)) != UInt64(0)) : false
                        ok = ((cj != S8 + c0) | (tj_s > ti)) & (r2 < Inf32) & ((r2 > 0.0f0) | excluded)
                        if ok & ((r2 < rp2) | excluded)
                            ti_off = (LJK == LJ_UNIFORM) ? ((((i_lj_bits >> c0) & UInt32(1)) != UInt32(0)) ? Int32(0) : Int32(-1)) :
                                     (tyj != Int32(0) ? stb[ii] : Int32(-1))
                            s6i = (NEED_SS6 && ti_off >= Int32(0)) ? ss6[ii] : 0.0f0
                            e_tile += _f32_mc_eval_slow_en(r2, qi, qj, excluded, ti_off, tyj, s6i,
                                                           c6m_u, c12m_u, esh_u, irc6, rc_coul2, rc_lj2, ljp2, ss6t, coul, disp, ljsw,
                                                           Val(LJK), Val(LJEXCL), Val(DISP), Val(SHIFT), Val(COUL), Val(HAS_DC6), Val(SAME_RC))
                        end
                    end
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
    end
    return
end

function _cluster_pair_kernel_f32shift_energy_only!(E_scalar, posq, ts, s6, sci, cjl, m8, xid, masks, counts, box::Union{NTuple{3,Float32},TriclinicBox3{Float32},AbstractVector{Float32}}, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, irc6::Float32, coul::CP, disp::DPL, rp2::Float32, vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP}, vsh::Val{SHIFT}) where {CP,DPL,LJK,LJEXCL,DISP,SHIFT}
    _f32shift_energy_only_body!(E_scalar, posq, ts, s6, sci, cjl, m8, xid, masks, counts, box, ljp2, s6t, lj_u, ntypes, irc6, coul, disp, rp2, no_lj_switch(Float32), coul.rc2, vlj, vljx, vd, vsh, Val(true), Val(true), Val(false), Val(true), nothing, Int32(0)); return
end
function _cluster_pair_kernel_f32shift_energy_only!(E_scalar, posq, ts, s6, sci, cjl, m8, xid, masks, counts, box::Union{NTuple{3,Float32},TriclinicBox3{Float32},AbstractVector{Float32}}, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, irc6::Float32, coul::CP, disp::DPL, rp2::Float32, vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP}, vsh::Val{SHIFT}, vc::Val{COUL}, vh::Val{HAS_DC6}, vtri::Val{TRI}) where {CP,DPL,LJK,LJEXCL,DISP,SHIFT,COUL,HAS_DC6,TRI}
    _f32shift_energy_only_body!(E_scalar, posq, ts, s6, sci, cjl, m8, xid, masks, counts, box, ljp2, s6t, lj_u, ntypes, irc6, coul, disp, rp2, no_lj_switch(Float32), COUL ? coul.rc2 : lj_u[3], vlj, vljx, vd, vsh, vc, vh, vtri, Val(true), nothing, Int32(0)); return
end
function _cluster_pair_kernel_f32shift_energy_only!(E_scalar, posq, ts, s6, sci, cjl, m8, xid, masks, counts, box::Union{NTuple{3,Float32},TriclinicBox3{Float32},AbstractVector{Float32}}, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, irc6::Float32, coul::CP, disp::DPL, rp2::Float32, ljsw::LJClusterSwitch{Float32,VDWMOD}, lrc2u::Float32, vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP}, vsh::Val{SHIFT}, vc::Val{COUL}, vh::Val{HAS_DC6}, vtri::Val{TRI}, vsame::Val{SAME_RC}, cond_flag, cond_idx::Int32) where {CP,DPL,VDWMOD,LJK,LJEXCL,DISP,SHIFT,COUL,HAS_DC6,TRI,SAME_RC}
    _f32shift_energy_only_body!(E_scalar, posq, ts, s6, sci, cjl, m8, xid, masks, counts, box, ljp2, s6t, lj_u, ntypes, irc6, coul, disp, rp2, ljsw, lrc2u, vlj, vljx, vd, vsh, vc, vh, vtri, vsame, cond_flag, cond_idx); return
end

# 2. Lean Interleaved Forces + Scalar Energy Kernel (`f32shift_fast_scalar!`)
@inline function _f32shift_fast_scalar_body!(fc, E_scalar, posq, ts, s6, sci, cjl, m8, xid, masks, counts,
                                            box::Union{NTuple{3,Float32},TriclinicBox3{Float32},AbstractVector{Float32}},
                                            ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, irc6::Float32,
                                            coul::CP, disp::DPL, rp2::Float32, ljsw::LJClusterSwitch{Float32,VDWMOD},
                                            lrc2u::Float32, ::Val{LJK}, ::Val{LJEXCL}, ::Val{DISP},
                                            ::Val{SHIFT}, ::Val{COUL}, ::Val{HAS_DC6}, ::Val{TRI},
                                            ::Val{SAME_RC}) where {CP,DPL,VDWMOD,LJK,LJEXCL,DISP,SHIFT,COUL,HAS_DC6,TRI,SAME_RC}
    NWARP = (LJK == LJ_UNIFORM) ? 2 : 4; NEED_SS6 = DISP && HAS_DC6 && (LJK == LJ_TABLE_SHARED)
    DIRECT_IR2 = !COUL && (VDWMOD == 0) && !(DISP && HAS_DC6); SHARE_CX = COUL && _has_coul_x(coul); USE_ILJ = (LJK == LJ_UNIFORM) || !COUL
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
        wp = wid >> Int32(1); wj = wid & Int32(1); e_cta = e0 + Int32(1) + (part << Int32(1)); e_cta > eb && return; e = e_cta + wp
    end
    OFF_SXQ = 0; OFF_SSH = 16 * SUPER; OFF_STB = OFF_SSH + 16 * 30
    OFF_SS6 = OFF_STB + (LJK == LJ_UNIFORM ? 0 : 4 * SUPER); OFF_SS6T = OFF_SS6 + (NEED_SS6 ? 4 * SUPER : 0)
    OFF_SE = cld(OFF_SS6T + (NEED_SS6 ? 4 * 32 : 0), 8) * 8; OFF_SEB = OFF_SE + 8 * 4
    TOTAL_U128 = cld(max(OFF_SEB + 4, 3 * NWARP * SUPER * 4), 16)

    smem = CuStaticSharedArray(UInt128, TOTAL_U128)
    sxq = _smem_vec(smem, UInt128, OFF_SXQ, SUPER); ssh = _smem_vec(smem, UInt128, OFF_SSH, 30)
    stb = _smem_vec(smem, Int32, LJK == LJ_UNIFORM ? 0 : OFF_STB, LJK == LJ_UNIFORM ? 1 : SUPER)
    ss6 = _smem_vec(smem, Float32, NEED_SS6 ? OFF_SS6 : 0, NEED_SS6 ? SUPER : 1)
    ss6t = _smem_vec(smem, Float32, NEED_SS6 ? OFF_SS6T : 0, NEED_SS6 ? 32 : 1)
    s_e = _smem_vec(smem, Float64, OFF_SE, 4); s_eb = _smem_vec(smem, Int32, OFF_SEB, 1)
    ts = CUDA.Const(ts); s6 = CUDA.Const(s6); s6t = CUDA.Const(s6t)
    cjl = CUDA.Const(cjl); m8 = CUDA.Const(m8); masks = CUDA.Const(masks); xid = CUDA.Const(xid)

    i_lj_bits = UInt32(0)
    @inbounds begin
        if (NWARP == 2) || (tid < Int32(SUPER))
            a_loc = tid + Int32(1); a = S * Int32(SUPER) + a_loc
            pq = _ldg_v4f32(posq, a)
            _sts_v4f32!(sxq, a_loc, (pq[1], pq[2], pq[3], COUL ? coul.C * pq[4] : 0.0f0))
            if LJK != LJ_UNIFORM
                ty_a = ts[a]; stb[a_loc] = ty_a != Int32(0) ? (ty_a - Int32(1)) * ntypes : Int32(-1)
                NEED_SS6 && (ss6[a_loc] = s6[a])
            end
        elseif tid < Int32(SUPER + 30)
            _fill_ssh_30!(ssh, box, tid - Int32(SUPER))
        end
        (NWARP == 2 && tid < Int32(30)) && _fill_ssh_30!(ssh, box, tid)
        if LJK == LJ_UNIFORM
            base_a = S * Int32(SUPER) + ti + Int32(1)
            Base.Cartesian.@nexprs 8 c -> (ts[base_a + Int32((c - 1) * 8)] != Int32(0) && (i_lj_bits |= (UInt32(1) << Int32(c - 1))))
        elseif NEED_SS6 && tid < ntypes
            ss6t[tid + Int32(1)] = s6t[tid + Int32(1)]
        end
        tid == Int32(0) && (s_eb[1] = eb)
        tid < Int32(NWARP) && (s_e[tid + Int32(1)] = 0.0)
    end
    sync_threads()
    if USE_ILJ && (LJK != LJ_UNIFORM)
        @inbounds Base.Cartesian.@nexprs 8 c -> (stb[Int32((c - 1) * 8) + ti + Int32(1)] >= Int32(0) && (i_lj_bits |= (UInt32(1) << Int32(c - 1))))
    end
    Base.Cartesian.@nexprs 8 c -> (fxi_c = 0.0f0; fyi_c = 0.0f0; fzi_c = 0.0f0)
    rc_coul2 = COUL ? coul.rc2 : 0.0f0
    rc_lj2 = (LJK == LJ_UNIFORM) ? lj_u[3] : lrc2u
    rc2_max = SAME_RC ? (COUL ? rc_coul2 : rc_lj2) : max(rc_coul2, rc_lj2)

    @inbounds begin
        while e <= s_eb[1]
            imask = UInt32(m8[Int32(2) * e - Int32(1) + wj])
            if imask != UInt32(0)
                ent = cjl[e]; cj = Int32(ent >> Int32(6)); sh_id = Int32((ent >> Int32(1)) & UInt32(31))
                js = cj * Int32(CLUSTER) + ((wj << Int32(2)) + tj_loc) + Int32(1)
                jpq = _ldg_v4f32(posq, js); tyj = ts[js]
                ij_lj = (USE_ILJ && tyj != Int32(0)) ? i_lj_bits : UInt32(0)
                sm = _compute_slow_mask_f32(imask, ent, cj, sh_id, S, wj, lane, e, xid, masks)
                fmask = imask & (~sm); eff_fmask = COUL ? fmask : (fmask & ij_lj)
                fsm = eff_fmask | (sm << Int32(8)) | (LJK == LJ_UNIFORM ? (ij_lj << Int32(16)) : UInt32(0))
                sh = _lds_v4f32(ssh, sh_id + Int32(1))
                xj = jpq[1] + sh[1]; yj = jpq[2] + sh[2]; zj = jpq[3] + sh[3]; qj = jpq[4]
                fjx = 0.0f0; fjy = 0.0f0; fjz = 0.0f0; e_tile = 0.0f0

                if (fsm & UInt32(0xff)) != UInt32(0)
                    Base.Cartesian.@nexprs 8 c -> begin
                        if ((fsm >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                            ii = Int32((c - 1) * 8) + ti + Int32(1)
                            xi, yi, zi, qi = _lds_v4f32(sxq, ii)
                            dx = xi - xj; dy = yi - yj; dz = zi - zj
                            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                            if (r2 > 0.0f0) & (r2 < rc2_max)
                                rinv = DIRECT_IR2 ? 0.0f0 : _rsqrt_ftz(r2)
                                ir2 = DIRECT_IR2 ? _rcp_ftz(r2) : (rinv * rinv)
                                x_c = 0.0f0; f = 0.0f0; en = 0.0f0
                                if COUL && (SAME_RC || (r2 < rc_coul2))
                                    x_c = _f32_coul_x(coul, r2)
                                    pf, pe = _f32_eval_coul_fe(coul, r2, x_c, Val(false))
                                    cq = qi * qj; f = cq * muladd(rinv, ir2, -pf); en = cq * (rinv + pe - coul.eshift)
                                end
                                if SAME_RC || (r2 < rc_lj2)
                                    if LJK == LJ_UNIFORM
                                        if ((fsm >> Int32(16 + c - 1)) & UInt32(1)) != UInt32(0)
                                            ir6 = ir2 * ir2 * ir2
                                            if DISP
                                                ir8 = ir6 * ir2
                                                x_d = _has_disp_x(disp) ? ((SHARE_CX && SAME_RC) ? x_c : muladd(r2, disp.sx, -1.0f0)) : 0.0f0
                                                pf6, pe6 = _f32_eval_disp_fe(disp, r2, x_d, Val(false))
                                                f = muladd((12.0f0 * lj_u[2]) * ir6, ir8, muladd(-lj_u[1], muladd(6.0f0, ir8, -pf6), f))
                                                en += (lj_u[2] * ir6 * ir6 - lj_u[4]) - lj_u[1] * (ir6 - pe6)
                                            else
                                                flj, elj = _f32_mc_lj_fe(r2, rinv, ir2, ir6, 6.0f0 * lj_u[1], 12.0f0 * lj_u[2], lj_u[1], lj_u[2], lj_u[4], ljsw)
                                                f += flj; en += elj
                                            end
                                        end
                                    elseif tyj != Int32(0)
                                        ti_off = stb[ii]
                                        if ti_off >= Int32(0)
                                            ir6 = ir2 * ir2 * ir2
                                            p6, p12 = _ldg_v2f32(ljp2, ti_off + tyj)
                                            if DISP
                                                c6m = HAS_DC6 ? (ss6[ii] * ss6t[tyj]) : p6; ir8 = ir6 * ir2
                                                x_d = _has_disp_x(disp) ? ((SHARE_CX && SAME_RC) ? x_c : muladd(r2, disp.sx, -1.0f0)) : 0.0f0
                                                pf6, pe6 = _f32_eval_disp_fe(disp, r2, x_d, Val(false))
                                                c12_raw = p12 * (1.0f0 / 12.0f0)
                                                f = muladd(p12 * ir6, ir8, muladd(-c6m, muladd(6.0f0, ir8, -pf6), f))
                                                en += (c12_raw * ir6 * ir6 - c12_raw * irc6 * irc6) - c6m * (ir6 - pe6)
                                                if HAS_DC6
                                                    dc6 = p6 - c6m
                                                    if abs(dc6) > 5.0f-7 * c6m
                                                        df_dc, de_dc = _dc6_switch_fe(dc6, r2, rinv, ir6, ir8, disp)
                                                        f += df_dc; en += de_dc
                                                    end
                                                end
                                            else
                                                c6_raw = p6 * (1.0f0 / 6.0f0); c12_raw = p12 * (1.0f0 / 12.0f0)
                                                esh = (SHIFT && VDWMOD == 0) ? muladd(c12_raw, irc6, -c6_raw) * irc6 : 0.0f0
                                                flj, elj = _f32_mc_lj_fe(r2, rinv, ir2, ir6, p6, p12, c6_raw, c12_raw, esh, ljsw)
                                                f += flj; en += elj
                                            end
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

                sm_u = (fsm >> Int32(8)) & UInt32(0xff)
                if sm_u != UInt32(0)
                    hasx2 = (ent & UInt32(1)) != UInt32(0)
                    xb = hasx2 ? (xid[e] - Int32(1)) * Int32(8) : Int32(0)
                    S8 = S * Int32(8); tj_s = (wj << Int32(2)) + tj_loc
                    while sm_u != UInt32(0)
                        c0 = unsafe_trunc(Int32, trailing_zeros(sm_u)); sm_u &= sm_u - UInt32(1)
                        ii = (c0 << Int32(3)) + ti + Int32(1)
                        xi, yi, zi, qi = _lds_v4f32(sxq, ii)
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        sh_id == Int32(27) && ((dx, dy, dz) = TRI ? _mic_from_ssh(dx, dy, dz, ssh) : _mic_ortho_from_ssh(dx, dy, dz, ssh))
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        excluded = hasx2 ? (((masks[xb + c0 + Int32(1)] >> (ti * Int32(8) + tj_s)) & UInt64(1)) != UInt64(0)) : false
                        ok = ((cj != S8 + c0) | (tj_s > ti)) & (r2 < Inf32) & ((r2 > 0.0f0) | excluded)
                        if ok & ((r2 < rp2) | excluded)
                            ti_off = (LJK == LJ_UNIFORM) ? ((((i_lj_bits >> c0) & UInt32(1)) != UInt32(0)) ? Int32(0) : Int32(-1)) :
                                     (tyj != Int32(0) ? stb[ii] : Int32(-1))
                            s6i = (NEED_SS6 && ti_off >= Int32(0)) ? ss6[ii] : 0.0f0
                            f, en = _f32_mc_eval_slow_fe(r2, qi, qj, excluded, ti_off, tyj, s6i,
                                                         6.0f0 * lj_u[1], 12.0f0 * lj_u[2], lj_u[1], lj_u[2], lj_u[4],
                                                         irc6, rc_coul2, rc_lj2, ljp2, ss6t, coul, disp, ljsw,
                                                         Val(LJK), Val(LJEXCL), Val(DISP), Val(SHIFT), Val(COUL), Val(HAS_DC6), Val(SAME_RC))
                            fxp = f * dx; fyp = f * dy; fzp = f * dz
                            Base.Cartesian.@nif 8 d -> (c0 == Int32(d - 1)) d -> (fxi_d += fxp; fyi_d += fyp; fzi_d += fzp)
                            fjx -= fxp; fjy -= fyp; fjz -= fzp; e_tile += en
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
        sync_threads()
        s_f = _smem_mat(smem, Float32, 0, 3 * NWARP, SUPER)
        tid_e = threadIdx().x - Int32(1); lane_e = tid_e & Int32(31); wid_e = tid_e >> Int32(5)
        if lane_e < Int32(8)
            Base.Cartesian.@nexprs 8 c -> begin
                ii = Int32((c - 1) * 8) + lane_e + Int32(1)
                s_f[wid_e + Int32(1), ii] = fxi_c; s_f[wid_e + Int32(NWARP + 1), ii] = fyi_c; s_f[wid_e + Int32(2 * NWARP + 1), ii] = fzi_c
            end
        end
        sync_threads()
        if (NWARP == 2) || (tid_e < Int32(SUPER))
            ai = (blockIdx().y - Int32(1)) * Int32(SUPER) + tid_e + Int32(1)
            if NWARP == 2
                idx_e = tid_e + Int32(1)
                fx_t = s_f[1, idx_e] + s_f[2, idx_e]; fy_t = s_f[3, idx_e] + s_f[4, idx_e]; fz_t = s_f[5, idx_e] + s_f[6, idx_e]
            else
                s_fv4 = _smem_vec(smem, UInt128, 0, 3 * SUPER); b3 = Int32(3) * tid_e
                vx = _lds_v4f32(s_fv4, b3 + Int32(1)); vy = _lds_v4f32(s_fv4, b3 + Int32(2)); vz = _lds_v4f32(s_fv4, b3 + Int32(3))
                fx_t = (vx[1] + vx[2]) + (vx[3] + vx[4]); fy_t = (vy[1] + vy[2]) + (vy[3] + vy[4]); fz_t = (vz[1] + vz[2]) + (vz[3] + vz[4])
            end
            fx_t != 0.0f0 && (Definitions.@red fc[ai, 1] += _acc_force(fc, fx_t))
            fy_t != 0.0f0 && (Definitions.@red fc[ai, 2] += _acc_force(fc, fy_t))
            fz_t != 0.0f0 && (Definitions.@red fc[ai, 3] += _acc_force(fc, fz_t))
        end
    end
    return
end

function _cluster_pair_kernel_f32shift_fast_scalar!(fc, E_scalar, posq, ts, s6, sci, cjl, m8, xid, masks, counts, box::Union{NTuple{3,Float32},TriclinicBox3{Float32},AbstractVector{Float32}}, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, irc6::Float32, coul::CP, disp::DPL, rp2::Float32, vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP}, vsh::Val{SHIFT}) where {CP,DPL,LJK,LJEXCL,DISP,SHIFT}
    _f32shift_fast_scalar_body!(fc, E_scalar, posq, ts, s6, sci, cjl, m8, xid, masks, counts, box, ljp2, s6t, lj_u, ntypes, irc6, coul, disp, rp2, no_lj_switch(Float32), coul.rc2, vlj, vljx, vd, vsh, Val(true), Val(true), Val(false), Val(true)); return
end
function _cluster_pair_kernel_f32shift_fast_scalar!(fc, E_scalar, posq, ts, s6, sci, cjl, m8, xid, masks, counts, box::Union{NTuple{3,Float32},TriclinicBox3{Float32},AbstractVector{Float32}}, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, irc6::Float32, coul::CP, disp::DPL, rp2::Float32, vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP}, vsh::Val{SHIFT}, vc::Val{COUL}, vh::Val{HAS_DC6}, vtri::Val{TRI}) where {CP,DPL,LJK,LJEXCL,DISP,SHIFT,COUL,HAS_DC6,TRI}
    _f32shift_fast_scalar_body!(fc, E_scalar, posq, ts, s6, sci, cjl, m8, xid, masks, counts, box, ljp2, s6t, lj_u, ntypes, irc6, coul, disp, rp2, no_lj_switch(Float32), COUL ? coul.rc2 : lj_u[3], vlj, vljx, vd, vsh, vc, vh, vtri, Val(true)); return
end
function _cluster_pair_kernel_f32shift_fast_scalar!(fc, E_scalar, posq, ts, s6, sci, cjl, m8, xid, masks, counts, box::Union{NTuple{3,Float32},TriclinicBox3{Float32},AbstractVector{Float32}}, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, irc6::Float32, coul::CP, disp::DPL, rp2::Float32, ljsw::LJClusterSwitch{Float32,VDWMOD}, lrc2u::Float32, vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP}, vsh::Val{SHIFT}, vc::Val{COUL}, vh::Val{HAS_DC6}, vtri::Val{TRI}, vsame::Val{SAME_RC}) where {CP,DPL,VDWMOD,LJK,LJEXCL,DISP,SHIFT,COUL,HAS_DC6,TRI,SAME_RC}
    _f32shift_fast_scalar_body!(fc, E_scalar, posq, ts, s6, sci, cjl, m8, xid, masks, counts, box, ljp2, s6t, lj_u, ntypes, irc6, coul, disp, rp2, ljsw, lrc2u, vlj, vljx, vd, vsh, vc, vh, vtri, vsame); return
end

# ---------- Eligibility & Launch Helpers ----------

@inline function _can_f32shift_mc_fast(eng::ClusterPairEngine{Float32})
    _use_f32_shift_active(eng) || return false
    swm = _lj_switch_mode(eng.ljsw)
    (swm == 0 || ((swm == 1 || swm == 2) && !eng.dispersion)) || return false
    ljk = eng.ljk_act
    (ljk == LJ_UNIFORM || (ljk == LJ_TABLE_SHARED && eng.sljp2_scalar_ok)) || return false
    return eng.same_rc || (ljk == LJ_UNIFORM ? (eng.lj_uniform[3] > 0.0f0) : (eng.lrc2u > 0.0f0))
end
@inline _can_f32shift_mc_fast(::ClusterPairEngine) = false

function _launch_f32shift_fast_scalar!(eng::ClusterPairEngine{Float32}, lst, rp2::Float32,
                                       mr::Int, ljk_use::Int, n_arg::Int32)
    L = eng.list; fc = _slot_forces(eng); sciw, cjw, m8w, xidw = lst
    sh = eng.irc6 != 0.0f0
    th = (ljk_use == LJ_UNIFORM) ? SUPER : (2 * SUPER)
    ks = (ljk_use == LJ_UNIFORM) ? Int(_split_factor_64(L.NSmax, mr)) : Int(_split_factor_128_interleaved(L.NSmax, mr))
    vlj = (ljk_use == LJ_UNIFORM) ? Val(LJ_UNIFORM) : Val(LJ_TABLE_SHARED)
    lj_u_arg = (ljk_use == LJ_UNIFORM) ? eng.lj_uniform : (0.0f0, 0.0f0, eng.lrc2u, 0.0f0)
    c_arg = eng.coulomb ? _select_f32_coul(eng.coul, eng.coul_tab, eng.dispersion, false) : eng.coul
    d_arg = eng.dispersion ? _select_f32_disp(eng.disp, eng.disp_tab, false) : eng.disp
    same_rc = eng.same_rc || (ljk_use == LJ_UNIFORM && (!eng.coulomb || eng.lj_uniform[3] == eng.coul.rc2))
    args = (fc, eng.E_scalar, L.posq, L.ts, L.s6, sciw, cjw, m8w, xidw, L.masks, L.counts, L.geom,
            eng.ljp2_act, eng.s6t_act, lj_u_arg, n_arg, eng.irc6, c_arg, d_arg, rp2, eng.ljsw, eng.lrc2u,
            vlj, Val(eng.lj_excluded), Val(eng.dispersion), Val(sh), Val(eng.coulomb), Val(eng.has_dc6),
            Val(L.triclinic), Val(same_rc))
    mr == 64 ? (@cuda threads=th blocks=(ks, L.NSmax) maxregs=64 _cluster_pair_kernel_f32shift_fast_scalar!(args...)) :
    mr == 72 ? (@cuda threads=th blocks=(ks, L.NSmax) maxregs=72 _cluster_pair_kernel_f32shift_fast_scalar!(args...)) :
    mr > 0 ? (@cuda threads=th blocks=(ks, L.NSmax) maxregs=mr _cluster_pair_kernel_f32shift_fast_scalar!(args...)) :
             (@cuda threads=th blocks=(ks, L.NSmax) _cluster_pair_kernel_f32shift_fast_scalar!(args...))
    return nothing
end

function enqueue_pairs_energy_only!(eng::ClusterPairEngine{Float32}, E_self::Float64;
                                    lst=:live, geom=eng.list.geom,
                                    cond_flag=nothing, cond_idx::Int32=Int32(0))
    L = eng.list
    if cond_flag === nothing
        @cuda threads=1 blocks=1 _set_scalar_energy_kernel!(eng.E_scalar, E_self)
    else
        @cuda threads=1 blocks=1 _set_scalar_energy_cond_kernel!(eng.E_scalar, E_self, cond_flag, cond_idx)
    end
    L.NSmax == 0 && return nothing
    wl = _unpack_wlist(L, lst)
    L.c_size == Int32(4) && return _launch_c4_energy_only!(eng, eng.E_scalar, L.posq, geom, wl...; cond_flag, cond_idx)
    sciw, cjw, m8w, xidw = wl
    rp2 = Float32((eng.rmax + eng.prune_buffer)^2); sh = eng.irc6 != 0.0f0
    ljk_use = eng.ljk_act; n_arg = eng.n_act
    lj_u_arg = (ljk_use == LJ_UNIFORM) ? eng.lj_uniform : (0.0f0, 0.0f0, eng.lrc2u, 0.0f0)
    c_arg = eng.coulomb ? _select_f32_coul(eng.coul, eng.coul_tab, eng.dispersion, false) : eng.coul
    d_arg = eng.dispersion ? _select_f32_disp(eng.disp, eng.disp_tab, false) : eng.disp
    same_rc = eng.same_rc || (ljk_use == LJ_UNIFORM && (!eng.coulomb || eng.lj_uniform[3] == eng.coul.rc2))
    mr_eo = (L.triclinic || _lj_switch_mode(eng.ljsw) != 0) ? 56 : 48
    th = (ljk_use == LJ_UNIFORM) ? SUPER : (2 * SUPER)
    ks = (ljk_use == LJ_UNIFORM) ? Int(_split_factor_64(L.NSmax, mr_eo)) : Int(_split_factor_128_interleaved(L.NSmax, mr_eo))
    vlj = (ljk_use == LJ_UNIFORM) ? Val(LJ_UNIFORM) : Val(LJ_TABLE_SHARED)
    eo_args = (eng.E_scalar, L.posq, L.ts, L.s6, sciw, cjw, m8w, xidw, L.masks, L.counts, geom,
               eng.ljp2_act, eng.s6t_act, lj_u_arg, n_arg, eng.irc6, c_arg, d_arg, rp2, eng.ljsw, eng.lrc2u,
               vlj, Val(eng.lj_excluded), Val(eng.dispersion), Val(sh), Val(eng.coulomb), Val(eng.has_dc6),
               Val(L.triclinic), Val(same_rc), cond_flag, cond_idx)
    mr_eo == 48 ? (@cuda threads=th blocks=(ks, L.NSmax) maxregs=48 _cluster_pair_kernel_f32shift_energy_only!(eo_args...)) :
                  (@cuda threads=th blocks=(ks, L.NSmax) maxregs=56 _cluster_pair_kernel_f32shift_energy_only!(eo_args...))
    return nothing
end
