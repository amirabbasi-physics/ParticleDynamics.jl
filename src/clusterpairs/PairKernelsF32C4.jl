# 4x4 C_4 Built-in F32-Shift Direct-Space Pair Kernels (`SUPER_C4 = 32 = 8 x C_4`)
# Checkerboard half-warp `4x4`: 12 `i`-force regs/lane, `threads=128`, `maxregs=48` spill-checked.

@inline _c4_half_oct(b::Int32, ihalf::Int32) = (b << Int32(1)) | (((b ⊻ (b >> Int32(1))) & Int32(1)) ⊻ ihalf)

@inline function _c4_half_mask(m8::UInt32, ihalf::Int32)
    return ihalf == Int32(0) ?
        ((m8 & UInt32(1)) | ((m8 >> Int32(2)) & UInt32(2)) | ((m8 >> Int32(3)) & UInt32(4)) | ((m8 >> Int32(3)) & UInt32(8))) :
        (((m8 >> Int32(1)) & UInt32(1)) | ((m8 >> Int32(1)) & UInt32(2)) | ((m8 >> Int32(2)) & UInt32(4)) | ((m8 >> Int32(4)) & UInt32(8)))
end

@inline function _reduce3_c4_half(fx::T, fy::T, fz::T, ti::Int32) where {T}
    fx += shfl_down_sync(0xffffffff, fx, UInt32(1)); fy += shfl_up_sync(0xffffffff, fy, UInt32(1)); fz += shfl_down_sync(0xffffffff, fz, UInt32(1))
    fx = ifelse((ti & Int32(1)) != Int32(0), fy, fx)
    fx += shfl_down_sync(0xffffffff, fx, UInt32(2)); fz += shfl_up_sync(0xffffffff, fz, UInt32(2))
    return ifelse((ti & Int32(2)) != Int32(0), fz, fx)
end

@inline function _reduce3_c4(fx::T, fy::T, fz::T, ti::Int32) where {T}
    fx += shfl_down_sync(0xffffffff, fx, UInt32(16)); fy += shfl_down_sync(0xffffffff, fy, UInt32(16)); fz += shfl_down_sync(0xffffffff, fz, UInt32(16))
    return _reduce3_c4_half(fx, fy, fz, ti)
end

@inline _reduce_i_c4(v) = (v += shfl_down_sync(0xffffffff, v, UInt32(8)); v + shfl_down_sync(0xffffffff, v, UInt32(4)))
@inline _sum4_c4(v) = (v += shfl_down_sync(0xffffffff, v, UInt32(2)); v + shfl_down_sync(0xffffffff, v, UInt32(1)))
@inline _sum4_c4_both(v) = _sum4_c4(v + shfl_down_sync(0xffffffff, v, UInt32(16)))

# ---------- Production 4x4 Clean Fast Kernel (`threads=128`, `maxregs=48`, 0 B spill) ----------

@inline function _c4_fast_clean_body!(fc_data, fc_scale::Float32, fc_stride::Int32,
                                      posq, ts, s6, sci, cjl, m8_fast, counts, box,
                                      ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32,
                                      coul::CP, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD},
                                      ::Val{LJK}, ::Val{DISP}, ::Val{ACC}, ::Val{COUL},
                                      ::Val{HAS_DC6}, ::Val{CTAB_CAP}, ::Val{SHARE_KU}, ::Val{TRI},
                                      vtr, ::Val{VT}) where {CP,DPL,VDWMOD,LJK,DISP,ACC,COUL,HAS_DC6,CTAB_CAP,SHARE_KU,TRI,VT}
    SHARE_CX = COUL && _has_coul_x(coul); USE_EO = COUL && _f32_coul_use_eo(coul)
    NEED_SS6 = DISP && HAS_DC6 && (LJK == LJ_TABLE_SHARED)
    DIRECT_IR2 = !COUL && (VDWMOD == 0) && !(DISP && HAS_DC6)
    SMEM_C = (CTAB_CAP > 0) && (coul isa _FastCoulTab); rc2 = COUL ? coul.rc2 : lj_u[3]

    S = blockIdx().y - Int32(1); part = blockIdx().x - Int32(1)
    @inbounds begin
        (S >= counts[CL_NS] || _list_invalid_or_promote!(counts)) && return
        e0, eb = _sci_range(sci, S + Int32(1))
    end
    e_blk = e0 + Int32(1) + part; e_blk > eb && return

    tid = threadIdx().x - Int32(1); wid = tid >> Int32(5); lane = tid & Int32(31)
    ti = lane & Int32(3); tj = (lane >> Int32(2)) & Int32(3); ihalf = lane >> Int32(4)
    e = e_blk + wid * gridDim().x; e_step = Int32(4) * gridDim().x

    OFF_SXQ = 0; OFF_SSH = 16 * SUPER_C4; OFF_CTAB = OFF_SSH + 16 * 27
    OFF_STB = OFF_CTAB + (SMEM_C ? 16 * CTAB_CAP : 0)
    OFF_SS6 = OFF_STB + (LJK == LJ_UNIFORM ? 0 : 4 * SUPER_C4)
    OFF_SS6T = OFF_SS6 + (NEED_SS6 ? 4 * SUPER_C4 : 0)
    PAIR_BYTES = OFF_SS6T + (NEED_SS6 ? 4 * 32 : 0)
    TOTAL_U128 = cld(max(PAIR_BYTES, 3 * 4 * SUPER_C4 * 4), 16)

    smem = CuStaticSharedArray(UInt128, TOTAL_U128)
    sxq = _smem_vec(smem, UInt128, OFF_SXQ, SUPER_C4); ssh = _smem_vec(smem, UInt128, OFF_SSH, 27)
    s_ctab = _smem_vec(smem, UInt128, SMEM_C ? OFF_CTAB : 0, SMEM_C ? CTAB_CAP : 1)
    stb = _smem_vec(smem, Int32, LJK == LJ_UNIFORM ? 0 : OFF_STB, LJK == LJ_UNIFORM ? 1 : SUPER_C4)
    ss6 = _smem_vec(smem, Float32, NEED_SS6 ? OFF_SS6 : 0, NEED_SS6 ? SUPER_C4 : 1)
    ss6t = _smem_vec(smem, Float32, NEED_SS6 ? OFF_SS6T : 0, NEED_SS6 ? 32 : 1)
    ts = CUDA.Const(ts); s6 = CUDA.Const(s6); s6t = CUDA.Const(s6t); cjl = CUDA.Const(cjl); m8_fast = CUDA.Const(m8_fast)

    @inbounds begin
        if tid < Int32(SUPER_C4)
            a_loc = tid + Int32(1); a = S * Int32(SUPER_C4) + a_loc
            pq = _ldg_v4f32(posq, a)
            _sts_v4f32!(sxq, a_loc, (pq[1], pq[2], pq[3], COUL ? coul.C * pq[4] : 0.0f0))
            if LJK != LJ_UNIFORM
                ty_a = Int32(ts[a])
                stb[a_loc] = ty_a != Int32(0) ? (ty_a - Int32(1)) * ntypes : Int32(-1)
                NEED_SS6 && (ss6[a_loc] = s6[a])
            end
        elseif tid < Int32(SUPER_C4 + 27)
            Lx, Ly, Lz = _box_lengths_T(Float32, box)
            k_sh = tid - Int32(SUPER_C4)
            _sts_v4f32!(ssh, k_sh + Int32(1), _shift_vec_tri_or_ortho(k_sh, Lx, Ly, Lz, box, Val(TRI)))
        end
        if SMEM_C && tid < coul.nbins
            _sts_v4f32!(s_ctab, tid + Int32(1), _ldg_v4f32(coul.tab, tid + Int32(1)))
        end
        if NEED_SS6 && tid < ntypes
            ss6t[tid + Int32(1)] = s6t[tid + Int32(1)]
        end
    end
    sync_threads()

    i_lj_bits = UInt32(0)
    @inbounds if LJK == LJ_UNIFORM
        base_S = S * Int32(SUPER_C4) + ti + Int32(1)
        Base.Cartesian.@nexprs 4 b -> begin
            Int32(ts[base_S + (_c4_half_oct(Int32(b - 1), ihalf) << Int32(2))]) != Int32(0) && (i_lj_bits |= (UInt32(1) << Int32(b - 1)))
        end
    else
        Base.Cartesian.@nexprs 4 b -> begin
            stb[(_c4_half_oct(Int32(b - 1), ihalf) << Int32(2)) + ti + Int32(1)] >= Int32(0) && (i_lj_bits |= (UInt32(1) << Int32(b - 1)))
        end
    end

    c6_u = (LJK == LJ_UNIFORM) ? 6.0f0 * lj_u[1] : 0.0f0; c12_u = (LJK == LJ_UNIFORM) ? 12.0f0 * lj_u[2] : 0.0f0
    c6m_u = (LJK == LJ_UNIFORM) ? lj_u[1] : 0.0f0; r_chk = 0.0f0; wt_acc = 0.0
    Base.Cartesian.@nexprs 4 b -> (fxi_b = 0.0f0; fyi_b = 0.0f0; fzi_b = 0.0f0)

    @inbounds begin
        while e <= eb
            m8 = UInt32(m8_fast[e])
            if m8 != UInt32(0)
                ent = cjl[e]; cj = Int32(ent >> Int32(6)); sh_id = Int32((ent >> Int32(1)) & UInt32(31))
                js = cj * Int32(4) + tj + Int32(1)
                jpq = _ldg_v4f32(posq, js); sh = _lds_v4f32(ssh, sh_id + Int32(1))
                xj = jpq[1] + sh[1]; yj = jpq[2] + sh[2]; zj = jpq[3] + sh[3]
                qj = COUL ? jpq[4] : 0.0f0
                tyj = Int32(ts[js])
                ij_lj = (tyj != Int32(0)) ? i_lj_bits : UInt32(0)
                hm = _c4_half_mask(m8, ihalf)
                eff_hm = COUL ? hm : (hm & ij_lj)
                fxj = 0.0f0; fyj = 0.0f0; fzj = 0.0f0

                Base.Cartesian.@nexprs 4 b -> begin
                    if (eff_hm & UInt32(1 << (b - 1))) != UInt32(0)
                        oct = _c4_half_oct(Int32(b - 1), ihalf)
                        ii = (oct << Int32(2)) + ti + Int32(1)
                        ipq = _lds_v4f32(sxq, ii)
                        dx = ipq[1] - xj; dy = ipq[2] - yj; dz = ipq[3] - zj
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        if (r2 > 0.0f0) & (r2 < rc2)
                            if COUL
                                f, rinv, ir2, x_c, k_sh, u_sh = _f32_eval_fast_coul_smem(r2, ipq[4], qj, coul, s_ctab, Val(USE_EO), Val(SMEM_C), Val(SHARE_KU))
                            else
                                rinv = DIRECT_IR2 ? 0.0f0 : _rsqrt_ftz(r2)
                                ir2 = DIRECT_IR2 ? _rcp_ftz(r2) : (rinv * rinv)
                                f = 0.0f0; x_c = 0.0f0; k_sh = Int32(0); u_sh = 0.0f0
                            end
                            if ((ij_lj >> Int32(b - 1)) & UInt32(1)) != UInt32(0)
                                ti_off = (LJK == LJ_UNIFORM) ? Int32(0) : stb[ii]
                                s6i = NEED_SS6 ? ss6[ii] : 0.0f0
                                f += _f32_eval_fast_lj_ex(r2, rinv, ir2, x_c, k_sh, u_sh, ti_off,
                                                          (LJK == LJ_UNIFORM) ? Int32(0) : tyj, s6i, c6_u, c12_u, c6m_u,
                                                          ljp2, ss6t, disp, nothing, ljsw, 0.0f0,
                                                          Val(LJK), Val(DISP), Val(USE_EO), Val(SHARE_CX), Val(HAS_DC6),
                                                          Val(false), Val(SHARE_KU))
                            end
                            VT && (wt_acc += Float64(f * r2))
                            fx = f * dx; fy = f * dy; fz = f * dz
                            fxi_b += fx; fyi_b += fy; fzi_b += fz
                            fxj -= fx; fyj -= fy; fzj -= fz
                        end
                    end
                end
                rj = _reduce3_c4(fxj, fyj, fzj, ti)
                if (ihalf == Int32(0)) & (ti < Int32(3)) & (rj != 0.0f0)
                    r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, js, ti, fc_stride), rj, fc_scale, r_chk)
                end
            end
            e += e_step
        end

        sync_threads()
        s_fx = _smem_mat(smem, Float32, 0, SUPER_C4, 4)
        s_fy = _smem_mat(smem, Float32, 4 * SUPER_C4 * 4, SUPER_C4, 4)
        s_fz = _smem_mat(smem, Float32, 8 * SUPER_C4 * 4, SUPER_C4, 4)
        w1 = wid + Int32(1)
        Base.Cartesian.@nexprs 4 b -> begin
            fx_b = _reduce_i_c4(fxi_b); fy_b = _reduce_i_c4(fyi_b); fz_b = _reduce_i_c4(fzi_b)
            if tj == Int32(0)
                idx_s = (_c4_half_oct(Int32(b - 1), ihalf) << Int32(2)) + ti + Int32(1)
                s_fx[idx_s, w1] = fx_b; s_fy[idx_s, w1] = fy_b; s_fz[idx_s, w1] = fz_b
            end
        end
        sync_threads()
        if tid < Int32(SUPER_C4)
            ai = S * Int32(SUPER_C4) + tid + Int32(1)
            fx_t = (s_fx[tid + Int32(1), 1] + s_fx[tid + Int32(1), 2]) + (s_fx[tid + Int32(1), 3] + s_fx[tid + Int32(1), 4])
            fy_t = (s_fy[tid + Int32(1), 1] + s_fy[tid + Int32(1), 2]) + (s_fy[tid + Int32(1), 3] + s_fy[tid + Int32(1), 4])
            fz_t = (s_fz[tid + Int32(1), 1] + s_fz[tid + Int32(1), 2]) + (s_fz[tid + Int32(1), 3] + s_fz[tid + Int32(1), 4])
            fx_t != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(0), fc_stride), fx_t, fc_scale, r_chk))
            fy_t != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(1), fc_stride), fy_t, fc_scale, r_chk))
            fz_t != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(2), fc_stride), fz_t, fc_scale, r_chk))
        end
        if VT
            w64 = _warp_sum_f64(wt_acc)
            lane == Int32(0) && w64 != 0.0 && (Definitions.@red vtr[1] += w64)
        end
        _latch_fixed_rchk!(counts, r_chk, fc_scale, Val(ACC))
    end
    return
end

function _cluster_pair_c4_fast_clean!(fc_data, fc_scale::Float32, fc_stride::Int32, posq, ts, s6, sci, cjl, m8_fast, counts, box, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, coul::CP, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD}, vlj::Val{LJK}, vd::Val{DISP}, vacc::Val{ACC}, vc::Val{COUL}, vh::Val{HAS_DC6}, vct::Val{CTAB_CAP}, vsku::Val{SHARE_KU}, vtri::Val{TRI}) where {CP,DPL,VDWMOD,LJK,DISP,ACC,COUL,HAS_DC6,CTAB_CAP,SHARE_KU,TRI}
    _c4_fast_clean_body!(fc_data, fc_scale, fc_stride, posq, ts, s6, sci, cjl, m8_fast, counts, box, ljp2, s6t, lj_u, ntypes, coul, disp, ljsw, vlj, vd, vacc, vc, vh, vct, vsku, vtri, nothing, Val(false)); return
end
function _cluster_pair_c4_fast_clean!(fc_data, fc_scale::Float32, fc_stride::Int32, posq, ts, s6, sci, cjl, m8_fast, counts, box, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, coul::CP, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD}, vlj::Val{LJK}, vd::Val{DISP}, vacc::Val{ACC}, vc::Val{COUL}, vh::Val{HAS_DC6}, vct::Val{CTAB_CAP}, vsku::Val{SHARE_KU}, vtri::Val{TRI}, vtr, vvt::Val{VT}) where {CP,DPL,VDWMOD,LJK,DISP,ACC,COUL,HAS_DC6,CTAB_CAP,SHARE_KU,TRI,VT}
    _c4_fast_clean_body!(fc_data, fc_scale, fc_stride, posq, ts, s6, sci, cjl, m8_fast, counts, box, ljp2, s6t, lj_u, ntypes, coul, disp, ljsw, vlj, vd, vacc, vc, vh, vct, vsku, vtri, vtr, vvt); return
end

# ---------- Flat 16-lane/tile (2 tiles/warp) Slow Kernel for C_4 (`synccheck=0`, `0 B` spill) ----------

@inline function _c4_slow_flat_body!(fc_data, fc_scale::Float32, fc_stride::Int32,
                                     posq, ts, s6, slow_tiles, counts, box,
                                     ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32,
                                     coul::CP, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD},
                                     ::Val{LJK}, ::Val{LJEXCL}, ::Val{DISP},
                                     ::Val{ACC}, ::Val{COUL}, ::Val{HAS_DC6}, ::Val{TRI},
                                     vtr, ::Val{VT}) where {CP,DPL,VDWMOD,LJK,LJEXCL,DISP,ACC,COUL,HAS_DC6,TRI,VT}
    @inbounds _list_invalid_or_promote!(counts) && return
    nslow = @inbounds counts[CL_NSLOW]
    tid = threadIdx().x - Int32(1); lane = tid & Int32(31); sub = lane >> Int32(4)
    ti = lane & Int32(3); tj = (lane >> Int32(2)) & Int32(3)
    t_warp = (((blockIdx().x - Int32(1)) * blockDim().x + tid) >> Int32(5)) << Int32(1)
    t_warp >= nslow && return
    stride_w = ((gridDim().x * blockDim().x) >> Int32(5)) << Int32(1)
    Lx, Ly, Lz = _box_lengths_T(Float32, box)
    c6_u = (LJK == LJ_UNIFORM) ? 6.0f0 * lj_u[1] : 0.0f0
    c12_u = (LJK == LJ_UNIFORM) ? 12.0f0 * lj_u[2] : 0.0f0
    c6m_u = (LJK == LJ_UNIFORM) ? lj_u[1] : 0.0f0
    rc2 = COUL ? coul.rc2 : lj_u[3]
    r_chk = 0.0f0; wt_acc = 0.0
    ts = CUDA.Const(ts); s6 = CUDA.Const(s6); s6t = CUDA.Const(s6t)

    @inbounds while t_warp < nslow
        t = t_warp + sub
        live_t = t < nslow
        fxp = 0.0f0; fyp = 0.0f0; fzp = 0.0f0; ai = Int32(1); js = Int32(1)
        if live_t
            w0, m16_u64 = _ldg_v2u64(slow_tiles, t + Int32(1))
            ci = Int32(w0 & UInt64(0x0fffffff))
            cj = Int32((w0 >> Int32(28)) & UInt64(0x0fffffff))
            sh_id = Int32(w0 >> Int32(56))
            ai = ci * Int32(4) + ti + Int32(1); js = cj * Int32(4) + tj + Int32(1)
            ipq = _ldg_v4f32(posq, ai); jpq = _ldg_v4f32(posq, js)
            dx = ipq[1] - jpq[1]; dy = ipq[2] - jpq[2]; dz = ipq[3] - jpq[3]
            if sh_id != Int32(13)
                if sh_id < Int32(27)
                    sh = _shift_vec_tri_or_ortho(sh_id, Lx, Ly, Lz, box, Val(TRI))
                    dx -= sh[1]; dy -= sh[2]; dz -= sh[3]
                else
                    dx, dy, dz = _mic_tri_or_ortho(dx, dy, dz, Lx, Ly, Lz, box, Val(TRI))
                end
            end
            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
            excluded = ((m16_u64 >> (ti * Int32(4) + tj)) & UInt64(1)) != UInt64(0)
            ok = ((cj != ci) | (tj > ti)) & (r2 < Inf32) & ((r2 > 0.0f0) | excluded)
            if ok & ((r2 < rc2) | excluded)
                tyi = Int32(ts[ai]); tyj = Int32(ts[js])
                ti_off = tyi != Int32(0) ? (LJK == LJ_UNIFORM ? Int32(0) : (tyi - Int32(1)) * ntypes) : Int32(-1)
                s6i = (DISP && HAS_DC6 && LJK == LJ_TABLE_SHARED && ti_off >= Int32(0)) ? s6[ai] : 0.0f0
                f = _f32_eval_fast_slow(r2, COUL ? coul.C * ipq[4] : 0.0f0, jpq[4], excluded, ti_off, tyj, s6i,
                                        c6_u, c12_u, c6m_u, ljp2, s6t, coul, disp, ljsw, rc2,
                                        Val(LJK), Val(LJEXCL), Val(DISP), Val(COUL), Val(HAS_DC6))
                VT && (wt_acc += Float64(f * r2))
                fxp = f * dx; fyp = f * dy; fzp = f * dz
            end
        end
        rj = _reduce3_c4_half(-fxp, -fyp, -fzp, ti)
        if live_t & (ti < Int32(3)) & (rj != 0.0f0)
            r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, js, ti, fc_stride), rj, fc_scale, r_chk)
        end
        fxi = _reduce_i_c4(fxp); fyi = _reduce_i_c4(fyp); fzi = _reduce_i_c4(fzp)
        if live_t & (tj == Int32(0))
            fxi != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(0), fc_stride), fxi, fc_scale, r_chk))
            fyi != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(1), fc_stride), fyi, fc_scale, r_chk))
            fzi != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(2), fc_stride), fzi, fc_scale, r_chk))
        end
        t_warp += stride_w
    end
    if VT
        w64 = _warp_sum_f64(wt_acc)
        lane == Int32(0) && w64 != 0.0 && (@inbounds Definitions.@red vtr[1] += w64)
    end
    _latch_fixed_rchk!(counts, r_chk, fc_scale, Val(ACC))
    return
end
function _cluster_pair_c4_slow_flat!(fc_data, fc_scale::Float32, fc_stride::Int32, posq, ts, s6, slow_tiles, counts, box, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, coul::CP, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD}, vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP}, vacc::Val{ACC}, vc::Val{COUL}, vh::Val{HAS_DC6}, vtri::Val{TRI}) where {CP,DPL,VDWMOD,LJK,LJEXCL,DISP,ACC,COUL,HAS_DC6,TRI}
    _c4_slow_flat_body!(fc_data, fc_scale, fc_stride, posq, ts, s6, slow_tiles, counts, box, ljp2, s6t, lj_u, ntypes, coul, disp, ljsw, vlj, vljx, vd, vacc, vc, vh, vtri, nothing, Val(false)); return
end
function _cluster_pair_c4_slow_flat!(fc_data, fc_scale::Float32, fc_stride::Int32, posq, ts, s6, slow_tiles, counts, box, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, coul::CP, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD}, vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP}, vacc::Val{ACC}, vc::Val{COUL}, vh::Val{HAS_DC6}, vtri::Val{TRI}, vtr, vvt::Val{VT}) where {CP,DPL,VDWMOD,LJK,LJEXCL,DISP,ACC,COUL,HAS_DC6,TRI,VT}
    _c4_slow_flat_body!(fc_data, fc_scale, fc_stride, posq, ts, s6, slow_tiles, counts, box, ljp2, s6t, lj_u, ntypes, coul, disp, ljsw, vlj, vljx, vd, vacc, vc, vh, vtri, vtr, vvt); return
end

@inline function _c4_load_i_smem!(sxq, ssh, stb, ss6, sab, sli, ss6t, posq, ts, s6, s12, ljp, s6t,
                                  box, S::Int32, tid::Int32, ntypes::Int32,
                                  ::Val{LJK}, ::Val{COUL}, ::Val{DISP}, ::Val{TRI}) where {LJK,COUL,DISP,TRI}
    @inbounds begin
        if tid < Int32(SUPER_C4)
            a_loc = tid + Int32(1); a = S * Int32(SUPER_C4) + a_loc
            pq = _ldg_v4f32(posq, a)
            _sts_v4f32!(sxq, a_loc, (pq[1], pq[2], pq[3], COUL ? pq[4] : 0.0f0))
            ty_a = Int32(ts[a])
            stb[a_loc] = ty_a != Int32(0) ? ((LJK == LJ_UNIFORM || LJK == LJ_SEPARABLE || LJK == LJ_MIXED) ? Int32(0) : (ty_a - Int32(1)) * ntypes) : Int32(-1)
            (DISP || LJK == LJ_MIXED) && (ss6[a_loc] = s6[a])
            (LJK == LJ_SEPARABLE || LJK == LJ_MIXED) && (sab[a_loc] = (s6[a], LJK == LJ_SEPARABLE ? s12[a] : 0.0f0))
            LJK == LJ_LB_SHARED && (sli[a_loc] = ty_a != Int32(0) ? ljp[ty_a] : (0.0f0, 0.0f0))
        elseif tid < Int32(SUPER_C4 + 27)
            Lx, Ly, Lz = _box_lengths_T(Float32, box)
            k_sh = tid - Int32(SUPER_C4)
            _sts_v4f32!(ssh, k_sh + Int32(1), _shift_vec_tri_or_ortho(k_sh, Lx, Ly, Lz, box, Val(TRI)))
        end
        DISP && LJK == LJ_TABLE_SHARED && tid < ntypes && (ss6t[tid + Int32(1)] = s6t[tid + Int32(1)])
    end
    return nothing
end

# ---------- General C_4 Kernel (`:none/:scalar/:full`, `VT`, all 7 LJK, `!SAME_RC`, `PRUNE`) ----------

function _cluster_pair_c4_general!(fc, Ec, Vc, E_scalar, vtr, posq, ts, s6, s12,
                                   sci, sc_len, cjl, m8, xid, masks16, m8out, counts, box,
                                   ljp, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32,
                                   lrc2u::Float32, irc6::Float32, rp2::Float32,
                                   coul::CP, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD},
                                   ::Val{LJK}, ::Val{LJEXCL}, ::Val{COUL}, ::Val{DISP},
                                   ::Val{EM}, ::Val{VT}, ::Val{SAME_RC}, ::Val{PRUNE},
                                   ::Val{RANGED}, ::Val{TRI}, ::Val{SHIFT}) where {CP,DPL,VDWMOD,LJK,LJEXCL,COUL,DISP,EM,VT,SAME_RC,PRUNE,RANGED,TRI,SHIFT}
    DO_E = (EM !== :none); FULL_E = (EM === :full); SCAL_E = (EM === :scalar)
    S = blockIdx().y - Int32(1); part = blockIdx().x - Int32(1)
    @inbounds begin
        (S >= counts[CL_NS] || _list_invalid_or_promote!(counts)) && return
        e0, eb = RANGED ? (sci[S + Int32(1)], sci[S + Int32(1)] + sc_len[S + Int32(1)]) : _sci_range(sci, S + Int32(1))
    end
    e_blk = e0 + Int32(1) + part
    e_blk > eb && return

    tid = threadIdx().x - Int32(1); wid = tid >> Int32(5); lane = tid & Int32(31)
    ti = lane & Int32(3); tj = (lane >> Int32(2)) & Int32(3); ihalf = lane >> Int32(4)
    e = e_blk + wid * gridDim().x; e_step = Int32(4) * gridDim().x

    sxq  = CuStaticSharedArray(UInt128, SUPER_C4)
    ssh  = CuStaticSharedArray(UInt128, 27)
    stb  = CuStaticSharedArray(Int32, SUPER_C4)
    ss6  = CuStaticSharedArray(Float32, (DISP || LJK == LJ_MIXED) ? SUPER_C4 : 1)
    sab  = CuStaticSharedArray(NTuple{2,Float32}, (LJK == LJ_SEPARABLE || LJK == LJ_MIXED) ? SUPER_C4 : 1)
    sli  = CuStaticSharedArray(NTuple{2,Float32}, LJK == LJ_LB_SHARED ? SUPER_C4 : 1)
    ss6t = CuStaticSharedArray(Float32, (DISP && LJK == LJ_TABLE_SHARED) ? 32 : 1)
    s_rf = CuStaticSharedArray(Float32, (SUPER_C4, 3, 4))

    Lx, Ly, Lz = _box_lengths_T(Float32, box)
    ts = CUDA.Const(ts); s6 = CUDA.Const(s6); s12 = CUDA.Const(s12); s6t = CUDA.Const(s6t)
    cjl = CUDA.Const(cjl); m8 = CUDA.Const(m8); xid = CUDA.Const(xid); masks16 = CUDA.Const(masks16)
    ljp = CUDA.Const(ljp); ljp2 = CUDA.Const(ljp2)
    _c4_load_i_smem!(sxq, ssh, stb, ss6, sab, sli, ss6t, posq, ts, s6, s12, ljp, s6t, box, S, tid, ntypes, Val(LJK), Val(COUL), Val(DISP), Val(TRI))
    sync_threads()

    mix4e, _, mixf2, mixsh = LJK == LJ_MIXED ? (@inbounds ljp[1]) : (0.0f0, 0.0f0, 0.0f0, 0.0f0)
    c6_u = (LJK == LJ_UNIFORM) ? lj_u[1] : 0.0f0
    c12_u = (LJK == LJ_UNIFORM) ? lj_u[2] : 0.0f0
    rc2_max = max(COUL ? coul.rc2 : 0.0f0, DISP ? disp.rc2 : 0.0f0, lrc2u > 0.0f0 ? lrc2u : lj_u[3])
    Base.Cartesian.@nexprs 4 b -> (fxi_b = 0.0f0; fyi_b = 0.0f0; fzi_b = 0.0f0)
    e_scal_acc = 0.0; vt_acc = 0.0; S8 = S << Int32(3)

    @inbounds begin
        while e <= eb
            m8_e = UInt32(m8[e]); pm = UInt32(0)
            if m8_e != UInt32(0)
                ent = cjl[e]; cj = Int32(ent >> Int32(6)); sh_id = Int32((ent >> Int32(1)) & UInt32(31))
                hasx = (ent & UInt32(1)) != UInt32(0); xb = hasx ? (xid[e] - Int32(1)) * Int32(8) : Int32(0)
                js = cj * Int32(4) + tj + Int32(1)
                jpq = _ldg_v4f32(posq, js); use_sh = sh_id < Int32(27)
                sh = use_sh ? _lds_v4f32(ssh, sh_id + Int32(1)) : (0.0f0, 0.0f0, 0.0f0, 0.0f0)
                xj = jpq[1] + sh[1]; yj = jpq[2] + sh[2]; zj = jpq[3] + sh[3]; qj = COUL ? jpq[4] : 0.0f0
                tyj = Int32(ts[js])
                a6j = (LJK == LJ_SEPARABLE || LJK == LJ_MIXED || (DISP && (LJK == LJ_TABLE_GLOBAL || LJK == LJ_LB_SHARED))) ? s6[js] : 0.0f0
                a12j = LJK == LJ_SEPARABLE ? s12[js] : 0.0f0
                hsj, e4j = (LJK == LJ_LB_SHARED && tyj != Int32(0)) ? ljp[tyj] : (0.0f0, 0.0f0)
                hm = _c4_half_mask(m8_e, ihalf)
                fxj = 0.0f0; fyj = 0.0f0; fzj = 0.0f0; ej = 0.0f0
                v1j = 0.0f0; v2j = 0.0f0; v3j = 0.0f0; v4j = 0.0f0; v5j = 0.0f0; v6j = 0.0f0

                Base.Cartesian.@nexprs 4 b -> begin
                    oct = _c4_half_oct(Int32(b - 1), ihalf)
                    act_b = (hm & UInt32(1 << (b - 1))) != UInt32(0)
                    keep_b = false
                    ei_b = 0.0f0; w1_b = 0.0f0; w2_b = 0.0f0; w3_b = 0.0f0; w4_b = 0.0f0; w5_b = 0.0f0; w6_b = 0.0f0
                    if act_b
                        ii = (oct << Int32(2)) + ti + Int32(1); ipq = _lds_v4f32(sxq, ii)
                        dx = ipq[1] - xj; dy = ipq[2] - yj; dz = ipq[3] - zj
                        !use_sh && ((dx, dy, dz) = _mic_tri_or_ortho(dx, dy, dz, Lx, Ly, Lz, box, Val(TRI)))
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        excluded = hasx ? (((masks16[xb + oct + Int32(1)] >> (ti * Int32(4) + tj)) & UInt16(1)) != UInt16(0)) : false
                        ok = ((cj != S8 + oct) | (tj > ti)) & (r2 < Inf32)
                        PRUNE && (keep_b = ok & ((r2 < rp2) | excluded))
                        if ok & (((r2 > 0.0f0) & (r2 < rc2_max || LJK == LJ_TABLE_GLOBAL || LJK == LJ_TABLE_SHARED || LJK == LJ_MIXED)) | excluded)
                            rinv = r2 > 0.0f0 ? _rsqrt_ftz(r2) : 0.0f0
                            f, en = _f32_eval_slow(r2, rinv, ipq[4], qj, excluded, ii, stb[ii], tyj,
                                                   c6_u, c12_u, lj_u, a6j, a12j, hsj, e4j, mix4e, mixf2, mixsh,
                                                   lrc2u, irc6, ljp2, ljp, ljp, sli, sab, ss6, ss6t,
                                                   coul, disp, ljsw, Val(LJK), Val(LJEXCL), Val(COUL), Val(DISP),
                                                   Val(SHIFT), Val(false), Val(false), Val(false), Val(false),
                                                   Val(SAME_RC), Val(DO_E))
                            fx = f * dx; fy = f * dy; fz = f * dz
                            fxi_b += fx; fyi_b += fy; fzi_b += fz
                            fxj -= fx; fyj -= fy; fzj -= fz
                            VT && (vt_acc += Float64(f * r2))
                            SCAL_E && (e_scal_acc += Float64(en))
                            if FULL_E
                                h = 0.5f0 * en; ei_b = h; ej += h
                                wx = 0.5f0 * dx * fx; wy = 0.5f0 * dy * fy; wz = 0.5f0 * dz * fz
                                wxy = 0.5f0 * dx * fy; wxz = 0.5f0 * dx * fz; wyz = 0.5f0 * dy * fz
                                w1_b = wx; w2_b = wy; w3_b = wz; w4_b = wxy; w5_b = wxz; w6_b = wyz
                                v1j += wx; v2j += wy; v3j += wz; v4j += wxy; v5j += wxz; v6j += wyz
                            end
                        end
                    end
                    if PRUNE
                        kb = vote_ballot_sync(0xffffffff, keep_b)
                        ((kb & UInt32(0x0000ffff)) != UInt32(0)) && (pm |= UInt32(1) << _c4_half_oct(Int32(b - 1), Int32(0)))
                        ((kb & UInt32(0xffff0000)) != UInt32(0)) && (pm |= UInt32(1) << _c4_half_oct(Int32(b - 1), Int32(1)))
                    end
                    if FULL_E
                        ei_r = _reduce_i_c4(ei_b); w1_r = _reduce_i_c4(w1_b); w2_r = _reduce_i_c4(w2_b); w3_r = _reduce_i_c4(w3_b)
                        w4_r = _reduce_i_c4(w4_b); w5_r = _reduce_i_c4(w5_b); w6_r = _reduce_i_c4(w6_b)
                        if tj == Int32(0)
                            ai_f = S * Int32(SUPER_C4) + (oct << Int32(2)) + ti + Int32(1)
                            ei_r != 0.0f0 && (Definitions.@red Ec[ai_f] += ei_r)
                            w1_r != 0.0f0 && (Definitions.@red Vc[ai_f, 1] += w1_r); w2_r != 0.0f0 && (Definitions.@red Vc[ai_f, 2] += w2_r)
                            w3_r != 0.0f0 && (Definitions.@red Vc[ai_f, 3] += w3_r); w4_r != 0.0f0 && (Definitions.@red Vc[ai_f, 4] += w4_r)
                            w5_r != 0.0f0 && (Definitions.@red Vc[ai_f, 5] += w5_r); w6_r != 0.0f0 && (Definitions.@red Vc[ai_f, 6] += w6_r)
                        end
                    end
                end
                rj = _reduce3_c4(fxj, fyj, fzj, ti)
                if (ihalf == Int32(0)) & (ti < Int32(3)) & (rj != 0.0f0)
                    Definitions.@red fc[js, ti + Int32(1)] += _acc_force(fc, rj)
                end
                if FULL_E
                    ej_r = _sum4_c4_both(ej); v1_r = _sum4_c4_both(v1j); v2_r = _sum4_c4_both(v2j); v3_r = _sum4_c4_both(v3j)
                    v4_r = _sum4_c4_both(v4j); v5_r = _sum4_c4_both(v5j); v6_r = _sum4_c4_both(v6j)
                    if (ihalf == Int32(0)) & (ti == Int32(0))
                        ej_r != 0.0f0 && (Definitions.@red Ec[js] += ej_r)
                        v1_r != 0.0f0 && (Definitions.@red Vc[js, 1] += v1_r); v2_r != 0.0f0 && (Definitions.@red Vc[js, 2] += v2_r)
                        v3_r != 0.0f0 && (Definitions.@red Vc[js, 3] += v3_r); v4_r != 0.0f0 && (Definitions.@red Vc[js, 4] += v4_r)
                        v5_r != 0.0f0 && (Definitions.@red Vc[js, 5] += v5_r); v6_r != 0.0f0 && (Definitions.@red Vc[js, 6] += v6_r)
                    end
                end
            end
            PRUNE && lane == Int32(0) && (m8out[e] = unsafe_trunc(UInt8, pm))
            e += e_step
        end

        w1 = wid + Int32(1)
        Base.Cartesian.@nexprs 4 b -> begin
            fx_b = _reduce_i_c4(fxi_b); fy_b = _reduce_i_c4(fyi_b); fz_b = _reduce_i_c4(fzi_b)
            if tj == Int32(0)
                idx_s = (_c4_half_oct(Int32(b - 1), ihalf) << Int32(2)) + ti + Int32(1)
                s_rf[idx_s, 1, w1] = fx_b; s_rf[idx_s, 2, w1] = fy_b; s_rf[idx_s, 3, w1] = fz_b
            end
        end
        sync_threads()
        if tid < Int32(SUPER_C4)
            ai = S * Int32(SUPER_C4) + tid + Int32(1)
            fx_t = (s_rf[tid + Int32(1), 1, 1] + s_rf[tid + Int32(1), 1, 2]) + (s_rf[tid + Int32(1), 1, 3] + s_rf[tid + Int32(1), 1, 4])
            fy_t = (s_rf[tid + Int32(1), 2, 1] + s_rf[tid + Int32(1), 2, 2]) + (s_rf[tid + Int32(1), 2, 3] + s_rf[tid + Int32(1), 2, 4])
            fz_t = (s_rf[tid + Int32(1), 3, 1] + s_rf[tid + Int32(1), 3, 2]) + (s_rf[tid + Int32(1), 3, 3] + s_rf[tid + Int32(1), 3, 4])
            fx_t != 0.0f0 && (Definitions.@red fc[ai, 1] += _acc_force(fc, fx_t))
            fy_t != 0.0f0 && (Definitions.@red fc[ai, 2] += _acc_force(fc, fy_t))
            fz_t != 0.0f0 && (Definitions.@red fc[ai, 3] += _acc_force(fc, fz_t))
        end
        if SCAL_E
            es = _warp_sum_f64(e_scal_acc)
            lane == Int32(0) && es != 0.0 && (Definitions.@red E_scalar[1] += es)
        end
        if VT
            vs = _warp_sum_f64(vt_acc)
            lane == Int32(0) && vs != 0.0 && (Definitions.@red vtr[1] += vs)
        end
    end
    return
end

# ---------- Energy-Only C_4 Kernel (OOP MC Trials, `threads=128`, `0` force regs) ----------

function _cluster_pair_c4_energy_only!(E_scalar, posq, ts, s6, s12, sci, cjl, m8, xid, masks16, counts, box,
                                       ljp, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32,
                                       lrc2u::Float32, irc6::Float32, coul::CP, disp::DPL,
                                       ljsw::LJClusterSwitch{Float32,VDWMOD},
                                       ::Val{LJK}, ::Val{LJEXCL}, ::Val{COUL}, ::Val{DISP},
                                       ::Val{SAME_RC}, ::Val{TRI}, ::Val{SHIFT},
                                       cond_flag=nothing, cond_idx::Int32=Int32(0)) where {CP,DPL,VDWMOD,LJK,LJEXCL,COUL,DISP,SAME_RC,TRI,SHIFT}
    _cond_skip(cond_flag, cond_idx) && return
    S = blockIdx().y - Int32(1); part = blockIdx().x - Int32(1)
    @inbounds begin
        (S >= counts[CL_NS] || _list_invalid(counts)) && return
        e0, eb = _sci_range(sci, S + Int32(1))
    end
    e_blk = e0 + Int32(1) + part
    e_blk > eb && return
    tid = threadIdx().x - Int32(1); wid = tid >> Int32(5); lane = tid & Int32(31)
    ti = lane & Int32(3); tj = (lane >> Int32(2)) & Int32(3); ihalf = lane >> Int32(4)
    e = e_blk + wid * gridDim().x; e_step = Int32(4) * gridDim().x

    sxq  = CuStaticSharedArray(UInt128, SUPER_C4); ssh = CuStaticSharedArray(UInt128, 27)
    stb  = CuStaticSharedArray(Int32, SUPER_C4)
    ss6  = CuStaticSharedArray(Float32, (DISP || LJK == LJ_MIXED) ? SUPER_C4 : 1)
    sab  = CuStaticSharedArray(NTuple{2,Float32}, (LJK == LJ_SEPARABLE || LJK == LJ_MIXED) ? SUPER_C4 : 1)
    sli  = CuStaticSharedArray(NTuple{2,Float32}, LJK == LJ_LB_SHARED ? SUPER_C4 : 1)
    ss6t = CuStaticSharedArray(Float32, (DISP && LJK == LJ_TABLE_SHARED) ? 32 : 1)

    Lx, Ly, Lz = _box_lengths_T(Float32, box)
    ts = CUDA.Const(ts); s6 = CUDA.Const(s6); s12 = CUDA.Const(s12); s6t = CUDA.Const(s6t)
    cjl = CUDA.Const(cjl); m8 = CUDA.Const(m8); xid = CUDA.Const(xid); masks16 = CUDA.Const(masks16)
    ljp = CUDA.Const(ljp); ljp2 = CUDA.Const(ljp2)
    _c4_load_i_smem!(sxq, ssh, stb, ss6, sab, sli, ss6t, posq, ts, s6, s12, ljp, s6t, box, S, tid, ntypes, Val(LJK), Val(COUL), Val(DISP), Val(TRI))
    sync_threads()

    mix4e, _, mixf2, mixsh = LJK == LJ_MIXED ? (@inbounds ljp[1]) : (0.0f0, 0.0f0, 0.0f0, 0.0f0)
    c6_u = (LJK == LJ_UNIFORM) ? lj_u[1] : 0.0f0; c12_u = (LJK == LJ_UNIFORM) ? lj_u[2] : 0.0f0
    rc2_max = max(COUL ? coul.rc2 : 0.0f0, DISP ? disp.rc2 : 0.0f0, lrc2u > 0.0f0 ? lrc2u : lj_u[3])
    e_acc = 0.0; S8 = S << Int32(3)

    @inbounds while e <= eb
        m8_e = UInt32(m8[e])
        if m8_e != UInt32(0)
            ent = cjl[e]; cj = Int32(ent >> Int32(6)); sh_id = Int32((ent >> Int32(1)) & UInt32(31))
            hasx = (ent & UInt32(1)) != UInt32(0); xb = hasx ? (xid[e] - Int32(1)) * Int32(8) : Int32(0)
            js = cj * Int32(4) + tj + Int32(1); jpq = _ldg_v4f32(posq, js); use_sh = sh_id < Int32(27)
            sh = use_sh ? _lds_v4f32(ssh, sh_id + Int32(1)) : (0.0f0, 0.0f0, 0.0f0, 0.0f0)
            xj = jpq[1] + sh[1]; yj = jpq[2] + sh[2]; zj = jpq[3] + sh[3]; qj = COUL ? jpq[4] : 0.0f0
            tyj = Int32(ts[js])
            a6j = (LJK == LJ_SEPARABLE || LJK == LJ_MIXED || (DISP && (LJK == LJ_TABLE_GLOBAL || LJK == LJ_LB_SHARED))) ? s6[js] : 0.0f0
            a12j = LJK == LJ_SEPARABLE ? s12[js] : 0.0f0
            hsj, e4j = (LJK == LJ_LB_SHARED && tyj != Int32(0)) ? ljp[tyj] : (0.0f0, 0.0f0)
            hm = _c4_half_mask(m8_e, ihalf)
            Base.Cartesian.@nexprs 4 b -> begin
                if (hm & UInt32(1 << (b - 1))) != UInt32(0)
                    oct = _c4_half_oct(Int32(b - 1), ihalf)
                    ii = (oct << Int32(2)) + ti + Int32(1); ipq = _lds_v4f32(sxq, ii)
                    dx = ipq[1] - xj; dy = ipq[2] - yj; dz = ipq[3] - zj
                    !use_sh && ((dx, dy, dz) = _mic_tri_or_ortho(dx, dy, dz, Lx, Ly, Lz, box, Val(TRI)))
                    r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                    excluded = hasx ? (((masks16[xb + oct + Int32(1)] >> (ti * Int32(4) + tj)) & UInt16(1)) != UInt16(0)) : false
                    if ((cj != S8 + oct) | (tj > ti)) & (r2 < Inf32) & (((r2 > 0.0f0) & (r2 < rc2_max || LJK == LJ_TABLE_GLOBAL || LJK == LJ_TABLE_SHARED || LJK == LJ_MIXED)) | excluded)
                        rinv = r2 > 0.0f0 ? _rsqrt_ftz(r2) : 0.0f0
                        _, en = _f32_eval_slow(r2, rinv, ipq[4], qj, excluded, ii, stb[ii], tyj,
                                               c6_u, c12_u, lj_u, a6j, a12j, hsj, e4j, mix4e, mixf2, mixsh,
                                               lrc2u, irc6, ljp2, ljp, ljp, sli, sab, ss6, ss6t,
                                               coul, disp, ljsw, Val(LJK), Val(LJEXCL), Val(COUL), Val(DISP),
                                               Val(SHIFT), Val(false), Val(false), Val(false), Val(false),
                                               Val(SAME_RC), Val(true))
                        e_acc += Float64(en)
                    end
                end
            end
        end
        e += e_step
    end
    es = _warp_sum_f64(e_acc)
    lane == Int32(0) && es != 0.0 && (@inbounds Definitions.@red E_scalar[1] += es)
    return
end

# ---------- Spill-checked C_4 Launchers (maxregs=48 -> 56 -> 64, concurrent slow_stream) ----------

const _C4_MR_CACHE = Dict{Any,Int}()

function _launch_c4_fast_mr!(fargs, ks::Int, ns::Int)
    k48 = @cuda launch=false maxregs=48 _cluster_pair_c4_fast_clean!(fargs...)
    mr = get!(_C4_MR_CACHE, k48.fun) do
        CUDA.memory(k48).local == 0 && return 48
        k56 = @cuda launch=false maxregs=56 _cluster_pair_c4_fast_clean!(fargs...)
        CUDA.memory(k56).local == 0 && return 56
        return 64
    end
    mr == 48 ? k48(fargs...; threads=128, blocks=(ks, ns)) :
    mr == 56 ? (@cuda threads=128 blocks=(ks, ns) maxregs=56 _cluster_pair_c4_fast_clean!(fargs...)) :
               (@cuda threads=128 blocks=(ks, ns) maxregs=64 _cluster_pair_c4_fast_clean!(fargs...))
    return nothing
end

function _c4_split_ks(ns::Int)
    nsm, _, _, _, rsm, bsm = _device_caps()
    cta_sm = max(1, min(bsm, rsm ÷ (48 * 128)))
    return min(nextpow(2, max(1, cld(max(nsm * cta_sm, 1), max(ns, 1)))), 8)
end

@inline _c4_ts_arg(eng::ClusterPairEngine) = _use_ts8(eng) ? eng.list.ts8 : eng.list.ts

function _launch_c4_split!(eng::ClusterPairEngine{Float32}, ljk_use::Int, n_arg::Int32; trace::Bool=false)
    L = eng.list; _ensure_slow_stream!(eng)
    fc_data = _slot_fc_data(eng); fc_scale = _slot_force_scale(eng); fc_stride = Int32(size(fc_data, 1))
    c_r2 = eng.coulomb ? _select_f32_coul(eng.coul, eng.coul_tab, eng.dispersion, true, eng.coul_sq) : eng.coul
    d_r2 = eng.dispersion ? _select_f32_disp(eng.disp, eng.disp_tab, true) : eng.disp
    lj_u_arg = ljk_use == LJ_UNIFORM ? eng.lj_uniform : (0.0f0, 0.0f0, eng.lrc2u, 0.0f0)
    ljp2_arg = (ljk_use == LJ_TABLE_SHARED && eng.ljp2_const !== nothing) ? eng.ljp2_const : eng.ljp2_act
    vct = (eng.coulomb && c_r2 isa _FastCoulTab) ? (c_r2.nbins <= Int32(32) ? Val(32) : (c_r2.nbins <= Int32(64) ? Val(64) : Val(0))) : Val(0)
    vlj = ljk_use == LJ_UNIFORM ? Val(LJ_UNIFORM) : Val(LJ_TABLE_SHARED)
    vljx = Val(eng.lj_excluded); vd = Val(eng.dispersion); vacc = _slot_accum_val(eng); vc = Val(eng.coulomb)
    vh = Val(eng.dispersion && eng.has_dc6); vtri = Val(L.triclinic)
    vsku = Val(eng.coulomb && eng.dispersion && (c_r2 isa _FastCoulTab) && (d_r2 isa _FastDispTab) && (c_r2.nbins == d_r2.nbins) && (c_r2.inv_h == d_r2.inv_h))
    ts_arg = _c4_ts_arg(eng); ks = _c4_split_ks(L.NSmax); sci_arg = _wlist_sci(L)
    bl_slow = min(max(1, cld(L.slow_cap, 8)), 12 * Int(_device_caps()[1]))
    fargs = trace ? (fc_data, fc_scale, fc_stride, L.posq, ts_arg, L.s6, sci_arg, L.cjw, L.m8w_fast, L.counts, L.geom,
                     ljp2_arg, eng.s6t_act, lj_u_arg, n_arg, c_r2, d_r2, eng.ljsw, vlj, vd, vacc, vc, vh, vct, vsku, vtri, eng.vtrace, Val(true)) :
                    (fc_data, fc_scale, fc_stride, L.posq, ts_arg, L.s6, sci_arg, L.cjw, L.m8w_fast, L.counts, L.geom,
                     ljp2_arg, eng.s6t_act, lj_u_arg, n_arg, c_r2, d_r2, eng.ljsw, vlj, vd, vacc, vc, vh, vct, vsku, vtri)
    if eng.slow_stream !== nothing && eng.slow_ev_start !== nothing && eng.slow_ev_done !== nothing
        main_s = CUDA.stream()
        CUDA.record(eng.slow_ev_start, main_s); CUDA.wait(eng.slow_ev_start, eng.slow_stream)
        _launch_c4_fast_mr!(fargs, ks, L.NSmax)
        GC.@preserve fc_data L ljp2_arg eng c_r2 d_r2 ts_arg begin
            if trace
                @cuda threads=128 blocks=bl_slow stream=eng.slow_stream _cluster_pair_c4_slow_flat!(
                    CUDA.cudaconvert(fc_data), fc_scale, fc_stride, CUDA.cudaconvert(L.posq), CUDA.cudaconvert(ts_arg),
                    CUDA.cudaconvert(L.s6), CUDA.cudaconvert(L.slow_tiles), CUDA.cudaconvert(L.counts),
                    CUDA.cudaconvert(L.geom), CUDA.cudaconvert(ljp2_arg), CUDA.cudaconvert(eng.s6t_act),
                    lj_u_arg, n_arg, CUDA.cudaconvert(c_r2), CUDA.cudaconvert(d_r2), eng.ljsw,
                    vlj, vljx, vd, vacc, vc, vh, vtri, CUDA.cudaconvert(eng.vtrace), Val(true))
            else
                @cuda threads=128 blocks=bl_slow stream=eng.slow_stream _cluster_pair_c4_slow_flat!(
                    CUDA.cudaconvert(fc_data), fc_scale, fc_stride, CUDA.cudaconvert(L.posq), CUDA.cudaconvert(ts_arg),
                    CUDA.cudaconvert(L.s6), CUDA.cudaconvert(L.slow_tiles), CUDA.cudaconvert(L.counts),
                    CUDA.cudaconvert(L.geom), CUDA.cudaconvert(ljp2_arg), CUDA.cudaconvert(eng.s6t_act),
                    lj_u_arg, n_arg, CUDA.cudaconvert(c_r2), CUDA.cudaconvert(d_r2), eng.ljsw,
                    vlj, vljx, vd, vacc, vc, vh, vtri)
            end
        end
        CUDA.record(eng.slow_ev_done, eng.slow_stream); CUDA.wait(eng.slow_ev_done, main_s)
    else
        _launch_c4_fast_mr!(fargs, ks, L.NSmax)
        if trace
            @cuda threads=128 blocks=bl_slow _cluster_pair_c4_slow_flat!(
                fc_data, fc_scale, fc_stride, L.posq, ts_arg, L.s6, L.slow_tiles, L.counts, L.geom,
                ljp2_arg, eng.s6t_act, lj_u_arg, n_arg, c_r2, d_r2, eng.ljsw, vlj, vljx, vd, vacc, vc, vh, vtri, eng.vtrace, Val(true))
        else
            @cuda threads=128 blocks=bl_slow _cluster_pair_c4_slow_flat!(
                fc_data, fc_scale, fc_stride, L.posq, ts_arg, L.s6, L.slow_tiles, L.counts, L.geom,
                ljp2_arg, eng.s6t_act, lj_u_arg, n_arg, c_r2, d_r2, eng.ljsw, vlj, vljx, vd, vacc, vc, vh, vtri)
        end
    end
    return nothing
end

function _launch_c4_pairs!(eng::ClusterPairEngine{Float32}, lst, rp2::Float32,
                           trace::Bool, same_rc::Bool, ::Val{EM}, ::Val{PRUNE}) where {EM,PRUNE}
    L = eng.list; L.NSmax == 0 && return nothing
    ljk_use = eng.ljk_act; swm = _lj_switch_mode(eng.ljsw)
    if !PRUNE && EM === :none && same_rc &&
       (swm == 0 || ((swm == 1 || swm == 2) && !eng.dispersion)) &&
       (ljk_use == LJ_UNIFORM || ljk_use == LJ_TABLE_SHARED) &&
       lst[3] === L.m8w && L.slow_cap > 0
        _launch_c4_split!(eng, ljk_use, eng.n_act; trace)
        return nothing
    end
    sciw, cjw, m8w, xidw = lst
    ranged = PRUNE && L.ranged_outer
    off_arg = ranged ? L.sc_off : sciw; len_arg = ranged ? L.sc_len : sciw
    ljp_arg = ljk_use == LJ_LB_SHARED ? eng.lb_ljp_act :
              ((ljk_use == LJ_TABLE_SHARED || ljk_use == LJ_TABLE_GLOBAL) ? eng.ljp_act : eng.ljp)
    n_arg = (ljk_use == LJ_TABLE_SHARED || ljk_use == LJ_TABLE_GLOBAL || ljk_use == LJ_LB_SHARED) ? eng.n_act : eng.ntypes
    ts_arg = _c4_ts_arg(eng)
    c_arg = EM === :none ? (eng.coulomb ? _select_f32_coul(eng.coul, eng.coul_tab, eng.dispersion, true, eng.coul_sq) : eng.coul) : eng.coul
    d_arg = EM === :none ? (eng.dispersion ? _select_f32_disp(eng.disp, eng.disp_tab, true) : eng.disp) : eng.disp
    ks = _c4_split_ks(L.NSmax)
    @cuda threads=128 blocks=(ks, L.NSmax) _cluster_pair_c4_general!(
        _slot_forces(eng), eng.Ec, eng.Vc, eng.E_scalar, eng.vtrace, L.posq, ts_arg, L.s6, L.s12,
        off_arg, len_arg, cjw, m8w, xidw, L.masks16, L.m8o, L.counts, L.geom,
        ljp_arg, eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, eng.lrc2u, eng.irc6, rp2,
        c_arg, d_arg, eng.ljsw, Val(ljk_use), Val(eng.lj_excluded), Val(eng.coulomb), Val(eng.dispersion),
        Val(EM), Val(trace), Val(same_rc), Val(PRUNE), Val(ranged), Val(L.triclinic), Val(eng.irc6 != 0.0f0))
    return nothing
end

function _launch_c4_energy_only!(eng::ClusterPairEngine{Float32}, E_scalar, posq, geom, sciw, cjw, m8w, xidw;
                                 cond_flag=nothing, cond_idx::Int32=Int32(0))
    L = eng.list; L.NSmax == 0 && return nothing
    ljk_use = eng.ljk_act
    ljp_arg = ljk_use == LJ_LB_SHARED ? eng.lb_ljp_act :
              ((ljk_use == LJ_TABLE_SHARED || ljk_use == LJ_TABLE_GLOBAL) ? eng.ljp_act : eng.ljp)
    n_arg = (ljk_use == LJ_TABLE_SHARED || ljk_use == LJ_TABLE_GLOBAL || ljk_use == LJ_LB_SHARED) ? eng.n_act : eng.ntypes
    ts_arg = _c4_ts_arg(eng); ks = _c4_split_ks(L.NSmax)
    @cuda threads=128 blocks=(ks, L.NSmax) _cluster_pair_c4_energy_only!(
        E_scalar, posq, ts_arg, L.s6, L.s12, sciw, cjw, m8w, xidw, L.masks16, L.counts, geom,
        ljp_arg, eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, eng.lrc2u, eng.irc6,
        eng.coul, eng.disp, eng.ljsw, Val(ljk_use), Val(eng.lj_excluded), Val(eng.coulomb),
        Val(eng.dispersion), Val(eng.same_rc), Val(L.triclinic), Val(eng.irc6 != 0.0f0), cond_flag, cond_idx)
    return nothing
end
