# =========================
#   Tile-Level Fast/Slow Split Compaction & Production F32 Direct-Space Kernels
# =========================
# Splits each pruned working-list entry into:
# - `m8w_fast` (~96% clean off-diagonal, non-excluded, `sh_id < 27` `C_8 × J_4` tiles),
#   evaluated by `_cluster_pair_kernel_f32shift_fast_clean!` (2-warp 64-thread CTA, `maxregs=64`,
#   `0 B` spill, zero inline slow path, `vote_any_sync` warp-uniform skip, branchless fixed64);
# - `slow_tiles` (~4% self-cluster, excluded, or `sh_id == 27` MIC tiles packed as
#   `(w0, m64)::NTuple{2,UInt64}`), evaluated by `_cluster_pair_kernel_f32shift_slow_flat!`
#   (1-warp-per-tile grid-stride, ~33 regs, `0 B` spill, zero load imbalance).
# `m8w` itself remains 100% untouched for energy, virial-trace, DualRC, MC-scalar, and fallback paths.

# ---------- SoA `fc_i64` / `fc` (nslot, 3) coalesced linear indexing ----------

@inline _fc_linidx(::AbstractMatrix, s::Int32, c0::Int32, stride::Int32) =
    s + c0 * stride

# ---------- Clean fast-tile F32-shift force kernel (2-warp/4-warp CTA, SMEM tables, 0 B spill) ----------

@inline function _f32shift_fast_clean_body!(fc_data, fc_scale::Float32, fc_stride::Int32,
                                            posq, ts, s6, sci, cjl, m8_fast, counts, box,
                                            ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32,
                                            coul::CP, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD},
                                            ::Val{LJK}, ::Val{DISP}, ::Val{ACC}, ::Val{COUL}, ::Val{HAS_DC6},
                                            ::Val{NWARP}, ::Val{CTAB_CAP}, ::Val{DTAB_CAP}, ::Val{LJP2_CAP},
                                            ::Val{SHARE_KU}, vtr, ::Val{VT}) where {CP,DPL,VDWMOD,LJK,DISP,ACC,COUL,HAS_DC6,NWARP,CTAB_CAP,DTAB_CAP,LJP2_CAP,SHARE_KU,VT}
    SHARE_CX = COUL && _has_coul_x(coul)
    USE_EO = COUL && _f32_coul_use_eo(coul)
    NEED_SS6 = DISP && HAS_DC6 && (LJK == LJ_TABLE_SHARED)
    DIRECT_IR2 = !COUL && (VDWMOD == 0) && !(DISP && HAS_DC6)
    SMEM_C = (CTAB_CAP > 0) && (coul isa _FastCoulTab)
    SMEM_D = (DTAB_CAP > 0) && DISP && (disp isa _FastDispTab)
    SMEM_L = (LJP2_CAP > 0) && (LJK != LJ_UNIFORM)
    rc2 = COUL ? coul.rc2 : lj_u[3]
    S = blockIdx().y - Int32(1); part = blockIdx().x - Int32(1)
    @inbounds begin
        (S >= counts[CL_NS] || _list_invalid_or_promote!(counts)) && return
        e0, eb = _sci_range(sci, S + Int32(1))
    end
    e_blk = e0 + Int32(1) + part
    e_blk > eb && return

    tid = threadIdx().x - Int32(1)
    wid = tid >> Int32(5); lane = tid & Int32(31)
    ti = lane & Int32(7); tj_loc = lane >> Int32(3)
    wp = (NWARP == 4) ? (wid >> Int32(1)) : Int32(0)
    wj = (NWARP == 4) ? (wid & Int32(1)) : wid
    e = e_blk + wp * gridDim().x

    OFF_SXQ  = 0
    OFF_SSH  = 16 * SUPER
    OFF_CTAB = OFF_SSH + 16 * 27
    OFF_DTAB = OFF_CTAB + (SMEM_C ? 16 * CTAB_CAP : 0)
    OFF_LJP2 = OFF_DTAB + (SMEM_D ? 16 * DTAB_CAP : 0)
    OFF_STB  = OFF_LJP2 + (SMEM_L ? 8 * LJP2_CAP : 0)
    OFF_SS6  = OFF_STB + (LJK == LJ_UNIFORM ? 0 : 4 * SUPER)
    OFF_SS6T = OFF_SS6 + (NEED_SS6 ? 4 * SUPER : 0)
    PAIR_BYTES = OFF_SS6T + (NEED_SS6 ? 4 * 32 : 0)
    TOTAL_U128 = cld(max(PAIR_BYTES, 3 * NWARP * SUPER * 4), 16)

    smem   = CuStaticSharedArray(UInt128, TOTAL_U128)
    sxq    = _smem_vec(smem, UInt128, OFF_SXQ, SUPER)
    ssh    = _smem_vec(smem, UInt128, OFF_SSH, 27)
    s_ctab = _smem_vec(smem, UInt128, SMEM_C ? OFF_CTAB : 0, SMEM_C ? CTAB_CAP : 1)
    s_dtab = _smem_vec(smem, UInt128, SMEM_D ? OFF_DTAB : 0, SMEM_D ? DTAB_CAP : 1)
    s_ljp2 = _smem_vec(smem, UInt64,  SMEM_L ? OFF_LJP2 : 0, SMEM_L ? LJP2_CAP : 1)
    stb    = _smem_vec(smem, Int32,   LJK == LJ_UNIFORM ? 0 : OFF_STB, LJK == LJ_UNIFORM ? 1 : SUPER)
    ss6    = _smem_vec(smem, Float32, NEED_SS6 ? OFF_SS6 : 0, NEED_SS6 ? SUPER : 1)
    ss6t   = _smem_vec(smem, Float32, NEED_SS6 ? OFF_SS6T : 0, NEED_SS6 ? 32 : 1)

    ts = CUDA.Const(ts); s6 = CUDA.Const(s6); s6t = CUDA.Const(s6t)
    cjl = CUDA.Const(cjl); m8_fast = CUDA.Const(m8_fast)

    i_lj_bits = UInt32(0)
    @inbounds begin
        if (NWARP == 2) || (tid < Int32(SUPER))
            a_loc = tid + Int32(1)
            a = S * Int32(SUPER) + a_loc
            pq = _ldg_v4f32(posq, a)
            _sts_v4f32!(sxq, a_loc, (pq[1], pq[2], pq[3], COUL ? coul.C * pq[4] : 0.0f0))
            if LJK != LJ_UNIFORM
                ty_a = Int32(ts[a])
                stb[a_loc] = ty_a != Int32(0) ? (ty_a - Int32(1)) * ntypes : Int32(-1)
                NEED_SS6 && (ss6[a_loc] = s6[a])
            end
        end
        if NWARP == 4
            if (tid >= Int32(64)) && (tid < Int32(91))
                _sts_v4f32!(ssh, tid - Int32(63), _shift_vec_box(Float32, tid - Int32(64), box))
            end
        elseif tid < Int32(27)
            _sts_v4f32!(ssh, tid + Int32(1), _shift_vec_box(Float32, tid, box))
        end
        if SMEM_C
            k = tid
            while k < coul.nbins
                _sts_v4f32!(s_ctab, k + Int32(1), _ldg_v4f32(coul.tab, k + Int32(1)))
                k += Int32(NWARP * 32)
            end
        end
        if SMEM_D
            k = tid
            while k < disp.nbins
                _sts_v4f32!(s_dtab, k + Int32(1), _ldg_v4f32(disp.tab, k + Int32(1)))
                k += Int32(NWARP * 32)
            end
        end
        if SMEM_L
            nn = ntypes * ntypes
            k = tid
            while k < nn
                _sts_v2f32!(s_ljp2, k + Int32(1), _ldg_v2f32(ljp2, k + Int32(1)))
                k += Int32(NWARP * 32)
            end
        end
        if LJK == LJ_UNIFORM
            base_a = S * Int32(SUPER) + ti + Int32(1)
            Base.Cartesian.@nexprs 8 c -> begin
                if ts[base_a + Int32((c - 1) * 8)] != Int32(0)
                    i_lj_bits |= (UInt32(1) << Int32(c - 1))
                end
            end
        elseif NEED_SS6 && tid < ntypes
            ss6t[tid + Int32(1)] = s6t[tid + Int32(1)]
        end
    end
    sync_threads()
    if LJK != LJ_UNIFORM
        @inbounds Base.Cartesian.@nexprs 8 c -> begin
            if stb[Int32((c - 1) * 8) + ti + Int32(1)] >= Int32(0)
                i_lj_bits |= (UInt32(1) << Int32(c - 1))
            end
        end
    end

    ljp2_use = SMEM_L ? s_ljp2 : ljp2
    c6_u = (LJK == LJ_UNIFORM) ? 6.0f0 * lj_u[1] : 0.0f0
    c12_u = (LJK == LJ_UNIFORM) ? 12.0f0 * lj_u[2] : 0.0f0
    c6m_u = (LJK == LJ_UNIFORM) ? lj_u[1] : 0.0f0
    r_chk = 0.0f0; wt_acc = 0.0
    Base.Cartesian.@nexprs 8 c -> (fxi_c = 0.0f0; fyi_c = 0.0f0; fzi_c = 0.0f0)
    e_step = (NWARP == 4) ? (gridDim().x << Int32(1)) : gridDim().x

    @inbounds begin
        imask = e <= eb ? UInt32(m8_fast[Int32(2) * e - Int32(1) + wj]) : UInt32(0)
        while e <= eb
            e_next = e + e_step; wj_next = wj ⊻ Int32(1)
            if vote_any_sync(0xffffffff, imask != UInt32(0))
                ent = cjl[e]
                cj = Int32(ent >> Int32(6))
                sh_id = Int32((ent >> Int32(1)) & UInt32(31))
                js = cj * Int32(CLUSTER) + ((wj << Int32(2)) + tj_loc) + Int32(1)
                jpq = _ldg_v4f32(posq, js)
                tyj = Int32(ts[js])
                ij_lj = (tyj != Int32(0)) ? i_lj_bits : UInt32(0)
                sh = _lds_v4f32(ssh, sh_id + Int32(1))
                xj = jpq[1] + sh[1]; yj = jpq[2] + sh[2]; zj = jpq[3] + sh[3]; qj = jpq[4]
                fjx = 0.0f0; fjy = 0.0f0; fjz = 0.0f0; wt_tile = 0.0f0

                eff_mask = COUL ? imask : (imask & ij_lj)
                Base.Cartesian.@nexprs 8 c -> begin
                    if ((eff_mask >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                        ii = Int32((c - 1) * 8) + ti + Int32(1)
                        xi, yi, zi, qi = _lds_v4f32(sxq, ii)
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        if (r2 > 0.0f0) & (r2 < rc2)
                            if COUL
                                f, rinv, ir2, x_c, k_sh, u_sh = _f32_eval_fast_coul_smem(
                                    r2, qi, qj, coul, s_ctab, Val(USE_EO), Val(SMEM_C), Val(SHARE_KU))
                                if ((ij_lj >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                                    ti_off = (LJK == LJ_UNIFORM) ? Int32(0) : stb[ii]
                                    s6i = NEED_SS6 ? ss6[ii] : 0.0f0
                                    f += _f32_eval_fast_lj_ex(
                                        r2, rinv, ir2, x_c, k_sh, u_sh, ti_off,
                                        (LJK == LJ_UNIFORM) ? Int32(0) : tyj, s6i,
                                        c6_u, c12_u, c6m_u, ljp2_use, ss6t, disp, s_dtab, ljsw, 0.0f0,
                                        Val(LJK), Val(DISP), Val(false), Val(SHARE_CX), Val(HAS_DC6),
                                        Val(SMEM_D), Val(SHARE_KU))
                                end
                            else
                                rinv = DIRECT_IR2 ? 0.0f0 : _rsqrt_ftz(r2)
                                ir2 = DIRECT_IR2 ? _rcp_ftz(r2) : (rinv * rinv)
                                ti_off = (LJK == LJ_UNIFORM) ? Int32(0) : stb[ii]
                                s6i = NEED_SS6 ? ss6[ii] : 0.0f0
                                f = _f32_eval_fast_lj_ex(
                                    r2, rinv, ir2, 0.0f0, Int32(0), 0.0f0, ti_off,
                                    (LJK == LJ_UNIFORM) ? Int32(0) : tyj, s6i,
                                    c6_u, c12_u, c6m_u, ljp2_use, ss6t, disp, s_dtab, ljsw, 0.0f0,
                                    Val(LJK), Val(DISP), Val(false), Val(false), Val(HAS_DC6),
                                    Val(SMEM_D), Val(false))
                            end
                            VT && (wt_tile = muladd(f, r2, wt_tile))
                            fxp = f * dx; fyp = f * dy; fzp = f * dz
                            fxi_c += fxp; fyi_c += fyp; fzi_c += fzp
                            fjx -= fxp; fjy -= fyp; fjz -= fzp
                        end
                    end
                end
                VT && (wt_acc += Float64(wt_tile))
                imask = e_next <= eb ? UInt32(m8_fast[Int32(2) * e_next - Int32(1) + wj_next]) : UInt32(0)
                r = _reduce3(fjx, fjy, fjz, ti)
                if (ti < Int32(3)) & (r != 0.0f0)
                    r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, js, ti, fc_stride), r, fc_scale, r_chk)
                end
            else
                imask = e_next <= eb ? UInt32(m8_fast[Int32(2) * e_next - Int32(1) + wj_next]) : UInt32(0)
            end
            e = e_next; wj = wj_next
        end

        Base.Cartesian.@nexprs 8 c -> begin
            fxi_c = _reduce_i(fxi_c); fyi_c = _reduce_i(fyi_c); fzi_c = _reduce_i(fzi_c)
        end
        sync_threads()
        s_fx = _smem_mat(smem, Float32, 0, SUPER, NWARP)
        s_fy = _smem_mat(smem, Float32, 4 * SUPER * NWARP, SUPER, NWARP)
        s_fz = _smem_mat(smem, Float32, 8 * SUPER * NWARP, SUPER, NWARP)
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
            fx_t != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(0), fc_stride), fx_t, fc_scale, r_chk))
            fy_t != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(1), fc_stride), fy_t, fc_scale, r_chk))
            fz_t != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(2), fc_stride), fz_t, fc_scale, r_chk))
        end
        if VT
            w64 = _warp_sum_f64(wt_acc)
            lane_e == Int32(0) && w64 != 0.0 && (Definitions.@red vtr[1] += w64)
        end
        _latch_fixed_rchk!(counts, r_chk, fc_scale, Val(ACC))
    end
    return
end

function _cluster_pair_kernel_f32shift_fast_clean!(fc_data, fc_scale::Float32, fc_stride::Int32, posq, ts, s6, sci, cjl, m8_fast, counts, box, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, coul::CP, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD}, vlj::Val{LJK}, vd::Val{DISP}, vacc::Val{ACC}) where {CP,DPL,VDWMOD,LJK,DISP,ACC}
    _f32shift_fast_clean_body!(fc_data, fc_scale, fc_stride, posq, ts, s6, sci, cjl, m8_fast, counts, box, ljp2, s6t, lj_u, ntypes, coul, disp, ljsw, vlj, vd, vacc, Val(true), Val(true), Val(2), Val(0), Val(0), Val(0), Val(false), nothing, Val(false)); return
end

function _cluster_pair_kernel_f32shift_fast_clean!(fc_data, fc_scale::Float32, fc_stride::Int32, posq, ts, s6, sci, cjl, m8_fast, counts, box, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, coul::CP, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD}, vlj::Val{LJK}, vd::Val{DISP}, vacc::Val{ACC}, vc::Val{COUL}, vh::Val{HAS_DC6}, vnw::Val{NWARP}, vct::Val{CTAB_CAP}, vdt::Val{DTAB_CAP}, vlp::Val{LJP2_CAP}, vsku::Val{SHARE_KU}) where {CP,DPL,VDWMOD,LJK,DISP,ACC,COUL,HAS_DC6,NWARP,CTAB_CAP,DTAB_CAP,LJP2_CAP,SHARE_KU}
    _f32shift_fast_clean_body!(fc_data, fc_scale, fc_stride, posq, ts, s6, sci, cjl, m8_fast, counts, box, ljp2, s6t, lj_u, ntypes, coul, disp, ljsw, vlj, vd, vacc, vc, vh, vnw, vct, vdt, vlp, vsku, nothing, Val(false)); return
end

function _cluster_pair_kernel_f32shift_fast_clean!(fc_data, fc_scale::Float32, fc_stride::Int32, posq, ts, s6, sci, cjl, m8_fast, counts, box, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, coul::CP, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD}, vlj::Val{LJK}, vd::Val{DISP}, vacc::Val{ACC}, vc::Val{COUL}, vh::Val{HAS_DC6}, vnw::Val{NWARP}, vct::Val{CTAB_CAP}, vdt::Val{DTAB_CAP}, vlp::Val{LJP2_CAP}, vsku::Val{SHARE_KU}, vtr, vvt::Val{VT}) where {CP,DPL,VDWMOD,LJK,DISP,ACC,COUL,HAS_DC6,NWARP,CTAB_CAP,DTAB_CAP,LJP2_CAP,SHARE_KU,VT}
    _f32shift_fast_clean_body!(fc_data, fc_scale, fc_stride, posq, ts, s6, sci, cjl, m8_fast, counts, box, ljp2, s6t, lj_u, ntypes, coul, disp, ljsw, vlj, vd, vacc, vc, vh, vnw, vct, vdt, vlp, vsku, vtr, vvt); return
end

# ---------- Flat 1-warp-per-tile slow-tile F32-shift kernel (~42 regs, 0 B SMEM, 0 B spill) ----------
@inline function _f32shift_slow_flat_body!(fc_data, fc_scale::Float32, fc_stride::Int32,
                                           posq, ts, s6, slow_tiles, counts, box, ljp2, s6t, lj_u::NTuple{4,Float32},
                                           ntypes::Int32, coul::CP, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD},
                                           rp2::Float32, ::Val{LJK}, ::Val{LJEXCL}, ::Val{DISP},
                                           ::Val{ACC}, ::Val{COUL}, ::Val{HAS_DC6}, vtr, ::Val{VT}) where {CP,DPL,VDWMOD,LJK,LJEXCL,DISP,ACC,COUL,HAS_DC6,VT}
    @inbounds _list_invalid_or_promote!(counts) && return
    nslow = @inbounds counts[CL_NSLOW]
    tid = threadIdx().x - Int32(1)
    t = ((blockIdx().x - Int32(1)) * blockDim().x + tid) >> Int32(5)
    t >= nslow && return
    stride_t = (gridDim().x * blockDim().x) >> Int32(5)
    lane = tid & Int32(31); ti = lane & Int32(7); tj_loc = lane >> Int32(3)
    c6_u = (LJK == LJ_UNIFORM) ? 6.0f0 * lj_u[1] : 0.0f0
    c12_u = (LJK == LJ_UNIFORM) ? 12.0f0 * lj_u[2] : 0.0f0
    c6m_u = (LJK == LJ_UNIFORM) ? lj_u[1] : 0.0f0
    rc2 = COUL ? coul.rc2 : lj_u[3]
    r_chk = 0.0f0; wt_acc = 0.0

    b_self = (ti + Int32(1) + tj_loc) & Int32(7)
    src_minus = (((ti - Int32(1) - tj_loc) & Int32(7)) + (tj_loc << Int32(3)) + Int32(1)) % UInt32
    self_active = (tj_loc < Int32(3)) | (ti < Int32(4))
    p_lo = min(ti, b_self); p_hi = max(ti, b_self)
    mbit_self = p_lo * Int32(8) + p_hi

    ts = CUDA.Const(ts); s6 = CUDA.Const(s6); s6t = CUDA.Const(s6t)
    @inbounds begin
        while t < nslow
            w0, m64 = _ldg_v2u64(slow_tiles, t + Int32(1))
            ci = Int32(w0 & UInt64(0x0fffffff))
            sh_id = Int32(w0 >> Int32(56))
            ai = ci * Int32(8) + ti + Int32(1)
            if sh_id == Int32(28)
                bi = ci * Int32(8) + b_self + Int32(1)
                ipq = _ldg_v4f32(posq, ai)
                jpq = _ldg_v4f32(posq, bi)
                dx = ipq[1] - jpq[1]; dy = ipq[2] - jpq[2]; dz = ipq[3] - jpq[3]
                r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                excluded = ((m64 >> mbit_self) & UInt64(1)) != UInt64(0)
                ok = self_active & (r2 < Inf32) & ((r2 > 0.0f0) | excluded)
                fxp = 0.0f0; fyp = 0.0f0; fzp = 0.0f0
                if ok & ((r2 < rc2) | excluded)
                    tyi = Int32(ts[ai]); tyj = Int32(ts[bi])
                    ti_off = tyi != Int32(0) ? (LJK == LJ_UNIFORM ? Int32(0) : (tyi - Int32(1)) * ntypes) : Int32(-1)
                    s6i = (DISP && HAS_DC6 && LJK == LJ_TABLE_SHARED && ti_off >= Int32(0)) ? s6[ai] : 0.0f0
                    f = _f32_eval_fast_slow(r2, COUL ? coul.C * ipq[4] : 0.0f0, jpq[4], excluded, ti_off, tyj, s6i,
                                            c6_u, c12_u, c6m_u, ljp2, s6t, coul, disp, ljsw, rc2,
                                            Val(LJK), Val(LJEXCL), Val(DISP), Val(COUL), Val(HAS_DC6))
                    VT && (wt_acc += Float64(f * r2))
                    fxp = f * dx; fyp = f * dy; fzp = f * dz
                end
                fx_net = fxp - shfl_sync(0xffffffff, fxp, src_minus)
                fy_net = fyp - shfl_sync(0xffffffff, fyp, src_minus)
                fz_net = fzp - shfl_sync(0xffffffff, fzp, src_minus)
                fxi = _reduce_i(fx_net); fyi = _reduce_i(fy_net); fzi = _reduce_i(fz_net)
                if tj_loc == Int32(0)
                    fxi != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(0), fc_stride), fxi, fc_scale, r_chk))
                    fyi != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(1), fc_stride), fyi, fc_scale, r_chk))
                    fzi != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(2), fc_stride), fzi, fc_scale, r_chk))
                end
            else
                j4 = Int32((w0 >> Int32(28)) & UInt64(0x0fffffff))
                cj = j4 >> Int32(1); wj = j4 & Int32(1)
                tj_s = (wj << Int32(2)) + tj_loc
                js = cj * Int32(8) + tj_s + Int32(1)

                ipq = _ldg_v4f32(posq, ai)
                jpq = _ldg_v4f32(posq, js)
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
        if VT
            w64 = _warp_sum_f64(wt_acc)
            lane == Int32(0) && w64 != 0.0 && (Definitions.@red vtr[1] += w64)
        end
        _latch_fixed_rchk!(counts, r_chk, fc_scale, Val(ACC))
    end
    return
end

function _cluster_pair_kernel_f32shift_slow_flat!(fc_data, fc_scale::Float32, fc_stride::Int32, posq, ts, s6, slow_tiles, counts, box, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, coul::CP, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD}, rp2::Float32, vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP}, vacc::Val{ACC}) where {CP,DPL,VDWMOD,LJK,LJEXCL,DISP,ACC}
    _f32shift_slow_flat_body!(fc_data, fc_scale, fc_stride, posq, ts, s6, slow_tiles, counts, box, ljp2, s6t, lj_u, ntypes, coul, disp, ljsw, rp2, vlj, vljx, vd, vacc, Val(true), Val(true), nothing, Val(false)); return
end

function _cluster_pair_kernel_f32shift_slow_flat!(fc_data, fc_scale::Float32, fc_stride::Int32, posq, ts, s6, slow_tiles, counts, box, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, coul::CP, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD}, rp2::Float32, vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP}, vacc::Val{ACC}, vc::Val{COUL}, vh::Val{HAS_DC6}) where {CP,DPL,VDWMOD,LJK,LJEXCL,DISP,ACC,COUL,HAS_DC6}
    _f32shift_slow_flat_body!(fc_data, fc_scale, fc_stride, posq, ts, s6, slow_tiles, counts, box, ljp2, s6t, lj_u, ntypes, coul, disp, ljsw, rp2, vlj, vljx, vd, vacc, vc, vh, nothing, Val(false)); return
end

function _cluster_pair_kernel_f32shift_slow_flat!(fc_data, fc_scale::Float32, fc_stride::Int32, posq, ts, s6, slow_tiles, counts, box, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, coul::CP, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD}, rp2::Float32, vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP}, vacc::Val{ACC}, vc::Val{COUL}, vh::Val{HAS_DC6}, vtr, vvt::Val{VT}) where {CP,DPL,VDWMOD,LJK,LJEXCL,DISP,ACC,COUL,HAS_DC6,VT}
    _f32shift_slow_flat_body!(fc_data, fc_scale, fc_stride, posq, ts, s6, slow_tiles, counts, box, ljp2, s6t, lj_u, ntypes, coul, disp, ljsw, rp2, vlj, vljx, vd, vacc, vc, vh, vtr, vvt); return
end

const _FAST_CLEAN_MR_CACHE = Dict{Any,Int}()

function _launch_fast_clean_mr!(args, th::Int, ks::Int, ns::Int, mr::Int)
    if mr == 48 || mr == 56
        k0 = mr == 48 ? (@cuda launch=false maxregs=48 _cluster_pair_kernel_f32shift_fast_clean!(args...)) :
                        (@cuda launch=false maxregs=56 _cluster_pair_kernel_f32shift_fast_clean!(args...))
        mr_use = get!(_FAST_CLEAN_MR_CACHE, (k0.fun, mr)) do
            CUDA.memory(k0).local == 0 && return mr
            if mr == 48
                k56 = @cuda launch=false maxregs=56 _cluster_pair_kernel_f32shift_fast_clean!(args...)
                CUDA.memory(k56).local == 0 && return 56
            end
            return 64
        end
        mr_use == mr && (k0(args...; threads=th, blocks=(ks, ns)); return nothing)
        mr = mr_use
    end
    mr == 56 ? (@cuda threads=th blocks=(ks, ns) maxregs=56 _cluster_pair_kernel_f32shift_fast_clean!(args...)) :
    mr == 64 ? (@cuda threads=th blocks=(ks, ns) maxregs=64 _cluster_pair_kernel_f32shift_fast_clean!(args...)) :
    mr == 72 ? (@cuda threads=th blocks=(ks, ns) maxregs=72 _cluster_pair_kernel_f32shift_fast_clean!(args...)) :
    mr > 0   ? (@cuda threads=th blocks=(ks, ns) maxregs=mr _cluster_pair_kernel_f32shift_fast_clean!(args...)) :
               (@cuda threads=th blocks=(ks, ns) _cluster_pair_kernel_f32shift_fast_clean!(args...))
    return nothing
end

function _launch_f32shift_split_k!(fc_data, fc_scale::Float32, fc_stride::Int32,
                                   posq, ts, s6, sciw, cjw, m8w_fast, slow_tiles, counts, geom,
                                   ljp2, s6t, lj_u, n_arg, coul, disp, ljsw, rp2::Float32,
                                   ns::Int, ks::Int, mr::Int, bl_slow::Int,
                                   vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP},
                                   vacc::Val{ACC}, vc::Val{COUL}=Val(true), vh::Val{HAS_DC6}=Val(true),
                                   vnw::Val{NWARP}=Val(2), vct::Val{CTAB_CAP}=Val(0),
                                   vdt::Val{DTAB_CAP}=Val(0), vlp::Val{LJP2_CAP}=Val(0),
                                   vsku::Val{SHARE_KU}=Val(false), vtr=nothing, vvt::Val{VT}=Val(false);
                                   slow_stream=nothing, slow_ev_start=nothing, slow_ev_done=nothing) where {LJK,LJEXCL,DISP,ACC,COUL,HAS_DC6,NWARP,CTAB_CAP,DTAB_CAP,LJP2_CAP,SHARE_KU,VT}
    th = NWARP * 32
    fargs = VT ? (fc_data, fc_scale, fc_stride, posq, ts, s6, sciw, cjw, m8w_fast, counts, geom,
                  ljp2, s6t, lj_u, n_arg, coul, disp, ljsw, vlj, vd, vacc, vc, vh, vnw, vct, vdt, vlp, vsku, vtr, vvt) :
                 (fc_data, fc_scale, fc_stride, posq, ts, s6, sciw, cjw, m8w_fast, counts, geom,
                  ljp2, s6t, lj_u, n_arg, coul, disp, ljsw, vlj, vd, vacc, vc, vh, vnw, vct, vdt, vlp, vsku)
    if slow_stream !== nothing && slow_ev_start !== nothing && slow_ev_done !== nothing
        main_s = CUDA.stream()
        CUDA.record(slow_ev_start, main_s); CUDA.wait(slow_ev_start, slow_stream)
        _launch_fast_clean_mr!(fargs, th, ks, ns, mr)
        GC.@preserve fc_data posq ts s6 slow_tiles counts geom ljp2 s6t coul disp vtr begin
            if VT
                @cuda threads=128 blocks=bl_slow stream=slow_stream _cluster_pair_kernel_f32shift_slow_flat!(
                    CUDA.cudaconvert(fc_data), fc_scale, fc_stride, CUDA.cudaconvert(posq), CUDA.cudaconvert(ts),
                    CUDA.cudaconvert(s6), CUDA.cudaconvert(slow_tiles), CUDA.cudaconvert(counts), CUDA.cudaconvert(geom),
                    CUDA.cudaconvert(ljp2), CUDA.cudaconvert(s6t), lj_u, n_arg, CUDA.cudaconvert(coul), CUDA.cudaconvert(disp),
                    ljsw, rp2, vlj, vljx, vd, vacc, vc, vh, CUDA.cudaconvert(vtr), vvt)
            else
                @cuda threads=128 blocks=bl_slow stream=slow_stream _cluster_pair_kernel_f32shift_slow_flat!(
                    CUDA.cudaconvert(fc_data), fc_scale, fc_stride, CUDA.cudaconvert(posq), CUDA.cudaconvert(ts),
                    CUDA.cudaconvert(s6), CUDA.cudaconvert(slow_tiles), CUDA.cudaconvert(counts), CUDA.cudaconvert(geom),
                    CUDA.cudaconvert(ljp2), CUDA.cudaconvert(s6t), lj_u, n_arg, CUDA.cudaconvert(coul), CUDA.cudaconvert(disp),
                    ljsw, rp2, vlj, vljx, vd, vacc, vc, vh)
            end
        end
        CUDA.record(slow_ev_done, slow_stream); CUDA.wait(slow_ev_done, main_s)
    else
        _launch_fast_clean_mr!(fargs, th, ks, ns, mr)
        if VT
            @cuda threads=128 blocks=bl_slow _cluster_pair_kernel_f32shift_slow_flat!(
                fc_data, fc_scale, fc_stride, posq, ts, s6, slow_tiles, counts, geom,
                ljp2, s6t, lj_u, n_arg, coul, disp, ljsw, rp2, vlj, vljx, vd, vacc, vc, vh, vtr, vvt)
        else
            @cuda threads=128 blocks=bl_slow _cluster_pair_kernel_f32shift_slow_flat!(
                fc_data, fc_scale, fc_stride, posq, ts, s6, slow_tiles, counts, geom,
                ljp2, s6t, lj_u, n_arg, coul, disp, ljsw, rp2, vlj, vljx, vd, vacc, vc, vh)
        end
    end
    return nothing
end
