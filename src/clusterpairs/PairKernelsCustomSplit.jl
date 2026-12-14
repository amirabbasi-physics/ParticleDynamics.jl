# =========================
#   Split Fast-Clean + Slow-Flat Kernels for Pluggable Custom Pair Functors (`C_8` & `C_4`)
# =========================
# Mirrors `PairKernelsF32Split.jl` & `PairKernelsF32C4.jl` for ANY `AbstractClusterPairFunctor`:
# - Walks `m8w_fast` with ZERO exclusion / self-cluster / MIC branches in `fast_clean!`,
#   while `slow_flat!` runs concurrently on `eng.slow_stream` over `slow_tiles[1..CL_NSLOW]`.
# - Pre-folds `coul.C` into `s_xyq[a].w` (saves 1 FMUL/pair), caches cubic Coulomb table
#   `ctab` (`32`/`64` bins) in SMEM, uses deferred `r_chk` with `Val{ACC} ∈ {:f32,:i32,:i64}`,
#   supports `_RangedSlice` & `Val{VT}` (`vtrace`) for NPT-CR / PIMD.

@inline function _custom_clean_coul_disp_f32(r2::Float32, rinv::Float32, qi_c::Float32, qj::Float32,
                                             s6i::Float32, s6j::Float32, coul::CP, disp::DP, s_ctab,
                                             ::Val{COUL}, ::Val{DISP}, ::Val{SMEM_C}) where {CP,DP,COUL,DISP,SMEM_C}
    f = 0.0f0
    ir2 = rinv * rinv
    if COUL && (r2 < coul.rc2)
        pf = if SMEM_C
            _eval_cubic_tab(s_ctab, coul.nbins, coul.inv_h, r2)
        else
            x = _has_coul_x(coul) ? muladd(r2, coul.sx, -1.0f0) : 0.0f0
            _f32_eval_coul_pf(coul, r2, x, Val(false))
        end
        f = muladd(qi_c * qj, muladd(rinv, ir2, -pf), f)
    end
    if DISP
        c6m = s6i * s6j
        if (c6m != 0.0f0) && (r2 < disp.rc2)
            ir6 = ir2 * ir2 * ir2; ir8 = ir6 * ir2
            pf6 = _f32_eval_disp_pf(disp, r2, 0.0f0, Val(false), Val(false))
            f = muladd(-c6m, muladd(6.0f0, ir8, -pf6), f)
        end
    end
    return f
end

# ---------- C_8 Custom Fast-Clean Kernel (2-warp CTA, SMEM ctab, pre-folded coul.C, deferred r_chk) ----------

function _cluster_pair_custom_fast_clean!(fc_data, fc_scale::Float32, fc_stride::Int32,
                                          posq, s6, slot_ctx, sci, cjl, m8_fast, counts, box,
                                          pf::PF, data, step_data, pf_rc2::Float32,
                                          coul::CP, disp::DP, vtr,
                                          ::Val{COUL}, ::Val{DISP}, ::Val{ACC},
                                          ::Val{CTAB_CAP}, ::Val{VT}, ::Val{TRI}) where {PF,CP,DP,COUL,DISP,ACC,CTAB_CAP,VT,TRI}
    CTX = eltype(slot_ctx)
    SMEM_C = (CTAB_CAP > 0) && COUL && (coul isa _FastCoulTab)
    S = blockIdx().y - Int32(1); part = blockIdx().x - Int32(1)
    @inbounds begin
        (S >= counts[CL_NS] || _list_invalid_or_promote!(counts)) && return
        e0, eb = _sci_range(sci, S + Int32(1))
    end
    e = e0 + Int32(1) + part
    e > eb && return

    tid = threadIdx().x - Int32(1)
    wid = tid >> Int32(5); lane = tid & Int32(31)
    ti = lane & Int32(7); tj_loc = lane >> Int32(3); wj = wid

    s_xyq  = CuStaticSharedArray(UInt128, SUPER)
    s_ctx  = CuStaticSharedArray(CTX, SUPER)
    s_s6   = CuStaticSharedArray(Float32, DISP ? SUPER : 1)
    s_sh   = CuStaticSharedArray(UInt128, 27)
    s_ctab = CuStaticSharedArray(UInt128, SMEM_C ? CTAB_CAP : 1)

    Lx, Ly, Lz = _box_lengths_T(Float32, box)
    rc2_max = max(pf_rc2, COUL ? coul.rc2 : 0.0f0, DISP ? disp.rc2 : 0.0f0)
    cjl = CUDA.Const(cjl); m8_fast = CUDA.Const(m8_fast); slot_ctx = CUDA.Const(slot_ctx)
    DISP && (s6 = CUDA.Const(s6))

    @inbounds begin
        a_loc = tid + Int32(1); a = S * Int32(SUPER) + a_loc
        pq = _ldg_v4f32(posq, a)
        _sts_v4f32!(s_xyq, a_loc, (pq[1], pq[2], pq[3], COUL ? coul.C * pq[4] : 0.0f0))
        s_ctx[a_loc] = slot_ctx[a]
        DISP && (s_s6[a_loc] = s6[a])
        tid < Int32(27) && _sts_v4f32!(s_sh, tid + Int32(1), _shift_vec_tri_or_ortho(tid, Lx, Ly, Lz, box, Val(TRI)))
        if SMEM_C && tid < coul.nbins
            _sts_v4f32!(s_ctab, tid + Int32(1), _ldg_v4f32(coul.tab, tid + Int32(1)))
        end
    end
    sync_threads()

    Base.Cartesian.@nexprs 8 c -> (fxi_c = 0.0f0; fyi_c = 0.0f0; fzi_c = 0.0f0)
    r_chk = 0.0f0; vt_acc = 0.0
    @inbounds begin
        while e <= eb
            imask = UInt32(m8_fast[Int32(2) * e - Int32(1) + wj])
            if imask != UInt32(0)
                ent = cjl[e]; cj = Int32(ent >> Int32(6)); sh_id = Int32((ent >> Int32(1)) & UInt32(31))
                tj = (wj << Int32(2)) + tj_loc
                js = cj * Int32(CLUSTER) + tj + Int32(1)
                jpq = _ldg_v4f32(posq, js); sh = _lds_v4f32(s_sh, sh_id + Int32(1))
                xj = jpq[1] + sh[1]; yj = jpq[2] + sh[2]; zj = jpq[3] + sh[3]
                qj = COUL ? jpq[4] : 0.0f0
                cj_ctx = slot_ctx[js]; s6j = DISP ? s6[js] : 0.0f0
                fjx = 0.0f0; fjy = 0.0f0; fjz = 0.0f0
                Base.Cartesian.@nexprs 8 c -> begin
                    if ((imask >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                        ii = Int32((c - 1) * 8) + ti + Int32(1)
                        ipq = _lds_v4f32(s_xyq, ii)
                        dx = ipq[1] - xj; dy = ipq[2] - yj; dz = ipq[3] - zj
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        if (r2 > 0.0f0) & (r2 < rc2_max)
                            rinv = _rsqrt_ftz(r2)
                            f = 0.0f0
                            if r2 < pf_rc2
                                fp, _ = cluster_pair_eval(pf, data, step_data, s_ctx[ii], cj_ctx, r2, rinv, Val(false))
                                f += fp
                            end
                            if COUL || DISP
                                f += _custom_clean_coul_disp_f32(r2, rinv, ipq[4], qj,
                                         DISP ? s_s6[ii] : 0.0f0, s6j, coul, disp, s_ctab,
                                         Val(COUL), Val(DISP), Val(SMEM_C))
                            end
                            VT && (vt_acc += Float64(f * r2))
                            fxp = f * dx; fyp = f * dy; fzp = f * dz
                            fxi_c += fxp; fyi_c += fyp; fzi_c += fzp
                            fjx -= fxp; fjy -= fyp; fjz -= fzp
                        end
                    end
                end
                rj = _reduce3(fjx, fjy, fjz, ti)
                if (ti < Int32(3)) & (rj != 0.0f0)
                    r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, js, ti, fc_stride), rj, fc_scale, r_chk)
                end
            end
            e += gridDim().x
            wj = wj ⊻ Int32(1)
        end
        if VT
            w64 = _warp_sum_f64(vt_acc)
            lane == Int32(0) && w64 != 0.0 && (Definitions.@red vtr[1] += w64)
        end
        Base.Cartesian.@nexprs 8 c -> begin
            fxi_c = _reduce_i(fxi_c); fyi_c = _reduce_i(fyi_c); fzi_c = _reduce_i(fzi_c)
        end
        if lane < Int32(8)
            Base.Cartesian.@nexprs 8 c -> begin
                ai = S * Int32(SUPER) + Int32((c - 1) * 8) + lane + Int32(1)
                fxi_c != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(0), fc_stride), fxi_c, fc_scale, r_chk))
                fyi_c != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(1), fc_stride), fyi_c, fc_scale, r_chk))
                fzi_c != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(2), fc_stride), fzi_c, fc_scale, r_chk))
            end
        end
        _latch_fixed_rchk!(counts, r_chk, fc_scale, Val(ACC))
    end
    return
end

# ---------- C_8 Custom Slow-Flat Kernel (1 warp/tile, self-cluster butterfly + exclusions + MIC) ----------

function _cluster_pair_custom_slow_flat!(fc_data, fc_scale::Float32, fc_stride::Int32,
                                         posq, s6, slot_ctx, slow_tiles, counts, box,
                                         pf::PF, data, step_data, pf_rc2::Float32,
                                         coul::CP, disp::DP, vtr,
                                         ::Val{COUL}, ::Val{DISP}, ::Val{LJEXCL},
                                         ::Val{ACC}, ::Val{VT}, ::Val{TRI}) where {PF,CP,DP,COUL,DISP,LJEXCL,ACC,VT,TRI}
    @inbounds _list_invalid_or_promote!(counts) && return
    nslow = @inbounds counts[CL_NSLOW]
    tid = threadIdx().x - Int32(1)
    t = ((blockIdx().x - Int32(1)) * blockDim().x + tid) >> Int32(5)
    t >= nslow && return
    stride_t = (gridDim().x * blockDim().x) >> Int32(5)
    lane = tid & Int32(31); ti = lane & Int32(7); tj_loc = lane >> Int32(3)
    Lx, Ly, Lz = _box_lengths_T(Float32, box)
    rc2_max = max(pf_rc2, COUL ? coul.rc2 : 0.0f0, DISP ? disp.rc2 : 0.0f0)
    r_chk = 0.0f0; wt_acc = 0.0

    b_self = (ti + Int32(1) + tj_loc) & Int32(7)
    src_minus = (((ti - Int32(1) - tj_loc) & Int32(7)) + (tj_loc << Int32(3)) + Int32(1)) % UInt32
    self_active = (tj_loc < Int32(3)) | (ti < Int32(4))
    p_lo = min(ti, b_self); p_hi = max(ti, b_self)
    mbit_self = p_lo * Int32(8) + p_hi

    slot_ctx = CUDA.Const(slot_ctx); DISP && (s6 = CUDA.Const(s6))
    @inbounds begin
        while t < nslow
            w0, m64 = _ldg_v2u64(slow_tiles, t + Int32(1))
            ci = Int32(w0 & UInt64(0x0fffffff))
            sh_id = Int32(w0 >> Int32(56))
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
                    pos = r2 > 0.0f0; rinv = pos ? _rsqrt_ftz(r2) : 0.0f0
                    f = 0.0f0
                    if pos & (r2 < pf_rc2) & !(LJEXCL & excluded)
                        fp, _ = cluster_pair_eval(pf, data, step_data, slot_ctx[ai], slot_ctx[bi], r2, rinv, Val(false))
                        f += fp
                    end
                    if COUL || DISP
                        fc_d, _ = _custom_coul_disp_eval(r2, rinv, COUL ? coul.C * ipq[4] : 0.0f0, jpq[4],
                                      DISP ? s6[ai] : 0.0f0, DISP ? s6[bi] : 0.0f0, excluded, coul, disp,
                                      Val(COUL), Val(DISP), Val(LJEXCL), Val(false), Val(true))
                        f += fc_d
                    end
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
                cj = j4 >> Int32(1); wj = j4 & Int32(1)
                tj_s = (wj << Int32(2)) + tj_loc
                js = cj * Int32(8) + tj_s + Int32(1)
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
                excluded = ((m64 >> (ti * Int32(8) + tj_s)) & UInt64(1)) != UInt64(0)
                ok = ((cj != ci) | (tj_s > ti)) & (r2 < Inf32) & ((r2 > 0.0f0) | excluded)
                fxp = 0.0f0; fyp = 0.0f0; fzp = 0.0f0
                if ok & ((r2 < rc2_max) | excluded)
                    pos = r2 > 0.0f0; rinv = pos ? _rsqrt_ftz(r2) : 0.0f0
                    f = 0.0f0
                    if pos & (r2 < pf_rc2) & !(LJEXCL & excluded)
                        fp, _ = cluster_pair_eval(pf, data, step_data, slot_ctx[ai], slot_ctx[js], r2, rinv, Val(false))
                        f += fp
                    end
                    if COUL || DISP
                        fc_d, _ = _custom_coul_disp_eval(r2, rinv, COUL ? coul.C * ipq[4] : 0.0f0, jpq[4],
                                      DISP ? s6[ai] : 0.0f0, DISP ? s6[js] : 0.0f0, excluded, coul, disp,
                                      Val(COUL), Val(DISP), Val(LJEXCL), Val(false), Val(true))
                        f += fc_d
                    end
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

# ---------- C_4 Custom Fast-Clean & Slow-Flat Kernels ----------

function _cluster_pair_custom_c4_fast_clean!(fc_data, fc_scale::Float32, fc_stride::Int32,
                                             posq, s6, slot_ctx, sci, cjl, m8_fast, counts, box,
                                             pf::PF, data, step_data, pf_rc2::Float32,
                                             coul::CP, disp::DP, vtr,
                                             ::Val{COUL}, ::Val{DISP}, ::Val{ACC},
                                             ::Val{CTAB_CAP}, ::Val{VT}, ::Val{TRI}) where {PF,CP,DP,COUL,DISP,ACC,CTAB_CAP,VT,TRI}
    CTX = eltype(slot_ctx)
    SMEM_C = (CTAB_CAP > 0) && COUL && (coul isa _FastCoulTab)
    S = blockIdx().y - Int32(1); part = blockIdx().x - Int32(1)
    @inbounds begin
        (S >= counts[CL_NS] || _list_invalid_or_promote!(counts)) && return
        e0, eb = _sci_range(sci, S + Int32(1))
    end
    e_blk = e0 + Int32(1) + part
    e_blk > eb && return

    tid = threadIdx().x - Int32(1); wid = tid >> Int32(5); lane = tid & Int32(31)
    ti = lane & Int32(3); tj = (lane >> Int32(2)) & Int32(3); ihalf = lane >> Int32(4)
    e = e_blk + wid * gridDim().x; e_step = Int32(4) * gridDim().x

    s_xyq  = CuStaticSharedArray(UInt128, SUPER_C4)
    s_ctx  = CuStaticSharedArray(CTX, SUPER_C4)
    s_s6   = CuStaticSharedArray(Float32, DISP ? SUPER_C4 : 1)
    s_sh   = CuStaticSharedArray(UInt128, 27)
    s_ctab = CuStaticSharedArray(UInt128, SMEM_C ? CTAB_CAP : 1)
    s_rf   = CuStaticSharedArray(Float32, (SUPER_C4, 3, 4))

    Lx, Ly, Lz = _box_lengths_T(Float32, box)
    rc2_max = max(pf_rc2, COUL ? coul.rc2 : 0.0f0, DISP ? disp.rc2 : 0.0f0)
    cjl = CUDA.Const(cjl); m8_fast = CUDA.Const(m8_fast); slot_ctx = CUDA.Const(slot_ctx)
    DISP && (s6 = CUDA.Const(s6))

    @inbounds begin
        if tid < Int32(SUPER_C4)
            a_loc = tid + Int32(1); a = S * Int32(SUPER_C4) + a_loc
            pq = _ldg_v4f32(posq, a)
            _sts_v4f32!(s_xyq, a_loc, (pq[1], pq[2], pq[3], COUL ? coul.C * pq[4] : 0.0f0))
            s_ctx[a_loc] = slot_ctx[a]
            DISP && (s_s6[a_loc] = s6[a])
        elseif tid < Int32(SUPER_C4 + 27)
            k_sh = tid - Int32(SUPER_C4)
            _sts_v4f32!(s_sh, k_sh + Int32(1), _shift_vec_tri_or_ortho(k_sh, Lx, Ly, Lz, box, Val(TRI)))
        end
        if SMEM_C && tid < coul.nbins
            _sts_v4f32!(s_ctab, tid + Int32(1), _ldg_v4f32(coul.tab, tid + Int32(1)))
        end
    end
    sync_threads()

    Base.Cartesian.@nexprs 4 b -> (fxi_b = 0.0f0; fyi_b = 0.0f0; fzi_b = 0.0f0)
    r_chk = 0.0f0; vt_acc = 0.0
    @inbounds begin
        while e <= eb
            m8_e = UInt32(m8_fast[e])
            if m8_e != UInt32(0)
                ent = cjl[e]; cj = Int32(ent >> Int32(6)); sh_id = Int32((ent >> Int32(1)) & UInt32(31))
                js = cj * Int32(4) + tj + Int32(1)
                jpq = _ldg_v4f32(posq, js); sh = _lds_v4f32(s_sh, sh_id + Int32(1))
                xj = jpq[1] + sh[1]; yj = jpq[2] + sh[2]; zj = jpq[3] + sh[3]
                qj = COUL ? jpq[4] : 0.0f0
                ctx_j = slot_ctx[js]; s6j = DISP ? s6[js] : 0.0f0
                hm = _c4_half_mask(m8_e, ihalf)
                fxj = 0.0f0; fyj = 0.0f0; fzj = 0.0f0
                Base.Cartesian.@nexprs 4 b -> begin
                    if (hm & UInt32(1 << (b - 1))) != UInt32(0)
                        oct = _c4_half_oct(Int32(b - 1), ihalf)
                        ii = (oct << Int32(2)) + ti + Int32(1); ipq = _lds_v4f32(s_xyq, ii)
                        dx = ipq[1] - xj; dy = ipq[2] - yj; dz = ipq[3] - zj
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        if (r2 > 0.0f0) & (r2 < rc2_max)
                            rinv = _rsqrt_ftz(r2)
                            f = 0.0f0
                            if r2 < pf_rc2
                                fp, _ = cluster_pair_eval(pf, data, step_data, s_ctx[ii], ctx_j, r2, rinv, Val(false))
                                f += fp
                            end
                            if COUL || DISP
                                f += _custom_clean_coul_disp_f32(r2, rinv, ipq[4], qj,
                                         DISP ? s_s6[ii] : 0.0f0, s6j, coul, disp, s_ctab,
                                         Val(COUL), Val(DISP), Val(SMEM_C))
                            end
                            VT && (vt_acc += Float64(f * r2))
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
        if VT
            vs = _warp_sum_f64(vt_acc)
            lane == Int32(0) && vs != 0.0 && (Definitions.@red vtr[1] += vs)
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
            fx_t != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(0), fc_stride), fx_t, fc_scale, r_chk))
            fy_t != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(1), fc_stride), fy_t, fc_scale, r_chk))
            fz_t != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, _fc_linidx(fc_data, ai, Int32(2), fc_stride), fz_t, fc_scale, r_chk))
        end
        _latch_fixed_rchk!(counts, r_chk, fc_scale, Val(ACC))
    end
    return
end

function _cluster_pair_custom_c4_slow_flat!(fc_data, fc_scale::Float32, fc_stride::Int32,
                                            posq, s6, slot_ctx, slow_tiles, counts, box,
                                            pf::PF, data, step_data, pf_rc2::Float32,
                                            coul::CP, disp::DP, vtr,
                                            ::Val{COUL}, ::Val{DISP}, ::Val{LJEXCL},
                                            ::Val{ACC}, ::Val{VT}, ::Val{TRI}) where {PF,CP,DP,COUL,DISP,LJEXCL,ACC,VT,TRI}
    @inbounds _list_invalid_or_promote!(counts) && return
    nslow = @inbounds counts[CL_NSLOW]
    tid = threadIdx().x - Int32(1); lane = tid & Int32(31); sub = lane >> Int32(4)
    ti = lane & Int32(3); tj = (lane >> Int32(2)) & Int32(3)
    t_warp = (((blockIdx().x - Int32(1)) * blockDim().x + tid) >> Int32(5)) << Int32(1)
    t_warp >= nslow && return
    stride_w = ((gridDim().x * blockDim().x) >> Int32(5)) << Int32(1)
    Lx, Ly, Lz = _box_lengths_T(Float32, box)
    rc2_max = max(pf_rc2, COUL ? coul.rc2 : 0.0f0, DISP ? disp.rc2 : 0.0f0)
    r_chk = 0.0f0; wt_acc = 0.0
    slot_ctx = CUDA.Const(slot_ctx); DISP && (s6 = CUDA.Const(s6))

    @inbounds while t_warp < nslow
        t = t_warp + sub; live_t = t < nslow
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
            if ok & ((r2 < rc2_max) | excluded)
                pos = r2 > 0.0f0; rinv = pos ? _rsqrt_ftz(r2) : 0.0f0
                f = 0.0f0
                if pos & (r2 < pf_rc2) & !(LJEXCL & excluded)
                    fp, _ = cluster_pair_eval(pf, data, step_data, slot_ctx[ai], slot_ctx[js], r2, rinv, Val(false))
                    f += fp
                end
                if COUL || DISP
                    fc_d, _ = _custom_coul_disp_eval(r2, rinv, COUL ? coul.C * ipq[4] : 0.0f0, jpq[4],
                                  DISP ? s6[ai] : 0.0f0, DISP ? s6[js] : 0.0f0, excluded, coul, disp,
                                  Val(COUL), Val(DISP), Val(LJEXCL), Val(false), Val(true))
                    f += fc_d
                end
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

# ---------- Concurrent Split Launchers for Custom Pair Functors ----------

@inline function _custom_ctab_cap(c_arg, coulomb::Bool)
    (coulomb && c_arg isa _FastCoulTab) || return 0
    return Int(c_arg.nbins) <= 32 ? 32 : (Int(c_arg.nbins) <= 64 ? 64 : 0)
end

function _launch_custom_split!(eng::ClusterPairEngine{Float32}, sci_arg, cjw, trace::Bool, step_data)
    L = eng.list; NS = L.NSmax
    eng.pf_slot_ctx === nothing && _pack_custom_slot_ctx!(eng, _seg_typ_arg(eng))
    c_arg = eng.coulomb ? _select_f32_coul(eng.coul, eng.coul_tab, eng.dispersion, true) : eng.coul
    d_arg = eng.dispersion ? _select_f32_disp(eng.disp, eng.disp_tab, true) : eng.disp
    ctab_cap = _custom_ctab_cap(c_arg, eng.coulomb)
    fc_data = _slot_fc_data(eng); fc_scale = _slot_force_scale(eng); fc_stride = Int32(size(fc_data, 1))
    vacc = _slot_accum_val(eng); vtr = trace ? eng.vtrace : nothing; vvt = Val(trace)
    vc = Val(eng.coulomb); vd = Val(eng.dispersion); vljx = Val(eng.lj_excluded); vtri = Val(L.triclinic)
    ks = Int(_split_factor_64(NS, 64))
    bl_slow = max(4 * max(_device_caps()[1], 1), 64)
    ss = eng.slow_stream; ev0 = eng.slow_ev_start; ev1 = eng.slow_ev_done
    if ss !== nothing && ev0 !== nothing && ev1 !== nothing
        main_s = CUDA.stream()
        CUDA.record(ev0, main_s); CUDA.wait(ev0, ss)
        @cuda threads=SUPER blocks=(ks, NS) _cluster_pair_custom_fast_clean!(
            fc_data, fc_scale, fc_stride, L.posq, L.s6, eng.pf_slot_ctx, sci_arg, cjw, L.m8w_fast, L.counts, L.geom,
            eng.pf, eng.pf_data, step_data, eng.pf_rc2, c_arg, d_arg, vtr, vc, vd, vacc, Val(ctab_cap), vvt, vtri)
        GC.@preserve fc_data L eng step_data c_arg d_arg vtr begin
            @cuda threads=128 blocks=bl_slow stream=ss _cluster_pair_custom_slow_flat!(
                CUDA.cudaconvert(fc_data), fc_scale, fc_stride, CUDA.cudaconvert(L.posq), CUDA.cudaconvert(L.s6),
                CUDA.cudaconvert(eng.pf_slot_ctx), CUDA.cudaconvert(L.slow_tiles), CUDA.cudaconvert(L.counts),
                CUDA.cudaconvert(L.geom), CUDA.cudaconvert(eng.pf), CUDA.cudaconvert(eng.pf_data),
                CUDA.cudaconvert(step_data), eng.pf_rc2, CUDA.cudaconvert(c_arg), CUDA.cudaconvert(d_arg),
                CUDA.cudaconvert(vtr), vc, vd, vljx, vacc, vvt, vtri)
        end
        CUDA.record(ev1, ss); CUDA.wait(ev1, main_s)
    else
        @cuda threads=SUPER blocks=(ks, NS) _cluster_pair_custom_fast_clean!(
            fc_data, fc_scale, fc_stride, L.posq, L.s6, eng.pf_slot_ctx, sci_arg, cjw, L.m8w_fast, L.counts, L.geom,
            eng.pf, eng.pf_data, step_data, eng.pf_rc2, c_arg, d_arg, vtr, vc, vd, vacc, Val(ctab_cap), vvt, vtri)
        @cuda threads=128 blocks=bl_slow _cluster_pair_custom_slow_flat!(
            fc_data, fc_scale, fc_stride, L.posq, L.s6, eng.pf_slot_ctx, L.slow_tiles, L.counts, L.geom,
            eng.pf, eng.pf_data, step_data, eng.pf_rc2, c_arg, d_arg, vtr, vc, vd, vljx, vacc, vvt, vtri)
    end
    return nothing
end

function _launch_custom_c4_split!(eng::ClusterPairEngine{Float32}, sci_arg, cjw, trace::Bool, step_data)
    L = eng.list; NS = L.NSmax
    c_arg = eng.coulomb ? _select_f32_coul(eng.coul, eng.coul_tab, eng.dispersion, true) : eng.coul
    d_arg = eng.dispersion ? _select_f32_disp(eng.disp, eng.disp_tab, true) : eng.disp
    ctab_cap = _custom_ctab_cap(c_arg, eng.coulomb)
    fc_data = _slot_fc_data(eng); fc_scale = _slot_force_scale(eng); fc_stride = Int32(size(fc_data, 1))
    vacc = _slot_accum_val(eng); vtr = trace ? eng.vtrace : nothing; vvt = Val(trace)
    vc = Val(eng.coulomb); vd = Val(eng.dispersion); vljx = Val(eng.lj_excluded); vtri = Val(L.triclinic)
    ks = _c4_split_ks(NS)
    bl_slow = max(4 * max(_device_caps()[1], 1), 64)
    ss = eng.slow_stream; ev0 = eng.slow_ev_start; ev1 = eng.slow_ev_done
    if ss !== nothing && ev0 !== nothing && ev1 !== nothing
        main_s = CUDA.stream()
        CUDA.record(ev0, main_s); CUDA.wait(ev0, ss)
        @cuda threads=128 blocks=(ks, NS) _cluster_pair_custom_c4_fast_clean!(
            fc_data, fc_scale, fc_stride, L.posq, L.s6, eng.pf_slot_ctx, sci_arg, cjw, L.m8w_fast, L.counts, L.geom,
            eng.pf, eng.pf_data, step_data, eng.pf_rc2, c_arg, d_arg, vtr, vc, vd, vacc, Val(ctab_cap), vvt, vtri)
        GC.@preserve fc_data L eng step_data c_arg d_arg vtr begin
            @cuda threads=128 blocks=bl_slow stream=ss _cluster_pair_custom_c4_slow_flat!(
                CUDA.cudaconvert(fc_data), fc_scale, fc_stride, CUDA.cudaconvert(L.posq), CUDA.cudaconvert(L.s6),
                CUDA.cudaconvert(eng.pf_slot_ctx), CUDA.cudaconvert(L.slow_tiles), CUDA.cudaconvert(L.counts),
                CUDA.cudaconvert(L.geom), CUDA.cudaconvert(eng.pf), CUDA.cudaconvert(eng.pf_data),
                CUDA.cudaconvert(step_data), eng.pf_rc2, CUDA.cudaconvert(c_arg), CUDA.cudaconvert(d_arg),
                CUDA.cudaconvert(vtr), vc, vd, vljx, vacc, vvt, vtri)
        end
        CUDA.record(ev1, ss); CUDA.wait(ev1, main_s)
    else
        @cuda threads=128 blocks=(ks, NS) _cluster_pair_custom_c4_fast_clean!(
            fc_data, fc_scale, fc_stride, L.posq, L.s6, eng.pf_slot_ctx, sci_arg, cjw, L.m8w_fast, L.counts, L.geom,
            eng.pf, eng.pf_data, step_data, eng.pf_rc2, c_arg, d_arg, vtr, vc, vd, vacc, Val(ctab_cap), vvt, vtri)
        @cuda threads=128 blocks=bl_slow _cluster_pair_custom_c4_slow_flat!(
            fc_data, fc_scale, fc_stride, L.posq, L.s6, eng.pf_slot_ctx, L.slow_tiles, L.counts, L.geom,
            eng.pf, eng.pf_data, step_data, eng.pf_rc2, c_arg, d_arg, vtr, vc, vd, vljx, vacc, vvt, vtri)
    end
    return nothing
end
