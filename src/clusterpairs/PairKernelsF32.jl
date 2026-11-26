# =========================
#   Lean 0-Spill F32 Direct-Space Pair Kernels (`f32shift_v3!` & `f32shift_fast!`)
# =========================
# Uses packed `posq::CuVector{NTuple{4,Float32}}` (centered `[-L/2, L/2)` coordinates with
# NaN padding) and the 5-bit periodic image shift `sh ∈ 0..26` encoded in `cjw` (with sentinel
# `sh == 27` for periodic wrap on sparse/vapor clusters). `ssh[28]` holds `(0,0,0,0)` for
# branchless shift lookup and `ssh[29]` holds `(Lx, Ly, Lz, 0)` so zero box registers stay live.
# 128-thread (`4`-warp) CTAs stride `e += 2` across two `J_4` warp pairs sharing `S`,
# separate exact per-tile `fast_mask` vs `slow_mask` inline (cutting slow tiles 4.5-5.1x),
# snap 1-ULP diagonal `dc6` rounding noise in LJPME, and combine `i`-forces via `s_fx/y/z[64,4]`
# with one `sync_threads()` and `!= 0.0f0` coalesced SoA `fc` atomics (`r=72, local_bytes == 0`).

# Wave 3 tiered direct-space pair kernel (`T128_v3`):
# - LPT grid ordering `blocks=(ks, NS)` (`S = blockIdx().y - 1`, `part = blockIdx().x - 1`) so
#   heavy low-`S` half-list blocks launch first and light tail blocks fill the final wave
# - 16-byte aligned `LDG.128` (`_ldg_v4f32`) for `posq` + `LDS.128`/`STS.128` for `sxq`/`ssh`
# - Direct 8-byte `LDG.64` (`_ldg_v2f32`) reads from L1/RO-cached pre-folded `ljp2` on `SLJP2`
#   (eliminates per-CTA `sljp2` SMEM & prologue table copy, cutting SMEM to 3.1 KB in `v3!` and
#   4.8 KB in `fast!`, `0 B` spill)
# - Compact 8-byte `LDG.64` `lb_ljp_act` -> `slb` -> SMEM-populated `sli` on `LJ_LB_SHARED` (no `stb`)
# - Register-packed `i_lj_bits::UInt32` on `LJ_UNIFORM` (eliminates `stb` SMEM loads)
# - Alternating `wj = wj ⊻ 1` every `e += 2` step (balances LJ vs zero-LJ work across all 4 warps)
function _cluster_pair_kernel_f32shift_v3!(fc, E_scalar, posq, ts, s6, s12, sci, cjl, m8, xid, masks, counts,
                                           box::Union{NTuple{3,Float32},AbstractVector{Float32}},
                                           ljp, ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, lrc2u::Float32, irc6::Float32,
                                           coul::CP, disp::DPL, ljsw::LJSW, nsplit_shift::Int32, rp2::Float32,
                                           vlj::Val{LJK}, vljx::Val{LJEXCL}, vc::Val{COUL}, vsh::Val{SHIFT},
                                           vtr, ::Val{VT}, vd::Val{DISP}, vsame::Val{SAME_RC},
                                           ::Val{EM}, ::Val{SLJP_CAP}) where {CP,DPL,LJSW,LJK,LJEXCL,COUL,SHIFT,VT,DISP,SAME_RC,EM,SLJP_CAP}
    E_SC = (EM === :scalar)
    SWM = _lj_switch_mode(ljsw)
    PREFOLD_C = COUL
    PREFOLD_LJ6 = !E_SC && !DISP && (SWM != 2) && (LJK == LJ_UNIFORM || LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED)
    PREFOLD_LJ12 = !E_SC && (SWM != 2) && (LJK == LJ_UNIFORM || LJK == LJ_SEPARABLE || LJK == LJ_TABLE_SHARED)
    SLJP2 = !E_SC && SAME_RC && COUL && (SWM != 2) && (LJK == LJ_TABLE_SHARED)
    NEED_SS6_TAB = DISP && (LJK == LJ_TABLE_SHARED)
    NEED_SS6_GLB = DISP && (LJK == LJ_TABLE_GLOBAL || LJK == LJ_LB_SHARED)
    NEED_SAB = (LJK == LJ_SEPARABLE || LJK == LJ_MIXED)
    NEED_TYJ = (LJK != LJ_NONE && LJK != LJ_MIXED)
    NEED_STB = (LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL || LJK == LJ_SEPARABLE)
    LB_HOIST = (LJK == LJ_LB_SHARED) && !(DISP && (E_SC || VT))

    S = blockIdx().y - Int32(1)
    part = blockIdx().x - Int32(1)
    @inbounds begin
        (S >= counts[CL_NS] || _list_invalid(counts)) && return
        e0 = sci[S + Int32(1)]
        ne = sci[S + Int32(2)] - e0
    end
    ea = e0 + ((ne * part) >> nsplit_shift)
    eb = e0 + ((ne * (part + Int32(1))) >> nsplit_shift)
    ea >= eb && return

    tid = threadIdx().x - Int32(1)
    wid = tid >> Int32(5); lane = tid & Int32(31)
    ti = lane & Int32(7); tj_loc = lane >> Int32(3)
    wp = wid >> Int32(1); wj = wid & Int32(1)

    OFF_SXQ   = 0
    OFF_SSH   = 16 * SUPER
    OFF_SLJP4 = OFF_SSH + 16 * 29
    OFF_SLB   = OFF_SLJP4 + ((LJK == LJ_TABLE_SHARED && !SLJP2) ? 16 * SLJP_CAP : 0)
    OFF_SLI   = OFF_SLB + (LJK == LJ_LB_SHARED ? 8 * MAX_LB_TYPES : 0)
    OFF_SAB   = OFF_SLI + (LJK == LJ_LB_SHARED ? 8 * SUPER : 0)
    OFF_STB   = OFF_SAB + (NEED_SAB ? 8 * SUPER : 0)
    OFF_SS6   = OFF_STB + (NEED_STB ? 4 * SUPER : 0)
    OFF_SS6T  = OFF_SS6 + ((NEED_SS6_TAB || NEED_SS6_GLB) ? 4 * SUPER : 0)
    OFF_SE    = OFF_SS6T + (NEED_SS6_TAB ? 4 * 32 : 0)
    OFF_SEB   = OFF_SE + (E_SC ? 8 * 4 : 0)
    PAIR_BYTES = OFF_SEB + ((E_SC && DISP) ? 4 : 0)
    TOTAL_U128 = cld(max(PAIR_BYTES, 3 * 4 * SUPER * 4), 16)

    smem  = CuStaticSharedArray(UInt128, TOTAL_U128)
    sxq   = _smem_vec(smem, UInt128, OFF_SXQ, SUPER)
    ssh   = _smem_vec(smem, UInt128, OFF_SSH, 29)
    sljp4 = _smem_vec(smem, NTuple{4,Float32}, (LJK == LJ_TABLE_SHARED && !SLJP2) ? OFF_SLJP4 : 0,
                      (LJK == LJ_TABLE_SHARED && !SLJP2) ? SLJP_CAP : 1)
    slb   = _smem_vec(smem, UInt64, LJK == LJ_LB_SHARED ? OFF_SLB : 0, LJK == LJ_LB_SHARED ? MAX_LB_TYPES : 1)
    sli   = _smem_vec(smem, UInt64, LJK == LJ_LB_SHARED ? OFF_SLI : 0, LJK == LJ_LB_SHARED ? SUPER : 1)
    sab   = _smem_vec(smem, NTuple{2,Float32}, NEED_SAB ? OFF_SAB : 0, NEED_SAB ? SUPER : 1)
    stb   = _smem_vec(smem, Int32, NEED_STB ? OFF_STB : 0, NEED_STB ? SUPER : 1)
    ss6   = _smem_vec(smem, Float32, (NEED_SS6_TAB || NEED_SS6_GLB) ? OFF_SS6 : 0,
                      (NEED_SS6_TAB || NEED_SS6_GLB) ? SUPER : 1)
    ss6t  = _smem_vec(smem, Float32, NEED_SS6_TAB ? OFF_SS6T : 0, NEED_SS6_TAB ? 32 : 1)
    s_e   = _smem_vec(smem, Float64, E_SC ? OFF_SE : 0, E_SC ? 4 : 1)
    s_eb  = _smem_vec(smem, Int32, (E_SC && DISP) ? OFF_SEB : 0, 1)

    # Note: `posq`, `ljp2`, and `lb_ljp_act` (`LJK == LJ_LB_SHARED`) are loaded via
    # `_ldg_v4f32`/`_ldg_v2f32` (!invariant.load) and must not be wrapped in `CUDA.Const`.
    ts = CUDA.Const(ts); s6 = CUDA.Const(s6); s12 = CUDA.Const(s12)
    ljp = (LJK == LJ_LB_SHARED) ? ljp : CUDA.Const(ljp)
    s6t = CUDA.Const(s6t); cjl = CUDA.Const(cjl); m8 = CUDA.Const(m8)
    masks = CUDA.Const(masks); xid = CUDA.Const(xid)

    i_lj_bits = UInt32(0)
    ty_a_lb = Int32(0)
    @inbounds begin
        if tid < Int32(SUPER)
            a_loc = tid + Int32(1)
            a = S * Int32(SUPER) + a_loc
            pq = _ldg_v4f32(posq, a)
            _sts_v4f32!(sxq, a_loc, (pq[1], pq[2], pq[3], PREFOLD_C ? coul.C * pq[4] : pq[4]))
            if NEED_STB
                ty_a = ts[a]
                if LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL
                    stb[a_loc] = ty_a != Int32(0) ? (ty_a - Int32(1)) * ntypes : Int32(-1)
                else
                    stb[a_loc] = ty_a != Int32(0) ? Int32(0) : Int32(-1)
                end
            elseif LJK == LJ_LB_SHARED
                ty_a_lb = ts[a]
            end
            if LJK == LJ_SEPARABLE
                sab[a_loc] = (PREFOLD_LJ6 ? 6.0f0 * s6[a] : s6[a], PREFOLD_LJ12 ? 12.0f0 * s12[a] : s12[a])
            elseif LJK == LJ_MIXED
                sab[a_loc] = (s6[a], s12[a])
            end
            (NEED_SS6_TAB || NEED_SS6_GLB) && (ss6[a_loc] = s6[a])
        elseif tid < Int32(SUPER + 29)
            k_sh = tid - Int32(SUPER)
            Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
            sv = k_sh < Int32(27) ? _shift_vec(k_sh, Lx, Ly, Lz) :
                 (k_sh == Int32(27) ? (0.0f0, 0.0f0, 0.0f0, 0.0f0) : (Lx, Ly, Lz, 0.0f0))
            _sts_v4f32!(ssh, k_sh + Int32(1), sv)
        end
        if LJK == LJ_UNIFORM
            base_a = S * Int32(SUPER) + ti + Int32(1)
            Base.Cartesian.@nexprs 8 c -> begin
                if ts[base_a + Int32((c - 1) * 8)] != Int32(0)
                    i_lj_bits |= (UInt32(1) << Int32(c - 1))
                end
            end
        end
        mix4e, _, mixf2, mixsh = LJK == LJ_MIXED ? ljp[1] : (0.0f0, 0.0f0, 0.0f0, 0.0f0)
        if LJK == LJ_TABLE_SHARED
            if !SLJP2
                k = tid + Int32(1)
                nn = ntypes * ntypes
                while k <= nn
                    if PREFOLD_LJ6 || PREFOLD_LJ12
                        c6e, c12e, rc2e, eshe = ljp[k]
                        sljp4[k] = (PREFOLD_LJ6 ? 6.0f0 * c6e : c6e, PREFOLD_LJ12 ? 12.0f0 * c12e : c12e, rc2e, eshe)
                    else
                        sljp4[k] = ljp[k]
                    end
                    k += Int32(2 * SUPER)
                end
            end
            if NEED_SS6_TAB && tid < ntypes
                ss6t[tid + Int32(1)] = s6t[tid + Int32(1)]
            end
        elseif LJK == LJ_LB_SHARED
            k = tid + Int32(1)
            while k <= ntypes
                _sts_v2f32!(slb, k, _ldg_v2f32(ljp, k))
                k += Int32(2 * SUPER)
            end
        end
        if E_SC && tid < Int32(4)
            s_e[tid + Int32(1)] = 0.0
        end
        if E_SC && DISP && tid == Int32(0)
            s_eb[1] = eb
        end
    end
    sync_threads()
    if LJK == LJ_LB_SHARED
        @inbounds if tid < Int32(SUPER)
            v_i = ty_a_lb != Int32(0) ? _lds_v2f32(slb, ty_a_lb) : (0.0f0, 0.0f0)
            _sts_v2f32!(sli, tid + Int32(1), v_i)
        end
        sync_threads()
    end

    c6_u = PREFOLD_LJ6 ? 6.0f0 * lj_u[1] : lj_u[1]
    c12_u = PREFOLD_LJ12 ? 12.0f0 * lj_u[2] : lj_u[2]
    c6m_u = lj_u[1]
    rp2_fast = (SAME_RC && COUL) ? coul.rc2 : rp2
    Base.Cartesian.@nexprs 8 c -> (fxi_c = 0.0f0; fyi_c = 0.0f0; fzi_c = 0.0f0)
    wt_acc = 0.0

    @inbounds begin
        e = ea + Int32(1) + wp
        while e <= ((E_SC && DISP) ? s_eb[1] : eb)
            imask = UInt32(m8[Int32(2) * e - Int32(1) + wj])
            if imask != UInt32(0)
                ent = cjl[e]
                cj = Int32(ent >> Int32(6))
                sh_id = Int32((ent >> Int32(1)) & UInt32(31))
                js = cj * Int32(CLUSTER) + ((wj << Int32(2)) + tj_loc) + Int32(1)
                jpq = _ldg_v4f32(posq, js)
                tyj = NEED_TYJ ? ts[js] : Int32(0)
                sm = _compute_slow_mask_f32(imask, ent, cj, sh_id, S, wj, lane, e, xid, masks)
                fmask = imask & (~sm)

                sh = _lds_v4f32(ssh, sh_id + Int32(1))
                xj = jpq[1] + sh[1]; yj = jpq[2] + sh[2]; zj = jpq[3] + sh[3]; qj = jpq[4]
                a6j = ((NEED_SAB || (NEED_SS6_GLB && !(LJK == LJ_LB_SHARED && !LB_HOIST))) && (!NEED_TYJ || tyj != Int32(0))) ? s6[js] : 0.0f0
                a12j = (LJK == LJ_SEPARABLE && tyj != Int32(0)) ? s12[js] : 0.0f0
                hsj, e4j = (LB_HOIST && tyj != Int32(0)) ? _lds_v2f32(slb, tyj) : (0.0f0, 0.0f0)
                fjx = 0.0f0; fjy = 0.0f0; fjz = 0.0f0
                e_tile = 0.0f0
                wt_tile = 0.0f0

                if fmask != UInt32(0)
                    Base.Cartesian.@nexprs 8 c -> begin
                        if ((fmask >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                            ii = Int32((c - 1) * 8) + ti + Int32(1)
                            xi, yi, zi, qi = _lds_v4f32(sxq, ii)
                            dx = xi - xj; dy = yi - yj; dz = zi - zj
                            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                            if (r2 > 0.0f0) & (r2 < rp2_fast)
                                rinv = _rsqrt_ftz(r2)
                                ir2 = rinv * rinv
                                f = 0.0f0; en = 0.0f0; x_c = 0.0f0
                                if COUL && (SAME_RC || r2 < coul.rc2)
                                    x_c = muladd(r2, coul.sx, -1.0f0)
                                    pf = poly_eval(coul, coul.pf, x_c, Val(!E_SC))
                                    cq = PREFOLD_C ? (qi * qj) : (coul.C * (qi * qj))
                                    f = cq * muladd(rinv, ir2, -pf)
                                    if E_SC
                                        pe = poly_eval(coul, coul.pe, x_c, Val(false))
                                        en = cq * (rinv + pe - coul.eshift)
                                    end
                                end
                                if LJK != LJ_NONE
                                    if LJK == LJ_UNIFORM
                                        if (tyj != Int32(0)) & (((i_lj_bits >> Int32(c - 1)) & UInt32(1)) != UInt32(0))
                                            if !E_SC && SWM == 0 && ((SAME_RC && COUL) || !COUL)
                                                if (SAME_RC && COUL) || (r2 < lj_u[3])
                                                    ir6 = ir2 * ir2 * ir2
                                                    if DISP
                                                        ir8 = ir6 * ir2
                                                        x6 = (SAME_RC && COUL) ? x_c : muladd(r2, disp.sx, -1.0f0)
                                                        pf6 = poly_eval(disp, disp.pf, x6, Val(true))
                                                        f = muladd(c12_u * ir6, ir8, muladd(-c6m_u, muladd(6.0f0, ir8, -pf6), f))
                                                    else
                                                        f = muladd(muladd(c12_u, ir6, -c6_u), ir6 * ir2, f)
                                                    end
                                                end
                                            else
                                                flj, elj = pair_force_lj_plain(r2, rinv, ir2, x_c, c6_u, c12_u, lj_u[3], lj_u[4],
                                                                               vlj, vc, disp, vd, c6m_u, ljsw,
                                                                               Val(PREFOLD_LJ6), Val(PREFOLD_LJ12),
                                                                               vsame, Val(E_SC))
                                                f += flj
                                                E_SC && (en += elj)
                                            end
                                        end
                                    elseif LJK == LJ_LB_SHARED
                                        if tyj != Int32(0)
                                            hsi, e4i = _lds_v2f32(sli, ii)
                                            if e4i != 0.0f0
                                                hsj_u, e4j_u = LB_HOIST ? (hsj, e4j) : _lds_v2f32(slb, tyj)
                                                if !E_SC && !DISP && SWM == 0 && ((SAME_RC && COUL) || (r2 < lrc2u))
                                                    sij = hsi + hsj_u
                                                    sr2 = (sij * sij) * ir2
                                                    sr6 = sr2 * sr2 * sr2
                                                    f = muladd((e4i * e4j_u) * sr6 * muladd(12.0f0, sr6, -6.0f0), ir2, f)
                                                else
                                                    sij = hsi + hsj_u; s2 = sij * sij; s6v = s2 * s2 * s2
                                                    c6 = (e4i * e4j_u) * s6v; c12 = c6 * s6v
                                                    c6m = DISP ? (ss6[ii] * (LB_HOIST ? a6j : s6[js])) : c6
                                                    esh = E_SC ? (DISP ? c12 * irc6 * irc6 : (SHIFT ? (c12 * irc6 - c6) * irc6 : 0.0f0)) : 0.0f0
                                                    flj, elj = pair_force_lj_plain(r2, rinv, ir2, x_c, c6, c12, lrc2u, esh,
                                                                                   vlj, vc, disp, vd, c6m, ljsw,
                                                                                   Val(PREFOLD_LJ6), Val(PREFOLD_LJ12),
                                                                                   vsame, Val(E_SC))
                                                    f += flj
                                                    E_SC && (en += elj)
                                                end
                                            end
                                        end
                                    else
                                        ti_off = NEED_STB ? stb[ii] : Int32(0)
                                        if (LJK == LJ_MIXED) || ((ti_off >= Int32(0)) & (tyj != Int32(0)))
                                            if !E_SC && SLJP2 && SWM == 0
                                                c6, c12 = _ldg_v2f32(ljp2, ti_off + tyj)
                                                ir6 = ir2 * ir2 * ir2
                                                if DISP
                                                    c6m = ss6[ii] * ss6t[tyj]
                                                    ir8 = ir6 * ir2
                                                    pf6 = poly_eval(disp, disp.pf, x_c, Val(true))
                                                    f = muladd(c12 * ir6, ir8, muladd(-c6m, muladd(6.0f0, ir8, -pf6), f))
                                                    dc6 = c6 - c6m
                                                    if abs(dc6) > 5.0f-7 * c6m
                                                        t = clamp((r2 * rinv - disp.rsw) * disp.inv_dw, 0.0f0, 1.0f0)
                                                        t2 = t * t; om = 1.0f0 - t
                                                        sw = 1.0f0 + (t2 * t) * muladd(t, muladd(-6.0f0, t, 15.0f0), -10.0f0)
                                                        dsw = -30.0f0 * t2 * om * om * disp.inv_dw
                                                        f += sw * (-6.0f0 * dc6 * ir8) - (dsw * rinv) * (-dc6 * ir6)
                                                    end
                                                else
                                                    f = muladd(muladd(c12, ir6, -c6), ir6 * ir2, f)
                                                end
                                            else
                                                c6 = 0.0f0; c12 = 0.0f0; lrc2 = lrc2u; esh = 0.0f0; c6m = 0.0f0
                                                if LJK == LJ_TABLE_SHARED
                                                    if SLJP2
                                                        c6, c12 = _ldg_v2f32(ljp2, ti_off + tyj)
                                                    else
                                                        c6, c12, lrc2, esh = sljp4[ti_off + tyj]
                                                    end
                                                    c6m = DISP ? (ss6[ii] * ss6t[tyj]) : c6
                                                elseif LJK == LJ_TABLE_GLOBAL
                                                    c6, c12, lrc2, esh = ljp[ti_off + tyj]
                                                    c6m = DISP ? (ss6[ii] * a6j) : c6
                                                elseif LJK == LJ_SEPARABLE
                                                    a6i, a12i = sab[ii]
                                                    c6 = a6i * a6j; c12 = a12i * a12j; c6m = c6
                                                    esh = E_SC ? (DISP ? c12 * irc6 * irc6 : (SHIFT ? (c12 * irc6 - c6) * irc6 : 0.0f0)) : 0.0f0
                                                else
                                                    sij = 0.5f0 * (sab[ii][1] + a6j); s2 = sij * sij; s6v = s2 * s2 * s2
                                                    c6 = mix4e * s6v; c12 = c6 * s6v; lrc2 = mixf2 * s2; esh = mixsh; c6m = c6
                                                end
                                                flj, elj = pair_force_lj_plain(r2, rinv, ir2, x_c, c6, c12, lrc2, esh,
                                                                               vlj, vc, disp, vd, c6m, ljsw,
                                                                               Val(PREFOLD_LJ6), Val(PREFOLD_LJ12),
                                                                               vsame, Val(E_SC))
                                                f += flj
                                                E_SC && (en += elj)
                                            end
                                        end
                                    end
                                end
                                E_SC && (e_tile += en)
                                VT && (wt_tile = muladd(f, r2, wt_tile))
                                fxp = f * dx; fyp = f * dy; fzp = f * dz
                                fxi_c += fxp; fyi_c += fyp; fzi_c += fzp
                                fjx -= fxp; fjy -= fyp; fjz -= fzp
                            end
                        end
                    end
                end

                if sm != UInt32(0)
                    ent2 = cjl[e]
                    cj2 = Int32(ent2 >> Int32(6))
                    sh2 = Int32((ent2 >> Int32(1)) & UInt32(31))
                    hasx2 = (ent2 & UInt32(1)) != UInt32(0)
                    xb = hasx2 ? (xid[e] - Int32(1)) * Int32(8) : Int32(0)
                    S8 = S * Int32(8)
                    tj_s = (wj << Int32(2)) + tj_loc
                    while sm != UInt32(0)
                        c0 = unsafe_trunc(Int32, trailing_zeros(sm))
                        sm &= sm - UInt32(1)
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
                            rinv = r2 > 0.0f0 ? _rsqrt_ftz(r2) : 0.0f0
                            ti_off = LJK == LJ_UNIFORM ? ((((i_lj_bits >> c0) & UInt32(1)) != UInt32(0)) ? Int32(0) : Int32(-1)) :
                                     (LJK == LJ_LB_SHARED ? Int32(0) : ((NEED_STB && tyj != Int32(0)) ? stb[ii] : Int32(-1)))
                            hsj_s, e4j_s = (LJK == LJ_LB_SHARED && !LB_HOIST && tyj != Int32(0)) ? _lds_v2f32(slb, tyj) : (hsj, e4j)
                            a6j_s = (LJK == LJ_LB_SHARED && !LB_HOIST && DISP) ? s6[js] : a6j
                            f, en = _f32_eval_slow(r2, rinv, qi, qj, excluded, ii, ti_off, tyj,
                                                   c6_u, c12_u, lj_u, a6j_s, a12j, hsj_s, e4j_s,
                                                   mix4e, mixf2, mixsh, lrc2u, irc6,
                                                   ljp2, sljp4, ljp, sli, sab, ss6, ss6t,
                                                   coul, disp, ljsw, vlj, vljx, vc, vd, vsh,
                                                   Val(SLJP2), Val(PREFOLD_C), Val(PREFOLD_LJ6),
                                                   Val(PREFOLD_LJ12), vsame, Val(E_SC))
                            E_SC && (e_tile += en)
                            VT && (wt_tile = muladd(f, r2, wt_tile))
                            fxp = f * dx; fyp = f * dy; fzp = f * dz
                            Base.Cartesian.@nif 8 d -> (c0 == Int32(d - 1)) d -> (fxi_d += fxp; fyi_d += fyp; fzi_d += fzp)
                            fjx -= fxp; fjy -= fyp; fjz -= fzp
                        end
                    end
                end

                if E_SC
                    e64_t = _warp_sum_f64(Float64(e_tile))
                    lane == Int32(0) && (s_e[wid + Int32(1)] += e64_t)
                end
                VT && (wt_acc += Float64(wt_tile))
                r = _reduce3(fjx, fjy, fjz, ti)
                if (ti < Int32(3)) & (r != 0.0f0)
                    Definitions.@red fc[js, ti + Int32(1)] += _acc_force(fc, r)
                end
            end
            e += Int32(2)
            wj = wj ⊻ Int32(1)
        end

        if E_SC && lane == Int32(0)
            e64 = s_e[wid + Int32(1)]
            e64 != 0.0 && (Definitions.@red E_scalar[1] += e64)
        end
        if VT
            w64 = _warp_sum_f64(wt_acc)
            lane == Int32(0) && w64 != 0.0 && (Definitions.@red vtr[1] += w64)
        end

        Base.Cartesian.@nexprs 8 c -> begin
            fxi_c = _reduce_i(fxi_c); fyi_c = _reduce_i(fyi_c); fzi_c = _reduce_i(fzi_c)
        end
        # Alias epilogue force reduction over the dead pair-loop SMEM slab (sync ensures all
        # warps finished reading pair-loop tables before reusing SMEM).
        sync_threads()
        s_fx = _smem_mat(smem, Float32, 0, SUPER, 4)
        s_fy = _smem_mat(smem, Float32, 4 * SUPER * 4, SUPER, 4)
        s_fz = _smem_mat(smem, Float32, 8 * SUPER * 4, SUPER, 4)
        if lane < Int32(8)
            Base.Cartesian.@nexprs 8 c -> begin
                ii = Int32((c - 1) * 8) + lane + Int32(1)
                s_fx[ii, wid + Int32(1)] = fxi_c
                s_fy[ii, wid + Int32(1)] = fyi_c
                s_fz[ii, wid + Int32(1)] = fzi_c
            end
        end
        sync_threads()
        tid_e = threadIdx().x - Int32(1)
        if tid_e < Int32(SUPER)
            ai = S * Int32(SUPER) + tid_e + Int32(1)
            fx_t = (s_fx[tid_e + Int32(1), 1] + s_fx[tid_e + Int32(1), 2]) + (s_fx[tid_e + Int32(1), 3] + s_fx[tid_e + Int32(1), 4])
            fy_t = (s_fy[tid_e + Int32(1), 1] + s_fy[tid_e + Int32(1), 2]) + (s_fy[tid_e + Int32(1), 3] + s_fy[tid_e + Int32(1), 4])
            fz_t = (s_fz[tid_e + Int32(1), 1] + s_fz[tid_e + Int32(1), 2]) + (s_fz[tid_e + Int32(1), 3] + s_fz[tid_e + Int32(1), 4])
            fx_t != 0.0f0 && (Definitions.@red fc[ai, 1] += _acc_force(fc, fx_t))
            fy_t != 0.0f0 && (Definitions.@red fc[ai, 2] += _acc_force(fc, fy_t))
            fz_t != 0.0f0 && (Definitions.@red fc[ai, 3] += _acc_force(fc, fz_t))
        end
    end
    return
end

# Dedicated 23-arg production force kernel (`EM === :none`, `VT=false`, `COUL=true`,
# `SAME_RC=true`, `SWM=0`, `LJK ∈ {LJ_UNIFORM, LJ_TABLE_SHARED}`):
# - Compile-time `NWARP = (LJK == LJ_UNIFORM) ? 2 : 4`:
#   * `LJ_UNIFORM` (`64`-thread 2-warp CTA, `maxregs=64`, `1.5 KB` aliased SMEM): maximizes L1
#     cache and register-limited occupancy (`16` CTAs/SM, `0 B` spill) with interleaved `e += gridDim().x`.
#   * `LJ_TABLE_SHARED` (`128`-thread 4-warp CTA, `maxregs=72`, `4.8 KB` 1-sync non-aliased SMEM):
#     halves prologue/`i`-atomic overhead with interleaved `e += gridDim().x << 1` (arbitrary non-pow2 `ks`)
#     and single-branch `(stb[ii] >= 0) & (tyj != 0)` so `ptxas` hoists `LDS stb[ii]` behind `MUFU.RSQ`.
# - Compact force-only `_FastCoul`/`_FastDisp` descriptors with compile-time optimal Horner vs even-odd
#   Horner (`USE_EO = (LJK == LJ_UNIFORM) ? DISP : !DISP`) in centered `x ∈ [-1, 1]`.
function _cluster_pair_kernel_f32shift_fast!(fc, posq, ts, s6, sci, cjl, m8, xid, masks, counts,
                                             box::Union{NTuple{3,Float32},AbstractVector{Float32}},
                                             ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32,
                                             coul::CP, disp::DPL, _nsplit_shift::Int32, rp2::Float32,
                                             ::Val{LJK}, ::Val{LJEXCL}, ::Val{DISP},
                                             ::Val{SLJP_CAP}) where {CP,DPL,LJK,LJEXCL,DISP,SLJP_CAP}
    NWARP = (LJK == LJ_UNIFORM) ? 2 : 4
    USE_EO = (LJK == LJ_UNIFORM) ? DISP : !DISP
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
    OFF_SF = (NWARP == 2) ? 0 : cld(PAIR_BYTES, 16) * 16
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
    rc2 = coul.rc2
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
                            if (r2 > 0.0f0) & (r2 < rc2)
                                f, rinv, ir2, x_c = _f32_eval_fast_coul(r2, qi, qj, coul, Val(USE_EO))
                                if LJK == LJ_UNIFORM
                                    if ((ij_lj >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                                        f += _f32_eval_fast_lj(r2, rinv, ir2, x_c, Int32(0), Int32(0), 0.0f0,
                                                               c6_u, c12_u, c6m_u, ljp2, ss6t, disp,
                                                               Val(LJ_UNIFORM), Val(DISP), Val(USE_EO))
                                    end
                                else
                                    ti_off = stb[ii]
                                    if (ti_off >= Int32(0)) & (tyj != Int32(0))
                                        s6i = DISP ? ss6[ii] : 0.0f0
                                        f += _f32_eval_fast_lj(r2, rinv, ir2, x_c, ti_off, tyj, s6i,
                                                               c6_u, c12_u, c6m_u, ljp2, ss6t, disp,
                                                               Val(LJ_TABLE_SHARED), Val(DISP), Val(USE_EO))
                                    end
                                end
                                fxp = f * dx; fyp = f * dy; fzp = f * dz
                                fxi_c += fxp; fyi_c += fyp; fzi_c += fzp
                                fjx -= fxp; fjy -= fyp; fjz -= fzp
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
                    tyj_s = (LJK == LJ_UNIFORM) ? ts[js] : tyj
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
                            f = _f32_eval_fast_slow(r2, qi, qj, excluded, ti_off, tyj_s, s6i,
                                                    c6_u, c12_u, c6m_u, ljp2, ss6t, coul, disp,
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
