# =========================
#   Dedicated 23-Arg Production F32 Direct-Space Force Kernel (`f32shift_fast!`)
# =========================
# Compile-time specialized for `EM === :none`, `VT=false`, `COUL=true`, `SAME_RC=true`, `SWM=0`,
# `LJK ∈ {LJ_UNIFORM, LJ_TABLE_SHARED}`:
# - `LJ_UNIFORM`: 64-thread (2-warp) CTA, `maxregs=64`, `1.5 KB` aliased SMEM (`0 B` spill)
# - `LJ_TABLE_SHARED`: 128-thread (4-warp) CTA, `maxregs=72`, L1/RO `LDG.64` `ljp2`, `4.8 KB` 1-sync SMEM (`0 B` spill)

@inline function _f32shift_fast_body!(fc, posq, ts, s6, sci, cjl, m8, xid, masks, counts,
                                      box::Union{NTuple{3,Float32},TriclinicBox3{Float32},AbstractVector{Float32}},
                                      ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32,
                                      coul::CP, disp::DPL, _nsplit_shift::Int32, rp2::Float32,
                                      ::Val{LJK}, ::Val{LJEXCL}, ::Val{DISP},
                                      ::Val{SLJP_CAP}, ::Val{HAS_DC6}, ::Val{TRI}) where {CP,DPL,LJK,LJEXCL,DISP,SLJP_CAP,HAS_DC6,TRI}
    NWARP = (LJK == LJ_UNIFORM) ? 2 : 4
    USE_EO = (coul isa _FastCoulTab) ? false : ((NWARP == 2) ? DISP : !DISP)
    SHARE_CX = _has_coul_x(coul)
    NEED_SS6 = DISP && HAS_DC6 && (LJK == LJ_TABLE_SHARED)

    S = blockIdx().y - Int32(1)
    part = blockIdx().x - Int32(1)
    @inbounds begin
        (S >= counts[CL_NS] || _list_invalid_or_promote!(counts)) && return
        e0, eb = _sci_range(sci, S + Int32(1))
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

    SSH_N    = TRI ? 30 : 29
    OFF_SXQ  = 0
    OFF_SSH  = 16 * SUPER
    OFF_STB  = OFF_SSH + 16 * SSH_N
    OFF_SS6  = OFF_STB + (LJK == LJ_UNIFORM ? 0 : 4 * SUPER)
    OFF_SS6T = OFF_SS6 + (NEED_SS6 ? 4 * SUPER : 0)
    PAIR_BYTES = OFF_SS6T + (NEED_SS6 ? 4 * 32 : 0)
    OFF_SF   = (NWARP == 2) ? 0 : cld(PAIR_BYTES, 16) * 16
    TOTAL_U128 = cld(max(PAIR_BYTES, OFF_SF + 3 * NWARP * SUPER * 4), 16)

    smem = CuStaticSharedArray(UInt128, TOTAL_U128)
    sxq  = _smem_vec(smem, UInt128, OFF_SXQ, SUPER)
    ssh  = _smem_vec(smem, UInt128, OFF_SSH, SSH_N)
    stb  = _smem_vec(smem, Int32, LJK == LJ_UNIFORM ? 0 : OFF_STB, LJK == LJ_UNIFORM ? 1 : SUPER)
    ss6  = _smem_vec(smem, Float32, NEED_SS6 ? OFF_SS6 : 0, NEED_SS6 ? SUPER : 1)
    ss6t = _smem_vec(smem, Float32, NEED_SS6 ? OFF_SS6T : 0, NEED_SS6 ? 32 : 1)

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
                NEED_SS6 && (ss6[a_loc] = s6[a])
            end
        elseif tid < Int32(SUPER + SSH_N)
            k_sh = tid - Int32(SUPER)
            _sts_v4f32!(ssh, k_sh + Int32(1), _ssh_box_slot(Float32, k_sh, box))
        end
        if NWARP == 2 && tid < Int32(SSH_N)
            _sts_v4f32!(ssh, tid + Int32(1), _ssh_box_slot(Float32, tid, box))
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

    c6_u = (LJK == LJ_UNIFORM) ? 6.0f0 * lj_u[1] : 0.0f0
    c12_u = (LJK == LJ_UNIFORM) ? 12.0f0 * lj_u[2] : 0.0f0
    c6m_u = (LJK == LJ_UNIFORM) ? lj_u[1] : 0.0f0
    rc2 = coul.rc2
    Base.Cartesian.@nexprs 8 c -> (fxi_c = 0.0f0; fyi_c = 0.0f0; fzi_c = 0.0f0)

    @inbounds begin
        while e <= eb
            imask = UInt32(m8[Int32(2) * e - Int32(1) + wj])
            if vote_any_sync(0xffffffff, imask != UInt32(0))
                ent = cjl[e]
                cj = Int32(ent >> Int32(6))
                sh_id = Int32((ent >> Int32(1)) & UInt32(31))
                lane_u = (NWARP == 2) ? ((threadIdx().x - Int32(1)) & Int32(31)) : lane
                js = cj * Int32(CLUSTER) + ((wj << Int32(2)) + ((NWARP == 2) ? (lane_u >> Int32(3)) : tj_loc)) + Int32(1)
                jpq = _ldg_v4f32(posq, js)
                tyj = ts[js]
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
                            if (r2 > 0.0f0) & (r2 < rc2)
                                f, rinv, ir2, x_c = _f32_eval_fast_coul(r2, qi, qj, coul, Val(USE_EO))
                                if ((ij_lj >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                                    if LJK == LJ_UNIFORM
                                        f += _f32_eval_fast_lj(r2, rinv, ir2, x_c, Int32(0), Int32(0), 0.0f0,
                                                               c6_u, c12_u, c6m_u, ljp2, ss6t, disp,
                                                               Val(LJ_UNIFORM), Val(DISP), Val(false), Val(SHARE_CX), Val(HAS_DC6))
                                    else
                                        ti_off = stb[ii]
                                        s6i = NEED_SS6 ? ss6[ii] : 0.0f0
                                        f += _f32_eval_fast_lj(r2, rinv, ir2, x_c, ti_off, tyj, s6i,
                                                               c6_u, c12_u, c6m_u, ljp2, ss6t, disp,
                                                               Val(LJ_TABLE_SHARED), Val(DISP), Val(false), Val(SHARE_CX), Val(HAS_DC6))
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
                    cj_off = Int32(ent2 >> Int32(6)) - ((NWARP == 2) ? (blockIdx().y - Int32(1)) : S) * Int32(8)
                    sh2 = Int32((ent2 >> Int32(1)) & UInt32(31))
                    xb = (ent2 & UInt32(1)) != UInt32(0) ? (xid[e] - Int32(1)) * Int32(8) : Int32(-1)
                    tj_s = (wj << Int32(2)) + ((NWARP == 2) ? (((threadIdx().x - Int32(1)) & Int32(31)) >> Int32(3)) : tj_loc)
                    tyj_s = (NWARP == 2) ? ts[js] : tyj
                    while sm_u != UInt32(0)
                        c0 = unsafe_trunc(Int32, trailing_zeros(sm_u))
                        sm_u &= sm_u - UInt32(1)
                        ii = (c0 << Int32(3)) + ti + Int32(1)
                        xi, yi, zi, qi = _lds_v4f32(sxq, ii)
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        if sh2 == Int32(27)
                            dx, dy, dz = TRI ? _mic_from_ssh(dx, dy, dz, ssh) : _mic_ortho_from_ssh(dx, dy, dz, ssh)
                        end
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        excluded = xb >= Int32(0) ? (((masks[xb + c0 + Int32(1)] >> (ti * Int32(8) + tj_s)) & UInt64(1)) != UInt64(0)) : false
                        ok = ((cj_off != c0) | (tj_s > ti)) & (r2 < Inf32) & ((r2 > 0.0f0) | excluded)
                        if ok & ((r2 < rp2) | excluded)
                            ti_off = (LJK == LJ_UNIFORM) ? ((((i_lj_bits >> c0) & UInt32(1)) != UInt32(0)) ? Int32(0) : Int32(-1)) :
                                     (tyj_s != Int32(0) ? stb[ii] : Int32(-1))
                            s6i = (NEED_SS6 && ti_off >= Int32(0)) ? ss6[ii] : 0.0f0
                            f = _f32_eval_fast_slow(r2, qi, qj, excluded, ti_off, tyj_s, s6i,
                                                    c6_u, c12_u, c6m_u, ljp2, ss6t, coul, disp,
                                                    Val(LJK), Val(LJEXCL), Val(DISP), Val(HAS_DC6))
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

function _cluster_pair_kernel_f32shift_fast!(fc, posq, ts, s6, sci, cjl, m8, xid, masks, counts,
                                             box::Union{NTuple{3,Float32},TriclinicBox3{Float32},AbstractVector{Float32}},
                                             ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, coul::CP, disp::DPL,
                                             ns::Int32, rp2::Float32, vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP},
                                             vcap::Val{SLJP_CAP}) where {CP,DPL,LJK,LJEXCL,DISP,SLJP_CAP}
    _f32shift_fast_body!(fc, posq, ts, s6, sci, cjl, m8, xid, masks, counts, box, ljp2, s6t, lj_u, ntypes,
                         coul, disp, ns, rp2, vlj, vljx, vd, vcap, Val(true), Val(false))
    return
end

function _cluster_pair_kernel_f32shift_fast!(fc, posq, ts, s6, sci, cjl, m8, xid, masks, counts,
                                             box::Union{NTuple{3,Float32},TriclinicBox3{Float32},AbstractVector{Float32}},
                                             ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, coul::CP, disp::DPL,
                                             ns::Int32, rp2::Float32, vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP},
                                             vcap::Val{SLJP_CAP}, vh::Val{HAS_DC6}) where {CP,DPL,LJK,LJEXCL,DISP,SLJP_CAP,HAS_DC6}
    _f32shift_fast_body!(fc, posq, ts, s6, sci, cjl, m8, xid, masks, counts, box, ljp2, s6t, lj_u, ntypes,
                         coul, disp, ns, rp2, vlj, vljx, vd, vcap, vh, Val(false))
    return
end

function _cluster_pair_kernel_f32shift_fast!(fc, posq, ts, s6, sci, cjl, m8, xid, masks, counts,
                                             box::Union{NTuple{3,Float32},TriclinicBox3{Float32},AbstractVector{Float32}},
                                             ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32, coul::CP, disp::DPL,
                                             ns::Int32, rp2::Float32, vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP},
                                             vcap::Val{SLJP_CAP}, vh::Val{HAS_DC6}, vt::Val{TRI}) where {CP,DPL,LJK,LJEXCL,DISP,SLJP_CAP,HAS_DC6,TRI}
    _f32shift_fast_body!(fc, posq, ts, s6, sci, cjl, m8, xid, masks, counts, box, ljp2, s6t, lj_u, ntypes,
                         coul, disp, ns, rp2, vlj, vljx, vd, vcap, vh, vt)
    return
end
