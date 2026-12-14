# =========================
#   4x4 C_4 Pluggable Custom Pair Functor GPU Kernels (`SUPER_C4 = 32 = 8 x C_4`)
# =========================
# High-occupancy checkerboard half-warp `4x4` pair & OOP MC energy-only kernels for ANY
# `AbstractClusterPairFunctor`, sharing the exact same `4x4` warp-shuffle architecture
# (12 `i`-force regs/lane, `threads=128`, `maxregs=48` spill-checked, SoA `fc_i64`, compact
# `UInt8 m8`, `UInt16 masks16`, ortho & triclinic) as built-in `PairKernelsF32C4.jl`.

function _cluster_pair_custom_c4_kernel!(fc, Ec, Vc, E_scalar, vtr,
                                         posq, s6, slot_ctx,
                                         sci, sc_len, cjl, m8, xid, masks16, m8out, counts, box,
                                         pf::PF, data, step_data, pf_rc2::Float32, rp2::Float32,
                                         coul::CP, disp::DP,
                                         ::Val{COUL}, ::Val{DISP}, ::Val{LJEXCL},
                                         ::Val{EM}, ::Val{VT}, ::Val{PRUNE},
                                         ::Val{RANGED}, ::Val{TRI}) where {PF,CP,DP,COUL,DISP,LJEXCL,EM,VT,PRUNE,RANGED,TRI}
    DO_E = (EM !== :none); FULL_E = (EM === :full); SCAL_E = (EM === :scalar)
    CTX = eltype(slot_ctx)
    S = blockIdx().y - Int32(1); part = blockIdx().x - Int32(1)
    @inbounds begin
        (S >= counts[CL_NS] || _list_invalid_or_promote!(counts)) && return
        if RANGED
            e0 = sci[S + Int32(1)]; eb = e0 + sc_len[S + Int32(1)]
        else
            e0, eb = _sci_range(sci, S + Int32(1))
        end
    end
    e_blk = e0 + Int32(1) + part
    e_blk > eb && return

    tid = threadIdx().x - Int32(1); wid = tid >> Int32(5); lane = tid & Int32(31)
    ti = lane & Int32(3); tj = (lane >> Int32(2)) & Int32(3); ihalf = lane >> Int32(4)
    e = e_blk + wid * gridDim().x; e_step = Int32(4) * gridDim().x

    s_xyq = CuStaticSharedArray(UInt128, SUPER_C4)
    s_ctx = CuStaticSharedArray(CTX, SUPER_C4)
    s_s6  = CuStaticSharedArray(Float32, DISP ? SUPER_C4 : 1)
    s_sh  = CuStaticSharedArray(UInt128, 27)
    s_rf  = CuStaticSharedArray(Float32, (SUPER_C4, 3, 4))

    Lx, Ly, Lz = _box_lengths_T(Float32, box)
    rc2_max = max(pf_rc2, COUL ? coul.rc2 : 0.0f0, DISP ? disp.rc2 : 0.0f0)
    cjl = CUDA.Const(cjl); m8 = CUDA.Const(m8); xid = CUDA.Const(xid); masks16 = CUDA.Const(masks16)
    slot_ctx = CUDA.Const(slot_ctx); DISP && (s6 = CUDA.Const(s6))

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
    end
    sync_threads()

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
                sh = use_sh ? _lds_v4f32(s_sh, sh_id + Int32(1)) : (0.0f0, 0.0f0, 0.0f0, 0.0f0)
                xj = jpq[1] + sh[1]; yj = jpq[2] + sh[2]; zj = jpq[3] + sh[3]
                qj = COUL ? jpq[4] : 0.0f0
                ctx_j = slot_ctx[js]; s6j = DISP ? s6[js] : 0.0f0
                hm = _c4_half_mask(m8_e, ihalf)
                fxj = 0.0f0; fyj = 0.0f0; fzj = 0.0f0; ej = 0.0f0
                v1j = 0.0f0; v2j = 0.0f0; v3j = 0.0f0; v4j = 0.0f0; v5j = 0.0f0; v6j = 0.0f0

                Base.Cartesian.@nexprs 4 b -> begin
                    oct = _c4_half_oct(Int32(b - 1), ihalf)
                    act_b = (hm & UInt32(1 << (b - 1))) != UInt32(0)
                    keep_b = false
                    ei_b = 0.0f0; w1_b = 0.0f0; w2_b = 0.0f0; w3_b = 0.0f0; w4_b = 0.0f0; w5_b = 0.0f0; w6_b = 0.0f0
                    if act_b
                        ii = (oct << Int32(2)) + ti + Int32(1); ipq = _lds_v4f32(s_xyq, ii)
                        dx = ipq[1] - xj; dy = ipq[2] - yj; dz = ipq[3] - zj
                        !use_sh && ((dx, dy, dz) = _mic_tri_or_ortho(dx, dy, dz, Lx, Ly, Lz, box, Val(TRI)))
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        excluded = hasx ? (((masks16[xb + oct + Int32(1)] >> (ti * Int32(4) + tj)) & UInt16(1)) != UInt16(0)) : false
                        ok = ((cj != S8 + oct) | (tj > ti)) & (r2 < Inf32)
                        PRUNE && (keep_b = ok & ((r2 < rp2) | excluded))
                        if ok & (((r2 > 0.0f0) & (r2 < rc2_max)) | excluded)
                            rinv = r2 > 0.0f0 ? _rsqrt_ftz(r2) : 0.0f0
                            f = 0.0f0; en = 0.0f0
                            if (r2 > 0.0f0) & (r2 < pf_rc2) & !(LJEXCL & excluded)
                                fp, ep = cluster_pair_eval(pf, data, step_data, s_ctx[ii], ctx_j, r2, rinv, Val(DO_E))
                                f += fp; DO_E && (en += ep)
                            end
                            if COUL || DISP
                                fc_d, ec_d = _custom_coul_disp_eval(r2, rinv, ipq[4], qj, DISP ? s_s6[ii] : 0.0f0, s6j,
                                                                    excluded, coul, disp, Val(COUL), Val(DISP), Val(LJEXCL), Val(DO_E), Val(true))
                                f += fc_d; DO_E && (en += ec_d)
                            end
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

# ---------- Energy-Only C_4 Custom Pair Kernel (OOP MC Trials) ----------

function _cluster_pair_custom_c4_scalar_kernel!(E_scalar, posq, s6, slot_ctx,
                                                sci, cjl, m8, xid, masks16, counts, box,
                                                pf::PF, data, step_data, pf_rc2::Float32,
                                                coul::CP, disp::DP,
                                                ::Val{COUL}, ::Val{DISP}, ::Val{LJEXCL},
                                                ::Val{TRI}) where {PF,CP,DP,COUL,DISP,LJEXCL,TRI}
    CTX = eltype(slot_ctx)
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

    s_xyq = CuStaticSharedArray(UInt128, SUPER_C4)
    s_ctx = CuStaticSharedArray(CTX, SUPER_C4)
    s_s6  = CuStaticSharedArray(Float32, DISP ? SUPER_C4 : 1)
    s_sh  = CuStaticSharedArray(UInt128, 27)
    Lx, Ly, Lz = _box_lengths_T(Float32, box)
    rc2_max = max(pf_rc2, COUL ? coul.rc2 : 0.0f0, DISP ? disp.rc2 : 0.0f0)
    cjl = CUDA.Const(cjl); m8 = CUDA.Const(m8); xid = CUDA.Const(xid); masks16 = CUDA.Const(masks16)
    slot_ctx = CUDA.Const(slot_ctx); DISP && (s6 = CUDA.Const(s6))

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
    end
    sync_threads()

    e_acc = 0.0; S8 = S << Int32(3)
    @inbounds while e <= eb
        m8_e = UInt32(m8[e])
        if m8_e != UInt32(0)
            ent = cjl[e]; cj = Int32(ent >> Int32(6)); sh_id = Int32((ent >> Int32(1)) & UInt32(31))
            hasx = (ent & UInt32(1)) != UInt32(0); xb = hasx ? (xid[e] - Int32(1)) * Int32(8) : Int32(0)
            js = cj * Int32(4) + tj + Int32(1); jpq = _ldg_v4f32(posq, js); use_sh = sh_id < Int32(27)
            sh = use_sh ? _lds_v4f32(s_sh, sh_id + Int32(1)) : (0.0f0, 0.0f0, 0.0f0, 0.0f0)
            xj = jpq[1] + sh[1]; yj = jpq[2] + sh[2]; zj = jpq[3] + sh[3]
            qj = COUL ? jpq[4] : 0.0f0; ctx_j = slot_ctx[js]; s6j = DISP ? s6[js] : 0.0f0
            hm = _c4_half_mask(m8_e, ihalf)
            Base.Cartesian.@nexprs 4 b -> begin
                if (hm & UInt32(1 << (b - 1))) != UInt32(0)
                    oct = _c4_half_oct(Int32(b - 1), ihalf)
                    ii = (oct << Int32(2)) + ti + Int32(1); ipq = _lds_v4f32(s_xyq, ii)
                    dx = ipq[1] - xj; dy = ipq[2] - yj; dz = ipq[3] - zj
                    !use_sh && ((dx, dy, dz) = _mic_tri_or_ortho(dx, dy, dz, Lx, Ly, Lz, box, Val(TRI)))
                    r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                    excluded = hasx ? (((masks16[xb + oct + Int32(1)] >> (ti * Int32(4) + tj)) & UInt16(1)) != UInt16(0)) : false
                    if ((cj != S8 + oct) | (tj > ti)) & (r2 < Inf32) & (((r2 > 0.0f0) & (r2 < rc2_max)) | excluded)
                        rinv = r2 > 0.0f0 ? _rsqrt_ftz(r2) : 0.0f0
                        en = 0.0f0
                        if (r2 > 0.0f0) & (r2 < pf_rc2) & !(LJEXCL & excluded)
                            _, ep = cluster_pair_eval(pf, data, step_data, s_ctx[ii], ctx_j, r2, rinv, Val(true))
                            en += ep
                        end
                        if COUL || DISP
                            _, ec_d = _custom_coul_disp_eval(r2, rinv, ipq[4], qj, DISP ? s_s6[ii] : 0.0f0, s6j,
                                                             excluded, coul, disp, Val(COUL), Val(DISP), Val(LJEXCL), Val(true), Val(true))
                            en += ec_d
                        end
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

# ---------- Spill-Checked C_4 Custom Pair Launchers ----------

const _C4_CUSTOM_MR_CACHE = Dict{Any,Int}()

function _launch_custom_c4_mr!(args, ks::Int, ns::Int)
    k48 = @cuda launch=false maxregs=48 _cluster_pair_custom_c4_kernel!(args...)
    mr = get!(_C4_CUSTOM_MR_CACHE, k48.fun) do
        CUDA.memory(k48).local == 0 && return 48
        k56 = @cuda launch=false maxregs=56 _cluster_pair_custom_c4_kernel!(args...)
        CUDA.memory(k56).local == 0 && return 56
        k64 = @cuda launch=false maxregs=64 _cluster_pair_custom_c4_kernel!(args...)
        CUDA.memory(k64).local == 0 && return 64
        return 0
    end
    if mr == 48
        k48(args...; threads=128, blocks=(ks, ns))
    elseif mr == 56
        @cuda threads=128 blocks=(ks, ns) maxregs=56 _cluster_pair_custom_c4_kernel!(args...)
    elseif mr == 64
        @cuda threads=128 blocks=(ks, ns) maxregs=64 _cluster_pair_custom_c4_kernel!(args...)
    else
        @cuda threads=128 blocks=(ks, ns) _cluster_pair_custom_c4_kernel!(args...)
    end
    return nothing
end

function _launch_custom_c4_pairs!(eng::ClusterPairEngine{Float32}, lst, rp2::Float32,
                                  trace::Bool, ::Val{EM}, ::Val{PRUNE}, step_data) where {EM,PRUNE}
    L = eng.list; L.NSmax == 0 && return nothing
    eng.pf_slot_ctx === nothing && _pack_custom_slot_ctx!(eng, _seg_typ_arg(eng))
    sciw, cjw, m8w, xidw = lst
    if EM === :none && !PRUNE && m8w === L.m8w && L.slow_cap > 0
        return _launch_custom_c4_split!(eng, sciw, cjw, trace, step_data)
    end
    ranged = PRUNE && L.ranged_outer
    off_arg = ranged ? L.sc_off : sciw; len_arg = ranged ? L.sc_len : sciw
    c_arg = EM === :none ? (eng.coulomb ? _select_f32_coul(eng.coul, eng.coul_tab, eng.dispersion, true) : eng.coul) : eng.coul
    d_arg = EM === :none ? (eng.dispersion ? _select_f32_disp(eng.disp, eng.disp_tab, true) : eng.disp) : eng.disp
    ks = _c4_split_ks(L.NSmax)
    args = (_slot_forces(eng), eng.Ec, eng.Vc, eng.E_scalar, eng.vtrace,
            L.posq, L.s6, eng.pf_slot_ctx, off_arg, len_arg, cjw, m8w, xidw, L.masks16, L.m8o, L.counts, L.geom,
            eng.pf, eng.pf_data, step_data, eng.pf_rc2, rp2, c_arg, d_arg,
            Val(eng.coulomb), Val(eng.dispersion), Val(eng.lj_excluded),
            Val(EM), Val(trace), Val(PRUNE), Val(ranged), Val(L.triclinic))
    if EM === :none && !PRUNE && !trace
        _launch_custom_c4_mr!(args, ks, L.NSmax)
    else
        @cuda threads=128 blocks=(ks, L.NSmax) _cluster_pair_custom_c4_kernel!(args...)
    end
    return nothing
end

function _launch_custom_c4_energy_only!(eng::ClusterPairEngine{Float32}, E_scalar, posq, geom,
                                        sciw, cjw, m8w, xidw, step_data)
    L = eng.list; L.NSmax == 0 && return nothing
    eng.pf_slot_ctx === nothing && _pack_custom_slot_ctx!(eng, _seg_typ_arg(eng))
    ks = _c4_split_ks(L.NSmax)
    args = (E_scalar, posq, L.s6, eng.pf_slot_ctx, sciw, cjw, m8w, xidw, L.masks16, L.counts, geom,
            eng.pf, eng.pf_data, step_data, eng.pf_rc2, eng.coul, eng.disp,
            Val(eng.coulomb), Val(eng.dispersion), Val(eng.lj_excluded), Val(L.triclinic))
    @cuda threads=128 blocks=(ks, L.NSmax) _cluster_pair_custom_c4_scalar_kernel!(args...)
    return nothing
end
