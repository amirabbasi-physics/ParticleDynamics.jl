# =========================
#   Pluggable `:cluster` Custom Pair Functor GPU Kernels
# =========================
# Shared 4-warp (`threads=128, maxregs=56` spill-checked) / 2-warp (`threads=64`) kernels
# for any `AbstractClusterPairFunctor`:
# - `_pack_custom_slot_ctx_kernel!`: packs per-atom slot contexts via `cluster_pair_pack_atom`
# - `_cluster_pair_custom_kernel!`: forces, optional `:scalar` / `:full` energy & virial,
#   `Val(VT)` virial trace, `Val(COUL)`, `Val(DISP)`, `Val(PRUNE)`, SoA `fc_i64`
# - `_cluster_pair_custom_scalar_kernel!`: energy-only kernel for OOP MC (`MCOutOfPlace`)
# - `_custom_restore_kernel!` / `_custom_restore_ch_kernel!`: single- & multi-channel
#   1-2/1-3/1-4 exclusion restoration.

# ---------- Slot Context Packing ----------

function _pack_custom_slot_ctx_kernel!(slot_ctx, perm, typ, pf, data, counts, ::Val{T}) where {T}
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    n_live = _live_slots(counts, unsafe_trunc(Int32, length(perm)))
    s > n_live && return
    perm_c = CUDA.Const(perm); typ_c = CUDA.Const(typ)
    @inbounds begin
        i = perm_c[s]
        if i != Int32(0)
            slot_ctx[s] = cluster_pair_pack_atom(pf, data, i, typ_c[i], T)
        end
    end
    return
end

function _pack_custom_slot_ctx!(eng::ClusterPairEngine{T}, typ) where {T}
    L = eng.list
    L.nslot > 0 || return nothing
    CTX = cluster_pair_slot_type(eng.pf, T)
    if !(eng.pf_slot_ctx isa CuVector{CTX}) || length(eng.pf_slot_ctx) != L.nslot
        eng.pf_slot_ctx = _alloc_zero_cuvec(CTX, L.nslot)
    end
    th, bl = _launch1(L.nslot)
    typ_arg = typ === nothing ? L.ones : typ
    @cuda threads=th blocks=bl _pack_custom_slot_ctx_kernel!(
        eng.pf_slot_ctx, L.perm, typ_arg, eng.pf, eng.pf_data, L.counts, Val(T))
    return nothing
end

# ---------- Shared Inline Coulomb + Dispersion Helper for Custom Pair Kernels ----------

@inline function _custom_coul_disp_eval(r2::T, rinv::T, qi::T, qj::T, s6i::T, s6j::T,
                                        excluded::Bool, coul::CP, disp::DP,
                                        ::Val{COUL}, ::Val{DISP}, ::Val{LJEXCL},
                                        ::Val{DO_E}, ::Val{PREFOLD_C}=Val(false)) where {T,CP,DP,COUL,DISP,LJEXCL,DO_E,PREFOLD_C}
    f = zero(T); en = zero(T)
    pos = r2 > zero(T)
    ir2 = rinv * rinv
    if COUL
        inr = r2 < coul.rc2
        inr_pos = pos & inr
        if T === Float32
            x = _has_coul_x(coul) ? muladd(r2, coul.sx, -1.0f0) : 0.0f0
            if DO_E
                pf, pe = inr ? _f32_eval_coul_fe(coul, r2, x, Val(false)) : (0.0f0, 0.0f0)
            else
                pf = inr ? _f32_eval_coul_pf(coul, r2, x, Val(false)) : 0.0f0
                pe = 0.0f0
            end
        else
            x = muladd(r2, coul.sx, -one(T))
            pf = poly_eval(coul, coul.pf, x, Val(false))
            pe = DO_E ? poly_eval(coul, coul.pe, x, Val(false)) : zero(T)
        end
        r3 = rinv * ir2
        fx = ifelse(excluded, ifelse(inr, -pf, ifelse(coul.has_mesh & pos, -r3, zero(T))),
                    ifelse(inr_pos, r3 - pf, zero(T)))
        cq = PREFOLD_C ? (qi * qj) : (coul.C * (qi * qj))
        f = muladd(cq, fx, f)
        if DO_E
            ex = ifelse(excluded, ifelse(inr, pe, ifelse(coul.has_mesh & pos, -rinv, zero(T))),
                        ifelse(inr_pos, rinv + pe - coul.eshift, zero(T)))
            en = muladd(cq, ex, en)
        end
    end
    if DISP
        c6m = s6i * s6j
        if c6m != zero(T)
            inr6 = r2 < disp.rc2
            inr6_pos = pos & inr6
            ir6 = ir2 * ir2 * ir2; ir8 = ir6 * ir2
            if T === Float32
                if DO_E
                    x6 = _has_disp_x(disp) ? muladd(r2, disp.sx, -1.0f0) : 0.0f0
                    pf6, pe6 = inr6 ? _f32_eval_disp_fe(disp, r2, x6, Val(false)) : (0.0f0, 0.0f0)
                else
                    pf6 = inr6 ? _f32_eval_disp_pf(disp, r2, 0.0f0, Val(false), Val(false)) : 0.0f0
                    pe6 = 0.0f0
                end
            else
                x6 = muladd(r2, disp.sx, -one(T))
                pf6 = poly_eval(disp, disp.pf, x6, Val(false))
                pe6 = DO_E ? poly_eval(disp, disp.pe, x6, Val(false)) : zero(T)
            end
            exl = LJEXCL & excluded
            f += ifelse(exl, ifelse(inr6, c6m * pf6, ifelse(pos, T(6) * c6m * ir8, zero(T))),
                        ifelse(inr6_pos, -c6m * muladd(T(6), ir8, -pf6), zero(T)))
            if DO_E
                en += ifelse(exl, ifelse(inr6, c6m * pe6, ifelse(pos, c6m * ir6, zero(T))),
                             ifelse(inr6_pos, -c6m * (ir6 - pe6), zero(T)))
            end
        end
    end
    return f, en
end

# ---------- Main Custom Pair Force / Energy / Virial Kernel ----------

function _cluster_pair_custom_kernel!(fc, Ec, Vc, E_scalar, vtr,
                                      posq, xs, ys, zs, qs, s6, slot_ctx,
                                      sci, sc_len, cjl, m8, xid, masks, m8out, counts, box,
                                      pf::PF, data, step_data, pf_rc2::T, rp2::T,
                                      coul::CP, disp::DP,
                                      ::Val{COUL}, ::Val{DISP}, ::Val{LJEXCL},
                                      ::Val{EM}, ::Val{VT}, ::Val{USE_POSQ},
                                      ::Val{PRUNE}, ::Val{NWARP}, ::Val{RANGED}, ::Val{TRI}) where {T,PF,CP,DP,COUL,DISP,LJEXCL,EM,VT,USE_POSQ,PRUNE,NWARP,RANGED,TRI}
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

    tid = threadIdx().x - Int32(1)
    wid = tid >> Int32(5); lane = tid & Int32(31)
    ti = lane & Int32(7); tj_loc = lane >> Int32(3)
    wp = (NWARP == 4) ? (wid >> Int32(1)) : Int32(0)
    wj = (NWARP == 4) ? (wid & Int32(1)) : wid
    e = e_blk + wp * gridDim().x

    s_xyq = CuStaticSharedArray(NTuple{4,T}, SUPER)
    s_ctx = CuStaticSharedArray(CTX, SUPER)
    s_s6  = CuStaticSharedArray(T, DISP ? SUPER : 1)
    s_sh  = CuStaticSharedArray(NTuple{4,T}, USE_POSQ ? 27 : 1)
    s_rf  = CuStaticSharedArray(T, NWARP == 4 ? 3 * 4 * SUPER : 1)

    Lx, Ly, Lz = _box_lengths_T(T, box)
    hx = T(0.5) * Lx; hy = T(0.5) * Ly; hz = T(0.5) * Lz
    iLx = one(T) / Lx; iLy = one(T) / Ly; iLz = one(T) / Lz
    rc2_max = max(pf_rc2, COUL ? coul.rc2 : zero(T), DISP ? disp.rc2 : zero(T))

    cjl = CUDA.Const(cjl); m8 = CUDA.Const(m8); xid = CUDA.Const(xid); masks = CUDA.Const(masks)
    slot_ctx = CUDA.Const(slot_ctx)
    DISP && (s6 = CUDA.Const(s6))
    @inbounds begin
        if (NWARP == 2) || (tid < Int32(SUPER))
            a_loc = tid + Int32(1)
            a = S * Int32(SUPER) + a_loc
            if USE_POSQ
                pq = _ldg_v4f32(posq, a)
                s_xyq[a_loc] = (T(pq[1]), T(pq[2]), T(pq[3]), COUL ? T(coul.C) * T(pq[4]) : zero(T))
            else
                s_xyq[a_loc] = (xs[a], ys[a], zs[a], COUL ? T(coul.C) * qs[a] : zero(T))
            end
            s_ctx[a_loc] = slot_ctx[a]
            DISP && (s_s6[a_loc] = s6[a])
        end
        if USE_POSQ
            if NWARP == 4
                if (tid >= Int32(64)) && (tid < Int32(91))
                    s_sh[tid - Int32(63)] = _shift_vec_tri_or_ortho(tid - Int32(64), Lx, Ly, Lz, box, Val(TRI))
                end
            elseif tid < Int32(27)
                s_sh[tid + Int32(1)] = _shift_vec_tri_or_ortho(tid, Lx, Ly, Lz, box, Val(TRI))
            end
        end
    end
    sync_threads()

    Base.Cartesian.@nexprs 8 c -> (fxi_c = zero(T); fyi_c = zero(T); fzi_c = zero(T))
    Base.Cartesian.@nexprs 8 c -> (ei_c = zero(T); w1i_c = zero(T); w2i_c = zero(T); w3i_c = zero(T); w4i_c = zero(T); w5i_c = zero(T); w6i_c = zero(T))
    e_scal_acc = 0.0
    vt_acc = 0.0
    S8 = S * Int32(CLUSTER)

    @inbounds begin
        while e <= eb
            imask = UInt32(m8[Int32(2) * e - Int32(1) + wj])
            pm = UInt32(0)
            if vote_any_sync(0xffffffff, imask != UInt32(0))
                ent = cjl[e]
                cj = Int32(ent >> Int32(6))
                sh_id = Int32((ent >> Int32(1)) & UInt32(31))
                hasx = (ent & UInt32(1)) != UInt32(0)
                xb = hasx ? (xid[e] - Int32(1)) * Int32(8) : Int32(0)
                tj = (wj << Int32(2)) + tj_loc
                js = cj * Int32(CLUSTER) + tj + Int32(1)
                if USE_POSQ
                    jpq = _ldg_v4f32(posq, js)
                    xj = T(jpq[1]); yj = T(jpq[2]); zj = T(jpq[3]); qj = COUL ? T(jpq[4]) : zero(T)
                    if sh_id < Int32(27)
                        sh = s_sh[sh_id + Int32(1)]
                        xj += sh[1]; yj += sh[2]; zj += sh[3]
                    end
                else
                    xj = xs[js]; yj = ys[js]; zj = zs[js]; qj = COUL ? qs[js] : zero(T)
                end
                cj_ctx = slot_ctx[js]
                s6j = DISP ? s6[js] : zero(T)
                fjx = zero(T); fjy = zero(T); fjz = zero(T)
                ej = zero(T); vj1 = zero(T); vj2 = zero(T); vj3 = zero(T); vj4 = zero(T); vj5 = zero(T); vj6 = zero(T)
                use_mic = !USE_POSQ || (sh_id == Int32(27))

                Base.Cartesian.@nexprs 8 c -> begin
                    if ((imask >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                        ii = Int32((c - 1) * 8) + ti + Int32(1)
                        xi, yi, zi, qi = s_xyq[ii]
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        if use_mic
                            if TRI
                                dx, dy, dz = Definitions.triclinic_delta(Definitions.triclinic_box_from_geom(box, T), dx, dy, dz)
                            else
                                dx = muladd(-Lx, round(dx * iLx), dx)
                                dy = muladd(-Ly, round(dy * iLy), dy)
                                dz = muladd(-Lz, round(dz * iLz), dz)
                            end
                        end
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        excluded = hasx ? (((masks[xb + Int32(c)] >> (ti * Int32(8) + tj)) & UInt64(1)) != UInt64(0)) : false
                        ok = ((cj != S8 + Int32(c - 1)) | (tj > ti)) & (r2 < T(Inf)) & ((r2 > zero(T)) | excluded)
                        if PRUNE
                            keep = vote_any_sync(0xffffffff, ok & ((r2 < rp2) | excluded))
                            pm |= ifelse(keep, UInt32(1) << Int32(c - 1), UInt32(0))
                        end
                        if ok & ((r2 < rc2_max) | excluded)
                            pos = r2 > zero(T)
                            rinv = pos ? _rsqrt_ftz(r2) : zero(T)
                            f = zero(T); en = zero(T)
                            if pos & (r2 < pf_rc2) & !(LJEXCL & excluded)
                                fp, ep = cluster_pair_eval(pf, data, step_data, s_ctx[ii], cj_ctx, r2, rinv, Val(DO_E))
                                f += fp; DO_E && (en += ep)
                            end
                            if COUL || DISP
                                s6i = DISP ? s_s6[ii] : zero(T)
                                fc_d, ec_d = _custom_coul_disp_eval(
                                    r2, rinv, qi, qj, s6i, s6j, excluded, coul, disp,
                                    Val(COUL), Val(DISP), Val(LJEXCL), Val(DO_E), Val(true))
                                f += fc_d; DO_E && (en += ec_d)
                            end
                            VT && (vt_acc += Float64(f) * Float64(r2))
                            SCAL_E && (e_scal_acc += Float64(en))
                            fxp = f * dx; fyp = f * dy; fzp = f * dz
                            fxi_c += fxp; fyi_c += fyp; fzi_c += fzp
                            fjx -= fxp; fjy -= fyp; fjz -= fzp
                            if FULL_E
                                h_en = T(0.5) * en
                                w1 = T(0.5) * fxp * dx; w2 = T(0.5) * fyp * dy; w3 = T(0.5) * fzp * dz
                                w4 = T(0.5) * fxp * dy; w5 = T(0.5) * fxp * dz; w6 = T(0.5) * fyp * dz
                                ei_c += h_en; w1i_c += w1; w2i_c += w2; w3i_c += w3; w4i_c += w4; w5i_c += w5; w6i_c += w6
                                ej += h_en; vj1 += w1; vj2 += w2; vj3 += w3; vj4 += w4; vj5 += w5; vj6 += w6
                            end
                        end
                    end
                end

                (PRUNE && lane == Int32(0)) && (m8out[Int32(2) * e - Int32(1) + wj] = UInt8(pm))
                r = _reduce3(fjx, fjy, fjz, ti)
                if (ti < Int32(3)) & (r != zero(T))
                    Definitions.@red fc[js, ti + Int32(1)] += _acc_force(fc, r)
                end
                if FULL_E
                    rv1 = _reduce3(vj1, vj2, vj3, ti)
                    rv2 = _reduce3(vj4, vj5, vj6, ti)
                    ej = _sum8(ej)
                    ti < Int32(3) && rv1 != zero(T) && (Definitions.@red Vc[js, ti + Int32(1)] += rv1)
                    ti < Int32(3) && rv2 != zero(T) && (Definitions.@red Vc[js, ti + Int32(4)] += rv2)
                    ti == Int32(0) && ej != zero(T) && (Definitions.@red Ec[js] += ej)
                end
            else
                (PRUNE && lane == Int32(0)) && (m8out[Int32(2) * e - Int32(1) + wj] = UInt8(0))
            end
            e += (NWARP == 4) ? (gridDim().x << Int32(1)) : gridDim().x
            wj = wj ⊻ Int32(1)
        end

        if SCAL_E
            es64 = _warp_sum_f64(e_scal_acc)
            lane == Int32(0) && es64 != 0.0 && (Definitions.@red E_scalar[1] += es64)
        end
        if VT
            w64 = _warp_sum_f64(vt_acc)
            lane == Int32(0) && w64 != 0.0 && (Definitions.@red vtr[1] += w64)
        end
        Base.Cartesian.@nexprs 8 c -> begin
            fxi_c = _reduce_i(fxi_c); fyi_c = _reduce_i(fyi_c); fzi_c = _reduce_i(fzi_c)
            if FULL_E
                ei_c = _reduce_i(ei_c); w1i_c = _reduce_i(w1i_c); w2i_c = _reduce_i(w2i_c); w3i_c = _reduce_i(w3i_c)
                w4i_c = _reduce_i(w4i_c); w5i_c = _reduce_i(w5i_c); w6i_c = _reduce_i(w6i_c)
            end
        end
        if NWARP == 4 && !FULL_E
            if lane < Int32(8)
                Base.Cartesian.@nexprs 8 c -> begin
                    ii = Int32((c - 1) * 8) + lane + Int32(1)
                    s_rf[ii + wid * Int32(SUPER)] = fxi_c
                    s_rf[ii + (wid + Int32(4)) * Int32(SUPER)] = fyi_c
                    s_rf[ii + (wid + Int32(8)) * Int32(SUPER)] = fzi_c
                end
            end
            sync_threads()
            if tid < Int32(SUPER)
                ai = S * Int32(SUPER) + tid + Int32(1)
                idx = tid + Int32(1)
                fx_t = (s_rf[idx] + s_rf[idx + Int32(SUPER)]) + (s_rf[idx + Int32(2 * SUPER)] + s_rf[idx + Int32(3 * SUPER)])
                fy_t = (s_rf[idx + Int32(4 * SUPER)] + s_rf[idx + Int32(5 * SUPER)]) + (s_rf[idx + Int32(6 * SUPER)] + s_rf[idx + Int32(7 * SUPER)])
                fz_t = (s_rf[idx + Int32(8 * SUPER)] + s_rf[idx + Int32(9 * SUPER)]) + (s_rf[idx + Int32(10 * SUPER)] + s_rf[idx + Int32(11 * SUPER)])
                fx_t != zero(T) && (Definitions.@red fc[ai, 1] += _acc_force(fc, fx_t))
                fy_t != zero(T) && (Definitions.@red fc[ai, 2] += _acc_force(fc, fy_t))
                fz_t != zero(T) && (Definitions.@red fc[ai, 3] += _acc_force(fc, fz_t))
            end
        elseif lane < Int32(8)
            Base.Cartesian.@nexprs 8 c -> begin
                ai = S * Int32(SUPER) + Int32((c - 1) * 8) + lane + Int32(1)
                fxi_c != zero(T) && (Definitions.@red fc[ai, 1] += _acc_force(fc, fxi_c))
                fyi_c != zero(T) && (Definitions.@red fc[ai, 2] += _acc_force(fc, fyi_c))
                fzi_c != zero(T) && (Definitions.@red fc[ai, 3] += _acc_force(fc, fzi_c))
                if FULL_E
                    ei_c != zero(T) && (Definitions.@red Ec[ai] += ei_c)
                    w1i_c != zero(T) && (Definitions.@red Vc[ai, 1] += w1i_c)
                    w2i_c != zero(T) && (Definitions.@red Vc[ai, 2] += w2i_c)
                    w3i_c != zero(T) && (Definitions.@red Vc[ai, 3] += w3i_c)
                    w4i_c != zero(T) && (Definitions.@red Vc[ai, 4] += w4i_c)
                    w5i_c != zero(T) && (Definitions.@red Vc[ai, 5] += w5i_c)
                    w6i_c != zero(T) && (Definitions.@red Vc[ai, 6] += w6i_c)
                end
            end
        end
    end
    return
end

# ---------- Energy-Only Scalar Custom Pair Kernel (for OOP MC) ----------

function _cluster_pair_custom_scalar_kernel!(E_scalar, posq, xs, ys, zs, qs, s6, slot_ctx,
                                             sci, cjl, m8, xid, masks, counts, box,
                                             pf::PF, data, step_data, pf_rc2::T,
                                             coul::CP, disp::DP,
                                             ::Val{COUL}, ::Val{DISP}, ::Val{LJEXCL},
                                             ::Val{USE_POSQ}, ::Val{TRI}) where {T,PF,CP,DP,COUL,DISP,LJEXCL,USE_POSQ,TRI}
    CTX = eltype(slot_ctx)
    S = blockIdx().y - Int32(1)
    part = blockIdx().x - Int32(1)
    @inbounds begin
        (S >= counts[CL_NS] || _list_invalid(counts)) && return
        e0, eb = _sci_range(sci, S + Int32(1))
    end
    e_blk = e0 + Int32(1) + part
    e_blk > eb && return
    tid = threadIdx().x - Int32(1)
    wid = tid >> Int32(5); lane = tid & Int32(31)
    ti = lane & Int32(7); tj_loc = lane >> Int32(3)
    wj = wid
    e = e_blk

    s_xyq = CuStaticSharedArray(NTuple{4,T}, SUPER)
    s_ctx = CuStaticSharedArray(CTX, SUPER)
    s_s6  = CuStaticSharedArray(T, DISP ? SUPER : 1)
    s_sh  = CuStaticSharedArray(NTuple{4,T}, USE_POSQ ? 27 : 1)
    Lx, Ly, Lz = _box_lengths_T(T, box)
    iLx = one(T) / Lx; iLy = one(T) / Ly; iLz = one(T) / Lz
    rc2_max = max(pf_rc2, COUL ? coul.rc2 : zero(T), DISP ? disp.rc2 : zero(T))

    cjl = CUDA.Const(cjl); m8 = CUDA.Const(m8); xid = CUDA.Const(xid); masks = CUDA.Const(masks)
    slot_ctx = CUDA.Const(slot_ctx); DISP && (s6 = CUDA.Const(s6))
    @inbounds begin
        a_loc = tid + Int32(1)
        a = S * Int32(SUPER) + a_loc
        if USE_POSQ
            pq = _ldg_v4f32(posq, a)
            s_xyq[a_loc] = (T(pq[1]), T(pq[2]), T(pq[3]), COUL ? T(coul.C) * T(pq[4]) : zero(T))
            tid < Int32(27) && (s_sh[tid + Int32(1)] = _shift_vec_tri_or_ortho(tid, Lx, Ly, Lz, box, Val(TRI)))
        else
            s_xyq[a_loc] = (xs[a], ys[a], zs[a], COUL ? T(coul.C) * qs[a] : zero(T))
        end
        s_ctx[a_loc] = slot_ctx[a]
        DISP && (s_s6[a_loc] = s6[a])
    end
    sync_threads()

    e_acc = 0.0
    S8 = S * Int32(CLUSTER)
    @inbounds begin
        while e <= eb
            imask = UInt32(m8[Int32(2) * e - Int32(1) + wj])
            if vote_any_sync(0xffffffff, imask != UInt32(0))
                ent = cjl[e]
                cj = Int32(ent >> Int32(6))
                sh_id = Int32((ent >> Int32(1)) & UInt32(31))
                hasx = (ent & UInt32(1)) != UInt32(0)
                xb = hasx ? (xid[e] - Int32(1)) * Int32(8) : Int32(0)
                tj = (wj << Int32(2)) + tj_loc
                js = cj * Int32(CLUSTER) + tj + Int32(1)
                if USE_POSQ
                    jpq = _ldg_v4f32(posq, js)
                    xj = T(jpq[1]); yj = T(jpq[2]); zj = T(jpq[3]); qj = COUL ? T(jpq[4]) : zero(T)
                    if sh_id < Int32(27)
                        sh = s_sh[sh_id + Int32(1)]
                        xj += sh[1]; yj += sh[2]; zj += sh[3]
                    end
                else
                    xj = xs[js]; yj = ys[js]; zj = zs[js]; qj = COUL ? qs[js] : zero(T)
                end
                cj_ctx = slot_ctx[js]
                s6j = DISP ? s6[js] : zero(T)
                use_mic = !USE_POSQ || (sh_id == Int32(27))
                Base.Cartesian.@nexprs 8 c -> begin
                    if ((imask >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                        ii = Int32((c - 1) * 8) + ti + Int32(1)
                        xi, yi, zi, qi = s_xyq[ii]
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        if use_mic
                            if TRI
                                dx, dy, dz = Definitions.triclinic_delta(Definitions.triclinic_box_from_geom(box, T), dx, dy, dz)
                            else
                                dx = muladd(-Lx, round(dx * iLx), dx)
                                dy = muladd(-Ly, round(dy * iLy), dy)
                                dz = muladd(-Lz, round(dz * iLz), dz)
                            end
                        end
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        excluded = hasx ? (((masks[xb + Int32(c)] >> (ti * Int32(8) + tj)) & UInt64(1)) != UInt64(0)) : false
                        ok = ((cj != S8 + Int32(c - 1)) | (tj > ti)) & (r2 < T(Inf)) & ((r2 > zero(T)) | excluded)
                        if ok & ((r2 < rc2_max) | excluded)
                            pos = r2 > zero(T)
                            rinv = pos ? _rsqrt_ftz(r2) : zero(T)
                            if pos & (r2 < pf_rc2) & !(LJEXCL & excluded)
                                _, ep = cluster_pair_eval(pf, data, step_data, s_ctx[ii], cj_ctx, r2, rinv, Val(true))
                                e_acc += Float64(ep)
                            end
                            if COUL || DISP
                                _, ec_d = _custom_coul_disp_eval(
                                    r2, rinv, qi, qj, DISP ? s_s6[ii] : zero(T), s6j,
                                    excluded, coul, disp, Val(COUL), Val(DISP), Val(LJEXCL), Val(true), Val(true))
                                e_acc += Float64(ec_d)
                            end
                        end
                    end
                end
            end
            e += gridDim().x
            wj = wj ⊻ Int32(1)
        end
        es64 = _warp_sum_f64(e_acc)
        lane == Int32(0) && es64 != 0.0 && (Definitions.@red E_scalar[1] += es64)
    end
    return
end

# ---------- Single-Channel & Multi-Channel 1-2/1-3/1-4 Exclusion Restoration ----------

function _custom_restore_kernel!(fx, fy, fz, Epot, V, E_scalar, vtr,
                                 lji, ljj, ljs, ljin, rx, ry, rz, slot_of, slot_ctx,
                                 box, counts, pf::PF, data, step_data, pf_rc2::T,
                                 ::Val{EM}, ::Val{MULTI_CH}, ::Val{VT}, ::Val{TRI}) where {T,PF,EM,MULTI_CH,VT,TRI}
    DO_E = (EM !== :none); FULL_E = (EM === :full); SCAL_E = (EM === :scalar)
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    Tr = eltype(rx)
    @inbounds begin
        _list_invalid(counts) && return
        n = MULTI_CH ? unsafe_trunc(Int32, length(lji)) : counts[CL_NLJ]
        k > n && return
        (!MULTI_CH && ljin[k] == UInt8(0)) && return
        i = lji[k]; j = ljj[k]
        Lx, Ly, Lz = _box_lengths_T(Tr, box)
        dxr, dyr, dzr = _mic_tri_or_ortho(rx[i] - rx[j], ry[i] - ry[j], rz[i] - rz[j], Lx, Ly, Lz, box, Val(TRI))
        dx = T(dxr); dy = T(dyr); dz = T(dzr)
        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
        (r2 > zero(T) && r2 < pf_rc2) || return
        rinv = _rsqrt_ftz(r2)
        ci = slot_ctx[slot_of[i] + Int32(1)]
        cj = slot_ctx[slot_of[j] + Int32(1)]
        f, en = MULTI_CH ?
                cluster_pair_restore_channels(pf, data, step_data, ci, cj, r2, rinv, ljs[k], Val(DO_E)) :
                cluster_pair_restore(pf, data, step_data, ci, cj, r2, rinv, ljs[k], Val(DO_E))
        if f != zero(T)
            fxp = f * dx; fyp = f * dy; fzp = f * dz
            Definitions.@red fx[i] += fxp; Definitions.@red fy[i] += fyp; Definitions.@red fz[i] += fzp
            Definitions.@red fx[j] -= fxp; Definitions.@red fy[j] -= fyp; Definitions.@red fz[j] -= fzp
            VT && (Definitions.@red vtr[1] += Float64(f) * Float64(r2))
            if FULL_E
                w1 = T(0.5) * fxp * dx; w2 = T(0.5) * fyp * dy; w3 = T(0.5) * fzp * dz
                w4 = T(0.5) * fxp * dy; w5 = T(0.5) * fxp * dz; w6 = T(0.5) * fyp * dz
                Definitions.@red V[i, 1] += w1; Definitions.@red V[i, 2] += w2; Definitions.@red V[i, 3] += w3
                Definitions.@red V[i, 4] += w4; Definitions.@red V[i, 5] += w5; Definitions.@red V[i, 6] += w6
                Definitions.@red V[j, 1] += w1; Definitions.@red V[j, 2] += w2; Definitions.@red V[j, 3] += w3
                Definitions.@red V[j, 4] += w4; Definitions.@red V[j, 5] += w5; Definitions.@red V[j, 6] += w6
            end
        end
        if DO_E && en != zero(T)
            if FULL_E
                h = T(0.5) * en
                Definitions.@red Epot[i] += h; Definitions.@red Epot[j] += h
            elseif SCAL_E
                Definitions.@red E_scalar[1] += Float64(en)
            end
        end
    end
    return
end

# ---------- Custom Pair Launch Wrappers ----------

const _CUSTOM_MR56_OK = Dict{Any,Bool}()

function _launch_custom_pairs!(eng::ClusterPairEngine{T}, lst, rp2::T, trace::Bool,
                               ::Val{EM}, ::Val{PRUNE}; step_data=nothing) where {T,EM,PRUNE}
    L = eng.list
    L.NSmax == 0 && return nothing
    if T === Float32 && L.c_size == Int32(4)
        return _launch_custom_c4_pairs!(eng, lst, Float32(rp2), trace, Val(EM), Val(PRUNE), step_data)
    end
    sciw, cjw, m8w, xidw = lst
    if T === Float32 && EM === :none && !PRUNE && _use_f32_shift_active(eng) && m8w === L.m8w && L.slow_cap > 0 &&
       _custom_split_active(eng)
        return _launch_custom_split!(eng, sciw, cjw, trace, step_data)
    end
    use_posq = _use_f32_shift_active(eng) && !PRUNE
    use_4w = (T === Float32) && use_posq && (EM !== :full)
    nw = use_4w ? 4 : 2; th = nw * 32
    ks = use_4w ? Int(_split_factor_128_interleaved(L.NSmax, 56)) : Int(_split_factor_64(L.NSmax, 64))
    c_arg = (T === Float32 && eng.coulomb) ? _select_f32_coul(eng.coul, eng.coul_tab, eng.dispersion, EM === :none) : eng.coul
    d_arg = (T === Float32 && eng.dispersion) ? _select_f32_disp(eng.disp, eng.disp_tab, EM === :none) : eng.disp
    ranged = PRUNE && L.ranged_outer
    off_arg = ranged ? L.sc_off : sciw; len_arg = ranged ? L.sc_len : sciw
    args = (_slot_forces(eng), eng.Ec, eng.Vc, eng.E_scalar, eng.vtrace,
            L.posq, L.xs, L.ys, L.zs, L.qs, L.s6, eng.pf_slot_ctx,
            off_arg, len_arg, cjw, m8w, xidw, L.masks, L.m8o, L.counts, L.geom,
            eng.pf, eng.pf_data, step_data, eng.pf_rc2, rp2, c_arg, d_arg,
            Val(eng.coulomb), Val(eng.dispersion), Val(eng.lj_excluded),
            Val(EM), Val(trace), Val(use_posq), Val(PRUNE), Val(nw), Val(ranged), Val(L.triclinic))
    if use_4w
        k56 = @cuda launch=false maxregs=56 _cluster_pair_custom_kernel!(args...)
        ok = get!(_CUSTOM_MR56_OK, k56.fun) do; CUDA.memory(k56).local == 0; end
        if ok; k56(args...; threads=th, blocks=(ks, L.NSmax)); return nothing; end
        @cuda threads=th blocks=(ks, L.NSmax) maxregs=64 _cluster_pair_custom_kernel!(args...)
    else
        @cuda threads=th blocks=(ks, L.NSmax) _cluster_pair_custom_kernel!(args...)
    end
    return nothing
end

function _set_f64_custom_kernel!(v, val::Float64)
    @inbounds v[1] = val
    return
end

"""Energy-only custom functor evaluation (OOP MC trials, zero force writes)."""
function enqueue_custom_energy_only!(eng::ClusterPairEngine{T}, E_self::Float64=0.0;
                                     step_data=nothing, geom=eng.list.geom,
                                     posq=eng.list.posq, lst=:live) where {T}
    L = eng.list
    @cuda threads=1 blocks=1 _set_f64_custom_kernel!(eng.E_scalar, E_self)
    L.NSmax == 0 && return nothing
    wl = _unpack_wlist(L, lst)
    if T === Float32 && L.c_size == Int32(4)
        return _launch_custom_c4_energy_only!(eng, eng.E_scalar, posq, geom, wl..., step_data)
    end
    use_posq = _use_f32_shift_active(eng)
    ks = Int(_split_factor_64(L.NSmax, 64))
    c_arg = (T === Float32 && eng.coulomb) ? _select_f32_coul(eng.coul, eng.coul_tab, eng.dispersion, false) : eng.coul
    d_arg = (T === Float32 && eng.dispersion) ? _select_f32_disp(eng.disp, eng.disp_tab, false) : eng.disp
    @cuda threads=SUPER blocks=(ks, L.NSmax) _cluster_pair_custom_scalar_kernel!(
        eng.E_scalar, posq, L.xs, L.ys, L.zs, L.qs, L.s6, eng.pf_slot_ctx,
        wl..., L.masks, L.counts, geom,
        eng.pf, eng.pf_data, step_data, eng.pf_rc2, c_arg, d_arg,
        Val(eng.coulomb), Val(eng.dispersion), Val(eng.lj_excluded), Val(use_posq), Val(L.triclinic))
    return nothing
end

function _enqueue_custom_restore!(eng::ClusterPairEngine{T}, rx, ry, rz, fx, fy, fz, Epot, V,
                                  ::Val{EM}; trace::Bool=false, step_data=nothing) where {T,EM}
    eng.lj_excluded || return nothing
    L = eng.list; pf_rc2 = eng.pf_rc2; ch = eng.pf_channel_ex; vtri = Val(L.triclinic)
    if ch !== nothing && !isempty(ch.pi)
        th, bl = _launch1(length(ch.pi))
        @cuda threads=th blocks=bl _custom_restore_kernel!(
            fx, fy, fz, Epot, V, eng.E_scalar, eng.vtrace,
            ch.pi, ch.pj, ch.scales, L.ljin, rx, ry, rz, L.slot_of, eng.pf_slot_ctx,
            L.geom, L.counts, eng.pf, eng.pf_data, step_data, pf_rc2,
            Val(EM), Val(true), Val(trace), vtri)
    elseif L.npmax > 0 && eng.n_lj_nz > Int32(0)
        th, bl = _launch1(min(L.npmax, max(Int(eng.n_lj_nz), 256)))
        @cuda threads=th blocks=bl _custom_restore_kernel!(
            fx, fy, fz, Epot, V, eng.E_scalar, eng.vtrace,
            L.lji, L.ljj, L.ljs, L.ljin, rx, ry, rz, L.slot_of, eng.pf_slot_ctx,
            L.geom, L.counts, eng.pf, eng.pf_data, step_data, pf_rc2,
            Val(EM), Val(false), Val(trace), vtri)
    end
    return nothing
end
