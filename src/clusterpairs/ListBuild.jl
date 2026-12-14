# =========================
#   Direct Ranged Outer Search, Edge Exclusions, Shift-Code Builder & Top-Level Build
# =========================
# Eliminates `_scan_scio_1block_kernel!` and `_scatter_cjw_to_cjo_kernel!` by writing sorted
# outer-list ranges `(sc_off[S], sc_len[S])` directly into `cjo` (and fused `cjf`/`m8f` when
# `!hasex`), sharing the exact same zero-spill search & exclusion pipeline across `C_8` and `C_4`
# for both orthorhombic and triclinic boxes (`Val(TRI)`).

@inline function _read_bb(idx::Int32, bb, bcx_c, bcy_c, bcz_c, bhx_c, bhy_c, bhz_c, ::Val{PACKED}) where {PACKED}
    @inbounds if PACKED
        v1 = _ldg_v4f32(bb, (idx - Int32(1)) * Int32(2) + Int32(1))
        v2 = _ldg_v4f32(bb, (idx - Int32(1)) * Int32(2) + Int32(2))
        return v1[1], v1[2], v1[3], v1[4], v2[1], v2[2]
    else
        return bcx_c[idx], bcy_c[idx], bcz_c[idx], bhx_c[idx], bhy_c[idx], bhz_c[idx]
    end
end

@inline function _cj_bb_hit(cj::Int32, ci::Int32, same_S::Bool, i_ok::Bool, i_lj::Bool,
                            ix::T, iy::T, iz::T, hix::T, hiy::T, hiz::T,
                            bb_lo, bcx_c, bcy_c, bcz_c, bhx_c, bhy_c, bhz_c, cl_lj_c,
                            hx::T, hy::T, hz::T, Lx::T, Ly::T, Lz::T, box, rl2::T, rl2_E::T, rl2_M::T,
                            vp::Val{PACKED}, vt::Val{TRI}, vr::Val{ROLE}) where {T,PACKED,TRI,ROLE}
    jx, jy, jz, hjx, hjy, hjz = _read_bb(cj, bb_lo, bcx_c, bcy_c, bcz_c, bhx_c, bhy_c, bhz_c, vp)
    if i_ok && !isnan(jx) && (!same_S || (cj >= ci))
        r2_lim = ROLE ? _role_pick_r2(i_lj, (@inbounds cl_lj_c[cj]) != UInt8(0), rl2, rl2_M, rl2_E, vr) : rl2
        return _bbgap2_box(ix, iy, iz, hix, hiy, hiz, jx, jy, jz, hjx, hjy, hjz, hx, hy, hz, Lx, Ly, Lz, box, vt) < r2_lim
    end
    return false
end

@inline function _compute_entry_shift_f(cSx::T, cSy::T, cSz::T, hSx::T, hSy::T, hSz::T,
                                        bx::T, by::T, bz::T, hcx::T, hcy::T, hcz::T,
                                        m::UInt16, ci0_S::Int32, box_len_ok::Bool, box_ok::Bool,
                                        bb_lo, bcx_c, bcy_c, bcz_c, bhx_c, bhy_c, bhz_c,
                                        hx::T, hy::T, hz::T, Lx::T, Ly::T, Lz::T, box,
                                        rlist::T, safe_pad::T, vp::Val{PACKED}, ::Val{TRI}) where {T,PACKED,TRI}
    if TRI
        return _compute_entry_shift_tri(cSx, cSy, cSz, hSx, hSy, hSz, bx, by, bz, hcx, hcy, hcz,
                                        Definitions.triclinic_box_from_geom(box, T), rlist, safe_pad)
    end
    j_ok = (hcx < T(0.35) * Lx) & (hcy < T(0.35) * Ly) & (hcz < T(0.35) * Lz)
    sx = _shift_of(cSx - bx, hx); sy = _shift_of(cSy - by, hy); sz = _shift_of(cSz - bz, hz)
    dcx = abs((cSx - bx) - T(sx) * Lx); dcy = abs((cSy - by) - T(sy) * Ly); dcz = abs((cSz - bz) - T(sz) * Lz)
    safe = box_ok & j_ok & (dcx + hSx + hcx + safe_pad < Lx) & (dcy + hSy + hcy + safe_pad < Ly) & (dcz + hSz + hcz + safe_pad < Lz)
    @inbounds if !safe && box_len_ok && j_ok && (m != UInt16(0))
        lx_m = T(Inf); ux_m = T(-Inf); ly_m = T(Inf); uy_m = T(-Inf); lz_m = T(Inf); uz_m = T(-Inf)
        mu = UInt32(m)
        while mu != UInt32(0)
            k0 = unsafe_trunc(Int32, trailing_zeros(mu)); mu &= mu - UInt32(1)
            ix, iy, iz, hix, hiy, hiz = _read_bb(ci0_S + k0 + Int32(1), bb_lo, bcx_c, bcy_c, bcz_c, bhx_c, bhy_c, bhz_c, vp)
            if !isnan(ix)
                lx_m = min(lx_m, ix - hix); ux_m = max(ux_m, ix + hix)
                ly_m = min(ly_m, iy - hiy); uy_m = max(uy_m, iy + hiy)
                lz_m = min(lz_m, iz - hiz); uz_m = max(uz_m, iz + hiz)
            end
        end
        if lx_m <= ux_m
            cMx = T(0.5) * (lx_m + ux_m); hMx = T(0.5) * (ux_m - lx_m)
            cMy = T(0.5) * (ly_m + uy_m); hMy = T(0.5) * (uy_m - ly_m)
            cMz = T(0.5) * (lz_m + uz_m); hMz = T(0.5) * (uz_m - lz_m)
            sx = _shift_of(cMx - bx, hx); sy = _shift_of(cMy - by, hy); sz = _shift_of(cMz - bz, hz)
            dcx = abs((cMx - bx) - T(sx) * Lx); dcy = abs((cMy - by) - T(sy) * Ly); dcz = abs((cMz - bz) - T(sz) * Lz)
            safe = (hMx < T(0.35) * Lx) & (hMy < T(0.35) * Ly) & (hMz < T(0.35) * Lz) &
                   (dcx + hMx + hcx + safe_pad < Lx) & (dcy + hMy + hcy + safe_pad < Ly) & (dcz + hMz + hcz + safe_pad < Lz)
        end
    end
    return safe ? UInt32((Int32(1) + sx) + Int32(3) * (Int32(1) + sy) + Int32(9) * (Int32(1) + sz)) : UInt32(27)
end

@inline function _emit_outer_entry!(cjo, xido, cjf, m8f, e::Int32, ent::UInt32,
                                    s1x::T, s1y::T, s1z::T, h1x::T, h1y::T, h1z::T,
                                    ci0::Int32, box_len_ok::Bool, box_ok::Bool,
                                    bb_lo, bcx_c, bcy_c, bcz_c, bhx_c, bhy_c, bhz_c,
                                    hx::T, hy::T, hz::T, Lx::T, Ly::T, Lz::T, box,
                                    rlist::T, safe_pad::T,
                                    ::Val{FUSE_CJF}, vp::Val{PACKED}, vt::Val{TRI}, ::Val{C4}) where {T,FUSE_CJF,PACKED,TRI,C4}
    @inbounds begin
        cjo[e] = ent
        xido[e] = Int32(0)
        if FUSE_CJF
            cj = ent >> Int32(9); c = Int32(cj) + Int32(1)
            m = unsafe_trunc(UInt16, ent & UInt32(0xff))
            bx, by, bz, hcx, hcy, hcz = _read_bb(c, bb_lo, bcx_c, bcy_c, bcz_c, bhx_c, bhy_c, bhz_c, vp)
            sh = _compute_entry_shift_f(s1x, s1y, s1z, h1x, h1y, h1z, bx, by, bz, hcx, hcy, hcz,
                                        m, ci0, box_len_ok, box_ok, bb_lo, bcx_c, bcy_c, bcz_c,
                                        bhx_c, bhy_c, bhz_c, hx, hy, hz, Lx, Ly, Lz, box, rlist, safe_pad, vp, vt)
            cjf[e] = (cj << Int32(6)) | (sh << Int32(1))
            if C4
                m8f[e] = unsafe_trunc(UInt8, m)
            else
                _store_u16_aligned!(m8f, e, m | (m << Int32(8)))
            end
        end
    end
    return nothing
end

@inline function _claim_outer_range!(sc_off, sc_len, counts, sh_cnt, err_state, S::Int32, n::Int32, necap::Int32,
                                     ::Val{DIRECT}, ::Val{HAS_ERR}) where {DIRECT,HAS_ERR}
    @inbounds begin
        off = _fetch_add!(pointer(counts, CL_NE), n)
        sh_cnt[1] = off
        if DIRECT
            if off + n <= necap
                sc_off[S] = off; sc_len[S] = n
            else
                sc_off[S] = Int32(0); sc_len[S] = Int32(0)
                counts[CL_ERR] == Int32(0) && (counts[CL_ERR] = CL_ERR_CAPACITY)
                _atomic_max_i32!(pointer(counts, CL_REQ), off + n)
                if HAS_ERR && err_state[_CP_DN_ERROR] == Int64(0)
                    err_state[_CP_DN_ERROR] = _CP_DN_CAPACITY_ERROR
                    err_state[_CP_DN_VALID] = Int64(0)
                end
            end
        else
            sc_len[S] = n; sc_off[S] = off
        end
    end
    return nothing
end

@inline function _scan_col_fallback!(sh_ent, sh_cnt, cnt_slot::Int32, off::Int32, cjo, xido, cjf, m8f,
                                     S::Int32, ci::Int32, ci0::Int32, g::Int32, g_in_warp::Int32, kk0::Int32,
                                     lane::Int32, lmask::UInt32, ncol_s::Int32, nxr::Int32, ncx::Int32, ncy::Int32,
                                     x0::Int32, y0::Int32, col_sc_off_c, i_ok::Bool, i_lj::Bool, s1_lj::Bool,
                                     ix::T, iy::T, iz::T, hix::T, hiy::T, hiz::T, s1x::T, s1y::T, s1z::T, h1x::T, h1y::T, h1z::T,
                                     box_len_ok::Bool, box_ok::Bool, bb_lo, bb_hi, bcx_c, bcy_c, bcz_c, bhx_c, bhy_c, bhz_c,
                                     sbcx_c, sbcy_c, sbcz_c, sbhx_c, sbhy_c, sbhz_c, cl_lj_c, sc_lj_c,
                                     hx::T, hy::T, hz::T, Lx::T, Ly::T, Lz::T, box, rl2::T, rl2_E::T, rl2_M::T, rlist::T, safe_pad::T,
                                     ::Val{EMIT_DIRECT}, vf::Val{FUSE_CJF}, vp::Val{PACKED},
                                     vt::Val{TRI}, vc4::Val{C4}, vr::Val{ROLE}) where {T,EMIT_DIRECT,FUSE_CJF,PACKED,TRI,C4,ROLE}
    @inbounds for k in Int32(0):(ncol_s - Int32(1))
        dy = k ÷ nxr; dx = k % nxr
        cc = mod(x0 + dx, ncx) + ncx * mod(y0 + dy, ncy) + Int32(1)
        lo = col_sc_off_c[cc] + Int32(1); hi = col_sc_off_c[cc + Int32(1)]
        for S2 in max(lo, S):hi
            _owns_sc_pair(S, S2) || continue
            s2x, s2y, s2z, h2x, h2y, h2z = _read_bb(S2, bb_hi, sbcx_c, sbcy_c, sbcz_c, sbhx_c, sbhy_c, sbhz_c, vp)
            sc_r2 = ROLE ? _role_pick_r2(s1_lj, sc_lj_c[S2] != UInt8(0), rl2, rl2_M, rl2_E, vr) : rl2
            _bbgap2_box(s1x, s1y, s1z, h1x, h1y, h1z, s2x, s2y, s2z, h2x, h2y, h2z, hx, hy, hz, Lx, Ly, Lz, box, vt) < sc_r2 || continue
            cj = (S2 - Int32(1)) * Int32(CLUSTER) + g + Int32(1)
            hit = g < Int32(CLUSTER) ? _cj_bb_hit(cj, ci, S2 == S, i_ok, i_lj, ix, iy, iz, hix, hiy, hiz,
                                                  bb_lo, bcx_c, bcy_c, bcz_c, bhx_c, bhy_c, bhz_c, cl_lj_c,
                                                  hx, hy, hz, Lx, Ly, Lz, box, rl2, rl2_E, rl2_M, vp, vt, vr) : false
            m = (vote_ballot_sync(0xffffffff, hit) >> (g_in_warp << Int32(3))) & UInt32(0xff)
            emit = (g < Int32(CLUSTER)) && (kk0 == Int32(0)) && (m != UInt32(0))
            ebal = vote_ballot_sync(0xffffffff, emit)
            if ebal != UInt32(0)
                leader = Int32(trailing_zeros(ebal)); pos0 = Int32(0)
                lane == leader && (pos0 = _fetch_add_blk!(pointer(sh_cnt, cnt_slot), Int32(count_ones(ebal))))
                pos0 = shfl_sync(0xffffffff, pos0, leader + Int32(1))
                if emit
                    pos = pos0 + Int32(count_ones(ebal & lmask))
                    ent = (UInt32(cj - Int32(1)) << Int32(9)) | m
                    if EMIT_DIRECT
                        _emit_outer_entry!(cjo, xido, cjf, m8f, off + pos + Int32(1), ent,
                                           s1x, s1y, s1z, h1x, h1y, h1z, ci0, box_len_ok, box_ok,
                                           bb_lo, bcx_c, bcy_c, bcz_c, bhx_c, bhy_c, bhz_c,
                                           hx, hy, hz, Lx, Ly, Lz, box, rlist, safe_pad, vf, vp, vt, vc4)
                    else
                        pos < Int32(1024) && (sh_ent[pos + Int32(1)] = ent)
                    end
                end
            end
        end
    end
    return nothing
end

# Direct ranged outer search + S2-sorted Phase 2 (128-thread CTA per super-cluster).
@inline function _search_sort_direct_body!(sc_off, sc_len, cjo, xido, cjf, m8f, counts, sc_col, col_sc_off,
                                           ncx::Int32, ncy::Int32, mx::Int32, my::Int32,
                                           bcx, bcy, bcz, bhx, bhy, bhz, sbcx, sbcy, sbcz, sbhx, sbhy, sbhz,
                                           bb_lo, bb_hi, box, rl2::T, rlist::T, safe_pad::T,
                                           necap::Int32, err_state, err_sec::Int64, cl_has_lj, sc_has_lj, rl2_E::T, rl2_M::T,
                                           vd::Val{DIRECT}, vf::Val{FUSE_CJF}, vp::Val{PACKED},
                                           vt::Val{TRI}, vc4::Val{C4}, ve::Val{HAS_ERR}, vr::Val{ROLE}) where {T,DIRECT,FUSE_CJF,PACKED,TRI,C4,HAS_ERR,ROLE}
    S = blockIdx().x
    tid = threadIdx().x - Int32(1); wid = tid >> Int32(5); lane = tid & Int32(31)
    @inbounds begin
        err0 = counts[CL_ERR]
        if HAS_ERR && S == Int32(1) && tid == Int32(0) && err0 == CL_ERR_NONFINITE
            _latch_err_state!(err_state, counts, err_sec)
        end
        if S > counts[CL_NS] || (DIRECT ? (err0 == CL_ERR_NONFINITE) : (err0 != Int32(0)))
            tid == Int32(0) && S <= length(sc_len) && (sc_len[S] = Int32(0); sc_off[S] = Int32(0))
            return
        end
    end

    Lx, Ly, Lz = _box_lengths_T(T, box)
    hx = T(0.5) * Lx; hy = T(0.5) * Ly; hz = T(0.5) * Lz
    si_bb = CuStaticSharedArray(NTuple{6,T}, CLUSTER)
    sh_s2 = CuStaticSharedArray(Int32, 512)
    sh_ent = CuStaticSharedArray(UInt32, 1024)
    sh_cnt = CuStaticSharedArray(Int32, 6)

    bcx_c = CUDA.Const(bcx); bcy_c = CUDA.Const(bcy); bcz_c = CUDA.Const(bcz)
    bhx_c = CUDA.Const(bhx); bhy_c = CUDA.Const(bhy); bhz_c = CUDA.Const(bhz)
    sbcx_c = CUDA.Const(sbcx); sbcy_c = CUDA.Const(sbcy); sbcz_c = CUDA.Const(sbcz)
    sbhx_c = CUDA.Const(sbhx); sbhy_c = CUDA.Const(sbhy); sbhz_c = CUDA.Const(sbhz)
    sc_col_c = CUDA.Const(sc_col); col_sc_off_c = CUDA.Const(col_sc_off)
    cl_lj_c = ROLE ? CUDA.Const(cl_has_lj) : cl_has_lj; sc_lj_c = ROLE ? CUDA.Const(sc_has_lj) : sc_has_lj
    s1_lj_b = ROLE ? (@inbounds sc_lj_c[S]) : UInt8(0xff); s1_lj = s1_lj_b != UInt8(0)
    ci0 = (S - Int32(1)) * Int32(CLUSTER)
    @inbounds begin
        if tid < Int32(CLUSTER)
            si_bb[tid + Int32(1)] = _read_bb(ci0 + tid + Int32(1), bb_lo, bcx_c, bcy_c, bcz_c, bhx_c, bhy_c, bhz_c, vp)
        end
        tid < Int32(2) && (sh_cnt[tid + Int32(1)] = Int32(0))
        c = sc_col_c[S]
        s1x, s1y, s1z, h1x, h1y, h1z = _read_bb(S, bb_hi, sbcx_c, sbcy_c, sbcz_c, sbhx_c, sbhy_c, sbhz_c, vp)
    end
    sync_threads()

    cx = c % ncx; cy = c ÷ ncx
    nxr = min(Int32(2) * mx + Int32(1), ncx); nyr = min(Int32(2) * my + Int32(1), ncy)
    ncol_s = nxr * nyr
    x0 = nxr == ncx ? Int32(0) : cx - mx; y0 = nyr == ncy ? Int32(0) : cy - my
    lmask = (UInt32(1) << lane) - UInt32(1)

    @inbounds begin
        k = wid
        while k < ncol_s
            dy = k ÷ nxr; dx = k % nxr
            cc = mod(x0 + dx, ncx) + ncx * mod(y0 + dy, ncy) + Int32(1)
            lo = col_sc_off_c[cc] + Int32(1); hi = col_sc_off_c[cc + Int32(1)]
            base = max(lo, S)
            while base <= hi
                S2 = base + lane
                ok = (S2 <= hi) && _owns_sc_pair(S, S2)
                if ok
                    s2x, s2y, s2z, h2x, h2y, h2z = _read_bb(S2, bb_hi, sbcx_c, sbcy_c, sbcz_c, sbhx_c, sbhy_c, sbhz_c, vp)
                    sc_r2 = ROLE ? _role_pick_r2(s1_lj, sc_lj_c[S2] != UInt8(0), rl2, rl2_M, rl2_E, vr) : rl2
                    ok = _bbgap2_box(s1x, s1y, s1z, h1x, h1y, h1z, s2x, s2y, s2z, h2x, h2y, h2z, hx, hy, hz, Lx, Ly, Lz, box, vt) < sc_r2
                end
                bal = vote_ballot_sync(0xffffffff, ok)
                if bal != UInt32(0)
                    leader = Int32(trailing_zeros(bal)); pos0 = Int32(0)
                    lane == leader && (pos0 = _fetch_add_blk!(pointer(sh_cnt, 1), Int32(count_ones(bal))))
                    pos0 = shfl_sync(0xffffffff, pos0, leader + Int32(1))
                    if ok
                        pos = pos0 + Int32(count_ones(bal & lmask))
                        pos < Int32(512) && (sh_s2[pos + Int32(1)] = S2)
                    end
                end
                base += Int32(32)
            end
            k += Int32(4)
        end
    end
    sync_threads()

    @inbounds ns2 = sh_cnt[1]
    if ns2 == Int32(0)
        tid == Int32(0) && (@inbounds (sc_len[S] = Int32(0); sc_off[S] = Int32(0)))
        return
    end

    kk0 = tid & Int32(7); g = tid >> Int32(3); g_in_warp = g & Int32(3)
    ci = ci0 + kk0 + Int32(1); i_lj = ROLE ? ((s1_lj_b & (UInt8(1) << kk0)) != UInt8(0)) : true
    @inbounds ix, iy, iz, hix, hiy, hiz = si_bb[kk0 + Int32(1)]
    i_ok = !isnan(ix)
    box_len_ok = (Lx <= T(40) * rlist) & (Ly <= T(40) * rlist) & (Lz <= T(40) * rlist)
    box_ok = box_len_ok & (h1x < T(0.35) * Lx) & (h1y < T(0.35) * Ly) & (h1z < T(0.35) * Lz)

    @inbounds if ns2 <= Int32(128)
        wid == Int32(0) && _smem_bitonic_sort!(sh_s2, ns2, lane, Int32(32), Val(true))
        sync_threads()
        slice = (ns2 + Int32(3)) >> Int32(2)
        s_lo = wid * slice; s_hi = min(ns2, s_lo + slice)
        w_off = wid << Int32(8); n_w = Int32(0); c_end = s_hi << Int32(3); base_c = s_lo << Int32(3)
        while base_c < c_end
            idx = base_c + g_in_warp
            S2 = sh_s2[(idx >> Int32(3)) + Int32(1)]
            cj = (S2 - Int32(1)) * Int32(CLUSTER) + (idx & Int32(7)) + Int32(1)
            hit = _cj_bb_hit(cj, ci, S2 == S, i_ok, i_lj, ix, iy, iz, hix, hiy, hiz,
                             bb_lo, bcx_c, bcy_c, bcz_c, bhx_c, bhy_c, bhz_c, cl_lj_c, hx, hy, hz, Lx, Ly, Lz, box, rl2, rl2_E, rl2_M, vp, vt, vr)
            m = (vote_ballot_sync(0xffffffff, hit) >> (g_in_warp << Int32(3))) & UInt32(0xff)
            emit = (kk0 == Int32(0)) && (m != UInt32(0))
            ebal = vote_ballot_sync(0xffffffff, emit)
            if ebal != UInt32(0)
                emit && (sh_ent[w_off + n_w + Int32(count_ones(ebal & lmask)) + Int32(1)] = (UInt32(cj - Int32(1)) << Int32(9)) | m)
                n_w += Int32(count_ones(ebal))
            end
            base_c += Int32(4)
        end
        lane == Int32(0) && (sh_cnt[Int32(3) + wid] = n_w)
        sync_threads()
        n0 = sh_cnt[3]; n1 = sh_cnt[4]; n2 = sh_cnt[5]; n3 = sh_cnt[6]
        n = n0 + n1 + n2 + n3
        if n == Int32(0)
            tid == Int32(0) && (sc_len[S] = Int32(0); sc_off[S] = Int32(0))
            return
        end
        tid == Int32(0) && _claim_outer_range!(sc_off, sc_len, counts, sh_cnt, err_state, S, n, necap, vd, ve)
        sync_threads()
        off = sh_cnt[1]
        if off + n <= necap
            my_pref = wid == Int32(0) ? Int32(0) : (wid == Int32(1) ? n0 : (wid == Int32(2) ? (n0 + n1) : (n0 + n1 + n2)))
            k_w = lane + Int32(1)
            while k_w <= n_w
                ent = sh_ent[w_off + k_w]
                if DIRECT
                    _emit_outer_entry!(cjo, xido, cjf, m8f, off + my_pref + k_w, ent,
                                       s1x, s1y, s1z, h1x, h1y, h1z, ci0, box_len_ok, box_ok,
                                       bb_lo, bcx_c, bcy_c, bcz_c, bhx_c, bhy_c, bhz_c,
                                       hx, hy, hz, Lx, Ly, Lz, box, rlist, safe_pad, vf, vp, vt, vc4)
                else
                    cjo[off + my_pref + k_w] = ent
                end
                k_w += Int32(32)
            end
        end
        return
    end

    @inbounds if ns2 <= Int32(512)
        total_cj = ns2 << Int32(3); idx = g
        while idx < total_cj
            S2 = sh_s2[(idx >> Int32(3)) + Int32(1)]
            cj = (S2 - Int32(1)) * Int32(CLUSTER) + (idx & Int32(7)) + Int32(1)
            hit = _cj_bb_hit(cj, ci, S2 == S, i_ok, i_lj, ix, iy, iz, hix, hiy, hiz,
                             bb_lo, bcx_c, bcy_c, bcz_c, bhx_c, bhy_c, bhz_c, cl_lj_c, hx, hy, hz, Lx, Ly, Lz, box, rl2, rl2_E, rl2_M, vp, vt, vr)
            m = (vote_ballot_sync(0xffffffff, hit) >> (g_in_warp << Int32(3))) & UInt32(0xff)
            emit = (kk0 == Int32(0)) && (m != UInt32(0))
            ebal = vote_ballot_sync(0xffffffff, emit)
            if ebal != UInt32(0)
                leader = Int32(trailing_zeros(ebal)); pos0 = Int32(0)
                lane == leader && (pos0 = _fetch_add_blk!(pointer(sh_cnt, 2), Int32(count_ones(ebal))))
                pos0 = shfl_sync(0xffffffff, pos0, leader + Int32(1))
                if emit
                    pos = pos0 + Int32(count_ones(ebal & lmask))
                    pos < Int32(1024) && (sh_ent[pos + Int32(1)] = (UInt32(cj - Int32(1)) << Int32(9)) | m)
                end
            end
            idx += Int32(16)
        end
    else
        _scan_col_fallback!(sh_ent, sh_cnt, Int32(2), Int32(0), cjo, xido, cjf, m8f,
                            S, ci, ci0, g, g_in_warp, kk0, lane, lmask, ncol_s, nxr, ncx, ncy, x0, y0, col_sc_off_c,
                            i_ok, i_lj, s1_lj, ix, iy, iz, hix, hiy, hiz, s1x, s1y, s1z, h1x, h1y, h1z, box_len_ok, box_ok,
                            bb_lo, bb_hi, bcx_c, bcy_c, bcz_c, bhx_c, bhy_c, bhz_c, sbcx_c, sbcy_c, sbcz_c, sbhx_c, sbhy_c, sbhz_c,
                            cl_lj_c, sc_lj_c, hx, hy, hz, Lx, Ly, Lz, box, rl2, rl2_E, rl2_M, rlist, safe_pad, Val(false), vf, vp, vt, vc4, vr)
    end
    sync_threads()

    @inbounds n = sh_cnt[2]
    if n == Int32(0)
        tid == Int32(0) && (@inbounds (sc_len[S] = Int32(0); sc_off[S] = Int32(0)))
        return
    end
    if n > Int32(1024)
        @inbounds if tid == Int32(0)
            counts[CL_UNSORTED] = Int32(1)
            if DIRECT
                sh_cnt[3] = Int32(0)
                _claim_outer_range!(sc_off, sc_len, counts, sh_cnt, err_state, S, n, necap, Val(true), ve)
            else
                sc_len[S] = n; sc_off[S] = Int32(-1)
            end
        end
        sync_threads()
        (!DIRECT || (@inbounds sh_cnt[1]) + n > necap) && return
        _scan_col_fallback!(sh_ent, sh_cnt, Int32(3), (@inbounds sh_cnt[1]), cjo, xido, cjf, m8f,
                            S, ci, ci0, g, g_in_warp, kk0, lane, lmask, ncol_s, nxr, ncx, ncy, x0, y0, col_sc_off_c,
                            i_ok, i_lj, s1_lj, ix, iy, iz, hix, hiy, hiz, s1x, s1y, s1z, h1x, h1y, h1z, box_len_ok, box_ok,
                            bb_lo, bb_hi, bcx_c, bcy_c, bcz_c, bhx_c, bhy_c, bhz_c, sbcx_c, sbcy_c, sbcz_c, sbhx_c, sbhy_c, sbhz_c,
                            cl_lj_c, sc_lj_c, hx, hy, hz, Lx, Ly, Lz, box, rl2, rl2_E, rl2_M, rlist, safe_pad, Val(true), vf, vp, vt, vc4, vr)
        return
    end

    @inbounds begin
        _smem_bitonic_sort!(sh_ent, n, tid, Int32(128), Val(false))
        tid == Int32(0) && _claim_outer_range!(sc_off, sc_len, counts, sh_cnt, err_state, S, n, necap, vd, ve)
        sync_threads()
        off = sh_cnt[1]
        if off + n <= necap
            k = tid + Int32(1)
            while k <= n
                ent = sh_ent[k]
                if DIRECT
                    _emit_outer_entry!(cjo, xido, cjf, m8f, off + k, ent,
                                       s1x, s1y, s1z, h1x, h1y, h1z, ci0, box_len_ok, box_ok,
                                       bb_lo, bcx_c, bcy_c, bcz_c, bhx_c, bhy_c, bhz_c,
                                       hx, hy, hz, Lx, Ly, Lz, box, rlist, safe_pad, vf, vp, vt, vc4)
                else
                    cjo[off + k] = ent
                end
                k += Int32(128)
            end
        end
    end
    return
end

function _search_sort_direct_kernel!(sc_off, sc_len, cjo, xido, cjf, m8f, counts, sc_col, col_sc_off,
                                     ncx::Int32, ncy::Int32, mx::Int32, my::Int32, bcx, bcy, bcz, bhx, bhy, bhz,
                                     sbcx, sbcy, sbcz, sbhx, sbhy, sbhz, bb_lo, bb_hi, box, rl2::T, rlist::T, safe_pad::T,
                                     necap::Int32, err_state, err_sec::Int64, vf::Val{FUSE_CJF}, vp::Val{PACKED},
                                     vt::Val{TRI}, vc4::Val{C4}, ve::Val{HAS_ERR}) where {T,FUSE_CJF,PACKED,TRI,C4,HAS_ERR}
    _search_sort_direct_body!(sc_off, sc_len, cjo, xido, cjf, m8f, counts, sc_col, col_sc_off,
                              ncx, ncy, mx, my, bcx, bcy, bcz, bhx, bhy, bhz, sbcx, sbcy, sbcz, sbhx, sbhy, sbhz,
                              bb_lo, bb_hi, box, rl2, rlist, safe_pad, necap, err_state, err_sec, counts, counts, rl2, rl2,
                              Val(true), vf, vp, vt, vc4, ve, Val(false))
    return
end

function _search_sort_direct_kernel!(sc_off, sc_len, cjo, xido, cjf, m8f, counts, sc_col, col_sc_off,
                                     ncx::Int32, ncy::Int32, mx::Int32, my::Int32, bcx, bcy, bcz, bhx, bhy, bhz,
                                     sbcx, sbcy, sbcz, sbhx, sbhy, sbhz, bb_lo, bb_hi, box, rl2::T, rlist::T, safe_pad::T,
                                     necap::Int32, err_state, err_sec::Int64, cl_has_lj, sc_has_lj, rl2_E::T, rl2_M::T,
                                     vf::Val{FUSE_CJF}, vp::Val{PACKED}, vt::Val{TRI}, vc4::Val{C4},
                                     ve::Val{HAS_ERR}, vr::Val{ROLE}) where {T,FUSE_CJF,PACKED,TRI,C4,HAS_ERR,ROLE}
    _search_sort_direct_body!(sc_off, sc_len, cjo, xido, cjf, m8f, counts, sc_col, col_sc_off,
                              ncx, ncy, mx, my, bcx, bcy, bcz, bhx, bhy, bhz, sbcx, sbcy, sbcz, sbhx, sbhy, sbhz,
                              bb_lo, bb_hi, box, rl2, rlist, safe_pad, necap, err_state, err_sec, cl_has_lj, sc_has_lj, rl2_E, rl2_M,
                              Val(true), vf, vp, vt, vc4, ve, vr)
    return
end

# Legacy signature kept for existing PTX-spill & unit tests (`test_w3_fast_prune_gpu.jl`).
function _search_sort_1pass_kernel!(cntc, sciw, cjw, counts, sc_col, col_sc_off, ncx::Int32, ncy::Int32, mx::Int32, my::Int32,
                                    bcx, bcy, bcz, bhx, bhy, bhz, sbcx, sbcy, sbcz, sbhx, sbhy, sbhz, bb_lo, bb_hi, box,
                                    rl2::T, necap::Int32, vpack::Val{PACKED}) where {T,PACKED}
    _search_sort_direct_body!(sciw, cntc, cjw, cntc, cjw, cjw, counts, sc_col, col_sc_off,
                              ncx, ncy, mx, my, bcx, bcy, bcz, bhx, bhy, bhz, sbcx, sbcy, sbcz, sbhx, sbhy, sbhz,
                              bb_lo, bb_hi, box, rl2, zero(T), zero(T), necap, counts, Int64(0), counts, counts, rl2, rl2,
                              Val(false), Val(false), vpack, Val(false), Val(false), Val(false), Val(false))
    return
end

# ---------- Ranged 2-pass exclusions (shared C_8 & C_4, fused static_ok validation) ----------

function _excl_pass1_ranged_kernel!(xido, ex_i, ex_e, cjf, counts, exo, exj, slot_of, sc_off, sc_len, cjo,
                                    ::Val{C4}) where {C4}
    M = Int32(length(exj)); N = Int32(length(slot_of))
    @inbounds (counts[CL_ERR] != Int32(0) || M <= Int32(0)) && return
    tid = threadIdx().x - Int32(1); lane = tid & Int32(31)
    warp_p0 = (blockIdx().x - Int32(1)) * blockDim().x + (tid & ~Int32(31)) + Int32(1)
    warp_p0 > M && return
    p = warp_p0 + lane
    exo_c = CUDA.Const(exo); exj_c = CUDA.Const(exj); slot_c = CUDA.Const(slot_of)
    off_c = CUDA.Const(sc_off); len_c = CUDA.Const(sc_len); cjo_c = CUDA.Const(cjo)
    i_lo = shfl_sync(0xffffffff, lane == Int32(0) ? _find_csr_row(exo_c, warp_p0, Int32(1), N) : Int32(1), Int32(1))
    i_hi = shfl_sync(0xffffffff, lane == Int32(1) ? _find_csr_row(exo_c, min(warp_p0 + Int32(31), M), Int32(1), N) : Int32(1), Int32(2))
    @inbounds sorted = counts[CL_UNSORTED] == Int32(0)
    e = Int32(-1); won = false
    @inbounds if p <= M
        i = (i_lo == i_hi) ? i_lo : _find_csr_row(exo_c, p, i_lo, i_hi)
        j = exj_c[p]; si = slot_c[i]; sj = slot_c[j]
        if (C4 ? _owns_slot_pair_c4(si, sj) : _owns_slot_pair(si, sj))
            sh_c = C4 ? Int32(2) : Int32(3)
            ci = si >> sh_c; cj = sj >> sh_c; S = ci >> Int32(3); k = ci & Int32(7)
            lo = off_c[S + Int32(1)] + Int32(1); hi = lo + len_c[S + Int32(1)] - Int32(1)
            e = lo <= hi ? _lookup_outer_entry(cjo_c, lo, hi, cj, k, (cj >> Int32(3)) == S, sorted) : Int32(-1)
            ex_i[p] = i; ex_e[p] = e > Int32(0) ? e : Int32(0)
            if e > Int32(0) && xido[e] == Int32(0)
                won = _atomic_cas_i32!(pointer(xido, e), Int32(0), Int32(-1)) == Int32(0)
            end
        else
            ex_e[p] = Int32(-1)
        end
    end
    id = _warp_claim_idx(counts, Int32(CL_NX), won, lane, (UInt32(1) << lane) - UInt32(1))
    @inbounds if won
        xido[e] = id
        cjf[e] |= UInt32(1)
    end
    return
end

function _zero_allocated_masks_ranged_kernel!(masks, counts, static_ok, err_state, err_sec::Int64,
                                              ::Val{HAS_S14}, ::Val{HAS_ERR}) where {HAS_S14,HAS_ERR}
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    @inbounds begin
        err = counts[CL_ERR]
        HAS_ERR && idx == Int32(1) && err != Int32(0) && _latch_err_state!(err_state, counts, err_sec)
        HAS_S14 && idx == Int32(1) && (static_ok[1] = err == Int32(0) ? Int32(1) : Int32(0))
        err != Int32(0) && return
        idx <= counts[CL_NX] * Int32(CLUSTER) && (masks[idx] = zero(eltype(masks)))
    end
    return
end

function _excl_pass2_ranged_kernel!(masks, cjo, xido, counts, pi, pj, pc, lji, ljj, ljs, ljin,
                                    ex_i, ex_e, exj, exs, exlj, slot_of, static_ok,
                                    ::Val{HASLJ}, ::Val{DISP}, ::Val{COUL},
                                    ::Val{C4}, ::Val{HAS_S14}) where {HASLJ,DISP,COUL,C4,HAS_S14}
    M = Int32(length(exj))
    @inbounds (counts[CL_ERR] != Int32(0) || M <= Int32(0)) && return
    tid = threadIdx().x - Int32(1); lane = tid & Int32(31)
    warp_p0 = (blockIdx().x - Int32(1)) * blockDim().x + (tid & ~Int32(31)) + Int32(1)
    warp_p0 > M && return
    p = warp_p0 + lane
    ex_i_c = CUDA.Const(ex_i); ex_e_c = CUDA.Const(ex_e)
    exj_c = CUDA.Const(exj); exs_c = CUDA.Const(exs); exlj_c = CUDA.Const(exlj)
    slot_c = CUDA.Const(slot_of); xido_c = CUDA.Const(xido)
    T = eltype(pc)
    need_coul = false; need_lj = false; s14_bad = false
    i = Int32(0); j = Int32(0); c_val = zero(T); lj_val = zero(T); lj_in_flag = UInt8(0)
    @inbounds if p <= M
        e = ex_e_c[p]
        if e >= Int32(0)
            i = ex_i_c[p]; j = exj_c[p]; s = exs_c[p]
            if e > Int32(0)
                _atomic_or_u32!(pointer(cjo, e), UInt32(1) << Int32(8))
                si = slot_c[i]; sj = slot_c[j]
                if C4
                    k = (si >> Int32(2)) & Int32(7)
                    idx16 = (xido_c[e] - Int32(1)) * Int32(8) + k + Int32(1)
                    w32_idx = ((idx16 - Int32(1)) & ~Int32(1)) + Int32(1)
                    sh16 = ((idx16 - Int32(1)) & Int32(1)) << Int32(4)
                    bit32 = UInt32(1) << (sh16 + (si & Int32(3)) * Int32(4) + (sj & Int32(3)))
                    _atomic_or_u32!(reinterpret(Core.LLVMPtr{UInt32,1}, pointer(masks, w32_idx)), bit32)
                else
                    k = (si >> Int32(3)) & Int32(7)
                    bit = UInt64(1) << ((si & Int32(7)) * Int32(8) + (sj & Int32(7)))
                    _atomic_or_u64!(pointer(masks, (xido_c[e] - Int32(1)) * Int32(8) + k + Int32(1)), bit)
                end
                if COUL && s != zero(T)
                    need_coul = true; c_val = s
                    HAS_S14 && !(s > zero(T)) && (s14_bad = true)
                end
                if HASLJ
                    slj = exlj_c[p]
                    slj != zero(T) && (need_lj = true; lj_val = slj; lj_in_flag = UInt8(1))
                end
            else
                if COUL
                    HAS_S14 && (s14_bad = true)
                    s != one(T) && (need_coul = true; c_val = s - one(T))
                end
                if HASLJ
                    slj = exlj_c[p]
                    HAS_S14 && (slj != zero(T) || DISP) && (s14_bad = true)
                    DISP && slj != one(T) && (need_lj = true; lj_val = slj; lj_in_flag = UInt8(0))
                end
            end
        end
    end
    HAS_S14 && vote_any_sync(0xffffffff, s14_bad) && lane == Int32(0) && (@inbounds static_ok[1] = Int32(0))
    lmask = (UInt32(1) << lane) - UInt32(1)
    if COUL
        idx = _warp_claim_idx(counts, Int32(CL_NP), need_coul, lane, lmask)
        need_coul && (@inbounds (pi[idx] = i; pj[idx] = j; pc[idx] = c_val))
    end
    if HASLJ
        idx = _warp_claim_idx(counts, Int32(CL_NLJ), need_lj, lane, lmask)
        need_lj && (@inbounds (lji[idx] = i; ljj[idx] = j; ljs[idx] = lj_val; ljin[idx] = lj_in_flag))
    end
    return
end

# ---------- build! launchers ----------

function _build_search_excl_cjf!(L::ClusterPairList{T}, rx, ry, rz, exo, exj, exs, exlj,
                                 disp::Bool, coul::Bool, safe_pad::T, save_ref::Bool;
                                 dual_roles=nothing, static_ok=nothing, err_state=nothing, err_sec::Int64=Int64(0)) where {T}
    N = L.N; g = L.geom; c = L.counts; rl2 = L.rlist^2
    is_c4 = L.c_size == Int32(4); packed = (T === Float32)
    hasex = exo !== nothing && L.npmax > 0 && length(exj) > 0
    has_err = err_state !== nothing; err_arg = has_err ? err_state : c
    vpack = packed ? Val(true) : Val(false); vtri = L.triclinic ? Val(true) : Val(false)
    vc4 = is_c4 ? Val(true) : Val(false); verr = has_err ? Val(true) : Val(false)
    bargs = (c, L.sc_col, L.col_sc_off, L.ncx, L.ncy, L.mx, L.my,
             L.bcx, L.bcy, L.bcz, L.bhx, L.bhy, L.bhz, L.sbcx, L.sbcy, L.sbcz, L.sbhx, L.sbhy, L.sbhz)
    # Always fuse CJF/m8f + xido=0 in search -> completely eliminates `_build_cjf_ranged_kernel!`!
    if dual_roles !== nothing && dual_roles.active
        @cuda threads=128 blocks=L.NSmax _search_sort_direct_kernel!(
            L.sc_off, L.sc_len, L.cjo, L.xido, L.cjf, L.m8f, bargs..., L.bb_lo, L.bb_hi, g,
            T(dual_roles.rl2_L), L.rlist, safe_pad, Int32(L.necap), err_arg, err_sec,
            L.cluster_has_lj, L.sc_has_lj, T(dual_roles.rl2_E), T(dual_roles.rl2_M),
            Val(true), vpack, vtri, vc4, verr, Val(true))
    else
        @cuda threads=128 blocks=L.NSmax _search_sort_direct_kernel!(
            L.sc_off, L.sc_len, L.cjo, L.xido, L.cjf, L.m8f, bargs..., L.bb_lo, L.bb_hi, g,
            rl2, L.rlist, safe_pad, Int32(L.necap), err_arg, err_sec, Val(true), vpack, vtri, vc4, verr)
    end
    L.ranged_outer = true
    if hasex
        haslj = exlj !== nothing; exlj_arg = haslj ? exlj : exs
        has_s14 = static_ok !== nothing; s14_arg = has_s14 ? static_ok : c
        tm, bm = _launch1(CLUSTER * L.nexcap)
        masks_buf = is_c4 ? L.masks16 : L.masks
        use_flat = _ensure_undirected_exclusions!(L, exo, exj, exs, exlj)
        if use_flat
            tx, bx = _launch1(length(L.ex_u))
            @cuda threads=tx blocks=bx _excl_pass1_flat_kernel!(
                L.xido, L.ex_e, L.cjf, c, L.ex_u, L.ex_v, L.slot_of, L.sc_off, L.sc_len, L.cjo, vc4)
            @cuda threads=tm blocks=bm _zero_allocated_masks_ranged_kernel!(
                masks_buf, c, s14_arg, err_arg, err_sec, Val(has_s14), verr)
            @cuda threads=tx blocks=bx _excl_pass2_flat_kernel!(
                masks_buf, L.cjo, L.xido, c, L.pi, L.pj, L.pc, L.lji, L.ljj, L.ljs, L.ljin,
                L.ex_e, L.ex_u, L.ex_v, L.ex_s, haslj ? L.ex_lj : L.ex_s, L.slot_of, s14_arg,
                Val(haslj), Val(disp), Val(coul), vc4, Val(has_s14))
        else
            tx, bx = _launch1(length(exj))
            @cuda threads=tx blocks=bx _excl_pass1_ranged_kernel!(
                L.xido, L.ex_i, L.ex_e, L.cjf, c, exo, exj, L.slot_of, L.sc_off, L.sc_len, L.cjo, vc4)
            @cuda threads=tm blocks=bm _zero_allocated_masks_ranged_kernel!(
                masks_buf, c, s14_arg, err_arg, err_sec, Val(has_s14), verr)
            @cuda threads=tx blocks=bx _excl_pass2_ranged_kernel!(
                masks_buf, L.cjo, L.xido, c, L.pi, L.pj, L.pc, L.lji, L.ljj, L.ljs, L.ljin,
                L.ex_i, L.ex_e, exj, exs, exlj_arg, L.slot_of, s14_arg,
                Val(haslj), Val(disp), Val(coul), vc4, Val(has_s14))
        end
    end
    L.prune_pending = true
    save_ref && _copy_coords3!(L.rx0, L.ry0, L.rz0, rx, ry, rz)
    return nothing
end

function _launch_cluster_assign!(L::ClusterPairList{T}, rx, ry, rz, typ_arg, has_lj_arg,
                                 vpack::Val{PACKED}, vseg::Val{SEG_ZLJ};
                                 fuse_static::Bool=false, q_arg=L.qs, s6t_arg=L.dummy, s12t_arg=L.dummy,
                                 typ_map_arg=L.perm, charged::Bool=false, sep::Bool=false,
                                 mix::Bool=false, disptab::Bool=false, mask_zlj::Bool=false,
                                 write_ts8::Bool=false, role_sort::Bool=false,
                                 role_meta::Bool=false, role_of_type_arg=L.cl_active) where {T,PACKED,SEG_ZLJ}
    has_anc = length(L.anchor) == L.N; anc_arg = has_anc ? L.anchor : L.perm
    vtri = L.triclinic ? Val(true) : Val(false)
    if L.c_size == Int32(4)
        _launch_cluster_assign_c4!(L, rx, ry, rz, typ_arg, has_lj_arg, anc_arg, Val(has_anc), vseg, vtri,
                                   Val(fuse_static), q_arg, s6t_arg, s12t_arg, typ_map_arg,
                                   Val(charged), Val(sep), Val(mix), Val(disptab), Val(mask_zlj), Val(write_ts8))
    elseif role_meta
        @cuda threads=SUPER blocks=L.NSmax _cluster_assign_pack_bbox_order_kernel!(
            L.perm, L.slot_of, L.occ, L.xs, L.ys, L.zs, L.posq, L.qs, L.ts, L.ts8, L.s6, L.s12,
            L.bcx, L.bcy, L.bcz, L.bhx, L.bhy, L.bhz, L.bcx_f, L.bcy_f, L.bcz_f,
            L.sbcx, L.sbcy, L.sbcz, L.sbhx, L.sbhy, L.sbhz, L.bb_lo, L.bb_hi, L.order,
            L.border, L.sc_first, L.sc_n, L.counts, rx, ry, rz,
            q_arg, typ_arg, s6t_arg, s12t_arg, typ_map_arg, has_lj_arg, anc_arg, L.geom,
            vpack, vseg, Val(has_anc), vtri, Val(fuse_static), Val(charged), Val(sep), Val(mix),
            Val(disptab), Val(mask_zlj), Val(write_ts8), Val(role_sort),
            L.cluster_has_lj, L.sc_has_lj, L.slot_role, role_of_type_arg, Val(true))
    else
        @cuda threads=SUPER blocks=L.NSmax _cluster_assign_pack_bbox_order_kernel!(
            L.perm, L.slot_of, L.occ, L.xs, L.ys, L.zs, L.posq, L.qs, L.ts, L.ts8, L.s6, L.s12,
            L.bcx, L.bcy, L.bcz, L.bhx, L.bhy, L.bhz, L.bcx_f, L.bcy_f, L.bcz_f,
            L.sbcx, L.sbcy, L.sbcz, L.sbhx, L.sbhy, L.sbhz, L.bb_lo, L.bb_hi, L.order,
            L.border, L.sc_first, L.sc_n, L.counts, rx, ry, rz,
            q_arg, typ_arg, s6t_arg, s12t_arg, typ_map_arg, has_lj_arg, anc_arg, L.geom,
            vpack, vseg, Val(has_anc), vtri, Val(fuse_static), Val(charged), Val(sep), Val(mix),
            Val(disptab), Val(mask_zlj), Val(write_ts8), Val(role_sort))
    end
    return nothing
end

function build!(L::ClusterPairList{T}, rx, ry, rz; exo=nothing, exj=nothing, exs=nothing,
                exlj=nothing, disp::Bool=false, coul::Bool=true, safe_pad::T=T(1.15) * L.rlist,
                typ=nothing, has_lj_t=nothing, seg_zlj::Bool=false, save_ref::Bool=true,
                fuse_static::Bool=false, q=nothing, s6t=nothing, s12t=nothing, typ_map=nothing,
                charged::Bool=false, sep::Bool=false, mix::Bool=false, disptab::Bool=false,
                mask_zlj::Bool=false, write_ts8::Bool=false, role_sort::Bool=false,
                dual_roles=nothing, role_of_type=nothing,
                static_ok=nothing, err_state=nothing, err_sec::Int64=Int64(0)) where {T}
    _build_bin_and_cols!(L, rx, ry, rz; err_state)
    vpack = T === Float32 ? Val(true) : Val(false)
    do_seg = seg_zlj && typ !== nothing && has_lj_t !== nothing
    do_rs = role_sort && typ !== nothing && has_lj_t !== nothing && L.c_size == Int32(8)
    do_rm = dual_roles !== nothing && dual_roles.active && typ !== nothing && has_lj_t !== nothing && role_of_type !== nothing
    do_rm_c8 = do_rm && L.c_size == Int32(8)
    t_arg = (do_seg || do_rs || do_rm_c8 || fuse_static) ? (typ !== nothing ? typ : L.ones) : L.perm
    hlj_arg = (do_seg || do_rs || do_rm_c8) ? has_lj_t : L.perm
    q_arg = (fuse_static && q !== nothing) ? q : L.qs
    s6_arg = (fuse_static && s6t !== nothing) ? s6t : L.dummy
    s12_arg = (fuse_static && s12t !== nothing) ? s12t : L.dummy
    tm_arg = (fuse_static && typ_map !== nothing) ? typ_map : L.perm
    _launch_cluster_assign!(L, rx, ry, rz, t_arg, hlj_arg, vpack, Val(do_seg);
                            fuse_static, q_arg, s6t_arg=s6_arg, s12t_arg=s12_arg, typ_map_arg=tm_arg,
                            charged, sep, mix, disptab, mask_zlj, write_ts8, role_sort=do_rs,
                            role_meta=do_rm_c8, role_of_type_arg=(do_rm_c8 ? role_of_type : L.cl_active))
    if do_rm && !do_rm_c8
        _update_cluster_lj_meta!(L, typ, has_lj_t, role_of_type)
    end
    _build_search_excl_cjf!(L, rx, ry, rz, exo, exj, exs, exlj, disp, coul, safe_pad, save_ref;
                            dual_roles, static_ok, err_state, err_sec)
    return L
end
