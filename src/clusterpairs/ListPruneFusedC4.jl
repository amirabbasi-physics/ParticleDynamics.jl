# =========================
#   1-Pass Fused C_4 Prune+Compact+Split
# =========================

# ---------- 1-Pass Fused C_4 Prune + Compact + Slow-Tile Split (`NS × 128`, 2 lanes/entry) ----------

@inline function _drain_slow_fused_c4!(s_cjw, s_m8w, s_m8wf, s_xid, m8o, sh_ctl, slow_e, nslow::Int32,
                                       e0::Int32, eb::Int32, S::Int32, use_smem::Bool,
                                       slow_tiles, slow_cap::Int32, counts, err_state, err_sec::Int64,
                                       self_fl::UInt32, si_posq, ssh, posq, cjf_c, m8f, xid_c, masks16_c,
                                       smeta, ci0::Int32, wid::Int32, lane::Int32, box,
                                       vt::Val{TRI}, ::Val{DO_SPLIT}, ve::Val{HAS_ERR}, vns::Val{NSLOW_IDX}) where {TRI,DO_SPLIT,HAS_ERR,NSLOW_IDX}
    ti = lane & Int32(3); tj = (lane >> Int32(2)) & Int32(3); active16 = lane < Int32(16)
    @inbounds begin
        rp2_s = smeta[4]; ovf = nslow > Int32(256)
        q = ovf ? (e0 + Int32(1) + wid) : (wid + Int32(1)); qlim = ovf ? eb : nslow
        while q <= qlim
            e_s = ovf ? q : slow_e[q]; ent_s = cjf_c[e_s]
            cj_s = Int32(ent_s >> Int32(6)); sh_s = Int32((ent_s >> Int32(1)) & UInt32(31))
            m8_s = UInt32(m8f[e_s]); is_diag_s = (cj_s >> Int32(3)) == S
            diag_fast_s = is_diag_s & (sh_s == Int32(13)) & (((self_fl >> (cj_s & Int32(7))) & UInt32(1)) != UInt32(0))
            sm = UInt32(0); cj_em = Int32(0); sh_em = Int32(0); hasx_em = false; xb_em = Int32(0)
            if !ovf || ((m8_s != UInt32(0)) & ((sh_s >= Int32(27)) | (is_diag_s & !diag_fast_s)))
                hasx_s = (ent_s & UInt32(1)) != UInt32(0); use_shift = sh_s < Int32(27)
                sx = -smeta[1]; sy = -smeta[2]; sz = -smeta[3]
                if use_shift; shv = _lds_v4f32(ssh, sh_s + Int32(1)); sx = shv[1]; sy = shv[2]; sz = shv[3]; end
                xid_s = hasx_s ? xid_c[e_s] : Int32(0); xb_s = hasx_s ? (xid_s - Int32(1)) * Int32(8) : Int32(0)
                jp = _ldg_v4f32(posq, cj_s * Int32(4) + tj + Int32(1))
                xj = jp[1] + sx; yj = jp[2] + sy; zj = jp[3] + sz
                mw = UInt32(0); mc = m8_s
                while mc != UInt32(0)
                    kk = unsafe_trunc(Int32, trailing_zeros(mc)); mc &= mc - UInt32(1)
                    ip = _lds_v4f32(si_posq, kk * Int32(4) + ti + Int32(1))
                    dx = ip[1] - xj; dy = ip[2] - yj; dz = ip[3] - zj
                    if !use_shift
                        b4 = _lds_v4f32(ssh, Int32(28))
                        dx, dy, dz = _mic_tri_or_ortho(dx, dy, dz, b4[1], b4[2], b4[3], box, vt)
                    end
                    r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                    ok = active16 & ((cj_s != ci0 + kk) | (tj > ti)) & (r2 < Inf32)
                    ex = hasx_s ? (((masks16_c[xb_s + kk + Int32(1)] >> (ti * Int32(4) + tj)) & UInt16(1)) != UInt16(0)) : false
                    vote_any_sync(0xffffffff, ok & ((r2 < rp2_s) | ex)) && (mw |= UInt32(1) << kk)
                end
                if lane == Int32(0)
                    if use_smem
                        if mw != UInt32(0)
                            spos = _fetch_add_blk!(pointer(sh_ctl, 5), Int32(1)) + Int32(1)
                            s_cjw[spos] = ent_s; s_m8w[spos] = unsafe_trunc(UInt8, mw); s_xid[spos] = xid_s
                            if DO_SPLIT
                                mf, sm, cj_em, sh_em, hasx_em = _split_c4_slow_mask(ent_s, mw, S, xb_s, masks16_c)
                                s_m8wf[spos] = unsafe_trunc(UInt8, mf); xb_em = xb_s
                            end
                        end
                    else
                        m8o[e_s] = unsafe_trunc(UInt8, mw)
                        mw != UInt32(0) && _fetch_add_blk!(pointer(sh_ctl, 5), Int32(1))
                    end
                end
            end
            use_smem && DO_SPLIT && _emit_slow_tiles_c4_warp_idx!(slow_tiles, slow_cap, counts, masks16_c,
                                                                  err_state, err_sec, S, lane, sm, cj_em, sh_em, hasx_em, xb_em, ve, vns)
            q += (blockDim().x >> Int32(5))
        end
    end
    return nothing
end

function _prune_compact_split_c4_kernel!(scw_off, scw_len, cjw, m8w, m8w_fast, xidw, slow_tiles, slow_cap::Int32,
                                         m8o, posq, bb_lo, bb_hi, sc_off, sc_len, cjf, m8f, xid, masks16, counts,
                                         box, rp::Float32, necap::Int32, err_state, err_sec::Int64, cond_flag, cond_idx::Int32,
                                         ::Val{DO_SPLIT}, vt::Val{TRI}, ve::Val{HAS_ERR},
                                         ::Val{NW_IDX}, vns::Val{NSLOW_IDX}) where {DO_SPLIT,TRI,HAS_ERR,NW_IDX,NSLOW_IDX}
    _cond_skip(cond_flag, cond_idx) && return
    S = blockIdx().x - Int32(1)
    tid = threadIdx().x - Int32(1); wid = tid >> Int32(5); lane = tid & Int32(31)
    @inbounds begin
        HAS_ERR && S == Int32(0) && tid == Int32(0) && counts[CL_ERR] != Int32(0) && _latch_err_state!(err_state, counts, err_sec)
        (S >= counts[CL_NS] || _list_invalid_or_promote!(counts)) && return
    end

    si_posq = CuStaticSharedArray(UInt128, SUPER_C4); ssh = CuStaticSharedArray(UInt128, 28)
    s_ilo = CuStaticSharedArray(UInt128, 8); s_ihi = CuStaticSharedArray(UInt128, 8)
    slow_e = CuStaticSharedArray(Int32, 256); smeta = CuStaticSharedArray(Float32, 7); sh_ctl = CuStaticSharedArray(Int32, 8)
    s_cjw = CuStaticSharedArray(UInt32, 512); s_m8w = CuStaticSharedArray(UInt8, 512)
    s_m8wf = CuStaticSharedArray(UInt8, DO_SPLIT ? 512 : 1); s_xid = CuStaticSharedArray(Int32, 512)

    off_c = CUDA.Const(sc_off); len_c = CUDA.Const(sc_len)
    cjf_c = CUDA.Const(cjf); xid_c = CUDA.Const(xid); masks16_c = CUDA.Const(masks16)
    g_base = S * Int32(SUPER_C4)

    @inbounds begin
        e0 = off_c[S + Int32(1)]; nt = len_c[S + Int32(1)]; eb = e0 + nt
        if nt <= Int32(0)
            tid == Int32(0) && (scw_off[S + Int32(1)] = Int32(0); scw_len[S + Int32(1)] = Int32(0))
            return
        end
        use_smem = nt <= Int32(512)
        if tid == Int32(0)
            sh_ctl[1] = Int32(0); sh_ctl[2] = e0; sh_ctl[4] = Int32(0); sh_ctl[5] = Int32(0); sh_ctl[7] = Int32(0)
        end
        if wid == Int32(0)
            Lx, Ly, Lz = _box_lengths_T(Float32, box)
            p = _ldg_v4f32(posq, g_base + lane + Int32(1))
            px = p[1]; py = p[2]; pz = p[3]; live = !isnan(px)
            lx = live ? px : Inf32; ux = live ? px : -Inf32; ly = live ? py : Inf32; uy = live ? py : -Inf32; lz = live ? pz : Inf32; uz = live ? pz : -Inf32
            lx, ux, ly, uy, lz, uz = _shfl_minmax3(lx, ux, ly, uy, lz, uz, UInt32(1))
            lx, ux, ly, uy, lz, uz = _shfl_minmax3(lx, ux, ly, uy, lz, uz, UInt32(2))
            clx = lx; cux = ux; cly = ly; cuy = uy; clz = lz; cuz = uz
            lx, ux, ly, uy, lz, uz = _shfl_minmax3(lx, ux, ly, uy, lz, uz, UInt32(4))
            lx, ux, ly, uy, lz, uz = _shfl_minmax3(lx, ux, ly, uy, lz, uz, UInt32(8))
            lx, ux, ly, uy, lz, uz = _shfl_minmax3(lx, ux, ly, uy, lz, uz, UInt32(16))
            cx = lx < Inf32 ? 0.5f0 * (lx + ux) : 0.0f0; cy = ly < Inf32 ? 0.5f0 * (ly + uy) : 0.0f0; cz = lz < Inf32 ? 0.5f0 * (lz + uz) : 0.0f0
            rx_l = px - cx; ry_l = py - cy; rz_l = pz - cz; r2i = muladd(rx_l, rx_l, muladd(ry_l, ry_l, rz_l * rz_l))
            _sts_v4f32!(si_posq, lane + Int32(1), (rx_l, ry_l, rz_l, r2i))
            mr = _warp_max(live ? r2i : 0.0f0); Lmax = max(Lx, Ly, Lz)
            rp_acc = rp - eps(Float32) * 32.0f0 * (rp + Lmax); rp2_acc_l = rp_acc > 0.0f0 ? rp_acc * rp_acc : 0.0f0
            sub = lane & Int32(3); k4 = lane >> Int32(2)
            lb = (vote_ballot_sync(0xffffffff, live) >> (k4 << Int32(2))) & UInt32(0xf)
            if sub == Int32(0)
                _sts_v4f32!(s_ilo, k4 + Int32(1), lb == UInt32(0) ? (NaN32, NaN32, NaN32, 0.0f0) : (clx - cx, cly - cy, clz - cz, 0.0f0))
                _sts_v4f32!(s_ihi, k4 + Int32(1), lb == UInt32(0) ? (NaN32, NaN32, NaN32, 0.0f0) : (cux - cx, cuy - cy, cuz - cz, 0.0f0))
            end
            dx_s = cux - clx; dy_s = cuy - cly; dz_s = cuz - clz
            sbal = vote_ballot_sync(0xffffffff, (sub == Int32(0)) & (count_ones(lb) >= 2) & (muladd(dx_s, dx_s, muladd(dy_s, dy_s, dz_s * dz_s)) < rp2_acc_l))
            if lane == Int32(0)
                smr = Base.sqrt_llvm(mr); rp2 = rp * rp
                rp2_s = rp2 + eps(Float32) * (32.0f0 * rp * Lmax + 32.0f0 * rp2)
                rp2_d = rp2_s + eps(Float32) * 32.0f0 * (mr + rp2_s + 2.0f0 * rp * smr)
                rp2_r = rp2_d + eps(Float32) * 64.0f0 * (mr + rp2_d + rp * Lmax)
                smeta[1] = cx; smeta[2] = cy; smeta[3] = cz; smeta[4] = rp2_s; smeta[5] = rp2_d; smeta[6] = rp2_r; smeta[7] = rp2_acc_l
                sfl = UInt32(0); for kk in Int32(0):Int32(7); ((sbal >> (kk << Int32(2))) & UInt32(1)) != UInt32(0) && (sfl |= UInt32(1) << kk); end
                sh_ctl[4] = reinterpret(Int32, sfl)
            end
        end
        sync_threads()
        if wid == Int32(1)
            Lx, Ly, Lz = _box_lengths_T(Float32, box); cx = smeta[1]; cy = smeta[2]; cz = smeta[3]
            if lane < Int32(27)
                sv = _shift_vec_tri_or_ortho(lane, Lx, Ly, Lz, box, vt)
                _sts_v4f32!(ssh, lane + Int32(1), (sv[1] - cx, sv[2] - cy, sv[3] - cz, 0.0f0))
            elseif lane == Int32(27)
                _sts_v4f32!(ssh, Int32(28), (Lx, Ly, Lz, 0.0f0))
            end
        end
        sync_threads()

        # 2 lanes per entry -> 16 entries per warp chunk (max 4 clusters/lane)
        k_l = lane >> Int32(1); p_half = lane & Int32(1); lmask = (UInt32(1) << lane) - UInt32(1)
        rp2_rej = smeta[6]; rp2_acc = smeta[7]; rp2_dot = smeta[5]; sfl = reinterpret(UInt32, sh_ctl[4])
        while true
            e_base = Int32(0)
            lane == Int32(0) && (e_base = _fetch_add_blk!(pointer(sh_ctl, 2), Int32(16)))
            e_base = shfl_sync(0xffffffff, e_base, UInt32(1))
            e_base >= eb && break
            e = e_base + k_l + Int32(1); in_b = e <= eb
            m8 = in_b ? UInt32(m8f[e]) : UInt32(0)
            ent = (in_b && m8 != UInt32(0)) ? cjf_c[e] : UInt32(0)
            cj = Int32(ent >> Int32(6)); sh_id = Int32((ent >> Int32(1)) & UInt32(31))
            is_diag = (cj >> Int32(3)) == S; diag_bit = UInt32(1) << (cj & Int32(7))
            diag_fast = is_diag & (sh_id == Int32(13)) & ((sfl & diag_bit) != UInt32(0))
            fast = in_b & (m8 != UInt32(0)) & (sh_id < Int32(27)) & (!is_diag | diag_fast)
            acc4 = UInt32(0)
            if fast
                m4 = p_half == Int32(0) ? (m8 & UInt32(0x0f)) : (m8 & UInt32(0xf0))
                if diag_fast && ((m4 & diag_bit) != UInt32(0))
                    acc4 = diag_bit; m4 &= ~diag_bit
                end
                if m4 != UInt32(0)
                    sv = _lds_v4f32(ssh, sh_id + Int32(1)); sx = sv[1]; sy = sv[2]; sz = sv[3]
                    blo = _ldg_v4f32(bb_lo, cj + Int32(1)); bhi = _ldg_v4f32(bb_hi, cj + Int32(1))
                    jlx = blo[1] + sx; jly = blo[2] + sy; jlz = blo[3] + sz
                    jux = bhi[1] + sx; juy = bhi[2] + sy; juz = bhi[3] + sz
                    unk4 = UInt32(0)
                    if !isnan(jlx)
                        mc = m4
                        while mc != UInt32(0)
                            kk = unsafe_trunc(Int32, trailing_zeros(mc)); mc &= mc - UInt32(1)
                            ilo = _lds_v4f32(s_ilo, kk + Int32(1)); ihi = _lds_v4f32(s_ihi, kk + Int32(1))
                            if !isnan(ilo[1])
                                dxl = _fmax(0.0f0, _fmax(ilo[1] - jux, jlx - ihi[1])); dyl = _fmax(0.0f0, _fmax(ilo[2] - juy, jly - ihi[2])); dzl = _fmax(0.0f0, _fmax(ilo[3] - juz, jlz - ihi[3]))
                                if muladd(dxl, dxl, muladd(dyl, dyl, dzl * dzl)) < rp2_rej
                                    dxu = _fmax(abs(ihi[1] - jlx), abs(jux - ilo[1])); dyu = _fmax(abs(ihi[2] - jly), abs(juy - ilo[2])); dzu = _fmax(abs(ihi[3] - jlz), abs(juz - ilo[3]))
                                    muladd(dxu, dxu, muladd(dyu, dyu, dzu * dzu)) < rp2_acc ? (acc4 |= UInt32(1) << kk) : (unk4 |= UInt32(1) << kk)
                                end
                            end
                        end
                    end
                    if unk4 != UInt32(0)
                        jb = cj * Int32(4)
                        for pass in Int32(0):Int32(1)
                            unk4 == UInt32(0) && break
                            nx0, ny0, nz0, m0j = _c4_jatom_plane(posq, jb + (pass << Int32(1)) + Int32(1), sx, sy, sz, rp2_dot)
                            nx1, ny1, nz1, m1j = _c4_jatom_plane(posq, jb + (pass << Int32(1)) + Int32(2), sx, sy, sz, rp2_dot)
                            mc = unk4
                            while mc != UInt32(0)
                                kk = unsafe_trunc(Int32, trailing_zeros(mc)); mc &= mc - UInt32(1)
                                _c4_hit_2planes(si_posq, kk * Int32(4), nx0, ny0, nz0, m0j, nx1, ny1, nz1, m1j) && (bit = UInt32(1) << kk; acc4 |= bit; unk4 &= ~bit)
                            end
                        end
                    end
                    if (ent & UInt32(1)) != UInt32(0)
                        rem_ex = m4 & ~acc4
                        if rem_ex != UInt32(0)
                            xb = (xid_c[e] - Int32(1)) * Int32(8)
                            while rem_ex != UInt32(0)
                                kk = unsafe_trunc(Int32, trailing_zeros(rem_ex)); rem_ex &= rem_ex - UInt32(1)
                                masks16_c[xb + kk + Int32(1)] != UInt16(0) && (acc4 |= UInt32(1) << kk)
                            end
                        end
                    end
                end
            elseif in_b && p_half == Int32(0)
                if m8 != UInt32(0)
                    p = _fetch_add_blk!(pointer(sh_ctl, 1), Int32(1))
                    p < Int32(256) && (slow_e[p + Int32(1)] = e)
                elseif !use_smem
                    m8o[e] = UInt8(0)
                end
            end

            acc8 = acc4 | shfl_xor_sync(0xffffffff, acc4, UInt32(1))
            live_out = fast && (p_half == Int32(0)) && (acc8 != UInt32(0))
            (!use_smem && fast && p_half == Int32(0)) && (m8o[e] = unsafe_trunc(UInt8, acc8))
            lbal = vote_ballot_sync(0xffffffff, live_out)
            if lbal != UInt32(0)
                leader = Int32(trailing_zeros(lbal)); sbase = Int32(0)
                lane == leader && (sbase = _fetch_add_blk!(pointer(sh_ctl, 5), Int32(count_ones(lbal))))
                sbase = shfl_sync(0xffffffff, sbase, leader + Int32(1))
                sm = UInt32(0); cj_em = Int32(0); sh_em = Int32(0); hasx_em = false; xb_em = Int32(0)
                if use_smem && live_out
                    spos = sbase + Int32(count_ones(lbal & lmask)) + Int32(1)
                    xid_e = (ent & UInt32(1)) != UInt32(0) ? xid_c[e] : Int32(0)
                    s_cjw[spos] = ent; s_m8w[spos] = unsafe_trunc(UInt8, acc8); s_xid[spos] = xid_e
                    if DO_SPLIT
                        xb_em = (ent & UInt32(1)) != UInt32(0) ? (xid_e - Int32(1)) * Int32(8) : Int32(0)
                        mf, sm, cj_em, sh_em, hasx_em = _split_c4_slow_mask(ent, acc8, S, xb_em, masks16_c)
                        s_m8wf[spos] = unsafe_trunc(UInt8, mf)
                    end
                end
                use_smem && DO_SPLIT && _emit_slow_tiles_c4_warp_idx!(slow_tiles, slow_cap, counts, masks16_c,
                                                                      err_state, err_sec, S, lane, sm, cj_em, sh_em, hasx_em, xb_em, ve, vns)
            end
        end

        sync_threads()
        nslow = sh_ctl[1]
        if nslow > Int32(0)
            _drain_slow_fused_c4!(s_cjw, s_m8w, s_m8wf, s_xid, m8o, sh_ctl, slow_e, nslow, e0, eb, S, use_smem,
                                  slow_tiles, slow_cap, counts, err_state, err_sec, sfl, si_posq, ssh, posq, cjf_c, m8f, xid_c, masks16_c,
                                  smeta, S << Int32(3), wid, lane, box, vt, Val(DO_SPLIT), ve, vns)
            sync_threads()
        end

        n_live = sh_ctl[5]
        if tid == Int32(0)
            if n_live > Int32(0)
                g_off = _fetch_add!(pointer(counts, NW_IDX), n_live)
                sh_ctl[6] = g_off; scw_off[S + Int32(1)] = g_off; scw_len[S + Int32(1)] = n_live
                if g_off + n_live > necap && !_list_invalid(counts)
                    counts[CL_ERR] = CL_ERR_CAPACITY; counts[CL_REQ] = g_off + n_live
                end
            else
                sh_ctl[6] = Int32(0); scw_off[S + Int32(1)] = Int32(0); scw_len[S + Int32(1)] = Int32(0)
            end
        end
        sync_threads()
        g_off = sh_ctl[6]
        if n_live > Int32(0) && (g_off + n_live <= necap)
            if use_smem
                idx = tid + Int32(1)
                while idx <= n_live
                    ent_o = s_cjw[idx]; p = g_off + idx
                    cjw[p] = ent_o; m8w[p] = s_m8w[idx]
                    DO_SPLIT && (m8w_fast[p] = s_m8wf[idx])
                    (ent_o & UInt32(1)) != UInt32(0) && (xidw[p] = s_xid[idx])
                    idx += Int32(128)
                end
            else
                base = e0 + wid * Int32(32)
                while base < eb
                    e = base + lane + Int32(1)
                    m8_e = e <= eb ? UInt32(m8o[e]) : UInt32(0)
                    live = m8_e != UInt32(0); bal = vote_ballot_sync(0xffffffff, live)
                    if bal != UInt32(0)
                        leader = Int32(trailing_zeros(bal)); pbase = Int32(0)
                        lane == leader && (pbase = _fetch_add_blk!(pointer(sh_ctl, 7), Int32(count_ones(bal))))
                        pbase = shfl_sync(0xffffffff, pbase, leader + Int32(1))
                        sm = UInt32(0); cj_em = Int32(0); sh_em = Int32(0); hasx_em = false; xb_em = Int32(0)
                        if live
                            ent_e = cjf_c[e]; pos = g_off + pbase + Int32(count_ones(bal & lmask)) + Int32(1)
                            cjw[pos] = ent_e; m8w[pos] = unsafe_trunc(UInt8, m8_e)
                            if (ent_e & UInt32(1)) != UInt32(0); xe = xid_c[e]; xidw[pos] = xe; xb_em = (xe - Int32(1)) * Int32(8); end
                            if DO_SPLIT
                                mf, sm, cj_em, sh_em, hasx_em = _split_c4_slow_mask(ent_e, m8_e, S, xb_em, masks16_c)
                                m8w_fast[pos] = unsafe_trunc(UInt8, mf)
                            end
                        end
                        DO_SPLIT && _emit_slow_tiles_c4_warp_idx!(slow_tiles, slow_cap, counts, masks16_c,
                                                                  err_state, err_sec, S, lane, sm, cj_em, sh_em, hasx_em, xb_em, ve, vns)
                    end
                    base += Int32(128)
                end
            end
        end
        sync_threads()
        HAS_ERR && tid == Int32(0) && counts[CL_ERR] != Int32(0) && _latch_err_state!(err_state, counts, err_sec)
    end
    return
end

