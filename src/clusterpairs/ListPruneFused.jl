# =========================
#   1-Pass Fused C_8 Prune+Compact+Split & Fused BBox+Mark
# =========================

# ---------- Fused BBox + mark_pruned! + work-count reset & ranged sync ----------

function _zero_work_counts_kernel!(counts, ::Val{NW_IDX}, ::Val{NSLOW_IDX}, ::Val{DO_SPLIT},
                                   cond_flag, cond_idx::Int32) where {NW_IDX,NSLOW_IDX,DO_SPLIT}
    (_cond_skip(cond_flag, cond_idx) || _list_invalid_or_promote!(counts)) && return
    @inbounds begin
        counts[NW_IDX] = Int32(0)
        DO_SPLIT && (counts[NSLOW_IDX] = Int32(0))
    end
    return
end

function _update_bbox_mark_f32_kernel!(bb_lo, bb_hi, px0, py0, pz0, counts, posq, rx, ry, rz,
                                       nc::Int32, N::Int32, ::Val{DO_BBOX}, ::Val{MARK},
                                       ::Val{NW_IDX}, ::Val{NSLOW_IDX}, ::Val{DO_SPLIT},
                                       cond_flag, cond_idx::Int32) where {DO_BBOX,MARK,NW_IDX,NSLOW_IDX,DO_SPLIT}
    (_cond_skip(cond_flag, cond_idx) || _list_invalid_or_promote!(counts)) && return
    g = (blockIdx().x - Int32(1)) * blockDim().x + (threadIdx().x - Int32(1))
    @inbounds if g == Int32(0)
        counts[NW_IDX] = Int32(0)
        DO_SPLIT && (counts[NSLOW_IDX] = Int32(0))
    end
    @inbounds if MARK && g < N
        idx = g + Int32(1)
        px0[idx] = Float32(rx[idx]); py0[idx] = Float32(ry[idx]); pz0[idx] = Float32(rz[idx])
    end
    DO_BBOX || return
    nslot = nc << Int32(3)
    lane = (threadIdx().x - Int32(1)) & Int32(31)
    (g - lane) >= nslot && return
    sub = lane & Int32(3); grp = lane & ~Int32(3)
    @inbounds begin
        valid = g < nslot
        p = valid ? _ldg_v4f32(posq, g + Int32(1)) : (NaN32, NaN32, NaN32, 0.0f0)
        px = p[1]; py = p[2]; pz = p[3]; live = !isnan(px)
        lx = live ? px : Inf32; ux = live ? px : -Inf32
        ly = live ? py : Inf32; uy = live ? py : -Inf32
        lz = live ? pz : Inf32; uz = live ? pz : -Inf32
        for off in (UInt32(1), UInt32(2))
            lx = _fmin(lx, shfl_xor_sync(0xffffffff, lx, off)); ux = _fmax(ux, shfl_xor_sync(0xffffffff, ux, off))
            ly = _fmin(ly, shfl_xor_sync(0xffffffff, ly, off)); uy = _fmax(uy, shfl_xor_sync(0xffffffff, uy, off))
            lz = _fmin(lz, shfl_xor_sync(0xffffffff, lz, off)); uz = _fmax(uz, shfl_xor_sync(0xffffffff, uz, off))
        end
        hbits = (vote_ballot_sync(0xffffffff, live) >> grp) & UInt32(0xf)
        if valid && sub == Int32(0)
            h = (g >> Int32(2)) + Int32(1)
            if hbits == UInt32(0)
                _stg_v4f32!(bb_lo, h, (NaN32, NaN32, NaN32, NaN32))
                _stg_v4f32!(bb_hi, h, (NaN32, NaN32, NaN32, NaN32))
            else
                _stg_v4f32!(bb_lo, h, (lx, ly, lz, 0.0f0))
                _stg_v4f32!(bb_hi, h, (ux, uy, uz, 0.0f0))
            end
        end
    end
    return
end

function _sync_ranged_from_sciw_kernel!(scw_off, scw_len, counts, sciw, nsmax::Int32)
    @inbounds _list_invalid_or_promote!(counts) && return
    S = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    @inbounds begin
        ns = counts[CL_NS]
        S == Int32(1) && (counts[CL_NW] = sciw[ns + Int32(1)])
        S <= nsmax || return
        e0 = S <= ns ? sciw[S] : Int32(0)
        e1 = S <= ns ? sciw[S + Int32(1)] : Int32(0)
        scw_off[S] = e0; scw_len[S] = e1 - e0
    end
    return
end

# ---------- 1-Pass Fused C_8 Prune + Compact + Slow-Tile Split (`NS × 256`, 4 lanes/entry) ----------

@inline function _drain_slow_fused_c8!(s_cjw, s_m16, s_m16f, s_xid, m8o, sh_ctl, slow_e, nslow::Int32,
                                       e0::Int32, eb::Int32, S::Int32, use_smem::Bool,
                                       slow_tiles, slow_cap::Int32, counts,
                                       self_fl::UInt32, si_posq, ssh, posq, cjf_c, m8f, xid_c, masks_c,
                                       smeta, ci0::Int32, wid::Int32, lane::Int32, box,
                                       vt::Val{TRI}, ::Val{DO_SPLIT}, vns::Val{NSLOW_IDX}) where {TRI,DO_SPLIT,NSLOW_IDX}
    ti = lane & Int32(7); tj4 = lane >> Int32(3)
    @inbounds begin
        b4 = _lds_v4f32(ssh, Int32(33)); bx = b4[1]; by = b4[2]; bz = b4[3]
        rp2_s = smeta[4]; cx = smeta[1]; cy = smeta[2]; cz = smeta[3]
        ovf = nslow > Int32(256)
        q = ovf ? (e0 + Int32(1) + wid) : (wid + Int32(1))
        qlim = ovf ? eb : nslow
        while q <= qlim
            e_s = ovf ? q : slow_e[q]
            ent_s = cjf_c[e_s]; cj_s = Int32(ent_s >> Int32(6))
            sh_s = Int32((ent_s >> Int32(1)) & UInt32(31))
            m16_s = _ldg_u16_aligned(m8f, e_s)
            is_diag_s = (cj_s >> Int32(3)) == S
            diag_fast_s = is_diag_s & (sh_s == Int32(13)) & (((self_fl >> (cj_s & Int32(7))) & UInt32(1)) != UInt32(0))
            is_slow = !ovf || ((m16_s != UInt16(0)) & ((sh_s >= Int32(27)) | (is_diag_s & !diag_fast_s)))
            sm0 = UInt32(0); sm1 = UInt32(0); self_c8 = false; cj_em = Int32(0); sh_em = Int32(0); hasx_em = false; xb_em = Int32(0)
            if is_slow
                hasx_s = (ent_s & UInt32(1)) != UInt32(0); use_shift = sh_s < Int32(27)
                sx = -cx; sy = -cy; sz = -cz
                if use_shift; shv = _lds_v4f32(ssh, sh_s + Int32(1)); sx = shv[1]; sy = shv[2]; sz = shv[3]; end
                xid_s = hasx_s ? xid_c[e_s] : Int32(0)
                xb_s = hasx_s ? (xid_s - Int32(1)) * Int32(8) : Int32(0)
                out_s = UInt16(0)
                for h in Int32(0):Int32(1)
                    mh_s = h == Int32(0) ? UInt32(m16_s & UInt16(0xff)) : UInt32(m16_s >> Int32(8))
                    if mh_s != UInt32(0)
                        tj = tj4 + (h << Int32(2))
                        jp = _ldg_v4f32(posq, cj_s * Int32(8) + tj + Int32(1))
                        xj = jp[1] + sx; yj = jp[2] + sy; zj = jp[3] + sz
                        mw = UInt32(0); mc = mh_s
                        while mc != UInt32(0)
                            kk = unsafe_trunc(Int32, trailing_zeros(mc)); mc &= mc - UInt32(1)
                            ip = _lds_v4f32(si_posq, kk * Int32(8) + ti + Int32(1))
                            dx = ip[1] - xj; dy = ip[2] - yj; dz = ip[3] - zj
                            !use_shift && ((dx, dy, dz) = _mic_tri_or_ortho(dx, dy, dz, bx, by, bz, box, vt))
                            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                            ok = ((cj_s != ci0 + kk) | (tj > ti)) & (r2 < Inf32)
                            ex = hasx_s ? (((masks_c[xb_s + kk + Int32(1)] >> (ti * Int32(8) + tj)) & UInt64(1)) != UInt64(0)) : false
                            vote_any_sync(0xffffffff, ok & ((r2 < rp2_s) | ex)) && (mw |= UInt32(1) << kk)
                        end
                        out_s |= unsafe_trunc(UInt16, mw) << (h << Int32(3))
                    end
                end
                if lane == Int32(0)
                    if use_smem
                        if out_s != UInt16(0)
                            spos = _fetch_add_blk!(pointer(sh_ctl, 5), Int32(1)) + Int32(1)
                            s_cjw[spos] = ent_s; s_m16[spos] = out_s; s_xid[spos] = xid_s
                            if DO_SPLIT
                                m16_f, sm0, sm1, self_c8, cj_em, sh_em, hasx_em = _split_entry_slow_masks(ent_s, out_s, S, xb_s, masks_c)
                                s_m16f[spos] = m16_f; xb_em = xb_s
                            end
                        end
                    else
                        _store_u16_aligned!(m8o, e_s, out_s)
                        out_s != UInt16(0) && _fetch_add_blk!(pointer(sh_ctl, 5), Int32(1))
                    end
                end
            end
            use_smem && DO_SPLIT && _emit_slow_tiles_warp!(slow_tiles, slow_cap, counts, masks_c,
                                                           S, lane, sm0, sm1, self_c8, cj_em, sh_em, hasx_em, xb_em, vns)
            q += (blockDim().x >> Int32(5))
        end
    end
    return nothing
end

function _prune_compact_split_c8_kernel!(scw_off, scw_len, cjw, m8w, m8w_fast, xidw, slow_tiles, slow_cap::Int32,
                                         m8o, posq, bb_lo, bb_hi, scio, sc_len, cjf, m8f, xid, masks, counts,
                                         box, rp::Float32, rp_E::Float32, rp_M::Float32, cl_has_lj, sc_has_lj,
                                         necap::Int32, err_state, err_sec::Int64, cond_flag, cond_idx::Int32,
                                         ::Val{DO_SPLIT}, ::Val{RANGED}, vt::Val{TRI}, vr::Val{ROLE},
                                         ::Val{HAS_ERR}, ::Val{NW_IDX}, vns::Val{NSLOW_IDX}) where {DO_SPLIT,RANGED,TRI,ROLE,HAS_ERR,NW_IDX,NSLOW_IDX}
    _cond_skip(cond_flag, cond_idx) && return
    S = blockIdx().x - Int32(1)
    tid = threadIdx().x - Int32(1); wid = tid >> Int32(5); lane = tid & Int32(31)
    @inbounds begin
        HAS_ERR && S == Int32(0) && tid == Int32(0) && counts[CL_ERR] != Int32(0) && _latch_err_state!(err_state, counts, err_sec)
        (S >= counts[CL_NS] || _list_invalid_or_promote!(counts)) && return
    end

    si_posq = CuStaticSharedArray(UInt128, SUPER); ssh = CuStaticSharedArray(UInt128, 33)
    s_ilo = CuStaticSharedArray(UInt128, 8); s_ihi = CuStaticSharedArray(UInt128, 8)
    slow_e = CuStaticSharedArray(Int32, 256); swcnt = CuStaticSharedArray(Int32, 8)
    smeta = CuStaticSharedArray(Float32, 11); sh_ctl = CuStaticSharedArray(Int32, 8)
    s_cjw = CuStaticSharedArray(UInt32, 512); s_m16 = CuStaticSharedArray(UInt16, 512)
    s_m16f = CuStaticSharedArray(UInt16, DO_SPLIT ? 512 : 1); s_xid = CuStaticSharedArray(Int32, 512)

    scio_c = CUDA.Const(scio); sc_len_c = CUDA.Const(sc_len)
    cjf_c = CUDA.Const(cjf); xid_c = CUDA.Const(xid); masks_c = CUDA.Const(masks)
    cl_lj_c = ROLE ? CUDA.Const(cl_has_lj) : cl_has_lj
    g_base = S * Int32(SUPER); Lx, Ly, Lz = _box_lengths_T(Float32, box)
    rp_self = ROLE ? _fmin(rp, _fmin(rp_E, rp_M)) : rp

    @inbounds begin
        e0 = scio_c[S + Int32(1)]
        ne = RANGED ? sc_len_c[S + Int32(1)] : (scio_c[S + Int32(2)] - e0)
        eb = e0 + ne
        if ne <= Int32(0)
            tid == Int32(0) && (scw_off[S + Int32(1)] = Int32(0); scw_len[S + Int32(1)] = Int32(0))
            return
        end
        use_smem = ne <= Int32(512)
        if tid < Int32(SUPER)
            p0 = _ldg_v4f32(posq, g_base + Int32(1)); live0 = !isnan(p0[1])
            cx = live0 ? p0[1] : 0.0f0; cy = live0 ? p0[2] : 0.0f0; cz = live0 ? p0[3] : 0.0f0
            if tid == Int32(0)
                smeta[1] = cx; smeta[2] = cy; smeta[3] = cz
                sh_ctl[1] = Int32(0); sh_ctl[2] = e0 + Int32(1); sh_ctl[5] = Int32(0); sh_ctl[7] = Int32(0)
            end
            p = _ldg_v4f32(posq, g_base + tid + Int32(1))
            px = p[1] - cx; py = p[2] - cy; pz = p[3] - cz
            r2i = muladd(px, px, muladd(py, py, pz * pz))
            _sts_v4f32!(si_posq, tid + Int32(1), (px, py, pz, r2i))
            live = !isnan(px)
            lx = live ? px : Inf32; ux = live ? px : -Inf32
            ly = live ? py : Inf32; uy = live ? py : -Inf32
            lz = live ? pz : Inf32; uz = live ? pz : -Inf32
            for off in (UInt32(1), UInt32(2), UInt32(4))
                lx = _fmin(lx, shfl_xor_sync(0xffffffff, lx, off)); ux = _fmax(ux, shfl_xor_sync(0xffffffff, ux, off))
                ly = _fmin(ly, shfl_xor_sync(0xffffffff, ly, off)); uy = _fmax(uy, shfl_xor_sync(0xffffffff, uy, off))
                lz = _fmin(lz, shfl_xor_sync(0xffffffff, lz, off)); uz = _fmax(uz, shfl_xor_sync(0xffffffff, uz, off))
            end
            cbits = (vote_ballot_sync(0xffffffff, live) >> (lane & ~Int32(7))) & UInt32(0xff)
            if (lane & Int32(7)) == Int32(0)
                cid0 = tid >> Int32(3)
                _sts_v4f32!(s_ilo, cid0 + Int32(1), cbits == UInt32(0) ? (NaN32, NaN32, NaN32, NaN32) : (lx, ly, lz, 0.0f0))
                _sts_v4f32!(s_ihi, cid0 + Int32(1), cbits == UInt32(0) ? (NaN32, NaN32, NaN32, NaN32) : (ux, uy, uz, 0.0f0))
                Lmax = max(Lx, Ly, Lz)
                rp_acc = rp_self - eps(Float32) * 32.0f0 * (rp_self + Lmax)
                rp2_acc = rp_acc > 0.0f0 ? (rp_acc * rp_acc) : 0.0f0
                dx = ux - lx; dy = uy - ly; dz = uz - lz
                ok_c = (cbits == UInt32(0)) || (muladd(dx, dx, muladd(dy, dy, dz * dz)) < rp2_acc)
                h0_l = count_ones(cbits & UInt32(0x0f)) >= 2
                h1_l = ((cbits & UInt32(0xf0)) != UInt32(0)) & (count_ones(cbits) >= 2)
                swcnt[cid0 + Int32(1)] = (ok_c ? (Int32(1) << cid0) : Int32(0)) |
                                         (h0_l ? (Int32(1) << (cid0 + Int32(8))) : Int32(0)) |
                                         (h1_l ? (Int32(1) << (cid0 + Int32(16))) : Int32(0))
            end
            mr = _warp_max(live ? r2i : 0.0f0)
            lane == Int32(0) && (smeta[5 + wid] = mr)
        elseif wid == Int32(2)
            p0 = _ldg_v4f32(posq, g_base + Int32(1)); live0 = !isnan(p0[1])
            cx = live0 ? p0[1] : 0.0f0; cy = live0 ? p0[2] : 0.0f0; cz = live0 ? p0[3] : 0.0f0
            sv = lane < Int32(27) ? _shift_vec_tri_or_ortho(lane, Lx, Ly, Lz, box, vt) : (0.0f0, 0.0f0, 0.0f0, 0.0f0)
            _sts_v4f32!(ssh, lane + Int32(1), (sv[1] - cx, sv[2] - cy, sv[3] - cz, 0.0f0))
        end
    end
    sync_threads()
    @inbounds if tid == Int32(0)
        _init_prune_smeta!(smeta, ssh, swcnt, sh_ctl, rp, rp_E, rp_M, Lx, Ly, Lz, vr)
        Lmax = max(Lx, Ly, Lz); rp_acc = rp_self - eps(Float32) * 32.0f0 * (rp_self + Lmax)
        smeta[11] = rp_acc > 0.0f0 ? (rp_acc * rp_acc) : 0.0f0
    end
    sync_threads()

    @inbounds begin
        # 2 lanes per entry (1 lane per J_4 half -> 16 entries per warp chunk, 0 duplicate posq/bbox loads)
        k_l = lane >> Int32(1); h_e = lane & Int32(1)
        lmask = (UInt32(1) << lane) - UInt32(1)
        i_sc_lj = ROLE ? UInt32(sc_has_lj[S + Int32(1)]) : UInt32(0xff)
        rp2_rej_L = smeta[6]; rp2_dot = smeta[5]; rp2_acc_min = smeta[11]
        sfl = reinterpret(UInt32, sh_ctl[4])

        while true
            base_e = Int32(0)
            lane == Int32(0) && (base_e = _fetch_add_blk!(pointer(sh_ctl, 2), Int32(16)))
            base_e = shfl_sync(0xffffffff, base_e, UInt32(1))
            base_e > eb && break

            e_g = base_e + k_l; in_b = e_g <= eb
            ent = in_b ? cjf_c[e_g] : UInt32(0)
            m16 = in_b ? _ldg_u16_aligned(m8f, e_g) : UInt16(0)
            cj = Int32(ent >> Int32(6)); sh_id = Int32((ent >> Int32(1)) & UInt32(31))
            is_diag = (cj >> Int32(3)) == S
            fast = in_b & (m16 != UInt16(0)) & (sh_id < Int32(27))
            acc8 = UInt32(0)
            if fast && is_diag
                k_self = cj & Int32(7)
                if (sh_id == Int32(13)) & (((sfl >> k_self) & UInt32(1)) != UInt32(0))
                    sb = UInt32(1) << k_self
                    mh0 = h_e == Int32(0) ? UInt32(m16 & UInt16(0xff)) : UInt32(m16 >> Int32(8))
                    sh_off = h_e == Int32(0) ? (k_self + Int32(8)) : (k_self + Int32(16))
                    ((mh0 & sb) != UInt32(0)) && (((sfl >> sh_off) & UInt32(1)) != UInt32(0)) && (acc8 = sb)
                else
                    fast = false
                end
            end
            if fast
                mh = h_e == Int32(0) ? UInt32(m16 & UInt16(0xff)) : UInt32(m16 >> Int32(8))
                is_diag && (mh &= ~(UInt32(1) << (cj & Int32(7))))
                if mh != UInt32(0)
                    sh = _lds_v4f32(ssh, sh_id + Int32(1))
                    jh = cj * Int32(2) + h_e + Int32(1)
                    jlo = _ldg_v4f32(bb_lo, jh); jhi = _ldg_v4f32(bb_hi, jh)
                    jlx = jlo[1] + sh[1]; jly = jlo[2] + sh[2]; jlz = jlo[3] + sh[3]
                    jux = jhi[1] + sh[1]; juy = jhi[2] + sh[2]; juz = jhi[3] + sh[3]
                    unk8 = UInt32(0)
                    j_lj = ROLE ? (((UInt32(cl_lj_c[cj + Int32(1)]) >> h_e) & UInt32(1)) != UInt32(0)) : true
                    if !isnan(jlx)
                        mc = mh
                        while mc != UInt32(0)
                            kk = unsafe_trunc(Int32, trailing_zeros(mc)); mc &= mc - UInt32(1)
                            ilo = _lds_v4f32(s_ilo, kk + Int32(1)); ihi = _lds_v4f32(s_ihi, kk + Int32(1))
                            if !isnan(ilo[1])
                                gx = _fmax(0.0f0, _fmax(ilo[1] - jux, jlx - ihi[1]))
                                gy = _fmax(0.0f0, _fmax(ilo[2] - juy, jly - ihi[2]))
                                gz = _fmax(0.0f0, _fmax(ilo[3] - juz, jlz - ihi[3]))
                                r2_r = ROLE ? _role_pick_r2(((i_sc_lj >> kk) & UInt32(1)) != UInt32(0), j_lj, rp2_rej_L, smeta[10], smeta[8], vr) : rp2_rej_L
                                if muladd(gx, gx, muladd(gy, gy, gz * gz)) < r2_r
                                    dxu = _fmax(abs(ihi[1] - jlx), abs(jux - ilo[1]))
                                    dyu = _fmax(abs(ihi[2] - jly), abs(juy - ilo[2]))
                                    dzu = _fmax(abs(ihi[3] - jlz), abs(juz - ilo[3]))
                                    muladd(dxu, dxu, muladd(dyu, dyu, dzu * dzu)) < rp2_acc_min ? (acc8 |= UInt32(1) << kk) : (unk8 |= UInt32(1) << kk)
                                end
                            end
                        end
                    end
                    if unk8 != UInt32(0)
                        jbase = cj * Int32(8) + h_e * Int32(4)
                        p0 = _ldg_v4f32(posq, jbase + Int32(1)); p1 = _ldg_v4f32(posq, jbase + Int32(2))
                        p2 = _ldg_v4f32(posq, jbase + Int32(3)); p3 = _ldg_v4f32(posq, jbase + Int32(4))
                        x0 = p0[1] + sh[1]; y0 = p0[2] + sh[2]; z0 = p0[3] + sh[3]
                        x1 = p1[1] + sh[1]; y1 = p1[2] + sh[2]; z1 = p1[3] + sh[3]
                        x2 = p2[1] + sh[1]; y2 = p2[2] + sh[2]; z2 = p2[3] + sh[3]
                        x3 = p3[1] + sh[1]; y3 = p3[2] + sh[2]; z3 = p3[3] + sh[3]
                        m0j = rp2_dot - muladd(x0, x0, muladd(y0, y0, z0 * z0))
                        m1j = rp2_dot - muladd(x1, x1, muladd(y1, y1, z1 * z1))
                        m2j = rp2_dot - muladd(x2, x2, muladd(y2, y2, z2 * z2))
                        m3j = rp2_dot - muladd(x3, x3, muladd(y3, y3, z3 * z3))
                        nx0 = -2.0f0 * x0; ny0 = -2.0f0 * y0; nz0 = -2.0f0 * z0
                        nx1 = -2.0f0 * x1; ny1 = -2.0f0 * y1; nz1 = -2.0f0 * z1
                        nx2 = -2.0f0 * x2; ny2 = -2.0f0 * y2; nz2 = -2.0f0 * z2
                        nx3 = -2.0f0 * x3; ny3 = -2.0f0 * y3; nz3 = -2.0f0 * z3
                        while unk8 != UInt32(0)
                            kk = unsafe_trunc(Int32, trailing_zeros(unk8)); unk8 &= unk8 - UInt32(1)
                            kb = kk * Int32(8)
                            d_rp = ROLE ? (_role_pick_r2(((i_sc_lj >> kk) & UInt32(1)) != UInt32(0), j_lj, rp2_dot, smeta[9], smeta[7], vr) - rp2_dot) : 0.0f0
                            q0j = m0j + d_rp; q1j = m1j + d_rp; q2j = m2j + d_rp; q3j = m3j + d_rp
                            hit = _prune_hit_ai(si_posq, kb + Int32(1), nx0, ny0, nz0, q0j, nx1, ny1, nz1, q1j, nx2, ny2, nz2, q2j, nx3, ny3, nz3, q3j) ||
                                  (_prune_hit_ai(si_posq, kb + Int32(2), nx0, ny0, nz0, q0j, nx1, ny1, nz1, q1j, nx2, ny2, nz2, q2j, nx3, ny3, nz3, q3j) |
                                   _prune_hit_ai(si_posq, kb + Int32(3), nx0, ny0, nz0, q0j, nx1, ny1, nz1, q1j, nx2, ny2, nz2, q2j, nx3, ny3, nz3, q3j)) ||
                                  (_prune_hit_ai(si_posq, kb + Int32(4), nx0, ny0, nz0, q0j, nx1, ny1, nz1, q1j, nx2, ny2, nz2, q2j, nx3, ny3, nz3, q3j) |
                                   _prune_hit_ai(si_posq, kb + Int32(5), nx0, ny0, nz0, q0j, nx1, ny1, nz1, q1j, nx2, ny2, nz2, q2j, nx3, ny3, nz3, q3j)) ||
                                  (_prune_hit_ai(si_posq, kb + Int32(6), nx0, ny0, nz0, q0j, nx1, ny1, nz1, q1j, nx2, ny2, nz2, q2j, nx3, ny3, nz3, q3j) |
                                   _prune_hit_ai(si_posq, kb + Int32(7), nx0, ny0, nz0, q0j, nx1, ny1, nz1, q1j, nx2, ny2, nz2, q2j, nx3, ny3, nz3, q3j) |
                                   _prune_hit_ai(si_posq, kb + Int32(8), nx0, ny0, nz0, q0j, nx1, ny1, nz1, q1j, nx2, ny2, nz2, q2j, nx3, ny3, nz3, q3j))
                            hit && (acc8 |= UInt32(1) << kk)
                        end
                    end
                    if (ent & UInt32(1)) != UInt32(0)
                        rem_ex = mh & ~acc8
                        if rem_ex != UInt32(0)
                            xb = (xid_c[e_g] - Int32(1)) * Int32(8)
                            exm = h_e == Int32(0) ? UInt64(0x0f0f0f0f0f0f0f0f) : UInt64(0xf0f0f0f0f0f0f0f0)
                            while rem_ex != UInt32(0)
                                kk = unsafe_trunc(Int32, trailing_zeros(rem_ex)); rem_ex &= rem_ex - UInt32(1)
                                ((masks_c[xb + kk + Int32(1)] & exm) != UInt64(0)) && (acc8 |= UInt32(1) << kk)
                            end
                        end
                    end
                end
            elseif in_b && h_e == Int32(0)
                if m16 != UInt16(0)
                    qs = _fetch_add_blk!(pointer(sh_ctl, 1), Int32(1))
                    qs < Int32(256) && (slow_e[qs + Int32(1)] = e_g)
                elseif !use_smem
                    _store_u16_aligned!(m8o, e_g, UInt16(0))
                end
            end

            other_acc8 = shfl_xor_sync(0xffffffff, acc8, UInt32(1))
            out_m = unsafe_trunc(UInt16, acc8 | (other_acc8 << Int32(8)))
            live_out = fast && (h_e == Int32(0)) && (out_m != UInt16(0))
            if !use_smem && fast && (h_e == Int32(0))
                _store_u16_aligned!(m8o, e_g, out_m)
            end
            lbal = vote_ballot_sync(0xffffffff, live_out)
            if lbal != UInt32(0)
                leader = Int32(trailing_zeros(lbal)); sbase = Int32(0)
                lane == leader && (sbase = _fetch_add_blk!(pointer(sh_ctl, 5), Int32(count_ones(lbal))))
                sbase = shfl_sync(0xffffffff, sbase, leader + Int32(1))
                sm0 = UInt32(0); sm1 = UInt32(0); self_c8 = false; cj_em = Int32(0); sh_em = Int32(0); hasx_em = false; xb_em = Int32(0)
                if use_smem && live_out
                    spos = sbase + Int32(count_ones(lbal & lmask)) + Int32(1)
                    xid_e = (ent & UInt32(1)) != UInt32(0) ? xid_c[e_g] : Int32(0)
                    s_cjw[spos] = ent; s_m16[spos] = out_m; s_xid[spos] = xid_e
                    if DO_SPLIT
                        xb_em = (ent & UInt32(1)) != UInt32(0) ? (xid_e - Int32(1)) * Int32(8) : Int32(0)
                        m16_f, sm0, sm1, self_c8, cj_em, sh_em, hasx_em = _split_entry_slow_masks(ent, out_m, S, xb_em, masks_c)
                        s_m16f[spos] = m16_f
                    end
                end
                use_smem && DO_SPLIT && _emit_slow_tiles_warp!(slow_tiles, slow_cap, counts, masks_c,
                                                               S, lane, sm0, sm1, self_c8, cj_em, sh_em, hasx_em, xb_em, vns)
            end
        end

        sync_threads()
        nslow = sh_ctl[1]
        if nslow > Int32(0)
            _drain_slow_fused_c8!(s_cjw, s_m16, s_m16f, s_xid, m8o, sh_ctl, slow_e, nslow, e0, eb, S, use_smem,
                                  slow_tiles, slow_cap, counts, sfl, si_posq, ssh, posq, cjf_c, m8f, xid_c, masks_c,
                                  smeta, S * Int32(CLUSTER), wid, lane, box, vt, Val(DO_SPLIT), vns)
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
                    cjw[p] = ent_o; _store_u16_aligned!(m8w, p, s_m16[idx])
                    DO_SPLIT && _store_u16_aligned!(m8w_fast, p, s_m16f[idx])
                    (ent_o & UInt32(1)) != UInt32(0) && (xidw[p] = s_xid[idx])
                    idx += Int32(256)
                end
            else
                base = e0 + wid * Int32(32)
                while base < eb
                    e = base + lane + Int32(1)
                    m16_e = e <= eb ? _ldg_u16_aligned(m8o, e) : UInt16(0)
                    live = m16_e != UInt16(0); bal = vote_ballot_sync(0xffffffff, live)
                    if bal != UInt32(0)
                        leader = Int32(trailing_zeros(bal)); pbase = Int32(0)
                        lane == leader && (pbase = _fetch_add_blk!(pointer(sh_ctl, 7), Int32(count_ones(bal))))
                        pbase = shfl_sync(0xffffffff, pbase, leader + Int32(1))
                        sm0 = UInt32(0); sm1 = UInt32(0); self_c8 = false; cj_em = Int32(0); sh_em = Int32(0); hasx_em = false; xb_em = Int32(0)
                        if live
                            ent_e = cjf_c[e]; pos = g_off + pbase + Int32(count_ones(bal & lmask)) + Int32(1)
                            cjw[pos] = ent_e; _store_u16_aligned!(m8w, pos, m16_e)
                            if (ent_e & UInt32(1)) != UInt32(0); xe = xid_c[e]; xidw[pos] = xe; xb_em = (xe - Int32(1)) * Int32(8); end
                            if DO_SPLIT
                                m16_f, sm0, sm1, self_c8, cj_em, sh_em, hasx_em = _split_entry_slow_masks(ent_e, m16_e, S, xb_em, masks_c)
                                _store_u16_aligned!(m8w_fast, pos, m16_f)
                            end
                        end
                        DO_SPLIT && _emit_slow_tiles_warp!(slow_tiles, slow_cap, counts, masks_c,
                                                           S, lane, sm0, sm1, self_c8, cj_em, sh_em, hasx_em, xb_em, vns)
                    end
                    base += Int32(256)
                end
            end
        end
        sync_threads()
        HAS_ERR && tid == Int32(0) && counts[CL_ERR] != Int32(0) && _latch_err_state!(err_state, counts, err_sec)
    end
    return
end

