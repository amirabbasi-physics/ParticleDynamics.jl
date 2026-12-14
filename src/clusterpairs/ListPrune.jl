# =========================
#   Tight-AABB Dynamic-Queue Exact Prune, General Prune & Working-List Compaction
# =========================
# Single-pass 1-thread-per-J_4 dynamic-queue exact F32-shift pruning (`_prune_aabb_f32_kernel!`,
# `_update_bbox_f32_kernel!`), general F32/F64 distance pruning (`_prune_only_kernel_fast!`),
# and working-list compaction (`_compact_from_cjf_kernel!`, `compact!`, `finish_prune!`).

# ---------- tight per-J_4 / C_4 AABB update & dynamic exact F32-shift prune ----------
function _update_bbox_f32_kernel!(bb_lo, bb_hi, cntc, posq, nc::Int32, nsmax::Int32)
    g = (blockIdx().x - Int32(1)) * blockDim().x + (threadIdx().x - Int32(1))
    @inbounds g < nsmax && (cntc[g + Int32(1)] = Int32(0))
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

@inline function _prune_hit_ai(si_posq, idx::Int32,
                               nx0::Float32, ny0::Float32, nz0::Float32, m0j::Float32,
                               nx1::Float32, ny1::Float32, nz1::Float32, m1j::Float32,
                               nx2::Float32, ny2::Float32, nz2::Float32, m2j::Float32,
                               nx3::Float32, ny3::Float32, nz3::Float32, m3j::Float32)
    ip = _lds_v4f32(si_posq, idx)
    return (muladd(ip[3], nz0, muladd(ip[2], ny0, muladd(ip[1], nx0, ip[4]))) < m0j) |
           (muladd(ip[3], nz1, muladd(ip[2], ny1, muladd(ip[1], nx1, ip[4]))) < m1j) |
           (muladd(ip[3], nz2, muladd(ip[2], ny2, muladd(ip[1], nx2, ip[4]))) < m2j) |
           (muladd(ip[3], nz3, muladd(ip[2], ny3, muladd(ip[1], nx3, ip[4]))) < m3j)
end

# Lean warp-cooperative drain for rare slow-path entries (`sh_id == 27` periodic MIC, periodic
# self-images `sh_id != 13`, or huge sparse self-clusters with `diag2 >= rp2_acc`). Handles both
# normal `slow_e[1..nslow]` and `nslow > 256` overflow via direct range scan (using exact
# complement `is_slow` of the fast path so entries are never double-counted).
@inline function _drain_slow_prune!(m8o, slow_e, nslow::Int32, ea::Int32, eb::Int32, S::Int32,
                                    self_fl::UInt32, si_posq, ssh, posq, cjf_c, m8f, xid_c, masks_c,
                                    smeta, ci0::Int32, wid::Int32, lane::Int32, ti::Int32, tj4::Int32,
                                    box, vt::Val{TRI}) where {TRI}
    wadd = Int32(0)
    @inbounds begin
        b4 = _lds_v4f32(ssh, Int32(33))
        bx = b4[1]; by = b4[2]; bz = b4[3]
        rp2_s = smeta[4]; cx = smeta[1]; cy = smeta[2]; cz = smeta[3]
        ovf = nslow > Int32(256)
        q = ovf ? (ea + Int32(1) + wid) : (wid + Int32(1))
        qlim = ovf ? eb : nslow
        while q <= qlim
            e_s = ovf ? q : slow_e[q]
            ent_s = cjf_c[e_s]
            cj_s = Int32(ent_s >> Int32(6))
            sh_s = Int32((ent_s >> Int32(1)) & UInt32(31))
            m16_s = _ldg_u16_aligned(m8f, e_s)
            is_diag_s = (cj_s >> Int32(3)) == S
            diag_fast_s = is_diag_s & (sh_s == Int32(13)) & (((self_fl >> (cj_s & Int32(7))) & UInt32(1)) != UInt32(0))
            is_slow = !ovf || ((m16_s != UInt16(0)) & ((sh_s >= Int32(27)) | (is_diag_s & !diag_fast_s)))
            if is_slow
                hasx_s = (ent_s & UInt32(1)) != UInt32(0)
                use_shift = sh_s < Int32(27)
                sx = -cx; sy = -cy; sz = -cz
                if use_shift
                    shv = _lds_v4f32(ssh, sh_s + Int32(1))
                    sx = shv[1]; sy = shv[2]; sz = shv[3]
                end
                xb_s = hasx_s ? (xid_c[e_s] - Int32(1)) * Int32(8) : Int32(0)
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
                            if !use_shift
                                dx, dy, dz = _mic_tri_or_ortho(dx, dy, dz, bx, by, bz, box, vt)
                            end
                            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                            ok = ((cj_s != ci0 + kk) | (tj > ti)) & (r2 < Inf32)
                            ex = hasx_s ? (((masks_c[xb_s + kk + Int32(1)] >> (ti * Int32(8) + tj)) & UInt64(1)) != UInt64(0)) : false
                            vote_any_sync(0xffffffff, ok & ((r2 < rp2_s) | ex)) && (mw |= UInt32(1) << kk)
                        end
                        out_s |= unsafe_trunc(UInt16, mw) << (h << Int32(3))
                    end
                end
                if lane == Int32(0)
                    _store_u16_aligned!(m8o, e_s, out_s)
                    wadd += (out_s != UInt16(0)) ? Int32(1) : Int32(0)
                end
            end
            q += (blockDim().x >> Int32(5))
        end
    end
    return wadd
end

# 8-warp (256-thread) single-pass 1-thread-per-J_4 dynamic exact F32-shift pruning kernel:
# - Prologue shifts the super-cluster's 64 atoms to its local origin, builds 8 exact C_8 AABBs
#   in SMEM (`s_ilo`/`s_ihi`), resolves self-cluster (`cj == ci0 + k`) upper-triangle live bits
#   whenever `diag2 < rp2_acc` (`sh_ctl[4]`), and fuses `-c` into `ssh[1..27]`.
# - Dynamic 16-entry per-warp work queue (`sh_ctl[2]`) eliminates tail-chunk barrier stalls.
# - Each thread owns 1 J_4 half-cluster: fast-path handles all off-diagonal entries AND all
#   compact diagonal (`sh_id == 13`) entries (setting `nslow == 0` on 100% of real MD blocks,
#   completely skipping `_drain_slow_prune!` and 1 CTA barrier), culls far tiles via tight
#   `J_4` vs `C_8` AABB (`~34%` rejected, skipping `posq` completely whenever `unk8 == 0`), runs
#   fully unrolled `1 | (2,3) | (4,5) | (6,7,8)` 3-FFMA early-exit exact checks, and defers
#   exclusion-mask checks (`rem_ex = mh & ~acc8`) out of the hot Stage-1 AABB loop.
# - Rare `sh_id == 27` / periodic-self / huge-sparse-cluster entries drain via `_drain_slow_prune!`.
@inline function _prune_aabb_f32_body!(m8o, cntc, posq, bb_lo, bb_hi, scio, sc_len, cjf, m8f, xid, masks, counts,
                                       box, rp::Float32, rp_E::Float32, rp_M::Float32, cl_has_lj, sc_has_lj,
                                       nsplit_shift::Int32, ::Val{ZERO_NSLOW}, ::Val{RANGED}, vt::Val{TRI},
                                       vr::Val{ROLE}) where {ZERO_NSLOW,RANGED,TRI,ROLE}
    S = blockIdx().x - Int32(1); part = blockIdx().y - Int32(1)
    @inbounds (S >= counts[CL_NS] || _list_invalid(counts)) && return
    tid = threadIdx().x - Int32(1); wid = tid >> Int32(5); lane = tid & Int32(31)

    si_posq = CuStaticSharedArray(UInt128, SUPER); ssh = CuStaticSharedArray(UInt128, 33)
    s_ilo = CuStaticSharedArray(UInt128, 8); s_ihi = CuStaticSharedArray(UInt128, 8)
    slow_e = CuStaticSharedArray(Int32, 256); swcnt = CuStaticSharedArray(Int32, 8)
    smeta = CuStaticSharedArray(Float32, 11); sh_ctl = CuStaticSharedArray(Int32, 4)

    scio_c = CUDA.Const(scio); sc_len_c = CUDA.Const(sc_len)
    cjf_c = CUDA.Const(cjf); xid_c = CUDA.Const(xid); masks_c = CUDA.Const(masks)
    cl_lj_c = ROLE ? CUDA.Const(cl_has_lj) : cl_has_lj
    g_base = S * Int32(SUPER)
    Lx, Ly, Lz = _box_lengths_T(Float32, box)
    rp_self = ROLE ? _fmin(rp, _fmin(rp_E, rp_M)) : rp

    @inbounds begin
        ZERO_NSLOW && S == Int32(0) && part == Int32(0) && tid == Int32(0) && (counts[CL_NSLOW] = Int32(0))
        e0 = scio_c[S + Int32(1)]
        ne = RANGED ? sc_len_c[S + Int32(1)] : (scio_c[S + Int32(2)] - e0)
        ea = e0 + ((ne * part) >> nsplit_shift)
        eb = e0 + ((ne * (part + Int32(1))) >> nsplit_shift)

        if tid < Int32(SUPER)
            p0 = _ldg_v4f32(posq, g_base + Int32(1))
            live0 = !isnan(p0[1])
            cx = live0 ? p0[1] : 0.0f0; cy = live0 ? p0[2] : 0.0f0; cz = live0 ? p0[3] : 0.0f0
            if tid == Int32(0)
                smeta[1] = cx; smeta[2] = cy; smeta[3] = cz
                sh_ctl[1] = Int32(0)
                sh_ctl[2] = ea + Int32(1)
                sh_ctl[3] = ea
            end
            p = _ldg_v4f32(posq, g_base + tid + Int32(1))
            px = p[1] - cx; py = p[2] - cy; pz = p[3] - cz
            r2i = muladd(px, px, muladd(py, py, pz * pz))
            _sts_v4f32!(si_posq, tid + Int32(1), (px, py, pz, r2i))
            live = !isnan(px)
            lx = live ? px : Inf32; ux = live ? px : -Inf32
            ly = live ? py : Inf32; uy = live ? py : -Inf32
            lz = live ? pz : Inf32; uz = live ? pz : -Inf32
            lx = _fmin(lx, shfl_xor_sync(0xffffffff, lx, UInt32(1))); ux = _fmax(ux, shfl_xor_sync(0xffffffff, ux, UInt32(1)))
            ly = _fmin(ly, shfl_xor_sync(0xffffffff, ly, UInt32(1))); uy = _fmax(uy, shfl_xor_sync(0xffffffff, uy, UInt32(1)))
            lz = _fmin(lz, shfl_xor_sync(0xffffffff, lz, UInt32(1))); uz = _fmax(uz, shfl_xor_sync(0xffffffff, uz, UInt32(1)))
            lx = _fmin(lx, shfl_xor_sync(0xffffffff, lx, UInt32(2))); ux = _fmax(ux, shfl_xor_sync(0xffffffff, ux, UInt32(2)))
            ly = _fmin(ly, shfl_xor_sync(0xffffffff, ly, UInt32(2))); uy = _fmax(uy, shfl_xor_sync(0xffffffff, uy, UInt32(2)))
            lz = _fmin(lz, shfl_xor_sync(0xffffffff, lz, UInt32(2))); uz = _fmax(uz, shfl_xor_sync(0xffffffff, uz, UInt32(2)))
            lx = _fmin(lx, shfl_xor_sync(0xffffffff, lx, UInt32(4))); ux = _fmax(ux, shfl_xor_sync(0xffffffff, ux, UInt32(4)))
            ly = _fmin(ly, shfl_xor_sync(0xffffffff, ly, UInt32(4))); uy = _fmax(uy, shfl_xor_sync(0xffffffff, uy, UInt32(4)))
            lz = _fmin(lz, shfl_xor_sync(0xffffffff, lz, UInt32(4))); uz = _fmax(uz, shfl_xor_sync(0xffffffff, uz, UInt32(4)))
            grp8 = lane & ~Int32(7)
            lb = vote_ballot_sync(0xffffffff, live)
            cbits = (lb >> grp8) & UInt32(0xff)
            if (lane & Int32(7)) == Int32(0)
                cid0 = tid >> Int32(3)
                if cbits == UInt32(0)
                    _sts_v4f32!(s_ilo, cid0 + Int32(1), (NaN32, NaN32, NaN32, NaN32))
                    _sts_v4f32!(s_ihi, cid0 + Int32(1), (NaN32, NaN32, NaN32, NaN32))
                else
                    _sts_v4f32!(s_ilo, cid0 + Int32(1), (lx, ly, lz, 0.0f0))
                    _sts_v4f32!(s_ihi, cid0 + Int32(1), (ux, uy, uz, 0.0f0))
                end
                Lmax = max(Lx, Ly, Lz)
                rp_acc = rp_self - eps(Float32) * 32.0f0 * (rp_self + Lmax)
                rp2_acc = rp_acc > 0.0f0 ? (rp_acc * rp_acc) : 0.0f0
                dx = ux - lx; dy = uy - ly; dz = uz - lz
                diag2 = cbits == UInt32(0) ? 0.0f0 : muladd(dx, dx, muladd(dy, dy, dz * dz))
                ok_c = (cbits == UInt32(0)) || (diag2 < rp2_acc)
                h0_l = count_ones(cbits & UInt32(0x0f)) >= 2
                h1_l = ((cbits & UInt32(0xf0)) != UInt32(0)) & (count_ones(cbits) >= 2)
                swcnt[cid0 + Int32(1)] = (ok_c ? (Int32(1) << cid0) : Int32(0)) |
                                         (h0_l ? (Int32(1) << (cid0 + Int32(8))) : Int32(0)) |
                                         (h1_l ? (Int32(1) << (cid0 + Int32(16))) : Int32(0))
            end
            mr = live ? r2i : 0.0f0
            mr = _fmax(mr, shfl_down_sync(0xffffffff, mr, UInt32(16)))
            mr = _fmax(mr, shfl_down_sync(0xffffffff, mr, UInt32(8)))
            mr = _fmax(mr, shfl_down_sync(0xffffffff, mr, UInt32(4)))
            mr = _fmax(mr, shfl_down_sync(0xffffffff, mr, UInt32(2)))
            mr = _fmax(mr, shfl_down_sync(0xffffffff, mr, UInt32(1)))
            lane == Int32(0) && (smeta[5 + wid] = mr)
        elseif wid == Int32(2)
            p0 = _ldg_v4f32(posq, g_base + Int32(1))
            live0 = !isnan(p0[1])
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
        wlive = Int32(0); h_e = lane & Int32(1); k_l = lane >> Int32(1)
        i_sc_lj = ROLE ? UInt32(sc_has_lj[S + Int32(1)]) : UInt32(0xff)

        while true
            base_e = Int32(0)
            if lane == Int32(0)
                base_e = _fetch_add_blk!(pointer(sh_ctl, 2), Int32(16))
            end
            base_e = shfl_sync(0xffffffff, base_e, UInt32(1))
            base_e > eb && break

            e_g = base_e + k_l
            in_b = e_g <= eb
            ent = in_b ? cjf_c[e_g] : UInt32(0)
            m16 = in_b ? _ldg_u16_aligned(m8f, e_g) : UInt16(0)
            cj = Int32(ent >> Int32(6))
            sh_id = Int32((ent >> Int32(1)) & UInt32(31))
            is_diag = (cj >> Int32(3)) == S
            fast = in_b & (m16 != UInt16(0)) & (sh_id < Int32(27))
            acc8 = UInt32(0)
            if fast && is_diag
                sfl = reinterpret(UInt32, sh_ctl[4])
                k_self = cj & Int32(7)
                if (sh_id == Int32(13)) & (((sfl >> k_self) & UInt32(1)) != UInt32(0))
                    sb = UInt32(1) << k_self
                    mh0 = h_e == Int32(0) ? UInt32(m16 & UInt16(0xff)) : UInt32(m16 >> Int32(8))
                    if (mh0 & sb) != UInt32(0)
                        sh_off = h_e == Int32(0) ? (k_self + Int32(8)) : (k_self + Int32(16))
                        (((sfl >> sh_off) & UInt32(1)) != UInt32(0)) && (acc8 = sb)
                    end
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
                    unk8 = UInt32(0); rp2_rej_L = smeta[6]; rp2_acc_min = smeta[11]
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
                        rp2_dot = smeta[5]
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
                            hit = false
                            if _prune_hit_ai(si_posq, kb + Int32(1), nx0, ny0, nz0, q0j, nx1, ny1, nz1, q1j, nx2, ny2, nz2, q2j, nx3, ny3, nz3, q3j)
                                hit = true
                            elseif _prune_hit_ai(si_posq, kb + Int32(2), nx0, ny0, nz0, q0j, nx1, ny1, nz1, q1j, nx2, ny2, nz2, q2j, nx3, ny3, nz3, q3j) |
                                   _prune_hit_ai(si_posq, kb + Int32(3), nx0, ny0, nz0, q0j, nx1, ny1, nz1, q1j, nx2, ny2, nz2, q2j, nx3, ny3, nz3, q3j)
                                hit = true
                            elseif _prune_hit_ai(si_posq, kb + Int32(4), nx0, ny0, nz0, q0j, nx1, ny1, nz1, q1j, nx2, ny2, nz2, q2j, nx3, ny3, nz3, q3j) |
                                   _prune_hit_ai(si_posq, kb + Int32(5), nx0, ny0, nz0, q0j, nx1, ny1, nz1, q1j, nx2, ny2, nz2, q2j, nx3, ny3, nz3, q3j)
                                hit = true
                            elseif _prune_hit_ai(si_posq, kb + Int32(6), nx0, ny0, nz0, q0j, nx1, ny1, nz1, q1j, nx2, ny2, nz2, q2j, nx3, ny3, nz3, q3j) |
                                   _prune_hit_ai(si_posq, kb + Int32(7), nx0, ny0, nz0, q0j, nx1, ny1, nz1, q1j, nx2, ny2, nz2, q2j, nx3, ny3, nz3, q3j) |
                                   _prune_hit_ai(si_posq, kb + Int32(8), nx0, ny0, nz0, q0j, nx1, ny1, nz1, q1j, nx2, ny2, nz2, q2j, nx3, ny3, nz3, q3j)
                                hit = true
                            end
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
                else
                    _store_u16_aligned!(m8o, e_g, UInt16(0))
                end
            end

            other_acc = shfl_xor_sync(0xffffffff, acc8, UInt32(1))
            live_out = false
            if fast && h_e == Int32(0)
                out_m = unsafe_trunc(UInt16, acc8 | (other_acc << Int32(8)))
                _store_u16_aligned!(m8o, e_g, out_m)
                live_out = out_m != UInt16(0)
            end
            dlbal = vote_ballot_sync(0xffffffff, live_out)
            lane == Int32(0) && (wlive += Int32(count_ones(dlbal)))
        end

        sync_threads()
        nslow = sh_ctl[1]
        if nslow > Int32(0)
            wadd = _drain_slow_prune!(m8o, slow_e, nslow, sh_ctl[3], eb, S, reinterpret(UInt32, sh_ctl[4]),
                                      si_posq, ssh, posq, cjf_c, m8f, xid_c, masks_c, smeta,
                                      S * Int32(CLUSTER), wid, lane, lane & Int32(7), lane >> Int32(3), box, vt)
            lane == Int32(0) && (wlive += wadd)
        end
        if lane == Int32(0) && wlive != Int32(0)
            Definitions.@red cntc[S + Int32(1)] += wlive
        end
    end
    return nothing
end

function _prune_aabb_f32_kernel!(m8o, cntc, posq, bb_lo, bb_hi, scio, cjf, m8f, xid, masks, counts, box, rp::Float32, nsplit_shift::Int32)
    _prune_aabb_f32_body!(m8o, cntc, posq, bb_lo, bb_hi, scio, scio, cjf, m8f, xid, masks, counts, box, rp, rp, rp, counts, counts, nsplit_shift, Val(false), Val(false), Val(false), Val(false))
    return
end

function _prune_aabb_f32_kernel!(m8o, cntc, posq, bb_lo, bb_hi, scio, cjf, m8f, xid, masks, counts, box, rp::Float32, nsplit_shift::Int32, vz::Val{ZERO_NSLOW}) where {ZERO_NSLOW}
    _prune_aabb_f32_body!(m8o, cntc, posq, bb_lo, bb_hi, scio, scio, cjf, m8f, xid, masks, counts, box, rp, rp, rp, counts, counts, nsplit_shift, vz, Val(false), Val(false), Val(false))
    return
end

function _prune_aabb_f32_kernel!(m8o, cntc, posq, bb_lo, bb_hi, sc_off, sc_len, cjf, m8f, xid, masks, counts, box, rp::Float32, nsplit_shift::Int32, vz::Val{ZERO_NSLOW}, vr::Val{RANGED}, vt::Val{TRI}) where {ZERO_NSLOW,RANGED,TRI}
    _prune_aabb_f32_body!(m8o, cntc, posq, bb_lo, bb_hi, sc_off, sc_len, cjf, m8f, xid, masks, counts, box, rp, rp, rp, counts, counts, nsplit_shift, vz, vr, vt, Val(false))
    return
end

function _prune_aabb_f32_kernel!(m8o, cntc, posq, bb_lo, bb_hi, sc_off, sc_len, cjf, m8f, xid, masks, counts, box, rp::Float32, rp_E::Float32, rp_M::Float32, cl_has_lj, sc_has_lj, nsplit_shift::Int32, vz::Val{ZERO_NSLOW}, vr::Val{RANGED}, vt::Val{TRI}, vrl::Val{ROLE}) where {ZERO_NSLOW,RANGED,TRI,ROLE}
    _prune_aabb_f32_body!(m8o, cntc, posq, bb_lo, bb_hi, sc_off, sc_len, cjf, m8f, xid, masks, counts, box, rp, rp_E, rp_M, cl_has_lj, sc_has_lj, nsplit_shift, vz, vr, vt, vrl)
    return
end

# ---------- general F32/F64 distance-only pruning kernel (256-thread 4-slice, bbox PBC hoist) ----------

@inline function _prune_only_fast_body!(m8o, xs::AbstractVector{T}, ys::AbstractVector{T}, zs::AbstractVector{T}, qs,
                                        scio, sc_len, cjf, m8f, xid, masks, counts, box, rp2::T, nsplit::Int32,
                                        ::Val{NSLICE}, ::Val{SPLIT}, ::Val{RANGED}, ::Val{TRI}) where {T,NSLICE,SPLIT,RANGED,TRI}
    Lx, Ly, Lz = _box_lengths_T(T, box)
    tid = threadIdx().x - Int32(1)
    slice = NSLICE == 1 ? Int32(0) : (tid >> Int32(6))
    ltid = NSLICE == 1 ? tid : (tid & Int32(63))
    ti = ltid & Int32(7); tj = ltid >> Int32(3); w = ltid >> Int32(5); lane = ltid & Int32(31)
    S = SPLIT ? (blockIdx().x - Int32(1)) ÷ nsplit : blockIdx().x - Int32(1)
    @inbounds (S >= counts[CL_NS] || _list_invalid(counts)) && return
    sx = CuStaticSharedArray(NTuple{4,T}, SUPER)
    sbb = CuStaticSharedArray(T, 12)
    xs = CUDA.Const(xs); ys = CUDA.Const(ys); zs = CUDA.Const(zs); qs = CUDA.Const(qs)
    scio = CUDA.Const(scio); sc_len = CUDA.Const(sc_len); cjf = CUDA.Const(cjf); m8f = CUDA.Const(m8f)
    xid = CUDA.Const(xid); masks = CUDA.Const(masks)
    @inbounds begin
        if slice == Int32(0)
            a = S * Int32(SUPER) + ltid + Int32(1)
            xi0 = xs[a]; yi0 = ys[a]; zi0 = zs[a]
            sx[ltid + Int32(1)] = (xi0, yi0, zi0, zero(T))
            lx = isnan(xi0) ? T(Inf) : xi0; ux = isnan(xi0) ? T(-Inf) : xi0
            ly = isnan(yi0) ? T(Inf) : yi0; uy = isnan(yi0) ? T(-Inf) : yi0
            lz = isnan(zi0) ? T(Inf) : zi0; uz = isnan(zi0) ? T(-Inf) : zi0
            for off in (UInt32(16), UInt32(8), UInt32(4), UInt32(2), UInt32(1))
                lx = min(lx, shfl_down_sync(0xffffffff, lx, off))
                ux = max(ux, shfl_down_sync(0xffffffff, ux, off))
                ly = min(ly, shfl_down_sync(0xffffffff, ly, off))
                uy = max(uy, shfl_down_sync(0xffffffff, uy, off))
                lz = min(lz, shfl_down_sync(0xffffffff, lz, off))
                uz = max(uz, shfl_down_sync(0xffffffff, uz, off))
            end
            if lane == Int32(0)
                b = w * Int32(6)
                sbb[b + Int32(1)] = lx; sbb[b + Int32(2)] = ux
                sbb[b + Int32(3)] = ly; sbb[b + Int32(4)] = uy
                sbb[b + Int32(5)] = lz; sbb[b + Int32(6)] = uz
            end
        end
        sync_threads()
        if tid == Int32(0)
            hx0 = T(0.5) * Lx; hy0 = T(0.5) * Ly; hz0 = T(0.5) * Lz
            minx = min(sbb[1], sbb[7]);  maxx = max(sbb[2], sbb[8])
            miny = min(sbb[3], sbb[9]);  maxy = max(sbb[4], sbb[10])
            minz = min(sbb[5], sbb[11]); maxz = max(sbb[6], sbb[12])
            shx0 = T(0.5) * (maxx - minx) + eps(T) * T(8) * max(Lx, max(abs(minx), abs(maxx)))
            shy0 = T(0.5) * (maxy - miny) + eps(T) * T(8) * max(Ly, max(abs(miny), abs(maxy)))
            shz0 = T(0.5) * (maxz - minz) + eps(T) * T(8) * max(Lz, max(abs(minz), abs(maxz)))
            sbb[1] = T(0.5) * (minx + maxx); sbb[2] = T(0.5) * (miny + maxy); sbb[3] = T(0.5) * (minz + maxz)
            sbb[4] = hx0 - shx0; sbb[5] = hy0 - shy0; sbb[6] = hz0 - shz0
            sbb[7] = hx0; sbb[8] = hy0; sbb[9] = hz0
            sbb[10] = one(T) / Lx; sbb[11] = one(T) / Ly; sbb[12] = one(T) / Lz
        end
        sync_threads()
        scx = sbb[1]; scy = sbb[2]; scz = sbb[3]
        limx = sbb[4]; limy = sbb[5]; limz = sbb[6]
        rp2 = rp2 + eps(T) * (T(16) * sqrt(rp2) * max(Lx, Ly, Lz) + T(16) * rp2)
        e0 = scio[S + 1]; ne = RANGED ? sc_len[S + 1] : (scio[S + 2] - e0)
        if SPLIT
            part = (blockIdx().x - Int32(1)) % nsplit
            ea = e0 + (ne * part) ÷ nsplit; eb = e0 + (ne * (part + Int32(1))) ÷ nsplit
        else
            ea = e0; eb = e0 + ne
        end
        S8 = S * Int32(8)
        for e in (ea + Int32(1) + slice):Int32(NSLICE):eb
            imask = UInt32(m8f[Int32(2) * e - Int32(1) + w])
            pm = UInt32(0)
            if imask != UInt32(0)
                ent = cjf[e]; cj = Int32(ent >> 6); hasx = (ent & UInt32(1)) != UInt32(0)
                js = cj * Int32(CLUSTER) + tj + Int32(1)
                xj = xs[js]; yj = ys[js]; zj = zs[js]
                offdiag = (cj >> Int32(3)) != S
                if !hasx && offdiag && !TRI
                    need_pbc = vote_any_sync(0xffffffff, (abs(scx - xj) > limx) | (abs(scy - yj) > limy) | (abs(scz - zj) > limz))
                    if !need_pbc
                        Base.Cartesian.@nexprs 8 c -> begin
                            if (imask >> (c - 1)) & UInt32(1) != UInt32(0)
                                xi, yi, zi, _ = sx[(c - 1) * 8 + ti + 1]
                                dx = xi - xj; dy = yi - yj; dz = zi - zj
                                pm |= ifelse(vote_any_sync(0xffffffff, muladd(dx, dx, muladd(dy, dy, dz * dz)) < rp2), UInt32(1) << (c - 1), UInt32(0))
                            end
                        end
                    else
                        hx = sbb[7]; hy = sbb[8]; hz = sbb[9]; Lx2 = T(2) * hx; Ly2 = T(2) * hy; Lz2 = T(2) * hz
                        iLx = sbb[10]; iLy = sbb[11]; iLz = sbb[12]
                        while imask != UInt32(0)
                            c0 = Int32(trailing_zeros(imask)); imask &= imask - UInt32(1)
                            xi, yi, zi, _ = sx[c0 * Int32(8) + ti + Int32(1)]
                            dx = xi - xj; dy = yi - yj; dz = zi - zj
                            if vote_any_sync(0xffffffff, (abs(dx) > hx) | (abs(dy) > hy) | (abs(dz) > hz))
                                dx = muladd(-Lx2, round(dx * iLx), dx); dy = muladd(-Ly2, round(dy * iLy), dy); dz = muladd(-Lz2, round(dz * iLz), dz)
                            end
                            pm |= ifelse(vote_any_sync(0xffffffff, muladd(dx, dx, muladd(dy, dy, dz * dz)) < rp2), UInt32(1) << c0, UInt32(0))
                        end
                    end
                else
                    hx = sbb[7]; hy = sbb[8]; hz = sbb[9]; Lx2 = T(2) * hx; Ly2 = T(2) * hy; Lz2 = T(2) * hz
                    iLx = sbb[10]; iLy = sbb[11]; iLz = sbb[12]
                    xb = hasx ? (xid[e] - Int32(1)) * Int32(8) : Int32(0)
                    while imask != UInt32(0)
                        c0 = Int32(trailing_zeros(imask)); imask &= imask - UInt32(1)
                        xi, yi, zi, _ = sx[c0 * Int32(8) + ti + Int32(1)]
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        if TRI
                            dx, dy, dz = Definitions.triclinic_delta(Definitions.triclinic_box_from_geom(box, T), dx, dy, dz)
                        elseif vote_any_sync(0xffffffff, (abs(dx) > hx) | (abs(dy) > hy) | (abs(dz) > hz))
                            dx = muladd(-Lx2, round(dx * iLx), dx); dy = muladd(-Ly2, round(dy * iLy), dy); dz = muladd(-Lz2, round(dz * iLz), dz)
                        end
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        ok = ((cj != S8 + c0) | (tj > ti)) & (r2 < T(Inf))
                        excluded = hasx ? (((masks[xb + c0 + Int32(1)] >> (ti * Int32(8) + tj)) & UInt64(1)) != UInt64(0)) : false
                        pm |= ifelse(vote_any_sync(0xffffffff, ok & ((r2 < rp2) | excluded)), UInt32(1) << c0, UInt32(0))
                    end
                end
            end
            lane == Int32(0) && (m8o[Int32(2) * e - Int32(1) + w] = UInt8(pm))
        end
    end
    return
end

function _prune_only_kernel_fast!(m8o, xs::AbstractVector{T}, ys::AbstractVector{T}, zs::AbstractVector{T}, qs,
                                  scio, cjf, m8f, xid, masks, counts, box, rp2::T, nsplit::Int32,
                                  vn::Val{NSLICE}, vs::Val{SPLIT}) where {T,NSLICE,SPLIT}
    _prune_only_fast_body!(m8o, xs, ys, zs, qs, scio, scio, cjf, m8f, xid, masks, counts, box, rp2, nsplit, vn, vs, Val(false), Val(false))
    return
end

function _prune_only_kernel_fast!(m8o, xs::AbstractVector{T}, ys::AbstractVector{T}, zs::AbstractVector{T}, qs,
                                  sc_off, sc_len, cjf, m8f, xid, masks, counts, box, rp2::T, nsplit::Int32,
                                  vn::Val{NSLICE}, vs::Val{SPLIT}, vr::Val{RANGED}, vt::Val{TRI}) where {T,NSLICE,SPLIT,RANGED,TRI}
    _prune_only_fast_body!(m8o, xs, ys, zs, qs, sc_off, sc_len, cjf, m8f, xid, masks, counts, box, rp2, nsplit, vn, vs, vr, vt)
    return
end

# ---------- fast working-list compaction ----------
@inline function _compact_from_cjf_body!(cnt, cjw, m8w, xidw, sciw, counts, cjf, m8, xido, scio, sc_len,
                                         ::Val{FILL}, ::Val{RANGED}) where {FILL,RANGED}
    lane = (threadIdx().x - Int32(1)) & Int32(31)
    S = (blockIdx().x - Int32(1)) * (blockDim().x >> Int32(5)) + ((threadIdx().x - Int32(1)) >> Int32(5)) + Int32(1)
    counts_c = CUDA.Const(counts)
    @inbounds begin
        if S > counts_c[CL_NS] || _list_invalid(counts_c)
            (!FILL && lane == Int32(0) && S <= length(cnt)) && (cnt[S] = Int32(0))
            return
        end
    end
    cjf_c = CUDA.Const(cjf); xido_c = CUDA.Const(xido)
    scio_c = CUDA.Const(scio); sc_len_c = CUDA.Const(sc_len); sciw_c = CUDA.Const(sciw)
    @inbounds begin
        e0 = scio_c[S]; e1 = RANGED ? (e0 + sc_len_c[S]) : scio_c[S + Int32(1)]
        out = FILL ? sciw_c[S] : Int32(0)
        n_target = FILL ? (sciw_c[S + Int32(1)] - out) : Int32(-1)
        if FILL && n_target == Int32(0)
            return
        end
        if FILL && n_target == (e1 - e0)
            e = e0 + lane + Int32(1)
            p = out + lane + Int32(1)
            while e <= e1
                m16 = _ldg_u16_aligned(m8, e)
                ent = cjf_c[e]
                cjw[p] = ent
                _store_u16_aligned!(m8w, p, m16)
                (ent & UInt32(1)) != UInt32(0) && (xidw[p] = xido_c[e])
                e += Int32(32); p += Int32(32)
            end
            return
        end
        n = Int32(0)
        lmask = (UInt32(1) << lane) - UInt32(1)
        base = e0
        while base < e1
            ea = base + lane + Int32(1)
            eb = ea + Int32(32)
            m16_a = ea <= e1 ? _ldg_u16_aligned(m8, ea) : UInt16(0)
            ent_a = (FILL && ea <= e1) ? cjf_c[ea] : UInt32(0)
            m16_b = eb <= e1 ? _ldg_u16_aligned(m8, eb) : UInt16(0)
            ent_b = (FILL && eb <= e1) ? cjf_c[eb] : UInt32(0)

            live_a = m16_a != UInt16(0)
            bal_a = vote_ballot_sync(0xffffffff, live_a)
            if bal_a != UInt32(0)
                if FILL && live_a
                    pos = out + n + (bal_a == UInt32(0xffffffff) ? lane : Int32(count_ones(bal_a & lmask))) + Int32(1)
                    cjw[pos] = ent_a
                    _store_u16_aligned!(m8w, pos, m16_a)
                    (ent_a & UInt32(1)) != UInt32(0) && (xidw[pos] = xido_c[ea])
                end
                n += Int32(count_ones(bal_a))
                if FILL && n >= n_target
                    break
                end
            end

            live_b = m16_b != UInt16(0)
            bal_b = vote_ballot_sync(0xffffffff, live_b)
            if bal_b != UInt32(0)
                if FILL && live_b
                    pos = out + n + (bal_b == UInt32(0xffffffff) ? lane : Int32(count_ones(bal_b & lmask))) + Int32(1)
                    cjw[pos] = ent_b
                    _store_u16_aligned!(m8w, pos, m16_b)
                    (ent_b & UInt32(1)) != UInt32(0) && (xidw[pos] = xido_c[eb])
                end
                n += Int32(count_ones(bal_b))
                if FILL && n >= n_target
                    break
                end
            end
            base += Int32(64)
        end
        (!FILL && lane == Int32(0)) && (cnt[S] = n)
        (!FILL && S == Int32(1) && lane == Int32(0)) && (counts[CL_NSLOW] = Int32(0))
    end
    return
end

function _compact_from_cjf_kernel!(cnt, cjw, m8w, xidw, sciw, counts, cjf, m8, xido, scio, vf::Val{FILL}) where {FILL}
    _compact_from_cjf_body!(cnt, cjw, m8w, xidw, sciw, counts, cjf, m8, xido, scio, scio, vf, Val(false))
    return
end

function _compact_from_cjf_kernel!(cnt, cjw, m8w, xidw, sciw, counts, cjf, m8, xido, sc_off, sc_len,
                                   vf::Val{FILL}, vr::Val{RANGED}) where {FILL,RANGED}
    _compact_from_cjf_body!(cnt, cjw, m8w, xidw, sciw, counts, cjf, m8, xido, sc_off, sc_len, vf, vr)
    return
end

function compact!(L::ClusterPairList{T}, m8, sci, cj, m8w, xid;
                  err_state=nothing, err_sec::Int64=Int64(0)) where {T}
    NS = L.NSmax
    NS == 0 && return nothing
    has_err = err_state !== nothing; err_arg = has_err ? err_state : L.counts
    if L.c_size == Int32(4)
        do_split = (T === Float32 && m8w === L.m8w && L.slow_cap > 0)
        @cuda threads=32 blocks=NS _compact_c4_split_kernel!(
            L.cntc, cj, m8w, L.m8w_fast, xid, L.slow_tiles, Int32(L.slow_cap), sci, L.counts,
            L.cjf, m8, L.xido, L.masks16, L.sc_off, L.sc_len, err_arg, err_sec, Val(false), Val(false), Val(false))
        if NS <= 65536
            @cuda threads=256 blocks=1 _scan_sciw_1block_kernel!(sci, L.cntc, Int32(NS))
        else
            incl = scan!(L.scan_sc, L.cntc); t, b = _launch1(NS)
            @cuda threads=t blocks=b _offsets_kernel!(sci, incl)
        end
        @cuda threads=32 blocks=NS _compact_c4_split_kernel!(
            L.cntc, cj, m8w, L.m8w_fast, xid, L.slow_tiles, Int32(L.slow_cap), sci, L.counts,
            L.cjf, m8, L.xido, L.masks16, L.sc_off, L.sc_len, err_arg, err_sec, Val(true), Val(do_split), Val(has_err))
        if L.ranged_work && sci === L.sciw
            t, b = _launch1(NS)
            @cuda threads=t blocks=b _sync_ranged_from_sciw_kernel!(L.scw_off, L.scw_len, L.counts, L.sciw, Int32(NS))
        end
        return nothing
    end
    ranged = L.ranged_outer
    off_arg = ranged ? L.sc_off : L.scio; len_arg = ranged ? L.sc_len : L.scio; vr = Val(ranged)
    @cuda threads=32 blocks=NS _compact_from_cjf_kernel!(L.cntc, cj, m8w, xid, sci,
                                                         L.counts, L.cjf, m8, L.xido, off_arg, len_arg, Val(false), vr)
    if NS <= 65536
        @cuda threads=256 blocks=1 _scan_sciw_1block_kernel!(sci, L.cntc, Int32(NS))
    else
        incl = scan!(L.scan_sc, L.cntc); t, b = _launch1(NS)
        @cuda threads=t blocks=b _offsets_kernel!(sci, incl)
    end
    if T === Float32 && m8w === L.m8w && L.slow_cap > 0
        @cuda threads=32 blocks=NS _compact_from_cjf_split_kernel!(
            cj, m8w, L.m8w_fast, xid, L.slow_tiles, Int32(L.slow_cap), sci,
            L.counts, L.cjf, m8, L.xido, L.masks, off_arg, len_arg, err_arg, err_sec, vr, Val(has_err))
    else
        @cuda threads=32 blocks=NS _compact_from_cjf_kernel!(L.cntc, cj, m8w, xid, sci,
                                                             L.counts, L.cjf, m8, L.xido, off_arg, len_arg, Val(true), vr)
    end
    if L.ranged_work && sci === L.sciw
        t, b = _launch1(NS)
        @cuda threads=t blocks=b _sync_ranged_from_sciw_kernel!(L.scw_off, L.scw_len, L.counts, L.sciw, Int32(NS))
    end
    return nothing
end

function finish_prune!(L::ClusterPairList)
    compact!(L, L.m8o, L.sciw, L.cjw, L.m8w, L.xidw)
    if !isempty(L.edge_lists)
        L.c_size == Int32(4) ? _enqueue_build_all_edges_c4!(L; aabb_ready=false) : enqueue_build_all_edges!(L; aabb_ready=false)
    end
    L.prune_pending = false
    L.nprune += 1
    return L
end
