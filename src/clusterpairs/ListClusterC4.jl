# =========================
#   4x4 C_4 Supercluster Architecture (`SUPER_C4 = 32 = 8 x C_4`)
# =========================
# - 1-warp zero-barrier 32-atom bitonic sort (5 shuffle stages, analytical 1-shfl octant placement)
# - Fused `posq`/`ts`/`ts8`/`s6`/`s12`/`bb_lo`/`bb_hi`/`bcx_f` packing + 64-slot Mesh pair `sbcx`
# - Compact `UInt8` `m8f`/`m8o`/`m8w`/`m8w_fast` (1 B/entry) & `UInt16` `masks16` (4x4 masks)
# - Tight-AABB dynamic-queue exact `C_4` prune, fast/slow split compaction & `C_4` CSR edge lists

@inline function _owns_slot_pair_c4(si::Int32, sj::Int32)
    ci = si >> Int32(2); cj = sj >> Int32(2)
    Si = ci >> Int32(3); Sj = cj >> Int32(3)
    return Si != Sj ? _owns_sc_pair(Si, Sj) : ((ci < cj) | ((ci == cj) & ((si & Int32(3)) < (sj & Int32(3)))))
end

# 1-warp zero-barrier 32-element bitonic sort (15 `shfl_xor_sync`, 0 SMEM, 0 `sync_threads()`).
@inline function _bitonic_sort32(g::Int32, k::T, idx::Int32, t::Int32) where {T}
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(1), ((t & Int32(1)) == Int32(0)) == ((t & Int32(2)) == Int32(0)))
    up4 = (t & Int32(4)) == Int32(0)
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(2), ((t & Int32(2)) == Int32(0)) == up4)
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(1), ((t & Int32(1)) == Int32(0)) == up4)
    up8 = (t & Int32(8)) == Int32(0)
    for off in (UInt32(4), UInt32(2), UInt32(1))
        g, k, idx = _bitonic_step_warp(g, k, idx, off, ((t & unsafe_trunc(Int32, off)) == Int32(0)) == up8)
    end
    up16 = (t & Int32(16)) == Int32(0)
    for off in (UInt32(8), UInt32(4), UInt32(2), UInt32(1))
        g, k, idx = _bitonic_step_warp(g, k, idx, off, ((t & unsafe_trunc(Int32, off)) == Int32(0)) == up16)
    end
    for off in (UInt32(16), UInt32(8), UInt32(4), UInt32(2), UInt32(1))
        g, k, idx = _bitonic_step_warp(g, k, idx, off, (t & unsafe_trunc(Int32, off)) == Int32(0))
    end
    return g, k, idx
end

@inline function _bitonic_sort4_octant(g::Int32, k::T, idx::Int32, l::Int32) where {T}
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(1), ((l & Int32(1)) == Int32(0)) == ((l & Int32(2)) == Int32(0)))
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(2), (l & Int32(2)) == Int32(0))
    return _bitonic_step_warp(g, k, idx, UInt32(1), (l & Int32(1)) == Int32(0))
end

@inline function _c4_octant_range(oct::Int32, n0::Int32, q0::Int32, q1::Int32, q2::Int32, q3::Int32)
    q = oct >> Int32(1); hz = oct & Int32(1)
    q_start = q == Int32(0) ? Int32(0) : (q == Int32(1) ? q0 : (q == Int32(2) ? n0 : n0 + q2))
    q_len   = q == Int32(0) ? q0 : (q == Int32(1) ? q1 : (q == Int32(2) ? q2 : q3))
    m0 = (q_len + Int32(1)) >> Int32(1)
    return q_start + hz * m0, ifelse(hz == Int32(0), m0, q_len - m0)
end

@inline function _store_packed_bb!(bb, idx::Int32, lx::Float32, ux::Float32, ly::Float32, uy::Float32, lz::Float32, uz::Float32)
    @inbounds if lx == Inf32
        _stg_v4f32!(bb, idx, (NaN32, NaN32, NaN32, 0.0f0))
        _stg_v4f32!(bb, idx + Int32(1), (0.0f0, 0.0f0, 0.0f0, 0.0f0))
    else
        _stg_v4f32!(bb, idx, (0.5f0 * (lx + ux), 0.5f0 * (ly + uy), 0.5f0 * (lz + uz), 0.5f0 * (ux - lx)))
        _stg_v4f32!(bb, idx + Int32(1), (0.5f0 * (uy - ly), 0.5f0 * (uz - lz), 0.0f0, 0.0f0))
    end
    return nothing
end

@inline function _shfl_minmax3(lx::Float32, ux::Float32, ly::Float32, uy::Float32, lz::Float32, uz::Float32, off::UInt32)
    return _fmin(lx, shfl_xor_sync(0xffffffff, lx, off)), _fmax(ux, shfl_xor_sync(0xffffffff, ux, off)),
           _fmin(ly, shfl_xor_sync(0xffffffff, ly, off)), _fmax(uy, shfl_xor_sync(0xffffffff, uy, off)),
           _fmin(lz, shfl_xor_sync(0xffffffff, lz, off)), _fmax(uz, shfl_xor_sync(0xffffffff, uz, off))
end

# 64-thread CTA = 2 independent 32-lane `C_4` warps forming one 64-slot Mesh pair `M = blockIdx().x`.
# 0 `sync_threads()` during 3-pass sort, analytical octant shuffle, posq/static/AABB pack;
# only 1 `sync_threads()` at epilogue to merge the 64-slot Mesh pair center `sbcx/sbcy/sbcz[M]`.
function _cluster_assign_c4_pack_kernel!(perm, slot_of, xs, ys, zs, posq, qs, ts, ts8, s6s, s12s,
                                         bcx_f, bcy_f, bcz_f, sbcx, sbcy, sbcz, sbhx, sbhy, sbhz,
                                         bb_lo, bb_hi, out_order, order, sc_first, sc_n, counts, rx, ry, rz,
                                         q, typ, s6t, s12t, typ_map, has_lj_t, anc, box,
                                         ::Val{SEG_ZLJ}, ::Val{HAS_ANC}, ::Val{TRI}, ::Val{FUSE_STAT},
                                         ::Val{CHARGED}, ::Val{SEP}, ::Val{MIX}, ::Val{DISPTAB},
                                         ::Val{MASK_ZLJ}, ::Val{WRITE_TS8}) where {SEG_ZLJ,HAS_ANC,TRI,FUSE_STAT,CHARGED,SEP,MIX,DISPTAB,MASK_ZLJ,WRITE_TS8}
    M = blockIdx().x
    tid = threadIdx().x - Int32(1); wid = tid >> Int32(5); t = tid & Int32(31); w1 = wid + Int32(1)
    S = (M - Int32(1)) * Int32(2) + w1
    s = (S - Int32(1)) * Int32(SUPER_C4) + t + Int32(1)
    Tr = eltype(rx); Lx, Ly, Lz = _box_lengths_T(Tr, box)

    s_id = CuStaticSharedArray(Int32, (32, 2))
    s_rx = CuStaticSharedArray(Float32, (32, 2)); s_ry = CuStaticSharedArray(Float32, (32, 2)); s_rz = CuStaticSharedArray(Float32, (32, 2))
    s_ay = CuStaticSharedArray(Float32, (32, 2)); s_az = CuStaticSharedArray(Float32, (32, 2))
    s_lj = CuStaticSharedArray(Int32, (SEG_ZLJ ? 32 : 1, 2))
    s_pair = CuStaticSharedArray(Float32, (6, 2))

    rx_c = CUDA.Const(rx); ry_c = CUDA.Const(ry); rz_c = CUDA.Const(rz)
    typ_c = (SEG_ZLJ || FUSE_STAT) ? CUDA.Const(typ) : typ
    has_lj_t_c = SEG_ZLJ ? CUDA.Const(has_lj_t) : has_lj_t
    anc_c = HAS_ANC ? CUDA.Const(anc) : anc

    @inbounds begin
        M == Int32(1) && tid == Int32(0) && (counts[CL_NE] = Int32(0); counts[CL_NX] = Int32(0))
        if S > counts[CL_NS]
            perm[s] = Int32(0); xs[s] = NaN32; ys[s] = NaN32; zs[s] = NaN32
            _stg_v4f32!(posq, s, (NaN32, NaN32, NaN32, 0.0f0))
            if FUSE_STAT
                qs[s] = 0.0f0; t0 = MASK_ZLJ ? Int32(0) : Int32(1)
                ts[s] = t0; WRITE_TS8 && (ts8[s] = unsafe_trunc(UInt8, t0))
                if SEP || MIX || DISPTAB; s6s[s] = 0.0f0; s12s[s] = 0.0f0; end
            end
            t < Int32(CLUSTER) && _store_packed_bb!(bb_lo, ((S - Int32(1)) * Int32(CLUSTER) + t) * Int32(2) + Int32(1), Inf32, -Inf32, Inf32, -Inf32, Inf32, -Inf32)
            if t < Int32(4); c8 = (S - Int32(1)) * Int32(4) + t + Int32(1); bcx_f[c8] = 0.0f0; bcy_f[c8] = 0.0f0; bcz_f[c8] = 0.0f0; end
            if t == Int32(0)
                _store_packed_bb!(bb_hi, (S - Int32(1)) * Int32(2) + Int32(1), Inf32, -Inf32, Inf32, -Inf32, Inf32, -Inf32)
                s_pair[1, w1] = Inf32; s_pair[2, w1] = -Inf32; s_pair[3, w1] = Inf32; s_pair[4, w1] = -Inf32; s_pair[5, w1] = Inf32; s_pair[6, w1] = -Inf32
            end
        else
            n = sc_n[S]; ax = Inf32
            if t < n
                i = Int32(order[sc_first[S] + t + Int32(1)])
                if TRI
                    bt = Definitions.triclinic_box_from_geom(box, Tr)
                    fx, fy, fz = Definitions.cart_to_frac(bt, rx_c[i], ry_c[i], rz_c[i])
                    fx -= floor(fx); fy -= floor(fy); fz -= floor(fz)
                    xw, yw, zw = Definitions.frac_to_cart(bt, fx, fy, fz)
                    xt = Float32(xw); yt = Float32(yw); zt = Float32(zw)
                    ax = Float32(fx); ay = Float32(fy); az = Float32(fz)
                    if HAS_ANC
                        a = anc_c[i]
                        if a != i && isfinite(rx_c[a]) && isfinite(ry_c[a]) && isfinite(rz_c[a])
                            fax, fay, faz = Definitions.cart_to_frac(bt, rx_c[a], ry_c[a], rz_c[a])
                            fax -= floor(fax); fay -= floor(fay); faz -= floor(faz)
                            ax = abs(fx - fax) < Tr(0.25) ? Float32(fax) : ax
                            ay = abs(fy - fay) < Tr(0.25) ? Float32(fay) : ay
                            az = abs(fz - faz) < Tr(0.25) ? Float32(faz) : az
                        end
                    end
                else
                    xw = _build_wrap(rx_c[i], Lx); yw = _build_wrap(ry_c[i], Ly); zw = _build_wrap(rz_c[i], Lz)
                    xt = Float32(xw); yt = Float32(yw); zt = Float32(zw); ax = xt; ay = yt; az = zt
                    if HAS_ANC
                        a = anc_c[i]
                        if a != i
                            xa = _build_wrap(rx_c[a], Lx); ya = _build_wrap(ry_c[a], Ly); za = _build_wrap(rz_c[a], Lz)
                            if isfinite(xa) & isfinite(ya) & isfinite(za)
                                ax = Float32(_anc_wrap_key(xw, xa, Lx)); ay = Float32(_anc_wrap_key(yw, ya, Ly)); az = Float32(_anc_wrap_key(zw, za, Lz))
                            end
                        end
                    end
                end
                s_id[t + Int32(1), w1] = i
                s_rx[t + Int32(1), w1] = xt; s_ry[t + Int32(1), w1] = yt; s_rz[t + Int32(1), w1] = zt
                s_ay[t + Int32(1), w1] = ay; s_az[t + Int32(1), w1] = az
                SEG_ZLJ && (s_lj[t + Int32(1), w1] = has_lj_t_c[typ_c[i]] != UInt8(0) ? Int32(1) : Int32(0))
            end
            sync_warp()
            _, _, orig = _bitonic_sort32(t < n ? Int32(0) : Int32(1), ax, t, t)
            n0 = (n + Int32(1)) >> Int32(1); n1 = n - n0
            hx = t >= n ? Int32(2) : (t >= n0 ? Int32(1) : Int32(0))
            _, _, orig = _bitonic_sort32(hx, t < n ? s_ay[orig + Int32(1), w1] : Inf32, orig, t)
            q0 = (n0 + Int32(1)) >> Int32(1); q1 = n0 - q0; q2 = (n1 + Int32(1)) >> Int32(1); q3 = n1 - q2
            q_id = t >= n ? Int32(4) : (t < q0 ? Int32(0) : (t < n0 ? Int32(1) : (t < n0 + q2 ? Int32(2) : Int32(3))))
            _, _, orig = _bitonic_sort32(q_id, t < n ? s_az[orig + Int32(1), w1] : Inf32, orig, t)

            oct = t >> Int32(2); r = t & Int32(3)
            ost, olen = _c4_octant_range(oct, n0, q0, q1, q2, q3)
            o_sh = shfl_sync(0xffffffff, orig, unsafe_trunc(UInt32, (r < olen ? (ost + r) : Int32(0)) + Int32(1)))
            o = r < olen ? o_sh : Int32(-1)
            if SEG_ZLJ
                g_oct = o < Int32(0) ? Int32(2) : (Int32(1) - s_lj[o + Int32(1), w1])
                _, _, o = _bitonic_sort4_octant(g_oct, o < Int32(0) ? Inf32 : s_az[o + Int32(1), w1], o, r)
            end

            if o >= Int32(0)
                pi = s_id[o + Int32(1), w1]; x = s_rx[o + Int32(1), w1]; y = s_ry[o + Int32(1), w1]; z = s_rz[o + Int32(1), w1]
                slot_of[pi] = (S - Int32(1)) * Int32(SUPER_C4) + t
            else
                pi = Int32(0); x = NaN32; y = NaN32; z = NaN32
            end
            perm[s] = pi
            if FUSE_STAT
                if pi == Int32(0)
                    _stg_v4f32!(posq, s, (NaN32, NaN32, NaN32, 0.0f0))
                    t0 = MASK_ZLJ ? Int32(0) : Int32(1); ts[s] = t0; WRITE_TS8 && (ts8[s] = unsafe_trunc(UInt8, t0))
                    (SEP || MIX || DISPTAB) && (s6s[s] = 0.0f0; s12s[s] = 0.0f0)
                else
                    qi = CHARGED ? Float32(q[pi]) : 0.0f0
                    _stg_v4f32!(posq, s, (x, y, z, qi))
                    ty = typ_c[pi]; t_out = MASK_ZLJ ? typ_map[ty] : ty
                    ts[s] = t_out; WRITE_TS8 && (ts8[s] = unsafe_trunc(UInt8, t_out))
                    SEP ? (s6s[s] = s6t[ty]; s12s[s] = s12t[ty]) : (DISPTAB ? (s6s[s] = s6t[ty]) : (MIX && (s6s[s] = s6t[pi])))
                end
            else
                _stg_v4f32!(posq, s, (x, y, z, 0.0f0))
            end

            bal_o = vote_ballot_sync(0xffffffff, pi != Int32(0))
            pi != Int32(0) && (out_order[sc_first[S] + Int32(count_ones(bal_o & ((UInt32(1) << t) - UInt32(1)))) + Int32(1)] = pi)

            live = (pi != Int32(0)) & !isnan(x) & !isnan(y) & !isnan(z)
            lx = live ? x : Inf32; ux = live ? x : -Inf32
            ly = live ? y : Inf32; uy = live ? y : -Inf32
            lz = live ? z : Inf32; uz = live ? z : -Inf32
            lx, ux, ly, uy, lz, uz = _shfl_minmax3(lx, ux, ly, uy, lz, uz, UInt32(1))
            lx, ux, ly, uy, lz, uz = _shfl_minmax3(lx, ux, ly, uy, lz, uz, UInt32(2))
            r == Int32(0) && _store_packed_bb!(bb_lo, ((S - Int32(1)) * Int32(CLUSTER) + oct) * Int32(2) + Int32(1), lx, ux, ly, uy, lz, uz)
            lx, ux, ly, uy, lz, uz = _shfl_minmax3(lx, ux, ly, uy, lz, uz, UInt32(4))
            if (t & Int32(7)) == Int32(0)
                c8 = (S - Int32(1)) * Int32(4) + (t >> Int32(3)) + Int32(1)
                if lx == Inf32
                    bcx_f[c8] = 0.0f0; bcy_f[c8] = 0.0f0; bcz_f[c8] = 0.0f0
                else
                    cx8 = 0.5f0 * (lx + ux); cy8 = 0.5f0 * (ly + uy); cz8 = 0.5f0 * (lz + uz)
                    if TRI
                        fcx, fcy, fcz = Definitions.cart_to_frac(Definitions.triclinic_box_from_geom(box, Float32), cx8, cy8, cz8)
                        bcx_f[c8] = fcx; bcy_f[c8] = fcy; bcz_f[c8] = fcz
                    else
                        LxF = Float32(Lx); LyF = Float32(Ly); LzF = Float32(Lz)
                        bcx_f[c8] = 0.5f0 * (ux - lx) < 0.35f0 * LxF ? cx8 / LxF : 0.0f0
                        bcy_f[c8] = 0.5f0 * (uy - ly) < 0.35f0 * LyF ? cy8 / LyF : 0.0f0
                        bcz_f[c8] = 0.5f0 * (uz - lz) < 0.35f0 * LzF ? cz8 / LzF : 0.0f0
                    end
                end
            end
            lx, ux, ly, uy, lz, uz = _shfl_minmax3(lx, ux, ly, uy, lz, uz, UInt32(8))
            lx, ux, ly, uy, lz, uz = _shfl_minmax3(lx, ux, ly, uy, lz, uz, UInt32(16))
            if t == Int32(0)
                _store_packed_bb!(bb_hi, (S - Int32(1)) * Int32(2) + Int32(1), lx, ux, ly, uy, lz, uz)
                s_pair[1, w1] = lx; s_pair[2, w1] = ux; s_pair[3, w1] = ly
                s_pair[4, w1] = uy; s_pair[5, w1] = lz; s_pair[6, w1] = uz
            end
        end
        sync_threads()
        if tid == Int32(0)
            plx = _fmin(s_pair[1, 1], s_pair[1, 2]); pux = _fmax(s_pair[2, 1], s_pair[2, 2])
            ply = _fmin(s_pair[3, 1], s_pair[3, 2]); puy = _fmax(s_pair[4, 1], s_pair[4, 2])
            plz = _fmin(s_pair[5, 1], s_pair[5, 2]); puz = _fmax(s_pair[6, 1], s_pair[6, 2])
            if plx == Inf32
                sbcx[M] = NaN32; sbcy[M] = NaN32; sbcz[M] = NaN32
                sbhx[M] = 0.0f0; sbhy[M] = 0.0f0; sbhz[M] = 0.0f0
            else
                sbcx[M] = 0.5f0 * (plx + pux); sbcy[M] = 0.5f0 * (ply + puy); sbcz[M] = 0.5f0 * (plz + puz)
                sbhx[M] = 0.5f0 * (pux - plx); sbhy[M] = 0.5f0 * (puy - ply); sbhz[M] = 0.5f0 * (puz - plz)
            end
        end
    end
    return
end

function _launch_cluster_assign_c4!(L::ClusterPairList{Float32}, rx, ry, rz, typ_arg, has_lj_arg, anc_arg,
                                    vanc::Val{HAS_ANC}, vseg::Val{SEG_ZLJ}, vtri::Val{TRI},
                                    vfs::Val{FUSE_STAT}, q_arg, s6t_arg, s12t_arg, typ_map_arg,
                                    vc::Val{CHARGED}, vs::Val{SEP}, vm::Val{MIX}, vd::Val{DISPTAB},
                                    vz::Val{MASK_ZLJ}, w8::Val{WRITE_TS8}) where {HAS_ANC,SEG_ZLJ,TRI,FUSE_STAT,CHARGED,SEP,MIX,DISPTAB,MASK_ZLJ,WRITE_TS8}
    @cuda threads=64 blocks=(L.NSmax >> 1) _cluster_assign_c4_pack_kernel!(
        L.perm, L.slot_of, L.xs, L.ys, L.zs, L.posq, L.qs, L.ts, L.ts8, L.s6, L.s12,
        L.bcx_f, L.bcy_f, L.bcz_f, L.sbcx, L.sbcy, L.sbcz, L.sbhx, L.sbhy, L.sbhz,
        L.bb_lo, L.bb_hi, L.order, L.border, L.sc_first, L.sc_n, L.counts, rx, ry, rz,
        q_arg, typ_arg, s6t_arg, s12t_arg, typ_map_arg, has_lj_arg, anc_arg, L.geom,
        vseg, vanc, vtri, vfs, vc, vs, vm, vd, vz, w8)
    return nothing
end

# ---------- Tight-AABB dynamic-queue exact F32-shift prune for C_4 ----------

@inline function _drain_slow_prune_c4!(m8o, slow_e, nslow::Int32, ea::Int32, eb::Int32, S::Int32,
                                       self_fl::UInt32, si_posq, ssh, posq, cjf_c, m8f, xid_c, masks16_c,
                                       smeta, ci0::Int32, wid::Int32, lane::Int32, box, vt::Val{TRI}) where {TRI}
    wadd = Int32(0)
    ti = lane & Int32(3); tj = (lane >> Int32(2)) & Int32(3); active16 = lane < Int32(16)
    @inbounds begin
        rp2_s = smeta[4]
        ovf = nslow > Int32(256)
        q = ovf ? (ea + Int32(1) + wid) : (wid + Int32(1))
        qlim = ovf ? eb : nslow
        while q <= qlim
            e_s = ovf ? q : slow_e[q]; ent_s = cjf_c[e_s]
            cj_s = Int32(ent_s >> Int32(6)); sh_s = Int32((ent_s >> Int32(1)) & UInt32(31))
            m8_s = UInt32(m8f[e_s]); is_diag_s = (cj_s >> Int32(3)) == S
            diag_fast_s = is_diag_s & (sh_s == Int32(13)) & (((self_fl >> (cj_s & Int32(7))) & UInt32(1)) != UInt32(0))
            if !ovf || ((m8_s != UInt32(0)) & ((sh_s >= Int32(27)) | (is_diag_s & !diag_fast_s)))
                hasx_s = (ent_s & UInt32(1)) != UInt32(0); use_shift = sh_s < Int32(27)
                sx = -smeta[1]; sy = -smeta[2]; sz = -smeta[3]
                if use_shift; shv = _lds_v4f32(ssh, sh_s + Int32(1)); sx = shv[1]; sy = shv[2]; sz = shv[3]; end
                xb_s = hasx_s ? (xid_c[e_s] - Int32(1)) * Int32(8) : Int32(0)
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
                    m8o[e_s] = unsafe_trunc(UInt8, mw)
                    wadd += mw != UInt32(0) ? Int32(1) : Int32(0)
                end
            end
            q += (blockDim().x >> Int32(5))
        end
    end
    return wadd
end

@inline function _c4_hit_2planes(si_posq, ib::Int32,
                                 nx0::Float32, ny0::Float32, nz0::Float32, m0j::Float32,
                                 nx1::Float32, ny1::Float32, nz1::Float32, m1j::Float32)
    @inbounds for a in Int32(1):Int32(4)
        ip = _lds_v4f32(si_posq, ib + a)
        ((muladd(ip[3], nz0, muladd(ip[2], ny0, muladd(ip[1], nx0, ip[4]))) < m0j) |
         (muladd(ip[3], nz1, muladd(ip[2], ny1, muladd(ip[1], nx1, ip[4]))) < m1j)) && return true
    end
    return false
end

@inline function _c4_jatom_plane(posq, idx::Int32, sx::Float32, sy::Float32, sz::Float32, rp2_dot::Float32)
    p = @inbounds _ldg_v4f32(posq, idx)
    x = p[1] + sx; y = p[2] + sy; z = p[3] + sz
    return -2.0f0 * x, -2.0f0 * y, -2.0f0 * z, rp2_dot - muladd(x, x, muladd(y, y, z * z))
end

function _prune_aabb_c4_kernel!(m8o, cntc, posq, bb_lo, bb_hi, sc_off, sc_len, cjf, m8f, xid, masks16, counts,
                                box, rp::Float32, nsplit_shift::Int32,
                                ::Val{ZERO_NSLOW}, vt::Val{TRI}) where {ZERO_NSLOW,TRI}
    S = blockIdx().x - Int32(1); part = blockIdx().y - Int32(1)
    @inbounds (S >= counts[CL_NS] || _list_invalid(counts)) && return
    tid = threadIdx().x - Int32(1); wid = tid >> Int32(5); lane = tid & Int32(31)

    si_posq = CuStaticSharedArray(UInt128, SUPER_C4); ssh = CuStaticSharedArray(UInt128, 28)
    s_ilo = CuStaticSharedArray(UInt128, 8); s_ihi = CuStaticSharedArray(UInt128, 8)
    slow_e = CuStaticSharedArray(Int32, 256)
    smeta = CuStaticSharedArray(Float32, 7); sh_ctl = CuStaticSharedArray(Int32, 4)

    off_c = CUDA.Const(sc_off); len_c = CUDA.Const(sc_len)
    cjf_c = CUDA.Const(cjf); xid_c = CUDA.Const(xid); masks16_c = CUDA.Const(masks16)
    g_base = S * Int32(SUPER_C4)

    @inbounds begin
        e0 = off_c[S + Int32(1)]; nt = len_c[S + Int32(1)]
        ns = Int32(1) << nsplit_shift; chunk = (nt + ns - Int32(1)) >> nsplit_shift
        ea = e0 + min(nt, part * chunk); eb = e0 + min(nt, (part + Int32(1)) * chunk)
        if tid == Int32(0)
            ZERO_NSLOW && S == Int32(0) && part == Int32(0) && (counts[CL_NSLOW] = Int32(0))
            sh_ctl[1] = Int32(0); sh_ctl[2] = ea; sh_ctl[3] = ea; sh_ctl[4] = Int32(0)
        end
        if wid == Int32(0)
            Lx, Ly, Lz = _box_lengths_T(Float32, box)
            p = _ldg_v4f32(posq, g_base + lane + Int32(1))
            px = p[1]; py = p[2]; pz = p[3]; live = !isnan(px)
            lx = live ? px : Inf32; ux = live ? px : -Inf32
            ly = live ? py : Inf32; uy = live ? py : -Inf32
            lz = live ? pz : Inf32; uz = live ? pz : -Inf32
            lx, ux, ly, uy, lz, uz = _shfl_minmax3(lx, ux, ly, uy, lz, uz, UInt32(1))
            lx, ux, ly, uy, lz, uz = _shfl_minmax3(lx, ux, ly, uy, lz, uz, UInt32(2))
            clx = lx; cux = ux; cly = ly; cuy = uy; clz = lz; cuz = uz
            lx, ux, ly, uy, lz, uz = _shfl_minmax3(lx, ux, ly, uy, lz, uz, UInt32(4))
            lx, ux, ly, uy, lz, uz = _shfl_minmax3(lx, ux, ly, uy, lz, uz, UInt32(8))
            lx, ux, ly, uy, lz, uz = _shfl_minmax3(lx, ux, ly, uy, lz, uz, UInt32(16))
            cx = lx < Inf32 ? 0.5f0 * (lx + ux) : 0.0f0; cy = ly < Inf32 ? 0.5f0 * (ly + uy) : 0.0f0; cz = lz < Inf32 ? 0.5f0 * (lz + uz) : 0.0f0
            rx_l = px - cx; ry_l = py - cy; rz_l = pz - cz
            r2i = muladd(rx_l, rx_l, muladd(ry_l, ry_l, rz_l * rz_l))
            _sts_v4f32!(si_posq, lane + Int32(1), (rx_l, ry_l, rz_l, r2i))
            mr = _warp_max(live ? r2i : 0.0f0)
            Lmax = max(Lx, Ly, Lz)
            rp_acc = rp - eps(Float32) * 32.0f0 * (rp + Lmax); rp2_acc_l = rp_acc > 0.0f0 ? rp_acc * rp_acc : 0.0f0
            sub = lane & Int32(3); k4 = lane >> Int32(2)
            lb = (vote_ballot_sync(0xffffffff, live) >> (k4 << Int32(2))) & UInt32(0xf)
            if sub == Int32(0)
                _sts_v4f32!(s_ilo, k4 + Int32(1), lb == UInt32(0) ? (NaN32, NaN32, NaN32, 0.0f0) : (clx - cx, cly - cy, clz - cz, 0.0f0))
                _sts_v4f32!(s_ihi, k4 + Int32(1), lb == UInt32(0) ? (NaN32, NaN32, NaN32, 0.0f0) : (cux - cx, cuy - cy, cuz - cz, 0.0f0))
            end
            dx_s = cux - clx; dy_s = cuy - cly; dz_s = cuz - clz
            self_ok = (sub == Int32(0)) & (count_ones(lb) >= 2) & (muladd(dx_s, dx_s, muladd(dy_s, dy_s, dz_s * dz_s)) < rp2_acc_l)
            sbal = vote_ballot_sync(0xffffffff, self_ok)
            if lane == Int32(0)
                smr = Base.sqrt_llvm(mr); rp2 = rp * rp
                rp2_s = rp2 + eps(Float32) * (32.0f0 * rp * Lmax + 32.0f0 * rp2)
                rp2_d = rp2_s + eps(Float32) * 32.0f0 * (mr + rp2_s + 2.0f0 * rp * smr)
                rp2_r = rp2_d + eps(Float32) * 64.0f0 * (mr + rp2_d + rp * Lmax)
                smeta[1] = cx; smeta[2] = cy; smeta[3] = cz
                smeta[4] = rp2_s; smeta[5] = rp2_d; smeta[6] = rp2_r; smeta[7] = rp2_acc_l
                sfl = UInt32(0); for kk in Int32(0):Int32(7); ((sbal >> (kk << Int32(2))) & UInt32(1)) != UInt32(0) && (sfl |= UInt32(1) << kk); end
                sh_ctl[4] = reinterpret(Int32, sfl)
            end
        end
        sync_threads()
        if wid == Int32(1)
            Lx, Ly, Lz = _box_lengths_T(Float32, box)
            cx = smeta[1]; cy = smeta[2]; cz = smeta[3]
            if lane < Int32(27)
                sv = _shift_vec_tri_or_ortho(lane, Lx, Ly, Lz, box, vt)
                _sts_v4f32!(ssh, lane + Int32(1), (sv[1] - cx, sv[2] - cy, sv[3] - cz, 0.0f0))
            elseif lane == Int32(27)
                _sts_v4f32!(ssh, Int32(28), (Lx, Ly, Lz, 0.0f0))
            end
        end
        sync_threads()

        ea >= eb && return
        wlive = Int32(0)

        while true
            e_base = Int32(0)
            lane == Int32(0) && (e_base = _fetch_add_blk!(pointer(sh_ctl, 2), Int32(32)))
            e_base = shfl_sync(0xffffffff, e_base, UInt32(1))
            e_base >= eb && break
            e = e_base + lane + Int32(1)
            live_out = false
            if e <= eb
                m8 = UInt32(m8f[e])
                if m8 == UInt32(0)
                    m8o[e] = UInt8(0)
                else
                    ent = cjf_c[e]; cj = Int32(ent >> Int32(6)); sh_id = Int32((ent >> Int32(1)) & UInt32(31))
                    is_diag = (cj >> Int32(3)) == S; diag_bit = UInt32(1) << (cj & Int32(7))
                    diag_fast = is_diag & (sh_id == Int32(13)) & ((reinterpret(UInt32, sh_ctl[4]) & diag_bit) != UInt32(0))
                    if (sh_id >= Int32(27)) | (is_diag & !diag_fast)
                        p = _fetch_add_blk!(pointer(sh_ctl, 1), Int32(1))
                        p < Int32(256) && (slow_e[p + Int32(1)] = e)
                    else
                        sv = _lds_v4f32(ssh, sh_id + Int32(1)); sx = sv[1]; sy = sv[2]; sz = sv[3]
                        blo = _ldg_v4f32(bb_lo, cj + Int32(1)); bhi = _ldg_v4f32(bb_hi, cj + Int32(1))
                        jlx = blo[1] + sx; jly = blo[2] + sy; jlz = blo[3] + sz
                        jux = bhi[1] + sx; juy = bhi[2] + sy; juz = bhi[3] + sz
                        acc8 = diag_fast ? (m8 & diag_bit) : UInt32(0); unk8 = UInt32(0)
                        if !isnan(jlx)
                            rp2_rej = smeta[6]; rp2_acc = smeta[7]; mc = m8 & ~acc8
                            while mc != UInt32(0)
                                kk = unsafe_trunc(Int32, trailing_zeros(mc)); mc &= mc - UInt32(1)
                                ilo = _lds_v4f32(s_ilo, kk + Int32(1)); ihi = _lds_v4f32(s_ihi, kk + Int32(1))
                                dxl = _fmax(0.0f0, _fmax(ilo[1] - jux, jlx - ihi[1])); dyl = _fmax(0.0f0, _fmax(ilo[2] - juy, jly - ihi[2])); dzl = _fmax(0.0f0, _fmax(ilo[3] - juz, jlz - ihi[3]))
                                if muladd(dxl, dxl, muladd(dyl, dyl, dzl * dzl)) < rp2_rej
                                    dxu = _fmax(abs(ihi[1] - jlx), abs(jux - ilo[1])); dyu = _fmax(abs(ihi[2] - jly), abs(juy - ilo[2])); dzu = _fmax(abs(ihi[3] - jlz), abs(juz - ilo[3]))
                                    muladd(dxu, dxu, muladd(dyu, dyu, dzu * dzu)) < rp2_acc ? (acc8 |= UInt32(1) << kk) : (unk8 |= UInt32(1) << kk)
                                end
                            end
                        end
                        if unk8 != UInt32(0)
                            rp2_dot = smeta[5]; jb = cj * Int32(4)
                            for pass in Int32(0):Int32(1)
                                unk8 == UInt32(0) && break
                                nx0, ny0, nz0, m0j = _c4_jatom_plane(posq, jb + (pass << Int32(1)) + Int32(1), sx, sy, sz, rp2_dot)
                                nx1, ny1, nz1, m1j = _c4_jatom_plane(posq, jb + (pass << Int32(1)) + Int32(2), sx, sy, sz, rp2_dot)
                                mc = unk8
                                while mc != UInt32(0)
                                    kk = unsafe_trunc(Int32, trailing_zeros(mc)); mc &= mc - UInt32(1)
                                    _c4_hit_2planes(si_posq, kk * Int32(4), nx0, ny0, nz0, m0j, nx1, ny1, nz1, m1j) && (bit = UInt32(1) << kk; acc8 |= bit; unk8 &= ~bit)
                                end
                            end
                        end
                        if (ent & UInt32(1)) != UInt32(0)
                            rem_ex = m8 & ~acc8
                            if rem_ex != UInt32(0)
                                xb = (xid_c[e] - Int32(1)) * Int32(8)
                                while rem_ex != UInt32(0)
                                    kk = unsafe_trunc(Int32, trailing_zeros(rem_ex)); rem_ex &= rem_ex - UInt32(1)
                                    masks16_c[xb + kk + Int32(1)] != UInt16(0) && (acc8 |= UInt32(1) << kk)
                                end
                            end
                        end
                        m8o[e] = unsafe_trunc(UInt8, acc8)
                        live_out = acc8 != UInt32(0)
                    end
                end
            end
            dlbal = vote_ballot_sync(0xffffffff, live_out)
            lane == Int32(0) && (wlive += Int32(count_ones(dlbal)))
        end
        sync_threads()
        nslow = sh_ctl[1]
        if nslow > Int32(0)
            wadd = _drain_slow_prune_c4!(m8o, slow_e, nslow, sh_ctl[3], eb, S, reinterpret(UInt32, sh_ctl[4]),
                                         si_posq, ssh, posq, cjf_c, m8f, xid_c, masks16_c, smeta, S << Int32(3), wid, lane, box, vt)
            lane == Int32(0) && (wlive += wadd)
        end
        lane == Int32(0) && wlive != Int32(0) && (Definitions.@red cntc[S + Int32(1)] += wlive)
    end
    return
end

# ---------- Compact & Fast/Slow Tile Split for C_4 (1B m8w / m8w_fast, UInt16 masks16) ----------

@inline function _split_c4_slow_mask(ent::UInt32, m8::UInt32, S0::Int32, xb::Int32, masks16_c)
    hasx = (ent & UInt32(1)) != UInt32(0)
    cj = Int32(ent >> Int32(6)); sh_id = Int32((ent >> Int32(1)) & UInt32(31))
    offdiag = (cj >> Int32(3)) != S0
    (!hasx && offdiag && (sh_id < Int32(27))) && return m8, UInt32(0), cj, sh_id, hasx
    sh_id >= Int32(27) && return UInt32(0), m8, cj, sh_id, hasx
    sm = offdiag ? UInt32(0) : (m8 & (UInt32(1) << (cj & Int32(7))))
    if hasx
        chk = m8 & ~sm
        @inbounds while chk != UInt32(0)
            c0 = unsafe_trunc(Int32, trailing_zeros(chk)); chk &= chk - UInt32(1)
            masks16_c[xb + c0 + Int32(1)] != UInt16(0) && (sm |= UInt32(1) << c0)
        end
    end
    return m8 & ~sm, sm, cj, sh_id, hasx
end

@inline function _emit_slow_tiles_c4_warp!(slow_tiles, slow_cap::Int32, counts, masks16_c,
                                           err_state, err_sec::Int64, S0::Int32, lane::Int32,
                                           sm::UInt32, cj::Int32, sh_id::Int32, hasx::Bool, xb::Int32,
                                           ::Val{HAS_ERR}) where {HAS_ERR}
    nt = Int32(count_ones(sm))
    vote_any_sync(0xffffffff, nt != Int32(0)) || return nothing
    incl = nt
    for off in (UInt32(1), UInt32(2), UInt32(4), UInt32(8), UInt32(16))
        y = shfl_up_sync(0xffffffff, incl, off); lane >= unsafe_trunc(Int32, off) && (incl += y)
    end
    tot = shfl_sync(0xffffffff, incl, UInt32(32)); base_t = Int32(0)
    @inbounds if lane == Int32(31)
        base_t = _fetch_add!(pointer(counts, CL_NSLOW), tot)
        if base_t + tot > slow_cap && !_list_invalid(counts)
            counts[CL_ERR] = CL_ERR_SLOW_CAPACITY; counts[CL_REQ] = base_t + tot
            HAS_ERR && _latch_err_state!(err_state, counts, err_sec)
        end
    end
    base_t = shfl_sync(0xffffffff, base_t, UInt32(32))
    if nt != Int32(0)
        p = base_t + (incl - nt); ci_base = S0 << Int32(3)
        hi = (UInt64(cj % UInt32) << Int32(28)) | (UInt64(sh_id % UInt32) << Int32(56))
        @inbounds while sm != UInt32(0)
            c0 = unsafe_trunc(Int32, trailing_zeros(sm)); sm &= sm - UInt32(1); p += Int32(1)
            if p <= slow_cap
                _stg_v2u64!(slow_tiles, p, UInt64((ci_base + c0) % UInt32) | hi, hasx ? UInt64(masks16_c[xb + c0 + Int32(1)]) : UInt64(0))
            end
        end
    end
    return nothing
end

function _compact_c4_split_kernel!(cnt, cjw, m8w, m8w_fast, xidw, slow_tiles, slow_cap::Int32,
                                   sciw, counts, cjf, m8, xido, masks16, sc_off, sc_len,
                                   err_state, err_sec::Int64,
                                   ::Val{FILL}, ::Val{SPLIT}, ::Val{HAS_ERR}) where {FILL,SPLIT,HAS_ERR}
    lane = (threadIdx().x - Int32(1)) & Int32(31)
    S = (blockIdx().x - Int32(1)) * (blockDim().x >> Int32(5)) + ((threadIdx().x - Int32(1)) >> Int32(5)) + Int32(1)
    @inbounds begin
        HAS_ERR && FILL && S == Int32(1) && lane == Int32(0) && counts[CL_ERR] != Int32(0) && _latch_err_state!(err_state, counts, err_sec)
        if S > counts[CL_NS] || _list_invalid(counts)
            !FILL && lane == Int32(0) && S <= length(cnt) && (cnt[S] = Int32(0))
            return
        end
    end
    cjf_c = CUDA.Const(cjf); xido_c = CUDA.Const(xido); masks16_c = CUDA.Const(masks16)
    off_c = CUDA.Const(sc_off); len_c = CUDA.Const(sc_len); sciw_c = CUDA.Const(sciw)
    @inbounds begin
        e0 = off_c[S]; e1 = e0 + len_c[S]
        out = FILL ? sciw_c[S] : Int32(0); n_target = FILL ? (sciw_c[S + Int32(1)] - out) : Int32(-1)
        FILL && n_target == Int32(0) && return
        S0 = S - Int32(1); n = Int32(0); lmask = (UInt32(1) << lane) - UInt32(1); base = e0
        while base < e1
            ea = base + lane + Int32(1)
            m8_a = ea <= e1 ? UInt32(m8[ea]) : UInt32(0)
            live = m8_a != UInt32(0); bal = vote_ballot_sync(0xffffffff, live)
            if bal != UInt32(0)
                if FILL
                    sm = UInt32(0); cj_s = Int32(0); sh_s = Int32(0); hasx_s = false; xb_s = Int32(0)
                    if live
                        ent = cjf_c[ea]
                        pos = out + n + (bal == UInt32(0xffffffff) ? lane : Int32(count_ones(bal & lmask))) + Int32(1)
                        cjw[pos] = ent; m8w[pos] = unsafe_trunc(UInt8, m8_a)
                        hasx = (ent & UInt32(1)) != UInt32(0); xid_e = hasx ? xido_c[ea] : Int32(0)
                        hasx && (xidw[pos] = xid_e)
                        if SPLIT
                            xb_s = hasx ? (xid_e - Int32(1)) * Int32(8) : Int32(0)
                            mf, sm, cj_s, sh_s, hasx_s = _split_c4_slow_mask(ent, m8_a, S0, xb_s, masks16_c)
                            m8w_fast[pos] = unsafe_trunc(UInt8, mf)
                        end
                    end
                    SPLIT && _emit_slow_tiles_c4_warp!(slow_tiles, slow_cap, counts, masks16_c,
                                                       err_state, err_sec, S0, lane, sm, cj_s, sh_s, hasx_s, xb_s, Val(HAS_ERR))
                end
                n += Int32(count_ones(bal))
                FILL && n >= n_target && break
            end
            base += Int32(32)
        end
        !FILL && lane == Int32(0) && (cnt[S] = n)
        !FILL && S == Int32(1) && lane == Int32(0) && (counts[CL_NSLOW] = Int32(0))
    end
    return
end
