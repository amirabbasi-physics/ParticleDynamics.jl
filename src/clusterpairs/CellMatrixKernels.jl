# =========================
#   CellMatrix 5-Column Exact-Pruned AABB (`SL16`) & Zero-Spill `T128` Pair Kernels
# =========================
# 1. `_cm_aabb_exact_kernel!`: 1 CTA per 64-atom super-cluster (`160` threads =
#    5 warps, 1 warp per half-shell XY column). Screens neighbor super-clusters
#    via `sbb_c/r`, `J_8` clusters via `bb8_c/r`, and `(I_8, J_4)` halves via
#    `bb4_c/r` + 1-cycle 32-lane `any(r²_ij < rlist²)` exact atom-pair pruning,
#    plus exact per-`(I_8, J_4)` 16-bit exclusion mask `tile_sl16` (cutting slow
#    sub-tiles from `20–32%` down to `3–7%`).
# 2. `_cm_pair_kernel!`: `128`-thread (`4`-warp `T128_reg`) super-cluster pair
#    kernel (`2` tile-strided warp pairs sharing `S`, `s_fx/y/z[64, 4]` CTA-wide
#    SMEM force combine at exit -> 1 atomic per home atom, coalesced SoA
#    `fc[max_slots, 3]` with `r != 0` guard, branch-gated `r² < rc²`, and
#    per-`J_4`-tile `e_tile` widening in `Val(:scalar)`). Supports all 7 `LJK`
#    modes, `COUL`, `DISP`, `VDWMOD ∈ {0,1,2}`, `Float32` (`:fixed64`/`:float32`)
#    and `Float64`, `Val(:none)`/`Val(:scalar)`/`Val(:full)`, and `trace=true`.

# Device 1-thread zero helper for Float64 accumulators (CUDA-graph safe).
function _cm_zero_f64_kernel!(v)
    @inbounds v[1] = 0.0
    return
end

# Warp-level Float64 sum reduction using warp shuffles (0 SMEM).
@inline function _cm_warp_sum_f64(v::Float64)
    v += shfl_down_sync(0xffffffff, v, 16)
    v += shfl_down_sync(0xffffffff, v, 8)
    v += shfl_down_sync(0xffffffff, v, 4)
    v += shfl_down_sync(0xffffffff, v, 2)
    v += shfl_down_sync(0xffffffff, v, 1)
    return v
end

# 5 half-shell 2D XY column offsets `k ∈ 0..4`: (0,0), (0,1), (1,-1), (1,0), (1,1).
@inline function _cm_half5_xy(k::Int32)
    if k == Int32(0)
        return Int32(0), Int32(0)
    elseif k == Int32(1)
        return Int32(0), Int32(1)
    else
        return Int32(1), k - Int32(3)
    end
end

# Wrap a cell index along one periodic axis and return `(nbr_idx, image_shift)`.
@inline function _cm_nbr_axis(ci::Int32, off::Int32, n::Int32, L::T) where {T}
    cn = ci + off
    if cn < Int32(0)
        return cn + n, -L
    elseif cn >= n
        return cn - n, L
    else
        return cn, zero(T)
    end
end

# Inline 64-bit exclusion lookup (`d = oj - oi ∈ [-31, +31]`, bit 31 = self),
# with sorted CSR binary search fallback ONLY when `HAS_LONG` & bit 63 is set.
@inline function _cm_is_excluded(mask::UInt64, oi::Int32, oj::Int32,
                                 long_exo, long_exj, ::Val{HAS_LONG}) where {HAS_LONG}
    d = oj - oi
    u = reinterpret(UInt32, d + Int32(31))
    if u <= UInt32(62)
        return ((mask >> u) & UInt64(1)) != UInt64(0)
    end
    if HAS_LONG && ((mask & CM_HAS_LONG_BIT) != UInt64(0))
        @inbounds begin
            lo = long_exo[oi]
            hi = long_exo[oi + Int32(1)] - Int32(1)
            while lo <= hi
                mid = (lo + hi) >> Int32(1)
                v = long_exj[mid]
                if v == oj
                    return true
                elseif v < oj
                    lo = mid + Int32(1)
                else
                    hi = mid - Int32(1)
                end
            end
        end
    end
    return false
end

@inline _cm_rsqrt(r2::T, ::Val{FAST}) where {T,FAST} =
    (FAST && T === Float32) ? _rsqrt_ftz(r2) : CUDA.rsqrt(r2)

@inline _cm_acc(::AbstractArray{T}, v::T) where {T<:AbstractFloat} = v
@inline _cm_acc(::AbstractArray{Int64}, v::Float32) = _to_fixed64(v)

# Dynamic SM-aware split factor for 128-thread (`4`-warp) CTAs; zero device hardcoding.
@inline function _cm_split_ks(ns::Int)
    nsm = CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    return prevpow(2, clamp(cld(32 * nsm, max(ns, 1)), 1, 16))
end

# =========================
#   Stage 4: 5-Column Exact Atom-Pair Pruned AABB with Per-Subtile `SL16` Mask
# =========================
function _cm_aabb_exact_kernel!(tile_ent, tile_im16, tile_sl16, tile_cnt, counts, need_rebuild,
                                posq, bb8_c, bb8_r, bb4_c, bb4_r, sbb_c, sbb_r, c8_flags,
                                orig, excl, long_exo, long_exj,
                                col_sbase, col_nsup, sup_meta, alloc_cnt,
                                box::Union{NTuple{3,T},AbstractVector{T}},
                                nx::Int32, ny::Int32, cap_t::Int32, rlist::T,
                                ::Val{HAS_LONG}, ::Val{CHECK_REB}) where {T,HAS_LONG,CHECK_REB}
    @inbounds begin
        if CHECK_REB && need_rebuild[1] == Int32(0)
            return
        end
        counts[CL_ERR] != Int32(0) && return
        S = blockIdx().x
        S > alloc_cnt[1] && return
    end
    tid = threadIdx().x - Int32(1); wid = tid >> Int32(5); lane = tid & Int32(31)

    posq = CUDA.Const(posq); bb8_c = CUDA.Const(bb8_c); bb8_r = CUDA.Const(bb8_r)
    bb4_c = CUDA.Const(bb4_c); bb4_r = CUDA.Const(bb4_r); sbb_c = CUDA.Const(sbb_c); sbb_r = CUDA.Const(sbb_r)
    c8_flags = CUDA.Const(c8_flags); orig = CUDA.Const(orig); excl = CUDA.Const(excl)
    long_exo = CUDA.Const(long_exo); long_exj = CUDA.Const(long_exj)
    col_sbase = CUDA.Const(col_sbase); col_nsup = CUDA.Const(col_nsup); sup_meta = CUDA.Const(sup_meta)

    s_ipq  = CuStaticSharedArray(NTuple{4,T}, 64)
    s_ibc  = CuStaticSharedArray(NTuple{4,T}, 8)
    s_ibr  = CuStaticSharedArray(NTuple{4,T}, 8)
    s_iflg = CuStaticSharedArray(UInt8, 8)
    s_io   = CuStaticSharedArray(Int32,  64)
    s_iex  = CuStaticSharedArray(UInt64, 64)
    s_cnt  = CuStaticSharedArray(Int32, 1)

    @inbounds ent_s = sup_meta[S]
    cx_i = reinterpret(Int32, ent_s >> Int32(20))
    cy_i = reinterpret(Int32, (ent_s >> Int32(10)) & UInt32(0x3ff))
    loc_s = reinterpret(Int32, ent_s & UInt32(0x3ff))
    i_c8_g0 = (S - Int32(1)) << Int32(3)
    i_a0    = (S - Int32(1)) << Int32(6)

    big_c = T(1e6); half_big = T(5e5)
    @inbounds begin
        if tid < Int32(64)
            oi = orig[i_a0 + tid + Int32(1)]
            s_io[tid + Int32(1)]  = oi
            s_ipq[tid + Int32(1)] = oi != Int32(0) ? posq[i_a0 + tid + Int32(1)] : (-big_c, -big_c, -big_c, zero(T))
            s_iex[tid + Int32(1)] = excl[i_a0 + tid + Int32(1)]
        end
        if tid < Int32(8)
            s_ibc[tid + Int32(1)]  = bb8_c[i_c8_g0 + tid + Int32(1)]
            s_ibr[tid + Int32(1)]  = bb8_r[i_c8_g0 + tid + Int32(1)]
            s_iflg[tid + Int32(1)] = c8_flags[i_c8_g0 + tid + Int32(1)]
        end
        tid == Int32(0) && (s_cnt[1] = Int32(0))
    end
    sync_threads()

    @inbounds begin
        Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
        sbc = sbb_c[S]; sbr = sbb_r[S]
    end
    sbcx = sbc[1]; sbcy = sbc[2]; sbcz = sbc[3]
    sbrx = sbr[1]; sbry = sbr[2]; sbrz = sbr[3]
    rlist2 = rlist * rlist; hLz = T(0.5) * Lz
    near_top = (sbcz + sbrz) > (hLz - rlist)
    near_bot = (sbcz - sbrz) < (-hLz + rlist)

    i_l = lane & Int32(7); j_half = lane >> Int32(3)
    @inbounds begin
        ic_my = lane < Int32(16) ? s_ibc[i_l + Int32(1)] : (-big_c, -big_c, -big_c, zero(T))
        ir_my = lane < Int32(16) ? s_ibr[i_l + Int32(1)] : (zero(T), zero(T), zero(T), zero(T))
        iflg_my = lane < Int32(16) ? s_iflg[i_l + Int32(1)] : UInt8(0)
    end
    ti8 = lane & Int32(7); tj4 = lane >> Int32(3)

    ox, oy = _cm_half5_xy(wid)
    self_col = (wid == Int32(0))
    cx_n, shx = _cm_nbr_axis(cx_i, ox, nx, Lx)
    cy_n, shy = _cm_nbr_axis(cy_i, oy, ny, Ly)
    ix_s = shx < zero(T) ? Int32(0) : (shx > zero(T) ? Int32(2) : Int32(1))
    iy_s = shy < zero(T) ? Int32(0) : (shy > zero(T) ? Int32(2) : Int32(1))
    col_n = cx_n * ny + cy_n + Int32(1)
    @inbounds begin; sb_j = col_sbase[col_n]; ns_j = col_nsup[col_n]; end

    if ns_j > Int32(0)
        for zp in Int32(0):Int32(2)
            zp == Int32(1) && !near_top && continue
            zp == Int32(2) && (!near_bot || self_col) && continue
            shz = zp == Int32(0) ? zero(T) : (zp == Int32(1) ? Lz : -Lz)
            iz_s = zp == Int32(0) ? Int32(1) : (zp == Int32(1) ? Int32(2) : Int32(0))
            sh_id = reinterpret(UInt32, ix_s * Int32(9) + iy_s * Int32(3) + iz_s)
            diag_col = self_col & (zp == Int32(0))

            sj0 = diag_col ? loc_s : Int32(0)
            while sj0 < ns_j
                sj = sj0 + lane
                ok_sup = false
                if sj < ns_j
                    S_j = sb_j + sj + Int32(1)
                    @inbounds begin; jc = sbb_c[S_j]; jr = sbb_r[S_j]; end
                    dx = max(zero(T), abs(sbcx - (jc[1] + shx)) - (sbrx + jr[1]))
                    dy = max(zero(T), abs(sbcy - (jc[2] + shy)) - (sbry + jr[2]))
                    dz = max(zero(T), abs(sbcz - (jc[3] + shz)) - (sbrz + jr[3]))
                    ok_sup = muladd(dx, dx, muladd(dy, dy, dz * dz)) < rlist2
                end
                sup_m = vote_ballot_sync(0xffffffff, ok_sup)
                while sup_m != UInt32(0)
                    bs = unsafe_trunc(Int32, trailing_zeros(sup_m))
                    sup_m &= sup_m - UInt32(1)
                    S_j = sb_j + sj0 + bs + Int32(1)
                    j_c8_base = (S_j - Int32(1)) << Int32(3)
                    is_self_sup = diag_col & (S_j == S)

                    ok_j8 = false
                    if lane < Int32(8)
                        j_g = j_c8_base + lane
                        @inbounds begin; bc = bb8_c[j_g + Int32(1)]; br = bb8_r[j_g + Int32(1)]; end
                        if bc[1] < half_big
                            dx = max(zero(T), abs(sbcx - (bc[1] + shx)) - (sbrx + br[1]))
                            dy = max(zero(T), abs(sbcy - (bc[2] + shy)) - (sbry + br[2]))
                            dz = max(zero(T), abs(sbcz - (bc[3] + shz)) - (sbrz + br[3]))
                            ok_j8 = muladd(dx, dx, muladd(dy, dy, dz * dz)) < rlist2
                        end
                    end
                    j8_m = vote_ballot_sync(0xffffffff, ok_j8) & UInt32(0xff)
                    while j8_m != UInt32(0)
                        bj = unsafe_trunc(Int32, trailing_zeros(j8_m))
                        j8_m &= j8_m - UInt32(1)
                        j_g = j_c8_base + bj

                        sure_l = false; maybe_l = false; is_diag_l = false; maybe_ex = false
                        if (lane < Int32(16)) & (ic_my[1] < half_big)
                            if (!is_self_sup) | (bj >= i_l)
                                c4_j = (j_g << Int32(1)) + j_half + Int32(1)
                                @inbounds begin; bc4 = bb4_c[c4_j]; br4 = bb4_r[c4_j]; jflg = c8_flags[j_g + Int32(1)]; end
                                if bc4[1] < half_big
                                    ax = abs(ic_my[1] - (bc4[1] + shx))
                                    ay = abs(ic_my[2] - (bc4[2] + shy))
                                    az = abs(ic_my[3] - (bc4[3] + shz))
                                    sx_r = ir_my[1] + br4[1]; sy_r = ir_my[2] + br4[2]; sz_r = ir_my[3] + br4[3]
                                    dx = max(zero(T), ax - sx_r); dy = max(zero(T), ay - sy_r); dz = max(zero(T), az - sz_r)
                                    d2_min = muladd(dx, dx, muladd(dy, dy, dz * dz))
                                    if d2_min < rlist2
                                        is_diag_l = is_self_sup & (bj == i_l)
                                        if !is_diag_l
                                            px = ax + sx_r; py = ay + sy_r; pz = az + sz_r
                                            if muladd(px, px, muladd(py, py, pz * pz)) < rlist2
                                                sure_l = true
                                            else
                                                maybe_l = true
                                            end
                                        else
                                            sure_l = true
                                        end
                                        both_sol = ((iflg_my & jflg) & UInt8(1)) != UInt8(0)
                                        both_hl  = ((iflg_my & jflg) & UInt8(2)) != UInt8(0)
                                        maybe_ex = (!is_diag_l) & (both_sol | (d2_min < T(0.16)) | (HAS_LONG & both_hl))
                                    end
                                end
                            end
                        end

                        im16 = vote_ballot_sync(0xffffffff, sure_l) & UInt32(0xffff)
                        mb16 = vote_ballot_sync(0xffffffff, maybe_l) & UInt32(0xffff)
                        (im16 | mb16) == UInt32(0) && continue

                        if mb16 != UInt32(0)
                            mb0 = mb16 & UInt32(0xff)
                            mb1 = (mb16 >> Int32(8)) & UInt32(0xff)
                            j_a0 = j_g << Int32(3)
                            if mb0 != UInt32(0)
                                @inbounds jp = posq[j_a0 + tj4 + Int32(1)]
                                jx = jp[1] + shx; jy = jp[2] + shy; jz = jp[3] + shz
                                while mb0 != UInt32(0)
                                    ci = unsafe_trunc(Int32, trailing_zeros(mb0))
                                    mb0 &= mb0 - UInt32(1)
                                    @inbounds ip = s_ipq[(ci << Int32(3)) + ti8 + Int32(1)]
                                    dx = ip[1] - jx; dy = ip[2] - jy; dz = ip[3] - jz
                                    if vote_any_sync(0xffffffff, muladd(dx, dx, muladd(dy, dy, dz * dz)) < rlist2)
                                        im16 |= (UInt32(1) << ci)
                                    end
                                end
                            end
                            if mb1 != UInt32(0)
                                @inbounds jp = posq[j_a0 + Int32(4) + tj4 + Int32(1)]
                                jx = jp[1] + shx; jy = jp[2] + shy; jz = jp[3] + shz
                                while mb1 != UInt32(0)
                                    ci = unsafe_trunc(Int32, trailing_zeros(mb1))
                                    mb1 &= mb1 - UInt32(1)
                                    @inbounds ip = s_ipq[(ci << Int32(3)) + ti8 + Int32(1)]
                                    dx = ip[1] - jx; dy = ip[2] - jy; dz = ip[3] - jz
                                    if vote_any_sync(0xffffffff, muladd(dx, dx, muladd(dy, dy, dz * dz)) < rlist2)
                                        im16 |= (UInt32(1) << (ci + Int32(8)))
                                    end
                                end
                            end
                        end
                        im16 == UInt32(0) && continue

                        # Exact per-(I_8, J_4) 16-bit slow mask `sl16` (diagonal OR exact exclusion)
                        sl16 = vote_ballot_sync(0xffffffff, is_diag_l) & UInt32(0xffff)
                        cand16 = vote_ballot_sync(0xffffffff, maybe_ex) & im16
                        cand8 = (cand16 | (cand16 >> Int32(8))) & UInt32(0xff)
                        if cand8 != UInt32(0)
                            @inbounds oj_l = lane < Int32(8) ? orig[(j_g << Int32(3)) + lane + Int32(1)] : Int32(0)
                            oj_p = shfl_sync(0xffffffff, oj_l, (lane & Int32(7)) + Int32(1))
                            while cand8 != UInt32(0)
                                c_i8 = unsafe_trunc(Int32, trailing_zeros(cand8))
                                cand8 &= cand8 - UInt32(1)
                                ia0 = (c_i8 << Int32(3)) + (lane >> Int32(3)) + Int32(1)
                                ia1 = ia0 + Int32(4)
                                hit_ex = false
                                if oj_p != Int32(0)
                                    @inbounds oi0 = s_io[ia0]
                                    if (oi0 != Int32(0)) & (oi0 != oj_p)
                                        @inbounds hit_ex |= _cm_is_excluded(s_iex[ia0], oi0, oj_p, long_exo, long_exj, Val(HAS_LONG))
                                    end
                                    @inbounds oi1 = s_io[ia1]
                                    if (oi1 != Int32(0)) & (oi1 != oj_p)
                                        @inbounds hit_ex |= _cm_is_excluded(s_iex[ia1], oi1, oj_p, long_exo, long_exj, Val(HAS_LONG))
                                    end
                                end
                                hm = vote_ballot_sync(0xffffffff, hit_ex)
                                if (hm & UInt32(0x0f0f0f0f)) != UInt32(0)
                                    sl16 |= (UInt32(1) << c_i8)
                                end
                                if (hm & UInt32(0xf0f0f0f0)) != UInt32(0)
                                    sl16 |= (UInt32(1) << (c_i8 + Int32(8)))
                                end
                            end
                        end
                        sl16 &= im16
                        any_slow = (sl16 != UInt32(0))

                        if lane == Int32(0)
                            slot_o = _cm_smem_fetch_add!(pointer(s_cnt, 1), Int32(1)) + Int32(1)
                            if slot_o <= cap_t
                                @inbounds begin
                                    tile_ent[slot_o, S]  = (reinterpret(UInt32, j_g) << Int32(6)) | (sh_id << Int32(1)) | (any_slow ? UInt32(1) : UInt32(0))
                                    tile_im16[slot_o, S] = unsafe_trunc(UInt16, im16)
                                    tile_sl16[slot_o, S] = unsafe_trunc(UInt16, sl16)
                                end
                            else
                                _cm_atomic_max!(pointer(counts, CM_REQ_TILE), slot_o)
                                _cm_atomic_max!(pointer(counts, CL_REQ), slot_o)
                                @inbounds counts[CL_ERR] = CL_ERR_CAPACITY
                            end
                        end
                    end
                end
                sj0 += Int32(32)
            end
        end
    end
    sync_threads()
    if tid == Int32(0)
        @inbounds tile_cnt[S] = min(s_cnt[1], cap_t)
    end
    return
end

# =========================
#   Unified Pair Physics Helper (All 7 `LJK`, `COUL`, `DISP`, `VDWMOD`, `SHIFT`, `EM`)
# =========================
@inline function _cm_eval_pair(r2::T, qic::T, qj::T,
                               ti_off::Int32, tj_lj::Int32, s6i::T, s12i::T, a6j::T, a12j::T,
                               s6t, slb, sljp2, sljp4, ljp_tab, lj_u::NTuple{4,T},
                               c6_6u::T, c12_12u::T, lrc2u::T, irc6::T,
                               coul::CP_T, disp::DP_T, ljsw::LJClusterSwitch{T,VDWMOD},
                               ::Val{LJK}, ::Val{COUL}, ::Val{DISP}, ::Val{SHIFT},
                               ::Val{SAME_RC}, ::Val{PREFOLD2}, ::Val{EM}, ::Val{FAST}) where {T,CP_T,DP_T,VDWMOD,LJK,COUL,DISP,SHIFT,SAME_RC,PREFOLD2,EM,FAST}
    E = EM !== :none
    rinv = _cm_rsqrt(r2, Val(FAST))
    ir2 = rinv * rinv
    f = zero(T)
    en = zero(T)
    inr_c = COUL ? (SAME_RC ? true : (r2 < coul.rc2)) : false
    x_c = zero(T)

    if COUL && inr_c
        x_c = muladd(r2, coul.sx, -one(T))
        pf = poly_eval(coul, coul.pf, x_c, Val(FAST))
        qq = qic * qj
        f = qq * muladd(rinv, ir2, -pf)
        if E
            en = qq * (rinv + poly_eval(coul, coul.pe, x_c, Val(FAST)) - coul.eshift)
        end
    end

    if LJK != LJ_NONE && (ti_off >= Int32(0)) && (tj_lj != Int32(0))
        if PREFOLD2 && LJK == LJ_TABLE_SHARED
            @inbounds el2 = sljp2[ti_off + tj_lj]
            ir6 = ir2 * ir2 * ir2
            if VDWMOD == 1
                r = r2 * rinv
                xs = max(r - ljsw.rsw, zero(T))
                xs2 = xs * xs; xs3 = xs2 * xs
                f0 = muladd(el2[2], ir6, -el2[1]) * ir6 * ir2
                df = el2[2] * muladd(ljsw.B12, xs3, ljsw.A12 * xs2) - el2[1] * muladd(ljsw.B6, xs3, ljsw.A6 * xs2)
                f += f0 - df * rinv
            else
                f = muladd(muladd(el2[2], ir6, -el2[1]), ir6 * ir2, f)
            end
            return f, en
        end

        if LJK == LJ_UNIFORM
            c6 = lj_u[1]; c12 = lj_u[2]; lrc2 = lj_u[3]; esh = lj_u[4]; c6m = c6
        elseif LJK == LJ_SEPARABLE
            c6 = s6i * a6j; c12 = s12i * a12j; lrc2 = lrc2u; c6m = c6
            esh = E ? (DISP ? c12 * irc6 * irc6 : (SHIFT ? (c12 * irc6 - c6) * irc6 : zero(T))) : zero(T)
        elseif LJK == LJ_MIXED
            @inbounds m4e, _, mf2, msh = ljp_tab[1]
            sij = T(0.5) * (s6i + a6j); s2 = sij * sij; s6v = s2 * s2 * s2
            c6 = m4e * s6v; c12 = c6 * s6v; lrc2 = mf2 * s2; esh = msh; c6m = c6
        elseif LJK == LJ_TABLE_SHARED
            @inbounds el = sljp4[ti_off + tj_lj]
            c6 = el[1]; c12 = el[2]; lrc2 = el[3]; esh = el[4]
            c6m = DISP ? (s6i * (@inbounds s6t[tj_lj])) : c6
        elseif LJK == LJ_TABLE_GLOBAL
            @inbounds el = ljp_tab[ti_off + tj_lj]
            c6 = el[1]; c12 = el[2]; lrc2 = el[3]; esh = el[4]
            c6m = DISP ? (s6i * (@inbounds s6t[tj_lj])) : c6
        else # LJ_LB_SHARED
            @inbounds begin; li = slb[ti_off + Int32(1)]; lj = slb[tj_lj]; end
            sij = li[1] + lj[1]; s2 = sij * sij; s6v = s2 * s2 * s2
            c6 = (li[2] * lj[2]) * s6v; c12 = c6 * s6v; lrc2 = lrc2u
            c6m = DISP ? (li[3] * lj[3]) : c6
            esh = E ? (DISP ? c12 * irc6 * irc6 : (SHIFT ? (c12 * irc6 - c6) * irc6 : zero(T))) : zero(T)
        end

        in_lj = (SAME_RC && COUL) ? true : (r2 < lrc2)
        if DISP
            in_d = (SAME_RC && COUL) ? true : (r2 < disp.rc2)
            if (in_lj | in_d) && ((c6m != zero(T)) | (c12 != zero(T)) | (c6 != zero(T)))
                ir6 = ir2 * ir2 * ir2
                ir8 = ir6 * ir2
                x6 = (SAME_RC && COUL) ? x_c : muladd(r2, disp.sx, -one(T))
                if in_lj
                    f = muladd(T(12) * c12 * ir6, ir8, f)
                    E && (en += c12 * ir6 * ir6 - esh)
                end
                if in_d
                    pf6 = poly_eval(disp, disp.pf, x6, Val(FAST))
                    f = muladd(-c6m, muladd(T(6), ir8, -pf6), f)
                    E && (en += -c6m * (ir6 - poly_eval(disp, disp.pe, x6, Val(FAST))))
                end
                if LJK != LJ_SEPARABLE && LJK != LJ_UNIFORM && (in_lj & in_d)
                    dc6 = c6 - c6m
                    if dc6 != zero(T)
                        t = clamp((r2 * rinv - disp.rsw) * disp.inv_dw, zero(T), one(T))
                        t2 = t * t; om = one(T) - t
                        sw = one(T) + (t2 * t) * muladd(t, muladd(T(-6), t, T(15)), T(-10))
                        dsw = T(-30) * t2 * om * om * disp.inv_dw
                        u0_dc = -dc6 * ir6; f0_dc = -T(6) * dc6 * ir8
                        f += sw * f0_dc - (dsw * rinv) * u0_dc
                        E && (en += sw * u0_dc)
                    end
                end
            end
        elseif in_lj
            ir6 = ir2 * ir2 * ir2
            if VDWMOD == 1
                r = r2 * rinv
                xs = max(r - ljsw.rsw, zero(T))
                xs2 = xs * xs; xs3 = xs2 * xs; xs4 = xs2 * xs2
                if LJK == LJ_UNIFORM && !E
                    f0 = muladd(c12_12u, ir6, -c6_6u) * ir6 * ir2
                    df = c12_12u * muladd(ljsw.B12, xs3, ljsw.A12 * xs2) - c6_6u * muladd(ljsw.B6, xs3, ljsw.A6 * xs2)
                else
                    f0 = muladd(T(12) * c12, ir6, -T(6) * c6) * ir6 * ir2
                    df = c12 * T(12) * muladd(ljsw.B12, xs3, ljsw.A12 * xs2) - c6 * T(6) * muladd(ljsw.B6, xs3, ljsw.A6 * xs2)
                end
                f += f0 - df * rinv
                if E
                    u0 = c12 * (ir6 * ir6 - ljsw.C12) - c6 * (ir6 - ljsw.C6)
                    du = c12 * T(12) * muladd(ljsw.B12 / T(4), xs4, (ljsw.A12 / T(3)) * xs3) -
                         c6 * T(6) * muladd(ljsw.B6 / T(4), xs4, (ljsw.A6 / T(3)) * xs3)
                    en += u0 + du
                end
            elseif VDWMOD == 2
                t = clamp((r2 * rinv - ljsw.rsw) * ljsw.inv_d, zero(T), one(T))
                t2 = t * t; om = one(T) - t
                sw = one(T) + (t2 * t) * muladd(t, muladd(T(-6), t, T(15)), T(-10))
                dsw = T(-30) * t2 * om * om * ljsw.inv_d
                f0 = muladd(T(12) * c12, ir6, -T(6) * c6) * ir6 * ir2
                u0 = muladd(c12, ir6, -c6) * ir6
                f += sw * f0 - (dsw * rinv) * u0
                E && (en += sw * u0)
            else
                if LJK == LJ_UNIFORM
                    f = muladd(muladd(c12_12u, ir6, -c6_6u), ir6 * ir2, f)
                else
                    f = muladd(muladd(T(12) * c12, ir6, -T(6) * c6), ir6 * ir2, f)
                end
                E && (en += muladd(c12, ir6, -c6) * ir6 - esh)
            end
        end
    end
    return f, en
end

# =========================
#   Stage 5: Zero-Spill `T128_reg` (`128` threads = 4 warps/CTA) Pair Kernel
# =========================
function _cm_pair_kernel!(fc, Ec, Vc, E_scalar, vtrace, need_rebuild,
                          posq, orig, excl, typ, ljp_s,
                          tile_ent, tile_im16, tile_sl16, tile_cnt, alloc_cnt, counts,
                          long_exo, long_exj, ljp_tab, lb_ljp, s6t,
                          lj_u::NTuple{4,T}, lrc2u::T, irc6::T, rc2_max::T, ntypes::Int32,
                          box::Union{NTuple{3,T},AbstractVector{T}}, ks_sh::Int32,
                          coul::CP_T, disp::DP_T, ljsw::LJClusterSwitch{T,VDWMOD},
                          ::Val{LJK}, ::Val{COUL}, ::Val{DISP}, ::Val{SHIFT},
                          ::Val{SAME_RC}, ::Val{HAS_LONG}, ::Val{EM}, ::Val{VT},
                          ::Val{FAST}, ::Val{CLEAR_REB}) where {T,CP_T,DP_T,VDWMOD,LJK,COUL,DISP,SHIFT,SAME_RC,HAS_LONG,EM,VT,FAST,CLEAR_REB}
    @inbounds begin
        counts[CL_ERR] != Int32(0) && return
        if CLEAR_REB && blockIdx().x == Int32(1) && blockIdx().y == Int32(1) && threadIdx().x == Int32(1)
            need_rebuild[1] = Int32(0)
        end
        S = blockIdx().x
        S > alloc_cnt[1] && return
        ne = tile_cnt[S]
        ne == Int32(0) && return
    end
    part = blockIdx().y - Int32(1)
    ea = (ne * part) >> ks_sh
    eb = (ne * (part + Int32(1))) >> ks_sh
    ea >= eb && return

    E_FULL   = (EM === :full)
    E_SC     = (EM === :scalar)
    NEED_LJ  = (LJK != LJ_NONE)
    NEED_TBL = (LJK == LJ_TABLE_SHARED)
    PREFOLD2 = FAST && (EM === :none) && !DISP && (VDWMOD != 2) && SAME_RC && COUL && NEED_TBL
    NEED_SAB = (LJK == LJ_SEPARABLE || LJK == LJ_MIXED)
    NEED_SS6 = (DISP && (LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL))

    tid    = threadIdx().x - Int32(1) # 0..127
    wid    = tid >> Int32(5)          # 0..3
    lane   = tid & Int32(31)
    ti     = lane & Int32(7)
    tj_loc = lane >> Int32(3)         # 0..3
    wp     = wid >> Int32(1)          # 0..1 (tile-strided warp pair)
    wj     = wid & Int32(1)           # 0..1 (J_4 half)
    tj     = (wj << Int32(2)) + tj_loc
    wshift = wj << Int32(3)

    posq = CUDA.Const(posq); orig = CUDA.Const(orig); excl = CUDA.Const(excl); typ = CUDA.Const(typ)
    ljp_s = CUDA.Const(ljp_s); tile_ent = CUDA.Const(tile_ent)
    tile_im16 = CUDA.Const(tile_im16); tile_sl16 = CUDA.Const(tile_sl16)
    long_exo = CUDA.Const(long_exo); long_exj = CUDA.Const(long_exj)
    ljp_tab = CUDA.Const(ljp_tab); lb_ljp = CUDA.Const(lb_ljp); s6t = CUDA.Const(s6t)

    sxq   = CuStaticSharedArray(NTuple{4,T}, 64)
    so    = CuStaticSharedArray(Int32,  64)
    sex   = CuStaticSharedArray(UInt64, 64)
    st_i  = CuStaticSharedArray(Int32,  NEED_LJ ? 64 : 1)
    sab   = CuStaticSharedArray(NTuple{2,T}, NEED_SAB ? 64 : 1)
    ss6   = CuStaticSharedArray(T, NEED_SS6 ? 64 : 1)
    ssh   = CuStaticSharedArray(NTuple{4,T}, 27)
    slb   = CuStaticSharedArray(NTuple{4,T}, LJK == LJ_LB_SHARED ? MAX_LB_TYPES : 1)
    sljp2 = CuStaticSharedArray(NTuple{2,T}, PREFOLD2 ? MAX_SHARED_TABLE : 1)
    sljp4 = CuStaticSharedArray(NTuple{4,T}, (NEED_TBL && !PREFOLD2) ? MAX_SHARED_TABLE : 1)
    s_fx  = CuStaticSharedArray(T, (64, 4))
    s_fy  = CuStaticSharedArray(T, (64, 4))
    s_fz  = CuStaticSharedArray(T, (64, 4))

    i_c8_g0 = (S - Int32(1)) << Int32(3)
    i_a0    = (S - Int32(1)) << Int32(6)
    big_c   = T(1e6)

    @inbounds begin
        if tid < Int32(27)
            Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
            ix = tid >= Int32(18) ? Int32(1) : (tid >= Int32(9) ? Int32(0) : Int32(-1))
            rem = tid - (ix + Int32(1)) * Int32(9)
            iy = rem >= Int32(6) ? Int32(1) : (rem >= Int32(3) ? Int32(0) : Int32(-1))
            iz = rem - (iy + Int32(1)) * Int32(3) - Int32(1)
            ssh[tid + Int32(1)] = (T(ix) * Lx, T(iy) * Ly, T(iz) * Lz, zero(T))
        end
        if NEED_TBL
            k = tid + Int32(1)
            nn = ntypes * ntypes
            while k <= nn
                e = ljp_tab[k]
                if PREFOLD2
                    sljp2[k] = (T(6) * e[1], T(12) * e[2])
                else
                    sljp4[k] = e
                end
                k += Int32(128)
            end
        elseif LJK == LJ_LB_SHARED
            k = tid + Int32(1)
            while k <= ntypes
                slb[k] = lb_ljp[k]
                k += Int32(128)
            end
        end
        if tid < Int32(64)
            as = i_a0 + tid + Int32(1)
            pq = posq[as]; oi = orig[as]
            if oi != Int32(0)
                sxq[tid + Int32(1)] = (pq[1], pq[2], pq[3], COUL ? (coul.C * pq[4]) : zero(T))
                so[tid + Int32(1)]  = oi
                sex[tid + Int32(1)] = excl[as]
                if NEED_LJ
                    tt = typ[as]
                    st_i[tid + Int32(1)] = if tt != Int32(0)
                        if LJK == LJ_TABLE_SHARED || LJK == LJ_TABLE_GLOBAL
                            (tt - Int32(1)) * ntypes
                        elseif LJK == LJ_LB_SHARED
                            tt - Int32(1)
                        else
                            Int32(0)
                        end
                    else
                        Int32(-1)
                    end
                    NEED_SAB && (sab[tid + Int32(1)] = ljp_s[as])
                    NEED_SS6 && (ss6[tid + Int32(1)] = tt != Int32(0) ? s6t[tt] : zero(T))
                end
            else
                sxq[tid + Int32(1)] = (-big_c, -big_c, -big_c, zero(T))
                so[tid + Int32(1)]  = Int32(0)
                sex[tid + Int32(1)] = CM_SELF_BIT
                if NEED_LJ
                    st_i[tid + Int32(1)] = Int32(-1)
                    NEED_SAB && (sab[tid + Int32(1)] = (zero(T), zero(T)))
                    NEED_SS6 && (ss6[tid + Int32(1)] = zero(T))
                end
            end
        end
    end
    sync_threads()

    rc2_cut = (SAME_RC && COUL) ? coul.rc2 : rc2_max
    c6_6u = T(6) * lj_u[1]; c12_12u = T(12) * lj_u[2]
    Base.Cartesian.@nexprs 8 c -> begin
        fxi_c = zero(T); fyi_c = zero(T); fzi_c = zero(T)
        ei_c = zero(T)
        w1i_c = zero(T); w2i_c = zero(T); w3i_c = zero(T)
        w4i_c = zero(T); w5i_c = zero(T); w6i_c = zero(T)
    end
    e_acc = 0.0
    wt_acc = 0.0

    e = ea + Int32(1) + wp
    while e <= eb
        @inbounds im16 = UInt32(tile_im16[e, S])
        imask = (im16 >> wshift) & UInt32(0xff)
        if imask != UInt32(0)
            @inbounds ent = tile_ent[e, S]
            j_g      = reinterpret(Int32, ent >> Int32(6))
            sh_id    = reinterpret(Int32, (ent >> Int32(1)) & UInt32(31))
            any_slow = (ent & UInt32(1)) != UInt32(0)
            slmask   = any_slow ? ((UInt32(@inbounds tile_sl16[e, S]) >> wshift) & UInt32(0xff)) : UInt32(0)
            fast_mask = imask & (~slmask)
            slow_mask = imask & slmask

            js = (j_g << Int32(3)) + tj + Int32(1)
            @inbounds begin
                sh  = ssh[sh_id + Int32(1)]
                jpq = posq[js]
                tyj = NEED_LJ ? typ[js] : Int32(0)
                a6j, a12j = NEED_SAB ? ljp_s[js] : (zero(T), zero(T))
            end
            xj = jpq[1] + sh[1]; yj = jpq[2] + sh[2]; zj = jpq[3] + sh[3]; qj = jpq[4]
            fjx = zero(T); fjy = zero(T); fjz = zero(T)
            e_tile = zero(T); wt_tile = zero(T)
            ej = zero(T)
            vj1 = zero(T); vj2 = zero(T); vj3 = zero(T)
            vj4 = zero(T); vj5 = zero(T); vj6 = zero(T)

            if fast_mask != UInt32(0)
                Base.Cartesian.@nexprs 8 c -> begin
                    if ((fast_mask >> (c - 1)) & UInt32(1)) != UInt32(0)
                        ii = Int32((c - 1) * 8) + ti + Int32(1)
                        @inbounds xi, yi, zi, qic = sxq[ii]
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        if r2 < rc2_cut
                            ti_off = NEED_LJ ? (@inbounds st_i[ii]) : Int32(-1)
                            s6i_v  = NEED_SAB ? (@inbounds sab[ii][1]) : (NEED_SS6 ? (@inbounds ss6[ii]) : zero(T))
                            s12i_v = NEED_SAB ? (@inbounds sab[ii][2]) : zero(T)
                            f, en = _cm_eval_pair(r2, qic, qj, ti_off, tyj, s6i_v, s12i_v, a6j, a12j,
                                                  s6t, slb, sljp2, sljp4, ljp_tab, lj_u, c6_6u, c12_12u, lrc2u, irc6,
                                                  coul, disp, ljsw, Val(LJK), Val(COUL), Val(DISP), Val(SHIFT),
                                                  Val(SAME_RC), Val(PREFOLD2), Val(EM), Val(FAST))
                            E_SC && (e_tile += en)
                            VT && (wt_tile = muladd(f, r2, wt_tile))
                            fxp = f * dx; fyp = f * dy; fzp = f * dz
                            fxi_c += fxp; fyi_c += fyp; fzi_c += fzp
                            fjx -= fxp; fjy -= fyp; fjz -= fzp
                            if E_FULL
                                hen = T(0.5) * en
                                v1 = T(0.5) * fxp * dx; v2 = T(0.5) * fyp * dy; v3 = T(0.5) * fzp * dz
                                v4 = T(0.5) * fxp * dy; v5 = T(0.5) * fxp * dz; v6 = T(0.5) * fyp * dz
                                ei_c += hen; w1i_c += v1; w2i_c += v2; w3i_c += v3; w4i_c += v4; w5i_c += v5; w6i_c += v6
                                ej += hen; vj1 += v1; vj2 += v2; vj3 += v3; vj4 += v4; vj5 += v5; vj6 += v6
                            end
                        end
                    end
                end
            end

            if slow_mask != UInt32(0)
                @inbounds oj = orig[js]
                while slow_mask != UInt32(0)
                    c0 = unsafe_trunc(Int32, trailing_zeros(slow_mask))
                    slow_mask &= slow_mask - UInt32(1)
                    is_diag = (sh_id == Int32(13)) & (j_g == i_c8_g0 + c0)
                    if !is_diag || (tj > ti)
                        ii = (c0 << Int32(3)) + ti + Int32(1)
                        @inbounds xi, yi, zi, qic = sxq[ii]
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        if r2 < rc2_cut
                            @inbounds if !_cm_is_excluded(sex[ii], so[ii], oj, long_exo, long_exj, Val(HAS_LONG))
                                ti_off = NEED_LJ ? (@inbounds st_i[ii]) : Int32(-1)
                                s6i_v  = NEED_SAB ? (@inbounds sab[ii][1]) : (NEED_SS6 ? (@inbounds ss6[ii]) : zero(T))
                                s12i_v = NEED_SAB ? (@inbounds sab[ii][2]) : zero(T)
                                f, en = _cm_eval_pair(r2, qic, qj, ti_off, tyj, s6i_v, s12i_v, a6j, a12j,
                                                      s6t, slb, sljp2, sljp4, ljp_tab, lj_u, c6_6u, c12_12u, lrc2u, irc6,
                                                      coul, disp, ljsw, Val(LJK), Val(COUL), Val(DISP), Val(SHIFT),
                                                      Val(SAME_RC), Val(PREFOLD2), Val(EM), Val(FAST))
                                E_SC && (e_tile += en)
                                VT && (wt_tile = muladd(f, r2, wt_tile))
                                fxp = f * dx; fyp = f * dy; fzp = f * dz
                                Base.Cartesian.@nif 8 d -> (c0 == Int32(d - 1)) d -> (fxi_d += fxp; fyi_d += fyp; fzi_d += fzp)
                                fjx -= fxp; fjy -= fyp; fjz -= fzp
                                if E_FULL
                                    hen = T(0.5) * en
                                    v1 = T(0.5) * fxp * dx; v2 = T(0.5) * fyp * dy; v3 = T(0.5) * fzp * dz
                                    v4 = T(0.5) * fxp * dy; v5 = T(0.5) * fxp * dz; v6 = T(0.5) * fyp * dz
                                    Base.Cartesian.@nif 8 d -> (c0 == Int32(d - 1)) d -> (ei_d += hen; w1i_d += v1; w2i_d += v2; w3i_d += v3; w4i_d += v4; w5i_d += v5; w6i_d += v6)
                                    ej += hen; vj1 += v1; vj2 += v2; vj3 += v3; vj4 += v4; vj5 += v5; vj6 += v6
                                end
                            end
                        end
                    end
                end
            end

            E_SC && (e_acc += Float64(e_tile))
            VT && (wt_acc += Float64(wt_tile))
            r = _reduce3(fjx, fjy, fjz, ti)
            if (ti < Int32(3)) & (r != zero(T))
                @inbounds Definitions.@red fc[js, ti + Int32(1)] += _cm_acc(fc, r)
            end
            if E_FULL
                rv1 = _reduce3(vj1, vj2, vj3, ti)
                rv2 = _reduce3(vj4, vj5, vj6, ti)
                ej = _sum8(ej)
                if ti < Int32(3)
                    rv1 != zero(T) && (@inbounds Definitions.@red Vc[js, ti + Int32(1)] += _cm_acc(Vc, rv1))
                    rv2 != zero(T) && (@inbounds Definitions.@red Vc[js, ti + Int32(4)] += _cm_acc(Vc, rv2))
                end
                (ti == Int32(0)) & (ej != zero(T)) && (@inbounds Definitions.@red Ec[js] += _cm_acc(Ec, ej))
            end
        end
        e += Int32(2)
    end

    if E_SC
        e64 = _cm_warp_sum_f64(e_acc)
        lane == Int32(0) && e64 != 0.0 && (Definitions.@red E_scalar[1] += e64)
    end
    if VT
        w64 = _cm_warp_sum_f64(wt_acc)
        lane == Int32(0) && w64 != 0.0 && (Definitions.@red vtrace[1] += w64)
    end

    # Reduce each warp's 8 I_8s into SMEM s_fx/y/z[:, wid+1], then CTA-wide sum -> 1 atomic per i-atom!
    Base.Cartesian.@nexprs 8 c -> begin
        fxi_c = _reduce_i(fxi_c); fyi_c = _reduce_i(fyi_c); fzi_c = _reduce_i(fzi_c)
        if E_FULL
            ei_c = _reduce_i(ei_c)
            w1i_c = _reduce_i(w1i_c); w2i_c = _reduce_i(w2i_c); w3i_c = _reduce_i(w3i_c)
            w4i_c = _reduce_i(w4i_c); w5i_c = _reduce_i(w5i_c); w6i_c = _reduce_i(w6i_c)
        end
    end
    if lane < Int32(8)
        Base.Cartesian.@nexprs 8 c -> begin
            ii = Int32((c - 1) * 8) + lane + Int32(1)
            @inbounds begin
                s_fx[ii, wid + Int32(1)] = fxi_c
                s_fy[ii, wid + Int32(1)] = fyi_c
                s_fz[ii, wid + Int32(1)] = fzi_c
                if E_FULL
                    ai = i_a0 + ii
                    ei_c != zero(T) && (Definitions.@red Ec[ai] += _cm_acc(Ec, ei_c))
                    w1i_c != zero(T) && (Definitions.@red Vc[ai, 1] += _cm_acc(Vc, w1i_c))
                    w2i_c != zero(T) && (Definitions.@red Vc[ai, 2] += _cm_acc(Vc, w2i_c))
                    w3i_c != zero(T) && (Definitions.@red Vc[ai, 3] += _cm_acc(Vc, w3i_c))
                    w4i_c != zero(T) && (Definitions.@red Vc[ai, 4] += _cm_acc(Vc, w4i_c))
                    w5i_c != zero(T) && (Definitions.@red Vc[ai, 5] += _cm_acc(Vc, w5i_c))
                    w6i_c != zero(T) && (Definitions.@red Vc[ai, 6] += _cm_acc(Vc, w6i_c))
                end
            end
        end
    end
    sync_threads()
    if tid < Int32(64)
        @inbounds begin
            fx_tot = (s_fx[tid + Int32(1), 1] + s_fx[tid + Int32(1), 2]) +
                     (s_fx[tid + Int32(1), 3] + s_fx[tid + Int32(1), 4])
            fy_tot = (s_fy[tid + Int32(1), 1] + s_fy[tid + Int32(1), 2]) +
                     (s_fy[tid + Int32(1), 3] + s_fy[tid + Int32(1), 4])
            fz_tot = (s_fz[tid + Int32(1), 1] + s_fz[tid + Int32(1), 2]) +
                     (s_fz[tid + Int32(1), 3] + s_fz[tid + Int32(1), 4])
            ai = i_a0 + tid + Int32(1)
            fx_tot != zero(T) && (Definitions.@red fc[ai, 1] += _cm_acc(fc, fx_tot))
            fy_tot != zero(T) && (Definitions.@red fc[ai, 2] += _cm_acc(fc, fy_tot))
            fz_tot != zero(T) && (Definitions.@red fc[ai, 3] += _cm_acc(fc, fz_tot))
        end
    end
    return
end

# =========================
#   Host Enqueue Interface for Pair Evaluation
# =========================
"""
    enqueue_pairs!(cm::CellMatrixEngine, ::Val{EM}=Val(:none); trace=false)

Enqueue the 128-thread (`4`-warp `T128_reg`) super-cluster pair kernel in energy
mode `Val(:none)` (forces only), `Val(:scalar)` (total direct-space potential
energy accumulated into `cm.E_scalar[1]`, zero `Epot`/`V` writes), or `Val(:full)`
(per-atom `Ec` and `Vc`).
"""
function enqueue_pairs!(cm::CellMatrixEngine{T}, ::Val{EM}=Val(:none);
                        trace::Bool=false) where {T,EM}
    (EM === :none || EM === :scalar || EM === :full) ||
        throw(ArgumentError("CellMatrix energy mode must be :none, :scalar or :full (got :$EM)."))
    if EM === :scalar
        @cuda threads=1 blocks=1 _cm_zero_f64_kernel!(cm.E_scalar)
    end
    cm.N == 0 && return nothing
    fast = FAST_PAIR_BODY[]
    same_rc = fast && cm.same_rc
    rc2_max = nextfloat(max(T(Float64(cm.rmax)^2), cm.lrc2u,
                            cm.coulomb ? cm.coul.rc2 : zero(T),
                            cm.dispersion ? cm.disp.rc2 : zero(T)))
    ks = _cm_split_ks(cm.max_sup)
    ks_sh = Int32(trailing_zeros(ks))
    fc_buf = cm.use_fixed64 ? cm.fc_i64 : cm.fc
    Ec_buf = cm.use_fixed64 ? cm.Ec_i64 : cm.Ec
    Vc_buf = cm.use_fixed64 ? cm.Vc_i64 : cm.Vc
    clear_reb = cm.skin_eff > zero(T)
    is_mono = (!cm.coulomb || _is_mono_poly(cm.coul)) && (!cm.dispersion || _is_mono_poly(cm.disp))
    args = (fc_buf, Ec_buf, Vc_buf, cm.E_scalar, cm.vtrace, cm.need_rebuild,
            cm.posq, cm.orig, cm.excl, cm.typ_s, cm.ljp_s,
            cm.tile_ent, cm.tile_im16, cm.tile_sl16, cm.tile_cnt, cm.alloc_cnt, cm.counts,
            cm.long_exo, cm.long_exj, cm.ljp, cm.lb_ljp, cm.s6t,
            cm.lj_uniform, cm.lrc2u, cm.irc6, rc2_max, cm.ntypes, cm.geom, ks_sh,
            cm.coul, cm.disp, cm.ljsw,
            Val(cm.ljk), Val(cm.coulomb), Val(cm.dispersion), Val(cm.irc6 != zero(T)),
            Val(same_rc), Val(cm.has_long_excl), Val(EM), Val(trace), Val(fast), Val(clear_reb))
    if T === Float32 && EM === :none && !trace && is_mono
        @cuda threads=128 blocks=(cm.max_sup, ks) maxregs=64 _cm_pair_kernel!(args...)
    else
        @cuda threads=128 blocks=(cm.max_sup, ks) _cm_pair_kernel!(args...)
    end
    return nothing
end
