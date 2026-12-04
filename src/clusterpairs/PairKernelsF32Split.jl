# =========================
#   Tile-Level Fast/Slow Split Compaction & Production F32 Direct-Space Kernels
# =========================
# Splits each pruned working-list entry into:
# - `m8w_fast` (~96% clean off-diagonal, non-excluded, `sh_id < 27` `C_8 × J_4` tiles),
#   evaluated by `_cluster_pair_kernel_f32shift_fast_clean!` (2-warp 64-thread CTA, `maxregs=64`,
#   `0 B` spill, zero inline slow path, `vote_any_sync` warp-uniform skip, branchless fixed64);
# - `slow_tiles` (~4% self-cluster, excluded, or `sh_id == 27` MIC tiles packed as
#   `(w0, m64)::NTuple{2,UInt64}`), evaluated by `_cluster_pair_kernel_f32shift_slow_flat!`
#   (1-warp-per-tile grid-stride, ~33 regs, `0 B` spill, zero load imbalance).
# `m8w` itself remains 100% untouched for energy, virial-trace, DualRC, MC-scalar, and fallback paths.

@inline function _split_entry_slow_masks(ent::UInt32, m16::UInt16, S0::Int32, xb::Int32, masks_c)
    m0 = UInt32(m16 & UInt16(0xff))
    m1 = UInt32(m16 >> Int32(8))
    hasx = (ent & UInt32(1)) != UInt32(0)
    cj = Int32(ent >> Int32(6))
    sh_id = Int32((ent >> Int32(1)) & UInt32(31))
    offdiag = (cj >> Int32(3)) != S0
    if !hasx && offdiag && (sh_id < Int32(27))
        return m16, UInt32(0), UInt32(0), false, cj, sh_id, hasx
    end
    if sh_id == Int32(27)
        return UInt16(0), m0, m1, false, cj, sh_id, hasx
    end
    s_diag = offdiag ? UInt32(0) : (UInt32(1) << (cj & Int32(7)))
    sm0 = s_diag & m0
    sm1 = s_diag & m1
    self_c8 = !offdiag && (sh_id == Int32(13)) && ((sm0 | sm1) != UInt32(0))
    if hasx
        chk = (m0 | m1) & ~s_diag
        @inbounds while chk != UInt32(0)
            c0 = unsafe_trunc(Int32, trailing_zeros(chk))
            chk &= chk - UInt32(1)
            m64 = masks_c[xb + c0 + Int32(1)]
            bit = UInt32(1) << c0
            ((m64 & UInt64(0x0f0f0f0f0f0f0f0f)) != UInt64(0)) && ((m0 & bit) != UInt32(0)) && (sm0 |= bit)
            ((m64 & UInt64(0xf0f0f0f0f0f0f0f0)) != UInt64(0)) && ((m1 & bit) != UInt32(0)) && (sm1 |= bit)
        end
    end
    m16_fast = unsafe_trunc(UInt16, (m0 & ~sm0) | ((m1 & ~sm1) << Int32(8)))
    if self_c8
        sm0 &= ~s_diag
        sm1 &= ~s_diag
    end
    return m16_fast, sm0, sm1, self_c8, cj, sh_id, hasx
end

@inline function _emit_slow_tiles_warp!(slow_tiles, slow_cap::Int32, counts, masks_c,
                                        S0::Int32, lane::Int32,
                                        sm0::UInt32, sm1::UInt32, self_c8::Bool,
                                        cj::Int32, sh_id::Int32, hasx::Bool, xb::Int32)
    nt = Int32(count_ones(sm0) + count_ones(sm1)) + Int32(self_c8)
    vote_any_sync(0xffffffff, nt != Int32(0)) || return nothing
    incl = nt
    y = shfl_up_sync(0xffffffff, incl, UInt32(1));  lane >= Int32(1)  && (incl += y)
    y = shfl_up_sync(0xffffffff, incl, UInt32(2));  lane >= Int32(2)  && (incl += y)
    y = shfl_up_sync(0xffffffff, incl, UInt32(4));  lane >= Int32(4)  && (incl += y)
    y = shfl_up_sync(0xffffffff, incl, UInt32(8));  lane >= Int32(8)  && (incl += y)
    y = shfl_up_sync(0xffffffff, incl, UInt32(16)); lane >= Int32(16) && (incl += y)
    tot = shfl_sync(0xffffffff, incl, UInt32(32))
    base_t = Int32(0)
    @inbounds if lane == Int32(31)
        base_t = _fetch_add!(pointer(counts, CL_NSLOW), tot)
        if base_t + tot > slow_cap && !_list_invalid(counts)
            counts[CL_ERR] = CL_ERR_SLOW_CAPACITY
            counts[CL_REQ] = base_t + tot
        end
    end
    base_t = shfl_sync(0xffffffff, base_t, UInt32(32))
    if nt != Int32(0)
        p = base_t + (incl - nt)
        ci_base = S0 << Int32(3)
        if self_c8
            c0 = cj & Int32(7)
            p += Int32(1)
            @inbounds if p <= slow_cap
                m64 = hasx ? masks_c[xb + c0 + Int32(1)] : UInt64(0)
                _stg_v2u64!(slow_tiles, p, UInt64((ci_base + c0) % UInt32) | (UInt64(28) << Int32(56)), m64)
            end
        end
        sh_hi = UInt64(sh_id % UInt32) << Int32(56)
        j4_0 = UInt64((cj << Int32(1)) % UInt32) << Int32(28)
        @inbounds while sm0 != UInt32(0)
            c0 = unsafe_trunc(Int32, trailing_zeros(sm0))
            sm0 &= sm0 - UInt32(1)
            p += Int32(1)
            if p <= slow_cap
                m64 = hasx ? masks_c[xb + c0 + Int32(1)] : UInt64(0)
                _stg_v2u64!(slow_tiles, p, UInt64((ci_base + c0) % UInt32) | j4_0 | sh_hi, m64)
            end
        end
        j4_1 = UInt64(((cj << Int32(1)) | Int32(1)) % UInt32) << Int32(28)
        @inbounds while sm1 != UInt32(0)
            c0 = unsafe_trunc(Int32, trailing_zeros(sm1))
            sm1 &= sm1 - UInt32(1)
            p += Int32(1)
            if p <= slow_cap
                m64 = hasx ? masks_c[xb + c0 + Int32(1)] : UInt64(0)
                _stg_v2u64!(slow_tiles, p, UInt64((ci_base + c0) % UInt32) | j4_1 | sh_hi, m64)
            end
        end
    end
    return nothing
end

# Coalesced single-pass compaction writing `cjw`, untouched `m8w`, `xidw`, plus tile-split
# `m8w_fast` and flat `slow_tiles` (1 warp per super-cluster `S`; all loops warp-uniform).
function _compact_from_cjf_split_kernel!(cjw, m8w, m8w_fast, xidw, slow_tiles, slow_cap::Int32,
                                         sciw, counts, cjf, m8, xido, masks, scio)
    lane = (threadIdx().x - Int32(1)) & Int32(31)
    S = (blockIdx().x - Int32(1)) * (blockDim().x >> Int32(5)) + ((threadIdx().x - Int32(1)) >> Int32(5)) + Int32(1)
    @inbounds (S > counts[CL_NS] || _list_invalid(counts)) && return
    S0 = S - Int32(1)
    cjf_c = CUDA.Const(cjf); xido_c = CUDA.Const(xido); masks_c = CUDA.Const(masks)
    scio_c = CUDA.Const(scio); sciw_c = CUDA.Const(sciw)
    @inbounds begin
        e0 = scio_c[S]; e1 = scio_c[S + Int32(1)]
        out = sciw_c[S]
        n_target = sciw_c[S + Int32(1)] - out
        n_target == Int32(0) && return
        if n_target == (e1 - e0)
            base = e0; pbase = out
            while base < e1
                e = base + lane + Int32(1)
                live = e <= e1
                sm0 = UInt32(0); sm1 = UInt32(0); self_c8 = false
                cj = Int32(0); sh_id = Int32(0); hasx = false; xb = Int32(0)
                if live
                    p = pbase + lane + Int32(1)
                    m16 = _ldg_u16_aligned(m8, e)
                    ent = cjf_c[e]
                    cjw[p] = ent
                    _store_u16_aligned!(m8w, p, m16)
                    if (ent & UInt32(1)) != UInt32(0)
                        xe = xido_c[e]
                        xidw[p] = xe
                        xb = (xe - Int32(1)) * Int32(8)
                    end
                    m16_f, sm0, sm1, self_c8, cj, sh_id, hasx = _split_entry_slow_masks(ent, m16, S0, xb, masks_c)
                    _store_u16_aligned!(m8w_fast, p, m16_f)
                end
                _emit_slow_tiles_warp!(slow_tiles, slow_cap, counts, masks_c, S0, lane, sm0, sm1, self_c8, cj, sh_id, hasx, xb)
                base += Int32(32); pbase += Int32(32)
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
            ent_a = ea <= e1 ? cjf_c[ea] : UInt32(0)
            m16_b = eb <= e1 ? _ldg_u16_aligned(m8, eb) : UInt16(0)
            ent_b = eb <= e1 ? cjf_c[eb] : UInt32(0)

            live_a = m16_a != UInt16(0)
            bal_a = vote_ballot_sync(0xffffffff, live_a)
            if bal_a != UInt32(0)
                sm0 = UInt32(0); sm1 = UInt32(0); self_c8 = false
                cj = Int32(0); sh_id = Int32(0); hasx = false; xb = Int32(0)
                if live_a
                    pos = out + n + (bal_a == UInt32(0xffffffff) ? lane : Int32(count_ones(bal_a & lmask))) + Int32(1)
                    cjw[pos] = ent_a
                    _store_u16_aligned!(m8w, pos, m16_a)
                    if (ent_a & UInt32(1)) != UInt32(0)
                        xe = xido_c[ea]
                        xidw[pos] = xe
                        xb = (xe - Int32(1)) * Int32(8)
                    end
                    m16_f, sm0, sm1, self_c8, cj, sh_id, hasx = _split_entry_slow_masks(ent_a, m16_a, S0, xb, masks_c)
                    _store_u16_aligned!(m8w_fast, pos, m16_f)
                end
                _emit_slow_tiles_warp!(slow_tiles, slow_cap, counts, masks_c, S0, lane, sm0, sm1, self_c8, cj, sh_id, hasx, xb)
                n += Int32(count_ones(bal_a))
                n >= n_target && break
            end

            live_b = m16_b != UInt16(0)
            bal_b = vote_ballot_sync(0xffffffff, live_b)
            if bal_b != UInt32(0)
                sm0 = UInt32(0); sm1 = UInt32(0); self_c8 = false
                cj = Int32(0); sh_id = Int32(0); hasx = false; xb = Int32(0)
                if live_b
                    pos = out + n + (bal_b == UInt32(0xffffffff) ? lane : Int32(count_ones(bal_b & lmask))) + Int32(1)
                    cjw[pos] = ent_b
                    _store_u16_aligned!(m8w, pos, m16_b)
                    if (ent_b & UInt32(1)) != UInt32(0)
                        xe = xido_c[eb]
                        xidw[pos] = xe
                        xb = (xe - Int32(1)) * Int32(8)
                    end
                    m16_f, sm0, sm1, self_c8, cj, sh_id, hasx = _split_entry_slow_masks(ent_b, m16_b, S0, xb, masks_c)
                    _store_u16_aligned!(m8w_fast, pos, m16_f)
                end
                _emit_slow_tiles_warp!(slow_tiles, slow_cap, counts, masks_c, S0, lane, sm0, sm1, self_c8, cj, sh_id, hasx, xb)
                n += Int32(count_ones(bal_b))
                n >= n_target && break
            end
            base += Int32(64)
        end
    end
    return
end

# Refresh `m8w_fast`, `slow_tiles`, and `counts[CL_NSLOW]` directly from an existing live
# working list `(sciw, cjw, m8w, xidw)` (used after MC barostat working-list commit/restore).
function _zero_nslow_kernel!(counts)
    @inbounds counts[CL_NSLOW] = Int32(0)
    return
end

function _rebuild_split_from_wlist_kernel!(m8w_fast, slow_tiles, slow_cap::Int32,
                                           sciw, cjw, m8w, xidw, masks, counts)
    lane = (threadIdx().x - Int32(1)) & Int32(31)
    S = (blockIdx().x - Int32(1)) * (blockDim().x >> Int32(5)) + ((threadIdx().x - Int32(1)) >> Int32(5)) + Int32(1)
    @inbounds (S > counts[CL_NS] || _list_invalid(counts)) && return
    S0 = S - Int32(1)
    sciw_c = CUDA.Const(sciw); cjw_c = CUDA.Const(cjw); xidw_c = CUDA.Const(xidw); masks_c = CUDA.Const(masks)
    @inbounds begin
        e0 = sciw_c[S]; e1 = sciw_c[S + Int32(1)]
        base = e0
        while base < e1
            p = base + lane + Int32(1)
            live = p <= e1
            sm0 = UInt32(0); sm1 = UInt32(0); self_c8 = false
            cj = Int32(0); sh_id = Int32(0); hasx = false; xb = Int32(0)
            if live
                m16 = _ldg_u16_aligned(m8w, p)
                ent = cjw_c[p]
                if (ent & UInt32(1)) != UInt32(0)
                    xb = (xidw_c[p] - Int32(1)) * Int32(8)
                end
                m16_f, sm0, sm1, self_c8, cj, sh_id, hasx = _split_entry_slow_masks(ent, m16, S0, xb, masks_c)
                _store_u16_aligned!(m8w_fast, p, m16_f)
            end
            _emit_slow_tiles_warp!(slow_tiles, slow_cap, counts, masks_c, S0, lane, sm0, sm1, self_c8, cj, sh_id, hasx, xb)
            base += Int32(32)
        end
    end
    return
end

function rebuild_split_from_wlist!(L::ClusterPairList{T}; launch::Bool=true) where {T}
    (T === Float32 && L.slow_cap > 0 && L.NSmax > 0) || return nothing
    kz = @cuda launch=false _zero_nslow_kernel!(L.counts)
    kr = @cuda launch=false _rebuild_split_from_wlist_kernel!(
        L.m8w_fast, L.slow_tiles, Int32(L.slow_cap), L.sciw, L.cjw, L.m8w, L.xidw, L.masks, L.counts)
    if launch
        kz(L.counts; threads=1, blocks=1)
        kr(L.m8w_fast, L.slow_tiles, Int32(L.slow_cap), L.sciw, L.cjw, L.m8w, L.xidw, L.masks, L.counts;
           threads=128, blocks=cld(L.NSmax, 4))
    end
    return nothing
end

# ---------- Clean fast-tile F32-shift force kernel (2-warp 64-thread CTA, maxregs=64, 0 B spill) ----------

@inline function _cluster_pair_kernel_f32shift_fast_clean!(fc_data, fc_scale::Float32, fc_stride::Int32,
                                                   posq, ts, s6, sci, cjl, m8_fast, counts,
                                                   box::Union{NTuple{3,Float32},AbstractVector{Float32}},
                                                   ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32,
                                                   coul::CP, disp::DPL,
                                                   ljsw::LJClusterSwitch{Float32,VDWMOD},
                                                   ::Val{LJK}, ::Val{DISP}, ::Val{FIX64},
                                                   ::Val{COUL}=Val(true), ::Val{HAS_DC6}=Val(true)) where {CP,DPL,VDWMOD,LJK,DISP,FIX64,COUL,HAS_DC6}
    SHARE_CX = COUL && _has_coul_x(coul)
    USE_EO = COUL && _f32_coul_use_eo(coul)
    NEED_SS6 = DISP && HAS_DC6 && (LJK == LJ_TABLE_SHARED)
    DIRECT_IR2 = !COUL && (VDWMOD == 0) && !(DISP && HAS_DC6)
    rc2 = COUL ? coul.rc2 : lj_u[3]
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
    wj = wid
    e = e0 + Int32(1) + part
    e > eb && return

    OFF_SXQ  = 0
    OFF_SSH  = 16 * SUPER
    OFF_STB  = OFF_SSH + 16 * 27
    OFF_SS6  = OFF_STB + (LJK == LJ_UNIFORM ? 0 : 4 * SUPER)
    OFF_SS6T = OFF_SS6 + (NEED_SS6 ? 4 * SUPER : 0)
    PAIR_BYTES = OFF_SS6T + (NEED_SS6 ? 4 * 32 : 0)
    TOTAL_U128 = cld(max(PAIR_BYTES, 3 * 2 * SUPER * 4), 16)

    smem = CuStaticSharedArray(UInt128, TOTAL_U128)
    sxq  = _smem_vec(smem, UInt128, OFF_SXQ, SUPER)
    ssh  = _smem_vec(smem, UInt128, OFF_SSH, 27)
    stb  = _smem_vec(smem, Int32, LJK == LJ_UNIFORM ? 0 : OFF_STB, LJK == LJ_UNIFORM ? 1 : SUPER)
    ss6  = _smem_vec(smem, Float32, NEED_SS6 ? OFF_SS6 : 0, NEED_SS6 ? SUPER : 1)
    ss6t = _smem_vec(smem, Float32, NEED_SS6 ? OFF_SS6T : 0, NEED_SS6 ? 32 : 1)

    ts = CUDA.Const(ts); s6 = CUDA.Const(s6); s6t = CUDA.Const(s6t)
    cjl = CUDA.Const(cjl); m8_fast = CUDA.Const(m8_fast)

    i_lj_bits = UInt32(0)
    @inbounds begin
        a_loc = tid + Int32(1)
        a = S * Int32(SUPER) + a_loc
        pq = _ldg_v4f32(posq, a)
        _sts_v4f32!(sxq, a_loc, (pq[1], pq[2], pq[3], COUL ? coul.C * pq[4] : 0.0f0))
        if LJK != LJ_UNIFORM
            ty_a = ts[a]
            stb[a_loc] = ty_a != Int32(0) ? (ty_a - Int32(1)) * ntypes : Int32(-1)
            NEED_SS6 && (ss6[a_loc] = s6[a])
        end
        if tid < Int32(27)
            Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
            _sts_v4f32!(ssh, tid + Int32(1), _shift_vec(tid, Lx, Ly, Lz))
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
    r_chk = 0.0f0
    Base.Cartesian.@nexprs 8 c -> (fxi_c = 0.0f0; fyi_c = 0.0f0; fzi_c = 0.0f0)

    @inbounds begin
        while e <= eb
            imask = UInt32(m8_fast[Int32(2) * e - Int32(1) + wj])
            if vote_any_sync(0xffffffff, imask != UInt32(0))
                ent = cjl[e]
                cj = Int32(ent >> Int32(6))
                sh_id = Int32((ent >> Int32(1)) & UInt32(31))
                js = cj * Int32(CLUSTER) + ((wj << Int32(2)) + tj_loc) + Int32(1)
                jpq = _ldg_v4f32(posq, js)
                tyj = ts[js]
                ij_lj = (tyj != Int32(0)) ? i_lj_bits : UInt32(0)
                sh = _lds_v4f32(ssh, sh_id + Int32(1))
                xj = jpq[1] + sh[1]; yj = jpq[2] + sh[2]; zj = jpq[3] + sh[3]; qj = jpq[4]
                fjx = 0.0f0; fjy = 0.0f0; fjz = 0.0f0

                eff_mask = COUL ? imask : (imask & ij_lj)
                Base.Cartesian.@nexprs 8 c -> begin
                    if ((eff_mask >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                        ii = Int32((c - 1) * 8) + ti + Int32(1)
                        xi, yi, zi, qi = _lds_v4f32(sxq, ii)
                        dx = xi - xj; dy = yi - yj; dz = zi - zj
                        r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                        if (r2 > 0.0f0) & (r2 < rc2)
                            if COUL
                                f, rinv, ir2, x_c = _f32_eval_fast_coul(r2, qi, qj, coul, Val(USE_EO))
                                if ((ij_lj >> Int32(c - 1)) & UInt32(1)) != UInt32(0)
                                    if LJK == LJ_UNIFORM
                                        f += _f32_eval_fast_lj(r2, rinv, ir2, x_c, Int32(0), Int32(0), 0.0f0,
                                                               c6_u, c12_u, c6m_u, ljp2, ss6t, disp, ljsw,
                                                               Val(LJ_UNIFORM), Val(DISP), Val(false), Val(SHARE_CX), Val(HAS_DC6))
                                    else
                                        ti_off = stb[ii]
                                        s6i = NEED_SS6 ? ss6[ii] : 0.0f0
                                        f += _f32_eval_fast_lj(r2, rinv, ir2, x_c, ti_off, tyj, s6i,
                                                               c6_u, c12_u, c6m_u, ljp2, ss6t, disp, ljsw,
                                                               Val(LJ_TABLE_SHARED), Val(DISP), Val(false), Val(SHARE_CX), Val(HAS_DC6))
                                    end
                                end
                            else
                                rinv = DIRECT_IR2 ? 0.0f0 : _rsqrt_ftz(r2)
                                ir2 = DIRECT_IR2 ? (1.0f0 / r2) : (rinv * rinv)
                                if LJK == LJ_UNIFORM
                                    f = _f32_eval_fast_lj(r2, rinv, ir2, 0.0f0, Int32(0), Int32(0), 0.0f0,
                                                          c6_u, c12_u, c6m_u, ljp2, ss6t, disp, ljsw,
                                                          Val(LJ_UNIFORM), Val(DISP), Val(false), Val(false), Val(HAS_DC6))
                                else
                                    ti_off = stb[ii]
                                    s6i = NEED_SS6 ? ss6[ii] : 0.0f0
                                    f = _f32_eval_fast_lj(r2, rinv, ir2, 0.0f0, ti_off, tyj, s6i,
                                                          c6_u, c12_u, c6m_u, ljp2, ss6t, disp, ljsw,
                                                          Val(LJ_TABLE_SHARED), Val(DISP), Val(false), Val(false), Val(HAS_DC6))
                                end
                            end
                            fxp = f * dx; fyp = f * dy; fzp = f * dz
                            fxi_c += fxp; fyi_c += fyp; fzi_c += fzp
                            fjx -= fxp; fjy -= fyp; fjz -= fzp
                        end
                    end
                end

                r = _reduce3(fjx, fjy, fjz, ti)
                if (ti < Int32(3)) & (r != 0.0f0)
                    r_chk = _red_force_rchk!(fc_data, js + ti * fc_stride, r, fc_scale, r_chk)
                end
            end
            e += gridDim().x
            wj = wj ⊻ Int32(1)
        end

        Base.Cartesian.@nexprs 8 c -> begin
            fxi_c = _reduce_i(fxi_c); fyi_c = _reduce_i(fyi_c); fzi_c = _reduce_i(fzi_c)
        end
        sync_threads()
        s_fx = _smem_mat(smem, Float32, 0, SUPER, 2)
        s_fy = _smem_mat(smem, Float32, 4 * SUPER * 2, SUPER, 2)
        s_fz = _smem_mat(smem, Float32, 8 * SUPER * 2, SUPER, 2)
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
        ai = (blockIdx().y - Int32(1)) * Int32(SUPER) + tid_e + Int32(1)
        fx_t = s_fx[tid_e + Int32(1), 1] + s_fx[tid_e + Int32(1), 2]
        fy_t = s_fy[tid_e + Int32(1), 1] + s_fy[tid_e + Int32(1), 2]
        fz_t = s_fz[tid_e + Int32(1), 1] + s_fz[tid_e + Int32(1), 2]
        fx_t != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, ai, fx_t, fc_scale, r_chk))
        fy_t != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, ai + fc_stride, fy_t, fc_scale, r_chk))
        fz_t != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, ai + Int32(2) * fc_stride, fz_t, fc_scale, r_chk))
        FIX64 && _latch_fixed64_rchk!(counts, r_chk, fc_scale)
    end
    return
end

# ---------- Flat 1-warp-per-tile slow-tile F32-shift kernel (~42 regs, 0 B SMEM, 0 B spill) ----------
# Handles both merged circular 28-pair same-image C_8 self-clusters (`sh_id == 28`, 87.5% lane
# utilization, 3x fewer atomics) and off-diagonal excluded / shifted / MIC tiles (`sh_id < 28`).
@inline function _cluster_pair_kernel_f32shift_slow_flat!(fc_data, fc_scale::Float32, fc_stride::Int32,
                                                  posq, ts, s6, slow_tiles, counts,
                                                  box::Union{NTuple{3,Float32},AbstractVector{Float32}},
                                                  ljp2, s6t, lj_u::NTuple{4,Float32}, ntypes::Int32,
                                                  coul::CP, disp::DPL, ljsw::LJClusterSwitch{Float32,VDWMOD},
                                                  rp2::Float32,
                                                  ::Val{LJK}, ::Val{LJEXCL}, ::Val{DISP},
                                                  ::Val{FIX64}, ::Val{COUL}=Val(true), ::Val{HAS_DC6}=Val(true)) where {CP,DPL,VDWMOD,LJK,LJEXCL,DISP,FIX64,COUL,HAS_DC6}
    @inbounds _list_invalid(counts) && return
    nslow = @inbounds counts[CL_NSLOW]
    tid = threadIdx().x - Int32(1)
    t = ((blockIdx().x - Int32(1)) * blockDim().x + tid) >> Int32(5)
    t >= nslow && return
    stride_t = (gridDim().x * blockDim().x) >> Int32(5)
    lane = tid & Int32(31)
    ti = lane & Int32(7); tj_loc = lane >> Int32(3)
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    iLx = 1.0f0 / Lx; iLy = 1.0f0 / Ly; iLz = 1.0f0 / Lz
    c6_u = (LJK == LJ_UNIFORM) ? 6.0f0 * lj_u[1] : 0.0f0
    c12_u = (LJK == LJ_UNIFORM) ? 12.0f0 * lj_u[2] : 0.0f0
    c6m_u = (LJK == LJ_UNIFORM) ? lj_u[1] : 0.0f0
    rc2 = COUL ? coul.rc2 : lj_u[3]
    r_chk = 0.0f0

    b_self = (ti + Int32(1) + tj_loc) & Int32(7)
    src_minus = (((ti - Int32(1) - tj_loc) & Int32(7)) + (tj_loc << Int32(3)) + Int32(1)) % UInt32
    self_active = (tj_loc < Int32(3)) | (ti < Int32(4))
    p_lo = min(ti, b_self); p_hi = max(ti, b_self)
    mbit_self = p_lo * Int32(8) + p_hi

    ts = CUDA.Const(ts); s6 = CUDA.Const(s6); s6t = CUDA.Const(s6t)
    @inbounds begin
        while t < nslow
            w0, m64 = _ldg_v2u64(slow_tiles, t + Int32(1))
            ci = Int32(w0 & UInt64(0x0fffffff))
            sh_id = Int32(w0 >> Int32(56))
            ai = ci * Int32(8) + ti + Int32(1)
            if sh_id == Int32(28)
                bi = ci * Int32(8) + b_self + Int32(1)
                ipq = _ldg_v4f32(posq, ai)
                jpq = _ldg_v4f32(posq, bi)
                dx = ipq[1] - jpq[1]; dy = ipq[2] - jpq[2]; dz = ipq[3] - jpq[3]
                r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                excluded = ((m64 >> mbit_self) & UInt64(1)) != UInt64(0)
                ok = self_active & (r2 < Inf32) & ((r2 > 0.0f0) | excluded)
                fxp = 0.0f0; fyp = 0.0f0; fzp = 0.0f0
                if ok & ((r2 < rc2) | excluded)
                    tyi = ts[ai]; tyj = ts[bi]
                    ti_off = tyi != Int32(0) ? (LJK == LJ_UNIFORM ? Int32(0) : (tyi - Int32(1)) * ntypes) : Int32(-1)
                    s6i = (DISP && HAS_DC6 && LJK == LJ_TABLE_SHARED && ti_off >= Int32(0)) ? s6[ai] : 0.0f0
                    f = _f32_eval_fast_slow(r2, COUL ? coul.C * ipq[4] : 0.0f0, jpq[4], excluded, ti_off, tyj, s6i,
                                            c6_u, c12_u, c6m_u, ljp2, s6t, coul, disp, ljsw, rc2,
                                            Val(LJK), Val(LJEXCL), Val(DISP), Val(COUL), Val(HAS_DC6))
                    fxp = f * dx; fyp = f * dy; fzp = f * dz
                end
                fx_net = fxp - shfl_sync(0xffffffff, fxp, src_minus)
                fy_net = fyp - shfl_sync(0xffffffff, fyp, src_minus)
                fz_net = fzp - shfl_sync(0xffffffff, fzp, src_minus)
                fxi = _reduce_i(fx_net); fyi = _reduce_i(fy_net); fzi = _reduce_i(fz_net)
                if tj_loc == Int32(0)
                    fxi != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, ai, fxi, fc_scale, r_chk))
                    fyi != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, ai + fc_stride, fyi, fc_scale, r_chk))
                    fzi != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, ai + Int32(2) * fc_stride, fzi, fc_scale, r_chk))
                end
            else
                j4 = Int32((w0 >> Int32(28)) & UInt64(0x0fffffff))
                cj = j4 >> Int32(1); wj = j4 & Int32(1)
                tj_s = (wj << Int32(2)) + tj_loc
                js = cj * Int32(8) + tj_s + Int32(1)

                ipq = _ldg_v4f32(posq, ai)
                jpq = _ldg_v4f32(posq, js)
                dx = ipq[1] - jpq[1]; dy = ipq[2] - jpq[2]; dz = ipq[3] - jpq[3]
                if sh_id != Int32(13)
                    if sh_id < Int32(27)
                        sh = _shift_vec(sh_id, Lx, Ly, Lz)
                        dx -= sh[1]; dy -= sh[2]; dz -= sh[3]
                    else
                        dx = muladd(-Lx, round(dx * iLx), dx)
                        dy = muladd(-Ly, round(dy * iLy), dy)
                        dz = muladd(-Lz, round(dz * iLz), dz)
                    end
                end
                r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                excluded = ((m64 >> (ti * Int32(8) + tj_s)) & UInt64(1)) != UInt64(0)
                ok = ((cj != ci) | (tj_s > ti)) & (r2 < Inf32) & ((r2 > 0.0f0) | excluded)
                fxp = 0.0f0; fyp = 0.0f0; fzp = 0.0f0
                if ok & ((r2 < rc2) | excluded)
                    tyi = ts[ai]; tyj = ts[js]
                    ti_off = tyi != Int32(0) ? (LJK == LJ_UNIFORM ? Int32(0) : (tyi - Int32(1)) * ntypes) : Int32(-1)
                    s6i = (DISP && HAS_DC6 && LJK == LJ_TABLE_SHARED && ti_off >= Int32(0)) ? s6[ai] : 0.0f0
                    f = _f32_eval_fast_slow(r2, COUL ? coul.C * ipq[4] : 0.0f0, jpq[4], excluded, ti_off, tyj, s6i,
                                            c6_u, c12_u, c6m_u, ljp2, s6t, coul, disp, ljsw, rc2,
                                            Val(LJK), Val(LJEXCL), Val(DISP), Val(COUL), Val(HAS_DC6))
                    fxp = f * dx; fyp = f * dy; fzp = f * dz
                end
                rj = _reduce3(-fxp, -fyp, -fzp, ti)
                if (ti < Int32(3)) & (rj != 0.0f0)
                    r_chk = _red_force_rchk!(fc_data, js + ti * fc_stride, rj, fc_scale, r_chk)
                end
                fxi = _reduce_i(fxp); fyi = _reduce_i(fyp); fzi = _reduce_i(fzp)
                if tj_loc == Int32(0)
                    fxi != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, ai, fxi, fc_scale, r_chk))
                    fyi != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, ai + fc_stride, fyi, fc_scale, r_chk))
                    fzi != 0.0f0 && (r_chk = _red_force_rchk!(fc_data, ai + Int32(2) * fc_stride, fzi, fc_scale, r_chk))
                end
            end
            t += stride_t
        end
        FIX64 && _latch_fixed64_rchk!(counts, r_chk, fc_scale)
    end
    return
end

# ---------- Split launcher ----------

function _launch_f32shift_split_k!(fc_data, fc_scale::Float32, fc_stride::Int32,
                                   posq, ts, s6, sciw, cjw, m8w_fast, slow_tiles, counts, geom,
                                   ljp2, s6t, lj_u, n_arg, coul, disp, ljsw, rp2::Float32,
                                   ns::Int, ks::Int, mr::Int, bl_slow::Int,
                                   vlj::Val{LJK}, vljx::Val{LJEXCL}, vd::Val{DISP},
                                   vf64::Val{FIX64}, vc::Val{COUL}=Val(true), vh::Val{HAS_DC6}=Val(true)) where {LJK,LJEXCL,DISP,FIX64,COUL,HAS_DC6}
    if mr == 64
        @cuda threads=SUPER blocks=(ks, ns) maxregs=64 _cluster_pair_kernel_f32shift_fast_clean!(
            fc_data, fc_scale, fc_stride, posq, ts, s6, sciw, cjw, m8w_fast, counts, geom,
            ljp2, s6t, lj_u, n_arg, coul, disp, ljsw, vlj, vd, vf64, vc, vh)
    elseif mr == 72
        @cuda threads=SUPER blocks=(ks, ns) maxregs=72 _cluster_pair_kernel_f32shift_fast_clean!(
            fc_data, fc_scale, fc_stride, posq, ts, s6, sciw, cjw, m8w_fast, counts, geom,
            ljp2, s6t, lj_u, n_arg, coul, disp, ljsw, vlj, vd, vf64, vc, vh)
    elseif mr > 0
        @cuda threads=SUPER blocks=(ks, ns) maxregs=mr _cluster_pair_kernel_f32shift_fast_clean!(
            fc_data, fc_scale, fc_stride, posq, ts, s6, sciw, cjw, m8w_fast, counts, geom,
            ljp2, s6t, lj_u, n_arg, coul, disp, ljsw, vlj, vd, vf64, vc, vh)
    else
        @cuda threads=SUPER blocks=(ks, ns) _cluster_pair_kernel_f32shift_fast_clean!(
            fc_data, fc_scale, fc_stride, posq, ts, s6, sciw, cjw, m8w_fast, counts, geom,
            ljp2, s6t, lj_u, n_arg, coul, disp, ljsw, vlj, vd, vf64, vc, vh)
    end
    @cuda threads=128 blocks=bl_slow _cluster_pair_kernel_f32shift_slow_flat!(
        fc_data, fc_scale, fc_stride, posq, ts, s6, slow_tiles, counts, geom,
        ljp2, s6t, lj_u, n_arg, coul, disp, ljsw, rp2, vlj, vljx, vd, vf64, vc, vh)
    return nothing
end
