# =========================
#   1-Pass Fused Prune+Compact+Split (C_8 & C_4), Fused BBox+Mark & Double-Buffered MC Alt Lists
# =========================
# Eliminates `_scan_sciw!` + `_compact_from_cjf_split!` + `m8o` global traffic by staging
# surviving entries per super-cluster in SMEM (`<= 512` entries, with automatic `m8o` spill
# fallback for `ne > 512`), emitting `slow_tiles` inline via warp-aggregated atomics, and
# writing ranged working slices `(scw_off[S], scw_len[S])` + `counts[CL_NW]` in 1 launch.

# ---------- Tile-level fast/slow split helpers (C_8 & C_4, live or alt slow counter) ----------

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
    sm0 = s_diag & m0; sm1 = s_diag & m1
    self_c8 = !offdiag && (sh_id == Int32(13)) && ((sm0 | sm1) != UInt32(0))
    if hasx
        chk = (m0 | m1) & ~s_diag
        @inbounds while chk != UInt32(0)
            c0 = unsafe_trunc(Int32, trailing_zeros(chk)); chk &= chk - UInt32(1)
            m64 = masks_c[xb + c0 + Int32(1)]; bit = UInt32(1) << c0
            ((m64 & UInt64(0x0f0f0f0f0f0f0f0f)) != UInt64(0)) && ((m0 & bit) != UInt32(0)) && (sm0 |= bit)
            ((m64 & UInt64(0xf0f0f0f0f0f0f0f0)) != UInt64(0)) && ((m1 & bit) != UInt32(0)) && (sm1 |= bit)
        end
    end
    m16_fast = unsafe_trunc(UInt16, (m0 & ~sm0) | ((m1 & ~sm1) << Int32(8)))
    if self_c8
        sm0 &= ~s_diag; sm1 &= ~s_diag
    end
    return m16_fast, sm0, sm1, self_c8, cj, sh_id, hasx
end

@inline function _emit_slow_tiles_warp!(slow_tiles, slow_cap::Int32, counts, masks_c,
                                        S0::Int32, lane::Int32,
                                        sm0::UInt32, sm1::UInt32, self_c8::Bool,
                                        cj::Int32, sh_id::Int32, hasx::Bool, xb::Int32,
                                        ::Val{NSLOW_IDX}=Val(CL_NSLOW)) where {NSLOW_IDX}
    nt = Int32(count_ones(sm0) + count_ones(sm1)) + Int32(self_c8)
    vote_any_sync(0xffffffff, nt != Int32(0)) || return nothing
    incl = _warp_scan_inc32(nt, lane)
    tot = shfl_sync(0xffffffff, incl, UInt32(32))
    base_t = Int32(0)
    @inbounds if lane == Int32(31)
        base_t = _fetch_add!(pointer(counts, NSLOW_IDX), tot)
        if base_t + tot > slow_cap && !_list_invalid(counts)
            counts[CL_ERR] = CL_ERR_SLOW_CAPACITY
            counts[CL_REQ] = base_t + tot
        end
    end
    base_t = shfl_sync(0xffffffff, base_t, UInt32(32))
    if nt != Int32(0)
        p = base_t + (incl - nt); ci_base = S0 << Int32(3)
        if self_c8
            c0 = cj & Int32(7); p += Int32(1)
            @inbounds if p <= slow_cap
                m64 = hasx ? masks_c[xb + c0 + Int32(1)] : UInt64(0)
                _stg_v2u64!(slow_tiles, p, UInt64((ci_base + c0) % UInt32) | (UInt64(28) << Int32(56)), m64)
            end
        end
        sh_hi = UInt64(sh_id % UInt32) << Int32(56)
        j4_0 = UInt64((cj << Int32(1)) % UInt32) << Int32(28)
        @inbounds while sm0 != UInt32(0)
            c0 = unsafe_trunc(Int32, trailing_zeros(sm0)); sm0 &= sm0 - UInt32(1); p += Int32(1)
            if p <= slow_cap
                m64 = hasx ? masks_c[xb + c0 + Int32(1)] : UInt64(0)
                _stg_v2u64!(slow_tiles, p, UInt64((ci_base + c0) % UInt32) | j4_0 | sh_hi, m64)
            end
        end
        j4_1 = UInt64(((cj << Int32(1)) | Int32(1)) % UInt32) << Int32(28)
        @inbounds while sm1 != UInt32(0)
            c0 = unsafe_trunc(Int32, trailing_zeros(sm1)); sm1 &= sm1 - UInt32(1); p += Int32(1)
            if p <= slow_cap
                m64 = hasx ? masks_c[xb + c0 + Int32(1)] : UInt64(0)
                _stg_v2u64!(slow_tiles, p, UInt64((ci_base + c0) % UInt32) | j4_1 | sh_hi, m64)
            end
        end
    end
    return nothing
end

@inline function _emit_slow_tiles_c4_warp_idx!(slow_tiles, slow_cap::Int32, counts, masks16_c,
                                               err_state, err_sec::Int64, S0::Int32, lane::Int32,
                                               sm::UInt32, cj::Int32, sh_id::Int32, hasx::Bool, xb::Int32,
                                               ::Val{HAS_ERR}, ::Val{NSLOW_IDX}) where {HAS_ERR,NSLOW_IDX}
    nt = Int32(count_ones(sm))
    vote_any_sync(0xffffffff, nt != Int32(0)) || return nothing
    incl = _warp_scan_inc32(nt, lane)
    tot = shfl_sync(0xffffffff, incl, UInt32(32)); base_t = Int32(0)
    @inbounds if lane == Int32(31)
        base_t = _fetch_add!(pointer(counts, NSLOW_IDX), tot)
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
                _stg_v2u64!(slow_tiles, p, UInt64((ci_base + c0) % UInt32) | hi,
                            hasx ? UInt64(masks16_c[xb + c0 + Int32(1)]) : UInt64(0))
            end
        end
    end
    return nothing
end

# ---------- Legacy compact-split & rebuild-split helpers (preserved for fallback/tests) ----------

@inline function _compact_from_cjf_split_body!(cjw, m8w, m8w_fast, xidw, slow_tiles, slow_cap::Int32,
                                               sciw, counts, cjf, m8, xido, masks, scio, sc_len,
                                               err_state, err_sec::Int64, ::Val{RANGED}, ::Val{HAS_ERR}) where {RANGED,HAS_ERR}
    lane = (threadIdx().x - Int32(1)) & Int32(31)
    S = (blockIdx().x - Int32(1)) * (blockDim().x >> Int32(5)) + ((threadIdx().x - Int32(1)) >> Int32(5)) + Int32(1)
    @inbounds begin
        HAS_ERR && S == Int32(1) && lane == Int32(0) && counts[CL_ERR] != Int32(0) && _latch_err_state!(err_state, counts, err_sec)
        (S > counts[CL_NS] || _list_invalid(counts)) && return
    end
    S0 = S - Int32(1)
    cjf_c = CUDA.Const(cjf); xido_c = CUDA.Const(xido); masks_c = CUDA.Const(masks)
    scio_c = CUDA.Const(scio); sc_len_c = CUDA.Const(sc_len); sciw_c = CUDA.Const(sciw)
    @inbounds begin
        e0 = scio_c[S]; e1 = RANGED ? (e0 + sc_len_c[S]) : scio_c[S + Int32(1)]
        out = sciw_c[S]; n_target = sciw_c[S + Int32(1)] - out
        n_target == Int32(0) && return
        if n_target == (e1 - e0)
            base = e0; pbase = out
            while base < e1
                e = base + lane + Int32(1)
                sm0 = UInt32(0); sm1 = UInt32(0); self_c8 = false; cj = Int32(0); sh_id = Int32(0); hasx = false; xb = Int32(0)
                if e <= e1
                    p = pbase + lane + Int32(1); m16 = _ldg_u16_aligned(m8, e); ent = cjf_c[e]
                    cjw[p] = ent; _store_u16_aligned!(m8w, p, m16)
                    if (ent & UInt32(1)) != UInt32(0); xe = xido_c[e]; xidw[p] = xe; xb = (xe - Int32(1)) * Int32(8); end
                    m16_f, sm0, sm1, self_c8, cj, sh_id, hasx = _split_entry_slow_masks(ent, m16, S0, xb, masks_c)
                    _store_u16_aligned!(m8w_fast, p, m16_f)
                end
                _emit_slow_tiles_warp!(slow_tiles, slow_cap, counts, masks_c, S0, lane, sm0, sm1, self_c8, cj, sh_id, hasx, xb)
                base += Int32(32); pbase += Int32(32)
            end
            HAS_ERR && lane == Int32(31) && counts[CL_ERR] == CL_ERR_SLOW_CAPACITY && _latch_err_state!(err_state, counts, err_sec)
            return
        end
        n = Int32(0); lmask = (UInt32(1) << lane) - UInt32(1); base = e0
        while base < e1
            ea = base + lane + Int32(1); eb = ea + Int32(32)
            m16_a = ea <= e1 ? _ldg_u16_aligned(m8, ea) : UInt16(0); ent_a = ea <= e1 ? cjf_c[ea] : UInt32(0)
            m16_b = eb <= e1 ? _ldg_u16_aligned(m8, eb) : UInt16(0); ent_b = eb <= e1 ? cjf_c[eb] : UInt32(0)
            live_a = m16_a != UInt16(0); bal_a = vote_ballot_sync(0xffffffff, live_a)
            if bal_a != UInt32(0)
                sm0 = UInt32(0); sm1 = UInt32(0); self_c8 = false; cj = Int32(0); sh_id = Int32(0); hasx = false; xb = Int32(0)
                if live_a
                    pos = out + n + (bal_a == UInt32(0xffffffff) ? lane : Int32(count_ones(bal_a & lmask))) + Int32(1)
                    cjw[pos] = ent_a; _store_u16_aligned!(m8w, pos, m16_a)
                    if (ent_a & UInt32(1)) != UInt32(0); xe = xido_c[ea]; xidw[pos] = xe; xb = (xe - Int32(1)) * Int32(8); end
                    m16_f, sm0, sm1, self_c8, cj, sh_id, hasx = _split_entry_slow_masks(ent_a, m16_a, S0, xb, masks_c)
                    _store_u16_aligned!(m8w_fast, pos, m16_f)
                end
                _emit_slow_tiles_warp!(slow_tiles, slow_cap, counts, masks_c, S0, lane, sm0, sm1, self_c8, cj, sh_id, hasx, xb)
                n += Int32(count_ones(bal_a)); n >= n_target && break
            end
            live_b = m16_b != UInt16(0); bal_b = vote_ballot_sync(0xffffffff, live_b)
            if bal_b != UInt32(0)
                sm0 = UInt32(0); sm1 = UInt32(0); self_c8 = false; cj = Int32(0); sh_id = Int32(0); hasx = false; xb = Int32(0)
                if live_b
                    pos = out + n + (bal_b == UInt32(0xffffffff) ? lane : Int32(count_ones(bal_b & lmask))) + Int32(1)
                    cjw[pos] = ent_b; _store_u16_aligned!(m8w, pos, m16_b)
                    if (ent_b & UInt32(1)) != UInt32(0); xe = xido_c[eb]; xidw[pos] = xe; xb = (xe - Int32(1)) * Int32(8); end
                    m16_f, sm0, sm1, self_c8, cj, sh_id, hasx = _split_entry_slow_masks(ent_b, m16_b, S0, xb, masks_c)
                    _store_u16_aligned!(m8w_fast, pos, m16_f)
                end
                _emit_slow_tiles_warp!(slow_tiles, slow_cap, counts, masks_c, S0, lane, sm0, sm1, self_c8, cj, sh_id, hasx, xb)
                n += Int32(count_ones(bal_b)); n >= n_target && break
            end
            base += Int32(64)
        end
        HAS_ERR && lane == Int32(31) && counts[CL_ERR] == CL_ERR_SLOW_CAPACITY && _latch_err_state!(err_state, counts, err_sec)
    end
    return
end

function _compact_from_cjf_split_kernel!(cjw, m8w, m8w_fast, xidw, slow_tiles, slow_cap::Int32,
                                         sciw, counts, cjf, m8, xido, masks, scio)
    _compact_from_cjf_split_body!(cjw, m8w, m8w_fast, xidw, slow_tiles, slow_cap, sciw, counts,
                                  cjf, m8, xido, masks, scio, scio, counts, Int64(0), Val(false), Val(false))
    return
end

function _compact_from_cjf_split_kernel!(cjw, m8w, m8w_fast, xidw, slow_tiles, slow_cap::Int32,
                                         sciw, counts, cjf, m8, xido, masks, sc_off, sc_len,
                                         err_state, err_sec::Int64, vr::Val{RANGED}, ve::Val{HAS_ERR}) where {RANGED,HAS_ERR}
    _compact_from_cjf_split_body!(cjw, m8w, m8w_fast, xidw, slow_tiles, slow_cap, sciw, counts,
                                  cjf, m8, xido, masks, sc_off, sc_len, err_state, err_sec, vr, ve)
    return
end

function _zero_nslow_kernel!(counts)
    @inbounds begin
        _list_invalid_or_promote!(counts) && return
        counts[CL_NSLOW] = Int32(0)
    end
    return
end

function _rebuild_split_from_wlist_kernel!(m8w_fast, slow_tiles, slow_cap::Int32,
                                           sciw, cjw, m8w, xidw, masks, counts)
    lane = (threadIdx().x - Int32(1)) & Int32(31)
    S = (blockIdx().x - Int32(1)) * (blockDim().x >> Int32(5)) + ((threadIdx().x - Int32(1)) >> Int32(5)) + Int32(1)
    @inbounds (S > counts[CL_NS] || _list_invalid(counts)) && return
    S0 = S - Int32(1)
    sciw_c = _const_sci(sciw); cjw_c = CUDA.Const(cjw); xidw_c = CUDA.Const(xidw); masks_c = CUDA.Const(masks)
    @inbounds begin
        e0, e1 = _sci_range(sciw_c, S); base = e0
        while base < e1
            p = base + lane + Int32(1)
            sm0 = UInt32(0); sm1 = UInt32(0); self_c8 = false
            cj = Int32(0); sh_id = Int32(0); hasx = false; xb = Int32(0)
            if p <= e1
                m16 = _ldg_u16_aligned(m8w, p); ent = cjw_c[p]
                (ent & UInt32(1)) != UInt32(0) && (xb = (xidw_c[p] - Int32(1)) * Int32(8))
                m16_f, sm0, sm1, self_c8, cj, sh_id, hasx = _split_entry_slow_masks(ent, m16, S0, xb, masks_c)
                _store_u16_aligned!(m8w_fast, p, m16_f)
            end
            _emit_slow_tiles_warp!(slow_tiles, slow_cap, counts, masks_c, S0, lane, sm0, sm1, self_c8, cj, sh_id, hasx, xb)
            base += Int32(32)
        end
    end
    return
end

function _rebuild_split_c4_from_wlist_kernel!(m8w_fast, slow_tiles, slow_cap::Int32,
                                              sciw, cjw, m8w, xidw, masks16, counts)
    lane = (threadIdx().x - Int32(1)) & Int32(31)
    S = (blockIdx().x - Int32(1)) * (blockDim().x >> Int32(5)) + ((threadIdx().x - Int32(1)) >> Int32(5)) + Int32(1)
    @inbounds (S > counts[CL_NS] || _list_invalid(counts)) && return
    S0 = S - Int32(1)
    sciw_c = _const_sci(sciw); cjw_c = CUDA.Const(cjw); xidw_c = CUDA.Const(xidw); masks16_c = CUDA.Const(masks16)
    @inbounds begin
        e0, e1 = _sci_range(sciw_c, S); base = e0
        while base < e1
            p = base + lane + Int32(1)
            sm = UInt32(0); cj_s = Int32(0); sh_s = Int32(0); hasx_s = false; xb_s = Int32(0)
            if p <= e1
                ent = cjw_c[p]; m8_p = UInt32(m8w[p]); hasx = (ent & UInt32(1)) != UInt32(0)
                xb_s = hasx ? (xidw_c[p] - Int32(1)) * Int32(8) : Int32(0)
                mf, sm, cj_s, sh_s, hasx_s = _split_c4_slow_mask(ent, m8_p, S0, xb_s, masks16_c)
                m8w_fast[p] = unsafe_trunc(UInt8, mf)
            end
            _emit_slow_tiles_c4_warp_idx!(slow_tiles, slow_cap, counts, masks16_c,
                                          counts, Int64(0), S0, lane, sm, cj_s, sh_s, hasx_s, xb_s, Val(false), Val(CL_NSLOW))
            base += Int32(32)
        end
    end
    return
end

function rebuild_split_from_wlist!(L::ClusterPairList{T}; launch::Bool=true) where {T}
    (T === Float32 && L.slow_cap > 0 && L.NSmax > 0) || return nothing
    kz = @cuda launch=false _zero_nslow_kernel!(L.counts)
    sci_arg = _wlist_sci(L)
    if L.c_size == Int32(4)
        kr = @cuda launch=false _rebuild_split_c4_from_wlist_kernel!(
            L.m8w_fast, L.slow_tiles, Int32(L.slow_cap), sci_arg, L.cjw, L.m8w, L.xidw, L.masks16, L.counts)
        if launch
            kz(L.counts; threads=1, blocks=1)
            kr(L.m8w_fast, L.slow_tiles, Int32(L.slow_cap), sci_arg, L.cjw, L.m8w, L.xidw, L.masks16, L.counts;
               threads=128, blocks=cld(L.NSmax, 4))
        end
        return nothing
    end
    kr = @cuda launch=false _rebuild_split_from_wlist_kernel!(
        L.m8w_fast, L.slow_tiles, Int32(L.slow_cap), sci_arg, L.cjw, L.m8w, L.xidw, L.masks, L.counts)
    if launch
        kz(L.counts; threads=1, blocks=1)
        kr(L.m8w_fast, L.slow_tiles, Int32(L.slow_cap), sci_arg, L.cjw, L.m8w, L.xidw, L.masks, L.counts;
           threads=128, blocks=cld(L.NSmax, 4))
    end
    return nothing
end

# ---------- Double-Buffered MC Alt Buffers & Single-Launch Full Commit/Save/Restore ----------

function ensure_mc_alt_buffers!(L::ClusterPairList{T}) where {T}
    ns = max(L.NSmax, 1); ne = max(L.necap, 1); sc = T === Float32 ? max(L.slow_cap, 1) : 1
    length(L.scw_off_alt) < ns && (L.scw_off_alt = CUDA.zeros(Int32, ns))
    length(L.scw_len_alt) < ns && (L.scw_len_alt = CUDA.zeros(Int32, ns))
    length(L.sciw_alt) < ns + 1 && (L.sciw_alt = CUDA.zeros(Int32, ns + 1))
    length(L.cjw_alt) < ne && (L.cjw_alt = CUDA.zeros(UInt32, ne))
    length(L.m8w_alt) < 2ne && (L.m8w_alt = CUDA.zeros(UInt8, 2ne))
    length(L.xidw_alt) < ne && (L.xidw_alt = CUDA.zeros(Int32, ne))
    if T === Float32
        length(L.m8w_fast_alt) < 2ne && (L.m8w_fast_alt = CUDA.zeros(UInt8, 2ne))
        length(L.slow_tiles_alt) < sc && (L.slow_tiles_alt = _alloc_zero_cuvec(NTuple{2,UInt64}, sc))
    else
        length(L.m8w_fast_alt) < 1 && (L.m8w_fast_alt = CUDA.zeros(UInt8, 1))
        length(L.slow_tiles_alt) < 1 && (L.slow_tiles_alt = _alloc_zero_cuvec(NTuple{2,UInt64}, 1))
    end
    return (L.scw_off_alt, L.scw_len_alt, L.cjw_alt, L.m8w_alt, L.xidw_alt)
end

function _copy_wlist_full_kernel!(d_off, d_len, d_sciw, d_cj, d_m8, d_m8f, d_xid, d_slow,
                                  s_off, s_len, s_sciw, s_cj, s_m8, s_m8f, s_xid, s_slow,
                                  counts, flag, flag_idx::Int32,
                                  ::Val{RANGED}, ::Val{HAS_SPLIT}, ::Val{C4},
                                  ::Val{DST_NW}, ::Val{SRC_NW}, ::Val{DST_NSLOW}, ::Val{SRC_NSLOW}) where {RANGED,HAS_SPLIT,C4,DST_NW,SRC_NW,DST_NSLOW,SRC_NSLOW}
    _cond_skip(flag, flag_idx) && return
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    @inbounds begin
        ns = counts[CL_NS]
        nw = RANGED ? counts[SRC_NW] : s_sciw[ns + Int32(1)]
        nw = min(nw, unsafe_trunc(Int32, length(d_cj)))
        nslow = HAS_SPLIT ? min(counts[SRC_NSLOW], unsafe_trunc(Int32, length(d_slow))) : Int32(0)
        if tid == Int32(1)
            counts[DST_NW] = nw
            HAS_SPLIT && (counts[DST_NSLOW] = nslow)
        end
        if RANGED
            k = tid
            while k <= ns
                d_off[k] = s_off[k]; d_len[k] = s_len[k]; k += stride
            end
        else
            ns1 = ns + Int32(1); k = tid
            while k <= ns1
                d_sciw[k] = s_sciw[k]; k += stride
            end
        end
        k = tid
        while k <= nw
            ent = s_cj[k]; d_cj[k] = ent
            if C4
                d_m8[k] = s_m8[k]
                HAS_SPLIT && (d_m8f[k] = s_m8f[k])
            else
                _store_u16_aligned!(d_m8, k, _ldg_u16_aligned(s_m8, k))
                HAS_SPLIT && _store_u16_aligned!(d_m8f, k, _ldg_u16_aligned(s_m8f, k))
            end
            (ent & UInt32(1)) != UInt32(0) && (d_xid[k] = s_xid[k])
            k += stride
        end
        if HAS_SPLIT
            k = tid
            while k <= nslow
                lo, hi = _ldg_v2u64(s_slow, k); _stg_v2u64!(d_slow, k, lo, hi)
                k += stride
            end
        end
    end
    return
end

function _launch_copy_wlist_full!(L::ClusterPairList{T}, alt_to_live::Bool;
                                  flag=nothing, flag_idx::Int32=Int32(0), launch::Bool=true) where {T}
    ensure_mc_alt_buffers!(L)
    has_split = (T === Float32 && L.slow_cap > 0)
    is_c4 = L.c_size == Int32(4)
    nmax = max(L.NSmax + 1, L.necap, has_split ? L.slow_cap : 1)
    bl = min(cld(nmax, 256), 12 * Int(_device_caps()[1]))
    args = alt_to_live ?
        (L.scw_off, L.scw_len, L.sciw, L.cjw, L.m8w, L.m8w_fast, L.xidw, L.slow_tiles,
         L.scw_off_alt, L.scw_len_alt, L.sciw_alt, L.cjw_alt, L.m8w_alt, L.m8w_fast_alt, L.xidw_alt, L.slow_tiles_alt,
         L.counts, flag, flag_idx, Val(L.ranged_work), Val(has_split), Val(is_c4),
         Val(CL_NW), Val(CL_NW_ALT), Val(CL_NSLOW), Val(CL_NSLOW_ALT)) :
        (L.scw_off_alt, L.scw_len_alt, L.sciw_alt, L.cjw_alt, L.m8w_alt, L.m8w_fast_alt, L.xidw_alt, L.slow_tiles_alt,
         L.scw_off, L.scw_len, L.sciw, L.cjw, L.m8w, L.m8w_fast, L.xidw, L.slow_tiles,
         L.counts, flag, flag_idx, Val(L.ranged_work), Val(has_split), Val(is_c4),
         Val(CL_NW_ALT), Val(CL_NW), Val(CL_NSLOW_ALT), Val(CL_NSLOW))
    k = @cuda launch=false _copy_wlist_full_kernel!(args...)
    launch && k(args...; threads=256, blocks=bl)
    return nothing
end

enqueue_commit_alt_wlist!(L::ClusterPairList; flag=nothing, flag_idx::Int32=Int32(3), launch::Bool=true) =
    _launch_copy_wlist_full!(L, true; flag, flag_idx, launch)
enqueue_save_live_wlist_to_alt!(L::ClusterPairList; launch::Bool=true) =
    _launch_copy_wlist_full!(L, false; flag=nothing, flag_idx=Int32(0), launch)
enqueue_restore_alt_wlist_to_live!(L::ClusterPairList; flag=nothing, flag_idx::Int32=Int32(0), launch::Bool=true) =
    _launch_copy_wlist_full!(L, true; flag, flag_idx, launch)
