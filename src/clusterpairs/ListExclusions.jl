# =========================
#   Edge-Parallel Warp-Aggregated Exclusion Mapping & Full Working-Format Builder
# =========================

# Returns `i ∈ lo..hi` such that `exo_c[i] <= p < exo_c[i + 1]` (handles zero-degree gaps cleanly).
@inline function _find_csr_row(exo_c, p::Int32, lo::Int32, hi::Int32)
    l = lo; h = hi
    @inbounds while l < h
        mid = (l + h + Int32(1)) >> Int32(1)
        if exo_c[mid] <= p
            l = mid
        else
            h = mid - Int32(1)
        end
    end
    return l
end

@inline function _lookup_outer_entry(cjo, lo::Int32, hi::Int32, cj::Int32, k::Int32,
                                     same_S::Bool, sorted::Bool)
    ucj = cj % UInt32
    @inbounds begin
        if sorted
            # Full binary search across lo..hi (with checkerboard half-shell ownership,
            # S2 < S entries precede S in cjo so same_S entries need not sit at lo..lo+7).
            l = lo; h = hi
            while l <= h
                mid = (l + h) >> Int32(1)
                ent = cjo[mid]
                v = ent >> Int32(9)
                if v < ucj
                    l = mid + Int32(1)
                elseif v > ucj
                    h = mid - Int32(1)
                else
                    return (((ent >> k) & UInt32(1)) != UInt32(0)) ? mid : Int32(-1)
                end
            end
            return Int32(-1)
        else
            for q in lo:hi
                ent = cjo[q]
                if (ent >> Int32(9)) == ucj && ((ent >> k) & UInt32(1)) != UInt32(0)
                    return q
                end
            end
            return Int32(-1)
        end
    end
end

# Pass 1 (1 thread per CSR edge -> 100% load-balanced across all SMs even on solute+water!):
# Claims unique `xid` per excluded outer entry via relaxed CAS + 1 warp-aggregated counter add,
# and caches `(i, e)` into `(ex_i, ex_e)` (`-1` = non-owning edge, `0` = out-of-list, `> 0` = outer entry)
# so Pass 2 avoids duplicate `_find_csr_row` and `_lookup_outer_entry` binary searches.
function _excl_pass1_edge_kernel!(xido, ex_i, ex_e, counts, exo, exj, slot_of, scio, cjo)
    M = Int32(length(exj))
    N = Int32(length(slot_of))
    @inbounds (counts[CL_ERR] != Int32(0) || M <= Int32(0)) && return

    tid = threadIdx().x - Int32(1)
    lane = tid & Int32(31)
    warp_p0 = (blockIdx().x - Int32(1)) * blockDim().x + (tid & ~Int32(31)) + Int32(1)
    warp_p0 > M && return
    warp_p1 = min(warp_p0 + Int32(31), M)
    p = warp_p0 + lane

    exo_c = CUDA.Const(exo); exj_c = CUDA.Const(exj)
    slot_c = CUDA.Const(slot_of); scio_c = CUDA.Const(scio); cjo_c = CUDA.Const(cjo)

    i_lo = lane == Int32(0) ? _find_csr_row(exo_c, warp_p0, Int32(1), N) : Int32(1)
    i_hi = lane == Int32(1) ? _find_csr_row(exo_c, warp_p1, Int32(1), N) : Int32(1)
    i_lo = shfl_sync(0xffffffff, i_lo, Int32(1))
    i_hi = shfl_sync(0xffffffff, i_hi, Int32(2))

    @inbounds sorted = counts[CL_UNSORTED] == Int32(0)
    e = Int32(-1)
    won = false
    @inbounds if p <= M
        i = (i_lo == i_hi) ? i_lo : _find_csr_row(exo_c, p, i_lo, i_hi)
        j = exj_c[p]
        si = slot_c[i]; sj = slot_c[j]
        if _owns_slot_pair(si, sj)
            ci = si >> Int32(3); cj = sj >> Int32(3)
            S = ci >> Int32(3); k = ci & Int32(7)
            lo = scio_c[S + Int32(1)] + Int32(1)
            hi = scio_c[S + Int32(2)]
            e = _lookup_outer_entry(cjo_c, lo, hi, cj, k, (cj >> Int32(3)) == S, sorted)
            ex_i[p] = i
            ex_e[p] = e > Int32(0) ? e : Int32(0)
            if e > Int32(0) && xido[e] == Int32(0)
                won = _atomic_cas_i32!(pointer(xido, e), Int32(0), Int32(-1)) == Int32(0)
            end
        else
            ex_e[p] = Int32(-1)
        end
    end
    wbal = vote_ballot_sync(0xffffffff, won)
    if wbal != UInt32(0)
        leader = Int32(trailing_zeros(wbal))
        base_id = Int32(0)
        if lane == leader
            base_id = _fetch_add!(pointer(counts, CL_NX), Int32(count_ones(wbal)))
        end
        base_id = shfl_sync(0xffffffff, base_id, leader + Int32(1))
        if won
            id = base_id + Int32(count_ones(wbal & ((UInt32(1) << lane) - UInt32(1)))) + Int32(1)
            @inbounds xido[e] = id
        end
    end
    return
end

# Coalesced zeroing of ONLY the `8 * nx` allocated mask words (typically 5-15% of `nexcap`).
function _zero_allocated_masks_kernel!(masks, counts)
    @inbounds counts[CL_ERR] != Int32(0) && return
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    @inbounds lim = counts[CL_NX] * Int32(CLUSTER)
    idx <= lim && (@inbounds masks[idx] = UInt64(0))
    return
end

# Pass 2 (1 thread per CSR edge, using cached `(ex_i, ex_e)` from Pass 1 — zero binary searches!):
# sets mask bits via relaxed 64-bit atomic OR and collects scaled/out-of-list pairs via
# warp-aggregated atomic allocation on `CL_NP` / `CL_NLJ`.
function _excl_pass2_edge_kernel!(masks, xido, counts, pi, pj, pc, lji, ljj, ljs, ljin,
                                  ex_i, ex_e, exj, exs, exlj, slot_of,
                                  ::Val{HASLJ}, ::Val{DISP}, ::Val{COUL}) where {HASLJ,DISP,COUL}
    M = Int32(length(exj))
    @inbounds (counts[CL_ERR] != Int32(0) || M <= Int32(0)) && return

    tid = threadIdx().x - Int32(1)
    lane = tid & Int32(31)
    warp_p0 = (blockIdx().x - Int32(1)) * blockDim().x + (tid & ~Int32(31)) + Int32(1)
    warp_p0 > M && return
    p = warp_p0 + lane

    ex_i_c = CUDA.Const(ex_i); ex_e_c = CUDA.Const(ex_e)
    exj_c = CUDA.Const(exj); exs_c = CUDA.Const(exs); exlj_c = CUDA.Const(exlj)
    slot_c = CUDA.Const(slot_of); xido_c = CUDA.Const(xido)

    T = eltype(pc)
    need_coul = false; need_lj = false
    i = Int32(0); j = Int32(0); c_val = zero(T); lj_val = zero(T); lj_in_flag = UInt8(0)

    @inbounds if p <= M
        e = ex_e_c[p]
        if e >= Int32(0)
            i = ex_i_c[p]
            j = exj_c[p]
            s = exs_c[p]
            if e > Int32(0)
                si = slot_c[i]; sj = slot_c[j]
                k = (si >> Int32(3)) & Int32(7)
                bit = UInt64(1) << ((si & Int32(7)) * Int32(8) + (sj & Int32(7)))
                _atomic_or_u64!(pointer(masks, (xido_c[e] - Int32(1)) * Int32(8) + k + Int32(1)), bit)
                if COUL && s != zero(T)
                    need_coul = true; c_val = s
                end
                if HASLJ
                    slj = exlj_c[p]
                    if slj != zero(T)
                        need_lj = true; lj_val = slj; lj_in_flag = UInt8(1)
                    end
                end
            else
                if COUL && s != one(T)
                    need_coul = true; c_val = s - one(T)
                end
                if HASLJ && DISP
                    slj = exlj_c[p]
                    if slj != one(T)
                        need_lj = true; lj_val = slj; lj_in_flag = UInt8(0)
                    end
                end
            end
        end
    end
    lmask = (UInt32(1) << lane) - UInt32(1)
    if COUL
        cbal = vote_ballot_sync(0xffffffff, need_coul)
        if cbal != UInt32(0)
            leader = Int32(trailing_zeros(cbal))
            base_n = Int32(0)
            if lane == leader
                base_n = _fetch_add!(pointer(counts, CL_NP), Int32(count_ones(cbal)))
            end
            base_n = shfl_sync(0xffffffff, base_n, leader + Int32(1))
            if need_coul
                idx = base_n + Int32(count_ones(cbal & lmask)) + Int32(1)
                @inbounds (pi[idx] = i; pj[idx] = j; pc[idx] = c_val)
            end
        end
    end
    if HASLJ
        lbal = vote_ballot_sync(0xffffffff, need_lj)
        if lbal != UInt32(0)
            leader = Int32(trailing_zeros(lbal))
            base_m = Int32(0)
            if lane == leader
                base_m = _fetch_add!(pointer(counts, CL_NLJ), Int32(count_ones(lbal)))
            end
            base_m = shfl_sync(0xffffffff, base_m, leader + Int32(1))
            if need_lj
                idx = base_m + Int32(count_ones(lbal & lmask)) + Int32(1)
                @inbounds (lji[idx] = i; ljj[idx] = j; ljs[idx] = lj_val; ljin[idx] = lj_in_flag)
            end
        end
    end
    return
end

# ---------- fast build_cjf (CUDA.Const + UInt16 m8f write) ----------

function _build_cjf_fast_kernel!(cjf, m8f, cjo, counts, xido, scio, bcx, bcy, bcz, bhx, bhy, bhz,
                                 sbcx, sbcy, sbcz, sbhx, sbhy, sbhz, bb_lo, bb_hi,
                                 box::Union{NTuple{3,T},AbstractVector{T}}, rlist::T, safe_pad::T,
                                 ::Val{HASEX}, ::Val{PACKED}) where {T,HASEX,PACKED}
    Lx, Ly, Lz = _box_lengths_T(T, box)
    tri = _is_triclinic_box(box)
    lane = (threadIdx().x - Int32(1)) & Int32(31)
    S = (blockIdx().x - Int32(1)) * (blockDim().x >> Int32(5)) + ((threadIdx().x - Int32(1)) >> Int32(5)) + Int32(1)
    counts_c = CUDA.Const(counts)
    @inbounds (S > counts_c[CL_NS] || counts_c[CL_ERR] != Int32(0)) && return
    xido_c = CUDA.Const(xido); scio_c = CUDA.Const(scio)
    bcx_c = CUDA.Const(bcx); bcy_c = CUDA.Const(bcy); bcz_c = CUDA.Const(bcz)
    bhx_c = CUDA.Const(bhx); bhy_c = CUDA.Const(bhy); bhz_c = CUDA.Const(bhz)
    sbcx_c = CUDA.Const(sbcx); sbcy_c = CUDA.Const(sbcy); sbcz_c = CUDA.Const(sbcz)
    sbhx_c = CUDA.Const(sbhx); sbhy_c = CUDA.Const(sbhy); sbhz_c = CUDA.Const(sbhz)
    @inbounds begin
        e0 = scio_c[S]; e1 = scio_c[S + Int32(1)]
        hx = T(0.5) * Lx; hy = T(0.5) * Ly; hz = T(0.5) * Lz
        if PACKED
            sv1 = _ldg_v4f32(bb_hi, (S - Int32(1)) * Int32(2) + Int32(1))
            sv2 = _ldg_v4f32(bb_hi, (S - Int32(1)) * Int32(2) + Int32(2))
            cSx = sv1[1]; cSy = sv1[2]; cSz = sv1[3]; hSx = sv1[4]; hSy = sv2[1]; hSz = sv2[2]
        else
            cSx = sbcx_c[S]; cSy = sbcy_c[S]; cSz = sbcz_c[S]
            hSx = sbhx_c[S]; hSy = sbhy_c[S]; hSz = sbhz_c[S]
        end
        box_len_ok = (Lx <= T(40) * rlist) & (Ly <= T(40) * rlist) & (Lz <= T(40) * rlist)
        box_ok = box_len_ok & (hSx < T(0.35) * Lx) & (hSy < T(0.35) * Ly) & (hSz < T(0.35) * Lz)
        ci0_S = (S - Int32(1)) * Int32(CLUSTER)
        e = e0 + lane + Int32(1)
        while e <= e1
            ent = cjo[e]
            cj = ent >> Int32(9)
            c = Int32(cj) + Int32(1)
            m = unsafe_trunc(UInt16, ent & UInt32(0xff))
            hasx_bit = HASEX ? (xido_c[e] != Int32(0) ? UInt32(1) : UInt32(0)) : UInt32(0)
            if HASEX && hasx_bit != UInt32(0)
                cjo[e] = ent | (UInt32(1) << Int32(8))
            end
            if PACKED
                v1 = _ldg_v4f32(bb_lo, (c - Int32(1)) * Int32(2) + Int32(1))
                v2 = _ldg_v4f32(bb_lo, (c - Int32(1)) * Int32(2) + Int32(2))
                bx = v1[1]; by = v1[2]; bz = v1[3]; hcx = v1[4]; hcy = v2[1]; hcz = v2[2]
            else
                bx = bcx_c[c]; by = bcy_c[c]; bz = bcz_c[c]
                hcx = bhx_c[c]; hcy = bhy_c[c]; hcz = bhz_c[c]
            end
            if tri
                sh = _compute_entry_shift_tri(cSx, cSy, cSz, hSx, hSy, hSz, bx, by, bz, hcx, hcy, hcz,
                                              Definitions.triclinic_box_from_geom(box, T), rlist, safe_pad)
            else
                j_ok = (hcx < T(0.35) * Lx) & (hcy < T(0.35) * Ly) & (hcz < T(0.35) * Lz)
                sx = _shift_of(cSx - bx, hx); sy = _shift_of(cSy - by, hy); sz = _shift_of(cSz - bz, hz)
                dcx = abs((cSx - bx) - T(sx) * Lx); dcy = abs((cSy - by) - T(sy) * Ly); dcz = abs((cSz - bz) - T(sz) * Lz)
                safe = box_ok & j_ok & (dcx + hSx + hcx + safe_pad < Lx) & (dcy + hSy + hcy + safe_pad < Ly) & (dcz + hSz + hcz + safe_pad < Lz)
                if !safe && box_len_ok && j_ok && (m != UInt16(0))
                    lx_m = T(Inf); ux_m = T(-Inf); ly_m = T(Inf); uy_m = T(-Inf); lz_m = T(Inf); uz_m = T(-Inf)
                    mu = UInt32(m)
                    while mu != UInt32(0)
                        k0 = unsafe_trunc(Int32, trailing_zeros(mu)); mu &= mu - UInt32(1)
                        ci = ci0_S + k0 + Int32(1)
                        if PACKED
                            u1 = _ldg_v4f32(bb_lo, (ci - Int32(1)) * Int32(2) + Int32(1))
                            u2 = _ldg_v4f32(bb_lo, (ci - Int32(1)) * Int32(2) + Int32(2))
                            ix = u1[1]; iy = u1[2]; iz = u1[3]; hix = u1[4]; hiy = u2[1]; hiz = u2[2]
                        else
                            ix = bcx_c[ci]; iy = bcy_c[ci]; iz = bcz_c[ci]
                            hix = bhx_c[ci]; hiy = bhy_c[ci]; hiz = bhz_c[ci]
                        end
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
                sh = safe ? UInt32((Int32(1) + sx) + Int32(3) * (Int32(1) + sy) + Int32(9) * (Int32(1) + sz)) : UInt32(27)
            end
            cjf[e] = (cj << Int32(6)) | (sh << Int32(1)) | hasx_bit
            _store_u16_aligned!(m8f, e, m | (m << Int32(8)))
            e += Int32(32)
        end
    end
    return
end

# ---------- Undirected Flat Exclusions (`M -> M/2`, zero `_find_csr_row`, 100% active threads) ----------

function _build_undirected_excl_kernel!(ex_u, ex_v, ex_s, ex_lj, cnt, exo, exj, exs, exlj,
                                        N::Int32, cap::Int32, ::Val{HASLJ}) where {HASLJ}
    M = unsafe_trunc(Int32, length(exj))
    tid = threadIdx().x - Int32(1); lane = tid & Int32(31)
    warp_p0 = (blockIdx().x - Int32(1)) * blockDim().x + (tid & ~Int32(31)) + Int32(1)
    warp_p0 > M && return
    p = warp_p0 + lane
    exo_c = CUDA.Const(exo); exj_c = CUDA.Const(exj); exs_c = CUDA.Const(exs); exlj_c = CUDA.Const(exlj)
    i_lo = shfl_sync(0xffffffff, lane == Int32(0) ? _find_csr_row(exo_c, warp_p0, Int32(1), N) : Int32(1), Int32(1))
    i_hi = shfl_sync(0xffffffff, lane == Int32(1) ? _find_csr_row(exo_c, min(warp_p0 + Int32(31), M), Int32(1), N) : Int32(1), Int32(2))
    keep = false; u = Int32(0); v = Int32(0)
    @inbounds if p <= M
        u = (i_lo == i_hi) ? i_lo : _find_csr_row(exo_c, p, i_lo, i_hi)
        v = exj_c[p]
        keep = u < v
    end
    bal = vote_ballot_sync(0xffffffff, keep)
    if bal != UInt32(0)
        leader = unsafe_trunc(Int32, trailing_zeros(bal)); base = Int32(0)
        lane == leader && (base = _fetch_add!(pointer(cnt, 1), unsafe_trunc(Int32, count_ones(bal))))
        base = shfl_sync(0xffffffff, base, leader + Int32(1))
        if keep
            idx = base + unsafe_trunc(Int32, count_ones(bal & ((UInt32(1) << lane) - UInt32(1)))) + Int32(1)
            @inbounds if idx <= cap
                ex_u[idx] = u; ex_v[idx] = v; ex_s[idx] = exs_c[p]
                HASLJ && (ex_lj[idx] = exlj_c[p])
            end
        end
    end
    return
end

function build_undirected_exclusions_cpu(exo::AbstractVector{Int32}, exj::AbstractVector{Int32},
                                         exs::AbstractVector{T}, exlj=nothing) where {T}
    N = length(exo) - 1; M = length(exj)
    ex_u = Int32[]; ex_v = Int32[]; ex_s = T[]; ex_lj = T[]
    sizehint!(ex_u, M ÷ 2); sizehint!(ex_v, M ÷ 2); sizehint!(ex_s, M ÷ 2)
    exlj !== nothing && sizehint!(ex_lj, M ÷ 2)
    @inbounds for i in 1:N
        for p in Int(exo[i]):(Int(exo[i + 1]) - 1)
            j = Int(exj[p])
            if i < j
                push!(ex_u, Int32(i)); push!(ex_v, Int32(j)); push!(ex_s, exs[p])
                exlj !== nothing && push!(ex_lj, exlj[p])
            end
        end
    end
    return ex_u, ex_v, ex_s, ex_lj
end

function _ensure_undirected_exclusions!(L::ClusterPairList{T}, exo, exj, exs, exlj) where {T}
    (exo !== nothing && exj !== nothing && exs !== nothing && length(exj) > 0) || return false
    M = length(exj)
    haslj = exlj !== nothing
    if length(L.ex_u) * 2 == M && L.ex_flat_haslj == haslj
        return true
    end
    (iseven(M) && !ES._stream_is_capturing()) || return false
    cap = M ÷ 2
    ex_u = CuVector{Int32}(undef, cap); ex_v = CuVector{Int32}(undef, cap)
    ex_s = CuVector{T}(undef, cap); ex_lj = haslj ? CuVector{T}(undef, cap) : CUDA.zeros(T, 1)
    cnt = CUDA.zeros(Int32, 1)
    tx, bx = _launch1(M)
    @cuda threads=tx blocks=bx _build_undirected_excl_kernel!(
        ex_u, ex_v, ex_s, ex_lj, cnt, exo, exj, exs, haslj ? exlj : exs, Int32(L.N), Int32(cap), Val(haslj))
    n_u = Int(Array(cnt)[1])
    if n_u == cap
        L.ex_u = ex_u; L.ex_v = ex_v; L.ex_s = ex_s; L.ex_lj = ex_lj; L.ex_flat_haslj = haslj
        return true
    end
    L.ex_u = CuVector{Int32}(undef, 0); L.ex_v = CuVector{Int32}(undef, 0)
    L.ex_s = CuVector{T}(undef, 0); L.ex_lj = CuVector{T}(undef, 0); L.ex_flat_haslj = false
    return false
end

function _excl_pass1_flat_kernel!(xido, ex_e, cjf, counts, ex_u, ex_v, slot_of, sc_off, sc_len, cjo,
                                  ::Val{C4}) where {C4}
    M = unsafe_trunc(Int32, length(ex_u))
    @inbounds (counts[CL_ERR] != Int32(0) || M <= Int32(0)) && return
    tid = threadIdx().x - Int32(1); lane = tid & Int32(31)
    p = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    ex_u_c = CUDA.Const(ex_u); ex_v_c = CUDA.Const(ex_v); slot_c = CUDA.Const(slot_of)
    off_c = CUDA.Const(sc_off); len_c = CUDA.Const(sc_len); cjo_c = CUDA.Const(cjo)
    @inbounds sorted = counts[CL_UNSORTED] == Int32(0)
    e = Int32(-1); won = false
    @inbounds if p <= M
        u = ex_u_c[p]; v = ex_v_c[p]; su = slot_c[u]; sv = slot_c[v]
        owned = C4 ? _owns_slot_pair_c4(su, sv) : _owns_slot_pair(su, sv)
        si = owned ? su : sv; sj = owned ? sv : su
        sh_c = C4 ? Int32(2) : Int32(3)
        ci = si >> sh_c; cj = sj >> sh_c; S = ci >> Int32(3); k = ci & Int32(7)
        lo = off_c[S + Int32(1)] + Int32(1); hi = lo + len_c[S + Int32(1)] - Int32(1)
        e = lo <= hi ? _lookup_outer_entry(cjo_c, lo, hi, cj, k, (cj >> Int32(3)) == S, sorted) : Int32(-1)
        ex_e[p] = e > Int32(0) ? e : Int32(0)
        if e > Int32(0) && xido[e] == Int32(0)
            won = _atomic_cas_i32!(pointer(xido, e), Int32(0), Int32(-1)) == Int32(0)
        end
    end
    id = _warp_claim_idx(counts, Int32(CL_NX), won, lane, (UInt32(1) << lane) - UInt32(1))
    @inbounds if won
        xido[e] = id
        cjf[e] |= UInt32(1)
    end
    return
end

function _excl_pass2_flat_kernel!(masks, cjo, xido, counts, pi, pj, pc, lji, ljj, ljs, ljin,
                                  ex_e, ex_u, ex_v, ex_s, ex_lj, slot_of, static_ok,
                                  ::Val{HASLJ}, ::Val{DISP}, ::Val{COUL},
                                  ::Val{C4}, ::Val{HAS_S14}) where {HASLJ,DISP,COUL,C4,HAS_S14}
    M = unsafe_trunc(Int32, length(ex_u))
    @inbounds (counts[CL_ERR] != Int32(0) || M <= Int32(0)) && return
    tid = threadIdx().x - Int32(1); lane = tid & Int32(31)
    p = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    ex_e_c = CUDA.Const(ex_e); ex_u_c = CUDA.Const(ex_u); ex_v_c = CUDA.Const(ex_v)
    ex_s_c = CUDA.Const(ex_s); ex_lj_c = CUDA.Const(ex_lj); slot_c = CUDA.Const(slot_of); xido_c = CUDA.Const(xido)
    T = eltype(pc)
    need_coul = false; need_lj = false; s14_bad = false
    i = Int32(0); j = Int32(0); c_val = zero(T); lj_val = zero(T); lj_in_flag = UInt8(0)
    @inbounds if p <= M
        e = ex_e_c[p]; u = ex_u_c[p]; v = ex_v_c[p]; s = ex_s_c[p]
        su = slot_c[u]; sv = slot_c[v]
        owned = C4 ? _owns_slot_pair_c4(su, sv) : _owns_slot_pair(su, sv)
        i = owned ? u : v; j = owned ? v : u
        si = owned ? su : sv; sj = owned ? sv : su
        if e > Int32(0)
            _atomic_or_u32!(pointer(cjo, e), UInt32(1) << Int32(8))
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
                slj = ex_lj_c[p]
                slj != zero(T) && (need_lj = true; lj_val = slj; lj_in_flag = UInt8(1))
            end
        else
            if COUL
                HAS_S14 && (s14_bad = true)
                s != one(T) && (need_coul = true; c_val = s - one(T))
            end
            if HASLJ
                slj = ex_lj_c[p]
                HAS_S14 && (slj != zero(T) || DISP) && (s14_bad = true)
                DISP && slj != one(T) && (need_lj = true; lj_val = slj; lj_in_flag = UInt8(0))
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
