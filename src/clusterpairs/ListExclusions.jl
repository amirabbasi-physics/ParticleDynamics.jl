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
    @inbounds begin
        if sorted
            if same_S
                hi_loc = min(hi, lo + (cj & Int32(7)))
                for q in lo:hi_loc
                    ent = cjo[q]
                    v = ent >> Int32(9)
                    if v == UInt32(cj)
                        return (((ent >> k) & UInt32(1)) != UInt32(0)) ? q : Int32(-1)
                    elseif v > UInt32(cj)
                        return Int32(-1)
                    end
                end
                return Int32(-1)
            end
            l = lo; h = hi
            while l <= h
                mid = (l + h) >> Int32(1)
                ent = cjo[mid]
                v = ent >> Int32(9)
                if v < UInt32(cj)
                    l = mid + Int32(1)
                elseif v > UInt32(cj)
                    h = mid - Int32(1)
                else
                    return (((ent >> k) & UInt32(1)) != UInt32(0)) ? mid : Int32(-1)
                end
            end
            return Int32(-1)
        else
            for q in lo:hi
                ent = cjo[q]
                if (ent >> Int32(9)) == UInt32(cj) && ((ent >> k) & UInt32(1)) != UInt32(0)
                    return q
                end
            end
            return Int32(-1)
        end
    end
end

# Pass 1 (1 thread per CSR edge -> 100% load-balanced across all SMs even on solute+water!):
# Claims unique `xid` per excluded outer entry via relaxed CAS + 1 warp-aggregated counter add.
function _excl_pass1_edge_kernel!(xido, counts, exo, exj, slot_of, scio, cjo)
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
        ci = si >> Int32(3); cj = sj >> Int32(3)
        if (ci < cj) | ((ci == cj) & ((si & Int32(7)) < (sj & Int32(7))))
            S = ci >> Int32(3); k = ci & Int32(7)
            lo = scio_c[S + Int32(1)] + Int32(1)
            hi = scio_c[S + Int32(2)]
            e = _lookup_outer_entry(cjo_c, lo, hi, cj, k, (cj >> Int32(3)) == S, sorted)
            if e > Int32(0) && xido[e] == Int32(0)
                won = _atomic_cas_i32!(pointer(xido, e), Int32(0), Int32(-1)) == Int32(0)
            end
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

# Pass 2 (1 thread per CSR edge): sets mask bits via relaxed 64-bit atomic OR and collects
# scaled/out-of-list pairs via warp-aggregated atomic allocation on `CL_NP` / `CL_NLJ`.
function _excl_pass2_edge_kernel!(masks, xido, counts, pi, pj, pc, lji, ljj, ljs, ljin,
                                  exo, exj, exs, exlj, slot_of, scio, cjo,
                                  ::Val{HASLJ}, ::Val{DISP}, ::Val{COUL}) where {HASLJ,DISP,COUL}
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
    exs_c = CUDA.Const(exs); exlj_c = CUDA.Const(exlj)
    slot_c = CUDA.Const(slot_of); scio_c = CUDA.Const(scio)
    cjo_c = CUDA.Const(cjo); xido_c = CUDA.Const(xido)

    i_lo = lane == Int32(0) ? _find_csr_row(exo_c, warp_p0, Int32(1), N) : Int32(1)
    i_hi = lane == Int32(1) ? _find_csr_row(exo_c, warp_p1, Int32(1), N) : Int32(1)
    i_lo = shfl_sync(0xffffffff, i_lo, Int32(1))
    i_hi = shfl_sync(0xffffffff, i_hi, Int32(2))

    @inbounds sorted = counts[CL_UNSORTED] == Int32(0)
    T = eltype(pc)
    need_coul = false; need_lj = false
    i = Int32(0); j = Int32(0); c_val = zero(T); lj_val = zero(T); lj_in_flag = UInt8(0)

    @inbounds if p <= M
        i = (i_lo == i_hi) ? i_lo : _find_csr_row(exo_c, p, i_lo, i_hi)
        j = exj_c[p]
        si = slot_c[i]; sj = slot_c[j]
        ci = si >> Int32(3); cj = sj >> Int32(3)
        si_loc = si & Int32(7); sj_loc = sj & Int32(7)
        if (ci < cj) | ((ci == cj) & (si_loc < sj_loc))
            S = ci >> Int32(3); k = ci & Int32(7)
            lo = scio_c[S + Int32(1)] + Int32(1)
            hi = scio_c[S + Int32(2)]
            e = _lookup_outer_entry(cjo_c, lo, hi, cj, k, (cj >> Int32(3)) == S, sorted)
            s = exs_c[p]
            if e > Int32(0)
                bit = UInt64(1) << (si_loc * Int32(8) + sj_loc)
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
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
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
        box_ok = (Lx <= T(40) * rlist) & (Ly <= T(40) * rlist) & (Lz <= T(40) * rlist) &
                 (hSx < T(0.35) * Lx) & (hSy < T(0.35) * Ly) & (hSz < T(0.35) * Lz)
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
            safe = box_ok &
                   (hcx < T(0.35) * Lx) & (hcy < T(0.35) * Ly) & (hcz < T(0.35) * Lz) &
                   (T(2) * (hSx + hcx) + safe_pad < Lx) &
                   (T(2) * (hSy + hcy) + safe_pad < Ly) &
                   (T(2) * (hSz + hcz) + safe_pad < Lz)
            sh = if safe
                ix = Int32(1) + _shift_of(cSx - bx, hx)
                iy = Int32(1) + _shift_of(cSy - by, hy)
                iz = Int32(1) + _shift_of(cSz - bz, hz)
                UInt32(ix + Int32(3) * iy + Int32(9) * iz)
            else
                UInt32(27)
            end
            cjf[e] = (cj << Int32(6)) | (sh << Int32(1)) | hasx_bit
            _store_u16_aligned!(m8f, e, m | (m << Int32(8)))
            e += Int32(32)
        end
    end
    return
end
