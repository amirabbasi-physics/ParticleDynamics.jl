# =========================
#   Fast 2-Barrier Warp-Shuffle Prefix Scans for ClusterPairs
# =========================
# Persistent hierarchical inclusive scan (`DeviceScan`) and single-block 4-elem/thread
# exclusive prefix scan (`_scan_sciw_1block_kernel!`), plus exclusive/offset helpers.
# Every scan uses 2 `sync_threads()` barriers per tile via warp shuffles (0 dynamic allocs,
# CUDA-graph capture safe).

# Persistent hierarchical inclusive scan (Int32) of an input of fixed length.
struct DeviceScan
    values::Vector{CuVector{Int32}}
    totals::Vector{CuVector{Int32}}
end

function DeviceScan(n::Integer)
    values = CuVector{Int32}[]; totals = CuVector{Int32}[]
    n = max(Int(n), 1)
    while true
        push!(values, CUDA.zeros(Int32, n))
        blocks = cld(n, 256)
        push!(totals, CUDA.zeros(Int32, blocks))
        blocks == 1 && break
        n = blocks
    end
    return DeviceScan(values, totals)
end

@inline function _warp_scan_inc32(x::Int32, lane::Int32)
    y = shfl_up_sync(0xffffffff, x, UInt32(1));  x += ifelse(lane >= Int32(1),  y, Int32(0))
    y = shfl_up_sync(0xffffffff, x, UInt32(2));  x += ifelse(lane >= Int32(2),  y, Int32(0))
    y = shfl_up_sync(0xffffffff, x, UInt32(4));  x += ifelse(lane >= Int32(4),  y, Int32(0))
    y = shfl_up_sync(0xffffffff, x, UInt32(8));  x += ifelse(lane >= Int32(8),  y, Int32(0))
    y = shfl_up_sync(0xffffffff, x, UInt32(16)); x += ifelse(lane >= Int32(16), y, Int32(0))
    return x
end

@inline function _warp_scan_inc8(w::Int32, lane::Int32)
    y = shfl_up_sync(0xffffffff, w, UInt32(1)); w += ifelse(lane >= Int32(1), y, Int32(0))
    y = shfl_up_sync(0xffffffff, w, UInt32(2)); w += ifelse(lane >= Int32(2), y, Int32(0))
    y = shfl_up_sync(0xffffffff, w, UInt32(4)); w += ifelse(lane >= Int32(4), y, Int32(0))
    return w
end

function _scan_tiles_warp_kernel!(values, totals, input)
    t = threadIdx().x - Int32(1)
    lane = t & Int32(31)
    wid = t >> Int32(5)
    i = (blockIdx().x - Int32(1)) * blockDim().x + t + Int32(1)
    wtot = CuStaticSharedArray(Int32, 8)
    input_c = CUDA.Const(input)
    @inbounds begin
        x = i <= length(input_c) ? input_c[i] : Int32(0)
        x = _warp_scan_inc32(x, lane)
        lane == Int32(31) && (wtot[wid + Int32(1)] = x)
        sync_warp()
        sync_threads()
        if wid == Int32(0)
            w = lane < Int32(8) ? wtot[lane + Int32(1)] : Int32(0)
            w = _warp_scan_inc8(w, lane)
            lane < Int32(8) && (wtot[lane + Int32(1)] = w)
            sync_warp()
        end
        sync_threads()
        woff = wid > Int32(0) ? wtot[wid] : Int32(0)
        v = woff + x
        i <= length(values) && (values[i] = v)
        t == Int32(255) && (totals[blockIdx().x] = v)
    end
    return
end

function _scan_add_kernel!(values, scanned_totals)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if i <= length(values) && blockIdx().x > 1
        @inbounds values[i] += scanned_totals[blockIdx().x - 1]
    end
    return
end

"""Inclusive scan of `input` (same length as the workspace) into `sc.values[1]`."""
function scan!(sc::DeviceScan, input)
    for level in eachindex(sc.values)
        x = level == 1 ? input : sc.totals[level - 1]
        @cuda threads=256 blocks=cld(length(sc.values[level]), 256) _scan_tiles_warp_kernel!(sc.values[level], sc.totals[level], x)
    end
    for level in (length(sc.values) - 1):-1:1
        @cuda threads=256 blocks=cld(length(sc.values[level]), 256) _scan_add_kernel!(sc.values[level], sc.values[level + 1])
    end
    return sc.values[1]
end

# Single-block warp-shuffle exclusive prefix sum of `cntc[1..nsmax]` into `sciw[1..nsmax+1]`
# (8 elements/thread -> 2048 elements/iteration, 2 barriers/iteration; handles up to 65536).
function _scan_sciw_1block_kernel!(sciw, cntc, nsmax::Int32)
    t = threadIdx().x - Int32(1)
    lane = t & Int32(31); wid = t >> Int32(5)
    wtot = CuStaticSharedArray(Int32, 16)
    cntc_c = CUDA.Const(cntc)
    carry = Int32(0); ping = Int32(0)
    @inbounds begin
        t == Int32(0) && (sciw[1] = Int32(0))
        base = Int32(0)
        while base < nsmax
            i0 = base + (t << Int32(3)) + Int32(1)
            a0 = i0 <= nsmax ? cntc_c[i0] : Int32(0)
            a1 = (i0 + Int32(1)) <= nsmax ? cntc_c[i0 + Int32(1)] : Int32(0)
            a2 = (i0 + Int32(2)) <= nsmax ? cntc_c[i0 + Int32(2)] : Int32(0)
            a3 = (i0 + Int32(3)) <= nsmax ? cntc_c[i0 + Int32(3)] : Int32(0)
            a4 = (i0 + Int32(4)) <= nsmax ? cntc_c[i0 + Int32(4)] : Int32(0)
            a5 = (i0 + Int32(5)) <= nsmax ? cntc_c[i0 + Int32(5)] : Int32(0)
            a6 = (i0 + Int32(6)) <= nsmax ? cntc_c[i0 + Int32(6)] : Int32(0)
            a7 = (i0 + Int32(7)) <= nsmax ? cntc_c[i0 + Int32(7)] : Int32(0)
            p0 = a0; p1 = p0 + a1; p2 = p1 + a2; p3 = p2 + a3
            p4 = p3 + a4; p5 = p4 + a5; p6 = p5 + a6; p7 = p6 + a7
            x = _warp_scan_inc32(p7, lane)
            ewarp = x - p7
            wbase = ping * Int32(8)
            lane == Int32(31) && (wtot[wbase + wid + Int32(1)] = x)
            sync_warp()
            sync_threads()
            if wid == Int32(0)
                w = lane < Int32(8) ? wtot[wbase + lane + Int32(1)] : Int32(0)
                w = _warp_scan_inc8(w, lane)
                lane < Int32(8) && (wtot[wbase + lane + Int32(1)] = w)
                sync_warp()
            end
            sync_threads()
            pref = carry + (wid > Int32(0) ? wtot[wbase + wid] : Int32(0)) + ewarp
            i0 <= nsmax && (sciw[i0 + Int32(1)] = pref + p0)
            (i0 + Int32(1)) <= nsmax && (sciw[i0 + Int32(2)] = pref + p1)
            (i0 + Int32(2)) <= nsmax && (sciw[i0 + Int32(3)] = pref + p2)
            (i0 + Int32(3)) <= nsmax && (sciw[i0 + Int32(4)] = pref + p3)
            (i0 + Int32(4)) <= nsmax && (sciw[i0 + Int32(5)] = pref + p4)
            (i0 + Int32(5)) <= nsmax && (sciw[i0 + Int32(6)] = pref + p5)
            (i0 + Int32(6)) <= nsmax && (sciw[i0 + Int32(7)] = pref + p6)
            (i0 + Int32(7)) <= nsmax && (sciw[i0 + Int32(8)] = pref + p7)
            carry += wtot[wbase + Int32(8)]
            ping = Int32(1) - ping
            base += Int32(2048)
        end
    end
    return
end

# exclusive = inclusive − own count
function _exclusive_kernel!(out, incl, cnt)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(out) && return
    @inbounds out[i] = incl[i] - cnt[i]
    return
end

# sci = [0; inclusive scan]
function _offsets_kernel!(sci, incl)
    S = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    S > length(incl) && return
    @inbounds begin
        S == 1 && (sci[1] = Int32(0))
        sci[S + 1] = incl[S]
    end
    return
end

# Single-block warp-shuffle combined inclusive + exclusive scan for `n <= 65536`
# (8 elements/thread = 2048 elements/iter, 2 barriers/iter; replaces 4-6 launches in `_build_bin_and_cols!`).
function _scan_incl_excl_1block_kernel!(incl_out, excl_out, input, n::Int32)
    t = threadIdx().x - Int32(1)
    lane = t & Int32(31); wid = t >> Int32(5)
    wtot = CuStaticSharedArray(Int32, 16)
    input_c = CUDA.Const(input)
    carry = Int32(0); ping = Int32(0)
    @inbounds begin
        base = Int32(0)
        while base < n
            i0 = base + (t << Int32(3)) + Int32(1)
            a0 = i0 <= n ? input_c[i0] : Int32(0)
            a1 = (i0 + Int32(1)) <= n ? input_c[i0 + Int32(1)] : Int32(0)
            a2 = (i0 + Int32(2)) <= n ? input_c[i0 + Int32(2)] : Int32(0)
            a3 = (i0 + Int32(3)) <= n ? input_c[i0 + Int32(3)] : Int32(0)
            a4 = (i0 + Int32(4)) <= n ? input_c[i0 + Int32(4)] : Int32(0)
            a5 = (i0 + Int32(5)) <= n ? input_c[i0 + Int32(5)] : Int32(0)
            a6 = (i0 + Int32(6)) <= n ? input_c[i0 + Int32(6)] : Int32(0)
            a7 = (i0 + Int32(7)) <= n ? input_c[i0 + Int32(7)] : Int32(0)
            p0 = a0; p1 = p0 + a1; p2 = p1 + a2; p3 = p2 + a3
            p4 = p3 + a4; p5 = p4 + a5; p6 = p5 + a6; p7 = p6 + a7
            x = _warp_scan_inc32(p7, lane)
            ewarp = x - p7
            wbase = ping * Int32(8)
            lane == Int32(31) && (wtot[wbase + wid + Int32(1)] = x)
            sync_warp()
            sync_threads()
            if wid == Int32(0)
                w = lane < Int32(8) ? wtot[wbase + lane + Int32(1)] : Int32(0)
                w = _warp_scan_inc8(w, lane)
                lane < Int32(8) && (wtot[wbase + lane + Int32(1)] = w)
                sync_warp()
            end
            sync_threads()
            pref = carry + (wid > Int32(0) ? wtot[wbase + wid] : Int32(0)) + ewarp
            if i0 <= n; excl_out[i0] = pref; incl_out[i0] = pref + p0; end
            if (i0 + Int32(1)) <= n; excl_out[i0 + Int32(1)] = pref + p0; incl_out[i0 + Int32(1)] = pref + p1; end
            if (i0 + Int32(2)) <= n; excl_out[i0 + Int32(2)] = pref + p1; incl_out[i0 + Int32(2)] = pref + p2; end
            if (i0 + Int32(3)) <= n; excl_out[i0 + Int32(3)] = pref + p2; incl_out[i0 + Int32(3)] = pref + p3; end
            if (i0 + Int32(4)) <= n; excl_out[i0 + Int32(4)] = pref + p3; incl_out[i0 + Int32(4)] = pref + p4; end
            if (i0 + Int32(5)) <= n; excl_out[i0 + Int32(5)] = pref + p4; incl_out[i0 + Int32(5)] = pref + p5; end
            if (i0 + Int32(6)) <= n; excl_out[i0 + Int32(6)] = pref + p5; incl_out[i0 + Int32(6)] = pref + p6; end
            if (i0 + Int32(7)) <= n; excl_out[i0 + Int32(7)] = pref + p6; incl_out[i0 + Int32(7)] = pref + p7; end
            carry += wtot[wbase + Int32(8)]
            ping = Int32(1) - ping
            base += Int32(2048)
        end
    end
    return
end

# 1-block exclusive scan of `cntc[1..nsmax]` -> `scio[1..nsmax+1]` with capacity check + CL_NX zero.
function _scan_scio_1block_kernel!(scio, cntc, counts, nsmax::Int32, necap::Int32)
    t = threadIdx().x - Int32(1); lane = t & Int32(31); wid = t >> Int32(5)
    wtot = CuStaticSharedArray(Int32, 16); cntc_c = CUDA.Const(cntc)
    @inbounds begin
        ns_live = counts[CL_ERR] == Int32(0) ? counts[CL_NS] : Int32(0)
        t == Int32(0) && (scio[1] = Int32(0); counts[CL_NX] = Int32(0))
        carry = Int32(0); ping = Int32(0); base = Int32(0)
        while base < nsmax
            i0 = base + (t << Int32(2)) + Int32(1)
            a0 = i0 <= ns_live ? cntc_c[i0] : Int32(0)
            a1 = (i0 + Int32(1)) <= ns_live ? cntc_c[i0 + Int32(1)] : Int32(0)
            a2 = (i0 + Int32(2)) <= ns_live ? cntc_c[i0 + Int32(2)] : Int32(0)
            a3 = (i0 + Int32(3)) <= ns_live ? cntc_c[i0 + Int32(3)] : Int32(0)
            p0 = a0; p1 = p0 + a1; p2 = p1 + a2; p3 = p2 + a3
            x = _warp_scan_inc32(p3, lane); ewarp = x - p3; wbase = ping * Int32(8)
            lane == Int32(31) && (wtot[wbase + wid + Int32(1)] = x)
            sync_warp()
            sync_threads()
            if wid == Int32(0)
                w = lane < Int32(8) ? wtot[wbase + lane + Int32(1)] : Int32(0)
                w = _warp_scan_inc8(w, lane)
                lane < Int32(8) && (wtot[wbase + lane + Int32(1)] = w)
                sync_warp()
            end
            sync_threads()
            pref = carry + (wid > Int32(0) ? wtot[wbase + wid] : Int32(0)) + ewarp
            i0 <= nsmax && (scio[i0 + Int32(1)] = pref + p0)
            (i0 + Int32(1)) <= nsmax && (scio[i0 + Int32(2)] = pref + p1)
            (i0 + Int32(2)) <= nsmax && (scio[i0 + Int32(3)] = pref + p2)
            (i0 + Int32(3)) <= nsmax && (scio[i0 + Int32(4)] = pref + p3)
            carry += wtot[wbase + Int32(8)]; ping = Int32(1) - ping; base += Int32(1024)
        end
        if t == Int32(0)
            counts[CL_NE] = carry
            if carry > necap && counts[CL_ERR] == Int32(0)
                counts[CL_ERR] = CL_ERR_CAPACITY; counts[CL_REQ] = carry
            end
        end
    end
    return
end

# General fallback for NSmax > 65536: sets scio from scanned `incl` + capacity check + CL_NX zero.
function _entry_offsets_from_sc_kernel!(scio, incl, counts, necap::Int32)
    S = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    S > length(incl) && return
    @inbounds begin
        S == Int32(1) && (scio[1] = Int32(0); counts[CL_NX] = Int32(0))
        scio[S + Int32(1)] = incl[S]
        if S == length(incl)
            ne = incl[S]; counts[CL_NE] = ne
            if ne > necap && counts[CL_ERR] == Int32(0)
                counts[CL_ERR] = CL_ERR_CAPACITY; counts[CL_REQ] = ne
            end
        end
    end
    return
end

# =========================
#   Generic GPU Slot-Ordered Group Sorter (`sort_groups_by_slot!`)
# =========================
# Orders any constrained molecule/cluster group vector (e.g., RigidWater NTuple{3,Int32},
# ConstraintClusters center IDs, etc.) by `slot_of[center_fn(g)]` in O(M) GPU time with
# zero host synchronization (2-pass 32-slot bucket scatter + zero-barrier 1-warp bitonic sort).

@inline function _gsort_step_warp(k::Int32, id::Int32, off::UInt32, keep_min::Bool)
    pk = shfl_xor_sync(0xffffffff, k, off)
    pi = shfl_xor_sync(0xffffffff, id, off)
    less = (k < pk) | ((k == pk) & (id < pi))
    take_p = less ⊻ keep_min
    return ifelse(take_p, pk, k), ifelse(take_p, pi, id)
end

@inline function _gsort_bitonic32(k::Int32, id::Int32, l::Int32)
    k, id = _gsort_step_warp(k, id, UInt32(1), ((l & Int32(1)) == Int32(0)) == ((l & Int32(2)) == Int32(0)))
    up4 = (l & Int32(4)) == Int32(0)
    k, id = _gsort_step_warp(k, id, UInt32(2), ((l & Int32(2)) == Int32(0)) == up4)
    k, id = _gsort_step_warp(k, id, UInt32(1), ((l & Int32(1)) == Int32(0)) == up4)
    up8 = (l & Int32(8)) == Int32(0)
    k, id = _gsort_step_warp(k, id, UInt32(4), ((l & Int32(4)) == Int32(0)) == up8)
    k, id = _gsort_step_warp(k, id, UInt32(2), ((l & Int32(2)) == Int32(0)) == up8)
    k, id = _gsort_step_warp(k, id, UInt32(1), ((l & Int32(1)) == Int32(0)) == up8)
    up16 = (l & Int32(16)) == Int32(0)
    k, id = _gsort_step_warp(k, id, UInt32(8), ((l & Int32(8)) == Int32(0)) == up16)
    k, id = _gsort_step_warp(k, id, UInt32(4), ((l & Int32(4)) == Int32(0)) == up16)
    k, id = _gsort_step_warp(k, id, UInt32(2), ((l & Int32(2)) == Int32(0)) == up16)
    k, id = _gsort_step_warp(k, id, UInt32(1), ((l & Int32(1)) == Int32(0)) == up16)
    k, id = _gsort_step_warp(k, id, UInt32(16), (l & Int32(16)) == Int32(0))
    k, id = _gsort_step_warp(k, id, UInt32(8),  (l & Int32(8))  == Int32(0))
    k, id = _gsort_step_warp(k, id, UInt32(4),  (l & Int32(4))  == Int32(0))
    k, id = _gsort_step_warp(k, id, UInt32(2),  (l & Int32(2))  == Int32(0))
    k, id = _gsort_step_warp(k, id, UInt32(1),  (l & Int32(1))  == Int32(0))
    return k, id
end

function _gsort_zero_hist_kernel!(hist, nb::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i <= nb && (@inbounds hist[i] = Int32(0))
    return
end

function _gsort_hist_kernel!(keys, hist, src, slot_of, center_fn::F, nb::Int32) where {F}
    g = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    g > length(src) && return
    slot_c = CUDA.Const(slot_of)
    @inbounds begin
        c = Int32(center_fn(src[g]))
        s0 = (c >= Int32(1) && c <= Int32(length(slot_c))) ? slot_c[c] : Int32(0)
        keys[g] = s0
        b = clamp(s0 >> Int32(5), Int32(0), nb - Int32(1))
        Definitions.@red hist[b + Int32(1)] += Int32(1)
    end
    return
end

function _gsort_scatter_kernel!(tmp_idx, tmp_keys, cursor, keys, nb::Int32)
    g = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    g > length(keys) && return
    @inbounds begin
        s0 = keys[g]
        b = clamp(s0 >> Int32(5), Int32(0), nb - Int32(1))
        p = _fetch_add!(pointer(cursor, b + Int32(1)), Int32(1)) + Int32(1)
        tmp_idx[p] = g
        tmp_keys[p] = s0
    end
    return
end

function _gsort_buckets_kernel!(dst, perm_out, src, tmp_idx, tmp_keys, incl, hist, nb::Int32,
                                ::Val{HAS_PERM}, ::Val{HAS_KEYS}) where {HAS_PERM,HAS_KEYS}
    tid = threadIdx().x - Int32(1)
    lane = tid & Int32(31)
    b = (blockIdx().x - Int32(1)) * (blockDim().x >> Int32(5)) + (tid >> Int32(5)) + Int32(1)
    b > nb && return
    @inbounds begin
        len = hist[b]
        len <= Int32(0) && return
        off = incl[b] - len
        if len <= Int32(32)
            k = lane < len ? tmp_keys[off + lane + Int32(1)] : typemax(Int32)
            id = lane < len ? tmp_idx[off + lane + Int32(1)] : typemax(Int32)
            k, id = _gsort_bitonic32(k, id, lane)
            if lane < len
                p = off + lane + Int32(1)
                dst[p] = src[id]
                HAS_PERM && (perm_out[p] = id)
                HAS_KEYS && (tmp_keys[p] = k)
            end
        else
            # Fallback for duplicate-center / overflow buckets (> 32 items): shell sort on lane 0
            if lane == Int32(0)
                gap = len >> Int32(1)
                while gap > Int32(0)
                    i = gap
                    while i < len
                        tk = tmp_keys[off + i + Int32(1)]
                        ti = tmp_idx[off + i + Int32(1)]
                        j = i
                        while j >= gap
                            pk = tmp_keys[off + j - gap + Int32(1)]
                            pi = tmp_idx[off + j - gap + Int32(1)]
                            if (pk > tk) || ((pk == tk) && (pi > ti))
                                tmp_keys[off + j + Int32(1)] = pk
                                tmp_idx[off + j + Int32(1)] = pi
                                j -= gap
                            else
                                break
                            end
                        end
                        tmp_keys[off + j + Int32(1)] = tk
                        tmp_idx[off + j + Int32(1)] = ti
                        i += Int32(1)
                    end
                    gap >>= Int32(1)
                end
            end
            sync_warp()
            q = lane
            while q < len
                p = off + q + Int32(1)
                id = tmp_idx[p]
                dst[p] = src[id]
                HAS_PERM && (perm_out[p] = id)
                q += Int32(32)
            end
        end
    end
    return
end

"""
    GroupSlotSortWorkspace

Reusable device scratch workspace for CUDA-graph-safe [`sort_groups_by_slot!`](@ref).
"""
mutable struct GroupSlotSortWorkspace
    max_groups::Int
    nbuckets::Int
    keys::CuVector{Int32}
    tmp_keys::CuVector{Int32}
    tmp_idx::CuVector{Int32}
    hist::CuVector{Int32}
    incl::CuVector{Int32}
    cursor::CuVector{Int32}
    scan::DeviceScan
end

function GroupSlotSortWorkspace(max_groups::Integer, max_slots::Integer)
    mg = max(Int(max_groups), 1)
    nb = max(1, cld(max(Int(max_slots), 32), 32))
    return GroupSlotSortWorkspace(
        mg, nb,
        CUDA.zeros(Int32, mg), CUDA.zeros(Int32, mg), CUDA.zeros(Int32, mg),
        CUDA.zeros(Int32, nb), CUDA.zeros(Int32, nb), CUDA.zeros(Int32, nb),
        DeviceScan(nb > 16384 ? nb : 1))
end

function _gsort_copy_kernel!(dst, src, M::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    @inbounds i <= M && (dst[i] = src[i])
    return
end

"""
    sort_groups_by_slot!(dst_groups, src_groups, slot_of, center_fn=first;
                         keys_buf=nothing, perm_buf=nothing, tmp_groups=nothing, ws=nothing, nslot=nothing)
    sort_groups_by_slot!(groups, slot_of, center_fn=first;
                         keys_buf=nothing, perm_buf=nothing, tmp_groups=nothing, ws=nothing, nslot=nothing)

Order any constrained molecule/cluster group vector `src_groups` by `slot_of[center_fn(g)]`
into `dst_groups` (or in-place when `dst_groups === src_groups`), optionally recording the
source permutation in `perm_buf` (`dst_groups[k] == src_groups[perm_buf[k]]`).
Works on GPU (`CuVector`, zero host sync; CUDA-graph safe with zero allocations when `ws` is
supplied and either `dst_groups !== src_groups` or a preallocated `tmp_groups` scratch buffer
of length `>= length(src_groups)` is passed) and CPU (`Vector`).
"""
function sort_groups_by_slot!(dst_groups::CuVector{G}, src_groups::CuVector{G},
                              slot_of::CuVector{Int32}, center_fn::F=first;
                              keys_buf=nothing, perm_buf=nothing, tmp_groups=nothing,
                              ws::Union{Nothing,GroupSlotSortWorkspace}=nothing,
                              nslot::Union{Nothing,Integer}=nothing) where {G,F<:Function}
    M = length(src_groups)
    length(dst_groups) == M || throw(DimensionMismatch("dst_groups length $(length(dst_groups)) != src_groups length $M"))
    M == 0 && return dst_groups
    max_s = nslot === nothing ? (2 * length(slot_of) + 4096) : Int(nslot)
    w = ws === nothing ? GroupSlotSortWorkspace(M, max_s) : ws
    M <= w.max_groups || throw(ArgumentError("sort_groups_by_slot! group count $M exceeds workspace max_groups=$(w.max_groups)."))
    th_m, bl_m = _launch1(M)
    src_use = if dst_groups === src_groups
        if tmp_groups isa CuVector{G} && length(tmp_groups) >= M
            @cuda threads=th_m blocks=bl_m _gsort_copy_kernel!(tmp_groups, src_groups, Int32(M))
            tmp_groups
        else
            copy(src_groups)
        end
    else
        src_groups
    end
    nb = Int32(w.nbuckets)
    has_keys = keys_buf isa CuVector{Int32} && length(keys_buf) >= M
    out_keys = has_keys ? keys_buf : w.tmp_keys
    th_b, bl_b = _launch1(Int(nb))
    @cuda threads=th_b blocks=bl_b _gsort_zero_hist_kernel!(w.hist, nb)
    @cuda threads=th_m blocks=bl_m _gsort_hist_kernel!(w.keys, w.hist, src_use, slot_of, center_fn, nb)
    if Int(nb) <= 16384
        @cuda threads=256 blocks=1 _scan_incl_excl_1block_kernel!(w.incl, w.cursor, w.hist, nb)
        incl_v = w.incl
    else
        incl_v = scan!(w.scan, w.hist)
        @cuda threads=th_b blocks=bl_b _exclusive_kernel!(w.cursor, incl_v, w.hist)
    end
    @cuda threads=th_m blocks=bl_m _gsort_scatter_kernel!(w.tmp_idx, out_keys, w.cursor, w.keys, nb)
    has_perm = perm_buf !== nothing
    perm_arg = has_perm ? perm_buf : w.tmp_idx
    @cuda threads=128 blocks=cld(Int(nb), 4) _gsort_buckets_kernel!(
        dst_groups, perm_arg, src_use, w.tmp_idx, out_keys, incl_v, w.hist, nb, Val(has_perm), Val(has_keys))
    return dst_groups
end

function sort_groups_by_slot!(groups::CuVector{G}, slot_of::CuVector{Int32}, center_fn::F=first;
                              keys_buf=nothing, perm_buf=nothing, tmp_groups=nothing,
                              ws::Union{Nothing,GroupSlotSortWorkspace}=nothing,
                              nslot::Union{Nothing,Integer}=nothing) where {G,F<:Function}
    return sort_groups_by_slot!(groups, groups, slot_of, center_fn; keys_buf, perm_buf, tmp_groups, ws, nslot)
end

function sort_groups_by_slot!(dst_groups::AbstractVector{G}, src_groups::AbstractVector{G},
                              slot_of::AbstractVector{Int32}, center_fn::F=first;
                              keys_buf=nothing, perm_buf=nothing, tmp_groups=nothing,
                              ws=nothing, nslot=nothing) where {G,F<:Function}
    M = length(src_groups)
    length(dst_groups) == M || throw(DimensionMismatch("dst_groups length $(length(dst_groups)) != src_groups length $M"))
    M == 0 && return dst_groups
    src_copy = if dst_groups === src_groups
        if tmp_groups isa AbstractVector{G} && length(tmp_groups) >= M
            @inbounds for k in 1:M; tmp_groups[k] = src_groups[k]; end
            tmp_groups
        else
            collect(src_groups)
        end
    else
        src_groups
    end
    order = collect(Int32(1):Int32(M))
    keys = Vector{Int32}(undef, M)
    @inbounds for g in 1:M
        c = Int(center_fn(src_copy[g]))
        keys[g] = (1 <= c <= length(slot_of)) ? slot_of[c] : Int32(0)
    end
    sort!(order; by = i -> (keys[Int(i)], i))
    @inbounds for k in 1:M
        id = order[k]
        dst_groups[k] = src_copy[Int(id)]
        perm_buf !== nothing && (perm_buf[k] = id)
        keys_buf !== nothing && (keys_buf[k] = keys[Int(id)])
    end
    return dst_groups
end

function sort_groups_by_slot!(groups::AbstractVector{G}, slot_of::AbstractVector{Int32}, center_fn::F=first;
                              keys_buf=nothing, perm_buf=nothing, tmp_groups=nothing,
                              ws=nothing, nslot=nothing) where {G,F<:Function}
    return sort_groups_by_slot!(groups, groups, slot_of, center_fn; keys_buf, perm_buf, tmp_groups, ws, nslot)
end

# Shared SMEM bitonic sort & warp-aggregated atomic index allocator (used by ListBuild & ListClusterC4).
@inline function _smem_bitonic_sort!(arr, n::Int32, tid::Int32, stride_t::Int32, ::Val{WARP_ONLY}) where {WARP_ONLY}
    @inbounds if n > Int32(1)
        P = Int32(1); while P < n; P <<= Int32(1); end
        k = tid + Int32(1)
        while k <= P; k > n && (arr[k] = typemax(eltype(arr))); k += stride_t; end
        WARP_ONLY ? sync_warp() : sync_threads()
        halfP = P >> Int32(1); sz = Int32(2)
        while sz <= P
            st = sz >> Int32(1)
            while st > Int32(0)
                idx = tid
                while idx < halfP
                    k0 = (idx << Int32(1)) - (idx & (st - Int32(1))); l0 = k0 + st
                    a = arr[k0 + Int32(1)]; b = arr[l0 + Int32(1)]
                    (a > b) == ((k0 & sz) == Int32(0)) && (arr[k0 + Int32(1)] = b; arr[l0 + Int32(1)] = a)
                    idx += stride_t
                end
                WARP_ONLY ? sync_warp() : sync_threads()
                st >>= Int32(1)
            end
            sz <<= Int32(1)
        end
    end
    return nothing
end

@inline function _warp_claim_idx(counts, slot::Int32, flag::Bool, lane::Int32, lmask::UInt32)
    bal = vote_ballot_sync(0xffffffff, flag)
    bal == UInt32(0) && return Int32(0)
    leader = unsafe_trunc(Int32, trailing_zeros(bal)); base_n = Int32(0)
    lane == leader && (base_n = _fetch_add!(pointer(counts, slot), unsafe_trunc(Int32, count_ones(bal))))
    base_n = shfl_sync(0xffffffff, base_n, leader + Int32(1))
    return flag ? (base_n + unsafe_trunc(Int32, count_ones(bal & lmask)) + Int32(1)) : Int32(0)
end
