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

function _scan_tiles_warp_kernel!(values, totals, input)
    t = threadIdx().x - Int32(1)
    lane = t & Int32(31)
    wid = t >> Int32(5)
    i = (blockIdx().x - Int32(1)) * blockDim().x + t + Int32(1)
    wtot = CuStaticSharedArray(Int32, 8)
    input_c = CUDA.Const(input)
    @inbounds begin
        x = i <= length(input_c) ? input_c[i] : Int32(0)
        for off in (UInt32(1), UInt32(2), UInt32(4), UInt32(8), UInt32(16))
            y = shfl_up_sync(0xffffffff, x, off)
            lane >= unsafe_trunc(Int32, off) && (x += y)
        end
        lane == Int32(31) && (wtot[wid + Int32(1)] = x)
        sync_threads()
        if wid == Int32(0)
            w = lane < Int32(8) ? wtot[lane + Int32(1)] : Int32(0)
            for off in (UInt32(1), UInt32(2), UInt32(4))
                y = shfl_up_sync(0xffffffff, w, off)
                lane >= unsafe_trunc(Int32, off) && (w += y)
            end
            lane < Int32(8) && (wtot[lane + Int32(1)] = w)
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
# (4 elements/thread -> 1024 elements/iteration, 2 barriers/iteration).
function _scan_sciw_1block_kernel!(sciw, cntc, nsmax::Int32)
    t = threadIdx().x - Int32(1)
    lane = t & Int32(31)
    wid = t >> Int32(5)
    wtot = CuStaticSharedArray(Int32, 16)
    cntc_c = CUDA.Const(cntc)
    carry = Int32(0)
    ping = Int32(0)
    @inbounds begin
        t == Int32(0) && (sciw[1] = Int32(0))
        base = Int32(0)
        while base < nsmax
            i0 = base + (t << Int32(2)) + Int32(1)
            a0 = i0 <= nsmax ? cntc_c[i0] : Int32(0)
            a1 = (i0 + Int32(1)) <= nsmax ? cntc_c[i0 + Int32(1)] : Int32(0)
            a2 = (i0 + Int32(2)) <= nsmax ? cntc_c[i0 + Int32(2)] : Int32(0)
            a3 = (i0 + Int32(3)) <= nsmax ? cntc_c[i0 + Int32(3)] : Int32(0)
            p0 = a0
            p1 = p0 + a1
            p2 = p1 + a2
            p3 = p2 + a3
            x = p3
            for off in (UInt32(1), UInt32(2), UInt32(4), UInt32(8), UInt32(16))
                y = shfl_up_sync(0xffffffff, x, off)
                lane >= unsafe_trunc(Int32, off) && (x += y)
            end
            ewarp = x - p3
            wbase = ping * Int32(8)
            lane == Int32(31) && (wtot[wbase + wid + Int32(1)] = x)
            sync_threads()
            if wid == Int32(0)
                w = lane < Int32(8) ? wtot[wbase + lane + Int32(1)] : Int32(0)
                for off in (UInt32(1), UInt32(2), UInt32(4))
                    y = shfl_up_sync(0xffffffff, w, off)
                    lane >= unsafe_trunc(Int32, off) && (w += y)
                end
                lane < Int32(8) && (wtot[wbase + lane + Int32(1)] = w)
            end
            sync_threads()
            pref = carry + (wid > Int32(0) ? wtot[wbase + wid] : Int32(0)) + ewarp
            i0 <= nsmax && (sciw[i0 + Int32(1)] = pref + p0)
            (i0 + Int32(1)) <= nsmax && (sciw[i0 + Int32(2)] = pref + p1)
            (i0 + Int32(2)) <= nsmax && (sciw[i0 + Int32(3)] = pref + p2)
            (i0 + Int32(3)) <= nsmax && (sciw[i0 + Int32(4)] = pref + p3)
            carry += wtot[wbase + Int32(8)]
            ping = Int32(1) - ping
            base += Int32(1024)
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
