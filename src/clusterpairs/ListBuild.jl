# =========================
#   Outer List Search, Sort, Capacity Scan & Top-Level Build
# =========================
# Fast outer list rebuild: `LDG.128`-packed Float32 bboxes, single-pass 128-thread
# search with 1-warp S2 bitonic pre-sort + lock-free 4-warp ordered Phase 2 (`ns2 <= 128`,
# eliminating the 1024-entry bitonic sort), coalesced scatter into CSR `cjo`, and
# capacity-checked exclusive scan into `scio`.

# Packs (bcx..bhz) into `bb_lo[1..2nc]` and (sbcx..sbhz) into `bb_hi[1..2ns]` as NTuple{4,Float32}
# (2 LDG.128 per cluster instead of 6 scalar loads across 6 arrays), and zeroes `counts[CL_NE]`.
function _pack_bbox_f32_kernel!(bb_lo, bb_hi, counts, bcx, bcy, bcz, bhx, bhy, bhz,
                                sbcx, sbcy, sbcz, sbhx, sbhy, sbhz, nc::Int32, nsmax::Int32)
    c = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    bcx_c = CUDA.Const(bcx); bcy_c = CUDA.Const(bcy); bcz_c = CUDA.Const(bcz)
    bhx_c = CUDA.Const(bhx); bhy_c = CUDA.Const(bhy); bhz_c = CUDA.Const(bhz)
    @inbounds begin
        c == Int32(1) && (counts[CL_NE] = Int32(0))
        if c <= nc
            idx = (c - Int32(1)) * Int32(2) + Int32(1)
            _stg_v4f32!(bb_lo, idx, (bcx_c[c], bcy_c[c], bcz_c[c], bhx_c[c]))
            _stg_v4f32!(bb_lo, idx + Int32(1), (bhy_c[c], bhz_c[c], 0.0f0, 0.0f0))
        end
        if c <= nsmax
            sbcx_c = CUDA.Const(sbcx); sbcy_c = CUDA.Const(sbcy); sbcz_c = CUDA.Const(sbcz)
            sbhx_c = CUDA.Const(sbhx); sbhy_c = CUDA.Const(sbhy); sbhz_c = CUDA.Const(sbhz)
            idx = (c - Int32(1)) * Int32(2) + Int32(1)
            _stg_v4f32!(bb_hi, idx, (sbcx_c[c], sbcy_c[c], sbcz_c[c], sbhx_c[c]))
            _stg_v4f32!(bb_hi, idx + Int32(1), (sbhy_c[c], sbhz_c[c], 0.0f0, 0.0f0))
        end
    end
    return
end

@inline function _cj_bb_hit(cj::Int32, ci::Int32, i_ok::Bool,
                            ix::T, iy::T, iz::T, hix::T, hiy::T, hiz::T,
                            bb_lo, bcx_c, bcy_c, bcz_c, bhx_c, bhy_c, bhz_c,
                            hx::T, hy::T, hz::T, Lx::T, Ly::T, Lz::T, rl2::T,
                            ::Val{PACKED}) where {T,PACKED}
    @inbounds if PACKED
        v1 = _ldg_v4f32(bb_lo, (cj - Int32(1)) * Int32(2) + Int32(1))
        if i_ok && !isnan(v1[1]) && (cj >= ci)
            v2 = _ldg_v4f32(bb_lo, (cj - Int32(1)) * Int32(2) + Int32(2))
            return _bbgap2_h(ix, iy, iz, hix, hiy, hiz,
                             v1[1], v1[2], v1[3], v1[4], v2[1], v2[2],
                             hx, hy, hz, Lx, Ly, Lz) < rl2
        end
        return false
    else
        jx = bcx_c[cj]
        if i_ok && !isnan(jx) && (cj >= ci)
            return _bbgap2_h(ix, iy, iz, hix, hiy, hiz,
                             jx, bcy_c[cj], bcz_c[cj], bhx_c[cj], bhy_c[cj], bhz_c[cj],
                             hx, hy, hz, Lx, Ly, Lz) < rl2
        end
        return false
    end
end

# Single-pass 128-thread (4-warp) block-per-super-cluster outer search + in-SMEM bitonic sort.
# Writes sorted segments (n <= 1024) into scratch `cjw` via relaxed atomic offset `counts[CL_NE]`,
# storing (n, off) in (cntc[S], sciw[S]). Any rare super-cluster with n > 1024 sets sciw[S] = -1
# and is filled directly into `cjo` by `_scatter_cjw_to_cjo_kernel!`. Overflow (off + n > necap)
# skips global writes safely and is latched by `_scan_scio_1block_kernel!`.
function _search_sort_1pass_kernel!(cntc, sciw, cjw, counts, sc_col, col_sc_off,
                                    ncx::Int32, ncy::Int32, mx::Int32, my::Int32,
                                    bcx, bcy, bcz, bhx, bhy, bhz,
                                    sbcx, sbcy, sbcz, sbhx, sbhy, sbhz,
                                    bb_lo, bb_hi,
                                    box::Union{NTuple{3,T},AbstractVector{T}}, rl2::T,
                                    necap::Int32, vpack::Val{PACKED}) where {T,PACKED}
    S = blockIdx().x
    tid = threadIdx().x - Int32(1)
    wid = tid >> Int32(5)
    lane = tid & Int32(31)

    @inbounds begin
        if S > counts[CL_NS] || counts[CL_ERR] != Int32(0)
            if tid == Int32(0) && S <= length(cntc)
                cntc[S] = Int32(0)
                sciw[S] = Int32(0)
            end
            return
        end
    end

    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    hx = T(0.5) * Lx; hy = T(0.5) * Ly; hz = T(0.5) * Lz

    si_bb  = CuStaticSharedArray(NTuple{6,T}, CLUSTER)
    sh_s2  = CuStaticSharedArray(Int32, 512)
    sh_ent = CuStaticSharedArray(UInt32, 1024)
    sh_cnt = CuStaticSharedArray(Int32, 6) # [1] = ns2 / off, [2] = nent, [3..6] = warp counts

    bcx_c = CUDA.Const(bcx); bcy_c = CUDA.Const(bcy); bcz_c = CUDA.Const(bcz)
    bhx_c = CUDA.Const(bhx); bhy_c = CUDA.Const(bhy); bhz_c = CUDA.Const(bhz)
    sbcx_c = CUDA.Const(sbcx); sbcy_c = CUDA.Const(sbcy); sbcz_c = CUDA.Const(sbcz)
    sbhx_c = CUDA.Const(sbhx); sbhy_c = CUDA.Const(sbhy); sbhz_c = CUDA.Const(sbhz)
    sc_col_c = CUDA.Const(sc_col); col_sc_off_c = CUDA.Const(col_sc_off)

    ci0 = (S - Int32(1)) * Int32(CLUSTER)
    @inbounds begin
        if tid < Int32(CLUSTER)
            ci = ci0 + tid + Int32(1)
            if PACKED
                v1 = _ldg_v4f32(bb_lo, (ci - Int32(1)) * Int32(2) + Int32(1))
                v2 = _ldg_v4f32(bb_lo, (ci - Int32(1)) * Int32(2) + Int32(2))
                si_bb[tid + Int32(1)] = (v1[1], v1[2], v1[3], v1[4], v2[1], v2[2])
            else
                si_bb[tid + Int32(1)] = (bcx_c[ci], bcy_c[ci], bcz_c[ci], bhx_c[ci], bhy_c[ci], bhz_c[ci])
            end
        end
        if tid < Int32(2)
            sh_cnt[tid + Int32(1)] = Int32(0)
        end
        c = sc_col_c[S]
        if PACKED
            sv1 = _ldg_v4f32(bb_hi, (S - Int32(1)) * Int32(2) + Int32(1))
            sv2 = _ldg_v4f32(bb_hi, (S - Int32(1)) * Int32(2) + Int32(2))
            s1x = sv1[1]; s1y = sv1[2]; s1z = sv1[3]; h1x = sv1[4]; h1y = sv2[1]; h1z = sv2[2]
        else
            s1x = sbcx_c[S]; s1y = sbcy_c[S]; s1z = sbcz_c[S]
            h1x = sbhx_c[S]; h1y = sbhy_c[S]; h1z = sbhz_c[S]
        end
    end
    sync_threads()

    cx = c % ncx; cy = c ÷ ncx
    nxr = min(Int32(2) * mx + Int32(1), ncx)
    nyr = min(Int32(2) * my + Int32(1), ncy)
    ncol_s = nxr * nyr
    x0 = nxr == ncx ? Int32(0) : cx - mx
    y0 = nyr == ncy ? Int32(0) : cy - my
    lmask = (UInt32(1) << lane) - UInt32(1)

    # Phase 1: 4 warps collect surviving S2 super-clusters across all neighbor columns
    @inbounds begin
        k = wid
        while k < ncol_s
            dy = k ÷ nxr; dx = k % nxr
            cc = mod(x0 + dx, ncx) + ncx * mod(y0 + dy, ncy) + Int32(1)
            lo = col_sc_off_c[cc] + Int32(1); hi = col_sc_off_c[cc + Int32(1)]
            base = lo
            while base <= hi
                S2 = base + lane
                ok = (S2 <= hi) && (S2 >= S)
                if ok
                    if PACKED
                        sv1 = _ldg_v4f32(bb_hi, (S2 - Int32(1)) * Int32(2) + Int32(1))
                        sv2 = _ldg_v4f32(bb_hi, (S2 - Int32(1)) * Int32(2) + Int32(2))
                        ok = _bbgap2_h(s1x, s1y, s1z, h1x, h1y, h1z,
                                       sv1[1], sv1[2], sv1[3], sv1[4], sv2[1], sv2[2],
                                       hx, hy, hz, Lx, Ly, Lz) < rl2
                    else
                        ok = _bbgap2_h(s1x, s1y, s1z, h1x, h1y, h1z,
                                       sbcx_c[S2], sbcy_c[S2], sbcz_c[S2],
                                       sbhx_c[S2], sbhy_c[S2], sbhz_c[S2],
                                       hx, hy, hz, Lx, Ly, Lz) < rl2
                    end
                end
                bal = vote_ballot_sync(0xffffffff, ok)
                if bal != UInt32(0)
                    leader = Int32(trailing_zeros(bal))
                    pos0 = Int32(0)
                    if lane == leader
                        pos0 = _fetch_add_blk!(pointer(sh_cnt, 1), Int32(count_ones(bal)))
                    end
                    pos0 = shfl_sync(0xffffffff, pos0, leader + Int32(1))
                    if ok
                        pos = pos0 + Int32(count_ones(bal & lmask))
                        pos < Int32(512) && (sh_s2[pos + Int32(1)] = S2)
                    end
                end
                base += Int32(32)
            end
            k += Int32(4)
        end
    end
    sync_threads()

    @inbounds ns2 = sh_cnt[1]
    if ns2 == Int32(0)
        if tid == Int32(0)
            @inbounds (cntc[S] = Int32(0); sciw[S] = Int32(0))
        end
        return
    end

    # Phase 2: 128 threads = 16 cj groups x 8 ci lanes (100% SIMD, ci bbox in registers!)
    kk0 = tid & Int32(7)
    g = tid >> Int32(3)
    g_in_warp = g & Int32(3)
    ci = ci0 + kk0 + Int32(1)
    @inbounds ix, iy, iz, hix, hiy, hiz = si_bb[kk0 + Int32(1)]
    i_ok = !isnan(ix)

    # Fast path (ns2 <= 128 -> <= 256 cj/warp): sort sh_s2[1..ns2] in 1 warp (0 sync_threads),
    # then partition sorted S2 slices across 4 warps -> lock-free ordered sh_ent, ZERO 1024-sort!
    @inbounds if ns2 <= Int32(128)
        if wid == Int32(0) && ns2 > Int32(1)
            P = Int32(1)
            while P < ns2
                P <<= Int32(1)
            end
            k_p = lane + Int32(1)
            while k_p <= P
                k_p > ns2 && (sh_s2[k_p] = typemax(Int32))
                k_p += Int32(32)
            end
            sync_warp()
            halfP = P >> Int32(1)
            sz = Int32(2)
            while sz <= P
                st = sz >> Int32(1)
                while st > Int32(0)
                    idx = lane
                    while idx < halfP
                        k0 = (idx << Int32(1)) - (idx & (st - Int32(1)))
                        l0 = k0 + st
                        a = sh_s2[k0 + Int32(1)]; b = sh_s2[l0 + Int32(1)]
                        up = (k0 & sz) == Int32(0)
                        if (a > b) == up
                            sh_s2[k0 + Int32(1)] = b; sh_s2[l0 + Int32(1)] = a
                        end
                        idx += Int32(32)
                    end
                    sync_warp()
                    st >>= Int32(1)
                end
                sz <<= Int32(1)
            end
        end
        sync_threads()

        slice = (ns2 + Int32(3)) >> Int32(2)
        s_lo = wid * slice; s_hi = min(ns2, s_lo + slice)
        w_off = wid << Int32(8)
        n_w = Int32(0)
        c_end = s_hi << Int32(3)
        base_c = s_lo << Int32(3)
        while base_c < c_end
            idx = base_c + g_in_warp
            S2 = sh_s2[(idx >> Int32(3)) + Int32(1)]
            cj = (S2 - Int32(1)) * Int32(CLUSTER) + (idx & Int32(7)) + Int32(1)
            hit = _cj_bb_hit(cj, ci, i_ok, ix, iy, iz, hix, hiy, hiz,
                             bb_lo, bcx_c, bcy_c, bcz_c, bhx_c, bhy_c, bhz_c,
                             hx, hy, hz, Lx, Ly, Lz, rl2, vpack)
            bal = vote_ballot_sync(0xffffffff, hit)
            m = (bal >> (g_in_warp << Int32(3))) & UInt32(0xff)
            emit = (kk0 == Int32(0)) && (m != UInt32(0))
            ebal = vote_ballot_sync(0xffffffff, emit)
            if ebal != UInt32(0)
                if emit
                    pos = n_w + Int32(count_ones(ebal & lmask))
                    sh_ent[w_off + pos + Int32(1)] = (UInt32(cj - Int32(1)) << Int32(9)) | m
                end
                n_w += Int32(count_ones(ebal))
            end
            base_c += Int32(4)
        end
        lane == Int32(0) && (sh_cnt[Int32(3) + wid] = n_w)
        sync_threads()

        n0 = sh_cnt[3]; n1 = sh_cnt[4]; n2 = sh_cnt[5]; n3 = sh_cnt[6]
        n = n0 + n1 + n2 + n3
        if n == Int32(0)
            tid == Int32(0) && (cntc[S] = Int32(0); sciw[S] = Int32(0))
            return
        end
        if tid == Int32(0)
            off = _fetch_add!(pointer(counts, CL_NE), n)
            cntc[S] = n; sciw[S] = off; sh_cnt[1] = off
        end
        sync_threads()
        off = sh_cnt[1]
        if off + n <= necap
            my_pref = wid == Int32(0) ? Int32(0) :
                      wid == Int32(1) ? n0 :
                      wid == Int32(2) ? (n0 + n1) : (n0 + n1 + n2)
            k_w = lane + Int32(1)
            while k_w <= n_w
                cjw[off + my_pref + k_w] = sh_ent[w_off + k_w]
                k_w += Int32(32)
            end
        end
        return
    end

    @inbounds if ns2 <= Int32(512)
        total_cj = ns2 << Int32(3)
        idx = g
        while idx < total_cj
            S2 = sh_s2[(idx >> Int32(3)) + Int32(1)]
            cj = (S2 - Int32(1)) * Int32(CLUSTER) + (idx & Int32(7)) + Int32(1)
            hit = _cj_bb_hit(cj, ci, i_ok, ix, iy, iz, hix, hiy, hiz,
                             bb_lo, bcx_c, bcy_c, bcz_c, bhx_c, bhy_c, bhz_c,
                             hx, hy, hz, Lx, Ly, Lz, rl2, vpack)
            bal = vote_ballot_sync(0xffffffff, hit)
            m = (bal >> (g_in_warp << Int32(3))) & UInt32(0xff)
            emit = (kk0 == Int32(0)) && (m != UInt32(0))
            ebal = vote_ballot_sync(0xffffffff, emit)
            if ebal != UInt32(0)
                leader = Int32(trailing_zeros(ebal))
                pos0 = Int32(0)
                if lane == leader
                    pos0 = _fetch_add_blk!(pointer(sh_cnt, 2), Int32(count_ones(ebal)))
                end
                pos0 = shfl_sync(0xffffffff, pos0, leader + Int32(1))
                if emit
                    pos = pos0 + Int32(count_ones(ebal & lmask))
                    pos < Int32(1024) && (sh_ent[pos + Int32(1)] = (UInt32(cj - Int32(1)) << Int32(9)) | m)
                end
            end
            idx += Int32(16)
        end
    else
        # Extreme synthetic fallback (>512 surviving S2 super-clusters for one S)
        for k in Int32(0):(ncol_s - Int32(1))
            dy = k ÷ nxr; dx = k % nxr
            cc = mod(x0 + dx, ncx) + ncx * mod(y0 + dy, ncy) + Int32(1)
            lo = col_sc_off_c[cc] + Int32(1); hi = col_sc_off_c[cc + Int32(1)]
            for S2 in max(lo, S):hi
                if _bbgap2_h(s1x, s1y, s1z, h1x, h1y, h1z,
                             sbcx_c[S2], sbcy_c[S2], sbcz_c[S2],
                             sbhx_c[S2], sbhy_c[S2], sbhz_c[S2],
                             hx, hy, hz, Lx, Ly, Lz) < rl2
                    if g < Int32(CLUSTER)
                        cj = (S2 - Int32(1)) * Int32(CLUSTER) + g + Int32(1)
                        hit = _cj_bb_hit(cj, ci, i_ok, ix, iy, iz, hix, hiy, hiz,
                                         bb_lo, bcx_c, bcy_c, bcz_c, bhx_c, bhy_c, bhz_c,
                                         hx, hy, hz, Lx, Ly, Lz, rl2, Val(false))
                    else
                        cj = Int32(1); hit = false
                    end
                    bal = vote_ballot_sync(0xffffffff, hit)
                    m = (bal >> (g_in_warp << Int32(3))) & UInt32(0xff)
                    emit = (g < Int32(CLUSTER)) && (kk0 == Int32(0)) && (m != UInt32(0))
                    ebal = vote_ballot_sync(0xffffffff, emit)
                    if ebal != UInt32(0)
                        leader = Int32(trailing_zeros(ebal))
                        pos0 = Int32(0)
                        if lane == leader
                            pos0 = _fetch_add_blk!(pointer(sh_cnt, 2), Int32(count_ones(ebal)))
                        end
                        pos0 = shfl_sync(0xffffffff, pos0, leader + Int32(1))
                        if emit
                            pos = pos0 + Int32(count_ones(ebal & lmask))
                            pos < Int32(1024) && (sh_ent[pos + Int32(1)] = (UInt32(cj - Int32(1)) << Int32(9)) | m)
                        end
                    end
                end
            end
        end
    end
    sync_threads()

    @inbounds n = sh_cnt[2]
    if n == Int32(0)
        tid == Int32(0) && (@inbounds (cntc[S] = Int32(0); sciw[S] = Int32(0)))
        return
    end
    if n > Int32(1024)
        tid == Int32(0) && (@inbounds (cntc[S] = n; sciw[S] = Int32(-1); counts[CL_UNSORTED] = Int32(1)))
        return
    end

    # Phase 3: 100%-active in-SMEM bitonic sort + atomic claim into scratch `cjw`
    @inbounds begin
        if n > Int32(1)
            P = Int32(1)
            while P < n
                P <<= Int32(1)
            end
            k = tid + Int32(1)
            while k <= P
                k > n && (sh_ent[k] = typemax(UInt32))
                k += Int32(128)
            end
            sync_threads()
            halfP = P >> Int32(1)
            size = Int32(2)
            while size <= P
                stride = size >> Int32(1)
                while stride > Int32(0)
                    idx = tid
                    while idx < halfP
                        k0 = (idx << Int32(1)) - (idx & (stride - Int32(1)))
                        l0 = k0 + stride
                        a = sh_ent[k0 + Int32(1)]; b = sh_ent[l0 + Int32(1)]
                        up = (k0 & size) == Int32(0)
                        if (a > b) == up
                            sh_ent[k0 + Int32(1)] = b; sh_ent[l0 + Int32(1)] = a
                        end
                        idx += Int32(128)
                    end
                    sync_threads()
                    stride >>= Int32(1)
                end
                size <<= Int32(1)
            end
        end
        if tid == Int32(0)
            off = _fetch_add!(pointer(counts, CL_NE), n)
            cntc[S] = n; sciw[S] = off; sh_cnt[1] = off
        end
        sync_threads()
        off = sh_cnt[1]
        if off + n <= necap
            k = tid + Int32(1)
            while k <= n
                cjw[off + k] = sh_ent[k]
                k += Int32(128)
            end
        end
    end
    return
end

# Coalesced scatter-copy of sorted `cjw` segments into CSR `cjo` + zero `xido`.
# Handles any extreme synthetic block with `sciw[S] < 0` (`n > 1024`) via direct fill.
function _scatter_cjw_to_cjo_kernel!(cjo, xido, scio, sciw, cjw, counts, sc_col, col_sc_off,
                                     ncx::Int32, ncy::Int32, mx::Int32, my::Int32,
                                     bcx, bcy, bcz, bhx, bhy, bhz,
                                     sbcx, sbcy, sbcz, sbhx, sbhy, sbhz,
                                     box::Union{NTuple{3,T},AbstractVector{T}}, rl2::T) where {T}
    S = blockIdx().x
    tid = threadIdx().x - Int32(1)
    counts_c = CUDA.Const(counts)
    @inbounds (S > counts_c[CL_NS] || counts_c[CL_ERR] != Int32(0)) && return
    scio_c = CUDA.Const(scio); sciw_c = CUDA.Const(sciw); cjw_c = CUDA.Const(cjw)
    @inbounds begin
        e0 = scio_c[S]
        n = scio_c[S + Int32(1)] - e0
        n == Int32(0) && return
        off = sciw_c[S]
        if off >= Int32(0)
            k = tid + Int32(1)
            while k <= n
                cjo[e0 + k] = cjw_c[off + k]
                xido[e0 + k] = Int32(0)
                k += Int32(128)
            end
            return
        end
    end
    # Rare fallback: n > 1024 for this super-cluster -> direct fill into cjo[e0+1..e0+n]
    lane = tid & Int32(31); kk0 = tid & Int32(7); g = tid >> Int32(3); g_in_warp = g & Int32(3)
    sh_pos = CuStaticSharedArray(Int32, 1)
    tid == Int32(0) && (@inbounds sh_pos[1] = Int32(0))
    sync_threads()
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    hx = T(0.5) * Lx; hy = T(0.5) * Ly; hz = T(0.5) * Lz
    bcx_c = CUDA.Const(bcx); bcy_c = CUDA.Const(bcy); bcz_c = CUDA.Const(bcz)
    bhx_c = CUDA.Const(bhx); bhy_c = CUDA.Const(bhy); bhz_c = CUDA.Const(bhz)
    sbcx_c = CUDA.Const(sbcx); sbcy_c = CUDA.Const(sbcy); sbcz_c = CUDA.Const(sbcz)
    sbhx_c = CUDA.Const(sbhx); sbhy_c = CUDA.Const(sbhy); sbhz_c = CUDA.Const(sbhz)
    sc_col_c = CUDA.Const(sc_col); col_sc_off_c = CUDA.Const(col_sc_off)
    ci0 = (S - Int32(1)) * Int32(CLUSTER); ci = ci0 + kk0 + Int32(1)
    @inbounds begin
        ix = bcx_c[ci]; iy = bcy_c[ci]; iz = bcz_c[ci]
        hix = bhx_c[ci]; hiy = bhy_c[ci]; hiz = bhz_c[ci]
        i_ok = !isnan(ix)
        c = sc_col_c[S]
        s1x = sbcx_c[S]; s1y = sbcy_c[S]; s1z = sbcz_c[S]
        h1x = sbhx_c[S]; h1y = sbhy_c[S]; h1z = sbhz_c[S]
        cx = c % ncx; cy = c ÷ ncx
        nxr = min(Int32(2) * mx + Int32(1), ncx); nyr = min(Int32(2) * my + Int32(1), ncy)
        x0 = nxr == ncx ? Int32(0) : cx - mx; y0 = nyr == ncy ? Int32(0) : cy - my
        lmask = (UInt32(1) << lane) - UInt32(1)
        for k in Int32(0):(nxr * nyr - Int32(1))
            dy = k ÷ nxr; dx = k % nxr
            cc = mod(x0 + dx, ncx) + ncx * mod(y0 + dy, ncy) + Int32(1)
            lo = col_sc_off_c[cc] + Int32(1); hi = col_sc_off_c[cc + Int32(1)]
            for S2 in max(lo, S):hi
                if _bbgap2_h(s1x, s1y, s1z, h1x, h1y, h1z,
                             sbcx_c[S2], sbcy_c[S2], sbcz_c[S2],
                             sbhx_c[S2], sbhy_c[S2], sbhz_c[S2],
                             hx, hy, hz, Lx, Ly, Lz) < rl2
                    if g < Int32(CLUSTER)
                        cj = (S2 - Int32(1)) * Int32(CLUSTER) + g + Int32(1)
                        hit = _cj_bb_hit(cj, ci, i_ok, ix, iy, iz, hix, hiy, hiz,
                                         bcx_c, bcx_c, bcy_c, bcz_c, bhx_c, bhy_c, bhz_c,
                                         hx, hy, hz, Lx, Ly, Lz, rl2, Val(false))
                    else
                        cj = Int32(1); hit = false
                    end
                    bal = vote_ballot_sync(0xffffffff, hit)
                    m = (bal >> (g_in_warp << Int32(3))) & UInt32(0xff)
                    emit = (g < Int32(CLUSTER)) && (kk0 == Int32(0)) && (m != UInt32(0))
                    ebal = vote_ballot_sync(0xffffffff, emit)
                    if ebal != UInt32(0)
                        leader = Int32(trailing_zeros(ebal))
                        pos0 = Int32(0)
                        if lane == leader
                            pos0 = _fetch_add_blk!(pointer(sh_pos, 1), Int32(count_ones(ebal)))
                        end
                        pos0 = shfl_sync(0xffffffff, pos0, leader + Int32(1))
                        if emit
                            pos = pos0 + Int32(count_ones(ebal & lmask))
                            cjo[e0 + pos + Int32(1)] = (UInt32(cj - Int32(1)) << Int32(9)) | m
                            xido[e0 + pos + Int32(1)] = Int32(0)
                        end
                    end
                end
            end
        end
    end
    return
end

# 1-block exclusive scan of `cntc[1..nsmax]` -> `scio[1..nsmax+1]` with capacity check + CL_NX zero.
function _scan_scio_1block_kernel!(scio, cntc, counts, nsmax::Int32, necap::Int32)
    t = threadIdx().x - Int32(1)
    lane = t & Int32(31)
    wid = t >> Int32(5)
    wtot = CuStaticSharedArray(Int32, 16)
    cntc_c = CUDA.Const(cntc)
    @inbounds begin
        ns_live = counts[CL_ERR] == Int32(0) ? counts[CL_NS] : Int32(0)
        if t == Int32(0)
            scio[1] = Int32(0)
            counts[CL_NX] = Int32(0)
        end
        carry = Int32(0)
        ping = Int32(0)
        base = Int32(0)
        while base < nsmax
            i0 = base + (t << Int32(2)) + Int32(1)
            a0 = i0 <= ns_live ? cntc_c[i0] : Int32(0)
            a1 = (i0 + Int32(1)) <= ns_live ? cntc_c[i0 + Int32(1)] : Int32(0)
            a2 = (i0 + Int32(2)) <= ns_live ? cntc_c[i0 + Int32(2)] : Int32(0)
            a3 = (i0 + Int32(3)) <= ns_live ? cntc_c[i0 + Int32(3)] : Int32(0)
            p0 = a0; p1 = p0 + a1; p2 = p1 + a2; p3 = p2 + a3
            x = p3
            for off in (1, 2, 4, 8, 16)
                y = shfl_up_sync(0xffffffff, x, off)
                lane >= Int32(off) && (x += y)
            end
            ewarp = x - p3
            wbase = ping * Int32(8)
            lane == Int32(31) && (wtot[wbase + wid + Int32(1)] = x)
            sync_threads()
            if wid == Int32(0)
                w = lane < Int32(8) ? wtot[wbase + lane + Int32(1)] : Int32(0)
                for off in (1, 2, 4)
                    y = shfl_up_sync(0xffffffff, w, off)
                    lane >= Int32(off) && (w += y)
                end
                lane < Int32(8) && (wtot[wbase + lane + Int32(1)] = w)
            end
            sync_threads()
            pref = carry + (wid > Int32(0) ? wtot[wbase + wid] : Int32(0)) + ewarp
            i0 <= nsmax && (scio[i0 + Int32(1)] = pref + p0)
            (i0 + Int32(1)) <= nsmax && (scio[i0 + Int32(2)] = pref + p1)
            (i0 + Int32(2)) <= nsmax && (scio[i0 + Int32(3)] = pref + p2)
            (i0 + Int32(3)) <= nsmax && (scio[i0 + Int32(4)] = pref + p3)
            carry += wtot[wbase + Int32(8)]
            ping = Int32(1) - ping
            base += Int32(1024)
        end
        if t == Int32(0)
            counts[CL_NE] = carry
            if carry > necap && counts[CL_ERR] == Int32(0)
                counts[CL_ERR] = CL_ERR_CAPACITY
                counts[CL_REQ] = carry
            end
        end
    end
    return
end

# General fallback for NSmax > 16384: sets scio from scanned `incl` + capacity check + CL_NX zero.
function _entry_offsets_from_sc_kernel!(scio, incl, counts, necap::Int32)
    S = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    S > length(incl) && return
    @inbounds begin
        if S == Int32(1)
            scio[1] = Int32(0)
            counts[CL_NX] = Int32(0)
        end
        scio[S + Int32(1)] = incl[S]
        if S == length(incl)
            ne = incl[S]
            counts[CL_NE] = ne
            if ne > necap && counts[CL_ERR] == Int32(0)
                counts[CL_ERR] = CL_ERR_CAPACITY
                counts[CL_REQ] = ne
            end
        end
    end
    return
end

# ---------- build! launchers ----------

function _build_search_excl_cjf!(L::ClusterPairList{T}, rx, ry, rz, exo, exj, exs, exlj,
                                 disp::Bool, coul::Bool, safe_pad::T) where {T}
    N = L.N; g = L.geom; c = L.counts
    th, bl = _launch1(N)
    rl2 = L.rlist^2
    packed = (T === Float32)
    if packed
        nc = Int32(CLUSTER * L.NSmax)
        tp, bp = _launch1(nc)
        @cuda threads=tp blocks=bp _pack_bbox_f32_kernel!(L.bb_lo, L.bb_hi, c,
                                                          L.bcx, L.bcy, L.bcz, L.bhx, L.bhy, L.bhz,
                                                          L.sbcx, L.sbcy, L.sbcz, L.sbhx, L.sbhy, L.sbhz,
                                                          nc, Int32(L.NSmax))
    else
        @cuda threads=1 blocks=1 _fill_kernel!(view(c, CL_NE:CL_NE), Int32(0))
    end
    bargs = (c, L.sc_col, L.col_sc_off, L.ncx, L.ncy, L.mx, L.my,
             L.bcx, L.bcy, L.bcz, L.bhx, L.bhy, L.bhz,
             L.sbcx, L.sbcy, L.sbcz, L.sbhx, L.sbhy, L.sbhz)
    @cuda threads=128 blocks=L.NSmax _search_sort_1pass_kernel!(L.cntc, L.sciw, L.cjw, bargs...,
                                                                L.bb_lo, L.bb_hi, g, rl2,
                                                                Int32(L.necap), Val(packed))
    if L.NSmax <= 16384
        @cuda threads=256 blocks=1 _scan_scio_1block_kernel!(L.scio, L.cntc, c, Int32(L.NSmax), Int32(L.necap))
    else
        incl = scan!(L.scan_sc, L.cntc)
        t6, b6 = _launch1(L.NSmax)
        @cuda threads=t6 blocks=b6 _entry_offsets_from_sc_kernel!(L.scio, incl, c, Int32(L.necap))
    end
    @cuda threads=128 blocks=L.NSmax _scatter_cjw_to_cjo_kernel!(L.cjo, L.xido, L.scio, L.sciw, L.cjw,
                                                                 bargs..., g, rl2)
    hasex = exo !== nothing && L.npmax > 0 && length(exj) > 0
    if hasex
        haslj = exlj !== nothing
        exlj_arg = haslj ? exlj : exs
        M = length(exj)
        tx, bx = _launch1(M)
        tm, bm = _launch1(CLUSTER * L.nexcap)
        @cuda threads=tx blocks=bx _excl_pass1_edge_kernel!(L.xido, c,
                                                            exo, exj, L.slot_of, L.scio, L.cjo)
        @cuda threads=tm blocks=bm _zero_allocated_masks_kernel!(L.masks, c)
        @cuda threads=tx blocks=bx _excl_pass2_edge_kernel!(L.masks, L.xido, c, L.pi, L.pj, L.pc,
                                                            L.lji, L.ljj, L.ljs, L.ljin,
                                                            exo, exj, exs, exlj_arg,
                                                            L.slot_of, L.scio, L.cjo,
                                                            Val(haslj), Val(disp), Val(coul))
    end
    @cuda threads=128 blocks=cld(L.NSmax, 4) _build_cjf_fast_kernel!(L.cjf, L.m8f, L.cjo, c, L.xido, L.scio,
                                                                     L.bcx, L.bcy, L.bcz, L.bhx, L.bhy, L.bhz,
                                                                     L.sbcx, L.sbcy, L.sbcz, L.sbhx, L.sbhy, L.sbhz,
                                                                     L.bb_lo, L.bb_hi,
                                                                     g, L.rlist, safe_pad, Val(hasex), Val(packed))
    L.prune_pending = true
    @cuda threads=th blocks=bl _copy3_kernel!(L.rx0, L.ry0, L.rz0, rx, ry, rz)
    return nothing
end

"""
    build!(list, rx, ry, rz; exo, exj, exs)

Cluster the particles, search cluster pairs within the list radius, map the
exception CSR rows (storage indices) to bit masks, write the full-list masks
and record the reference coordinates. Device work only, at the geometry of
the last [`setup!`](@ref); an outer-list overflow latches `counts[CL_ERR]`.
"""
function build!(L::ClusterPairList{T}, rx, ry, rz; exo=nothing, exj=nothing, exs=nothing,
                exlj=nothing, disp::Bool=false, coul::Bool=true, safe_pad::T=T(2.5) * L.rlist) where {T}
    g = L.geom   # device box
    c = L.counts
    _build_bin_and_cols!(L, rx, ry, rz)
    kfill!(L.perm, Int32(0))
    @cuda threads=SUPER blocks=L.NSmax _cluster_assign_kernel!(L.perm, L.slot_of, L.border, L.sc_first, L.sc_n, c,
                                                               rx, ry, rz, g)
    ts, bs = _launch1(L.nslot)
    @cuda threads=ts blocks=bs _occupancy_kernel!(L.occ, L.perm)
    rank = scan!(L.scan_slot, L.occ)
    @cuda threads=ts blocks=bs _order_kernel!(L.order, L.perm, rank)
    d = L.dummy
    @cuda threads=ts blocks=bs _pack_kernel!(L.xs, L.ys, L.zs, L.posq, L.bcx_f, L.bcy_f, L.bcz_f,
                                             L.qs, L.ts, L.s6, L.s12, L.perm,
                                             rx, ry, rz, d, L.ones, d, d, g, Val(false), Val(false),
                                             Val(true), Val(false), Val(false), Val(false))
    t4, b4 = _launch1(CLUSTER * L.NSmax)
    @cuda threads=t4 blocks=b4 _bbox_kernel!(L.bcx, L.bcy, L.bcz, L.bhx, L.bhy, L.bhz,
                                             L.bcx_f, L.bcy_f, L.bcz_f, L.xs, L.ys, L.zs, g)
    t5, b5 = _launch1(L.NSmax, 128)
    @cuda threads=t5 blocks=b5 _super_bbox_kernel!(L.sbcx, L.sbcy, L.sbcz, L.sbhx, L.sbhy, L.sbhz,
                                                   L.bcx, L.bcy, L.bcz, L.bhx, L.bhy, L.bhz)
    _build_search_excl_cjf!(L, rx, ry, rz, exo, exj, exs, exlj, disp, coul, safe_pad)
    return L
end
