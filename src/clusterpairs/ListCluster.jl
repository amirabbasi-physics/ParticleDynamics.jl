# =========================
#   Cluster-pair list: spatial binning, super-cluster layout, clustering & bounding boxes
# =========================
# Particles are ordered by (x–y column, z bin) with a counting sort; z bins
# hold ~4 particles, so cutting a column into super-clusters of 64 in this
# order gives z-slabs whose boundaries are fuzzy by at most one bin.

function _zero_bcnt_and_err_kernel!(bcnt, counts)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    @inbounds begin
        if i == Int32(1)
            counts[CL_ERR] = Int32(0)
            counts[CL_NP] = Int32(0)
            counts[CL_NLJ] = Int32(0)
            counts[CL_UNSORTED] = Int32(0)
        end
        i <= length(bcnt) && (bcnt[i] = Int32(0))
    end
    return
end

# Fused column+z-bin key computation AND relaxed bin histogram (eliminates L.col and 2nd histogram).
function _column_key_hist_kernel!(bin, bcnt, counts, rx, ry, rz,
                                  box::Union{NTuple{3,T},AbstractVector{T}},
                                  ncx::Int32, ncy::Int32, nzb::Int32) where {T}
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(rx) && return
    rx_c = CUDA.Const(rx); ry_c = CUDA.Const(ry); rz_c = CUDA.Const(rz)
    @inbounds begin
        x = _build_wrap(rx_c[i], Lx); y = _build_wrap(ry_c[i], Ly); z = _build_wrap(rz_c[i], Lz)
        if !(isfinite(x) & isfinite(y) & isfinite(z))
            counts[CL_ERR] = CL_ERR_NONFINITE
            x = zero(T); y = zero(T); z = zero(T)
        end
        ox = T === Float32 ? T(0.5) * Lx : zero(T)
        oy = T === Float32 ? T(0.5) * Ly : zero(T)
        oz = T === Float32 ? T(0.5) * Lz : zero(T)
        cx = clamp(unsafe_trunc(Int32, (x + ox) / Lx * T(ncx)), Int32(0), ncx - Int32(1))
        cy = clamp(unsafe_trunc(Int32, (y + oy) / Ly * T(ncy)), Int32(0), ncy - Int32(1))
        cz = clamp(unsafe_trunc(Int32, (z + oz) / Lz * T(nzb)), Int32(0), nzb - Int32(1))
        b = (cx + ncx * cy) * nzb + cz
        bin[i] = b
        Definitions.@red bcnt[b + Int32(1)] += Int32(1)
    end
    return
end

function _bin_scatter_fast_kernel!(order, cursor, bin)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(bin) && return
    bin_c = CUDA.Const(bin)
    @inbounds begin
        p = _fetch_add!(pointer(cursor, bin_c[i] + Int32(1)), Int32(1))
        order[p + Int32(1)] = Int32(i)
    end
    return
end

# Fused 1-block column counts, super-cluster offsets, and super-cluster metadata from `bin_incl`
# (for `ncol <= 1024`, replacing 9 launches + the slow column histogram).
function _cols_to_super_1block_kernel!(colstart, cnt, nsc, col_sc_off, sc_first, sc_n, sc_col,
                                       counts, bin_incl, ncol::Int32, nzb::Int32)
    t = threadIdx().x - Int32(1)
    lane = t & Int32(31)
    wid = t >> Int32(5)
    wtot = CuStaticSharedArray(Int32, 16)
    bin_incl_c = CUDA.Const(bin_incl)
    carry = Int32(0)
    ping = Int32(0)
    @inbounds begin
        if t == Int32(0)
            col_sc_off[1] = Int32(0)
            counts[CL_NP] = Int32(0)
            counts[CL_NLJ] = Int32(0)
            counts[CL_UNSORTED] = Int32(0)
        end
        base = Int32(0)
        while base < ncol
            c = base + t + Int32(1)
            c0 = Int32(0); nc_c = Int32(0); ns_c = Int32(0)
            if c <= ncol
                c0 = c == Int32(1) ? Int32(0) : bin_incl_c[(c - Int32(1)) * nzb]
                c1 = bin_incl_c[c * nzb]
                nc_c = c1 - c0
                ns_c = cld(nc_c, Int32(SUPER))
                colstart[c] = c0
                cnt[c] = nc_c
                nsc[c] = ns_c
            end
            x = ns_c
            for off in (1, 2, 4, 8, 16)
                y = shfl_up_sync(0xffffffff, x, off)
                lane >= Int32(off) && (x += y)
            end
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
            woff = wid > Int32(0) ? wtot[wbase + wid] : Int32(0)
            incl_c = carry + woff + x
            if c <= ncol
                col_sc_off[c + Int32(1)] = incl_c
                s0 = incl_c - ns_c
                k = Int32(0)
                while k < ns_c
                    S = s0 + k + Int32(1)
                    sc_first[S] = c0 + k * Int32(SUPER)
                    sc_n[S] = min(Int32(SUPER), nc_c - k * Int32(SUPER))
                    sc_col[S] = c - Int32(1)
                    k += Int32(1)
                end
                c == ncol && (counts[CL_NS] = incl_c)
            end
            carry += wtot[wbase + Int32(8)]
            ping = Int32(1) - ping
            base += Int32(256)
        end
    end
    return
end

# General multi-block column extraction from `bin_incl` when `ncol > 1024`.
function _cols_extract_from_bin_kernel!(colstart, cnt, nsc, bin_incl, ncol::Int32, nzb::Int32)
    c = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    c > ncol && return
    bin_incl_c = CUDA.Const(bin_incl)
    @inbounds begin
        c0 = c == Int32(1) ? Int32(0) : bin_incl_c[(c - Int32(1)) * nzb]
        nc_c = bin_incl_c[c * nzb] - c0
        colstart[c] = c0
        cnt[c] = nc_c
        nsc[c] = cld(nc_c, Int32(SUPER))
    end
    return
end

# col_sc_off = [0; inclusive scan of super-clusters per column]; NS = its last entry
function _super_offsets_kernel!(col_sc_off, incl, counts)
    c = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    c > length(incl) && return
    @inbounds begin
        c == 1 && (col_sc_off[1] = Int32(0))
        col_sc_off[c + 1] = incl[c]
        if c == length(incl)
            counts[CL_NS] = incl[c]
            counts[CL_NP] = Int32(0); counts[CL_NLJ] = Int32(0); counts[CL_UNSORTED] = Int32(0)
        end
    end
    return
end

function _super_meta_kernel!(sc_first, sc_n, sc_col, colstart, cnt, col_sc_off)
    c = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    c > length(cnt) && return
    @inbounds begin
        n = cnt[c]
        s0 = col_sc_off[c]
        k = Int32(0)
        while k * Int32(SUPER) < n
            S = s0 + k + Int32(1)
            sc_first[S] = colstart[c] + k * Int32(SUPER)
            sc_n[S] = min(Int32(SUPER), n - k * Int32(SUPER))
            sc_col[S] = c - Int32(1)
            k += Int32(1)
        end
    end
    return
end

# One block of 64 threads per super-cluster: x halves, y halves, z halves.
function _cluster_assign_kernel!(perm, slot_of, order, sc_first, sc_n, counts, rx, ry, rz,
                                 box::Union{NTuple{3,T},AbstractVector{T}}) where {T}
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))   # tuple or device geometry
    S = blockIdx().x
    t = threadIdx().x - Int32(1)
    sx = CuStaticSharedArray(T, SUPER); sy = CuStaticSharedArray(T, SUPER); sz = CuStaticSharedArray(T, SUPER)
    shx = CuStaticSharedArray(Int32, SUPER); shy = CuStaticSharedArray(Int32, SUPER)
    @inbounds S > counts[CL_NS] && return
    @inbounds begin
        n = sc_n[S]
        i = Int32(0)
        if t < n
            i = Int32(order[sc_first[S] + t + Int32(1)])
            sx[t + 1] = _build_wrap(rx[i], Lx); sy[t + 1] = _build_wrap(ry[i], Ly); sz[t + 1] = _build_wrap(rz[i], Lz)
        end
        sync_threads()
        hx = Int32(0); hy = Int32(0)
        if t < n
            xt = sx[t + 1]; r = Int32(0)
            for u in Int32(0):(n - Int32(1))
                xu = sx[u + 1]
                r += ((xu < xt) | ((xu == xt) & (u < t))) ? Int32(1) : Int32(0)
            end
            hx = r >= (n + Int32(1)) >> 1 ? Int32(1) : Int32(0)
            shx[t + 1] = hx
        end
        sync_threads()
        if t < n
            m = Int32(0); r = Int32(0); yt = sy[t + 1]
            for u in Int32(0):(n - Int32(1))
                if shx[u + 1] == hx
                    m += Int32(1)
                    yu = sy[u + 1]
                    r += ((yu < yt) | ((yu == yt) & (u < t))) ? Int32(1) : Int32(0)
                end
            end
            hy = r >= (m + Int32(1)) >> 1 ? Int32(1) : Int32(0)
            shy[t + 1] = hy
        end
        sync_threads()
        if t < n
            m = Int32(0); r = Int32(0); zt = sz[t + 1]
            for u in Int32(0):(n - Int32(1))
                if (shx[u + 1] == hx) & (shy[u + 1] == hy)
                    m += Int32(1)
                    zu = sz[u + 1]
                    r += ((zu < zt) | ((zu == zt) & (u < t))) ? Int32(1) : Int32(0)
                end
            end
            m0 = (m + Int32(1)) >> 1
            hz = r >= m0 ? Int32(1) : Int32(0)
            pos = r - hz * m0
            slot = (S - Int32(1)) * Int32(SUPER) + (hx * Int32(4) + hy * Int32(2) + hz) * Int32(CLUSTER) + pos
            perm[slot + 1] = i
            slot_of[i] = slot
        end
    end
    return
end

# particles in slot order (mesh traversal): order[rank of occupied slot s] = perm[s]
function _occupancy_kernel!(occ, perm)
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    s > length(perm) && return
    @inbounds occ[s] = perm[s] != Int32(0) ? Int32(1) : Int32(0)
    return
end

function _order_kernel!(order, perm, rank)
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    s > length(perm) && return
    @inbounds begin
        i = perm[s]
        i != Int32(0) && (order[rank[s]] = i)
    end
    return
end

function _bbox_kernel!(bcx, bcy, bcz, bhx, bhy, bhz, bcx_f, bcy_f, bcz_f, xs, ys, zs,
                       box::Union{NTuple{3,T},AbstractVector{T}}) where {T}
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    c = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    c > length(bcx) && return
    @inbounds begin
        lx = T(Inf); ly = T(Inf); lz = T(Inf); ux = T(-Inf); uy = T(-Inf); uz = T(-Inf)
        for k in 1:CLUSTER
            s = (c - 1) * CLUSTER + k
            x = xs[s]
            if !isnan(x)
                y = ys[s]; z = zs[s]
                lx = min(lx, x); ux = max(ux, x); ly = min(ly, y); uy = max(uy, y); lz = min(lz, z); uz = max(uz, z)
            end
        end
        if lx == T(Inf)
            bcx[c] = T(NaN); bcy[c] = T(NaN); bcz[c] = T(NaN)
            bhx[c] = zero(T); bhy[c] = zero(T); bhz[c] = zero(T)
            bcx_f[c] = zero(T); bcy_f[c] = zero(T); bcz_f[c] = zero(T)
        else
            cx = T(0.5) * (lx + ux); cy = T(0.5) * (ly + uy); cz = T(0.5) * (lz + uz)
            hx = T(0.5) * (ux - lx); hy = T(0.5) * (uy - ly); hz = T(0.5) * (uz - lz)
            bcx[c] = cx; bcy[c] = cy; bcz[c] = cz
            bhx[c] = hx; bhy[c] = hy; bhz[c] = hz
            bcx_f[c] = hx < T(0.35) * Lx ? cx / Lx : zero(T)
            bcy_f[c] = hy < T(0.35) * Ly ? cy / Ly : zero(T)
            bcz_f[c] = hz < T(0.35) * Lz ? cz / Lz : zero(T)
        end
    end
    return
end

function _super_bbox_kernel!(sbcx, sbcy, sbcz, sbhx, sbhy, sbhz, bcx, bcy, bcz, bhx, bhy, bhz)
    S = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    S > length(sbcx) && return
    T = eltype(bcx)
    @inbounds begin
        lx = T(Inf); ly = T(Inf); lz = T(Inf); ux = T(-Inf); uy = T(-Inf); uz = T(-Inf)
        for k in 1:CLUSTER
            c = (S - 1) * CLUSTER + k
            x = bcx[c]
            if !isnan(x)
                lx = min(lx, x - bhx[c]); ux = max(ux, x + bhx[c])
                ly = min(ly, bcy[c] - bhy[c]); uy = max(uy, bcy[c] + bhy[c])
                lz = min(lz, bcz[c] - bhz[c]); uz = max(uz, bcz[c] + bhz[c])
            end
        end
        sbcx[S] = T(0.5) * (lx + ux); sbcy[S] = T(0.5) * (ly + uy); sbcz[S] = T(0.5) * (lz + uz)
        sbhx[S] = T(0.5) * (ux - lx); sbhy[S] = T(0.5) * (uy - ly); sbhz[S] = T(0.5) * (uz - lz)
    end
    return
end

function _build_bin_and_cols!(L::ClusterPairList{T}, rx, ry, rz) where {T}
    N = L.N; g = L.geom; c = L.counts
    th, bl = _launch1(N)
    tb, bb = _launch1(L.nbin)
    @cuda threads=tb blocks=bb _zero_bcnt_and_err_kernel!(L.bcnt, c)
    @cuda threads=th blocks=bl _column_key_hist_kernel!(L.bin, L.bcnt, c, rx, ry, rz, g, L.ncx, L.ncy, L.nzb)
    incl = scan!(L.scan_bin, L.bcnt)
    @cuda threads=tb blocks=bb _exclusive_kernel!(L.cursor, incl, L.bcnt)
    @cuda threads=th blocks=bl _bin_scatter_fast_kernel!(L.border, L.cursor, L.bin)
    if L.ncol <= 1024
        @cuda threads=256 blocks=1 _cols_to_super_1block_kernel!(
            L.colstart, L.cnt, L.nsc, L.col_sc_off, L.sc_first, L.sc_n, L.sc_col,
            c, incl, Int32(L.ncol), L.nzb)
    else
        tc, bc = _launch1(L.ncol)
        @cuda threads=tc blocks=bc _cols_extract_from_bin_kernel!(L.colstart, L.cnt, L.nsc, incl, Int32(L.ncol), L.nzb)
        incl_sc = scan!(L.scan_col, L.nsc)
        @cuda threads=tc blocks=bc _super_offsets_kernel!(L.col_sc_off, incl_sc, c)
        @cuda threads=tc blocks=bc _super_meta_kernel!(L.sc_first, L.sc_n, L.sc_col, L.colstart, L.cnt, L.col_sc_off)
    end
    return nothing
end
