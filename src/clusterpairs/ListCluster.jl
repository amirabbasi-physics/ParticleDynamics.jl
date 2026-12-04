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

@inline _anc_wrap_key(x::T, xa::T, L::T) where {T} = abs(x - xa) < T(0.25) * L ? xa : x

# Fused column+z-bin key computation AND relaxed bin histogram (eliminates L.col and 2nd histogram).
function _column_key_hist_kernel!(bin, bcnt, counts, rx, ry, rz, anc,
                                  box::Union{NTuple{3,T},AbstractVector{T}},
                                  ncx::Int32, ncy::Int32, nzb::Int32,
                                  ::Val{HAS_ANC}) where {T,HAS_ANC}
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(rx) && return
    rx_c = CUDA.Const(rx); ry_c = CUDA.Const(ry); rz_c = CUDA.Const(rz)
    anc_c = HAS_ANC ? CUDA.Const(anc) : anc
    @inbounds begin
        x = _build_wrap(rx_c[i], Lx); y = _build_wrap(ry_c[i], Ly); z = _build_wrap(rz_c[i], Lz)
        if !(isfinite(x) & isfinite(y) & isfinite(z))
            counts[CL_ERR] = CL_ERR_NONFINITE
            x = zero(T); y = zero(T); z = zero(T)
        elseif HAS_ANC
            a = anc_c[i]
            if a != i
                xa = _build_wrap(rx_c[a], Lx); ya = _build_wrap(ry_c[a], Ly); za = _build_wrap(rz_c[a], Lz)
                if isfinite(xa) & isfinite(ya) & isfinite(za)
                    x = _anc_wrap_key(x, xa, Lx); y = _anc_wrap_key(y, ya, Ly); z = _anc_wrap_key(z, za, Lz)
                end
            end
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
            for off in (UInt32(1), UInt32(2), UInt32(4), UInt32(8), UInt32(16))
                y = shfl_up_sync(0xffffffff, x, off)
                lane >= unsafe_trunc(Int32, off) && (x += y)
            end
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

# Fused super-cluster assignment + optional intra-C8 zero-LJ segregation + slot coordinate pack
# + occupancy + cluster/super-cluster AABB + optional Float32 packed bbox + `CL_NE` zero
# (1 block of 64 threads per super-cluster). When `SEG_ZLJ` is true, each C8 octant keeps exact
# 2x2x2 membership (0.000 nm AABB inflation) while partitioning `has_lj == 1` into low slots
# `0..k-1` and `has_lj == 0` into high slots `k..7` (sorted by z within each group).
@inline function _cluster_assign_pack_bbox_body!(perm, slot_of, occ, xs, ys, zs,
                                                 bcx, bcy, bcz, bhx, bhy, bhz,
                                                 bcx_f, bcy_f, bcz_f,
                                                 sbcx, sbcy, sbcz, sbhx, sbhy, sbhz,
                                                 bb_lo, bb_hi, out_order,
                                                 order, sc_first, sc_n, counts, rx, ry, rz,
                                                 typ, has_lj_t, anc,
                                                 box::Union{NTuple{3,T},AbstractVector{T}},
                                                 ::Val{PACKED}, ::Val{SEG_ZLJ},
                                                 ::Val{HAS_ANC}) where {T,PACKED,SEG_ZLJ,HAS_ANC}
    Lx, Ly, Lz = Definitions.box_lengths(box, Val(3))   # tuple or device geometry
    S = blockIdx().x
    t = threadIdx().x - Int32(1)
    s = (S - Int32(1)) * Int32(SUPER) + t + Int32(1)
    @inbounds begin
        S == Int32(1) && t == Int32(0) && (counts[CL_NE] = Int32(0))
        if S > counts[CL_NS]
            perm[s] = Int32(0)
            occ[s] = Int32(0)
            xs[s] = T(NaN); ys[s] = T(NaN); zs[s] = T(NaN)
            if t < Int32(CLUSTER)
                c = (S - Int32(1)) * Int32(CLUSTER) + t + Int32(1)
                bcx[c] = T(NaN); bcy[c] = T(NaN); bcz[c] = T(NaN)
                bhx[c] = zero(T); bhy[c] = zero(T); bhz[c] = zero(T)
                bcx_f[c] = zero(T); bcy_f[c] = zero(T); bcz_f[c] = zero(T)
                if PACKED
                    idx = (c - Int32(1)) * Int32(2) + Int32(1)
                    _stg_v4f32!(bb_lo, idx, (NaN32, NaN32, NaN32, 0.0f0))
                    _stg_v4f32!(bb_lo, idx + Int32(1), (0.0f0, 0.0f0, 0.0f0, 0.0f0))
                end
            end
            if t == Int32(0)
                sbcx[S] = T(NaN); sbcy[S] = T(NaN); sbcz[S] = T(NaN)
                sbhx[S] = zero(T); sbhy[S] = zero(T); sbhz[S] = zero(T)
                if PACKED
                    idx = (S - Int32(1)) * Int32(2) + Int32(1)
                    _stg_v4f32!(bb_hi, idx, (NaN32, NaN32, NaN32, 0.0f0))
                    _stg_v4f32!(bb_hi, idx + Int32(1), (0.0f0, 0.0f0, 0.0f0, 0.0f0))
                end
            end
            return
        end
    end

    sx = CuStaticSharedArray(T, SUPER); sy = CuStaticSharedArray(T, SUPER); sz = CuStaticSharedArray(T, SUPER)
    shx = CuStaticSharedArray(Int32, SUPER); shy = CuStaticSharedArray(Int32, SUPER)
    soct = CuStaticSharedArray(Int32, SEG_ZLJ ? SUPER : 1)
    s_perm = CuStaticSharedArray(Int32, SUPER)
    s_ox = CuStaticSharedArray(T, SUPER); s_oy = CuStaticSharedArray(T, SUPER); s_oz = CuStaticSharedArray(T, SUPER)
    s_sb = CuStaticSharedArray(T, (6, CLUSTER))
    s_w0 = CuStaticSharedArray(Int32, 1)
    rx_c = CUDA.Const(rx); ry_c = CUDA.Const(ry); rz_c = CUDA.Const(rz)
    typ_c = SEG_ZLJ ? CUDA.Const(typ) : typ
    has_lj_t_c = SEG_ZLJ ? CUDA.Const(has_lj_t) : has_lj_t
    anc_c = HAS_ANC ? CUDA.Const(anc) : anc

    @inbounds begin
        s_perm[t + Int32(1)] = Int32(0)
        s_ox[t + Int32(1)] = T(NaN); s_oy[t + Int32(1)] = T(NaN); s_oz[t + Int32(1)] = T(NaN)
        n = sc_n[S]
        i = Int32(0)
        lj_t = Int32(0)
        xt = zero(T); yt = zero(T); zt = zero(T)
        ax = zero(T); ay = zero(T); az = zero(T)
        if t < n
            i = Int32(order[sc_first[S] + t + Int32(1)])
            xt = _build_wrap(rx_c[i], Lx); yt = _build_wrap(ry_c[i], Ly); zt = _build_wrap(rz_c[i], Lz)
            ax = xt; ay = yt; az = zt
            if HAS_ANC
                a = anc_c[i]
                if a != i
                    xa = _build_wrap(rx_c[a], Lx); ya = _build_wrap(ry_c[a], Ly); za = _build_wrap(rz_c[a], Lz)
                    if isfinite(xa) & isfinite(ya) & isfinite(za)
                        ax = _anc_wrap_key(xt, xa, Lx); ay = _anc_wrap_key(yt, ya, Ly); az = _anc_wrap_key(zt, za, Lz)
                    end
                end
            end
            sx[t + Int32(1)] = ax; sy[t + Int32(1)] = ay; sz[t + Int32(1)] = az
            if SEG_ZLJ
                lj_t = has_lj_t_c[typ_c[i]] != UInt8(0) ? Int32(1) : Int32(0)
            end
        end
        sync_threads()
        hx = Int32(0); hy = Int32(0)
        if t < n
            r = Int32(0)
            for u in Int32(0):(n - Int32(1))
                xu = sx[u + Int32(1)]
                r += ((xu < ax) | ((xu == ax) & (u < t))) ? Int32(1) : Int32(0)
            end
            hx = r >= (n + Int32(1)) >> 1 ? Int32(1) : Int32(0)
            shx[t + Int32(1)] = hx
        end
        sync_threads()
        if t < n
            m = Int32(0); r = Int32(0)
            for u in Int32(0):(n - Int32(1))
                if shx[u + Int32(1)] == hx
                    m += Int32(1)
                    yu = sy[u + Int32(1)]
                    r += ((yu < ay) | ((yu == ay) & (u < t))) ? Int32(1) : Int32(0)
                end
            end
            hy = r >= (m + Int32(1)) >> 1 ? Int32(1) : Int32(0)
            shy[t + Int32(1)] = hy
        end
        sync_threads()
        coct = Int32(0)
        if t < n
            m = Int32(0); r = Int32(0)
            for u in Int32(0):(n - Int32(1))
                if (shx[u + Int32(1)] == hx) & (shy[u + Int32(1)] == hy)
                    m += Int32(1)
                    zu = sz[u + Int32(1)]
                    r += ((zu < az) | ((zu == az) & (u < t))) ? Int32(1) : Int32(0)
                end
            end
            m0 = (m + Int32(1)) >> 1
            hz = r >= m0 ? Int32(1) : Int32(0)
            coct = hx * Int32(4) + hy * Int32(2) + hz
            if SEG_ZLJ
                soct[t + Int32(1)] = (coct << Int32(1)) | lj_t
            else
                pos = r - hz * m0
                loc = coct * Int32(CLUSTER) + pos
                s_perm[loc + Int32(1)] = i
                s_ox[loc + Int32(1)] = xt; s_oy[loc + Int32(1)] = yt; s_oz[loc + Int32(1)] = zt
                slot_of[i] = (S - Int32(1)) * Int32(SUPER) + loc
            end
        end
        if SEG_ZLJ
            sync_threads()
            if t < n
                pos = Int32(0)
                for u in Int32(0):(n - Int32(1))
                    ou = soct[u + Int32(1)]
                    if (ou >> Int32(1)) == coct
                        lju = ou & Int32(1)
                        zu = sz[u + Int32(1)]
                        before = (lju > lj_t) | ((lju == lj_t) & ((zu < az) | ((zu == az) & (u < t))))
                        pos += before ? Int32(1) : Int32(0)
                    end
                end
                loc = coct * Int32(CLUSTER) + pos
                s_perm[loc + Int32(1)] = i
                s_ox[loc + Int32(1)] = xt; s_oy[loc + Int32(1)] = yt; s_oz[loc + Int32(1)] = zt
                slot_of[i] = (S - Int32(1)) * Int32(SUPER) + loc
            end
        end
        sync_threads()

        pi = s_perm[t + Int32(1)]
        x = s_ox[t + Int32(1)]; y = s_oy[t + Int32(1)]; z = s_oz[t + Int32(1)]
        perm[s] = pi
        occ[s] = pi != Int32(0) ? Int32(1) : Int32(0)
        xs[s] = x; ys[s] = y; zs[s] = z
        lrank = Int32(0)
        if out_order !== nothing
            lane_o = t & Int32(31)
            bal_o = vote_ballot_sync(0xffffffff, pi != Int32(0))
            lrank = Int32(count_ones(bal_o & ((UInt32(1) << lane_o) - UInt32(1))))
            t == Int32(0) && (s_w0[1] = Int32(count_ones(bal_o)))
        end

        live = (pi != Int32(0)) & !isnan(x) & !isnan(y) & !isnan(z)
        lx = live ? x : T(Inf); ux = live ? x : T(-Inf)
        ly = live ? y : T(Inf); uy = live ? y : T(-Inf)
        lz = live ? z : T(Inf); uz = live ? z : T(-Inf)
        for off in (UInt32(1), UInt32(2), UInt32(4))
            lx = min(lx, shfl_xor_sync(0xffffffff, lx, off))
            ux = max(ux, shfl_xor_sync(0xffffffff, ux, off))
            ly = min(ly, shfl_xor_sync(0xffffffff, ly, off))
            uy = max(uy, shfl_xor_sync(0xffffffff, uy, off))
            lz = min(lz, shfl_xor_sync(0xffffffff, lz, off))
            uz = max(uz, shfl_xor_sync(0xffffffff, uz, off))
        end
        if (t & Int32(7)) == Int32(0)
            k = (t >> Int32(3)) + Int32(1)
            c = (S - Int32(1)) * Int32(CLUSTER) + k
            if lx == T(Inf)
                bcx[c] = T(NaN); bcy[c] = T(NaN); bcz[c] = T(NaN)
                bhx[c] = zero(T); bhy[c] = zero(T); bhz[c] = zero(T)
                bcx_f[c] = zero(T); bcy_f[c] = zero(T); bcz_f[c] = zero(T)
                if PACKED
                    idx = (c - Int32(1)) * Int32(2) + Int32(1)
                    _stg_v4f32!(bb_lo, idx, (NaN32, NaN32, NaN32, 0.0f0))
                    _stg_v4f32!(bb_lo, idx + Int32(1), (0.0f0, 0.0f0, 0.0f0, 0.0f0))
                end
                s_sb[1, k] = T(Inf); s_sb[2, k] = T(-Inf)
                s_sb[3, k] = T(Inf); s_sb[4, k] = T(-Inf)
                s_sb[5, k] = T(Inf); s_sb[6, k] = T(-Inf)
            else
                cx = T(0.5) * (lx + ux); cy = T(0.5) * (ly + uy); cz = T(0.5) * (lz + uz)
                hx_c = T(0.5) * (ux - lx); hy_c = T(0.5) * (uy - ly); hz_c = T(0.5) * (uz - lz)
                bcx[c] = cx; bcy[c] = cy; bcz[c] = cz
                bhx[c] = hx_c; bhy[c] = hy_c; bhz[c] = hz_c
                bcx_f[c] = hx_c < T(0.35) * Lx ? cx / Lx : zero(T)
                bcy_f[c] = hy_c < T(0.35) * Ly ? cy / Ly : zero(T)
                bcz_f[c] = hz_c < T(0.35) * Lz ? cz / Lz : zero(T)
                if PACKED
                    idx = (c - Int32(1)) * Int32(2) + Int32(1)
                    _stg_v4f32!(bb_lo, idx, (cx, cy, cz, hx_c))
                    _stg_v4f32!(bb_lo, idx + Int32(1), (hy_c, hz_c, 0.0f0, 0.0f0))
                end
                s_sb[1, k] = cx - hx_c; s_sb[2, k] = cx + hx_c
                s_sb[3, k] = cy - hy_c; s_sb[4, k] = cy + hy_c
                s_sb[5, k] = cz - hz_c; s_sb[6, k] = cz + hz_c
            end
        end
        sync_threads()
        if out_order !== nothing && pi != Int32(0)
            out_order[sc_first[S] + (t >= Int32(32) ? s_w0[1] : Int32(0)) + lrank + Int32(1)] = pi
        end
        if t == Int32(0)
            slx = s_sb[1, 1]; sux = s_sb[2, 1]
            sly = s_sb[3, 1]; suy = s_sb[4, 1]
            slz = s_sb[5, 1]; suz = s_sb[6, 1]
            for k in Int32(2):Int32(CLUSTER)
                slx = min(slx, s_sb[1, k]); sux = max(sux, s_sb[2, k])
                sly = min(sly, s_sb[3, k]); suy = max(suy, s_sb[4, k])
                slz = min(slz, s_sb[5, k]); suz = max(suz, s_sb[6, k])
            end
            scx = T(0.5) * (slx + sux); scy = T(0.5) * (sly + suy); scz = T(0.5) * (slz + suz)
            shx_s = T(0.5) * (sux - slx); shy_s = T(0.5) * (suy - sly); shz_s = T(0.5) * (suz - slz)
            sbcx[S] = scx; sbcy[S] = scy; sbcz[S] = scz
            sbhx[S] = shx_s; sbhy[S] = shy_s; sbhz[S] = shz_s
            if PACKED
                idx = (S - Int32(1)) * Int32(2) + Int32(1)
                _stg_v4f32!(bb_hi, idx, (scx, scy, scz, shx_s))
                _stg_v4f32!(bb_hi, idx + Int32(1), (shy_s, shz_s, 0.0f0, 0.0f0))
            end
        end
    end
    return
end

function _cluster_assign_pack_bbox_kernel!(perm, slot_of, occ, xs, ys, zs,
                                           bcx, bcy, bcz, bhx, bhy, bhz,
                                           bcx_f, bcy_f, bcz_f,
                                           sbcx, sbcy, sbcz, sbhx, sbhy, sbhz,
                                           bb_lo, bb_hi,
                                           order, sc_first, sc_n, counts, rx, ry, rz,
                                           box::Union{NTuple{3,T},AbstractVector{T}},
                                           vpack::Val{PACKED}) where {T,PACKED}
    _cluster_assign_pack_bbox_body!(perm, slot_of, occ, xs, ys, zs,
                                    bcx, bcy, bcz, bhx, bhy, bhz,
                                    bcx_f, bcy_f, bcz_f,
                                    sbcx, sbcy, sbcz, sbhx, sbhy, sbhz,
                                    bb_lo, bb_hi, nothing,
                                    order, sc_first, sc_n, counts, rx, ry, rz,
                                    perm, perm, perm, box, vpack, Val(false), Val(false))
    return
end

function _cluster_assign_pack_bbox_kernel!(perm, slot_of, occ, xs, ys, zs,
                                           bcx, bcy, bcz, bhx, bhy, bhz,
                                           bcx_f, bcy_f, bcz_f,
                                           sbcx, sbcy, sbcz, sbhx, sbhy, sbhz,
                                           bb_lo, bb_hi,
                                           order, sc_first, sc_n, counts, rx, ry, rz,
                                           typ, has_lj_t,
                                           box::Union{NTuple{3,T},AbstractVector{T}},
                                           vpack::Val{PACKED},
                                           vseg::Val{SEG_ZLJ}) where {T,PACKED,SEG_ZLJ}
    _cluster_assign_pack_bbox_body!(perm, slot_of, occ, xs, ys, zs,
                                    bcx, bcy, bcz, bhx, bhy, bhz,
                                    bcx_f, bcy_f, bcz_f,
                                    sbcx, sbcy, sbcz, sbhx, sbhy, sbhz,
                                    bb_lo, bb_hi, nothing,
                                    order, sc_first, sc_n, counts, rx, ry, rz,
                                    typ, has_lj_t, perm, box, vpack, vseg, Val(false))
    return
end

function _cluster_assign_pack_bbox_order_kernel!(perm, slot_of, occ, xs, ys, zs,
                                                 bcx, bcy, bcz, bhx, bhy, bhz,
                                                 bcx_f, bcy_f, bcz_f,
                                                 sbcx, sbcy, sbcz, sbhx, sbhy, sbhz,
                                                 bb_lo, bb_hi, out_order,
                                                 order, sc_first, sc_n, counts, rx, ry, rz,
                                                 typ, has_lj_t, anc,
                                                 box::Union{NTuple{3,T},AbstractVector{T}},
                                                 vpack::Val{PACKED},
                                                 vseg::Val{SEG_ZLJ},
                                                 vanc::Val{HAS_ANC}) where {T,PACKED,SEG_ZLJ,HAS_ANC}
    _cluster_assign_pack_bbox_body!(perm, slot_of, occ, xs, ys, zs,
                                    bcx, bcy, bcz, bhx, bhy, bhz,
                                    bcx_f, bcy_f, bcz_f,
                                    sbcx, sbcy, sbcz, sbhx, sbhy, sbhz,
                                    bb_lo, bb_hi, out_order,
                                    order, sc_first, sc_n, counts, rx, ry, rz,
                                    typ, has_lj_t, anc, box, vpack, vseg, vanc)
    return
end

# particles in slot order (mesh traversal): order[rank of occupied slot s] = perm[s]
function _order_kernel!(order, perm, rank, counts)
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    n_live = min(unsafe_trunc(Int32, length(perm)), (@inbounds counts[CL_NS]) * Int32(SUPER))
    s > n_live && return
    @inbounds begin
        i = perm[s]
        i != Int32(0) && (order[rank[s]] = i)
    end
    return
end

function _build_bin_and_cols!(L::ClusterPairList{T}, rx, ry, rz) where {T}
    N = L.N; g = L.geom; c = L.counts
    th, bl = _launch1(N)
    tb, bb = _launch1(L.nbin)
    @cuda threads=tb blocks=bb _zero_bcnt_and_err_kernel!(L.bcnt, c)
    if length(L.anchor) == N
        @cuda threads=th blocks=bl _column_key_hist_kernel!(L.bin, L.bcnt, c, rx, ry, rz, L.anchor,
                                                            g, L.ncx, L.ncy, L.nzb, Val(true))
    else
        @cuda threads=th blocks=bl _column_key_hist_kernel!(L.bin, L.bcnt, c, rx, ry, rz, L.bin,
                                                            g, L.ncx, L.ncy, L.nzb, Val(false))
    end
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
