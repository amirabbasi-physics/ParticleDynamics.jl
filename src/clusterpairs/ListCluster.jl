# =========================
#   Cluster-pair list: spatial binning, super-cluster layout, clustering & bounding boxes
# =========================
# Particles are ordered by (x–y column, z bin) with a counting sort; z bins
# hold ~4 particles, so cutting a column into super-clusters of 64 in this
# order gives z-slabs whose boundaries are fuzzy by at most one bin.

function _zero_bcnt_and_err_kernel!(bcnt, counts, err_state)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    @inbounds begin
        if i == Int32(1)
            (err_state === nothing || err_state[_CP_DN_VALID] != Int64(0)) && (counts[CL_ERR] = Int32(0))
            counts[CL_NP] = Int32(0); counts[CL_NLJ] = Int32(0); counts[CL_UNSORTED] = Int32(0)
        end
        i <= length(bcnt) && (bcnt[i] = Int32(0))
    end
    return
end

@inline _anc_wrap_key(x::T, xa::T, L::T) where {T} = abs(x - xa) < T(0.25) * L ? xa : x

# Fused column+z-bin key computation AND relaxed bin histogram (ortho & triclinic, F32 or mixed F64).
function _column_key_hist_kernel!(bin, bcnt, counts, rx, ry, rz, anc, box,
                                  ncx::Int32, ncy::Int32, nzb::Int32,
                                  ::Val{HAS_ANC}, ::Val{TRI}) where {HAS_ANC,TRI}
    Tr = eltype(rx)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(rx) && return
    rx_c = CUDA.Const(rx); ry_c = CUDA.Const(ry); rz_c = CUDA.Const(rz)
    anc_c = HAS_ANC ? CUDA.Const(anc) : anc
    @inbounds begin
        if TRI
            bt = Definitions.triclinic_box_from_geom(box, Tr)
            rx_i = rx_c[i]; ry_i = ry_c[i]; rz_i = rz_c[i]
            if !(isfinite(rx_i) & isfinite(ry_i) & isfinite(rz_i))
                counts[CL_ERR] = CL_ERR_NONFINITE
                fx = zero(Tr); fy = zero(Tr); fz = zero(Tr)
            else
                fx, fy, fz = Definitions.cart_to_frac(bt, rx_i, ry_i, rz_i)
                fx -= floor(fx); fy -= floor(fy); fz -= floor(fz)
                if HAS_ANC
                    a = anc_c[i]
                    if a != i
                        xa = rx_c[a]; ya = ry_c[a]; za = rz_c[a]
                        if isfinite(xa) & isfinite(ya) & isfinite(za)
                            fax, fay, faz = Definitions.cart_to_frac(bt, xa, ya, za)
                            fax -= floor(fax); fay -= floor(fay); faz -= floor(faz)
                            fx = abs(fx - fax) < Tr(0.25) ? fax : fx
                            fy = abs(fy - fay) < Tr(0.25) ? fay : fy
                            fz = abs(fz - faz) < Tr(0.25) ? faz : fz
                        end
                    end
                end
            end
            cx = clamp(unsafe_trunc(Int32, fx * Tr(ncx)), Int32(0), ncx - Int32(1))
            cy = clamp(unsafe_trunc(Int32, fy * Tr(ncy)), Int32(0), ncy - Int32(1))
            cz = clamp(unsafe_trunc(Int32, fz * Tr(nzb)), Int32(0), nzb - Int32(1))
        else
            Lx, Ly, Lz = _box_lengths_T(Tr, box)
            x = _build_wrap(rx_c[i], Lx); y = _build_wrap(ry_c[i], Ly); z = _build_wrap(rz_c[i], Lz)
            if !(isfinite(x) & isfinite(y) & isfinite(z))
                counts[CL_ERR] = CL_ERR_NONFINITE
                x = zero(Tr); y = zero(Tr); z = zero(Tr)
            elseif HAS_ANC
                a = anc_c[i]
                if a != i
                    xa = _build_wrap(rx_c[a], Lx); ya = _build_wrap(ry_c[a], Ly); za = _build_wrap(rz_c[a], Lz)
                    if isfinite(xa) & isfinite(ya) & isfinite(za)
                        x = _anc_wrap_key(x, xa, Lx); y = _anc_wrap_key(y, ya, Ly); z = _anc_wrap_key(z, za, Lz)
                    end
                end
            end
            ox = Tr === Float32 ? Tr(0.5) * Lx : zero(Tr)
            oy = Tr === Float32 ? Tr(0.5) * Ly : zero(Tr)
            oz = Tr === Float32 ? Tr(0.5) * Lz : zero(Tr)
            cx = clamp(unsafe_trunc(Int32, (x + ox) / Lx * Tr(ncx)), Int32(0), ncx - Int32(1))
            cy = clamp(unsafe_trunc(Int32, (y + oy) / Ly * Tr(ncy)), Int32(0), ncy - Int32(1))
            cz = clamp(unsafe_trunc(Int32, (z + oz) / Lz * Tr(nzb)), Int32(0), nzb - Int32(1))
        end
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

# Fused 1-block column counts, super-cluster offsets, and super-cluster metadata from `bin_incl`.
function _cols_to_super_1block_kernel!(colstart, cnt, nsc, col_sc_off, sc_first, sc_n, sc_col,
                                       counts, bin_incl, ncol::Int32, nzb::Int32, ::Val{SUP}) where {SUP}
    t = threadIdx().x - Int32(1)
    lane = t & Int32(31); wid = t >> Int32(5)
    wtot = CuStaticSharedArray(Int32, 16)
    bin_incl_c = CUDA.Const(bin_incl)
    carry = Int32(0); ping = Int32(0)
    @inbounds begin
        if t == Int32(0)
            col_sc_off[1] = Int32(0)
            counts[CL_NP] = Int32(0); counts[CL_NLJ] = Int32(0); counts[CL_UNSORTED] = Int32(0)
        end
        base = Int32(0)
        while base < ncol
            c = base + t + Int32(1)
            c0 = Int32(0); nc_c = Int32(0); ns_c = Int32(0)
            if c <= ncol
                c0 = c == Int32(1) ? Int32(0) : bin_incl_c[(c - Int32(1)) * nzb]
                nc_c = bin_incl_c[c * nzb] - c0
                ns_c = cld(nc_c, Int32(SUP))
                colstart[c] = c0; cnt[c] = nc_c; nsc[c] = ns_c
            end
            x = ns_c
            for off in (UInt32(1), UInt32(2), UInt32(4), UInt32(8), UInt32(16))
                y = shfl_up_sync(0xffffffff, x, off)
                lane >= unsafe_trunc(Int32, off) && (x += y)
            end
            wbase = ping * Int32(8)
            lane == Int32(31) && (wtot[wbase + wid + Int32(1)] = x)
            sync_warp()
            sync_threads()
            if wid == Int32(0)
                w = lane < Int32(8) ? wtot[wbase + lane + Int32(1)] : Int32(0)
                for off in (UInt32(1), UInt32(2), UInt32(4))
                    y = shfl_up_sync(0xffffffff, w, off)
                    lane >= unsafe_trunc(Int32, off) && (w += y)
                end
                lane < Int32(8) && (wtot[wbase + lane + Int32(1)] = w)
                sync_warp()
            end
            sync_threads()
            incl_c = carry + (wid > Int32(0) ? wtot[wbase + wid] : Int32(0)) + x
            if c <= ncol
                col_sc_off[c + Int32(1)] = incl_c
                s0 = incl_c - ns_c
                k = Int32(0)
                while k < ns_c
                    S = s0 + k + Int32(1)
                    sc_first[S] = c0 + k * Int32(SUP)
                    sc_n[S] = min(Int32(SUP), nc_c - k * Int32(SUP))
                    sc_col[S] = c - Int32(1)
                    k += Int32(1)
                end
                if c == ncol
                    counts[CL_NS] = incl_c
                    counts[CL_NS_MESH] = SUP == SUPER_C4 ? ((incl_c + Int32(1)) >> Int32(1)) : incl_c
                end
            end
            carry += wtot[wbase + Int32(8)]
            ping = Int32(1) - ping
            base += Int32(256)
        end
    end
    return
end

function _cols_extract_from_bin_kernel!(colstart, cnt, nsc, bin_incl, ncol::Int32, nzb::Int32, ::Val{SUP}) where {SUP}
    c = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    c > ncol && return
    bin_incl_c = CUDA.Const(bin_incl)
    @inbounds begin
        c0 = c == Int32(1) ? Int32(0) : bin_incl_c[(c - Int32(1)) * nzb]
        nc_c = bin_incl_c[c * nzb] - c0
        colstart[c] = c0; cnt[c] = nc_c; nsc[c] = cld(nc_c, Int32(SUP))
    end
    return
end

function _super_offsets_kernel!(col_sc_off, incl, counts, ::Val{SUP}) where {SUP}
    c = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    c > length(incl) && return
    @inbounds begin
        c == 1 && (col_sc_off[1] = Int32(0))
        col_sc_off[c + 1] = incl[c]
        if c == length(incl)
            ns = incl[c]
            counts[CL_NS] = ns
            counts[CL_NS_MESH] = SUP == SUPER_C4 ? ((ns + Int32(1)) >> Int32(1)) : ns
            counts[CL_NP] = Int32(0); counts[CL_NLJ] = Int32(0); counts[CL_UNSORTED] = Int32(0)
        end
    end
    return
end

function _super_meta_kernel!(sc_first, sc_n, sc_col, colstart, cnt, col_sc_off, ::Val{SUP}) where {SUP}
    c = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    c > length(cnt) && return
    @inbounds begin
        n = cnt[c]; s0 = col_sc_off[c]; k = Int32(0)
        while k * Int32(SUP) < n
            S = s0 + k + Int32(1)
            sc_first[S] = colstart[c] + k * Int32(SUP)
            sc_n[S] = min(Int32(SUP), n - k * Int32(SUP))
            sc_col[S] = c - Int32(1)
            k += Int32(1)
        end
    end
    return
end

# Exact 2-warp (64-element) & intra-warp (8-element) bitonic sort helpers for super-cluster 2×2×2 partitioning.
@inline function _bitonic_less(g1::Int32, k1::T, i1::Int32,
                               g2::Int32, k2::T, i2::Int32) where {T}
    return (g1 < g2) | ((g1 == g2) & ((k1 < k2) | ((k1 == k2) & (i1 < i2))))
end

@inline function _bitonic_step_warp(g::Int32, k::T, idx::Int32, off::UInt32, keep_min::Bool) where {T}
    pg = shfl_xor_sync(0xffffffff, g, off)
    pk = shfl_xor_sync(0xffffffff, k, off)
    pi = shfl_xor_sync(0xffffffff, idx, off)
    take_p = _bitonic_less(g, k, idx, pg, pk, pi) ⊻ keep_min
    return ifelse(take_p, pg, g), ifelse(take_p, pk, k), ifelse(take_p, pi, idx)
end

@inline function _bitonic_sort64!(s_g, s_k, s_i, g::Int32, k::T, idx::Int32, t::Int32) where {T}
    # Stages sz = 2, 4, 8, 16, 32: 100% intra-warp register shuffles (0 barriers)
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(1), ((t & Int32(1)) == Int32(0)) == ((t & Int32(2)) == Int32(0)))
    up4 = (t & Int32(4)) == Int32(0)
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(2), ((t & Int32(2)) == Int32(0)) == up4)
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(1), ((t & Int32(1)) == Int32(0)) == up4)
    up8 = (t & Int32(8)) == Int32(0)
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(4), ((t & Int32(4)) == Int32(0)) == up8)
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(2), ((t & Int32(2)) == Int32(0)) == up8)
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(1), ((t & Int32(1)) == Int32(0)) == up8)
    up16 = (t & Int32(16)) == Int32(0)
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(8), ((t & Int32(8)) == Int32(0)) == up16)
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(4), ((t & Int32(4)) == Int32(0)) == up16)
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(2), ((t & Int32(2)) == Int32(0)) == up16)
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(1), ((t & Int32(1)) == Int32(0)) == up16)
    up32 = (t & Int32(32)) == Int32(0)
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(16), ((t & Int32(16)) == Int32(0)) == up32)
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(8),  ((t & Int32(8))  == Int32(0)) == up32)
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(4),  ((t & Int32(4))  == Int32(0)) == up32)
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(2),  ((t & Int32(2))  == Int32(0)) == up32)
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(1),  ((t & Int32(1))  == Int32(0)) == up32)
    # Stage sz = 64: 1 cross-warp SMEM exchange + 5 intra-warp shuffles
    @inbounds (s_g[t + Int32(1)] = g; s_k[t + Int32(1)] = k; s_i[t + Int32(1)] = idx)
    sync_threads()
    p = (t ⊻ Int32(32)) + Int32(1)
    @inbounds (pg = s_g[p]; pk = s_k[p]; pi = s_i[p])
    take_p = _bitonic_less(g, k, idx, pg, pk, pi) ⊻ (t < Int32(32))
    g = ifelse(take_p, pg, g); k = ifelse(take_p, pk, k); idx = ifelse(take_p, pi, idx)
    sync_threads()
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(16), (t & Int32(16)) == Int32(0))
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(8),  (t & Int32(8))  == Int32(0))
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(4),  (t & Int32(4))  == Int32(0))
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(2),  (t & Int32(2))  == Int32(0))
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(1),  (t & Int32(1))  == Int32(0))
    return g, k, idx
end

@inline function _bitonic_sort8_octant(g::Int32, k::T, idx::Int32, l::Int32) where {T}
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(1), ((l & Int32(1)) == Int32(0)) == ((l & Int32(2)) == Int32(0)))
    up4 = (l & Int32(4)) == Int32(0)
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(2), ((l & Int32(2)) == Int32(0)) == up4)
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(1), ((l & Int32(1)) == Int32(0)) == up4)
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(4), (l & Int32(4)) == Int32(0))
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(2), (l & Int32(2)) == Int32(0))
    g, k, idx = _bitonic_step_warp(g, k, idx, UInt32(1), (l & Int32(1)) == Int32(0))
    return g, k, idx
end

# Fused super-cluster assignment (2-warp bitonic 2x2x2 sort + optional intra-C8 zero-LJ segregation)
# + slot coordinate/static pack + cluster/super-cluster AABB (drops 16 unused SoA bbox writes on PACKED=true).
@inline function _cluster_assign_pack_bbox_body!(perm, slot_of, occ, xs, ys, zs, posq,
                                                 qs, ts, ts8, s6s, s12s,
                                                 bcx, bcy, bcz, bhx, bhy, bhz,
                                                 bcx_f, bcy_f, bcz_f,
                                                 sbcx, sbcy, sbcz, sbhx, sbhy, sbhz,
                                                 bb_lo, bb_hi, out_order,
                                                 order, sc_first, sc_n, counts, rx, ry, rz,
                                                 q, typ, s6t, s12t, typ_map, has_lj_t, anc, box,
                                                 ::Val{PACKED}, ::Val{SEG_ZLJ}, ::Val{HAS_ANC}, ::Val{TRI},
                                                 ::Val{FUSE_STAT}, ::Val{CHARGED}, ::Val{SEP},
                                                 ::Val{MIX}, ::Val{DISPTAB}, ::Val{MASK_ZLJ},
                                                 ::Val{WRITE_TS8}, ::Val{ROLE_SORT}=Val(false),
                                                 cluster_has_lj=perm, sc_has_lj=perm, slot_role=perm, role_of_type=perm,
                                                 ::Val{ROLE_META}=Val(false)) where {PACKED,SEG_ZLJ,HAS_ANC,TRI,FUSE_STAT,CHARGED,SEP,MIX,DISPTAB,MASK_ZLJ,WRITE_TS8,ROLE_SORT,ROLE_META}
    T = eltype(xs); Tr = eltype(rx)
    Lx, Ly, Lz = _box_lengths_T(Tr, box)
    S = blockIdx().x
    t = threadIdx().x - Int32(1)
    s = (S - Int32(1)) * Int32(SUPER) + t + Int32(1)
    @inbounds begin
        if S == Int32(1) && t == Int32(0)
            counts[CL_NE] = Int32(0); counts[CL_NX] = Int32(0)
        end
        if S > counts[CL_NS]
            perm[s] = Int32(0)
            !PACKED && (occ[s] = Int32(0); xs[s] = T(NaN); ys[s] = T(NaN); zs[s] = T(NaN))
            PACKED && _stg_v4f32!(posq, s, (NaN32, NaN32, NaN32, 0.0f0))
            if FUSE_STAT
                !PACKED && (qs[s] = zero(T))
                t0 = MASK_ZLJ ? Int32(0) : Int32(1)
                ts[s] = t0; WRITE_TS8 && (ts8[s] = unsafe_trunc(UInt8, t0))
                if SEP || MIX || DISPTAB; s6s[s] = zero(T); s12s[s] = zero(T); end
            end
            if ROLE_META
                slot_role[s] = UInt8(0)
                t < Int32(CLUSTER) && (cluster_has_lj[(S - Int32(1)) * Int32(CLUSTER) + t + Int32(1)] = UInt8(0))
                t == Int32(0) && (sc_has_lj[S] = UInt8(0))
            end
            if t < Int32(CLUSTER)
                c = (S - Int32(1)) * Int32(CLUSTER) + t + Int32(1)
                bcx_f[c] = zero(T); bcy_f[c] = zero(T); bcz_f[c] = zero(T)
                if PACKED
                    idx = (c - Int32(1)) * Int32(2) + Int32(1)
                    _stg_v4f32!(bb_lo, idx, (NaN32, NaN32, NaN32, 0.0f0))
                    _stg_v4f32!(bb_lo, idx + Int32(1), (0.0f0, 0.0f0, 0.0f0, 0.0f0))
                else
                    bcx[c] = T(NaN); bcy[c] = T(NaN); bcz[c] = T(NaN)
                    bhx[c] = zero(T); bhy[c] = zero(T); bhz[c] = zero(T)
                end
            end
            if t == Int32(0)
                sbcx[S] = T(NaN); sbcy[S] = T(NaN); sbcz[S] = T(NaN)
                if PACKED
                    idx = (S - Int32(1)) * Int32(2) + Int32(1)
                    _stg_v4f32!(bb_hi, idx, (NaN32, NaN32, NaN32, 0.0f0))
                    _stg_v4f32!(bb_hi, idx + Int32(1), (0.0f0, 0.0f0, 0.0f0, 0.0f0))
                else
                    sbhx[S] = zero(T); sbhy[S] = zero(T); sbhz[S] = zero(T)
                end
            end
            return
        end
    end

    s_id = CuStaticSharedArray(Int32, SUPER)
    s_rx = CuStaticSharedArray(T, SUPER); s_ry = CuStaticSharedArray(T, SUPER); s_rz = CuStaticSharedArray(T, SUPER)
    s_ay = CuStaticSharedArray(T, SUPER); s_az = CuStaticSharedArray(T, SUPER)
    NEED_LJ = SEG_ZLJ || ROLE_SORT
    s_lj = CuStaticSharedArray(Int32, NEED_LJ ? SUPER : 1)
    s_g  = CuStaticSharedArray(Int32, SUPER); s_k = CuStaticSharedArray(T, SUPER); s_i = CuStaticSharedArray(Int32, SUPER)
    s_sb = CuStaticSharedArray(T, (6, CLUSTER)); s_w0 = CuStaticSharedArray(Int32, 1)
    sh_rlj = CuStaticSharedArray(UInt32, ROLE_META ? 2 : 1)
    rx_c = CUDA.Const(rx); ry_c = CUDA.Const(ry); rz_c = CUDA.Const(rz)
    typ_c = (NEED_LJ || FUSE_STAT || ROLE_META) ? CUDA.Const(typ) : typ
    has_lj_t_c = (NEED_LJ || ROLE_META) ? CUDA.Const(has_lj_t) : has_lj_t
    anc_c = HAS_ANC ? CUDA.Const(anc) : anc

    @inbounds begin
        n = sc_n[S]
        ax = T(Inf); lj_t = Int32(0)
        if t < n
            i = Int32(order[sc_first[S] + t + Int32(1)])
            if TRI
                bt = Definitions.triclinic_box_from_geom(box, Tr)
                fx, fy, fz = Definitions.cart_to_frac(bt, rx_c[i], ry_c[i], rz_c[i])
                fx -= floor(fx); fy -= floor(fy); fz -= floor(fz)
                xw, yw, zw = Definitions.frac_to_cart(bt, fx, fy, fz)
                xt = T(xw); yt = T(yw); zt = T(zw)
                ax = T(fx); ay = T(fy); az = T(fz)
                if HAS_ANC
                    a = anc_c[i]
                    if a != i
                        xa = rx_c[a]; ya = ry_c[a]; za = rz_c[a]
                        if isfinite(xa) & isfinite(ya) & isfinite(za)
                            fax, fay, faz = Definitions.cart_to_frac(bt, xa, ya, za)
                            fax -= floor(fax); fay -= floor(fay); faz -= floor(faz)
                            ax = abs(fx - fax) < Tr(0.25) ? T(fax) : ax
                            ay = abs(fy - fay) < Tr(0.25) ? T(fay) : ay
                            az = abs(fz - faz) < Tr(0.25) ? T(faz) : az
                        end
                    end
                end
            else
                xw = _build_wrap(rx_c[i], Lx); yw = _build_wrap(ry_c[i], Ly); zw = _build_wrap(rz_c[i], Lz)
                xt = T(xw); yt = T(yw); zt = T(zw)
                ax = xt; ay = yt; az = zt
                if HAS_ANC
                    a = anc_c[i]
                    if a != i
                        xa = _build_wrap(rx_c[a], Lx); ya = _build_wrap(ry_c[a], Ly); za = _build_wrap(rz_c[a], Lz)
                        if isfinite(xa) & isfinite(ya) & isfinite(za)
                            ax = T(_anc_wrap_key(xw, xa, Lx)); ay = T(_anc_wrap_key(yw, ya, Ly)); az = T(_anc_wrap_key(zw, za, Lz))
                        end
                    end
                end
            end
            s_id[t + Int32(1)] = i
            s_rx[t + Int32(1)] = xt; s_ry[t + Int32(1)] = yt; s_rz[t + Int32(1)] = zt
            s_ay[t + Int32(1)] = ay; s_az[t + Int32(1)] = az
            if NEED_LJ
                lj_t = has_lj_t_c[typ_c[i]] != UInt8(0) ? Int32(1) : Int32(0)
                s_lj[t + Int32(1)] = lj_t
            end
        end
        sync_threads()

        if ROLE_SORT
            o = _role_sort64_assign!(s_g, s_k, s_i, s_ay, s_az, s_w0, n, ax, lj_t, t)
        else
            _, _, orig = _bitonic_sort64!(s_g, s_k, s_i, t < n ? Int32(0) : Int32(1), ax, t, t)
            n0 = (n + Int32(1)) >> Int32(1); n1 = n - n0
            hx = t >= n ? Int32(2) : (t >= n0 ? Int32(1) : Int32(0))
            ay_o = t < n ? s_ay[orig + Int32(1)] : T(Inf)
            _, _, orig = _bitonic_sort64!(s_g, s_k, s_i, hx, ay_o, orig, t)
            q0 = (n0 + Int32(1)) >> Int32(1); q1 = n0 - q0
            q2 = (n1 + Int32(1)) >> Int32(1); q3 = n1 - q2
            q_id = t >= n ? Int32(4) : (t < q0 ? Int32(0) : (t < n0 ? Int32(1) : (t < n0 + q2 ? Int32(2) : Int32(3))))
            az_o = t < n ? s_az[orig + Int32(1)] : T(Inf)
            q_id, az_o, orig = _bitonic_sort64!(s_g, s_k, s_i, q_id, az_o, orig, t)
            s_i[t + Int32(1)] = Int32(-1)
            sync_threads()
            if t < n
                q_start = q_id == Int32(0) ? Int32(0) : (q_id == Int32(1) ? q0 : (q_id == Int32(2) ? n0 : n0 + q2))
                q_len = q_id == Int32(0) ? q0 : (q_id == Int32(1) ? q1 : (q_id == Int32(2) ? q2 : q3))
                lr = t - q_start; m0 = (q_len + Int32(1)) >> Int32(1)
                hz = lr >= m0 ? Int32(1) : Int32(0)
                s_i[((q_id << Int32(1)) | hz) * Int32(CLUSTER) + (lr - hz * m0) + Int32(1)] = orig
            end
            sync_threads()
            o = s_i[t + Int32(1)]
            if SEG_ZLJ
                g_oct = o < Int32(0) ? Int32(2) : (Int32(1) - s_lj[o + Int32(1)])
                k_oct = o < Int32(0) ? T(Inf) : s_az[o + Int32(1)]
                _, _, o = _bitonic_sort8_octant(g_oct, k_oct, o, t & Int32(7))
            end
        end

        if o >= Int32(0)
            pi = s_id[o + Int32(1)]
            x = s_rx[o + Int32(1)]; y = s_ry[o + Int32(1)]; z = s_rz[o + Int32(1)]
            slot_of[pi] = (S - Int32(1)) * Int32(SUPER) + t
        else
            pi = Int32(0); x = T(NaN); y = T(NaN); z = T(NaN)
        end
        perm[s] = pi
        !PACKED && (occ[s] = pi != Int32(0) ? Int32(1) : Int32(0); xs[s] = x; ys[s] = y; zs[s] = z)
        if FUSE_STAT
            if pi == Int32(0)
                PACKED && _stg_v4f32!(posq, s, (NaN32, NaN32, NaN32, 0.0f0))
                !PACKED && (qs[s] = zero(T))
                t0 = MASK_ZLJ ? Int32(0) : Int32(1)
                ts[s] = t0; WRITE_TS8 && (ts8[s] = unsafe_trunc(UInt8, t0))
                if SEP || MIX || DISPTAB; s6s[s] = zero(T); s12s[s] = zero(T); end
            else
                qi = CHARGED ? T(q[pi]) : zero(T)
                PACKED && _stg_v4f32!(posq, s, (Float32(x), Float32(y), Float32(z), Float32(qi)))
                !PACKED && (qs[s] = qi)
                ty = typ_c[pi]
                t_out = MASK_ZLJ ? typ_map[ty] : ty
                ts[s] = t_out; WRITE_TS8 && (ts8[s] = unsafe_trunc(UInt8, t_out))
                if SEP; s6s[s] = s6t[ty]; s12s[s] = s12t[ty]
                elseif DISPTAB; s6s[s] = s6t[ty]
                elseif MIX; s6s[s] = s6t[pi]
                end
            end
        elseif PACKED
            _stg_v4f32!(posq, s, (Float32(x), Float32(y), Float32(z), 0.0f0))
        end
        if ROLE_META
            has_lj_r = false; r_u8 = UInt8(0)
            if pi != Int32(0)
                ty_r = typ_c[pi]; has_lj_r = has_lj_t_c[ty_r] != UInt8(0); r_u8 = role_of_type[ty_r]
            end
            slot_role[s] = r_u8
            bal_r = vote_ballot_sync(0xffffffff, has_lj_r)
            (t & Int32(31)) == Int32(0) && (sh_rlj[(t >> Int32(5)) + Int32(1)] = bal_r)
        end
        lrank = Int32(0)
        if out_order !== nothing
            bal_o = vote_ballot_sync(0xffffffff, pi != Int32(0))
            lrank = Int32(count_ones(bal_o & ((UInt32(1) << (t & Int32(31))) - UInt32(1))))
            t == Int32(0) && (s_w0[1] = Int32(count_ones(bal_o)))
        end

        live = (pi != Int32(0)) & !isnan(x) & !isnan(y) & !isnan(z)
        lx = live ? x : T(Inf); ux = live ? x : T(-Inf)
        ly = live ? y : T(Inf); uy = live ? y : T(-Inf)
        lz = live ? z : T(Inf); uz = live ? z : T(-Inf)
        for off in (UInt32(1), UInt32(2), UInt32(4))
            lx = min(lx, shfl_xor_sync(0xffffffff, lx, off)); ux = max(ux, shfl_xor_sync(0xffffffff, ux, off))
            ly = min(ly, shfl_xor_sync(0xffffffff, ly, off)); uy = max(uy, shfl_xor_sync(0xffffffff, uy, off))
            lz = min(lz, shfl_xor_sync(0xffffffff, lz, off)); uz = max(uz, shfl_xor_sync(0xffffffff, uz, off))
        end
        if (t & Int32(7)) == Int32(0)
            k = (t >> Int32(3)) + Int32(1)
            c = (S - Int32(1)) * Int32(CLUSTER) + k
            if lx == T(Inf)
                if !PACKED
                    bcx[c] = T(NaN); bcy[c] = T(NaN); bcz[c] = T(NaN)
                    bhx[c] = zero(T); bhy[c] = zero(T); bhz[c] = zero(T)
                end
                bcx_f[c] = zero(T); bcy_f[c] = zero(T); bcz_f[c] = zero(T)
                if PACKED
                    idx = (c - Int32(1)) * Int32(2) + Int32(1)
                    _stg_v4f32!(bb_lo, idx, (NaN32, NaN32, NaN32, 0.0f0))
                    _stg_v4f32!(bb_lo, idx + Int32(1), (0.0f0, 0.0f0, 0.0f0, 0.0f0))
                end
                s_sb[1, k] = T(Inf); s_sb[2, k] = T(-Inf); s_sb[3, k] = T(Inf)
                s_sb[4, k] = T(-Inf); s_sb[5, k] = T(Inf); s_sb[6, k] = T(-Inf)
            else
                cx = T(0.5) * (lx + ux); cy = T(0.5) * (ly + uy); cz = T(0.5) * (lz + uz)
                hx_c = T(0.5) * (ux - lx); hy_c = T(0.5) * (uy - ly); hz_c = T(0.5) * (uz - lz)
                if !PACKED
                    bcx[c] = cx; bcy[c] = cy; bcz[c] = cz
                    bhx[c] = hx_c; bhy[c] = hy_c; bhz[c] = hz_c
                end
                if TRI
                    btT = Definitions.triclinic_box_from_geom(box, T)
                    fcx, fcy, fcz = Definitions.cart_to_frac(btT, cx, cy, cz)
                    bcx_f[c] = fcx; bcy_f[c] = fcy; bcz_f[c] = fcz
                else
                    bcx_f[c] = hx_c < T(0.35) * T(Lx) ? cx / T(Lx) : zero(T)
                    bcy_f[c] = hy_c < T(0.35) * T(Ly) ? cy / T(Ly) : zero(T)
                    bcz_f[c] = hz_c < T(0.35) * T(Lz) ? cz / T(Lz) : zero(T)
                end
                if PACKED
                    idx = (c - Int32(1)) * Int32(2) + Int32(1)
                    _stg_v4f32!(bb_lo, idx, (Float32(cx), Float32(cy), Float32(cz), Float32(hx_c)))
                    _stg_v4f32!(bb_lo, idx + Int32(1), (Float32(hy_c), Float32(hz_c), 0.0f0, 0.0f0))
                end
                s_sb[1, k] = lx; s_sb[2, k] = ux; s_sb[3, k] = ly
                s_sb[4, k] = uy; s_sb[5, k] = lz; s_sb[6, k] = uz
            end
        end
        sync_threads()
        if ROLE_META
            if t < Int32(CLUSTER)
                wr = sh_rlj[(t >> Int32(2)) + Int32(1)]
                off8 = (t & Int32(3)) << Int32(3)
                b0 = ((wr >> off8) & UInt32(0x0f)) != UInt32(0)
                b1 = ((wr >> (off8 + Int32(4))) & UInt32(0x0f)) != UInt32(0)
                cluster_has_lj[(S - Int32(1)) * Int32(CLUSTER) + t + Int32(1)] = (b0 ? UInt8(1) : UInt8(0)) | (b1 ? UInt8(2) : UInt8(0))
            end
            if t == Int32(0)
                w0 = sh_rlj[1]; w1 = sh_rlj[2]; sm = UInt8(0)
                for k in Int32(0):Int32(3)
                    (((w0 >> (k << Int32(3))) & UInt32(0xff)) != UInt32(0)) && (sm |= UInt8(1) << k)
                    (((w1 >> (k << Int32(3))) & UInt32(0xff)) != UInt32(0)) && (sm |= UInt8(1) << (k + Int32(4)))
                end
                sc_has_lj[S] = sm
            end
        end
        if out_order !== nothing && pi != Int32(0)
            out_order[sc_first[S] + (t >= Int32(32) ? s_w0[1] : Int32(0)) + lrank + Int32(1)] = pi
        end
        if t == Int32(0)
            slx = s_sb[1, 1]; sux = s_sb[2, 1]; sly = s_sb[3, 1]; suy = s_sb[4, 1]; slz = s_sb[5, 1]; suz = s_sb[6, 1]
            for k in Int32(2):Int32(CLUSTER)
                slx = min(slx, s_sb[1, k]); sux = max(sux, s_sb[2, k])
                sly = min(sly, s_sb[3, k]); suy = max(suy, s_sb[4, k])
                slz = min(slz, s_sb[5, k]); suz = max(suz, s_sb[6, k])
            end
            scx = T(0.5) * (slx + sux); scy = T(0.5) * (sly + suy); scz = T(0.5) * (slz + suz)
            shx_s = T(0.5) * (sux - slx); shy_s = T(0.5) * (suy - sly); shz_s = T(0.5) * (suz - slz)
            sbcx[S] = scx; sbcy[S] = scy; sbcz[S] = scz
            if PACKED
                idx = (S - Int32(1)) * Int32(2) + Int32(1)
                _stg_v4f32!(bb_hi, idx, (Float32(scx), Float32(scy), Float32(scz), Float32(shx_s)))
                _stg_v4f32!(bb_hi, idx + Int32(1), (Float32(shy_s), Float32(shz_s), 0.0f0, 0.0f0))
            else
                sbhx[S] = shx_s; sbhy[S] = shy_s; sbhz[S] = shz_s
            end
        end
    end
    return
end

function _cluster_assign_pack_bbox_order_kernel!(perm, slot_of, occ, xs, ys, zs, posq, qs, ts, ts8, s6s, s12s,
                                                 bcx, bcy, bcz, bhx, bhy, bhz, bcx_f, bcy_f, bcz_f,
                                                 sbcx, sbcy, sbcz, sbhx, sbhy, sbhz, bb_lo, bb_hi, out_order,
                                                 order, sc_first, sc_n, counts, rx, ry, rz, q, typ, s6t, s12t, typ_map, has_lj_t, anc, box,
                                                 vpack::Val{PACKED}, vseg::Val{SEG_ZLJ}, vanc::Val{HAS_ANC}, vtri::Val{TRI},
                                                 vfs::Val{FUSE_STAT}, vc::Val{CHARGED}, vs::Val{SEP}, vm::Val{MIX},
                                                 vd::Val{DISPTAB}, vz::Val{MASK_ZLJ}, w8::Val{WRITE_TS8}) where {PACKED,SEG_ZLJ,HAS_ANC,TRI,FUSE_STAT,CHARGED,SEP,MIX,DISPTAB,MASK_ZLJ,WRITE_TS8}
    _cluster_assign_pack_bbox_body!(perm, slot_of, occ, xs, ys, zs, posq, qs, ts, ts8, s6s, s12s,
                                    bcx, bcy, bcz, bhx, bhy, bhz, bcx_f, bcy_f, bcz_f,
                                    sbcx, sbcy, sbcz, sbhx, sbhy, sbhz, bb_lo, bb_hi, out_order,
                                    order, sc_first, sc_n, counts, rx, ry, rz, q, typ, s6t, s12t, typ_map, has_lj_t, anc, box,
                                    vpack, vseg, vanc, vtri, vfs, vc, vs, vm, vd, vz, w8, Val(false))
    return
end

function _cluster_assign_pack_bbox_order_kernel!(perm, slot_of, occ, xs, ys, zs, posq, qs, ts, ts8, s6s, s12s,
                                                 bcx, bcy, bcz, bhx, bhy, bhz, bcx_f, bcy_f, bcz_f,
                                                 sbcx, sbcy, sbcz, sbhx, sbhy, sbhz, bb_lo, bb_hi, out_order,
                                                 order, sc_first, sc_n, counts, rx, ry, rz, q, typ, s6t, s12t, typ_map, has_lj_t, anc, box,
                                                 vpack::Val{PACKED}, vseg::Val{SEG_ZLJ}, vanc::Val{HAS_ANC}, vtri::Val{TRI},
                                                 vfs::Val{FUSE_STAT}, vc::Val{CHARGED}, vs::Val{SEP}, vm::Val{MIX},
                                                 vd::Val{DISPTAB}, vz::Val{MASK_ZLJ}, w8::Val{WRITE_TS8}, vrs::Val{ROLE_SORT}) where {PACKED,SEG_ZLJ,HAS_ANC,TRI,FUSE_STAT,CHARGED,SEP,MIX,DISPTAB,MASK_ZLJ,WRITE_TS8,ROLE_SORT}
    _cluster_assign_pack_bbox_body!(perm, slot_of, occ, xs, ys, zs, posq, qs, ts, ts8, s6s, s12s,
                                    bcx, bcy, bcz, bhx, bhy, bhz, bcx_f, bcy_f, bcz_f,
                                    sbcx, sbcy, sbcz, sbhx, sbhy, sbhz, bb_lo, bb_hi, out_order,
                                    order, sc_first, sc_n, counts, rx, ry, rz, q, typ, s6t, s12t, typ_map, has_lj_t, anc, box,
                                    vpack, vseg, vanc, vtri, vfs, vc, vs, vm, vd, vz, w8, vrs)
    return
end

function _cluster_assign_pack_bbox_order_kernel!(perm, slot_of, occ, xs, ys, zs, posq, qs, ts, ts8, s6s, s12s,
                                                 bcx, bcy, bcz, bhx, bhy, bhz, bcx_f, bcy_f, bcz_f,
                                                 sbcx, sbcy, sbcz, sbhx, sbhy, sbhz, bb_lo, bb_hi, out_order,
                                                 order, sc_first, sc_n, counts, rx, ry, rz, q, typ, s6t, s12t, typ_map, has_lj_t, anc, box,
                                                 vpack::Val{PACKED}, vseg::Val{SEG_ZLJ}, vanc::Val{HAS_ANC}, vtri::Val{TRI},
                                                 vfs::Val{FUSE_STAT}, vc::Val{CHARGED}, vs::Val{SEP}, vm::Val{MIX},
                                                 vd::Val{DISPTAB}, vz::Val{MASK_ZLJ}, w8::Val{WRITE_TS8}, vrs::Val{ROLE_SORT},
                                                 cluster_has_lj, sc_has_lj, slot_role, role_of_type, vrm::Val{ROLE_META}) where {PACKED,SEG_ZLJ,HAS_ANC,TRI,FUSE_STAT,CHARGED,SEP,MIX,DISPTAB,MASK_ZLJ,WRITE_TS8,ROLE_SORT,ROLE_META}
    _cluster_assign_pack_bbox_body!(perm, slot_of, occ, xs, ys, zs, posq, qs, ts, ts8, s6s, s12s,
                                    bcx, bcy, bcz, bhx, bhy, bhz, bcx_f, bcy_f, bcz_f,
                                    sbcx, sbcy, sbcz, sbhx, sbhy, sbhz, bb_lo, bb_hi, out_order,
                                    order, sc_first, sc_n, counts, rx, ry, rz, q, typ, s6t, s12t, typ_map, has_lj_t, anc, box,
                                    vpack, vseg, vanc, vtri, vfs, vc, vs, vm, vd, vz, w8, vrs,
                                    cluster_has_lj, sc_has_lj, slot_role, role_of_type, vrm)
    return
end

function _order_kernel!(order, perm, rank, counts)
    s = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    n_live = _live_slots(counts, unsafe_trunc(Int32, length(perm)))
    s > n_live && return
    @inbounds begin
        i = perm[s]
        i != Int32(0) && (order[rank[s]] = i)
    end
    return
end

function _build_bin_and_cols!(L::ClusterPairList{T}, rx, ry, rz; err_state=nothing) where {T}
    N = L.N; g = L.geom; c = L.counts
    th, bl = _launch1(N); tb, bb = _launch1(L.nbin)
    vtri = L.triclinic ? Val(true) : Val(false)
    vsup = L.c_size == Int32(4) ? Val(SUPER_C4) : Val(SUPER)
    @cuda threads=tb blocks=bb _zero_bcnt_and_err_kernel!(L.bcnt, c, err_state)
    if length(L.anchor) == N
        @cuda threads=th blocks=bl _column_key_hist_kernel!(L.bin, L.bcnt, c, rx, ry, rz, L.anchor,
                                                            g, L.ncx, L.ncy, L.nzb, Val(true), vtri)
    else
        @cuda threads=th blocks=bl _column_key_hist_kernel!(L.bin, L.bcnt, c, rx, ry, rz, L.bin,
                                                            g, L.ncx, L.ncy, L.nzb, Val(false), vtri)
    end
    if L.nbin <= 65536
        incl = L.scan_bin.values[1]
        @cuda threads=256 blocks=1 _scan_incl_excl_1block_kernel!(incl, L.cursor, L.bcnt, Int32(L.nbin))
    else
        incl = scan!(L.scan_bin, L.bcnt)
        @cuda threads=tb blocks=bb _exclusive_kernel!(L.cursor, incl, L.bcnt)
    end
    @cuda threads=th blocks=bl _bin_scatter_fast_kernel!(L.border, L.cursor, L.bin)
    if L.ncol <= 1024
        @cuda threads=256 blocks=1 _cols_to_super_1block_kernel!(
            L.colstart, L.cnt, L.nsc, L.col_sc_off, L.sc_first, L.sc_n, L.sc_col,
            c, incl, Int32(L.ncol), L.nzb, vsup)
    else
        tc, bc = _launch1(L.ncol)
        @cuda threads=tc blocks=bc _cols_extract_from_bin_kernel!(L.colstart, L.cnt, L.nsc, incl, Int32(L.ncol), L.nzb, vsup)
        incl_sc = scan!(L.scan_col, L.nsc)
        @cuda threads=tc blocks=bc _super_offsets_kernel!(L.col_sc_off, incl_sc, c, vsup)
        @cuda threads=tc blocks=bc _super_meta_kernel!(L.sc_first, L.sc_n, L.sc_col, L.colstart, L.cnt, L.col_sc_off, vsup)
    end
    return nothing
end
