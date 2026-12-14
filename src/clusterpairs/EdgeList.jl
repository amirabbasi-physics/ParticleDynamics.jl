# =========================
#   Multi-Cutoff Masked Device CSR Edge Lists on `:cluster`
# =========================
# Generates one or more exact or skin-buffered atom-level (or cluster-slot-level) CSR
# neighbor lists at independent shorter cutoffs `r_edge <= r_c` (with optional per-atom
# species/heavy-atom masks, periodic shift codes, and displacement vectors) directly from
# `:cluster`'s existing working tile list `(sciw, cjw, m8w)`.
# 100% CUDA-graph capturable with automatic `CL_ERR_EDGE_CAPACITY` overflow latching.

"""
    ClusterEdgeList{T}

Device-resident CSR neighbor list built from a `ClusterPairList` at an independent
cutoff `r_edge` (plus optional `r_skin`; `0` = exact per-step CSR, `> 0` = buffered CSR
rebuilt on prune/build).

CSR convention (0-based offsets, matching `sciw`):
- Neighbors of row `u ∈ 1..n_rows` sit at `col_idx[(row_ptr[u] + 1) : row_ptr[u + 1]]`.
- `deg[u] == row_ptr[u + 1] - row_ptr[u]`, total edges `= row_ptr[n_rows + 1]`.
- When `directed == true` (default), each active pair `(u, v)` appears in both `u`'s and `v`'s rows.
- When `atom_active_mask !== nothing`, only pairs with `mask[i] && mask[j]` are emitted.
"""
mutable struct ClusterEdgeList{T}
    name::Symbol
    N::Int
    n_rows::Int
    r_edge::T
    r_skin::T
    directed::Bool
    atom_active_mask::Union{Nothing,CuVector{Bool}}
    store_shifts::Bool
    store_vectors::Bool
    atom_indexed::Bool
    edge_cap::Int
    row_ptr::CuVector{Int32}
    deg::CuVector{Int32}
    cursor::CuVector{Int32}
    col_idx::CuVector{Int32}
    shift_id::CuVector{UInt8}
    edge_vec::CuVector{NTuple{4,T}}
    scan_tmp::DeviceScan
    nedges_buf::CuVector{Int32}   # [1] = total edges, [2] = overflow flag (1 iff total > edge_cap)
    m_edge::CuVector{UInt8}       # Pass-1 surviving-tile bitmask (skips empty tiles & AABB in Pass 2)
end

function ClusterEdgeList(::Type{T}, N::Integer; name::Symbol=:edges, r_edge::Real,
                         r_skin::Real=0, directed::Bool=true,
                         atom_active_mask::Union{Nothing,AbstractVector{Bool}}=nothing,
                         store_shifts::Bool=false, store_vectors::Bool=false,
                         atom_indexed::Bool=true,
                         edge_cap::Integer=max(Int(N) * 32, 1024),
                         n_rows::Integer=Int(N)) where {T}
    r_edge > 0 || throw(ArgumentError("ClusterEdgeList requires r_edge > 0; got $r_edge."))
    r_skin >= 0 || throw(ArgumentError("ClusterEdgeList requires r_skin >= 0; got $r_skin."))
    nr = max(Int(n_rows), 1)
    cap = max(Int(edge_cap), 1)
    mask_d = atom_active_mask === nothing ? nothing :
             (atom_active_mask isa CuVector{Bool} ? atom_active_mask : CuVector{Bool}(atom_active_mask))
    if mask_d !== nothing && length(mask_d) != Int(N)
        throw(DimensionMismatch("atom_active_mask length $(length(mask_d)) != N=$(Int(N))"))
    end
    return ClusterEdgeList{T}(
        name, Int(N), nr, T(r_edge), T(r_skin), directed, mask_d,
        store_shifts, store_vectors, atom_indexed, cap,
        CUDA.zeros(Int32, nr + 1), CUDA.zeros(Int32, nr), CUDA.zeros(Int32, nr),
        CUDA.zeros(Int32, cap),
        CUDA.zeros(UInt8, store_shifts ? cap : 1),
        _alloc_zero_cuvec(NTuple{4,T}, store_vectors ? cap : 1),
        DeviceScan(nr > 65536 ? nr : 1),
        CUDA.zeros(Int32, 2),
        CUDA.zeros(UInt8, 1))
end

@inline function _ensure_edge_mask!(el::ClusterEdgeList, need::Int)
    n = max(need, 1)
    length(el.m_edge) < n && (el.m_edge = CUDA.zeros(UInt8, n))
    return el.m_edge
end

function _resize_edge_rows!(el::ClusterEdgeList{T}, new_rows::Int) where {T}
    nr = max(new_rows, 1)
    el.n_rows == nr && return el
    el.n_rows = nr
    el.row_ptr = CUDA.zeros(Int32, nr + 1)
    el.deg = CUDA.zeros(Int32, nr)
    el.cursor = CUDA.zeros(Int32, nr)
    el.scan_tmp = DeviceScan(nr > 65536 ? nr : 1)
    return el
end

"""Resize edge arrays of `el` to hold at least `new_cap` edges."""
function resize_edge_list!(el::ClusterEdgeList{T}, new_cap::Integer) where {T}
    cap = max(Int(new_cap), 1)
    el.edge_cap = cap
    el.col_idx = CUDA.zeros(Int32, cap)
    el.shift_id = CUDA.zeros(UInt8, el.store_shifts ? cap : 1)
    el.edge_vec = _alloc_zero_cuvec(NTuple{4,T}, el.store_vectors ? cap : 1)
    return el
end

"""Attach (or replace by `name`) a [`ClusterEdgeList`](@ref) onto `L::ClusterPairList`."""
function attach_edge_list!(L::ClusterPairList{T}, el::ClusterEdgeList{T}) where {T}
    el.N == L.N || throw(DimensionMismatch("ClusterEdgeList N=$(el.N) != ClusterPairList N=$(L.N)"))
    if !el.atom_indexed && L.nslot > 0 && el.n_rows != L.nslot
        _resize_edge_rows!(el, L.nslot)
    end
    for k in eachindex(L.edge_lists)
        if L.edge_lists[k].name === el.name
            L.edge_lists[k] = el
            return el
        end
    end
    push!(L.edge_lists, el)
    return el
end

"""Detach a named [`ClusterEdgeList`](@ref) from `L::ClusterPairList`."""
function detach_edge_list!(L::ClusterPairList, name::Symbol)
    filter!(e -> e.name !== name, L.edge_lists)
    return L
end

"""Retrieve a named [`ClusterEdgeList`](@ref) attached to `L::ClusterPairList` (or `nothing`)."""
function get_edge_list(L::ClusterPairList, name::Symbol)
    for e in L.edge_lists
        e.name === name && return e
    end
    return nothing
end

function _sync_edge_lists_nslot!(L::ClusterPairList)
    for el in L.edge_lists
        !el.atom_indexed && L.nslot > 0 && _resize_edge_rows!(el, L.nslot)
    end
    return nothing
end

function _grow_overflowed_edge_lists!(L::ClusterPairList, req_hint::Int)
    grew = false
    for el in L.edge_lists
        nb = Array(el.nedges_buf)
        if nb[2] != Int32(0) || Int(nb[1]) > el.edge_cap
            req = max(Int(nb[1]), req_hint, el.edge_cap + 1)
            resize_edge_list!(el, ceil(Int, 1.35 * req) + 1024)
            grew = true
        end
    end
    if !grew && !isempty(L.edge_lists)
        for el in L.edge_lists
            if req_hint > el.edge_cap
                resize_edge_list!(el, ceil(Int, 1.35 * req_hint) + 1024)
            end
        end
    end
    return nothing
end

# ---------- GPU Kernels for 2-Pass AABB-Culled Masked CSR Edge Construction ----------

function _zero_edge_deg_kernel!(deg, nedges_buf, counts)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    @inbounds begin
        if i == Int32(1)
            nedges_buf[1] = Int32(0)
            nedges_buf[2] = Int32(0)
        end
        i <= length(deg) && (deg[i] = Int32(0))
    end
    return
end

# 1-byte-per-C_8 active-slot bitset (bits 0..3 = lower J_4, bits 4..7 = upper J_4) for masked edge builds.
function _build_cl_active_c8_kernel!(cl_active, perm, active_mask, counts, nslot::Int32)
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    lane = (threadIdx().x - Int32(1)) & Int32(31)
    @inbounds begin
        ns_live = min(nslot, counts[CL_NS] * Int32(SUPER))
        act = false
        if tid <= ns_live
            p = perm[tid]
            act = (p != Int32(0)) && active_mask[p]
        end
        b = (vote_ballot_sync(0xffffffff, act) >> (lane & ~Int32(7))) & UInt32(0xff)
        c = ((tid - Int32(1)) >> Int32(3)) + Int32(1)
        if ((lane & Int32(7)) == Int32(0)) && (c <= (nslot >> Int32(3)))
            cl_active[c] = unsafe_trunc(UInt8, b)
        end
    end
    return
end

@inline function _edge_finish_overflow!(nedges_buf, counts, total::Int32, edge_cap::Int32, invalid::Bool,
                                        err_state, err_sec::Int64, ::Val{HAS_ERR}) where {HAS_ERR}
    @inbounds begin
        nedges_buf[1] = total
        counts[CL_NEDGE] = total
        if !invalid && total > edge_cap
            nedges_buf[2] = Int32(1)
            if counts[CL_ERR] == Int32(0) || counts[CL_ERR] == CL_ERR_FIXED64_OVERFLOW
                counts[CL_ERR] = CL_ERR_EDGE_CAPACITY
                counts[CL_REQ] = total
            elseif counts[CL_ERR] == CL_ERR_EDGE_CAPACITY && total > counts[CL_REQ]
                counts[CL_REQ] = total
            end
            HAS_ERR && _latch_err_state!(err_state, counts, err_sec)
        else
            nedges_buf[2] = Int32(0)
        end
    end
    return nothing
end

# 1-block exclusive scan `deg[1..n_rows]` -> `row_ptr[1..n_rows+1]` + `cursor[1..n_rows]`
# (8 elems/thread = 2048/iter, ceiling 65536 rows) with automatic `CL_ERR_EDGE_CAPACITY` + `err_state` latching.
function _edge_scan_1block_kernel!(row_ptr, cursor, deg, nedges_buf, counts,
                                   n_rows::Int32, edge_cap::Int32,
                                   err_state, err_sec::Int64, ve::Val{HAS_ERR}) where {HAS_ERR}
    t = threadIdx().x - Int32(1); lane = t & Int32(31); wid = t >> Int32(5)
    wtot = CuStaticSharedArray(Int32, 16)
    deg_c = CUDA.Const(deg)
    carry = Int32(0); ping = Int32(0)
    @inbounds begin
        invalid = _list_invalid(counts)
        t == Int32(0) && (row_ptr[1] = Int32(0))
        base = Int32(0)
        while base < n_rows
            i0 = base + (t << Int32(3)) + Int32(1)
            a0 = (!invalid && i0 <= n_rows) ? deg_c[i0] : Int32(0)
            a1 = (!invalid && (i0 + Int32(1)) <= n_rows) ? deg_c[i0 + Int32(1)] : Int32(0)
            a2 = (!invalid && (i0 + Int32(2)) <= n_rows) ? deg_c[i0 + Int32(2)] : Int32(0)
            a3 = (!invalid && (i0 + Int32(3)) <= n_rows) ? deg_c[i0 + Int32(3)] : Int32(0)
            a4 = (!invalid && (i0 + Int32(4)) <= n_rows) ? deg_c[i0 + Int32(4)] : Int32(0)
            a5 = (!invalid && (i0 + Int32(5)) <= n_rows) ? deg_c[i0 + Int32(5)] : Int32(0)
            a6 = (!invalid && (i0 + Int32(6)) <= n_rows) ? deg_c[i0 + Int32(6)] : Int32(0)
            a7 = (!invalid && (i0 + Int32(7)) <= n_rows) ? deg_c[i0 + Int32(7)] : Int32(0)
            p0 = a0; p1 = p0 + a1; p2 = p1 + a2; p3 = p2 + a3
            p4 = p3 + a4; p5 = p4 + a5; p6 = p5 + a6; p7 = p6 + a7
            x = p7
            for off in (UInt32(1), UInt32(2), UInt32(4), UInt32(8), UInt32(16))
                y = shfl_up_sync(0xffffffff, x, off)
                lane >= unsafe_trunc(Int32, off) && (x += y)
            end
            ewarp = x - p7; wbase = ping * Int32(8)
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
            if i0 <= n_rows;              cursor[i0]              = pref;      row_ptr[i0 + Int32(1)] = pref + p0; end
            if (i0 + Int32(1)) <= n_rows; cursor[i0 + Int32(1)]   = pref + p0; row_ptr[i0 + Int32(2)] = pref + p1; end
            if (i0 + Int32(2)) <= n_rows; cursor[i0 + Int32(2)]   = pref + p1; row_ptr[i0 + Int32(3)] = pref + p2; end
            if (i0 + Int32(3)) <= n_rows; cursor[i0 + Int32(3)]   = pref + p2; row_ptr[i0 + Int32(4)] = pref + p3; end
            if (i0 + Int32(4)) <= n_rows; cursor[i0 + Int32(4)]   = pref + p3; row_ptr[i0 + Int32(5)] = pref + p4; end
            if (i0 + Int32(5)) <= n_rows; cursor[i0 + Int32(5)]   = pref + p4; row_ptr[i0 + Int32(6)] = pref + p5; end
            if (i0 + Int32(6)) <= n_rows; cursor[i0 + Int32(6)]   = pref + p5; row_ptr[i0 + Int32(7)] = pref + p6; end
            if (i0 + Int32(7)) <= n_rows; cursor[i0 + Int32(7)]   = pref + p6; row_ptr[i0 + Int32(8)] = pref + p7; end
            carry += wtot[wbase + Int32(8)]; ping = Int32(1) - ping; base += Int32(2048)
        end
        t == Int32(0) && _edge_finish_overflow!(nedges_buf, counts, carry, edge_cap, invalid, err_state, err_sec, ve)
    end
    return
end

function _edge_scan_1block_kernel!(row_ptr, cursor, deg, nedges_buf, counts,
                                   n_rows::Int32, edge_cap::Int32)
    _edge_scan_1block_kernel!(row_ptr, cursor, deg, nedges_buf, counts, n_rows, edge_cap, counts, Int64(0), Val(false))
    return
end

function _edge_offsets_kernel!(row_ptr, cursor, incl, deg, nedges_buf, counts,
                               n_rows::Int32, edge_cap::Int32,
                               err_state, err_sec::Int64, ve::Val{HAS_ERR}) where {HAS_ERR}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > n_rows && return
    @inbounds begin
        i == Int32(1) && (row_ptr[1] = Int32(0))
        v = incl[i]
        row_ptr[i + Int32(1)] = v
        cursor[i] = v - deg[i]
        i == n_rows && _edge_finish_overflow!(nedges_buf, counts, v, edge_cap, _list_invalid(counts), err_state, err_sec, ve)
    end
    return
end

function _edge_offsets_kernel!(row_ptr, cursor, incl, deg, nedges_buf, counts,
                               n_rows::Int32, edge_cap::Int32)
    _edge_offsets_kernel!(row_ptr, cursor, incl, deg, nedges_buf, counts, n_rows, edge_cap, counts, Int64(0), Val(false))
    return
end

# 2-pass AABB-culled CSR edge builder walking working tiles `(sci, cjw, m8w)`:
# Pass 1 (`FILL=false`): `cl_active` pre-cull, AABB cull, popcnt-aggregated `deg`, writes `m_edge`.
# Pass 2 (`FILL=true`): reads `m_edge` (skips empty tiles & AABB), warp-aggregated `cursor` claims!
@inline function _edge_pass_body!(deg, cursor, col_idx, shift_id, edge_vec, edge_cap::Int32, nedges_buf,
                                  posq, xs, ys, zs, bb_lo, bb_hi, perm, active_mask,
                                  sci, cjw, m8w, counts, cl_active, m_edge,
                                  box::Union{NTuple{3,T},AbstractVector{T}}, re2::T,
                                  ::Val{FILL}, ::Val{USE_POSQ}, ::Val{DIRECTED},
                                  ::Val{HAS_MASK}, ::Val{STORE_SH}, ::Val{STORE_VEC},
                                  ::Val{ATOM_IDX}, ::Val{USE_CL_ACT}, ::Val{USE_MEDGE}) where {T,FILL,USE_POSQ,DIRECTED,HAS_MASK,STORE_SH,STORE_VEC,ATOM_IDX,USE_CL_ACT,USE_MEDGE}
    S = blockIdx().y - Int32(1)
    part = blockIdx().x - Int32(1)
    @inbounds begin
        (S >= counts[CL_NS] || _list_invalid(counts)) && return
        FILL && (nedges_buf[2] != Int32(0)) && return
        e0, eb = _sci_range(sci, S + Int32(1))
    end
    e = e0 + Int32(1) + part
    e > eb && return

    tid = threadIdx().x - Int32(1)
    wid = tid >> Int32(5); lane = tid & Int32(31)
    ti = lane & Int32(7); tj_loc = lane >> Int32(3)
    wj = wid

    s_xy  = CuStaticSharedArray(NTuple{4,T}, SUPER)
    s_uid = CuStaticSharedArray(Int32, SUPER)
    need_aabb = (!FILL || !USE_MEDGE) && USE_POSQ
    s_ilo = CuStaticSharedArray(NTuple{4,Float32}, need_aabb ? CLUSTER : 1)
    s_ihi = CuStaticSharedArray(NTuple{4,Float32}, need_aabb ? CLUSTER : 1)
    s_sh  = CuStaticSharedArray(NTuple{4,T}, USE_POSQ ? 27 : 1)
    s_am  = CuStaticSharedArray(UInt8, CLUSTER)

    Lx, Ly, Lz = _box_lengths_T(T, box)
    iLx = one(T) / Lx; iLy = one(T) / Ly; iLz = one(T) / Lz

    perm_c = CUDA.Const(perm); cjw_c = CUDA.Const(cjw); m8w_c = CUDA.Const(m8w)
    HAS_MASK && (active_mask = CUDA.Const(active_mask))
    USE_CL_ACT && (cl_active = CUDA.Const(cl_active))

    @inbounds begin
        a_loc = tid + Int32(1)
        a = S * Int32(SUPER) + a_loc
        p_id = perm_c[a]
        act = (p_id != Int32(0)) && (!HAS_MASK || active_mask[p_id])
        s_uid[a_loc] = act ? (ATOM_IDX ? p_id : a) : Int32(0)
        if USE_POSQ
            pq = _ldg_v4f32(posq, a)
            px = act ? pq[1] : NaN32; py = act ? pq[2] : NaN32; pz = act ? pq[3] : NaN32
            s_xy[a_loc] = (T(px), T(py), T(pz), zero(T))
            if need_aabb
                lx = act ? px : Inf32; ux = act ? px : -Inf32
                ly = act ? py : Inf32; uy = act ? py : -Inf32
                lz = act ? pz : Inf32; uz = act ? pz : -Inf32
                for off in (UInt32(1), UInt32(2), UInt32(4))
                    lx = _fmin(lx, shfl_xor_sync(0xffffffff, lx, off))
                    ux = _fmax(ux, shfl_xor_sync(0xffffffff, ux, off))
                    ly = _fmin(ly, shfl_xor_sync(0xffffffff, ly, off))
                    uy = _fmax(uy, shfl_xor_sync(0xffffffff, uy, off))
                    lz = _fmin(lz, shfl_xor_sync(0xffffffff, lz, off))
                    uz = _fmax(uz, shfl_xor_sync(0xffffffff, uz, off))
                end
                if (lane & Int32(7)) == Int32(0)
                    c_id = (tid >> Int32(3)) + Int32(1)
                    s_ilo[c_id] = (lx, ly, lz, 0.0f0)
                    s_ihi[c_id] = (ux, uy, uz, 0.0f0)
                end
            end
            tid < Int32(27) && (s_sh[tid + Int32(1)] = _shift_vec_box(T, tid, box))
        else
            s_xy[a_loc] = act ? (xs[a], ys[a], zs[a], zero(T)) : (T(NaN), T(NaN), T(NaN), zero(T))
        end
        ab = (vote_ballot_sync(0xffffffff, act) >> (lane & ~Int32(7))) & UInt32(0xff)
        (lane & Int32(7)) == Int32(0) && (s_am[(tid >> Int32(3)) + Int32(1)] = unsafe_trunc(UInt8, ab))
    end
    sync_threads()

    act_c8_mask = UInt32(0)
    @inbounds Base.Cartesian.@nexprs 8 c -> begin
        s_am[c] != UInt8(0) && (act_c8_mask |= UInt32(1) << Int32(c - 1))
    end
    act_c8_mask == UInt32(0) && return

    S8 = S * Int32(CLUSTER)
    re2_f32 = Float32(re2)
    re2_rej = muladd(1.0f-4, re2_f32, re2_f32) + 1.0f-6
    row_lane_mask = UInt32(0x01010101) << ti
    col_lane_mask = UInt32(0x000000ff) << (tj_loc << Int32(3))
    lower_lanes = (UInt32(1) << lane) - UInt32(1)
    @inbounds while e <= eb
        m_idx = Int32(2) * e - Int32(1) + wj
        imask = (FILL && USE_MEDGE) ? UInt32(m_edge[m_idx]) : (UInt32(m8w_c[m_idx]) & act_c8_mask)
        surv_e = UInt8(0)
        if vote_any_sync(0xffffffff, imask != UInt32(0))
            ent = cjw_c[e]
            cj = Int32(ent >> Int32(6))
            sh_id = Int32((ent >> Int32(1)) & UInt32(31))
            if !FILL && USE_CL_ACT
                ((cl_active[cj + Int32(1)] >> (wj << Int32(2))) & UInt8(0x0f)) == UInt8(0) && (imask = UInt32(0))
            end
            if need_aabb && (sh_id < Int32(27)) && (imask != UInt32(0))
                sh = s_sh[sh_id + Int32(1)]
                jh = cj * Int32(2) + wj + Int32(1)
                jlo = _ldg_v4f32(bb_lo, jh); jhi = _ldg_v4f32(bb_hi, jh)
                jlx = jlo[1] + Float32(sh[1]); jly = jlo[2] + Float32(sh[2]); jlz = jlo[3] + Float32(sh[3])
                jux = jhi[1] + Float32(sh[1]); juy = jhi[2] + Float32(sh[2]); juz = jhi[3] + Float32(sh[3])
                if isnan(jlx)
                    imask = UInt32(0)
                else
                    surv = UInt32(0); mc = imask
                    while mc != UInt32(0)
                        c0 = unsafe_trunc(Int32, trailing_zeros(mc)); mc &= mc - UInt32(1)
                        ilo = s_ilo[c0 + Int32(1)]; ihi = s_ihi[c0 + Int32(1)]
                        gx = _fmax(0.0f0, _fmax(ilo[1] - jux, jlx - ihi[1]))
                        gy = _fmax(0.0f0, _fmax(ilo[2] - juy, jly - ihi[2]))
                        gz = _fmax(0.0f0, _fmax(ilo[3] - juz, jlz - ihi[3]))
                        muladd(gx, gx, muladd(gy, gy, gz * gz)) < re2_rej && (surv |= UInt32(1) << c0)
                    end
                    imask = surv
                end
            end
            if vote_any_sync(0xffffffff, imask != UInt32(0))
                tj = (wj << Int32(2)) + tj_loc
                js = cj * Int32(CLUSTER) + tj + Int32(1)
                jp_id = perm_c[js]
                j_act = (jp_id != Int32(0)) && (!HAS_MASK || active_mask[jp_id])
                if vote_any_sync(0xffffffff, j_act)
                    uj = j_act ? (ATOM_IDX ? jp_id : js) : Int32(0)
                    if USE_POSQ
                        jpq = _ldg_v4f32(posq, js)
                        xj = T(jpq[1]); yj = T(jpq[2]); zj = T(jpq[3])
                        if sh_id < Int32(27)
                            sh = s_sh[sh_id + Int32(1)]
                            xj += sh[1]; yj += sh[2]; zj += sh[3]
                        end
                    else
                        xj = xs[js]; yj = ys[js]; zj = zs[js]
                    end
                    use_mic = !USE_POSQ || (sh_id == Int32(27))
                    deg_j = Int32(0)
                    sh_fwd = STORE_SH ? UInt8(sh_id) : UInt8(0)
                    sh_rev = STORE_SH ? (sh_id < Int32(27) ? UInt8(26 - Int(sh_id)) : UInt8(27)) : UInt8(0)
                    mc = imask
                    while mc != UInt32(0)
                        c0 = unsafe_trunc(Int32, trailing_zeros(mc)); mc &= mc - UInt32(1)
                        ii = c0 * Int32(8) + ti + Int32(1)
                        ui = s_uid[ii]
                        hit = false
                        dx = zero(T); dy = zero(T); dz = zero(T); r2 = zero(T)
                        if (ui != Int32(0)) & j_act & ((cj != S8 + c0) | (tj > ti))
                            xi, yi, zi, _ = s_xy[ii]
                            dx = xi - xj; dy = yi - yj; dz = zi - zj
                            if use_mic
                                if _is_triclinic_box(box)
                                    dx, dy, dz = _mic_vec_box(T, dx, dy, dz, box)
                                else
                                    dx = muladd(-Lx, round(dx * iLx), dx)
                                    dy = muladd(-Ly, round(dy * iLy), dy)
                                    dz = muladd(-Lz, round(dz * iLz), dz)
                                end
                            end
                            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                            hit = (r2 > zero(T)) & (r2 < re2)
                        end
                        ballot = vote_ballot_sync(0xffffffff, hit)
                        if ballot != UInt32(0)
                            if !FILL
                                di_c = unsafe_trunc(Int32, count_ones(ballot & row_lane_mask))
                                (tj_loc == Int32(0)) & (di_c != Int32(0)) && (Definitions.@red deg[ui] += di_c)
                                DIRECTED && (ti == Int32(0)) && (deg_j += unsafe_trunc(Int32, count_ones(ballot & col_lane_mask)))
                                USE_MEDGE && (surv_e |= UInt8(1) << c0)
                            else
                                r_mask = ballot & row_lane_mask
                                r_lead = r_mask != UInt32(0) ? unsafe_trunc(Int32, trailing_zeros(r_mask)) : Int32(0)
                                base_i = (hit & (lane == r_lead)) ? _fetch_add!(pointer(cursor, ui), unsafe_trunc(Int32, count_ones(r_mask))) : Int32(0)
                                base_i = shfl_sync(0xffffffff, base_i, r_lead + Int32(1))
                                if hit
                                    p_i = base_i + unsafe_trunc(Int32, count_ones(r_mask & lower_lanes)) + Int32(1)
                                    if p_i <= edge_cap
                                        col_idx[p_i] = uj
                                        STORE_SH && (shift_id[p_i] = sh_fwd)
                                        STORE_VEC && (edge_vec[p_i] = (-dx, -dy, -dz, r2))
                                    end
                                end
                                if DIRECTED
                                    c_mask = ballot & col_lane_mask
                                    c_lead = c_mask != UInt32(0) ? unsafe_trunc(Int32, trailing_zeros(c_mask)) : Int32(0)
                                    base_j = (hit & (lane == c_lead)) ? _fetch_add!(pointer(cursor, uj), unsafe_trunc(Int32, count_ones(c_mask))) : Int32(0)
                                    base_j = shfl_sync(0xffffffff, base_j, c_lead + Int32(1))
                                    if hit
                                        p_j = base_j + unsafe_trunc(Int32, count_ones(c_mask & lower_lanes)) + Int32(1)
                                        if p_j <= edge_cap
                                            col_idx[p_j] = ui
                                            STORE_SH && (shift_id[p_j] = sh_rev)
                                            STORE_VEC && (edge_vec[p_j] = (dx, dy, dz, r2))
                                        end
                                    end
                                end
                            end
                        end
                    end
                    !FILL && DIRECTED && (ti == Int32(0)) && (deg_j != Int32(0)) && (Definitions.@red deg[uj] += deg_j)
                end
            end
        end
        !FILL && USE_MEDGE && (lane == Int32(0)) && (m_edge[m_idx] = surv_e)
        e += gridDim().x
        wj = wj ⊻ Int32(1)
    end
    return
end

function _edge_pass_kernel!(deg, cursor, col_idx, shift_id, edge_vec, edge_cap::Int32, nedges_buf,
                            posq, xs, ys, zs, bb_lo, bb_hi, perm, active_mask,
                            sci, cjw, m8w, counts, cl_active, m_edge,
                            box::Union{NTuple{3,T},AbstractVector{T}}, re2::T,
                            vf::Val{FILL}, vp::Val{USE_POSQ}, vd::Val{DIRECTED},
                            vm::Val{HAS_MASK}, vs::Val{STORE_SH}, vv::Val{STORE_VEC},
                            va::Val{ATOM_IDX}, vc::Val{USE_CL_ACT}, vme::Val{USE_MEDGE}) where {T,FILL,USE_POSQ,DIRECTED,HAS_MASK,STORE_SH,STORE_VEC,ATOM_IDX,USE_CL_ACT,USE_MEDGE}
    _edge_pass_body!(deg, cursor, col_idx, shift_id, edge_vec, edge_cap, nedges_buf,
                     posq, xs, ys, zs, bb_lo, bb_hi, perm, active_mask,
                     sci, cjw, m8w, counts, cl_active, m_edge, box, re2,
                     vf, vp, vd, vm, vs, vv, va, vc, vme)
    return
end

# Legacy 28-arg signature (backward compatibility for tests compiling `_edge_pass_kernel!`).
function _edge_pass_kernel!(deg, cursor, col_idx, shift_id, edge_vec, edge_cap::Int32, nedges_buf,
                            posq, xs, ys, zs, bb_lo, bb_hi, perm, active_mask,
                            sciw, cjw, m8w, counts,
                            box::Union{NTuple{3,T},AbstractVector{T}}, re2::T,
                            vf::Val{FILL}, vp::Val{USE_POSQ}, vd::Val{DIRECTED},
                            vm::Val{HAS_MASK}, vs::Val{STORE_SH}, vv::Val{STORE_VEC},
                            va::Val{ATOM_IDX}) where {T,FILL,USE_POSQ,DIRECTED,HAS_MASK,STORE_SH,STORE_VEC,ATOM_IDX}
    _edge_pass_body!(deg, cursor, col_idx, shift_id, edge_vec, edge_cap, nedges_buf,
                     posq, xs, ys, zs, bb_lo, bb_hi, perm, active_mask,
                     sciw, cjw, m8w, counts, m8w, m8w, box, re2,
                     vf, vp, vd, vm, vs, vv, va, Val(false), Val(false))
    return
end

# ---------- Top-Level Device CSR Edge List Builders ----------

"""
    enqueue_build_edges!(L::ClusterPairList{T}, el::ClusterEdgeList{T}; geom=L.geom, aabb_ready=false, err_state=nothing, err_sec=0)

CUDA-graph-capturable 2-pass AABB-culled GPU builder populating `el` directly from `L`'s
working tile list. Uses `cl_active` pre-culling, Pass-1 `m_edge` tile masks, warp-aggregated
Pass-2 `cursor` claims, and 65536-row 1-block prefix scan with optional `err_state` latching.
"""
function enqueue_build_edges!(L::ClusterPairList{T}, el::ClusterEdgeList{T};
                              geom=L.geom, aabb_ready::Bool=false,
                              err_state=nothing, err_sec::Int64=Int64(0)) where {T}
    L.NSmax == 0 && return nothing
    (T === Float32 && L.c_size == Int32(4)) &&
        return _enqueue_build_edges_c4!(L, el; geom=geom, aabb_ready=aabb_ready, err_state=err_state, err_sec=err_sec)
    n_rows = el.n_rows
    re2 = (el.r_edge + el.r_skin)^2
    use_posq = (T === Float32) && (length(L.posq) == L.nslot) && (length(L.bb_lo) == 2 * CLUSTER * L.NSmax)
    if use_posq && !aabb_ready
        th_b, bl_b = _launch1(L.nslot)
        @cuda threads=th_b blocks=bl_b _update_bbox_f32_kernel!(
            L.bb_lo, L.bb_hi, L.cntc, L.posq, Int32(CLUSTER * L.NSmax), Int32(L.NSmax))
    end
    th_z, bl_z = _launch1(n_rows)
    @cuda threads=th_z blocks=bl_z _zero_edge_deg_kernel!(el.deg, el.nedges_buf, L.counts)
    has_mask = el.atom_active_mask !== nothing
    mask_arg = has_mask ? el.atom_active_mask : L.ones
    use_cl_act = has_mask && (length(L.cl_active) >= CLUSTER * L.NSmax)
    if use_cl_act
        @cuda threads=256 blocks=cld(L.nslot, 256) _build_cl_active_c8_kernel!(
            L.cl_active, L.perm, el.atom_active_mask, L.counts, Int32(L.nslot))
    end
    cl_act_arg = use_cl_act ? L.cl_active : L.m8w
    m_edge = _ensure_edge_mask!(el, 2 * L.necap)
    ks = Int(clamp(cld(16 * max(_device_caps()[1], 1), max(L.NSmax, 1)), 1, 8))
    sci_arg = _wlist_sci(L)
    has_err = err_state !== nothing; err_arg = has_err ? err_state : L.counts
    common = (el.deg, el.cursor, el.col_idx, el.shift_id, el.edge_vec, Int32(el.edge_cap), el.nedges_buf,
              L.posq, L.xs, L.ys, L.zs, L.bb_lo, L.bb_hi, L.perm, mask_arg,
              sci_arg, L.cjw, L.m8w, L.counts, cl_act_arg, m_edge, geom, re2)
    flags = (Val(use_posq), Val(el.directed), Val(has_mask), Val(el.store_shifts),
             Val(el.store_vectors), Val(el.atom_indexed), Val(use_cl_act), Val(true))
    @cuda threads=SUPER blocks=(ks, L.NSmax) _edge_pass_kernel!(common..., Val(false), flags...)
    if n_rows <= 65536
        @cuda threads=256 blocks=1 _edge_scan_1block_kernel!(
            el.row_ptr, el.cursor, el.deg, el.nedges_buf, L.counts, Int32(n_rows), Int32(el.edge_cap),
            err_arg, err_sec, Val(has_err))
    else
        incl = scan!(el.scan_tmp, el.deg)
        @cuda threads=th_z blocks=bl_z _edge_offsets_kernel!(
            el.row_ptr, el.cursor, incl, el.deg, el.nedges_buf, L.counts, Int32(n_rows), Int32(el.edge_cap),
            err_arg, err_sec, Val(has_err))
    end
    @cuda threads=SUPER blocks=(ks, L.NSmax) _edge_pass_kernel!(common..., Val(true), flags...)
    return nothing
end

"""Rebuild all (or only exact `r_skin == 0`) attached [`ClusterEdgeList`](@ref)s on `L`."""
function enqueue_build_all_edges!(L::ClusterPairList; only_exact::Bool=false,
                                  geom=L.geom, aabb_ready::Bool=false,
                                  err_state=nothing, err_sec::Int64=Int64(0))
    isempty(L.edge_lists) && return nothing
    ready = aabb_ready
    for el in L.edge_lists
        only_exact && el.r_skin > zero(el.r_skin) && continue
        enqueue_build_edges!(L, el; geom=geom, aabb_ready=ready, err_state=err_state, err_sec=err_sec)
        ready = true
    end
    return nothing
end
