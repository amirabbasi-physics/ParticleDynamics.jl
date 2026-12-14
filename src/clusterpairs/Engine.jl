# =========================
#   Engine: Top-Level List Maintenance, Force Orchestration, Exclusions & Accessors
# =========================

function _rebuild!(eng::ClusterPairEngine{T}, rx, ry, rz, box; typ=_seg_typ_arg(eng)) where {T}
    L = eng.list
    setup!(eng, box; rz=rz)
    n = L.nbuild
    spad = _safe_pad(eng)
    build!(L, rx, ry, rz; exo=eng.exo, exj=eng.exj, exs=eng.exs, exlj=eng.exlj, disp=eng.dispersion, coul=eng.coulomb,
           safe_pad=spad, typ=typ, has_lj_t=eng.has_lj_t, role_sort=eng.role_sort,
           dual_roles=eng.dual_roles, role_of_type=eng.role_of_type)
    # staged path: boundary check of the outer-list capacity after every build
    while ensure_capacity!(L)
        build!(L, rx, ry, rz; exo=eng.exo, exj=eng.exj, exs=eng.exs, exlj=eng.exlj, disp=eng.dispersion, coul=eng.coulomb,
               safe_pad=spad, typ=typ, has_lj_t=eng.has_lj_t, role_sort=eng.role_sort,
               dual_roles=eng.dual_roles, role_of_type=eng.role_of_type)
    end
    L.nbuild = n + 1                   # one logical build, however often it was resized
    return nothing
end

"""
    update_list!(eng, rx, ry, rz, q, typ, box) -> Symbol

Keep the list valid for the current coordinates and pack them in cluster
order. Returns `:built`, `:pruned` or `:kept`.
"""
function update_list!(eng::ClusterPairEngine{T}, rx, ry, rz, q, typ, box) where {T}
    L = eng.list
    action = :kept
    box_changed = if box isa TriclinicBox3
        bt = Definitions.triclinic_box_from_geom(box, T)
        tri = !Definitions.is_orthorhombic(bt)
        L.triclinic != tri || (tri ? (L.box_tri != bt) : (L.box != (bt.ax, bt.by, bt.cz)))
    else
        L.triclinic || L.box != T.(box)
    end
    if L.nbuild == 0 || box_changed
        _rebuild!(eng, rx, ry, rz, box; typ=typ)
        action = :built
    else
        action = list_action(L, rx, ry, rz, eng.skin / 2, eng.prune_buffer / 2)
        action === :built && _rebuild!(eng, rx, ry, rz, box; typ=typ)
    end
    _pack!(eng, rx, ry, rz, q, typ)
    if action !== :kept
        request_prune!(L)              # the next force pass prunes the full list
        mark_pruned!(L, rx, ry, rz)
    end
    return action
end

"""
    compute!(eng, rx, ry, rz, q, typ, fx, fy, fz, Epot, V, box, compute_energy)

Overwrite the force slot (and, with energies, `Epot` and the per-particle
virial rows) with the short-range nonbonded forces: Lennard-Jones, real-space
Coulomb including exclusion corrections and the Coulomb self energy.
"""
function compute!(eng::ClusterPairEngine{T}, rx, ry, rz, q, typ, fx, fy, fz, Epot, V, box,
                  compute_energy::Bool) where {T}
    update_list!(eng, rx, ry, rz, q, typ, box)
    compute_forces!(eng, rx, ry, rz, q, fx, fy, fz, Epot, V, compute_energy)
    return nothing
end

"""
    compute_forces!(eng, rx, ry, rz, q, fx, fy, fz, Epot, V, compute_energy)

The force part of [`compute!`](@ref) for a list already updated and packed by
[`update_list!`](@ref) at the current coordinates.
"""
function compute_forces!(eng::ClusterPairEngine{T}, rx, ry, rz, q, fx, fy, fz, Epot, V,
                         compute_energy::Bool) where {T}
    L = eng.list
    if L.prune_pending
        enqueue_pairs!(eng, compute_energy, Val(true))     # whole list, writing the pruned tile masks
        L.prune_pending && finish_prune!(L)                # then compact if not already fused
    else
        enqueue_pairs!(eng, compute_energy, Val(false))
    end
    enqueue_scatter!(eng, rx, ry, rz, q, fx, fy, fz, Epot, V, compute_energy)
    return nothing
end

# ---------- bond-exclusion CSR construction ----------

function _exception_rows_lj(::Type{T}, N::Int, pairs_slots) where {T}
    counts = zeros(Int32, N)
    for (i, j, _, _) in pairs_slots
        counts[i] += 1
        counts[j] += 1
    end
    offsets = Vector{Int32}(undef, N + 1)
    offsets[1] = 1
    for i in 1:N
        offsets[i + 1] = offsets[i] + counts[i]
    end
    cursor = copy(offsets[1:N])
    js = Vector{Int32}(undef, offsets[end] - 1)
    sc = Vector{T}(undef, offsets[end] - 1)
    slj = Vector{T}(undef, offsets[end] - 1)
    for (i, j, c, l) in pairs_slots
        js[cursor[i]] = j; sc[cursor[i]] = T(c); slj[cursor[i]] = T(l); cursor[i] += 1
        js[cursor[j]] = i; sc[cursor[j]] = T(c); slj[cursor[j]] = T(l); cursor[j] += 1
    end
    return CuArray(offsets), CuArray(js), CuArray(sc), CuArray(slj)
end

"""
    bond_exclusion_rows(T, N, bonded, exceptions; coulomb, typ, lj_exceptions=()) -> (exceptions, corrections)

Exclusion rows and corrections for Lennard-Jones exclusions and per-pair LJ scaling
on one tile mask shared with the Coulomb exceptions. `bonded` are `(i, j)` pairs whose
LJ term is excluded (`lj_scale = 0`, storage indices), `exceptions` are Coulomb
`(i, j, coul_scale)` pairs, and `lj_exceptions` are explicit `(i, j, lj_scale)` pairs
(overriding `bonded` if both list a pair). The mask covers the union `M`; with
`lj_excluded = true` the cluster kernel drops direct-space LJ (and cancels minimum-image
dispersion mesh if `DISP = true`) for every masked pair, and:

- each pair in `M` carries both its Coulomb scale `exs` and its LJ scale `exlj` in the
  symmetric CSR rows `(exo, exj, exs, exlj)`;
- `_lj_restore_kernel!` evaluates `lj_scale` times the pair's LJ interaction (zero pairs
  are skipped in-list; out-of-list dispersion pairs with `lj_scale ≠ 1` are corrected);
- a masked pair that is not a Coulomb exception keeps its full Coulomb term: scale 1
  (exact forces) plus the potential shift it would carry as an ordinary pair
  (`corrections.coul_shift`, energy only). Without `coulomb` its Coulomb scale is 0.
"""
function bond_exclusion_rows(::Type{T}, N::Integer, bonded, exceptions; coulomb::Bool, typ,
                             lj_exceptions=()) where {T}
    key(i, j) = i < j ? (Int32(i), Int32(j)) : (Int32(j), Int32(i))
    B = Set{Tuple{Int32,Int32}}(key(i, j) for (i, j) in bonded)
    C = Dict{Tuple{Int32,Int32},Float64}(key(i, j) => Float64(s) for (i, j, s) in exceptions)
    L = Dict{Tuple{Int32,Int32},Float64}(key(i, j) => Float64(s) for (i, j, s) in lj_exceptions)
    allkeys = sort!(collect(union(B, keys(C), keys(L))))
    pairs = Vector{Tuple{Int32,Int32,Float64,Float64}}(undef, length(allkeys))
    restore = Tuple{Int32,Int32}[]
    for (idx, k) in enumerate(allkeys)
        hasc = haskey(C, k)
        sc = hasc ? C[k] : (coulomb ? 1.0 : 0.0)
        (!hasc && coulomb) && push!(restore, k)
        slj = haskey(L, k) ? L[k] : (k in B ? 0.0 : 1.0)
        pairs[idx] = (k[1], k[2], sc, slj)
    end
    rows(v) = isempty(v) ? nothing : (CuVector{Int32}(first.(v)), CuVector{Int32}(last.(v)))
    exo, exj, exs, exlj = _exception_rows_lj(T, Int(N), pairs)
    return (exo, exj, exs, exlj), (coul_shift=rows(restore), typ=typ)
end

# ---------- diagnostics & engine accessors ----------

"""
    mesh_order(eng) -> CuVector{Int32}

Particles in cluster order, a spatially sorted traversal for mesh spreading
and gathering.
"""
mesh_order(eng::ClusterPairEngine) = eng.list.order

"""
    statistics(eng) -> NamedTuple

Super-clusters, outer and working list entries, and pair evaluations per
particle of the working list.
"""
function statistics(eng::ClusterPairEngine)
    L = eng.list
    c = Array(L.counts)
    nw = L.ranged_work ? Int(c[CL_NW]) : Int(Array(L.sciw)[Int(c[CL_NS]) + 1])
    is_c4 = L.c_size == Int32(4)
    bits = sum(count_ones, Array(L.m8w)[1:(is_c4 ? nw : 2nw)]; init=0)
    return (superclusters=Int(c[CL_NS]), outer_entries=Int(c[CL_NE]), entries=nw,
            # staged (host) plus device-decided (graph engine) totals
            pairs_per_particle=(is_c4 ? 16 : 32) * bits / max(L.N, 1), builds=L.nbuild + Int(c[CL_NBUILD]),
            prunes=L.nprune + Int(c[CL_NPRUNE]),
            scaled_pairs=Int(c[CL_NP]), lj_scaled_pairs=Int(c[CL_NLJ]), outer_capacity=L.necap)
end

@inline mesh_perm(eng::ClusterPairEngine) = eng.list.perm
@inline mesh_nsup_src(eng::ClusterPairEngine) = (eng.list.counts, CL_NS_MESH)
@inline engine_geom(eng::ClusterPairEngine) = eng.list.geom
@inline set_engine_geom!(eng::ClusterPairEngine, g) = (eng.list.geom = g)
@inline set_engine_box!(eng::ClusterPairEngine, box) = (eng.list.box = box)
@inline engine_rlist(eng::ClusterPairEngine) = eng.list.rlist
@inline engine_nstlist(eng::ClusterPairEngine) = eng.list.nstlist
@inline engine_nstprune(eng::ClusterPairEngine) = eng.list.nstprune
@inline set_intervals!(eng::ClusterPairEngine, nl::Integer, np::Integer) =
    (eng.list.nstlist = Int32(nl); eng.list.nstprune = Int32(np); nothing)
@inline request_rebuild!(eng::ClusterPairEngine) = request_build!(eng.list)
@inline engine_counts(eng::ClusterPairEngine) = eng.list.counts
@inline engine_capacity_sig(eng::ClusterPairEngine) = (eng.list.necap, eng.list.slow_cap, 0, 0)

# ---------- Prune Dispatch & Matrix Convenience Overloads ----------

@inline function _scan_sciw!(L::ClusterPairList, sciw, NS::Int)
    if NS <= 65536
        @cuda threads=256 blocks=1 _scan_sciw_1block_kernel!(sciw, L.cntc, Int32(NS))
    else
        incl = scan!(L.scan_sc, L.cntc); t, b = _launch1(NS)
        @cuda threads=t blocks=b _offsets_kernel!(sciw, incl)
    end
    return nothing
end

function _enqueue_fused_prune_c8!(eng::ClusterPairEngine{Float32}, rx, ry, rz, geom, rp::Float32,
                                  scw_off, scw_len, cjw, m8w, m8w_fast, xidw, slow_tiles,
                                  do_mark::Bool, aabb_ready::Bool, do_split::Bool,
                                  err_arg, err_sec::Int64, has_err::Bool, cond_flag, cond_idx::Int32,
                                  vnw::Val{NW_IDX}, vns::Val{NSLOW_IDX}) where {NW_IDX,NSLOW_IDX}
    L = eng.list; NS = L.NSmax; ranged = L.ranged_outer; tri = _is_triclinic_box(geom)
    off_arg = ranged ? L.sc_off : L.scio; len_arg = ranged ? L.sc_len : L.scio
    dr = eng.dual_roles; has_roles = dr !== nothing && dr.active
    rp_L = has_roles ? Float32(dr.rp_L) : rp
    rp_E = has_roles ? Float32(dr.rp_E) : rp
    rp_M = has_roles ? Float32(dr.rp_M) : rp
    if !aabb_ready || do_mark
        th, bl = _launch1(max(!aabb_ready ? L.nslot : 0, do_mark ? L.N : 0))
        @cuda threads=th blocks=bl _update_bbox_mark_f32_kernel!(
            L.bb_lo, L.bb_hi, L.px0, L.py0, L.pz0, L.counts, L.posq, rx, ry, rz,
            Int32(CLUSTER * NS), Int32(L.N), Val(!aabb_ready), Val(do_mark),
            vnw, vns, Val(do_split), cond_flag, cond_idx)
    else
        @cuda threads=1 blocks=1 _zero_work_counts_kernel!(L.counts, vnw, vns, Val(do_split), cond_flag, cond_idx)
    end
    @cuda threads=256 blocks=NS _prune_compact_split_c8_kernel!(
        scw_off, scw_len, cjw, m8w, m8w_fast, xidw, slow_tiles, Int32(L.slow_cap),
        L.m8o, L.posq, L.bb_lo, L.bb_hi, off_arg, len_arg, L.cjf, L.m8f, L.xido, L.masks, L.counts,
        geom, rp_L, rp_E, rp_M, L.cluster_has_lj, L.sc_has_lj, Int32(L.necap),
        err_arg, err_sec, cond_flag, cond_idx, Val(do_split), Val(ranged), Val(tri), Val(has_roles),
        Val(has_err), vnw, vns)
    return nothing
end

function _enqueue_fused_prune_c4!(eng::ClusterPairEngine{Float32}, rx, ry, rz, geom, rp::Float32,
                                  scw_off, scw_len, cjw, m8w, m8w_fast, xidw, slow_tiles,
                                  do_mark::Bool, aabb_ready::Bool, do_split::Bool,
                                  err_arg, err_sec::Int64, has_err::Bool, cond_flag, cond_idx::Int32,
                                  vnw::Val{NW_IDX}, vns::Val{NSLOW_IDX}) where {NW_IDX,NSLOW_IDX}
    L = eng.list; NS = L.NSmax; tri = _is_triclinic_box(geom)
    if !aabb_ready || do_mark
        th, bl = _launch1(max(!aabb_ready ? L.nslot : 0, do_mark ? L.N : 0))
        @cuda threads=th blocks=bl _update_bbox_mark_f32_kernel!(
            L.bb_lo, L.bb_hi, L.px0, L.py0, L.pz0, L.counts, L.posq, rx, ry, rz,
            Int32(L.nslot >> 3), Int32(L.N), Val(!aabb_ready), Val(do_mark),
            vnw, vns, Val(do_split), cond_flag, cond_idx)
    else
        @cuda threads=1 blocks=1 _zero_work_counts_kernel!(L.counts, vnw, vns, Val(do_split), cond_flag, cond_idx)
    end
    @cuda threads=128 blocks=NS _prune_compact_split_c4_kernel!(
        scw_off, scw_len, cjw, m8w, m8w_fast, xidw, slow_tiles, Int32(L.slow_cap),
        L.m8o, L.posq, L.bb_lo, L.bb_hi, L.sc_off, L.sc_len, L.cjf, L.m8f, L.xido, L.masks16, L.counts,
        geom, rp, Int32(L.necap), err_arg, err_sec, cond_flag, cond_idx,
        Val(do_split), Val(tri), Val(has_err), vnw, vns)
    return nothing
end

@inline _custom_split_active(eng::ClusterPairEngine) =
    (eng.list.NSmax >= 2 * Int(_device_caps()[1]) || eng.coulomb || eng.dispersion ||
     _slot_forces(eng) isa Fixed32ForceMatrix)
@inline _prune_split_active(eng::ClusterPairEngine) =
    eng.list.slow_cap > 0 && (!_is_custom_pair(eng) || _custom_split_active(eng))
@inline _fused_c8_prune_ok(eng::ClusterPairEngine) =
    (eng.list.NSmax <= 5 * Int(_device_caps()[1])) &&
    (minimum(Float64.(eng.list.box)) >= 3.0 * Float64(eng.rmax + eng.skin))

"""Pruning body (conditional on `counts[CL_PRUNE]`): 1-pass fused on F32 (`dst_wlist ∈ {nothing, :alt, 5-tuple}`)."""
function enqueue_prune!(eng::ClusterPairEngine{T}, rx, ry, rz;
                        mark::Union{Nothing,Bool}=nothing, geom=eng.list.geom, dst_wlist=nothing,
                        aabb_ready::Bool=false, err_state=nothing, err_sec::Int64=Int64(0),
                        cond_flag=nothing, cond_idx::Int32=Int32(0)) where {T}
    L = eng.list; NS = L.NSmax; NS == 0 && return nothing
    do_mark = mark === nothing ? (L.nstlist == 0) : mark
    has_err = err_state !== nothing; err_arg = has_err ? err_state : L.counts
    vtri = Val(L.triclinic)
    is_live = dst_wlist === nothing
    is_alt = dst_wlist === :alt
    is_5tup = dst_wlist isa NTuple{5,Any}
    use_fused = (T === Float32) && (is_live || is_alt || is_5tup) && L.ranged_work &&
                !(L.c_size == Int32(8) && eng.use_tensor_prune && _tensor_mma_supported()) &&
                (is_alt || is_5tup || cond_flag !== nothing || L.c_size == Int32(4) || _fused_c8_prune_ok(eng))
    if use_fused && (L.c_size == Int32(4) || _use_f32_shift_active(eng))
        is_alt && ensure_mc_alt_buffers!(L)
        scw_off, scw_len, cjw, m8w, m8w_fast, xidw, slow_tiles = is_live ?
            (L.scw_off, L.scw_len, L.cjw, L.m8w, L.m8w_fast, L.xidw, L.slow_tiles) :
            (is_alt ? (L.scw_off_alt, L.scw_len_alt, L.cjw_alt, L.m8w_alt, L.m8w_fast_alt, L.xidw_alt, L.slow_tiles_alt) :
                      (dst_wlist[1], dst_wlist[2], dst_wlist[3], dst_wlist[4], L.m8w_fast, dst_wlist[5], L.slow_tiles))
        do_split = (is_live || is_alt) && _prune_split_active(eng)
        vnw = is_live ? Val(CL_NW) : Val(CL_NW_ALT)
        vns = is_live ? Val(CL_NSLOW) : Val(CL_NSLOW_ALT)
        rp = Float32(eng.rmax + eng.prune_buffer)
        if L.c_size == Int32(4)
            _enqueue_fused_prune_c4!(eng, rx, ry, rz, geom, rp, scw_off, scw_len, cjw, m8w, m8w_fast, xidw, slow_tiles,
                                     do_mark, aabb_ready, do_split, err_arg, err_sec, has_err, cond_flag, cond_idx, vnw, vns)
            is_live && !isempty(L.edge_lists) && _enqueue_build_all_edges_c4!(L; geom=geom, aabb_ready=true)
        else
            _enqueue_fused_prune_c8!(eng, rx, ry, rz, geom, rp, scw_off, scw_len, cjw, m8w, m8w_fast, xidw, slow_tiles,
                                     do_mark, aabb_ready, do_split, err_arg, err_sec, has_err, cond_flag, cond_idx, vnw, vns)
            is_live && !isempty(L.edge_lists) && enqueue_build_all_edges!(L; geom=geom, aabb_ready=true)
        end
        return nothing
    end
    is_alt && ensure_mc_alt_buffers!(L)
    sciw, cjw, m8w, xidw = is_live ? (L.sciw, L.cjw, L.m8w, L.xidw) :
                           (is_alt ? (L.sciw_alt, L.cjw_alt, L.m8w_alt, L.xidw_alt) : dst_wlist)
    do_mark && mark_pruned!(L, rx, ry, rz)
    if T === Float32 && L.c_size == Int32(4)
        if !aabb_ready
            th_b, bl_b = _launch1(L.nslot)
            @cuda threads=th_b blocks=bl_b _update_bbox_f32_kernel!(L.bb_lo, L.bb_hi, L.cntc, L.posq, Int32(L.nslot >> 3), Int32(NS))
        end
        kp = prevpow(2, Int(_split_factor_prune(NS))); do_split = is_live && _prune_split_active(eng)
        @cuda threads=128 blocks=(NS, kp) _prune_aabb_c4_kernel!(
            L.m8o, L.cntc, L.posq, L.bb_lo, L.bb_hi, L.sc_off, L.sc_len, L.cjf, L.m8f, L.xido, L.masks16,
            L.counts, geom, Float32(eng.rmax + eng.prune_buffer), Int32(trailing_zeros(kp)), Val(do_split), vtri)
        _scan_sciw!(L, sciw, NS)
        @cuda threads=128 blocks=cld(NS, 4) _compact_c4_split_kernel!(
            L.cntc, cjw, m8w, L.m8w_fast, xidw, L.slow_tiles, Int32(L.slow_cap), sciw, L.counts,
            L.cjf, L.m8o, L.xido, L.masks16, L.sc_off, L.sc_len, err_arg, err_sec, Val(true), Val(do_split), Val(has_err))
        if is_live && L.ranged_work
            th_s, bl_s = _launch1(NS)
            @cuda threads=th_s blocks=bl_s _sync_ranged_from_sciw_kernel!(L.scw_off, L.scw_len, L.counts, L.sciw, Int32(NS))
        end
        is_live && !isempty(L.edge_lists) && _enqueue_build_all_edges_c4!(L; geom=geom, aabb_ready=true)
        return nothing
    end
    ranged = L.ranged_outer; off_arg = ranged ? L.sc_off : L.scio; len_arg = ranged ? L.sc_len : L.scio; vr = Val(ranged)
    if _use_f32_shift_active(eng)
        if !aabb_ready
            th_b, bl_b = _launch1(L.nslot)
            @cuda threads=th_b blocks=bl_b _update_bbox_f32_kernel!(L.bb_lo, L.bb_hi, L.cntc, L.posq, Int32(CLUSTER * NS), Int32(NS))
        end
        kp = prevpow(2, Int(_split_factor_prune(NS))); do_split = is_live && _prune_split_active(eng)
        _enqueue_f32_prune_dispatch!(eng, geom, Float32(eng.rmax + eng.prune_buffer), kp, do_split)
        _scan_sciw!(L, sciw, NS)
        if do_split
            @cuda threads=128 blocks=cld(NS, 4) _compact_from_cjf_split_kernel!(
                cjw, m8w, L.m8w_fast, xidw, L.slow_tiles, Int32(L.slow_cap), sciw,
                L.counts, L.cjf, L.m8o, L.xido, L.masks, off_arg, len_arg, err_arg, err_sec, vr, Val(has_err))
        else
            @cuda threads=128 blocks=cld(NS, 4) _compact_from_cjf_kernel!(
                L.cntc, cjw, m8w, xidw, sciw, L.counts, L.cjf, L.m8o, L.xido, off_arg, len_arg, Val(true), vr)
        end
        if is_live && L.ranged_work
            th_s, bl_s = _launch1(NS)
            @cuda threads=th_s blocks=bl_s _sync_ranged_from_sciw_kernel!(L.scw_off, L.scw_len, L.counts, L.sciw, Int32(NS))
        end
        is_live && !isempty(L.edge_lists) && enqueue_build_all_edges!(L; geom=geom, aabb_ready=true)
        return nothing
    end
    k = _split_factor_prune(NS)
    @cuda threads=4*SUPER blocks=(k == 1 ? NS : NS * k) _prune_only_kernel_fast!(
        L.m8o, L.xs, L.ys, L.zs, L.qs, off_arg, len_arg, L.cjf, L.m8f, L.xido, L.masks,
        L.counts, geom, T(eng.rmax + eng.prune_buffer)^2, k, Val(4), Val(k != Int32(1)), vr, vtri)
    compact!(L, L.m8o, sciw, cjw, m8w, xidw; err_state, err_sec)
    is_live && !isempty(L.edge_lists) && enqueue_build_all_edges!(L; geom=geom, aabb_ready=false)
    return nothing
end

# Mixed-precision / matrix coordinate convenience overloads (`r::CuMatrix{Float64}` or `CuMatrix{Float32}`).
enqueue_decide!(eng::ClusterPairEngine, r::CuMatrix; kw...) =
    enqueue_decide!(eng, view(r, :, 1), view(r, :, 2), view(r, :, 3); kw...)
enqueue_build!(eng::ClusterPairEngine, r::CuMatrix; kw...) =
    enqueue_build!(eng, view(r, :, 1), view(r, :, 2), view(r, :, 3); kw...)
enqueue_prune!(eng::ClusterPairEngine, r::CuMatrix; kw...) =
    enqueue_prune!(eng, view(r, :, 1), view(r, :, 2), view(r, :, 3); kw...)
_pack_coords!(eng::ClusterPairEngine, r::CuMatrix, q; kw...) =
    _pack_coords!(eng, view(r, :, 1), view(r, :, 2), view(r, :, 3), q; kw...)
