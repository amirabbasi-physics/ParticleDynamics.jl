# =========================
#   Engine: Top-Level List Maintenance, Force Orchestration, Exclusions & Accessors
# =========================

function _rebuild!(eng::ClusterPairEngine{T}, rx, ry, rz, box) where {T}
    L = eng.list
    setup!(eng, box; rz=rz)
    n = L.nbuild
    spad = _safe_pad(eng)
    build!(L, rx, ry, rz; exo=eng.exo, exj=eng.exj, exs=eng.exs, exlj=eng.exlj, disp=eng.dispersion, coul=eng.coulomb,
           safe_pad=spad)
    # staged path: boundary check of the outer-list capacity after every build
    while ensure_capacity!(L)
        build!(L, rx, ry, rz; exo=eng.exo, exj=eng.exj, exs=eng.exs, exlj=eng.exlj, disp=eng.dispersion, coul=eng.coulomb,
               safe_pad=spad)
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
    if L.nbuild == 0 || L.box != T.(box)
        _rebuild!(eng, rx, ry, rz, box)
        action = :built
    else
        action = list_action(L, rx, ry, rz, eng.skin / 2, eng.prune_buffer / 2)
        action === :built && _rebuild!(eng, rx, ry, rz, box)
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
        finish_prune!(L)                                   # then compact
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
    c = Array(L.counts); sw = Array(L.sciw)
    nw = Int(sw[Int(c[CL_NS]) + 1])
    bits = sum(count_ones, Array(L.m8w)[1:2nw]; init=0)
    return (superclusters=Int(c[CL_NS]), outer_entries=Int(c[CL_NE]), entries=nw,
            # staged (host) plus device-decided (graph engine) totals
            pairs_per_particle=32 * bits / max(L.N, 1), builds=L.nbuild + Int(c[CL_NBUILD]),
            prunes=L.nprune + Int(c[CL_NPRUNE]),
            scaled_pairs=Int(c[CL_NP]), lj_scaled_pairs=Int(c[CL_NLJ]), outer_capacity=L.necap)
end

@inline mesh_perm(eng::ClusterPairEngine) = eng.list.perm
@inline mesh_nsup_src(eng::ClusterPairEngine) = (eng.list.counts, CL_NS)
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
