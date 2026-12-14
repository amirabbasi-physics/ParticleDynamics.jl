# =========================
#   Cluster-pair backend: state coupling
# =========================

"""
    set_nonbonded_backend!(st, backend; prune_buffer=nothing, skin=nothing, list_intervals=nothing) -> st

Select the short-range nonbonded traversal of a 3D state.

- `:ell` (default): per-particle neighbor rows; the vdW kernel and the
  real-space Coulomb kernel each traverse them.
- `:cluster`: the fused cluster-pair engine (`ClusterPairs`) evaluates
  Lennard-Jones and the real-space Coulomb term (exclusions and scaled pairs
  included) in one kernel over a Newton-3 cluster-pair list; the mesh part
  of an attached electrostatics solver is unchanged. Supported vdW terms:
  none, uniform LJ and pair-table LJ, with bond exclusions of the LJ term. The dense
  neighbor list is released while the backend is active.

The cluster list radius is `max(vdW cutoff, real_cutoff) + skin` (the skin of
the dense list the state was built with). Between rebuilds the list is pruned
to the interaction cutoff plus `prune_buffer` (default `skin/2`) and
re-pruned when a particle has moved more than half of it; `prune_buffer=0`
gives an exact list for fixed coordinates. `skin` replaces the list skin.

`list_intervals=(nstlist, nstprune)` (opt-in) replaces the displacement triggers by fixed
intervals, as GROMACS's dual pair list with a Verlet buffer: the list is rebuilt every
`nstlist` and pruned every `nstprune` steps (0: only at rebuilds). Exactness then rests on the
buffers being large enough for the motion over those intervals (GROMACS sizes them from
`verlet-buffer-tolerance`); a pair can enter the cutoff unseen when they are not.
"""
function set_nonbonded_backend!(st::SimulationState{T}, backend::Symbol;
                                prune_buffer::Union{Nothing,Real}=nothing, skin::Union{Nothing,Real}=nothing,
                                list_intervals::Union{Nothing,Tuple{Integer,Integer}}=nothing,
                                role_sort::Union{Nothing,Bool,Symbol}=nothing,
                                use_tensor_prune::Union{Nothing,Bool}=nothing) where {T}
    backend in (:ell, :cluster) || throw(ArgumentError("nonbonded backend must be :ell or :cluster."))
    # charged states may use the dense list when the solver has no Coulomb exceptions
    # (excluded pairs are corrected on the cluster backend only)
    backend === :ell && st.electrostatics !== nothing &&
        (length(st.electrostatics.exj) > 0 || !isempty(st.electrostatics.lj_exceptions)) &&
        throw(ArgumentError("long-range electrostatics with pair exceptions run on the cluster-pair backend only."))
    backend === :ell && !isempty(st.lj_exceptions) &&
        throw(ArgumentError("per-pair LJ exceptions run on the cluster-pair backend only."))
    if backend === :cluster
        _cluster_supported(st)
        cfg = st.cluster_config
        if cfg === nothing
            nbh = st.nbh
            dense = nbh isa NeighborLists.NeighborMatrix
            cfg = (skin=Float64(nbh.skin), dense=dense,
                   cutoff=dense ? Float64(nbh.cutoff) : 0.0, cap=dense ? nbh.cap : Int32(0),
                   target_interval=dense ? nbh.target_interval : 20, prune_buffer=0.5 * Float64(nbh.skin))
        end
        skin === nothing || (cfg = merge(cfg, (skin=Float64(skin),)))
        rlj = _cluster_lj_table(st)[2]
        rpf = st.pair_potential === nothing ? 0.0 : _custom_pair_cutoff(st.pair_potential, st)
        rcoul = st.electrostatics === nothing ? 0.0 : Float64(st.electrostatics.spec.real_cutoff)
        rdisp = st.dispersion === nothing ? 0.0 : Float64(st.dispersion.spec.real_cutoff)
        redge = _edge_specs_rmax(st)
        rmax = max(rlj, rpf, rcoul, rdisp, redge)
        Lmin = minimum(Float64.(st.box3))
        if rmax > 0.0 && Lmin > 2.0 * rmax && Lmin <= 2.0 * (rmax + cfg.skin)
            clamped_skin = max(0.999 * (0.5 * Lmin - rmax), 0.0)
            cfg = merge(cfg, (skin=clamped_skin, prune_buffer=min(cfg.prune_buffer, clamped_skin)))
        end
        pb = prune_buffer === nothing ? min(cfg.prune_buffer, cfg.skin) : Float64(prune_buffer)
        0 <= pb <= cfg.skin || throw(ArgumentError("prune_buffer must lie in [0, skin = $(cfg.skin)]."))
        if list_intervals !== nothing
            nl, np = list_intervals
            nl >= 1 && 0 <= np <= nl || throw(ArgumentError("list_intervals = (nstlist ≥ 1, 0 ≤ nstprune ≤ nstlist)."))
        end
        rs_eff = role_sort === nothing ? get(cfg, :role_sort, nothing) : role_sort
        tp_eff = use_tensor_prune === nothing ? get(cfg, :use_tensor_prune, nothing) : use_tensor_prune
        st.cluster_config = merge(cfg, (prune_buffer=pb, intervals=list_intervals === nothing ? (0, 0) : Tuple(Int.(list_intervals)),
                                        role_sort=rs_eff, use_tensor_prune=tp_eff))
        if !(st.nbh isa NeighborLists.AllPairsNeighborMatrix)
            st.nbh = NeighborLists.AllPairsNeighborMatrix{T}(T(cfg.skin), Int32(length(st.rx)), Int32(3))
        end
        st.nonbonded_backend = :cluster
        st.cluster = nothing
    else
        cfg = st.cluster_config
        if st.nonbonded_backend === :cluster && cfg !== nothing && cfg.dense
            nbh = NeighborLists._alloc_neighbor_matrix(T, length(st.rx), 3, st.box3, T(cfg.cutoff), T(cfg.skin), cfg.cap)
            nbh.target_interval = cfg.target_interval
            st.nbh = nbh
        end
        st.nonbonded_backend = :ell
        st.cluster = nothing
        st.cluster_config = nothing
    end
    invalidate_forces!(st)
    return st
end

"""
    nonbonded_backend(st) -> Symbol

The short-range traversal of `st`: `:ell` or `:cluster`.
"""
nonbonded_backend(st::SimulationState) = st.nonbonded_backend

function _edge_specs_rmax(st::SimulationState)
    pot = st.external_potential
    pot === nothing && return 0.0
    rm = 0.0
    for sp in cluster_edge_specs(pot)
        if sp isa ClusterPairs.ClusterEdgeList
            rm = max(rm, Float64(sp.r_edge) + Float64(sp.r_skin))
        elseif sp isa NamedTuple
            rm = max(rm, Float64(sp.r_edge) + Float64(get(sp, :r_skin, 0.0)))
        end
    end
    return rm
end

function _edge_specs_sig(st::SimulationState)
    pot = st.external_potential
    pot === nothing && return ()
    specs = cluster_edge_specs(pot)
    isempty(specs) && return ()
    return map(sp -> sp isa ClusterPairs.ClusterEdgeList ?
        (sp.name, Float64(sp.r_edge), Float64(sp.r_skin), sp.directed, sp.store_shifts, sp.store_vectors, sp.atom_indexed, objectid(sp)) :
        sp, specs)
end

function _attach_requested_edge_lists!(eng::ClusterPairs.ClusterPairEngine{T}, st::SimulationState) where {T}
    pot = st.external_potential
    pot === nothing && return nothing
    specs = cluster_edge_specs(pot)
    isempty(specs) && return nothing
    N = length(st.rx)
    for sp in specs
        if sp isa ClusterPairs.ClusterEdgeList
            ClusterPairs.attach_edge_list!(eng.list, sp)
        elseif sp isa NamedTuple
            el = ClusterPairs.ClusterEdgeList(T, N;
                name=get(sp, :name, :edges),
                r_edge=sp.r_edge,
                r_skin=get(sp, :r_skin, 0),
                directed=get(sp, :directed, true),
                atom_active_mask=get(sp, :atom_active_mask, nothing),
                store_shifts=get(sp, :store_shifts, false),
                store_vectors=get(sp, :store_vectors, false),
                atom_indexed=get(sp, :atom_indexed, true),
                edge_cap=get(sp, :edge_cap, max(N * 32, 1024)))
            ClusterPairs.attach_edge_list!(eng.list, el)
        else
            throw(ArgumentError("cluster_edge_specs entries must be ClusterEdgeList or NamedTuple; got $(typeof(sp))."))
        end
    end
    return nothing
end

function _cluster_pair_functor(st::SimulationState{T,Tf}) where {T,Tf}
    pot = st.pair_potential
    pot === nothing && return ClusterPairs.BuiltinLJFunctor(), nothing, 0.0
    if pot isa ClusterPairs.AbstractClusterPairFunctor
        return pot, ClusterPairs.cluster_pair_data(pot, st, Tf), Float64(ClusterPairs.cluster_pair_cutoff(pot, st))
    end
    adapter = ClusterPairs.PairPotentialClusterAdapter(pot)
    return adapter, ClusterPairs.cluster_pair_data(adapter, st, Tf), Float64(pair_cutoff(pot))
end

function _cluster_supported(st::SimulationState)
    _is_3d(st) || throw(ArgumentError("The cluster-pair backend supports 3D states only."))
    if st.external_potential !== nothing && external_force_mode(st.external_potential) === :replace
        throw(ArgumentError("External potentials with external_force_mode=:replace replace all internal forces; the cluster-pair backend does not apply."))
    end
    # collision counting: the device engine keeps contact rows for it
    st.nb_kind in (NB_KIND_LJ, NB_KIND_WCA, NB_KIND_NONE, NB_KIND_CUSTOM) ||
        throw(ArgumentError("The cluster-pair backend supports LJ, WCA, custom pair functors, or no vdW term; soft repulsion runs on the :ell backend (without electrostatics)."))
    if st.vdw_modifier in (:force_switch, :potential_switch)
        st.nb_kind == NB_KIND_LJ ||
            throw(ArgumentError("vdw_modifier=:$(st.vdw_modifier) applies to Lennard-Jones states only."))
        st.sigma_particle === nothing ||
            throw(ArgumentError("vdw_modifier=:$(st.vdw_modifier) does not support per-particle mixed σ on the cluster-pair backend."))
    end
    return nothing
end

# LJ description as a type table: pair tables directly, uniform LJ as a
# constant table over all type ids in use.
# WCA (charged WCA systems run on the cluster backend) is LJ truncated at its cutoff
# and shifted by +ε: the table's energy shift is −ε (the kernel subtracts it).
function _cluster_lj_table(st::SimulationState{T,Tf}) where {T,Tf}
    st.nb_kind in (NB_KIND_LJ, NB_KIND_WCA) || return nothing, 0.0
    wca = st.nb_kind == NB_KIND_WCA
    if st.sigma_particle !== nothing   # per-particle σ: rc = factor·(σi + σj)/2
        f = Float64(st.rcut_factor); e = Float64(st.pair_lj.ϵ)
        esh = wca ? -e : _lj_shifted(st) ? 4e * (f^-12 - f^-6) : 0.0
        return (mixed=(epsilon=e, factor=f, sigma=st.sigma_particle, energy_shift=esh), ntypes=1),
               f * Float64(maximum(st.sigma_particle))
    end
    if st.sigma_pair !== nothing
        sig = Array(st.sigma_pair); eps = Array(st.epsilon_pair); rc = Array(st.rcut_pair)
    else
        n = max(1, Int(maximum(st.typeid)))
        p = st.pair_lj
        rcu = wca ? Float64(sqrt(cbrt(Tf(2)))) * Float64(p.σ) : Float64(p.rcut)   # the engine's uniform WCA cutoff
        sig = fill(Float64(p.σ), n, n); eps = fill(Float64(p.ϵ), n, n); rc = fill(rcu, n, n)
    end
    rmax = maximum(Float64(rc[a, b]) for a in axes(rc, 1), b in axes(rc, 2) if eps[a, b] != 0; init=0.0)
    sh = _lj_shifted(st)
    return (table=ClusterPairs.lj_type_table(sig, eps, rc; T=Tf, shift=sh, wca), ntypes=size(sig, 1),
            sigma=sig, epsilon=eps, rcut=rc, shift=sh, wca=wca), rmax
end

# The box is not part of the key: a box change (set_box!, barostats) only
# rebuilds the list, which `update_list!` does when the box differs.
function _cluster_source(st::SimulationState)
    ep = st.external_potential
    rep_p = ep !== nothing && external_force_mode(ep) === :replace_pairs
    return (st.electrostatics, st.dispersion, st.nb_kind, st.pair_lj, st.sigma_pair, st.epsilon_pair, st.rcut_pair,
            st.cluster_config, st.vdw_modifier, st.bonds, st.exclude_bonded, st.typeid, st.sigma_particle, st.rcut_factor,
            st.vdw_switch_distance, st.force_accumulation,
            st.lj_exceptions,
            st.rigid_water === nothing ? nothing : objectid(st.rigid_water),
            st.constraint_clusters === nothing ? nothing : objectid(st.constraint_clusters),
            st.bonded === nothing ? nothing : objectid(st.bonded),
            st.last_reorder_step,
            st.pair_potential === nothing ? nothing : _custom_pair_fingerprint(st.pair_potential, st),
            rep_p, rep_p ? replaces_short_range_coulomb(ep) : false, _edge_specs_sig(st))
end

_bonding_rest_length(b::Definitions.HarmonicBond) = Float64(b.params.r0)
_bonding_rest_length(b::Definitions.FENEBond) = Float64(b.params.R0)
_bonding_rest_length(::Nothing) = Inf

function _cluster_anchor_hints(st::SimulationState, rmax::Float64, has_excl::Bool)
    N = length(st.rx)
    (N <= 0 || rmax <= 0.0) && return nothing
    slot_of_h = st.tag === nothing ? nothing : Array(_slot_of!(st))
    @inline map_s(p::Integer) = slot_of_h === nothing ? Int32(p) : Int32(slot_of_h[p])
    hints = Tuple{Int32,Int32}[]
    if st.rigid_water !== nothing
        for (o, h1, h2) in Array(st.rigid_water.workspace.atoms)
            os = map_s(o)
            push!(hints, (map_s(h1), os), (map_s(h2), os))
        end
    end
    if st.constraint_clusters !== nothing
        dmax2 = (0.25 * rmax)^2
        for s in st.constraint_clusters.workspace.host_stars
            cs = map_s(s.c)
            for m in 1:Int(s.k)
                s.d_sq[m] <= dmax2 && push!(hints, (map_s(s.h[m]), cs))
            end
        end
    end
    if has_excl && (st.bonds !== nothing || st.bonded !== nothing)
        deg = zeros(Int32, N)
        short_edges = Tuple{Int32,Int32}[]
        rmax_b = 0.20 * rmax
        if st.rigid_water !== nothing
            for (o, h1, h2) in Array(st.rigid_water.workspace.atoms)
                deg[o] += Int32(2); deg[h1] += Int32(1); deg[h2] += Int32(1)
            end
        end
        if st.constraint_clusters !== nothing
            for (u, v) in st.constraint_clusters.workspace.constrained_pairs
                deg[u] += Int32(1); deg[v] += Int32(1)
            end
        end
        if st.bonds !== nothing
            idx = Array(st.bonds.index); flat = Array(st.bonds.flat); cnt = Array(st.bonds.counts)
            short_u = _bonding_rest_length(st.bonding) <= rmax_b
            @inbounds for i in eachindex(cnt)
                for k in 1:cnt[i]
                    j = Int(flat[idx[i] + k])
                    if i < j
                        deg[i] += Int32(1); deg[j] += Int32(1)
                        short_u && push!(short_edges, (Int32(i), Int32(j)))
                    end
                end
            end
        end
        if st.bonded !== nothing
            for fam in st.bonded.families
                length(fam.table.atoms) == 2 || continue
                a1 = Array(fam.table.atoms[1]); a2 = Array(fam.table.atoms[2])
                is_harm = fam.kind isa BondedForces.HarmonicBondKind
                r0_h = is_harm ? Array(fam.coeffs[2]) : nothing
                pt_h = is_harm ? Array(fam.table.ptype) : nothing
                @inbounds for t in eachindex(a1, a2)
                    u = Int(a1[t]); v = Int(a2[t])
                    deg[u] += Int32(1); deg[v] += Int32(1)
                    if is_harm && Float64(r0_h[pt_h[t]]) <= rmax_b
                        push!(short_edges, (Int32(u), Int32(v)))
                    end
                end
            end
        end
        @inbounds for (u, v) in short_edges
            du = deg[u]; dv = deg[v]
            if du == Int32(1) && dv >= Int32(2)
                push!(hints, (map_s(u), map_s(v)))
            elseif dv == Int32(1) && du >= Int32(2)
                push!(hints, (map_s(v), map_s(u)))
            elseif du == Int32(1) && dv == Int32(1)
                push!(hints, (map_s(max(u, v)), map_s(min(u, v))))
            end
        end
    end
    return isempty(hints) ? nothing : hints
end

_same_source(a, b) = length(a) == length(b) && all(x -> x[1] === x[2] || (isbits(x[1]) && x[1] == x[2]), zip(a, b))

# Engine for the current state configuration (rebuilt when the solver, the
# vdW parameters' arrays, the box or the backend settings change).
function _cluster_engine!(st::SimulationState{T,Tf}) where {T,Tf}
    src = _cluster_source(st)
    eng = st.cluster
    if eng !== nothing && _same_source(eng.source, src)
        return eng
    end
    _cluster_supported(st)
    cfg = st.cluster_config
    ep = st.external_potential
    rep_pairs = ep !== nothing && external_force_mode(ep) === :replace_pairs
    rep_sr_coul = rep_pairs && replaces_short_range_coulomb(ep)
    pf = ClusterPairs.BuiltinLJFunctor()
    pf_data = nothing
    rpf = 0.0
    if rep_pairs
        lj, rlj = nothing, 0.0
    elseif st.pair_potential !== nothing
        lj, rlj = nothing, 0.0
        pf, pf_data, rpf = _cluster_pair_functor(st)
    else
        lj, rlj = _cluster_lj_table(st)
    end
    s = st.electrostatics
    coulomb = nothing
    exceptions = nothing
    selfc = 0.0
    rcoul = 0.0
    if s !== nothing
        rcoul = Float64(s.spec.real_cutoff)
        if !rep_sr_coul
            coulomb = _coulomb_poly_for_solver(s, Tf)
            selfc = Float64(s.selfc)
            length(s.exj) > 0 && (exceptions = (s.exo, s.exj, s.exs))
        end
    end
    dispersion = nothing
    dselfc = 0.0
    rdisp = 0.0
    if st.dispersion !== nothing
        dsp = st.dispersion
        rdisp = Float64(dsp.spec.real_cutoff)
        if !rep_pairs && lj !== nothing
            dispersion = ClusterPairs.dispersion_polynomial(dsp.spec.split; T=Tf, cutoff=dsp.spec.real_cutoff,
                                                            lb_switch_fraction=dsp.spec.lb_switch_fraction)
            dselfc = Float64(dsp.selfc)
        end
    end
    ljsw = ClusterPairs.no_lj_switch(Tf)
    if !rep_pairs && st.vdw_modifier in (:force_switch, :potential_switch)
        lj === nothing && throw(ArgumentError("vdw_modifier=:$(st.vdw_modifier) needs a Lennard-Jones term."))
        rcs = unique(Float64(e[3]) for e in lj.table if e[3] > 0 && (e[1] != 0 || e[2] != 0))
        length(rcs) <= 1 || throw(ArgumentError(
            "vdw_modifier=:$(st.vdw_modifier) on the cluster-pair backend needs one Lennard-Jones cutoff for all pairs."))
        ljsw = ClusterPairs.lj_cluster_switch(Tf, st.vdw_switch_distance, sqrt(isempty(rcs) ? rlj^2 : rcs[1]), st.vdw_modifier)
    end
    redge = _edge_specs_rmax(st)
    rmax = max(rlj, rpf, rcoul, rdisp, redge)
    if rmax <= 0 && rep_pairs
        rmax = max(Float64(st.pair_lj.rcut), 0.0)
    end
    rmax > 0 || throw(ArgumentError("The cluster-pair backend needs a vdW term, custom pair functor, edge list, or long-range solver."))
    # Bond exclusions and per-pair LJ scaling: one tile mask shared with the
    # Coulomb exceptions, with per-pair (coul_scale, lj_scale) CSR rows.
    lj_exc = _merged_lj_exceptions(st)
    has_bonded_excl = st.bonds !== nothing && st.exclude_bonded
    lj_excluded = false
    corrections = nothing
    has_sr_term = (lj !== nothing) || !(pf isa ClusterPairs.BuiltinLJFunctor)
    if has_sr_term && (has_bonded_excl || !isempty(lj_exc))
        slot_of = _slot_of!(st)
        bonded_slots = has_bonded_excl ? _bond_pairs(st.bonds, slot_of) : Tuple{Int32,Int32}[]
        coul_slots = (s === nothing || rep_sr_coul) ? () : _exception_pairs(s)
        lj_slots = _map_exception_pairs(lj_exc, slot_of)
        exceptions, corrections = ClusterPairs.bond_exclusion_rows(Tf, length(st.rx), bonded_slots, coul_slots;
            coulomb=(coulomb !== nothing), typ=st.typeid, lj_exceptions=lj_slots)
        lj_excluded = true
    end
    nl, np = get(cfg, :intervals, (0, 0))
    anchor = _cluster_anchor_hints(st, rmax, exceptions !== nothing)
    s6w = (dispersion !== nothing && st.dispersion_s6 !== nothing) ? Float64.(Array(st.dispersion_s6)) : nothing
    rs_cfg = get(cfg, :role_sort, nothing)
    tp_cfg = get(cfg, :use_tensor_prune, nothing)
    rskw = rs_cfg !== nothing ? (; role_sort=rs_cfg) : (;)
    tpkw = tp_cfg !== nothing ? (; use_tensor_prune=tp_cfg) : (;)
    box_cp = st.triclinic_box !== nothing ? st.triclinic_box : st.box3
    st.cluster = ClusterPairs.ClusterPairEngine(Tf, length(st.rx), box_cp; lj=lj, coulomb=coulomb, selfc=selfc,
                                                rmax=rmax, skin=cfg.skin, prune_buffer=cfg.prune_buffer,
                                                exceptions=exceptions, lj_excluded=lj_excluded,
                                                corrections=corrections, source=src,
                                                dispersion=dispersion, dselfc=dselfc, ljsw=ljsw,
                                                force_accumulation=st.force_accumulation,
                                                anchor=anchor, s6_weights=s6w,
                                                pair_functor=pf, pair_data=pf_data,
                                                pair_cutoff=(pf isa ClusterPairs.BuiltinLJFunctor ? nothing : rpf),
                                                rskw..., tpkw...)
    _attach_requested_edge_lists!(st.cluster, st)
    ClusterPairs.set_intervals!(st.cluster, nl, np)
    return st.cluster
end

# Host pair lists (storage indices) of the bond list and of the solver's exception rows.
function _bond_pairs(b, slot_of)
    idx = Array(b.index); flat = Array(b.flat); cnt = Array(b.counts)
    ids = [(i, Int(flat[idx[i] + k])) for i in eachindex(cnt) for k in 1:cnt[i] if i < flat[idx[i] + k]]
    slot_of === nothing && return ids
    s = Array(slot_of)     # bond tables hold particle ids
    return [(Int(s[i]), Int(s[j])) for (i, j) in ids]
end
function _exception_pairs(s)
    o = Array(s.exo); js = Array(s.exj); ss = Array(s.exs)
    return [(i, Int(js[p]), Float64(ss[p])) for i in 1:length(o)-1 for p in o[i]:(o[i + 1] - 1) if i < js[p]]
end

function _map_exception_pairs(pairs, slot_of)
    isempty(pairs) && return Tuple{Int32,Int32,Float64}[]
    slot_of === nothing && return copy(pairs)
    s = Array(slot_of)
    return Tuple{Int32,Int32,Float64}[(Int32(s[i]), Int32(s[j]), sc) for (i, j, sc) in pairs]
end

function _merged_lj_exceptions(st::SimulationState)
    e_lj = st.electrostatics === nothing ? Tuple{Int32,Int32,Float64}[] : st.electrostatics.lj_exceptions
    s_lj = st.lj_exceptions
    isempty(e_lj) && return s_lj
    isempty(s_lj) && return e_lj
    merged = Dict{Tuple{Int32,Int32},Float64}()
    for (i, j, sc) in e_lj
        merged[(i, j)] = sc
    end
    for (i, j, sc) in s_lj
        k = (i, j)
        if haskey(merged, k) && merged[k] != sc
            throw(ArgumentError("LJ exception pair $(k) has conflicting scales $(merged[k]) (electrostatics) and $(sc) (state)."))
        end
        merged[k] = sc
    end
    return sort!(Tuple{Int32,Int32,Float64}[(k[1], k[2], sc) for (k, sc) in merged])
end

"""
    set_lj_exceptions!(st, exceptions) -> st

Set per-pair Lennard-Jones scaling exceptions on a 3D state. Each entry is
`(i, j)` (full exclusion, scale `0.0`) or `(i, j, lj_scale)` in build-time
particle ids (`0 ≤ lj_scale`; entries with `lj_scale == 1` are dropped).
When non-empty, switches the state to the `:cluster` nonbonded backend.
"""
function set_lj_exceptions!(st::SimulationState{T}, exceptions) where {T}
    N = length(st.rx)
    exc = Electrostatics.normalize_lj_exceptions(exceptions, N)
    if !isempty(exc)
        _is_3d(st) || throw(ArgumentError("Per-pair LJ exceptions support 3D periodic boxes only."))
        if st.nonbonded_backend !== :cluster
            _cluster_supported(st)
            rmax = max(_cluster_lj_table(st)[2],
                       st.electrostatics === nothing ? 0.0 : Float64(st.electrostatics.spec.real_cutoff))
            set_nonbonded_backend!(st, :cluster)
            skin = min(st.cluster_config.skin, max(0.999 * (minimum(Float64.(st.box3)) / 2 - rmax), 0.0))
            st.cluster_config = merge(st.cluster_config, (auto=true, skin=skin, prune_buffer=min(st.cluster_config.prune_buffer, skin)))
        end
    end
    _drop_engine!(st.engine, st)
    st.lj_exceptions = exc
    if isempty(exc)
        cfg = st.cluster_config
        keep_cluster = (st.electrostatics !== nothing) || (st.dispersion !== nothing) ||
                       (st.pair_potential isa ClusterPairs.AbstractClusterPairFunctor) ||
                       (st.external_potential !== nothing &&
                        (external_force_mode(st.external_potential) === :replace_pairs ||
                         !isempty(cluster_edge_specs(st.external_potential))))
        (cfg !== nothing && get(cfg, :auto, false) && !keep_cluster) &&
            set_nonbonded_backend!(st, :ell)
    end
    st.cluster = nothing
    invalidate_forces!(st)
    return st
end

"""
    lj_exceptions(st) -> Vector{Tuple{Int32,Int32,Float64}}

Copy of the state's per-pair Lennard-Jones scaling exceptions `(i, j, lj_scale)`
in build-time particle ids.
"""
lj_exceptions(st::SimulationState) = copy(st.lj_exceptions)
