# General holonomic bond-length constraint clusters coupled to SimulationState.
# Works standalone or alongside `st.rigid_water` (strictly vertex-disjoint).
# Constrained pairs are automatically stripped from typed harmonic/FENE bond
# families so constrained X-H bonds never also receive harmonic bond forces.

struct ConstraintClusterState{T}
    workspace::ConstraintClusters.ConstraintClusterWorkspace{T}
    virial::CuMatrix{T}
    virial_accum::CuMatrix{Float64}
    in_cluster::CuVector{Bool}
    constrained_pairs::Set{Tuple{Int32,Int32}}
end

function _filter_bonded_terms(terms::BondedForces.BondedTerms,
                              constrained_pairs::Set{Tuple{Int32,Int32}},
                              N::Int)
    isempty(constrained_pairs) && return terms
    new_fams = Any[]
    changed = false
    for fam in terms.families
        if fam.kind isa Union{BondedForces.HarmonicBondKind,BondedForces.FENEBondKind}
            a1 = Array(fam.table.atoms[1])
            a2 = Array(fam.table.atoms[2])
            pt = Array(fam.table.ptype)
            kept_tups = NTuple{2,Int32}[]
            kept_pt = Int32[]
            n = length(a1)
            for t in 1:n
                i = a1[t]; j = a2[t]
                key = i < j ? (i, j) : (j, i)
                if !(key in constrained_pairs)
                    push!(kept_tups, (i, j))
                    push!(kept_pt, pt[t])
                end
            end
            if length(kept_tups) == n
                push!(new_fams, fam)
            else
                changed = true
                if !isempty(kept_tups)
                    tbl = BondedForces.build_interaction_table(N, kept_tups, kept_pt)
                    push!(new_fams, BondedForces.BondedFamily(
                        fam.kind, tbl, fam.coeffs, eltype(fam.lfx), terms.dim; name=fam.name))
                end
            end
        else
            push!(new_fams, fam)
        end
    end
    changed || return terms
    return isempty(new_fams) ? nothing : BondedForces.BondedTerms(Tuple(new_fams), terms.dim)
end

function _check_uniform_bonding_overlap(st::SimulationState, constrained_pairs::Set{Tuple{Int32,Int32}})
    (st.bonds === nothing || st.bonding === nothing) && return nothing
    index = Array(st.bonds.index)
    flat = Array(st.bonds.flat)
    counts = Array(st.bonds.counts)
    for i in 1:length(counts)
        base = Int(index[i])
        nb = Int(counts[i])
        for t in 1:nb
            j = Int(flat[base + t])
            if i < j
                key = (Int32(i), Int32(j))
                key in constrained_pairs &&
                    throw(ArgumentError("Constrained pair ($i, $j) overlaps uniform `bonding=` force; remove constrained pairs from uniform bonds or use typed `HarmonicBondKind`"))
            end
        end
    end
    return nothing
end

"""
    attach_constraint_clusters!(st, constraints; tolerance, maxiter=100, project_initial=false, constraint_f64=false, constraint_mode=:auto)

Attach general holonomic distance constraints `constraints` (iterable of
`(i, j, d)` tuples) to a 3D `SimulationState` before stepping.

Constraints are partitioned into vertex-disjoint star clusters (`X–H`, `X–H₂`,
`X–H₃`, `X–H₄`) and general connected clusters (chains/rings fallback). Must be
vertex-disjoint from `st.rigid_water`. `constraint_mode` selects `:df64` (default
for `Float32`, Dekker–Knuth double-float warp kernels), `:f64` (native `Float64`,
default for `Float64` or when `constraint_f64=true`), or `:f32` (opt-in native `Float32`).

Any matching `(i, j)` pairs in typed `HarmonicBondKind` / `FENEBondKind`
bonded families are automatically excluded so constrained bonds do not also
receive harmonic bond forces. When `project_initial=true`, initial coordinates
are projected onto the exact constraint manifold (preserving cluster COMs);
otherwise initial coordinates must already satisfy `constraints` within
tolerance. Velocities are projected once with RATTLE.
"""
function attach_constraint_clusters!(st::SimulationState{T}, constraints;
                                     tolerance::Real=(T === Float32 ? 1e-7 : 1e-13),
                                     maxiter::Integer=100,
                                     project_initial::Bool=false,
                                     constraint_f64::Bool=false,
                                     constraint_mode::Symbol=:auto) where {T}
    _is_3d(st) || throw(ArgumentError("ConstraintClusters requires a 3D state"))
    st.constraint_clusters === nothing || throw(ArgumentError("ConstraintClusters is already attached"))
    st.step == 0 || throw(ArgumentError("Attach constraint clusters before stepping"))
    st.last_reorder_step < 0 || throw(ArgumentError("Attach constraint clusters before spatial reordering"))
    st.freeze_mode == FREEZE_NONE && !st.coll_enabled ||
        throw(ArgumentError("ConstraintClusters does not support freeze or collision controls"))

    N = length(st.rx)
    masses = st.mass_particle === nothing ? fill(Float64(st.mass), N) : Float64.(Array(st.mass_particle))
    ws = ConstraintClusters.ConstraintClusterWorkspace(T, constraints, masses; tolerance, maxiter, constraint_f64, constraint_mode)
    box = ConstraintClusters._cluster_box(ws, st.box3)

    in_cluster = falses(N)
    for s in ws.host_stars
        in_cluster[s.c] = true
        for m in 1:Int(s.k)
            in_cluster[s.h[m]] = true
        end
    end
    for g in ws.host_general
        for a in g.atoms
            in_cluster[a] = true
        end
    end

    if st.rigid_water !== nothing
        in_w = Array(st.rigid_water.in_water)
        for i in 1:N
            (in_cluster[i] && in_w[i]) &&
                throw(ArgumentError("ConstraintClusters atom $i overlaps an attached rigid water"))
        end
    end

    pair_set = Set{Tuple{Int32,Int32}}(ws.constrained_pairs)
    _check_uniform_bonding_overlap(st, pair_set)

    if project_initial
        u = st.rx_unwrap === nothing ? nothing : (st.rx_unwrap, st.ry_unwrap, st.rz_unwrap)
        ConstraintClusters.project_positions!(ws, st.rx, st.ry, st.rz, box; unwrapped=u)
    else
        rx_h = Float64.(Array(st.rx))
        ry_h = Float64.(Array(st.ry))
        rz_h = Float64.(Array(st.rz))
        L64 = (Float64(box[1]), Float64(box[2]), Float64(box[3]))
        min_d_sq = Inf
        for s in ws.host_stars
            for m in 1:Int(s.k)
                min_d_sq = min(min_d_sq, s.d_sq[m])
            end
        end
        for g in ws.host_general, d2 in g.d_sq
            min_d_sq = min(min_d_sq, d2)
        end
        storage_tol = 16.0 * Float64(eps(T)) * maximum(L64) / sqrt(min_d_sq)
        check_tol = max(ws.tolerance, storage_tol)
        for s in ws.host_stars
            ic = s.c
            for m in 1:Int(s.k)
                jh = s.h[m]
                dx = ConstraintClusters._mic64(rx_h[ic] - rx_h[jh], L64[1])
                dy = ConstraintClusters._mic64(ry_h[ic] - ry_h[jh], L64[2])
                dz = ConstraintClusters._mic64(rz_h[ic] - rz_h[jh], L64[3])
                err = abs((dx*dx + dy*dy + dz*dz) / s.d_sq[m] - 1.0)
                err <= check_tol ||
                    throw(ArgumentError("Initial coordinates violate constraint ($ic, $jh) (rel sq err = $err > $check_tol); pass project_initial=true to project"))
            end
        end
        for g in ws.host_general
            for e in eachindex(g.e1)
                iu = g.atoms[g.e1[e]]; iv = g.atoms[g.e2[e]]
                dx = ConstraintClusters._mic64(rx_h[iu] - rx_h[iv], L64[1])
                dy = ConstraintClusters._mic64(ry_h[iu] - ry_h[iv], L64[2])
                dz = ConstraintClusters._mic64(rz_h[iu] - rz_h[iv], L64[3])
                err = abs((dx*dx + dy*dy + dz*dz) / g.d_sq[e] - 1.0)
                err <= check_tol ||
                    throw(ArgumentError("Initial coordinates violate constraint ($iu, $iv) (rel sq err = $err > $check_tol); pass project_initial=true to project"))
            end
        end
    end

    if st.bonded !== nothing
        st.bonded = _filter_bonded_terms(st.bonded, pair_set, N)
    end

    ConstraintClusters.constrain_velocities!(ws, st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, box)
    st.constraint_clusters = ConstraintClusterState{T}(
        ws,
        CUDA.zeros(T, ws.n_clusters, 6),
        CUDA.zeros(Float64, ws.n_clusters, 6),
        CuVector{Bool}(in_cluster),
        pair_set,
    )
    st.tag = nothing
    invalidate_forces!(st)
    return st
end

function _save_cluster_reference!(st)
    st.constraint_clusters === nothing && return nothing
    ConstraintClusters.save_reference!(st.constraint_clusters.workspace, st.rx, st.ry, st.rz)
    return nothing
end

function _cluster_virial_buffer(st; accumulated::Bool=false)
    cc = st.constraint_clusters
    accumulated && return cc.virial_accum
    evaluate_configuration!(st)
    ConstraintClusters.constraint_virial!(cc.virial, cc.workspace,
        (st.rx, st.ry, st.rz), (st.vx, st.vy, st.vz), (st.fx, st.fy, st.fz), st.box3)
    return cc.virial
end

function _cluster_virial_trace(st; accumulated::Bool=false)
    st.constraint_clusters === nothing && return 0.0
    v = _cluster_virial_buffer(st; accumulated)
    return sum(c -> CUDA.mapreduce(Float64, +, view(v, :, c)), 1:3)
end

function _cluster_virial_components(st; accumulated::Bool=false)
    st.constraint_clusters === nothing && return ntuple(_ -> 0.0, 6)
    v = _cluster_virial_buffer(st; accumulated)
    return ntuple(c -> CUDA.mapreduce(Float64, +, view(v, :, c)), 6)
end

function _cluster_intramolecular_virial_trace(st)
    st.constraint_clusters === nothing && return 0.0
    return ConstraintClusters.intramolecular_virial_trace(
        st.constraint_clusters.workspace,
        (st.rx, st.ry, st.rz), (st.fx, st.fy, st.fz), st.box3)
end
