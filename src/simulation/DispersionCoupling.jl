# =========================
#   Long-range 1/r⁶ lattice dispersion: state coupling
# =========================

const _DISP_RANK2_S62 = WeakKeyDict{Any,Any}()
const _DISP_PER_PARTICLE = WeakKeyDict{Any,Bool}()

# Per-type dispersion mesh weights `(s6_1, s6_2_or_nothing, sign2, rc)`.
function _dispersion_type_weights(st::SimulationState{T}; lb_rank::Int=1) where {T}
    st.nb_kind == NB_KIND_LJ ||
        throw(ArgumentError("Lattice dispersion needs a Lennard-Jones state (nonbonded=:lj), or pass explicit `s6_weights`."))
    st.sigma_particle === nothing ||
        throw(ArgumentError("Lattice dispersion does not support per-particle σ (mixed-size LJ) yet."))
    lj, _ = _cluster_lj_table(st)
    n = Int(lj.ntypes)
    sep = ClusterPairs._separable(lj.table, n)
    if sep !== nothing
        s6t, _, rc2 = sep
        return s6t, nothing, 1.0, sqrt(rc2)
    end
    counts = zeros(Int, n)
    @inbounds for t in Array(st.typeid)
        1 <= t <= n && (counts[t] += 1)
    end
    if lb_rank == 2
        decomp, rc2 = Electrostatics.dispersion_rank2_from_table(lj.table, n; counts=counts)
        if decomp.effective_rank == 2
            return decomp.s6_1, decomp.s6_2, decomp.sign2, sqrt(rc2)
        end
        return decomp.s6_1, nothing, 1.0, sqrt(rc2)
    end
    s6t, rc2 = ClusterPairs._table_dispersion_weights(lj.table, n; counts=counts)
    return s6t, nothing, 1.0, sqrt(rc2)
end

"""
    attach_dispersion!(st, spec::Electrostatics.DispersionSpec;
                       s6_weights=nothing, dynamic_weights=false) -> st

Attach a long-range `1/r⁶` lattice-dispersion solver to a 3D state (`:lj` or
`:replace_pairs` / custom pair functor with explicit per-particle or per-type
`s6_weights`). When `spec.lb_rank == 2` on a non-geometric Lorentz–Berthelot
table, computes the signed Rank-2 SVD `C₆` decomposition (`TriMeshWorkspace`
when co-gridded with electrostatics). The state moves to the `:cluster` backend.
"""
function attach_dispersion!(st::SimulationState{T,Tf}, spec::Electrostatics.DispersionSpec;
                            s6_weights=nothing, dynamic_weights::Bool=false) where {T<:AbstractFloat,Tf<:AbstractFloat}
    _is_3d(st) || throw(ArgumentError("Lattice dispersion supports 3D periodic boxes only."))
    if st.external_potential !== nothing && external_force_mode(st.external_potential) === :replace
        throw(ArgumentError("External potentials with external_force_mode=:replace cannot be combined with lattice dispersion."))
    end
    st.vdw_modifier in (:none, :potential_shift) ||
        throw(ArgumentError("Lattice dispersion replaces the cutoff treatment of the c6 term; use vdw_modifier=:none or :potential_shift."))
    N = length(st.rx)
    s6_2_t = nothing
    sign2 = 1.0
    if s6_weights !== nothing
        w_host = Float64.(collect(s6_weights))
        all(x -> isfinite(x) && x >= 0.0, w_host) ||
            throw(ArgumentError("s6_weights must be finite and >= 0."))
        if length(w_host) == N
            weights = st.tag === nothing ? w_host : w_host[Array(st.tag)]
            s6_store = CuArray(Tf.(weights))
            is_per_atom = true
        else
            typ = Array(st.typeid)
            maximum(typ; init=0) <= length(w_host) ||
                throw(DimensionMismatch("s6_weights length ($(length(w_host))) smaller than max typeid."))
            weights = Float64[w_host[t] for t in typ]
            s6_store = CuArray(Tf.(w_host))
            is_per_atom = false
        end
        box_arg = if st.triclinic_box !== nothing && !Definitions.is_orthorhombic(st.triclinic_box)
            applicable(Electrostatics.DispersionSolver, spec, Tf, st.triclinic_box, weights, Tuple{Int32,Int32,Float64}[], _slot_of_ids(st)) ||
                throw(ArgumentError("Long-range dispersion solver does not support sheared triclinic boxes yet; use an orthorhombic box."))
            st.triclinic_box
        else
            st.box3::Definitions.Box3{T}
        end
        solver = Electrostatics.DispersionSolver(spec, Tf, box_arg, weights,
                                                 Tuple{Int32,Int32,Float64}[], _slot_of_ids(st);
                                                 dynamic_weights=dynamic_weights)
        st.dispersion = solver
        st.dispersion_s6 = s6_store
        _DISP_PER_PARTICLE[solver] = is_per_atom
    else
        s6t, s6_2_t, sign2, rc = _dispersion_type_weights(st; lb_rank=spec.lb_rank)
        isapprox(rc, spec.real_cutoff; rtol=1e-6) ||
            throw(ArgumentError("The Lennard-Jones cutoff ($(rc)) must equal the dispersion real_cutoff ($(spec.real_cutoff))."))
        typ = Array(st.typeid)
        weights = Float64[s6t[t] for t in typ]
        box_arg = if st.triclinic_box !== nothing && !Definitions.is_orthorhombic(st.triclinic_box)
            applicable(Electrostatics.DispersionSolver, spec, Tf, st.triclinic_box, weights, Tuple{Int32,Int32,Float64}[], _slot_of_ids(st)) ||
                throw(ArgumentError("Long-range dispersion solver does not support sheared triclinic boxes yet; use an orthorhombic box."))
            st.triclinic_box
        else
            st.box3::Definitions.Box3{T}
        end
        solver = Electrostatics.DispersionSolver(spec, Tf, box_arg, weights,
                                                 Tuple{Int32,Int32,Float64}[], _slot_of_ids(st);
                                                 dynamic_weights=dynamic_weights)
        if s6_2_t !== nothing
            weights2 = Float64[s6_2_t[t] for t in typ]
            Electrostatics.set_solver_dispersion_rank2_weights!(solver, weights, weights2, sign2)
            _DISP_RANK2_S62[solver] = CuArray(Tf.(s6_2_t))
        end
        st.dispersion = solver
        st.dispersion_s6 = CuArray(Tf.(s6t))      # √c6 per type (the mesh reads s6t[typeid[i]])
        _DISP_PER_PARTICLE[solver] = false
    end
    fill!(st.virial_global, zero(Tf))
    if st.nonbonded_backend !== :cluster
        set_nonbonded_backend!(st, :cluster)
        st.cluster_config = merge(st.cluster_config, (auto=true,))
    end
    st.cluster = nothing
    invalidate_forces!(st)
    return st
end

"""
    detach_dispersion!(st) -> st
"""
function detach_dispersion!(st::SimulationState{T,Tf}) where {T,Tf}
    if st.dispersion !== nothing
        delete!(_DISP_RANK2_S62, st.dispersion)
        delete!(_DISP_PER_PARTICLE, st.dispersion)
    end
    st.dispersion = nothing
    st.dispersion_s6 = nothing
    cfg = st.cluster_config
    keep_cluster = (st.electrostatics !== nothing) || !isempty(st.lj_exceptions) ||
                   (st.pair_potential isa ClusterPairs.AbstractClusterPairFunctor) ||
                   (st.external_potential !== nothing &&
                    (external_force_mode(st.external_potential) === :replace_pairs ||
                     !isempty(cluster_edge_specs(st.external_potential))))
    (cfg !== nothing && get(cfg, :auto, false) && !keep_cluster) &&
        set_nonbonded_backend!(st, :ell)
    st.electrostatics === nothing && (fill!(st.virial_global, zero(Tf)); fill!(st.virial_global_accum, 0.0))
    st.cluster = nothing
    invalidate_forces!(st)
    return st
end

"""
    TypeWeights(typ, w)

Device-side per-particle weight `w[typ[i]]` (isbits, built from device arrays), used as the
"charge" array of the dispersion mesh so it stays consistent when the engine permutes particles.
"""
struct TypeWeights{A,B}
    typ::A
    w::B
end
@inline Base.getindex(t::TypeWeights, i::Integer) = @inbounds t.w[t.typ[i]]
function dispersion_weights(st::SimulationState)
    s6 = st.dispersion_s6
    s6 === nothing && return nothing
    per_atom = st.dispersion !== nothing && get(_DISP_PER_PARTICLE, st.dispersion, false)
    if (per_atom || st.nb_kind != NB_KIND_LJ) && length(s6) == length(st.rx)
        return s6
    end
    return TypeWeights(CUDA.cudaconvert(st.typeid), CUDA.cudaconvert(s6))
end

_dispersion_s6_2(st::SimulationState) = st.dispersion === nothing ? nothing : get(_DISP_RANK2_S62, st.dispersion, nothing)

function dispersion_weights_rank2(st::SimulationState)
    s6_2 = _dispersion_s6_2(st)
    s6_2 === nothing && return nothing
    return TypeWeights(CUDA.cudaconvert(st.typeid), CUDA.cudaconvert(s6_2))
end

"""
    dispersion_energy(st) -> NamedTuple

Diagnostic mesh, self and `k = 0` parts of the lattice-dispersion energy (host read, scratch
buffers; not for the hot path).
"""
function dispersion_energy(st::SimulationState{T,Tf}) where {T,Tf}
    s = st.dispersion
    s === nothing && throw(ArgumentError("No lattice-dispersion solver is attached."))
    N = length(st.rx)
    fx = CUDA.zeros(Tf, N); fy = CUDA.zeros(Tf, N); fz = CUDA.zeros(Tf, N); E = CUDA.zeros(Tf, N); Vg = CUDA.zeros(Tf, 6)
    w = dispersion_weights(st)
    Electrostatics.mesh_transform!(s, st.rx, st.ry, st.rz, w, true, s.identity_order)
    Electrostatics.mesh_gather!(s, st.rx, st.ry, st.rz, w, fx, fy, fz, E, Vg, true, s.identity_order)
    emesh = Electrostatics.dispersion_mesh_energy(s)
    W = Float64.(Array(Vg))
    w2 = dispersion_weights_rank2(st)
    if w2 !== nothing
        Electrostatics.mesh_transform!(s, st.rx, st.ry, st.rz, w2, true, s.identity_order)
        emesh += s.sign2 * Electrostatics.dispersion_mesh_energy(s)
        acc2 = Array(s.ws.acc)
        for c in 1:6
            W[c] += s.sign2 * acc2[c + 1]
        end
    end
    return (reciprocal=emesh, self=Electrostatics.dispersion_self_energy(s),
            zero_mode=Electrostatics.dispersion_zero_mode_energy(s),
            reciprocal_virial=(xx=W[1], yy=W[2], zz=W[3], xy=W[4], xz=W[5], yz=W[6]))
end
