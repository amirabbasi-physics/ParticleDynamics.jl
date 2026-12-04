# =========================
#   Long-range 1/r⁶ lattice dispersion: state coupling
# =========================

# Per-type dispersion mesh weights s6 >= 0 and single Lennard-Jones cutoff. Geometric tables
# split exactly via √c6_aa; non-geometric (Lorentz–Berthelot) tables use the composition-weighted
# Rank-1 SVD (Perron–Frobenius) leading eigenvector of W^(1/2) C6 W^(1/2) on the mesh and carry
# the residual `-(c6_ij - s6_i s6_j)/r^6` C²-switched to zero on `[lb_switch_fraction*r_c, r_c]`.
function _dispersion_type_weights(st::SimulationState{T}) where {T}
    st.nb_kind == NB_KIND_LJ ||
        throw(ArgumentError("Lattice dispersion needs a Lennard-Jones state (nonbonded=:lj)."))
    st.sigma_particle === nothing ||
        throw(ArgumentError("Lattice dispersion does not support per-particle σ (mixed-size LJ) yet."))
    lj, _ = _cluster_lj_table(st)
    n = Int(lj.ntypes)
    sep = ClusterPairs._separable(lj.table, n)
    if sep !== nothing
        s6t, _, rc2 = sep
        return s6t, sqrt(rc2)
    end
    counts = zeros(Int, n)
    @inbounds for t in Array(st.typeid)
        1 <= t <= n && (counts[t] += 1)
    end
    s6t, rc2 = ClusterPairs._table_dispersion_weights(lj.table, n; counts=counts)
    return s6t, sqrt(rc2)
end

"""
    attach_dispersion!(st, spec::Electrostatics.DispersionSpec) -> st

Attach a long-range `1/r⁶` lattice-dispersion solver to a 3D Lennard-Jones state. The mesh
carries `−√c6ᵢ √c6ⱼ Φ₆(r)` for every periodic pair (including the mandatory `k = 0` term in the
energy and the diagonal virial); the cluster-pair kernel carries `−c6 (1/r⁶ − Φ₆)` inside the
cutoff. The Lennard-Jones cutoff must equal `spec.real_cutoff`, and the c6 coefficients must
mix geometrically. LJ-excluded (bonded) pairs are removed from the mesh as well. The state
moves to the cluster-pair backend.
"""
function attach_dispersion!(st::SimulationState{T}, spec::Electrostatics.DispersionSpec) where {T<:AbstractFloat}
    _is_3d(st) || throw(ArgumentError("Lattice dispersion supports 3D periodic boxes only."))
    st.external_potential === nothing ||
        throw(ArgumentError("External potentials replace all internal forces and cannot be combined with lattice dispersion."))
    st.vdw_modifier in (:none, :potential_shift) ||
        throw(ArgumentError("Lattice dispersion replaces the cutoff treatment of the c6 term; use vdw_modifier=:none or :potential_shift."))
    s6t, rc = _dispersion_type_weights(st)
    isapprox(rc, spec.real_cutoff; rtol=1e-6) ||
        throw(ArgumentError("The Lennard-Jones cutoff ($(rc)) must equal the dispersion real_cutoff ($(spec.real_cutoff))."))
    typ = Array(st.typeid)
    weights = [s6t[t] for t in typ]
    solver = Electrostatics.DispersionSolver(spec, T, st.box3::Definitions.Box3{T}, weights,
                                             Tuple{Int32,Int32,Float64}[], _slot_of_ids(st))
    st.dispersion = solver
    st.dispersion_s6 = CuArray(T.(s6t))      # √c6 per type (the mesh reads s6t[typeid[i]])
    fill!(st.virial_global, zero(T))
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
function detach_dispersion!(st::SimulationState{T}) where {T}
    st.dispersion = nothing
    st.dispersion_s6 = nothing
    cfg = st.cluster_config
    (cfg !== nothing && get(cfg, :auto, false) && st.electrostatics === nothing && isempty(st.lj_exceptions)) &&
        set_nonbonded_backend!(st, :ell)
    st.electrostatics === nothing && (fill!(st.virial_global, zero(T)); fill!(st.virial_global_accum, 0.0))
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
dispersion_weights(st::SimulationState) = TypeWeights(CUDA.cudaconvert(st.typeid), CUDA.cudaconvert(st.dispersion_s6))

"""
    dispersion_energy(st) -> NamedTuple

Diagnostic mesh, self and `k = 0` parts of the lattice-dispersion energy (host read, scratch
buffers; not for the hot path).
"""
function dispersion_energy(st::SimulationState{T}) where {T}
    s = st.dispersion
    s === nothing && throw(ArgumentError("No lattice-dispersion solver is attached."))
    N = length(st.rx)
    fx = CUDA.zeros(T, N); fy = CUDA.zeros(T, N); fz = CUDA.zeros(T, N); E = CUDA.zeros(T, N); Vg = CUDA.zeros(T, 6)
    w = dispersion_weights(st)
    Electrostatics.mesh_transform!(s, st.rx, st.ry, st.rz, w, true, s.identity_order)
    Electrostatics.mesh_gather!(s, st.rx, st.ry, st.rz, w, fx, fy, fz, E, Vg, true, s.identity_order)
    W = Float64.(Array(Vg))
    return (reciprocal=Electrostatics.dispersion_mesh_energy(s), self=Electrostatics.dispersion_self_energy(s),
            zero_mode=Electrostatics.dispersion_zero_mode_energy(s),
            reciprocal_virial=(xx=W[1], yy=W[2], zz=W[3], xy=W[4], xz=W[5], yz=W[6]))
end
