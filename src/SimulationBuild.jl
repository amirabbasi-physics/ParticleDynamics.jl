# =========================
#   Build simulation
# =========================
function _normalize_build_masses(backend::Backends.AbstractBackend,
                                 ::Type{T},
                                 N::Int,
                                 mass) where {T<:AbstractFloat}
    if mass isa Real
        massT = T(mass)
        massT >= zero(T) || throw(ArgumentError("mass must be >= 0."))
        return massT, nothing, nothing
    elseif mass isa AbstractVector
        host = T.(collect(mass))
        length(host) == N || throw(ArgumentError("Mass vectors must have length $(N)."))
        all(mi -> mi >= zero(T), host) ||
            throw(ArgumentError("Mass vectors must contain only nonnegative entries."))
        isempty(host) && return one(T), nothing, nothing
        if all(mi -> isapprox(mi, host[1]; atol=zero(T), rtol=zero(T)), host)
            return host[1], nothing, nothing
        end
        inv_host = similar(host)
        @inbounds for i in eachindex(host)
            inv_host[i] = host[i] > zero(T) ? inv(host[i]) : zero(T)
        end
        return host[1], Backends.from_host(backend, host), Backends.from_host(backend, inv_host)
    end
    throw(ArgumentError("mass must be a real scalar or a length-N vector."))
end

function _remove_com_drift!(backend::Backends.AbstractBackend,
                            vx::CuArray{T,1},
                            vy::CuArray{T,1},
                            mass::T) where {T<:AbstractFloat}
    N = length(vx)
    (N == 0 || !(mass > zero(T))) && return nothing
    Vx = Backends.sum_elements(backend, vx) / T(N)
    Vy = Backends.sum_elements(backend, vy) / T(N)
    @. vx = vx - Vx
    @. vy = vy - Vy
    return nothing
end

function _remove_com_drift!(backend::Backends.AbstractBackend,
                            vx::CuArray{T,1},
                            vy::CuArray{T,1},
                            vz::CuArray{T,1},
                            mass::T) where {T<:AbstractFloat}
    N = length(vx)
    (N == 0 || !(mass > zero(T))) && return nothing
    Vx = Backends.sum_elements(backend, vx) / T(N)
    Vy = Backends.sum_elements(backend, vy) / T(N)
    Vz = Backends.sum_elements(backend, vz) / T(N)
    @. vx = vx - Vx
    @. vy = vy - Vy
    @. vz = vz - Vz
    return nothing
end

function _remove_com_drift!(backend::Backends.AbstractBackend,
                            vx::CuArray{T,1},
                            vy::CuArray{T,1},
                            mass_particle::CuArray{T,1}) where {T<:AbstractFloat}
    Mtot = Backends.sum_elements(backend, mass_particle)
    Mtot > zero(T) || return nothing
    Vx = Backends.sum_elements(backend, vx .* mass_particle) / Mtot
    Vy = Backends.sum_elements(backend, vy .* mass_particle) / Mtot
    @. vx = ifelse(mass_particle > zero(T), vx - Vx, vx)
    @. vy = ifelse(mass_particle > zero(T), vy - Vy, vy)
    return nothing
end

function _remove_com_drift!(backend::Backends.AbstractBackend,
                            vx::CuArray{T,1},
                            vy::CuArray{T,1},
                            vz::CuArray{T,1},
                            mass_particle::CuArray{T,1}) where {T<:AbstractFloat}
    Mtot = Backends.sum_elements(backend, mass_particle)
    Mtot > zero(T) || return nothing
    Vx = Backends.sum_elements(backend, vx .* mass_particle) / Mtot
    Vy = Backends.sum_elements(backend, vy .* mass_particle) / Mtot
    Vz = Backends.sum_elements(backend, vz .* mass_particle) / Mtot
    @. vx = ifelse(mass_particle > zero(T), vx - Vx, vx)
    @. vy = ifelse(mass_particle > zero(T), vy - Vy, vy)
    @. vz = ifelse(mass_particle > zero(T), vz - Vz, vz)
    return nothing
end

"""
    build_simulation(; N, box, cutoff=1, skin=0.4, cap=Int32(96),
                      neigh_interval=20, use_neighborlist=true,
                      epsilon=1, sigma=1, gamma=1, temperature=1,
                      noise_corr_time=nothing, dt=0.001,
                      mass=1, bonds=nothing, bonding=nothing,
                      nonbonded=:lj, softrep_params=nothing, backend=:cuda,
                      precision=:f32, unwrapped_positions::Bool=false,
                      spatial_reorder::Bool=true, reorder_interval::Int=500,
                      exclude_bonded_pairs::Bool=true, neighbor_cutoff=nothing,
                      charges=nothing, nonbonded_backend=:ell, prune_buffer=nothing)

Construct a [`SimulationState`](@ref) with GPU-resident SoA arrays and a
neighbor list configured for the requested potential. All inputs are keyword
arguments so that scripts can copy known-good parameter sets directly from the
`examples/` directory without ambiguity.

Key behaviors:
- The simulation dimensionality (2D vs 3D) is inferred from the length of
  `box`. Positions/velocities/forces allocate the corresponding CuArrays.
- For `nonbonded = :wca` the neighbor cutoff is forced to the physical WCA
  value `r_c = 2^(1/6) σ` even if a larger `cutoff` was passed, guaranteeing
  that kernels reuse the validated parameter sets from the packaged examples.
- `temperature` accepts either a scalar or length-`N` vector and is used to
  initialize velocities. Stochastic integrator parameters are constructed
  later via explicit specs such as [`velocityverlet`](@ref) and
  [`eulermaruyama`](@ref).
- `mass` accepts either a scalar or a length-`N` vector. Initial velocities are
  drawn from a Maxwell–Boltzmann distribution with width `sqrt(kT / m)` for
  particles with positive mass, then centered to remove center-of-mass drift.
- When `unwrapped_positions=true`, additional `rx_unwrap`/`ry_unwrap`/`rz_unwrap`
  buffers track continuous positions across periodic boundaries.
- With `spatial_reorder=true` (the default) and a dense cell list, NVE runs
  periodically permute all per-particle arrays into cell-sorted order (at most
  once per `reorder_interval` steps, at a neighbor rebuild). This keeps
  storage order aligned with space, which is essential for force-kernel memory
  locality at large `N`. `st.tag[k]` records the build-time id of the particle
  in slot `k`, and GSD/restart output is written in build-time order.
  `Filters.Indices` are particle ids and are mapped to current slots through
  `st.tag`; typeid-based selections remain valid because `typeid` is permuted
  consistently. Pass `spatial_reorder=false` if external code indexes the state
  arrays directly by fixed particle number.
- `nonbonded = :none` builds a state without a short-range vdW term (pure
  charged or purely bonded systems); `cutoff` then only sizes the neighbor
  list.
- `neighbor_cutoff` widens the neighbor-list radius beyond the vdW cutoff
  (e.g. to a longer real-space Coulomb cutoff) without changing the vdW
  potential, which keeps applying its own cutoff.
- `charges` (length `N`, caller's charge unit) allocates `st.charge`; attach a
  long-range solver with [`attach_electrostatics!`](@ref).
- `vdw_modifier = :potential_shift` shifts each Lennard-Jones pair energy to
  zero at its cutoff (forces unchanged; see [`set_vdw_modifier!`](@ref)).
- `nonbonded_backend = :cluster` evaluates Lennard-Jones and real-space
  Coulomb with the fused cluster-pair engine instead of per-particle neighbor
  rows (3D; see [`set_nonbonded_backend!`](@ref), which also documents
  `prune_buffer`).

Example (2D WCA fluid, N=4096):

```julia
st = build_simulation(N=4096, box=(250f0, 250f0),
                      cutoff=Float32(2^(1/6)), skin=Float32(2^(1/6))/2,
                      cap=Int32(250), neigh_interval=50,
                      epsilon=1f4, sigma=1f0,
                      gamma=615f0, temperature=10f0,
                      dt=1f-5, nonbonded=:wca, precision=:f32)
copyto!(st.rx, Float32[3 * mod(i - 1, 64) - 95 for i in 1:4096])
copyto!(st.ry, Float32[3 * ((i - 1) ÷ 64) - 95 for i in 1:4096])
vv = velocityverlet(st; gamma=615f0, temperature=10f0, dt=1f-5)
step!(st, vv, 1f-5; compute_energy=false)
```

Returns an allocated `SimulationState`. Assign particle coordinates before the
first step; the initial dense neighbor build is deferred until the first force
evaluation or explicit neighbor update. Stochastic controls such as
`noise_corr_time` now belong to the explicit integrator spec rather than the
core simulation state.
"""
function build_simulation(;N::Int,
                           box,
                           cutoff::Real=1.0,
                           skin::Real=0.4,
                           cap::Int32=Int32(96),
                           neigh_interval::Int=20,
                           use_neighborlist::Bool=true,
                           epsilon::Real=1,
                           sigma::Real=1,
                           gamma::Union{AbstractVector{<:Real},Real,Nothing}=1,
                           temperature::Union{AbstractVector{<:Real},Real}=1,
                           noise_corr_time::Union{AbstractVector{<:Real},Real,Nothing}=nothing,
                           dt::Real=0.001,
                           mass::Union{AbstractVector{<:Real},Real}=1,
                           bonds::Union{Nothing,AbstractVector{<:Tuple{<:Integer,<:Integer}}}=nothing,
                           bonding::Union{Nothing,Definitions.BondPotential}=nothing,
                           nonbonded::Symbol = :lj,
                           softrep_params::Union{Nothing,Definitions.SoftRepulsiveParams{<:Real}}=nothing,
                           backend::Union{Backends.AbstractBackend,Symbol}=:cuda,
                           precision::Symbol = :f32,
                           unwrapped_positions::Bool = false,
                           spatial_reorder::Bool = true,
                           reorder_interval::Int = 500,
                           exclude_bonded_pairs::Bool = true,
                           neighbor_cutoff::Union{Nothing,Real} = nothing,
                           charges::Union{Nothing,AbstractVector{<:Real}} = nothing,
                           nonbonded_backend::Symbol = :ell,
                           prune_buffer::Union{Nothing,Real} = nothing,
                           vdw_modifier::Symbol = :none,
                           vdw_switch_distance::Union{Nothing,Real} = nothing,
                           force_accumulation::Symbol = :float32,
                           pair_potential = nothing)

    0 < N < typemax(Int32) || throw(ArgumentError("Simulation particle count must satisfy 0 < N < typemax(Int32)."))
    backend_impl = Backends.normalize_backend(backend)
    Backends.ensure_available(backend_impl)
    # Backend selection is currently a build/storage boundary only.
    # The execution path below still allocates CuArray-backed state and relies
    # on CUDA-specific kernels in neighbor, force, and integrator code.

    D = length(box)
    D in (2, 3) || throw(ArgumentError("box must have length 2 or 3; got length $(D)."))

    T, Tf = resolve_precision(precision)

    if pair_potential !== nothing
        (pair_potential isa AbstractPairPotential || pair_potential isa ClusterPairs.AbstractClusterPairFunctor) ||
            throw(ArgumentError("pair_potential must subtype AbstractPairPotential or ClusterPairs.AbstractClusterPairFunctor; got $(typeof(pair_potential))."))
        if pair_potential isa ClusterPairs.AbstractClusterPairFunctor && nonbonded_backend !== :cluster
            throw(ArgumentError("AbstractClusterPairFunctor requires nonbonded_backend=:cluster; got :$(nonbonded_backend)."))
        end
        vdw_modifier === :none ||
            throw(ArgumentError("vdw_modifier=:$(vdw_modifier) applies to Lennard-Jones only, not custom pair_potential."))
        pot_rc = _custom_pair_cutoff(pair_potential, nothing)
        (isfinite(pot_rc) && pot_rc > 0.0) ||
            throw(ArgumentError("pair_cutoff(pair_potential) must be finite and positive; got $(pot_rc)."))
    end

    epsilonF = Tf(epsilon)
    sigmaF   = Tf(sigma)
    requested_cutoff = Tf(cutoff)
    nb_cutoff = if pair_potential !== nothing
        Tf(_custom_pair_cutoff(pair_potential, nothing))
    elseif nonbonded === :wca
        sigmaF * Tf(WCA_RC_FACTOR)
    else
        requested_cutoff
    end
    rcut_factor = sigmaF == zero(Tf) ? Tf(1) : nb_cutoff / sigmaF
    list_cutoff = neighbor_cutoff === nothing ? T(nb_cutoff) : max(T(nb_cutoff), T(neighbor_cutoff))

    rx = Backends.allocate_vector(backend_impl, T, N); ry = Backends.allocate_vector(backend_impl, T, N)
    vx = Backends.allocate_vector(backend_impl, T, N); vy = Backends.allocate_vector(backend_impl, T, N)
    fx = Backends.allocate_vector(backend_impl, Tf, N); fy = Backends.allocate_vector(backend_impl, Tf, N)
    rz = nothing; vz = nothing; fz = nothing
    rx_unwrap = unwrapped_positions ? Backends.allocate_vector(backend_impl, Float64, N) : nothing
    ry_unwrap = unwrapped_positions ? Backends.allocate_vector(backend_impl, Float64, N) : nothing
    rz_unwrap = nothing

    f0x = Backends.allocate_vector(backend_impl, Tf, N)
    f0y = Backends.allocate_vector(backend_impl, Tf, N)
    f0z = nothing

    if D == 3
        rz  = Backends.allocate_vector(backend_impl, T, N)
        vz  = Backends.allocate_vector(backend_impl, T, N)
        fz  = Backends.allocate_vector(backend_impl, Tf, N)
        f0z = Backends.allocate_vector(backend_impl, Tf, N)
        if unwrapped_positions
            rz_unwrap = Backends.allocate_vector(backend_impl, Float64, N)
        end
    end

    fill!(rx, zero(T)); fill!(ry, zero(T))
    rz === nothing || fill!(rz, zero(T))
    rx_unwrap === nothing || fill!(rx_unwrap, 0.0)
    ry_unwrap === nothing || fill!(ry_unwrap, 0.0)
    rz_unwrap === nothing || fill!(rz_unwrap, 0.0)

    fill!(fx, zero(Tf)); fill!(fy, zero(Tf)); fz === nothing || fill!(fz, zero(Tf))
    fill!(f0x, zero(Tf)); fill!(f0y, zero(Tf)); f0z === nothing || fill!(f0z, zero(Tf))

    mass_scalar, mass_particle, inv_mass_particle =
        _normalize_build_masses(backend_impl, T, N, mass)
    temperature_vec = _device_particle_buffer(backend_impl, T, N, temperature, "temperature")

    if D == 2
        if inv_mass_particle === nothing
            _init_vel2!(vx, vy, temperature_vec, mass_scalar)
            _remove_com_drift!(backend_impl, vx, vy, mass_scalar)
        else
            _init_vel2!(vx, vy, temperature_vec, inv_mass_particle)
            _remove_com_drift!(backend_impl, vx, vy, mass_particle::CuArray{T,1})
        end
    else
        if inv_mass_particle === nothing
            _init_vel3!(vx, vy, vz::CuArray{T,1}, temperature_vec, mass_scalar)
            _remove_com_drift!(backend_impl, vx, vy, vz::CuArray{T,1}, mass_scalar)
        else
            _init_vel3!(vx, vy, vz::CuArray{T,1}, temperature_vec, inv_mass_particle)
            _remove_com_drift!(backend_impl, vx, vy, vz::CuArray{T,1}, mass_particle::CuArray{T,1})
        end
    end

    typeid = Backends.fill_vector(backend_impl, Int32(1), N)

    boxT = D == 2 ? (T(box[1]), T(box[2])) : (T(box[1]), T(box[2]), T(box[3]))
    rlist_f = Float64(list_cutoff) + Float64(skin)
    min_box_f = minimum(Float64.(boxT))
    # Small boxes with fewer than 3 cell-widths per side cannot build a dense cell list,
    # but remain valid for `:cluster` (which requires 2*rc < L and clamps skin) and for
    # all-pairs (2*(rc+skin) <= L). Avoid failing prematurely in dense-cell allocation.
    small_box_allpairs = (min_box_f < 3.0 * rlist_f) &&
                         (nonbonded_backend === :cluster || min_box_f >= 2.0 * rlist_f)
    if use_neighborlist && !small_box_allpairs
        # Coordinates are filled by the caller/workflow after allocation. Building
        # against zeros here is quadratic and can overflow before initialization.
        # First force evaluation (or explicit update) builds the actual rows.
        nbh = NeighborLists._alloc_neighbor_matrix(T, N, D, boxT, list_cutoff, T(skin), cap)
    else
        ap_cutoff = (nonbonded === :none && pair_potential === nothing && neighbor_cutoff === nothing) ? zero(T) : list_cutoff
        if D == 2
            nbh = NeighborLists.build_neighbors_allpairs!(rx, ry; box=boxT, cutoff=ap_cutoff, cap, skin=T(skin))
        else
            nbh = NeighborLists.build_neighbors_allpairs!(rx, ry, rz; box=boxT, cutoff=ap_cutoff, cap, skin=T(skin))
        end
    end

    lj = Definitions.LJParams{Tf}(epsilonF, sigmaF, nb_cutoff)
    noise_corr_time === nothing ||
        throw(ArgumentError("build_simulation no longer accepts `noise_corr_time`; pass it to an explicit integrator constructor such as velocityverlet(st; gamma=..., temperature=..., noise_corr_time=..., dt=...)."))

    Epot = Backends.allocate_vector(backend_impl, Tf, N); fill!(Epot, zero(Tf))
    dq   = Backends.allocate_vector(backend_impl, Tf, N); fill!(dq, zero(Tf))
    dU   = Backends.allocate_vector(backend_impl, Tf, N); fill!(dU, zero(Tf))
    Ekin = Backends.allocate_vector(backend_impl, T, N); fill!(Ekin, zero(T))
    virial = Backends.allocate_vector(backend_impl, Tf, N); fill!(virial, zero(Tf))
    nvirial = D == 2 ? 3 : 6
    virial_nonbonded = Backends.allocate_matrix(backend_impl, Tf, N, nvirial); fill!(virial_nonbonded, zero(Tf))
    virial_bonded = Backends.allocate_matrix(backend_impl, Tf, N, nvirial); fill!(virial_bonded, zero(Tf))
    virial_tensor = Backends.allocate_matrix(backend_impl, Tf, N, nvirial); fill!(virial_tensor, zero(Tf))
    Epot_accum = Backends.allocate_vector(backend_impl, Float64, N); fill!(Epot_accum, 0.0)
    Ekin_accum = Backends.allocate_vector(backend_impl, Float64, N); fill!(Ekin_accum, 0.0)
    virial_accum = Backends.allocate_vector(backend_impl, Float64, N); fill!(virial_accum, 0.0)
    virial_tensor_accum = Backends.allocate_matrix(backend_impl, Float64, N, nvirial); fill!(virial_tensor_accum, 0.0)

    local bondlist
    if bonds === nothing
        bondlist = nothing
    else
        bondlist = BondedForces.build_bondlist(N, bonds)
    end

    local nb_tag::UInt8
    local srp::Union{Nothing,Definitions.SoftRepulsiveParams{Tf}}
    if pair_potential !== nothing
        nb_tag = NB_KIND_CUSTOM
        srp = nothing
    elseif nonbonded === :lj
        nb_tag = NB_KIND_LJ
        srp = nothing
    elseif nonbonded === :wca
        nb_tag = NB_KIND_WCA
        srp = nothing
    elseif nonbonded === :soft_repulsive || nonbonded === :softrep || nonbonded === :soft
        nb_tag = NB_KIND_SOFTREP
        srp = softrep_params === nothing ?
            Definitions.SoftRepulsiveParams{Tf}(epsilonF, sigmaF) :
            Definitions.SoftRepulsiveParams{Tf}(Tf(softrep_params.ϵ), Tf(softrep_params.σ))
    elseif nonbonded === :none
        nb_tag = NB_KIND_NONE
        srp = nothing
    else
        error("Unknown nonbonded=:$(nonbonded). Use :lj, :wca, :soft_repulsive, or :none")
    end

    charge = nothing
    if charges !== nothing
        length(charges) == N || throw(ArgumentError("charges must have length $(N)."))
        host_q = Tf.(collect(charges))
        all(isfinite, host_q) || throw(ArgumentError("charges must be finite."))
        charge = Backends.from_host(backend_impl, host_q)
    end
    virial_global = Backends.allocate_vector(backend_impl, Tf, nvirial); fill!(virial_global, zero(Tf))
    virial_global_accum = Backends.allocate_vector(backend_impl, Float64, nvirial); fill!(virial_global_accum, 0.0)

    local bond_spec
    if bonding !== nothing
        if bonding isa Definitions.HarmonicBond
            p = (bonding::Definitions.HarmonicBond).params
            bond_spec = Definitions.HarmonicBond{Tf}(Definitions.HarmonicBondParams{Tf}(Tf(p.k), Tf(p.r0)))
        elseif bonding isa Definitions.FENEBond
            p = (bonding::Definitions.FENEBond).params
            bond_spec = Definitions.FENEBond{Tf}(Definitions.FENEParams{Tf}(Tf(p.k), Tf(p.R0)))
        else
            throw(ArgumentError("Unsupported BondPotential subtype $(typeof(bonding)); expected HarmonicBond or FENEBond."))
        end
    else
        bond_spec = nothing
    end

    # Spatial reordering keeps per-particle arrays in cell-sorted order for
    # memory locality. Only meaningful with a cell list, and unsupported with
    # `Filters.Indices` are particle ids resolved through `tag`; raw external index lists
    # require `spatial_reorder=false`. Bonded topology keeps build-time ids and is mapped
    # through `tag`/`slot_of` once the device engine sorts the state.
    tag = (spatial_reorder && use_neighborlist) ? CuArray(Int32.(1:N)) : nothing

    st = SimulationState(rx, ry, rz, rx_unwrap, ry_unwrap, rz_unwrap, vx, vy, vz, fx, fy, fz,
                         f0x, f0y, f0z,
                         typeid,
                         nothing,
                         nothing,
                         nbh, neigh_interval, lj,
                         nothing, rcut_factor,
                         nothing, nothing, nothing,
                         bondlist, bond_spec,
                         mass_scalar, mass_particle, inv_mass_particle, T(dt),
                         Epot, dq, dU, Ekin, virial, virial_nonbonded, virial_bonded, virial_tensor,
                         Epot_accum, Ekin_accum, virial_accum, virial_tensor_accum,
                         0, UInt8(0), nb_tag, srp,
                         FREEZE_NONE, -1, true, nothing, zero(T), nothing, nothing, nothing,
                         false, nothing, nothing, nothing,
                         tag, -1, reorder_interval,
                         nothing, exclude_bonded_pairs, false, false, nothing, nothing, nothing,
                         charge, nothing, virial_global, virial_global_accum, false,
                         :ell, nothing, nothing,
                         nothing, nothing, nothing, :none, nothing, nothing,
                         0.0, nothing, nothing, :float32, Tuple{Int32,Int32,Float64}[], nothing,
                         pair_potential, nothing, 0)

    if D == 2
        st.box2 = (T(box[1]), T(box[2]))
        st.box3 = nothing
    else
        st.box2 = nothing
        st.box3 = (T(box[1]), T(box[2]), T(box[3]))
    end
    pair_potential isa AbstractPairPotential && _validate_custom_pair_arrays(pair_potential, st)
    force_accumulation in (:float32, :fixed32, :fixed64, :auto) ||
        throw(ArgumentError("force_accumulation must be :float32, :fixed32, :fixed64 or :auto."))
    st.force_accumulation = force_accumulation
    nonbonded_backend === :ell || set_nonbonded_backend!(st, nonbonded_backend; prune_buffer=prune_buffer)
    vdw_modifier === :none || set_vdw_modifier!(st, vdw_modifier; switch_distance=vdw_switch_distance)

    return st
end

# ------------------------------------------------------------------
# Auxiliary DOF state attachment (uses `st.aux_dofs` when present on
# SimulationState, or a WeakKeyDict fallback prior to struct merge)
# ------------------------------------------------------------------
const _AUX_DOF_STORE = WeakKeyDict{Any,Vector{Any}}()

function _aux_dof_list(st::SimulationState)
    hasfield(typeof(st), :aux_dofs) && return getfield(st, :aux_dofs)::Vector{Any}
    return get!(_AUX_DOF_STORE, st) do
        Any[]
    end
end

"""Return the vector of [`AuxiliaryDOFSpec`](@ref)s currently attached to `st`."""
function auxiliary_dofs(st::SimulationState)
    hasfield(typeof(st), :aux_dofs) && return getfield(st, :aux_dofs)::Vector{Any}
    return get(_AUX_DOF_STORE, st, Any[])
end

"""
    attach_auxiliary_dof!(st::SimulationState, spec::AuxiliaryDOFSpec) -> st

Attach (or replace by `spec.name`) an extended-Lagrangian [`AuxiliaryDOFSpec`](@ref)
on `st`. If `spec.couple_to_charge == true`, `length(spec)` must match `length(st.rx)`.
"""
function attach_auxiliary_dof!(st::SimulationState, spec)
    spec isa AuxiliaryDOFSpec ||
        throw(ArgumentError("attach_auxiliary_dof! expects an AuxiliaryDOFSpec; got $(typeof(spec))."))
    if spec.couple_to_charge && length(spec) != length(st.rx)
        throw(DimensionMismatch("couple_to_charge AuxiliaryDOFSpec length ($(length(spec))) != N ($(length(st.rx)))."))
    end
    _drop_engine!(st.engine, st)
    spec_use = (st.rx isa CuArray && !(spec.s isa CuArray) && CUDA.functional()) ? to_device(spec) : spec
    lst = _aux_dof_list(st)
    idx = findfirst(x -> x.name === spec_use.name, lst)
    if idx === nothing
        push!(lst, spec_use)
    else
        lst[idx] = spec_use
    end
    invalidate_forces!(st)
    return st
end

"""
    detach_auxiliary_dof!(st::SimulationState, name::Union{Nothing,Symbol}=nothing) -> st

Detach the auxiliary DOF named `name` (or all attached auxiliary DOFs when `name === nothing`).
"""
function detach_auxiliary_dof!(st::SimulationState, name::Union{Nothing,Symbol}=nothing)
    lst = auxiliary_dofs(st)
    isempty(lst) && return st
    _drop_engine!(st.engine, st)
    if name === nothing
        empty!(lst)
    else
        filter!(x -> x.name !== name, lst)
    end
    invalidate_forces!(st)
    return st
end
