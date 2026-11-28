# -------------------------
# External potential providers & custom short-range pair potentials
# -------------------------
# Two first-class extensibility mechanisms for pure-Julia GPU physics:
#
# 1. `AbstractExternalPotential`:
#    - `:replace` mode (default): replaces internal nonbonded + bonded forces
#      (e.g. native-Julia GPU MLIPs or custom whole-system evaluators).
#    - `:additive` mode: adds external fields (optical traps, confining walls,
#      biasing potentials, electric fields) on top of ALL internal forces
#      (pairs, bonded, electrostatics, dispersion, constraints).
#    - When `is_device_capturable(pot) == true`, `enqueue_external_forces!(pot, run, energy, virial)`
#      captures directly into DeviceEngine's CUDA graphs with zero host syncs
#      and full `step_many!` batching, NPT barostats, and minimization.
#
# 2. `AbstractPairPotential`:
#    - User-defined short-range GPU pair potentials (Morse, Yukawa, Buckingham,
#      Mie, tabulated splines) wired directly into DeviceEngine's 2D & 3D
#      cooperative warp traversal with full virials, NPT barostats, bonds,
#      exclusions, spatial reordering, FIRE/SD minimization, and CUDA graphs.

const _SC_ADAPT = isdefined(CUDA, :Adapt) ? CUDA.Adapt : CUDA.CUDACore.Adapt

"""
    AbstractExternalPotential

Supertype for external potential and native-Julia GPU force providers.

Minimal host-synced provider (100% backward-compatible):
- Implement [`external_forces!`](@ref)`(pot, st, compute_energy)`.

Extended trait hooks for native-Julia GPU MLIPs and additive external fields:
- [`external_force_mode`](@ref)`(pot) -> :replace | :additive` (default `:replace`)
- [`provides_virial`](@ref)`(pot) -> Bool` (default `false`)
- [`is_device_capturable`](@ref)`(pot) -> Bool` (default `false`)
- [`enqueue_external_forces!`](@ref)`(pot, run, energy::Bool, virial::Bool)`
- [`needs_neighbor_list`](@ref)`(pot) -> Bool` (default `false`)
- [`external_energy`](@ref)`(pot, st) -> Float64`
- [`external_fingerprint`](@ref)`(pot)`

Activate with [`attach_external_potential!`](@ref) and remove with
[`detach_external_potential!`](@ref).
"""
abstract type AbstractExternalPotential end

"""
    external_force_mode(pot::AbstractExternalPotential) -> Symbol

Force composition mode of `pot`:
- `:replace` (default): replaces internal nonbonded and bonded force terms.
- `:additive`: accumulates forces, energies, and virials on top of internal
  nonbonded, bonded, electrostatics, dispersion, and constraint forces.
"""
external_force_mode(::AbstractExternalPotential)::Symbol = :replace

"""
    provides_virial(pot::AbstractExternalPotential) -> Bool

Return `true` if `pot` writes (in `:replace` mode) or accumulates (in `:additive`
mode) configurational virials into `run.virial` / `st.virial_nonbonded` (per-particle
`N × ncomp`) or `run.virial_global` / `st.virial_global` (`ncomp` global tensor)
when `virial=true`. Enables `DeviceCRescale` NPT, `mechanical_pressure`, and
`virial_tensor`. Default: `false`.
"""
provides_virial(::AbstractExternalPotential)::Bool = false

"""
    is_device_capturable(pot::AbstractExternalPotential) -> Bool

Return `true` if `pot` implements [`enqueue_external_forces!`](@ref)`(pot, run, energy, virial)`
using only CUDA-graph-capturable device launches (zero host syncs or allocations).
When `true`, `DeviceEngine` captures `pot` directly inside its step CUDA graphs
with full `step_many!` batching, thermostats, constraints, and barostats.
Default: `false`.
"""
is_device_capturable(::AbstractExternalPotential)::Bool = false

"""
    needs_neighbor_list(pot::AbstractExternalPotential) -> Bool

Return `true` if `pot` reads `DeviceEngine`'s GPU neighbor list (`run.neighbors`,
ELL `neighbors_flat`/`counts` and dynamic NPT box `run.neighbors.geom`). Keeps
the neighbor list maintained across drifts, barostat box moves, and minimization.
Default: `false`.
"""
needs_neighbor_list(::AbstractExternalPotential)::Bool = false

"""
    external_fingerprint(pot::AbstractExternalPotential)

Value hashed into `DeviceEngine`'s `StateEngine` fingerprint to detect parameter
or provider changes. Default: `(typeof(pot), objectid(pot))`.
"""
external_fingerprint(pot::AbstractExternalPotential) = (typeof(pot), objectid(pot))

"""
    external_forces!(pot, st::SimulationState, compute_energy::Bool)
    external_forces!(pot, st::SimulationState, compute_energy::Bool, compute_virial::Bool)

Host-dispatched external force evaluation hook.
- In `:replace` mode, overwrite `st.fx`, `st.fy` (and `st.fz` in 3D), and when
  `compute_energy` is true overwrite `st.Epot`.
- In `:additive` mode, accumulate (`+=`) onto `st.fx`, `st.fy` (`st.fz`), and
  when `compute_energy` is true accumulate onto `st.Epot`.
- When `compute_virial` is true (`provides_virial(pot) == true`), write (`:replace`)
  or accumulate (`:additive`) virials into `st.virial_nonbonded` or `st.virial_global`.

The 4-argument default method delegates to the 3-argument method and zeroes
`st.virial_nonbonded` only when `external_force_mode(pot) === :replace && !provides_virial(pot)`.
"""
function external_forces! end

function external_forces!(pot::AbstractExternalPotential, st,
                          compute_energy::Bool, compute_virial::Bool)
    external_forces!(pot, st, compute_energy)
    if compute_energy && external_force_mode(pot) === :replace && !provides_virial(pot)
        fill!(st.virial_nonbonded, zero(eltype(st.virial_nonbonded)))
    end
    return nothing
end

"""
    enqueue_external_forces!(pot::AbstractExternalPotential, run, energy::Bool, virial::Bool)

CUDA-graph-capturable device force hook called by `DeviceEngine` when
[`is_device_capturable`](@ref)`(pot) == true`.

`run` exposes device buffers `run.r`, `run.f`, `run.energy`, `run.virial`
(`st.virial_nonbonded`), `run.virial_global` (`st.virial_global`), and
`run.neighbors` (`run.neighbors.geom`, `run.neighbors.list`, `run.neighbors.state`).
Must launch only GPU kernels with zero host synchronizations.
"""
function enqueue_external_forces!(pot::AbstractExternalPotential, run, energy::Bool, virial::Bool)
    throw(MethodError(enqueue_external_forces!, (pot, run, energy, virial)))
end

"""
    external_energy(pot::AbstractExternalPotential, st) -> Float64

Optional fast energy-only evaluation hook, enabling `MonteCarloBarostatSpec` and
`MonteCarloVolumeMove` NPT without requiring force evaluation on rejected trials.
The default delegates to `external_forces!(pot, st, true, false)` or
`total_potential_energy(st)`.
"""
function external_energy(pot::AbstractExternalPotential, st)
    if st.external_potential === pot &&
       (is_device_capturable(pot) || external_force_mode(pot) === :additive || needs_neighbor_list(pot))
        return total_potential_energy(st)
    end
    external_forces!(pot, st, true, false)
    return CUDA.mapreduce(Float64, +, st.Epot)
end

const _DEFAULT_EXT_ENERGY_METHOD = which(external_energy, Tuple{AbstractExternalPotential, Any})
_has_custom_external_energy(pot::AbstractExternalPotential, st) =
    which(external_energy, Tuple{typeof(pot), typeof(st)}) !== _DEFAULT_EXT_ENERGY_METHOD

function _validate_external_mode(pot::AbstractExternalPotential)
    mode = external_force_mode(pot)
    (mode === :replace || mode === :additive) ||
        throw(ArgumentError("external_force_mode($(typeof(pot))) must return :replace or :additive; got :$(mode)"))
    return mode
end

# Direct (engine-free) host evaluation is only used for legacy `:replace` host providers
# that do not request DeviceEngine's neighbor list.
_direct_provider_eval(pot::AbstractExternalPotential) =
    external_force_mode(pot) === :replace && !is_device_capturable(pot) && !needs_neighbor_list(pot)

# Fold global virial tensor written by an external potential into virial_nonbonded[1, :]
# when no mesh solver owns `st.virial_global`, keeping DeviceCRescale, DeviceEngine observables,
# `virial_tensor`, and `mechanical_pressure` automatically consistent without double-counting.
function _ext_fold_vglobal_kernel!(virial, vg)
    c = threadIdx().x
    if c <= length(vg) && size(virial, 1) >= 1
        @inbounds begin
            virial[1, c] += vg[c]
            vg[c] = zero(eltype(vg))
        end
    end
    return nothing
end

function _fold_vglobal_into_nonbonded!(st::SimulationState)
    nc = length(st.virial_global)
    (nc > 0 && size(st.virial_nonbonded, 1) >= 1) || return nothing
    CUDA.@cuda threads=nc blocks=1 _ext_fold_vglobal_kernel!(st.virial_nonbonded, st.virial_global)
    return nothing
end

"""
    attach_external_potential!(st, pot::AbstractExternalPotential) -> st

Attach `pot` to `st`.
- When `external_force_mode(pot) === :replace`, internal nonbonded/bonded/mesh
  terms are disallowed and `spatial_reorder=false` is required; `RigidWater` and
  `ConstraintClusters` are permitted when `is_device_capturable(pot) == true`.
- When `external_force_mode(pot) === :additive`, `pot` composes freely with
  nonbonded pairs (including `:cluster`), bonds, typed bonded families,
  electrostatics, dispersion, rigid water, and constraint clusters.

Use [`detach_external_potential!`](@ref) to remove the provider.
"""
function attach_external_potential!(st::SimulationState{T}, pot::AbstractExternalPotential) where {T}
    mode = _validate_external_mode(pot)
    capturable = is_device_capturable(pot)
    if mode === :replace
        st.bonds === nothing ||
            error("external potentials with external_force_mode=:replace replace all force terms; states with bonds are unsupported")
        st.bonded === nothing ||
            error("external potentials with external_force_mode=:replace replace all force terms; detach the typed bonded terms first (detach_bonded_terms!)")
        st.tag === nothing ||
            error("external potentials with external_force_mode=:replace require spatial_reorder=false (storage order must stay fixed)")
        st.electrostatics === nothing ||
            error("external potentials with external_force_mode=:replace cannot be combined with long-range electrostatics; call detach_electrostatics! first")
        st.dispersion === nothing ||
            error("external potentials with external_force_mode=:replace cannot be combined with long-range dispersion; call detach_dispersion! first")
        if !capturable
            st.rigid_water === nothing ||
                error("external potentials cannot be combined with rigid water constraints unless is_device_capturable(pot)==true or external_force_mode(pot)==:additive; call detach_rigid_water! first")
            st.constraint_clusters === nothing ||
                error("external potentials cannot be combined with constraint clusters unless is_device_capturable(pot)==true or external_force_mode(pot)==:additive; call detach_constraint_clusters! first")
        end
        (st.cluster === nothing && st.nonbonded_backend !== :cluster) ||
            error("external potentials with external_force_mode=:replace require the :ell nonbonded backend (nonbonded_backend=:cluster is unsupported)")
        fill!(st.virial_bonded, zero(T))
    else
        if !capturable && st.tag !== nothing
            error("host-synced additive external potentials require spatial_reorder=false (storage order must stay fixed)")
        end
    end
    invalidate_forces!(st)
    st.external_potential = pot
    return st
end

"""
    detach_external_potential!(st) -> st

Remove the external provider and restore the internal force path.
"""
function detach_external_potential!(st::SimulationState)
    invalidate_forces!(st)
    st.external_potential = nothing
    return st
end

# -------------------------
# Custom short-range pair potentials (2D & 3D `:ell`)
# -------------------------

"""
    AbstractPairPotential

Supertype for user-defined short-range GPU pair potentials executed inside
`DeviceEngine`'s 2D & 3D cooperative warp traversal (`:ell` backend).

Required traits:
- [`pair_cutoff`](@ref)`(pot) -> Real`: maximum interaction radius `r_c > 0`.
- `@inline `[`pair_eval`](@ref)`(pot, data, ctx, j, r2::T) -> (inside::Bool, f_over_r::T, u::T)`:
  device-inlined pair evaluation returning `(inside, (-dU/dr)/r, U(r))`.

Optional traits:
- [`pair_data`](@ref)`(pot, st) -> Tuple`: extra device arrays/scalars passed to kernels.
- [`sorted_particle_arrays`](@ref)`(pot, st) -> Tuple`: per-particle `CuArray`s owned by
  `pot` that `DeviceEngine` must permute during spatial reordering.
- `@inline `[`pair_context`](@ref)`(pot, data, i)`: per-atom value hoisted out of the neighbor loop.
- `@inline `[`pair_self_energy`](@ref)`(pot, data, i, ::Type{T}) -> T`: per-atom self energy.
- [`pair_fingerprint`](@ref)`(pot)`: host value hashed into `StateEngine` fingerprint.

Attach via `build_simulation(...; pair_potential=pot)` or [`attach_pair_potential!`](@ref).
"""
abstract type AbstractPairPotential end

"""Maximum cutoff radius `r_c > 0` of a custom [`AbstractPairPotential`](@ref)."""
function pair_cutoff end

"""Tuple of extra device arrays/scalars forwarded to [`pair_context`](@ref) and [`pair_eval`](@ref)."""
pair_data(::AbstractPairPotential, st) = ()

"""Tuple of per-particle `CuArray`s owned by `pot` to permute under spatial reordering."""
sorted_particle_arrays(::AbstractPairPotential, st) = ()

"""Per-atom context hoisted outside the neighbor loop on GPU (default: `nothing`)."""
@inline pair_context(::AbstractPairPotential, data, i) = nothing

"""Device-inlined pair evaluation returning `(inside::Bool, (-dU/dr)/r, U(r))`."""
function pair_eval end

"""Optional per-particle self-energy added once per atom on energy evaluations (default: `zero(T)`)."""
@inline pair_self_energy(::AbstractPairPotential, data, i, ::Type{T}) where {T} = zero(T)

"""Host fingerprint value hashed into `StateEngine` to detect custom pair potential changes."""
pair_fingerprint(pot::AbstractPairPotential) =
    isbitstype(typeof(pot)) ? (typeof(pot), pot) : (typeof(pot), objectid(pot))

function _validate_custom_pair_arrays(pot::AbstractPairPotential, st::SimulationState)
    N = length(st.rx)
    arrs = sorted_particle_arrays(pot, st)
    arrs isa Tuple || arrs isa AbstractVector ||
        throw(ArgumentError("sorted_particle_arrays($(typeof(pot)), st) must return a Tuple or Vector of CuArrays"))
    for a in arrs
        a === nothing && continue
        a isa CuArray || throw(ArgumentError("sorted_particle_arrays entries must be CuArrays; got $(typeof(a))"))
        ndims(a) in (1, 2) || throw(ArgumentError("sorted_particle_arrays entries must be 1D or 2D; got $(ndims(a))D"))
        size(a, 1) == N || throw(DimensionMismatch("sorted_particle_arrays entry has $(size(a, 1)) rows, expected N=$(N)"))
    end
    return nothing
end

"""
    attach_pair_potential!(st, pot::AbstractPairPotential) -> st

Replace the short-range nonbonded pair interaction of `st` with `pot` on the `:ell`
backend. Per-particle arrays returned by [`sorted_particle_arrays`](@ref) are registered
with `DeviceEngine`'s `OrderingWorkspace` so spatial reordering stays consistent.
Use [`detach_pair_potential!`](@ref) to restore the previous nonbonded pair setting.
"""
function attach_pair_potential!(st::SimulationState{T}, pot::AbstractPairPotential) where {T}
    st.nonbonded_backend === :ell ||
        throw(ArgumentError("Custom pair potentials run on the :ell nonbonded backend; call set_nonbonded_backend!(st, :ell) first."))
    st.dispersion === nothing ||
        throw(ArgumentError("Custom pair potentials cannot be combined with lattice dispersion; call detach_dispersion! first."))
    rc = Float64(pair_cutoff(pot))
    (isfinite(rc) && rc > 0.0) ||
        throw(ArgumentError("pair_cutoff($(typeof(pot))) must be finite and positive; got $(rc)."))
    _validate_custom_pair_arrays(pot, st)
    sarr = sorted_particle_arrays(pot, st)
    if st.tag !== nothing && st.last_reorder_step >= 0 && !isempty(sarr)
        throw(ArgumentError("attach_pair_potential! with per-particle arrays must be called before spatial reordering (or pass spatial_reorder=false)."))
    end
    if st.nb_kind != NB_KIND_CUSTOM && st._pair_potential_prev === nothing
        st._pair_potential_prev = (st.nb_kind, st.pair_lj)
    end
    st.pair_potential = pot
    st.nb_kind = NB_KIND_CUSTOM
    st.pair_lj = Definitions.LJParams{T}(st.pair_lj.ϵ, st.pair_lj.σ, T(rc))
    if st.vdw_modifier !== :none
        st.vdw_modifier = :none
        st.vdw_switch_distance = 0.0
    end
    invalidate_forces!(st)
    return st
end

"""
    detach_pair_potential!(st) -> st

Detach the custom [`AbstractPairPotential`](@ref) and restore the prior nonbonded setting.
"""
function detach_pair_potential!(st::SimulationState)
    st.pair_potential === nothing && return st
    st.pair_potential = nothing
    if st._pair_potential_prev !== nothing
        st.nb_kind, st.pair_lj = st._pair_potential_prev
        st._pair_potential_prev = nothing
    elseif st.nb_kind == NB_KIND_CUSTOM
        st.nb_kind = NB_KIND_NONE
    end
    invalidate_forces!(st)
    return st
end

# -------------------------
# Reference custom pair potentials: Morse & Screened Yukawa
# -------------------------

@inline _ext_rsqrt_approx_f32(x::Float32) = ccall("llvm.nvvm.rsqrt.approx.ftz.f", llvmcall, Cfloat, (Cfloat,), x)
@inline function _gpu_rsqrt(x::Float32)
    y = _ext_rsqrt_approx_f32(x)
    return y * fma(-0.5f0 * (x * y), y, 1.5f0)
end
@inline function _gpu_rsqrt(x::Float64)
    y = CUDA.rsqrt(x)
    y = y * fma(-0.5 * (x * y), y, 1.5)
    y = y * fma(-0.5 * (x * y), y, 1.5)
    return y
end

"""
    MorsePotential(; D0, alpha, r0, rcut, shift=true, T=Float64)

Short-range Morse pair potential:
`U(r) = D0 * (exp(-2α(r - r0)) - 2 exp(-α(r - r0))) - U_shift`,
with optional potential shift to zero at `r = rcut`.
"""
struct MorsePotential{T<:AbstractFloat} <: AbstractPairPotential
    D0::T
    alpha::T
    r0::T
    rcut::T
    rc2::T
    eshift::T
    shift::Bool
end

function MorsePotential(; D0::Real, alpha::Real, r0::Real, rcut::Real,
                        shift::Bool=true, T::Type{<:AbstractFloat}=Float64)
    D0f = Float64(D0); af = Float64(alpha); r0f = Float64(r0); rcf = Float64(rcut)
    (isfinite(D0f) && D0f >= 0.0) || throw(ArgumentError("Morse D0 must be finite and >= 0"))
    (isfinite(af) && af > 0.0) || throw(ArgumentError("Morse alpha must be finite and > 0"))
    (isfinite(r0f) && r0f > 0.0) || throw(ArgumentError("Morse r0 must be finite and > 0"))
    (isfinite(rcf) && rcf > 0.0) || throw(ArgumentError("Morse rcut must be finite and > 0"))
    xc = exp(-af * (rcf - r0f))
    esh = shift ? D0f * xc * (xc - 2.0) : 0.0
    return MorsePotential{T}(T(D0f), T(af), T(r0f), T(rcf), T(rcf * rcf), T(esh), shift)
end

pair_cutoff(m::MorsePotential) = m.rcut

@inline function pair_eval(m::MorsePotential, data, ctx, j, r2::T) where {T}
    rc2 = T(m.rc2)
    inside = (r2 > zero(T)) & (r2 < rc2)
    inside || return false, zero(T), zero(T)
    invr = _gpu_rsqrt(r2)
    r = r2 * invr
    a = T(m.alpha)
    D0 = T(m.D0)
    x = exp(-a * (r - T(m.r0)))
    u = D0 * x * (x - T(2)) - T(m.eshift)
    fr = (T(2) * a * D0 * x * (x - one(T))) * invr
    return true, fr, u
end

"""
    YukawaPotential(; A=1.0, kappa, rcut, charges=nothing, shift=true, T=...)

Screened Coulomb (Yukawa / DLVO) short-range pair potential:
`U(r) = A * q_i * q_j * (exp(-κr)/r - u_shift)` (`q_i = 1` when `charges === nothing`).
When `charges` is supplied, the per-particle effective charge vector is stored on GPU
and automatically registered via [`sorted_particle_arrays`](@ref) so `spatial_reorder=true`
permutes it in lockstep with particle coordinates.
"""
struct YukawaPotential{T<:AbstractFloat,HAS_Q,Q} <: AbstractPairPotential
    A::T
    kappa::T
    rcut::T
    rc2::T
    ushift::T
    shift::Bool
    charges::Q
end

function YukawaPotential(; A::Real=1.0, kappa::Real, rcut::Real, charges=nothing, shift::Bool=true,
                         T::Type{<:AbstractFloat}=(charges isa AbstractVector && eltype(charges) <: AbstractFloat) ? eltype(charges) : Float64)
    Af = Float64(A); kf = Float64(kappa); rcf = Float64(rcut)
    isfinite(Af) || throw(ArgumentError("Yukawa A must be finite"))
    (isfinite(kf) && kf >= 0.0) || throw(ArgumentError("Yukawa kappa must be finite and >= 0"))
    (isfinite(rcf) && rcf > 0.0) || throw(ArgumentError("Yukawa rcut must be finite and > 0"))
    ush = shift ? exp(-kf * rcf) / rcf : 0.0
    if charges === nothing
        return YukawaPotential{T,false,Nothing}(T(Af), T(kf), T(rcf), T(rcf * rcf), T(ush), shift, nothing)
    end
    qcu = charges isa CuArray ?
        (eltype(charges) === T ? charges : CuArray(T.(Array(charges)))) :
        CuArray(T.(collect(charges)))
    return YukawaPotential{T,true,typeof(qcu)}(T(Af), T(kf), T(rcf), T(rcf * rcf), T(ush), shift, qcu)
end

_SC_ADAPT.adapt_structure(to, p::YukawaPotential{T,HAS_Q}) where {T,HAS_Q} =
    YukawaPotential{T,HAS_Q,Nothing}(p.A, p.kappa, p.rcut, p.rc2, p.ushift, p.shift, nothing)

pair_cutoff(p::YukawaPotential) = p.rcut
pair_data(p::YukawaPotential{T,true}, ::SimulationState) where {T} = (p.charges,)
pair_data(::YukawaPotential{T,false}, ::SimulationState) where {T} = ()
sorted_particle_arrays(p::YukawaPotential{T,true}, ::SimulationState) where {T} = (p.charges,)
sorted_particle_arrays(::YukawaPotential{T,false}, ::SimulationState) where {T} = ()
pair_fingerprint(p::YukawaPotential{T,HAS_Q}) where {T,HAS_Q} =
    (YukawaPotential, T, HAS_Q, p.A, p.kappa, p.rcut, p.ushift, p.shift,
     p.charges === nothing ? nothing : pointer(p.charges))

@inline pair_context(::YukawaPotential{Tp,true}, data, i) where {Tp} = (@inbounds data[1][i])
@inline pair_context(::YukawaPotential{Tp,false}, data, i) where {Tp} = nothing

@inline function pair_eval(p::YukawaPotential{Tp,HAS_Q}, data, ctx, j, r2::T) where {Tp,HAS_Q,T}
    rc2 = T(p.rc2)
    inside = (r2 > zero(T)) & (r2 < rc2)
    inside || return false, zero(T), zero(T)
    invr = _gpu_rsqrt(r2)
    r = r2 * invr
    kap = T(p.kappa)
    e = exp(-kap * r)
    coeff = HAS_Q ? T(p.A) * T(ctx) * T(@inbounds data[1][j]) : T(p.A)
    u = coeff * (e * invr - T(p.ushift))
    fr = coeff * e * muladd(kap, r, one(T)) * (invr * invr * invr)
    return true, fr, u
end
