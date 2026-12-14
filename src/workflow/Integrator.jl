using ..Backends
using ..Definitions
using ..Filters
using ..SimulationCore

abstract type AbstractWorkflowScheme end

"""`VelocityVerlet()` selects the workflow velocity-Verlet stepping scheme (Grønbech-Jensen/Farago when paired with `Langevin`)."""
struct VelocityVerlet <: AbstractWorkflowScheme end
"""`BAOAB(; track_thermo=true)` selects the workflow BAOAB Langevin splitting. Set `track_thermo=false` (or use `BAOABFast()`) to skip per-step `dU`/`dq` tracking."""
@kwdef struct BAOAB <: AbstractWorkflowScheme
    track_thermo::Bool = true
end
"""`BAOABFast()` selects the workflow BAOAB Langevin splitting with `track_thermo=false`."""
BAOABFast() = BAOAB(; track_thermo=false)
"""`BAOA()` selects the workflow BAOA Langevin splitting."""
struct BAOA <: AbstractWorkflowScheme end
"""`GSM()` selects the workflow Generalized Simulation Method (BAOAB-equivalent Langevin splitting) scheme."""
struct GSM <: AbstractWorkflowScheme end
"""`EulerHeun()` selects the workflow Brownian midpoint scheme."""
struct EulerHeun <: AbstractWorkflowScheme end
"""`EulerMaruyama()` selects the workflow Euler-Maruyama scheme."""
struct EulerMaruyama <: AbstractWorkflowScheme end

"""
    OUSpectrum(taus, scales)

Multi-mode Ornstein-Uhlenbeck spectrum used by
[`ActiveOrnsteinUhlenbeck`](@ref).
"""
struct OUSpectrum
    taus::Vector{Float64}
    scales::Vector{Float64}
    function OUSpectrum(taus::AbstractVector{<:Real}, scales::AbstractVector{<:Real})
        tau_host = Float64.(collect(taus))
        scale_host = Float64.(collect(scales))
        length(tau_host) == length(scale_host) ||
            throw(ArgumentError("OUSpectrum taus and scales must have the same length."))
        isempty(tau_host) && throw(ArgumentError("OUSpectrum must contain at least one mode."))
        new(tau_host, scale_host)
    end
end

"""
    Method

Abstract workflow method applied to a [`Group`](@ref).
"""
abstract type Method end

"""
    ConstantVolume(group; thermostat=nothing)

Molecular-dynamics method for a particle group, optionally coupled to a
workflow thermostat. When `thermostat === nothing`, the group evolves in the
microcanonical NVE limit.
"""
@kwdef struct ConstantVolume <: Method
    group
    thermostat = nothing
end
ConstantVolume(group; thermostat=nothing) = ConstantVolume(group=group, thermostat=thermostat)

"""
    Langevin(group; gamma=nothing, friction_rate=nothing, tau=nothing, kT)

Langevin method applied to a workflow group. Supply exactly one of `gamma`
(uniform Stokes drag ``\\gamma``), `friction_rate` (uniform collision rate
``\\xi = \\gamma_i / m_i``, recommended for heteronuclear/constrained molecules),
or `tau` (relaxation time ``\\tau = 1 / \\xi``).
"""
struct Langevin <: Method
    group
    gamma
    friction_rate
    kT
end
function Langevin(group; gamma=nothing, friction_rate=nothing, tau=nothing, kT)
    ((gamma !== nothing) + (friction_rate !== nothing) + (tau !== nothing)) == 1 ||
        throw(ArgumentError("Langevin requires exactly one of `gamma`, `friction_rate`, or `tau`."))
    if tau !== nothing
        t = float(tau)
        (isfinite(t) && t > 0) || throw(ArgumentError("Langevin `tau` must be finite and positive; got $(tau)."))
        friction_rate = inv(t)
    elseif friction_rate !== nothing
        fr = float(friction_rate)
        (isfinite(fr) && fr >= 0) || throw(ArgumentError("Langevin `friction_rate` must be finite and nonnegative; got $(friction_rate)."))
    end
    return Langevin(group, gamma, friction_rate, kT)
end
Langevin(; group, gamma=nothing, friction_rate=nothing, tau=nothing, kT) =
    Langevin(group; gamma=gamma, friction_rate=friction_rate, tau=tau, kT=kT)

"""
    Brownian(group; gamma, kT)

Brownian dynamics method applied to a workflow group.
"""
@kwdef struct Brownian <: Method
    group
    gamma
    kT
end
Brownian(group; gamma, kT) = Brownian(group=group, gamma=gamma, kT=kT)

"""
    ActiveOrnsteinUhlenbeck(group; gamma, tau=nothing, noise_scale=nothing, spectrum=nothing)

Active Ornstein-Uhlenbeck method applied to a workflow group. This method only
configures the correlated OU process. Thermal white noise is controlled
separately through [`Brownian`](@ref) or [`Langevin`](@ref), so a thermal AOUP
model is built by assigning both methods to the same group.

The active OU amplitude is set by `noise_scale` or by the `scales` stored in
`spectrum`. Those values are stationary standard deviations of the OU impulse,
not bath temperatures.
"""
@kwdef struct ActiveOrnsteinUhlenbeck <: Method
    group
    gamma
    tau = nothing
    noise_scale = nothing
    spectrum = nothing
end
function ActiveOrnsteinUhlenbeck(group; gamma, tau=nothing, noise_scale=nothing, spectrum=nothing)
    return ActiveOrnsteinUhlenbeck(group=group,
                                   gamma=gamma,
                                   tau=tau,
                                   noise_scale=noise_scale,
                                   spectrum=spectrum)
end

"""
    Constraint

Abstract workflow constraint or restraint descriptor (holonomic constraints such
as [`RigidWaterConstraint`](@ref), [`ConstraintClusterSpec`](@ref),
[`HBondConstraints`](@ref), or particle-freeze restraints via
[`FreezeGroup`](@ref)), passed as `Integrator(...; constraints=[...])`.
"""
abstract type Constraint end

function _normalize_water_triples(triples)
    out = NTuple{3,Int32}[]
    for t in triples
        length(t) == 3 || throw(ArgumentError("Each RigidWaterConstraint triple must have length 3."))
        o, h1, h2 = Int32(t[1]), Int32(t[2]), Int32(t[3])
        (o > 0 && h1 > 0 && h2 > 0 && o != h1 && o != h2 && h1 != h2) ||
            throw(ArgumentError("RigidWaterConstraint triple ($(o), $(h1), $(h2)) must have three distinct positive atom indices."))
        push!(out, (o, h1, h2))
    end
    isempty(out) && throw(ArgumentError("RigidWaterConstraint requires at least one (O, H1, H2) triple."))
    return out
end

function _normalize_constraint_pairs(pairs)
    out = Tuple{Int32,Int32,Float64}[]
    for p in pairs
        length(p) == 3 || throw(ArgumentError("Each constraint entry must be a 3-tuple (i, j, d)."))
        i, j, d = Int32(p[1]), Int32(p[2]), Float64(p[3])
        (i > 0 && j > 0 && i != j) ||
            throw(ArgumentError("Constraint atom indices ($(i), $(j)) must be distinct positive integers."))
        (isfinite(d) && d > 0.0) ||
            throw(ArgumentError("Constraint distance must be finite and positive; got $(d)."))
        push!(out, (i, j, d))
    end
    isempty(out) && throw(ArgumentError("ConstraintClusterSpec requires at least one (i, j, d) constraint pair."))
    return out
end

"""
    RigidWaterConstraint(triples; oh, hh, tolerance=nothing, maxiter=50, settle_mode=:df64)

Workflow holonomic constraint descriptor attaching disjoint `(O, H1, H2)` rigid
water molecules via [`attach_rigid_water!`](@ref).
"""
struct RigidWaterConstraint <: Constraint
    triples::Vector{NTuple{3,Int32}}
    oh::Float64
    hh::Float64
    tolerance::Union{Nothing,Float64}
    maxiter::Int
    settle_mode::Symbol
end

function RigidWaterConstraint(triples; oh::Real, hh::Real,
                              tolerance::Union{Nothing,Real}=nothing,
                              maxiter::Integer=50,
                              settle_mode::Symbol=:df64)
    oh64 = Float64(oh); hh64 = Float64(hh)
    (isfinite(oh64) && oh64 > 0.0) || throw(ArgumentError("RigidWaterConstraint oh must be finite and positive."))
    (isfinite(hh64) && hh64 > 0.0) || throw(ArgumentError("RigidWaterConstraint hh must be finite and positive."))
    maxiter >= 1 || throw(ArgumentError("RigidWaterConstraint maxiter must be >= 1."))
    settle_mode in (:df64, :f32, :f64) ||
        throw(ArgumentError("RigidWaterConstraint settle_mode must be :df64, :f32, or :f64; got :$(settle_mode)."))
    tol = tolerance === nothing ? nothing : Float64(tolerance)
    (tol === nothing || (isfinite(tol) && tol > 0.0)) ||
        throw(ArgumentError("RigidWaterConstraint tolerance must be positive."))
    return RigidWaterConstraint(_normalize_water_triples(triples), oh64, hh64, tol, Int(maxiter), settle_mode)
end
RigidWaterConstraint(; triples, oh::Real, hh::Real, tolerance::Union{Nothing,Real}=nothing,
                     maxiter::Integer=50, settle_mode::Symbol=:df64) =
    RigidWaterConstraint(triples; oh, hh, tolerance, maxiter, settle_mode)

"""
    ConstraintClusterSpec(pairs; tolerance=nothing, maxiter=100, project_initial=false, constraint_f64=false)

Workflow holonomic constraint descriptor attaching general distance constraints
`pairs` (iterable of `(i, j, d)` tuples) via [`attach_constraint_clusters!`](@ref).
"""
struct ConstraintClusterSpec <: Constraint
    pairs::Vector{Tuple{Int32,Int32,Float64}}
    tolerance::Union{Nothing,Float64}
    maxiter::Int
    project_initial::Bool
    constraint_f64::Bool
end

function ConstraintClusterSpec(pairs; tolerance::Union{Nothing,Real}=nothing,
                               maxiter::Integer=100,
                               project_initial::Bool=false,
                               constraint_f64::Bool=false)
    maxiter >= 1 || throw(ArgumentError("ConstraintClusterSpec maxiter must be >= 1."))
    tol = tolerance === nothing ? nothing : Float64(tolerance)
    (tol === nothing || (isfinite(tol) && tol > 0.0)) ||
        throw(ArgumentError("ConstraintClusterSpec tolerance must be positive."))
    return ConstraintClusterSpec(_normalize_constraint_pairs(pairs), tol, Int(maxiter),
                                 Bool(project_initial), Bool(constraint_f64))
end
ConstraintClusterSpec(; pairs, tolerance::Union{Nothing,Real}=nothing, maxiter::Integer=100,
                      project_initial::Bool=false, constraint_f64::Bool=false) =
    ConstraintClusterSpec(pairs; tolerance, maxiter, project_initial, constraint_f64)

"""
    HBondConstraints(; pairs=nothing, hydrogen_types=nothing, mass_cutoff=1.5,
                       bond_lengths=nothing, tolerance=nothing, maxiter=100,
                       project_initial=false, constraint_f64=false)
    HBondConstraints(pairs; kwargs...)

Workflow descriptor constraining hydrogen-involving bonds via
[`attach_constraint_clusters!`](@ref). Supply explicit `(i, j, d)` `pairs`, or
omit `pairs` to automatically select non-water hydrogen bonds from
`system.topology.bonds` using `hydrogen_types` or atomic mass `<= mass_cutoff`
(resolving target lengths from `bond_lengths`, matching `HarmonicBondForce.r0`,
or initial minimum-image distances).
"""
struct HBondConstraints <: Constraint
    pairs::Union{Nothing,Vector{Tuple{Int32,Int32,Float64}}}
    hydrogen_types::Union{Nothing,Vector{Symbol}}
    mass_cutoff::Float64
    bond_lengths::Any
    tolerance::Union{Nothing,Float64}
    maxiter::Int
    project_initial::Bool
    constraint_f64::Bool
end

function HBondConstraints(; pairs=nothing,
                          hydrogen_types=nothing,
                          mass_cutoff::Real=1.5,
                          bond_lengths=nothing,
                          tolerance::Union{Nothing,Real}=nothing,
                          maxiter::Integer=100,
                          project_initial::Bool=false,
                          constraint_f64::Bool=false)
    mc = Float64(mass_cutoff)
    (isfinite(mc) && mc > 0.0) || throw(ArgumentError("HBondConstraints mass_cutoff must be positive."))
    maxiter >= 1 || throw(ArgumentError("HBondConstraints maxiter must be >= 1."))
    tol = tolerance === nothing ? nothing : Float64(tolerance)
    (tol === nothing || (isfinite(tol) && tol > 0.0)) ||
        throw(ArgumentError("HBondConstraints tolerance must be positive."))
    pnorm = pairs === nothing ? nothing : _normalize_constraint_pairs(pairs)
    htypes = hydrogen_types === nothing ? nothing : Symbol.(collect(hydrogen_types))
    return HBondConstraints(pnorm, htypes, mc, bond_lengths, tol, Int(maxiter),
                            Bool(project_initial), Bool(constraint_f64))
end
HBondConstraints(pairs; kwargs...) = HBondConstraints(; pairs=pairs, kwargs...)

"""
    FreezeGroup(group; mode=:hold, k=0.0, steps=nothing, include_energy=true)

Workflow particle-freeze / position-restraint descriptor calling
`Filters.freeze_particles!` during `prepare!(sim)`.

- `mode = :hold`: clamps positions to anchors and zeroes velocities on held particles.
- `mode = :spring`: adds a harmonic tether `½ k |r - r₀|²` (`k > 0`).
- `steps`: optional duration in steps (`nothing` keeps active until removed).
- `include_energy`: include tether energy in `Epot` for `mode=:spring`.
"""
struct FreezeGroup <: Constraint
    group::Any
    mode::Symbol
    k::Float64
    steps::Union{Nothing,Int}
    include_energy::Bool
end

function FreezeGroup(group; mode::Symbol=:hold, k::Real=0.0,
                     steps::Union{Nothing,Integer}=nothing,
                     include_energy::Bool=true)
    mode in (:hold, :spring) ||
        throw(ArgumentError("FreezeGroup mode must be :hold or :spring; got :$(mode)."))
    k64 = Float64(k)
    if mode === :spring
        (isfinite(k64) && k64 > 0.0) || throw(ArgumentError("FreezeGroup with mode=:spring requires finite k > 0."))
    end
    st_lim = if steps === nothing
        nothing
    else
        s = Int(steps)
        s >= 0 || throw(ArgumentError("FreezeGroup steps must be >= 0."))
        s
    end
    return FreezeGroup(group, mode, k64, st_lim, Bool(include_energy))
end
FreezeGroup(; group, mode::Symbol=:hold, k::Real=0.0,
            steps::Union{Nothing,Integer}=nothing, include_energy::Bool=true) =
    FreezeGroup(group; mode, k, steps, include_energy)

function _constraint_list(constraints, freeze, extra::Vector{Constraint})
    out = Constraint[]
    if constraints !== nothing
        items = constraints isa Constraint ? Any[constraints] : Any[collect(constraints)...]
        for c in items
            c isa Constraint || throw(ArgumentError("constraints entries must be Constraint objects; got $(typeof(c))."))
            push!(out, c)
        end
    end
    if freeze !== nothing
        items = freeze isa FreezeGroup ? Any[freeze] : Any[collect(freeze)...]
        for fg in items
            fg isa FreezeGroup || throw(ArgumentError("freeze must be a FreezeGroup or collection of FreezeGroup; got $(typeof(fg))."))
            push!(out, fg)
        end
    end
    append!(out, extra)
    return out
end

"""
    Integrator(; dt, scheme=nothing, forces=Force[], methods=Method[],
                 metadata=Dict(), barostat=nothing, constraints=Constraint[], freeze=nothing)

High-level workflow integrator object. It owns the timestep, force objects,
methods, holonomic constraints / freeze controls, and optional barostat that
define the simulation dynamics.
"""
struct Integrator
    dt
    scheme
    forces::Vector{Force}
    methods::Vector{Method}
    metadata::Dict{Symbol,Any}
    barostat
    constraints::Vector{Constraint}
end

function Integrator(dt, scheme, forces, methods, metadata, barostat)
    return Integrator(dt, scheme, _force_list(forces), _method_list(methods),
                      _metadata_dict(metadata), barostat, Constraint[])
end

function Integrator(; dt,
                    scheme=nothing,
                    forces=Force[],
                    methods=Method[],
                    metadata=Dict{Symbol,Any}(),
                    barostat=nothing,
                    constraints=Constraint[],
                    freeze=nothing)
    raw_methods = methods === nothing ? Any[] :
                  methods isa Union{Method,FreezeGroup} ? Any[methods] : Any[collect(methods)...]
    method_vec = Method[]
    extra_constraints = Constraint[]
    for item in raw_methods
        if item isa Method
            push!(method_vec, item)
        elseif item isa FreezeGroup
            push!(extra_constraints, item)
        else
            throw(ArgumentError("methods must contain Method (or FreezeGroup) objects; got $(typeof(item))."))
        end
    end
    return Integrator(dt,
                      scheme,
                      _force_list(forces),
                      method_vec,
                      _metadata_dict(metadata),
                      barostat,
                      _constraint_list(constraints, freeze, extra_constraints))
end

struct CompiledIntegrator
    dt::Float64
    scheme::AbstractWorkflowScheme
    build_spec!::Function
    metadata::Dict{Symbol,Any}
end

function build_lowlevel_integrator(compiled::CompiledIntegrator,
                                   st::SimulationState;
                                   system=nothing,
                                   materialized_groups::Dict{Symbol,Any}=Dict{Symbol,Any}())
    return compiled.build_spec!(st, system, materialized_groups)
end

function _method_list(methods)
    methods === nothing && return Method[]
    host = methods isa Method ? Method[methods] : Method[collect(methods)...]
    all(method -> method isa Method, host) ||
        throw(ArgumentError("methods must be a Method or a collection of Method objects."))
    return host
end

function _normalize_scheme(explicit_scheme, methods::Vector{Method})
    if explicit_scheme === nothing
        isempty(methods) && throw(ArgumentError("Integrator requires at least one method to infer a scheme."))
        if all(method -> method isa ConstantVolume, methods)
            return VelocityVerlet()
        elseif all(method -> method isa Langevin, methods)
            return VelocityVerlet()
        elseif all(method -> method isa Union{Brownian,ActiveOrnsteinUhlenbeck}, methods)
            return EulerMaruyama()
        else
            throw(ArgumentError("Unable to infer an integrator scheme for the supplied workflow methods."))
        end
    end

    explicit_scheme isa AbstractWorkflowScheme ||
        throw(ArgumentError("Unsupported workflow scheme $(typeof(explicit_scheme))."))
    return explicit_scheme
end

_scheme_family(::Union{VelocityVerlet,BAOAB,BAOA,GSM}) = :langevin
_scheme_family(::Union{EulerHeun,EulerMaruyama}) = :brownian

function _materialized_group_filter(system::ParticleSystem,
                                    materialized_groups::Dict{Symbol,Any},
                                    ref)
    if ref isa Symbol
        haskey(materialized_groups, ref) ||
            throw(ArgumentError("Unknown workflow group $(ref). Add it to `Simulation(groups=...)` or pass the Group object directly."))
        return materialized_groups[ref]
    elseif ref isa Group
        return get(materialized_groups, ref.name, materialize_group(system, ref))
    else
        throw(ArgumentError("Workflow methods must target a Group or Symbol group name; got $(typeof(ref))."))
    end
end

function _extract_ou_mode_vectors(method::ActiveOrnsteinUhlenbeck, ::Type{T}) where {T<:AbstractFloat}
    if method.spectrum !== nothing
        (method.tau === nothing && method.noise_scale === nothing) ||
            throw(ArgumentError("ActiveOrnsteinUhlenbeck accepts either `spectrum` or (`tau`, `noise_scale`), not both."))
        spec_in = method.spectrum
        if spec_in isa OUSpectrum
            return SimulationCore._canonical_mode_vectors(T, spec_in.taus, spec_in.scales)
        elseif spec_in isa Tuple && length(spec_in) == 2
            return SimulationCore._canonical_mode_vectors(T, spec_in[1], spec_in[2])
        else
            throw(ArgumentError("Unsupported OU spectrum container $(typeof(spec_in)). Use OUSpectrum(taus, scales) or a two-tuple."))
        end
    else
        (method.tau !== nothing && method.noise_scale !== nothing) ||
            throw(ArgumentError("ActiveOrnsteinUhlenbeck requires either `spectrum` or both `tau` and `noise_scale`."))
        return SimulationCore._canonical_mode_vectors(T, method.tau, method.noise_scale)
    end
end

function _apply_merged_ou_controls!(spec::SimulationCore.IntegratorSpec{T},
                                    st::SimulationState{T},
                                    system::ParticleSystem,
                                    materialized_groups::Dict{Symbol,Any},
                                    methods::Vector{Method},
                                    dtT::T) where {T<:AbstractFloat}
    per_slot = Dict{Int32,Tuple{Vector{T},Vector{T}}}()
    has_ou = false
    for method in methods
        method isa ActiveOrnsteinUhlenbeck || continue
        has_ou = true
        tau_vals, scale_vals = _extract_ou_mode_vectors(method, T)
        filter = _materialized_group_filter(system, materialized_groups, method.group)
        slots = Filters.resolve(filter, st)
        for s in slots
            per_slot[Int32(s)] = (tau_vals, scale_vals)
        end
    end
    has_ou || return spec
    if isempty(per_slot)
        Filters._set_corr_time_view!(spec, nothing)
        Filters._set_ou_view!(spec, nothing)
        return spec
    end
    active_host = sort!(collect(keys(per_slot)))
    K = length(active_host)
    M = maximum(length(first(v)) for v in values(per_slot))
    tau_mat = zeros(T, M, K)
    scale_mat = zeros(T, M, K)
    @inbounds for (col, slot) in enumerate(active_host)
        tv, sv = per_slot[slot]
        for m in eachindex(tv)
            tau_mat[m, col] = tv[m]
            scale_mat[m, col] = sv[m]
        end
    end
    backend = Backends.storage_backend(st)
    coeff_a, coeff_c = SimulationCore._ou_coefficients(backend, T, dtT, tau_mat, scale_mat)
    ou = Definitions.OUSpectrum{T}(dtT,
                                   Backends.from_host(backend, active_host),
                                   Backends.from_host(backend, tau_mat),
                                   Backends.from_host(backend, scale_mat),
                                   coeff_a,
                                   coeff_c)
    Filters._set_corr_time_view!(spec, nothing)
    Filters._set_ou_view!(spec, ou)
    return spec
end

function _stochastic_builder(scheme::AbstractWorkflowScheme,
                             methods::Vector{Method},
                             dtT::T) where {T<:AbstractFloat}
    family = _scheme_family(scheme)
    if family === :langevin
        all(method -> method isa Union{Langevin,ActiveOrnsteinUhlenbeck}, methods) ||
            throw(ArgumentError("VelocityVerlet/BAOAB/BAOA/GSM only support Langevin and ActiveOrnsteinUhlenbeck workflow methods right now."))
        return function (st::SimulationState, system::ParticleSystem, materialized_groups::Dict{Symbol,Any})
            spec = if scheme isa VelocityVerlet
                SimulationCore.velocityverlet(st; gamma=zero(T), temperature=zero(T), dt=dtT)
            elseif scheme isa BAOAB
                SimulationCore.baoab(st; gamma=zero(T), temperature=zero(T), dt=dtT, track_thermo=scheme.track_thermo)
            elseif scheme isa BAOA
                SimulationCore.baoa(st; gamma=zero(T), temperature=zero(T), dt=dtT)
            else
                SimulationCore.gsm(st; gamma=zero(T), temperature=zero(T), dt=dtT)
            end
            # Assign friction first, then thermal white noise only on Langevin groups
            # (so ActiveOrnsteinUhlenbeck groups stay white-noise-free unless explicitly paired
            # with Langevin, and method order never leaks noise across groups).
            for method in methods
                filter = _materialized_group_filter(system, materialized_groups, method.group)
                if method isa Langevin && method.friction_rate !== nothing
                    Filters.set_friction_rate!(spec, st, method.friction_rate; filter=filter)
                else
                    Filters.set_friction!(spec, st, method.gamma; filter=filter)
                end
            end
            for method in methods
                method isa Langevin || continue
                filter = _materialized_group_filter(system, materialized_groups, method.group)
                Filters.set_temperature!(spec, st, dtT, method.kT; filter=filter)
            end
            _apply_merged_ou_controls!(spec, st, system, materialized_groups, methods, dtT)
            return spec
        end
    else
        all(method -> method isa Union{Brownian,ActiveOrnsteinUhlenbeck}, methods) ||
            throw(ArgumentError("EulerHeun/EulerMaruyama only support Brownian and ActiveOrnsteinUhlenbeck methods right now."))
        constructor = scheme isa EulerHeun ? SimulationCore.eulerheun : SimulationCore.eulermaruyama
        return function (st::SimulationState, system::ParticleSystem, materialized_groups::Dict{Symbol,Any})
            spec = constructor(st; gamma=zero(T), temperature=zero(T), dt=dtT)
            for method in methods
                filter = _materialized_group_filter(system, materialized_groups, method.group)
                Filters.set_friction!(spec, st, method.gamma; filter=filter)
            end
            for method in methods
                method isa Brownian || continue
                filter = _materialized_group_filter(system, materialized_groups, method.group)
                Filters.set_temperature!(spec, st, dtT, method.kT; filter=filter)
            end
            _apply_merged_ou_controls!(spec, st, system, materialized_groups, methods, dtT)
            return spec
        end
    end
end

function _constant_volume_builder(methods::Vector{Method}, dtT)
    thermostats = Any[method.thermostat for method in methods]
    all(thermo -> thermo === nothing || thermo isa Thermostat, thermostats) ||
        throw(ArgumentError("ConstantVolume methods require either `thermostat=nothing` for NVE or a workflow Thermostat."))

    active_idx = findall(thermo -> thermo !== nothing, thermostats)
    isempty(active_idx) && return function (st::SimulationState, system::ParticleSystem, materialized_groups::Dict{Symbol,Any})
        return SimulationCore.nve(st; dt=dtT)
    end

    bath_ids = Int32[]
    nbaths = 0
    for thermo in thermostats
        if thermo === nothing
            push!(bath_ids, Int32(0))
        else
            nbaths += 1
            push!(bath_ids, Int32(nbaths))
        end
    end

    active_thermostats = Thermostat[thermostats[i] for i in active_idx]

    if all(thermo -> thermo isa CSVR, active_thermostats)
        intervals = unique((thermo::CSVR).interval for thermo in active_thermostats)
        nstcomms = unique((thermo::CSVR).nstcomm for thermo in active_thermostats)
        length(intervals) == 1 || throw(ArgumentError("All CSVR workflow methods must use the same interval."))
        (length(nstcomms) == 1 && nstcomms[1] >= 0) ||
            throw(ArgumentError("All CSVR workflow methods must use the same non-negative nstcomm."))
        temperatures = Float64[(thermostats[i]::CSVR).kT for i in active_idx]
        taus = Float64[(thermostats[i]::CSVR).tau for i in active_idx]
        return function (st::SimulationState, system::ParticleSystem, materialized_groups::Dict{Symbol,Any})
            SimulationCore.set_com_removal!(st; interval=nstcomms[1])
            spec = SimulationCore.csvr(st; temperatures, taus, mass=st.mass, interval=intervals[1])
            fill!(spec.workspace.particle_bath_id, Int32(0))
            for (method, bath_id) in zip(methods, bath_ids)
                idx = Filters.resolve_gpu(_materialized_group_filter(system, materialized_groups, method.group), st)
                Filters.assign_scalar!(spec.workspace.particle_bath_id, idx, bath_id)
            end
            fill!(spec.workspace.cumulative_energy_exchange_per_bath, zero(eltype(spec.workspace.cumulative_energy_exchange_per_bath)))
            fill!(spec.workspace.cumulative_energy_exchange_f64, 0.0)
            fill!(spec.workspace.last_velocity_scale_per_bath, one(eltype(spec.workspace.last_velocity_scale_per_bath)))
            spec.workspace.kinetic_initialized = false
            spec.workspace.dof_dirty = true
            return spec
        end
    elseif all(thermo -> thermo isa NoseHooverChain, active_thermostats)
        chain_lengths = unique((thermo::NoseHooverChain).chain_length for thermo in active_thermostats)
        substeps = unique((thermo::NoseHooverChain).substeps for thermo in active_thermostats)
        propagators = unique((thermo::NoseHooverChain).propagator for thermo in active_thermostats)
        nstcomms = unique((thermo::NoseHooverChain).nstcomm for thermo in active_thermostats)
        length(chain_lengths) == 1 || throw(ArgumentError("All NoseHooverChain workflow methods must use the same chain_length."))
        length(substeps) == 1 || throw(ArgumentError("All NoseHooverChain workflow methods must use the same substeps."))
        length(propagators) == 1 || throw(ArgumentError("All NoseHooverChain workflow methods must use the same propagator."))
        (length(nstcomms) == 1 && nstcomms[1] >= 0) ||
            throw(ArgumentError("All NoseHooverChain workflow methods must use the same non-negative nstcomm."))
        cm_list = [(thermo::NoseHooverChain).chain_masses for thermo in active_thermostats]
        chain_masses_arg = if all(isnothing, cm_list)
            nothing
        elseif length(cm_list) == 1
            cm_list[1]
        elseif all(x -> x isa AbstractVector, cm_list)
            all(x -> length(x) == chain_lengths[1], cm_list) ||
                throw(ArgumentError("Each NoseHooverChain chain_masses vector must have length chain_length ($(chain_lengths[1]))."))
            hcat([Float64.(collect(x)) for x in cm_list]...)
        else
            throw(ArgumentError("For multi-bath NoseHooverChain, provide a length-$(chain_lengths[1]) chain_masses vector on every bath or omit chain_masses on all baths."))
        end
        temperatures = Float64[(thermostats[i]::NoseHooverChain).kT for i in active_idx]
        taus = Float64[(thermostats[i]::NoseHooverChain).tau for i in active_idx]
        return function (st::SimulationState, system::ParticleSystem, materialized_groups::Dict{Symbol,Any})
            SimulationCore.set_com_removal!(st; interval=nstcomms[1])
            spec = SimulationCore.nosehooverchain(st; temperatures, taus, chain_length=chain_lengths[1],
                substeps=substeps[1], mass=st.mass, chain_masses=chain_masses_arg, propagator=propagators[1])
            fill!(spec.workspace.particle_bath_id, Int32(0))
            for (method, bath_id) in zip(methods, bath_ids)
                idx = Filters.resolve_gpu(_materialized_group_filter(system, materialized_groups, method.group), st)
                Filters.assign_scalar!(spec.workspace.particle_bath_id, idx, bath_id)
            end
            fill!(spec.workspace.cumulative_energy_exchange_per_bath, zero(eltype(spec.workspace.cumulative_energy_exchange_per_bath)))
            fill!(spec.workspace.cumulative_energy_exchange_f64, 0.0)
            fill!(spec.workspace.last_velocity_scale_per_bath, one(eltype(spec.workspace.last_velocity_scale_per_bath)))
            spec.workspace.kinetic_initialized = false
            spec.workspace.dof_dirty = true
            return spec
        end
    else
        throw(ArgumentError("ConstantVolume methods cannot mix CSVR and NoseHooverChain thermostats in one workflow integrator."))
    end
end

function compile_integrator(system::ParticleSystem, integrator::Integrator; precision=:f64)
    methods = _method_list(integrator.methods)
    isempty(methods) && throw(ArgumentError("Integrator requires at least one workflow method."))
    scheme = _normalize_scheme(integrator.scheme, methods)
    dtT = _workflow_coord_type(precision)(integrator.dt)

    builder = if all(method -> method isa ConstantVolume, methods)
        scheme isa VelocityVerlet ||
            throw(ArgumentError("ConstantVolume workflow methods currently support only the default/VelocityVerlet MD stepping path."))
        _constant_volume_builder(methods, dtT)
    else
        all(method -> method isa Union{Langevin,Brownian,ActiveOrnsteinUhlenbeck}, methods) ||
            throw(ArgumentError("Workflow integrator methods may not mix ConstantVolume with stochastic methods."))
        _stochastic_builder(scheme, methods, dtT)
    end

    metadata = Dict{Symbol,Any}(
        :scheme => nameof(typeof(scheme)),
        :method_types => Symbol[nameof(typeof(method)) for method in methods],
        :dt => Float64(dtT),
    )
    return CompiledIntegrator(Float64(dtT), scheme, builder, metadata)
end
