# ------------------------------------------------------------------
# Extended-Lagrangian Auxiliary Degrees of Freedom (`AuxiliaryDOFSpec`)
# ------------------------------------------------------------------
# Physics-agnostic specification and host/device helpers for auxiliary
# dynamical variables `s` (e.g., inducible dipoles, fluctuating charges,
# alchemical λ coordinates, collective variables) integrated alongside
# physical atomic coordinates with NVE or Langevin BAOAB dynamics and
# optional holonomic / reflecting constraints.

"""
    AbstractAuxConstraint

Abstract supertype for constraints applied to an [`AuxiliaryDOFSpec`](@ref).
Built-in constraints are [`NoAuxConstraint`](@ref), [`SumConstraint`](@ref),
and [`HardWallConstraint`](@ref).
"""
abstract type AbstractAuxConstraint end

"""
    NoAuxConstraint()

Unconstrained auxiliary degrees of freedom.
"""
struct NoAuxConstraint <: AbstractAuxConstraint end

"""
    SumConstraint(target=0.0)

Holonomic linear sum constraint `∑_i s_i = target` and `∑_i vs_i = 0`,
enforced via exact mass-weighted Lagrange / RATTLE projection (`w_i = inv_mass[i]`).
"""
struct SumConstraint{T<:AbstractFloat} <: AbstractAuxConstraint
    target::T
    function SumConstraint{T}(target::T) where {T<:AbstractFloat}
        isfinite(target) || throw(ArgumentError("SumConstraint target must be finite; got $(target)."))
        return new{T}(target)
    end
end
SumConstraint(target::Real=0.0) = SumConstraint{typeof(float(target))}(float(target))
SumConstraint{T}(target::Real) where {T<:AbstractFloat} = SumConstraint{T}(T(target))

"""
    HardWallConstraint(lo, hi)

Reflecting hard-wall bounds `lo <= s_i <= hi` with elastic velocity reversal
at boundary crossings.
"""
struct HardWallConstraint{T<:AbstractFloat} <: AbstractAuxConstraint
    lo::T
    hi::T
    function HardWallConstraint{T}(lo::T, hi::T) where {T<:AbstractFloat}
        isfinite(lo) && isfinite(hi) && lo < hi ||
            throw(ArgumentError("HardWallConstraint requires finite lo < hi; got ($(lo), $(hi))."))
        return new{T}(lo, hi)
    end
end
function HardWallConstraint(lo::Real, hi::Real)
    T = promote_type(typeof(float(lo)), typeof(float(hi)))
    return HardWallConstraint{T}(T(lo), T(hi))
end
HardWallConstraint{T}(lo::Real, hi::Real) where {T<:AbstractFloat} = HardWallConstraint{T}(T(lo), T(hi))

@inline _coerce_aux_constraint(::NoAuxConstraint, ::Type{T}) where {T<:AbstractFloat} = NoAuxConstraint()
@inline _coerce_aux_constraint(c::SumConstraint, ::Type{T}) where {T<:AbstractFloat} = SumConstraint{T}(T(c.target))
@inline _coerce_aux_constraint(c::HardWallConstraint, ::Type{T}) where {T<:AbstractFloat} = HardWallConstraint{T}(T(c.lo), T(c.hi))
@inline _coerce_aux_constraint(c::AbstractAuxConstraint, ::Type{T}) where {T<:AbstractFloat} = c

"""
    aux_constraint_dof(constraint::AbstractAuxConstraint, n_active::Int) -> Int

Effective number of dynamical degrees of freedom remaining after applying
`constraint` to `n_active` mobile (`inv_mass > 0`) auxiliary variables.
"""
@inline aux_constraint_dof(::NoAuxConstraint, n_active::Int) = n_active
@inline aux_constraint_dof(::SumConstraint, n_active::Int) = max(n_active - 1, 0)
@inline aux_constraint_dof(::HardWallConstraint, n_active::Int) = n_active

const _AUX_THERMOSTATS = (:nve, :langevin_baoab)
const _AUX_MC_MODES = (:keep, :scale_linear, :freeze)

"""
    AuxiliaryDOFSpec{T,C,V}

Physics-agnostic container for extended-Lagrangian auxiliary variables `s`
with velocities `vs`, generalized forces `fs`, inverse fictitious masses
`inv_mass`, thermostat parameters (`thermostat ∈ (:nve, :langevin_baoab)`,
`gamma`, `kT`, `seed`), `constraint`, `couple_to_charge` flag, and MC volume
move policy (`mc_mode ∈ (:keep, :scale_linear, :freeze)`).
"""
mutable struct AuxiliaryDOFSpec{T<:AbstractFloat,C<:AbstractAuxConstraint,V<:AbstractVector{T}}
    name::Symbol
    s::V
    vs::V
    fs::V
    inv_mass::V
    thermostat::Symbol
    gamma::T
    kT::T
    seed::UInt64
    constraint::C
    couple_to_charge::Bool
    mc_mode::Symbol
end

function _validate_aux_args(s, vs, fs, inv_mass, thermostat::Symbol, gamma, kT, mc_mode::Symbol)
    n = length(s)
    length(vs) == n || throw(DimensionMismatch("AuxiliaryDOFSpec vs length ($(length(vs))) != s length ($n)."))
    length(fs) == n || throw(DimensionMismatch("AuxiliaryDOFSpec fs length ($(length(fs))) != s length ($n)."))
    length(inv_mass) == n || throw(DimensionMismatch("AuxiliaryDOFSpec inv_mass length ($(length(inv_mass))) != s length ($n)."))
    thermostat in _AUX_THERMOSTATS ||
        throw(ArgumentError("AuxiliaryDOFSpec thermostat must be one of $(_AUX_THERMOSTATS); got :$(thermostat)."))
    mc_mode in _AUX_MC_MODES ||
        throw(ArgumentError("AuxiliaryDOFSpec mc_mode must be one of $(_AUX_MC_MODES); got :$(mc_mode)."))
    isfinite(gamma) && gamma >= 0 ||
        throw(ArgumentError("AuxiliaryDOFSpec gamma must be finite and >= 0; got $(gamma)."))
    isfinite(kT) && kT >= 0 ||
        throw(ArgumentError("AuxiliaryDOFSpec kT must be finite and >= 0; got $(kT)."))
    if inv_mass isa Vector
        all(w -> isfinite(w) && w >= 0, inv_mass) ||
            throw(ArgumentError("AuxiliaryDOFSpec inv_mass entries must be finite and >= 0."))
    end
    return nothing
end

function _aux_invm_vector(::Type{T}, n::Int, mass, inv_mass) where {T<:AbstractFloat}
    if inv_mass !== nothing
        if inv_mass isa Real
            w = T(inv_mass)
            isfinite(w) && w >= zero(T) || throw(ArgumentError("inv_mass must be finite and >= 0; got $(inv_mass)."))
            return fill(w, n)
        end
        vec = T.(collect(inv_mass))
        length(vec) == n || throw(DimensionMismatch("inv_mass length ($(length(vec))) != s length ($n)."))
        all(w -> isfinite(w) && w >= zero(T), vec) ||
            throw(ArgumentError("inv_mass entries must be finite and >= 0."))
        return vec
    end
    if mass isa Real
        m = Float64(mass)
        (isfinite(m) && m > 0.0) || throw(ArgumentError("mass must be finite and positive; got $(mass)."))
        return fill(T(inv(m)), n)
    end
    mvec = collect(mass)
    length(mvec) == n || throw(DimensionMismatch("mass length ($(length(mvec))) != s length ($n)."))
    out = Vector{T}(undef, n)
    @inbounds for i in 1:n
        mi = Float64(mvec[i])
        if mi == Inf
            out[i] = zero(T)
        else
            (isfinite(mi) && mi > 0.0) || throw(ArgumentError("mass[$i] must be positive or Inf; got $(mvec[i])."))
            out[i] = T(inv(mi))
        end
    end
    return out
end

"""
    AuxiliaryDOFSpec(; name=:aux, s, vs=nothing, fs=nothing, mass=1.0, inv_mass=nothing,
                       thermostat=:nve, gamma=0.0, kT=0.0, seed=0x51a7a0f1,
                       constraint=NoAuxConstraint(), couple_to_charge=false,
                       mc_mode=:keep, device=false, precision=nothing)

Construct a host-backed (`Vector{T}`) or device-backed (`CuVector{T}`, when `device=true`
or when `s` is already a `CuVector`) [`AuxiliaryDOFSpec`](@ref).
"""
function AuxiliaryDOFSpec(; name::Symbol=:aux,
                            s::AbstractVector{<:Real},
                            vs::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            fs::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            mass::Union{Real,AbstractVector{<:Real}}=1.0,
                            inv_mass::Union{Nothing,Real,AbstractVector{<:Real}}=nothing,
                            thermostat::Symbol=:nve,
                            gamma::Real=0.0,
                            kT::Real=0.0,
                            seed::Integer=0x51a7_a0f1,
                            constraint::AbstractAuxConstraint=NoAuxConstraint(),
                            couple_to_charge::Bool=false,
                            mc_mode::Symbol=:keep,
                            device::Bool=false,
                            precision::Union{Nothing,Type{<:AbstractFloat}}=nothing)
    T = precision === nothing ? float(eltype(s)) : precision
    T <: AbstractFloat || throw(ArgumentError("precision must be a floating-point type; got $(T)."))
    n = length(s)
    on_gpu = device || (isdefined(@__MODULE__, :CUDA) && s isa CUDA.CuArray)
    if on_gpu && s isa CUDA.CuVector{T} && vs isa CUDA.CuVector{T} &&
       fs isa CUDA.CuVector{T} && inv_mass isa CUDA.CuVector{T}
        c = _coerce_aux_constraint(constraint, T)
        _validate_aux_args(s, vs, fs, inv_mass, thermostat, T(gamma), T(kT), mc_mode)
        return AuxiliaryDOFSpec{T,typeof(c),typeof(s)}(
            name, s, vs, fs, inv_mass, thermostat, T(gamma), T(kT),
            UInt64(seed), c, couple_to_charge, mc_mode)
    end
    s_h = T.(Array(s))
    vs_h = vs === nothing ? zeros(T, n) : T.(Array(vs))
    fs_h = fs === nothing ? zeros(T, n) : T.(Array(fs))
    im_h = inv_mass isa CUDA.CuArray ? T.(Array(inv_mass)) : _aux_invm_vector(T, n, mass, inv_mass)
    c = _coerce_aux_constraint(constraint, T)
    _validate_aux_args(s_h, vs_h, fs_h, im_h, thermostat, T(gamma), T(kT), mc_mode)
    if on_gpu
        s_d = CUDA.CuArray(s_h); vs_d = CUDA.CuArray(vs_h)
        fs_d = CUDA.CuArray(fs_h); im_d = CUDA.CuArray(im_h)
        return AuxiliaryDOFSpec{T,typeof(c),typeof(s_d)}(
            name, s_d, vs_d, fs_d, im_d, thermostat, T(gamma), T(kT),
            UInt64(seed), c, couple_to_charge, mc_mode)
    end
    return AuxiliaryDOFSpec{T,typeof(c),Vector{T}}(
        name, s_h, vs_h, fs_h, im_h, thermostat, T(gamma), T(kT),
        UInt64(seed), c, couple_to_charge, mc_mode)
end

Base.length(spec::AuxiliaryDOFSpec) = length(spec.s)

"""
    to_device(spec::AuxiliaryDOFSpec) -> AuxiliaryDOFSpec

Upload host buffers of `spec` to CUDA device vectors (`CuVector{T}`). Returns
`spec` unchanged if already device-resident.
"""
function to_device(spec::AuxiliaryDOFSpec{T,C,V}) where {T,C,V}
    spec.s isa CUDA.CuVector && return spec
    s_d = CUDA.CuArray(spec.s); vs_d = CUDA.CuArray(spec.vs)
    fs_d = CUDA.CuArray(spec.fs); im_d = CUDA.CuArray(spec.inv_mass)
    return AuxiliaryDOFSpec{T,C,typeof(s_d)}(
        spec.name, s_d, vs_d, fs_d, im_d, spec.thermostat, spec.gamma, spec.kT,
        spec.seed, spec.constraint, spec.couple_to_charge, spec.mc_mode)
end

"""
    to_host(spec::AuxiliaryDOFSpec) -> AuxiliaryDOFSpec

Copy `spec` buffers to host `Vector{T}` arrays.
"""
function to_host(spec::AuxiliaryDOFSpec{T,C,V}) where {T,C,V}
    return AuxiliaryDOFSpec{T,C,Vector{T}}(
        spec.name, Array(spec.s), Array(spec.vs), Array(spec.fs), Array(spec.inv_mass),
        spec.thermostat, spec.gamma, spec.kT, spec.seed, spec.constraint,
        spec.couple_to_charge, spec.mc_mode)
end

"""
    aux_dof(spec::AuxiliaryDOFSpec) -> Int

Number of active dynamical auxiliary degrees of freedom (`inv_mass > 0`),
adjusted for `spec.constraint`.
"""
function aux_dof(spec::AuxiliaryDOFSpec{T}) where {T}
    n_act = spec.inv_mass isa CUDA.CuVector ?
        Int(CUDA.mapreduce(w -> w > zero(T) ? Int32(1) : Int32(0), +, spec.inv_mass; init=Int32(0))) :
        count(>(zero(T)), spec.inv_mass)
    return aux_constraint_dof(spec.constraint, n_act)
end

"""
    aux_kinetic_energy(vs, inv_mass) -> Float64
    aux_kinetic_energy(spec::AuxiliaryDOFSpec) -> Float64

Extended-Lagrangian kinetic energy `K_aux = ½ ∑_{i: w_i > 0} vs[i]^2 / inv_mass[i]`
accumulated in `Float64`.
"""
function aux_kinetic_energy(vs::AbstractVector{T}, inv_mass::AbstractVector{T}) where {T<:AbstractFloat}
    length(vs) == length(inv_mass) || throw(DimensionMismatch("vs and inv_mass must have equal length."))
    isempty(vs) && return 0.0
    if vs isa CUDA.CuVector
        return Float64(CUDA.mapreduce(
            (v, w) -> w > zero(T) ? 0.5 * (Float64(v) * Float64(v) / Float64(w)) : 0.0,
            +, vs, inv_mass; init=0.0))
    end
    acc = 0.0
    @inbounds for i in eachindex(vs, inv_mass)
        w = inv_mass[i]
        if w > zero(T)
            vf = Float64(vs[i])
            acc += 0.5 * (vf * vf) / Float64(w)
        end
    end
    return acc
end

aux_kinetic_energy(spec::AuxiliaryDOFSpec) = aux_kinetic_energy(spec.vs, spec.inv_mass)

"""
    aux_temperature(spec::AuxiliaryDOFSpec) -> Float64

Instantaneous auxiliary kinetic temperature `2 * aux_kinetic_energy(spec) / aux_dof(spec)`
(in `kT` energy units; returns `0.0` when `aux_dof(spec) == 0`).
"""
function aux_temperature(spec::AuxiliaryDOFSpec)
    ndof = aux_dof(spec)
    ndof == 0 && return 0.0
    return 2.0 * aux_kinetic_energy(spec) / ndof
end

"""
    aux_fingerprint(spec::AuxiliaryDOFSpec)

Stable structural fingerprint for engine graph caching.
"""
aux_fingerprint(spec::AuxiliaryDOFSpec) = (
    spec.name, typeof(spec), length(spec), spec.thermostat, spec.gamma, spec.kT,
    spec.seed, spec.constraint, spec.couple_to_charge, spec.mc_mode, objectid(spec.s),
)

# ------------------ Host constraint projection & reference stepper ------------------

@inline apply_aux_constraint!(::NoAuxConstraint, s, vs, inv_mass) = nothing

function apply_aux_constraint!(c::SumConstraint{T}, s::Vector{T}, vs::Vector{T},
                               inv_mass::Vector{T}) where {T<:AbstractFloat}
    wsum = 0.0; ssum = 0.0; vsum = 0.0
    @inbounds for i in eachindex(s, vs, inv_mass)
        w = Float64(inv_mass[i])
        wsum += w
        ssum += Float64(s[i])
        vsum += Float64(vs[i])
    end
    wsum > 0.0 || return nothing
    λs = (ssum - Float64(c.target)) / wsum
    λv = vsum / wsum
    @inbounds for i in eachindex(s, vs, inv_mass)
        w = Float64(inv_mass[i])
        if w > 0.0
            s[i] = T(Float64(s[i]) - λs * w)
            vs[i] = T(Float64(vs[i]) - λv * w)
        end
    end
    return nothing
end

function apply_aux_constraint!(c::HardWallConstraint{T}, s::Vector{T}, vs::Vector{T},
                               inv_mass::Vector{T}) where {T<:AbstractFloat}
    lo = Float64(c.lo); hi = Float64(c.hi)
    span = hi - lo
    two_span = 2.0 * span
    @inbounds for i in eachindex(s, vs, inv_mass)
        inv_mass[i] > zero(T) || continue
        x = Float64(s[i])
        if x < lo || x > hi
            # Exact elastic folding onto [lo, hi] with parity velocity reversal.
            u = mod(x - lo, two_span)
            if u <= span
                s[i] = T(lo + u)
            else
                s[i] = T(lo + (two_span - u))
                vs[i] = -vs[i]
            end
        end
    end
    return nothing
end

@inline project_aux_forces!(::NoAuxConstraint, fs, inv_mass) = nothing
@inline project_aux_forces!(::HardWallConstraint, fs, inv_mass) = nothing

function project_aux_forces!(::SumConstraint{T}, fs::Vector{T}, inv_mass::Vector{T}) where {T<:AbstractFloat}
    wsum = 0.0; wfsum = 0.0
    @inbounds for i in eachindex(fs, inv_mass)
        w = Float64(inv_mass[i])
        wsum += w
        wfsum += w * Float64(fs[i])
    end
    wsum > 0.0 || return nothing
    λ = wfsum / wsum
    @inbounds for i in eachindex(fs, inv_mass)
        inv_mass[i] > zero(T) && (fs[i] = T(Float64(fs[i]) - λ))
    end
    return nothing
end

@inline function _aux_philox_normal(seed::UInt64, step::UInt64, idx::UInt32)
    c0 = idx; c1 = UInt32(0x4155_5830) # "AUX0"
    c2 = step % UInt32; c3 = (step >> 32) % UInt32
    k0 = seed % UInt32; k1 = (seed >> 32) % UInt32
    for r in 1:10
        r > 1 && (k0 += 0x9E3779B9; k1 += 0xBB67AE85)
        p0 = UInt64(0xD2511F53) * UInt64(c0)
        p1 = UInt64(0xCD9E8D57) * UInt64(c2)
        c0, c1, c2, c3 = ((p1 >> 32) % UInt32) ⊻ c1 ⊻ k0, p1 % UInt32,
                         ((p0 >> 32) % UInt32) ⊻ c3 ⊻ k1, p0 % UInt32
    end
    u1 = (Float64((UInt64(c0) << 20) | (UInt64(c1) >> 12)) + 0.5) * 2.0^-52
    u2 = (Float64((UInt64(c2) << 20) | (UInt64(c3) >> 12)) + 0.5) * 2.0^-52
    return sqrt(-2.0 * log(u1)) * cospi(2.0 * u2)
end

"""
    aux_step_host!(spec::AuxiliaryDOFSpec{T,C,Vector{T}}, dt::Real;
                   force_fn=nothing, step::Integer=0) -> spec

Host reference symplectic step (`B(dt/2) -> A(dt/2) -> O(dt) -> A(dt/2) -> B(dt/2)`)
for `:nve` and `:langevin_baoab`, enforcing `spec.constraint` at every sub-step.
When `force_fn !== nothing`, `force_fn(fs, s)` refreshes generalized forces after drift.
"""
function aux_step_host!(spec::AuxiliaryDOFSpec{T,C,Vector{T}}, dt::Real;
                        force_fn=nothing, step::Integer=0) where {T<:AbstractFloat,C}
    h = Float64(dt); h2 = 0.5 * h
    s = spec.s; vs = spec.vs; fs = spec.fs; im = spec.inv_mass
    project_aux_forces!(spec.constraint, fs, im)
    # B(dt/2)
    @inbounds for i in eachindex(s)
        vs[i] = T(Float64(vs[i]) + h2 * Float64(im[i]) * Float64(fs[i]))
    end
    apply_aux_constraint!(spec.constraint, s, vs, im)
    # A(dt/2)
    @inbounds for i in eachindex(s)
        im[i] > zero(T) && (s[i] = T(Float64(s[i]) + h2 * Float64(vs[i])))
    end
    apply_aux_constraint!(spec.constraint, s, vs, im)
    # O(dt)
    if spec.thermostat === :langevin_baoab && spec.gamma > zero(T)
        c1 = exp(-Float64(spec.gamma) * h)
        c2 = sqrt(max(0.0, 1.0 - c1 * c1))
        kT = Float64(spec.kT)
        st_u64 = UInt64(step)
        @inbounds for i in eachindex(s)
            w = Float64(im[i])
            if w > 0.0
                ξ = _aux_philox_normal(spec.seed, st_u64, UInt32(i))
                vs[i] = T(c1 * Float64(vs[i]) + c2 * sqrt(kT * w) * ξ)
            end
        end
        apply_aux_constraint!(spec.constraint, s, vs, im)
    end
    # A(dt/2)
    @inbounds for i in eachindex(s)
        im[i] > zero(T) && (s[i] = T(Float64(s[i]) + h2 * Float64(vs[i])))
    end
    apply_aux_constraint!(spec.constraint, s, vs, im)
    # Force evaluation at new s
    if force_fn !== nothing
        force_fn(fs, s)
    end
    project_aux_forces!(spec.constraint, fs, im)
    # B(dt/2)
    @inbounds for i in eachindex(s)
        vs[i] = T(Float64(vs[i]) + h2 * Float64(im[i]) * Float64(fs[i]))
    end
    apply_aux_constraint!(spec.constraint, s, vs, im)
    return spec
end
