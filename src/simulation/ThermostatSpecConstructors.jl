const NHC_PROPAGATOR_LEGACY  = UInt8(1)
const NHC_PROPAGATOR_GROMACS = UInt8(2)
const NHC_PROPAGATOR_LAMMPS  = UInt8(3)

"""
    nve(st; dt=st.dt) -> NVESpec

Create a deterministic microcanonical MD integrator using plain velocity
Verlet. Unlike the stochastic `velocityverlet` constructor, this path owns no
thermostat or noise parameters and advances only under conservative forces.
"""
function nve(st::SimulationState{T};
             dt::Real=st.dt) where {T<:AbstractFloat}
    return NVESpec{T}(T(dt))
end

@inline function _nhc_propagator_id(propagator::Symbol)
    if propagator === :legacy
        return NHC_PROPAGATOR_LEGACY
    elseif propagator === :gromacs
        return NHC_PROPAGATOR_GROMACS
    elseif propagator === :lammps
        return NHC_PROPAGATOR_LAMMPS
    end
    throw(ArgumentError("Unsupported NHC propagator $(propagator). Expected :legacy, :gromacs, or :lammps."))
end

@inline function _nhc_propagator_name(propagator::UInt8)
    if propagator == NHC_PROPAGATOR_LEGACY
        return :legacy
    elseif propagator == NHC_PROPAGATOR_GROMACS
        return :gromacs
    elseif propagator == NHC_PROPAGATOR_LAMMPS
        return :lammps
    end
    return :unknown
end

NHCParams{T}(mass::T,
             target_temperature::Vector{T},
             tau::Vector{T},
             substeps::Int,
             chain_length::Int,
             chain_masses::Matrix{T}) where {T<:AbstractFloat} =
    NHCParams{T}(mass,
                 target_temperature,
                 tau,
                 substeps,
                 chain_length,
                 chain_masses,
                 NHC_PROPAGATOR_GROMACS)

NHCParams(mass::T,
          target_temperature::Vector{T},
          tau::Vector{T},
          substeps::Int,
          chain_length::Int,
          chain_masses::Matrix{T}) where {T<:AbstractFloat} =
    NHCParams{T}(mass,
                 target_temperature,
                 tau,
                 substeps,
                 chain_length,
                 chain_masses)

@inline function _default_nhc_chain_masses(::Type{T},
                                           dof::Real,
                                           target_temperature::Real,
                                           tau::Real,
                                           chain_length::Int) where {T<:AbstractFloat}
    @assert chain_length >= 1
    base = Float64(target_temperature) * Float64(tau) * Float64(tau)
    masses = Vector{T}(undef, chain_length)
    masses[1] = T(max(1.0, Float64(dof)) * base)
    @inbounds for j in 2:chain_length
        masses[j] = T(base)
    end
    return masses
end

@inline function _nhc_chain_masses_signature(masses::AbstractArray{T}) where {T<:AbstractFloat}
    sig = hash(size(masses))
    @inbounds for q in masses
        sig = hash(q, sig)
    end
    return sig
end

@inline function _new_nhc_workspace(backend::Backends.AbstractBackend,
                                    ::Type{T},
                                    chain_length::Int,
                                    nbaths::Int,
                                    nparticles::Int) where {T<:AbstractFloat}
    xi = Backends.zeros_matrix(backend, T, chain_length, nbaths)
    eta = Backends.zeros_matrix(backend, T, chain_length, nbaths)
    chain_force = Backends.zeros_matrix(backend, T, chain_length, nbaths)
    chain_masses = Backends.zeros_matrix(backend, T, chain_length, nbaths)
    target_temperature = Backends.zeros_vector(backend, T, nbaths)
    particle_bath_id = Backends.fill_vector(backend, Int32(1), nparticles)
    bath_counts = Backends.zeros_vector(backend, Int32, nbaths)
    dof_per_bath = Backends.zeros_vector(backend, T, nbaths)
    kinetic_total_per_bath = Backends.zeros_vector(backend, T, nbaths)
    kinetic_stage_start_per_bath = Backends.zeros_vector(backend, T, nbaths)
    cumulative_energy_exchange_per_bath = Backends.zeros_vector(backend, T, nbaths)
    thermostat_kinetic_per_bath = Backends.zeros_vector(backend, T, nbaths)
    thermostat_potential_per_bath = Backends.zeros_vector(backend, T, nbaths)
    last_velocity_scale_per_bath = Backends.fill_vector(backend, one(T), nbaths)

    if T === Float64
        xi_f64 = xi
        eta_f64 = eta
        chain_force_f64 = chain_force
        chain_masses_f64 = chain_masses
        target_temperature_f64 = target_temperature
        dof_per_bath_f64 = dof_per_bath
        kinetic_total_f64 = kinetic_total_per_bath
        kinetic_stage_start_f64 = kinetic_stage_start_per_bath
        cumulative_energy_exchange_f64 = cumulative_energy_exchange_per_bath
        thermostat_kinetic_f64 = thermostat_kinetic_per_bath
        thermostat_potential_f64 = thermostat_potential_per_bath
        last_velocity_scale_f64 = last_velocity_scale_per_bath
    else
        xi_f64 = Backends.zeros_matrix(backend, Float64, chain_length, nbaths)
        eta_f64 = Backends.zeros_matrix(backend, Float64, chain_length, nbaths)
        chain_force_f64 = Backends.zeros_matrix(backend, Float64, chain_length, nbaths)
        chain_masses_f64 = Backends.zeros_matrix(backend, Float64, chain_length, nbaths)
        target_temperature_f64 = Backends.zeros_vector(backend, Float64, nbaths)
        dof_per_bath_f64 = Backends.zeros_vector(backend, Float64, nbaths)
        kinetic_total_f64 = Backends.zeros_vector(backend, Float64, nbaths)
        kinetic_stage_start_f64 = Backends.zeros_vector(backend, Float64, nbaths)
        cumulative_energy_exchange_f64 = Backends.zeros_vector(backend, Float64, nbaths)
        thermostat_kinetic_f64 = Backends.zeros_vector(backend, Float64, nbaths)
        thermostat_potential_f64 = Backends.zeros_vector(backend, Float64, nbaths)
        last_velocity_scale_f64 = Backends.fill_vector(backend, 1.0, nbaths)
    end

    return NHCWorkspace{T}(xi, eta, chain_force, chain_masses, target_temperature,
                           particle_bath_id, bath_counts, dof_per_bath,
                           kinetic_total_per_bath, kinetic_stage_start_per_bath,
                           cumulative_energy_exchange_per_bath,
                           thermostat_kinetic_per_bath, thermostat_potential_per_bath,
                           last_velocity_scale_per_bath,
                           xi_f64, eta_f64, chain_force_f64, chain_masses_f64,
                           target_temperature_f64, dof_per_bath_f64,
                           kinetic_total_f64, kinetic_stage_start_f64,
                           cumulative_energy_exchange_f64,
                           thermostat_kinetic_f64, thermostat_potential_f64,
                           last_velocity_scale_f64,
                           UInt64(0),
                           true,
                           false,
                           UInt64(0))
end

@inline function _new_csvr_workspace(backend::Backends.AbstractBackend,
                                     ::Type{T},
                                     nbaths::Int,
                                     nparticles::Int) where {T<:AbstractFloat}
    ex = Backends.zeros_vector(backend, T, nbaths)
    ex64 = T === Float64 ? ex : Backends.zeros_vector(backend, Float64, nbaths)
    return CSVRWorkspace{T}(Backends.zeros_vector(backend, T, nbaths),
                            Backends.zeros_vector(backend, T, nbaths),
                            Backends.fill_vector(backend, Int32(1), nparticles),
                            Backends.zeros_vector(backend, Int32, nbaths),
                            Backends.zeros_vector(backend, T, nbaths),
                            Backends.zeros_vector(backend, T, nbaths),
                            ex,
                            ex64,
                            Backends.fill_vector(backend, one(T), nbaths),
                            true,
                            false,
                            UInt64(0))
end

"""
    nosehooverchain(st; temperature=1, tau=1, chain_length=5, substeps=5,
                    mass=st.mass, chain_masses=nothing, propagator=:gromacs) -> NHCSpec

Create a deterministic NVT integrator specification using a Nose-Hoover Chain.
When `chain_masses` is omitted, masses are initialized from `(dof, T, tau)`
using the standard `Q₁ = g T τ²`, `Qⱼ = T τ² (j>1)` rule. `propagator`
selects the chain update scheme: `:gromacs` is the package default and uses
a GPU port of the reversible Suzuki-Yoshida propagator used by GROMACS,
`:lammps` uses a GPU port of the reversible `tloop` chain update used by
LAMMPS, and `:legacy` preserves the original package implementation. For
`propagator=:gromacs`, `substeps=5` matches the default fifth-order outer
repetition used there; for `propagator=:lammps`, `substeps` corresponds to
LAMMPS `tloop` and `substeps=1` matches the LAMMPS default.
"""
function nosehooverchain(st::SimulationState{T};
                         temperature::Union{Nothing,Real}=nothing,
                         tau::Union{Nothing,Real}=nothing,
                         temperatures::Union{Nothing,AbstractVector{<:Real}}=nothing,
                         taus::Union{Nothing,AbstractVector{<:Real}}=nothing,
                         chain_length::Integer=5,
                         substeps::Integer=5,
                         mass::Real=st.mass,
                         chain_masses::Union{Nothing,AbstractVector{<:Real},AbstractMatrix{<:Real}}=nothing,
                         propagator::Symbol=:gromacs) where {T<:AbstractFloat}
    chain_length >= 1 || throw(ArgumentError("chain_length must be >= 1, got $(chain_length)."))
    substeps >= 1 || throw(ArgumentError("substeps must be >= 1, got $(substeps)."))
    massT = T(mass)
    massT > zero(T) || throw(ArgumentError("NHC mass must be > 0."))
    propagator_id = _nhc_propagator_id(propagator)

    if temperatures !== nothing && temperature !== nothing
        throw(ArgumentError("Provide either `temperature` or `temperatures`, not both."))
    end
    if taus !== nothing && tau !== nothing
        throw(ArgumentError("Provide either `tau` or `taus`, not both."))
    end

    temp_vec = if temperatures === nothing
        [T(something(temperature, one(T)))]
    else
        T.(temperatures)
    end
    tau_vec = if taus === nothing
        [T(something(tau, one(T)))]
    else
        T.(taus)
    end

    length(temp_vec) == length(tau_vec) ||
        throw(ArgumentError("temperatures and taus must have identical lengths."))
    nbaths = length(temp_vec)
    nbaths >= 1 || throw(ArgumentError("NHC requires at least one bath."))

    @inbounds for (b, Tb) in pairs(temp_vec)
        Tb > zero(T) || throw(ArgumentError("NHC target temperature for bath $(b) must be > 0."))
    end
    @inbounds for (b, τb) in pairs(tau_vec)
        τb > zero(T) || throw(ArgumentError("NHC tau for bath $(b) must be > 0."))
    end

    D = _is_3d(st) ? 3 : 2
    n_held = (st.freeze_mode == FREEZE_HOLD && st.freeze_mask !== nothing) ?
        Int(CUDA.mapreduce(x -> Int32(x != UInt8(0)), +, st.freeze_mask::CuArray{UInt8,1})) : 0
    n_constr = (st.rigid_water === nothing ? 0 : 3 * length(st.rigid_water.workspace.atoms)) +
               (st.constraint_clusters === nothing ? 0 : st.constraint_clusters.workspace.n_constraints)
    dof_total = max(0, D * (length(st.rx) - n_held) - n_constr)
    dof_guess = max(1, cld(dof_total, nbaths))
    auto_masses = chain_masses === nothing

    masses = if auto_masses
        out = Matrix{T}(undef, Int(chain_length), nbaths)
        @inbounds for b in 1:nbaths
            col = _default_nhc_chain_masses(T, dof_guess, temp_vec[b], tau_vec[b], Int(chain_length))
            out[:, b] = col
        end
        out
    else
        if chain_masses isa AbstractVector
            length(chain_masses) == chain_length ||
                throw(ArgumentError("Vector chain_masses length must equal chain_length ($(chain_length))."))
            v = T.(chain_masses)
            repeat(reshape(v, Int(chain_length), 1), 1, nbaths)
        else
            cm = T.(chain_masses)
            size(cm, 1) == chain_length ||
                throw(ArgumentError("Matrix chain_masses first dimension must equal chain_length ($(chain_length))."))
            size(cm, 2) == nbaths ||
                throw(ArgumentError("Matrix chain_masses second dimension must equal number of baths ($(nbaths))."))
            cm
        end
    end
    @inbounds for j in axes(masses, 1), b in axes(masses, 2)
        masses[j, b] > zero(T) ||
            throw(ArgumentError("NHC chain mass Q[$(j), bath=$(b)] must be > 0."))
    end

    params = NHCParams{T}(massT,
                          temp_vec,
                          tau_vec,
                          Int(substeps),
                          Int(chain_length),
                          masses,
                          propagator_id,
                          auto_masses)
    return NHCSpec{T}(params, _new_nhc_workspace(Backends.storage_backend(st), T, Int(chain_length), nbaths, length(st.rx)))
end

"""
    csvr(st; temperature=1, tau=1, mass=st.mass, interval=1) -> CSVRSpec
    csvr(st; temperatures, taus, mass=st.mass, interval=1) -> CSVRSpec

Create a deterministic MD integrator using the Bussi canonical-sampling through
velocity rescaling (CSVR) thermostat. The thermostat acts on one or more baths
defined by filter assignments, with one global velocity-rescaling factor drawn
per bath every `interval` steps (GROMACS `nsttcouple`), each coupling integrating
the thermostat over `interval·dt`.
"""
function csvr(st::SimulationState{T};
              temperature::Union{Nothing,Real}=nothing,
              tau::Union{Nothing,Real}=nothing,
              temperatures::Union{Nothing,AbstractVector{<:Real}}=nothing,
              taus::Union{Nothing,AbstractVector{<:Real}}=nothing,
              mass::Real=st.mass,
              interval::Integer=1) where {T<:AbstractFloat}
    interval >= 1 || throw(ArgumentError("CSVR coupling interval must be ≥ 1."))
    if temperatures !== nothing && temperature !== nothing
        throw(ArgumentError("Provide either `temperature` or `temperatures`, not both."))
    end
    if taus !== nothing && tau !== nothing
        throw(ArgumentError("Provide either `tau` or `taus`, not both."))
    end

    massT = T(mass)
    massT > zero(T) || throw(ArgumentError("CSVR mass must be > 0."))

    temp_vec = if temperatures === nothing
        [T(something(temperature, one(T)))]
    else
        T.(temperatures)
    end
    tau_vec = if taus === nothing
        [T(something(tau, one(T)))]
    else
        T.(taus)
    end

    length(temp_vec) == length(tau_vec) ||
        throw(ArgumentError("temperatures and taus must have identical lengths."))
    nbaths = length(temp_vec)
    nbaths >= 1 || throw(ArgumentError("CSVR requires at least one bath."))

    @inbounds for (b, Tb) in pairs(temp_vec)
        Tb > zero(T) || throw(ArgumentError("CSVR target temperature for bath $(b) must be > 0."))
    end
    @inbounds for (b, τb) in pairs(tau_vec)
        τb > zero(T) || throw(ArgumentError("CSVR tau for bath $(b) must be > 0."))
    end

    params = CSVRParams{T}(massT, temp_vec, tau_vec, Int(interval))
    return CSVRSpec{T}(params, _new_csvr_workspace(Backends.storage_backend(st), T, nbaths, length(st.rx)))
end
