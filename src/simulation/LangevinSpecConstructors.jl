function _resolve_langevin_gamma(st::SimulationState{T}, gamma, friction_rate, tau, mass::Real) where {T<:AbstractFloat}
    ((gamma !== nothing) + (friction_rate !== nothing) + (tau !== nothing)) == 1 ||
        throw(ArgumentError("Provide exactly one of `gamma`, `friction_rate`, or `tau`."))
    gamma !== nothing && return gamma
    rate = if tau !== nothing
        t = Float64(tau)
        (isfinite(t) && t > 0.0) || throw(ArgumentError("`tau` must be finite and positive; got $(tau)."))
        inv(t)
    else
        fr = Float64(friction_rate)
        (isfinite(fr) && fr >= 0.0) || throw(ArgumentError("`friction_rate` must be finite and nonnegative; got $(friction_rate)."))
        fr
    end
    return st.mass_particle === nothing ? rate * Float64(mass) : T(rate) .* st.mass_particle
end

function _build_vv_params(st::SimulationState{T};
                          gamma::Union{Nothing,AbstractVector{<:Real},Real}=nothing,
                          friction_rate::Union{Nothing,Real}=nothing,
                          tau::Union{Nothing,Real}=nothing,
                          temperature::Union{AbstractVector{<:Real},Real},
                          noise_corr_time::Union{Nothing,AbstractVector{<:Real},Real}=nothing,
                          ou_scales::Union{Nothing,AbstractVector{<:Real},Real}=nothing,
                          mass::Real=st.mass,
                          dt::Real=st.dt) where {T<:AbstractFloat}
    backend = Backends.storage_backend(st)
    N = length(st.rx)
    γ_in = _resolve_langevin_gamma(st, gamma, friction_rate, tau, mass)
    γ = γ_in isa CuArray{T,1} ? γ_in : _device_particle_buffer(backend, T, N, γ_in, "gamma")
    Tbuf = _device_particle_buffer(backend, T, N, temperature, "temperature")
    noise = sqrt.(T(2) .* γ .* Tbuf .* T(dt))
    corr = nothing
    ou = nothing
    if ou_scales !== nothing
        noise_corr_time === nothing &&
            throw(ArgumentError("`ou_scales` requires `noise_corr_time` to be provided as OU mode correlation times."))
        ou = _build_mode_ou(backend, T, _all_particle_indices(backend, N), noise_corr_time, ou_scales, dt)
    elseif noise_corr_time !== nothing
        if noise_corr_time isa AbstractVector && length(noise_corr_time) != N
            throw(ArgumentError("Vector `noise_corr_time` without `ou_scales` is interpreted as legacy per-particle single-mode OU and must have length $(N). Pass `ou_scales` as well for a multi-mode spectrum."))
        end
        corr = _device_corr_time_buffer(backend, T, N, noise_corr_time)
        ou = _build_single_mode_ou(backend, T, noise, corr, dt)
    end
    return VVParams{T}(γ, T(mass), noise; dt=T(dt), corr_time=corr, ou=ou)
end

function _build_baoab_params(st::SimulationState{T};
                             gamma::Union{Nothing,AbstractVector{<:Real},Real}=nothing,
                             friction_rate::Union{Nothing,Real}=nothing,
                             tau::Union{Nothing,Real}=nothing,
                             temperature::Union{AbstractVector{<:Real},Real},
                             noise_corr_time::Union{Nothing,AbstractVector{<:Real},Real}=nothing,
                             ou_scales::Union{Nothing,AbstractVector{<:Real},Real}=nothing,
                             mass::Real=st.mass,
                             dt::Real=st.dt,
                             track_thermo::Bool=true) where {T<:AbstractFloat}
    vv = _build_vv_params(st; gamma=gamma, friction_rate=friction_rate, tau=tau,
                          temperature=temperature,
                          noise_corr_time=noise_corr_time,
                          ou_scales=ou_scales,
                          mass=mass, dt=dt)
    return BAOABParams{T}(vv.gamma, vv.mass, vv.noise_scale; dt=vv.dt, corr_time=vv.corr_time, ou=vv.ou,
                          track_thermo=track_thermo)
end

"""
    velocityverlet(st; gamma=nothing, friction_rate=nothing, tau=nothing, temperature,
                   noise_corr_time=nothing, ou_scales=nothing, mass=st.mass, dt=st.dt) -> VVSpec

Construct a GJF/Langevin velocity-Verlet spec with integrator-owned stochastic
buffers. Supply exactly one of `gamma`, `friction_rate` (uniform ``\\xi = \\gamma_i / m_i``),
or `tau` (``\\tau = 1 / \\xi``).
"""
function velocityverlet(st::SimulationState{T};
                        gamma::Union{Nothing,AbstractVector{<:Real},Real}=nothing,
                        friction_rate::Union{Nothing,Real}=nothing,
                        tau::Union{Nothing,Real}=nothing,
                        temperature::Union{AbstractVector{<:Real},Real},
                        noise_corr_time::Union{Nothing,AbstractVector{<:Real},Real}=nothing,
                        ou_scales::Union{Nothing,AbstractVector{<:Real},Real}=nothing,
                        mass::Real=st.mass,
                        dt::Real=st.dt) where {T<:AbstractFloat}
    return VVSpec(_build_vv_params(st; gamma=gamma, friction_rate=friction_rate, tau=tau,
                                   temperature=temperature,
                                   noise_corr_time=noise_corr_time,
                                   ou_scales=ou_scales,
                                   mass=mass, dt=dt))
end

"""
    baoab(st; gamma=nothing, friction_rate=nothing, tau=nothing, temperature,
          noise_corr_time=nothing, ou_scales=nothing, mass=st.mass, dt=st.dt,
          track_thermo=true) -> BAOABSpec

Construct a BAOAB Langevin spec with integrator-owned stochastic buffers.
Supply exactly one of `gamma`, `friction_rate` (uniform ``\\xi = \\gamma_i / m_i``),
or `tau` (``\\tau = 1 / \\xi``). Set `track_thermo=false` (or call [`baoab_fast`](@ref))
to omit per-step stochastic-thermodynamics `dU` and `dq` accumulation.
"""
function baoab(st::SimulationState{T};
               gamma::Union{Nothing,AbstractVector{<:Real},Real}=nothing,
               friction_rate::Union{Nothing,Real}=nothing,
               tau::Union{Nothing,Real}=nothing,
               temperature::Union{AbstractVector{<:Real},Real},
               noise_corr_time::Union{Nothing,AbstractVector{<:Real},Real}=nothing,
               ou_scales::Union{Nothing,AbstractVector{<:Real},Real}=nothing,
               mass::Real=st.mass,
               dt::Real=st.dt,
               track_thermo::Bool=true) where {T<:AbstractFloat}
    return BAOABSpec(_build_baoab_params(st; gamma=gamma, friction_rate=friction_rate, tau=tau,
                                         temperature=temperature,
                                         noise_corr_time=noise_corr_time,
                                         ou_scales=ou_scales,
                                         mass=mass, dt=dt,
                                         track_thermo=track_thermo))
end

"""
    baoab_fast(st; gamma=nothing, friction_rate=nothing, tau=nothing, temperature,
               noise_corr_time=nothing, ou_scales=nothing, mass=st.mass, dt=st.dt) -> BAOABSpec

Copy of [`baoab`](@ref) with per-step stochastic-thermodynamics `dU` and `dq`
accumulation disabled (`track_thermo=false`), producing identical Langevin
trajectories without per-atom `dU`/`dq` global memory read-modify-writes.
"""
function baoab_fast(st::SimulationState{T};
                    gamma::Union{Nothing,AbstractVector{<:Real},Real}=nothing,
                    friction_rate::Union{Nothing,Real}=nothing,
                    tau::Union{Nothing,Real}=nothing,
                    temperature::Union{AbstractVector{<:Real},Real},
                    noise_corr_time::Union{Nothing,AbstractVector{<:Real},Real}=nothing,
                    ou_scales::Union{Nothing,AbstractVector{<:Real},Real}=nothing,
                    mass::Real=st.mass,
                    dt::Real=st.dt) where {T<:AbstractFloat}
    return baoab(st; gamma=gamma, friction_rate=friction_rate, tau=tau,
                 temperature=temperature,
                 noise_corr_time=noise_corr_time,
                 ou_scales=ou_scales,
                 mass=mass, dt=dt,
                 track_thermo=false)
end

"""
    baoa(st; gamma=nothing, friction_rate=nothing, tau=nothing, temperature,
         noise_corr_time=nothing, ou_scales=nothing, mass=st.mass, dt=st.dt) -> BAOASpec

BAOA variant of [`baoab`](@ref) without the final B kick.
"""
function baoa(st::SimulationState{T};
              gamma::Union{Nothing,AbstractVector{<:Real},Real}=nothing,
              friction_rate::Union{Nothing,Real}=nothing,
              tau::Union{Nothing,Real}=nothing,
              temperature::Union{AbstractVector{<:Real},Real},
              noise_corr_time::Union{Nothing,AbstractVector{<:Real},Real}=nothing,
              ou_scales::Union{Nothing,AbstractVector{<:Real},Real}=nothing,
              mass::Real=st.mass,
              dt::Real=st.dt) where {T<:AbstractFloat}
    return BAOASpec(_build_baoab_params(st; gamma=gamma, friction_rate=friction_rate, tau=tau,
                                        temperature=temperature,
                                        noise_corr_time=noise_corr_time,
                                        ou_scales=ou_scales,
                                        mass=mass, dt=dt))
end

"""
    gsm(st; gamma=nothing, friction_rate=nothing, tau=nothing, temperature,
        noise_corr_time=nothing, ou_scales=nothing, mass=st.mass, dt=st.dt) -> GSMSpec

Construct a GSM spec.
"""
function gsm(st::SimulationState{T};
             gamma::Union{Nothing,AbstractVector{<:Real},Real}=nothing,
             friction_rate::Union{Nothing,Real}=nothing,
             tau::Union{Nothing,Real}=nothing,
             temperature::Union{AbstractVector{<:Real},Real},
             noise_corr_time::Union{Nothing,AbstractVector{<:Real},Real}=nothing,
             ou_scales::Union{Nothing,AbstractVector{<:Real},Real}=nothing,
             mass::Real=st.mass,
             dt::Real=st.dt) where {T<:AbstractFloat}
    return GSMSpec(_build_baoab_params(st; gamma=gamma, friction_rate=friction_rate, tau=tau,
                                       temperature=temperature,
                                       noise_corr_time=noise_corr_time,
                                       ou_scales=ou_scales,
                                       mass=mass, dt=dt))
end
