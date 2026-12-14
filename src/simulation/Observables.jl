# -----------------------------------------------------------------------------
# Observables and thermostat metadata
# -----------------------------------------------------------------------------

"""
    thermostatted_particle_mask(st, spec)

Return a mask of particles thermostatted by `spec`. `nothing` means all
particles are currently thermostatted. Only `FREEZE_HOLD` particles are
excluded; `FREEZE_SPRING` particles remain mobile.
"""
function thermostatted_particle_mask(st::SimulationState,
                                     spec::IntegratorSpec)
    if st.freeze_mask === nothing || st.freeze_mode != FREEZE_HOLD
        return nothing
    end
    return ifelse.(st.freeze_mask .== UInt8(0), UInt8(1), UInt8(0))
end

function thermostatted_particle_mask(st::SimulationState,
                                     spec::NHCSpec)
    ws = spec.workspace
    active = ifelse.(ws.particle_bath_id .> Int32(0), UInt8(1), UInt8(0))
    if st.freeze_mask === nothing || st.freeze_mode != FREEZE_HOLD
        return active
    end
    return ifelse.((ws.particle_bath_id .> Int32(0)) .& (st.freeze_mask .== UInt8(0)), UInt8(1), UInt8(0))
end

function thermostatted_particle_mask(st::SimulationState,
                                     spec::CSVRSpec)
    ws = spec.workspace
    active = ifelse.(ws.particle_bath_id .> Int32(0), UInt8(1), UInt8(0))
    if st.freeze_mask === nothing || st.freeze_mode != FREEZE_HOLD
        return active
    end
    return ifelse.((ws.particle_bath_id .> Int32(0)) .& (st.freeze_mask .== UInt8(0)), UInt8(1), UInt8(0))
end

function _constrained_dof_in_mask(st::SimulationState, mask)
    (st.rigid_water === nothing && st.constraint_clusters === nothing) && return 0
    if mask === nothing
        return (st.rigid_water === nothing ? 0 : 3 * length(st.rigid_water.workspace.atoms)) +
               (st.constraint_clusters === nothing ? 0 : st.constraint_clusters.workspace.n_constraints)
    end
    m = Array(mask)
    nc = 0
    if st.rigid_water !== nothing
        for (o, _, _) in Array(st.rigid_water.workspace.atoms)
            m[o] != UInt8(0) && (nc += 3)
        end
    end
    if st.constraint_clusters !== nothing
        ws = st.constraint_clusters.workspace
        for sc in ConstraintClusters.star_cluster_members(ws)
            m[sc.c] != UInt8(0) && (nc += Int(sc.k))
        end
        for gc in ConstraintClusters.general_cluster_members(ws)
            m[gc.atoms[1]] != UInt8(0) && (nc += length(gc.e1))
        end
    end
    return nc
end

"""
    thermostatted_dof(st, spec) -> Int

Return the physical degrees of freedom acted on by the thermostat, subtracting
`FREEZE_HOLD`, rigid-water, and constraint-cluster DOFs.
"""
function thermostatted_dof(st::SimulationState,
                           spec::IntegratorSpec)
    D = _is_3d(st) ? 3 : 2
    mask = thermostatted_particle_mask(st, spec)
    ntherm = mask === nothing ? length(st.rx) : Int(CUDA.sum(Int32.(mask)))
    nc = _constrained_dof_in_mask(st, mask)
    return max(0, D * ntherm - nc)
end

function thermostatted_dof(st::SimulationState,
                           spec::NHCSpec)
    D = _is_3d(st) ? 3 : 2
    mask = thermostatted_particle_mask(st, spec)
    ntherm = Int(CUDA.sum(Int32.(mask)))
    nc = _constrained_dof_in_mask(st, mask)
    return max(0, D * ntherm - nc)
end

function thermostatted_dof(st::SimulationState,
                           spec::CSVRSpec)
    D = _is_3d(st) ? 3 : 2
    mask = thermostatted_particle_mask(st, spec)
    ntherm = Int(CUDA.sum(Int32.(mask)))
    nc = _constrained_dof_in_mask(st, mask)
    return max(0, D * ntherm - nc)
end

thermostatted_dof(st::SimulationState, spec::NVESpec) = 0

collect_integrator_observables(spec::NVESpec, st::SimulationState) =
    (thermostat_kind=:none,)

function collect_integrator_observables(spec::NHCSpec{T},
                                        st::SimulationState{T}) where {T<:AbstractFloat}
    p = spec.params
    ws = spec.workspace
    _nhc_update_dof_per_bath!(spec, st)
    Ekin_total = isempty(st.Ekin) ? 0.0 : CUDA.mapreduce(Float64, +, st.Ekin)
    Epot_total = isempty(st.Epot) ? 0.0 : CUDA.mapreduce(Float64, +, st.Epot)
    dof_b = Array(ws.dof_per_bath_f64)
    K_b = Array(ws.kinetic_total_f64)
    target_b = Float64.(p.target_temperature)
    tau_b = Float64.(p.tau)
    scale_b = Array(ws.last_velocity_scale_f64)
    total_dof = sum(dof_b)

    weighted_target = 0.0
    weighted_error = 0.0
    if total_dof > 0.0
        weighted_target = sum(target_b .* dof_b) / total_dof
        @inbounds for b in eachindex(target_b)
            dof = dof_b[b]
            if dof > 0.0
                Tinst = 2.0 * K_b[b] / dof
                weighted_error += (Tinst - target_b[b]) * dof
            end
        end
        weighted_error /= total_dof
    end

    thermostat_kin = sum(Array(ws.thermostat_kinetic_f64))
    thermostat_pot = sum(Array(ws.thermostat_potential_f64))
    if total_dof > 0.0
        acc = 0.0
        @inbounds for b in eachindex(scale_b)
            if dof_b[b] > 0.0
                acc += log(max(scale_b[b], eps(Float64))) * dof_b[b]
            end
        end
        stage_scale = exp(acc / total_dof)
    else
        stage_scale = 1.0
    end

    ext_h = Epot_total + Ekin_total + thermostat_kin + thermostat_pot
    return (thermostat_kind=:nhc,
            target_temperature=weighted_target,
            thermostat_timescale=(isempty(tau_b) ? 0.0 : sum(tau_b) / length(tau_b)),
            chain_length=p.chain_length,
            chain_substeps=p.substeps,
            nhc_propagator=_nhc_propagator_name(p.propagator),
            nhc_num_baths=length(target_b),
            nhc_dof_total=total_dof,
            physical_kinetic=Ekin_total,
            thermostat_kinetic=thermostat_kin,
            thermostat_potential=thermostat_pot,
            extended_hamiltonian=ext_h,
            thermostat_temperature_error=weighted_error,
            nhc_velocity_scale=stage_scale)
end

_ensure_csvr_report_sample!(engine,st,spec)=nothing

function collect_integrator_observables(spec::CSVRSpec{T},
                                        st::SimulationState{T}) where {T<:AbstractFloat}
    _ensure_csvr_report_sample!(st.engine,st,spec)
    p = spec.params
    ws = spec.workspace
    _csvr_update_dof_per_bath!(spec, st)
    _ensure_csvr_kinetic_initialized!(spec, st)
    Ekin_total = isempty(st.Ekin) ? 0.0 : CUDA.mapreduce(Float64, +, st.Ekin)
    Epot_total = isempty(st.Epot) ? 0.0 : CUDA.mapreduce(Float64, +, st.Epot)
    dof_b = Float64.(Array(ws.dof_per_bath))
    K_b = Float64.(Array(ws.kinetic_total_per_bath))
    target_b = Float64.(p.target_temperature)
    tau_b = Float64.(p.tau)
    scale_b = Float64.(Array(ws.last_velocity_scale_per_bath))
    total_dof = sum(dof_b)

    weighted_target = 0.0
    weighted_error = 0.0
    if total_dof > 0.0
        weighted_target = sum(target_b .* dof_b) / total_dof
        @inbounds for b in eachindex(target_b)
            dof = dof_b[b]
            if dof > 0.0
                Tinst = 2.0 * K_b[b] / dof
                weighted_error += (Tinst - target_b[b]) * dof
            end
        end
        weighted_error /= total_dof
    end

    thermostat_energy = sum(Array(ws.cumulative_energy_exchange_f64))
    if total_dof > 0.0
        acc = 0.0
        @inbounds for b in eachindex(scale_b)
            if dof_b[b] > 0.0
                acc += log(max(scale_b[b], eps(Float64))) * dof_b[b]
            end
        end
        stage_scale = exp(acc / total_dof)
    else
        stage_scale = 1.0
    end

    ext_h = Epot_total + Ekin_total + thermostat_energy
    return (thermostat_kind=:csvr,
            target_temperature=weighted_target,
            thermostat_timescale=(isempty(tau_b) ? 0.0 : sum(tau_b) / length(tau_b)),
            csvr_num_baths=length(target_b),
            csvr_dof_total=total_dof,
            physical_kinetic=Ekin_total,
            thermostat_energy=thermostat_energy,
            extended_hamiltonian=ext_h,
            thermostat_temperature_error=weighted_error,
            csvr_velocity_scale=stage_scale)
end

@inline _langevin_bath_heat_sign(::VVSpec) = 1
@inline _langevin_bath_heat_sign(::Union{BAOABSpec,BAOASpec,GSMSpec}) = -1

@inline function _langevin_entropy_term(dq::Tf, g::T, s::T, dt64::Float64) where {Tf<:AbstractFloat,T<:AbstractFloat}
    g64 = Float64(g)
    s64 = Float64(s)
    return (g64 > 0.0 && s64 > 0.0) ? Float64(dq) * ((2.0 * g64 * dt64) / (s64 * s64)) : 0.0
end

function _bath_entropy_per_bath(heat_b::AbstractVector{Float64},
                                target_b::AbstractVector{Float64})
    entropy_b = similar(heat_b, Float64)
    @inbounds for b in eachindex(heat_b)
        Tb = target_b[b]
        entropy_b[b] = Tb > 0.0 ? heat_b[b] / Tb : 0.0
    end
    return entropy_b
end

function _collect_bath_observables(spec::Union{VVSpec{T},BAOABSpec{T},BAOASpec{T},GSMSpec{T}},
                                   st::SimulationState{T}) where {T<:AbstractFloat}
    dt64 = Float64(spec.params.dt)
    sgn = Float64(_langevin_bath_heat_sign(spec))
    if isempty(st.dq)
        return (bath_heat_total=0.0, bath_entropy_total=0.0)
    end
    heat_total = sgn * CUDA.mapreduce(Float64, +, st.dq) * dt64
    entropy_total = sgn * CUDA.mapreduce((d, g, s) -> _langevin_entropy_term(d, g, s, dt64), +,
                                         st.dq, spec.params.gamma, spec.params.noise_scale) * dt64
    return (bath_heat_total=heat_total,
            bath_entropy_total=entropy_total)
end

function _collect_bath_observables(spec::NHCSpec{T},
                                   st::SimulationState{T}) where {T<:AbstractFloat}
    heat_b = Array(spec.workspace.cumulative_energy_exchange_f64)
    temp_b = Float64.(spec.params.target_temperature)
    entropy_b = _bath_entropy_per_bath(heat_b, temp_b)
    return (bath_heat_total=sum(heat_b),
            bath_entropy_total=sum(entropy_b),
            bath_heat_per_bath=heat_b,
            bath_entropy_per_bath=entropy_b,
            bath_temperature_per_bath=temp_b)
end

function _collect_bath_observables(spec::CSVRSpec{T},
                                   st::SimulationState{T}) where {T<:AbstractFloat}
    heat_b = Array(spec.workspace.cumulative_energy_exchange_f64)
    temp_b = Float64.(spec.params.target_temperature)
    entropy_b = _bath_entropy_per_bath(heat_b, temp_b)
    return (bath_heat_total=sum(heat_b),
            bath_entropy_total=sum(entropy_b),
            bath_heat_per_bath=heat_b,
            bath_entropy_per_bath=entropy_b,
            bath_temperature_per_bath=temp_b)
end

_collect_bath_observables(spec::IntegratorSpec, st::SimulationState) = NamedTuple()

function _reset_particle_exchange_buffers!(st::SimulationState{T,Tf}) where {T<:AbstractFloat,Tf<:AbstractFloat}
    fill!(st.dq, zero(Tf))
    fill!(st.dU, zero(Tf))
    return nothing
end

"""
    reset_bath_exchange_accumulators!(st, spec)

Reset the accumulators used for bath heat and entropy diagnostics. This leaves
positions, velocities, and thermostat internal state untouched.
"""
function reset_bath_exchange_accumulators!(st::SimulationState{T},
                                           spec::IntegratorSpec{T}) where {T<:AbstractFloat}
    return _reset_particle_exchange_buffers!(st)
end

function reset_bath_exchange_accumulators!(st::SimulationState{T},
                                           spec::NHCSpec{T}) where {T<:AbstractFloat}
    fill!(spec.workspace.cumulative_energy_exchange_per_bath, zero(T))
    fill!(spec.workspace.cumulative_energy_exchange_f64, 0.0)
    return _reset_particle_exchange_buffers!(st)
end

function reset_bath_exchange_accumulators!(st::SimulationState{T},
                                           spec::CSVRSpec{T}) where {T<:AbstractFloat}
    fill!(spec.workspace.cumulative_energy_exchange_per_bath, zero(T))
    fill!(spec.workspace.cumulative_energy_exchange_f64, 0.0)
    return _reset_particle_exchange_buffers!(st)
end

"""
    _ensure_sample_buffers!(st, spec)

Bring lazily-maintained observable buffers up to date before sampling. The
deterministic NVE hot loop does not touch `st.Ekin`; refresh it from the
velocities here instead of paying for it every timestep.
"""
_ensure_sample_buffers!(st::SimulationState, spec::IntegratorSpec) = nothing

_ensure_sample_buffers!(st::SimulationState{T}, spec::NVESpec{T}) where {T<:AbstractFloat} =
    _refresh_kinetic_buffer!(st)

function _ensure_sample_buffers!(st::SimulationState{T}, spec::BAOABSpec{T}) where {T<:AbstractFloat}
    (st.rigid_water === nothing && st.constraint_clusters === nothing) || _refresh_kinetic_buffer!(st)
    return nothing
end

"""
    collect_step_observables(st, spec) -> NamedTuple

Collect universal diagnostics, integrator-specific diagnostics, and bath heat /
entropy totals accumulated since the last reset of the relevant buffers.
Refreshes stale energies/virials when `!st.energy_valid` and accumulates totals
in `Float64`.
"""
function collect_step_observables(st::SimulationState{T},
                                  spec::IntegratorSpec{T}) where {T<:AbstractFloat}
    _engine_boundary!(st.engine, st)
    if !st.energy_valid || st.rigid_water !== nothing || st.constraint_clusters !== nothing
        evaluate_configuration!(st, EvaluationRequest(virial=true))
    end
    _ensure_sample_buffers!(st, spec)
    Epot_total = isempty(st.Epot) ? 0.0 : CUDA.mapreduce(Float64, +, st.Epot)
    Ekin_total = isempty(st.Ekin) ? 0.0 : CUDA.mapreduce(Float64, +, st.Ekin)
    virial_total = (isempty(st.virial) ? 0.0 : CUDA.mapreduce(Float64, +, st.virial)) +
                   Float64(global_virial_trace(st)) + Float64(constraint_virial_trace(st))
    dq_total = isempty(st.dq) ? 0.0 : CUDA.mapreduce(Float64, +, st.dq)
    dU_total = isempty(st.dU) ? 0.0 : CUDA.mapreduce(Float64, +, st.dU)

    base = (step=st.step,
            integrator=integrator_name(spec),
            Epot_total=Epot_total,
            Ekin_total=Ekin_total,
            Etot=Epot_total + Ekin_total,
            virial_total=virial_total,
            dq_total=dq_total,
            dU_total=dU_total,
            Qtot=dq_total,
            thermostatted_dof=thermostatted_dof(st, spec))

    return merge(base,
                 collect_integrator_observables(spec, st),
                 _collect_bath_observables(spec, st))
end
