# ------------------------------------------------------------------
# Workflow pressure control (GPU-resident via DeviceEngine + host fallback)
# ------------------------------------------------------------------

"""
    Barostat

Abstract global pressure-control descriptor, passed as
`Integrator(...; barostat=...)`.
"""
abstract type Barostat end

"""
    StochasticCellRescaling(; pressure, kT, compressibility, tau, interval=10,
                            seed=0x50524553, mode=:isotropic, scale=:atoms)

Isotropic stochastic cell rescaling (Bernetti & Bussi 2020) applied every
`interval` steps over the elapsed MD time. Units: `pressure` E/L³, `kT` E,
`compressibility` L³/E, `tau` time. Positions follow the cell (rigid waters and
constraint clusters are translated rigidly by molecular COM); velocities are
not scaled.

Runs GPU-resident via `SimulationCore.attach_pressure_control!` (`DeviceCRescale`)
whenever `interval >= 2` and the state/integrator is device-barostat eligible
(supporting `NVE`, `CSVR`, `NoseHooverChain`, `VelocityVerlet`, `BAOAB`,
`BAOABFast`, and `GSM`), with automatic host fallback otherwise (e.g., `interval == 1`).
"""
@kwdef struct StochasticCellRescaling <: Barostat
    pressure
    kT
    compressibility
    tau
    interval::Int = 10
    seed = 0x50524553
    mode::Symbol = :isotropic
    scale::Symbol = :atoms
end

StochasticCellRescaling(pressure, kT, compressibility, tau, interval::Int, seed, mode::Symbol) =
    StochasticCellRescaling(pressure, kT, compressibility, tau, interval, seed, mode, :atoms)

"""
    MonteCarloBarostat(; pressure, kT, interval=25, log_volume_step=0.01,
                       seed=0x4d434231, scale=:atoms, tune=false,
                       mode=:isotropic, max_dV_frac=nothing)

Monte Carlo barostat attempted every `interval` steps. Runs GPU-resident via
`SimulationCore.attach_pressure_control!` (`MonteCarloBarostatSpec`) with
zero-sync `step_many!` super-batches whenever eligible, supporting:

- `mode = :isotropic` (uniform scaling of `Lx, Ly, Lz`), `:semiisotropic`
  (alternating `xy` and `z` moves; `pressure` may be a scalar or `(P_xy, P_z)`),
  or `:z` / `:z_only` (scaling `Lz` at fixed cross-section `Lx * Ly`),
- `scale = :atoms` or `:molecules` (rigid COM translation of rigid waters,
  constraint clusters, and bonded molecules),
- `tune = true` (adaptive volume step-size tuning),
- `NVE`, `CSVR`, `NoseHooverChain`, `VelocityVerlet`, `BAOAB`, `BAOABFast`, and `GSM`.
"""
@kwdef struct MonteCarloBarostat <: Barostat
    pressure
    kT
    interval::Int = 25
    log_volume_step = 0.01
    seed = 0x4d434231
    scale::Symbol = :atoms
    tune::Bool = false
    mode::Symbol = :isotropic
    max_dV_frac = nothing
end

MonteCarloBarostat(pressure, kT, interval::Int, log_volume_step, seed, scale::Symbol, tune::Bool) =
    MonteCarloBarostat(pressure, kT, interval, log_volume_step, seed, scale, tune, :isotropic, nothing)

mutable struct BarostatContext{C}
    control::C
    interval::Int
    last_time::Float64
    device_attached::Bool
end

function _barostat_group_indices(sim, ref)
    group = ref isa Symbol ? only(g for g in sim.groups if g.name === ref) : ref
    return _selection_indices(sim.system, group.selection)
end

function _barostat_covers_all(sim, methods)
    covered = falses(length(sim.system))
    for m in methods
        for idx in _barostat_group_indices(sim, m.group)
            covered[idx] = true
        end
    end
    return all(covered)
end

function _normalize_barostat_mode(b::StochasticCellRescaling)
    b.mode in (:isotropic, :semiisotropic, :anisotropic, :triclinic) ||
        throw(ArgumentError("StochasticCellRescaling mode must be :isotropic, :semiisotropic, :anisotropic, or :triclinic; got :$(b.mode)."))
    b.scale in (:atoms, :molecules) ||
        throw(ArgumentError("StochasticCellRescaling scale must be :atoms or :molecules; got :$(b.scale)."))
    return b.mode
end

function _normalize_barostat_mode(b::MonteCarloBarostat)
    m = b.mode === :z_only ? :z : b.mode
    m in (:isotropic, :semiisotropic, :z, :anisotropic, :triclinic) ||
        throw(ArgumentError("MonteCarloBarostat mode must be :isotropic, :semiisotropic, :z (:z_only), :anisotropic, or :triclinic; got :$(b.mode)."))
    b.scale in (:atoms, :molecules) ||
        throw(ArgumentError("MonteCarloBarostat scale must be :atoms or :molecules; got :$(b.scale)."))
    return m
end

function _validate_barostat_dynamics(sim, b::Barostat)
    integ = sim.integrator
    name = nameof(typeof(b))
    b.interval >= 1 || throw(ArgumentError("$(name) interval must be ≥ 1."))
    length(sim.system.box) == 3 || throw(ArgumentError("$(name) supports 3D periodic systems only."))
    _normalize_barostat_mode(b)

    methods = _method_list(integ.methods)
    isempty(methods) && throw(ArgumentError("$(name) requires at least one integrator method."))
    scheme = _normalize_scheme(integ.scheme, methods)
    kT_rtol = _workflow_state_dtype(sim) === Float32 ? 1e-6 : 1e-12

    if all(m -> m isa ConstantVolume, methods)
        scheme isa VelocityVerlet ||
            throw(ArgumentError("$(name) with ConstantVolume requires VelocityVerlet stepping."))
        thermos = [m.thermostat for m in methods]
        if all(isnothing, thermos)
            return nothing   # microcanonical NVE + barostat (user supplies barostat kT)
        end
        all(t -> t !== nothing, thermos) ||
            throw(ArgumentError("$(name) does not support partial-system thermostatting (every group must be thermostatted)."))
        _barostat_covers_all(sim, methods) ||
            throw(ArgumentError("$(name) requires the thermostat(s) to cover all particles (partial-system pressure control is not supported)."))
        for t in thermos
            isapprox(Float64(t.kT), Float64(b.kT); rtol=kT_rtol) ||
                throw(ArgumentError("$(name) kT=$(b.kT) must equal the thermostat kT=$(t.kT)."))
        end
        return nothing
    elseif all(m -> m isa Langevin, methods)
        scheme isa Union{VelocityVerlet,BAOAB,GSM} ||
            throw(ArgumentError("$(name) supports VelocityVerlet, BAOAB, BAOABFast, and GSM Langevin schemes; got $(nameof(typeof(scheme)))."))
        _barostat_covers_all(sim, methods) ||
            throw(ArgumentError("$(name) requires the Langevin method(s) to cover all particles (partial-system pressure control is not supported)."))
        for m in methods
            fval = m.friction_rate !== nothing ? m.friction_rate : m.gamma
            (m.kT isa Real && fval isa Real) ||
                throw(ArgumentError("$(name) requires scalar Langevin friction/friction_rate and bath temperature."))
            gamma_ok = scheme isa VelocityVerlet ? (fval >= 0) : (fval > 0)
            gamma_ok || throw(ArgumentError("$(name) requires a valid positive Langevin friction."))
            isapprox(Float64(m.kT), Float64(b.kT); rtol=kT_rtol) ||
                throw(ArgumentError("$(name) kT=$(b.kT) must equal the Langevin bath kT=$(m.kT)."))
        end
        return nothing
    else
        throw(ArgumentError("$(name) requires inertial MD (NVE, CSVR, NoseHooverChain) or Langevin (VelocityVerlet, BAOAB, BAOABFast, GSM) methods; got $(join(string.(nameof.(typeof.(methods))), ", "))."))
    end
end

function _mc_step_frac(b::MonteCarloBarostat)
    return b.max_dV_frac === nothing ? Float64(b.log_volume_step) : Float64(b.max_dV_frac)
end

function _build_barostat_control(sim, b::StochasticCellRescaling)
    mode = _normalize_barostat_mode(b)
    return SimulationCore.StochasticCellRescalingState(sim.state; pressure=b.pressure, kT=b.kT,
        compressibility=b.compressibility, tau=b.tau, seed=b.seed, mode=mode)
end

function _build_barostat_control(sim, b::MonteCarloBarostat)
    mode = _normalize_barostat_mode(b)
    st = sim.state
    frac = _mc_step_frac(b)
    # Device-resident MonteCarloBarostatSpec handles :isotropic, :semiisotropic, :z,
    # :atoms and :molecules on both :ell and :cluster. Fall back to host
    # MonteCarloVolumeMove only for legacy host-only configurations (e.g. collision
    # counting or log_volume_step >= 0.5 with isotropic atom scaling).
    use_host_only = (st.coll_enabled || (b.max_dV_frac === nothing && frac >= 0.5)) &&
                    mode === :isotropic && b.scale === :atoms
    if use_host_only
        return SimulationCore.MonteCarloVolumeMove(st; pressure=b.pressure, kT=b.kT,
            log_volume_step=b.log_volume_step, seed=b.seed, tune_batches=(b.tune ? 10 : 0))
    end
    return SimulationCore.MonteCarloBarostatSpec(st;
        pressure=b.pressure,
        kT=b.kT,
        frequency=b.interval,
        mode=mode,
        scale=b.scale,
        seed=b.seed,
        max_dV_frac=frac,
        tune=b.tune)
end

function _try_attach_device_barostat!(st::SimulationState, spec, control, interval::Int)
    spec === nothing && return false
    if control isa SimulationCore.MonteCarloVolumeMove
        return false
    elseif control isa SimulationCore.StochasticCellRescalingState && interval < 2
        return false
    end
    # An untouched identity tag (`last_reorder_step < 0`) can safely be cleared so
    # subsequent NPT steps never trigger spatial reordering.
    if st.tag !== nothing && st.last_reorder_step < 0
        st.tag = nothing
    end
    SimulationCore.attach_pressure_control!(st, control; interval=interval)
    if DeviceEngine.engine_supported(st, spec)
        return true
    end
    SimulationCore.detach_pressure_control!(st)
    return false
end

function _prepare_barostat!(sim)
    b = sim.integrator === nothing ? nothing : sim.integrator.barostat
    if b === nothing
        if sim.state !== nothing && sim.state.pressure_control !== nothing
            SimulationCore.detach_pressure_control!(sim.state)
        end
        pop!(sim.metadata, :barostat_context, nothing)
        pop!(sim.metadata, :barostat_descriptor, nothing)
        return nothing
    end
    b isa Barostat || throw(ArgumentError("Integrator barostat must be a Barostat; got $(typeof(b))."))
    sim.state === nothing && throw(ArgumentError("Barostats require a built simulation state."))
    _validate_barostat_dynamics(sim, b)

    st = sim.state::SimulationState
    spec = sim.lowlevel_integrator
    old = get(sim.metadata, :barostat_context, nothing)
    if old !== nothing && get(sim.metadata, :barostat_descriptor, nothing) === b
        # Re-verify device attachment in case the integrator changed while keeping `b`.
        if old.device_attached
            if st.pressure_control === nothing || st.pressure_control.control !== old.control ||
               (spec !== nothing && !DeviceEngine.engine_supported(st, spec))
                SimulationCore.detach_pressure_control!(st)
                old.device_attached = _try_attach_device_barostat!(st, spec, old.control, b.interval)
                if !old.device_attached && old.control isa SimulationCore.MonteCarloBarostatSpec
                    throw(ArgumentError("MonteCarloBarostat cannot run on this state/integrator: " *
                        something(DeviceEngine.engine_unsupported_reason(st, spec), "unsupported configuration")))
                end
            end
        elseif spec !== nothing && !(old.control isa SimulationCore.MonteCarloVolumeMove)
            old.device_attached = _try_attach_device_barostat!(st, spec, old.control, b.interval)
        end
        return nothing       # keep RNG stream and counters across repeated prepare!
    end

    if st.pressure_control !== nothing
        SimulationCore.detach_pressure_control!(st)
    end
    if st.tag !== nothing && st.last_reorder_step < 0
        st.tag = nothing
    end
    control = _build_barostat_control(sim, b)
    attached = _try_attach_device_barostat!(st, spec, control, b.interval)
    if !attached && control isa SimulationCore.MonteCarloBarostatSpec
        if b.mode === :isotropic && b.scale === :atoms
            control = SimulationCore.MonteCarloVolumeMove(st; pressure=b.pressure, kT=b.kT,
                log_volume_step=b.log_volume_step, seed=b.seed, tune_batches=(b.tune ? 10 : 0))
        else
            reason = spec === nothing ? "integrator is not prepared" :
                something(DeviceEngine.engine_unsupported_reason(st, spec), "unsupported configuration")
            throw(ArgumentError("MonteCarloBarostat (mode=:$(b.mode), scale=:$(b.scale)) requires GPU-resident device barostat support: $(reason)."))
        end
    end
    sim.metadata[:barostat_descriptor] = b
    sim.metadata[:barostat_context] = BarostatContext(control, b.interval, _workflow_time(sim), attached)
    return nothing
end

_barostat_event!(sim, st) = _barostat_event!(sim, st, get(sim.metadata, :barostat_context, nothing))
_barostat_event!(sim, st, ::Nothing) = nothing

function _barostat_event!(sim, st, ctx::BarostatContext{<:SimulationCore.MonteCarloBarostatSpec})
    return nothing   # executed on GPU inside DeviceEngine
end

function _barostat_event!(sim, st, ctx::BarostatContext{<:SimulationCore.MonteCarloVolumeMove})
    ctx.device_attached && return nothing
    st.step % ctx.interval == 0 || return nothing
    SimulationCore.monte_carlo_volume_move!(st, ctx.control)
    ctx.last_time = _workflow_time(sim)
    return nothing
end

function _barostat_event!(sim, st, ctx::BarostatContext{<:SimulationCore.StochasticCellRescalingState})
    ctx.device_attached && return nothing
    st.step % ctx.interval == 0 || return nothing
    t = _workflow_time(sim)
    SimulationCore.stochastic_cell_rescale!(st, ctx.control, t - ctx.last_time; compute_energy=true)
    ctx.last_time = t
    return nothing
end

"""
    barostat_diagnostics(sim) -> NamedTuple

Current volume and pressure-control counters (synchronizing any device-resident
barostat state first). Monte Carlo: `volume`, `attempts`, `acceptance`,
`log_volume_step`, `rejected_invalid`, `volume_change`, `energy_change`,
`pv_work` (plus `dV_max_xy`, `dV_max_z`, `mode`, `scale`, and axis counters on
GPU-resident MC). C-rescale: `volume`, `events`, `volume_change`, `last_pressure`.
"""
function barostat_diagnostics(sim)
    ctx = get(sim.metadata, :barostat_context, nothing)
    ctx === nothing && throw(ArgumentError("No barostat is active."))
    st = sim.state
    SimulationCore._engine_boundary!(st.engine, st)
    c = ctx.control
    V = SimulationCore.cell_volume(st)
    if c isa SimulationCore.MonteCarloBarostatSpec
        step_frac = V > 0 ? (c.dV_max_xy / V) : c.max_dV_frac
        return (volume=V, attempts=c.attempts, acceptance=SimulationCore.acceptance_ratio(c),
                log_volume_step=step_frac, dV_max_xy=c.dV_max_xy, dV_max_z=c.dV_max_z,
                rejected_invalid=c.rejected_domain, volume_change=c.volume_change,
                energy_change=c.energy_change, pv_work=c.pv_work,
                mode=c.mode, scale=c.scale,
                attempts_xy=c.attempts_xy, accepts_xy=c.accepts_xy,
                attempts_z=c.attempts_z, accepts_z=c.accepts_z)
    elseif c isa SimulationCore.MonteCarloVolumeMove
        return (volume=V, attempts=c.attempts, acceptance=SimulationCore.acceptance_ratio(c),
                log_volume_step=c.log_volume_step, rejected_invalid=c.rejected_domain,
                volume_change=c.volume_change, energy_change=c.energy_change, pv_work=c.pv_work)
    end
    return (volume=V, events=c.events, volume_change=c.volume_change, last_pressure=c.last_pressure)
end

"""
    barostat_state_record(sim) -> Vector{Float64}

Restart record of the active barostat (written to GSD frames as
`log/barostat/state` by `GSDWriter`): the pressure-control counters plus the
time of the last event.
"""
function barostat_state_record(sim)
    ctx = get(sim.metadata, :barostat_context, nothing)
    ctx === nothing && throw(ArgumentError("No barostat is active."))
    st = sim.state
    SimulationCore._engine_boundary!(st.engine, st)
    t = ctx.device_attached ? _workflow_time(sim) : ctx.last_time
    return vcat(SimulationCore.pressure_control_record(ctx.control), t)
end

"""
    restore_barostat!(sim, record) -> sim

Continue a barostat stream from a [`barostat_state_record`](@ref), e.g.
`read_gsd_log(path, "log/barostat/state")` of the restart frame. Call after
`prepare!` with the same barostat descriptor (the seed is checked).
"""
function restore_barostat!(sim, record::AbstractVector{<:Real})
    sim.prepared || prepare!(sim)
    ctx = get(sim.metadata, :barostat_context, nothing)
    ctx === nothing && throw(ArgumentError("No barostat is active."))
    st = sim.state
    if st !== nothing && st.engine !== nothing
        SimulationCore._drop_engine!(st.engine, st)
    end
    SimulationCore.restore_pressure_control!(ctx.control, @view record[1:end-1])
    ctx.last_time = Float64(record[end])
    if st !== nothing && ctx.device_attached
        SimulationCore.invalidate_forces!(st)
    end
    return sim
end
