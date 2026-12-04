"""
    ThermodynamicObservable(group; name=:thermo)

Compute thermodynamic quantities for a workflow group.
"""
@kwdef struct ThermodynamicObservable <: Observable
    group
    name::Symbol = :thermo
end
ThermodynamicObservable(group; name::Symbol=:thermo) = ThermodynamicObservable(group=group, name=name)

"""
    BathExchangeObservable(; name=:bath)

Compute bath heat and entropy-exchange diagnostics.
"""
@kwdef struct BathExchangeObservable <: Observable
    name::Symbol = :bath
end

"""
    VirialObservable(group; name=:virial)

Compute scalar virial diagnostics for a workflow group.
"""
@kwdef struct VirialObservable <: Observable
    group
    name::Symbol = :virial
end
VirialObservable(group; name::Symbol=:virial) = VirialObservable(group=group, name=name)

observable_default_fields(::ThermodynamicObservable) = (
    :temperature,
    :kinetic_energy,
    :potential_energy,
    :total_energy,
    :virial,
)
observable_default_fields(::BathExchangeObservable) = (
    :heat,
    :entropy,
    :entropy_production_rate,
    :temperature_error,
    :extended_hamiltonian,
)
observable_default_fields(::VirialObservable) = (:virial,)

_observable_field_requires_energy(::ThermodynamicObservable, field::Symbol) =
    !(field in (:temperature, :kinetic_energy, :kinetic_energy_accumulated))
_observable_field_requires_energy(::VirialObservable, ::Symbol) = true
_observable_field_requires_energy(::BathExchangeObservable, field::Symbol) =
    field === :extended_hamiltonian

_observable_field_is_interval(::ThermodynamicObservable, field::Symbol) =
    field in (:kinetic_energy_accumulated, :potential_energy_accumulated, :virial_accumulated)
_observable_field_is_interval(::BathExchangeObservable, field::Symbol) =
    field in (:heat, :entropy, :entropy_production_rate)
_observable_field_is_interval(::VirialObservable, field::Symbol) =
    field in (:virial_accumulated,)

_observable_field_needs_energy_accumulation(::ThermodynamicObservable, field::Symbol) =
    field in (:kinetic_energy_accumulated, :potential_energy_accumulated, :virial_accumulated)
_observable_field_needs_energy_accumulation(::VirialObservable, field::Symbol) =
    field === :virial_accumulated

_observable_field_uses_virial(::ThermodynamicObservable, field::Symbol) =
    field in (:virial, :virial_accumulated)
_observable_field_uses_virial(::VirialObservable, ::Symbol) = true

function _thermodynamic_data(sim, obs::ThermodynamicObservable,
                             fields=observable_default_fields(obs);
                             writer_ctx=nothing)
    st = sim.state::SimulationState
    need_kin = (:temperature in fields) || (:kinetic_energy in fields) || (:total_energy in fields)
    need_pot = (:potential_energy in fields) || (:total_energy in fields)
    need_temp = :temperature in fields
    need_vir = :virial in fields
    need_kin_acc = :kinetic_energy_accumulated in fields
    need_pot_acc = :potential_energy_accumulated in fields
    need_vir_acc = :virial_accumulated in fields

    if need_kin && sim.lowlevel_integrator !== nothing
        SimulationCore._ensure_sample_buffers!(st, sim.lowlevel_integrator)
    end
    filter = _group_filter(sim, obs.group)
    dim = _state_dimension(st)
    n = _group_count(sim, filter)

    kinetic = need_kin ? _filter_sum_f64(st.Ekin, st, filter) : 0.0
    potential = need_pot ? _filter_sum_f64(st.Epot, st, filter) : 0.0
    virial = need_vir ? _group_virial(st, filter, n, false) : 0.0

    temperature = 0.0
    if need_temp
        nfrozen = _frozen_hold_count(st, filter)
        com_dof = (n == length(st.rx) && SimulationCore._com_removal_active(st)) ? dim : 0
        if st.rigid_water !== nothing || st.constraint_clusters !== nothing
            n == length(st.rx) || throw(ArgumentError("Constrained temperature requires a whole-system group"))
            nc = (st.rigid_water === nothing ? 0 : 3 * length(st.rigid_water.workspace.atoms)) +
                 (st.constraint_clusters === nothing ? 0 : st.constraint_clusters.workspace.n_constraints)
            dof = max(0, dim * (n - nfrozen) - nc - com_dof)
        else
            dof = max(0, dim * (n - nfrozen) - com_dof)
        end
        temperature = dof == 0 ? 0.0 : (2.0 * kinetic / dof)
    end

    gkey = _workflow_group_key(obs.group)
    ledger = writer_ctx === nothing ? nothing : _ensure_interval_ledger!(sim)

    kinetic_acc = 0.0
    if need_kin_acc
        gpu_val = _filter_sum_f64(st.Ekin_accum, st, filter)
        if writer_ctx === nothing
            kinetic_acc = gpu_val
        else
            tot = get(ledger[:group_ekin]::Dict{Any,Float64}, gkey, 0.0) + gpu_val
            skey = (:group_ekin, gkey)
            kinetic_acc = tot - get(writer_ctx.interval_snapshots, skey, 0.0)
            writer_ctx.pending_snapshots[skey] = tot
        end
    end

    potential_acc = 0.0
    if need_pot_acc
        gpu_val = _filter_sum_f64(st.Epot_accum, st, filter)
        if writer_ctx === nothing
            potential_acc = gpu_val
        else
            tot = get(ledger[:group_epot]::Dict{Any,Float64}, gkey, 0.0) + gpu_val
            skey = (:group_epot, gkey)
            potential_acc = tot - get(writer_ctx.interval_snapshots, skey, 0.0)
            writer_ctx.pending_snapshots[skey] = tot
        end
    end

    virial_acc = 0.0
    if need_vir_acc
        gpu_val = _group_virial(st, filter, n, true)
        if writer_ctx === nothing
            virial_acc = gpu_val
        else
            tot = get(ledger[:group_virial]::Dict{Any,Float64}, gkey, 0.0) + gpu_val
            skey = (:group_virial, gkey)
            virial_acc = tot - get(writer_ctx.interval_snapshots, skey, 0.0)
            writer_ctx.pending_snapshots[skey] = tot
        end
    end

    return (
        temperature = temperature,
        kinetic_energy = kinetic,
        potential_energy = potential,
        total_energy = kinetic + potential,
        virial = virial,
        kinetic_energy_accumulated = kinetic_acc,
        potential_energy_accumulated = potential_acc,
        virial_accumulated = virial_acc,
    )
end

function _bath_exchange_data(sim, obs::BathExchangeObservable,
                             fields=observable_default_fields(obs);
                             writer_ctx=nothing)
    st = sim.state
    st === nothing && throw(ArgumentError("BathExchangeObservable requires a prepared SimulationState."))
    spec = sim.lowlevel_integrator
    spec === nothing && throw(ArgumentError("BathExchangeObservable requires a prepared low-level integrator."))
    step_obs = SimulationCore.collect_step_observables(st, spec)
    gpu_heat = hasproperty(step_obs, :bath_heat_total) ? Float64(step_obs.bath_heat_total) : 0.0
    gpu_entropy = hasproperty(step_obs, :bath_entropy_total) ? Float64(step_obs.bath_entropy_total) : 0.0
    ledger = _ensure_interval_ledger!(sim)
    if writer_ctx === nothing
        elapsed = _interval_elapsed(sim)
        heat = gpu_heat
        entropy = gpu_entropy
    else
        elapsed = _writer_interval_elapsed(sim, writer_ctx)
        tot_heat = Float64(ledger[:bath_heat]) + gpu_heat
        tot_entropy = Float64(ledger[:bath_entropy]) + gpu_entropy
        heat = tot_heat - get(writer_ctx.interval_snapshots, :bath_heat, 0.0)
        entropy = tot_entropy - get(writer_ctx.interval_snapshots, :bath_entropy, 0.0)
        if (:heat in fields) || (:entropy in fields) || (:entropy_production_rate in fields)
            writer_ctx.pending_snapshots[:bath_heat] = tot_heat
            writer_ctx.pending_snapshots[:bath_entropy] = tot_entropy
        end
    end
    ext_h = hasproperty(step_obs, :extended_hamiltonian) ? Float64(step_obs.extended_hamiltonian) : Float64(step_obs.Etot)
    if spec isa SimulationCore.CSVRSpec
        ext_h += Float64(ledger[:bath_heat])
    end
    return (
        heat = heat,
        entropy = entropy,
        entropy_production_rate = elapsed > 0 ? entropy / elapsed : 0.0,
        temperature_error = hasproperty(step_obs, :thermostat_temperature_error) ? Float64(step_obs.thermostat_temperature_error) : 0.0,
        extended_hamiltonian = ext_h,
        thermostat_kinetic = hasproperty(step_obs, :thermostat_kinetic) ? Float64(step_obs.thermostat_kinetic) : 0.0,
        thermostat_potential = hasproperty(step_obs, :thermostat_potential) ? Float64(step_obs.thermostat_potential) : 0.0,
    )
end

function _virial_data(sim, obs::VirialObservable,
                      fields=observable_default_fields(obs);
                      writer_ctx=nothing)
    st = sim.state::SimulationState
    filter = _group_filter(sim, obs.group)
    n = _group_count(sim, filter)
    vir = (:virial in fields) ? _group_virial(st, filter, n, false) : 0.0
    vir_acc = 0.0
    if :virial_accumulated in fields
        gpu_val = _group_virial(st, filter, n, true)
        if writer_ctx === nothing
            vir_acc = gpu_val
        else
            ledger = _ensure_interval_ledger!(sim)
            gkey = _workflow_group_key(obs.group)
            tot = get(ledger[:group_virial]::Dict{Any,Float64}, gkey, 0.0) + gpu_val
            skey = (:group_virial, gkey)
            vir_acc = tot - get(writer_ctx.interval_snapshots, skey, 0.0)
            writer_ctx.pending_snapshots[skey] = tot
        end
    end
    return (
        virial = vir,
        virial_accumulated = vir_acc,
    )
end

_observable_data(sim, obs::ThermodynamicObservable, fields=observable_default_fields(obs); writer_ctx=nothing) =
    _thermodynamic_data(sim, obs, fields; writer_ctx=writer_ctx)
_observable_data(sim, obs::BathExchangeObservable, fields=observable_default_fields(obs); writer_ctx=nothing) =
    _bath_exchange_data(sim, obs, fields; writer_ctx=writer_ctx)
_observable_data(sim, obs::VirialObservable, fields=observable_default_fields(obs); writer_ctx=nothing) =
    _virial_data(sim, obs, fields; writer_ctx=writer_ctx)

# ------------------------------------------------------------------
# Pressure and box geometry observables
# ------------------------------------------------------------------

"""
    PressureObservable(; name=:pressure)

Compute global mechanical pressure, pressure/virial tensors, slab surface
tension, box volume, number density, and cell lengths.

Supported fields:
- `:pressure`: scalar mechanical pressure `(2 K + tr(W)) / (D V)`
- `:volume`: cell volume (`Lx * Ly * Lz` in 3D, `Lx * Ly` in 2D)
- `:density`: number density `N / V`
- `:box`: `NamedTuple` of cell lengths `(Lx, Ly)` (2D) or `(Lx, Ly, Lz)` (3D)
- `:Lx`, `:Ly`, `:Lz`: individual box lengths (`Lz = NaN` in 2D)
- `:pressure_tensor`: symmetric mechanical pressure tensor `(Pxx, Pyy, Pxy)` (2D)
  or `(Pxx, Pyy, Pzz, Pxy, Pxz, Pyz)` (3D), `P_{αβ} = (K_{αβ} + W_{αβ}) / V`
- `:virial_tensor`: total virial tensor `(Wxx, Wyy, Wxy)` (2D) or
  `(Wxx, Wyy, Wzz, Wxy, Wxz, Wyz)` (3D)
- `:surface_tension`: `0.5 * Lz * (Pzz - 0.5 * (Pxx + Pyy))` in 3D (`NaN` in 2D)
"""
@kwdef struct PressureObservable <: Observable
    name::Symbol = :pressure
end

"""
    BoxObservable(; name=:box)

Compute periodic box geometry (`:volume`, `:density`, `:box`, `:Lx`, `:Ly`,
`:Lz`) without requiring energy or virial evaluation.
"""
@kwdef struct BoxObservable <: Observable
    name::Symbol = :box
end

observable_default_fields(::PressureObservable) = (
    :pressure,
    :volume,
    :density,
)
observable_default_fields(::BoxObservable) = (
    :volume,
    :density,
    :box,
)

_observable_field_requires_energy(::PressureObservable, field::Symbol) =
    field in (:pressure, :pressure_tensor, :virial_tensor, :surface_tension)
_observable_field_uses_virial(::PressureObservable, field::Symbol) =
    field in (:pressure, :pressure_tensor, :virial_tensor, :surface_tension)

_observable_field_requires_energy(::BoxObservable, ::Symbol) = false
_observable_field_uses_virial(::BoxObservable, ::Symbol) = false

function _kinetic_tensor(st::SimulationState)
    d3 = _is_3d_state(st)
    if SimulationCore.has_uniform_particle_mass(st)
        m = Float64(st.mass)
        kxx = m * CUDA.mapreduce(v -> Float64(v)^2, +, st.vx; init=0.0)
        kyy = m * CUDA.mapreduce(v -> Float64(v)^2, +, st.vy; init=0.0)
        kxy = m * CUDA.mapreduce((a, b) -> Float64(a) * Float64(b), +, st.vx, st.vy; init=0.0)
        if !d3
            return (xx=kxx, yy=kyy, xy=kxy)
        end
        kzz = m * CUDA.mapreduce(v -> Float64(v)^2, +, st.vz; init=0.0)
        kxz = m * CUDA.mapreduce((a, b) -> Float64(a) * Float64(b), +, st.vx, st.vz; init=0.0)
        kyz = m * CUDA.mapreduce((a, b) -> Float64(a) * Float64(b), +, st.vy, st.vz; init=0.0)
        return (xx=kxx, yy=kyy, zz=kzz, xy=kxy, xz=kxz, yz=kyz)
    end
    mp = st.mass_particle
    kxx = CUDA.mapreduce((mi, v) -> Float64(mi) * Float64(v)^2, +, mp, st.vx; init=0.0)
    kyy = CUDA.mapreduce((mi, v) -> Float64(mi) * Float64(v)^2, +, mp, st.vy; init=0.0)
    kxy = CUDA.mapreduce((mi, a, b) -> Float64(mi) * Float64(a) * Float64(b), +, mp, st.vx, st.vy; init=0.0)
    if !d3
        return (xx=kxx, yy=kyy, xy=kxy)
    end
    kzz = CUDA.mapreduce((mi, v) -> Float64(mi) * Float64(v)^2, +, mp, st.vz; init=0.0)
    kxz = CUDA.mapreduce((mi, a, b) -> Float64(mi) * Float64(a) * Float64(b), +, mp, st.vx, st.vz; init=0.0)
    kyz = CUDA.mapreduce((mi, a, b) -> Float64(mi) * Float64(a) * Float64(b), +, mp, st.vy, st.vz; init=0.0)
    return (xx=kxx, yy=kyy, zz=kzz, xy=kxy, xz=kxz, yz=kyz)
end

function _box_geometry_data(st::SimulationState)
    SimulationCore._engine_boundary!(st.engine, st)
    d3 = _is_3d_state(st)
    if d3
        Lx = Float64(st.box3[1])
        Ly = Float64(st.box3[2])
        Lz = Float64(st.box3[3])
        V = Lx * Ly * Lz
        box_nt = (Lx=Lx, Ly=Ly, Lz=Lz)
    else
        Lx = Float64(st.box2[1])
        Ly = Float64(st.box2[2])
        Lz = NaN
        V = Lx * Ly
        box_nt = (Lx=Lx, Ly=Ly)
    end
    density = length(st.rx) / V
    return (volume=V, density=density, box=box_nt, Lx=Lx, Ly=Ly, Lz=Lz)
end

function _pressure_data(sim, obs::PressureObservable,
                        fields=observable_default_fields(obs);
                        writer_ctx=nothing)
    st = sim.state::SimulationState
    geom = _box_geometry_data(st)
    V = geom.volume
    d3 = _is_3d_state(st)

    need_p = :pressure in fields
    need_pt = :pressure_tensor in fields
    need_wt = :virial_tensor in fields
    need_st = :surface_tension in fields
    need_tensor = need_pt || need_wt || need_st

    pressure = NaN
    p_tensor = d3 ? (Pxx=NaN, Pyy=NaN, Pzz=NaN, Pxy=NaN, Pxz=NaN, Pyz=NaN) :
                    (Pxx=NaN, Pyy=NaN, Pxy=NaN)
    w_tensor = d3 ? (Wxx=NaN, Wyy=NaN, Wzz=NaN, Wxy=NaN, Wxz=NaN, Wyz=NaN) :
                    (Wxx=NaN, Wyy=NaN, Wxy=NaN)
    gamma_st = NaN

    if need_tensor
        W = SimulationCore.total_configurational_virial(st)
        w_tensor = d3 ?
            (Wxx=Float64(W.xx), Wyy=Float64(W.yy), Wzz=Float64(W.zz),
             Wxy=Float64(W.xy), Wxz=Float64(W.xz), Wyz=Float64(W.yz)) :
            (Wxx=Float64(W.xx), Wyy=Float64(W.yy), Wxy=Float64(W.xy))
        if need_pt || need_st || need_p
            K = _kinetic_tensor(st)
            invV = 1.0 / V
            if d3
                Pxx = (K.xx + Float64(W.xx)) * invV
                Pyy = (K.yy + Float64(W.yy)) * invV
                Pzz = (K.zz + Float64(W.zz)) * invV
                Pxy = (K.xy + Float64(W.xy)) * invV
                Pxz = (K.xz + Float64(W.xz)) * invV
                Pyz = (K.yz + Float64(W.yz)) * invV
                p_tensor = (Pxx=Pxx, Pyy=Pyy, Pzz=Pzz, Pxy=Pxy, Pxz=Pxz, Pyz=Pyz)
                pressure = (Pxx + Pyy + Pzz) / 3.0
                gamma_st = 0.5 * geom.Lz * (Pzz - 0.5 * (Pxx + Pyy))
            else
                Pxx = (K.xx + Float64(W.xx)) * invV
                Pyy = (K.yy + Float64(W.yy)) * invV
                Pxy = (K.xy + Float64(W.xy)) * invV
                p_tensor = (Pxx=Pxx, Pyy=Pyy, Pxy=Pxy)
                pressure = 0.5 * (Pxx + Pyy)
                gamma_st = NaN
            end
        end
    elseif need_p
        pressure = SimulationCore.mechanical_pressure(st)
    end

    return (
        pressure = pressure,
        volume = geom.volume,
        density = geom.density,
        box = geom.box,
        Lx = geom.Lx,
        Ly = geom.Ly,
        Lz = geom.Lz,
        pressure_tensor = p_tensor,
        virial_tensor = w_tensor,
        surface_tension = gamma_st,
    )
end

function _box_data(sim, obs::BoxObservable,
                   fields=observable_default_fields(obs);
                   writer_ctx=nothing)
    return _box_geometry_data(sim.state::SimulationState)
end

_observable_data(sim, obs::PressureObservable, fields=observable_default_fields(obs); writer_ctx=nothing) =
    _pressure_data(sim, obs, fields; writer_ctx=writer_ctx)
_observable_data(sim, obs::BoxObservable, fields=observable_default_fields(obs); writer_ctx=nothing) =
    _box_data(sim, obs, fields; writer_ctx=writer_ctx)
