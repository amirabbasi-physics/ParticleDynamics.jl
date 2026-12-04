using Random
using CUDA
using Printf: @sprintf
using ..Backends
using ..NeighborLists
using ..SimulationCore

"""
    state(sim)

Return the prepared low-level [`SimulationState`](@ref) backing a workflow
[`Simulation`](@ref).
"""
function state(sim)
    return sim.state
end

function _workflow_backend(device)
    if device === nothing
        return Backends.CUDABackend()
    elseif device isa Union{Symbol,Backends.AbstractBackend}
        return Backends.normalize_backend(device)
    else
        throw(ArgumentError("Unsupported workflow device $(typeof(device)). Use `nothing`, `:cuda`, `:cpu`, or a Backends.AbstractBackend."))
    end
end

function _workflow_precision_symbol(precision)
    if precision === :f32 || precision === Float32
        return :f32
    elseif precision === :f64 || precision === Float64
        return :f64
    else
        throw(ArgumentError("Unsupported workflow precision $(precision). Use :f32, :f64, Float32, or Float64."))
    end
end

function _workflow_state_dtype(sim)
    return _precision_type(sim.precision)
end

function _workflow_build_dt(sim, ::Type{T}) where {T<:AbstractFloat}
    if sim.integrator !== nothing && hasproperty(sim.integrator, :dt)
        return T(sim.integrator.dt)
    elseif sim.state !== nothing
        return T(sim.state.dt)
    else
        return T(get(sim.metadata, :dt, 1.0e-3))
    end
end

function _workflow_mass(system::ParticleSystem, ::Type{T}) where {T<:AbstractFloat}
    masses = system.masses
    masses === nothing && return one(T)
    if masses isa Real
        massT = T(masses)
        massT >= zero(T) || throw(ArgumentError("ParticleSystem masses must be >= 0."))
        return massT
    end
    if masses isa AbstractDict
        host = T[masses[system.types[Int(id)]] for id in system.typeids]
    elseif masses isa AbstractVector
        host = T.(collect(masses))
        length(host) == length(system) ||
            throw(ArgumentError("ParticleSystem mass vectors must have length $(length(system))."))
    else
        throw(ArgumentError("Unsupported ParticleSystem mass container $(typeof(masses))."))
    end
    isempty(host) && return one(T)
    all(mi -> mi >= zero(T), host) || throw(ArgumentError("ParticleSystem masses must be >= 0."))
    return all(mi -> isapprox(mi, host[1]; atol=zero(T), rtol=zero(T)), host) ? host[1] : host
end

function _workflow_has_explicit_nonzero_masses(system::ParticleSystem)
    masses = system.masses
    masses === nothing && return false
    if masses isa Real
        return !iszero(masses)
    elseif masses isa AbstractDict
        return any(v -> !iszero(v), values(masses))
    elseif masses isa AbstractVector
        return any(v -> !iszero(v), masses)
    end
    return true
end

function _workflow_has_explicit_nonpositive_masses(system::ParticleSystem)
    masses = system.masses
    masses === nothing && return false
    if masses isa Real
        return !(masses > 0)
    elseif masses isa AbstractDict
        return any(v -> !(v > 0), values(masses))
    elseif masses isa AbstractVector
        return any(v -> !(v > 0), masses)
    end
    return true
end

function _workflow_validate_mass_model!(sim)
    sim.integrator === nothing && return nothing
    methods = hasproperty(sim.integrator, :methods) ? sim.integrator.methods : Method[]
    isempty(methods) && return nothing
    scheme = _normalize_scheme(sim.integrator.scheme, methods)
    if all(method -> method isa ConstantVolume, methods) || _scheme_family(scheme) == :langevin
        _workflow_has_explicit_nonpositive_masses(sim.system) ||
            return nothing
        throw(ArgumentError("Inertial MD and Langevin dynamics require strictly positive particle masses. Zero masses are only supported for Brownian dynamics, where masses are ignored."))
    end
    get(sim.metadata, :workflow_warned_brownian_masses_ignored, false) && return nothing
    all(method -> method isa Union{Brownian,ActiveOrnsteinUhlenbeck}, methods) || return nothing
    _workflow_has_explicit_nonzero_masses(sim.system) || return nothing
    @warn "Brownian dynamics ignores particle masses; nonzero `ParticleSystem.masses` will not affect the simulation. Set masses to zero if you want that metadata to reflect the overdamped model."
    sim.metadata[:workflow_warned_brownian_masses_ignored] = true
    return nothing
end

function _workflow_seed_temperature(sim, ::Type{T}) where {T<:AbstractFloat}
    sim.system.velocities === nothing || return zero(T)
    sim.integrator === nothing && return zero(T)
    methods = hasproperty(sim.integrator, :methods) ? sim.integrator.methods : Method[]
    temps = T[]
    for method in methods
        if method isa Union{Langevin,Brownian}
            push!(temps, T(method.kT))
        elseif method isa ConstantVolume && method.thermostat !== nothing
            push!(temps, T(method.thermostat.kT))
        end
    end
    return isempty(temps) ? zero(T) : Base.sum(temps) / T(length(temps))
end

function _writer_has_msd_observable(writer)
    hasproperty(writer, :observables) || return false
    for entry in getfield(writer, :observables)
        obs = entry isa Pair ? entry.first : entry
        obs isa MSDObservable && return true
    end
    return false
end

function _workflow_needs_unwrapped_positions(sim)
    for obs in sim.observables
        obs isa MSDObservable && return true
    end
    for writer in sim.writers
        writer isa GSDWriter && writer.write_unwrapped && return true
        writer isa InMemoryWriter && (:unwrapped_positions in writer.fields) && return true
        _writer_has_msd_observable(writer) && return true
    end
    return false
end

_default_build_force_kwargs(::Type{T}) where {T<:AbstractFloat} = _no_nonbonded_kwargs(T)

function _copy_system_into_state!(st::SimulationState, system::ParticleSystem)
    SimulationCore.invalidate_forces!(st)
    T = eltype(st.rx)
    D = length(system.box)
    copyto!(st.rx, T[p[1] for p in system.positions])
    copyto!(st.ry, T[p[2] for p in system.positions])
    if D == 3
        st.rz !== nothing || throw(ArgumentError("3D ParticleSystem requires a 3D SimulationState."))
        copyto!(st.rz, T[p[3] for p in system.positions])
    end

    copyto!(st.typeid, Int32.(system.typeids))

    if system.velocities !== nothing
        copyto!(st.vx, T[v[1] for v in system.velocities])
        copyto!(st.vy, T[v[2] for v in system.velocities])
        if D == 3
            st.vz !== nothing || throw(ArgumentError("3D ParticleSystem velocities require a 3D SimulationState."))
            copyto!(st.vz, T[v[3] for v in system.velocities])
        end
    end

    if haskey(system.metadata, :step)
        st.step = Int(system.metadata[:step])
    end
    return st
end

function _refresh_neighbor_state!(st::SimulationState)
    if st.rz === nothing
        NeighborLists.update_neighbors_inplace!(st.nbh, st.rx, st.ry; box=st.box2, step=st.step)
    else
        NeighborLists.update_neighbors_inplace!(st.nbh, st.rx, st.ry, st.rz; box=st.box3, step=st.step)
    end
    return st
end

function _warn_if_neighbor_capacity_saturated!(sim)
    get(sim.metadata, :workflow_neighbor_capacity_warned, false) && return nothing
    st = sim.state
    st === nothing && return nothing
    nbh = st.nbh
    nbh isa NeighborLists.AllPairsNeighborMatrix && return nothing
    max_count = nbh.required_capacity
    cap = Int(nbh.cap)
    max_count < cap && return nothing
    style = nbh isa NeighborLists.StencilNeighborMatrix ? "typed stencil" : "cell-list"
    @warn "Neighbor list uses the full configured per-particle capacity. A future overflow will raise NeighborCapacityError; increase `CellList.capacity` to allow more neighbors." style cap max_count
    sim.metadata[:workflow_neighbor_capacity_warned] = true
    return nothing
end

function _validate_writer_state_requirements(sim)
    st = sim.state
    st === nothing && return sim
    for writer in sim.writers
        if writer isa GSDWriter && writer.write_unwrapped && st.rx_unwrap === nothing
            throw(ArgumentError("GSDWriter(write_unwrapped=true) requires unwrapped position buffers. Build the workflow Simulation without a prebuilt state, or provide a low-level state built with `unwrapped_positions=true`."))
        elseif writer isa InMemoryWriter && (:unwrapped_positions in writer.fields) && st.rx_unwrap === nothing
            throw(ArgumentError("InMemoryWriter(fields=[:unwrapped_positions, ...]) requires unwrapped position buffers. Build the workflow Simulation without a prebuilt state, or provide a low-level state built with `unwrapped_positions=true`."))
        end
    end
    return sim
end

function _apply_workflow_seed!(seed)
    seed === nothing && return nothing
    Random.seed!(seed)
    CUDA.seed!(UInt64(seed))
    return nothing
end

function _build_workflow_state!(sim, compiled_forces::Union{Nothing,CompiledForces})
    T = _workflow_state_dtype(sim)
    backend = _workflow_backend(sim.device)
    dtT = _workflow_build_dt(sim, T)
    kwargs = Dict{Symbol,Any}(
        :N => length(sim.system),
        :box => Tuple(sim.system.box),
        :gamma => one(T),
        :temperature => _workflow_seed_temperature(sim, T),
        :dt => dtT,
        :mass => _workflow_mass(sim.system, T),
        :backend => backend,
        :precision => _workflow_precision_symbol(sim.precision),
        :unwrapped_positions => _workflow_needs_unwrapped_positions(sim),
        :spatial_reorder => false,
    )
    merge!(kwargs, compiled_forces === nothing ? _default_build_force_kwargs(T) : compiled_forces.build_kwargs)
    kwargs[:spatial_reorder] = _resolve_spatial_reorder(sim, compiled_forces)
    reord_iv = _resolve_reorder_interval(sim, compiled_forces)
    reord_iv === nothing || (kwargs[:reorder_interval] = reord_iv)

    st = SimulationCore.build_simulation(; kwargs...)
    _copy_system_into_state!(st, sim.system)
    compiled_forces === nothing || post_build!(compiled_forces, st)
    if st.rx_unwrap !== nothing
        bonds = sim.system.topology.bonds
        if isempty(bonds)
            SimulationCore.sync_unwrapped!(st)
        else
            SimulationCore.initialize_unwrapped_from_bonds!(st, bonds)
        end
    end
    _refresh_neighbor_state!(st)
    sim.state = st
    sim.metadata[:workflow_backend] = backend
    sim.metadata[:workflow_precision] = _workflow_precision_symbol(sim.precision)
    sim.metadata[:workflow_time] = Float64(st.step) * Float64(st.dt)
    _warn_if_neighbor_capacity_saturated!(sim)
    return st
end

"""
    prepare!(sim)

Prepare a [`Simulation`](@ref) for running: validate its configuration, resolve
particle groups, initialize forces and dynamics, and set up measurements and
output. Call this again after replacing the integrator.
"""
function prepare!(sim)
    _workflow_validate_mass_model!(sim)
    built_state = false

    compiled_forces = nothing
    if sim.integrator !== nothing && hasproperty(sim.integrator, :forces) && !isempty(sim.integrator.forces)
        compiled_forces = compile_forces(sim.system, sim.integrator.forces; precision=sim.precision)
        sim.metadata[:compiled_forces] = compiled_forces
    else
        pop!(sim.metadata, :compiled_forces, nothing)
    end
    if sim.integrator !== nothing && hasproperty(sim.integrator, :methods) && !isempty(sim.integrator.methods)
        sim.metadata[:compiled_integrator] = compile_integrator(sim.system, sim.integrator; precision=sim.precision)
    else
        pop!(sim.metadata, :compiled_integrator, nothing)
    end

    if !get(sim.metadata, :workflow_seed_applied, false)
        _apply_workflow_seed!(sim.seed)
        sim.metadata[:workflow_seed_applied] = true
    end

    if sim.state === nothing
        _build_workflow_state!(sim, compiled_forces)
        built_state = true
    elseif !haskey(sim.metadata, :workflow_time)
        sim.metadata[:workflow_time] = Float64(sim.state.step) * _current_dt(sim)
    end

    materialized = Dict{Symbol,Any}()
    for group in sim.groups
        materialized[group.name] = materialize_group(sim.system, group)
    end
    sim.metadata[:materialized_groups] = materialized

    if sim.state !== nothing
        if !built_state
            wants_ext = compiled_forces !== nothing && haskey(compiled_forces.metadata, :external_potential)
            if !wants_ext && sim.state.external_potential !== nothing
                SimulationCore.detach_external_potential!(sim.state)
            end
            if haskey(sim.metadata, :compiled_forces)
                post_build!(sim.metadata[:compiled_forces], sim.state)
                _warn_if_neighbor_capacity_saturated!(sim)
            end
        end
        _prepare_constraints!(sim, materialized)
        if haskey(sim.metadata, :compiled_integrator)
            sim.lowlevel_integrator = build_lowlevel_integrator(sim.metadata[:compiled_integrator],
                                                                sim.state;
                                                                system=sim.system,
                                                                materialized_groups=materialized)
        end
    end
    _prepare_barostat!(sim)
    _validate_writer_state_requirements(sim)
    prepare_observables!(sim)
    prepare_writers!(sim)
    sim.prepared = true
    return sim
end

"""
    reset_step!(sim, step=0; dt=_current_dt(sim))

Reset the visible workflow step counter, keeping `workflow_time`, interval
references, active barostat timestamps, and any pending `freeze_until` step
deadline consistent.
"""
function reset_step!(sim, step::Integer=0; dt::Real=_current_dt(sim))
    if sim.state !== nothing
        st = sim.state
        SimulationCore._engine_boundary!(st.engine, st)
        old_step = st.step
        new_step = Int(step)
        new_time = Float64(new_step) * Float64(dt)
        st.step = new_step
        if st.freeze_until >= 0
            remaining = st.freeze_until - old_step
            if remaining <= 0
                st.freeze_mode = SimulationCore.FREEZE_NONE
                st.freeze_until = -1
                SimulationCore.invalidate_forces!(st)
            else
                st.freeze_until = new_step + remaining
            end
        end
        sim.metadata[:workflow_time] = new_time
        sim.metadata[:workflow_interval_reference_step] = new_step
        sim.metadata[:workflow_interval_reference_time] = new_time
        bctx = get(sim.metadata, :barostat_context, nothing)
        if bctx !== nothing
            bctx.last_time = new_time
        end
        _sync_writer_interval_references_on_step_reset!(sim, new_step, new_time)
    end
    return sim
end

function _effective_dt(sim, stage::Stage)
    return stage.dt === nothing ? _current_dt(sim) : Float64(stage.dt)
end

function _stage_compute_energy(sim, stage::Stage, next_step::Int, force_accum::Bool=false)
    if stage.compute_energy === :auto
        return force_accum || active_writer_requires_energy(sim, next_step)
    elseif stage.compute_energy isa Bool
        return stage.compute_energy
    else
        throw(ArgumentError("Stage.compute_energy must be :auto or Bool; got $(stage.compute_energy)."))
    end
end

function _copy_integrator_dynamic_state!(dst, src)
    dst === src && return dst
    if dst isa SimulationCore.NHCSpec && src isa SimulationCore.NHCSpec
        dw = dst.workspace
        sw = src.workspace
        if size(dw.xi) == size(sw.xi)
            copyto!(dw.xi, sw.xi)
            copyto!(dw.eta, sw.eta)
            copyto!(dw.chain_force, sw.chain_force)
            copyto!(dw.cumulative_energy_exchange_per_bath, sw.cumulative_energy_exchange_per_bath)
            copyto!(dw.cumulative_energy_exchange_f64, sw.cumulative_energy_exchange_f64)
            copyto!(dw.thermostat_kinetic_per_bath, sw.thermostat_kinetic_per_bath)
            copyto!(dw.thermostat_potential_per_bath, sw.thermostat_potential_per_bath)
            copyto!(dw.last_velocity_scale_per_bath, sw.last_velocity_scale_per_bath)
            dw.kinetic_initialized = false
            dw.dof_dirty = true
        end
    elseif dst isa SimulationCore.CSVRSpec && src isa SimulationCore.CSVRSpec
        dw = dst.workspace
        sw = src.workspace
        if length(dw.cumulative_energy_exchange_per_bath) == length(sw.cumulative_energy_exchange_per_bath)
            copyto!(dw.cumulative_energy_exchange_per_bath, sw.cumulative_energy_exchange_per_bath)
            copyto!(dw.cumulative_energy_exchange_f64, sw.cumulative_energy_exchange_f64)
            copyto!(dw.last_velocity_scale_per_bath, sw.last_velocity_scale_per_bath)
            dw.kinetic_initialized = false
            dw.dof_dirty = true
        end
    elseif hasproperty(dst, :workspace) && hasproperty(src, :workspace) &&
           dst.workspace isa SimulationCore.StochasticWorkspace &&
           src.workspace isa SimulationCore.StochasticWorkspace &&
           hasproperty(dst, :params) && hasproperty(src, :params) &&
           hasproperty(dst.params, :ou) && hasproperty(src.params, :ou)
        dou = dst.params.ou
        sou = src.params.ou
        if dou !== nothing && sou !== nothing &&
           length(dou.active_idx) == length(sou.active_idx) &&
           size(dou.tau) == size(sou.tau)
            copyto!(dou.active_idx, sou.active_idx)
            copyto!(dou.tau, sou.tau)
            copyto!(dou.scale, sou.scale)
            T = eltype(dou.tau)
            coeff_a, coeff_c = SimulationCore._ou_coefficients(Backends.CUDABackend(), T, dou.dt, Array(dou.tau), Array(dou.scale))
            copyto!(dou.coeff_a, coeff_a)
            copyto!(dou.coeff_c, coeff_c)
            sw = src.workspace
            dw = dst.workspace
            if sw.ou_x !== nothing && size(sw.ou_x) == size(dou.coeff_a)
                dw.ou_x = dw.ou_x !== nothing && size(dw.ou_x) == size(sw.ou_x) ? copyto!(dw.ou_x, sw.ou_x) : copy(sw.ou_x)
            end
            if sw.ou_y !== nothing && size(sw.ou_y) == size(dou.coeff_a)
                dw.ou_y = dw.ou_y !== nothing && size(dw.ou_y) == size(sw.ou_y) ? copyto!(dw.ou_y, sw.ou_y) : copy(sw.ou_y)
            end
            if sw.ou_z !== nothing && size(sw.ou_z) == size(dou.coeff_a)
                dw.ou_z = dw.ou_z !== nothing && size(dw.ou_z) == size(sw.ou_z) ? copyto!(dw.ou_z, sw.ou_z) : copy(sw.ou_z)
            end
        end
    end
    return dst
end

function _build_stage_integrator(sim, stage::Stage)
    if stage.dt === nothing
        return sim.lowlevel_integrator, _effective_dt(sim, stage), false
    end
    sim.integrator !== nothing || throw(ArgumentError("Stage dt override requires a workflow Integrator."))
    haskey(sim.metadata, :compiled_integrator) || throw(ArgumentError("Stage dt override requires prepared workflow integrator metadata."))
    SimulationCore._engine_boundary!(sim.state.engine, sim.state)
    stage_integrator = Integrator(
        dt=stage.dt,
        scheme=sim.integrator.scheme,
        forces=sim.integrator.forces,
        methods=sim.integrator.methods,
        metadata=copy(sim.integrator.metadata),
        barostat=sim.integrator.barostat,
        constraints=sim.integrator.constraints,
    )
    compiled = compile_integrator(sim.system, stage_integrator; precision=sim.precision)
    spec = build_lowlevel_integrator(compiled,
                                     sim.state;
                                     system=sim.system,
                                     materialized_groups=sim.metadata[:materialized_groups])
    _copy_integrator_dynamic_state!(spec, sim.lowlevel_integrator)
    return spec, Float64(stage.dt), true
end

function _maybe_print_stage_banner(stage::Stage, dt::Float64)
    if stage.progress && stage.steps >= 1000
        println("Running stage $(stage.name) for $(stage.steps) steps (dt=$(dt)).")
    end
end

function _maybe_print_stage_end(stage::Stage, executed::Int, elapsed_s::Float64)
    if stage.progress && stage.steps >= 1000
        steps_per_second = elapsed_s > 0 ? executed / elapsed_s : Inf
        println("Finished stage $(stage.name) after $(executed) step(s) in $(@sprintf("%.3f", elapsed_s)) s ($(@sprintf("%.2f", steps_per_second)) steps/s).")
    end
end

function _maybe_print_stage_interval(stage::Stage, current_step::Int, total_steps::Int, interval_steps::Int, interval_elapsed_s::Float64)
    stage.progress || return nothing
    steps_per_second = interval_elapsed_s > 0 ? interval_steps / interval_elapsed_s : Inf
    println("Stage $(stage.name): step $(current_step)/$(total_steps) ($(@sprintf("%.2f", 100 * current_step / max(total_steps, 1)))%) at $(@sprintf("%.2f", steps_per_second)) steps/s.")
    return nothing
end

"""
    run!(sim, nsteps)
    run!(sim, stage::Stage)
    run!(sim, stages::AbstractVector{<:Stage})

Run a workflow [`Simulation`](@ref). `run!` owns the timestep loop, prepares
the simulation on first use, and drives scheduled writers automatically.
"""
function run!(sim, nsteps::Integer)
    return run!(sim, Stage(:run, steps=Int(nsteps); progress=false))
end

function run!(sim, stages::AbstractVector{<:Stage})
    for stage in stages
        run!(sim, stage)
    end
    return sim
end

function run!(sim, stage::Stage)
    sim.prepared || prepare!(sim)
    sim.state === nothing && throw(ArgumentError("Simulation state is not initialized. Call `prepare!(sim)` or pass `state=` explicitly."))
    sim.lowlevel_integrator === nothing && throw(ArgumentError("Low-level integrator is not initialized. Provide workflow methods or a prepared low-level integrator."))

    st = sim.state
    original_neigh_interval = st.neigh_interval
    original_integrator = sim.lowlevel_integrator
    executed = 0

    local_spec, local_dt, overridden_spec = _build_stage_integrator(sim, stage)
    # Run reset_step! BEFORE reset_observables! so reference_step/reference_time
    # and barostat timestamps are initialized consistently at the new step/time.
    stage.reset_step === nothing || reset_step!(sim, stage.reset_step; dt=local_dt)
    stage.reset_observables && reset_observables!(sim)
    t0_ns = time_ns()
    last_report_ns = t0_ns
    last_report_step = st.step
    try
        stage.neighbor_rebuild_interval === nothing || (st.neigh_interval = Int(stage.neighbor_rebuild_interval))
        sim.lowlevel_integrator = local_spec
        _maybe_print_stage_banner(stage, local_dt)
        write_initial_frames!(sim)
        bctx = get(sim.metadata, :barostat_context, nothing)
        host_baro = bctx !== nothing && !bctx.device_attached
        wctxs = _writer_contexts(sim)
        any_accum = _any_writer_needs_energy_accumulation(sim)
        max_chunk = isfinite(stage.max_seconds) ? 100 : stage.steps
        while executed < stage.steps
            rem = stage.steps - executed
            plain_chunk = 0
            if stage.compute_energy !== true && !any_accum
                lim = min(rem, max_chunk)
                base_step = st.step
                while plain_chunk < lim
                    s = base_step + plain_chunk + 1
                    hit = host_baro && (s % bctx.interval == 0)
                    if !hit
                        for ctx in wctxs
                            if schedule_matches(ctx.schedule, s)
                                hit = true
                                break
                            end
                        end
                    end
                    hit && break
                    plain_chunk += 1
                end
            end

            if plain_chunk >= 2
                SimulationCore.step_many!(st, local_spec, local_dt, plain_chunk; compute_energy=false)
                sim.metadata[:workflow_time] = _workflow_time(sim) + plain_chunk * local_dt
                executed += plain_chunk
            else
                next_step = st.step + 1
                compute_energy = _stage_compute_energy(sim, stage, next_step, any_accum)
                step!(st, local_spec, local_dt; compute_energy=compute_energy)
                sim.metadata[:workflow_time] = _workflow_time(sim) + local_dt
                executed += 1
                _barostat_event!(sim, st)
                if any_accum && compute_energy
                    st.energy_valid || SimulationCore.ensure_energies!(st)
                    SimulationCore._ensure_sample_buffers!(st, local_spec)
                    SimulationCore.accumulate_energies!(st)
                    if st.rigid_water !== nothing || st.constraint_clusters !== nothing
                        SimulationCore.constraint_virial_trace(st)
                    end
                    SimulationCore.accumulate_virial!(st)
                end

                output_status = write_scheduled_outputs!(sim, st.step)
                output_status.interval_consumed && _flush_and_reset_interval_buffers!(sim)
                if output_status.wrote_any
                    interval_elapsed_s = (time_ns() - last_report_ns) / 1.0e9
                    interval_steps = st.step - last_report_step
                    _maybe_print_stage_interval(stage, executed, stage.steps, interval_steps, interval_elapsed_s)
                    last_report_ns = time_ns()
                    last_report_step = st.step
                end
            end

            if (time_ns() - t0_ns) / 1.0e9 >= stage.max_seconds
                break
            end
        end
        if st.pressure_control !== nothing && st.engine !== nothing
            SimulationCore._engine_boundary!(st.engine, st)
        end
    finally
        st.neigh_interval = original_neigh_interval
        if overridden_spec
            SimulationCore._engine_boundary!(st.engine, st)
            _copy_integrator_dynamic_state!(original_integrator, local_spec)
            sim.lowlevel_integrator = original_integrator
        else
            sim.lowlevel_integrator = local_spec
        end
        close_writers!(sim)
    end

    elapsed_s = (time_ns() - t0_ns) / 1.0e9
    _maybe_print_stage_end(stage, executed, elapsed_s)
    return sim
end
