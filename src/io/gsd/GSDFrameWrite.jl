# =======================================================================
# GSD frame-write orchestration
# =======================================================================

"""
    write_gsd_frame!(h, st; diameter=nothing, mass=nothing, charge=nothing,
                      types_names=["A"], step=0,
                      write_forces=false, write_unwrapped=false,
                      write_virial=false, sync_on_write=false, logs=())

Write one frame of `st` to the open GSD handle `h` (HOOMD schema) at `step`.

Positions, and (unless the last integrator step was position-only) velocities,
are always written. `diameter`, `mass`, and `charge` accept `nothing` (use GSD
or covalent-element defaults, copying masses and charges from `st`), a scalar,
or a per-particle or per-type vector (expanded via `types_names`).

While a long-range electrostatics solver is attached, the frame also records
its exact settings (`log/electrostatics/settings`) and exception lists
(`log/electrostatics/exceptions`, `log/electrostatics/lj_exceptions`) for
restarts; see `electrostatics_from_gsd`. Standalone LJ exceptions and attached
lattice-dispersion solvers are recorded the same way (`log/nonbonded/lj_exceptions`,
`log/dispersion/settings`, `log/dispersion/exceptions`).

Set `write_forces`, `write_unwrapped`, or `write_virial` to additionally store
forces, unwrapped positions in `particles/position_unwrapped` (requires
`unwrapped_positions=true` in [`build_simulation`](@ref)), or the current
per-particle configurational virial tensor from `st.virial_tensor` in native
component order (`(xx, yy, xy)` in 2D; `(xx, yy, zz, xy, xz, yz)` in 3D).
Output is written in build-time particle order regardless of any internal
spatial reordering.
"""
function write_gsd_frame!(h, st; diameter=nothing, mass=nothing, charge=nothing,
                          types_names=["A"], step::Int=0,
                          write_forces::Bool=false, write_unwrapped::Bool=false,
                          write_virial::Bool=false, sync_on_write::Bool=false,
                          logs=())
    h === nothing && throw(ArgumentError("GSD handle must not be nothing."))
    T = eltype(st.rx)
    N = length(st.rx)
    tag = hasproperty(st, :tag) ? st.tag : nothing
    u(a) = _unpermuted(a, tag)

    posM = st.rz === nothing ? _soa_to_posmat(u(st.rx), u(st.ry)) :
                               _soa_to_posmat(u(st.rx), u(st.ry), u(st.rz))
    velM = nothing
    write_velocities = !(hasproperty(st, :last_integrator) && st.last_integrator == UInt8(2))
    if write_velocities
        velM = st.vz === nothing ? _soa_to_velmat(u(st.vx), u(st.vy)) :
                                   _soa_to_velmat(u(st.vx), u(st.vy), u(st.vz))
    end

    frcM = nothing
    if write_forces
        frcM = st.fz === nothing ? _soa_to_frcmat(u(st.fx), u(st.fy)) :
                                   _soa_to_frcmat(u(st.fx), u(st.fy), u(st.fz))
    end

    virialM = nothing
    if write_virial
        virialM = _soa_to_tensormat(u(st.virial_tensor))
    end

    posM_unwrap = nothing
    if write_unwrapped
        if st.rz === nothing
            if st.rx_unwrap === nothing || st.ry_unwrap === nothing
                error("write_unwrapped=true requires unwrapped_positions=true in build_simulation")
            end
            posM_unwrap = _soa_to_posmat(u(st.rx_unwrap), u(st.ry_unwrap))
        else
            if st.rx_unwrap === nothing || st.ry_unwrap === nothing || st.rz_unwrap === nothing
                error("write_unwrapped=true requires unwrapped_positions=true in build_simulation")
            end
            posM_unwrap = _soa_to_posmat(u(st.rx_unwrap), u(st.ry_unwrap), u(st.rz_unwrap))
        end
    end

    if st.box3 === nothing
        D = UInt8(2)
        box6 = _pack_box2(st.box2::Tuple{T,T})
    else
        D = UInt8(3)
        box6 = _pack_box3(st.box3::Tuple{T,T,T})
    end

    tid_host = Vector{Int32}(undef, length(st.typeid))
    copyto!(tid_host, u(st.typeid))
    CUDA.synchronize()
    tid_0based = UInt32.(tid_host .- 1)

    GSDFiles.write_configuration_step!(h, UInt64(step))
    GSDFiles.write_configuration_dimensions!(h, D)
    GSDFiles.write_configuration_box!(h, T.(box6))
    GSDFiles.write_particles_N!(h, N)
    GSDFiles.write_particles_types!(h, Vector{String}(types_names))
    GSDFiles.write_particles_typeid!(h, tid_0based)
    diam = _particle_property_values(diameter, tid_host, types_names, N, T;
                                     default_by_type=_ELEMENT_COVALENT_DIAMETER)
    GSDFiles.write_particles_diameter!(h, diam)
    if mass === nothing
        masses = if hasproperty(st, :mass_particle) && st.mass_particle !== nothing
            T.(Array(u(st.mass_particle)))
        else
            fill(T(st.mass), N)
        end
    else
        masses = _particle_property_values(mass, tid_host, types_names, N, T)
    end
    GSDFiles.write_particles_mass!(h, masses)
    charges = _particle_property_values(charge, tid_host, types_names, N, T)
    if charges === nothing && hasproperty(st, :charge) && st.charge !== nothing
        charges = T.(Array(u(st.charge)))
    end
    charges === nothing || GSDFiles.write_particles_charge!(h, charges)

    _write_solver_log_chunks!(h, st)

    GSDFiles.write_particles_position!(h, T.(posM))
    if write_velocities
        GSDFiles.write_particles_velocity!(h, T.(velM))
    end
    if write_forces
        GSDFiles.write_particles_force!(h, T.(frcM))
    end
    if write_virial
        _write_particles_virial!(h, virialM)
    end
    if write_unwrapped
        _write_unwrapped_position_chunk!(h, posM_unwrap, N, T)
    end

    _write_particle_images_chunk!(h, st, posM, posM_unwrap, write_unwrapped, tag, N, step)
    _write_bonded_topology_chunks!(h, st)
    _write_constraints_chunks!(h, st)

    # Extra Float64 log chunks (`name => values`), e.g. restart records.
    for (name, values) in logs
        data = Float64.(collect(values))
        GSDFiles.write_chunk_raw!(h.user, String(name); type_code=UInt8(10), N=length(data), M=1, data=data)
    end
    GSDFiles.end_frame!(h)
    if sync_on_write
        if isdefined(GSDFiles, :sync!)
            try
                GSDFiles.sync!(h)
            catch err
                @warn "GSD sync failed; file may be unreadable mid-run" error=err
            end
        else
            @warn "GSDFiles.sync! not available; file may be unreadable mid-run"
        end
    end
    return h
end
