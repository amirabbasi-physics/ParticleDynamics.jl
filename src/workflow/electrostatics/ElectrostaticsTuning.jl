# -------------------------
# Measured accuracy targeting
# -------------------------

# Real space (cluster list on cluster-backend states) plus the mesh of `solver`.
function _scratch_eval!(buf, solver, st)
    fx, fy, fz, E, V, Vg = buf
    SimulationCore._scratch_real_space!(st, solver, fx, fy, fz, E, V, false)
    Electrostatics.compute_mesh!(solver, st.rx, st.ry, st.rz, st.charge, fx, fy, fz, E, Vg, false)
    return nothing
end

function _scratch_forces!(buf, solver, st)
    fx, fy, fz, _, _, _ = buf
    _scratch_eval!(buf, solver, st)
    return vcat(Float64.(Array(fx))', Float64.(Array(fy))', Float64.(Array(fz))')
end

function _solver_for(st::SimulationState{T,Tf}, spec) where {T,Tf}
    q = Array(st.charge)
    return Electrostatics.ElectrostaticsSolver(spec, Tf, st.box3, q, Tuple{Int32,Int32,Float64}[], collect(1:length(q)))
end

_with_mesh(f::PME, mesh) = PME(; (k => getfield(f, k) for k in fieldnames(PME))..., mesh=mesh, mesh_spacing=nothing)
_with_mesh(f::PPPM, mesh) = PPPM(; (k => getfield(f, k) for k in fieldnames(PPPM))..., mesh=mesh, mesh_spacing=nothing)
_with_mesh(f::USeries, mesh) = USeries(; (k => getfield(f, k) for k in fieldnames(USeries))..., mesh=mesh, mesh_spacing=nothing)

"""
    tune_electrostatics(st, force; target, reference_tolerance=target/1000,
                        max_mesh=512, spacings=nothing) -> NamedTuple

Choose the cheapest accuracy setting of `force` that meets a *measured*
relative RMS force error `target` on the charges and coordinates of `st`
(a state whose neighbor list covers `force.real_cutoff`).

With `objective=:time` the search is over every knob that keeps the real-space
cutoff, and the *fastest complete force evaluation* of `st` (its own vdW
term and nonbonded backend included) that meets `target` wins:
* PME and PPPM: assignment order (`orders`, default 4–6 for PME and 5–7 for
  PPPM), the Ewald α through the real-space tail (`real_space_tolerances`,
  default `target × (0.01, 0.03, 0.1, 0.3)`) and the coarsest passing mesh
  spacing for each pair;
* ESP: the tolerance ε and the window width (default width and one point
  narrower or wider, within the shape's bound).

The error is measured on the Coulomb forces through the state's force path
(forces without electrostatics are subtracted), against an ESP reference at
`reference_tolerance` (Float64 states) or an order-6 PME on a grid of
spacing r_c/14 (Float32 states, ~5e-6 accurate). The state's solver is restored afterwards. Returns
`(force, error, time_ms, mesh, candidates)`, where `candidates` lists every
passing setting with its error and time.

The reference is an ESP solve at the same cutoff with prolate tolerance
`reference_tolerance`; ESP converges at fixed cutoff, so it reuses the
state's neighbor list. For [`PME`](@ref) and [`PPPM`](@ref) the mesh spacing
is refined (cutoff, `alpha`/`real_space_tolerance` and `order` are kept). For
[`ESP`](@ref) the tolerance ε is tightened with the paper's rules for shape,
width and spacing; refining an ESP mesh alone saturates near ε.

Returns `(force, error, time_ms, mesh, reference_error_bound)`. `force` is an
explicit descriptor (fixed `mesh`, no hidden retuning), `error` the measured
error against the reference, `time_ms` the median force-call time and
`reference_error_bound` the reference's own measured change when ε is
halved. Electrostatic exceptions are not included in the comparison (they are
identical for every candidate).
"""
function tune_electrostatics(st::SimulationState{T,Tf}, force::ElectrostaticsForce; target::Real,
                             reference_tolerance::Real=target / 1000, max_mesh::Integer=512,
                             spacings=nothing, objective::Symbol=:mesh, orders=nothing,
                             real_space_tolerances=nothing) where {T,Tf}
    st.charge === nothing && throw(ArgumentError("tune_electrostatics needs a charged state."))
    st.rz === nothing && throw(ArgumentError("tune_electrostatics needs a 3D state."))
    objective in (:mesh, :time) || throw(ArgumentError("objective must be :mesh or :time."))
    objective === :time && return _tune_for_time(st, force; target=Float64(target),
                                                 reference_tolerance=Float64(reference_tolerance),
                                                 max_mesh=Int(max_mesh), orders=orders,
                                                 tails=real_space_tolerances)
    N = length(st.rx)
    buf = (CUDA.zeros(Tf, N), CUDA.zeros(Tf, N), CUDA.zeros(Tf, N), CUDA.zeros(Tf, N),
           CUDA.zeros(Tf, N, 6), CUDA.zeros(Tf, 6))
    rc = Float64(force.real_cutoff)
    pref = Float64(force.coulomb_prefactor)
    box = Float64.(st.box3)
    refspec(eps) = electrostatics_spec(ESP(coulomb_prefactor=pref, relative_permittivity=force.relative_permittivity,
                                           real_cutoff=rc, tolerance=eps, continuity=:c2, net_charge=:background), Tf)
    Fref = _scratch_forces!(buf, _solver_for(st, refspec(reference_tolerance)), st)
    Fref2 = _scratch_forces!(buf, _solver_for(st, refspec(reference_tolerance / 2)), st)
    GC.gc()
    rel(F) = sqrt(Base.sum(abs2, F .- Fref) / Base.sum(abs2, Fref))
    ref_bound = rel(Fref2)
    function trial(f)
        spec = electrostatics_spec(f, Tf; box=box, n_atoms=N)
        maximum(Electrostatics.resolve_mesh(spec, box)) > max_mesh && return nothing
        solver = _solver_for(st, spec)
        err = rel(_scratch_forces!(buf, solver, st))
        return (solver=solver, err=err, mesh=Electrostatics.solver_mesh(solver))
    end
    chosen = nothing
    if force isa ESP
        for eps in Float64(target) .* (0.75 .^ (0:16))
            f = ESP(; (k => getfield(force, k) for k in fieldnames(ESP))..., tolerance=eps,
                    split_shape=nothing, window_shape=nothing, order=nothing, mesh=nothing, mesh_spacing=nothing)
            r = trial(f)
            r === nothing && break
            if r.err <= target
                spec = electrostatics_spec(f, Tf)
                chosen = (force=ESP(; (k => getfield(f, k) for k in fieldnames(ESP))..., tolerance=nothing,
                                    split_shape=spec.split.shape, window_shape=spec.window.shape,
                                    order=spec.window.order, mesh=r.mesh, mesh_spacing=nothing),
                          r...)
                break
            end
            GC.gc()
        end
    else
        hs = spacings === nothing ? (minimum(box) / 8) .* (0.9 .^ (0:60)) : spacings
        for h in hs
            f = _with_mesh(force, nothing)
            f = typeof(force)(; (k => getfield(f, k) for k in fieldnames(typeof(force)))..., mesh=nothing, mesh_spacing=h)
            r = trial(f)
            r === nothing && break
            if r.err <= target
                chosen = (force=_with_mesh(force, r.mesh), r...)
                break
            end
            GC.gc()
        end
    end
    chosen === nothing &&
        throw(ArgumentError("No setting within max_mesh=$(max_mesh) reaches the target $(target); increase the order, the cutoff or max_mesh."))
    solver = chosen.solver
    call() = _scratch_eval!(buf, solver, st)
    call(); call()
    ts = sort!([1e3 * CUDA.@elapsed(call()) for _ in 1:15])
    return (force=chosen.force, error=chosen.err, time_ms=ts[8], mesh=chosen.mesh, reference_error_bound=ref_bound)
end

# -------------------------
# Time-optimal tuning through the state's own force path
# -------------------------

# Evaluations run on the device engine (an evaluation-only engine per configuration).
function _state_forces(st::SimulationState)
    SimulationCore.invalidate_forces!(st)
    SimulationCore.evaluate_current_configuration!(st, false)
    return vcat(Float64.(Array(st.fx))', Float64.(Array(st.fy))', Float64.(Array(st.fz))')
end

function _state_time_ms(st::SimulationState; reps::Integer=11)
    call() = (SimulationCore.invalidate_forces!(st); SimulationCore.evaluate_current_configuration!(st, false))
    call(); call(); CUDA.synchronize()
    ts = sort!([1e3 * CUDA.@elapsed(call()) for _ in 1:reps])
    return ts[cld(reps, 2)]
end

function _rebuild_force(f::ElectrostaticsForce; kw...)
    F = typeof(f)
    return F(; (k => getfield(f, k) for k in fieldnames(F))..., kw...)
end

function _tune_for_time(st::SimulationState{T,Tf}, force::ElectrostaticsForce; target::Float64,
                        reference_tolerance::Float64, max_mesh::Int, orders, tails) where {T,Tf}
    s0 = st.electrostatics
    exc = s0 === nothing ? Tuple{Int32,Int32,Float64}[] : copy(s0.exceptions)
    spec0 = s0 === nothing ? nothing : s0.spec
    rc = Float64(force.real_cutoff)
    box = Float64.(st.box3)
    attach(spec) = SimulationCore.attach_electrostatics!(st, spec; exceptions=exc)
    try
        s0 === nothing || SimulationCore.detach_electrostatics!(st)
        Fnb = _state_forces(st)
        # Reference: tight ESP in Float64. Float32 forces reach ~2e-6 at best
        # whatever the tolerance, so there the reference is an order-6 PME on a
        # fine grid (~5e-6 in Float32).
        refforce = Tf === Float64 ?
            ESP(coulomb_prefactor=force.coulomb_prefactor, relative_permittivity=force.relative_permittivity,
                real_cutoff=rc, tolerance=reference_tolerance, continuity=:c2, net_charge=:background) :
            PME(coulomb_prefactor=force.coulomb_prefactor, relative_permittivity=force.relative_permittivity,
                real_cutoff=rc, real_space_tolerance=1e-7, order=6, mesh_spacing=rc / 14, net_charge=:background)
        attach(electrostatics_spec(refforce, Tf))
        Fref = _state_forces(st) .- Fnb
        den = sqrt(Base.sum(abs2, Fref))
        err_of(F) = sqrt(Base.sum(abs2, F .- Fnb .- Fref)) / den
        candidates = NamedTuple[]
        function trial(f)
            spec = electrostatics_spec(f, Tf; box=box, n_atoms=length(st.rx))
            maximum(Electrostatics.resolve_mesh(spec, box)) > max_mesh && return nothing
            attach(spec)
            err = err_of(_state_forces(st))
            return (err=err, mesh=Electrostatics.solver_mesh(st.electrostatics))
        end
        record!(f, r) = push!(candidates, (force=f, error=r.err, mesh=r.mesh, time_ms=_state_time_ms(st)))
        if force isa ESP
            eps_list = target .* (0.75 .^ (0:16))
            is_c2 = force.continuity === :c2
            P0 = is_c2 ? c2_esp_order_for_tolerance(target) : esp_order_for_tolerance(target)
            Ps = orders === nothing ? (P0 - 1, P0, P0 + 1) : Tuple(orders)
            for P in Ps
                P >= 3 || continue
                for eps in eps_list
                    if is_c2
                        if force.kernel === :slepian || !(4 <= P <= 10)
                            shape = Electrostatics.generalized_prolate_shape_for_tolerance(eps / 2, 3)
                            P <= Electrostatics.max_c2_prolate_order(shape) || continue
                        end
                    else
                        shape = Electrostatics.prolate_shape_for_tolerance(eps / 2)
                        P <= Electrostatics.max_prolate_order(shape) || continue
                    end
                    f = _rebuild_force(force; tolerance=eps, split_shape=nothing, window_shape=nothing,
                                       order=P, mesh=nothing, mesh_spacing=nothing)
                    r = trial(f)
                    r === nothing && break
                    if r.err <= target
                        record!(f, r)
                        break
                    end
                end
            end
        else
            Ps = orders === nothing ? (force isa PME ? (4, 5, 6) : (5, 6, 7)) : Tuple(orders)
            tl = tails === nothing ? target .* (0.01, 0.03, 0.1, 0.3) : Tuple(tails)
            for P in Ps, tail in tl
                alpha = Electrostatics.alpha_from_tolerance(rc, tail)
                for h in (rc / 2) .* (0.9 .^ (0:40))
                    f = _rebuild_force(force; alpha=alpha, real_space_tolerance=nothing, order=P,
                                       mesh=nothing, mesh_spacing=h)
                    r = trial(f)
                    r === nothing && break
                    if r.err <= target
                        record!(_rebuild_force(f; mesh=r.mesh, mesh_spacing=nothing), r)
                        break
                    end
                end
            end
        end
        isempty(candidates) &&
            throw(ArgumentError("No setting within max_mesh=$(max_mesh) reaches the target $(target) on this state."))
        best = candidates[argmin([c.time_ms for c in candidates])]
        return (force=best.force, error=best.error, time_ms=best.time_ms, mesh=best.mesh,
                candidates=sort!(candidates; by=c -> c.time_ms))
    finally
        spec0 === nothing ? SimulationCore.detach_electrostatics!(st) : attach(spec0)
    end
end
