# ==============================================================================
#   Workflow descriptors for long-range 1/r⁶ lattice dispersion
# ==============================================================================

"""
    DispersionForce

Abstract workflow descriptor of a long-range `1/r⁶` lattice-dispersion solver
([`DispersionESP`](@ref), [`DispersionPME`](@ref)). It complements a `LennardJones` force:
the Lennard-Jones c6 term is split into a short-range part (pair kernel) and a smooth
long-range part (mesh), so the dispersion tail is included exactly at any cutoff.
"""
abstract type DispersionForce <: Force end

"""
    DispersionESP(; real_cutoff, tolerance=1e-4, split_shape=nothing, window_shape=nothing,
                    order=nothing, mesh=nothing, mesh_spacing=nothing, influence=:optimal, alias_order=2)

C²-continuous prolate lattice dispersion (the dispersion analogue of `ESP(continuity=:c2)`):
the short-range part of `−c6/r⁶` and its first two derivatives vanish at `real_cutoff`, and a
C² prolate window spreads `√c6ᵢ` onto the mesh. `real_cutoff` must equal the (single)
`LennardJones` cutoff. Geometric c6 tables are split exactly; non-geometric (Lorentz–Berthelot)
tables put `√c6ᵢᵢ √c6ⱼⱼ` on the mesh and keep the residual `−(c6ᵢⱼ − √c6ᵢᵢ √c6ⱼⱼ)/r⁶` in real
space, C²-switched to zero between `lb_switch_fraction·real_cutoff` and `real_cutoff`.
Bonded (LJ-excluded) pairs are removed from the mesh too.

The default mesh spacing is `π r_c / u_disp` with `u_disp = u₀/0.78` (`u₀` the 1D bandlimit of
the split's prolate): `Φ̂₆(k)` lacks the `1/k²` damping of Coulomb, so its mainlobe must sit
well inside the window's alias-free band.
"""
@kwdef struct DispersionESP <: DispersionForce
    real_cutoff = nothing
    tolerance = 1e-4
    split_shape = nothing
    window_shape = nothing
    order = nothing
    kernel::Symbol = :b2
    mesh = nothing
    mesh_spacing = nothing
    influence::Symbol = :optimal
    alias_order::Int = 2
    lb_switch_fraction::Float64 = 0.85
    scaled_pairs = ()
end

"""
    DispersionPME(; real_cutoff, beta=nothing, real_space_tolerance=1e-4, mesh=nothing,
                    mesh_spacing=nothing, order=5, scaled_pairs=())

Gaussian (Essmann / Wennberg, GROMACS LJ-PME-style) lattice dispersion with B-spline
assignment, for cross-checks: `e^{−β²r²}(1 + β²r² + β⁴r⁴/2)/r⁶` in real space.
"""
@kwdef struct DispersionPME <: DispersionForce
    real_cutoff = nothing
    beta = nothing
    real_space_tolerance = 1e-4
    mesh = nothing
    mesh_spacing = nothing
    order::Int = 5
    scaled_pairs = ()
end

function _dispersion_cutoff(f::DispersionForce)
    f.real_cutoff === nothing && throw(ArgumentError("$(nameof(typeof(f))) requires `real_cutoff`."))
    return Float64(f.real_cutoff)
end

c2_dispersion_order_for_tolerance(eps::Real) =
    c2_esp_order_for_tolerance(clamp(Float64(eps) / 8.0, 1e-10, 0.5))

"""
    dispersion_spec(force, T=Float64) -> Electrostatics.DispersionSpec
"""
function dispersion_spec(f::DispersionESP, ::Type{T}=Float64) where {T<:AbstractFloat}
    rc = _dispersion_cutoff(f)
    f.kernel in (:b2, :slepian) ||
        throw(ArgumentError("DispersionESP kernel must be :b2 or :slepian; got :$(f.kernel)."))
    if f.split_shape === nothing || f.window_shape === nothing || f.order === nothing
        f.tolerance === nothing &&
            throw(ArgumentError("DispersionESP needs `tolerance`, or explicit `split_shape`, `window_shape` and `order`."))
    end
    eps = f.tolerance === nothing ? nothing : Float64(f.tolerance)
    f.influence in (:optimal, :deconvolution) ||
        throw(ArgumentError("DispersionESP influence must be :optimal or :deconvolution; got $(f.influence)."))
    if f.kernel === :b2
        P = f.order === nothing ? c2_dispersion_order_for_tolerance(eps) : Int(f.order)
        c = f.split_shape === nothing ? Electrostatics.fewest_pswf_c2_dispersion_shape(eps) : Float64(f.split_shape)
        eps_eff = eps === nothing ? nothing : clamp(eps / 8.0, 1e-10, 0.5)
        if 4 <= P <= 10
            win = f.window_shape === nothing ?
                  Electrostatics.b2_window_for_precision(P, eps_eff, T) :
                  Electrostatics.b2_window_for_precision(P, Float64(f.window_shape), T)
            s_star = eps_eff === nothing ? win.s_star : Electrostatics._si_s_star(P, eps_eff)
            spacing = (f.mesh === nothing && f.mesh_spacing === nothing) ? pi * rc / (c * s_star) : f.mesh_spacing
        else
            c1 = f.window_shape === nothing ? _slepian_c2_window_shape(eps, P, T) : Float64(f.window_shape)
            win = Electrostatics.C2ProlateWindow(P, c1)
            spacing = (f.mesh === nothing && f.mesh_spacing === nothing) ? pi * rc / (c / 0.78) : f.mesh_spacing
        end
        return Electrostatics.DispersionSpec(; real_cutoff=rc,
            split=Electrostatics.FewestPSWFC2DispersionSplit(rc, c),
            window=win,
            mesh=f.mesh, mesh_spacing=spacing,
            influence=f.influence === :optimal ? :c2_esp : :c2_esp_deconvolution, alias_order=f.alias_order,
            lb_switch_fraction=f.lb_switch_fraction)
    end
    c = f.split_shape === nothing ? Electrostatics.generalized_prolate_shape_for_tolerance(eps, 2) : Float64(f.split_shape)
    P = f.order === nothing ? _slepian_c2_order_for_tolerance(eps) : Int(f.order)
    c1 = f.window_shape === nothing ? _slepian_c2_window_shape(eps, P, T) : Float64(f.window_shape)
    u0 = Electrostatics.c2_dispersion_bandlimit(Electrostatics.GeneralizedProlateFunction(c, 2))
    spacing = (f.mesh === nothing && f.mesh_spacing === nothing) ? pi * rc / u0 : f.mesh_spacing
    return Electrostatics.DispersionSpec(; real_cutoff=rc,
        split=Electrostatics.C2ProlateDispersionSplit(rc, c),
        window=Electrostatics.C2ProlateWindow(P, c1),
        mesh=f.mesh, mesh_spacing=spacing,
        influence=f.influence === :optimal ? :c2_esp : :c2_esp_deconvolution, alias_order=f.alias_order,
        lb_switch_fraction=f.lb_switch_fraction)
end

function dispersion_spec(f::DispersionPME, ::Type{T}=Float64) where {T<:AbstractFloat}
    rc = _dispersion_cutoff(f)
    beta = f.beta !== nothing ? Float64(f.beta) :
           Electrostatics.dispersion_beta_from_tolerance(rc, Float64(f.real_space_tolerance))
    (f.mesh === nothing && f.mesh_spacing === nothing) &&
        throw(ArgumentError("DispersionPME requires `mesh` or `mesh_spacing`."))
    return Electrostatics.DispersionSpec(; real_cutoff=rc,
        split=Electrostatics.GaussianDispersionSplit(beta),
        window=Electrostatics.BSplineWindow(f.order),
        mesh=f.mesh, mesh_spacing=f.mesh_spacing, influence=:spme)
end

SimulationCore.attach_dispersion!(st::SimulationState{T}, f::DispersionForce) where {T} =
    SimulationCore.attach_dispersion!(st, dispersion_spec(f, T))

"""
    dispersion_from_settings(record, exceptions=()) -> DispersionForce

Rebuild the exact workflow descriptor from a settings record
(`Electrostatics.dispersion_settings_record`) and optional `(i, j, scale)`
exception triples; the stored mesh is used verbatim.
"""
function dispersion_from_settings(rec::AbstractVector{<:Real}, exceptions=())
    length(rec) >= 13 && rec[1] == 1.0 || throw(ArgumentError("Unsupported dispersion settings record."))
    method = Int(rec[2])
    rc = Float64(rec[3])
    mesh = (Int(rec[7]), Int(rec[8]), Int(rec[9]))
    pairs = isempty(exceptions) ? () :
        Tuple{Int32,Int32,Float64}[(Int32(e[1]), Int32(e[2]), Float64(e[3])) for e in exceptions]
    if method == 1
        return DispersionPME(; real_cutoff=rc, beta=Float64(rec[4]), real_space_tolerance=nothing,
                             mesh=mesh, order=Int(rec[5]), scaled_pairs=pairs)
    elseif method == 3 || method == 4
        return DispersionESP(; real_cutoff=rc, tolerance=nothing, split_shape=Float64(rec[4]), order=Int(rec[5]),
                             window_shape=Float64(rec[6]), kernel=:slepian, mesh=mesh, alias_order=Int(rec[10]),
                             influence=method == 3 ? :optimal : :deconvolution,
                             lb_switch_fraction=Float64(rec[13]), scaled_pairs=pairs)
    elseif method == 5 || method == 6
        return DispersionESP(; real_cutoff=rc, tolerance=nothing, split_shape=Float64(rec[4]), order=Int(rec[5]),
                             window_shape=Float64(rec[6]), kernel=:b2, mesh=mesh, alias_order=Int(rec[10]),
                             influence=method == 5 ? :optimal : :deconvolution,
                             lb_switch_fraction=Float64(rec[13]), scaled_pairs=pairs)
    end
    throw(ArgumentError("Unknown dispersion method code $(method)."))
end

"""
    dispersion_from_gsd(path; frame=nothing, step=nothing) -> DispersionForce or nothing

Descriptor of the lattice-dispersion solver (and any `log/dispersion/exceptions`)
recorded in a GSD frame (`nothing` if the frame carries no dispersion record).
`frame` is a strict 1-based frame index (`-1` or `nothing` = last); `step` selects
by `configuration/step`.
"""
function dispersion_from_gsd(path::AbstractString;
                             frame::Union{Nothing,Integer}=nothing,
                             step::Union{Nothing,Integer}=nothing)
    rec = read_gsd_log(path, "log/dispersion/settings"; frame=frame, step=step)
    rec === nothing && return nothing
    exc = read_gsd_log(path, "log/dispersion/exceptions"; frame=frame, step=step)
    triples = (exc === nothing || isempty(exc)) ? () :
              Tuple{Int32,Int32,Float64}[(Int32(exc[3k - 2]), Int32(exc[3k - 1]), Float64(exc[3k])) for k in 1:(length(exc) ÷ 3)]
    return dispersion_from_settings(rec, triples)
end

"""
    tune_dispersion(st, force::DispersionESP; target, reference_tolerance=max(target / 1000, 1e-8))
        -> (force, mesh, relative_force_error)

Measure the relative RMS force error of `force` on `st` against a tight `DispersionESP`
reference at the same cutoff, and return a `DispersionESP` descriptor whose measured error
is at or below `target` (using the coarsest mesh that meets `target`). Restores `st`'s
previous dispersion state before returning.
"""
function tune_dispersion(st::SimulationState{T}, force::DispersionESP; target::Real,
                         reference_tolerance::Real=max(Float64(target) / 1000, T === Float32 ? 1e-6 : 1e-8)) where {T}
    0 < target < 1 || throw(ArgumentError("tune_dispersion target must lie in (0, 1)."))
    st.rz === nothing && throw(ArgumentError("tune_dispersion needs a 3D state."))
    rc = _dispersion_cutoff(force)
    s0 = st.dispersion
    nb0 = st.nonbonded_backend
    function eval_forces(f)
        SimulationCore.attach_dispersion!(st, dispersion_spec(f, T))
        SimulationCore.evaluate_forces_into_f!(st, false)
        return (Float64.(Array(st.fx)), Float64.(Array(st.fy)), Float64.(Array(st.fz))),
               Electrostatics.solver_mesh(st.dispersion)
    end
    relerr(a, b) = begin
        num = Base.sum(abs2, a[1] .- b[1]) + Base.sum(abs2, a[2] .- b[2]) + Base.sum(abs2, a[3] .- b[3])
        den = Base.sum(abs2, b[1]) + Base.sum(abs2, b[2]) + Base.sum(abs2, b[3])
        den > 0 ? sqrt(num / den) : 0.0
    end
    try
        fref = DispersionESP(real_cutoff=rc, tolerance=Float64(reference_tolerance),
                             lb_switch_fraction=force.lb_switch_fraction)
        Fref, _ = eval_forces(fref)
        # Try candidate tolerances from loose to tight and pick the coarsest meeting `target`.
        cands = Float64[1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6]
        best = nothing
        for tol in cands
            f = DispersionESP(real_cutoff=rc, tolerance=tol, influence=force.influence,
                              alias_order=force.alias_order, lb_switch_fraction=force.lb_switch_fraction)
            try
                F, mesh = eval_forces(f)
                err = relerr(F, Fref)
                best = (force=f, mesh=mesh, relative_force_error=err)
                err <= Float64(target) && return best
            catch err
                err isa ArgumentError || rethrow()
            end
        end
        return best === nothing ? error("tune_dispersion could not evaluate any candidate tolerance.") : best
    finally
        if s0 === nothing
            SimulationCore.detach_dispersion!(st)
            nb0 === :ell && SimulationCore.set_nonbonded_backend!(st, :ell)
        else
            SimulationCore.attach_dispersion!(st, s0.spec)
        end
    end
end
