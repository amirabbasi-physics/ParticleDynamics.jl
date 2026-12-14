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
    lattice::Symbol = :sc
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

"""
    DispersionUSeries(; real_cutoff, tolerance=1e-4, base=nothing, continuity=:c1,
                        mesh=nothing, mesh_spacing=nothing, order=4, window=:bspline,
                        influence=:optimal, alias_order=2, lb_switch_fraction=0.85,
                        scaled_pairs=())

Predescu–Shaw u-series `1/r⁶` lattice dispersion descriptor (`USeriesDispersionSplit`).
"""
@kwdef struct DispersionUSeries <: DispersionForce
    real_cutoff = nothing
    tolerance = 1e-4
    base = nothing
    continuity::Symbol = :c1
    mesh = nothing
    mesh_spacing = nothing
    order::Int = 4
    window::Symbol = :bspline
    influence::Symbol = :optimal
    alias_order::Int = 2
    lb_switch_fraction::Float64 = 0.85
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
function dispersion_spec(f::DispersionESP, ::Type{T}=Float64; box=nothing) where {T<:AbstractFloat}
    rc = _dispersion_cutoff(f)
    f.lattice in (:sc, :bcc) ||
        throw(ArgumentError("DispersionESP lattice must be :sc or :bcc; got :$(f.lattice)."))
    f.kernel in (:b2, :slepian) ||
        throw(ArgumentError("DispersionESP kernel must be :b2 or :slepian; got :$(f.kernel)."))
    if f.lattice === :bcc
        eps = f.tolerance === nothing ? 1e-4 : Float64(f.tolerance)
        f.influence in (:optimal, :deconvolution) ||
            throw(ArgumentError("DispersionESP influence must be :optimal or :deconvolution; got $(f.influence)."))
        win = _bcc_default_window(T, f.order, clamp(eps / 8.0, 1e-10, 0.5))
        c = f.split_shape === nothing ? Electrostatics.fewest_pswf_c2_dispersion_shape(eps) : Float64(f.split_shape)
        base_split = Electrostatics.FewestPSWFC2DispersionSplit(rc, c)
        split = (box !== nothing && f.mesh !== nothing) ?
                Electrostatics.make_bcc_dispersion_split(Tuple(Float64.(box)), rc, f.mesh; base_split=base_split, window=win, alias_order=f.alias_order) :
                base_split
        spacing = (f.mesh === nothing && f.mesh_spacing === nothing) ? pi * rc / (c / 0.78) : f.mesh_spacing
        return Electrostatics.DispersionSpec(; real_cutoff=rc, split=split, window=win,
            mesh=f.mesh, mesh_spacing=spacing,
            influence=:bcc, alias_order=f.alias_order,
            lb_switch_fraction=f.lb_switch_fraction, lattice=:bcc)
    end
    if f.split_shape === nothing || f.window_shape === nothing || f.order === nothing
        f.tolerance === nothing &&
            throw(ArgumentError("DispersionESP needs `tolerance`, or explicit `split_shape`, `window_shape` and `order`."))
    end
    eps = f.tolerance === nothing ? nothing : Float64(f.tolerance)
    f.influence in (:optimal, :deconvolution) ||
        throw(ArgumentError("DispersionESP influence must be :optimal or :deconvolution; got $(f.influence)."))
    if f.kernel === :b2
        P = f.order === nothing ? c2_dispersion_order_for_tolerance(eps) : Int(f.order)
        if f.mesh !== nothing && box !== nothing && f.split_shape === nothing &&
           f.window_shape === nothing && eps !== nothing && 4 <= P <= 10
            inv = Electrostatics.solve_c2_b2_dispersion_for_grid(f.mesh, box, rc, P, eps, T)
            return Electrostatics.DispersionSpec(; real_cutoff=rc,
                split=inv.split, window=inv.window,
                mesh=f.mesh, mesh_spacing=nothing,
                influence=f.influence === :optimal ? :c2_esp : :c2_esp_deconvolution, alias_order=f.alias_order,
                lb_switch_fraction=f.lb_switch_fraction)
        end
        c = f.split_shape === nothing ? Electrostatics.fewest_pswf_c2_dispersion_shape(eps) : Float64(f.split_shape)
        eps_mesh = eps === nothing ? nothing : clamp(eps / 8.0, 1e-10, 0.5)
        if 4 <= P <= 10
            win = f.window_shape === nothing ?
                  Electrostatics.b2_window_for_precision(P, eps_mesh, T) :
                  Electrostatics.b2_window_for_precision(P, Float64(f.window_shape), T)
            spacing = (f.mesh === nothing && f.mesh_spacing === nothing) ? pi * rc / (c * win.s_star) : f.mesh_spacing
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

function dispersion_spec(f::DispersionUSeries, ::Type{T}=Float64; box=nothing) where {T<:AbstractFloat}
    rc = _dispersion_cutoff(f)
    f.continuity in (:c0, :c1, :c2) ||
        throw(ArgumentError("DispersionUSeries continuity must be :c0, :c1, or :c2; got :$(f.continuity)."))
    f.influence in (:optimal, :deconvolution) ||
        throw(ArgumentError("DispersionUSeries influence must be :optimal or :deconvolution; got :$(f.influence)."))
    isdefined(Electrostatics, :USeriesDispersionSplit) ||
        throw(ArgumentError("DispersionUSeries requires Electrostatics.USeriesDispersionSplit to be loaded."))
    split = if f.base !== nothing
        Electrostatics.USeriesDispersionSplit(rc; base=Float64(f.base), continuity=f.continuity)
    elseif f.tolerance !== nothing
        Electrostatics.useries_dispersion_for_tolerance(rc, Float64(f.tolerance); continuity=f.continuity)
    else
        Electrostatics.USeriesDispersionSplit(rc; continuity=f.continuity)
    end
    win = _resolve_workflow_window(f.window, f.order, f.tolerance === nothing ? 1e-4 : Float64(f.tolerance), T)
    spacing = (f.mesh === nothing && f.mesh_spacing === nothing) ? (1.25 * split.sigma) : f.mesh_spacing
    infl = f.influence === :optimal ? :useries : :useries_deconvolution
    return Electrostatics.DispersionSpec(; real_cutoff=rc, split=split, window=win,
        mesh=f.mesh, mesh_spacing=spacing, influence=infl, alias_order=f.alias_order,
        lb_switch_fraction=f.lb_switch_fraction)
end

function SimulationCore.attach_dispersion!(st::SimulationState{T,Tf}, f::DispersionForce) where {T,Tf}
    spec = (f isa DispersionESP || f isa DispersionUSeries) ?
           dispersion_spec(f, Tf; box=st.box3) :
           dispersion_spec(f, Tf)
    return SimulationCore.attach_dispersion!(st, spec)
end

function _cogridded_esp_specs(eforce, dforce, elec_spec, disp_spec, box_lengths, ::Type{T}) where {T<:AbstractFloat}
    (eforce isa ESP && dforce isa DispersionESP) || return elec_spec, disp_spec, false
    eforce.lattice === dforce.lattice || return elec_spec, disp_spec, false
    (eforce.lattice === :bcc || eforce.continuity === :c2) || return elec_spec, disp_spec, false
    (eforce.mesh === nothing && dforce.mesh === nothing &&
     eforce.order === nothing && dforce.order === nothing &&
     eforce.window_shape === nothing && dforce.window_shape === nothing) || return elec_spec, disp_spec, false
    Kq = Electrostatics.resolve_mesh(elec_spec, box_lengths)
    Kd = Electrostatics.resolve_mesh(disp_spec, box_lengths)
    K = max.(Kq, Kd)
    win = if eforce.lattice === :bcc
        elec_spec.window
    else
        P = max(elec_spec.window.order, disp_spec.window.order)
        c1 = max(elec_spec.window.shape, disp_spec.window.shape)
        (elec_spec.window isa Electrostatics.B2ProlateWindow && disp_spec.window isa Electrostatics.B2ProlateWindow) ?
            Electrostatics.b2_window_for_precision(P, c1, T) : Electrostatics.C2ProlateWindow(P, c1)
    end
    new_elec = Electrostatics.ElectrostaticsSpec(;
        coulomb_prefactor=elec_spec.coulomb_prefactor,
        relative_permittivity=elec_spec.relative_permittivity,
        real_cutoff=elec_spec.real_cutoff, split=elec_spec.split, window=win,
        mesh=K, influence=elec_spec.influence, alias_order=elec_spec.alias_order,
        net_charge=elec_spec.net_charge, boundary=elec_spec.boundary,
        real_space_modifier=elec_spec.real_space_modifier,
        net_charge_tolerance=elec_spec.net_charge_tolerance, lattice=eforce.lattice)
    new_disp = Electrostatics.DispersionSpec(;
        real_cutoff=disp_spec.real_cutoff, split=disp_spec.split, window=win,
        mesh=K, influence=disp_spec.influence, alias_order=disp_spec.alias_order,
        real_space_modifier=disp_spec.real_space_modifier,
        lb_switch_fraction=disp_spec.lb_switch_fraction, lattice=dforce.lattice)
    return new_elec, new_disp, true
end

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
function tune_dispersion(st::SimulationState{T,Tf}, force::DispersionESP; target::Real,
                         reference_tolerance::Real=max(Float64(target) / 1000, Tf === Float32 ? 1e-6 : 1e-8)) where {T,Tf}
    0 < target < 1 || throw(ArgumentError("tune_dispersion target must lie in (0, 1)."))
    st.rz === nothing && throw(ArgumentError("tune_dispersion needs a 3D state."))
    rc = _dispersion_cutoff(force)
    s0 = st.dispersion
    nb0 = st.nonbonded_backend
    function eval_forces(f)
        SimulationCore.attach_dispersion!(st, dispersion_spec(f, Tf))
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
                             kernel=force.kernel, lb_switch_fraction=force.lb_switch_fraction)
        Fref, _ = eval_forces(fref)
        # Try candidate tolerances from loose to tight and pick the coarsest meeting `target`.
        cands = Float64[1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6]
        best = nothing
        for tol in cands
            f = DispersionESP(real_cutoff=rc, tolerance=tol, kernel=force.kernel, lattice=force.lattice,
                              influence=force.influence, alias_order=force.alias_order,
                              lb_switch_fraction=force.lb_switch_fraction)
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
