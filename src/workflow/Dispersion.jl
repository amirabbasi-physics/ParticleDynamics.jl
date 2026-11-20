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
C² prolate window spreads `√c6ᵢ` onto the mesh. `real_cutoff` must equal the `LennardJones`
cutoff; c6 must mix geometrically (one `LennardJones` epsilon/sigma, or a `PairTable` whose c6
factorises). Bonded (LJ-excluded) pairs are removed from the mesh too.
"""
@kwdef struct DispersionESP <: DispersionForce
    real_cutoff = nothing
    tolerance = 1e-4
    split_shape = nothing
    window_shape = nothing
    order = nothing
    mesh = nothing
    mesh_spacing = nothing
    influence::Symbol = :optimal
    alias_order::Int = 2
end

"""
    DispersionPME(; real_cutoff, beta=nothing, real_space_tolerance=1e-4, mesh=nothing,
                    mesh_spacing=nothing, order=5)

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
end

function _dispersion_cutoff(f::DispersionForce)
    f.real_cutoff === nothing && throw(ArgumentError("$(nameof(typeof(f))) requires `real_cutoff`."))
    return Float64(f.real_cutoff)
end

"""
    dispersion_spec(force, T=Float64) -> Electrostatics.DispersionSpec
"""
function dispersion_spec(f::DispersionESP, ::Type{T}=Float64) where {T<:AbstractFloat}
    rc = _dispersion_cutoff(f)
    if f.split_shape === nothing || f.window_shape === nothing || f.order === nothing
        f.tolerance === nothing &&
            throw(ArgumentError("DispersionESP needs `tolerance`, or explicit `split_shape`, `window_shape` and `order`."))
    end
    eps = f.tolerance === nothing ? nothing : Float64(f.tolerance)
    c = f.split_shape === nothing ? Electrostatics.generalized_prolate_shape_for_tolerance(eps, 2) : Float64(f.split_shape)
    P = f.order === nothing ? c2_esp_order_for_tolerance(eps) : Int(f.order)
    c1 = f.window_shape === nothing ? c2_esp_window_shape(eps, P, T) : Float64(f.window_shape)
    u0 = Electrostatics.generalized_prolate_bandlimit(Electrostatics.GeneralizedProlateFunction(c, 2))
    spacing = (f.mesh === nothing && f.mesh_spacing === nothing) ? pi * rc / u0 : f.mesh_spacing
    f.influence in (:optimal, :deconvolution) ||
        throw(ArgumentError("DispersionESP influence must be :optimal or :deconvolution; got $(f.influence)."))
    return Electrostatics.DispersionSpec(; real_cutoff=rc,
        split=Electrostatics.C2ProlateDispersionSplit(rc, c),
        window=Electrostatics.C2ProlateWindow(P, c1),
        mesh=f.mesh, mesh_spacing=spacing,
        influence=f.influence === :optimal ? :c2_esp : :c2_esp_deconvolution, alias_order=f.alias_order)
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
