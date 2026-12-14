using ..Electrostatics

"""
    ElectrostaticsForce

Abstract workflow descriptor of a long-range Coulomb solver ([`PME`](@ref),
[`PPPM`](@ref), [`ESP`](@ref)). At most one may be active, alongside at most
one short-range vdW force and one bonded force.
"""
abstract type ElectrostaticsForce <: Force end

"""
    PME(; coulomb_prefactor, real_cutoff, alpha=nothing, real_space_tolerance=nothing,
          mesh=nothing, mesh_spacing=nothing, order=4, relative_permittivity=1.0,
          net_charge=:error, boundary=:tin_foil, real_space_modifier=:none,
          exclusions=:topology, exclude_bonded=false, scaled_pairs=(),
          pairs=:neighborlist, neighborlist=nothing)

Smooth particle-mesh Ewald (Essmann et al. 1995) with analytic
differentiation, computed entirely on the GPU.

Units are the caller's: `U = C qᵢqⱼ/r` with
`C = coulomb_prefactor / relative_permittivity`, so `coulomb_prefactor` carries
`E·L/Q²` (≈138.935458 for nm/kJ mol⁻¹/e, ≈14.399645 for Å/eV/e, or 1 in
reduced units). `alpha` is in inverse length units; alternatively
`real_space_tolerance` sets it from `erfc(α r_c) = tol` (a real-space potential
tail criterion, not a force error). `mesh=(K₁,K₂,K₃)` or `mesh_spacing` (FFT
friendly sizes are chosen) and the B-spline `order` (stencil width) set the
reciprocal accuracy.

Exceptions: `exclusions=:topology` excludes `Topology.exclusions` pairs (scale
0); `exclude_bonded=true` also excludes bonded pairs; `scaled_pairs` lists
`(i, j, coul_scale)` triples (LJ unchanged, `1.0`) or `(i, j, coul_scale, lj_scale)`
4-tuples (per-pair 1–4 Coulomb and Lennard-Jones scaling, e.g. `(i, j, 1/1.2, 0.5)`
for AMBER) and overrides the other two. Each exception removes or scales the
pair's minimum-image interaction while its periodic images remain.

`net_charge=:error` rejects charged systems; `:background` adds a uniform
neutralising background (energy and virial, no force).

`real_space_modifier=:potential_shift` subtracts the short-range pair energy at
the cutoff from every non-excluded pair inside it (energy only; forces are
unchanged), matching the GROMACS `coulomb-modifier = Potential-shift`
Hamiltonian; the default `:none` is the unshifted Ewald sum.
"""
@kwdef struct PME <: ElectrostaticsForce
    coulomb_prefactor = nothing
    real_cutoff = nothing
    alpha = nothing
    real_space_tolerance = nothing
    mesh = nothing
    mesh_spacing = nothing
    order::Int = 4
    window::Symbol = :default
    relative_permittivity = 1.0
    net_charge::Symbol = :error
    boundary::Symbol = :tin_foil
    real_space_modifier::Symbol = :none
    exclusions = :topology
    exclude_bonded::Bool = false
    scaled_pairs = ()
    pairs::Symbol = :neighborlist
    neighborlist = nothing
end

"""
    PPPM(; coulomb_prefactor, real_cutoff, alpha=nothing, real_space_tolerance=nothing,
           mesh=nothing, mesh_spacing=nothing, order=5, differentiation=:ad,
           alias_order=2, kwargs...)

Particle–particle particle–mesh (P3M) with the Hockney–Eastwood optimal
influence function for B-spline assignment. `differentiation=:ad` uses
analytic gradients of the assignment weights (one forward and one inverse
transform, influence function optimised for AD); `:ik` forms the electric
field in reciprocal space (one forward and three inverse transforms). Alias
sums run over `|n| ≤ alias_order` images per dimension. All other keywords
match [`PME`](@ref).

The ik forces are not the exact gradient of the reported mesh energy; the
energy and virial are those of the discrete influence function.
"""
@kwdef struct PPPM <: ElectrostaticsForce
    coulomb_prefactor = nothing
    real_cutoff = nothing
    alpha = nothing
    real_space_tolerance = nothing
    mesh = nothing
    mesh_spacing = nothing
    order::Int = 5
    window::Symbol = :default
    differentiation::Symbol = :ad
    alias_order::Int = 2
    relative_permittivity = 1.0
    net_charge::Symbol = :error
    boundary::Symbol = :tin_foil
    real_space_modifier::Symbol = :none
    exclusions = :topology
    exclude_bonded::Bool = false
    scaled_pairs = ()
    pairs::Symbol = :neighborlist
    neighborlist = nothing
end

"""
    ESP(; coulomb_prefactor, real_cutoff, tolerance=1e-4, split_shape=nothing,
          window_shape=nothing, order=nothing, mesh=nothing, mesh_spacing=nothing,
          kwargs...)

Ewald summation with prolates (Liang, Lu, Barnett, Greengard & Jiang 2026):
the Gaussian split is replaced by one built from the prolate spheroidal wave
function ψ₀ᶜ, and B-spline assignment by a prolate window of width `order`
grid points. The real-space part vanishes exactly at `real_cutoff`.

Defaults follow the paper's selection rules for a target relative force error
`tolerance` ε: `split_shape` c with `ψ₀ᶜ(1) = ε` (L²-normalised),
`window_shape` from `ε/2`, `order` from Table 2 of the paper (5, 5, 6, 7, 8 for
ε = 1e-3, 5e-4, 1e-4, 5e-5, 1e-5), and `mesh_spacing = π r_c / c`. All
dimensionless shapes are distinct from the Gaussian `alpha` (inverse length).
Treat the defaults as starting points and measure the error for production
settings.

The default `window_shape` also depends on the precision of the state. A
window that decays below `0.02 eps(T)^(2/3)` at the mesh Nyquist frequency
(4.8e-7 in Float32, 7.3e-13 in Float64) lets round-off into the mesh forces,
so where the `ε/2` shape falls below that bound the default is the smallest
shape that meets it, at the same `order`. This happens in Float32 for
ε ≈ 3.3e-5–4.5e-5 and below ε ≈ 6e-6, and in Float64 from ε ≈ 3e-9 downward. The solver
refuses an explicit window below the bound. Float32 forces reach about 2e-6
relative accuracy at best; a tighter `tolerance` needs a Float64 state.

`influence=:optimal` (default) uses the analytic-differentiation optimal
influence function with alias sums over `|n| ≤ alias_order` images of the
prolate window transform, which compensates the aliasing of the truncated
window. `influence=:deconvolution` uses the plain window deconvolution
`ĝ/φ̂²` of the paper's equation (9). The remaining keywords match [`PME`](@ref) (`alpha`/
`real_space_tolerance` do not apply).
"""
@kwdef struct ESP <: ElectrostaticsForce
    coulomb_prefactor = nothing
    real_cutoff = nothing
    tolerance = 1e-4
    split_shape = nothing
    window_shape = nothing
    order = nothing
    continuity::Symbol = :c0
    kernel::Symbol = :b2
    window::Symbol = :default
    lattice::Symbol = :sc
    influence::Symbol = :optimal
    alias_order::Int = 2
    mesh = nothing
    mesh_spacing = nothing
    relative_permittivity = 1.0
    net_charge::Symbol = :error
    boundary::Symbol = :tin_foil
    real_space_modifier::Symbol = :none
    exclusions = :topology
    exclude_bonded::Bool = false
    scaled_pairs = ()
    pairs::Symbol = :neighborlist
    neighborlist = nothing
end

"""
    USeries(; coulomb_prefactor, real_cutoff, tolerance=1e-4, base=nothing,
              continuity=:c1, table=nothing, order=4, window=:bspline,
              influence=:optimal, convolution=:fft, alias_order=2,
              mesh=nothing, mesh_spacing=nothing, kwargs...)

Predescu–Shaw u-series long-range electrostatics descriptor (Predescu et al.,
*J. Chem. Phys.* 152, 084113 (2020)): represents `1/r` as a geometric sum of
Gaussians with exact `C⁰`/`C¹`/`C²` compact real-space truncation at `real_cutoff`,
paired with B-spline, `B₂*g`, or Midtown spreading/interpolation windows and
standard FFT (`:fft`), 1D-factored k-space (`:factored`), or direct real-space
separable (`:separable`) convolution.
"""
@kwdef struct USeries <: ElectrostaticsForce
    coulomb_prefactor = nothing
    real_cutoff = nothing
    tolerance = 1e-4
    base = nothing
    continuity::Symbol = :c1
    table = nothing
    order::Int = 4
    window::Symbol = :bspline
    influence::Symbol = :optimal
    convolution::Symbol = :fft
    alias_order::Int = 2
    mesh = nothing
    mesh_spacing = nothing
    relative_permittivity = 1.0
    net_charge::Symbol = :error
    boundary::Symbol = :tin_foil
    real_space_modifier::Symbol = :none
    exclusions = :topology
    exclude_bonded::Bool = false
    scaled_pairs = ()
    pairs::Symbol = :neighborlist
    neighborlist = nothing
end

const _WORKFLOW_WINDOWS = (
    :default, :bspline, :b2,
    :midtown_32, :midtown_56, :midtown_88, :midtown_quad4, :midtown_quad6,
)
@inline _is_midtown_cubes(w::Symbol) = w in (:midtown_32, :midtown_56, :midtown_88)
@inline _is_midtown_window(w::Symbol) = w in (:midtown_32, :midtown_56, :midtown_88, :midtown_quad4, :midtown_quad6)
@inline _midtown_window_order(w::Symbol) = w in (:midtown_88, :midtown_quad6) ? 6 : 4
@inline function _midtown_node_count(w::Symbol)
    w === :midtown_32 && return 32
    w === :midtown_56 && return 56
    w === :midtown_88 && return 88
    w === :midtown_quad4 && return 64
    w === :midtown_quad6 && return 216
    throw(ArgumentError("Not a Midtown window symbol: :$(w)."))
end

function _resolve_workflow_window(win_sym::Symbol, order::Int, tol::Float64, ::Type{T};
                                  differentiation::Symbol=:ad) where {T<:AbstractFloat}
    win_sym in _WORKFLOW_WINDOWS ||
        throw(ArgumentError("Unsupported window :$(win_sym); expected one of $(_WORKFLOW_WINDOWS)."))
    (win_sym === :default || win_sym === :bspline) && return Electrostatics.BSplineWindow(order)
    win_sym === :b2 && return Electrostatics.b2_window_for_precision(clamp(order, 4, 10), tol, T)
    if win_sym === :midtown_quad4 || win_sym === :midtown_quad6
        isdefined(Electrostatics, :MidtownQuadSWindow) ||
            throw(ArgumentError("window=:$(win_sym) requires Electrostatics.MidtownQuadSWindow to be loaded."))
        return Electrostatics.MidtownQuadSWindow(win_sym === :midtown_quad4 ? 4 : 6)
    end
    isdefined(Electrostatics, :MidtownCubeSWindow) ||
        throw(ArgumentError("window=:$(win_sym) requires Electrostatics.MidtownCubeSWindow to be loaded."))
    nodes = win_sym === :midtown_32 ? 32 : (win_sym === :midtown_56 ? 56 : 88)
    return Electrostatics.MidtownCubeSWindow(nodes; mode=differentiation)
end

function _bcc_default_window(::Type{T}, order, eps) where {T<:AbstractFloat}
    P = order === nothing ? 4 : Int(order)
    P == 4 && return Electrostatics.BccSI4Window{T}()
    return 4 <= P <= 10 ? Electrostatics.b2_window_for_precision(P, eps, T) :
           Electrostatics.C2ProlateWindow(P, _slepian_c2_window_shape(eps, P, T))
end

function _bcc_esp_spec(f::ESP, ::Type{T}, pref::Float64, rc::Float64, eps;
                       box=nothing, n_atoms::Int=0) where {T<:AbstractFloat}
    mesh = f.mesh
    rc_eff = rc
    spacing = f.mesh_spacing
    if box !== nothing && mesh === nothing && spacing === nothing
        tol_eff = eps === nothing ? 1e-4 : Float64(eps)
        sel = Electrostatics.select_bcc_grid(Tuple(Float64.(box)), max(n_atoms, 1), tol_eff; rc_max=rc)
        mesh = sel.mesh
        rc_eff = min(rc, Float64(sel.rc_coul))
    end
    win = _bcc_default_window(T, f.order, eps === nothing ? 1e-4 : eps)
    split = if box !== nothing && mesh !== nothing
        Electrostatics.make_bcc_coulomb_split(Tuple(Float64.(box)), rc_eff, mesh; window=win, alias_order=f.alias_order)
    else
        c = f.split_shape === nothing ? Electrostatics.fewest_pswf_c2_coulomb_shape(eps === nothing ? 1e-4 : eps) : Float64(f.split_shape)
        Electrostatics.FewestPSWFC2Split(rc_eff, c)
    end
    if mesh === nothing && spacing === nothing
        c_sp = f.split_shape === nothing ? Electrostatics.fewest_pswf_c2_coulomb_shape(eps === nothing ? 1e-4 : eps) : Float64(f.split_shape)
        spacing = pi * rc_eff / c_sp
    end
    return Electrostatics.ElectrostaticsSpec(; coulomb_prefactor=pref,
        relative_permittivity=f.relative_permittivity, real_cutoff=rc_eff,
        split=split, window=win, mesh=mesh, mesh_spacing=spacing,
        influence=:bcc, alias_order=f.alias_order, net_charge=f.net_charge,
        boundary=f.boundary, real_space_modifier=f.real_space_modifier, lattice=:bcc)
end

function _require_common(f::ElectrostaticsForce)
    f.coulomb_prefactor === nothing &&
        throw(ArgumentError("$(nameof(typeof(f))) requires an explicit `coulomb_prefactor` (no unit system is assumed)."))
    f.real_cutoff === nothing && throw(ArgumentError("$(nameof(typeof(f))) requires `real_cutoff`."))
    return Float64(f.coulomb_prefactor), Float64(f.real_cutoff)
end

function _gaussian_alpha(f::Union{PME,PPPM}, rc::Float64)
    if f.alpha !== nothing
        f.real_space_tolerance === nothing ||
            throw(ArgumentError("Give either `alpha` or `real_space_tolerance`, not both."))
        return Float64(f.alpha)
    end
    f.real_space_tolerance === nothing &&
        throw(ArgumentError("$(nameof(typeof(f))) requires `alpha` (inverse length) or `real_space_tolerance`."))
    return Electrostatics.alpha_from_tolerance(rc, Float64(f.real_space_tolerance))
end

"""
    esp_order_for_tolerance(ε) -> Int

Prolate window width: Table 2 of Liang et al. (2026) for ε ≥ 1e-5 (5, 5, 6,
7, 8 for ε = 1e-3, 5e-4, 1e-4, 5e-5, 1e-5); for tighter tolerances the width
follows the same margin below the band limit `2c₁/π` of the window shape
`c₁ = c(ε/2)` that the table keeps (about one grid point).
"""
function esp_order_for_tolerance(eps::Real)
    d = -log10(Float64(eps))
    d <= 3.35 && return 5
    d <= 4.05 && return 6
    d <= 4.35 && return 7
    d <= 5.05 && return 8
    c1 = Electrostatics.prolate_shape_for_tolerance(Float64(eps) / 2)
    return clamp(floor(Int, 2c1 / pi - 1), 8, 16)
end

"""
    esp_window_shape(ε, P, T) -> c₁

Window shape of the ESP rule for a window of width `P`: `c(ε/2)`, or the
smallest larger shape that a mesh solve in precision `T` resolves
(`Electrostatics.window_resolved`). The rule's own shape is kept wherever it
is resolved: in Float64 down to ε ≈ 3e-9, in Float32 for the table widths
except just below a width change (ε ≈ 3.3e-5–4.5e-5) and below ε ≈ 6e-6.
"""
function esp_window_shape(eps::Real, P::Integer, ::Type{T}) where {T<:AbstractFloat}
    c1 = Electrostatics.prolate_shape_for_tolerance(Float64(eps) / 2)
    ok(c) = Electrostatics.window_resolved(P, c, T) && P <= Electrostatics.max_prolate_order(c)
    ok(c1) && return c1
    lo = c1
    hi = c1 + 0.5
    while !ok(hi)
        lo = hi
        hi += 0.5
        hi < 80 || throw(ArgumentError("No prolate window of width $(P) is resolved in $(T)."))
    end
    while hi - lo > 1e-3
        mid = 0.5 * (lo + hi)
        ok(mid) ? (hi = mid) : (lo = mid)
    end
    return hi
end

"""
    electrostatics_spec(force) -> Electrostatics.ElectrostaticsSpec
    electrostatics_spec(force, T) -> Electrostatics.ElectrostaticsSpec

`T` is the precision of the state the solver is built for (default Float64);
it enters only the default window shape of [`ESP`](@ref).

Validated low-level specification of a workflow electrostatics descriptor.
"""
function electrostatics_spec(f::PME, ::Type{T}=Float64; box=nothing, n_atoms::Int=0) where {T<:AbstractFloat}
    pref, rc = _require_common(f)
    win = f.window === :default ? Electrostatics.BSplineWindow(f.order) :
          _resolve_workflow_window(f.window, f.order, 1e-4, T)
    infl = _is_midtown_cubes(f.window) ? :midtown_ad : :spme
    return Electrostatics.ElectrostaticsSpec(; coulomb_prefactor=pref,
        relative_permittivity=f.relative_permittivity, real_cutoff=rc,
        split=Electrostatics.GaussianSplit(_gaussian_alpha(f, rc)),
        window=win, mesh=f.mesh, mesh_spacing=f.mesh_spacing, influence=infl,
        net_charge=f.net_charge, boundary=f.boundary, real_space_modifier=f.real_space_modifier)
end

function electrostatics_spec(f::PPPM, ::Type{T}=Float64; box=nothing, n_atoms::Int=0) where {T<:AbstractFloat}
    pref, rc = _require_common(f)
    f.differentiation in (:ad, :ik) ||
        throw(ArgumentError("PPPM differentiation must be :ad or :ik; got $(f.differentiation)."))
    win = f.window === :default ? Electrostatics.BSplineWindow(f.order) :
          _resolve_workflow_window(f.window, f.order, 1e-4, T; differentiation=f.differentiation)
    infl = if _is_midtown_cubes(f.window)
        f.differentiation === :ad ? :midtown_ad : :midtown_ik
    else
        f.differentiation === :ad ? :p3m_ad : :p3m_ik
    end
    return Electrostatics.ElectrostaticsSpec(; coulomb_prefactor=pref,
        relative_permittivity=f.relative_permittivity, real_cutoff=rc,
        split=Electrostatics.GaussianSplit(_gaussian_alpha(f, rc)),
        window=win, mesh=f.mesh, mesh_spacing=f.mesh_spacing,
        influence=infl, alias_order=f.alias_order,
        net_charge=f.net_charge, boundary=f.boundary, real_space_modifier=f.real_space_modifier)
end

function electrostatics_spec(f::USeries, ::Type{T}=Float64; box=nothing, n_atoms::Int=0) where {T<:AbstractFloat}
    pref, rc = _require_common(f)
    f.continuity in (:c0, :c1, :c2) ||
        throw(ArgumentError("USeries continuity must be :c0, :c1, or :c2; got :$(f.continuity)."))
    f.influence in (:optimal, :deconvolution) ||
        throw(ArgumentError("USeries influence must be :optimal or :deconvolution; got :$(f.influence)."))
    f.convolution in (:fft, :factored, :separable) ||
        throw(ArgumentError("USeries convolution must be :fft, :factored, or :separable; got :$(f.convolution)."))
    isdefined(Electrostatics, :USeriesSplit) ||
        throw(ArgumentError("USeries requires Electrostatics.USeriesSplit to be loaded."))
    tol = f.tolerance === nothing ? 1e-4 : Float64(f.tolerance)
    split = if f.table !== nothing
        Electrostatics.USeriesSplit(rc; table=Int(f.table), continuity=f.continuity)
    elseif f.base !== nothing
        Electrostatics.USeriesSplit(rc; base=Float64(f.base), continuity=f.continuity)
    else
        Electrostatics.useries_for_tolerance(rc, tol; continuity=f.continuity)
    end
    win_sym = f.window === :default ? :bspline : f.window
    P_eff = _is_midtown_window(win_sym) ? _midtown_window_order(win_sym) : Int(f.order)
    win = _resolve_workflow_window(win_sym, P_eff, tol, T)
    spacing = (f.mesh === nothing && f.mesh_spacing === nothing) ? (1.25 * split.sigma) : f.mesh_spacing
    infl = if _is_midtown_cubes(win_sym)
        :midtown_ad
    elseif f.convolution === :factored
        :useries_factored
    elseif f.convolution === :separable
        :useries_separable
    else
        f.influence === :optimal ? :useries : :useries_deconvolution
    end
    return Electrostatics.ElectrostaticsSpec(; coulomb_prefactor=pref,
        relative_permittivity=f.relative_permittivity, real_cutoff=rc,
        split=split, window=win, mesh=f.mesh, mesh_spacing=spacing,
        influence=infl, alias_order=f.alias_order,
        net_charge=f.net_charge, boundary=f.boundary, real_space_modifier=f.real_space_modifier)
end

function _slepian_c2_order_for_tolerance(eps::Real)
    d = -log10(Float64(eps))
    d <= 3.55 && return 4
    d <= 3.85 && return 5
    d <= 4.35 && return 6
    d <= 5.35 && return 7
    d <= 6.35 && return 8
    c1 = Electrostatics.generalized_prolate_shape_for_tolerance(Float64(eps) / 2, 3)
    return clamp(Electrostatics.max_c2_prolate_order(c1) - 1, 8, 16)
end

function _slepian_c2_window_shape(eps::Real, P::Integer, ::Type{T}) where {T<:AbstractFloat}
    c_tol = Electrostatics.generalized_prolate_shape_for_tolerance(Float64(eps) / 2, 3)
    c1 = P <= 8 ? min(c_tol, 2.0 * Float64(P) - 0.5) : c_tol
    Electrostatics.c2_window_resolved(P, c1, T) && P <= Electrostatics.max_c2_prolate_order(c1) && return c1
    lo = c1
    hi = c1 + 0.5
    ok(c) = Electrostatics.c2_window_resolved(P, c, T) && P <= Electrostatics.max_c2_prolate_order(c)
    while !ok(hi)
        lo = hi
        hi += 0.5
        hi < 85 || throw(ArgumentError("No C2 prolate window of width $(P) is resolved in $(T)."))
    end
    while hi - lo > 1e-3
        mid = 0.5 * (lo + hi)
        ok(mid) ? (hi = mid) : (lo = mid)
    end
    return hi
end

function c2_esp_order_for_tolerance(eps::Real)
    d = -log10(Float64(eps))
    d <= 2.55 && return 4
    d <= 4.35 && return 5
    d <= 5.35 && return 6
    d <= 6.35 && return 7
    d <= 7.35 && return 8
    d <= 8.35 && return 9
    return 10
end

function c2_esp_window_shape(eps::Real, P::Integer, ::Type{T}) where {T<:AbstractFloat}
    if 4 <= P <= 10
        return Electrostatics.b2_window_for_precision(P, Float64(eps), T).shape
    end
    return _slepian_c2_window_shape(eps, P, T)
end

function electrostatics_spec(f::ESP, ::Type{T}=Float64; box=nothing, n_atoms::Int=0) where {T<:AbstractFloat}
    pref, rc = _require_common(f)
    f.lattice in (:sc, :bcc) ||
        throw(ArgumentError("ESP lattice must be :sc or :bcc; got :$(f.lattice)."))
    f.continuity in (:c0, :c2) ||
        throw(ArgumentError("ESP continuity must be :c0 or :c2; got :$(f.continuity)."))
    f.kernel in (:b2, :slepian) ||
        throw(ArgumentError("ESP kernel must be :b2 or :slepian; got :$(f.kernel)."))
    if f.lattice === :bcc
        eps = f.tolerance === nothing ? nothing : Float64(f.tolerance)
        f.influence in (:optimal, :deconvolution) ||
            throw(ArgumentError("ESP influence must be :optimal or :deconvolution; got $(f.influence)."))
        return _bcc_esp_spec(f, T, pref, rc, eps; box, n_atoms)
    end
    if f.split_shape === nothing || f.window_shape === nothing || f.order === nothing
        f.tolerance === nothing &&
            throw(ArgumentError("ESP needs `tolerance`, or explicit `split_shape`, `window_shape` and `order`."))
    end
    eps = f.tolerance === nothing ? nothing : Float64(f.tolerance)
    f.influence in (:optimal, :deconvolution) ||
        throw(ArgumentError("ESP influence must be :optimal or :deconvolution; got $(f.influence)."))
    if f.continuity === :c0
        c = f.split_shape === nothing ? Electrostatics.prolate_shape_for_tolerance(eps) : Float64(f.split_shape)
        P = f.order === nothing ? esp_order_for_tolerance(eps) : Int(f.order)
        c1 = f.window_shape === nothing ? esp_window_shape(eps, P, T) : Float64(f.window_shape)
        spacing = (f.mesh === nothing && f.mesh_spacing === nothing) ? pi * rc / c : f.mesh_spacing
        return Electrostatics.ElectrostaticsSpec(; coulomb_prefactor=pref,
            relative_permittivity=f.relative_permittivity, real_cutoff=rc,
            split=Electrostatics.ProlateSplit(rc, c),
            window=Electrostatics.ProlateWindow(P, c1),
            mesh=f.mesh, mesh_spacing=spacing,
            influence=f.influence === :optimal ? :esp : :esp_deconvolution, alias_order=f.alias_order,
            net_charge=f.net_charge, boundary=f.boundary, real_space_modifier=f.real_space_modifier)
    elseif f.kernel === :b2
        P = f.order === nothing ? (_is_midtown_window(f.window) ? _midtown_window_order(f.window) : c2_esp_order_for_tolerance(eps)) : Int(f.order)
        if f.window === :default && f.mesh !== nothing && box !== nothing &&
           f.split_shape === nothing && f.window_shape === nothing && eps !== nothing && 4 <= P <= 10
            inv = Electrostatics.solve_c2_b2_for_grid(f.mesh, box, rc, P, eps, T)
            return Electrostatics.ElectrostaticsSpec(; coulomb_prefactor=pref,
                relative_permittivity=f.relative_permittivity, real_cutoff=rc,
                split=inv.split, window=inv.window, mesh=f.mesh, mesh_spacing=nothing,
                influence=f.influence === :optimal ? :c2_esp : :c2_esp_deconvolution, alias_order=f.alias_order,
                net_charge=f.net_charge, boundary=f.boundary, real_space_modifier=f.real_space_modifier)
        end
        c = f.split_shape === nothing ? Electrostatics.fewest_pswf_c2_coulomb_shape(eps) : Float64(f.split_shape)
        if f.window !== :default
            win = _resolve_workflow_window(f.window, P, eps === nothing ? 1e-4 : eps, T)
            s_star = eps === nothing ? 1.25 : Electrostatics._si_s_star(clamp(P, 4, 10), eps)
            spacing = (f.mesh === nothing && f.mesh_spacing === nothing) ? pi * rc / (c * s_star) : f.mesh_spacing
        elseif 4 <= P <= 10
            win = f.window_shape === nothing ?
                  Electrostatics.b2_window_for_precision(P, eps, T) :
                  Electrostatics.b2_window_for_precision(P, Float64(f.window_shape), T)
            s_star = eps === nothing ? win.s_star : Electrostatics._si_s_star(P, eps)
            spacing = (f.mesh === nothing && f.mesh_spacing === nothing) ? pi * rc / (c * s_star) : f.mesh_spacing
        else
            c1 = f.window_shape === nothing ? _slepian_c2_window_shape(eps, P, T) : Float64(f.window_shape)
            win = Electrostatics.C2ProlateWindow(P, c1)
            spacing = (f.mesh === nothing && f.mesh_spacing === nothing) ? pi * rc / c : f.mesh_spacing
        end
        infl = _is_midtown_cubes(f.window) ? :midtown_ad :
               (f.influence === :optimal ? :c2_esp : :c2_esp_deconvolution)
        return Electrostatics.ElectrostaticsSpec(; coulomb_prefactor=pref,
            relative_permittivity=f.relative_permittivity, real_cutoff=rc,
            split=Electrostatics.FewestPSWFC2Split(rc, c),
            window=win,
            mesh=f.mesh, mesh_spacing=spacing,
            influence=infl, alias_order=f.alias_order,
            net_charge=f.net_charge, boundary=f.boundary, real_space_modifier=f.real_space_modifier)
    else
        P = f.order === nothing ? _slepian_c2_order_for_tolerance(eps) : Int(f.order)
        c = if f.split_shape !== nothing
            Float64(f.split_shape)
        elseif P == 4
            Electrostatics.generalized_prolate_shape_for_tolerance(min(5.0 * Float64(eps), 0.1), 2)
        else
            Electrostatics.generalized_prolate_shape_for_tolerance(eps, 2)
        end
        c1 = f.window_shape === nothing ? _slepian_c2_window_shape(eps, P, T) : Float64(f.window_shape)
        u0 = Electrostatics.generalized_prolate_bandlimit(Electrostatics.GeneralizedProlateFunction(c, 2))
        u_mesh = P == 4 ? 1.52 * u0 : u0
        spacing = (f.mesh === nothing && f.mesh_spacing === nothing) ? pi * rc / u_mesh : f.mesh_spacing
        return Electrostatics.ElectrostaticsSpec(; coulomb_prefactor=pref,
            relative_permittivity=f.relative_permittivity, real_cutoff=rc,
            split=Electrostatics.C2ProlateSplit(rc, c),
            window=Electrostatics.C2ProlateWindow(P, c1),
            mesh=f.mesh, mesh_spacing=spacing,
            influence=f.influence === :optimal ? :c2_esp : :c2_esp_deconvolution, alias_order=f.alias_order,
            net_charge=f.net_charge, boundary=f.boundary, real_space_modifier=f.real_space_modifier)
    end
end

"""
    electrostatic_exceptions(system, force) -> Vector

Exception list implied by a descriptor's `exclusions`, `exclude_bonded` and
`scaled_pairs` for `system` (build-time particle ids). Returns `(i, j, coul_scale)`
triples when no per-pair `lj_scale` is supplied, or `(i, j, coul_scale, lj_scale)`
4-tuples when any `scaled_pairs` entry specifies a 4-tuple.
"""
function electrostatic_exceptions(system::ParticleSystem, f::ElectrostaticsForce)
    scales = Dict{Tuple{Int32,Int32},Float64}()
    lj_scales = Dict{Tuple{Int32,Int32},Float64}()
    key(i, j) = i < j ? (Int32(i), Int32(j)) : (Int32(j), Int32(i))
    excl = f.exclusions
    if excl === :topology
        for (i, j) in system.topology.exclusions
            scales[key(i, j)] = 0.0
        end
    elseif excl === :none || excl === nothing
        nothing
    else
        for item in excl
            scales[key(item[1], item[2])] = 0.0
        end
    end
    if f.exclude_bonded
        for (i, j) in system.topology.bonds
            scales[key(i, j)] = 0.0
        end
    end
    has_lj = false
    for item in f.scaled_pairs
        n = length(item)
        n in (3, 4) || throw(ArgumentError("scaled_pairs entries must be (i, j, coul_scale) or (i, j, coul_scale, lj_scale)."))
        k = key(item[1], item[2])
        scales[k] = Float64(item[3])
        if n == 4
            lj_scales[k] = Float64(item[4])
            has_lj = true
        end
    end
    if !has_lj
        return Tuple{Int32,Int32,Float64}[(k[1], k[2], s) for (k, s) in sort!(collect(scales); by=first)]
    end
    allkeys = sort!(collect(union(keys(scales), keys(lj_scales))))
    return Tuple{Int32,Int32,Float64,Float64}[(k[1], k[2], get(scales, k, 1.0), get(lj_scales, k, 1.0)) for k in allkeys]
end

"""
    attach_electrostatics!(st, force::ElectrostaticsForce; charges=nothing, exceptions=())

Low-level convenience: attach the solver described by a workflow descriptor
to an existing state.
"""
function SimulationCore.attach_electrostatics!(st::SimulationState{T,Tf}, f::ElectrostaticsForce; kwargs...) where {T,Tf}
    spec = electrostatics_spec(f, Tf; box=st.box3, n_atoms=length(st.rx))
    return SimulationCore.attach_electrostatics!(st, spec; kwargs...)
end
