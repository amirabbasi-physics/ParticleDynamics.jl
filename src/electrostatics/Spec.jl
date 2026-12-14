# =========================
#   Low-level electrostatics specification
# =========================

const INFLUENCE_KINDS = (:spme, :p3m_ad, :p3m_ik, :esp, :esp_deconvolution,
                         :c2_esp, :c2_esp_deconvolution, :bcc,
                         :useries, :useries_deconvolution, :useries_factored, :useries_separable,
                         :midtown_ad, :midtown_ik)
@inline _is_separable_window(w) =
    w isa BSplineWindow || w isa ProlateWindow || w isa C2ProlateWindow ||
    w isa B2ProlateWindow || w isa B4ProlateWindow || w isa MidtownQuadSWindow
@inline _is_standard_split(sp) =
    sp isa GaussianSplit || sp isa AnyProlateSplit || sp isa USeriesSplit

"""
    ElectrostaticsSpec

Validated, host-side description of a long-range Coulomb solver. Built by the
workflow descriptors `PME`, `PPPM` and `ESP`; only
the combinations those constructors produce are supported:

| `influence` | split | window | differentiation |
|---|---|---|---|
| `:spme` | Gaussian | B-spline | analytic |
| `:p3m_ad` | Gaussian | B-spline | analytic, optimal AD influence |
| `:p3m_ik` | Gaussian | B-spline | ik (three field transforms) |
| `:esp` | prolate | prolate | analytic, optimal AD influence (alias sums) |
| `:esp_deconvolution` | prolate | prolate | analytic, plain window deconvolution |

Fields: `coulomb_prefactor`, `relative_permittivity` (`C = prefactor/εᵣ`),
`real_cutoff`, `split`, `window`, `mesh` (`(K₁,K₂,K₃)`) or `mesh_spacing`,
`influence`, `alias_order` (P3M alias sums), `net_charge` (`:error` or
`:background`), `boundary` (`:tin_foil`), and `real_space_modifier`:
`:none` (unshifted), or `:potential_shift`, which subtracts the
short-range pair energy at the cutoff from every non-excluded pair inside it
(energy only, forces unchanged; the GROMACS `Potential-shift` convention).
Prolate splits vanish at the cutoff, so the shift is zero for ESP.
"""
struct ElectrostaticsSpec
    coulomb_prefactor::Float64
    relative_permittivity::Float64
    real_cutoff::Float64
    split::AbstractSplit
    window::AbstractWindow
    mesh::Union{Nothing,NTuple{3,Int}}
    mesh_spacing::Union{Nothing,Float64}
    influence::Symbol
    alias_order::Int
    net_charge::Symbol
    boundary::Symbol
    real_space_modifier::Symbol
    net_charge_tolerance::Float64
    lattice::Symbol
end

ElectrostaticsSpec(cp::Float64, eps::Float64, rc::Float64, split::AbstractSplit, window::AbstractWindow,
                   mesh::Union{Nothing,NTuple{3,Int}}, mesh_spacing::Union{Nothing,Float64},
                   influence::Symbol, alias_order::Int, net_charge::Symbol, boundary::Symbol,
                   real_space_modifier::Symbol, net_charge_tolerance::Float64) =
    ElectrostaticsSpec(cp, eps, rc, split, window, mesh, mesh_spacing, influence, alias_order,
                       net_charge, boundary, real_space_modifier, net_charge_tolerance, :sc)

is_bcc(spec::ElectrostaticsSpec) = spec.lattice === :bcc || spec.split isa BccCoulombSplit || spec.influence === :bcc

function ElectrostaticsSpec(; coulomb_prefactor::Real,
                              relative_permittivity::Real=1.0,
                              real_cutoff::Real,
                              split::AbstractSplit,
                              window::AbstractWindow,
                              mesh=nothing,
                              mesh_spacing=nothing,
                              influence::Symbol,
                              alias_order::Integer=2,
                              net_charge::Symbol=:error,
                              boundary::Symbol=:tin_foil,
                              real_space_modifier::Symbol=:none,
                              net_charge_tolerance::Real=1e-8,
                              lattice::Symbol=:sc)
    isfinite(coulomb_prefactor) && coulomb_prefactor > 0 ||
        throw(ArgumentError("coulomb_prefactor must be finite and positive (it carries the caller's E·L/Q² unit)."))
    isfinite(relative_permittivity) && relative_permittivity > 0 ||
        throw(ArgumentError("relative_permittivity must be finite and positive."))
    isfinite(real_cutoff) && real_cutoff > 0 || throw(ArgumentError("real_cutoff must be finite and positive."))
    influence in INFLUENCE_KINDS || throw(ArgumentError("Unknown influence kind $(influence)."))
    lattice in (:sc, :bcc) || throw(ArgumentError("lattice must be :sc or :bcc; got $(lattice)."))
    lat = (split isa BccCoulombSplit || influence === :bcc) ? :bcc : lattice
    if split isa BccCoulombSplit || influence === :bcc
        split isa BccCoulombSplit && (window isa BccSI4Window ||
            throw(ArgumentError("BccCoulombSplit requires a BccSI4Window.")))
        split isa BccCoulombSplit && (isapprox(split.cutoff, real_cutoff; rtol=1e-12) ||
            throw(ArgumentError("The BCC Coulomb split is defined for cutoff $(split.cutoff), not $(real_cutoff).")))
        influence === :bcc && !(split isa BccCoulombSplit || window isa BccSI4Window) &&
            throw(ArgumentError("influence=:bcc requires BccCoulombSplit or BccSI4Window (or set lattice=:bcc on an existing spec)."))
    elseif influence === :midtown_ad || influence === :midtown_ik
        _is_standard_split(split) ||
            throw(ArgumentError("Midtown influence requires GaussianSplit, a prolate split, or USeriesSplit; got $(typeof(split))."))
        (window isa MidtownCubeSWindow || window isa MidtownQuadSWindow) ||
            throw(ArgumentError("influence=:$(influence) requires MidtownCubeSWindow or MidtownQuadSWindow."))
        if split isa Union{AnyProlateSplit,USeriesSplit}
            isapprox(split.cutoff, real_cutoff; rtol=1e-12) ||
                throw(ArgumentError("Split cutoff $(split.cutoff) does not match real_cutoff $(real_cutoff)."))
        end
    elseif influence in (:useries, :useries_deconvolution, :useries_factored, :useries_separable)
        split isa USeriesSplit ||
            throw(ArgumentError("influence=:$(influence) requires USeriesSplit; got $(typeof(split))."))
        isapprox(split.cutoff, real_cutoff; rtol=1e-12) ||
            throw(ArgumentError("USeriesSplit is defined for cutoff $(split.cutoff), not $(real_cutoff)."))
        if influence === :useries
            (_is_separable_window(window) || window isa MidtownCubeSWindow) ||
                throw(ArgumentError("USeriesSplit requires a separable or MidtownCubeSWindow."))
        else
            _is_separable_window(window) ||
                throw(ArgumentError("influence=:$(influence) requires a separable window."))
        end
        if window isa ProlateWindow
            window.order <= max_prolate_order(window.shape) ||
                throw(ArgumentError("Prolate window width $(window.order) exceeds bandlimit bound $(max_prolate_order(window.shape))."))
        elseif window isa C2ProlateWindow
            window.order <= max_c2_prolate_order(window.shape) ||
                throw(ArgumentError("C2 prolate window width $(window.order) exceeds bandlimit bound $(max_c2_prolate_order(window.shape))."))
        end
    elseif influence === :esp || influence === :esp_deconvolution
        split isa ProlateSplit && window isa ProlateWindow ||
            throw(ArgumentError("ESP requires a prolate split and a prolate window."))
        isapprox(split.cutoff, real_cutoff; rtol=1e-12) ||
            throw(ArgumentError("The prolate split is defined for cutoff $(split.cutoff), not $(real_cutoff)."))
        # The window transform is band-limited to |θ| ≤ 2c₁/P (grid units) and the
        # mesh band reaches θ = π; a window without margin is deconvolved by
        # near-zero values.
        window.order <= max_prolate_order(window.shape) ||
            throw(ArgumentError("A prolate window of shape $(round(window.shape; digits=3)) supports at most $(max_prolate_order(window.shape)) grid points (P ≤ 2c/π − ½); got $(window.order). Use a larger window shape (tighter tolerance) or a narrower window."))
    elseif influence === :c2_esp || influence === :c2_esp_deconvolution
        (split isa C2ProlateSplit || split isa FewestPSWFC2Split) &&
            (window isa C2ProlateWindow || window isa B2ProlateWindow || window isa B4ProlateWindow ||
             window isa MidtownQuadSWindow || window isa BSplineWindow) ||
            throw(ArgumentError("C2 ESP requires a C2 prolate split and a C2/B2/B4/MidtownQuadS/BSpline window."))
        isapprox(split.cutoff, real_cutoff; rtol=1e-12) ||
            throw(ArgumentError("The C2 prolate split is defined for cutoff $(split.cutoff), not $(real_cutoff)."))
        if window isa C2ProlateWindow
            window.order <= max_c2_prolate_order(window.shape) ||
                throw(ArgumentError("A C2 prolate window of shape $(round(window.shape; digits=3)) supports at most $(max_c2_prolate_order(window.shape)) grid points; got $(window.order). Use a larger window shape or a narrower window."))
        end
    else
        split isa GaussianSplit && (window isa BSplineWindow || window isa MidtownQuadSWindow || window isa B2ProlateWindow) ||
            throw(ArgumentError("PME/PPPM require a Gaussian split and a B-spline, MidtownQuadS, or B2 prolate window."))
    end
    0 <= alias_order <= 6 || throw(ArgumentError("alias_order must be between 0 and 6."))
    net_charge in (:error, :background) ||
        throw(ArgumentError("net_charge must be :error or :background; got $(net_charge)."))
    boundary === :tin_foil ||
        throw(ArgumentError("Only conducting (tin-foil) boundary conditions are implemented; got boundary=$(boundary)."))
    real_space_modifier in (:none, :potential_shift) ||
        throw(ArgumentError("real_space_modifier must be :none or :potential_shift; got $(real_space_modifier)."))
    meshT = if mesh === nothing
        if split isa BccCoulombSplit && mesh_spacing === nothing
            split.mesh
        else
            mesh_spacing === nothing && throw(ArgumentError("Provide either `mesh=(K1,K2,K3)` or `mesh_spacing`."))
            nothing
        end
    else
        length(mesh) == 3 || throw(ArgumentError("mesh must have three dimensions; 2D and slab electrostatics are not implemented."))
        all(k -> k >= window_order(window), mesh) ||
            throw(ArgumentError("Every mesh dimension must be at least the assignment order $(window_order(window))."))
        ntuple(i -> Int(mesh[i]), 3)
    end
    spacing = mesh_spacing === nothing ? nothing : Float64(mesh_spacing)
    spacing === nothing || (isfinite(spacing) && spacing > 0) ||
        throw(ArgumentError("mesh_spacing must be finite and positive."))
    return ElectrostaticsSpec(Float64(coulomb_prefactor), Float64(relative_permittivity), Float64(real_cutoff),
                              split, window, meshT, spacing, influence, Int(alias_order),
                              net_charge, boundary, real_space_modifier, Float64(net_charge_tolerance), lat)
end

coulomb_constant(spec::ElectrostaticsSpec) = spec.coulomb_prefactor / spec.relative_permittivity

"""
    max_prolate_order(shape) -> Int

Widest prolate assignment window (grid points) for window shape `c`. The
window transform is band-limited to `|θ| ≤ 2c/P` and must cover the mesh band
(`θ ≤ π`) with some margin: `P ≤ 2c/π − ½`. Windows at the bare limit were
measured to lose accuracy by orders of magnitude (the deconvolution divides by
values near the band edge).
"""
max_prolate_order(shape::Real) = floor(Int, 2 * shape / pi - 0.5 + 1e-9)

"""
    max_c2_prolate_order(shape) -> Int

Widest C² prolate assignment window (grid points) for window shape `c`:
uses the mainlobe bandlimit `u₀` of `Φ₃ᶜ` (`P ≤ 2u₀/π − ½`).
"""
function max_c2_prolate_order(shape::Real)
    u0 = generalized_prolate_bandlimit(GeneralizedProlateFunction(shape, 3))
    return floor(Int, 2 * u0 / pi - 0.5 + 1e-9)
end

"""
    fft_friendly(n) -> Int

Smallest integer `≥ n` whose prime factors are all in `{2, 3, 5, 7}`.
"""
function fft_friendly(n::Integer)
    m = max(Int(n), 1)
    while true
        r = m
        for p in (2, 3, 5, 7)
            while r % p == 0
                r ÷= p
            end
        end
        r == 1 && return m
        m += 1
    end
end

"""
    resolve_mesh(spec, box) -> NTuple{3,Int}

Explicit `mesh`, or FFT-friendly dimensions from `mesh_spacing`.
"""
# Prefer even 2-3-5-7 smooth sizes for m >= 32: even K1 enables packed float2 half-length
# R2C transforms in CompactFFT (XYMODE=3) and avoids cuFFT's slow odd-size pack/postprocess
# passes while strictly preserving mesh accuracy (m >= n).
function _resolve_mesh_dim(n::Integer, P::Integer)
    m = max(fft_friendly(n), Int(P))
    if m >= 32 && isodd(m)
        m = fft_friendly(m + 1)
        while isodd(m)
            m = fft_friendly(m + 1)
        end
    end
    return m
end

function resolve_mesh(spec::ElectrostaticsSpec, box::NTuple{3,<:Real})
    spec.mesh === nothing || return spec.mesh
    h = spec.mesh_spacing::Float64
    P = window_order(spec.window)
    return ntuple(d -> _resolve_mesh_dim(ceil(Int, box[d] / h - 1e-9), P), 3)
end

"""
    alpha_from_tolerance(cutoff, tol) -> α

Gaussian splitting parameter with `erfc(α r_c) = tol`, a real-space
potential-tail criterion (not an RMS force tolerance).
"""
function alpha_from_tolerance(cutoff::Real, tol::Real)
    0 < tol < 1 || throw(ArgumentError("real_space_tolerance must lie in (0, 1)."))
    f(x) = _host_erfc(x) - tol
    lo, hi = 0.0, 10.0
    for _ in 1:200
        mid = 0.5 * (lo + hi)
        f(mid) > 0 ? (lo = mid) : (hi = mid)
    end
    return 0.5 * (lo + hi) / cutoff
end

# Host erfc via a converged continued fraction / series (setup only).
function _host_erfc(x::Float64)
    x < 0 && return 2.0 - _host_erfc(-x)
    if x < 2.0
        # erf(x) = 2/√π e^{−x²} Σ 2ⁿ x^{2n+1}/(1·3·…·(2n+1))
        term = x
        acc = x
        n = 0
        while term > 1e-18 * acc
            n += 1
            term *= 2.0 * x * x / (2n + 1)
            acc += term
        end
        return 1.0 - 2.0 / sqrt(pi) * exp(-x * x) * acc
    end
    # erfc(x) = e^{−x²}/√π / (x + (1/2)/(x + 1/(x + (3/2)/(x + …)))), evaluated backwards
    t = x
    for n in 400:-1:1
        t = x + (n / 2) / t
    end
    return exp(-x * x) / sqrt(pi) / t
end
_host_erfc(x::Real) = _host_erfc(Float64(x))

# -------------------------
# Exceptions (scaled / excluded pairs)
# -------------------------

"""
    normalize_pair_exceptions(exceptions, N) -> (coul_exceptions, lj_exceptions)

Validate and deduplicate pair exceptions in stable 1-based particle ids (`i ≠ j`):
- `(i, j)`: Coulomb scale `0.0` (LJ unchanged);
- `(i, j, coul_scale)`: Coulomb scale `coul_scale` (LJ unchanged);
- `(i, j, coul_scale, lj_scale)`: per-pair Coulomb and Lennard-Jones scales (`≥ 0`).

A pair listed twice must carry the same scale(s). Entries equal to `1.0` are dropped
from their respective output list (ordinary interaction).
"""
function normalize_pair_exceptions(exceptions, N::Integer)
    seen_coul = Dict{Tuple{Int32,Int32},Float64}()
    seen_lj = Dict{Tuple{Int32,Int32},Float64}()
    for item in exceptions
        n = length(item)
        n in (2, 3, 4) || throw(ArgumentError(
            "Each pair exception must be (i, j), (i, j, coul_scale), or (i, j, coul_scale, lj_scale)."))
        i = Int(item[1])
        j = Int(item[2])
        sc = n >= 3 ? Float64(item[3]) : 0.0
        1 <= i <= N && 1 <= j <= N || throw(ArgumentError("Exception pair ($(i), $(j)) is out of range for N=$(N)."))
        i != j || throw(ArgumentError("Exception pair ($(i), $(j)) refers to a single particle."))
        isfinite(sc) && sc >= 0 || throw(ArgumentError("Exception scale must be finite and nonnegative; got $(sc)."))
        key = i < j ? (Int32(i), Int32(j)) : (Int32(j), Int32(i))
        if haskey(seen_coul, key)
            seen_coul[key] == sc || throw(ArgumentError(
                "Exception pair $(key) is listed with conflicting Coulomb scales $(seen_coul[key]) and $(sc)."))
        else
            seen_coul[key] = sc
        end
        if n == 4
            slj = Float64(item[4])
            isfinite(slj) && slj >= 0 || throw(ArgumentError("LJ exception scale must be finite and nonnegative; got $(slj)."))
            if haskey(seen_lj, key)
                seen_lj[key] == slj || throw(ArgumentError(
                    "Exception pair $(key) is listed with conflicting LJ scales $(seen_lj[key]) and $(slj)."))
            else
                seen_lj[key] = slj
            end
        end
    end
    coul = Tuple{Int32,Int32,Float64}[]
    for (key, s) in seen_coul
        s == 1.0 && continue
        push!(coul, (key[1], key[2], s))
    end
    lj = Tuple{Int32,Int32,Float64}[]
    for (key, s) in seen_lj
        s == 1.0 && continue
        push!(lj, (key[1], key[2], s))
    end
    sort!(coul); sort!(lj)
    return coul, lj
end

"""
    normalize_lj_exceptions(exceptions, N) -> Vector{Tuple{Int32,Int32,Float64}}

Validate and deduplicate Lennard-Jones pair exceptions `(i, j)` (scale `0.0`) or
`(i, j, lj_scale)` in stable 1-based particle ids (`i ≠ j`, `0 ≤ lj_scale`).
Pairs with `lj_scale == 1` are dropped (ordinary interaction).
"""
function normalize_lj_exceptions(exceptions, N::Integer)
    seen = Dict{Tuple{Int32,Int32},Float64}()
    for item in exceptions
        n = length(item)
        n in (2, 3) || throw(ArgumentError("Each LJ exception must be (i, j) or (i, j, lj_scale)."))
        i = Int(item[1])
        j = Int(item[2])
        s = n == 3 ? Float64(item[3]) : 0.0
        1 <= i <= N && 1 <= j <= N || throw(ArgumentError("LJ exception pair ($(i), $(j)) is out of range for N=$(N)."))
        i != j || throw(ArgumentError("LJ exception pair ($(i), $(j)) refers to a single particle."))
        isfinite(s) && s >= 0 || throw(ArgumentError("LJ exception scale must be finite and nonnegative; got $(s)."))
        key = i < j ? (Int32(i), Int32(j)) : (Int32(j), Int32(i))
        if haskey(seen, key)
            seen[key] == s || throw(ArgumentError("LJ exception pair $(key) is listed with conflicting scales $(seen[key]) and $(s)."))
        else
            seen[key] = s
        end
    end
    out = Tuple{Int32,Int32,Float64}[]
    for (key, s) in seen
        s == 1.0 && continue
        push!(out, (key[1], key[2], s))
    end
    sort!(out)
    return out
end

"""
    normalize_exceptions(exceptions, N) -> Vector{Tuple{Int32,Int32,Float64}}

Validate and deduplicate `(i, j)`, `(i, j, scale)`, or `(i, j, coul_scale, lj_scale)`
exceptions (stable 1-based particle ids, `i ≠ j`, `0 ≤ scale`), returning the
normalized Coulomb exception triples. Pairs with `coul_scale == 1` are dropped.
"""
normalize_exceptions(exceptions, N::Integer) = normalize_pair_exceptions(exceptions, N)[1]
