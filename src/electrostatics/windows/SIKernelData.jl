# ==============================================================================
#   Optimized C² Spreading/Interpolation Kernel Data (φ*_P = B₂ * g)
# ==============================================================================
# Tabulated even Legendre coefficients of g(t) on [-a, a], a = (P - 2)/2, from:
#   S. Jiang, J. Liang, and L. Lu, "Kernel Design in Particle Mesh Ewald Methods:
#   Splitting, Interpolation, and Upsampling", arXiv:2611.23737 (2026).
#   Repository: https://github.com/flatironinstitute/pme_kernels (Apache-2.0).

struct _SIKernelEntry
    id::Int
    order::Int
    tol::Float64
    c_s::Float64
    s_star::Float64
    h_over_rc::Float64
    err::Float64
    offset::Int
    len::Int
end

const _SI_EVEN_TOTAL_FLOATS = 3063
const _SI_DATA_LOCK = ReentrantLock()
const _SI_EVEN_DATA_CACHE = Ref{Union{Nothing,Vector{Float64}}}(nothing)

const _SI_KERNEL_INDEX = _SIKernelEntry[
    _SIKernelEntry(1, 4, 1.0e-02, 7.216796554100451, 1.0693114858347637, 0.4071000713526442, 0.00998605971022158, 0, 71),
    _SIKernelEntry(2, 4, 1.0e-03, 9.50184565707249, 1.616517191143579, 0.20453214522267224, 0.000997663339381668, 71, 71),
    _SIKernelEntry(3, 4, 1.0e-04, 12.02138603859174, 2.9240923755631725, 0.08937256874249376, 9.988111664191451e-05, 142, 71),
    _SIKernelEntry(4, 5, 1.0e-02, 7.216796554100451, 1.0, 0.43531678218153425, 0.004508308745663017, 213, 71),
    _SIKernelEntry(5, 5, 1.0e-03, 9.50184565707249, 1.0511543300240727, 0.31453966315902715, 0.0009959889957318069, 284, 71),
    _SIKernelEntry(6, 5, 1.0e-04, 12.02138603859174, 1.3152368545479005, 0.1986970224722393, 9.986960204256118e-05, 355, 71),
    _SIKernelEntry(7, 5, 1.0e-05, 14.516623238416287, 1.884502336438024, 0.11483852006910238, 9.993747544460311e-06, 426, 71),
    _SIKernelEntry(8, 5, 1.0e-06, 16.9786336864733, 3.1431056738237904, 0.0588692023748466, 9.97588374238405e-07, 497, 71),
    _SIKernelEntry(9, 6, 1.0e-02, 7.216796554100451, 1.0, 0.43531678218153425, 0.0019351414506881856, 568, 71),
    _SIKernelEntry(10, 6, 1.0e-03, 9.50184565707249, 1.0, 0.33062972889392467, 0.0005669502860333358, 639, 71),
    _SIKernelEntry(11, 6, 1.0e-04, 12.02138603859174, 1.0558610412707485, 0.24750761381431557, 9.921666273959344e-05, 710, 71),
    _SIKernelEntry(12, 6, 1.0e-05, 14.516623238416287, 1.2690587062858836, 0.17053069200926033, 9.983003801686661e-06, 781, 71),
    _SIKernelEntry(13, 6, 1.0e-06, 16.9786336864733, 1.6505739150744294, 0.11210168918095234, 9.98852432336409e-07, 852, 72),
    _SIKernelEntry(14, 6, 1.0e-07, 19.41745142647582, 2.2482149107665275, 0.07196475006634688, 9.995751138352777e-08, 924, 71),
    _SIKernelEntry(15, 6, 1.0e-08, 21.839105847502786, 3.1878891331644863, 0.04512443843019114, 9.961938365282436e-09, 995, 71),
    _SIKernelEntry(16, 7, 1.0e-02, 7.216796554100451, 1.0, 0.43531678218153425, 0.0008978161719175068, 1066, 71),
    _SIKernelEntry(17, 7, 1.0e-03, 9.50184565707249, 1.0, 0.33062972889392467, 0.00023988467995814014, 1137, 71),
    _SIKernelEntry(18, 7, 1.0e-04, 12.02138603859174, 1.0, 0.2613336468444215, 6.296039075565855e-05, 1208, 72),
    _SIKernelEntry(19, 7, 1.0e-05, 14.516623238416287, 1.0558610412707485, 0.20496395919945176, 9.913150604888432e-06, 1280, 71),
    _SIKernelEntry(20, 7, 1.0e-06, 16.9786336864733, 1.2299847817693212, 0.1504344823939158, 9.967666609716047e-07, 1351, 72),
    _SIKernelEntry(21, 7, 1.0e-07, 19.41745142647582, 1.5470376626773827, 0.10458195559941416, 9.963209960027584e-08, 1423, 71),
    _SIKernelEntry(22, 7, 1.0e-08, 21.839105847502786, 2.01962646512141, 0.07122688744480708, 9.964082169994717e-09, 1494, 71),
    _SIKernelEntry(23, 8, 1.0e-02, 7.216796554100451, 1.0, 0.43531678218153425, 0.00044004542038175086, 1565, 71),
    _SIKernelEntry(24, 8, 1.0e-03, 9.50184565707249, 1.0, 0.33062972889392467, 0.00011246162343474057, 1636, 71),
    _SIKernelEntry(25, 8, 1.0e-04, 12.02138603859174, 1.0, 0.2613336468444215, 2.6777018781198704e-05, 1707, 71),
    _SIKernelEntry(26, 8, 1.0e-05, 14.516623238416287, 1.0, 0.21641345938330833, 7.713417001460449e-06, 1778, 72),
    _SIKernelEntry(27, 8, 1.0e-06, 16.9786336864733, 1.0645448165479408, 0.1738133718013633, 9.970644025530858e-07, 1850, 72),
    _SIKernelEntry(28, 8, 1.0e-07, 19.41745142647582, 1.2064014455313148, 0.13411143094037997, 9.96570440117095e-08, 1922, 72),
    _SIKernelEntry(29, 8, 1.0e-08, 21.839105847502786, 1.429626432695087, 0.10062188528549484, 9.983269812036711e-09, 1994, 72),
    _SIKernelEntry(30, 9, 1.0e-02, 7.216796554100451, 1.0, 0.43531678218153425, 0.00024909466651229636, 2066, 71),
    _SIKernelEntry(31, 9, 1.0e-03, 9.50184565707249, 1.0, 0.33062972889392467, 5.570288522067382e-05, 2137, 71),
    _SIKernelEntry(32, 9, 1.0e-04, 12.02138603859174, 1.0, 0.2613336468444215, 1.2362444283189497e-05, 2208, 71),
    _SIKernelEntry(33, 9, 1.0e-05, 14.516623238416287, 1.0, 0.21641345938330833, 3.1514281653402743e-06, 2279, 71),
    _SIKernelEntry(34, 9, 1.0e-06, 16.9786336864733, 1.0, 0.18503212399786131, 9.71029622387614e-07, 2350, 71),
    _SIKernelEntry(35, 9, 1.0e-07, 19.41745142647582, 1.0725011169811958, 0.15085506353983985, 9.943978370833673e-08, 2421, 72),
    _SIKernelEntry(36, 9, 1.0e-08, 21.839105847502786, 1.2001297080948874, 0.11986346637490515, 9.995688262478767e-09, 2493, 72),
    _SIKernelEntry(37, 10, 1.0e-02, 7.216796554100451, 1.0, 0.43531678218153425, 0.0001876570036657602, 2565, 71),
    _SIKernelEntry(38, 10, 1.0e-03, 9.50184565707249, 1.0, 0.33062972889392467, 3.175830503504403e-05, 2636, 71),
    _SIKernelEntry(39, 10, 1.0e-04, 12.02138603859174, 1.0, 0.2613336468444215, 6.036999996606969e-06, 2707, 71),
    _SIKernelEntry(40, 10, 1.0e-05, 14.516623238416287, 1.0, 0.21641345938330833, 1.4321745572606252e-06, 2778, 71),
    _SIKernelEntry(41, 10, 1.0e-06, 16.9786336864733, 1.0, 0.18503212399786131, 3.891936559344443e-07, 2849, 71),
    _SIKernelEntry(42, 10, 1.0e-07, 19.41745142647582, 1.008224354283156, 0.16047244193360238, 9.950362822931212e-08, 2920, 72),
    _SIKernelEntry(43, 10, 1.0e-08, 21.839105847502786, 1.07570026242443, 0.13372842969057294, 9.88135673566439e-09, 2992, 71),
]

function _si_even_data()
    v = _SI_EVEN_DATA_CACHE[]
    v !== nothing && return v
    return lock(_SI_DATA_LOCK) do
        v2 = _SI_EVEN_DATA_CACHE[]
        v2 !== nothing && return v2
        path = joinpath(@__DIR__, "si_kernels_even.bin")
        raw = Vector{Float64}(undef, _SI_EVEN_TOTAL_FLOATS)
        open(path, "r") do io
            read!(io, raw)
        end
        @inbounds for i in eachindex(raw)
            raw[i] = ltoh(raw[i])
        end
        _SI_EVEN_DATA_CACHE[] = raw
        return raw
    end
end

function _si_kernel_g_leg(e::_SIKernelEntry)
    data = _si_even_data()
    g = zeros(Float64, 2 * e.len - 1)
    @inbounds for k in 1:e.len
        g[2 * k - 1] = data[e.offset + k]
    end
    return g
end

function _si_kernel_entries_for_order(P::Int)
    out = _SIKernelEntry[]
    for e in _SI_KERNEL_INDEX
        e.order == P && push!(out, e)
    end
    return out
end

# Select the best tabulated φ*_P entry for (P, tol): exact match if within 1%,
# otherwise the closest entry with e.tol <= tol (or tightest/loosest boundary).
function _si_select_entry(P::Int, tol::Float64)
    entries = _si_kernel_entries_for_order(P)
    isempty(entries) && throw(ArgumentError("No optimized B2*g SI kernel for order P=$(P) (supported: 4..10)."))
    lt = log10(tol)
    for e in entries
        abs(log10(e.tol) - lt) <= 0.01 && return e
    end
    # entries are sorted from loosest tol (1e-2) to tightest tol.
    best = nothing
    for e in entries
        if e.tol <= tol
            best = e
            break
        end
    end
    return best === nothing ? entries[end] : best
end

# Smooth log-linear interpolation of coarsest grid ratio s*(P, tol) across decades.
function _si_s_star(P::Int, tol::Float64)
    entries = _si_kernel_entries_for_order(P)
    isempty(entries) && throw(ArgumentError("No optimized B2*g SI kernel for order P=$(P) (supported: 4..10)."))
    tol >= entries[1].tol && return entries[1].s_star
    if tol <= entries[end].tol
        # Mild conservative extrapolation beyond tightest tabulated decade for P.
        length(entries) == 1 && return entries[1].s_star
        e1, e2 = entries[end - 1], entries[end]
        slope = (log(e2.s_star) - log(e1.s_star)) / (log10(e2.tol) - log10(e1.tol))
        return max(1.0, e2.s_star * exp(slope * (log10(tol) - log10(e2.tol))))
    end
    lt = log10(tol)
    for i in 1:(length(entries) - 1)
        e1, e2 = entries[i], entries[i + 1]
        if e1.tol >= tol >= e2.tol
            w = (lt - log10(e1.tol)) / (log10(e2.tol) - log10(e1.tol))
            return max(1.0, exp((1.0 - w) * log(e1.s_star) + w * log(e2.s_star)))
        end
    end
    return entries[end].s_star
end

function _si_kernel_by_id(id::Int)
    1 <= id <= length(_SI_KERNEL_INDEX) || throw(ArgumentError("Unknown SI kernel id $(id)."))
    return _SI_KERNEL_INDEX[id]
end

# Select the tabulated φ*_P entry whose c_s is closest to `shape` (unique per P across decades).
function _si_select_entry_by_shape(P::Int, shape::Float64)
    entries = _si_kernel_entries_for_order(P)
    isempty(entries) && throw(ArgumentError("No optimized B2*g SI kernel for order P=$(P) (supported: 4..10)."))
    best = entries[1]
    best_d = abs(best.c_s - shape)
    for e in entries
        d = abs(e.c_s - shape)
        if d < best_d
            best = e
            best_d = d
        end
    end
    return best
end

# ------------------------------------------------------------------------------
# Reference C² Split Tables (c2_splits.json, arXiv:2611.23737) & Table Inversion
# ------------------------------------------------------------------------------
# Exact (tolerance, c_s, truncation_error) records from flatironinstitute/pme_kernels
# for Coulomb (ν = 1) and dispersion (ν = 6) C² splits.
const _SI_C2_COULOMB_TABLE = NTuple{3,Float64}[
    (1.0e-2,  7.216796554100451,  1.0e-2),
    (1.0e-3,  9.50184565707249,   1.0e-3),
    (1.0e-4, 12.02138603859174,   8.07147e-5),
    (1.0e-5, 14.516623238416287,  6.80437e-6),
    (1.0e-6, 16.9786336864733,    5.94622e-7),
    (1.0e-7, 19.41745142647582,   5.31452e-8),
    (1.0e-8, 21.839105847502786,  4.82524e-9),
]

const _SI_C2_DISPERSION_TABLE = NTuple{3,Float64}[
    (1.0e-2,  7.216796554100451,  3.62144e-2),
    (1.0e-3,  9.50184565707249,   7.30064e-3),
    (1.0e-4, 12.02138603859174,   7.43031e-4),
    (1.0e-5, 14.516623238416287,  7.93113e-5),
    (1.0e-6, 16.9786336864733,    7.25005e-6),
    (1.0e-7, 19.41745142647582,   6.66303e-7),
    (1.0e-8, 21.839105847502786,  6.05104e-8),
]

# Analytical ESP splitting bandwidth approximation (pme_kernels/params.py §4.7):
# reproduces χ(1) = ε within 0.01 across ε ∈ [1e-8, 1e-2].
@inline function _si_bandwidth_approx(eps::Float64)
    x = log(1.0 / eps)
    return x + 0.86 * log(max(x, 1.0)) + 0.91
end

# Exact upsampling ratio s = (π / h) / (c_s / r_c) = π r_c / (c_s h).
@inline _si_upsampling_ratio(rc::Float64, c_s::Float64, h::Float64) = (pi * rc) / (c_s * h)

# Smooth log-linear interpolation of coarsest grid spacing ratio h_max/r_c = π / (c_s s*).
function _si_h_over_rc(P::Int, tol::Float64)
    entries = _si_kernel_entries_for_order(P)
    isempty(entries) && throw(ArgumentError("No optimized B2*g SI kernel for order P=$(P) (supported: 4..10)."))
    lt = log10(tol)
    if tol >= entries[1].tol
        return entries[1].h_over_rc
    elseif tol <= entries[end].tol
        length(entries) == 1 && return entries[1].h_over_rc
        e1, e2 = entries[end - 1], entries[end]
        sl = (log(e2.h_over_rc) - log(e1.h_over_rc)) / (log10(e2.tol) - log10(e1.tol))
        return e2.h_over_rc * exp(sl * (lt - log10(e2.tol)))
    end
    for i in 1:(length(entries) - 1)
        e1, e2 = entries[i], entries[i + 1]
        if e1.tol >= tol >= e2.tol
            w = (lt - log10(e1.tol)) / (log10(e2.tol) - log10(e1.tol))
            return exp((1.0 - w) * log(e1.h_over_rc) + w * log(e2.h_over_rc))
        end
    end
    return entries[end].h_over_rc
end

# Exact inversion of the (P, h/r_c) table in _SI_KERNEL_INDEX (entries have strictly decreasing h_over_rc).
function _si_invert_h_over_rc(P::Int, h_over_rc::Float64)
    entries = _si_kernel_entries_for_order(P)
    isempty(entries) && throw(ArgumentError("No optimized B2*g SI kernel for order P=$(P) (supported: 4..10)."))
    (isfinite(h_over_rc) && h_over_rc > 0.0) ||
        throw(ArgumentError("h_over_rc must be finite and positive; got $(h_over_rc)."))
    lh = log(h_over_rc)
    e_hi = entries[1]    # coarsest h_over_rc (tol = 1e-2)
    e_lo = entries[end]  # finest h_over_rc
    if h_over_rc >= e_hi.h_over_rc
        if length(entries) >= 2
            e2 = entries[2]
            sl = (log10(e2.tol) - log10(e_hi.tol)) / (log(e2.h_over_rc) - log(e_hi.h_over_rc))
            tol_est = clamp(10.0^(log10(e_hi.tol) + sl * (lh - log(e_hi.h_over_rc))), 1e-12, 0.5)
        else
            tol_est = e_hi.tol
        end
        c_est = clamp(pi / h_over_rc, 3.0, e_hi.c_s)
        return (tol_table=tol_est, c_s_table=c_est, s_star_table=pi / (c_est * h_over_rc),
                entry_id=e_hi.id, in_table_range=(abs(h_over_rc - e_hi.h_over_rc) <= 1e-12 * e_hi.h_over_rc))
    elseif h_over_rc <= e_lo.h_over_rc
        if length(entries) >= 2
            e1 = entries[end - 1]
            sl = (log10(e_lo.tol) - log10(e1.tol)) / (log(e_lo.h_over_rc) - log(e1.h_over_rc))
            tol_est = clamp(10.0^(log10(e_lo.tol) + sl * (lh - log(e_lo.h_over_rc))), 1e-14, 0.5)
        else
            tol_est = e_lo.tol
        end
        c_est = e_lo.c_s
        return (tol_table=tol_est, c_s_table=c_est, s_star_table=pi / (c_est * h_over_rc),
                entry_id=e_lo.id, in_table_range=(abs(h_over_rc - e_lo.h_over_rc) <= 1e-12 * e_lo.h_over_rc))
    end
    for i in 1:(length(entries) - 1)
        e1, e2 = entries[i], entries[i + 1]
        if e1.h_over_rc >= h_over_rc >= e2.h_over_rc
            w = (lh - log(e1.h_over_rc)) / (log(e2.h_over_rc) - log(e1.h_over_rc))
            tol_est = 10.0^((1.0 - w) * log10(e1.tol) + w * log10(e2.tol))
            c_est = (1.0 - w) * e1.c_s + w * e2.c_s
            s_est = pi / (c_est * h_over_rc)
            eid = w < 0.5 ? e1.id : e2.id
            return (tol_table=tol_est, c_s_table=c_est, s_star_table=s_est,
                    entry_id=eid, in_table_range=true)
        end
    end
    return (tol_table=e_lo.tol, c_s_table=e_lo.c_s, s_star_table=e_lo.s_star,
            entry_id=e_lo.id, in_table_range=true)
end

# Quadrature nodes & pure math helpers for exact (mesh, rc, P, tol) C²+B₂*g grid inversion.
const _B2_OCT_DIRS = let
    ct, wct = gauss_legendre(4; a=0.0, b=1.0)
    ph, wph = gauss_legendre(4; a=0.0, b=0.5 * pi)
    dirs = NTuple{4,Float64}[]
    for i in eachindex(ct), j in eachindex(ph)
        st = sqrt(max(0.0, 1.0 - ct[i] * ct[i]))
        push!(dirs, (st * cos(ph[j]), st * sin(ph[j]), ct[i], wct[i] * wph[j] / (0.5 * pi)))
    end
    Tuple(dirs)
end
const _B2_UR32, _B2_WUR32 = gauss_legendre(32; a=0.0, b=1.0)
const _B2_UT24, _B2_WUT24 = gauss_legendre(24; a=0.0, b=1.0)
const _B2_XQ64, _B2_WQ64 = gauss_legendre(64; a=0.0, b=1.0)
const _B2_GL_CACHE = Dict{Int,Tuple{Vector{Float64},Vector{Float64}}}()

function _b2_gl_01(nq::Int)
    nq == 64 && return _B2_XQ64, _B2_WQ64
    return lock(_SI_DATA_LOCK) do
        get!(_B2_GL_CACHE, nq) do
            gauss_legendre(nq; a=0.0, b=1.0)
        end
    end
end

function _normalize_grid_box(box)
    L = if box isa Definitions.TriclinicBox3
        ntuple(d -> Float64(Definitions.triclinic_perp_heights(box)[d]), 3)
    elseif box isa Real
        v = Float64(box); (v, v, v)
    elseif box isa Tuple || box isa AbstractVector
        length(box) == 3 || throw(ArgumentError("box must have 3 lengths; got length $(length(box))."))
        (Float64(box[1]), Float64(box[2]), Float64(box[3]))
    elseif hasproperty(box, :lengths) && length(getproperty(box, :lengths)) == 3
        ls = getproperty(box, :lengths); (Float64(ls[1]), Float64(ls[2]), Float64(ls[3]))
    else
        throw(ArgumentError("Unsupported box type $(typeof(box))."))
    end
    all(x -> isfinite(x) && x > 0.0, L) || throw(ArgumentError("Box lengths must be finite and positive; got $(L)."))
    return L
end

function _normalize_grid_mesh(mesh, P::Int)
    K = if mesh isa Integer
        k = Int(mesh); (k, k, k)
    elseif mesh isa Tuple || mesh isa AbstractVector
        length(mesh) == 3 || throw(ArgumentError("mesh must have 3 dimensions; got length $(length(mesh))."))
        (Int(mesh[1]), Int(mesh[2]), Int(mesh[3]))
    else
        throw(ArgumentError("Unsupported mesh type $(typeof(mesh))."))
    end
    all(k -> k >= P, K) || throw(ArgumentError("Every mesh dimension $(K) must be >= order $(P)."))
    return K
end

@inline function _b2_interp_tab(tab::Vector{Float64}, q::Float64)
    nq = length(tab)
    t = clamp(q / pi, 0.0, 1.0) * (nq - 1)
    i = min(unsafe_trunc(Int, t) + 1, nq - 1)
    a = t - (i - 1)
    @inbounds return (1.0 - a) * tab[i] + a * tab[i + 1]
end

@inline function _b2_mode_ad_err(Atab::Vector{Float64}, Etatab::Vector{Float64},
                                 q1::Float64, q2::Float64, q3::Float64)
    q2sum = q1 * q1 + q2 * q2 + q3 * q3
    q2sum > 1e-18 || return 0.0
    A1 = _b2_interp_tab(Atab, q1); A2 = _b2_interp_tab(Atab, q2); A3 = _b2_interp_tab(Atab, q3)
    H = (_b2_interp_tab(Etatab, q1) + _b2_interp_tab(Etatab, q2) + _b2_interp_tab(Etatab, q3)) / q2sum
    p = (1.0 + A1) * (1.0 + A2) * (1.0 + A3)
    return max(0.0, 1.0 - 1.0 / ((1.0 + H) * p * p))
end

function _c2_coulomb_ref_power(c::Float64)
    w = fewest_pswf_c2_coulomb_profile(c)
    inv_norm = 0.5 / w[1]
    s = 0.0
    @inbounds for k in eachindex(_B2_XQ64)
        cv = _leg_eval(w, _B2_XQ64[k]) * inv_norm
        s += _B2_WQ64[k] * cv * cv
    end
    return 2.0 * pi * s
end

function _c2_dispersion_ref_power(c::Float64)
    _, _, _, ds6 = fewest_pswf_c2_dispersion_profile(c)
    inside = 0.0
    @inbounds for k in eachindex(_B2_XQ64)
        r = _B2_XQ64[k]
        v = r * _leg_eval(ds6, r)
        inside += _B2_WQ64[k] * (v * v) * (r * r)
    end
    return (2.0 * pi)^3 * 4.0 * pi * (inside + 36.0 / 11.0)
end

@inline function _c2_coulomb_mode_pow(xq::Vector{Float64}, wchi::Vector{Float64}, u::Float64)
    ch = 0.0
    @inbounds for q in eachindex(xq)
        ch += wchi[q] * cos(u * xq[q])
    end
    ch *= 2.0
    return ch * ch
end

@inline function _c2_disp_mode_pow(xq::Vector{Float64}, w_dphi::Vector{Float64}, u::Float64)
    beta_ref = 7.0
    pref_g = (pi^1.5) * (beta_ref^3) / 3.0
    v = u / (2.0 * beta_ref); v2 = v * v
    g0 = pref_g * ((1.0 - 2.0 * v2) * exp(-v2) + 2.0 * (v2 * v) * sqrt(pi) * _host_erfc(v))
    dg = 0.0
    @inbounds for q in eachindex(xq)
        kr = u * xq[q]
        dg += w_dphi[q] * (kr < 1e-4 ? (1.0 - kr * kr / 6.0) : sin(kr) / kr)
    end
    sh = g0 + dg
    u2 = u * u
    return 4.0 * pi * (u2 * u2) * (sh * sh)
end

function _eval_c2_b2_profiles_at_c(c::Float64, u_axes::NTuple{3,Float64}, ref_pow::Float64,
                                   profiles::Vector{Tuple{Vector{Float64},Vector{Float64}}},
                                   dispersion::Bool)
    nw = length(profiles)
    rec_pow = zeros(Float64, nw)
    trunc_pow = 0.0
    u1, u2, u3 = u_axes
    u_corner = hypot(u1, u2, u3)
    u_hi = max(2.8 * u_corner, 4.0 * c)
    # Alias-free Gauss-Legendre order: π * nq > 1.7 * u_hi so cos(u*x) / sin(u*x) never aliases.
    nq = max(64, cld(ceil(Int, 0.58 * u_hi) + 24, 16) * 16)
    xq, wq = _b2_gl_01(nq)
    wtab = Vector{Float64}(undef, nq)
    if !dispersion
        wleg = fewest_pswf_c2_coulomb_profile(c)
        inv_norm = 0.5 / wleg[1]
        @inbounds for k in 1:nq
            wtab[k] = wq[k] * _leg_eval(wleg, xq[k]) * inv_norm
        end
    else
        _, _, s6, _ = fewest_pswf_c2_dispersion_profile(c)
        @inbounds for k in 1:nq
            r = xq[k]
            wtab[k] = 4.0 * pi * wq[k] * (r * r) * (_leg_eval(s6, r) - _phi6_gauss_host(r * r, 7.0))
        end
    end
    # Inside Brillouin box + corner shell [0, u_corner]: evaluate isotropic mp(u) ONCE per radial node.
    @inbounds for k in eachindex(_B2_UR32)
        u = u_corner * _B2_UR32[k]; du = u_corner * _B2_WUR32[k]
        mp = dispersion ? _c2_disp_mode_pow(xq, wtab, u) : _c2_coulomb_mode_pow(xq, wtab, u)
        base_wt = du * mp
        for (nx, ny, nz, dOm) in _B2_OCT_DIRS
            q1 = pi * u * nx / u1; q2 = pi * u * ny / u2; q3 = pi * u * nz / u3
            wt_u = dOm * base_wt
            if q1 <= pi && q2 <= pi && q3 <= pi
                for wi in 1:nw
                    Atab, Etatab = profiles[wi]
                    rec_pow[wi] += wt_u * _b2_mode_ad_err(Atab, Etatab, q1, q2, q3)
                end
            else
                trunc_pow += wt_u
            end
        end
    end
    # Outside Brillouin box [u_corner, u_hi]: entire sphere is truncated (cancellation-free log-GL).
    lrat = log(u_hi / u_corner)
    @inbounds for k in eachindex(_B2_UT24)
        u = u_corner * exp(_B2_UT24[k] * lrat)
        du = u * lrat * _B2_WUT24[k]
        mp = dispersion ? _c2_disp_mode_pow(xq, wtab, u) : _c2_coulomb_mode_pow(xq, wtab, u)
        trunc_pow += du * mp
    end
    est_dir = sqrt(max(trunc_pow / ref_pow, 0.0))
    est_recs = Float64[sqrt(max(rec_pow[wi] / ref_pow, 0.0)) for wi in 1:nw]
    return est_dir, est_recs
end
