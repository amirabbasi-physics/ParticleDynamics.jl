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
