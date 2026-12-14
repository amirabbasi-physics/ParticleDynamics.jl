# ==============================================================================
#   u-Series Splitting Kernels (1/r Coulomb & 1/r⁶ Dispersion)
# ==============================================================================
# Predescu, Lerer, Lippert, Towles, Grossman, Dirks & Shaw, J. Chem. Phys. 152,
# 084113 (2020) (arXiv:1911.01377):
#   - Coulomb (α = 1) C⁰ / C¹ / C² splits (Eqs. 14, 19–28, Tables 1 & 2) +
#     general Newton solvers for arbitrary base b > 1.
#   - Dispersion (α = 6) C⁰ / C¹ / C² splits (Appendices A–B, φ̃(6) = 8/√(2π)).
#   - Full AbstractSplit / AbstractDispersionSplit protocol, zero-LUT GPU
#     spectral evaluators (F64 & F32, 0 B spill), Chebyshev near coefficients,
#     and analytical tolerance/error/term-count estimators.
#
# Convention note (Eq. 28 & Table 2, s₀ ≠ 1):
#   Table 2 tabulates w₀ multiplying G_σ(r/s₀) = s₀ G_{σ s₀}(r), so the j = 0
#   far term is (2 ln(b)/√(2π σ²)) w₀ exp(-r²/(2 (σ s₀)²)) with exact 3D FT
#   4π ln(b) σ² (w₀ s₀³) exp(-½ (σ s₀)² k²). For s₀ = 1, w₀ s₀³ = w₀ s₀² = w₀.

"""
    USERIES_TABLE1_C2

First three `C²`-continuous Coulomb u-series solutions from the `C¹` construction
(`s₀ = 1`, Eq. 27 / Table 1 of Predescu et al. 2020): `(b, r0, w0, Mb)`.
"""
const USERIES_TABLE1_C2 = (
    (b=1.62976708826776469, r0=2.75200266680234223, w0=1.00780697934380681, Mb=1.1581353891097703e-4),
    (b=1.32070036405934420, r0=4.39145547116383425, w0=1.00188914114811980, Mb=5.5826509284020404e-8),
    (b=1.21812525709410644, r0=5.63552881512711037, w0=1.00090146156033341, Mb=3.88893935122785e-11),
)

"""
    USERIES_TABLE2_B2

Exact `b = 2` Coulomb u-series parameters for `C⁰`, `C¹`, and `C²` constructions
(Eqs. 19, 24, 28 / Table 2 of Predescu et al. 2020).
"""
const USERIES_TABLE2_B2 = (
    c0=(b=2.0, r0=1.84309078551204634, w0=1.00000000000000000, s0=1.00000000000000000),
    c1=(b=2.0, r0=1.98925368390802627, w0=0.994446492762232252, s0=1.00000000000000000),
    c2=(b=2.0, r0=2.39427106444012661, w0=0.892857784448501290, s0=1.02474173246377476),
)

# ------------------------------------------------------------------------------
# BSA Error Bounds, Periodic Term Count & General Newton Parameter Solvers
# ------------------------------------------------------------------------------

"""
    useries_bsa_bound(b; alpha=1) -> Float64

Asymptotic BSA relative error bound `M_{α,b}` (Eq. 14 for `α = 1`, Eq. B3 for `α ∈ (2, 6)`).
"""
function useries_bsa_bound(b::Real; alpha::Int=1)
    bf = Float64(b)
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("u-series base b must be finite and > 1; got $(b)."))
    d = log(bf); e = exp(-(pi * pi) / (2.0 * d))
    alpha == 1 && return 2.0 * sqrt(2.0) * e
    alpha == 2 && return 2.0 * sqrt(2.0 * pi) * (1.0 + (pi / d)^2)^0.25 * e
    alpha == 6 && return sqrt(2.0 * pi) * (9.0 + (pi / d)^2)^1.25 * e
    throw(ArgumentError("Unsupported u-series exponent alpha=$(alpha); expected 1, 2, or 6."))
end

"""
    useries_num_terms(b, sigma, L, tol=1e-12; alpha=1) -> Int

Minimum number of far Gaussian terms `K >= 1` (`j = 0..K-1`) for the periodic k-space
truncation bound Eq. (33) / Eq. (F4) to fall below `tol` in a box of max side `L`.
"""
function useries_num_terms(b::Real, sigma::Real, L::Real, tol::Real=1e-12; alpha::Int=1)
    bf = Float64(b); sf = Float64(sigma); Lf = Float64(L); tf = Float64(tol)
    (isfinite(bf) && bf > 1.0 && isfinite(sf) && sf > 0.0 && isfinite(Lf) && Lf > 0.0 &&
     isfinite(tf) && 0.0 < tf < 1.0) || throw(ArgumentError("Invalid useries_num_terms arguments."))
    alpha in (1, 6) || throw(ArgumentError("Unsupported alpha=$(alpha); expected 1 or 6."))
    log_tol = log(tf); lb = log(bf); coeff = 2.0 * (pi * sf / Lf)^2
    k_exp = alpha == 1 ? 2.0 : -3.0; b2 = bf * bf; b2n = 1.0
    for N in 1:64
        b2n *= b2
        (k_exp * Float64(N) * lb - (b2n - 1.0) * coeff) <= log_tol && return N
    end
    return 64
end

@inline _useries_c_alpha(b::T, alpha::Int) where {T<:AbstractFloat} =
    alpha == 1 ? (T(2) * log(b) / sqrt(T(2) * T(pi))) : (log(b) / T(8))

function _useries_tail_derivs(r::T, b::T, alpha::Int) where {T<:AbstractFloat}
    c_a = _useries_c_alpha(b, alpha)
    ib = one(T) / b; ib2 = ib * ib; iba = alpha == 1 ? ib : (ib2 * ib2 * ib2); r2 = r * r
    f0 = zero(T); f1 = zero(T); f2 = zero(T); f3 = zero(T)
    baj = one(T); b2j = one(T); tol = eps(T) * T(1e-3)
    for _ in 1:1200
        baj *= iba; b2j *= ib2; x = r2 * b2j; ej = baj * exp(-T(0.5) * x)
        f0 += ej; f1 += -r * b2j * ej
        f2 += (x - one(T)) * b2j * ej; f3 += -r * (x - T(3)) * b2j * b2j * ej
        ej < tol * max(f0, T(floatmin(Float64))) && break
    end
    return c_a * f0, c_a * f1, c_a * f2, c_a * f3
end

function _bisect_newton_root(f_df, a::T, c::T) where {T<:AbstractFloat}
    fa = f_df(a)[1]
    for _ in 1:64
        m = T(0.5) * (a + c); fm = f_df(m)[1]
        fa * fm <= zero(T) ? (c = m) : (a = m; fa = fm)
    end
    r = T(0.5) * (a + c)
    for _ in 1:24
        v, d = f_df(r); abs(d) > T(1e-30) || break
        dr = -v / d; rn = r + dr
        (rn <= a || rn >= c) && break
        r = rn; abs(dr) <= eps(T) * T(4) * r && break
    end
    return r
end

function _solve_useries_c0_newton(b::T, alpha::Int) where {T<:AbstractFloat}
    c_a = _useries_c_alpha(b, alpha)
    h0(r) = begin
        t0, t1, _, _ = _useries_tail_derivs(r, b, alpha)
        e0 = c_a * exp(-T(0.5) * r * r); f0 = e0 + t0; f1 = -r * e0 + t1; ra = r^alpha
        (ra * f0 - one(T), T(alpha) * (r^(alpha - 1)) * f0 + ra * f1)
    end
    rmax = max(T(16), T(2.5) * sqrt(T(pi)^2 / log(b))); nscan = 3200
    rp = T(0.2); vp = h0(rp)[1]
    for i in 1:nscan
        r = T(0.2) + (rmax - T(0.2)) * T(i) / T(nscan); v = h0(r)[1]
        vp * v <= zero(T) && return _bisect_newton_root(h0, rp, r), one(T), one(T)
        rp = r; vp = v
    end
    throw(ArgumentError("Failed to bracket C0 u-series root for b=$(Float64(b)), alpha=$(alpha)."))
end

function _solve_useries_c1_newton(b::T, alpha::Int) where {T<:AbstractFloat}
    c_a = _useries_c_alpha(b, alpha); aT = T(alpha)
    h1_full(r) = begin
        t0, t1, t2, t3 = _useries_tail_derivs(r, b, alpha)
        ra = r^alpha; ra1 = ra * r; u = r * t0 + t1; du = t0 + r * t1 + t2; d2u = T(2) * t1 + r * t2 + t3
        (aT - r * r + ra1 * u, -T(2) * r + (aT + one(T)) * ra * u + ra1 * du,
         -T(2) + (aT + one(T)) * aT * (r^(alpha - 1)) * u + T(2) * (aT + one(T)) * ra * du + ra1 * d2u)
    end
    rmax = max(T(16), T(2.5) * sqrt(T(pi)^2 / log(b))); nscan = 4000
    rp = T(0.3); vp, dp, _ = h1_full(rp); a = zero(T); c = zero(T); found = false
    min_r = zero(T); min_v = T(Inf)
    for i in 1:nscan
        r = T(0.3) + (rmax - T(0.3)) * T(i) / T(nscan); v, d, _ = h1_full(r)
        if vp * v <= zero(T); a = rp; c = r; found = true; break; end
        if dp <= zero(T) && d >= zero(T) && v > zero(T) && v < min_v; min_v = v; min_r = T(0.5) * (rp + r); end
        rp = r; vp = v; dp = d
    end
    r = zero(T)
    if min_v < T(1e-5)
        rt = min_r
        for _ in 1:30
            _, d, d2 = h1_full(rt); abs(d2) > T(1e-30) || break
            dr = -d / d2; rt += dr; abs(dr) <= eps(T) * T(8) * rt && break
        end
        if abs(h1_full(rt)[1]) <= T(1e-10)
            T === Float64 && return setprecision(BigFloat, 140) do; map(Float64, _solve_useries_c1_newton(BigFloat(b), alpha)); end
            r = rt
        end
    end
    if r == zero(T)
        found || throw(ArgumentError("Failed to bracket C1 u-series root for b=$(Float64(b)), alpha=$(alpha)."))
        r = _bisect_newton_root(x -> (p = h1_full(x); (p[1], p[2])), a, c)
    end
    t0 = _useries_tail_derivs(r, b, alpha)[1]
    return r, (one(T) / (r^alpha) - t0) / (c_a * exp(-T(0.5) * r * r)), one(T)
end

function _solve_useries_c2_newton(b::T, alpha::Int) where {T<:AbstractFloat}
    c_a = _useries_c_alpha(b, alpha); aT = T(alpha); ap1 = aT + one(T); ap2 = aT + T(2)
    h2_full(r) = begin
        t0, t1, t2, t3 = _useries_tail_derivs(r, b, alpha)
        ir = one(T) / r; ira = ir^alpha; ira1 = ira * ir; ira2 = ira1 * ir; ira3 = ira2 * ir
        D0 = ira - t0; D1 = aT * ira1 + t1; D2 = aT * ap1 * ira2 - t2
        dD0 = -D1; dD1 = -D2; dD2 = -aT * ap1 * ap2 * ira3 - t3
        h = r * D1 * D1 - D0 * D1 - r * D0 * D2
        dh = D1 * D1 + T(2) * r * D1 * dD1 - dD0 * D1 - D0 * dD1 - D0 * D2 - r * dD0 * D2 - r * D0 * dD2
        (h, dh, D0, D1)
    end
    rmax = max(T(16), T(2.5) * sqrt(T(pi)^2 / log(b))); nscan = 4000
    prev_ok = false; prev_h = zero(T); prev_r = T(0.3); a = zero(T); c = zero(T); found = false
    for i in 0:nscan
        r = T(0.3) + (rmax - T(0.3)) * T(i) / T(nscan)
        h, _, D0, D1 = h2_full(r); ok = (D0 > zero(T)) && (D1 > zero(T))
        if prev_ok && ok && prev_h * h <= zero(T); a = prev_r; c = r; found = true; break; end
        prev_ok = ok; prev_h = h; prev_r = r
    end
    found || throw(ArgumentError("Failed to bracket C2 u-series root for b=$(Float64(b)), alpha=$(alpha)."))
    r = _bisect_newton_root(x -> (p = h2_full(x); (p[1], p[2])), a, c)
    _, _, D0, D1 = h2_full(r); gamma = D1 / (r * D0)
    return r, (D0 / c_a) * exp(T(0.5) * gamma * r * r), one(T) / sqrt(gamma)
end

function _tail1_rb_derivs_bf(r::BigFloat, b::BigFloat)
    inv_s2p = one(BigFloat) / sqrt(BigFloat(2) * BigFloat(pi))
    c = BigFloat(2) * log(b) * inv_s2p; dc_db = BigFloat(2) * inv_s2p / b
    s0 = zero(BigFloat); s1 = zero(BigFloat); s2 = zero(BigFloat); s3 = zero(BigFloat)
    sb0 = zero(BigFloat); sb1 = zero(BigFloat); sb2 = zero(BigFloat)
    ib = one(BigFloat) / b; ib2 = ib * ib; r2 = r * r; bj = one(BigFloat); b2j = one(BigFloat)
    tol = BigFloat(10)^-34
    for j in 1:1500
        bj *= ib; b2j *= ib2; x = r2 * b2j; ej = bj * exp(-BigFloat(0.5) * x); jb = BigFloat(j) * ib
        s0 += ej; s1 += -r * b2j * ej; s2 += (x - one(BigFloat)) * b2j * ej; s3 += -r * (x - BigFloat(3)) * b2j * b2j * ej
        sb0 += jb * (x - one(BigFloat)) * ej; sb1 += -r * b2j * jb * (x - BigFloat(3)) * ej
        sb2 += b2j * jb * (x * x - BigFloat(6) * x + BigFloat(3)) * ej
        ej < tol * max(s0, BigFloat(1e-300)) && break
    end
    return c * s0, c * s1, c * s2, c * s3, dc_db * s0 + c * sb0, dc_db * s1 + c * sb1, dc_db * s2 + c * sb2
end

"""
    solve_useries_c2_branch(branch::Integer) -> NamedTuple{(:b, :r0, :w0, :s0, :Mb)}

2D Newton solver for Eq. (27) (`s₀ = 1` `C²`-continuous Coulomb u-series); reproduces
Table 1 (`branch ∈ 1:3`) of Predescu et al. (2020) to `< 1e-15`.
"""
function solve_useries_c2_branch(branch::Integer)
    1 <= branch <= 3 || throw(ArgumentError("branch must lie in 1..3; got $(branch)."))
    b_init, r_init = ((1.63, 2.75), (1.32, 4.39), (1.22, 5.64))[Int(branch)]
    return setprecision(BigFloat, 160) do
        b = BigFloat(b_init); r = BigFloat(r_init)
        for _ in 1:40
            t0, t1, t2, t3, tb0, tb1, tb2 = _tail1_rb_derivs_bf(r, b)
            F1 = one(BigFloat) / (r * r) - one(BigFloat) + r * t0 + t1
            F2 = -BigFloat(2) / (r^3) + t0 + r * t1 + t2
            J11 = F2; J12 = r * tb0 + tb1; J21 = BigFloat(6) / (r^4) + BigFloat(2) * t1 + r * t2 + t3; J22 = tb0 + r * tb1 + tb2
            det = J11 * J22 - J12 * J21
            dr = -(J22 * F1 - J12 * F2) / det; db = -(-J21 * F1 + J11 * F2) / det
            r += dr; b += db; max(abs(dr), abs(db)) < BigFloat(10)^-30 && break
        end
        t0 = _tail1_rb_derivs_bf(r, b)[1]
        c1 = BigFloat(2) * log(b) / sqrt(BigFloat(2) * BigFloat(pi))
        bf = Float64(b)
        (b=bf, r0=Float64(r), w0=Float64((one(BigFloat) / r - t0) / (c1 * exp(-BigFloat(0.5) * r * r))),
         s0=1.0, Mb=useries_bsa_bound(bf; alpha=1))
    end
end

const _USERIES_PARAM_CACHE = Dict{Tuple{Float64,Symbol,Int},NamedTuple{(:b,:r0,:w0,:s0,:Mb,:continuity),Tuple{Float64,Float64,Float64,Float64,Float64,Symbol}}}()

"""
    useries_solve_params(b; continuity=:c1, alpha=1, use_tables=true) -> NamedTuple

Solve for dimensionless (`σ = 1`) parameters `(b, r0, w0, s0, Mb, continuity)` for
arbitrary base `b > 1.02`, `continuity ∈ (:c0, :c1, :c2)`, and `alpha ∈ (1, 6)`.
"""
function useries_solve_params(b::Real; continuity::Symbol=:c1, alpha::Int=1, use_tables::Bool=true)
    bf = Float64(b)
    (isfinite(bf) && bf > 1.02) || throw(ArgumentError("u-series base b must be finite and > 1.02; got $(b)."))
    continuity in (:c0, :c1, :c2) || throw(ArgumentError("continuity must be :c0, :c1, or :c2; got :$(continuity)."))
    alpha in (1, 6) || throw(ArgumentError("alpha must be 1 (Coulomb) or 6 (dispersion); got $(alpha)."))
    Mb = useries_bsa_bound(bf; alpha=alpha)
    if use_tables && alpha == 1
        if abs(bf - 2.0) <= 1e-14
            row = getfield(USERIES_TABLE2_B2, continuity)
            return (b=2.0, r0=row.r0, w0=row.w0, s0=row.s0, Mb=Mb, continuity=continuity)
        end
        if continuity === :c1 || continuity === :c2
            for row in USERIES_TABLE1_C2
                abs(bf - row.b) <= 1e-13 && return (b=row.b, r0=row.r0, w0=row.w0, s0=1.0, Mb=row.Mb, continuity=continuity)
            end
        end
        cached = get(_USERIES_PARAM_CACHE, (bf, continuity, alpha), nothing)
        cached !== nothing && return cached
    end
    solve_fn = continuity === :c0 ? _solve_useries_c0_newton : (continuity === :c1 ? _solve_useries_c1_newton : _solve_useries_c2_newton)
    r0, w0, s0 = Mb < 1e-6 ? setprecision(BigFloat, 140) do
        rb, wb, sb = solve_fn(BigFloat(bf), alpha); (Float64(rb), Float64(wb), Float64(sb))
    end : solve_fn(bf, alpha)
    res = (b=bf, r0=r0, w0=w0, s0=s0, Mb=Mb, continuity=continuity)
    use_tables && length(_USERIES_PARAM_CACHE) < 256 && (_USERIES_PARAM_CACHE[(bf, continuity, alpha)] = res)
    return res
end

# ------------------------------------------------------------------------------
# Coulomb (1/r) u-Series Split: `USeriesSplit <: AbstractSplit`
# ------------------------------------------------------------------------------

"""
    USeriesSplit(rc; base=nothing, continuity=:c1, table=nothing) <: AbstractSplit

Exact u-series decomposition of `1/r` (Predescu et al. 2020): smooth Gaussian-sum far
potential `F(r)` and exact truncated near potential `N(r) = 1/r - F(r)` (`r < rc`),
`C⁰`/`C¹`/`C²` continuous at `rc = r₀ σ`.
"""
struct USeriesSplit <: AbstractSplit
    cutoff::Float64; b::Float64; sigma::Float64; r0::Float64; w0::Float64; s0::Float64
    continuity::Symbol; Mb::Float64
    es::Vector{Float64}; des::Vector{Float64}; far0::Float64; bgcoef::Float64
end

function _useries_far_and_force(s::Float64, sigma::Float64, b::Float64, w0::Float64, s0::Float64, alpha::Int)
    inv_s2 = 1.0 / (sigma * sigma)
    pref = alpha == 1 ? (2.0 * log(b) / (sqrt(2.0 * pi) * sigma)) : (log(b) / (8.0 * sigma^6))
    is02 = 1.0 / (sigma * s0)^2
    e0 = w0 * exp(-0.5 * s * is02); fval = e0; fder = is02 * e0
    ib = 1.0 / b; ib2 = ib * ib; iba = alpha == 1 ? ib : (ib2 * ib2 * ib2)
    baj = 1.0; inv_a2 = inv_s2
    for _ in 1:800
        baj *= iba; inv_a2 *= ib2
        ej = baj * exp(-0.5 * s * inv_a2)
        fval += ej; fder += inv_a2 * ej
        ej < 1e-18 * fval && break
    end
    return pref * fval, pref * fder
end

function USeriesSplit(rc::Real; base::Union{Nothing,Real}=nothing,
                      continuity::Symbol=:c1, table::Union{Nothing,Integer}=nothing)
    rcf = Float64(rc)
    (isfinite(rcf) && rcf > 0.0) || throw(ArgumentError("USeriesSplit cutoff rc must be positive; got $(rc)."))
    p = if table !== nothing
        ti = Int(table); 1 <= ti <= 3 || throw(ArgumentError("table must be 1, 2, or 3; got $(table)."))
        row = USERIES_TABLE1_C2[ti]
        (b=row.b, r0=row.r0, w0=row.w0, s0=1.0, Mb=row.Mb, continuity=:c2)
    elseif base === nothing
        continuity === :c2 ?
            (row = USERIES_TABLE1_C2[1]; (b=row.b, r0=row.r0, w0=row.w0, s0=1.0, Mb=row.Mb, continuity=:c2)) :
            useries_solve_params(2.0; continuity=continuity, alpha=1)
    else
        useries_solve_params(Float64(base); continuity=continuity, alpha=1)
    end
    sigma = rcf / p.r0
    es = chebyshev_fit_adaptive(u -> (r = 0.5 * (u + 1.0) * rcf; 1.0 - r * _useries_far_and_force(r * r, sigma, p.b, p.w0, p.s0, 1)[1]); tol=2e-14)
    des = 2.0 .* chebyshev_derivative(es)
    far0 = (2.0 * log(p.b) / (sqrt(2.0 * pi) * sigma)) * (p.w0 + 1.0 / (p.b - 1.0))
    xq, wq = gauss_legendre(64; a=0.0, b=rcf)
    bgcoef = 2.0 * pi * sum(wq[q] * xq[q] * (1.0 - xq[q] * _useries_far_and_force(xq[q]^2, sigma, p.b, p.w0, p.s0, 1)[1]) for q in eachindex(xq))
    return USeriesSplit(rcf, p.b, sigma, p.r0, p.w0, p.s0, p.continuity, p.Mb, es, des, far0, bgcoef)
end
USeriesSplit(rc::Real, b::Real; continuity::Symbol=:c1) = USeriesSplit(rc; base=b, continuity=continuity)

self_coefficient(sp::USeriesSplit) = sp.far0
cutoff_energy(sp::USeriesSplit, rc::Real) =
    abs(Float64(rc) - sp.cutoff) <= 1e-12 * sp.cutoff ? 0.0 : split_short_potential(sp, Float64(rc))
background_coefficient(sp::USeriesSplit) = sp.bgcoef
long_range_correction(sp::USeriesSplit, s::Float64) =
    _useries_far_and_force(max(s, 0.0), sp.sigma, sp.b, sp.w0, sp.s0, 1)
device_pair_kernel(sp::USeriesSplit, ::Type{T}) where {T} =
    ProlatePairKernel{T,length(sp.es),length(sp.des)}(T(1.0 / sp.cutoff), Tuple(T.(sp.es)), Tuple(T.(sp.des)))

"""
    coulomb_near_coefficients(sp::USeriesSplit) -> NamedTuple{(:es, :des, :cutoff)}

Chebyshev near-potential coefficients `es` of `E_s(t) = r N(r)` on `t = r/rc`, exact
derivative `des = dE_s/dt`, and `cutoff`.
"""
coulomb_near_coefficients(sp::USeriesSplit) = (es=sp.es, des=sp.des, cutoff=sp.cutoff)

"""
    split_short_potential(sp, r) -> Float64

Exact short-range potential `N(r)` (`1/r - F(r)` for Coulomb, `1/r⁶ - Φ₆(r)` for
dispersion) for `0 < r < rc`, and `0.0` for `r >= rc`.
"""
function split_short_potential(sp::USeriesSplit, r::Real)
    rf = Float64(r); rf >= sp.cutoff && return 0.0
    rf > 0.0 || throw(DomainError(r, "r must be positive."))
    return 1.0 / rf - _useries_far_and_force(rf * rf, sp.sigma, sp.b, sp.w0, sp.s0, 1)[1]
end

"""
    split_short_force(sp, r) -> Float64

Exact short-range force factor `-(1/r) dN/dr` for `0 < r < rc`, and `0.0` for `r >= rc`.
"""
function split_short_force(sp::USeriesSplit, r::Real)
    rf = Float64(r); rf >= sp.cutoff && return 0.0
    rf > 0.0 || throw(DomainError(r, "r must be positive."))
    return 1.0 / (rf * rf * rf) - _useries_far_and_force(rf * rf, sp.sigma, sp.b, sp.w0, sp.s0, 1)[2]
end

"""
    split_fourier(sp, k) -> Float64

Exact 3D Fourier transform `ĝ(k)` of the u-series far kernel at wavevector magnitude `k`.
"""
split_fourier(sp::USeriesSplit, k::Real) = (kf = Float64(k); kf > 0.0 ? spectral_g_only(useries_spectral(sp, Float64), kf) : 0.0)

"""
    split_fourier_derivative(sp, k) -> Float64

Exact radial derivative `dĝ/dk` of the u-series Fourier kernel at wavevector magnitude `k`.
"""
split_fourier_derivative(sp::USeriesSplit, k::Real) = (kf = Float64(k); kf > 0.0 ? spectral_g(useries_spectral(sp, Float64), kf)[2] * kf : 0.0)

"""
    split_self_energy(sp) -> Float64

Self-energy coefficient (`F(0)` for Coulomb, `Φ₆(0)` for dispersion).
"""
split_self_energy(sp::USeriesSplit) = sp.far0

"""
    split_background(sp::USeriesSplit) -> Float64

Neutralizing background coefficient `½ ∫ N(r) d³r` (`U_bg = -C bgcoef Q² / V`).
"""
split_background(sp::USeriesSplit) = sp.bgcoef

"""
    split_cutoff(sp) -> Float64

Real-space cutoff radius `rc` of the u-series split.
"""
split_cutoff(sp::USeriesSplit) = sp.cutoff

# ------------------------------------------------------------------------------
# Device-Callable Spectral Evaluators (Coulomb: F64 & F32, Zero LUTs, 0 B Spill)
# ------------------------------------------------------------------------------

"""
    USeriesSpectral{T}

Zero-LUT, GPU-callable spectral evaluator for `USeriesSplit` (`T ∈ (Float64, Float32)`)
implementing `spectral_g`, `spectral_g_only`, and `spectral_ad_*`.
"""
struct USeriesSpectral{T<:AbstractFloat}
    b2::T; sigma2::T; w0s03::T; a02::T; pref::T; max_terms::Int32
end

"""
    FastUSeriesSpectral32

Alias for native `Float32` `USeriesSpectral{Float32}`.
"""
const FastUSeriesSpectral32 = USeriesSpectral{Float32}

"""
    useries_spectral(sp::USeriesSplit, ::Type{T}=Float64; max_terms=512) -> USeriesSpectral{T}

Build the GPU-callable spectral evaluator for `USeriesSplit`.
"""
function useries_spectral(sp::USeriesSplit, ::Type{T}=Float64; max_terms::Integer=(T === Float32 ? 256 : 512)) where {T<:AbstractFloat}
    s2 = sp.sigma * sp.sigma
    return USeriesSpectral{T}(T(sp.b * sp.b), T(s2), T(sp.w0 * sp.s0^3),
                              T((sp.sigma * sp.s0)^2), T(4.0 * pi * log(sp.b) * s2), Int32(max_terms))
end

@inline function spectral_g_only(s::USeriesSpectral{T}, k::T) where {T<:AbstractFloat}
    k2 = k * k; g = s.w0s03 * exp(-T(0.5) * s.a02 * k2); b2j = one(T)
    arg_cap = T === Float32 ? T(88.0) : T(709.0); tol = T === Float32 ? T(1e-8) : T(1e-17)
    for _ in Int32(1):s.max_terms
        b2j *= s.b2; arg = T(0.5) * (b2j * s.sigma2) * k2
        arg > arg_cap && break
        ej = b2j * exp(-arg); g += ej
        (arg > T(2)) & (ej <= tol * g) && break
    end
    return s.pref * g
end

@inline function spectral_g(s::USeriesSpectral{T}, k::T) where {T<:AbstractFloat}
    k2 = k * k; e0 = s.w0s03 * exp(-T(0.5) * s.a02 * k2); g = e0; gpk = -s.a02 * e0; b2j = one(T)
    arg_cap = T === Float32 ? T(88.0) : T(709.0); tol = T === Float32 ? T(1e-8) : T(1e-17)
    for _ in Int32(1):s.max_terms
        b2j *= s.b2; aj2 = b2j * s.sigma2; arg = T(0.5) * aj2 * k2
        arg > arg_cap && break
        ej = b2j * exp(-arg); g += ej; gpk = muladd(-aj2, ej, gpk)
        (arg > T(2)) & (ej <= tol * g) & (aj2 * ej <= tol * abs(gpk)) && break
    end
    return s.pref * g, s.pref * gpk
end
@inline spectral_g(s::USeriesSpectral{Float64}, k::Float32) = map(Float32, spectral_g(s, Float64(k)))
@inline spectral_g_only(s::USeriesSpectral{Float64}, k::Float32) = Float32(spectral_g_only(s, Float64(k)))

# ------------------------------------------------------------------------------
# Tolerance Selection & Analytical Error Estimator (for AutoTune)
# ------------------------------------------------------------------------------

function _useries_ad_alias_coeff(P::Int)
    odd_df = 1.0
    for k in 1:2:(2 * P - 3); odd_df *= Float64(k); end
    return (16.0 / (2 * P - 1)) * (odd_df / sqrt(2.0)) * sqrt(pi)
end

"""
    useries_error_estimate(rc, b, sigma, h, P; continuity=:c1, influence=:optimal,
                           a_chg=0.35*rc, s0=1.0, w0=1.0) -> NamedTuple

Analytical direct (BSA splitting) and reciprocal (mesh aliasing) relative RMS force
error estimate returning `(direct, reciprocal, total, Mb, alpha_eq)`.
"""
function useries_error_estimate(rc::Real, b::Real, sigma::Real, h::Real, P::Integer;
                                continuity::Symbol=:c1, influence::Symbol=:optimal,
                                a_chg::Real=0.35 * Float64(rc), s0::Real=1.0, w0::Real=1.0)
    rcf = Float64(rc); bf = Float64(b); sf = Float64(sigma); hf = Float64(h)
    Pi = Int(P); ac = Float64(a_chg); s0f = Float64(s0); w0f = Float64(w0)
    (isfinite(rcf) && rcf > 0.0 && isfinite(bf) && bf > 1.0 && isfinite(sf) && sf > 0.0 &&
     isfinite(hf) && hf > 0.0 && Pi >= 2) || throw(ArgumentError("Invalid useries_error_estimate arguments."))
    Mb = useries_bsa_bound(bf; alpha=1)
    cont_fac = continuity === :c0 ? 1.25 : (continuity === :c2 ? 0.90 : 1.0)
    e_dir = 0.75 * cont_fac * sqrt(ac / rcf) * hypot(1.0, 2.0 * pi / log(bf)) * Mb
    alpha_eq = 1.0 / (sqrt(2.0) * sf * s0f)
    opt_scale = (influence === :optimal || influence === :useries || influence === :p3m_ad) ? 0.75 : 1.0
    u_amp = sqrt(max(log(bf) * w0f * s0f^3 * (sf * 2.0 * pi / hf)^2, 1.0))
    e_rec = opt_scale * u_amp * sqrt(3.0 * alpha_eq * ac * _useries_ad_alias_coeff(Pi) * (alpha_eq * hf / (2.0 * pi))^(2 * Pi - 2))
    return (direct=e_dir, reciprocal=e_rec, total=hypot(e_dir, e_rec), Mb=Mb, alpha_eq=alpha_eq)
end

"""
    useries_for_tolerance(rc, tol; continuity=:c1, base=nothing, a_chg=0.35*rc) -> USeriesSplit

Select a `USeriesSplit` whose analytical splitting force error satisfies `<= tol`,
avoiding suboptimal non-monotonic `C¹` segments of Fig. 4 (Predescu et al. 2020).
"""
function useries_for_tolerance(rc::Real, tol::Real; continuity::Symbol=:c1,
                               base::Union{Nothing,Real}=nothing, a_chg::Real=0.35 * Float64(rc))
    rcf = Float64(rc); tolf = Float64(tol)
    (isfinite(tolf) && 0.0 < tolf < 1.0) || throw(ArgumentError("tol must lie in (0, 1); got $(tol)."))
    base !== nothing && return USeriesSplit(rcf; base=Float64(base), continuity=continuity)
    cont_fac = continuity === :c0 ? 1.25 : (continuity === :c2 ? 0.90 : 1.0)
    dir_err(b) = 0.75 * cont_fac * sqrt(Float64(a_chg) / rcf) * hypot(1.0, 2.0 * pi / log(b)) * useries_bsa_bound(b; alpha=1)
    lo = 1.15; hi = 2.20
    b_sel = dir_err(hi) <= tolf ? hi : (dir_err(lo) >= tolf ? lo : begin
        for _ in 1:64; m = 0.5 * (lo + hi); dir_err(m) <= tolf ? (lo = m) : (hi = m); end
        lo
    end)
    if continuity === :c1
        r0_cur = useries_solve_params(b_sel; continuity=:c1, alpha=1).r0
        while b_sel > 1.16
            b_try = max(1.15, b_sel - 0.008)
            r0_try = useries_solve_params(b_try; continuity=:c1, alpha=1).r0
            r0_try < r0_cur - 1e-4 ? (b_sel = b_try; r0_cur = r0_try) : break
        end
    end
    return USeriesSplit(rcf; base=b_sel, continuity=continuity)
end

# ------------------------------------------------------------------------------
# Dispersion (1/r⁶, α = 6) u-Series Split: `USeriesDispersionSplit`
# ------------------------------------------------------------------------------

"""
    USeriesDispersionSplit(rc; base=1.35, continuity=:c1) <: AbstractDispersionSplit

Exact `1/r⁶` u-series dispersion split (Appendices A–B Eq. A1–A2, `φ̃(6) = 8/√(2π)`):
`Φ₆(r) = (ln(b)/(8 σ⁶)) [w₀ exp(-r²/(2(σ s₀)²)) + Σ_{j≥1} b^{-6j} exp(-r²/(2(b^j σ)²))]`.
"""
struct USeriesDispersionSplit <: AbstractDispersionSplit
    cutoff::Float64; b::Float64; sigma::Float64; r0::Float64; w0::Float64; s0::Float64
    continuity::Symbol; Mb::Float64; phi0::Float64; phi6_hat0::Float64
end

function USeriesDispersionSplit(rc::Real; base::Real=1.35, continuity::Symbol=:c1)
    rcf = Float64(rc)
    (isfinite(rcf) && rcf > 0.0) || throw(ArgumentError("USeriesDispersionSplit cutoff rc must be positive; got $(rc)."))
    p = useries_solve_params(Float64(base); continuity=continuity, alpha=6)
    sigma = rcf / p.r0
    phi0 = (log(p.b) / (8.0 * sigma^6)) * (p.w0 + 1.0 / (p.b^6 - 1.0))
    phi6_hat0 = ((2.0 * pi)^1.5 * log(p.b) / (8.0 * sigma^3)) * (p.w0 * p.s0^3 + 1.0 / (p.b^3 - 1.0))
    return USeriesDispersionSplit(rcf, p.b, sigma, p.r0, p.w0, p.s0, p.continuity, p.Mb, phi0, phi6_hat0)
end
USeriesDispersionSplit(rc::Real, b::Real; continuity::Symbol=:c1) = USeriesDispersionSplit(rc; base=b, continuity=continuity)

"""
    useries_dispersion_for_tolerance(rc, tol; continuity=:c1, base=nothing) -> USeriesDispersionSplit

Select a `USeriesDispersionSplit` targeting relative splitting tolerance `tol`.
"""
function useries_dispersion_for_tolerance(rc::Real, tol::Real; continuity::Symbol=:c1, base::Union{Nothing,Real}=nothing)
    rcf = Float64(rc); tolf = Float64(tol)
    (isfinite(tolf) && 0.0 < tolf < 1.0) || throw(ArgumentError("tol must lie in (0, 1); got $(tol)."))
    base !== nothing && return USeriesDispersionSplit(rcf; base=Float64(base), continuity=continuity)
    target = clamp(20.0 * tolf, 1e-12, 0.25); lo = 1.12; hi = 1.75
    b_sel = useries_bsa_bound(hi; alpha=6) <= target ? hi : (useries_bsa_bound(lo; alpha=6) >= target ? lo : begin
        for _ in 1:64; m = 0.5 * (lo + hi); useries_bsa_bound(m; alpha=6) <= target ? (lo = m) : (hi = m); end
        lo
    end)
    return USeriesDispersionSplit(rcf; base=b_sel, continuity=continuity)
end

dispersion_self_coefficient(sp::USeriesDispersionSplit) = sp.phi0
dispersion_zero_mode_coefficient(sp::USeriesDispersionSplit) = 0.5 * sp.phi6_hat0
dispersion_cutoff_energy(sp::USeriesDispersionSplit, rc::Real) =
    abs(Float64(rc) - sp.cutoff) <= 1e-12 * sp.cutoff ? 0.0 : split_short_potential(sp, Float64(rc))
dispersion_long_range_correction(sp::USeriesDispersionSplit, s::Float64) =
    _useries_far_and_force(max(s, 0.0), sp.sigma, sp.b, sp.w0, sp.s0, 6)

function split_short_potential(sp::USeriesDispersionSplit, r::Real)
    rf = Float64(r); rf >= sp.cutoff && return 0.0
    rf > 0.0 || throw(DomainError(r, "r must be positive."))
    r2 = rf * rf; return 1.0 / (r2 * r2 * r2) - _useries_far_and_force(r2, sp.sigma, sp.b, sp.w0, sp.s0, 6)[1]
end
function split_short_force(sp::USeriesDispersionSplit, r::Real)
    rf = Float64(r); rf >= sp.cutoff && return 0.0
    rf > 0.0 || throw(DomainError(r, "r must be positive."))
    r2 = rf * rf; return 6.0 / (r2 * r2 * r2 * r2) - _useries_far_and_force(r2, sp.sigma, sp.b, sp.w0, sp.s0, 6)[2]
end
split_fourier(sp::USeriesDispersionSplit, k::Real) = spectral_g_only(useries_dispersion_spectral(sp, Float64), Float64(k))
split_fourier_derivative(sp::USeriesDispersionSplit, k::Real) = (kf = Float64(k); spectral_g(useries_dispersion_spectral(sp, Float64), kf)[2] * kf)
split_self_energy(sp::USeriesDispersionSplit) = sp.phi0
split_cutoff(sp::USeriesDispersionSplit) = sp.cutoff

"""
    USeriesDispersionSpectral{T}

Zero-LUT GPU-callable spectral evaluator for `USeriesDispersionSplit` (`Float64` or `Float32`).
"""
struct USeriesDispersionSpectral{T<:AbstractFloat}
    b2::T; inv_b3::T; sigma2::T; w0s03::T; a02::T; pref::T; max_terms::Int32
end

"""
    useries_dispersion_spectral(sp::USeriesDispersionSplit, ::Type{T}=Float64; max_terms=256)

Build the GPU-callable spectral kernel `USeriesDispersionSpectral{T}`.
"""
function useries_dispersion_spectral(sp::USeriesDispersionSplit, ::Type{T}=Float64; max_terms::Integer=256) where {T<:AbstractFloat}
    pref = (2.0 * pi)^1.5 * log(sp.b) / (8.0 * sp.sigma^3)
    return USeriesDispersionSpectral{T}(T(sp.b * sp.b), T(1.0 / (sp.b^3)), T(sp.sigma * sp.sigma),
                                        T(sp.w0 * sp.s0^3), T((sp.sigma * sp.s0)^2), T(pref), Int32(max_terms))
end

@inline function spectral_g_only(s::USeriesDispersionSpectral{T}, k::T) where {T<:AbstractFloat}
    k2 = k * k; g = s.w0s03 * exp(-T(0.5) * s.a02 * k2); b3j = one(T); aj2 = s.sigma2
    arg_cap = T === Float32 ? T(88.0) : T(709.0); tol = T === Float32 ? T(1e-8) : T(1e-17)
    for _ in Int32(1):s.max_terms
        b3j *= s.inv_b3; aj2 *= s.b2; arg = T(0.5) * aj2 * k2
        arg > arg_cap && break
        ej = b3j * exp(-arg); g += ej
        ej <= tol * g && break
    end
    return s.pref * g
end

@inline function spectral_g(s::USeriesDispersionSpectral{T}, k::T) where {T<:AbstractFloat}
    k2 = k * k; e0 = s.w0s03 * exp(-T(0.5) * s.a02 * k2); g = e0; gpk = -s.a02 * e0; b3j = one(T); aj2 = s.sigma2
    arg_cap = T === Float32 ? T(88.0) : T(709.0); tol = T === Float32 ? T(1e-8) : T(1e-17)
    for _ in Int32(1):s.max_terms
        b3j *= s.inv_b3; aj2 *= s.b2; arg = T(0.5) * aj2 * k2
        arg > arg_cap && break
        ej = b3j * exp(-arg); g += ej; gpk = muladd(-aj2, ej, gpk)
        (ej <= tol * g) & (aj2 * ej <= tol * abs(gpk)) && break
    end
    return s.pref * g, s.pref * gpk
end
@inline spectral_g(s::USeriesDispersionSpectral{Float64}, k::Float32) = map(Float32, spectral_g(s, Float64(k)))
@inline spectral_g_only(s::USeriesDispersionSpectral{Float64}, k::Float32) = Float32(spectral_g_only(s, Float64(k)))

const _AnyUSeriesSpectral32 = Union{USeriesSpectral{Float32},USeriesDispersionSpectral{Float32}}
@inline spectral_ad_none(s::_AnyUSeriesSpectral32, q2::Float32) = spectral_g_only(s, sqrt(q2)) * q2
@inline spectral_ad_trace(s::_AnyUSeriesSpectral32, q2::Float32) = ((g, gpk) = spectral_g(s, sqrt(q2)); (g * q2, (gpk * q2) * q2))
@inline spectral_ad_full(s::_AnyUSeriesSpectral32, q2::Float32) = ((g, gpk) = spectral_g(s, sqrt(q2)); (g * q2, muladd(gpk, q2, 2.0f0 * g)))
