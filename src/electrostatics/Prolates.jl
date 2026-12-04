# =========================
#   Prolate spheroidal wave function of order zero, ψ₀ᶜ on [-1, 1]
# =========================
# ψ₀ᶜ is the eigenfunction with the smallest eigenvalue of the prolate operator
#   L ψ = -((1 - x²) ψ')' + c² x² ψ,
# which commutes with the finite Fourier transform on [-1, 1]. In the
# normalised Legendre basis P̄_n = √(n + ½) P_n the operator is symmetric
# tridiagonal and couples only n, n ± 2, so ψ₀ᶜ (even) is a combination of
# even-degree Legendre polynomials (Bouwkamp's method). Everything here is
# host-side Float64 setup code.

"""
    ProlateFunction(c)

Order-zero prolate spheroidal wave function `ψ₀ᶜ` with bandlimit `c`,
normalised so that `ψ(0) = 1`. Stored as coefficients of the even Legendre
polynomials `P_0, P_2, P_4, …`.
"""
struct ProlateFunction
    c::Float64
    coeffs::Vector{Float64}     # coeffs[k] multiplies P_{2(k-1)}(x)
end

function ProlateFunction(c::Real; nterms::Integer=ceil(Int, c) + 48)
    c > 0 || throw(ArgumentError("Prolate bandlimit c must be positive."))
    cc = Float64(c)^2
    diag = Vector{Float64}(undef, nterms)
    off = Vector{Float64}(undef, nterms - 1)
    for k in 1:nterms
        n = 2 * (k - 1)
        diag[k] = n * (n + 1) + cc * (2.0 * n * (n + 1) - 1.0) / ((2n + 3) * (2n - 1))
        if k < nterms
            off[k] = cc * (n + 2) * (n + 1) / ((2n + 3) * sqrt((2.0 * n + 1) * (2.0 * n + 5)))
        end
    end
    F = eigen(SymTridiagonal(diag, off), 1:1)
    v = F.vectors[:, 1]
    beta = [v[k] * sqrt(2 * (k - 1) + 0.5) for k in 1:nterms]
    # P_{2m}(0) = (-1)^m (2m-1)!! / (2m)!!
    p0 = 1.0
    psi0 = beta[1]
    for k in 2:nterms
        m = k - 1
        p0 *= -(2m - 1) / (2m)
        psi0 += beta[k] * p0
    end
    return ProlateFunction(Float64(c), beta ./ psi0)
end

function _prolate_legendre(pf::ProlateFunction, x::Float64)
    nmax = 2 * length(pf.coeffs) - 1
    return _legendre_all(x, nmax), nmax
end

"""
    (pf::ProlateFunction)(x) -> ψ(x)
"""
function (pf::ProlateFunction)(x::Real)
    P, _ = _prolate_legendre(pf, Float64(x))
    acc = 0.0
    for k in eachindex(pf.coeffs)
        acc += pf.coeffs[k] * P[2 * (k - 1) + 1]
    end
    return acc
end

"""
    prolate_derivative(pf, x) -> ψ'(x)
"""
function prolate_derivative(pf::ProlateFunction, x::Real)
    P, nmax = _prolate_legendre(pf, Float64(x))
    dP = _legendre_derivs(P, nmax)
    acc = 0.0
    for k in eachindex(pf.coeffs)
        acc += pf.coeffs[k] * dP[2 * (k - 1) + 1]
    end
    return acc
end

"""
    prolate_integral(pf, x) -> ∫₀ˣ ψ(t) dt
"""
function prolate_integral(pf::ProlateFunction, x::Real)
    xf = Float64(x)
    P, _ = _prolate_legendre(pf, xf)
    acc = pf.coeffs[1] * xf
    for k in 2:length(pf.coeffs)
        n = 2 * (k - 1)
        # ∫₀ˣ P_n = (P_{n+1}(x) - P_{n-1}(x)) / (2n+1); the odd values vanish at 0.
        acc += pf.coeffs[k] * (P[n + 2] - P[n]) / (2n + 1)
    end
    return acc
end

"""
    prolate_l2_norm(pf) -> ‖ψ‖ on [-1, 1]
"""
function prolate_l2_norm(pf::ProlateFunction)
    # ∫ P_m P_n = 2/(2n+1) δ_mn
    acc = 0.0
    for k in eachindex(pf.coeffs)
        n = 2 * (k - 1)
        acc += pf.coeffs[k]^2 * 2.0 / (2n + 1)
    end
    return sqrt(acc)
end

"""
    prolate_shape_for_tolerance(ε) -> c

Bandlimit `c` with `ψ₀ᶜ(1) = ε` for the L²-normalised (`‖ψ₀ᶜ‖ = 1` on
`[-1, 1]`) prolate function: the selection rule of Liang et al. (2026),
eq. (15), used for both the splitting kernel and the assignment window. It
reproduces the `c` values of the paper's Table 2 (e.g. `ε = 1e-4 → c ≈ 12.024`).
"""
function prolate_shape_for_tolerance(eps::Real)
    0 < eps < 1 || throw(ArgumentError("Prolate tolerance must lie in (0, 1)."))
    target = log(Float64(eps))
    f(c) = (pf = ProlateFunction(c); log(abs(pf(1.0)) / prolate_l2_norm(pf)) - target)
    lo, hi = 0.5, 80.0
    f(lo) > 0 || throw(ArgumentError("Tolerance $(eps) is too loose for a prolate split."))
    f(hi) < 0 || throw(ArgumentError("Tolerance $(eps) is too tight for a prolate split."))
    for _ in 1:200
        mid = 0.5 * (lo + hi)
        f(mid) > 0 ? (lo = mid) : (hi = mid)
        hi - lo < 1e-12 * hi && break
    end
    return 0.5 * (lo + hi)
end

# ==============================================================================
#   Generalized (Jacobi-weighted) Slepian Prolate Functions Φ_α^c(x) on [-1, 1]
# ==============================================================================
# Ground-state eigenfunction of Slepian's generalized prolate operator:
#   L_α φ = -(1 - x²)^{-α} d/dx [ (1 - x²)^{α+1} φ' ] + c² x² φ
# represented as Φ_α^c(x) = (1 - x²)^α Σ_{k≥0} β_k P_{2k}^{(α,α)}(x), normalised
# to Φ_α^c(0) = 1. For α = 2, Φ(±1) = Φ'(±1) = 0 (exact C² radial split);
# for α = 3, Φ(±1) = Φ'(±1) = Φ''(±1) = 0 (exact C² grid assignment window).

"""
    GeneralizedProlateFunction(c, alpha)

Jacobi-weighted generalized prolate spheroidal wave function `Φ_α^c(x)` on
`[-1, 1]` with boundary vanishing order `alpha ≥ 0`, normalised so `Φ_α^c(0) = 1`.
"""
struct GeneralizedProlateFunction
    c::Float64
    alpha::Int
    coeffs::Vector{Float64}     # coeffs[k] multiplies P_{2(k-1)}^{(α,α)}(x)
end

# Overflow-free squared norm ∫_{-1}^1 (1-x²)^a [P_n^{(a,a)}(x)]² dx:
#   2^{2a+1} / (2n + 2a + 1) · Π_{j=1}^a (n + j)/(n + a + j).
function _jacobi_sym_norm_sq(n::Int, a::Int)
    ratio = 1.0
    for j in 1:a
        ratio *= (n + j) / (n + a + j)
    end
    return ldexp(ratio, 2 * a + 1) / (2 * n + 2 * a + 1)
end

function GeneralizedProlateFunction(c::Real, alpha::Integer; nterms::Integer=ceil(Int, c) + 48)
    c > 0 || throw(ArgumentError("Generalized prolate parameter c must be positive."))
    alpha >= 0 || throw(ArgumentError("Generalized prolate order alpha must be nonnegative."))
    a = Int(alpha)
    cc = Float64(c)^2
    bn(m::Int) = m >= 0 ? sqrt((m + 1.0) * (m + 2a + 1.0) / ((2m + 2a + 1.0) * (2m + 2a + 3.0))) : 0.0
    diag = Vector{Float64}(undef, nterms)
    off = Vector{Float64}(undef, nterms - 1)
    for k in 1:nterms
        n = 2 * (k - 1)
        x2d = bn(n)^2 + (n >= 1 ? bn(n - 1)^2 : 0.0)
        diag[k] = n * (n + 2a + 1.0) + cc * x2d
        if k < nterms
            off[k] = cc * bn(n) * bn(n + 1)
        end
    end
    F = eigen(SymTridiagonal(diag, off), 1:1)
    v = F.vectors[:, 1]
    beta = [v[k] / sqrt(_jacobi_sym_norm_sq(2 * (k - 1), a)) for k in 1:nterms]
    P0 = _jacobi_sym_all(0.0, 2 * (nterms - 1), a)
    phi0 = sum(beta[k] * P0[2 * (k - 1) + 1] for k in 1:nterms)
    return GeneralizedProlateFunction(Float64(c), a, beta ./ phi0)
end

function (pf::GeneralizedProlateFunction)(x::Real)
    xf = Float64(x)
    a = pf.alpha
    (a > 0 && abs(xf) >= 1.0) && return 0.0
    nmax = 2 * (length(pf.coeffs) - 1)
    P = _jacobi_sym_all(xf, nmax, a)
    poly = 0.0
    @inbounds for k in eachindex(pf.coeffs)
        poly += pf.coeffs[k] * P[2 * (k - 1) + 1]
    end
    a == 0 && return poly
    return (1.0 - xf * xf)^a * poly
end

function prolate_derivative(pf::GeneralizedProlateFunction, x::Real)
    xf = Float64(x)
    a = pf.alpha
    (a >= 2 && abs(xf) >= 1.0) && return 0.0
    nmax = 2 * (length(pf.coeffs) - 1)
    P = _jacobi_sym_all(xf, nmax, a)
    dP = _jacobi_sym_derivs(xf, nmax, a)
    poly = 0.0
    dpoly = 0.0
    @inbounds for k in eachindex(pf.coeffs)
        idx = 2 * (k - 1) + 1
        c = pf.coeffs[k]
        poly += c * P[idx]
        dpoly += c * dP[idx]
    end
    a == 0 && return dpoly
    omx2 = max(1.0 - xf * xf, 0.0)
    return omx2^(a - 1) * (-2.0 * a * xf * poly + omx2 * dpoly)
end

function prolate_second_derivative_zero(pf::ProlateFunction)
    # Legendre ODE at x = 0: P_n''(0) = -n(n+1) P_n(0), with P_{2m}(0) = (-1)^m (2m-1)!!/(2m)!!
    p0 = 1.0
    d2 = 0.0
    @inbounds for k in 2:length(pf.coeffs)
        m = k - 1
        n = 2 * m
        p0 *= -(2 * m - 1) / (2 * m)
        d2 -= pf.coeffs[k] * (n * (n + 1)) * p0
    end
    return d2
end

function prolate_second_derivative_zero(pf::GeneralizedProlateFunction)
    a = pf.alpha
    nmax = 2 * (length(pf.coeffs) - 1)
    P0 = _jacobi_sym_all(0.0, nmax, a)
    poly0 = sum(pf.coeffs[k] * P0[2 * (k - 1) + 1] for k in eachindex(pf.coeffs))
    d2poly0 = 0.0
    if nmax >= 2
        P2 = _jacobi_sym_all(0.0, nmax - 2, a + 2)
        for k in 2:length(pf.coeffs)
            n = 2 * (k - 1)
            d2poly0 += pf.coeffs[k] * 0.25 * (n + 2 * a + 1.0) * (n + 2 * a + 2.0) * P2[n - 1]
        end
    end
    return -2.0 * a * poly0 + d2poly0
end

"""
    prolate_integral(pf::GeneralizedProlateFunction, x) -> ∫₀ˣ Φ_α^c(t) dt

Exact closed-form antiderivative via DLMF 18.9.16:
`∫₀ˣ (1 − t²)^α P_{2k}^{(α,α)}(t) dt = −(1/4k)(1 − x²)^{α+1} P_{2k−1}^{(α+1,α+1)}(x)` for `k ≥ 1`.
"""
function prolate_integral(pf::GeneralizedProlateFunction, x::Real)
    xf = clamp(Float64(x), -1.0, 1.0)
    a = pf.alpha
    # k = 0 term: β₀ ∫₀ˣ (1 − t²)^a dt = β₀ Σ_{m=0}^a (-1)^m binomial(a, m) x^{2m+1}/(2m+1)
    k0 = 0.0
    xpow = xf
    x2 = xf * xf
    for m in 0:a
        sgn = isodd(m) ? -1.0 : 1.0
        k0 += sgn * binomial(a, m) * xpow / (2m + 1)
        xpow *= x2
    end
    acc = pf.coeffs[1] * k0
    length(pf.coeffs) == 1 && return acc
    omx2 = max(1.0 - x2, 0.0)
    omx2 == 0.0 && return acc
    nmax = 2 * (length(pf.coeffs) - 1) - 1
    P1 = _jacobi_sym_all(xf, nmax, a + 1)
    w = omx2^(a + 1)
    @inbounds for k in 2:length(pf.coeffs)
        m = k - 1
        acc -= pf.coeffs[k] * w * P1[2m] / (4.0 * m)
    end
    return acc
end

function prolate_l2_norm(pf::GeneralizedProlateFunction; nquad::Integer=192)
    x, w = gauss_legendre(nquad)
    return sqrt(sum(w .* (pf.(x) .^ 2)))
end

"""
    generalized_prolate_sidelobe(pf::GeneralizedProlateFunction) -> (max_sidelobe, bandlimit_u0)

Maximum relative spectral sidelobe `max_{u ≥ u₀} |Φ̂(u)| / Φ̂(0)` beyond the first
zero crossing `u₀` of `Φ̂(u) = ∫_{-1}^1 Φ(x) cos(u x) dx`.
"""
function generalized_prolate_sidelobe(pf::GeneralizedProlateFunction; nquad::Integer=192)
    x, w = gauss_legendre(nquad)
    vals = w .* pf.(x)
    f0 = sum(vals)
    umax = max(50.0, 2.5 * pf.c + 12.0)
    du = 0.04
    nu = ceil(Int, umax / du) + 1
    found_zero = false
    u0 = umax
    sl = 0.0
    for j in 1:nu
        u = (j - 1) * du
        hat = sum(vals[q] * cos(u * x[q]) for q in eachindex(x)) / f0
        if !found_zero && hat <= 0.0
            found_zero = true
            u0 = u
        end
        if found_zero
            sl = max(sl, abs(hat))
        end
    end
    return sl, u0
end

generalized_prolate_bandlimit(pf::GeneralizedProlateFunction) = generalized_prolate_sidelobe(pf)[2]

"""
    generalized_prolate_shape_for_tolerance(ε, alpha) -> c

Shape `c` of `GeneralizedProlateFunction(c, alpha)` whose spectral sidelobe bound
matches the `ESP` calibration (`max_sidelobe = 0.30 ε`, reproducing Table 2 of
Liang et al. 2026 within 0.5% at `alpha = 0` while extending cleanly to `alpha = 2, 3`).
"""
function generalized_prolate_shape_for_tolerance(eps::Real, alpha::Integer)
    0 < eps < 1 || throw(ArgumentError("Prolate tolerance must lie in (0, 1)."))
    target = log(0.30 * Float64(eps))
    f(c) = log(max(generalized_prolate_sidelobe(GeneralizedProlateFunction(c, alpha))[1], 1e-300)) - target
    lo, hi = 1.5, 75.0
    f(lo) > 0 || throw(ArgumentError("Tolerance $(eps) is too loose for a generalized prolate (alpha=$(alpha))."))
    f(hi) < 0 || throw(ArgumentError("Tolerance $(eps) is too tight for a generalized prolate (alpha=$(alpha))."))
    for _ in 1:60
        mid = 0.5 * (lo + hi)
        f(mid) > 0 ? (lo = mid) : (hi = mid)
        hi - lo < 1e-10 * hi && break
    end
    return 0.5 * (lo + hi)
end

# ==============================================================================
#   Fewest-PSWF C² Splitting Profiles (Jiang, Liang & Lu, arXiv:2611.23737 §3.3)
# ==============================================================================
# Constructs exact C² splits of 1/r^ν (ν = 1 Coulomb: 3 even PSWFs via Theorem 3.3;
# ν = 6 dispersion: 4 even PSWFs via R₆(1) = R₆'(1) = R₆''(1) = 0) directly from
# the symmetric tridiagonal Bouwkamp matrix for any continuous bandlimit c > 0.

"""
    prolate_even_basis(c, count; nterms) -> (basis::Matrix{Float64}, gammas::Vector{Float64})

Compute the first `count` even prolate spheroidal wave functions `ψ₀ᶜ, ψ₂ᶜ, …, ψ_{2(count-1)}ᶜ`
on `[-1, 1]` and their eigenvalues `γ₀ < γ₂ < …` of `-((1-x²)ψ')' + c²x²ψ`.
Row `i` of `basis` holds the full Legendre coefficients (zeros at odd indices) of `ψ_{2(i-1)}ᶜ`
with unit L² norm on `[-1, 1]`.
"""
function prolate_even_basis(c::Real, count::Integer;
                            nterms::Integer=max(ceil(Int, Float64(c)) + 48, 2 * Int(count) + 32))
    cf = Float64(c)
    cf > 0 || throw(ArgumentError("Prolate bandlimit c must be positive."))
    m = Int(count)
    1 <= m <= nterms || throw(ArgumentError("count must lie in 1..nterms."))
    cc = cf * cf
    diag = Vector{Float64}(undef, nterms)
    off = Vector{Float64}(undef, nterms - 1)
    @inbounds for k in 1:nterms
        n = 2 * (k - 1)
        diag[k] = n * (n + 1) + cc * (2.0 * n * (n + 1) - 1.0) / ((2 * n + 3) * (2 * n - 1))
        if k < nterms
            off[k] = cc * (n + 2) * (n + 1) / ((2 * n + 3) * sqrt((2.0 * n + 1) * (2.0 * n + 5)))
        end
    end
    F = eigen(SymTridiagonal(diag, off), 1:m)
    gammas = Vector{Float64}(F.values)
    basis = zeros(Float64, m, 2 * nterms - 1)
    @inbounds for i in 1:m
        v = @view F.vectors[:, i]
        for k in 1:nterms
            basis[i, 2 * (k - 1) + 1] = v[k] * sqrt(2.0 * (k - 1) + 0.5)
        end
    end
    return basis, gammas
end

"""
    fewest_pswf_c2_coulomb_profile(c) -> Vector{Float64}

Legendre coefficients of the unique window `w(t)` in `span{ψ₀ᶜ, ψ₂ᶜ, ψ₄ᶜ}` satisfying
`w(0) = 1`, `w(1) = w'(1) = 0` (Theorem 3.3 of Jiang, Liang & Lu, arXiv:2611.23737).
"""
function fewest_pswf_c2_coulomb_profile(c::Real)
    basis, gammas = prolate_even_basis(c, 3)
    end_vals = [_leg_eval(@view(basis[i, :]), 1.0) for i in 1:3]
    a = Vector{Float64}(undef, 3)
    for i in 1:3
        prod_g = 1.0
        for k in 1:3
            k == i && continue
            prod_g *= (gammas[i] - gammas[k])
        end
        a[i] = 1.0 / (end_vals[i] * prod_g)
    end
    w = vec(a' * basis)
    w ./= _leg_eval(w, 0.0)
    return _leg_trim(w; atol=1e-18)
end

# Exact residual R_ν from even profile w: R_2 = w, R_{k+2} = R_k - (t/k) R_k'.
function _fewest_pswf_residual(w::AbstractVector{Float64}, nu::Int)
    R = Vector{Float64}(w)
    k = 2
    while k < nu
        R = _leg_sub(R, _leg_mulx(_leg_der(R)) ./ Float64(k))
        k += 2
    end
    return R
end

"""
    fewest_pswf_c2_dispersion_profile(c) -> (w_leg, R6_leg, s6_leg, ds6_leg)

Legendre coefficients of the 4-PSWF `C²` `1/r⁶` dispersion split of bandlimit `c`:
- `w_leg`: window `w ∈ span{ψ₀ᶜ, ψ₂ᶜ, ψ₄ᶜ, ψ₆ᶜ}` with `w(0) = 1` and `R₆(1) = R₆'(1) = R₆''(1) = 0`,
- `R6_leg`: local fraction `R₆(t)` (`L₆(r) = R₆(r/r_c)/r⁶`),
- `s6_leg`: smooth part `s₆(t) = (1 - R₆(t))/t⁶` (exact, cancellation-free at `t = 0`),
- `ds6_leg`: smooth force factor `-(1/t) ds₆/dt` (even Legendre series, finite at `t = 0`).
"""
function fewest_pswf_c2_dispersion_profile(c::Real)
    basis, _ = prolate_even_basis(c, 4)
    E = Matrix{Float64}(undef, 3, 4)
    for i in 1:4
        R6i = _fewest_pswf_residual(@view(basis[i, :]), 6)
        d1 = _leg_der(R6i)
        d2 = _leg_der(d1)
        E[1, i] = _leg_eval(R6i, 1.0)
        E[2, i] = _leg_eval(d1, 1.0)
        E[3, i] = _leg_eval(d2, 1.0)
    end
    # Row-normalize E before SVD for uniform numerical conditioning across derivatives.
    for r in 1:3
        rn = norm(@view(E[r, :]))
        rn > 0 && (E[r, :] ./= rn)
    end
    a = svd(E; full=true).V[:, 4]
    w = vec(a' * basis)
    w ./= _leg_eval(w, 0.0)
    # Keep high-order terms through Legendre division, then trim.
    R6 = _fewest_pswf_residual(w, 6)
    s2 = _leg_div_x2(_leg_sub([1.0], w))
    s4 = _leg_div_x(_leg_der(s2)) .* (-0.5)
    s6 = _leg_div_x(_leg_der(s4)) .* (-0.25)
    ds6 = _leg_div_x(_leg_der(s6)) .* (-1.0)
    return _leg_trim(w; atol=1e-18), _leg_trim(R6; atol=1e-18),
           _leg_trim(s6; atol=1e-18), _leg_trim(ds6; atol=1e-18)
end

# Relative force truncation error of the 3-PSWF C² Coulomb split outside |ξ| ≤ c (r_c = 1).
function _fewest_c2_coulomb_trunc_err(c::Float64)
    w = fewest_pswf_c2_coulomb_profile(c)
    t, wt = gauss_legendre(max(128, ceil(Int, 4 * c) + 48); a=0.0, b=1.0)
    inv_norm = 0.5 / w[1]
    wchi = wt .* [_leg_eval(w, x) * inv_norm for x in t]
    # 4π ∫_c^∞ |Ŝ(ξ)|² ξ⁴ dξ / total; with Ŝ = 4π χ̂/ξ², numerator integrand is 16π² χ̂(ξ)².
    # Integrate on [c, 16c] over 6 log-spaced panels (|χ̂(ξ)| decays as O(ξ^{-4}) beyond c).
    gq, gw = gauss_legendre(24; a=-1.0, b=1.0)
    edges = exp.(range(log(c), log(16.0 * c); length=7))
    num = 0.0
    for p in 1:6
        a_e, b_e = edges[p], edges[p + 1]
        mid = 0.5 * (a_e + b_e); half = 0.5 * (b_e - a_e)
        for j in eachindex(gq)
            xi = mid + half * gq[j]
            chat = 2.0 * sum(wchi[q] * cos(xi * t[q]) for q in eachindex(t))
            num += (half * gw[j]) * (chat * chat)
        end
    end
    # Total force energy (2π)³ · 4π ∫_0^∞ |ds₁/dr|² r² dr = 64π³ ∫_0^∞ χ̂(ξ)² dξ
    # Using Parseval: ∫_0^∞ χ̂(ξ)² dξ = π ∫_0^1 χ(t)² dt · 2  -> wait: χ̂(ξ)=2∫_0^1 χ cos(ξt)dt,
    # so ∫_0^∞ χ̂(ξ)² dξ = 2π ∫_0^1 χ(t)² dt!
    # Check: num = ∫_c^∞ χ̂(ξ)² dξ; den = ∫_0^∞ χ̂(ξ)² dξ = 2π ∫_0^1 χ(t)² dt!
    # Wait: Ŝ(ξ) = 4π χ̂(ξ)/ξ² -> ξ⁴ Ŝ² = 16π² χ̂², so ratio is IDENTICALLY ∫_c^∞ χ̂² dξ / (2π ∫_0^1 χ² dt)!
    chi2_int = sum(wt[q] * (_leg_eval(w, t[q]) * inv_norm)^2 for q in eachindex(t))
    den = 2.0 * pi * chi2_int
    return sqrt(max(num / den, 0.0))
end

# Relative force truncation error of the 4-PSWF C² dispersion (ν = 6) split outside |ξ| ≤ c (r_c = 1).
function _fewest_c2_dispersion_trunc_err(c::Float64)
    _, _, s6, ds6 = fewest_pswf_c2_dispersion_profile(c)
    nq = max(128, ceil(Int, 4 * c) + 48)
    r, wr = gauss_legendre(nq; a=0.0, b=1.0)
    beta_ref = 7.0
    pref_g = (pi^1.5) * (beta_ref^3) / 3.0
    w_dphi = Vector{Float64}(undef, nq)
    @inbounds for q in 1:nq
        rq = r[q]
        z = (beta_ref * rq)^2
        phi_g = z < 0.5 ? begin
            acc = 0.0; term = 1.0
            for m in 0:24
                acc += term / (m + 3.0)
                term *= -z / (m + 1.0)
            end
            0.5 * (beta_ref^6) * acc
        end : (1.0 - exp(-z) * (1.0 + z + 0.5 * z * z)) / (rq^6)
        dphi = _leg_eval(s6, rq) - phi_g
        w_dphi[q] = 4.0 * pi * wr[q] * (rq * rq) * dphi
    end
    function s6_hat(xi::Float64)
        u = xi / (2.0 * beta_ref)
        u2 = u * u
        g0 = pref_g * ((1.0 - 2.0 * u2) * exp(-u2) + 2.0 * (u2 * u) * sqrt(pi) * _host_erfc(u))
        dg = 0.0
        @inbounds for q in 1:nq
            kr = xi * r[q]
            dg += w_dphi[q] * (kr < 1e-4 ? (1.0 - kr * kr / 6.0) : sin(kr) / kr)
        end
        return g0 + dg
    end
    gq, gw = gauss_legendre(24; a=-1.0, b=1.0)
    edges = exp.(range(log(c), log(12.0 * c); length=7))
    num = 0.0
    for p in 1:6
        a_e, b_e = edges[p], edges[p + 1]
        mid = 0.5 * (a_e + b_e); half = 0.5 * (b_e - a_e)
        for j in eachindex(gq)
            xi = mid + half * gq[j]
            sh = s6_hat(xi)
            num += (half * gw[j]) * (xi^4) * (sh * sh)
        end
    end
    num *= 4.0 * pi
    # Total force energy (2π)³ · 4π (∫_0^1 |s₆'(r)|² r² dr + 36/11), with s₆'(r) = -r · ds6(r).
    inside = sum(wr[q] * (r[q] * _leg_eval(ds6, r[q]))^2 * (r[q]^2) for q in 1:nq)
    total = (2.0 * pi)^3 * 4.0 * pi * (inside + 36.0 / 11.0)
    return sqrt(max(num / total, 0.0))
end

const _FEWEST_C2_COUL_SHAPE_CACHE = Dict{Float64,Float64}()
const _FEWEST_C2_DISP_SHAPE_CACHE = Dict{Float64,Float64}()

"""
    fewest_pswf_c2_coulomb_shape(ε) -> c_s

Bandlimit `c_s` for the 3-PSWF `C²` Coulomb split meeting relative force truncation error `≤ ε`:
matches `c2_bandwidth(ε)` of Jiang, Liang & Lu (arXiv:2611.23737) — `prolate_shape_for_tolerance(ε)`,
raised slightly only where the 3-PSWF truncation error exceeds `ε` (e.g. `1e-3 → 9.50`, `1e-4 → 12.02`,
`1e-5 → 14.52`).
"""
function fewest_pswf_c2_coulomb_shape(eps::Real)
    ef = Float64(eps)
    0 < ef < 1 || throw(ArgumentError("Tolerance must lie in (0, 1); got $(eps)."))
    return get!(_FEWEST_C2_COUL_SHAPE_CACHE, ef) do
        c0 = prolate_shape_for_tolerance(ef)
        _fewest_c2_coulomb_trunc_err(c0) <= ef && return c0
        lo = c0
        hi = c0 + 1.0
        while _fewest_c2_coulomb_trunc_err(hi) > ef && hi < 80.0
            lo = hi
            hi += 1.0
        end
        for _ in 1:28
            mid = 0.5 * (lo + hi)
            _fewest_c2_coulomb_trunc_err(mid) > ef ? (lo = mid) : (hi = mid)
            hi - lo < 1e-6 * hi && break
        end
        return hi
    end
end

"""
    fewest_pswf_c2_dispersion_shape(ε) -> c_s

Bandlimit `c_s` for the 4-PSWF `C²` `1/r⁶` dispersion split calibrated directly to true
`ν = 6` relative force truncation error `≤ ε` (e.g. `1e-4 → ≈ 14.3`, `1e-5 → ≈ 16.8`).
"""
function fewest_pswf_c2_dispersion_shape(eps::Real)
    ef = Float64(eps)
    0 < ef < 1 || throw(ArgumentError("Tolerance must lie in (0, 1); got $(eps)."))
    return get!(_FEWEST_C2_DISP_SHAPE_CACHE, ef) do
        # Initial bracket around the empirical ν=6 scaling (~prolate_shape(eps / 8)).
        c_guess = prolate_shape_for_tolerance(clamp(ef / 8.0, 1e-12, 0.5))
        lo = max(3.0, c_guess - 2.5)
        hi = min(75.0, c_guess + 2.5)
        while _fewest_c2_dispersion_trunc_err(lo) <= ef && lo > 2.0
            hi = lo
            lo = max(2.0, lo - 2.0)
        end
        while _fewest_c2_dispersion_trunc_err(hi) > ef && hi < 75.0
            lo = hi
            hi = min(75.0, hi + 2.0)
        end
        for _ in 1:28
            mid = 0.5 * (lo + hi)
            _fewest_c2_dispersion_trunc_err(mid) > ef ? (lo = mid) : (hi = mid)
            hi - lo < 1e-5 * hi && break
        end
        return hi
    end
end
