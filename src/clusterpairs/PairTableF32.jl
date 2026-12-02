# =========================
#   Float32 Polynomial Fitting & Uniform-r² Piecewise Cubic Force Tables (`LDG.128`)
# =========================
# Shared polynomial-tolerance/fitting helpers and `PiecewiseCubicTableF32`, which partitions
# `s = r² ∈ [0, rc²]` into `M ∈ {16, 32, 64}` uniform bins of `(c0, c1, c2, c3)::NTuple{4,Float32}`
# fitted via 8-node Chebyshev projection in Float64 and verified across 4096 points in Float32.
# On GPU force-only paths (`deg > 5`), evaluation takes 3 FMAs + 1 `LDG.128` + 0 extra SFUs.

const _PTAdapt = isdefined(CUDA, :Adapt) ? CUDA.Adapt : CUDA.CUDACore.Adapt

# Chebyshev series in x → monomial coefficients in x.
function _chebyshev_to_monomial(c::AbstractVector{<:Real})
    n = length(c)
    t0 = zeros(n); t0[1] = 1.0
    m = c[1] .* t0
    n == 1 && return m
    t1 = zeros(n); t1[2] = 1.0
    m .+= c[2] .* t1
    for k in 3:n
        t2 = zeros(n)
        t2[2:end] .= 2.0 .* t1[1:(end - 1)]
        t2 .-= t0
        m .+= c[k] .* t2
        t0, t1 = t1, t2
    end
    return m
end

# Infer splitting tolerance from the radial split so Float32 force polynomials
# stay >= 500x finer than the splitting error without unnecessary Horner terms.
_split_tolerance(sp::ES.GaussianSplit, ::Any, rc::Float64) = ES._host_erfc(sp.alpha * rc)
_split_tolerance(::ES.ProlateSplit, src::ES.ProlateCorrection{ES.ProlateFunction}, ::Float64) =
    abs(src.pf(1.0)) / ES.prolate_l2_norm(src.pf)
_split_tolerance(::ES.C2ProlateSplit, src::ES.ProlateCorrection{ES.GeneralizedProlateFunction}, ::Float64) =
    ES.generalized_prolate_sidelobe(src.pf)[1] / 0.30
_split_tolerance(sp::ES.FewestPSWFC2Split, ::Any, ::Float64) = sp.tol_est
function _dispersion_split_tolerance(sp::ES.GaussianDispersionSplit, rc::Float64)
    z = (sp.beta * rc)^2
    return exp(-z) * (1.0 + z + 0.5 * z * z)
end
_split_tolerance(::ES.AbstractSplit, ::Any, ::Float64) = 5e-5
_dispersion_split_tolerance(sp::ES.C2ProlateDispersionSplit, ::Float64) =
    ES.generalized_prolate_sidelobe(sp.pf)[1] / 0.30
_dispersion_split_tolerance(sp::ES.FewestPSWFC2DispersionSplit, ::Float64) = sp.tol_est
_dispersion_split_tolerance(::ES.AbstractDispersionSplit, ::Float64) = 5e-5

# Cancellation-free Float64 force-correction evaluator for host polynomial & cubic-table fitting.
# Uses the exact Taylor series up to `z < 0.05` for `GaussianDispersionSplit` (`< 1e-16` rel error).
function _exact_disp_pf(split::ES.GaussianDispersionSplit, s::Float64)
    b2 = split.beta * split.beta
    z = b2 * s
    if z < 0.05
        acc = 0.0
        term = 1.0
        for n in 0:24
            acc += term / (n + 4.0)
            term *= -z / (n + 1.0)
        end
        return (b2^4) * acc
    end
    ez = exp(-z)
    g = ez * (1.0 + z + 0.5 * z * z)
    return (6.0 * (1.0 - g) - (z^3) * ez) / (s^4)
end
_exact_disp_pf(split::ES.AbstractDispersionSplit, s::Float64) =
    ES.dispersion_long_range_correction(split, s)[2]

@inline _float32_poly_tol(split_tol::Float64) = clamp(split_tol / 500.0, 1e-7, 1e-6)

# Minimum-degree monomial fit on [-1, 1] achieving relative error <= tol in both
# Float64 Chebyshev evaluation and Float32 Horner evaluation (falls back to
# `nothing` when degree > max_degree).
function _fit_float32_monomial(f, tol::Float64; max_degree::Int=19)
    check = [cos(pi * (k + 0.25) / 1024) for k in 0:1023]
    fcheck = f.(check)
    scale = max(maximum(abs, fcheck), floatmin(Float64))
    thresh64 = tol * scale
    thresh32 = max(tol, 3e-7) * scale
    for deg in 2:max_degree
        c = ES.chebyshev_fit(f, deg)
        err64 = 0.0
        @inbounds for i in eachindex(check)
            e = abs(ES.chebyshev_eval(c, check[i]) - fcheck[i])
            e > err64 && (err64 = e)
        end
        err64 <= thresh64 || continue
        m = _chebyshev_to_monomial(c)
        mt = Tuple(Float32.(m))
        err32 = 0.0
        @inbounds for i in eachindex(check)
            e = abs(Float64(horner(mt, Float32(check[i]))) - fcheck[i])
            e > err32 && (err32 = e)
        end
        err32 <= thresh32 && return m
    end
    return nothing
end

# Direct-`r²` monomial fit on `[0, rc2]` (eliminating per-pair `x = muladd(r2, sx, -1.0f0)`
# when well-conditioned in Float32): fits Chebyshev series of degree `deg` on `[-1, 1]`,
# transforms to powers of `s = r²` in Float64, and accepts only if Float32 Horner relative
# error across 1024 Chebyshev nodes is `<= tol`.
function _fit_r2_monomial_f32(f, rc2::Float64, deg::Int, tol::Float64)
    (rc2 > 0.0 && 1 <= deg <= 9) || return nothing
    c = ES.chebyshev_fit(x -> f((x + 1.0) * (0.5 * rc2)), deg)
    mx = _chebyshev_to_monomial(c)
    a = 2.0 / rc2
    ms = zeros(Float64, deg + 1)
    pk = zeros(Float64, deg + 1)
    pk[1] = 1.0
    @inbounds for k in 0:deg
        ck = mx[k + 1]
        for j in 1:(k + 1)
            ms[j] += ck * pk[j]
        end
        if k < deg
            pk_next = zeros(Float64, deg + 1)
            for j in 1:(k + 1)
                pk_next[j] -= pk[j]
                pk_next[j + 1] += a * pk[j]
            end
            pk = pk_next
        end
    end
    mt = Tuple(Float32.(ms))
    all(isfinite, mt) || return nothing
    max_err = 0.0
    scale = floatmin(Float64)
    @inbounds for k in 0:1023
        x = cos(pi * (k + 0.25) / 1024)
        s = (x + 1.0) * (0.5 * rc2)
        fv = Float64(f(s))
        av = abs(fv)
        av > scale && (scale = av)
        e = abs(Float64(horner(mt, Float32(s))) - fv)
        e > max_err && (max_err = e)
    end
    return (max_err / scale <= tol) ? mt : nothing
end

# ---------- Uniform-r² Piecewise Cubic Force Table (`LDG.128`) ----------

"""
    PiecewiseCubicTableF32{A}

Uniform-`r²` piecewise cubic lookup table storing `nbins ∈ {16, 32, 64}` bins of
`(c0, c1, c2, c3)::NTuple{4,Float32}` (`16 B/bin`, loaded via `LDG.128`) evaluated in local
coordinate `u = r² * inv_h - k ∈ [0, 1]` with `k = min(max(trunc(Int32, t), 0), nbins - 1)`.
"""
struct PiecewiseCubicTableF32{A<:AbstractVector{NTuple{4,Float32}}}
    nbins::Int32
    inv_h::Float32
    tab::A
end

_PTAdapt.adapt_structure(to, t::PiecewiseCubicTableF32) =
    PiecewiseCubicTableF32(t.nbins, t.inv_h, _PTAdapt.adapt(to, t.tab))

@inline function _eval_cubic_tab(tab::CuDeviceVector{NTuple{4,Float32}},
                                 nbins::Int32, inv_h::Float32, r2::Float32)
    t = r2 * inv_h
    k = min(max(unsafe_trunc(Int32, t), Int32(0)), nbins - Int32(1))
    u = t - Float32(k)
    c0, c1, c2, c3 = _ldg_v4f32(tab, k + Int32(1))
    return muladd(muladd(muladd(c3, u, c2), u, c1), u, c0)
end

@inline function _eval_cubic_tab(tab::AbstractVector{NTuple{4,Float32}},
                                 nbins::Int32, inv_h::Float32, r2::Float32)
    t = r2 * inv_h
    k = min(max(unsafe_trunc(Int32, t), Int32(0)), nbins - Int32(1))
    u = t - Float32(k)
    c0, c1, c2, c3 = @inbounds tab[k + Int32(1)]
    return muladd(muladd(muladd(c3, u, c2), u, c1), u, c0)
end

@inline eval_cubic_table(t::PiecewiseCubicTableF32, r2::Float32) =
    _eval_cubic_tab(t.tab, t.nbins, t.inv_h, r2)

"""
    fit_piecewise_cubic_f32(f, rc2::Float64, tol::Float64; bins=(16, 32, 64))
        -> Union{Nothing,PiecewiseCubicTableF32{Vector{NTuple{4,Float32}}}}

Fit a uniform-`r²` piecewise cubic table to `f(s)` on `s ∈ [0, rc2]` in Float64 (8-node
Chebyshev projection per bin converted to local `u ∈ [0, 1]` power basis), selecting the
smallest `M ∈ bins` whose Float32 max relative error across 4096 check points is `<= tol`.
"""
function fit_piecewise_cubic_f32(f, rc2::Float64, tol::Float64; bins=(16, 32, 64))
    rc2 > 0.0 || return nothing
    nchk = 4096
    r2_chk = Vector{Float32}(undef, nchk)
    f_chk = Vector{Float64}(undef, nchk)
    rc2_f32 = Float32(rc2)
    s_min = 1e-6 * rc2
    r2_chk[1] = Float32(s_min)
    r2_chk[nchk] = prevfloat(rc2_f32)
    @inbounds for i in 2:(nchk - 1)
        r2_chk[i] = Float32(s_min + (rc2 - s_min) * (i - 1.5) / (nchk - 2))
    end
    scale = floatmin(Float64)
    @inbounds for i in 1:nchk
        v = Float64(f(Float64(r2_chk[i])))
        f_chk[i] = v
        av = abs(v)
        av > scale && (scale = av)
    end
    nodes_z = ntuple(j -> cos(pi * (2 * (j - 1) + 1) / 16.0), 8)
    nodes_t2 = ntuple(j -> cos(2.0 * pi * (2 * (j - 1) + 1) / 16.0), 8)
    nodes_t3 = ntuple(j -> cos(3.0 * pi * (2 * (j - 1) + 1) / 16.0), 8)

    last_M = last(bins)
    for M in bins
        inv_h_f32 = Float32(M / rc2)
        # Ensure `h = 1 / Float64(inv_h_f32) <= rc2 / M` so every bin node stays strictly in `[0, rc2]`
        # and the Float32 GPU `t = r2 * inv_h_f32` matches the fitted bin grid with zero ULP drift.
        if Float64(inv_h_f32) < M / rc2
            inv_h_f32 = nextfloat(inv_h_f32)
        end
        h = 1.0 / Float64(inv_h_f32)
        tab = Vector{NTuple{4,Float32}}(undef, M)
        @inbounds for k in 0:(M - 1)
            a0 = 0.0; a1 = 0.0; a2 = 0.0; a3 = 0.0
            for j in 1:8
                z = nodes_z[j]
                s = (k + 0.5 * (z + 1.0)) * h
                fv = Float64(f(s))
                a0 += fv
                a1 += fv * z
                a2 += fv * nodes_t2[j]
                a3 += fv * nodes_t3[j]
            end
            a0 *= 0.125; a1 *= 0.25; a2 *= 0.25; a3 *= 0.25
            d0 = a0 - a2
            d1 = a1 - 3.0 * a3
            d2 = 2.0 * a2
            d3 = 4.0 * a3
            c0 = d0 - d1 + d2 - d3
            c1 = 2.0 * d1 - 4.0 * d2 + 6.0 * d3
            c2 = 4.0 * d2 - 12.0 * d3
            c3 = 8.0 * d3
            tab[k + 1] = (Float32(c0), Float32(c1), Float32(c2), Float32(c3))
        end
        tbl = PiecewiseCubicTableF32(Int32(M), inv_h_f32, tab)
        max_err = 0.0
        @inbounds for i in 1:nchk
            e = abs(Float64(eval_cubic_table(tbl, r2_chk[i])) - f_chk[i])
            e > max_err && (max_err = e)
        end
        rel_err = max_err / scale
        thresh = (M == last_M) ? max(tol, 3e-7) : tol
        rel_err <= thresh && return tbl
    end
    return nothing
end

# Bounded thread-safe host cache associating exact Float64-fitted `PiecewiseCubicTableF32`
# tables with immutable isbits `CoulombPolynomial{Float32}` / `DispersionPolynomial{Float32}`
# instances (preserving struct isbits layout and `_fast_coul_arg(cp32)` backward compatibility).
const _CUBIC_CACHE_LOCK = ReentrantLock()
const _COUL_CUBIC_CACHE = Dict{Any,PiecewiseCubicTableF32{Vector{NTuple{4,Float32}}}}()
const _DISP_CUBIC_CACHE = Dict{Any,PiecewiseCubicTableF32{Vector{NTuple{4,Float32}}}}()

function _register_cubic_cache!(cache::Dict, key, tbl::PiecewiseCubicTableF32{Vector{NTuple{4,Float32}}})
    lock(_CUBIC_CACHE_LOCK) do
        length(cache) >= 64 && empty!(cache)
        cache[key] = tbl
    end
    return nothing
end

function _lookup_cubic_cache(cache::Dict, key)
    lock(_CUBIC_CACHE_LOCK) do
        get(cache, key, nothing)
    end
end

# Minimum coefficient count (`NF > 6` <=> global monomial degree > 5) for auto-selecting
# the uniform-r² piecewise cubic table on Float32 force-only GPU paths.
const CUBIC_TABLE_MIN_COEFFS = 7

function _get_or_fit_coul_cubic_f32(coul::CoulombPolynomial{Float32,NE,NF,MONO}) where {NE,NF,MONO}
    NF >= CUBIC_TABLE_MIN_COEFFS || return nothing
    cached = _lookup_cubic_cache(_COUL_CUBIC_CACHE, coul)
    cached !== nothing && return cached
    rc2 = Float64(coul.rc2)
    rc2 > 0.0 || return nothing
    pf64 = Float64.(coul.pf)
    sx64 = 2.0 / rc2
    f = MONO ? (s -> begin
        x = muladd(s, sx64, -1.0)
        acc = pf64[NF]
        @inbounds for k in (NF - 1):-1:1
            acc = muladd(acc, x, pf64[k])
        end
        acc
    end) : (s -> ES.clenshaw(pf64, muladd(s, sx64, -1.0)))
    tbl = fit_piecewise_cubic_f32(f, rc2, 2e-7)
    tbl !== nothing && _register_cubic_cache!(_COUL_CUBIC_CACHE, coul, tbl)
    return tbl
end

function _get_or_fit_disp_cubic_f32(disp::DispersionPolynomial{Float32,NE,NF,MONO}) where {NE,NF,MONO}
    (disp.active && NF >= CUBIC_TABLE_MIN_COEFFS) || return nothing
    cached = _lookup_cubic_cache(_DISP_CUBIC_CACHE, disp)
    cached !== nothing && return cached
    rc2 = Float64(disp.rc2)
    rc2 > 0.0 || return nothing
    pf64 = Float64.(disp.pf)
    sx64 = 2.0 / rc2
    f = MONO ? (s -> begin
        x = muladd(s, sx64, -1.0)
        acc = pf64[NF]
        @inbounds for k in (NF - 1):-1:1
            acc = muladd(acc, x, pf64[k])
        end
        acc
    end) : (s -> ES.clenshaw(pf64, muladd(s, sx64, -1.0)))
    tbl = fit_piecewise_cubic_f32(f, rc2, 2e-7)
    tbl !== nothing && _register_cubic_cache!(_DISP_CUBIC_CACHE, disp, tbl)
    return tbl
end
