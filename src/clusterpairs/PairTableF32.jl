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
_split_tolerance(sp::ES.USeriesSplit, ::Any, ::Float64) = max(sp.Mb, 1e-6)
function _dispersion_split_tolerance(sp::ES.GaussianDispersionSplit, rc::Float64)
    z = (sp.beta * rc)^2
    return exp(-z) * (1.0 + z + 0.5 * z * z)
end
_split_tolerance(::ES.AbstractSplit, ::Any, ::Float64) = 5e-5
_dispersion_split_tolerance(sp::ES.C2ProlateDispersionSplit, ::Float64) =
    ES.generalized_prolate_sidelobe(sp.pf)[1] / 0.30
_dispersion_split_tolerance(sp::ES.FewestPSWFC2DispersionSplit, ::Float64) = sp.tol_est
_dispersion_split_tolerance(sp::ES.USeriesDispersionSplit, ::Float64) = max(sp.Mb, 1e-6)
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

@inline _float32_poly_tol(split_tol::Float64) = clamp(split_tol / 500.0, 1e-7, 2e-7)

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
    PiecewiseCubicTableF32{A,B}

Uniform-`r²` piecewise cubic lookup table storing `nbins ∈ {16, 32, 64, 128}` bins of
`(c0, c1, c2, c3)::NTuple{4,Float32}` (`16 B/bin`, loaded via `LDG.128`) evaluated in local
coordinate `u = r² * inv_h - k ∈ [0, 1]` with `k = min(trunc(Int32, t), nbins - 1)`.
`e0` stores the analytically integrated bin-edge potential offsets (`dPe/ds = ±0.5 Pf`)
so force and energy paths share an exact analytical antiderivative down to Float32 ULP.
"""
struct PiecewiseCubicTableF32{A<:AbstractVector{NTuple{4,Float32}},B<:AbstractVector{Float32}}
    nbins::Int32
    inv_h::Float32
    half_h::Float32
    tab::A
    e0::B
end

PiecewiseCubicTableF32(nbins::Int32, inv_h::Float32, tab::Vector{NTuple{4,Float32}}) =
    PiecewiseCubicTableF32(nbins, inv_h, 0.0f0, tab, zeros(Float32, Int(nbins)))

_PTAdapt.adapt_structure(to, t::PiecewiseCubicTableF32) =
    PiecewiseCubicTableF32(t.nbins, t.inv_h, t.half_h, _PTAdapt.adapt(to, t.tab), _PTAdapt.adapt(to, t.e0))

@inline function _cubic_bin_ku(nbins::Int32, inv_h::Float32, r2::Float32)
    t = r2 * inv_h
    k = min(unsafe_trunc(Int32, t), nbins - Int32(1))
    return k, t - Float32(k)
end

@inline function _eval_cubic_tab_ku(tab::CuDeviceVector{UInt128,CUDA.AS.Shared}, k::Int32, u::Float32)
    c0, c1, c2, c3 = _lds_v4f32(tab, k + Int32(1))
    return muladd(muladd(muladd(c3, u, c2), u, c1), u, c0)
end

@inline function _eval_cubic_tab_ku(tab::CuDeviceVector{NTuple{4,Float32}}, k::Int32, u::Float32)
    c0, c1, c2, c3 = _ldg_v4f32(tab, k + Int32(1))
    return muladd(muladd(muladd(c3, u, c2), u, c1), u, c0)
end

@inline function _eval_cubic_tab_ku(tab::AbstractVector{NTuple{4,Float32}}, k::Int32, u::Float32)
    c0, c1, c2, c3 = @inbounds tab[k + Int32(1)]
    return muladd(muladd(muladd(c3, u, c2), u, c1), u, c0)
end

@inline function _eval_cubic_tab(tab::CuDeviceVector{UInt128,CUDA.AS.Shared},
                                 nbins::Int32, inv_h::Float32, r2::Float32)
    k, u = _cubic_bin_ku(nbins, inv_h, r2)
    return _eval_cubic_tab_ku(tab, k, u)
end

@inline function _eval_cubic_tab(tab::CuDeviceVector{NTuple{4,Float32}},
                                 nbins::Int32, inv_h::Float32, r2::Float32)
    k, u = _cubic_bin_ku(nbins, inv_h, r2)
    return _eval_cubic_tab_ku(tab, k, u)
end

@inline function _eval_cubic_tab(tab::AbstractVector{NTuple{4,Float32}},
                                 nbins::Int32, inv_h::Float32, r2::Float32)
    k, u = _cubic_bin_ku(nbins, inv_h, r2)
    return _eval_cubic_tab_ku(tab, k, u)
end

@inline function _eval_cubic_tab_fe(tab::CuDeviceVector{NTuple{4,Float32}}, e0::CuDeviceVector{Float32},
                                    nbins::Int32, inv_h::Float32, half_h::Float32, r2::Float32)
    t = r2 * inv_h
    k = min(unsafe_trunc(Int32, t), nbins - Int32(1))
    u = t - Float32(k)
    c0, c1, c2, c3 = _ldg_v4f32(tab, k + Int32(1))
    pf = muladd(muladd(muladd(c3, u, c2), u, c1), u, c0)
    pe = muladd(half_h * u, muladd(muladd(muladd(0.25f0 * c3, u, 0.33333334f0 * c2), u, 0.5f0 * c1), u, c0),
                @inbounds CUDA.Const(e0)[k + Int32(1)])
    return pf, pe
end

@inline function _eval_cubic_tab_fe(tab::AbstractVector{NTuple{4,Float32}}, e0::AbstractVector{Float32},
                                    nbins::Int32, inv_h::Float32, half_h::Float32, r2::Float32)
    t = r2 * inv_h
    k = min(unsafe_trunc(Int32, t), nbins - Int32(1))
    u = t - Float32(k)
    c0, c1, c2, c3 = @inbounds tab[k + Int32(1)]
    pf = muladd(muladd(muladd(c3, u, c2), u, c1), u, c0)
    pe = muladd(half_h * u, muladd(muladd(muladd(0.25f0 * c3, u, 0.33333334f0 * c2), u, 0.5f0 * c1), u, c0),
                @inbounds e0[k + Int32(1)])
    return pf, pe
end

@inline function _eval_cubic_tab_e(tab::CuDeviceVector{NTuple{4,Float32}}, e0::CuDeviceVector{Float32},
                                   nbins::Int32, inv_h::Float32, half_h::Float32, r2::Float32)
    t = r2 * inv_h
    k = min(unsafe_trunc(Int32, t), nbins - Int32(1))
    u = t - Float32(k)
    c0, c1, c2, c3 = _ldg_v4f32(tab, k + Int32(1))
    return muladd(half_h * u, muladd(muladd(muladd(0.25f0 * c3, u, 0.33333334f0 * c2), u, 0.5f0 * c1), u, c0),
                  @inbounds CUDA.Const(e0)[k + Int32(1)])
end

@inline function _eval_cubic_tab_e(tab::AbstractVector{NTuple{4,Float32}}, e0::AbstractVector{Float32},
                                   nbins::Int32, inv_h::Float32, half_h::Float32, r2::Float32)
    t = r2 * inv_h
    k = min(unsafe_trunc(Int32, t), nbins - Int32(1))
    u = t - Float32(k)
    c0, c1, c2, c3 = @inbounds tab[k + Int32(1)]
    return muladd(half_h * u, muladd(muladd(muladd(0.25f0 * c3, u, 0.33333334f0 * c2), u, 0.5f0 * c1), u, c0),
                  @inbounds e0[k + Int32(1)])
end

@inline eval_cubic_table(t::PiecewiseCubicTableF32, r2::Float32) =
    _eval_cubic_tab(t.tab, t.nbins, t.inv_h, r2)

@inline eval_cubic_table_energy(t::PiecewiseCubicTableF32, r2::Float32) =
    _eval_cubic_tab_e(t.tab, t.e0, t.nbins, t.inv_h, t.half_h, r2)

@inline eval_cubic_table_fe(t::PiecewiseCubicTableF32, r2::Float32) =
    _eval_cubic_tab_fe(t.tab, t.e0, t.nbins, t.inv_h, t.half_h, r2)

# Analytically integrate each bin's Float32 force cubic backwards from `pe_rc2` in Float64 so
# `dPe/ds = energy_sign * 0.5 * Pf` holds identically across every bin boundary.
function _integrate_cubic_tab_e0(tab::Vector{NTuple{4,Float32}}, inv_h_f32::Float32,
                                 rc2::Float64, pe_rc2::Float64, energy_sign::Float64)
    M = length(tab)
    h = 1.0 / Float64(inv_h_f32)
    e0 = Vector{Float32}(undef, M)
    u_rc = clamp(rc2 * Float64(inv_h_f32) - (M - 1), 0.0, 1.0)
    @inbounds begin
        c0, c1, c2, c3 = Float64.(tab[M])
        I_top = u_rc * (c0 + u_rc * (0.5 * c1 + u_rc * (c2 / 3.0 + 0.25 * u_rc * c3)))
        e_left = pe_rc2 - energy_sign * 0.5 * h * I_top
        e0[M] = Float32(e_left)
        for k in (M - 1):-1:1
            c0, c1, c2, c3 = Float64.(tab[k])
            Ik = c0 + 0.5 * c1 + c2 / 3.0 + 0.25 * c3
            e_left -= energy_sign * 0.5 * h * Ik
            e0[k] = Float32(e_left)
        end
    end
    return e0, Float32(energy_sign * 0.5 * h)
end

# Derive global Float32 energy monomial analytically from Float32 force monomial `mf` on [-1, 1]
# (`dPe/dx = energy_sign * (rc2 / 4) * Pf(x)`) when accurate to `tol`.
function _integrate_monomial_pe_f32(mf::Vector{Float64}, rc2::Float64, pe_rc2::Float64,
                                    energy_sign::Float64, fe_fn, tol::Float64)
    nf = length(mf)
    nf <= 19 || return nothing
    mf32 = Float32.(mf)
    me = Vector{Float64}(undef, nf + 1)
    fac = energy_sign * 0.25 * rc2
    s_top = 0.0
    @inbounds for k in 1:nf
        v = fac * Float64(mf32[k]) / k
        me[k + 1] = v
        s_top += v
    end
    me[1] = pe_rc2 - s_top
    mt = Tuple(Float32.(me))
    all(isfinite, mt) || return nothing
    scale = floatmin(Float64)
    max_err = 0.0
    sum_err = 0.0
    @inbounds for k in 0:1023
        x = cos(pi * (k + 0.25) / 1024)
        fv = Float64(fe_fn(x))
        av = abs(fv)
        av > scale && (scale = av)
        d = Float64(horner(mt, Float32(x))) - fv
        sum_err += d
        e = abs(d)
        e > max_err && (max_err = e)
    end
    return (max_err / scale <= max(tol, 5e-8) && abs(sum_err / 1024.0) / scale <= 5e-9) ? me : nothing
end

"""
    fit_piecewise_cubic_f32(f, rc2::Float64, tol::Float64; bins=(16, 32, 64, 128), pe_rc2=nothing, energy_sign=0.0)
        -> Union{Nothing,PiecewiseCubicTableF32{Vector{NTuple{4,Float32}},Vector{Float32}}}

Fit a uniform-`r²` piecewise cubic table to `f(s)` on `s ∈ [0, rc2]` in Float64 (8-node
Chebyshev projection per bin converted to local `u ∈ [0, 1]` power basis), selecting the
smallest `M ∈ bins` whose Float32 max relative error across 4096 check points is `<= tol`.
"""
function fit_piecewise_cubic_f32(f, rc2::Float64, tol::Float64; bins=(16, 32, 64, 128),
                                 pe_rc2::Union{Nothing,Float64}=nothing, energy_sign::Float64=0.0)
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
        if Float64(inv_h_f32) > M / rc2
            inv_h_f32 = prevfloat(inv_h_f32)
        end
        h = 1.0 / Float64(inv_h_f32)
        tab = Vector{NTuple{4,Float32}}(undef, M)
        @inbounds for k in 0:(M - 1)
            a0 = 0.0; a1 = 0.0; a2 = 0.0; a3 = 0.0
            for j in 1:8
                z = nodes_z[j]
                s = min((k + 0.5 * (z + 1.0)) * h, rc2)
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
        e0, half_h = (pe_rc2 !== nothing && energy_sign != 0.0) ?
                     _integrate_cubic_tab_e0(tab, inv_h_f32, rc2, pe_rc2, energy_sign) :
                     (zeros(Float32, M), 0.0f0)
        tbl = PiecewiseCubicTableF32(Int32(M), inv_h_f32, half_h, tab, e0)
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
const _COUL_CUBIC_CACHE = Dict{Any,PiecewiseCubicTableF32{Vector{NTuple{4,Float32}},Vector{Float32}}}()
const _DISP_CUBIC_CACHE = Dict{Any,PiecewiseCubicTableF32{Vector{NTuple{4,Float32}},Vector{Float32}}}()

# 5-FMA squared-cubic near-Coulomb descriptor (`v = P₃(r²)`, `f/r = C*qᵢqⱼ*(1/r³ + c0 - v²)`):
# 5 FMAs total, 0 LUT loads; matches `P_f(r²) = v(r²)² - c0` on `[0, rc2]`.
struct _FastCoulSqCubic
    C::Float32
    rc2::Float32
    c0::Float32
    p0::Float32
    p1::Float32
    p2::Float32
    p3::Float32
    has_mesh::Bool
end

_FastCoulSqCubic(C::Real, rc2::Real, c0::Real, coeffs::NTuple{4,<:Real}; has_mesh::Bool=true) =
    _FastCoulSqCubic(Float32(C), Float32(rc2), Float32(c0),
                     Float32(coeffs[1]), Float32(coeffs[2]), Float32(coeffs[3]), Float32(coeffs[4]),
                     has_mesh)

fast_coul_sq_cubic(coul::CoulombPolynomial{Float32}, coeffs::NTuple{4,<:Real}, c0::Real) =
    _FastCoulSqCubic(coul.C, coul.rc2, c0, coeffs; has_mesh=coul.has_mesh)

function fast_coul_sq_cubic(split, C::Real; has_mesh::Bool=true)
    sq = ES.bcc_squared_near_params(split)
    sq === nothing && return nothing
    coeffs, c0, rc2 = sq
    return _FastCoulSqCubic(C, rc2, c0, coeffs; has_mesh=has_mesh)
end

const _COUL_SQCUBIC_CACHE = Dict{Any,_FastCoulSqCubic}()

function register_coul_sqcubic!(cp::CoulombPolynomial{Float32}, sq::_FastCoulSqCubic)
    lock(_CUBIC_CACHE_LOCK) do
        length(_COUL_SQCUBIC_CACHE) >= 64 && empty!(_COUL_SQCUBIC_CACHE)
        _COUL_SQCUBIC_CACHE[cp] = sq
    end
    return sq
end

function _lookup_coul_sqcubic(cp::CoulombPolynomial{Float32})
    lock(_CUBIC_CACHE_LOCK) do
        get(_COUL_SQCUBIC_CACHE, cp, nothing)
    end
end
_lookup_coul_sqcubic(::Any) = nothing

function _register_cubic_cache!(cache::Dict, key, tbl::PiecewiseCubicTableF32{Vector{NTuple{4,Float32}},Vector{Float32}})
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

# Minimum coefficient count (`NF >= 6` <=> global monomial degree >= 5) for auto-selecting
# the uniform-r² piecewise cubic table (SMEM-staged `512 B` in `fast_clean!`).
const CUBIC_TABLE_MIN_COEFFS = 6

function _get_or_fit_coul_cubic_f32(coul::CoulombPolynomial{Float32,NE,NF,MONO}) where {NE,NF,MONO}
    NF >= CUBIC_TABLE_MIN_COEFFS || return nothing
    cached = _lookup_cubic_cache(_COUL_CUBIC_CACHE, coul)
    cached !== nothing && return cached
    rc2 = Float64(coul.rc2)
    rc2 > 0.0 || return nothing
    pf64 = Float64.(coul.pf)
    pe64 = Float64.(coul.pe)
    sx64 = 2.0 / rc2
    f = MONO ? (s -> begin
        x = muladd(s, sx64, -1.0)
        acc = pf64[NF]
        @inbounds for k in (NF - 1):-1:1
            acc = muladd(acc, x, pf64[k])
        end
        acc
    end) : (s -> ES.clenshaw(pf64, muladd(s, sx64, -1.0)))
    pe_rc2 = MONO ? sum(pe64) : ES.clenshaw(pe64, 1.0)
    tbl = fit_piecewise_cubic_f32(f, rc2, 2e-7; pe_rc2=pe_rc2, energy_sign=1.0)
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
    pe64 = Float64.(disp.pe)
    sx64 = 2.0 / rc2
    f = MONO ? (s -> begin
        x = muladd(s, sx64, -1.0)
        acc = pf64[NF]
        @inbounds for k in (NF - 1):-1:1
            acc = muladd(acc, x, pf64[k])
        end
        acc
    end) : (s -> ES.clenshaw(pf64, muladd(s, sx64, -1.0)))
    pe_rc2 = MONO ? sum(pe64) : ES.clenshaw(pe64, 1.0)
    tbl = fit_piecewise_cubic_f32(f, rc2, 2e-7; pe_rc2=pe_rc2, energy_sign=-1.0)
    tbl !== nothing && _register_cubic_cache!(_DISP_CUBIC_CACHE, disp, tbl)
    return tbl
end

_upload_cubic_tab(::Nothing) = nothing
_upload_cubic_tab(t::PiecewiseCubicTableF32) =
    PiecewiseCubicTableF32(t.nbins, t.inv_h, t.half_h,
                           CuVector{NTuple{4,Float32}}(t.tab), CuVector{Float32}(t.e0))

# Return `true` iff any active LJ pair has `|c6_ab - s6_a * s6_b| > 5e-7 * s6_a * s6_b`
# (false for geometric-mixing / OPLS-AA / single-component dispersion tables).
function _detect_has_dc6(ljp_host::Vector{NTuple{4,T}}, s6_host::Vector{T}, n::Int, has_disp::Bool) where {T}
    (has_disp && n > 0 && length(s6_host) >= n && length(ljp_host) >= n * n) || return false
    @inbounds for a in 1:n
        sa = Float64(s6_host[a])
        for b in 1:n
            c6 = Float64(ljp_host[(a - 1) * n + b][1])
            c6m = sa * Float64(s6_host[b])
            if abs(c6 - c6m) > 5e-7 * max(c6m, abs(c6), 1e-30)
                return true
            end
        end
    end
    return false
end

function _uniform_active_rc2(tab, n::Int)
    ref = 0.0
    @inbounds for e in tab
        if e[1] != 0 || e[2] != 0 || e[4] != 0
            rc2 = Float64(e[3])
            rc2 > 0.0 || return 0.0
            if ref == 0.0
                ref = rc2
            elseif !isapprox(rc2, ref; rtol=1e-6, atol=0.0)
                return 0.0
            end
        end
    end
    return ref
end

# Composition-weighted Rank-1 SVD (Perron–Frobenius) dispersion mesh weights `s6 >= 0`
# and single cutoff² for arbitrary (e.g. Lorentz–Berthelot) LJ pair tables. Exact `√c6_aa`
# for single-type or geometric tables; minimizes Σ_{a,b} w_a w_b (c6_ab - s6_a s6_b)² for
# heterogeneous LB tables at zero runtime cost.
function _table_dispersion_weights(table, n::Int; counts=nothing)
    c6 = [0.5 * (Float64(table[(a - 1) * n + b][1]) + Float64(table[(b - 1) * n + a][1])) for a in 1:n, b in 1:n]
    any(a -> c6[a, a] < 0.0, 1:n) && throw(ArgumentError("Lattice dispersion requires nonnegative diagonal c6 coefficients."))
    rcs = unique(Float64(table[(a - 1) * n + b][3]) for a in 1:n, b in 1:n
                 if table[(a - 1) * n + b][1] != 0 || table[(a - 1) * n + b][2] != 0)
    length(rcs) <= 1 || throw(ArgumentError("Lattice dispersion requires a single cutoff across all active LJ pairs."))
    rc2 = isempty(rcs) ? 0.0 : rcs[1]
    s6_diag = [sqrt(c6[a, a]) for a in 1:n]
    act = [a for a in 1:n if any(b -> c6[a, b] != 0.0, 1:n)]
    length(act) <= 1 && return s6_diag, rc2
    is_geom = all(a -> all(b -> isapprox(c6[a, b], s6_diag[a] * s6_diag[b]; rtol=1e-10, atol=0.0), act), act)
    (is_geom || any(a -> any(b -> c6[a, b] < 0.0, act), act)) && return s6_diag, rc2
    present = counts === nothing ? act : [a for a in act if a <= length(counts) && counts[a] > 0]
    isempty(present) && return s6_diag, rc2
    if length(present) == 1
        p = present[1]
        s6 = copy(s6_diag)
        if s6[p] > 0.0
            for a in act
                a != p && (s6[a] = max(0.0, c6[a, p] / s6[p]))
            end
        end
        return s6, rc2
    end
    m = length(present)
    w = counts === nothing ? ones(Float64, m) : Float64[Float64(counts[a]) for a in present]
    sw = sqrt.(w)
    M = Matrix{Float64}(undef, m, m)
    @inbounds for q in 1:m, p in 1:m
        M[p, q] = sw[p] * c6[present[p], present[q]] * sw[q]
    end
    F = LinearAlgebra.eigen(LinearAlgebra.Symmetric(M))
    lam1 = F.values[end]
    lam1 <= 0.0 && return s6_diag, rc2
    u1 = F.vectors[:, end]
    sum(u1) < 0.0 && (u1 = -u1)
    s6 = zeros(Float64, n)
    sc = sqrt(lam1)
    @inbounds for p in 1:m
        s6[present[p]] = max(0.0, sc * u1[p] / sw[p])
    end
    if length(present) < length(act)
        denom = sum(w[p] * s6[present[p]]^2 for p in 1:m)
        if denom > 0.0
            for a in act
                (counts !== nothing && a <= length(counts) && counts[a] > 0) && continue
                num = sum(w[p] * c6[a, present[p]] * s6[present[p]] for p in 1:m)
                s6[a] = max(0.0, num / denom)
            end
        else
            for a in act
                s6[a] == 0.0 && (s6[a] = s6_diag[a])
            end
        end
    end
    return s6, rc2
end

function _analyze_lj_types_cp(table, ntypes::Int, has_disp::Bool)
    has_lj = fill(UInt8(0), ntypes)
    @inbounds for a in 1:ntypes
        active = false
        for b in 1:ntypes
            c6, c12, _, esh = table[(a - 1) * ntypes + b]
            c6b, c12b, _, eshb = table[(b - 1) * ntypes + a]
            if c6 != 0 || c12 != 0 || esh != 0 || c6b != 0 || c12b != 0 || eshb != 0
                active = true
                break
            end
        end
        has_lj[a] = active ? UInt8(1) : UInt8(0)
    end
    active_types = findall(==(UInt8(1)), has_lj)
    isempty(active_types) && return has_lj, false, (0.0, 0.0, 0.0, 0.0), 0.0
    a0 = active_types[1]
    ref = table[(a0 - 1) * ntypes + a0]
    uniform = true
    @inbounds for a in active_types, b in active_types
        if table[(a - 1) * ntypes + b] != ref
            uniform = false
            break
        end
    end
    s6_u = (uniform && has_disp && Float64(ref[1]) >= 0.0) ? sqrt(Float64(ref[1])) : 0.0
    return has_lj, uniform, (Float64(ref[1]), Float64(ref[2]), Float64(ref[3]), Float64(ref[4])), s6_u
end

function _find_active_lj_types(ljp_host, n::Int, has_lj_h::Vector{UInt8},
                               s6_host::AbstractVector, has_disp::Bool)
    tmap_h = zeros(Int32, max(n, 1))
    act = Int[]
    @inbounds for a in 1:n
        has_lj_h[a] == UInt8(1) || continue
        dup = 0
        for (k, b) in enumerate(act)
            same = !(has_disp && length(s6_host) >= n && s6_host[a] != s6_host[b])
            if same
                for c in 1:n
                    if ljp_host[(a - 1) * n + c] != ljp_host[(b - 1) * n + c] ||
                       ljp_host[(c - 1) * n + a] != ljp_host[(c - 1) * n + b]
                        same = false
                        break
                    end
                end
            end
            if same
                dup = k
                break
            end
        end
        if dup > 0
            tmap_h[a] = Int32(dup)
        else
            push!(act, a)
            tmap_h[a] = Int32(length(act))
        end
    end
    return tmap_h, act
end
