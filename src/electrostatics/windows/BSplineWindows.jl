# =========================
#   Particle–grid assignment windows: base interface & cardinal B-splines
# =========================
# A window maps a particle at fractional grid coordinate u ∈ [0, K) onto P
# consecutive grid nodes k0, …, k0 + P − 1 (taken modulo K) with weights
# W(u − k) and derivatives dW/du. The same window is used for spreading and
# for interpolation/gathering.

abstract type AbstractWindow end

window_order(w::AbstractWindow) = w.order

@inline _signed_mode(m::Integer, K::Integer) = m <= K ÷ 2 ? m : m - K

"""
    min_nyquist_attenuation(T) -> Float64

Smallest `window_nyquist_attenuation` that a mesh solve in precision `T`
resolves: `0.02 eps(T)^(2/3)` (4.8e-7 in Float32, 7.3e-13 in Float64). For a
smaller attenuation `a` the round-off of the charge mesh and of the assignment
weights, amplified by the deconvolution, enters the forces. Measured in both
precisions, that noise is the split tolerance times a factor that grows as
`eps(T)²/a³`; at the bound the factor is below 0.1.
"""
min_nyquist_attenuation(::Type{T}) where {T<:AbstractFloat} = 0.02 * Float64(eps(T))^(2 / 3)

"""
    window_resolved(window, T) -> Bool
    window_resolved(order, shape, T) -> Bool

Whether a mesh solve in precision `T` resolves the window (always true for
B-splines, whose transform decays only algebraically).
"""
window_resolved(::AbstractWindow, ::Type{T}) where {T<:AbstractFloat} = true

"""
    BSplineWindow(order)

Cardinal B-spline `M_P` (Essmann et al. 1995) of order `P` = stencil width;
order 4 is cubic interpolation. Node `k` receives `M_P(u − k)`, so the support
is `floor(u) − P + 1 … floor(u)`.
"""
struct BSplineWindow <: AbstractWindow
    order::Int
    function BSplineWindow(order::Integer)
        3 <= order <= 12 || throw(ArgumentError("B-spline assignment order must be between 3 and 12; got $(order)."))
        return new(Int(order))
    end
end

# -------------------------
# Device stencil
# -------------------------
struct BSplineStencil{P} end

device_stencil(w::BSplineWindow, ::Type{T}) where {T} = BSplineStencil{w.order}()

# One B-spline order step: from a[j+1] = M_n(t + j), j = 0..n−1, to M_{n+1}.
@inline function _bspline_step(a::NTuple{N,T}, t::T) where {N,T}
    inv = one(T) / T(N)
    return ntuple(Val(N + 1)) do jj
        j = T(jj - 1)
        left = jj <= N ? a[jj] : zero(T)
        right = jj >= 2 ? a[jj - 1] : zero(T)
        ((t + j) * left + (T(N + 1) - t - j) * right) * inv
    end
end

@inline _bspline_upto(a::NTuple{N,T}, t::T, ::Val{N}) where {N,T} = a
@inline _bspline_upto(a::NTuple{N,T}, t::T, v::Val{Q}) where {N,Q,T} =
    _bspline_upto(_bspline_step(a, t), t, v)

@inline _bspline_start(t::T, ::Val{1}) where {T} = (one(T),)
@inline _bspline_start(t::T, ::Val{Q}) where {Q,T} = _bspline_upto((t, one(T) - t), t, Val(Q))

# Backward difference operator `Δa[j+1] = a[j+1] - a[j]` raising length N -> N+1.
@inline function _bspline_diff(a::NTuple{N,T}) where {N,T}
    return ntuple(Val(N + 1)) do jj
        left = jj <= N ? a[jj] : zero(T)
        right = jj >= 2 ? a[jj - 1] : zero(T)
        left - right
    end
end

"""
    window_stencil(stencil, u) -> (k0, w, dw)

First node `k0` (may be negative; callers wrap modulo `K`) and the `P` weights
`w[j] = W(u − (k0 + j − 1))` and derivatives `dw[j] = dW/du` in ascending node
order.
"""
@inline function window_stencil(::BSplineStencil{P}, u::T) where {P,T<:AbstractFloat}
    fl = floor(u)
    t = u - fl
    a = _bspline_upto((t, one(T) - t), t, Val(P - 1))          # M_{P−1}(t + j)
    full = _bspline_step(a, t)                                  # M_P(t + j)
    # node floor(u) − j carries M_P(t + j); reverse into ascending node order
    w = ntuple(i -> full[P + 1 - i], Val(P))
    dw = ntuple(Val(P)) do i
        j = P - i                                               # 0-based j for this node
        left = j + 1 <= P - 1 ? a[j + 1] : zero(T)
        right = j >= 1 ? a[j] : zero(T)
        left - right
    end
    return unsafe_trunc(Int32, fl) - Int32(P - 1), w, dw
end

@inline function window_weights(s::BSplineStencil{P}, u::T) where {P,T<:AbstractFloat}
    k0, w, _ = window_stencil(s, u)
    return k0, w
end

"""
    window_stencil_d2(stencil, u) -> (k0, w, dw, d2w)

Exact analytic weights, first derivatives `dW/du`, and second derivatives
`d²W/du²` for a cardinal B-spline of order `P >= 3` (`C^{P-2}`, continuous
`d2w` for `P >= 4`).
"""
@inline function window_stencil_d2(::BSplineStencil{P}, u::T) where {P,T<:AbstractFloat}
    fl = floor(u)
    t = u - fl
    am2 = _bspline_start(t, Val(P - 2))                         # M_{P−2}(t + j)
    am1 = _bspline_step(am2, t)                                 # M_{P−1}(t + j)
    full = _bspline_step(am1, t)                                # M_P(t + j)
    d1r = _bspline_diff(am1)
    d2r = _bspline_diff(_bspline_diff(am2))
    w = ntuple(i -> full[P + 1 - i], Val(P))
    dw = ntuple(i -> d1r[P + 1 - i], Val(P))
    d2w = ntuple(i -> d2r[P + 1 - i], Val(P))
    return unsafe_trunc(Int32, fl) - Int32(P - 1), w, dw, d2w
end

"""
    window_stencil_d3(stencil, u) -> (k0, w, dw, d2w, d3w)

Exact analytic weights and derivatives up to third order `(w, dw, d2w, d3w)` for
a cardinal B-spline of order `P >= 5` (`C^{P-2} >= C³`, giving continuous third
derivatives required for `L = 2` permanent quadrupole forces).
"""
@inline function window_stencil_d3(::BSplineStencil{P}, u::T) where {P,T<:AbstractFloat}
    fl = floor(u)
    t = u - fl
    am3 = _bspline_start(t, Val(P - 3))                         # M_{P−3}(t + j)
    am2 = _bspline_step(am3, t)                                 # M_{P−2}(t + j)
    am1 = _bspline_step(am2, t)                                 # M_{P−1}(t + j)
    full = _bspline_step(am1, t)                                # M_P(t + j)
    d1r = _bspline_diff(am1)
    d2r = _bspline_diff(_bspline_diff(am2))
    d3r = _bspline_diff(_bspline_diff(_bspline_diff(am3)))
    w = ntuple(i -> full[P + 1 - i], Val(P))
    dw = ntuple(i -> d1r[P + 1 - i], Val(P))
    d2w = ntuple(i -> d2r[P + 1 - i], Val(P))
    d3w = ntuple(i -> d3r[P + 1 - i], Val(P))
    return unsafe_trunc(Int32, fl) - Int32(P - 1), w, dw, d2w, d3w
end

# -------------------------
# Host-side window transforms
# -------------------------

# M_P at the integers 0..P−1 (Float64).
function _bspline_integer_values(P::Int)
    a = (0.0, 1.0)
    while length(a) < P
        a = _bspline_step(a, 0.0)
    end
    return collect(a)
end

"""
    window_deconvolution(window, K) -> Vector{Float64}

Per-dimension correction `D(m)`, `m = 0..K−1`, multiplying the influence
function: SPME's exact discrete B-spline factor `1/|Σ_j M_P(j) e^{2πimj/K}|²`,
or `1/φ̂(2πm/K)²` with the continuum transform of the prolate window in grid
units for ESP.
"""
function window_deconvolution(w::BSplineWindow, K::Integer)
    P = w.order
    P <= K || throw(ArgumentError("Mesh dimension $(K) is smaller than the assignment order $(P)."))
    M = _bspline_integer_values(P)
    D = Vector{Float64}(undef, K)
    for m in 0:(K - 1)
        re = 0.0
        im = 0.0
        for j in 0:(P - 1)
            s, c = sincos(2pi * m * j / K)
            re += M[j + 1] * c
            im += M[j + 1] * s
        end
        den = re^2 + im^2
        D[m + 1] = den > 1e-12 ? 1.0 / den : NaN
    end
    # odd orders vanish at the Nyquist mode: use the neighbour average (Essmann)
    for m in 0:(K - 1)
        if isnan(D[m + 1])
            l = D[mod(m - 1, K) + 1]
            r = D[mod(m + 1, K) + 1]
            D[m + 1] = 0.5 * (l + r)
        end
    end
    return D
end

"""
    window_alias_table(window, K, nmax) -> Matrix{Float64}

Window transform at the alias frequencies used by optimal influence
functions: entry `[n + nmax + 1, m + 1]` is `U(θ_m + 2πn)` with
`θ_m = 2π m′/K` (signed mode `m′`). B-spline: `(sin(θ/2)/(θ/2))^P`
(transform of `M_P` up to a phase). Prolate: the continuum transform
`φ̂(θ)` of the truncated prolate window in grid units.
"""
function window_alias_table(w::BSplineWindow, K::Integer, nmax::Integer)
    U = Matrix{Float64}(undef, 2nmax + 1, K)
    for m in 0:(K - 1), n in -nmax:nmax
        x = pi * (_signed_mode(m, K) + K * n) / K
        s = abs(x) < 1e-12 ? 1.0 : sin(x) / x
        U[n + nmax + 1, m + 1] = s^w.order
    end
    return U
end
