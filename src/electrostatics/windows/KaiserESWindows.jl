# =========================
#   Prolate & C²-Prolate (ESP / C²-ESP) particle–grid assignment windows
# =========================

"""
    ProlateWindow(order, shape)

Prolate assignment window of ESP: `W(x) = ψ₀ᶜ(2x/P) − ψ₀ᶜ(1)` for `|x| ≤ P/2`
grid spacings (`c = shape`), centred on the particle. The constant `edge =
ψ₀ᶜ(1)` makes the weights vanish at the edge of the support, so the mesh
energy is continuous when a particle moves from one cell to the next; the
window transform, the influence function and the deconvolution all use the
same shifted window. Device evaluation uses one polynomial per stencil node
and its exact derivative (`ProlatePolyStencil`); the Chebyshev interpolant of
the shifted `ψ` stored here is the reference evaluation.
"""
struct ProlateWindow <: AbstractWindow
    order::Int
    shape::Float64
    coeffs::Vector{Float64}
    dcoeffs::Vector{Float64}
    pf::ProlateFunction
    edge::Float64
end

function ProlateWindow(order::Integer, shape::Real)
    2 <= order <= 16 || throw(ArgumentError("Prolate window width must be between 2 and 16 grid points; got $(order)."))
    isfinite(shape) && shape > 0 || throw(ArgumentError("Prolate window shape must be finite and positive."))
    pf = ProlateFunction(shape)
    edge = pf(1.0)
    c = chebyshev_fit_adaptive(y -> pf(y) - edge)
    return ProlateWindow(Int(order), Float64(shape), c, chebyshev_derivative(c), pf, edge)
end

"""
    C2ProlateWindow(order, shape)

C²-continuous assignment window of width `order` grid points.

For `order ≠ 4`, built from Slepian's generalized prolate `Φ₃ᶜ(y) = (1 − y²)³ φ(y)`
(`W(x) = Φ₃ᶜ(2x/P)` on `|x| ≤ P/2`). Because `Φ₃ᶜ(±1) = (Φ₃ᶜ)'(±1) = (Φ₃ᶜ)''(±1) = 0`
identically (`edge = 0`), mesh energies, analytic-differentiation mesh forces (`dW/du`),
and force derivatives (`d²W/du²`) are all continuous across every grid plane.

For `order == 4` (`4³ = 64`-point stencil), built as the symmetric degree-7 `C²(ℝ)`
piecewise-polynomial partition-of-unity window (`Σ_k W(x − k) ≡ 1`, vanishing through
the second derivative at `|x| = 2`) that minimizes spectral-weighted analytic-differentiation
aliasing for split bandwidth `shape`. Its exact node monomials are used directly by
`ProlatePolyStencil{4,T,8,2}` in both `Float32` and `Float64`.
"""
struct C2ProlateWindow <: AbstractWindow
    order::Int
    shape::Float64
    coeffs::Vector{Float64}
    dcoeffs::Vector{Float64}
    pf::Union{Nothing,GeneralizedProlateFunction}
    edge::Float64
    node_polys::Union{Nothing,Matrix{Float64}}
end

# Exact degree-7 symmetric C²(ℝ) partition-of-unity spline on [−2, 2] for P = 4:
#   outer piece |x| = 1 + t (t ∈ [0, 1]): W₀(t) = (1 − t)³ Σ_{m=0}^{4} a_m t^m
#   inner piece |x| = t     (t ∈ [0, 1]): W₁(t) = ½(1 − W₀(t) − W₀(1 − t)) + Σ_{j=0}^{3} b_j (t − ½)^(2j+1)
# Partition of unity Σ_k W(x − k) ≡ 1 holds identically (so U(2πn) ≡ 0 for all n ≠ 0),
# four linear constraints enforce C² continuity at x = 0 and x = 1, and the remaining
# degrees of freedom minimize spectral-weighted AD alias error.
function _c2_p4_node_polynomials(shape::Float64)
    d = 7
    na = d - 2
    nb = (d + 1) ÷ 2
    npar = na + nb
    xq, wq = gauss_legendre(96; a=0.0, b=1.0)
    pf2 = GeneralizedProlateFunction(clamp(shape, 4.0, 25.0), 2)
    norm2 = prolate_integral(pf2, 1.0)
    wchi = wq .* (pf2.(xq) ./ norm2)
    u0 = generalized_prolate_bandlimit(pf2)
    u_nyq = 1.52 * u0
    c_hat(u) = sum(wchi[q] * cos(u * xq[q]) for q in eachindex(xq))

    function w0_derivs(m::Int, t::Float64)
        u = 1.0 - t
        tm = m == 0 ? 1.0 : t^m
        tm1 = m == 0 ? 0.0 : (m == 1 ? 1.0 : m * t^(m - 1))
        tm2 = m <= 1 ? 0.0 : (m == 2 ? 2.0 : m * (m - 1) * t^(m - 2))
        return u^3 * tm, -3.0 * u^2 * tm + u^3 * tm1, 6.0 * u * tm - 6.0 * u^2 * tm1 + u^3 * tm2
    end
    function odd_derivs(j::Int, t::Float64)
        p = 2j + 1
        s = t - 0.5
        return s^p, p * s^(p - 1), (p == 1 ? 0.0 : p * (p - 1) * s^(p - 2))
    end

    Cmat = zeros(4, npar)
    rhs = zeros(4)
    rhs[2] = -0.5
    for m in 0:(na - 1)
        f0, fp0, fpp0 = w0_derivs(m, 0.0)
        f1, fp1, fpp1 = w0_derivs(m, 1.0)
        Cmat[1, m + 1] = -0.5 * (fp0 - fp1)
        Cmat[2, m + 1] = -0.5 * (f1 + f0) - f0
        Cmat[3, m + 1] = -0.5 * (fp1 - fp0) - fp0
        Cmat[4, m + 1] = -0.5 * (fpp1 + fpp0) - fpp0
    end
    for j in 0:(nb - 1)
        f0, fp0, fpp0 = odd_derivs(j, 0.0)
        f1, fp1, fpp1 = odd_derivs(j, 1.0)
        Cmat[1, na + j + 1] = fp0
        Cmat[2, na + j + 1] = f1
        Cmat[3, na + j + 1] = fp1
        Cmat[4, na + j + 1] = fpp1
    end
    p0 = pinv(Cmat) * rhs
    N = nullspace(Cmat)
    nfree = size(N, 2)

    function eval_pieces(v::AbstractVector{Float64}, t::Float64, const_part::Bool)
        w0 = 0.0; w0m = 0.0
        for m in 0:(na - 1)
            w0 += v[m + 1] * (1.0 - t)^3 * t^m
            w0m += v[m + 1] * t^3 * (1.0 - t)^m
        end
        odd_sum = 0.0
        for j in 0:(nb - 1)
            odd_sum += v[na + j + 1] * (t - 0.5)^(2j + 1)
        end
        return w0, (const_part ? 0.5 : 0.0) - 0.5 * (w0 + w0m) + odd_sum
    end
    function window_ft(v::AbstractVector{Float64}, omega::Float64, const_part::Bool)
        acc = 0.0
        @inbounds for q in eachindex(xq)
            t = xq[q]
            w0, w1 = eval_pieces(v, t, const_part)
            acc += wq[q] * (w1 * cos(omega * t) + w0 * cos(omega * (1.0 + t)))
        end
        return 2.0 * acc
    end

    th_grid = range(0.04, pi; length=80)
    nrows = 4 * length(th_grid)
    M = Matrix{Float64}(undef, nrows, nfree)
    rvec = Vector{Float64}(undef, nrows)
    row = 0
    for th in th_grid
        cval = abs(c_hat(th * u_nyq / pi))
        for om in (2pi - th, 2pi + th, 4pi - th, 4pi + th)
            row += 1
            wt = cval * (om / max(th, 0.25))
            rvec[row] = wt * window_ft(p0, om, true)
            for k in 1:nfree
                M[row, k] = wt * window_ft(@view(N[:, k]), om, false)
            end
        end
    end
    v_opt = p0 - N * (M \ rvec)

    ts = [0.5 * (1.0 + cospi(i / d)) for i in 0:d]
    taus = ts .- 0.5
    V = [taus[i + 1]^k for i in 0:d, k in 0:d]
    c0 = V \ [eval_pieces(v_opt, t, true)[1] for t in ts]
    c1 = V \ [eval_pieces(v_opt, t, true)[2] for t in ts]
    C = Matrix{Float64}(undef, 2, d + 1)
    C[1, :] .= c0
    C[2, :] .= c1
    return C
end

@inline function _eval_node_poly_host(C::Matrix{Float64}, h::Int, tau::Float64)
    D = size(C, 2)
    @inbounds p = C[h, D]
    @inbounds for k in (D - 1):-1:1
        p = muladd(p, tau, C[h, k])
    end
    return p
end

function C2ProlateWindow(order::Integer, shape::Real)
    2 <= order <= 16 || throw(ArgumentError("C2 prolate window width must be between 2 and 16 grid points; got $(order)."))
    isfinite(shape) && shape > 0 || throw(ArgumentError("C2 prolate window shape must be finite and positive."))
    if order == 4
        return C2ProlateWindow(4, Float64(shape), Float64[], Float64[], nothing, 0.0, _c2_p4_node_polynomials(Float64(shape)))
    end
    pf = GeneralizedProlateFunction(shape, 3)
    c = chebyshev_fit_adaptive(y -> pf(y))
    return C2ProlateWindow(Int(order), Float64(shape), c, chebyshev_derivative(c), pf, 0.0, nothing)
end

const AnyProlateWindow = Union{ProlateWindow,C2ProlateWindow}

# -------------------------
# Device stencils & polynomial builders
# -------------------------
struct ProlateStencil{P,T,N,M}
    c::NTuple{N,T}
    dc::NTuple{M,T}
end

# Prolate window as one polynomial per stencil node. With τ the offset of the particle from the
# centre of its cell (τ ∈ [−½, ½)), node j (0-based) carries W_j(τ) = ψ((j − (P−1)/2 − τ)·2/P),
# which spans only 1/P of the support of ψ and needs a much lower degree than the series of ψ
# on [−1, 1]. ψ is even, W_{P−1−j}(τ) = W_j(−τ), so the first H = ⌈P/2⌉ nodes are stored.
# `c[k][h]` multiplies τ^(k−1) for node h − 1. The derivative weight is the derivative of the
# same polynomial (one Horner pass gives both).
struct ProlatePolyStencil{P,T,D,H}
    c::NTuple{D,NTuple{H,T}}
end

# Monomial coefficients in s ∈ [−1, 1] of the degree-d interpolant of f at the Chebyshev–Lobatto
# points. They include s = ±1, so neighbouring node polynomials agree where a particle crosses
# a cell boundary and the window stays continuous there.
function _lobatto_monomials(f, d::Int)
    v = [f(cospi(i / d)) for i in 0:d]
    a = [(2 / d) * sum((i == 0 || i == d ? 0.5 : 1.0) * v[i + 1] * cospi(i * k / d) for i in 0:d) for k in 0:d]
    a[1] *= 0.5
    a[end] *= 0.5
    m = zeros(d + 1)
    tp = zeros(d + 1); tp[1] = 1.0                                   # T_0
    tc = zeros(d + 1); tc[2] = 1.0                                   # T_1
    m .+= a[1] .* tp
    for k in 1:d
        m .+= a[k + 1] .* tc
        tn = zeros(d + 1)
        tn[2:end] .= 2 .* tc[1:end - 1]
        tn .-= tp
        tp, tc = tc, tn
    end
    return m
end

"""
    prolate_node_polynomials(w::ProlateWindow, T) -> Matrix{Float64} or nothing

Coefficients `C[h, k]` of `τ^(k−1)` of the node polynomials of `w` (nodes `0 … ⌈P/2⌉ − 1`,
`τ ∈ [−½, ½]`), at the lowest even degree whose error is below the round-off of `T`:
weights within `eps(T)/64` of `ψ` (not below `4e-15`) and derivatives within `eps(T)/4` of the
largest derivative (not below `1e-12`). `nothing` if no degree up to 24 reaches that.
"""
function prolate_node_polynomials(w::AnyProlateWindow, ::Type{T}) where {T<:AbstractFloat}
    if w isa C2ProlateWindow && w.node_polys !== nothing
        return copy(w.node_polys)
    end
    P = w.order
    H = (P + 1) ÷ 2
    y(h, tau) = (h - (P - 1) / 2 - tau) * 2 / P
    check = range(-0.5, 0.5; length=97)
    wref = [w.pf(y(h, tau)) - w.edge for h in 0:H - 1, tau in check]
    dref = [-(2 / P) * prolate_derivative(w.pf, y(h, tau)) for h in 0:H - 1, tau in check]
    tolw = max(eps(T) / 64, 4e-15)
    told = max(eps(T) / 4, 1e-12) * maximum(abs, dref)
    for d in 6:2:24
        C = Matrix{Float64}(undef, H, d + 1)
        for h in 0:H - 1
            C[h + 1, :] .= _lobatto_monomials(s -> w.pf(y(h, s / 2)) - w.edge, d) .* 2.0 .^ (0:d)
        end
        # odd P: the centre node is its own mirror image, ψ(−2τ/P), an even function of τ
        isodd(P) && (C[H, 2:2:end] .= 0.0)
        ew = 0.0; ed = 0.0
        for h in 1:H, (n, tau) in enumerate(check)
            p = C[h, d + 1]
            dp = 0.0
            for k in d:-1:1
                dp = muladd(dp, tau, p)
                p = muladd(p, tau, C[h, k])
            end
            ew = max(ew, abs(p - wref[h, n]))
            ed = max(ed, abs(dp - dref[h, n]))
        end
        ew <= tolw && ed <= told && return C
    end
    return nothing
end

# Prolate window: per-node polynomials (`:polynomial`, the solver's evaluation) or one series of
# `ψ` on `[-1, 1]` (`:chebyshev`, the reference, also used where no polynomial meets the bounds).
function device_stencil(w::AnyProlateWindow, ::Type{T}; evaluator::Symbol=:polynomial) where {T}
    evaluator in (:polynomial, :chebyshev) ||
        throw(ArgumentError("Prolate window evaluator must be :polynomial or :chebyshev; got $(evaluator)."))
    if evaluator === :polynomial
        C = prolate_node_polynomials(w, T)
        if C !== nothing
            H, D = size(C)
            return ProlatePolyStencil{w.order,T,D,H}(ntuple(k -> ntuple(h -> T(C[h, k]), H), D))
        end
    end
    if w isa C2ProlateWindow && w.node_polys !== nothing
        throw(ArgumentError("Piecewise-polynomial C2ProlateWindow (order=4) only supports evaluator=:polynomial."))
    end
    return ProlateStencil{w.order,T,length(w.coeffs),length(w.dcoeffs)}(Tuple(T.(w.coeffs)), Tuple(T.(w.dcoeffs)))
end

# First node of the prolate stencil at u and the offset τ of u from the centre of its cell.
@inline function _prolate_cell(::Val{P}, u::T) where {P,T<:AbstractFloat}
    if iseven(P)
        fl = floor(u)
        return unsafe_trunc(Int32, fl) - Int32(P ÷ 2 - 1), (u - fl) - T(0.5)
    else
        fl = floor(u + T(0.5))
        return unsafe_trunc(Int32, fl) - Int32((P - 1) ÷ 2), u - fl
    end
end

# Compile-time Horner AST builders for static, dynamic (`_tsel`), and lockstep branchless pair evaluation.
function _gen_node_poly_expr(D::Int, ::Type{T}, coeff_expr, with_deriv::Bool) where {T}
    ex = Expr(:block, Expr(:meta, :inline), :(p = $(coeff_expr(D))))
    with_deriv && push!(ex.args, :(dp = zero($T)))
    for k in (D - 1):-1:1
        with_deriv && push!(ex.args, :(dp = muladd(dp, sigma, p)))
        push!(ex.args, :(p = muladd(p, sigma, $(coeff_expr(k)))))
    end
    push!(ex.args, with_deriv ? :(return p, dp) : :(return p))
    return ex
end

function _gen_node_poly_pair_expr(D::Int, ::Type{T}, coeff_expr, with_deriv::Bool) where {T}
    ke = isodd(D) ? D : D - 1
    ko = iseven(D) ? D : D - 1
    ex = Expr(:block, Expr(:meta, :inline), :(t2 = tau * tau), :(pe = $(coeff_expr(ke))))
    with_deriv && push!(ex.args, :(dpe = zero($T)))
    for k in (ke - 2):-2:1
        with_deriv && push!(ex.args, :(dpe = muladd(dpe, t2, pe)))
        push!(ex.args, :(pe = muladd(pe, t2, $(coeff_expr(k)))))
    end
    push!(ex.args, :(po = $(coeff_expr(ko))))
    with_deriv && push!(ex.args, :(dpo = zero($T)))
    for k in (ko - 2):-2:2
        with_deriv && push!(ex.args, :(dpo = muladd(dpo, t2, po)))
        push!(ex.args, :(po = muladd(po, t2, $(coeff_expr(k)))))
    end
    if with_deriv
        push!(ex.args,
              :(ed = (tau + tau) * dpe),
              :(od = muladd(t2 + t2, dpo, po)),
              :(return muladd(tau, po, pe), od + ed, muladd(-tau, po, pe), ed - od))
    else
        push!(ex.args, :(return muladd(tau, po, pe), muladd(-tau, po, pe)))
    end
    return ex
end

# p(σ) and p'(σ) of node polynomial h by one Horner pass. `Val(h)`: 1-based static;
# integer h: 0-based thread-dependent via unrolled selects (`_tsel`).
@generated _node_poly(c::NTuple{D,NTuple{H,T}}, sigma::T, ::Val{h}) where {D,H,T,h} =
    _gen_node_poly_expr(D, T, k -> :(c[$k][$h]), true)
@generated _node_poly(c::NTuple{D,NTuple{H,T}}, sigma::T, h::Integer) where {D,H,T} =
    _gen_node_poly_expr(D, T, k -> :(_tsel(c[$k], h)), true)

# Weight-only node polynomial evaluation (for spread kernels that do not need dW/du).
@generated _node_poly_val(c::NTuple{D,NTuple{H,T}}, sigma::T, ::Val{h}) where {D,H,T,h} =
    _gen_node_poly_expr(D, T, k -> :(c[$k][$h]), false)
@generated _node_poly_val(c::NTuple{D,NTuple{H,T}}, sigma::T, h::Integer) where {D,H,T} =
    _gen_node_poly_expr(D, T, k -> :(_tsel(c[$k], h)), false)

# Even/odd Horner pair evaluation of mirror nodes (p(+τ), p(−τ)) in τ²:
# halves dependency depth and shares the even/odd polynomials across both mirror nodes.
@generated _node_poly_val_pair(c::NTuple{D,NTuple{H,T}}, tau::T, ::Val{h}) where {D,H,T,h} =
    _gen_node_poly_pair_expr(D, T, k -> :(c[$k][$h]), false)

# Lockstep branchless even/odd pair evaluation for H = 2 (P = 4, tpa2 spread):
# lane sub=0 selects node polynomial 1, sub=1 selects node polynomial 2 with zero divergence.
@generated _node_poly_val2_pair(c::NTuple{D,NTuple{2,T}}, tau::T, is0::Bool) where {D,T} =
    _gen_node_poly_pair_expr(D, T, k -> :(ifelse(is0, c[$k][1], c[$k][2])), false)

# Even/odd Horner pair evaluation of mirror nodes and derivatives:
# returns (p(+τ), +p'(+τ), p(−τ), −p'(−τ)) = (W_j, dW_j/du, W_{P-1-j}, dW_{P-1-j}/du).
@generated _node_poly_pair(c::NTuple{D,NTuple{H,T}}, tau::T, ::Val{h}) where {D,H,T,h} =
    _gen_node_poly_pair_expr(D, T, k -> :(c[$k][$h]), true)

# Lockstep branchless even/odd pair + derivative evaluation for H = 2 (P = 4, tpa2 gather):
# sub=0 selects node polynomial 1 (nodes 0, 3); sub=1 selects node polynomial 2 (nodes 1, 2).
@generated _node_poly_pair2(c::NTuple{D,NTuple{2,T}}, tau::T, is0::Bool) where {D,T} =
    _gen_node_poly_pair_expr(D, T, k -> :(ifelse(is0, c[$k][1], c[$k][2])), true)

@inline function window_stencil(s::ProlateStencil{P,T}, u::T) where {P,T<:AbstractFloat}
    k0 = first(_prolate_cell(Val(P), u))
    scale = T(2) / T(P)
    w = ntuple(Val(P)) do i
        y = (T(k0 + Int32(i - 1)) - u) * scale
        abs(y) <= one(T) ? clenshaw(s.c, y) : zero(T)
    end
    dw = ntuple(Val(P)) do i
        y = (T(k0 + Int32(i - 1)) - u) * scale
        abs(y) <= one(T) ? -scale * clenshaw(s.dc, y) : zero(T)
    end
    return k0, w, dw
end

@generated function window_stencil(s::ProlatePolyStencil{P,T,D,H}, u::T) where {P,T<:AbstractFloat,D,H}
    ex = Expr(:block, Expr(:meta, :inline), :((k0, tau) = _prolate_cell(Val($P), u)))
    w_syms = Vector{Symbol}(undef, P)
    d_syms = Vector{Symbol}(undef, P)
    npairs = P ÷ 2
    for j in 0:(npairs - 1)
        jm = P - 1 - j
        pa, da, pb, db = Symbol(:p, j), Symbol(:d, j), Symbol(:p, jm), Symbol(:d, jm)
        push!(ex.args, :(($pa, $da, $pb, $db) = _node_poly_pair(s.c, tau, Val($(j + 1)))))
        w_syms[j + 1] = pa; d_syms[j + 1] = da
        w_syms[jm + 1] = pb; d_syms[jm + 1] = db
    end
    if isodd(P)
        jc = npairs
        pc, dc = Symbol(:p, jc), Symbol(:d, jc)
        push!(ex.args, :(($pc, $dc) = _node_poly(s.c, tau, Val($(jc + 1)))))
        w_syms[jc + 1] = pc; d_syms[jc + 1] = dc
    end
    push!(ex.args, :(return k0, $(Expr(:tuple, w_syms...)), $(Expr(:tuple, d_syms...))))
    return ex
end

@inline function window_weights(s::ProlateStencil{P,T}, u::T) where {P,T<:AbstractFloat}
    k0 = first(_prolate_cell(Val(P), u))
    scale = T(2) / T(P)
    w = ntuple(Val(P)) do i
        y = (T(k0 + Int32(i - 1)) - u) * scale
        abs(y) <= one(T) ? clenshaw(s.c, y) : zero(T)
    end
    return k0, w
end

@generated function window_weights(s::ProlatePolyStencil{P,T,D,H}, u::T) where {P,T<:AbstractFloat,D,H}
    ex = Expr(:block, Expr(:meta, :inline), :((k0, tau) = _prolate_cell(Val($P), u)))
    w_syms = Vector{Symbol}(undef, P)
    npairs = P ÷ 2
    for j in 0:(npairs - 1)
        jm = P - 1 - j
        pa, pb = Symbol(:p, j), Symbol(:p, jm)
        push!(ex.args, :(($pa, $pb) = _node_poly_val_pair(s.c, tau, Val($(j + 1)))))
        w_syms[j + 1] = pa
        w_syms[jm + 1] = pb
    end
    if isodd(P)
        jc = npairs
        pc = Symbol(:p, jc)
        push!(ex.args, :($pc = _node_poly_val(s.c, tau, Val($(jc + 1)))))
        w_syms[jc + 1] = pc
    end
    push!(ex.args, :(return k0, $(Expr(:tuple, w_syms...))))
    return ex
end

# -------------------------
# Host-side prolate window transforms & Nyquist resolution checks
# -------------------------
function _prolate_ft_evaluator(w::AnyProlateWindow, nq_poly::Int, nq_pf::Int)
    if w isa C2ProlateWindow && w.node_polys !== nothing
        C = w.node_polys::Matrix{Float64}
        xq, wq = gauss_legendre(nq_poly; a=-0.5, b=0.5)
        v0 = [_eval_node_poly_host(C, 1, t) for t in xq]
        v1 = [_eval_node_poly_host(C, 2, t) for t in xq]
        return function (theta::Float64)
            acc = 0.0
            @inbounds for q in eachindex(xq)
                t = xq[q]
                acc += wq[q] * (v1[q] * cos(theta * (0.5 + t)) + v0[q] * cos(theta * (1.5 + t)))
            end
            return 2.0 * acc
        end
    end
    x, wq = gauss_legendre(nq_pf)
    wvals = wq .* (w.pf.(x) .- w.edge)
    half = 0.5 * w.order
    return function (theta::Float64)
        acc = 0.0
        @inbounds for q in eachindex(x)
            acc += wvals[q] * cos(theta * half * x[q])
        end
        return half * acc
    end
end

"""
    prolate_window_transform(window, θ) -> φ̂(θ)

Continuum Fourier transform of the prolate window in grid units,
`φ̂(θ) = (P/2) ∫_{-1}^{1} (ψ(t) − ψ(1)) cos(θ P t / 2) dt`.
"""
function prolate_window_transform(w::AnyProlateWindow, theta::Real; nquad::Integer=192)
    f = _prolate_ft_evaluator(w, max(Int(nquad) ÷ 2, 64), Int(nquad))
    return f(Float64(theta))
end

"""
    window_nyquist_attenuation(order, shape) -> Float64
    window_nyquist_attenuation(window::Union{ProlateWindow,C2ProlateWindow}) -> Float64

`(φ̂(π)/φ̂(0))²` of a prolate window (shifted to zero at its edge, as
`ProlateWindow` is): its squared transform at the mesh Nyquist
frequency relative to zero frequency. The influence function divides by the
squared window transform of each mesh direction, so the modes at the corners
of the mesh band are scaled by the inverse cube of this number.
"""
function window_nyquist_attenuation(order::Integer, pf::Union{ProlateFunction,GeneralizedProlateFunction}, edge::Real=pf(1.0))
    x, wq = gauss_legendre(192)
    vals = pf.(x) .- edge
    half = 0.5 * order
    return (sum(wq .* vals .* cos.(pi * half .* x)) / sum(wq .* vals))^2
end
window_nyquist_attenuation(order::Integer, shape::Real) = window_nyquist_attenuation(order, ProlateFunction(shape))
function window_nyquist_attenuation(w::AnyProlateWindow)
    if w isa C2ProlateWindow && w.node_polys !== nothing
        return (prolate_window_transform(w, pi) / prolate_window_transform(w, 0.0))^2
    end
    return window_nyquist_attenuation(w.order, w.pf, w.edge)
end

window_resolved(w::AnyProlateWindow, ::Type{T}) where {T<:AbstractFloat} =
    window_nyquist_attenuation(w) >= min_nyquist_attenuation(T)
window_resolved(order::Integer, shape::Real, ::Type{T}) where {T<:AbstractFloat} =
    window_nyquist_attenuation(order, shape) >= min_nyquist_attenuation(T)
function c2_window_resolved(order::Integer, shape::Real, ::Type{T}) where {T<:AbstractFloat}
    if order == 4
        return window_nyquist_attenuation(C2ProlateWindow(4, shape)) >= min_nyquist_attenuation(T)
    end
    return window_nyquist_attenuation(order, GeneralizedProlateFunction(shape, 3), 0.0) >= min_nyquist_attenuation(T)
end

function window_deconvolution(w::AnyProlateWindow, K::Integer)
    w.order <= K || throw(ArgumentError("Mesh dimension $(K) is smaller than the window width $(w.order)."))
    ft = _prolate_ft_evaluator(w, 96, 192)
    D = Vector{Float64}(undef, K)
    for m in 0:(K - 1)
        phat = ft(2pi * _signed_mode(m, K) / K)
        phat > 0 || throw(ArgumentError("Prolate window transform vanishes inside the mesh band; increase the window shape or width."))
        D[m + 1] = 1.0 / phat^2
    end
    return D
end

function window_alias_table(w::AnyProlateWindow, K::Integer, nmax::Integer)
    ft = _prolate_ft_evaluator(w, 128, 256)
    U = Matrix{Float64}(undef, 2nmax + 1, K)
    for m in 0:(K - 1), n in -nmax:nmax
        U[n + nmax + 1, m + 1] = ft(2pi * (_signed_mode(m, K) + K * n) / K)
    end
    return U
end
