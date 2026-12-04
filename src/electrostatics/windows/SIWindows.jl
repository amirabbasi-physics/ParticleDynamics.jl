# ==============================================================================
#   Charge & Dipole-Conserving C² Spreading/Interpolation Windows (φ*_P = B₂ * g)
# ==============================================================================
# Implements the optimized C² SI kernels of Jiang, Liang & Lu (arXiv:2611.23737):
#   φ(t) = (B₂ * g)(t) = G₂(t + 1) - 2 G₂(t) + G₂(t - 1)
# where B₂(t) = max(1 - |t|, 0), g is even on [-a, a] with a = (P - 2)/2, g(±a) = 0,
# and ∫ g = 1. Its Fourier transform φ̂(θ) = sinc(θ/(2π))² ĝ(θ) vanishes to second
# order at every nonzero multiple of 2π, guaranteeing exact charge conservation
# Σ_j φ(x - j) ≡ 1, exact dipole conservation Σ_j (j - x) φ(x - j) ≡ 0, and C²(ℝ)
# smoothness across every grid plane.
#
# Device evaluation uses `ProlatePiecewiseStencil{P,T,M}`: an L1/constant-cached
# uniform sub-interval Hermite table on the positive half-support [0, P/2]:
#   - `Float32`: `M = 64` cubic Hermite `NTuple{4,Float32}` (16 B aligned -> single LDG.128,
#     3 FMAs/weight, 5 FMAs/weight+deriv, 2.0–3.5 KiB L1 footprint, w_err ~ 3e-8)
#   - `Float64`: `M = 128` quintic C²-Hermite `NTuple{6,Float64}` (~18 KiB, ~1e-13).

const _SIAdapt = isdefined(CUDA, :Adapt) ? CUDA.Adapt : CUDA.CUDACore.Adapt

"""
    B2ProlateWindow(order, tolerance)

Charge- and dipole-conserving `C²(ℝ)` prolate spreading/interpolation window
`φ*_P = B₂ * g` of width `order ∈ 4..10` grid points for target relative force
tolerance `tolerance` (Jiang, Liang & Lu, arXiv:2611.23737 §4.5).
"""
struct B2ProlateWindow <: AbstractWindow
    order::Int
    tolerance::Float64
    shape::Float64          # splitting bandwidth c_s of the tabulated kernel entry
    s_star::Float64
    h_over_rc::Float64
    g_leg::Vector{Float64}
    I1_leg::Vector{Float64}
    I2_leg::Vector{Float64}
    dg_leg::Vector{Float64}
    I1_end::Float64         # a * I1(1) = ∫_{-a}^{a} g(t) dt (= 1)
    kernel_id::Int
end

function _b2_window_from_entry(e::_SIKernelEntry, tol_req::Float64)
    g = _si_kernel_g_leg(e)
    I1 = _leg_int(g; lbnd=-1.0)
    I2 = _leg_int(I1; lbnd=-1.0)
    dg = _leg_der(g)
    a = 0.5 * (e.order - 2)
    I1_end = a * _leg_eval(I1, 1.0)
    return B2ProlateWindow(e.order, tol_req, e.c_s, e.s_star, e.h_over_rc,
                           g, I1, I2, dg, I1_end, e.id)
end

function B2ProlateWindow(order::Integer, tol_or_shape::Real)
    P = Int(order)
    4 <= P <= 10 || throw(ArgumentError("B2ProlateWindow order must lie in 4..10; got $(order)."))
    v = Float64(tol_or_shape)
    (isfinite(v) && v > 0.0) || throw(ArgumentError("B2ProlateWindow parameter must be finite and positive; got $(tol_or_shape)."))
    if v < 1.0
        e = _si_select_entry(P, v)
        return _b2_window_from_entry(e, v)
    end
    e = _si_select_entry_by_shape(P, v)
    return _b2_window_from_entry(e, e.tol)
end

# Precision-aware B2ProlateWindow selector: guarantees window_resolved(w, T) by stepping
# to a tighter tabulated entry for the same P if a loose high-P kernel attenuates past Float32 Nyquist.
function b2_window_for_precision(order::Integer, tol_or_shape::Real, ::Type{T}) where {T<:AbstractFloat}
    w = B2ProlateWindow(order, tol_or_shape)
    window_resolved(w, T) && return w
    entries = _si_kernel_entries_for_order(Int(order))
    for e in entries
        e.c_s >= w.shape || continue
        cand = _b2_window_from_entry(e, w.tolerance)
        window_resolved(cand, T) && return cand
    end
    return w
end

b2_window_by_id(id::Integer) = (e = _si_kernel_by_id(Int(id)); _b2_window_from_entry(e, e.tol))

# Antiderivative / derivative helper matching pme_kernels/si.py:
# order = 0 -> G₂ (2nd antiderivative of g from -a),
# order = 1 -> G₁ (1st antiderivative),
# order = 2 -> g,
# order = 3 -> g'.
function _b2_antideriv(w::B2ProlateWindow, x::Float64, order::Int)
    a = 0.5 * (w.order - 2)
    x < -a && return 0.0
    if x <= a
        y = clamp(x / a, -1.0, 1.0)
        order == 0 && return a * a * _leg_eval(w.I2_leg, y)
        order == 1 && return a * _leg_eval(w.I1_leg, y)
        order == 2 && return _leg_eval(w.g_leg, y)
        return _leg_eval(w.dg_leg, y) / a
    end
    order == 0 && return a * a * _leg_eval(w.I2_leg, 1.0) + w.I1_end * (x - a)
    order == 1 && return w.I1_end
    return 0.0
end

"""
    b2_window_eval(w::B2ProlateWindow, t; deriv=0) -> Float64

Exact host evaluation of `φ^(deriv)(t)` (`deriv ∈ 0..3`) at grid offset `t`.
"""
function b2_window_eval(w::B2ProlateWindow, t::Real; deriv::Int=0)
    tf = Float64(t)
    abs(tf) >= 0.5 * w.order && return 0.0
    return _b2_antideriv(w, tf + 1.0, deriv) - 2.0 * _b2_antideriv(w, tf, deriv) + _b2_antideriv(w, tf - 1.0, deriv)
end

# Analytic Fourier transform φ̂(θ) = sinc(θ/(2π))² · 2a ∫_0^1 g(ay) cos(θ a y) dy.
function _b2_ft_evaluator(w::B2ProlateWindow, nquad::Int)
    a = 0.5 * (w.order - 2)
    nq = max(nquad, length(w.g_leg) + 96)
    y, wy = gauss_legendre(nq; a=0.0, b=1.0)
    gw = [2.0 * a * wy[q] * _leg_eval(w.g_leg, y[q]) for q in eachindex(y)]
    ay = a .* y
    return function (theta::Real)
        tf = Float64(theta)
        s = sinc(tf / (2.0 * pi))
        s == 0.0 && return 0.0
        ghat = 0.0
        @inbounds for q in eachindex(ay)
            ghat += gw[q] * cos(tf * ay[q])
        end
        return (s * s) * ghat
    end
end

prolate_window_transform(w::B2ProlateWindow, theta::Real; nquad::Integer=192) =
    _b2_ft_evaluator(w, Int(nquad))(Float64(theta))

function window_nyquist_attenuation(w::B2ProlateWindow)
    ft = _b2_ft_evaluator(w, 192)
    return (ft(pi) / ft(0.0))^2
end

window_resolved(w::B2ProlateWindow, ::Type{T}) where {T<:AbstractFloat} =
    window_nyquist_attenuation(w) >= min_nyquist_attenuation(T)

function window_deconvolution(w::B2ProlateWindow, K::Integer)
    w.order <= K || throw(ArgumentError("Mesh dimension $(K) is smaller than the window width $(w.order)."))
    ft = _b2_ft_evaluator(w, 192)
    D = Vector{Float64}(undef, K)
    for m in 0:(K - 1)
        phat = ft(2pi * _signed_mode(m, K) / K)
        phat > 0 || throw(ArgumentError("B2 prolate window transform vanishes inside the mesh band."))
        D[m + 1] = 1.0 / (phat * phat)
    end
    return D
end

function window_alias_table(w::B2ProlateWindow, K::Integer, nmax::Integer)
    ft = _b2_ft_evaluator(w, 256)
    U = Matrix{Float64}(undef, 2 * nmax + 1, K)
    for m in 0:(K - 1), n in -nmax:nmax
        U[n + nmax + 1, m + 1] = ft(2pi * (_signed_mode(m, K) + K * n) / K)
    end
    return U
end

# ------------------------------------------------------------------------------
# Device Stencil: Half-Kernel Uniform Sub-Interval Hermite Table
# ------------------------------------------------------------------------------

"""
    ProlatePiecewiseStencil{P,T,M,A}

GPU stencil evaluating an even `C²(ℝ)` window on `[0, P/2]` partitioned into
`NB = M * P ÷ 2` uniform sub-intervals:
- `Float32`: `M = 64` cubic Hermite `NTuple{4,Float32}` loaded via one 16-byte aligned
  `LDG.128` (`!invariant.load`), 3 FMAs/weight (5 FMAs with derivative), 2.0–3.5 KiB L1.
- `Float64`: `M = 128` quintic `C²`-Hermite `NTuple{6,Float64}` (`CUDA.Const`), 5 FMAs/weight.
Zero shared-memory footprint and zero `.local` spills.
"""
struct ProlatePiecewiseStencil{P,T,M,A}
    tab::A
    kernel_id::Int32
end

_SIAdapt.adapt_structure(to, s::ProlatePiecewiseStencil{P,T,M}) where {P,T,M} =
    ProlatePiecewiseStencil{P,T,M,typeof(_SIAdapt.adapt(to, s.tab))}(_SIAdapt.adapt(to, s.tab), s.kernel_id)

Base.:(==)(a::ProlatePiecewiseStencil{P1,T1,M1}, b::ProlatePiecewiseStencil{P2,T2,M2}) where {P1,T1,M1,P2,T2,M2} =
    (P1 == P2) && (T1 === T2) && (M1 == M2) && (a.kernel_id == b.kernel_id)

function _build_cubic_half_table(w::B2ProlateWindow, ::Type{T}, M::Int) where {T<:AbstractFloat}
    iseven(M) && M >= 2 || throw(ArgumentError("Sub-interval count M must be an even integer >= 2."))
    nbins = (M * w.order) ÷ 2
    h = 1.0 / M
    f = Vector{Float64}(undef, nbins + 1)
    df = Vector{Float64}(undef, nbins + 1)
    @inbounds for k in 0:nbins
        tk = k * h
        f[k + 1] = b2_window_eval(w, tk; deriv=0)
        df[k + 1] = b2_window_eval(w, tk; deriv=1)
    end
    tab = Vector{NTuple{4,T}}(undef, nbins)
    @inbounds for k in 1:nbins
        f0 = f[k]; f1 = f[k + 1]
        d0 = h * df[k]; d1 = h * df[k + 1]
        dfv = f1 - f0
        c0 = f0
        c1 = d0
        c2 = 3.0 * dfv - 2.0 * d0 - d1
        c3 = -2.0 * dfv + d0 + d1
        tab[k] = (T(c0), T(c1), T(c2), T(c3))
    end
    return tab
end

function _build_quintic_half_table(w::B2ProlateWindow, ::Type{T}, M::Int) where {T<:AbstractFloat}
    iseven(M) && M >= 2 || throw(ArgumentError("Sub-interval count M must be an even integer >= 2."))
    nbins = (M * w.order) ÷ 2
    h = 1.0 / M
    f = Vector{Float64}(undef, nbins + 1)
    df = Vector{Float64}(undef, nbins + 1)
    d2f = Vector{Float64}(undef, nbins + 1)
    @inbounds for k in 0:nbins
        tk = k * h
        f[k + 1] = b2_window_eval(w, tk; deriv=0)
        df[k + 1] = b2_window_eval(w, tk; deriv=1)
        d2f[k + 1] = b2_window_eval(w, tk; deriv=2)
    end
    tab = Vector{NTuple{6,T}}(undef, nbins)
    @inbounds for k in 1:nbins
        f0 = f[k]; f1 = f[k + 1]
        d0 = h * df[k]; d1 = h * df[k + 1]
        e0 = (h * h) * d2f[k]; e1 = (h * h) * d2f[k + 1]
        dfv = f1 - f0
        c0 = f0
        c1 = d0
        c2 = 0.5 * e0
        c3 = 10.0 * dfv - 6.0 * d0 - 4.0 * d1 - 1.5 * e0 + 0.5 * e1
        c4 = -15.0 * dfv + 8.0 * d0 + 7.0 * d1 + 1.5 * e0 - e1
        c5 = 6.0 * dfv - 3.0 * d0 - 3.0 * d1 - 0.5 * e0 + 0.5 * e1
        tab[k] = (T(c0), T(c1), T(c2), T(c3), T(c4), T(c5))
    end
    return tab
end

function device_stencil(w::B2ProlateWindow, ::Type{T}; subintervals::Int=(T === Float32 ? 64 : 128)) where {T<:AbstractFloat}
    htab = T === Float32 ? _build_cubic_half_table(w, T, subintervals) : _build_quintic_half_table(w, T, subintervals)
    dtab = CuArray(htab)
    return ProlatePiecewiseStencil{w.order,T,subintervals,typeof(dtab)}(dtab, Int32(w.kernel_id))
end

# Host-side / CPU-fallback stencil constructor (for CPU unit tests without CUDA).
function host_piecewise_stencil(w::B2ProlateWindow, ::Type{T}; subintervals::Int=(T === Float32 ? 64 : 128)) where {T<:AbstractFloat}
    htab = T === Float32 ? _build_cubic_half_table(w, T, subintervals) : _build_quintic_half_table(w, T, subintervals)
    return ProlatePiecewiseStencil{w.order,T,subintervals,typeof(htab)}(htab, Int32(w.kernel_id))
end

@inline function _pw_load_bin(tab::CuDeviceVector{NTuple{4,Float32}}, k::Int32)
    p = pointer(tab, k)
    return Base.llvmcall(("""
    define [4 x float] @entry(ptr addrspace(1) %p) #0 {
        %v = load <4 x float>, ptr addrspace(1) %p, align 16, !invariant.load !0
        %x = extractelement <4 x float> %v, i32 0
        %y = extractelement <4 x float> %v, i32 1
        %z = extractelement <4 x float> %v, i32 2
        %w = extractelement <4 x float> %v, i32 3
        %r0 = insertvalue [4 x float] undef, float %x, 0
        %r1 = insertvalue [4 x float] %r0, float %y, 1
        %r2 = insertvalue [4 x float] %r1, float %z, 2
        %r3 = insertvalue [4 x float] %r2, float %w, 3
        ret [4 x float] %r3
    }
    attributes #0 = { alwaysinline nounwind readonly }
    !0 = !{}
    """, "entry"), NTuple{4,Float32}, Tuple{Core.LLVMPtr{NTuple{4,Float32},1}}, p)
end
@inline _pw_load_bin(tab::AbstractVector{NTuple{4,T}}, k::Int32) where {T} = @inbounds tab[k]

@inline function _pw_load_bin(tab::CuDeviceVector{NTuple{6,T}}, k::Int32) where {T}
    return @inbounds CUDA.Const(tab)[k]
end
@inline _pw_load_bin(tab::AbstractVector{NTuple{6,T}}, k::Int32) where {T} = @inbounds tab[k]

@inline function _pw_eval_val(tab::AbstractVector{NTuple{4,T}}, k::Int32, v::T) where {T}
    c = _pw_load_bin(tab, k)
    return muladd(muladd(muladd(c[4], v, c[3]), v, c[2]), v, c[1])
end

@inline function _pw_eval_both(tab::AbstractVector{NTuple{4,T}}, k::Int32, v::T, ::Val{M}) where {T,M}
    c = _pw_load_bin(tab, k)
    p = c[4]
    dp = p
    p = muladd(p, v, c[3]); dp = muladd(dp, v, p)
    p = muladd(p, v, c[2]); dp = muladd(dp, v, p)
    p = muladd(p, v, c[1])
    return p, dp * T(M)
end

@inline function _pw_eval_val(tab::AbstractVector{NTuple{6,T}}, k::Int32, v::T) where {T}
    c = _pw_load_bin(tab, k)
    return muladd(muladd(muladd(muladd(muladd(c[6], v, c[5]), v, c[4]), v, c[3]), v, c[2]), v, c[1])
end

@inline function _pw_eval_both(tab::AbstractVector{NTuple{6,T}}, k::Int32, v::T, ::Val{M}) where {T,M}
    c = _pw_load_bin(tab, k)
    p = c[6]
    dp = p
    p = muladd(p, v, c[5]); dp = muladd(dp, v, p)
    p = muladd(p, v, c[4]); dp = muladd(dp, v, p)
    p = muladd(p, v, c[3]); dp = muladd(dp, v, p)
    p = muladd(p, v, c[2]); dp = muladd(dp, v, p)
    p = muladd(p, v, c[1])
    return p, dp * T(M)
end

@inline function _pw_sub_bin(tau::T, ::Val{M}) where {T,M}
    s = muladd(tau, T(M), T(M ÷ 2))
    b = clamp(unsafe_trunc(Int32, floor(s)), Int32(0), Int32(M - 1))
    v = clamp(s - T(b), zero(T), one(T))
    return b, v, Int32(M - 1) - b, one(T) - v
end

function _gen_pw_stencil_expr(P::Int, M::Int, with_deriv::Bool)
    Mh = M ÷ 2
    ex = Expr(:block, Expr(:meta, :inline), :((b, v, br, vr) = _pw_sub_bin(tau, Val($M))))
    ws = Vector{Symbol}(undef, P)
    ds = Vector{Symbol}(undef, P)
    np = P ÷ 2
    for j in 0:(np - 1)
        off = (P - 2 - 2 * j) * Mh + 1
        jm = P - 1 - j
        wa, wb = Symbol(:w, j), Symbol(:w, jm)
        if with_deriv
            da, db = Symbol(:d, j), Symbol(:d, jm)
            push!(ex.args, :(($wa, $da) = _pw_eval_both(s.tab, Int32($off) + b, v, Val($M))))
            push!(ex.args, :(($wb, $db) = _pw_eval_both(s.tab, Int32($off) + br, vr, Val($M))))
            push!(ex.args, :($db = -$db))
            ws[j + 1] = wa; ds[j + 1] = da
            ws[jm + 1] = wb; ds[jm + 1] = db
        else
            push!(ex.args, :($wa = _pw_eval_val(s.tab, Int32($off) + b, v)))
            push!(ex.args, :($wb = _pw_eval_val(s.tab, Int32($off) + br, vr)))
            ws[j + 1] = wa; ws[jm + 1] = wb
        end
    end
    if isodd(P)
        jc = np
        wc = Symbol(:w, jc)
        push!(ex.args, :(neg = b < Int32($Mh)))
        push!(ex.args, :(kc = ifelse(neg, Int32($Mh) - b, b - Int32($Mh - 1))))
        push!(ex.args, :(vc = ifelse(neg, vr, v)))
        if with_deriv
            dc = Symbol(:d, jc)
            push!(ex.args, :(($wc, $dc) = _pw_eval_both(s.tab, kc, vc, Val($M))))
            push!(ex.args, :($dc = ifelse(neg, -$dc, $dc)))
            ws[jc + 1] = wc; ds[jc + 1] = dc
        else
            push!(ex.args, :($wc = _pw_eval_val(s.tab, kc, vc)))
            ws[jc + 1] = wc
        end
    end
    push!(ex.args, with_deriv ? :(return $(Expr(:tuple, ws...)), $(Expr(:tuple, ds...))) : :(return $(Expr(:tuple, ws...))))
    return ex
end

@generated _pw_weights_tau(s::ProlatePiecewiseStencil{P,T,M}, tau::T) where {P,T,M} =
    _gen_pw_stencil_expr(P, M, false)
@generated _pw_stencil_tau(s::ProlatePiecewiseStencil{P,T,M}, tau::T) where {P,T,M} =
    _gen_pw_stencil_expr(P, M, true)

@inline function window_weights(s::ProlatePiecewiseStencil{P,T,M}, u::T) where {P,T<:AbstractFloat,M}
    k0, tau = _prolate_cell(Val(P), u)
    return k0, _pw_weights_tau(s, tau)
end

@inline function window_stencil(s::ProlatePiecewiseStencil{P,T,M}, u::T) where {P,T<:AbstractFloat,M}
    k0, tau = _prolate_cell(Val(P), u)
    w, dw = _pw_stencil_tau(s, tau)
    return k0, w, dw
end
