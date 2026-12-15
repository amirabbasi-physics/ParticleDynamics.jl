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
    B2ProlateWindow(order, tolerance; degree=:cubic)

Charge- and dipole-conserving `C²(ℝ)` prolate spreading/interpolation window
`φ*_P = B₂ * g` of width `order ∈ 4..10` grid points for target relative force
tolerance `tolerance` (Jiang, Liang & Lu, arXiv:2611.23737 §4.5).

`degree` selects the `Float32` device Hermite LUT degree: `:cubic` (default,
`M = 64`, 16-byte `LDG.128`) or `:quintic` (`M = 32`, exact `C²` continuous
`d2w` for `L = 1` dipole forces). `Float64` always uses quintic `M = 128`.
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
    degree::Symbol          # :cubic (default F32) or :quintic (M=32 F32 for L=1 dipoles)
end

function _b2_window_from_entry(e::_SIKernelEntry, tol_req::Float64, degree::Symbol=:cubic)
    degree in (:cubic, :quintic) || throw(ArgumentError("B2ProlateWindow degree must be :cubic or :quintic; got $(degree)."))
    g = _si_kernel_g_leg(e)
    I1 = _leg_int(g; lbnd=-1.0)
    I2 = _leg_int(I1; lbnd=-1.0)
    dg = _leg_der(g)
    a = 0.5 * (e.order - 2)
    I1_end = a * _leg_eval(I1, 1.0)
    return B2ProlateWindow(e.order, tol_req, e.c_s, e.s_star, e.h_over_rc,
                           g, I1, I2, dg, I1_end, e.id, degree)
end

function B2ProlateWindow(order::Integer, tol_or_shape::Real; degree::Symbol=:cubic)
    P = Int(order)
    4 <= P <= 10 || throw(ArgumentError("B2ProlateWindow order must lie in 4..10; got $(order)."))
    v = Float64(tol_or_shape)
    (isfinite(v) && v > 0.0) || throw(ArgumentError("B2ProlateWindow parameter must be finite and positive; got $(tol_or_shape)."))
    if v < 1.0
        e = _si_select_entry(P, v)
        return _b2_window_from_entry(e, v, degree)
    end
    e = _si_select_entry_by_shape(P, v)
    return _b2_window_from_entry(e, e.tol, degree)
end

# Precision-aware B2ProlateWindow selector: guarantees window_resolved(w, T) by stepping
# to a tighter tabulated entry for the same P if a loose high-P kernel attenuates past Float32 Nyquist.
function b2_window_for_precision(order::Integer, tol_or_shape::Real, ::Type{T}; degree::Symbol=:cubic) where {T<:AbstractFloat}
    w = B2ProlateWindow(order, tol_or_shape; degree)
    window_resolved(w, T) && return w
    entries = _si_kernel_entries_for_order(Int(order))
    for e in entries
        e.c_s >= w.shape || continue
        cand = _b2_window_from_entry(e, w.tolerance, degree)
        window_resolved(cand, T) && return cand
    end
    return w
end

b2_window_by_id(id::Integer; degree::Symbol=:cubic) =
    (e = _si_kernel_by_id(Int(id)); _b2_window_from_entry(e, e.tol, degree))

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
    (P1 == P2) && (T1 === T2) && (M1 == M2) && (eltype(a.tab) === eltype(b.tab)) && (a.kernel_id == b.kernel_id)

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

function _build_quintic_padded8_half_table(w::B2ProlateWindow, ::Type{T}, M::Int) where {T<:AbstractFloat}
    q6 = _build_quintic_half_table(w, T, M)
    z = zero(T)
    return NTuple{8,T}[(c[1], c[2], c[3], c[4], c[5], c[6], z, z) for c in q6]
end

function _pw_default_subintervals(::Type{T}, degree::Symbol) where {T<:AbstractFloat}
    degree in (:cubic, :quintic) || throw(ArgumentError("B2ProlateWindow degree must be :cubic or :quintic; got $(degree)."))
    T === Float32 && return degree === :cubic ? 64 : 32
    return 128
end

function device_stencil(w::B2ProlateWindow, ::Type{T};
                        degree::Symbol=(T === Float32 ? w.degree : :quintic),
                        subintervals::Int=_pw_default_subintervals(T, degree)) where {T<:AbstractFloat}
    # Pad Float32 :quintic GPU LUT to 32B-aligned NTuple{8,Float32} for 2x LDG.128 vector loads.
    htab = if degree === :cubic
        _build_cubic_half_table(w, T, subintervals)
    elseif T === Float32
        _build_quintic_padded8_half_table(w, Float32, subintervals)
    else
        _build_quintic_half_table(w, T, subintervals)
    end
    dtab = CuArray(htab)
    return ProlatePiecewiseStencil{w.order,T,subintervals,typeof(dtab)}(dtab, Int32(w.kernel_id))
end

# Host-side / CPU-fallback stencil constructor (for CPU unit tests without CUDA).
function host_piecewise_stencil(w::B2ProlateWindow, ::Type{T};
                                degree::Symbol=(T === Float32 ? w.degree : :quintic),
                                subintervals::Int=_pw_default_subintervals(T, degree)) where {T<:AbstractFloat}
    htab = degree === :cubic ? _build_cubic_half_table(w, T, subintervals) : _build_quintic_half_table(w, T, subintervals)
    return ProlatePiecewiseStencil{w.order,T,subintervals,typeof(htab)}(htab, Int32(w.kernel_id))
end

let (sig, cast, ptr) = VERSION >= v"1.12-" ?
        ("ptr addrspace(1) %p", "", "ptr addrspace(1) %p") :
        ("i8 addrspace(1)* %p", "%q = bitcast i8 addrspace(1)* %p to <4 x float> addrspace(1)*\n        ", "<4 x float> addrspace(1)* %q")
    ir = """
    define [4 x float] @entry($sig) #0 {
        $(cast)%v = load <4 x float>, $ptr, align 16, !invariant.load !0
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
    """
    @eval @inline _pw_load_bin(tab::CuDeviceVector{NTuple{4,Float32}}, k::Int32) =
        Base.llvmcall(($ir, "entry"), NTuple{4,Float32}, Tuple{Core.LLVMPtr{NTuple{4,Float32},1}}, pointer(tab, k))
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

@inline function _pw_eval_val_d1_d2(tab::AbstractVector{NTuple{4,T}}, k::Int32, v::T, ::Val{M}) where {T,M}
    c = _pw_load_bin(tab, k)
    p = c[4]
    dp = p
    p = muladd(p, v, c[3])
    d2p = dp; dp = muladd(dp, v, p); p = muladd(p, v, c[2])
    d2p = muladd(d2p, v, dp); dp = muladd(dp, v, p); p = muladd(p, v, c[1])
    return p, dp * T(M), (d2p + d2p) * T(M * M)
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

@inline function _pw_eval_val_d1_d2(tab::AbstractVector{NTuple{6,T}}, k::Int32, v::T, ::Val{M}) where {T,M}
    c = _pw_load_bin(tab, k)
    p = c[6]
    dp = p
    p = muladd(p, v, c[5])
    d2p = dp; dp = muladd(dp, v, p); p = muladd(p, v, c[4])
    d2p = muladd(d2p, v, dp); dp = muladd(dp, v, p); p = muladd(p, v, c[3])
    d2p = muladd(d2p, v, dp); dp = muladd(dp, v, p); p = muladd(p, v, c[2])
    d2p = muladd(d2p, v, dp); dp = muladd(dp, v, p); p = muladd(p, v, c[1])
    return p, dp * T(M), (d2p + d2p) * T(M * M)
end

@inline function _pw_sub_bin(tau::T, ::Val{M}) where {T,M}
    s = muladd(tau, T(M), T(M ÷ 2))
    b = clamp(unsafe_trunc(Int32, floor(s)), Int32(0), Int32(M - 1))
    v = clamp(s - T(b), zero(T), one(T))
    return b, v, Int32(M - 1) - b, one(T) - v
end

# Compile-time unrolled half-table evaluator for derivatives 0..max_deriv (max_deriv ∈ 0..3).
# Even derivatives (0, 2) are symmetric across mirror pairs; odd derivatives (1, 3) flip sign.
function _gen_pw_stencil_expr(P::Int, M::Int, max_deriv::Int)
    Mh = M ÷ 2
    ex = Expr(:block, Expr(:meta, :inline), :((b, v, br, vr) = _pw_sub_bin(tau, Val($M))))
    ws = Vector{Symbol}(undef, P)
    d1s = Vector{Symbol}(undef, P)
    d2s = Vector{Symbol}(undef, P)
    d3s = Vector{Symbol}(undef, P)
    np = P ÷ 2
    for j in 0:(np - 1)
        off = (P - 2 - 2 * j) * Mh + 1
        jm = P - 1 - j
        wa, wb = Symbol(:w, j), Symbol(:w, jm)
        ws[j + 1] = wa; ws[jm + 1] = wb
        if max_deriv == 0
            push!(ex.args, :($wa = _pw_eval_val(s.tab, Int32($off) + b, v)))
            push!(ex.args, :($wb = _pw_eval_val(s.tab, Int32($off) + br, vr)))
        elseif max_deriv == 1
            da, db = Symbol(:d, j), Symbol(:d, jm)
            push!(ex.args, :(($wa, $da) = _pw_eval_both(s.tab, Int32($off) + b, v, Val($M))))
            push!(ex.args, :(($wb, $db) = _pw_eval_both(s.tab, Int32($off) + br, vr, Val($M))))
            push!(ex.args, :($db = -$db))
            d1s[j + 1] = da; d1s[jm + 1] = db
        elseif max_deriv == 2
            da, db = Symbol(:d, j), Symbol(:d, jm)
            ea, eb = Symbol(:e, j), Symbol(:e, jm)
            push!(ex.args, :(($wa, $da, $ea) = _pw_eval_val_d1_d2(s.tab, Int32($off) + b, v, Val($M))))
            push!(ex.args, :(($wb, $db, $eb) = _pw_eval_val_d1_d2(s.tab, Int32($off) + br, vr, Val($M))))
            push!(ex.args, :($db = -$db))
            d1s[j + 1] = da; d1s[jm + 1] = db; d2s[j + 1] = ea; d2s[jm + 1] = eb
        else
            da, db = Symbol(:d, j), Symbol(:d, jm)
            ea, eb = Symbol(:e, j), Symbol(:e, jm)
            ga, gb = Symbol(:g, j), Symbol(:g, jm)
            push!(ex.args, :(($wa, $da, $ea, $ga) = _pw_eval_val_d1_d2_d3(s.tab, Int32($off) + b, v, Val($M))))
            push!(ex.args, :(($wb, $db, $eb, $gb) = _pw_eval_val_d1_d2_d3(s.tab, Int32($off) + br, vr, Val($M))))
            push!(ex.args, :($db = -$db), :($gb = -$gb))
            d1s[j + 1] = da; d1s[jm + 1] = db; d2s[j + 1] = ea; d2s[jm + 1] = eb; d3s[j + 1] = ga; d3s[jm + 1] = gb
        end
    end
    if isodd(P)
        jc = np
        wc = Symbol(:w, jc)
        ws[jc + 1] = wc
        push!(ex.args, :(neg = b < Int32($Mh)))
        push!(ex.args, :(kc = ifelse(neg, Int32($Mh) - b, b - Int32($Mh - 1))))
        push!(ex.args, :(vc = ifelse(neg, vr, v)))
        if max_deriv == 0
            push!(ex.args, :($wc = _pw_eval_val(s.tab, kc, vc)))
        elseif max_deriv == 1
            dc = Symbol(:d, jc)
            push!(ex.args, :(($wc, $dc) = _pw_eval_both(s.tab, kc, vc, Val($M))))
            push!(ex.args, :($dc = ifelse(neg, -$dc, $dc)))
            d1s[jc + 1] = dc
        elseif max_deriv == 2
            dc = Symbol(:d, jc); ec = Symbol(:e, jc)
            push!(ex.args, :(($wc, $dc, $ec) = _pw_eval_val_d1_d2(s.tab, kc, vc, Val($M))))
            push!(ex.args, :($dc = ifelse(neg, -$dc, $dc)))
            d1s[jc + 1] = dc; d2s[jc + 1] = ec
        else
            dc = Symbol(:d, jc); ec = Symbol(:e, jc); gc = Symbol(:g, jc)
            push!(ex.args, :(($wc, $dc, $ec, $gc) = _pw_eval_val_d1_d2_d3(s.tab, kc, vc, Val($M))))
            push!(ex.args, :($dc = ifelse(neg, -$dc, $dc)), :($gc = ifelse(neg, -$gc, $gc)))
            d1s[jc + 1] = dc; d2s[jc + 1] = ec; d3s[jc + 1] = gc
        end
    end
    if max_deriv == 0
        push!(ex.args, :(return $(Expr(:tuple, ws...))))
    elseif max_deriv == 1
        push!(ex.args, :(return $(Expr(:tuple, ws...)), $(Expr(:tuple, d1s...))))
    elseif max_deriv == 2
        push!(ex.args, :(return $(Expr(:tuple, ws...)), $(Expr(:tuple, d1s...)), $(Expr(:tuple, d2s...))))
    else
        push!(ex.args, :(return $(Expr(:tuple, ws...)), $(Expr(:tuple, d1s...)), $(Expr(:tuple, d2s...)), $(Expr(:tuple, d3s...))))
    end
    return ex
end

@generated _pw_weights_tau(s::ProlatePiecewiseStencil{P,T,M}, tau::T) where {P,T,M} =
    _gen_pw_stencil_expr(P, M, 0)
@generated _pw_stencil_tau(s::ProlatePiecewiseStencil{P,T,M}, tau::T) where {P,T,M} =
    _gen_pw_stencil_expr(P, M, 1)
@generated _pw_stencil_d2_tau(s::ProlatePiecewiseStencil{P,T,M}, tau::T) where {P,T,M} =
    _gen_pw_stencil_expr(P, M, 2)

@inline function window_weights(s::ProlatePiecewiseStencil{P,T,M}, u::T) where {P,T<:AbstractFloat,M}
    k0, tau = _prolate_cell(Val(P), u)
    return k0, _pw_weights_tau(s, tau)
end

@inline function window_stencil(s::ProlatePiecewiseStencil{P,T,M}, u::T) where {P,T<:AbstractFloat,M}
    k0, tau = _prolate_cell(Val(P), u)
    w, dw = _pw_stencil_tau(s, tau)
    return k0, w, dw
end

@inline function window_stencil_d2(s::ProlatePiecewiseStencil{P,T,M}, u::T) where {P,T<:AbstractFloat,M}
    k0, tau = _prolate_cell(Val(P), u)
    w, dw, d2w = _pw_stencil_d2_tau(s, tau)
    return k0, w, dw, d2w
end

# ------------------------------------------------------------------------------
# Exact (mesh, rc, P, tol) Grid Inversion for C² Splits + B₂*g Windows
# ------------------------------------------------------------------------------

const _B2_ALIAS_CACHE = Dict{Int,Tuple{Vector{Float64},Vector{Float64}}}()
const _B2_RESOLVED_IDS_CACHE = Dict{Tuple{Int,DataType},Vector{Int}}()
const _C2_B2_GRID_CACHE = Dict{Tuple{NTuple{3,Float64},Int,Float64,DataType,Bool},NamedTuple}()

function _b2_1d_alias_profile(id::Int)
    return lock(_SI_DATA_LOCK) do
        get!(_B2_ALIAS_CACHE, id) do
            w = b2_window_by_id(id)
            ft = _b2_ft_evaluator(w, 128)
            nq = 129
            Atab = Vector{Float64}(undef, nq)
            Etatab = Vector{Float64}(undef, nq)
            Atab[1] = 0.0; Etatab[1] = 0.0
            @inbounds for i in 2:nq
                q = pi * (i - 1) / (nq - 1)
                f0 = ft(q); f02 = f0 * f0
                D0 = 0.0; dV = 0.0
                for m in -8:8
                    m == 0 && continue
                    qm = q + 2.0 * pi * m
                    fm = ft(qm); fm2 = fm * fm
                    D0 += fm2; dV += (qm * qm - q * q) * fm2
                end
                Atab[i] = D0 / max(f02, 1e-300)
                Etatab[i] = dV / max(f02 + D0, 1e-300)
            end
            (Atab, Etatab)
        end
    end
end

function _b2_resolved_entry_ids(P::Int, ::Type{T}) where {T<:AbstractFloat}
    return lock(_SI_DATA_LOCK) do
        get!(_B2_RESOLVED_IDS_CACHE, (P, T)) do
            ids = Int[]
            for e in _si_kernel_entries_for_order(P)
                window_resolved(b2_window_by_id(e.id), T) && push!(ids, e.id)
            end
            isempty(ids) && push!(ids, b2_window_for_precision(P, 1e-4, T).kernel_id)
            ids
        end
    end
end

"""
    c2_b2_params_for_grid(mesh, box, rc, P, tol, T=Float32; dispersion=false) -> NamedTuple

Invert the `(mesh, rc, P, tol)` relation for the `C²` fewest-PSWF split and `B₂*g`
window (`arXiv:2611.23737`), solving for the continuous split bandwidth `c_split`
and precision-resolved `B2ProlateWindow` entry minimizing total relative RMS force error
`hypot(est_direct_err, est_recip_err)` on the fixed grid `mesh`.

Returns `(c_split, window_id, window_shape, s, h, est_direct_err, est_recip_err,
est_total_err, meets_tol)` with `h = max_d(L_d / N_d)` and `s = π rc / (c_split * h)`.
"""
function c2_b2_params_for_grid(mesh, box, rc::Real, P::Integer, tol::Real,
                               ::Type{T}=Float32; dispersion::Bool=false) where {T<:AbstractFloat}
    Pi = Int(P)
    4 <= Pi <= 10 || throw(ArgumentError("B2ProlateWindow order P must lie in 4..10; got $(P)."))
    rcF = Float64(rc); tolF = Float64(tol)
    (isfinite(rcF) && rcF > 0.0) || throw(ArgumentError("rc must be finite and positive; got $(rc)."))
    (isfinite(tolF) && 0.0 < tolF < 1.0) || throw(ArgumentError("tol must lie in (0, 1); got $(tol)."))
    L = _normalize_grid_box(box)
    K = _normalize_grid_mesh(mesh, Pi)
    h_axes = ntuple(d -> L[d] / Float64(K[d]), 3)
    h = max(h_axes[1], h_axes[2], h_axes[3])
    u_axes = ntuple(d -> pi * rcF / h_axes[d], 3)
    key = (u_axes, Pi, tolF, T, dispersion)
    cached = lock(_SI_DATA_LOCK) do
        get(_C2_B2_GRID_CACHE, key, nothing)
    end
    cached !== nothing && return merge(cached, (h=h,))

    u_nyq = min(u_axes[1], u_axes[2], u_axes[3])
    ids = _b2_resolved_entry_ids(Pi, T)
    profiles = Tuple{Vector{Float64},Vector{Float64}}[_b2_1d_alias_profile(id) for id in ids]
    c_tol = dispersion ? fewest_pswf_c2_dispersion_shape(tolF) : fewest_pswf_c2_coulomb_shape(tolF)
    ref_pow = dispersion ? _c2_dispersion_ref_power(c_tol) : _c2_coulomb_ref_power(c_tol)
    inv_tab = _si_invert_h_over_rc(Pi, h / rcF)

    c_cap = dispersion ? (T === Float32 ? 18.5 : 24.0) : (T === Float32 ? 17.5 : 23.0)
    c_lo = max(3.5, min(5.5, 0.45 * u_nyq))
    c_hi = max(c_lo + 0.5, min(c_cap, 1.05 * u_nyq))
    c_grid = Float64[c_lo + (c_hi - c_lo) * (i / 8.0) for i in 0:8]
    for c_extra in (inv_tab.c_s_table, c_tol)
        cc = clamp(c_extra, c_lo, c_hi)
        all(x -> abs(x - cc) > 0.15, c_grid) && push!(c_grid, cc)
    end
    sort!(c_grid)

    best_tot = Inf; best_dir = Inf; best_rec = Inf
    best_c = c_grid[1]; best_id = ids[1]; best_ci = 1; best_wi = 1
    for (ci, c) in enumerate(c_grid)
        ed, ers = _eval_c2_b2_profiles_at_c(c, u_axes, ref_pow, profiles, dispersion)
        for (wi, er) in enumerate(ers)
            et = hypot(ed, er)
            if et < best_tot
                best_tot = et; best_dir = ed; best_rec = er
                best_c = c; best_id = ids[wi]; best_ci = ci; best_wi = wi
            end
        end
    end

    # Golden-section refinement of c_split around best_c for the winning B2*g entry.
    a_g = best_ci > 1 ? c_grid[best_ci - 1] : c_lo
    b_g = best_ci < length(c_grid) ? c_grid[best_ci + 1] : c_hi
    if b_g - a_g > 0.05
        invphi = 0.5 * (sqrt(5.0) - 1.0)
        one_prof = Tuple{Vector{Float64},Vector{Float64}}[profiles[best_wi]]
        x1 = b_g - invphi * (b_g - a_g); x2 = a_g + invphi * (b_g - a_g)
        ed1, er1s = _eval_c2_b2_profiles_at_c(x1, u_axes, ref_pow, one_prof, dispersion); f1 = hypot(ed1, er1s[1])
        ed2, er2s = _eval_c2_b2_profiles_at_c(x2, u_axes, ref_pow, one_prof, dispersion); f2 = hypot(ed2, er2s[1])
        for _ in 1:6
            if f1 < f2
                if f1 < best_tot; best_tot = f1; best_dir = ed1; best_rec = er1s[1]; best_c = x1; end
                b_g = x2; x2 = x1; f2 = f1; ed2 = ed1; er2s = er1s
                x1 = b_g - invphi * (b_g - a_g)
                ed1, er1s = _eval_c2_b2_profiles_at_c(x1, u_axes, ref_pow, one_prof, dispersion); f1 = hypot(ed1, er1s[1])
            else
                if f2 < best_tot; best_tot = f2; best_dir = ed2; best_rec = er2s[1]; best_c = x2; end
                a_g = x1; x1 = x2; f1 = f2; ed1 = ed2; er1s = er2s
                x2 = a_g + invphi * (b_g - a_g)
                ed2, er2s = _eval_c2_b2_profiles_at_c(x2, u_axes, ref_pow, one_prof, dispersion); f2 = hypot(ed2, er2s[1])
            end
        end
        if f1 < best_tot; best_tot = f1; best_dir = ed1; best_rec = er1s[1]; best_c = x1; end
        if f2 < best_tot; best_tot = f2; best_dir = ed2; best_rec = er2s[1]; best_c = x2; end
    end

    e_win = _si_kernel_by_id(best_id)
    s_eff = _si_upsampling_ratio(rcF, best_c, h)
    res = (c_split=best_c, window_id=best_id, window_shape=e_win.c_s, s=s_eff, h=h,
           est_direct_err=best_dir, est_recip_err=best_rec, est_total_err=best_tot,
           meets_tol=(best_tot <= tolF))
    lock(_SI_DATA_LOCK) do
        _C2_B2_GRID_CACHE[key] = res
    end
    return res
end

"""
    solve_c2_b2_for_grid(mesh, box, rc, P, tol, T=Float32; degree=:cubic) -> NamedTuple

Solve for the optimal `FewestPSWFC2Split(rc, c_split)` and precision-resolved
`B2ProlateWindow` for a user-specified explicit `(mesh, box, rc, P, tol)`, returning
`(split, window, c_split, s, est_direct_err, est_recip_err, meets_tol)`.
"""
function solve_c2_b2_for_grid(mesh, box, rc::Real, P::Integer, tol::Real,
                              ::Type{T}=Float32; degree::Symbol=:cubic) where {T<:AbstractFloat}
    p = c2_b2_params_for_grid(mesh, box, rc, P, tol, T; dispersion=false)
    split = FewestPSWFC2Split(Float64(rc), p.c_split)
    win = _b2_window_from_entry(_si_kernel_by_id(p.window_id), Float64(tol), degree)
    return (split=split, window=win, c_split=p.c_split, s=p.s,
            est_direct_err=p.est_direct_err, est_recip_err=p.est_recip_err,
            meets_tol=p.meets_tol)
end

"""
    solve_c2_b2_dispersion_for_grid(mesh, box, rc, P, tol, T=Float32; degree=:cubic) -> NamedTuple

Dispersion (`1/r⁶`) counterpart of [`solve_c2_b2_for_grid`](@ref) for `FewestPSWFC2DispersionSplit`
and `B2ProlateWindow`, returning `(split, window, c_split, s, est_direct_err, est_recip_err, meets_tol)`.
"""
function solve_c2_b2_dispersion_for_grid(mesh, box, rc::Real, P::Integer, tol::Real,
                                         ::Type{T}=Float32; degree::Symbol=:cubic) where {T<:AbstractFloat}
    p = c2_b2_params_for_grid(mesh, box, rc, P, tol, T; dispersion=true)
    split = FewestPSWFC2DispersionSplit(Float64(rc), p.c_split)
    win = _b2_window_from_entry(_si_kernel_by_id(p.window_id), Float64(tol), degree)
    return (split=split, window=win, c_split=p.c_split, s=p.s,
            est_direct_err=p.est_direct_err, est_recip_err=p.est_recip_err,
            meets_tol=p.meets_tol)
end
