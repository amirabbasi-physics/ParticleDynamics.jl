# ==============================================================================
#   C⁴ Multipole-Conserving Spreading/Interpolation Windows (φ^(4)_P = B₄ * g)
# ==============================================================================
# Convolves the even prolate-optimized kernel `g` on `[-a, a]` with `a = (P-4)/2`
# (`P ∈ 6..10`, `a >= 1`, `g(±a) = 0`, `∫ g = 1`) with the centered cubic B-spline
# `B₄` (support `[-2, 2]`):
#   φ^(4)_P(t) = (B₄ * g)(t) = G₄(t+2) - 4 G₄(t+1) + 6 G₄(t) - 4 G₄(t-1) + G₄(t-2)
# where `G_k` is the k-th antiderivative of `g` from `-a`.
#
# Its Fourier transform `φ̂(θ) = sinc(θ/(2π))⁴ ĝ(θ)` vanishes to 4th order at every
# nonzero multiple of `2π`, guaranteeing:
#   - exact C⁴(ℝ) smoothness (`d³φ/dt³` is C¹-continuous -> continuous L=2 forces),
#   - exact charge, dipole, quadrupole, and octupole moment conservation.
#
# Device evaluation uses `ProlatePiecewiseStencil{P,T,M}` backed by a degree-7
# septic Hermite LUT (`NTuple{8,T}`, matching `φ, φ', φ'', φ'''` at every bin edge).

"""
    B4ProlateWindow(order, tolerance)

Charge-, dipole-, quadrupole-, and octupole-conserving `C⁴(ℝ)` prolate
spreading/interpolation window `φ^(4)_P = B₄ * g` of width `order ∈ 6..10` grid
points for target relative tolerance (or splitting bandwidth) `tolerance`.
Backed by a degree-7 septic Hermite device LUT (`NTuple{8,T}`) for continuous
`L = 2` permanent quadrupole forces and torques.
"""
struct B4ProlateWindow <: AbstractWindow
    order::Int
    tolerance::Float64
    shape::Float64
    s_star::Float64
    h_over_rc::Float64
    g_leg::Vector{Float64}
    I1_leg::Vector{Float64}
    I2_leg::Vector{Float64}
    I3_leg::Vector{Float64}
    I4_leg::Vector{Float64}
    G1_end::Float64         # G₁(a) = ∫_{-a}^{a} g(t) dt (= 1)
    G2_end::Float64         # G₂(a)
    G3_end::Float64         # G₃(a)
    G4_end::Float64         # G₄(a)
    kernel_id::Int          # negative entry id to stay disjoint from B2ProlateWindow
end

function _b4_window_from_entry(e::_SIKernelEntry, P::Int, tol_req::Float64)
    g = _si_kernel_g_leg(e)
    I1 = _leg_int(g; lbnd=-1.0)
    I2 = _leg_int(I1; lbnd=-1.0)
    I3 = _leg_int(I2; lbnd=-1.0)
    I4 = _leg_int(I3; lbnd=-1.0)
    a = 0.5 * (P - 4)
    a2 = a * a
    G1_end = a * _leg_eval(I1, 1.0)
    G2_end = a2 * _leg_eval(I2, 1.0)
    G3_end = (a2 * a) * _leg_eval(I3, 1.0)
    G4_end = (a2 * a2) * _leg_eval(I4, 1.0)
    return B4ProlateWindow(P, tol_req, e.c_s, e.s_star, e.h_over_rc,
                           g, I1, I2, I3, I4, G1_end, G2_end, G3_end, G4_end, -e.id)
end

function B4ProlateWindow(order::Integer, tol_or_shape::Real)
    P = Int(order)
    6 <= P <= 10 || throw(ArgumentError("B4ProlateWindow order must lie in 6..10; got $(order)."))
    v = Float64(tol_or_shape)
    (isfinite(v) && v > 0.0) || throw(ArgumentError("B4ProlateWindow parameter must be finite and positive; got $(tol_or_shape)."))
    P2 = P - 2
    if v < 1.0
        e = _si_select_entry(P2, v)
        return _b4_window_from_entry(e, P, v)
    end
    e = _si_select_entry_by_shape(P2, v)
    return _b4_window_from_entry(e, P, e.tol)
end

function b4_window_for_precision(order::Integer, tol_or_shape::Real, ::Type{T}) where {T<:AbstractFloat}
    P = Int(order)
    w = B4ProlateWindow(P, tol_or_shape)
    window_resolved(w, T) && return w
    entries = _si_kernel_entries_for_order(P - 2)
    for e in entries
        e.c_s >= w.shape || continue
        cand = _b4_window_from_entry(e, P, w.tolerance)
        window_resolved(cand, T) && return cand
    end
    return w
end

# Exact antiderivative G_{4-deriv}(x) of g supported on [-a, a]:
# deriv = 0 -> G₄, 1 -> G₃, 2 -> G₂, 3 -> G₁, 4 -> g.
function _b4_antideriv(w::B4ProlateWindow, x::Float64, deriv::Int)
    a = 0.5 * (w.order - 4)
    x < -a && return 0.0
    if x <= a
        y = clamp(x / a, -1.0, 1.0)
        deriv == 0 && return (a * a) * (a * a) * _leg_eval(w.I4_leg, y)
        deriv == 1 && return (a * a * a) * _leg_eval(w.I3_leg, y)
        deriv == 2 && return (a * a) * _leg_eval(w.I2_leg, y)
        deriv == 3 && return a * _leg_eval(w.I1_leg, y)
        return _leg_eval(w.g_leg, y)
    end
    u = x - a
    deriv == 0 && return w.G4_end + u * (w.G3_end + u * (0.5 * w.G2_end + (u / 6.0) * w.G1_end))
    deriv == 1 && return w.G3_end + u * (w.G2_end + 0.5 * u * w.G1_end)
    deriv == 2 && return w.G2_end + u * w.G1_end
    deriv == 3 && return w.G1_end
    return 0.0
end

"""
    b4_window_eval(w::B4ProlateWindow, t; deriv=0) -> Float64

Exact host evaluation of `φ^(deriv)(t)` (`deriv ∈ 0..4`) at grid offset `t`.
Evaluates at `-abs(t)` using even/odd parity so the tails `|t| -> P/2` suffer
zero floating-point cancellation.
"""
function b4_window_eval(w::B4ProlateWindow, t::Real; deriv::Int=0)
    0 <= deriv <= 4 || throw(ArgumentError("b4_window_eval supports deriv ∈ 0..4; got $(deriv)."))
    tf = Float64(t)
    abs(tf) >= 0.5 * w.order && return 0.0
    s = -abs(tf)
    val = _b4_antideriv(w, s + 2.0, deriv) - 4.0 * _b4_antideriv(w, s + 1.0, deriv) +
          6.0 * _b4_antideriv(w, s, deriv) - 4.0 * _b4_antideriv(w, s - 1.0, deriv) +
          _b4_antideriv(w, s - 2.0, deriv)
    return (tf >= 0.0 && isodd(deriv)) ? -val : val
end

# Analytic Fourier transform φ̂(θ) = sinc(θ/(2π))⁴ · 2a ∫_0^1 g(a y) cos(θ a y) dy.
function _b4_ft_evaluator(w::B4ProlateWindow, nquad::Int)
    a = 0.5 * (w.order - 4)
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
        s2 = s * s
        return (s2 * s2) * ghat
    end
end

prolate_window_transform(w::B4ProlateWindow, theta::Real; nquad::Integer=192) =
    _b4_ft_evaluator(w, Int(nquad))(Float64(theta))

function window_nyquist_attenuation(w::B4ProlateWindow)
    ft = _b4_ft_evaluator(w, 192)
    return (ft(pi) / ft(0.0))^2
end

window_resolved(w::B4ProlateWindow, ::Type{T}) where {T<:AbstractFloat} =
    window_nyquist_attenuation(w) >= min_nyquist_attenuation(T)

function window_deconvolution(w::B4ProlateWindow, K::Integer)
    w.order <= K || throw(ArgumentError("Mesh dimension $(K) is smaller than the window width $(w.order)."))
    ft = _b4_ft_evaluator(w, 192)
    D = Vector{Float64}(undef, K)
    for m in 0:(K - 1)
        phat = ft(2pi * _signed_mode(m, K) / K)
        phat > 0 || throw(ArgumentError("B4 prolate window transform vanishes inside the mesh band."))
        D[m + 1] = 1.0 / (phat * phat)
    end
    return D
end

function window_alias_table(w::B4ProlateWindow, K::Integer, nmax::Integer)
    ft = _b4_ft_evaluator(w, 256)
    U = Matrix{Float64}(undef, 2 * nmax + 1, K)
    for m in 0:(K - 1), n in -nmax:nmax
        U[n + nmax + 1, m + 1] = ft(2pi * (_signed_mode(m, K) + K * n) / K)
    end
    return U
end

# ------------------------------------------------------------------------------
# Device Stencil: Degree-7 Septic Hermite Half-Kernel Table (`NTuple{8,T}`)
# ------------------------------------------------------------------------------

function _build_septic_half_table(w::B4ProlateWindow, ::Type{T}, M::Int) where {T<:AbstractFloat}
    iseven(M) && M >= 2 || throw(ArgumentError("Sub-interval count M must be an even integer >= 2."))
    nbins = (M * w.order) ÷ 2
    h = 1.0 / M
    h2 = h * h
    h3 = h2 * h
    f = Vector{Float64}(undef, nbins + 1)
    df = Vector{Float64}(undef, nbins + 1)
    d2f = Vector{Float64}(undef, nbins + 1)
    d3f = Vector{Float64}(undef, nbins + 1)
    @inbounds for k in 0:nbins
        tk = k * h
        f[k + 1] = b4_window_eval(w, tk; deriv=0)
        df[k + 1] = b4_window_eval(w, tk; deriv=1)
        d2f[k + 1] = b4_window_eval(w, tk; deriv=2)
        d3f[k + 1] = b4_window_eval(w, tk; deriv=3)
    end
    tab = Vector{NTuple{8,T}}(undef, nbins)
    @inbounds for k in 1:nbins
        f0 = f[k]; f1 = f[k + 1]
        d0 = h * df[k]; d1 = h * df[k + 1]
        e0 = h2 * d2f[k]; e1 = h2 * d2f[k + 1]
        g0 = h3 * d3f[k]; g1 = h3 * d3f[k + 1]
        c0 = f0
        c1 = d0
        c2 = 0.5 * e0
        c3 = g0 / 6.0
        r0 = f1 - (c0 + c1 + c2 + c3)
        r1 = d1 - (c1 + 2.0 * c2 + 3.0 * c3)
        r2 = e1 - (2.0 * c2 + 6.0 * c3)
        r3 = g1 - 6.0 * c3
        c4 =  35.0 * r0 - 15.0 * r1 + 2.5 * r2 - r3 / 6.0
        c5 = -84.0 * r0 + 39.0 * r1 - 7.0 * r2 + 0.5 * r3
        c6 =  70.0 * r0 - 34.0 * r1 + 6.5 * r2 - 0.5 * r3
        c7 = -20.0 * r0 + 10.0 * r1 - 2.0 * r2 + r3 / 6.0
        tab[k] = (T(c0), T(c1), T(c2), T(c3), T(c4), T(c5), T(c6), T(c7))
    end
    return tab
end

function device_stencil(w::B4ProlateWindow, ::Type{T}; subintervals::Int=32) where {T<:AbstractFloat}
    htab = _build_septic_half_table(w, T, subintervals)
    dtab = CuArray(htab)
    return ProlatePiecewiseStencil{w.order,T,subintervals,typeof(dtab)}(dtab, Int32(w.kernel_id))
end

function host_piecewise_stencil(w::B4ProlateWindow, ::Type{T}; subintervals::Int=32) where {T<:AbstractFloat}
    htab = _build_septic_half_table(w, T, subintervals)
    return ProlatePiecewiseStencil{w.order,T,subintervals,typeof(htab)}(htab, Int32(w.kernel_id))
end

let (sig, cast, p0, p1) = VERSION >= v"1.12-" ?
        ("ptr addrspace(1) %p", "", "ptr addrspace(1) %p", "ptr addrspace(1) %p1") :
        ("i8 addrspace(1)* %p", "%q0 = bitcast i8 addrspace(1)* %p to <4 x float> addrspace(1)*\n        ", "<4 x float> addrspace(1)* %q0", "<4 x float> addrspace(1)* %p1")
    ir = """
    define [8 x float] @entry($sig) #0 {
        $(cast)%v0 = load <4 x float>, $p0, align 16, !invariant.load !0
        %p1 = getelementptr inbounds <4 x float>, $p0, i64 1
        %v1 = load <4 x float>, $p1, align 16, !invariant.load !0
        %x0 = extractelement <4 x float> %v0, i32 0
        %x1 = extractelement <4 x float> %v0, i32 1
        %x2 = extractelement <4 x float> %v0, i32 2
        %x3 = extractelement <4 x float> %v0, i32 3
        %x4 = extractelement <4 x float> %v1, i32 0
        %x5 = extractelement <4 x float> %v1, i32 1
        %x6 = extractelement <4 x float> %v1, i32 2
        %x7 = extractelement <4 x float> %v1, i32 3
        %r0 = insertvalue [8 x float] undef, float %x0, 0
        %r1 = insertvalue [8 x float] %r0, float %x1, 1
        %r2 = insertvalue [8 x float] %r1, float %x2, 2
        %r3 = insertvalue [8 x float] %r2, float %x3, 3
        %r4 = insertvalue [8 x float] %r3, float %x4, 4
        %r5 = insertvalue [8 x float] %r4, float %x5, 5
        %r6 = insertvalue [8 x float] %r5, float %x6, 6
        %r7 = insertvalue [8 x float] %r6, float %x7, 7
        ret [8 x float] %r7
    }
    attributes #0 = { alwaysinline nounwind readonly }
    !0 = !{}
    """
    @eval @inline _pw_load_bin(tab::CuDeviceVector{NTuple{8,Float32}}, k::Int32) =
        Base.llvmcall(($ir, "entry"), NTuple{8,Float32}, Tuple{Core.LLVMPtr{NTuple{8,Float32},1}}, pointer(tab, k))
end
@inline _pw_load_bin(tab::CuDeviceVector{NTuple{8,T}}, k::Int32) where {T} = @inbounds CUDA.Const(tab)[k]
@inline _pw_load_bin(tab::AbstractVector{NTuple{8,T}}, k::Int32) where {T} = @inbounds tab[k]

@inline function _pw_eval_val(tab::AbstractVector{NTuple{8,T}}, k::Int32, v::T) where {T}
    c = _pw_load_bin(tab, k)
    p = muladd(c[8], v, c[7])
    p = muladd(p, v, c[6])
    p = muladd(p, v, c[5])
    p = muladd(p, v, c[4])
    p = muladd(p, v, c[3])
    p = muladd(p, v, c[2])
    return muladd(p, v, c[1])
end

@inline function _pw_eval_both(tab::AbstractVector{NTuple{8,T}}, k::Int32, v::T, ::Val{M}) where {T,M}
    c = _pw_load_bin(tab, k)
    p = c[8]
    dp = p
    p = muladd(p, v, c[7]); dp = muladd(dp, v, p)
    p = muladd(p, v, c[6]); dp = muladd(dp, v, p)
    p = muladd(p, v, c[5]); dp = muladd(dp, v, p)
    p = muladd(p, v, c[4]); dp = muladd(dp, v, p)
    p = muladd(p, v, c[3]); dp = muladd(dp, v, p)
    p = muladd(p, v, c[2]); dp = muladd(dp, v, p)
    p = muladd(p, v, c[1])
    return p, dp * T(M)
end

@inline function _pw_eval_val_d1_d2(tab::AbstractVector{NTuple{8,T}}, k::Int32, v::T, ::Val{M}) where {T,M}
    c = _pw_load_bin(tab, k)
    p = c[8]
    dp = p
    p = muladd(p, v, c[7])
    d2p = dp; dp = muladd(dp, v, p); p = muladd(p, v, c[6])
    d2p = muladd(d2p, v, dp); dp = muladd(dp, v, p); p = muladd(p, v, c[5])
    d2p = muladd(d2p, v, dp); dp = muladd(dp, v, p); p = muladd(p, v, c[4])
    d2p = muladd(d2p, v, dp); dp = muladd(dp, v, p); p = muladd(p, v, c[3])
    d2p = muladd(d2p, v, dp); dp = muladd(dp, v, p); p = muladd(p, v, c[2])
    d2p = muladd(d2p, v, dp); dp = muladd(dp, v, p); p = muladd(p, v, c[1])
    return p, dp * T(M), (d2p + d2p) * T(M * M)
end

@inline function _pw_eval_val_d1_d2_d3(tab::AbstractVector{NTuple{8,T}}, k::Int32, v::T, ::Val{M}) where {T,M}
    c = _pw_load_bin(tab, k)
    p = c[8]
    dp = p
    p = muladd(p, v, c[7])
    d2p = dp; dp = muladd(dp, v, p); p = muladd(p, v, c[6])
    d3p = d2p; d2p = muladd(d2p, v, dp); dp = muladd(dp, v, p); p = muladd(p, v, c[5])
    d3p = muladd(d3p, v, d2p); d2p = muladd(d2p, v, dp); dp = muladd(dp, v, p); p = muladd(p, v, c[4])
    d3p = muladd(d3p, v, d2p); d2p = muladd(d2p, v, dp); dp = muladd(dp, v, p); p = muladd(p, v, c[3])
    d3p = muladd(d3p, v, d2p); d2p = muladd(d2p, v, dp); dp = muladd(dp, v, p); p = muladd(p, v, c[2])
    d3p = muladd(d3p, v, d2p); d2p = muladd(d2p, v, dp); dp = muladd(dp, v, p); p = muladd(p, v, c[1])
    return p, dp * T(M), (d2p + d2p) * T(M * M), T(6) * d3p * T(M * M * M)
end

@generated _pw_stencil_d3_tau(s::ProlatePiecewiseStencil{P,T,M}, tau::T) where {P,T,M} =
    _gen_pw_stencil_expr(P, M, 3)

@inline function window_stencil_d3(s::ProlatePiecewiseStencil{P,T,M}, u::T) where {P,T<:AbstractFloat,M}
    k0, tau = _prolate_cell(Val(P), u)
    w, dw, d2w, d3w = _pw_stencil_d3_tau(s, tau)
    return k0, w, dw, d2w, d3w
end
