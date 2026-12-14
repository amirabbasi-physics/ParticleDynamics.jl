#   BCC Two-Coset Splits, Inline P=4 SI4 Window & Auto-Selector
# `BccSI4Window`/`BccSI4Stencil`, `BccCoulombSplit` (+ 5-FMA squared-cubic near
# fit), `BccDispersionSplit` (Gaussian & C² prolate), and `select_bcc_grid`.

const DEFAULT_BCC_SI4_COEFFS = (0.36671100225322, -0.0092870629087298, 0.0047363463727301, 0.0040502984581905, 0.0011180515832606)
const BCC_SUPPORTED_N = (16, 20, 24, 27, 30, 32, 36, 40, 48, 64)
const _BCC_B = 8

# --- Inline 5-Constant P=4 C¹ Moment-Exact Window ---

"""
    BccSI4Window{T<:AbstractFloat} <: AbstractWindow

Inline 5-constant `P = 4` `C¹(ℝ)` charge- and dipole-conserving polynomial window
(8 FMAs/axis, zero LUT loads) with exact analytic derivatives `dW/du`.
"""
struct BccSI4Window{T<:AbstractFloat} <: AbstractWindow
    order::Int; c::NTuple{5,T}
    function BccSI4Window{T}(c::NTuple{5,<:Real}=DEFAULT_BCC_SI4_COEFFS) where {T<:AbstractFloat}
        ct = ntuple(i -> T(c[i]), Val(5))
        all(isfinite, ct) || throw(ArgumentError("BccSI4Window coefficients must be finite."))
        return new{T}(4, ct)
    end
end
BccSI4Window(c::NTuple{5,<:Real}=DEFAULT_BCC_SI4_COEFFS) = BccSI4Window{Float64}(c)

struct BccSI4Stencil{T<:AbstractFloat}; c::NTuple{5,T}; end
Base.:(==)(a::BccSI4Stencil{T1}, b::BccSI4Stencil{T2}) where {T1,T2} = (T1 === T2) && (a.c == b.c)
window_order(::BccSI4Window) = 4
window_resolved(::BccSI4Window, ::Type{T}) where {T<:AbstractFloat} = true
device_stencil(w::BccSI4Window, ::Type{T}) where {T<:AbstractFloat} = BccSI4Stencil{T}(ntuple(i -> T(w.c[i]), Val(5)))
@inline _stencil_order(::BccSI4Stencil) = 4
@inline _window_base(::BccSI4Stencil, u::T) where {T} = unsafe_trunc(Int32, floor(u)) - Int32(1)

@inline function _si4_core(c::NTuple{5,T}, t::T) where {T<:AbstractFloat}
    v = c[1]; half = T(0.5)
    x = muladd(T(2), t, -one(T)); r = x * x; omr = one(T) - r; h = omr * omr
    ga = muladd(r, c[4], c[2]); et = muladd(r, c[5], c[3])
    sr = muladd(h, ga, half * muladd(t, t - one(T), v))
    a = muladd(T(-0.75), v, T(0.125)); b = muladd(T(0.25), v, T(-0.125))
    tp = muladd(h, et, muladd(b, r, a)); tr = x * tp
    am = half * (sr + tr); dp = half * (sr - tr)
    return (am, muladd(T(-2), am, one(T) - t + dp), muladd(T(-2), dp, t + am), dp), x, omr, h, ga, et, b, tp
end

"""
    bcc_si4_weights(c::NTuple{5,T}, t::T) -> NTuple{4,T}

Evaluate the 4 `C¹` moment-exact polynomial weights at `t = u - floor(u) ∈ [0, 1]`.
"""
@inline bcc_si4_weights(c::NTuple{5,T}, t::T) where {T<:AbstractFloat} = _si4_core(c, t)[1]

"""
    bcc_si4_stencil(c::NTuple{5,T}, t::T) -> (w::NTuple{4,T}, dw::NTuple{4,T})

Evaluate the 4 weights `w` and exact derivatives `dw = dW/du` at `t ∈ [0, 1]`.
"""
@inline function bcc_si4_stencil(c::NTuple{5,T}, t::T) where {T<:AbstractFloat}
    w, x, omr, h, ga, et, b, tp = _si4_core(c, t)
    hr = T(-2) * omr; rt = T(4) * x
    ds = muladd(rt, muladd(hr, ga, h * c[4]), t - T(0.5))
    dt = muladd(x * rt, b + muladd(hr, et, h * c[5]), T(2) * tp)
    aa = T(0.5) * (ds + dt); dd = T(0.5) * (ds - dt)
    return w, (aa, muladd(T(-2), aa, dd - one(T)), muladd(T(-2), dd, one(T) + aa), dd)
end

@inline _si4_cell(u::T) where {T<:AbstractFloat} = (fl = floor(u); (unsafe_trunc(Int32, fl) - Int32(1), u - fl))
@inline window_weights(s::BccSI4Stencil{T}, u::T) where {T<:AbstractFloat} = ((k0, t) = _si4_cell(u); (k0, bcc_si4_weights(s.c, t)))
@inline window_stencil(s::BccSI4Stencil{T}, u::T) where {T<:AbstractFloat} = ((k0, t) = _si4_cell(u); (w, dw) = bcc_si4_stencil(s.c, t); (k0, w, dw))

"""
    bcc_si4_spectrum(w::BccSI4Window, N::Integer; max_k = 8*N + N÷2) -> (ft, wt)

Compute 1D Fourier transform `ft[k+1] = Ŵ(2π k/N)` and intensity `wt[k+1] = ft[k+1]²`.
"""
function bcc_si4_spectrum(w::BccSI4Window, N::Integer; max_k::Integer=8 * Int(N) + Int(N) ÷ 2)
    N >= 4 || throw(ArgumentError("Mesh dimension N must be >= 4; got $(N)."))
    tq, wq = gauss_legendre(64; a=0.0, b=1.0)
    c64 = ntuple(i -> Float64(w.c[i]), Val(5))
    wv = [bcc_si4_weights(c64, tq[a]) for a in eachindex(tq)]
    nk = Int(max_k) + 1; ft = Vector{Float64}(undef, nk); wt = Vector{Float64}(undef, nk)
    step = 2.0 * pi / Float64(N)
    @inbounds for k in 0:Int(max_k)
        th = k * step; s = 0.0
        for a in eachindex(tq)
            t = tq[a]; ww = wv[a]
            s += wq[a] * (ww[1] * cos(th * (-1.0 - t)) + ww[2] * cos(th * (-t)) +
                          ww[3] * cos(th * (1.0 - t)) + ww[4] * cos(th * (2.0 - t)))
        end
        ft[k + 1] = s; wt[k + 1] = s * s
    end
    return ft, wt
end

function window_deconvolution(w::BccSI4Window, K::Integer)
    Ki = Int(K); ft, _ = bcc_si4_spectrum(w, Ki; max_k=Ki ÷ 2)
    D = Vector{Float64}(undef, Ki)
    @inbounds for m in 0:(Ki - 1)
        ph = ft[abs(_signed_mode(m, Ki)) + 1]
        ph > 0.0 || throw(ArgumentError("BccSI4Window transform vanishes inside mesh band."))
        D[m + 1] = 1.0 / (ph * ph)
    end
    return D
end

function window_alias_table(w::BccSI4Window, K::Integer, nmax::Integer)
    Ki = Int(K); nm = Int(nmax); ft, _ = bcc_si4_spectrum(w, Ki; max_k=Ki * nm + Ki ÷ 2)
    U = Matrix{Float64}(undef, 2 * nm + 1, Ki)
    @inbounds for m in 0:(Ki - 1), n in -nm:nm; U[n + nm + 1, m + 1] = ft[abs(_signed_mode(m, Ki) + Ki * n) + 1]; end
    return U
end

# --- Hankel Integrals, 8×8 SPD Cholesky, Squared-Cubic LM Fit & Madelung ---

@inline _bcc_sinc(x::Float64) = abs(x) < 1e-8 ? (1.0 - x * x / 6.0) : sin(x) / x

function _bcc_hankel_both(x::Float64)
    J = zeros(Float64, _BCC_B); dJ = zeros(Float64, _BCC_B)
    if x < 1e-7
        x2 = x * x; J[1] = 1.0 - x2 / 6.0; J[2] = -x2 / 15.0; dJ[1] = -x / 3.0; dJ[2] = -2.0 * x / 15.0
        return J, dJ
    end
    j0 = _bcc_sinc(x); j1 = (j0 - cos(x)) / x
    jv = zeros(Float64, 2 * _BCC_B); jv[1] = j0; jv[2] = j1
    if x >= 19.0
        a = j0; b = j1
        @inbounds for i in 1:(2 * _BCC_B - 2); c = ((2 * i + 1) / x) * b - a; a = b; b = c; jv[i + 2] = b; end
    else
        a = 0.0; b = 1.0
        @inbounds for i in 45:-1:1
            i < 2 * _BCC_B && (jv[i + 1] = b)
            c = ((2 * i + 1) / x) * b - a; a = b; b = c
            if abs(b) > 1e100
                a *= 1e-100; b *= 1e-100; for q in (i + 1):(2 * _BCC_B); jv[q] *= 1e-100; end
            end
        end
        sc = abs(j0) > abs(j1) ? (j0 / b) : (j1 / a)
        jv[1] = j0; @inbounds for i in 2:(2 * _BCC_B); jv[i] *= sc; end
    end
    @inbounds for k in 0:(_BCC_B - 1)
        sgn = isodd(k) ? -1.0 : 1.0; je = jv[2 * k + 1]; jo = jv[2 * k + 2]
        J[k + 1] = sgn * je; dJ[k + 1] = sgn * ((2 * k / x) * je - jo)
    end
    return J, dJ
end
_bcc_hankel(x::Float64) = _bcc_hankel_both(x)[1]

function _bcc_solve_legendre(A::Matrix{Float64}, order::Int)
    B = _BCC_B; m = B - 1 - order
    origin = zeros(Float64, B); origin[1] = 1.0; origin[2] = -1.0
    Z = zeros(Float64, B, m)
    for j in 1:m; Z[2, j] = -1.0; Z[j + 1 + order, j] = 1.0; end
    if order == 2
        origin[2] -= 3.0 / 7.0; origin[3] = 3.0 / 7.0
        for j in 1:m; p = j + 2; z2 = (3.0 - p * (2 * p + 1)) / 7.0; Z[3, j] = z2; Z[2, j] = -1.0 - z2; end
    end
    H = Z' * (A * Z); F = cholesky(Symmetric(0.5 .* (H .+ H')); check=false)
    issuccess(F) || throw(ArgumentError("BCC force objective matrix is not positive definite."))
    return origin .+ Z * (F \ (-(Z' * (A * origin))))
end

function _bcc_fit_squared_near(tq::Vector{Float64}, wq::Vector{Float64}, M::Matrix{Float64}; c2::Bool=true)
    B = _BCC_B; basis = zeros(Float64, B, 7); lp = Vector{Float64}(undef, 2 * B)
    @inbounds for i in eachindex(tq)
        s = tq[i]; x = s * s; t = 1.0 - x; lp[1] = 1.0; lp[2] = s
        for j in 1:(2 * B - 2); lp[j + 2] = ((2 * j + 1) * s * lp[j + 1] - j * lp[j]) / (j + 1); end
        pw = 1.0
        for n in 0:6
            z = wq[i] * pw * (x - t / (2.0 * (n + 1)))
            for j in 0:(B - 1); basis[j + 1, n + 1] += z * (4 * j + 1) * lp[2 * j + 1]; end
            pw *= t
        end
    end
    function eval_poly(b::NTuple{4,Float64})
        leg = zeros(Float64, B); leg[1] = 1.0; @inbounds for k in 1:B; leg[k] -= basis[k, 1]; end
        d = zeros(Float64, B, 4)
        @inbounds for i in 0:3, j in 0:3
            (i + j == 0) && continue
            bij = b[i + 1] * b[j + 1]; bj2 = 2.0 * b[j + 1]; col = i + j + 1
            for k in 1:B; bv = basis[k, col]; leg[k] -= bij * bv; d[k, i + 1] -= bj2 * bv; end
        end
        return leg, d
    end
    # Exact C²(ℝ) constraint: g(s) = s⁻³ + (b₀² - 1) - P(1 - s²)² satisfies g'(1) = 4 b₀ b₁ - 3 = 0
    # iff b₁ = 3 / (4 b₀), guaranteeing V_s(rc) = V_s'(rc) = V_s''(rc) = 0 with 0 extra FLOPs.
    np = c2 ? 3 : 4
    best = Inf; best_leg = zeros(Float64, B); best_b = (0.0, 0.0, 0.0, 0.0)
    JTJ = zeros(Float64, np, np); step = zeros(Float64, np); dc = zeros(Float64, B, np)
    for sh in (0.0, -0.35, 0.55, -0.48, 1.1)
        b0_init = c2 ? max(0.25, 0.65 + 0.5 * sh) : (0.55 + sh)
        b = c2 ? (b0_init, 0.75 / b0_init, 0.12 + 0.7 * sh, 0.74 - 0.24 * sh) :
                 (b0_init, 1.33 - 0.6 * sh, 0.12 + 0.7 * sh, 0.74 - 0.24 * sh)
        lam = 1e-4
        for _ in 1:85
            leg, d = eval_poly(b); al = M * leg; now = dot(leg, al)
            now < best && (best = now; best_leg = copy(leg); best_b = b)
            if c2
                db1 = -0.75 / (b[1] * b[1])
                @inbounds for k in 1:B; dc[k, 1] = d[k, 1] + db1 * d[k, 2]; dc[k, 2] = d[k, 3]; dc[k, 3] = d[k, 4]; end
            else
                copyto!(dc, d)
            end
            for i in 1:np
                ai = M * view(dc, :, i); step[i] = -dot(al, view(dc, :, i))
                for j in 1:i
                    v = dot(ai, view(dc, :, j)); i == j && (v += lam * max(v, 1e-22))
                    JTJ[i, j] = v; JTJ[j, i] = v
                end
            end
            F = cholesky(Symmetric(JTJ); check=false)
            issuccess(F) || (lam = min(1e10, lam * 6.0); continue)
            dx = F \ step
            if c2
                nb0 = b[1] + dx[1]
                (0.15 <= nb0 <= 2.5) || (lam = min(1e10, lam * 6.0); continue)
                cand = (nb0, 0.75 / nb0, b[3] + dx[2], b[4] + dx[3])
            else
                cand = (b[1] + dx[1], b[2] + dx[2], b[3] + dx[3], b[4] + dx[4])
            end
            u, _ = eval_poly(cand); then = dot(u, M * u)
            if then < now
                b = cand; lam = max(1e-11, lam * 0.35)
                then < best && (best = then; best_leg = u; best_b = cand)
                sum(abs2, dx) < 1e-20 && break
            else
                lam = min(1e10, lam * 6.0)
            end
        end
    end
    return best_leg, best_b
end

"""
    bcc_periodic_regular(box::NTuple{3,Float64}) -> Float64

Exact regular part `lim_{r→0} (G_per(r) - 1/r)` of the periodic tin-foil Coulomb
Green's function (`-2.83729747948549/L` for a cube).
"""
function bcc_periodic_regular(box::NTuple{3,Float64})
    V = box[1] * box[2] * box[3]; alpha = sqrt(pi) / cbrt(V); rs = 0.0; ks = 0.0
    for is_recip in (false, true)
        h = ntuple(d -> is_recip ? (pi / (alpha * box[d])) : (alpha * box[d]), Val(3))
        m = ntuple(d -> ceil(Int, 11.0 / h[d]), Val(3))
        for k in -m[3]:m[3], j in -m[2]:m[2], i in -m[1]:m[1]
            (i == 0 && j == 0 && k == 0) && continue
            t = (i * h[1])^2 + (j * h[2])^2 + (k * h[3])^2; t > 121.0 && continue
            if is_recip; ks += exp(-t) / t; else; st = sqrt(t); rs += _host_erfc(st) / st; end
        end
    end
    return alpha * (rs - 2.0 / sqrt(pi)) + (pi / (alpha * alpha * V)) * (ks - 1.0)
end

function _bcc_legendre_to_cheb(leg::AbstractVector{Float64})
    B = _BCC_B; A = zeros(Float64, B); P = Vector{Float64}(undef, 2 * B)
    @inbounds for i in 0:(B - 1)
        th = pi * (i + 0.5) / B; t = sqrt(0.5 * (1.0 + cos(th))); P[1] = 1.0; P[2] = t
        for j in 1:(2 * B - 2); P[j + 2] = ((2 * j + 1) * t * P[j + 1] - j * P[j]) / (j + 1); end
        s = leg[1]
        for j in 1:(B - 1); s += leg[j + 1] * (P[2 * j + 2] - P[2 * j]) / (t * (4 * j + 1)); end
        for j in 0:(B - 1); A[j + 1] += s * cos(j * th) * (j == 0 ? 0.5 : 1.0) / B; end
    end
    return A, 2.0 .* chebyshev_derivative(A)
end

@inline function _bcc_sq_near_f32(b::NTuple{4,Float64}, rc::Float64)
    x = 1.0 / (rc * rc); inv3 = x / rc; f = sqrt(inv3)
    return (Float32((b[1] + b[2] + b[3] + b[4]) * f), Float32(-(b[2] + 2.0 * b[3] + 3.0 * b[4]) * x * f),
            Float32((b[3] + 3.0 * b[4]) * x * x * f), Float32(-b[4] * x * x * x * f)),
           Float32((b[1] * b[1] - 1.0) * inv3)
end

function _bcc_symmetrize_half!(Gp::Array{Float64,3}, Gm::Array{Float64,3}, mesh::NTuple{3,Int})
    N1, N2, N3 = mesh; H1, H2, H3 = N1 ÷ 2, N2 ÷ 2, N3 ÷ 2
    ev1, ev2, ev3 = iseven(N1), iseven(N2), iseven(N3); P0 = copy(Gp); M0 = copy(Gm)
    @inbounds for ix in (ev1 ? (0, H1) : (0,))
        ny1 = ev1 && (ix == H1)
        for iz in 0:(N3 - 1)
            ny3 = ev3 && (iz == H3); izc = (N3 - iz) % N3
            for iy in 0:(N2 - 1)
                ny2 = ev2 && (iy == H2); iyc = (N2 - iy) % N2
                sw = isodd(Int(ny1) + Int(ny2) + Int(ny3))
                a = P0[ix + 1, iy + 1, iz + 1]; b = M0[ix + 1, iy + 1, iz + 1]
                Gp[ix + 1, iy + 1, iz + 1] = 0.5 * (a + (sw ? M0 : P0)[ix + 1, iyc + 1, izc + 1])
                Gm[ix + 1, iy + 1, iz + 1] = 0.5 * (b + (sw ? P0 : M0)[ix + 1, iyc + 1, izc + 1])
            end
        end
    end
    return Gp, Gm
end

function _bcc_phase_avg_diagonal(Gp::Array{Float64,3}, Gm::Array{Float64,3}, mesh::NTuple{3,Int}, w::BccSI4Window)
    N1, N2, N3 = mesh; H1, H2, H3 = N1 ÷ 2, N2 ÷ 2, N3 ÷ 2
    function axis_eo(Nd::Int, Hd::Int)
        _, wt = bcc_si4_spectrum(w, Nd; max_k=8 * Nd + Hd)
        ev = zeros(Float64, Nd); od = zeros(Float64, Nd)
        @inbounds for x in 0:(Nd - 1)
            ks = x <= Hd ? x : x - Nd
            for i in -8:8; v = wt[abs(ks + Nd * i) + 1]; isodd(i) ? (od[x + 1] += v) : (ev[x + 1] += v); end
        end
        return ev, od
    end
    ev1, od1 = axis_eo(N1, H1); ev2, od2 = axis_eo(N2, H2); ev3, od3 = axis_eo(N3, H3)
    P = copy(Gp); Mi = copy(Gm); _bcc_symmetrize_half!(P, Mi, mesh)
    diag_sum = 0.0; ev1_f = iseven(N1)
    @inbounds for iz in 0:(N3 - 1), iy in 0:(N2 - 1)
        E23 = ev2[iy + 1] * ev3[iz + 1] + od2[iy + 1] * od3[iz + 1]
        O23 = ev2[iy + 1] * od3[iz + 1] + od2[iy + 1] * ev3[iz + 1]
        for ix in 0:H1
            mult = (ix > 0 && (!ev1_f || ix < H1)) ? 2.0 : 1.0
            diag_sum += mult * (P[ix + 1, iy + 1, iz + 1] * (E23 * ev1[ix + 1] + O23 * od1[ix + 1]) +
                                Mi[ix + 1, iy + 1, iz + 1] * (E23 * od1[ix + 1] + O23 * ev1[ix + 1]))
        end
    end
    return diag_sum
end

# Shared parity-decoupled optimal BCC influence & 6-component virial engine (Coulomb & Dispersion).
function _bcc_parity_influence(mesh::NTuple{3,Int}, boxF::NTuple{3,Float64}, C::Float64,
                               w::BccSI4Window, M::Int, virial::Bool, spec_fn, sf_fn)
    N1, N2, N3 = mesh; H1, H2, H3 = N1 ÷ 2, N2 ÷ 2, N3 ÷ 2; D1, D2, D3 = H1 + 1, H2 + 1, H3 + 1
    _, wt1 = bcc_si4_spectrum(w, N1; max_k=M * N1 + H1)
    _, wt2 = bcc_si4_spectrum(w, N2; max_k=M * N2 + H2)
    _, wt3 = bcc_si4_spectrum(w, N3; max_k=M * N3 + H3)
    CoverV = C / (boxF[1] * boxF[2] * boxF[3])
    steps = (2.0 * pi / boxF[1], 2.0 * pi / boxF[2], 2.0 * pi / boxF[3])
    ev1, ev2, ev3 = iseven(N1), iseven(N2), iseven(N3)

    Gp_o = zeros(Float64, D1, D2, D3); Gm_o = zeros(Float64, D1, D2, D3)
    Vp_o = zeros(Float64, 6, virial ? D1 : 0, virial ? D2 : 0, virial ? D3 : 0)
    Vm_o = zeros(Float64, 6, virial ? D1 : 0, virial ? D2 : 0, virial ? D3 : 0)
    Ap = zeros(Float64, 2); Bp = zeros(Float64, 2); Cp = zeros(Float64, 2)
    av = zeros(Float64, 6, 2); cv = zeros(Float64, 6, 2)

    @inbounds for z in 0:H3, y in 0:H2, x in 0:H1
        (x == 0 && y == 0 && z == 0) && continue
        ny1 = ev1 && (x == H1); ny2 = ev2 && (y == H2); ny3 = ev3 && (z == H3)
        fill!(Ap, 0.0); fill!(Bp, 0.0); fill!(Cp, 0.0); virial && (fill!(av, 0.0); fill!(cv, 0.0))
        for k in -M:M, j in -M:M, i in -M:M
            u = x + N1 * i; v = y + N2 * j; widx = z + N3 * k
            q1 = u * steps[1]; q2 = v * steps[2]; q3 = widx * steps[3]
            qq = q1 * q1 + q2 * q2 + q3 * q3; qq == 0.0 && continue
            kr = sqrt(qq); g, gpk = spec_fn(kr, qq); src, dst = sf_fn(kr)
            p = wt1[abs(u) + 1] * wt2[abs(v) + 1] * wt3[abs(widx) + 1]
            br = iseven(i + j + k) ? 1 : 2; wsrc = p * src; wdst = p * dst
            Bp[br] += wsrc; Cp[br] += wdst * qq; Ap[br] += wsrc * dst * qq * g
            if virial
                h = wsrc * dst * (gpk * qq + 2.0 * g); hc = 2.0 * wdst
                qq6 = (q1 * q1, q2 * q2, q3 * q3, q1 * q2, q1 * q3, q2 * q3)
                for c in 1:6; av[c, br] += h * qq6[c]; cv[c, br] += hc * qq6[c]; end
            end
        end
        for br in 1:2
            den = Bp[br] * Cp[br]; den > 1e-30 || continue
            f = CoverV / den; gv = f * Ap[br]
            (br == 1 ? Gp_o : Gm_o)[x + 1, y + 1, z + 1] = gv
            if virial
                r = gv / Cp[br]; Vo = br == 1 ? Vp_o : Vm_o
                for c in 1:3; Vo[c, x + 1, y + 1, z + 1] = gv + f * av[c, br] - r * cv[c, br]; end
                Vo[4, x + 1, y + 1, z + 1] = (ny1 | ny2) ? 0.0 : (f * av[4, br] - r * cv[4, br])
                Vo[5, x + 1, y + 1, z + 1] = (ny1 | ny3) ? 0.0 : (f * av[5, br] - r * cv[5, br])
                Vo[6, x + 1, y + 1, z + 1] = (ny2 | ny3) ? 0.0 : (f * av[6, br] - r * cv[6, br])
            end
        end
    end

    Gp = zeros(Float64, D1, N2, N3); Gm = zeros(Float64, D1, N2, N3)
    Vp = zeros(Float64, 6, virial ? D1 : 0, virial ? N2 : 0, virial ? N3 : 0)
    Vm = zeros(Float64, 6, virial ? D1 : 0, virial ? N2 : 0, virial ? N3 : 0)
    @inbounds for iz in 0:(N3 - 1), iy in 0:(N2 - 1), ix in 0:H1
        ox = ix + 1; oy = min(iy, N2 - iy) + 1; oz = min(iz, N3 - iz) + 1
        Gp[ix + 1, iy + 1, iz + 1] = Gp_o[ox, oy, oz]; Gm[ix + 1, iy + 1, iz + 1] = Gm_o[ox, oy, oz]
        if virial
            sy = iy <= H2 ? 1.0 : -1.0; sz = iz <= H3 ? 1.0 : -1.0
            sg = (1.0, 1.0, 1.0, sy, sz, sy * sz)
            for c in 1:6
                Vp[c, ix + 1, iy + 1, iz + 1] = sg[c] * Vp_o[c, ox, oy, oz]
                Vm[c, ix + 1, iy + 1, iz + 1] = sg[c] * Vm_o[c, ox, oy, oz]
            end
        end
    end
    _bcc_symmetrize_half!(Gp, Gm, mesh)
    if virial
        for c in 1:6
            vp = copy(Vp[c, :, :, :]); vm = copy(Vm[c, :, :, :])
            _bcc_symmetrize_half!(vp, vm, mesh); Vp[c, :, :, :] .= vp; Vm[c, :, :, :] .= vm
        end
    end
    return Gp, Gm, Vp, Vm
end

# --- `BccCoulombSplit` & `make_bcc_coulomb_split` ---

"""
    BccCoulombSplit{T<:AbstractFloat} <: AbstractSplit

Jointly optimized compact Legendre Coulomb split (`C¹` or `C²`) and two-coset
BCC parity-decoupled optimal `(G_+, G_-)` with optional 5-FMA squared-cubic near
representation. System-agnostic default (`water_weight = 0.0`).
"""
struct BccCoulombSplit{T<:AbstractFloat} <: AbstractSplit
    cutoff::Float64; box::NTuple{3,Float64}; mesh::NTuple{3,Int}; order::Int
    window::BccSI4Window{Float64}; leg::NTuple{8,Float64}; A::Vector{Float64}; dA::Vector{Float64}
    far_at_zero::Float64; near_mean::Float64; m2::Float64; mesh_self_offset::Float64; pair_force_rms::Float64
    G_plus::Array{T,3}; G_minus::Array{T,3}
    near_sq_b::Union{Nothing,NTuple{4,Float64}}; near_sq_coeffs::Union{Nothing,NTuple{4,Float32}}; near_sq_const::Float32
    water_weight::Float64; target_water::Float64; roh::Float64; rhh::Float64; alias_order::Int
end

_normalize_bcc_mesh(N::Integer) = (Int(N), Int(N), Int(N))
_normalize_bcc_mesh(N::NTuple{3,<:Integer}) = (Int(N[1]), Int(N[2]), Int(N[3]))

"""
    make_bcc_coulomb_split(box, rc, N; order=1, squared_near=true, ...) -> BccCoulombSplit{T}

Jointly optimize compact Legendre split + parity-decoupled BCC `(G_+, G_-)` for
orthorhombic `box`, cutoff `rc`, and mesh `N`. Point-charge default (`water_weight = 0.0`).
"""
function make_bcc_coulomb_split(box::NTuple{3,<:Real}, rc::Real, N;
                                order::Integer=1, squared_near::Bool=true,
                                squared_rms_ratio::Real=1.35, squared_rms_budget::Real=Inf,
                                water_weight::Real=0.0, target_water::Real=water_weight,
                                roh::Real=0.09572, rhh::Real=0.15139006545273224,
                                window::BccSI4Window=BccSI4Window(), alias_order::Integer=2,
                                T::Type{<:AbstractFloat}=Float64)
    boxF = ntuple(d -> Float64(box[d]), Val(3)); rcF = Float64(rc); mesh = _normalize_bcc_mesh(N)
    ord = Int(order); M = Int(alias_order); ww = Float64(water_weight); tw = Float64(target_water); rohF = Float64(roh); rhhF = Float64(rhh)
    all(k -> 4 <= k <= 128, mesh) || throw(ArgumentError("BCC mesh dimensions must lie in 4..128; got $(mesh)."))
    (rcF > 0.0 && 2.0 * rcF < minimum(boxF)) || throw(ArgumentError("BCC cutoff rc=$(rcF) must satisfy 0 < 2*rc < min(box)."))
    ord in (1, 2) || throw(ArgumentError("BCC split continuity order must be 1 or 2; got $(ord)."))
    (0.0 <= ww <= 1.0 && 0.0 <= tw <= 1.0) || throw(ArgumentError("water_weight/target_water must lie in [0, 1]."))
    0 <= M <= 4 || throw(ArgumentError("alias_order must lie in 0..4; got $(M)."))
    w64 = BccSI4Window{Float64}(ntuple(i -> Float64(window.c[i]), Val(5)))
    N1, N2, N3 = mesh; H1, H2, H3 = N1 ÷ 2, N2 ÷ 2, N3 ÷ 2; D1, D2, D3 = H1 + 1, H2 + 1, H3 + 1
    _, wt1 = bcc_si4_spectrum(w64, N1; max_k=M * N1 + H1); _, wt2 = bcc_si4_spectrum(w64, N2; max_k=M * N2 + H2); _, wt3 = bcc_si4_spectrum(w64, N3; max_k=M * N3 + H3)
    V = boxF[1] * boxF[2] * boxF[3]; gf = 4.0 * pi / V; steps = (2.0 * pi / boxF[1], 2.0 * pi / boxF[2], 2.0 * pi / boxF[3])
    use_sf = (ww > 0.0) || (tw > 0.0); ev1, ev2, ev3 = iseven(N1), iseven(N2), iseven(N3)

    B = _BCC_B; obj = zeros(Float64, B, B)
    mode_c = zeros(Float64, B, 2, D1, D2, D3); mode_n = zeros(Float64, 2, D1, D2, D3)
    c1 = zeros(Float64, B); c2 = zeros(Float64, B)
    @inbounds for z in 0:H3, y in 0:H2, x in 0:H1
        mult = ((x > 0 && (!ev1 || x < H1)) ? 2.0 : 1.0) * ((y > 0 && (!ev2 || y < H2)) ? 2.0 : 1.0) * ((z > 0 && (!ev3 || z < H3)) ? 2.0 : 1.0)
        s1 = 0.0; s2 = 0.0; d1 = 0.0; d2 = 0.0; fill!(c1, 0.0); fill!(c2, 0.0)
        for k in -M:M, j in -M:M, i in -M:M
            u = x + N1 * i; v = y + N2 * j; widx = z + N3 * k
            k2 = (u * steps[1])^2 + (v * steps[2])^2 + (widx * steps[3])^2; k2 == 0.0 && continue
            kr = sqrt(k2)
            swc = use_sf ? (1.0 - (4.0 / 3.0) * _bcc_sinc(kr * rohF) + (1.0 / 3.0) * _bcc_sinc(kr * rhhF)) : 1.0
            src = use_sf ? ((1.0 - ww) + ww * swc) : 1.0; dst = use_sf ? ((1.0 - tw) + tw * swc) : 1.0
            p = wt1[abs(u) + 1] * wt2[abs(v) + 1] * wt3[abs(widx) + 1]
            J = _bcc_hankel(kr * rcF); fac = gf / k2; for d in 1:B; J[d] *= fac; end
            sc_o = mult * src * dst * k2
            for r in 1:B; Jr = sc_o * J[r]; for c in 1:r; obj[r, c] += Jr * J[c]; end; end
            pk2 = p * src * dst * k2
            if iseven(i + j + k)
                s1 += p * src; d1 += p * dst * k2; for d in 1:B; c1[d] += pk2 * J[d]; end
            else
                s2 += p * src; d2 += p * dst * k2; for d in 1:B; c2[d] += pk2 * J[d]; end
            end
        end
        for d in 1:B; mode_c[d, 1, x + 1, y + 1, z + 1] = c1[d]; mode_c[d, 2, x + 1, y + 1, z + 1] = c2[d]; end
        if (x != 0) || (y != 0) || (z != 0)
            for (br, dv, cv) in ((1, s1 * d1, c1), (2, s2 * d2, c2))
                if dv > 1e-24
                    nv = 1.0 / dv; mode_n[br, x + 1, y + 1, z + 1] = nv; sc = -mult * nv
                    for r in 1:B; cr = sc * cv[r]; for c in 1:r; obj[r, c] += cr * cv[c]; end; end
                end
            end
        end
    end
    @inbounds for r in 1:B, c in (r + 1):B; obj[r, c] = obj[c, r]; end

    leg = _bcc_solve_legendre(obj, ord); ref_rms = sqrt(max(0.0, dot(leg, obj * leg)))
    sq_b = nothing; sq_coeffs = nothing; sq_const = 0.0f0
    tq, wq = gauss_legendre(64; a=0.0, b=1.0)
    if squared_near
        tleg, tb = _bcc_fit_squared_near(tq, wq, obj; c2=true); fit_rms = sqrt(max(0.0, dot(tleg, obj * tleg)))
        if (fit_rms > 0.0) && (fit_rms <= Float64(squared_rms_ratio) * ref_rms) &&
           (isinf(squared_rms_budget) || (ref_rms <= squared_rms_budget && fit_rms <= squared_rms_budget))
            leg = tleg; sq_b = tb; sq_coeffs, sq_const = _bcc_sq_near_f32(tb, rcF)
        end
    end
    pair_rms = sqrt(max(0.0, dot(leg, obj * leg)))
    A, dA = _bcc_legendre_to_cheb(leg); far0 = (2.0 / rcF) * chebyshev_eval(A, -1.0)

    Gp64 = zeros(Float64, D1, N2, N3); Gm64 = zeros(Float64, D1, N2, N3)
    @inbounds for iz in 0:(N3 - 1), iy in 0:(N2 - 1), ix in 0:H1
        ox = ix + 1; oy = min(iy, N2 - iy) + 1; oz = min(iz, N3 - iz) + 1; sp1 = 0.0; sp2 = 0.0
        for d in 1:B; sp1 += mode_c[d, 1, ox, oy, oz] * leg[d]; sp2 += mode_c[d, 2, ox, oy, oz] * leg[d]; end
        Gp64[ix + 1, iy + 1, iz + 1] = sp1 * mode_n[1, ox, oy, oz]
        Gm64[ix + 1, iy + 1, iz + 1] = sp2 * mode_n[2, ox, oy, oz]
    end
    _bcc_symmetrize_half!(Gp64, Gm64, mesh)
    diag_avg = _bcc_phase_avg_diagonal(Gp64, Gm64, mesh, w64)
    nm_int = sum(wq[i] * (tq[i] - 2.0 * tq[i]^2 * chebyshev_eval(A, 2.0 * tq[i]^2 - 1.0)) for i in eachindex(tq))
    near_mean = gf * rcF * rcF * nm_int
    self_off = 0.5 * (far0 + bcc_periodic_regular(boxF) + near_mean - diag_avg)
    return BccCoulombSplit{T}(
        rcF, boxF, mesh, ord, w64, ntuple(i -> leg[i], Val(8)), A, dA, far0, near_mean, 2.0 * nm_int,
        self_off, pair_rms, T.(Gp64), T.(Gm64), sq_b, sq_coeffs, sq_const, ww, tw, rohF, rhhF, M)
end

"""
    bcc_squared_near_params(split) -> Union{Nothing, Tuple{NTuple{4,Float32}, Float32, Float32}}

Return `(near_sq_coeffs, near_sq_const, rc2)` for the 5-FMA squared-cubic near-Coulomb
force evaluator (`ir*ir2 + c0 - P₃(r²)²`) when enabled on `split`, else `nothing`.
"""
@inline bcc_squared_near_params(sp::BccCoulombSplit) =
    sp.near_sq_coeffs === nothing ? nothing : (sp.near_sq_coeffs, sp.near_sq_const, Float32(sp.cutoff * sp.cutoff))
@inline bcc_squared_near_params(::AbstractSplit) = nothing

self_coefficient(sp::BccCoulombSplit) = sp.far_at_zero - 2.0 * sp.mesh_self_offset
cutoff_energy(::BccCoulombSplit, ::Real) = 0.0
background_coefficient(sp::BccCoulombSplit) = pi * sp.cutoff * sp.cutoff * sp.m2
function long_range_correction(sp::BccCoulombSplit, s::Float64)
    rc = sp.cutoff; u = 2.0 * clamp(s / (rc * rc), 0.0, 1.0) - 1.0
    return (2.0 / rc) * chebyshev_eval(sp.A, u), -(4.0 / (rc * rc * rc)) * chebyshev_eval(sp.dA, u)
end

struct BccPairKernel{T<:AbstractFloat}
    inv_rc2::T; scale_e::T; scale_f::T; A::NTuple{8,T}; dA::NTuple{7,T}
end
device_pair_kernel(sp::BccCoulombSplit, ::Type{T}) where {T<:AbstractFloat} =
    BccPairKernel{T}(T(1.0 / sp.cutoff^2), T(2.0 / sp.cutoff), T(4.0 / sp.cutoff^3),
                     ntuple(i -> T(sp.A[i]), Val(8)), ntuple(i -> T(sp.dA[i]), Val(7)))
@inline function pair_kernel(k::BccPairKernel{T}, r::T, invr::T) where {T}
    x = (r * r) * k.inv_rc2; x >= one(T) && return zero(T), zero(T)
    u = x + x - one(T)
    return invr - k.scale_e * clenshaw(k.A, u), invr * invr * invr + k.scale_f * clenshaw(k.dA, u)
end

function bcc_coulomb_influence(sp::BccCoulombSplit, box::NTuple{3,<:Real}, C::Real; virial::Bool=true)
    boxF = ntuple(d -> Float64(box[d]), Val(3)); CF = Float64(C); rc = sp.cutoff; leg = sp.leg
    use_sf = (sp.water_weight > 0.0) || (sp.target_water > 0.0)
    spec_fn = (kr, qq) -> begin
        J, dJ = _bcc_hankel_both(kr * rc); ch = 0.0; dch = 0.0
        @inbounds for d in 1:_BCC_B; ch += leg[d] * J[d]; dch += leg[d] * dJ[d]; end
        (4.0 * pi * ch / qq, 4.0 * pi * (kr * rc * dch - 2.0 * ch) / (qq * qq))
    end
    sf_fn = kr -> begin
        use_sf || return (1.0, 1.0)
        swc = 1.0 - (4.0 / 3.0) * _bcc_sinc(kr * sp.roh) + (1.0 / 3.0) * _bcc_sinc(kr * sp.rhh)
        ((1.0 - sp.water_weight) + sp.water_weight * swc, (1.0 - sp.target_water) + sp.target_water * swc)
    end
    Gp, Gm, Vp, Vm = _bcc_parity_influence(sp.mesh, boxF, CF, sp.window, sp.alias_order, virial, spec_fn, sf_fn)
    invC = CF != 0.0 ? (1.0 / CF) : 0.0
    diag_avg = _bcc_phase_avg_diagonal(Gp .* invC, Gm .* invC, sp.mesh, sp.window)
    near_mean = (2.0 * pi * rc * rc / (boxF[1] * boxF[2] * boxF[3])) * sp.m2
    return Gp, Gm, Vp, Vm, 0.5 * (sp.far_at_zero + bcc_periodic_regular(boxF) + near_mean - diag_avg)
end

# --- `BccDispersionSplit` & `make_bcc_dispersion_split` ---

"""
    BccDispersionSplit{T<:AbstractFloat,SP<:AbstractDispersionSplit} <: AbstractDispersionSplit

Two-coset BCC lattice `1/r⁶` dispersion split wrapping Gaussian or compact `C²` splits.
"""
struct BccDispersionSplit{T<:AbstractFloat,SP<:AbstractDispersionSplit} <: AbstractDispersionSplit
    cutoff::Float64; box::NTuple{3,Float64}; mesh::NTuple{3,Int}; base::SP; window::BccSI4Window{Float64}
    G_plus::Array{T,3}; G_minus::Array{T,3}
    ideal_diag::Float64; mesh_diag::Float64; self_coef::Float64; zero_mode_coef::Float64; alias_order::Int
end

_bcc_disp_spectral_host(sp::GaussianDispersionSplit, k::Float64) = _phi6_hat_gauss_host(k, sp.beta)
function _bcc_disp_spectral_host(sp::AnyProlateDispersionSplit, k::Float64)
    g0, gpk0 = _phi6_hat_gauss_host(k, sp.beta_ref); dg = 0.0; dgpk = 0.0
    @inbounds for q in eachindex(sp.rq)
        r = sp.rq[q]; w = sp.w_dphi[q]; kr = k * r
        if kr < 1e-3
            kr2 = kr * kr; dg += w * (1.0 - kr2 / 6.0 + kr2 * kr2 / 120.0); dgpk -= w * (r * r) * (1.0 / 3.0 - kr2 / 30.0)
        else
            sn, cs = sincos(kr); dg += w * (sn / kr); dgpk += w * (r * r) * (kr * cs - sn) / (kr * kr * kr)
        end
    end
    return g0 + dg, gpk0 + dgpk
end

function _bcc_disp_ideal_diag(sp::AbstractDispersionSplit, boxF::NTuple{3,Float64})
    V = boxF[1] * boxF[2] * boxF[3]
    kcut = sp isa GaussianDispersionSplit ? (14.0 * sp.beta) : max(14.0 * sp.beta_ref, 4.0 * sp.shape / sp.cutoff)
    steps = (2.0 * pi / boxF[1], 2.0 * pi / boxF[2], 2.0 * pi / boxF[3])
    mmax = ntuple(d -> min(64, ceil(Int, kcut / steps[d]) + 1), Val(3)); kcut2 = kcut * kcut; ideal = 0.0
    @inbounds for mz in -mmax[3]:mmax[3], my in -mmax[2]:mmax[2], mx in -mmax[1]:mmax[1]
        (mx == 0 && my == 0 && mz == 0) && continue
        k2 = (mx * steps[1])^2 + (my * steps[2])^2 + (mz * steps[3])^2; k2 > kcut2 && continue
        ideal -= _bcc_disp_spectral_host(sp, sqrt(k2))[1] / V
    end
    return ideal
end

function bcc_dispersion_influence(base::AbstractDispersionSplit, mesh::NTuple{3,Int},
                                  box::NTuple{3,<:Real}, window::BccSI4Window;
                                  alias_order::Integer=2, virial::Bool=true)
    boxF = ntuple(d -> Float64(box[d]), Val(3)); w64 = BccSI4Window{Float64}(ntuple(i -> Float64(window.c[i]), Val(5)))
    Gp, Gm, Vp, Vm = _bcc_parity_influence(mesh, boxF, -1.0, w64, Int(alias_order), virial,
                                           (kr, _) -> _bcc_disp_spectral_host(base, kr), _ -> (1.0, 1.0))
    ideal = _bcc_disp_ideal_diag(base, boxF); mdiag = _bcc_phase_avg_diagonal(Gp, Gm, mesh, w64)
    return Gp, Gm, Vp, Vm, ideal, mdiag, dispersion_self_coefficient(base) + (ideal - mdiag)
end

"""
    make_bcc_dispersion_split(box, rc, N; beta=nothing, base_split=nothing, tol=1e-4, ...)

Design parity-decoupled optimal `(G_+, G_-)` and exact self/zero-mode terms for `1/r⁶` dispersion.
"""
function make_bcc_dispersion_split(box::NTuple{3,<:Real}, rc::Real, N;
                                   beta::Union{Nothing,Real}=nothing,
                                   base_split::Union{Nothing,AbstractDispersionSplit}=nothing,
                                   tol::Real=1e-4, window::BccSI4Window=BccSI4Window(),
                                   alias_order::Integer=2, T::Type{<:AbstractFloat}=Float64)
    boxF = ntuple(d -> Float64(box[d]), Val(3)); rcF = Float64(rc); mesh = _normalize_bcc_mesh(N)
    all(k -> 4 <= k <= 128, mesh) || throw(ArgumentError("BCC dispersion mesh must lie in 4..128; got $(mesh)."))
    (rcF > 0.0 && 2.0 * rcF < minimum(boxF)) || throw(ArgumentError("BCC dispersion cutoff must satisfy 0 < 2*rc < min(box)."))
    base = base_split !== nothing ? base_split :
           GaussianDispersionSplit(beta === nothing ? dispersion_beta_from_tolerance(rcF, tol) : Float64(beta))
    w64 = BccSI4Window{Float64}(ntuple(i -> Float64(window.c[i]), Val(5)))
    Gp, Gm, _, _, ideal, mdiag, sc = bcc_dispersion_influence(base, mesh, boxF, w64; alias_order=Int(alias_order), virial=false)
    return BccDispersionSplit{T,typeof(base)}(
        rcF, boxF, mesh, base, w64, T.(Gp), T.(Gm), ideal, mdiag, sc, dispersion_zero_mode_coefficient(base), Int(alias_order))
end

dispersion_self_coefficient(sp::BccDispersionSplit) = sp.self_coef
dispersion_zero_mode_coefficient(sp::BccDispersionSplit) = sp.zero_mode_coef
dispersion_cutoff_energy(sp::BccDispersionSplit, rc::Real) = dispersion_cutoff_energy(sp.base, rc)
dispersion_long_range_correction(sp::BccDispersionSplit, s::Float64) = dispersion_long_range_correction(sp.base, s)

# --- System-Agnostic Work-Model Auto-Selector `select_bcc_grid` ---

@inline _bcc_has_custom_fft(m::NTuple{3,Int}) = (m[1] == m[2] == m[3]) && (m[1] in (16, 24, 32, 40, 48))
function _bcc_nearest_candidate(target::Float64, cands::Tuple)
    for c in cands; Int(c) >= ceil(Int, target - 1e-9) && return Int(c); end
    return Int(cands[end])
end
function _bcc_work_cost(mesh::NTuple{3,Int}, Nat::Int, V::Float64, rc::Float64, skin::Float64, f_lj::Float64, sq::Bool)
    direct = Float64(Nat) * (Float64(Nat) / V) * (4.0 * pi / 3.0) * (rc + skin)^3 * ((sq ? 0.85 : 1.0) + 0.15 * f_lj)
    M = Float64(mesh[1]) * Float64(mesh[2]) * Float64(mesh[3])
    return direct + 6.0 * (_bcc_has_custom_fft(mesh) ? 1.0 : 2.2) * M * log2(max(M, 2.0)) + 48.0 * Float64(Nat)
end

"""
    select_bcc_grid(box, N_atoms, tol; rc_max=nothing, ...) -> NamedTuple

System- and unit-agnostic work-model auto-selector choosing `(mesh, N, rc, split,
rel_rms, work)` for any orthorhombic `box` over `N ∈ {16,20,24,27,30,32,36,40,48,64}`.
"""
function select_bcc_grid(box::NTuple{3,<:Real}, N_atoms::Integer, tol::Real;
                         rc_max::Union{Nothing,Real}=nothing, skin::Real=0.0, f_lj::Real=1.0,
                         candidates::Tuple=BCC_SUPPORTED_N, order::Integer=1, squared_near::Bool=true,
                         window::BccSI4Window=BccSI4Window(), water_weight::Real=0.0,
                         roh::Real=0.09572, rhh::Real=0.15139006545273224)
    boxF = ntuple(d -> Float64(box[d]), Val(3)); Nat = Int(N_atoms); tolF = Float64(tol)
    Nat > 0 || throw(ArgumentError("N_atoms must be positive."))
    (isfinite(tolF) && tolF > 0.0) || throw(ArgumentError("tol must be finite and positive."))
    Lmin = minimum(boxF); Lmax = maximum(boxF)
    rc_lim = rc_max === nothing ? (0.48 * Lmin) : min(Float64(rc_max), 0.49 * Lmin)
    rc_lim > 0.0 || throw(ArgumentError("rc_max must be positive."))
    V = boxF[1] * boxF[2] * boxF[3]; a_mean = cbrt(V / Float64(Nat)); a2 = a_mean * a_mean
    cands = Tuple(sort(collect(Int.(candidates)))); aspect = Lmax / Lmin
    mesh_cands = NTuple{3,Int}[]
    if aspect <= 1.45
        for n in cands; push!(mesh_cands, (n, n, n)); end
    else
        for n_max in cands
            m = ntuple(d -> _bcc_nearest_candidate(boxF[d] / (Lmax / Float64(n_max)), cands), Val(3))
            m in mesh_cands || push!(mesh_cands, m)
        end
    end
    eval_cand(mesh, rc) = begin
        sp = make_bcc_coulomb_split(boxF, rc, mesh; order=Int(order), squared_near, window,
                                    water_weight=Float64(water_weight), roh=Float64(roh), rhh=Float64(rhh))
        (mesh=mesh, N=maximum(mesh), rc=rc, split=sp, rel_rms=sp.pair_force_rms * a2,
         work=_bcc_work_cost(mesh, Nat, V, rc, Float64(skin), Float64(f_lj), sp.near_sq_coeffs !== nothing))
    end
    best = nothing; fallback = nothing
    for mesh in mesh_cands
        hmax = max(boxF[1] / mesh[1], boxF[2] / mesh[2], boxF[3] / mesh[3])
        rc0 = max(2.25 * hmax, 0.5 * a_mean); rc0 >= rc_lim && continue
        for mult in (1.0, 1.12, 1.25, 1.40, 1.60)
            rc = min(rc_lim, rc0 * mult); 2.0 * rc < Lmin || continue
            best !== nothing && _bcc_work_cost(mesh, Nat, V, rc, Float64(skin), Float64(f_lj), true) >= best.work && break
            cand = eval_cand(mesh, rc)
            (fallback === nothing || cand.rel_rms < fallback.rel_rms) && (fallback = cand)
            if cand.rel_rms <= tolF; (best === nothing || cand.work < best.work) && (best = cand); break; end
            rc >= rc_lim && break
        end
    end
    best !== nothing && return best
    fallback !== nothing && return fallback
    n_hi = cands[end]
    return eval_cand(aspect <= 1.45 ? (n_hi, n_hi, n_hi) : ntuple(d -> _bcc_nearest_candidate(boxF[d] / (Lmax / n_hi), cands), Val(3)), rc_lim)
end
