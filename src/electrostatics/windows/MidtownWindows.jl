# ==============================================================================
#   Midtown Splines: Separable `QuadS` & Non-Separable `CubeS` (32 / 56 / 88)
# ==============================================================================
# Inspired by Predescu, Bergdorf & Shaw, J. Chem. Phys. 153, 224117 (2020):
#   1. `MidtownQuadSWindow` (order ∈ {4, 6}, C¹/C²): Parseval-exact HE-optimal 1D spline -> `ProlatePiecewiseStencil`.
#   2. `MidtownCubeSWindow` (nodes ∈ {32, 56, 88}, C⁰/C¹/C², AD & IK): exact O_h L₂-ball Tucker 1D-polynomial splines.
# --- 1. Exact 1D Even C^k Basis, Symbolic Moments, Analytic FT & Parseval Grams ---
function _mt_poly_ft_moments(theta::Float64, D::Int)
    I = Vector{ComplexF64}(undef, D + 1)
    if abs(theta) < 0.25
        @inbounds for d in 0:D
            acc = zero(ComplexF64); term = one(ComplexF64)
            for m in 0:26; acc += term / (d + m + 1); term *= (im * theta) / (m + 1); abs(term) < 1e-17 && break; end
            I[d + 1] = acc
        end
    else
        it = im * theta; e = cis(theta); @inbounds I[1] = (e - 1.0) / it
        @inbounds for d in 1:D; I[d + 1] = (e - d * I[d]) / it; end
    end
    return I
end
function _mt_poly_ft(C::Matrix{Float64}, theta::Float64)
    L, np = size(C); Im = _mt_poly_ft_moments(theta, np - 1); acc = 0.0
    @inbounds for p in 1:L; s = zero(ComplexF64); for d in 1:np; s += C[p, d] * Im[d]; end; acc += real(cis(theta * (p - 1)) * s); end
    return 2.0 * acc
end
function _mt_poly_eval_derivs(C::Matrix{Float64}, x::Float64)
    ax = abs(x); L, np = size(C); ax >= L && return 0.0, 0.0, 0.0
    p = min(L, floor(Int, ax) + 1); s = ax - (p - 1); @inbounds v = C[p, np]; d1 = 0.0; d2 = 0.0
    @inbounds for k in (np - 1):-1:1; d2 = muladd(d2, s, d1); d1 = muladd(d1, s, v); v = muladd(v, s, C[p, k]); end
    return v, (x >= 0.0 ? d1 : -d1), 2.0 * d2
end
@inline _mt_poly_eval(C::Matrix{Float64}, x::Float64) = ((v, d1, _) = _mt_poly_eval_derivs(C, x); (v, d1))
function _mt_build_1d_basis(L::Int, D::Int, ck::Int)
    nvar = L * (D + 1); rows = Vector{Vector{Float64}}(); idx(p, d) = (p - 1) * (D + 1) + d + 1
    dc(k, o, a1::Bool) = (o > k || (!a1 && k != o)) ? 0.0 : prod((k - o + 1):k; init=1.0)
    for o in 1:2:ck; r = zeros(nvar); for k in 0:D; r[idx(1, k)] = dc(k, o, false); end; push!(rows, r); end
    for p in 1:(L - 1), o in 0:ck; r = zeros(nvar); for k in 0:D; r[idx(p, k)] += dc(k, o, true); r[idx(p + 1, k)] -= dc(k, o, false); end; push!(rows, r); end
    for o in 0:ck; r = zeros(nvar); for k in 0:D; r[idx(L, k)] = dc(k, o, true); end; push!(rows, r); end
    F = svd(reduce(vcat, transpose.(rows)); full=true); N = F.Vt[(count(>(1e-12 * F.S[1]), F.S) + 1):end, :]'
    return [Matrix(reshape(N[:, j], D + 1, L)') for j in 1:size(N, 2)]
end

function _mt_1d_moment_poly(C::Matrix{Float64}, a::Int, deg_out::Int)
    xq, wq = gauss_legendre(deg_out + 2; a=-0.5, b=0.5); L = size(C, 1); coeffs = zeros(deg_out + 1)
    @inbounds for (qi, u) in enumerate(xq)
        val = sum(_mt_poly_eval(C, 0.5 * m2 - u)[1] * (0.5 * m2 - u)^a for m2 in (-(2L - 1)):2:(2L - 1))
        t = 2.0 * u; p0 = 1.0; p1 = t
        for k in 0:deg_out
            pk = k == 0 ? p0 : (k == 1 ? p1 : ((2k - 1) * t * p1 - (k - 1) * p0) / k)
            k >= 2 && (p0 = p1; p1 = pk); coeffs[k + 1] += wq[qi] * val * pk * sqrt(2k + 1.0)
        end
    end
    return coeffs
end

function _mt_shift_grams(f1d::Vector{Matrix{Float64}})
    nf = length(f1d); Lmax, np = size(f1d[1]); mmax = 2 * Lmax - 1
    xq, wq = gauss_legendre(np + 1; a=0.0, b=1.0)
    R0 = [zeros(nf, nf) for _ in 0:mmax]; R1 = [zeros(nf, nf) for _ in 0:mmax]
    vi = Vector{Tuple{Float64,Float64}}(undef, nf); vj = Vector{Tuple{Float64,Float64}}(undef, nf)
    @inbounds for m in 0:mmax
        for k in (-Lmax):(Lmax - 1), (qi, s) in enumerate(xq)
            x = k + s; xm = x + m; w = wq[qi]
            for i in 1:nf; vi[i] = _mt_poly_eval(f1d[i], x); vj[i] = _mt_poly_eval(f1d[i], xm); end
            for i in 1:nf, j in i:nf; R0[m + 1][i, j] += w * vi[i][1] * vj[j][1]; R1[m + 1][i, j] += w * vi[i][2] * vj[j][2]; end
        end
        for i in 1:nf, j in 1:(i - 1); R0[m + 1][i, j] = R0[m + 1][j, i]; R1[m + 1][i, j] = R1[m + 1][j, i]; end
    end
    return R0, R1, mmax
end

function _mt_eval_S0_S1(R0, R1, mmax::Int, th::Float64)
    S0 = copy(R0[1]); S1 = copy(R1[1])
    for m in 1:mmax; c2 = 2.0 * cos(m * th); S0 .+= c2 .* R0[m + 1]; S1 .+= c2 .* R1[m + 1]; end
    return S0, S1
end

function _mt_irls_solve(w0_vs, Q_mains, Q_tails, g_wts, nfree::Int)
    z = zeros(nfree); nfree == 0 && return z; m = nfree + 1
    for _ in 1:30
        Qtot = zeros(m, m); vc = vcat(1.0, z)
        for i in eachindex(g_wts)
            w0v = max(abs(dot(w0_vs[i], vc)), 0.04)
            Qtot .+= (g_wts[i] / (w0v * w0v)) .* Q_mains[i]
            Q_tails !== nothing && (Qtot .+= Q_tails[i])
        end
        Qzz = Symmetric(Qtot[2:end, 2:end]); reg = 1e-13 * max(maximum(diag(Qzz)), 1e-30)
        znew = (Matrix(Qzz) + reg * I) \ (-Qtot[2:end, 1])
        dz = norm(znew - z)
        z = 0.5 .* z .+ 0.5 .* znew
        dz < 1e-12 && break
    end
    return z
end

# --- 2. Separable `MidtownQuadSWindow <: AbstractWindow` (order 4 or 6) ---

"""
    MidtownQuadSWindow(order; continuity=:c2, alpha_h=0.35, moment_order=nothing, degree=:cubic)

Separable 1D Midtown quadrature spline (`order ∈ {4, 6}`, `continuity ∈ {:c1, :c2}`) minimizing the
Parseval infinite-alias HE AD force error on `[-P/2, P/2]`. Lowers to `ProlatePiecewiseStencil`.
"""
struct MidtownQuadSWindow <: AbstractWindow
    order::Int; continuity::Symbol; moment_order::Int; alpha_h::Float64; poly_degree::Int
    pieces::Matrix{Float64}; degree::Symbol; kernel_id::Int32
end
const _QUADS_CACHE = Dict{Tuple{Int,Symbol,Int,Int},Matrix{Float64}}()

function _solve_quads(P::Int, ck::Int, D::Int, mom_order::Int, alpha_h::Float64)
    bs = _mt_build_1d_basis(P ÷ 2, D, ck); nb = length(bs)
    m1d = [_mt_1d_moment_poly(bs[f], a, D + a) for f in 1:nb, a in 0:(mom_order - 1)]
    rows = Vector{Vector{Float64}}(); rhs = Float64[]
    for a in 0:(mom_order - 1), k in (a & 1):2:(D + a)
        if iseven(a) && k == 0
            a == 0 && (push!(rows, [m1d[f, 1][1] for f in 1:nb]); push!(rhs, 1.0)); continue
        end
        row = [m1d[f, a + 1][k + 1] for f in 1:nb]; norm(row) > 1e-14 && (push!(rows, row); push!(rhs, 0.0))
    end
    A_c = reduce(vcat, transpose.(rows))
    F = svd(A_c; full=true); r_c = count(>(1e-11 * F.S[1]), F.S)
    proj_c(v) = F.V[:, 1:r_c] * ((F.U[:, 1:r_c]' * v) ./ F.S[1:r_c])
    c0 = proj_c(rhs); Npoly = F.V[:, (r_c + 1):end]
    th_q, wt_q = gauss_legendre(40; a=0.0, b=Float64(pi))
    V = hcat(c0, Npoly); nq = length(th_q); mdim = size(V, 2)
    w0_vs = Vector{Vector{Float64}}(undef, nq); Qm = Vector{Matrix{Float64}}(undef, nq); gw = Vector{Float64}(undef, nq)
    for (qi, th) in enumerate(th_q)
        w0_vs[qi] = V' * [_mt_poly_ft(bs[f], th) for f in 1:nb]
        # Manifestly PSD direct alias sum (eliminates O(1) - O(1) cancellation in Parseval Gram subtraction)
        Q = zeros(mdim, mdim)
        for m in -12:12
            m == 0 && continue
            thm = th + 2.0 * Float64(pi) * m
            wm = V' * [_mt_poly_ft(bs[f], thm) for f in 1:nb]
            Q .+= (th * th + thm * thm) .* (wm * wm')
        end
        Qm[qi] = Q
        gw[qi] = wt_q[qi] * exp(-th * th / (2.0 * alpha_h * alpha_h)) / (th * th)
    end
    c_opt = c0 + Npoly * _mt_irls_solve(w0_vs, Qm, nothing, gw, size(Npoly, 2))
    return sum(c_opt[f] .* bs[f] for f in 1:nb)
end

function MidtownQuadSWindow(order::Integer; continuity::Symbol=:c2, alpha_h::Real=0.35,
                            moment_order::Union{Nothing,Integer}=nothing, degree::Symbol=:cubic)
    P = Int(order); ah = Float64(alpha_h)
    P in (4, 6) || throw(ArgumentError("MidtownQuadSWindow order must be 4 or 6; got $(order)."))
    continuity in (:c1, :c2) || throw(ArgumentError("continuity must be :c1 or :c2."))
    degree in (:cubic, :quintic) || throw(ArgumentError("degree must be :cubic or :quintic."))
    isfinite(ah) && 0.05 <= ah <= 1.2 || throw(ArgumentError("alpha_h must lie in [0.05, 1.2]."))
    ck = continuity === :c1 ? 1 : 2; D = ck == 1 ? 5 : 7
    mord = moment_order === nothing ? (P == 4 ? 2 : 4) : Int(moment_order)
    mord in (2, 4) && mord <= P || throw(ArgumentError("moment_order must be 2 or 4 (<= order)."))
    key = (P, continuity, mord, round(Int, ah * 1000))
    pieces = get!(_QUADS_CACHE, key) do; _solve_quads(P, ck, D, mord, key[4] / 1000.0); end
    return MidtownQuadSWindow(P, continuity, mord, ah, D, copy(pieces), degree, -Int32(P * 100_000 + ck * 10_000 + mord * 1_000 + key[4]))
end

"""`quads_eval(w::MidtownQuadSWindow, t; deriv=0) -> Float64`: exact host `W^(deriv)(t)` (`deriv ∈ 0..2`)."""
function quads_eval(w::MidtownQuadSWindow, t::Real; deriv::Int=0)
    v, d1, d2 = _mt_poly_eval_derivs(w.pieces, Float64(t))
    return deriv == 0 ? v : deriv == 1 ? d1 : deriv == 2 ? d2 : throw(ArgumentError("deriv must be 0..2."))
end

prolate_window_transform(w::MidtownQuadSWindow, theta::Real; nquad::Integer=0) = _mt_poly_ft(w.pieces, Float64(theta))
window_nyquist_attenuation(w::MidtownQuadSWindow) = (_mt_poly_ft(w.pieces, Float64(pi)) / _mt_poly_ft(w.pieces, 0.0))^2
window_resolved(w::MidtownQuadSWindow, ::Type{T}) where {T<:AbstractFloat} = window_nyquist_attenuation(w) >= min_nyquist_attenuation(T)

function window_deconvolution(w::MidtownQuadSWindow, K::Integer)
    w.order <= K || throw(ArgumentError("Mesh dimension $(K) < window width $(w.order)."))
    D = Vector{Float64}(undef, K)
    @inbounds for m in 0:(K - 1)
        ph = _mt_poly_ft(w.pieces, 2pi * _signed_mode(m, K) / K)
        ph > 0 || throw(ArgumentError("MidtownQuadSWindow transform vanishes inside mesh band.")); D[m + 1] = 1.0 / (ph * ph)
    end
    return D
end
function window_alias_table(w::MidtownQuadSWindow, K::Integer, nmax::Integer)
    U = Matrix{Float64}(undef, 2 * nmax + 1, K)
    @inbounds for m in 0:(K - 1), n in -nmax:nmax; U[n + nmax + 1, m + 1] = _mt_poly_ft(w.pieces, 2pi * (_signed_mode(m, K) + K * n) / K); end
    return U
end
function _mt_build_half_table(w::MidtownQuadSWindow, ::Type{T}, M::Int, cubic::Bool) where {T<:AbstractFloat}
    nbins = (M * w.order) ÷ 2; h = 1.0 / M; vals = [_mt_poly_eval_derivs(w.pieces, k * h) for k in 0:nbins]
    if cubic
        tab = Vector{NTuple{4,T}}(undef, nbins)
        @inbounds for k in 1:nbins
            f0, df0, _ = vals[k]; f1, df1, _ = vals[k + 1]; d0 = h * df0; d1 = h * df1; dfv = f1 - f0
            tab[k] = (T(f0), T(d0), T(3.0 * dfv - 2.0 * d0 - d1), T(-2.0 * dfv + d0 + d1))
        end
        return tab
    end
    tab6 = Vector{NTuple{6,T}}(undef, nbins)
    @inbounds for k in 1:nbins
        f0, df0, d20 = vals[k]; f1, df1, d21 = vals[k + 1]; d0 = h * df0; d1 = h * df1; e0 = h * h * d20; e1 = h * h * d21; dfv = f1 - f0
        tab6[k] = (T(f0), T(d0), T(0.5 * e0), T(10.0 * dfv - 6.0 * d0 - 4.0 * d1 - 1.5 * e0 + 0.5 * e1),
                   T(-15.0 * dfv + 8.0 * d0 + 7.0 * d1 + 1.5 * e0 - e1), T(6.0 * dfv - 3.0 * d0 - 3.0 * d1 - 0.5 * e0 + 0.5 * e1))
    end
    return tab6
end
device_stencil(w::MidtownQuadSWindow, ::Type{T}; degree::Symbol=(T === Float32 ? w.degree : :quintic), subintervals::Int=_pw_default_subintervals(T, degree)) where {T<:AbstractFloat} =
    (dtab = CuArray(_mt_build_half_table(w, T, subintervals, degree === :cubic)); ProlatePiecewiseStencil{w.order,T,subintervals,typeof(dtab)}(dtab, w.kernel_id))
host_piecewise_stencil(w::MidtownQuadSWindow, ::Type{T}; degree::Symbol=(T === Float32 ? w.degree : :quintic), subintervals::Int=_pw_default_subintervals(T, degree)) where {T<:AbstractFloat} =
    (htab = _mt_build_half_table(w, T, subintervals, degree === :cubic); ProlatePiecewiseStencil{w.order,T,subintervals,typeof(htab)}(htab, w.kernel_id))

# --- 3. Non-Separable `MidtownCubeSWindow <: AbstractWindow` (32 / 56 / 88) ---

"""`midtown_support(nodes) -> Vector{NTuple{3,Int}}`: exact `O_h` `L₂`-ball odd doubled offsets `2m` (`32`/`56`/`88`)."""
function midtown_support(nodes::Integer)
    n = Int(nodes)
    rmax2 = n == 32 ? 11 : n == 56 ? 19 : n == 88 ? 27 : throw(ArgumentError("CubeS nodes must be 32, 56, or 88; got $(nodes)."))
    half = n == 88 ? 5 : 3
    return [(cx, cy, cz) for cz in -half:2:half for cy in -half:2:half for cx in -half:2:half if cx^2 + cy^2 + cz^2 <= rmax2]
end

"""
    MidtownCubeSWindow(nodes; continuity=:auto, mode=:ad, alpha_h=0.35, moment_order=nothing, degree=nothing)

Non-separable `O_h`-symmetric 3D Midtown cubature spline on `nodes ∈ {32, 56, 88}` nodes (`P_box = 4` or `6`).
`mode ∈ {:ad, :ik}`; `continuity ∈ {:auto, :c0, :c1, :c2}`. Maximal exact moment orders:
`32` (`C⁰`: 4, `C¹`/`C²`: 2), `56` (`C⁰`: 4, `C¹`/`C²`: 3), `88` (`C⁰`: 6, `C¹`/`C²`: 4).
"""
struct MidtownCubeSWindow <: AbstractWindow
    order::Int; nodes::Int; continuity::Symbol; mode::Symbol; moment_order::Int; alpha_h::Float64; poly_degree::Int
    b1::Vector{Matrix{Float64}}; a2::Vector{Matrix{Float64}}; af::Vector{Matrix{Float64}}
    m56::Vector{Matrix{Float64}}; t88::Array{Float64,3}; support::Vector{NTuple{3,Int}}
end

"""`is_midtown(w) -> Bool`: `true` for `MidtownQuadSWindow` or `MidtownCubeSWindow`."""
is_midtown(::AbstractWindow) = false; is_midtown(::MidtownQuadSWindow) = true; is_midtown(::MidtownCubeSWindow) = true
"""`is_midtown_cubes(w) -> Bool`: `true` for non-separable `MidtownCubeSWindow`."""
is_midtown_cubes(::AbstractWindow) = false; is_midtown_cubes(::MidtownCubeSWindow) = true

const _CUBES_CACHE = Dict{Tuple{Int,Symbol,Symbol,Int,Int,Int},Any}()

function _mt_cubes_defaults(nodes::Int, ck::Int, deg_override)
    mord = nodes == 32 ? (ck == 0 ? 4 : 2) : nodes == 56 ? (ck == 0 ? 4 : 3) : (ck == 0 ? 6 : 4)
    deg_override !== nothing && (d = Int(deg_override); return mord, (d, d, d))
    return mord, (nodes == 32 ? (ck == 0 ? (3, 3, 3) : (5, 5, 5)) :
                  nodes == 56 ? (ck == 0 ? (3, 3, 3) : (ck == 1 ? (4, 4, 4) : (5, 5, 5))) :
                                (ck == 0 ? (2, 4, 5) : (ck == 1 ? (4, 4, 4) : (5, 5, 5))))
end

function _solve_cubes_tucker(nodes::Int, ck::Int, d1::Int, d2::Int, d3::Int, mom_order::Int, alpha_h::Float64, mode::Symbol)
    D = max(d1, d2, d3); Lmax = nodes == 88 ? 3 : 2
    b1_raw = _mt_build_1d_basis(1, d1, ck); b2_raw = _mt_build_1d_basis(2, d2, ck)
    b3_raw = nodes == 88 ? _mt_build_1d_basis(3, d3, ck) : Matrix{Float64}[]
    pad(C, L) = (M = zeros(L, D + 1); M[1:size(C, 1), 1:size(C, 2)] .= C; M)
    f1d = Matrix{Float64}[]
    id1 = [begin; push!(f1d, pad(C, Lmax)); length(f1d); end for C in b1_raw]
    id2 = [begin; push!(f1d, pad(C, Lmax)); length(f1d); end for C in b2_raw]
    id3 = [begin; push!(f1d, pad(C, Lmax)); length(f1d); end for C in b3_raw]
    perms_list = Vector{Vector{NTuple{3,Int}}}()
    add_sym!(a, b, c) = push!(perms_list, unique([(a, b, c), (a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a)]))
    if nodes == 32
        for i in id2, j in 1:length(id1), k in j:length(id1); add_sym!(i, id1[j], id1[k]); end
    elseif nodes == 56
        for i in 1:length(id2), j in i:length(id2), k in id1; add_sym!(id2[i], id2[j], k); end
    else
        for i in 1:length(id2), j in i:length(id2), k in j:length(id2); add_sym!(id2[i], id2[j], id2[k]); end
        for i in id3, j in 1:length(id1), k in j:length(id1); add_sym!(i, id1[j], id1[k]); end
    end
    nt = length(perms_list); nf = length(f1d)
    m1d = [_mt_1d_moment_poly(f1d[f], a, D + a) for f in 1:nf, a in 0:(mom_order - 1)]
    rows = Vector{Vector{Float64}}(); rhs = Float64[]
    for a1 in 0:(mom_order - 1), a2 in 0:min(a1, mom_order - 1 - a1), a3 in 0:min(a2, mom_order - 1 - a1 - a2)
        p1, p2, p3 = a1 & 1, a2 & 1, a3 & 1; all_even = (p1 == 0 && p2 == 0 && p3 == 0)
        for k1 in p1:2:(D + a1), k2 in p2:2:(D + a2), k3 in p3:2:(D + a3)
            ((a1 == a2 && k1 < k2) || (a2 == a3 && k2 < k3)) && continue
            if all_even && k1 == 0 && k2 == 0 && k3 == 0
                a1 == 0 && a2 == 0 && a3 == 0 && (push!(rows, [sum(m1d[i1, 1][1] * m1d[i2, 1][1] * m1d[i3, 1][1] for (i1, i2, i3) in perms_list[t]) for t in 1:nt]); push!(rhs, 1.0))
                continue
            end
            row = [sum(m1d[i1, a1 + 1][k1 + 1] * m1d[i2, a2 + 1][k2 + 1] * m1d[i3, a3 + 1][k3 + 1] for (i1, i2, i3) in perms_list[t]) for t in 1:nt]
            norm(row) > 1e-14 && (push!(rows, row); push!(rhs, 0.0))
        end
    end
    A_c = reduce(vcat, transpose.(rows))
    F = svd(A_c; full=true); r_c = count(>(1e-11 * F.S[1]), F.S)
    proj_c(v) = F.V[:, 1:r_c] * ((F.U[:, 1:r_c]' * v) ./ F.S[1:r_c])
    c0 = proj_c(rhs); Npoly = F.V[:, (r_c + 1):end]
    R0, R1, mmax = _mt_shift_grams(f1d); G0_3d = zeros(nt, nt)
    @inbounds for s in 1:nt, t in s:nt
        G0_3d[s, t] = G0_3d[t, s] = sum(R0[1][a1, a2] * R0[1][b1, b2] * R0[1][c1, c2] for (a1, b1, c1) in perms_list[s], (a2, b2, c2) in perms_list[t])
    end
    eg = eigen(Symmetric(Npoly' * G0_3d * Npoly))
    keep = isempty(eg.values) ? Int[] : findall(>(1e-11 * max(maximum(eg.values), 1e-30)), eg.values)
    N_act = isempty(keep) ? zeros(nt, 0) : Npoly * eg.vectors[:, keep]

    th_1d, wt_1d = gauss_legendre(nodes == 88 ? 6 : 8; a=0.0, b=Float64(pi))
    S01 = [_mt_eval_S0_S1(R0, R1, mmax, th) for th in th_1d]; S0_l = first.(S01); S1_l = last.(S01)
    f0_l = [[_mt_poly_ft(f1d[f], th) for f in 1:nf] for th in th_1d]
    fm_l = [[_mt_poly_ft(f1d[f], th - 2pi) for f in 1:nf] for th in th_1d]
    fp_l = [[_mt_poly_ft(f1d[f], th + 2pi) for f in 1:nf] for th in th_1d]
    k_idx = [(i, j, k, ((i == j && j == k) ? 1.0 : ((i == j || j == k) ? 3.0 : 6.0)) * wt_1d[i] * wt_1d[j] * wt_1d[k])
             for i in eachindex(th_1d) for j in i:length(th_1d) for k in j:length(th_1d)]
    V = hcat(c0, N_act); m = size(V, 2); T = zeros(nf, nf, nf, m)
    @inbounds for t in 1:nt, (a, b, d) in perms_list[t], r in 1:m; T[a, b, d, r] += V[t, r]; end
    T_flat = reshape(T, nf * nf * nf, m)
    apply_kron(Ax, Ay, Az) = begin
        X1 = reshape(Ax * reshape(T, nf, nf * nf * m), nf, nf, nf, m); X2 = similar(X1); X3 = similar(X1)
        @inbounds for r in 1:m, k in 1:nf; mul!(view(X2, :, :, k, r), view(X1, :, :, k, r), Ay'); end
        @inbounds for r in 1:m; mul!(reshape(view(X3, :, :, :, r), nf * nf, nf), reshape(view(X2, :, :, :, r), nf * nf, nf), Az'); end
        T_flat' * reshape(X3, nf * nf * nf, m)
    end
    eval_vec(fx, fy, fz) = [sum(T[a, b, d, r] * fx[a] * fy[b] * fz[d] for d in 1:nf, b in 1:nf, a in 1:nf) for r in 1:m]

    nk = length(k_idx)
    w0_vs = Vector{Vector{Float64}}(undef, nk); Q_mains = Vector{Matrix{Float64}}(undef, nk)
    Q_tails = Vector{Matrix{Float64}}(undef, nk); g_wts = Vector{Float64}(undef, nk)
    for (ki, (i, j, k, kw)) in enumerate(k_idx)
        tx, ty, tz = th_1d[i], th_1d[j], th_1d[k]; k2 = tx * tx + ty * ty + tz * tz
        gk = 4pi * exp(-k2 / (4.0 * alpha_h * alpha_h)) / k2; g_wts[ki] = kw * gk * gk
        w0 = eval_vec(f0_l[i], f0_l[j], f0_l[k]); w0_vs[ki] = w0; W0M = w0 * w0'
        B_tot = apply_kron(S0_l[i], S0_l[j], S0_l[k])
        Q_mains[ki] = mode === :ad ? (k2 .* (B_tot .- W0M) .+ (apply_kron(S1_l[i], S0_l[j], S0_l[k]) + apply_kron(S0_l[i], S1_l[j], S0_l[k]) + apply_kron(S0_l[i], S0_l[j], S1_l[k]) .- k2 .* W0M)) : ((2.0 * k2) .* (B_tot .- W0M))
        Qt = zeros(m, m); fls = ((fm_l[i], f0_l[i], fp_l[i]), (fm_l[j], f0_l[j], fp_l[j]), (fm_l[k], f0_l[k], fp_l[k]))
        for n3 in -1:1, n2 in -1:1, n1 in -1:1
            (n1 == 0 && n2 == 0 && n3 == 0) && continue
            a2 = (tx + 2pi * n1)^2 + (ty + 2pi * n2)^2 + (tz + 2pi * n3)^2
            w_ga = kw * (4pi * exp(-a2 / (4.0 * alpha_h * alpha_h)) / a2)^2 * a2; w_ga < 1e-24 && continue
            wa = eval_vec(fls[1][n1 + 2], fls[2][n2 + 2], fls[3][n3 + 2]); Qt .+= w_ga .* (wa * wa')
        end
        Q_tails[ki] = Qt
    end
    c_opt = c0 + N_act * _mt_irls_solve(w0_vs, Q_mains, Q_tails, g_wts, size(N_act, 2))
    c_opt .-= proj_c(A_c * c_opt .- rhs)
    b1_out = [pad(C, 1) for C in b1_raw]; n1 = length(b1_out); n2 = length(b2_raw); npair = (n1 * (n1 + 1)) ÷ 2
    if nodes == 32
        af = [zeros(2, D + 1) for _ in 1:npair]; t = 0
        for i in 1:n2; p = 0; for j in 1:n1, k in j:n1; p += 1; t += 1; af[p] .+= c_opt[t] .* pad(b2_raw[i], 2); end; end
        return (b1=b1_out, a2=Matrix{Float64}[], af=af, m56=Matrix{Float64}[], t88=zeros(0, 0, 0), D=D)
    elseif nodes == 56
        m56 = [zeros(n2, n2) for _ in 1:n1]; t = 0
        for i in 1:n2, j in i:n2, k in 1:n1; t += 1; m56[k][i, j] = m56[k][j, i] = c_opt[t]; end
        return (b1=b1_out, a2=[pad(C, 2) for C in b2_raw], af=Matrix{Float64}[], m56=m56, t88=zeros(0, 0, 0), D=D)
    end
    t88 = zeros(n2, n2, n2); t = 0
    for i in 1:n2, j in i:n2, k in j:n2
        t += 1; v = c_opt[t]
        for (a, b, c) in unique([(i, j, k), (i, k, j), (j, i, k), (j, k, i), (k, i, j), (k, j, i)]); t88[a, b, c] = v; end
    end
    af = [zeros(3, D + 1) for _ in 1:npair]
    for i in 1:length(b3_raw); p = 0; for j in 1:n1, k in j:n1; p += 1; t += 1; af[p] .+= c_opt[t] .* pad(b3_raw[i], 3); end; end
    return (b1=b1_out, a2=[pad(C, 2) for C in b2_raw], af=af, m56=Matrix{Float64}[], t88=t88, D=D)
end

function MidtownCubeSWindow(nodes::Integer; continuity::Symbol=:auto, mode::Symbol=:ad,
                            alpha_h::Real=0.35, moment_order::Union{Nothing,Integer}=nothing,
                            degree::Union{Nothing,Integer}=nothing)
    n = Int(nodes); ah = Float64(alpha_h)
    n in (32, 56, 88) || throw(ArgumentError("CubeS nodes must be 32, 56, or 88; got $(nodes)."))
    mode in (:ad, :ik) || throw(ArgumentError("mode must be :ad or :ik."))
    cont = continuity === :auto ? (mode === :ik ? :c0 : :c1) : continuity
    cont in (:c0, :c1, :c2) || throw(ArgumentError("continuity must be :auto, :c0, :c1, or :c2."))
    isfinite(ah) && 0.05 <= ah <= 1.2 || throw(ArgumentError("alpha_h must lie in [0.05, 1.2]."))
    ck = cont === :c0 ? 0 : (cont === :c1 ? 1 : 2)
    mord_def, (d1, d2, d3) = _mt_cubes_defaults(n, ck, degree)
    mord = moment_order === nothing ? mord_def : Int(moment_order)
    key = (n, cont, mode, mord, max(d1, d2, d3), round(Int, ah * 1000))
    res = get!(_CUBES_CACHE, key) do; _solve_cubes_tucker(n, ck, d1, d2, d3, mord, key[6] / 1000.0, mode); end
    return MidtownCubeSWindow(n == 88 ? 6 : 4, n, cont, mode, mord, ah, res.D,
                              res.b1, res.a2, res.af, res.m56, res.t88, midtown_support(n))
end

@inline _mt_acc(acc::Float64, s::Float64, a::Float64, b::Float64, c::Float64) = acc + s * a * b * c
@inline _mt_acc(acc::NTuple{4,Float64}, s::Float64, a::Tuple{Float64,Float64}, b::Tuple{Float64,Float64}, c::Tuple{Float64,Float64}) =
    (acc[1] + s * a[1] * b[1] * c[1], acc[2] - s * a[2] * b[1] * c[1], acc[3] - s * a[1] * b[2] * c[1], acc[4] - s * a[1] * b[1] * c[2])

function _mt_tucker_eval(w::MidtownCubeSWindow, eval1d, x1::Float64, x2::Float64, x3::Float64, acc)
    n1 = length(w.b1)
    bx = [eval1d(C, x1) for C in w.b1]; by = [eval1d(C, x2) for C in w.b1]; bz = [eval1d(C, x3) for C in w.b1]
    if w.nodes == 32 || w.nodes == 88
        p = 0
        @inbounds for j in 1:n1, k in j:n1
            p += 1; ax = eval1d(w.af[p], x1); ay = eval1d(w.af[p], x2); az = eval1d(w.af[p], x3)
            acc = _mt_acc(_mt_acc(_mt_acc(acc, 1.0, ax, by[j], bz[k]), 1.0, bx[j], ay, bz[k]), 1.0, bx[j], by[k], az)
            j != k && (acc = _mt_acc(_mt_acc(_mt_acc(acc, 1.0, ax, by[k], bz[j]), 1.0, bx[k], ay, bz[j]), 1.0, bx[k], by[j], az))
        end
    end
    if w.nodes == 56 || w.nodes == 88
        n2 = length(w.a2)
        ax = [eval1d(C, x1) for C in w.a2]; ay = [eval1d(C, x2) for C in w.a2]; az = [eval1d(C, x3) for C in w.a2]
        if w.nodes == 56
            @inbounds for k in 1:n1, i in 1:n2, j in 1:n2
                mij = w.m56[k][i, j]
                acc = _mt_acc(_mt_acc(_mt_acc(acc, mij, ax[i], ay[j], bz[k]), mij, ax[i], by[k], az[j]), mij, bx[k], ay[i], az[j])
            end
        else
            @inbounds for k in 1:n2, j in 1:n2, i in 1:n2; acc = _mt_acc(acc, w.t88[i, j, k], ax[i], ay[j], az[k]); end
        end
    end
    return acc
end

"""`midtown_cubes_stencil(w::MidtownCubeSWindow, u) -> (w, dwdx, dwdy, dwdz)`: exact host weights & gradients over `w.support`."""
function midtown_cubes_stencil(w::MidtownCubeSWindow, u::NTuple{3,<:Real})
    ux, uy, uz = Float64(u[1]), Float64(u[2]), Float64(u[3]); nn = w.nodes
    wt = Vector{Float64}(undef, nn); wx = Vector{Float64}(undef, nn); wy = Vector{Float64}(undef, nn); wz = Vector{Float64}(undef, nn)
    @inbounds for (idx, (cx, cy, cz)) in enumerate(w.support)
        wt[idx], wx[idx], wy[idx], wz[idx] = _mt_tucker_eval(w, _mt_poly_eval, 0.5 * cx - ux, 0.5 * cy - uy, 0.5 * cz - uz, (0.0, 0.0, 0.0, 0.0))
    end
    return wt, wx, wy, wz
end

"""`midtown_cubes_weights(w::MidtownCubeSWindow, u) -> Vector{Float64}`: exact host weights over `w.support`."""
midtown_cubes_weights(w::MidtownCubeSWindow, u::NTuple{3,<:Real}) = midtown_cubes_stencil(w, u)[1]

"""`midtown_cubes_ft(w::MidtownCubeSWindow, tx, ty, tz) -> Float64`: exact analytic 3D non-separable Fourier transform `Ŵ(θ)`."""
midtown_cubes_ft(w::MidtownCubeSWindow, tx::Real, ty::Real, tz::Real) = _mt_tucker_eval(w, _mt_poly_ft, Float64(tx), Float64(ty), Float64(tz), 0.0)
window_nyquist_attenuation(w::MidtownCubeSWindow) = (midtown_cubes_ft(w, Float64(pi), 0.0, 0.0) / midtown_cubes_ft(w, 0.0, 0.0, 0.0))^2
window_resolved(w::MidtownCubeSWindow, ::Type{T}) where {T<:AbstractFloat} = window_nyquist_attenuation(w) >= min_nyquist_attenuation(T)

"""`midtown_cubes_alias_tables(w::MidtownCubeSWindow, K, nmax) -> Array{Float64,3}`: compact 1D alias tables `[b1, a2, af]`."""
function midtown_cubes_alias_tables(w::MidtownCubeSWindow, K::Integer, nmax::Integer)
    funcs = vcat(w.b1, w.a2, w.af); nf = length(funcs); U = Array{Float64,3}(undef, nf, 2 * nmax + 1, K)
    @inbounds for m in 0:(K - 1), n in -nmax:nmax
        th = 2pi * (_signed_mode(m, K) + K * n) / K
        for f in 1:nf; U[f, n + nmax + 1, m + 1] = _mt_poly_ft(funcs[f], th); end
    end
    return U
end

"""`midtown_error_estimate(kind_or_window, alpha_h; mode=:ad, continuity=:auto) -> Float64`: calibrated rel-RMS force error."""
function midtown_error_estimate(kind::Symbol, alpha_h::Real; mode::Symbol=:ad, continuity::Symbol=:auto)
    ah = clamp(Float64(alpha_h), 0.08, 0.85); cont = continuity === :auto ? (mode === :ik ? :c0 : :c1) : continuity
    kind === :midtown_quad4 && return 5.4e-4 * (ah / 0.30)^2.2 + 0.062 * ah^4.8
    kind === :midtown_quad6 && return 2.4e-6 * (ah / 0.25)^2.0 + 0.085 * ah^6.6
    kind === :midtown_32 && return (cont === :c0 && mode === :ik) ? 1.26e-4 * (ah / 0.30)^4.0 : 2.6e-3 * (ah / 0.30)^1.8 + 0.045 * ah^4.0
    kind === :midtown_56 && return (cont === :c0 && mode === :ik) ? 2.7e-5 * (ah / 0.30)^4.5 : (cont === :c2 ? 6.4e-4 : 5.4e-4) * (ah / 0.30)^3.3 + 0.028 * ah^4.6
    kind === :midtown_88 && return (cont === :c0 && mode === :ik) ? 5.8e-6 * (ah / 0.30)^5.8 : (cont === :c2 ? 6.6e-5 : 4.8e-5) * (ah / 0.30)^4.5 + 0.015 * ah^5.5
    throw(ArgumentError("Unknown Midtown kind $(kind)."))
end
midtown_error_estimate(w::MidtownQuadSWindow, alpha_h::Real; kwargs...) = midtown_error_estimate(w.order == 4 ? :midtown_quad4 : :midtown_quad6, alpha_h)
midtown_error_estimate(w::MidtownCubeSWindow, alpha_h::Real; mode::Symbol=w.mode, continuity::Symbol=w.continuity) =
    midtown_error_estimate(w.nodes == 32 ? :midtown_32 : (w.nodes == 56 ? :midtown_56 : :midtown_88), alpha_h; mode, continuity)

# --- 4. 100% Register-Resident Isbits GPU Stencils (Zero Global LUT Loads) ---

"""Abstract supertype for register-resident isbits GPU stencils of `MidtownCubeSWindow`."""
abstract type AbstractMidtownCubeSStencil{N,T} end
"""Register-resident isbits GPU stencil for 32-node `MidtownCubeSWindow`."""
struct MidtownCubeS32Stencil{T,N1,D,N1P,AP} <: AbstractMidtownCubeSStencil{32,T}; b1::NTuple{N1P,T}; af::NTuple{AP,T}; end
"""Register-resident isbits GPU stencil for 56-node `MidtownCubeSWindow`."""
struct MidtownCubeS56Stencil{T,N1,N2,D,N1P,N2P,MP} <: AbstractMidtownCubeSStencil{56,T}; b1::NTuple{N1P,T}; a2::NTuple{N2P,T}; m56::NTuple{MP,T}; end
"""Register-resident isbits GPU stencil for 88-node `MidtownCubeSWindow`."""
struct MidtownCubeS88Stencil{T,N1,N2,D,N1P,N2P,FP,TP} <: AbstractMidtownCubeSStencil{88,T}; b1::NTuple{N1P,T}; a2::NTuple{N2P,T}; af::NTuple{FP,T}; t88::NTuple{TP,T}; end

@inline _midtown_nodes(::AbstractMidtownCubeSStencil{N}) where {N} = N
@inline _stencil_order(::AbstractMidtownCubeSStencil{N}) where {N} = N == 88 ? 6 : 4
_mt_pack_polys(polys::Vector{Matrix{Float64}}, ::Type{T}) where {T} = Tuple(T[T(C[p, d]) for C in polys for p in 1:size(C, 1) for d in 1:size(C, 2)])

function device_stencil(w::MidtownCubeSWindow, ::Type{T}) where {T<:AbstractFloat}
    D = w.poly_degree; N1 = length(w.b1); b1_t = _mt_pack_polys(w.b1, T)
    if w.nodes == 32
        af_t = _mt_pack_polys(w.af, T); return MidtownCubeS32Stencil{T,N1,D,length(b1_t),length(af_t)}(b1_t, af_t)
    elseif w.nodes == 56
        N2 = length(w.a2); a2_t = _mt_pack_polys(w.a2, T)
        m_t = Tuple(T[T(w.m56[k][i, j]) for k in 1:N1 for j in 1:N2 for i in 1:N2])
        return MidtownCubeS56Stencil{T,N1,N2,D,length(b1_t),length(a2_t),length(m_t)}(b1_t, a2_t, m_t)
    end
    N2 = length(w.a2); a2_t = _mt_pack_polys(w.a2, T); af_t = _mt_pack_polys(w.af, T)
    t_t = Tuple(T[T(w.t88[i, j, k]) for i in 1:N2 for j in i:N2 for k in j:N2])
    return MidtownCubeS88Stencil{T,N1,N2,D,length(b1_t),length(a2_t),length(af_t),length(t_t)}(b1_t, a2_t, af_t, t_t)
end

# --- 5. Exact 3D Non-Separable Hockney–Eastwood Optimal Influence (Host + GPU NPT) ---

struct _MTHostDispSpectral; beta::Float64; end
@inline spectral_g_only(s::_MTHostDispSpectral, k::R) where {R} = R(_phi6_hat_gauss_host(Float64(k), s.beta)[1])
@inline spectral_g(s::_MTHostDispSpectral, k::R) where {R} = ((g, gpk) = _phi6_hat_gauss_host(Float64(k), s.beta); (R(g), R(gpk)))

@inline function _mt_ft_caps(U1, U2, U3, r1::Int32, c1::Int32, r2::Int32, c2::Int32, r3::Int32, c3::Int32, af_off::Int32, ::Val{N1}, ::Type{R}) where {N1,R}
    acc = zero(R); p = Int32(0)
    @inbounds for j in Int32(1):Int32(N1), k in j:Int32(N1)
        p += Int32(1); ap = af_off + p
        ax = R(U1[ap, r1, c1]); ay = R(U2[ap, r2, c2]); az = R(U3[ap, r3, c3])
        bxj = R(U1[j, r1, c1]); byj = R(U2[j, r2, c2]); bzj = R(U3[j, r3, c3])
        if j == k
            acc = muladd(ax, byj * bzj, muladd(ay, bxj * bzj, muladd(az, bxj * byj, acc)))
        else
            bxk = R(U1[k, r1, c1]); byk = R(U2[k, r2, c2]); bzk = R(U3[k, r3, c3])
            acc = muladd(ax, muladd(byj, bzk, byk * bzj), muladd(ay, muladd(bxj, bzk, bxk * bzj), muladd(az, muladd(bxj, byk, bxk * byj), acc)))
        end
    end
    return acc
end

@generated function _mt_eval_ft3d_tab(U1, U2, U3, r1::Int32, c1::Int32, r2::Int32, c2::Int32, r3::Int32, c3::Int32,
                                      coef_t::NTuple{NC,R}, ::Val{NODES}, ::Val{N1}, ::Val{N2}) where {NC,R,NODES,N1,N2}
    NODES == 32 && return :(Base.@_inline_meta; _mt_ft_caps(U1, U2, U3, r1, c1, r2, c2, r3, c3, Int32($N1), Val($N1), $R))
    ex = Expr(:block, Expr(:meta, :inline))
    for i in 1:N2
        ci = Int32(N1 + i)
        push!(ex.args, :($(Symbol(:ax, i)) = $R(@inbounds U1[$ci, r1, c1])),
                       :($(Symbol(:ay, i)) = $R(@inbounds U2[$ci, r2, c2])),
                       :($(Symbol(:az, i)) = $R(@inbounds U3[$ci, r3, c3])))
    end
    if NODES == 56
        push!(ex.args, :(acc = zero($R)))
        for k in 1:N1
            ck = Int32(k); bm = (k - 1) * N2 * N2
            push!(ex.args, :(sxy = zero($R)), :(sxz = zero($R)), :(syz = zero($R)))
            for j in 1:N2, i in 1:N2
                idx = bm + (j - 1) * N2 + i; aix, aiy, ajy, ajz = Symbol(:ax, i), Symbol(:ay, i), Symbol(:ay, j), Symbol(:az, j)
                push!(ex.args, :(mij = coef_t[$idx]), :(sxy = muladd(mij, $aix * $ajy, sxy)),
                               :(sxz = muladd(mij, $aix * $ajz, sxz)), :(syz = muladd(mij, $aiy * $ajz, syz)))
            end
            push!(ex.args, :(acc = muladd($R(@inbounds U3[$ck, r3, c3]), sxy, muladd($R(@inbounds U2[$ck, r2, c2]), sxz, muladd($R(@inbounds U1[$ck, r1, c1]), syz, acc)))))
        end
    else
        push!(ex.args, :(acc = _mt_ft_caps(U1, U2, U3, r1, c1, r2, c2, r3, c3, Int32($(N1 + N2)), Val($N1), $R)))
        idx_t = 0
        for i in 1:N2, j in i:N2, k in j:N2
            idx_t += 1
            aix, aiy, aiz = Symbol(:ax, i), Symbol(:ay, i), Symbol(:az, i)
            ajx, ajy, ajz = Symbol(:ax, j), Symbol(:ay, j), Symbol(:az, j)
            akx, aky, akz = Symbol(:ax, k), Symbol(:ay, k), Symbol(:az, k)
            sym = (i == j && j == k) ? :($aix * $aiy * $aiz) :
                  (i == j) ? :($aix * $aiy * $akz + $aix * $aky * $aiz + $akx * $aiy * $aiz) :
                  (j == k) ? :($aix * $ajy * $ajz + $ajx * $aiy * $ajz + $ajx * $ajy * $aiz) :
                  :($aix * ($ajy * $akz + $aky * $ajz) + $ajx * ($aiy * $akz + $aky * $aiz) + $akx * ($aiy * $ajz + $ajy * $aiz))
            push!(ex.args, :(acc = muladd(coef_t[$idx_t], $sym, acc)))
        end
    end
    push!(ex.args, :(return acc)); return ex
end

function _mt_influence_coef_tuple(w::MidtownCubeSWindow, ::Type{R}) where {R}
    w.nodes == 32 && return (zero(R),)
    w.nodes == 56 && return Tuple(R[R(w.m56[k][i, j]) for k in 1:length(w.b1) for j in 1:length(w.a2) for i in 1:length(w.a2)])
    return Tuple(R[R(w.t88[i, j, k]) for i in 1:length(w.a2) for j in i:length(w.a2) for k in j:length(w.a2)])
end

@inline function _mt_influence_mode_eval!(G, Vc, idx::Int32, m1::Int32, m2::Int32, m3::Int32, U1, U2, U3, coef_t,
                                          K1::Int32, K2::Int32, K3::Int32, L1::R, L2::R, L3::R, CoverV::R, spectral, nmax::Int32,
                                          ::Val{NODES}, ::Val{N1}, ::Val{N2}, ::Val{IK}, ::Val{VMODE}) where {R,NODES,N1,N2,IK,VMODE}
    ny1 = _is_nyquist(m1, K1); ny2 = _is_nyquist(m2, K2); ny3 = _is_nyquist(m3, K3)
    inv1 = R(2pi) / L1; inv2 = R(2pi) / L2; inv3 = R(2pi) / L3
    dx = ny1 ? zero(R) : inv1 * R(m1); dy = ny2 ? zero(R) : inv2 * R(m2); dz = ny3 ? zero(R) : inv3 * R(m3)
    d2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
    if ((m1 == Int32(0)) & (m2 == Int32(0)) & (m3 == Int32(0))) | (IK & (d2 == zero(R)))
        _zero_influence_mode!(G, Vc, idx, Val(VMODE)); return nothing
    end
    A = B = Cc = atr = zero(R); a1 = a2 = a3 = a4 = a5 = a6 = zero(R); c1 = c2 = c3 = c4 = c5 = c6 = zero(R)
    col1 = m1 + Int32(1); col2 = m2 + Int32(1); col3 = m3 + Int32(1)
    for n3 in -nmax:nmax
        r3 = n3 + nmax + Int32(1); q3 = inv3 * R(m3 + K3 * n3); q3sq = q3 * q3
        for n2 in -nmax:nmax
            r2 = n2 + nmax + Int32(1); q2 = inv2 * R(m2 + K2 * n2); qq23 = muladd(q2, q2, q3sq)
            for n1 in -nmax:nmax
                r1 = n1 + nmax + Int32(1); q1 = inv1 * R(m1 + K1 * n1); qq = muladd(q1, q1, qq23); qq == zero(R) && continue
                w3d = _mt_eval_ft3d_tab(U1, U2, U3, r1, col1, r2, col2, r3, col3, coef_t, Val(NODES), Val(N1), Val(N2))
                U2tot = w3d * w3d; B += U2tot
                if IK
                    dq = muladd(dx, q1, muladd(dy, q2, dz * q3))
                    if VMODE === :none
                        A = muladd(U2tot * dq, spectral_g_only(spectral, sqrt(qq)), A)
                    else
                        g, gpk = spectral_g(spectral, sqrt(qq)); u2dq = U2tot * dq; A = muladd(u2dq, g, A)
                        if VMODE === :trace
                            atr = muladd(u2dq * qq, gpk, atr)
                        else
                            h = u2dq * gpk; ug = U2tot * g
                            a1 += muladd(h, q1 * q1, ug * R(2) * dx * q1); a2 += muladd(h, q2 * q2, ug * R(2) * dy * q2)
                            a3 += muladd(h, q3 * q3, ug * R(2) * dz * q3); a4 += muladd(h, q1 * q2, ug * muladd(dx, q2, q1 * dy))
                            a5 += muladd(h, q1 * q3, ug * muladd(dx, q3, q1 * dz)); a6 += muladd(h, q2 * q3, ug * muladd(dy, q3, q2 * dz))
                        end
                    end
                else
                    Cc = muladd(U2tot, qq, Cc)
                    if VMODE === :none; A = muladd(U2tot, spectral_ad_none(spectral, qq), A)
                    elseif VMODE === :trace; gk2, gpk4 = spectral_ad_trace(spectral, qq); A = muladd(U2tot, gk2, A); atr = muladd(U2tot, gpk4, atr)
                    else
                        gk2, t = spectral_ad_full(spectral, qq); A = muladd(U2tot, gk2, A)
                        a1, a2, a3, a4, a5, a6 = _accum_sym6(a1, a2, a3, a4, a5, a6, U2tot * t, q1, q2, q3)
                        c1, c2, c3, c4, c5, c6 = _accum_sym6(c1, c2, c3, c4, c5, c6, R(2) * U2tot, q1, q2, q3)
                    end
                end
            end
        end
    end
    den = IK ? (d2 * B * B) : (B * Cc); !(den > R(1e-30)) && (_zero_influence_mode!(G, Vc, idx, Val(VMODE)); return nothing)
    f = CoverV / den; Gm = f * A
    if VMODE === :none; @inbounds G[idx] = Gm
    elseif VMODE === :trace; _store_virial_trace!(G, Vc, idx, Gm, muladd(f * atr, R(1 / 3), Gm))
    else
        @inbounds G[idx] = Gm
        if IK
            r = CoverV * A / (B * B) * R(2) / (d2 * d2)
            _store_virial_full!(Vc, idx, Gm + f * a1 - r * dx * dx, Gm + f * a2 - r * dy * dy, Gm + f * a3 - r * dz * dz,
                                f * a4 - r * dx * dy, f * a5 - r * dx * dz, f * a6 - r * dy * dz, ny1, ny2, ny3)
        else
            r = Gm / Cc
            _store_virial_full!(Vc, idx, Gm + f * a1 - r * c1, Gm + f * a2 - r * c2, Gm + f * a3 - r * c3,
                                f * a4 - r * c4, f * a5 - r * c5, f * a6 - r * c6, ny1, ny2, ny3)
        end
    end
    return nothing
end
function _midtown_influence_kernel!(G, Vc, U1, U2, U3, coef_t, K1::Int32, K2::Int32, K3::Int32, geom, C::Float64, spectral, nmax::Int32,
                                    ::Val{NODES}, ::Val{N1}, ::Val{N2}, ::Val{IK}, ::Type{R}, ::Val{VMODE}) where {NODES,N1,N2,IK,R,VMODE}
    U1 = _const_ro(U1); U2 = _const_ro(U2); U3 = _const_ro(U3); geom = _const_ro(geom)
    L1, L2, L3 = map(R, Definitions.box_lengths(geom, Val(3))); CoverV = R(C) / (L1 * L2 * L3)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    K1h = (K1 >> Int32(1)) + Int32(1); K2h = (K2 >> Int32(1)) + Int32(1); K3h = (K3 >> Int32(1)) + Int32(1)
    idx > K1h * K2h * K3h && return
    m1, m2, m3 = _octant_mode_indices(idx, K1h, K2h)
    _mt_influence_mode_eval!(G, Vc, idx, m1, m2, m3, U1, U2, U3, coef_t, K1, K2, K3, L1, L2, L3, CoverV, spectral, nmax, Val(NODES), Val(N1), Val(N2), Val(IK), Val(VMODE))
    return
end
function _mt_make_spectral(split, mesh::NTuple{3,Int}, nmax::Int, boxF::NTuple{3,Float64}, ::Type{R}, on_gpu::Bool; shrink_margin::Float64=1.0) where {R<:AbstractFloat}
    keep = Any[]
    if split isa GaussianSplit; a = split.alpha; return (on_gpu && R === Float32 ? FastGaussianSpectral32(Float32(1 / (4a^2)), Float32(1 / (2a^2))) : GaussianSpectral(a)), Inf, keep
    elseif split isa GaussianDispersionSplit; return (on_gpu ? GaussianDispersionSpectral(split.beta) : _MTHostDispSpectral(split.beta)), Inf, keep
    elseif split isa AnyProlateSplit || split isa AnyProlateDispersionSplit
        lmin = ntuple(d -> min(boxF[d], max(2.0 * split.cutoff, shrink_margin * boxF[d])), 3); kmax = _spectral_kmax_for_box(mesh, nmax, lmin)
        if split isa AnyProlateSplit
            xq_h, wchi_h = _prolate_quadrature(split, kmax); !on_gpu && return ProlateSpectral(split.cutoff, xq_h, wchi_h), Inf, keep
            xq = CuArray(xq_h); wchi = CuArray(wchi_h)
            if R === Float32
                du = 0.05; n = ceil(Int, split.cutoff * kmax / du) + 4; cd = CuVector{NTuple{2,Float32}}(undef, n); push!(keep, cd)
                @cuda threads=128 blocks=cld(n, 128) _prolate_table_f32_kernel!(cd, xq, wchi, du)
                CUDA.synchronize(); CUDA.unsafe_free!(xq); CUDA.unsafe_free!(wchi)
                return FastTabulatedSpectral32(Float32(split.cutoff), Float32(1 / du), Float32(split.cutoff / du), cudaconvert(cd)), (n - 2) * du / split.cutoff, keep
            end
            push!(keep, xq, wchi); return ProlateSpectral(split.cutoff, cudaconvert(xq), cudaconvert(wchi)), Inf, keep
        end
        rq_h, wd_h = _dispersion_quadrature(split, kmax); !on_gpu && return ProlateDispersionSpectral(split.beta_ref, rq_h, wd_h), Inf, keep
        rq = CuArray(rq_h); wd = CuArray(wd_h); push!(keep, rq, wd); return ProlateDispersionSpectral(split.beta_ref, cudaconvert(rq), cudaconvert(wd)), Inf, keep
    elseif isdefined(@__MODULE__, :useries_dispersion_spectral) && split isa AbstractDispersionSplit; return useries_dispersion_spectral(split, R), Inf, keep
    elseif isdefined(@__MODULE__, :useries_spectral); return useries_spectral(split, R), Inf, keep
    end
    throw(ArgumentError("Unsupported split type $(typeof(split)) for midtown_optimal_influence!."))
end
"""Device-resident (NPT-ready, graph-safe) table cache for [`midtown_device_influence!`](@ref)."""
struct MidtownInfluenceCache{R,NODES,N1,N2,IK,UT,CT,SP}
    mesh::NTuple{3,Int}; U1::UT; U2::UT; U3::UT; coef_t::CT; spectral::SP; nmax::Int32; kmax_table::Float64; keep::Vector{Any}
end
"""`build_midtown_influence_cache(split, w, mesh, box_ref, R=Float32; alias_order=2, mode=w.mode, shrink_margin=0.45, on_gpu=true)`: build NPT cache."""
function build_midtown_influence_cache(split, w::MidtownCubeSWindow, mesh::NTuple{3,Int}, box_ref::NTuple{3,<:Real}, ::Type{R}=Float32;
                                       alias_order::Integer=2, mode::Symbol=w.mode, shrink_margin::Float64=0.45, on_gpu::Bool=true) where {R<:AbstractFloat}
    K1, K2, K3 = mesh; nmax = Int(alias_order); boxF = ntuple(d -> Float64(box_ref[d]), 3)
    U1h, U2h, U3h = (R.(midtown_cubes_alias_tables(w, K, nmax)) for K in (K1, K2, K3))
    U1, U2, U3 = on_gpu ? (CuArray(U1h), CuArray(U2h), CuArray(U3h)) : (U1h, U2h, U3h)
    coef_t = _mt_influence_coef_tuple(w, R); spectral, kmax_table, keep = _mt_make_spectral(split, mesh, nmax, boxF, R, on_gpu; shrink_margin)
    return MidtownInfluenceCache{R,w.nodes,length(w.b1),length(w.a2),mode === :ik,typeof(U1),typeof(coef_t),typeof(spectral)}(mesh, U1, U2, U3, coef_t, spectral, Int32(nmax), kmax_table, keep)
end
"""`midtown_device_influence!(G, Vc, cache, geom, C; launch=true, virial_mode=:full)`: zero-alloc NPT influence refresh."""
function midtown_device_influence!(G, Vc, c::MidtownInfluenceCache{R,NODES,N1,N2,IK}, geom, C::Real; launch::Bool=true, virial_mode::Symbol=:full) where {R,NODES,N1,N2,IK}
    virial_mode in (:none, :trace, :full) || throw(ArgumentError("virial_mode must be :none, :trace, or :full."))
    K1, K2, K3 = Int32.(c.mesh); nmodes = _octant_modes(K1, K2, K3)
    vm = virial_mode === :none ? Val(:none) : (virial_mode === :trace ? Val(:trace) : Val(:full))
    if G isa CuArray
        threads = 256; blocks = cld(nmodes, threads)
        GC.@preserve c begin
            k = @cuda launch=false _midtown_influence_kernel!(G, Vc, c.U1, c.U2, c.U3, c.coef_t, K1, K2, K3, geom, Float64(C), c.spectral, c.nmax, Val(NODES), Val(N1), Val(N2), Val(IK), R, vm)
            launch && k(G, Vc, c.U1, c.U2, c.U3, c.coef_t, K1, K2, K3, geom, Float64(C), c.spectral, c.nmax, Val(NODES), Val(N1), Val(N2), Val(IK), R, vm; threads, blocks)
        end
        return nothing
    end
    launch || return nothing
    L1, L2, L3 = map(R, Definitions.box_lengths(geom, Val(3))); CoverV = R(C) / (L1 * L2 * L3); K1h = (K1 >> Int32(1)) + Int32(1); K2h = (K2 >> Int32(1)) + Int32(1)
    for idx in Int32(1):Int32(nmodes)
        m1, m2, m3 = _octant_mode_indices(idx, K1h, K2h)
        _mt_influence_mode_eval!(G, Vc, idx, m1, m2, m3, c.U1, c.U2, c.U3, c.coef_t, K1, K2, K3, L1, L2, L3, CoverV, c.spectral, c.nmax, Val(NODES), Val(N1), Val(N2), Val(IK), vm)
    end
    return nothing
end
"""`midtown_optimal_influence!(G, Vc, split_or_spec, [w, mesh,] box[, C]; ...)`: exact 3D non-separable HE optimal influence & virial."""
function midtown_optimal_influence!(G::AbstractVector{R}, Vc, split, w::MidtownCubeSWindow, mesh::NTuple{3,Int}, box::NTuple{3,<:Real}, C::Real;
                                    mode::Symbol=w.mode, alias_order::Integer=2, virial_mode::Symbol=:full) where {R<:AbstractFloat}
    on_gpu = G isa CuArray; boxF = ntuple(d -> Float64(box[d]), 3)
    c = build_midtown_influence_cache(split, w, mesh, boxF, R; alias_order, mode, shrink_margin=1.0, on_gpu)
    midtown_device_influence!(G, Vc, c, boxF, Float64(C); launch=true, virial_mode); on_gpu && CUDA.synchronize(); return nothing
end
function midtown_optimal_influence!(G::AbstractVector{R}, Vc, spec, box::NTuple{3,<:Real}; mesh::Union{Nothing,NTuple{3,Int}}=nothing, virial_mode::Symbol=:full) where {R<:AbstractFloat}
    boxF = ntuple(d -> Float64(box[d]), 3); m = mesh === nothing ? resolve_mesh(spec, boxF) : mesh
    w = spec.window::MidtownCubeSWindow; mode = spec.influence === :midtown_ik ? :ik : w.mode
    return midtown_optimal_influence!(G, Vc, spec.split, w, m, boxF, spec isa DispersionSpec ? -1.0 : coulomb_constant(spec); mode, alias_order=spec.alias_order, virial_mode)
end
