using Test
using LinearAlgebra
using Random
using CUDA
using ParticleDynamics

include("ewald_reference.jl")
include("dispersion_reference.jl")
using .EwaldReference
using .DispersionReference

const ES = ParticleDynamics.Electrostatics
const CP = ParticleDynamics.ClusterPairs

# Locally include new u-series modules into Electrostatics when not yet wired into src/Electrostatics.jl.
if !isdefined(ES, :USeriesSplit)
    Base.include(ES, joinpath(dirname(@__DIR__), "src", "electrostatics", "useries", "USeriesSplit.jl"))
end
if !isdefined(ES, :USeriesFactoredPlan)
    Base.include(ES, joinpath(dirname(@__DIR__), "src", "electrostatics", "useries", "USeriesSeparable.jl"))
end

# Independent pure-Julia 3D DFT/IDFT helpers for exact small-mesh convolution parity (no FFTW dependency).
function _dft1d_axis(A::Array{ComplexF64,3}, axis::Int, sign::Float64)
    K1, K2, K3 = size(A)
    N = size(A, axis)
    W = [cis(sign * 2.0 * pi * m * n / N) for m in 0:(N - 1), n in 0:(N - 1)]
    out = zeros(ComplexF64, K1, K2, K3)
    if axis == 1
        @inbounds for z in 1:K3, y in 1:K2, m in 1:K1
            s = 0.0 + 0.0im
            for n in 1:K1; s += W[m, n] * A[n, y, z]; end
            out[m, y, z] = s
        end
    elseif axis == 2
        @inbounds for z in 1:K3, m in 1:K2, x in 1:K1
            s = 0.0 + 0.0im
            for n in 1:K2; s += W[m, n] * A[x, n, z]; end
            out[x, m, z] = s
        end
    else
        @inbounds for m in 1:K3, y in 1:K2, x in 1:K1
            s = 0.0 + 0.0im
            for n in 1:K3; s += W[m, n] * A[x, y, n]; end
            out[x, y, m] = s
        end
    end
    return out
end

_rfft3_ref(rho::Array{<:Real,3}) = begin
    F = _dft1d_axis(_dft1d_axis(_dft1d_axis(ComplexF64.(rho), 1, -1.0), 2, -1.0), 3, -1.0)
    K1h = size(rho, 1) ÷ 2 + 1
    F[1:K1h, :, :]
end

function _brfft3_ref(spec::Array{<:Complex,3}, K1::Int)
    K1h, K2, K3 = size(spec)
    full = zeros(ComplexF64, K1, K2, K3)
    @inbounds for z in 0:(K3 - 1), y in 0:(K2 - 1), x in 0:(K1 - 1)
        if x < K1h
            full[x + 1, y + 1, z + 1] = ComplexF64(spec[x + 1, y + 1, z + 1])
        else
            xc = K1 - x; yc = (K2 - y) % K2; zc = (K3 - z) % K3
            full[x + 1, y + 1, z + 1] = conj(ComplexF64(spec[xc + 1, yc + 1, zc + 1]))
        end
    end
    B = _dft1d_axis(_dft1d_axis(_dft1d_axis(full, 1, 1.0), 2, 1.0), 3, 1.0)
    return real.(B)
end

function _exact_fft_useries_deconv(rho::Array{Float64,3}, sp, win, box::NTuple{3,Float64}, C::Float64)
    K1, K2, K3 = size(rho); K1h = K1 ÷ 2 + 1
    D1 = ES.window_deconvolution(win, K1)
    D2 = ES.window_deconvolution(win, K2)
    D3 = ES.window_deconvolution(win, K3)
    spec = _rfft3_ref(rho)
    V = box[1] * box[2] * box[3]; CoverV = C / V
    ev1, ev2, ev3 = iseven(K1), iseven(K2), iseven(K3)
    H1, H2, H3 = K1 ÷ 2, K2 ÷ 2, K3 ÷ 2
    sp_eval = sp isa ES.USeriesSplit ? ES.useries_spectral(sp, Float64) : ES.useries_dispersion_spectral(sp, Float64)
    acc = zeros(Float64, 7)
    @inbounds for m3 in 0:(K3 - 1), m2 in 0:(K2 - 1), m1 in 0:(K1h - 1)
        if m1 == 0 && m2 == 0 && m3 == 0
            spec[1, 1, 1] = 0.0 + 0.0im
            continue
        end
        kx = (2.0 * pi / box[1]) * m1
        ky = (2.0 * pi / box[2]) * ES._signed_mode(m2, K2)
        kz = (2.0 * pi / box[3]) * ES._signed_mode(m3, K3)
        k = sqrt(kx * kx + ky * ky + kz * kz)
        g, gpk = ES.spectral_g(sp_eval, k)
        cD = CoverV * D1[m1 + 1] * D2[m2 + 1] * D3[m3 + 1]
        Gm = cD * g; hm = cD * gpk
        z = spec[m1 + 1, m2 + 1, m3 + 1]
        spec[m1 + 1, m2 + 1, m3 + 1] = z * Gm
        w = (m1 == 0 || (ev1 && m1 == H1)) ? 0.5 : 1.0
        a = w * abs2(z)
        ny1 = ev1 && (m1 == H1); ny2 = ev2 && (m2 == H2); ny3 = ev3 && (m3 == H3)
        acc[1] += a * Gm
        acc[2] += a * (Gm + hm * kx * kx)
        acc[3] += a * (Gm + hm * ky * ky)
        acc[4] += a * (Gm + hm * kz * kz)
        !(ny1 || ny2) && (acc[5] += a * hm * kx * ky)
        !(ny1 || ny3) && (acc[6] += a * hm * kx * kz)
        !(ny2 || ny3) && (acc[7] += a * hm * ky * kz)
    end
    return _brfft3_ref(spec, K1), acc
end

# Exact periodic u-series Hamiltonian evaluator (supports general triclinic H for strain virial FD!).
function _useries_coul_periodic(R::Matrix{Float64}, q::Vector{Float64}, H::Matrix{Float64},
                                sp::ES.USeriesSplit; C::Float64=1.0, exceptions=(), bg::Bool=false)
    N = size(R, 2); V = abs(det(H)); Hinv = inv(H)
    rc = sp.cutoff; rc2 = rc * rc
    E = 0.0; F = zeros(3, N); W = zeros(3, 3)
    for i in 1:N, j in (i + 1):N
        d = R[:, i] - R[:, j]
        d .-= H * round.(Hinv * d)
        r2 = dot(d, d)
        r2 < rc2 || continue
        r = sqrt(r2); qq = C * q[i] * q[j]
        E += qq * ES.split_short_potential(sp, r)
        fm = qq * ES.split_short_force(sp, r)
        F[:, i] .+= fm .* d; F[:, j] .-= fm .* d
        W .+= fm .* (d * transpose(d))
    end
    for item in exceptions
        i, j = Int(item[1]), Int(item[2]); sc = length(item) == 3 ? Float64(item[3]) : 0.0
        d = R[:, i] - R[:, j]; d .-= H * round.(Hinv * d)
        r = norm(d); qq = (sc - 1.0) * C * q[i] * q[j]
        E += qq / r; fm = qq / r^3
        F[:, i] .+= fm .* d; F[:, j] .-= fm .* d; W .+= fm .* (d * transpose(d))
    end
    B = 2.0 * pi * transpose(Hinv)
    kmax = 9.5 / (sp.sigma * min(sp.s0, 1.0))
    mmax = [ceil(Int, kmax / norm(B[:, d])) + 1 for d in 1:3]
    spec_ev = ES.useries_spectral(sp, Float64)
    Ek = 0.0; Ek_c = 0.0
    for m1 in -mmax[1]:mmax[1], m2 in -mmax[2]:mmax[2], m3 in -mmax[3]:mmax[3]
        (m1 == 0 && m2 == 0 && m3 == 0) && continue
        k = B * [m1, m2, m3]; k2 = dot(k, k)
        k2 <= kmax * kmax || continue
        g, gpk = ES.spectral_g(spec_ev, sqrt(k2))
        S = 0.0 + 0.0im
        for i in 1:N; S += q[i] * cis(dot(k, R[:, i])); end
        s2 = abs2(S)
        de = (0.5 * C / V) * g * s2
        t = Ek + de; Ek_c += abs(Ek) >= abs(de) ? ((Ek - t) + de) : ((de - t) + Ek); Ek = t
        for i in 1:N
            F[:, i] .+= (C / V) * g * q[i] * imag(cis(dot(k, R[:, i])) * conj(S)) .* k
        end
        W .+= (0.5 * C / V) * s2 .* (g .* Matrix{Float64}(I, 3, 3) .+ gpk .* (k * transpose(k)))
    end
    E += Ek + Ek_c
    E -= 0.5 * C * ES.split_self_energy(sp) * sum(abs2, q)
    if bg
        Ebg = -C * ES.split_background(sp) * sum(q)^2 / V
        E += Ebg; W .+= Ebg .* Matrix{Float64}(I, 3, 3)
    end
    return E, F, W
end

function _useries_disp_periodic(R::Matrix{Float64}, s6::Vector{Float64}, H::Matrix{Float64},
                                sp::ES.USeriesDispersionSplit; exceptions=())
    N = size(R, 2); V = abs(det(H)); Hinv = inv(H)
    rc = sp.cutoff; rc2 = rc * rc
    E = 0.0; F = zeros(3, N); W = zeros(3, 3)
    for i in 1:N, j in (i + 1):N
        d = R[:, i] - R[:, j]; d .-= H * round.(Hinv * d)
        r2 = dot(d, d); r2 < rc2 || continue
        r = sqrt(r2); c6 = s6[i] * s6[j]
        E -= c6 * ES.split_short_potential(sp, r)
        fm = -c6 * ES.split_short_force(sp, r)
        F[:, i] .+= fm .* d; F[:, j] .-= fm .* d; W .+= fm .* (d * transpose(d))
    end
    for item in exceptions
        i, j = Int(item[1]), Int(item[2]); sc = length(item) == 3 ? Float64(item[3]) : 0.0
        d = R[:, i] - R[:, j]; d .-= H * round.(Hinv * d)
        r2 = dot(d, d); ir2 = 1.0 / r2; ir6 = ir2^3
        c6 = (1.0 - sc) * s6[i] * s6[j]
        E += c6 * ir6; fm = 6.0 * c6 * ir6 * ir2
        F[:, i] .+= fm .* d; F[:, j] .-= fm .* d; W .+= fm .* (d * transpose(d))
    end
    B = 2.0 * pi * transpose(Hinv)
    kmax = 9.5 / (sp.sigma * min(sp.s0, 1.0))
    mmax = [ceil(Int, kmax / norm(B[:, d])) + 1 for d in 1:3]
    spec_ev = ES.useries_dispersion_spectral(sp, Float64)
    Ek = 0.0; Ek_c = 0.0
    for m1 in -mmax[1]:mmax[1], m2 in -mmax[2]:mmax[2], m3 in -mmax[3]:mmax[3]
        (m1 == 0 && m2 == 0 && m3 == 0) && continue
        k = B * [m1, m2, m3]; k2 = dot(k, k)
        k2 <= kmax * kmax || continue
        g, gpk = ES.spectral_g(spec_ev, sqrt(k2))
        S = 0.0 + 0.0im
        for i in 1:N; S += s6[i] * cis(dot(k, R[:, i])); end
        s2 = abs2(S)
        de = -(0.5 / V) * g * s2
        t = Ek + de; Ek_c += abs(Ek) >= abs(de) ? ((Ek - t) + de) : ((de - t) + Ek); Ek = t
        for i in 1:N
            F[:, i] .-= (1.0 / V) * g * s6[i] * imag(cis(dot(k, R[:, i])) * conj(S)) .* k
        end
        W .-= (0.5 / V) * s2 .* (g .* Matrix{Float64}(I, 3, 3) .+ gpk .* (k * transpose(k)))
    end
    E += Ek + Ek_c
    E += 0.5 * ES.dispersion_self_coefficient(sp) * sum(abs2, s6)
    Ek0 = -(ES.dispersion_zero_mode_coefficient(sp) / V) * sum(s6)^2
    E += Ek0; W .+= Ek0 .* Matrix{Float64}(I, 3, 3)
    return E, F, W
end

# 4th-order central finite-difference helper
@inline _fd4(f, x::Float64, h::Float64) = (-f(x + 2h) + 8.0 * f(x + h) - 8.0 * f(x - h) + f(x - 2h)) / (12.0 * h)

@testset "v1.4 u-Series Splitting & Separable Convolutions (CPU + GPUCompiler)" begin

    @testset "1. Tables 1 & 2 Exact Verification (< 1e-13) & General Newton Solvers" begin
        # Table 1 C² (s₀ = 1) 2D Newton reproduction
        for (branch, row) in enumerate(ES.USERIES_TABLE1_C2)
            sol = ES.solve_useries_c2_branch(branch)
            @test abs(sol.b - row.b) < 1e-14
            @test abs(sol.r0 - row.r0) < 1e-14
            @test abs(sol.w0 - row.w0) < 1e-14
            @test sol.s0 == 1.0
            @test isapprox(sol.Mb, row.Mb; rtol=1e-12)
            # Also verify 1D C¹ tangent solver reproduces Table 1 directly with use_tables=false
            p1 = ES.useries_solve_params(row.b; continuity=:c1, alpha=1, use_tables=false)
            @test abs(p1.r0 - row.r0) < 1e-13
            @test abs(p1.w0 - row.w0) < 1e-13
        end
        # Table 2 (b = 2): C⁰, C¹, C² Newton reproduction without lookup
        for cont in (:c0, :c1, :c2)
            row = getfield(ES.USERIES_TABLE2_B2, cont)
            sol = ES.useries_solve_params(2.0; continuity=cont, alpha=1, use_tables=false)
            @test abs(sol.r0 - row.r0) < 1e-13
            @test abs(sol.w0 - row.w0) < 1e-13
            @test abs(sol.s0 - row.s0) < 1e-13
        end
        # BSA error bounds Eq. (14) & Eq. (B3)
        @test isapprox(ES.useries_bsa_bound(2.0; alpha=1), 2.289e-3; rtol=1e-3)
        @test isapprox(ES.useries_bsa_bound(ES.USERIES_TABLE1_C2[1].b; alpha=1), 1.158e-4; rtol=1e-3)
        @test isapprox(ES.useries_bsa_bound(ES.USERIES_TABLE1_C2[2].b; alpha=1), 5.583e-8; rtol=1e-3)
        @test isapprox(ES.useries_bsa_bound(ES.USERIES_TABLE1_C2[3].b; alpha=1), 3.889e-11; rtol=1e-3)
        @test ES.useries_bsa_bound(1.3; alpha=6) < 1e-5
        # Eq. (33) DPPC term count check from Predescu et al. p. 25 (L = 70 Å, b = 2, σ = 4.02 Å)
        @test ES.useries_num_terms(2.0, 4.02, 70.0, 2e-5; alpha=1) == 4
        @test ES.useries_num_terms(2.0, 4.02, 70.0, 1e-12; alpha=1) == 5
        @test ES.useries_num_terms(2.0, 4.02, 70.0, 1e-25; alpha=1) == 5
        @test ES.useries_num_terms(1.35, 0.25, 4.0, 1e-12; alpha=6) == 10
        # Validation errors
        @test_throws ArgumentError ES.USeriesSplit(-1.0)
        @test_throws ArgumentError ES.useries_solve_params(1.0)
        @test_throws ArgumentError ES.useries_solve_params(2.0; continuity=:c3)
        @test_throws ArgumentError ES.useries_bsa_bound(0.9)
    end

    @testset "2. C⁰/C¹/C² Continuity at rc (< 1e-13), 4th-Order FD Forces & k-Space Exactness" begin
        rc = 0.9
        # Analytic 2nd derivative of N(r) = 1/r - F(r) at r = rc^-
        function d2N_coul(sp::ES.USeriesSplit, r::Float64)
            pref = 2.0 * log(sp.b) / (sqrt(2.0 * pi) * sp.sigma)
            is02 = 1.0 / (sp.sigma * sp.s0)^2
            e0 = sp.w0 * exp(-0.5 * r * r * is02)
            d2f = (r * r * is02 - 1.0) * is02 * e0
            inv_s2 = 1.0 / (sp.sigma^2); ib = 1.0 / sp.b; ib2 = ib * ib; bj = 1.0; b2j = 1.0
            for _ in 1:800
                bj *= ib; b2j *= ib2; ia2 = b2j * inv_s2
                ej = bj * exp(-0.5 * r * r * ia2)
                d2f += (r * r * ia2 - 1.0) * ia2 * ej
                ej < 1e-19 * max(abs(d2f), 1.0) && break
            end
            return 2.0 / r^3 - pref * d2f
        end
        function d2N_disp(sp::ES.USeriesDispersionSplit, r::Float64)
            pref = log(sp.b) / (8.0 * sp.sigma^6)
            is02 = 1.0 / (sp.sigma * sp.s0)^2
            e0 = sp.w0 * exp(-0.5 * r * r * is02)
            d2f = (r * r * is02 - 1.0) * is02 * e0
            inv_s2 = 1.0 / (sp.sigma^2); ib = 1.0 / sp.b; ib2 = ib * ib; ib6 = ib2^3; b6j = 1.0; b2j = 1.0
            for _ in 1:400
                b6j *= ib6; b2j *= ib2; ia2 = b2j * inv_s2
                ej = b6j * exp(-0.5 * r * r * ia2)
                d2f += (r * r * ia2 - 1.0) * ia2 * ej
                ej < 1e-19 * max(abs(d2f), 1.0) && break
            end
            return 42.0 / r^8 - pref * d2f
        end

        for sp in (
            ES.USeriesSplit(rc; base=2.0, continuity=:c0),
            ES.USeriesSplit(rc; base=2.0, continuity=:c1),
            ES.USeriesSplit(rc; base=2.0, continuity=:c2),
            ES.USeriesSplit(rc; table=1),
            ES.USeriesSplit(rc; table=2),
            ES.USeriesSplit(rc; table=3),
            ES.USeriesSplit(rc, 1.75; continuity=:c1),
            ES.USeriesSplit(rc, 1.50; continuity=:c2),
        )
            rcm = prevfloat(rc)
            @test ES.split_cutoff(sp) == rc
            @test ES.cutoff_energy(sp, rc) == 0.0
            @test ES.split_short_potential(sp, rc) == 0.0
            @test ES.split_short_force(sp, rc) == 0.0
            @test abs(ES.split_short_potential(sp, rcm)) < 1e-13
            if sp.continuity === :c1 || sp.continuity === :c2
                @test abs(ES.split_short_force(sp, rcm) * rc) < 1e-13
            end
            if sp.continuity === :c2
                @test abs(d2N_coul(sp, rcm)) < 1e-12
            end
            # 4th-order FD check of short force and pair_kernel parity
            pk64 = ES.device_pair_kernel(sp, Float64)
            pk32 = ES.device_pair_kernel(sp, Float32)
            nc = ES.coulomb_near_coefficients(sp)
            @test nc.cutoff == rc && length(nc.es) == length(sp.es)
            for frac in (0.15, 0.45, 0.78, 0.95)
                r = frac * rc; hf = 5e-4 * sp.sigma
                ff_fd = -_fd4(x -> ES.long_range_correction(sp, x * x)[1], r, hf) / r
                @test isapprox(ES.long_range_correction(sp, r * r)[2], ff_fd; rtol=1e-11, atol=1e-12)
                f_an = ES.split_short_force(sp, r)
                if frac <= 0.80
                    hs = 2e-4 * r
                    f_fd = -_fd4(x -> ES.split_short_potential(sp, x), r, hs) / r
                    @test isapprox(f_an, f_fd; rtol=1e-10, atol=1e-10)
                end
                e64, f64 = ES.pair_kernel(pk64, r, 1.0 / r)
                @test isapprox(e64, ES.split_short_potential(sp, r); rtol=1e-12, atol=1e-13)
                @test isapprox(f64, f_an; rtol=1e-11, atol=1e-11)
                e32, f32 = ES.pair_kernel(pk32, Float32(r), Float32(1.0 / r))
                @test isapprox(Float64(e32), ES.split_short_potential(sp, r); rtol=2e-5, atol=2e-5)
                @test isapprox(Float64(f32), f_an; rtol=5e-5, atol=5e-5)
            end
            # 4th-order FD check of Fourier derivative & Float32 spectral parity
            sp64 = ES.useries_spectral(sp, Float64)
            sp32 = ES.useries_spectral(sp, Float32)
            for k in (1.5, 6.0, 14.0)
                hk = 1e-4 * k
                dg_fd = _fd4(x -> ES.split_fourier(sp, x), k, hk)
                @test isapprox(ES.split_fourier_derivative(sp, k), dg_fd; rtol=1e-10, atol=1e-12)
                g64, gpk64 = ES.spectral_g(sp64, k)
                @test isapprox(g64, ES.split_fourier(sp, k); rtol=1e-14)
                @test isapprox(gpk64 * k, dg_fd; rtol=1e-10, atol=1e-12)
                g32, gpk32 = ES.spectral_g(sp32, Float32(k))
                @test isapprox(Float64(g32), g64; rtol=2e-6, atol=1e-12)
                @test isapprox(Float64(gpk32), gpk64; rtol=2e-6, atol=1e-12)
                q2 = Float32(k * k)
                @test isapprox(ES.spectral_ad_none(sp32, q2), g32 * q2; rtol=1e-6)
                @test isapprox(ES.spectral_ad_trace(sp32, q2)[2], gpk32 * q2 * q2; rtol=1e-6)
                @test isapprox(ES.spectral_ad_full(sp32, q2)[2], gpk32 * q2 + 2.0f0 * g32; rtol=1e-6)
            end
        end

        # Verify k -> 0 limit: |k^2 g_hat(k) / (4pi) - 1| <= M_{2,b} (Appendix C, alpha_k = 2)
        for tbl in (1, 2, 3)
            sp = ES.USeriesSplit(rc; table=tbl)
            M2b = ES.useries_bsa_bound(sp.b; alpha=2)
            for k in (1e-5, 1e-7)
                rel_k0 = abs(k * k * ES.split_fourier(sp, k) / (4.0 * pi) - 1.0)
                @test rel_k0 <= 1.05 * M2b
            end
        end

        # Direct 3D radial FT quadrature verification of the s₀ ≠ 1 j=0 Gaussian term (Table 2 C² Eq. 28)
        let sp_c2 = ES.USeriesSplit(rc; base=2.0, continuity=:c2), k_ft = 3.5
            xq0, wq0 = ES.gauss_legendre(64; a=0.0, b=10.0 * sp_c2.sigma * sp_c2.s0)
            pref_r = 2.0 * log(sp_c2.b) / (sqrt(2.0 * pi) * sp_c2.sigma)
            ft0_num = sum(wq0[q] * 4.0 * pi * xq0[q] * (sin(k_ft * xq0[q]) / k_ft) *
                          pref_r * sp_c2.w0 * exp(-0.5 * (xq0[q] / (sp_c2.sigma * sp_c2.s0))^2) for q in eachindex(xq0))
            ft0_an = 4.0 * pi * log(sp_c2.b) * sp_c2.sigma^2 * (sp_c2.w0 * sp_c2.s0^3) * exp(-0.5 * (sp_c2.sigma * sp_c2.s0 * k_ft)^2)
            @test isapprox(ft0_num, ft0_an; rtol=1e-13)
        end

        # Verify 1/r⁶ Dispersion u-series C⁰/C¹/C² continuity, FD forces, FT identity & F32 spectral parity
        for (b, cont) in ((1.45, :c0), (1.35, :c1), (1.35, :c2), (1.25, :c1))
            dsp = ES.USeriesDispersionSplit(rc; base=b, continuity=cont)
            rcm = prevfloat(rc)
            @test ES.split_cutoff(dsp) == rc && ES.dispersion_cutoff_energy(dsp, rc) == 0.0
            @test abs(ES.split_short_potential(dsp, rcm)) < 1e-13
            (cont === :c1 || cont === :c2) && @test abs(ES.split_short_force(dsp, rcm) * rc) < 1e-13
            cont === :c2 && @test abs(d2N_disp(dsp, rcm)) < 1e-11
            r = 0.55 * rc; h = 2e-4 * r
            @test isapprox(ES.split_short_force(dsp, r), -_fd4(x -> ES.split_short_potential(dsp, x), r, h) / r; rtol=1e-10)
            # Direct 3D radial FT verification of Φ₆(r) against split_fourier(dsp, k) via Gauss-Legendre
            if cont === :c2
                k_ft = 3.0; ft6 = 0.0
                for (a, b_hi) in ((0.0, 0.5), (0.5, 1.5), (1.5, 4.0), (4.0, 12.0), (12.0, 40.0))
                    xq, wq = ES.gauss_legendre(48; a=a, b=b_hi)
                    for q in eachindex(xq)
                        rv = xq[q]
                        ft6 += wq[q] * 4.0 * pi * rv * (sin(k_ft * rv) / k_ft) * ES.dispersion_long_range_correction(dsp, rv * rv)[1]
                    end
                end
                @test isapprox(ft6, ES.split_fourier(dsp, k_ft); rtol=1e-9)
            end
            dspec64 = ES.useries_dispersion_spectral(dsp, Float64)
            dspec32 = ES.useries_dispersion_spectral(dsp, Float32)
            @test isapprox(ES.split_fourier(dsp, 0.0), 2.0 * ES.dispersion_zero_mode_coefficient(dsp); rtol=1e-14)
            for k in (2.0, 8.0)
                @test isapprox(ES.split_fourier_derivative(dsp, k), _fd4(x -> ES.split_fourier(dsp, x), k, 1e-4 * k); rtol=1e-10)
                g64, gpk64 = ES.spectral_g(dspec64, k)
                g32, gpk32 = ES.spectral_g(dspec32, Float32(k))
                @test isapprox(Float64(g32), g64; rtol=2e-6, atol=1e-10)
                @test isapprox(Float64(gpk32), gpk64; rtol=2e-6, atol=1e-10)
                q2 = Float32(k * k)
                @test isapprox(ES.spectral_ad_none(dspec32, q2), g32 * q2; rtol=1e-6)
                @test isapprox(ES.spectral_ad_trace(dspec32, q2)[2], gpk32 * q2 * q2; rtol=1e-6)
                @test isapprox(ES.spectral_ad_full(dspec32, q2)[2], gpk32 * q2 + 2.0f0 * g32; rtol=1e-6)
            end
        end
    end

    @testset "3. ClusterPairs _FastCoulR2 / DispersionPolynomial & AutoTune Helpers" begin
        rc = 0.9; C = 138.935458
        for (sp, expect_r2) in ((ES.USeriesSplit(rc; base=2.0, continuity=:c0), true),
                                (ES.USeriesSplit(rc; base=2.0, continuity=:c1), true),
                                (ES.USeriesSplit(rc; table=1), false))
            cp32 = CP.coulomb_polynomial(sp, C; T=Float32, cutoff=rc)
            r2_arg = CP._fast_coul_r2_arg(cp32)
            expect_r2 ? (@test r2_arg isa CP._FastCoulR2) : (@test r2_arg isa Union{CP._FastCoulR2,CP._FastCoul})
            cp64 = CP.coulomb_polynomial(sp, C; T=Float64, cutoff=rc)
            for frac in (0.05, 0.35, 0.72, 0.98)
                s = (frac * rc)^2
                c_ref, f_ref = ES.long_range_correction(sp, s)
                x64 = s * cp64.sx - 1.0
                @test isapprox(-CP.poly_eval(cp64, cp64.pe, x64), c_ref; rtol=1e-11, atol=1e-12)
                @test isapprox(CP.poly_eval(cp64, cp64.pf, x64), f_ref; rtol=1e-11, atol=1e-12)
                f32 = CP._f32_eval_coul_pf(r2_arg, Float32(s), CP._f32_coul_x(r2_arg, Float32(s)), Val(false))
                @test isapprox(Float64(f32), f_ref; rtol=1e-5, atol=1e-5)
            end
        end
        dsp = ES.USeriesDispersionSplit(rc; base=1.35, continuity=:c1)
        dp32 = CP.dispersion_polynomial(dsp; T=Float32, cutoff=rc)
        dp64 = CP.dispersion_polynomial(dsp; T=Float64, cutoff=rc)
        pf_scale = ES.dispersion_long_range_correction(dsp, 0.0)[2]
        for frac in (0.1, 0.5, 0.9)
            s = (frac * rc)^2; phi_ref, pf_ref = ES.dispersion_long_range_correction(dsp, s)
            x64 = s * dp64.sx - 1.0
            @test isapprox(CP.poly_eval(dp64, dp64.pe, x64), phi_ref; rtol=1e-10, atol=1e-11)
            @test abs(CP.poly_eval(dp64, dp64.pf, x64) - pf_ref) / pf_scale < 1e-10
            x32 = Float32(s) * dp32.sx - 1.0f0
            @test isapprox(Float64(CP.poly_eval(dp32, dp32.pf, x32)), pf_ref; rtol=5e-5, atol=1e-4)
        end
        # Tolerance selectors & error estimator
        prev_b = Inf
        for tol in (1e-3, 5e-4, 1e-4, 1e-5)
            sp = ES.useries_for_tolerance(rc, tol; continuity=:c1)
            est = ES.useries_error_estimate(rc, sp.b, sp.sigma, 0.10, 5; continuity=:c1)
            @test est.direct <= 1.02 * tol
            @test est.total == hypot(est.direct, est.reciprocal)
            @test est.alpha_eq > 0.0 && sp.b <= prev_b + 1e-12
            prev_b = sp.b
            dsp_t = ES.useries_dispersion_for_tolerance(rc, tol)
            @test dsp_t.cutoff == rc && dsp_t.Mb > 0.0
        end
    end

    @testset "4. Periodic Energy/Force/Virial Parity vs Ewald/DispersionReference & 4th-Order FD" begin
        Random.seed!(2026)
        L = 2.6; H = Matrix{Float64}(Diagonal([L, L, L])); rc = 0.85
        # System A: random neutral & charged (+1)
        Na = 14
        Ra = zeros(3, Na)
        for i in 1:Na
            while true
                p = L .* rand(3)
                ok = all(j -> begin d = p .- Ra[:, j]; d .-= L .* round.(d ./ L); norm(d) >= 0.30; end, 1:(i - 1))
                ok && (Ra[:, i] = p; break)
            end
        end
        qa = randn(Na); qa .-= sum(qa) / Na
        qa_chg = copy(qa); qa_chg[1] += 1.0
        # System B: NaCl-like ionic box (16 ions)
        Nb = 16; Rb = zeros(3, Nb); qb = [isodd(i) ? 1.0 : -1.0 for i in 1:Nb]
        for i in 1:Nb
            while true
                p = L .* rand(3)
                ok = all(j -> begin d = p .- Rb[:, j]; d .-= L .* round.(d ./ L); norm(d) >= 0.32; end, 1:(i - 1))
                ok && (Rb[:, i] = p; break)
            end
        end
        # System C: Water-like dipoles (8 molecules = 24 atoms) with intramolecular exclusions
        Rw = zeros(3, 24); qw = zeros(24); excw = Tuple{Int,Int,Float64}[]
        for w in 1:8
            local po
            while true
                po = L .* rand(3)
                ok = all(j -> begin d = po .- Rw[:, 3j - 2]; d .-= L .* round.(d ./ L); norm(d) >= 0.32; end, 1:(w - 1))
                ok && break
            end
            u = randn(3); u ./= norm(u); v = randn(3); v .-= dot(v, u) * u; v ./= norm(v)
            ang = deg2rad(109.47 / 2)
            Rw[:, 3w - 2] = po
            Rw[:, 3w - 1] = po .+ 0.1 .* (cos(ang) .* u .+ sin(ang) .* v)
            Rw[:, 3w]     = po .+ 0.1 .* (cos(ang) .* u .- sin(ang) .* v)
            qw[3w - 2] = -0.8476; qw[3w - 1] = 0.4238; qw[3w] = 0.4238
            push!(excw, (3w - 2, 3w - 1, 0.0), (3w - 2, 3w, 0.0), (3w - 1, 3w, 0.0))
        end

        # 4a. Exact 4th-order FD Force & 6-Component Strain Virial Self-Consistency (< 1e-10)
        for sp in (ES.USeriesSplit(rc; base=2.0, continuity=:c1),
                   ES.USeriesSplit(rc; base=2.0, continuity=:c2),
                   ES.USeriesSplit(rc; table=1))
            E0, F0, W0 = _useries_coul_periodic(Ra, qa_chg, H, sp; C=1.5, bg=true)
            # Position FD for force
            hpos = 5e-4
            for (atom, dim) in ((1, 1), (4, 2), (9, 3))
                f_fd = -_fd4(t -> begin
                    Rt = copy(Ra); Rt[dim, atom] += t
                    _useries_coul_periodic(Rt, qa_chg, H, sp; C=1.5, bg=true)[1]
                end, 0.0, hpos)
                @test isapprox(F0[dim, atom], f_fd; rtol=1e-10, atol=1e-10)
            end
            # Homogeneous strain FD for all 6 symmetric virial components W_ab = -dU/dε_ab
            heps = 5e-4
            for (a, b) in ((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3))
                w_fd = -_fd4(eps -> begin
                    M = Matrix{Float64}(I, 3, 3)
                    if a == b; M[a, a] += eps; else; M[a, b] += 0.5 * eps; M[b, a] += 0.5 * eps; end
                    _useries_coul_periodic(M * Ra, qa_chg, M * H, sp; C=1.5, bg=true)[1]
                end, 0.0, heps)
                @test isapprox(W0[a, b], w_fd; rtol=1e-10, atol=1e-10)
            end
        end

        # 4b. Convergence to exact EwaldReference on Random, NaCl, Water & Charged+Background
        E_ra, F_ra, W_ra = ewald_reference(Ra, qa, H; C=1.0, digits=15)
        E_rc, F_rc, W_rc = ewald_reference(Ra, qa_chg, H; C=1.0, background=true, digits=15)
        E_nb, F_nb, _    = ewald_reference(Rb, qb, H; C=1.0, digits=15)
        E_wt, F_wt, _    = ewald_reference(Rw, qw, H; C=1.0, exceptions=excw, digits=15)
        sp_t3 = ES.USeriesSplit(rc; table=3)
        for (R, q, exc, bg, Eref, Fref) in ((Ra, qa, (), false, E_ra, F_ra),
                                            (Ra, qa_chg, (), true, E_rc, F_rc),
                                            (Rb, qb, (), false, E_nb, F_nb),
                                            (Rw, qw, excw, false, E_wt, F_wt))
            Eu, Fu, _ = _useries_coul_periodic(R, q, H, sp_t3; C=1.0, exceptions=exc, bg=bg)
            @test abs(Eu - Eref) / max(abs(Eref), 1.0) < 1e-8
            @test norm(Fu - Fref) / norm(Fref) < 1e-8
        end
        # Also verify Table 1 #1 (b≈1.63) accuracy on NaCl & Water
        sp_t1 = ES.USeriesSplit(rc; table=1)
        Eu_w, Fu_w, _ = _useries_coul_periodic(Rw, qw, H, sp_t1; C=1.0, exceptions=excw, bg=false)
        @test abs(Eu_w - E_wt) / max(abs(E_wt), 1.0) < 2e-3
        @test norm(Fu_w - F_wt) / norm(F_wt) < 2e-3

        # 4c. 1/r⁶ Dispersion u-series: 4th-order FD Force & Virial + DispersionReference parity
        s6 = 0.5 .+ rand(Na)
        dsp_c2 = ES.USeriesDispersionSplit(1.0; base=1.45, continuity=:c2)
        Ed0, Fd0, Wd0 = _useries_disp_periodic(Ra, s6, H, dsp_c2)
        @test isapprox(Fd0[2, 3], -_fd4(t -> (Rt = copy(Ra); Rt[2, 3] += t; _useries_disp_periodic(Rt, s6, H, dsp_c2)[1]), 0.0, 2e-4); rtol=1e-10)
        for (a, b) in ((1, 1), (2, 2), (1, 2), (2, 3))
            w_fd = -_fd4(eps -> begin
                M = Matrix{Float64}(I, 3, 3)
                if a == b; M[a, a] += eps; else; M[a, b] += 0.5 * eps; M[b, a] += 0.5 * eps; end
                _useries_disp_periodic(M * Ra, s6, M * H, dsp_c2)[1]
            end, 0.0, 2e-4)
            @test isapprox(Wd0[a, b], w_fd; rtol=1e-10, atol=1e-10)
        end
        Ed_ref, Fd_ref, Wd_ref = dispersion_reference(Ra, s6, H; digits=15)
        dsp_hi = ES.USeriesDispersionSplit(rc; base=1.18, continuity=:c1)
        Ed_u, Fd_u, Wd_u = _useries_disp_periodic(Ra, s6, H, dsp_hi)
        @test abs(Ed_u - Ed_ref) / abs(Ed_ref) < 1e-9
        @test norm(Fd_u - Fd_ref) / norm(Fd_ref) < 1e-9
        @test norm(Wd_u - Wd_ref) / norm(Wd_ref) < 1e-9
    end

    @testset "5. Separable Convolutions: Factored k-Space (A) & Real-Space (B) Parity vs 3D FFT" begin
        Random.seed!(77)
        win_bs = ES.BSplineWindow(4)
        win_b2 = ES.b2_window_for_precision(4, 1e-4, Float32)
        sp_c = ES.USeriesSplit(0.9; base=2.0, continuity=:c1)
        sp_c2 = ES.USeriesSplit(0.9; base=2.0, continuity=:c2)
        sp_d = ES.USeriesDispersionSplit(0.9; base=1.35, continuity=:c1)

        for (sp, win, mesh, box, C, neutral) in (
            (sp_c,  win_bs, (8, 10, 12), (2.4, 2.7, 3.1), 138.935458, false),
            (sp_c2, win_b2, (9, 11, 13), (2.5, 2.8, 3.0), 1.0,        true),
            (sp_d,  win_bs, (8, 8, 8),   (2.4, 2.4, 2.4), -1.0,       false),
        )
            rho64 = randn(mesh...)
            neutral && (rho64 .-= sum(rho64) / length(rho64))
            phi_ref, acc_ref = _exact_fft_useries_deconv(rho64, sp, win, box, C)

            # Strategy (A): USeriesFactoredPlan in Float64 (< 1e-12) and Float32 (< 1e-5)
            for (T, rtol_v) in ((Float64, 1e-12), (Float32, 2e-5))
                planA = ES.USeriesFactoredPlan(sp, win, mesh, box, C; T=T, tol=1e-14, device=false)
                spec = Complex{T}.(_rfft3_ref(rho64))
                accA = zeros(Float64, 7)
                ES.useries_factored_kspace_mul!(spec, planA, accA; compute_energy=true, virial=true)
                phiA = _brfft3_ref(spec, mesh[1])
                @test norm(phiA - phi_ref) / norm(phi_ref) < rtol_v
                @test abs(accA[1] - acc_ref[1]) / max(abs(acc_ref[1]), 1.0) < rtol_v
                @test norm(accA[2:7] - acc_ref[2:7]) / max(norm(acc_ref[2:7]), 1.0) < rtol_v

                # Strategy (B): USeriesSeparablePlan real-space 1D-X->1D-Y->1D-Z (no 3D FFT!)
                planB = ES.USeriesSeparablePlan(sp, win, mesh, box, C; T=T, tol=1e-14, device=false)
                gridB = T.(rho64)
                accB = zeros(Float64, 7)
                ES.useries_separable_realspace_convolve!(gridB, planB, accB; compute_energy=true, virial=true, neutral=neutral)
                @test norm(Float64.(gridB) - phi_ref) / norm(phi_ref) < rtol_v
                @test abs(accB[1] - acc_ref[1]) / max(abs(acc_ref[1]), 1.0) < rtol_v
                @test norm(accB[2:7] - acc_ref[2:7]) / max(norm(acc_ref[2:7]), 1.0) < rtol_v
            end

            # Verify refresh_useries_factored_plan! & refresh_useries_separable_plan! after box resize
            box2 = (box[1] * 1.12, box[2] * 0.94, box[3] * 1.05)
            phi_ref2, acc_ref2 = _exact_fft_useries_deconv(rho64, sp, win, box2, C)
            pA = ES.USeriesFactoredPlan(sp, win, mesh, box, C; T=Float64, tol=1e-14, device=false)
            ES.refresh_useries_factored_plan!(pA, box2)
            spec2 = _rfft3_ref(rho64); acc2 = zeros(Float64, 7)
            ES.useries_factored_kspace_mul!(spec2, pA, acc2; compute_energy=true, virial=true)
            @test norm(_brfft3_ref(spec2, mesh[1]) - phi_ref2) / norm(phi_ref2) < 1e-12
            @test norm(acc2 - acc_ref2) / max(norm(acc_ref2), 1.0) < 1e-12

            pB = ES.USeriesSeparablePlan(sp, win, mesh, box, C; T=Float64, tol=1e-14, device=false)
            ES.refresh_useries_separable_plan!(pB, box2)
            gB2 = copy(rho64); accB2 = zeros(Float64, 7)
            ES.useries_separable_realspace_convolve!(gB2, pB, accB2; compute_energy=true, virial=true, neutral=neutral)
            @test norm(gB2 - phi_ref2) / norm(phi_ref2) < 1e-12
            @test norm(accB2 - acc_ref2) / max(norm(acc_ref2), 1.0) < 1e-12
        end
    end

    @testset "6. GPUCompiler CUDA-IR Validation (All New u-Series GPU Kernels, F32 & F64)" begin
        if isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, :GPUCompiler)
            GCmp = CUDA.CUDACore.GPUCompiler
            sm_v = CUDA.CUDACore.SMVersion(v"8.6")
            cfg_val = GCmp.CompilerConfig(GCmp.PTXCompilerTarget(; cap=v"8.6", ptx=v"7.5"),
                                          CUDA.CUDACore.CUDACompilerParams(; sm=sm_v, ptx=v"7.5");
                                          kernel=true, libraries=false)
            cfg_ir  = GCmp.CompilerConfig(GCmp.PTXCompilerTarget(; cap=v"8.6", ptx=v"7.5"),
                                          CUDA.CUDACore.CUDACompilerParams(; sm=sm_v, ptx=v"7.5");
                                          kernel=true, libraries=false, validate=false)
            # macOS-safe validator: permits ONLY unlinked libdevice `__nv_*` / CUDA exception stubs
            # when `libraries=false`, then extracts full optimized NVPTX LLVM IR for spill/throw checks.
            function compile_ir(f, tt)
                mi = GCmp.methodinstance(typeof(f), tt)
                try
                    GCmp.JuliaContext() do _
                        GCmp.compile(:llvm, GCmp.CompilerJob(mi, cfg_val))
                    end
                catch err
                    err isa GCmp.InvalidIRError || rethrow(err)
                    for e in err.errors
                        msg = string(e)
                        ok = occursin("call to an unknown function", msg) && (
                            occursin("__nv_", msg) ||
                            occursin("gpu_report_exception", msg) ||
                            occursin("gpu_signal_exception", msg) || occursin("gpu_exception_site", msg))
                        ok || error("Unexpected CUDA IR error in $(f): $(msg)")
                    end
                end
                return GCmp.JuliaContext() do _
                    string(GCmp.compile(:llvm, GCmp.CompilerJob(mi, cfg_ir))[1])
                end
            end
            DV32 = CUDA.CuDeviceVector{Float32, CUDA.AS.Global}
            DV64 = CUDA.CuDeviceVector{Float64, CUDA.AS.Global}
            DM32 = CUDA.CuDeviceMatrix{Float32, CUDA.AS.Global}
            DM64 = CUDA.CuDeviceMatrix{Float64, CUDA.AS.Global}
            DI32 = CUDA.CuDeviceVector{Int32, CUDA.AS.Global}
            CV32 = CUDA.CuDeviceVector{ComplexF32, CUDA.AS.Global}
            CV64 = CUDA.CuDeviceVector{ComplexF64, CUDA.AS.Global}

            # 6a. Influence kernels with USeriesSpectral & USeriesDispersionSpectral
            for (G_T, V_T, R_T, S_T) in (
                (DV32, DM32, Float32, ES.FastUSeriesSpectral32),
                (DV64, DM64, Float64, ES.USeriesSpectral{Float64}),
                (DV32, DM32, Float32, ES.USeriesDispersionSpectral{Float32}),
                (DV64, DM64, Float64, ES.USeriesDispersionSpectral{Float64}),
            )
                for vm in (:none, :trace, :full)
                    ir_ew = compile_ir(ES._influence_ewald_kernel!,
                                       Tuple{G_T, V_T, G_T, G_T, G_T, Int32, Int32, Int32, NTuple{3,Float64}, Float64, S_T, Type{R_T}, Val{vm}})
                    @test length(ir_ew) > 600 && !occursin("jl_f_throw", ir_ew)
                    ir_al = compile_ir(ES._influence_alias_kernel!,
                                       Tuple{G_T, V_T, V_T, V_T, V_T, Int32, Int32, Int32, NTuple{3,Float64}, Float64, S_T, Int32, Val{false}, Type{R_T}, Val{vm}})
                    @test length(ir_al) > 1_000 && !occursin("jl_f_throw", ir_al)
                end
            end

            # 6b. Real-space kernel with USeriesSplit ProlatePairKernel (F32 & F64)
            sp_c1 = ES.USeriesSplit(0.9; base=2.0, continuity=:c1)
            for (VT, T) in ((DV32, Float32), (DV64, Float64))
                KT = typeof(ES.device_pair_kernel(sp_c1, T))
                ir_rs = compile_ir(ES._coulomb_real_kernel!,
                                   Tuple{VT, VT, VT, VT, VT, VT, VT, VT, VT, DI32, DI32, DI32, DI32, VT,
                                         T, T, T, T, T, T, T, KT, Val{false}, Val{true}, Val{1}})
                @test length(ir_rs) > 1_000 && !occursin("jl_f_throw", ir_rs)
            end

            # 6c. Strategy (A) standalone factored k-space multiply & fused CompactFFT Z-pencil solve
            for (CT, VT, MT, TX) in ((CV32, DV32, DM32, 16), (CV64, DV64, DM64, 8))
                for (EN, VR) in ((false, false), (true, false), (true, true))
                    ir_k = compile_ir(ES._useries_factored_kspace_mul_kernel!,
                                      Tuple{CT, MT, MT, MT, VT, VT, VT, VT, DV64, Int32, Int32, Int32, Int32, Val{EN}, Val{VR}})
                    @test length(ir_k) > 800 && !occursin("jl_f_throw", ir_k) && !occursin("alloca [", ir_k)
                    for FZ in ((8,), (8, 4))
                        ir_z = compile_ir(ES._useries_pencil_z_solve_kernel!,
                                          Tuple{CT, MT, MT, MT, VT, VT, VT, VT, DV64, CT, Int32,
                                                Val{true}, Val{(8, 2)}, Val{(8, 4)}, Val{FZ}, Val{TX}, Val{EN}, Val{VR}})
                        @test length(ir_z) > 1_500 && !occursin("jl_f_throw", ir_z) && !occursin("alloca [", ir_z)
                    end
                end
            end

            # 6d. Strategy (B) real-space separable SMEM convolution kernels (F32 & F64)
            for (VT, MT) in ((DV32, DM32), (DV64, DM64))
                ir_sum = compile_ir(ES._useries_sep_sum_kernel!, Tuple{DV64, VT, Int32})
                @test length(ir_sum) > 400 && !occursin("jl_f_throw", ir_sum)
                for neu in (false, true)
                    ir_xy = compile_ir(ES._useries_sep_xy_kernel!,
                                       Tuple{VT, VT, MT, MT, DV64, Int32, Int32, Int32, Int32, Val{neu}})
                    @test length(ir_xy) > 1_000 && !occursin("jl_f_throw", ir_xy) && !occursin("alloca [", ir_xy)
                end
                for en in (false, true)
                    ir_za = compile_ir(ES._useries_sep_z_accum_kernel!,
                                       Tuple{VT, VT, MT, DV64, Int32, Int32, Int32, Int32, Val{16}, Val{en}})
                    @test length(ir_za) > 1_000 && !occursin("jl_f_throw", ir_za) && !occursin("alloca [", ir_za)
                end
                ir_zd = compile_ir(ES._useries_sep_z_dot_kernel!,
                                   Tuple{DV64, VT, VT, MT, VT, Float64, Int32, Int32, Int32, Int32, Int32, Val{16}})
                @test length(ir_zd) > 1_000 && !occursin("jl_f_throw", ir_zd) && !occursin("alloca [", ir_zd)
            end
            ir_de = compile_ir(ES._useries_sep_add_diag_e_kernel!, Tuple{DV64})
            @test length(ir_de) > 200 && !occursin("jl_f_throw", ir_de)
        end
    end

    @testset "7. Zero Method Ambiguities & Clean Public API Coverage" begin
        ambs = Test.detect_ambiguities(ParticleDynamics; recursive=true)
        @test isempty(ambs)
        for sym in (:USERIES_TABLE1_C2, :USERIES_TABLE2_B2,
                    :USeriesSplit, :USeriesSpectral, :FastUSeriesSpectral32, :useries_spectral,
                    :USeriesDispersionSplit, :USeriesDispersionSpectral, :useries_dispersion_spectral,
                    :useries_bsa_bound, :useries_num_terms, :useries_solve_params, :solve_useries_c2_branch,
                    :useries_for_tolerance, :useries_error_estimate, :useries_dispersion_for_tolerance,
                    :coulomb_near_coefficients, :split_short_potential, :split_short_force,
                    :split_fourier, :split_fourier_derivative, :split_self_energy, :split_background, :split_cutoff,
                    :USeriesFactoredPlan, :refresh_useries_factored_plan!, :useries_factored_kspace_mul!,
                    :useries_factored_fft_convolve!,
                    :USeriesSeparablePlan, :refresh_useries_separable_plan!, :useries_separable_realspace_convolve!)
            @test isdefined(ES, sym)
            @test Base.Docs.hasdoc(ES, sym)
        end
    end
end
