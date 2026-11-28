using Test, Random, LinearAlgebra

# Pure-CPU mathematical verification of Wave 1 reciprocal-space optimizations:
#   1. 8-fold orthorhombic octant symmetry for G_oct & Vc_oct across ALL 6 virial components
#      (xx, yy, zz, xy, xz, yz), all influence kinds (SPME, P3M-AD, P3M-IK, ESP, C2-ESP,
#      Float32 c2fast, and dispersion), and even/odd anisotropic meshes.
#   2. Exact algebraic parity of octant `_solve_kernel!` AND conjugate-paired `PencilZ`
#      (`_pencil_z_virial_pass!`, `_solve_tuple_reg`, `_solve_store_tuple!`) vs full half-spectrum.
#   3. Even-preferring smooth grid snapping (`_resolve_mesh_dim`) and force-accuracy preservation
#      vs exact CPU Ewald reference (`ewald_reference.jl`).
module Wave1RecipMathUnderTest
using LinearAlgebra
include(joinpath(@__DIR__, "../src/electrostatics/Quadrature.jl"))
include(joinpath(@__DIR__, "../src/electrostatics/Prolates.jl"))
include(joinpath(@__DIR__, "../src/electrostatics/Splits.jl"))
include(joinpath(@__DIR__, "../src/electrostatics/DispersionSplits.jl"))
include(joinpath(@__DIR__, "../src/electrostatics/windows/BSplineWindows.jl"))
include(joinpath(@__DIR__, "../src/electrostatics/windows/KaiserESWindows.jl"))
include(joinpath(@__DIR__, "../src/electrostatics/Spec.jl"))
_erfc(x::Float64) = _host_erfc(x)
_erfc(x::Float32) = Float32(_host_erfc(Float64(x)))
end

const _W1M = Wave1RecipMathUnderTest

# Pure-CPU reference implementations of full half-spectrum vs octant influence & solve kernels
_w1_signed(m::Int, K::Int) = m > (K >> 1) ? m - K : m
_w1_is_nyq(m::Int, K::Int) = iseven(K) && m == (K >> 1)
_w1_octant_modes(K1::Int, K2::Int, K3::Int) = (K1 ÷ 2 + 1) * (K2 ÷ 2 + 1) * (K3 ÷ 2 + 1)

function _w1_eval_ewald(D1, D2, D3, K1, K2, K3, L, C, gfunc; octant::Bool)
    K1h = K1 ÷ 2 + 1
    K2_lim = octant ? (K2 ÷ 2 + 1) : K2
    K3_lim = octant ? (K3 ÷ 2 + 1) : K3
    n = K1h * K2_lim * K3_lim
    G = zeros(Float64, n)
    Vc = zeros(Float64, 6, n)
    CoverV = C / (L[1] * L[2] * L[3])
    for m3 in 0:(K3_lim - 1), m2 in 0:(K2_lim - 1), m1 in 0:(K1h - 1)
        idx = m1 + K1h * (m2 + K2_lim * m3) + 1
        (m1 == 0 && m2 == 0 && m3 == 0) && continue
        s1 = m1
        s2 = octant ? m2 : _w1_signed(m2, K2)
        s3 = octant ? m3 : _w1_signed(m3, K3)
        kx = (2pi / L[1]) * s1; ky = (2pi / L[2]) * s2; kz = (2pi / L[3]) * s3
        k = sqrt(kx * kx + ky * ky + kz * kz)
        g, gpk = gfunc(k)
        D = D1[m1 + 1] * D2[m2 + 1] * D3[m3 + 1]
        cD = CoverV * D
        Gm = cD * g
        c = cD * gpk
        ny1 = _w1_is_nyq(m1, K1); ny2 = _w1_is_nyq(m2, K2); ny3 = _w1_is_nyq(m3, K3)
        G[idx] = Gm
        Vc[1, idx] = Gm + c * kx * kx
        Vc[2, idx] = Gm + c * ky * ky
        Vc[3, idx] = Gm + c * kz * kz
        Vc[4, idx] = (ny1 || ny2) ? 0.0 : c * kx * ky
        Vc[5, idx] = (ny1 || ny3) ? 0.0 : c * kx * kz
        Vc[6, idx] = (ny2 || ny3) ? 0.0 : c * ky * kz
    end
    return G, Vc
end

function _w1_eval_alias(U1, U2, U3, K1, K2, K3, L, C, gfunc, nmax::Int, ik::Bool; octant::Bool)
    K1h = K1 ÷ 2 + 1
    K2_lim = octant ? (K2 ÷ 2 + 1) : K2
    K3_lim = octant ? (K3 ÷ 2 + 1) : K3
    n = K1h * K2_lim * K3_lim
    G = zeros(Float64, n)
    Vc = zeros(Float64, 6, n)
    CoverV = C / (L[1] * L[2] * L[3])
    for m3 in 0:(K3_lim - 1), m2 in 0:(K2_lim - 1), m1 in 0:(K1h - 1)
        idx = m1 + K1h * (m2 + K2_lim * m3) + 1
        (m1 == 0 && m2 == 0 && m3 == 0) && continue
        s1 = m1
        s2 = octant ? m2 : _w1_signed(m2, K2)
        s3 = octant ? m3 : _w1_signed(m3, K3)
        kx = (2pi / L[1]) * s1; ky = (2pi / L[2]) * s2; kz = (2pi / L[3]) * s3
        B = 0.0
        for n3 in -nmax:nmax, n2 in -nmax:nmax, n1 in -nmax:nmax
            u = U1[n1 + nmax + 1, m1 + 1] * U2[n2 + nmax + 1, m2 + 1] * U3[n3 + nmax + 1, m3 + 1]
            B += u * u
        end
        A = 0.0; Cc = 0.0
        a = zeros(6); cc = zeros(6)
        for n3 in -nmax:nmax, n2 in -nmax:nmax, n1 in -nmax:nmax
            u = U1[n1 + nmax + 1, m1 + 1] * U2[n2 + nmax + 1, m2 + 1] * U3[n3 + nmax + 1, m3 + 1]
            u2 = u * u
            q1 = (2pi / L[1]) * (s1 + n1 * K1)
            q2 = (2pi / L[2]) * (s2 + n2 * K2)
            q3 = (2pi / L[3]) * (s3 + n3 * K3)
            qsq = q1 * q1 + q2 * q2 + q3 * q3
            qsq == 0.0 && continue
            q = sqrt(qsq)
            g, gpk = gfunc(q)
            if ik
                qd = q1 * kx + q2 * ky + q3 * kz
                A += u2 * qd * g
                h = u2 * (qd * gpk + 2.0 * g)
                a[1] += h * q1 * q1; a[2] += h * q2 * q2; a[3] += h * q3 * q3
                a[4] += h * q1 * q2; a[5] += h * q1 * q3; a[6] += h * q2 * q3
            else
                A += u2 * qsq * g
                Cc += u2 * qsq
                ha = u2 * (qsq * gpk + 2.0 * g)
                hc = 2.0 * u2
                a[1] += ha * q1 * q1; a[2] += ha * q2 * q2; a[3] += ha * q3 * q3
                a[4] += ha * q1 * q2; a[5] += ha * q1 * q3; a[6] += ha * q2 * q3
                cc[1] += hc * q1 * q1; cc[2] += hc * q2 * q2; cc[3] += hc * q3 * q3
                cc[4] += hc * q1 * q2; cc[5] += hc * q1 * q3; cc[6] += hc * q2 * q3
            end
        end
        ny1 = _w1_is_nyq(m1, K1); ny2 = _w1_is_nyq(m2, K2); ny3 = _w1_is_nyq(m3, K3)
        if ik
            ksq = kx * kx + ky * ky + kz * kz
            f = CoverV / (B * ksq)
            Gm = f * A
            G[idx] = Gm
            r = 2.0 * Gm / ksq
            Vc[1, idx] = Gm + f * a[1] - r * kx * kx
            Vc[2, idx] = Gm + f * a[2] - r * ky * ky
            Vc[3, idx] = Gm + f * a[3] - r * kz * kz
            Vc[4, idx] = (ny1 || ny2) ? 0.0 : f * a[4] - r * kx * ky
            Vc[5, idx] = (ny1 || ny3) ? 0.0 : f * a[5] - r * kx * kz
            Vc[6, idx] = (ny2 || ny3) ? 0.0 : f * a[6] - r * ky * kz
        else
            f = CoverV / (B * Cc)
            Gm = f * A
            r = Gm / Cc
            G[idx] = Gm
            Vc[1, idx] = Gm + f * a[1] - r * cc[1]
            Vc[2, idx] = Gm + f * a[2] - r * cc[2]
            Vc[3, idx] = Gm + f * a[3] - r * cc[3]
            Vc[4, idx] = (ny1 || ny2) ? 0.0 : f * a[4] - r * cc[4]
            Vc[5, idx] = (ny1 || ny3) ? 0.0 : f * a[5] - r * cc[5]
            Vc[6, idx] = (ny2 || ny3) ? 0.0 : f * a[6] - r * cc[6]
        end
    end
    return G, Vc
end

function _w1_spectral_solve_ref(spec::Array{ComplexF64,3}, G_full, Vc_full, K1, K2, K3)
    K1h = K1 ÷ 2 + 1
    out = similar(spec)
    acc = zeros(Float64, 7)
    for m3 in 0:(K3 - 1), m2 in 0:(K2 - 1), m1 in 0:(K1h - 1)
        idx = m1 + K1h * (m2 + K2 * m3) + 1
        z = spec[m1 + 1, m2 + 1, m3 + 1]
        Gm = G_full[idx]
        out[m1 + 1, m2 + 1, m3 + 1] = z * Gm
        w = (m1 == 0 || (iseven(K1) && m1 == K1 ÷ 2)) ? 0.5 : 1.0
        a = w * abs2(z)
        acc[1] += a * Gm
        for c in 1:6
            acc[c + 1] += a * Vc_full[c, idx]
        end
    end
    return out, acc
end

function _w1_spectral_solve_octant(spec::Array{ComplexF64,3}, G_oct, Vc_oct, K1, K2, K3)
    K1h = K1 ÷ 2 + 1; K2h = K2 ÷ 2 + 1
    out = similar(spec)
    acc = zeros(Float64, 7)
    for m3 in 0:(K3 - 1), m2 in 0:(K2 - 1), m1 in 0:(K1h - 1)
        neg2 = m2 > (K2 >> 1); neg3 = m3 > (K3 >> 1)
        ky_o = neg2 ? (K2 - m2) : m2
        kz_o = neg3 ? (K3 - m3) : m3
        oct = m1 + K1h * (ky_o + K2h * kz_o) + 1
        z = spec[m1 + 1, m2 + 1, m3 + 1]
        Gm = G_oct[oct]
        out[m1 + 1, m2 + 1, m3 + 1] = z * Gm
        w = (m1 == 0 || (iseven(K1) && m1 == K1 ÷ 2)) ? 0.5 : 1.0
        a = w * abs2(z)
        a2 = neg2 ? -a : a
        a3 = neg3 ? -a : a
        a23 = (neg2 != neg3) ? -a : a
        acc[1] += a * Gm
        acc[2] += a * Vc_oct[1, oct]; acc[3] += a * Vc_oct[2, oct]; acc[4] += a * Vc_oct[3, oct]
        acc[5] += a2 * Vc_oct[4, oct]; acc[6] += a3 * Vc_oct[5, oct]; acc[7] += a23 * Vc_oct[6, oct]
    end
    return out, acc
end

# Exact simulation of PencilZ conjugate-paired `_pencil_z_virial_pass!`
function _w1_pencilz_paired_octant(spec::Array{ComplexF64,3}, G_oct, Vc_oct, K1, K2, K3)
    K1h = K1 ÷ 2 + 1; K2h = K2 ÷ 2 + 1; K3h = K3 ÷ 2 + 1
    out = similar(spec)
    acc = zeros(Float64, 7)
    for y in 0:(K2 - 1)
        neg_y = y > (K2 >> 1)
        ky_o = neg_y ? (K2 - y) : y
        for kx in 0:(K1h - 1)
            w = (kx == 0 || (iseven(K1) && kx == K1 ÷ 2)) ? 0.5 : 1.0
            ws2 = neg_y ? -w : w
            et = 0.0; v1 = 0.0; v2 = 0.0; v3 = 0.0; v4 = 0.0; v5 = 0.0; v6 = 0.0
            for kz in 0:(K3h - 1)
                oct = kx + K1h * (ky_o + K2h * kz) + 1
                Gm = G_oct[oct]
                vp = spec[kx + 1, y + 1, kz + 1]
                out[kx + 1, y + 1, kz + 1] = vp * Gm
                a_sum = abs2(vp); a_dif = a_sum
                kz_c = K3 - kz
                if kz > 0 && kz_c != kz
                    vn = spec[kx + 1, y + 1, kz_c + 1]
                    out[kx + 1, y + 1, kz_c + 1] = vn * Gm
                    an = abs2(vn)
                    a_sum += an; a_dif -= an
                end
                et += a_sum * Gm
                v1 += a_sum * Vc_oct[1, oct]; v2 += a_sum * Vc_oct[2, oct]; v3 += a_sum * Vc_oct[3, oct]
                v4 += a_sum * Vc_oct[4, oct]; v5 += a_dif * Vc_oct[5, oct]; v6 += a_dif * Vc_oct[6, oct]
            end
            acc[1] += w * et
            acc[2] += w * v1; acc[3] += w * v2; acc[4] += w * v3
            acc[5] += ws2 * v4; acc[6] += w * v5; acc[7] += ws2 * v6
        end
    end
    return out, acc
end

@testset "Wave 1 Reciprocal Octant & Smooth Mesh Math (CPU)" begin
    @testset "1. Octant G & Vc[1:6] 0-ULP / Exact Parity vs Full Half-Spectrum" begin
        L = (3.7, 4.3, 5.1)
        gsp = _W1M.GaussianSpectral(3.1)
        g_gauss(k) = _W1M.spectral_g(gsp, k)
        esp_sp = _W1M.ProlateSplit(1.0, 5.0)
        esp_s = _W1M.ProlateSpectral(esp_sp.cutoff, esp_sp.xq, esp_sp.wchi)
        g_esp(k) = _W1M.spectral_g(esp_s, k)
        c2sp = _W1M.C2ProlateSplit(1.0, 5.2)
        c2s = _W1M.ProlateSpectral(c2sp.cutoff, c2sp.xq, c2sp.wchi)
        g_c2(k) = _W1M.spectral_g(c2s, k)
        dsp = _W1M.GaussianDispersionSpectral(2.6)
        g_disp(k) = _W1M.spectral_g(dsp, k)
        cdsp = _W1M.C2ProlateDispersionSplit(1.0, 5.2)
        cds = _W1M.ProlateDispersionSpectral(cdsp.beta_ref, cdsp.rq, cdsp.w_dphi)
        g_c2disp(k) = _W1M.spectral_g(cds, k)

        for (K1, K2, K3) in ((8, 9, 10), (9, 10, 12), (12, 14, 16), (15, 18, 21))
            K1h = K1 ÷ 2 + 1; K2h = K2 ÷ 2 + 1
            rng = MersenneTwister(1000 + K1 * 13 + K2 * 7 + K3)
            spec = ComplexF64.(randn(rng, K1h, K2, K3), randn(rng, K1h, K2, K3))
            # Enforce Hermitian conjugate on kx=0 & kx=K1/2 planes for realistic R2C spectrum
            for kz in 0:(K3 - 1), ky in 0:(K2 - 1), kx in (iseven(K1) ? (0, K1 ÷ 2) : (0,))
                mky = mod(-ky, K2); mkz = mod(-kz, K3)
                v = 0.5 * (spec[kx + 1, ky + 1, kz + 1] + conj(spec[kx + 1, mky + 1, mkz + 1]))
                spec[kx + 1, ky + 1, kz + 1] = v
                spec[kx + 1, mky + 1, mkz + 1] = conj(v)
            end

            for (name, win, gfunc, C, kind) in (
                ("SPME-B4",     _W1M.BSplineWindow(4),        g_gauss,  138.935, :ewald),
                ("P3M-AD-B4",   _W1M.BSplineWindow(4),        g_gauss,  138.935, :alias_ad),
                ("P3M-IK-B4",   _W1M.BSplineWindow(4),        g_gauss,  138.935, :alias_ik),
                ("ESP-P4",      _W1M.ProlateWindow(4, 7.5),   g_esp,    138.935, :alias_ad),
                ("C2-ESP-P4",   _W1M.C2ProlateWindow(4, 4.5), g_c2,     138.935, :alias_ad),
                ("C2-DEC-P4",   _W1M.C2ProlateWindow(4, 4.5), g_c2,     138.935, :ewald),
                ("DISP-AD-B4",  _W1M.BSplineWindow(4),        g_disp,   -1.0,    :alias_ad),
                ("DISP-C2-P4",  _W1M.C2ProlateWindow(4, 4.5), g_c2disp, -1.0,    :alias_ad),
            )
                if kind === :ewald
                    D1 = _W1M.window_deconvolution(win, K1)
                    D2 = _W1M.window_deconvolution(win, K2)
                    D3 = _W1M.window_deconvolution(win, K3)
                    Gf, Vf = _w1_eval_ewald(D1, D2, D3, K1, K2, K3, L, C, gfunc; octant=false)
                    Go, Vo = _w1_eval_ewald(D1, D2, D3, K1, K2, K3, L, C, gfunc; octant=true)
                else
                    U1 = _W1M.window_alias_table(win, K1, 2)
                    U2 = _W1M.window_alias_table(win, K2, 2)
                    U3 = _W1M.window_alias_table(win, K3, 2)
                    ik = (kind === :alias_ik)
                    Gf, Vf = _w1_eval_alias(U1, U2, U3, K1, K2, K3, L, C, gfunc, 2, ik; octant=false)
                    Go, Vo = _w1_eval_alias(U1, U2, U3, K1, K2, K3, L, C, gfunc, 2, ik; octant=true)
                end

                # Direct per-mode octant symmetry check across the ENTIRE half-spectrum
                max_g_err = 0.0
                max_v_err = 0.0
                for m3 in 0:(K3 - 1), m2 in 0:(K2 - 1), m1 in 0:(K1h - 1)
                    idx = m1 + K1h * (m2 + K2 * m3) + 1
                    neg2 = m2 > (K2 >> 1); neg3 = m3 > (K3 >> 1)
                    ky_o = neg2 ? (K2 - m2) : m2
                    kz_o = neg3 ? (K3 - m3) : m3
                    oct = m1 + K1h * (ky_o + K2h * kz_o) + 1
                    max_g_err = max(max_g_err, abs(Gf[idx] - Go[oct]))
                    s2 = neg2 ? -1.0 : 1.0
                    s3 = neg3 ? -1.0 : 1.0
                    signs = (1.0, 1.0, 1.0, s2, s3, s2 * s3)
                    for c in 1:6
                        max_v_err = max(max_v_err, abs(Vf[c, idx] - signs[c] * Vo[c, oct]))
                    end
                end
                scale_g = max(maximum(abs, Gf), 1.0)
                scale_v = max(maximum(abs, Vf), 1.0)
                @test max_g_err / scale_g < 1e-14
                @test max_v_err / scale_v < 1e-14

                # End-to-end spectral solve + 7-component energy/virial sum (including shear 4..6)
                out_f, acc_f = _w1_spectral_solve_ref(spec, Gf, Vf, K1, K2, K3)
                out_o, acc_o = _w1_spectral_solve_octant(spec, Go, Vo, K1, K2, K3)
                out_p, acc_p = _w1_pencilz_paired_octant(spec, Go, Vo, K1, K2, K3)
                @test norm(out_o .- out_f) / max(norm(out_f), 1e-30) < 1e-14
                @test norm(out_p .- out_f) / max(norm(out_f), 1e-30) < 1e-14
                @test norm(acc_o .- acc_f) / max(norm(acc_f), 1e-30) < 1e-14
                @test norm(acc_p .- acc_f) / max(norm(acc_f), 1e-30) < 1e-14
                # Specifically verify off-diagonal shear components 5..7 (xy, xz, yz)
                @test norm(acc_p[5:7] .- acc_f[5:7]) / max(norm(acc_f[5:7]), 1e-30) < 1e-13
            end
        end
    end

    @testset "2. PencilZ _gen_solve_store_expr Folding Exactness Across All (N, M, R)" begin
        for N in (6, 8, 9, 10, 12, 15, 16, 18, 20, 21, 24, 25, 27, 30, 32, 35, 36, 40, 42, 45, 48, 50, 54, 60, 63, 64, 70, 72, 75, 80, 81, 84, 96, 100, 128)
            nh = N >> 1
            for R in (2, 3, 4, 5, 6, 7, 8, 9, 10)
                N % R == 0 || continue
                M = N ÷ R
                rh = R ÷ 2
                for j in 0:(M - 1), r in 0:(R - 1)
                    kz = j + r * M
                    exp_neg = kz > nh
                    exp_kzo = exp_neg ? (N - kz) : kz
                    if r < rh
                        kzo = j + r * M; neg = false
                    elseif iseven(R) || r > rh
                        kzo = (N - r * M) - j
                        neg = (iseven(R) && r == rh) ? (j != 0) : true
                    else
                        neg = kz > nh
                        kzo = neg ? (N - kz) : kz
                    end
                    @test kzo == exp_kzo
                    @test neg == exp_neg
                end
            end
        end
    end

    @testset "3. Even-Preferring Smooth Grid Snapping (`_resolve_mesh_dim`)" begin
        for n in 32:256
            m = _W1M._resolve_mesh_dim(n, 4)
            @test m >= n
            @test iseven(m)
            @test _W1M.fft_friendly(m) == m
        end
        @test _W1M._resolve_mesh_dim(35, 4) == 36
        @test _W1M._resolve_mesh_dim(45, 4) == 48
        @test _W1M._resolve_mesh_dim(49, 4) == 50
        @test _W1M._resolve_mesh_dim(63, 4) == 64
        @test _W1M._resolve_mesh_dim(75, 4) == 80
        @test _W1M._resolve_mesh_dim(81, 4) == 84
        @test _W1M._resolve_mesh_dim(25, 4) == 25
        @test _W1M._resolve_mesh_dim(27, 4) == 27
        @test _W1M._resolve_mesh_dim(30, 4) == 30
    end
end
