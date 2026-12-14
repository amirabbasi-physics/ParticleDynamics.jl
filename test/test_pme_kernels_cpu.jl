using Test
using ParticleDynamics
const ES = ParticleDynamics.Electrostatics
const WF = ParticleDynamics.Workflow

@testset "Fewest-PSWF C² Splits & B₂*g SI Windows (CPU)" begin
    @testset "1. Exact Legendre Series Algebra" begin
        # p(x) = x^4 - x^2 = (8/35)P_4 - (2/21)P_2 - (2/15)P_0  (vanishes at x = 0 to order 2)
        p = [-2.0 / 15.0, 0.0, -2.0 / 21.0, 0.0, 8.0 / 35.0]
        for x in (-0.9, -0.3, 0.0, 0.4, 1.0)
            @test isapprox(ES._leg_eval(p, x), x^4 - x^2; atol=1e-14)
        end
        dp = ES._leg_der(p)
        for x in (-0.8, 0.25, 0.9)
            @test isapprox(ES._leg_eval(dp, x), 4x^3 - 2x; atol=1e-13)
        end
        ip = ES._leg_int(p; lbnd=0.0)
        for x in (-0.7, 0.3, 1.0)
            @test isapprox(ES._leg_eval(ip, x), x^5 / 5 - x^3 / 3; atol=1e-14)
        end
        q2 = ES._leg_div_x2(p)
        for x in (-0.9, 0.0, 0.6, 1.0)
            @test isapprox(ES._leg_eval(q2, x), x^2 - 1.0; atol=1e-14)
        end
    end

    @testset "2. Fewest-PSWF C² Coulomb Split (ν = 1)" begin
        for (tol, c_ref) in ((1e-3, 9.50), (1e-4, 12.02), (1e-5, 14.52))
            c = ES.fewest_pswf_c2_coulomb_shape(tol)
            @test abs(c - c_ref) / c_ref < 0.015
            sp = ES.FewestPSWFC2Split(1.0, c)
            # C² cutoff vanishing: E_s(1) = E_s'(1) = E_s''(1) = 0
            @test abs(ES.clenshaw(Tuple(sp.es), 1.0)) < 1e-12
            @test abs(ES.clenshaw(Tuple(sp.des), 1.0)) < 5e-11
            w = sp.w_leg
            @test abs(ES._leg_eval(w, 0.0) - 1.0) < 1e-14
            @test abs(ES._leg_eval(w, 1.0)) < 1e-12
            @test abs(ES._leg_eval(ES._leg_der(w), 1.0)) < 1e-11
            # Smooth long_range_correction matches 1/r - E_s(r)/r and finite-difference force
            pc = ES.ProlateCorrection(sp)
            for r in (1e-4, 0.05, 0.35, 0.85, 0.999)
                corr, fcorr = ES.long_range_correction(pc, r * r)
                es_v = ES.clenshaw(Tuple(sp.es), 2.0 * r - 1.0)
                if r >= 0.05
                    @test isapprox(corr, (1.0 - es_v) / r; rtol=1e-10)
                    h = 1e-6
                    if r + h < 1.0
                        c_p = ES.long_range_correction(pc, (r + h)^2)[1]
                        c_m = ES.long_range_correction(pc, (r - h)^2)[1]
                        fd = -(c_p - c_m) / (2h * r)
                        @test isapprox(fcorr, fd; rtol=1e-6)
                    end
                end
            end
        end
    end

    @testset "3. Fewest-PSWF C² Dispersion Split (ν = 6, calibrated)" begin
        for tol in (1e-3, 1e-4, 1e-5)
            c = ES.fewest_pswf_c2_dispersion_shape(tol)
            sp = ES.FewestPSWFC2DispersionSplit(1.2, c)
            @test sp.tol_est <= 1.05 * tol
            # Verify R6(1) = R6'(1) = R6''(1) = 0
            _, R6, s6, ds6 = ES.fewest_pswf_c2_dispersion_profile(c)
            d1 = ES._leg_der(R6); d2 = ES._leg_der(d1)
            @test abs(ES._leg_eval(R6, 1.0)) < 1e-11
            @test abs(ES._leg_eval(d1, 1.0)) < 1e-10
            @test abs(ES._leg_eval(d2, 1.0)) < 1e-9
            # Smooth Φ₆(r) and force factor -(1/r) dΦ₆/dr consistency down to r -> 0
            rc = sp.cutoff
            for r in (1e-5, 0.05, 0.4, 0.9, 1.19)
                phi6, pf6 = ES.dispersion_long_range_correction(sp, r * r)
                @test isfinite(phi6) && isfinite(pf6) && phi6 > 0 && pf6 > 0
                if r >= 0.1
                    t = r / rc
                    @test isapprox(phi6, (1.0 - ES._leg_eval(R6, t)) / (r^6); rtol=1e-9)
                end
                h = 1e-6 * rc
                if r >= 1e-3 && r + h < rc
                    p_p = ES.dispersion_long_range_correction(sp, (r + h)^2)[1]
                    p_m = ES.dispersion_long_range_correction(sp, (r - h)^2)[1]
                    @test isapprox(pf6, -(p_p - p_m) / (2h * r); rtol=1e-6)
                elseif r < 1e-3
                    du = 1e-6 * rc^2
                    p_p = ES.dispersion_long_range_correction(sp, r * r + du)[1]
                    @test isapprox(pf6, -2.0 * (p_p - phi6) / du; rtol=1e-5)
                end
            end
        end
    end

    @testset "4. B₂*g SI Windows: Charge & Dipole Conservation, C² Smoothness, Stencil Parity" begin
        for (P, tol) in ((4, 1e-3), (5, 1e-4), (6, 1e-4), (6, 1e-5), (7, 1e-5), (8, 1e-6))
            w = ES.B2ProlateWindow(P, tol)
            # Exact Fourier zeros at non-zero integer multiples of 2π
            @test isapprox(ES.prolate_window_transform(w, 0.0), 1.0; atol=1e-12)
            for n in 1:3
                @test abs(ES.prolate_window_transform(w, 2pi * n)) < 1e-15
            end
            # Host Float64 and Float32 piecewise stencils
            st64 = ES.host_piecewise_stencil(w, Float64)
            st32 = ES.host_piecewise_stencil(w, Float32)
            max_s0_64 = 0.0; max_s1_64 = 0.0
            max_s0_32 = 0.0; max_s1_32 = 0.0
            max_w_err = 0.0; max_d_err = 0.0
            for u in range(0.0, 2.0; length=81)
                k0, ws, ds = ES.window_stencil(st64, u)
                k0_w, ws_only = ES.window_weights(st64, u)
                @test k0 == k0_w
                @test all(isapprox.(ws, ws_only; atol=1e-15))
                s0 = sum(ws)
                s1 = sum((k0 + j - 1 - u) * ws[j] for j in 1:P)
                max_s0_64 = max(max_s0_64, abs(s0 - 1.0))
                max_s1_64 = max(max_s1_64, abs(s1))
                # Parity with _window_node / _window_node_val (used by 16-lane line kernels)
                for j in 0:(P - 1)
                    kn, wn, dn = ES._window_node(st64, u, j)
                    knv, wnv = ES._window_node_val(st64, u, j)
                    @test kn == k0 && knv == k0
                    @test isapprox(wn, ws[j + 1]; atol=1e-14)
                    @test isapprox(wnv, ws[j + 1]; atol=1e-14)
                    @test isapprox(dn, ds[j + 1]; atol=1e-13)
                    # Exact host B₂*g reference
                    t = (k0 + j) - u
                    max_w_err = max(max_w_err, abs(wn - ES.b2_window_eval(w, t; deriv=0)))
                    max_d_err = max(max_d_err, abs(dn - (-ES.b2_window_eval(w, t; deriv=1))))
                end
                # Float32 conservation
                k32, ws32, _ = ES.window_stencil(st32, Float32(u))
                max_s0_32 = max(max_s0_32, abs(sum(Float64, ws32) - 1.0))
                max_s1_32 = max(max_s1_32, abs(sum((k32 + j - 1 - Float64(Float32(u))) * Float64(ws32[j]) for j in 1:P)))
            end
            @test max_s0_64 < 1e-12
            @test max_s1_64 < 1e-12
            @test max_w_err < 1e-10
            @test max_d_err < 5e-8
            @test max_s0_32 < 2e-6
            @test max_s1_32 < 2e-6
        end

        # Precision-aware selector guarantees Float32 Nyquist resolution across P = 4..10
        for P in 4:10, tol in (1e-2, 1e-3, 1e-4, 1e-5)
            w32 = ES.b2_window_for_precision(P, tol, Float32)
            @test ES.window_resolved(w32, Float32)
        end
    end

    @testset "5. Workflow Spec & GSD Settings Record Roundtrip (Legacy & B₂)" begin
        for kern in (:b2, :slepian)
            ef = ESP(coulomb_prefactor=138.935458, real_cutoff=1.0, tolerance=1e-4,
                     continuity=:c2, kernel=kern, mesh=(32, 32, 32))
            esp = electrostatics_spec(ef, Float64)
            @test (kern === :b2) ? (esp.split isa ES.FewestPSWFC2Split && esp.window isa ES.B2ProlateWindow) :
                                   (esp.split isa ES.C2ProlateSplit && esp.window isa ES.C2ProlateWindow)
            code = ES._settings_method_code(esp)
            @test code == (kern === :b2 ? 8.0 : 6.0)
            rec = Float64[1.0, code, esp.coulomb_prefactor, esp.relative_permittivity, esp.real_cutoff,
                          esp.split.shape, esp.window.order, esp.window.shape, 32, 32, 32,
                          esp.alias_order, 0.0, 64.0, 0.0]
            ef2 = WF.electrostatics_from_settings(rec)
            @test ef2 isa ESP && ef2.kernel === kern && ef2.order == esp.window.order
            esp2 = electrostatics_spec(ef2, Float64)
            @test typeof(esp2.split) === typeof(esp.split)
            @test typeof(esp2.window) === typeof(esp.window)
            @test isapprox(esp2.split.shape, esp.split.shape; rtol=1e-12)
            @test isapprox(esp2.window.shape, esp.window.shape; rtol=1e-12)

            df = DispersionESP(real_cutoff=1.0, tolerance=1e-4, kernel=kern, mesh=(36, 36, 36))
            dsp = dispersion_spec(df, Float64)
            @test (kern === :b2) ? (dsp.split isa ES.FewestPSWFC2DispersionSplit && dsp.window isa ES.B2ProlateWindow) :
                                   (dsp.split isa ES.C2ProlateDispersionSplit && dsp.window isa ES.C2ProlateWindow)
            dcode = ES._disp_settings_method_code(dsp)
            @test dcode == (kern === :b2 ? 5.0 : 3.0)
            drec = Float64[1.0, dcode, dsp.real_cutoff, dsp.split.shape, dsp.window.order,
                           dsp.window.shape, 36, 36, 36, dsp.alias_order, 64.0, 0.0, dsp.lb_switch_fraction]
            df2 = WF.dispersion_from_settings(drec)
            @test df2 isa DispersionESP && df2.kernel === kern && df2.order == dsp.window.order
            dsp2 = dispersion_spec(df2, Float64)
            @test typeof(dsp2.split) === typeof(dsp.split)
            @test typeof(dsp2.window) === typeof(dsp.window)
        end
    end
end
