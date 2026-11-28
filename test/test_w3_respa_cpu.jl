module W3RespaCPUChecks
# CPU verification suite for Track W3-B (Reciprocal-Space Multiple Time Stepping:
# BAOAB-RESPA / r-RESPA, M >= 1, Automated Resonance Guard, EngineConfig, and
# algebraic impulse-RESPA math + static source constraint audit).
using Test, ParticleDynamics, LinearAlgebra, Statistics

const DE = ParticleDynamics.DeviceEngine

@testset "Track W3-B: RESPA Resonance Guard, Config & Math (CPU)" verbose=true begin

    @testset "1. check_respa_stability: Gold-Standard, Damped BAOAB & Unsafe Regimes" begin
        # 1a. Gold-standard 2 fs / 4 fs (M = 2) with H-constraints: safe for NVE, CSVR, NHC, BAOAB, GSM
        for integ in (:nve, :csvr, :nhc, :baoab, :gsm)
            rep = check_respa_stability(; dt=0.002, mts_mesh_interval=2, real_cutoff=0.90,
                                        integrator=integ, hydrogen_constrained=true, time_unit=:ps)
            @test rep isa RespaStabilityReport
            @test rep.safe
            @test rep.mts_interval == 2
            @test isapprox(rep.inner_dt, 0.002; atol=1e-15)
            @test isapprox(rep.outer_dt, 0.004; atol=1e-15)
            @test isapprox(rep.fastest_period, 0.0196; atol=1e-12)
            @test isapprox(rep.nyquist_limit, 0.0098; atol=1e-12)
            @test rep.regime === :safe_gold_standard
            @test !isempty(rep.recommendation)
            @test occursin("SAFE", sprint(show, rep))
        end

        # 1b. 4 fs / 8 fs HMR BAOAB at rc = 0.90 nm: safe damped BAOAB (Coulomb & LJPME at rc >= 0.85)
        rep_hmr = check_respa_stability(; dt=0.004, mts_mesh_interval=2, real_cutoff=0.90,
                                        integrator=:baoab, hydrogen_constrained=true,
                                        hmr_mass=3.0, dispersion=false, time_unit=:ps)
        @test rep_hmr.safe
        @test rep_hmr.regime === :safe_damped_baoab
        @test isapprox(rep_hmr.outer_dt, 0.008; atol=1e-15)
        @test isempty(rep_hmr.warnings)

        rep_hmr_disp = check_respa_stability(; dt=0.004, mts_mesh_interval=2, real_cutoff=0.90,
                                             integrator=:baoab, hydrogen_constrained=true,
                                             hmr_mass=3.0, dispersion=true, time_unit=:ps)
        @test rep_hmr_disp.safe
        @test rep_hmr_disp.regime === :safe_damped_baoab

        # 1c. 4 fs / 8 fs HMR BAOAB with short-cutoff LJPME (rc = 0.70 nm): UNSAFE due to (0.90/0.70)^3 stiffening
        rep_ljpme_bad = check_respa_stability(; dt=0.004, mts_mesh_interval=2, real_cutoff=0.70,
                                              integrator=:baoab, hydrogen_constrained=true,
                                              hmr_mass=3.0, dispersion=true, time_unit=:ps)
        @test !rep_ljpme_bad.safe
        @test rep_ljpme_bad.regime === :unsafe_resonance
        @test !isempty(rep_ljpme_bad.warnings)
        @test occursin("UNSAFE", sprint(show, rep_ljpme_bad))

        # 1d. 4 fs / 8 fs HMR with undamped/global integrators (NVE, CSVR, NHC): UNSAFE (> 5.0 fs)
        for integ in (:nve, :csvr, :nhc)
            rep_bad = check_respa_stability(; dt=0.004, mts_mesh_interval=2, real_cutoff=0.90,
                                            integrator=integ, hydrogen_constrained=true,
                                            hmr_mass=3.0, time_unit=:ps)
            @test !rep_bad.safe
            @test rep_bad.regime === :unsafe_resonance
            @test !isempty(rep_bad.warnings)
        end

        # 1e. Damped BAOAB above 8.5 fs outer_dt (e.g. 3 fs * 3 = 9 fs): UNSAFE
        rep_9fs = check_respa_stability(; dt=0.003, mts_mesh_interval=3, real_cutoff=0.95,
                                        integrator=:baoab, hydrogen_constrained=true,
                                        hmr_mass=3.0, time_unit=:ps)
        @test !rep_9fs.safe
        @test rep_9fs.regime === :unsafe_resonance

        # 1f. Caution regime: short-cutoff dispersion at 6 fs outer_dt with BAOAB (<= 6.5 fs, > 4.5 fs)
        rep_caut = check_respa_stability(; dt=0.002, mts_mesh_interval=3, real_cutoff=0.75,
                                         integrator=:baoab, hydrogen_constrained=true,
                                         dispersion=true, time_unit=:ps)
        @test rep_caut.safe
        @test rep_caut.regime === :caution_stiff_recip
        @test !isempty(rep_caut.warnings)

        # 1g. Unconstrained hydrogen bonds (T_min = 10 fs, Nyquist = 5 fs)
        rep_uh_nve_bad = check_respa_stability(; dt=0.002, mts_mesh_interval=2, real_cutoff=0.90,
                                               integrator=:nve, hydrogen_constrained=false, time_unit=:ps)
        @test !rep_uh_nve_bad.safe
        @test rep_uh_nve_bad.regime === :unsafe_resonance
        @test isapprox(rep_uh_nve_bad.fastest_period, 0.010; atol=1e-12)
        @test isapprox(rep_uh_nve_bad.nyquist_limit, 0.005; atol=1e-12)

        rep_uh_nve_ok = check_respa_stability(; dt=0.001, mts_mesh_interval=2, real_cutoff=0.90,
                                              integrator=:nve, hydrogen_constrained=false, time_unit=:ps)
        @test rep_uh_nve_ok.safe
        @test rep_uh_nve_ok.regime === :safe_gold_standard

        rep_uh_baoab_ok = check_respa_stability(; dt=0.0015, mts_mesh_interval=2, real_cutoff=0.90,
                                                integrator=:baoab, hydrogen_constrained=false, time_unit=:ps)
        @test rep_uh_baoab_ok.safe
        @test rep_uh_baoab_ok.regime === :safe_damped_baoab

        # 1h. Single timestep M = 1 (RESPA disabled)
        rep_m1 = check_respa_stability(; dt=0.002, mts_mesh_interval=1, integrator=:nve, time_unit=:ps)
        @test rep_m1.safe
        @test rep_m1.regime === :single_timestep
        @test rep_m1.outer_dt == rep_m1.inner_dt

        # 1i. Non-HMR 4 fs warning
        rep_nohmr = check_respa_stability(; dt=0.004, mts_mesh_interval=2, real_cutoff=0.90,
                                          integrator=:baoab, hydrogen_constrained=true, hmr_mass=1.0)
        @test rep_nohmr.safe
        @test any(w -> occursin("HMR", w), rep_nohmr.warnings)
    end

    @testset "2. Time Units (:ps, :fs, :reduced) & Input Validation" begin
        r_ps = check_respa_stability(; dt=0.002, mts_mesh_interval=2, integrator=:baoab, time_unit=:ps)
        r_fs = check_respa_stability(; dt=2.0, mts_mesh_interval=2, integrator=:baoab, time_unit=:fs)
        @test r_ps.safe == r_fs.safe
        @test r_ps.regime === r_fs.regime
        @test isapprox(r_ps.inner_dt * 1000.0, r_fs.inner_dt; rtol=1e-14)
        @test isapprox(r_ps.outer_dt * 1000.0, r_fs.outer_dt; rtol=1e-14)
        @test isapprox(r_ps.fastest_period * 1000.0, r_fs.fastest_period; rtol=1e-14)
        @test isapprox(r_ps.nyquist_limit * 1000.0, r_fs.nyquist_limit; rtol=1e-14)

        # Reduced LJ units
        r_red_ok = check_respa_stability(; dt=0.005, mts_mesh_interval=2, real_cutoff=2.5,
                                         integrator=:nve, time_unit=:reduced)
        @test r_red_ok.safe && r_red_ok.regime === :safe_gold_standard
        r_red_baoab = check_respa_stability(; dt=0.05, mts_mesh_interval=2, real_cutoff=2.5,
                                            integrator=:baoab, time_unit=:reduced)
        @test r_red_baoab.safe && r_red_baoab.regime === :safe_damped_baoab
        r_red_bad = check_respa_stability(; dt=0.05, mts_mesh_interval=2, real_cutoff=2.5,
                                          integrator=:nve, time_unit=:reduced)
        @test !r_red_bad.safe && r_red_bad.regime === :unsafe_resonance

        # Validation errors
        @test_throws ArgumentError check_respa_stability(; dt=0.0)
        @test_throws ArgumentError check_respa_stability(; dt=-0.002)
        @test_throws ArgumentError check_respa_stability(; dt=NaN)
        @test_throws ArgumentError check_respa_stability(; dt=0.002, mts_mesh_interval=0)
        @test_throws ArgumentError check_respa_stability(; dt=0.002, real_cutoff=-0.5)
        @test_throws ArgumentError check_respa_stability(; dt=0.002, hmr_mass=0.5)
        @test_throws ArgumentError check_respa_stability(; dt=0.002, time_unit=:ns)
        @test_throws ArgumentError check_respa_stability(; dt=0.002, integrator=:brownian)
        @test_throws ArgumentError check_respa_stability(; dt=0.002, integrator=:baoa)
        @test_throws ArgumentError check_respa_stability(; dt=0.002, integrator=:vv)
        @test_throws ArgumentError check_respa_stability(; dt=0.002, integrator=:unknown)
    end

    @testset "3. EngineConfig & respa_engine_config Fingerprinting" begin
        c1 = DE.EngineConfig()
        @test c1.mts_mesh_interval == 1
        c2 = DE.engine_config(; mts_mesh_interval=2)
        @test c2.mts_mesh_interval == 2
        @test c1 != c2
        @test hash(c1) != hash(c2)
        @test c2 == DE.EngineConfig(; mts_mesh_interval=2)
        @test hash(c2) == hash(DE.EngineConfig(; mts_mesh_interval=2))
        @test_throws ArgumentError DE.EngineConfig(; mts_mesh_interval=0)
        @test_throws ArgumentError DE.EngineConfig(; mts_mesh_interval=-2)

        # with_engine_config restores cleanly
        DE.with_engine_config(; mts_mesh_interval=3) do
            @test DE.engine_config().mts_mesh_interval == 3
        end
        @test DE.engine_config().mts_mesh_interval == 1

        # respa_engine_config strict vs non-strict
        cfg_ok = respa_engine_config(; mts_mesh_interval=2, dt=0.002, integrator=:baoab,
                                     real_cutoff=0.90, mesh_priority=true)
        @test cfg_ok isa DE.EngineConfig
        @test cfg_ok.mts_mesh_interval == 2
        @test cfg_ok.mesh_priority == true

        @test_throws ArgumentError respa_engine_config(; mts_mesh_interval=2, dt=0.004,
                                                       integrator=:nve, strict=true)
        @test_throws ArgumentError respa_engine_config(; mts_mesh_interval=2, dt=0.004,
                                                       integrator=:baoab, real_cutoff=0.70,
                                                       dispersion=true, hmr_mass=3.0, strict=true)
        cfg_override = respa_engine_config(; mts_mesh_interval=2, dt=0.004,
                                           integrator=:nve, strict=false)
        @test cfg_override.mts_mesh_interval == 2
    end

    @testset "4. Algebraic Impulse-RESPA Equivalence, Time-Reversibility & Symplectic Stability" begin
        # Coupled 2-frequency harmonic system U(x) = 0.5*k_fast*x^2 + 0.5*k_slow*x^2
        # Verify our exact boundary-restoring force-scaling protocol (f = F_fast + F_slow at
        # boundaries, pre-step += (M-1)*F_slow, internal outer = F_fast + M*F_slow,
        # post-step -= (M-1)*F_slow) is bit-equivalent to canonical operator-split r-RESPA.
        kf = 100.0; ks = 1.5; dt = 0.01; M = 3
        F_fast(x) = -kf * x
        F_slow(x) = -ks * x
        E_tot(x, v) = 0.5 * v^2 + 0.5 * (kf + ks) * x^2

        # Canonical operator-split r-RESPA macro-step
        function canonical_respa_macro(x, v, dt, M)
            v += 0.5 * (M * dt) * F_slow(x)
            for _ in 1:M
                v += 0.5 * dt * F_fast(x)
                x += dt * v
                v += 0.5 * dt * F_fast(x)
            end
            v += 0.5 * (M * dt) * F_slow(x)
            return x, v
        end

        # ParticleDynamics batch-boundary impulse protocol (K = n_macro * M steps)
        function engine_respa_batch(x, v, f, f_slow, dt, M, n_macro)
            K = n_macro * M
            for step_i in 1:K
                if step_i == 1
                    f += (M - 1) * f_slow
                end
                v += 0.5 * dt * f
                x += dt * v
                if step_i % M != 0
                    f = F_fast(x)
                    v += 0.5 * dt * f
                elseif step_i < K
                    f = F_fast(x) + M * F_slow(x)
                    v += 0.5 * dt * f
                else
                    f_slow = F_slow(x)
                    f = F_fast(x) + M * f_slow
                    v += 0.5 * dt * f
                    f -= (M - 1) * f_slow
                end
            end
            return x, v, f, f_slow
        end

        x0 = 1.25; v0 = -0.35
        xc, vc = x0, v0
        for _ in 1:50
            xc, vc = canonical_respa_macro(xc, vc, dt, M)
        end
        xe, ve, fe, fse = engine_respa_batch(x0, v0, F_fast(x0) + F_slow(x0), F_slow(x0), dt, M, 50)
        @test isapprox(xe, xc; atol=1e-12)
        @test isapprox(ve, vc; atol=1e-12)
        @test isapprox(fe, F_fast(xe) + F_slow(xe); atol=1e-13)
        @test isapprox(fse, F_slow(xe); atol=1e-14)

        # Exact time reversibility
        xb, vb, fb, fsb = engine_respa_batch(xe, -ve, fe, fse, dt, M, 50)
        @test isapprox(xb, x0; atol=1e-11)
        @test isapprox(vb, -v0; atol=1e-11)
        @test isapprox(fb, F_fast(x0) + F_slow(x0); atol=1e-11)

        # Bounded O(dt^2) shadow-energy oscillation with zero secular drift over 1000 macro-steps
        # plus exact 2nd-order convergence (dt -> dt/2 reduces max |dE| by ~4x)
        function max_energy_osc(dt_run, n_batches)
            E_ref = E_tot(x0, v0)
            x, v = x0, v0; f = F_fast(x0) + F_slow(x0); fs = F_slow(x0)
            md = 0.0
            for _ in 1:n_batches
                x, v, f, fs = engine_respa_batch(x, v, f, fs, dt_run, M, 5)
                md = max(md, abs(E_tot(x, v) - E_ref))
            end
            return md, E_ref
        end
        dE1, E0 = max_energy_osc(dt, 200)
        dE2, _ = max_energy_osc(0.5 * dt, 400)
        @test dE1 < 5e-3 * E0
        @test dE2 < 1.5e-3 * E0
        @test 3.5 < dE1 / dE2 < 4.5
    end

    @testset "5. Static Source & Constraint Audit (Track W3-B Owned Files)" begin
        root = dirname(@__DIR__)
        owned_src = [
            "src/electrostatics/mesh/GatherSmem.jl",
            "src/electrostatics/mesh/LineKernels.jl",
            "src/electrostatics/dual/DualGather.jl",
            "src/electrostatics/Solver.jl",
            "src/electrostatics/DispersionSolver.jl",
            "src/engine/cluster/ClusterSetup.jl",
            "src/engine/cluster/ClusterSchedule.jl",
            "src/engine/run/BatchCapture.jl",
            "src/engine/run/GraphCapture.jl",
            "src/engine/state/BatchScheduler.jl",
            "src/engine/state/EngineBuild.jl",
            "src/workflow/Respa.jl",
            "src/Workflow.jl",
            "src/ParticleDynamics.jl",
        ]
        for rel in owned_src
            p = joinpath(root, rel)
            lines = readlines(p)
            @test length(lines) <= 700
            for (ln, line) in enumerate(lines)
                code = split(line, '#'; limit=2)[1]
                @test !occursin("CUDA.@atomic", code)
                @test !occursin("@noinline", code)
            end
        end
        # No `ParticleDynamics.jl` in prose/docstrings/comments of new Respa.jl
        @test !occursin("ParticleDynamics.jl", read(joinpath(root, "src/workflow/Respa.jl"), String))
    end

end
end
