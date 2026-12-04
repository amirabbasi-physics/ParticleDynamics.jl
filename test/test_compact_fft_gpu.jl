module CompactFFTGPUChecks
# GPU verification of the compact SMEM 3D FFT + fused spectral solve (<= 64^3,
# single and dual-mesh), tolerance-aware Float32 pair polynomials, and branchless
# PTX _to_fixed64 fixed-point force conversion.
using Test, CUDA, LinearAlgebra, Random, ParticleDynamics
const ES = ParticleDynamics.Electrostatics
const CP = ParticleDynamics.ClusterPairs
const NL = ParticleDynamics.NeighborLists

@testset "Compact 3D SMEM FFT, Tolerance-Aware Polynomials & _to_fixed64" verbose=true begin

    @testset "Compact FFT single + dual accuracy vs cuFFT (<= 64^3, even & odd)" begin
        for mesh in ((4, 5, 7), (28, 28, 28), (35, 35, 35), (45, 45, 45),
                     (48, 48, 48), (54, 54, 54), (60, 60, 60), (63, 63, 63),
                     (64, 64, 64), (63, 63, 54))
            K1, K2, K3 = mesh
            K1h = K1 ÷ 2 + 1
            for T in (Float32, Float64)
                p = ES.maybe_compact_fft_plan(T, mesh)
                if T === Float32
                    @test p !== nothing
                end
                p === nothing && continue
                rng = MersenneTwister(1000 + K1 * 7 + K2 * 13 + K3)
                noct = ES._octant_modes(K1, K2, K3)
                grid0 = CuArray(T.(randn(rng, K1, K2, K3)))
                Gq = CuArray(T.(rand(rng, noct) .+ 0.1))
                Vcq = CuArray(T.(randn(rng, 6, noct)))
                ws = ES.MeshWorkspace(T, mesh, false)
                @test ws.compact_fft !== nothing
                @test !ES.has_cufft_plans(ws)  # skips eager cuFFT allocation when CompactFFT handles mesh
                copyto!(ws.grid, grid0); copyto!(ws.G, Gq); copyto!(ws.Vc, Vcq)
                nmodes = Int32(K1h * K2 * K3)
                mth, mbl = ES._launch1d(nmodes, 256)

                # Reference cuFFT + _solve_kernel! (ENERGY=true)
                mul!(ws.spec, ws.plan_fwd, ws.grid)
                fill!(ws.acc, 0.0)
                @cuda threads=mth blocks=mbl ES._solve_kernel!(
                    ws.spec_flat, ws.G, ws.Vc, ws.acc, Int32(K1), Int32(K2), Int32(K3), Val(true))
                ES._c2r!(ws.grid, ws.plan_bwd, ws.spec)
                CUDA.synchronize()
                href = Array(ws.grid); aref = Array(ws.acc)

                # Compact FFT single (ENERGY=false and ENERGY=true)
                for en in (false, true)
                    copyto!(ws.grid, grid0)
                    ES._compact_fft_solve_single!(ws.compact_fft, ws.grid_flat, ws.spec_flat,
                                                  ws.G, ws.Vc, ws.acc, en)
                    CUDA.synchronize()
                    hc = Array(ws.grid)
                    rel_g = norm(Float64.(hc .- href)) / norm(Float64.(href))
                    @test rel_g < (T === Float64 ? 1e-13 : 2e-6)
                    if en
                        ac = Array(ws.acc)
                        rel_a = norm(ac .- aref) / max(norm(aref), 1e-30)
                        @test rel_a < (T === Float64 ? 1e-13 : 2e-6)
                    end
                end

                # Dual-mesh batched 2-field (ENERGY=true)
                dw = ES.DualMeshWorkspace(T, mesh)
                @test dw.compact_fft !== nothing
                @test !ES.has_cufft_plans(dw)
                grid2 = CuArray(T.(randn(rng, K1, K2, K3, 2)))
                Gd = CuArray(T.(rand(rng, noct) .+ 0.1))
                Vcd = CuArray(T.(randn(rng, 6, noct)))
                copyto!(dw.grid2, grid2); fill!(dw.acc, 0.0)
                mul!(dw.spec2, dw.plan_fwd, dw.grid2)
                @cuda threads=mth blocks=mbl ES._solve_dual_kernel!(
                    dw.spec_q_flat, dw.spec_d_flat, Gq, Vcq, Gd, Vcd, dw.acc,
                    Int32(K1), Int32(K2), Int32(K3), Val(true))
                ES._c2r!(dw.grid2, dw.plan_bwd, dw.spec2)
                CUDA.synchronize()
                dref = Array(dw.grid2); daref = Array(dw.acc)

                copyto!(dw.grid2, grid2)
                ES._compact_fft_solve_dual!(dw.compact_fft, dw.grid2_flat, dw.spec2_flat,
                                            Gq, Vcq, Gd, Vcd, dw.acc, true)
                CUDA.synchronize()
                dc = Array(dw.grid2); dac = Array(dw.acc)
                @test norm(Float64.(dc .- dref)) / norm(Float64.(dref)) < (T === Float64 ? 1e-13 : 2e-6)
                @test norm(dac .- daref) / max(norm(daref), 1e-30) < (T === Float64 ? 1e-13 : 2e-6)
            end
        end
        GC.gc(); CUDA.reclaim()
    end

    @testset "Compact FFT fallback rules, compact_fft kwarg & cold CUDA graph capture" begin
        @test ES.maybe_compact_fft_plan(Float32, (144, 144, 144)) !== nothing
        @test ES.maybe_compact_fft_plan(Float32, (288, 288, 288)) === nothing
        @test ES.maybe_compact_fft_plan(Float32, (22, 22, 22)) === nothing
        @test ES.maybe_compact_fft_plan(Float32, (3, 32, 32)) === nothing
        ws_ik = ES.MeshWorkspace(Float32, (32, 32, 32), true)
        @test ws_ik.compact_fft === nothing
        @test ES.has_cufft_plans(ws_ik)

        # Cold CUDA graph capture on 63^3 (opt-in > 48 KiB SMEM on SM 80+) without prior warmup
        ws63 = ES.MeshWorkspace(Float32, (63, 63, 63), false)
        @test !ES.has_cufft_plans(ws63)
        fill!(ws63.G, 1.0f0); fill!(ws63.grid, 0.25f0)
        g = NL.capture_graph() do
            ES._compact_fft_solve_single!(ws63.compact_fft, ws63.grid_flat, ws63.spec_flat,
                                          ws63.G, ws63.Vc, ws63.acc, false)
            nothing
        end
        exec = CUDA.instantiate(g)
        CUDA.launch(exec)
        CUDA.synchronize()
        @test all(isfinite, Array(ws63.grid))

        # Explicit compact_fft=true vs compact_fft=false solver constructor parity
        rng = MersenneTwister(2026)
        L = (4.0, 4.0, 4.0); N = 128
        rx = CuArray(Float32.(rand(rng, N) .* 4.0 .- 2.0))
        ry = CuArray(Float32.(rand(rng, N) .* 4.0 .- 2.0))
        rz = CuArray(Float32.(rand(rng, N) .* 4.0 .- 2.0))
        q = randn(rng, N); q .-= sum(q) / N; qd = CuArray(Float32.(q))
        spec = electrostatics_spec(ESP(coulomb_prefactor=138.935458, real_cutoff=0.9, tolerance=5e-4,
                                       continuity=:c2, mesh=(35, 35, 35)), Float32)
        s_comp = ES.ElectrostaticsSolver(spec, Float32, L, q, Tuple{Int32,Int32,Float64}[], Int32.(1:N); compact_fft=true)
        s_cufft = ES.ElectrostaticsSolver(spec, Float32, L, q, Tuple{Int32,Int32,Float64}[], Int32.(1:N); compact_fft=false)
        @test s_comp.compact_fft && s_comp.ws.compact_fft !== nothing && !ES.has_cufft_plans(s_comp.ws)
        @test !s_cufft.compact_fft && s_cufft.ws.compact_fft === nothing && ES.has_cufft_plans(s_cufft.ws)
        ord = CuArray(Int32.(1:N))
        ES.mesh_transform!(s_comp, rx, ry, rz, qd, true, ord)
        ES.mesh_transform!(s_cufft, rx, ry, rz, qd, true, ord)
        CUDA.synchronize()
        g_comp = Array(s_comp.ws.grid); a_comp = Array(s_comp.ws.acc)
        g_cufft = Array(s_cufft.ws.grid); a_cufft = Array(s_cufft.ws.acc)

        @test norm(Float64.(g_comp .- g_cufft)) / norm(Float64.(g_cufft)) < 1e-6
        @test norm(a_comp .- a_cufft) / max(norm(a_cufft), 1e-30) < 1e-6
        GC.gc(); CUDA.reclaim()
    end

    @testset "Tolerance-aware Float32 pair polynomials (Float64 untouched)" begin
        rc = 0.90
        c5 = ES.generalized_prolate_shape_for_tolerance(5e-4, 2)
        sp5 = ES.C2ProlateSplit(rc, c5)
        p32_auto = CP.coulomb_polynomial(sp5, 138.935458; T=Float32, cutoff=rc)
        p32_tight = CP.coulomb_polynomial(sp5, 138.935458; T=Float32, cutoff=rc, tol=1e-7)
        p64 = CP.coulomb_polynomial(sp5, 138.935458; T=Float64, cutoff=rc)
        @test length(p32_auto.pf) < length(p32_tight.pf)
        @test length(p32_auto.pf) <= 9
        # Polynomial accuracy vs Float64 reference
        xs = range(-1.0, 1.0, length=500)
        vref = [ES.clenshaw(p64.pf, x) for x in xs]
        vauto = [Float64(CP.horner(p32_auto.pf, Float32(x))) for x in xs]
        @test maximum(abs.(vauto .- vref)) / maximum(abs, vref) < 1e-6

        # Float64 stays exact (< 1e-11) on quadrature domain (t >= 1e-4)
        src = ES.ProlateCorrection(sp5)
        s_of(x) = (x + 1.0) * rc^2 / 2
        xs_q = range(-0.999, 1.0, length=500)
        vref_q = [ES.clenshaw(p64.pf, x) for x in xs_q]
        vexact_q = [ES.long_range_correction(src, s_of(x))[2] for x in xs_q]
        @test maximum(abs.(vref_q .- vexact_q)) / maximum(abs, vexact_q) < 1e-11

        # Dispersion split tolerance-aware reduction
        rc_d = 0.70
        cd = ES.generalized_prolate_shape_for_tolerance(1e-3, 2)
        spd = ES.C2ProlateDispersionSplit(rc_d, cd)
        d32_auto = CP.dispersion_polynomial(spd; T=Float32, cutoff=rc_d)
        d32_tight = CP.dispersion_polynomial(spd; T=Float32, cutoff=rc_d, tol=1e-7)
        d64 = CP.dispersion_polynomial(spd; T=Float64, cutoff=rc_d)
        @test length(d32_auto.pf) < length(d32_tight.pf)
        @test length(d32_auto.pf) <= 9
        dref = [ES.clenshaw(d64.pf, x) for x in xs]
        dauto = [Float64(CP.horner(d32_auto.pf, Float32(x))) for x in xs]
        @test maximum(abs.(dauto .- dref)) / maximum(abs, dref) < 1e-6
    end

    @testset "Branchless PTX _to_fixed64 edge cases & exact parity" begin
        function _to_fixed64_ref(f::Float32)
            s = f * CP.FIXED64_SCALE
            return isfinite(s) ? unsafe_trunc(Int64, round(clamp(s, -CP.FIXED64_CLAMP, CP.FIXED64_CLAMP))) : Int64(0)
        end
        function _k_fixed64!(out, inp)
            i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
            i <= length(inp) && (@inbounds out[i] = CP._to_fixed64(inp[i]))
            return
        end
        vals = Float32[
            0.0f0, -0.0f0, nextfloat(0.0f0), prevfloat(0.0f0),
            Float32(0.5 * 2.0^-30), Float32(-0.5 * 2.0^-30),
            Float32(1.5 * 2.0^-30), Float32(-1.5 * 2.0^-30),
            Float32(2.5 * 2.0^-30), Float32(-2.5 * 2.0^-30),
            1.0f0, -1.0f0, 123.456f0, -98765.43f0,
            Float32(2.0^29), Float32(-2.0^29), Float32(2.0^30), Float32(-2.0^30),
            prevfloat(Float32(2.0^30)), nextfloat(Float32(2.0^30)),
            Float32(2.0^31), Float32(-2.0^31), Float32(2.0^60), Float32(-2.0^60),
            Float32(2.0^97), Float32(-2.0^97), Float32(2.0^98), Float32(-2.0^98),
            floatmax(Float32), -floatmax(Float32), Inf32, -Inf32, NaN32, -NaN32,
        ]
        append!(vals, Float32.(randn(MersenneTwister(77), 4096) .* 500.0))
        d_in = CuArray(vals)
        d_out = CUDA.zeros(Int64, length(vals))
        @cuda threads=256 blocks=cld(length(vals), 256) _k_fixed64!(d_out, d_in)
        CUDA.synchronize()
        got = Array(d_out)
        expected = _to_fixed64_ref.(vals)
        @test got == expected
    end

end
end
