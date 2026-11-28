module W2CompactFFTMCSplitGPUChecks
# GPU verification for Wave 2 CompactFFT MC Split Forward-Energy & Backward-Reuse Hooks:
#   1. `_compact_fft_fwd_solve_energy!` / `_compact_fft_z_fwd_energy!` / `_compact_fft_bwd_from_spec!`
#      (single & dual mesh, Float32 & Float64, energy-only & full-virial, across smooth & odd meshes)
#   2. Cold CUDA graph capture safety
#   3. Strict 0 B PTX `.local` spill invariant on all hot Float32 kernels
using Test, CUDA, LinearAlgebra, Random, ParticleDynamics
const ES = ParticleDynamics.Electrostatics
const NL = ParticleDynamics.NeighborLists

relerr(a, b) = norm(ComplexF64.(a) .- ComplexF64.(b)) / max(norm(ComplexF64.(b)), 1e-30)

@testset "Wave 2 CompactFFT MC Split Energy-Only & Backward-Reuse Hooks (GPU)" verbose=true begin
    @testset "1. Parity vs cuFFT (Single & Dual, Float32 & Float64, Energy & Virial)" begin
        meshes = ((36, 36, 36), (48, 48, 48), (63, 63, 63), (64, 64, 64), (64, 64, 48),
                  (80, 80, 80), (96, 96, 96), (120, 120, 120), (128, 128, 128))
        for mesh in meshes
            K1, K2, K3 = mesh
            K1h = K1 ÷ 2 + 1
            noct = ES._octant_modes(K1, K2, K3)
            nmodes = Int32(K1h * K2 * K3)
            mth, mbl = ES._launch1d(nmodes, 256)
            for T in (Float32, Float64)
                (T === Float64 && !(mesh in ((36, 36, 36), (48, 48, 48), (63, 63, 63), (64, 64, 48)))) && continue
                tol = T === Float64 ? 1e-13 : 2e-6
                rng = MersenneTwister(20262 + K1 * 17 + K2 * 31 + K3 * 7)
                grid0 = CuArray(T.(randn(rng, K1, K2, K3)))
                Gq = CuArray(T.(rand(rng, noct) .+ 0.1))
                Vcq = CuArray(T.(randn(rng, 6, noct)))
                Vc_nan = CUDA.fill(T(NaN), 6, noct)

                ws = ES.MeshWorkspace(T, mesh, false)
                copyto!(ws.grid, grid0); copyto!(ws.G, Gq); copyto!(ws.Vc, Vcq)
                mul!(ws.spec, ws.plan_fwd, ws.grid)
                spec_fwd_ref = Array(ws.spec)
                fill!(ws.acc, 0.0)
                @cuda threads=mth blocks=mbl ES._solve_kernel!(
                    ws.spec_flat, ws.G, ws.Vc, ws.acc, Int32(K1), Int32(K2), Int32(K3), Val(true))
                ES._c2r!(ws.grid, ws.plan_bwd, ws.spec)
                CUDA.synchronize()
                href = Array(ws.grid); aref = Array(ws.acc)

                p = ws.compact_fft
                @test p isa ES.CompactPencilFFTPlan

                # Single-mesh energy-only (NaN Vc proves zero Vc reads) + backward reuse
                copyto!(ws.grid, grid0)
                ES._compact_fft_fwd_solve_energy!(p, ws.grid_flat, ws.spec_flat, ws.G, Vc_nan, ws.acc, true; virial=false)
                CUDA.synchronize()
                ac_mc = Array(ws.acc)
                @test relerr(Array(ws.spec), spec_fwd_ref) < tol
                @test abs(ac_mc[1] - aref[1]) / max(abs(aref[1]), 1e-30) < tol
                @test all(iszero, ac_mc[2:7])

                fill!(ws.grid, T(NaN))
                ES._compact_fft_bwd_from_spec!(p, ws.grid_flat, ws.spec_flat, ws.G)
                CUDA.synchronize()
                @test relerr(Array(ws.grid), href) < tol

                # Split pre-XY + z_fwd_energy with virial=true
                copyto!(ws.grid, grid0)
                ES._compact_fft_fwd_single!(p, ws.grid_flat, ws.spec_flat)
                ES._compact_fft_z_fwd_energy!(p, ws.spec_flat, ws.G, ws.Vc, ws.acc, true; virial=true)
                CUDA.synchronize()
                @test relerr(Array(ws.spec), spec_fwd_ref) < tol
                @test relerr(Array(ws.acc), aref) < tol

                # Dual-mesh (B = 2)
                if mesh in ((48, 48, 48), (64, 64, 64), (64, 64, 48), (80, 80, 80), (96, 96, 96), (128, 128, 128))
                    dw = ES.DualMeshWorkspace(T, mesh)
                    grid2 = CuArray(T.(randn(rng, K1, K2, K3, 2)))
                    Gd = CuArray(T.(-0.5 .* (rand(rng, noct) .+ 0.1)))
                    Vcd = CuArray(T.(randn(rng, 6, noct)))

                    copyto!(dw.grid2, grid2); fill!(dw.acc, 0.0)
                    mul!(dw.spec2, dw.plan_fwd, dw.grid2)
                    spec2_fwd_ref = Array(dw.spec2)
                    @cuda threads=mth blocks=mbl ES._solve_dual_kernel!(
                        dw.spec_q_flat, dw.spec_d_flat, Gq, Vcq, Gd, Vcd, dw.acc,
                        Int32(K1), Int32(K2), Int32(K3), Val(true))
                    ES._c2r!(dw.grid2, dw.plan_bwd, dw.spec2)
                    CUDA.synchronize()
                    dref = Array(dw.grid2); daref = Array(dw.acc)

                    copyto!(dw.grid2, grid2)
                    ES._compact_fft_fwd_solve_energy_dual!(dw.compact_fft, dw.grid2_flat, dw.spec2_flat,
                                                           Gq, Vc_nan, Gd, Vc_nan, dw.acc, true; virial=false)
                    CUDA.synchronize()
                    dace = Array(dw.acc)
                    @test relerr(Array(dw.spec2), spec2_fwd_ref) < tol
                    @test abs(dace[1] - daref[1]) / max(abs(daref[1]), 1e-30) < tol
                    @test all(iszero, dace[2:7])

                    fill!(dw.grid2, T(NaN))
                    ES._compact_fft_bwd_from_spec_dual!(dw.compact_fft, dw.grid2_flat, dw.spec2_flat, Gq, Gd)
                    CUDA.synchronize()
                    @test relerr(Array(dw.grid2), dref) < tol

                    dw = nothing; grid2 = nothing; Gd = nothing; Vcd = nothing
                end
                ws = nothing; grid0 = nothing; Gq = nothing; Vcq = nothing; Vc_nan = nothing
                GC.gc(); CUDA.reclaim()
            end
        end
    end

    @testset "2. Cold CUDA Graph Capture & Strict 0 B PTX Local Spill Invariant (Float32)" begin
        for mesh in ((48, 48, 48), (64, 64, 64), (64, 64, 48), (80, 80, 80), (96, 96, 96), (128, 128, 128))
            K1, K2, K3 = mesh
            noct = ES._octant_modes(K1, K2, K3)
            dw = ES.DualMeshWorkspace(Float32, mesh)
            p = dw.compact_fft
            _, EVENX, FX, FY, FZ, TX, _, _ = typeof(p).parameters
            Gq = CUDA.ones(Float32, noct); Gd = CUDA.fill(-0.5f0, noct)
            Vc = CUDA.zeros(Float32, 6, noct)
            fill!(dw.grid2, 0.25f0)
            g = NL.capture_graph() do
                ES._compact_fft_fwd_solve_energy_dual!(p, dw.grid2_flat, dw.spec2_flat,
                                                       Gq, Vc, Gd, Vc, dw.acc, true; virial=false)
                ES._compact_fft_bwd_from_spec_dual!(p, dw.grid2_flat, dw.spec2_flat, Gq, Gd)
                nothing
            end
            exec = CUDA.instantiate(g)
            CUDA.launch(exec); CUDA.synchronize()
            @test all(isfinite, Array(dw.grid2))
            @test isfinite(Array(dw.acc)[1])

            for dual in (false, true), (en, vir) in ((true, false), (true, true))
                ksfe = @cuda launch=false ES._pencil_z_fwd_energy_kernel!(
                    dw.spec2_flat, Gq, Vc, Gd, Vc, dw.acc, p.tw_z,
                    Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX),
                    Val(en), Val(vir), Val(dual), Val(false))
                @test CUDA.memory(ksfe).local == 0
            end
            for dual in (false, true)
                ksbs = @cuda launch=false ES._pencil_z_bwd_from_spec_kernel!(
                    dw.spec2_flat, Gq, Gd, p.tw_z,
                    Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), Val(dual), Val(false))
                @test CUDA.memory(ksbs).local == 0
            end
            dw = nothing; Gq = nothing; Gd = nothing; Vc = nothing
            GC.gc(); CUDA.reclaim()
        end
    end
end

end # module W2CompactFFTMCSplitGPUChecks
