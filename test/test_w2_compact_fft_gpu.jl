module Wave2CompactFFTGPUChecks
# Comprehensive GPU verification for Wave 2 CompactFFT optimizations:
#   - Hardware-general dynamic SMEM/occupancy planner (no hardcoded GPU SMEM caps)
#   - Ultra-fused XY2BCF (fused X1 G2S + fused R2C+Y1 + fused C2R+X1 + coalesced store)
#   - Overlapped 7-barrier XY15 forward (conjugate-pair unpack + Y chunk overlap)
#     and fused C2R+X1 XY15 backward
#   - Optimized PencilZ (CUDA.Const, hoisted weight, native-precision inner accumulators)
#   - Float32 & Float64, single & dual, plain / energy-only / full energy+virial parity vs cuFFT
#   - Cold CUDA graph capture & end-to-end dual-mesh solver toggle parity
using Test, CUDA, LinearAlgebra, Random, ParticleDynamics
const ES = ParticleDynamics.Electrostatics
const NL = ParticleDynamics.NeighborLists

function _hermitian_symmetric_G(rng, ::Type{T}, K1h::Int, K2::Int, K3::Int; sign::Real=1.0) where {T}
    G = Array{T}(undef, K1h, K2, K3)
    @inbounds for kz in 0:(K3 - 1), ky in 0:(K2 - 1), kx in 0:(K1h - 1)
        G[kx + 1, ky + 1, kz + 1] = T(sign * (rand(rng) + 0.1))
    end
    @inbounds for kz in 0:(K3 - 1), ky in 0:(K2 - 1)
        mky = mod(-ky, K2)
        mkz = mod(-kz, K3)
        for kx in (0, K1h - 1)
            v = T(0.5) * (G[kx + 1, ky + 1, kz + 1] + G[kx + 1, mky + 1, mkz + 1])
            G[kx + 1, ky + 1, kz + 1] = v
            G[kx + 1, mky + 1, mkz + 1] = v
        end
    end
    return CuArray(vec(G))
end

@testset "Wave 2 CompactFFT Optimization & Hardware-General Planner" verbose=true begin

    @testset "Dynamic SMEM planner & hardware-general adaptation" begin
        dev = CUDA.device()
        per_sm = Int(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR))
        optin = Int(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN))
        std_blk = Int(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK))
        max_bytes, two_blk_cap, max_thr_sm, regs_sm = ES._device_smem_caps()
        @test max_bytes == max(optin, std_blk) - ES._COMPACT_FFT_STATIC_HEADROOM
        @test two_blk_cap == min(max_bytes, (per_sm ÷ 2) - ES._COMPACT_FFT_STATIC_HEADROOM)
        @test max_thr_sm >= 512
        @test regs_sm >= 32768

        # Plan tier selection (unified CompactPencilFFTPlan across all meshes)
        p36 = ES.maybe_compact_fft_plan(Float32, (36, 36, 36))
        @test p36 isa ES.CompactPencilFFTPlan && typeof(p36).parameters[8] == 3
        p63 = ES.maybe_compact_fft_plan(Float32, (63, 63, 63))
        @test p63 isa ES.CompactPencilFFTPlan && typeof(p63).parameters[8] == 4
        p48_64 = ES.maybe_compact_fft_plan(Float64, (48, 48, 48))
        @test p48_64 isa ES.CompactPencilFFTPlan && typeof(p48_64).parameters[8] in (2, 3)
        for m in ((40, 40, 40), (42, 42, 42), (48, 48, 48), (54, 54, 54),
                  (60, 60, 60), (64, 64, 64), (72, 72, 72), (80, 80, 80),
                  (96, 96, 96), (100, 100, 100), (120, 120, 120), (128, 128, 128))
            p = ES.maybe_compact_fft_plan(Float32, m)
            @test p isa ES.CompactPencilFFTPlan
            @test p.smem_xy <= max_bytes
            @test p.smem_z <= max_bytes
        end

        # Verify graceful adaptation under smaller synthetic max_bytes budgets (e.g. Turing / small-SMEM GPU)
        fx80 = ES._compact_fft_factors(40)
        fy80 = ES._compact_fft_factors(80)
        p_turing = ES._build_compact_pencil_plan(Float32, (80, 80, 80), true, fx80, fy80, fy80, 42_000)
        @test p_turing isa ES.CompactPencilFFTPlan
        @test typeof(p_turing).parameters[8] == 2  # XYMODE=2 (XY15 = 39,680 B <= 42,000 B)
        @test p_turing.smem_xy <= 42_000

        p_tiny = ES._build_compact_pencil_plan(Float32, (80, 80, 80), true, fx80, fy80, fy80, 28_000)
        @test p_tiny isa ES.CompactPencilFFTPlan
        @test typeof(p_tiny).parameters[8] == 0    # XYMODE=0 (5-kernel pencil fallback)
        @test p_tiny.smem_x <= 28_000 && p_tiny.smem_y <= 28_000 && p_tiny.smem_z <= 28_000
    end

    @testset "Full parity vs cuFFT: single/dual, Float32/Float64, plain/en-only/en+vir, signed LJPME G" begin
        meshes = (
            # Single-stage radices (length(FX)==1, length(FY)==1, length(FZ)==1)
            (4, 5, 7), (8, 6, 8), (12, 12, 12), (16, 10, 9),
            # Small & medium even-K1 (even & odd K1_fft)
            (30, 30, 30), (36, 36, 36), (40, 40, 40), (42, 42, 42),
            (48, 48, 48), (54, 54, 54), (60, 60, 60), (64, 64, 64),
            # Odd-K1 meshes
            (35, 35, 35), (45, 45, 45), (63, 63, 63),
            # Large meshes (XY2BCF 1-blk, XY15 2-blk & 1-blk, 5-kernel pencil)
            (70, 70, 70), (72, 72, 72), (80, 80, 80),
            (96, 96, 96), (100, 100, 100), (120, 120, 120), (128, 128, 128),
            # Anisotropic / multi-stage meshes
            (36, 48, 60), (48, 60, 80), (48, 72, 108),
        )
        for mesh in meshes
            K1, K2, K3 = mesh
            K1h = K1 ÷ 2 + 1
            nmodes = Int32(K1h * K2 * K3)
            mth, mbl = ES._launch1d(nmodes, 256)
            for T in (Float32, Float64)
                tol = T === Float64 ? 1e-13 : 2e-6
                p = ES.maybe_compact_fft_plan(T, mesh)
                @test p !== nothing
                rng = MersenneTwister(20261123 + K1 * 19 + K2 * 37 + K3 * 11)

                noct = ES._octant_modes(K1, K2, K3)
                grid0 = CuArray(T.(randn(rng, K1, K2, K3)))
                Gq = CuArray(T.(rand(rng, noct) .+ 0.1))
                Vcq = CuArray(T.(randn(rng, 6, noct)))
                Vc_nan = CUDA.fill(T(NaN), 6, noct)

                ws = ES.MeshWorkspace(T, mesh, false)
                copyto!(ws.grid, grid0); copyto!(ws.G, Gq); copyto!(ws.Vc, Vcq)
                mul!(ws.spec, ws.plan_fwd, ws.grid); fill!(ws.acc, 0.0)
                @cuda threads=mth blocks=mbl ES._solve_kernel!(
                    ws.spec_flat, ws.G, ws.Vc, ws.acc, Int32(K1), Int32(K2), Int32(K3), Val(true))
                ES._c2r!(ws.grid, ws.plan_bwd, ws.spec)
                CUDA.synchronize()
                href = Array(ws.grid); aref = Array(ws.acc)

                # Plain (Vc poisoned with NaN)
                copyto!(ws.grid, grid0)
                ES._compact_fft_solve_single!(ws.compact_fft, ws.grid_flat, ws.spec_flat,
                                              ws.G, Vc_nan, ws.acc, false)
                CUDA.synchronize()
                @test norm(Float64.(Array(ws.grid) .- href)) / norm(Float64.(href)) < tol

                # Energy-only (Vc poisoned with NaN)
                copyto!(ws.grid, grid0)
                ES._compact_fft_solve_single!(ws.compact_fft, ws.grid_flat, ws.spec_flat,
                                              ws.G, Vc_nan, ws.acc, true; virial=false)
                CUDA.synchronize()
                ae = Array(ws.acc)
                @test norm(Float64.(Array(ws.grid) .- href)) / norm(Float64.(href)) < tol
                @test abs(ae[1] - aref[1]) / max(abs(aref[1]), 1e-30) < tol
                @test all(iszero, ae[2:7])

                # Full energy + virial
                copyto!(ws.grid, grid0)
                ES._compact_fft_solve_single!(ws.compact_fft, ws.grid_flat, ws.spec_flat,
                                              ws.G, ws.Vc, ws.acc, true; virial=true)
                CUDA.synchronize()
                av = Array(ws.acc)
                @test norm(Float64.(Array(ws.grid) .- href)) / norm(Float64.(href)) < tol
                @test norm(av .- aref) / max(norm(aref), 1e-30) < tol

                # Dual-mesh with opposite-sign G (Gq > 0 Coulomb, Gd < 0 dispersion as in LJPME!)
                dw = ES.DualMeshWorkspace(T, mesh)
                grid2 = CuArray(T.(randn(rng, K1, K2, K3, 2)))
                Gd = CuArray(T.(-0.5 .* (rand(rng, noct) .+ 0.1)))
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
                                            Gq, Vc_nan, Gd, Vc_nan, dw.acc, false)
                CUDA.synchronize()
                @test norm(Float64.(Array(dw.grid2) .- dref)) / norm(Float64.(dref)) < tol

                copyto!(dw.grid2, grid2)
                ES._compact_fft_solve_dual!(dw.compact_fft, dw.grid2_flat, dw.spec2_flat,
                                            Gq, Vc_nan, Gd, Vc_nan, dw.acc, true; virial=false)
                CUDA.synchronize()
                dae = Array(dw.acc)
                @test norm(Float64.(Array(dw.grid2) .- dref)) / norm(Float64.(dref)) < tol
                @test abs(dae[1] - daref[1]) / max(abs(daref[1]), 1e-30) < tol
                @test all(iszero, dae[2:7])

                copyto!(dw.grid2, grid2)
                ES._compact_fft_solve_dual!(dw.compact_fft, dw.grid2_flat, dw.spec2_flat,
                                            Gq, Vcq, Gd, Vcd, dw.acc, true; virial=true)
                CUDA.synchronize()
                dav = Array(dw.acc)
                @test norm(Float64.(Array(dw.grid2) .- dref)) / norm(Float64.(dref)) < tol
                @test norm(dav .- daref) / max(norm(daref), 1e-30) < tol

                ws = nothing; dw = nothing; grid0 = nothing; grid2 = nothing
                Gq = nothing; Gd = nothing; Vcq = nothing; Vcd = nothing; Vc_nan = nothing
                GC.gc(); CUDA.reclaim()
            end
        end
    end

    @testset "XY15 edge cases (odd K1_fft, 3-stage FX/FY) & real-pair GT===T path" begin
        # Force XY15 (XYMODE=2) on 70^3 (odd K1f=35, length(FY)=2) and 96^3 (3-stage FY=(8,4,3))
        # and verify exact parity vs cuFFT
        for mesh in ((70, 70, 70), (96, 96, 96))
            K1, K2, K3 = mesh; K1h = K1 ÷ 2 + 1; nmodes = Int32(K1h * K2 * K3)
            fx = ES._compact_fft_factors(K1 ÷ 2); fy = ES._compact_fft_factors(K2); fz = ES._compact_fft_factors(K3)
            s15 = ES._xy15_smem_elems(K1 ÷ 2, K1h, K2) * sizeof(ComplexF32)
            p15 = ES._build_compact_pencil_plan(Float32, mesh, true, fx, fy, fz, s15 + 128)
            @test typeof(p15).parameters[8] == 2  # forced XYMODE=2
            rng = MersenneTwister(9911 + K1)
            noct = ES._octant_modes(K1, K2, K3)
            grid0 = CuArray(Float32.(randn(rng, K1, K2, K3)))
            Gq = CuArray(Float32.(rand(rng, noct) .+ 0.1))
            Vcq = CuArray(Float32.(randn(rng, 6, noct)))
            ws = ES.MeshWorkspace(Float32, mesh, false)
            copyto!(ws.grid, grid0); copyto!(ws.G, Gq); copyto!(ws.Vc, Vcq)
            mul!(ws.spec, ws.plan_fwd, ws.grid); fill!(ws.acc, 0.0)
            mth, mbl = ES._launch1d(nmodes, 256)
            @cuda threads=mth blocks=mbl ES._solve_kernel!(
                ws.spec_flat, ws.G, ws.Vc, ws.acc, Int32(K1), Int32(K2), Int32(K3), Val(true))
            ES._c2r!(ws.grid, ws.plan_bwd, ws.spec); CUDA.synchronize()
            href = Array(ws.grid); aref = Array(ws.acc)

            copyto!(ws.grid, grid0)
            ES._compact_fft_solve_single!(p15, ws.grid_flat, ws.spec_flat, ws.G, ws.Vc, ws.acc, true; virial=true)
            CUDA.synchronize()
            @test norm(Float64.(Array(ws.grid) .- href)) / norm(Float64.(href)) < 2e-6
            @test norm(Array(ws.acc) .- aref) / max(norm(aref), 1e-30) < 2e-6
            ws = nothing; grid0 = nothing; Gq = nothing; Vcq = nothing
            GC.gc(); CUDA.reclaim()
        end

        # Verify GT === Float32 (non-reinterpreted real-pair) path in XY2BCF & XY15 directly
        for mesh in ((16, 10, 8), (48, 48, 48), (80, 80, 80))
            K1, K2, K3 = mesh; K1h = K1 ÷ 2 + 1; nmodes = K1h * K2 * K3
            p = ES.maybe_compact_fft_plan(Float32, mesh)
            _, _, FX, FY, FZ = typeof(p).parameters[1:5]
            vK3 = ES._val_k3(Val(FZ))
            rng = MersenneTwister(4455 + K1)
            grid_r = CuArray(Float32.(randn(rng, K1 * K2 * K3)))
            grid_c = copy(grid_r)
            spec_r = CUDA.zeros(ComplexF32, nmodes)
            spec_c = CUDA.zeros(ComplexF32, nmodes)
            gv_c = ES._grid_view(grid_c, Val(true))
            if p isa ES.CompactPencilFFTPlan && typeof(p).parameters[8] == 2
                k1r = @cuda launch=false ES._compact_fft_xy15_fwd_kernel!(spec_r, grid_r, p.tw_x, p.tw_x_rc, p.tw_y, Val(FX), Val(FY), vK3)
                k1c = @cuda launch=false ES._compact_fft_xy15_fwd_kernel!(spec_c, gv_c,   p.tw_x, p.tw_x_rc, p.tw_y, Val(FX), Val(FY), vK3)
                k3r = @cuda launch=false ES._compact_fft_xy15_bwd_kernel!(grid_r, spec_r, p.tw_x, p.tw_x_rc, p.tw_y, Val(FX), Val(FY), vK3)
                k3c = @cuda launch=false ES._compact_fft_xy15_bwd_kernel!(gv_c,   spec_c, p.tw_x, p.tw_x_rc, p.tw_y, Val(FX), Val(FY), vK3)
            else
                k1r = @cuda launch=false ES._compact_fft_xy2bcf_fwd_kernel!(spec_r, grid_r, p.tw_x, p.tw_x_rc, p.tw_y, Val(FX), Val(FY), vK3)
                k1c = @cuda launch=false ES._compact_fft_xy2bcf_fwd_kernel!(spec_c, gv_c,   p.tw_x, p.tw_x_rc, p.tw_y, Val(FX), Val(FY), vK3)
                k3r = @cuda launch=false ES._compact_fft_xy2bcf_bwd_kernel!(grid_r, spec_r, p.tw_x, p.tw_x_rc, p.tw_y, Val(FX), Val(FY), vK3)
                k3c = @cuda launch=false ES._compact_fft_xy2bcf_bwd_kernel!(gv_c,   spec_c, p.tw_x, p.tw_x_rc, p.tw_y, Val(FX), Val(FY), vK3)
            end
            for k in (k1r, k1c, k3r, k3c); ES._configure_compact_smem!(k, p.smem_xy); end
            k1r(spec_r, grid_r, p.tw_x, p.tw_x_rc, p.tw_y, Val(FX), Val(FY), vK3; threads=p.threads_xy, blocks=K3, shmem=p.smem_xy)
            k1c(spec_c, gv_c,   p.tw_x, p.tw_x_rc, p.tw_y, Val(FX), Val(FY), vK3; threads=p.threads_xy, blocks=K3, shmem=p.smem_xy)
            CUDA.synchronize()
            @test Array(spec_r) == Array(spec_c)
            fill!(grid_r, 0.0f0); fill!(grid_c, 0.0f0)
            k3r(grid_r, spec_r, p.tw_x, p.tw_x_rc, p.tw_y, Val(FX), Val(FY), vK3; threads=p.threads_xy, blocks=K3, shmem=p.smem_xy)
            k3c(gv_c,   spec_c, p.tw_x, p.tw_x_rc, p.tw_y, Val(FX), Val(FY), vK3; threads=p.threads_xy, blocks=K3, shmem=p.smem_xy)
            CUDA.synchronize()
            @test Array(grid_r) == Array(grid_c)
            GC.gc(); CUDA.reclaim()
        end
    end

    @testset "Cold CUDA graph capture (36^3, 48^3 dual, 60^3 dual, 80^3 dual, 120^3) & solver parity" begin
        for (mesh, dual) in (((36, 36, 36), false), ((48, 48, 48), true), ((60, 60, 60), true),
                             ((80, 80, 80), true), ((120, 120, 120), false))
            K1, K2, K3 = mesh
            noct = ES._octant_modes(K1, K2, K3)
            if dual
                dw = ES.DualMeshWorkspace(Float32, mesh)
                Gq = CUDA.ones(Float32, noct); Gd = CUDA.fill(-0.5f0, noct)
                Vc = CUDA.ones(Float32, 6, noct)
                fill!(dw.grid2, 0.25f0)
                g = NL.capture_graph() do
                    ES._compact_fft_solve_dual!(dw.compact_fft, dw.grid2_flat, dw.spec2_flat,
                                                Gq, Vc, Gd, Vc, dw.acc, true; virial=true)
                    nothing
                end
                exec = CUDA.instantiate(g)
                CUDA.launch(exec); CUDA.synchronize()
                @test all(isfinite, Array(dw.grid2))
                @test all(isfinite, Array(dw.acc))
                dw = nothing; Gq = nothing; Gd = nothing; Vc = nothing
            else
                ws = ES.MeshWorkspace(Float32, mesh, false)
                fill!(ws.G, 1.0f0); fill!(ws.Vc, 0.1f0); fill!(ws.grid, 0.25f0)
                g = NL.capture_graph() do
                    ES._compact_fft_solve_single!(ws.compact_fft, ws.grid_flat, ws.spec_flat,
                                                  ws.G, ws.Vc, ws.acc, true; virial=false)
                    nothing
                end
                exec = CUDA.instantiate(g)
                CUDA.launch(exec); CUDA.synchronize()
                @test all(isfinite, Array(ws.grid))
                @test isfinite(Array(ws.acc)[1])
                ws = nothing
            end
            GC.gc(); CUDA.reclaim()
        end

        # End-to-end dual-mesh LJPME solver parity (48^3 & 80^3; compact_fft=true vs compact_fft=false)
        for mesh in ((48, 48, 48), (80, 80, 80))
            rng = MersenneTwister(202611 + mesh[1])
            L = (5.0, 5.0, 5.0); N = 256
            rx = CuArray(Float32.(rand(rng, N) .* 5.0 .- 2.5))
            ry = CuArray(Float32.(rand(rng, N) .* 5.0 .- 2.5))
            rz = CuArray(Float32.(rand(rng, N) .* 5.0 .- 2.5))
            q = randn(rng, N); q .-= sum(q) / N; qd = CuArray(Float32.(q))
            s6 = abs.(randn(rng, N)) .* 0.05; s6d = CuArray(Float32.(s6))
            espec = electrostatics_spec(ESP(coulomb_prefactor=138.935458, real_cutoff=0.7, tolerance=5e-4,
                                            continuity=:c2, mesh=mesh), Float32)
            dforce = DispersionESP(real_cutoff=0.7, tolerance=1e-3, mesh=mesh,
                                   order=espec.window.order, window_shape=espec.window.shape)
            dspec = ParticleDynamics.Workflow.dispersion_spec(dforce, Float32)
            sq = ES.ElectrostaticsSolver(espec, Float32, L, q, Tuple{Int32,Int32,Float64}[], Int32.(1:N); compact_fft=true)
            sd = ES.DispersionSolver(dspec, Float32, L, Float32.(s6), Tuple{Int32,Int32,Float64}[], Int32.(1:N); compact_fft=true)
            sq_cu = ES.ElectrostaticsSolver(espec, Float32, L, q, Tuple{Int32,Int32,Float64}[], Int32.(1:N); compact_fft=false)
            sd_cu = ES.DispersionSolver(dspec, Float32, L, Float32.(s6), Tuple{Int32,Int32,Float64}[], Int32.(1:N); compact_fft=false)
            @test ES.dual_mesh_compatible(sq, sd)
            @test ES.dual_mesh_compatible(sq_cu, sd_cu)
            @test !ES.dual_mesh_compatible(sq, sd_cu)
            dw = ES.get_dual_workspace(sq, sd)
            dw_cu = ES.get_dual_workspace(sq_cu, sd_cu)
            @test dw.use_compact_fft && !ES.has_cufft_plans(dw)
            @test !dw_cu.use_compact_fft && ES.has_cufft_plans(dw_cu)
            ord = CuArray(Int32.(1:N))

            ES.dual_mesh_transform!(dw, sq, sd, rx, ry, rz, qd, s6d, true, ord; virial=true)
            CUDA.synchronize()
            g_comp = Array(dw.grid2); a_comp = Array(dw.acc)

            ES.dual_mesh_transform!(dw_cu, sq_cu, sd_cu, rx, ry, rz, qd, s6d, true, ord; virial=true)
            CUDA.synchronize()
            g_cufft = Array(dw_cu.grid2); a_cufft = Array(dw_cu.acc)

            @test norm(Float64.(g_comp .- g_cufft)) / norm(Float64.(g_cufft)) < 2e-6
            @test norm(a_comp .- a_cufft) / max(norm(a_cufft), 1e-30) < 2e-6
            sq = nothing; sd = nothing; dw = nothing
            sq_cu = nothing; sd_cu = nothing; dw_cu = nothing
            GC.gc(); CUDA.reclaim()
        end
    end

end
end
