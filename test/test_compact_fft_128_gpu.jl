module CompactFFT128GPUChecks
# GPU verification of the extended 1D-pencil CompactFFT tier (up to 128^3 and
# anisotropic slabs), energy-only virial-free solve (`virial=false`), and
# end-to-end single/dual solver parity vs cuFFT.
using Test, CUDA, LinearAlgebra, Random, ParticleDynamics
const ES = ParticleDynamics.Electrostatics
const NL = ParticleDynamics.NeighborLists

# Physical influence functions G(k) = G(-k) are symmetric under (ky, kz) -> (-ky, -kz)
# on the kx = 0 and kx = K1/2 planes so the R2C spectrum preserves Hermitian symmetry for C2R.
function _hermitian_symmetric_G(rng, ::Type{T}, K1h::Int, K2::Int, K3::Int) where {T}
    G = Array{T}(undef, K1h, K2, K3)
    @inbounds for kz in 0:(K3 - 1), ky in 0:(K2 - 1), kx in 0:(K1h - 1)
        G[kx + 1, ky + 1, kz + 1] = T(rand(rng) + 0.1)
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

@testset "Extended CompactFFT (<= 128^3, 1D-Pencil Tier & Energy-Only Solve)" verbose=true begin

    @testset "Plan tier selection & fallback rules" begin
        p36 = ES.maybe_compact_fft_plan(Float32, (36, 36, 36))
        p63 = ES.maybe_compact_fft_plan(Float32, (63, 63, 63))
        p48_64 = ES.maybe_compact_fft_plan(Float64, (48, 48, 48))
        @test p36 isa ES.CompactPencilFFTPlan && typeof(p36).parameters[8] == 3
        @test p63 isa ES.CompactPencilFFTPlan && typeof(p63).parameters[8] == 4
        @test p48_64 isa ES.CompactPencilFFTPlan && typeof(p48_64).parameters[8] == 3
        @test ES.maybe_compact_fft_plan(Float32, (48, 48, 48)) isa ES.CompactPencilFFTPlan
        @test ES.maybe_compact_fft_plan(Float32, (60, 60, 60)) isa ES.CompactPencilFFTPlan
        @test ES.maybe_compact_fft_plan(Float32, (64, 64, 64)) isa ES.CompactPencilFFTPlan
        for mesh in ((70, 70, 70), (72, 72, 72), (80, 80, 80), (90, 90, 90), (96, 96, 96),
                     (100, 100, 100), (108, 108, 108), (120, 120, 120), (128, 128, 128),
                     (48, 48, 120), (48, 48, 128), (75, 75, 75), (4, 5, 72))
            @test ES.maybe_compact_fft_plan(Float32, mesh) isa ES.CompactPencilFFTPlan
            @test ES.maybe_compact_fft_plan(Float64, mesh) isa ES.CompactPencilFFTPlan
        end
        p144 = ES.maybe_compact_fft_plan(Float32, (144, 144, 144))
        @test p144 isa ES.CompactPencilFFTPlan && typeof(p144).parameters[8] == 0
        @test ES.maybe_compact_fft_plan(Float32, (288, 288, 288)) === nothing
        @test ES.maybe_compact_fft_plan(Float32, (128, 128, 130)) === nothing
        @test ES.maybe_compact_fft_plan(Float32, (74, 74, 74)) === nothing   # prime factor 37
        @test ES.maybe_compact_fft_plan(Float32, (3, 80, 80)) === nothing
        ws_ik = ES.MeshWorkspace(Float32, (80, 80, 80), true)
        @test ws_ik.compact_fft === nothing && ES.has_cufft_plans(ws_ik)
        GC.gc(); CUDA.reclaim()
    end

    @testset "Exact parity vs cuFFT: single & dual, plain / energy-only / full-virial" begin
        meshes = (
            (36, 36, 36), (48, 48, 48), (54, 54, 54), (60, 60, 60), (63, 63, 63),
            (70, 70, 70), (72, 72, 72), (80, 80, 80), (90, 90, 90), (96, 96, 96),
            (100, 100, 100), (128, 128, 128),
            (48, 48, 120), (48, 48, 128), (75, 75, 75), (4, 5, 72),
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
                rng = MersenneTwister(2026 + K1 * 17 + K2 * 31 + K3 * 7)

                noct = ES._octant_modes(K1, K2, K3)
                grid0 = CuArray(T.(randn(rng, K1, K2, K3)))
                Gq = CuArray(T.(rand(rng, noct) .+ 0.1))
                Vcq = CuArray(T.(randn(rng, 6, noct)))
                Vc_nan = CUDA.fill(T(NaN), 6, noct)

                ws = ES.MeshWorkspace(T, mesh, false)
                copyto!(ws.grid, grid0); copyto!(ws.G, Gq); copyto!(ws.Vc, Vcq)

                # Reference cuFFT + _solve_kernel! (ENERGY=true)
                mul!(ws.spec, ws.plan_fwd, ws.grid)
                fill!(ws.acc, 0.0)
                @cuda threads=mth blocks=mbl ES._solve_kernel!(
                    ws.spec_flat, ws.G, ws.Vc, ws.acc, Int32(K1), Int32(K2), Int32(K3), Val(true))
                ES._c2r!(ws.grid, ws.plan_bwd, ws.spec)
                CUDA.synchronize()
                href = Array(ws.grid)
                aref = Array(ws.acc)

                # 1. Single-mesh: plain (ENERGY=false)
                copyto!(ws.grid, grid0)
                ES._compact_fft_solve_single!(ws.compact_fft, ws.grid_flat, ws.spec_flat,
                                              ws.G, Vc_nan, ws.acc, false)
                CUDA.synchronize()
                hc = Array(ws.grid)
                @test norm(Float64.(hc .- href)) / norm(Float64.(href)) < tol

                # 2. Single-mesh: energy-only (compute_energy=true, virial=false) with NaN Vc to prove Vc is never read
                copyto!(ws.grid, grid0)
                ES._compact_fft_solve_single!(ws.compact_fft, ws.grid_flat, ws.spec_flat,
                                              ws.G, Vc_nan, ws.acc, true; virial=false)
                CUDA.synchronize()
                hc_e = Array(ws.grid); ac_e = Array(ws.acc)
                @test norm(Float64.(hc_e .- href)) / norm(Float64.(href)) < tol
                @test abs(ac_e[1] - aref[1]) / max(abs(aref[1]), 1e-30) < tol
                @test all(iszero, ac_e[2:7])

                # 3. Single-mesh: full energy + virial (default virial=compute_energy)
                copyto!(ws.grid, grid0)
                ES._compact_fft_solve_single!(ws.compact_fft, ws.grid_flat, ws.spec_flat,
                                              ws.G, ws.Vc, ws.acc, true)
                CUDA.synchronize()
                hc_v = Array(ws.grid); ac_v = Array(ws.acc)
                @test norm(Float64.(hc_v .- href)) / norm(Float64.(href)) < tol
                @test norm(ac_v .- aref) / max(norm(aref), 1e-30) < tol

                # Dual-mesh (B = 2)
                dw = ES.DualMeshWorkspace(T, mesh)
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
                dref = Array(dw.grid2)
                daref = Array(dw.acc)

                # 4. Dual-mesh: plain
                copyto!(dw.grid2, grid2)
                ES._compact_fft_solve_dual!(dw.compact_fft, dw.grid2_flat, dw.spec2_flat,
                                            Gq, Vc_nan, Gd, Vc_nan, dw.acc, false)
                CUDA.synchronize()
                dc0 = Array(dw.grid2)
                @test norm(Float64.(dc0 .- dref)) / norm(Float64.(dref)) < tol

                # 5. Dual-mesh: energy-only (virial=false, NaN Vc)
                copyto!(dw.grid2, grid2)
                ES._compact_fft_solve_dual!(dw.compact_fft, dw.grid2_flat, dw.spec2_flat,
                                            Gq, Vc_nan, Gd, Vc_nan, dw.acc, true; virial=false)
                CUDA.synchronize()
                dce = Array(dw.grid2); dace = Array(dw.acc)
                @test norm(Float64.(dce .- dref)) / norm(Float64.(dref)) < tol
                @test abs(dace[1] - daref[1]) / max(abs(daref[1]), 1e-30) < tol
                @test all(iszero, dace[2:7])

                # 6. Dual-mesh: full energy + virial
                copyto!(dw.grid2, grid2)
                ES._compact_fft_solve_dual!(dw.compact_fft, dw.grid2_flat, dw.spec2_flat,
                                            Gq, Vcq, Gd, Vcd, dw.acc, true; virial=true)
                CUDA.synchronize()
                dcv = Array(dw.grid2); dacv = Array(dw.acc)
                @test norm(Float64.(dcv .- dref)) / norm(Float64.(dref)) < tol
                @test norm(dacv .- daref) / max(norm(daref), 1e-30) < tol

                # Free large 128^3 buffers promptly
                ws = nothing; dw = nothing; grid0 = nothing; grid2 = nothing
                Gq = nothing; Vcq = nothing; Gd = nothing; Vcd = nothing; Vc_nan = nothing
                GC.gc(); CUDA.reclaim()
            end
        end
    end

    @testset "Cold CUDA graph capture & solver toggle parity (70^3, 80^3, 128^3)" begin
        for mesh in ((80, 80, 80), (128, 128, 128))
            dw = ES.DualMeshWorkspace(Float32, mesh)
            K1, K2, K3 = mesh
            noct = ES._octant_modes(K1, K2, K3)
            Gq = CUDA.ones(Float32, noct)
            Gd = CUDA.ones(Float32, noct)
            Vc = CUDA.zeros(Float32, 6, noct)
            fill!(dw.grid2, 0.25f0)
            g = NL.capture_graph() do
                ES._compact_fft_solve_dual!(dw.compact_fft, dw.grid2_flat, dw.spec2_flat,
                                            Gq, Vc, Gd, Vc, dw.acc, true; virial=false)
                nothing
            end
            exec = CUDA.instantiate(g)
            CUDA.launch(exec)
            CUDA.synchronize()
            @test all(isfinite, Array(dw.grid2))
            @test isfinite(Array(dw.acc)[1])
            dw = nothing; Gq = nothing; Gd = nothing; Vc = nothing
            GC.gc(); CUDA.reclaim()
        end

        # End-to-end solver parity: compact_fft=true (zero cuFFT plans) vs compact_fft=false (cuFFT)
        rng = MersenneTwister(202611)
        L = (6.0, 6.0, 6.0); N = 256
        rx = CuArray(Float32.(rand(rng, N) .* 6.0 .- 3.0))
        ry = CuArray(Float32.(rand(rng, N) .* 6.0 .- 3.0))
        rz = CuArray(Float32.(rand(rng, N) .* 6.0 .- 3.0))
        q = randn(rng, N); q .-= sum(q) / N; qd = CuArray(Float32.(q))
        spec = electrostatics_spec(ESP(coulomb_prefactor=138.935458, real_cutoff=0.9, tolerance=5e-4,
                                       continuity=:c2, mesh=(70, 70, 70)), Float32)
        s_comp = ES.ElectrostaticsSolver(spec, Float32, L, q, Tuple{Int32,Int32,Float64}[], Int32.(1:N); compact_fft=true)
        s_cufft = ES.ElectrostaticsSolver(spec, Float32, L, q, Tuple{Int32,Int32,Float64}[], Int32.(1:N); compact_fft=false)
        @test s_comp.compact_fft && s_comp.ws.compact_fft isa ES.CompactPencilFFTPlan
        @test !ES.has_cufft_plans(s_comp.ws)
        @test !s_cufft.compact_fft && s_cufft.ws.compact_fft === nothing
        @test ES.has_cufft_plans(s_cufft.ws)
        ord = CuArray(Int32.(1:N))

        ES.mesh_transform!(s_comp, rx, ry, rz, qd, true, ord)
        CUDA.synchronize()
        g_comp = Array(s_comp.ws.grid); a_comp = Array(s_comp.ws.acc)

        ES.mesh_transform!(s_cufft, rx, ry, rz, qd, true, ord)
        CUDA.synchronize()
        g_cufft = Array(s_cufft.ws.grid); a_cufft = Array(s_cufft.ws.acc)

        @test norm(Float64.(g_comp .- g_cufft)) / norm(Float64.(g_cufft)) < 2e-6
        @test norm(a_comp .- a_cufft) / max(norm(a_cufft), 1e-30) < 2e-6
        s_comp = nothing; s_cufft = nothing
        GC.gc(); CUDA.reclaim()
    end

    @testset "Dual-mesh P=4 split spread & single-mesh FMA gather parity (Float32 & Float64)" begin
        for T in (Float32, Float64)
            tol = T === Float64 ? 1e-13 : 2e-6
            rng = MersenneTwister(20261122 + (T === Float64 ? 1 : 0))
            mesh = (48, 48, 48)
            K1, K2, K3 = Int32.(mesh)
            L = (T(4.8), T(4.8), T(4.8))
            # 3 compact 64-atom superclusters: mixed (q, sparse s6), q-only (s6 == 0), s6-only (q == 0)
            ns = 3
            N = 64 * ns
            rx_h = zeros(T, N); ry_h = zeros(T, N); rz_h = zeros(T, N)
            q_h = zeros(T, N); s6_h = zeros(T, N)
            centers = ((T(1.0), T(1.0), T(1.0)), (T(2.5), T(2.5), T(2.5)), (T(4.7), T(4.7), T(4.7)))
            for sc in 1:ns
                cx, cy, cz = centers[sc]
                for a in 1:64
                    idx = (sc - 1) * 64 + a
                    rx_h[idx] = mod(cx + T(0.35) * T(rand(rng)), L[1])
                    ry_h[idx] = mod(cy + T(0.35) * T(rand(rng)), L[2])
                    rz_h[idx] = mod(cz + T(0.35) * T(rand(rng)), L[3])
                    if sc == 1
                        q_h[idx] = T(randn(rng))
                        s6_h[idx] = (a % 3 == 1) ? T(abs(randn(rng)) + 0.1) : zero(T)
                    elseif sc == 2
                        q_h[idx] = T(randn(rng))
                        s6_h[idx] = zero(T)
                    else
                        q_h[idx] = zero(T)
                        s6_h[idx] = T(abs(randn(rng)) + 0.1)
                    end
                end
            end
            rx = CuArray(rx_h); ry = CuArray(ry_h); rz = CuArray(rz_h)
            q = CuArray(q_h); s6 = CuArray(s6_h)
            perm = CuArray(Int32.(1:N)); nsup = CuArray(Int32[ns]); ord = CuArray(Int32.(1:N))
            stencil = ES.device_stencil(ES.C2ProlateWindow(4, 4.5), T)

            # Dual-mesh P=4 SMEM spread vs reference line spread
            gq_ref = CUDA.zeros(T, prod(mesh)); gd_ref = CUDA.zeros(T, prod(mesh))
            gq_sm = CUDA.zeros(T, prod(mesh)); gd_sm = CUDA.zeros(T, prod(mesh))
            @cuda threads=128 blocks=cld(N * ES.MESH_LANES, 128) ES._spread_dual_lines_kernel!(
                gq_ref, gd_ref, rx, ry, rz, q, s6, ord, L, K1, K2, K3, stencil)
            @cuda threads=ES.SPREAD_P4_SMEM_THREADS blocks=ns ES._spread_dual_p4_supercluster_kernel!(
                gq_sm, gd_sm, rx, ry, rz, q, s6, perm, nsup, L, K1, K2, K3, stencil,
                ES._spread_dual_tile_cap(T, Val(4)))
            CUDA.synchronize()
            @test norm(Float64.(Array(gq_sm) .- Array(gq_ref))) / norm(Float64.(Array(gq_ref))) < tol
            @test norm(Float64.(Array(gd_sm) .- Array(gd_ref))) / norm(Float64.(Array(gd_ref))) < tol

            # Single-mesh FMA SMEM gather vs reference line gather (ENERGY=true, SET=true & false)
            pot = CuArray(T.(randn(rng, prod(mesh))))
            for set_flag in (true, false)
                fx_r = CuArray(T.(randn(rng, N))); fy_r = CuArray(T.(randn(rng, N))); fz_r = CuArray(T.(randn(rng, N)))
                ep_r = CuArray(T.(randn(rng, N)))
                fx_s = copy(fx_r); fy_s = copy(fy_r); fz_s = copy(fz_r); ep_s = copy(ep_r)
                @cuda threads=128 blocks=cld(N * ES.MESH_LANES, 128) ES._gather_ad_lines_kernel!(
                    fx_r, fy_r, fz_r, ep_r, rx, ry, rz, q, ord, pot, L, K1, K2, K3, stencil, 0.123, Val(true), Val(set_flag))
                @cuda threads=ES.GATHER_SMEM_THREADS blocks=ns ES._gather_ad_lines_smem_kernel!(
                    fx_s, fy_s, fz_s, ep_s, rx, ry, rz, q, perm, nsup, pot, L, K1, K2, K3, stencil, 0.123,
                    ES._gather_tile_cap(T), Val(true), Val(set_flag))
                CUDA.synchronize()
                @test norm(Float64.(Array(fx_s) .- Array(fx_r))) / norm(Float64.(Array(fx_r))) < tol
                @test norm(Float64.(Array(fy_s) .- Array(fy_r))) / norm(Float64.(Array(fy_r))) < tol
                @test norm(Float64.(Array(fz_s) .- Array(fz_r))) / norm(Float64.(Array(fz_r))) < tol
                @test norm(Float64.(Array(ep_s) .- Array(ep_r))) / norm(Float64.(Array(ep_r))) < tol
            end
            GC.gc(); CUDA.reclaim()
        end
    end

end
end
