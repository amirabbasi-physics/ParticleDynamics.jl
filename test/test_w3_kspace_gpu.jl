module Wave3KSpaceGPUChecks
# Comprehensive GPU verification for Wave 3 Stream 3:
#   - Odd-K1 2-row real-packed bank-conflict-free XY2BCF + PencilZ (35^3, 45^3, 63^3, 75^3, 81^3, edge cases)
#   - Tuned 54^3 and 70^3 dual CompactFFT + zero regressions on 36^3/40^3/48^3/60^3/80^3
#   - Single & dual super-cluster SMEM spread/gather:
#       * hardware-general CARVEOUT=100 configuration (cold CUDA graph capture safe)
#       * 4x-unrolled branchless NOWRAP tile load & incremental NOWRAP flush
#       * biomolecular heterogeneous super-clusters, TypeWeights, overflow fallback, Float32 & Float64
#   - Zero local-memory spill invariant across all hot Float32 kernels
using Test, CUDA, LinearAlgebra, Random, ParticleDynamics

const ES = ParticleDynamics.Electrostatics
const SC = ParticleDynamics.SimulationCore
const NL = ParticleDynamics.NeighborLists
const CP = ParticleDynamics.ClusterPairs

relrms(a, b) = norm(Float64.(a) .- Float64.(b)) / max(norm(Float64.(b)), 1e-30)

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

function _make_biomol_clusters(::Type{T}, L::NTuple{3,Float64}, ns::Int; seed::Int=303) where {T}
    rng = MersenneTwister(seed)
    N = ns * 64
    rx_h = Vector{T}(undef, N); ry_h = Vector{T}(undef, N); rz_h = Vector{T}(undef, N)
    q_h = Vector{T}(undef, N); s6_h = Vector{T}(undef, N)
    perm_h = zeros(Int32, (ns + 2) * 64)
    centers = NTuple{3,Float64}[
        (0.32 * L[1], 0.41 * L[2], 0.46 * L[3]),  # interior NOWRAP
        (0.61 * L[1], 0.57 * L[2], 0.38 * L[3]),  # interior NOWRAP
        (0.015 * L[1], 0.48 * L[2], 0.52 * L[3]), # wrap X
        (0.50 * L[1], 0.985 * L[2], 0.50 * L[3]), # wrap Y
        (0.50 * L[1], 0.50 * L[2], 0.015 * L[3]), # wrap Z
        (0.99 * L[1], 0.01 * L[2], 0.99 * L[3]),  # wrap XYZ
    ]
    for s in 1:ns
        cx, cy, cz = centers[mod1(s, length(centers))]
        # Biomolecular-like slightly wider cluster spread on odd blocks
        span = isodd(s) ? 0.17 : 0.12
        for a in 1:64
            i = (s - 1) * 64 + a
            rx_h[i] = T(cx + span * L[1] * (rand(rng) - 0.5))
            ry_h[i] = T(cy + span * L[2] * (rand(rng) - 0.5))
            rz_h[i] = T(cz + span * L[3] * (rand(rng) - 0.5))
            if s == ns
                q_h[i] = zero(T); s6_h[i] = zero(T)
            elseif s == ns - 1
                q_h[i] = T(isodd(a) ? 0.72 : -0.72); s6_h[i] = zero(T)
            elseif s == ns - 2
                q_h[i] = zero(T); s6_h[i] = T(0.15 + 0.35 * rand(rng))
            else
                # Mixed protein heavy + H + water O/H
                q_h[i] = (a % 13 == 0) ? zero(T) : T(1.8 * rand(rng) - 0.9)
                s6_h[i] = (a % 3 == 1 || (isodd(s) && a % 4 == 2)) ? T(0.15 + 0.45 * rand(rng)) : zero(T)
            end
            perm_h[i] = (s == 1 && a > 59) ? Int32(0) : Int32(i)
        end
    end
    # C8 low-4/high-4 LJ packing inside perm
    perm_lj = copy(perm_h)
    for s in 0:(ns - 1), c in 0:7
        base = s * 64 + c * 8
        lj = Int32[]; nolj = Int32[]; zs = Int32[]
        for p in 1:8
            idx = perm_h[base + p]
            if idx == Int32(0)
                push!(zs, idx)
            elseif s6_h[idx] != zero(T)
                push!(lj, idx)
            else
                push!(nolj, idx)
            end
        end
        comb = vcat(lj, nolj, zs)
        for p in 1:8
            perm_lj[base + p] = comb[p]
        end
    end
    ord_h = Int32[i for i in perm_h[1:(ns * 64)] if i != Int32(0)]
    return rx_h, ry_h, rz_h, q_h, s6_h, perm_lj, ord_h
end

function _make_type_weights(::Type{T}, s6_h::Vector{T}) where {T}
    N = length(s6_h)
    tid = CuArray(Int32.(1:N))
    vals = CuArray(s6_h)
    return tid, vals, SC.TypeWeights(CUDA.cudaconvert(tid), CUDA.cudaconvert(vals))
end

@testset "Wave 3 Stream 3: Odd-K CompactFFT & Recip Mesh GPU Suite" verbose=true begin

    @testset "1. Odd-K1 XY2BCF & 54^3/70^3 Planner Selection & Graceful SMEM Fallback" begin
        max_bytes, _, _, _ = ES._device_smem_caps()

        # Unified CompactPencilFFTPlan with XYMODE == 4 and TX == 8 for K <= 64 odd-K1 (Float32 & Float64)
        for m in ((35, 35, 35), (45, 45, 45), (63, 63, 63))
            p32 = ES.maybe_compact_fft_plan(Float32, m)
            @test p32 isa ES.CompactPencilFFTPlan
            @test !typeof(p32).parameters[2]     # EVENX == false
            @test typeof(p32).parameters[6] == 8 # TX == 8 preserved for compact odd-K1
            @test typeof(p32).parameters[8] == 4 # XYMODE == 4 (odd XY2BCF)
            @test p32.smem_xy == ES._xy2bcf_odd_smem_elems(m[1], m[1] ÷ 2 + 1, m[2]) * sizeof(ComplexF32)
            @test p32.smem_xy <= max_bytes
            @test p32.smem_z <= max_bytes

            p64 = ES.maybe_compact_fft_plan(Float64, m)
            @test p64 isa ES.CompactPencilFFTPlan
        end

        # CompactPencilFFTPlan with XYMODE == 4 for large odd-K1 Float32 (75^3, 81^3)
        for m in ((75, 75, 75), (81, 81, 81))
            p = ES.maybe_compact_fft_plan(Float32, m)
            @test p isa ES.CompactPencilFFTPlan
            @test !typeof(p).parameters[2]     # EVENX == false
            @test typeof(p).parameters[8] == 4 # XYMODE == 4 (odd XY2BCF)
            @test p.smem_xy <= max_bytes
            @test p.smem_z <= max_bytes
        end

        # Tuned TX == 8 on 54^3 (XYMODE == 3 XY2BCF at 3 blk/SM) and 70^3 (XYMODE == 2 XY15 to unlock 3 blk/SM)
        for m in ((54, 54, 54), (70, 70, 70))
            p = ES.maybe_compact_fft_plan(Float32, m)
            @test p isa ES.CompactPencilFFTPlan
            @test typeof(p).parameters[6] == 8  # TX == 8
            @test typeof(p).parameters[8] == (m[1] <= 60 ? 3 : 2)
        end
        for m in ((48, 48, 48), (60, 60, 60))
            p = ES.maybe_compact_fft_plan(Float32, m)
            @test p isa ES.CompactPencilFFTPlan
            @test typeof(p).parameters[6] == 16 # TX == 16 preserved
            @test typeof(p).parameters[8] == 3  # XYMODE == 3 (XY2BCF)
        end

        # Synthetic small-SMEM graceful fallback for odd-K1 (75^3)
        fx75 = ES._compact_fft_factors(75)
        p_odd_small = ES._build_compact_pencil_plan(Float32, (75, 75, 75), false, fx75, fx75, fx75, 32_000)
        @test p_odd_small isa ES.CompactPencilFFTPlan
        @test typeof(p_odd_small).parameters[8] == 0  # 5-kernel pencil fallback when odd XY2BCF > 32 KiB
        @test p_odd_small.smem_x <= 32_000 && p_odd_small.smem_y <= 32_000 && p_odd_small.smem_z <= 32_000
    end

    @testset "2. Odd-K1, 54^3 & 70^3 Dual Parity vs cuFFT (Float32 & Float64, plain/en/vir)" begin
        meshes = (
            # Single-stage odd-K1 & mixed odd/even K2 edge cases
            (5, 7, 9), (7, 5, 6), (9, 6, 8), (5, 8, 7),
            # Primary Wave 3 targets: odd-K1 + 54^3 + 70^3 + anisotropic odd-K1 + large odd-K1
            (35, 35, 35), (45, 45, 45), (54, 54, 54), (63, 63, 63),
            (45, 48, 50), (70, 70, 70), (75, 75, 75), (81, 81, 81),
            # Regression-guard even meshes
            (36, 36, 36), (40, 40, 40), (48, 48, 48), (60, 60, 60),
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
                rng = MersenneTwister(20261123 + K1 * 31 + K2 * 17 + K3 * 7)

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

                # Plain
                copyto!(ws.grid, grid0)
                ES._compact_fft_solve_single!(ws.compact_fft, ws.grid_flat, ws.spec_flat,
                                              ws.G, Vc_nan, ws.acc, false)
                CUDA.synchronize()
                @test relrms(Array(ws.grid), href) < tol

                # Energy-only
                copyto!(ws.grid, grid0)
                ES._compact_fft_solve_single!(ws.compact_fft, ws.grid_flat, ws.spec_flat,
                                              ws.G, Vc_nan, ws.acc, true; virial=false)
                CUDA.synchronize()
                ae = Array(ws.acc)
                @test relrms(Array(ws.grid), href) < tol
                @test abs(ae[1] - aref[1]) / max(abs(aref[1]), 1e-30) < tol
                @test all(iszero, ae[2:7])

                # Energy + Virial
                copyto!(ws.grid, grid0)
                ES._compact_fft_solve_single!(ws.compact_fft, ws.grid_flat, ws.spec_flat,
                                              ws.G, ws.Vc, ws.acc, true; virial=true)
                CUDA.synchronize()
                av = Array(ws.acc)
                @test relrms(Array(ws.grid), href) < tol
                @test relrms(av, aref) < tol

                # Dual-mesh with signed LJPME G (Gq > 0, Gd < 0)
                if mesh in ((5, 7, 9), (35, 35, 35), (45, 45, 45), (54, 54, 54),
                            (63, 63, 63), (70, 70, 70), (75, 75, 75))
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
                    @test relrms(Array(dw.grid2), dref) < tol

                    copyto!(dw.grid2, grid2)
                    ES._compact_fft_solve_dual!(dw.compact_fft, dw.grid2_flat, dw.spec2_flat,
                                                Gq, Vc_nan, Gd, Vc_nan, dw.acc, true; virial=false)
                    CUDA.synchronize()
                    dae = Array(dw.acc)
                    @test relrms(Array(dw.grid2), dref) < tol
                    @test abs(dae[1] - daref[1]) / max(abs(daref[1]), 1e-30) < tol
                    @test all(iszero, dae[2:7])

                    copyto!(dw.grid2, grid2)
                    ES._compact_fft_solve_dual!(dw.compact_fft, dw.grid2_flat, dw.spec2_flat,
                                                Gq, Vcq, Gd, Vcd, dw.acc, true; virial=true)
                    CUDA.synchronize()
                    dav = Array(dw.acc)
                    @test relrms(Array(dw.grid2), dref) < tol
                    @test relrms(dav, daref) < tol
                    dw = nothing; grid2 = nothing; Gd = nothing; Vcd = nothing
                end
                ws = nothing; grid0 = nothing; Gq = nothing; Vcq = nothing; Vc_nan = nothing
                GC.gc(); CUDA.reclaim()
            end
        end
    end

    @testset "3. Cold CUDA Graph Capture for Wave 3 Meshes (35^3, 45^3, 54^3, 63^3, 70^3 dual, 75^3)" begin
        for (mesh, dual) in (
            ((35, 35, 35), false),
            ((45, 45, 45), false),
            ((54, 54, 54), false),
            ((63, 63, 63), false),
            ((70, 70, 70), true),
            ((75, 75, 75), false),
        )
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
                                                  ws.G, ws.Vc, ws.acc, true; virial=true)
                    nothing
                end
                exec = CUDA.instantiate(g)
                CUDA.launch(exec); CUDA.synchronize()
                @test all(isfinite, Array(ws.grid))
                @test all(isfinite, Array(ws.acc))
                ws = nothing
            end
            GC.gc(); CUDA.reclaim()
        end
    end

    @testset "4. Biomolecular Single & Dual Gather/Spread Parity + Cold Graph Capture + Carveout" begin
        L = (4.5, 4.8, 5.1)
        mesh = (45, 48, 50)
        K1, K2, K3 = Int32.(mesh)
        ns = 12
        nsmax = ns + 2

        for (T, tol_sp, tol_ga) in ((Float32, 5e-6, 2e-6), (Float64, 1e-13, 1e-13))
            rx_h, ry_h, rz_h, q_h, s6_h, perm_h, ord_h = _make_biomol_clusters(T, L, ns; seed=404)
            rx = CuArray(rx_h); ry = CuArray(ry_h); rz = CuArray(rz_h); q = CuArray(q_h)
            _tw_tid, _tw_vals, s6_tw = _make_type_weights(T, s6_h)
            perm = CuArray(perm_h); nsup = CuArray(Int32[ns]); ord = CuArray(ord_h)
            Lgeom = CuArray(T[L[1], L[2], L[3], zero(T), zero(T), zero(T)])
            rng = MersenneTwister(505)
            pot_q = CuArray(T.(randn(rng, prod(mesh))))
            pot_d = CuArray(T.(randn(rng, prod(mesh))))
            N = length(rx_h)

            for (wname, win) in (
                ("C2Prolate4", ES.C2ProlateWindow(4, 4.5)),
                ("BSpline4",   ES.BSplineWindow(4)),
            )
                stencil = ES.device_stencil(win, T)
                @testset "Single & Dual $wname ($T)" begin
                    # Single spread parity (incremental branchless NOWRAP flush + CARVEOUT=100)
                    g_ref = CUDA.zeros(T, prod(mesh)); g_sm = CUDA.zeros(T, prod(mesh))
                    @cuda threads=128 blocks=cld(length(ord_h) * ES.MESH_LANES, 128) ES._spread_lines_kernel!(
                        g_ref, rx, ry, rz, q, ord, Lgeom, K1, K2, K3, stencil, nothing)
                    ES._launch_spread_supercluster!(g_sm, rx, ry, rz, q, perm, nsup, Lgeom, K1, K2, K3, stencil, nsmax)
                    CUDA.synchronize()
                    @test relrms(Array(g_sm), Array(g_ref)) < tol_sp

                    # Single gather parity (4x-unrolled branchless NOWRAP tile load + CARVEOUT=100)
                    for set_flag in (true, false), en_flag in (false, true)
                        fx_0 = CuArray(T.(randn(rng, N))); fy_0 = CuArray(T.(randn(rng, N))); fz_0 = CuArray(T.(randn(rng, N)))
                        ep_0 = CuArray(T.(randn(rng, N)))
                        fx_r = copy(fx_0); fy_r = copy(fy_0); fz_r = copy(fz_0); ep_r = copy(ep_0)
                        fx_s = copy(fx_0); fy_s = copy(fy_0); fz_s = copy(fz_0); ep_s = copy(ep_0)

                        @cuda threads=128 blocks=cld(length(ord_h) * ES.MESH_LANES, 128) ES._gather_ad_lines_kernel!(
                            fx_r, fy_r, fz_r, ep_r, rx, ry, rz, q, ord, pot_q, Lgeom, K1, K2, K3,
                            stencil, 0.19, Val(en_flag), Val(set_flag))
                        ES._launch_gather_supercluster!(
                            fx_s, fy_s, fz_s, ep_s, rx, ry, rz, q, perm, nsup, pot_q, Lgeom, K1, K2, K3,
                            stencil, 0.19, nsmax, Val(en_flag), Val(set_flag))
                        CUDA.synchronize()
                        @test relrms(Array(fx_s), Array(fx_r)) < tol_ga
                        @test relrms(Array(fy_s), Array(fy_r)) < tol_ga
                        @test relrms(Array(fz_s), Array(fz_r)) < tol_ga
                        en_flag && @test relrms(Array(ep_s), Array(ep_r)) < tol_ga
                    end

                    # Dual spread & gather parity (via dual_mesh_transform!/dual_mesh_gather! helpers)
                    gq_r = CUDA.zeros(T, prod(mesh)); gd_r = CUDA.zeros(T, prod(mesh))
                    gq_s = CUDA.zeros(T, prod(mesh)); gd_s = CUDA.zeros(T, prod(mesh))
                    @cuda threads=128 blocks=cld(length(ord_h) * ES.MESH_LANES, 128) ES._spread_dual_lines_kernel!(
                        gq_r, gd_r, rx, ry, rz, q, s6_tw, ord, Lgeom, K1, K2, K3, stencil)
                    cap_ds = ES._spread_dual_tile_cap(T, Val(4))
                    k_ds = @cuda launch=false ES._spread_dual_p4_supercluster_kernel!(
                        gq_s, gd_s, rx, ry, rz, q, s6_tw, perm, nsup, Lgeom, K1, K2, K3, stencil, cap_ds)
                    ES._configure_mesh_smem!(k_ds)
                    k_ds(gq_s, gd_s, rx, ry, rz, q, s6_tw, perm, nsup, Lgeom, K1, K2, K3, stencil, cap_ds;
                         threads=ES.SPREAD_P4_SMEM_THREADS, blocks=nsmax)
                    CUDA.synchronize()
                    @test relrms(Array(gq_s), Array(gq_r)) < tol_sp
                    @test relrms(Array(gd_s), Array(gd_r)) < tol_sp

                    for set_flag in (true, false), en_flag in (false, true)
                        fx_r = CUDA.zeros(T, N); fy_r = CUDA.zeros(T, N); fz_r = CUDA.zeros(T, N); ep_r = CUDA.zeros(T, N)
                        fx_s = CUDA.zeros(T, N); fy_s = CUDA.zeros(T, N); fz_s = CUDA.zeros(T, N); ep_s = CUDA.zeros(T, N)
                        @cuda threads=128 blocks=cld(length(ord_h) * ES.MESH_LANES, 128) ES._gather_ad_dual_lines_kernel!(
                            fx_r, fy_r, fz_r, ep_r, rx, ry, rz, q, s6_tw, ord, pot_q, pot_d, Lgeom,
                            K1, K2, K3, stencil, 0.13, -0.27, Val(en_flag), Val(set_flag))
                        cap_dg = ES._gather_dual_tile_cap(T, Val(4))
                        k_dg = @cuda launch=false ES._gather_dual_p4_ad_lines_smem_kernel!(
                            fx_s, fy_s, fz_s, ep_s, rx, ry, rz, q, s6_tw, perm, nsup, pot_q, pot_d, Lgeom,
                            K1, K2, K3, stencil, 0.13, -0.27, cap_dg, Val(en_flag), Val(set_flag))
                        ES._configure_mesh_smem!(k_dg)
                        k_dg(fx_s, fy_s, fz_s, ep_s, rx, ry, rz, q, s6_tw, perm, nsup, pot_q, pot_d, Lgeom,
                             K1, K2, K3, stencil, 0.13, -0.27, cap_dg, Val(en_flag), Val(set_flag);
                             threads=ES.GATHER_P4_SMEM_THREADS, blocks=nsmax)
                        CUDA.synchronize()
                        @test relrms(Array(fx_s), Array(fx_r)) < tol_ga
                        @test relrms(Array(fy_s), Array(fy_r)) < tol_ga
                        @test relrms(Array(fz_s), Array(fz_r)) < tol_ga
                        en_flag && @test relrms(Array(ep_s), Array(ep_r)) < tol_ga
                    end
                end
            end
            GC.gc(); CUDA.reclaim()
        end

        # Cold CUDA graph capture + dynamic geom replay on 45^3 single & 70^3 dual
        for (mesh_g, is_dual) in (((45, 45, 45), false), ((70, 70, 70), true))
            rng = MersenneTwister(606 + mesh_g[1])
            n, a = 12, 0.34
            Lg = (n * a, n * a, n * a)
            Ng = n^3
            R = zeros(3, Ng); idx = 0
            for ix in 0:n-1, iy in 0:n-1, iz in 0:n-1
                idx += 1
                R[:, idx] .= ((ix, iy, iz) .+ 0.5) .* a .- Lg[1] / 2 .+ 0.14a .* (rand(rng, 3) .- 0.5)
            end
            q0 = Float32[i % 5 == 0 ? 0f0 : (isodd(i) ? 0.55f0 : -0.55f0) for i in 1:Ng]
            q0[1] -= Float32(sum(Float64, q0))
            rc = 0.70
            st = build_simulation(; N=Ng, box=Lg, nonbonded=:lj, epsilon=0.65, sigma=0.3166, cutoff=rc, skin=0.12,
                                  cap=Int32(256), precision=:f32, spatial_reorder=false,
                                  use_neighborlist=false, nonbonded_backend=:cluster, charges=q0, dt=1e-4)
            copyto!(st.rx, Float32.(R[1, :])); copyto!(st.ry, Float32.(R[2, :])); copyto!(st.rz, Float32.(R[3, :]))
            ef = ESP(coulomb_prefactor=138.935, real_cutoff=rc, tolerance=5e-4, continuity=:c2, mesh=mesh_g)
            sp = electrostatics_spec(ef, Float32)
            attach_electrostatics!(st, sp)
            if is_dual
                df = DispersionESP(real_cutoff=rc, tolerance=1e-3, mesh=mesh_g,
                                   order=sp.window.order, window_shape=sp.window.shape)
                attach_dispersion!(st, dispersion_spec(df, Float32))
            end
            SC.evaluate_forces_into_f!(st, true); CUDA.synchronize()

            sq = st.electrostatics; sd = st.dispersion
            perm = CP.mesh_perm(st.cluster)
            src_ns, ns_idx = CP.mesh_nsup_src(st.cluster)
            nsup = CuArray(Int32[Array(src_ns)[ns_idx]])
            ord = CP.mesh_order(st.cluster)
            geom = copy(st.engine.run.neighbors.geom)
            fx_g = CUDA.zeros(Float32, Ng); fy_g = CUDA.zeros(Float32, Ng); fz_g = CUDA.zeros(Float32, Ng)
            ep_g = CUDA.zeros(Float32, Ng); Vg_g = CUDA.zeros(Float32, 6)

            if is_dual
                dw = ES.get_dual_workspace(sq, sd)
                s6_dev = SC.dispersion_weights(st)
                g = NL.capture_graph() do
                    ES.dual_mesh_transform!(dw, sq, sd, st.rx, st.ry, st.rz, st.charge, s6_dev, true, ord; geom, perm, nsup)
                    ES.dual_mesh_gather!(dw, sq, sd, st.rx, st.ry, st.rz, st.charge, s6_dev,
                                         fx_g, fy_g, fz_g, ep_g, Vg_g, true, ord; geom, set=true, perm, nsup)
                    nothing
                end
                exec = CUDA.instantiate(g)
                gh = Array(geom); gh[1:3] .*= 1.02f0; copyto!(geom, gh)
                CUDA.launch(exec); CUDA.synchronize()
                fx_r = CUDA.zeros(Float32, Ng); fy_r = CUDA.zeros(Float32, Ng); fz_r = CUDA.zeros(Float32, Ng)
                ep_r = CUDA.zeros(Float32, Ng); Vg_r = CUDA.zeros(Float32, 6)
                ES.dual_mesh_transform!(dw, sq, sd, st.rx, st.ry, st.rz, st.charge, s6_dev, true, ord; geom, perm=nothing, nsup=nothing)
                ES.dual_mesh_gather!(dw, sq, sd, st.rx, st.ry, st.rz, st.charge, s6_dev,
                                     fx_r, fy_r, fz_r, ep_r, Vg_r, true, ord; geom, set=true, perm=nothing, nsup=nothing)
                CUDA.synchronize()
                @test relrms(Array(fx_g), Array(fx_r)) < 5e-6
                @test relrms(Array(fy_g), Array(fy_r)) < 5e-6
                @test relrms(Array(fz_g), Array(fz_r)) < 5e-6
                @test relrms(Array(ep_g), Array(ep_r)) < 5e-6
                @test relrms(Array(Vg_g), Array(Vg_r)) < 5e-6
            else
                g = NL.capture_graph() do
                    ES.mesh_transform!(sq, st.rx, st.ry, st.rz, st.charge, true, ord; geom, perm, nsup)
                    ES.mesh_gather!(sq, st.rx, st.ry, st.rz, st.charge, fx_g, fy_g, fz_g, ep_g, Vg_g, true, ord; geom, set=true, perm, nsup)
                    nothing
                end
                exec = CUDA.instantiate(g)
                gh = Array(geom); gh[1:3] .*= 1.02f0; copyto!(geom, gh)
                CUDA.launch(exec); CUDA.synchronize()
                fx_r = CUDA.zeros(Float32, Ng); fy_r = CUDA.zeros(Float32, Ng); fz_r = CUDA.zeros(Float32, Ng)
                ep_r = CUDA.zeros(Float32, Ng); Vg_r = CUDA.zeros(Float32, 6)
                ES.mesh_transform!(sq, st.rx, st.ry, st.rz, st.charge, true, ord; geom, perm=nothing, nsup=nothing)
                ES.mesh_gather!(sq, st.rx, st.ry, st.rz, st.charge, fx_r, fy_r, fz_r, ep_r, Vg_r, true, ord; geom, set=true, perm=nothing, nsup=nothing)
                CUDA.synchronize()
                @test relrms(Array(fx_g), Array(fx_r)) < 5e-6
                @test relrms(Array(fy_g), Array(fy_r)) < 5e-6
                @test relrms(Array(fz_g), Array(fz_r)) < 5e-6
                @test relrms(Array(ep_g), Array(ep_r)) < 5e-6
                @test relrms(Array(Vg_g), Array(Vg_r)) < 5e-6
            end
            st = nothing; GC.gc(); CUDA.reclaim()
        end
    end

    @testset "5. Zero Local-Memory Spill Invariant on Wave 3 Float32 Kernels" begin
        # Odd-K1 XY2BCF & PencilZ kernels (35^3, 45^3, 63^3, 54^3, 70^3)
        for mesh in ((35, 35, 35), (45, 45, 45), (63, 63, 63))
            p = ES.maybe_compact_fft_plan(Float32, mesh)
            _, _, FX, FY, FZ = typeof(p).parameters[1:5]
            vK3 = ES._val_k3(Val(FZ))
            K1, K2, K3 = mesh; nm = (K1 ÷ 2 + 1) * K2 * K3; noct = ES._octant_modes(K1, K2, K3)
            gf = CUDA.zeros(Float32, K1 * K2 * K3)
            sf = CUDA.zeros(ComplexF32, nm)
            G = CUDA.ones(Float32, noct); Vc = CUDA.ones(Float32, 6, noct); acc = CUDA.zeros(Float64, 7)

            kf = @cuda launch=false ES._compact_fft_xy2bcf_odd_fwd_kernel!(sf, gf, p.tw_x, p.tw_y, Val(FX), Val(FY), vK3)
            kb = @cuda launch=false ES._compact_fft_xy2bcf_odd_bwd_kernel!(gf, sf, p.tw_x, p.tw_y, Val(FX), Val(FY), vK3)
            kzp = @cuda launch=false ES._pencil_z_solve_bwd_kernel!(
                sf, G, Vc, G, Vc, acc, p.tw_z, Val(false), Val(FX), Val(FY), Val(FZ), Val(8), Val(false), Val(false), Val(false))
            kze = @cuda launch=false ES._pencil_z_solve_bwd_kernel!(
                sf, G, Vc, G, Vc, acc, p.tw_z, Val(false), Val(FX), Val(FY), Val(FZ), Val(8), Val(true), Val(false), Val(false))
            kzv = @cuda launch=false ES._pencil_z_solve_bwd_kernel!(
                sf, G, Vc, G, Vc, acc, p.tw_z, Val(false), Val(FX), Val(FY), Val(FZ), Val(8), Val(true), Val(true), Val(false))

            @test CUDA.memory(kf).local == 0
            @test CUDA.memory(kb).local == 0
            @test CUDA.memory(kzp).local == 0
            @test CUDA.memory(kze).local == 0
            @test CUDA.memory(kzv).local == 0
        end

        # Hot P=4 single & dual spread/gather kernels
        N = 64; mesh = (45, 45, 45); K1, K2, K3 = Int32.(mesh)
        rx = CUDA.zeros(Float32, N); ry = CUDA.zeros(Float32, N); rz = CUDA.zeros(Float32, N)
        q = CUDA.ones(Float32, N); _tw_tid, _tw_vals, s6 = _make_type_weights(Float32, ones(Float32, N))
        fx = CUDA.zeros(Float32, N); fy = CUDA.zeros(Float32, N); fz = CUDA.zeros(Float32, N); ep = CUDA.zeros(Float32, N)
        gq = CUDA.zeros(Float32, prod(mesh)); gd = CUDA.zeros(Float32, prod(mesh))
        perm = CuArray(Int32.(1:N)); nsup = CuArray(Int32[1])
        geom = CuArray(Float32[4.5, 4.5, 4.5, 0, 0, 0])
        stencil = ES.device_stencil(ES.C2ProlateWindow(4, 4.5), Float32)

        k_ss1 = @cuda launch=false ES._spread_p4_tpa1_supercluster_kernel!(
            gq, rx, ry, rz, q, perm, nsup, geom, K1, K2, K3, stencil, Val(1280))
        k_sg  = @cuda launch=false ES._gather_ad_lines_smem_kernel!(
            fx, fy, fz, ep, rx, ry, rz, q, perm, nsup, gq, geom, K1, K2, K3, stencil, 0.0, Val(1280), Val(false), Val(true))
        k_ds  = @cuda launch=false ES._spread_dual_p4_supercluster_kernel!(
            gq, gd, rx, ry, rz, q, s6, perm, nsup, geom, K1, K2, K3, stencil, Val(1728))
        k_dg  = @cuda launch=false ES._gather_dual_p4_ad_lines_smem_kernel!(
            fx, fy, fz, ep, rx, ry, rz, q, s6, perm, nsup, gq, gd, geom, K1, K2, K3, stencil, 0.0, 0.0, Val(1728), Val(false), Val(true))

        @test CUDA.memory(k_ss1).local == 0
        @test CUDA.memory(k_sg).local == 0
        @test CUDA.memory(k_ds).local == 0
        @test CUDA.memory(k_dg).local == 0
    end

end
end
