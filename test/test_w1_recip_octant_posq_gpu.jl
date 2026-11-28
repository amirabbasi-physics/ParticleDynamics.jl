module Wave1RecipOctantPosqGPUChecks
# Comprehensive GPU verification for Wave 1 Reciprocal-Space Optimizations:
#   1. 8-fold orthorhombic octant G_oct & Vc_oct storage + exact 6-component virial sign parity
#   2. part=:pre_solve / :post_solve / :clear / :spread_only / :fft split parity + graph capture
#   3. Coalesced LDG.128 `posq` + LDG.32 `s6_slot` + optional `bc` centroid SMEM spread & gather
#   4. Dual-mesh SMEM tiering (1024/1280/1728), dmax==0 / qmax==0 skip, tight oxygen-only tile_d
#   5. Even-preferring smooth grid snapping (Spec.jl)
#   6. Zero local-memory spill invariant (`CUDA.memory(k).local == 0`) on all new Float32 kernels
using Test, CUDA, LinearAlgebra, Random, ParticleDynamics

const ES = ParticleDynamics.Electrostatics
const SC = ParticleDynamics.SimulationCore
const NL = ParticleDynamics.NeighborLists

relrms(a, b) = norm(Float64.(a) .- Float64.(b)) / max(norm(Float64.(b)), 1e-30)

function _make_posq_clusters(::Type{T}, L::NTuple{3,Float64}, ns::Int; seed::Int=411) where {T}
    rng = MersenneTwister(seed)
    N = ns * 64
    rx_h = Vector{T}(undef, N); ry_h = Vector{T}(undef, N); rz_h = Vector{T}(undef, N)
    q_h = Vector{T}(undef, N); s6_h = Vector{T}(undef, N)
    perm_h = zeros(Int32, (ns + 1) * 64)
    centers = NTuple{3,Float64}[
        (0.28 * L[1], 0.37 * L[2], 0.44 * L[3]),  # interior NOWRAP
        (0.64 * L[1], 0.59 * L[2], 0.33 * L[3]),  # interior NOWRAP
        (0.015 * L[1], 0.49 * L[2], 0.51 * L[3]), # wrap X
        (0.51 * L[1], 0.985 * L[2], 0.48 * L[3]), # wrap Y
        (0.47 * L[1], 0.52 * L[2], 0.015 * L[3]), # wrap Z
        (0.99 * L[1], 0.01 * L[2], 0.99 * L[3]),  # wrap XYZ
    ]
    bcx_h = Vector{T}(undef, ns + 1)
    bcy_h = Vector{T}(undef, ns + 1)
    bcz_h = Vector{T}(undef, ns + 1)
    for s in 1:ns
        cx, cy, cz = centers[mod1(s, length(centers))]
        bcx_h[s] = T(cx); bcy_h[s] = T(cy); bcz_h[s] = T(cz)
        span = isodd(s) ? 0.14 : 0.10
        for a in 1:64
            i = (s - 1) * 64 + a
            rx_h[i] = T(cx + span * L[1] * (rand(rng) - 0.5))
            ry_h[i] = T(cy + span * L[2] * (rand(rng) - 0.5))
            rz_h[i] = T(cz + span * L[3] * (rand(rng) - 0.5))
            if s == ns
                q_h[i] = zero(T); s6_h[i] = zero(T)                     # completely inactive block
            elseif s == ns - 1
                q_h[i] = T(isodd(a) ? 0.65 : -0.65); s6_h[i] = zero(T)  # pure-q (dmax == 0)
            elseif s == ns - 2
                q_h[i] = zero(T); s6_h[i] = T(0.18 + 0.30 * rand(rng))  # pure-d (qmax == 0)
            else
                q_h[i] = (a % 11 == 0) ? zero(T) : T(1.6 * rand(rng) - 0.8)
                # Tight oxygen-like dispersion subset concentrated near super-cluster center
                if a % 3 == 1
                    rx_h[i] = T(cx + 0.35 * span * L[1] * (rand(rng) - 0.5))
                    ry_h[i] = T(cy + 0.35 * span * L[2] * (rand(rng) - 0.5))
                    rz_h[i] = T(cz + 0.35 * span * L[3] * (rand(rng) - 0.5))
                    s6_h[i] = T(0.20 + 0.35 * rand(rng))
                else
                    s6_h[i] = zero(T)
                end
            end
            perm_h[i] = (s == 1 && a > 58) ? Int32(0) : Int32(i)
        end
    end
    bcx_h[ns + 1] = T(NaN); bcy_h[ns + 1] = T(NaN); bcz_h[ns + 1] = T(NaN)

    # C8 low-4/high-4 LJ packing inside perm (matching ClusterPairs)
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

    # Slot-packed posq & s6_slot matching ClusterPairs padding convention (NaN coords, 0 charge/s6)
    nslots = length(perm_lj)
    posq_h = Vector{NTuple{4,T}}(undef, nslots)
    s6_slot_h = Vector{T}(undef, nslots)
    for k in 1:nslots
        idx = perm_lj[k]
        if idx == Int32(0)
            posq_h[k] = (T(NaN), T(NaN), T(NaN), zero(T))
            s6_slot_h[k] = zero(T)
        else
            posq_h[k] = (rx_h[idx], ry_h[idx], rz_h[idx], q_h[idx])
            s6_slot_h[k] = s6_h[idx]
        end
    end
    ord_h = Int32[i for i in perm_lj[1:(ns * 64)] if i != Int32(0)]
    return rx_h, ry_h, rz_h, q_h, s6_h, perm_lj, posq_h, s6_slot_h, (bcx_h, bcy_h, bcz_h), ord_h
end

@testset "Wave 1: Octant G/Vc, Coalesced posq/s6_slot, Dual Tiering & Even Smooth Mesh" verbose=true begin

    @testset "1. Even-Preferring Smooth Grid Snapping & Dual SMEM Tiering" begin
        for n in 32:256
            m = ES._resolve_mesh_dim(n, 4)
            @test m >= n
            @test iseven(m)
            @test ES.fft_friendly(m) == m
        end
        @test ES._resolve_mesh_dim(35, 4) == 36
        @test ES._resolve_mesh_dim(45, 4) == 48
        @test ES._resolve_mesh_dim(49, 4) == 50
        @test ES._resolve_mesh_dim(63, 4) == 64
        @test ES._resolve_mesh_dim(75, 4) == 80
        @test ES._resolve_mesh_dim(81, 4) == 84
        # Small grids (< 32) remain unchanged
        @test ES._resolve_mesh_dim(25, 4) == 25
        @test ES._resolve_mesh_dim(27, 4) == 27
        @test ES._resolve_mesh_dim(30, 4) == 30

        # Dual P=4 SMEM tier selection (1024 / 1280 / 1728)
        @test ES._p4_dual_tile_tier(20000, 32, 32, 32) == 1
        @test ES._p4_dual_tile_tier(45000, 48, 48, 48) == 2
        @test ES._p4_dual_tile_tier(6000, 64, 64, 64) == 3
    end

    @testset "2. Octant G/Vc Sizing & Anisotropic 6-Component Virial Parity (CompactFFT vs cuFFT)" begin
        L = (4.2, 4.7, 5.3)
        rng = MersenneTwister(20261126)
        N = 128
        # Skewed non-symmetric distribution producing strong non-zero off-diagonal virials Wxy, Wxz, Wyz
        rx_h = Float64[]; ry_h = Float64[]; rz_h = Float64[]; q_h = Float64[]; s6_h = Float64[]
        for i in 1:N
            u = mod(0.73 * (i / N) + 0.12 * randn(rng), 1.0)
            v = mod(0.61 * u + 0.25 * rand(rng), 1.0)
            w = mod(0.57 * u + 0.31 * v + 0.18 * rand(rng), 1.0)
            push!(rx_h, u * L[1]); push!(ry_h, v * L[2]); push!(rz_h, w * L[3])
            push!(q_h, isodd(i) ? 0.85 : -0.85)
            push!(s6_h, 0.22 + 0.15 * rand(rng))
        end
        ord = CuArray(Int32.(1:N))
        slot_of = Int32.(1:N)
        no_ex = Tuple{Int32,Int32,Float64}[]
        for T in (Float32, Float64)
            tol = T === Float64 ? 1e-12 : 5e-6
            rx = CuArray(T.(rx_h)); ry = CuArray(T.(ry_h)); rz = CuArray(T.(rz_h))
            q = CuArray(T.(q_h)); s6 = CuArray(T.(s6_h))
            fx1 = CUDA.zeros(T, N); fy1 = CUDA.zeros(T, N); fz1 = CUDA.zeros(T, N); ep1 = CUDA.zeros(T, N); V1 = CUDA.zeros(T, 6)
            fx2 = CUDA.zeros(T, N); fy2 = CUDA.zeros(T, N); fz2 = CUDA.zeros(T, N); ep2 = CUDA.zeros(T, N); V2 = CUDA.zeros(T, 6)

            mesh = (36, 40, 42)
            for (method, split, win) in (
                (:c2_esp, ES.C2ProlateSplit(1.0, 5.2), ES.C2ProlateWindow(4, 4.5)),
                (:p3m_ad, ES.GaussianSplit(3.2),       ES.BSplineWindow(4)),
                (:spme,   ES.GaussianSplit(3.2),       ES.BSplineWindow(4)),
            )
                spec = ES.ElectrostaticsSpec(; coulomb_prefactor=138.935, real_cutoff=1.0,
                                             split=split, window=win, mesh=mesh, influence=method)
                s_cmp = ES.ElectrostaticsSolver(spec, T, L, T.(q_h), no_ex, slot_of; compact_fft=true)
                s_ref = ES.ElectrostaticsSolver(spec, T, L, T.(q_h), no_ex, slot_of; compact_fft=false)
                noct = ES._octant_modes(mesh...)
                @test length(s_cmp.ws.G) == noct
                @test size(s_cmp.ws.Vc) == (6, noct)

                ES.mesh_transform!(s_cmp, rx, ry, rz, q, true, ord)
                ES.mesh_gather!(s_cmp, rx, ry, rz, q, fx1, fy1, fz1, ep1, V1, true, ord; set=true)
                ES.mesh_transform!(s_ref, rx, ry, rz, q, true, ord)
                ES.mesh_gather!(s_ref, rx, ry, rz, q, fx2, fy2, fz2, ep2, V2, true, ord; set=true)
                CUDA.synchronize()
                @test relrms(Array(fx1), Array(fx2)) < tol
                @test relrms(Array(fy1), Array(fy2)) < tol
                @test relrms(Array(fz1), Array(fz2)) < tol
                @test relrms(Array(ep1), Array(ep2)) < tol
                v1_h = Array(V1); v2_h = Array(V2)
                @test relrms(v1_h, v2_h) < tol
                # Verify shear components (4..6) are genuinely non-zero and agree
                @test maximum(abs.(v2_h[4:6])) > 1e-3
                @test relrms(v1_h[4:6], v2_h[4:6]) < 5 * tol
            end

            # Dispersion octant sizing & virial parity
            dspec = ES.DispersionSpec(; real_cutoff=1.0, split=ES.C2ProlateDispersionSplit(1.0, 5.2),
                                      window=ES.C2ProlateWindow(4, 4.5), mesh=mesh, influence=:c2_esp)
            sd_cmp = ES.DispersionSolver(dspec, T, L, T.(s6_h), no_ex, slot_of; compact_fft=true)
            sd_ref = ES.DispersionSolver(dspec, T, L, T.(s6_h), no_ex, slot_of; compact_fft=false)
            @test length(sd_cmp.ws.G) == ES._octant_modes(mesh...)
            @test size(sd_cmp.ws.Vc) == (6, ES._octant_modes(mesh...))
            ES.mesh_transform!(sd_cmp, rx, ry, rz, s6, true, ord)
            ES.mesh_gather!(sd_cmp, rx, ry, rz, s6, fx1, fy1, fz1, ep1, V1, true, ord; set=true)
            ES.mesh_transform!(sd_ref, rx, ry, rz, s6, true, ord)
            ES.mesh_gather!(sd_ref, rx, ry, rz, s6, fx2, fy2, fz2, ep2, V2, true, ord; set=true)
            CUDA.synchronize()
            @test relrms(Array(fx1), Array(fx2)) < tol
            @test relrms(Array(V1), Array(V2)) < tol
        end
    end

    @testset "3. part=:pre_solve/:post_solve & :clear/:spread_only/:fft Parity + Graph Capture" begin
        L = (4.6, 4.8, 5.0)
        mesh = (40, 40, 40)
        rx_h, ry_h, rz_h, q_h, s6_h, perm_h, posq_h, s6_slot_h, bc_h, ord_h = _make_posq_clusters(Float32, L, 8; seed=512)
        N = length(rx_h)
        slot_of = Int32.(1:N)
        no_ex = Tuple{Int32,Int32,Float64}[]
        rx = CuArray(rx_h); ry = CuArray(ry_h); rz = CuArray(rz_h)
        q = CuArray(q_h); s6 = CuArray(s6_h)
        perm = CuArray(perm_h); nsup = CuArray(Int32[8]); ord = CuArray(ord_h)
        posq = CuArray(posq_h); s6_slot = CuArray(s6_slot_h)
        bc = (CuArray(bc_h[1]), CuArray(bc_h[2]), CuArray(bc_h[3]))
        geom = CuArray(Float32[L[1], L[2], L[3], 0f0, 0f0, 0f0])

        spec = ES.ElectrostaticsSpec(; coulomb_prefactor=138.935, real_cutoff=1.0,
                                     split=ES.C2ProlateSplit(1.0, 5.2), window=ES.C2ProlateWindow(4, 4.5),
                                     mesh=mesh, influence=:c2_esp, net_charge=:background)
        dspec = ES.DispersionSpec(; real_cutoff=1.0, split=ES.C2ProlateDispersionSplit(1.0, 5.2),
                                  window=ES.C2ProlateWindow(4, 4.5), mesh=mesh, influence=:c2_esp)
        for compact in (true, false)
            sq = ES.ElectrostaticsSolver(spec, Float32, L, q_h, no_ex, slot_of; compact_fft=compact)
            sd = ES.DispersionSolver(dspec, Float32, L, s6_h, no_ex, slot_of; compact_fft=compact)
            dw = ES.DualMeshWorkspace(Float32, mesh; compact_fft=compact)

            # Single Coulomb: :all vs :pre_solve + :post_solve
            ES.mesh_transform!(sq, rx, ry, rz, q, true, ord; geom, perm, nsup, posq, bc)
            CUDA.synchronize()
            g_ref = Array(sq.ws.grid); a_ref = Array(sq.ws.acc)

            ES.mesh_transform!(sq, rx, ry, rz, q, true, ord; geom, part=:pre_solve, perm, nsup, posq, bc)
            ES.mesh_transform!(sq, rx, ry, rz, q, true, ord; geom, part=:post_solve, perm, nsup, posq, bc)
            CUDA.synchronize()
            @test relrms(Array(sq.ws.grid), g_ref) < 5e-6
            @test relrms(Array(sq.ws.acc), a_ref) < 5e-6

            # Single Dispersion: :all vs :pre_solve + :post_solve
            ES.mesh_transform!(sd, rx, ry, rz, s6, true, ord; geom, perm, nsup, posq, s6_slot, bc)
            CUDA.synchronize()
            gd_ref = Array(sd.ws.grid); ad_ref = Array(sd.ws.acc)

            ES.mesh_transform!(sd, rx, ry, rz, s6, true, ord; geom, part=:pre_solve, perm, nsup, posq, s6_slot, bc)
            ES.mesh_transform!(sd, rx, ry, rz, s6, true, ord; geom, part=:post_solve, perm, nsup, posq, s6_slot, bc)
            CUDA.synchronize()
            @test relrms(Array(sd.ws.grid), gd_ref) < 5e-6
            @test relrms(Array(sd.ws.acc), ad_ref) < 5e-6

            # Dual Mesh: :all vs :clear + :spread_only + :fft vs :pre_solve + :post_solve
            ES.dual_mesh_transform!(dw, sq, sd, rx, ry, rz, q, s6, true, ord; geom, perm, nsup, posq, s6_slot, bc)
            CUDA.synchronize()
            dg_ref = Array(dw.grid2); da_ref = Array(dw.acc)

            ES.dual_mesh_transform!(dw, sq, sd, rx, ry, rz, q, s6, true, ord; geom, part=:clear, perm, nsup, posq, s6_slot, bc)
            ES.dual_mesh_transform!(dw, sq, sd, rx, ry, rz, q, s6, true, ord; geom, part=:spread_only, perm, nsup, posq, s6_slot, bc)
            ES.dual_mesh_transform!(dw, sq, sd, rx, ry, rz, q, s6, true, ord; geom, part=:fft, perm, nsup, posq, s6_slot, bc)
            CUDA.synchronize()
            @test relrms(Array(dw.grid2), dg_ref) < 5e-6
            @test relrms(Array(dw.acc), da_ref) < 5e-6

            ES.dual_mesh_transform!(dw, sq, sd, rx, ry, rz, q, s6, true, ord; geom, part=:pre_solve, perm, nsup, posq, s6_slot, bc)
            ES.dual_mesh_transform!(dw, sq, sd, rx, ry, rz, q, s6, true, ord; geom, part=:post_solve, perm, nsup, posq, s6_slot, bc)
            CUDA.synchronize()
            @test relrms(Array(dw.grid2), dg_ref) < 5e-6
            @test relrms(Array(dw.acc), da_ref) < 5e-6
        end

        # Cold CUDA graph capture of :pre_solve + device_influence! + :post_solve
        sq = ES.ElectrostaticsSolver(spec, Float32, L, q_h, no_ex, slot_of; compact_fft=true)
        ES.device_influence!(sq, geom; launch=false, virial_mode=:full)
        g = NL.capture_graph() do
            ES.mesh_transform!(sq, rx, ry, rz, q, true, ord; geom, part=:pre_solve, perm=nothing, nsup, posq, bc)
            ES.device_influence!(sq, geom; launch=true, virial_mode=:full)
            ES.mesh_transform!(sq, rx, ry, rz, q, true, ord; geom, part=:post_solve, perm=nothing, nsup, posq, bc)
            nothing
        end
        exec = CUDA.instantiate(g)
        CUDA.launch(exec); CUDA.synchronize()
        @test all(isfinite, Array(sq.ws.grid))
        @test all(isfinite, Array(sq.ws.acc))
    end

    @testset "4. Coalesced posq + s6_slot + bc Centroid Parity (Single, Dispersion & Dual Tiers)" begin
        L = (4.8, 5.0, 5.2)
        for T in (Float32, Float64)
            tol = T === Float64 ? 1e-12 : 4e-6
            rx_h, ry_h, rz_h, q_h, s6_h, perm_h, posq_h, s6_slot_h, bc_h, ord_h = _make_posq_clusters(T, L, 10; seed=719)
            N = length(rx_h)
            slot_of = Int32.(1:N)
            no_ex = Tuple{Int32,Int32,Float64}[]
            rx = CuArray(rx_h); ry = CuArray(ry_h); rz = CuArray(rz_h)
            q = CuArray(q_h); s6 = CuArray(s6_h)
            perm = CuArray(perm_h); nsup = CuArray(Int32[10]); ord = CuArray(ord_h)
            posq = CuArray(posq_h); s6_slot = CuArray(s6_slot_h)
            bc = (CuArray(bc_h[1]), CuArray(bc_h[2]), CuArray(bc_h[3]))
            short_posq = CUDA.fill((0.0f0, 0.0f0, 0.0f0, 0.0f0), 1) # simulates Float64 dummy L.posq

            for mesh in ((32, 32, 32), (40, 40, 40), (48, 48, 48))
                spec = ES.ElectrostaticsSpec(; coulomb_prefactor=138.935, real_cutoff=1.0,
                                             split=ES.C2ProlateSplit(1.0, 5.2), window=ES.C2ProlateWindow(4, 4.5),
                                             mesh=mesh, influence=:c2_esp, net_charge=:background)
                dspec = ES.DispersionSpec(; real_cutoff=1.0, split=ES.C2ProlateDispersionSplit(1.0, 5.2),
                                          window=ES.C2ProlateWindow(4, 4.5), mesh=mesh, influence=:c2_esp)
                sq = ES.ElectrostaticsSolver(spec, T, L, q_h, no_ex, slot_of)
                sd = ES.DispersionSolver(dspec, T, L, s6_h, no_ex, slot_of)
                dw = ES.DualMeshWorkspace(T, mesh)

                fx_r = CUDA.zeros(T, N); fy_r = CUDA.zeros(T, N); fz_r = CUDA.zeros(T, N); ep_r = CUDA.zeros(T, N); V_r = CUDA.zeros(T, 6)
                fx_p = CUDA.zeros(T, N); fy_p = CUDA.zeros(T, N); fz_p = CUDA.zeros(T, N); ep_p = CUDA.zeros(T, N); V_p = CUDA.zeros(T, 6)

                # A. Single Coulomb: atom-ordered reference vs posq (perm=nothing on spread!) & posq+bc
                ES.mesh_transform!(sq, rx, ry, rz, q, true, ord; perm, nsup)
                ES.mesh_gather!(sq, rx, ry, rz, q, fx_r, fy_r, fz_r, ep_r, V_r, true, ord; perm, nsup, set=true)
                for (use_bc, p_sp) in ((nothing, nothing), (bc, nothing), (bc, perm))
                    ES.mesh_transform!(sq, rx, ry, rz, q, true, ord; perm=p_sp, nsup, posq, bc=use_bc)
                    ES.mesh_gather!(sq, rx, ry, rz, q, fx_p, fy_p, fz_p, ep_p, V_p, true, ord; perm, nsup, posq, bc=use_bc, set=true)
                    CUDA.synchronize()
                    @test relrms(Array(fx_p), Array(fx_r)) < tol
                    @test relrms(Array(fy_p), Array(fy_r)) < tol
                    @test relrms(Array(fz_p), Array(fz_r)) < tol
                    @test relrms(Array(ep_p), Array(ep_r)) < tol
                    @test relrms(Array(V_p), Array(V_r)) < tol
                end
                # Short/mismatched posq safely falls back to atom-ordered path
                ES.mesh_transform!(sq, rx, ry, rz, q, true, ord; perm, nsup, posq=short_posq)
                ES.mesh_gather!(sq, rx, ry, rz, q, fx_p, fy_p, fz_p, ep_p, V_p, true, ord; perm, nsup, posq=short_posq, set=true)
                CUDA.synchronize()
                @test relrms(Array(fx_p), Array(fx_r)) < tol

                # B. Single Dispersion: posq + s6_slot (must NOT use q from posq[4])
                ES.mesh_transform!(sd, rx, ry, rz, s6, true, ord; perm, nsup)
                ES.mesh_gather!(sd, rx, ry, rz, s6, fx_r, fy_r, fz_r, ep_r, V_r, true, ord; perm, nsup, set=true)
                ES.mesh_transform!(sd, rx, ry, rz, s6, true, ord; perm=nothing, nsup, posq, s6_slot, bc)
                ES.mesh_gather!(sd, rx, ry, rz, s6, fx_p, fy_p, fz_p, ep_p, V_p, true, ord; perm, nsup, posq, s6_slot, bc, set=true)
                CUDA.synchronize()
                @test relrms(Array(fx_p), Array(fx_r)) < tol
                @test relrms(Array(fy_p), Array(fy_r)) < tol
                @test relrms(Array(fz_p), Array(fz_r)) < tol
                @test relrms(Array(ep_p), Array(ep_r)) < tol
                @test relrms(Array(V_p), Array(V_r)) < tol

                # C. Dual Mesh: atom-ordered vs posq+s6_slot (with tight tile_d & dmax==0/qmax==0/empty blocks)
                for set_mode in (true, false)
                    fill!(fx_r, T(0.3)); fill!(fy_r, T(-0.2)); fill!(fz_r, T(0.1)); fill!(ep_r, T(0.5))
                    fill!(fx_p, T(0.3)); fill!(fy_p, T(-0.2)); fill!(fz_p, T(0.1)); fill!(ep_p, T(0.5))
                    ES.dual_mesh_transform!(dw, sq, sd, rx, ry, rz, q, s6, true, ord; perm, nsup)
                    ES.dual_mesh_gather!(dw, sq, sd, rx, ry, rz, q, s6, fx_r, fy_r, fz_r, ep_r, V_r, true, ord; perm, nsup, set=set_mode)
                    ES.dual_mesh_transform!(dw, sq, sd, rx, ry, rz, q, s6, true, ord; perm=nothing, nsup, posq, s6_slot, bc)
                    ES.dual_mesh_gather!(dw, sq, sd, rx, ry, rz, q, s6, fx_p, fy_p, fz_p, ep_p, V_p, true, ord; perm, nsup, posq, s6_slot, bc, set=set_mode)
                    CUDA.synchronize()
                    @test relrms(Array(fx_p), Array(fx_r)) < tol
                    @test relrms(Array(fy_p), Array(fy_r)) < tol
                    @test relrms(Array(fz_p), Array(fz_r)) < tol
                    @test relrms(Array(ep_p), Array(ep_r)) < tol
                    @test relrms(Array(V_p), Array(V_r)) < tol
                end
            end
        end
    end

    @testset "5. Zero Local-Memory Spill Invariant Across All Wave 1 Float32 Kernels" begin
        L = (4.8, 4.8, 4.8); mesh = (48, 48, 48)
        K1, K2, K3 = Int32.(mesh); noct = ES._octant_modes(mesh...)
        spec = ES.ElectrostaticsSpec(; coulomb_prefactor=138.935, real_cutoff=1.0,
                                     split=ES.C2ProlateSplit(1.0, 5.2), window=ES.C2ProlateWindow(4, 4.5),
                                     mesh=mesh, influence=:c2_esp)
        sq = ES.ElectrostaticsSolver(spec, Float32, L, Float32[1f0, -1f0], Tuple{Int32,Int32,Float64}[], Int32[1, 2])
        geom = CuArray(Float32[L[1], L[2], L[3], 0f0, 0f0, 0f0])
        st = sq.stencil

        gq = CUDA.zeros(Float32, prod(mesh)); gd = CUDA.zeros(Float32, prod(mesh))
        posq = CUDA.fill((0.0f0, 0.0f0, 0.0f0, 0.0f0), 64); s6s = CUDA.zeros(Float32, 64)
        perm = CUDA.zeros(Int32, 64); nsup = CuArray(Int32[1])
        fx = CUDA.zeros(Float32, 64); fy = CUDA.zeros(Float32, 64); fz = CUDA.zeros(Float32, 64); ep = CUDA.zeros(Float32, 64)
        bc = (CUDA.zeros(Float32, 1), CUDA.zeros(Float32, 1), CUDA.zeros(Float32, 1))

        # Single-mesh posq spread & gather
        for cap in (ES.SPREAD_P4_SMALL_TILE_CAP_F32, ES.SPREAD_P4_TILE_CAP_F32, ES.SPREAD_P4_LARGE_TILE_CAP_F32), bcv in (nothing, bc)
            k1 = @cuda launch=false ES._spread_p4_tpa1_posq_supercluster_kernel!(gq, posq, nsup, geom, K1, K2, K3, st, bcv, Val(cap))
            @test CUDA.memory(k1).local == 0
            k2 = @cuda launch=false ES._spread_p4_tpa1_posq_s6_supercluster_kernel!(gq, posq, s6s, nsup, geom, K1, K2, K3, st, bcv, Val(cap))
            @test CUDA.memory(k2).local == 0
        end
        for cap in (ES.GATHER_P4_SMALL_TILE_CAP_F32, ES.GATHER_TILE_CAP_F32, ES.GATHER_P4_LARGE_TILE_CAP_F32),
            en in (false, true), stv in (false, true), bcv in (nothing, bc)
            k1 = @cuda launch=false ES._gather_ad_lines_posq_smem_kernel!(fx, fy, fz, ep, posq, perm, nsup, gq, geom, K1, K2, K3, st, 0.0, bcv, Val(cap), Val(en), Val(stv))
            @test CUDA.memory(k1).local == 0
            k2 = @cuda launch=false ES._gather_ad_lines_posq_s6_smem_kernel!(fx, fy, fz, ep, posq, s6s, perm, nsup, gq, geom, K1, K2, K3, st, 0.0, bcv, Val(cap), Val(en), Val(stv))
            @test CUDA.memory(k2).local == 0
        end

        # Dual-mesh posq tiered spread & gather
        for cap in (ES.SPREAD_P4_DUAL_SMALL_TILE_CAP_F32, ES.SPREAD_P4_DUAL_MED_TILE_CAP_F32, ES.SPREAD_P4_DUAL_TILE_CAP_F32), bcv in (nothing, bc)
            k = @cuda launch=false ES._spread_dual_p4_posq_supercluster_kernel!(gq, gd, posq, s6s, nsup, geom, K1, K2, K3, st, bcv, Val(cap))
            @test CUDA.memory(k).local == 0
        end
        for cap in (ES.GATHER_P4_DUAL_SMALL_TILE_CAP_F32, ES.GATHER_P4_DUAL_MED_TILE_CAP_F32, ES.GATHER_P4_DUAL_TILE_CAP_F32),
            en in (false, true), stv in (false, true), bcv in (nothing, bc)
            k = @cuda launch=false ES._gather_dual_p4_posq_ad_lines_smem_kernel!(fx, fy, fz, ep, posq, s6s, perm, nsup, gq, gd, geom, K1, K2, K3, st, 0.0, 0.0, bcv, Val(cap), Val(en), Val(stv))
            @test CUDA.memory(k).local == 0
        end

        # Octant PencilZ & Influence kernels
        p = ES.maybe_compact_fft_plan(Float32, mesh)
        EVENX, FX, FY, FZ, TX = typeof(p).parameters[2:6]
        nm = (Int(K1) ÷ 2 + 1) * Int(K2) * Int(K3)
        sf = CUDA.zeros(ComplexF32, 2 * nm)
        Gq = CUDA.ones(Float32, noct); Vcq = CUDA.zeros(Float32, 6, noct)
        acc = CUDA.zeros(Float64, 7)
        for dual in (false, true), (en, vir) in ((false, false), (true, false), (true, true))
            kz = @cuda launch=false ES._pencil_z_solve_bwd_kernel!(sf, Gq, Vcq, Gq, Vcq, acc, p.tw_z,
                                                                   Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX),
                                                                   Val(en), Val(vir), Val(dual))
            @test CUDA.memory(kz).local == 0
        end
        c = ES._influence_tables(sq)
        U1, U2, U3 = c.tables
        # Cold NPT-refresh influence kernels (run only on box resize; small ABI frame <= 32 B)
        for vm in (:none, :trace, :full)
            kc = @cuda launch=false ES._influence_alias_c2fast_kernel!(Gq, Vcq, U1, U2, U3, K1, K2, K3, geom, Float64(sq.C), c.spectral, Val(vm))
            @test CUDA.memory(kc).local <= 32
            ka = @cuda launch=false ES._influence_alias_kernel!(Gq, Vcq, U1, U2, U3, K1, K2, K3, geom, Float64(sq.C), c.spectral, Int32(sq.spec.alias_order), Val(false), Float32, Val(vm))
            @test CUDA.memory(ka).local <= 32
        end
    end
end

end # module
