module W2RecipMeshGPUChecks
# Comprehensive GPU verification for Wave 2 reciprocal-space spread & gather optimizations:
# - Single-mesh P=4 (tpa1 64-thr & backwards-compat 128-thr) and P!=4 SMEM spread & gather
# - Dual-mesh P=4 (tpa2 128-thr, C8 2-bit atom remap, has_d fast path) and P!=4 SMEM spread & gather
# - NOWRAP & periodic-wrap (X, Y, Z, XYZ) tile paths, non-cubic meshes, TypeWeights & CuArray s6
# - Empty/pure-q/pure-d superclusters, padding slots, tail blocks (S_id > ns), SET & ENERGY modes
# - SMEM CAP overflow global fallbacks & extreme Float32 scale_ok fallback
# - Zero local-memory spill invariant on hot P=4 Float32 kernels
# - End-to-end ClusterBackend parity & CUDA graph capture + dynamic geom box-scaling replay
using Test, CUDA, ParticleDynamics, LinearAlgebra, Random

const ES = ParticleDynamics.Electrostatics
const SC = ParticleDynamics.SimulationCore
const NL = ParticleDynamics.NeighborLists
const CP = ParticleDynamics.ClusterPairs

relrms(a, b) = norm(Float64.(a) .- Float64.(b)) / max(norm(Float64.(b)), 1e-30)

function make_ljpacked_perm(perm::Vector{Int32}, ns::Int, s6_host::Vector)
    out = copy(perm)
    for s in 0:(ns - 1), c in 0:7
        base = s * 64 + c * 8
        lj = Int32[]; nolj = Int32[]; zs = Int32[]
        for p in 1:8
            i = perm[base + p]
            if i == Int32(0)
                push!(zs, i)
            elseif s6_host[i] != 0
                push!(lj, i)
            else
                push!(nolj, i)
            end
        end
        comb = vcat(lj, nolj, zs)
        for p in 1:8
            out[base + p] = comb[p]
        end
    end
    return out
end

# Build clustered super-cluster test coordinates exercising interior (NOWRAP) and
# X/Y/Z/XYZ periodic-boundary-straddling super-clusters, plus optional empty/pure-q/pure-d blocks.
function make_clustered_data(::Type{T}, L::NTuple{3,Float64}, ns::Int;
                             seed::Int=101, include_special_blocks::Bool=true,
                             pad_tail_blocks::Int=2, pad_slots::Bool=true) where {T}
    rng = MersenneTwister(seed)
    N = ns * 64
    rx_h = Vector{T}(undef, N)
    ry_h = Vector{T}(undef, N)
    rz_h = Vector{T}(undef, N)
    q_h = Vector{T}(undef, N)
    s6_h = Vector{T}(undef, N)
    perm_h = zeros(Int32, (ns + pad_tail_blocks) * 64)

    # Centers: mix interior blocks (NOWRAP) and boundary blocks (wrap X, Y, Z, XY, XZ, YZ, XYZ).
    centers = NTuple{3,Float64}[
        (0.02 * L[1], 0.50 * L[2], 0.50 * L[3]),  # wrap X
        (0.50 * L[1], 0.01 * L[2], 0.50 * L[3]),  # wrap Y
        (0.50 * L[1], 0.50 * L[2], 0.99 * L[3]),  # wrap Z
        (0.99 * L[1], 0.01 * L[2], 0.99 * L[3]),  # wrap XYZ
        (0.35 * L[1], 0.42 * L[2], 0.48 * L[3]),  # interior NOWRAP
        (0.62 * L[1], 0.58 * L[2], 0.37 * L[3]),  # interior NOWRAP
    ]

    for s in 1:ns
        cx, cy, cz = centers[mod1(s, length(centers))]
        # Shift by integer box multiples on some blocks to exercise periodic wrapping in _grid_cell_p4.
        shift_x = (s % 3 == 0) ? -L[1] : ((s % 5 == 0) ? L[1] : 0.0)
        shift_y = (s % 4 == 0) ? L[2] : 0.0
        shift_z = (s % 2 == 0) ? -L[3] : 0.0
        for a in 1:64
            i = (s - 1) * 64 + a
            rx_h[i] = T(cx + shift_x + 0.16 * L[1] * (rand(rng) - 0.5))
            ry_h[i] = T(cy + shift_y + 0.16 * L[2] * (rand(rng) - 0.5))
            rz_h[i] = T(cz + shift_z + 0.16 * L[3] * (rand(rng) - 0.5))
            if include_special_blocks && s == ns
                # All-zero (q == 0, s6 == 0) supercluster
                q_h[i] = zero(T); s6_h[i] = zero(T)
            elseif include_special_blocks && s == ns - 1
                # Pure-charge supercluster (dmax == 0)
                q_h[i] = T(isodd(a) ? 0.65 : -0.65); s6_h[i] = zero(T)
            elseif include_special_blocks && s == ns - 2
                # Pure-dispersion supercluster (qmax == 0)
                q_h[i] = zero(T); s6_h[i] = T(0.1 + 0.4 * rand(rng))
            else
                # Water-like mix: ~67% have s6 == 0, some have q == 0
                q_h[i] = (a % 11 == 0) ? zero(T) : T(2.0 * rand(rng) - 1.0)
                s6_h[i] = (a % 3 == 1) ? T(0.2 + 0.5 * rand(rng)) : zero(T)
            end
            # Leave a few padded zero slots in block 1 to exercise i == 0 handling.
            if pad_slots && s == 1 && a > 58
                perm_h[i] = Int32(0)
            else
                perm_h[i] = Int32(i)
            end
        end
    end

    # Active particle order for reference line kernels (exactly matches non-zero entries in perm[1:64*ns])
    ord_h = Int32[i for i in perm_h[1:(ns * 64)] if i != Int32(0)]
    return rx_h, ry_h, rz_h, q_h, s6_h, perm_h, ord_h
end

function make_type_weights(::Type{T}, s6_h::Vector{T}) where {T}
    # Pack exact per-atom s6 values through SimulationCore.TypeWeights to verify `_const_ro` pass-through.
    # Return backing CuArrays alongside the device wrapper so they stay GC-rooted during kernel calls.
    N = length(s6_h)
    tid = CuArray(Int32.(1:N))
    vals = CuArray(s6_h)
    return tid, vals, SC.TypeWeights(CUDA.cudaconvert(tid), CUDA.cudaconvert(vals))
end

@testset "Wave 2 Reciprocal-Space Spread & Gather GPU Suite" verbose=true begin

    @testset "1. Single-Mesh Spread & Gather Parity (P=4 C2Prolate, BSpline4, P=6; Float32 & Float64)" begin
        L = (3.6, 4.0, 4.4)
        mesh = (32, 36, 40)
        K1, K2, K3 = Int32.(mesh)
        ns = 10
        nsmax = ns + 2

        for (T, tol_sp, tol_ga) in ((Float64, 1e-13, 1e-13), (Float32, 5e-6, 2e-6))
            rx_h, ry_h, rz_h, q_h, s6_h, perm_h, ord_h = make_clustered_data(T, L, ns; seed=11)
            rx = CuArray(rx_h); ry = CuArray(ry_h); rz = CuArray(rz_h); q = CuArray(q_h)
            perm = CuArray(perm_h); nsup = CuArray(Int32[ns]); ord = CuArray(ord_h)
            Lt = T.(L)
            Lgeom = CuArray(T[L[1], L[2], L[3], zero(T), zero(T), zero(T)])
            rng = MersenneTwister(22)
            pot = CuArray(T.(randn(rng, prod(mesh))))
            N = length(rx_h)

            for (wname, win) in (
                ("C2Prolate4", ES.C2ProlateWindow(4, 4.5)),
                ("BSpline4",   ES.BSplineWindow(4)),
                ("C2Prolate6", ES.C2ProlateWindow(6, 7.5)),
            )
                stencil = ES.device_stencil(win, T)
                P = ES._stencil_order(stencil)
                @testset "$wname ($T)" begin
                    # Reference line spread
                    g_ref = CUDA.zeros(T, prod(mesh))
                    @cuda threads=128 blocks=cld(length(ord_h) * ES.MESH_LANES, 128) ES._spread_lines_kernel!(
                        g_ref, rx, ry, rz, q, ord, Lt, K1, K2, K3, stencil, nothing)
                    CUDA.synchronize()
                    g_ref_h = Array(g_ref)

                    # Test both tuple box and device geom box
                    for (blbl, box_arg) in (("tuple", Lt), ("geom", Lgeom))
                        g_sm = CUDA.zeros(T, prod(mesh))
                        ES._launch_spread_supercluster!(g_sm, rx, ry, rz, q, perm, nsup, box_arg, K1, K2, K3, stencil, nsmax)
                        CUDA.synchronize()
                        @test relrms(Array(g_sm), g_ref_h) < tol_sp

                        if P == 4
                            # Also verify backwards-compatible 128-thr _spread_p4_supercluster_kernel! directly
                            g_128 = CUDA.zeros(T, prod(mesh))
                            @cuda threads=ES.SPREAD_P4_SMEM_THREADS blocks=nsmax ES._spread_p4_supercluster_kernel!(
                                g_128, rx, ry, rz, q, perm, nsup, box_arg, K1, K2, K3, stencil,
                                ES._spread_tile_cap(T, Val(4)))
                            CUDA.synchronize()
                            @test relrms(Array(g_128), g_ref_h) < tol_sp
                        end
                    end

                    # Gather parity: SET in (true, false), ENERGY in (false, true), tuple & geom box
                    for set_flag in (true, false), en_flag in (false, true)
                        box_arg = set_flag ? Lgeom : Lt
                        fx_0 = CuArray(T.(randn(rng, N))); fy_0 = CuArray(T.(randn(rng, N))); fz_0 = CuArray(T.(randn(rng, N)))
                        ep_0 = CuArray(T.(randn(rng, N)))
                        fx_r = copy(fx_0); fy_r = copy(fy_0); fz_r = copy(fz_0); ep_r = copy(ep_0)
                        fx_s = copy(fx_0); fy_s = copy(fy_0); fz_s = copy(fz_0); ep_s = copy(ep_0)

                        @cuda threads=128 blocks=cld(length(ord_h) * ES.MESH_LANES, 128) ES._gather_ad_lines_kernel!(
                            fx_r, fy_r, fz_r, ep_r, rx, ry, rz, q, ord, pot, box_arg, K1, K2, K3,
                            stencil, 0.234, Val(en_flag), Val(set_flag))
                        cap_v = (P == 4 && T === Float32) ? Val(1280) : ES._gather_tile_cap(T)
                        @cuda threads=ES.GATHER_SMEM_THREADS blocks=nsmax ES._gather_ad_lines_smem_kernel!(
                            fx_s, fy_s, fz_s, ep_s, rx, ry, rz, q, perm, nsup, pot, box_arg, K1, K2, K3,
                            stencil, 0.234, cap_v, Val(en_flag), Val(set_flag))
                        CUDA.synchronize()

                        @test relrms(Array(fx_s), Array(fx_r)) < tol_ga
                        @test relrms(Array(fy_s), Array(fy_r)) < tol_ga
                        @test relrms(Array(fz_s), Array(fz_r)) < tol_ga
                        if en_flag
                            @test relrms(Array(ep_s), Array(ep_r)) < tol_ga
                        else
                            @test Array(ep_s) == Array(ep_0)
                        end
                        # Verify empty all-zero supercluster (block ns) respected SET vs ADD semantics
                        empty_rng = ((ns - 1) * 64 + 1):(ns * 64)
                        if set_flag
                            @test all(iszero, Array(fx_s)[empty_rng])
                            @test all(iszero, Array(fy_s)[empty_rng])
                            @test all(iszero, Array(fz_s)[empty_rng])
                            en_flag && @test all(iszero, Array(ep_s)[empty_rng])
                        else
                            @test Array(fx_s)[empty_rng] == Array(fx_0)[empty_rng]
                            @test Array(fy_s)[empty_rng] == Array(fy_0)[empty_rng]
                            @test Array(fz_s)[empty_rng] == Array(fz_0)[empty_rng]
                            en_flag && @test Array(ep_s)[empty_rng] == Array(ep_0)[empty_rng]
                        end
                    end
                end
            end

            # Verify TypeWeights wrapper works through single-mesh spread & gather (DispersionSolver path)
            @testset "Single-mesh TypeWeights ($T)" begin
                _tw_tid, _tw_vals, tw = make_type_weights(T, s6_h)
                stencil = ES.device_stencil(ES.C2ProlateWindow(4, 4.5), T)
                g_ref = CUDA.zeros(T, prod(mesh)); g_sm = CUDA.zeros(T, prod(mesh))
                @cuda threads=128 blocks=cld(length(ord_h) * ES.MESH_LANES, 128) ES._spread_lines_kernel!(
                    g_ref, rx, ry, rz, tw, ord, Lgeom, K1, K2, K3, stencil, nothing)
                ES._launch_spread_supercluster!(g_sm, rx, ry, rz, tw, perm, nsup, Lgeom, K1, K2, K3, stencil, nsmax)
                CUDA.synchronize()
                @test relrms(Array(g_sm), Array(g_ref)) < tol_sp

                fx_r = CUDA.zeros(T, N); fy_r = CUDA.zeros(T, N); fz_r = CUDA.zeros(T, N); ep_r = CUDA.zeros(T, N)
                fx_s = CUDA.zeros(T, N); fy_s = CUDA.zeros(T, N); fz_s = CUDA.zeros(T, N); ep_s = CUDA.zeros(T, N)
                @cuda threads=128 blocks=cld(length(ord_h) * ES.MESH_LANES, 128) ES._gather_disp_ad_lines_kernel!(
                    fx_r, fy_r, fz_r, ep_r, rx, ry, rz, tw, ord, pot, Lgeom, K1, K2, K3, stencil, 0.31, Val(true), Val(true))
                @cuda threads=ES.GATHER_SMEM_THREADS blocks=nsmax ES._gather_ad_lines_smem_kernel!(
                    fx_s, fy_s, fz_s, ep_s, rx, ry, rz, tw, perm, nsup, pot, Lgeom, K1, K2, K3, stencil, -0.31,
                    ES._gather_tile_cap(T), Val(true), Val(true))
                CUDA.synchronize()
                @test relrms(Array(fx_s), Array(fx_r)) < tol_ga
                @test relrms(Array(fy_s), Array(fy_r)) < tol_ga
                @test relrms(Array(fz_s), Array(fz_r)) < tol_ga
                @test relrms(Array(ep_s), Array(ep_r)) < tol_ga
            end
            GC.gc(); CUDA.reclaim()
        end
    end

    @testset "2. Dual-Mesh Spread & Gather Parity (orig & ljpacked perm, TypeWeights, Float32 & Float64)" begin
        L = (3.6, 4.0, 4.4)
        mesh = (32, 36, 40)
        K1, K2, K3 = Int32.(mesh)
        ns = 10
        nsmax = ns + 2

        for (T, tol_sp, tol_ga) in ((Float64, 1e-13, 1e-13), (Float32, 5e-6, 2e-6))
            rx_h, ry_h, rz_h, q_h, s6_h, perm_h, ord_h = make_clustered_data(T, L, ns; seed=33)
            perm_lj_h = make_ljpacked_perm(perm_h, ns, s6_h)
            rx = CuArray(rx_h); ry = CuArray(ry_h); rz = CuArray(rz_h); q = CuArray(q_h)
            s6_arr = CuArray(s6_h); _tw_tid, _tw_vals, s6_tw = make_type_weights(T, s6_h)
            perm = CuArray(perm_h); perm_lj = CuArray(perm_lj_h)
            nsup = CuArray(Int32[ns]); ord = CuArray(ord_h)
            Lt = T.(L)
            Lgeom = CuArray(T[L[1], L[2], L[3], zero(T), zero(T), zero(T)])
            rng = MersenneTwister(44)
            pot_q = CuArray(T.(randn(rng, prod(mesh))))
            pot_d = CuArray(T.(randn(rng, prod(mesh))))
            N = length(rx_h)

            for (wname, win) in (
                ("C2Prolate4", ES.C2ProlateWindow(4, 4.5)),
                ("BSpline4",   ES.BSplineWindow(4)),
                ("C2Prolate6", ES.C2ProlateWindow(6, 7.5)),
            )
                stencil = ES.device_stencil(win, T)
                P = ES._stencil_order(stencil)
                @testset "$wname ($T)" begin
                    gq_ref = CUDA.zeros(T, prod(mesh)); gd_ref = CUDA.zeros(T, prod(mesh))
                    @cuda threads=128 blocks=cld(length(ord_h) * ES.MESH_LANES, 128) ES._spread_dual_lines_kernel!(
                        gq_ref, gd_ref, rx, ry, rz, q, s6_arr, ord, Lt, K1, K2, K3, stencil)
                    CUDA.synchronize()
                    gq_rh = Array(gq_ref); gd_rh = Array(gd_ref)

                    for (plbl, p_dev, s6_dev, box_arg) in (
                        ("orig+arr+tuple",  perm,    s6_arr, Lt),
                        ("ljpack+tw+geom",  perm_lj, s6_tw,  Lgeom),
                    )
                        gq_sm = CUDA.zeros(T, prod(mesh)); gd_sm = CUDA.zeros(T, prod(mesh))
                        if P == 4
                            @cuda threads=ES.SPREAD_P4_SMEM_THREADS blocks=nsmax ES._spread_dual_p4_supercluster_kernel!(
                                gq_sm, gd_sm, rx, ry, rz, q, s6_dev, p_dev, nsup, box_arg, K1, K2, K3, stencil,
                                ES._spread_dual_tile_cap(T, Val(4)))
                        else
                            @cuda threads=ES.SPREAD_SMEM_THREADS blocks=nsmax ES._spread_dual_supercluster_kernel!(
                                gq_sm, gd_sm, rx, ry, rz, q, s6_dev, p_dev, nsup, box_arg, K1, K2, K3, stencil,
                                ES._spread_dual_tile_cap(T))
                        end
                        CUDA.synchronize()
                        @test relrms(Array(gq_sm), gq_rh) < tol_sp
                        @test relrms(Array(gd_sm), gd_rh) < tol_sp

                        for set_flag in (true, false), en_flag in (false, true)
                            fx_0 = CuArray(T.(randn(rng, N))); fy_0 = CuArray(T.(randn(rng, N))); fz_0 = CuArray(T.(randn(rng, N)))
                            ep_0 = CuArray(T.(randn(rng, N)))
                            fx_r = copy(fx_0); fy_r = copy(fy_0); fz_r = copy(fz_0); ep_r = copy(ep_0)
                            fx_s = copy(fx_0); fy_s = copy(fy_0); fz_s = copy(fz_0); ep_s = copy(ep_0)

                            @cuda threads=128 blocks=cld(length(ord_h) * ES.MESH_LANES, 128) ES._gather_ad_dual_lines_kernel!(
                                fx_r, fy_r, fz_r, ep_r, rx, ry, rz, q, s6_dev, ord, pot_q, pot_d, box_arg,
                                K1, K2, K3, stencil, 0.17, -0.29, Val(en_flag), Val(set_flag))
                            if P == 4
                                @cuda threads=ES.GATHER_P4_SMEM_THREADS blocks=nsmax ES._gather_dual_p4_ad_lines_smem_kernel!(
                                    fx_s, fy_s, fz_s, ep_s, rx, ry, rz, q, s6_dev, p_dev, nsup, pot_q, pot_d, box_arg,
                                    K1, K2, K3, stencil, 0.17, -0.29,
                                    ES._gather_dual_tile_cap(T, Val(4)), Val(en_flag), Val(set_flag))
                            else
                                @cuda threads=ES.GATHER_SMEM_THREADS blocks=nsmax ES._gather_dual_ad_lines_smem_kernel!(
                                    fx_s, fy_s, fz_s, ep_s, rx, ry, rz, q, s6_dev, p_dev, nsup, pot_q, pot_d, box_arg,
                                    K1, K2, K3, stencil, 0.17, -0.29,
                                    ES._gather_dual_tile_cap(T), Val(en_flag), Val(set_flag))
                            end
                            CUDA.synchronize()

                            @test relrms(Array(fx_s), Array(fx_r)) < tol_ga
                            @test relrms(Array(fy_s), Array(fy_r)) < tol_ga
                            @test relrms(Array(fz_s), Array(fz_r)) < tol_ga
                            if en_flag
                                @test relrms(Array(ep_s), Array(ep_r)) < tol_ga
                            else
                                @test Array(ep_s) == Array(ep_0)
                            end
                            empty_rng = ((ns - 1) * 64 + 1):(ns * 64)
                            if set_flag
                                @test all(iszero, Array(fx_s)[empty_rng])
                                @test all(iszero, Array(fy_s)[empty_rng])
                                @test all(iszero, Array(fz_s)[empty_rng])
                                en_flag && @test all(iszero, Array(ep_s)[empty_rng])
                            else
                                @test Array(fx_s)[empty_rng] == Array(fx_0)[empty_rng]
                                @test Array(fy_s)[empty_rng] == Array(fy_0)[empty_rng]
                                @test Array(fz_s)[empty_rng] == Array(fz_0)[empty_rng]
                                en_flag && @test Array(ep_s)[empty_rng] == Array(ep_0)[empty_rng]
                            end
                        end
                    end
                end
            end
            GC.gc(); CUDA.reclaim()
        end
    end

    @testset "3. SMEM CAP Overflow Global Fallback & Extreme Float32 Scale Fallback" begin
        L = (4.0, 4.0, 4.0)
        mesh = (24, 24, 24)
        K1, K2, K3 = Int32.(mesh)
        ns = 3
        N = ns * 64
        rng = MersenneTwister(77)

        for (T, tol) in ((Float64, 1e-13), (Float32, 2e-6))
            # Spread atoms uniformly across the full box so EVERY tile exceeds CAP=128 and takes global fallback.
            rx = CuArray(T.(L[1] .* rand(rng, N)))
            ry = CuArray(T.(L[2] .* rand(rng, N)))
            rz = CuArray(T.(L[3] .* rand(rng, N)))
            q  = CuArray(T.(2.0 .* rand(rng, N) .- 1.0))
            s6 = CuArray(T.([i % 3 == 0 ? 0.0 : (0.2 + 0.5 * rand(rng)) for i in 1:N]))
            perm = CuArray(Int32.(1:N)); nsup = CuArray(Int32[ns]); ord = CuArray(Int32.(1:N))
            Lt = T.(L)
            pot_q = CuArray(T.(randn(rng, prod(mesh))))
            pot_d = CuArray(T.(randn(rng, prod(mesh))))
            stencil = ES.device_stencil(ES.C2ProlateWindow(4, 4.5), T)

            # Single spread (tpa1 & tpa2) with forced CAP=64 overflow
            g_ref = CUDA.zeros(T, prod(mesh)); g_t1 = CUDA.zeros(T, prod(mesh)); g_t2 = CUDA.zeros(T, prod(mesh))
            @cuda threads=128 blocks=cld(N * ES.MESH_LANES, 128) ES._spread_lines_kernel!(
                g_ref, rx, ry, rz, q, ord, Lt, K1, K2, K3, stencil, nothing)
            @cuda threads=ES.SPREAD_P4_SINGLE_SMEM_THREADS blocks=ns ES._spread_p4_tpa1_supercluster_kernel!(
                g_t1, rx, ry, rz, q, perm, nsup, Lt, K1, K2, K3, stencil, Val(64))
            @cuda threads=ES.SPREAD_P4_SMEM_THREADS blocks=ns ES._spread_p4_supercluster_kernel!(
                g_t2, rx, ry, rz, q, perm, nsup, Lt, K1, K2, K3, stencil, Val(64))
            CUDA.synchronize()
            @test relrms(Array(g_t1), Array(g_ref)) < tol
            @test relrms(Array(g_t2), Array(g_ref)) < tol

            # Single gather with forced CAP=64 overflow (ENERGY=true, SET=true)
            fx_r = CUDA.zeros(T, N); fy_r = CUDA.zeros(T, N); fz_r = CUDA.zeros(T, N); ep_r = CUDA.zeros(T, N)
            fx_s = CUDA.zeros(T, N); fy_s = CUDA.zeros(T, N); fz_s = CUDA.zeros(T, N); ep_s = CUDA.zeros(T, N)
            @cuda threads=128 blocks=cld(N * ES.MESH_LANES, 128) ES._gather_ad_lines_kernel!(
                fx_r, fy_r, fz_r, ep_r, rx, ry, rz, q, ord, pot_q, Lt, K1, K2, K3, stencil, 0.11, Val(true), Val(true))
            @cuda threads=ES.GATHER_SMEM_THREADS blocks=ns ES._gather_ad_lines_smem_kernel!(
                fx_s, fy_s, fz_s, ep_s, rx, ry, rz, q, perm, nsup, pot_q, Lt, K1, K2, K3, stencil, 0.11, Val(64), Val(true), Val(true))
            CUDA.synchronize()
            @test relrms(Array(fx_s), Array(fx_r)) < tol
            @test relrms(Array(fy_s), Array(fy_r)) < tol
            @test relrms(Array(fz_s), Array(fz_r)) < tol
            @test relrms(Array(ep_s), Array(ep_r)) < tol

            # Dual spread & gather with forced CAP=64 overflow (ENERGY=true, SET=true)
            gq_r = CUDA.zeros(T, prod(mesh)); gd_r = CUDA.zeros(T, prod(mesh))
            gq_s = CUDA.zeros(T, prod(mesh)); gd_s = CUDA.zeros(T, prod(mesh))
            @cuda threads=128 blocks=cld(N * ES.MESH_LANES, 128) ES._spread_dual_lines_kernel!(
                gq_r, gd_r, rx, ry, rz, q, s6, ord, Lt, K1, K2, K3, stencil)
            @cuda threads=ES.SPREAD_P4_SMEM_THREADS blocks=ns ES._spread_dual_p4_supercluster_kernel!(
                gq_s, gd_s, rx, ry, rz, q, s6, perm, nsup, Lt, K1, K2, K3, stencil, Val(64))
            CUDA.synchronize()
            @test relrms(Array(gq_s), Array(gq_r)) < tol
            @test relrms(Array(gd_s), Array(gd_r)) < tol

            fill!(fx_r, zero(T)); fill!(fy_r, zero(T)); fill!(fz_r, zero(T)); fill!(ep_r, zero(T))
            fill!(fx_s, zero(T)); fill!(fy_s, zero(T)); fill!(fz_s, zero(T)); fill!(ep_s, zero(T))
            @cuda threads=128 blocks=cld(N * ES.MESH_LANES, 128) ES._gather_ad_dual_lines_kernel!(
                fx_r, fy_r, fz_r, ep_r, rx, ry, rz, q, s6, ord, pot_q, pot_d, Lt, K1, K2, K3, stencil, 0.11, -0.22, Val(true), Val(true))
            @cuda threads=ES.GATHER_P4_SMEM_THREADS blocks=ns ES._gather_dual_p4_ad_lines_smem_kernel!(
                fx_s, fy_s, fz_s, ep_s, rx, ry, rz, q, s6, perm, nsup, pot_q, pot_d, Lt, K1, K2, K3, stencil, 0.11, -0.22, Val(64), Val(true), Val(true))
            CUDA.synchronize()
            @test relrms(Array(fx_s), Array(fx_r)) < tol
            @test relrms(Array(fy_s), Array(fy_r)) < tol
            @test relrms(Array(fz_s), Array(fz_r)) < tol
            @test relrms(Array(ep_s), Array(ep_r)) < tol

            # Float32 scale_ok == false fallback (qmax < 1f-20)
            if T === Float32
                q_tiny = CuArray(Float32(1e-25) .* (2.0f0 .* rand(rng, Float32, N) .- 1.0f0))
                s6_tiny = CuArray(Float32(1e-25) .* rand(rng, Float32, N))
                g_tr = CUDA.zeros(Float32, prod(mesh)); g_ts = CUDA.zeros(Float32, prod(mesh))
                @cuda threads=128 blocks=cld(N * ES.MESH_LANES, 128) ES._spread_lines_kernel!(
                    g_tr, rx, ry, rz, q_tiny, ord, Lt, K1, K2, K3, stencil, nothing)
                @cuda threads=ES.SPREAD_P4_SINGLE_SMEM_THREADS blocks=ns ES._spread_p4_tpa1_supercluster_kernel!(
                    g_ts, rx, ry, rz, q_tiny, perm, nsup, Lt, K1, K2, K3, stencil, Val(1280))
                CUDA.synchronize()
                @test relrms(Array(g_ts), Array(g_tr)) < tol

                gq_tr = CUDA.zeros(Float32, prod(mesh)); gd_tr = CUDA.zeros(Float32, prod(mesh))
                gq_ts = CUDA.zeros(Float32, prod(mesh)); gd_ts = CUDA.zeros(Float32, prod(mesh))
                @cuda threads=128 blocks=cld(N * ES.MESH_LANES, 128) ES._spread_dual_lines_kernel!(
                    gq_tr, gd_tr, rx, ry, rz, q_tiny, s6_tiny, ord, Lt, K1, K2, K3, stencil)
                @cuda threads=ES.SPREAD_P4_SMEM_THREADS blocks=ns ES._spread_dual_p4_supercluster_kernel!(
                    gq_ts, gd_ts, rx, ry, rz, q_tiny, s6_tiny, perm, nsup, Lt, K1, K2, K3, stencil, Val(1728))
                CUDA.synchronize()
                @test relrms(Array(gq_ts), Array(gq_tr)) < tol
                @test relrms(Array(gd_ts), Array(gd_tr)) < tol
            end
            GC.gc(); CUDA.reclaim()
        end
    end

    @testset "4. Zero Local-Memory Spill Invariant on Hot P=4 Float32 Kernels" begin
        N = 64; mesh = (32, 32, 32); K1, K2, K3 = Int32.(mesh)
        rx = CUDA.zeros(Float32, N); ry = CUDA.zeros(Float32, N); rz = CUDA.zeros(Float32, N)
        q = CUDA.ones(Float32, N); _tw_tid, _tw_vals, s6 = make_type_weights(Float32, ones(Float32, N))
        fx = CUDA.zeros(Float32, N); fy = CUDA.zeros(Float32, N); fz = CUDA.zeros(Float32, N); ep = CUDA.zeros(Float32, N)
        gq = CUDA.zeros(Float32, prod(mesh)); gd = CUDA.zeros(Float32, prod(mesh))
        perm = CuArray(Int32.(1:N)); nsup = CuArray(Int32[1])
        geom = CuArray(Float32[4, 4, 4, 0, 0, 0])
        stencil = ES.device_stencil(ES.C2ProlateWindow(4, 4.5), Float32)

        k_ss1 = @cuda launch=false ES._spread_p4_tpa1_supercluster_kernel!(
            gq, rx, ry, rz, q, perm, nsup, geom, K1, K2, K3, stencil, Val(1280))
        k_ss2 = @cuda launch=false ES._spread_p4_supercluster_kernel!(
            gq, rx, ry, rz, q, perm, nsup, geom, K1, K2, K3, stencil, Val(1536))
        k_sg  = @cuda launch=false ES._gather_ad_lines_smem_kernel!(
            fx, fy, fz, ep, rx, ry, rz, q, perm, nsup, gq, geom, K1, K2, K3, stencil, 0.0, Val(1280), Val(false), Val(true))
        k_ds  = @cuda launch=false ES._spread_dual_p4_supercluster_kernel!(
            gq, gd, rx, ry, rz, q, s6, perm, nsup, geom, K1, K2, K3, stencil, Val(1728))
        k_dg  = @cuda launch=false ES._gather_dual_p4_ad_lines_smem_kernel!(
            fx, fy, fz, ep, rx, ry, rz, q, s6, perm, nsup, gq, gd, geom, K1, K2, K3, stencil, 0.0, 0.0, Val(1728), Val(false), Val(true))

        @test CUDA.memory(k_ss1).local == 0
        @test CUDA.memory(k_ss2).local == 0
        @test CUDA.memory(k_sg).local == 0
        @test CUDA.memory(k_ds).local == 0
        @test CUDA.memory(k_dg).local == 0
    end

    @testset "5. End-to-End ClusterBackend Parity & CUDA Graph Dynamic Box Replay" begin
        rng = MersenneTwister(88)
        n, a = 14, 0.31
        L = (n * a, n * a, n * a)
        N = n^3
        R = zeros(3, N)
        idx = 0
        for ix in 0:n-1, iy in 0:n-1, iz in 0:n-1
            idx += 1
            R[:, idx] .= ((ix, iy, iz) .+ 0.5) .* a .- L[1] / 2 .+ 0.14a .* (rand(rng, 3) .- 0.5)
        end
        q0 = [i % 5 == 0 ? 0.0 : (isodd(i) ? 0.55 : -0.55) for i in 1:N]
        q0 .-= sum(q0) / N
        rc = 0.85; mesh = (20, 20, 20)
        @test ES._smem_mesh_dense(N, mesh..., 4, ES._spread_dual_tile_cap_int(Float64, 4))
        @test ES._smem_mesh_dense(N, mesh..., 4, ES._gather_dual_tile_cap_int(Float64, 4))

        for with_disp in (false, true), (T, tol) in ((Float32, 5e-6), (Float64, 1e-13))
            qT = T.(q0)
            qs = sum(Float64, qT)
            i0 = findfirst(!iszero, qT); qT[i0] = T(Float64(qT[i0]) - qs)
            st = build_simulation(; N=N, box=L, nonbonded=:lj, epsilon=0.65, sigma=0.3166, cutoff=rc, skin=0.12,
                                  cap=Int32(256), precision=T === Float64 ? :f64 : :f32, spatial_reorder=false,
                                  use_neighborlist=false, nonbonded_backend=:cluster, charges=qT, dt=1e-4)
            copyto!(st.rx, T.(R[1, :])); copyto!(st.ry, T.(R[2, :])); copyto!(st.rz, T.(R[3, :]))
            ef = ESP(coulomb_prefactor=138.935, real_cutoff=rc, tolerance=5e-4, continuity=:c2, mesh=mesh)
            sp = electrostatics_spec(ef, T)
            attach_electrostatics!(st, sp)
            if with_disp
                df = DispersionESP(real_cutoff=rc, tolerance=1e-3, mesh=mesh,
                                   order=sp.window.order, window_shape=sp.window.shape)
                attach_dispersion!(st, dispersion_spec(df, T))
            end

            # Cold evaluate to build cluster perm/nsup/geom
            SC.evaluate_forces_into_f!(st, true)
            CUDA.synchronize()

            sq = st.electrostatics; sd = st.dispersion
            perm = CP.mesh_perm(st.cluster)
            src_ns, ns_idx = CP.mesh_nsup_src(st.cluster)
            nsup = CuArray(Int32[Array(src_ns)[ns_idx]])
            ord = CP.mesh_order(st.cluster)
            geom = copy(st.engine.run.neighbors.geom)
            fx_g = CUDA.zeros(T, N); fy_g = CUDA.zeros(T, N); fz_g = CUDA.zeros(T, N); ep_g = CUDA.zeros(T, N)
            Vg_g = CUDA.zeros(T, 6)

            if with_disp
                dw = ES.get_dual_workspace(sq, sd)
                s6_dev = SC.dispersion_weights(st)
                # Warmup before capture
                ES.dual_mesh_transform!(dw, sq, sd, st.rx, st.ry, st.rz, st.charge, s6_dev, true, ord; geom=geom, perm=perm, nsup=nsup)
                ES.dual_mesh_gather!(dw, sq, sd, st.rx, st.ry, st.rz, st.charge, s6_dev,
                                     fx_g, fy_g, fz_g, ep_g, Vg_g, true, ord; geom=geom, set=true, perm=perm, nsup=nsup)
                CUDA.synchronize()

                g = NL.capture_graph() do
                    ES.dual_mesh_transform!(dw, sq, sd, st.rx, st.ry, st.rz, st.charge, s6_dev, true, ord; geom=geom, perm=perm, nsup=nsup)
                    ES.dual_mesh_gather!(dw, sq, sd, st.rx, st.ry, st.rz, st.charge, s6_dev,
                                         fx_g, fy_g, fz_g, ep_g, Vg_g, true, ord; geom=geom, set=true, perm=perm, nsup=nsup)
                    nothing
                end
                exec = CUDA.instantiate(g)

                # Mutate geom in-place (simulate NPT box scaling!) and replay graph
                gh = Array(geom); gh[1:3] .*= T(1.03); copyto!(geom, gh)
                CUDA.launch(exec); CUDA.synchronize()
                fx_1 = Array(fx_g); fy_1 = Array(fy_g); fz_1 = Array(fz_g); ep_1 = Array(ep_g); Vg_1 = Array(Vg_g)

                # Compare against direct strided line reference at the mutated geom
                fx_r = CUDA.zeros(T, N); fy_r = CUDA.zeros(T, N); fz_r = CUDA.zeros(T, N); ep_r = CUDA.zeros(T, N); Vg_r = CUDA.zeros(T, 6)
                ES.dual_mesh_transform!(dw, sq, sd, st.rx, st.ry, st.rz, st.charge, s6_dev, true, ord; geom=geom, perm=nothing, nsup=nothing)
                ES.dual_mesh_gather!(dw, sq, sd, st.rx, st.ry, st.rz, st.charge, s6_dev,
                                     fx_r, fy_r, fz_r, ep_r, Vg_r, true, ord; geom=geom, set=true, perm=nothing, nsup=nothing)
                CUDA.synchronize()
                @test relrms(fx_1, Array(fx_r)) < tol
                @test relrms(fy_1, Array(fy_r)) < tol
                @test relrms(fz_1, Array(fz_r)) < tol
                @test relrms(ep_1, Array(ep_r)) < tol
                @test relrms(Vg_1, Array(Vg_r)) < tol
            else
                ES.mesh_transform!(sq, st.rx, st.ry, st.rz, st.charge, true, ord; geom=geom, perm=perm, nsup=nsup)
                ES.mesh_gather!(sq, st.rx, st.ry, st.rz, st.charge, fx_g, fy_g, fz_g, ep_g, Vg_g, true, ord; geom=geom, set=true, perm=perm, nsup=nsup)
                CUDA.synchronize()

                g = NL.capture_graph() do
                    ES.mesh_transform!(sq, st.rx, st.ry, st.rz, st.charge, true, ord; geom=geom, perm=perm, nsup=nsup)
                    ES.mesh_gather!(sq, st.rx, st.ry, st.rz, st.charge, fx_g, fy_g, fz_g, ep_g, Vg_g, true, ord; geom=geom, set=true, perm=perm, nsup=nsup)
                    nothing
                end
                exec = CUDA.instantiate(g)

                gh = Array(geom); gh[1:3] .*= T(1.03); copyto!(geom, gh)
                CUDA.launch(exec); CUDA.synchronize()
                fx_1 = Array(fx_g); fy_1 = Array(fy_g); fz_1 = Array(fz_g); ep_1 = Array(ep_g); Vg_1 = Array(Vg_g)

                fx_r = CUDA.zeros(T, N); fy_r = CUDA.zeros(T, N); fz_r = CUDA.zeros(T, N); ep_r = CUDA.zeros(T, N); Vg_r = CUDA.zeros(T, 6)
                ES.mesh_transform!(sq, st.rx, st.ry, st.rz, st.charge, true, ord; geom=geom, perm=nothing, nsup=nothing)
                ES.mesh_gather!(sq, st.rx, st.ry, st.rz, st.charge, fx_r, fy_r, fz_r, ep_r, Vg_r, true, ord; geom=geom, set=true, perm=nothing, nsup=nothing)
                CUDA.synchronize()
                @test relrms(fx_1, Array(fx_r)) < tol
                @test relrms(fy_1, Array(fy_r)) < tol
                @test relrms(fz_1, Array(fz_r)) < tol
                @test relrms(ep_1, Array(ep_r)) < tol
                @test relrms(Vg_1, Array(Vg_r)) < tol
            end
            st = nothing; GC.gc(); CUDA.reclaim()
        end
    end

end # outer testset

end # module
