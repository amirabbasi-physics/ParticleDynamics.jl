module V13SpeedParityGPUTests
using Test
using Random
using LinearAlgebra
using CUDA
using ParticleDynamics

const CP = ParticleDynamics.ClusterPairs
const ES = ParticleDynamics.Electrostatics
const DE = ParticleDynamics.DeviceEngine
const NL = ParticleDynamics.NeighborLists
const SC = ParticleDynamics.SimulationCore
const BF = ParticleDynamics.BondedForces

CUDA.allowscalar(false)

function _make_lattice_pos(::Type{T}, N::Int, L::Float64; seed::Int=1313) where {T}
    rng = MersenneTwister(seed)
    n1 = ceil(Int, cbrt(N))
    sp = L / n1
    rx = Vector{T}(undef, N); ry = Vector{T}(undef, N); rz = Vector{T}(undef, N)
    idx = 0
    for iz in 0:(n1 - 1), iy in 0:(n1 - 1), ix in 0:(n1 - 1)
        idx >= N && break
        idx += 1
        rx[idx] = T(mod((ix + 0.5) * sp + 0.14 * sp * (2 * rand(rng) - 1), L))
        ry[idx] = T(mod((iy + 0.5) * sp + 0.14 * sp * (2 * rand(rng) - 1), L))
        rz[idx] = T(mod((iz + 0.5) * sp + 0.14 * sp * (2 * rand(rng) - 1), L))
    end
    return CuVector{T}(rx), CuVector{T}(ry), CuVector{T}(rz)
end

function _make_water_coords(::Type{T}, n_mol::Int, L::Float64; seed::Int=4242) where {T}
    rng = MersenneTwister(seed)
    n1 = ceil(Int, cbrt(n_mol))
    sp = L / n1
    N = 3 * n_mol
    rOH = 0.10
    ang = deg2rad(109.47)
    rx = Vector{T}(undef, N); ry = Vector{T}(undef, N); rz = Vector{T}(undef, N)
    m = 0
    for iz in 0:(n1 - 1), iy in 0:(n1 - 1), ix in 0:(n1 - 1)
        m >= n_mol && break
        m += 1
        ox = (ix + 0.5) * sp + 0.12 * sp * (2 * rand(rng) - 1)
        oy = (iy + 0.5) * sp + 0.12 * sp * (2 * rand(rng) - 1)
        oz = (iz + 0.5) * sp + 0.12 * sp * (2 * rand(rng) - 1)
        o_i = 3 * m - 2
        rx[o_i] = T(mod(ox, L)); ry[o_i] = T(mod(oy, L)); rz[o_i] = T(mod(oz, L))
        rx[o_i + 1] = T(mod(ox + rOH, L)); ry[o_i + 1] = T(mod(oy, L)); rz[o_i + 1] = T(mod(oz, L))
        rx[o_i + 2] = T(mod(ox + rOH * cos(ang), L)); ry[o_i + 2] = T(mod(oy + rOH * sin(ang), L)); rz[o_i + 2] = T(mod(oz, L))
    end
    return rx, ry, rz
end

function _rel_l2(a, b)
    ah = Array(a); bh = Array(b)
    return norm(Float64.(ah) .- Float64.(bh)) / max(norm(Float64.(bh)), 1e-12)
end

@testset "v1.3.0 GPU Speed Parity & 0 B PTX Spill" verbose=true begin

    @testset "1. C_4 vs C_8 Direct-Space Parity (LJ, Water Zero-LJ, Table, LJPME, Exclusions, OOP MC, Edges, Sort)" begin
        L = 4.2
        box = (L, L, L)
        rc = 0.90

        # 1a. SPC/E-like water: LJ_UNIFORM with zero-LJ H atoms (catches C_4 fast_clean! zero-LJ mask)
        n_mol = 343
        N_w = 3 * n_mol
        rxh, ryh, rzh = _make_water_coords(Float32, n_mol, L)
        rx_w = CuVector{Float32}(rxh); ry_w = CuVector{Float32}(ryh); rz_w = CuVector{Float32}(rzh)
        q_w_h = Float32[mod1(i, 3) == 1 ? -0.8476f0 : 0.4238f0 for i in 1:N_w]
        typ_w_h = Int32[mod1(i, 3) == 1 ? Int32(1) : Int32(2) for i in 1:N_w]
        q_w = CuVector{Float32}(q_w_h); typ_w = CuVector{Int32}(typ_w_h)

        # LJ table: O-O active, H-O and H-H strictly zero -> LJ_UNIFORM + has_zero_lj=true
        sig = Float32[0.316557f0 0.0f0; 0.0f0 0.0f0]
        eps = Float32[0.650194f0 0.0f0; 0.0f0 0.0f0]
        rcm = fill(Float32(rc), 2, 2)
        lj_tab = CP.lj_type_table(sig, eps, rcm; shift=true)
        lj_nt = (table=lj_tab, ntypes=2)
        coul = CP.coulomb_polynomial(ES.GaussianSplit(3.2), 138.935458; T=Float32, cutoff=rc)
        bonded_w = Tuple{Int32,Int32}[]
        exc_w = Tuple{Int32,Int32,Float64}[]
        for m in 1:n_mol
            o = Int32(3m - 2); h1 = Int32(3m - 1); h2 = Int32(3m)
            push!(bonded_w, (o, h1), (o, h2), (h1, h2))
            push!(exc_w, (o, h1, 0.0), (o, h2, 0.0), (h1, h2, 0.0))
        end
        ex_rows, corr = CP.bond_exclusion_rows(Float32, N_w, bonded_w, exc_w; coulomb=true, typ=typ_w)

        eng4 = CP.ClusterPairEngine(Float32, N_w, box; lj=lj_nt, coulomb=coul, rmax=rc, skin=0.15,
                                    exceptions=ex_rows, lj_excluded=true, corrections=corr,
                                    force_accumulation=:fixed64, c_size=4)
        eng8 = CP.ClusterPairEngine(Float32, N_w, box; lj=lj_nt, coulomb=coul, rmax=rc, skin=0.15,
                                    exceptions=ex_rows, lj_excluded=true, corrections=corr,
                                    force_accumulation=:fixed64, c_size=:auto)
        @test list_c_size(eng4) == 4
        @test list_c_size(eng8) == 8
        @test eng4.ljk_act == CP.LJ_UNIFORM && eng4.has_zero_lj

        # Build + prune + force-only (exercises fast_clean! + slow_flat! on both C_4 and C_8)
        fx4, fy4, fz4 = CUDA.zeros(Float32, N_w), CUDA.zeros(Float32, N_w), CUDA.zeros(Float32, N_w)
        fx8, fy8, fz8 = CUDA.zeros(Float32, N_w), CUDA.zeros(Float32, N_w), CUDA.zeros(Float32, N_w)
        E4, E8 = CUDA.zeros(Float32, N_w), CUDA.zeros(Float32, N_w)
        V4, V8 = CUDA.zeros(Float32, N_w, 6), CUDA.zeros(Float32, N_w, 6)

        CP.setup!(eng4, box); CP.setup!(eng8, box)
        CP.enqueue_build!(eng4, rx_w, ry_w, rz_w; typ=typ_w, q=q_w, fuse_static=true)
        while CP.ensure_capacity!(eng4.list)
            CP.enqueue_build!(eng4, rx_w, ry_w, rz_w; typ=typ_w, q=q_w, fuse_static=true)
        end
        CP.enqueue_prune!(eng4, rx_w, ry_w, rz_w)
        CP.enqueue_build!(eng8, rx_w, ry_w, rz_w; typ=typ_w, q=q_w, fuse_static=true)
        while CP.ensure_capacity!(eng8.list)
            CP.enqueue_build!(eng8, rx_w, ry_w, rz_w; typ=typ_w, q=q_w, fuse_static=true)
        end
        CP.enqueue_prune!(eng8, rx_w, ry_w, rz_w)

        # Force-only split fast/slow pass (Val(:none))
        CP.enqueue_pairs!(eng4, false, Val(false))
        CP.enqueue_scatter!(eng4, rx_w, ry_w, rz_w, q_w, fx4, fy4, fz4, E4, V4, false)
        CP.enqueue_pairs!(eng8, false, Val(false))
        CP.enqueue_scatter!(eng8, rx_w, ry_w, rz_w, q_w, fx8, fy8, fz8, E8, V8, false)
        @test _rel_l2(fx4, fx8) < 2e-5
        @test _rel_l2(fy4, fy8) < 2e-5
        @test _rel_l2(fz4, fz8) < 2e-5

        # Full energy + virial + trace pass (Val(:full), Val(:scalar), OOP MC energy_only)
        CP.enqueue_pairs!(eng4, true, Val(false); trace=true)
        CP.enqueue_scatter!(eng4, rx_w, ry_w, rz_w, q_w, fx4, fy4, fz4, E4, V4, true; trace=true)
        CP.enqueue_pairs!(eng8, true, Val(false); trace=true)
        CP.enqueue_scatter!(eng8, rx_w, ry_w, rz_w, q_w, fx8, fy8, fz8, E8, V8, true; trace=true)
        @test _rel_l2(fx4, fx8) < 2e-5
        @test abs(sum(Array(E4)) - sum(Array(E8))) / max(abs(sum(Array(E8))), 1.0) < 2e-5
        @test abs(Array(eng4.vtrace)[1] - Array(eng8.vtrace)[1]) / max(abs(Array(eng8.vtrace)[1]), 1.0) < 2e-5

        # Scalar & OOP MC energy_only parity
        CP.enqueue_pairs!(eng4, Val(:scalar), Val(false))
        CP.enqueue_pairs!(eng8, Val(:scalar), Val(false))
        es4 = Array(eng4.E_scalar)[1]; es8 = Array(eng8.E_scalar)[1]
        @test abs(es4 - es8) / max(abs(es8), 1.0) < 2e-5

        CP.enqueue_pairs_energy_only!(eng4, 0.0)
        CP.enqueue_pairs_energy_only!(eng8, 0.0)
        mc4 = Array(eng4.E_scalar)[1]; mc8 = Array(eng8.E_scalar)[1]
        @test abs(mc4 - mc8) / max(abs(mc8), 1.0) < 2e-5
        @test abs(mc4 - es4) / max(abs(es4), 1.0) < 2e-5

        # Statistics on C_4
        st4 = CP.statistics(eng4)
        @test st4.superclusters > 0 && st4.entries > 0 && st4.pairs_per_particle > 0

        # 1b. Multi-type LJ_TABLE_SHARED + LJPME Dispersion + 1-4 scaling (C_4 vs C_8, exercises ts8!)
        N_m = 512
        rx_m, ry_m, rz_m = _make_lattice_pos(Float32, N_m, L; seed=5555)
        q_m = CuVector{Float32}(Float32[isodd(i) ? 0.4f0 : -0.4f0 for i in 1:N_m])
        typ_m = CuVector{Int32}(Int32[mod1(i, 5) for i in 1:N_m])
        sig5 = Float32[0.28 + 0.02 * (a + b) / 2 for a in 1:5, b in 1:5]
        eps5 = Float32[0.40 + 0.10 * sqrt(a * b) for a in 1:5, b in 1:5]
        sig5[:, 5] .= 0.0f0; sig5[5, :] .= 0.0f0; eps5[:, 5] .= 0.0f0; eps5[5, :] .= 0.0f0 # 1 zero-LJ type
        lj5 = (table=CP.lj_type_table(sig5, eps5, fill(Float32(rc), 5, 5); shift=false), ntypes=5)
        disp = CP.dispersion_polynomial(ES.GaussianDispersionSplit(3.0); T=Float32, cutoff=rc)
        b_m = [(Int32(2k - 1), Int32(2k)) for k in 1:64]
        e_m = [(Int32(2k - 1), Int32(2k), 0.5) for k in 1:64]
        l_m = [(Int32(2k - 1), Int32(2k), 0.5) for k in 1:64]
        ex_m, corr_m = CP.bond_exclusion_rows(Float32, N_m, b_m, e_m; coulomb=true, typ=typ_m, lj_exceptions=l_m)

        eng4_d = CP.ClusterPairEngine(Float32, N_m, box; lj=lj5, coulomb=coul, dispersion=disp,
                                      rmax=rc, skin=0.15, exceptions=ex_m, lj_excluded=true,
                                      corrections=corr_m, force_accumulation=:fixed64, c_size=4)
        eng8_d = CP.ClusterPairEngine(Float32, N_m, box; lj=lj5, coulomb=coul, dispersion=disp,
                                      rmax=rc, skin=0.15, exceptions=ex_m, lj_excluded=true,
                                      corrections=corr_m, force_accumulation=:fixed64, c_size=8)
        @test eng4_d.ljk_act == CP.LJ_TABLE_SHARED && CP._use_ts8(eng4_d) && CP._use_ts8(eng8_d)
        CP.setup!(eng4_d, box); CP.setup!(eng8_d, box)
        CP.enqueue_build!(eng4_d, rx_m, ry_m, rz_m; typ=typ_m, q=q_m, fuse_static=true)
        while CP.ensure_capacity!(eng4_d.list)
            CP.enqueue_build!(eng4_d, rx_m, ry_m, rz_m; typ=typ_m, q=q_m, fuse_static=true)
        end
        CP.enqueue_prune!(eng4_d, rx_m, ry_m, rz_m)
        CP.enqueue_build!(eng8_d, rx_m, ry_m, rz_m; typ=typ_m, q=q_m, fuse_static=true)
        while CP.ensure_capacity!(eng8_d.list)
            CP.enqueue_build!(eng8_d, rx_m, ry_m, rz_m; typ=typ_m, q=q_m, fuse_static=true)
        end
        CP.enqueue_prune!(eng8_d, rx_m, ry_m, rz_m)

        fx4m, fy4m, fz4m = CUDA.zeros(Float32, N_m), CUDA.zeros(Float32, N_m), CUDA.zeros(Float32, N_m)
        fx8m, fy8m, fz8m = CUDA.zeros(Float32, N_m), CUDA.zeros(Float32, N_m), CUDA.zeros(Float32, N_m)
        Em4, Em8 = CUDA.zeros(Float32, N_m), CUDA.zeros(Float32, N_m)
        Vm4, Vm8 = CUDA.zeros(Float32, N_m, 6), CUDA.zeros(Float32, N_m, 6)
        CP.enqueue_pairs!(eng4_d, false, Val(false))
        CP.enqueue_scatter!(eng4_d, rx_m, ry_m, rz_m, q_m, fx4m, fy4m, fz4m, Em4, Vm4, false)
        CP.enqueue_pairs!(eng8_d, false, Val(false))
        CP.enqueue_scatter!(eng8_d, rx_m, ry_m, rz_m, q_m, fx8m, fy8m, fz8m, Em8, Vm8, false)
        @test _rel_l2(fx4m, fx8m) < 3e-5
        @test _rel_l2(fy4m, fy8m) < 3e-5
        @test _rel_l2(fz4m, fz8m) < 3e-5

        # 1c. ClusterEdgeList on C_4 vs C_8 exact edge-set parity
        el4 = CP.attach_edge_list!(eng4_d.list, CP.ClusterEdgeList(Float32, N_m; name=:e4, r_edge=0.55f0,
                                                                   r_skin=0.0f0, directed=true, store_vectors=true))
        el8 = CP.attach_edge_list!(eng8_d.list, CP.ClusterEdgeList(Float32, N_m; name=:e8, r_edge=0.55f0,
                                                                   r_skin=0.0f0, directed=true, store_vectors=true))
        enqueue_build_edges!(eng4_d.list, el4; aabb_ready=false)
        enqueue_build_edges!(eng8_d.list, el8; aabb_ready=false)
        n4 = Int(Array(el4.nedges_buf)[1]); n8 = Int(Array(el8.nedges_buf)[1])
        @test n4 == n8 && n4 > 0
        rp4 = Array(el4.row_ptr); ci4 = Array(el4.col_idx)
        rp8 = Array(el8.row_ptr); ci8 = Array(el8.col_idx)
        for i in 1:N_m
            @test sort(ci4[(rp4[i] + 1):rp4[i + 1]]) == sort(ci8[(rp8[i] + 1):rp8[i + 1]])
        end

        # 1d. GPU sort_groups_by_slot! (out-of-place + zero-alloc graph-captured in-place with tmp_groups)
        g_host = NTuple{3,Int32}[(Int32(3m - 2), Int32(3m - 1), Int32(3m)) for m in 1:n_mol]
        g_src = CuVector{NTuple{3,Int32}}(g_host)
        g_dst = similar(g_src)
        g_tmp = similar(g_src)
        perm_g = CUDA.zeros(Int32, n_mol)
        ws_gs = CP.GroupSlotSortWorkspace(n_mol, eng4.list.nslot)
        sort_groups_by_slot!(g_dst, g_src, eng4.list.slot_of; perm_buf=perm_g, ws=ws_gs)
        slot_h = Array(eng4.list.slot_of)
        gd_h = Array(g_dst); pm_h = Array(perm_g)
        @test issorted([slot_h[g[1]] for g in gd_h])
        @test all(k -> gd_h[k] == g_host[pm_h[k]], 1:n_mol)
        # In-place inside CUDA graph capture with tmp_groups (must NOT allocate!)
        g_inp = copy(g_src)
        sort_groups_by_slot!(g_inp, eng4.list.slot_of; tmp_groups=g_tmp, ws=ws_gs) # warmup
        copyto!(g_inp, g_src)
        gr = NL.capture_graph() do
            sort_groups_by_slot!(g_inp, eng4.list.slot_of; tmp_groups=g_tmp, ws=ws_gs)
        end
        ex = CUDA.instantiate(gr)
        CUDA.launch(ex)
        CUDA.synchronize()
        @test Array(g_inp) == gd_h

        # 1e. 0 B PTX .local spill checks on C_4 & C_8 hot Float32 pair, prune, and assign kernels
        @testset "PTX 0 B .local Spill: C_4 & C_8 Hot Kernels" begin
            # C_4 fast_clean (LJ_UNIFORM & LJ_TABLE_SHARED) & slow_flat
            for (eng_t, ljk_v, disp_v) in ((eng4, CP.LJ_UNIFORM, false), (eng4_d, CP.LJ_TABLE_SHARED, true))
                Lt = eng_t.list
                c_r2 = CP._select_f32_coul(eng_t.coul, eng_t.coul_tab, eng_t.dispersion, true)
                d_r2 = eng_t.dispersion ? CP._select_f32_disp(eng_t.disp, eng_t.disp_tab, true) : eng_t.disp
                lj_u = ljk_v == CP.LJ_UNIFORM ? eng_t.lj_uniform : (0.0f0, 0.0f0, eng_t.lrc2u, 0.0f0)
                ljp2_a = (ljk_v == CP.LJ_TABLE_SHARED && eng_t.ljp2_const !== nothing) ? eng_t.ljp2_const : eng_t.ljp2_act
                vct = (ljk_v == CP.LJ_UNIFORM && c_r2 isa CP._FastCoulTab && c_r2.nbins <= Int32(32)) ? Val(32) : Val(0)
                vsku = Val(eng_t.coulomb && disp_v && (c_r2 isa CP._FastCoulTab) && (d_r2 isa CP._FastDispTab) &&
                           (c_r2.nbins == d_r2.nbins) && (c_r2.inv_h == d_r2.inv_h))
                ts_a = CP._c4_ts_arg(eng_t)
                fargs = (eng_t.fc_i64, eng_t.fixed_scale, Int32(size(eng_t.fc_i64, 1)),
                         Lt.posq, ts_a, Lt.s6, Lt.sciw, Lt.cjw, Lt.m8w_fast, Lt.counts, Lt.geom,
                         ljp2_a, eng_t.s6t_act, lj_u, eng_t.n_act, c_r2, d_r2, eng_t.ljsw,
                         Val(ljk_v), Val(disp_v), Val(true), Val(true), Val(disp_v && eng_t.has_dc6),
                         vct, vsku, Val(false))
                kf = @cuda launch=false maxregs=64 CP._cluster_pair_c4_fast_clean!(fargs...)
                @test CUDA.memory(kf).local == 0
                ks = @cuda launch=false CP._cluster_pair_c4_slow_flat!(
                    eng_t.fc_i64, eng_t.fixed_scale, Int32(size(eng_t.fc_i64, 1)),
                    Lt.posq, ts_a, Lt.s6, Lt.slow_tiles, Lt.counts, Lt.geom,
                    ljp2_a, eng_t.s6t_act, lj_u, eng_t.n_act, c_r2, d_r2, eng_t.ljsw,
                    Val(ljk_v), Val(true), Val(disp_v), Val(true), Val(true),
                    Val(disp_v && eng_t.has_dc6), Val(false))
                @test CUDA.memory(ks).local == 0
            end
            # C_4 prune_aabb
            kp4 = @cuda launch=false CP._prune_aabb_c4_kernel!(
                eng4.list.m8o, eng4.list.cntc, eng4.list.posq, eng4.list.bb_lo, eng4.list.bb_hi,
                eng4.list.sc_off, eng4.list.sc_len, eng4.list.cjf, eng4.list.m8f, eng4.list.xido,
                eng4.list.masks16, eng4.list.counts, eng4.list.geom, Float32(rc + 0.075), Int32(0),
                Val(true), Val(false))
            @test CUDA.memory(kp4).local == 0
            # C_8 fast_clean & slow_flat (with L.ts8)
            L8 = eng8_d.list
            c8_r2 = CP._select_f32_coul(eng8_d.coul, eng8_d.coul_tab, true, true)
            d8_r2 = CP._select_f32_disp(eng8_d.disp, eng8_d.disp_tab, true)
            k8f = @cuda launch=false maxregs=64 CP._cluster_pair_kernel_f32shift_fast_clean!(
                eng8_d.fc_i64, eng8_d.fixed_scale, Int32(size(eng8_d.fc_i64, 1)),
                L8.posq, L8.ts8, L8.s6, L8.sciw, L8.cjw, L8.m8w_fast, L8.counts, L8.geom,
                eng8_d.ljp2_act, eng8_d.s6t_act, (0.0f0, 0.0f0, eng8_d.lrc2u, 0.0f0), eng8_d.n_act,
                c8_r2, d8_r2, eng8_d.ljsw, Val(CP.LJ_TABLE_SHARED), Val(true), Val(true),
                Val(true), Val(eng8_d.has_dc6), Val(2), Val(0), Val(0), Val(0), Val(false))
            @test CUDA.memory(k8f).local == 0
            k8s = @cuda launch=false CP._cluster_pair_kernel_f32shift_slow_flat!(
                eng8_d.fc_i64, eng8_d.fixed_scale, Int32(size(eng8_d.fc_i64, 1)),
                L8.posq, L8.ts8, L8.s6, L8.slow_tiles, L8.counts, L8.geom,
                eng8_d.ljp2_act, eng8_d.s6t_act, (0.0f0, 0.0f0, eng8_d.lrc2u, 0.0f0), eng8_d.n_act,
                c8_r2, d8_r2, eng8_d.ljsw, Float32((rc + 0.075)^2),
                Val(CP.LJ_TABLE_SHARED), Val(true), Val(true), Val(true), Val(true), Val(eng8_d.has_dc6))
            @test CUDA.memory(k8s).local == 0
        end
    end

    @testset "2. Reciprocal Mesh Speedups: SmallMeshFFT, tpa2/tpa4, Two-Tile DualP5, Gather->fc_i64 & 0 B Spill" begin
        # 2a. SmallMeshFFT 1-CTA (12^3), Persistent (24^3, 32^3), and CompactFFT (48^3) vs cuFFT reference
        for K in ((12, 12, 12), (24, 24, 24), (32, 32, 32), (48, 48, 48))
            L = 4.0
            N = 256
            rx, ry, rz = _make_lattice_pos(Float32, N, L; seed=2000 + K[1])
            q_h = Float32[isodd(i) ? 0.5f0 : -0.5f0 for i in 1:N]
            q = CuVector{Float32}(q_h)
            spec_pme = ES.ElectrostaticsSpec(; coulomb_prefactor=138.935458, real_cutoff=0.9,
                                             split=ES.GaussianSplit(3.2), window=ES.BSplineWindow(4),
                                             mesh=K, influence=:spme)
            s_fast = ES.ElectrostaticsSolver(spec_pme, Float32, (L, L, L), q_h,
                                             Tuple{Int32,Int32,Float64}[], collect(1:N); compact_fft=true)
            s_cufft = ES.ElectrostaticsSolver(spec_pme, Float32, (L, L, L), q_h,
                                              Tuple{Int32,Int32,Float64}[], collect(1:N); compact_fft=false)
            fx1, fy1, fz1 = CUDA.zeros(Float32, N), CUDA.zeros(Float32, N), CUDA.zeros(Float32, N)
            E1 = CUDA.zeros(Float32, N); V1 = CUDA.zeros(Float32, 6)
            ES.compute_mesh!(s_fast, rx, ry, rz, q, fx1, fy1, fz1, E1, V1, true)
            fx2, fy2, fz2 = CUDA.zeros(Float32, N), CUDA.zeros(Float32, N), CUDA.zeros(Float32, N)
            E2 = CUDA.zeros(Float32, N); V2 = CUDA.zeros(Float32, 6)
            ES.compute_mesh!(s_cufft, rx, ry, rz, q, fx2, fy2, fz2, E2, V2, true)
            @test _rel_l2(fx1, fx2) < 2e-5
            @test _rel_l2(fy1, fy2) < 2e-5
            @test _rel_l2(fz1, fz2) < 2e-5
            @test abs(sum(Array(E1)) - sum(Array(E2))) / max(abs(sum(Array(E2))), 1.0) < 2e-5
            @test _rel_l2(V1, V2) < 2e-5
        end

        # 2b. tpa2/tpa4 SMEM Spread/Gather + Direct Gather->fc_i64 + Two-Tile DualP5 parity & 0 B spill
        # Use dense biomolecular-like grid (N = 2048 on 32^3 -> 16 voxels/atom) so SMEM TPA2/TPA4 & Two-Tile DualP5 activate!
        L = 3.2; box = (L, L, L); N = 2048; rc = 0.90
        rx, ry, rz = _make_lattice_pos(Float32, N, L; seed=3030)
        q_h = Float32[isodd(i) ? 0.6f0 : -0.6f0 for i in 1:N]
        s6_o = Float32(sqrt(4.0 * 0.65 * (0.32^6))) # matches lj_tab sqrt(c6_OO) stored in eng.list.s6!
        s6_h = Float32[mod1(i, 3) == 1 ? s6_o : 0.0f0 for i in 1:N]
        q = CuVector{Float32}(q_h)
        s6 = CuVector{Float32}(s6_h)
        typ = CuVector{Int32}(Int32[mod1(i, 3) == 1 ? Int32(1) : Int32(2) for i in 1:N])
        lj_tab = CP.lj_type_table(Float32[0.32f0 0.0f0; 0.0f0 0.0f0], Float32[0.65f0 0.0f0; 0.0f0 0.0f0],
                                  fill(Float32(rc), 2, 2); shift=false)
        coul = CP.coulomb_polynomial(ES.GaussianSplit(3.2), 138.935458; T=Float32, cutoff=rc)
        disp = CP.dispersion_polynomial(ES.GaussianDispersionSplit(3.0); T=Float32, cutoff=rc)
        eng = CP.ClusterPairEngine(Float32, N, box; lj=(table=lj_tab, ntypes=2), coulomb=coul, dispersion=disp,
                                   rmax=rc, skin=0.15, force_accumulation=:fixed64, c_size=4)
        CP.setup!(eng, box)
        CP.enqueue_build!(eng, rx, ry, rz; typ=typ, q=q, fuse_static=true)
        while CP.ensure_capacity!(eng.list)
            CP.enqueue_build!(eng, rx, ry, rz; typ=typ, q=q, fuse_static=true)
        end
        CP.enqueue_prune!(eng, rx, ry, rz)
        nsup = CUDA.zeros(Int32, 1)
        copyto!(nsup, view(eng.list.counts, CP.CL_NS_MESH:CP.CL_NS_MESH))
        perm = eng.list.perm; posq = eng.list.posq; s6_slot = eng.list.s6
        bc = (eng.list.sbcx, eng.list.sbcy, eng.list.sbcz)
        sbh = (eng.list.sbhx, eng.list.sbhy, eng.list.sbhz)
        ord = eng.list.order
        K48 = (32, 32, 32)

        for P in (4, 5, 6)
            spec_q = ES.ElectrostaticsSpec(; coulomb_prefactor=138.935458, real_cutoff=rc,
                                           split=ES.GaussianSplit(3.2), window=ES.BSplineWindow(P),
                                           mesh=K48, influence=:spme)
            sq = ES.ElectrostaticsSolver(spec_q, Float32, box, q_h, Tuple{Int32,Int32,Float64}[], collect(1:N))
            sq_ref = ES.ElectrostaticsSolver(spec_q, Float32, box, q_h, Tuple{Int32,Int32,Float64}[], collect(1:N);
                                             smem_mesh=false, compact_fft=false)
            fx_r, fy_r, fz_r = CUDA.zeros(Float32, N), CUDA.zeros(Float32, N), CUDA.zeros(Float32, N)
            E_r = CUDA.zeros(Float32, N); V_r = CUDA.zeros(Float32, 6)
            ES.compute_mesh!(sq_ref, rx, ry, rz, q, fx_r, fy_r, fz_r, E_r, V_r, true)

            # SMEM super-cluster posq spread + gather (exercises tpa2 / tpa4!)
            ES.mesh_transform!(sq, rx, ry, rz, q, false, ord; perm=perm, nsup=nsup, posq=posq, bc=bc, sbh=sbh)
            fx_s, fy_s, fz_s = CUDA.zeros(Float32, N), CUDA.zeros(Float32, N), CUDA.zeros(Float32, N)
            E_s = CUDA.zeros(Float32, N)
            ES.mesh_gather!(sq, rx, ry, rz, q, fx_s, fy_s, fz_s, E_s, nothing, false, ord;
                            set=true, perm=perm, nsup=nsup, posq=posq, bc=bc, sbh=sbh)
            @test _rel_l2(fx_s, fx_r) < 3e-5
            @test _rel_l2(fy_s, fy_r) < 3e-5
            @test _rel_l2(fz_s, fz_r) < 3e-5

            # Direct Gather -> fc_i64 (zero intermediate f buffer!)
            fill!(eng.fc_i64, Int64(0))
            ES.mesh_gather!(sq, rx, ry, rz, q, fx_s, fy_s, fz_s, E_s, nothing, false, ord;
                            set=true, perm=perm, nsup=nsup, posq=posq, bc=bc, sbh=sbh,
                            fc_out=eng.fc_i64, fc_scale=eng.fixed_scale)
            fc_h = Array(eng.fc_i64) .* eng.inv_fixed_scale
            p_h = Array(perm)
            fx_fc = zeros(Float64, N); fy_fc = zeros(Float64, N); fz_fc = zeros(Float64, N)
            for s in eachindex(p_h)
                i = p_h[s]
                i == 0 && continue
                fx_fc[i] = fc_h[s, 1]; fy_fc[i] = fc_h[s, 2]; fz_fc[i] = fc_h[s, 3]
            end
            @test _rel_l2(fx_fc, fx_r) < 3e-5
            @test _rel_l2(fy_fc, fy_r) < 3e-5
            @test _rel_l2(fz_fc, fz_r) < 3e-5
        end

        # Two-Tile DualP5 (Coulomb + Dispersion fused P=5 SMEM spread/gather & fc_i64)
        spec_q5 = ES.ElectrostaticsSpec(; coulomb_prefactor=138.935458, real_cutoff=rc,
                                        split=ES.GaussianSplit(3.2), window=ES.BSplineWindow(5),
                                        mesh=K48, influence=:spme)
        spec_d5 = ES.DispersionSpec(; real_cutoff=rc, split=ES.GaussianDispersionSplit(3.0),
                                    window=ES.BSplineWindow(5), mesh=K48, influence=:spme)
        sq5 = ES.ElectrostaticsSolver(spec_q5, Float32, box, q_h, Tuple{Int32,Int32,Float64}[], collect(1:N))
        sd5 = ES.DispersionSolver(spec_d5, Float32, box, s6_h, Tuple{Int32,Int32,Float64}[], collect(1:N))
        @test ES.dual_mesh_compatible(sq5, sd5)
        dual = ES.get_dual_workspace(sq5, sd5)
        fx_q, fy_q, fz_q = CUDA.zeros(Float32, N), CUDA.zeros(Float32, N), CUDA.zeros(Float32, N)
        fx_d, fy_d, fz_d = CUDA.zeros(Float32, N), CUDA.zeros(Float32, N), CUDA.zeros(Float32, N)
        Eq = CUDA.zeros(Float32, N); Ed = CUDA.zeros(Float32, N)
        Vq = CUDA.zeros(Float32, 6); Vd = CUDA.zeros(Float32, 6)
        ES.compute_mesh!(sq5, rx, ry, rz, q, fx_q, fy_q, fz_q, Eq, Vq, true)
        ES.mesh_transform!(sd5, rx, ry, rz, s6, true, ord)
        ES.mesh_gather!(sd5, rx, ry, rz, s6, fx_d, fy_d, fz_d, Ed, Vd, true, ord)
        fx_ref_dual = Array(fx_q) .+ Array(fx_d)
        fy_ref_dual = Array(fy_q) .+ Array(fy_d)
        fz_ref_dual = Array(fz_q) .+ Array(fz_d)

        ES.dual_mesh_transform!(dual, sq5, sd5, rx, ry, rz, q, s6, false, ord;
                                perm=perm, nsup=nsup, posq=posq, s6_slot=s6_slot, bc=bc, sbh=sbh)
        fx_du, fy_du, fz_du = CUDA.zeros(Float32, N), CUDA.zeros(Float32, N), CUDA.zeros(Float32, N)
        Edu = CUDA.zeros(Float32, N)
        ES.dual_mesh_gather!(dual, sq5, sd5, rx, ry, rz, q, s6, fx_du, fy_du, fz_du, Edu, nothing, false, ord;
                             set=true, perm=perm, nsup=nsup, posq=posq, s6_slot=s6_slot, bc=bc, sbh=sbh)
        @test _rel_l2(fx_du, fx_ref_dual) < 4e-5
        @test _rel_l2(fy_du, fy_ref_dual) < 4e-5
        @test _rel_l2(fz_du, fz_ref_dual) < 4e-5

        # Direct DualP5 Gather -> fc_i64
        fill!(eng.fc_i64, Int64(0))
        ES.dual_mesh_gather!(dual, sq5, sd5, rx, ry, rz, q, s6, fx_du, fy_du, fz_du, Edu, nothing, false, ord;
                             set=true, perm=perm, nsup=nsup, posq=posq, s6_slot=s6_slot, bc=bc, sbh=sbh,
                             fc_out=eng.fc_i64, fc_scale=eng.fixed_scale)
        fc_d = Array(eng.fc_i64) .* eng.inv_fixed_scale
        p_h = Array(perm)
        fxd_fc = zeros(Float64, N); fyd_fc = zeros(Float64, N); fzd_fc = zeros(Float64, N)
        for s in eachindex(p_h)
            i = p_h[s]; i == 0 && continue
            fxd_fc[i] = fc_d[s, 1]; fyd_fc[i] = fc_d[s, 2]; fzd_fc[i] = fc_d[s, 3]
        end
        @test _rel_l2(fxd_fc, fx_ref_dual) < 4e-5
        @test _rel_l2(fyd_fc, fy_ref_dual) < 4e-5
        @test _rel_l2(fzd_fc, fz_ref_dual) < 4e-5

        # 0 B PTX .local spill checks on TPA2/TPA4 & Two-Tile DualP5 kernels
        @testset "PTX 0 B .local Spill: TPA2/TPA4, Two-Tile DualP5" begin
            box32 = Float32.(box)
            E_tmp = CUDA.zeros(Float32, N)
            for (P, TPA) in ((4, 2), (5, 2), (6, 4))
                sp = ES.ElectrostaticsSpec(; coulomb_prefactor=138.935458, real_cutoff=rc,
                                           split=ES.GaussianSplit(3.2), window=ES.BSplineWindow(P),
                                           mesh=K48, influence=:spme)
                s = ES.ElectrostaticsSolver(sp, Float32, box, q_h, Tuple{Int32,Int32,Float64}[], collect(1:N))
                ksp = @cuda launch=false ES._spread_tpa_posq_kernel!(
                    s.ws.grid_flat, posq, nsup, box32, Int32(48), Int32(48), Int32(48),
                    s.stencil, bc, Val(P), Val(1024), Val(TPA))
                @test CUDA.memory(ksp).local == 0
                kg = @cuda launch=false ES._gather_tpa_posq_fc_kernel!(
                    eng.fc_i64, eng.fixed_scale, E_tmp, posq, nothing, nsup, s.ws.grid_flat,
                    box32, Int32(48), Int32(48), Int32(48), s.stencil, 0.0, bc,
                    Val(P), Val(1024), Val(TPA), Val(false), Val(true), nothing)
                @test CUDA.memory(kg).local == 0
            end
            # Two-tile DualP5 spread & fc gather
            kdsp = @cuda launch=false ES._spread_dual_tpa2_posq_kernel!(
                dual.grid_q_flat, dual.grid_d_flat, posq, s6_slot, nsup, box32,
                Int32(48), Int32(48), Int32(48), sq5.stencil, bc, Val(5), Val(1024), Val(true))
            @test CUDA.memory(kdsp).local == 0
            kdg = @cuda launch=false ES._gather_dual_tpa2_posq_fc_kernel!(
                eng.fc_i64, eng.fixed_scale, Edu, posq, s6_slot, nothing, nsup,
                dual.grid_q_flat, dual.grid_d_flat, box32, Int32(48), Int32(48), Int32(48),
                sq5.stencil, 0.0, 0.0, bc, Val(5), Val(1024), Val(true), Val(false), Val(true), nothing)
            @test CUDA.memory(kdg).local == 0
        end
    end

    @testset "3. Universal Inter-Step Fusion, DF64 Constraints, Bonded Mega-Kernel & Nested Conditionals" begin
        # 3a. Dry slot-ordered fused inter-step (NVE, CSVR, NHC, BAOAB) on C_4 with PME
        L = 4.2; N = 512; rc = 0.90
        rxh, ryh, rzh = Array.(_make_lattice_pos(Float32, N, L; seed=7777))
        qh = Float32[isodd(i) ? 0.35f0 : -0.35f0 for i in 1:N]
        spec_p3 = ES.ElectrostaticsSpec(; coulomb_prefactor=138.935458, real_cutoff=rc,
                                        split=ES.GaussianSplit(3.2), window=ES.BSplineWindow(4),
                                        mesh=(32, 32, 32), influence=:spme)
        for lbl in (:nve, :csvr, :nhc, :baoab)
            st = SC.build_simulation(; N, box=(Float32(L), Float32(L), Float32(L)),
                                     cutoff=Float32(rc), skin=0.15f0, cap=Int32(128),
                                     epsilon=0.65f0, sigma=0.3166f0, mass=16.0f0, dt=0.001f0,
                                     precision=:f32, nonbonded_backend=:cluster,
                                     force_accumulation=:fixed64, spatial_reorder=false)
            copyto!(st.rx, rxh); copyto!(st.ry, ryh); copyto!(st.rz, rzh)
            SC.attach_electrostatics!(st, spec_p3; charges=qh)
            sp = lbl === :nve   ? SC.nve(st; dt=0.001f0) :
                 lbl === :csvr  ? SC.csvr(st; temperature=2.5f0, tau=0.5f0) :
                 lbl === :nhc   ? SC.nosehooverchain(st; temperature=2.5f0, tau=0.5f0) :
                                  SC.baoab_fast(st; gamma=1.0f0, temperature=2.5f0, dt=0.001f0)
            SC.step_many!(st, sp, 0.001f0, 20; compute_energy=false)
            SC.step!(st, sp, 0.001f0; compute_energy=true)
            @test all(isfinite, Array(st.rx)) && all(isfinite, Array(st.vx))
            @test all(isfinite, Array(st.fx))
            DE._dispose!(st.engine)
        end

        # 3b. RigidWater + ConstraintClusters (DF64 water + DF64 solute) conservation
        n_mol = 125; n_sol = 20
        N_tot = 3 * n_mol + n_sol
        Lw = 3.2
        rwx, rwy, rwz = _make_water_coords(Float32, n_mol, Lw; seed=8181)
        # Add 10 rigid dimers (solute constraint clusters) shifted safely
        sx = Float32[]; sy = Float32[]; sz = Float32[]
        for k in 1:10
            bx = Float32(mod(0.25 + 0.28 * (k - 1), Lw))
            by = Float32(0.15 + 0.25 * mod(k - 1, 4))
            bz = Float32(0.20 + 0.25 * ((k - 1) ÷ 4))
            push!(sx, bx, Float32(mod(bx + 0.14, Lw)))
            push!(sy, by, by)
            push!(sz, bz, bz)
        end
        mass_rw = vcat(Float32[mod1(i, 3) == 1 ? 15.9994f0 : 1.008f0 for i in 1:(3 * n_mol)],
                       fill(12.011f0, n_sol))
        typ_rw = vcat(Int32[mod1(i, 3) == 1 ? Int32(1) : Int32(2) for i in 1:(3 * n_mol)],
                      fill(Int32(1), n_sol))
        st_rw = SC.build_simulation(; N=N_tot, box=(Float32(Lw), Float32(Lw), Float32(Lw)),
                                    cutoff=0.90f0, skin=0.15f0, cap=Int32(128),
                                    epsilon=0.65f0, sigma=0.3166f0, mass=mass_rw, dt=0.002f0,
                                    precision=:f32, nonbonded_backend=:cluster,
                                    force_accumulation=:fixed64, spatial_reorder=false)
        copyto!(st_rw.rx, vcat(rwx, sx)); copyto!(st_rw.ry, vcat(rwy, sy)); copyto!(st_rw.rz, vcat(rwz, sz))
        copyto!(st_rw.typeid, typ_rw)
        w_triples = [(Int32(3m - 2), Int32(3m - 1), Int32(3m)) for m in 1:n_mol]
        hh_len = 2 * 0.10 * sin(deg2rad(109.47) / 2)
        SC.attach_rigid_water!(st_rw, w_triples; oh=0.10, hh=hh_len, settle_mode=:df64)
        dimers = [(Int32(3 * n_mol + 2k - 1), Int32(3 * n_mol + 2k), 0.14) for k in 1:10]
        SC.attach_constraint_clusters!(st_rw, dimers; constraint_mode=:df64)
        sp_rw = SC.baoab_fast(st_rw; gamma=1.0f0, temperature=2.5f0, dt=0.002f0)
        SC.step_many!(st_rw, sp_rw, 0.002f0, 25; compute_energy=false)
        rxh2, ryh2, rzh2 = Array(st_rw.rx), Array(st_rw.ry), Array(st_rw.rz)
        max_oh_err = 0.0
        for (o, h1, h2) in w_triples
            for h in (h1, h2)
                dx = rxh2[h] - rxh2[o]; dx -= Lw * round(dx / Lw)
                dy = ryh2[h] - ryh2[o]; dy -= Lw * round(dy / Lw)
                dz = rzh2[h] - rzh2[o]; dz -= Lw * round(dz / Lw)
                max_oh_err = max(max_oh_err, abs(sqrt(dx^2 + dy^2 + dz^2) - 0.10))
            end
        end
        @test max_oh_err < 2e-5
        max_dim_err = 0.0
        for (a, b, d0) in dimers
            dx = rxh2[b] - rxh2[a]; dx -= Lw * round(dx / Lw)
            dy = ryh2[b] - ryh2[a]; dy -= Lw * round(dy / Lw)
            dz = rzh2[b] - rzh2[a]; dz -= Lw * round(dz / Lw)
            max_dim_err = max(max_dim_err, abs(sqrt(dx^2 + dy^2 + dz^2) - d0))
        end
        @test max_dim_err < 2e-5
        DE._dispose!(st_rw.engine)

        # 3c. Nested Conditional Graph Execution Parity (plain / prune / build branches)
        flags = CUDA.zeros(Int32, 2)
        out_c = CUDA.zeros(Int32, 3) # [1]=builds, [2]=prunes, [3]=suffix
        function _inc_slot!(a, k::Int32)
            @inbounds a[k] += Int32(1)
            return
        end
        g_nest = NL.nested_flag_conditional_graph(
            () -> nothing,
            flags, 1, () -> (@cuda threads=1 blocks=1 _inc_slot!(out_c, Int32(1))),
            flags, 2, () -> (@cuda threads=1 blocks=1 _inc_slot!(out_c, Int32(2))),
            () -> (@cuda threads=1 blocks=1 _inc_slot!(out_c, Int32(3)));
            build_implies_prune=true, allow_nested=true)
        ex_nest = CUDA.instantiate(g_nest)
        # Plain step (0, 0): neither build nor prune runs, suffix runs
        copyto!(flags, Int32[0, 0]); CUDA.launch(ex_nest); CUDA.synchronize()
        @test Array(out_c) == Int32[0, 0, 1]
        # Prune-only step (0, 1): only prune + suffix run
        copyto!(flags, Int32[0, 1]); CUDA.launch(ex_nest); CUDA.synchronize()
        @test Array(out_c) == Int32[0, 1, 2]
        # Build step (1, 1): both build + prune + suffix run
        copyto!(flags, Int32[1, 1]); CUDA.launch(ex_nest); CUDA.synchronize()
        @test Array(out_c) == Int32[1, 2, 3]
    end
end
end
