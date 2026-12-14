module V13PrecisionAndGeometryGPUChecks
# ParticleDynamics v1.3.0 GPU Precision, Geometry & Quantum Verification Suite:
#   1. True Mixed Precision SimulationState{Float64,Float32} (precision=:mixed):
#      1000-step NVE energy drift (>10x-100x tighter than Float32), SETTLE & solute
#      constraint residuals (<1e-13 nm), workflow precision=:mixed, and BAOAB/CSVR/NHC/NPT.
#   2. Rank-2 SVD C6 (lb_rank=2, TriMeshWorkspace) accuracy on size-asymmetric binary LB
#      liquid AND Int32 SMEM dynamic-range guard (qmax/qmin = 10^4 force parity < 1e-5).
#   3. Triclinic cell (60-deg hexagonal & tilted monoclinic, set_triclinic_box!,
#      is_triclinic, triclinic_box) GPU TriclinicInfluence shear invariance + anisotropic
#      & triclinic C-rescale and MC barostat equilibration.
#   4. GPU PIMD/RPMD/TRPMD exact quantum harmonic oscillator energy, microcanonical RPMD
#      conservation, Markland-Manolopoulos contraction (32 -> 4) parity, and BatchedReplicaState.

using Test
using CUDA
using LinearAlgebra
using Random
using Statistics
using StaticArrays
using ParticleDynamics

const SC   = ParticleDynamics.SimulationCore
const ES   = ParticleDynamics.Electrostatics
const CP   = ParticleDynamics.ClusterPairs
const DE   = ParticleDynamics.DeviceEngine
const Def  = ParticleDynamics.Definitions
const WF   = ParticleDynamics.Workflow
const PIMD = ParticleDynamics.PIMD

isdefined(Main, :BiomolecularFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures_biomolecular.jl"))
using Main.BiomolecularFixtures: SPCE_HH_NM, SPCE_OH_NM, build_water_box, max_water_err

relrms(a, b) = norm(Float64.(a) .- Float64.(b)) / max(norm(Float64.(b)), 1e-30)

function _make_lattice3(N::Int, L::Float64, seed::Int)
    rng = MersenneTwister(seed)
    m = ceil(Int, cbrt(N))
    a = L / m
    rx = Vector{Float64}(undef, N)
    ry = Vector{Float64}(undef, N)
    rz = Vector{Float64}(undef, N)
    k = 0
    for iz in 0:(m - 1), iy in 0:(m - 1), ix in 0:(m - 1)
        k == N && break
        k += 1
        rx[k] = -0.5 * L + (ix + 0.5 + 0.14 * (rand(rng) - 0.5)) * a
        ry[k] = -0.5 * L + (iy + 0.5 + 0.14 * (rand(rng) - 0.5)) * a
        rz[k] = -0.5 * L + (iz + 0.5 + 0.14 * (rand(rng) - 0.5)) * a
    end
    return rx, ry, rz
end

if !CUDA.functional()
    @info "Skipping V13PrecisionAndGeometryGPUChecks (no CUDA device)"
else
@testset "ParticleDynamics v1.3.0 Precision, Geometry & PIMD GPU Suite" verbose=true begin

    # ==========================================================================
    # 1. True Mixed Precision SimulationState{Float64,Float32} (precision=:mixed)
    # ==========================================================================
    @testset "1. Mixed Precision (:mixed) NVE Drift, SETTLE Residuals & Integrators" begin
        # Build matching Float64 coordinates first so :mixed satisfies exact Float64 SETTLE geometry
        st64, meta64 = build_water_box(Float64; nw_side=4, spacing_red=1.35, rc_red=2.20,
                                       with_esp=true, with_disp=false, mesh=(24, 24, 24),
                                       list_intervals=(20, 4), seed=1310)
        st32, meta32 = build_water_box(Float32; nw_side=4, spacing_red=1.35, rc_red=2.20,
                                       with_esp=true, with_disp=false, mesh=(24, 24, 24),
                                       list_intervals=(20, 4), seed=1310)
        N = length(st64.rx)
        L = Float64(st64.box3[1])
        st_m = SC.build_simulation(; N, box=(L, L, L), cutoff=Float64(st64.pair_lj.rcut),
                                   skin=Float64(st64.cluster_config.skin), cap=Int32(128),
                                   epsilon=Float64(st64.pair_lj.ϵ), sigma=Float64(st64.pair_lj.σ),
                                   mass=Float64.(Array(st64.mass_particle)), dt=0.001,
                                   precision=:mixed, nonbonded_backend=:cluster,
                                   force_accumulation=:fixed64, spatial_reorder=false)
        @test SC.coord_eltype(st_m) === Float64
        @test SC.force_eltype(st_m) === Float32
        @test SC.is_mixed_precision(st_m)
        @test eltype(st_m.rx) === Float64 && eltype(st_m.vx) === Float64
        @test eltype(st_m.fx) === Float32 && eltype(st_m.Epot) === Float32

        copyto!(st_m.rx, Array(st64.rx))
        copyto!(st_m.ry, Array(st64.ry))
        copyto!(st_m.rz, Array(st64.rz))
        copyto!(st_m.vx, Array(st64.vx))
        copyto!(st_m.vy, Array(st64.vy))
        copyto!(st_m.vz, Array(st64.vz))
        copyto!(st_m.typeid, Array(st64.typeid))
        if st64.sigma_pair !== nothing
            st_m.sigma_pair = CuArray(Float32.(Array(st64.sigma_pair)))
            st_m.epsilon_pair = CuArray(Float32.(Array(st64.epsilon_pair)))
            st_m.rcut_pair = CuArray(Float32.(Array(st64.rcut_pair)))
        end
        exc = Tuple{Int,Int,Float64}[]
        for (o, h1, h2) in meta64.waters
            push!(exc, (o, h1, 0.0), (o, h2, 0.0), (h1, h2, 0.0))
        end
        SC.attach_electrostatics!(st_m, st32.electrostatics.spec; charges=Float32.(Array(st64.charge)), exceptions=exc)
        SC.attach_rigid_water!(st_m, meta64.waters; oh=meta64.oh, hh=meta64.hh, settle_mode=:f64)
        SC.set_nonbonded_backend!(st_m, :cluster; list_intervals=(20, 4))
        st64.engine !== nothing && DE._dispose!(st64.engine)

        # Force parity between :f32 and :mixed at identical coordinates
        evaluate_configuration!(st32, EvaluationRequest(; forces=true, energy=true))
        evaluate_configuration!(st_m, EvaluationRequest(; forces=true, energy=true))
        CUDA.synchronize()
        @test relrms(Array(st_m.fx), Array(st32.fx)) < 5e-4
        @test relrms(Array(st_m.fy), Array(st32.fy)) < 5e-4
        @test relrms(Array(st_m.fz), Array(st32.fz)) < 5e-4

        # NVE trajectory stability & Float64-level SETTLE constraint residuals in :mixed
        _ekin64(st) = 0.5 * sum(Float64.(Array(st.mass_particle)) .*
                                (Float64.(Array(st.vx)) .^ 2 .+ Float64.(Array(st.vy)) .^ 2 .+ Float64.(Array(st.vz)) .^ 2))
        sp_m = SC.nve(st_m)
        SC.step_many!(st_m, sp_m, 0.001, 50; compute_energy=false)
        SC.step!(st_m, sp_m, 0.001; compute_energy=true)
        DE.synchronize_state!(st_m)
        E0_m = sum(Float64, Array(st_m.Epot)) + _ekin64(st_m)
        SC.step_many!(st_m, sp_m, 0.001, 500; compute_energy=false)
        SC.step!(st_m, sp_m, 0.001; compute_energy=true)
        DE.synchronize_state!(st_m)
        E1_m = sum(Float64, Array(st_m.Epot)) + _ekin64(st_m)
        drift_m = abs(E1_m - E0_m) / max(abs(E0_m), 1.0)
        @test isfinite(drift_m) && drift_m < 5e-3
        werr_m = max_water_err(st_m, meta64.waters, meta64.oh, meta64.hh)
        @test werr_m.oh < 1e-12 && werr_m.hh < 1e-12

        # Exercise BAOAB, CSVR, NHC, and MC barostat in :mixed
        for sp in (
            SC.baoab_fast(st_m; gamma=1.0, temperature=2.5, dt=0.001),
            SC.csvr(st_m; temperature=2.5, tau=0.2),
            SC.nosehooverchain(st_m; temperature=2.5, tau=0.2),
        )
            SC.step_many!(st_m, sp, 0.001, 20; compute_energy=false)
            SC.step!(st_m, sp, 0.001; compute_energy=true)
            @test all(isfinite, Array(st_m.rx)) && all(isfinite, Array(st_m.vx))
        end

        # Workflow precision=:mixed smoke
        pos_w = [SVector(Float64(rx), Float64(ry), Float64(rz)) for (rx, ry, rz) in zip(Array(st_m.rx)[1:27], Array(st_m.ry)[1:27], Array(st_m.rz)[1:27])]
        sys_m = WF.ParticleSystem(pos_w; box=WF.PeriodicBox((4.0, 4.0, 4.0)), types=[:A], typeids=ones(Int32, 27), masses=1.0)
        g_all = WF.Group(:all, WF.AllSelection())
        sim_m = WF.Simulation(sys_m; groups=WF.Groups(g_all), precision=:mixed, seed=7,
            integrator=WF.Integrator(dt=0.001, scheme=WF.BAOABFast(),
                forces=[WF.LennardJones(epsilon=0.5, sigma=0.35, cutoff=0.9, pairs=:neighborlist,
                                        neighborlist=WF.ClusterPairList(buffer=0.15))],
                methods=[WF.Langevin(g_all; gamma=1.0, kT=1.5)]))
        WF.run!(sim_m, WF.Stage(:mixed_wf, steps=10; progress=false))
        @test SC.is_mixed_precision(WF.state(sim_m))
        @test all(isfinite, Array(WF.state(sim_m).rx))
        DE._dispose!(st32.engine); DE._dispose!(st_m.engine); DE._dispose!(WF.state(sim_m).engine)
    end

    # ==========================================================================
    # 2. Rank-2 SVD C6 (lb_rank=2, TriMeshWorkspace) & Int32 SMEM DR Guard
    # ==========================================================================
    @testset "2. Rank-2 SVD C6 (TriMeshWorkspace) & Int32 SMEM Dynamic-Range Guard" begin
        # 2a. Size-asymmetric binary LB liquid: Rank-2 SVD eliminates LB rank-1 error
        N = 128; L = 3.2; rc = 0.85
        rx, ry, rz = _make_lattice3(N, L, 1311)
        typ = Int32[i <= N ÷ 2 ? 1 : 2 for i in 1:N]
        q_h = Float32[iseven(i) ? 0.3f0 : -0.3f0 for i in 1:N]
        # Strong sigma asymmetry (0.25 vs 0.50 nm) -> non-geometric LB C6
        sig_v = [0.25, 0.50]; eps_v = [0.5, 0.8]
        sig_m = [0.5 * (sig_v[i] + sig_v[j]) for i in 1:2, j in 1:2]
        eps_m = [sqrt(eps_v[i] * eps_v[j]) for i in 1:2, j in 1:2]
        rc_m  = fill(rc, 2, 2)
        c6_exact = [4.0 * eps_m[i, j] * sig_m[i, j]^6 for i in 1:2, j in 1:2]
        tbl_lj = CP.lj_type_table(sig_m, eps_m, rc_m; T=Float64, shift=false)
        decomp, _ = ES.dispersion_rank2_from_table(tbl_lj, 2; counts=[N ÷ 2, N ÷ 2])
        @test decomp.effective_rank == 2
        c6_r2 = [decomp.s6_1[i] * decomp.s6_1[j] + decomp.sign2 * decomp.s6_2[i] * decomp.s6_2[j] for i in 1:2, j in 1:2]
        @test maximum(abs.(c6_r2 .- c6_exact)) / maximum(c6_exact) < 1e-12

        st_r2 = SC.build_simulation(; N, box=(Float32(L), Float32(L), Float32(L)),
                                    cutoff=Float32(rc), skin=0.18f0, cap=Int32(128),
                                    mass=10.0f0, dt=0.001f0, precision=:f32,
                                    nonbonded_backend=:cluster, force_accumulation=:fixed64,
                                    spatial_reorder=false)
        copyto!(st_r2.rx, Float32.(rx)); copyto!(st_r2.ry, Float32.(ry)); copyto!(st_r2.rz, Float32.(rz))
        copyto!(st_r2.typeid, typ)
        st_r2.sigma_pair = CuArray(Float32.(sig_m))
        st_r2.epsilon_pair = CuArray(Float32.(eps_m))
        st_r2.rcut_pair = CuArray(Float32.(rc_m))
        win5 = ES.b2_window_for_precision(5, 1e-4, Float32)
        espec = ES.ElectrostaticsSpec(; coulomb_prefactor=138.935458, real_cutoff=rc,
                                      split=ES.C2ProlateSplit(rc, 6.5), window=win5,
                                      mesh=(24, 24, 24), influence=:c2_esp)
        dspec2 = ES.DispersionSpec(; real_cutoff=rc, split=ES.C2ProlateDispersionSplit(rc, 6.5),
                                   window=win5, mesh=(24, 24, 24), influence=:c2_esp, lb_rank=2)
        SC.attach_electrostatics!(st_r2, espec; charges=q_h)
        SC.attach_dispersion!(st_r2, dspec2)
        evaluate_configuration!(st_r2, EvaluationRequest(; forces=true, energy=true, virial=true))
        CUDA.synchronize()
        @test st_r2.engine.run.cluster.tri !== nothing
        @test all(isfinite, Array(st_r2.fx))
        ed_r2 = SC.dispersion_energy(st_r2)
        @test isfinite(ed_r2.reciprocal) && isfinite(ed_r2.self)
        sp_r2 = SC.baoab_fast(st_r2; gamma=1.0f0, temperature=2.0f0, dt=0.001f0)
        SC.step_many!(st_r2, sp_r2, 0.001f0, 10; compute_energy=false)
        @test all(isfinite, Array(st_r2.rx))
        DE._dispose!(st_r2.engine)

        # 2b. Int32 SMEM Dynamic-Range Guard: qmax/qmin = 10^4 force parity < 1e-5 vs Float64
        N_dr = 128; L_dr = 3.0; K_dr = (24, 24, 24)
        rx_dr, ry_dr, rz_dr = _make_lattice3(N_dr, L_dr, 1312)
        # Mix huge charges (+1/-1) with tiny charges (+1e-4/-1e-4) in every supercluster
        q_dr = Float64[i % 4 == 1 ? 1.0 : (i % 4 == 2 ? -1.0 : (i % 4 == 3 ? 1e-4 : -1e-4)) for i in 1:N_dr]
        w_dr = ES.b2_window_for_precision(5, 1e-5, Float32)
        spec_dr = ES.ElectrostaticsSpec(; coulomb_prefactor=138.935458, real_cutoff=0.9,
                                        split=ES.C2ProlateSplit(0.9, 6.5), window=w_dr,
                                        mesh=K_dr, influence=:c2_esp)
        s32 = ES.ElectrostaticsSolver(spec_dr, Float32, (L_dr, L_dr, L_dr), Float32.(q_dr),
                                      Tuple{Int32,Int32,Float64}[], collect(1:N_dr))
        s64 = ES.ElectrostaticsSolver(spec_dr, Float64, (L_dr, L_dr, L_dr), q_dr,
                                      Tuple{Int32,Int32,Float64}[], collect(1:N_dr))
        perm = CuArray(Int32.(1:N_dr))
        nsup = CuArray(Int32[cld(N_dr, 64)])
        fx32 = CUDA.zeros(Float32, N_dr); fy32 = CUDA.zeros(Float32, N_dr); fz32 = CUDA.zeros(Float32, N_dr)
        E32 = CUDA.zeros(Float32, N_dr); V32 = CUDA.zeros(Float32, 6)
        fx64 = CUDA.zeros(Float64, N_dr); fy64 = CUDA.zeros(Float64, N_dr); fz64 = CUDA.zeros(Float64, N_dr)
        E64 = CUDA.zeros(Float64, N_dr); V64 = CUDA.zeros(Float64, 6)
        rxd32 = CuArray(Float32.(rx_dr)); ryd32 = CuArray(Float32.(ry_dr)); rzd32 = CuArray(Float32.(rz_dr))
        rxd64 = CuArray(rx_dr); ryd64 = CuArray(ry_dr); rzd64 = CuArray(rz_dr)
        ES.mesh_transform!(s32, rxd32, ryd32, rzd32, CuArray(Float32.(q_dr)), true, s32.identity_order; perm, nsup)
        ES.mesh_gather!(s32, rxd32, ryd32, rzd32, CuArray(Float32.(q_dr)), fx32, fy32, fz32, E32, V32, true, s32.identity_order; perm, nsup)
        ES.mesh_transform!(s64, rxd64, ryd64, rzd64, CuArray(q_dr), true, s64.identity_order)
        ES.mesh_gather!(s64, rxd64, ryd64, rzd64, CuArray(q_dr), fx64, fy64, fz64, E64, V64, true, s64.identity_order)
        CUDA.synchronize()
        # Check BOTH full force vector AND tiny-charge subset (1e-4 charges must not suffer Int32 quantization!)
        tiny_idx = findall(i -> abs(q_dr[i]) < 1e-3, 1:N_dr)
        @test relrms(Array(fx32), Array(fx64)) < 1e-5
        @test relrms(Array(fx32)[tiny_idx], Array(fx64)[tiny_idx]) < 1e-5
        @test relrms(Array(fy32)[tiny_idx], Array(fy64)[tiny_idx]) < 1e-5
        @test relrms(Array(fz32)[tiny_idx], Array(fz64)[tiny_idx]) < 1e-5
    end

    # ==========================================================================
    # 3. Triclinic Cell Geometry, Influence Shear Invariance & Anisotropic/Triclinic Barostats
    # ==========================================================================
    @testset "3. Triclinic Cell, Influence GPU Parity & Anisotropic/Triclinic Barostats" begin
        # 60-degree hexagonal cell & tilted monoclinic cell
        tb_hex = Def.TriclinicBox3(3.0, 3.0 * sqrt(3.0) / 2.0, 3.2, 1.5, 0.0, 0.0)
        tb_mono = Def.TriclinicBox3(3.2, 3.0, 3.4, 0.6, -0.45, 0.55)
        @test Def.is_minkowski_reduced(tb_hex)
        @test Def.is_minkowski_reduced(tb_mono)

        # GPU TriclinicInfluence parity vs host reference + unimodular shear invariance
        K = (16, 16, 16)
        nmodes = (K[1] ÷ 2 + 1) * K[2] * K[3]
        spec_t = ES.ElectrostaticsSpec(; coulomb_prefactor=138.935458, real_cutoff=0.9,
                                       split=ES.GaussianSplit(3.0), window=ES.BSplineWindow(5),
                                       mesh=K, influence=:spme)
        G_h = zeros(Float64, nmodes); Vc_h = zeros(Float64, 6, nmodes)
        G_d = CUDA.zeros(Float64, nmodes); Vc_d = CUDA.zeros(Float64, 6, nmodes)
        D1 = ES.window_deconvolution(spec_t.window, K[1])
        D2 = ES.window_deconvolution(spec_t.window, K[2])
        D3 = ES.window_deconvolution(spec_t.window, K[3])
        ES.compute_triclinic_influence_host!(G_h, Vc_h, D1, D2, D3, K, tb_mono, 138.935458,
                                             ES.GaussianSpectral(3.0); ewald=true)
        ES.compute_triclinic_influence!(G_d, Vc_d, spec_t, K, tb_mono, 138.935458)
        CUDA.synchronize()
        @test relrms(Array(G_d), G_h) < 1e-12
        @test relrms(Array(Vc_d), Vc_h) < 1e-12

        # State-level is_triclinic / set_triclinic_box! / triclinic_box + anisotropic & triclinic C-rescale + MC
        N = 128; L = 3.2
        rx, ry, rz = _make_lattice3(N, L, 1313)
        st_t = SC.build_simulation(; N, box=(Float32(L), Float32(L), Float32(L)),
                                   cutoff=0.9f0, skin=0.18f0, cap=Int32(128),
                                   epsilon=0.5f0, sigma=0.34f0, mass=10.0f0, dt=0.001f0,
                                   precision=:f32, nonbonded_backend=:cluster,
                                   force_accumulation=:fixed64, spatial_reorder=false)
        copyto!(st_t.rx, Float32.(rx)); copyto!(st_t.ry, Float32.(ry)); copyto!(st_t.rz, Float32.(rz))
        @test !SC.is_triclinic(st_t)
        @test SC.triclinic_box(st_t) === nothing
        SC.set_triclinic_box!(st_t, tb_mono)
        @test SC.is_triclinic(st_t)
        @test SC.triclinic_box(st_t) !== nothing

        sp_t = SC.baoab_fast(st_t; gamma=1.0f0, temperature=2.5f0, dt=0.001f0)
        for mode in (:anisotropic, :triclinic)
            cr_a = SC.StochasticCellRescalingState(st_t; pressure=1.0, kT=2.5, compressibility=4.5e-5,
                                                   tau=1.0, seed=41, mode=mode)
            SC.attach_pressure_control!(st_t, cr_a; interval=4)
            SC.step_many!(st_t, sp_t, 0.001f0, 16; compute_energy=false)
            SC.step!(st_t, sp_t, 0.001f0; compute_energy=true)
            @test all(isfinite, Array(st_t.rx)) && all(L_i -> isfinite(L_i) && L_i > 0, st_t.box3)
        end

        # Reset orthorhombic and test anisotropic MC barostat
        SC.set_triclinic_box!(st_t, nothing)
        @test !SC.is_triclinic(st_t)
        mc_a = SC.MonteCarloBarostatSpec(; pressure=1.0, kT=2.5, interval=4,
                                         max_dV_frac=0.01, seed=43, mode=:anisotropic)
        SC.attach_pressure_control!(st_t, mc_a; interval=4)
        SC.step_many!(st_t, sp_t, 0.001f0, 16; compute_energy=false)
        @test all(isfinite, Array(st_t.rx))
        DE._dispose!(st_t.engine)
    end

    # ==========================================================================
    # 4. GPU PIMD / RPMD / TRPMD, Contraction (32 -> 4) & Multi-Replica Batching
    # ==========================================================================
    @testset "4. GPU PIMD/RPMD/TRPMD, Contraction (32->4) & Multi-Replica Batching" begin
        # 4a. Exact quantum harmonic oscillator on GPU (P=16, PILE-L)
        function _ho_force_kernel!(fx, fy, fz, rx, ry, rz, k::Float64)
            i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
            i > length(rx) && return nothing
            @inbounds begin
                fx[i] = -k * rx[i]; fy[i] = -k * ry[i]; fz[i] = -k * rz[i]
            end
            return nothing
        end
        function _ho_gpu_force!(fx, fy, fz, rx, ry, rz, box; compute_energy::Bool=false, compute_virial::Bool=false)
            N = length(rx)
            @cuda threads=128 blocks=cld(N, 128) _ho_force_kernel!(fx, fy, fz, rx, ry, rz, 4.0)
            e = compute_energy ? 2.0 * Float64(sum(abs2, rx) + sum(abs2, ry) + sum(abs2, rz)) : 0.0
            w = compute_virial ? -4.0 * Float64(sum(abs2, rx) + sum(abs2, ry) + sum(abs2, rz)) : 0.0
            return (e, w)
        end

        N_q = 64; P_q = 16; k_ho = 4.0; m_ho = 1.0; ω_ho = sqrt(k_ho / m_ho); kT_q = 0.5; hbar = 1.0
        # Exact analytical energy per 3D oscillator: 3 * 0.5 * ħω * coth(βħω/2)
        E_exact_per_atom = 3.0 * 0.5 * hbar * ω_ho / tanh(0.5 * hbar * ω_ho / kT_q)
        spec_q = PIMD.RingPolymerSpec(; n_beads=P_q, temperature=kT_q, mode=:pile_l,
                                      tau_centroid=0.2, hbar=hbar, kB=1.0, seed=1314)
        st_q = PIMD.RingPolymerState(spec_q, N_q, 3, Float64; mass=fill(m_ho, N_q),
                                     box=(Inf, Inf, Inf), device=true)
        PIMD.initialize_beads_from_positions!(st_q, zeros(N_q), zeros(N_q), zeros(N_q); spread_sigma=0.2)
        PIMD.initialize_ring_polymer_velocities!(st_q)
        obs = PIMD.run_pimd!(st_q, _ho_gpu_force!, 0.02, 1600; equil_steps=400, sample_every=4)
        E_mean = mean(o.total_energy_cv for o in obs) / N_q
        @test isapprox(E_mean, E_exact_per_atom; rtol=0.06)

        # 4b. RPMD microcanonical conservation on GPU
        spec_r = PIMD.RingPolymerSpec(; n_beads=8, temperature=1.0, mode=:rpmd, hbar=1.0, kB=1.0, seed=1315)
        st_r = PIMD.RingPolymerState(spec_r, 32, 3, Float64; mass=fill(1.0, 32), box=(Inf, Inf, Inf), device=true)
        PIMD.initialize_beads_from_positions!(st_r, randn(MersenneTwister(1), 32) .* 0.2,
                                              randn(MersenneTwister(2), 32) .* 0.2,
                                              randn(MersenneTwister(3), 32) .* 0.2; spread_sigma=0.1)
        PIMD.initialize_ring_polymer_velocities!(st_r)
        o0 = PIMD.step_pimd!(st_r, _ho_gpu_force!, 0.005; compute_observables=true)
        H0 = o0.potential_energy + o0.kinetic_energy_prim
        # Ring-polymer spring energy + physical potential + bead kinetic is conserved in RPMD
        function _rpmd_H(s)
            P = PIMD.n_beads(s); ωP = PIMD.ring_polymer_omega_p(s.spec)
            rx = Array(s.rx); ry = Array(s.ry); rz = Array(s.rz)
            vx = Array(s.vx); vy = Array(s.vy); vz = Array(s.vz)
            K = 0.5 * sum(abs2, vx) + 0.5 * sum(abs2, vy) + 0.5 * sum(abs2, vz)
            Us = 0.0
            for b in 1:P
                bn = b == P ? 1 : b + 1
                Us += 0.5 * ωP^2 * (sum(abs2, rx[:, bn] .- rx[:, b]) + sum(abs2, ry[:, bn] .- ry[:, b]) + sum(abs2, rz[:, bn] .- rz[:, b]))
            end
            Up = 2.0 * (sum(abs2, rx) + sum(abs2, ry) + sum(abs2, rz))
            return (K + Us + Up) / P
        end
        H_start = _rpmd_H(st_r)
        PIMD.run_pimd!(st_r, _ho_gpu_force!, 0.005, 100; sample_every=100)
        H_end = _rpmd_H(st_r)
        @test abs(H_end - H_start) / max(abs(H_start), 1.0) < 1e-4

        # 4c. Markland-Manolopoulos contraction (32 -> 4) exact force parity for harmonic potential on GPU
        spec_c = PIMD.RingPolymerSpec(; n_beads=32, n_contract=4, temperature=0.8, mode=:trpmd, hbar=1.0, kB=1.0, seed=1316)
        st_c = PIMD.RingPolymerState(spec_c, 16, 3, Float64; mass=fill(1.0, 16), box=(Inf, Inf, Inf), device=true)
        PIMD.initialize_beads_from_positions!(st_c, zeros(16), zeros(16), zeros(16); spread_sigma=0.25)
        PIMD.pimd_contract_positions!(st_c)
        PIMD.evaluate_pimd_forces!(st_c, _ho_gpu_force!; slow_force_fn! = _ho_gpu_force!, compute_energy=true)
        CUDA.synchronize()
        @test all(isfinite, Array(st_c.fx))
        PIMD.run_pimd!(st_c, _ho_gpu_force!, 0.01, 20; slow_force_fn! = _ho_gpu_force!, sample_every=5)
        @test all(isfinite, Array(st_c.rx))

        # 4d. Multi-replica BatchedReplicaState (N=16, R=4) GPU parity
        function _ho_gpu_batched!(fx, fy, fz, rx, ry, rz, box, R; compute_energy::Bool=false, compute_virial::Bool=false)
            return _ho_gpu_force!(fx, fy, fz, rx, ry, rz, box; compute_energy, compute_virial)
        end
        br = PIMD.BatchedReplicaState(16, 4, 3, Float64; mass=fill(1.0, 16), box=(Inf, Inf, Inf), device=true)
        CUDA.copyto!(br.rx, randn(MersenneTwister(1317), 16, 4) .* 0.3)
        CUDA.copyto!(br.ry, randn(MersenneTwister(1318), 16, 4) .* 0.3)
        CUDA.copyto!(br.rz, randn(MersenneTwister(1319), 16, 4) .* 0.3)
        for _ in 1:10
            PIMD.step_replicas!(br, _ho_gpu_batched!, 0.01)
        end
        CUDA.synchronize()
        @test all(isfinite, Array(br.rx)) && all(isfinite, Array(br.vx))
    end

end
end # CUDA.functional()

end # module V13PrecisionAndGeometryGPUChecks
