using Test
using Random
using LinearAlgebra
using StaticArrays
using CUDA
using ParticleDynamics

const SC  = ParticleDynamics.SimulationCore
const ES  = ParticleDynamics.Electrostatics
const CP  = ParticleDynamics.ClusterPairs
const WF  = ParticleDynamics.Workflow
const Def = ParticleDynamics.Definitions

if !isdefined(Main, :EwaldReference)
    include(joinpath(@__DIR__, "ewald_reference.jl"))
end
using .EwaldReference

CUDA.allowscalar(false)

function _em_box_system(::Type{T}, N::Int, L::Float64; seed::Int=2026) where {T}
    rng = MersenneTwister(seed)
    n1 = ceil(Int, cbrt(N)); sp = L / n1
    rx = Vector{T}(undef, N); ry = Vector{T}(undef, N); rz = Vector{T}(undef, N)
    k = 0
    for iz in 0:(n1 - 1), iy in 0:(n1 - 1), ix in 0:(n1 - 1)
        k >= N && break; k += 1
        rx[k] = T(mod((ix + 0.5) * sp + 0.14 * sp * (2 * rand(rng) - 1), L))
        ry[k] = T(mod((iy + 0.5) * sp + 0.14 * sp * (2 * rand(rng) - 1), L))
        rz[k] = T(mod((iz + 0.5) * sp + 0.14 * sp * (2 * rand(rng) - 1), L))
    end
    q = [isodd(i) ? 0.5 : -0.5 for i in 1:N]
    return rx, ry, rz, q
end

function _em_build_state(rx, ry, rz, box::NTuple{3,Float64}, q;
                            precision::Symbol=:f32, cutoff::Float64=0.90,
                            nonbonded::Symbol=:none, sigma::Float64=0.32, epsilon::Float64=0.65,
                            skin::Float64=0.20)
    Tr, Tf = precision === :mixed ? (Float64, Float32) : (precision === :f64 ? (Float64, Float64) : (Float32, Float32))
    N = length(rx)
    st = SC.build_simulation(;
        N=N, box=box, nonbonded=nonbonded, cutoff=Tf(cutoff), skin=Tf(skin), cap=Int32(256),
        epsilon=Tf(epsilon), sigma=Tf(sigma), mass=Tr(18.0), dt=Tr(0.001),
        precision=precision, charges=Tf.(q), spatial_reorder=false,
        nonbonded_backend=:cluster, force_accumulation=:fixed64,
    )
    copyto!(st.rx, Tr.(rx)); copyto!(st.ry, Tr.(ry)); copyto!(st.rz, Tr.(rz))
    copyto!(st.vx, zeros(Tr, N)); copyto!(st.vy, zeros(Tr, N)); copyto!(st.vz, zeros(Tr, N))
    SC.set_nonbonded_backend!(st, :cluster; skin=skin, prune_buffer=0.09)
    return st
end

function _eval_state_fev(st)
    SC.evaluate_configuration!(st, SC.EvaluationRequest(energy=true, virial=true))
    CUDA.synchronize()
    F = vcat(Float64.(Array(st.fx))', Float64.(Array(st.fy))', Float64.(Array(st.fz))')
    E = Float64(SC.total_potential_energy(st))
    V = Float64.(collect(SC.total_virial_tensor(st)))
    return F, E, V
end

@testset "v1.4 Electrostatics Methods GPU Parity, 0 B Spill & AutoTune Verification" begin
    KE = 138.93545764498226
    N = 256; L = 3.2; box = (L, L, L); rc = 0.90
    rx64, ry64, rz64, q64 = _em_box_system(Float64, N, L; seed=707)
    R_ew = vcat(rx64', ry64', rz64')
    H_ew = diagm(0 => [L, L, L])
    E_ew, F_ew, W_ew = EwaldReference.ewald_reference(R_ew, q64, H_ew; C=KE, digits=12)
    V_ew = Float64[W_ew[1, 1], W_ew[2, 2], W_ew[3, 3], W_ew[1, 2], W_ew[1, 3], W_ew[2, 3]]

    # ==========================================================================
    # 1. u-Series Splitting (C¹ b=2, C² table=1/2) & Separable Convolutions (A & B)
    # ==========================================================================
    @testset "1. u-Series Coulomb GPU Parity (Standard, Factored 1D, Real-Space Separable)" begin
        # 1a. Standard :useries (optimal AD) for C¹ b=2 and C² table=1/2 in F64 and F32
        for (lbl, sp, win, mesh, prec, ftol) in (
            ("C1_b2_BS5_F64",      ES.USeriesSplit(rc; base=2.0, continuity=:c1), ES.BSplineWindow(5), (32, 32, 32), :f64, 2e-2),
            ("C2_tab1_BS5_F64",    ES.USeriesSplit(rc; table=1),                  ES.BSplineWindow(5), (32, 32, 32), :f64, 2e-3),
            ("C2_tab2_B2_6_F64",   ES.USeriesSplit(rc; table=2),                  ES.B2ProlateWindow(6, 1e-5), (48, 48, 48), :f64, 5e-5),
            ("C2_tab1_B2_5_F32",   ES.USeriesSplit(rc; table=1),                  ES.B2ProlateWindow(5, 1e-4), (32, 32, 32), :f32, 2e-3),
            ("C2_tab1_B2_5_MIX",   ES.USeriesSplit(rc; table=1),                  ES.B2ProlateWindow(5, 1e-4), (32, 32, 32), :mixed, 2e-3),
        )
            st = _em_build_state(rx64, ry64, rz64, box, q64; precision=prec, cutoff=rc)
            espec = ES.ElectrostaticsSpec(; coulomb_prefactor=KE, real_cutoff=rc, split=sp, window=win,
                                          mesh=mesh, influence=:useries, alias_order=2)
            SC.attach_electrostatics!(st, espec)
            F, E, V = _eval_state_fev(st)
            @test norm(F - F_ew) / norm(F_ew) < ftol
            @test abs(E - E_ew) / abs(E_ew) < ftol
            @test norm(V - V_ew) / norm(V_ew) < 5 * ftol
            # Verify force-only cluster step matches energy evaluation
            SC.step_many!(st, SC.nve(st), prec === :f32 ? 1.0f-8 : 1e-8, 2; compute_energy=false)
            CUDA.synchronize()
            F_noE = vcat(Float64.(Array(st.fx))', Float64.(Array(st.fy))', Float64.(Array(st.fz))')
            @test norm(F_noE - F) / norm(F) < (prec === :f64 ? 1e-7 : 2e-4)
        end

        # 1b. Exact parity between :useries_deconvolution, :useries_factored (A), and :useries_separable (B)
        for prec in (:f64, :f32)
            sp = ES.USeriesSplit(rc; table=1)
            win = ES.BSplineWindow(5)
            mesh = (24, 24, 24)
            res = Dict{Symbol,Any}()
            for infl in (:useries_deconvolution, :useries_factored, :useries_separable)
                st = _em_build_state(rx64, ry64, rz64, box, q64; precision=prec, cutoff=rc)
                espec = ES.ElectrostaticsSpec(; coulomb_prefactor=KE, real_cutoff=rc, split=sp, window=win,
                                              mesh=mesh, influence=infl)
                SC.attach_electrostatics!(st, espec)
                F, E, V = _eval_state_fev(st)
                res[infl] = (F=F, E=E, V=V, st=st)
                # Exercise dry step_many! (force-only path)
                SC.step_many!(st, SC.nve(st), prec === :f32 ? 1.0f-8 : 1e-8, 2; compute_energy=false)
                CUDA.synchronize()
                F_noE = vcat(Float64.(Array(st.fx))', Float64.(Array(st.fy))', Float64.(Array(st.fz))')
                @test norm(F_noE - F) / norm(F) < (prec === :f64 ? 1e-7 : 2e-4)
            end
            ref = res[:useries_deconvolution]
            tol_p = prec === :f64 ? 1e-11 : 5e-5
            for infl in (:useries_factored, :useries_separable)
                got = res[infl]
                @test norm(got.F - ref.F) / norm(ref.F) < tol_p
                @test abs(got.E - ref.E) / abs(ref.E) < tol_p
                @test norm(got.V - ref.V) / norm(ref.V) < 10 * tol_p
            end
            # Verify GPU-resident NPT box refresh for :useries_factored
            st_fac = res[:useries_factored].st
            st_dec = res[:useries_deconvolution].st
            box2 = (3.35, 3.25, 3.15)
            ES.device_influence!(st_fac.electrostatics, prec === :f32 ? Float32.(box2) : box2; virial_mode=:full)
            ES.device_influence!(st_dec.electrostatics, prec === :f32 ? Float32.(box2) : box2; virial_mode=:full)
            CUDA.synchronize()
            g_test = randn(MersenneTwister(901), prec === :f32 ? Float32 : Float64, mesh...)
            copyto!(st_fac.electrostatics.ws.grid, g_test)
            copyto!(st_dec.electrostatics.ws.grid, g_test)
            ES.mesh_transform!(st_fac.electrostatics, st_fac.rx, st_fac.ry, st_fac.rz, st_fac.charge, true, st_fac.electrostatics.identity_order; part=:fft, virial=true)
            ES.mesh_transform!(st_dec.electrostatics, st_dec.rx, st_dec.ry, st_dec.rz, st_dec.charge, true, st_dec.electrostatics.identity_order; part=:fft, virial=true)
            CUDA.synchronize()
            @test norm(Array(st_fac.electrostatics.ws.grid) - Array(st_dec.electrostatics.ws.grid)) /
                  norm(Array(st_dec.electrostatics.ws.grid)) < tol_p
            @test norm(Array(st_fac.electrostatics.ws.acc) - Array(st_dec.electrostatics.ws.acc)) /
                  norm(Array(st_dec.electrostatics.ws.acc)) < 5 * tol_p
        end
    end

    # ==========================================================================
    # 2. u-Series 1/r⁶ Dispersion GPU Parity
    # ==========================================================================
    @testset "2. u-Series 1/r⁶ Dispersion GPU Parity" begin
        st_ref = _em_build_state(rx64, ry64, rz64, box, q64; precision=:f64, cutoff=rc, nonbonded=:lj)
        SC.attach_dispersion!(st_ref, WF.dispersion_spec(WF.DispersionESP(real_cutoff=rc, tolerance=1e-6), Float64))
        Fd_ref, Ed_ref, Vd_ref = _eval_state_fev(st_ref)

        for (prec, base, mesh, tol_d) in ((:f64, 1.50, (32, 32, 32), 2e-4), (:f32, 1.35, (48, 48, 48), 6e-4))
            st_u = _em_build_state(rx64, ry64, rz64, box, q64; precision=prec, cutoff=rc, nonbonded=:lj)
            du = WF.DispersionUSeries(; real_cutoff=rc, base=base, continuity=:c1, order=5, window=:bspline, mesh=mesh)
            SC.attach_dispersion!(st_u, WF.dispersion_spec(du, prec === :f32 ? Float32 : Float64; box=box))
            Fd, Ed, Vd = _eval_state_fev(st_u)
            @test norm(Fd - Fd_ref) / norm(Fd_ref) < tol_d
            @test abs(Ed - Ed_ref) / abs(Ed_ref) < tol_d
            @test norm(Vd - Vd_ref) / norm(Vd_ref) < 5 * tol_d
        end
    end

    # ==========================================================================
    # 3. Midtown QuadS & CubeS (32 / 56 / 88, AD & IK, Single & Dual LJPME, NPT)
    # ==========================================================================
    @testset "3. Midtown QuadS & CubeS (32/56/88) GPU Parity, Dual LJPME, :mixed & NPT" begin
        alpha_m = 3.1 / rc
        # 3a. QuadS (4 & 6) paired with Gaussian, FewestPSWFC2, and USeries
        for (lbl, sp, w_ord, infl, mesh, prec, ftol) in (
            ("QuadS4_Gauss_F32",  ES.GaussianSplit(alpha_m),                       4, :p3m_ad,  (32, 32, 32), :f32, 2e-3),
            ("QuadS6_Gauss_F64",  ES.GaussianSplit(3.6 / rc),                      6, :p3m_ad,  (48, 48, 48), :f64, 3e-5),
            ("QuadS4_C2ESP_F32",  ES.FewestPSWFC2Split(rc, 12.0),                  4, :c2_esp,  (32, 32, 32), :f32, 2e-3),
            ("QuadS4_USer_F32",   ES.USeriesSplit(rc; table=1),                    4, :useries, (32, 32, 32), :f32, 2e-3),
        )
            st = _em_build_state(rx64, ry64, rz64, box, q64; precision=prec, cutoff=rc)
            espec = ES.ElectrostaticsSpec(; coulomb_prefactor=KE, real_cutoff=rc, split=sp,
                                          window=ES.MidtownQuadSWindow(w_ord), mesh=mesh, influence=infl)
            SC.attach_electrostatics!(st, espec)
            F, E, V = _eval_state_fev(st)
            @test norm(F - F_ew) / norm(F_ew) < ftol
            @test abs(E - E_ew) / abs(E_ew) < ftol
            @test norm(V - V_ew) / norm(V_ew) < 5 * ftol
        end

        # 3b. CubeS 32 (IK & AD), 56 (AD), 88 (AD & IK) across Gaussian, FewestPSWFC2, USeries, F32/F64/:mixed
        for (lbl, sp, nodes, mode, cont, infl, mesh, prec, ftol) in (
            ("Cube32_IK_Gauss_F64",  ES.GaussianSplit(alpha_m),      32, :ik, :c0, :midtown_ik, (32, 32, 32), :f64,   1e-3),
            ("Cube32_IK_Gauss_F32",  ES.GaussianSplit(alpha_m),      32, :ik, :c0, :midtown_ik, (32, 32, 32), :f32,   1e-3),
            ("Cube32_AD_Gauss_F32",  ES.GaussianSplit(alpha_m),      32, :ad, :c1, :midtown_ad, (48, 48, 48), :f32,   4e-3),
            ("Cube56_AD_Gauss_F64",  ES.GaussianSplit(alpha_m),      56, :ad, :c1, :midtown_ad, (32, 32, 32), :f64,   2e-3),
            ("Cube56_AD_Gauss_F32",  ES.GaussianSplit(alpha_m),      56, :ad, :c1, :midtown_ad, (32, 32, 32), :f32,   2e-3),
            ("Cube56_AD_Gauss_MIX",  ES.GaussianSplit(alpha_m),      56, :ad, :c1, :midtown_ad, (32, 32, 32), :mixed, 2e-3),
            ("Cube56_AD_C2ESP_F32",  ES.FewestPSWFC2Split(rc, 11.5), 56, :ad, :c1, :midtown_ad, (32, 32, 32), :f32,   2e-3),
            ("Cube56_AD_USer_F32",   ES.USeriesSplit(rc; table=1),   56, :ad, :c1, :midtown_ad, (32, 32, 32), :f32,   2e-3),
            ("Cube88_AD_Gauss_F64",  ES.GaussianSplit(alpha_m),      88, :ad, :c1, :midtown_ad, (32, 32, 32), :f64,   3e-4),
            ("Cube88_AD_Gauss_F32",  ES.GaussianSplit(alpha_m),      88, :ad, :c1, :midtown_ad, (32, 32, 32), :f32,   3e-4),
            ("Cube88_IK_Gauss_F32",  ES.GaussianSplit(alpha_m),      88, :ik, :c0, :midtown_ik, (32, 32, 32), :f32,   1e-4),
            ("Cube88_AD_C2ESP_F32",  ES.FewestPSWFC2Split(rc, 12.5), 88, :ad, :c1, :midtown_ad, (32, 32, 32), :f32,   5e-4),
        )
            st = _em_build_state(rx64, ry64, rz64, box, q64; precision=prec, cutoff=rc)
            win = ES.MidtownCubeSWindow(nodes; mode=mode, continuity=cont)
            espec = ES.ElectrostaticsSpec(; coulomb_prefactor=KE, real_cutoff=rc, split=sp,
                                          window=win, mesh=mesh, influence=infl, alias_order=2)
            SC.attach_electrostatics!(st, espec)
            F, E, V = _eval_state_fev(st)
            @test norm(F - F_ew) / norm(F_ew) < ftol
            @test abs(E - E_ew) / abs(E_ew) < ftol
            @test norm(V - V_ew) / norm(V_ew) < 5 * ftol
            # Force-only cluster step parity (exercises SMEM fc_out fast path on AD and SMEM IK path)
            SC.step_many!(st, SC.nve(st), prec === :f32 ? 1.0f-8 : 1e-8, 2; compute_energy=false)
            CUDA.synchronize()
            F_noE = vcat(Float64.(Array(st.fx))', Float64.(Array(st.fy))', Float64.(Array(st.fz))')
            @test norm(F_noE - F) / norm(F) < (prec === :f64 ? 1e-7 : 3e-4)
        end

        # 3c. Co-gridded Dual LJPME (Coulomb + Dispersion) with Midtown CubeS-56 + NPT Barostat
        st_dref = _em_build_state(rx64, ry64, rz64, box, q64; precision=:f64, cutoff=rc, nonbonded=:lj)
        SC.attach_electrostatics!(st_dref, WF.electrostatics_spec(WF.ESP(coulomb_prefactor=KE, real_cutoff=rc, tolerance=1e-6, continuity=:c2), Float64))
        SC.attach_dispersion!(st_dref, WF.dispersion_spec(WF.DispersionESP(real_cutoff=rc, tolerance=1e-6), Float64))
        F_dref, E_dref, _ = _eval_state_fev(st_dref)

        st_m56 = _em_build_state(rx64, ry64, rz64, box, q64; precision=:f32, cutoff=rc, nonbonded=:lj)
        w56 = ES.MidtownCubeSWindow(56; mode=:ad, continuity=:c1)
        SC.attach_electrostatics!(st_m56, ES.ElectrostaticsSpec(; coulomb_prefactor=KE, real_cutoff=rc,
            split=ES.FewestPSWFC2Split(rc, 11.5), window=w56, mesh=(32, 32, 32), influence=:midtown_ad))
        SC.attach_dispersion!(st_m56, ES.DispersionSpec(; real_cutoff=rc,
            split=ES.FewestPSWFC2DispersionSplit(rc, 11.5), window=w56, mesh=(32, 32, 32), influence=:midtown_ad))
        F_m56, E_m56, _ = _eval_state_fev(st_m56)
        @test norm(F_m56 - F_dref) / norm(F_dref) < 3e-3
        @test abs(E_m56 - E_dref) / abs(E_dref) < 3e-3
        # NPT C-Rescale barostat with Midtown CubeS-56 dual LJPME
        SC.attach_pressure_control!(st_m56, SC.StochasticCellRescalingState(st_m56; pressure=0.06, kT=2.5,
            compressibility=5e-4, tau=0.5, mode=:isotropic, seed=0x5656); interval=5)
        SC.step_many!(st_m56, SC.baoab(st_m56; friction_rate=1.0f0, temperature=2.5f0, dt=0.001f0), 0.001f0, 20; compute_energy=false)
        CUDA.synchronize()
        @test all(isfinite, Array(st_m56.rx)) && all(isfinite, Array(st_m56.fx))
    end

    # ==========================================================================
    # 4. Exact (mesh, rc, P, tol) Grid Inversion & Live-GPU method=:auto AutoTune
    # ==========================================================================
    @testset "4. (mesh, rc, P, tol) C²+B₂*g Grid Inversion & Live GPU AutoTune" begin
        # Grid inversion on a fixed (24, 24, 24) mesh should strictly beat naive tol=1e-5 c_split
        mesh_fix = (24, 24, 24)
        st_inv = _em_build_state(rx64, ry64, rz64, box, q64; precision=:f32, cutoff=rc)
        f_inv = WF.ESP(coulomb_prefactor=KE, real_cutoff=rc, tolerance=1e-5, order=5, continuity=:c2, kernel=:b2, mesh=mesh_fix)
        SC.attach_electrostatics!(st_inv, WF.electrostatics_spec(f_inv, Float32; box=box, n_atoms=N))
        F_inv, _, _ = _eval_state_fev(st_inv)
        err_inv = norm(F_inv - F_ew) / norm(F_ew)

        st_naive = _em_build_state(rx64, ry64, rz64, box, q64; precision=:f32, cutoff=rc)
        c_naive = ES.fewest_pswf_c2_coulomb_shape(1e-5)
        f_naive = WF.ESP(coulomb_prefactor=KE, real_cutoff=rc, tolerance=nothing, split_shape=c_naive,
                         window_shape=1e-5, order=5, continuity=:c2, kernel=:b2, mesh=mesh_fix)
        SC.attach_electrostatics!(st_naive, WF.electrostatics_spec(f_naive, Float32; box=box, n_atoms=N))
        F_naive, _, _ = _eval_state_fev(st_naive)
        err_naive = norm(F_naive - F_ew) / norm(F_ew)
        @test err_inv < err_naive

        # Live GPU tune_pme_parameters(method=:auto) & compare_electrostatics_methods
        st_at = _em_build_state(rx64, ry64, rz64, box, q64; precision=:f32, cutoff=rc, nonbonded=:lj)
        res_auto = WF.tune_pme_parameters(box, N, q64; rc_candidates=(0.75, 0.90), tol=5e-4,
                                          method=:auto, coulomb_prefactor=KE, state=st_at, benchmark_reps=3)
        @test res_auto.time_ms !== nothing && res_auto.time_ms > 0.0
        @test res_auto.estimated_error <= 5e-4 + 1e-12
        SC.attach_electrostatics!(st_at, WF.electrostatics_spec(res_auto.force, Float32; box=box, n_atoms=N))
        F_at, _, _ = _eval_state_fev(st_at)
        @test all(isfinite, F_at)

        cmp = WF.compare_electrostatics_methods(box, N, q64; rc_candidates=(0.85, 0.90), tol=5e-4,
                                                coulomb_prefactor=KE, state=st_at, benchmark_reps=3)
        @test length(cmp) == 7
        @test all(r -> r.feasible && r.time_ms !== nothing && r.time_ms > 0.0, cmp)
    end

    # ==========================================================================
    # 5. 0 B PTX `.local` Spill Verification Across ALL New Hot Float32 Kernels
    # ==========================================================================
    @testset "5. 0 B PTX .local Spill Across All New u-Series & Midtown Float32 Kernels" begin
        mesh = (24, 24, 24); K1, K2, K3 = Int32.(mesh)
        sp_u = ES.USeriesSplit(rc; table=1)
        win_bs = ES.BSplineWindow(5)
        ws = ES.MeshWorkspace(Float32, mesh, false; compact_fft=true)
        p_fft = ws.compact_fft
        @test p_fft !== nothing

        # 5a. u-Series Factored & Separable kernels (Float32)
        fplan = ES.USeriesFactoredPlan(sp_u, win_bs, mesh, box, KE; T=Float32, tol=1e-8, device=true)
        splan = ES.USeriesSeparablePlan(sp_u, win_bs, mesh, box, KE; T=Float32, tol=1e-8, device=true)
        for (ev, vv) in ((Val(false), Val(false)), (Val(true), Val(true)))
            k_fmul = @cuda launch=false ES._useries_factored_kspace_mul_kernel!(
                ws.spec_flat, fplan.Ex, fplan.Ey, fplan.Ez, fplan.neg_a2, fplan.kx, fplan.ky, fplan.kz,
                ws.acc, K1, K2, K3, Int32(fplan.nterms), ev, vv)
            @test CUDA.memory(k_fmul).local == 0
            EVENX = typeof(p_fft).parameters[2]; FX = typeof(p_fft).parameters[3]
            FY = typeof(p_fft).parameters[4]; FZ = typeof(p_fft).parameters[5]; TX = typeof(p_fft).parameters[6]
            k_fz = @cuda launch=false ES._useries_pencil_z_solve_kernel!(
                ws.spec_flat, fplan.Ex, fplan.Ey, fplan.Ez, fplan.neg_a2, fplan.kx, fplan.ky, fplan.kz,
                ws.acc, p_fft.tw_z, Int32(fplan.nterms), Val(EVENX), Val(FX), Val(FY), Val(FZ), Val(TX), ev, vv)
            @test CUDA.memory(k_fz).local == 0
        end
        k_ssum = @cuda launch=false ES._useries_sep_sum_kernel!(splan.qsum, ws.grid_flat, K1 * K2 * K3)
        k_sxy  = @cuda launch=false ES._useries_sep_xy_kernel!(reshape(splan.tmp_xy, :), ws.grid_flat, splan.hx, splan.hy, splan.qsum, K1, K2, K3, Int32(splan.nterms), Val(false))
        k_sz0  = @cuda launch=false ES._useries_sep_z_accum_kernel!(ws.grid_flat, reshape(splan.tmp_xy, :), splan.hz, ws.acc, K1, K2, K3, Int32(splan.nterms), Val(16), Val(false))
        k_sz1  = @cuda launch=false ES._useries_sep_z_accum_kernel!(ws.grid_flat, reshape(splan.tmp_xy, :), splan.hz, ws.acc, K1, K2, K3, Int32(splan.nterms), Val(16), Val(true))
        k_szd  = @cuda launch=false ES._useries_sep_z_dot_kernel!(ws.acc, ws.grid_flat, reshape(splan.tmp_xy, :), splan.hz2, splan.neg_a2, 0.5, Int32(4), K1, K2, K3, Int32(splan.nterms), Val(16))
        @test CUDA.memory(k_ssum).local == 0
        @test CUDA.memory(k_sxy).local == 0
        @test CUDA.memory(k_sz0).local == 0
        @test CUDA.memory(k_sz1).local == 0
        @test CUDA.memory(k_szd).local == 0

        geom32 = CuArray(Float32[L, L, L, 0, 0, 0])
        k_fref = @cuda launch=false ES._useries_factored_refresh_1d_kernel!(
            fplan.Ex, fplan.Ey, fplan.Ez, fplan.kx, fplan.ky, fplan.kz,
            CuArray(Float32.(fplan.D1)), CuArray(Float32.(fplan.D2)), CuArray(Float32.(fplan.D3)),
            CuArray(Float32.(fplan.a2)), CuArray(Float32.(fplan.cj)),
            geom32, KE, K1, K2, K3, Int32(fplan.nterms))
        @test CUDA.memory(k_fref).local == 0

        # 5b. Midtown CubeS 32 / 56 / 88 Spread, Gather (AD & IK, Single & Dual, fc_out) & Influence kernels
        posq = CUDA.fill((0.0f0, 0.0f0, 0.0f0, 0.0f0), 128)
        s6s  = CUDA.zeros(Float32, 128)
        perm = CuArray(Int32.(1:128))
        nsup = CuArray(Int32[2])
        fc64 = CUDA.zeros(Int64, 128, 3)
        fx32 = CUDA.zeros(Float32, 128); fy32 = CUDA.zeros(Float32, 128); fz32 = CUDA.zeros(Float32, 128)
        ep32 = CUDA.zeros(Float32, 128)
        g_cp = ES._maybe_cpasync_grid(ws.grid_flat, K1)
        g2_flat = CUDA.zeros(Float32, Int(K1 * K2 * K3))
        g2_cp = ES._maybe_cpasync_grid(g2_flat, K1)

        for (nodes, mode, cont, cap) in (
            (32, :ad, :c1, 1280), (32, :ik, :c0, 1280),
            (56, :ad, :c1, 1280), (88, :ad, :c1, 2560), (88, :ik, :c0, 2560),
        )
            w_mt = ES.MidtownCubeSWindow(nodes; mode=mode, continuity=cont)
            st_mt = ES.device_stencil(w_mt, Float32)
            k_sp = @cuda launch=false ES._mt_spread_smem_kernel!(
                ws.grid_flat, nothing, posq, nothing, nothing, nothing, nothing, nothing, nothing,
                perm, nsup, geom32, K1, K2, K3, st_mt, nothing, Val(cap), Val(false))
            @test CUDA.memory(k_sp).local == 0
            k_spd = @cuda launch=false ES._mt_spread_smem_kernel!(
                ws.grid_flat, g2_flat, posq, s6s, nothing, nothing, nothing, nothing, nothing,
                perm, nsup, geom32, K1, K2, K3, st_mt, nothing, Val(cap), Val(true))
            @test CUDA.memory(k_spd).local == 0
            if mode === :ad
                k_ga = @cuda launch=false ES._mt_gather_ad_smem_kernel!(
                    nothing, nothing, nothing, fc64, 1024.0f0, nothing, posq, nothing,
                    nothing, nothing, nothing, nothing, nothing, nothing, nsup,
                    g_cp, nothing, geom32, K1, K2, K3, st_mt, nothing, 0.0, 0.0,
                    Val(cap), Val(false), Val(false), Val(false), nothing)
                @test CUDA.memory(k_ga).local == 0
                k_gad = @cuda launch=false ES._mt_gather_ad_smem_kernel!(
                    nothing, nothing, nothing, fc64, 1024.0f0, nothing, posq, s6s,
                    nothing, nothing, nothing, nothing, nothing, nothing, nsup,
                    g_cp, g2_cp, geom32, K1, K2, K3, st_mt, nothing, 0.0, 0.0,
                    Val(cap), Val(false), Val(false), Val(true), nothing)
                @test CUDA.memory(k_gad).local == 0
            else
                k_gik = @cuda launch=false ES._mt_gather_ik_smem_kernel!(
                    fx32, fy32, fz32, nothing, 0.0f0, ep32, posq,
                    nothing, nothing, nothing, nothing, perm, nsup,
                    g_cp, g_cp, g_cp, g_cp, geom32, K1, K2, K3, st_mt, nothing, 0.0,
                    Val(cap), Val(false), Val(false), nothing)
                @test CUDA.memory(k_gik).local == 0
            end
            mc = ES.build_midtown_influence_cache(ES.GaussianSplit(3.1 / rc), w_mt, mesh, box, Float32;
                                                  alias_order=2, mode=mode, on_gpu=true)
            k_inf = @cuda launch=false ES._midtown_influence_kernel!(
                ws.G, ws.Vc, mc.U1, mc.U2, mc.U3, mc.coef_t, K1, K2, K3, geom32, KE, mc.spectral, mc.nmax,
                Val(nodes), Val(length(w_mt.b1)), Val(length(w_mt.a2)), Val(mode === :ik), Float32, Val(:full))
            @test CUDA.memory(k_inf).local == 0
        end
    end
end
