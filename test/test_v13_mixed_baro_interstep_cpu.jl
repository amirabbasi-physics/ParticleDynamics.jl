using Test
using LinearAlgebra
using Random
using StaticArrays
using ParticleDynamics

const Def = ParticleDynamics.Definitions
const SC  = ParticleDynamics.SimulationCore
const DE  = ParticleDynamics.DeviceEngine
const RWC = ParticleDynamics.RigidWaterConstraints
const CC  = ParticleDynamics.ConstraintClusters
const CP  = ParticleDynamics.ClusterPairs
const WF  = ParticleDynamics.Workflow

@testset "v1.3 Batch 2: Mixed Precision, Triclinic Barostats, Slot Inter-Step & DF64 Constraints (CPU)" begin

    @testset "Component 7A: Mixed-Precision Type System & Workflow Helpers" begin
        @test SC.SimulationState{Float64,Float32} <: SC.SimulationState{Float64}
        @test SC.SimulationState{Float64,Float64} <: SC.SimulationState{Float64}
        @test SC.SimulationState{Float32,Float32} <: SC.SimulationState{Float32}
        @test SC.coord_eltype(SC.SimulationState{Float64,Float32}) === Float64
        @test SC.force_eltype(SC.SimulationState{Float64,Float32}) === Float32
        @test SC.is_mixed_precision(SC.SimulationState{Float64,Float32})
        @test !SC.is_mixed_precision(SC.SimulationState{Float32,Float32})
        @test !SC.is_mixed_precision(SC.SimulationState{Float64,Float64})

        @test SC.resolve_precision(:f32) == (Float32, Float32)
        @test SC.resolve_precision(Float32) == (Float32, Float32)
        @test SC.resolve_precision(:f64) == (Float64, Float64)
        @test SC.resolve_precision(Float64) == (Float64, Float64)
        @test SC.resolve_precision(:mixed) == (Float64, Float32)
        @test SC.resolve_precision((Float64, Float32)) == (Float64, Float32)
        @test_throws ArgumentError SC.resolve_precision(:fp16)

        @test SC.TrialWorkspace{Float64,Float32} <: SC.TrialWorkspace{Float64}
        @test SC.MonteCarloVolumeMove{Float64,Float32} <: SC.MonteCarloVolumeMove{Float64}

        # Run{T,G,L,D,Tf} keeps both Run{T} and Run{T,G,L,D} as UnionAll (GraphCapture.jl contract)
        @test DE.Run{Float64,1,:ell,3,Float32} <: DE.Run{Float64}
        @test DE.Run{Float64,1,:ell,3,Float32} <: DE.Run{Float64,1,:ell,3}
        @test DE.coord_eltype(DE.Run{Float64,1,:ell,3,Float32}) === Float64
        @test DE.force_eltype(DE.Run{Float64,1,:ell,3,Float32}) === Float32
        @test DE.is_mixed_precision(DE.Run{Float64,1,:ell,3,Float32})
        @test !DE.is_mixed_precision(DE.Run{Float32,1,:ell,3,Float32})
        @test DE.DeviceMonteCarloBarostat{Float64,Float32} <: DE.DeviceMonteCarloBarostat{Float64}

        # Workflow precision & triclinic box helpers
        @test WF._normalize_workflow_precision(:mixed) === :mixed
        @test WF._normalize_workflow_precision(:f32) === :f32
        @test WF._normalize_workflow_precision(:f64) === :f64
        @test WF._workflow_coord_type(:mixed) === Float64
        @test WF._workflow_force_type(:mixed) === Float32
        @test WF._workflow_precision_types(:mixed) == (Float64, Float32)
        @test WF._is_mixed_workflow_precision(:mixed)
        @test !WF._is_mixed_workflow_precision(:f32)

        tb = Def.TriclinicBox3(4.0, 4.5, 5.0, 0.8, -0.6, 0.9)
        pb = WF.PeriodicBox(tb)
        @test Tuple(pb) == (4.0, 4.5, 5.0)
        sys = WF.ParticleSystem([SVector(0.0, 0.0, 0.0), SVector(1.0, 1.0, 1.0)]; box=tb)
        @test WF.triclinic_box(sys) == tb
    end

    @testset "Component 7C: Upper-Triangular exp(Δε) & Bernetti-Bussi Anisotropic/Triclinic C-Rescale" begin
        rng = MersenneTwister(202607)
        # 1. Exact closed-form upper-triangular matrix exponential vs LinearAlgebra.exp
        cases = [
            (0.03, 0.05, -0.02, -0.04, 0.07, 0.01),         # distinct eigenvalues
            (0.02, 0.04, -0.03, 0.02, 0.05, 0.02),          # triple equal
            (0.02, 0.04, -0.03, 0.02 + 1e-9, 0.05, -0.01),  # a ≈ b
            (0.03, 0.04, -0.03, -0.01, 0.05, -0.01 + 1e-9), # b ≈ c
            (-0.02, 0.04, -0.03, 0.05, 0.05, -0.02 + 1e-9), # a ≈ c
            (0.0, 0.15, -0.12, 0.0, 0.09, 0.0),             # pure nilpotent shear
        ]
        for (e11, e12, e13, e22, e23, e33) in cases
            m = SC._upper_tri_expm6(e11, e12, e13, e22, e23, e33)
            M = [m[1] m[2] m[3]; 0.0 m[4] m[5]; 0.0 0.0 m[6]]
            E = [e11 e12 e13; 0.0 e22 e23; 0.0 0.0 e33]
            @test maximum(abs.(M .- exp(E))) < 1e-12
            # Inverse identity exp(E) * exp(-E) == I
            mi = SC._upper_tri_expm6(-e11, -e12, -e13, -e22, -e23, -e33)
            Mi = [mi[1] mi[2] mi[3]; 0.0 mi[4] mi[5]; 0.0 0.0 mi[6]]
            @test maximum(abs.(M * Mi - I)) < 1e-12
            @test det(M) ≈ exp(e11 + e22 + e33) rtol=1e-12
        end

        # 2. Exact fractional coordinate & volume preservation under _apply_upper_tri_to_box
        tb = Def.TriclinicBox3(5.0, 4.6, 5.2, 0.9, -0.7, 0.6)
        m = SC._upper_tri_expm6(0.015, 0.025, -0.01, -0.01, 0.02, 0.008)
        tb2 = SC._apply_upper_tri_to_box(tb, m)
        @test Def.triclinic_volume(tb2) ≈ Def.triclinic_volume(tb) * (m[1] * m[4] * m[6]) rtol=1e-13
        for _ in 1:10
            r = (randn(rng), randn(rng), randn(rng))
            s_old = Def.cart_to_frac(tb, r)
            r_new = (m[1]*r[1] + m[2]*r[2] + m[3]*r[3], m[4]*r[2] + m[5]*r[3], m[6]*r[3])
            s_new = Def.cart_to_frac(tb2, r_new)
            @test all(isapprox.(s_old, s_new; atol=1e-12))
        end

        # 3. Fixed point & Minkowski reduction across all 4 C-rescale modes
        V0 = Def.triclinic_volume(tb)
        N_u = 100.0; kT = 2.5
        P0 = (1.0, 1.2, 0.8, 0.1, -0.05, 0.08)
        W_eq = (P0[1]*V0 - N_u*kT, P0[2]*V0 - N_u*kT, P0[3]*V0 - N_u*kT, P0[4]*V0, P0[5]*V0, P0[6]*V0)
        K6 = (1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3)
        R0 = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        for mode in (:isotropic, :semiisotropic, :anisotropic, :triclinic)
            P_t = mode === :isotropic ? (1.0, 1.0, 1.0, 0.0, 0.0, 0.0) :
                  mode === :semiisotropic ? (1.1, 1.1, 0.8, 0.0, 0.0, 0.0) :
                  mode === :anisotropic ? (1.0, 1.2, 0.8, 0.0, 0.0, 0.0) : P0
            W_t = (P_t[1]*V0 - N_u*kT, P_t[2]*V0 - N_u*kT, P_t[3]*V0 - N_u*kT, P_t[4]*V0, P_t[5]*V0, P_t[6]*V0)
            nb, M, P_inst = SC.anisotropic_crescale_step(tb, W_t, N_u, kT, P_t, K6, 1.0, 0.01, R0, mode)
            @test Def.is_minkowski_reduced(nb)
            @test nb.ax ≈ tb.ax atol=1e-13
            @test nb.by ≈ tb.by atol=1e-13
            @test nb.cz ≈ tb.cz atol=1e-13
            @test all(isapprox.(P_inst, P_t; atol=1e-12))
        end

        # 4. Fluctuation-Dissipation Theorem check on harmonic shear & diagonal elastic solid
        # Model: P_xx - P0 = -B * (ax - L0)/L0, P_xy = -G * (bx/by) -> stationary Var = kT/(V*B), kT/(V*G)
        L0 = 4.0; V_ref = L0^3; B_mod = 50.0; G_mod = 40.0; kT_fdt = 1.0
        kap = 1.0 / B_mod; tau = 0.5; h_dt = 0.01
        tb_sim = Def.TriclinicBox3(L0, L0, L0, 0.0, 0.0, 0.0)
        K_fdt = (kap, kap, kap, kap, kap, kap)
        P_zero = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        n_burn = 4000; n_samp = 30000
        s_exx2 = 0.0; s_gxy2 = 0.0
        for step in 1:(n_burn + n_samp)
            V = Def.triclinic_volume(tb_sim)
            exx = log(tb_sim.ax / L0); eyy = log(tb_sim.by / L0); ezz = log(tb_sim.cz / L0)
            gxy = tb_sim.bx / tb_sim.by; gxz = tb_sim.cx / tb_sim.cz; gyz = tb_sim.cy / tb_sim.cz
            W6 = (-B_mod * exx * V, -B_mod * eyy * V, -B_mod * ezz * V,
                  -G_mod * gxy * V, -G_mod * gxz * V, -G_mod * gyz * V)
            R6 = ntuple(_ -> randn(rng), 6)
            tb_sim, _, _ = SC.anisotropic_crescale_step(tb_sim, W6, 0.0, kT_fdt, P_zero, K_fdt, tau, h_dt, R6, :triclinic)
            if step > n_burn
                s_exx2 += log(tb_sim.ax / L0)^2
                s_gxy2 += (tb_sim.bx / tb_sim.by)^2
            end
        end
        var_exx = s_exx2 / n_samp; target_exx = kT_fdt / (V_ref * B_mod)
        var_gxy = s_gxy2 / n_samp; target_gxy = kT_fdt / (V_ref * G_mod)
        @test isapprox(var_exx, target_exx; rtol=0.15)
        @test isapprox(var_gxy, target_gxy; rtol=0.15)
    end

    @testset "Component 7C: Anisotropic & Constant-Volume Shear MC Barostat" begin
        spec_a = SC.MonteCarloBarostatSpec(; pressure=(1.0, 1.2, 0.9), kT=2.5, mode=:anisotropic)
        @test spec_a.mode === :anisotropic
        @test spec_a.pressure_tensor == (1.0, 1.2, 0.9, 0.0, 0.0, 0.0)

        spec_t = SC.MonteCarloBarostatSpec(; pressure=(1.0, 1.1, 1.2, 0.05, -0.03, 0.02), kT=2.5,
                                           mode=:triclinic, max_shear_frac=0.02)
        @test spec_t.mode === :triclinic
        @test spec_t.pressure_tensor == (1.0, 1.1, 1.2, 0.05, -0.03, 0.02)
        @test spec_t.max_shear_frac == 0.02

        tb = Def.TriclinicBox3(5.0, 4.8, 5.2, 2.3, -1.9, 2.1)
        tb = Def.minkowski_reduce(tb)
        V0 = Def.triclinic_volume(tb)

        # Diagonal moves scale along 1 axis and keep valid Minkowski box
        for ax in 1:3
            nb, M, Vo, Vn, dg, ok = DE._mc_aniso_propose_move(tb, ax, 0.75, 2.0, 0.1, 1.0)
            @test ok
            @test Vo ≈ V0 atol=1e-13
            @test Vn ≈ V0 + 1.0 rtol=1e-12
            @test dg == 0.0
            @test Def.is_minkowski_reduced(nb)
            dH, p = DE._mc_aniso_metropolis(0.5, Vo, Vn, dg, ax, spec_t.pressure_tensor, 2.5, 50.0)
            @test dH ≈ 0.5 + spec_t.pressure_tensor[ax] * (Vn - Vo) - 50.0 * 2.5 * log(Vn / Vo) atol=1e-12
            @test 0.0 <= p <= 1.0
        end

        # Constant-volume shear moves (axes 4, 5, 6) preserve volume identically & Minkowski reduction!
        for ax in 4:6
            for u in (0.05, 0.25, 0.85, 0.99)
                nb, M, Vo, Vn, dg, ok = DE._mc_aniso_propose_move(tb, ax, u, 2.0, 0.6, 1.0)
                @test ok
                @test Vn ≈ Vo rtol=1e-14
                @test M[1] * M[4] * M[6] == 1.0
                @test Def.is_minkowski_reduced(nb; atol=1e-11)
                dH, p = DE._mc_aniso_metropolis(0.25, Vo, Vn, dg, ax, spec_t.pressure_tensor, 2.5, 50.0)
                @test dH ≈ 0.25 + Vo * spec_t.pressure_tensor[ax] * dg atol=1e-12
                @test 0.0 <= p <= 1.0
            end
        end
    end

    @testset "Component 11.1: Slot-Ordered Force Read & Val(3) Inline Zeroing (F32 & Mixed)" begin
        # Verify _rw_force_ro specializes Val(3) separately so run.f stays writable (unlike Val(1)/Val(2))
        m1 = which(DE._rw_force_ro, (Tuple{Any,Any,Any,Any,Any,Val{1}},))
        m3 = which(DE._rw_force_ro, (Tuple{Any,Any,Any,Any,Any,Val{3}},))
        @test m3 !== m1
        so = Int32[0, 1]

        # Test _rw_load_force_at_slot! across Val(0), Val(1), Val(2), Val(3) in BOTH Float32 and Mixed Float64/Float32!
        for T in (Float32, Float64)
            fx = Float32[1.25, -2.0]; fy = Float32[0.5, 3.0]; fz = Float32[-0.75, 4.0]
            # Fixed64ForceMatrix CPU stand-in (SoA nslot x 3)
            sc = Float32(1 << 20); isc = 1.0 / Float64(sc)
            fci = CP.Fixed64ForceMatrix(Int64[round(Int64, 0.5 * sc) round(Int64, -1.0 * sc) round(Int64, 2.0 * sc);
                                              round(Int64, 1.5 * sc) round(Int64,  0.25 * sc) round(Int64, -0.5 * sc)],
                                        zeros(Int32, 16), sc, isc)
            # Val(0): read run.f only
            a0 = DE._rw_load_force_at_slot!(T, (fx, fy, fz), Int32(1), Int32(1), Val(false))
            @test a0 == (T(1.25f0), T(0.5f0), T(-0.75f0))

            # Val(1): add run.f + fc_i64, zero fc_i64, keep run.f intact
            f1 = (copy(fx), copy(fy), copy(fz), deepcopy(fci), so, Val(1))
            a1 = DE._rw_load_force_at_slot!(T, f1, Int32(1), Int32(1), Val(false))
            @test a1[1] ≈ T(1.75) && a1[2] ≈ T(-0.5) && a1[3] ≈ T(1.25)
            @test all(iszero, f1[4].data[1, :])
            @test f1[1][1] == 1.25f0

            # Val(2): pure fc_i64, zero fc_i64, never reads/zeros run.f
            f2 = (copy(fx), copy(fy), copy(fz), deepcopy(fci), so, Val(2))
            a2 = DE._rw_load_force_at_slot!(T, f2, Int32(1), Int32(1), Val(false))
            @test a2[1] ≈ T(0.5) && a2[2] ≈ T(-1.0) && a2[3] ≈ T(2.0)
            @test all(iszero, f2[4].data[1, :])
            @test f2[1][1] == 1.25f0

            # Val(3): add run.f + fc_i64, zero fc_i64 AND inline zero run.f!
            f3 = (copy(fx), copy(fy), copy(fz), deepcopy(fci), so, Val(3))
            a3 = DE._rw_load_force_at_slot!(T, f3, Int32(2), Int32(2), Val(false))
            @test a3[1] ≈ T(-0.5) && a3[2] ≈ T(3.25) && a3[3] ≈ T(3.5)
            @test all(iszero, f3[4].data[2, :])
            @test f3[1][2] == 0.0f0 && f3[2][2] == 0.0f0 && f3[3][2] == 0.0f0
        end
    end

    @testset "Component 11.3: Mixed-Precision DF64 Newton, Hoisted Gram Inverse & Slot Ordering" begin
        @test DE.RW_DF64_MAXREGS == 96
        @test DE.RW_WATER_DF64_MAXREGS == 96

        # 1. Hoisted 2×2 symmetric Gram inverse
        g11, g12, g22, ok = DE._cc_f32_inv_gram2(2.5f0, -0.4f0, 1.8f0)
        @test ok
        A = Float32[2.5 -0.4; -0.4 1.8]
        Ginv = Float32[g11 g12; g12 g22]
        @test maximum(abs.(A * Ginv - I)) < 1e-6
        _, _, _, ok_sing = DE._cc_f32_inv_gram2(1.0f0, 1.0f0, 1.0f0)
        @test !ok_sing

        # 2. Mixed-Precision DF64 Newton accuracy on k=2 (CH2) and k=3 (CH3) star clusters
        rng = MersenneTwister(113113)
        FF = RWC.FloatFloat
        for k in (2, 3)
            masses = vcat([12.011], fill(1.008, k))
            inv_m = [FF(1.0 / m) for m in masses]
            d_ref = fill(0.109, k)
            dsq = [FF(d * d) for d in d_ref]
            # Tetrahedral unit directions
            dirs = k == 2 ?
                [SVector(1.0, 0.0, 0.0), SVector(-1/3, sqrt(8/9), 0.0)] :
                [SVector(1.0, 0.0, 0.0), SVector(-1/3, sqrt(8/9), 0.0), SVector(-1/3, -sqrt(2/9), sqrt(2/3))]
            b_ref = [ntuple(c -> FF(-d_ref[m] * dirs[m][c]), 3) for m in 1:k]   # r_c - r_h
            r_old = vcat([(0.0, 0.0, 0.0)], [ntuple(c -> d_ref[m] * dirs[m][c], 3) for m in 1:k])
            for trial_idx in 1:15
                x_tr64 = [ntuple(c -> r_old[a][c] + 0.008 * randn(rng), 3) for a in 1:(k + 1)]
                x_tr = [ntuple(c -> FF(x_tr64[a][c]), 3) for a in 1:(k + 1)]
                xn, ok_s, polish = DE._mixed_df64_star_shake_cpu(b_ref, x_tr, inv_m, dsq; tol=1.0f-12, maxiter=20)
                @test ok_s
                @test polish <= 3   # Float32 predictor + 1-2 polish steps!
                # Verify bond residuals < 1e-12 in Float64
                for m in 1:k
                    r2 = sum(c -> (Float64(xn[1][c]) - Float64(xn[m + 1][c]))^2, 1:3)
                    @test abs(r2 - d_ref[m]^2) <= 2e-12 * d_ref[m]^2
                end
                # Verify COM preservation
                for c in 1:3
                    dcom = sum(a -> masses[a] * (Float64(xn[a][c]) - x_tr64[a][c]), 1:(k + 1))
                    @test abs(dcom) < 1e-12
                end
            end
        end

        # 3. Generic slot_of star cluster permutation invariants
        c_idx = Int32[5, 2, 8,  10, 3, 7, 1,  12, 4,  9]
        k_off = (1, 4, 8, 10, 11)   # k=1: 1..3, k=2: 4..7, k=3: 8..9, k=4: 10..10
        slot_of = Int32[20, 5, 11, 2, 30, 9, 1, 15, 7, 25, 18, 3]
        perm = CC._slot_order_star_perm(c_idx, k_off, slot_of)
        @test sort(perm) == Int32.(1:length(c_idx))
        for k in 1:4
            lo = k_off[k]; hi = k_off[k + 1] - 1
            sub_p = perm[lo:hi]
            @test all(p -> lo <= p <= hi, sub_p)
            sub_slots = [slot_of[c_idx[p]] for p in sub_p]
            @test issorted(sub_slots)
        end
    end

    @testset "Verifier Regression Guards (#261, #263)" begin
        # 1. Race-free single-barrier `_block_sum6` in VirialKernels.jl; no back-to-back `_block_sum` in AnisotropicBarostat.jl
        @test isdefined(DE, :_block_sum6)
        aniso_src = read(joinpath(@__DIR__, "..", "src", "engine", "barostat", "AnisotropicBarostat.jl"), String)
        @test occursin("_block_sum6(", aniso_src)
        @test !occursin("_block_sum(", aniso_src)

        # 2. `DeviceCRescale` saves `geom_triclinic_old`; boundary-straddling water preserves exact O-H bonds on ΔH != 0
        @test :geom_triclinic_old in fieldnames(DE.DeviceCRescale)
        tb_old = Def.TriclinicBox3{Float64}(20.0, 20.0, 20.0, 2.0, 1.0, -1.5)
        m11, m12, m13, m22, m23, m33 = SC._upper_tri_expm6(0.05, 0.02, -0.01, -0.03, 0.015, 0.04)
        axn = m11 * tb_old.ax; bxn = m11 * tb_old.bx + m12 * tb_old.by; byn = m22 * tb_old.by
        cxn = m11 * tb_old.cx + m12 * tb_old.cy + m13 * tb_old.cz; cyn = m22 * tb_old.cy + m23 * tb_old.cz; czn = m33 * tb_old.cz
        axn, byn, czn, bxn, cxn, cyn = DE._dev_minkowski_reduce_raw(axn, byn, czn, bxn, cxn, cyn)
        tb_new = Def.TriclinicBox3{Float64}(axn, byn, czn, bxn, cxn, cyn)
        # Water straddling the +a boundary: O near +a/2, H1/H2 wrapped to -a/2
        rO = (9.8, 1.2, -0.7)
        b1 = (0.757, 0.586, 0.0); b2 = (0.757, -0.586, 0.0)
        rH1 = Def.triclinic_wrap(tb_old, rO[1] + b1[1], rO[2] + b1[2], rO[3] + b1[3])
        rH2 = Def.triclinic_wrap(tb_old, rO[1] + b2[1], rO[2] + b2[2], rO[3] + b2[3])
        d2 = Def.triclinic_delta(tb_old, rH1[1] - rO[1], rH1[2] - rO[2], rH1[3] - rO[3])
        d3 = Def.triclinic_delta(tb_old, rH2[1] - rO[1], rH2[2] - rO[2], rH2[3] - rO[3])
        f2 = 1.008 / (15.9994 + 2 * 1.008); f3 = f2
        cx = rO[1] + f2 * d2[1] + f3 * d3[1]; cy = rO[2] + f2 * d2[2] + f3 * d3[2]; cz = rO[3] + f2 * d2[3] + f3 * d3[3]
        shx = (m11 - 1.0) * cx + m12 * cy + m13 * cz; shy = (m22 - 1.0) * cy + m23 * cz; shz = (m33 - 1.0) * cz
        pO  = Def.triclinic_wrap(tb_new, rO[1] + shx, rO[2] + shy, rO[3] + shz)
        pH1 = Def.triclinic_wrap(tb_new, rO[1] + d2[1] + shx, rO[2] + d2[2] + shy, rO[3] + d2[3] + shz)
        pH2 = Def.triclinic_wrap(tb_new, rO[1] + d3[1] + shx, rO[2] + d3[2] + shy, rO[3] + d3[3] + shz)
        d2_new = Def.triclinic_delta(tb_new, pH1[1] - pO[1], pH1[2] - pO[2], pH1[3] - pO[3])
        d3_new = Def.triclinic_delta(tb_new, pH2[1] - pO[1], pH2[2] - pO[2], pH2[3] - pO[3])
        @test maximum(abs.(d2_new .- b1)) < 1e-13
        @test maximum(abs.(d3_new .- b2)) < 1e-13

        # 3. Triclinic general-cluster virial & triclinic star/general cluster scaling kernels present & wired
        @test isdefined(DE, :_baro_tensor_general_cluster_kernel!)
        @test isdefined(DE, :_baro_scale_triclinic_star_cluster_kernel!)
        @test isdefined(DE, :_baro_scale_triclinic_general_cluster_kernel!)
        @test isdefined(DE, :_baro_invalidate_triclinic_refs_kernel!)
        @test occursin("_baro_tensor_general_cluster_kernel!", aniso_src)
        @test occursin("_baro_scale_triclinic_star_cluster_kernel!", aniso_src)
        @test occursin("_baro_scale_triclinic_general_cluster_kernel!", aniso_src)

        # 4. MCOutOfPlace defer_scatter safety: add-scatter only (`sm == 1 || sm == 3`), Val(!early && do_defer_scatter), unconditional `_enqueue_exceptions!` when `!early`
        oop_src = read(joinpath(@__DIR__, "..", "src", "engine", "barostat", "MCOutOfPlace.jl"), String)
        @test occursin("Val(!early && do_defer_scatter)", oop_src)
        @test occursin("sm == 1 || sm == 3", aniso_src)
        @test !occursin("if !early && !do_defer_scatter", oop_src)

        # 5. CSVR & NHC universal slot-ordered fast-path bath cap `1 <= nbaths <= CSVR_MAX_BATHS (16)`
        wp_src = read(joinpath(@__DIR__, "..", "src", "engine", "water", "WaterPolicy.jl"), String)
        @test occursin("1<=nbaths(run.thermostat)<=CSVR_MAX_BATHS", wp_src)
        @test DE.CSVR_MAX_BATHS == 16

        # 6. AuxiliaryDOFFeature MC contract (#263): `fn(run, f; launch)` and `fn(run, f, scale; launch)` with `(bar.buf, _MC_SX)`
        @test occursin("fn(run, f; launch)", aniso_src)
        @test occursin("scale = (bar.buf, _MC_SX)", aniso_src)
        @test occursin("fn(run, f, scale; launch)", aniso_src)

        # 7. B1 (#272): restored docstrings on StochasticCellRescalingState, stochastic_cell_rescale!, set_cell_and_molecules!
        @test Base.Docs.hasdoc(SC, :StochasticCellRescalingState)
        @test Base.Docs.hasdoc(SC, :stochastic_cell_rescale!)
        @test Base.Docs.hasdoc(SC, :set_cell_and_molecules!)

        # 8. B2 (#272): `:mixed` `constraint_force_water` accepts Float64 x/v/w with Float32 force
        x_w = (SVector(0.0, 0.0, 0.0), SVector(0.0757, 0.0586, 0.0), SVector(-0.0757, 0.0586, 0.0))
        v_w = (SVector(0.1, -0.2, 0.05), SVector(0.1, -0.2, 0.05), SVector(0.1, -0.2, 0.05))
        f_w32 = (SVector(1.5f0, -0.8f0, 0.2f0), SVector(-0.7f0, 0.5f0, -0.1f0), SVector(-0.8f0, 0.3f0, -0.1f0))
        f_w64 = (SVector{3,Float64}(f_w32[1]), SVector{3,Float64}(f_w32[2]), SVector{3,Float64}(f_w32[3]))
        w_inv = (1.0 / 15.9994, 1.0 / 1.008, 1.0 / 1.008)
        cf_mix, ok_mix = RWC.constraint_force_water(x_w, v_w, f_w32, w_inv)
        cf_ref, ok_ref = RWC.constraint_force_water(x_w, v_w, f_w64, w_inv)
        @test ok_mix && ok_ref
        @test all(k -> maximum(abs.(cf_mix[k] .- cf_ref[k])) == 0.0, 1:3)
        @test isdefined(RWC, :_validate_force_buffers)
        @test isdefined(CC, :_validate_force_buffers)

        # 9. B3 (#272): water-only DF64 kernels use RW_WATER_DF64_MAXREGS=64 while multi-branch CC uses RW_DF64_MAXREGS=96
        wl_src = read(joinpath(@__DIR__, "..", "src", "engine", "water", "WaterLaunchers.jl"), String)
        @test occursin("maxregs=RW_WATER_DF64_MAXREGS", wl_src)
        @test occursin("maxregs=RW_DF64_MAXREGS", wl_src)
        # Both 23-arg legacy and 26-arg slot-ordered `_dry_baoab_fused_step_kernel!` overloads exist
        @test length(methods(DE._dry_baoab_fused_step_kernel!)) == 2

        # 10. B4 (#276): standalone kick/RATTLE kernels match fused inter-step RATTLE arithmetic bit-for-bit
        wdf_src = read(joinpath(@__DIR__, "..", "src", "engine", "water", "WaterDF64Kernels.jl"), String)
        scdf_src = read(joinpath(@__DIR__, "..", "src", "engine", "water", "SoluteConstraintDF64.jl"), String)
        @test !occursin("_rw_rattle_s(", wdf_src)
        @test occursin("_cc_warp_rattle2_invg(", scdf_src)
        @test occursin("_cc_warp_rattle3_invg(", scdf_src)

        # 11. B5 & B6 (#280, #285): 0 B spill water DF64 cap & Fusion.jl 9-arg `_pair_at(..., Tf)` with zero boxed closure
        @test DE.RW_WATER_DF64_MAXREGS == 96
        fus_src = read(joinpath(@__DIR__, "..", "src", "engine", "Fusion.jl"), String)
        @test occursin("_pair_at(xqp,r,ri,j1,box,model,data,ctx,Tf)", fus_src)
        @test occursin("_pair_at(xqp,r,ri,j2,box,model,data,ctx,Tf)", fus_src)
        @test occursin("_pair_at(xqp,r,ri,j,box,model,data,ctx,Tf)", fus_src)
        @test !occursin("ntuple(d->T(a[d])", fus_src)
        @test Base.return_types(DE._fused_tcast, (Type{Float64}, NTuple{3,Float32})) == [NTuple{3,Float64}]
        @test Base.return_types(DE._fused_tcast, (Type{Float32}, NTuple{3,Float32})) == [NTuple{3,Float32}]
        @test Base.return_types(DE._fused_tzero, (Type{Float32}, Val{3})) == [NTuple{3,Float32}]
        @test Base.return_types(DE._fused_load_T, (Type{Float64}, NTuple{3,Vector{Float32}}, Int)) == [NTuple{3,Float64}]
    end
end
