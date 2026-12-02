using Test
using Random
using CUDA
using ParticleDynamics
const ES = ParticleDynamics.Electrostatics
const SC = ParticleDynamics.SimulationCore

@testset "Fewest-PSWF C² Splits & B₂*g SI Windows (GPU)" begin
    function _eval_coulomb(R::Matrix{Float64}, q::Vector{Float64}, box::NTuple{3,Float64},
                           force; T::Type=Float64)
        N = length(q)
        st = build_simulation(; N=N, box=box, nonbonded=:lj, epsilon=0.0, sigma=0.3, cutoff=force.real_cutoff,
                              skin=0.1, cap=Int32(256), precision=T === Float64 ? :f64 : :f32,
                              spatial_reorder=false, use_neighborlist=false, nonbonded_backend=:cluster,
                              charges=q, dt=1e-4)
        copyto!(st.rx, T.(R[1, :])); copyto!(st.ry, T.(R[2, :])); copyto!(st.rz, T.(R[3, :]))
        attach_electrostatics!(st, electrostatics_spec(force, T))
        SC.evaluate_forces_into_f!(st, true)
        F = vcat(Float64.(Array(st.fx))', Float64.(Array(st.fy))', Float64.(Array(st.fz))')
        return electrostatic_energy(st).total, F, st.electrostatics
    end

    @testset "1. Coulomb Ewald Parity, Large-Box Stability & Monotone Grid Refinement" begin
        rng = MersenneTwister(202612)
        rc = 1.0
        # Test constant particle density ρ = 0.59 across L = 6 (N = 128) and L = 12 (N = 1024)
        for (Lval, N) in ((6.0, 128), (12.0, 1024))
            box = (Lval, Lval, Lval)
            q = randn(rng, N); q .-= sum(q) / N
            R = rand(rng, 3, N) .* Lval
            # Independent analytic Float64 Ewald reference (PME alpha=4.2, order=8, h=1/12: < 3e-9 real & recip)
            ref_n = round(Int, Lval * 12)
            Eref, Fref, _ = _eval_coulomb(R, q, box,
                PME(coulomb_prefactor=1.0, real_cutoff=rc, alpha=4.2, order=8, mesh=(ref_n, ref_n, ref_n)); T=Float64)
            fnorm = sqrt(sum(abs2, Fref))

            for tol in (1e-3, 1e-4, 1e-5)
                E, F, solver = _eval_coulomb(R, q, box,
                    ESP(coulomb_prefactor=1.0, real_cutoff=rc, tolerance=tol, continuity=:c2); T=Float64)
                err = sqrt(sum(abs2, F .- Fref)) / fnorm
                @test err <= 2.5 * tol
                @test abs(E - Eref) / max(abs(Eref), 1.0) <= 5.0 * tol
            end

            # Monotone refinement under dipole-conserving B₂*g (Proposition 4.4 of arXiv:2611.23737)
            if Lval == 6.0
                errs = Float64[]
                for K in (24, 32, 40)
                    _, F, _ = _eval_coulomb(R, q, box,
                        ESP(coulomb_prefactor=1.0, real_cutoff=rc, tolerance=1e-5, continuity=:c2, order=5, mesh=(K, K, K)); T=Float64)
                    push!(errs, sqrt(sum(abs2, F .- Fref)) / fnorm)
                end
                @test errs[2] < errs[1]
                @test errs[3] < errs[2]
                # Float32 parity at tol=1e-4, P=5
                _, F32, _ = _eval_coulomb(R, q, box,
                    ESP(coulomb_prefactor=1.0, real_cutoff=rc, tolerance=1e-4, continuity=:c2, order=5); T=Float32)
                @test sqrt(sum(abs2, F32 .- Fref)) / fnorm < 2.0e-4
            end
        end
    end

    @testset "2. Energy-Force Gradient & Virial Self-Consistency (Coulomb + Dispersion)" begin
        rng = MersenneTwister(202613)
        N = 64
        box = (5.0, 5.2, 5.4)
        R = rand(rng, 3, N) .* [box[1], box[2], box[3]]
        q = randn(rng, N); q .-= sum(q) / N
        rc = 1.0
        st = build_simulation(; N=N, box=box, nonbonded=:lj, epsilon=0.65, sigma=0.3166, cutoff=rc,
                              skin=0.15, cap=Int32(256), precision=:f64, spatial_reorder=false,
                              use_neighborlist=false, nonbonded_backend=:cluster, charges=q, dt=1e-4)
        copyto!(st.rx, R[1, :]); copyto!(st.ry, R[2, :]); copyto!(st.rz, R[3, :])
        espec = electrostatics_spec(ESP(coulomb_prefactor=138.935458, real_cutoff=rc, tolerance=1e-4, continuity=:c2, order=5, mesh=(32, 32, 32)), Float64)
        dspec = dispersion_spec(DispersionESP(real_cutoff=rc, tolerance=1e-4, order=5, window_shape=espec.window.shape, mesh=(32, 32, 32)), Float64)
        attach_electrostatics!(st, espec)
        attach_dispersion!(st, dspec)
        @test ES.dual_mesh_compatible(st.electrostatics, st.dispersion)

        SC.evaluate_forces_into_f!(st, true)
        U0 = total_potential_energy(st)
        F0 = (Array(st.fx)[1], Array(st.fy)[1], Array(st.fz)[1])
        W0 = total_virial_trace(st)

        # Finite-difference force check on particle 1
        h = 1e-6
        for (d, arr) in ((1, st.rx), (2, st.ry), (3, st.rz))
            r0 = copy(Array(arr))
            rp = copy(r0); rp[1] += h; copyto!(arr, rp)
            SC.evaluate_forces_into_f!(st, true); Up = total_potential_energy(st)
            rm = copy(r0); rm[1] -= h; copyto!(arr, rm)
            SC.evaluate_forces_into_f!(st, true); Um = total_potential_energy(st)
            copyto!(arr, r0)
            @test isapprox(F0[d], -(Up - Um) / (2h); rtol=1e-6)
        end

        # Isotropic volume-strain virial check: W = -3 V dU/dV = -L dU/dL
        eps_v = 1e-5
        function eval_scaled(s)
            box_s = ntuple(d -> s * box[d], 3)
            set_cell_and_positions!(st, box_s)
            SC.evaluate_forces_into_f!(st, true)
            return total_potential_energy(st)
        end
        Up = eval_scaled(1.0 + eps_v)
        # Restore unscaled box before evaluating 1 - eps_v
        set_cell_and_positions!(st, box)
        Um = eval_scaled(1.0 - eps_v)
        @test isapprox(W0, -(Up - Um) / (2 * eps_v); rtol=1e-5)
    end

    @testset "3. Dual-Mesh Fusion Parity & Device Influence Refresh (P = 4, 5, 6; Float32 & Float64)" begin
        rng = MersenneTwister(202614)
        N = 256
        box = (5.0, 5.0, 5.0)
        R = rand(rng, 3, N) .* 5.0
        q = randn(rng, N); q .-= sum(q) / N
        rc = 0.8
        for T in (Float32, Float64), P in (4, 5, 6)
            mesh = (32, 32, 32)
            st_dual = build_simulation(; N=N, box=box, nonbonded=:lj, epsilon=0.65, sigma=0.3166, cutoff=rc,
                                       skin=0.1, cap=Int32(256), precision=T === Float64 ? :f64 : :f32,
                                       spatial_reorder=false, use_neighborlist=false, nonbonded_backend=:cluster,
                                       charges=q, dt=1e-4)
            copyto!(st_dual.rx, T.(R[1, :])); copyto!(st_dual.ry, T.(R[2, :])); copyto!(st_dual.rz, T.(R[3, :]))
            espec = electrostatics_spec(ESP(coulomb_prefactor=138.935458, real_cutoff=rc, tolerance=1e-4, continuity=:c2, order=P, mesh=mesh), T)
            dspec = dispersion_spec(DispersionESP(real_cutoff=rc, tolerance=1e-4, order=P, window_shape=espec.window.shape, mesh=mesh), T)
            attach_electrostatics!(st_dual, espec)
            attach_dispersion!(st_dual, dspec)
            @test ES.dual_mesh_compatible(st_dual.electrostatics, st_dual.dispersion)
            SC.evaluate_forces_into_f!(st_dual, true)
            Fd = vcat(Float64.(Array(st_dual.fx))', Float64.(Array(st_dual.fy))', Float64.(Array(st_dual.fz))')
            Ud = total_potential_energy(st_dual)

            # Separate (non-fused) reference via smem_mesh=false on dispersion so dual_mesh_compatible is false
            s6_host = Array(st_dual.dispersion_s6)[Array(st_dual.typeid)]
            st_dual.dispersion = ES.DispersionSolver(dspec, T, box, s6_host, Tuple{Int32,Int32,Float64}[], collect(1:N); smem_mesh=false)
            @test !ES.dual_mesh_compatible(st_dual.electrostatics, st_dual.dispersion)
            SC.invalidate_forces!(st_dual)
            SC.evaluate_forces_into_f!(st_dual, true)
            Fs = vcat(Float64.(Array(st_dual.fx))', Float64.(Array(st_dual.fy))', Float64.(Array(st_dual.fz))')
            Us = total_potential_energy(st_dual)
            rtol = T === Float32 ? 2e-5 : 1e-11
            @test sqrt(sum(abs2, Fd .- Fs)) / sqrt(sum(abs2, Fs)) < rtol
            @test abs(Ud - Us) / max(abs(Us), 1.0) < rtol

            # Device-resident influence refresh parity (used by NPT barostats, including :c2fast)
            if T === Float32 && P == 5
                sq = st_dual.electrostatics
                sd = st_dual.dispersion
                Gq_ref = Array(sq.ws.G); Vq_ref = Array(sq.ws.Vc)
                Gd_ref = Array(sd.ws.G); Vd_ref = Array(sd.ws.Vc)
                geom = CuArray(Float32[box[1], box[2], box[3]])
                ES.device_influence!(sq, geom; virial_mode=:full)
                ES.device_dispersion_influence!(sd, geom; virial_mode=:full)
                CUDA.synchronize()
                @test maximum(abs.(Array(sq.ws.G) .- Gq_ref)) / maximum(abs.(Gq_ref)) < 1e-5
                @test maximum(abs.(Array(sd.ws.G) .- Gd_ref)) / maximum(abs.(Gd_ref)) < 1e-4
            end
        end
    end

    @testset "4. Two-Argon 1/r⁶ Dispersion Long-Range Horizon & NVE Conservation" begin
        # Two Argon atoms at r = 2.5 nm (well beyond rc = 1.0 nm) in L = 10 nm cubic box
        L = (10.0, 10.0, 10.0)
        rc = 1.0; eps_ar = 0.996; sig_ar = 0.3405
        c6 = 4.0 * eps_ar * sig_ar^6
        r_test = 2.5
        # Direct periodic 1/r⁶ force reference along x
        f_ref = 0.0
        for mx in -4:4, my in -4:4, mz in -4:4
            dx = r_test + mx * 10.0; dy = my * 10.0; dz = mz * 10.0
            r2 = dx^2 + dy^2 + dz^2
            f_ref += -6.0 * c6 * dx / (r2^4)
        end
        st = build_simulation(; N=2, box=L, nonbonded=:lj, epsilon=eps_ar, sigma=sig_ar, cutoff=rc,
                              skin=0.1, cap=Int32(32), precision=:f64, spatial_reorder=false,
                              use_neighborlist=false, nonbonded_backend=:cluster, dt=1e-3)
        attach_dispersion!(st, dispersion_spec(DispersionESP(real_cutoff=rc, tolerance=1e-4), Float64))
        max_rel = 0.0
        h_grid = 10.0 / ES.solver_mesh(st.dispersion)[1]
        for k in 0:7
            ph = (k / 8.0) * h_grid
            copyto!(st.rx, [ph, ph + r_test]); copyto!(st.ry, [ph, ph]); copyto!(st.rz, [ph, ph])
            SC.evaluate_forces_into_f!(st, false)
            fx2 = Array(st.fx)[2]
            max_rel = max(max_rel, abs(fx2 - f_ref) / abs(f_ref))
        end
        @test max_rel < 0.05   # < 5% at 2.5 nm across all 8 sub-grid phases (vs 47.5% in v1.0.5!)

        # Short NVE energy conservation test on charged LJ fluid (Float64)
        rng = MersenneTwister(202615)
        cfg = fcc_random_3d(256, 0.34, 0.35; T=Float64)
        q_lj = [isodd(i) ? 0.5 : -0.5 for i in 1:256]
        st_nve = build_simulation(; N=256, box=cfg.box, nonbonded=:lj, epsilon=0.5, sigma=0.34, cutoff=1.0,
                                  skin=0.15, cap=Int32(256), precision=:f64, nonbonded_backend=:cluster,
                                  charges=q_lj, dt=1e-3)
        copyto!(st_nve.rx, [p[1] for p in cfg.positions])
        copyto!(st_nve.ry, [p[2] for p in cfg.positions])
        copyto!(st_nve.rz, [p[3] for p in cfg.positions])
        v = randn(rng, 3, 256) .* 0.3; v .-= sum(v; dims=2) ./ 256
        copyto!(st_nve.vx, v[1, :]); copyto!(st_nve.vy, v[2, :]); copyto!(st_nve.vz, v[3, :])
        attach_electrostatics!(st_nve, electrostatics_spec(ESP(coulomb_prefactor=2.0, real_cutoff=1.0, tolerance=1e-4, continuity=:c2), Float64))
        attach_dispersion!(st_nve, dispersion_spec(DispersionESP(real_cutoff=1.0, tolerance=1e-4), Float64))
        # Short warmup so the initial random-charge FCC lattice relaxes before measuring NVE drift
        step_many!(st_nve, nve(st_nve; dt=5e-4), 5e-4, 100)
        SC.evaluate_forces_into_f!(st_nve, true)
        E0 = total_potential_energy(st_nve) + total_kinetic_energy(st_nve)
        step_many!(st_nve, nve(st_nve; dt=5e-4), 5e-4, 1000)
        SC.evaluate_forces_into_f!(st_nve, true)
        E1 = total_potential_energy(st_nve) + total_kinetic_energy(st_nve)
        @test abs(E1 - E0) / max(abs(E0), 1.0) < 1e-4
    end

    @testset "5. Zero Extra PTX .local Spill on ProlatePiecewiseStencil" begin
        K32 = Int32(32)
        N = 256
        g = CUDA.zeros(Float32, 32^3)
        posq = CUDA.fill((0.0f0, 0.0f0, 0.0f0, 0.0f0), N)
        perm = CuArray(Int32.(1:N)); nsup = CuArray(Int32[N ÷ 64])
        fx = CUDA.zeros(Float32, N); fy = CUDA.zeros(Float32, N); fz = CUDA.zeros(Float32, N); ep = CUDA.zeros(Float32, N)
        box = (5.0f0, 5.0f0, 5.0f0)
        for P in (4, 5)
            st_poly = ES.device_stencil(ES.C2ProlateWindow(P, P == 4 ? 10.0 : 9.5), Float32)
            st_pw = ES.device_stencil(ES.B2ProlateWindow(P, 1e-4), Float32)
            if P == 4
                kp = @cuda launch=false ES._spread_p4_tpa1_posq_supercluster_kernel!(g, posq, nsup, box, K32, K32, K32, st_poly, nothing, Val(ES.SPREAD_P4_TILE_CAP_F32))
                kw = @cuda launch=false ES._spread_p4_tpa1_posq_supercluster_kernel!(g, posq, nsup, box, K32, K32, K32, st_pw, nothing, Val(ES.SPREAD_P4_TILE_CAP_F32))
            else
                kp = @cuda launch=false ES._spread_p5_posq_supercluster_kernel!(g, posq, nsup, box, K32, K32, K32, st_poly, nothing, Val(ES.SPREAD_P4_LARGE_TILE_CAP_F32))
                kw = @cuda launch=false ES._spread_p5_posq_supercluster_kernel!(g, posq, nsup, box, K32, K32, K32, st_pw, nothing, Val(ES.SPREAD_P4_LARGE_TILE_CAP_F32))
            end
            gp = @cuda launch=false ES._gather_ad_lines_posq_smem_kernel!(fx, fy, fz, ep, posq, perm, nsup, g, box, K32, K32, K32, st_poly, 0.0, nothing, Val(ES.GATHER_TILE_CAP_F32), Val(false), Val(true))
            gw = @cuda launch=false ES._gather_ad_lines_posq_smem_kernel!(fx, fy, fz, ep, posq, perm, nsup, g, box, K32, K32, K32, st_pw, 0.0, nothing, Val(ES.GATHER_TILE_CAP_F32), Val(false), Val(true))
            @test CUDA.memory(kw).local <= CUDA.memory(kp).local
            @test CUDA.memory(gw).local <= CUDA.memory(gp).local
        end
    end
end
