module W2AutoTuneDualRCCPUChecks
# Thorough CPU verification for Wave 2 Track W2-AutoTune-DualRC:
#   - `verlet_buffer_skin` across nm, Å, and reduced LJ unit systems (exact dimensional scaling,
#     Páll & Hess (2013) Gaussian I₂(z) cancellation-free quadrature, monotonicity, prune_buffer, validation)
#   - `tune_pme_parameters` analytical mode across cubic & anisotropic boxes, all methods
#     (:c2_esp, :esp, :pme, :pppm), dispersion co-gridding, unit-system scaling, multi-order sweeps
#   - P = 5 stencil math (`_grid_cell_p5`, `_weights_p5_tpa1`, `_rot5`, fast mod-5, Int32 quantization bounds)
#   - Static source & constraint audit for `PairKernelsF32DualRC.jl`, `SpreadSmem.jl`, and `AutoTune.jl`
using Test, ParticleDynamics, Random

const WF = ParticleDynamics.Workflow
const ES = ParticleDynamics.Electrostatics

@testset "Wave 2 AutoTune & DualRC / P=5 CPU Suite" verbose=true begin

    @testset "1. verlet_buffer_skin: Páll & Hess (2013) Physics & Unit-System Invariance" begin
        # 1a. GROMACS nm / ps / amu / kJ mol⁻¹ (SPC/E water at 300 K)
        kT_nm = 0.008314462618 * 300.0   # 2.4943 kJ/mol
        dt_nm = 0.002                    # 2 fs
        m_w = 18.015                     # rigid water COM mass (amu)
        skin_nm = verlet_buffer_skin(kT=kT_nm, dt=dt_nm, min_mass=m_w, nstlist=40, tol=5e-3)
        skin_nm_sig = verlet_buffer_skin(kT=kT_nm, dt=dt_nm, min_mass=m_w, nstlist=40, tol=5e-3, max_sigma=0.3166)
        @test skin_nm isa Float64
        @test skin_nm_sig isa Float64
        @test 0.10 < skin_nm < 0.25
        @test 0.08 < skin_nm_sig <= skin_nm

        # 1b. Exact 10× length scaling: nm -> Å (AKMA-consistent time unit: τ_Å = 10 τ_nm at same E, M)
        # Check arbitrary dimensional rescaling: L -> γ L, E -> α E, M -> β M => dt -> γ √(β/α) dt
        for (gamma, alpha, beta) in ((10.0, 1.0, 1.0), (10.0, 1.0 / 4.184, 1.0), (2.5, 0.3, 4.0))
            dt_s = dt_nm * gamma * sqrt(beta / alpha)
            s_scaled = verlet_buffer_skin(kT=kT_nm * alpha, dt=dt_s, min_mass=m_w * beta, nstlist=40, tol=5e-3)
            s_scaled_sig = verlet_buffer_skin(kT=kT_nm * alpha, dt=dt_s, min_mass=m_w * beta,
                                              nstlist=40, tol=5e-3, max_sigma=0.3166 * gamma)
            @test isapprox(s_scaled, gamma * skin_nm; rtol=1e-12)
            @test isapprox(s_scaled_sig, gamma * skin_nm_sig; rtol=1e-12)
        end

        # 1c. Reduced Lennard-Jones units (kT=1, m=1, σ=1, dt=0.005)
        skin_lj20 = verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=20, tol=5e-3, max_sigma=1.0)
        skin_lj10 = verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=10, tol=5e-3, max_sigma=1.0)
        @test 0.25 < skin_lj20 < 0.75
        @test 0.10 < skin_lj10 < skin_lj20

        # 1d. Strict monotonicity across all physical parameters
        @test verlet_buffer_skin(kT=2.0, dt=0.005, min_mass=1.0, nstlist=20) >
              verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=20)
        @test verlet_buffer_skin(kT=1.0, dt=0.010, min_mass=1.0, nstlist=20) >
              verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=20)
        @test verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=40) >
              verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=20)
        @test verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=20) >
              verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=4.0, nstlist=20)
        @test verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=20, tol=1e-5) >
              verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=20, tol=5e-3)
        @test verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=20, max_sigma=0.5) >
              verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=20, max_sigma=2.0)
        @test verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=20, ndim=3) >
              verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=20, ndim=2) >
              verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=20, ndim=1)

        # 1e. Cancellation-free log I₂(z) continuity at z = 4.0 and extreme tight tolerances
        l_lo = WF._log_gaussian_i2(4.0 - 1e-9)
        l_hi = WF._log_gaussian_i2(4.0 + 1e-9)
        @test isapprox(l_lo, l_hi; atol=1e-7)
        for z in (0.5, 2.0, 4.0, 6.0, 10.0, 15.0)
            @test isfinite(WF._log_gaussian_i2(z))
            @test WF._log_gaussian_i2(z + 0.5) < WF._log_gaussian_i2(z)
        end
        s_tight = verlet_buffer_skin(kT=kT_nm, dt=dt_nm, min_mass=1.008, nstlist=20, tol=1e-12)
        @test isfinite(s_tight) && s_tight > skin_nm

        # 1f. Details mode & recommended prune_buffer
        det = verlet_buffer_skin(kT=kT_nm, dt=dt_nm, min_mass=m_w, nstlist=50, tol=5e-3, details=true)
        @test isapprox(det.skin, verlet_buffer_skin(kT=kT_nm, dt=dt_nm, min_mass=m_w, nstlist=50, tol=5e-3); rtol=1e-15)
        @test 0.0 < det.prune_buffer < det.skin
        @test det.nstprune == 10
        @test det.z_factor >= 1.0 && det.sigma_pair > 0.0
        det2 = verlet_buffer_skin(kT=kT_nm, dt=dt_nm, min_mass=m_w, nstlist=50, nstprune=5, details=true)
        @test det2.nstprune == 5 && det2.prune_buffer < det.prune_buffer

        # 1g. Argument validation
        @test_throws ArgumentError verlet_buffer_skin(kT=0.0, dt=0.002, min_mass=1.0, nstlist=10)
        @test_throws ArgumentError verlet_buffer_skin(kT=1.0, dt=-0.002, min_mass=1.0, nstlist=10)
        @test_throws ArgumentError verlet_buffer_skin(kT=1.0, dt=0.002, min_mass=0.0, nstlist=10)
        @test_throws ArgumentError verlet_buffer_skin(kT=1.0, dt=0.002, min_mass=1.0, nstlist=0)
        @test_throws ArgumentError verlet_buffer_skin(kT=1.0, dt=0.002, min_mass=1.0, nstlist=10, tol=0.0)
        @test_throws ArgumentError verlet_buffer_skin(kT=1.0, dt=0.002, min_mass=1.0, nstlist=10, tol=1.0)
        @test_throws ArgumentError verlet_buffer_skin(kT=1.0, dt=0.002, min_mass=1.0, nstlist=10, ndim=4)
        @test_throws ArgumentError verlet_buffer_skin(kT=1.0, dt=0.002, min_mass=1.0, nstlist=10, max_sigma=-1.0)
        @test_throws ArgumentError verlet_buffer_skin(kT=1.0, dt=0.002, min_mass=1.0, nstlist=10, nstprune=11, details=true)
    end

    @testset "2. tune_pme_parameters: Analytical Optimizer Across Boxes, Methods & Unit Systems" begin
        # Water-like neutral charge array
        N = 21_600
        q_w = Float64[i % 3 == 1 ? -0.8476 : 0.4238 for i in 1:N]
        box_cubic = (6.0, 6.0, 6.0)

        # 2a. All 4 supported methods on cubic nm box
        for (meth, ord) in ((:c2_esp, 4), (:c2_esp, 5), (:esp, 5), (:pme, 4), (:pppm, 5))
            res = tune_pme_parameters(box_cubic, N, q_w; tol=5e-4, order=ord, method=meth,
                                      coulomb_prefactor=138.935458)
            @test res.method === meth
            @test res.order == ord
            @test res.rc in (0.75, 0.85, 0.90, 1.00, 1.10, 1.20)
            @test 2.0 * res.rc < minimum(box_cubic)
            @test res.estimated_error <= 5e-4 + 1e-12
            @test res.time_ms === nothing
            @test res.dispersion_force === nothing
            @test all(k -> k >= ord && k <= 512, res.mesh)
            @test res.mesh[1] == res.mesh[2] == res.mesh[3]
            @test !isempty(res.candidates)
            @test issorted([c.estimated_cost for c in res.candidates])
            # Returned workflow descriptor must compile cleanly into a valid ElectrostaticsSpec
            spec = electrostatics_spec(res.force, Float32)
            @test ES.resolve_mesh(spec, box_cubic) == res.mesh
            if meth in (:pme, :pppm)
                @test res.alpha !== nothing && res.alpha > 0.0
                @test res.split_shape === nothing
            else
                @test res.split_shape !== nothing && res.split_shape > 0.0
                @test res.window_shape !== nothing && res.window_shape > 0.0
                @test res.alpha === nothing
            end
        end

        # 2b. Anisotropic orthorhombic box (3:1 aspect ratio)
        box_aniso = (4.0, 6.0, 12.0)
        for meth in (:c2_esp, :pme)
            res = tune_pme_parameters(box_aniso, N, q_w; tol=5e-4, order=4, method=meth,
                                      coulomb_prefactor=138.935458)
            @test res.mesh[1] < res.mesh[2] < res.mesh[3]
            @test res.estimated_error <= 5e-4 + 1e-12
            hs = ntuple(d -> box_aniso[d] / res.mesh[d], 3)
            @test maximum(hs) / minimum(hs) < 1.35
            spec = electrostatics_spec(res.force, Float32)
            @test ES.resolve_mesh(spec, box_aniso) == res.mesh
        end

        # 2c. Exact unit-system invariance: 6.0 nm vs 60.0 Å
        rc_nm = (0.75, 0.85, 0.90, 1.00, 1.10, 1.20)
        rc_ang = 10.0 .* rc_nm
        for meth in (:c2_esp, :pme)
            r_nm = tune_pme_parameters((6.0, 6.0, 6.0), N, q_w; rc_candidates=rc_nm, tol=5e-4, order=4, method=meth)
            r_ang = tune_pme_parameters((60.0, 60.0, 60.0), N, q_w; rc_candidates=rc_ang, tol=5e-4, order=4, method=meth)
            @test isapprox(r_ang.rc, 10.0 * r_nm.rc; rtol=1e-12)
            @test r_ang.mesh == r_nm.mesh
            @test isapprox(r_ang.estimated_error, r_nm.estimated_error; rtol=1e-12)
            if meth === :pme
                @test isapprox(r_ang.alpha, r_nm.alpha / 10.0; rtol=1e-12)
            else
                @test isapprox(r_ang.split_shape, r_nm.split_shape; rtol=1e-12)
            end
        end

        # 2d. Co-gridded lattice dispersion (`dispersion=true`) for C²-ESP & PME
        for meth in (:c2_esp, :pme)
            res = tune_pme_parameters(box_cubic, N, q_w; tol=5e-4, order=4, method=meth,
                                      dispersion=true, coulomb_prefactor=138.935458)
            @test res.dispersion_force !== nothing
            @test res.dispersion_param !== nothing && res.dispersion_param > 0.0
            @test res.dispersion_force.mesh == res.mesh
            @test isapprox(res.dispersion_force.real_cutoff, res.rc; rtol=1e-12)
            dspec = dispersion_spec(res.dispersion_force, Float32)
            @test ES.resolve_mesh(dspec, box_cubic) == res.mesh
        end

        # 2e. Tight tolerance (`tol=1e-4`), multi-order sweep `order=(4, 5)`, PeriodicBox & scalar box
        res_tight = tune_pme_parameters(PeriodicBox((6.0, 6.0, 6.0)), N, q_w;
                                        tol=1e-4, order=(4, 5), method=:c2_esp, coulomb_prefactor=138.935458)
        @test res_tight.estimated_error <= 1e-4 + 1e-12
        @test res_tight.order in (4, 5)
        res_scalar = tune_pme_parameters(6.0, N, q_w; tol=5e-4, order=nothing, method=:c2_esp)
        @test res_scalar.estimated_error <= 5e-4 + 1e-12

        # 2f. Small box automatically filters out rc >= Lmin/2; invalid inputs throw ArgumentError
        res_small = tune_pme_parameters((1.8, 1.8, 1.8), 600, q_w[1:600];
                                        rc_candidates=(0.65, 0.75, 0.90, 1.20), tol=5e-4, order=4, method=:c2_esp)
        @test res_small.rc < 0.9
        @test_throws ArgumentError tune_pme_parameters((1.0, 1.0, 1.0), 100, q_w[1:100]; rc_candidates=(0.6, 0.8))
        @test_throws ArgumentError tune_pme_parameters((6.0, 6.0, 6.0), N, zeros(N))
        @test_throws ArgumentError tune_pme_parameters((6.0, 6.0, 6.0), N, q_w[1:10])
        @test_throws ArgumentError tune_pme_parameters((6.0, 6.0, 6.0), N, q_w; method=:invalid)
    end

    @testset "3. P = 5 Stencil Math, _rot5 Bijection & Int32 Fixed-Point Bounds" begin
        rng = MersenneTwister(2026)

        # 3a. `_rot5` exact cyclic rotation bijection for all r in 0..4
        base5 = (10, 20, 30, 40, 50)
        for r in Int32(0):Int32(4)
            rot = ES._rot5(base5, r)
            exp_rot = ntuple(k -> base5[mod1(k + Int(r), 5)], 5)
            @test rot == exp_rot
        end

        # 3b. Fast idiv-free mod-5 `(lane * 13) >> 6` exact across all 32 warp lanes
        for lane in Int32(0):Int32(31)
            q5 = (lane * Int32(13)) >> Int32(6)
            x_rot = lane - Int32(5) * q5
            y_rot = ifelse(q5 >= Int32(5), q5 - Int32(5), q5)
            z_rot = (lane >> Int32(4)) << Int32(1)
            @test q5 == lane ÷ Int32(5)
            @test x_rot == lane % Int32(5)
            @test Int32(0) <= x_rot <= Int32(4)
            @test Int32(0) <= y_rot <= Int32(4)
            @test z_rot in (Int32(0), Int32(2))
        end

        # 3c. `_grid_cell_p5` + `_weights_p5_tpa1` exact parity vs `_window_base` + `window_weights`
        for (T, tol_w) in ((Float64, 1e-14), (Float32, 2e-6))
            L = T(4.2)
            inv_L = one(T) / L
            K = Int32(36)
            xs = T[0.0, L - eps(L), -L, 3.0 * L + 0.123, 0.5 * L / K, 1.5 * L / K]
            append!(xs, T.(-2.0 * Float64(L) .+ 5.0 * Float64(L) .* rand(rng, 250)))
            for win in (ES.C2ProlateWindow(5, 9.5), ES.ProlateWindow(5, 10.3), ES.BSplineWindow(5))
                st = ES.device_stencil(win, T)
                for x in xs
                    b_fast, t_fast = ES._grid_cell_p5(st, x, inv_L, K)
                    w_fast = ES._weights_p5_tpa1(st, t_fast)

                    u_ref = ES._grid_coordinate_inv(x, inv_L, K)
                    b_ref = ES._wrap_node(ES._window_base(st, u_ref), K)
                    _, w_ref = ES.window_weights(st, u_ref)

                    @test b_fast == b_ref
                    @test Int32(0) <= b_fast < K
                    for k in 1:5
                        @test isapprox(w_fast[k], w_ref[k]; atol=tol_w, rtol=tol_w)
                    end
                    if win isa ES.BSplineWindow
                        @test isapprox(sum(w_fast), one(T); atol=tol_w)
                    end
                end
            end
        end

        # 3d. Int32 fixed-point scaling safety & accuracy for 64-atom supercluster
        # Worst case: 64 atoms with identical +qmax and peak weight 1.0 on one voxel
        qmax = 1.75f0
        scale_q = 16777216.0f0 / qmax
        inv_scale_q = qmax * 5.9604645f-8
        max_atom_i32 = round(Int64, Float64(qmax * scale_q))
        @test 64 * max_atom_i32 < Int64(typemax(Int32))
        # Random 64-atom weighted sum parity
        qs = Float32.(2.0 .* rand(rng, 64) .- 1.0) .* qmax
        ws = Float32.(rand(rng, 64))
        exact_sum = sum(Float64(qs[i]) * Float64(ws[i]) for i in 1:64)
        qmax_blk = maximum(abs, qs)
        sc = 16777216.0f0 / qmax_blk
        isc = qmax_blk * 5.9604645f-8
        i32_acc = Int32(0)
        for i in 1:64
            i32_acc += round(Int32, (qs[i] * sc) * ws[i])
        end
        rec_sum = Float64(Float32(i32_acc) * isc)
        @test abs(rec_sum - exact_sum) / max(abs(exact_sum), Float64(qmax_blk)) < 5e-7
    end

    @testset "4. Static Source Audit (Parse, Line Counts <= 700, Hard Constraints)" begin
        root = normpath(joinpath(@__DIR__, ".."))
        for rel in (
            "src/clusterpairs/PairKernelsF32DualRC.jl",
            "src/electrostatics/mesh/SpreadSmem.jl",
            "src/workflow/AutoTune.jl",
        )
            path = joinpath(root, rel)
            @test isfile(path)
            txt = read(path, String)
            lines = split(txt, '\n')
            @test length(lines) <= 700
            # Parse entire file cleanly
            expr = Meta.parseall(txt)
            @test expr isa Expr
            # Zero non-comment CUDA.@atomic and zero @noinline
            code_lines = [l for l in lines if !startswith(lstrip(l), '#')]
            @test !any(l -> occursin("CUDA.@atomic", l), code_lines)
            @test !any(l -> occursin("@noinline", l), code_lines)
            # Package name convention: never "ParticleDynamics.jl"
            @test !occursin("ParticleDynamics.jl", txt)
        end
    end
end

end # module W2AutoTuneDualRCCPUChecks
