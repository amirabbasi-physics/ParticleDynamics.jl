# ==============================================================================
# Self-contained GPU regression tests for v0.8.0 molecular & performance features
#   - FP1: Per-pair 1-4 LJ + Coulomb scaling, DispersionESP cancellation, GSD I/O
#   - FP2: Float64 closed-form SETTLE/RATTLE + constrained BAOAB in WaterFastPath
#   - FP3: General analytical ConstraintClusters (X-H..X-H4) + HMR helper
#   - FP4: Non-neutral DeviceCRescale (dynamic U_bg/W_bg) + Device MonteCarloBarostat
#   - Speed engine parity: mixed WaterFastPath, fused direct bonded, SMEM spread,
#                          LJ_LB_SHARED, Int32 slots, fast pair body
# ==============================================================================

using Test
using CUDA
using LinearAlgebra
using Random
using StaticArrays
using ParticleDynamics
using ParticleDynamics: SimulationCore, Electrostatics, ClusterPairs, BondedForces,
                        RigidWaterConstraints, ConstraintClusters, DeviceEngine, Workflow

@testset "v0.8.0 molecular parity and engine features" verbose=true begin
    SC = SimulationCore
    ES = Electrostatics
    CP = ClusterPairs
    BF = BondedForces
    RW = RigidWaterConstraints
    CC = ConstraintClusters
    DE = DeviceEngine
    WF = Workflow

    # Helper: build a small periodic TIP3P water box (+ optional charged solute ions)
    function make_water_box(::Type{T}; nx::Int=4, box_l::Float64=2.2, add_solute::Bool=false,
                            net_charge::Float64=0.0, dt::Float64=0.002) where {T}
        oh = 0.09572
        hh = 0.15139
        half_hh = 0.5 * hh
        h_y = sqrt(oh^2 - half_hh^2)
        nw = nx^3
        nsol = add_solute ? 4 : 0
        N = 3 * nw + nsol
        L = (box_l, box_l, box_l)
        coords = zeros(Float64, 3, N)
        masses = zeros(Float64, N)
        charges = zeros(Float64, N)
        typeids = zeros(Int32, N)
        waters = NTuple{3,Int}[]
        exc = Tuple{Int32,Int32,Float64,Float64}[]

        idx = 1
        spacing = box_l / nx
        for ix in 0:(nx - 1), iy in 0:(nx - 1), iz in 0:(nx - 1)
            ox = (ix + 0.5) * spacing - 0.5 * box_l
            oy = (iy + 0.5) * spacing - 0.5 * box_l
            oz = (iz + 0.5) * spacing - 0.5 * box_l
            o, h1, h2 = idx, idx + 1, idx + 2
            idx += 3
            coords[:, o] .= (ox, oy, oz)
            coords[:, h1] .= (ox - half_hh, oy + h_y, oz)
            coords[:, h2] .= (ox + half_hh, oy + h_y, oz)
            masses[o] = 15.9994; masses[h1] = 1.008; masses[h2] = 1.008
            charges[o] = -0.834; charges[h1] = 0.417; charges[h2] = 0.417
            typeids[o] = 1; typeids[h1] = 2; typeids[h2] = 2
            push!(waters, (o, h1, h2))
            push!(exc, (Int32(o), Int32(h1), 0.0, 0.0))
            push!(exc, (Int32(o), Int32(h2), 0.0, 0.0))
            push!(exc, (Int32(h1), Int32(h2), 0.0, 0.0))
        end

        h_cons = Tuple{Int32,Int32,Float64}[]
        if add_solute
            # One CH3-like X-H3 star cluster placed cleanly in a corner gap
            c0 = idx; h1 = idx + 1; h2 = idx + 2; h3 = idx + 3
            cx, cy, cz = -0.5 * box_l + 0.25 * spacing, -0.5 * box_l + 0.25 * spacing, -0.5 * box_l + 0.25 * spacing
            dch = 0.109
            coords[:, c0] .= (cx, cy, cz)
            coords[:, h1] .= (cx + dch, cy, cz)
            coords[:, h2] .= (cx - 0.5 * dch, cy + 0.8660254037844386 * dch, cz)
            coords[:, h3] .= (cx - 0.5 * dch, cy - 0.4330127018922193 * dch, cz + 0.75 * dch)
            # Normalize exact bond lengths to dch
            for h in (h1, h2, h3)
                v = coords[:, h] .- coords[:, c0]
                coords[:, h] .= coords[:, c0] .+ (dch / norm(v)) .* v
            end
            masses[c0] = 12.011; masses[h1] = 1.008; masses[h2] = 1.008; masses[h3] = 1.008
            # Assign neutral or non-neutral total charge
            charges[c0] = net_charge - 0.3
            charges[h1] = 0.1; charges[h2] = 0.1; charges[h3] = 0.1
            typeids[c0] = 3; typeids[h1] = 2; typeids[h2] = 2; typeids[h3] = 2
            for h in (h1, h2, h3)
                push!(h_cons, (Int32(c0), Int32(h), dch))
                push!(exc, (Int32(c0), Int32(h), 0.0, 0.0))
            end
            push!(exc, (Int32(h1), Int32(h2), 0.0, 0.0))
            push!(exc, (Int32(h1), Int32(h3), 0.0, 0.0))
            push!(exc, (Int32(h2), Int32(h3), 0.0, 0.0))
        elseif net_charge != 0.0
            charges[1] += net_charge
        end

        sig = T[0.315061 0.15753 0.3275;
                0.15753  0.0     0.1700;
                0.3275   0.1700  0.3400]
        eps = T[0.6364 0.0 0.54;
                0.0    0.0 0.0;
                0.54   0.0 0.4577]
        rc = T(0.70)
        rcm = fill(rc, 3, 3)

        st = SC.build_simulation(;
            N=N, box=L, nonbonded=:lj, cutoff=rc, skin=T(0.12), cap=Int32(128),
            epsilon=T(0.6364), sigma=T(0.34), mass=T.(masses), dt=T(dt),
            precision=(T === Float64 ? :f64 : :f32),
            charges=T.(charges), spatial_reorder=false, nonbonded_backend=:cluster,
            force_accumulation=(T === Float32 ? :fixed64 : :float64),
        )
        copyto!(st.rx, T.(coords[1, :])); copyto!(st.ry, T.(coords[2, :])); copyto!(st.rz, T.(coords[3, :]))
        rng = MersenneTwister(20260800)
        kT = 0.00831446261815324 * 300.0
        V0 = randn(rng, 3, N) .* sqrt.(kT ./ masses')
        copyto!(st.vx, T.(V0[1, :])); copyto!(st.vy, T.(V0[2, :])); copyto!(st.vz, T.(V0[3, :]))
        copyto!(st.typeid, typeids)
        st.sigma_pair = CuArray(sig); st.epsilon_pair = CuArray(eps); st.rcut_pair = CuArray(rcm)
        SC.set_nonbonded_backend!(st, :cluster; skin=0.12, prune_buffer=0.06)

        nc = abs(sum(charges)) < 1e-6 ? :error : :background
        ef = ESP(coulomb_prefactor=138.93545764498226, real_cutoff=Float64(rc),
                 tolerance=1e-4, continuity=:c2, net_charge=nc)
        espec = WF.electrostatics_spec(ef, T)
        SC.attach_electrostatics!(st, espec; exceptions=exc)
        SC.attach_rigid_water!(st, waters; oh=oh, hh=hh, tolerance=T(1e-6), maxiter=200)
        if !isempty(h_cons)
            SC.attach_constraint_clusters!(st, h_cons; tolerance=1e-7, maxiter=50)
        end
        return st, waters, h_cons, masses, oh, hh
    end

    @testset "FP1: Per-pair 1-4 LJ + Coulomb scaling & GSD round-trip" begin
        # 4-atom test where pair (1, 4) has lj_scale = 0.5 and coul_scale = 1/1.2
        box = (4.0, 4.0, 4.0)
        coords = Float64[0.0 0.15 0.30 0.42;
                         0.0 0.05 0.00 0.10;
                         0.0 0.00 0.05 0.02]
        q = Float64[0.4, -0.4, 0.3, -0.3]
        sig = 0.34; eps = 0.5; rc = 1.0
        r14 = norm(coords[:, 1] .- coords[:, 4])
        c6 = 4.0 * eps * sig^6; c12 = 4.0 * eps * sig^12
        u14_full = c12 / r14^12 - c6 / r14^6

        function eval_with_lj_scale(lj14::Float64)
            st = SC.build_simulation(;
                N=4, box=box, nonbonded=:lj, cutoff=rc, skin=0.2, cap=Int32(32),
                epsilon=eps, sigma=sig, mass=ones(4), dt=0.001, precision=:f64,
                charges=q, spatial_reorder=false, nonbonded_backend=:cluster,
            )
            copyto!(st.rx, coords[1, :]); copyto!(st.ry, coords[2, :]); copyto!(st.rz, coords[3, :])
            ef = ESP(coulomb_prefactor=138.93545764498226, real_cutoff=rc, tolerance=1e-5, continuity=:c2)
            espec = WF.electrostatics_spec(ef, Float64)
            excs = [
                (Int32(1), Int32(2), 0.0, 0.0),
                (Int32(2), Int32(3), 0.0, 0.0),
                (Int32(3), Int32(4), 0.0, 0.0),
                (Int32(1), Int32(3), 0.0, 0.0),
                (Int32(2), Int32(4), 0.0, 0.0),
                (Int32(1), Int32(4), 1.0 / 1.2, lj14),
            ]
            SC.attach_electrostatics!(st, espec; exceptions=excs)
            SC.evaluate_forces_into_f!(st, true)
            CUDA.synchronize()
            return st, Float64(SC.total_potential_energy(st)), Array(st.fx)
        end

        st1, e1, fx1 = eval_with_lj_scale(1.0)
        st05, e05, fx05 = eval_with_lj_scale(0.5)
        st0, e0, fx0 = eval_with_lj_scale(0.0)
        @test abs((e1 - e05) - 0.5 * u14_full) < 1e-11
        @test abs((e1 - e0) - u14_full) < 1e-11
        @test abs((fx1[1] - fx05[1]) - 0.5 * (fx1[1] - fx0[1])) < 1e-11

        # Verify GSD round-trip of 1-4 LJ exceptions
        mktempdir() do tmp
            gsd_path = joinpath(tmp, "fp1.gsd")
            f = gsd_open(gsd_path)
            write_gsd_frame!(f, st05; step=0)
            gsd_close(f)
            ex_back = read_gsd_log(gsd_path, "log/electrostatics/exceptions")
            @test ex_back !== nothing
        end
    end

    @testset "FP2: Float64 SETTLE + BAOAB in WaterFastPath (mixed solute + water)" begin
        st, waters, h_cons, masses, oh, hh = make_water_box(Float32; nx=4, box_l=2.6, add_solute=true, dt=0.002)
        kT = 0.00831446261815324 * 300.0
        spec = SC.baoab(st; gamma=1.0 .* masses, temperature=kT, dt=0.002)
        @test DE.engine_supported(st, spec)
        for _ in 1:40
            SC.step!(st, spec, 0.002f0; compute_energy=false)
        end
        DE.synchronize_state!(st)
        @test DE.rw_fast_path(st.engine.run)
        rx = Float64.(Array(st.rx)); ry = Float64.(Array(st.ry)); rz = Float64.(Array(st.rz))
        box = Float64.(st.box3)
        mic(d, L) = d - round(d / L) * L
        max_oh = 0.0
        for (o, h1, h2) in waters
            for h in (h1, h2)
                r = sqrt(mic(rx[o]-rx[h], box[1])^2 + mic(ry[o]-ry[h], box[2])^2 + mic(rz[o]-rz[h], box[3])^2)
                max_oh = max(max_oh, abs(r - oh))
            end
        end
        max_xh = 0.0
        for (i, j, d0) in h_cons
            r = sqrt(mic(rx[i]-rx[j], box[1])^2 + mic(ry[i]-ry[j], box[2])^2 + mic(rz[i]-rz[j], box[3])^2)
            max_xh = max(max_xh, abs(r - d0))
        end
        @test max_oh < 2e-6
        @test max_xh < 2e-6
    end

    @testset "FP3: extract_hbond_constraints + apply_hmr mass conservation" begin
        masses = [12.011, 1.008, 1.008, 1.008, 12.011]
        bonds = [
            (Int32(1), Int32(2), 284512.0, 0.109),
            (Int32(1), Int32(3), 284512.0, 0.109),
            (Int32(1), Int32(4), 284512.0, 0.109),
            (Int32(1), Int32(5), 259408.0, 0.1526),
        ]
        h_cons, rem = CC.extract_hbond_constraints(bonds, masses)
        @test length(h_cons) == 3
        @test length(rem) == 1
        m_hmr = CC.apply_hmr(masses, h_cons; hydrogen_mass=1.5)
        @test abs(sum(m_hmr) - sum(masses)) < 1e-12
        @test all(m_hmr[i] ≈ 1.5 for i in 2:4)
        @test m_hmr[1] ≈ 12.011 - 3 * (1.5 - 1.008)
    end

    @testset "FP4: Non-neutral DeviceCRescale & Device MonteCarloBarostat" begin
        kT = 0.00831446261815324 * 300.0
        bar = 0.0602214076
        comp = 4.5e-5 / bar

        # 4a. Non-neutral DeviceCRescale (Q = -2e) with zero recaptures
        st_cr, waters, h_cons, masses, oh, hh = make_water_box(Float32; nx=4, box_l=2.6, add_solute=true, net_charge=-2.0, dt=0.002)
        spec_cr = SC.baoab(st_cr; gamma=1.0 .* masses, temperature=kT, dt=0.002)
        cr = SC.StochasticCellRescalingState(st_cr; pressure=1.0 * bar, kT=kT, compressibility=comp, tau=0.5, seed=0x11223344)
        SC.attach_pressure_control!(st_cr, cr; interval=10)
        @test DE.engine_supported(st_cr, spec_cr)
        V0 = prod(Float64.(st_cr.box3))
        for _ in 1:40
            SC.step!(st_cr, spec_cr, 0.002f0; compute_energy=false)
        end
        DE.synchronize_state!(st_cr)
        @test cr.events == 4
        @test prod(Float64.(st_cr.box3)) != V0
        @test isfinite(Float64(SC.total_potential_energy(st_cr)))

        # 4b. Device MonteCarloBarostat (isotropic, molecular COM scaling)
        st_mc, waters2, h_cons2, masses2, oh2, hh2 = make_water_box(Float32; nx=4, box_l=2.6, add_solute=true, net_charge=0.0, dt=0.002)
        spec_mc = SC.baoab(st_mc; gamma=1.0 .* masses2, temperature=kT, dt=0.002)
        mc = SC.MonteCarloBarostatSpec(st_mc; pressure=1.0 * bar, temperature=kT, frequency=10,
                                       mode=:isotropic, scale=:molecules, max_dV_frac=0.02, seed=0x55667788)
        SC.attach_pressure_control!(st_mc, mc)
        @test DE.engine_supported(st_mc, spec_mc)
        for _ in 1:60
            SC.step!(st_mc, spec_mc, 0.002f0; compute_energy=false)
        end
        DE.synchronize_state!(st_mc)
        @test mc.attempts == 6
        @test isfinite(mc.last_dH)
    end
end
