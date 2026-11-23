using Test
using Random
using CUDA
import GSDFiles
using StaticArrays: SVector
using ParticleDynamics
using ParticleDynamics: SimulationCore, Workflow, Filters

CUDA.allowscalar(false)

if !isdefined(@__MODULE__, :by_id)
    function by_id(st, a)
        st.tag === nothing && return Array(a)
        h = Array(a)
        out = similar(h)
        out[Array(st.tag)] = h
        return out
    end
end

@testset "Phase 1A: Workflow & IO GPU Verification Suite" begin

    # =========================================================================
    # 1. Forces.jl
    # =========================================================================
    @testset "1A: PairTable Berthelot geometric epsilon (zero-epsilon hydrogens)" begin
        sys = ParticleSystem(
            [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.2, 0.0, 0.0)];
            box=PeriodicBox((12.0, 12.0, 12.0)),
            types=[:O, :H],
            typeids=Int32[1, 2, 2],
            masses=Dict(:O => 16.0, :H => 1.0),
        )
        # Water-like vector epsilon with eps_H == 0: geometric mean must yield 0 for O-H and H-H!
        tbl = PairTable(
            sigma=[3.166, 0.0],
            epsilon=[0.65, 0.0],
            cutoff=[3.5, 3.5],
            type_names=[:O, :H],
        )
        compiled = Workflow.compile_forces(sys, [LennardJones(pair_table=tbl, pairs=:all)]; precision=:f64)
        @test compiled.metadata[:epsilon_pair] == [0.65 0.0; 0.0 0.0]
        @test compiled.metadata[:sigma_pair] == [3.166 1.583; 1.583 0.0]
        @test compiled.metadata[:cutoff_pair] == [3.5 0.0; 0.0 0.0]

        # Nonzero vector epsilon uses sqrt(eps_i * eps_j)
        tbl2 = PairTable(
            sigma=[1.0, 2.0],
            epsilon=[1.0, 4.0],
            cutoff=[2.5, 3.5],
            type_names=[:O, :H],
        )
        c2 = Workflow.compile_forces(sys, [LennardJones(pair_table=tbl2, pairs=:all)]; precision=:f64)
        @test c2.metadata[:epsilon_pair] ≈ [1.0 2.0; 2.0 4.0]
        @test c2.metadata[:sigma_pair] ≈ [1.0 1.5; 1.5 2.0]
        @test c2.metadata[:cutoff_pair] ≈ [2.5 3.0; 3.0 3.5]

        # Negative epsilon vector rejected cleanly
        tbl_bad = PairTable(sigma=[1.0, 1.0], epsilon=[1.0, -0.5], cutoff=[2.5, 2.5], type_names=[:O, :H])
        @test_throws ArgumentError Workflow.compile_forces(sys, [LennardJones(pair_table=tbl_bad, pairs=:all)]; precision=:f64)

        # Evaluate actual forces on O-H-H: zero LJ force/energy on H atoms!
        allp = Group(:all, AllSelection())
        sim = Simulation(sys; groups=Groups(allp), precision=Float64,
            integrator=Integrator(dt=1e-3, forces=[LennardJones(pair_table=tbl, pairs=:all)],
                                  methods=[ConstantVolume(allp)]))
        prepare!(sim)
        st = state(sim)
        SimulationCore.evaluate_configuration!(st, SimulationCore.EvaluationRequest(energy=true))
        @test all(iszero, Array(st.fx))
        @test all(iszero, Array(st.Epot))
    end

    @testset "1B: Heterogeneous PairTable + force_switch/potential_switch default switch_distance" begin
        sys = ParticleSystem(
            [(0.0, 0.0, 0.0), (1.1, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 4.5, 0.0)];
            box=PeriodicBox((15.0, 15.0, 15.0)),
            types=[:small, :large],
            typeids=Int32[1, 1, 2, 2],
        )
        # rc_min = 1.4, rc_max = 3.0 -> 0.85 * rc_max = 2.55 > 1.4 (old bug!); must use 0.85 * 1.4 = 1.19
        tbl = PairTable(
            sigma=[1.0 1.5; 1.5 2.0],
            epsilon=[1.0 0.8; 0.8 1.2],
            cutoff=[1.4 2.2; 2.2 3.0],
            type_names=[:small, :large],
        )
        allp = Group(:all, AllSelection())
        for mod in (:force_switch, :potential_switch)
            lj = LennardJones(pair_table=tbl, pairs=:all, vdw_modifier=mod)
            compiled = Workflow.compile_forces(sys, [lj]; precision=:f64)
            @test isapprox(compiled.build_kwargs[:vdw_switch_distance], 0.85 * 1.4; rtol=1e-12)
            sim = Simulation(sys; groups=Groups(allp), precision=Float64,
                integrator=Integrator(dt=1e-3, forces=[lj], methods=[ConstantVolume(allp)]))
            prepare!(sim)
            st = state(sim)
            @test st.vdw_modifier === mod
            @test isapprox(st.vdw_switch_distance, 0.85 * 1.4; rtol=1e-12)
            @test st.vdw_switch_distance < 1.4
            SimulationCore.evaluate_configuration!(st, SimulationCore.EvaluationRequest(energy=true))
            @test all(isfinite, Array(st.fx))
            @test all(isfinite, Array(st.Epot))
            @test sum(Array(st.Epot)) != 0.0
        end
    end

    @testset "1C: PairTable + CellList uses NeighborMatrix and works with both Workflow barostats" begin
        n = 6; N = n^3; L = 8.4; a = L / n
        pos = [((i - 0.5) * a - L / 2, (j - 0.5) * a - L / 2, (k - 0.5) * a - L / 2)
               for i in 1:n for j in 1:n for k in 1:n]
        tids = Int32[isodd(i) ? 1 : 2 for i in 1:N]
        sys = ParticleSystem(pos; box=PeriodicBox((L, L, L)), types=[:A, :B], typeids=tids)
        tbl = PairTable(
            sigma=[0.95, 1.05],
            epsilon=[1.0, 1.2],
            cutoff=[0.95 * 2^(1 / 6), 1.05 * 2^(1 / 6)],
            type_names=[:A, :B],
        )
        allp = Group(:all, AllSelection())
        for b in (
            MonteCarloBarostat(pressure=1.0, kT=1.0, interval=5, log_volume_step=0.02, seed=101),
            StochasticCellRescaling(pressure=1.0, kT=1.0, compressibility=0.5, tau=0.5, interval=5, seed=102),
        )
            sim = Simulation(sys; groups=Groups(allp), precision=Float64, seed=42,
                integrator=Integrator(
                    dt=0.002,
                    scheme=BAOAB(),
                    forces=[WCA(pair_table=tbl, pairs=:neighborlist,
                                neighborlist=CellList(buffer=0.3, capacity=96, rebuild_interval=10))],
                    methods=[Langevin(allp; gamma=1.0, kT=1.0)],
                    barostat=b,
                ))
            prepare!(sim)
            @test state(sim).nbh isa ParticleDynamics.NeighborLists.NeighborMatrix
            @test !(state(sim).nbh isa ParticleDynamics.NeighborLists.StencilNeighborMatrix)
            run!(sim, Stage(:npt, steps=25; progress=false))
            @test all(isfinite, Array(state(sim).rx))
            d = barostat_diagnostics(sim)
            if b isa MonteCarloBarostat
                @test d.attempts == 5
            else
                @test d.events == 5
            end
        end
    end

    @testset "1D: exclude_bonded_pairs=false (Kremer-Grest FENE+WCA) & sorted prebuilt state typeid guard" begin
        # Two bonded particles inside WCA cutoff
        sys = ParticleSystem(
            [(0.0, 0.0, 0.0), (0.9, 0.0, 0.0)];
            box=PeriodicBox((12.0, 12.0, 12.0)),
            types=[:A],
            typeids=Int32[1, 1],
            topology=Topology(bonds=[(1, 2)]),
        )
        allp = Group(:all, AllSelection())
        function eval_bonded_pair(excl::Bool)
            sim = Simulation(sys; groups=Groups(allp), precision=Float64,
                integrator=Integrator(
                    dt=1e-3,
                    forces=[
                        WCA(epsilon=1.0, sigma=1.0, pairs=:all, exclude_bonded_pairs=excl),
                        FENEBondForce(k=30.0, R0=1.5),
                    ],
                    methods=[ConstantVolume(allp)],
                ))
            prepare!(sim)
            @test state(sim).exclude_bonded == excl
            SimulationCore.evaluate_configuration!(state(sim), SimulationCore.EvaluationRequest(energy=true))
            return sum(Array(state(sim).Epot)), Array(state(sim).fx)[1]
        end
        e_excl, fx_excl = eval_bonded_pair(true)
        e_incl, fx_incl = eval_bonded_pair(false)
        # With exclude_bonded_pairs=false, WCA repulsion adds positive energy and repulsive force
        u_wca_09 = 4.0 * ((1.0 / 0.9)^12 - (1.0 / 0.9)^6) + 1.0
        @test isapprox(e_incl - e_excl, u_wca_09; rtol=1e-10)
        @test fx_incl < fx_excl

        # Guard prebuilt spatially-reordered state (`st.tag !== nothing`) against raw typeid overwrite
        N = 4
        sys4 = ParticleSystem(
            [(-3.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (3.0, 0.0, 0.0)];
            box=PeriodicBox((12.0, 12.0, 12.0)),
            types=[:A, :B],
            typeids=Int32[1, 2, 1, 2],
        )
        st_sorted = SimulationCore.build_simulation(;
            N=N, box=(12.0, 12.0, 12.0), cutoff=2.0, skin=0.3, cap=Int32(16),
            use_neighborlist=true, spatial_reorder=true, precision=:f64, dt=1e-3,
        )
        # Simulate a non-identity spatial permutation: slot 1->id 4, slot 2->id 3, slot 3->id 2, slot 4->id 1
        perm = Int32[4, 3, 2, 1]
        copyto!(st_sorted.tag, perm)
        tbl4 = PairTable(sigma=[1.0, 1.2], epsilon=[1.0, 0.5], cutoff=[1.5, 1.8], type_names=[:A, :B])
        sim_sorted = Simulation(sys4; groups=Groups(allp), state=st_sorted, precision=Float64,
            integrator=Integrator(dt=1e-3, forces=[LennardJones(pair_table=tbl4, pairs=:neighborlist)],
                                  methods=[ConstantVolume(allp)]))
        prepare!(sim_sorted)
        # Slot order must match system.typeids[perm] == [2, 1, 2, 1], so unpermuted by_id == [1, 2, 1, 2]
        @test Array(st_sorted.typeid) == sys4.typeids[perm]
        @test Array(by_id(st_sorted, st_sorted.typeid)) == sys4.typeids
    end

    # =========================================================================
    # 2. Integrator.jl & Thermostats.jl
    # =========================================================================
    @testset "2A: Multi-group AOUP merge & order-invariant [Langevin, AOUP]" begin
        cfg = hex_random_2d(12, 1.0, 0.25; T=Float64)
        tids = Int32[mod(i - 1, 3) + 1 for i in 1:12]
        sys = ParticleSystem(cfg; types=[:A, :B, :C], typeids=tids, masses=Dict(:A => 1.0, :B => 1.0, :C => 1.0))
        gA = Group(:gA, TypeSelection(:A))
        gB = Group(:gB, TypeSelection(:B))
        gC = Group(:gC, TypeSelection(:C))
        groups = Groups(gA, gB, gC)
        dt = 1e-3

        # Multi-group AOUP with different mode counts (1 mode on gA, 2 modes on gB, Langevin on gC)
        sim_multi = Simulation(sys; groups=groups, precision=Float64,
            integrator=Integrator(
                dt=dt,
                scheme=VelocityVerlet(),
                methods=[
                    ActiveOrnsteinUhlenbeck(gA; gamma=2.0, tau=0.10, noise_scale=0.30),
                    ActiveOrnsteinUhlenbeck(gB; gamma=3.0, spectrum=OUSpectrum([0.05, 0.25], [0.40, 0.15])),
                    Langevin(gC; gamma=4.0, kT=1.5),
                ],
            ))
        prepare!(sim_multi)
        spec = sim_multi.lowlevel_integrator
        @test spec.params.ou !== nothing
        act = Array(spec.params.ou.active_idx)
        taus = Array(spec.params.ou.tau)
        scales = Array(spec.params.ou.scale)
        @test act == Int32[1, 2, 4, 5, 7, 8, 10, 11]   # both gA (1,4,7,10) and gB (2,5,8,11) present!
        @test size(taus) == (2, 8)
        for (col, slot) in enumerate(act)
            if tids[slot] == 1
                @test taus[:, col] == [0.10, 0.0]
                @test scales[:, col] == [0.30, 0.0]
            else
                @test taus[:, col] == [0.05, 0.25]
                @test scales[:, col] == [0.40, 0.15]
            end
        end
        ns = Array(spec.params.noise_scale)
        for i in 1:12
            if tids[i] in (1, 2)
                @test ns[i] == 0.0
            else
                @test isapprox(ns[i], sqrt(2 * 4.0 * 1.5 * dt); rtol=1e-12)
            end
        end

        # Order invariance: [Langevin(gA; kT=2), AOUP(gB)] vs [AOUP(gB), Langevin(gA; kT=2)]
        # Also leave gC uncovered -> gamma=0, noise_scale=0 (no leakage from methods[1]!)
        sim_ord1 = Simulation(sys; groups=groups, precision=Float64,
            integrator=Integrator(dt=dt, scheme=VelocityVerlet(), methods=[
                Langevin(gA; gamma=2.0, kT=2.0),
                ActiveOrnsteinUhlenbeck(gB; gamma=3.0, tau=0.2, noise_scale=0.5),
            ]))
        sim_ord2 = Simulation(sys; groups=groups, precision=Float64,
            integrator=Integrator(dt=dt, scheme=VelocityVerlet(), methods=[
                ActiveOrnsteinUhlenbeck(gB; gamma=3.0, tau=0.2, noise_scale=0.5),
                Langevin(gA; gamma=2.0, kT=2.0),
            ]))
        prepare!(sim_ord1); prepare!(sim_ord2)
        @test Array(sim_ord1.lowlevel_integrator.params.gamma) == Array(sim_ord2.lowlevel_integrator.params.gamma)
        @test Array(sim_ord1.lowlevel_integrator.params.noise_scale) == Array(sim_ord2.lowlevel_integrator.params.noise_scale)
        @test Array(sim_ord1.lowlevel_integrator.params.ou.active_idx) == Array(sim_ord2.lowlevel_integrator.params.ou.active_idx)
        for i in 1:12
            if tids[i] == 1
                @test Array(sim_ord1.lowlevel_integrator.params.gamma)[i] == 2.0
                @test isapprox(Array(sim_ord1.lowlevel_integrator.params.noise_scale)[i], sqrt(2 * 2.0 * 2.0 * dt); rtol=1e-12)
            elseif tids[i] == 2
                @test Array(sim_ord1.lowlevel_integrator.params.gamma)[i] == 3.0
                @test Array(sim_ord1.lowlevel_integrator.params.noise_scale)[i] == 0.0
            else
                @test Array(sim_ord1.lowlevel_integrator.params.gamma)[i] == 0.0
                @test Array(sim_ord1.lowlevel_integrator.params.noise_scale)[i] == 0.0
            end
        end
    end

    @testset "2B: NoseHooverChain/CSVR/BAOABFast workflow knobs" begin
        cfg = hex_random_2d(8, 1.0, 0.25; T=Float64)
        sys = ParticleSystem(cfg; types=[:A], typeids=fill(Int32(1), 8))
        allp = Group(:all, AllSelection())

        # Default NoseHooverChain substeps == 5, propagator == :gromacs, custom chain_masses & :lammps
        nhc_def = NoseHooverChain(kT=1.0, tau=0.2)
        @test nhc_def.substeps == 5
        @test nhc_def.propagator === :gromacs
        @test nhc_def.chain_masses === nothing

        custom_Q = [2.0, 1.0, 0.5]
        sim_nhc = Simulation(sys; groups=Groups(allp), precision=Float64,
            integrator=Integrator(dt=1e-3, forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:all)],
                methods=[ConstantVolume(allp; thermostat=NoseHooverChain(kT=1.0, tau=0.2, chain_length=3,
                                                                         substeps=2, propagator=:lammps,
                                                                         chain_masses=custom_Q))]))
        prepare!(sim_nhc)
        nhc_spec = sim_nhc.lowlevel_integrator
        @test nhc_spec.params.substeps == 2
        @test nhc_spec.params.propagator == SimulationCore.NHC_PROPAGATOR_LAMMPS
        @test vec(nhc_spec.params.chain_masses) ≈ custom_Q
        run!(sim_nhc, Stage(:nhc, steps=4; progress=false))
        @test all(isfinite, Array(state(sim_nhc).rx))

        # CSVR interval=4
        csvr_t = CSVR(kT=1.0, tau=0.2, interval=4)
        @test csvr_t.interval == 4
        sim_csvr = Simulation(sys; groups=Groups(allp), precision=Float64,
            integrator=Integrator(dt=1e-3, forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:all)],
                methods=[ConstantVolume(allp; thermostat=csvr_t)]))
        prepare!(sim_csvr)
        @test sim_csvr.lowlevel_integrator.params.interval == 4
        run!(sim_csvr, Stage(:csvr, steps=8; progress=false))
        @test all(isfinite, Array(state(sim_csvr).rx))

        # BAOAB(track_thermo=false) and BAOABFast()
        @test BAOAB().track_thermo == true
        @test Workflow.BAOABFast().track_thermo == false
        sim_fast = Simulation(sys; groups=Groups(allp), precision=Float64,
            integrator=Integrator(dt=1e-3, scheme=Workflow.BAOABFast(),
                forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:all)],
                methods=[Langevin(allp; gamma=1.0, kT=1.0)]))
        prepare!(sim_fast)
        @test sim_fast.lowlevel_integrator isa SimulationCore.BAOABSpec{Float64}
        @test sim_fast.lowlevel_integrator.params.track_thermo == false
        run!(sim_fast, Stage(:fast, steps=5; progress=false))
        @test all(isfinite, Array(state(sim_fast).rx))
    end

    # =========================================================================
    # 3. RunLoop, Barostats, Schedules, Selections, Minimization
    # =========================================================================
    @testset "3A: Stage(reset_observables=true, reset_step=0) with C-rescale barostat, MSD, and freeze_until" begin
        n = 6; N = n^3; L = 8.4; a = L / n
        pos = [((i - 0.5) * a - L / 2, (j - 0.5) * a - L / 2, (k - 0.5) * a - L / 2)
               for i in 1:n for j in 1:n for k in 1:n]
        sys = ParticleSystem(pos; box=PeriodicBox((L, L, L)))
        allp = Group(:all, AllSelection())
        msd = MSDObservable(allp; name=:msd)
        cr = StochasticCellRescaling(pressure=1.0, kT=1.0, compressibility=0.5, tau=0.5, interval=5, seed=301)
        sim = Simulation(sys; groups=Groups(allp), observables=[msd], precision=Float64, seed=77,
            integrator=Integrator(
                dt=0.002,
                scheme=BAOAB(),
                forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:neighborlist,
                            neighborlist=CellList(buffer=0.3, capacity=96, rebuild_interval=10))],
                methods=[Langevin(allp; gamma=1.0, kT=1.0)],
                barostat=cr,
            ))
        run!(sim, Stage(:eq, steps=20; progress=false))
        @test state(sim).step == 20
        # Stage 2 resets BOTH step=0 and observables AND overrides dt=0.001
        run!(sim, Stage(:prod, steps=15; dt=0.001, reset_observables=true, reset_step=0, progress=false))
        @test state(sim).step == 15
        @test isapprox(sim.metadata[:workflow_time], 0.015; atol=1e-12)
        m = Workflow.sample_observable(sim, msd)
        @test m.elapsed_steps == 15
        @test isapprox(m.elapsed_time, 0.015; atol=1e-12)
        @test m.msd > 0.0
        @test barostat_diagnostics(sim).events == 7   # 4 in eq + 3 in prod

        # freeze_until consistency across reset_step!
        cfg2 = hex_random_2d(8, 1.0, 0.25; T=Float64)
        sys2 = ParticleSystem(cfg2; types=[:A], typeids=fill(Int32(1), 8))
        sim_frz = Simulation(sys2; groups=Groups(allp), precision=Float64,
            integrator=Integrator(dt=1e-3, forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:all)],
                                  methods=[ConstantVolume(allp)]))
        prepare!(sim_frz)
        run!(sim_frz, 5)
        Filters.freeze_particles!(state(sim_frz); filter=Filters.Indices([1, 2]), mode=:hold, steps=10)
        @test state(sim_frz).freeze_until == 15
        reset_step!(sim_frz, 0)
        @test state(sim_frz).step == 0
        @test state(sim_frz).freeze_until == 10   # 10 remaining freeze steps preserved!
    end

    @testset "3B: Multi-stage RNG non-replay & NHC/OU state preservation across Stage(dt=...)" begin
        cfg = hex_random_2d(8, 1.0, 0.25; T=Float64)
        sys = ParticleSystem(cfg; types=[:A], typeids=fill(Int32(1), 8))
        allp = Group(:all, AllSelection())

        # Multi-stage RNG non-replay when prepare!(sim) is called between stages
        sim = Simulation(sys; groups=Groups(allp), precision=Float64, seed=12345,
            integrator=Integrator(dt=1e-3, scheme=BAOAB(),
                forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:all)],
                methods=[Langevin(allp; gamma=2.0, kT=1.0)]))
        prepare!(sim)
        x0 = copy(Array(state(sim).rx))
        v0 = copy(Array(state(sim).vx))
        run!(sim, Stage(:s1, steps=10; progress=false))
        x1 = copy(Array(state(sim).rx))
        # Reset coordinates/velocities/step to identical start and re-prepare! for stage 2
        copyto!(state(sim).rx, x0); copyto!(state(sim).vx, v0)
        SimulationCore.invalidate_forces!(state(sim))
        reset_step!(sim, 0)
        prepare!(sim)
        run!(sim, Stage(:s2, steps=10; progress=false))
        x2 = copy(Array(state(sim).rx))
        @test x1 != x2   # RNG did NOT replay the exact same stream!

        # Preserve NHC xi/eta across Stage(dt=...)
        sim_nhc = Simulation(sys; groups=Groups(allp), precision=Float64, seed=99,
            integrator=Integrator(dt=1e-3, forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:all)],
                methods=[ConstantVolume(allp; thermostat=NoseHooverChain(kT=1.0, tau=0.05))]))
        run!(sim_nhc, Stage(:a, steps=10; progress=false))
        xi_before = copy(Array(sim_nhc.lowlevel_integrator.workspace.xi))
        eta_before = copy(Array(sim_nhc.lowlevel_integrator.workspace.eta))
        @test any(!iszero, xi_before) || any(!iszero, eta_before)
        run!(sim_nhc, Stage(:b, steps=10; dt=5e-4, progress=false))
        xi_after = copy(Array(sim_nhc.lowlevel_integrator.workspace.xi))
        eta_after = copy(Array(sim_nhc.lowlevel_integrator.workspace.eta))
        @test xi_after != xi_before && any(!iszero, xi_after)
        @test eta_after != eta_before && any(!iszero, eta_after)

        # Preserve OU state across Stage(dt=...)
        sim_ou = Simulation(sys; groups=Groups(allp), precision=Float64, seed=100,
            integrator=Integrator(dt=1e-3, scheme=EulerMaruyama(),
                methods=[ActiveOrnsteinUhlenbeck(allp; gamma=1.0, tau=0.5, noise_scale=0.5)]))
        run!(sim_ou, Stage(:ou1, steps=5; progress=false))
        ou_x_mid = copy(Array(sim_ou.lowlevel_integrator.workspace.ou_x))
        run!(sim_ou, Stage(:ou2, steps=5; dt=5e-4, progress=false))
        ou_x_end = copy(Array(sim_ou.lowlevel_integrator.workspace.ou_x))
        @test ou_x_end != ou_x_mid
        # Verify OU state evolved smoothly from ou_x_mid rather than resetting to original
        @test sim_ou.lowlevel_integrator.workspace.ou_x !== nothing
    end

    @testset "3C: Barostat revalidation, Schedules (step==0), Selections, Minimization Symbol group" begin
        # Barostat revalidation on reused descriptor & cleanup on barostat=nothing
        n = 6; N = n^3; L = 8.4; a = L / n
        pos = [((i - 0.5) * a - L / 2, (j - 0.5) * a - L / 2, (k - 0.5) * a - L / 2)
               for i in 1:n for j in 1:n for k in 1:n]
        sys3 = ParticleSystem(pos; box=PeriodicBox((L, L, L)))
        allp = Group(:all, AllSelection())
        b = MonteCarloBarostat(pressure=1.0, kT=1.0, interval=5, seed=55)
        sim_b = Simulation(sys3; groups=Groups(allp), precision=Float64,
            integrator=Integrator(dt=0.002, scheme=BAOAB(),
                forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:neighborlist)],
                methods=[Langevin(allp; gamma=1.0, kT=1.0)], barostat=b))
        prepare!(sim_b)
        @test haskey(sim_b.metadata, :barostat_descriptor)
        # Swap integrator keeping SAME barostat object `b` but invalid kT -> must revalidate and throw!
        sim_b.integrator = Integrator(dt=0.002, scheme=BAOAB(),
            forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:neighborlist)],
            methods=[Langevin(allp; gamma=1.0, kT=2.0)], barostat=b)
        @test_throws ArgumentError prepare!(sim_b)
        # Removing barostat must pop :barostat_descriptor too
        sim_b.integrator = Integrator(dt=0.002, scheme=BAOAB(),
            forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:neighborlist)],
            methods=[Langevin(allp; gamma=1.0, kT=1.0)], barostat=nothing)
        prepare!(sim_b)
        @test !haskey(sim_b.metadata, :barostat_descriptor)
        @test !haskey(sim_b.metadata, :barostat_context)

        # Schedules: negative Between rejected; step==0 triggers AtSteps([0, ...]) & Between(0, ...)
        @test_throws ArgumentError Between(-1, 5; every=1)
        cfg2 = hex_random_2d(8, 1.0, 0.25; T=Float64)
        sys2 = ParticleSystem(cfg2; types=[:A, :B], typeids=Int32[1, 2, 1, 2, 1, 2, 1, 2])
        gA = Group(:gA, TypeSelection(:A))
        mktempdir() do tmp
            t1 = joinpath(tmp, "atsteps.csv")
            t2 = joinpath(tmp, "between.csv")
            th = ThermodynamicObservable(allp; name=:th)
            mem_at = InMemoryWriter(schedule=AtSteps([0, 2, 4]), write_start=false, fields=[:positions])
            mem_bt = InMemoryWriter(schedule=Between(0, 4; every=2), write_start=false, fields=[:positions])
            sim_s = Simulation(sys2; groups=Groups(allp, gA), observables=[th], precision=Float64,
                writers=[
                    TableWriter(t1; schedule=AtSteps([0, 2, 4]), observables=[th => [:kinetic_energy]]),
                    TableWriter(t2; schedule=Between(0, 4; every=2), observables=[th => [:kinetic_energy]]),
                    mem_at,
                    mem_bt,
                ],
                integrator=Integrator(dt=1e-3, forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:all)],
                                      methods=[ConstantVolume(allp)]))
            run!(sim_s, Stage(:sched, steps=5; progress=false))
            @test recorded_data(mem_at).step == [0, 2, 4]
            @test recorded_data(mem_bt).step == [0, 2, 4]
            steps1 = [parse(Int, first(split(l, ','))) for l in readlines(t1)[2:end]]
            steps2 = [parse(Int, first(split(l, ','))) for l in readlines(t2)[2:end]]
            @test steps1 == [0, 2, 4]
            @test steps2 == [0, 2, 4]
        end

        # Selections: IndexSelection deduplication & TypeSelection bounds check
        @test IndexSelection([3, 1, 3, 2, 1]).indices == [3, 1, 2]
        @test_throws ArgumentError TypeSelection(0)
        @test_throws ArgumentError TypeSelection(-2)
        @test_throws ArgumentError Workflow.materialize_group(sys2, Group(:bad, TypeSelection(3)))

        # Minimization with Symbol group name
        sys_min = ParticleSystem(
            [(0.0, 0.0, 0.0), (0.85, 0.0, 0.0), (5.0, 0.0, 0.0)];
            box=PeriodicBox((12.0, 12.0, 12.0)),
            types=[:A, :B], typeids=Int32[1, 1, 2],
        )
        g_mob = Group(:mob, TypeSelection(:A))
        sim_min = Simulation(sys_min; groups=Groups(allp, g_mob), precision=Float64,
            integrator=Integrator(dt=1e-3, forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:all)],
                                  methods=[ConstantVolume(allp)]))
        x_pinned_before = 5.0
        res = minimize!(sim_min; method=SteepestDescent(initial_step=1e-3), force_tolerance=1e-2,
                        max_displacement=0.05, max_iterations=20, mobile=:mob)
        @test res isa MinimizationResult
        @test isapprox(Array(state(sim_min).rx)[3], x_pinned_before; atol=1e-12)
        @test_throws ArgumentError minimize!(sim_min; method=SteepestDescent(initial_step=1e-3),
                                             force_tolerance=1e-2, max_displacement=0.05,
                                             max_iterations=5, mobile=:nonexistent_group)
    end

    # =========================================================================
    # 4. Observables.jl & Writers.jl
    # =========================================================================
    @testset "4A: InMemoryWriter NVE :energy, :unwrapped_positions, nested MSD, :virial refresh" begin
        sys = ParticleSystem(
            [(0.0, 0.0, 0.0), (1.05, 0.0, 0.0), (0.0, 1.5, 0.0), (1.5, 1.5, 0.0)];
            box=PeriodicBox((10.0, 10.0, 10.0)),
            velocities=[(0.5, 0.0, 0.0), (-0.5, 0.0, 0.0), (0.0, 0.3, 0.0), (0.0, -0.3, 0.0)],
        )
        allp = Group(:all, AllSelection())
        mem = InMemoryWriter(every=2, write_start=true, fields=[:unwrapped_positions, :energy, :virial])
        sim = Simulation(sys; groups=Groups(allp), writers=[mem], precision=Float64,
            integrator=Integrator(dt=1e-3, forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:all)],
                                  methods=[ConstantVolume(allp)]))
        run!(sim, Stage(:nve, steps=4; progress=false))
        @test state(sim).rx_unwrap !== nothing
        d = recorded_data(mem)
        @test d.step == [0, 2, 4]
        @test all(>(0.0), d.kinetic_energy)   # NVE kinetic energy is NOT 0.0!
        expected_ke0 = 0.5 * (0.5^2 + 0.5^2 + 0.3^2 + 0.3^2)
        @test isapprox(d.kinetic_energy[1], expected_ke0; rtol=1e-12)
        @test all(isfinite, d.virial)

        # Nested MSDObservable inside TableWriter without being in sim.observables auto-enables unwrapping!
        mktempdir() do tmp
            msd = MSDObservable(allp; name=:msd_nested)
            tw = TableWriter(joinpath(tmp, "msd.csv"); every=2, observables=[msd => [:msd]])
            sim_msd = Simulation(sys; groups=Groups(allp), writers=[tw], precision=Float64,
                integrator=Integrator(dt=1e-3, forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:all)],
                                      methods=[ConstantVolume(allp)]))
            prepare!(sim_msd)
            @test state(sim_msd).rx_unwrap !== nothing
            run!(sim_msd, Stage(:m, steps=4; progress=false))
            @test length(readlines(joinpath(tmp, "msd.csv"))) == 3
        end
    end

    @testset "4B: GSDWriter(observables=...) & TableWriter :log Time/counts & Per-writer interval isolation" begin
        cfg = hex_random_2d(12, 1.0, 0.30; T=Float64)
        tids = Int32[isodd(i) ? 1 : 2 for i in 1:12]
        sys = ParticleSystem(cfg; types=[:A, :B], typeids=tids, masses=Dict(:A => 1.0, :B => 1.0))
        allp = Group(:all, AllSelection())
        thermo = ThermodynamicObservable(allp; name=:thermo)
        bath = BathExchangeObservable(name=:bath)
        coll = CollisionObservable(name=:coll)

        mktempdir() do tmp
            gsd_path = joinpath(tmp, "obs.gsd")
            log_path = joinpath(tmp, "obs.log")
            fast_csv = joinpath(tmp, "fast.csv")
            slow_csv = joinpath(tmp, "slow.csv")
            dt = 2e-3

            w_gsd = GSDWriter(gsd_path; every=3, write_start=false,
                              observables=[thermo => [:temperature, :potential_energy], bath => [:heat]])
            w_log = TableWriter(log_path; every=3,
                                observables=[thermo => [:temperature], coll => [:counts, :rate, :pair_counts]])
            w_fast = TableWriter(fast_csv; every=2,
                                 observables=[bath => [:heat, :entropy], coll => [:counts],
                                              thermo => [:potential_energy_accumulated]])
            w_slow = TableWriter(slow_csv; every=6,
                                 observables=[bath => [:heat, :entropy], coll => [:counts],
                                              thermo => [:potential_energy_accumulated]])

            sim = Simulation(sys; groups=Groups(allp), observables=[thermo, bath, coll],
                writers=[w_gsd, w_log, w_fast, w_slow], precision=Float64, seed=321,
                integrator=Integrator(dt=dt, scheme=BAOAB(),
                    forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:neighborlist,
                                neighborlist=CellList(buffer=0.25, capacity=32))],
                    methods=[Langevin(allp; gamma=2.0, kT=1.0)]))
            run!(sim, Stage(:iso, steps=6; progress=false))

            # GSDWriter wrote requested observables into log/observables/...
            t_f1 = read_gsd_log(gsd_path, "log/observables/thermo/temperature"; frame=1)
            u_f2 = read_gsd_log(gsd_path, "log/observables/thermo/potential_energy"; frame=2)
            q_f2 = read_gsd_log(gsd_path, "log/observables/bath/heat"; frame=2)
            @test t_f1 !== nothing && length(t_f1) == 1 && isfinite(t_f1[1]) && t_f1[1] > 0
            @test u_f2 !== nothing && length(u_f2) == 1 && isfinite(u_f2[1])
            @test q_f2 !== nothing && length(q_f2) == 1 && isfinite(q_f2[1])

            # TableWriter :log writes actual Time (3*dt = 0.006, 6*dt = 0.012) and honors :counts vs :rate
            log_lines = readlines(log_path)
            @test length(log_lines) == 3
            @test occursin("Time", log_lines[1])
            @test occursin("collision counts", log_lines[1])
            @test occursin("collision rate", log_lines[1])
            @test occursin("A/A collision counts", log_lines[1])
            t_col1 = parse(Float64, strip(split(log_lines[2], '|')[1]))
            t_col2 = parse(Float64, strip(split(log_lines[3], '|')[1]))
            @test isapprox(t_col1, 3 * dt; rtol=1e-4)
            @test isapprox(t_col2, 6 * dt; rtol=1e-4)

            # Per-writer interval isolation: slow(every=6) == sum of fast(every=2) over steps 2, 4, 6!
            parse_csv(p) = [parse.(Float64, split(l, ',')) for l in readlines(p)[2:end]]
            rows_fast = parse_csv(fast_csv)
            rows_slow = parse_csv(slow_csv)
            @test length(rows_fast) == 3
            @test length(rows_slow) == 1
            # Columns: 1=step, 2=bath.heat, 3=bath.entropy, 4=coll.counts, 5=thermo.potential_energy_accumulated
            # TableWriter CSV formats floats with %.8g (8 significant digits)
            @test isapprox(rows_slow[1][2], sum(r[2] for r in rows_fast); rtol=1e-6, atol=1e-8)
            @test isapprox(rows_slow[1][3], sum(r[3] for r in rows_fast); rtol=1e-6, atol=1e-8)
            @test isapprox(rows_slow[1][4], sum(r[4] for r in rows_fast); atol=1e-12)
            @test isapprox(rows_slow[1][5], sum(r[5] for r in rows_fast); rtol=1e-6, atol=1e-8)
            @test !isapprox(rows_slow[1][2], rows_fast[end][2]; rtol=1e-3, atol=1e-6)
        end
    end

    @testset "4C: ThermodynamicObservable DOF/precision/laziness & BathExchangeObservable refresh" begin
        # 1. Default fields omit *_accumulated
        allp = Group(:all, AllSelection())
        th = ThermodynamicObservable(allp; name=:th)
        @test !(:kinetic_energy_accumulated in Workflow.observable_default_fields(th))
        @test !(:virial_accumulated in Workflow.observable_default_fields(VirialObservable(allp)))

        # 2. Kinetic-only sampling does NOT trigger potential/virial recomputation
        sys = ParticleSystem(
            [(0.0, 0.0, 0.0), (1.05, 0.0, 0.0), (3.0, 0.0, 0.0), (4.05, 0.0, 0.0)];
            box=PeriodicBox((12.0, 12.0, 12.0)),
            velocities=[(1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)],
            types=[:A, :B], typeids=Int32[1, 1, 2, 2],
        )
        gA = Group(:gA, TypeSelection(:A))
        sim = Simulation(sys; groups=Groups(allp, gA), precision=Float64,
            integrator=Integrator(dt=1e-3, forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:all)],
                                  methods=[ConstantVolume(allp)]))
        prepare!(sim)
        st = state(sim)
        SimulationCore.invalidate_forces!(st)
        @test !st.energy_valid
        @test !Workflow.observable_requires_energy(th, [:temperature, :kinetic_energy])
        s_kin = Workflow.sample_observable(sim, th; fields=[:temperature, :kinetic_energy])
        @test !st.energy_valid   # did NOT force expensive potential/virial evaluation!
        @test isapprox(s_kin.kinetic_energy, 2.0; rtol=1e-12)
        @test isapprox(s_kin.temperature, 2.0 * 2.0 / (3 * 4); rtol=1e-12)

        # 3. FREEZE_HOLD DOF subtraction
        Filters.freeze_particles!(st; filter=Filters.Indices([3, 4]), mode=:hold)
        copyto!(st.vx, [1.0, -1.0, 0.0, 0.0])
        copyto!(st.vy, [0.0, 0.0, 0.0, 0.0])
        copyto!(st.vz, [0.0, 0.0, 0.0, 0.0])
        s_frz = Workflow.sample_observable(sim, th; fields=[:temperature, :kinetic_energy])
        # Only 2 mobile particles => dof = 3 * 2 = 6; K = 1.0 => T = 2*1.0/6 = 1/3
        @test isapprox(s_frz.kinetic_energy, 1.0; rtol=1e-12)
        @test isapprox(s_frz.temperature, 2.0 * 1.0 / 6.0; rtol=1e-12)
        Filters.unfreeze_particles!(st)

        # 4. Rigid water: whole-system DOF subtracted, subgroup non-temperature works!
        oh = 0.1; hh = 0.1632993161855452
        dx = hh / 2; dy = sqrt(oh^2 - dx^2)
        sys_w = ParticleSystem(
            [(0.0, 0.0, 0.0), (dx, dy, 0.0), (-dx, dy, 0.0), (1.0, 1.0, 1.0)];
            box=PeriodicBox((3.0, 3.0, 3.0)),
            velocities=[(0.1, 0.0, 0.0), (0.1, 0.0, 0.0), (0.1, 0.0, 0.0), (0.2, 0.0, 0.0)],
            types=[:O, :H, :Ar], typeids=Int32[1, 2, 2, 3],
            masses=Dict(:O => 16.0, :H => 1.0, :Ar => 40.0),
        )
        g_ar = Group(:ar, TypeSelection(:Ar))
        sim_w = Simulation(sys_w; groups=Groups(allp, g_ar), precision=Float64,
            integrator=Integrator(dt=1e-3, forces=[WCA(epsilon=0.0, sigma=0.1, pairs=:all)],
                                  methods=[ConstantVolume(allp)]))
        prepare!(sim_w)
        attach_rigid_water!(state(sim_w), [(1, 2, 3)]; oh=oh, hh=hh)
        th_w = ThermodynamicObservable(allp; name=:allw)
        th_ar = ThermodynamicObservable(g_ar; name=:arw)
        s_allw = Workflow.sample_observable(sim_w, th_w; fields=[:temperature, :kinetic_energy])
        # dof = 3*4 - 3 = 9
        @test isapprox(s_allw.temperature, 2.0 * s_allw.kinetic_energy / 9.0; rtol=1e-12)
        # Subgroup kinetic_energy / potential_energy must NOT throw when :temperature is not requested!
        s_ar = Workflow.sample_observable(sim_w, th_ar; fields=[:kinetic_energy, :potential_energy])
        @test isapprox(s_ar.kinetic_energy, 0.5 * 40.0 * 0.2^2; rtol=1e-12)
        @test_throws ArgumentError Workflow.sample_observable(sim_w, th_ar; fields=[:temperature])

        # 5. BathExchangeObservable refreshes stale energies when :extended_hamiltonian is requested
        sim_nhc = Simulation(sys; groups=Groups(allp), precision=Float64,
            integrator=Integrator(dt=1e-3, forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:all)],
                                  methods=[ConstantVolume(allp; thermostat=NoseHooverChain(kT=1.0, tau=0.1))]))
        run!(sim_nhc, Stage(:b, steps=2; compute_energy=false, progress=false))
        st_nhc = state(sim_nhc)
        @test !st_nhc.energy_valid
        b_ext = Workflow.sample_observable(sim_nhc, BathExchangeObservable(); fields=[:extended_hamiltonian])
        @test st_nhc.energy_valid   # energy WAS refreshed!
        @test isfinite(b_ext.extended_hamiltonian)
    end

    # =========================================================================
    # 5. GSDIO.jl, RestartIO.jl, System.jl, Electrostatics.jl, Dispersion.jl
    # =========================================================================
    @testset "5A: GSD position_unwrapped OVITO type code & sorted particles/image round-trip" begin
        for T in (Float32, Float64)
            mktempdir() do tmp
                path = joinpath(tmp, "unwrap_$(T).gsd")
                N = 6; L = T(10.0)
                st = SimulationCore.build_simulation(;
                    N=N, box=(L, L, L), cutoff=T(2.0), skin=T(0.3), cap=Int32(16),
                    use_neighborlist=true, spatial_reorder=true, unwrapped_positions=true,
                    precision=(T === Float32 ? :f32 : :f64), dt=T(1e-3),
                )
                # Deliberately permute slots: slot k holds build-time particle perm[k]
                perm = Int32[6, 4, 2, 5, 3, 1]
                copyto!(st.tag, perm)
                # Assign distinct wrapped coords & image shifts in build-time id order, then place in slot order
                rx_id = T[-2.0, -1.0, 0.5, 1.5, 2.5, 3.0]
                ry_id = T[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
                rz_id = T[-0.5, 0.5, -1.5, 1.5, -2.5, 2.5]
                ix_id = Int32[2, -1, 0, 3, -2, 1]
                iy_id = Int32[0, 1, -1, 2, 0, -3]
                iz_id = Int32[-2, 0, 1, -1, 2, 0]
                copyto!(st.rx, rx_id[perm]); copyto!(st.ry, ry_id[perm]); copyto!(st.rz, rz_id[perm])
                copyto!(st.rx_unwrap, (rx_id .+ T.(ix_id) .* L)[perm])
                copyto!(st.ry_unwrap, (ry_id .+ T.(iy_id) .* L)[perm])
                copyto!(st.rz_unwrap, (rz_id .+ T.(iz_id) .* L)[perm])

                gsd_open(path) do h
                    write_gsd_frame!(h, st; step=42, types_names=["A"], write_unwrapped=true)
                end

                # Check raw on-disk OVITO type code (9 = Float32, 10 = Float64)
                r = GSDFiles.open_read(path)
                try
                    ents = GSDFiles._entries_for_frame(r, UInt64(0))
                    e = GSDFiles._maybe_one(r, ents, "particles/position_unwrapped")
                    @test e !== nothing
                    @test e.type == (T === Float32 ? UInt8(9) : UInt8(10))
                finally
                    GSDFiles.close(r)
                end

                # Check read_gsd_frame! reads both position_unwrapped and unpermuted image in build-time id order!
                frame = read_gsd_frame!(path)
                @test haskey(frame.particle_properties, :position_unwrapped)
                pu = frame.particle_properties[:position_unwrapped]
                @test eltype(pu) === T
                @test size(pu) == (N, 3)
                @test pu[:, 1] ≈ (rx_id .+ T.(ix_id) .* L)
                @test pu[:, 2] ≈ (ry_id .+ T.(iy_id) .* L)
                @test pu[:, 3] ≈ (rz_id .+ T.(iz_id) .* L)
                @test haskey(frame.particle_properties, :image)
                img = frame.particle_properties[:image]
                @test img[:, 1] == ix_id
                @test img[:, 2] == iy_id
                @test img[:, 3] == iz_id
            end
        end
    end

    @testset "5B: Unified frame= vs step= across all GSD readers + dispersion exceptions" begin
        mktempdir() do tmp
            path = joinpath(tmp, "multi_frame.gsd")
            L = 10.0
            pos = [(0.0, 0.0, 0.0), (1.5, 0.0, 0.0), (0.0, 1.5, 0.0), (1.5, 1.5, 0.0)]
            q = [1.0, -1.0, 1.0, -1.0]
            sys = ParticleSystem(pos; box=PeriodicBox((L, L, L)), types=[:Na, :Cl],
                                 typeids=Int32[1, 2, 1, 2], charges=Dict(1 => 1.0, 2 => -1.0),
                                 topology=Topology(bonds=[(1, 2)], exclusions=[(1, 2)]))
            # Verify Int dict keys in _normalize_charges worked!
            @test sys.charges == q

            allp = Group(:all, AllSelection())
            es = PME(coulomb_prefactor=1.0, real_cutoff=3.0, alpha=1.0, mesh=(16, 16, 16), order=4,
                     scaled_pairs=[(3, 4, 0.5)])
            disp = DispersionPME(real_cutoff=3.0, beta=1.0, mesh=(16, 16, 16), order=4)
            sim = Simulation(sys; groups=Groups(allp), precision=Float64,
                integrator=Integrator(dt=1e-3,
                    forces=[LennardJones(epsilon=1.0, sigma=1.0, cutoff=3.0, pairs=:neighborlist,
                                         neighborlist=ClusterPairList(buffer=0.2)), es, disp],
                    methods=[ConstantVolume(allp)]))
            prepare!(sim)
            st = state(sim)
            # Frame 1 -> step=2 (intentionally collides with frame index 2!), Frame 2 -> step=100
            gsd_open(path) do h
                write_gsd_frame!(h, st; step=2, types_names=["Na", "Cl"],
                                 logs=("log/dispersion/exceptions" => Float64[1.0, 2.0, 0.0, 3.0, 4.0, 0.5],))
                st.rx .+= 0.1
                write_gsd_frame!(h, st; step=100, types_names=["Na", "Cl"])
            end

            # Strict 1-based frame= vs strict simulation step=
            @test read_gsd_frame!(path; frame=1).step == 2
            @test read_gsd_frame!(path; frame=2).step == 100
            @test read_gsd_frame!(path; frame=-1).step == 100
            @test read_gsd_frame!(path; step=2).step == 2
            @test read_gsd_frame!(path; step=100).step == 100
            @test_throws ArgumentError read_gsd_frame!(path; step=1)         # no frame has step 1!
            @test_throws ArgumentError read_gsd_frame!(path; frame=0)        # 1-based!
            @test_throws ArgumentError read_gsd_frame!(path; frame=3)        # out of range!
            @test_throws ArgumentError read_gsd_frame!(path; frame=1, step=2)

            # ParticleSystem.from_gsd matches frame= strictly (frame=2 gives step 100, NOT step 2!)
            @test ParticleSystem.from_gsd(path; frame=1).metadata[:step] == 2
            @test ParticleSystem.from_gsd(path; frame=2).metadata[:step] == 100
            @test ParticleSystem.from_gsd(path; step=2).metadata[:step] == 2
            @test ParticleSystem.from_gsd(path; step=100).metadata[:step] == 100
            @test_throws ArgumentError ParticleSystem.from_gsd(path; step=1)

            # electrostatics_from_gsd & dispersion_from_gsd match frame= and step= + dispersion exceptions!
            e_f1 = electrostatics_from_gsd(path; frame=1)
            e_s100 = electrostatics_from_gsd(path; step=100)
            @test e_f1 isa PME && e_s100 isa PME
            d_f1 = dispersion_from_gsd(path; frame=1)
            d_s100 = dispersion_from_gsd(path; step=100)
            @test d_f1 isa DispersionPME && d_s100 isa DispersionPME
            @test d_f1.scaled_pairs == Tuple{Int32,Int32,Float64}[(1, 2, 0.0), (3, 4, 0.5)]
            @test d_s100.scaled_pairs == Tuple{Int32,Int32,Float64}[(1, 2, 0.0), (3, 4, 0.5)]
            @test_throws ArgumentError dispersion_from_gsd(path; step=1)
            @test_throws ArgumentError electrostatics_from_gsd(path; frame=1, step=2)
        end
    end

    @testset "5C: Frame-0 inheritance on frame > 1 & ParticleSystem(frame) topology preservation" begin
        mktempdir() do tmp
            path = joinpath(tmp, "inherit.gsd")
            # Write standard HOOMD-style GSD: frame 0 has static properties/topology, frame 1 has ONLY step & positions!
            gsd_open(path) do h
                GSDFiles.write_configuration_step!(h, UInt64(0))
                GSDFiles.write_configuration_dimensions!(h, UInt8(3))
                GSDFiles.write_configuration_box!(h, Float32[10, 10, 10, 0, 0, 0])
                GSDFiles.write_particles_N!(h, 4)
                GSDFiles.write_particles_types!(h, ["A", "B"])
                GSDFiles.write_particles_typeid!(h, UInt32[0, 1, 0, 1])
                GSDFiles.write_particles_position!(h, Float32[0 0 0; 1 0 0; 2 0 0; 3 0 0])
                GSDFiles.write_particles_velocity!(h, Float32[0.1 0 0; 0.2 0 0; 0.3 0 0; 0.4 0 0])
                GSDFiles.write_particles_mass!(h, Float32[1.0, 2.0, 1.0, 2.0])
                GSDFiles.write_particles_charge!(h, Float32[0.5, -0.5, 0.5, -0.5])
                GSDFiles.write_particles_diameter!(h, Float32[1.2, 1.4, 1.2, 1.4])
                GSDFiles.write_chunk_raw!(h.user, "particles/image";
                                          type_code=UInt8(GSDFiles.GSD_TYPE_INT32 + 0x01),
                                          N=4, M=3, data=GSDFiles.rowmajor(Int32[1 0 0; 0 1 0; 0 0 1; -1 0 0]))
                GSDFiles.write_bonds_N!(h, 3)
                GSDFiles.write_bonds_types!(h, ["b1"])
                GSDFiles.write_bonds_typeid!(h, UInt32[0, 0, 0])
                GSDFiles.write_bonds_group!(h, UInt32[0 1; 1 2; 2 3])
                GSDFiles.write_angles_N!(h, 2)
                GSDFiles.write_angles_types!(h, ["a1"])
                GSDFiles.write_angles_typeid!(h, UInt32[0, 0])
                GSDFiles.write_angles_group!(h, UInt32[0 1 2; 1 2 3])
                GSDFiles.write_dihedrals_N!(h, 1)
                GSDFiles.write_dihedrals_types!(h, ["d1"])
                GSDFiles.write_dihedrals_typeid!(h, UInt32[0])
                GSDFiles.write_dihedrals_group!(h, UInt32[0 1 2 3])
                GSDFiles.write_impropers_N!(h, 1)
                GSDFiles.write_impropers_types!(h, ["i1"])
                GSDFiles.write_impropers_typeid!(h, UInt32[0])
                GSDFiles.write_impropers_group!(h, UInt32[0 1 2 3])
                GSDFiles.write_chunk_raw!(h.user, "constraints/N"; type_code=GSDFiles._R_UINT32, N=1, M=1, data=UInt32[1])
                GSDFiles.write_chunk_raw!(h.user, "constraints/group"; type_code=GSDFiles._R_UINT32, N=1, M=2, data=UInt32[0, 1])
                GSDFiles.write_chunk_raw!(h.user, "constraints/value"; type_code=UInt8(10), N=1, M=1, data=Float64[1.0])
                GSDFiles.write_chunk_raw!(h.user, "pairs/N"; type_code=GSDFiles._R_UINT32, N=1, M=1, data=UInt32[1])
                GSDFiles.write_chunk_raw!(h.user, "pairs/group"; type_code=GSDFiles._R_UINT32, N=1, M=2, data=UInt32[0, 3])
                GSDFiles.end_frame!(h)

                # Frame 2 (index 1): ONLY step and updated positions!
                GSDFiles.write_configuration_step!(h, UInt64(10))
                GSDFiles.write_particles_position!(h, Float32[0.1 0 0; 1.1 0 0; 2.1 0 0; 3.1 0 0])
                GSDFiles.end_frame!(h)
            end

            f2 = read_gsd_frame!(path; frame=2)
            @test f2.step == 10
            @test f2.rx ≈ Float32[0.1, 1.1, 2.1, 3.1]
            @test f2.vx ≈ Float32[0.1, 0.2, 0.3, 0.4]
            @test f2.particle_properties[:mass] ≈ Float32[1.0, 2.0, 1.0, 2.0]
            @test f2.particle_properties[:charge] ≈ Float32[0.5, -0.5, 0.5, -0.5]
            @test f2.particle_properties[:diameter] ≈ Float32[1.2, 1.4, 1.2, 1.4]
            @test f2.particle_properties[:image] == Int32[1 0 0; 0 1 0; 0 0 1; -1 0 0]
            @test f2.topology.bonds.N == 3
            @test f2.topology.angles.N == 2
            @test f2.topology.dihedrals.N == 1
            @test f2.topology.impropers.N == 1
            @test f2.topology.constraints.N == 1
            @test f2.topology.constraints.value ≈ [1.0]
            @test f2.topology.special_pairs.N == 1

            # ParticleSystem(frame) MUST preserve frame.topology (not wipe it with empty Topology()!)
            ps = ParticleSystem(f2)
            @test length(ps.topology.bonds) == 3
            @test length(ps.topology.angles) == 2
            @test length(ps.topology.dihedrals) == 1
            @test length(ps.topology.impropers) == 1
            @test haskey(ps.topology.metadata, :constraints)
            @test haskey(ps.topology.metadata, :special_pairs)
        end
    end

    @testset "5D: GSDIO serialization of rigid water, constraint clusters, typed bonded, standalone lj_exceptions" begin
        mktempdir() do tmp
            # 1. Rigid water + constraint clusters + typed bonded (bonds, angles, dihedrals, impropers) + standalone lj_exceptions
            oh = 0.1; hh = 0.1632993161855452
            dx = hh / 2; dy = sqrt(oh^2 - dx^2)
            pos = [
                # Water molecule (atoms 1, 2, 3)
                (0.0, 0.0, 0.0), (dx, dy, 0.0), (-dx, dy, 0.0),
                # 4-atom solute chain (atoms 4, 5, 6, 7) + constrained X-H (atoms 8, 9)
                (1.0, 0.0, 0.0), (1.15, 0.0, 0.0), (1.25, 0.12, 0.0), (1.40, 0.12, 0.10),
                (2.0, 0.0, 0.0), (2.11, 0.0, 0.0),
            ]
            topo = Topology(
                bonds=[(4, 5), (5, 6), (6, 7)],
                bond_types=[:h1, :h2, :h1],
                angles=[(4, 5, 6), (5, 6, 7)],
                angle_types=[:a1, :a2],
                dihedrals=[(4, 5, 6, 7)],
                impropers=[(4, 5, 6, 7)],
            )
            sys = ParticleSystem(pos; box=PeriodicBox((5.0, 5.0, 5.0)),
                                 types=[:O, :H, :C], typeids=Int32[1, 2, 2, 3, 3, 3, 3, 3, 2],
                                 masses=Dict(:O => 16.0, :H => 1.0, :C => 12.0), topology=topo)
            allp = Group(:all, AllSelection())
            sim = Simulation(sys; groups=Groups(allp), precision=Float64,
                integrator=Integrator(dt=1e-3,
                    forces=[
                        LennardJones(epsilon=0.5, sigma=0.3, cutoff=1.0, pairs=:neighborlist,
                                     neighborlist=ClusterPairList(buffer=0.2),
                                     scaled_pairs=[(4, 7, 0.5)]),
                        HarmonicBondForce(k=500.0, r0=0.15, type=:h1),
                        HarmonicBondForce(k=400.0, r0=0.15, type=:h2),
                        HarmonicAngleForce(k=50.0, theta0=1.9, type=:a1),
                        HarmonicAngleForce(k=40.0, theta0=2.0, type=:a2),
                        PeriodicDihedralForce(k=2.0, n=3, phase=0.0),
                        HarmonicImproperForce(k=10.0, chi0=0.0),
                    ],
                    methods=[ConstantVolume(allp)]))
            prepare!(sim)
            st = state(sim)
            attach_rigid_water!(st, [(1, 2, 3)]; oh=oh, hh=hh)
            attach_constraint_clusters!(st, [(8, 9, 0.11)]; project_initial=false)

            path = joinpath(tmp, "full_topo_constraints.gsd")
            # Must NOT throw ArgumentError for rigid_water/constraint_clusters!
            gsd_open(path) do h
                write_gsd_frame!(h, st; step=5, types_names=["O", "H", "C"])
            end
            # Still rejects `nothing` handle cleanly
            @test_throws ArgumentError write_gsd_frame!(nothing, st)

            f = read_gsd_frame!(path)
            @test f.step == 5
            @test f.topology.bonds.N == 3
            @test f.topology.angles.N == 2
            @test f.topology.dihedrals.N == 1
            @test f.topology.impropers.N == 1
            @test f.topology.constraints.N == 4   # 3 water + 1 cluster constraint
            @test length(f.topology.constraints.value) == 4
            @test isapprox(f.topology.constraints.value[1], oh; rtol=1e-12)
            @test isapprox(f.topology.constraints.value[3], hh; rtol=1e-12)
            @test isapprox(f.topology.constraints.value[4], 0.11; rtol=1e-12)
            @test f.topology.constraints.group[1, :] == Int32[1, 2]
            @test f.topology.constraints.group[4, :] == Int32[8, 9]

            # Standalone st.lj_exceptions persisted without electrostatics!
            lj_exc = read_gsd_log(path, "log/nonbonded/lj_exceptions")
            @test lj_exc !== nothing
            @test lj_exc == Float64[4.0, 7.0, 0.5]
        end
    end
end
