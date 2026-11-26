using Test
using Random
using Statistics: mean
using CUDA
using StaticArrays: SVector
using ParticleDynamics
using ParticleDynamics: SimulationCore, Workflow, Filters, DeviceEngine, RigidWaterConstraints

CUDA.allowscalar(false)

struct _P1DEHarmonicTrap3D <: AbstractExternalPotential
    k::Float64
end

function SimulationCore.external_forces!(pot::_P1DEHarmonicTrap3D, st::SimulationState{T}, compute_energy::Bool) where {T}
    kT = T(pot.k)
    @. st.fx = -kT * st.rx
    @. st.fy = -kT * st.ry
    if st.rz !== nothing
        @. st.fz = -kT * st.rz
    end
    if compute_energy
        N = length(st.rx)
        e = if st.rz !== nothing
            0.5 * pot.k * CUDA.mapreduce((x, y, z) -> Float64(x)^2 + Float64(y)^2 + Float64(z)^2, +, st.rx, st.ry, st.rz; init=0.0)
        else
            0.5 * pot.k * CUDA.mapreduce((x, y) -> Float64(x)^2 + Float64(y)^2, +, st.rx, st.ry; init=0.0)
        end
        fill!(st.Epot, T(e / max(N, 1)))
        fill!(st.virial_nonbonded, zero(T))
    end
    return nothing
end

function _p1de_lj_fluid(; n=6, rho=0.65)
    N = n^3
    L = cbrt(N / rho)
    a = L / n
    pos = [((i - 0.5) * a - L / 2, (j - 0.5) * a - L / 2, (k - 0.5) * a - L / 2)
           for i in 1:n for j in 1:n for k in 1:n]
    return ParticleSystem(pos; box=PeriodicBox((L, L, L))), L
end

function _p1de_water_box(; n=4, L=2.0, oh=0.1, hh=0.163298)
    n_mol = n^3
    a = L / n
    dx_h = sqrt(oh^2 - 0.25 * hh^2)
    shape = (
        SVector{3,Float64}(0.0, 0.0, 0.0),
        SVector{3,Float64}(dx_h, 0.5 * hh, 0.0),
        SVector{3,Float64}(dx_h, -0.5 * hh, 0.0),
    )
    pos = SVector{3,Float64}[]
    typeids = Int32[]
    triples = NTuple{3,Int32}[]
    idx = Int32(0)
    for i in 1:n, j in 1:n, k in 1:n
        o = SVector{3,Float64}((i - 0.5) * a - L / 2, (j - 0.5) * a - L / 2, (k - 0.5) * a - L / 2)
        io = idx + Int32(1); ih1 = idx + Int32(2); ih2 = idx + Int32(3)
        idx += Int32(3)
        push!(triples, (io, ih1, ih2))
        for m in 1:3
            p = o + shape[m]
            w = SVector{3,Float64}(
                p[1] - L * round(p[1] / L),
                p[2] - L * round(p[2] / L),
                p[3] - L * round(p[3] / L),
            )
            push!(pos, w)
        end
        push!(typeids, Int32(1), Int32(2), Int32(2))
    end
    sys = ParticleSystem(
        pos;
        box=PeriodicBox((L, L, L)),
        types=[:O, :H],
        typeids=typeids,
        masses=Dict(:O => 15.9994, :H => 1.008),
    )
    return sys, triples
end

function _p1de_dimer_box(; n=4, rho=0.45, r0=0.95)
    n_mol = n^3
    N = 2 * n_mol
    L = cbrt(N / rho)
    a = L / n
    pos = SVector{3,Float64}[]
    bonds = Tuple{Int32,Int32}[]
    typeids = Int32[]
    idx = Int32(0)
    for i in 1:n, j in 1:n, k in 1:n
        cx = (i - 0.5) * a - L / 2
        cy = (j - 0.5) * a - L / 2
        cz = (k - 0.5) * a - L / 2
        p1 = SVector{3,Float64}(cx - 0.5 * r0, cy, cz)
        p2 = SVector{3,Float64}(cx + 0.5 * r0, cy, cz)
        # wrap
        w1 = SVector{3,Float64}(p1[1] - L * round(p1[1] / L), p1[2], p1[3])
        w2 = SVector{3,Float64}(p2[1] - L * round(p2[1] / L), p2[2], p2[3])
        push!(pos, w1, w2)
        push!(bonds, (idx + Int32(1), idx + Int32(2)))
        push!(typeids, Int32(1), Int32(2))
        idx += Int32(2)
    end
    sys = ParticleSystem(
        pos;
        box=PeriodicBox((L, L, L)),
        types=[:C, :H],
        typeids=typeids,
        masses=Dict(:C => 12.0, :H => 1.0),
        topology=Topology(bonds=bonds),
    )
    return sys, bonds
end

function _max_water_err(st, triples, oh, hh)
    rx = Array(st.rx); ry = Array(st.ry); rz = Array(st.rz)
    box = Float64.(st.box3)
    maxerr = 0.0
    for (o, h1, h2) in triples
        for (a, b, target) in ((o, h1, oh), (o, h2, oh), (h1, h2, hh))
            dx = Float64(rx[b]) - Float64(rx[a]); dx -= box[1] * round(dx / box[1])
            dy = Float64(ry[b]) - Float64(ry[a]); dy -= box[2] * round(dy / box[2])
            dz = Float64(rz[b]) - Float64(rz[a]); dz -= box[3] * round(dz / box[3])
            maxerr = max(maxerr, abs(sqrt(dx^2 + dy^2 + dz^2) - target))
        end
    end
    return maxerr
end

function _max_bond_err(st, pairs)
    rx = Array(st.rx); ry = Array(st.ry); rz = Array(st.rz)
    box = Float64.(st.box3)
    maxerr = 0.0
    for (a, b, target) in pairs
        dx = Float64(rx[b]) - Float64(rx[a]); dx -= box[1] * round(dx / box[1])
        dy = Float64(ry[b]) - Float64(ry[a]); dy -= box[2] * round(dy / box[2])
        dz = Float64(rz[b]) - Float64(rz[a]); dz -= box[3] * round(dz / box[3])
        maxerr = max(maxerr, abs(sqrt(dx^2 + dy^2 + dz^2) - target))
    end
    return maxerr
end

@testset "Phase 1D: Workflow GPU Barostats, PressureObservable & Feature Parity" begin
    _subset = get(ENV, "PD_P1DE_SUBSET", "all")

    # =========================================================================
    # 1. GPU-resident StochasticCellRescaling across integrators & super-batches
    # =========================================================================
    if _subset in ("all", "1")
    @testset "1. GPU-resident StochasticCellRescaling (BAOAB, BAOABFast, CSVR, NHC, VV, GSM, NVE + super-batch)" begin
        allp = Group(:all, AllSelection())
        cases = [
            ("BAOAB", BAOAB(), [Langevin(allp; gamma=1.0, kT=1.2)], Float64),
            ("BAOABFast", BAOABFast(), [Langevin(allp; gamma=1.0, kT=1.2)], Float32),
            ("VelocityVerlet+Langevin", VelocityVerlet(), [Langevin(allp; gamma=1.0, kT=1.2)], Float64),
            ("GSM+Langevin", GSM(), [Langevin(allp; gamma=1.0, kT=1.2)], Float64),
            ("CSVR", VelocityVerlet(), [ConstantVolume(allp; thermostat=CSVR(kT=1.2, tau=0.2))], Float64),
            ("NoseHooverChain", VelocityVerlet(), [ConstantVolume(allp; thermostat=NoseHooverChain(kT=1.2, tau=0.2))], Float64),
            ("NVE", VelocityVerlet(), [ConstantVolume(allp)], Float64),
        ]
        for (label, scheme, methods, prec) in cases
            sys, L0 = _p1de_lj_fluid(n=6, rho=0.72)
            cr = StochasticCellRescaling(pressure=1.5, kT=1.2, compressibility=0.1, tau=0.6, interval=5, seed=101)
            sim = Simulation(
                sys;
                groups=Groups(allp),
                precision=prec,
                seed=11,
                integrator=Integrator(
                    dt=0.002,
                    scheme=scheme,
                    forces=[LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.2, pairs=:neighborlist,
                                         neighborlist=ClusterPairList(buffer=0.25, list_intervals=(20, 4)))],
                    methods=methods,
                    barostat=cr,
                ),
            )
            prepare!(sim)
            st = state(sim)
            @test st.pressure_control !== nothing
            @test sim.metadata[:barostat_context].device_attached == true

            run!(sim, Stage(:npt_warm, steps=100; progress=false))
            run!(sim, Stage(:npt, steps=100; progress=false))
            d = barostat_diagnostics(sim)
            @test d.events == 40
            @test isfinite(d.volume) && d.volume > 0.0
            @test d.volume != L0^3
            @test isfinite(d.last_pressure)
            @test all(isfinite, Array(st.rx))
            @test all(isfinite, Array(st.vx))
            # Verify zero-sync NPT super-batch graph was captured and used on :cluster
            @test st.engine !== nothing
            @test any(k -> k isa Tuple && first(k) in (:npt_cr_cycle, :npt_cr_plain), keys(st.engine.batches))
        end

        # Verify equilibrium pressure & density stability on a longer GPU C-rescale run
        sys_eq, _ = _p1de_lj_fluid(n=6, rho=0.65)
        p_obs = PressureObservable(name=:press)
        mem = InMemoryWriter(every=25, observables=[p_obs => [:pressure, :density, :volume]])
        cr_eq = StochasticCellRescaling(pressure=2.0, kT=1.5, compressibility=0.15, tau=0.4, interval=5, seed=202)
        sim_eq = Simulation(
            sys_eq;
            groups=Groups(allp),
            observables=[p_obs],
            writers=[mem],
            precision=Float64,
            seed=22,
            integrator=Integrator(
                dt=0.002,
                scheme=BAOABFast(),
                forces=[LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.2, pairs=:neighborlist,
                                     neighborlist=ClusterPairList(buffer=0.25, list_intervals=(20, 4)))],
                methods=[Langevin(allp; gamma=1.0, kT=1.5)],
                barostat=cr_eq,
            ),
        )
        run!(sim_eq, Stage(:eq, steps=500; progress=false))
        empty!(mem)
        run!(sim_eq, Stage(:prod, steps=1000; progress=false))
        rec = recorded_data(mem)
        @test length(rec.press.pressure) == 40
        @test all(isfinite, rec.press.pressure)
        @test 0.3 < mean(rec.press.density) < 1.1
        @test abs(mean(rec.press.pressure) - 2.0) < 1.0

        # Graceful host fallback for interval == 1 C-rescale
        sys_h, _ = _p1de_lj_fluid(n=6, rho=0.55)
        cr1 = StochasticCellRescaling(pressure=1.0, kT=1.0, compressibility=0.2, tau=0.5, interval=1, seed=303)
        sim_h = Simulation(
            sys_h;
            groups=Groups(allp),
            precision=Float64,
            seed=33,
            integrator=Integrator(
                dt=0.002,
                scheme=BAOAB(),
                forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:neighborlist,
                            neighborlist=CellList(buffer=0.3, capacity=96, rebuild_interval=10))],
                methods=[Langevin(allp; gamma=1.0, kT=1.0)],
                barostat=cr1,
            ),
        )
        prepare!(sim_h)
        @test state(sim_h).pressure_control === nothing
        @test sim_h.metadata[:barostat_context].device_attached == false
        run!(sim_h, Stage(:host_cr, steps=20; progress=false))
        @test barostat_diagnostics(sim_h).events == 20
    end
    end

    # =========================================================================
    # 2. GPU-resident MonteCarloBarostat (:isotropic, :semiisotropic, :z, :molecules)
    # =========================================================================
    if _subset in ("all", "234", "2")
    @testset "2. GPU-resident MonteCarloBarostat (:isotropic, :semiisotropic, :z, scale=:molecules)" begin
        allp = Group(:all, AllSelection())

        # 2A. :isotropic, :semiisotropic (scalar & tuple pressure), and :z on :cluster
        for (mode, press_arg) in (
            (:isotropic, 1.5),
            (:semiisotropic, (1.5, 1.8)),
            (:z, 1.5),
        )
            sys, L0 = _p1de_lj_fluid(n=6, rho=0.70)
            dv_step = mode === :isotropic ? 0.008 : 0.003
            mc = MonteCarloBarostat(pressure=press_arg, kT=1.2, interval=5,
                                    log_volume_step=dv_step, seed=401, mode=mode,
                                    scale=:atoms, tune=false)
            sim = Simulation(
                sys;
                groups=Groups(allp),
                precision=Float64,
                seed=41,
                integrator=Integrator(
                    dt=0.002,
                    scheme=BAOABFast(),
                    forces=[LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.2, pairs=:neighborlist,
                                         neighborlist=ClusterPairList(buffer=0.25, list_intervals=(20, 4)))],
                    methods=[Langevin(allp; gamma=1.0, kT=1.2)],
                    barostat=mc,
                ),
            )
            prepare!(sim)
            st = state(sim)
            @test st.pressure_control !== nothing
            @test sim.metadata[:barostat_context].device_attached == true

            run!(sim, Stage(:npt_mc_warm, steps=100; progress=false))
            had_mc_batch = any(k -> k isa Tuple && first(k) in (:npt_mc_cycle, :npt_mc_plain), keys(st.engine.batches))
            run!(sim, Stage(:npt_mc, steps=100; progress=false))
            had_mc_batch |= any(k -> k isa Tuple && first(k) in (:npt_mc_cycle, :npt_mc_plain), keys(st.engine.batches))
            d = barostat_diagnostics(sim)
            @test d.attempts == 40
            @test d.mode === mode
            @test 0.0 < d.acceptance <= 1.0
            @test all(isfinite, Array(st.rx))
            if mode === :z
                @test isapprox(Float64(st.box3[1]), L0; atol=1e-12)
                @test isapprox(Float64(st.box3[2]), L0; atol=1e-12)
                @test Float64(st.box3[3]) != L0
            elseif mode === :semiisotropic
                @test d.attempts_xy > 0 && d.attempts_z > 0
                @test isapprox(Float64(st.box3[1]), Float64(st.box3[2]); rtol=1e-12)
            end
            @test had_mc_batch
        end

        # 2B. scale=:molecules on bonded dimers with CSVR + ELL
        sys_d, bonds_d = _p1de_dimer_box(n=4, rho=0.45, r0=0.95)
        mc_mol = MonteCarloBarostat(pressure=1.0, kT=1.0, interval=5,
                                    log_volume_step=0.015, seed=501,
                                    mode=:isotropic, scale=:molecules, tune=true)
        sim_d = Simulation(
            sys_d;
            groups=Groups(allp),
            precision=Float64,
            seed=51,
            integrator=Integrator(
                dt=0.002,
                scheme=VelocityVerlet(),
                forces=[
                    WCA(epsilon=1.0, sigma=1.0, pairs=:neighborlist,
                        neighborlist=CellList(buffer=0.3, capacity=96, rebuild_interval=10)),
                    HarmonicBondForce(k=200.0, r0=0.95),
                ],
                methods=[ConstantVolume(allp; thermostat=CSVR(kT=1.0, tau=0.2))],
                barostat=mc_mol,
            ),
        )
        prepare!(sim_d)
        @test state(sim_d).pressure_control !== nothing
        run!(sim_d, Stage(:dimer_npt, steps=150; progress=false))
        d_dim = barostat_diagnostics(sim_d)
        @test d_dim.attempts == 30
        @test d_dim.scale === :molecules
        @test all(isfinite, Array(state(sim_d).rx))

        # 2C. scale=:molecules on rigid water (RigidWaterConstraint + MonteCarloBarostat + ClusterPairList)
        oh, hh = 0.1, 0.163298
        sys_w, triples_w = _p1de_water_box(n=4, L=2.2, oh=oh, hh=hh)
        tbl_w = PairTable(
            sigma=[0.3166, 0.0],
            epsilon=[0.65, 0.0],
            cutoff=[0.75, 0.0],
            type_names=[:O, :H],
        )
        mc_w = MonteCarloBarostat(pressure=1.0, kT=2.5, interval=5,
                                  log_volume_step=0.015, seed=601,
                                  mode=:isotropic, scale=:molecules, tune=true)
        sim_w = Simulation(
            sys_w;
            groups=Groups(allp),
            precision=Float64,
            seed=61,
            integrator=Integrator(
                dt=0.001,
                scheme=BAOABFast(),
                forces=[LennardJones(pair_table=tbl_w, pairs=:neighborlist,
                                     neighborlist=ClusterPairList(buffer=0.15))],
                methods=[Langevin(allp; gamma=1.0, kT=2.5)],
                constraints=[RigidWaterConstraint(triples_w; oh=oh, hh=hh)],
                barostat=mc_w,
            ),
        )
        prepare!(sim_w)
        @test state(sim_w).rigid_water !== nothing
        @test state(sim_w).pressure_control !== nothing
        run!(sim_w, Stage(:water_npt, steps=100; progress=false))
        dw = barostat_diagnostics(sim_w)
        @test dw.attempts == 20
        @test dw.scale === :molecules
        @test _max_water_err(state(sim_w), triples_w, oh, hh) < 1e-8
    end
    end

    # =========================================================================
    # 3. PressureObservable & BoxObservable in TableWriter, InMemoryWriter, GSDWriter
    # =========================================================================
    if _subset in ("all", "234", "34", "3")
    @testset "3. PressureObservable & BoxObservable (direct, TableWriter, InMemoryWriter, GSDWriter)" begin
        allp = Group(:all, AllSelection())
        sys, L0 = _p1de_lj_fluid(n=5, rho=0.60)
        p_obs = PressureObservable(name=:pressure)
        b_obs = BoxObservable(name=:box)

        # BoxObservable never requires energy/virial evaluation
        @test !Workflow.observable_requires_energy(b_obs, [:volume, :density, :box, :Lx, :Ly, :Lz])
        @test !Workflow.observable_requires_energy(p_obs, [:volume, :density, :box])
        @test Workflow.observable_requires_energy(p_obs, [:pressure])
        @test Workflow.observable_requires_energy(p_obs, [:pressure_tensor])
        @test Workflow.observable_requires_energy(p_obs, [:virial_tensor])
        @test Workflow.observable_requires_energy(p_obs, [:surface_tension])

        mktempdir() do tmp
            csv_path = joinpath(tmp, "press.csv")
            gsd_path = joinpath(tmp, "press.gsd")
            p_fields = [:pressure, :volume, :density, :box, :pressure_tensor, :virial_tensor, :surface_tension]
            tw = TableWriter(csv_path; every=10, observables=[p_obs => p_fields, b_obs => [:volume, :density]])
            mw = InMemoryWriter(every=10, observables=[p_obs => p_fields, b_obs => [:volume, :density, :box]])
            gw = GSDWriter(gsd_path; every=10, write_start=false, observables=[p_obs => p_fields])

            cr = StochasticCellRescaling(pressure=1.5, kT=1.2, compressibility=0.2, tau=0.5, interval=5, seed=701)
            sim = Simulation(
                sys;
                groups=Groups(allp),
                observables=[p_obs, b_obs],
                writers=[tw, mw, gw],
                precision=Float64,
                seed=71,
                integrator=Integrator(
                    dt=0.002,
                    scheme=BAOAB(),
                    forces=[LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.2, pairs=:neighborlist,
                                         neighborlist=ClusterPairList(buffer=0.2))],
                    methods=[Langevin(allp; gamma=1.0, kT=1.2)],
                    barostat=cr,
                ),
            )
            run!(sim, Stage(:obs_npt, steps=40; progress=false))
            st = state(sim)

            # Direct sample_observable exact parity checks
            ps = Workflow.sample_observable(sim, p_obs; fields=p_fields)
            bs = Workflow.sample_observable(sim, b_obs; fields=[:volume, :density, :box, :Lx, :Ly, :Lz])
            @test isapprox(ps.volume, cell_volume(st); rtol=1e-12)
            @test isapprox(ps.density, length(st.rx) / cell_volume(st); rtol=1e-12)
            @test isapprox(ps.pressure, mechanical_pressure(st); rtol=1e-12)
            pt = ps.pressure_tensor
            @test isapprox((pt.Pxx + pt.Pyy + pt.Pzz) / 3.0, ps.pressure; rtol=1e-12)
            wt = ps.virial_tensor
            W_ref = total_configurational_virial(st)
            @test isapprox(wt.Wxx, W_ref.xx; rtol=1e-12)
            @test isapprox(wt.Wyy, W_ref.yy; rtol=1e-12)
            @test isapprox(wt.Wzz, W_ref.zz; rtol=1e-12)
            @test isapprox(wt.Wxy, W_ref.xy; rtol=1e-12)
            @test isapprox(wt.Wxz, W_ref.xz; rtol=1e-12)
            @test isapprox(wt.Wyz, W_ref.yz; rtol=1e-12)
            @test isapprox(ps.surface_tension, 0.5 * ps.box.Lz * (pt.Pzz - 0.5 * (pt.Pxx + pt.Pyy)); rtol=1e-12)
            @test bs.volume == ps.volume && bs.density == ps.density
            @test bs.Lx == ps.box.Lx && bs.Ly == ps.box.Ly && bs.Lz == ps.box.Lz

            # TableWriter verification
            lines = readlines(csv_path)
            @test length(lines) == 5   # header + steps 10, 20, 30, 40
            hdr = split(lines[1], ",")
            for col in ("pressure.pressure", "pressure.volume", "pressure.density",
                        "pressure.box.Lx", "pressure.box.Ly", "pressure.box.Lz",
                        "pressure.pressure_tensor.Pxx", "pressure.pressure_tensor.Pyy",
                        "pressure.pressure_tensor.Pzz", "pressure.pressure_tensor.Pxy",
                        "pressure.pressure_tensor.Pxz", "pressure.pressure_tensor.Pyz",
                        "pressure.virial_tensor.Wxx", "pressure.surface_tension",
                        "box.volume", "box.density")
                @test col in hdr
            end

            # InMemoryWriter verification
            rec = recorded_data(mw)
            @test rec.step == [10, 20, 30, 40]
            @test length(rec.pressure.pressure) == 4
            @test all(isfinite, rec.pressure.pressure)
            @test all(isfinite, rec.pressure.surface_tension)
            @test isapprox(rec.pressure.pressure[end], ps.pressure; rtol=1e-12)
            @test isapprox(rec.pressure.surface_tension[end], ps.surface_tension; rtol=1e-12)
            @test isapprox(rec.pressure.pressure_tensor[end].Pzz, pt.Pzz; rtol=1e-12)
            @test isapprox(rec.box.volume[end], ps.volume; rtol=1e-12)

            # GSDWriter verification
            @test isapprox(read_gsd_log(gsd_path, "log/observables/pressure/pressure")[1], ps.pressure; rtol=1e-12)
            @test isapprox(read_gsd_log(gsd_path, "log/observables/pressure/volume")[1], ps.volume; rtol=1e-12)
            @test isapprox(read_gsd_log(gsd_path, "log/observables/pressure/density")[1], ps.density; rtol=1e-12)
            @test isapprox(read_gsd_log(gsd_path, "log/observables/pressure/surface_tension")[1], ps.surface_tension; rtol=1e-12)
            @test isapprox(read_gsd_log(gsd_path, "log/observables/pressure/pressure_tensor/Pxx")[1], pt.Pxx; rtol=1e-12)
            @test isapprox(read_gsd_log(gsd_path, "log/observables/pressure/virial_tensor/Wzz")[1], wt.Wzz; rtol=1e-12)
        end

        # 2D PressureObservable & BoxObservable
        cfg2d = hex_random_2d(16, 1.0, 0.30; T=Float64)
        sys2d = ParticleSystem(cfg2d)
        sim2d = Simulation(
            sys2d;
            groups=Groups(allp),
            observables=[p_obs, b_obs],
            precision=Float64,
            seed=72,
            integrator=Integrator(
                dt=1e-3,
                scheme=BAOAB(),
                forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:all)],
                methods=[Langevin(allp; gamma=1.0, kT=1.0)],
            ),
        )
        run!(sim2d, Stage(:run2d, steps=10; progress=false))
        p2 = Workflow.sample_observable(sim2d, p_obs; fields=[:pressure, :volume, :density, :box, :pressure_tensor, :surface_tension])
        @test isapprox(p2.pressure, mechanical_pressure(state(sim2d)); rtol=1e-12)
        @test isapprox(0.5 * (p2.pressure_tensor.Pxx + p2.pressure_tensor.Pyy), p2.pressure; rtol=1e-12)
        @test keys(p2.box) == (:Lx, :Ly)
        @test isnan(p2.surface_tension)
    end
    end

    # =========================================================================
    # 4. ExternalPotentialForce, Constraints, FreezeGroup, spatial_reorder & NVT->NPT->NVT
    # =========================================================================
    if _subset in ("all", "234", "34", "4", "4abc")
    @testset "4A. Workflow ExternalPotentialForce inside ForceField" begin
        allp = Group(:all, AllSelection())
        pos = [(0.5, -0.25, 0.1), (-0.4, 0.3, -0.2), (0.2, 0.4, 0.3), (-0.1, -0.3, -0.5)]
        sys = ParticleSystem(pos; box=PeriodicBox((10.0, 10.0, 10.0)))
        trap = _P1DEHarmonicTrap3D(4.0)
        ff = ForceField(ExternalPotentialForce(trap))
        thermo = ThermodynamicObservable(allp; name=:th)
        sim = Simulation(
            sys;
            groups=Groups(allp),
            observables=[thermo],
            precision=Float64,
            seed=81,
            integrator=Integrator(
                dt=1e-3,
                scheme=VelocityVerlet(),
                forces=ff,
                methods=[ConstantVolume(allp)],
            ),
        )
        prepare!(sim)
        st = state(sim)
        @test st.external_potential === trap
        SimulationCore.evaluate_configuration!(st, EvaluationRequest(energy=true))
        fx = Array(st.fx); fy = Array(st.fy); fz = Array(st.fz)
        @test fx ≈ [-4.0 * p[1] for p in pos]
        @test fy ≈ [-4.0 * p[2] for p in pos]
        @test fz ≈ [-4.0 * p[3] for p in pos]
        e_ref = 0.5 * 4.0 * sum(p[1]^2 + p[2]^2 + p[3]^2 for p in pos)
        @test isapprox(Workflow.sample_observable(sim, thermo; fields=[:potential_energy]).potential_energy, e_ref; rtol=1e-12)

        run!(sim, Stage(:trap_nve, steps=50; progress=false))
        @test all(isfinite, Array(st.rx))

        # Switching to standard nonbonded force detaches external potential cleanly
        sim.integrator = Integrator(
            dt=1e-3,
            scheme=VelocityVerlet(),
            forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:all)],
            methods=[ConstantVolume(allp)],
        )
        prepare!(sim)
        @test st.external_potential === nothing
        run!(sim, Stage(:after_ext, steps=10; progress=false))
        @test all(isfinite, Array(st.rx))
    end

    @testset "4B. Workflow RigidWaterConstraint, ConstraintClusterSpec & HBondConstraints" begin
        allp = Group(:all, AllSelection())

        # Explicit ConstraintClusterSpec
        sys_d, bonds_d = _p1de_dimer_box(n=3, rho=0.35, r0=0.95)
        cpairs = [(b[1], b[2], 0.95) for b in bonds_d]
        sim_cc = Simulation(
            sys_d;
            groups=Groups(allp),
            precision=Float64,
            seed=82,
            integrator=Integrator(
                dt=0.002,
                scheme=BAOAB(),
                forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:neighborlist,
                            neighborlist=CellList(buffer=0.3, capacity=96, rebuild_interval=10))],
                methods=[Langevin(allp; gamma=1.0, kT=1.0)],
                constraints=[ConstraintClusterSpec(cpairs; project_initial=true)],
            ),
        )
        prepare!(sim_cc)
        @test state(sim_cc).constraint_clusters !== nothing
        run!(sim_cc, Stage(:cc_nvt, steps=100; progress=false))
        @test _max_bond_err(state(sim_cc), cpairs) < 1e-8

        # Auto-detected HBondConstraints from topology.bonds + masses + typed HarmonicBondForce
        sys_hb, bonds_hb = _p1de_dimer_box(n=3, rho=0.35, r0=0.95)
        sys_hb = ParticleSystem(
            sys_hb.positions;
            box=sys_hb.box,
            types=sys_hb.types,
            typeids=sys_hb.typeids,
            masses=sys_hb.masses,
            topology=Topology(bonds=bonds_hb, bond_types=fill(:CH, length(bonds_hb))),
        )
        sim_hb = Simulation(
            sys_hb;
            groups=Groups(allp),
            precision=Float64,
            seed=83,
            integrator=Integrator(
                dt=0.002,
                scheme=BAOAB(),
                forces=[
                    WCA(epsilon=1.0, sigma=1.0, pairs=:neighborlist,
                        neighborlist=CellList(buffer=0.3, capacity=96, rebuild_interval=10)),
                    HarmonicBondForce(k=200.0, r0=0.95, type=:CH),
                ],
                methods=[Langevin(allp; gamma=1.0, kT=1.0)],
                constraints=[HBondConstraints(project_initial=true)],
            ),
        )
        prepare!(sim_hb)
        @test state(sim_hb).constraint_clusters !== nothing
        # Constrained C-H bonds were automatically stripped from typed bonded family
        @test state(sim_hb).bonded === nothing
        run!(sim_hb, Stage(:hb_nvt, steps=100; progress=false))
        @test _max_bond_err(state(sim_hb), [(b[1], b[2], 0.95) for b in bonds_hb]) < 1e-8
    end

    @testset "4C. Workflow FreezeGroup (mode=:hold, mode=:spring, and unfreeze between stages)" begin
        allp = Group(:all, AllSelection())
        wall = Group(:wall, IndexSelection([1, 2, 3, 4]))
        fluid = Group(:fluid, IndexSelection(collect(5:16)))
        cfg = hex_random_2d(16, 1.0, 0.25; T=Float64)
        sys = ParticleSystem(cfg)

        # mode=:hold
        sim_hold = Simulation(
            sys;
            groups=Groups(allp, wall, fluid),
            precision=Float64,
            seed=84,
            integrator=Integrator(
                dt=1e-3,
                scheme=BAOAB(),
                forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:all)],
                methods=[Langevin(allp; gamma=1.0, kT=1.0)],
                constraints=[FreezeGroup(wall; mode=:hold)],
            ),
        )
        prepare!(sim_hold)
        st_h = state(sim_hold)
        @test st_h.freeze_mode == SimulationCore.FREEZE_HOLD
        x0 = copy(Array(st_h.rx)); y0 = copy(Array(st_h.ry))
        run!(sim_hold, Stage(:hold, steps=50; progress=false))
        xh = Array(st_h.rx); yh = Array(st_h.ry)
        vxh = Array(st_h.vx); vyh = Array(st_h.vy)
        @test maximum(abs.(xh[1:4] .- x0[1:4])) == 0.0
        @test maximum(abs.(yh[1:4] .- y0[1:4])) == 0.0
        @test maximum(abs.(vxh[1:4])) == 0.0
        @test maximum(abs.(vyh[1:4])) == 0.0
        @test maximum(abs.(xh[5:16] .- x0[5:16])) > 1e-3

        # mode=:spring (also passed via `freeze=` kwarg), followed by unrestrained stage
        sim_spr = Simulation(
            sys;
            groups=Groups(allp, wall, fluid),
            precision=Float64,
            seed=85,
            integrator=Integrator(
                dt=1e-3,
                scheme=BAOAB(),
                forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:all)],
                methods=[Langevin(allp; gamma=1.0, kT=1.0)],
                freeze=FreezeGroup(wall; mode=:spring, k=500.0, include_energy=true),
            ),
        )
        prepare!(sim_spr)
        st_s = state(sim_spr)
        @test st_s.freeze_mode == SimulationCore.FREEZE_SPRING
        x0s = copy(Array(st_s.rx)); y0s = copy(Array(st_s.ry))
        run!(sim_spr, Stage(:spring, steps=80; progress=false))
        xs = Array(st_s.rx); ys = Array(st_s.ry)
        Lx_s, Ly_s = Float64.(st_s.box2)
        d_mic = [hypot(
            (xs[i] - x0s[i]) - Lx_s * round((xs[i] - x0s[i]) / Lx_s),
            (ys[i] - y0s[i]) - Ly_s * round((ys[i] - y0s[i]) / Ly_s),
        ) for i in 1:4]
        # Tethered atoms move thermally but remain tightly localized near anchors (minimum-image)
        @test maximum(d_mic) > 0.0
        @test maximum(d_mic) < 0.35

        # Remove FreezeGroup in Stage 2 -> automatically unfreezes
        sim_spr.integrator = Integrator(
            dt=1e-3,
            scheme=BAOAB(),
            forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:all)],
            methods=[Langevin(allp; gamma=1.0, kT=1.0)],
        )
        prepare!(sim_spr)
        @test st_s.freeze_mode == SimulationCore.FREEZE_NONE
        run!(sim_spr, Stage(:free, steps=20; progress=false))
        @test all(isfinite, Array(st_s.rx))
    end
    end

    if _subset in ("all", "234", "34", "4", "4de")
    @testset "4D. spatial_reorder policy & opt-in on Simulation and CellList" begin
        allp = Group(:all, AllSelection())
        sys, _ = _p1de_lj_fluid(n=6, rho=0.55)

        # Opt-in on Simulation
        mem = InMemoryWriter(every=20, fields=[:positions])
        sim_sr = Simulation(
            sys;
            groups=Groups(allp),
            writers=[mem],
            precision=Float64,
            seed=86,
            spatial_reorder=true,
            reorder_interval=10,
            integrator=Integrator(
                dt=0.002,
                scheme=BAOAB(),
                forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:neighborlist,
                            neighborlist=CellList(buffer=0.3, capacity=96, rebuild_interval=10))],
                methods=[Langevin(allp; gamma=1.0, kT=1.0)],
            ),
        )
        prepare!(sim_sr)
        @test state(sim_sr).tag !== nothing
        @test state(sim_sr).reorder_interval == 10
        run!(sim_sr, Stage(:reord, steps=40; progress=false))
        @test all(isfinite, Array(state(sim_sr).rx))
        @test size(recorded_data(mem).positions) == (length(sys), 3, 2)

        # Opt-in on CellList
        sim_cl = Simulation(
            sys;
            groups=Groups(allp),
            precision=Float64,
            seed=87,
            integrator=Integrator(
                dt=0.002,
                scheme=BAOAB(),
                forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:neighborlist,
                            neighborlist=CellList(buffer=0.3, capacity=96, rebuild_interval=10,
                                                  spatial_reorder=true, reorder_interval=15))],
                methods=[Langevin(allp; gamma=1.0, kT=1.0)],
            ),
        )
        prepare!(sim_cl)
        @test state(sim_cl).tag !== nothing
        @test state(sim_cl).reorder_interval == 15

        # :auto enables on safe ELL CellList and disables safely on :cluster / barostat / ExternalPotential / Freeze
        sim_auto = Simulation(
            sys;
            groups=Groups(allp),
            spatial_reorder=:auto,
            integrator=Integrator(
                dt=0.002,
                scheme=BAOAB(),
                forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:neighborlist,
                            neighborlist=CellList(buffer=0.3, capacity=96, rebuild_interval=10))],
                methods=[Langevin(allp; gamma=1.0, kT=1.0)],
            ),
        )
        prepare!(sim_auto)
        @test state(sim_auto).tag !== nothing

        sim_auto_mc = Simulation(
            sys;
            groups=Groups(allp),
            spatial_reorder=:auto,
            integrator=Integrator(
                dt=0.002,
                scheme=BAOAB(),
                forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:neighborlist,
                            neighborlist=CellList(buffer=0.3, capacity=96, rebuild_interval=10))],
                methods=[Langevin(allp; gamma=1.0, kT=1.0)],
                barostat=MonteCarloBarostat(pressure=1.0, kT=1.0, interval=5, seed=88),
            ),
        )
        prepare!(sim_auto_mc)
        @test state(sim_auto_mc).tag === nothing

        # Explicit spatial_reorder=true rejected on incompatible features
        sim_bad_cluster = Simulation(
            sys;
            groups=Groups(allp),
            spatial_reorder=true,
            integrator=Integrator(
                dt=0.002,
                scheme=BAOAB(),
                forces=[LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.2, pairs=:neighborlist,
                                     neighborlist=ClusterPairList(buffer=0.2))],
                methods=[Langevin(allp; gamma=1.0, kT=1.0)],
            ),
        )
        @test_throws ArgumentError prepare!(sim_bad_cluster)

        sim_bad_mc = Simulation(
            sys;
            groups=Groups(allp),
            spatial_reorder=true,
            integrator=Integrator(
                dt=0.002,
                scheme=BAOAB(),
                forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:neighborlist)],
                methods=[Langevin(allp; gamma=1.0, kT=1.0)],
                barostat=MonteCarloBarostat(pressure=1.0, kT=1.0, interval=5, seed=89),
            ),
        )
        @test_throws ArgumentError prepare!(sim_bad_mc)

        sim_bad_ext = Simulation(
            sys;
            groups=Groups(allp),
            spatial_reorder=true,
            integrator=Integrator(
                dt=0.002,
                scheme=BAOAB(),
                forces=[ExternalPotentialForce(_P1DEHarmonicTrap3D(1.0))],
                methods=[Langevin(allp; gamma=1.0, kT=1.0)],
            ),
        )
        @test_throws ArgumentError prepare!(sim_bad_ext)
    end

    @testset "4E. Multi-stage NVT -> NPT -> NVT (attach_pressure_control! -> detach_pressure_control!)" begin
        allp = Group(:all, AllSelection())
        for baro in (
            StochasticCellRescaling(pressure=2.0, kT=1.2, compressibility=0.2, tau=0.4, interval=5, seed=901),
            MonteCarloBarostat(pressure=2.0, kT=1.2, interval=5, log_volume_step=0.02, seed=902),
        )
            sys, L0 = _p1de_lj_fluid(n=6, rho=0.60)
            forces = [LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.2, pairs=:neighborlist,
                                   neighborlist=ClusterPairList(buffer=0.2))]
            methods = [Langevin(allp; gamma=1.0, kT=1.2)]

            # Stage 1: NVT
            sim = Simulation(
                sys;
                groups=Groups(allp),
                precision=Float64,
                seed=91,
                integrator=Integrator(dt=0.002, scheme=BAOABFast(), forces=forces, methods=methods, barostat=nothing),
            )
            run!(sim, Stage(:nvt1, steps=50; progress=false))
            st = state(sim)
            @test st.pressure_control === nothing
            @test isapprox(cell_volume(st), L0^3; rtol=1e-12)

            # Stage 2: NPT (attach_pressure_control!)
            sim.integrator = Integrator(dt=0.002, scheme=BAOABFast(), forces=forces, methods=methods, barostat=baro)
            prepare!(sim)
            @test st.pressure_control !== nothing
            run!(sim, Stage(:npt, steps=150; progress=false))
            V_npt = cell_volume(st)
            @test V_npt != L0^3
            d = barostat_diagnostics(sim)
            @test (baro isa MonteCarloBarostat ? d.attempts : d.events) == 30

            # Stage 3: NVT (detach_pressure_control!)
            sim.integrator = Integrator(dt=0.002, scheme=BAOABFast(), forces=forces, methods=methods, barostat=nothing)
            prepare!(sim)
            @test st.pressure_control === nothing
            @test !haskey(sim.metadata, :barostat_context)
            @test !haskey(sim.metadata, :barostat_descriptor)
            run!(sim, Stage(:nvt2, steps=50; progress=false))
            @test isapprox(cell_volume(st), V_npt; atol=0.0, rtol=1e-15)
            @test all(isfinite, Array(st.rx))
        end
    end
    end
end
