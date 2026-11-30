using Test
using Random
using CUDA
using ParticleDynamics
using ParticleDynamics: SimulationCore, Definitions, Filters, Workflow

const _AE_SC = SimulationCore

function _lattice_positions(D::Int, N::Int, spacing::Float64)
    n_side = max(1, ceil(Int, N^(1 / D)))
    L = max(spacing * n_side, 6.0)
    pos = Matrix{Float64}(undef, N, D)
    idx = 0
    if D == 2
        for iy in 0:(n_side - 1), ix in 0:(n_side - 1)
            idx == N && break
            idx += 1
            pos[idx, 1] = -0.5 * L + (ix + 0.5) * (L / n_side)
            pos[idx, 2] = -0.5 * L + (iy + 0.5) * (L / n_side)
        end
        return pos, (L, L)
    else
        for iz in 0:(n_side - 1), iy in 0:(n_side - 1), ix in 0:(n_side - 1)
            idx == N && break
            idx += 1
            pos[idx, 1] = -0.5 * L + (ix + 0.5) * (L / n_side)
            pos[idx, 2] = -0.5 * L + (iy + 0.5) * (L / n_side)
            pos[idx, 3] = -0.5 * L + (iz + 0.5) * (L / n_side)
        end
        return pos, (L, L, L)
    end
end

@testset "Adversarial Edge Cases & Stability (GPU)" begin
    @testset "Zero-N GPU launch safety (no DivideError)" begin
        for T in (Float32, Float64)
            z0 = CuArray{T}(undef, 0)
            @test _AE_SC._init_vel2!(z0, z0, z0, T(1.0)) === nothing
            @test _AE_SC._init_vel2!(z0, z0, z0, z0) === nothing
            @test _AE_SC._init_vel3!(z0, z0, z0, z0, T(1.0)) === nothing
            @test _AE_SC._init_vel3!(z0, z0, z0, z0, z0) === nothing
            @test Definitions.wrap_pbc2!(z0, z0, (T(10.0), T(10.0))) === nothing
            @test Definitions.wrap_pbc3!(z0, z0, z0, (T(10.0), T(10.0), T(10.0))) === nothing
        end
    end

    @testset "Degenerate and non-warp-aligned particle counts (N = 1, 2, 31, 33, 255, 257)" begin
        all_g = Group(:all, AllSelection())
        for D in (2, 3), T in (Float32, Float64)
            for N in (1, 2, 31, 33, 255, 257)
                pos, box = _lattice_positions(D, N, 1.4)
                sys = ParticleSystem(pos; box=PeriodicBox(box), types=[:A], typeids=fill(Int32(1), N))
                imw = InMemoryWriter(every=2, fields=[:positions, :velocities, :forces, :energy, :virial])
                sim = Simulation(
                    sys;
                    groups=Groups(all_g),
                    integrator=Integrator(
                        dt=0.002,
                        forces=[LennardJones(sigma=1.0, epsilon=1.0, cutoff=2.2)],
                        methods=[ConstantVolume(all_g)],
                    ),
                    writers=[imw],
                    precision=T,
                )
                run!(sim, 4)
                data = recorded_data(imw)
                @test size(data.positions) == (N, D, 2)
                @test size(data.velocities) == (N, D, 2)
                @test size(data.forces) == (N, D, 2)
                @test size(data.virial) == (D, D, 2)
                @test all(isfinite, data.positions)
                @test all(isfinite, data.velocities)
                @test all(isfinite, data.forces)
                @test all(isfinite, data.kinetic_energy)
                @test all(isfinite, data.potential_energy)
                @test all(isfinite, data.virial)
            end
        end
    end

    @testset "Empty group selections & empty freeze/observable filters" begin
        pos, box = _lattice_positions(3, 32, 1.5)
        st = build_simulation(; N=32, box=Float32.(box), cutoff=2.2f0, skin=0.3f0,
                              cap=Int32(64), temperature=0.8f0, dt=0.002f0, precision=:f32)
        copyto!(st.rx, Float32.(pos[:, 1])); copyto!(st.ry, Float32.(pos[:, 2])); copyto!(st.rz, Float32.(pos[:, 3]))
        invalidate_forces!(st)

        empty_idx = Filters.Indices(Int[])
        empty_typ = Filters.TypeIDs([99])
        @test Filters.sum(st.Ekin, st, empty_idx) == 0.0f0
        @test Filters.sum(st.Ekin, st, empty_typ) == 0.0f0

        # Freeze on empty selection should leave all particles mobile and step cleanly
        Filters.freeze_particles!(st; filter=empty_idx, mode=:hold)
        spec = baoab(st; gamma=1.0f0, temperature=0.8f0, dt=st.dt)
        step!(st, spec, st.dt; compute_energy=true)
        @test all(isfinite, Array(st.rx))
        @test all(isfinite, Array(st.vx))
    end

    @testset "2D/3D x Float32/Float64 integrator and writer matrix" begin
        all_g = Group(:all, AllSelection())
        mktempdir() do tmp
            for D in (2, 3), T in (Float32, Float64)
                N = 24
                pos, box = _lattice_positions(D, N, 1.5)
                lj = [LennardJones(sigma=1.0, epsilon=1.0, cutoff=2.2)]
                methods = (
                    (:nve, Integrator(dt=0.002, forces=lj, methods=[ConstantVolume(all_g)])),
                    (:baoab, Integrator(dt=0.002, forces=lj, methods=[Langevin(all_g; gamma=1.0, kT=0.8)])),
                    (:csvr, Integrator(dt=0.002, forces=lj, methods=[ConstantVolume(all_g; thermostat=CSVR(kT=0.8, tau=0.1))])),
                    (:nhc, Integrator(dt=0.002, forces=lj, methods=[ConstantVolume(all_g; thermostat=NoseHooverChain(kT=0.8, tau=0.2))])),
                    (:brownian, Integrator(dt=0.001, forces=lj, methods=[Brownian(all_g; gamma=2.0, kT=0.8)])),
                )
                for (tag_name, integ) in methods
                    sys = ParticleSystem(pos; box=PeriodicBox(box), types=[:A], typeids=fill(Int32(1), N))
                    is_brown = tag_name === :brownian
                    fields = is_brown ? [:positions, :forces, :energy, :virial] :
                                        [:positions, :velocities, :forces, :energy, :virial]
                    obs = ThermodynamicObservable(all_g; name=:thermo)
                    imw = InMemoryWriter(every=2, fields=fields, observables=[obs])
                    tbl_path = joinpath(tmp, "$(tag_name)_$(D)d_$(T).csv")
                    gsd_path = joinpath(tmp, "$(tag_name)_$(D)d_$(T).gsd")
                    sim = Simulation(
                        sys;
                        groups=Groups(all_g),
                        integrator=integ,
                        observables=[obs],
                        writers=[
                            imw,
                            TableWriter(tbl_path; every=2, observables=[obs => [:potential_energy]]),
                            GSDWriter(gsd_path; every=4, write_start=true),
                        ],
                        precision=T,
                    )
                    run!(sim, 4)
                    d = recorded_data(imw)
                    @test length(d.step) == 2
                    @test all(isfinite, d.positions)
                    @test all(isfinite, d.potential_energy)
                    @test isfile(tbl_path) && filesize(tbl_path) > 0
                    @test isfile(gsd_path) && filesize(gsd_path) > 0
                end
            end
        end
    end

    @testset "Spatial reordering (st.tag) parity across writers and group observables" begin
        mktempdir() do tmp
            N = 48
            pos, box = _lattice_positions(3, N, 1.55)
            rng = MersenneTwister(777)
            vel = randn(rng, N, 3) .* 0.4
            subset = collect(1:3:N)
            all_g = Group(:all, AllSelection())
            sub_g = Group(:sub, IndexSelection(subset))

            function _run_pair(reorder::Bool)
                sys = ParticleSystem(copy(pos); velocities=copy(vel),
                                     box=PeriodicBox(box), types=[:A], typeids=fill(Int32(1), N))
                st = build_simulation(; N, box=box, cutoff=2.4, skin=0.3, cap=Int32(64),
                                      epsilon=1.0, sigma=1.0, temperature=0.5, dt=0.002,
                                      precision=:f64, unwrapped_positions=true,
                                      spatial_reorder=reorder, reorder_interval=2)
                copyto!(st.rx, pos[:, 1]); copyto!(st.ry, pos[:, 2]); copyto!(st.rz, pos[:, 3])
                copyto!(st.rx_unwrap, pos[:, 1]); copyto!(st.ry_unwrap, pos[:, 2]); copyto!(st.rz_unwrap, pos[:, 3])
                copyto!(st.vx, vel[:, 1]); copyto!(st.vy, vel[:, 2]); copyto!(st.vz, vel[:, 3])
                invalidate_forces!(st)

                obs_sub = ThermodynamicObservable(sub_g; name=:sub)
                imw = InMemoryWriter(every=4,
                    fields=[:positions, :unwrapped_positions, :velocities, :forces, :energy, :virial],
                    observables=[obs_sub => [:kinetic_energy, :potential_energy]])
                gsd_path = joinpath(tmp, reorder ? "reordered.gsd" : "unsorted.gsd")
                sim = Simulation(
                    sys;
                    groups=Groups(all_g, sub_g),
                    state=st,
                    integrator=Integrator(
                        dt=0.002,
                        forces=[LennardJones(sigma=1.0, epsilon=1.0, cutoff=2.4)],
                        methods=[ConstantVolume(all_g)],
                    ),
                    observables=[obs_sub],
                    writers=[imw, GSDWriter(gsd_path; every=8, write_start=false, write_forces=true, write_unwrapped=true)],
                    precision=Float64,
                )
                run!(sim, 16)
                return recorded_data(imw), gsd_path
            end

            d_plain, gsd_plain = _run_pair(false)
            d_sort, gsd_sort = _run_pair(true)

            @test d_sort.positions ≈ d_plain.positions atol=1e-9
            @test d_sort.unwrapped_positions ≈ d_plain.unwrapped_positions atol=1e-9
            @test d_sort.velocities ≈ d_plain.velocities atol=1e-9
            @test d_sort.forces ≈ d_plain.forces atol=1e-8
            @test d_sort.kinetic_energy ≈ d_plain.kinetic_energy rtol=1e-9
            @test d_sort.potential_energy ≈ d_plain.potential_energy rtol=1e-9
            @test d_sort.virial ≈ d_plain.virial atol=1e-8
            @test d_sort.sub.kinetic_energy ≈ d_plain.sub.kinetic_energy rtol=1e-9
            @test d_sort.sub.potential_energy ≈ d_plain.sub.potential_energy rtol=1e-9

            # Verify GSD restart round-trip matches in particle-id order
            sys_plain = ParticleSystem.from_gsd(gsd_plain)
            sys_sort = ParticleSystem.from_gsd(gsd_sort)
            @test sys_sort.positions ≈ sys_plain.positions atol=1e-5
            @test sys_sort.velocities ≈ sys_plain.velocities atol=1e-5
        end
    end

    @testset "Long-horizon GPU memory stability (no VRAM leak under frequent sampling)" begin
        all_g = Group(:all, AllSelection())
        mktempdir() do tmp
            N = 256
            pos, box = _lattice_positions(3, N, 1.5)
            sys = ParticleSystem(pos; box=PeriodicBox(box), types=[:A], typeids=fill(Int32(1), N))
            obs = ThermodynamicObservable(all_g; name=:thermo)
            imw = InMemoryWriter(every=50, fields=[:positions, :velocities, :energy, :virial], observables=[obs])
            tbl = TableWriter(joinpath(tmp, "mem_stability.csv"); every=100, observables=[obs => [:temperature, :potential_energy]])
            sim = Simulation(
                sys;
                groups=Groups(all_g),
                integrator=Integrator(
                    dt=0.002,
                    forces=[LennardJones(sigma=1.0, epsilon=1.0, cutoff=2.4)],
                    methods=[Langevin(all_g; gamma=1.0, kT=1.0)],
                ),
                observables=[obs],
                writers=[imw, tbl],
                precision=Float32,
            )

            # Warmup capture and initial allocation plateau
            run!(sim, 1_000)
            empty!(imw)
            GC.gc(true); CUDA.reclaim()
            CUDA.synchronize()
            used_after_warmup = CUDA.used_memory()

            # Run 10,000 more steps in chunks draining the in-memory writer
            for _ in 1:10
                run!(sim, 1_000)
                d = recorded_data(imw)
                @test length(d.step) == 20
                @test all(isfinite, d.potential_energy)
                empty!(imw)
            end
            GC.gc(true); CUDA.reclaim()
            CUDA.synchronize()
            used_after_long = CUDA.used_memory()

            # Allow small pool jitter (< 16 MiB), reject unbounded linear VRAM growth
            growth_bytes = Int64(used_after_long) - Int64(used_after_warmup)
            @test growth_bytes < 16 * 1024 * 1024
        end
    end
end
