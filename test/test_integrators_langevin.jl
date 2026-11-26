@testset "Langevin Integrators" begin
    @testset "Correlated noise path" begin
        seed_all!(0xE1001)
        dt = 0.001f0
        st = build_tiny2d(
            N=8, T=Float32, box=(10f0, 10f0), cutoff=2.5f0, skin=0.3f0, cap=Int32(16),
            neigh_interval=5, gamma=1f0, temperature=1f0, noise_corr_time=0.05f0
        )
        spec = SimulationCore.velocityverlet(st; gamma=1f0, temperature=1f0, noise_corr_time=0.05f0, dt=dt)
        SimulationCore.ensure_integrator_workspace!(spec, st)
        @test spec.params.corr_time !== nothing
        @test spec.workspace.ou_x !== nothing
        @test spec.workspace.ou_y !== nothing
        @test sum(abs, Array(spec.workspace.ou_x)) > 0f0
        @test sum(abs, Array(spec.workspace.ou_y)) > 0f0
        ou_x0 = copy(Array(spec.workspace.ou_x))
        ou_y0 = copy(Array(spec.workspace.ou_y))
        SimulationCore.ensure_integrator_workspace!(spec, st)
        @test Array(spec.workspace.ou_x) == ou_x0
        @test Array(spec.workspace.ou_y) == ou_y0

        Filters.set_corr_time!(spec, 0.1f0)
        CUDA.synchronize()
        @test all(abs.(Array(spec.params.corr_time) .- 0.1f0) .< 1f-6)
    end

    @testset "BAOAB/BAOA/GSM smoke" begin
        seed_all!(0xE1002)
        dt = 1f-3
        st = build_tiny2d(
            N=12, T=Float32, box=(18f0, 18f0), cutoff=2.5f0, skin=0.3f0, cap=Int32(24),
            neigh_interval=4, gamma=1f0, temperature=1f0, nonbonded=:wca
        )
        for spec in (SimulationCore.baoab(st; gamma=1f0, temperature=1f0, dt=dt),
                     SimulationCore.baoa(st; gamma=1f0, temperature=1f0, dt=dt),
                     SimulationCore.gsm(st; gamma=1f0, temperature=1f0, dt=dt))
            SimulationCore.step!(st, spec, dt; compute_energy=true)
            @test state_allfinite(st)
        end
        km = kinetic_moments(st.vx, st.vy; mass=eltype(st.vx)(st.mass))
        @test isfinite(km.mean_v2)
        @test isfinite(km.mean_kinetic)
    end

    @testset "Heterogeneous mass support" begin
        seed_all!(0xE10025)
        dt = 1f-3
        masses = Float32[isodd(i) ? 1f0 : 2f0 for i in 1:12]

        st_vv = build_tiny2d(
            N=12, T=Float32, box=(18f0, 18f0), cutoff=2.5f0, skin=0.3f0, cap=Int32(24),
            neigh_interval=4, gamma=1f0, temperature=1f0, mass=masses, nonbonded=:wca
        )
        @test st_vv.mass_particle isa CuArray{Float32,1}
        @test st_vv.inv_mass_particle isa CuArray{Float32,1}
        vv = SimulationCore.velocityverlet(st_vv; gamma=1f0, temperature=1f0, dt=dt)
        SimulationCore.step!(st_vv, vv, dt; compute_energy=true)
        @test state_allfinite(st_vv)
        expected_ekin = 0.5f0 .* masses .* (Array(st_vv.vx).^2 .+ Array(st_vv.vy).^2)
        @test all(isapprox.(Array(st_vv.Ekin), expected_ekin; atol=1f-5, rtol=1f-5))

        for constructor in (SimulationCore.baoab, SimulationCore.baoa, SimulationCore.gsm)
            st = build_tiny2d(
                N=12, T=Float32, box=(18f0, 18f0), cutoff=2.5f0, skin=0.3f0, cap=Int32(24),
                neigh_interval=4, gamma=1f0, temperature=1f0, mass=masses, nonbonded=:wca
            )
            spec = constructor(st; gamma=1f0, temperature=1f0, dt=dt)
            SimulationCore.step!(st, spec, dt; compute_energy=true)
            @test state_allfinite(st)
            expected_ekin = 0.5f0 .* masses .* (Array(st.vx).^2 .+ Array(st.vy).^2)
            @test all(isapprox.(Array(st.Ekin), expected_ekin; atol=1f-5, rtol=1f-5))
        end
    end

    @testset "Freeze hold" begin
        seed_all!(0xE1003)
        N = 4
        dt = 0.01f0
        st = build_tiny2d(
            N=N, T=Float32, box=(20f0, 20f0), cutoff=2.5f0, skin=0.3f0, cap=Int32(8),
            neigh_interval=5, epsilon=0f0, sigma=1f0, gamma=0f0, temperature=0f0,
            nonbonded=:lj
        )
        set_positions_2d!(st, Float32[-1, 1, -1, 1], Float32[-1, -1, 1, 1])
        set_velocities_2d!(st, fill(0.1f0, N), fill(-0.05f0, N))

        st.typeid .= CuArray(Int32[1, 2, 1, 2])
        mobile = Filters.selection(st, Filters.TypeIDs(1))
        frozen = Filters.selection(st, Filters.TypeIDs(2))
        Filters.freeze_particles!(st; filter=Filters.TypeIDs(2), mode=:hold, steps=2)
        vv = SimulationCore.velocityverlet(st; gamma=0f0, temperature=0f0, dt=dt)
        rx0 = Filters.gather(st.rx, frozen)
        ry0 = Filters.gather(st.ry, frozen)
        mrx0 = Filters.gather(st.rx, mobile)
        mry0 = Filters.gather(st.ry, mobile)

        for _ in 1:2
            SimulationCore.step!(st, vv, dt; compute_energy=true)
            rx_now = Filters.gather(st.rx, frozen)
            ry_now = Filters.gather(st.ry, frozen)
            vx_now = Filters.gather(st.vx, frozen)
            vy_now = Filters.gather(st.vy, frozen)
            ek_now = Filters.gather(st.Ekin, frozen)
            @test all(isapprox.(rx_now, rx0; atol=1f-6))
            @test all(isapprox.(ry_now, ry0; atol=1f-6))
            @test all(iszero, vx_now)
            @test all(iszero, vy_now)
            @test all(iszero, ek_now)
        end
        @test any(abs.(Filters.gather(st.rx, mobile) .- mrx0) .> 1f-5)
        @test any(abs.(Filters.gather(st.ry, mobile) .- mry0) .> 1f-5)

        # After `steps=2`, freeze expires on the next step; newly imparted velocity moves the particles.
        Filters.assign_scalar!(st.vx, frozen, 0.1f0)
        Filters.assign_scalar!(st.vy, frozen, -0.05f0)
        SimulationCore.step!(st, vv, dt; compute_energy=false)
        @test st.freeze_mode == SimulationCore.FREEZE_NONE
        rx_after = Filters.gather(st.rx, frozen)
        ry_after = Filters.gather(st.ry, frozen)
        @test any(abs.(rx_after .- rx0) .> 1f-5)
        @test any(abs.(ry_after .- ry0) .> 1f-5)

        vx_after = Filters.gather(st.vx, frozen)
        vy_after = Filters.gather(st.vy, frozen)
        @test all(isapprox.(vx_after, fill(0.1f0, length(vx_after)); atol=1f-6))
        @test all(isapprox.(vy_after, fill(-0.05f0, length(vy_after)); atol=1f-6))
    end
end
