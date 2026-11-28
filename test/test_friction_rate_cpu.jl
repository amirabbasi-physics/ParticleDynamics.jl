module FrictionRateCPUChecks
using Test
using ParticleDynamics

const WF = ParticleDynamics.Workflow

@testset "Uniform Collision-Rate Langevin API (CPU)" verbose=true begin
    @testset "Langevin constructor validation" begin
        g = Group(:all, AllSelection())

        m_g = Langevin(g; gamma=2.0, kT=2.5)
        @test m_g.gamma == 2.0
        @test m_g.friction_rate === nothing
        @test m_g.kT == 2.5

        m_fr = Langevin(g; friction_rate=1.5, kT=2.5)
        @test m_fr.gamma === nothing
        @test m_fr.friction_rate == 1.5
        @test m_fr.kT == 2.5

        m_tau = Langevin(g; tau=0.5, kT=2.5)
        @test m_tau.gamma === nothing
        @test isapprox(m_tau.friction_rate, 2.0; atol=1e-15)
        @test m_tau.kT == 2.5

        m_kw = Langevin(; group=g, friction_rate=3.0, kT=2.5)
        @test m_kw.friction_rate == 3.0

        @test_throws ArgumentError Langevin(g; kT=2.5)
        @test_throws ArgumentError Langevin(g; gamma=1.0, friction_rate=1.0, kT=2.5)
        @test_throws ArgumentError Langevin(g; gamma=1.0, tau=1.0, kT=2.5)
        @test_throws ArgumentError Langevin(g; friction_rate=1.0, tau=1.0, kT=2.5)
        @test_throws ArgumentError Langevin(g; friction_rate=-0.1, kT=2.5)
        @test_throws ArgumentError Langevin(g; friction_rate=NaN, kT=2.5)
        @test_throws ArgumentError Langevin(g; tau=0.0, kT=2.5)
        @test_throws ArgumentError Langevin(g; tau=-1.0, kT=2.5)
    end

    @testset "Barostat validation with friction_rate and tau" begin
        pos = Float64[0.0 1.5 3.0; 0.0 1.5 3.0; 0.0 1.5 3.0]
        sys = ParticleSystem(pos; box=(4.5, 4.5, 4.5), types=[:O, :H], typeids=Int32[1, 2, 2],
                             masses=Dict(:O => 15.9994, :H => 1.008))
        g = Group(:all, AllSelection())
        kT = 2.4943387854
        mc = MonteCarloBarostat(; pressure=0.0602214, kT=kT, interval=25)
        cr = StochasticCellRescaling(; pressure=0.0602214, kT=kT, compressibility=4.5e-5 * 16.6054, tau=1.0, interval=10)

        for baro in (mc, cr)
            sim_fr = Simulation(sys; groups=Groups(g),
                                integrator=Integrator(; dt=0.002, scheme=BAOAB(),
                                                      methods=[Langevin(g; friction_rate=1.0, kT=kT)],
                                                      barostat=baro))
            @test WF._validate_barostat_dynamics(sim_fr, baro) === nothing

            sim_tau = Simulation(sys; groups=Groups(g),
                                 integrator=Integrator(; dt=0.002, scheme=BAOABFast(),
                                                       methods=[Langevin(g; tau=0.5, kT=kT)],
                                                       barostat=baro))
            @test WF._validate_barostat_dynamics(sim_tau, baro) === nothing

            sim_zero = Simulation(sys; groups=Groups(g),
                                  integrator=Integrator(; dt=0.002, scheme=BAOAB(),
                                                        methods=[Langevin(g; friction_rate=0.0, kT=kT)],
                                                        barostat=baro))
            @test_throws ArgumentError WF._validate_barostat_dynamics(sim_zero, baro)

            sim_vv0 = Simulation(sys; groups=Groups(g),
                                 integrator=Integrator(; dt=0.002, scheme=VelocityVerlet(),
                                                       methods=[Langevin(g; friction_rate=0.0, kT=kT)],
                                                       barostat=baro))
            @test WF._validate_barostat_dynamics(sim_vv0, baro) === nothing
        end
    end
end

end # module
