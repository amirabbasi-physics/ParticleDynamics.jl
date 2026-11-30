using Test
using Random
using StaticArrays
using ParticleDynamics
using ParticleDynamics: SimulationCore, Definitions, BondedForces, InitGenerators,
                        ParticleGroups, RigidWaterConstraints, Workflow

@testset "Public Exports & Static Regressions (CPU)" begin
    @testset "Definitions physical helpers & structs" begin
        γ = StokesFrictionCoefficient(1.5, 0.5)
        @test isapprox(γ, 6 * π * 1.5 * 0.5; rtol=1e-12)

        m = SphereMass(2.0, 0.5)
        @test isapprox(m, (4 / 3) * π * 0.5^3 * 2.0; rtol=1e-12)

        τ = InertialTime(m, γ)
        @test isapprox(τ, m / γ; rtol=1e-12)

        lj = LJParams(1.0f0, 1.0f0, 2.5f0)
        @test lj.ϵ == 1.0f0
        @test lj.σ == 1.0f0
        @test lj.rcut == 2.5f0
    end

    @testset "InitGenerators 2D and 3D helpers" begin
        b2 = box_from_phi_2d(100, 0.4, 1.0; T=Float32, aspect=2.0)
        @test b2 isa Tuple{Float32,Float32}
        @test isapprox(b2[1] / b2[2], 2.0f0; rtol=1e-5)
        @test isapprox(100 * (π / 4) / (Float64(b2[1]) * Float64(b2[2])), 0.4; rtol=1e-5)

        b3 = box_from_phi_3d(128, 0.3, 1.0; T=Float64, aspect=1.5)
        @test b3 isa Tuple{Float64,Float64,Float64}
        @test b3[2] == b3[3]
        @test isapprox(b3[1] / b3[2], 1.5; rtol=1e-12)
        @test isapprox(128 * (π / 6) / (b3[1] * b3[2] * b3[3]), 0.3; rtol=1e-12)

        sites2 = hex_sites_in_box_2d((10.0f0, 10.0f0), 1.0f0)
        @test !isempty(sites2)
        @test all(p -> -5.0f0 <= p[1] < 5.0f0 && -5.0f0 <= p[2] < 5.0f0, sites2)
        @test isempty(hex_sites_in_box_2d((0.2f0, 0.2f0), 1.0f0))

        circ = hex_circle_2d(24, 1.0, 0.3; T=Float32)
        @test length(circ.positions) == 24
        @test length(circ.indices) == 24
        # Innermost sites are sorted by non-decreasing radius
        r2 = [p[1]^2 + p[2]^2 for p in circ.positions]
        @test issorted(r2)

        sites3 = fcc_sites_in_box_3d((8.0, 8.0, 8.0), 1.0)
        @test !isempty(sites3)
        @test all(p -> -4.0 <= p[1] < 4.0 && -4.0 <= p[2] < 4.0 && -4.0 <= p[3] < 4.0, sites3)
    end

    @testset "Exported types, aliases & descriptors" begin
        @test Particles === ParticleSystem
        @test BAOASpec <: AbstractIntegratorSpec
        @test BrownianSpec <: AbstractIntegratorSpec
        @test GSMSpec <: AbstractIntegratorSpec
        @test IntegratorSpec === AbstractIntegratorSpec || isabstracttype(IntegratorSpec) || IntegratorSpec isa Type
        @test ConstantVolume <: ParticleDynamics.Method
        @test DispersionESP <: DispersionForce
        @test DispersionPME <: DispersionForce
        @test PME <: ElectrostaticsForce
        @test PPPM <: ElectrostaticsForce
        @test ESP <: ElectrostaticsForce
        @test isconcretetype(BondList)
        @test isconcretetype(CSVRParams{Float32})
        @test isconcretetype(NHCParams{Float64})

        ub = UreyBradleyAngleForce(k_theta=100.0, theta0=1.9, k_r=50.0, r13=2.0)
        @test ub isa Force
        @test ub.k_theta == 100.0 && ub.r13 == 2.0

        pi_f = PeriodicImproperForce(k=2.0, n=2, phase=π)
        @test pi_f isa Force
        @test pi_f.k == 2.0 && pi_f.n == 2
    end

    @testset "Static audit regressions (FloatFloat, settle_mode, Indices)" begin
        # Ambiguity regression: FloatFloat from Rational & Real
        ff_r = RigidWaterConstraints.FloatFloat(1 // 2)
        @test Float64(ff_r) ≈ 0.5
        @test Float64(RigidWaterConstraints.FloatFloat(Float32(1.25), Float32(0.0))) ≈ 1.25

        # Missing fallback method regression: effective_settle_mode(::Type)
        @test RigidWaterConstraints.effective_settle_mode(Float32) === :df64
        @test RigidWaterConstraints.effective_settle_mode(Float64) === :f64

        # Bool-mask footgun regression in ParticleGroups.Indices
        @test_throws ArgumentError ParticleGroups.Indices(BitVector([true, false, true]))
        @test_throws ArgumentError ParticleGroups.Indices([true, false])
        @test ParticleGroups.Indices([1, 3, 5]).idx == [1, 3, 5]
    end
end
