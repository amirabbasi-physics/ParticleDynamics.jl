using Test
using Random
using CUDA
using StaticArrays
using ParticleDynamics
using ParticleDynamics: SimulationCore, Definitions, Backends, BondedForces, Filters

const _PE_SC = SimulationCore
const _PE_BF = BondedForces
const _PE_BK = Backends

const _PE_ADAPT = isdefined(CUDA, :Adapt) ? CUDA.Adapt : CUDA.CUDACore.Adapt

struct _TestWeightedPair{T<:AbstractFloat,W} <: _PE_SC.AbstractPairPotential
    weights::W
    rcut::T
    k::T
    self_scale::T
end
_PE_ADAPT.adapt_structure(to, p::_TestWeightedPair{T}) where {T} =
    _TestWeightedPair{T,Nothing}(nothing, p.rcut, p.k, p.self_scale)

_PE_SC.pair_cutoff(p::_TestWeightedPair) = p.rcut
_PE_SC.pair_data(p::_TestWeightedPair, ::_PE_SC.SimulationState) = (p.weights,)
_PE_SC.sorted_particle_arrays(p::_TestWeightedPair, ::_PE_SC.SimulationState) = (p.weights,)
_PE_SC.pair_fingerprint(p::_TestWeightedPair) = (:_TestWeightedPair, pointer(p.weights), p.rcut, p.k, p.self_scale)
@inline _PE_SC.pair_context(::_TestWeightedPair, data, i) = (@inbounds data[1][i])
@inline _PE_SC.pair_self_energy(p::_TestWeightedPair, data, i, ::Type{T}) where {T} =
    (@inbounds T(p.self_scale) * T(data[1][i]) * T(data[1][i]))
@inline function _PE_SC.pair_eval(p::_TestWeightedPair, data, ctx, j, r2::T) where {T}
    rc = T(p.rcut)
    inside = (r2 > zero(T)) & (r2 < rc * rc)
    inside || return false, zero(T), zero(T)
    r = sqrt(r2)
    wj = @inbounds T(data[1][j])
    w = T(ctx) * wj * T(p.k)
    d = one(T) - r / rc
    u = T(0.5) * w * d * d
    fr = (w * d) / (rc * r)
    return true, fr, u
end

struct _DefaultHooksPair <: _PE_SC.AbstractPairPotential
    rcut::Float64
end
_PE_SC.pair_cutoff(p::_DefaultHooksPair) = p.rcut

@testset "Public Exports Coverage (GPU)" begin
    @testset "wrap_pbc2! and wrap_pbc3! (Float32/Float64, N=0/1/33/513)" begin
        for T in (Float32, Float64)
            box2 = (T(10.0), T(14.0))
            box3 = (T(10.0), T(14.0), T(8.0))

            # Empty arrays (N = 0) must be safe no-ops
            rx0 = CuArray{T}(undef, 0); ry0 = CuArray{T}(undef, 0); rz0 = CuArray{T}(undef, 0)
            @test Definitions.wrap_pbc2!(rx0, ry0, box2) === nothing
            @test Definitions.wrap_pbc3!(rx0, ry0, rz0, box3) === nothing

            # DimensionMismatch guards
            @test_throws DimensionMismatch Definitions.wrap_pbc2!(CUDA.zeros(T, 3), CUDA.zeros(T, 4), box2)
            @test_throws DimensionMismatch Definitions.wrap_pbc3!(CUDA.zeros(T, 3), CUDA.zeros(T, 3), CUDA.zeros(T, 2), box3)

            rng = MersenneTwister(42)
            for N in (1, 33, 513)
                hx = T.((rand(rng, N) .- 0.5) .* 150.0)
                hy = T.((rand(rng, N) .- 0.5) .* 150.0)
                hz = T.((rand(rng, N) .- 0.5) .* 150.0)
                # Put exact box boundaries on index 1 when N >= 1
                hx[1] = T(0.5) * box2[1]
                hy[1] = -T(0.5) * box2[2]
                hz[1] = T(0.5) * box3[3]

                rx = CuArray(hx); ry = CuArray(hy)
                Definitions.wrap_pbc2!(rx, ry, box2)
                wx = Array(rx); wy = Array(ry)
                @test all(x -> -T(0.5) * box2[1] <= x < T(0.5) * box2[1], wx)
                @test all(y -> -T(0.5) * box2[2] <= y < T(0.5) * box2[2], wy)
                @test wx[1] ≈ -T(0.5) * box2[1]
                @test wy[1] ≈ -T(0.5) * box2[2]
                for i in 1:N
                    dx = wx[i] - hx[i]
                    dy = wy[i] - hy[i]
                    @test isapprox(dx / box2[1], round(dx / box2[1]); atol=T === Float32 ? 1f-4 : 1e-11)
                    @test isapprox(dy / box2[2], round(dy / box2[2]); atol=T === Float32 ? 1f-4 : 1e-11)
                end

                rx3 = CuArray(hx); ry3 = CuArray(hy); rz3 = CuArray(hz)
                Definitions.wrap_pbc3!(rx3, ry3, rz3, box3)
                wx3 = Array(rx3); wy3 = Array(ry3); wz3 = Array(rz3)
                @test all(x -> -T(0.5) * box3[1] <= x < T(0.5) * box3[1], wx3)
                @test all(y -> -T(0.5) * box3[2] <= y < T(0.5) * box3[2], wy3)
                @test all(z -> -T(0.5) * box3[3] <= z < T(0.5) * box3[3], wz3)
                @test wz3[1] ≈ -T(0.5) * box3[3]
            end
        end
    end

    @testset "Backends exported helpers" begin
        bk = _PE_BK.CUDABackend()
        @test _PE_BK.ensure_available(bk) === nothing
        @test_throws ArgumentError _PE_BK.ensure_available(_PE_BK.CPUBackend())

        for T in (Float32, Float64, Int32)
            v = _PE_BK.allocate_vector(bk, T, 8)
            @test v isa CuArray{T,1} && length(v) == 8
            m = _PE_BK.allocate_matrix(bk, T, 4, 3)
            @test m isa CuArray{T,2} && size(m) == (4, 3)
            zv = _PE_BK.zeros_vector(bk, T, 8)
            @test all(iszero, Array(zv))
            zm = _PE_BK.zeros_matrix(bk, T, 3, 2)
            @test all(iszero, Array(zm))
            fv = _PE_BK.fill_vector(bk, T(3), 5)
            @test _PE_BK.sum_elements(bk, fv) == T(15)
            hv = _PE_BK.from_host(bk, T[1, 2, 3, 4])
            @test _PE_BK.sum_elements(bk, hv) == T(10)
        end
    end

    @testset "bonded_energy_components, detach_bonded_terms!, evaluate_bonded! guard" begin
        T = Float64
        N = 12
        box = (T(12.0), T(12.0), T(12.0))
        st = build_simulation(; N, box, cutoff=T(2.5), skin=T(0.3), cap=Int32(64),
                              epsilon=T(1.0), sigma=T(1.0), temperature=T(0.5),
                              dt=T(0.001), precision=:f64, spatial_reorder=false)
        # Place 4 well-separated trimers
        hx = T[]; hy = T[]; hz = T[]
        for m in 0:3
            ox = T(-4.0 + 2.6 * m)
            push!(hx, ox, ox + T(1.1), ox)
            push!(hy, T(0.0), T(0.0), T(1.1))
            push!(hz, T(0.0), T(0.0), T(0.0))
        end
        copyto!(st.rx, hx); copyto!(st.ry, hy); copyto!(st.rz, hz)
        invalidate_forces!(st)

        @test isempty(bonded_energy_components(st))
        E_nb = total_potential_energy(st)

        bond_pairs = [(3m + 1, 3m + 2) for m in 0:3]
        angle_triples = [(3m + 2, 3m + 1, 3m + 3) for m in 0:3]
        fam_b = _PE_BF.BondedFamily(_PE_BF.HarmonicBondKind(),
            _PE_BF.build_interaction_table(N, bond_pairs, fill(1, length(bond_pairs))),
            (CuArray(T[50.0]), CuArray(T[1.0])), T, 3; name=:hb)
        fam_a = _PE_BF.BondedFamily(_PE_BF.HarmonicAngleKind(),
            _PE_BF.build_interaction_table(N, angle_triples, fill(1, length(angle_triples))),
            (CuArray(T[20.0]), CuArray(T[π / 2 - 0.2])), T, 3; name=:ha)
        terms = _PE_BF.BondedTerms((fam_b, fam_a), 3)
        attach_bonded_terms!(st, terms)

        comps = bonded_energy_components(st)
        @test length(comps) == 2
        E_tot = total_potential_energy(st)
        @test sum(last, comps) > 0.0
        @test isapprox(E_tot - E_nb, sum(last, comps); rtol=1e-10, atol=1e-10)

        # Regression: invalid compute_ev symbol throws ArgumentError (not TypeError)
        @test_throws ArgumentError _PE_BF.evaluate_bonded!(
            terms, st.rx, st.ry, st.rz, box, st.fx, st.fy, st.fz,
            st.Epot, st.virial_bonded, :bogus_mode)

        detach_bonded_terms!(st)
        @test st.bonded === nothing
        @test isempty(bonded_energy_components(st))
        @test isapprox(total_potential_energy(st), E_nb; rtol=1e-10, atol=1e-10)
    end

    @testset "BondedForces.harmonic_forces_soa_noE! (2D & 3D, Float32/Float64, N=0)" begin
        for T in (Float32, Float64)
            params = Definitions.HarmonicBondParams{T}(T(45.0), T(1.0))
            empty_bl = build_bondlist(0, Tuple{Int,Int}[])
            z0 = CuArray{T}(undef, 0)
            @test _PE_BF.harmonic_forces_soa_noE!(z0, z0, z0, z0, empty_bl, (T(10.0), T(10.0)), params) === nothing
            @test _PE_BF.harmonic_forces_soa_noE!(z0, z0, z0, z0, z0, z0, empty_bl, (T(10.0), T(10.0), T(10.0)), params) === nothing

            N = 16
            pairs = [(2k - 1, 2k) for k in 1:8]
            bl = build_bondlist(N, pairs)
            rng = MersenneTwister(123)
            rx = CuArray(T.(rand(rng, N) .* 6 .- 3))
            ry = CuArray(T.(rand(rng, N) .* 6 .- 3))
            rz = CuArray(T.(rand(rng, N) .* 6 .- 3))
            box2 = (T(10.0), T(10.0))
            box3 = (T(10.0), T(10.0), T(10.0))

            # 2D parity vs harmonic_forces_soa!
            fx1 = CUDA.zeros(T, N); fy1 = CUDA.zeros(T, N); E1 = CUDA.zeros(T, N)
            fx2 = CUDA.zeros(T, N); fy2 = CUDA.zeros(T, N)
            _PE_BF.harmonic_forces_soa!(rx, ry, fx1, fy1, E1, bl, box2, params)
            _PE_BF.harmonic_forces_soa_noE!(rx, ry, fx2, fy2, bl, box2, params)
            CUDA.synchronize()
            @test Array(fx2) ≈ Array(fx1) rtol=(T === Float32 ? 1f-5 : 1e-12)
            @test Array(fy2) ≈ Array(fy1) rtol=(T === Float32 ? 1f-5 : 1e-12)

            # 3D parity vs harmonic_forces_soa!
            fx3 = CUDA.zeros(T, N); fy3 = CUDA.zeros(T, N); fz3 = CUDA.zeros(T, N); E3 = CUDA.zeros(T, N)
            fx4 = CUDA.zeros(T, N); fy4 = CUDA.zeros(T, N); fz4 = CUDA.zeros(T, N)
            _PE_BF.harmonic_forces_soa!(rx, ry, rz, fx3, fy3, fz3, E3, bl, box3, params)
            _PE_BF.harmonic_forces_soa_noE!(rx, ry, rz, fx4, fy4, fz4, bl, box3, params)
            CUDA.synchronize()
            @test Array(fx4) ≈ Array(fx3) rtol=(T === Float32 ? 1f-5 : 1e-12)
            @test Array(fy4) ≈ Array(fy3) rtol=(T === Float32 ? 1f-5 : 1e-12)
            @test Array(fz4) ≈ Array(fz3) rtol=(T === Float32 ? 1f-5 : 1e-12)
        end
    end

    @testset "Custom AbstractPairPotential protocol hooks (pair_data, sorted_particle_arrays, pair_context, pair_self_energy, pair_fingerprint)" begin
        T = Float64
        N = 32
        box = (T(8.0), T(8.0), T(8.0))
        st_nosort = build_simulation(; N, box, cutoff=T(2.2), skin=T(0.3), cap=Int32(64),
                                     temperature=T(0.4), dt=T(0.002), precision=:f64,
                                     nonbonded=:none, spatial_reorder=false)
        st_sort = build_simulation(; N, box, cutoff=T(2.2), skin=T(0.3), cap=Int32(64),
                                   temperature=T(0.4), dt=T(0.002), precision=:f64,
                                   nonbonded=:none, spatial_reorder=true, reorder_interval=2)

        # Default protocol hook assertions
        dp = _DefaultHooksPair(2.0)
        @test pair_data(dp, st_nosort) === ()
        @test sorted_particle_arrays(dp, st_nosort) === ()
        @test pair_context(dp, (), 1) === nothing
        @test pair_self_energy(dp, (), 1, Float64) === 0.0
        @test pair_fingerprint(dp) == (_DefaultHooksPair, dp)

        # Copy identical coordinates and velocities
        rng = MersenneTwister(99)
        hx = T.(rand(rng, N) .* 7.0 .- 3.5)
        hy = T.(rand(rng, N) .* 7.0 .- 3.5)
        hz = T.(rand(rng, N) .* 7.0 .- 3.5)
        vx = T.(randn(rng, N) .* 0.3)
        vy = T.(randn(rng, N) .* 0.3)
        vz = T.(randn(rng, N) .* 0.3)
        for st in (st_nosort, st_sort)
            copyto!(st.rx, hx); copyto!(st.ry, hy); copyto!(st.rz, hz)
            copyto!(st.vx, vx); copyto!(st.vy, vy); copyto!(st.vz, vz)
            invalidate_forces!(st)
        end

        w_host = T.(0.5 .+ rand(rng, N))
        p_nosort = _TestWeightedPair(CuArray(copy(w_host)), T(2.2), T(3.0), T(0.25))
        p_sort = _TestWeightedPair(CuArray(copy(w_host)), T(2.2), T(3.0), T(0.25))
        @test length(pair_data(p_nosort, st_nosort)) == 1
        @test length(sorted_particle_arrays(p_nosort, st_nosort)) == 1
        @test pair_fingerprint(p_nosort) != pair_fingerprint(p_sort)

        attach_pair_potential!(st_nosort, p_nosort)
        attach_pair_potential!(st_sort, p_sort)

        E0_a = total_potential_energy(st_nosort)
        E0_b = total_potential_energy(st_sort)
        @test E0_a ≈ E0_b rtol=1e-11
        @test E0_a > sum(x -> 0.25 * x^2, w_host)

        spec_a = nve(st_nosort)
        spec_b = nve(st_sort)
        step_many!(st_nosort, spec_a, st_nosort.dt, 10; compute_energy=false)
        step_many!(st_sort, spec_b, st_sort.dt, 10; compute_energy=false)
        E1_a = total_potential_energy(st_nosort)
        E1_b = total_potential_energy(st_sort)
        @test isapprox(E1_a, E1_b; rtol=1e-9, atol=1e-9)
    end

    @testset "validate_integrator_inputs! across integrator specs" begin
        T = Float32
        st = build_simulation(; N=16, box=(T(8.0), T(8.0), T(8.0)), cutoff=T(2.0), skin=T(0.3),
                              cap=Int32(64), temperature=T(1.0), dt=T(0.002), precision=:f32)
        for spec in (_PE_SC.nve(st),
                     _PE_SC.baoab(st; gamma=T(1.0), temperature=T(1.0), dt=T(0.002)),
                     _PE_SC.eulerheun(st; gamma=T(1.0), temperature=T(1.0), dt=T(0.002)),
                     _PE_SC.csvr(st; temperature=T(1.0), tau=T(0.1)),
                     _PE_SC.nosehooverchain(st; temperature=T(1.0), tau=T(0.2)))
            @test _PE_SC.validate_integrator_inputs!(spec, st, T(0.002)) === nothing
        end
        @test_throws ArgumentError _PE_SC.validate_integrator_inputs!(nve(st), st, T(0.0))
        @test_throws ArgumentError _PE_SC.validate_integrator_inputs!(nve(st), st, T(-0.001))
    end
end
