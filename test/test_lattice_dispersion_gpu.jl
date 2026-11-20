module LatticeDispersionGPUChecks
# Lattice (1/r⁶) dispersion through the device engine against independent references:
# total LJ energy/forces/virial = shifted c12 repulsion (direct sum inside r_c)
#                                + full periodic −c6/r⁶ lattice sum (DispersionReference).
using Test, CUDA, ParticleDynamics, LinearAlgebra, Random
const ES = ParticleDynamics.Electrostatics
const SC = ParticleDynamics.SimulationCore
isdefined(@__MODULE__, :DispersionReference) || include(joinpath(@__DIR__, "dispersion_reference.jl"))
using .DispersionReference

relrms(F, Fref) = sqrt(sum(abs2, F .- Fref) / sum(abs2, Fref))

# jittered simple-cubic lattice (no overlaps), box L
function lattice(n, a; seed=7)
    rng = MersenneTwister(seed)
    L = n * a
    R = zeros(3, n^3); k = 0
    for i in 0:n-1, j in 0:n-1, l in 0:n-1
        k += 1
        R[:, k] .= ((i, j, l) .+ 0.5) .* a .- L / 2 .+ 0.12a .* (rand(rng, 3) .- 0.5)
    end
    return R, (L, L, L)
end

function repulsion_reference(R, c12, rc, L)
    N = size(R, 2); E = 0.0; F = zeros(3, N); W = zeros(3, 3)
    for i in 1:N-1, j in i+1:N
        d = R[:, i] - R[:, j]; d .-= collect(L) .* round.(d ./ collect(L))
        r2 = dot(d, d); r2 < rc^2 || continue
        E += c12 / r2^6 - c12 / rc^12
        f = 12c12 / r2^7
        F[:, i] .+= f .* d; F[:, j] .-= f .* d; W .+= f .* (d * d')
    end
    return E, F, W
end

function evaluate(R, L, force; T=Float64, eps=0.65, sig=0.3166, rc=0.9)
    N = size(R, 2)
    st = build_simulation(; N=N, box=L, nonbonded=:lj, epsilon=eps, sigma=sig, cutoff=rc, skin=0.1,
                          cap=Int32(256), precision=T === Float64 ? :f64 : :f32, spatial_reorder=false,
                          use_neighborlist=false)
    copyto!(st.rx, T.(R[1, :])); copyto!(st.ry, T.(R[2, :])); copyto!(st.rz, T.(R[3, :]))
    attach_dispersion!(st, force)
    @test nonbonded_backend(st) === :cluster
    SC.evaluate_forces_into_f!(st, true)
    F = Float64.(vcat(Array(st.fx)', Array(st.fy)', Array(st.fz)'))
    E = Float64(SC.total_potential_energy(st))
    w = virial_tensor(st)
    W = [w.xx w.xy w.xz; w.xy w.yy w.yz; w.xz w.yz w.zz]
    return E, F, Float64.(W), st
end

@testset "Lattice dispersion (1/r⁶ mesh) against independent references" verbose=true begin
    eps, sig, rc = 0.65, 0.3166, 0.9
    c6 = 4eps * sig^6; c12 = 4eps * sig^12
    R, L = lattice(10, 0.4)                                    # 1000 particles, box 4.0 (mesh ≫ window width)
    H = Matrix(Diagonal(collect(L)))
    Ed, Fd, Wd = dispersion_reference(R, fill(sqrt(c6), size(R, 2)), H)
    Er, Fr, Wr = repulsion_reference(R, c12, rc, L)
    Eref, Fref, Wref = Ed + Er, Fd .+ Fr, Wd .+ Wr

    @testset "short-range part is C² at the cutoff" begin
        sp = ES.C2ProlateDispersionSplit(rc, ES.generalized_prolate_shape_for_tolerance(1e-4, 2))
        for t in (1 - 1e-6, 1 - 1e-4)
            s = (t * rc)^2
            phi, pf6 = ES.dispersion_long_range_correction(sp, s)
            @test abs(1 / s^3 - phi) * rc^6 < 1e-9                  # V_s → 0
            @test abs(6 / s^4 - pf6) * rc^8 < 1e-6                  # force → 0
        end
    end

    for (name, force, bound) in (
            ("DispersionESP 1e-3", DispersionESP(real_cutoff=rc, tolerance=1e-3), 3e-3),
            ("DispersionESP 1e-4", DispersionESP(real_cutoff=rc, tolerance=1e-4), 3e-4),
            ("DispersionESP 1e-5", DispersionESP(real_cutoff=rc, tolerance=1e-5), 5e-5),
            ("DispersionPME", DispersionPME(real_cutoff=rc, real_space_tolerance=1e-5, mesh_spacing=0.05, order=6), 5e-4))
        @testset "$name (Float64)" begin
            E, F, W, st = evaluate(R, L, force; eps, sig, rc)
            ferr = relrms(F, Fref); fderr = relrms(F .- Fr, Fd)
            eerr = abs(E - Eref) / abs(Ed); werr = norm(W - Wref) / norm(Wd)
            @info name mesh = ES.solver_mesh(st.dispersion) total_force_err = ferr dispersion_force_err = fderr energy_err = eerr virial_err = werr
            @test fderr < bound
            @test eerr < bound
            @test werr < 2bound
            st = nothing; GC.gc(); CUDA.reclaim()
        end
    end

    @testset "Float32 path" begin
        E, F, W, st = evaluate(R, L, DispersionESP(real_cutoff=rc, tolerance=1e-4); T=Float32, eps, sig, rc)
        @test relrms(F .- Fr, Fd) < 1e-3
        @test abs(E - Eref) / abs(Ed) < 1e-3
        st = nothing; GC.gc(); CUDA.reclaim()
    end

    @testset "workflow descriptor and validation" begin
        @test dispersion_spec(DispersionESP(real_cutoff=rc, tolerance=1e-4)).influence === :c2_esp
        st = build_simulation(; N=8, box=(3.0, 3.0, 3.0), nonbonded=:lj, epsilon=eps, sigma=sig, cutoff=1.0,
                              precision=:f64, spatial_reorder=false, use_neighborlist=false)
        @test_throws ArgumentError attach_dispersion!(st, DispersionESP(real_cutoff=0.9))   # cutoff mismatch
    end
end

end # module
