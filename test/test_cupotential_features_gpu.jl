module CuPotentialFeaturesGPUChecks
# Accuracy and smoothness checks of the cuPotential-class primitives:
#   C² generalized prolates, C² ESP (`ESP(continuity=:c2)`), C² Lennard-Jones switches,
#   and the independent 1/r⁶ lattice-dispersion oracle.
using Test, CUDA, ParticleDynamics, LinearAlgebra, Random
const ES = ParticleDynamics.Electrostatics
const SC = ParticleDynamics.SimulationCore

isdefined(@__MODULE__, :EwaldReference) || include(joinpath(@__DIR__, "ewald_reference.jl"))
isdefined(@__MODULE__, :DispersionReference) || include(joinpath(@__DIR__, "dispersion_reference.jl"))
using .EwaldReference, .DispersionReference

relrms(F, Fref) = sqrt(sum(abs2, F .- Fref) / sum(abs2, Fref))

@testset "cuPotential-class features" verbose=true begin

@testset "Generalized prolates: boundary order, derivative, integral" begin
    x, w = ES.gauss_legendre(200; a=0.0, b=1.0)
    for (a, c) in ((2, 13.2), (3, 13.6))
        pf = ES.GeneralizedProlateFunction(c, a)
        @test pf(0.0) ≈ 1.0 atol=1e-13
        @test pf(1.0) == 0.0
        @test abs(ES.prolate_derivative(pf, 1.0 - 1e-9)) < 1e-10        # Φ'(1) = 0 (vanishes like (1 − x)^(α−1))
        for t in (0.13, 0.5, 0.91)
            fd = (pf(t + 1e-6) - pf(t - 1e-6)) / 2e-6
            @test ES.prolate_derivative(pf, t) ≈ fd rtol=1e-7
            @test ES.prolate_integral(pf, t) ≈ sum(w .* t .* pf.(t .* x)) rtol=1e-12
        end
    end
    # Sidelobe calibration reproduces the paper's Table 2 shape at α = 0 within 1 %
    @test isapprox(ES.generalized_prolate_shape_for_tolerance(1e-4, 0), 12.024; rtol=0.01)
end

@testset "C² split and window: smoothness at the cutoff and across grid cells" begin
    sp = ES.C2ProlateSplit(1.0, ES.generalized_prolate_shape_for_tolerance(1e-4, 2))
    k = ES.device_pair_kernel(sp, Float64)
    e(r) = ES.pair_kernel(k, r, 1 / r)[1]
    f(r) = ES.pair_kernel(k, r, 1 / r)[2] * r            # radial force magnitude
    @test abs(e(1 - 1e-7)) < 1e-12
    @test abs(f(1 - 1e-7)) < 1e-10                         # C⁰ ESP has an O(ε) force jump here
    fprime(r) = (f(r + 1e-5) - f(r - 1e-5)) / 2e-5
    @test abs(fprime(1 - 2e-5)) < 1e-4                     # force derivative → 0 (C²)

    cw = ES.generalized_prolate_shape_for_tolerance(5e-5, 3)
    @test ES.max_c2_prolate_order(7.5) >= 4
    @test ES.c2_window_resolved(4, 7.5, Float32) && ES.c2_window_resolved(4, 7.5, Float64)
    w4 = ES.C2ProlateWindow(4, 7.5)
    st4 = ES.device_stencil(w4, Float64)
    @test st4 isa ES.ProlatePolyStencil{4,Float64,8,2}
    for u in (0.17, 0.5, 3.83)
        k0, wt, dw = ES.window_stencil(st4, u)
        k0w, wtw = ES.window_weights(st4, u)
        @test k0 == k0w && all(isapprox.(wt, wtw; atol=1e-15))
        @test isapprox(sum(wt), 1.0; atol=1e-14)
        @test isapprox(sum(dw), 0.0; atol=1e-13)
    end
    for P in (4, 6, 7, 8)
        P <= ES.max_c2_prolate_order(cw) || continue
        win = ES.C2ProlateWindow(P, cw)
        st = ES.device_stencil(win, Float64)
        u0 = iseven(P) ? 7.0 : 7.5
        kL, wL, dL = ES.window_stencil(st, u0 - 1e-12)
        kR, wR, dR = ES.window_stencil(st, u0 + 1e-12)
        nodes(k, v) = Dict(k + j - 1 => v[j] for j in 1:P)
        for (L, R, tol) in ((nodes(kL, wL), nodes(kR, wR), 1e-10), (nodes(kL, dL), nodes(kR, dR), 1e-8))
            jump = maximum(abs(get(L, n, 0.0) - get(R, n, 0.0)) for n in union(keys(L), keys(R)))
            @test jump < tol                                # weights AND force weights continuous
        end
    end
end

function _cloud(N, L; seed=3)
    rng = MersenneTwister(seed)
    R = rand(rng, 3, N) .* collect(L) .- collect(L) ./ 2
    q = randn(rng, N); q .-= sum(q) / N
    return R, q
end

function _es_forces(R, q, L, spec; T=Float64)
    N = size(R, 2)
    st = build_simulation(; N=N, box=L, nonbonded=:none, cutoff=spec.real_cutoff, skin=0.3, cap=Int32(256),
                          precision=T === Float64 ? :f64 : :f32, charges=q, spatial_reorder=false)
    copyto!(st.rx, T.(R[1, :])); copyto!(st.ry, T.(R[2, :])); copyto!(st.rz, T.(R[3, :]))
    attach_electrostatics!(st, spec)
    SC.evaluate_forces_into_f!(st, true)
    F = vcat(Array(st.fx)', Array(st.fy)', Array(st.fz)')
    return Float64(sum(Float64, Array(st.Epot))), Float64.(F)
end

@testset "ESP(continuity=:c2) accuracy against an independent Ewald sum" begin
    L = (14.0, 15.0, 16.0); R, q = _cloud(120, L)
    Eref, Fref, _ = ewald_reference(R, q, [L[1] 0 0; 0 L[2] 0; 0 0 L[3]])
    for (tol, bound) in ((1e-3, 5e-3), (1e-4, 5e-4), (1e-5, 6e-5))
        spec = electrostatics_spec(ESP(coulomb_prefactor=1.0, real_cutoff=4.0, tolerance=tol, continuity=:c2), Float64)
        @test spec.influence === :c2_esp
        E, F = _es_forces(R, q, L, spec)
        err = relrms(F, Fref)
        @info "C2 ESP" tol mesh = ES.resolve_mesh(spec, L) force_err = err energy_err = abs(E - Eref) / abs(Eref)
        @test err < bound
        @test abs(E - Eref) / abs(Eref) < bound
    end
    # the C⁰ path is unchanged
    spec0 = electrostatics_spec(ESP(coulomb_prefactor=1.0, real_cutoff=4.0, tolerance=1e-4), Float64)
    @test spec0.influence === :esp && spec0.split isa ES.ProlateSplit
end

@testset "C² Lennard-Jones switches: smooth to zero, f = −du/dr" begin
    for mod in (:force_switch, :potential_switch), T in (Float64,)
        st = build_simulation(; N=2, box=(10.0, 10.0, 10.0), nonbonded=:lj, epsilon=1.0, sigma=1.0, cutoff=2.5,
                              skin=0.3, cap=Int32(8), precision=:f64, spatial_reorder=false,
                              vdw_modifier=mod, vdw_switch_distance=2.0)
        @test vdw_modifier(st) === mod
        function eval_at(r)
            copyto!(st.rx, [0.0, r]); copyto!(st.ry, zeros(2)); copyto!(st.rz, zeros(2))
            SC.evaluate_forces_into_f!(st, true)
            return Float64(SC.total_potential_energy(st)), Float64(Array(st.fx)[2])
        end
        for r in (1.1, 1.9, 2.2, 2.45)
            up, _ = eval_at(r + 1e-6); um, _ = eval_at(r - 1e-6); _, fr = eval_at(r)
            @test fr ≈ -(up - um) / 2e-6 rtol=1e-6 atol=1e-9
        end
        u, fr = eval_at(2.5 - 1e-7)
        @test abs(u) < 1e-9 && abs(fr) < 1e-6
        u1, f1 = eval_at(1.5)
        if mod === :potential_switch                         # unchanged below the switch distance
            @test u1 ≈ 4 * (1.5^-12 - 1.5^-6) rtol=1e-12
        end
        st = nothing; GC.gc(); CUDA.reclaim()
    end
    @test_throws ArgumentError build_simulation(; N=2, box=(10.0, 10.0, 10.0), nonbonded=:lj, cutoff=2.5,
                                                precision=:f64, vdw_modifier=:force_switch, vdw_switch_distance=3.0)
end

@testset "1/r⁶ dispersion oracle: β invariance and strain virial" begin
    rng = MersenneTwister(11)
    H = [4.2 0.3 0.0; 0.0 4.5 0.2; 0.0 0.0 4.8]
    R = H * (rand(rng, 3, 14) .- 0.5); s6 = 0.5 .+ rand(rng, 14)
    ex = ((1, 2, 0.0), (3, 4, 0.5))
    E1, F1, W1 = dispersion_reference(R, s6, H; exceptions=ex, beta=0.75)
    E2, F2, W2 = dispersion_reference(R, s6, H; exceptions=ex, beta=1.15)
    @test abs(E1 - E2) < 1e-10 * abs(E1)
    @test maximum(abs, F1 .- F2) < 1e-9 * maximum(abs, F1)
    @test maximum(abs, W1 .- W2) < 1e-9 * maximum(abs, W1)
    h = 1e-6
    for a in 1:3, b in 1:3
        S = Matrix(1.0I, 3, 3); S[a, b] += h; Ep, _, _ = dispersion_reference(S * R, s6, S * H; exceptions=ex, beta=0.9)
        S = Matrix(1.0I, 3, 3); S[a, b] -= h; Em, _, _ = dispersion_reference(S * R, s6, S * H; exceptions=ex, beta=0.9)
        @test W1[a, b] ≈ -(Ep - Em) / 2h rtol=1e-6 atol=1e-8
    end
end

@testset "ClusterBackend split spread vs. gather order" begin
    rng = MersenneTwister(31)
    n, a = 8, 0.5
    L = (n * a, n * a, n * a)
    N = n^3
    R = zeros(3, N)
    idx = 0
    for ix in 0:n-1, iy in 0:n-1, iz in 0:n-1
        idx += 1
        R[:, idx] .= ((ix, iy, iz) .+ 0.5) .* a .- L[1] / 2 .+ 0.12a .* (rand(rng, 3) .- 0.5)
    end
    q = [isodd(i) ? 0.4 : -0.4 for i in 1:N]
    rc = 0.9
    P = 8
    c1 = ParticleDynamics.Workflow.c2_esp_window_shape(1e-5, P, Float64)
    mesh = (32, 32, 32)
    DE = ParticleDynamics.DeviceEngine

    function eval_cluster_spread(smem::Bool, ::Type{T}, with_disp::Bool; check_order_parity::Bool=false, tol::Float64=1e-6) where {T}
        try
            st = build_simulation(; N=N, box=L, nonbonded=:lj, epsilon=0.65, sigma=0.3166, cutoff=rc, skin=0.1,
                                  cap=Int32(256), precision=T === Float64 ? :f64 : :f32, spatial_reorder=false,
                                  use_neighborlist=false, nonbonded_backend=:cluster, charges=q, dt=1e-4)
            copyto!(st.rx, T.(R[1, :])); copyto!(st.ry, T.(R[2, :])); copyto!(st.rz, T.(R[3, :]))
            fill!(st.vx, zero(T)); fill!(st.vy, zero(T)); fill!(st.vz, zero(T))
            sp = electrostatics_spec(ESP(coulomb_prefactor=138.935, real_cutoff=rc, tolerance=1e-5, continuity=:c2,
                                         order=P, window_shape=c1, mesh=mesh), T)
            attach_electrostatics!(st, sp)
            if !smem
                st.electrostatics = ES.ElectrostaticsSolver(sp, T, st.box3, Array(st.charge),
                    Tuple{Int32,Int32,Float64}[], collect(1:N); smem_mesh=false)
            end
            if with_disp
                dsp = dispersion_spec(DispersionESP(real_cutoff=rc, tolerance=1e-5, order=P, window_shape=c1, mesh=mesh), T)
                attach_dispersion!(st, dsp)
                if !smem
                    s6_host = Array(st.dispersion_s6)[Array(st.typeid)]
                    st.dispersion = ES.DispersionSolver(dsp, T, st.box3, s6_host,
                        Tuple{Int32,Int32,Float64}[], collect(1:N); smem_mesh=false)
                end
                @test ES.dual_mesh_compatible(st.electrostatics, st.dispersion)
            end
            @test nonbonded_backend(st) === :cluster
            SC.evaluate_forces_into_f!(st, true)
            b = st.engine.run.cluster
            @test b !== nothing
            @test with_disp ? (b.dual !== nothing) : (b.dual === nothing)
            @test b.spread_order !== b.order
            @test sort(Array(b.spread_order)) == collect(Int32, 1:N)

            if check_order_parity
                # Direct parity between strided `b.spread_order` and unstrided `b.order`
                fx1 = CUDA.zeros(T, N); fy1 = CUDA.zeros(T, N); fz1 = CUDA.zeros(T, N); ep1 = CUDA.zeros(T, N); V1 = CUDA.zeros(T, 6)
                fx0 = CUDA.zeros(T, N); fy0 = CUDA.zeros(T, N); fz0 = CUDA.zeros(T, N); ep0 = CUDA.zeros(T, N); V0 = CUDA.zeros(T, 6)
                if with_disp
                    ES.dual_mesh_transform!(b.dual, b.solver, b.dsolver, st.rx, st.ry, st.rz, b.q, b.dw, true, b.spread_order; perm=nothing, nsup=nothing)
                    ES.dual_mesh_gather!(b.dual, b.solver, b.dsolver, st.rx, st.ry, st.rz, b.q, b.dw, fx1, fy1, fz1, ep1, V1, true, b.order; set=true, perm=nothing, nsup=nothing)
                    ES.dual_mesh_transform!(b.dual, b.solver, b.dsolver, st.rx, st.ry, st.rz, b.q, b.dw, true, b.order; perm=nothing, nsup=nothing)
                    ES.dual_mesh_gather!(b.dual, b.solver, b.dsolver, st.rx, st.ry, st.rz, b.q, b.dw, fx0, fy0, fz0, ep0, V0, true, b.order; set=true, perm=nothing, nsup=nothing)
                else
                    ES.mesh_transform!(b.solver, st.rx, st.ry, st.rz, b.q, true, b.spread_order; perm=nothing, nsup=nothing)
                    ES.mesh_gather!(b.solver, st.rx, st.ry, st.rz, b.q, fx1, fy1, fz1, ep1, V1, true, b.order; set=true, perm=nothing, nsup=nothing)
                    ES.mesh_transform!(b.solver, st.rx, st.ry, st.rz, b.q, true, b.order; perm=nothing, nsup=nothing)
                    ES.mesh_gather!(b.solver, st.rx, st.ry, st.rz, b.q, fx0, fy0, fz0, ep0, V0, true, b.order; set=true, perm=nothing, nsup=nothing)
                end
                CUDA.synchronize()
                Fm1 = Float64.(vcat(Array(fx1)', Array(fy1)', Array(fz1)'))
                Fm0 = Float64.(vcat(Array(fx0)', Array(fy0)', Array(fz0)'))
                @test relrms(Fm1, Fm0) < tol
                @test relrms(Float64.(Array(ep1)), Float64.(Array(ep0))) < tol
                @test maximum(abs, Float64.(Array(V1)) .- Float64.(Array(V0))) / max(norm(Float64.(Array(V0))), 1.0) < tol
            end

            F = Float64.(vcat(Array(st.fx)', Array(st.fy)', Array(st.fz)'))
            E = Float64(SC.total_potential_energy(st))
            w = virial_tensor(st)
            W = [Float64(w.xx), Float64(w.yy), Float64(w.zz), Float64(w.xy), Float64(w.xz), Float64(w.yz)]
            # Exercise captured step graph (`cluster_step_parts`) and `_dispose!`
            spec = SC.nve(st)
            for k in 1:3
                SC.step!(st, spec, T(1e-4); compute_energy=(k == 3))
            end
            DE.synchronize_state!(st)
            b2 = st.engine.run.cluster
            @test b2.spread_order !== b2.order
            Fs = Float64.(vcat(Array(st.fx)', Array(st.fy)', Array(st.fz)'))
            Es = Float64(SC.total_potential_energy(st))
            ws = virial_tensor(st)
            Ws = [Float64(ws.xx), Float64(ws.yy), Float64(ws.zz), Float64(ws.xy), Float64(ws.xz), Float64(ws.yz)]
            SC._drop_engine!(st.engine, st)
            @test st.engine === nothing
            return F, E, W, Fs, Es, Ws
        finally
            GC.gc(); CUDA.reclaim()
        end
    end

    for (label, with_disp) in (("single-mesh ESP(c2)", false), ("dual-mesh ESP(c2)+DispersionESP", true))
        for (T, tol, step_tol) in ((Float64, 1e-13, 1e-12), (Float32, 1e-6, 5e-6))
            @testset "$label ($T)" begin
                F1, E1, W1, Fs1, Es1, Ws1 = eval_cluster_spread(true, T, with_disp)
                F0, E0, W0, Fs0, Es0, Ws0 = eval_cluster_spread(false, T, with_disp; check_order_parity=true, tol=tol)
                @test relrms(F1, F0) < tol
                @test abs(E1 - E0) / max(abs(E0), 1.0) < tol
                @test maximum(abs, W1 .- W0) / max(norm(W0), 1.0) < tol
                @test relrms(Fs1, Fs0) < step_tol
                @test abs(Es1 - Es0) / max(abs(Es0), 1.0) < step_tol
                @test maximum(abs, Ws1 .- Ws0) / max(norm(Ws0), 1.0) < step_tol
            end
        end
    end
end

@testset "P = 4 C² prolate SMEM vs strided parity (single & dual)" begin
    rng = MersenneTwister(41)
    n, a = 8, 0.48
    L = (n * a, n * a, n * a)
    N = n^3
    R = zeros(3, N)
    idx = 0
    for ix in 0:n-1, iy in 0:n-1, iz in 0:n-1
        idx += 1
        R[:, idx] .= ((ix, iy, iz) .+ 0.5) .* a .- L[1] / 2 .+ 0.14a .* (rand(rng, 3) .- 0.5)
    end
    q0 = [i % 7 == 0 ? 0.0 : (isodd(i) ? 0.5 : -0.5) for i in 1:N]
    q0 .-= sum(q0) / N
    rc = 0.85
    mesh = (24, 24, 24)

    function eval_p4(smem::Bool, ::Type{T}, with_disp::Bool, energy::Bool) where {T}
        qT = T.(q0)
        qs = sum(Float64, qT)
        i0 = findfirst(!iszero, qT)
        i0 !== nothing && (qT[i0] = T(Float64(qT[i0]) - qs))
        try
            st = build_simulation(; N=N, box=L, nonbonded=:lj, epsilon=0.65, sigma=0.3166, cutoff=rc, skin=0.12,
                                  cap=Int32(256), precision=T === Float64 ? :f64 : :f32, spatial_reorder=false,
                                  use_neighborlist=false, nonbonded_backend=:cluster, charges=qT, dt=1e-4)
            copyto!(st.rx, T.(R[1, :])); copyto!(st.ry, T.(R[2, :])); copyto!(st.rz, T.(R[3, :]))
            ef = ESP(coulomb_prefactor=138.935, real_cutoff=rc, tolerance=5e-4, continuity=:c2, order=4, mesh=mesh)
            sp = electrostatics_spec(ef, T)
            @test sp.window.order == 4
            attach_electrostatics!(st, sp)
            if !smem
                st.electrostatics = ES.ElectrostaticsSolver(sp, T, st.box3, Array(st.charge),
                    Tuple{Int32,Int32,Float64}[], collect(1:N); smem_mesh=false)
            end
            @test st.electrostatics.smem_mesh == smem
            if with_disp
                df = DispersionESP(real_cutoff=rc, tolerance=1e-3, mesh=mesh,
                                   order=sp.window.order, window_shape=sp.window.shape)
                dsp = dispersion_spec(df, T)
                attach_dispersion!(st, dsp)
                if !smem
                    s6_host = Array(st.dispersion_s6)[Array(st.typeid)]
                    st.dispersion = ES.DispersionSolver(dsp, T, st.box3, s6_host,
                        Tuple{Int32,Int32,Float64}[], collect(1:N); smem_mesh=false)
                end
                @test st.dispersion.smem_mesh == smem
                @test ES.dual_mesh_compatible(st.electrostatics, st.dispersion)
            end
            SC.evaluate_forces_into_f!(st, energy)
            F = Float64.(vcat(Array(st.fx)', Array(st.fy)', Array(st.fz)'))
            E = energy ? Float64(SC.total_potential_energy(st)) : 0.0
            w = virial_tensor(st)
            W = energy ? [Float64(w.xx), Float64(w.yy), Float64(w.zz), Float64(w.xy), Float64(w.xz), Float64(w.yz)] : zeros(6)
            return F, E, W
        finally
            GC.gc(); CUDA.reclaim()
        end
    end

    for (lbl, with_disp) in (("single P=4", false), ("dual P=4", true)),
        (T, tol) in ((Float64, 1e-13), (Float32, 2e-6)),
        energy in (false, true)
        @testset "$lbl ($T, E=$energy)" begin
            F1, E1, W1 = eval_p4(true, T, with_disp, energy)
            F0, E0, W0 = eval_p4(false, T, with_disp, energy)
            @test relrms(F1, F0) < tol
            if energy
                @test abs(E1 - E0) / max(abs(E0), 1.0) < tol
                @test maximum(abs, W1 .- W0) / max(norm(W0), 1.0) < tol
            end
        end
    end
end

end # outer testset

end # module
