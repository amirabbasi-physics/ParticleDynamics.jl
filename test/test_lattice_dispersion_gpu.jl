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
        # GSD settings round trip
        f = DispersionESP(real_cutoff=rc, tolerance=1e-4)
        st2 = build_simulation(; N=size(R, 2), box=L, nonbonded=:lj, epsilon=eps, sigma=sig, cutoff=rc, skin=0.1,
                               cap=Int32(256), precision=:f64, spatial_reorder=false, use_neighborlist=false)
        copyto!(st2.rx, R[1, :]); copyto!(st2.ry, R[2, :]); copyto!(st2.rz, R[3, :])
        attach_dispersion!(st2, f)
        rec = ES.dispersion_settings_record(st2.dispersion)
        g = ParticleDynamics.Workflow.dispersion_from_settings(rec)
        @test g isa DispersionESP
        sp2 = dispersion_spec(g)
        @test sp2.mesh == ES.solver_mesh(st2.dispersion)
        @test sp2.split.shape ≈ st2.dispersion.spec.split.shape
        @test sp2.window.shape ≈ st2.dispersion.spec.window.shape && sp2.window.order == st2.dispersion.spec.window.order
        st = nothing; st2 = nothing; GC.gc(); CUDA.reclaim()
    end

    @testset "DispersionESP 1e-6 (Float64)" begin
        E, F, W, st = evaluate(R, L, DispersionESP(real_cutoff=rc, tolerance=1e-6); eps, sig, rc)
        fderr = relrms(F .- Fr, Fd); eerr = abs(E - Eref) / abs(Ed)
        @info "DispersionESP 1e-6" mesh = ES.solver_mesh(st.dispersion) dispersion_force_err = fderr energy_err = eerr
        @test fderr < 1e-5
        @test eerr < 1e-5
        st = nothing; GC.gc(); CUDA.reclaim()
    end
end

# ------------------------------------------------------------------------------
# Lorentz–Berthelot tables: mesh carries √c6ᵢᵢ√c6ⱼⱼ Φ₆, the residual is C²-switched in real space
# ------------------------------------------------------------------------------
function lb_reference(R, ty, c6m, c12m, s6t, rc, rsw, L)
    N = size(R, 2); E = 0.0; F = zeros(3, N); W = zeros(3, 3)
    Ls = collect(L)
    for i in 1:N-1, j in i+1:N
        d = R[:, i] - R[:, j]; d .-= Ls .* round.(d ./ Ls)
        r2 = dot(d, d); r2 < rc^2 || continue
        r = sqrt(r2); a = ty[i]; b = ty[j]
        c12 = c12m[a, b]; dc6 = c6m[a, b] - s6t[a] * s6t[b]
        # shifted repulsion
        E += c12 / r2^6 - c12 / rc^12
        f = 12c12 / r2^7
        # switched residual  u = -dc6/r⁶ S(r)
        t = clamp((r - rsw) / (rc - rsw), 0.0, 1.0)
        S = 1 - 10t^3 + 15t^4 - 6t^5
        dS = (-30t^2 + 60t^3 - 30t^4) / (rc - rsw)
        u0 = -dc6 / r2^3
        du0 = 6dc6 / r^7
        E += u0 * S
        f += -(du0 * S + u0 * dS) / r
        F[:, i] .+= f .* d; F[:, j] .-= f .* d; W .+= f .* (d * d')
    end
    return E, F, W
end

@testset "Lattice dispersion with Lorentz–Berthelot mixing" begin
    rc = 0.9
    R, L = lattice(10, 0.4; seed=13)
    N = size(R, 2)
    ty = Int32[isodd(i) ? 1 : 2 for i in 1:N]
    sig = [0.2439 0.3458; 0.3458 0.4477] .* 0.9
    epsm = [0.3658 0.2340; 0.2340 0.1497]
    c6m = 4 .* epsm .* sig .^ 6; c12m = 4 .* epsm .* sig .^ 12
    s6_diag = sqrt.([c6m[1, 1], c6m[2, 2]])
    @test !isapprox(c6m[1, 2], s6_diag[1] * s6_diag[2]; rtol=1e-3)     # genuinely non-geometric
    H = Matrix(Diagonal(collect(L)))
    for frac in (0.85, 0.7)
        st = build_simulation(; N=N, box=L, nonbonded=:lj, epsilon=maximum(epsm), sigma=maximum(sig), cutoff=rc,
                              skin=0.1, cap=Int32(256), precision=:f64, spatial_reorder=false, use_neighborlist=false)
        copyto!(st.rx, R[1, :]); copyto!(st.ry, R[2, :]); copyto!(st.rz, R[3, :])
        copyto!(st.typeid, ty)
        st.sigma_pair = CuArray(sig); st.epsilon_pair = CuArray(epsm); st.rcut_pair = CuArray(fill(rc, 2, 2))
        attach_dispersion!(st, DispersionESP(real_cutoff=rc, tolerance=1e-5, lb_switch_fraction=frac))
        s6t = Float64.(Array(st.dispersion_s6))
        s6_atom = [s6t[t] for t in ty]
        if frac == 0.85
            # Rank-1 SVD mesh weights minimize composition-weighted long-range C6 residual vs diagonal √c6_aa
            res_svd  = sum((c6m[a, b] - s6t[a] * s6t[b])^2 for a in 1:2, b in 1:2)
            res_diag = sum((c6m[a, b] - s6_diag[a] * s6_diag[b])^2 for a in 1:2, b in 1:2)
            @test res_svd < 0.5 * res_diag
        end
        Ed, Fd, Wd = dispersion_reference(R, s6_atom, H)
        Es, Fs, Ws = lb_reference(R, ty, c6m, c12m, s6t, rc, frac * rc, L)
        Eref = Ed + Es; Fref = Fd .+ Fs; Wref = Wd .+ Ws
        SC.evaluate_forces_into_f!(st, true)
        F = Float64.(vcat(Array(st.fx)', Array(st.fy)', Array(st.fz)'))
        E = Float64(SC.total_potential_energy(st))
        w = virial_tensor(st); Wm = [w.xx w.xy w.xz; w.xy w.yy w.yz; w.xz w.yz w.zz]
        ferr = relrms(F, Fref); eerr = abs(E - Eref) / abs(Ed); werr = norm(Wm - Wref) / norm(Wd)
        @info "LB DispersionESP (Rank-1 SVD)" frac total_force_err = ferr energy_err = eerr virial_err = werr
        @test ferr < 1e-4
        @test eerr < 1e-4
        @test werr < 2e-4
        st = nothing; GC.gc(); CUDA.reclaim()
    end
end

# ------------------------------------------------------------------------------
# Fused (q, √c6) dual mesh: identical to the two separate meshes
# ------------------------------------------------------------------------------
@testset "Fused dual mesh matches separate meshes" begin
    rc = 0.9
    R, L = lattice(10, 0.4; seed=21)
    N = size(R, 2)
    q = [isodd(i) ? 0.4 : -0.4 for i in 1:N]
    P = 8; c1 = ParticleDynamics.Workflow.c2_esp_window_shape(1e-5, P, Float64); mesh = (32, 32, 32)
    function run(dual::Bool, T)
        try
            st = build_simulation(; N=N, box=L, nonbonded=:lj, epsilon=0.65, sigma=0.3166, cutoff=rc, skin=0.1,
                                  cap=Int32(256), precision=T === Float64 ? :f64 : :f32, spatial_reorder=false,
                                  use_neighborlist=false, charges=q)
            copyto!(st.rx, T.(R[1, :])); copyto!(st.ry, T.(R[2, :])); copyto!(st.rz, T.(R[3, :]))
            sp = electrostatics_spec(ESP(coulomb_prefactor=138.935, real_cutoff=rc, tolerance=1e-5, continuity=:c2,
                                         order=P, window_shape=c1, mesh=mesh), T)
            dsp = dispersion_spec(DispersionESP(real_cutoff=rc, tolerance=1e-5, order=P, window_shape=c1, mesh=mesh), T)
            attach_electrostatics!(st, sp)
            attach_dispersion!(st, dsp)
            if dual
                @test ES.dual_mesh_compatible(st.electrostatics, st.dispersion)
            else
                # Explicit mismatched `compact_fft=false` on dispersion forces separate-mesh execution in ClusterBackend
                s6_host = Array(st.dispersion_s6)[Array(st.typeid)]
                st.dispersion = ES.DispersionSolver(dsp, T, st.box3, s6_host,
                    Tuple{Int32,Int32,Float64}[], collect(1:N); compact_fft=false)
                @test !ES.dual_mesh_compatible(st.electrostatics, st.dispersion)
            end
            SC.evaluate_forces_into_f!(st, true)
            b = st.engine.run.cluster
            @test dual ? (b.dual !== nothing) : (b.dual === nothing)
            if dual
                # Also directly verify fused dual_mesh_* vs separate mesh_* on the exact same solver pair
                fx_d = CUDA.zeros(T, N); fy_d = CUDA.zeros(T, N); fz_d = CUDA.zeros(T, N); ep_d = CUDA.zeros(T, N); V_d = CUDA.zeros(T, 6)
                fx_s = CUDA.zeros(T, N); fy_s = CUDA.zeros(T, N); fz_s = CUDA.zeros(T, N); ep_s = CUDA.zeros(T, N); V_s = CUDA.zeros(T, 6)
                ES.dual_mesh_transform!(b.dual, b.solver, b.dsolver, st.rx, st.ry, st.rz, b.q, b.dw, true, b.order; perm=b.perm, nsup=b.nsup)
                ES.dual_mesh_gather!(b.dual, b.solver, b.dsolver, st.rx, st.ry, st.rz, b.q, b.dw, fx_d, fy_d, fz_d, ep_d, V_d, true, b.order; set=true, perm=b.perm, nsup=b.nsup)
                ES.mesh_transform!(b.solver, st.rx, st.ry, st.rz, b.q, true, b.order; perm=b.perm, nsup=b.nsup)
                ES.mesh_gather!(b.solver, st.rx, st.ry, st.rz, b.q, fx_s, fy_s, fz_s, ep_s, V_s, true, b.order; set=true, perm=b.perm, nsup=b.nsup)
                ES.mesh_transform!(b.dsolver, st.rx, st.ry, st.rz, b.dw, true, b.order; perm=b.perm, nsup=b.nsup)
                ES.mesh_gather!(b.dsolver, st.rx, st.ry, st.rz, b.dw, fx_s, fy_s, fz_s, ep_s, V_s, true, b.order; set=false, add_virial=true, perm=b.perm, nsup=b.nsup)
                CUDA.synchronize()
                # For P = 8 on a 32³ Float32 grid, G_Nyquist ≈ 2.4e7 amplifies 1-ULP (~8e-8)
                # atomic-spread ordering variance to ~2e-6 after gathering.
                tol_dir = T === Float64 ? 1e-12 : 5e-6
                Fd = Float64.(vcat(Array(fx_d)', Array(fy_d)', Array(fz_d)'))
                Fs = Float64.(vcat(Array(fx_s)', Array(fy_s)', Array(fz_s)'))
                @test relrms(Fd, Fs) < tol_dir
                @test relrms(Float64.(Array(ep_d)), Float64.(Array(ep_s))) < tol_dir
                @test norm(Float64.(Array(V_d)) .- Float64.(Array(V_s))) / max(norm(Float64.(Array(V_s))), 1.0) < 10tol_dir
            end
            F = Float64.(vcat(Array(st.fx)', Array(st.fy)', Array(st.fz)'))
            E = Float64(SC.total_potential_energy(st))
            w = virial_tensor(st)
            return F, E, [w.xx, w.yy, w.zz, w.xy, w.xz, w.yz]
        finally
            GC.gc(); CUDA.reclaim()
        end
    end
    for (T, tol) in ((Float64, 1e-11), (Float32, 2e-6))
        F1, E1, W1 = run(true, T); F0, E0, W0 = run(false, T)
        @test relrms(F1, F0) < tol
        @test abs(E1 - E0) / abs(E0) < tol
        @test norm(W1 - W0) / norm(W0) < 10tol
    end
end

# ------------------------------------------------------------------------------
# 64-bit fixed-point slot accumulation: bitwise reproducible Float32 forces
# ------------------------------------------------------------------------------
@testset "Fixed-point (Int64) cluster force accumulation" begin
    R, L = lattice(12, 0.36; seed=5)
    N = size(R, 2)
    function forces(acc)
        st = build_simulation(; N=N, box=L, nonbonded=:lj, epsilon=0.65, sigma=0.3166, cutoff=1.0, skin=0.1,
                              cap=Int32(256), precision=:f32, spatial_reorder=false, use_neighborlist=false,
                              nonbonded_backend=:cluster, force_accumulation=acc)
        copyto!(st.rx, Float32.(R[1, :])); copyto!(st.ry, Float32.(R[2, :])); copyto!(st.rz, Float32.(R[3, :]))
        out = Matrix{Float32}[]
        for _ in 1:3
            SC.evaluate_forces_into_f!(st, true)
            push!(out, vcat(Array(st.fx)', Array(st.fy)', Array(st.fz)'))
        end
        st = nothing; GC.gc(); CUDA.reclaim()
        return out
    end
    fx = forces(:fixed64); ff = forces(:float32)
    @test fx[1] == fx[2] == fx[3]                                       # bitwise
    @test relrms(Float64.(fx[1]), Float64.(ff[1])) < 2e-6
    st = build_simulation(; N=8, box=(3.0, 3.0, 3.0), nonbonded=:lj, cutoff=1.0, precision=:f32,
                          use_neighborlist=false, force_accumulation=:fixed64)
    @test force_accumulation(st) === :fixed64
    set_force_accumulation!(st, :float32)
    @test force_accumulation(st) === :float32
    @test_throws ArgumentError set_force_accumulation!(st, :bogus)
    @test_throws ArgumentError build_simulation(; N=8, box=(3.0, 3.0, 3.0), nonbonded=:lj, cutoff=1.0,
                                                precision=:f32, force_accumulation=:bogus)
    # Overlap clamp safety: two particles nearly on top of each other stay finite without Int64 wraparound
    st_ov = build_simulation(; N=2, box=(4.0, 4.0, 4.0), nonbonded=:lj, epsilon=1.0f0, sigma=1.0f0, cutoff=1.2f0,
                             skin=0.1f0, precision=:f32, use_neighborlist=false, nonbonded_backend=:cluster,
                             force_accumulation=:fixed64)
    copyto!(st_ov.rx, Float32[0.0, 0.05]); copyto!(st_ov.ry, Float32[0.0, 0.0]); copyto!(st_ov.rz, Float32[0.0, 0.0])
    SC.evaluate_forces_into_f!(st_ov, false)
    fx_ov = Array(st_ov.fx)
    @test all(isfinite, fx_ov) && fx_ov[1] < 0f0 && fx_ov[2] > 0f0 && fx_ov[1] == -fx_ov[2]
    st = nothing; st_ov = nothing; GC.gc(); CUDA.reclaim()
end

# ------------------------------------------------------------------------------
# tune_dispersion & workflow co-gridding of C² ESP + DispersionESP
# ------------------------------------------------------------------------------
@testset "tune_dispersion and workflow co-gridding" begin
    R, L = lattice(8, 0.45; seed=31)
    N = size(R, 2)
    st = build_simulation(; N=N, box=L, nonbonded=:lj, epsilon=0.65, sigma=0.3166, cutoff=0.9, skin=0.1,
                          cap=Int32(256), precision=:f64, spatial_reorder=false, use_neighborlist=false)
    copyto!(st.rx, R[1, :]); copyto!(st.ry, R[2, :]); copyto!(st.rz, R[3, :])
    tuned = tune_dispersion(st, DispersionESP(real_cutoff=0.9); target=1e-4)
    @test tuned.relative_force_error <= 1e-4
    @test st.dispersion === nothing                                     # restored previous state
    # Workflow co-gridding puts ESP(continuity=:c2) + DispersionESP on a compatible shared mesh/window
    q = [isodd(i) ? 0.4 : -0.4 for i in 1:N]
    sys = ParticleSystem(Matrix(R'); box=L, charges=q)
    comp = ParticleDynamics.Workflow.compile_forces(sys, [
        LennardJones(epsilon=0.65, sigma=0.3166, cutoff=0.9, pairs=:neighborlist,
                     neighborlist=ClusterPairList(buffer=0.1, force_accumulation=:fixed64)),
        ESP(coulomb_prefactor=138.935, real_cutoff=0.9, tolerance=1e-4, continuity=:c2),
        DispersionESP(real_cutoff=0.9, tolerance=1e-3),
    ]; precision=:f32)
    @test comp.build_kwargs[:force_accumulation] === :fixed64
    @test comp.metadata[:electrostatics].mesh == comp.metadata[:dispersion].mesh
    @test comp.metadata[:electrostatics].window.order == comp.metadata[:dispersion].window.order
    @test comp.metadata[:electrostatics].window.shape == comp.metadata[:dispersion].window.shape
    st = nothing; GC.gc(); CUDA.reclaim()
end

# ------------------------------------------------------------------------------
# C² LJ switches on the cluster-pair backend agree with the ELL backend
# ------------------------------------------------------------------------------
@testset "C² LJ switches: cluster backend matches ELL backend" begin
    R, L = lattice(10, 0.4; seed=9)
    N = size(R, 2)
    for mod in (:force_switch, :potential_switch)
        res = map((:ell, :cluster)) do backend
            st = build_simulation(; N=N, box=L, nonbonded=:lj, epsilon=0.65, sigma=0.3166, cutoff=0.9, skin=0.1,
                                  cap=Int32(256), precision=:f64, spatial_reorder=false,
                                  vdw_modifier=mod, vdw_switch_distance=0.75)
            copyto!(st.rx, R[1, :]); copyto!(st.ry, R[2, :]); copyto!(st.rz, R[3, :])
            backend === :cluster && set_nonbonded_backend!(st, :cluster)
            SC.evaluate_forces_into_f!(st, true)
            F = vcat(Array(st.fx)', Array(st.fy)', Array(st.fz)')
            E = Float64(SC.total_potential_energy(st))
            st = nothing; GC.gc(); CUDA.reclaim()
            (F, E)
        end
        @test relrms(res[2][1], res[1][1]) < 1e-11
        @test abs(res[2][2] - res[1][2]) / abs(res[1][2]) < 1e-11
    end
end

end # module
