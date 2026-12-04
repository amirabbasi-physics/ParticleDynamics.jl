# ==============================================================================
# Phase 1G Comprehensive Unseen-System, NHC, Native-Potential & Unit-Invariance
# GPU Verification Suite
# ==============================================================================
# Runs all 5 domains by default (`PD_GEN_PART="all"`), or chunked subsets via
# `PD_GEN_PART=units|nhc|poly|slab|mlip_2d` (comma-separated lists and finer
# sub-parts `units_a|units_b|slab_a|slab_b|mlip_2d_a|mlip_2d_b|mlip_2d_c` also
# supported for fast `compute-sanitizer --tool memcheck` runs).

isdefined(Main, :BiomolecularFixtures) || include(joinpath(@__DIR__, "fixtures_biomolecular.jl"))

module GeneralizationUnitsGPUChecks

using Test
using CUDA
using LinearAlgebra
using Random
using Statistics
using StaticArrays
using ParticleDynamics
using ParticleDynamics: SimulationCore, Electrostatics, ClusterPairs, BondedForces,
                        RigidWaterConstraints, ConstraintClusters, DeviceEngine,
                        NeighborLists, Definitions, Filters, Workflow
using Main.BiomolecularFixtures

const SC  = SimulationCore
const ES  = Electrostatics
const CP  = ClusterPairs
const BF  = BondedForces
const RW  = RigidWaterConstraints
const CC  = ConstraintClusters
const DE  = DeviceEngine
const NL  = NeighborLists
const Def = Definitions
const F   = Filters
const WF  = Workflow
const FX  = BiomolecularFixtures

CUDA.allowscalar(false)

const _GEN_PART = get(ENV, "PD_GEN_PART", "all")
_run_part(name::AbstractString) = (_GEN_PART == "all") || (name in split(_GEN_PART, ","))

_relnorm(a, b) = norm(a .- b) / max(norm(b), 1e-30)

function _build_scaled_lj_state(::Type{T}, u::FX.UnitSystem;
                                n_side::Int=4, spacing_red::Float64=1.45,
                                rc_red::Float64=2.20, skin_red::Float64=0.35,
                                dt_red::Float64=0.002, kT_red::Float64=1.1,
                                nonbonded::Symbol=:lj,
                                backend::Symbol=:cluster,
                                force_accumulation::Symbol=:auto,
                                seed::Int=1101) where {T<:AbstractFloat}
    rng = MersenneTwister(seed)
    sL = u.L; sE = u.E; sM = u.M
    sT = FX.time_scale(u); sV = FX.velocity_scale(u)
    N = n_side^3
    L_red = n_side * spacing_red
    L = L_red * sL
    box = (L, L, L)
    rx = Vector{Float64}(undef, N); ry = Vector{Float64}(undef, N); rz = Vector{Float64}(undef, N)
    idx = 0
    for ix in 0:(n_side - 1), iy in 0:(n_side - 1), iz in 0:(n_side - 1)
        idx += 1
        rx[idx] = FX.mic((-0.5 * L_red + (ix + 0.5) * spacing_red + 0.05 * spacing_red * sin(1.3 * idx)) * sL, L)
        ry[idx] = FX.mic((-0.5 * L_red + (iy + 0.5) * spacing_red + 0.05 * spacing_red * cos(1.7 * idx)) * sL, L)
        rz[idx] = FX.mic((-0.5 * L_red + (iz + 0.5) * spacing_red + 0.05 * spacing_red * sin(2.1 * idx)) * sL, L)
    end
    vx = randn(rng, N) .* sqrt(kT_red); vy = randn(rng, N) .* sqrt(kT_red); vz = randn(rng, N) .* sqrt(kT_red)
    vx .-= mean(vx); vy .-= mean(vy); vz .-= mean(vz)
    vx .*= sV; vy .*= sV; vz .*= sV

    rc = (nonbonded === :wca ? 2.0^(1 / 6) : rc_red) * sL; skin = skin_red * sL; dt = dt_red * sT
    facc = force_accumulation === :auto ? (T === Float32 ? :fixed64 : :auto) : force_accumulation
    st = SC.build_simulation(;
        N=N, box=T.(box), cutoff=T(rc), skin=T(skin), cap=Int32(128), neigh_interval=10,
        nonbonded=nonbonded, epsilon=T(sE), sigma=T(sL), mass=T(sM),
        temperature=zero(T), dt=T(dt),
        precision=(T === Float64 ? :f64 : :f32),
        spatial_reorder=false, nonbonded_backend=backend,
        force_accumulation=facc,
    )
    copyto!(st.rx, T.(rx)); copyto!(st.ry, T.(ry)); copyto!(st.rz, T.(rz))
    copyto!(st.vx, T.(vx)); copyto!(st.vy, T.(vy)); copyto!(st.vz, T.(vz))
    SC.invalidate_forces!(st)
    return st, (; pos=(rx, ry, rz), box, rc, skin, dt, kT=kT_red * sE, u)
end

function _build_scaled_cluster_constr_state(::Type{T}, u::FX.UnitSystem;
                                            dt_red::Float64=0.001, seed::Int=1201) where {T<:AbstractFloat}
    rng = MersenneTwister(seed)
    sL = u.L; sE = u.E; sM = u.M
    sT = FX.time_scale(u); sV = FX.velocity_scale(u)
    L = 10.0 * sL; box = (L, L, L)
    # 12 atoms: 3-atom closed triangle (general.n == 1), 4-atom k=3 star (stars.n == 1), 5 free atoms
    p_red = SVector{3,Float64}[
        SVector(-2.0, -1.5, 0.0), SVector(-1.0, -1.5, 0.0), SVector(-1.5, -1.5 + 0.5 * sqrt(3.0), 0.0),
        SVector(1.5, 1.5, 0.0),
        SVector(1.5 + 0.9, 1.5, 0.0),
        SVector(1.5 - 0.45, 1.5 + 0.7794228634, 0.0),
        SVector(1.5 - 0.45, 1.5 - 0.7794228634, 0.0),
        SVector(-3.0, 2.5, -1.0), SVector(3.0, -2.5, 1.0), SVector(0.0, 0.0, 2.5),
        SVector(-1.5, 2.5, 2.0), SVector(2.0, -1.5, -2.0),
    ]
    m_red = Float64[2.0, 1.5, 1.2, 3.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0]
    N = length(p_red)
    v_red = randn(rng, 3, N) .* 0.6
    for d in 1:3; v_red[d, :] .-= sum(m_red .* v_red[d, :]) / sum(m_red); end

    cons = Tuple{Int32,Int32,Float64}[
        (Int32(1), Int32(2), 1.0 * sL), (Int32(2), Int32(3), 1.0 * sL), (Int32(3), Int32(1), 1.0 * sL),
        (Int32(4), Int32(5), 0.9 * sL), (Int32(4), Int32(6), 0.9 * sL), (Int32(4), Int32(7), 0.9 * sL),
    ]
    rc = 2.5 * sL; skin = 0.35 * sL; dt = dt_red * sT
    st = SC.build_simulation(;
        N=N, box=T.(box), cutoff=T(rc), skin=T(skin), cap=Int32(64), neigh_interval=10,
        nonbonded=:lj, epsilon=T(sE), sigma=T(sL), mass=T.(m_red .* sM),
        temperature=zero(T), dt=T(dt), precision=(T === Float64 ? :f64 : :f32),
        spatial_reorder=false, nonbonded_backend=:cluster,
        force_accumulation=(T === Float32 ? :fixed64 : :auto),
    )
    copyto!(st.rx, T[p[1] * sL for p in p_red])
    copyto!(st.ry, T[p[2] * sL for p in p_red])
    copyto!(st.rz, T[p[3] * sL for p in p_red])
    copyto!(st.vx, T.(v_red[1, :] .* sV))
    copyto!(st.vy, T.(v_red[2, :] .* sV))
    copyto!(st.vz, T.(v_red[3, :] .* sV))
    # Exclude constrained internal pairs from LJ so ring/star dynamics are smooth
    lj_exc = [(Int(a), Int(b), 0.0) for (a, b, _) in cons]
    push!(lj_exc, (5, 6, 0.0), (5, 7, 0.0), (6, 7, 0.0))
    SC.set_lj_exceptions!(st, lj_exc)
    SC.attach_constraint_clusters!(st, cons; tolerance=(T === Float32 ? 1e-6 : 1e-13),
                                   maxiter=200, project_initial=true)
    CC.constrain_velocities!(st.constraint_clusters.workspace, st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, box)
    CC.save_reference!(st.constraint_clusters.workspace, st.rx, st.ry, st.rz)
    SC.invalidate_forces!(st)
    return st, (; cons, box, u)
end

# ---- Native-Julia GPU MLIP (:replace, capturable, virial, neighbor_list) ----
# C^1-smooth force-shifted LJ radial descriptor potential (continuous energy & zero force at rcut)
struct NativeRadialMLIP{T} <: SC.AbstractExternalPotential
    epsilon::T
    sigma::T
    rcut::T
    rc2::T
    eshift::T
    fshift::T
    calls::Base.RefValue{Int}
end

function NativeRadialMLIP(::Type{T}=Float64; epsilon::Real=1.0, sigma::Real=0.52, rcut::Real=1.08) where {T}
    eps64 = Float64(epsilon); sig64 = Float64(sigma); rc64 = Float64(rcut)
    s2 = (sig64 / rc64)^2
    s6 = s2 * s2 * s2
    esh = 4.0 * eps64 * (s6 * s6 - s6)
    fsh = 24.0 * eps64 * (2.0 * s6 * s6 - s6) / rc64
    return NativeRadialMLIP{T}(T(eps64), T(sig64), T(rc64), T(rc64^2), T(esh), T(fsh), Ref(0))
end

SC.external_force_mode(::NativeRadialMLIP) = :replace
SC.is_device_capturable(::NativeRadialMLIP) = true
SC.provides_virial(::NativeRadialMLIP) = true
SC.needs_neighbor_list(::NativeRadialMLIP) = true
SC.external_fingerprint(p::NativeRadialMLIP{T}) where {T} =
    (NativeRadialMLIP, T, p.epsilon, p.sigma, p.rcut, p.eshift, p.fshift)

function _native_mlip_kernel!(r::NTuple{3}, f::NTuple{3}, energy, virial, flat, counts, geom,
                              eps::T, sig::T, rcut::T, rc2::T, eshift::T, fshift::T,
                              ::Val{E}, ::Val{V}) where {T,E,V}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    N = length(r[1])
    i > N && return nothing
    @inbounds begin
        Lx, Ly, Lz = Def.box_lengths(geom, Val(3))
        hx = T(0.5) * Lx; hy = T(0.5) * Ly; hz = T(0.5) * Lz
        xi = r[1][i]; yi = r[2][i]; zi = r[3][i]
        fx_i = zero(T); fy_i = zero(T); fz_i = zero(T); e_i = zero(T)
        w1 = zero(T); w2 = zero(T); w3 = zero(T); w4 = zero(T); w5 = zero(T); w6 = zero(T)
        sig2 = sig * sig
        cnt = Int(counts[i])
        for slot in 0:(cnt - 1)
            j = flat[slot * N + i]
            dx = xi - r[1][j]; dx -= ifelse(dx >= hx, Lx, zero(T)); dx += ifelse(dx < -hx, Lx, zero(T))
            dy = yi - r[2][j]; dy -= ifelse(dy >= hy, Ly, zero(T)); dy += ifelse(dy < -hy, Ly, zero(T))
            dz = zi - r[3][j]; dz -= ifelse(dz >= hz, Lz, zero(T)); dz += ifelse(dz < -hz, Lz, zero(T))
            r2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
            if r2 > zero(T) && r2 < rc2
                invr2 = one(T) / r2
                invr = sqrt(invr2)
                dist = r2 * invr
                s2 = sig2 * invr2; s6 = s2 * s2 * s2; s12 = s6 * s6
                fr = T(24) * eps * (T(2) * s12 - s6) * invr2 - fshift * invr
                fxij = fr * dx; fyij = fr * dy; fzij = fr * dz
                fx_i += fxij; fy_i += fyij; fz_i += fzij
                E && (e_i += T(0.5) * (T(4) * eps * (s12 - s6) - eshift + (dist - rcut) * fshift))
                if V
                    w1 += T(0.5) * dx * fxij; w2 += T(0.5) * dy * fyij; w3 += T(0.5) * dz * fzij
                    w4 += T(0.5) * dx * fyij; w5 += T(0.5) * dx * fzij; w6 += T(0.5) * dy * fzij
                end
            end
        end
        f[1][i] = fx_i; f[2][i] = fy_i; f[3][i] = fz_i
        E && (energy[i] = e_i)
        if V
            virial[i, 1] = w1; virial[i, 2] = w2; virial[i, 3] = w3
            virial[i, 4] = w4; virial[i, 5] = w5; virial[i, 6] = w6
        end
    end
    return nothing
end

function SC.enqueue_external_forces!(p::NativeRadialMLIP{T}, run, energy::Bool, virial::Bool) where {T}
    p.calls[] += 1
    N = length(run.r[1])
    ws = run.neighbors; nb = ws.list
    @cuda threads=128 blocks=cld(N, 128) NL._device_if_valid!(
        ws.state, _native_mlip_kernel!, run.r, run.f, run.energy, run.virial,
        nb.neighbors_flat, nb.counts, ws.geom, p.epsilon, p.sigma, p.rcut, p.rc2, p.eshift, p.fshift,
        energy ? Val(true) : Val(false), virial ? Val(true) : Val(false))
    return nothing
end

# ---- Additive GPU-capturable trap + smooth harmonic confining wall ----
struct AdditiveHarmonicWall{T} <: SC.AbstractExternalPotential
    k_trap::T
    k_wall::T
    z_margin::T
    calls::Base.RefValue{Int}
end

AdditiveHarmonicWall(::Type{T}=Float64; k_trap::Real=2.0, k_wall::Real=15.0, z_margin::Real=0.35) where {T} =
    AdditiveHarmonicWall{T}(T(k_trap), T(k_wall), T(z_margin), Ref(0))

SC.external_force_mode(::AdditiveHarmonicWall) = :additive
SC.is_device_capturable(::AdditiveHarmonicWall) = true
SC.provides_virial(::AdditiveHarmonicWall) = true
SC.external_fingerprint(p::AdditiveHarmonicWall{T}) where {T} =
    (AdditiveHarmonicWall, T, p.k_trap, p.k_wall, p.z_margin)

function _additive_wall_kernel!(r::NTuple{3}, f::NTuple{3}, energy, virial, geom,
                                k_trap::T, k_wall::T, z_margin::T, ::Val{E}, ::Val{V}) where {T,E,V}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(r[1]) && return nothing
    @inbounds begin
        Lx, _, Lz = Def.box_lengths(geom, Val(3))
        dx = r[1][i]; dx -= Lx * round(dx / Lx)
        fx_add = -k_trap * dx
        f[1][i] += fx_add
        z = r[3][i]; z -= Lz * round(z / Lz)
        z_lim = max(T(0.5) * Lz - z_margin, zero(T))
        dz_hi = max(z - z_lim, zero(T))
        dz_lo = max(-z_lim - z, zero(T))
        fz_add = -k_wall * dz_hi + k_wall * dz_lo
        f[3][i] += fz_add
        E && (energy[i] += T(0.5) * k_trap * dx * dx + T(0.5) * k_wall * (dz_hi * dz_hi + dz_lo * dz_lo))
        if V
            virial[i, 1] += dx * fx_add
            virial[i, 3] += z * fz_add
        end
    end
    return nothing
end

function SC.enqueue_external_forces!(p::AdditiveHarmonicWall{T}, run, energy::Bool, virial::Bool) where {T}
    p.calls[] += 1
    N = length(run.r[1])
    ws = run.neighbors
    @cuda threads=256 blocks=cld(N, 256) NL._device_if_valid!(
        ws.state, _additive_wall_kernel!, run.r, run.f, run.energy, run.virial, ws.geom,
        p.k_trap, p.k_wall, p.z_margin,
        energy ? Val(true) : Val(false), virial ? Val(true) : Val(false))
    return nothing
end

function _oracle_additive_wall(rx, ry, rz, box, p::AdditiveHarmonicWall)
    N = length(rx); Lx = Float64(box[1]); Lz = Float64(box[3])
    kt = Float64(p.k_trap); kw = Float64(p.k_wall); zm = Float64(p.z_margin)
    z_lim = max(0.5 * Lz - zm, 0.0)
    Fx = zeros(N); Fy = zeros(N); Fz = zeros(N); E = 0.0; W = zeros(6)
    for i in 1:N
        dx = FX.mic(Float64(rx[i]), Lx)
        fx = -kt * dx; Fx[i] = fx; E += 0.5 * kt * dx * dx; W[1] += dx * fx
        z = FX.mic(Float64(rz[i]), Lz)
        dhi = max(z - z_lim, 0.0); dlo = max(-z_lim - z, 0.0)
        fz = -kw * dhi + kw * dlo; Fz[i] = fz
        E += 0.5 * kw * (dhi^2 + dlo^2); W[3] += z * fz
    end
    return (Fx, Fy, Fz), E, W
end

@testset "Phase 1G: Unseen-System, NHC, Native-Potential & Unit-Invariance GPU Suite" begin

    # ==========================================================================
    # PART 1: Unit-System Invariance
    # ==========================================================================
    if _run_part("units") || _run_part("units_a") || _run_part("units_b")
    @testset "1. Unit-System Invariance (Reduced, GROMACS, AMBER, SI / Weak-Force)" begin
        units_f64 = (FX.UNIT_REDUCED, FX.UNIT_GROMACS, FX.UNIT_AMBER, FX.UNIT_SI_EXACT)
        units_f32 = (FX.UNIT_REDUCED, FX.UNIT_GROMACS, FX.UNIT_AMBER, FX.UNIT_SI_WEAK_F32, FX.UNIT_SI_WEAK_1E18)

        if _run_part("units") || _run_part("units_a")
        @testset "1A. Adaptive :fixed64 ClusterPairs & Fixed64ForceMatrix across 4 unit systems + 1e-18 weak-force" begin
            ref_F = nothing; ref_E = 0.0; ref_W = 0.0; ref_R = nothing; ref_V = nothing; ref_Etot = 0.0
            for u in units_f32
                st, meta = _build_scaled_lj_state(Float32, u; n_side=4, spacing_red=1.45,
                                                  force_accumulation=:fixed64, seed=1101)
                SC.evaluate_configuration!(st, SC.EvaluationRequest(forces=true, energy=true, virial=true))
                eng = st.engine.run.cluster.eng
                @test eng.use_fixed64
                @test CP._slot_forces(eng) isa CP.Fixed64ForceMatrix
                @test Array(eng.list.counts)[CP.CL_ERR] == Int32(0)
                if FX.force_scale(u) < 1e-10
                    @test eng.fixed_scale > Float32(1 << 30)
                    @test ispow2(Float64(eng.fixed_scale))
                    @test isapprox(Float64(eng.fixed_scale) * eng.inv_fixed_scale, 1.0; rtol=1e-14)
                end

                sL = u.L; sE = u.E; sF = FX.force_scale(u); sV = FX.velocity_scale(u)
                F_dim = (Float64.(Array(st.fx)) ./ sF, Float64.(Array(st.fy)) ./ sF, Float64.(Array(st.fz)) ./ sF)
                E_dim = SC.total_potential_energy(st) / sE
                W_dim = SC.total_virial_trace(st) / sE
                @test all(isfinite, F_dim[1]) && isfinite(E_dim) && isfinite(W_dim)

                # Verify against CPU Float64 LJ oracle at this unit scale
                F_cpu, E_cpu, W_cpu = FX.cpu_lj_oracle(
                    (Float64.(Array(st.rx)), Float64.(Array(st.ry)), Float64.(Array(st.rz))),
                    Float64.(st.box3), u.E, u.L, meta.rc; shift=false)
                @test _relnorm(Float64.(Array(st.fx)), F_cpu[1]) < 2e-4
                @test isapprox(SC.total_potential_energy(st), E_cpu; rtol=2e-4)
                @test isapprox(SC.total_virial_trace(st), sum(W_cpu[1:3]); rtol=2e-4)

                # Step 20 NVE steps and compare dimensionless state across all unit systems
                spec = SC.nve(st)
                SC.step_many!(st, spec, st.dt, 20; compute_energy=false)
                obs = SC.collect_step_observables(st, spec)
                @test Array(eng.list.counts)[CP.CL_ERR] == Int32(0)
                R_dim = (Float64.(Array(st.rx)) ./ sL, Float64.(Array(st.ry)) ./ sL, Float64.(Array(st.rz)) ./ sL)
                V_dim = (Float64.(Array(st.vx)) ./ sV, Float64.(Array(st.vy)) ./ sV, Float64.(Array(st.vz)) ./ sV)
                Etot_dim = obs.Etot / sE

                if ref_F === nothing
                    ref_F = F_dim; ref_E = E_dim; ref_W = W_dim
                    ref_R = R_dim; ref_V = V_dim; ref_Etot = Etot_dim
                else
                    for d in 1:3
                        @test _relnorm(F_dim[d], ref_F[d]) < 5e-4
                        @test maximum(abs, R_dim[d] .- ref_R[d]) < 1e-4
                        @test _relnorm(V_dim[d], ref_V[d]) < 5e-4
                    end
                    @test isapprox(E_dim, ref_E; rtol=5e-4)
                    @test isapprox(W_dim, ref_W; rtol=5e-4)
                    @test isapprox(Etot_dim, ref_Etot; rtol=5e-4)
                end
            end
        end
        end

        if _run_part("units") || _run_part("units_b")
        @testset "1B. ESP + DispersionESP + RigidWater across 4 unit systems (Float64 incl. literal SI & Float32 :fixed64)" begin
            for (T, ulist, tol) in ((Float64, units_f64, 1e-7), (Float32, units_f32[1:4], 1e-3))
                ref = nothing
                for u in ulist
                    st, meta = FX.build_electrolyte_box(T; n_side=4, spacing_red=1.65, dt_red=0.0005,
                                                        kT_red=1.5, n_ion_pairs=4, u=u,
                                                        with_esp=true, with_disp=true,
                                                        mesh=(24, 24, 24),
                                                        force_accumulation=(T === Float32 ? :fixed64 : :auto),
                                                        seed=2101)
                    SC.evaluate_configuration!(st, SC.EvaluationRequest(forces=true, energy=true, virial=true))
                    sL = u.L; sE = u.E; sF = FX.force_scale(u); sV = FX.velocity_scale(u)
                    if T === Float32
                        eng = st.engine.run.cluster.eng
                        @test eng.use_fixed64 && CP._slot_forces(eng) isa CP.Fixed64ForceMatrix
                        @test Array(eng.list.counts)[CP.CL_ERR] == Int32(0)
                        FX.force_scale(u) < 1e-10 && @test eng.fixed_scale > Float32(1 << 30)
                    end
                    Fx = Float64.(Array(st.fx)) ./ sF
                    Fy = Float64.(Array(st.fy)) ./ sF
                    Fz = Float64.(Array(st.fz)) ./ sF
                    E_tot0 = SC.total_potential_energy(st) / sE
                    E_es   = SC.electrostatic_energy(st).total / sE
                    d_en   = SC.dispersion_energy(st)
                    E_disp = (d_en.reciprocal + d_en.self + d_en.zero_mode) / sE
                    W_tr   = SC.total_virial_trace(st) / sE
                    @test all(isfinite, Fx) && isfinite(E_tot0) && isfinite(E_es) && isfinite(E_disp) && isfinite(W_tr)

                    spec = SC.nve(st)
                    for _ in 1:15
                        SC.step!(st, spec, st.dt; compute_energy=false)
                    end
                    obs = SC.collect_step_observables(st, spec)
                    werr = FX.max_water_err(st, meta.waters, meta.oh, meta.hh)
                    @test werr.rel < (T === Float64 ? 1e-11 : 2e-5)
                    Rx = Float64.(Array(st.rx)) ./ sL
                    Vx = Float64.(Array(st.vx)) ./ sV
                    Etot = obs.Etot / sE

                    if ref === nothing
                        ref = (; Fx, Fy, Fz, E_tot0, E_es, E_disp, W_tr, Rx, Vx, Etot)
                    else
                        @test _relnorm(Fx, ref.Fx) < tol
                        @test _relnorm(Fy, ref.Fy) < tol
                        @test _relnorm(Fz, ref.Fz) < tol
                        @test isapprox(E_tot0, ref.E_tot0; rtol=tol)
                        @test isapprox(E_es,   ref.E_es;   rtol=tol)
                        @test isapprox(E_disp, ref.E_disp; rtol=tol)
                        @test isapprox(W_tr,   ref.W_tr;   rtol=tol)
                        @test maximum(abs, Rx .- ref.Rx) < (T === Float64 ? 1e-8 : 5e-4)
                        @test _relnorm(Vx, ref.Vx) < (T === Float64 ? 1e-8 : 2e-3)
                        @test isapprox(Etot, ref.Etot; rtol=tol)
                    end
                end
            end
        end
        end

        if _run_part("units") || _run_part("units_a")
        @testset "1C. ConstraintClusters (stars + general cycle) across 4 unit systems (incl. literal SI)" begin
            ref = nothing
            for u in units_f64
                st, meta = _build_scaled_cluster_constr_state(Float64, u; dt_red=0.001, seed=1201)
                @test st.constraint_clusters.workspace.general.n == 1
                @test st.constraint_clusters.workspace.stars.n == 1
                spec = SC.nve(st)
                for _ in 1:25
                    SC.step!(st, spec, st.dt; compute_energy=false)
                end
                obs = SC.collect_step_observables(st, spec)
                berr = FX.max_bond_err(st, meta.cons)
                rerr = FX.max_rattle_bond_err(st, meta.cons)
                @test berr.rel < 1e-11
                @test rerr < 1e-11
                sL = u.L; sE = u.E; sV = FX.velocity_scale(u)
                Rx = Float64.(Array(st.rx)) ./ sL
                Vx = Float64.(Array(st.vx)) ./ sV
                Etot = obs.Etot / sE
                W_c = SC.constraint_virial_trace(st) / sE
                if ref === nothing
                    ref = (; Rx, Vx, Etot, W_c)
                else
                    @test maximum(abs, Rx .- ref.Rx) < 1e-9
                    @test _relnorm(Vx, ref.Vx) < 1e-9
                    @test isapprox(Etot, ref.Etot; rtol=1e-9)
                    @test isapprox(W_c, ref.W_c; rtol=1e-9, atol=1e-9)
                end
            end
        end
        end

        if _run_part("units") || _run_part("units_b")
        @testset "1D. NHC, CSVR, DeviceCRescale & MonteCarloBarostatSpec across 4 unit systems (incl. literal SI)" begin
            # NHC deterministic trajectory & chain-variable invariance
            nhc_ref = nothing
            for u in units_f64
                st, meta = _build_scaled_lj_state(Float64, u; n_side=4, spacing_red=1.45, seed=1301)
                sL = u.L; sE = u.E; sT = FX.time_scale(u); sV = FX.velocity_scale(u)
                spec = SC.nosehooverchain(st; temperature=1.2 * sE, tau=0.2 * sT,
                                          chain_length=3, substeps=5, propagator=:gromacs)
                for _ in 1:30
                    SC.step!(st, spec, st.dt; compute_energy=false)
                end
                obs = SC.collect_step_observables(st, spec)
                cur = (
                    Rx = Array(st.rx) ./ sL,
                    Vx = Array(st.vx) ./ sV,
                    H  = obs.extended_hamiltonian / sE,
                    xi = Array(spec.workspace.xi) .* sT,
                    eta = Array(spec.workspace.eta),
                )
                if nhc_ref === nothing
                    nhc_ref = cur
                else
                    @test maximum(abs, cur.Rx .- nhc_ref.Rx) < 1e-9
                    @test _relnorm(cur.Vx, nhc_ref.Vx) < 1e-9
                    @test isapprox(cur.H, nhc_ref.H; rtol=1e-9)
                    @test maximum(abs, cur.xi .- nhc_ref.xi) < 1e-9
                    @test maximum(abs, cur.eta .- nhc_ref.eta) < 1e-9
                end
            end

            # CSVR deterministic Philox trajectory invariance (including SI Kold << eps(Float32))
            csvr_ref = nothing
            for u in units_f64
                st, meta = _build_scaled_lj_state(Float64, u; n_side=4, spacing_red=1.45, kT_red=2.5, seed=1302)
                sL = u.L; sE = u.E; sT = FX.time_scale(u); sV = FX.velocity_scale(u)
                Random.seed!(4242)
                spec = SC.csvr(st; temperature=1.0 * sE, tau=0.15 * sT)
                for _ in 1:30
                    SC.step!(st, spec, st.dt; compute_energy=false)
                end
                obs = SC.collect_step_observables(st, spec)
                scale_val = only(Array(spec.workspace.last_velocity_scale_per_bath))
                @test scale_val != 1.0 && isfinite(scale_val)
                cur = (
                    Rx = Array(st.rx) ./ sL,
                    Vx = Array(st.vx) ./ sV,
                    Ekin = obs.Ekin_total / sE,
                    scale = scale_val,
                )
                if csvr_ref === nothing
                    csvr_ref = cur
                else
                    @test isapprox(cur.scale, csvr_ref.scale; rtol=1e-9)
                    @test isapprox(cur.Ekin, csvr_ref.Ekin; rtol=1e-9)
                    @test maximum(abs, cur.Rx .- csvr_ref.Rx) < 1e-9
                    @test _relnorm(cur.Vx, csvr_ref.Vx) < 1e-9
                end
            end

            # DeviceCRescale deterministic NPT invariance
            cr_ref = nothing
            for u in units_f64
                st, meta = _build_scaled_lj_state(Float64, u; n_side=4, spacing_red=1.50, seed=1303)
                sL = u.L; sE = u.E; sT = FX.time_scale(u)
                sP = FX.pressure_scale(u); sK = FX.compressibility_scale(u)
                V0 = SC.cell_volume(st)
                cr = SC.StochasticCellRescalingState(st; pressure=1.2 * sP, kT=1.1 * sE,
                                                     compressibility=0.15 * sK, tau=0.5 * sT, seed=0x51a0)
                SC.attach_pressure_control!(st, cr; interval=5)
                spec = SC.nve(st)
                for _ in 1:25
                    SC.step!(st, spec, st.dt; compute_energy=false)
                end
                DE.synchronize_state!(st)
                @test cr.events == 5
                cur = (
                    Vratio = SC.cell_volume(st) / V0,
                    P_dim  = cr.last_pressure / sP,
                    dV_dim = cr.volume_change / (sL^3),
                    Rx     = Array(st.rx) ./ sL,
                )
                @test cur.Vratio != 1.0 && isfinite(cur.P_dim)
                if cr_ref === nothing
                    cr_ref = cur
                else
                    @test isapprox(cur.Vratio, cr_ref.Vratio; rtol=1e-9)
                    @test isapprox(cur.P_dim,  cr_ref.P_dim;  rtol=1e-9)
                    @test isapprox(cur.dV_dim, cr_ref.dV_dim; rtol=1e-9)
                    @test maximum(abs, cur.Rx .- cr_ref.Rx) < 1e-9
                end
            end

            # MonteCarloBarostatSpec deterministic NPT invariance
            mc_ref = nothing
            for u in units_f64
                st, meta = _build_scaled_lj_state(Float64, u; n_side=4, spacing_red=1.50, seed=1304)
                sL = u.L; sE = u.E; sP = FX.pressure_scale(u)
                V0 = SC.cell_volume(st)
                mc = SC.MonteCarloBarostatSpec(st; pressure=1.2 * sP, kT=1.1 * sE, frequency=5,
                                               mode=:isotropic, scale=:atoms, max_dV_frac=0.015, seed=0x51b0)
                SC.attach_pressure_control!(st, mc)
                spec = SC.nve(st)
                for _ in 1:30
                    SC.step!(st, spec, st.dt; compute_energy=false)
                end
                DE.synchronize_state!(st)
                @test mc.attempts == 6 && mc.accepts > 0
                cur = (
                    accepts = mc.accepts,
                    Vratio  = SC.cell_volume(st) / V0,
                    dE_dim  = mc.energy_change / sE,
                    pv_dim  = mc.pv_work / sE,
                    Rx      = Array(st.rx) ./ sL,
                )
                if mc_ref === nothing
                    mc_ref = cur
                else
                    @test cur.accepts == mc_ref.accepts
                    @test isapprox(cur.Vratio, mc_ref.Vratio; rtol=1e-9)
                    @test isapprox(cur.dE_dim, mc_ref.dE_dim; rtol=1e-9, atol=1e-9)
                    @test isapprox(cur.pv_dim, mc_ref.pv_dim; rtol=1e-9, atol=1e-9)
                    @test maximum(abs, cur.Rx .- mc_ref.Rx) < 1e-9
                end
            end
        end
        end
    end
    end # units

    # ==========================================================================
    # PART 2: Comprehensive Nose-Hoover Chain Physics Suite
    # ==========================================================================
    if _run_part("nhc")
    @testset "2. Comprehensive Nose-Hoover Chain Physics Suite" begin

        @testset "2A. :gromacs 4th-order dt^4 scaling (H_nhc drift scales with dt^4)" begin
            # Force-free ideal gas removes 2nd-order Verlet force error so full `SC.step!`
            # measures the pure SY5 4th-order NHC splitting error in H_nhc at common timestamps!
            dt_coarse = 0.02
            n_ckpts = 8
            dts = (dt_coarse, dt_coarse / 2, dt_coarse / 4)
            drifts = Float64[]
            for dt in dts
                stride = round(Int, dt_coarse / dt)
                st = SC.build_simulation(;
                    N=64, box=(10.0, 10.0, 10.0), cutoff=1.5, skin=0.25, cap=Int32(32),
                    nonbonded=:none, epsilon=0.0, sigma=1.0, mass=1.0,
                    temperature=0.0, dt=dt, precision=:f64, spatial_reorder=false,
                )
                rng = MersenneTwister(2201)
                vx0 = randn(rng, 64) .* 1.8
                vy0 = randn(rng, 64) .* 1.8
                vz0 = randn(rng, 64) .* 1.8
                copyto!(st.vx, vx0); copyto!(st.vy, vy0); copyto!(st.vz, vz0)
                H0 = 0.5 * (sum(abs2, vx0) + sum(abs2, vy0) + sum(abs2, vz0)) # exact H_nhc(t=0) (xi=eta=U=0)
                spec = SC.nosehooverchain(st; temperature=1.0, tau=0.10, chain_length=3,
                                          substeps=1, propagator=:gromacs)
                max_d = 0.0
                for _ in 1:n_ckpts
                    for s in 1:stride
                        SC.step!(st, spec, dt; compute_energy=(s == stride))
                    end
                    H = SC.collect_step_observables(st, spec).extended_hamiltonian
                    max_d = max(max_d, abs(H - H0))
                end
                push!(drifts, max_d)
            end
            order_12 = log2(drifts[1] / drifts[2])
            order_23 = log2(drifts[2] / drifts[3])
            @test drifts[1] > drifts[2] > drifts[3] > 0.0
            @test order_12 > 3.7
            @test order_23 > 3.8
        end

        @testset "2B. :lammps vs :gromacs small-dt parity and refinement convergence" begin
            function run_nhc_prop(prop::Symbol, dt::Float64, substeps::Int)
                st, _ = _build_scaled_lj_state(Float64, FX.UNIT_REDUCED; n_side=4, spacing_red=1.35,
                                               dt_red=dt, nonbonded=:wca, backend=:ell, seed=2202)
                spec = SC.nosehooverchain(st; temperature=1.0, tau=0.12, chain_length=3,
                                          substeps=substeps, propagator=prop)
                nsteps = round(Int, 0.08 / dt)
                for _ in 1:nsteps
                    SC.step!(st, spec, st.dt; compute_energy=false)
                end
                obs = SC.collect_step_observables(st, spec)
                return (rx=Array(st.rx), vx=Array(st.vx),
                        xi=Array(spec.workspace.xi), eta=Array(spec.workspace.eta),
                        H=obs.extended_hamiltonian)
            end

            g_ref = run_nhc_prop(:gromacs, 0.001, 4)
            l_lo  = run_nhc_prop(:lammps,  0.001, 4)
            l_hi  = run_nhc_prop(:lammps,  0.001, 16)
            dxi_lo = maximum(abs, g_ref.xi .- l_lo.xi)
            dxi_hi = maximum(abs, g_ref.xi .- l_hi.xi)
            @test dxi_hi < dxi_lo
            @test dxi_hi < 2e-5
            @test maximum(abs, g_ref.eta .- l_hi.eta) < 2e-5
            @test maximum(abs, g_ref.rx .- l_hi.rx) < 2e-5
            @test isapprox(g_ref.H, l_hi.H; rtol=1e-7)
        end

        @testset "2C. Extended Hamiltonian H_nhc conservation in Float32 & Float64" begin
            for (T, rel_lim) in ((Float64, 2e-5), (Float32, 3e-4))
                st, _ = _build_scaled_lj_state(T, FX.UNIT_REDUCED; n_side=5, spacing_red=1.35,
                                               dt_red=0.001, nonbonded=:wca, backend=:ell, seed=2203)
                spec = SC.nosehooverchain(st; temperature=T(1.0), tau=T(0.15),
                                          chain_length=5, substeps=5, propagator=:gromacs)
                for _ in 1:10
                    SC.step!(st, spec, st.dt; compute_energy=false)
                end
                H0 = SC.collect_step_observables(st, spec).extended_hamiltonian
                Hvals = Float64[H0]
                for _ in 1:15
                    SC.step_many!(st, spec, st.dt, 20; compute_energy=false)
                    push!(Hvals, SC.collect_step_observables(st, spec).extended_hamiltonian)
                end
                max_drift = maximum(abs.(Hvals .- H0)) / max(abs(H0), 1.0)
                @test all(isfinite, Hvals)
                @test max_drift < rel_lim
                if T === Float32
                    @test spec.workspace.xi_f64 isa CuArray{Float64,2}
                    @test Array(spec.workspace.xi) == Float32.(Array(spec.workspace.xi_f64))
                    @test Array(spec.workspace.eta) == Float32.(Array(spec.workspace.eta_f64))
                end
            end
        end

        @testset "2D. Multi-bath unequal DOFs (2 baths, distinct T, tau & M = 3, 5)" begin
            for M in (3, 5)
                st, _ = _build_scaled_lj_state(Float64, FX.UNIT_REDUCED; n_side=5, spacing_red=1.40,
                                               dt_red=0.002, nonbonded=:wca, backend=:ell, seed=2204 + M)
                N = length(st.rx) # 125
                g1 = F.Indices(collect(1:35))    # 105 DOF
                g2 = F.Indices(collect(36:N))    # 270 DOF
                T1, T2 = 0.6, 1.8
                tau1, tau2 = 0.15, 0.25
                spec = SC.nosehooverchain(st; temperatures=[T1, T2], taus=[tau1, tau2],
                                          chain_length=M, substeps=5, propagator=:gromacs)
                F.assign_nhc_baths!(spec, st, g1 => 1, g2 => 2)
                @test Array(spec.workspace.dof_per_bath) == [105.0, 270.0]
                @test SC.thermostatted_dof(st, spec) == 375
                @test size(spec.params.chain_masses) == (M, 2)
                @test isapprox(spec.params.chain_masses[1, 1], 105.0 * T1 * tau1^2; rtol=1e-14)
                @test isapprox(spec.params.chain_masses[1, 2], 270.0 * T2 * tau2^2; rtol=1e-14)

                SC.step!(st, spec, st.dt; compute_energy=true)
                H0 = SC.collect_step_observables(st, spec).extended_hamiltonian
                T1_hist = Float64[]; T2_hist = Float64[]
                for k in 1:25
                    SC.step_many!(st, spec, st.dt, 20; compute_energy=false)
                    if k >= 10
                        vx = Array(st.vx); vy = Array(st.vy); vz = Array(st.vz)
                        K1 = 0.5 * sum(vx[i]^2 + vy[i]^2 + vz[i]^2 for i in 1:35)
                        K2 = 0.5 * sum(vx[i]^2 + vy[i]^2 + vz[i]^2 for i in 36:N)
                        push!(T1_hist, 2.0 * K1 / 105.0)
                        push!(T2_hist, 2.0 * K2 / 270.0)
                    end
                end
                H1 = SC.collect_step_observables(st, spec).extended_hamiltonian
                @test isfinite(H1) && abs(H1 - H0) / max(abs(H0), 1.0) < 5e-4
                @test mean(T2_hist) > mean(T1_hist) + 0.5
                @test abs(mean(T1_hist) - T1) < 0.35
                @test abs(mean(T2_hist) - T2) < 0.45
            end
        end

        @testset "2E. NHC + RigidWater + ConstraintClusters + NPT (DeviceCRescale & MonteCarloBarostatSpec)" begin
            # 1. NVT NHC with RigidWater + ConstraintClusters (stars + general rings/chains) + ESP
            st_nvt, meta = FX.build_peptide_ligand_system(Float64; nw_side=4, spacing=0.46,
                                                          dt=0.001, list_intervals=(20, 4), seed=2301)
            N = length(st_nvt.rx)
            nw = length(meta.waters)
            n_cc = st_nvt.constraint_clusters.workspace.n_constraints
            expected_dof = 3 * N - 3 * nw - n_cc
            @test st_nvt.constraint_clusters.workspace.general.n > 0
            @test st_nvt.constraint_clusters.workspace.stars.n > 0
            spec_nvt = SC.nosehooverchain(st_nvt; temperature=meta.kT, tau=0.1, chain_length=3, substeps=5)
            @test DE.engine_supported(st_nvt, spec_nvt)
            SC.step!(st_nvt, spec_nvt, st_nvt.dt; compute_energy=true)
            @test SC.kinetic_dof(st_nvt) == expected_dof
            @test Array(spec_nvt.workspace.dof_per_bath) == [Float64(expected_dof)]
            H0 = SC.collect_step_observables(st_nvt, spec_nvt).extended_hamiltonian
            SC.step_many!(st_nvt, spec_nvt, st_nvt.dt, 60; compute_energy=false)
            H1 = SC.collect_step_observables(st_nvt, spec_nvt).extended_hamiltonian
            @test isfinite(H1) && abs(H1 - H0) / max(abs(H0), 1.0) < 2e-3
            @test FX.max_water_err(st_nvt, meta.waters, meta.oh, meta.hh).rel < 1e-8
            @test FX.max_rattle_water_err(st_nvt, meta.waters, meta.oh, meta.hh) < 1e-8
            all_cc = vcat(meta.star_cons, meta.gen_cons)
            @test FX.max_bond_err(st_nvt, all_cc).rel < 1e-8
            @test FX.max_rattle_bond_err(st_nvt, all_cc) < 1e-8

            # 2. NPT NHC + DeviceCRescale
            st_cr, meta_cr = FX.build_peptide_ligand_system(Float64; nw_side=4, spacing=0.46,
                                                            dt=0.001, list_intervals=(20, 4), seed=2302)
            cr = SC.StochasticCellRescalingState(st_cr; pressure=1.0 * FX.BAR_GROMACS, kT=meta_cr.kT,
                                                 compressibility=FX.COMP_WATER_GM, tau=0.8, seed=0x2302)
            SC.attach_pressure_control!(st_cr, cr; interval=5)
            spec_cr = SC.nosehooverchain(st_cr; temperature=meta_cr.kT, tau=0.1, chain_length=3, substeps=5)
            @test DE.engine_supported(st_cr, spec_cr)
            V0_cr = SC.cell_volume(st_cr)
            SC.step_many!(st_cr, spec_cr, st_cr.dt, 50; compute_energy=false)
            DE.synchronize_state!(st_cr)
            @test cr.events == 10
            @test SC.cell_volume(st_cr) != V0_cr && isfinite(cr.last_pressure)
            @test all(isfinite, Array(st_cr.rx)) && all(isfinite, Array(st_cr.vx))
            @test FX.max_water_err(st_cr, meta_cr.waters, meta_cr.oh, meta_cr.hh).rel < 1e-8
            @test FX.max_bond_err(st_cr, vcat(meta_cr.star_cons, meta_cr.gen_cons)).rel < 1e-8

            # 3. NPT NHC + MonteCarloBarostatSpec (scale=:molecules)
            st_mc, meta_mc = FX.build_peptide_ligand_system(Float64; nw_side=4, spacing=0.46,
                                                            dt=0.001, list_intervals=(20, 4), seed=2303)
            mc = SC.MonteCarloBarostatSpec(st_mc; pressure=1.0 * FX.BAR_GROMACS, kT=meta_mc.kT,
                                           frequency=5, mode=:isotropic, scale=:molecules,
                                           max_dV_frac=0.005, seed=0x2303)
            SC.attach_pressure_control!(st_mc, mc)
            spec_mc = SC.nosehooverchain(st_mc; temperature=meta_mc.kT, tau=0.1, chain_length=3, substeps=5)
            @test DE.engine_supported(st_mc, spec_mc)
            SC.step_many!(st_mc, spec_mc, st_mc.dt, 50; compute_energy=false)
            DE.synchronize_state!(st_mc)
            @test mc.attempts == 10 && SC.cell_volume(st_mc) > 0.0
            @test all(isfinite, Array(st_mc.rx)) && all(isfinite, Array(st_mc.vx))
            @test FX.max_water_err(st_mc, meta_mc.waters, meta_mc.oh, meta_mc.hh).rel < 1e-8
            @test FX.max_bond_err(st_mc, vcat(meta_mc.star_cons, meta_mc.gen_cons)).rel < 1e-8
        end
    end
    end # nhc

    # ==========================================================================
    # PART 3: Unseen Nucleic-Acid / Polyelectrolyte Stress Test
    # ==========================================================================
    if _run_part("poly")
    @testset "3. Unseen Nucleic-Acid / Polyelectrolyte Stress Test (n_act=40, general.n>0, 4 fs HMR)" begin

        @testset "3A. High net negative charge (:background), n_act=40 LJ_LB_SHARED, general.n>0, 4 fs HMR BAOAB + scatter fusion" begin
            st32, meta = FX.build_polyelectrolyte_system(Float32; n_act_target=40, n_zero_types=8,
                                                         net_charge_mode=:background, nw_side=6,
                                                         spacing=0.48, rc=0.75, dt=0.004, hmr=true,
                                                         force_accumulation=:fixed64,
                                                         list_intervals=(20, 4), seed=4101)
            @test isapprox(meta.total_charge, -12.0; atol=1e-4)
            @test st32.constraint_clusters.workspace.general.n == 6
            @test st32.constraint_clusters.workspace.stars.n > 0

            # Single-frame LJ_LB_SHARED (n_act=40) Float32 :fixed64 vs Float64 parity
            st64, _ = FX.build_polyelectrolyte_system(Float64; n_act_target=40, n_zero_types=8,
                                                      net_charge_mode=:background, nw_side=6,
                                                      spacing=0.48, rc=0.75, dt=0.004, hmr=true,
                                                      list_intervals=(20, 4), seed=4101)
            SC.evaluate_configuration!(st32, SC.EvaluationRequest(forces=true, energy=true, virial=true))
            SC.evaluate_configuration!(st64, SC.EvaluationRequest(forces=true, energy=true, virial=true))
            eng_eval = st32.engine.run.cluster.eng
            @test eng_eval.n_act == Int32(40)
            @test eng_eval.ljk == CP.LJ_LB_SHARED && eng_eval.ljk_act == CP.LJ_LB_SHARED
            @test eng_eval.use_fixed64 && CP._slot_forces(eng_eval) isa CP.Fixed64ForceMatrix
            @test _relnorm(Float64.(Array(st32.fx)), Array(st64.fx)) < 1e-3
            @test isapprox(SC.total_potential_energy(st32), SC.total_potential_energy(st64); rtol=1e-3)

            # 4 fs HMR BAOAB dynamics exercising SMEM general constraints + fused inter-step BAOAB + scatter fusion
            # Run 200 steps so MeshTune (8*20 = 160 batch steps after initial step) settles and populates `st32.engine.batches`.
            spec = SC.baoab_fast(st32; gamma=1.0f0, temperature=Float32(meta.kT))
            SC.step_many!(st32, spec, st32.dt, 200; compute_energy=false)
            DE.synchronize_state!(st32)
            run = st32.engine.run
            eng = run.cluster.eng
            @test eng.n_act == Int32(40)
            @test eng.ljk == CP.LJ_LB_SHARED && eng.ljk_act == CP.LJ_LB_SHARED
            @test Array(eng.list.counts)[CP.CL_ERR] == Int32(0)
            @test DE._baoab_interstep_fusable(run)
            @test DE._cluster_scatter_fuse_mode(run, run.cluster) > 0
            @test !isempty(st32.engine.batches)

            for fn in (:rx, :ry, :rz, :vx, :vy, :vz, :fx, :fy, :fz)
                @test all(isfinite, Array(getfield(st32, fn)))
            end
            werr = FX.max_water_err(st32, meta.waters, meta.oh, meta.hh)
            serr = FX.max_bond_err(st32, meta.star_cons)
            gerr = FX.max_bond_err(st32, meta.gen_cons)
            @test werr.oh < 1e-6 && werr.hh < 1e-6
            @test serr.abs < 1e-6 && gerr.abs < 1e-6
        end

        @testset "3B. Dynamic set_charges! cache invalidation on net-charged polyelectrolyte" begin
            st, meta = FX.build_polyelectrolyte_system(Float64; n_act_target=40, n_zero_types=8,
                                                       net_charge_mode=:background, nw_side=5,
                                                       spacing=0.50, rc=0.75, dt=0.002, hmr=true,
                                                       list_intervals=(20, 4), seed=4102)
            spec = SC.baoab(st; gamma=1.0, temperature=meta.kT)
            SC.step_many!(st, spec, st.dt, 10; compute_energy=false)
            DE.synchronize_state!(st)

            # Mutate charges mid-run: change total net charge from -12 e -> -16 e
            q_mut = copy(Array(st.charge))
            for idx in (1, 10, 20, 30)
                q_mut[idx] -= 1.0
            end
            SC.set_charges!(st, q_mut)
            SC.evaluate_configuration!(st, SC.EvaluationRequest(forces=true, energy=true, virial=true))
            E_mut = SC.total_potential_energy(st)
            Ees_mut = SC.electrostatic_energy(st).total
            fx_mut = Array(st.fx)
            Vg_mut = Array(st.virial_global)

            # Build fresh twin at the exact same coordinates/velocities directly with q_mut
            st_ref, _ = FX.build_polyelectrolyte_system(Float64; n_act_target=40, n_zero_types=8,
                                                        net_charge_mode=:background, nw_side=5,
                                                        spacing=0.50, rc=0.75, dt=0.002, hmr=true,
                                                        list_intervals=(20, 4), seed=4102)
            copyto!(st_ref.rx, Array(st.rx)); copyto!(st_ref.ry, Array(st.ry)); copyto!(st_ref.rz, Array(st.rz))
            copyto!(st_ref.vx, Array(st.vx)); copyto!(st_ref.vy, Array(st.vy)); copyto!(st_ref.vz, Array(st.vz))
            SC.set_charges!(st_ref, q_mut)
            st_ref.engine = nothing; st_ref.cluster = nothing
            SC.invalidate_forces!(st_ref)
            SC.evaluate_configuration!(st_ref, SC.EvaluationRequest(forces=true, energy=true, virial=true))

            @test isapprox(E_mut, SC.total_potential_energy(st_ref); rtol=1e-11)
            @test isapprox(Ees_mut, SC.electrostatic_energy(st_ref).total; rtol=1e-11)
            @test _relnorm(fx_mut, Array(st_ref.fx)) < 1e-11
            @test isapprox(Vg_mut, Array(st_ref.virial_global); rtol=1e-11)

            # Continue stepping cleanly after dynamic charge mutation
            SC.step_many!(st, spec, st.dt, 20; compute_energy=false)
            DE.synchronize_state!(st)
            @test all(isfinite, Array(st.rx)) && all(isfinite, Array(st.fx))
            @test FX.max_bond_err(st, meta.gen_cons).abs < 1e-9
        end

        @testset "3C. Explicit neutralizing counterions + 4 fs HMR BAOAB + NPT (DeviceCRescale & MonteCarloBarostatSpec)" begin
            for baro_kind in (:crescale, :mc)
                st, meta = FX.build_polyelectrolyte_system(Float32; n_act_target=40, n_zero_types=8,
                                                           net_charge_mode=:counterions, nw_side=6,
                                                           spacing=0.48, rc=0.75, dt=0.004, hmr=true,
                                                           force_accumulation=:fixed64,
                                                           list_intervals=(20, 4), seed=4200 + (baro_kind === :mc ? 1 : 0))
                @test abs(meta.total_charge) < 1e-10
                @test length(meta.ion_indices) == 12
                @test st.constraint_clusters.workspace.general.n == 6

                V0 = SC.cell_volume(st)
                if baro_kind === :crescale
                    ctrl = SC.StochasticCellRescalingState(st; pressure=1.0 * FX.BAR_GROMACS, kT=meta.kT,
                                                           compressibility=FX.COMP_WATER_GM, tau=1.0, seed=0x4201)
                    SC.attach_pressure_control!(st, ctrl; interval=10)
                else
                    ctrl = SC.MonteCarloBarostatSpec(st; pressure=1.0 * FX.BAR_GROMACS, kT=meta.kT,
                                                     frequency=10, mode=:isotropic, scale=:molecules,
                                                     max_dV_frac=0.004, seed=0x4202)
                    SC.attach_pressure_control!(st, ctrl)
                end

                spec = SC.baoab_fast(st; gamma=1.0f0, temperature=Float32(meta.kT))
                @test DE.engine_supported(st, spec)
                SC.step_many!(st, spec, st.dt, 80; compute_energy=false)
                DE.synchronize_state!(st)

                eng = st.engine.run.cluster.eng
                @test eng.n_act == Int32(40)
                @test eng.ljk_act == CP.LJ_LB_SHARED
                @test Array(eng.list.counts)[CP.CL_ERR] == Int32(0)
                if baro_kind === :crescale
                    @test ctrl.events == 8 && SC.cell_volume(st) != V0 && isfinite(ctrl.last_pressure)
                else
                    @test ctrl.attempts == 8 && SC.cell_volume(st) > 0.0
                end
                for fn in (:rx, :ry, :rz, :vx, :vy, :vz, :fx, :fy, :fz)
                    @test all(isfinite, Array(getfield(st, fn)))
                end
                werr = FX.max_water_err(st, meta.waters, meta.oh, meta.hh)
                serr = FX.max_bond_err(st, meta.star_cons)
                gerr = FX.max_bond_err(st, meta.gen_cons)
                @test werr.oh < 1e-6 && werr.hh < 1e-6
                @test serr.abs < 1e-6 && gerr.abs < 1e-6
            end
        end
    end
    end # poly

    # ==========================================================================
    # PART 4: Anisotropic Slab / Membrane NPT & Severe Compression
    # ==========================================================================
    if _run_part("slab") || _run_part("slab_a") || _run_part("slab_b")
    @testset "4. Anisotropic 1:1:3 Slab NPT, Surface Tension & Severe < 0.65x Compression" begin

        if _run_part("slab") || _run_part("slab_a")
        @testset "4A. 1:1:3 Slab MonteCarloBarostat (:semiisotropic & :z, scale=:molecules), PressureObservable & BoxObservable" begin
            allp = Group(:all, AllSelection())

            # 1. Semi-isotropic NPT on 1:1:3 molecular dimer slab
            sys_s, meta_s = FX.build_slab_system(n_xy=5, n_z_slab=4, L_xy=7.0, L_z=21.0,
                                                 molecular=true, with_charges=false, kT=0.8, seed=5101)
            @test isapprox(meta_s.box[3] / meta_s.box[1], 3.0; rtol=1e-12)
            p_obs = PressureObservable(name=:press)
            b_obs = BoxObservable(name=:box)
            p_fields = [:pressure, :volume, :density, :box, :pressure_tensor, :virial_tensor, :surface_tension]
            mem = InMemoryWriter(every=10, observables=[p_obs => p_fields, b_obs => [:volume, :density, :box, :Lx, :Ly, :Lz]])
            mc_semi = MonteCarloBarostat(pressure=(0.05, 0.25), kT=0.8, interval=5,
                                         log_volume_step=0.008, mode=:semiisotropic,
                                         scale=:molecules, tune=false, seed=5101)
            sim_s = Simulation(
                sys_s;
                groups=Groups(allp),
                observables=[p_obs, b_obs],
                writers=[mem],
                precision=Float64,
                seed=51,
                integrator=Integrator(
                    dt=0.002,
                    scheme=BAOABFast(),
                    forces=[
                        LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.2, pairs=:neighborlist,
                                     neighborlist=ClusterPairList(buffer=0.25, list_intervals=(20, 4))),
                        HarmonicBondForce(k=250.0, r0=meta_s.bond_r0),
                    ],
                    methods=[Langevin(allp; gamma=1.0, kT=0.8)],
                    barostat=mc_semi,
                ),
            )
            prepare!(sim_s)
            @test sim_s.metadata[:barostat_context].device_attached
            run!(sim_s, Stage(:slab_semiiso, steps=100; progress=false))
            ds = barostat_diagnostics(sim_s)
            st_s = state(sim_s)
            @test ds.mode === :semiisotropic && ds.scale === :molecules
            @test ds.attempts == 20 && ds.attempts_xy > 0 && ds.attempts_z > 0
            @test isapprox(Float64(st_s.box3[1]), Float64(st_s.box3[2]); rtol=1e-12)
            @test all(isfinite, Array(st_s.rx)) && all(isfinite, Array(st_s.vx))

            rec = recorded_data(mem)
            @test length(rec.press.surface_tension) == 10
            for k in eachindex(rec.press.surface_tension)
                pt = rec.press.pressure_tensor[k]
                bx = rec.press.box[k]
                st_expected = 0.5 * bx.Lz * (pt.Pzz - 0.5 * (pt.Pxx + pt.Pyy))
                @test isfinite(rec.press.surface_tension[k])
                @test isapprox(rec.press.surface_tension[k], st_expected; rtol=1e-12, atol=1e-12)
                @test isapprox(rec.box.volume[k], rec.press.volume[k]; rtol=1e-12)
                @test isapprox(rec.box.Lz[k], bx.Lz; rtol=1e-12)
            end
            ps_end = WF.sample_observable(sim_s, p_obs; fields=p_fields)
            bs_end = WF.sample_observable(sim_s, b_obs; fields=[:volume, :density, :Lx, :Ly, :Lz])
            @test isapprox(ps_end.surface_tension,
                           0.5 * ps_end.box.Lz * (ps_end.pressure_tensor.Pzz - 0.5 * (ps_end.pressure_tensor.Pxx + ps_end.pressure_tensor.Pyy));
                           rtol=1e-12, atol=1e-12)
            @test bs_end.Lx == Float64(st_s.box3[1]) && bs_end.Lz == Float64(st_s.box3[3])

            # 2. z-only NPT on 1:1:3 molecular dimer slab
            sys_z, meta_z = FX.build_slab_system(n_xy=5, n_z_slab=4, L_xy=7.0, L_z=21.0,
                                                 molecular=true, with_charges=false, kT=0.8, seed=5102)
            mc_z = MonteCarloBarostat(pressure=0.25, kT=0.8, interval=5,
                                      log_volume_step=0.012, mode=:z,
                                      scale=:molecules, tune=false, seed=5102)
            sim_z = Simulation(
                sys_z;
                groups=Groups(allp),
                observables=[p_obs, b_obs],
                precision=Float64,
                seed=52,
                integrator=Integrator(
                    dt=0.002,
                    scheme=BAOABFast(),
                    forces=[
                        LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.2, pairs=:neighborlist,
                                     neighborlist=ClusterPairList(buffer=0.25, list_intervals=(20, 4))),
                        HarmonicBondForce(k=250.0, r0=meta_z.bond_r0),
                    ],
                    methods=[Langevin(allp; gamma=1.0, kT=0.8)],
                    barostat=mc_z,
                ),
            )
            prepare!(sim_z)
            @test sim_z.metadata[:barostat_context].device_attached
            run!(sim_z, Stage(:slab_z, steps=80; progress=false))
            dz = barostat_diagnostics(sim_z)
            st_z = state(sim_z)
            @test dz.mode === :z && dz.scale === :molecules
            @test dz.attempts == 16 && dz.acceptance > 0.0 && dz.accepts_z > 0
            @test isapprox(Float64(st_z.box3[1]), meta_z.box[1]; atol=1e-12)
            @test isapprox(Float64(st_z.box3[2]), meta_z.box[2]; atol=1e-12)
            @test Float64(st_z.box3[3]) != meta_z.box[3]
            pz = WF.sample_observable(sim_z, p_obs; fields=p_fields)
            @test isapprox(pz.surface_tension,
                           0.5 * pz.box.Lz * (pz.pressure_tensor.Pzz - 0.5 * (pz.pressure_tensor.Pxx + pz.pressure_tensor.Pyy));
                           rtol=1e-12, atol=1e-12)
        end
        end # slab_a

        if _run_part("slab") || _run_part("slab_b")
        @testset "4B. Severe < 0.65x Box Compression: Automatic Grid-Margin Re-Centering & Clean Recovery" begin
            allp = Group(:all, AllSelection())

            # 1. Severe mode=:z compression (< 0.65 * Lz0) on charged 1:1:3 dimer slab with ESP
            sys_c, meta_c = FX.build_slab_system(n_xy=4, n_z_slab=3, L_xy=7.5, L_z=22.5,
                                                 slab_z_span=6.0, molecular=true,
                                                 with_charges=true, kT=0.8, seed=5201)
            mc_comp = MonteCarloBarostat(pressure=3.0, kT=0.8, interval=2,
                                         log_volume_step=0.07, mode=:z,
                                         scale=:molecules, tune=false, seed=5201)
            sim_c = Simulation(
                sys_c;
                groups=Groups(allp),
                observables=[PressureObservable(name=:press), BoxObservable(name=:box)],
                precision=Float64,
                seed=53,
                integrator=Integrator(
                    dt=0.002,
                    scheme=BAOABFast(),
                    forces=[
                        LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.0, pairs=:neighborlist,
                                     neighborlist=ClusterPairList(buffer=0.25, list_intervals=(20, 4))),
                        ESP(coulomb_prefactor=1.0, real_cutoff=2.0, tolerance=5e-4, continuity=:c2,
                            mesh=(16, 16, 48)),
                        HarmonicBondForce(k=250.0, r0=meta_c.bond_r0),
                    ],
                    methods=[Langevin(allp; gamma=1.0, kT=0.8)],
                    barostat=mc_comp,
                ),
            )
            prepare!(sim_c)
            st_c = state(sim_c)
            Lz0 = Float64(st_c.box3[3])
            for blk in 1:8
                run!(sim_c, Stage(Symbol("comp_", blk), steps=20; progress=false))
                Float64(st_c.box3[3]) < 0.65 * Lz0 && break
            end
            @test Float64(st_c.box3[3]) < 0.65 * Lz0
            @test isapprox(Float64(st_c.box3[1]), meta_c.box[1]; atol=1e-12)
            # Run 20 recovery steps after crossing < 0.65x compression
            run!(sim_c, Stage(:post_comp, steps=20; progress=false))
            @test all(isfinite, Array(st_c.rx)) && all(isfinite, Array(st_c.fx))
            pc_fin = WF.sample_observable(sim_c, sim_c.observables[1]; fields=[:pressure, :surface_tension])
            @test isfinite(pc_fin.pressure) && isfinite(pc_fin.surface_tension)

            # 2. Severe isotropic DeviceCRescale compression (< 0.65 * L0) + exact CPU force/energy parity
            st_cr, meta_cr = _build_scaled_lj_state(Float64, FX.UNIT_REDUCED; n_side=4, spacing_red=3.75,
                                                    rc_red=2.0, skin_red=0.25, dt_red=0.002,
                                                    kT_red=1.0, backend=:cluster, seed=5202)
            L0 = Float64(st_cr.box3[1])   # 15.0 -> 0.65 * 15 = 9.75 >> 2 * 2.25 = 4.5
            cr = SC.StochasticCellRescalingState(st_cr; pressure=2.5, kT=1.0,
                                                 compressibility=0.45, tau=0.06, seed=0x5202)
            SC.attach_pressure_control!(st_cr, cr; interval=2)
            spec_cr = SC.baoab(st_cr; gamma=1.0, temperature=1.0)
            for _ in 1:180
                SC.step!(st_cr, spec_cr, st_cr.dt; compute_energy=false)
                DE.synchronize_state!(st_cr)
                Float64(st_cr.box3[1]) < 0.65 * L0 && break
            end
            DE.synchronize_state!(st_cr)
            @test Float64(st_cr.box3[1]) < 0.65 * L0
            @test st_cr.engine.recoveries >= 1
            # Clean continuation & exact CPU LJ oracle parity at severely compressed box
            for _ in 1:15
                SC.step!(st_cr, spec_cr, st_cr.dt; compute_energy=false)
            end
            SC.step!(st_cr, spec_cr, st_cr.dt; compute_energy=true)
            DE.synchronize_state!(st_cr)
            @test all(isfinite, Array(st_cr.rx)) && all(isfinite, Array(st_cr.fx))
            pos_fin = (Array(st_cr.rx), Array(st_cr.ry), Array(st_cr.rz))
            F_ref, E_ref, _ = FX.cpu_lj_oracle(pos_fin, Float64.(st_cr.box3), 1.0, 1.0, 2.0; shift=false)
            @test _relnorm(Array(st_cr.fx), F_ref[1]) < 1e-10
            @test _relnorm(Array(st_cr.fy), F_ref[2]) < 1e-10
            @test _relnorm(Array(st_cr.fz), F_ref[3]) < 1e-10
            @test isapprox(SC.total_potential_energy(st_cr), E_ref; rtol=1e-10)
        end
        end # slab_b
    end
    end # slab

    # ==========================================================================
    # PART 5: Native-Julia GPU MLIP, Custom Pairs, 2D Parity & GSD Round-Trips
    # ==========================================================================
    if _run_part("mlip_2d") || _run_part("mlip_2d_a") || _run_part("mlip_2d_b") || _run_part("mlip_2d_c")
    @testset "5. Native-Julia GPU MLIP, Custom Pairs, 2D Parity & GSD Round-Trips" begin

        if _run_part("mlip_2d") || _run_part("mlip_2d_a")
        @testset "5A. Native-Julia GPU MLIP via Workflow.ExternalPotentialForce (NVE, FIRE, DeviceCRescale, MC)" begin
            allp = Group(:all, AllSelection())
            # Near-equilibrium 125-particle liquid in L=4.8 with sigma=0.82, rcut=1.08 < WCA_RC_FACTOR (~1.122)
            # so Workflow.ExternalPotentialForce uses a full GPU cell-list with zero boilerplate!
            nx = 5; a = 0.96; L = nx * a; N = nx^3
            rng = MersenneTwister(6101)
            pts = SVector{3,Float64}[]
            for ix in 0:(nx - 1), iy in 0:(nx - 1), iz in 0:(nx - 1)
                push!(pts, SVector(
                    FX.mic(-0.5 * L + (ix + 0.5) * a + 0.04 * a * (rand(rng) - 0.5), L),
                    FX.mic(-0.5 * L + (iy + 0.5) * a + 0.04 * a * (rand(rng) - 0.5), L),
                    FX.mic(-0.5 * L + (iz + 0.5) * a + 0.04 * a * (rand(rng) - 0.5), L),
                ))
            end
            vraw = randn(rng, 3, N) .* 0.40
            for d in 1:3; vraw[d, :] .-= mean(vraw[d, :]); end
            vels = [SVector(vraw[1, i], vraw[2, i], vraw[3, i]) for i in 1:N]
            sys_ml = ParticleSystem(pts; velocities=vels, box=PeriodicBox((L, L, L)))

            # 1. Exact force, energy & virial parity + NVE conservation + ZERO host callbacks in step_many!
            mlip = NativeRadialMLIP(Float64; epsilon=1.0, sigma=0.82, rcut=1.08)
            sim_nve = Simulation(
                sys_ml;
                groups=Groups(allp),
                precision=Float64,
                seed=61,
                integrator=Integrator(
                    dt=0.001,
                    scheme=VelocityVerlet(),
                    forces=[ExternalPotentialForce(mlip)],
                    methods=[ConstantVolume(allp)],
                ),
            )
            prepare!(sim_nve)
            st_nve = state(sim_nve)
            @test st_nve.external_potential === mlip
            SC.evaluate_configuration!(st_nve, SC.EvaluationRequest(forces=true, energy=true, virial=true))
            mlip_fn = (i, j, r2) -> begin
                invr2 = 1.0 / r2; invr = sqrt(invr2); dist = r2 * invr
                s2 = (0.82^2) * invr2; s6 = s2^3; s12 = s6 * s6
                fr = 24.0 * (2.0 * s12 - s6) * invr2 - Float64(mlip.fshift) * invr
                u = 4.0 * (s12 - s6) - Float64(mlip.eshift) + (dist - 1.08) * Float64(mlip.fshift)
                (fr, u)
            end
            F_cpu, E_cpu, W_cpu = FX.cpu_pair_oracle(
                (Array(st_nve.rx), Array(st_nve.ry), Array(st_nve.rz)),
                Float64.(st_nve.box3), mlip_fn, 1.08)
            @test _relnorm(Array(st_nve.fx), F_cpu[1]) < 1e-11
            @test isapprox(SC.total_potential_energy(st_nve), E_cpu; rtol=1e-11)
            @test isapprox(SC.total_virial_trace(st_nve), sum(W_cpu[1:3]); rtol=1e-11)

            spec_nve = sim_nve.lowlevel_integrator
            SC.step!(st_nve, spec_nve, st_nve.dt; compute_energy=true)
            @test !(st_nve.engine.plain isa DE.SplitStep) && !DE._host_forces(st_nve.engine.run)
            E0 = SC.collect_step_observables(st_nve, spec_nve).Etot
            # Warm batch graph cache (K=40 and tail K=20) before asserting ZERO host callbacks during step_many!
            SC.step_many!(st_nve, spec_nve, st_nve.dt, 60; compute_energy=false)
            calls_before = mlip.calls[]
            SC.step_many!(st_nve, spec_nve, st_nve.dt, 140; compute_energy=false)
            @test mlip.calls[] == calls_before   # ZERO host callbacks during step_many!
            E1 = SC.collect_step_observables(st_nve, spec_nve).Etot
            @test abs(E1 - E0) / max(abs(E0), 1.0) < 1e-4

            # 2. FIRE minimization via Workflow minimize!
            res_fire = minimize!(sim_nve; method=FIRE(dt_initial=0.005, dt_max=0.05),
                                 force_tolerance=1e-5, max_displacement=0.04,
                                 max_iterations=25_000, max_evaluations=50_000)
            @test res_fire.converged && res_fire.final_energy < res_fire.initial_energy && res_fire.max_force <= 1e-5

            # 3. DeviceCRescale NPT via Workflow StochasticCellRescaling
            mlip_cr = NativeRadialMLIP(Float64; epsilon=1.0, sigma=0.82, rcut=1.08)
            cr = StochasticCellRescaling(pressure=0.5, kT=0.8, compressibility=0.1, tau=0.6, interval=5, seed=6102)
            sim_cr = Simulation(
                sys_ml;
                groups=Groups(allp),
                precision=Float64,
                seed=62,
                integrator=Integrator(
                    dt=0.001,
                    scheme=VelocityVerlet(),
                    forces=[ExternalPotentialForce(mlip_cr)],
                    methods=[ConstantVolume(allp; thermostat=CSVR(kT=0.8, tau=0.15))],
                    barostat=cr,
                ),
            )
            prepare!(sim_cr)
            @test sim_cr.metadata[:barostat_context].device_attached
            V0_cr = cell_volume(state(sim_cr))
            run!(sim_cr, Stage(:mlip_cr_warm, steps=20; progress=false))
            c0_cr = mlip_cr.calls[]
            run!(sim_cr, Stage(:mlip_cr, steps=40; progress=false))
            d_cr = barostat_diagnostics(sim_cr)
            @test d_cr.events == 12 && d_cr.volume != V0_cr && isfinite(d_cr.last_pressure)
            @test mlip_cr.calls[] == c0_cr
            @test all(isfinite, Array(state(sim_cr).rx))

            # 4. MonteCarloBarostatSpec NPT via Workflow MonteCarloBarostat
            mlip_mc = NativeRadialMLIP(Float64; epsilon=1.0, sigma=0.82, rcut=1.08)
            mc = MonteCarloBarostat(pressure=0.5, kT=0.8, interval=5, log_volume_step=0.015, seed=6103)
            sim_mc = Simulation(
                sys_ml;
                groups=Groups(allp),
                precision=Float64,
                seed=63,
                integrator=Integrator(
                    dt=0.001,
                    scheme=BAOAB(),
                    forces=[ExternalPotentialForce(mlip_mc)],
                    methods=[Langevin(allp; gamma=1.0, kT=0.8)],
                    barostat=mc,
                ),
            )
            prepare!(sim_mc)
            @test sim_mc.metadata[:barostat_context].device_attached
            V0_mc = cell_volume(state(sim_mc))
            run!(sim_mc, Stage(:mlip_mc, steps=60; progress=false))
            d_mc = barostat_diagnostics(sim_mc)
            @test d_mc.attempts == 12 && d_mc.acceptance > 0.0 && d_mc.volume != V0_mc
            @test all(isfinite, Array(state(sim_mc).rx))
        end

        @testset "5B. :additive GPU-capturable wall/trap + bonded + ESP + RigidWater + ConstraintClusters" begin
            st, meta = FX.build_peptide_ligand_system(Float64; nw_side=4, spacing=0.46,
                                                      dt=0.001, list_intervals=(20, 4), seed=6201)
            SC.evaluate_configuration!(st, SC.EvaluationRequest(forces=true, energy=true, virial=true))
            fx0 = Array(st.fx); fy0 = Array(st.fy); fz0 = Array(st.fz)
            E0 = SC.total_potential_energy(st)
            W0_nb = SC.virial_tensor(st; part=:nonbonded)

            trap = AdditiveHarmonicWall(Float64; k_trap=3.0, k_wall=20.0, z_margin=0.40)
            SC.attach_external_potential!(st, trap)
            SC.evaluate_configuration!(st, SC.EvaluationRequest(forces=true, energy=true, virial=true))
            Fext, Eext, Wext = _oracle_additive_wall(Array(st.rx), Array(st.ry), Array(st.rz), st.box3, trap)
            @test isapprox(SC.total_potential_energy(st), E0 + Eext; rtol=1e-11)
            @test _relnorm(Array(st.fx), fx0 .+ Fext[1]) < 1e-11
            @test _relnorm(Array(st.fy), fy0 .+ Fext[2]) < 1e-11
            @test _relnorm(Array(st.fz), fz0 .+ Fext[3]) < 1e-11
            # Nonbonded virial buffer (`st.virial_nonbonded`) receives the exact additive external virial
            # (total virial additionally shifts through constraint forces reacting to Fext).
            W1_nb = SC.virial_tensor(st; part=:nonbonded)
            @test isapprox(W1_nb.xx, W0_nb.xx + Wext[1]; rtol=1e-10, atol=1e-10)
            @test isapprox(W1_nb.zz, W0_nb.zz + Wext[3]; rtol=1e-10, atol=1e-10)

            spec = SC.baoab(st; gamma=1.0, temperature=meta.kT)
            @test DE.engine_supported(st, spec)
            # Warm engine, MeshTune (8*20 = 160 steps), and steady-state K=40 batch at phase pl=1
            # before asserting ZERO host callbacks on subsequent step_many! replay.
            SC.step!(st, spec, st.dt; compute_energy=false)
            SC.step_many!(st, spec, st.dt, 200; compute_energy=false)
            c0 = trap.calls[]
            SC.step_many!(st, spec, st.dt, 80; compute_energy=false)
            DE.synchronize_state!(st)
            @test trap.calls[] == c0   # captured on GPU: zero host callbacks during step_many!
            @test all(isfinite, Array(st.rx)) && all(isfinite, Array(st.fx))
            @test FX.max_water_err(st, meta.waters, meta.oh, meta.hh).rel < 1e-8
            @test FX.max_bond_err(st, vcat(meta.star_cons, meta.gen_cons)).rel < 1e-8
        end

        @testset "5C. Custom AbstractPairPotential: Morse & Yukawa in 2D and 3D with spatial_reorder=true" begin
            for D in (2, 3)
                T = Float64
                if D == 2
                    pos, vel, box = FX.build_fluid_2d_coords(nx=8, ny=8, spacing=1.80, kT=2.2, seed=6301)
                    N = 64
                    rc = 1.8
                else
                    st_tmp, meta_tmp = _build_scaled_lj_state(T, FX.UNIT_REDUCED; n_side=6, spacing_red=1.60,
                                                              kT_red=0.8, backend=:ell, seed=6302)
                    pos = meta_tmp.pos
                    vel = (Array(st_tmp.vx), Array(st_tmp.vy), Array(st_tmp.vz))
                    box = meta_tmp.box   # L = 9.6 > 3*(rc+skin) so cell list + spatial_reorder=true is active!
                    N = 216
                    rc = 2.5
                end
                nsteps_reord = D == 2 ? 220 : 110

                # 1. MorsePotential (2D & 3D, spatial_reorder=true)
                morse = SC.MorsePotential(D0=1.1, alpha=4.2, r0=1.1, rcut=rc, shift=true, T=T)
                function mk_custom_state(pot, reorder::Bool)
                    st = SC.build_simulation(;
                        N=N, box=box, pair_potential=pot, skin=0.25, cap=Int32(128),
                        temperature=0.0, dt=0.002, precision=:f64,
                        spatial_reorder=reorder, reorder_interval=2,
                    )
                    copyto!(st.rx, pos[1]); copyto!(st.ry, pos[2]); D == 3 && copyto!(st.rz, pos[3])
                    copyto!(st.vx, vel[1]); copyto!(st.vy, vel[2]); D == 3 && copyto!(st.vz, vel[3])
                    SC.invalidate_forces!(st)
                    return st
                end

                st_ms = mk_custom_state(morse, true)
                st_mf = mk_custom_state(morse, false)
                SC.evaluate_configuration!(st_ms, SC.EvaluationRequest(forces=true, energy=true, virial=true))
                xc = exp(-4.2 * (rc - 1.1)); esh_m = 1.1 * xc * (xc - 2.0)
                morse_fn = (i, j, r2) -> begin
                    r = sqrt(r2); x = exp(-4.2 * (r - 1.1))
                    (2.0 * 4.2 * 1.1 * x * (x - 1.0) / r, 1.1 * x * (x - 2.0) - esh_m)
                end
                Fm, Em, Wm = FX.cpu_pair_oracle(pos, box, morse_fn, rc)
                @test isapprox(SC.total_potential_energy(st_ms), Em; rtol=1e-11)
                @test _relnorm(FX.unpermuted(st_ms, st_ms.fx), Fm[1]) < 1e-11
                @test isapprox(SC.total_virial_trace(st_ms), sum(Wm[1:D]); rtol=1e-11)

                sp_ms = SC.nve(st_ms); sp_mf = SC.nve(st_mf)
                for step_i in 1:nsteps_reord
                    ce = (step_i == nsteps_reord)
                    SC.step!(st_ms, sp_ms, st_ms.dt; compute_energy=ce)
                    SC.step!(st_mf, sp_mf, st_mf.dt; compute_energy=ce)
                end
                DE.synchronize_state!(st_ms); DE.synchronize_state!(st_mf)
                @test DE.ordering_status(st_ms.engine.run).count >= 1
                @test maximum(abs, FX.unpermuted(st_ms, st_ms.rx) .- Array(st_mf.rx)) < 1e-8
                @test isapprox(SC.total_potential_energy(st_ms), SC.total_potential_energy(st_mf); rtol=1e-9)

                # 2. YukawaPotential with per-particle charges (2D & 3D, spatial_reorder=true)
                q_orig = [0.35 + 0.75 * (i / N) for i in 1:N]
                yuk_s = SC.YukawaPotential(A=1.4, kappa=1.1, rcut=rc, charges=copy(q_orig), shift=true, T=T)
                yuk_f = SC.YukawaPotential(A=1.4, kappa=1.1, rcut=rc, charges=copy(q_orig), shift=true, T=T)
                st_ys = mk_custom_state(yuk_s, true)
                st_yf = mk_custom_state(yuk_f, false)
                SC.evaluate_configuration!(st_ys, SC.EvaluationRequest(forces=true, energy=true, virial=true))
                ush_y = exp(-1.1 * rc) / rc
                yuk_fn = (i, j, r2) -> begin
                    r = sqrt(r2); e = exp(-1.1 * r); c = 1.4 * q_orig[i] * q_orig[j]
                    (c * e * (1.0 + 1.1 * r) / (r * r2), c * (e / r - ush_y))
                end
                Fy, Ey, Wy = FX.cpu_pair_oracle(pos, box, yuk_fn, rc)
                @test isapprox(SC.total_potential_energy(st_ys), Ey; rtol=1e-11)
                @test _relnorm(FX.unpermuted(st_ys, st_ys.fx), Fy[1]) < 1e-11
                @test isapprox(SC.total_virial_trace(st_ys), sum(Wy[1:D]); rtol=1e-11)

                sp_ys = SC.nve(st_ys); sp_yf = SC.nve(st_yf)
                for step_i in 1:nsteps_reord
                    ce = (step_i == nsteps_reord)
                    SC.step!(st_ys, sp_ys, st_ys.dt; compute_energy=ce)
                    SC.step!(st_yf, sp_yf, st_yf.dt; compute_energy=ce)
                end
                DE.synchronize_state!(st_ys); DE.synchronize_state!(st_yf)
                @test DE.ordering_status(st_ys.engine.run).count >= 1
                @test FX.unpermuted(st_ys, yuk_s.charges) == q_orig
                @test maximum(abs, FX.unpermuted(st_ys, st_ys.rx) .- Array(st_yf.rx)) < 1e-8
                @test isapprox(SC.total_potential_energy(st_ys), SC.total_potential_energy(st_yf); rtol=1e-9)
            end
        end
        end

        if _run_part("mlip_2d") || _run_part("mlip_2d_b")
        @testset "5D. 2D Comprehensive Parity (NHC, CSVR, BAOAB, Brownian, AOUP, FIRE, Freeze, Unwrap)" begin
            # 1. 2D NHC
            st_nhc, _ = FX.build_fluid_2d_state(Float64; nx=8, ny=8, dt=0.001, seed=6401)
            sp_nhc = SC.nosehooverchain(st_nhc; temperature=1.0, tau=0.15, chain_length=3, substeps=5)
            SC.step!(st_nhc, sp_nhc, st_nhc.dt; compute_energy=true)
            @test Array(sp_nhc.workspace.dof_per_bath) == [128.0]
            H0 = SC.collect_step_observables(st_nhc, sp_nhc).extended_hamiltonian
            SC.step_many!(st_nhc, sp_nhc, st_nhc.dt, 100; compute_energy=false)
            H1 = SC.collect_step_observables(st_nhc, sp_nhc).extended_hamiltonian
            @test isfinite(H1) && abs(H1 - H0) / max(abs(H0), 1.0) < 2e-4

            # 2. 2D CSVR
            st_cs, _ = FX.build_fluid_2d_state(Float64; nx=8, ny=8, kT=3.0, dt=0.002, seed=6402)
            sp_cs = SC.csvr(st_cs; temperature=1.0, tau=0.1)
            SC.step_many!(st_cs, sp_cs, st_cs.dt, 150; compute_energy=false)
            obs_cs = SC.collect_step_observables(st_cs, sp_cs)
            @test Array(sp_cs.workspace.dof_per_bath) == [128.0]
            @test abs(2.0 * obs_cs.Ekin_total / 128.0 - 1.0) < 0.4

            # 3. 2D BAOAB
            st_b, _ = FX.build_fluid_2d_state(Float64; nx=8, ny=8, kT=1.0, dt=0.002, seed=6403)
            sp_b = SC.baoab(st_b; gamma=2.0, temperature=1.0)
            SC.step_many!(st_b, sp_b, st_b.dt, 100; compute_energy=false)
            @test all(isfinite, Array(st_b.rx)) && all(isfinite, Array(st_b.vx))
            @test 0.4 < 2.0 * SC.collect_step_observables(st_b, sp_b).Ekin_total / 128.0 < 1.8

            # 4. 2D Brownian (Euler-Heun & Euler-Maruyama)
            for mk_bd in (st -> SC.eulerheun(st; gamma=5.0, temperature=1.0),
                          st -> SC.eulermaruyama(st; gamma=5.0, temperature=1.0))
                st_bd, _ = FX.build_fluid_2d_state(Float64; nx=6, ny=6, dt=0.001, unwrap=true, seed=6404)
                x0 = copy(Array(st_bd.rx_unwrap))
                sp_bd = mk_bd(st_bd)
                SC.step_many!(st_bd, sp_bd, st_bd.dt, 50; compute_energy=false)
                DE.synchronize_state!(st_bd)
                @test all(isfinite, Array(st_bd.rx)) && mean((Array(st_bd.rx_unwrap) .- x0).^2) > 1e-5
            end

            # 5. 2D AOUP (Workflow ActiveOrnsteinUhlenbeck with multi-mode OUSpectrum)
            sys_aoup, _ = FX.build_fluid_2d_system(nx=6, ny=6, species=1, kT=0.5, seed=6405)
            allp = Group(:all, AllSelection())
            sim_aoup = Simulation(
                sys_aoup;
                groups=Groups(allp),
                precision=Float64,
                seed=64,
                integrator=Integrator(
                    dt=0.002,
                    scheme=VelocityVerlet(),
                    forces=[WCA(epsilon=1.0, sigma=1.0, pairs=:neighborlist,
                                neighborlist=CellList(buffer=0.3, capacity=64))],
                    methods=[ActiveOrnsteinUhlenbeck(allp; gamma=2.0,
                                                     spectrum=OUSpectrum([0.05, 0.2], [0.8, 0.4]))],
                ),
            )
            prepare!(sim_aoup)
            @test sim_aoup.lowlevel_integrator.params.ou !== nothing
            x0_a = copy(Array(state(sim_aoup).rx))
            run!(sim_aoup, Stage(:aoup2d, steps=60; progress=false))
            @test all(isfinite, Array(state(sim_aoup).rx)) && Array(state(sim_aoup).rx) != x0_a

            # 6. 2D FIRE minimization
            st_fire, _ = FX.build_fluid_2d_state(Float64; nx=6, ny=6, spacing=1.10, nonbonded=:lj, seed=6406)
            res2d = SC.minimize!(st_fire; method=SC.FIRE(dt_initial=0.005, dt_max=0.05),
                                 force_tolerance=1e-5, max_displacement=0.05,
                                 max_iterations=15_000, max_evaluations=30_000)
            @test res2d.converged && res2d.final_energy < res2d.initial_energy && res2d.max_force <= 1e-5

            # 7. 2D Freeze (:hold and :spring)
            st_fh, _ = FX.build_fluid_2d_state(Float64; nx=6, ny=6, dt=0.002, seed=6407)
            F.freeze_particles!(st_fh; filter=F.Indices(collect(1:6)), mode=:hold)
            rx0_f = copy(Array(st_fh.rx)); ry0_f = copy(Array(st_fh.ry))
            SC.step_many!(st_fh, SC.baoab(st_fh; gamma=1.0, temperature=1.0), st_fh.dt, 40; compute_energy=false)
            DE.synchronize_state!(st_fh)
            @test Array(st_fh.rx)[1:6] == rx0_f[1:6] && Array(st_fh.ry)[1:6] == ry0_f[1:6]
            @test all(iszero, Array(st_fh.vx)[1:6]) && all(iszero, Array(st_fh.vy)[1:6])
            @test maximum(abs, Array(st_fh.rx)[7:end] .- rx0_f[7:end]) > 1e-3

            st_fs, _ = FX.build_fluid_2d_state(Float64; nx=6, ny=6, dt=0.002, seed=6408)
            F.freeze_particles!(st_fs; filter=F.Indices(collect(1:6)), mode=:spring, k=50.0)
            rx0_s = copy(Array(st_fs.rx))
            SC.step_many!(st_fs, SC.nve(st_fs), st_fs.dt, 40; compute_energy=false)
            DE.synchronize_state!(st_fs)
            @test all(isfinite, Array(st_fs.rx))
            @test maximum(abs, Array(st_fs.rx)[1:6] .- rx0_s[1:6]) < 0.35

            # 8. 2D Unwrap across multiple periodic boundary crossings
            st_uw, meta_uw = FX.build_fluid_2d_state(Float64; nx=6, ny=6, spacing=1.5,
                                                     nonbonded=:none, dt=0.05, unwrap=true, seed=6409)
            copyto!(st_uw.vx, fill(6.0, 36)); copyto!(st_uw.vy, fill(-4.0, 36))
            rxu0 = copy(Array(st_uw.rx_unwrap)); ryu0 = copy(Array(st_uw.ry_unwrap))
            SC.step_many!(st_uw, SC.nve(st_uw), st_uw.dt, 60; compute_energy=false)   # dx = 18.0 = 2 * Lx!
            DE.synchronize_state!(st_uw)
            Lx2, Ly2 = meta_uw.box
            rxu1 = Array(st_uw.rx_unwrap); ryu1 = Array(st_uw.ry_unwrap)
            rxw1 = Array(st_uw.rx);        ryw1 = Array(st_uw.ry)
            @test all(i -> isapprox(rxu1[i] - rxu0[i], 18.0; atol=1e-10), 1:36)
            @test all(i -> isapprox(ryu1[i] - ryu0[i], -12.0; atol=1e-10), 1:36)
            @test maximum(i -> abs(FX.mic(rxu1[i] - rxw1[i], Lx2)), 1:36) < 1e-11
            @test maximum(i -> abs(FX.mic(ryu1[i] - ryw1[i], Ly2)), 1:36) < 1e-11
        end
        end # mlip_2d_b

        if _run_part("mlip_2d") || _run_part("mlip_2d_c")
        @testset "5E. 2D & 3D GSDWriter -> read_gsd_frame! -> Exact Restart Parity" begin
            allp = Group(:all, AllSelection())
            for D in (2, 3), prec in (Float32, Float64)
                mktempdir() do tmp
                    gsd_path = joinpath(tmp, "restart_$(D)d_$(prec).gsd")
                    if D == 2
                        sys, _ = FX.build_fluid_2d_system(nx=6, ny=6, spacing=1.40, species=2, kT=0.7, seed=6501)
                        frc = [WCA(epsilon=1.0, sigma=1.0, pairs=:neighborlist,
                                   neighborlist=CellList(buffer=0.3, capacity=64))]
                    else
                        nx = 4; a = 1.45; L = nx * a; N = nx^3
                        rng = MersenneTwister(6502)
                        pts = [SVector(FX.mic(-0.5 * L + (ix + 0.5) * a + 0.04 * a * sin(1.1 * (ix + 4iy + 16iz)), L),
                                       FX.mic(-0.5 * L + (iy + 0.5) * a + 0.04 * a * cos(1.3 * (ix + 4iy + 16iz)), L),
                                       FX.mic(-0.5 * L + (iz + 0.5) * a + 0.04 * a * sin(1.7 * (ix + 4iy + 16iz)), L))
                               for ix in 0:(nx - 1) for iy in 0:(nx - 1) for iz in 0:(nx - 1)]
                        vraw = randn(rng, 3, N) .* 0.5
                        for d in 1:3; vraw[d, :] .-= mean(vraw[d, :]); end
                        vels = [SVector(vraw[1, i], vraw[2, i], vraw[3, i]) for i in 1:N]
                        tids = Int32[isodd(i) ? 1 : 2 for i in 1:N]
                        sys = ParticleSystem(pts; velocities=vels, box=PeriodicBox((L, L, L)),
                                             types=[:A, :B], typeids=tids, masses=Dict(:A => 1.0, :B => 1.5))
                        frc = [LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.2, pairs=:neighborlist,
                                            neighborlist=ClusterPairList(buffer=0.25, force_accumulation=(prec === Float32 ? :fixed64 : :auto)))]
                    end

                    gw = GSDWriter(gsd_path; every=15, write_start=false, write_unwrapped=true)
                    sim1 = Simulation(
                        sys;
                        groups=Groups(allp),
                        writers=[gw],
                        precision=prec,
                        seed=65,
                        integrator=Integrator(dt=0.002, scheme=VelocityVerlet(),
                                              forces=frc, methods=[ConstantVolume(allp)]),
                    )
                    # Stage 1 writes checkpoint at step 15
                    run!(sim1, Stage(:ckpt, steps=15; progress=false))
                    st1_ck = state(sim1)
                    DE.synchronize_state!(st1_ck)
                    ck_rxu = copy(Array(st1_ck.rx_unwrap))
                    # Stage 2 advances 20 deterministic NVE steps from checkpoint
                    run!(sim1, Stage(:cont, steps=20; progress=false))
                    st1 = state(sim1)
                    DE.synchronize_state!(st1)
                    SC.evaluate_configuration!(st1, SC.EvaluationRequest(forces=true, energy=true))
                    r1x = Array(st1.rx); r1y = Array(st1.ry); r1z = D == 3 ? Array(st1.rz) : nothing
                    v1x = Array(st1.vx); v1y = Array(st1.vy); v1z = D == 3 ? Array(st1.vz) : nothing
                    E1  = SC.total_potential_energy(st1) + SC.total_kinetic_energy(st1)

                    # Read checkpoint frame via read_gsd_frame! and restart fresh Simulation
                    frame = read_gsd_frame!(gsd_path; step=15)
                    @test frame.D == D && frame.N == length(sys) && frame.step == 15
                    @test haskey(frame.particle_properties, :position_unwrapped)
                    pu = frame.particle_properties[:position_unwrapped]
                    @test eltype(pu) === prec
                    @test maximum(abs, pu[:, 1] .- ck_rxu) < (prec === Float32 ? 1f-6 : 1e-12)
                    sys2 = ParticleSystem(frame)
                    sim2 = Simulation(
                        sys2;
                        groups=Groups(allp),
                        precision=prec,
                        seed=65,
                        integrator=Integrator(dt=0.002, scheme=VelocityVerlet(),
                                              forces=frc, methods=[ConstantVolume(allp)]),
                    )
                    run!(sim2, Stage(:restart_cont, steps=20; progress=false))
                    st2 = state(sim2)
                    DE.synchronize_state!(st2)
                    SC.evaluate_configuration!(st2, SC.EvaluationRequest(forces=true, energy=true))
                    E2 = SC.total_potential_energy(st2) + SC.total_kinetic_energy(st2)

                    @test st2.step == st1.step
                    # Standard HOOMD GSD v2 stores particles/position & velocity in Float32 (~1e-7 rounding for F64; exact for F32)
                    pos_tol = prec === Float32 ? 2e-5 : 2e-6
                    vel_tol = prec === Float32 ? 5e-5 : 2e-6
                    en_tol  = prec === Float32 ? 5e-5 : 2e-6
                    @test maximum(abs, Array(st2.rx) .- r1x) < pos_tol
                    @test maximum(abs, Array(st2.ry) .- r1y) < pos_tol
                    D == 3 && @test maximum(abs, Array(st2.rz) .- r1z) < pos_tol
                    @test maximum(abs, Array(st2.vx) .- v1x) < vel_tol
                    @test maximum(abs, Array(st2.vy) .- v1y) < vel_tol
                    D == 3 && @test maximum(abs, Array(st2.vz) .- v1z) < vel_tol
                    @test isapprox(E2, E1; rtol=en_tol)
                end
            end
        end
        end # mlip_2d_c
    end
    end # mlip_2d
end

end # module GeneralizationUnitsGPUChecks
