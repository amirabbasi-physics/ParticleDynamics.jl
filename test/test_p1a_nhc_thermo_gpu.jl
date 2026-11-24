module P1ANHCThermoGPUChecks

using Test
using CUDA
using Random
using Statistics
using LinearAlgebra
using ParticleDynamics

const SC  = ParticleDynamics.SimulationCore
const DE  = ParticleDynamics.DeviceEngine
const NL  = ParticleDynamics.NeighborLists
const Def = ParticleDynamics.Definitions
const F   = ParticleDynamics.Filters

CUDA.allowscalar(false)

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

function _build_lattice_3d(::Type{T}; nx::Int=5, a::Float64=1.35, dt::Float64=0.002,
                           nonbonded::Symbol=:wca, epsilon::Float64=1.0,
                           sigma::Float64=1.0, cutoff::Float64=2.5,
                           mass::Float64=1.0, reorder::Bool=false,
                           seed::Int=42) where {T<:AbstractFloat}
    rng = MersenneTwister(seed)
    N = nx^3
    L = nx * a
    rx = Vector{T}(undef, N); ry = Vector{T}(undef, N); rz = Vector{T}(undef, N)
    idx = 0
    for ix in 0:(nx - 1), iy in 0:(nx - 1), iz in 0:(nx - 1)
        idx += 1
        rx[idx] = T((ix + 0.5) * a - 0.5 * L + 0.03 * a * sin(idx * 0.7))
        ry[idx] = T((iy + 0.5) * a - 0.5 * L + 0.03 * a * cos(idx * 1.1))
        rz[idx] = T((iz + 0.5) * a - 0.5 * L + 0.03 * a * sin(idx * 1.3))
    end
    vx = T.(randn(rng, N) .* 0.8)
    vy = T.(randn(rng, N) .* 0.8)
    vz = T.(randn(rng, N) .* 0.8)
    vx .-= mean(vx); vy .-= mean(vy); vz .-= mean(vz)
    st = SC.build_simulation(;
        N=N, box=(T(L), T(L), T(L)),
        cutoff=T(nonbonded === :wca ? 2^(1/6) * sigma : cutoff),
        skin=T(0.35), cap=Int32(128), neigh_interval=5,
        nonbonded=nonbonded, epsilon=T(epsilon), sigma=T(sigma),
        mass=T(mass), temperature=T(0), dt=T(dt),
        precision=(T === Float64 ? :f64 : :f32),
        spatial_reorder=reorder, reorder_interval=10,
    )
    copyto!(st.rx, rx); copyto!(st.ry, ry); copyto!(st.rz, rz)
    copyto!(st.vx, vx); copyto!(st.vy, vy); copyto!(st.vz, vz)
    SC.invalidate_forces!(st)
    return st
end

function _build_rigid_water_box(::Type{T}; nw_side::Int=3, a::Float64=0.45,
                                dt::Float64=0.001) where {T<:AbstractFloat}
    oh = 0.1
    hh = 0.1632993161855452
    θ = 2.0 * asin(hh / (2.0 * oh))
    nw = nw_side^3
    N = 3 * nw
    L = nw_side * a
    rx = Vector{T}(undef, N); ry = Vector{T}(undef, N); rz = Vector{T}(undef, N)
    masses = Vector{T}(undef, N)
    triples = Vector{NTuple{3,Int}}(undef, nw)
    idx = 0
    w = 0
    for ix in 0:(nw_side - 1), iy in 0:(nw_side - 1), iz in 0:(nw_side - 1)
        w += 1
        cx = (ix + 0.5) * a - 0.5 * L
        cy = (iy + 0.5) * a - 0.5 * L
        cz = (iz + 0.5) * a - 0.5 * L
        o = idx + 1; h1 = idx + 2; h2 = idx + 3; idx += 3
        triples[w] = (o, h1, h2)
        rx[o] = T(cx); ry[o] = T(cy); rz[o] = T(cz)
        rx[h1] = T(cx + oh * cos(0.5 * θ)); ry[h1] = T(cy + oh * sin(0.5 * θ)); rz[h1] = T(cz)
        rx[h2] = T(cx + oh * cos(0.5 * θ)); ry[h2] = T(cy - oh * sin(0.5 * θ)); rz[h2] = T(cz)
        masses[o] = T(15.9994); masses[h1] = T(1.008); masses[h2] = T(1.008)
    end
    rng = MersenneTwister(1234)
    vx = T.(randn(rng, N) .* 0.5)
    vy = T.(randn(rng, N) .* 0.5)
    vz = T.(randn(rng, N) .* 0.5)
    st = SC.build_simulation(;
        N=N, box=(T(L), T(L), T(L)),
        cutoff=T(0.4), skin=T(0.05), cap=Int32(64), neigh_interval=5,
        nonbonded=:wca, epsilon=T(0.5), sigma=T(0.28),
        mass=masses, temperature=T(0), dt=T(dt),
        precision=(T === Float64 ? :f64 : :f32),
        spatial_reorder=false,
    )
    copyto!(st.rx, rx); copyto!(st.ry, ry); copyto!(st.rz, rz)
    copyto!(st.vx, vx); copyto!(st.vy, vy); copyto!(st.vz, vz)
    copyto!(st.typeid, repeat(Int32[1, 2, 2], nw))
    st.sigma_pair   = CuArray(T[0.28 0.0; 0.0 0.0])
    st.epsilon_pair = CuArray(T[0.5  0.0; 0.0 0.0])
    st.rcut_pair    = CuArray(T[0.28 * 2.0^(1 / 6) 0.0; 0.0 0.0])
    SC.attach_rigid_water!(st, triples; oh=oh, hh=hh)
    return st, triples, oh, hh
end

function _open01_f32_kernel!(out, words)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i <= length(words) && (@inbounds out[i] = DE._open01(Float32, words[i]))
    return nothing
end

function _open01_f64_kernel!(out, hi, lo)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i <= length(hi) && (@inbounds out[i] = DE._open01(Float64, hi[i], lo[i]))
    return nothing
end

function _wrap_test_kernel!(out_def, out_bd, out_lg, xs, L::T) where {T}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= length(xs)
        @inbounds begin
            x = xs[i]
            out_def[i] = Def._wrap(x, L)
            out_bd[i]  = DE._bd_wrap(x, L)
            out_lg[i]  = DE._wrap(x, L)
        end
    end
    return nothing
end

# -----------------------------------------------------------------------------
# 1. Philox._open01 strict (0, 1) and upper-half uniformity
# -----------------------------------------------------------------------------

@testset "Phase 1A: NHC, CSVR, Langevin, Brownian, Philox, Noise, Wrap, Freeze, Observables, Minimization" begin

@testset "1. Philox._open01 strictly in (0, 1) and exact upper half" begin
    # Host boundary & upper-half distinctness checks (Float32)
    @test DE._open01(Float32, UInt32(0x00000000)) == Float32(2.0^-24)
    @test DE._open01(Float32, UInt32(0x00000000)) > 0.0f0
    @test DE._open01(Float32, UInt32(0xffffffff)) == prevfloat(1.0f0)
    @test DE._open01(Float32, UInt32(0xffffffff)) < 1.0f0
    # Upper-half consecutive 23-bit bins must be strictly distinct (no mantissa collapse!)
    upper_f32 = [DE._open01(Float32, UInt32((0x00400000 + k) << 9)) for k in 0:1023]
    @test all(x -> 0.5f0 < x < 1.0f0, upper_f32)
    @test length(unique(upper_f32)) == 1024
    # Exact constant spacing 2^-23 in [0.5, 1.0)
    diffs_f32 = diff(upper_f32)
    @test all(==(Float32(2.0^-23)), diffs_f32)

    # Host boundary & upper-half distinctness checks (Float64)
    @test DE._open01(Float64, UInt32(0), UInt32(0)) == 2.0^-53
    @test DE._open01(Float64, UInt32(0), UInt32(0)) > 0.0
    @test DE._open01(Float64, typemax(UInt32), typemax(UInt32)) == prevfloat(1.0)
    @test DE._open01(Float64, typemax(UInt32), typemax(UInt32)) < 1.0
    upper_f64 = [DE._open01(Float64, UInt32(0x80000000), UInt32(k << 12)) for k in 0:1023]
    @test all(x -> 0.5 < x < 1.0, upper_f64)
    @test length(unique(upper_f64)) == 1024
    @test all(==(2.0^-52), diff(upper_f64))

    # Device kernel verification across extreme + random words
    w_host = vcat(UInt32[0x00000000, 0xffffffff, 0x80000000, 0xfffffffe, 0xfffffe00],
                  rand(MersenneTwister(11), UInt32, 4096))
    w_dev = CuArray(w_host)
    u32_dev = CUDA.zeros(Float32, length(w_host))
    @cuda threads=256 blocks=cld(length(w_host), 256) _open01_f32_kernel!(u32_dev, w_dev)
    u32 = Array(u32_dev)
    @test all(x -> 0.0f0 < x < 1.0f0, u32)
    @test u32[1] == Float32(2.0^-24) && u32[2] == prevfloat(1.0f0)

    lo_host = vcat(UInt32[0x00000000, 0xffffffff, 0x00000000, 0xfffff000, 0x00000fff],
                   rand(MersenneTwister(12), UInt32, 4096))
    u64_dev = CUDA.zeros(Float64, length(w_host))
    @cuda threads=256 blocks=cld(length(w_host), 256) _open01_f64_kernel!(u64_dev, w_dev, CuArray(lo_host))
    u64 = Array(u64_dev)
    @test all(x -> 0.0 < x < 1.0, u64)
    @test u64[1] == 2.0^-53 && u64[2] == prevfloat(1.0)
end

# -----------------------------------------------------------------------------
# 2. NoiseConstruction Float32 small dt/tau & backend inference
# -----------------------------------------------------------------------------

@testset "2. NoiseConstruction Float32 small dt/tau and backend inference" begin
    dt = Float32(1e-5)
    tau = Float32(1e4)   # dt/tau = 1e-9 < 6e-8 (used to freeze coeff_c to 0f0 in Float32!)
    scale = Float32(2.5)
    tau_mat = fill(tau, 1, 4)
    scale_mat = fill(scale, 1, 4)
    ca_d, cc_d = SC._ou_coefficients(ParticleDynamics.Backends.CUDABackend(), Float32, dt, tau_mat, scale_mat)
    ca = Array(ca_d); cc = Array(cc_d)
    expected_c = Float32(Float64(scale) * sqrt(-expm1(-2.0 * Float64(dt) / Float64(tau))))
    @test all(>(0.0f0), cc)
    @test all(c -> isapprox(c, expected_c; rtol=1e-6), cc)
    @test all(a -> 0.0f0 < a <= 1.0f0, ca)

    # _refresh_ou_coefficients! updates coefficients for a new tiny dt/tau
    idx_d = CuArray(Int32[1, 2, 3, 4])
    ou = SC._build_mode_ou(ParticleDynamics.Backends.CUDABackend(), Float32, idx_d, tau, scale, Float32(1e-3))
    SC._refresh_ou_coefficients!(ou, dt)
    @test ou.dt == dt
    @test all(c -> isapprox(c, expected_c; rtol=1e-6), Array(ou.coeff_c))
end

# -----------------------------------------------------------------------------
# 3. Centered PBC wrap, Langevin small-gdt, and Definitions helpers
# -----------------------------------------------------------------------------

@testset "3. Centered Float32 wrap, Langevin _baoab_cr, and Definitions helpers" begin
    L = Float32(10.0)
    h = Float32(5.0)
    # Near-zero values that used to lose mantissa bits under (x + L/2) - floor(...) - L/2
    near_zero = Float32[0.0f0, 1.0f-6, -1.0f-6, 1.2345678f-5, -9.876543f-7, nextfloat(0.0f0), prevfloat(0.0f0)]
    edges_and_jumps = Float32[-h, h, prevfloat(h), nextfloat(-h), prevfloat(-h), nextfloat(h),
                              17.3f0 * L + 0.125f0, -17.3f0 * L - 0.125f0, 3.5f0 * L, -3.5f0 * L]
    xs_h = vcat(near_zero, edges_and_jumps)
    xs_d = CuArray(xs_h)
    o_def = CUDA.zeros(Float32, length(xs_h))
    o_bd  = CUDA.zeros(Float32, length(xs_h))
    o_lg  = CUDA.zeros(Float32, length(xs_h))
    @cuda threads=64 blocks=1 _wrap_test_kernel!(o_def, o_bd, o_lg, xs_d, L)
    r_def = Array(o_def); r_bd = Array(o_bd); r_lg = Array(o_lg)
    @test r_def == r_bd == r_lg
    # All near-zero coordinates preserved bit-for-bit (all 24 mantissa bits!)
    @test r_def[1:length(near_zero)] == near_zero
    # Every wrapped coordinate lies strictly inside [-L/2, L/2)
    @test all(x -> -h <= x < h, r_def)
    # x == +L/2 maps to -L/2; x == -L/2 stays -L/2
    @test r_def[length(near_zero) + 1] == -h
    @test r_def[length(near_zero) + 2] == -h
    # Multi-box jumps match Float64 modulo reference
    for k in (length(near_zero) + 7):length(xs_h)
        x64 = Float64(xs_h[k]); L64 = Float64(L)
        ref = x64 - L64 * round(x64 / L64)
        ref >= 0.5 * L64 && (ref -= L64)
        ref < -0.5 * L64 && (ref += L64)
        @test isapprox(Float64(r_def[k]), ref; atol=1e-4)
    end

    # Langevin _baoab_cr small g*dt/m (must not suffer 1 - c^2 cancellation!)
    c_sm, rr_sm = DE._baoab_cr(nothing, Float32(1e-7), Float32(1e-5), Float32(2.0), (), 1)
    @test isapprox(Float64(rr_sm), 0.5; rtol=1e-6) # lim_{gdt->0} sqrt((1-exp(-2gdt/m))/(2gdt*m)) = 1/m = 0.5
    @test c_sm == Float32(exp(-1e-12 / 2.0))

    # Definitions.DiffusiveTime kwarg kT & mixed-type bond promotion
    @test Def.DiffusiveTime(1.0, 6.0, 3) == Def.DiffusiveTime(1.0, 6.0, 3; kT=1.0)
    @test isapprox(Def.DiffusiveTime(1.0, 6.0, 3; kT=2.5), 4.0 * 6.0 / (6.0 * 2.5); rtol=1e-15)
    hb = Def.harmonic_bond(k=300f0, r0=1.0)
    @test hb isa Def.HarmonicBond{Float64} && hb.params.k == 300.0 && hb.params.r0 == 1.0
    fb = Def.fene_bond(k=300, r0=1.5f0)
    @test fb isa Def.FENEBond{Float64} && fb.params.k == 300.0 && fb.params.R0 == 1.5
    hb32 = Def.harmonic_bond(k=300f0, r0=1.0f0)
    @test hb32 isa Def.HarmonicBond{Float32}
end

# -----------------------------------------------------------------------------
# 4. NHC Overhaul: SY5 4th-order, :lammps vs :gromacs parity, F32 H_nhc,
#    unequal Q_1 & bath_id==0, RigidWater constraints, stale kinetic_initialized
# -----------------------------------------------------------------------------

@testset "4. NHC Overhaul" begin
    @testset "4a. Exact 4th-order SY5 weights and 4th-order dt convergence" begin
        w = [SC._nhc_gromacs_sy_weight(Float64, Int32(k)) for k in 1:5]
        @test isapprox(sum(w), 1.0; atol=1e-15)
        @test isapprox(sum(x -> x^3, w), 0.0; atol=1e-15)
        @test isapprox(w[1], 1.0 / (4.0 - cbrt(4.0)); atol=1e-15)
        @test isapprox(w[3], 1.0 - 4.0 * w[1]; atol=1e-15)

        # Direct chain propagation convergence at substeps=1 for stage_dt, stage_dt/2, stage_dt/4
        # against a high-substep reference (fixed total stage_dt = 0.08, M = 3, tau = 0.1).
        function run_chain_stage(prop::Symbol, stage_dt::Float64, ns::Int)
            M = 3; dof = 30.0; Tt = 1.0; tau = 0.1
            Q = CuArray(reshape(Float64[dof * Tt * tau^2, Tt * tau^2, Tt * tau^2], M, 1))
            xi = CuArray(reshape(Float64[0.35, -0.2, 0.15], M, 1))
            eta = CUDA.zeros(Float64, M, 1)
            cf = CUDA.zeros(Float64, M, 1)
            K = CuArray(Float64[22.5])
            tk = CUDA.zeros(Float64, 1); tp = CUDA.zeros(Float64, 1); sc = CUDA.ones(Float64, 1)
            d = CuArray(Float64[dof]); tt = CuArray(Float64[Tt])
            if prop === :gromacs
                @cuda threads=32 blocks=1 SC._nhc_chain_stage_gromacs_kernel!(xi, eta, Q, K, tk, tp, sc, d, tt, stage_dt, Int32(ns), nothing)
            elseif prop === :lammps
                @cuda threads=32 blocks=1 SC._nhc_chain_stage_lammps_kernel!(xi, eta, cf, Q, K, tk, tp, sc, d, tt, stage_dt, Int32(ns), nothing)
            end
            return (xi=Array(xi)[:, 1], eta=Array(eta)[:, 1], K=only(Array(K)),
                    H=only(Array(K)) + only(Array(tk)) + only(Array(tp)))
        end

        T_stage = 0.08
        ref_g   = run_chain_stage(:gromacs, T_stage, 2000)
        ref_l   = run_chain_stage(:lammps,  T_stage, 4000)
        ref_l16 = run_chain_stage(:lammps,  T_stage, 16000)
        # :lammps and :gromacs MUST converge to the exact same physical ODE solution (fixes 2x dt bug!)
        # 2nd-order :lammps error drops by exact 16x from ns=4000 -> ns=16000 toward :gromacs ref.
        dxi_4  = maximum(abs.(ref_g.xi  .- ref_l.xi))
        dxi_16 = maximum(abs.(ref_g.xi  .- ref_l16.xi))
        @test dxi_16 < 2e-8
        @test maximum(abs.(ref_g.eta .- ref_l16.eta)) < 2e-9
        @test abs(ref_g.K - ref_l16.K) < 1e-8
        @test isapprox(dxi_4 / dxi_16, 16.0; rtol=0.05)

        # 4th-order convergence of :gromacs SY5 (ns = 1, 2, 4 -> error drops by ~16x each doubling)
        e1 = maximum(abs.(run_chain_stage(:gromacs, T_stage, 1).xi .- ref_g.xi))
        e2 = maximum(abs.(run_chain_stage(:gromacs, T_stage, 2).xi .- ref_g.xi))
        e4 = maximum(abs.(run_chain_stage(:gromacs, T_stage, 4).xi .- ref_g.xi))
        order_12 = log2(e1 / e2)
        order_24 = log2(e2 / e4)
        @test order_12 > 3.7
        @test order_24 > 3.9

        # 2nd-order convergence of :lammps (ns = 2, 4, 8 -> error drops by ~4x each doubling)
        l2 = maximum(abs.(run_chain_stage(:lammps, T_stage, 2).xi .- ref_l.xi))
        l4 = maximum(abs.(run_chain_stage(:lammps, T_stage, 4).xi .- ref_l.xi))
        l8 = maximum(abs.(run_chain_stage(:lammps, T_stage, 8).xi .- ref_l.xi))
        @test log2(l2 / l4) > 1.9
        @test log2(l4 / l8) > 1.95
    end

    @testset "4b. Full-step :lammps vs :gromacs dt parity" begin
        st_g = _build_lattice_3d(Float64; nx=4, a=1.35, dt=0.001, nonbonded=:wca, seed=77)
        st_l = _build_lattice_3d(Float64; nx=4, a=1.35, dt=0.001, nonbonded=:wca, seed=77)
        sp_g = SC.nosehooverchain(st_g; temperature=1.0, tau=0.1, chain_length=3, substeps=4, propagator=:gromacs)
        sp_l = SC.nosehooverchain(st_l; temperature=1.0, tau=0.1, chain_length=3, substeps=8, propagator=:lammps)
        for _ in 1:100
            SC.step!(st_g, sp_g, st_g.dt; compute_energy=false)
            SC.step!(st_l, sp_l, st_l.dt; compute_energy=false)
        end
        og = SC.collect_step_observables(st_g, sp_g)
        ol = SC.collect_step_observables(st_l, sp_l)
        @test isapprox(Array(sp_g.workspace.xi), Array(sp_l.workspace.xi); rtol=1e-4, atol=1e-5)
        @test isapprox(Array(sp_g.workspace.eta), Array(sp_l.workspace.eta); rtol=1e-4, atol=1e-5)
        @test isapprox(og.extended_hamiltonian, ol.extended_hamiltonian; rtol=1e-7)
        @test isapprox(Array(st_g.rx), Array(st_l.rx); rtol=1e-5, atol=1e-6)
    end

    @testset "4c. Float32 H_nhc conservation with Float64 internal chain state" begin
        st = _build_lattice_3d(Float32; nx=5, a=1.35, dt=0.001, nonbonded=:wca, seed=99)
        spec = SC.nosehooverchain(st; temperature=1.0f0, tau=0.15f0, chain_length=5, substeps=5, propagator=:gromacs)
        @test spec.workspace.xi isa CuArray{Float32,2}
        @test spec.workspace.eta isa CuArray{Float32,2}
        @test spec.workspace.xi_f64 isa CuArray{Float64,2}
        @test spec.workspace.eta_f64 isa CuArray{Float64,2}
        # Warm up 10 steps then track H_nhc over 400 steps
        for _ in 1:10
            SC.step!(st, spec, st.dt; compute_energy=false)
        end
        H0 = SC.collect_step_observables(st, spec).extended_hamiltonian
        Hvals = Float64[H0]
        for k in 1:400
            SC.step!(st, spec, st.dt; compute_energy=(k % 20 == 0))
            if k % 20 == 0
                push!(Hvals, SC.collect_step_observables(st, spec).extended_hamiltonian)
            end
        end
        # Float32 WCA with Float64 internal NHC chain keeps H_nhc drift tiny!
        max_drift = maximum(abs.(Hvals .- H0))
        Escale = max(abs(H0), 1.0)
        @test max_drift / Escale < 2e-4
        # Public T-precision xi/eta synced with Float64 internal arrays
        @test Array(spec.workspace.xi) == Float32.(Array(spec.workspace.xi_f64))
        @test Array(spec.workspace.eta) == Float32.(Array(spec.workspace.eta_f64))
    end

    @testset "4d. Unequal multi-bath Q_1, bath_id == 0, and temperature Q_1 recomputation" begin
        st = _build_lattice_3d(Float64; nx=5, a=2.5, dt=0.002, nonbonded=:soft_repulsive, epsilon=1e-20, seed=101)
        N = length(st.rx) # 125
        g1 = F.Indices(collect(1:20))       # 20 particles -> 60 DOF
        g2 = F.Indices(collect(21:100))     # 80 particles -> 240 DOF
        g0 = F.Indices(collect(101:N))      # 25 particles -> bath 0 (unthermostatted NVE)
        spec = SC.nosehooverchain(st; temperatures=[0.5, 2.0], taus=[0.2, 0.3], chain_length=3, substeps=3)
        F.assign_nhc_baths!(spec, st, g1 => 1, g2 => 2, g0 => 0)

        @test Array(spec.workspace.dof_per_bath) == [60.0, 240.0]
        @test SC.thermostatted_dof(st, spec) == 300
        # Verify Q_1 uses ACTUAL per-bath DOF (60 and 240), NOT uniform cld(375, 2) = 188!
        @test isapprox(spec.params.chain_masses[1, 1], 60.0 * 0.5 * 0.2^2; rtol=1e-14)
        @test isapprox(spec.params.chain_masses[1, 2], 240.0 * 2.0 * 0.3^2; rtol=1e-14)
        @test isapprox(spec.params.chain_masses[2, 1], 0.5 * 0.2^2; rtol=1e-14)
        @test isapprox(spec.params.chain_masses[2, 2], 2.0 * 0.3^2; rtol=1e-14)

        # set_thermostat_temperature! recomputes Q_1 with new temperature
        F.set_thermostat_temperature!(spec, st, 1.5; filter=g1)
        @test isapprox(spec.params.chain_masses[1, 1], 60.0 * 1.5 * 0.2^2; rtol=1e-14)
        @test isapprox(spec.params.chain_masses[1, 2], 240.0 * 2.0 * 0.3^2; rtol=1e-14)

        # bath_id == 0 particles keep exact initial kinetic energy (force-free NVE)
        vx0 = Array(st.vx)[101:N]; vy0 = Array(st.vy)[101:N]; vz0 = Array(st.vz)[101:N]
        for _ in 1:50
            SC.step!(st, spec, st.dt; compute_energy=false)
        end
        @test isapprox(Array(st.vx)[101:N], vx0; rtol=1e-12, atol=1e-12)
        @test isapprox(Array(st.vy)[101:N], vy0; rtol=1e-12, atol=1e-12)
        @test isapprox(Array(st.vz)[101:N], vz0; rtol=1e-12, atol=1e-12)
    end

    @testset "4e. NHC with RigidWater constraints (RATTLE, cdof, H_nhc conservation)" begin
        st, triples, oh, hh = _build_rigid_water_box(Float64; nw_side=3, a=0.45, dt=0.001)
        nw = length(triples); N = length(st.rx)
        expected_dof = 3 * N - 3 * nw # 81 - 27 = 54
        spec = SC.nosehooverchain(st; temperature=1.0, tau=0.05, chain_length=3, substeps=5)
        SC.ensure_integrator_workspace!(spec, st)
        SC._nhc_update_dof_per_bath!(spec, st)
        @test Array(spec.workspace.dof_per_bath) == [Float64(expected_dof)]
        @test SC.thermostatted_dof(st, spec) == expected_dof
        @test SC.kinetic_dof(st) == expected_dof
        @test isapprox(spec.params.chain_masses[1, 1], expected_dof * 1.0 * 0.05^2; rtol=1e-14)

        # Build a DeviceEngine.Run directly with RigidWaterFeature + NHCData(cdof)
        # (independent of StateEngine._rigid_ok which is owned by p1a-engine-core)
        cdof = CuArray(Int32[3 * nw])
        th = DE.NHCData(spec, st.Ekin, CUDA.zeros(Float64, 1), CUDA.zeros(Int32, 1), cdof)
        @test hasfield(DE.NHCData, :cdof)
        @test Array(th.cdof) == Int32[3 * nw]
        # Also verify Float64 cdof auto-conversion & 4-arg default cdof=nothing
        th_f64 = DE.NHCData(spec, st.Ekin, CUDA.zeros(Float64, 1), CUDA.zeros(Int32, 1), CuArray(Float64[3 * nw]))
        @test th_f64.cdof isa CuVector{Int32} && Array(th_f64.cdof) == Int32[3 * nw]
        th_none = DE.NHCData(spec, st.Ekin, CUDA.zeros(Float64, 1), CUDA.zeros(Int32, 1))
        @test th_none.cdof === nothing

        features = DE.make_features(st, spec)
        model, model_data, rc = DE.pair_model(st)
        shared = (f=(st.fx, st.fy, st.fz), energy=st.Epot, virial=st.virial_nonbonded, tags=st.tag,
                  extra_real=(), extra_int=(), extra_mat=())
        run = DE.Run((st.rx, st.ry, st.rz), (st.vx, st.vy, st.vz), st.box3;
                     cutoff=Float64(rc), skin=0.05, cap=64, dt=st.dt, mass=st.mass,
                     sigma=st.pair_lj.σ, epsilon=st.pair_lj.ϵ,
                     rebuild_policy=:displacement, fused=false, shared=shared,
                     model=model, model_data=model_data, thermostat=th, features=features)
        plain, sampled = DE.capture_graphs(run)
        CUDA.launch(sampled); CUDA.synchronize()
        @test NL.device_neighbor_status(run.neighbors).error == 0
        ws = spec.workspace
        @test Array(ws.dof_per_bath_f64) == [Float64(expected_dof)]
        H0 = CUDA.mapreduce(Float64, +, st.Epot) + CUDA.mapreduce(Float64, +, st.Ekin) +
             only(Array(ws.thermostat_kinetic_f64)) + only(Array(ws.thermostat_potential_f64))
        Hvals = Float64[H0]
        for k in 1:100
            CUDA.launch(k % 10 == 0 ? sampled : plain)
            if k % 10 == 0
                CUDA.synchronize()
                push!(Hvals, CUDA.mapreduce(Float64, +, st.Epot) + CUDA.mapreduce(Float64, +, st.Ekin) +
                      only(Array(ws.thermostat_kinetic_f64)) + only(Array(ws.thermostat_potential_f64)))
            end
        end
        @test NL.device_neighbor_status(run.neighbors).error == 0
        @test maximum(abs.(Hvals .- H0)) / max(abs(H0), 1.0) < 1e-4

        # Verify rigid-water bond lengths and RATTLE velocity orthogonality preserved!
        rx = Array(st.rx); ry = Array(st.ry); rz = Array(st.rz)
        vx = Array(st.vx); vy = Array(st.vy); vz = Array(st.vz)
        Lx, Ly, Lz = st.box3
        mic(d, L) = d - L * round(d / L)
        max_rerr = 0.0; max_verr = 0.0
        for (o, h1, h2) in triples
            for (i, j, d0) in ((o, h1, oh), (o, h2, oh), (h1, h2, hh))
                dx = mic(rx[i] - rx[j], Lx); dy = mic(ry[i] - ry[j], Ly); dz = mic(rz[i] - rz[j], Lz)
                r = sqrt(dx*dx + dy*dy + dz*dz)
                dvx = vx[i] - vx[j]; dvy = vy[i] - vy[j]; dvz = vz[i] - vz[j]
                max_rerr = max(max_rerr, abs(r - d0) / d0)
                max_verr = max(max_verr, abs(dx*dvx + dy*dvy + dz*dvz) / d0)
            end
        end
        @test max_rerr < 1e-8
        @test max_verr < 1e-8
    end

    @testset "4f. Live K refresh on velocity edit & minimize! (no stale kinetic_initialized)" begin
        st = _build_lattice_3d(Float64; nx=4, a=2.5, dt=0.002, nonbonded=:soft_repulsive, epsilon=1e-20, seed=105)
        spec = SC.nosehooverchain(st; temperature=1.0, tau=0.2, chain_length=3, substeps=3)
        for _ in 1:10; SC.step!(st, spec, st.dt; compute_energy=false); end
        # Double velocities manually without calling invalidate_forces!
        st.vx .*= 2.0; st.vy .*= 2.0; st.vz .*= 2.0
        K_before = 0.5 * st.mass * (CUDA.mapreduce(x -> Float64(x)^2, +, st.vx) +
                                    CUDA.mapreduce(x -> Float64(x)^2, +, st.vy) +
                                    CUDA.mapreduce(x -> Float64(x)^2, +, st.vz))
        SC.step!(st, spec, st.dt; compute_energy=true)
        K_measured = only(Array(spec.workspace.kinetic_stage_start_f64))
        # Stage start K must reflect the quadrupled kinetic energy, NOT stale pre-edit K!
        @test isapprox(K_measured, K_before; rtol=0.05)

        # minimize!(velocities=:zero) must zero Ekin and not leave stale kinetic energy
        minimize!(st; method=FIRE(dt_initial=0.005, dt_max=0.05), force_tolerance=1e-6, max_displacement=0.1)
        @test all(iszero, Array(st.Ekin))
        @test all(iszero, Array(spec.workspace.kinetic_total_f64))
        @test !spec.workspace.kinetic_initialized
    end
end

# -----------------------------------------------------------------------------
# 5. CSVR & Fusion Fixes
# -----------------------------------------------------------------------------

@testset "5. CSVR & Fusion Fixes" begin
    @testset "5a. CSVR SI-scale Kold (Kold ~ 1e-19 J << eps(Float32))" begin
        kB_SI = 1.380649e-23
        m_SI  = 6.6335209e-26    # Argon mass in kg
        L_box = 5.0              # box in unit length with SI energy/mass scales
        dt_SI = 2.0e-6
        tau_SI = 50.0e-6
        T_SI  = 300.0 * kB_SI    # ~4.14e-21 J
        N = 64; nx = 4; a = L_box / nx
        rng = MersenneTwister(55)
        st = SC.build_simulation(;
            N=N, box=(L_box, L_box, L_box),
            cutoff=1.0, skin=0.2, cap=Int32(32), neigh_interval=5,
            nonbonded=:soft_repulsive, epsilon=0.0, sigma=0.5,
            mass=m_SI, temperature=0.0, dt=dt_SI, precision=:f64,
            spatial_reorder=false,
        )
        rx = Float64[(ix + 0.5) * a - 0.5 * L_box for ix in 0:3 for iy in 0:3 for iz in 0:3]
        ry = Float64[(iy + 0.5) * a - 0.5 * L_box for ix in 0:3 for iy in 0:3 for iz in 0:3]
        rz = Float64[(iz + 0.5) * a - 0.5 * L_box for ix in 0:3 for iy in 0:3 for iz in 0:3]
        vstd = sqrt(4.0 * T_SI / m_SI)  # start at 4x target temperature
        copyto!(st.rx, rx); copyto!(st.ry, ry); copyto!(st.rz, rz)
        copyto!(st.vx, randn(rng, N) .* vstd)
        copyto!(st.vy, randn(rng, N) .* vstd)
        copyto!(st.vz, randn(rng, N) .* vstd)

        spec = SC.csvr(st; temperature=T_SI, tau=tau_SI)
        K_init = 0.5 * m_SI * (CUDA.mapreduce(x -> x^2, +, st.vx) +
                               CUDA.mapreduce(x -> x^2, +, st.vy) +
                               CUDA.mapreduce(x -> x^2, +, st.vz))
        @test 0.0 < K_init < Float64(eps(Float32))  # ~1.6e-18 J << 1.19e-7!
        for _ in 1:200
            SC.step!(st, spec, dt_SI; compute_energy=false)
        end
        obs = SC.collect_step_observables(st, spec)
        T_final = 2.0 * obs.Ekin_total / (3 * N)
        # Must actually thermostat (scale != 1.0) and cool from 4*T_SI down toward T_SI!
        @test only(Array(spec.workspace.last_velocity_scale_per_bath)) != 1.0
        @test abs(T_final / T_SI - 1.0) < 0.35
    end

    @testset "5b. Fused ELL CSVR requires all_bath1 (bath_id == 0 not thermostatted)" begin
        st = _build_lattice_3d(Float32; nx=5, a=3.0, dt=0.002, nonbonded=:soft_repulsive, epsilon=1e-20, seed=202)
        N = length(st.rx)
        spec = SC.csvr(st; temperature=5.0f0, tau=0.05f0)
        F.assign_csvr_baths!(spec, st, F.Indices(collect(1:60)) => 1, F.Indices(collect(61:N)) => 0)
        vx0 = Array(st.vx)[61:N]; vy0 = Array(st.vy)[61:N]; vz0 = Array(st.vz)[61:N]
        for _ in 1:40
            SC.step!(st, spec, st.dt; compute_energy=false)
        end
        # Must NOT take fused ELL path when bath_id == 0 particles exist!
        @test !st.engine.run.thermostat.all_bath1
        @test !DE._thermostat_fusable(st.engine.run.thermostat, 3)
        @test !st.engine.settings.fused
        # Unthermostatted (bath_id == 0) particles keep their exact initial velocities!
        @test isapprox(Array(st.vx)[61:N], vx0; rtol=1e-6, atol=1e-6)
        @test isapprox(Array(st.vy)[61:N], vy0; rtol=1e-6, atol=1e-6)
        @test isapprox(Array(st.vz)[61:N], vz0; rtol=1e-6, atol=1e-6)
    end

    @testset "5c. Stale precomputed draws guard in _csvr_bath_update_precomputed!" begin
        st = _build_lattice_3d(Float64; nx=5, a=1.35, dt=0.002, nonbonded=:wca, seed=303)
        spec = SC.csvr(st; temperature=1.0, tau=0.1)
        Random.seed!(707); SC.step!(st, spec, st.dt; compute_energy=false)
        @test st.engine.settings.fused && st.engine.run.fusion !== nothing
        run = st.engine.run; th = run.thermostat; o = run.fusion

        # Run one step with valid precomputed draws -> record exact scale
        s_step = Int(NL.device_neighbor_status(run.neighbors).step)
        r_snap = map(copy, run.r); v_snap = map(copy, run.v); f_snap = map(copy, run.f)
        st_snap = copy(run.neighbors.state); ex_snap = copy(th.exchange)
        DE.enqueue_csvr_draws_now!(run)
        DE.enqueue_fused_prefix!(run, UInt64(0), Val(false))
        scale_good = only(Array(th.scale))

        # Restore state, poison fusion.draws with garbage (r1=999, r2=999) and STALE step (-42)
        for (a, b) in zip((run.r..., run.v..., run.f...), (r_snap..., v_snap..., f_snap...))
            copyto!(a, b)
        end
        copyto!(run.neighbors.state, st_snap); copyto!(th.exchange, ex_snap)
        copyto!(o.draws, Float64[999.0, 999.0, Float64(s_step - 42), Float64(3 * length(st.rx)), -1.0])
        DE.enqueue_fused_prefix!(run, UInt64(0), Val(false))
        scale_fallback = only(Array(th.scale))

        @test isapprox(scale_fallback, scale_good; rtol=1e-14)
    end

    @testset "5d. _csvr_update_dof_per_bath! preserves rigid-water constraint DOFs" begin
        st, triples, _, _ = _build_rigid_water_box(Float64; nw_side=3, a=0.45, dt=0.001)
        N = length(st.rx); nw = length(triples)
        expected_dof = 3 * N - 3 * nw
        spec = SC.csvr(st; temperature=1.0, tau=0.05)
        SC.step!(st, spec, st.dt; compute_energy=true)
        obs = SC.collect_step_observables(st, spec)
        @test Array(spec.workspace.dof_per_bath) == [Float64(expected_dof)]
        @test obs.csvr_dof_total == Float64(expected_dof)
        @test obs.thermostatted_dof == expected_dof
        @test SC.kinetic_dof(st) == expected_dof
    end
end

# -----------------------------------------------------------------------------
# 6. Runtime Mutation Version Tracking (_param_version)
# -----------------------------------------------------------------------------

@testset "6. Runtime mutation version tracking (_param_version)" begin
    st = _build_lattice_3d(Float32; nx=3, a=2.0, dt=0.002, nonbonded=:wca, seed=404)
    nve_s = SC.nve(st)
    @test SC._param_version(nve_s) === UInt64(0)

    bao = SC.baoab(st; gamma=1.0f0, temperature=1.0f0, dt=st.dt)
    v0 = SC._param_version(bao); @test v0 === UInt64(0)
    F.set_friction!(bao, 2.0f0);         v1 = SC._param_version(bao); @test v1 > v0
    F.set_temperature!(bao, st.dt, 1.5f0); v2 = SC._param_version(bao); @test v2 > v1
    F.set_noise_scale!(bao, 0.2f0);      v3 = SC._param_version(bao); @test v3 > v2
    F.set_corr_time!(bao, 0.1f0);        v4 = SC._param_version(bao); @test v4 > v3
    F.set_ou_spectrum!(bao, st, 0.1f0, 0.2f0; dt=st.dt); v5 = SC._param_version(bao); @test v5 > v4

    nhc = SC.nosehooverchain(st; temperature=1.0f0, tau=0.2f0)
    nv0 = SC._param_version(nhc); @test nv0 === UInt64(0)
    F.set_thermostat_temperature!(nhc, 1.5f0); nv1 = SC._param_version(nhc); @test nv1 > nv0
    F.set_thermostat_timescale!(nhc, 0.3f0);   nv2 = SC._param_version(nhc); @test nv2 > nv1
    F.assign_nhc_baths!(nhc, st, F.Indices(collect(1:10)) => 1, F.Indices(collect(11:27)) => 0)
    nv3 = SC._param_version(nhc); @test nv3 > nv2

    csvr = SC.csvr(st; temperature=1.0f0, tau=0.2f0)
    cv0 = SC._param_version(csvr); @test cv0 === UInt64(0)
    F.set_thermostat_temperature!(csvr, 1.5f0); cv1 = SC._param_version(csvr); @test cv1 > cv0
    F.set_thermostat_timescale!(csvr, 0.3f0);   cv2 = SC._param_version(csvr); @test cv2 > cv1
    F.assign_csvr_baths!(csvr, st, F.Indices(collect(1:10)) => 1, F.Indices(collect(11:27)) => 0)
    cv3 = SC._param_version(csvr); @test cv3 > cv2
end

# -----------------------------------------------------------------------------
# 7. Freeze, Observables, Minimization, and SteppingEngine
# -----------------------------------------------------------------------------

@testset "7. Freeze, Observables, Minimization, and SteppingEngine" begin
    @testset "7a. FREEZE_HOLD zeroes velocities & Ekin; unified DOFs for HOLD vs SPRING" begin
        for kind in (:nve, :baoab, :csvr, :nhc)
            st = _build_lattice_3d(Float64; nx=4, a=1.25, dt=0.002, nonbonded=:wca, seed=505)
            N = length(st.rx) # 64
            held = collect(1:8:N) # 8 held particles
            anchors = (Array(st.rx)[held], Array(st.ry)[held], Array(st.rz)[held])
            F.freeze_particles!(st; filter=F.Indices(held), mode=:hold)
            spec = kind === :nve   ? SC.nve(st) :
                   kind === :baoab ? SC.baoab(st; gamma=1.0, temperature=1.0, dt=st.dt) :
                   kind === :csvr  ? SC.csvr(st; temperature=1.0, tau=0.1) :
                                     SC.nosehooverchain(st; temperature=1.0, tau=0.1)
            for _ in 1:30
                SC.step!(st, spec, st.dt; compute_energy=true)
            end
            obs = SC.collect_step_observables(st, spec)
            # Held particles stay at anchors with EXACT zero velocity and zero Ekin
            @test Array(st.rx)[held] == anchors[1]
            @test Array(st.ry)[held] == anchors[2]
            @test Array(st.rz)[held] == anchors[3]
            @test all(iszero, Array(st.vx)[held])
            @test all(iszero, Array(st.vy)[held])
            @test all(iszero, Array(st.vz)[held])
            @test all(iszero, Array(st.Ekin)[held])
            # Unified DOFs across kinetic_dof, thermostatted_dof, and engine_observables
            @test SC.kinetic_dof(st) == 3 * (N - length(held))
            @test obs.thermostatted_dof == (kind === :nve ? 0 : 3 * (N - length(held)))
            eng_obs = DE.observable_status(st.engine.run)
            @test isapprox(eng_obs.temperature, 2.0 * eng_obs.kinetic / (3 * (N - length(held))); rtol=1e-12)
        end

        # FREEZE_SPRING keeps full mobile DOF
        st_sp = _build_lattice_3d(Float64; nx=4, a=1.25, dt=0.002, nonbonded=:wca, seed=506)
        N = length(st_sp.rx)
        F.freeze_particles!(st_sp; filter=F.Indices(collect(1:8:N)), mode=:spring, k=10.0)
        @test SC.kinetic_dof(st_sp) == 3 * N
        @test SC.thermostatted_dof(st_sp, SC.csvr(st_sp; temperature=1.0, tau=0.1)) == 3 * N
    end

    @testset "7b. freeze_particles! rejects RigidWater / ConstraintClusters" begin
        st_rw, _, _, _ = _build_rigid_water_box(Float64; nw_side=3, a=0.45, dt=0.001)
        @test_throws ArgumentError F.freeze_particles!(st_rw; filter=F.Indices([1]), mode=:hold)
        @test_throws ArgumentError F.freeze_particles!(st_rw; filter=F.Indices([1]), mode=:spring, k=5.0)
    end

    @testset "7c. collect_step_observables refreshes stale !energy_valid and Float64 sums" begin
        st = _build_lattice_3d(Float32; nx=5, a=1.08, dt=0.002, nonbonded=:wca, seed=606)
        spec = SC.baoab(st; gamma=1.0f0, temperature=1.0f0, dt=st.dt)
        for _ in 1:10
            SC.step!(st, spec, st.dt; compute_energy=false)
        end
        @test !st.energy_valid
        obs = SC.collect_step_observables(st, spec)
        @test st.energy_valid
        @test obs.Epot_total isa Float64 && obs.Epot_total > 0.0
        @test obs.Ekin_total isa Float64 && obs.Ekin_total > 0.0
        @test isapprox(obs.Epot_total, SC.total_potential_energy(st); rtol=1e-12)
        @test isfinite(obs.bath_heat_total) && isfinite(obs.bath_entropy_total)
    end

    @testset "7d. Minimization: FIRE rationalized cap, cluster overlap check, Ekin zeroing, NaN recovery" begin
        # Rationalized FIRE cap formula avoids catastrophic cancellation at tiny acc
        umax = 10.0; maxdisp = 0.05; acc = 1e-18
        h_rat = (2.0 * maxdisp) / (umax + sqrt(umax * umax + 2.0 * acc * maxdisp))
        @test isapprox(h_rat, maxdisp / umax; rtol=1e-14)
        # Old formula `(-umax + sqrt(umax^2 + 2*acc*maxdisp)) / acc` catastrophically returned 0.0!
        @test ((-umax + sqrt(umax * umax + 2.0 * acc * maxdisp)) / acc) == 0.0

        # Overlap detection on :cluster backend catches exact overlapping particles
        st_ov = _build_lattice_3d(Float64; nx=4, a=2.5, dt=0.002, nonbonded=:lj, seed=707)
        rx = Array(st_ov.rx); ry = Array(st_ov.ry); rz = Array(st_ov.rz)
        rx[2] = rx[1]; ry[2] = ry[1]; rz[2] = rz[1]
        copyto!(st_ov.rx, rx); copyto!(st_ov.ry, ry); copyto!(st_ov.rz, rz)
        SC.invalidate_forces!(st_ov)
        SC.set_nonbonded_backend!(st_ov, :cluster)
        res_ov = minimize!(st_ov; method=FIRE(dt_initial=0.005, dt_max=0.05),
                           force_tolerance=1e-5, max_displacement=0.1)
        @test !res_ov.converged && res_ov.reason === :invalid_initial_configuration
        @test occursin("overlap", res_ov.message)

        # FIRE domain recovery (FENE bond near R0) leaves valid energy_valid & finite Epot on exit
        st_fene = SC.build_simulation(;
            N=2, box=(10.0, 10.0, 10.0), cutoff=2.5, skin=0.3, cap=Int32(8), neigh_interval=5,
            nonbonded=:none, epsilon=0.0, sigma=1.0,
            bonds=[(Int32(1), Int32(2))], bonding=Def.fene_bond(k=30.0, r0=1.5),
            temperature=0.0, dt=0.002, precision=:f64, spatial_reorder=false,
        )
        copyto!(st_fene.rx, [0.0, 1.48]); copyto!(st_fene.ry, [0.0, 0.0]); copyto!(st_fene.rz, [0.0, 0.0])
        copyto!(st_fene.vx, [1.0, -1.0]); copyto!(st_fene.vy, [0.0, 0.0]); copyto!(st_fene.vz, [0.0, 0.0])
        SC._refresh_kinetic_buffer!(st_fene)
        @test CUDA.mapreduce(Float64, +, st_fene.Ekin) > 0.0
        res_f = minimize!(st_fene; method=FIRE(dt_initial=0.5, dt_max=1.0),
                          force_tolerance=1e-8, max_displacement=0.5, max_evaluations=5000)
        @test st_fene.force_valid && st_fene.energy_valid
        @test all(isfinite, Array(st_fene.Epot))
        @test all(iszero, Array(st_fene.Ekin))
        @test isapprox(SC.total_potential_energy(st_fene), res_f.final_energy; rtol=1e-10, atol=1e-12)
    end

    @testset "7e. SteppingEngine compat wrappers size NHC/CSVR workspaces to N" begin
        st = _build_lattice_3d(Float32; nx=3, a=1.5, dt=0.002, nonbonded=:wca, seed=808)
        nhc = SC.nosehooverchain(st; temperature=1.0f0, tau=0.2f0)
        SC.step_many!(st, nhc.params, st.dt, 3; compute_energy=false)
        SC.step_graph!(st, nhc.params, st.dt; compute_energy=true)
        @test st.step == 4 && all(isfinite, Array(st.rx))

        csvr = SC.csvr(st; temperature=1.0f0, tau=0.2f0)
        SC.step_many!(st, csvr.params, st.dt, 3; compute_energy=false)
        SC.step_graph!(st, csvr.params, st.dt; compute_energy=true)
        @test st.step == 8 && all(isfinite, Array(st.rx))
    end
end

end # testset
CUDA.device_synchronize()
end # module
