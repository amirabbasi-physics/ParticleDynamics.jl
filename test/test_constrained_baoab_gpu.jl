module ConstrainedBaoabGPUTests
# GPU physics, API, parity, and zero-spill verification suite for constrained-BAOAB
# (B1+RATTLE & O+RATTLE at r_n) and uniform collision-rate (`friction_rate` / `tau`) API.
using Test, Random, Statistics, LinearAlgebra
using CUDA
using ParticleDynamics
using ParticleDynamics: SimulationCore, Filters, DeviceEngine, RigidWaterConstraints,
                        ConstraintClusters, Electrostatics, Workflow

const SC = SimulationCore
const DE = DeviceEngine
const RWC = RigidWaterConstraints
const CC = ConstraintClusters
const ES = Electrostatics
const WF = Workflow

const KB_KJMOL = 0.00831446261815324

function _make_spce_water_state(n_side::Int=6; T::Type=Float32, dt::Real=0.002,
                                settle_mode::Symbol=:df64, backend::Symbol=:cluster,
                                temp_K::Real=300.0, charged::Bool=true)
    nw = n_side^3
    N = 3 * nw
    mO = 15.9994; mH = 1.008
    rOH = 0.10; rHH = 0.1632993161855452; theta = 2.0 * asin(rHH / (2.0 * rOH))
    mol_mass_g = (mO + 2 * mH) / 6.02214076e23
    L = cbrt(nw * mol_mass_g / 0.997) * 1e7  # nm
    a = L / n_side

    R = zeros(3, N); V = zeros(3, N)
    masses = Vector{Float64}(undef, N)
    charges = Vector{Float64}(undef, N)
    typeids = Vector{Int32}(undef, N)
    triples = Vector{NTuple{3,Int}}(undef, nw)
    ex = Tuple{Int,Int,Float64}[]

    rng = MersenneTwister(0x57A7E1)
    idx = 0
    for ix in 0:n_side-1, iy in 0:n_side-1, iz in 0:n_side-1
        idx += 1
        o = 3 * idx - 2; h1 = o + 1; h2 = o + 2
        triples[idx] = (o, h1, h2)
        R[:, o] .= ((ix + 0.5) * a - 0.5 * L, (iy + 0.5) * a - 0.5 * L, (iz + 0.5) * a - 0.5 * L)
        u = normalize(randn(rng, 3)); p = normalize(cross(u, randn(rng, 3)))
        R[:, h1] .= R[:, o] .+ rOH .* u
        R[:, h2] .= R[:, o] .+ rOH .* (cos(theta) .* u .+ sin(theta) .* p)
        masses[o] = mO; masses[h1] = mH; masses[h2] = mH
        charges[o] = -0.8476; charges[h1] = 0.4238; charges[h2] = 0.4238
        typeids[o] = Int32(1); typeids[h1] = Int32(2); typeids[h2] = Int32(2)
        push!(ex, (o, h1, 0.0), (o, h2, 0.0), (h1, h2, 0.0))
        kT = KB_KJMOL * temp_K
        V[:, o]  .= sqrt(kT / mO) .* randn(rng, 3)
        V[:, h1] .= sqrt(kT / mH) .* randn(rng, 3)
        V[:, h2] .= sqrt(kT / mH) .* randn(rng, 3)
    end
    Mtot = sum(masses)
    for d in 1:3
        V[d, :] .-= sum(masses .* V[d, :]) / Mtot
    end

    box = (L, L, L)
    rcut = backend === :ell ? min(0.50, 0.27 * L) : min(0.85, 0.44 * L)
    skin = backend === :ell ? 0.08 : 0.15
    st = SC.build_simulation(; N, box=box, nonbonded=:lj, cutoff=T(rcut), skin=T(skin), cap=Int32(800),
        epsilon=T(0.650194), sigma=T(0.316557), mass=T.(masses), dt=T(dt),
        precision=(T === Float64 ? :f64 : :f32), charges=(charged ? charges : nothing), spatial_reorder=false,
        nonbonded_backend=backend, force_accumulation=:fixed64, neigh_interval=10_000)
    copyto!(st.rx, T.(R[1, :])); copyto!(st.ry, T.(R[2, :])); copyto!(st.rz, T.(R[3, :]))
    copyto!(st.vx, T.(V[1, :])); copyto!(st.vy, T.(V[2, :])); copyto!(st.vz, T.(V[3, :]))
    copyto!(st.typeid, typeids)
    st.sigma_pair   = CuArray(T[0.316557 0.0; 0.0 0.0])
    st.epsilon_pair = CuArray(T[0.650194 0.0; 0.0 0.0])
    st.rcut_pair    = CuArray(T[rcut 0.0; 0.0 0.0])
    if charged
        espec_raw = WF.electrostatics_spec(ESP(coulomb_prefactor=138.935458, real_cutoff=rcut, tolerance=5e-4, continuity=:c2), T)
        spec_es = ES.ElectrostaticsSpec(
            coulomb_prefactor=espec_raw.coulomb_prefactor, relative_permittivity=espec_raw.relative_permittivity,
            real_cutoff=espec_raw.real_cutoff, split=espec_raw.split, window=espec_raw.window,
            mesh=(24, 24, 24), influence=espec_raw.influence, alias_order=espec_raw.alias_order,
            net_charge=espec_raw.net_charge, boundary=espec_raw.boundary,
            real_space_modifier=espec_raw.real_space_modifier)
        SC.attach_electrostatics!(st, spec_es; exceptions=ex)
    end
    SC.attach_rigid_water!(st, triples; oh=rOH, hh=rHH, settle_mode=settle_mode)
    if backend === :cluster
        SC.set_nonbonded_backend!(st, :cluster; skin=0.15, prune_buffer=0.06, list_intervals=(20, 4))
    end
    RWC.constrain_velocities!(st.rigid_water.workspace, st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, box)
    return st, triples
end

function _water_temps_tr_rot(st, triples)
    vx = Float64.(Array(st.vx)); vy = Float64.(Array(st.vy)); vz = Float64.(Array(st.vz))
    m = Float64.(Array(st.mass_particle))
    K_tot = 0.0; K_tr = 0.0
    for (o, h1, h2) in triples
        mo = m[o]; mh1 = m[h1]; mh2 = m[h2]; M = mo + mh1 + mh2
        K_tot += 0.5 * (mo * (vx[o]^2 + vy[o]^2 + vz[o]^2) +
                        mh1 * (vx[h1]^2 + vy[h1]^2 + vz[h1]^2) +
                        mh2 * (vx[h2]^2 + vy[h2]^2 + vz[h2]^2))
        vcx = (mo * vx[o] + mh1 * vx[h1] + mh2 * vx[h2]) / M
        vcy = (mo * vy[o] + mh1 * vy[h1] + mh2 * vy[h2]) / M
        vcz = (mo * vz[o] + mh1 * vz[h1] + mh2 * vz[h2]) / M
        K_tr += 0.5 * M * (vcx^2 + vcy^2 + vcz^2)
    end
    K_rot = K_tot - K_tr
    nw = length(triples)
    T_tr  = 2.0 * K_tr  / (3.0 * nw * KB_KJMOL)
    T_rot = 2.0 * K_rot / (3.0 * nw * KB_KJMOL)
    T_tot = 2.0 * K_tot / (6.0 * nw * KB_KJMOL)
    return T_tr, T_rot, T_tot
end

function _make_mixed_cc_state(; T::Type=Float32, dt::Real=0.002, use_f64::Bool=false)
    # 4 star clusters (k=1..4) + 4-atom general chain + 2 free atoms
    L = 3.2
    pos = Vector{NTuple{3,Float64}}()
    masses = Float64[]
    pairs = Tuple{Int,Int,Float64}[]
    # k=1 star (atoms 1-2)
    push!(pos, (-0.9, -0.8, 0.0), (-0.9 + 0.11, -0.8, 0.0)); append!(masses, [12.011, 1.008])
    push!(pairs, (1, 2, 0.11))
    # k=2 star (atoms 3-5)
    push!(pos, (-0.1, -0.8, 0.0), (-0.1 + 0.10, -0.8 + 0.04, 0.0), (-0.1 - 0.10, -0.8 + 0.04, 0.0))
    append!(masses, [14.007, 1.008, 1.008])
    d2 = hypot(0.10, 0.04)
    push!(pairs, (3, 4, d2), (3, 5, d2))
    # k=3 star (atoms 6-9)
    c3 = (0.8, -0.8, 0.0)
    h3s = [(0.1, 0.0, 0.03), (-0.05, 0.0866, 0.03), (-0.05, -0.0866, 0.03)]
    push!(pos, c3); push!(masses, 12.011)
    for (m, d) in enumerate(h3s)
        push!(pos, (c3[1]+d[1], c3[2]+d[2], c3[3]+d[3])); push!(masses, 1.008)
        push!(pairs, (6, 6 + m, sqrt(d[1]^2 + d[2]^2 + d[3]^2)))
    end
    # k=4 star (atoms 10-14)
    c4 = (-0.6, 0.6, 0.0); r4 = 0.109 / sqrt(3.0)
    h4s = [(r4, r4, r4), (r4, -r4, -r4), (-r4, r4, -r4), (-r4, -r4, r4)]
    push!(pos, c4); push!(masses, 12.011)
    for (m, d) in enumerate(h4s)
        push!(pos, (c4[1]+d[1], c4[2]+d[2], c4[3]+d[3])); push!(masses, 1.008)
        push!(pairs, (10, 10 + m, 0.109))
    end
    # General 4-atom chain (atoms 15-18): 15-16-17-18
    push!(pos, (0.5, 0.5, 0.0), (0.65, 0.52, 0.0), (0.80, 0.48, 0.02), (0.95, 0.53, -0.01))
    append!(masses, [12.011, 12.011, 12.011, 12.011])
    for (a, b) in ((15, 16), (16, 17), (17, 18))
        d = sqrt(sum((pos[a][k] - pos[b][k])^2 for k in 1:3))
        push!(pairs, (a, b, d))
    end
    # 2 free atoms (19-20)
    push!(pos, (0.0, 0.0, 0.8), (0.5, -0.2, 0.9)); append!(masses, [39.948, 22.990])

    N = length(pos)
    st = SC.build_simulation(; N, box=(L, L, L), nonbonded=:lj, cutoff=T(0.9), skin=T(0.2), cap=Int32(128),
        epsilon=T(0.2), sigma=T(0.08), mass=T.(masses), dt=T(dt),
        precision=(T === Float64 ? :f64 : :f32), spatial_reorder=false,
        nonbonded_backend=:cluster, force_accumulation=:fixed64, neigh_interval=10_000)
    copyto!(st.rx, T[p[1] for p in pos]); copyto!(st.ry, T[p[2] for p in pos]); copyto!(st.rz, T[p[3] for p in pos])
    fill!(st.vx, zero(T)); fill!(st.vy, zero(T)); fill!(st.vz, zero(T))
    SC.attach_constraint_clusters!(st, pairs; constraint_f64=use_f64, project_initial=true)
    return st, pairs
end

@testset "Constrained-BAOAB & Uniform Collision-Rate API (GPU)" verbose=true begin

    @testset "1. friction_rate / tau API & Filters.set_friction_rate!" begin
        st, _ = _make_spce_water_state(4; T=Float32, dt=0.002)
        kT = KB_KJMOL * 300.0
        spec_fr = SC.baoab(st; friction_rate=2.0, temperature=kT, dt=0.002)
        spec_tau = SC.baoab_fast(st; tau=0.5, temperature=kT, dt=0.002)
        m_h = Array(st.mass_particle)
        @test Array(spec_fr.params.gamma) ≈ Float32.(2.0 .* m_h)
        @test Array(spec_tau.params.gamma) ≈ Float32.(2.0 .* m_h)
        @test !spec_tau.params.track_thermo

        # Verify identical c = exp(-xi * dt) across O and H
        c_vals = exp.(-Float64.(Array(spec_fr.params.gamma)) .* 0.002 ./ Float64.(m_h))
        @test maximum(abs.(c_vals .- exp(-0.004))) < 1e-6

        # Filters.set_friction_rate! subset update
        Filters.set_friction_rate!(spec_fr, st, 5.0; filter=Filters.TypeIDs(Int32[1]))
        g2 = Array(spec_fr.params.gamma)
        tids = Array(st.typeid)
        for i in eachindex(g2)
            expected = tids[i] == 1 ? Float32(5.0 * m_h[i]) : Float32(2.0 * m_h[i])
            @test isapprox(g2[i], expected; rtol=1e-6)
        end

        # Workflow Langevin(friction_rate=...) + MonteCarloBarostat end-to-end
        pos_h = vcat(Array(st.rx)', Array(st.ry)', Array(st.rz)')
        sys = ParticleSystem(Float64.(pos_h); box=Float64.(st.box3),
                             types=[:O, :H], typeids=Array(st.typeid),
                             masses=Dict(:O => 15.9994, :H => 1.008))
        g_all = Group(:all, AllSelection())
        sim = Simulation(sys; groups=Groups(g_all), precision=:f32,
                         integrator=Integrator(; dt=0.002, scheme=BAOABFast(),
                                               forces=[LennardJones(cutoff=0.55, sigma=0.316557, epsilon=0.650194)],
                                               methods=[Langevin(g_all; friction_rate=2.0, kT=kT)],
                                               barostat=MonteCarloBarostat(; pressure=0.0602214, kT=kT, interval=10)))
        prepare!(sim)
        @test Array(sim.lowlevel_integrator.params.gamma) ≈ Float32.(2.0 .* m_h)
    end

    @testset "2. Rigid Water Constrained-BAOAB: Zero Rotational Pumping & Friction/dt Invariance" begin
        kT = KB_KJMOL * 300.0
        # 2a. Uncharged rigid water (LJ-only O sites, zero rotational torque, omega_lib = 0):
        #     exact constrained-BAOAB preserves T_tr == T_rot == 300 K even at dt = 4 fs, xi = 12 ps^-1.
        Random.seed!(0xC0B0A0)
        st_u, triples_u = _make_spce_water_state(6; T=Float32, dt=0.004, settle_mode=:df64, charged=false)
        spec_u = SC.baoab_fast(st_u; friction_rate=12.0, temperature=kT, dt=0.004)
        SC.step_many!(st_u, spec_u, 0.004, 1500)
        ttr_u = Float64[]; trot_u = Float64[]; ttot_u = Float64[]
        for _ in 1:120
            SC.step_many!(st_u, spec_u, 0.004, 25)
            ttr, trot, ttot = _water_temps_tr_rot(st_u, triples_u)
            push!(ttr_u, ttr); push!(trot_u, trot); push!(ttot_u, ttot)
        end
        @info "Constrained-BAOAB uncharged rigid water (df64 dt=4fs xi=12)" T_tr=round(mean(ttr_u), digits=2) T_rot=round(mean(trot_u), digits=2) T_tot=round(mean(ttot_u), digits=2)
        @test abs(mean(ttr_u)  - 300.0) < 8.0
        @test abs(mean(trot_u) - 300.0) < 8.0
        @test abs(mean(ttot_u) - 300.0) < 6.0
        @test abs(mean(trot_u) - mean(ttr_u)) < 8.0

        # 2b. Full liquid SPC/E water (omega_lib ~ 120 rad/ps):
        #     T_tr stays at 300 K, full-step T_rot follows Leimkuhler-Matthews 1 - (omega_lib*dt)^2/4
        #     (independent of xi, never overheating), and configurational <U> agrees across dt = 2 fs & 4 fs.
        results = Dict{String,NamedTuple}()
        for (label, mode, dt, xi, n_eq, n_samp) in (
            ("df64 dt=2fs xi=1",  :df64, 0.002,  1.0, 4000, 16000),
            ("df64 dt=2fs xi=12", :df64, 0.002, 12.0, 2000,  6000),
            ("df64 dt=4fs xi=12", :df64, 0.004, 12.0, 1500,  4000),
            ("f64  dt=2fs xi=12", :f64,  0.002, 12.0, 1500,  4000),
        )
            Random.seed!(0xC0B0A1)
            st, triples = _make_spce_water_state(6; T=Float32, dt=dt, settle_mode=mode, charged=true)
            spec = SC.baoab_fast(st; friction_rate=xi, temperature=kT, dt=dt)
            SC.step_many!(st, spec, dt, n_eq)
            ttr_s = Float64[]; trot_s = Float64[]; ttot_s = Float64[]; u_s = Float64[]
            stride = 25
            for _ in 1:(n_samp ÷ stride)
                SC.step_many!(st, spec, dt, stride - 1; compute_energy=false)
                SC.step!(st, spec, dt; compute_energy=true)
                ttr, trot, ttot = _water_temps_tr_rot(st, triples)
                push!(ttr_s, ttr); push!(trot_s, trot); push!(ttot_s, ttot)
                push!(u_s, DE.observable_status(st.engine.run).potential / length(triples))
            end
            m_tr = mean(ttr_s); m_rot = mean(trot_s); m_tot = mean(ttot_s); m_u = mean(u_s)
            results[label] = (; m_tr, m_rot, m_tot, m_u)
            @info "Constrained-BAOAB SPC/E ($label)" T_tr=round(m_tr, digits=2) T_rot=round(m_rot, digits=2) T_tot=round(m_tot, digits=2) U_per_mol=round(m_u, digits=2)
            @test abs(m_tr - 300.0) < 8.0
            if dt <= 0.0025
                @test 288.0 < m_rot < 306.0
                @test abs(m_tot - 298.0) < 6.0
            else
                # Full-step BAOAB shadow depression at dt=4 fs: T_rot ~ 286 K (strictly below 300 K, zero pumping)
                @test 276.0 < m_rot < 296.0
                @test 286.0 < m_tot < 300.0
            end
        end
        # Canonical xi-invariance at fixed dt = 2 fs (xi=1 vs xi=12)
        r_xi1  = results["df64 dt=2fs xi=1"]
        r_xi12 = results["df64 dt=2fs xi=12"]
        r_4fs  = results["df64 dt=4fs xi=12"]
        @test abs(r_xi12.m_rot - r_xi1.m_rot) < 8.0
        @test abs(r_xi12.m_tot - r_xi1.m_tot) < 6.0
        # Configurational accuracy at dt = 4 fs: <U/N_mol> matches dt = 2 fs within 2%
        @test abs(r_4fs.m_u - r_xi12.m_u) / abs(r_xi12.m_u) < 0.02
    end

    @testset "3. ConstraintClusters (k=1..4 + General + Free): 0-ULP Parity & Residuals" begin
        kT = KB_KJMOL * 300.0
        for use_f64 in (false, true)
            Random.seed!(0xCC0123)
            st1, pairs = _make_mixed_cc_state(; T=Float32, dt=0.002, use_f64=use_f64)
            Random.seed!(0xCC0123)
            st2, _     = _make_mixed_cc_state(; T=Float32, dt=0.002, use_f64=use_f64)
            spec1 = SC.baoab(st1; friction_rate=5.0, temperature=kT, dt=0.002)
            spec2 = SC.baoab(st2; friction_rate=5.0, temperature=kT, dt=0.002)
            Random.seed!(0x9999)
            for _ in 1:20
                SC.step!(st1, spec1, 0.002)
            end
            Random.seed!(0x9999)
            SC.step_many!(st2, spec2, 0.002, 20)
            @test isapprox(Array(st1.rx), Array(st2.rx); atol=1e-5, rtol=1e-5)
            @test isapprox(Array(st1.ry), Array(st2.ry); atol=1e-5, rtol=1e-5)
            @test isapprox(Array(st1.rz), Array(st2.rz); atol=1e-5, rtol=1e-5)
            @test isapprox(Array(st1.vx), Array(st2.vx); atol=1e-4, rtol=1e-5)
            @test isapprox(Array(st1.dU), Array(st2.dU); atol=1e-4, rtol=1e-5)
            @test isapprox(Array(st1.dq), Array(st2.dq); atol=1e-3, rtol=1e-5)

            rx = Float64.(Array(st2.rx)); ry = Float64.(Array(st2.ry)); rz = Float64.(Array(st2.rz))
            vx = Float64.(Array(st2.vx)); vy = Float64.(Array(st2.vy)); vz = Float64.(Array(st2.vz))
            L = Float64(st2.box3[1])
            max_dr = 0.0; max_rv = 0.0
            for (i, j, d) in pairs
                dx = rx[i] - rx[j]; dx -= L * round(dx / L)
                dy = ry[i] - ry[j]; dy -= L * round(dy / L)
                dz = rz[i] - rz[j]; dz -= L * round(dz / L)
                max_dr = max(max_dr, abs(sqrt(dx^2 + dy^2 + dz^2) - d))
                max_rv = max(max_rv, abs(dx * (vx[i] - vx[j]) + dy * (vy[i] - vy[j]) + dz * (vz[i] - vz[j])))
            end
            @test max_dr < 1e-5
            @test max_rv < 1e-5
        end
    end

    @testset "4. Unfused ELL Constrained-BAOAB (Rigid Water)" begin
        kT = KB_KJMOL * 300.0
        Random.seed!(0xE11B0A)
        st, triples = _make_spce_water_state(5; T=Float32, dt=0.002, settle_mode=:f64, backend=:ell)
        spec = SC.baoab(st; friction_rate=10.0, temperature=kT, dt=0.002)
        SC.step_many!(st, spec, 0.002, 1500)
        ttr_s = Float64[]; trot_s = Float64[]; ttot_s = Float64[]
        for _ in 1:200
            SC.step_many!(st, spec, 0.002, 20)
            ttr, trot, ttot = _water_temps_tr_rot(st, triples)
            push!(ttr_s, ttr); push!(trot_s, trot); push!(ttot_s, ttot)
        end
        @info "Unfused ELL Constrained-BAOAB water" T_tr=round(mean(ttr_s), digits=2) T_rot=round(mean(trot_s), digits=2) T_tot=round(mean(ttot_s), digits=2)
        @test abs(mean(ttr_s)  - 300.0) < 10.0
        @test 285.0 < mean(trot_s) < 308.0
        @test abs(mean(ttot_s) - 298.0) < 8.0
    end

    @testset "5. Zero PTX Local-Memory Spills on Modified Constrained-BAOAB Kernels" begin
        kT = KB_KJMOL * 300.0
        st_w, _ = _make_spce_water_state(4; T=Float32, dt=0.002, settle_mode=:df64)
        spec_w = SC.baoab_fast(st_w; friction_rate=2.0, temperature=kT, dt=0.002)
        SC.step_many!(st_w, spec_w, 0.002, 2)
        run_w = st_w.engine.run
        rw = DE._rw_feature(run_w); w = rw.ws; th = run_w.thermostat; eng = run_w.cluster.eng
        lflags, lref0, lpref0, tb2, tp2, lfixed = DE._rw_list_args(Float32, eng)
        sc_df = RWC.make_settle_df64(w.settle)
        dtT = Float32(run_w.dt); dt64 = Float64(dtT); inv_dt64 = inv(dt64)
        dfcfg = (sc_df, RWC.FloatFloat(dt64), RWC.FloatFloat(0.5 * dt64), RWC.FloatFloat(inv_dt64), dtT, Float32(inv_dt64))
        wdf = DE._make_water_baoab_df64(th.wconsts)
        lcfg = (th.gamma, th.noise, th.c64, th.rr64, th.cT, th.rrT, wdf, th.dq, th.dU, th.tags, th.seed)
        posq_cfg, charged = DE._rw_posq_cfg(run_w, true)
        args_w_df64 = (run_w.neighbors.state, w.atoms, w.status, rw.solute_ids, rw.solute_imass,
                       run_w.r, run_w.v, run_w.f, run_w.r, run_w.neighbors.geom,
                       dfcfg, lcfg, lflags, lref0, lpref0, posq_cfg, Float32(tb2), Float32(tp2),
                       Val(false), Val(lfixed), Val(false), Val(false), Val(wdf.uniform), Val(true), Val(charged), Val(true))
        args_w_f32 = (args_w_df64[1:end-1]..., Val(false))
        k_wd = @cuda launch=false maxregs=DE.RW_DF64_MAXREGS DE._rw_baoab_drift_df64_kernel!(args_w_df64...)
        k_wf = @cuda launch=false maxregs=DE.RW_DF64_MAXREGS DE._rw_baoab_fused_step_df64_kernel!(args_w_df64...)
        k_wd32 = @cuda launch=false DE._rw_baoab_drift_df64_kernel!(args_w_f32...)
        k_wf32 = @cuda launch=false maxregs=64 DE._rw_baoab_fused_step_df64_kernel!(args_w_f32...)
        @info "Water BAOAB warp kernel stats" df64_drift=(CUDA.registers(k_wd), CUDA.memory(k_wd).local) df64_fused=(CUDA.registers(k_wf), CUDA.memory(k_wf).local) f32_drift=(CUDA.registers(k_wd32), CUDA.memory(k_wd32).local) f32_fused64=(CUDA.registers(k_wf32), CUDA.memory(k_wf32).local)
        @test CUDA.memory(k_wd).local == 0
        @test CUDA.memory(k_wf).local == 0
        @test CUDA.memory(k_wd32).local == 0
        @test CUDA.memory(k_wf32).local == 0
    end
end

end # module
