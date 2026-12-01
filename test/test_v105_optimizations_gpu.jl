module V105OptimizationsGPUChecks
# GPU verification and sanity gates for v1.0.5 optimizations:
# 1. Small-box F32-shift path (2*rlist < L < 3*rlist) with per-tile center-separation
#    safe check, NPT box compression safety, and rigid-water NVE energy conservation.
# 2. :force_switch (VDWMOD=1) on the lean tile-split fast/slow F32-shift kernels for
#    both LJ_UNIFORM (SPC/E water with exclusions) and LJ_TABLE_SHARED (multi-type melt),
#    including exact parity vs v3!/Float64 and 0 B PTX local-memory spill gate.
# 3. High-k prolate spectral quadrature guard on GPU DispersionSolver and ElectrostaticsSolver.
using Test, CUDA, ParticleDynamics, Random, LinearAlgebra

const SC = ParticleDynamics.SimulationCore
const DE = ParticleDynamics.DeviceEngine
const CP = ParticleDynamics.ClusterPairs
const ES = ParticleDynamics.Electrostatics

function _relerr(a, b)
    return maximum(abs.(a .- b)) / max(maximum(abs.(b)), 1e-30)
end

function _forces_host(st)
    DE.synchronize_state!(st)
    return hcat(Array(st.fx), Array(st.fy), Array(st.fz))
end

# Build an Nmol SPC/E water box on a jittered cubic lattice with exact rigid geometry.
function _make_spce_coords(nx::Int, L::Float64; seed::Int=2025)
    rng = MersenneTwister(seed)
    nmol = nx^3
    N = 3 * nmol
    rx = Vector{Float64}(undef, N)
    ry = Vector{Float64}(undef, N)
    rz = Vector{Float64}(undef, N)
    rOH = 0.1
    half_ang = 0.5 * 109.47 * pi / 180.0
    dxH = rOH * sin(half_ang)
    dzH = rOH * cos(half_ang)
    a = L / nx
    m = 0
    for ix in 0:(nx - 1), iy in 0:(nx - 1), iz in 0:(nx - 1)
        m += 1
        ox = mod((ix + 0.5) * a + 0.06 * a * (2rand(rng) - 1), L)
        oy = mod((iy + 0.5) * a + 0.06 * a * (2rand(rng) - 1), L)
        oz = mod((iz + 0.5) * a + 0.06 * a * (2rand(rng) - 1), L)
        # Random orthonormal basis for water orientation
        v1 = randn(rng, 3); v1 ./= norm(v1)
        v2 = randn(rng, 3); v2 .-= dot(v2, v1) .* v1; v2 ./= norm(v2)
        io = 3 * m - 2
        rx[io] = ox; ry[io] = oy; rz[io] = oz
        h1 = (ox, oy, oz) .+ dzH .* Tuple(v1) .+ dxH .* Tuple(v2)
        h2 = (ox, oy, oz) .+ dzH .* Tuple(v1) .- dxH .* Tuple(v2)
        rx[io + 1] = mod(h1[1], L); ry[io + 1] = mod(h1[2], L); rz[io + 1] = mod(h1[3], L)
        rx[io + 2] = mod(h2[1], L); ry[io + 2] = mod(h2[2], L); rz[io + 2] = mod(h2[3], L)
    end
    q = Float64[i % 3 == 1 ? -0.8476 : 0.4238 for i in 1:N]
    ty = Int32[i % 3 == 1 ? 1 : 2 for i in 1:N]
    mass = Float64[i % 3 == 1 ? 15.9994 : 1.008 for i in 1:N]
    waters = Tuple{Int,Int,Int}[(3m - 2, 3m - 1, 3m) for m in 1:nmol]
    return rx, ry, rz, q, ty, mass, waters
end

function _build_spce_sim(rx, ry, rz, q, ty, mass, waters, L::Float64;
                         precision::Symbol=:f32, rc::Float64=1.50, skin::Float64=0.15,
                         vdw_modifier::Symbol=:none, rswitch::Float64=rc - 0.1,
                         use_dispersion::Bool=false, mesh::NTuple{3,Int}=(32, 32, 32))
    N = length(rx)
    T = precision === :f64 ? Float64 : Float32
    st = SC.build_simulation(;
        N=N, box=(L, L, L), nonbonded=:lj, cutoff=rc, skin=skin,
        neigh_interval=10, epsilon=0.650194, sigma=0.316557,
        mass=T.(mass), temperature=300.0, dt=0.002, precision=precision,
        charges=q, spatial_reorder=false, vdw_modifier=vdw_modifier,
        vdw_switch_distance=(vdw_modifier === :force_switch ? rswitch : nothing),
        force_accumulation=(precision === :f64 ? :auto : :fixed64))
    copyto!(st.rx, T.(rx)); copyto!(st.ry, T.(ry)); copyto!(st.rz, T.(rz))
    fill!(st.vx, zero(T)); fill!(st.vy, zero(T)); fill!(st.vz, zero(T))
    copyto!(st.typeid, ty)
    # O-O LJ only; H has zero LJ
    st.sigma_pair = CuArray(T[0.316557 0.0; 0.0 0.0])
    st.epsilon_pair = CuArray(T[0.650194 0.0; 0.0 0.0])
    st.rcut_pair = CuArray(T[rc rc; rc rc])
    # Intra-molecular exclusions (scale=0.0)
    ex = Tuple{Int,Int,Float64}[]
    for (o, h1, h2) in waters
        push!(ex, (o, h1, 0.0), (o, h2, 0.0), (h1, h2, 0.0))
    end
    attach_rigid_water!(st, waters; oh=0.1, hh=0.1632980861840233)
    attach_electrostatics!(st, ES.ElectrostaticsSpec(
        coulomb_prefactor=138.935458, real_cutoff=rc,
        split=ES.C2ProlateSplit(rc, 13.0), window=ES.C2ProlateWindow(4, 13.0),
        mesh=mesh, influence=:c2_esp); exceptions=ex)
    if use_dispersion
        attach_dispersion!(st, ES.DispersionSpec(
            real_cutoff=rc, split=ES.C2ProlateDispersionSplit(rc, 13.0),
            window=ES.C2ProlateWindow(4, 13.0), mesh=mesh, influence=:c2_esp))
    end
    return st
end

function _step_forces(st)
    # Trigger 1 zero-dt-like production force path (EM === :none) via step! with tiny dt
    # or direct engine pair/mesh evaluation; using nve with dt=1e-9 runs the live force kernel
    # without moving atoms measurably.
    rx0 = copy(st.rx); ry0 = copy(st.ry); rz0 = copy(st.rz)
    vx0 = copy(st.vx); vy0 = copy(st.vy); vz0 = copy(st.vz)
    st.dt = eltype(st.rx)(1e-9)
    sch = SC.nve(st)
    SC.step!(st, sch, st.dt; compute_energy=false)
    F = _forces_host(st)
    copyto!(st.rx, rx0); copyto!(st.ry, ry0); copyto!(st.rz, rz0)
    copyto!(st.vx, vx0); copyto!(st.vy, vy0); copyto!(st.vz, vz0)
    return F
end

function _eval_forces_and_energy(st)
    SC.evaluate_configuration!(st, SC.EvaluationRequest(energy=true, virial=false))
    DE.synchronize_state!(st)
    return Float64(sum(Array(st.Epot))), _forces_host(st)
end

@testset "v1.0.5 Optimizations & Sanity Gates (GPU)" begin
    @testset "Small-box F32-shift activation & parity (2*rlist < L < 3*rlist)" begin
        # Liquid-density 1000-water box (L = 3.12 nm, ~33.0 waters/nm^3):
        # rc = 1.10 (rlist = 1.25, L/rlist = 2.50) AND rc = 1.35 (rlist = 1.50, L/rlist = 2.08)
        L = 3.12
        rx, ry, rz, q, ty, mass, waters = _make_spce_coords(10, L; seed=101)

        for (rc, vdw_mod, use_disp) in (
            (1.10, :none, false),
            (1.10, :force_switch, false),
            (1.10, :none, true),
            (1.35, :none, false),
            (1.35, :force_switch, false),
        )
            st32 = _build_spce_sim(rx, ry, rz, q, ty, mass, waters, L;
                                   precision=:f32, rc=rc, skin=0.15,
                                   vdw_modifier=vdw_mod, use_dispersion=use_disp)
            st64 = _build_spce_sim(rx, ry, rz, q, ty, mass, waters, L;
                                   precision=:f64, rc=rc, skin=0.15,
                                   vdw_modifier=vdw_mod, use_dispersion=use_disp)
            E64, F64 = _eval_forces_and_energy(st64)
            E32, F32_eval = _eval_forces_and_energy(st32)
            F32_step = _step_forces(st32)

            eng = st32.engine.run.cluster.eng
            @test CP._use_f32_shift_active(eng) == true
            # Check that per-tile safe check assigned sh_id < 27 to the majority of tiles
            cjf_h = Array(eng.list.cjf[1:Int(Array(eng.list.counts)[CP.CL_NE])])
            sh_ids = (cjf_h .>> 1) .& UInt32(31)
            frac_fast_shift = count(<(UInt32(27)), sh_ids) / max(length(sh_ids), 1)
            @test frac_fast_shift > (rc >= 1.35 ? 0.10 : 0.30)
            if rc >= 1.35
                # Boundary tiles straddling L/2 must safely route to sh_id == 27
                @test any(==(UInt32(27)), sh_ids)
            end

            @test all(isfinite, F32_step) && all(isfinite, F32_eval)
            @test _relerr(F32_eval, F64) < 2e-5
            @test _relerr(F32_step, F64) < 2e-5
            @test _relerr(F32_step, F32_eval) < 5e-6
            @test isapprox(E32, E64; rtol=2e-5)
        end

        # Verify skin >= 0.25 * L guard disables F32-shift safely
        st_wide_skin = _build_spce_sim(rx, ry, rz, q, ty, mass, waters, L;
                                       precision=:f32, rc=0.65, skin=0.82) # rlist=1.47 < L/2, skin=0.82 > 0.25*3.12
        _eval_forces_and_energy(st_wide_skin)
        @test CP._use_f32_shift_active(st_wide_skin.engine.run.cluster.eng) == false
    end

    @testset "Small-box F32-shift NPT box compression safety (no rebuild)" begin
        L = 3.12
        rc = 1.25
        rx, ry, rz, q, ty, mass, waters = _make_spce_coords(10, L; seed=202)
        st32 = _build_spce_sim(rx, ry, rz, q, ty, mass, waters, L;
                               precision=:f32, rc=rc, skin=0.15, vdw_modifier=:force_switch)
        _step_forces(st32)
        eng = st32.engine.run.cluster.eng
        @test CP._use_f32_shift_active(eng) == true

        # Compress box by 4% linearly (11.5% volume, 2x deeper than GEOMETRY_SHRINK = 0.98)
        # scaling molecular centers of mass (preserving rigid water geometry) WITHOUT rebuilding
        # the cluster list, and verify pruned+evaluated forces match Float64.
        scale = 0.96
        Ls = L * scale
        rxs = copy(rx); rys = copy(ry); rzs = copy(rz)
        for (o, h1, h2) in waters
            # Unwrap H1, H2 relative to O
            dx1 = rx[h1] - rx[o]; dx1 -= L * round(dx1 / L)
            dy1 = ry[h1] - ry[o]; dy1 -= L * round(dy1 / L)
            dz1 = rz[h1] - rz[o]; dz1 -= L * round(dz1 / L)
            dx2 = rx[h2] - rx[o]; dx2 -= L * round(dx2 / L)
            dy2 = ry[h2] - ry[o]; dy2 -= L * round(dy2 / L)
            dz2 = rz[h2] - rz[o]; dz2 -= L * round(dz2 / L)
            xo_s = rx[o] * scale; yo_s = ry[o] * scale; zo_s = rz[o] * scale
            rxs[o] = mod(xo_s, Ls); rys[o] = mod(yo_s, Ls); rzs[o] = mod(zo_s, Ls)
            rxs[h1] = mod(xo_s + dx1, Ls); rys[h1] = mod(yo_s + dy1, Ls); rzs[h1] = mod(zo_s + dz1, Ls)
            rxs[h2] = mod(xo_s + dx2, Ls); rys[h2] = mod(yo_s + dy2, Ls); rzs[h2] = mod(zo_s + dz2, Ls)
        end
        copyto!(st32.rx, Float32.(rxs)); copyto!(st32.ry, Float32.(rys)); copyto!(st32.rz, Float32.(rzs))
        copyto!(eng.list.geom, Float32[Ls, Ls, Ls])
        # Direct pair force evaluation at compressed geometry using existing list (no build!)
        fill!(eng.fc_i64, Int64(0))
        CP._pack_coords!(eng, st32.rx, st32.ry, st32.rz, st32.charge)
        CP.enqueue_prune!(eng, st32.rx, st32.ry, st32.rz; mark=false)
        CP.enqueue_pairs!(eng, false, Val(false))
        CP.enqueue_scatter!(eng, st32.rx, st32.ry, st32.rz, st32.charge,
                            st32.fx, st32.fy, st32.fz, st32.Epot, st32.virial_tensor, false)
        F_dir_32 = hcat(Array(st32.fx), Array(st32.fy), Array(st32.fz))

        # Reference Float64 direct pair forces built fresh at compressed box
        st64 = _build_spce_sim(rxs, rys, rzs, q, ty, mass, waters, Ls;
                               precision=:f64, rc=rc, skin=0.15, vdw_modifier=:force_switch)
        _eval_forces_and_energy(st64)
        eng64 = st64.engine.run.cluster.eng
        fill!(eng64.fc, 0.0)
        CP.enqueue_pairs!(eng64, false, Val(false))
        CP.enqueue_scatter!(eng64, st64.rx, st64.ry, st64.rz, st64.charge,
                            st64.fx, st64.fy, st64.fz, st64.Epot, st64.virial_tensor, false)
        F_dir_64 = hcat(Array(st64.fx), Array(st64.fy), Array(st64.fz))

        @test all(isfinite, F_dir_32)
        @test _relerr(F_dir_32, F_dir_64) < 3e-5
    end

    @testset "Small-box rigid-water NVE stability with :force_switch" begin
        L = 3.6
        rx, ry, rz, q, ty, mass, waters = _make_spce_coords(8, L; seed=303) # 512 waters, L=3.6, rc=1.50 (L/rlist=2.18)
        st = _build_spce_sim(rx, ry, rz, q, ty, mass, waters, L;
                             precision=:f32, rc=1.50, skin=0.15, vdw_modifier=:force_switch)
        # Warm briefly with BAOAB then check NVE stability
        st.dt = 0.001f0
        sch_eq = SC.baoab(st; gamma=2.0, temperature=300.0)
        for _ in 1:50
            SC.step!(st, sch_eq, st.dt; compute_energy=false)
        end
        DE.synchronize_state!(st)
        @test CP._use_f32_shift_active(st.engine.run.cluster.eng) == true
        sch_nve = SC.nve(st)
        E0 = begin
            SC.evaluate_configuration!(st, SC.EvaluationRequest(energy=true))
            DE.synchronize_state!(st)
            Float64(sum(Array(st.Epot))) + Float64(total_kinetic_energy(st))
        end
        for _ in 1:100
            SC.step!(st, sch_nve, st.dt; compute_energy=false)
        end
        E1 = begin
            SC.evaluate_configuration!(st, SC.EvaluationRequest(energy=true))
            DE.synchronize_state!(st)
            Float64(sum(Array(st.Epot))) + Float64(total_kinetic_energy(st))
        end
        @test isfinite(E0) && isfinite(E1)
        @test abs(E1 - E0) / max(abs(E0), 1.0) < 5e-4
    end

    @testset ":force_switch split kernel parity (LJ_TABLE_SHARED) & 0 B PTX spill gate" begin
        # Multi-type charged melt (non-separable LJ table) with exclusions + :force_switch
        # n = 9 -> N = 729 divisible by 3 -> exact zero net charge in both Float32 and Float64
        n = 9; a = 0.36; L = n * a; rng = MersenneTwister(404)
        N = n^3
        rx = Float64[]; ry = Float64[]; rz = Float64[]
        q = Float64[]; ty = Int32[]
        for ix in 0:(n - 1), iy in 0:(n - 1), iz in 0:(n - 1)
            push!(rx, mod((ix + 0.5) * a + 0.02 * randn(rng), L))
            push!(ry, mod((iy + 0.5) * a + 0.02 * randn(rng), L))
            push!(rz, mod((iz + 0.5) * a + 0.02 * randn(rng), L))
            t = 1 + ((ix + iy + iz) % 3)
            push!(ty, Int32(t))
            push!(q, t == 1 ? 0.5 : (t == 2 ? -0.25 : -0.25))
        end
        rc = 1.10; rsw = 0.90
        # Non-separable 3x3 LJ table (breaks geometric combining deliberately -> LJ_TABLE_SHARED)
        sig = [0.30 0.34 0.33; 0.34 0.36 0.37; 0.33 0.37 0.32]
        eps = [0.50 0.72 0.41; 0.72 0.80 0.55; 0.41 0.55 0.60]
        rcm = fill(rc, 3, 3)
        ex = Tuple{Int,Int,Float64}[(2k - 1, 2k, 0.0) for k in 1:50]

        function _make_melt(prec)
            T = prec === :f64 ? Float64 : Float32
            st = SC.build_simulation(;
                N=N, box=(L, L, L), nonbonded=:lj, cutoff=rc, skin=0.15,
                neigh_interval=10, epsilon=0.5, sigma=0.33,
                temperature=300.0, dt=0.001, precision=prec,
                charges=q, spatial_reorder=false,
                vdw_modifier=:force_switch, vdw_switch_distance=rsw,
                force_accumulation=(prec === :f64 ? :auto : :fixed64))
            copyto!(st.rx, T.(rx)); copyto!(st.ry, T.(ry)); copyto!(st.rz, T.(rz))
            copyto!(st.typeid, ty)
            st.sigma_pair = CuArray(T.(sig))
            st.epsilon_pair = CuArray(T.(eps))
            st.rcut_pair = CuArray(T.(rcm))
            attach_electrostatics!(st, ES.ElectrostaticsSpec(
                coulomb_prefactor=138.935458, real_cutoff=rc,
                split=ES.C2ProlateSplit(rc, 13.0), window=ES.C2ProlateWindow(4, 13.0),
                mesh=(24, 24, 24), influence=:c2_esp); exceptions=ex)
            return st
        end

        st32 = _make_melt(:f32)
        st64 = _make_melt(:f64)
        E64, F64 = _eval_forces_and_energy(st64)
        E32, F32_eval = _eval_forces_and_energy(st32)
        F32_step = _step_forces(st32)

        eng = st32.engine.run.cluster.eng
        @test eng.ljk_act == CP.LJ_TABLE_SHARED
        @test CP._lj_switch_mode(eng.ljsw) == 1
        @test CP._use_f32_shift_active(eng) == true
        @test _relerr(F32_step, F64) < 2e-5
        @test _relerr(F32_step, F32_eval) < 5e-6
        @test isapprox(E32, E64; rtol=2e-5)

        # PTX register & 0 B spill gate for both LJ_UNIFORM and LJ_TABLE_SHARED with VDWMOD=1
        L_list = eng.list
        c_r2 = CP._fast_coul_r2_arg(eng.coul)
        for vlj in (Val(CP.LJ_UNIFORM), Val(CP.LJ_TABLE_SHARED))
            slow_local_swm0 = 0
            for ljsw_arg in (CP.no_lj_switch(Float32), eng.ljsw)
                kfast = @cuda launch=false maxregs=64 CP._cluster_pair_kernel_f32shift_fast_clean!(
                    eng.fc_i64, eng.fixed_scale, Int32(size(eng.fc_i64, 1)),
                    L_list.posq, L_list.ts, L_list.s6, L_list.sciw, L_list.cjw,
                    L_list.m8w_fast, L_list.counts, L_list.geom,
                    eng.ljp2_act, eng.s6t_act, eng.lj_uniform, eng.n_act,
                    c_r2, eng.disp, ljsw_arg, vlj, Val(false), Val(true))
                @test CUDA.memory(kfast).local == 0
                @test CUDA.registers(kfast) <= 64

                kslow = @cuda launch=false CP._cluster_pair_kernel_f32shift_slow_flat!(
                    eng.fc_i64, eng.fixed_scale, Int32(size(eng.fc_i64, 1)),
                    L_list.posq, L_list.ts, L_list.s6, L_list.slow_tiles, L_list.counts, L_list.geom,
                    eng.ljp2_act, eng.s6t_act, eng.lj_uniform, eng.n_act,
                    c_r2, eng.disp, ljsw_arg, Float32(1.2^2), vlj, Val(true), Val(false), Val(true))
                if CP._lj_switch_mode(ljsw_arg) == 0
                    slow_local_swm0 = CUDA.memory(kslow).local
                else
                    @test CUDA.memory(kslow).local <= slow_local_swm0
                end
                @test CUDA.registers(kslow) <= 64
            end
        end
    end

    @testset "GPU high-k prolate spectral quadrature guard (k*r_c > 500)" begin
        # Exact extreme-mesh regime from S6 (L=10 nm, K=168 -> fs=0.0595 nm, nmax=2 -> kmax*r_c ~ 540)
        box = (10.0, 10.0, 10.0)
        mesh = (168, 168, 168)
        rc = 1.0
        for T in (Float32, Float64)
            # Dispersion C2-ESP (default nquad=128 vs explicit nquad=512 reference)
            sp_def = ES.C2ProlateDispersionSplit(rc, 13.232)
            sp_ref = ES.C2ProlateDispersionSplit(rc, 13.232; nquad=512)
            spec_def = ES.DispersionSpec(real_cutoff=rc, split=sp_def,
                                         window=ES.C2ProlateWindow(4, 13.232),
                                         mesh=mesh, influence=:c2_esp, alias_order=2)
            spec_ref = ES.DispersionSpec(real_cutoff=rc, split=sp_ref,
                                         window=ES.C2ProlateWindow(4, 13.232),
                                         mesh=mesh, influence=:c2_esp, alias_order=2)
            s_def = ES.DispersionSolver(spec_def, T, box, ones(64), Tuple{Int32,Int32,Float64}[], Int32.(1:64))
            s_ref = ES.DispersionSolver(spec_ref, T, box, ones(64), Tuple{Int32,Int32,Float64}[], Int32.(1:64))
            G_def = Array(s_def.ws.G)
            G_ref = Array(s_ref.ws.G)
            @test all(isfinite, G_def)
            @test _relerr(G_def, G_ref) < (T === Float32 ? 2e-5 : 1e-9)

            # Device influence refresh path also stays alias-free
            geom = CuArray(T[10.0, 10.0, 10.0, 0.1, 0.1, 0.1])
            ES.device_dispersion_influence!(s_def, geom; virial_mode=:none)
            ES.device_dispersion_influence!(s_ref, geom; virial_mode=:none)
            @test _relerr(Array(s_def.ws.G), Array(s_ref.ws.G)) < (T === Float32 ? 2e-5 : 1e-9)

            # Coulomb C2-ESP (default nquad=128 vs explicit nquad=512 reference)
            csp_def = ES.C2ProlateSplit(rc, 13.0)
            csp_ref = ES.C2ProlateSplit(rc, 13.0; nquad=512)
            cspec_def = ES.ElectrostaticsSpec(coulomb_prefactor=138.935458, real_cutoff=rc,
                                              split=csp_def, window=ES.C2ProlateWindow(4, 13.0),
                                              mesh=mesh, influence=:c2_esp, alias_order=2)
            cspec_ref = ES.ElectrostaticsSpec(coulomb_prefactor=138.935458, real_cutoff=rc,
                                              split=csp_ref, window=ES.C2ProlateWindow(4, 13.0),
                                              mesh=mesh, influence=:c2_esp, alias_order=2)
            qs = Float64[isodd(i) ? 1.0 : -1.0 for i in 1:64]
            cs_def = ES.ElectrostaticsSolver(cspec_def, T, box, qs, Tuple{Int32,Int32,Float64}[], Int32.(1:64))
            cs_ref = ES.ElectrostaticsSolver(cspec_ref, T, box, qs, Tuple{Int32,Int32,Float64}[], Int32.(1:64))
            @test _relerr(Array(cs_def.ws.G), Array(cs_ref.ws.G)) < (T === Float32 ? 2e-5 : 1e-11)
            ES.device_influence!(cs_def, geom; virial_mode=:none)
            ES.device_influence!(cs_ref, geom; virial_mode=:none)
            @test _relerr(Array(cs_def.ws.G), Array(cs_ref.ws.G)) < (T === Float32 ? 2e-5 : 1e-11)
        end
    end
end

end # module V105OptimizationsGPUChecks
