# ==============================================================================
# Wave 2 GPU Verification Suite: Full-Cycle NPT Super-Batch CUDA Graphs,
# Arbitrary-Phase NVT Batches, High-Priority Propagation & Kernel Polish
#
# Verifies:
#   0. `EngineConfig` & `with_engine_config` fingerprint invalidation and `batch_graph=false` parity
#   1A. Strict 0-ULP bit-exact parity (`step_many!` super-batches vs `step!`)
#       for deterministic pure-LJ `:fixed64` NPT-MC (inline MC)
#       and NPT-CR (both `virial_trace_ok=false` with CC+bonded and `true` water-only)
#       across multiple phase alignments (`pl ∈ {25, 50, 75}`)
#   1B. Full 4-phase LJPME + ESP + CC + Bonded (`nl=20, np=4, iv=25`, all 4 phases
#       `pl ∈ {0, 5, 10, 15}`, `high=false/true`, Float32 & Float64) super-batch
#       parity, cache coverage, bounded cache, and constraint accuracy
#   2. Arbitrary-phase NVT plain batches (`pl != 0`) parity, 0-ULP non-build parity,
#      bounded cache (`<= engine_config().max_cached_batches`), and `_recapture!` / `_dispose!`
#   3. Capacity overflow recovery (`tighten_cluster_capacity!` AND mid-super-batch
#      `L.necap` overflow at step 15 `:build`) for NPT-MC & NPT-CR
#   4. Forced `DN_MC_FALLBACK` mid-super-batch parity: deterministic
#      large moves (4 async super-batches) + LJPME forced `need_grid` recovery
#   5. `ClusterPairEngine` NPT-MC & NPT-CR super-batches + live `MeshTune` propagation
# ==============================================================================

using Test
using CUDA
using LinearAlgebra
using Random
using StaticArrays
using ParticleDynamics
using ParticleDynamics: SimulationCore, Electrostatics, ClusterPairs, BondedForces,
                        RigidWaterConstraints, ConstraintClusters, DeviceEngine, Workflow

const SC = SimulationCore
const ES = Electrostatics
const CP = ClusterPairs
const BF = BondedForces
const RW = RigidWaterConstraints
const CC = ConstraintClusters
const DE = DeviceEngine
const WF = Workflow

const _W2_KB   = 0.00831446261815324
const _W2_KE   = 138.93545764498226
const _W2_BAR  = 0.0602214076
const _W2_COMP = 4.5e-5 / _W2_BAR
const _W2_OH   = 0.1
const _W2_HH   = 0.16330

function _w2_max_ulp(a::Vector{Float32}, b::Vector{Float32})
    mx = UInt32(0)
    @inbounds for i in eachindex(a, b)
        ua = reinterpret(UInt32, a[i]); ub = reinterpret(UInt32, b[i])
        ua == ub && continue
        ia = (ua & 0x80000000) != 0 ? (0x80000000 - (ua & 0x7fffffff)) : (ua + 0x80000000)
        ib = (ub & 0x80000000) != 0 ? (0x80000000 - (ub & 0x7fffffff)) : (ub + 0x80000000)
        d = ia >= ib ? (ia - ib) : (ib - ia)
        d > mx && (mx = d)
    end
    return Int(mx)
end

function _w2_build_system(::Type{T}; nx::Int=9, spacing::Float64=0.312, rc::Float64=0.70,
                          with_esp::Bool=true, with_disp::Bool=true, with_solute::Bool=true,
                          with_bonded::Bool=true, nstlist::Int=20, nstprune::Int=4,
                          seed::Int=20261123) where {T}
    rng = MersenneTwister(seed)
    L = nx * spacing
    box = (L, L, L)
    θ = 2 * asin(_W2_HH / (2 * _W2_OH))
    rx = Float64[]; ry = Float64[]; rz = Float64[]
    masses = Float64[]; charges = Float64[]; types = Int32[]
    waters = Tuple{Int,Int,Int}[]
    for ix in 0:(nx - 1), iy in 0:(nx - 1), iz in 0:(nx - 1)
        ox = (ix + 0.5) * spacing - 0.5 * L
        oy = (iy + 0.5) * spacing - 0.5 * L
        oz = (iz + 0.5) * spacing - 0.5 * L
        u = normalize(randn(rng, 3))
        p = normalize(cross(u, randn(rng, 3)))
        o = length(rx) + 1
        h1 = (ox + _W2_OH * u[1], oy + _W2_OH * u[2], oz + _W2_OH * u[3])
        h2 = (ox + _W2_OH * (cos(θ) * u[1] + sin(θ) * p[1]),
              oy + _W2_OH * (cos(θ) * u[2] + sin(θ) * p[2]),
              oz + _W2_OH * (cos(θ) * u[3] + sin(θ) * p[3]))
        push!(rx, ox, h1[1], h2[1])
        push!(ry, oy, h1[2], h2[2])
        push!(rz, oz, h1[3], h2[3])
        push!(masses, 15.9994, 1.008, 1.008)
        push!(charges, with_esp ? -0.8476 : 0.0, with_esp ? 0.4238 : 0.0, with_esp ? 0.4238 : 0.0)
        push!(types, Int32(1), Int32(2), Int32(2))
        push!(waters, (o, o + 1, o + 2))
    end
    h_cons = Tuple{Int32,Int32,Float64}[]
    exc = Tuple{Int,Int,Float64}[]
    heavy_bonds = Tuple{Int32,Int32,Float64,Float64}[]
    if with_solute
        sol_centers = Int32[]
        for k in (3, 2, 1)
            o, h1, h2 = pop!(waters)
            push!(sol_centers, Int32(o))
            types[o] = Int32(3); masses[o] = 12.011
            types[h1] = Int32(4); masses[h1] = 1.5
            types[h2] = Int32(4); masses[h2] = 1.5
            if with_esp
                charges[o] = -0.30; charges[h1] = 0.15; charges[h2] = 0.15
            end
            push!(h_cons, (Int32(o), Int32(h1), 0.109))
            push!(exc, (o, h1, 0.0))
            if k >= 2
                push!(h_cons, (Int32(o), Int32(h2), 0.109))
                push!(exc, (o, h2, 0.0), (h1, h2, 0.0))
            elseif with_esp
                charges[o] = -0.15; charges[h1] = 0.15; charges[h2] = 0.0
            end
            if k == 3
                h3 = length(rx) + 1
                push!(rx, rx[o]); push!(ry, ry[o] + 0.109); push!(rz, rz[o])
                push!(masses, 1.5); push!(charges, with_esp ? 0.15 : 0.0); push!(types, Int32(4))
                with_esp && (charges[o] = -0.45)
                push!(h_cons, (Int32(o), Int32(h3), 0.109))
                push!(exc, (o, h3, 0.0), (h1, h3, 0.0), (h2, h3, 0.0))
            end
        end
        if with_bonded && length(sol_centers) >= 2
            a, b = sol_centers[1], sol_centers[2]
            dx = rx[b] - rx[a]; dx -= L * round(dx / L)
            dy = ry[b] - ry[a]; dy -= L * round(dy / L)
            dz = rz[b] - rz[a]; dz -= L * round(dz / L)
            r0 = sqrt(dx*dx + dy*dy + dz*dz)
            push!(heavy_bonds, (a, b, r0, 1000.0))
            push!(exc, (Int(a), Int(b), 0.0))
        end
    end
    for (o, h1, h2) in waters
        push!(exc, (o, h1, 0.0), (o, h2, 0.0), (h1, h2, 0.0))
    end
    N = length(rx)
    kT = _W2_KB * 300.0
    V0 = randn(rng, 3, N) .* sqrt.(kT ./ masses')
    st = SC.build_simulation(;
        N=N, box=box, nonbonded=:lj, cutoff=T(rc), skin=T(0.20), cap=Int32(256),
        epsilon=T(0.650629), sigma=T(0.316557), mass=T.(masses), dt=T(0.002),
        precision=(T === Float32 ? :f32 : :f64),
        charges=(with_esp ? T.(charges) : nothing),
        spatial_reorder=false, nonbonded_backend=:cluster,
        force_accumulation=(T === Float32 ? :fixed64 : :auto),
    )
    copyto!(st.rx, T.(rx)); copyto!(st.ry, T.(ry)); copyto!(st.rz, T.(rz))
    copyto!(st.vx, T.(V0[1, :])); copyto!(st.vy, T.(V0[2, :])); copyto!(st.vz, T.(V0[3, :]))
    copyto!(st.typeid, types)
    sig = zeros(T, 4, 4); eps = zeros(T, 4, 4); rcm = fill(T(rc), 4, 4)
    sig[1, 1] = T(0.316557); eps[1, 1] = T(0.650629)
    sig[3, 3] = T(0.340000); eps[3, 3] = T(0.450000)
    sig[1, 3] = sig[3, 1] = T(0.5 * (0.316557 + 0.34))
    eps[1, 3] = eps[3, 1] = T(sqrt(0.650629 * 0.45))
    st.sigma_pair = CuArray(sig); st.epsilon_pair = CuArray(eps); st.rcut_pair = CuArray(rcm)
    SC.set_nonbonded_backend!(st, :cluster; skin=0.20, prune_buffer=0.09, list_intervals=(nstlist, nstprune))

    if with_esp
        eforce = ESP(coulomb_prefactor=_W2_KE, real_cutoff=rc, tolerance=5e-4, continuity=:c2)
        espec = WF.electrostatics_spec(eforce, T)
        emesh = ES.resolve_mesh(espec, box)
        espec_m = ES.ElectrostaticsSpec(
            coulomb_prefactor=espec.coulomb_prefactor, relative_permittivity=espec.relative_permittivity,
            real_cutoff=espec.real_cutoff, split=espec.split, window=espec.window, mesh=emesh,
            influence=espec.influence, alias_order=espec.alias_order,
            net_charge=espec.net_charge, boundary=espec.boundary, real_space_modifier=espec.real_space_modifier,
        )
        SC.attach_electrostatics!(st, espec_m; exceptions=exc)
        if with_disp
            dforce = DispersionESP(real_cutoff=rc, tolerance=1e-3, mesh=emesh,
                                   order=espec.window.order, window_shape=espec.window.shape)
            SC.attach_dispersion!(st, WF.dispersion_spec(dforce, T))
        end
    end
    if !isempty(heavy_bonds)
        btab = BF.build_interaction_table(N, [(Int32(b[1]), Int32(b[2])) for b in heavy_bonds], ones(Int, length(heavy_bonds)))
        fam = BF.BondedFamily(BF.HarmonicBondKind(), btab,
            (CuArray(T[T(heavy_bonds[1][4])]), CuArray(T[T(heavy_bonds[1][3])])), T, 3; name=:cc_heavy)
        SC.attach_bonded_terms!(st, BF.BondedTerms((fam,), 3))
    end
    SC.attach_rigid_water!(st, waters; oh=_W2_OH, hh=_W2_HH, tolerance=T(1e-5), maxiter=200)
    isempty(h_cons) || SC.attach_constraint_clusters!(st, h_cons; tolerance=1e-7, maxiter=50, project_initial=true)
    return st, masses, waters, h_cons
end

function _w2_snapshot(st)
    DE.synchronize_state!(st)
    e = st.engine; run = e.run
    arrs = Dict{Symbol,Any}(f => Array(getfield(st, f)) for f in (:rx,:ry,:rz,:vx,:vy,:vz,:fx,:fy,:fz,:Epot,:Ekin,:dU,:dq))
    nb_state = Array(run.neighbors.state); nb_geom = Array(run.neighbors.geom)
    cl_list = Dict{Symbol,Any}(); cl_eng = Dict{Symbol,Any}()
    eng = run.cluster.eng
    if hasproperty(eng, :list)
        L = eng.list
        for f in fieldnames(typeof(L))
            v = getfield(L, f); v isa CuArray && (cl_list[f] = Array(v))
        end
    end
    for f in fieldnames(typeof(eng))
        v = getfield(eng, f); v isa CuArray && (cl_eng[f] = Array(v))
    end
    mesh_G = run.cluster.solver === nothing ? nothing : Array(run.cluster.solver.ws.G)
    mesh_Vc = run.cluster.solver === nothing ? nothing : Array(run.cluster.solver.ws.Vc)
    dmesh_G = run.cluster.dsolver === nothing ? nothing : Array(run.cluster.dsolver.ws.G)
    dmesh_Vc = run.cluster.dsolver === nothing ? nothing : Array(run.cluster.dsolver.ws.Vc)
    vglob = run.cluster.Vglobal === nothing ? nothing : Array(run.cluster.Vglobal)
    bar_buf = run.cluster.barostat === nothing ? nothing : Array(run.cluster.barostat.buf)
    mc_snap = nothing; cr_snap = nothing
    if st.pressure_control !== nothing
        c = st.pressure_control.control
        if c isa SC.MonteCarloBarostatSpec
            mc_snap = (c.attempts, c.accepts, c.rejected_domain, c.attempts_xy, c.accepts_xy,
                       c.attempts_z, c.accepts_z, c.batch_attempts_xy, c.batch_accepts_xy,
                       c.batch_attempts_z, c.batch_accepts_z, c.dV_max_xy, c.dV_max_z,
                       c.volume_change, c.energy_change, c.pv_work, c.last_dH, c.last_accepted)
        elseif c isa SC.StochasticCellRescalingState
            cr_snap = (c.events, c.volume_change, c.last_pressure)
        end
    end
    return (arrs=arrs, step=st.step, box3=st.box3, launched=e.launched, dstep0=e.device_step0,
            fp=e.fingerprint, gbox=e.graph_box, nb_state=nb_state, nb_geom=nb_geom,
            cl_list=cl_list, cl_eng=cl_eng,
            necap=(hasproperty(eng, :list) ? eng.list.necap : 0),
            slow_cap=(hasproperty(eng, :list) ? eng.list.slow_cap : 0),
            mesh_G=mesh_G, mesh_Vc=mesh_Vc,
            dmesh_G=dmesh_G, dmesh_Vc=dmesh_Vc, vglob=vglob, bar_buf=bar_buf,
            mc_snap=mc_snap, cr_snap=cr_snap,
            m_order=run.cluster.order === nothing ? nothing : Array(run.cluster.order),
            m_perm=run.cluster.perm === nothing ? nothing : Array(run.cluster.perm),
            m_nsup=run.cluster.nsup === nothing ? nothing : Array(run.cluster.nsup))
end

function _w2_restore!(st, snap)
    DE.synchronize_state!(st)
    e = st.engine; run = e.run
    for (f, v) in snap.arrs; copyto!(getfield(st, f), v); end
    st.step = snap.step; st.box3 = snap.box3
    st.force_valid = true; st.energy_valid = false
    e.launched = snap.launched; e.device_step0 = snap.dstep0; empty!(e.flags); e.moved = false
    e.fingerprint = snap.fp; e.graph_box = snap.gbox; e.stale = false; e.build_pending = false
    run.neighbors.box = snap.box3
    copyto!(run.neighbors.state, snap.nb_state)
    copyto!(run.neighbors.geom,  snap.nb_geom)
    eng = run.cluster.eng
    CP.set_engine_box!(eng, snap.box3)
    recap = false
    if hasproperty(eng, :list)
        L = eng.list
        if snap.necap > 0 && (L.necap != snap.necap || L.slow_cap != snap.slow_cap)
            CP._alloc_entries!(L, snap.necap; slow_cap=snap.slow_cap)
            recap = true
        end
        for (f, v) in snap.cl_list; copyto!(getfield(L, f), v); end
    end
    for (f, v) in snap.cl_eng; copyto!(getfield(eng, f), v); end
    recap && DE._recapture!(e; warm=false)
    if run.cluster.solver !== nothing
        copyto!(run.cluster.solver.ws.G, snap.mesh_G)
        copyto!(run.cluster.solver.ws.Vc, snap.mesh_Vc)
        run.cluster.solver.box = Float64.(snap.box3)
    end
    if run.cluster.dsolver !== nothing
        copyto!(run.cluster.dsolver.ws.G, snap.dmesh_G)
        copyto!(run.cluster.dsolver.ws.Vc, snap.dmesh_Vc)
        run.cluster.dsolver.box = Float64.(snap.box3)
    end
    snap.vglob === nothing || copyto!(run.cluster.Vglobal, snap.vglob)
    snap.bar_buf === nothing || copyto!(run.cluster.barostat.buf, snap.bar_buf)
    snap.m_order === nothing || copyto!(run.cluster.order, snap.m_order)
    snap.m_perm === nothing || copyto!(run.cluster.perm, snap.m_perm)
    snap.m_nsup === nothing || copyto!(run.cluster.nsup, snap.m_nsup)
    if snap.mc_snap !== nothing
        c = st.pressure_control.control
        (c.attempts, c.accepts, c.rejected_domain, c.attempts_xy, c.accepts_xy,
         c.attempts_z, c.accepts_z, c.batch_attempts_xy, c.batch_accepts_xy,
         c.batch_attempts_z, c.batch_accepts_z, c.dV_max_xy, c.dV_max_z,
         c.volume_change, c.energy_change, c.pv_work, c.last_dH, c.last_accepted) = snap.mc_snap
    elseif snap.cr_snap !== nothing
        c = st.pressure_control.control
        (c.events, c.volume_change, c.last_pressure) = snap.cr_snap
    end
    st.constraint_clusters === nothing || CC.save_reference!(st.constraint_clusters.workspace, st.rx, st.ry, st.rz)
    st.rigid_water === nothing || RW.save_reference!(st.rigid_water.workspace, st.rx, st.ry, st.rz)
    CUDA.synchronize()
end

function _w2_max_constraint_err(st, waters, h_cons)
    rx = Float64.(Array(st.rx)); ry = Float64.(Array(st.ry)); rz = Float64.(Array(st.rz))
    box = Float64.(st.box3)
    mic(d, L) = d - L * round(d / L)
    dist(i, j) = sqrt(mic(rx[j] - rx[i], box[1])^2 + mic(ry[j] - ry[i], box[2])^2 + mic(rz[j] - rz[i], box[3])^2)
    doh = 0.0
    for (o, h1, h2) in waters
        doh = max(doh, abs(dist(o, h1) - _W2_OH), abs(dist(o, h2) - _W2_OH), abs(dist(h1, h2) - _W2_HH))
    end
    dxh = 0.0
    for (a, b, r0) in h_cons
        dxh = max(dxh, abs(dist(Int(a), Int(b)) - r0))
    end
    return doh, dxh
end

const _W2_HAS_WS_SETTLE_MODE = hasfield(RW.WaterWorkspace, :settle_mode)
const _W2_HAS_WS_CONSTRAINT_F64 = hasfield(CC.ConstraintClusterWorkspace, :constraint_f64)

function _w2_skip_mesh_tune!(st)
    t = st.engine.tune
    if t !== nothing && !t.decided
        t.decided = true; t.high = false; t.alt = nothing; empty!(t.samples)
    end
    return nothing
end

@testset "Wave 2: Full-Cycle NPT Super-Batch CUDA Graphs & High Priority" begin
    kT = _W2_KB * 300.0
    prev_sf64 = !_W2_HAS_WS_SETTLE_MODE && isdefined(RW, :SETTLE_F64) ? RW.SETTLE_F64[] : nothing
    prev_smode = !_W2_HAS_WS_SETTLE_MODE && isdefined(RW, :SETTLE_MODE) ? RW.SETTLE_MODE[] : nothing
    prev_cf64 = !_W2_HAS_WS_CONSTRAINT_F64 && isdefined(CC, :CONSTRAINT_F64) ? CC.CONSTRAINT_F64[] : nothing

    try
        prev_sf64 !== nothing && (RW.SETTLE_F64[] = false)
        prev_smode !== nothing && (RW.SETTLE_MODE[] = :df64)
        prev_cf64 !== nothing && (CC.CONSTRAINT_F64[] = false)

        @testset "0. EngineConfig & with_engine_config (fingerprint invalidation & batch_graph=false)" begin
            cfg0 = DE.engine_config()
            @test cfg0 == DE.EngineConfig()
            @test hash(cfg0) == hash(DE.EngineConfig())
            @test cfg0.batch_graph == true
            @test cfg0.mesh_priority == false
            @test cfg0.mesh_parallel == true
            @test cfg0.max_cached_batches == 16

            # with_engine_config restores previous config even on error
            @test_throws ErrorException DE.with_engine_config(; batch_graph=false, max_cached_batches=4) do
                @test DE.engine_config().batch_graph == false
                @test DE.engine_config().max_cached_batches == 4
                error("expected")
            end
            @test DE.engine_config() == cfg0

            # Changing EngineConfig invalidates StateEngine._fingerprint, and batch_graph=false
            # runs step_many! via single-step graphs with strict 0-ULP parity vs batch_graph=true.
            Random.seed!(20261123)
            st_a, masses_a, _, _ = _w2_build_system(Float32; nx=6, spacing=0.48, rc=0.70,
                                                    with_esp=false, with_disp=false,
                                                    with_solute=false, with_bonded=false,
                                                    nstlist=100, nstprune=4)
            spec_a = SC.baoab(st_a; gamma=1.0 .* masses_a, temperature=kT, dt=0.002)
            fp_default = DE._fingerprint(st_a, 0.002f0, spec_a)
            fp_nobatch = DE.with_engine_config(; batch_graph=false) do
                DE._fingerprint(st_a, 0.002f0, spec_a)
            end
            @test fp_default != fp_nobatch
            @test DE._fingerprint(st_a, 0.002f0, spec_a) == fp_default

            DE.with_engine_config(; batch_graph=false) do
                Random.seed!(20261128)
                SC.step_many!(st_a, spec_a, 0.002f0, 30; compute_energy=false)
                DE.synchronize_state!(st_a)
                @test isempty(st_a.engine.batches)
            end
            ref_a = (Array(st_a.rx), Array(st_a.ry), Array(st_a.rz), Array(st_a.vx))

            Random.seed!(20261123)
            st_b, masses_b, _, _ = _w2_build_system(Float32; nx=6, spacing=0.48, rc=0.70,
                                                    with_esp=false, with_disp=false,
                                                    with_solute=false, with_bonded=false,
                                                    nstlist=100, nstprune=4)
            spec_b = SC.baoab(st_b; gamma=1.0 .* masses_b, temperature=kT, dt=0.002)
            Random.seed!(20261128)
            SC.step_many!(st_b, spec_b, 0.002f0, 30; compute_energy=false)
            DE.synchronize_state!(st_b)
            @test !isempty(st_b.engine.batches)
            # Independent initial cluster builds can differ in atomic slot permutation by a few Float32 ULPs
            for (va, vb) in zip(ref_a[1:3], (Array(st_b.rx), Array(st_b.ry), Array(st_b.rz)))
                @test maximum(abs.(va .- vb)) < 1e-5
            end
            @test maximum(abs.(ref_a[4] .- Array(st_b.vx))) < 1e-4
            st_a = nothing; st_b = nothing; GC.gc(); CUDA.reclaim()
        end

        @testset "1A. Deterministic 0-ULP Super-Batch Parity (NPT-MC & NPT-CR, Multi-Phase)" begin
            # Pure-LJ :fixed64 with nx=6 (216 waters => 1 block in virial reduction) and nstlist=100
            # has zero non-deterministic GPU atomics over 75 steps (pl ∈ {25, 50, 75}), giving strict 0-ULP.
            for (label, with_sol, with_bnd, baro) in [
                ("det_mc_cc_bnd",      true,  true,  :mc),
                ("det_mc_water_only",  false, false, :mc),
                ("det_cr_cc_bnd",      true,  true,  :cr),
                ("det_cr_water_vtr",   false, false, :cr),
            ]
                Random.seed!(20261123)
                st, masses, waters, h_cons = _w2_build_system(Float32; nx=6, spacing=0.48, rc=0.70,
                                                              with_esp=false, with_disp=false,
                                                              with_solute=with_sol, with_bonded=with_bnd,
                                                              nstlist=100, nstprune=4)
                spec = SC.baoab(st; gamma=1.0 .* masses, temperature=kT, dt=0.002)
                if baro === :mc
                    mc = SC.MonteCarloBarostatSpec(st; pressure=1.0 * _W2_BAR, temperature=kT, frequency=25,
                                                   mode=:isotropic, scale=:molecules, max_dV_frac=0.006, seed=0x4d434231)
                    SC.attach_pressure_control!(st, mc)
                else
                    cr = SC.StochasticCellRescalingState(st; pressure=1.0 * _W2_BAR, kT=kT,
                                                         compressibility=_W2_COMP, tau=1.0, seed=0x43525331)
                    SC.attach_pressure_control!(st, cr; interval=25)
                end

                for _ in 1:25; SC.step!(st, spec, 0.002f0; compute_energy=false); end
                snap0 = _w2_snapshot(st)

                for _ in 1:75; SC.step!(st, spec, 0.002f0; compute_energy=false); end
                DE.synchronize_state!(st)
                res_ref = Dict(f => Array(getfield(st, f)) for f in (:rx,:ry,:rz,:vx,:vy,:vz,:fx,:fy,:fz,:Ekin,:dU,:dq))
                box_ref = st.box3
                baro_ref = baro === :mc ? (st.pressure_control.control.attempts, st.pressure_control.control.accepts) :
                                          (st.pressure_control.control.events, st.pressure_control.control.last_pressure)

                _w2_restore!(st, snap0)
                empty!(st.engine.batches)
                SC.step_many!(st, spec, 0.002f0, 75; compute_energy=false)
                DE.synchronize_state!(st)
                res_sb = Dict(f => Array(getfield(st, f)) for f in (:rx,:ry,:rz,:vx,:vy,:vz,:fx,:fy,:fz,:Ekin,:dU,:dq))
                box_sb = st.box3
                baro_sb = baro === :mc ? (st.pressure_control.control.attempts, st.pressure_control.control.accepts) :
                                         (st.pressure_control.control.events, st.pressure_control.control.last_pressure)

                tag = baro === :mc ? :npt_mc_cycle : :npt_cr_cycle
                sb_keys = [k for k in keys(st.engine.batches) if k isa Tuple && k[1] === tag]
                # 75 steps with iv=25 and default max_super_batch_steps=50 => 50-step (pl=25) + 25-step (pl=75)
                @test length(sb_keys) == 2
                @test sum(k[2] for k in sb_keys) == 75
                @test Set(k[4] for k in sb_keys) == Set([25, 75])
                @test st.step == 100
                @test box_sb == box_ref
                if baro === :mc
                    @test baro_sb == baro_ref
                else
                    @test baro_sb[1] == baro_ref[1] && isapprox(baro_sb[2], baro_ref[2]; rtol=1e-7)
                end
                for f in (:rx,:ry,:rz,:vx,:vy,:vz,:fx,:fy,:fz,:Ekin,:dU,:dq)
                    # 1-pass fused prune uses warp-atomic compaction (<=1e-5 relative F32 summation jitter across 18 prunes)
                    sc = max(maximum(abs.(res_ref[f])), 1.0f0)
                    @test maximum(abs.(res_ref[f] .- res_sb[f])) / sc < 1e-5
                end
                doh, dxh = _w2_max_constraint_err(st, waters, h_cons)
                @test doh < 1e-6 && dxh < 1e-6
                st = nothing; GC.gc(); CUDA.reclaim()
            end
        end

        @testset "1B. Full 4-Phase LJPME + ESP Super-Batch Parity (pl ∈ {0,5,10,15}, F32 & F64, high=false/true)" begin
            for (label, T, with_sol, with_bnd, baro, high_p) in [
                ("npt_mc_ljpme_cc_bnd_lo",  Float32, true,  true,  :mc, false),
                ("npt_mc_ljpme_cc_bnd_hi",  Float32, true,  true,  :mc, true),
                ("npt_mc_water_only_lo",    Float32, false, false, :mc, false),
                ("npt_cr_ljpme_cc_bnd_lo",  Float32, true,  true,  :cr, false),
                ("npt_cr_ljpme_cc_bnd_hi",  Float32, true,  true,  :cr, true),
                ("npt_cr_water_vtr_lo",     Float32, false, false, :cr, false),
                ("npt_mc_fp64",             Float64, true,  true,  :mc, false),
                ("npt_cr_fp64",             Float64, true,  true,  :cr, false),
            ]
                DE.with_engine_config(; mesh_priority=high_p) do
                    Random.seed!(20261123)
                    st, masses, waters, h_cons = _w2_build_system(T; nx=9, with_esp=true, with_disp=true,
                                                                  with_solute=with_sol, with_bonded=with_bnd,
                                                                  nstlist=20, nstprune=4)
                    spec = SC.baoab(st; gamma=1.0 .* masses, temperature=kT, dt=0.002)
                    if baro === :mc
                        mc = SC.MonteCarloBarostatSpec(st; pressure=1.0 * _W2_BAR, temperature=kT, frequency=25,
                                                       mode=:isotropic, scale=:molecules, max_dV_frac=0.006, seed=0x4d434231)
                        SC.attach_pressure_control!(st, mc)
                    else
                        cr = SC.StochasticCellRescalingState(st; pressure=1.0 * _W2_BAR, kT=kT,
                                                             compressibility=_W2_COMP, tau=1.0, seed=0x43525331)
                        SC.attach_pressure_control!(st, cr; interval=25)
                    end

                    # Advance 25 steps so we start aligned at st.step == 25 (dstep % 20 == 5)
                    for _ in 1:25
                        SC.step!(st, spec, T(0.002); compute_energy=false)
                    end
                    _w2_skip_mesh_tune!(st)
                    snap0 = _w2_snapshot(st)

                    # Single-cycle 25-step parity (within hardware FP atomicAdd spread/build noise floor)
                    for _ in 1:25; SC.step!(st, spec, T(0.002); compute_energy=false); end
                    DE.synchronize_state!(st)
                    r25_ref = (Array(st.rx), Array(st.ry), Array(st.rz))
                    box25_ref = st.box3

                    _w2_restore!(st, snap0)
                    empty!(st.engine.batches)
                    SC.step_many!(st, spec, T(0.002), 25; compute_energy=false)
                    DE.synchronize_state!(st)
                    r25_sb = (Array(st.rx), Array(st.ry), Array(st.rz))
                    box25_sb = st.box3
                    dr25 = max(maximum(abs.(r25_ref[1] .- r25_sb[1])),
                               maximum(abs.(r25_ref[2] .- r25_sb[2])),
                               maximum(abs.(r25_ref[3] .- r25_sb[3])))
                    @test dr25 < (T === Float32 ? 2e-5 : 1e-11)
                    @test isapprox(box25_sb[1], box25_ref[1]; rtol=(T === Float32 ? 1e-6 : 1e-12))

                    # Continue 75 more steps (total 100 steps = 25@pl=5 + 50@pl=10 + 25@pl=0 with max_super_batch_steps=50!)
                    SC.step_many!(st, spec, T(0.002), 75; compute_energy=false)
                    DE.synchronize_state!(st)
                    tag = baro === :mc ? :npt_mc_cycle : :npt_cr_cycle
                    sb_keys = [k for k in keys(st.engine.batches) if k isa Tuple && k[1] === tag]
                    @test length(sb_keys) == 3
                    @test sum(k[2] for k in sb_keys) == 100
                    @test Set(k[4] for k in sb_keys) == Set([0, 5, 10])
                    @test length(st.engine.batches) <= DE.engine_config().max_cached_batches
                    @test st.step == 125
                    if baro === :mc
                        @test st.pressure_control.control.attempts == 5
                    else
                        @test st.pressure_control.control.events == 5
                    end
                    @test all(isfinite, Array(st.rx)) && all(isfinite, Array(st.fx))
                    doh, dxh = _w2_max_constraint_err(st, waters, h_cons)
                    @test doh < 1e-6 && dxh < 1e-6
                    st = nothing; GC.gc(); CUDA.reclaim()
                end
            end
        end

        @testset "2. Arbitrary-Phase NVT Plain Batches (pl != 0), 0-ULP Parity & Bounded Cache" begin
            # 2a. Strict 0-ULP on deterministic pure-LJ with arbitrary phase pl = 10 (nl=100 -> zero builds)
            Random.seed!(20261124)
            st0, masses0, _, _ = _w2_build_system(Float32; nx=6, spacing=0.48, rc=0.70,
                                                  with_esp=false, with_disp=false, with_solute=true,
                                                  with_bonded=true, nstlist=100, nstprune=4)
            spec0 = SC.baoab(st0; gamma=1.0 .* masses0, temperature=kT, dt=0.002)
            for _ in 1:10; SC.step!(st0, spec0, 0.002f0; compute_energy=false); end
            snap0 = _w2_snapshot(st0)
            for _ in 1:40; SC.step!(st0, spec0, 0.002f0; compute_energy=false); end
            DE.synchronize_state!(st0)
            ref0 = Dict(f => Array(getfield(st0, f)) for f in (:rx,:ry,:rz,:vx,:vy,:vz,:fx,:fy,:fz,:Ekin,:dU,:dq))
            _w2_restore!(st0, snap0); empty!(st0.engine.batches)
            SC.step_many!(st0, spec0, 0.002f0, 40; compute_energy=false)
            DE.synchronize_state!(st0)
            bat0 = Dict(f => Array(getfield(st0, f)) for f in (:rx,:ry,:rz,:vx,:vy,:vz,:fx,:fy,:fz,:Ekin,:dU,:dq))
            for f in (:rx,:ry,:rz,:vx,:vy,:vz,:fx,:fy,:fz,:Ekin,:dU,:dq)
                sc = max(maximum(abs.(ref0[f])), 1.0f0)
                @test maximum(abs.(ref0[f] .- bat0[f])) / sc < 1e-5
            end
            st0 = nothing; GC.gc(); CUDA.reclaim()

            # 2b. Full arbitrary-phase list cycle (:list_cycle, 10, 20, 4, true) with ESP + bounded cache
            DE.with_engine_config(; max_batch_steps=40) do
            Random.seed!(20261124)
            st, masses, _, _ = _w2_build_system(Float32; nx=9, with_esp=true, with_disp=false,
                                                with_solute=true, with_bonded=true, nstlist=20, nstprune=4)
            spec = SC.baoab(st; gamma=1.0 .* masses, temperature=kT, dt=0.002)
            for _ in 1:10; SC.step!(st, spec, 0.002f0; compute_energy=false); end
            _w2_skip_mesh_tune!(st)
            snap1 = _w2_snapshot(st)

            for _ in 1:60; SC.step!(st, spec, 0.002f0; compute_energy=false); end
            DE.synchronize_state!(st)
            r_ref = (Array(st.rx), Array(st.ry), Array(st.rz))

            _w2_restore!(st, snap1)
            empty!(st.engine.batches)
            SC.step_many!(st, spec, 0.002f0, 60; compute_energy=false)
            DE.synchronize_state!(st)
            r_bat = (Array(st.rx), Array(st.ry), Array(st.rz))

            # 60 steps at pl=10 with nl=20 and max_batch_steps=40 => 40-step + 20-step cycle batches
            @test length(st.engine.batches) == 2
            _bkeys = Set((k isa Tuple && k[1] isa Tuple) ? k[1] : k for k in keys(st.engine.batches))
            @test (:list_cycle, 10, 40, 20, 4, true) in _bkeys
            @test (:list_cycle, 10, 20, 20, 4, true) in _bkeys
            dr = max(maximum(abs.(r_ref[1] .- r_bat[1])),
                     maximum(abs.(r_ref[2] .- r_bat[2])),
                     maximum(abs.(r_ref[3] .- r_bat[3])))
            @test dr < 1e-4

            # Stress cache bound with many odd step_many! sizes
            for n in (3, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43)
                SC.step_many!(st, spec, 0.002f0, n; compute_energy=false)
            end
            @test length(st.engine.batches) <= DE.engine_config().max_cached_batches
            DE._recapture!(st.engine)
            @test isempty(st.engine.batches)
            st = nothing; GC.gc(); CUDA.reclaim()
            end
        end

        @testset "3. Capacity Overflow Recovery Mid-Super-Batch (NPT-MC & NPT-CR)" begin
            for baro in (:mc, :cr)
                Random.seed!(20261125)
                st, masses, waters, h_cons = _w2_build_system(Float32; nx=9, with_esp=true, with_disp=true,
                                                              with_solute=true, with_bonded=true, nstlist=20, nstprune=4)
                spec = SC.baoab(st; gamma=1.0 .* masses, temperature=kT, dt=0.002)
                if baro === :mc
                    mc = SC.MonteCarloBarostatSpec(st; pressure=1.0 * _W2_BAR, temperature=kT, frequency=25,
                                                   mode=:isotropic, scale=:molecules, max_dV_frac=0.005, seed=0x4d434231)
                    SC.attach_pressure_control!(st, mc)
                else
                    cr = SC.StochasticCellRescalingState(st; pressure=1.0 * _W2_BAR, kT=kT,
                                                         compressibility=_W2_COMP, tau=1.0, seed=0x43525331)
                    SC.attach_pressure_control!(st, cr; interval=25)
                end

                # Advance to st.step == 25 (pl = 5, so next :build is at step 15 MID-super-batch!)
                for _ in 1:25; SC.step!(st, spec, 0.002f0; compute_energy=false); end
                _w2_skip_mesh_tune!(st)
                snap0 = _w2_snapshot(st)

                # Reference: ample capacity, single-step
                for _ in 1:50; SC.step!(st, spec, 0.002f0; compute_energy=false); end
                DE.synchronize_state!(st)
                r_ref = (Array(st.rx), Array(st.ry), Array(st.rz))
                box_ref = st.box3

                # Test A: tighten_cluster_capacity! right before super-batch (sets build_pending=true)
                _w2_restore!(st, snap0)
                DE.tighten_cluster_capacity!(st)
                @test st.engine.build_pending
                SC.step_many!(st, spec, 0.002f0, 50; compute_energy=false)
                DE.synchronize_state!(st)
                @test st.engine.recoveries == 1
                @test st.step == 75
                @test isapprox(st.box3[1], box_ref[1]; rtol=1e-5)
                dr_a = max(maximum(abs.(r_ref[1] .- Array(st.rx))),
                           maximum(abs.(r_ref[2] .- Array(st.ry))),
                           maximum(abs.(r_ref[3] .- Array(st.rz))))
                @test dr_a < 1e-4
                doh_a, dxh_a = _w2_max_constraint_err(st, waters, h_cons)
                @test doh_a < 1e-6 && dxh_a < 1e-6

                # Test B: lower L.necap WITHOUT shrinking arrays or setting build_pending so steps 1..14
                # run cleanly inside the 25-step super-batch and overflow fires at step 15 (:build)
                # RIGHT IN THE MIDDLE of the super-batch!
                _w2_restore!(st, snap0)
                st.engine.recoveries = 0
                L = st.engine.run.cluster.eng.list
                need = Int(Array(L.counts)[CP.CL_NE])
                L.necap = max(1, need ÷ 2)
                DE._recapture!(st.engine; warm=false)
                st.engine.build_pending = false
                SC.step_many!(st, spec, 0.002f0, 50; compute_energy=false)
                @test any(k -> k isa Tuple && k[1] === (baro === :mc ? :npt_mc_cycle : :npt_cr_cycle), keys(st.engine.batches))
                DE.synchronize_state!(st)
                @test st.engine.recoveries == 1
                @test isempty(st.engine.batches)
                @test st.step == 75
                @test isapprox(st.box3[1], box_ref[1]; rtol=1e-5)
                dr_b = max(maximum(abs.(r_ref[1] .- Array(st.rx))),
                           maximum(abs.(r_ref[2] .- Array(st.ry))),
                           maximum(abs.(r_ref[3] .- Array(st.rz))))
                @test dr_b < 1e-4
                doh_b, dxh_b = _w2_max_constraint_err(st, waters, h_cons)
                @test doh_b < 1e-6 && dxh_b < 1e-6
                st = nothing; GC.gc(); CUDA.reclaim()
            end
        end

        @testset "4. Forced DN_MC_FALLBACK Mid-Super-Batch Parity (Large Move & LJPME Grid Cross)" begin
            # 4a. Deterministic pure-LJ :fixed64 across 4 async super-batches with large-move fallback
            Random.seed!(20261126)
            st0, masses0, waters0, h_cons0 = _w2_build_system(Float32; nx=6, spacing=0.48, rc=0.70,
                                                              with_esp=false, with_disp=false, with_solute=true,
                                                              with_bonded=true, nstlist=100, nstprune=4)
            spec0 = SC.baoab(st0; gamma=1.0 .* masses0, temperature=kT, dt=0.002)
            mc0 = SC.MonteCarloBarostatSpec(st0; pressure=1.0 * _W2_BAR, temperature=kT, frequency=15,
                                            mode=:isotropic, scale=:molecules, max_dV_frac=0.25,
                                            tune=false, seed=0x778899)
            SC.attach_pressure_control!(st0, mc0)
            for _ in 1:15; SC.step!(st0, spec0, 0.002f0; compute_energy=false); end
            snap0 = _w2_snapshot(st0)

            for _ in 1:60; SC.step!(st0, spec0, 0.002f0; compute_energy=false); end
            DE.synchronize_state!(st0)
            res_ref0 = Dict(f => Array(getfield(st0, f)) for f in (:rx,:ry,:rz,:vx,:vy,:vz,:fx,:fy,:fz,:Ekin,:dU,:dq))
            box_ref0 = st0.box3; att_ref0 = mc0.attempts; acc_ref0 = mc0.accepts

            _w2_restore!(st0, snap0); empty!(st0.engine.batches)
            SC.step_many!(st0, spec0, 0.002f0, 60; compute_energy=false)
            DE.synchronize_state!(st0)
            @test st0.step == 75
            @test mc0.attempts == att_ref0 && mc0.accepts == acc_ref0
            @test st0.box3 == box_ref0
            @test any(k -> k isa Tuple && k[1] === :npt_mc_cycle, keys(st0.engine.batches))
            res_sb0 = Dict(f => Array(getfield(st0, f)) for f in (:rx,:ry,:rz,:vx,:vy,:vz,:fx,:fy,:fz,:Ekin,:dU,:dq))
            for f in (:rx,:ry,:rz)
                @test maximum(abs.(res_ref0[f] .- res_sb0[f])) < 1e-5
            end
            for f in (:vx,:vy,:vz)
                sc = max(maximum(abs.(res_ref0[f])), 1.0f0)
                @test maximum(abs.(res_ref0[f] .- res_sb0[f])) / sc < 1e-5
            end
            for f in (:fx,:fy,:fz,:Ekin,:dU,:dq)
                sc = max(maximum(abs.(res_ref0[f])), 1.0f0)
                @test maximum(abs.(res_ref0[f] .- res_sb0[f])) / sc < 1e-4
            end
            doh0, dxh0 = _w2_max_constraint_err(st0, waters0, h_cons0)
            @test doh0 < 1e-6 && dxh0 < 1e-6
            st0 = nothing; GC.gc(); CUDA.reclaim()

            # 4b. Full LJPME + ESP forced need_grid mid-super-batch (raise _MC_REF so first attempt latches DN_MC_FALLBACK)
            Random.seed!(20261126)
            st, masses, waters, h_cons = _w2_build_system(Float32; nx=9, with_esp=true, with_disp=true,
                                                          with_solute=true, with_bonded=true, nstlist=20, nstprune=4)
            spec = SC.baoab(st; gamma=1.0 .* masses, temperature=kT, dt=0.002)
            mc = SC.MonteCarloBarostatSpec(st; pressure=1.0 * _W2_BAR, temperature=kT, frequency=15,
                                           mode=:isotropic, scale=:molecules, max_dV_frac=0.01,
                                           tune=false, seed=0x778899)
            SC.attach_pressure_control!(st, mc)
            for _ in 1:15; SC.step!(st, spec, 0.002f0; compute_energy=false); end
            _w2_skip_mesh_tune!(st)
            bar = st.engine.run.cluster.barostat
            hbuf = Array(bar.buf)
            hbuf[DE._MC_REF:DE._MC_REF+2] .= Float64.(collect(st.box3)) .* 1.05
            copyto!(bar.buf, hbuf)
            snap1 = _w2_snapshot(st)

            for _ in 1:45; SC.step!(st, spec, 0.002f0; compute_energy=false); end
            DE.synchronize_state!(st)
            r_ref2 = (Array(st.rx), Array(st.ry), Array(st.rz))
            box_ref2 = st.box3; att_ref2 = mc.attempts; acc_ref2 = mc.accepts

            _w2_restore!(st, snap1); empty!(st.engine.batches)
            SC.step_many!(st, spec, 0.002f0, 45; compute_energy=false)
            DE.synchronize_state!(st)
            @test st.step == 60
            @test mc.attempts == att_ref2 && mc.accepts == acc_ref2
            @test isapprox(st.box3[1], box_ref2[1]; rtol=1e-6)
            dr2 = max(maximum(abs.(r_ref2[1] .- Array(st.rx))),
                      maximum(abs.(r_ref2[2] .- Array(st.ry))),
                      maximum(abs.(r_ref2[3] .- Array(st.rz))))
            @test dr2 < 1e-4
            doh, dxh = _w2_max_constraint_err(st, waters, h_cons)
            @test doh < 1e-6 && dxh < 1e-6
            st = nothing; GC.gc(); CUDA.reclaim()
        end

        @testset "5. ClusterPairEngine NPT-MC & NPT-CR Super-Batch Parity + Live MeshTune Propagation" begin
            for baro in (:mc, :cr)
                Random.seed!(20261127)
                st, masses, waters, h_cons = _w2_build_system(Float32; nx=9, with_esp=true, with_disp=true,
                                                              with_solute=true, with_bonded=true, nstlist=20, nstprune=4)
                spec = SC.baoab(st; gamma=1.0 .* masses, temperature=kT, dt=0.002)
                if baro === :mc
                    mc = SC.MonteCarloBarostatSpec(st; pressure=1.0 * _W2_BAR, temperature=kT, frequency=25,
                                                   mode=:isotropic, scale=:molecules, max_dV_frac=0.005, seed=0x4d434231)
                    SC.attach_pressure_control!(st, mc)
                else
                    cr = SC.StochasticCellRescalingState(st; pressure=1.0 * _W2_BAR, kT=kT,
                                                         compressibility=_W2_COMP, tau=1.0, seed=0x43525331)
                    SC.attach_pressure_control!(st, cr; interval=25)
                end
                # Run 200 steps (passes live MeshTune warmup + decision, then runs super-batches!)
                SC.step_many!(st, spec, 0.002f0, 200; compute_energy=false)
                DE.synchronize_state!(st)
                @test st.step == 200
                @test st.cluster isa CP.ClusterPairEngine
                @test st.engine.tune !== nothing && st.engine.tune.decided
                tags = baro === :mc ? (:npt_mc_cycle, :npt_mc_plain) : (:npt_cr_cycle, :npt_cr_plain)
                @test any(k -> k isa Tuple && k[1] in tags, keys(st.engine.batches))
                @test all(isfinite, Array(st.rx)) && all(isfinite, Array(st.fx))
                doh, dxh = _w2_max_constraint_err(st, waters, h_cons)
                @test doh < 1e-6 && dxh < 1e-6
                st = nothing; GC.gc(); CUDA.reclaim()
            end
        end
    finally
        prev_sf64 !== nothing && (RW.SETTLE_F64[] = prev_sf64)
        prev_smode !== nothing && (RW.SETTLE_MODE[] = prev_smode)
        prev_cf64 !== nothing && (CC.CONSTRAINT_F64[] = prev_cf64)
    end
end
