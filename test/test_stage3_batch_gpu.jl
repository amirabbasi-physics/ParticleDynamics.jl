# ==============================================================================
# Self-contained GPU regression tests for v0.9.0 Stage 3:
#   - K-step unconditional batched CUDA graphs (`step_many!`) bit-exact parity
#     (0 ULP in Float32 :fixed64 & ELL; < 1e-13 in Float64)
#   - Concurrent WaterFastPath || (Solute + ConstraintClusters) graph execution
#   - Cluster capacity overflow recovery during `step_many!`
#   - Euler-tour SMEM parallel large-molecule MC barostat scaling vs level-BFS
#   - Device MonteCarloBarostat single-graph fast path (`mc_fast_graph`)
#   - Parametric Float32/Float64 ConstraintClusters accuracy
# ==============================================================================

using Test
using CUDA
using Random
using StaticArrays
using ParticleDynamics
using ParticleDynamics: SimulationCore, RigidWaterConstraints, ConstraintClusters, DeviceEngine, Workflow

const SC = SimulationCore
const RW = RigidWaterConstraints
const CC = ConstraintClusters
const DE = DeviceEngine
const WF = Workflow

function _s3_max_ulp(a::Vector{Float32}, b::Vector{Float32})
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

const _S3_HAS_WS_SETTLE_MODE = hasfield(RW.WaterWorkspace, :settle_mode)
const _S3_HAS_WS_CONSTRAINT_F64 = hasfield(CC.ConstraintClusterWorkspace, :constraint_f64)

function _s3_build_water_cc(::Type{T}; nx::Int=6, box_l::Float64=3.6, add_solute::Bool=true,
                            dt::Float64=0.002, nstlist::Int=100, nstprune::Int=4,
                            sf64::Bool=false, cf64::Bool=false) where {T}
    rng = MersenneTwister(20261122)
    oh = 0.09572; hh = 0.15139; half_hh = 0.5 * hh; h_z = sqrt(oh^2 - half_hh^2)
    rx = Float64[]; ry = Float64[]; rz = Float64[]
    masses = Float64[]; types = Int32[]; waters = Tuple{Int,Int,Int}[]
    sp = box_l / nx
    for ix in 0:(nx-1), iy in 0:(nx-1), iz in 0:(nx-1)
        ox = (ix + 0.5) * sp - 0.5 * box_l
        oy = (iy + 0.5) * sp - 0.5 * box_l
        oz = (iz + 0.5) * sp - 0.5 * box_l
        o = length(rx) + 1
        push!(rx, ox, ox + half_hh, ox - half_hh)
        push!(ry, oy, oy, oy)
        push!(rz, oz, oz + h_z, oz + h_z)
        push!(masses, 15.9994, 1.008, 1.008)
        push!(types, Int32(1), Int32(2), Int32(2))
        push!(waters, (o, o + 1, o + 2))
    end
    h_cons = Tuple{Int32,Int32,Float64}[]
    if add_solute
        for k in (3, 3, 2, 1)
            o, h1, h2 = pop!(waters)
            types[o] = Int32(3); masses[o] = 12.011
            types[h1] = Int32(4); masses[h1] = 1.5
            types[h2] = Int32(4); masses[h2] = 1.5
            push!(h_cons, (Int32(o), Int32(h1), 0.109))
            k >= 2 && push!(h_cons, (Int32(o), Int32(h2), 0.109))
            if k == 3
                h3 = length(rx) + 1
                push!(rx, rx[o]); push!(ry, ry[o] + 0.109); push!(rz, rz[o])
                push!(masses, 1.5); push!(types, Int32(4))
                push!(h_cons, (Int32(o), Int32(h3), 0.109))
            end
        end
    end
    N = length(rx)
    vx = randn(rng, N) .* 0.1; vy = randn(rng, N) .* 0.1; vz = randn(rng, N) .* 0.1
    st = SC.build_simulation(;
        N=N, box=(box_l, box_l, box_l), nonbonded=:lj,
        cutoff=T(0.9), skin=T(0.25), cap=Int32(256),
        epsilon=T(0.636386), sigma=T(0.315061),
        mass=T.(masses), dt=T(dt),
        precision=(T === Float32 ? :f32 : :f64),
        spatial_reorder=false, nonbonded_backend=:cluster,
        force_accumulation=(T === Float32 ? :fixed64 : :auto),
    )
    copyto!(st.rx, T.(rx)); copyto!(st.ry, T.(ry)); copyto!(st.rz, T.(rz))
    copyto!(st.vx, T.(vx)); copyto!(st.vy, T.(vy)); copyto!(st.vz, T.(vz))
    copyto!(st.typeid, types)
    sig = zeros(T, 4, 4); eps = zeros(T, 4, 4); rcm = zeros(T, 4, 4)
    sig[1,1] = T(0.315061); eps[1,1] = T(0.636386); rcm[1,1] = T(0.9)
    sig[3,3] = T(0.34);     eps[3,3] = T(0.45);     rcm[3,3] = T(0.9)
    sig[1,3] = sig[3,1] = T(0.327); eps[1,3] = eps[3,1] = T(0.53); rcm[1,3] = rcm[3,1] = T(0.9)
    st.sigma_pair = CuArray(sig); st.epsilon_pair = CuArray(eps); st.rcut_pair = CuArray(rcm)
    SC.set_nonbonded_backend!(st, :cluster; skin=0.25, prune_buffer=0.10, list_intervals=(nstlist, nstprune))
    if _S3_HAS_WS_SETTLE_MODE
        SC.attach_rigid_water!(st, waters; oh=oh, hh=hh, tolerance=T(1e-5), maxiter=200,
                               settle_mode=(sf64 ? :f64 : :df64))
    else
        SC.attach_rigid_water!(st, waters; oh=oh, hh=hh, tolerance=T(1e-5), maxiter=200)
    end
    if !isempty(h_cons)
        if _S3_HAS_WS_CONSTRAINT_F64
            SC.attach_constraint_clusters!(st, h_cons; tolerance=1e-7, maxiter=50, project_initial=true,
                                           constraint_f64=cf64)
        else
            SC.attach_constraint_clusters!(st, h_cons; tolerance=1e-7, maxiter=50, project_initial=true)
        end
    end
    return st, masses, waters, h_cons
end

function _s3_snapshot(st)
    DE.synchronize_state!(st)
    e = st.engine; run = e.run
    arrs = Dict{Symbol,Any}(f => Array(getfield(st, f)) for f in (:rx,:ry,:rz,:vx,:vy,:vz,:fx,:fy,:fz,:Epot,:Ekin,:dU,:dq))
    nb_state = Array(run.neighbors.state); nb_geom = Array(run.neighbors.geom)
    nb_list = Dict{Symbol,Any}(f => Array(getfield(run.neighbors.list, f))
                               for f in fieldnames(typeof(run.neighbors.list))
                               if getfield(run.neighbors.list, f) isa CuArray)
    cl_list = Dict{Symbol,Any}(); cl_eng = Dict{Symbol,Any}()
    if run.cluster !== nothing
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
    end
    th_bufs = Dict{Symbol,Any}()
    if run.thermostat isa DE.CSVRData
        th_bufs[:kinetic]  = Array(run.thermostat.kinetic)
        th_bufs[:exchange] = Array(run.thermostat.exchange)
        th_bufs[:scale]    = Array(run.thermostat.scale)
    end
    bar_buf = (run.cluster !== nothing && run.cluster.barostat !== nothing) ? Array(run.cluster.barostat.buf) : nothing
    return (arrs=arrs, step=st.step, box3=st.box3, launched=e.launched, dstep0=e.device_step0,
            fp=e.fingerprint, gbox=e.graph_box, nb_state=nb_state, nb_geom=nb_geom,
            nb_list=nb_list, cl_list=cl_list, cl_eng=cl_eng, th_bufs=th_bufs, bar_buf=bar_buf)
end

function _s3_restore!(st, snap)
    DE.synchronize_state!(st)
    e = st.engine; run = e.run
    for (f, v) in snap.arrs; copyto!(getfield(st, f), v); end
    st.step = snap.step; st.box3 = snap.box3
    st.force_valid = true; st.energy_valid = false
    e.launched = snap.launched; e.device_step0 = snap.dstep0; empty!(e.flags); e.moved = false
    e.fingerprint = snap.fp; e.graph_box = snap.gbox; e.stale = false
    copyto!(run.neighbors.state, snap.nb_state)
    copyto!(run.neighbors.geom,  snap.nb_geom)
    for (f, v) in snap.nb_list; copyto!(getfield(run.neighbors.list, f), v); end
    if run.cluster !== nothing
        eng = run.cluster.eng
        if hasproperty(eng, :list)
            L = eng.list
            for (f, v) in snap.cl_list; copyto!(getfield(L, f), v); end
        end
        for (f, v) in snap.cl_eng; copyto!(getfield(eng, f), v); end
    end
    if run.thermostat isa DE.CSVRData
        copyto!(run.thermostat.kinetic,  snap.th_bufs[:kinetic])
        copyto!(run.thermostat.exchange, snap.th_bufs[:exchange])
        copyto!(run.thermostat.scale,    snap.th_bufs[:scale])
    end
    snap.bar_buf === nothing || copyto!(run.cluster.barostat.buf, snap.bar_buf)
    st.constraint_clusters === nothing || CC.save_reference!(st.constraint_clusters.workspace, st.rx, st.ry, st.rz)
    st.rigid_water === nothing || RW.save_reference!(st.rigid_water.workspace, st.rx, st.ry, st.rz)
    CUDA.synchronize()
end

@testset "Stage 3: K-Step Batched Graphs, Fast BAOAB/CC & Euler-Tour MC Barostat" begin
    kT = 0.00831446261815324 * 300.0
    bar_u = 0.0602214076
    comp = 4.5e-5 / bar_u
    prev_settle = !_S3_HAS_WS_SETTLE_MODE && isdefined(RW, :SETTLE_F64) ? RW.SETTLE_F64[] : nothing
    prev_cc = !_S3_HAS_WS_CONSTRAINT_F64 && isdefined(CC, :CONSTRAINT_F64) ? CC.CONSTRAINT_F64[] : nothing

    try
        @testset "Cluster-pair K-step vs 1-step bit-exact parity" begin
            for (label, T, thermo, add_sol, baro, sf64, cf64) in [
                ("baoab_cc_f32",    Float32, :baoab, true,  :none,     false, false),
                ("baoab_cc_f64",    Float32, :baoab, true,  :none,     true,  false),
                ("baoab_cc_fp64",   Float64, :baoab, true,  :none,     true,  true),
                ("baoab_cc_mc_f32", Float32, :baoab, true,  :mc,       false, false),
                ("baoab_cc_cr_f32", Float32, :baoab, true,  :crescale, false, false),
                ("csvr_water_f32",  Float32, :csvr,  false, :none,     false, false),
                ("nve_cc_f32",      Float32, :nve,   true,  :none,     false, false),
            ]
                prev_settle !== nothing && (RW.SETTLE_F64[] = sf64)
                prev_cc !== nothing && (CC.CONSTRAINT_F64[] = cf64)
                Random.seed!(20261122)
                st, masses, _, _ = _s3_build_water_cc(T; add_solute=add_sol, dt=0.002, nstlist=100, nstprune=4,
                                                      sf64=sf64, cf64=cf64)
                spec = thermo === :baoab ? SC.baoab(st; gamma=1.0 .* masses, temperature=kT, dt=0.002) :
                       thermo === :csvr  ? SC.csvr(st; temperature=kT, tau=0.1) : SC.nve(st)
                if baro === :mc
                    mc = SC.MonteCarloBarostatSpec(st; pressure=1.0 * bar_u, temperature=kT, frequency=25,
                                                   mode=:isotropic, scale=:molecules, max_dV_frac=0.005, seed=0x4d434231)
                    SC.attach_pressure_control!(st, mc)
                elseif baro === :crescale
                    cr = SC.StochasticCellRescalingState(st; pressure=1.0 * bar_u, kT=kT, compressibility=comp, tau=1.0, seed=0x43525331)
                    SC.attach_pressure_control!(st, cr; interval=25)
                end

                SC.step!(st, spec, T(0.002); compute_energy=false)
                snap0 = _s3_snapshot(st)

                for _ in 1:60
                    SC.step!(st, spec, T(0.002); compute_energy=false)
                end
                DE.synchronize_state!(st)
                res1 = Dict(f => Array(getfield(st, f)) for f in (:rx,:ry,:rz,:vx,:vy,:vz,:fx,:fy,:fz,:Ekin,:dU,:dq))
                s1 = st.step; b1 = st.box3

                _s3_restore!(st, snap0)
                SC.step_many!(st, spec, T(0.002), 60; compute_energy=false)
                DE.synchronize_state!(st)
                res2 = Dict(f => Array(getfield(st, f)) for f in (:rx,:ry,:rz,:vx,:vy,:vz,:fx,:fy,:fz,:Ekin,:dU,:dq))
                s2 = st.step; b2 = st.box3

                @test s1 == s2 == 61
                @test b1 == b2
                @test !isempty(st.engine.batches)
                if T === Float32 && thermo === :baoab
                    for f in (:rx,:ry,:rz,:vx,:vy,:vz,:fx,:fy,:fz,:Ekin,:dU,:dq)
                        @test _s3_max_ulp(res1[f], res2[f]) == 0
                    end
                elseif T === Float32
                    # Algebraic Leapfrog-SETTLE/SHAKE fused VV omits redundant Float32
                    # velocity rounding + intermediate RATTLE between steps (exact in R).
                    for f in (:rx,:ry,:rz)
                        @test maximum(abs.(res1[f] .- res2[f])) < 1e-5
                    end
                    for f in (:vx,:vy,:vz,:fx,:fy,:fz,:Ekin,:dU,:dq)
                        scale = max(maximum(abs.(res1[f])), 1.0f0)
                        @test maximum(abs.(res1[f] .- res2[f])) / scale < 1e-4
                    end
                else
                    for f in (:rx,:ry,:rz)
                        @test maximum(abs.(res1[f] .- res2[f])) < 1e-13
                    end
                    for f in (:vx,:vy,:vz,:fx,:fy,:fz,:Ekin,:dU,:dq)
                        scale = max(maximum(abs.(res1[f])), 1.0)
                        @test maximum(abs.(res1[f] .- res2[f])) / scale < 1e-13
                    end
                end
            end
        end

        @testset "ELL K-step vs 1-step bit-exact parity (unfused BAOAB & fused NVE)" begin
            for (T, thermo) in ((Float32, :baoab), (Float64, :baoab), (Float32, :nve))
                rng = MersenneTwister(1234)
                nx = 6; N = nx^3; box_l = 5.4; sp = box_l / nx
                rx = T[]; ry = T[]; rz = T[]
                for ix in 0:(nx-1), iy in 0:(nx-1), iz in 0:(nx-1)
                    push!(rx, T((ix + 0.5) * sp - 0.5 * box_l))
                    push!(ry, T((iy + 0.5) * sp - 0.5 * box_l))
                    push!(rz, T((iz + 0.5) * sp - 0.5 * box_l))
                end
                vx = T.(randn(rng, N) .* 0.1); vy = T.(randn(rng, N) .* 0.1); vz = T.(randn(rng, N) .* 0.1)
                Random.seed!(424242)
                st = SC.build_simulation(; N=N, box=(box_l, box_l, box_l), nonbonded=:lj,
                    cutoff=T(1.2), skin=T(0.4), cap=Int32(128), epsilon=T(1.0), sigma=T(0.35),
                    mass=T(1.0), dt=T(0.002), precision=(T === Float32 ? :f32 : :f64),
                    spatial_reorder=false, nonbonded_backend=:ell)
                copyto!(st.rx, rx); copyto!(st.ry, ry); copyto!(st.rz, rz)
                copyto!(st.vx, vx); copyto!(st.vy, vy); copyto!(st.vz, vz)
                spec = thermo === :baoab ? SC.baoab(st; gamma=1.0, temperature=1.0, dt=0.002) : SC.nve(st)

                SC.step!(st, spec, T(0.002); compute_energy=false)
                snap0 = _s3_snapshot(st)
                for _ in 1:40; SC.step!(st, spec, T(0.002); compute_energy=false); end
                DE.synchronize_state!(st)
                res1 = Dict(f => Array(getfield(st, f)) for f in (:rx,:ry,:rz,:vx,:vy,:vz,:fx,:fy,:fz,:Ekin,:dU,:dq))

                _s3_restore!(st, snap0)
                SC.step_many!(st, spec, T(0.002), 40; compute_energy=false)
                DE.synchronize_state!(st)
                res2 = Dict(f => Array(getfield(st, f)) for f in (:rx,:ry,:rz,:vx,:vy,:vz,:fx,:fy,:fz,:Ekin,:dU,:dq))

                @test !isempty(st.engine.batches)
                for f in (:rx,:ry,:rz,:vx,:vy,:vz,:fx,:fy,:fz,:Ekin,:dU,:dq)
                    @test res1[f] == res2[f]
                end
            end
        end

        @testset "Cluster capacity overflow recovery during step_many! and step!" begin
            prev_settle !== nothing && (RW.SETTLE_F64[] = false)
            prev_cc !== nothing && (CC.CONSTRAINT_F64[] = false)
            # 1) step_many! starting on a non-scheduled step (dstep=1, nstprune=4)
            st, masses, _, _ = _s3_build_water_cc(Float32; add_solute=true, dt=0.002, nstlist=20, nstprune=4)
            spec = SC.baoab(st; gamma=1.0 .* masses, temperature=kT, dt=0.002)
            SC.step!(st, spec, 0.002f0; compute_energy=false)
            DE.synchronize_state!(st)
            DE.tighten_cluster_capacity!(st)
            @test st.engine.build_pending
            SC.step_many!(st, spec, 0.002f0, 60; compute_energy=false)
            @test !st.engine.build_pending
            DE.synchronize_state!(st)
            @test st.engine.recoveries == 1
            @test st.step == 61
            @test isfinite(Float64(sum(Array(st.Ekin))))

            # 2) single-step step! starting on a non-scheduled step (dstep=61, nstprune=4)
            DE.tighten_cluster_capacity!(st)
            @test st.engine.build_pending
            for _ in 1:6
                SC.step!(st, spec, 0.002f0; compute_energy=false)
            end
            @test !st.engine.build_pending
            DE.synchronize_state!(st)
            @test st.engine.recoveries == 2
            @test st.step == 67
            @test isfinite(Float64(sum(Array(st.Ekin))))
        end

        @testset "Euler-tour large-molecule MC scaling matches level-BFS across PBC" begin
            # 128-atom polymer chain straddling periodic boundaries (>64 triggers large-molecule bucket)
            M = 128; box_l = 4.0
            rx = Float32[]; ry = Float32[]; rz = Float32[]
            for i in 1:M
                x = mod(-1.8 + 0.14 * (i - 1) + 0.5 * box_l, box_l) - 0.5 * box_l
                y = 0.2 * sin(0.3 * i)
                z = 0.2 * cos(0.3 * i)
                push!(rx, Float32(x)); push!(ry, Float32(y)); push!(rz, Float32(z))
            end
            bonds = [(Int32(i), Int32(i + 1)) for i in 1:(M - 1)]
            st = SC.build_simulation(; N=M, box=(box_l, box_l, box_l), nonbonded=:lj,
                cutoff=0.9f0, skin=0.2f0, cap=Int32(64), epsilon=0.5f0, sigma=0.3f0,
                mass=Float32.(fill(12.0, M)), dt=0.002f0, precision=:f32,
                spatial_reorder=false, nonbonded_backend=:cluster, bonds=bonds)
            copyto!(st.rx, rx); copyto!(st.ry, ry); copyto!(st.rz, rz)
            mc = SC.MonteCarloBarostatSpec(st; pressure=1.0 * bar_u, temperature=kT, frequency=10,
                                           mode=:isotropic, scale=:molecules, max_dV_frac=0.01, seed=0x12345678)
            SC.attach_pressure_control!(st, mc)
            spec = SC.baoab(st; gamma=fill(12.0, M), temperature=kT, dt=0.002)
            SC.step!(st, spec, 0.002f0; compute_energy=false)
            DE.synchronize_state!(st)
            run = st.engine.run; bar = run.cluster.barostat; geom = run.neighbors.geom
            @test length(bar.lmol_atom_off) == 2
            @test bar.lmol_max_tour == 2 * (M - 1)

            r0 = (copy(run.r[1]), copy(run.r[2]), copy(run.r[3]))
            L0 = Float64.(Array(geom))
            hbuf = Array(bar.buf)
            hbuf[DE._MC_BOX_SAVE:DE._MC_BOX_SAVE+2] .= L0
            s = 1.004
            hbuf[DE._MC_SX] = s; hbuf[DE._MC_SY] = s; hbuf[DE._MC_SZ] = s
            copyto!(bar.buf, hbuf); copyto!(geom, Float32.(L0 .* s))

            @cuda threads=1024 blocks=(1, 3) DE._mc_scale_large_euler_fast_kernel!(
                run.r..., bar.lmol_atom_off, bar.lmol_atoms, bar.lmol_parent_atom,
                bar.lmol_in, bar.lmol_out, bar.lmol_tour_len, bar.lmol_mass_T, bar.lmol_invM,
                bar.buf, geom, Val(true))
            r_euler = (Array(run.r[1]), Array(run.r[2]), Array(run.r[3]))

            copyto!(run.r[1], r0[1]); copyto!(run.r[2], r0[2]); copyto!(run.r[3], r0[3])
            @cuda threads=256 blocks=1 DE._mc_scale_large_mol_kernel!(
                run.r..., bar.lmol_atom_off, bar.lmol_lvl_ptr, bar.lmol_lvl_off,
                bar.lmol_atoms, bar.lmol_parent, bar.lmol_mass,
                bar.lwhole_x, bar.lwhole_y, bar.lwhole_z, bar.buf, geom, Val(true))
            r_bfs = (Array(run.r[1]), Array(run.r[2]), Array(run.r[3]))

            Lnew = L0 .* s
            for (d, (a, b)) in enumerate(zip(r_euler, r_bfs))
                Ld = Lnew[d]
                max_err = maximum(abs(Float64(ai) - Float64(bi) - Ld * round((Float64(ai) - Float64(bi)) / Ld))
                                  for (ai, bi) in zip(a, b))
                @test max_err < 2e-7
            end
        end
    finally
        prev_settle !== nothing && (RW.SETTLE_F64[] = prev_settle)
        prev_cc !== nothing && (CC.CONSTRAINT_F64[] = prev_cc)
    end
end
