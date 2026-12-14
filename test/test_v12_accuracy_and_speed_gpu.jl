module V12AccuracyAndSpeedGPUChecks
# Comprehensive v1.2.0 GPU & CPU verification suite covering Streams A–D:
#   1. Stream A: P=5 & P=6 dual-mesh SMEM posq/s6_slot parity + 0 B PTX spill + Dispersion eps/8
#   2. Stream B: PiecewiseCubicTableF32 accuracy & analytic -dU/dr = F + pure-LJ DIRECT_IR2 parity
#   3. Stream C: Real :df64 SETTLE & ConstraintClusters, Rank-1 SVD LB dispersion, CRescale F64 shadow
#                box non-stalling, COMRemoverFeature (Workflow & low-level + DOF), Float64 unwrap/CSVR
#   4. Stream D: Biomolecule CSVR/NVE warp fast path, 8-family grouped bonded + Val(:vtrace) C-rescale
#                parity, MCOutOfPlace fused OOP scale+pack, RESPA NPT-MC/CR super-batches & inner scatter
using Test, CUDA, LinearAlgebra, Random, Statistics, ParticleDynamics

const SC  = ParticleDynamics.SimulationCore
const ES  = ParticleDynamics.Electrostatics
const CP  = ParticleDynamics.ClusterPairs
const DE  = ParticleDynamics.DeviceEngine
const BF  = ParticleDynamics.BondedForces
const RW  = ParticleDynamics.RigidWaterConstraints
const CC  = ParticleDynamics.ConstraintClusters
const NL  = ParticleDynamics.NeighborLists
const WF  = ParticleDynamics.Workflow

isdefined(Main, :BiomolecularFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures_biomolecular.jl"))
using Main.BiomolecularFixtures: BAR_GROMACS, COMP_WATER_GM, SPCE_HH_NM, SPCE_OH_NM, UNIT_GROMACS,
                                 build_peptide_ligand_system, build_water_box,
                                 max_bond_err, max_water_err

relrms(a, b) = norm(Float64.(a) .- Float64.(b)) / max(norm(Float64.(b)), 1e-30)

function _zero_local(fn, args...; maxregs::Int=0)
    ca = CUDA.cudaconvert.(args)
    ptx = maxregs > 0 ? sprint(io -> CUDA.code_ptx(io, fn, Tuple{typeof.(ca)...}; maxregs)) :
                        sprint(io -> CUDA.code_ptx(io, fn, Tuple{typeof.(ca)...}))
    k = maxregs > 0 ? (@cuda launch=false maxregs=maxregs fn(args...)) : (@cuda launch=false fn(args...))
    return !any(ln -> occursin(".local", ln), split(ptx, '\n')) && CUDA.memory(k).local == 0
end

function _eval_fresh_forces_v12(st::SC.SimulationState{T}) where {T}
    r0 = (Array(st.rx), Array(st.ry), Array(st.rz))
    f_step = (Array(st.fx), Array(st.fy), Array(st.fz))
    SC.invalidate_forces!(st)
    DE.with_engine_config(; mts_mesh_interval=1) do
        evaluate_configuration!(st, EvaluationRequest(; forces=true, energy=true))
    end
    CUDA.synchronize()
    f_ref = (Array(st.fx), Array(st.fy), Array(st.fz))
    @test Array(st.rx) == r0[1] && Array(st.ry) == r0[2] && Array(st.rz) == r0[3]
    return f_step, f_ref
end

if !CUDA.functional()
    @info "Skipping V12AccuracyAndSpeedGPUChecks (no CUDA device)"
else
@testset "ParticleDynamics v1.2.0 Full-Stack Accuracy & Speed Suite" verbose=true begin

    # ==========================================================================
    # 1. Stream A: P=5 & P=6 Dual-Mesh posq/s6_slot Parity & 0 B Local Spill
    # ==========================================================================
    @testset "1. Stream A: P=5 & P=6 Dual-Mesh posq/s6_slot Parity & 0 B Spill" begin
        for P in (5, 6)
            st, meta = build_water_box(Float32; nw_side=5, spacing_red=1.35, rc_red=2.20,
                                       with_esp=true, with_disp=true, mesh=(24, 24, 24),
                                       list_intervals=(20, 4), seed=1200 + P)
            # Rebuild Coulomb & dispersion solvers with explicit P-order C2 prolate window
            s0 = st.electrostatics.spec
            d0 = st.dispersion.spec
            win = ES.b2_window_for_precision(P, 1e-5, Float32)
            exc = Tuple{Int,Int,Float64}[(w[1], w[2], 0.0) for w in meta.waters]
            for w in meta.waters
                push!(exc, (w[1], w[3], 0.0), (w[2], w[3], 0.0))
            end
            espec_p = ES.ElectrostaticsSpec(;
                coulomb_prefactor=s0.coulomb_prefactor, relative_permittivity=s0.relative_permittivity,
                real_cutoff=s0.real_cutoff, split=s0.split, window=win, mesh=(24, 24, 24),
                influence=s0.influence, alias_order=s0.alias_order,
                net_charge=s0.net_charge, boundary=s0.boundary, real_space_modifier=s0.real_space_modifier)
            dspec_p = ES.DispersionSpec(;
                real_cutoff=d0.real_cutoff, split=d0.split, window=win, mesh=(24, 24, 24),
                influence=d0.influence, alias_order=d0.alias_order,
                real_space_modifier=d0.real_space_modifier, lb_switch_fraction=d0.lb_switch_fraction)
            SC.attach_electrostatics!(st, espec_p; exceptions=exc)
            SC.attach_dispersion!(st, dspec_p)
            sq = st.electrostatics
            sd = st.dispersion
            evaluate_configuration!(st, EvaluationRequest(; forces=true, energy=true))
            CUDA.synchronize()

            cl = st.engine.run.cluster
            eng = cl.eng; L = eng.list
            dw = ES.get_dual_workspace(sq, sd)
            geom = st.engine.run.neighbors.geom
            ord = cl.order; perm = cl.perm; nsup = cl.nsup
            s6 = SC.dispersion_weights(st)
            posq = L.posq; s6_slot = L.s6; bc = (L.sbcx, L.sbcy, L.sbcz)
            N = length(st.rx)

            # Reference: atom-ordered dual transform + gather
            fx_ref = CUDA.zeros(Float32, N); fy_ref = CUDA.zeros(Float32, N); fz_ref = CUDA.zeros(Float32, N)
            ep_ref = CUDA.zeros(Float32, N); vg_ref = CUDA.zeros(Float32, 6)
            ES.dual_mesh_transform!(dw, sq, sd, st.rx, st.ry, st.rz, st.charge, s6, true, ord;
                                    geom, perm, nsup, virial=true)
            ES.dual_mesh_gather!(dw, sq, sd, st.rx, st.ry, st.rz, st.charge, s6,
                                 fx_ref, fy_ref, fz_ref, ep_ref, vg_ref, true, ord;
                                 geom, set=true, perm, nsup)

            # Fast path: coalesced LDG.128 posq + s6_slot + bc
            fx_pq = CUDA.zeros(Float32, N); fy_pq = CUDA.zeros(Float32, N); fz_pq = CUDA.zeros(Float32, N)
            ep_pq = CUDA.zeros(Float32, N); vg_pq = CUDA.zeros(Float32, 6)
            ES.dual_mesh_transform!(dw, sq, sd, st.rx, st.ry, st.rz, st.charge, s6, true, ord;
                                    geom, perm, nsup, virial=true, posq, s6_slot, bc)
            ES.dual_mesh_gather!(dw, sq, sd, st.rx, st.ry, st.rz, st.charge, s6,
                                 fx_pq, fy_pq, fz_pq, ep_pq, vg_pq, true, ord;
                                 geom, set=true, perm, nsup, posq, s6_slot, bc)
            CUDA.synchronize()

            @test relrms(Array(fx_pq), Array(fx_ref)) < 5e-6
            @test relrms(Array(fy_pq), Array(fy_ref)) < 5e-6
            @test relrms(Array(fz_pq), Array(fz_ref)) < 5e-6
            @test relrms(Array(ep_pq), Array(ep_ref)) < 5e-6
            @test relrms(Array(vg_pq), Array(vg_ref)) < 5e-6

            # Verify 0 B PTX local spill on dual P=5/6 posq spread & gather kernels
            K1, K2, K3 = Int32.(sq.ws.mesh)
            cap_v = ES._spread_dual_tile_cap(Float32)
            @test _zero_local(ES._spread_dual_seq_posq_supercluster_kernel!,
                dw.grid_q_flat, dw.grid_d_flat, posq, s6_slot, nsup, geom, K1, K2, K3, sq.stencil, bc, Val(P), cap_v)
            @test _zero_local(ES._gather_dual_seq_posq_ad_lines_smem_kernel!,
                fx_pq, fy_pq, fz_pq, ep_pq, posq, s6_slot, perm, nsup,
                dw.grid_q_flat, dw.grid_d_flat, geom, K1, K2, K3, sq.stencil,
                0.0, 0.0, bc, Val(P), cap_v, Val(false), Val(true), nothing)
            DE._dispose!(st.engine)
        end

        # Dispersion eps_mesh = eps / 8 consistency
        for eps in (1e-4, 5e-5, 1e-5)
            p_c2 = WF.c2_dispersion_order_for_tolerance(eps)
            w_b2 = ES.b2_window_for_precision(p_c2, eps / 8, Float32)
            @test p_c2 >= 4
            @test w_b2.order == p_c2
        end
    end

    # ==========================================================================
    # 2. Stream B: PiecewiseCubicTableF32 Accuracy & Pure-LJ DIRECT_IR2 Parity
    # ==========================================================================
    @testset "2. Stream B: PiecewiseCubicTableF32 & Pure-LJ DIRECT_IR2 Parity" begin
        # 2a. PiecewiseCubicTableF32 accuracy & analytic force = -dU/dr (dPe/ds = -0.5 * Pf)
        rc = 1.0; rc2 = rc * rc
        f_smooth(s) = exp(-3.0 * s) / (1.0 + 0.5 * s)
        tbl = CP.fit_piecewise_cubic_f32(f_smooth, rc2, 1e-6; pe_rc2=0.0, energy_sign=-1.0)
        @test tbl isa CP.PiecewiseCubicTableF32
        max_f_err = 0.0
        for s in range(0.02, 0.96; length=50)
            f_t = Float64(CP.eval_cubic_table(tbl, Float32(s)))
            f_ref = f_smooth(s)
            max_f_err = max(max_f_err, abs(f_t - f_ref) / max(abs(f_ref), 1.0))
        end
        @test max_f_err < 2e-6
        # Verify analytic force-energy consistency: d(eval_cubic_table_energy)/ds = -0.5 * eval_cubic_table
        ds = 1e-3
        for s in range(0.05, 0.90; length=20)
            # Avoid straddling a bin boundary for clean central difference
            em = Float64(CP.eval_cubic_table_energy(tbl, Float32(s - ds)))
            ep = Float64(CP.eval_cubic_table_energy(tbl, Float32(s + ds)))
            fd = (ep - em) / (2.0 * ds)
            an = -0.5 * Float64(CP.eval_cubic_table(tbl, Float32(s)))
            @test isapprox(fd, an; rtol=5e-3, atol=1e-4)
        end

        # 2b. Pure-LJ DIRECT_IR2 parity between E=true and E=false
        rng = MersenneTwister(1202)
        N = 512; L = 8.5
        st = SC.build_simulation(; N=N, box=(L, L, L), nonbonded=:lj, cutoff=2.5f0, skin=0.4f0,
                                 cap=Int32(256), epsilon=1.0f0, sigma=1.0f0, mass=1.0f0, dt=0.002f0,
                                 precision=:f32, spatial_reorder=false, nonbonded_backend=:cluster,
                                 force_accumulation=:float32)
        m = 8; a = L / m
        rx = Float32[]; ry = Float32[]; rz = Float32[]
        for iz in 0:m-1, iy in 0:m-1, ix in 0:m-1
            push!(rx, Float32((ix + 0.5 + 0.12 * (rand(rng) - 0.5)) * a - 0.5 * L))
            push!(ry, Float32((iy + 0.5 + 0.12 * (rand(rng) - 0.5)) * a - 0.5 * L))
            push!(rz, Float32((iz + 0.5 + 0.12 * (rand(rng) - 0.5)) * a - 0.5 * L))
        end
        copyto!(st.rx, rx); copyto!(st.ry, ry); copyto!(st.rz, rz)
        evaluate_configuration!(st, EvaluationRequest(; forces=true, energy=false))
        CUDA.synchronize()
        f0 = (Array(st.fx), Array(st.fy), Array(st.fz))
        evaluate_configuration!(st, EvaluationRequest(; forces=true, energy=true))
        CUDA.synchronize()
        f1 = (Array(st.fx), Array(st.fy), Array(st.fz))
        @test relrms(f1[1], f0[1]) < 2e-6
        @test relrms(f1[2], f0[2]) < 2e-6
        @test relrms(f1[3], f0[3]) < 2e-6
        DE._dispose!(st.engine)
    end

    # ==========================================================================
    # 3. Stream C: DF64 SETTLE & CC, Rank-1 SVD LB, CRescale Shadow Box, COMRemover
    # ==========================================================================
    @testset "3. Stream C: Core Numerical Accuracy & Precision Hardening" begin
        # 3a. Default settle_mode == :df64 & constraint_mode == :df64
        st_m, meta_m = build_peptide_ligand_system(Float32; with_esp=true, with_disp=false,
                                                   list_intervals=(20, 4), seed=1203)
        @test RW.effective_settle_mode(st_m.rigid_water.workspace) === :df64
        @test CC.effective_constraint_mode(st_m.constraint_clusters.workspace) === :df64
        sp_m = SC.baoab_fast(st_m; friction_rate=1.0f0, temperature=Float32(meta_m.kT), dt=0.002f0)
        SC.step_many!(st_m, sp_m, 0.002f0, 40; compute_energy=false)
        DE.synchronize_state!(st_m)
        doh, dhh = max_water_err(st_m, meta_m.waters, SPCE_OH_NM, SPCE_HH_NM)
        dxh = max_bond_err(st_m, vcat(meta_m.star_cons, meta_m.gen_cons))
        @test doh < 5e-7
        @test dhh < 5e-7
        @test dxh.abs < 5e-7

        # Verify 0 B local spill on _cc_rattle_warp_df64_kernel!
        run_m = st_m.engine.run; cc_m = DE._cc_feature(run_m); s_m = cc_m.ws.stars
        s1, n1 = CC.star_range(s_m, 1); s2, n2 = CC.star_range(s_m, 2); s3, n3 = CC.star_range(s_m, 3)
        cw_m = (Int32(s1), Int32(n1), Int32(s2), Int32(n2), Int32(s3), Int32(n3),
                Int32(cld(n1, 16)), Int32(cld(n2, 10)), Int32(cld(n3, 8)))
        @test _zero_local(DE._cc_rattle_warp_df64_kernel!,
            CC.star_topo(s_m), CC.star_invm_ff(s_m), CC.star_refs(s_m), cc_m.ws.status,
            run_m.r, run_m.v, run_m.neighbors.geom, DE._cc_latch_cfg(run_m),
            cw_m, Val(false), Val(true))
        DE._dispose!(st_m.engine)

        # 3b. Rank-1 SVD Lorentz-Berthelot dispersion charges (s6_a >= 0, lower residual than geom mean)
        sig = [0.30, 0.38, 0.44]
        eps = [0.20, 0.85, 0.45]
        cnt = [800, 150, 50]
        rc_lb = 1.0
        tbl_lb = Vector{NTuple{4,Float64}}(undef, 9)
        for a in 1:3, b in 1:3
            sab = 0.5 * (sig[a] + sig[b])
            eab = sqrt(eps[a] * eps[b])
            c6 = 4.0 * eab * sab^6; c12 = 4.0 * eab * sab^12
            tbl_lb[(a - 1) * 3 + b] = (c6, c12, rc_lb^2, 0.0)
        end
        s6_svd, _ = CP._table_dispersion_weights(tbl_lb, 3; counts=cnt)
        @test all(>=(0.0), s6_svd)
        C6_exact = [4.0 * sqrt(eps[a] * eps[b]) * (0.5 * (sig[a] + sig[b]))^6 for a in 1:3, b in 1:3]
        s6_geom = [sqrt(4.0 * eps[a] * sig[a]^6) for a in 1:3]
        w = cnt ./ sum(cnt)
        res_svd  = sum(w[a] * w[b] * (s6_svd[a] * s6_svd[b] - C6_exact[a, b])^2 for a in 1:3, b in 1:3)
        res_geom = sum(w[a] * w[b] * (s6_geom[a] * s6_geom[b] - C6_exact[a, b])^2 for a in 1:3, b in 1:3)
        @test res_svd <= res_geom + 1e-12

        # 3c. CRescale Float64 shadow box non-stalling on tiny Float32 volume moves
        st_cr, _ = build_water_box(Float32; nw_side=5, spacing_red=1.35, rc_red=2.20,
                                   with_esp=true, with_disp=false, mesh=(24, 24, 24),
                                   list_intervals=(20, 4), seed=1204)
        L0_cr = Float64(st_cr.box3[1])
        # Large tau=5000 + small dt=0.0005 -> per-event |s - 1| ~ 1e-8 (< Float32 eps!)
        # Shadow Float64 box accumulates smoothly instead of stalling at L0_cr!
        cr_tiny = SC.StochasticCellRescalingState(st_cr; pressure=10.0, kT=1.0, compressibility=1e-4, tau=5000.0, seed=1204)
        SC.attach_pressure_control!(st_cr, cr_tiny; interval=2)
        sp_cr = SC.baoab_fast(st_cr; friction_rate=1.0f0, temperature=1.0f0, dt=0.0005f0)
        SC.step_many!(st_cr, sp_cr, 0.0005f0, 200; compute_energy=false)
        DE.synchronize_state!(st_cr)
        buf_cr = Array(st_cr.engine.run.cluster.barostat.buf)
        @test buf_cr[DE._BARO_EVENTS] == 100.0
        @test buf_cr[DE._BARO_L64] != L0_cr
        DE._dispose!(st_cr.engine)

        # 3d. COMRemoverFeature (low-level + DOF subtraction + Workflow default nstcomm=100)
        st_com, _ = build_water_box(Float32; nw_side=4, spacing_red=1.40, rc_red=2.20,
                                    with_esp=true, with_disp=false, mesh=(24, 24, 24),
                                    list_intervals=(20, 4), seed=1205)
        # Inject uniform COM drift velocity (0.5, -0.3, 0.2)
        st_com.vx .+= 0.5f0; st_com.vy .-= 0.3f0; st_com.vz .+= 0.2f0
        SC.set_com_removal!(st_com; interval=5)
        sp_com = SC.csvr(st_com; temperature=1.0f0, tau=0.2f0)
        SC.step_many!(st_com, sp_com, 0.002f0, 20; compute_energy=false)
        DE.synchronize_state!(st_com)
        m_h = Float64.(Array(st_com.mass_particle))
        vcm_x = sum(m_h .* Float64.(Array(st_com.vx))) / sum(m_h)
        vcm_y = sum(m_h .* Float64.(Array(st_com.vy))) / sum(m_h)
        vcm_z = sum(m_h .* Float64.(Array(st_com.vz))) / sum(m_h)
        @test abs(vcm_x) < 1e-5 && abs(vcm_y) < 1e-5 && abs(vcm_z) < 1e-5
        # Verify DOF subtracts D=3 for COM removal
        run_com = st_com.engine.run
        @test DE.has_feature(run_com, DE.COMRemoverFeature)
        dof_expected = 3 * length(st_com.rx) - 3 * length(st_com.rigid_water.workspace.atoms) - 3
        @test Int(only(Array(run_com.thermostat.dof))) == dof_expected
        DE._dispose!(st_com.engine)

        # Workflow defaults: CSVR & NoseHooverChain have nstcomm=100 by default
        @test WF.CSVR(kT=1.0, tau=0.1).nstcomm == 100
        @test WF.CSVR(kT=1.0, tau=0.1, nstcomm=0).nstcomm == 0
        @test WF.NoseHooverChain(kT=1.0, tau=0.1).nstcomm == 100
        @test WF.NoseHooverChain(kT=1.0, tau=0.1, nstcomm=0).nstcomm == 0
    end

    # ==========================================================================
    # 4. Stream D: Biomolecule CSVR/NVE Fast Path, 8-Family Bonded Val(:vtrace),
    #              MCOutOfPlace OOP Scale+Pack, RESPA NPT Super-Batches & Inner Scatter
    # ==========================================================================
    @testset "4. Stream D: Engine, Bonded, MCOutOfPlace & RESPA NPT Throughput" begin
        # 4a. Biomolecule CSVR & NVE fast path (ConstraintClusters k=1..3 stars + RigidWater warp fusion)
        for mode in (:csvr, :nve)
            st_a, meta_a = build_peptide_ligand_system(Float32; with_esp=true, with_disp=false,
                                                       list_intervals=(20, 4), seed=1210)
            st_b, _ = build_peptide_ligand_system(Float32; with_esp=true, with_disp=false,
                                                  list_intervals=(20, 4), seed=1210)
            # Keep k=1..3 stars (g.n == 0, standard protein/nucleic X-H constraints) to exercise warp VV fusion
            for s_x in (st_a, st_b)
                s_x.constraint_clusters = nothing
                SC.attach_constraint_clusters!(s_x, meta_a.star_cons; tolerance=1e-7, maxiter=200, project_initial=true)
                CC.constrain_velocities!(s_x.constraint_clusters.workspace, s_x.rx, s_x.ry, s_x.rz,
                                         s_x.vx, s_x.vy, s_x.vz, s_x.box3)
                CC.save_reference!(s_x.constraint_clusters.workspace, s_x.rx, s_x.ry, s_x.rz)
                SC.invalidate_forces!(s_x)
            end
            kT = Float32(meta_a.kT)
            sp_a = mode === :csvr ? SC.csvr(st_a; temperature=kT, tau=0.5f0) : SC.nve(st_a)
            sp_b = mode === :csvr ? SC.csvr(st_b; temperature=kT, tau=0.5f0) : SC.nve(st_b)
            # Single-step vs batched step_many! (reset RNG so both CSVR engines draw the exact same Philox seed)
            Random.seed!(999123)
            for _ in 1:40
                SC.step!(st_a, sp_a, 0.001f0; compute_energy=false)
            end
            DE.synchronize_state!(st_a)
            Random.seed!(999123)
            SC.step_many!(st_b, sp_b, 0.001f0, 40; compute_energy=false)
            DE.synchronize_state!(st_b)

            @test DE.rw_fast_path(st_b.engine.run)
            @test DE._vv_interstep_fusable(st_b.engine.run)
            @test relrms(Array(st_b.rx), Array(st_a.rx)) < 1e-5
            @test relrms(Array(st_b.ry), Array(st_a.ry)) < 1e-5
            @test relrms(Array(st_b.rz), Array(st_a.rz)) < 1e-5
            @test relrms(Array(st_b.vx), Array(st_a.vx)) < 1e-4
            doh, dhh = max_water_err(st_b, meta_a.waters, SPCE_OH_NM, SPCE_HH_NM)
            dxh = max_bond_err(st_b, meta_a.star_cons)
            @test doh < 5e-7 && dhh < 5e-7 && dxh.abs < 5e-7

            # Verify 0 B local spill on _cc_vv_fused_step_warp_kernel!
            if mode === :csvr
                run_b = st_b.engine.run; eng_b = run_b.cluster.eng
                rw_b = DE._rw_feature(run_b); cc_b = DE._cc_feature(run_b); s_b = cc_b.ws.stars
                free_ids, free_im = DE._get_cc_free_solute(rw_b, cc_b)
                s1, n1 = CC.star_range(s_b, 1); s2, n2 = CC.star_range(s_b, 2); s3, n3 = CC.star_range(s_b, 3)
                cw_b = (Int32(s1), Int32(n1), Int32(s2), Int32(n2), Int32(s3), Int32(n3),
                        Int32(cld(n1, 16)), Int32(cld(n2, 10)), Int32(cld(n3, 8)))
                lflags, lref0, lpref0, tb2, tp2, lfixed = DE._rw_list_args(Float32, eng_b)
                posq_cfg, charged = DE._rw_posq_cfg(run_b, true)
                th_b = run_b.thermostat
                mi_b = findfirst(f -> f isa DE.MassFeature, run_b.features)
                dtT = 0.001f0; dt64 = Float64(dtT); inv_dt64 = inv(dt64)
                ctrl_b = (max(Float32(cc_b.ws.tolerance), 1.0f-11), cc_b.ws.maxiter, dtT,
                          RW.FloatFloat(dt64), RW.FloatFloat(inv_dt64), Float32(inv_dt64))
                thermo_b = (th_b.bath_id, th_b.scale, th_b.kacc, th_b.nacc)
                @test _zero_local(DE._cc_vv_fused_step_warp_kernel!,
                    run_b.neighbors.state, CC.star_topo(s_b), CC.star_dsq_ff(s_b), CC.star_invm_ff(s_b),
                    cc_b.ws.status, free_ids, free_im, run_b.features[mi_b].im, inv(Float32(run_b.mass)),
                    run_b.r, run_b.v, run_b.f, run_b.r, run_b.neighbors.geom,
                    ctrl_b, thermo_b, lflags, lref0, lpref0, posq_cfg,
                    Float32(tb2), Float32(tp2), cw_b,
                    Val(true), Val(true), Val(false), Val(lfixed), Val(true), Val(charged);
                    maxregs=DE.RW_DF64_MAXREGS)
            end
            DE._dispose!(st_a.engine); DE._dispose!(st_b.engine)
        end

        # 4b. Grouped bonded kernel (>= 8 families) + Val(:vtrace) exact C-rescale parity + 0 B spill
        @test BF._BONDED_GROUP_MAX >= 8
        st_bv, _ = build_peptide_ligand_system(Float32; with_esp=true, with_disp=false,
                                               list_intervals=(20, 4), seed=1211)
        evaluate_configuration!(st_bv, EvaluationRequest(; forces=true, energy=true))
        CUDA.synchronize()
        run_bv = st_bv.engine.run
        bf_idx = findfirst(f -> f isa DE.BondedTermsFeature, run_bv.features)
        bf = run_bv.features[bf_idx]
        # Reference bonded virial trace from per-atom virial rows
        N_bv = length(st_bv.rx)
        fx_z = CUDA.zeros(Float32, N_bv); fy_z = CUDA.zeros(Float32, N_bv); fz_z = CUDA.zeros(Float32, N_bv)
        e_z = CUDA.zeros(Float32, N_bv); v_z = CUDA.zeros(Float32, N_bv, 6)
        BF._evaluate_families_direct!(bf.terms, st_bv.rx, st_bv.ry, st_bv.rz, st_bv.box3,
                                      fx_z, fy_z, fz_z, e_z, v_z, Val(true))
        CUDA.synchronize()
        vh = Array(v_z)
        w_ref = sum(Float64.(vh[:, 1]) .+ Float64.(vh[:, 2]) .+ Float64.(vh[:, 3]))
        # Val(:vtrace) direct warp-reduced virial trace
        fx_t = CUDA.zeros(Float32, N_bv); fy_t = CUDA.zeros(Float32, N_bv); fz_t = CUDA.zeros(Float32, N_bv)
        vtr = CUDA.zeros(Float64, 1)
        BF._evaluate_families_direct!(bf.terms, st_bv.rx, st_bv.ry, st_bv.rz, st_bv.box3,
                                      fx_t, fy_t, fz_t, nothing, vtr, Val(:vtrace))
        CUDA.synchronize()
        w_vtr = only(Array(vtr))
        @test isapprox(w_vtr, w_ref; rtol=5e-6, atol=1e-5)
        @test relrms(Array(fx_t), Array(fx_z)) < 1e-6
        @test relrms(Array(fy_t), Array(fy_z)) < 1e-6
        @test relrms(Array(fz_t), Array(fz_z)) < 1e-6
        # Verify 0 B local spill on _grouped_bonded_kernel! with Val(:vtrace)
        ch_bv = BF._bonded_direct_chunks(bf.terms.families, 128, false)[1]
        if ch_bv[1]
            @test _zero_local(BF._grouped_bonded_kernel!,
                ch_bv[2], ch_bv[3], st_bv.rx, st_bv.ry, st_bv.rz, run_bv.neighbors.geom,
                fx_t, fy_t, fz_t, nothing, vtr,
                bf.terms.status, run_bv.neighbors.state, Int(NL.DN_ERROR), Int64(NL.DN_FEATURE_ERROR),
                bf.slot_of, Val(3), Val(:vtrace))
        end
        DE._dispose!(st_bv.engine)

        # 4c. RESPA (mts_mesh_interval=2) NPT-MC & NPT-CR super-batches + biomolecule inner scatter fusion
        for baro in (:mc, :cr)
            st_r, meta_r = build_peptide_ligand_system(Float32; with_esp=true, with_disp=false,
                                                       list_intervals=(20, 4), seed=1212)
            kT = Float64(meta_r.kT)
            if baro === :mc
                mc_r = SC.MonteCarloBarostatSpec(st_r; pressure=1.0 * BAR_GROMACS, temperature=kT,
                                                 frequency=10, mode=:isotropic, scale=:molecules,
                                                 max_dV_frac=0.008, seed=0x1212)
                SC.attach_pressure_control!(st_r, mc_r)
            else
                cr_r = SC.StochasticCellRescalingState(st_r; pressure=1.0 * BAR_GROMACS, kT=kT,
                                                       compressibility=COMP_WATER_GM, tau=1.0, seed=0x1213)
                SC.attach_pressure_control!(st_r, cr_r; interval=10)
            end
            sp_r = SC.baoab_fast(st_r; friction_rate=1.0f0, temperature=Float32(kT), dt=0.002f0)
            DE.with_engine_config(; mts_mesh_interval=2) do
                # Run 160 steps = 16 full NPT cycles (clears 3-pair matched-signature MeshTune window + caches RESPA super-batch!)
                SC.step_many!(st_r, sp_r, 0.002f0, 160; compute_energy=false)
                DE.synchronize_state!(st_r)
                @test st_r.engine.run.cluster.mts_interval == 2
                @test st_r.engine.run.cluster.respa_phase == 0
                # Confirm super-batch & biomolecule inner scatter mode == 1 were used!
                @test DE._cluster_scatter_fuse_mode(st_r.engine.run, st_r.engine.run.cluster; skip_mesh=true) == 1
                @test !isempty(st_r.engine.batches)
                @test any(k -> k isa Tuple && (k[1] === :npt_mc_cycle || k[1] === :npt_cr_cycle),
                          keys(st_r.engine.batches))
                if baro === :mc
                    @test st_r.pressure_control.control.attempts == 16
                    # Verify 0 B spill on OOP water scale+pack kernel
                    bar_m = st_r.engine.run.cluster.barostat
                    posq_cfg, charged = DE._rw_posq_cfg(st_r.engine.run, true)
                    @test _zero_local(DE._mc_scale_water_oop_pack_kernel!,
                        bar_m.r_save..., st_r.engine.run.r..., bar_m.waters[1], bar_m.water_f23,
                        bar_m.buf, bar_m.geom_trial, posq_cfg, Val(true), Val(true), Val(charged))
                else
                    @test st_r.pressure_control.control.events == 16
                end
            end
            # Verify exact physical boundary forces match fresh M=1 evaluation!
            f_step, f_ref = _eval_fresh_forces_v12(st_r)
            @test relrms(f_step[1], f_ref[1]) < 5e-6
            @test relrms(f_step[2], f_ref[2]) < 5e-6
            @test relrms(f_step[3], f_ref[3]) < 5e-6
            doh, dhh = max_water_err(st_r, meta_r.waters, SPCE_OH_NM, SPCE_HH_NM)
            dxh = max_bond_err(st_r, vcat(meta_r.star_cons, meta_r.gen_cons))
            @test doh < 5e-7 && dhh < 5e-7 && dxh.abs < 5e-7
            DE._dispose!(st_r.engine)
        end
    end

end
end # CUDA.functional()
end # module
