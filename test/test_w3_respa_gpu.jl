module W3RespaGPUChecks
# Comprehensive GPU verification suite for Track W3-B (Reciprocal-Space Multiple
# Time Stepping: BAOAB-RESPA / r-RESPA, M >= 1):
#   1. `f_scale` parity in `mesh_gather!` & `dual_mesh_gather!` (single & dual, SMEM & line,
#      F32 & F64, forces scaled by M while Epot & Vglobal remain 1x) + 0 B local spill check
#   2. `M = 1` bit-identical parity & zero extra buffers vs default
#   3. `M = 2` exact NVE (`r-RESPA`) total energy conservation & exact time reversibility
#   4. `M = 2` & `M = 3` exact physical boundary `st.fx/fy/fz` parity (batch `step_many!` + single `step!`)
#   5. `M = 2` BAOAB-RESPA NVT on rigid water + solute (`ConstraintClusters`) with PME/ESP & LJPME/DispersionESP
#   6. `M = 2` CSVR-RESPA on rigid water
#   7. `M = 2` NPT-MC and NPT-CR RESPA (interval divisibility check, stability & boundary force parity)
#   8. `M = 2` throughput diagnostic vs `M = 1`
using Test, CUDA, LinearAlgebra, Random, Statistics, ParticleDynamics

const SC = ParticleDynamics.SimulationCore
const ES = ParticleDynamics.Electrostatics
const DE = ParticleDynamics.DeviceEngine
const CP = ParticleDynamics.ClusterPairs

isdefined(Main, :BiomolecularFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures_biomolecular.jl"))
using Main.BiomolecularFixtures: BAR_GROMACS, COMP_WATER_GM, SPCE_HH_NM, SPCE_OH_NM, UNIT_GROMACS,
                                 build_peptide_ligand_system, build_water_box,
                                 max_bond_err, max_rattle_water_err, max_water_err, time_scale

relrms(a, b) = norm(Float64.(a) .- Float64.(b)) / max(norm(Float64.(b)), 1e-30)

function _eval_fresh_forces(st::SC.SimulationState{T}) where {T}
    # Force an exact full M=1 evaluation at the exact same positions without changing coordinates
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

if CUDA.functional()
@testset "Track W3-B: BAOAB-RESPA / r-RESPA GPU Suite" verbose=true begin

    @testset "1. f_scale Parity & Zero Spill in mesh_gather! and dual_mesh_gather!" begin
        for T in (Float32, Float64)
            st, meta = build_water_box(T; nw_side=4, spacing_red=1.40, rc_red=2.20,
                                       with_esp=true, with_disp=true, mesh=(24, 24, 24),
                                       list_intervals=(20, 4), seed=7101)
            evaluate_configuration!(st, EvaluationRequest(; forces=true, energy=true))
            CUDA.synchronize()
            eng = st.engine.run.cluster.eng
            sq = st.electrostatics
            sd = st.dispersion
            dw = ES.get_dual_workspace(sq, sd)
            N = length(st.rx)
            geom = st.engine.run.neighbors.geom
            ord = st.engine.run.cluster.order
            perm = st.engine.run.cluster.perm
            nsup = st.engine.run.cluster.nsup
            s6 = SC.dispersion_weights(st)
            posq = CP._use_f32_shift_active(eng) ? eng.list.posq : nothing
            s6_slot = (posq !== nothing && eng.dispersion) ? eng.list.s6 : nothing
            tol = T === Float32 ? 2e-6 : 1e-13

            # 1a. Single-mesh Coulomb gather (SMEM & line)
            ES.mesh_transform!(sq, st.rx, st.ry, st.rz, st.charge, true, ord; geom, perm, nsup)
            for (pm, ns_a, pq_a) in ((perm, nsup, nothing), (perm, nsup, posq), (nothing, nothing, nothing))
                fx1 = CUDA.zeros(T, N); fy1 = CUDA.zeros(T, N); fz1 = CUDA.zeros(T, N)
                ep1 = CUDA.zeros(T, N); vg1 = CUDA.zeros(T, 6)
                fx2 = CUDA.zeros(T, N); fy2 = CUDA.zeros(T, N); fz2 = CUDA.zeros(T, N)
                ep2 = CUDA.zeros(T, N); vg2 = CUDA.zeros(T, 6)
                ES.mesh_gather!(sq, st.rx, st.ry, st.rz, st.charge, fx1, fy1, fz1, ep1, vg1, true, ord;
                                geom, set=true, perm=pm, nsup=ns_a, posq=pq_a, f_scale=1)
                ES.mesh_gather!(sq, st.rx, st.ry, st.rz, st.charge, fx2, fy2, fz2, ep2, vg2, true, ord;
                                geom, set=true, perm=pm, nsup=ns_a, posq=pq_a, f_scale=2)
                CUDA.synchronize()
                @test relrms(Array(fx2), 2.0 .* Array(fx1)) < tol
                @test relrms(Array(fy2), 2.0 .* Array(fy1)) < tol
                @test relrms(Array(fz2), 2.0 .* Array(fz1)) < tol
                @test relrms(Array(ep2), Array(ep1)) < tol
                @test relrms(Array(vg2), Array(vg1)) < tol
            end

            # 1b. Dual-mesh gather (SMEM P=4 & line)
            ES.dual_mesh_transform!(dw, sq, sd, st.rx, st.ry, st.rz, st.charge, s6, true, ord; geom, perm, nsup)
            for (pm, ns_a, pq_a, s6_a) in ((perm, nsup, nothing, nothing), (perm, nsup, posq, s6_slot), (nothing, nothing, nothing, nothing))
                fx1 = CUDA.zeros(T, N); fy1 = CUDA.zeros(T, N); fz1 = CUDA.zeros(T, N)
                ep1 = CUDA.zeros(T, N); vg1 = CUDA.zeros(T, 6)
                fx3 = CUDA.zeros(T, N); fy3 = CUDA.zeros(T, N); fz3 = CUDA.zeros(T, N)
                ep3 = CUDA.zeros(T, N); vg3 = CUDA.zeros(T, 6)
                ES.dual_mesh_gather!(dw, sq, sd, st.rx, st.ry, st.rz, st.charge, s6, fx1, fy1, fz1, ep1, vg1, true, ord;
                                     geom, set=true, perm=pm, nsup=ns_a, posq=pq_a, s6_slot=s6_a, f_scale=1)
                ES.dual_mesh_gather!(dw, sq, sd, st.rx, st.ry, st.rz, st.charge, s6, fx3, fy3, fz3, ep3, vg3, true, ord;
                                     geom, set=true, perm=pm, nsup=ns_a, posq=pq_a, s6_slot=s6_a, f_scale=3)
                CUDA.synchronize()
                @test relrms(Array(fx3), 3.0 .* Array(fx1)) < tol
                @test relrms(Array(fy3), 3.0 .* Array(fy1)) < tol
                @test relrms(Array(fz3), 3.0 .* Array(fz1)) < tol
                @test relrms(Array(ep3), Array(ep1)) < tol
                @test relrms(Array(vg3), Array(vg1)) < tol
            end

            # 1c. Zero PTX .local spill for Float32 f_scale != 1 gather kernels
            if T === Float32
                K1, K2, K3 = Int32.(sq.ws.mesh)
                P_st = ES._stencil_order(sq.stencil)
                fx = CUDA.zeros(Float32, N); fy = CUDA.zeros(Float32, N); fz = CUDA.zeros(Float32, N); ep = CUDA.zeros(Float32, N)
                k_sg = @cuda launch=false ES._gather_ad_lines_smem_kernel!(
                    fx, fy, fz, ep, st.rx, st.ry, st.rz, st.charge, perm, nsup, sq.ws.grid_flat, geom,
                    K1, K2, K3, sq.stencil, 0.0, Val(1280), Val(false), Val(true), 2.0f0)
                k_dg = if P_st == 4
                    @cuda launch=false ES._gather_dual_p4_ad_lines_smem_kernel!(
                        fx, fy, fz, ep, st.rx, st.ry, st.rz, st.charge, s6, perm, nsup,
                        dw.grid_q_flat, dw.grid_d_flat, geom, K1, K2, K3, sq.stencil, 0.0, 0.0,
                        Val(1728), Val(false), Val(true), 2.0f0)
                else
                    @cuda launch=false ES._gather_dual_seq_ad_lines_smem_kernel!(
                        fx, fy, fz, ep, st.rx, st.ry, st.rz, st.charge, s6, perm, nsup,
                        dw.grid_q_flat, dw.grid_d_flat, geom, K1, K2, K3, sq.stencil, 0.0, 0.0,
                        Val(P_st), Val(1728), Val(false), Val(true), 2.0f0)
                end
                @test CUDA.memory(k_sg).local == 0
                @test CUDA.memory(k_dg).local == 0
                if posq !== nothing
                    k_spq = @cuda launch=false ES._gather_ad_lines_posq_smem_kernel!(
                        fx, fy, fz, ep, posq, perm, nsup, sq.ws.grid_flat, geom,
                        K1, K2, K3, sq.stencil, 0.0, nothing, Val(1280), Val(false), Val(true), 2.0f0)
                    @test CUDA.memory(k_spq).local == 0
                    if s6_slot !== nothing
                        k_dpq = if P_st == 4
                            @cuda launch=false ES._gather_dual_p4_posq_ad_lines_smem_kernel!(
                                fx, fy, fz, ep, posq, s6_slot, perm, nsup, dw.grid_q_flat, dw.grid_d_flat, geom,
                                K1, K2, K3, sq.stencil, 0.0, 0.0, nothing, Val(1728), Val(false), Val(true), 2.0f0)
                        else
                            @cuda launch=false ES._gather_dual_seq_posq_ad_lines_smem_kernel!(
                                fx, fy, fz, ep, posq, s6_slot, perm, nsup, dw.grid_q_flat, dw.grid_d_flat, geom,
                                K1, K2, K3, sq.stencil, 0.0, 0.0, nothing, Val(P_st), Val(1728), Val(false), Val(true), 2.0f0)
                        end
                        @test CUDA.memory(k_dpq).local == 0
                    end
                end
            end
            st = nothing; GC.gc(); CUDA.reclaim()
        end
    end

    @testset "2. M = 1 Exact Parity & Zero Extra Buffers" begin
        # 2a. Unmeshed Float32: zero extra buffers & exact parity within FP32 atomic rounding
        st0a, m0a = build_water_box(Float32; nw_side=4, spacing_red=1.35, rc_red=2.10, skin_red=0.35,
                                    u=UNIT_GROMACS, dt_red=0.002 / time_scale(UNIT_GROMACS),
                                    with_esp=false, with_disp=false, force_accumulation=:fixed64,
                                    list_intervals=(20, 4), seed=7200)
        st0b, m0b = build_water_box(Float32; nw_side=4, spacing_red=1.35, rc_red=2.10, skin_red=0.35,
                                    u=UNIT_GROMACS, dt_red=0.002 / time_scale(UNIT_GROMACS),
                                    with_esp=false, with_disp=false, force_accumulation=:fixed64,
                                    list_intervals=(20, 4), seed=7200)
        step_many!(st0a, SC.nve(st0a), m0a.dt, 40)
        DE.with_engine_config(; mts_mesh_interval=1) do
            step_many!(st0b, SC.nve(st0b), m0b.dt, 40)
        end
        CUDA.synchronize()
        @test st0b.engine.run.cluster.f_slow === nothing
        @test st0b.engine.respa_singles === nothing
        @test st0b.engine.run.cluster.mts_interval == 1
        @test relrms(Array(st0a.rx), Array(st0b.rx)) < 1e-6
        @test relrms(Array(st0a.vx), Array(st0b.vx)) < 1e-5
        @test relrms(Array(st0a.fx), Array(st0b.fx)) < 1e-5
        st0a = nothing; st0b = nothing

        # 2b. Meshed Float32 ESP: zero extra buffers & exact parity within FP32 spread-atomic rounding
        st1, m1 = build_water_box(Float32; nw_side=4, spacing_red=1.35, rc_red=2.10, skin_red=0.35,
                                  u=UNIT_GROMACS, dt_red=0.002 / time_scale(UNIT_GROMACS),
                                  with_esp=true, with_disp=false, mesh=(24, 24, 24),
                                  force_accumulation=:fixed64, list_intervals=(20, 4), seed=7201)
        st2, m2 = build_water_box(Float32; nw_side=4, spacing_red=1.35, rc_red=2.10, skin_red=0.35,
                                  u=UNIT_GROMACS, dt_red=0.002 / time_scale(UNIT_GROMACS),
                                  with_esp=true, with_disp=false, mesh=(24, 24, 24),
                                  force_accumulation=:fixed64, list_intervals=(20, 4), seed=7201)
        sp1 = SC.nve(st1); sp2 = SC.nve(st2)
        step_many!(st1, sp1, m1.dt, 40)
        DE.with_engine_config(; mts_mesh_interval=1) do
            step_many!(st2, sp2, m2.dt, 40)
        end
        CUDA.synchronize()
        @test st2.engine.run.cluster.f_slow === nothing
        @test st2.engine.respa_singles === nothing
        @test st2.engine.run.cluster.mts_interval == 1
        @test relrms(Array(st1.rx), Array(st2.rx)) < 1e-6
        @test relrms(Array(st1.ry), Array(st2.ry)) < 1e-6
        @test relrms(Array(st1.rz), Array(st2.rz)) < 1e-6
        @test relrms(Array(st1.vx), Array(st2.vx)) < 1e-5
        @test relrms(Array(st1.fx), Array(st2.fx)) < 1e-5
        st1 = nothing; st2 = nothing; GC.gc(); CUDA.reclaim()
    end

    @testset "3. M = 2 Exact NVE (r-RESPA) Energy Conservation & Time-Reversibility" begin
        dt_ps = 0.002
        st, meta = build_water_box(Float64; nw_side=4, spacing_red=1.35, rc_red=2.10,
                                   skin_red=0.35, dt_red=dt_ps / time_scale(UNIT_GROMACS),
                                   kT_red=2.4943 / UNIT_GROMACS.E, u=UNIT_GROMACS,
                                   with_esp=true, with_disp=false, mesh=(24, 24, 24),
                                   list_intervals=(20, 4), seed=7301)
        N = length(st.rx)
        # Brief NVT warmup to relax initial lattice overlaps before NVE
        Random.seed!(7302)
        sp_warm = SC.baoab(st; gamma=5.0 .* meta.masses, temperature=meta.kT, dt=dt_ps)
        step_many!(st, sp_warm, dt_ps, 200)
        CUDA.synchronize()

        # 3a. Exact time-reversibility over 20 steps (10 macro-steps) with M = 2
        sp_nve = SC.nve(st)
        DE.with_engine_config(; mts_mesh_interval=2) do
            evaluate_configuration!(st, EvaluationRequest(; forces=true, energy=true))
            r0 = (Array(st.rx), Array(st.ry), Array(st.rz))
            v0 = (Array(st.vx), Array(st.vy), Array(st.vz))
            step_many!(st, sp_nve, dt_ps, 20)
            CUDA.synchronize()
            st.vx .= -st.vx; st.vy .= -st.vy; st.vz .= -st.vz
            step_many!(st, sp_nve, dt_ps, 20)
            CUDA.synchronize()
            @test maximum(abs.(Array(st.rx) .- r0[1])) < 1e-8
            @test maximum(abs.(Array(st.ry) .- r0[2])) < 1e-8
            @test maximum(abs.(Array(st.rz) .- r0[3])) < 1e-8
            @test maximum(abs.(Array(st.vx) .+ v0[1])) < 1e-7
            @test maximum(abs.(Array(st.vy) .+ v0[2])) < 1e-7
            @test maximum(abs.(Array(st.vz) .+ v0[3])) < 1e-7
            # Restore forward velocity
            st.vx .= -st.vx; st.vy .= -st.vy; st.vz .= -st.vz
            SC.invalidate_forces!(st)
        end

        # 3b. 500-step NVE energy conservation at dt = 0.002 ps (outer_dt = 0.004 ps)
        energies = Float64[]
        DE.with_engine_config(; mts_mesh_interval=2) do
            evaluate_configuration!(st, EvaluationRequest(; forces=true, energy=true))
            push!(energies, total_potential_energy(st) + total_kinetic_energy(st))
            for blk in 1:25
                step_many!(st, sp_nve, dt_ps, 20)
                evaluate_configuration!(st, EvaluationRequest(; forces=true, energy=true))
                push!(energies, total_potential_energy(st) + total_kinetic_energy(st))
            end
        end
        CUDA.synchronize()
        @test all(isfinite, energies)
        dE_per_atom = (maximum(energies) - minimum(energies)) / N
        drift_per_atom = abs(energies[end] - energies[1]) / N
        @test dE_per_atom < 0.05
        @test drift_per_atom < 0.02
        werr = max_water_err(st, meta.waters, meta.oh, meta.hh)
        rerr = max_rattle_water_err(st, meta.waters, meta.oh, meta.hh)
        @test werr.rel < 1e-10
        @test rerr < 1e-10
        st = nothing; GC.gc(); CUDA.reclaim()
    end

    @testset "4. Exact Physical Boundary Force Parity (step_many! & step!, M=2 & M=3)" begin
        for (T, M, nsteps, ftol) in ((Float32, 2, 40, 2e-5), (Float64, 2, 20, 1e-11), (Float32, 3, 24, 2e-5))
            dt_ps = 0.0015
            st, meta = build_water_box(T; nw_side=4, spacing_red=1.35, rc_red=2.10,
                                       skin_red=0.35, dt_red=dt_ps / time_scale(UNIT_GROMACS),
                                       kT_red=2.4943 / UNIT_GROMACS.E, u=UNIT_GROMACS,
                                       with_esp=true, with_disp=true, mesh=(24, 24, 24),
                                       list_intervals=(20, 4), seed=7400 + M)
            sp = SC.nve(st)
            DE.with_engine_config(; mts_mesh_interval=M) do
                step_many!(st, sp, dt_ps, nsteps)
                CUDA.synchronize()
                @test st.engine.run.cluster.respa_phase == 0
            end
            f_step, f_ref = _eval_fresh_forces(st)
            @test relrms(f_step[1], f_ref[1]) < ftol
            @test relrms(f_step[2], f_ref[2]) < ftol
            @test relrms(f_step[3], f_ref[3]) < ftol
            st = nothing; GC.gc(); CUDA.reclaim()
        end

        # Single-step `step!` vs batch `step_many!` parity and boundary force check (M = 2)
        dt_ps = 0.002
        st_s, ms = build_water_box(Float64; nw_side=4, spacing_red=1.35, rc_red=2.10,
                                   skin_red=0.35, dt_red=dt_ps / time_scale(UNIT_GROMACS),
                                   u=UNIT_GROMACS, with_esp=true, with_disp=false,
                                   mesh=(24, 24, 24), list_intervals=(20, 4), seed=7450)
        st_b, mb = build_water_box(Float64; nw_side=4, spacing_red=1.35, rc_red=2.10,
                                   skin_red=0.35, dt_red=dt_ps / time_scale(UNIT_GROMACS),
                                   u=UNIT_GROMACS, with_esp=true, with_disp=false,
                                   mesh=(24, 24, 24), list_intervals=(20, 4), seed=7450)
        DE.with_engine_config(; mts_mesh_interval=2) do
            sp_s = SC.nve(st_s); sp_b = SC.nve(st_b)
            for k in 1:8
                step!(st_s, sp_s, dt_ps; compute_energy=(k % 2 == 0))
            end
            step_many!(st_b, sp_b, dt_ps, 8)
            CUDA.synchronize()
            @test maximum(abs.(Array(st_s.rx) .- Array(st_b.rx))) < 1e-11
            @test maximum(abs.(Array(st_s.vx) .- Array(st_b.vx))) < 1e-10
            @test relrms(Array(st_s.fx), Array(st_b.fx)) < 1e-11
        end
        f_step, f_ref = _eval_fresh_forces(st_s)
        @test relrms(f_step[1], f_ref[1]) < 1e-11
        @test relrms(f_step[2], f_ref[2]) < 1e-11
        @test relrms(f_step[3], f_ref[3]) < 1e-11
        st_s = nothing; st_b = nothing; GC.gc(); CUDA.reclaim()
    end

    @testset "5. M = 2 BAOAB-RESPA NVT on Rigid Water + Solute (PME/ESP & LJPME/DispersionESP)" begin
        for with_disp in (false, true)
            st, meta = build_peptide_ligand_system(Float32; nw_side=5, spacing=0.45, rc=0.80,
                                                   skin=0.18, dt=0.002, temp_K=300.0,
                                                   with_esp=true, with_disp=with_disp,
                                                   list_intervals=(20, 4), seed=7500 + Int(with_disp))
            Random.seed!(7510 + Int(with_disp))
            # Physical per-atom Langevin friction γ_i = m_i / τ with τ = 0.2 ps (5 ps^-1)
            sp = SC.baoab(st; gamma=Float32.(5.0 .* meta.masses), temperature=meta.kT, dt=meta.dt)
            kT_target = meta.kT
            dof = kinetic_dof(st)
            T_samples = Float64[]
            DE.with_engine_config(; mts_mesh_interval=2) do
                step_many!(st, sp, meta.dt, 1000)
                for _ in 1:10
                    step_many!(st, sp, meta.dt, 20)
                    CUDA.synchronize()
                    K = total_kinetic_energy(st)
                    push!(T_samples, 2.0 * K / dof)
                end
            end
            @test all(isfinite, Array(st.rx)) && all(isfinite, Array(st.vx)) && all(isfinite, Array(st.fx))
            @test all(isfinite, T_samples)
            T_mean = mean(T_samples)
            @test 0.80 * kT_target < T_mean < 1.20 * kT_target
            werr = max_water_err(st, meta.waters, SPCE_OH_NM, SPCE_HH_NM)
            @test werr.rel < 2e-4
            berr = max_bond_err(st, vcat(meta.star_cons, meta.gen_cons))
            @test berr.rel < 2e-4
            f_step, f_ref = _eval_fresh_forces(st)
            @test relrms(f_step[1], f_ref[1]) < 3e-5
            @test relrms(f_step[2], f_ref[2]) < 3e-5
            @test relrms(f_step[3], f_ref[3]) < 3e-5
            st = nothing; GC.gc(); CUDA.reclaim()
        end
    end

    @testset "6. M = 2 CSVR-RESPA on Rigid Water" begin
        dt_ps = 0.002
        st, meta = build_water_box(Float32; nw_side=4, spacing_red=1.35, rc_red=2.10,
                                   skin_red=0.35, dt_red=dt_ps / time_scale(UNIT_GROMACS),
                                   kT_red=2.4943 / UNIT_GROMACS.E, u=UNIT_GROMACS,
                                   with_esp=true, with_disp=false, mesh=(24, 24, 24),
                                   list_intervals=(20, 4), seed=7601)
        Random.seed!(7602)
        sp = SC.csvr(st; temperature=meta.kT, tau=0.1)
        dof = kinetic_dof(st)
        T_samples = Float64[]
        DE.with_engine_config(; mts_mesh_interval=2) do
            step_many!(st, sp, dt_ps, 1000)
            for _ in 1:10
                step_many!(st, sp, dt_ps, 20)
                CUDA.synchronize()
                push!(T_samples, 2.0 * total_kinetic_energy(st) / dof)
            end
        end
        @test all(isfinite, Array(st.rx)) && all(isfinite, Array(st.vx)) && all(isfinite, Array(st.fx))
        @test 0.80 * meta.kT < mean(T_samples) < 1.20 * meta.kT
        werr = max_water_err(st, meta.waters, meta.oh, meta.hh)
        @test werr.rel < 2e-4
        f_step, f_ref = _eval_fresh_forces(st)
        @test relrms(f_step[1], f_ref[1]) < 3e-5
        st = nothing; GC.gc(); CUDA.reclaim()
    end

    @testset "7. M = 2 NPT-MC & NPT-CR RESPA (Validation, Stability & Boundary Parity)" begin
        dt_ps = 0.002
        # 7a. Reject non-divisible barostat interval
        st_bad, mb = build_water_box(Float32; nw_side=4, spacing_red=1.35, rc_red=2.10,
                                     skin_red=0.35, dt_red=dt_ps / time_scale(UNIT_GROMACS),
                                     kT_red=2.4943 / UNIT_GROMACS.E, u=UNIT_GROMACS,
                                     with_esp=true, with_disp=false, mesh=(24, 24, 24),
                                     list_intervals=(20, 4), seed=7701)
        mc_odd = SC.MonteCarloBarostatSpec(; pressure=BAR_GROMACS, kT=mb.kT, seed=0x7701)
        SC.attach_pressure_control!(st_bad, mc_odd; interval=15)
        DE.with_engine_config(; mts_mesh_interval=2) do
            @test_throws ArgumentError step!(st_bad, SC.nve(st_bad), dt_ps)
        end
        st_bad = nothing; GC.gc(); CUDA.reclaim()

        # 7b. NPT-MC with interval = 20, M = 2
        st_mc, mm = build_water_box(Float32; nw_side=4, spacing_red=1.35, rc_red=2.10,
                                    skin_red=0.35, dt_red=dt_ps / time_scale(UNIT_GROMACS),
                                    kT_red=2.4943 / UNIT_GROMACS.E, u=UNIT_GROMACS,
                                    with_esp=true, with_disp=false, mesh=(24, 24, 24),
                                    list_intervals=(20, 4), seed=7702)
        mc = SC.MonteCarloBarostatSpec(; pressure=BAR_GROMACS, kT=mm.kT, seed=0x7702)
        SC.attach_pressure_control!(st_mc, mc; interval=20)
        sp_mc = SC.baoab(st_mc; gamma=Float32.(5.0 .* mm.masses), temperature=mm.kT, dt=dt_ps)
        DE.with_engine_config(; mts_mesh_interval=2) do
            step_many!(st_mc, sp_mc, dt_ps, 100)
            DE.synchronize_state!(st_mc)
        end
        @test mc.attempts == 5
        @test all(isfinite, Array(st_mc.rx)) && all(isfinite, Array(st_mc.fx))
        @test cell_volume(st_mc) > 0.0
        f_step, f_ref = _eval_fresh_forces(st_mc)
        @test relrms(f_step[1], f_ref[1]) < 3e-5
        st_mc = nothing; GC.gc(); CUDA.reclaim()

        # 7c. NPT-CR with interval = 10, M = 2
        st_cr, mcr = build_water_box(Float32; nw_side=4, spacing_red=1.35, rc_red=2.10,
                                     skin_red=0.35, dt_red=dt_ps / time_scale(UNIT_GROMACS),
                                     kT_red=2.4943 / UNIT_GROMACS.E, u=UNIT_GROMACS,
                                     with_esp=true, with_disp=false, mesh=(24, 24, 24),
                                     list_intervals=(20, 4), seed=7703)
        cr = SC.StochasticCellRescalingState(st_cr; pressure=BAR_GROMACS, kT=mcr.kT,
                                             compressibility=COMP_WATER_GM, tau=1.0, seed=0x7703)
        SC.attach_pressure_control!(st_cr, cr; interval=10)
        sp_cr = SC.baoab(st_cr; gamma=Float32.(5.0 .* mcr.masses), temperature=mcr.kT, dt=dt_ps)
        DE.with_engine_config(; mts_mesh_interval=2) do
            step_many!(st_cr, sp_cr, dt_ps, 100)
            DE.synchronize_state!(st_cr)
        end
        @test cr.events == 10
        @test all(isfinite, Array(st_cr.rx)) && all(isfinite, Array(st_cr.fx))
        @test cell_volume(st_cr) > 0.0
        f_step, f_ref = _eval_fresh_forces(st_cr)
        @test relrms(f_step[1], f_ref[1]) < 3e-5
        st_cr = nothing; GC.gc(); CUDA.reclaim()
    end

    @testset "8. M = 2 Speedup Diagnostic vs M = 1 (Rigid Water + ESP)" begin
        dt_ps = 0.002
        st, meta = build_water_box(Float32; nw_side=8, spacing_red=1.05, rc_red=2.50,
                                   skin_red=0.50, dt_red=dt_ps / time_scale(UNIT_GROMACS),
                                   kT_red=2.4943 / UNIT_GROMACS.E, u=UNIT_GROMACS,
                                   with_esp=true, with_disp=false, mesh=(32, 32, 32),
                                   list_intervals=(20, 4), seed=7801)
        sp = SC.baoab(st; gamma=2.0, temperature=meta.kT, dt=dt_ps)
        # Warmup & time M = 1
        t1 = DE.with_engine_config(; mts_mesh_interval=1) do
            step_many!(st, sp, dt_ps, 200); CUDA.synchronize()
            CUDA.@elapsed begin
                step_many!(st, sp, dt_ps, 400)
                CUDA.synchronize()
            end
        end
        # Warmup & time M = 2
        t2 = DE.with_engine_config(; mts_mesh_interval=2) do
            step_many!(st, sp, dt_ps, 200); CUDA.synchronize()
            CUDA.@elapsed begin
                step_many!(st, sp, dt_ps, 400)
                CUDA.synchronize()
            end
        end
        @test isfinite(t1) && isfinite(t2) && t1 > 0 && t2 > 0
        # Expect M=2 at least as fast (never slower than 1.10x even on tiny systems)
        @test t2 <= 1.10 * t1
        @info "RESPA speedup check (N=$(length(st.rx)), 32^3 ESP): M=1 $(round(t1*1000/400; digits=4)) ms/step, M=2 $(round(t2*1000/400; digits=4)) ms/step (speedup=$(round(t1/t2; digits=3))x)"
        st = nothing; GC.gc(); CUDA.reclaim()
    end

end
else
    @testset "Track W3-B: BAOAB-RESPA GPU Suite (CUDA unavailable)" begin
        @test_skip false
    end
end
end
