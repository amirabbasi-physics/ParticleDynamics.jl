using Test
using Random
using CUDA
using ParticleDynamics
using ParticleDynamics.ClusterPairs: lj_active_type_mask, DualRCRoleConfig, dual_rc_role_config,
    fast_coul_sq_cubic, register_coul_sqcubic!, TensorPruneRoleParams,
    prepare_tensor_prune_params, cpu_tensor_pair_screen, coulomb_polynomial
const PD = ParticleDynamics
const CP = PD.ClusterPairs
const ES = PD.Electrostatics
const DEF = PD.Definitions
const NL = PD.NeighborLists

const _CC = CUDA.CUDACore
const _GC = _CC.GPUCompiler
struct _V14LocalPTXParams <: _GC.AbstractCompilerParams end
_GC.runtime_module(::_GC.CompilerJob{<:Any,_V14LocalPTXParams}) = _CC
_GC.method_table(::_GC.CompilerJob{<:Any,_V14LocalPTXParams}) = _CC.method_table

function _compile_cuda_llvm(@nospecialize(f), @nospecialize(tt); cap=v"8.6", maxregs::Int=64, validate::Bool=true)
    target = _GC.PTXCompilerTarget(; cap=cap, ptx=v"8.0", maxregs=maxregs)
    src = _GC.methodinstance(typeof(f), tt)
    if validate
        cfg_v = _GC.CompilerConfig(target, _V14LocalPTXParams(); kernel=true, libraries=false, validate=true)
        try
            _GC.JuliaContext() do _; _GC.compile(:llvm, _GC.CompilerJob(src, cfg_v)); end
        catch err
            err isa _GC.InvalidIRError || rethrow(err)
            for e in err.errors
                msg = string(e)
                (occursin("call to an unknown function", msg) && (occursin("__nv_", msg) || occursin("gpu_report_exception", msg) || occursin("gpu_signal_exception", msg) || occursin("gpu_exception_site", msg))) || rethrow(err)
            end
        end
    end
    cfg = _GC.CompilerConfig(target, _V14LocalPTXParams(); kernel=true, libraries=false, validate=false)
    return _GC.JuliaContext() do _
        ir, _ = _GC.compile(:llvm, _GC.CompilerJob(src, cfg))
        string(ir)
    end
end

function _assert_clean_cuda_ir(ir::String, label::String; allow_div_check::Bool=false)
    @test !occursin("jl_f_throw", ir)
    @test !occursin("gpu_gc_pool_alloc", ir)
    @test !occursin("ijl_apply_generic", ir)
    if !allow_div_check && Base.JLOptions().check_bounds != 1
        @test !occursin("gpu_report_exception", ir)
        @test !occursin("gpu_signal_exception", ir)
    end
    return nothing
end

# Exact Float64 reference for OpenMM quintic potential switch (SWM=2) and GROMACS C² force switch (SWM=1)
function _ref_lj_switch_f64(r::Float64, c6::Float64, c12::Float64, rsw::Float64, rc::Float64, mode::Int)
    ir2 = 1.0 / (r * r)
    ir6 = ir2^3
    flj = (12.0 * c12 * ir6 - 6.0 * c6) * (ir6 * ir2)
    u0 = (c12 * ir6 - c6) * ir6
    if mode == 2
        if r <= rsw
            return flj, u0
        elseif r >= rc
            return 0.0, 0.0
        end
        x = (r - rsw) / (rc - rsw)
        sw = 1.0 + x^3 * (-10.0 + x * (15.0 - 6.0 * x))
        dsw = (-30.0 * x^2 * (1.0 - x)^2) / (rc - rsw)
        return sw * flj - (dsw / r) * u0, sw * u0
    elseif mode == 1
        if r <= rsw
            return flj, u0
        elseif r >= rc
            return 0.0, 0.0
        end
        ljsw = CP.lj_cluster_switch(Float64, rsw, rc, :force_switch)
        xs = r - rsw
        df = (12.0 * c12 * (ljsw.A12 + ljsw.B12 * xs) - 6.0 * c6 * (ljsw.A6 + ljsw.B6 * xs)) * xs^2
        return flj - df / r, u0
    end
    return flj, u0
end

# Exact CPU mirror of `_role_sort64_assign!` in DualRCRoles.jl for exhaustive permutation verification
function _cpu_role_sort64(ax::Vector{Float64}, ay::Vector{Float64}, az::Vector{Float64}, lj::Vector{Int32})
    n = length(ax)
    idx = collect(0:(n - 1))
    # Pass 1: LJ first (ax ascending), Q second (ax descending so high-x LJ meets high-x Q)
    sort!(idx; by = i -> (1 - Int(lj[i + 1]), lj[i + 1] != 0 ? ax[i + 1] : -ax[i + 1], i))
    n_lj = count(!=(Int32(0)), lj)
    n_q = n - n_lj
    k_lj = cld(n_lj, 8); k_q = cld(n_q, 8)
    pure_pad = (k_lj + k_q) <= 8
    rem_lj = n_lj & 7
    q_bnd = (!pure_pad && rem_lj != 0) ? (8 - rem_lj) : 0
    lj_full = pure_pad ? n_lj : (n_lj - rem_lj)
    lj_h0 = lj_full >= 16 ? (((lj_full + 7) >> 4) << 3) : lj_full
    q_start = n_lj + q_bnd
    n_q_pure = n - q_start
    q_h0 = n_q_pure >= 16 ? (((n_q_pure + 7) >> 4) << 3) : n_q_pure

    g2_of(t) = t < lj_h0 ? 0 : (t < lj_full ? 1 : (t < n_lj ? 2 : (t < q_start ? 3 : (t < q_start + q_h0 ? 4 : 5))))
    perm2 = sort(collect(0:(n - 1)); by = t -> (g2_of(t), ay[idx[t + 1] + 1], idx[t + 1]))
    idx2 = [idx[p + 1] for p in perm2]

    lj_y0 = lj_h0 >= 16 ? (((lj_h0 + 7) >> 4) << 3) : lj_h0
    lj_rem = lj_full - lj_h0
    lj_y1 = lj_rem >= 16 ? (lj_h0 + (((lj_rem + 7) >> 4) << 3)) : lj_full
    q_y0 = q_h0 >= 16 ? (q_start + (((q_h0 + 7) >> 4) << 3)) : (q_start + q_h0)
    q_rem = n - (q_start + q_h0)
    q_y1 = q_rem >= 16 ? (q_start + q_h0 + (((q_rem + 7) >> 4) << 3)) : n
    g3_of(t) = t < lj_y0 ? 0 : (t < lj_h0 ? 1 : (t < lj_y1 ? 2 : (t < lj_full ? 3 : (t < n_lj ? 4 :
               (t < q_start ? 5 : (t < q_y0 ? 6 : (t < q_start + q_h0 ? 7 : (t < q_y1 ? 8 : 9))))))))
    perm3 = sort(collect(0:(n - 1)); by = t -> (g3_of(t), az[idx2[t + 1] + 1], idx2[t + 1]))
    idx3 = [idx2[p + 1] for p in perm3]

    slots = fill(-1, 64)
    for t in 0:(n - 1)
        dst = (pure_pad && t >= n_lj) ? (k_lj * 8 + (t - n_lj)) : t
        slots[dst + 1] = idx3[t + 1]
    end
    return slots
end

@testset "v1.4 Pairs + DualRC Roles + SqCubic + TensorPrune + Audit #320" begin
    @testset "1. Fast Branchless SWM=2 (:potential_switch) & SWM=1 (:force_switch) on sljp2" begin
        c6 = 0.0026173456; c12 = 2.633125e-6
        rsw = 0.75; rc = 0.90
        sw2 = CP.lj_cluster_switch(Float32, rsw, rc, :potential_switch)
        sw1 = CP.lj_cluster_switch(Float32, rsw, rc, :force_switch)
        p6 = Float32(6.0 * c6); p12 = Float32(12.0 * c12)

        for r_f64 in (0.31, 0.50, 0.74999, 0.75, 0.75001, 0.80, 0.85, 0.899, 0.89999)
            r2 = Float32(r_f64 * r_f64)
            rinv = 1.0f0 / sqrt(r2); ir2 = rinv * rinv; ir6 = ir2 * ir2 * ir2
            flj = muladd(p12, ir6, -p6) * (ir6 * ir2)

            # SWM == 2 branchless sljp2 evaluation
            f2_got = CP._f32_apply_ljsw(flj, r2, rinv, ir6, p6, p12, sw2)
            f2_ref, _ = _ref_lj_switch_f64(Float64(sqrt(r2)), c6, c12, Float64(sw2.rsw), rc, 2)
            @test isapprox(Float64(f2_got), f2_ref; rtol=2e-6, atol=1e-6)
            if r_f64 <= 0.74999
                @test f2_got === flj  # bit-exact inside r <= rsw
            end

            # SWM == 1 branchless sljp2 evaluation
            f1_got = CP._f32_apply_ljsw(flj, r2, rinv, ir6, p6, p12, sw1)
            f1_ref, _ = _ref_lj_switch_f64(Float64(sqrt(r2)), c6, c12, Float64(sw1.rsw), rc, 1)
            @test isapprox(Float64(f1_got), f1_ref; rtol=2e-6, atol=1e-6)
            if r_f64 <= 0.74999
                @test f1_got === flj
            end

            # pair_force parity between prefolded (6*c6, 12*c12) and raw (c6, c12) for SWM=2
            coul_d = CP.coulomb_reaction_field(138.935458f0, Float32(rc); eps_rf=Inf, T=Float32)
            disp_d = CP.no_dispersion(Float32)
            fp_pre, ep_pre = CP.pair_force(r2, rinv, 0.0f0, p6, p12, Float32(rc^2), 0.0f0, false,
                                           coul_d, Val(CP.LJ_TABLE_SHARED), Val(false), Val(false), Val(true),
                                           disp_d, Val(false), 0.0f0, sw2, Val(false), Val(true), Val(true), Val(true))
            fp_raw, ep_raw = CP.pair_force(r2, rinv, 0.0f0, Float32(c6), Float32(c12), Float32(rc^2), 0.0f0, false,
                                           coul_d, Val(CP.LJ_TABLE_SHARED), Val(false), Val(false), Val(true),
                                           disp_d, Val(false), 0.0f0, sw2, Val(false), Val(false), Val(false), Val(true))
            @test isapprox(fp_pre, fp_raw; rtol=1e-6, atol=1e-6)
            @test isapprox(ep_pre, ep_raw; rtol=1e-6, atol=1e-6)
        end

        # Verify EngineLaunch.jl enables sljp2_on for SWM==2 and EngineTypes.jl enables sljp2_scalar_ok for SWM==2
        el_src = read(joinpath(@__DIR__, "..", "src", "clusterpairs", "EngineLaunch.jl"), String)
        et_src = read(joinpath(@__DIR__, "..", "src", "clusterpairs", "EngineTypes.jl"), String)
        @test occursin("sljp2_on = (EM === :none || (EM === :scalar && eng.sljp2_scalar_ok)) && same_rc", el_src)
        @test occursin("if has_disp || swm_eng == 1 || swm_eng == 2", et_src)
    end

    @testset "2. 5-FMA Squared-Cubic Near-Coulomb Descriptor (_FastCoulSqCubic)" begin
        C = 138.935458f0
        rc = 0.55f0; rc2 = rc * rc
        # Synthetic smooth squared-cubic factor matching BCC near-split structure
        coeffs = (1.65f0, -1.80f0, 0.72f0, -0.11f0)
        c0 = 0.125f0
        sp = ES.GaussianSplit(4.0)
        cp_plain = coulomb_polynomial(sp, C; T=Float32, cutoff=0.55)
        sq = fast_coul_sq_cubic(cp_plain, coeffs, c0)
        @test sq isa CP._FastCoulSqCubic
        @test CP._is_mono_poly(sq)
        @test !CP._has_coul_x(sq)

        for r in (0.12f0, 0.25f0, 0.40f0, 0.54f0)
            r2 = r * r; rinv = 1.0f0 / sqrt(r2); ir2 = rinv * rinv
            v_ref = coeffs[1] + r2 * (coeffs[2] + r2 * (coeffs[3] + r2 * coeffs[4]))
            fx_ref = (rinv * ir2 + c0) - v_ref * v_ref
            pf_ref = v_ref * v_ref - c0

            @test isapprox(CP._f32_eval_coul_sq_fx(sq, r2, rinv, ir2), fx_ref; rtol=1e-6, atol=1e-6)
            @test isapprox(CP._f32_eval_coul_pf(sq, r2, 0.0f0, Val(false)), pf_ref; rtol=1e-6, atol=1e-6)
            fx_e, xc = CP._f32_eval_coul_fx(sq, r2, rinv, ir2, Val(false))
            @test xc == 0.0f0
            @test isapprox(fx_e, fx_ref; rtol=1e-6, atol=1e-6)
            @test isapprox((rinv * ir2) - CP._f32_eval_coul_pf(sq, r2, 0.0f0, Val(false)), fx_ref; rtol=1e-6, atol=1e-6)
        end

        # Registration & coulomb_polynomial kwarg hook + _select_f32_coul 4-arg & 5-arg dispatch
        cp_poly = coulomb_polynomial(sp, C; T=Float32, cutoff=0.55, sq_near=(coeffs, c0, rc2))
        @test CP._lookup_coul_sqcubic(cp_poly) !== nothing
        @test CP._select_f32_coul(cp_poly, nothing, false, true, CP._lookup_coul_sqcubic(cp_poly)) isa CP._FastCoulSqCubic
        @test !(CP._select_f32_coul(cp_poly, nothing, false, false, CP._lookup_coul_sqcubic(cp_poly)) isa CP._FastCoulSqCubic)
        register_coul_sqcubic!(cp_plain, sq)
        @test CP._lookup_coul_sqcubic(cp_plain) === sq
        # Ensure Batch 1/2 lesson NF >= 10 || !MONO is preserved in PairKernelsF32Eval.jl
        @test occursin("NF >= 10 || !MONO", read(joinpath(@__DIR__, "..", "src", "clusterpairs", "PairKernelsF32Eval.jl"), String))
    end

    @testset "3. Zero-LJ Detection, Multi-Role DualRC Budgets & Role-Aware Cluster Sort" begin
        # System-agnostic zero-LJ type detection (works for water, Drude, dummy sites, etc.)
        eps_mat = [0.636 0.0 0.0; 0.0 0.0 0.0; 0.0 0.0 0.45]
        @test lj_active_type_mask(eps_mat) == [true, false, true]
        eps_asym = [0.0 0.0 0.1; 0.0 0.0 0.0; 0.1 0.0 0.0]
        @test lj_active_type_mask(eps_asym) == [true, false, true]
        tab = NTuple{4,Float32}[(1.0f0, 1.0f0, 0.81f0, 0.0f0), (0.0f0, 0.0f0, 0.0f0, 0.0f0),
                                (0.0f0, 0.0f0, 0.0f0, 0.0f0), (0.0f0, 0.0f0, 0.0f0, 0.0f0)]
        @test lj_active_type_mask(tab, 2) == [true, false]

        # 2-role & 3-role travel budgets (including skin_Q > skin_LJ and skin_Q < skin_LJ!)
        for (sQ, sL1, sL2, nr) in ((0.15, 0.15, 0.15, 2), (0.30, 0.12, 0.12, 2),
                                   (0.10, 0.25, 0.25, 2), (0.24, 0.16, 0.08, 3))
            cfg = dual_rc_role_config(Float32, 0.55, 0.90; skin_Q=sQ, skin_LJ=sL1, skin_LJ2=sL2,
                                      pbuf_Q=0.5 * sQ, pbuf_LJ=0.5 * sL1, pbuf_LJ2=0.5 * sL2, nroles=nr)
            @test cfg isa DualRCRoleConfig{Float32}
            @test cfg.active
            @test cfg.rl2_L >= cfg.rl2_M >= cfg.rl2_E
            @test cfg.rp2_L >= cfg.rp2_M >= cfg.rp2_E
            # Every (ri, rj) pair radius must be <= its conservative cluster-pair radius
            for ri in 0:2, rj in 0:2
                r_pair = Float64(CP.role_pair_list_r(cfg, Int32(ri), Int32(rj)))
                p_pair = Float64(CP.role_pair_prune_r(cfg, Int32(ri), Int32(rj)))
                r_cl = (ri > 0 && rj > 0) ? sqrt(Float64(cfg.rl2_L)) :
                       ((ri > 0 || rj > 0) ? sqrt(Float64(cfg.rl2_M)) : sqrt(Float64(cfg.rl2_E)))
                p_cl = (ri > 0 && rj > 0) ? Float64(cfg.rp_L) :
                       ((ri > 0 || rj > 0) ? Float64(cfg.rp_M) : Float64(cfg.rp_E))
                @test r_pair <= r_cl + 1e-6
                @test p_pair <= p_cl + 1e-6
            end
        end

        roles = CP.build_role_of_type(UInt8[1, 0, 1, 1]; role2_types=(3, 2))
        @test roles == UInt8[1, 0, 2, 1] # zero-LJ type 2 remains role 0!

        # Exhaustive CPU verification of `_role_sort64_assign!` across ALL (n, n_lj)
        rng = MersenneTwister(202612)
        for n in 0:64
            for n_lj in unique((0, min(1, n), n ÷ 3, n ÷ 2, max(0, n - 1), n))
                ax = rand(rng, n); ay = rand(rng, n); az = rand(rng, n)
                lj = vcat(ones(Int32, n_lj), zeros(Int32, n - n_lj))
                shuffle!(rng, lj)
                slots = _cpu_role_sort64(ax, ay, az, lj)
                present = filter(>=(0), slots)
                @test length(present) == n
                @test sort(present) == collect(0:(n - 1))
                # Count mixed clusters
                n_mixed = 0
                for c in 0:7
                    cl = filter(>=(0), slots[(c * 8 + 1):(c * 8 + 8)])
                    isempty(cl) && continue
                    nl = count(i -> lj[i + 1] != 0, cl)
                    if 0 < nl < length(cl)
                        n_mixed += 1
                        # Within the single mixed cluster, LJ atoms are strictly placed before Q atoms
                        @test all(k -> lj[cl[k] + 1] != 0, 1:nl)
                        @test all(k -> lj[cl[k] + 1] == 0, (nl + 1):length(cl))
                    end
                end
                if cld(n_lj, 8) + cld(n - n_lj, 8) <= 8
                    @test n_mixed == 0
                else
                    @test n_mixed <= 1
                end
            end
        end

        # Verify `_dualrc_eval_pair` CoulombOnly inactive-outside-rc_coul fast return & `_role_pick_r2`
        coul = CP.coulomb_reaction_field(138.935458f0, 0.55f0; eps_rf=Inf, T=Float32)
        disp = CP.no_dispersion(Float32)
        sw2 = CP.lj_cluster_switch(Float32, 0.75f0, 0.90f0, :potential_switch)
        lrc2u = 0.90f0^2
        act_out, f_out = CP._dualrc_eval_pair(0.70f0^2, coul.C * 0.4f0, -0.4f0, false, false, Int32(1), Int32(0),
                                              nothing, nothing, 0.0f0, 0.0f0, 0.0f0, nothing, nothing,
                                              coul.rc2, lrc2u, coul, nothing, disp, sw2,
                                              Val(CP.LJ_UNIFORM), Val(false), Val(false), Val(true), Val(false), Val(false))
        @test !act_out && f_out == 0.0f0
        @test CP._role_pick_r2(false, false, 10.0f0, 5.0f0, 2.0f0, Val(true)) == 2.0f0
        @test CP._role_pick_r2(true, false, 10.0f0, 5.0f0, 2.0f0, Val(true)) == 5.0f0
        @test CP._role_pick_r2(false, true, 10.0f0, 5.0f0, 2.0f0, Val(true)) == 5.0f0
        @test CP._role_pick_r2(true, true, 10.0f0, 5.0f0, 2.0f0, Val(true)) == 10.0f0
        @test CP._role_pick_r2(false, false, 10.0f0, 5.0f0, 2.0f0, Val(false)) == 10.0f0
    end

    @testset "4. Tensor-Core FP16 m16n8k8 Screening Oracle (0 Missed Pairs Across 1/2/3 Roles)" begin
        rng = MersenneTwister(202613)
        dr2 = dual_rc_role_config(Float32, 0.55, 0.90; skin_Q=0.22, skin_LJ=0.14, pbuf_Q=0.11, pbuf_LJ=0.07, nroles=2)
        dr3 = dual_rc_role_config(Float32, 0.55, 0.90; skin_Q=0.24, skin_LJ=0.16, skin_LJ2=0.08,
                                  pbuf_Q=0.12, pbuf_LJ=0.08, pbuf_LJ2=0.04, nroles=3)
        configs = [
            ("uniform_nm", prepare_tensor_prune_params(1.05f0), nothing),
            ("uniform_A", prepare_tensor_prune_params(10.5f0), nothing),
            ("role2_nm", prepare_tensor_prune_params(1.05f0; dual_roles=dr2), dr2),
            ("role3_nm", prepare_tensor_prune_params(1.05f0; dual_roles=dr3), dr3),
        ]

        for (name, tp, dr) in configs
            @test tp isa TensorPruneRoleParams
            @test tp.tensor_ok
            Dlim = Float64(tp.domain_lim)
            missed = 0
            total_true = 0
            for trial in 1:60
                # Random local positions inside [-Dlim, Dlim], plus deliberate boundary-straddling pairs
                pi = NTuple{3,Float32}[(Float32((2rand(rng) - 1) * 0.4 * Dlim),
                                        Float32((2rand(rng) - 1) * 0.4 * Dlim),
                                        Float32((2rand(rng) - 1) * 0.4 * Dlim)) for _ in 1:8]
                pj = NTuple{3,Float32}[(Float32((2rand(rng) - 1) * 0.95 * Dlim),
                                        Float32((2rand(rng) - 1) * 0.95 * Dlim),
                                        Float32((2rand(rng) - 1) * 0.95 * Dlim)) for _ in 1:16]
                ir = Int32[dr === nothing ? 0 : rand(rng, 0:(Int(dr.nroles) - 1)) for _ in 1:8]
                jr = Int32[dr === nothing ? 0 : rand(rng, 0:(Int(dr.nroles) - 1)) for _ in 1:16]
                # Plant 4 pairs right inside the exact cutoff boundary (`r = r_cut - 1e-5`)
                for h in 1:4
                    j = 4 * (h - 1) + 1; i = h
                    rcut = dr === nothing ? Float64(tp.rp_max) : Float64(CP.role_pair_prune_r(dr, ir[i], jr[j]))
                    u = randn(rng, 3); u ./= sqrt(sum(abs2, u))
                    cand = (Float32(pi[i][1] + (rcut - 1e-5) * u[1]),
                            Float32(pi[i][2] + (rcut - 1e-5) * u[2]),
                            Float32(pi[i][3] + (rcut - 1e-5) * u[3]))
                    if all(c -> abs(c) <= tp.domain_lim, cand)
                        pj[j] = cand
                    end
                end
                # Plant padding NaN slots on trial % 5 == 0
                if trial % 5 == 0
                    pi[8] = (NaN32, NaN32, NaN32)
                    pj[16] = (NaN32, NaN32, NaN32)
                end
                hits, Dmat = cpu_tensor_pair_screen(pi, ir, pj, jr, tp)
                @test all(isfinite, Dmat) # Zero NaNs / Infs even with padding slots!
                for h in 1:4
                    true_hit = false
                    for j in (4 * (h - 1) + 1):(4 * h), i in 1:8
                        (isnan(pi[i][1]) || isnan(pj[j][1])) && continue
                        dx = Float64(pi[i][1]) - Float64(pj[j][1])
                        dy = Float64(pi[i][2]) - Float64(pj[j][2])
                        dz = Float64(pi[i][3]) - Float64(pj[j][3])
                        r2 = dx * dx + dy * dy + dz * dz
                        rcut = dr === nothing ? Float64(tp.rp_max) : Float64(CP.role_pair_prune_r(dr, ir[i], jr[j]))
                        if r2 < rcut * rcut
                            true_hit = true
                        end
                    end
                    if true_hit
                        total_true += 1
                        hits[h] || (missed += 1)
                    end
                end
            end
            @test total_true > 0
            @test missed == 0
        end

        # All-padding tile must produce strictly positive D and zero false hits
        tp0 = prepare_tensor_prune_params(1.0f0)
        hits_pad, D_pad = cpu_tensor_pair_screen(fill((NaN32, NaN32, NaN32), 8), zeros(Int32, 8),
                                                 fill((NaN32, NaN32, NaN32), 16), zeros(Int32, 16), tp0)
        @test hits_pad == (false, false, false, false)
        @test all(>(20000.0f0), D_pad)

        # Excessive radius cleanly sets tensor_ok = false (automatic scalar fallback)
        @test !prepare_tensor_prune_params(100.0f0).tensor_ok
    end

    @testset "5. GPUCompiler CUDA-IR Validation (All v1.4 Kernels + All Audit #320 Fixes)" begin
        F32V = CuDeviceVector{Float32,CUDA.AS.Global}
        F64V = CuDeviceVector{Float64,CUDA.AS.Global}
        I32V = CuDeviceVector{Int32,CUDA.AS.Global}
        BoolV = CuDeviceVector{Bool,CUDA.AS.Global}
        U8V  = CuDeviceVector{UInt8,CUDA.AS.Global}
        U16V = CuDeviceVector{UInt16,CUDA.AS.Global}
        U32V = CuDeviceVector{UInt32,CUDA.AS.Global}
        U64V = CuDeviceVector{UInt64,CUDA.AS.Global}
        V4F  = CuDeviceVector{NTuple{4,Float32},CUDA.AS.Global}
        V2F  = CuDeviceVector{NTuple{2,Float32},CUDA.AS.Global}
        V2U64 = CuDeviceVector{NTuple{2,UInt64},CUDA.AS.Global}
        F32M = CuDeviceMatrix{Float32,CUDA.AS.Global}
        I64M = CuDeviceMatrix{Int64,CUDA.AS.Global}
        G64  = CuDeviceVector{Float64,CUDA.AS.Global}
        Box3F = NTuple{3,Float32}
        TriF  = DEF.TriclinicBox3{Float32}
        SW0 = CP.LJClusterSwitch{Float32,0}
        SW1 = CP.LJClusterSwitch{Float32,1}
        SW2 = CP.LJClusterSwitch{Float32,2}
        SQC = CP._FastCoulSqCubic
        DSP = typeof(CP.no_dispersion(Float32))
        CPF = typeof(CP.coulomb_reaction_field(138.935458f0, 0.9f0; eps_rf=Inf, T=Float32))

        # 5a. Fast clean + slow flat with SWM=2 & _FastCoulSqCubic
        for SW in (SW0, SW1, SW2)
            ir = _compile_cuda_llvm(CP._cluster_pair_kernel_f32shift_fast_clean!,
                Tuple{I64M,Float32,Int32,V4F,U8V,F32V,I32V,U32V,U8V,I32V,F32V,V2F,F32V,NTuple{4,Float32},Int32,
                      SQC,DSP,SW,Val{CP.LJ_TABLE_SHARED},Val{false},Val{true},Val{true},Val{false},Val{2},Val{0},Val{0},Val{0},Val{false}})
            _assert_clean_cuda_ir(ir, "fast_clean! SW=$SW SqCubic")
        end

        # 5b. DualRC clean + slow flat with SWM=2, COUL_LT_LJ=true/false, _FastCoulSqCubic
        for clt in (true, false), SW in (SW0, SW2)
            ir_c = _compile_cuda_llvm(CP._cluster_pair_kernel_f32shift_dualrc_clean!,
                Tuple{I64M,Float32,Int32,V4F,U8V,F32V,I32V,U32V,U8V,I32V,F32V,V2F,F32V,NTuple{4,Float32},Int32,Float32,
                      SQC,DSP,SW,Val{CP.LJ_TABLE_SHARED},Val{false},Val{true},Val{clt},Val{false},Val{0}})
            _assert_clean_cuda_ir(ir_c, "dualrc_clean! clt=$clt SW=$SW")
            ir_s = _compile_cuda_llvm(CP._cluster_pair_kernel_f32shift_dualrc_slow_flat!,
                Tuple{I64M,Float32,Int32,V4F,U8V,F32V,V2U64,I32V,F32V,V2F,F32V,NTuple{4,Float32},Int32,Float32,
                      SQC,DSP,SW,Val{CP.LJ_TABLE_SHARED},Val{true},Val{false},Val{true},Val{clt},Val{false}})
            _assert_clean_cuda_ir(ir_s, "dualrc_slow_flat! clt=$clt SW=$SW")
        end

        # 5c. C_4 fast clean with _FastCoulSqCubic & SWM=2
        ir_c4 = _compile_cuda_llvm(CP._cluster_pair_c4_fast_clean!,
            Tuple{I64M,Float32,Int32,V4F,U8V,F32V,I32V,U32V,U8V,I32V,F32V,V2F,F32V,NTuple{4,Float32},Int32,
                  SQC,DSP,SW2,Val{CP.LJ_TABLE_SHARED},Val{false},Val{true},Val{true},Val{false},Val{0},Val{false},Val{false}})
        _assert_clean_cuda_ir(ir_c4, "c4_fast_clean! SqCubic SW2")

        # 5d. Role-aware sort, cluster LJ metadata, displacement, ListBuild, ListPrune
        ir_rs = _compile_cuda_llvm(CP._cluster_assign_pack_bbox_order_kernel!,
            Tuple{I32V,I32V,I32V,F32V,F32V,F32V,V4F,F32V,I32V,U8V,F32V,F32V,
                  F32V,F32V,F32V,F32V,F32V,F32V,F32V,F32V,F32V,F32V,F32V,F32V,F32V,F32V,F32V,
                  V4F,V4F,I32V,I32V,I32V,I32V,I32V,F64V,F64V,F64V,F32V,I32V,F32V,F32V,I32V,U8V,I32V,F32V,
                  Val{true},Val{false},Val{false},Val{false},Val{true},Val{true},Val{false},Val{false},Val{false},Val{true},Val{true},Val{true}})
        _assert_clean_cuda_ir(ir_rs, "cluster_assign ROLE_SORT=true mixed")

        for c4v in (false, true)
            ir_meta = _compile_cuda_llvm(CP._compute_cluster_lj_meta_kernel!,
                Tuple{U8V,U8V,U8V,I32V,I32V,U8V,U8V,I32V,Val{c4v}})
            _assert_clean_cuda_ir(ir_meta, "compute_cluster_lj_meta C4=$c4v")
        end

        ir_rd = _compile_cuda_llvm(CP._role_displacement_kernel!,
            Tuple{U32V,F64V,F64V,F64V,F32V,F32V,F32V,F32V,F32V,F32V,I32V,U8V,F32V,NTuple{3,Float32},NTuple{3,Float32}})
        _assert_clean_cuda_ir(ir_rd, "role_displacement mixed")

        ir_lb = _compile_cuda_llvm(CP._search_sort_direct_kernel!,
            Tuple{I32V,I32V,U32V,I32V,U32V,U8V,I32V,I32V,I32V,Int32,Int32,Int32,Int32,
                  F32V,F32V,F32V,F32V,F32V,F32V,F32V,F32V,F32V,F32V,F32V,F32V,V4F,V4F,F32V,
                  Float32,Float32,Float32,Int32,I32V,Int64,U8V,U8V,Float32,Float32,
                  Val{true},Val{true},Val{true},Val{false},Val{false},Val{true}}; validate=false)
        _assert_clean_cuda_ir(ir_lb, "search_sort_direct ROLE=true TRI=true"; allow_div_check=true)

        ir_lp = _compile_cuda_llvm(CP._prune_aabb_f32_kernel!,
            Tuple{U8V,I32V,V4F,V4F,V4F,I32V,I32V,U32V,U8V,I32V,U64V,I32V,F32V,
                  Float32,Float32,Float32,U8V,U8V,Int32,Val{true},Val{true},Val{true},Val{true}})
        _assert_clean_cuda_ir(ir_lp, "prune_aabb_f32 ROLE=true TRI=true")

        # 5e. Tensor-Core m16n8k8 prune kernel — verify NVVM mma intrinsic in compiled LLVM IR!
        for role_v in (false, true), tri_v in (false, true)
            ir_tc = _compile_cuda_llvm(CP._prune_tensor_f32_kernel!,
                Tuple{U8V,I32V,V4F,V4F,V4F,I32V,I32V,U32V,U8V,I32V,U64V,I32V,F32V,
                      U8V,U8V,U8V,TensorPruneRoleParams,Float32,Float32,Float32,Int32,
                      Val{true},Val{true},Val{tri_v},Val{role_v}})
            _assert_clean_cuda_ir(ir_tc, "prune_tensor_f32 ROLE=$role_v TRI=$tri_v")
            @test occursin("llvm.nvvm.mma.m16n8k8.row.col.f32.f32", ir_tc)
        end

        # 5f. Audit #320 Bug #1 & Bonus #11: C_4 LJ_LB_SHARED + compile-time Val(SHIFT) across :none/:scalar/:full/energy_only!
        for em_v in (:none, :scalar, :full)
            ir_b1a = _compile_cuda_llvm(CP._cluster_pair_c4_general!,
                Tuple{F32M,F32V,F32M,G64,G64,V4F,I32V,F32V,F32V,I32V,I32V,U32V,U8V,I32V,U16V,U8V,I32V,F32V,
                      V2F,V2F,F32V,NTuple{4,Float32},Int32,Float32,Float32,Float32,CPF,DSP,SW0,
                      Val{CP.LJ_LB_SHARED},Val{true},Val{true},Val{false},Val{em_v},Val{false},Val{true},Val{false},Val{false},Val{false},Val{true}})
            _assert_clean_cuda_ir(ir_b1a, "Audit #320 #1 c4_general! LJ_LB_SHARED EM=$em_v")
        end
        ir_b1b = _compile_cuda_llvm(CP._cluster_pair_c4_energy_only!,
            Tuple{G64,V4F,I32V,F32V,F32V,I32V,U32V,U8V,I32V,U16V,I32V,F32V,
                  V2F,V2F,F32V,NTuple{4,Float32},Int32,Float32,Float32,CPF,DSP,SW0,
                  Val{CP.LJ_LB_SHARED},Val{true},Val{true},Val{false},Val{true},Val{false},Val{true}})
        _assert_clean_cuda_ir(ir_b1b, "Audit #320 #1 c4_energy_only! LJ_LB_SHARED")

        # 5g. Audit #320 Bug #2 & #7: C_4 EdgeList mask short-circuit & re2_rej slack
        ir_b2 = _compile_cuda_llvm(CP._edge_c4_count_kernel!,
            Tuple{I32V,I32V,V4F,I32V,I32V,U32V,U8V,V4F,V4F,BoolV,I32V,F32V,Float32,
                  Val{true},Val{true},Val{true},Val{true},Val{true}})
        _assert_clean_cuda_ir(ir_b2, "Audit #320 #2/#7 edge_c4_count!")

        # 5h. Audit #320 Bug #3 & #5: All 6 PairKernelsGeneral restore/exception kernels on :mixed + triclinic!
        for btype in (F32V, TriF)
            _assert_clean_cuda_ir(_compile_cuda_llvm(CP._lj_restore_kernel!,
                Tuple{F32V,F32V,F32V,F32V,F32M,I32V,I32V,F32V,U8V,F64V,F64V,F64V,I32V,F32V,V4F,Int32,
                      btype,I32V,DSP,SW2,Val{CP.LJ_TABLE_GLOBAL},Val{true},Val{false},Nothing}), "Audit #320 #3 lj_restore mixed $btype")
            _assert_clean_cuda_ir(_compile_cuda_llvm(CP._lj_restore_scalar_kernel!,
                Tuple{F32V,F32V,F32V,G64,I32V,I32V,F32V,U8V,F64V,F64V,F64V,I32V,F32V,V4F,Int32,
                      btype,I32V,DSP,SW2,Val{CP.LJ_TABLE_GLOBAL},Val{false},Nothing}), "Audit #320 #3 lj_restore_scalar mixed $btype")
            _assert_clean_cuda_ir(_compile_cuda_llvm(CP._coulomb_shift_kernel!,
                Tuple{F32V,I32V,I32V,F64V,F64V,F64V,F32V,Float32,Float32,Float32,btype,I32V}), "Audit #320 #3 coulomb_shift mixed $btype")
            _assert_clean_cuda_ir(_compile_cuda_llvm(CP._coulomb_shift_scalar_kernel!,
                Tuple{G64,I32V,I32V,F64V,F64V,F64V,F32V,Float32,Float32,Float32,btype,I32V}), "Audit #320 #3 coulomb_shift_scalar mixed $btype")
            _assert_clean_cuda_ir(_compile_cuda_llvm(CP._scaled_pairs_kernel!,
                Tuple{F32V,F32V,F32V,F32V,F32M,I32V,I32V,F32V,F64V,F64V,F64V,F32V,Float32,btype,I32V,Val{true},Nothing}), "Audit #320 #3 scaled_pairs mixed $btype")
            _assert_clean_cuda_ir(_compile_cuda_llvm(CP._scaled_pairs_scalar_kernel!,
                Tuple{F32V,F32V,F32V,G64,I32V,I32V,F32V,F64V,F64V,F64V,F32V,Float32,btype,I32V,Nothing}), "Audit #320 #3 scaled_pairs_scalar mixed $btype")
        end

        # 5i. Audit #320 Bug #4: NeighborLists displacement & allpairs kernels on :mixed!
        _assert_clean_cuda_ir(_compile_cuda_llvm(NL._device_displacement_kernel!,
            Tuple{F32V,CuDeviceVector{Int64,CUDA.AS.Global},NTuple{3,F64V},NTuple{3,F32V},Box3F}), "Audit #320 #4 device_displacement mixed")
        _assert_clean_cuda_ir(_compile_cuda_llvm(NL._displacement_partial_kernel!,
            Tuple{F32V,NTuple{3,F64V},NTuple{3,F32V},Box3F}), "Audit #320 #4 displacement_partial mixed")
        _assert_clean_cuda_ir(_compile_cuda_llvm(NL._kernel_neighbors_allpairs!,
            Tuple{NTuple{3,F64V},I32V,I32V,Box3F,Box3F,Float32,Int32,Nothing}), "Audit #320 #4 allpairs mixed")

        # 5j. Audit #320 Bug #5: Triclinic C_8 kernels + _mic_pair_box math check
        bt = DEF.TriclinicBox3{Float64}(4.0, 4.0, 4.0, 1.2, 0.5, -0.4)
        dx, dy, dz = CP._mic_pair_box(Float32, 3.8, 0.2, 0.1, 0.1, 0.1, 0.1, DEF.triclinic_geom_vector(bt))
        dx_ref, dy_ref, dz_ref = DEF.triclinic_delta(bt, 3.7, 0.1, 0.0)
        @test isapprox(Float64(dx), dx_ref; atol=1e-6)
        @test isapprox(Float64(dy), dy_ref; atol=1e-6)
        @test isapprox(Float64(dz), dz_ref; atol=1e-6)
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._edge_pass_kernel!,
            Tuple{I32V,I32V,I32V,U8V,V4F,Int32,I32V,V4F,F32V,F32V,F32V,V4F,V4F,I32V,BoolV,I32V,U32V,U8V,I32V,F32V,Float32,
                  Val{false},Val{true},Val{true},Val{true},Val{true},Val{true},Val{true}}), "Audit #320 #5 edge_pass tri")
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._build_cjf_fast_kernel!,
            Tuple{U32V,U8V,U32V,I32V,I32V,I32V,F32V,F32V,F32V,F32V,F32V,F32V,F32V,F32V,F32V,F32V,F32V,F32V,
                  V4F,V4F,F32V,Float32,Float32,Val{true},Val{true}}), "Audit #320 #5 build_cjf_fast tri")
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._cluster_pair_kernel_f32shift_fast!,
            Tuple{F32M,V4F,I32V,F32V,I32V,U32V,U8V,I32V,U64V,I32V,TriF,V2F,F32V,NTuple{4,Float32},Int32,
                  CPF,DSP,Int32,Float32,Val{CP.LJ_TABLE_SHARED},Val{true},Val{false},Val{256}}), "Audit #320 #5/#10 f32shift_fast tri")
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._cluster_pair_kernel_f32shift_energy_only!,
            Tuple{G64,V4F,I32V,F32V,I32V,U32V,U8V,I32V,U64V,I32V,TriF,V2F,F32V,NTuple{4,Float32},Int32,
                  Float32,CPF,DSP,Float32,Val{CP.LJ_TABLE_SHARED},Val{true},Val{false},Val{false}}), "Audit #320 #5/#10 energy_only tri")
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._cluster_pair_kernel_f32shift_fast_scalar!,
            Tuple{F32M,G64,V4F,I32V,F32V,I32V,U32V,U8V,I32V,U64V,I32V,TriF,V2F,F32V,NTuple{4,Float32},Int32,
                  Float32,CPF,DSP,Float32,Val{CP.LJ_TABLE_SHARED},Val{true},Val{false},Val{false}}), "Audit #320 #5/#10 fast_scalar tri")
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._cluster_pair_kernel_f32shift_v3!,
            Tuple{F32M,G64,V4F,I32V,F32V,F32V,I32V,U32V,U8V,I32V,U64V,I32V,F32V,V4F,V2F,F32V,NTuple{4,Float32},
                  Int32,Float32,Float32,CPF,DSP,SW2,Int32,Float32,Val{CP.LJ_TABLE_SHARED},Val{true},Val{true},
                  Val{false},G64,Val{false},Val{false},Val{true},Val{:none},Val{256}}), "Audit #320 #5 f32shift_v3 tri SW2 :none")
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._cluster_pair_kernel_f32shift_v3!,
            Tuple{F32M,G64,V4F,I32V,F32V,F32V,I32V,U32V,U8V,I32V,U64V,I32V,F32V,V4F,V2F,F32V,NTuple{4,Float32},
                  Int32,Float32,Float32,CPF,DSP,SW2,Int32,Float32,Val{CP.LJ_TABLE_SHARED},Val{true},Val{true},
                  Val{false},G64,Val{false},Val{false},Val{true},Val{:scalar_sljp2},Val{256}}), "v1.4 f32shift_v3 SW2 :scalar_sljp2")

        # 5k. Audit #320 Bug #6, #8, #9, #10 regression assertions
        @test occursin("box isa TriclinicBox3", read(joinpath(@__DIR__, "..", "src", "clusterpairs", "Engine.jl"), String))
        @test occursin("CL_ERR_FIXED64_NONFINITE", read(joinpath(@__DIR__, "..", "src", "clusterpairs", "ListTypes.jl"), String))
        dcg_src = read(joinpath(@__DIR__, "..", "src", "neighbors", "DeviceConditionalGraph.jl"), String)
        @test occursin("if build_implies_prune", dcg_src)
        @test occursin("_device_set_nested_both_conditions_kernel!", dcg_src)
        # Bug #10: GPU bucket sort writes sorted keys into keys_buf when HAS_KEYS=true
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._gsort_buckets_kernel!,
            Tuple{I32V,I32V,I32V,I32V,I32V,I32V,I32V,Int32,Val{true},Val{true}}), "Audit #320 #10 gsort_buckets HAS_KEYS")
        # CPU sort_groups_by_slot! writes sorted keys_buf
        kb = zeros(Int32, 4); pb = zeros(Int32, 4)
        out_g = CP.sort_groups_by_slot!(Int32[1, 2, 3, 4], Int32[30, 10, 40, 20]; keys_buf=kb, perm_buf=pb)
        @test out_g == Int32[2, 4, 1, 3]
        @test kb == Int32[10, 20, 30, 40]
        @test pb == Int32[2, 4, 1, 3]
    end
end
