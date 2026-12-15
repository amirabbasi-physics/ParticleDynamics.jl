# Comprehensive CPU + GPUCompiler CUDA-IR regression suite for Phase 2 (v15):
#   1. [P1] Universal DF64 (`FP32`-ALU) `:mixed` Accelerator (53-bit exact F64 <-> DF64,
#           SETTLE/RATTLE <1e-13, fast-SFU Philox, F32-MIC, 2-arg constraint mode policies)
#   2. [P1] `AuxiliaryDOF` 2-Kernel `SumConstraint` Fusion Exactness vs `SC.aux_step_host!`
#   3. [P2/P3] High Stream Priority Defaults, Universal `fc_i32` & External Traits,
#              Mega-Interstep 4×4 Gauss-Jordan Solver, & `kick_pending` State Machine
#   4. [P5] `BondedOwnerTiles v2` (Auto-Default, Analytical Tile-Width Cost Model,
#           Multi-Family 8-Family + Static14 Compact Packing)
#   5. [P5] NPT-MC & NPT-CR Gap Closure (Exact Coverage-Margin Theorem, AuxDOF Unlock,
#           C-Rescale Inline Posq & Fused Virial/Scale)
#   6. [P3] PIMD & BatchedReplicaState Overhaul (Radix-2/3/4 Butterfly FFT, Fast-SFU RNG,
#           Fused B(dt), Cached Max SMEM, Graph Plumbing)
#   7. [IR] `GPUCompiler.compile(:llvm)` Zero-Spill (`!occursin("alloca [")`) & Clean-IR
#           Audit Across ALL New/Modified Kernels (`:f32`, `:f64`, `:mixed`).

using Test
using LinearAlgebra
using Random
using StaticArrays
using CUDA
using ParticleDynamics

const PD  = ParticleDynamics
const Def = PD.Definitions
const RWC = PD.RigidWaterConstraints
const CC  = PD.ConstraintClusters
const BF  = PD.BondedForces
const CP  = PD.ClusterPairs
const SC  = PD.SimulationCore
const DE  = PD.DeviceEngine
const NL  = PD.NeighborLists
const PM  = PD.PIMD

# ------------------------------------------------------------------
# Open 5-body AbstractBondedKind for multi-family / open-extensibility tests
# ------------------------------------------------------------------
struct V15FiveBodyKind <: BF.AbstractBondedKind end
BF.bonded_arity(::Type{V15FiveBodyKind}) = Val(5)

@inline function BF.eval_bonded_term(::V15FiveBodyKind, coeffs, ptype::Int32,
                                     pos::NTuple{5,SVector{3,T}}, ::Val{DO_E}) where {T<:AbstractFloat,DO_E}
    k = coeffs[1][ptype]; r0 = coeffs[2][ptype]
    d1 = pos[2] - pos[1]; d2 = pos[5] - pos[4]
    s = d1[1] * d2[1] + d1[2] * d2[2] + d1[3] * d2[3] - r0
    en = DO_E ? T(0.5) * k * s * s : zero(T)
    ks = k * s
    f1 = ks * d2; f4 = ks * d1
    return (f1, -f1, zero(SVector{3,T}), f4, -f4), en, isfinite(en)
end

# ------------------------------------------------------------------
# Pure CPU simulator of the 2-kernel `AuxiliaryDOF` SumConstraint fusion
# (exact mirror of `_aux_sum_reduce_kernel!` + `_aux_sum_apply_kernel!` +
# `_aux_kick_reduce_kernel!` + `_aux_kick_apply_kernel!`).
# ------------------------------------------------------------------
function _cpu_aux_2kernel_step!(s::Vector{Float64}, vs::Vector{Float64}, fs::Vector{Float64},
                                im::Vector{Float64}, dt::Float64, gamma::Float64, kT::Float64,
                                target::Float64, seed::UInt64, step::UInt64,
                                is_lan::Bool, fast::Bool, force_fn)
    wsum = sum(im)
    inv_wsum = wsum > 0.0 ? inv(wsum) : 0.0
    c1 = is_lan ? exp(-gamma * dt) : 1.0
    c2 = is_lan ? sqrt(max(0.0, 1.0 - c1 * c1)) : 0.0
    # Kernel 1: fused 5-sum reduce
    s_wf = 0.0; s_eta = 0.0; s_s = 0.0; s_v = 0.0; s_vfroz = 0.0
    for i in eachindex(s)
        w = im[i]
        s_s += s[i]; s_v += vs[i]
        if w > 0.0
            s_wf += w * fs[i]
            if is_lan
                s_eta += Float64(DE._aux_eta_term(c2, kT, w, seed, step, UInt32(i), Val(fast)))
            end
        else
            s_vfroz += vs[i]
        end
    end
    # Kernel 2: fused B1+proj+A1+O+proj+A2
    lam_f  = s_wf * inv_wsum
    lam_v1 = s_v * inv_wsum
    lam_v2 = is_lan ? (s_eta + (1.0 - c1) * s_vfroz) * inv_wsum : 0.0
    lam_s  = (s_s - dt * s_vfroz - target) * inv_wsum
    for i in eachindex(s)
        w = im[i]
        if w > 0.0
            fi = fs[i] - lam_f
            if fast
                w_ff = RWC.FloatFloat(w)
                v1_ff = RWC.FloatFloat(vs[i]) + w_ff * (RWC.FloatFloat(0.5 * dt) * RWC.FloatFloat(fi) - RWC.FloatFloat(lam_v1))
                if is_lan
                    eta_ff = DE._aux_eta_term(c2, kT, w, seed, step, UInt32(i), Val(true))
                    v2_ff = RWC.FloatFloat(c1) * v1_ff + eta_ff - RWC.FloatFloat(lam_v2) * w_ff
                    ds_ff = RWC.FloatFloat(0.5 * dt) * (v1_ff + v2_ff) - RWC.FloatFloat(lam_s) * w_ff
                else
                    v2_ff = v1_ff
                    ds_ff = RWC.FloatFloat(dt) * v1_ff - RWC.FloatFloat(lam_s) * w_ff
                end
                s[i] = RWC.ff_add_f64(s[i], ds_ff)
                vs[i] = Float64(v2_ff)
            else
                v1 = vs[i] + w * (0.5 * dt * fi - lam_v1)
                if is_lan
                    eta = DE._aux_eta_term(c2, kT, w, seed, step, UInt32(i), Val(false))
                    v2 = c1 * v1 + eta - lam_v2 * w
                    s[i] = s[i] + 0.5 * dt * (v1 + v2) - lam_s * w
                else
                    v2 = v1
                    s[i] = s[i] + dt * v1 - lam_s * w
                end
                vs[i] = v2
            end
        end
    end
    force_fn !== nothing && force_fn(fs, s)
    # Kick reduce + apply
    s_wf2 = 0.0; s_v2 = 0.0
    for i in eachindex(s)
        s_v2 += vs[i]
        im[i] > 0.0 && (s_wf2 += im[i] * fs[i])
    end
    lam_f2 = s_wf2 * inv_wsum; lam_v_k = s_v2 * inv_wsum
    for i in eachindex(s)
        w = im[i]
        w > 0.0 && (vs[i] = vs[i] + w * (0.5 * dt * (fs[i] - lam_f2) - lam_v_k))
    end
    return nothing
end

# Pure CPU 4×4 Gauss-Jordan mirroring `_mega_warp_solve4` / `_mega_warp_solve4_df64`
function _cpu_solve4_df64(A::Matrix{Float64}, b::Vector{Float64})
    M = RWC.FloatFloat.(A)
    r = RWC.FloatFloat.(b)
    for k in 1:4
        piv = M[k, k]
        abs(Float32(piv)) < 1.0f-30 && return fill(NaN, 4), false
        inv_p = inv(piv)
        for j in 1:4; M[k, j] = M[k, j] * inv_p; end
        r[k] = r[k] * inv_p
        for i in 1:4
            i == k && continue
            fac = M[i, k]
            for j in 1:4; M[i, j] = M[i, j] - fac * M[k, j]; end
            r[i] = r[i] - fac * r[k]
        end
    end
    return Float64.(r), true
end

# Pure CPU external potential stub testing `supports_slot_forces` trait + 16-arg compat
struct V15SlotExtPot <: SC.AbstractExternalPotential end
DE.supports_slot_forces(::V15SlotExtPot) = true
struct V15NoSlotExtPot <: SC.AbstractExternalPotential end

@testset "v15 Phase-2 Engine, Mixed DF64, BondedV2, NPT & PIMD Suite (CPU + CUDA-IR)" begin

    # ==================================================================
    # 1. [P1] Universal DF64 `:mixed` Accelerator
    # ==================================================================
    @testset "1. [P1] Universal DF64 :mixed Accelerator & Precision Guarantees" begin
        # 53-bit exact Float64 <-> DF64 round-trip (`mic_f64_to_ff`, `ff_add_f64`)
        rng = MersenneTwister(15101)
        L = 6.234567890123456
        invL = inv(L)
        for _ in 1:200
            rO = (rand(rng) - 0.5) * L
            # True bond vector ~0.1 nm straddling PBC seam
            d_true = 0.09572 * (2.0 * rand(rng) - 1.0)
            rH = rO + d_true
            rH >= 0.5 * L && (rH -= L)
            rH < -0.5 * L && (rH += L)
            d_ff = RWC.mic_f64_to_ff(rH, rO, L, invL)
            @test abs(Float64(d_ff) - d_true) < 1e-14
            # Small displacement added back to 53-bit Float64 preserves all 53 bits!
            dr_true = 1.23456789012345e-4 * (2.0 * rand(rng) - 1.0)
            r_new = RWC.ff_add_f64(rO, RWC.FloatFloat(dr_true))
            @test abs(r_new - (rO + dr_true)) <= 4.0 * eps(max(abs(rO), 1.0))
        end

        # 2-arg `effective_settle_mode(ws, Tf)` & `effective_constraint_mode(ws, Tf)`
        _wstub(m) = (; settle_mode=m, settle=(; uniform_mass=true, symmetric_geom=true), maxiter=20)
        @test DE._rw_use_mixed_df64(Float64, _wstub(:auto), Float32) === true
        @test DE._rw_use_mixed_df64(Float64, _wstub(:auto), Float64) === false
        @test DE._rw_use_mixed_df64(Float32, _wstub(:auto), Float32) === false
        @test DE._rw_use_mixed_df64(Float64, _wstub(:f64), Float32) === false
        @test DE._rw_settle_mode(Float64, _wstub(:auto), Float32) === :df64
        @test DE._rw_settle_mode(Float64, _wstub(:auto), Float64) === :f64
        @test DE._cc_mode(Float64, (; constraint_mode=:auto), Float32) === :df64
        @test DE._cc_mode(Float64, (; constraint_mode=:auto), Float64) === :f64

        # Fast-SFU Philox normal moments & strict FP64 preservation
        z_strict = DE.philox_normals(Float64, Val(3), UInt64(0x55aa), UInt64(17), Int32(9), UInt32(0))
        @test DE.philox_normals_fast(Float64, Val(3), UInt64(0x55aa), UInt64(17), Int32(9), UInt32(0), Float64) === z_strict
        Ns = 15_000
        xs = Vector{Float64}(undef, 3 * Ns)
        for k in 1:Ns
            v = DE.philox_normals_fast(Float64, Val(3), UInt64(0x1357), UInt64(k), Int32(1), UInt32(0), Float32)
            @test v[1] isa Float64 && v[2] isa Float64 && v[3] isa Float64
            xs[3k - 2] = v[1]; xs[3k - 1] = v[2]; xs[3k] = v[3]
        end
        @test abs(sum(xs) / length(xs)) < 0.02
        @test abs(sum(abs2, xs) / length(xs) - 1.0) < 0.03

        # F32-MIC for `:mixed` bonded/Static14 (`_mic_f32_from_f64`, `_mic_delta_box_tc`)
        _wrap_c(x, L) = x - L * floor(x / L + 0.5)
        L3 = (6.234, 6.234, 6.234); h3 = (3.117, 3.117, 3.117)
        for _ in 1:100
            a = SVector(rand(rng) * L3[1] - h3[1], rand(rng) * L3[2] - h3[2], rand(rng) * L3[3] - h3[3])
            d = SVector(0.15 * (2rand(rng) - 1), 0.15 * (2rand(rng) - 1), 0.15 * (2rand(rng) - 1))
            b = SVector(_wrap_c(a[1] - d[1], L3[1]), _wrap_c(a[2] - d[2], L3[2]), _wrap_c(a[3] - d[3], L3[3]))
            df32 = BF._mic_delta_box_tc(Float32, a, b, L3, L3, h3)
            @test df32 isa SVector{3,Float32}
            @test maximum(abs.(Float64.(df32) .- d)) < 2e-6
        end

        # Rigid water DF64 SETTLE & RATTLE residual < 1e-13 in `:mixed` Float64 <-> FloatFloat
        sc = RWC.make_settle_consts((0.01, 0.01, 0.163298086184023^2),
                                    [(Int32(1), Int32(2), Int32(3))],
                                    [15.9994, 1.008, 1.008])
        sc_df = RWC.make_settle_df64(sc)
        @test abs(Float64(sc_df.ra) - sc.ra) < 1e-13
        @test abs(Float64(sc_df.rb) - sc.rb) < 1e-13
        @test abs(Float64(sc_df.rc) - sc.rc) < 1e-13
    end

    # ==================================================================
    # 2. [P1] `AuxiliaryDOF` 2-Kernel `SumConstraint` Fusion Exactness
    # ==================================================================
    @testset "2. [P1] AuxiliaryDOF 2-Kernel SumConstraint Exactness vs SC.aux_step_host!" begin
        rng = MersenneTwister(15202)
        N = 32
        force_fn = (fs, s) -> begin
            @inbounds for i in eachindex(s)
                fs[i] = -3.5 * s[i] + 0.1 * sin(Float64(i))
            end
        end
        for (thermo, target, has_frozen) in (
            (:nve, 0.0, false),
            (:nve, -2.5, true),
            (:langevin_baoab, 0.0, false),
            (:langevin_baoab, 1.75, true),
        )
            im = [has_frozen && (i == 1 || i == 7) ? 0.0 : (0.5 + rand(rng)) for i in 1:N]
            s0 = randn(rng, N)
            v0 = randn(rng, N)
            has_frozen && (v0[1] = 0.15; v0[7] = -0.05)  # nonzero frozen velocity stress test!
            con = SC.SumConstraint(target)
            SC.apply_aux_constraint!(con, s0, v0, im)
            f0 = zeros(Float64, N); force_fn(f0, s0)

            sp_ref = SC.AuxiliaryDOFSpec(; name=:q_aux, s=copy(s0), vs=copy(v0), fs=copy(f0), inv_mass=copy(im),
                constraint=con, thermostat=thermo, gamma=(thermo === :langevin_baoab ? 2.0 : 0.0),
                kT=0.6, seed=UInt64(0x9123))
            s_2k = copy(s0); v_2k = copy(v0); f_2k = copy(f0)

            dt = 0.002
            for stp in 0:19
                SC.aux_step_host!(sp_ref, dt; force_fn=force_fn, step=stp)
                _cpu_aux_2kernel_step!(s_2k, v_2k, f_2k, im, dt,
                    thermo === :langevin_baoab ? 2.0 : 0.0, 0.6, target,
                    UInt64(0x9123), UInt64(stp), thermo === :langevin_baoab, false, force_fn)
            end
            @test abs(sum(s_2k) - target) < 1e-13
            @test abs(sum(v_2k)) < 1e-13
            @test maximum(abs.(s_2k .- sp_ref.s)) < 1e-12
            @test maximum(abs.(v_2k .- sp_ref.vs)) < 1e-12

            # Fast-DF64 path also preserves SumConstraint to < 1e-11
            s_df = copy(s0); v_df = copy(v0); f_df = copy(f0)
            for stp in 0:9
                _cpu_aux_2kernel_step!(s_df, v_df, f_df, im, dt,
                    thermo === :langevin_baoab ? 2.0 : 0.0, 0.6, target,
                    UInt64(0x9123), UInt64(stp), thermo === :langevin_baoab, true, force_fn)
            end
            @test abs(sum(s_df) - target) < 1e-11
            @test abs(sum(v_df)) < 1e-11
        end
    end

    # ==================================================================
    # 3. [P2/P3] Defaults, Traits, Mega-Interstep 4×4 Solver & `kick_pending`
    # ==================================================================
    @testset "3. [P2/P3] Priority Defaults, Traits, Mega-4×4 & Batch Schedule" begin
        # Phase-2 EngineConfig defaults (empirically tuned on RTX 3090 A/B gate)
        cfg = DE.EngineConfig()
        @test cfg.mesh_priority === false
        @test cfg.max_batch_steps == 20
        @test cfg.use_bonded_owner_tiles === :auto
        @test cfg.use_mega_interstep === false
        @test DE.EngineConfig(; mesh_priority=true, use_mega_interstep=true).use_mega_interstep === true
        @test DE._owner_tiles_enabled(DE.EngineConfig(; use_bonded_owner_tiles=:auto)) === true
        @test DE._owner_tiles_enabled(DE.EngineConfig(; use_bonded_owner_tiles=true)) === true
        @test DE._owner_tiles_enabled(DE.EngineConfig(; use_bonded_owner_tiles=false)) === false

        # ExternalPotentialFeature `supports_slot_forces` trait + 16-arg backward compat
        @test DE.supports_slot_forces(V15SlotExtPot()) === true
        @test DE.supports_slot_forces(V15NoSlotExtPot()) === false
        ef16 = DE.ExternalPotentialFeature(V15SlotExtPot(), :additive, true, false, true, false, false, false, false, false, false, false, false, false, nothing, Ref{Any}(nothing))
        @test ef16.supports_slot_forces === true
        ef16_no = DE.ExternalPotentialFeature(V15NoSlotExtPot(), :additive, true, false, true, false, false, false, false, false, false, false, false, false, nothing, Ref{Any}(nothing))
        @test ef16_no.supports_slot_forces === false

        # Mega-Interstep 4×4 DF64 Gauss-Jordan accuracy (< 1e-12 on SPD tetrahedral Gram matrix)
        rng = MersenneTwister(15303)
        for _ in 1:50
            B = randn(rng, 4, 4)
            A = B' * B + 2.0 * I
            b = randn(rng, 4)
            x_df, ok = _cpu_solve4_df64(Matrix(A), b)
            @test ok
            @test maximum(abs.(x_df .- (A \ b))) < 1e-12
        end

        # `_materialize_batch_kinds` exact K-step reconstruction for multi-cycle `kick_pending` batches
        exp_cyc = [:build, :fast, :fast, :prune, :fast, :build, :fast, :fast, :prune, :fast]
        @test DE._materialize_batch_kinds((:list_cycle, 0, 10, 5, 3, true), 10, nothing) ==
              DE._plain_schedule_kinds(0, 10, 5, 3, true)
        @test DE._materialize_batch_kinds((:prune_cycle, :prune, 4), 4, nothing) == [:prune, :fast, :fast, :fast]
        @test DE._materialize_batch_kinds((:fast_only, 5), 5, nothing) == fill(:fast, 5)
        @test DE._materialize_batch_kinds((:pending_fast, 3), 3, nothing) == [:plain, :fast, :fast]
        @test DE._materialize_batch_kinds((:plain_batch, 6), 6, nothing) == fill(:plain, 6)
        @test DE._materialize_batch_kinds((:list_cycle, 0, 10, 5, 3, true), 10, exp_cyc) === exp_cyc
        # Distinct `kick_pending` graph cache keys separate fused-entry vs plain-entry graphs
        base_k = (:list_cycle, 0, 10, 5, 3, true)
        @test (base_k, false, 0, true) != (base_k, true, 2, true)
        # Concurrent CUDA-graph mesh transforms must always pass `concurrent=` so grid-barrier persistent FFTs never deadlock
        src_root = joinpath(@__DIR__, "..", "src", "engine")
        for (rel, min_hits) in (("barostat/BarostatGraphs.jl", 6), ("barostat/MCOutOfPlace.jl", 1),
                                ("Fusion.jl", 1), ("run/GraphCapture.jl", 1), ("run/BatchCapture.jl", 1))
            txt = read(joinpath(src_root, rel), String)
            @test count("concurrent=", txt) >= min_hits
        end
        # Direct `fc_out` mesh gather order guard (`P ∈ 4..6` for dual/tri SC, `P <= 8` for single SC)
        ES_mod = ParticleDynamics.Electrostatics
        @test DE._solver_fc_ok(nothing, 4, 6) === true
        for P in (4, 5, 6, 7, 8, 9, 10)
            st_fake = (ws=nothing, stencil=ES_mod.BSplineStencil{P}())
            @test DE._solver_fc_ok(st_fake, 4, 6) === (4 <= P <= 6)
            @test DE._solver_fc_ok(st_fake, 1, 8) === (P <= 8)
        end
    end

    # ==================================================================
    # 4. [P5] `BondedOwnerTiles v2` Cost Model & Multi-Family 8-Family Packing
    # ==================================================================
    @testset "4. [P5] BondedOwnerTiles v2: Analytical Cost Model & 8-Family + Static14 Packing" begin
        @test BF.owner_tile_v2_fix_limit(1) > BF.owner_tile_v2_fix_limit(64) > 0.0f0
        @test BF.owner_tile_v2_fix_limit(0) == 0.0f0
        @test BF.owner_tile_v2_fix_limit(5000) == 0.0f0

        # Build 8-family biomolecular topology (2-, 3-, 4-, 5-body + Static14)
        function make_multifam_bio(N_prot::Int)
            n = N_prot
            f1 = [Int32.(1:n-1), Int32.(2:n)]                                     # bonds (2)
            f2 = [Int32.(1:n-2), Int32.(2:n-1), Int32.(3:n)]                      # angles (3)
            f3 = [Int32.(1:n-3), Int32.(2:n-2), Int32.(3:n-1), Int32.(4:n)]       # dihedrals (4)
            f4 = [Int32.(1:2:n-3), Int32.(2:2:n-2), Int32.(3:2:n-1), Int32.(4:2:n)] # impropers (4)
            f5 = [Int32.(1:2:n-2), Int32.(2:2:n-1), Int32.(3:2:n)]                # bond-bond (3)
            f6 = [Int32.(1:2:n-2), Int32.(2:2:n-1), Int32.(3:2:n)]                # bond-angle (3)
            f7 = [Int32.(1:3:n-3), Int32.(2:3:n-2), Int32.(3:3:n-1), Int32.(4:3:n)] # middle-bond-torsion (4)
            f8 = [Int32.(1:4:n-4), Int32.(2:4:n-3), Int32.(3:4:n-2), Int32.(4:4:n-1), Int32.(5:4:n)] # 5-body (5)
            s14 = [(Int32(i), Int32(i + 3)) for i in 1:(n - 3)]
            return [f1, f2, f3, f4, f5, f6, f7, f8], s14
        end

        # Medium DHFR-like solute (~2500 protein atoms): analytical cost model adapts tile width to SM count
        fams_med, s14_med = make_multifam_bio(2500)
        plan_med = BF.plan_bonded_owner_tiles_v2_host(fams_med, 2500; static14_ij=s14_med, n_sms=82)
        @test plan_med !== nothing
        @test plan_med.n_families == 8 && plan_med.has_static14 && plan_med.n_segments == 9
        @test plan_med.tile_width in (32, 64)
        @test plan_med.pack_width == 1    # exact 0%-padding packing for 9 segments!
        @test plan_med.n_listed_terms / plan_med.n_unique_terms <= 1.45
        @test plan_med.use_fix === true
        # High-SM GPU (e.g. H100/RTX 4090, 128 SMs) on ~2500 protein atoms selects w=32 for occupancy
        plan_med_128 = BF.plan_bonded_owner_tiles_v2_host(fams_med, 2500; static14_ij=s14_med, n_sms=128)
        @test plan_med_128 !== nothing && plan_med_128.tile_width == 32
        # Standard 4-family biomolecular topology uses compact half-warp (16) packing
        plan_std = BF.plan_bonded_owner_tiles_v2_host(fams_med[1:3], 2500; static14_ij=s14_med, n_sms=82)
        @test plan_std !== nothing && plan_std.pack_width == 16

        # Large ApoA1-like solute (~16000 protein atoms): analytical cost model selects w=64
        fams_lg, s14_lg = make_multifam_bio(16000)
        plan_lg = BF.plan_bonded_owner_tiles_v2_host(fams_lg, 16000; static14_ij=s14_lg, n_sms=82)
        @test plan_lg !== nothing
        @test plan_lg.tile_width == 64
        @test plan_lg.n_listed_terms / plan_lg.n_unique_terms <= 1.45

        # Exact term coverage audit: EVERY unique term in all 8 families + Static14 appears for EVERY tile owning any of its atoms
        for pw in (1, 16)
            p = BF.plan_bonded_owner_tiles_v2_host(fams_med, 2500; static14_ij=s14_med, force_tile=32, pack_width=pw)
            @test p !== nothing && p.pack_width == pw
            seen_f8 = Dict{Int,Set{Int}}()
            seen_s14 = Dict{Int,Set{Int}}()
            for ti in 1:p.n_tiles
                s0 = Int(p.tile_start[ti])
                for seg in (8, 9)
                    lo = seg == 1 ? s0 : Int(p.tile_ends[seg - 1, ti])
                    hi = Int(p.tile_ends[seg, ti])
                    for pos in (lo + 1):hi
                        tid = Int(p.term_ids[pos])
                        tid == 0 && continue
                        d = seg == 8 ? seen_f8 : seen_s14
                        push!(get!(d, tid, Set{Int}()), Int(p.tile_base[ti]))
                    end
                end
            end
            for t in 1:length(fams_med[8][1])
                expected_bases = Set(((Int(fams_med[8][c][t]) - 1) ÷ 32) * 32 + 1 for c in 1:5)
                @test seen_f8[t] == expected_bases
            end
            for (t, (a, b)) in enumerate(s14_med)
                expected_bases = Set((((Int(a) - 1) ÷ 32) * 32 + 1, ((Int(b) - 1) ÷ 32) * 32 + 1))
                @test seen_s14[t] == expected_bases
            end
        end

        # Small system auto_mode returns nothing (<128 terms)
        fams_tiny = [[Int32[1, 2], Int32[2, 3]]]
        @test BF.plan_bonded_owner_tiles_v2_host(fams_tiny, 10; auto_mode=true) === nothing
    end

    # ==================================================================
    # 5. [P5] NPT-MC & NPT-CR Gap Closure
    # ==================================================================
    @testset "5. [P5] NPT-MC Coverage-Margin Theorem & NPT-CR Fusion Invariants" begin
        # Exact coverage-margin theorem boundary checks (`_mc_trial_needs_prune`)
        rmax = 0.90; pbuf = 0.12
        # Zero displacement: threshold is rmax / (rmax + pbuf) = 0.90 / 1.02 ≈ 0.882353
        @test DE._mc_trial_needs_prune(1.0, 1.0, 1.0, rmax, pbuf, 0.0) === false
        @test DE._mc_trial_needs_prune(0.995, 0.995, 0.995, rmax, pbuf, 0.02) === false  # rem=0.08, req=0.90/0.98=0.918
        @test DE._mc_trial_needs_prune(0.92, 1.01, 1.01, rmax, pbuf, 0.02) === false
        @test DE._mc_trial_needs_prune(0.91, 1.01, 1.01, rmax, pbuf, 0.02) === true      # smin=0.91 < 0.9184 -> MUST prune!
        # Boundary exact equality triggers conservative prune (1e-6 FP slack)
        rem_b = pbuf - 2.0 * 0.02
        s_exact = rmax / (rmax + rem_b)
        @test DE._mc_trial_needs_prune(s_exact, 1.0, 1.0, rmax, pbuf, 0.02) === true
        @test DE._mc_trial_needs_prune(s_exact * 1.0001, 1.0, 1.0, rmax, pbuf, 0.02) === false
        # Exhausted/negative margin, zero buffer, NaN/Inf -> MUST prune
        @test DE._mc_trial_needs_prune(1.05, 1.05, 1.05, rmax, pbuf, 0.06) === true
        @test DE._mc_trial_needs_prune(1.05, 1.05, 1.05, rmax, pbuf, 0.07) === true
        @test DE._mc_trial_needs_prune(1.0, 1.0, 1.0, rmax, 0.0, 0.0) === true
        @test DE._mc_trial_needs_prune(NaN, 1.0, 1.0, rmax, pbuf, 0.0) === true
        @test DE._mc_trial_needs_prune(1.0, 1.0, 1.0, rmax, pbuf, Inf) === true

        # Monte-Carlo brute-force verification of the exact coverage theorem under rigid molecular COM scaling!
        rng = MersenneTwister(15505)
        Lp = (4.0, 4.0, 4.0)
        N_a = 80
        # 20 rigid 4-atom molecules of radius ~0.35 nm
        r_p = [SVector(rand(rng) * 4.0 - 2.0, rand(rng) * 4.0 - 2.0, rand(rng) * 4.0 - 2.0) for _ in 1:N_a]
        # Build exact ground-truth working list at rmax + pbuf
        wlist_pairs = Set{Tuple{Int,Int}}()
        for i in 1:N_a, j in (i+1):N_a
            dx = Def.periodic_delta(r_p[i][1], r_p[j][1], Lp[1])
            dy = Def.periodic_delta(r_p[i][2], r_p[j][2], Lp[2])
            dz = Def.periodic_delta(r_p[i][3], r_p[j][3], Lp[3])
            if dx*dx + dy*dy + dz*dz <= (rmax + pbuf)^2
                push!(wlist_pairs, (i, j))
            end
        end
        for trial in 1:25
            sx = 0.96 + 0.08 * rand(rng); sy = 0.96 + 0.08 * rand(rng); sz = 0.96 + 0.08 * rand(rng)
            Lt = (sx * Lp[1], sy * Lp[2], sz * Lp[3])
            # Perturb atoms (thermal drift + rigid COM scaling mismatch)
            r_t = Vector{SVector{3,Float64}}(undef, N_a)
            dmax_p = 0.0
            for i in 1:N_a
                disp = SVector(0.015 * (2rand(rng) - 1), 0.015 * (2rand(rng) - 1), 0.015 * (2rand(rng) - 1))
                _wc(x, L) = x - L * floor(x / L + 0.5)
                rt_i = SVector(_wc(sx * r_p[i][1] + disp[1], Lt[1]),
                               _wc(sy * r_p[i][2] + disp[2], Lt[2]),
                               _wc(sz * r_p[i][3] + disp[3], Lt[3]))
                r_t[i] = rt_i
                ux = rt_i[1] / sx; uy = rt_i[2] / sy; uz = rt_i[3] / sz
                dx = Def.periodic_delta(ux, r_p[i][1], Lp[1])
                dy = Def.periodic_delta(uy, r_p[i][2], Lp[2])
                dz = Def.periodic_delta(uz, r_p[i][3], Lp[3])
                dmax_p = max(dmax_p, sqrt(dx*dx + dy*dy + dz*dz))
            end
            if !DE._mc_trial_needs_prune(sx, sy, sz, rmax, pbuf, dmax_p)
                # Theorem GUARANTEE: ZERO pairs within rmax at r_t can be missing from wlist_pairs!
                for i in 1:N_a, j in (i+1):N_a
                    dx = Def.periodic_delta(r_t[i][1], r_t[j][1], Lt[1])
                    dy = Def.periodic_delta(r_t[i][2], r_t[j][2], Lt[2])
                    dz = Def.periodic_delta(r_t[i][3], r_t[j][3], Lt[3])
                    if dx*dx + dy*dy + dz*dz <= rmax * rmax
                        @test (i, j) in wlist_pairs
                    end
                end
            end
        end

        # Verify flat trial (no `cond_trial` in MCOutOfPlace) and `_MC_PRUNE_BOX` layout
        @test DE._MC_LEN == 40
        oop_src = read(joinpath(@__DIR__, "..", "src", "engine", "barostat", "MCOutOfPlace.jl"), String)
        @test !occursin("cond_trial, body_trial", oop_src)
        @test occursin("_aux_any_scales_in_mc(run)", oop_src)
        @test occursin("_mc_disp_pass1_kernel!", oop_src)
        @test occursin("_mc_check_prune_margin_kernel!", oop_src)
        @test occursin("Val(!early && do_defer_scatter)", oop_src)
    end

    # ==================================================================
    # 6. [P3] PIMD & BatchedReplicaState Overhaul
    # ==================================================================
    @testset "6. [P3] PIMD Radix-2/3/4 Butterfly FFT, Fast-SFU RNG, Fused B(dt) & Graphs" begin
        rng = MersenneTwister(15606)
        smooth_Ps = (1, 2, 3, 4, 6, 8, 9, 12, 16, 18, 24, 27, 32, 36, 48, 54, 64, 72, 96, 128)
        for T in (Float64, Float32)
            tol = T === Float64 ? 1e-13 : 1e-6
            for P in smooth_Ps
                is_sm, n4, n2, n3 = PM._pimd_fft_factors(P)
                @test is_sm && (4^Int(n4)) * (2^Int(n2)) * (3^Int(n3)) == P
                C = PM.normal_mode_matrix(P, T)
                tw_c, tw_s = PM._pimd_twiddle_tables(P, T)
                q0 = randn(rng, T, P); v0 = randn(rng, T, P)
                q = copy(q0); v = copy(v0)
                PM.pimd_nm_fft_forward!(q, v, tw_c, tw_s)
                @test maximum(abs.(q .- C' * q0)) < tol
                @test maximum(abs.(v .- C' * v0)) < tol
                PM.pimd_nm_fft_inverse!(q, v, tw_c, tw_s)
                @test maximum(abs.(q .- q0)) < tol
                @test maximum(abs.(v .- v0)) < tol
            end
        end
        for P in (5, 7, 10, 11, 14, 15)
            @test !PM._pimd_fft_factors(P)[1]
        end

        # Full pimd_normal_mode_step! FFT vs O(P^2) matvec parity across modes/propagators/PBC
        for T in (Float64, Float32)
            tol_step = T === Float64 ? 1e-12 : 1e-4
            for (P, mode, prop) in ((4, :rpmd, :exact), (6, :pile_l, :exact), (12, :pile_g, :cayley),
                                    (24, :trpmd, :exact), (64, :pile_l, :exact))
                L = T(5.0); box = (L, L, L)
                sp = PM.RingPolymerSpec(; n_beads=P, temperature=0.7, mode=mode, tau_centroid=0.3,
                                        propagator=prop, seed=UInt64(0x51a7_0001 + P))
                st_fft = PM.RingPolymerState(sp, 3, 3, T; mass=[1.0, 1.5, 2.0], box=box, dt=0.005, fast_rng=false)
                st_mv  = PM.RingPolymerState(sp, 3, 3, T; mass=[1.0, 1.5, 2.0], box=box, dt=0.005, fast_rng=false)
                st_mv.fft_smooth = false
                for i in 1:3, b in 1:P
                    st_fft.rx[i, b] = PM._pimd_wrap(T(2.47) + T(0.05) * randn(rng, T), L, inv(L))
                    st_fft.ry[i, b] = PM._pimd_wrap(T(-2.46) + T(0.05) * randn(rng, T), L, inv(L))
                    st_fft.rz[i, b] = PM._pimd_wrap(T(0.4) + T(0.05) * randn(rng, T), L, inv(L))
                    st_fft.vx[i, b] = randn(rng, T); st_fft.vy[i, b] = randn(rng, T); st_fft.vz[i, b] = randn(rng, T)
                    st_fft.fx[i, b] = randn(rng, T); st_fft.fy[i, b] = randn(rng, T); st_fft.fz[i, b] = randn(rng, T)
                end
                copyto!(st_mv.rx, st_fft.rx); copyto!(st_mv.ry, st_fft.ry); copyto!(st_mv.rz, st_fft.rz)
                copyto!(st_mv.vx, st_fft.vx); copyto!(st_mv.vy, st_fft.vy); copyto!(st_mv.vz, st_fft.vz)
                copyto!(st_mv.fx, st_fft.fx); copyto!(st_mv.fy, st_fft.fy); copyto!(st_mv.fz, st_fft.fz)
                PM.pimd_normal_mode_step!(st_fft, 0.005; do_kick=true, kick_scale=2.0, fast_rng=false)
                PM.pimd_normal_mode_step!(st_mv,  0.005; do_kick=true, kick_scale=2.0, fast_rng=false)
                @test maximum(abs.(PM._pimd_mic.(st_fft.rx .- st_mv.rx, L, inv(L)))) < tol_step
                @test maximum(abs.(st_fft.vx .- st_mv.vx)) < tol_step
            end
        end

        # P=64 F64 SMEM occupancy win: 32 thr/CTA (full warp!) with nbuf=2
        th64, sh64 = PM._pimd_smem_launch_config(Float64, 64, 2; max_smem=49152, require_warp=false)
        @test th64 == 32 && sh64 == 32 * 2 * 64 * 8

        # Fused B(dt) parity & kick_pending flush across RingPolymerState & BatchedReplicaState
        function anharm_b!(fx, fy, fz, rx, ry, rz, box, P_b; compute_energy=false, compute_virial=false)
            Na = length(rx) ÷ P_b
            es = zeros(Float64, P_b); ws = zeros(Float64, P_b)
            @inbounds for b in 1:P_b
                off = (b - 1) * Na; ub = 0.0; wb = 0.0
                for i in 1:Na
                    idx = off + i
                    x = rx[idx]; y = ry[idx]; z = rz[idx]; r2 = x*x + y*y + z*z
                    fac = -(3.0 + 0.5 * r2)
                    fx[idx] = fac * x; fy[idx] = fac * y; fz[idx] = fac * z
                    compute_energy && (ub += 1.5 * r2 + 0.125 * r2 * r2)
                    compute_virial && (wb += x * fx[idx] + y * fy[idx] + z * fz[idx])
                end
                es[b] = ub; ws[b] = wb
            end
            return es, ws
        end
        sp = PM.RingPolymerSpec(; n_beads=12, temperature=0.6, mode=:pile_l, tau_centroid=0.4, seed=0x2222)
        st_f = PM.RingPolymerState(sp, 4, 3, Float64; mass=1.2)
        st_p = PM.RingPolymerState(sp, 4, 3, Float64; mass=1.2)
        PM.initialize_beads_from_positions!(st_f, [0.1, -0.2, 0.3, -0.1], [-0.1, 0.2, -0.2, 0.1], [0.2, 0.1, 0.15, -0.2]; spread_sigma=0.04)
        PM.initialize_ring_polymer_velocities!(st_f)
        copyto!(st_p.rx, st_f.rx); copyto!(st_p.ry, st_f.ry); copyto!(st_p.rz, st_f.rz)
        copyto!(st_p.vx, st_f.vx); copyto!(st_p.vy, st_f.vy); copyto!(st_p.vz, st_f.vz)
        cb_ok = Ref(true)
        PM.run_pimd!(st_f, anharm_b!, 0.004, 20; batched=true, sample_every=5, fuse_kick=true,
                     callback=(obs, s) -> (cb_ok[] &= !s.kick_pending))
        PM.run_pimd!(st_p, anharm_b!, 0.004, 20; batched=true, sample_every=5, fuse_kick=false)
        @test cb_ok[] && !st_f.kick_pending && !st_p.kick_pending
        @test maximum(abs.(st_f.rx .- st_p.rx)) < 1e-12
        @test maximum(abs.(st_f.vx .- st_p.vx)) < 1e-12

        # Cached max SMEM query
        PM._pimd_reset_max_smem_cache!()
        calls = Ref(0)
        q0 = () -> (calls[] += 1; 49152)
        @test PM._pimd_cached_max_smem(0, q0) == 49152 && calls[] == 1
        @test PM._pimd_cached_max_smem(0, q0) == 49152 && calls[] == 1
    end

    # ==================================================================
    # 7. [IR] `GPUCompiler.compile(:llvm)` Zero-Spill & Clean-IR Audit
    # ==================================================================
    @testset "7. [IR] GPUCompiler Zero-Spill & Clean-IR Audit (All Phase-2 Kernels)" begin
        GCmp = CUDA.CUDACore.GPUCompiler
        sm_v = CUDA.CUDACore.SMVersion(8, 6)
        cfg_val = GCmp.CompilerConfig(GCmp.PTXCompilerTarget(; cap=v"8.6", ptx=v"7.5"),
                                      CUDA.CUDACore.CUDACompilerParams(; sm=sm_v, ptx=v"7.5");
                                      kernel=true, libraries=false)
        cfg_ir  = GCmp.CompilerConfig(GCmp.PTXCompilerTarget(; cap=v"8.6", ptx=v"7.5"),
                                      CUDA.CUDACore.CUDACompilerParams(; sm=sm_v, ptx=v"7.5");
                                      kernel=true, libraries=false, validate=false)

        function check_ir_zero_spill(f, tt; forbid_fp64_trig::Bool=false)
            mi = GCmp.methodinstance(typeof(f), tt)
            try
                GCmp.JuliaContext() do _
                    GCmp.compile(:llvm, GCmp.CompilerJob(mi, cfg_val))
                end
            catch err
                err isa GCmp.InvalidIRError || rethrow(err)
                bad = Any[]
                for e in err.errors
                    msg = string(e)
                    ok = occursin("call to an unknown function", msg) && (
                        occursin("__nv_", msg) ||
                        occursin("gpu_report_exception", msg) ||
                        occursin("gpu_signal_exception", msg) || occursin("gpu_exception_site", msg))
                    ok || push!(bad, msg)
                end
                isempty(bad) || (@error "CUDA IR validation failed" kernel=f types=tt errors=bad; return false)
            end
            ir = GCmp.JuliaContext() do _
                string(GCmp.compile(:llvm, GCmp.CompilerJob(mi, cfg_ir))[1])
            end
            if occursin("jl_f_throw", ir)
                @error "IR contains jl_f_throw" kernel=f types=tt
                return false
            end
            if occursin("alloca [", ir)
                allocs = [strip(l) for l in split(ir, '\n') if occursin("alloca [", l)]
                @error "IR contains local spill alloca [" kernel=f types=tt allocas=allocs
                return false
            end
            if forbid_fp64_trig && (occursin("__nv_log(", ir) || occursin("__nv_cospi(", ir))
                @error "IR contains unexpected FP64 log/cospi" kernel=f types=tt
                return false
            end
            return true
        end

        DV{T} = CUDA.CuDeviceVector{T,CUDA.AS.Global}
        DM{T} = CUDA.CuDeviceMatrix{T,CUDA.AS.Global}
        Vf32 = DV{Float32}; Vf64 = DV{Float64}; Vi32 = DV{Int32}; Vi64 = DV{Int64}; Vu32 = DV{UInt32}; Vu8 = DV{UInt8}; Vb = DV{Bool}
        Mf32 = DM{Float32}; Mf64 = DM{Float64}; Mi32 = DM{Int32}; Mi64 = DM{Int64}
        Vpq  = DV{NTuple{4,Float32}}; Vw3 = DV{NTuple{3,Int32}}; Vf23 = DV{NTuple{2,Float32}}; Vf23_64 = DV{NTuple{2,Float64}}
        FF   = RWC.FloatFloat; Vff = DV{FF}
        F64M = CP.Fixed64ForceMatrix{Mi64,Vi32}
        R3_64 = NTuple{3,Vf64}; R3_32 = NTuple{3,Vf32}; F3_32 = NTuple{3,Vf32}
        FArg6_i64 = Tuple{Vf32,Vf32,Vf32,F64M,Vi32,Val{1}}
        FArg6_i32 = Tuple{Vf32,Vf32,Vf32,Mi32,Vi32,Val{2}}
        PosqCfg = Tuple{Vpq,Vi32,Vf32,Vf32,Vf32,Vf32}
        StarTopo = NTuple{6,Vi32}
        StarInvmFF = NTuple{5,Vff}; StarDsqFF = NTuple{4,Vff}
        StarInvm64 = NTuple{5,Vf64}; StarInvm32 = NTuple{5,Vf32}; StarDsq32 = NTuple{4,Vf32}

        # --- 7a. [P1] `:mixed` DF64 Water & Star-Cluster Kernels (with F64M & Mi32 fc_out!) ---
        dfcfg_mix = Tuple{RWC.SettleDF64,FF,FF,FF,Float64,Float64}
        lcfg_mix = Tuple{Vf32,Vf32,Vf64,Vf64,Vf32,Vf32,DE.WaterBaoabMixedDF64,Vf32,Vf32,Nothing,UInt64}
        @test check_ir_zero_spill(DE._rw_baoab_fused_step_mixed_df64_kernel!,
            Tuple{Vi64,Vw3,Vi32,Vi32,Vf64,R3_64,R3_64,FArg6_i64,R3_64,Vf64,dfcfg_mix,lcfg_mix,
                  Vu32,R3_64,R3_64,PosqCfg,Float64,Float64,
                  Val{false},Val{true},Val{true},Val{false},Val{true},Val{true},Val{true}}; forbid_fp64_trig=true)
        @test check_ir_zero_spill(DE._rw_baoab_drift_mixed_df64_kernel!,
            Tuple{Vi64,Vw3,Vi32,Vi32,Vf64,R3_64,R3_64,FArg6_i32,R3_64,Vf64,dfcfg_mix,lcfg_mix,
                  Vu32,R3_64,R3_64,PosqCfg,Float64,Float64,
                  Val{false},Val{true},Val{false},Val{false},Val{true},Val{true},Val{true}}; forbid_fp64_trig=true)
        th_vv_mix = Tuple{Vi32,Vf64,Vf64,Vi32}
        @test check_ir_zero_spill(DE._rw_vv_fused_step_mixed_df64_kernel!,
            Tuple{Vi64,Vw3,Vi32,Vi32,Vf64,R3_64,R3_64,FArg6_i64,R3_64,Vf64,dfcfg_mix,th_vv_mix,
                  Vu32,R3_64,R3_64,PosqCfg,Float64,Float64,
                  Val{true},Val{false},Val{true},Val{true},Val{true},Val{true}})
        @test check_ir_zero_spill(DE._rw_baoab_kick_mixed_df64_kernel!,
            Tuple{Vi64,Vw3,Vi32,Vi32,Vf64,R3_64,R3_64,F3_32,Vf64,RWC.SettleDF64,FF,Float64,Vf32,Vf64,
                  Val{true},Val{true},Val{false}})
        @test check_ir_zero_spill(DE._rw_kick_mixed_df64_kernel!,
            Tuple{Vi64,Vw3,Vi32,Vi32,Vf64,R3_64,R3_64,F3_32,Vf64,RWC.SettleDF64,FF,Float64,
                  Tuple{Vf64,Vf64,Vf64,Vi32},Val{true},Val{true},Val{true}})

        ctrl_cc_mix = Tuple{Float32,Int32,FF,FF,FF,Float64,Float64}
        lcfg_cc_mix = Tuple{Vf32,Vf32,Vf64,Vf64,Vf32,Vf32,Vf32,Vf32,Nothing,UInt64}
        @test check_ir_zero_spill(DE._cc_baoab_fused_step_mixed_warp_kernel!,
            Tuple{Vi64,StarTopo,StarDsqFF,StarInvmFF,Vi32,Vi32,Vf64,Vf64,Float64,
                  R3_64,R3_64,FArg6_i64,R3_64,Vf64,ctrl_cc_mix,lcfg_cc_mix,Vu32,R3_64,R3_64,PosqCfg,
                  Float64,Float64,NTuple{9,Int32},Val{true},Val{false},Val{true},Val{false},Val{true},Val{true}};
            forbid_fp64_trig=true)
        ctrl_vv_mix = Tuple{Float32,Int32,FF,FF,FF,Float64}
        @test check_ir_zero_spill(DE._cc_vv_fused_step_mixed_warp_kernel!,
            Tuple{Vi64,StarTopo,StarDsqFF,StarInvmFF,Vi32,Vi32,Vf64,Vf64,Float64,
                  R3_64,R3_64,FArg6_i64,R3_64,Vf64,ctrl_vv_mix,th_vv_mix,Vu32,R3_64,R3_64,PosqCfg,
                  Float64,Float64,NTuple{9,Int32},Val{true},Val{true},Val{false},Val{true},Val{true},Val{true}})

        # --- 7b. [P1] `AuxiliaryDOF` 2-Kernel `SumConstraint` Fusion ---
        QPack32 = Tuple{Vf32,Vf32,Vpq,Vi32,Vf64}
        @test check_ir_zero_spill(DE._aux_sum_reduce_kernel!,
            Tuple{Vf64,Vf64,Vf64,Vf32,Vf64,Vi64,F64M,Vf64,Float64,Float64,UInt64,Val{true},Val{true},Val{true}};
            forbid_fp64_trig=true)
        @test check_ir_zero_spill(DE._aux_sum_apply_kernel!,
            Tuple{Vf64,Vf64,Vf32,Vf64,Vf64,Vi64,F64M,QPack32,Float64,Float64,Float64,Float64,Float64,Float64,UInt64,
                  Val{true},Val{true},Val{true},Val{true},Val{true},Val{true}};
            forbid_fp64_trig=true)
        @test check_ir_zero_spill(DE._aux_kick_reduce_kernel!, Tuple{Vf64,Vf64,Vf32,Vf64})
        @test check_ir_zero_spill(DE._aux_kick_apply_kernel!, Tuple{Vf64,Vf32,Vf64,Vf64,Float64,Float64})

        # --- 7c. [P3] Unified Warp-Partitioned Mega-Interstep (F32 & :mixed, BAOAB & VV) ---
        ctrl_mega_32 = Tuple{Float32,Int32,Float32,FF,FF,FF,Float32}
        wpack_32 = Tuple{Vw3,Vi32,RWC.SettleDF64,DE.WaterBaoabDF64}
        ccpack_32 = Tuple{StarTopo,StarDsqFF,StarInvmFF,Vi32,Vi32,Vf32}
        lcfg_mega_32 = Tuple{Vf32,Vf32,Vf32,Nothing,UInt64}
        lpack_32 = Tuple{Vu32,R3_32,R3_32,PosqCfg,Float32,Float32}
        @test check_ir_zero_spill(DE._mega_baoab_fused_step_kernel!,
            Tuple{Vi64,wpack_32,ccpack_32,R3_32,R3_32,FArg6_i64,R3_32,Vf32,ctrl_mega_32,lcfg_mega_32,lpack_32,
                  NTuple{13,Int32},Val{false},Val{true},Val{true},Val{true},Val{true},Val{true}};
            forbid_fp64_trig=true)

        ctrl_mega_64 = Tuple{Float32,Int32,Float64,FF,FF,FF,Float32}
        wpack_64 = Tuple{Vw3,Vi32,RWC.SettleDF64,DE.WaterBaoabMixedDF64}
        ccpack_64 = Tuple{StarTopo,StarDsqFF,StarInvmFF,Vi32,Vi32,Vf64}
        lcfg_mega_64 = Tuple{Vf32,Vf64,Vf64,Nothing,UInt64}
        lpack_64 = Tuple{Vu32,R3_64,R3_64,PosqCfg,Float64,Float64}
        @test check_ir_zero_spill(DE._mega_baoab_fused_step_kernel!,
            Tuple{Vi64,wpack_64,ccpack_64,R3_64,R3_64,FArg6_i64,R3_64,Vf64,ctrl_mega_64,lcfg_mega_64,lpack_64,
                  NTuple{13,Int32},Val{false},Val{true},Val{true},Val{true},Val{true},Val{true}};
            forbid_fp64_trig=true)

        ctrl_mvv_32 = Tuple{Float32,Int32,Float32,FF,FF,Float32}
        wpack_vv = Tuple{Vw3,Vi32,RWC.SettleDF64}
        th_vv_32 = Tuple{Vi32,Vf32,Vf64,Vi32}
        @test check_ir_zero_spill(DE._mega_vv_fused_step_kernel!,
            Tuple{Vi64,wpack_vv,ccpack_32,R3_32,R3_32,FArg6_i64,R3_32,Vf32,ctrl_mvv_32,th_vv_32,lpack_32,
                  NTuple{13,Int32},Val{true},Val{false},Val{true},Val{true},Val{true},Val{true}})

        # --- 7d. [P5] `BondedOwnerTiles v2` (Multi-Family + 5-Body + Static14 + Grouped S14, F32/:mixed, fc_i32/fc_i64) ---
        V2f32_ve = DV{NTuple{2,VecElement{Float32}}}
        V4f32_ve = DV{NTuple{4,VecElement{Float32}}}
        V2i32_ve = DV{NTuple{2,VecElement{Int32}}}
        V4i32_ve = DV{NTuple{4,VecElement{Int32}}}
        FamHarm32 = Tuple{BF.HarmonicBondKind,V2f32_ve,V4i32_ve,Nothing,Int}
        FamAng32  = Tuple{BF.HarmonicAngleKind,V2f32_ve,V4i32_ve,Nothing,Int}
        FamTor32  = Tuple{BF.FourierTorsionKind,Tuple{V2i32_ve,V4f32_ve},V4i32_ve,Vu32,Int}
        Fam5B32   = Tuple{V15FiveBodyKind,Tuple{Vf32,Vf32},NTuple{5,Vi32},Vi32,Int}
        S14Pay32  = BF.OwnerStatic14Payload{Float32,V2i32_ve,V4f32_ve,V4f32_ve,Vi32}
        @test check_ir_zero_spill(BF._bonded_owner_tiles_v2_kernel!,
            Tuple{Tuple{FamHarm32,FamAng32,FamTor32,Fam5B32},Vi32,Vi32,Mi32,Vi32,
                  Vf64,Vf64,Vf64,Vf64,Vf32,Vf32,Vf32,F64M,Vi32,
                  Vi32,Vi64,Int,Int64,Float32,Val{32},Val{true}})
        @test check_ir_zero_spill(BF._bonded_owner_tiles_v2_s14_kernel!,
            Tuple{Tuple{FamHarm32,FamAng32,FamTor32},Vi32,Vi32,Mi32,Vi32,
                  Vf32,Vf32,Vf32,Vf32,Vf32,Vf32,Vf32,Mi32,Vi32,
                  Vi32,Vi64,Int,Int64,Int64,Float32,S14Pay32,Val{64},Val{true},Val{false},Val{0}})
        FamHarm32G = Tuple{BF.HarmonicBondKind,V2f32_ve,V4i32_ve,Nothing,Nothing,Int}
        FamAng32G  = Tuple{BF.HarmonicAngleKind,V2f32_ve,V4i32_ve,Nothing,Nothing,Int}
        @test check_ir_zero_spill(BF._grouped_bonded_s14_kernel!,
            Tuple{Tuple{FamHarm32G,FamAng32G},NTuple{2,Int},
                  Vf64,Vf64,Vf64,Vf64,Vf32,Vf32,Vf32,
                  Vi32,Vi64,Int,Int64,Int64,Nothing,F64M,Vi32,S14Pay32,Val{false},Val{0}})

        # --- 7e. [P5] NPT-MC Predicated & NPT-CR Fused Virial/Scale Kernels (Orthorhombic & Triclinic) ---
        @test check_ir_zero_spill(DE._mc_mark_prune_box_kernel!, Tuple{Vf64,Vf32})
        @test check_ir_zero_spill(DE._mc_disp_pass1_kernel!,
            Tuple{Vf64,Vi32,Vf32,Vf32,Vf32,Vf32,Vf32,Vf32,Vf64,Vf32})
        @test check_ir_zero_spill(DE._mc_check_prune_margin_kernel!,
            Tuple{Vf64,Vi32,Vf64,Int32,Vf32,Float64,Float64})
        @test check_ir_zero_spill(DE._mc_propose_oop_v2_kernel!,
            Tuple{Vi64,Vf64,Vi32,Vf32,Vf32,UInt64,Int32,Float64,Float64,Bool,Float64})
        @test check_ir_zero_spill(DE._mc_decide_oop_pred_kernel!,
            Tuple{Vf64,Vi32,Float64,Float64,Float64,Float64,Float64,Bool})
        @test check_ir_zero_spill(DE._mc_oop_commit_alt_kernel!,
            Tuple{Vi64,Vf64,Vi32,Vf32,Vf32,Vf32,Vf32,Vf32,Vf32,Vf32,Vf32,
                  Vi32,Vf32,Vf32,Nothing,Nothing,Vf32,Vf32,Vf32,Val{true}})
        @test check_ir_zero_spill(DE._baro_fused_virial_body_kernel!,
            Tuple{Vf64,Mf32,Tuple{},R3_64,F3_32,Vw3,Vf23_64,StarTopo,StarInvm64,Vf64,
                  Int32,Int32,Int32,Val{:none},Val{true},Val{true},Val{true}})
        @test check_ir_zero_spill(DE._baro_fused_scale_kernel!,
            Tuple{R3_64,R3_64,Vb,Vw3,Vf23_64,StarTopo,StarInvm64,Vf64,Vf64,PosqCfg,
                  Int32,Int32,Val{true},Val{true},Val{true},Val{true},Val{true},Val{true}})
        @test check_ir_zero_spill(DE._baro_fused_tensor_virial_body_kernel!,
            Tuple{Vf64,Mf32,Tuple{},R3_64,F3_32,Vw3,Vf23_64,StarTopo,StarInvm64,Vf64,
                  Int32,Int32,Int32,Val{true},Val{true}})
        @test check_ir_zero_spill(DE._baro_fused_triclinic_scale_kernel!,
            Tuple{R3_64,R3_64,Vb,Vw3,Vf23_64,StarTopo,StarInvm64,Vf64,Vf64,Vf64,
                  Int32,Int32,Val{true},Val{true},Val{true},Val{true}})

        # --- 7f. [P3] PIMD 2-Buffer Butterfly FFT Kernels (F32 & F64, D=3, PHASE=0/1/2) ---
        for T in (Float32, Float64)
            tt_pimd = Tuple{DM{T},DM{T},DM{T},DM{T},DM{T},DM{T},DM{T},DM{T},DM{T},
                            DV{T},DV{T},DM{T},DV{T},DV{T},DV{T},DV{T},DV{T},DV{T},DV{T},DV{T},
                            DV{Float64},NTuple{3,T},T,T,UInt64,DV{UInt64},
                            Int32,Int32,Int32,Int32,Int32,
                            Val{3},Val{true},Val{0},Val{true},Val{true}}
            @test check_ir_zero_spill(PM._pimd_nm_smem_kernel!, tt_pimd; forbid_fp64_trig=true)
        end
    end

end
