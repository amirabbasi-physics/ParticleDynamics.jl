using Test
using Statistics
using ParticleDynamics
import CUDA

const DE = ParticleDynamics.DeviceEngine
const NL = ParticleDynamics.NeighborLists
const BF = ParticleDynamics.BondedForces

# Normal CDF Φ(z) using Abramowitz & Stegun 7.1.26 rational erf approximation (< 1.5e-7 error)
function _norm_cdf(z::Float64)
    x = abs(z) * 0.7071067811865475244
    t = 1.0 / (1.0 + 0.3275911 * x)
    poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    e = 1.0 - poly * exp(-x * x)
    return 0.5 * (1.0 + (z >= 0.0 ? e : -e))
end

@testset "W1 Runtime, Graph & Philox MUFU CPU Verification" begin
    @testset "Philox Float32 open01 bounds & 1M Box-Muller statistics" begin
        # Verify _open01(Float32, w) stays strictly inside [2^-24, 1 - 2^-24] (safe for ftz)
        u_min = DE._open01(Float32, UInt32(0))
        u_max = DE._open01(Float32, typemax(UInt32))
        @test u_min == Float32(2.0^-24)
        @test u_min >= 5.96f-8
        @test u_max == Float32(1.0 - 2.0^-24)
        @test 0.0f0 < u_min < u_max < 1.0f0
        @test DE._open01(Float32, UInt32(0x000001ff)) == u_min
        @test DE._open01(Float32, UInt32(0x00000200)) > u_min

        # 1,000,000 Float32 draws via philox_normals4
        N4 = 250_000
        N = 4 * N4
        zs = Vector{Float64}(undef, N)
        seed = UInt64(0x9E3779B97F4A7C15)
        step = UInt64(42)
        s1 = 0.0; s2 = 0.0; s3 = 0.0; s4 = 0.0
        c1 = 0; c2 = 0; c3 = 0
        max_ieee_err = 0.0
        @inbounds for i in 1:N4
            a, b, c, d = DE.philox_normals4(Float32, seed, step, Int32(i), UInt32(0))
            @assert isfinite(a) && isfinite(b) && isfinite(c) && isfinite(d)
            for (k, v) in enumerate((a, b, c, d))
                vf = Float64(v)
                zs[4 * (i - 1) + k] = vf
                s1 += vf
                v2 = vf * vf
                s2 += v2
                s3 += v2 * vf
                s4 += v2 * v2
                av = abs(vf)
                av <= 1.0 && (c1 += 1)
                av <= 2.0 && (c2 += 1)
                av <= 3.0 && (c3 += 1)
            end
            # Compare against IEEE Float32 reference on a subsample
            if i <= 10_000
                w0, w1, w2, w3 = DE._philox_words(seed, step, Int32(i), UInt32(0))
                u1 = DE._open01(Float32, w0); u2 = DE._open01(Float32, w1)
                r_ref = sqrt(-2.0f0 * log(u1))
                sp, cp = sincospi(2.0f0 * u2)
                max_ieee_err = max(max_ieee_err, abs(Float64(a) - Float64(r_ref * cp)),
                                                 abs(Float64(b) - Float64(r_ref * sp)))
            end
        end
        mu = s1 / N
        m2 = s2 / N - mu * mu
        m3 = s3 / N - 3 * mu * (s2 / N) + 2 * mu^3
        m4 = s4 / N - 4 * mu * (s3 / N) + 6 * mu^2 * (s2 / N) - 3 * mu^4
        skew = m3 / (m2^1.5)
        ex_kurt = m4 / (m2^2) - 3.0

        @test abs(mu) < 0.004
        @test abs(m2 - 1.0) < 0.006
        @test abs(skew) < 0.015
        @test abs(ex_kurt) < 0.025
        @test abs(c1 / N - 0.682689492) < 0.003
        @test abs(c2 / N - 0.954499736) < 0.002
        @test abs(c3 / N - 0.997300204) < 0.0005
        @test max_ieee_err < 1e-5

        # Kolmogorov-Smirnov max CDF discrepancy across all 1,000,000 samples
        sort!(zs)
        ks = 0.0
        invN = 1.0 / N
        @inbounds for idx in 1:N
            F = _norm_cdf(zs[idx])
            d1 = abs(idx * invN - F)
            d2 = abs((idx - 1) * invN - F)
            ks = max(ks, d1, d2)
        end
        @test ks < 0.0025

        # Simulated worst-case GPU MUFU perturbation (±2 ULP lg2.approx, ±2^-21 sin/cos.approx)
        N_sim = 200_000
        z_sim = Vector{Float64}(undef, N_sim)
        @inbounds for i in 1:(N_sim ÷ 2)
            w0, w1, _, _ = DE._philox_words(seed, step + UInt64(1), Int32(i), UInt32(0))
            u1 = DE._open01(Float32, w0); u2 = DE._open01(Float32, w1)
            lg = Float32(log2(u1))
            lg_p = nextfloat(lg, (w0 & 0x3 == 0 ? 2 : w0 & 0x3 == 1 ? -2 : 0))
            r = sqrt(max(0.0f0, DE._BM_NEG2_LN2_F32 * lg_p))
            t = DE._BM_TWO_PI_F32 * u2
            eps_sc = Float32(2.0^-21) * (isodd(w1) ? 1.0f0 : -1.0f0)
            z_sim[2 * i - 1] = Float64(r * (cos(t) + eps_sc))
            z_sim[2 * i] = Float64(r * (sin(t) - eps_sc))
        end
        @test all(isfinite, z_sim)
        @test abs(mean(z_sim)) < 0.008
        @test abs(var(z_sim) - 1.0) < 0.012
        sort!(z_sim)
        ks_sim = maximum(idx -> max(abs(idx / N_sim - _norm_cdf(z_sim[idx])),
                                    abs((idx - 1) / N_sim - _norm_cdf(z_sim[idx]))), 1:N_sim)
        @test ks_sim < 0.005

        # D = 1..4 consistency and exact Float64 IEEE preservation
        a4, b4, c4, d4 = DE.philox_normals4(Float32, seed, step, Int32(7), UInt32(3))
        @test DE.philox_normals(Float32, Val(1), seed, step, Int32(7), UInt32(3)) == (a4,)
        @test DE.philox_normals(Float32, Val(2), seed, step, Int32(7), UInt32(3)) == (a4, b4)
        @test DE.philox_normals(Float32, Val(3), seed, step, Int32(7), UInt32(3)) == (a4, b4, c4)
        @test DE.philox_normals(Float32, Val(4), seed, step, Int32(7), UInt32(3)) == (a4, b4, c4, d4)

        f64a, f64b = DE.philox_normals2(Float64, seed, step, Int32(7), UInt32(3))
        w0, w1, w2, w3 = DE._philox_words(seed, step, Int32(7), UInt32(3))
        u1d = DE._open01(Float64, w0, w1); u2d = DE._open01(Float64, w2, w3)
        rd = sqrt(-2.0 * log(u1d)); sd, cd = sincospi(2.0 * u2d)
        @test f64a === rd * cd
        @test f64b === rd * sd
    end

    @testset "Philox NVPTX LLVM IR emits MUFU for Float32 and IEEE for Float64" begin
        GCm = CUDA.CUDACore.GPUCompiler
        _k_f32(out, seed::UInt64, step::UInt64) = begin
            a, b, c, d = DE.philox_normals4(Float32, seed, step, Int32(1), UInt32(0))
            @inbounds out[1] = a + b + c + d
            nothing
        end
        _k_f64(out, seed::UInt64, step::UInt64) = begin
            a, b = DE.philox_normals2(Float64, seed, step, Int32(1), UInt32(0))
            @inbounds out[1] = a + b
            nothing
        end
        sm = CUDA.CUDACore.SMVersion(v"8.6")
        target = GCm.PTXCompilerTarget(cap=v"8.6")
        params = CUDA.CUDACore.CUDACompilerParams(; sm=sm, ptx=v"12.6")
        config = GCm.CompilerConfig(target, params; kernel=true, libraries=false)

        job32 = GCm.CompilerJob(GCm.methodinstance(typeof(_k_f32), Tuple{CUDA.CuDeviceVector{Float32,1},UInt64,UInt64}), config)
        ir32 = sprint(io -> GCm.code_llvm(io, job32; raw=false, debuginfo=:none))
        @test occursin("llvm.nvvm.lg2.approx.ftz.f", ir32)
        @test occursin("llvm.nvvm.cos.approx.ftz.f", ir32)
        @test occursin("llvm.nvvm.sin.approx.ftz.f", ir32)
        @test !occursin("__nv_logf", ir32)
        @test !occursin("__nv_sincospif", ir32)

        job64 = GCm.CompilerJob(GCm.methodinstance(typeof(_k_f64), Tuple{CUDA.CuDeviceVector{Float64,1},UInt64,UInt64}), config)
        ir64 = sprint(io -> GCm.code_llvm(io, job64; raw=false, debuginfo=:none))
        @test occursin("__nv_log", ir64)
        @test occursin("__nv_sincospi", ir64)
        @test !occursin("llvm.nvvm.lg2.approx.ftz", ir64)
    end

    @testset "Graph dependency deduplication & capture capability flags" begin
        H = NL.ConditionalCUDA.CUgraphNode
        h1 = H(UInt(0x1001))
        h2 = H(UInt(0x1002))
        h3 = H(UInt(0x1003))
        @test isempty(NL._dedup_nodes(H[]))
        @test NL._dedup_nodes(H[h1]) == H[h1]
        @test NL._dedup_nodes(H[h1, h2, h1, h3, h2]) == H[h1, h2, h3]
        @test NL._merge_nodes(H[h1, h2], nothing, h2, H[h3, h1]) == H[h1, h2, h3]
        @test NL._HAS_CAPTURE_INTO isa Bool
        @test NL._CAPTURE_USES_STREAM isa Bool
        @test NL._CAPTURE_USES_MODE isa Bool
    end

    @testset "Batch MeshTune, schedule helpers & FENE detection" begin
        mt = DE.MeshTune(nothing)
        # Preserve original fields accessed by GPU tests
        @test mt.alt === nothing
        @test mt.n == 0
        @test isempty(mt.samples)
        @test mt.decided == false
        @test mt.high == false
        @test mt.bn == 0 && mt.bsig === nothing && isempty(mt.bsamples) && isempty(mt.bcache) && mt.brepeat == false
        DE._clear_batch_tune!(mt)
        @test mt.bn == 0

        # Batch signature & eligibility
        k_nvt = DE._plain_schedule_kinds(0, 20, 20, 5, true)
        @test DE._batch_tune_sig(k_nvt) == (20, 1, 3)
        @test DE._batch_tune_eligible((:list_cycle, 0, 20, 5, true)) == true
        @test DE._batch_tune_eligible((:npt_mc_cycle, 25, 5, 20, 5, true)) == true
        @test DE._batch_tune_eligible((:npt_cr_cycle, 25, 5, 20, 5, true)) == true
        @test DE._batch_tune_eligible((:fast_only, 4)) == false
        @test DE._batch_tune_eligible((:prune_cycle, :prune, 5)) == false
        @test DE._batch_key_repeating((:list_cycle, 1, 20, 20, 5, true)) == true
        @test DE._batch_key_repeating((:npt_mc_cycle, 20, 20, 0, 20, 5, true)) == true
        @test DE._batch_key_repeating((:npt_mc_cycle, 25, 25, 5, 20, 5, true)) == false

        # All 16 batch step kinds decode cleanly
        @test DE._batch_kind_schedule(:fast) == (true, :none)
        @test DE._batch_kind_schedule(:mc_fast) == (true, :none)
        @test DE._batch_kind_schedule(:virial_fast) == (true, :none)
        @test DE._batch_kind_schedule(:event_fast) == (true, :none)
        @test DE._batch_kind_schedule(:prune) == (false, :prune)
        @test DE._batch_kind_schedule(:mc_prune) == (false, :prune)
        @test DE._batch_kind_schedule(:virial_prune) == (false, :prune)
        @test DE._batch_kind_schedule(:event_prune) == (false, :prune)
        @test DE._batch_kind_schedule(:build) == (false, :build)
        @test DE._batch_kind_schedule(:mc_build) == (false, :build)
        @test DE._batch_kind_schedule(:virial_build) == (false, :build)
        @test DE._batch_kind_schedule(:event_build) == (false, :build)
        @test DE._batch_kind_schedule(:plain) == (false, :none)
        @test DE._batch_kind_schedule(:mc_step) == (false, :none)
        @test DE._batch_kind_schedule(:virial) == (false, :none)
        @test DE._batch_kind_schedule(:event) == (false, :none)

        # FENE-only error detection for adv overlap
        struct _DummyFeature <: DE.EngineFeature end
        @test DE._bonded_has_fene(_DummyFeature()) == false
        f_harm = DE.BondedTermsFeature((families=[(kind=BF.HarmonicBondKind(),), (kind=BF.HarmonicAngleKind(),)],),
                                       true, nothing, nothing, nothing)
        f_fene = DE.BondedTermsFeature((families=[(kind=BF.HarmonicBondKind(),), (kind=BF.FENEBondKind(),)],),
                                       true, nothing, nothing, nothing)
        @test DE._bonded_has_fene(f_harm) == false
        @test DE._bonded_has_fene(f_fene) == true

        # DualSpread part=:clear auto-detection hook
        @test DE._DUAL_MESH_HAS_PART isa Bool
    end
end
