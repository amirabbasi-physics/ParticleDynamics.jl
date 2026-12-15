using Test
using Random
using CUDA
using ParticleDynamics
using ParticleDynamics.ClusterPairs:
    Fixed32ForceMatrix, Fixed64ForceMatrix, accum_slot_force!, accum_atom_force!,
    LinearR2Warp, SqrtRWarp, InvR2Warp, LogR2Warp,
    SplitCubicTableF32, fit_split_cubic_f32,
    WarpedCubicTableF32, fit_warped_cubic_f32,
    TypePairCubicTableF32, fit_type_pair_cubic_f32,
    MultiChannelCubicTableF32, fit_multichannel_cubic_f32,
    eval_cubic_table, eval_cubic_table_energy, eval_cubic_table_fe, eval_cubic_table_val_deriv,
    eval_multichannel_cubic, eval_multichannel_cubic_dr,
    BuiltinLJFunctor, coulomb_reaction_field, lj_cluster_switch

const PD = ParticleDynamics
const CP = PD.ClusterPairs
const DEF = PD.Definitions

const _CC = CUDA.CUDACore
const _GC = _CC.GPUCompiler
struct _V15PairsPTXParams <: _GC.AbstractCompilerParams end
_GC.runtime_module(::_GC.CompilerJob{<:Any,_V15PairsPTXParams}) = _CC
_GC.method_table(::_GC.CompilerJob{<:Any,_V15PairsPTXParams}) = _CC.method_table

function _compile_cuda_llvm(@nospecialize(f), @nospecialize(tt); cap=v"8.6", maxregs::Int=64, validate::Bool=true)
    target = _GC.PTXCompilerTarget(; cap=cap, ptx=v"8.0", maxregs=maxregs)
    src = _GC.methodinstance(typeof(f), tt)
    if validate
        cfg_v = _GC.CompilerConfig(target, _V15PairsPTXParams(); kernel=true, libraries=false, validate=true)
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
    cfg = _GC.CompilerConfig(target, _V15PairsPTXParams(); kernel=true, libraries=false, validate=false)
    return _GC.JuliaContext() do _
        ir, _ = _GC.compile(:llvm, _GC.CompilerJob(src, cfg))
        string(ir)
    end
end

function _assert_clean_cuda_ir(ir::String, label::String; allow_div_check::Bool=false)
    @test !occursin("alloca [", ir)
    @test !occursin("jl_f_throw", ir)
    @test !occursin("gpu_gc_pool_alloc", ir)
    @test !occursin("ijl_apply_generic", ir)
    if !allow_div_check && Base.JLOptions().check_bounds != 1
        @test !occursin("gpu_report_exception", ir)
        @test !occursin("gpu_signal_exception", ir)
    end
    return nothing
end

function _ref_lj_switch_f64(r::Float64, c6::Float64, c12::Float64, rsw::Float64, rc::Float64, mode::Int)
    ir2 = 1.0 / (r * r); ir6 = ir2^3
    flj = (12.0 * c12 * ir6 - 6.0 * c6) * (ir6 * ir2)
    u0 = (c12 * ir6 - c6) * ir6
    if mode == 0
        irc6 = 1.0 / rc^6
        return flj, u0 - (c12 * irc6 - c6) * irc6
    elseif mode == 2
        r <= rsw && return flj, u0
        r >= rc && return 0.0, 0.0
        x = (r - rsw) / (rc - rsw)
        sw = 1.0 + x^3 * (-10.0 + x * (15.0 - 6.0 * x))
        dsw = (-30.0 * x^2 * (1.0 - x)^2) / (rc - rsw)
        return sw * flj - (dsw / r) * u0, sw * u0
    else
        ljsw = lj_cluster_switch(Float64, rsw, rc, :force_switch)
        u_sh = c12 * (ir6 * ir6 - ljsw.C12) - c6 * (ir6 - ljsw.C6)
        r <= rsw && return flj, u_sh
        r >= rc && return 0.0, 0.0
        xs = r - rsw; xs2 = xs * xs; xs3 = xs2 * xs; xs4 = xs2 * xs2
        df = 12.0 * c12 * (ljsw.A12 * xs2 + ljsw.B12 * xs3) - 6.0 * c6 * (ljsw.A6 * xs2 + ljsw.B6 * xs3)
        du = 12.0 * c12 * (ljsw.A12 * xs3 / 3.0 + ljsw.B12 * xs4 / 4.0) -
              6.0 * c6 * (ljsw.A6 * xs3 / 3.0 + ljsw.B6 * xs4 / 4.0)
        return flj - df / r, u_sh + du
    end
end

# Minimal custom AbstractClusterPairFunctor for GPUCompiler LLVM IR checks
struct _V15TestPairFunctor <: CP.AbstractClusterPairFunctor end
@inline function CP.cluster_pair_eval(::_V15TestPairFunctor, data, step_data, ci::Int32, cj::Int32,
                                      r2::Float32, rinv::Float32, ::Val{DO_E}) where {DO_E}
    idx = (ci - Int32(1)) * data.ntypes + cj
    c6, c12, _, esh = @inbounds data.ljp[idx]
    ir2 = rinv * rinv; ir6 = ir2 * ir2 * ir2
    f = muladd(12.0f0 * c12, ir6, -6.0f0 * c6) * (ir6 * ir2)
    u = DO_E ? (muladd(c12, ir6, -c6) * ir6 - esh) : 0.0f0
    return f, u
end

# Synthetic GPU kernel exercising `WarpedCubicTableF32{LogR2Warp}` + `SplitCubicTableF32` for LLVM IR verification
function _v15_test_warp_tab_kernel!(out, wtab, stab, r2s)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    @inbounds if i <= length(r2s)
        r2 = r2s[i]
        out[i] = eval_cubic_table(wtab, r2) + eval_cubic_table(stab, r2)
    end
    return
end

@testset "v1.5 Direct-Space: Fixed32ForceMatrix, 1-Pass Prune, EdgeList, Custom Split, Tables & MC (CPU + LLVM IR)" begin

    @testset "1. Universal Fixed32ForceMatrix & Fixed64ForceMatrix (Scale, Determinism, 2-Tier Overflow & NaN)" begin
        # 1a. Unit-invariant power-of-2 scale across bio, real, LJ, and SI force scales
        for f_char in (1000.0, 250.0, 24.0, 1e-9, 1e6)
            sc, isc = CP._compute_fixed32_scale(f_char)
            @test sc > 0.0f0 && isfinite(sc)
            @test ispow2(Float64(sc))
            @test Float64(sc) * isc == 1.0
            @test isc <= 5.0e-7 * f_char
            @test (Float64(CP.FIXED32_SINGLE_LIMIT) * isc) >= 4.0 * f_char
        end
        sc_bio, isc_bio = CP._compute_fixed32_scale((table=[(2.6173456f-3, 2.634129f-6, 0.81f0, 0.0f0)],),
                                                    coulomb_reaction_field(138.935458f0, 0.90f0; eps_rf=Inf, T=Float32))
        @test sc_bio > 0.0f0 && ispow2(Float64(sc_bio)) && Float64(sc_bio) * isc_bio == 1.0
        sc_lj, isc_lj = CP._compute_fixed32_scale((sigma=[1.0], epsilon=[1.0]), nothing)
        @test sc_lj > 0.0f0 && ispow2(Float64(sc_lj)) && Float64(sc_lj) * isc_lj == 1.0

        # 1b. Accumulator auto-selection policy: :auto -> :fixed64 (empirically certified for 0 overflow & 10 ps NVE),
        # while explicit :fixed32 remains supported as opt-in.
        @test CP._select_accum_mode(:auto, 1e-4) === :fixed64
        @test CP._select_accum_mode(:auto, 1e-5) === :fixed64
        @test CP._select_accum_mode(:auto, 1e-6) === :fixed64
        @test CP._select_accum_mode(:fixed32, 1e-6) === :fixed32
        @test CP._select_accum_mode(:fixed64, 1e-4) === :fixed64
        @test CP._select_accum_mode(:float32, 1e-4) === :float32

        # 1c. SoA layout, AbstractMatrix interface, accum_slot_force! & accum_atom_force!
        nslot = 16
        counts = zeros(Int32, CP.CL_COUNT_LEN)
        sc, isc = CP._compute_fixed32_scale(1000.0)
        fc32 = Fixed32ForceMatrix(zeros(Int32, nslot, 3), counts, sc, isc)
        fc64 = Fixed64ForceMatrix(zeros(Int64, nslot, 3), counts, CP.FIXED64_SCALE, Float64(CP.FIXED64_INV_SCALE))
        @test fc32 isa AbstractMatrix{Int32}
        @test fc64 isa AbstractMatrix{Int64}
        @test size(fc32) == (nslot, 3) && size(fc32, 1) == nslot && size(fc32, 2) == 3
        @test Base.IndexStyle(typeof(fc32)) === IndexLinear()

        slot_of = Int32[3, 0, 7, 11] # 0-based atom -> slot map
        accum_slot_force!(fc32, 4, 12.5f0, -3.25f0, 0.75f0)
        accum_atom_force!(fc32, slot_of, 1, -2.5f0, 1.25f0, 0.25f0) # atom 1 -> slot 4
        fx, fy, fz, ovf = CP._read_fc_slot(fc32, 4, Float64)
        @test !ovf
        @test isapprox(fx, 10.0; atol=1e-3)
        @test isapprox(fy, -2.0; atol=1e-3)
        @test isapprox(fz, 1.0; atol=1e-3)
        @test counts[CP.CL_ERR] == Int32(0)

        # Also verify accum_slot_force! on Fixed64ForceMatrix and plain Matrix{Float32/Float64/Int32/Int64}
        accum_atom_force!(fc64, slot_of, 2, 1.5f0, -2.5f0, 3.25f0) # atom 2 -> slot 1
        fx64, fy64, fz64, ovf64 = CP._read_fc_slot(fc64, 1, Float64)
        @test !ovf64 && isapprox(fx64, 1.5; atol=1e-7) && isapprox(fy64, -2.5; atol=1e-7) && isapprox(fz64, 3.25; atol=1e-7)
        for M in (zeros(Float32, 4, 3), zeros(Float64, 4, 3), zeros(Int32, 4, 3), zeros(Int64, 4, 3))
            accum_slot_force!(M, 2, 1.25, -0.5, 2.0)
            rx, ry, rz, rov = CP._read_fc_slot(M, 2, Float64)
            @test !rov && isapprox(rx, 1.25; atol=1e-3) && isapprox(ry, -0.5; atol=1e-3) && isapprox(rz, 2.0; atol=1e-3)
        end

        # 1d. Bitwise permutation invariance (determinism)
        rng = MersenneTwister(202615)
        contribs = [(Float32(randn(rng) * 50.0), Float32(randn(rng) * 50.0), Float32(randn(rng) * 50.0)) for _ in 1:200]
        ref_mat = zeros(Int32, 4, 3)
        fc_ref = Fixed32ForceMatrix(ref_mat, zeros(Int32, CP.CL_COUNT_LEN), sc, isc)
        for (a, b, c) in contribs
            accum_slot_force!(fc_ref, 2, a, b, c)
        end
        for trial in 1:5
            p_mat = zeros(Int32, 4, 3)
            fc_p = Fixed32ForceMatrix(p_mat, zeros(Int32, CP.CL_COUNT_LEN), sc, isc)
            for idx in randperm(rng, length(contribs))
                a, b, c = contribs[idx]
                accum_slot_force!(fc_p, 2, a, b, c)
            end
            @test Array(fc_p) == Array(fc_ref)
        end

        # 1e. Stage-1 single-contribution overflow (`|f * scale| > 2^26`) -> CL_ERR_FIXED32_OVERFLOW = 8
        c_t1 = zeros(Int32, CP.CL_COUNT_LEN)
        fc_t1 = Fixed32ForceMatrix(zeros(Int32, 4, 3), c_t1, 8192.0f0, ldexp(1.0, -13))
        big_f = Float32(CP.FIXED32_SINGLE_LIMIT / 8192.0f0) * 1.5f0 # 1.5x over Stage-1 limit, still well below 2^31 wrap
        accum_slot_force!(fc_t1, 1, big_f, 0.0f0, 0.0f0)
        @test c_t1[CP.CL_ERR] == CP.CL_ERR_FIXED32_OVERFLOW == Int32(8)
        @test CP._fixed32_stage1_error(fc_t1)
        @test CP._fixed_abort_error(fc_t1)

        # 1f. NaN/Inf clash safety: NaN-sticky `_fmax_nan_abs_f32` & priority overwrite -> CL_ERR_FIXED64_NONFINITE = 5
        @test isnan(CP._fmax_nan_abs_f32(10.0f0, NaN32))
        @test isnan(CP._fmax_nan_abs_f32(NaN32, 10.0f0))
        @test isinf(CP._fmax_nan_abs_f32(10.0f0, -Inf32))
        @test CP._fmax_nan_abs_f32(3.0f0, -7.0f0) == 7.0f0
        accum_slot_force!(fc_t1, 1, NaN32, 0.0f0, 0.0f0)
        @test c_t1[CP.CL_ERR] == CP.CL_ERR_FIXED64_NONFINITE == Int32(5)
        @test CP._fixed_abort_error(fc_t1)

        # 1g. Stage-2 cumulative overflow (`|sum| >= 2^29`, UB-free bitmask check) & step k -> k+1 promote (`9 -> 8`)
        lim29 = Int32(1) << 29
        @test !CP._check_fc_i32_sum_overflow(Int32(0))
        @test !CP._check_fc_i32_sum_overflow(lim29 - Int32(1))
        @test CP._check_fc_i32_sum_overflow(lim29)
        @test !CP._check_fc_i32_sum_overflow(-lim29)
        @test CP._check_fc_i32_sum_overflow(-lim29 - Int32(1))
        @test CP._check_fc_i32_sum_overflow(typemax(Int32))
        @test CP._check_fc_i32_sum_overflow(typemin(Int32))
        @test CP._check_fc_i32_sum_overflow(Int32(0), lim29, Int32(0))
        @test !CP._check_fc_i32_sum_overflow(Int32(100), Int32(-100), lim29 - Int32(1))

        c_t2 = zeros(Int32, CP.CL_COUNT_LEN)
        fc_t2 = Fixed32ForceMatrix(zeros(Int32, 4, 3), c_t2, 8192.0f0, ldexp(1.0, -13))
        fc_t2[2, 3] = lim29 + Int32(123)
        _, _, fz_t2, ovf_t2 = CP._read_fc_slot(fc_t2, 2, Float64)
        @test ovf_t2
        @test isapprox(fz_t2, Float64(lim29 + 123) * ldexp(1.0, -13); rtol=1e-12)
        CP._latch_fixed32_promote!(fc_t2)
        @test c_t2[CP.CL_ERR] == CP.CL_ERR_FIXED32_PROMOTE == Int32(9)
        @test !CP._list_invalid(c_t2)                 # step k finishes exact!
        @test CP._list_invalid_or_promote!(c_t2)      # start of step k+1 aborts & promotes 9 -> 8
        @test c_t2[CP.CL_ERR] == CP.CL_ERR_FIXED32_OVERFLOW == Int32(8)
    end

    @testset "2. 1-Pass Fused Prune: _RangedSlice, AABB Instant-Accept & Undirected Exclusions (M -> M/2)" begin
        # 2a. `_RangedSlice` parity with CSR `sciw` even under arbitrary non-monotonic ranged offsets
        off = Int32[40, 0, 12, 100]
        len = Int32[7, 12, 0, 19]
        rs = CP._RangedSlice(off, len)
        for s in 1:4
            e0, eb = CP._sci_range(rs, Int32(s))
            @test e0 == off[s] && eb == off[s] + len[s]
        end
        sciw = Int32[0, 5, 11, 11, 20]
        for s in 1:4
            e0, eb = CP._sci_range(sciw, Int32(s))
            @test e0 == sciw[s] && eb == sciw[s + 1]
        end

        # 2b. AABB instant-accept (`max_d2 < rp2_acc`): ZERO false accepts across 5,000 random cluster pairs
        rng = MersenneTwister(202616)
        rp = 1.05f0; rp2 = rp * rp
        rp2_acc = muladd(-2.0f-4, rp2, rp2) - 1.0f-5
        n_accepted = 0; false_accepts = 0
        for _ in 1:5000
            ci = ntuple(_ -> (Float32(randn(rng) * 0.08), Float32(randn(rng) * 0.08), Float32(randn(rng) * 0.08)), 8)
            shift = (Float32(randn(rng) * 0.45), Float32(randn(rng) * 0.45), Float32(randn(rng) * 0.45))
            cj = ntuple(_ -> (shift[1] + Float32(randn(rng) * 0.07), shift[2] + Float32(randn(rng) * 0.07), shift[3] + Float32(randn(rng) * 0.07)), 4)
            ilo = (minimum(p[1] for p in ci), minimum(p[2] for p in ci), minimum(p[3] for p in ci))
            ihi = (maximum(p[1] for p in ci), maximum(p[2] for p in ci), maximum(p[3] for p in ci))
            jlo = (minimum(p[1] for p in cj), minimum(p[2] for p in cj), minimum(p[3] for p in cj))
            jhi = (maximum(p[1] for p in cj), maximum(p[2] for p in cj), maximum(p[3] for p in cj))
            mx = max(ihi[1] - jlo[1], jhi[1] - ilo[1])
            my = max(ihi[2] - jlo[2], jhi[2] - ilo[2])
            mz = max(ihi[3] - jlo[3], jhi[3] - ilo[3])
            max_d2 = muladd(mx, mx, muladd(my, my, mz * mz))
            if max_d2 < rp2_acc
                n_accepted += 1
                all_in = all(pi -> all(pj -> (pi[1]-pj[1])^2 + (pi[2]-pj[2])^2 + (pi[3]-pj[3])^2 < rp2, cj), ci)
                all_in || (false_accepts += 1)
            end
        end
        @test n_accepted > 100
        @test false_accepts == 0

        # 2c. Undirected flat exclusions (`build_undirected_exclusions_cpu`): exact M -> M/2 deduplication
        N = 40
        raw_pairs = Tuple{Int32,Int32,Float32,Float32}[]
        seen = Set{Tuple{Int32,Int32}}()
        for _ in 1:60
            a = Int32(rand(rng, 1:N)); b = Int32(rand(rng, 1:N))
            a == b && continue
            k = a < b ? (a, b) : (b, a)
            k in seen && continue
            push!(seen, k)
            push!(raw_pairs, (k[1], k[2], Float32(rand(rng)), Float32(rand(rng))))
        end
        # Build symmetric CSR
        deg = zeros(Int32, N)
        for (u, v, _, _) in raw_pairs; deg[u] += 1; deg[v] += 1; end
        exo = Vector{Int32}(undef, N + 1); exo[1] = 1
        for i in 1:N; exo[i + 1] = exo[i] + deg[i]; end
        cur = copy(exo[1:N])
        M = Int(exo[end] - 1)
        exj = Vector{Int32}(undef, M); exs = Vector{Float32}(undef, M); exlj = Vector{Float32}(undef, M)
        for (u, v, s, l) in raw_pairs
            exj[cur[u]] = v; exs[cur[u]] = s; exlj[cur[u]] = l; cur[u] += 1
            exj[cur[v]] = u; exs[cur[v]] = s; exlj[cur[v]] = l; cur[v] += 1
        end
        eu, ev, es, elj = CP.build_undirected_exclusions_cpu(exo, exj, exs, exlj)
        @test length(eu) == length(raw_pairs) == M ÷ 2
        @test all(i -> eu[i] < ev[i], eachindex(eu))
        got_map = Dict((eu[i], ev[i]) => (es[i], elj[i]) for i in eachindex(eu))
        for (u, v, s, l) in raw_pairs
            @test got_map[(u, v)] == (s, l)
        end
        eu2, ev2, es2, elj2 = CP.build_undirected_exclusions_cpu(exo, exj, exs, nothing)
        @test isempty(elj2) && eu2 == eu && ev2 == ev && es2 == es
    end

    @testset "3. ClusterEdgeList Warp-Aggregated Ballot Claiming Oracle (C_8 & Dual-Octant C_4)" begin
        rng = MersenneTwister(202617)
        for _ in 1:500
            ballot = rand(rng, UInt32)
            # C_8: ti = lane & 7 (4 lanes per ui), tj_loc = lane >> 3 (8 lanes per uj)
            row_seen = [Int[] for _ in 1:8]
            col_seen = [Int[] for _ in 1:4]
            for lane in 0:31
                hit = ((ballot >> lane) & UInt32(1)) != UInt32(0)
                hit || continue
                ti = lane & 7; tj_loc = lane >> 3
                r_mask = ballot & (UInt32(0x01010101) << ti)
                r_rank = count_ones(r_mask & ((UInt32(1) << lane) - UInt32(1)))
                push!(row_seen[ti + 1], r_rank)
                @test count_ones(r_mask) >= 1 && trailing_zeros(r_mask) in (ti, ti + 8, ti + 16, ti + 24)
                c_mask = ballot & (UInt32(0x000000ff) << (tj_loc << 3))
                c_rank = count_ones(c_mask & ((UInt32(1) << lane) - UInt32(1)))
                push!(col_seen[tj_loc + 1], c_rank)
                @test trailing_zeros(c_mask) in (8 * tj_loc):(8 * tj_loc + 7)
            end
            for g in 1:8; @test row_seen[g] == collect(0:(length(row_seen[g]) - 1)); end
            for g in 1:4; @test col_seen[g] == collect(0:(length(col_seen[g]) - 1)); end

            # C_4 dual-octant: ihalf = lane >> 4, ti = lane & 3, tj = (lane >> 2) & 3
            c4_row_seen = [Int[] for _ in 1:8] # 2 halves x 4 ti
            c4_col_seen = [Int[] for _ in 1:4] # 4 tj shared across BOTH halves!
            for lane in 0:31
                hit = ((ballot >> lane) & UInt32(1)) != UInt32(0)
                hit || continue
                ihalf = lane >> 4; ti = lane & 3; tj = (lane >> 2) & 3
                r_mask = ballot & ((UInt32(0x00001111) << (ihalf << 4)) << ti)
                r_rank = count_ones(r_mask & ((UInt32(1) << lane) - UInt32(1)))
                push!(c4_row_seen[ihalf * 4 + ti + 1], r_rank)
                c_mask = ballot & (UInt32(0x000f000f) << (tj << 2))
                c_rank = count_ones(c_mask & ((UInt32(1) << lane) - UInt32(1)))
                push!(c4_col_seen[tj + 1], c_rank)
            end
            for g in 1:8; @test c4_row_seen[g] == collect(0:(length(c4_row_seen[g]) - 1)); end
            for g in 1:4; @test c4_col_seen[g] == collect(0:(length(c4_col_seen[g]) - 1)); end
        end
    end

    @testset "4. PairTableNonUniform: Single-SFU Warps, Log2 Warp, Force-Only Eval & Branchless SplitTable" begin
        # 4a. Fused `_warp_fwd_dw_dr2` & `_warp_fwd_dw_dr` parity vs Float64 oracle
        for wp in (LinearR2Warp(), SqrtRWarp(), InvR2Warp(0.05f0), LogR2Warp(0.05f0))
            for r2 in Float32[0.12f0, 0.25f0, 0.64f0, 1.44f0, 2.25f0]
                rinv = inv(sqrt(r2))
                w2, dw2 = CP._warp_fwd_dw_dr2(wp, r2)
                w3, dw3 = CP._warp_fwd_dw_dr2(wp, r2, rinv)
                wr, dwr = CP._warp_fwd_dw_dr(wp, r2, rinv)
                w_ref = CP._warp_fwd64(wp, Float64(r2))
                dw_ref = CP._warp_dw_ds64(wp, Float64(r2))
                @test isapprox(Float64(w2), w_ref; rtol=1e-6, atol=1e-6)
                @test isapprox(Float64(w3), w_ref; rtol=1e-6, atol=1e-6)
                @test isapprox(Float64(wr), w_ref; rtol=1e-6, atol=1e-6)
                @test isapprox(Float64(dw2), dw_ref; rtol=1e-6, atol=1e-6)
                @test isapprox(Float64(dw3), dw_ref; rtol=1e-6, atol=1e-6)
                @test isapprox(Float64(dwr), 2.0 * sqrt(Float64(r2)) * dw_ref; rtol=1e-6, atol=1e-6)
            end
        end

        # 4b. Dedicated force-only `eval_cubic_table` vs `eval_cubic_table_fe` + Float64 Morse accuracy
        U_morse(s) = (r = sqrt(s); t = exp(-4.5 * (r - 0.35)); 2.5 * (t^2 - 2.0 * t))
        f_morse(s) = (r = sqrt(s); t = exp(-4.5 * (r - 0.35)); 22.5 * (t^2 - t) / r)
        errs_by_warp = Dict{Any,Float64}()
        for (wp, tol_w) in ((LinearR2Warp(), 1e-2), (SqrtRWarp(), 1e-3), (InvR2Warp(0.05f0), 2e-4), (LogR2Warp(0.05f0), 2e-4))
            wt = fit_warped_cubic_f32(U_morse, wp, 0.04, 1.44; nbins=64, f_fn=f_morse)
            max_ferr = 0.0
            for r2 in range(0.05f0, 1.40f0; length=120)
                rinv = inv(sqrt(r2))
                f_only = eval_cubic_table(wt, r2)
                f_only3 = eval_cubic_table(wt, r2, rinv)
                f_fe, _ = eval_cubic_table_fe(wt, r2)
                @test f_only == f_fe
                @test isapprox(f_only3, f_fe; rtol=1e-6, atol=1e-6)
                f_ref = f_morse(Float64(r2))
                max_ferr = max(max_ferr, abs(Float64(f_only) - f_ref) / max(abs(f_ref), 1.0))
            end
            errs_by_warp[typeof(wp)] = max_ferr
            @test max_ferr < tol_w
        end
        @test errs_by_warp[LogR2Warp] < 0.05 * errs_by_warp[LinearR2Warp]
        @test errs_by_warp[InvR2Warp] < 0.05 * errs_by_warp[LinearR2Warp]

        # 4c. TypePairCubicTableF32 force-only `eval_cubic_table` exactness
        U_tp(a, b, s) = (a + b) * U_morse(s)
        f_tp(a, b, s) = (a + b) * f_morse(s)
        tp = fit_type_pair_cubic_f32(U_tp, 3, LogR2Warp(0.05f0), 0.04, 1.44; nbins=64, f_pair=f_tp)
        for r2 in Float32[0.08f0, 0.25f0, 0.72f0, 1.30f0]
            rinv = inv(sqrt(r2))
            @test eval_cubic_table(tp, 1, 3, r2) == eval_cubic_table_fe(tp, 1, 3, r2)[1]
            @test eval_cubic_table(tp, 2, 3, r2, rinv) == eval_cubic_table_fe(tp, 2, 3, r2, rinv)[1]
            @test isapprox(Float64(eval_cubic_table(tp, 2, 3, r2)), f_tp(2, 3, Float64(r2)); rtol=2e-4, atol=1e-4)
        end

        # 4d. Branchless SplitCubicTableF32 across inner core, exact `r2_split`, and outer tail
        st = fit_split_cubic_f32(f_morse, 0.04, 0.25, 1.44; n_inner=32, n_outer=32, pe_rc2=U_morse(1.44))
        for r2 in Float32[0.05f0, 0.2499f0, 0.25f0, 0.2501f0, 0.90f0, 1.40f0]
            f_v, e_v = eval_cubic_table_fe(st, r2)
            @test f_v == eval_cubic_table(st, r2)
            @test e_v == eval_cubic_table_energy(st, r2)
            @test isapprox(Float64(f_v), f_morse(Float64(r2)); rtol=5e-4, atol=1e-4)
            @test isapprox(Float64(e_v), U_morse(Float64(r2)); rtol=5e-4, atol=1e-4)
        end

        # 4e. MultiChannelCubicTableF32 with Log2Warp & InvR2Warp
        fns = (s -> exp(-2.0 * s), s -> exp(-0.5 * s) * cos(sqrt(s)))
        mc = fit_multichannel_cubic_f32(fns, LogR2Warp(0.05f0), 0.04, 1.44; nbins=64)
        vals, dvals = eval_multichannel_cubic(mc, 0.36f0)
        vals_dr, dvals_dr = eval_multichannel_cubic_dr(mc, 0.36f0, inv(0.6f0))
        @test isapprox(Float64(vals[1]), fns[1](0.36); atol=1e-5)
        @test isapprox(Float64(dvals[1]), -2.0 * exp(-0.72); atol=2e-4)
        @test isapprox(Float64(dvals_dr[1]), 2.0 * 0.6 * Float64(dvals[1]); rtol=1e-5)
    end

    @testset "5. PairKernelsF32MC: VDWMOD ∈ {0,1,2} & !SAME_RC Exact Energy/Force Parity" begin
        c6 = 2.6173456f-3; c12 = 2.634129f-6 # TIP3P-O LJ in kJ/(mol·nm^6, nm^12)
        p6 = 6.0f0 * c6; p12 = 12.0f0 * c12
        rsw = 0.80f0; rc_lj = 0.90f0; rc_lj2 = rc_lj * rc_lj; irc6 = inv(rc_lj2^3)
        esh0 = muladd(c12, irc6, -c6) * irc6

        for (mode, sym) in ((0, :none), (1, :force_switch), (2, :potential_switch))
            ljsw = mode == 0 ? CP.no_lj_switch(Float32) : lj_cluster_switch(Float32, rsw, rc_lj, sym)
            max_ferr = 0.0; max_eerr = 0.0
            test_rs = vcat(collect(range(0.30, 0.799; length=40)),
                           [Float64(prevfloat(prevfloat(rsw))), Float64(rsw), Float64(nextfloat(rsw))],
                           collect(range(0.801, 0.899; length=40)))
            for r in test_rs
                r2 = Float32(r * r); rinv = inv(sqrt(r2)); ir2 = rinv * rinv; ir6 = ir2^3
                e_only = CP._f32_mc_lj_en(r2, rinv, ir6, c6, c12, esh0, ljsw)
                f_fe, e_fe = CP._f32_mc_lj_fe(r2, rinv, ir2, ir6, p6, p12, c6, c12, esh0, ljsw)
                @test isapprox(e_only, e_fe; rtol=1e-6, atol=1e-7)
                f_ref, e_ref = _ref_lj_switch_f64(Float64(sqrt(Float64(r2))), Float64(c6), Float64(c12), Float64(rsw), Float64(rc_lj), mode)
                max_ferr = max(max_ferr, abs(Float64(f_fe) - f_ref) / max(abs(f_ref), 1.0))
                max_eerr = max(max_eerr, abs(Float64(e_fe) - e_ref) / max(abs(e_ref), 1e-2))
            end
            @test max_ferr < 2e-5
            @test max_eerr < 2e-5
        end

        # Dual-cutoff `!SAME_RC`: r_coul = 0.60 nm, r_lj = 0.90 nm, VDWMOD = 2 (OpenMM switch)
        coul = coulomb_reaction_field(138.935458f0, 0.60f0; eps_rf=Inf, T=Float32)
        disp = CP.no_dispersion(Float32)
        sw2 = lj_cluster_switch(Float32, 0.80f0, 0.90f0, :potential_switch)
        qi_c = coul.C * 0.417f0; qj = -0.834f0
        for (r, excl) in ((0.40, false), (0.40, true), (0.70, false), (0.85, false), (0.85, true))
            r2 = Float32(r * r)
            e_s = CP._f32_mc_eval_slow_en(r2, qi_c, qj, excl, Int32(0), Int32(1), 0.0f0,
                                          c6, c12, 0.0f0, irc6, coul.rc2, rc_lj2,
                                          nothing, nothing, coul, disp, sw2,
                                          Val(CP.LJ_UNIFORM), Val(true), Val(false), Val(false),
                                          Val(true), Val(false), Val(false))
            f_s, e_fe = CP._f32_mc_eval_slow_fe(r2, qi_c, qj, excl, Int32(0), Int32(1), 0.0f0,
                                               p6, p12, c6, c12, 0.0f0, irc6, coul.rc2, rc_lj2,
                                               nothing, nothing, coul, disp, sw2,
                                               Val(CP.LJ_UNIFORM), Val(true), Val(false), Val(false),
                                               Val(true), Val(false), Val(false))
            @test isapprox(e_s, e_fe; rtol=1e-6, atol=1e-7)
            # Between r_c=0.60 and r_lj=0.90, Coulomb is strictly 0 while LJ (VDWMOD=2) is active when !excl
            if r > 0.60 && !excl
                f_lj_ref, e_lj_ref = _ref_lj_switch_f64(Float64(sqrt(Float64(r2))), Float64(c6), Float64(c12), 0.80, 0.90, 2)
                @test isapprox(Float64(f_s), f_lj_ref; rtol=2e-5, atol=1e-6)
                @test isapprox(Float64(e_s), e_lj_ref; rtol=2e-5, atol=1e-6)
            elseif r > 0.60 && excl
                @test f_s == 0.0f0 && e_s == 0.0f0
            end
        end
    end

    @testset "6. GPUCompiler CUDA-IR Zero-Spill Audit (All Phase 2 Kernels)" begin
        F32V = CuDeviceVector{Float32,CUDA.AS.Global}
        F64V = CuDeviceVector{Float64,CUDA.AS.Global}
        I32V = CuDeviceVector{Int32,CUDA.AS.Global}
        I64V = CuDeviceVector{Int64,CUDA.AS.Global}
        BoolV = CuDeviceVector{Bool,CUDA.AS.Global}
        U8V  = CuDeviceVector{UInt8,CUDA.AS.Global}
        U16V = CuDeviceVector{UInt16,CUDA.AS.Global}
        U32V = CuDeviceVector{UInt32,CUDA.AS.Global}
        U64V = CuDeviceVector{UInt64,CUDA.AS.Global}
        V4F  = CuDeviceVector{NTuple{4,Float32},CUDA.AS.Global}
        V2F  = CuDeviceVector{NTuple{2,Float32},CUDA.AS.Global}
        V2U64 = CuDeviceVector{NTuple{2,UInt64},CUDA.AS.Global}
        F32M = CuDeviceMatrix{Float32,CUDA.AS.Global}
        F64M = CuDeviceMatrix{Float64,CUDA.AS.Global}
        I32M = CuDeviceMatrix{Int32,CUDA.AS.Global}
        I64M = CuDeviceMatrix{Int64,CUDA.AS.Global}
        G64  = CuDeviceVector{Float64,CUDA.AS.Global}
        FC32 = Fixed32ForceMatrix{I32M,I32V}
        RS   = CP._RangedSlice{I32V}
        TriF = DEF.TriclinicBox3{Float32}
        CPF  = typeof(coulomb_reaction_field(138.935458f0, 0.90f0; eps_rf=Inf, T=Float32))
        CTab = CP._FastCoulTab{V4F,F32V}
        DSP  = typeof(CP.no_dispersion(Float32))
        SW0  = typeof(CP.no_lj_switch(Float32))
        SW2  = typeof(lj_cluster_switch(Float32, 0.80f0, 0.90f0, :potential_switch))
        PF_LJ = _V15TestPairFunctor

        # 6a. Built-in C_8 fast_clean! (Val(:i32), NWARP=4, CTAB=32, VT=true, _RangedSlice, VDWMOD=2) + PTX/LLVM intrinsic check
        ir_fc32 = _compile_cuda_llvm(CP._cluster_pair_kernel_f32shift_fast_clean!,
            Tuple{I32M,Float32,Int32,V4F,I32V,F32V,RS,U32V,U8V,I32V,F32V,V2F,F32V,NTuple{4,Float32},Int32,
                  CTab,DSP,SW2,Val{CP.LJ_TABLE_SHARED},Val{false},Val{:i32},Val{true},Val{false},
                  Val{4},Val{32},Val{0},Val{0},Val{false},G64,Val{true}}; maxregs=48)
        _assert_clean_cuda_ir(ir_fc32, "fast_clean! i32 NWARP=4 CTAB=32 SW2 VT")
        @test occursin("cvt.rni.s32.f32", ir_fc32)
        @test occursin("llvm.maximum.f32", ir_fc32)
        @test occursin("atomicrmw add", ir_fc32) && occursin("monotonic", ir_fc32)

        ir_sf32 = _compile_cuda_llvm(CP._cluster_pair_kernel_f32shift_slow_flat!,
            Tuple{I32M,Float32,Int32,V4F,I32V,F32V,V2U64,I32V,F32V,V2F,F32V,NTuple{4,Float32},Int32,
                  CTab,DSP,SW2,Float32,Val{CP.LJ_TABLE_SHARED},Val{true},Val{false},Val{:i32},
                  Val{true},Val{false},G64,Val{true}})
        _assert_clean_cuda_ir(ir_sf32, "slow_flat! i32 SW2 VT")

        # 6b. C_4 fast_clean! & slow_flat! (Val(:i32), CTAB=32, VT=true, _RangedSlice, triclinic geom F32V)
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._cluster_pair_c4_fast_clean!,
            Tuple{I32M,Float32,Int32,V4F,U8V,F32V,RS,U32V,U8V,I32V,F32V,V2F,F32V,NTuple{4,Float32},Int32,
                  CTab,DSP,SW2,Val{CP.LJ_TABLE_SHARED},Val{false},Val{:i32},Val{true},Val{false},
                  Val{32},Val{0},Val{true},G64,Val{true}}; maxregs=48), "c4_fast_clean! i32 CTAB=32 tri VT")
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._cluster_pair_c4_slow_flat!,
            Tuple{I32M,Float32,Int32,V4F,U8V,F32V,V2U64,I32V,F32V,V2F,F32V,NTuple{4,Float32},Int32,
                  CTab,DSP,SW2,Val{CP.LJ_TABLE_SHARED},Val{true},Val{false},Val{:i32},
                  Val{true},Val{false},Val{true},G64,Val{true}}), "c4_slow_flat! i32 tri VT")

        # 6c. DualRC fast_clean! & slow_flat! (Val(:i32), CTAB=32, VT=true, _RangedSlice)
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._cluster_pair_kernel_f32shift_dualrc_clean!,
            Tuple{I32M,Float32,Int32,V4F,I32V,F32V,RS,U32V,U8V,I32V,F32V,V2F,F32V,NTuple{4,Float32},Int32,
                  Float32,CTab,DSP,SW2,Val{CP.LJ_TABLE_SHARED},Val{false},Val{:i32},Val{true},Val{false},
                  Val{32},G64,Val{true}}), "dualrc_clean! i32 CTAB=32 VT")
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._cluster_pair_kernel_f32shift_dualrc_slow_flat!,
            Tuple{I32M,Float32,Int32,V4F,I32V,F32V,V2U64,I32V,F32V,V2F,F32V,NTuple{4,Float32},Int32,
                  Float32,CTab,DSP,SW2,Val{CP.LJ_TABLE_SHARED},Val{true},Val{false},Val{:i32},
                  Val{true},Val{false},G64,Val{true}}), "dualrc_slow_flat! i32 VT")

        # 6d. 1-pass fused Prune+Compact+Split (C_8 & C_4, ortho & triclinic, cond_flag, err_state) + MC alt copy
        for vtri in (Val{false}, Val{true})
            _assert_clean_cuda_ir(_compile_cuda_llvm(CP._prune_compact_split_c8_kernel!,
                Tuple{I32V,I32V,U32V,U8V,U8V,I32V,V2U64,Int32,U8V,V4F,V4F,V4F,I32V,I32V,U32V,U8V,I32V,U64V,I32V,
                      F32V,Float32,Float32,Float32,U8V,U8V,Int32,I64V,Int64,I32V,Int32,
                      Val{true},Val{true},vtri,Val{false},Val{true},Val{CP.CL_NW},Val{CP.CL_NSLOW}}), "prune_fused_c8 $vtri")
            _assert_clean_cuda_ir(_compile_cuda_llvm(CP._prune_compact_split_c4_kernel!,
                Tuple{I32V,I32V,U32V,U8V,U8V,I32V,V2U64,Int32,U8V,V4F,V4F,V4F,I32V,I32V,U32V,U8V,I32V,U16V,I32V,
                      F32V,Float32,Int32,I64V,Int64,I32V,Int32,
                      Val{true},vtri,Val{true},Val{CP.CL_NW},Val{CP.CL_NSLOW}}), "prune_fused_c4 $vtri")
        end
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._update_bbox_mark_f32_kernel!,
            Tuple{V4F,V4F,F32V,F32V,F32V,I32V,V4F,F64V,F64V,F64V,Int32,Int32,
                  Val{true},Val{true},Val{CP.CL_NW},Val{CP.CL_NSLOW},Val{true},I32V,Int32}), "update_bbox_mark_f32")
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._copy_wlist_full_kernel!,
            Tuple{I32V,I32V,I32V,U32V,U8V,U8V,I32V,V2U64,I32V,I32V,I32V,U32V,U8V,U8V,I32V,V2U64,
                  I32V,I32V,Int32,Val{true},Val{true},Val{false},Val{CP.CL_NW},Val{CP.CL_NW_ALT},
                  Val{CP.CL_NSLOW},Val{CP.CL_NSLOW_ALT}}), "copy_wlist_full")

        # 6e. Undirected flat exclusions + 65536 1-block scans
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._build_undirected_excl_kernel!,
            Tuple{I32V,I32V,F32V,F32V,I32V,I32V,I32V,F32V,F32V,Int32,Int32,Val{true}}), "build_undirected_excl")
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._excl_pass1_flat_kernel!,
            Tuple{I32V,I32V,U32V,I32V,I32V,I32V,I32V,I32V,I32V,U32V,Val{false}}), "excl_pass1_flat")
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._excl_pass2_flat_kernel!,
            Tuple{U64V,U32V,I32V,I32V,I32V,I32V,F32V,I32V,I32V,F32V,U8V,I32V,I32V,I32V,F32V,F32V,I32V,I32V,
                  Val{true},Val{false},Val{true},Val{false},Val{false}}), "excl_pass2_flat")
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._scan_sciw_1block_kernel!, Tuple{I32V,I32V,Int32}), "scan_sciw_1block_65536")

        # 6f. ClusterEdgeList overhaul (C_8 & C_4, cl_active, m_edge, warp-aggregated Pass 2, 65536 scan + err_state)
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._build_cl_active_c8_kernel!, Tuple{U8V,I32V,BoolV,I32V,Int32}), "build_cl_active_c8")
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._build_cl_active_c4_kernel!, Tuple{U8V,I32V,BoolV,I32V,Int32}), "build_cl_active_c4")
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._edge_scan_1block_kernel!,
            Tuple{I32V,I32V,I32V,I32V,I32V,Int32,Int32,I64V,Int64,Val{true}}), "edge_scan_1block_65536_err")
        for vf in (Val{false}, Val{true})
            _assert_clean_cuda_ir(_compile_cuda_llvm(CP._edge_pass_kernel!,
                Tuple{I32V,I32V,I32V,U8V,V4F,Int32,I32V,V4F,F32V,F32V,F32V,V4F,V4F,I32V,BoolV,
                      RS,U32V,U8V,I32V,U8V,U8V,F32V,Float32,
                      vf,Val{true},Val{true},Val{true},Val{true},Val{true},Val{true},Val{true},Val{true}}), "edge_pass_c8 $vf")
            _assert_clean_cuda_ir(_compile_cuda_llvm(CP._edge_c4_pass_kernel!,
                Tuple{I32V,I32V,I32V,U8V,V4F,Int32,I32V,V4F,I32V,RS,U32V,U8V,V4F,V4F,BoolV,I32V,U8V,U8V,
                      F32V,Float32,vf,Val{true},Val{true},Val{true},Val{true},Val{true},Val{true},Val{true},Val{true},Val{true}}), "edge_pass_c4_tri $vf")
        end

        # 6g. Custom Pair Functor Split Kernels (C_8 & C_4, Val(:i32), CTAB=32, VT=true, _RangedSlice)
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._cluster_pair_custom_fast_clean!,
            Tuple{I32M,Float32,Int32,V4F,F32V,I32V,RS,U32V,U8V,I32V,F32V,
                  PF_LJ,NamedTuple{(:ljp,:ntypes,:rc2),Tuple{V4F,Int32,Float32}},Nothing,Float32,
                  CTab,DSP,G64,Val{true},Val{false},Val{:i32},Val{32},Val{true},Val{false}}), "custom_fast_clean! i32 CTAB=32 VT")
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._cluster_pair_custom_slow_flat!,
            Tuple{I32M,Float32,Int32,V4F,F32V,I32V,V2U64,I32V,F32V,
                  PF_LJ,NamedTuple{(:ljp,:ntypes,:rc2),Tuple{V4F,Int32,Float32}},Nothing,Float32,
                  CTab,DSP,G64,Val{true},Val{false},Val{true},Val{:i32},Val{true},Val{false}}), "custom_slow_flat! i32 VT")
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._cluster_pair_custom_c4_fast_clean!,
            Tuple{I32M,Float32,Int32,V4F,F32V,I32V,RS,U32V,U8V,I32V,F32V,
                  PF_LJ,NamedTuple{(:ljp,:ntypes,:rc2),Tuple{V4F,Int32,Float32}},Nothing,Float32,
                  CTab,DSP,G64,Val{true},Val{false},Val{:i32},Val{32},Val{true},Val{true}}), "custom_c4_fast_clean! i32 tri VT")
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._cluster_pair_custom_c4_slow_flat!,
            Tuple{I32M,Float32,Int32,V4F,F32V,I32V,V2U64,I32V,F32V,
                  PF_LJ,NamedTuple{(:ljp,:ntypes,:rc2),Tuple{V4F,Int32,Float32}},Nothing,Float32,
                  CTab,DSP,G64,Val{true},Val{false},Val{true},Val{:i32},Val{true},Val{true}}), "custom_c4_slow_flat! i32 tri VT")

        # 6h. NPT-MC Energy-Only & Fast-Scalar (VDWMOD=2, SAME_RC=false, _RangedSlice, cond_flag, Fixed32ForceMatrix)
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._cluster_pair_kernel_f32shift_energy_only!,
            Tuple{G64,V4F,I32V,F32V,RS,U32V,U8V,I32V,U64V,I32V,F32V,V2F,F32V,NTuple{4,Float32},Int32,Float32,
                  CPF,DSP,Float32,SW2,Float32,Val{CP.LJ_TABLE_SHARED},Val{true},Val{false},Val{false},
                  Val{true},Val{false},Val{true},Val{false},I32V,Int32}; maxregs=56), "f32shift_energy_only! SW2 dualrc cond tri")
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._cluster_pair_kernel_f32shift_fast_scalar!,
            Tuple{FC32,G64,V4F,I32V,F32V,RS,U32V,U8V,I32V,U64V,I32V,F32V,V2F,F32V,NTuple{4,Float32},Int32,Float32,
                  CPF,DSP,Float32,SW2,Float32,Val{CP.LJ_TABLE_SHARED},Val{true},Val{false},Val{false},
                  Val{true},Val{false},Val{true},Val{false}}), "f32shift_fast_scalar! FC32 SW2 dualrc tri")

        # 6i. SlotPackScatter with Fixed32ForceMatrix Stage-2 overflow latching (F32 & :mixed F64)
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._scatter_kernel!,
            Tuple{F64V,F64V,F64V,F64V,F64M,FC32,F32V,F32M,I32V,F32V,Float32,
                  Val{true},Val{true},Val{false},F32V,Float32,Val{false},I32V,I64V,Int64}), "scatter_kernel! FC32 mixed err")
        _assert_clean_cuda_ir(_compile_cuda_llvm(CP._scatter_scalar_kernel!,
            Tuple{F64V,F64V,F64V,G64,FC32,I32V,F32V,Float32,
                  Val{true},Val{false},F32V,Float32,Val{false},I32V,I64V,Int64}), "scatter_scalar_kernel! FC32 mixed err")

        # 6j. PairTableNonUniform GPU IR check: LogR2Warp emits MUFU.LG2 + MUFU.RCP (zero __nv_log)
        WTabLog = WarpedCubicTableF32{LogR2Warp,V4F}
        STab = SplitCubicTableF32{V4F,F32V}
        ir_wt = _compile_cuda_llvm(_v15_test_warp_tab_kernel!, Tuple{F32V,WTabLog,STab,F32V})
        _assert_clean_cuda_ir(ir_wt, "warp_tab_log2_split")
        @test occursin("llvm.nvvm.lg2.approx.ftz.f", ir_wt)
        @test occursin("llvm.nvvm.rcp.approx.ftz.f", ir_wt)
        @test !occursin("__nv_log", ir_wt)
    end
end
