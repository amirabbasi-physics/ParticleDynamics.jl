using Test
using Random
using CUDA
using ParticleDynamics

const CP = ParticleDynamics.ClusterPairs
const ES = ParticleDynamics.Electrostatics
const DEFS = ParticleDynamics.Definitions
const SC = ParticleDynamics.SimulationCore

# ---------- CPU-Safe AbstractPairPotential for PairPotentialClusterAdapter Verification ----------

struct _TestHarmonicCorePair <: SC.AbstractPairPotential
    k::Float64
    rc::Float64
end
SC.pair_cutoff(p::_TestHarmonicCorePair) = p.rc
SC.pair_fingerprint(p::_TestHarmonicCorePair) = (:test_harmonic_core, p.k, p.rc)
SC.pair_data(p::_TestHarmonicCorePair, st) = (Float32(p.k), Float32(p.rc))
@inline SC.pair_context(::_TestHarmonicCorePair, data, i) = i
@inline function SC.pair_eval(::_TestHarmonicCorePair, data, ctx, j, r2::T) where {T}
    k = T(data[1]); rc = T(data[2])
    rc2 = rc * rc
    (r2 > zero(T) && r2 < rc2) || return false, zero(T), zero(T)
    r = sqrt(r2)
    dr = rc - r
    return true, k * dr / r, T(0.5) * k * dr * dr
end

# ---------- Open-Source Textbook Buckingham Custom Pair Functor (2-Channel) ----------

struct _TestBuckinghamData{V<:AbstractVector{NTuple{3,Float32}}}
    params::V      # symmetric pair table (A, B, C6) indexed by symmetric_pair_index(ti, tj)
    rc2::Float32
end

struct _TestBuckinghamFunctor <: CP.AbstractClusterPairFunctor
    A::Matrix{Float64}
    B::Matrix{Float64}
    C6::Matrix{Float64}
    rc::Float64
end

CP.cluster_pair_cutoff(pf::_TestBuckinghamFunctor, st) = pf.rc
CP.cluster_pair_nchannels(::_TestBuckinghamFunctor) = 2
CP.cluster_pair_fingerprint(pf::_TestBuckinghamFunctor, st) =
    (:test_buckingham, size(pf.A), pf.rc, hash(pf.A), hash(pf.B), hash(pf.C6))

function CP.cluster_pair_data(pf::_TestBuckinghamFunctor, st, ::Type{T}) where {T}
    nt = size(pf.A, 1)
    np = (nt * (nt + 1)) ÷ 2
    tab = Vector{NTuple{3,Float32}}(undef, np)
    for b in 1:nt, a in 1:b
        pid = Int(CP.symmetric_pair_index(a, b))
        tab[pid] = (Float32(pf.A[a, b]), Float32(pf.B[a, b]), Float32(pf.C6[a, b]))
    end
    return _TestBuckinghamData(tab, Float32(pf.rc^2))
end

@inline function _buckingham_channels(A::T, B::T, C6::T, r2::T, rinv::T, ::Val{DO_E}) where {T,DO_E}
    r = r2 * rinv
    ex = A * exp(-B * r)
    ir2 = rinv * rinv
    ir6 = ir2 * ir2 * ir2
    f_rep = B * ex * rinv
    e_rep = DO_E ? ex : zero(T)
    f_disp = -T(6) * C6 * ir6 * ir2
    e_disp = DO_E ? (-C6 * ir6) : zero(T)
    return f_rep, e_rep, f_disp, e_disp
end

@inline function CP.cluster_pair_eval(::_TestBuckinghamFunctor, data::_TestBuckinghamData,
                                      step_data, ci::Int32, cj::Int32, r2::T, rinv::T,
                                      ve::Val{DO_E}) where {T,DO_E}
    r2 >= T(data.rc2) && return zero(T), zero(T)
    A, B, C6 = @inbounds data.params[CP.symmetric_pair_index(ci, cj)]
    fr, er, fd, ed = _buckingham_channels(T(A), T(B), T(C6), r2, rinv, ve)
    return fr + fd, er + ed
end

@inline function CP.cluster_pair_restore_channels(::_TestBuckinghamFunctor, data::_TestBuckinghamData,
                                                  step_data, ci::Int32, cj::Int32, r2::T, rinv::T,
                                                  scales::NTuple{2,T}, ve::Val{DO_E}) where {T,DO_E}
    r2 >= T(data.rc2) && return zero(T), zero(T)
    A, B, C6 = @inbounds data.params[CP.symmetric_pair_index(ci, cj)]
    fr, er, fd, ed = _buckingham_channels(T(A), T(B), T(C6), r2, rinv, ve)
    w1, w2 = scales
    return muladd(w1, fr, w2 * fd), muladd(w1, er, w2 * ed)
end

# ---------- CPU Oracle Helpers for 2-Warp Bitonic Sort Verification ----------

function _cpu_bitonic_step!(g::Vector{Int32}, k::Vector{T}, idx::Vector{Int32},
                            off::Int, keep_min_fn) where {T}
    n = length(g)
    g2 = copy(g); k2 = copy(k); i2 = copy(idx)
    for t in 0:(n - 1)
        p = t ⊻ off
        take_p = CP._bitonic_less(g[t + 1], k[t + 1], idx[t + 1],
                                  g[p + 1], k[p + 1], idx[p + 1]) ⊻ keep_min_fn(t)
        if take_p
            g2[t + 1] = g[p + 1]; k2[t + 1] = k[p + 1]; i2[t + 1] = idx[p + 1]
        end
    end
    copyto!(g, g2); copyto!(k, k2); copyto!(idx, i2)
end

function _cpu_bitonic_sort64!(g::Vector{Int32}, k::Vector{T}, idx::Vector{Int32}) where {T}
    _cpu_bitonic_step!(g, k, idx, 1, t -> ((t & 1) == 0) == ((t & 2) == 0))
    for off in (2, 1)
        _cpu_bitonic_step!(g, k, idx, off, t -> ((t & off) == 0) == ((t & 4) == 0))
    end
    for off in (4, 2, 1)
        _cpu_bitonic_step!(g, k, idx, off, t -> ((t & off) == 0) == ((t & 8) == 0))
    end
    for off in (8, 4, 2, 1)
        _cpu_bitonic_step!(g, k, idx, off, t -> ((t & off) == 0) == ((t & 16) == 0))
    end
    for off in (16, 8, 4, 2, 1)
        _cpu_bitonic_step!(g, k, idx, off, t -> ((t & off) == 0) == ((t & 32) == 0))
    end
    _cpu_bitonic_step!(g, k, idx, 32, t -> t < 32)
    for off in (16, 8, 4, 2, 1)
        _cpu_bitonic_step!(g, k, idx, off, t -> (t & off) == 0)
    end
end

function _cpu_bitonic_sort8_octants!(g::Vector{Int32}, k::Vector{T}, idx::Vector{Int32}) where {T}
    _cpu_bitonic_step!(g, k, idx, 1, t -> ((t & 1) == 0) == ((t & 2) == 0))
    for off in (2, 1)
        _cpu_bitonic_step!(g, k, idx, off, t -> ((t & off) == 0) == ((t & 4) == 0))
    end
    for off in (4, 2, 1)
        _cpu_bitonic_step!(g, k, idx, off, t -> (t & off) == 0)
    end
end

function _sim_bitonic_assign(ax::Vector{Float32}, ay::Vector{Float32}, az::Vector{Float32},
                             lj::Vector{Int32}, seg_zlj::Bool)
    n = length(ax)
    g = Int32[t < n ? Int32(0) : Int32(1) for t in 0:63]
    k = Float32[t < n ? ax[t + 1] : Inf32 for t in 0:63]
    orig = Int32[Int32(t) for t in 0:63]
    _cpu_bitonic_sort64!(g, k, orig)

    n0 = (n + 1) >> 1
    g = Int32[t >= n ? Int32(2) : (t >= n0 ? Int32(1) : Int32(0)) for t in 0:63]
    k = Float32[t < n ? ay[orig[t + 1] + 1] : Inf32 for t in 0:63]
    _cpu_bitonic_sort64!(g, k, orig)

    n1 = n - n0
    q0 = (n0 + 1) >> 1; q1 = n0 - q0
    q2 = (n1 + 1) >> 1; q3 = n1 - q2
    g = Int32[t >= n ? Int32(4) :
              (t < q0 ? Int32(0) : (t < n0 ? Int32(1) : (t < n0 + q2 ? Int32(2) : Int32(3)))) for t in 0:63]
    k = Float32[t < n ? az[orig[t + 1] + 1] : Inf32 for t in 0:63]
    _cpu_bitonic_sort64!(g, k, orig)

    slots = fill(Int32(-1), 64)
    for t in 0:(n - 1)
        qid = g[t + 1]
        q_start = qid == 0 ? 0 : (qid == 1 ? q0 : (qid == 2 ? n0 : n0 + q2))
        q_len = qid == 0 ? q0 : (qid == 1 ? q1 : (qid == 2 ? q2 : q3))
        lr = t - q_start
        m0 = (q_len + 1) >> 1
        hz = lr >= m0 ? 1 : 0
        loc = ((Int(qid) << 1) | hz) * 8 + (lr - hz * m0)
        slots[loc + 1] = orig[t + 1]
    end
    if seg_zlj
        go = Int32[o < 0 ? Int32(2) : (Int32(1) - lj[o + 1]) for o in slots]
        ko = Float32[o < 0 ? Inf32 : az[o + 1] for o in slots]
        _cpu_bitonic_sort8_octants!(go, ko, slots)
    end
    return slots
end

function _sim_rank_count_assign(ax::Vector{Float32}, ay::Vector{Float32}, az::Vector{Float32},
                                lj::Vector{Int32}, seg_zlj::Bool)
    n = length(ax)
    n0 = (n + 1) >> 1; n1 = n - n0
    q0 = (n0 + 1) >> 1; q1 = n0 - q0
    q2 = (n1 + 1) >> 1; q3 = n1 - q2
    hx = Vector{Int32}(undef, n)
    for i in 1:n
        r = 0
        for j in 1:n
            if (ax[j] < ax[i]) || (ax[j] == ax[i] && j < i)
                r += 1
            end
        end
        hx[i] = r >= n0 ? 1 : 0
    end
    qid = Vector{Int32}(undef, n)
    for i in 1:n
        r = 0
        for j in 1:n
            if hx[j] == hx[i] && ((ay[j] < ay[i]) || (ay[j] == ay[i] && j < i))
                r += 1
            end
        end
        m = hx[i] == 0 ? q0 : q2
        qid[i] = (hx[i] << 1) | (r >= m ? 1 : 0)
    end
    slots = fill(Int32(-1), 64)
    for i in 1:n
        r = 0
        for j in 1:n
            if qid[j] == qid[i] && ((az[j] < az[i]) || (az[j] == az[i] && j < i))
                r += 1
            end
        end
        q_len = qid[i] == 0 ? q0 : (qid[i] == 1 ? q1 : (qid[i] == 2 ? q2 : q3))
        m0 = (q_len + 1) >> 1
        hz = r >= m0 ? 1 : 0
        loc = ((Int(qid[i]) << 1) | hz) * 8 + (r - hz * m0)
        slots[loc + 1] = Int32(i - 1)
    end
    if seg_zlj
        for oct in 0:7
            base = oct * 8
            occ = [slots[base + k] for k in 1:8 if slots[base + k] >= 0]
            sort!(occ; by = o -> (1 - lj[o + 1], az[o + 1], o))
            for k in 1:8
                slots[base + k] = k <= length(occ) ? occ[k] : Int32(-1)
            end
        end
    end
    return slots
end

@testset "v1.3.0 ClusterPairs Extensions (CPU)" begin
    @testset "1. SoA Fixed64ForceMatrix (nslot, 3) Layout, _red_index & _zero_force_slot!" begin
        nslot = 24
        raw = zeros(Int64, nslot, 3)
        counts = zeros(Int32, CP.CL_LEN)
        scale = Float32(CP.FIXED64_SCALE)
        inv_scale = 1.0 / Float64(scale)
        fc = CP.Fixed64ForceMatrix(raw, counts, scale, inv_scale)

        @test size(fc) == (nslot, 3)
        @test Base.IndexStyle(typeof(fc)) == IndexLinear()

        # Write via logical (s, d) and verify coalesced SoA storage raw[s, d]
        for s in 1:nslot, d in 1:3
            v = Int64(1000 * s + 17 * d - 500)
            fc[s, d] = v
            @test raw[s, d] == v
            @test fc[s, d] == v
            lin = DEFS._red_index(fc, Int32(s), Int32(d))
            @test lin == Int32(s) + (Int32(d) - Int32(1)) * Int32(nslot)
            @test raw[lin] == v
            @test CP._fc_linidx(raw, Int32(s), Int32(d - 1), Int32(nslot)) == lin
            @test CP._read_force(fc, s, d, Float32) === Float32(Float64(v) * inv_scale)
        end
        # Float64 direct Matrix path for _read_force
        f64_mat = reshape(Float64.(1:(3 * nslot)), nslot, 3)
        @test CP._read_force(f64_mat, 3, 2, Float64) === f64_mat[3, 2]

        # Array(fc) preserves exact (nslot, 3) host matrix view
        arr = Array(fc)
        @test size(arr) == (nslot, 3)
        for s in 1:nslot, d in 1:3
            @test arr[s, d] == fc[s, d]
        end

        # Float32 SoA indexing for _fc_linidx
        f32_soa = zeros(Float32, nslot, 3)
        for s in (1, 7, nslot), c0 in 0:2
            @test CP._fc_linidx(f32_soa, Int32(s), Int32(c0), Int32(nslot)) ==
                  Int32(s) + Int32(c0) * Int32(nslot)
        end

        # _zero_force_slot! zeroes only slot s without affecting neighbors
        CP._zero_force_slot!(fc, Int32(5))
        @test raw[5, 1] == 0 && raw[5, 2] == 0 && raw[5, 3] == 0
        @test raw[4, 1] != 0 && raw[6, 1] != 0

        # _compute_fixed64_scale sanity
        sc1, isc1 = CP._compute_fixed64_scale((sigma=[0.34], epsilon=[0.996]), nothing)
        @test sc1 > 0.0f0 && isfinite(sc1) && sc1 * Float32(isc1) ≈ 1.0f0
        sc2, isc2 = CP._compute_fixed64_scale((sigma=[0.34], epsilon=[1.0e8]), nothing)
        @test sc2 < sc1 && sc2 * Float32(isc2) ≈ 1.0f0

        # repack_weights! API exists & is exported
        @test isdefined(CP, :repack_weights!)
        @test hasmethod(CP.repack_weights!, Tuple{CP.ClusterPairEngine})
    end

    @testset "2. Public Uniform, Split, Warped, Type-Pair & Multi-Channel Cubic Tables" begin
        rng = MersenneTwister(20261204)

        # 2a. PiecewiseCubicTableF32 public API + CUBIC_TABLE_MIN_COEFFS == 6
        @test CP.CUBIC_TABLE_MIN_COEFFS == 6
        rc2 = 1.44
        f_exp(s) = 2.0 * exp(-0.5 * s)
        U_exp(s) = 2.0 * (exp(-0.5 * s) - exp(-0.5 * rc2))
        tbl_u = CP.fit_piecewise_cubic_f32(f_exp, rc2, 2.5e-7; bins=(32,), pe_rc2=0.0, energy_sign=-1.0)
        @test tbl_u !== nothing
        for _ in 1:128
            r2 = Float32(0.01 + (rc2 - 0.02) * rand(rng))
            f_t, e_t = CP.eval_cubic_table_fe(tbl_u, r2)
            @test f_t === CP.eval_cubic_table(tbl_u, r2)
            @test e_t === CP.eval_cubic_table_energy(tbl_u, r2)
            @test abs(Float64(f_t) - f_exp(Float64(r2))) < 2e-6
            @test abs(Float64(e_t) - U_exp(Float64(r2))) < 2e-6
        end

        # 2b. SplitCubicTableF32: steep inner core + smooth outer tail + continuity at r2_split
        r2_min = 0.25; r2_split = 0.65; r2_max = 2.25
        U_split(s) = (80.0 * exp(-4.5 * sqrt(s)) - 1.5 / (s + 0.15)^3) -
                     (80.0 * exp(-4.5 * sqrt(r2_max)) - 1.5 / (r2_max + 0.15)^3)
        f_split(s) = (80.0 * 4.5 * exp(-4.5 * sqrt(s)) / sqrt(s)) - 9.0 / (s + 0.15)^4
        tspl = CP.fit_split_cubic_f32(f_split, r2_min, r2_split, r2_max;
                                      n_inner=48, n_outer=32, pe_rc2=0.0, energy_sign=-1.0)
        @test_throws ArgumentError CP.fit_split_cubic_f32(f_split, 1.0, 0.5, 2.0)
        for s_test in (0.28, 0.45, 0.649, 0.651, 1.10, 2.15)
            r2 = Float32(s_test)
            pf, pe = CP.eval_cubic_table_fe(tspl, r2)
            @test pf === CP.eval_cubic_table(tspl, r2)
            @test pe === CP.eval_cubic_table_energy(tspl, r2)
            @test abs(Float64(pf) - f_split(Float64(r2))) < 5e-5 * max(1.0, abs(f_split(Float64(r2))))
            @test abs(Float64(pe) - U_split(Float64(r2))) < 5e-5 * max(1.0, abs(U_split(Float64(r2))))
        end
        # Continuity across r2_split and FD conservation -dU/dr == r * f_over_r
        e_lo = CP.eval_cubic_table_energy(tspl, prevfloat(Float32(r2_split), 2))
        e_hi = CP.eval_cubic_table_energy(tspl, nextfloat(Float32(r2_split), 2))
        @test abs(e_lo - e_hi) < 2e-4
        for r_pt in (0.58, 0.805, 1.15)
            h = 1e-3
            f_fd = -(Float64(CP.eval_cubic_table_energy(tspl, Float32((r_pt + h)^2))) -
                     Float64(CP.eval_cubic_table_energy(tspl, Float32((r_pt - h)^2)))) / (2h)
            f_tab = r_pt * Float64(CP.eval_cubic_table(tspl, Float32(r_pt^2)))
            @test abs(f_fd - f_tab) < 5e-3 * max(1.0, abs(f_tab))
        end

        # 2c. WarpedCubicTableF32 across ALL 4 warps (analytic slopes AND auto-FD slopes)
        D_m = 2.5; a_m = 2.2; r0_m = 0.85; rc_m = 1.6
        u_morse_raw(r) = D_m * ((1.0 - exp(-a_m * (r - r0_m)))^2 - 1.0)
        U_morse(s) = u_morse_raw(sqrt(s)) - u_morse_raw(rc_m)
        f_morse(s) = begin
            r = sqrt(s); ex = exp(-a_m * (r - r0_m))
            -(2.0 * D_m * a_m * (1.0 - ex) * ex) / r
        end
        r2_lo = 0.25; r2_hi = rc_m^2
        warps = (CP.LinearR2Warp(), CP.SqrtRWarp(), CP.InvR2Warp(0.05f0), CP.LogR2Warp(0.05f0))
        core_errs = Float64[]
        for wp in warps
            tw_an = CP.fit_warped_cubic_f32(U_morse, wp, r2_lo, r2_hi; nbins=64, f_fn=f_morse)
            tw_fd = CP.fit_warped_cubic_f32(U_morse, wp, r2_lo, r2_hi; nbins=64)
            max_core_err = 0.0
            for r_pt in (0.52, 0.60, 0.85, 1.12, 1.45)
                r2 = Float32(r_pt^2); rinv = Float32(1.0 / r_pt)
                f2, e2 = CP.eval_cubic_table_fe(tw_an, r2)
                f3, e3 = CP.eval_cubic_table_fe(tw_an, r2, rinv)
                v2, dv2 = CP.eval_cubic_table_val_deriv(tw_an, r2)
                v3, dv3 = CP.eval_cubic_table_val_deriv(tw_an, r2, rinv)
                @test abs(f2 - f3) < 2e-5 * max(1.0f0, abs(f2))
                @test abs(e2 - e3) < 2e-5 * max(1.0f0, abs(e2))
                @test e2 === v2 && f2 === -2.0f0 * dv2
                @test e3 === v3 && f3 === -2.0f0 * dv3
                @test CP.eval_cubic_table(tw_an, r2) === f2
                @test CP.eval_cubic_table(tw_an, r2, rinv) === f3
                @test CP.eval_cubic_table_energy(tw_an, r2) === e2
                @test CP.eval_cubic_table_energy(tw_an, r2, rinv) === e3
                # Analytic vs FD-slope table agree closely
                ff_fd, ef_fd = CP.eval_cubic_table_fe(tw_fd, r2)
                @test abs(ef_fd - e2) < 5e-5 * max(1.0f0, abs(e2))
                @test abs(ff_fd - f2) < 5e-4 * max(1.0f0, abs(f2))
                # Accuracy against exact Morse
                @test abs(Float64(e2) - U_morse(Float64(r2))) < 2e-3 * max(1.0, abs(U_morse(Float64(r2))))
                @test abs(Float64(f2) - f_morse(Float64(r2))) < 5e-3 * max(1.0, abs(f_morse(Float64(r2))))
                r_pt <= 0.60 && (max_core_err = max(max_core_err, abs(Float64(f2) - f_morse(Float64(r2)))))
            end
            push!(core_errs, max_core_err)
            # Exact FD conservation -dU/dr == r * f_over_r
            r_pt = 0.92; h = 1e-3
            f_fd = -(Float64(CP.eval_cubic_table_energy(tw_an, Float32((r_pt + h)^2))) -
                     Float64(CP.eval_cubic_table_energy(tw_an, Float32((r_pt - h)^2)))) / (2h)
            f_tab = r_pt * Float64(CP.eval_cubic_table(tw_an, Float32(r_pt^2)))
            @test abs(f_fd - f_tab) < 2e-3 * max(1.0, abs(f_tab))
        end
        # InvR2Warp and LogR2Warp concentrate resolution in steep short-range core vs LinearR2Warp
        @test core_errs[3] < core_errs[1]
        @test core_errs[4] < core_errs[1]

        # 2d. TypePairCubicTableF32 & symmetric_pair_index bijection
        seen = Int32[]
        nt = 5
        for a in 1:nt, b in 1:nt
            pab = CP.symmetric_pair_index(a, b)
            pba = CP.symmetric_pair_index(b, a)
            @test pab == pba
            a <= b && push!(seen, pab)
        end
        @test sort(seen) == collect(Int32(1):Int32((nt * (nt + 1)) ÷ 2))

        A_tp = [12.0 18.0 9.0; 18.0 25.0 14.0; 9.0 14.0 8.0]
        B_tp = [3.2 3.5 3.0; 3.5 3.8 3.3; 3.0 3.3 2.9]
        C_tp = [0.6 0.9 0.4; 0.9 1.2 0.7; 0.4 0.7 0.3]
        U_tp(a, b, s) = A_tp[a, b] * exp(-B_tp[a, b] * sqrt(s)) - C_tp[a, b] / (s + 0.1)^3
        f_tp(a, b, s) = A_tp[a, b] * B_tp[a, b] * exp(-B_tp[a, b] * sqrt(s)) / sqrt(s) -
                        6.0 * C_tp[a, b] / (s + 0.1)^4
        tp = CP.fit_type_pair_cubic_f32(U_tp, 3, CP.InvR2Warp(0.05f0), 0.36, 2.25;
                                        nbins=48, f_pair=f_tp)
        for a in 1:3, b in 1:3
            r2 = 0.81f0; rinv = Float32(1.0 / 0.9)
            fab, eab = CP.eval_cubic_table_fe(tp, a, b, r2)
            fba, eba = CP.eval_cubic_table_fe(tp, b, a, r2, rinv)
            @test fab === fba && eab === eba
            @test CP.eval_cubic_table(tp, a, b, r2) === fab
            @test CP.eval_cubic_table(tp, a, b, r2, rinv) === fba
            @test CP.eval_cubic_table_energy(tp, a, b, r2) === eab
            @test CP.eval_cubic_table_energy(tp, a, b, r2, rinv) === eba
            @test abs(Float64(eab) - U_tp(a, b, Float64(r2))) < 2e-4
            @test abs(Float64(fab) - f_tp(a, b, Float64(r2))) < 1e-3
        end

        # 2e. MultiChannelCubicTableF32: 4 radial basis channels + d/dr² & d/dr from 1 bin lookup
        mus = (0.6, 0.9, 1.2, 1.5)
        gammas = (3.0, 2.5, 2.0, 1.8)
        fns = ntuple(k -> (s -> exp(-gammas[k] * (sqrt(s) - mus[k])^2)), 4)
        dfns_dr2 = ntuple(k -> (s -> begin
            r = sqrt(s)
            -gammas[k] * (r - mus[k]) / r * exp(-gammas[k] * (r - mus[k])^2)
        end), 4)
        for wp in (CP.SqrtRWarp(), CP.LinearR2Warp(), CP.InvR2Warp(0.1f0), CP.LogR2Warp(0.1f0))
            mc = CP.fit_multichannel_cubic_f32(fns, wp, 0.25, 3.24; nbins=64, dfns_dr2=dfns_dr2)
            for r_pt in (0.65, 1.05, 1.55)
                r2 = Float32(r_pt^2); rinv = Float32(1.0 / r_pt)
                v2, dv_r2 = CP.eval_multichannel_cubic(mc, r2)
                v3, dv_r2_b = CP.eval_multichannel_cubic(mc, r2, rinv)
                v4, dv_r = CP.eval_multichannel_cubic_dr(mc, r2, rinv)
                for ch in 1:4
                    @test abs(v2[ch] - v3[ch]) < 1e-5
                    @test abs(v2[ch] - v4[ch]) < 1e-5
                    @test abs(dv_r2[ch] - dv_r2_b[ch]) < 2e-5
                    @test abs(dv_r[ch] - 2.0f0 * Float32(r_pt) * dv_r2[ch]) < 2e-5
                    @test abs(Float64(v2[ch]) - fns[ch](Float64(r2))) < 2e-4
                    @test abs(Float64(dv_r2[ch]) - dfns_dr2[ch](Float64(r2))) < 1e-3
                end
            end
        end

        # Verify upload_cubic_table methods exist for all 5 table types
        for Ttab in (CP.PiecewiseCubicTableF32, CP.SplitCubicTableF32, CP.WarpedCubicTableF32,
                     CP.TypePairCubicTableF32, CP.MultiChannelCubicTableF32)
            @test hasmethod(CP.upload_cubic_table, Tuple{Ttab})
        end
    end

    @testset "3. Direct-Space Evaluator Improvements (dc6 Fold, Shared (k,u), Const ljp2)" begin
        # 3a. Non-geometric dc6 inner-sphere algebraic fold (r2 <= rsw2 vs r2 > rsw2)
        rc = 0.90
        dsp_sp = ES.C2ProlateDispersionSplit(rc, ES.generalized_prolate_shape_for_tolerance(5e-4, 2))
        dp32 = CP.dispersion_polynomial(dsp_sp; T=Float32, cutoff=rc)
        dtbl = CP._get_or_fit_disp_cubic_f32(dp32)
        @test dtbl !== nothing
        d_tab = CP._fast_disp_arg(dp32, dtbl)
        c6 = 1.7f-3; c12 = 2.5f-6; c6m = 1.3f-3   # non-geometric: c6 != c6m
        ljp2_arr = [(c6, 12.0f0 * c12)]           # DISP=true stores (c6, 12*c12) per EngineTypes.jl
        s6t_arr = Float32[1.0f0]
        ljsw = CP.LJClusterSwitch{Float32,0}(0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0)
        dummy_dtab = Vector{NTuple{4,Float32}}()

        # Inner sphere (r2 <= rsw2): exact fold -6*c6*ir8 + c6m*pf6 + 12*c12*ir14
        r2_in = Float32(0.5 * d_tab.rsw2)
        rinv_in = 1.0f0 / sqrt(r2_in); ir2_in = rinv_in * rinv_in
        f_ex_in = CP._f32_eval_fast_lj_ex(
            r2_in, rinv_in, ir2_in, 0.0f0, Int32(0), 0.0f0, Int32(0), Int32(1), c6m,
            0.0f0, 0.0f0, 0.0f0, ljp2_arr, s6t_arr, d_tab, dummy_dtab, ljsw, 0.0f0,
            Val(CP.LJ_TABLE_SHARED), Val(true), Val(false), Val(false), Val(true),
            Val(false), Val(false))
        pf6_in = CP.eval_cubic_table(dtbl, r2_in)
        ir6_in = ir2_in^3; ir8_in = ir6_in * ir2_in
        f_ref_in = (12.0f0 * c12 * ir6_in - 6.0f0 * c6) * ir8_in + c6m * pf6_in
        @test abs(f_ex_in - f_ref_in) <= 5e-6 * abs(f_ref_in)

        # Continuity across r2 == rsw2 (inner algebraic fold matches outer switched dc6 shell)
        r2_m = prevfloat(d_tab.rsw2, 4); r2_p = nextfloat(d_tab.rsw2, 4)
        f_m = CP._f32_eval_fast_lj_ex(
            r2_m, 1.0f0 / sqrt(r2_m), 1.0f0 / r2_m, 0.0f0, Int32(0), 0.0f0, Int32(0), Int32(1), c6m,
            0.0f0, 0.0f0, 0.0f0, ljp2_arr, s6t_arr, d_tab, dummy_dtab, ljsw, 0.0f0,
            Val(CP.LJ_TABLE_SHARED), Val(true), Val(false), Val(false), Val(true),
            Val(false), Val(false))
        f_p = CP._f32_eval_fast_lj_ex(
            r2_p, 1.0f0 / sqrt(r2_p), 1.0f0 / r2_p, 0.0f0, Int32(0), 0.0f0, Int32(0), Int32(1), c6m,
            0.0f0, 0.0f0, 0.0f0, ljp2_arr, s6t_arr, d_tab, dummy_dtab, ljsw, 0.0f0,
            Val(CP.LJ_TABLE_SHARED), Val(true), Val(false), Val(false), Val(true),
            Val(false), Val(false))
        @test abs(f_m - f_p) < 1e-4 * abs(f_m)

        # Outer-shell switched dc6 decays to 0 at r = rc
        r2_out = Float32(0.5 * (d_tab.rsw2 + rc^2))
        rinv_out = 1.0f0 / sqrt(r2_out); ir2_out = rinv_out * rinv_out
        ir6_out = ir2_out^3; ir8_out = ir6_out * ir2_out
        f_dc6_mid = CP._dc6_switch_outer_f(c6 - c6m, r2_out, rinv_out, ir6_out, ir8_out, d_tab)
        @test isfinite(f_dc6_mid) && f_dc6_mid < 0.0f0

        # 3b. Shared (k, u) LJPME evaluation matches independent (k, u) bit-for-bit
        cp32_z = CP.coulomb_polynomial(ES.GaussianSplit(2.751 / rc), 138.935458; T=Float32, cutoff=rc)
        ctbl = CP._get_or_fit_coul_cubic_f32(cp32_z)
        @test ctbl !== nothing
        # Tight polynomial-vs-cubic-table consistency (< 4e-7 rel) across C2Prolate & Gaussian splits
        for sp_chk in (ES.C2ProlateSplit(rc, ES.generalized_prolate_shape_for_tolerance(5e-4, 2)),
                       ES.C2ProlateSplit(rc, ES.generalized_prolate_shape_for_tolerance(1e-4, 2)),
                       ES.GaussianSplit(2.461 / rc))
            cp_chk = CP.coulomb_polynomial(sp_chk, 138.935458; T=Float32, cutoff=rc)
            tb_chk = CP._get_or_fit_coul_cubic_f32(cp_chk)
            @test tb_chk !== nothing
            pts_chk = Float32.(range(1e-5 * rc^2, prevfloat(Float32(rc^2)), length=1024))
            pv = [Float64(CP.poly_eval(cp_chk, cp_chk.pf, muladd(s, cp_chk.sx, -1.0f0), Val(false))) for s in pts_chk]
            tv = [Float64(CP.eval_cubic_table(tb_chk, s)) for s in pts_chk]
            @test maximum(abs.(pv .- tv)) / maximum(abs, pv) < 4e-7
        end
        ctbl_s = CP.fit_piecewise_cubic_f32(s -> CP.eval_cubic_table(ctbl, Float32(s)), rc^2, 1e-4; bins=(32,))
        dtbl_s = CP.fit_piecewise_cubic_f32(s -> CP.eval_cubic_table(dtbl, Float32(s)), rc^2, 1e-4; bins=(32,))
        @test ctbl_s !== nothing && dtbl_s !== nothing
        @test ctbl_s.nbins == dtbl_s.nbins && ctbl_s.inv_h === dtbl_s.inv_h
        d_tab_s = CP._fast_disp_arg(dp32, dtbl_s)
        r2_t = 0.35f0; rinv1 = 1.0f0 / sqrt(r2_t); ir2_1 = rinv1 * rinv1
        k1, u1 = CP._cubic_bin_ku(ctbl_s.nbins, ctbl_s.inv_h, r2_t)
        @test CP._eval_cubic_tab_ku(ctbl_s.tab, k1, u1) === CP.eval_cubic_table(ctbl_s, r2_t)
        flj_sh = CP._f32_eval_fast_lj_ex(
            r2_t, rinv1, ir2_1, 0.0f0, k1, u1, Int32(0), Int32(1), c6m,
            0.0f0, 0.0f0, 0.0f0, ljp2_arr, s6t_arr, d_tab_s, dummy_dtab, ljsw, 0.0f0,
            Val(CP.LJ_TABLE_SHARED), Val(true), Val(false), Val(false), Val(true),
            Val(false), Val(true))
        flj_ind = CP._f32_eval_fast_lj_ex(
            r2_t, rinv1, ir2_1, 0.0f0, Int32(0), 0.0f0, Int32(0), Int32(1), c6m,
            0.0f0, 0.0f0, 0.0f0, ljp2_arr, s6t_arr, d_tab_s, dummy_dtab, ljsw, 0.0f0,
            Val(CP.LJ_TABLE_SHARED), Val(true), Val(false), Val(false), Val(true),
            Val(false), Val(false))
        @test flj_sh === flj_ind

        # 3c. Constant-tuple _make_ljp2_const_tuple & _read_sljp2 (NTuple{4} and NTuple{16})
        v4 = [(Float32(k), Float32(10k)) for k in 1:4]
        t4 = CP._make_ljp2_const_tuple(v4, 2)
        @test t4 isa NTuple{4,NTuple{2,Float32}}
        for k in Int32(1):Int32(4)
            @test CP._read_sljp2(t4, k) === v4[k]
        end
        v16 = [(Float32(k), Float32(10k)) for k in 1:16]
        t16 = CP._make_ljp2_const_tuple(v16, 4)
        @test t16 isa NTuple{16,NTuple{2,Float32}}
        for k in Int32(1):Int32(16)
            @test CP._read_sljp2(t16, k) === v16[k]
        end
        @test CP._make_ljp2_const_tuple(v16, 5) === nothing
    end

    @testset "4. 2-Warp Bitonic Sort Exact Equivalence vs O(n²) Rank-Count Oracle" begin
        rng = MersenneTwister(20261205)
        for n in (1, 2, 7, 8, 15, 17, 32, 33, 49, 63, 64)
            # Random distinct coordinates
            ax = rand(rng, Float32, n); ay = rand(rng, Float32, n); az = rand(rng, Float32, n)
            lj = Int32[rand(rng, Bool) ? Int32(1) : Int32(0) for _ in 1:n]
            for seg in (false, true)
                @test _sim_bitonic_assign(ax, ay, az, lj, seg) ==
                      _sim_rank_count_assign(ax, ay, az, lj, seg)
            end
            # Tied coordinates (tests strict tie-breaking by original index)
            ax_t = Float32[Float32(k % 3) for k in 1:n]
            ay_t = Float32[Float32(k % 2) for k in 1:n]
            az_t = fill(0.5f0, n)
            for seg in (false, true)
                @test _sim_bitonic_assign(ax_t, ay_t, az_t, lj, seg) ==
                      _sim_rank_count_assign(ax_t, ay_t, az_t, lj, seg)
            end
        end
    end

    @testset "5. Pluggable :cluster Pair Functor Interface & PairPotentialClusterAdapter" begin
        # 5a. BuiltinLJFunctor & default trait methods
        blj = CP.BuiltinLJFunctor()
        @test blj isa CP.AbstractClusterPairFunctor
        @test CP.cluster_pair_cutoff(blj) == 0.0
        @test CP.cluster_pair_data(blj, nothing, Float32) === nothing
        @test CP.cluster_pair_step_data(blj, nothing) === nothing
        @test CP.cluster_pair_slot_type(blj, Float32) === Int32
        @test CP.cluster_pair_pack_atom(blj, nothing, Int32(5), Int32(2), Float32) === Int32(2)
        @test CP.cluster_pair_nchannels(blj) == 1
        @test CP.cluster_pair_fingerprint(blj, nothing) == (CP.BuiltinLJFunctor, blj)

        # 5b. 2-channel Buckingham custom functor: eval, FD conservation & independent channel restore
        pf = _TestBuckinghamFunctor([15.0 22.0; 22.0 30.0], [3.4 3.6; 3.6 3.8], [0.5 0.8; 0.8 1.1], 1.5)
        data = CP.cluster_pair_data(pf, nothing, Float32)
        @test CP.cluster_pair_cutoff(pf) == 1.5
        @test CP.cluster_pair_nchannels(pf) == 2
        @test CP.cluster_pair_fingerprint(pf, nothing)[1] === :test_buckingham
        r = 0.72; r2 = Float32(r^2); rinv = Float32(1.0 / r)
        f_full, e_full = CP.cluster_pair_eval(pf, data, nothing, Int32(1), Int32(2), r2, rinv, Val(true))
        f_no_e, e_no_e = CP.cluster_pair_eval(pf, data, nothing, Int32(1), Int32(2), r2, rinv, Val(false))
        @test f_full === f_no_e && e_no_e === 0.0f0
        # FD check -dU/dr == r * f_over_r
        h = 1e-4
        _, ep = CP.cluster_pair_eval(pf, data, nothing, Int32(1), Int32(2), Float32((r + h)^2), Float32(1.0 / (r + h)), Val(true))
        _, em = CP.cluster_pair_eval(pf, data, nothing, Int32(1), Int32(2), Float32((r - h)^2), Float32(1.0 / (r - h)), Val(true))
        @test abs(-(Float64(ep) - Float64(em)) / (2h) - r * Float64(f_full)) < 2e-3 * abs(r * Float64(f_full))
        # Per-channel scaling restore
        f11, e11 = CP.cluster_pair_restore_channels(pf, data, nothing, Int32(1), Int32(2), r2, rinv, (1.0f0, 1.0f0), Val(true))
        f00, e00 = CP.cluster_pair_restore_channels(pf, data, nothing, Int32(1), Int32(2), r2, rinv, (0.0f0, 0.0f0), Val(true))
        f10, e10 = CP.cluster_pair_restore_channels(pf, data, nothing, Int32(1), Int32(2), r2, rinv, (1.0f0, 0.0f0), Val(true))
        f01, e01 = CP.cluster_pair_restore_channels(pf, data, nothing, Int32(1), Int32(2), r2, rinv, (0.0f0, 1.0f0), Val(true))
        f_mix, e_mix = CP.cluster_pair_restore_channels(pf, data, nothing, Int32(1), Int32(2), r2, rinv, (0.3f0, 0.7f0), Val(true))
        @test f11 ≈ f_full && e11 ≈ e_full
        @test f00 == 0.0f0 && e00 == 0.0f0
        @test (f10 + f01) ≈ f_full && (e10 + e01) ≈ e_full
        @test f_mix ≈ 0.3f0 * f10 + 0.7f0 * f01
        @test e_mix ≈ 0.3f0 * e10 + 0.7f0 * e01

        # Single-channel restore default on CPU
        fr_s, er_s = CP.cluster_pair_restore(pf, data, nothing, Int32(1), Int32(2), r2, rinv, 0.5f0, Val(true))
        @test fr_s ≈ 0.5f0 * f_full && er_s ≈ 0.5f0 * e_full
        @test CP.cluster_pair_restore(pf, data, nothing, Int32(1), Int32(2), r2, rinv, 0.0f0, Val(true)) == (0.0f0, 0.0f0)

        # CustomChannelExclusions host container & channel_exclusion_rows API check
        chex = CP.CustomChannelExclusions{2,Float32,Vector{Int32},Vector{NTuple{2,Float32}}}(
            Int32[1, 2], Int32[3, 4], [(0.5f0, 0.8f0), (0.0f0, 0.5f0)])
        @test length(chex.pi) == 2 && chex.scales[1] == (0.5f0, 0.8f0)
        @test isdefined(CP, :channel_exclusion_rows) && hasmethod(CP.channel_exclusion_rows, Tuple{Type{Float32},Int,Any,Any})
        @test isdefined(CP, :enqueue_custom_energy_only!) && hasmethod(CP.enqueue_custom_energy_only!, Tuple{CP.ClusterPairEngine})

        # 5c. PairPotentialClusterAdapter wrapping both MorsePotential (metadata/cutoff) and CPU-safe AbstractPairPotential
        mp = SC.MorsePotential(D0=2.5, alpha=1.8, r0=0.45, rcut=1.2, T=Float32)
        ad_m = CP.PairPotentialClusterAdapter(mp)
        ad_m_data = CP.cluster_pair_data(ad_m, nothing, Float32)
        @test CP.cluster_pair_cutoff(ad_m, nothing) ≈ SC.pair_cutoff(mp)
        @test CP.cluster_pair_fingerprint(ad_m, nothing) == SC.pair_fingerprint(mp)
        @test CP.cluster_pair_slot_type(ad_m, Float32) === Int32
        @test CP.cluster_pair_pack_atom(ad_m, ad_m_data, Int32(7), Int32(2), Float32) === Int32(7)
        # Out-of-cutoff returns exact zero without touching device rsqrt
        @test CP.cluster_pair_eval(ad_m, ad_m_data, nothing, Int32(1), Int32(2), 2.0f0, Float32(1 / sqrt(2.0)), Val(true)) == (0.0f0, 0.0f0)

        hp = _TestHarmonicCorePair(12.5, 1.2)
        ad_h = CP.PairPotentialClusterAdapter(hp)
        ad_h_data = CP.cluster_pair_data(ad_h, nothing, Float32)
        @test CP.cluster_pair_cutoff(ad_h, nothing) == 1.2
        @test CP.cluster_pair_fingerprint(ad_h, nothing) == (:test_harmonic_core, 12.5, 1.2)
        for r_pt in (0.40f0, 0.55f0, 0.95f0, 1.35f0)
            r2_m = r_pt * r_pt
            rinv_m = 1.0f0 / r_pt
            fa, ea = CP.cluster_pair_eval(ad_h, ad_h_data, nothing, Int32(1), Int32(2), r2_m, rinv_m, Val(true))
            ctx_m = SC.pair_context(hp, ad_h_data.inner, Int32(1))
            ins, fs, es = SC.pair_eval(hp, ad_h_data.inner, ctx_m, Int32(2), r2_m)
            @test fa === (ins ? fs : 0.0f0)
            @test ea === (ins ? es : 0.0f0)
            fr_a, er_a = CP.cluster_pair_restore(ad_h, ad_h_data, nothing, Int32(1), Int32(2), r2_m, rinv_m, 0.4f0, Val(true))
            @test fr_a === 0.4f0 * fa && er_a === 0.4f0 * ea
        end

        # 5d. Separate custom pair_cutoff < rmax resolution & keyword surfaces
        @test CP._resolve_pair_cutoff2(Float32, pf, nothing, 2.0) === Float32(1.5^2)
        @test CP._resolve_pair_cutoff2(Float32, pf, 0.85, 2.0) === Float32(0.85^2)
        @test CP._resolve_pair_cutoff2(Float32, blj, nothing, 1.2) === Float32(1.2^2)
        @test CP._resolve_pair_cutoff2(Float64, ad_m, nothing, 2.0) === Float64(Float32(1.2))^2
        @test_throws ArgumentError CP._resolve_pair_cutoff2(Float32, pf, -0.5, 2.0)
        # Verify enqueue_custom_energy_only! accepts `lst` kwarg and enqueue_build! accepts `save_ref` kwarg
        m_ce = first(methods(CP.enqueue_custom_energy_only!, Tuple{CP.ClusterPairEngine,Float64}))
        @test :lst in Base.kwarg_decl(m_ce) && :geom in Base.kwarg_decl(m_ce) && :step_data in Base.kwarg_decl(m_ce)
        m_eb = first(methods(CP.enqueue_build!, Tuple{CP.ClusterPairEngine,Any,Any,Any}))
        @test :save_ref in Base.kwarg_decl(m_eb)
        m_bl = first(methods(CP.build!, Tuple{CP.ClusterPairList,Any,Any,Any}))
        @test :save_ref in Base.kwarg_decl(m_bl)
    end

    @testset "6. Multi-Cutoff Masked Device CSR Edge Lists API & Constants" begin
        @test CP.CL_ERR_EDGE_CAPACITY == Int32(7)
        @test CP.CL_NEDGE == 25
        @test CP.CL_COUNT_LEN == 26
        @test CP.CL_LEN == 26
        @test isdefined(CP, :ClusterEdgeList)
        for fn in (:attach_edge_list!, :detach_edge_list!, :get_edge_list,
                   :resize_edge_list!, :enqueue_build_edges!, :enqueue_build_all_edges!)
            @test isdefined(CP, fn)
        end
        @test hasmethod(CP.attach_edge_list!, Tuple{CP.ClusterPairList{Float32},CP.ClusterEdgeList{Float32}})
        @test hasmethod(CP.detach_edge_list!, Tuple{CP.ClusterPairList,Symbol})
        @test hasmethod(CP.get_edge_list, Tuple{CP.ClusterPairList,Symbol})
        @test hasmethod(CP.resize_edge_list!, Tuple{CP.ClusterEdgeList,Integer})
        @test hasmethod(CP.enqueue_build_edges!, Tuple{CP.ClusterPairList{Float32},CP.ClusterEdgeList{Float32}})
        @test hasmethod(CP.enqueue_build_all_edges!, Tuple{CP.ClusterPairList})
    end
end
