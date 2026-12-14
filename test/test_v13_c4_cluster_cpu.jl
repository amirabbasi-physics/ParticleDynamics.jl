module V13C4ClusterCPUChecks
using Test
using Random
using ParticleDynamics

const CP = ParticleDynamics.ClusterPairs
const DEFS = ParticleDynamics.Definitions
const NL = ParticleDynamics.NeighborLists
const WF = ParticleDynamics.Workflow

# ---------- CPU Oracles for C_4 1-Warp Bitonic Sort & 4x4 Warp Reductions ----------

function _cpu_bstep!(g::Vector{Int32}, k::Vector{Float32}, idx::Vector{Int32},
                     off::Int, keep_min_fn)
    n = length(g)
    g2 = copy(g); k2 = copy(k); i2 = copy(idx)
    for t in 0:(n - 1)
        p = t ⊻ off
        if CP._bitonic_less(g[t + 1], k[t + 1], idx[t + 1],
                            g[p + 1], k[p + 1], idx[p + 1]) ⊻ keep_min_fn(t)
            g2[t + 1] = g[p + 1]; k2[t + 1] = k[p + 1]; i2[t + 1] = idx[p + 1]
        end
    end
    copyto!(g, g2); copyto!(k, k2); copyto!(idx, i2)
end

function _cpu_bitonic_sort32!(g::Vector{Int32}, k::Vector{Float32}, idx::Vector{Int32})
    _cpu_bstep!(g, k, idx, 1, t -> ((t & 1) == 0) == ((t & 2) == 0))
    for off in (2, 1)
        _cpu_bstep!(g, k, idx, off, t -> ((t & off) == 0) == ((t & 4) == 0))
    end
    for off in (4, 2, 1)
        _cpu_bstep!(g, k, idx, off, t -> ((t & off) == 0) == ((t & 8) == 0))
    end
    for off in (8, 4, 2, 1)
        _cpu_bstep!(g, k, idx, off, t -> ((t & off) == 0) == ((t & 16) == 0))
    end
    for off in (16, 8, 4, 2, 1)
        _cpu_bstep!(g, k, idx, off, t -> (t & off) == 0)
    end
end

function _cpu_bitonic_sort4_octants!(g::Vector{Int32}, k::Vector{Float32}, idx::Vector{Int32})
    _cpu_bstep!(g, k, idx, 1, t -> ((t & 1) == 0) == ((t & 2) == 0))
    for off in (2, 1)
        _cpu_bstep!(g, k, idx, off, t -> (t & off) == 0)
    end
end

function _sim_c4_assign(ax::Vector{Float32}, ay::Vector{Float32}, az::Vector{Float32},
                        lj::Vector{Int32}, seg_zlj::Bool)
    n = length(ax)
    g = Int32[t < n ? Int32(0) : Int32(1) for t in 0:31]
    k = Float32[t < n ? ax[t + 1] : Inf32 for t in 0:31]
    orig = Int32[Int32(t) for t in 0:31]
    _cpu_bitonic_sort32!(g, k, orig)

    n0 = Int32((n + 1) >> 1); n1 = Int32(n) - n0
    g = Int32[t >= n ? Int32(2) : (t >= n0 ? Int32(1) : Int32(0)) for t in 0:31]
    k = Float32[t < n ? ay[orig[t + 1] + 1] : Inf32 for t in 0:31]
    _cpu_bitonic_sort32!(g, k, orig)

    q0 = (n0 + Int32(1)) >> Int32(1); q1 = n0 - q0
    q2 = (n1 + Int32(1)) >> Int32(1); q3 = n1 - q2
    g = Int32[t >= n ? Int32(4) :
              (t < q0 ? Int32(0) : (t < n0 ? Int32(1) : (t < n0 + q2 ? Int32(2) : Int32(3)))) for t in 0:31]
    k = Float32[t < n ? az[orig[t + 1] + 1] : Inf32 for t in 0:31]
    _cpu_bitonic_sort32!(g, k, orig)

    slots = Vector{Int32}(undef, 32)
    for t in Int32(0):Int32(31)
        oct = t >> Int32(2); r = t & Int32(3)
        ost, olen = CP._c4_octant_range(oct, n0, q0, q1, q2, q3)
        slots[t + 1] = r < olen ? orig[ost + r + 1] : Int32(-1)
    end
    if seg_zlj
        go = Int32[o < 0 ? Int32(2) : (Int32(1) - lj[o + 1]) for o in slots]
        ko = Float32[o < 0 ? Inf32 : az[o + 1] for o in slots]
        _cpu_bitonic_sort4_octants!(go, ko, slots)
    end
    return slots
end

# Exact brute-force periodic minimum squared distance between two Cartesian AABBs in a TriclinicBox3
function _oracle_aabb_min_dist2_tri(bt::DEFS.TriclinicBox3{Float64},
                                    c1::NTuple{3,Float64}, h1::NTuple{3,Float64},
                                    c2::NTuple{3,Float64}, h2::NTuple{3,Float64})
    best = Inf
    for kz in -2:2, ky in -2:2, kx in -2:2
        sx = kx * bt.ax + ky * bt.bx + kz * bt.cx
        sy = ky * bt.by + kz * bt.cy
        sz = kz * bt.cz
        dx = max(0.0, abs(c1[1] - c2[1] - sx) - (h1[1] + h2[1]))
        dy = max(0.0, abs(c1[2] - c2[2] - sy) - (h1[2] + h2[2]))
        dz = max(0.0, abs(c1[3] - c2[3] - sz) - (h1[3] + h2[3]))
        d2 = dx * dx + dy * dy + dz * dz
        d2 < best && (best = d2)
    end
    return best
end

@testset "v1.3 Batch 2: 4x4 C_4 Superclusters, Slimmed Build/Prune, Triclinic/Mixed, AutoTune & Nested Graphs" verbose=true begin

    @testset "1. C_4 Ownership, 1-Warp Bitonic Sort, Octant Packing & UInt16 Word-OR Math" begin
        # 1a. _owns_slot_pair_c4: irreflexive, antisymmetric, covers all n*(n-1)/2 pairs
        for nslots in (32, 64, 96)
            owned = 0
            for si in Int32(0):Int32(nslots - 1)
                @test !CP._owns_slot_pair_c4(si, si)
                for sj in (si + Int32(1)):Int32(nslots - 1)
                    a = CP._owns_slot_pair_c4(si, sj)
                    b = CP._owns_slot_pair_c4(sj, si)
                    @test a ⊻ b
                    owned += (a ? 1 : 0) + (b ? 1 : 0)
                end
            end
            @test owned == (nslots * (nslots - 1)) ÷ 2
        end

        # 1b. 1-warp 32-atom bitonic sort + _c4_octant_range across ALL n = 1..32
        rng = MersenneTwister(1304)
        for n in 1:32
            ax = rand(rng, Float32, n)
            ay = rand(rng, Float32, n)
            az = rand(rng, Float32, n)
            lj = Int32[rand(rng, Bool) ? Int32(1) : Int32(0) for _ in 1:n]
            for seg in (false, true)
                slots = _sim_c4_assign(ax, ay, az, lj, seg)
                live = filter(>=(Int32(0)), slots)
                @test length(live) == n
                @test sort(live) == collect(Int32(0):Int32(n - 1))
                # Every octant has <= 4 live atoms packed contiguously at front; if seg, LJ=1 before LJ=0
                for oct in 0:7
                    chunk = slots[(4 * oct + 1):(4 * oct + 4)]
                    seen_pad = false; seen_zlj = false
                    for o in chunk
                        if o < 0
                            seen_pad = true
                        else
                            @test !seen_pad
                            if seg
                                if lj[o + 1] == 0
                                    seen_zlj = true
                                else
                                    @test !seen_zlj
                                end
                            end
                        end
                    end
                end
            end
        end
        # Degenerate all-tied coordinates still produce exact bijection
        slots_tie = _sim_c4_assign(fill(0.5f0, 29), fill(0.5f0, 29), fill(0.5f0, 29), ones(Int32, 29), true)
        @test sort(filter(>=(Int32(0)), slots_tie)) == collect(Int32(0):Int32(28))

        # 1c. UInt16 32-bit aligned atomic-OR bit addressing covers all (x, k, ti, tj) cleanly
        for nex in (1, 4)
            words = zeros(UInt32, 4 * nex)
            u16_view = reinterpret(UInt16, words)
            seen_bits = Set{Tuple{Int,Int,Int,Int}}()
            for x in Int32(1):Int32(nex), k in Int32(0):Int32(7), ti in Int32(0):Int32(3), tj in Int32(0):Int32(3)
                idx16 = (x - Int32(1)) * Int32(8) + k + Int32(1)
                w32_idx = ((idx16 - Int32(1)) & ~Int32(1)) + Int32(1)
                @test isodd(w32_idx)
                sh16 = ((idx16 - Int32(1)) & Int32(1)) << Int32(4)
                bit32 = UInt32(1) << (sh16 + ti * Int32(4) + tj)
                wpos = ((w32_idx - Int32(1)) >> Int32(1)) + Int32(1)
                @test (words[wpos] & bit32) == UInt32(0)
                words[wpos] |= bit32
                push!(seen_bits, (Int(x), Int(k), Int(ti), Int(tj)))
            end
            @test length(seen_bits) == nex * 8 * 16
            @test all(==(typemax(UInt16)), u16_view)
        end
    end

    @testset "2. C_4 4x4 Checkerboard Half-Warp Mapping & Shuffle Reductions" begin
        # 2a. _c4_half_oct & _c4_half_mask exact bijection & 2x2x2 cube balance
        octs0 = Int[CP._c4_half_oct(Int32(b), Int32(0)) for b in 0:3]
        octs1 = Int[CP._c4_half_oct(Int32(b), Int32(1)) for b in 0:3]
        @test sort(vcat(octs0, octs1)) == collect(0:7)
        @test CP._c4_half_mask(UInt32(0xff), Int32(0)) == UInt32(0x0f)
        @test CP._c4_half_mask(UInt32(0xff), Int32(1)) == UInt32(0x0f)
        for m8 in UInt32(0):UInt32(255)
            h0 = CP._c4_half_mask(m8, Int32(0))
            h1 = CP._c4_half_mask(m8, Int32(1))
            for b in 0:3
                @test ((h0 >> b) & UInt32(1)) == ((m8 >> octs0[b + 1]) & UInt32(1))
                @test ((h1 >> b) & UInt32(1)) == ((m8 >> octs1[b + 1]) & UInt32(1))
            end
        end
        # Every face (x=0/1, y=0/1, z=0/1) has exactly 2 octants in each half-warp!
        for bit in (0, 1, 2), val in (0, 1)
            @test count(o -> ((o >> bit) & 1) == val, octs0) == 2
            @test count(o -> ((o >> bit) & 1) == val, octs1) == 2
        end

        # 2b. CPU simulation of _reduce3_c4_half (16-lane half-warp, 4 j-groups x 4 ti)
        #     and _reduce3_c4 (32-lane warp = two independent 16-lane half-warps)
        rng = MersenneTwister(4404)
        fx = randn(rng, Float32, 32); fy = randn(rng, Float32, 32); fz = randn(rng, Float32, 32)
        shfl_down(v, d) = [l + d <= 32 ? v[l + d] : v[l] for l in 1:32]
        shfl_up(v, d)   = [l - d >= 1  ? v[l - d] : v[l] for l in 1:32]

        # Simulate _reduce3_c4_half
        x1 = fx .+ shfl_down(fx, 1)
        y1 = fy .+ shfl_up(fy, 1)
        z1 = fz .+ shfl_down(fz, 1)
        x2 = [((l - 1) & 1) != 0 ? y1[l] : x1[l] for l in 1:32]
        x3 = x2 .+ shfl_down(x2, 2)
        z2 = z1 .+ shfl_up(z1, 2)
        out_half = [((l - 1) & 2) != 0 ? z2[l] : x3[l] for l in 1:32]
        for g in 0:7 # 8 groups of 4 lanes
            base = 4 * g
            @test isapprox(out_half[base + 1], sum(fx[(base + 1):(base + 4)]); rtol=1e-5)
            @test isapprox(out_half[base + 2], sum(fy[(base + 1):(base + 4)]); rtol=1e-5)
            @test isapprox(out_half[base + 3], sum(fz[(base + 1):(base + 4)]); rtol=1e-5)
        end
        # Simulate _reduce3_c4 (sums across both half-warps -> lanes 0..15)
        out_full = out_half .+ shfl_down(out_half, 16)
        for tj in 0:3
            b0 = 4 * tj; b1 = 16 + 4 * tj
            @test isapprox(out_full[b0 + 1], sum(fx[(b0 + 1):(b0 + 4)]) + sum(fx[(b1 + 1):(b1 + 4)]); rtol=1e-5)
            @test isapprox(out_full[b0 + 2], sum(fy[(b0 + 1):(b0 + 4)]) + sum(fy[(b1 + 1):(b1 + 4)]); rtol=1e-5)
            @test isapprox(out_full[b0 + 3], sum(fz[(b0 + 1):(b0 + 4)]) + sum(fz[(b1 + 1):(b1 + 4)]); rtol=1e-5)
        end
        # Simulate _reduce_i_c4 (sums stride-4 j-lanes onto ti = 0..3 inside each half-warp)
        ri1 = fx .+ shfl_down(fx, 8)
        ri2 = ri1 .+ shfl_down(ri1, 4)
        for h in 0:1, ti in 0:3
            ref = sum(fx[16 * h + 4 * tj + ti + 1] for tj in 0:3)
            @test isapprox(ri2[16 * h + ti + 1], ref; rtol=1e-5)
        end
    end

    @testset "3. _resolve_c_size Auto-Selection & list_c_size API" begin
        box_o = (4.0, 4.0, 4.0)
        box_t = DEFS.TriclinicBox3{Float64}(4.0, 4.0, 4.0, 0.8, 0.3, 0.4)
        @test CP._resolve_c_size(Float32, box_o, 0.45, 0.12, :auto) == Int32(4)
        @test CP._resolve_c_size(Float32, box_o, 0.55, 0.12, :auto) == Int32(4)
        @test CP._resolve_c_size(Float32, box_o, 0.56, 0.12, :auto) == Int32(8)
        @test CP._resolve_c_size(Float32, box_o, 0.70, 0.15, :auto) == Int32(8)
        @test CP._resolve_c_size(Float32, box_o, 0.90, 0.15, :auto) == Int32(8)
        @test CP._resolve_c_size(Float32, box_o, 1.15, 0.15, :auto) == Int32(8)
        @test CP._resolve_c_size(Float32, box_o, 1.25, 0.15, :auto) == Int32(8)
        @test CP._resolve_c_size(Float32, box_t, 0.50, 0.12, :auto) == Int32(4)
        @test CP._resolve_c_size(Float32, box_t, 0.70, 0.15, :auto) == Int32(8)
        @test CP._resolve_c_size(Float32, box_t, 0.90, 0.15, :auto) == Int32(8)
        @test CP._resolve_c_size(Float64, box_o, 0.45, 0.12, :auto) == Int32(8)
        @test CP._resolve_c_size(Float64, box_o, 0.90, 0.15, :auto) == Int32(8)
        @test CP._resolve_c_size(Float32, box_o, 0.90, 0.15, 4) == Int32(4)
        @test CP._resolve_c_size(Float32, box_o, 1.40, 0.15, 4) == Int32(4)
        @test CP._resolve_c_size(Float32, box_o, 0.45, 0.12, 8) == Int32(8)
        @test CP._resolve_c_size(Float32, box_o, 0.90, 0.15, 8) == Int32(8)
        @test CP._resolve_c_size(Float64, box_o, 0.90, 0.15, 8) == Int32(8)
        @test_throws ArgumentError CP._resolve_c_size(Float64, box_o, 0.90, 0.15, 4)
        @test_throws ArgumentError CP._resolve_c_size(Float32, box_o, 0.90, 0.15, 16)
        @test_throws ArgumentError CP._resolve_c_size(Float32, box_o, 0.90, 0.15, :invalid)
        @test isdefined(CP, :list_c_size)
        @test hasmethod(CP.list_c_size, Tuple{CP.ClusterPairList})
        @test hasmethod(CP.list_c_size, Tuple{CP.ClusterPairEngine})
    end

    @testset "4. Generic sort_groups_by_slot! (CPU Oracle, Ties, Custom center_fn, Overflow Buckets)" begin
        rng = MersenneTwister(9901)
        N = 200
        slot_of = Int32.(randperm(rng, N) .- 1)
        # Water-like 3-atom tuples (O, H1, H2)
        groups = NTuple{3,Int32}[(Int32(3k - 2), Int32(3k - 1), Int32(3k)) for k in 1:60]
        dst = similar(groups)
        perm = zeros(Int32, length(groups))
        keys = zeros(Int32, length(groups))

        res = CP.sort_groups_by_slot!(dst, groups, slot_of; keys_buf=keys, perm_buf=perm)
        @test res === dst
        @test issorted(keys)
        for k in eachindex(dst)
            @test dst[k] == groups[perm[k]]
            @test keys[k] == slot_of[dst[k][1]]
        end

        # In-place sort with custom center_fn (2nd atom) & explicit tmp_groups scratch
        g_in = copy(groups); g_tmp = similar(groups)
        CP.sort_groups_by_slot!(g_in, slot_of, g -> g[2]; tmp_groups=g_tmp)
        @test issorted([slot_of[g[2]] for g in g_in])
        @test sort(collect(g_in)) == sort(collect(groups))

        # Stability on ties + >32 groups in the same 32-slot bucket + out-of-range center
        tied_slots = zeros(Int32, 80)
        for i in 1:50; tied_slots[i] = Int32(10); end # 50 items sharing exact same slot -> >32 bucket
        for i in 51:80; tied_slots[i] = Int32(i % 7); end
        g_tied = NTuple{2,Int32}[(Int32(i), Int32(i)) for i in 1:80]
        p_tied = zeros(Int32, 80)
        CP.sort_groups_by_slot!(g_tied, tied_slots; perm_buf=p_tied)
        @test issorted([tied_slots[g[1]] for g in g_tied])
        # Ties preserve relative original order
        tie_ids = [g[2] for g in g_tied if tied_slots[g[1]] == Int32(10)]
        @test issorted(tie_ids) && length(tie_ids) == 50

        # Empty & dimension mismatch
        empty_g = NTuple{3,Int32}[]
        @test CP.sort_groups_by_slot!(empty_g, slot_of) === empty_g
        @test_throws DimensionMismatch CP.sort_groups_by_slot!(groups[1:10], groups, slot_of)
    end

    @testset "5. Triclinic ClusterPairs Geometry (_bbgap2_tri, _compute_entry_shift_tri, _mic_vec_box)" begin
        rng = MersenneTwister(7703)
        boxes = (
            DEFS.TriclinicBox3{Float64}(5.0, 5.2, 5.5, 0.0, 0.0, 0.0),          # orthorhombic
            DEFS.TriclinicBox3{Float64}(5.0, 5.0 * sqrt(3) / 2, 5.0, 2.5, 0.0, 0.0), # 60° hexagonal
            DEFS.TriclinicBox3{Float64}(5.4, 5.1, 5.6, 1.2, 0.7, -0.9),         # general monoclinic/triclinic
        )
        for bt in boxes
            gv = DEFS.triclinic_geom_vector(bt)
            gv32 = Float32.(gv)
            bt32 = DEFS.triclinic_box_from_geom(gv32, Float32)
            # 5a. Orthorhombic parity with _bbgap2_box(..., Val(false))
            if DEFS.is_orthorhombic(bt)
                for _ in 1:50
                    c1 = ntuple(_ -> 5.0 * rand(rng), 3); h1 = ntuple(_ -> 0.4 * rand(rng), 3)
                    c2 = ntuple(_ -> 5.0 * rand(rng), 3); h2 = ntuple(_ -> 0.4 * rand(rng), 3)
                    d_o = CP._bbgap2_box(c1..., h1..., c2..., h2..., 0.5 * bt.ax, 0.5 * bt.by, 0.5 * bt.cz, bt.ax, bt.by, bt.cz, gv, Val(false))
                    d_t = CP._bbgap2_tri(c1..., h1..., c2..., h2..., bt)
                    @test isapprox(d_t, d_o; atol=1e-12, rtol=1e-12)
                end
            end
            # 5b. Exact AABB gap parity vs brute-force 5x5x5 lattice oracle (ZERO missed pairs!)
            for _ in 1:150
                f1 = ntuple(_ -> rand(rng), 3); f2 = ntuple(_ -> rand(rng), 3)
                c1 = DEFS.frac_to_cart(bt, f1...); c2 = DEFS.frac_to_cart(bt, f2...)
                h1 = ntuple(_ -> 0.05 + 0.35 * rand(rng), 3)
                h2 = ntuple(_ -> 0.05 + 0.35 * rand(rng), 3)
                d_fast = CP._bbgap2_tri(c1..., h1..., c2..., h2..., bt)
                d_ref = _oracle_aabb_min_dist2_tri(bt, c1, h1, c2, h2)
                @test d_fast <= d_ref + 1e-11
                @test isapprox(d_fast, d_ref; atol=1e-10, rtol=1e-10)
            end
            # 5c. _compute_entry_shift_tri safety theorem: whenever sh < 27, fixed shift equals exact MIC
            rlist = 1.0f0; safe_pad = 1.15f0
            for _ in 1:120
                fS = ntuple(_ -> rand(rng), 3); fj = ntuple(_ -> rand(rng), 3)
                cS = Float32.(DEFS.frac_to_cart(bt, fS...))
                cj = Float32.(DEFS.frac_to_cart(bt, fj...))
                hS = Float32.(ntuple(_ -> 0.10 + 0.15 * rand(rng), 3))
                hj = Float32.(ntuple(_ -> 0.08 + 0.12 * rand(rng), 3))
                sh = CP._compute_entry_shift_tri(cS..., hS..., cj..., hj..., bt32, rlist, safe_pad)
                @test UInt32(0) <= sh <= UInt32(27)
                if sh < UInt32(27)
                    sv = CP._shift_vec_box(Float32, Int32(sh), gv32)
                    # Check 8 corner-like perturbed points inside each AABB
                    for _ in 1:8
                        p = ntuple(d -> cS[d] + hS[d] * Float32(2 * rand(rng) - 1), 3)
                        q = ntuple(d -> cj[d] + hj[d] * Float32(2 * rand(rng) - 1), 3)
                        dx_s = p[1] - (q[1] + sv[1]); dy_s = p[2] - (q[2] + sv[2]); dz_s = p[3] - (q[3] + sv[3])
                        r2_s = dx_s * dx_s + dy_s * dy_s + dz_s * dz_s
                        if r2_s < (rlist + 0.1f0)^2
                            dx_m, dy_m, dz_m = CP._mic_vec_box(Float32, p[1] - q[1], p[2] - q[2], p[3] - q[3], gv32)
                            r2_m = dx_m * dx_m + dy_m * dy_m + dz_m * dz_m
                            @test isapprox(r2_s, r2_m; atol=1e-4, rtol=1e-4)
                        end
                    end
                end
            end
        end
    end

    @testset "6. Mixed-Precision Bridges (_read_force F64 & _wrap_to_cluster_f32 F64->F32)" begin
        # 6a. _read_force preserves full Int64 fixed-point precision when read as Float64
        scale = Float64(CP.FIXED64_SCALE)
        inv_scale = inv(scale)
        exact_f = 1.2345678901234
        fi64 = Int64[round(Int64, exact_f * scale) 0 0]
        f64_out = CP._read_force(fi64, 1, 1, Float64)
        f32_out = CP._read_force(fi64, 1, 1, Float32)
        @test f64_out isa Float64 && f32_out isa Float32
        @test abs(f64_out - exact_f) < 1e-9 # tighter than Float32 eps (~1e-7)!
        @test abs(Float64(f32_out) - exact_f) < 1e-6

        fm32 = Float32[2.5f0 -1.25f0 0.75f0]
        @test CP._read_force(fm32, 1, 2, Float64) === -1.25

        # 6b. _wrap_to_cluster_f32 wraps far-drifted Float64 unwrapped coordinates accurately to Float32
        box_o = Float32[5.0f0, 5.5f0, 6.0f0]
        fcx, fcy, fcz = 0.4f0, 0.6f0, 0.3f0
        x_base, y_base, z_base = 2.13, 3.42, 1.91
        # Drift by ~2000 box lengths in Float64 (would lose ~1e-3 accuracy if truncated to Float32 first!)
        x_far = x_base + 2000.0 * 5.0
        y_far = y_base - 1750.0 * 5.5
        z_far = z_base + 1900.0 * 6.0
        xw, yw, zw = CP._wrap_to_cluster_f32(x_far, y_far, z_far, fcx, fcy, fcz, box_o, Val(false))
        @test xw isa Float32
        @test abs(Float64(xw) - x_base) < 2e-6
        @test abs(Float64(yw) - y_base) < 2e-6
        @test abs(Float64(zw) - z_base) < 2e-6

        # Same test on triclinic box with large integer lattice drift (k1, k2, k3)
        bt = DEFS.TriclinicBox3{Float64}(5.2, 4.9, 5.7, 1.1, 0.5, -0.8)
        gv = Float32.(DEFS.triclinic_geom_vector(bt))
        bt_f = DEFS.triclinic_box_from_geom(gv, Float64)
        fx0, fy0, fz0 = 0.45, 0.52, 0.38
        xb, yb, zb = DEFS.frac_to_cart(bt_f, fx0, fy0, fz0)
        xf, yf, zf = DEFS.frac_to_cart(bt_f, fx0 + 1500.0, fy0 - 1200.0, fz0 + 1800.0)
        xwt, ywt, zwt = CP._wrap_to_cluster_f32(xf, yf, zf, Float32(fx0), Float32(fy0), Float32(fz0), gv, Val(true))
        @test abs(Float64(xwt) - xb) < 5e-6
        @test abs(Float64(ywt) - yb) < 5e-6
        @test abs(Float64(zwt) - zb) < 5e-6
    end

    @testset "7. Physical AutoTune Skin (OU Diffusive Cage + Holonomic Constraints) & Triclinic PME" begin
        # 7a. _ou_cage_factor smoothness & asymptotics
        @test isapprox(WF._ou_cage_factor(prevfloat(1e-2)), WF._ou_cage_factor(1e-2); atol=1e-13)
        @test WF._ou_cage_factor(0.0) == 1.0
        @test isapprox(WF._ou_cage_factor(1e-6), 1.0 - 1e-6 / 3.0; rtol=1e-12)
        @test isapprox(WF._ou_cage_factor(100.0), 2.0 * (99.0 + exp(-100.0)) / 10000.0; rtol=1e-12)

        # 7b. Diffusive cage crossover reduces skin monotonically & hits diffusive sqrt(T) regime
        s_bal_20 = verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=20, max_sigma=1.0)
        s_bal_100 = verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=100, max_sigma=1.0)
        s_ou_100 = verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=100, max_sigma=1.0, tau_v=:auto)
        s_dens_100 = verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=100, max_sigma=1.0, density=0.85)
        @test isapprox(s_ou_100, s_dens_100; rtol=1e-12) # tau_v=:auto matches dense-fluid rho*=0.85
        @test 0.20 < (1.0 - s_ou_100 / s_bal_100) < 0.45 # 25-40% skin reduction!
        # Dilute gas limit (rho -> 0) recovers exact ballistic skin
        s_gas = verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=20, max_sigma=1.0, density=1e-7)
        @test isapprox(s_gas, s_bal_20; rtol=1e-5)
        # Strict monotonicity in tau_v (shorter tau_v => stronger caging => smaller skin)
        @test verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=60, tau_v=0.10) <
              verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=60, tau_v=0.30) <
              verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=60, tau_v=1e6)

        # 7c. Holonomic constrained-group COM + bounded libration margin (water & CH2/NH2)
        kT_nm = 0.008314462618 * 300.0
        dt_nm = 0.002
        s_naive_H = verlet_buffer_skin(kT=kT_nm, dt=dt_nm, min_mass=1.008, nstlist=40, max_sigma=0.3166)
        det_w = verlet_buffer_skin(kT=kT_nm, dt=dt_nm, min_mass=1.008, nstlist=40, max_sigma=0.3166,
                                   group_mass=18.015, libration_radius=0.095, tau_v=:auto, details=true)
        @test det_w.skin < 0.65 * s_naive_H # >35% reduction vs naive ballistic H!
        @test 0.0 < det_w.prune_buffer < det_w.skin
        @test det_w.tau_v !== nothing && det_w.tau_v > 0.0
        @test 0.0 < det_w.cage_factor < 1.0
        @test det_w.libration_margin > 0.0

        # Hard envelope cap bounds libration at tight tolerance (tol=1e-12)
        s_tight_con = verlet_buffer_skin(kT=kT_nm, dt=dt_nm, min_mass=1.008, nstlist=40, tol=1e-12,
                                         max_sigma=0.3166, group_mass=18.015, libration_radius=0.095)
        s_tight_com = verlet_buffer_skin(kT=kT_nm, dt=dt_nm, min_mass=18.015, nstlist=40, tol=1e-12,
                                         max_sigma=0.3166)
        @test s_tight_con <= s_tight_com + 4.0 * 0.095 + 1e-12

        # Heterogeneous constrained_groups (unconstrained heavy C + constrained CH2 + water)
        s_het = verlet_buffer_skin(kT=kT_nm, dt=dt_nm, min_mass=1.008, nstlist=40, max_sigma=0.34,
                                   tau_v=:auto,
                                   constrained_groups=[
                                       (12.011, 12.011, 0.0),
                                       (1.008, 14.027, 0.101),
                                       (atom_mass=1.008, group_mass=18.015, libration_radius=0.095),
                                   ])
        @test s_het < 0.65 * s_naive_H

        # 7d. Exact dimensional / unit-system invariance for OU cage + constrained groups
        for (gamma, alpha, beta) in ((10.0, 1.0, 1.0), (10.0, 1.0 / 4.184, 1.0), (2.5, 0.3, 4.0))
            dt_s = dt_nm * gamma * sqrt(beta / alpha)
            s_ref = verlet_buffer_skin(kT=kT_nm, dt=dt_nm, min_mass=1.008, nstlist=40, max_sigma=0.3166,
                                       density=33.4, group_mass=18.015, libration_radius=0.095)
            s_sc  = verlet_buffer_skin(kT=kT_nm * alpha, dt=dt_s, min_mass=1.008 * beta, nstlist=40,
                                       max_sigma=0.3166 * gamma, density=33.4 / (gamma^3),
                                       group_mass=18.015 * beta, libration_radius=0.095 * gamma)
            @test isapprox(s_sc, gamma * s_ref; rtol=1e-12)
        end

        # 7e. Argument validation & TriclinicBox3 in tune_pme_parameters
        @test_throws ArgumentError verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=10, tau_v=-0.5)
        @test_throws ArgumentError verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=10, tau_v=:bogus)
        @test_throws ArgumentError verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=10, tau_v=:auto)
        @test_throws ArgumentError verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=10, density=0.0)
        @test_throws ArgumentError verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=2.0, nstlist=10, group_mass=1.0)
        @test_throws ArgumentError verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=10, libration_radius=-0.1)
        @test_throws ArgumentError verlet_buffer_skin(kT=1.0, dt=0.005, min_mass=1.0, nstlist=10, constrained_groups=())

        bt_pme = DEFS.TriclinicBox3{Float64}(6.0, 6.0 * sqrt(3) / 2, 6.0, 3.0, 0.0, 0.0)
        q_pme = Float64[isodd(i) ? 0.5 : -0.5 for i in 1:6000]
        res_tri = tune_pme_parameters(bt_pme, 6000, q_pme; tol=5e-4, order=4, method=:c2_esp)
        @test res_tri.estimated_error <= 5e-4 + 1e-12
    end

    @testset "8. Nested Conditional Graph API & Batch 1 Empirical Invariant Guards" begin
        @test isdefined(NL, :nested_flag_conditional_graph)
        @test isdefined(NL, :_add_nested_maint_node!)
        @test isdefined(NL, :_nested_conditionals_supported)
        @test isdefined(NL, :_device_set_nested_maint_condition_kernel!)
        @test isdefined(NL, :_device_set_nested_both_conditions_kernel!)
        @test isdefined(NL, :_device_set_nested_maint_extra_kernel!)
        @test isdefined(NL, :_device_set_two_flag_conditions_kernel!)
        @test isdefined(NL, :_device_set_two_flag_extra_kernel!)
        @test NL._nested_conditionals_supported() isa Bool
        # flag_conditional_graph accepts nested & build_implies_prune kwargs
        kws = Base.kwarg_decl(first(methods(NL.flag_conditional_graph)))
        @test :nested in kws && :build_implies_prune in kws

        # Batch 1 regression guards (#231, #236, #242) + LOC caps on all new C_4 files
        repo_root = dirname(@__DIR__)
        for rel in ("src/clusterpairs/ListClusterC4.jl",
                    "src/clusterpairs/PairKernelsF32C4.jl",
                    "src/clusterpairs/PairKernelsCustomC4.jl")
            raw = read(joinpath(repo_root, rel), String)
            nlines = count(==('\n'), raw) + (isempty(raw) || endswith(raw, '\n') ? 0 : 1)
            @test nlines <= 680
        end
        eval_src = read(joinpath(repo_root, "src/clusterpairs/PairKernelsF32Eval.jl"), String)
        @test occursin("NF >= 10 || !MONO", eval_src)
        c4_src = read(joinpath(repo_root, "src/clusterpairs/PairKernelsF32C4.jl"), String)
        @test occursin("i_lj_bits", c4_src) && occursin("(r2 > 0.0f0) & (r2 < rc2)", c4_src)
        split_src = read(joinpath(repo_root, "src/clusterpairs/PairKernelsF32Split.jl"), String)
        @test occursin("tyj = Int32(ts[js])", split_src)
        lc4_src = read(joinpath(repo_root, "src/clusterpairs/ListClusterC4.jl"), String)
        @test !occursin("counts_c = CUDA.Const(counts)", lc4_src) && occursin("_warp_max(live ? r2i : 0.0f0)", lc4_src)
        @test isempty(Test.detect_ambiguities(ParticleDynamics; recursive=true))
    end
end
end
