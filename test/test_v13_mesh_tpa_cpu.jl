using Test
using ParticleDynamics
const ES = ParticleDynamics.Electrostatics
const DEF = ParticleDynamics.Definitions

# Host-side simulation of lockstep pair evaluation + shfl_xor_sync(0xffffffff, x, 1)
# matching `_tpa_weights` / `_tpa_stencil` in `src/electrostatics/mesh/SpreadP6.jl`.
function _sim_shfl_pair(a0::T, b0::T, a1::T, b1::T) where {T}
    return (a0, a1, b1, b0)
end

function _sim_tpa_weights(s::ES.ProlatePiecewiseStencil{4,T,M}, t1::T, t2::T, t3::T) where {T,M}
    off0 = Int32(M + 1); off1 = Int32(1)
    x0a, x0b = ES._pw_pair_val(s.tab, t1, off0, Val(M))
    x1a, x1b = ES._pw_pair_val(s.tab, t1, off1, Val(M))
    y0a, y0b = ES._pw_pair_val(s.tab, t2, off0, Val(M))
    y1a, y1b = ES._pw_pair_val(s.tab, t2, off1, Val(M))
    z0a, z0b = ES._pw_pair_val(s.tab, t3, off0, Val(M))
    z1a, z1b = ES._pw_pair_val(s.tab, t3, off1, Val(M))
    return _sim_shfl_pair(x0a, x0b, x1a, x1b),
           _sim_shfl_pair(y0a, y0b, y1a, y1b),
           _sim_shfl_pair(z0a, z0b, z1a, z1b)
end

function _sim_tpa_weights(s::ES.ProlatePiecewiseStencil{5,T,M}, t1::T, t2::T, t3::T) where {T,M}
    Mh = Int32(M ÷ 2)
    off0 = Int32(3) * Mh + Int32(1); off1 = Mh + Int32(1)
    x0a, x0b = ES._pw_pair_val(s.tab, t1, off0, Val(M))
    x1a, x1b = ES._pw_pair_val(s.tab, t1, off1, Val(M))
    y0a, y0b = ES._pw_pair_val(s.tab, t2, off0, Val(M))
    y1a, y1b = ES._pw_pair_val(s.tab, t2, off1, Val(M))
    z0a, z0b = ES._pw_pair_val(s.tab, t3, off0, Val(M))
    z1a, z1b = ES._pw_pair_val(s.tab, t3, off1, Val(M))
    x2 = ES._pw_center_val(s.tab, t1, Val(M))
    y2 = ES._pw_center_val(s.tab, t2, Val(M))
    z2 = ES._pw_center_val(s.tab, t3, Val(M))
    x0, x1, x3, x4 = _sim_shfl_pair(x0a, x0b, x1a, x1b)
    y0, y1, y3, y4 = _sim_shfl_pair(y0a, y0b, y1a, y1b)
    z0, z1, z3, z4 = _sim_shfl_pair(z0a, z0b, z1a, z1b)
    return (x0, x1, x2, x3, x4), (y0, y1, y2, y3, y4), (z0, z1, z2, z3, z4)
end

function _sim_tpa_weights(s::ES.ProlatePiecewiseStencil{6,T,M}, t1::T, t2::T, t3::T) where {T,M}
    off0 = Int32(2 * M + 1); off1 = Int32(M + 1); off2 = Int32(1)
    x0a, x0b = ES._pw_pair_val(s.tab, t1, off0, Val(M))
    x1a, x1b = ES._pw_pair_val(s.tab, t1, off1, Val(M))
    y0a, y0b = ES._pw_pair_val(s.tab, t2, off0, Val(M))
    y1a, y1b = ES._pw_pair_val(s.tab, t2, off1, Val(M))
    x2, x3 = ES._pw_pair_val(s.tab, t1, off2, Val(M))
    y2, y3 = ES._pw_pair_val(s.tab, t2, off2, Val(M))
    z0a, z0b = ES._pw_pair_val(s.tab, t3, off0, Val(M))
    z2a, z2b = ES._pw_pair_val(s.tab, t3, off2, Val(M))
    bz, vz, brz, vrz = ES._pw_sub_bin(t3, Val(M))
    z1 = ES._pw_eval_val(s.tab, off1 + bz, vz)
    z4 = ES._pw_eval_val(s.tab, off1 + brz, vrz)
    x0, x1, x4, x5 = _sim_shfl_pair(x0a, x0b, x1a, x1b)
    y0, y1, y4, y5 = _sim_shfl_pair(y0a, y0b, y1a, y1b)
    z0, z2, z3, z5 = _sim_shfl_pair(z0a, z0b, z2a, z2b)
    return (x0, x1, x2, x3, x4, x5), (y0, y1, y2, y3, y4, y5), (z0, z1, z2, z3, z4, z5)
end

function _sim_tpa_stencil(s::ES.ProlatePiecewiseStencil{4,T,M}, t1::T, t2::T, t3::T) where {T,M}
    off0 = Int32(M + 1); off1 = Int32(1)
    x0a, dx0a, x0b, dx0b = ES._pw_pair_both(s.tab, t1, off0, Val(M))
    x1a, dx1a, x1b, dx1b = ES._pw_pair_both(s.tab, t1, off1, Val(M))
    y0a, dy0a, y0b, dy0b = ES._pw_pair_both(s.tab, t2, off0, Val(M))
    y1a, dy1a, y1b, dy1b = ES._pw_pair_both(s.tab, t2, off1, Val(M))
    z0a, dz0a, z0b, dz0b = ES._pw_pair_both(s.tab, t3, off0, Val(M))
    z1a, dz1a, z1b, dz1b = ES._pw_pair_both(s.tab, t3, off1, Val(M))
    return _sim_shfl_pair(x0a, x0b, x1a, x1b), _sim_shfl_pair(dx0a, dx0b, dx1a, dx1b),
           _sim_shfl_pair(y0a, y0b, y1a, y1b), _sim_shfl_pair(dy0a, dy0b, dy1a, dy1b),
           _sim_shfl_pair(z0a, z0b, z1a, z1b), _sim_shfl_pair(dz0a, dz0b, dz1a, dz1b)
end

function _sim_tpa_stencil(s::ES.ProlatePiecewiseStencil{5,T,M}, t1::T, t2::T, t3::T) where {T,M}
    Mh = Int32(M ÷ 2)
    off0 = Int32(3) * Mh + Int32(1); off1 = Mh + Int32(1)
    x0a, dx0a, x0b, dx0b = ES._pw_pair_both(s.tab, t1, off0, Val(M))
    x1a, dx1a, x1b, dx1b = ES._pw_pair_both(s.tab, t1, off1, Val(M))
    y0a, dy0a, y0b, dy0b = ES._pw_pair_both(s.tab, t2, off0, Val(M))
    y1a, dy1a, y1b, dy1b = ES._pw_pair_both(s.tab, t2, off1, Val(M))
    z0a, dz0a, z0b, dz0b = ES._pw_pair_both(s.tab, t3, off0, Val(M))
    z1a, dz1a, z1b, dz1b = ES._pw_pair_both(s.tab, t3, off1, Val(M))
    x2, dx2 = ES._pw_center_both(s.tab, t1, Val(M))
    y2, dy2 = ES._pw_center_both(s.tab, t2, Val(M))
    z2, dz2 = ES._pw_center_both(s.tab, t3, Val(M))
    x0, x1, x3, x4 = _sim_shfl_pair(x0a, x0b, x1a, x1b); dx0, dx1, dx3, dx4 = _sim_shfl_pair(dx0a, dx0b, dx1a, dx1b)
    y0, y1, y3, y4 = _sim_shfl_pair(y0a, y0b, y1a, y1b); dy0, dy1, dy3, dy4 = _sim_shfl_pair(dy0a, dy0b, dy1a, dy1b)
    z0, z1, z3, z4 = _sim_shfl_pair(z0a, z0b, z1a, z1b); dz0, dz1, dz3, dz4 = _sim_shfl_pair(dz0a, dz0b, dz1a, dz1b)
    return (x0, x1, x2, x3, x4), (dx0, dx1, dx2, dx3, dx4),
           (y0, y1, y2, y3, y4), (dy0, dy1, dy2, dy3, dy4),
           (z0, z1, z2, z3, z4), (dz0, dz1, dz2, dz3, dz4)
end

function _sim_tpa_stencil(s::ES.ProlatePiecewiseStencil{6,T,M}, t1::T, t2::T, t3::T) where {T,M}
    off0 = Int32(2 * M + 1); off1 = Int32(M + 1); off2 = Int32(1)
    x0a, dx0a, x0b, dx0b = ES._pw_pair_both(s.tab, t1, off0, Val(M))
    x1a, dx1a, x1b, dx1b = ES._pw_pair_both(s.tab, t1, off1, Val(M))
    y0a, dy0a, y0b, dy0b = ES._pw_pair_both(s.tab, t2, off0, Val(M))
    y1a, dy1a, y1b, dy1b = ES._pw_pair_both(s.tab, t2, off1, Val(M))
    x2, dx2, x3, dx3 = ES._pw_pair_both(s.tab, t1, off2, Val(M))
    y2, dy2, y3, dy3 = ES._pw_pair_both(s.tab, t2, off2, Val(M))
    z0a, dz0a, z0b, dz0b = ES._pw_pair_both(s.tab, t3, off0, Val(M))
    z2a, dz2a, z2b, dz2b = ES._pw_pair_both(s.tab, t3, off2, Val(M))
    bz, vz, brz, vrz = ES._pw_sub_bin(t3, Val(M))
    z1, dz1 = ES._pw_eval_both(s.tab, off1 + bz, vz, Val(M))
    z4, dz4_r = ES._pw_eval_both(s.tab, off1 + brz, vrz, Val(M))
    dz4 = -dz4_r
    x0, x1, x4, x5 = _sim_shfl_pair(x0a, x0b, x1a, x1b); dx0, dx1, dx4, dx5 = _sim_shfl_pair(dx0a, dx0b, dx1a, dx1b)
    y0, y1, y4, y5 = _sim_shfl_pair(y0a, y0b, y1a, y1b); dy0, dy1, dy4, dy5 = _sim_shfl_pair(dy0a, dy0b, dy1a, dy1b)
    z0, z2, z3, z5 = _sim_shfl_pair(z0a, z0b, z2a, z2b); dz0, dz2, dz3, dz5 = _sim_shfl_pair(dz0a, dz0b, dz2a, dz2b)
    return (x0, x1, x2, x3, x4, x5), (dx0, dx1, dx2, dx3, dx4, dx5),
           (y0, y1, y2, y3, y4, y5), (dy0, dy1, dy2, dy3, dy4, dy5),
           (z0, z1, z2, z3, z4, z5), (dz0, dz1, dz2, dz3, dz4, dz5)
end

struct _MockFixed64Matrix <: AbstractMatrix{Int64}
    data::Matrix{Int64}
    counts::Vector{Int32}
    scale::Float32
    inv_scale::Float64
end
Base.size(m::_MockFixed64Matrix) = size(m.data)
Base.getindex(m::_MockFixed64Matrix, i::Int) = m.data[i]
Base.setindex!(m::_MockFixed64Matrix, v, i::Int) = (m.data[i] = v)

@testset "v1.3 Batch 2: Reciprocal Mesh TPA, Two-Tile P5, Direct fc_i64 & B4 Window (CPU)" begin
    @testset "1. Shared ProlatePiecewiseStencil Pair-LUT Parity (P = 4, 5, 6; B2 & B4)" begin
        # Allow <= 2 ULPs across LLVM FMA-contraction differences between inlined scalar & pair-LUT sites.
        _tpa_eq(a::NTuple{N,T}, b::NTuple{N,T}) where {N,T} =
            all(i -> abs(a[i] - b[i]) <= T(2) * eps(max(abs(a[i]), abs(b[i]), floatmin(T))), 1:N)
        taus64 = collect(range(-0.5, 0.5; length=37))
        for (w, T, deg) in (
            (ES.B2ProlateWindow(4, 1e-4; degree=:cubic),   Float32, :cubic),
            (ES.B2ProlateWindow(5, 1e-4; degree=:cubic),   Float32, :cubic),
            (ES.B2ProlateWindow(6, 1e-5; degree=:cubic),   Float32, :cubic),
            (ES.B2ProlateWindow(4, 1e-4; degree=:quintic), Float32, :quintic),
            (ES.B2ProlateWindow(5, 1e-5; degree=:quintic), Float64, :quintic),
            (ES.B2ProlateWindow(6, 1e-6; degree=:quintic), Float64, :quintic),
        )
            st = ES.host_piecewise_stencil(w, T; degree=deg)
            for idx in eachindex(taus64)
                t1 = T(taus64[idx])
                t2 = T(taus64[mod1(idx + 11, length(taus64))])
                t3 = T(taus64[mod1(idx + 23, length(taus64))])
                w1, w2, w3 = _sim_tpa_weights(st, t1, t2, t3)
                @test _tpa_eq(w1, ES._pw_weights_tau(st, t1))
                @test _tpa_eq(w2, ES._pw_weights_tau(st, t2))
                @test _tpa_eq(w3, ES._pw_weights_tau(st, t3))

                sw1, dsw1, sw2, dsw2, sw3, dsw3 = _sim_tpa_stencil(st, t1, t2, t3)
                rw1, rdw1 = ES._pw_stencil_tau(st, t1)
                rw2, rdw2 = ES._pw_stencil_tau(st, t2)
                rw3, rdw3 = ES._pw_stencil_tau(st, t3)
                @test _tpa_eq(sw1, rw1) && _tpa_eq(dsw1, rdw1)
                @test _tpa_eq(sw2, rw2) && _tpa_eq(dsw2, rdw2)
                @test _tpa_eq(sw3, rw3) && _tpa_eq(dsw3, rdw3)
            end
        end
        # B4ProlateWindow (septic NTuple{8,T}) for P = 6 in both Float32 and Float64.
        for T in (Float32, Float64)
            st = ES.host_piecewise_stencil(ES.B4ProlateWindow(6, 1e-5), T)
            for idx in 1:5:length(taus64)
                t1 = T(taus64[idx]); t2 = T(taus64[mod1(idx + 7, length(taus64))]); t3 = T(taus64[mod1(idx + 19, length(taus64))])
                w1, w2, w3 = _sim_tpa_weights(st, t1, t2, t3)
                @test _tpa_eq(w1, ES._pw_weights_tau(st, t1))
                @test _tpa_eq(w2, ES._pw_weights_tau(st, t2))
                @test _tpa_eq(w3, ES._pw_weights_tau(st, t3))
                sw1, dsw1, sw2, dsw2, sw3, dsw3 = _sim_tpa_stencil(st, t1, t2, t3)
                rw1, rdw1 = ES._pw_stencil_tau(st, t1)
                rw2, rdw2 = ES._pw_stencil_tau(st, t2)
                rw3, rdw3 = ES._pw_stencil_tau(st, t3)
                @test _tpa_eq(sw1, rw1) && _tpa_eq(dsw1, rdw1)
                @test _tpa_eq(sw2, rw2) && _tpa_eq(dsw2, rdw2)
                @test _tpa_eq(sw3, rw3) && _tpa_eq(dsw3, rdw3)
            end
        end
        # BSplineStencil{6} closed-form Horner + pair-shuffle parity vs BSplineWindows.window_stencil (F32 & F64).
        for (T, tol) in ((Float32, 2.0f-7), (Float64, 1.0e-14))
            st6 = ES.BSplineStencil{6}()
            for u64 in range(0.0, 15.999; length=41)
                u = T(u64)
                _, w_ref, dw_ref = ES.window_stencil(st6, u)
                a0, a1, a2 = ES._bspline6_half_val(u, true)
                b0, b1, b2 = ES._bspline6_half_val(u, false)
                w_val = (a0, a1, a2, b2, b1, b0)
                va0, va1, va2, da0, da1, da2 = ES._bspline6_half_both(u, true)
                vb0, vb1, vb2, db0, db1, db2 = ES._bspline6_half_both(u, false)
                w_both = (va0, va1, va2, vb2, vb1, vb0)
                dw_both = (da0, da1, da2, db2, db1, db0)
                @test w_val === w_both
                @test maximum(abs.(ES._weights_tpa1(st6, u) .- w_ref)) <= tol
                @test maximum(abs.(ES._weights_p6_tpa1(st6, u) .- w_ref)) <= tol
                wt1, dwt1 = ES._stencil_tpa1(st6, u)
                @test maximum(abs.(wt1 .- w_ref)) <= tol && maximum(abs.(dwt1 .- dw_ref)) <= tol
                @test maximum(abs.(w_val .- w_ref)) <= tol
                @test maximum(abs.(dw_both .- dw_ref)) <= tol
                @test abs(sum(w_val) - one(T)) <= 4 * tol
                @test abs(sum(dw_both)) <= 4 * tol
            end
        end
    end

    @testset "2. Z-Plane Partitioning (_zslice_bounds) & XY Rotation (_rot_tpa_xy)" begin
        for P in (4, 5, 6), TPA in (2, 4)
            covered = Int[]
            for sub in Int32(0):Int32(TPA - 1)
                lo, hi = ES._zslice_bounds(Val(P), Val(TPA), sub)
                @test Int32(0) <= lo <= hi <= Int32(P - 1)
                append!(covered, collect(Int(lo):Int(hi)))
            end
            @test sort(covered) == collect(0:(P - 1))
            @test length(covered) == P
        end
        for P in (4, 5, 6)
            w1 = ntuple(j -> Float32(10 + j), Val(P))
            w2 = ntuple(j -> Float32(20 + j), Val(P))
            nx = Int32(11)
            for atom_w in Int32(0):Int32(15)
                w1_r, xoff, w2_r, yoff = ES._rot_tpa_xy(Val(P), atom_w, nx, w1, w2)
                @test sort(collect(xoff)) == collect(Int32(0):Int32(P - 1))
                @test sort(collect(yoff)) == [Int32(j) * nx for j in 0:(P - 1)]
                for k in 1:P
                    @test w1_r[k] == w1[Int(xoff[k]) + 1]
                    @test w2_r[k] == w2[Int(yoff[k] ÷ nx) + 1]
                end
            end
        end
    end

    @testset "3. Dynamic TPA Gate & Conservative 0%-OVF Tier Selection" begin
        # Tier 0 (1024, 4 KiB) selected on compact PME/Bulk geometries (0% OVF headroom):
        @test ES._single_mesh_cap_f32(4, 23558, 27, 27, 27) == ES.MESH_TINY_TILE_CAP_F32    # DHFR PME P4 (v=310)
        @test ES._single_mesh_cap_f32(5, 23558, 27, 27, 27) == ES.MESH_TINY_TILE_CAP_F32    # DHFR PME P5 (v=469, max=900)
        @test ES._single_mesh_cap_f32(4, 23558, 36, 36, 36) == ES.SPREAD_P4_SMALL_TILE_CAP_F32
        # DHFR LJPME P5 (36³, v=735, max=1452) -> 1536 (0% OVF); P6 (36³, v=1007, max=1872) -> 2560 (0% OVF)!
        @test ES._single_mesh_cap_f32(5, 23558, 36, 36, 36) == ES.SPREAD_P4_TILE_CAP_F32
        @test ES._single_mesh_cap_f32(6, 23558, 36, 36, 36) == ES.SPREAD_P6_TILE_CAP_F32
        # Actual nvox_act selection enforces 15% p95-to-max headroom (<= 0.85 * cap):
        @test ES._single_mesh_cap_f32(4, 4096, 36, 36, 36, 820.0) == ES.MESH_TINY_TILE_CAP_F32
        @test ES._single_mesh_cap_f32(5, 23558, 64, 64, 64, 1020.0) == ES.SPREAD_P4_SMALL_TILE_CAP_F32
        @test ES._single_mesh_cap_f32(5, 23558, 64, 64, 64, 1200.0) == ES.SPREAD_P4_TILE_CAP_F32
        @test ES._single_mesh_cap_f32(5, 23558, 64, 64, 64, 1500.0) == ES.SPREAD_P4_LARGE_TILE_CAP_F32
        @test ES._single_mesh_cap_f32(5, 23558, 64, 64, 64, 1750.0) == ES.SPREAD_TILE_CAP_F32
        @test ES._single_mesh_cap_f32(6, 23558, 64, 64, 64, 2100.0) == ES.SPREAD_P6_TILE_CAP_F32

        # Hardware-general TPA gate: 64-thr TPA1 for normal/large ns (> 2*nsm);
        # TPA2 for low-ns wave-underfilled (<= 2*nsm); TPA4 only for P=4 && ns <= nsm (0% z-plane imbalance).
        # RTX 3090-like (nsm = 82 -> 2*nsm = 164):
        @test ES._select_single_mesh_tpa(4, 64, 1024, 4, 82, 1536, 65536, 102400) == 4   # Bulk 4k P4 (ns=64 <= 82)
        @test ES._select_single_mesh_tpa(5, 64, 1024, 4, 82, 1536, 65536, 102400) == 2   # Bulk 4k P5 (avoid 2:1:1:1 idle)
        @test ES._select_single_mesh_tpa(5, 150, 1536, 4, 82, 1536, 65536, 102400) == 2  # Slab 2.7k (ns=150 <= 164)
        @test ES._select_single_mesh_tpa(5, 369, 1024, 4, 82, 1536, 65536, 102400) == 1  # DHFR (ns=369 > 164 -> TPA1!)
        @test ES._select_single_mesh_tpa(5, 1563, 1536, 4, 82, 1536, 65536, 102400) == 1 # Water 100k -> TPA1!
        # T4-like (nsm = 40 -> 2*nsm = 80):
        @test ES._select_single_mesh_tpa(4, 32, 1024, 4, 40, 1024, 65536, 65536) == 4
        @test ES._select_single_mesh_tpa(5, 64, 1024, 4, 40, 1024, 65536, 65536) == 2
        @test ES._select_single_mesh_tpa(5, 100, 1024, 4, 40, 1024, 65536, 65536) == 1
        # A100-like (nsm = 108 -> 2*nsm = 216):
        @test ES._select_single_mesh_tpa(5, 200, 1024, 4, 108, 2048, 65536, 167936) == 2
        @test ES._select_single_mesh_tpa(5, 250, 1024, 4, 108, 2048, 65536, 167936) == 1
        # Float64 always uses 64-thr TPA1; 7-arg compat wrapper matches P=5.
        @test ES._select_single_mesh_tpa(4, 64, 1331, 8, 82, 1536, 65536, 102400) == 1
        @test ES._select_single_mesh_tpa(64, 1024, 4, 82, 1536, 65536, 102400) == 2
        @test ES._select_single_mesh_tpa(369, 1024, 4, 82, 1536, 65536, 102400) == 1
    end

    @testset "4. Dual TPA2 Wave-Underfill Gate, Conservative CAP, Actual-BBox Slab & DR Guard" begin
        # Dual TPA2 strictly restricted to low-ns wave-underfilled Float32 launches (ns <= 2*nsm):
        @test ES._use_dual_tpa2(43, Float32, 82)    # Slab 2,700 (ns_est=43 <= 164)
        @test ES._use_dual_tpa2(150, Float32, 82)   # Slab actual ns=150 <= 164
        @test !ES._use_dual_tpa2(369, Float32, 82)  # DHFR -> 64-thr compacted DualSpreadP56/DualGatherP56!
        @test !ES._use_dual_tpa2(1563, Float32, 82) # Water 100k -> 64-thr compacted!
        @test !ES._use_dual_tpa2(64, Float64, 82)   # Float64 -> 64-thr compacted!

        # Two-tile P = 4, 5 only when guaranteed 0%-OVF (nvox_act <= 0.85 * 1280 = 1088 F32, <= 850 F64):
        @test ES._dual_mesh_mode_cap(4, Float32, 23558, 64, 64, 64, 850.0) == (:two_tile, 1024)
        @test ES._dual_mesh_mode_cap(5, Float32, 23558, 64, 64, 64, 1050.0) == (:two_tile, 1280)
        @test ES._dual_mesh_mode_cap(5, Float32, 23558, 64, 64, 64, 1250.0) == (:seq_tpa2, 1536)
        @test ES._dual_mesh_mode_cap(5, Float32, 23558, 64, 64, 64, 1450.0) == (:seq_tpa2, 1792)
        @test ES._dual_mesh_mode_cap(5, Float32, 23558, 64, 64, 64, 1750.0) == (:seq_tpa2, 2197)
        @test ES._dual_mesh_mode_cap(6, Float32, 23558, 64, 64, 64, 850.0) == (:seq_tpa2, 1024)
        @test ES._dual_mesh_mode_cap(6, Float32, 23558, 64, 64, 64, 2100.0) == (:seq_tpa2, 2560)
        @test ES._dual_mesh_mode_cap(5, Float64, 4096, 36, 36, 36, 800.0) == (:two_tile, 1000)
        @test ES._dual_mesh_mode_cap(5, Float64, 4096, 36, 36, 36, 950.0) == (:seq_tpa2, 1331)
        @test ES._dual_mesh_mode_cap(6, Float64, 4096, 36, 36, 36, 800.0) == (:seq_tpa2, 1331)

        # Conservative 0%-OVF formula caps on DHFR/Water LJPME P5 (max discrete nvox=1452 <= 1536):
        @test ES._dual_mesh_mode_cap(5, Float32, 23558, 36, 36, 36) == (:seq_tpa2, 1536)
        @test ES._dual_mesh_mode_cap(5, Float32, 96000, 54, 54, 54) == (:seq_tpa2, 1536)
        @test ES._dual_mesh_mode_cap(6, Float32, 23558, 36, 36, 36) == (:seq_tpa2, 2560)

        # Slab 2,700 with 75% vacuum (3.0 x 3.0 x 12.0 nm, h = 0.125 nm -> K = (24, 24, 96)):
        # full-box density rejects SMEM for cap 1280/2197; actual sbh (+1 discretization margin/axis) unlocks SMEM!
        N_slab = 2700; box_slab = (3.0, 3.0, 12.0); K1, K2, K3 = 24, 24, 96; P = 5
        @test !ES._smem_mesh_dense(N_slab, K1, K2, K3, P, 1280)
        @test !ES._smem_mesh_dense(N_slab, K1, K2, K3, P, 2197)
        ns = cld(N_slab, 64)
        sbhx = fill(0.30f0, ns); sbhy = fill(0.30f0, ns); sbhz = fill(0.30f0, ns)
        sbhx[end] = 1.4f0; sbhy[end - 1] = NaN32
        nvox_sbh = ES._actual_bbox_nvox(sbhx, sbhy, sbhz, ns, box_slab..., K1, K2, K3, P)
        # Verify +1 discretization margin per axis: (2*0.30*24/3 + 5 + 1)^3 = 10.8^3 = 1259.712
        @test isapprox(nvox_sbh, (2.0 * 0.30 * 24.0 / 3.0 + 6.0)^3; rtol=1e-5)
        @test ES._smem_mesh_dense_bbox(N_slab, K1, K2, K3, P, 1536, nvox_sbh)
        @test ES._dual_mesh_mode_cap(5, Float32, N_slab, K1, K2, K3, nvox_sbh) == (:seq_tpa2, 1536)

        # 6-tuple bc unpacking + host _resolve_actual_nvox + fallthrough from all-zero sbh (packed C_8) to bc fallback!
        bcx = Float32.(range(0.2, 2.8; length=ns))
        bcy = Float32.(range(0.2, 2.8; length=ns))
        bcz = Float32.(range(4.5, 7.5; length=ns)) # occupied slab occupies only 3/12 = 25% of z
        bc6 = (bcx, bcy, bcz, sbhx, sbhy, sbhz)
        bc3_u, sbh3_u = ES._unpack_bc_sbh(bc6, nothing)
        @test length(bc3_u) == 3 && length(sbh3_u) == 3
        nvox_res = ES._resolve_actual_nvox(sbh3_u, bc3_u, Int32[ns], N_slab, box_slab, K1, K2, K3, P)
        @test isapprox(nvox_res, nvox_sbh; rtol=1e-12)
        nvox_bc = ES._resolve_actual_nvox(nothing, (bcx, bcy, bcz), Int32[ns], N_slab, box_slab, K1, K2, K3, P; allow_bc_fallback=true)
        @test nvox_bc !== nothing && nvox_bc < 2200.0
        # Packed C_8 has all-zero sbhx/y/z: _resolve_actual_nvox MUST fall through to allow_bc_fallback!
        z_sbh = (zeros(Float32, ns), zeros(Float32, ns), zeros(Float32, ns))
        nvox_fall = ES._resolve_actual_nvox(z_sbh, (bcx, bcy, bcz), Int32[ns], N_slab, box_slab, K1, K2, K3, P; allow_bc_fallback=true)
        @test nvox_fall !== nothing && isapprox(nvox_fall, nvox_bc; rtol=1e-12)
        @test ES._smem_mesh_dense_bbox(N_slab, K1, K2, K3, P, 2197, nvox_bc)
        # Uniform full-box distribution returns nothing from centroid fallback (focc >= 0.80).
        bcz_full = Float32.(range(0.05, 11.95; length=ns))
        @test ES._occupied_nvox_from_bc(bcx, bcy, bcz_full, ns, N_slab, box_slab..., K1, K2, K3, P) === nothing

        # Int32 SMEM dynamic-range guard preserved identically.
        @test ES._smem_i32_scale_ok(1.0f0, 0.5f0)
        @test ES._smem_i32_scale_ok(2048.0f0, 1.0f0)
        @test !ES._smem_i32_scale_ok(2049.0f0, 1.0f0)
        @test !ES._smem_i32_scale_ok(0.0f0, 1.0f0)
    end

    @testset "5. Direct Gather -> fc_i64 Fixed64 Helpers & Exported API Surface" begin
        raw = zeros(Int64, 64, 3)
        mock = _MockFixed64Matrix(zeros(Int64, 64, 3), zeros(Int32, 8), Float32(1 << 28), 2.0^-28)
        @test !ES._fc_has_counts(typeof(raw)) && !ES._fc_has_scale(typeof(raw))
        @test ES._fc_has_counts(typeof(mock)) && ES._fc_has_scale(typeof(mock))

        @test ES._resolve_fc_scale(raw, 0.0) == Float32(1 << 30)
        @test ES._resolve_fc_scale(raw, Float32(1 << 26)) == Float32(1 << 26)
        @test ES._resolve_fc_scale(mock, 0.0) == Float32(1 << 28)
        @test ES._resolve_fc_scale(mock, Float32(1 << 24)) == Float32(1 << 24)

        # Normal Float32 & Float64 conversion
        sc = Float32(1 << 30)
        @test ES._mesh_to_fixed64(mock, 1.25f0, sc) == round(Int64, 1.25f0 * sc)
        @test ES._mesh_to_fixed64(mock, -0.5, sc) == round(Int64, -0.5 * Float64(sc))
        @test mock.counts[ES._MESH_CL_ERR_IDX] == Int32(0)

        # Clamp & overflow latching (CL_ERR = 4)
        @test ES._mesh_to_fixed64(mock, 1.0f12, sc) == ES._MESH_FX64_CLAMP_I64
        @test mock.counts[ES._MESH_CL_ERR_IDX] == ES._MESH_CL_ERR_OVERFLOW
        @test ES._mesh_to_fixed64(raw, -1.0f12, sc) == -ES._MESH_FX64_CLAMP_I64

        # Non-finite latching (CL_ERR = 5) overrides overflow and returns 0
        @test ES._mesh_to_fixed64(mock, NaN32, sc) == Int64(0)
        @test mock.counts[ES._MESH_CL_ERR_IDX] == ES._MESH_CL_ERR_NONFINITE
        @test ES._mesh_to_fixed64(raw, Inf32, sc) == Int64(0)

        # Exported symbols & methods for mesh_gather_slot! and reciprocal_forces!
        @test isdefined(ES, :mesh_gather_slot!)
        @test isdefined(ES, :reciprocal_forces!)
        @test :mesh_gather_slot! in names(ES)
        @test :reciprocal_forces! in names(ES)
        @test !isempty(methods(ES.mesh_gather_slot!))
        @test !isempty(methods(ES.reciprocal_forces!))
        # Verify fc_out / fc_scale / sbh kwargs exist on mesh_gather!, dual_mesh_gather!, mesh_gather_slot!, reciprocal_forces!
        for fn in (ES.mesh_gather!, ES.dual_mesh_gather!, ES.mesh_gather_slot!, ES.reciprocal_forces!)
            kws = reduce(union, (Base.kwarg_decl(m) for m in methods(fn)); init=Symbol[])
            @test (:fc_out in kws) || (Symbol("kwargs...") in kws)
            @test (:fc_scale in kws) || (Symbol("kwargs...") in kws)
            @test (:sbh in kws) || (Symbol("kwargs...") in kws)
        end
    end

    @testset "6. Mixed-Precision Tr = Float64 -> T = Float32 Coordinate Wrapping" begin
        L = 4.25
        inv_L = 1.0 / L
        K = Int32(48)
        # Unwrapped coordinates 10^6 boxes away: naive Float32(x) loses fractional precision completely,
        # whereas `_grid_coord_mixed` and `_WrappedCoordVec` wrap in Float64 before casting to Float32.
        frac = 0.37125
        x_huge_pos = (1.0e6 + frac) * L
        x_huge_neg = (-5.0e5 + frac) * L
        u_ref = Float32(frac * Float64(K))
        @test abs(ES._grid_coord_mixed(x_huge_pos, inv_L, K, Float32) - u_ref) < 1.0f-4
        @test abs(ES._grid_coord_mixed(x_huge_neg, inv_L, K, Float32) - u_ref) < 1.0f-4
        @test ES._grid_coord_mixed(NaN, inv_L, K, Float32) == 0.0f0
        @test ES._grid_coord_mixed(Inf, inv_L, K, Float32) == 0.0f0

        # _grid_cell_mixed parity with _grid_cell_tpa1 for P = 4, 5, 6
        for P in (4, 5, 6)
            st = ES.host_piecewise_stencil(ES.B2ProlateWindow(P, 1e-4), Float32)
            x_small = frac * L
            b_ref, tau_ref = ES._grid_cell_tpa1(st, Float32(x_small), Float32(inv_L), K)
            b_mix, tau_mix = ES._grid_cell_mixed(st, x_huge_pos, inv_L, K, Float32)
            @test b_mix == b_ref
            @test abs(tau_mix - tau_ref) < 1.0f-4
        end

        # _WrappedCoordVec (compile-time DIM), _CastBoxVec, _adapt_line_coords, _adapt_line_box, _split_coord_matrix
        box64 = (4.25, 5.10, 6.30)
        rx64 = [x_huge_pos, x_huge_neg]
        ry64 = [(-2.0e5 + 0.125) * box64[2], (3.0e5 + 0.875) * box64[2]]
        rz64 = [(4.0e5 + 0.625) * box64[3], (-1.0e5 + 0.25) * box64[3]]
        rx_a, ry_a, rz_a = ES._adapt_line_coords(Float32, rx64, ry64, rz64, box64)
        @test eltype(rx_a) === Float32 && eltype(ry_a) === Float32 && eltype(rz_a) === Float32
        @test isapprox(rx_a[1], Float32(frac * box64[1]); atol=1.0f-5)
        @test isapprox(rx_a[2], Float32(frac * box64[1]); atol=1.0f-5)
        @test isapprox(ry_a[1], Float32(0.125 * box64[2]); atol=1.0f-5)
        @test isapprox(rz_a[2], Float32(0.25 * box64[3]); atol=1.0f-5)
        # Same-precision pass-through
        rx32 = Float32[1.0, 2.0]
        @test ES._adapt_line_coords(Float32, rx32, rx32, rx32, Float32.(box64)) === (rx32, rx32, rx32)
        @test ES._adapt_line_box(Float32, box64) === Float32.(box64)
        bvec64 = [4.25, 5.10, 6.30]
        bvec32 = ES._adapt_line_box(Float32, bvec64)
        @test eltype(bvec32) === Float32 && bvec32[2] == 5.10f0

        R = rand(10, 3)
        vx, vy, vz = ES._split_coord_matrix(R)
        @test vx == R[:, 1] && vy == R[:, 2] && vz == R[:, 3]
        @test_throws DimensionMismatch ES._split_coord_matrix(rand(10, 2))
    end

    @testset "7. B4ProlateWindow Whitelisting in ElectrostaticsSpec" begin
        for P in (6, 8), mode in (:c2_esp, :c2_esp_deconvolution)
            w = ES.B4ProlateWindow(P, 1e-4)
            for sp in (ES.FewestPSWFC2Split(1.0, ES.fewest_pswf_c2_coulomb_shape(1e-4)), ES.C2ProlateSplit(1.0, 12.0))
                spec = ES.ElectrostaticsSpec(; coulomb_prefactor=138.935458, real_cutoff=1.0,
                                             split=sp, window=w, mesh_spacing=0.125, influence=mode)
                @test spec.window isa ES.B4ProlateWindow
                mesh = ES.resolve_mesh(spec, (4.0, 4.0, 4.0))
                @test all(k >= P for k in mesh)
            end
            @test ES.window_resolved(w, Float64) && ES.window_resolved(w, Float32)
            dec = ES.window_deconvolution(w, 32)
            @test length(dec) == 32 && all(isfinite, dec)
        end
    end

    @testset "8. Kernel ABI & Hygiene Audit on SpreadGatherTPA.jl & DualTwoTileP5.jl" begin
        root = dirname(@__DIR__)
        for rel in ("src/electrostatics/mesh/SpreadGatherTPA.jl", "src/electrostatics/dual/DualTwoTileP5.jl",
                    "src/electrostatics/dual/DualGatherP56.jl")
            src = read(joinpath(root, rel), String)
            @test !occursin("@noinline", src)
            @test !occursin("CUDA.@atomic", src)
            ast = Meta.parseall(src)
            kernel_default_args = String[]
            gen_missing_inline = String[]
            function _walk(ex)
                ex isa Expr || return
                if ex.head === :function && !isempty(ex.args)
                    sig = ex.args[1]
                    while sig isa Expr && sig.head === :where
                        sig = sig.args[1]
                    end
                    if sig isa Expr && sig.head === :call
                        fname = string(sig.args[1])
                        if endswith(fname, "_kernel!")
                            for arg in sig.args[2:end]
                                if arg isa Expr && (arg.head === :kw || arg.head === :parameters)
                                    push!(kernel_default_args, fname)
                                end
                            end
                        end
                    end
                elseif ex.head === :macrocall && ex.args[1] == Symbol("@generated")
                    if !occursin("Expr(:meta, :inline)", string(ex)) && !occursin("_gen_tpa_xy_spread", string(ex))
                        push!(gen_missing_inline, string(ex.args[end]))
                    end
                end
                for a in ex.args
                    _walk(a)
                end
            end
            _walk(ast)
            @test isempty(kernel_default_args)
            @test isempty(gen_missing_inline)
        end
    end
end
