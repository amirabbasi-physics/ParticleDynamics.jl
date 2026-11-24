module P1APairsESBaroGPUChecks

using Test
using CUDA
using Random
using LinearAlgebra
using StaticArrays
using ParticleDynamics

const PD  = ParticleDynamics
const Def = PD.Definitions
const NL  = PD.NeighborLists
const CP  = PD.ClusterPairs
const ES  = PD.Electrostatics
const SC  = PD.SimulationCore
const DE  = PD.DeviceEngine
const RWC = PD.RigidWaterConstraints
const CC  = PD.ConstraintClusters
const IG  = PD.InitGenerators
const PM  = DE

struct _DummyUnknownBond{T} <: Def.BondPotential{T} end

function _make_si_argon_coords(n::Int, a::Float64; seed::Int=11)
    rng = MersenneTwister(seed)
    L = n * a
    N = n^3
    X = Matrix{Float64}(undef, 3, N)
    idx = 0
    for ix in 0:n-1, iy in 0:n-1, iz in 0:n-1
        idx += 1
        X[1, idx] = (ix + 0.5) * a - 0.5 * L + 0.05 * a * randn(rng)
        X[2, idx] = (iy + 0.5) * a - 0.5 * L + 0.05 * a * randn(rng)
        X[3, idx] = (iz + 0.5) * a - 0.5 * L + 0.05 * a * randn(rng)
    end
    return X, (L, L, L)
end

function _host_lj_forces(X::Matrix{Float64}, box::NTuple{3,Float64}, eps::Float64, sig::Float64, rc::Float64)
    N = size(X, 2)
    F = zeros(3, N)
    U = 0.0
    rc2 = rc * rc
    s2 = sig * sig
    for i in 1:N-1, j in i+1:N
        dx = X[1, i] - X[1, j]; dx -= box[1] * round(dx / box[1])
        dy = X[2, i] - X[2, j]; dy -= box[2] * round(dy / box[2])
        dz = X[3, i] - X[3, j]; dz -= box[3] * round(dz / box[3])
        r2 = dx * dx + dy * dy + dz * dz
        if r2 > 0.0 && r2 < rc2
            sr2 = s2 / r2
            sr6 = sr2 * sr2 * sr2
            sr12 = sr6 * sr6
            f = 24.0 * eps * (2.0 * sr12 - sr6) / r2
            F[1, i] += f * dx; F[2, i] += f * dy; F[3, i] += f * dz
            F[1, j] -= f * dx; F[2, j] -= f * dy; F[3, j] -= f * dz
            U += 4.0 * eps * (sr12 - sr6)
        end
    end
    return F, U
end

function _host_switched_lj(r::Float64, sig::Float64, eps::Float64, rsw::Float64, rc::Float64, mode::Symbol)
    r < rc || return (0.0, 0.0)
    ir = 1.0 / r
    ir2 = ir * ir
    s2 = sig * sig
    s6 = s2 * s2 * s2
    c6 = 4.0 * eps * s6
    c12 = c6 * s6
    ir6 = ir2 * ir2 * ir2
    ir12 = ir6 * ir6
    if mode === :force_switch
        # GROMACS / Steinbach-Brooks C2 force switch for p=6 and p=12
        d_full = rc - rsw
        d2_f = d_full * d_full; d3_f = d2_f * d_full; d4_f = d2_f * d2_f
        A6 =  (10.0 * rc - 7.0 * rsw) / (rc^8 * d2_f)
        B6 = -(9.0 * rc - 7.0 * rsw) / (rc^8 * d3_f)
        C6 = (rc^-6) + 6.0 * (A6 * d3_f / 3.0 + B6 * d4_f / 4.0)
        A12 =  (16.0 * rc - 13.0 * rsw) / (rc^14 * d2_f)
        B12 = -(15.0 * rc - 13.0 * rsw) / (rc^14 * d3_f)
        C12 = (rc^-12) + 12.0 * (A12 * d3_f / 3.0 + B12 * d4_f / 4.0)
        if r <= rsw
            f_over_r = (12.0 * c12 * ir12 - 6.0 * c6 * ir6) * ir2
            u = c12 * (ir12 - C12) - c6 * (ir6 - C6)
        else
            d = r - rsw
            d2 = d * d; d3 = d2 * d; d4 = d2 * d2
            ds6 = 6.0 * (A6 * d2 + B6 * d3)
            ds12 = 12.0 * (A12 * d2 + B12 * d3)
            S6 = 6.0 * (A6 * d3 / 3.0 + B6 * d4 / 4.0) - C6
            S12 = 12.0 * (A12 * d3 / 3.0 + B12 * d4 / 4.0) - C12
            f_over_r = (c12 * (12.0 * ir12 * ir - ds12) - c6 * (6.0 * ir6 * ir - ds6)) * ir
            u = c12 * (ir12 + S12) - c6 * (ir6 + S6)
        end
        return (f_over_r, u)
    else
        # quintic Hermite potential switch
        u0 = c12 * ir12 - c6 * ir6
        f0_over_r = (12.0 * c12 * ir12 - 6.0 * c6 * ir6) * ir2
        if r <= rsw
            return (f0_over_r, u0)
        else
            t = (r - rsw) / (rc - rsw)
            sw = 1.0 - t^3 * (10.0 - 15.0 * t + 6.0 * t^2)
            dsw = -30.0 * t^2 * (1.0 - t)^2 / (rc - rsw)
            return (sw * f0_over_r - (dsw * ir) * u0, sw * u0)
        end
    end
end

@testset "Phase 1A: Neighbors, PairModels, ClusterPairs, ES/Disp, Constraints, Barostats, Build" begin

    @testset "1. Neighbors: SI NeighborAllocation, AllPairs validation, dynamic ws.geom & even-n stencil" begin
        # 1a. SI-unit NeighborAllocation (no 1e-6 floor)
        for T in (Float32, Float64)
            rc = T(3.4e-10)
            sk = T(0.6e-10)
            L  = T(2.0e-9)
            nb3 = NL._alloc_neighbor_matrix(T, 32, 3, (L, L, L), rc, sk, Int32(32))
            @test nb3.cell_size == rc + sk
            @test nb3.nx == Int32(floor(Int, Float64(L) / Float64(rc + sk)))
            @test nb3.nx >= Int32(3)
            nb2 = NL._alloc_neighbor_matrix(T, 32, 2, (L, L), rc, sk, Int32(32))
            @test nb2.cell_size == rc + sk
            @test nb2.nx >= Int32(3)
        end

        # 1b. AllPairsNeighbors validation
        rx = CUDA.zeros(Float32, 4); ry = CUDA.zeros(Float32, 4); rz = CUDA.zeros(Float32, 4)
        @test_throws ArgumentError NL.build_neighbors_allpairs!(rx, ry; box=(-5.0f0, 5.0f0), cutoff=1.0f0, cap=Int32(16), skin=0.2f0)
        @test_throws ArgumentError NL.build_neighbors_allpairs!(rx, ry; box=(5.0f0, 5.0f0), cutoff=-0.1f0, cap=Int32(16), skin=0.2f0)
        @test_throws ArgumentError NL.build_neighbors_allpairs!(rx, ry; box=(5.0f0, 5.0f0), cutoff=1.0f0, cap=Int32(16), skin=-0.1f0)
        @test_throws ArgumentError NL.build_neighbors_allpairs!(rx, ry; box=(3.0f0, 3.0f0), cutoff=2.0f0, cap=Int32(16), skin=0.2f0)
        @test_throws ArgumentError NL.build_neighbors_allpairs!(rx, ry, rz; box=(3.0f0, 3.0f0, 3.0f0), cutoff=2.0f0, cap=Int32(16), skin=0.2f0)
        ap_ok = NL.build_neighbors_allpairs!(rx, ry, rz; box=(5.0f0, 5.0f0, 5.0f0), cutoff=2.0f0, cap=Int32(16), skin=0.2f0)
        @test ap_ok isa NL.AllPairsNeighborMatrix{Float32}

        # 1c. Dynamic ws.geom for 2D cell-list, 2D allpairs, and 3D allpairs
        for (D, allpairs) in ((2, false), (2, true), (3, true))
            T = Float64
            box0 = ntuple(_ -> 10.0, D)
            ws = NL.DeviceNeighborWorkspace(T, 2, box0; cutoff=2.0, skin=0.4, cap=16, allpairs=allpairs)
            # Two atoms at x = -4.2 and x = +4.2: in L=10, MIC distance = 1.6 < 2.4 (neighbors);
            # wait, place at -3.5 and +3.5: in L=10, MIC distance = 3.0 > 2.4 (NOT neighbors).
            # Then shrink ws.geom dynamically to L=8.0 -> MIC distance = 1.0 < 2.4 (ARE neighbors)!
            r_init = D == 2 ? (CuArray([-3.5, 3.5]), CuArray([0.0, 0.0])) :
                              (CuArray([-3.5, 3.5]), CuArray([0.0, 0.0]), CuArray([0.0, 0.0]))
            refs = D == 2 ? (ws.list.rref_x, ws.list.rref_y) : (ws.list.rref_x, ws.list.rref_y, ws.list.rref_z)
            NL.request_device_rebuild!(ws, r_init)
            NL.decide_device_neighbors!(ws, r_init...)
            NL._device_rebuild!(ws, r_init, refs)
            @test Array(ws.list.counts) == Int32[0, 0]

            # Dynamically shrink ws.geom WITHOUT touching ws.box (simulating device barostat)
            copyto!(ws.geom, fill(8.0, D))
            NL.request_device_rebuild!(ws, r_init)
            NL.decide_device_neighbors!(ws, r_init...)
            NL._device_rebuild!(ws, r_init, refs)
            @test Array(ws.list.counts) == Int32[1, 1]
        end

        # 1d. Even-n opposite-cell stencil + S1 dynamic shrinkage fallback (3D)
        # Start with L=4.2, rl=1.0 -> nx=ny=nz=4 (even!), S=1 (cell width = 1.05 >= rl=1.0).
        # Shrink ws.geom dynamically to L=2.1 -> cell width = 0.525, rl*nx = 4.0 > L = 2.1,
        # reach = ceil(1.0 / 0.525) = 2 = nx ÷ 2!
        # Put particle 1 at x = -0.95 (cell 0) and particle 2 at x = +0.02 (cell 2 = opposite cell!).
        # Distance = 0.97 < rl = 1.0 -> MUST be found with NO duplicate!
        ws_even = NL.DeviceNeighborWorkspace(Float64, 2, (4.2, 4.2, 4.2); cutoff=0.8, skin=0.2, cap=16, allpairs=false)
        @test ws_even.list.nx == Int32(4)
        r_ev = (CuArray([-0.95, 0.02]), CuArray([0.0, 0.0]), CuArray([0.0, 0.0]))
        refs_ev = (ws_even.list.rref_x, ws_even.list.rref_y, ws_even.list.rref_z)
        copyto!(ws_even.geom, [2.1, 2.1, 2.1])
        NL.request_device_rebuild!(ws_even, r_ev)
        NL.decide_device_neighbors!(ws_even, r_ev...)
        NL._device_rebuild!(ws_even, r_ev, refs_ev)
        @test Array(ws_even.list.counts) == Int32[1, 1]

        # 1e. DenseNeighborCUDA & StencilNeighborCUDA boundary clamp (x == -L/2 - eps -> cx clamped to 0, no OOB)
        rx_b = CuArray(Float32[-5.0f0, prevfloat(-5.0f0), 5.0f0, nextfloat(5.0f0)])
        ry_b = CUDA.zeros(Float32, 4)
        rz_b = CUDA.zeros(Float32, 4)
        nb_d = NL.build_neighbors_dense!(rx_b, ry_b, rz_b; box=(10.0f0, 10.0f0, 10.0f0), cutoff=2.0f0, skin=0.5f0, cap=Int32(16))
        @test all(>=(Int32(0)), Array(nb_d.counts))
        nb_s = NL.build_neighbors_stencil!(rx_b, ry_b, rz_b; box=(10.0f0, 10.0f0, 10.0f0), rcut_particle=CUDA.fill(2.0f0, 4), skin=0.5f0, cap=Int32(16))
        @test all(>=(Int32(0)), Array(nb_s.counts))
    end

    @testset "2. PairModels: UniformWCA, PairMatrixSwitchedLJ F32 accuracy & early-return" begin
        # 2a. UniformWCA exact cbrt(2) in Float64
        wca64 = PM.UniformWCA(1.0, 1.5)
        @test wca64.rc2 == cbrt(2.0) * 1.5^2

        # 2b. Validation rc > rsw
        @test_throws ArgumentError PM.UniformSwitchedLJ(Float32, 1.0f0, 1.0f0, 2.5f0, 2.5f0, :force_switch)
        @test_throws ArgumentError PM.UniformSwitchedLJ(Float32, 1.0f0, 1.0f0, 3.0f0, 2.5f0, :potential_switch)
        @test_throws ArgumentError PM.build_switched_pair_table(
            Float32, fill(3.4f0, 1, 1), fill(0.2f0, 1, 1), fill(10.0f0, 1, 1), 10.0f0, :force_switch)

        # 2c. PairMatrixSwitchedLJ Float32 Ångström + large-rc accuracy (both precomputed table & 4-tuple fallback)
        for (sig, eps, rsw, rc) in ((3.4f0, 0.238f0, 10.0f0, 12.0f0), (100.0f0, 0.5f0, 320.0f0, 400.0f0))
            for (mode_sym, mode_int) in ((:force_switch, 1), (:potential_switch, 2))
                tbl = Array(PM.build_switched_pair_table(Float32, fill(sig, 1, 1), fill(eps, 1, 1), fill(rc, 1, 1), rsw, mode_sym))
                m = PM.PairMatrixSwitchedLJ{Float32,mode_int}(rsw, rsw * rsw)
                # CPU-callable pair_eval on both precomputed table and 4-tuple fallback
                ctx_tbl = (Int32[1], tbl)
                ctx_raw = (Int32[1], fill(sig, 1, 1), fill(eps, 1, 1), fill(rc, 1, 1))
                for frac in (0.6, 0.90, 0.95, 0.99)
                    r = Float32(frac * rc)
                    f_ref, u_ref = _host_switched_lj(Float64(r), Float64(sig), Float64(eps), Float64(rsw), Float64(rc), mode_sym)
                    inr1, f1, u1 = PM.pair_eval(m, ctx_tbl, Int32(1), Int32(1), r * r)
                    inr2, f2, u2 = PM.pair_eval(m, ctx_raw, Int32(1), Int32(1), r * r)
                    @test inr1 && inr2
                    @test isfinite(f1) && isfinite(u1) && isfinite(f2) && isfinite(u2)
                    @test isapprox(Float64(f1), f_ref; rtol=5e-4, atol=1e-12)
                    @test isapprox(Float64(u1), u_ref; rtol=5e-4, atol=1e-12)
                    @test isapprox(Float64(f2), f_ref; rtol=5e-4, atol=1e-12)
                    @test isapprox(Float64(u2), u_ref; rtol=5e-4, atol=1e-12)
                end
                # Early return for r2 == 0 and r2 >= rc2
                @test PM.pair_eval(m, ctx_tbl, Int32(1), Int32(1), 0.0f0) == (false, 0.0f0, 0.0f0)
                @test PM.pair_eval(m, ctx_tbl, Int32(1), Int32(1), (rc * 1.05f0)^2) == (false, 0.0f0, 0.0f0)
                @test PM.pair_eval(m, ctx_raw, Int32(1), Int32(1), 0.0f0) == (false, 0.0f0, 0.0f0)
                @test PM.pair_eval(m, ctx_raw, Int32(1), Int32(1), (rc * 1.05f0)^2) == (false, 0.0f0, 0.0f0)
            end
        end

        # 2d. Skin-shell early-return on UniformLJ / UniformWCA / UniformSwitchedLJ
        ulj = PM.UniformLJ(1.0f0, 1.0f0, 2.5f0^2, 0.0f0)
        @test PM.pair_eval(ulj, (), Int32(1), Int32(2), 0.0f0) == (false, 0.0f0, 0.0f0)
        @test PM.pair_eval(ulj, (), Int32(1), Int32(2), 7.0f0) == (false, 0.0f0, 0.0f0)
    end

    @testset "3. ClusterPairs: SI fixed64, NaN/overflow latch, r2==0, nstprune==0, WCA table, >256 types, detect_lb" begin
        # 3a. Scale-invariant detect_lb_table & _detect_lb_from_table in SI units
        sig_si = [3.4e-10, 3.8e-10]
        eps_si = [1.65e-21, 2.10e-21]
        S_lb = [0.5 * (sig_si[i] + sig_si[j]) for i in 1:2, j in 1:2]
        E_lb = [sqrt(eps_si[i] * eps_si[j]) for i in 1:2, j in 1:2]
        R_lb = fill(8.5e-10, 2, 2)
        @test CP.detect_lb_table(S_lb, E_lb, R_lb; T=Float64) !== nothing
        # Break LB mixing on off-diagonal: old atol=1e-12 falsely accepted this in SI!
        E_nonlb = copy(E_lb); E_nonlb[1, 2] = 0.5 * E_lb[1, 2]; E_nonlb[2, 1] = E_nonlb[1, 2]
        @test CP.detect_lb_table(S_lb, E_nonlb, R_lb; T=Float64) === nothing
        pt_lb = CP.lj_type_table(S_lb, E_lb, R_lb; T=Float64)
        pt_nonlb = CP.lj_type_table(S_lb, E_nonlb, R_lb; T=Float64)
        @test CP._detect_lb_from_table(pt_lb, 2; T=Float64) !== nothing
        @test CP._detect_lb_from_table(pt_nonlb, 2; T=Float64) === nothing

        # 3b-3d: Exercise ClusterPairEngine adaptive :fixed64, latches, and r2==0 directly
        prev_cm_cp = CP.CELL_MATRIX[]
        CP.CELL_MATRIX[] = false
        try
        # 3b. Adaptive :fixed64 at SI force magnitude (~1e-10 N in Float32, where 2^30 rounds forces to 0!)
        #     + exact SI Argon (σ=3.4e-10 m, ε=1.65e-21 J) in Float64
        X_f32s, box_f32s = _make_si_argon_coords(4, 1.5e-2)
        N_si = size(X_f32s, 2)
        st_si_f32 = SC.build_simulation(; N=N_si, box=Float32.(box_f32s), cutoff=2.5f-2, skin=3.0f-3,
            epsilon=1.0f-12, sigma=1.0f-2, temperature=0.0f0, dt=1.0f-6, precision=:f32,
            nonbonded=:lj, nonbonded_backend=:cluster, force_accumulation=:float32, spatial_reorder=false)
        st_si_f64 = SC.build_simulation(; N=N_si, box=Float32.(box_f32s), cutoff=2.5f-2, skin=3.0f-3,
            epsilon=1.0f-12, sigma=1.0f-2, temperature=0.0f0, dt=1.0f-6, precision=:f32,
            nonbonded=:lj, nonbonded_backend=:cluster, force_accumulation=:fixed64, spatial_reorder=false)
        for st in (st_si_f32, st_si_f64)
            copyto!(st.rx, Float32.(X_f32s[1, :])); copyto!(st.ry, Float32.(X_f32s[2, :])); copyto!(st.rz, Float32.(X_f32s[3, :]))
            SC.invalidate_forces!(st)
        end
        SC.evaluate_forces_into_f!(st_si_f32, true)
        SC.evaluate_forces_into_f!(st_si_f64, true)
        eng_si = st_si_f64.cluster
        @test eng_si isa CP.ClusterPairEngine
        @test eng_si.fixed_scale > Float32(1 << 30)
        @test ispow2(Float64(eng_si.fixed_scale))
        F_ref_si, U_ref_si = _host_lj_forces(Float64.(Float32.(X_f32s)), Float64.(Float32.(box_f32s)), Float64(1.0f-12), Float64(1.0f-2), Float64(2.5f-2))
        F_si_f64 = vcat(Array(st_si_f64.fx)', Array(st_si_f64.fy)', Array(st_si_f64.fz)')
        @test maximum(abs.(F_si_f64 .- F_ref_si)) / maximum(abs.(F_ref_si)) < 1e-4
        @test isapprox(sum(Array(st_si_f64.Epot)), U_ref_si; rtol=1e-4)

        # Full SI Argon (σ=3.4e-10 m, ε=1.65e-21 J) in Float64
        X_ar, box_ar = _make_si_argon_coords(4, 5.2e-10)
        st_ar64 = SC.build_simulation(; N=size(X_ar, 2), box=box_ar, cutoff=8.5e-10, skin=1.0e-10,
            epsilon=1.65e-21, sigma=3.4e-10, temperature=0.0, dt=1.0e-15, precision=:f64,
            nonbonded=:lj, nonbonded_backend=:cluster, spatial_reorder=false)
        copyto!(st_ar64.rx, X_ar[1, :]); copyto!(st_ar64.ry, X_ar[2, :]); copyto!(st_ar64.rz, X_ar[3, :])
        SC.invalidate_forces!(st_ar64)
        SC.evaluate_forces_into_f!(st_ar64, true)
        F_ar_ref, U_ar_ref = _host_lj_forces(X_ar, box_ar, 1.65e-21, 3.4e-10, 8.5e-10)
        F_ar_gpu = vcat(Array(st_ar64.fx)', Array(st_ar64.fy)', Array(st_ar64.fz)')
        @test maximum(abs.(F_ar_gpu .- F_ar_ref)) / maximum(abs.(F_ar_ref)) < 1e-11
        @test isapprox(sum(Array(st_ar64.Epot)), U_ar_ref; rtol=1e-11)

        # Standard scale keeps exact 2^30
        st_std = SC.build_simulation(; N=64, box=(6.0f0, 6.0f0, 6.0f0), cutoff=2.0f0, skin=0.3f0,
            epsilon=1.0f0, sigma=1.0f0, temperature=0.0f0, dt=0.002f0, precision=:f32,
            nonbonded=:lj, nonbonded_backend=:cluster, force_accumulation=:fixed64, spatial_reorder=false)
        SC._cluster_engine!(st_std)
        @test st_std.cluster.fixed_scale === Float32(1 << 30)

        # 3c. :fixed64 finite overflow latch & non-finite NaN latch
        # Finite overlap (r = 0.05 -> f ~ 3.93e18, |f|*2^30 > 9e18): latches CL_ERR_FIXED64_OVERFLOW, keeps finite antisymmetric forces
        st_ov = SC.build_simulation(; N=2, box=(6.0f0, 6.0f0, 6.0f0), cutoff=1.5f0, skin=0.2f0,
            epsilon=1.0f0, sigma=1.0f0, temperature=0.0f0, dt=0.001f0, precision=:f32,
            nonbonded=:lj, nonbonded_backend=:cluster, force_accumulation=:fixed64, spatial_reorder=false)
        copyto!(st_ov.rx, Float32[0.0, 0.05]); copyto!(st_ov.ry, Float32[0.0, 0.0]); copyto!(st_ov.rz, Float32[0.0, 0.0])
        SC.invalidate_forces!(st_ov)
        SC.evaluate_forces_into_f!(st_ov, false)
        fx_ov = Array(st_ov.fx)
        @test all(isfinite, fx_ov) && fx_ov[1] < 0.0f0 && fx_ov[2] > 0.0f0 && fx_ov[1] == -fx_ov[2]
        @test Array(st_ov.cluster.list.counts)[CP.CL_ERR] == CP.CL_ERR_FIXED64_OVERFLOW

        # Non-finite (Inf32 from r = 1e-4 -> (1/r)^12 overflows Float32): latches CL_ERR_FIXED64_NONFINITE and scatters NaN (NOT 0.0!)
        st_nf = SC.build_simulation(; N=2, box=(6.0f0, 6.0f0, 6.0f0), cutoff=1.5f0, skin=0.2f0,
            epsilon=1.0f0, sigma=1.0f0, temperature=0.0f0, dt=0.001f0, precision=:f32,
            nonbonded=:lj, nonbonded_backend=:cluster, force_accumulation=:fixed64, spatial_reorder=false)
        copyto!(st_nf.rx, Float32[0.0, 1.0f-4]); copyto!(st_nf.ry, Float32[0.0, 0.0]); copyto!(st_nf.rz, Float32[0.0, 0.0])
        SC.invalidate_forces!(st_nf)
        SC.evaluate_forces_into_f!(st_nf, false)
        @test Array(st_nf.cluster.list.counts)[CP.CL_ERR] == CP.CL_ERR_FIXED64_NONFINITE
        @test all(isnan, Array(st_nf.fx))

        # 3d. r2 == 0 zero-LJ :cluster no-NaN (two coincident zero-LJ sites in a 2-type system, :float32 & :fixed64)
        for facc in (:float32, :fixed64)
            st_z = SC.build_simulation(; N=3, box=(6.0f0, 6.0f0, 6.0f0), cutoff=1.5f0, skin=0.2f0,
                epsilon=1.0f0, sigma=1.0f0, temperature=0.0f0, dt=0.001f0, precision=:f32,
                nonbonded=:lj, nonbonded_backend=:cluster, force_accumulation=facc, spatial_reorder=false)
            copyto!(st_z.typeid, Int32[2, 2, 1])
            st_z.sigma_pair   = CuArray(Float32[1.0 0.0; 0.0 0.0])
            st_z.epsilon_pair = CuArray(Float32[1.0 0.0; 0.0 0.0])
            st_z.rcut_pair    = CuArray(Float32[1.5 1.5; 1.5 1.5])
            copyto!(st_z.rx, Float32[0.0, 0.0, 2.0]); copyto!(st_z.ry, Float32[0.0, 0.0, 0.0]); copyto!(st_z.rz, Float32[0.0, 0.0, 0.0])
            SC.invalidate_forces!(st_z)
            SC.evaluate_forces_into_f!(st_z, true)
            @test all(isfinite, Array(st_z.fx)) && all(==(0.0f0), Array(st_z.fx))
            @test all(isfinite, Array(st_z.Epot)) && all(==(0.0f0), Array(st_z.Epot))
        end
        finally
            CP.CELL_MATRIX[] = prev_cm_cp
        end

        # 3e. nstprune == 0 fixed-interval _decide_kernel! no GPU trap
        lj_u32 = (table=CP.lj_type_table(fill(1.0f0, 1, 1), fill(1.0f0, 1, 1), fill(1.5f0, 1, 1); T=Float32), ntypes=1)
        eng_np0 = CP.ClusterPairEngine(Float32, 32, (6.0f0, 6.0f0, 6.0f0);
            lj=lj_u32, rmax=1.5f0, skin=0.3f0)
        CP.setup!(eng_np0, (6.0f0, 6.0f0, 6.0f0))
        eng_np0.list.nstlist = Int32(5)
        eng_np0.list.nstprune = Int32(0)
        rx32 = CuArray(Float32[(i % 4) * 1.4f0 - 2.1f0 for i in 0:31])
        ry32 = CuArray(Float32[((i ÷ 4) % 4) * 1.4f0 - 2.1f0 for i in 0:31])
        rz32 = CuArray(Float32[(i ÷ 16) * 2.0f0 - 1.0f0 for i in 0:31])
        q32  = CUDA.zeros(Float32, 32)
        t32  = CUDA.ones(Int32, 32)
        for _ in 1:12
            CP.enqueue_decide!(eng_np0, rx32, ry32, rz32; fixed=true)
            c_np = Array(eng_np0.list.counts)
            if c_np[CP.CL_BUILD] != Int32(0)
                CP.enqueue_build!(eng_np0, rx32, ry32, rz32)
                CP._pack!(eng_np0, rx32, ry32, rz32, q32, t32)
                CP.enqueue_prune!(eng_np0, rx32, ry32, rz32; mark=true)
            end
        end
        CUDA.synchronize()
        @test Array(eng_np0.list.counts)[CP.CL_NBUILD] >= Int32(2)

        # 3f. WCA PairTable with non-default rc NOT misclassified as LJ_SEPARABLE
        # Construct a 2-type flat table with rc = 2.0 (> 2^(1/6)) but shift = -eps = -1.0 (WCA shift, != u(2.0))
        tbl_wca = [(4.0, 4.0, 4.0, -1.0) for _ in 1:4]
        lj_wca = (table=tbl_wca, ntypes=2)
        eng_wca = CP.ClusterPairEngine(Float64, 2, (8.0, 8.0, 8.0); lj=lj_wca, rmax=2.0, skin=0.3)
        @test eng_wca.ljk != CP.LJ_SEPARABLE
        rx_w = CuArray([0.0, 1.0]); ry_w = CuArray([0.0, 0.0]); rz_w = CuArray([0.0, 0.0])
        q_w = CUDA.zeros(Float64, 2); t_w = CuArray(Int32[1, 2])
        fx_w = CUDA.zeros(Float64, 2); fy_w = CUDA.zeros(Float64, 2); fz_w = CUDA.zeros(Float64, 2)
        ep_w = CUDA.zeros(Float64, 2); v_w = CUDA.zeros(Float64, 2, 6)
        CP.compute!(eng_wca, rx_w, ry_w, rz_w, q_w, t_w, fx_w, fy_w, fz_w, ep_w, v_w, (8.0, 8.0, 8.0), true)
        # At r = 1.0, 4*(1 - 1) - (-1.0) = +1.0 (NOT 4*(1-1) - u(2.0) = +0.0615234375!)
        @test isapprox(sum(Array(ep_w)), 1.0; rtol=1e-12)

        # 3g. Active LJ type count <= MAX_LB_TYPES with raw ntypes = 300 > 256
        nt_big = 300
        S_big = zeros(Float64, nt_big, nt_big)
        E_big = zeros(Float64, nt_big, nt_big)
        R_big = fill(2.5, nt_big, nt_big)
        n_active_big = 16
        act_sig = [0.9 + 0.03 * a for a in 1:n_active_big]
        act_eps = [0.5 + 0.05 * a for a in 1:n_active_big]
        for a in 1:n_active_big, b in 1:n_active_big
            S_big[a, b] = 0.5 * (act_sig[a] + act_sig[b])
            E_big[a, b] = sqrt(act_eps[a] * act_eps[b])
        end
        pt_big = (table=CP.lj_type_table(S_big, E_big, R_big; T=Float64), ntypes=nt_big)
        eng_big = CP.ClusterPairEngine(Float64, 4, (8.0, 8.0, 8.0); lj=pt_big, rmax=2.5, skin=0.3)
        @test eng_big.n_act == Int32(n_active_big)
        @test eng_big.ljk_act == CP.LJ_LB_SHARED || eng_big.ljk_act == CP.LJ_TABLE_SHARED
    end

    @testset "4. Electrostatics & Dispersion: NPT compression spectral accuracy, F64 NPT, set_charges!, detach_dispersion!" begin
        # 4a. Electrostatics Float32 extreme anisotropic compression (0.60x and 0.38x of initial Lz!)
        box0 = (6.0, 6.0, 6.0)
        q2 = [1.0, -1.0]
        no_ex = Tuple{Int32,Int32,Float64}[]
        sl2 = Int32[1, 2]
        spec_es = ES.ElectrostaticsSpec(
            coulomb_prefactor=138.935458, real_cutoff=0.9,
            split=ES.ProlateSplit(0.9, 6.0), window=ES.ProlateWindow(6, 12.0),
            mesh=(32, 32, 32), influence=:esp)
        s_es32 = ES.ElectrostaticsSolver(spec_es, Float32, box0, q2, no_ex, sl2)
        for zfrac in (0.60, 0.38)
            box_c = (6.0, 6.0, 6.0 * zfrac)
            geom_c = CuArray(Float32[box_c[1], box_c[2], box_c[3]])
            ES.device_influence!(s_es32, geom_c; virial_mode=:full)
            G_npt = Array(s_es32.ws.G)
            s_ref = ES.ElectrostaticsSolver(spec_es, Float32, box_c, q2, no_ex, sl2)
            G_ref = Array(s_ref.ws.G)
            @test all(isfinite, G_npt)
            @test maximum(abs.(G_npt .- G_ref)) / maximum(abs.(G_ref)) < 5e-4
        end

        # 4b. Electrostatics Float64 NPT refresh accuracy (~1e-14!)
        s_es64 = ES.ElectrostaticsSolver(spec_es, Float64, box0, q2, no_ex, sl2)
        box_c64 = (6.0, 6.0, 2.4)
        geom_c64 = CuArray(Float64[box_c64[1], box_c64[2], box_c64[3]])
        ES.device_influence!(s_es64, geom_c64; virial_mode=:full)
        G64_npt = Array(s_es64.ws.G)
        s_ref64 = ES.ElectrostaticsSolver(spec_es, Float64, box_c64, q2, no_ex, sl2)
        G64_ref = Array(s_ref64.ws.G)
        @test maximum(abs.(G64_npt .- G64_ref)) / maximum(abs.(G64_ref)) < 1e-13

        # 4c. Dispersion Float32 extreme anisotropic compression (0.60x and 0.38x) & Float64 NPT accuracy
        spec_dp = ES.DispersionSpec(
            real_cutoff=0.9, split=ES.C2ProlateDispersionSplit(0.9, 5.0),
            window=ES.C2ProlateWindow(4, 7.5), mesh=(32, 32, 32), influence=:c2_esp)
        w2 = [1.0, 1.0]
        s_dp32 = ES.DispersionSolver(spec_dp, Float32, box0, w2, no_ex, sl2)
        for zfrac in (0.60, 0.38)
            box_c = (6.0, 6.0, 6.0 * zfrac)
            geom_c = CuArray(Float32[box_c[1], box_c[2], box_c[3]])
            ES.device_dispersion_influence!(s_dp32, geom_c; virial_mode=:full)
            G_npt = Array(s_dp32.ws.G)
            s_ref = ES.DispersionSolver(spec_dp, Float32, box_c, w2, no_ex, sl2)
            G_ref = Array(s_ref.ws.G)
            @test all(isfinite, G_npt)
            @test maximum(abs.(G_npt .- G_ref)) / maximum(abs.(G_ref)) < 5e-4
        end
        s_dp64 = ES.DispersionSolver(spec_dp, Float64, box0, w2, no_ex, sl2)
        ES.device_dispersion_influence!(s_dp64, geom_c64; virial_mode=:full)
        G64_dp_ref = Array(ES.DispersionSolver(spec_dp, Float64, box_c64, w2, no_ex, sl2).ws.G)
        @test maximum(abs.(Array(s_dp64.ws.G) .- G64_dp_ref)) / maximum(abs.(G64_dp_ref)) < 1e-13

        # 4d. DispersionSplits dimensionless u = k * rc at SI scale (rc = 1e-9 m) on GPU
        spec_dp_si = ES.DispersionSpec(
            real_cutoff=1e-9, split=ES.C2ProlateDispersionSplit(1e-9, 5.0),
            window=ES.C2ProlateWindow(4, 7.5), mesh=(16, 16, 16), influence=:c2_esp)
        s_dp_si = ES.DispersionSolver(spec_dp_si, Float64, (6e-9, 6e-9, 6e-9), [1.0, 1.0], no_ex, sl2)
        G_dp_si = Array(s_dp_si.ws.G)
        @test all(isfinite, G_dp_si) && maximum(abs, G_dp_si) > 0.0

        # 4e. RealSpace.jl r2 == 0 guard (coincident exception pair -> finite)
        st_rs = SC.build_simulation(; N=2, box=(6.0, 6.0, 6.0), cutoff=1.5, skin=0.2,
            epsilon=0.0, sigma=1.0, temperature=0.0, dt=0.001, precision=:f64,
            charges=[1.0, -1.0], nonbonded=:none, use_neighborlist=false, spatial_reorder=false)
        copyto!(st_rs.rx, [0.0, 0.0]); copyto!(st_rs.ry, [0.0, 0.0]); copyto!(st_rs.rz, [0.0, 0.0])
        spec_rs = ES.ElectrostaticsSpec(coulomb_prefactor=1.0, real_cutoff=1.5,
            split=ES.GaussianSplit(2.0), window=ES.BSplineWindow(4), mesh=(16, 16, 16), influence=:spme)
        s_rs = ES.ElectrostaticsSolver(spec_rs, Float64, (6.0, 6.0, 6.0), [1.0, -1.0],
            Tuple{Int32,Int32,Float64}[(Int32(1), Int32(2), 0.0)], Int32[1, 2])
        fx_rs = CUDA.zeros(Float64, 2); fy_rs = CUDA.zeros(Float64, 2); fz_rs = CUDA.zeros(Float64, 2)
        ep_rs = CUDA.zeros(Float64, 2); v_rs = CUDA.zeros(Float64, 2, 6)
        ES.compute_real_space!(s_rs, st_rs.rx, st_rs.ry, st_rs.rz, st_rs.charge,
            fx_rs, fy_rs, fz_rs, ep_rs, v_rs, st_rs.nbh, true)
        @test all(isfinite, Array(fx_rs)) && all(isfinite, Array(ep_rs))

        # 4f. set_charges! updates net-charge background on cached engine
        st_q = SC.build_simulation(; N=4, box=(6.0, 6.0, 6.0), cutoff=1.5, skin=0.2,
            epsilon=0.1, sigma=0.5, temperature=0.0, dt=0.001, precision=:f64,
            charges=[1.0, -1.0, 0.5, -0.5], nonbonded=:lj, spatial_reorder=false)
        copyto!(st_q.rx, [-1.5, 1.5, -1.5, 1.5])
        copyto!(st_q.ry, [-1.5, -1.5, 1.5, 1.5])
        copyto!(st_q.rz, [0.0, 0.0, 0.0, 0.0])
        spec_q = ES.ElectrostaticsSpec(coulomb_prefactor=10.0, real_cutoff=1.5,
            split=ES.GaussianSplit(2.2), window=ES.BSplineWindow(4), mesh=(24, 24, 24),
            influence=:spme, net_charge=:background)
        attach_electrostatics!(st_q, spec_q)
        SC.evaluate_configuration!(st_q, SC.EvaluationRequest(energy=true, virial=true))
        @test st_q.engine isa DE.StateEngine
        # Now change charges to a net-charged state (+2.0 total charge)
        q_new = [1.0, 0.0, 0.5, 0.5]
        set_charges!(st_q, q_new)
        SC.evaluate_configuration!(st_q, SC.EvaluationRequest(energy=true, virial=true))
        E_updated = sum(Array(st_q.Epot))
        V_updated = Array(st_q.virial_global)

        # Fresh twin state built directly with q_new
        st_q_ref = SC.build_simulation(; N=4, box=(6.0, 6.0, 6.0), cutoff=1.5, skin=0.2,
            epsilon=0.1, sigma=0.5, temperature=0.0, dt=0.001, precision=:f64,
            charges=q_new, nonbonded=:lj, spatial_reorder=false)
        copyto!(st_q_ref.rx, [-1.5, 1.5, -1.5, 1.5])
        copyto!(st_q_ref.ry, [-1.5, -1.5, 1.5, 1.5])
        copyto!(st_q_ref.rz, [0.0, 0.0, 0.0, 0.0])
        attach_electrostatics!(st_q_ref, spec_q)
        SC.evaluate_configuration!(st_q_ref, SC.EvaluationRequest(energy=true, virial=true))
        @test isapprox(E_updated, sum(Array(st_q_ref.Epot)); rtol=1e-11)
        @test isapprox(V_updated, Array(st_q_ref.virial_global); rtol=1e-11)

        # 4g. detach_dispersion! restores :ell when auto-switched and no other :cluster feature remains
        st_dd = SC.build_simulation(; N=8, box=(6.0, 6.0, 6.0), cutoff=1.2, skin=0.2,
            epsilon=1.0, sigma=0.5, temperature=0.0, dt=0.001, precision=:f64,
            nonbonded=:lj, nonbonded_backend=:ell, spatial_reorder=false)
        @test nonbonded_backend(st_dd) === :ell
        attach_dispersion!(st_dd, ES.DispersionSpec(real_cutoff=1.2, split=ES.GaussianDispersionSplit(2.0),
            window=ES.BSplineWindow(4), mesh=(16, 16, 16), influence=:spme))
        @test nonbonded_backend(st_dd) === :cluster
        detach_dispersion!(st_dd)
        @test nonbonded_backend(st_dd) === :ell
    end

    @testset "5. Constraints: WaterGeometry & ConstraintClusters unit invariance and maxiter" begin
        # 5a. _fast_rsqrt64 & _fast_inv64 outside Float32 exponent range
        for x in (1e-100, 1e-40, 1e-35, 0.25, 1.0, 1e35, 1e40, 1e100)
            @test isapprox(RWC._fast_rsqrt64(x), inv(sqrt(x)); rtol=1e-14)
            @test isapprox(RWC._fast_inv64(x), inv(x); rtol=1e-14)
        end

        # 5b. WaterGeometry SETTLE unit invariance across 16 orders of magnitude (SI 1e-10 to 1e6)
        oh0 = 0.09572; hh0 = 0.15139
        theta = 2.0 * asin(0.5 * hh0 / oh0)
        w_f64 = (1.0 / 15.9994, 1.0 / 1.008, 1.0 / 1.008)
        for scale in (1e-10, 1.0, 1e6)
            oh = oh0 * scale; hh = hh0 * scale
            l2 = (oh^2, oh^2, hh^2)
            o0 = SVector(0.0, 0.0, 0.0)
            h1 = SVector(oh * sin(0.5 * theta), oh * cos(0.5 * theta), 0.0)
            h2 = SVector(-oh * sin(0.5 * theta), oh * cos(0.5 * theta), 0.0)
            old = (o0, h1, h2)
            # Small rotation + bond stretch perturbation
            trial = (o0 + SVector(0.01 * oh, -0.005 * oh, 0.008 * oh),
                     h1 + SVector(0.02 * oh,  0.01 * oh, -0.012 * oh),
                     h2 + SVector(-0.015 * oh, 0.012 * oh, 0.01 * oh))
            pos_s, ok_s = RWC.settle_water(old, trial, w_f64, l2)
            @test ok_s
            @test RWC.distance_error(pos_s, l2) < 1e-13

            sc = RWC.make_settle_consts(l2, [Int32.((1, 2, 3))], [15.9994, 1.008, 1.008])
            pos_f, ok_f = RWC.settle_water_fast(old, trial, w_f64, sc)
            @test ok_f
            @test RWC.distance_error(pos_f, l2) < 1e-13
        end
        # Float32 settle_water_fast at small scale oh = 1e-4 (old 1f-12 threshold failed at zn2 ~ 1e-16!)
        sc_sm = RWC.make_settle_consts(((oh0 * 1e-4)^2, (oh0 * 1e-4)^2, (hh0 * 1e-4)^2),
                                       [Int32.((1, 2, 3))], [15.9994, 1.008, 1.008])
        oh32 = Float32(oh0 * 1e-4)
        o32 = SVector{3,Float32}(0, 0, 0)
        h1_32 = SVector{3,Float32}(oh32 * sin(Float32(0.5 * theta)), oh32 * cos(Float32(0.5 * theta)), 0)
        h2_32 = SVector{3,Float32}(-oh32 * sin(Float32(0.5 * theta)), oh32 * cos(Float32(0.5 * theta)), 0)
        tr32 = (o32 + SVector{3,Float32}(0.01f0 * oh32, 0, 0),
                h1_32 + SVector{3,Float32}(0.02f0 * oh32, 0.01f0 * oh32, -0.01f0 * oh32),
                h2_32 + SVector{3,Float32}(-0.01f0 * oh32, 0.01f0 * oh32, 0.01f0 * oh32))
        pos32, ok32 = RWC.settle_water_fast((o32, h1_32, h2_32), tr32, Float32.(w_f64), sc_sm)
        @test ok32 && RWC.distance_error(pos32, Float32.(((oh0 * 1e-4)^2, (oh0 * 1e-4)^2, (hh0 * 1e-4)^2))) < 1e-5

        # 5c. ConstraintClusters general cyclic cluster: scale-invariant RATTLE & virial + maxiter honored
        # Build a 3-atom closed triangle (cyclic -> routed to general cluster kernels!)
        pairs_tri = [(1, 2, 1.0), (2, 3, 1.0), (3, 1, 1.0)]
        masses_tri = [1.0, 2.0, 1.5]
        # Scale-invariant test at tiny velocity/force scale (v ~ 1e-8, f ~ 1e-10)
        for (lsc, vsc, fsc) in ((1.0, 1e-8, 1e-10), (1e-10, 1e-4, 1e-12))
            p_sc = [(a, b, d * lsc) for (a, b, d) in pairs_tri]
            ws_c = CC.ConstraintClusterWorkspace(Float64, p_sc, masses_tri; tolerance=1e-12, maxiter=100)
            @test ws_c.general.n == 1
            L_c = (10.0 * lsc, 10.0 * lsc, 10.0 * lsc)
            rx_c = CuArray([0.0, lsc, 0.5 * lsc])
            ry_c = CuArray([0.0, 0.0, 0.5 * sqrt(3.0) * lsc])
            rz_c = CuArray([0.0, 0.0, 0.0])
            vx_c = CuArray([1.0 * vsc, -0.4 * vsc, 0.7 * vsc])
            vy_c = CuArray([-0.3 * vsc, 0.9 * vsc, -0.5 * vsc])
            vz_c = CuArray([0.2 * vsc, -0.6 * vsc, 0.4 * vsc])
            CC.constrain_velocities!(ws_c, rx_c, ry_c, rz_c, vx_c, vy_c, vz_c, L_c)
            # Check relative velocity constraint residual |r_ij · v_ij| / (d * vsc) <= 1e-11
            r_h = hcat(Array(rx_c), Array(ry_c), Array(rz_c))'
            v_h = hcat(Array(vx_c), Array(vy_c), Array(vz_c))'
            for (a, b, d) in p_sc
                dr = r_h[:, a] - r_h[:, b]; dv = v_h[:, a] - v_h[:, b]
                @test abs(dot(dr, dv)) / (d * vsc) < 1e-11
            end
            # Check constraint virial is non-zero and scales linearly with lsc * fsc (when v=0)
            fill!(vx_c, 0.0); fill!(vy_c, 0.0); fill!(vz_c, 0.0)
            fx_c = CuArray([-1.0 * fsc, 1.0 * fsc, 0.0])
            fy_c = CuArray([0.0, 0.0, 0.0])
            fz_c = CuArray([0.0, 0.0, 0.0])
            W_out = CUDA.zeros(Float64, 1, 6)
            CC.constraint_virial!(W_out, ws_c, (rx_c, ry_c, rz_c), (vx_c, vy_c, vz_c), (fx_c, fy_c, fz_c), L_c)
            W_tr = sum(Array(W_out)[:, 1:3])
            # Exact analytic constraint virial for purely radial outward force ±fsc on edge (1,2) of equilateral triangle:
            # F_1 = (-fsc, 0), F_2 = (+fsc, 0), F_3 = 0 -> tension along (1,2) cancels exact outward force -> W = -lsc * fsc!
            @test isapprox(W_tr, -lsc * fsc; rtol=1e-10)
        end

        # Verify caller maxiter = 1 is actually honored (not silently overridden to 200!)
        ws_m1 = CC.ConstraintClusterWorkspace(Float64, pairs_tri, masses_tri; tolerance=1e-13, maxiter=1)
        rx_m = CuArray([0.0, 1.0, 0.5]); ry_m = CuArray([0.0, 0.0, 0.5 * sqrt(3.0)]); rz_m = CuArray([0.0, 0.0, 0.0])
        CC.save_reference!(ws_m1, rx_m, ry_m, rz_m)
        # Perturb strongly so 1 SHAKE sweep cannot converge to 1e-13
        copyto!(rx_m, [0.0, 1.15, 0.6]); copyto!(ry_m, [0.0, 0.1, 0.95])
        vx_m = CUDA.zeros(Float64, 3); vy_m = CUDA.zeros(Float64, 3); vz_m = CUDA.zeros(Float64, 3)
        @test_throws DomainError CC.constrain_positions!(ws_m1, rx_m, ry_m, rz_m, vx_m, vy_m, vz_m, (10.0, 10.0, 10.0), 0.001)
    end

    @testset "6. Barostats: _mc_max_dscale, MC F32 tol & zero-mass bonded, allpairs MC, DeviceCRescale >2% shrinkage" begin
        # 6a. _mc_max_dscale never clamps UP past 0.4*margin and works at SI scale
        lj_ds = (table=CP.lj_type_table(fill(1.0f0, 1, 1), fill(1.0f0, 1, 1), fill(2.0f0, 1, 1); T=Float32), ntypes=1)
        eng_tight = CP.ClusterPairEngine(Float32, 8, (8.0f0, 8.0f0, 8.0f0);
            lj=lj_ds, rmax=2.0f0, skin=0.2f0, prune_buffer=0.19f0)
        ds_tight = DE._mc_max_dscale(eng_tight)
        expected_tight = 0.4 * (2.2 - 2.19) / 2.2
        @test ds_tight > 0.0 && ds_tight < 0.005
        @test isapprox(ds_tight, expected_tight; rtol=1e-4)

        eng_zero_margin = CP.ClusterPairEngine(Float32, 8, (8.0f0, 8.0f0, 8.0f0);
            lj=lj_ds, rmax=2.0f0, skin=0.2f0, prune_buffer=0.2f0)
        @test DE._mc_max_dscale(eng_zero_margin) == 0.0

        lj_si_ds = (table=CP.lj_type_table(fill(3.4f-10, 1, 1), fill(1.65f-21, 1, 1), fill(8.5f-10, 1, 1); T=Float32), ntypes=1)
        eng_si_ds = CP.ClusterPairEngine(Float32, 8, (3.0f-9, 3.0f-9, 3.0f-9);
            lj=lj_si_ds, rmax=8.5f-10, skin=1.5f-10, prune_buffer=0.5f-10)
        ds_si = DE._mc_max_dscale(eng_si_ds)
        @test isapprox(ds_si, min(0.025, 0.4 * 1.0e-10 / 1.0e-9); rtol=1e-4)

        # 6b. MonteCarloBarostatSpec Float32 kT/temperature tolerance
        mc_ok = SC.MonteCarloBarostatSpec(; pressure=1.0, kT=Float32(0.3), temperature=0.3)
        @test isapprox(mc_ok.kT, 0.3; rtol=1e-6)
        @test_throws ArgumentError SC.MonteCarloBarostatSpec(; pressure=1.0, kT=1.0, temperature=1.01)

        # 6c. MonteCarloBarostatSpec rejects mass == 0 with bonded molecules
        st_m0 = SC.build_simulation(; N=4, box=(8.0, 8.0, 8.0), cutoff=1.5, skin=0.2,
            mass=[0.0, 1.0, 1.0, 1.0], bonds=[(1, 2)], bonding=Def.harmonic_bond(; k=100.0, r0=1.0),
            temperature=0.0, dt=0.001, precision=:f64, spatial_reorder=false)
        @test_throws ArgumentError SC.MonteCarloBarostatSpec(st_m0; pressure=1.0, kT=1.0)
        @test_throws ArgumentError SC.attach_pressure_control!(st_m0, SC.MonteCarloBarostatSpec(; pressure=1.0, kT=1.0))

        # 6d. 3D allpairs MC barostat updates ws.geom dynamically and preserves exact forces/energies
        X_ap, box_ap = _make_si_argon_coords(3, 1.7; seed=21)
        st_ap_mc = SC.build_simulation(; N=size(X_ap, 2), box=box_ap, cutoff=2.2, skin=0.2,
            epsilon=1.0, sigma=1.0, temperature=1.0, dt=0.002, precision=:f64,
            use_neighborlist=false, spatial_reorder=false)
        copyto!(st_ap_mc.rx, X_ap[1, :]); copyto!(st_ap_mc.ry, X_ap[2, :]); copyto!(st_ap_mc.rz, X_ap[3, :])
        SC.invalidate_forces!(st_ap_mc)
        mc_ap = SC.MonteCarloBarostatSpec(st_ap_mc; pressure=0.5, kT=1.0, frequency=5, seed=0x1234)
        SC.attach_pressure_control!(st_ap_mc, mc_ap)
        sp_ap = SC.baoab(st_ap_mc; gamma=1.0, temperature=1.0)
        for i in 1:25
            SC.step!(st_ap_mc, sp_ap, st_ap_mc.dt; compute_energy=(i % 5 == 0))
        end
        DE.synchronize_state!(st_ap_mc)
        @test st_ap_mc.engine.run.neighbors.allpairs
        @test mc_ap.attempts == 5
        # Verify device forces match host reference at the final box
        X_fin = vcat(Array(st_ap_mc.rx)', Array(st_ap_mc.ry)', Array(st_ap_mc.rz)')
        F_ref_ap, U_ref_ap = _host_lj_forces(X_fin, Float64.(st_ap_mc.box3), 1.0, 1.0, 2.2)
        F_fin_ap = vcat(Array(st_ap_mc.fx)', Array(st_ap_mc.fy)', Array(st_ap_mc.fz)')
        @test maximum(abs.(F_fin_ap .- F_ref_ap)) / max(maximum(abs.(F_ref_ap)), 1e-12) < 1e-10
        @test isapprox(sum(Array(st_ap_mc.Epot)), U_ref_ap; rtol=1e-10)

        # 6e. DeviceCRescale >2% shrinkage recovery (latches DN_CRESCALE_FALLBACK, NOT DN_BAROSTAT_ERROR, and recovers cleanly!)
        X_cr, box_cr = _make_si_argon_coords(4, 2.5; seed=33) # L = 10.0, low density -> high target pressure compresses rapidly >2%!
        N_cr = size(X_cr, 2)
        for use_cm in (true, false)
            prev_cm = CP.CELL_MATRIX[]
            CP.CELL_MATRIX[] = use_cm
            try
                st_cr = SC.build_simulation(; N=N_cr, box=box_cr, cutoff=2.0, skin=0.3,
                    epsilon=1.0, sigma=1.0, temperature=1.0, dt=0.002, precision=:f64,
                    nonbonded=:lj, nonbonded_backend=:cluster, spatial_reorder=false)
                copyto!(st_cr.rx, X_cr[1, :]); copyto!(st_cr.ry, X_cr[2, :]); copyto!(st_cr.rz, X_cr[3, :])
                SC.invalidate_forces!(st_cr)
                # Strong external pressure P0=4.0, kappa=0.5, tau=0.05 forces ~5% box shrinkage in a single event
                # (well past 2% GEOMETRY_SHRINK while keeping L > 3.06*rc for CellMatrixEngine)
                cr = SC.StochasticCellRescalingState(st_cr; pressure=4.0, kT=1.0, compressibility=0.5, tau=0.05, seed=0x9999)
                SC.attach_pressure_control!(st_cr, cr; interval=2)
                sp_cr = SC.nve(st_cr)
                # Run 4 steps (event at step 2 triggers ~5% shrinkage, steps 3-4 pause until boundary/recovery)
                for i in 1:4
                    SC.step!(st_cr, sp_cr, st_cr.dt; compute_energy=false)
                end
                e_cr = st_cr.engine
                CUDA.device_synchronize()
                status_pre = NL.device_neighbor_status(e_cr.run.neighbors; check=false)
                # Verify DN_CRESCALE_FALLBACK latched (never DN_BAROSTAT_ERROR = -31!)
                @test status_pre.error != DE.DN_BAROSTAT_ERROR
                @test status_pre.error == DE.DN_CRESCALE_FALLBACK || e_cr.recoveries >= 1
                for _ in 1:10
                    st_chk = NL.device_neighbor_status(e_cr.run.neighbors; check=false)
                    if st_chk.error == DE.DN_CRESCALE_FALLBACK
                        DE._recover_crescale_fallback!(e_cr, st_cr, st_chk)
                        CUDA.device_synchronize()
                    else
                        break
                    end
                end
                DE.synchronize_state!(st_cr)
                @test st_cr.box3[1] < 0.98 * box_cr[1]   # actually shrank >2%!
                # Continue stepping after recovery (non-event step 5 with energy) and verify exact energy/forces
                SC.step!(st_cr, sp_cr, st_cr.dt; compute_energy=true)
                DE.synchronize_state!(st_cr)
                @test all(isfinite, Array(st_cr.rx)) && all(isfinite, Array(st_cr.fx))
                X_cfin = vcat(Array(st_cr.rx)', Array(st_cr.ry)', Array(st_cr.rz)')
                F_cref, U_cref = _host_lj_forces(X_cfin, Float64.(st_cr.box3), 1.0, 1.0, 2.0)
                F_cfin = vcat(Array(st_cr.fx)', Array(st_cr.fy)', Array(st_cr.fz)')
                @test maximum(abs.(F_cfin .- F_cref)) / max(maximum(abs.(F_cref)), 1e-12) < 1e-10
                @test isapprox(sum(Array(st_cr.Epot)), U_cref; rtol=1e-10)
            finally
                CP.CELL_MATRIX[] = prev_cm
            end
        end
    end

    @testset "7. InitGenerators, SimulationBuild & SimulationState fixes" begin
        # 7a. hex_circle_in_box_2d Float32 (previously threw MethodError!)
        res_f32 = IG.hex_circle_in_box_2d(30, (20.0f0, 20.0f0); margin=1.0f0)
        @test length(res_f32.positions) == 30
        @test eltype(res_f32.positions) == SVector{2,Float32}
        @test res_f32.a isa Float32

        # 7b. hex_circle_plus_random_2d when Nc cuts partway through a tied distance shell
        # High density where length(sites) ≈ N and Nc = 4 (splits the 6-fold first shell around origin!)
        res_shell = IG.hex_circle_plus_random_2d(36, 1.0, 0.72, 4 / 36; T=Float32, rng=MersenneTwister(1))
        @test length(res_shell.positions) == 36
        @test isempty(intersect(res_shell.circle_indices, res_shell.random_indices))

        # 7c. hex_slab_coexistence_2d & fcc_slab_coexistence_3d in Float32 at SI σ = 3.4f-10 (no σ^3 underflow!)
        slab2 = IG.hex_slab_coexistence_2d(64, 3.4f-10, 0.35, 3.0f-9; T=Float32, rng=MersenneTwister(2))
        @test all(>(0.0f0), slab2.box) && all(isfinite, slab2.box) && length(slab2.positions) == 64
        slab3 = IG.fcc_slab_coexistence_3d(64, 3.4f-10, 0.20, 2.5f-9; T=Float32, rng=MersenneTwister(3))
        @test all(>(0.0f0), slab3.box) && all(isfinite, slab3.box) && length(slab3.positions) == 64

        # 7d. SimulationBuild validations & fixes
        @test_throws ArgumentError SC.build_simulation(; N=4, box=(10.0,), cutoff=1.0)
        @test_throws ArgumentError SC.build_simulation(; N=4, box=(10.0, 10.0, 10.0, 10.0), cutoff=1.0)

        # SoftRepulsiveParams Float64 -> Float32 conversion
        st_sr = SC.build_simulation(; N=4, box=(10.0, 10.0, 10.0), cutoff=1.0, precision=:f32,
            nonbonded=:soft_repulsive, softrep_params=Def.SoftRepulsiveParams{Float64}(50.0, 1.2))
        @test st_sr.softrep isa Def.SoftRepulsiveParams{Float32}
        @test st_sr.softrep.ϵ == 50.0f0 && st_sr.softrep.σ == 1.2f0

        # Vector{Tuple{Int,Int}} accepted for bonds
        st_bi = SC.build_simulation(; N=4, box=(10.0, 10.0, 10.0), cutoff=1.0, precision=:f32,
            bonds=[(1, 2), (2, 3)], bonding=Def.harmonic_bond(; k=100.0, r0=1.0))
        @test st_bi.bonds !== nothing

        # Zero-mass particles stay at velocity 0 after _remove_com_drift!
        st_zm = SC.build_simulation(; N=8, box=(10.0, 10.0, 10.0), cutoff=1.0, precision=:f64,
            mass=[0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 1.0, 1.0], temperature=2.0)
        @test Array(st_zm.vx)[1:2] == [0.0, 0.0]
        @test Array(st_zm.vy)[1:2] == [0.0, 0.0]
        @test Array(st_zm.vz)[1:2] == [0.0, 0.0]
        @test abs(sum(Array(st_zm.vx) .* Array(st_zm.mass_particle))) < 1e-12

        # Unknown BondPotential subtype throws ArgumentError
        @test_throws ArgumentError SC.build_simulation(; N=4, box=(10.0, 10.0, 10.0), cutoff=1.0,
            bonds=[(1, 2)], bonding=_DummyUnknownBond{Float64}())

        # Small box 2*(rc+skin) <= L < 3*(rc+skin) succeeds for :cluster (and 2*rc < L <= 2*(rc+skin) clamps skin!)
        st_sb1 = SC.build_simulation(; N=8, box=(6.0, 6.0, 6.0), cutoff=2.5, skin=0.4,
            precision=:f64, nonbonded=:lj, nonbonded_backend=:cluster, spatial_reorder=false)
        @test nonbonded_backend(st_sb1) === :cluster
        st_sb2 = SC.build_simulation(; N=8, box=(5.3, 5.3, 5.3), cutoff=2.5, skin=0.4,
            precision=:f64, nonbonded=:lj, nonbonded_backend=:cluster, spatial_reorder=false)
        @test nonbonded_backend(st_sb2) === :cluster
        @test st_sb2.cluster_config.skin < 0.4 && 2.0 * (2.5 + st_sb2.cluster_config.skin) < 5.3

        # SimulationState: set_vdw_modifier! rejects sigma_particle !== nothing for switching, allows :potential_shift
        st_sp = SC.build_simulation(; N=8, box=(10.0, 10.0, 10.0), cutoff=2.5, skin=0.3,
            precision=:f64, nonbonded=:lj, spatial_reorder=false)
        st_sp.sigma_particle = CuArray(fill(1.0, 8))
        @test_throws ArgumentError set_vdw_modifier!(st_sp, :force_switch)
        @test_throws ArgumentError set_vdw_modifier!(st_sp, :potential_switch)
        set_vdw_modifier!(st_sp, :potential_shift)
        @test vdw_modifier(st_sp) === :potential_shift
    end
end

end # module
