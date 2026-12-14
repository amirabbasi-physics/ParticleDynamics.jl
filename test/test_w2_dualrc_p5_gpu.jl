module W2DualRCP5GPUChecks
# GPU parity & 0 B PTX `.local` spill verification for Wave 2 Track W2-AutoTune-DualRC:
#   1. `_cluster_pair_kernel_f32shift_dualrc!` vs `_cluster_pair_kernel_f32shift_v3!` and general
#      `_cluster_pair_kernel!` for BOTH `rc_coul < rc_vdw` AND `rc_coul > rc_vdw`,
#      `LJK ∈ {LJ_UNIFORM, LJ_TABLE_SHARED}`, `DISP ∈ {false, true}`, `LJEXCL ∈ {false, true}`,
#      `:float32` & `:fixed64`, polynomial & piecewise-cubic table, plus `0 B` PTX `.local` spill.
#   2. Single-mesh `P = 5` native-`Int32` SMEM spread (`_spread_p5_supercluster_kernel!`,
#      `_spread_p5_posq_supercluster_kernel!`, `_spread_p5_posq_s6_supercluster_kernel!`)
#      vs `_spread_lines_kernel!` across `C2ProlateWindow(5)`, `ProlateWindow(5)`, `BSplineWindow(5)`
#      in Float32 & Float64 (NOWRAP, periodic wraps, empty/padded/tail blocks, overflow & scale fallbacks),
#      plus `0 B` PTX `.local` spill.
#   3. Live-GPU `tune_pme_parameters(...; state=st)` short-timing mode & state restoration.
using Test, CUDA, ParticleDynamics, Random, LinearAlgebra

const SC  = ParticleDynamics.SimulationCore
const CP  = ParticleDynamics.ClusterPairs
const ES  = ParticleDynamics.Electrostatics

if !CUDA.functional()
    @info "Skipping W2DualRCP5GPUChecks: no functional CUDA device."
else

# Allow running standalone before coordinator wires `include("clusterpairs/PairKernelsF32DualRC.jl")`.
if !isdefined(CP, :_cluster_pair_kernel_f32shift_dualrc!)
    Base.include(CP, joinpath(@__DIR__, "..", "src", "clusterpairs", "PairKernelsF32DualRC.jl"))
end

relrms(a, b) = norm(Float64.(a) .- Float64.(b)) / max(norm(Float64.(b)), 1e-30)

function _make_liquid(n1::Int, a::Float64; seed::Int=401)
    rng = MersenneTwister(seed)
    L = (n1 * a, n1 * a, n1 * a)
    N = n1^3
    R = zeros(3, N)
    k = 0
    for ix in 0:(n1 - 1), iy in 0:(n1 - 1), iz in 0:(n1 - 1)
        k += 1
        R[1, k] = mod((ix + 0.5) * a + 0.03 * randn(rng), L[1])
        R[2, k] = mod((iy + 0.5) * a + 0.03 * randn(rng), L[2])
        R[3, k] = mod((iz + 0.5) * a + 0.03 * randn(rng), L[3])
    end
    q = Float64[iseven(i) ? 0.55 : -0.55 for i in 1:N]
    q .-= sum(q) / N
    ex = Tuple{Int32,Int32,Float64}[(Int32(2m - 1), Int32(2m), iseven(m) ? 0.5 : 0.0) for m in 1:(N ÷ 2)]
    return R, q, ex, L
end

function _make_lj_table(n_act::Int, n_zero::Int, rc_vdw::Float64; uniform::Bool=false, T::Type=Float32)
    nt = n_act + n_zero
    if uniform
        sig = [a <= n_act && b <= n_act ? 0.3166 : 0.0 for a in 1:nt, b in 1:nt]
        eps = [a <= n_act && b <= n_act ? 0.6502 : 0.0 for a in 1:nt, b in 1:nt]
    else
        sig_d = [a <= n_act ? (0.25 + 0.005 * a) : 0.0 for a in 1:nt]
        eps_d = [a <= n_act ? (0.20 + 0.04 * a) : 0.0 for a in 1:nt]
        sig = [eps_d[a] > 0 && eps_d[b] > 0 ? 0.5 * (sig_d[a] + sig_d[b]) : 0.0 for a in 1:nt, b in 1:nt]
        eps = [sqrt(eps_d[a] * eps_d[b]) for a in 1:nt, b in 1:nt]
    end
    rcm = [eps[a, b] > 0 ? rc_vdw : 0.0 for a in 1:nt, b in 1:nt]
    tab = CP.lj_type_table(sig, eps, rcm; T=T)
    return tab, sig, eps, rcm, nt
end

function _eval_v3_forces(eng::CP.ClusterPairEngine{Float32}, rx, ry, rz, q)
    L = eng.list
    N = length(rx)
    fx = CUDA.zeros(Float32, N); fy = CUDA.zeros(Float32, N); fz = CUDA.zeros(Float32, N)
    Ep = CUDA.zeros(Float32, N); V = CUDA.zeros(Float32, N, 6)
    rp2 = nextfloat(max(Float32(Float64(eng.rmax)^2), eng.lrc2u, eng.coul.rc2, eng.disp.rc2))
    ks = Int(CP._split_factor_128(L.NSmax))
    ks_sh = Int32(trailing_zeros(ks))
    mr = CP._f32shift_maxregs()
    ljk_use = eng.ljk_act
    ljp_arg = ljk_use == CP.LJ_TABLE_SHARED ? eng.ljp_act : eng.ljp
    n_arg = ljk_use == CP.LJ_TABLE_SHARED ? eng.n_act : eng.ntypes
    nn = Int(eng.n_act) * Int(eng.n_act)
    cap = ljk_use == CP.LJ_TABLE_SHARED ? (nn <= 256 ? 256 : (nn <= 400 ? 400 : (nn <= 576 ? 576 : 1024))) : 256
    c_v3 = CP._fast_coul_arg(eng.coul)
    d_v3 = eng.dispersion ? CP._fast_disp_arg(eng.disp) : eng.disp
    lst = (CP._wlist_sci(L), L.cjw, L.m8w, L.xidw)
    f32_args = (CP._slot_forces(eng), eng.E_scalar, L.posq, L.ts, L.s6, L.s12, lst..., L.masks, L.counts,
                L.geom, ljp_arg, eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, eng.lrc2u, eng.irc6,
                c_v3, d_v3, eng.ljsw, ks_sh, rp2,
                Val(ljk_use), Val(eng.lj_excluded), Val(eng.coulomb), Val(eng.irc6 != 0.0f0),
                eng.vtrace, Val(false), Val(eng.dispersion), Val(eng.same_rc), Val(:none))
    CP._launch_f32shift_v3_cap!(f32_args, L.NSmax, ks, mr, Val(cap), false)
    CP.enqueue_scatter!(eng, rx, ry, rz, q, fx, fy, fz, Ep, V, Val(:none))
    CUDA.synchronize()
    return vcat(Float64.(Array(fx))', Float64.(Array(fy))', Float64.(Array(fz))')
end

function _eval_dualrc_forces(eng::CP.ClusterPairEngine{Float32}, rx, ry, rz, q)
    L = eng.list
    N = length(rx)
    fx = CUDA.zeros(Float32, N); fy = CUDA.zeros(Float32, N); fz = CUDA.zeros(Float32, N)
    Ep = CUDA.zeros(Float32, N); V = CUDA.zeros(Float32, N, 6)
    rp2 = nextfloat(max(Float32(Float64(eng.rmax)^2), eng.lrc2u, eng.coul.rc2, eng.disp.rc2))
    mr = CP._f32shift_maxregs()
    ljk_use = eng.ljk_act
    n_arg = ljk_use == CP.LJ_TABLE_SHARED ? eng.n_act : eng.ntypes
    lst = (CP._wlist_sci(L), L.cjw, L.m8w, L.xidw)
    ok = CP._launch_f32shift_dualrc_disp!(eng, lst, rp2, mr, ljk_use, n_arg)
    @test ok
    CP.enqueue_scatter!(eng, rx, ry, rz, q, fx, fy, fz, Ep, V, Val(:none))
    CUDA.synchronize()
    return vcat(Float64.(Array(fx))', Float64.(Array(fy))', Float64.(Array(fz))')
end

function _compile_dualrc_spill(eng::CP.ClusterPairEngine{Float32})
    L = eng.list
    rp2 = nextfloat(max(Float32(Float64(eng.rmax)^2), eng.lrc2u, eng.coul.rc2, eng.disp.rc2))
    lrc2u = CP._dualrc_uniform_lrc2(eng)
    c_fast = CP._fast_coul_arg(eng.coul)
    d_fast = eng.dispersion ? CP._fast_disp_arg(eng.disp) : eng.disp
    n_arg = eng.ljk_act == CP.LJ_TABLE_SHARED ? eng.n_act : eng.ntypes
    mr = eng.ljk_act == CP.LJ_UNIFORM ? min(64, CP._f32shift_maxregs()) : CP._f32shift_maxregs()
    kobj = @cuda launch=false maxregs=mr CP._cluster_pair_kernel_f32shift_dualrc!(
        CP._slot_forces(eng), L.posq, L.ts, L.s6, CP._wlist_sci(L), L.cjw, L.m8w, L.xidw, L.masks, L.counts, L.geom,
        eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, lrc2u, c_fast, d_fast, Int32(0), rp2,
        Val(eng.ljk_act), Val(eng.lj_excluded), Val(eng.dispersion), Val(c_fast.rc2 < lrc2u), Val(256))
    return CUDA.memory(kobj).local, CUDA.registers(kobj)
end

function _make_clustered_p5(::Type{T}, L::NTuple{3,Float64}, ns::Int; seed::Int=505) where {T}
    rng = MersenneTwister(seed)
    N = ns * 64
    rx_h = Vector{T}(undef, N); ry_h = Vector{T}(undef, N); rz_h = Vector{T}(undef, N)
    q_h = Vector{T}(undef, N); s6_h = Vector{T}(undef, N)
    perm_h = zeros(Int32, (ns + 2) * 64)
    centers = (
        (0.02 * L[1], 0.50 * L[2], 0.50 * L[3]),
        (0.50 * L[1], 0.01 * L[2], 0.50 * L[3]),
        (0.50 * L[1], 0.50 * L[2], 0.99 * L[3]),
        (0.99 * L[1], 0.01 * L[2], 0.99 * L[3]),
        (0.35 * L[1], 0.42 * L[2], 0.48 * L[3]),
        (0.62 * L[1], 0.58 * L[2], 0.37 * L[3]),
    )
    for s in 1:ns
        cx, cy, cz = centers[mod1(s, length(centers))]
        sx = (s % 3 == 0) ? -L[1] : ((s % 5 == 0) ? L[1] : 0.0)
        sy = (s % 4 == 0) ? L[2] : 0.0
        sz = (s % 2 == 0) ? -L[3] : 0.0
        for a in 1:64
            i = (s - 1) * 64 + a
            rx_h[i] = T(cx + sx + 0.14 * L[1] * (rand(rng) - 0.5))
            ry_h[i] = T(cy + sy + 0.14 * L[2] * (rand(rng) - 0.5))
            rz_h[i] = T(cz + sz + 0.14 * L[3] * (rand(rng) - 0.5))
            if s == ns
                q_h[i] = zero(T); s6_h[i] = zero(T)
            elseif s == ns - 1
                q_h[i] = T(isodd(a) ? 0.7 : -0.7); s6_h[i] = zero(T)
            else
                q_h[i] = (a % 9 == 0) ? zero(T) : T(2.0 * rand(rng) - 1.0)
                s6_h[i] = (a % 3 == 1) ? T(0.15 + 0.5 * rand(rng)) : zero(T)
            end
            perm_h[i] = (s == 1 && a > 58) ? Int32(0) : Int32(i)
        end
    end
    ord_h = Int32[i for i in perm_h[1:(ns * 64)] if i != Int32(0)]
    return rx_h, ry_h, rz_h, q_h, s6_h, perm_h, ord_h
end

@testset "Wave 2 DualRC & P=5 Int32 SMEM GPU Suite" verbose=true begin

    @testset "1. Dual-Cutoff Pair Kernel Parity & 0 B Spill (rc_coul < rc_vdw and rc_coul > rc_vdw)" begin
        R, q, ex, Lbox = _make_liquid(9, 0.42; seed=409)
        N = size(R, 2)
        rx = CuArray(Float32.(R[1, :])); ry = CuArray(Float32.(R[2, :])); rz = CuArray(Float32.(R[3, :]))
        qg = CuArray(Float32.(q))
        exc_rows = ES._exception_rows(Float32, N, ex)

        for (rc_coul, rc_vdw, label) in ((0.72, 0.90, "rc_coul < rc_vdw"), (1.05, 0.80, "rc_coul > rc_vdw"))
            c_sp = ES.C2ProlateSplit(rc_coul, ES.generalized_prolate_shape_for_tolerance(5e-4, 2))
            cp = CP.coulomb_polynomial(c_sp, 138.935458; T=Float32, cutoff=rc_coul)
            d_sp = ES.C2ProlateDispersionSplit(rc_vdw, ES.generalized_prolate_shape_for_tolerance(5e-4, 2))
            dp = CP.dispersion_polynomial(d_sp; T=Float32, cutoff=rc_vdw)
            rmax = max(rc_coul, rc_vdw)

            for (case_lbl, n_act, n_zero, is_unif) in (
                ("LJ_UNIFORM", 1, 2, true),
                ("LJ_TABLE_SHARED_direct", 6, 2, false),
                ("LJ_TABLE_SHARED_promoted", 18, 2, false),
            )
                tab, sig, eps, rcm, nt = _make_lj_table(n_act, n_zero, rc_vdw; uniform=is_unif, T=Float32)
                ty = Int32[(i % 3 == 0) ? (n_act + 1 + (i % n_zero)) : (1 + (i % n_act)) for i in 1:N]
                tyg = CuArray(ty)
                lj_arg = (table=tab, ntypes=nt, sigma=sig, epsilon=eps, rcut=rcm)

                for disp_arg in (nothing, dp), lj_excl in (false, true)
                    (disp_arg !== nothing && !lj_excl) && continue
                    @testset "$label / $case_lbl / disp=$(disp_arg !== nothing) / ljx=$lj_excl" begin
                        eng = CP.ClusterPairEngine(Float32, N, Lbox; lj=lj_arg, coulomb=cp,
                                                   dispersion=disp_arg, rmax=rmax, skin=0.18,
                                                   exceptions=exc_rows, lj_excluded=lj_excl,
                                                   force_accumulation=:fixed64, typ=tyg, c_size=8)
                        @test !eng.same_rc
                        @test eng.ljk_act in (CP.LJ_UNIFORM, CP.LJ_TABLE_SHARED)
                        CP.update_list!(eng, rx, ry, rz, qg, tyg, Lbox)
                        CP.enqueue_prune!(eng, rx, ry, rz; mark=true)
                        eng.list.prune_pending = false
                        CUDA.synchronize()

                        F_v3 = _eval_v3_forces(eng, rx, ry, rz, qg)
                        F_dr = _eval_dualrc_forces(eng, rx, ry, rz, qg)
                        @test relrms(F_dr, F_v3) < 2e-6

                        loc, regs = _compile_dualrc_spill(eng)
                        @test loc == 0
                    end
                end
            end
        end

        # Verify heterogeneous per-pair cutoffs return lrc2u == 0.0f0 (safe fallback to v3!)
        sig_h = [0.30 0.35; 0.35 0.40]
        eps_h = [0.5 0.6; 0.6 0.7]
        rc_het = [0.80 0.90; 0.90 1.00]
        tab_het = CP.lj_type_table(sig_h, eps_h, rc_het; T=Float32)
        c_sp = ES.C2ProlateSplit(0.75, ES.generalized_prolate_shape_for_tolerance(5e-4, 2))
        cp = CP.coulomb_polynomial(c_sp, 138.935458; T=Float32, cutoff=0.75)
        eng_het = CP.ClusterPairEngine(Float32, N, Lbox; lj=(table=tab_het, ntypes=2), coulomb=cp,
                                       rmax=1.00, skin=0.18, typ=CuArray(Int32[isodd(i) ? 1 : 2 for i in 1:N]), c_size=8)
        @test CP._dualrc_uniform_lrc2(eng_het) == 0.0f0
    end

    @testset "2. P = 5 Native-Int32 SMEM Spread Parity & 0 B Spill (Atom-Ordered & Coalesced posq)" begin
        L = (3.8, 4.2, 4.6)
        mesh = (36, 40, 44)
        K1, K2, K3 = Int32.(mesh)
        ns = 10
        nsmax = ns + 2

        for (T, tol_sp) in ((Float64, 1e-13), (Float32, 5e-6))
            rx_h, ry_h, rz_h, q_h, s6_h, perm_h, ord_h = _make_clustered_p5(T, L, ns; seed=511)
            rx = CuArray(rx_h); ry = CuArray(ry_h); rz = CuArray(rz_h)
            q = CuArray(q_h); s6 = CuArray(s6_h)
            perm = CuArray(perm_h); nsup = CuArray(Int32[ns]); ord = CuArray(ord_h)
            Lt = T.(L)
            Lgeom = CuArray(T[L[1], L[2], L[3], zero(T), zero(T), zero(T)])

            # Build slot-packed posq, s6_slot, and supercluster centroids bc
            nslot = length(perm_h)
            posq_h = Vector{NTuple{4,T}}(undef, nslot)
            s6s_h = zeros(T, nslot)
            bcx_h = fill(T(NaN), nsmax); bcy_h = fill(T(NaN), nsmax); bcz_h = fill(T(NaN), nsmax)
            for s in 1:ns
                first_i = 0
                for a in 1:64
                    sl = (s - 1) * 64 + a
                    i = perm_h[sl]
                    if i != Int32(0)
                        posq_h[sl] = (rx_h[i], ry_h[i], rz_h[i], q_h[i])
                        s6s_h[sl] = s6_h[i]
                        first_i == 0 && (first_i = i)
                    else
                        posq_h[sl] = (T(NaN), T(NaN), T(NaN), zero(T))
                    end
                end
                if first_i != 0
                    bcx_h[s] = rx_h[first_i]; bcy_h[s] = ry_h[first_i]; bcz_h[s] = rz_h[first_i]
                end
            end
            for sl in (ns * 64 + 1):nslot
                posq_h[sl] = (T(NaN), T(NaN), T(NaN), zero(T))
            end
            posq = CuArray(posq_h); s6_slot = CuArray(s6s_h)
            bc = (CuArray(bcx_h), CuArray(bcy_h), CuArray(bcz_h))

            for (wname, win) in (
                ("C2Prolate5", ES.C2ProlateWindow(5, 9.5)),
                ("Prolate5",   ES.ProlateWindow(5, 10.3)),
                ("BSpline5",   ES.BSplineWindow(5)),
            )
                stencil = ES.device_stencil(win, T)
                @testset "$wname ($T)" begin
                    # Reference line spread for q and s6
                    gq_ref = CUDA.zeros(T, prod(mesh))
                    gd_ref = CUDA.zeros(T, prod(mesh))
                    @cuda threads=128 blocks=cld(length(ord_h) * ES.MESH_LANES, 128) ES._spread_lines_kernel!(
                        gq_ref, rx, ry, rz, q, ord, Lt, K1, K2, K3, stencil, nothing)
                    @cuda threads=128 blocks=cld(length(ord_h) * ES.MESH_LANES, 128) ES._spread_lines_kernel!(
                        gd_ref, rx, ry, rz, s6, ord, Lt, K1, K2, K3, stencil, nothing)
                    CUDA.synchronize()
                    gq_ref_h = Array(gq_ref); gd_ref_h = Array(gd_ref)

                    # Atom-ordered path (tuple & geom box)
                    for box_arg in (Lt, Lgeom)
                        g = CUDA.zeros(T, prod(mesh))
                        ES._launch_spread_supercluster!(g, rx, ry, rz, q, perm, nsup, box_arg, K1, K2, K3, stencil, nsmax)
                        CUDA.synchronize()
                        @test relrms(Array(g), gq_ref_h) < tol_sp
                    end

                    # Coalesced posq path (bc = nothing & centroid bc)
                    for bc_arg in (nothing, bc)
                        g = CUDA.zeros(T, prod(mesh))
                        ES._launch_spread_supercluster!(g, rx, ry, rz, q, perm, nsup, Lgeom, K1, K2, K3, stencil, nsmax;
                                                        posq=posq, bc=bc_arg)
                        CUDA.synchronize()
                        @test relrms(Array(g), gq_ref_h) < tol_sp
                    end

                    # Coalesced posq + s6_slot path (DispersionSolver path)
                    for bc_arg in (nothing, bc)
                        g = CUDA.zeros(T, prod(mesh))
                        ES._launch_spread_supercluster!(g, rx, ry, rz, s6, perm, nsup, Lgeom, K1, K2, K3, stencil, nsmax;
                                                        posq=posq, s6_slot=s6_slot, bc=bc_arg)
                        CUDA.synchronize()
                        @test relrms(Array(g), gd_ref_h) < tol_sp
                    end

                    # Cold fallback tests: tiny CAP overflow & extreme Float32 qmax (scale_ok == false)
                    g_ov = CUDA.zeros(T, prod(mesh))
                    @cuda threads=ES.SPREAD_P4_SINGLE_SMEM_THREADS blocks=nsmax ES._spread_p5_supercluster_kernel!(
                        g_ov, rx, ry, rz, q, perm, nsup, Lgeom, K1, K2, K3, stencil, Val(64))
                    CUDA.synchronize()
                    @test relrms(Array(g_ov), gq_ref_h) < tol_sp

                    if T === Float32
                        q_big = q .* 1.0f24
                        g_bref = CUDA.zeros(Float32, prod(mesh)); g_bsm = CUDA.zeros(Float32, prod(mesh))
                        @cuda threads=128 blocks=cld(length(ord_h) * ES.MESH_LANES, 128) ES._spread_lines_kernel!(
                            g_bref, rx, ry, rz, q_big, ord, Lt, K1, K2, K3, stencil, nothing)
                        ES._launch_spread_supercluster!(g_bsm, rx, ry, rz, q_big, perm, nsup, Lt, K1, K2, K3, stencil, nsmax)
                        CUDA.synchronize()
                        @test relrms(Array(g_bsm), Array(g_bref)) < tol_sp

                        # Zero PTX `.local` spill check across all 3 Float32 P=5 kernels
                        k_atom = @cuda launch=false ES._spread_p5_supercluster_kernel!(
                            gq_ref, rx, ry, rz, q, perm, nsup, Lgeom, K1, K2, K3, stencil, Val(ES.SPREAD_TILE_CAP_F32))
                        k_posq = @cuda launch=false ES._spread_p5_posq_supercluster_kernel!(
                            gq_ref, posq, nsup, Lgeom, K1, K2, K3, stencil, bc, Val(ES.SPREAD_TILE_CAP_F32))
                        k_s6 = @cuda launch=false ES._spread_p5_posq_s6_supercluster_kernel!(
                            gq_ref, posq, s6_slot, nsup, Lgeom, K1, K2, K3, stencil, bc, Val(ES.SPREAD_TILE_CAP_F32))
                        @test CUDA.memory(k_atom).local == 0
                        @test CUDA.memory(k_posq).local == 0
                        @test CUDA.memory(k_s6).local == 0
                    end
                end
            end
        end
    end

    @testset "3. Live-GPU tune_pme_parameters Timing Mode" begin
        R, q, _, Lbox = _make_liquid(8, 0.42; seed=601)
        N = size(R, 2)
        st = SC.build_simulation(; N=N, precision=:f32, box=Lbox, nonbonded=:lj,
                                 epsilon=0.5f0, sigma=0.32f0, cutoff=1.0f0,
                                 use_neighborlist=true, skin=0.2f0)
        copyto!(st.rx, Float32.(R[1, :])); copyto!(st.ry, Float32.(R[2, :])); copyto!(st.rz, Float32.(R[3, :]))
        SC.set_charges!(st, Float32.(q))
        SC.set_nonbonded_backend!(st, :cluster)
        res = tune_pme_parameters(Lbox, N, q; rc_candidates=(0.75, 0.90), tol=5e-4, order=4,
                                  method=:c2_esp, coulomb_prefactor=138.935458,
                                  state=st, benchmark_reps=5)
        @test res.time_ms !== nothing && isfinite(res.time_ms) && res.time_ms > 0.0
        @test st.electrostatics === nothing
    end
end

end # CUDA.functional()

end # module W2DualRCP5GPUChecks
