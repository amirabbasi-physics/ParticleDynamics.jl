module P1DEClusterPerfGPUChecks
# Targeted GPU test suite for Phase 1D+1E ClusterPairs optimizations:
#   1. OPLS-AA geometric (`LJ_SEPARABLE`, `n_act = 20`) promoted to `SLJP2` fast path (`Float32` & `Float64`)
#   2. High-type-count (`n_act = 48`) Lorentz–Berthelot `LJ_LB_SHARED` with 8B `LDG.64` + SMEM `sli`
#   3. Zero-LJ warp-skip (`tyj == 0`) with mixed & all-zero LJ clusters + exclusions (`plain` & `DISP`)
#   4. Capped `_scatter_kernel!` / `_scatter_scalar_kernel!` (`counts[CL_NS] * SUPER`, `i == 0` skip)
#      & fused rebuild-step assign+pack+bbox verification
#   5. `0 B` PTX `.local` spill check & aliased SMEM bounds on every modified F32 kernel
using Test, CUDA, ParticleDynamics, Random, LinearAlgebra

const SC  = ParticleDynamics.SimulationCore
const DE  = ParticleDynamics.DeviceEngine
const CP  = ParticleDynamics.ClusterPairs
const ESX = ParticleDynamics.Electrostatics

relF(a, b) = norm(a .- b) / max(norm(b), 1e-30)

function _liquid_coords(n1::Int, a::Float64; seed::Int=201)
    rng = MersenneTwister(seed)
    L = (n1 * a, n1 * a, n1 * a)
    N = n1^3
    R = zeros(3, N)
    k = 0
    for ix in 0:(n1 - 1), iy in 0:(n1 - 1), iz in 0:(n1 - 1)
        k += 1
        R[1, k] = mod((ix + 0.5) * a + 0.025 * randn(rng), L[1])
        R[2, k] = mod((iy + 0.5) * a + 0.025 * randn(rng), L[2])
        R[3, k] = mod((iz + 0.5) * a + 0.025 * randn(rng), L[3])
    end
    q = [iseven(i) ? 0.5 : -0.5 for i in 1:N]
    q .-= sum(q) / N
    ex = [(2m - 1, 2m, iseven(m) ? 0.5 : 0.0) for m in 1:(N ÷ 2)]
    bonded = [(2m - 1, 2m) for m in 1:(N ÷ 2)]
    return R, q, ex, bonded, L
end

# OPLS-AA geometric combining table: σ_ab = √(σ_a σ_b), ε_ab = √(ε_a ε_b) -> exact LJ_SEPARABLE
function _build_opls_table(n_act::Int, n_zero::Int, rc::Float64; shift::Bool=false, T::Type=Float32)
    nt = n_act + n_zero
    sig_d = [a <= n_act ? (0.24 + 0.005 * a) : 0.0 for a in 1:nt]
    eps_d = [a <= n_act ? (0.16 + 0.032 * a) : 0.0 for a in 1:nt]
    sig = [eps_d[a] > 0 && eps_d[b] > 0 ? sqrt(sig_d[a] * sig_d[b]) : 0.0 for a in 1:nt, b in 1:nt]
    eps = [sqrt(eps_d[a] * eps_d[b]) for a in 1:nt, b in 1:nt]
    rcm = [eps[a, b] > 0 ? rc : 0.0 for a in 1:nt, b in 1:nt]
    tab = CP.lj_type_table(sig, eps, rcm; T=T, shift=shift)
    return tab, sig, eps, rcm, nt
end

# High-type-count Lorentz–Berthelot table: σ_ab = (σ_a + σ_b)/2, ε_ab = √(ε_a ε_b)
function _build_lb_table(n_act::Int, n_zero::Int, rc::Float64; shift::Bool=false, T::Type=Float32)
    nt = n_act + n_zero
    sig_d = [a <= n_act ? (0.22 + 0.003 * a) : 0.0 for a in 1:nt]
    eps_d = [a <= n_act ? (0.12 + 0.018 * a) : 0.0 for a in 1:nt]
    sig = [eps_d[a] > 0 && eps_d[b] > 0 ? 0.5 * (sig_d[a] + sig_d[b]) : 0.0 for a in 1:nt, b in 1:nt]
    eps = [sqrt(eps_d[a] * eps_d[b]) for a in 1:nt, b in 1:nt]
    rcm = [eps[a, b] > 0 ? rc : 0.0 for a in 1:nt, b in 1:nt]
    tab = CP.lj_type_table(sig, eps, rcm; T=T, shift=shift)
    return tab, sig, eps, rcm, sig_d, eps_d, nt
end

function _eval_general_ref!(eng::CP.ClusterPairEngine{T}, rx, ry, rz, q,
                            fx_r, fy_r, fz_r, Ep_r, V_r) where {T}
    L = eng.list
    rp2 = nextfloat(max(T(Float64(eng.rmax)^2), eng.lrc2u, eng.coul.rc2, eng.disp.rc2))
    ljk_fb, ljp_fb, n_fb = CP._fallback_lj_args(eng)
    cx, cy, cz = CP._use_f32_shift_active(eng) ? (L.posq, L.posq, L.posq) : (L.xs, L.ys, L.zs)
    k = CP._split_factor(L.NSmax)
    args = (CP._slot_forces(eng), eng.Ec, eng.Vc, cx, cy, cz, L.qs, L.ts, L.s6, L.s12,
            L.sciw, L.cjw, L.m8w, L.xidw, L.masks, L.counts, L.geom,
            ljp_fb, eng.lj_uniform, n_fb, eng.lrc2u, eng.irc6, eng.coul, eng.disp, eng.ljsw,
            k, L.m8o, rp2, Val(k != Int32(1)), Val(ljk_fb), Val(eng.lj_excluded), Val(eng.coulomb),
            Val(true), Val(eng.irc6 != zero(T)), Val(false), eng.vtrace, Val(false),
            Val(eng.dispersion), Val(eng.same_rc))
    @cuda threads=CP.SUPER blocks=(L.NSmax * Int(k)) CP._cluster_pair_kernel!(args...)
    CP.enqueue_scatter!(eng, rx, ry, rz, q, fx_r, fy_r, fz_r, Ep_r, V_r, true)
    CUDA.synchronize()
    return nothing
end

function _eval_all_modes(eng::CP.ClusterPairEngine{T}, rx, ry, rz, q, typ, box;
                         check_trace::Bool=true, check_add::Bool=true) where {T}
    N = length(rx)
    fx_n = CUDA.zeros(T, N); fy_n = CUDA.zeros(T, N); fz_n = CUDA.zeros(T, N)
    fx_s = CUDA.zeros(T, N); fy_s = CUDA.zeros(T, N); fz_s = CUDA.zeros(T, N)
    fx_f = CUDA.zeros(T, N); fy_f = CUDA.zeros(T, N); fz_f = CUDA.zeros(T, N)
    fx_r = CUDA.zeros(T, N); fy_r = CUDA.zeros(T, N); fz_r = CUDA.zeros(T, N)
    Ep_f = CUDA.zeros(T, N); V_f = CUDA.zeros(T, N, 6)
    Ep_r = CUDA.zeros(T, N); V_r = CUDA.zeros(T, N, 6)

    CP.update_list!(eng, rx, ry, rz, q, typ, box)
    CP.enqueue_prune!(eng, rx, ry, rz; mark=true)
    eng.list.prune_pending = false
    CUDA.synchronize()

    _eval_general_ref!(eng, rx, ry, rz, q, fx_r, fy_r, fz_r, Ep_r, V_r)

    fill!(eng.vtrace, 0.0)
    CP.enqueue_pairs!(eng, Val(:none), Val(false); trace=check_trace)
    CP.enqueue_scatter!(eng, rx, ry, rz, q, fx_n, fy_n, fz_n, Ep_f, V_f, Val(:none); trace=check_trace)
    CUDA.synchronize()
    vt_none = Array(eng.vtrace)[1]
    fc_zero = all(iszero, Array(CP._slot_forces(eng)))

    CP.enqueue_pairs!(eng, Val(:scalar), Val(false))
    CP.enqueue_scatter!(eng, rx, ry, rz, q, fx_s, fy_s, fz_s, Ep_f, V_f, Val(:scalar))
    CUDA.synchronize()
    e_scal = Array(eng.E_scalar)[1]

    CP.enqueue_pairs!(eng, Val(:full), Val(false))
    CP.enqueue_scatter!(eng, rx, ry, rz, q, fx_f, fy_f, fz_f, Ep_f, V_f, Val(:full))
    CUDA.synchronize()

    Fn = vcat(Float64.(Array(fx_n))', Float64.(Array(fy_n))', Float64.(Array(fz_n))')
    Fs = vcat(Float64.(Array(fx_s))', Float64.(Array(fy_s))', Float64.(Array(fz_s))')
    Ff = vcat(Float64.(Array(fx_f))', Float64.(Array(fy_f))', Float64.(Array(fz_f))')
    Fr = vcat(Float64.(Array(fx_r))', Float64.(Array(fy_r))', Float64.(Array(fz_r))')
    Er = sum(Float64, Array(Ep_r))
    Ef = sum(Float64, Array(Ep_f))
    Vr_tr = sum(Float64, Array(V_r)[:, 1:3])

    add_err = 0.0
    if check_add
        fx_a = CUDA.fill(T(1.5), N); fy_a = CUDA.fill(T(-2.25), N); fz_a = CUDA.fill(T(0.75), N)
        CP.enqueue_pairs!(eng, Val(:none), Val(false))
        CP.enqueue_scatter!(eng, rx, ry, rz, q, fx_a, fy_a, fz_a, Ep_f, V_f, Val(:none); add=true)
        CUDA.synchronize()
        Fa = vcat((Float64.(Array(fx_a)) .- 1.5)', (Float64.(Array(fy_a)) .+ 2.25)', (Float64.(Array(fz_a)) .- 0.75)')
        add_err = relF(Fa, Fn)
    end

    return (
        dF_none = relF(Fn, Fr),
        dF_scal = relF(Fs, Fr),
        dF_full = relF(Ff, Fr),
        dE_scal = abs(e_scal - Er) / max(abs(Er), 1.0),
        dE_full = abs(Ef - Er) / max(abs(Er), 1.0),
        dV_tr   = check_trace ? abs(vt_none - Vr_tr) / max(abs(Vr_tr), 1.0) : 0.0,
        add_err = add_err,
        fc_zero = fc_zero,
    )
end

@testset "Phase 1D+1E ClusterPairs Performance & Generality" verbose=true begin
    R, q, ex, bonded, Lbox = _liquid_coords(9, 0.39; seed=211)
    N = size(R, 2)
    rc = 0.9
    c_sp = ESX.C2ProlateSplit(rc, ESX.generalized_prolate_shape_for_tolerance(5e-4, 2))
    d_sp = ESX.C2ProlateDispersionSplit(rc, ESX.generalized_prolate_shape_for_tolerance(5e-4, 2))

    @testset "1. OPLS-AA Geometric (LJ_SEPARABLE, n_act=20) -> SLJP2 Fast Path (F32 & F64)" begin
        for (T, tol) in ((Float32, 2e-6), (Float64, 1e-12))
            rx = CuArray(T.(R[1, :])); ry = CuArray(T.(R[2, :])); rz = CuArray(T.(R[3, :]))
            qg = CuArray(T.(q))
            cp = CP.coulomb_polynomial(c_sp, 138.935458; T=T, cutoff=rc)
            dp = CP.dispersion_polynomial(d_sp; T=T, cutoff=rc)
            exc_rows = ESX._exception_rows(T, N, ex)
            ty = Int32[(i % 3 == 0) ? (21 + (i % 4)) : (1 + (i % 20)) for i in 1:N]
            tyg = CuArray(ty)

            for (shift_flag, disp_arg) in ((false, nothing), (true, nothing), (false, dp))
                tab, sig, eps, rcm, nt = _build_opls_table(20, 4, rc; shift=shift_flag, T=T)
                eng = CP.ClusterPairEngine(T, N, Lbox;
                                           lj=(table=tab, ntypes=nt, sigma=sig, epsilon=eps, rcut=rcm, shift=shift_flag),
                                           coulomb=cp, dispersion=disp_arg, rmax=rc, skin=0.2,
                                           exceptions=exc_rows, lj_excluded=(disp_arg !== nothing),
                                           force_accumulation=(T === Float32 ? :fixed64 : :float32), typ=tyg, c_size=8)
                @test eng.ljk == CP.LJ_SEPARABLE
                @test eng.n_act == Int32(20)
                @test eng.ljk_act == CP.LJ_TABLE_SHARED
                tmap = Array(eng.typ_map)
                @test tmap[1:20] == Int32.(1:20)
                @test all(==(Int32(0)), tmap[21:24])

                res = _eval_all_modes(eng, rx, ry, rz, qg, tyg, Lbox)
                @test res.fc_zero
                @test res.dF_none < tol
                @test res.dF_scal < tol
                @test res.dF_full < tol
                @test res.dE_scal < tol
                @test res.dE_full < tol
                @test res.dV_tr   < 10 * tol
                @test res.add_err < tol
            end

            # Multi-step DeviceEngine MD on OPLS-AA n_act=20
            tab, sig, eps, rcm, nt = _build_opls_table(20, 4, rc; shift=false, T=T)
            st = SC.build_simulation(; N=N, box=Lbox, nonbonded=:lj, cutoff=T(rc), skin=T(0.18), cap=Int32(512),
                                     epsilon=T(0.5), sigma=T(0.30), mass=T(14.0), dt=T(0.001),
                                     precision=(T === Float64 ? :f64 : :f32), charges=q,
                                     spatial_reorder=false, neigh_interval=10_000,
                                     nonbonded_backend=:cluster,
                                     force_accumulation=(T === Float32 ? :fixed64 : :auto))
            copyto!(st.rx, T.(R[1, :])); copyto!(st.ry, T.(R[2, :])); copyto!(st.rz, T.(R[3, :]))
            rng = MersenneTwister(213)
            V0 = randn(rng, 3, N) .* 0.04; V0 .-= sum(V0; dims=2) ./ N
            copyto!(st.vx, T.(V0[1, :])); copyto!(st.vy, T.(V0[2, :])); copyto!(st.vz, T.(V0[3, :]))
            copyto!(st.typeid, ty)
            st.sigma_pair = CuArray(T.(sig)); st.epsilon_pair = CuArray(T.(eps)); st.rcut_pair = CuArray(T.(rcm))
            SC.set_nonbonded_backend!(st, :cluster; skin=0.18, prune_buffer=0.08, list_intervals=(10, 5))
            espec = ESX.ElectrostaticsSpec(coulomb_prefactor=138.935458, real_cutoff=rc,
                                           split=c_sp,
                                           window=ESX.C2ProlateWindow(4, ESX.generalized_prolate_shape_for_tolerance(5e-4, 3)),
                                           mesh=(32, 32, 32), influence=:c2_esp)
            SC.attach_electrostatics!(st, espec; exceptions=[(i, j, s, 0.0) for (i, j, s) in ex])
            SC.evaluate_forces_into_f!(st, true); CUDA.synchronize()
            @test st.cluster.ljk == CP.LJ_SEPARABLE
            @test st.cluster.ljk_act == CP.LJ_TABLE_SHARED
            @test st.cluster.n_act == Int32(20)
            spec = SC.baoab(st; gamma=fill(T(1.0), N), temperature=T(2.5), dt=T(0.001))
            SC.step_many!(st, spec, T(0.001), 20; compute_energy=false)
            DE.synchronize_state!(st)
            @test all(isfinite, Array(st.rx)) && all(isfinite, Array(st.fx))
            st.engine !== nothing && DE._dispose!(st.engine)
        end
    end

    @testset "2. High-Type-Count (n_act=48) LB LJ_LB_SHARED (8B LDG.64 + SMEM sli)" begin
        for (T, tol) in ((Float32, 2e-6), (Float64, 1e-12))
            rx = CuArray(T.(R[1, :])); ry = CuArray(T.(R[2, :])); rz = CuArray(T.(R[3, :]))
            qg = CuArray(T.(q))
            cp = CP.coulomb_polynomial(c_sp, 138.935458; T=T, cutoff=rc)
            dp = CP.dispersion_polynomial(d_sp; T=T, cutoff=rc)
            ty = Int32[(i % 3 == 0) ? (49 + (i % 8)) : (1 + (i % 48)) for i in 1:N]
            tyg = CuArray(ty)
            lj_ex = [(bonded[m][1], bonded[m][2], 0.5) for m in 1:2:length(bonded)]
            ex_rows, corr = CP.bond_exclusion_rows(T, N, bonded, ex; coulomb=true, typ=tyg, lj_exceptions=lj_ex)

            for (shift_flag, disp_arg) in ((false, nothing), (true, nothing), (false, dp))
                tab, sig, eps, rcm, sig_d, eps_d, nt = _build_lb_table(48, 8, rc; shift=shift_flag, T=T)
                eng = CP.ClusterPairEngine(T, N, Lbox;
                                           lj=(table=tab, ntypes=nt, sigma=sig, epsilon=eps, rcut=rcm, shift=shift_flag),
                                           coulomb=cp, dispersion=disp_arg, rmax=rc, skin=0.2,
                                           exceptions=ex_rows, lj_excluded=true, corrections=corr,
                                           force_accumulation=(T === Float32 ? :fixed64 : :float32), typ=tyg, c_size=8)
                @test eng.ljk == CP.LJ_LB_SHARED
                @test eng.ljk_act == CP.LJ_LB_SHARED
                @test eng.n_act == Int32(48)
                @test eltype(eng.lb_ljp_act) === NTuple{2,T}
                T === Float32 && (@test sizeof(eltype(eng.lb_ljp_act)) == 8)
                lb_h = Array(eng.lb_ljp_act)
                @test length(lb_h) == 48
                for a in 1:48
                    @test lb_h[a][1] ≈ T(0.5 * sig_d[a]) rtol = (T === Float32 ? 1f-6 : 1e-14)
                    @test lb_h[a][2] ≈ T(sqrt(4.0 * eps_d[a])) rtol = (T === Float32 ? 1f-6 : 1e-14)
                end

                res = _eval_all_modes(eng, rx, ry, rz, qg, tyg, Lbox)
                @test res.fc_zero
                @test res.dF_none < tol
                @test res.dF_scal < tol
                @test res.dF_full < tol
                @test res.dE_scal < tol
                @test res.dE_full < tol
                @test res.dV_tr   < 10 * tol
                @test res.add_err < tol
            end
        end
    end

    @testset "3. Zero-LJ Warp-Skip (tyj == 0) with Mixed & All-Zero Clusters + Exclusions" begin
        rx = CuArray(Float32.(R[1, :])); ry = CuArray(Float32.(R[2, :])); rz = CuArray(Float32.(R[3, :]))
        qg = CuArray(Float32.(q))
        cp = CP.coulomb_polynomial(c_sp, 138.935458; T=Float32, cutoff=rc)
        dp = CP.dispersion_polynomial(d_sp; T=Float32, cutoff=rc)

        # (a) 90% zero-LJ + 10% active across LJ_UNIFORM, LJ_TABLE_SHARED (CAP=256), and LJ_LB_SHARED (n_act=48)
        tab_u = CP.lj_type_table([0.315 0.0; 0.0 0.0], [0.64 0.0; 0.0 0.0], [rc 0.0; 0.0 0.0]; T=Float32)
        ty_sparse_u = Int32[(i % 10 == 0) ? 1 : 2 for i in 1:N]
        tyg_su = CuArray(ty_sparse_u)
        ex_u, corr_u = CP.bond_exclusion_rows(Float32, N, bonded, ex; coulomb=true, typ=tyg_su)
        for disp_arg in (nothing, dp)
            eng = CP.ClusterPairEngine(Float32, N, Lbox; lj=(table=tab_u, ntypes=2), coulomb=cp,
                                       dispersion=disp_arg, rmax=rc, skin=0.2, exceptions=ex_u,
                                       lj_excluded=true, corrections=corr_u,
                                       force_accumulation=:fixed64, typ=tyg_su, c_size=8)
            @test eng.ljk_act == CP.LJ_UNIFORM
            res = _eval_all_modes(eng, rx, ry, rz, qg, tyg_su, Lbox)
            @test res.fc_zero && res.dF_none < 2e-6 && res.dF_scal < 2e-6 && res.dE_scal < 2e-6 && res.dV_tr < 2e-5
        end

        tab4, sig4, eps4, rcm4, _, _, nt4 = _build_lb_table(3, 1, rc; T=Float32)
        ty_sparse_4 = Int32[(i % 10 == 0) ? (1 + ((i ÷ 10) % 3)) : 4 for i in 1:N]
        tyg_s4 = CuArray(ty_sparse_4)
        lj_ex4 = [(bonded[m][1], bonded[m][2], 0.5) for m in 1:2:length(bonded)]
        ex_4, corr_4 = CP.bond_exclusion_rows(Float32, N, bonded, ex; coulomb=true, typ=tyg_s4, lj_exceptions=lj_ex4)
        for disp_arg in (nothing, dp)
            eng = CP.ClusterPairEngine(Float32, N, Lbox;
                                       lj=(table=tab4, ntypes=nt4, sigma=sig4, epsilon=eps4, rcut=rcm4),
                                       coulomb=cp, dispersion=disp_arg, rmax=rc, skin=0.2,
                                       exceptions=ex_4, lj_excluded=true, corrections=corr_4,
                                       force_accumulation=:fixed64, typ=tyg_s4, c_size=8)
            @test eng.ljk_act == CP.LJ_TABLE_SHARED
            res = _eval_all_modes(eng, rx, ry, rz, qg, tyg_s4, Lbox)
            @test res.fc_zero && res.dF_none < 2e-6 && res.dF_scal < 2e-6 && res.dE_scal < 2e-6 && res.dV_tr < 2e-5
        end

        # (b) 100% zero-LJ particle assignment inside an active LJ_TABLE_SHARED table -> every warp takes !has_lj_j
        ty_all_z = fill(Int32(4), N)
        tyg_az = CuArray(ty_all_z)
        ex_az, corr_az = CP.bond_exclusion_rows(Float32, N, bonded, ex; coulomb=true, typ=tyg_az)
        eng_az = CP.ClusterPairEngine(Float32, N, Lbox;
                                      lj=(table=tab4, ntypes=nt4, sigma=sig4, epsilon=eps4, rcut=rcm4),
                                      coulomb=cp, rmax=rc, skin=0.2, exceptions=ex_az,
                                      lj_excluded=true, corrections=corr_az,
                                      force_accumulation=:fixed64, typ=tyg_az, c_size=8)
        @test eng_az.ljk_act == CP.LJ_TABLE_SHARED
        res_az = _eval_all_modes(eng_az, rx, ry, rz, qg, tyg_az, Lbox)
        @test res_az.fc_zero && res_az.dF_none < 2e-6 && res_az.dF_scal < 2e-6 && res_az.dE_scal < 2e-6
    end

    @testset "4. Capped _scatter_kernel! / _scatter_scalar_kernel! & Fused Rebuild Pack" begin
        # N = 777 (not multiple of 64) guarantees both partial super-clusters (i == 0 padding) and NS < NSmax
        rng = MersenneTwister(223)
        N_p = 777
        L_p = (3.8, 3.8, 3.8)
        R_p = zeros(3, N_p)
        n1 = ceil(Int, cbrt(N_p))
        a = L_p[1] / n1
        k = 0
        for ix in 0:(n1 - 1), iy in 0:(n1 - 1), iz in 0:(n1 - 1)
            k >= N_p && break
            k += 1
            R_p[1, k] = mod((ix + 0.5) * a + 0.02 * randn(rng), L_p[1])
            R_p[2, k] = mod((iy + 0.5) * a + 0.02 * randn(rng), L_p[2])
            R_p[3, k] = mod((iz + 0.5) * a + 0.02 * randn(rng), L_p[3])
        end
        q_p = [iseven(i) ? 0.4 : -0.4 for i in 1:N_p]; q_p .-= sum(q_p) / N_p
        ty_p = Int32[1 + (i % 3) for i in 1:N_p]
        rx = CuArray(Float32.(R_p[1, :])); ry = CuArray(Float32.(R_p[2, :])); rz = CuArray(Float32.(R_p[3, :]))
        qg = CuArray(Float32.(q_p)); tyg = CuArray(ty_p)
        cp = CP.coulomb_polynomial(c_sp, 138.935458; T=Float32, cutoff=rc)
        tab4, sig4, eps4, rcm4, _, _, nt4 = _build_lb_table(3, 1, rc; T=Float32)

        for fa in (:fixed64, :float32)
            eng = CP.ClusterPairEngine(Float32, N_p, L_p;
                                       lj=(table=tab4, ntypes=nt4, sigma=sig4, epsilon=eps4, rcut=rcm4),
                                       coulomb=cp, rmax=rc, skin=0.2, force_accumulation=fa, typ=tyg, c_size=8)
            CP.update_list!(eng, rx, ry, rz, qg, tyg, L_p)
            CP.enqueue_prune!(eng, rx, ry, rz; mark=true)
            eng.list.prune_pending = false
            CUDA.synchronize()

            L0 = eng.list
            ns = Int(Array(L0.counts)[CP.CL_NS])
            n_live = ns * CP.SUPER
            perm_h = Array(L0.perm)
            sof_h = Array(L0.slot_of)
            ord_h = Array(L0.order)

            # Verify fused assign+pack+bbox invariants: bijection, order, partial super-clusters, tail slots
            @test 0 < ns < L0.NSmax
            @test length(ord_h) == N_p && sort(ord_h) == collect(1:N_p)
            for i in 1:N_p
                @test perm_h[sof_h[i] + 1] == i
            end
            pad_slot = findfirst(s -> perm_h[s] == Int32(0), 1:n_live)
            tail_slot = n_live + 1
            @test pad_slot !== nothing
            @test tail_slot <= L0.nslot
            @test all(==(Int32(0)), perm_h[tail_slot:L0.nslot])

            # Reference evaluation
            fx_ref = CUDA.zeros(Float32, N_p); fy_ref = CUDA.zeros(Float32, N_p); fz_ref = CUDA.zeros(Float32, N_p)
            Ep_ref = CUDA.zeros(Float32, N_p); V_ref = CUDA.zeros(Float32, N_p, 6)
            _eval_general_ref!(eng, rx, ry, rz, qg, fx_ref, fy_ref, fz_ref, Ep_ref, V_ref)

            # Plant sentinels in BOTH `pad_slot` (i == 0 inside 1..n_live) AND `tail_slot` (s > n_live)
            CP.enqueue_pairs!(eng, Val(:none), Val(false))
            CUDA.synchronize()
            if fa === :fixed64
                sent = Int64(987_654_321)
                copyto!(view(eng.fc_i64, pad_slot:pad_slot, 1:1), Int64[sent])
                copyto!(view(eng.fc_i64, tail_slot:tail_slot, 1:1), Int64[sent])
            else
                sent_f = 123.5f0
                copyto!(view(eng.fc, pad_slot:pad_slot, 1:1), Float32[sent_f])
                copyto!(view(eng.fc, tail_slot:tail_slot, 1:1), Float32[sent_f])
            end

            fx = CUDA.zeros(Float32, N_p); fy = CUDA.zeros(Float32, N_p); fz = CUDA.zeros(Float32, N_p)
            Ep = CUDA.zeros(Float32, N_p); V = CUDA.zeros(Float32, N_p, 6)
            # Test 18-arg `_scatter_kernel!` (via `enqueue_scatter!`)
            CP.enqueue_scatter!(eng, rx, ry, rz, qg, fx, fy, fz, Ep, V, Val(:none))
            CUDA.synchronize()

            Fn = vcat(Float64.(Array(fx))', Float64.(Array(fy))', Float64.(Array(fz))')
            Fr = vcat(Float64.(Array(fx_ref))', Float64.(Array(fy_ref))', Float64.(Array(fz_ref))')
            @test relF(Fn, Fr) < 2e-6

            if fa === :fixed64
                fc_h = Array(eng.fc_i64)
                # Sentinels MUST remain untouched (proving cap + i==0 skip!)
                @test fc_h[pad_slot, 1] == Int64(987_654_321)
                @test fc_h[tail_slot, 1] == Int64(987_654_321)
                # Every occupied slot MUST be zeroed!
                @test all(s -> perm_h[s] == 0 || (fc_h[s, 1] == 0 && fc_h[s, 2] == 0 && fc_h[s, 3] == 0), 1:n_live)
                # Also verify 17-arg `_scatter_kernel!` (DeviceEngine path) preserves both sentinels!
                CP.enqueue_pairs!(eng, Val(:none), Val(false))
                th, bl = CP._launch1(L0.nslot)
                @cuda threads=th blocks=bl CP._scatter_kernel!(fx, fy, fz, Ep, V, CP._slot_forces(eng),
                                                               eng.Ec, eng.Vc, L0.perm, qg,
                                                               Float32(0.5 * eng.coul.C * eng.selfc),
                                                               Val(false), Val(true), Val(false),
                                                               L0.s6, 0.0f0, Val(false))
                CUDA.synchronize()
                fc_h2 = Array(eng.fc_i64)
                @test fc_h2[pad_slot, 1] == Int64(987_654_321)
                @test fc_h2[tail_slot, 1] == Int64(987_654_321)
                # Also verify `_scatter_scalar_kernel!` preserves sentinels and computes exact energy!
                CP.enqueue_pairs!(eng, Val(:scalar), Val(false))
                CP.enqueue_scatter!(eng, rx, ry, rz, qg, fx, fy, fz, Ep, V, Val(:scalar))
                CUDA.synchronize()
                fc_h3 = Array(eng.fc_i64)
                @test fc_h3[pad_slot, 1] == Int64(987_654_321)
                @test fc_h3[tail_slot, 1] == Int64(987_654_321)
                @test abs(Array(eng.E_scalar)[1] - sum(Float64, Array(Ep_ref))) / max(abs(sum(Float64, Array(Ep_ref))), 1.0) < 2e-6
                # Clean sentinels and verify full zeroing on normal pass
                fill!(eng.fc_i64, Int64(0))
            else
                fc_h = Array(eng.fc)
                @test fc_h[pad_slot, 1] == 123.5f0
                @test fc_h[tail_slot, 1] == 123.5f0
                @test all(s -> perm_h[s] == 0 || (fc_h[s, 1] == 0.0f0 && fc_h[s, 2] == 0.0f0 && fc_h[s, 3] == 0.0f0), 1:n_live)
                fill!(eng.fc, 0.0f0)
            end
            CP.enqueue_pairs!(eng, Val(:none), Val(false))
            CP.enqueue_scatter!(eng, rx, ry, rz, qg, fx, fy, fz, Ep, V, Val(:none))
            CUDA.synchronize()
            @test all(iszero, Array(CP._slot_forces(eng)))
        end
    end

    @testset "5. Zero-Spill (0 B .local) PTX Check, Aliased SMEM & Hardware-Agnostic Split Factor" begin
        rx = CuArray(Float32.(R[1, :])); ry = CuArray(Float32.(R[2, :])); rz = CuArray(Float32.(R[3, :]))
        qg = CuArray(Float32.(q))
        cp = CP.coulomb_polynomial(c_sp, 138.935458; T=Float32, cutoff=rc)
        dp = CP.dispersion_polynomial(d_sp; T=Float32, cutoff=rc)
        exc_rows = ESX._exception_rows(Float32, N, ex)
        mr = CP._f32shift_maxregs()

        # Hardware-agnostic _split_factor_128 invariants
        nsm = CP._device_caps()[1]
        for ns in (1, 16, nsm ÷ 2, nsm, 2 * nsm, 4 * nsm, 16 * nsm, 100_000)
            ks = Int(CP._split_factor_128(ns))
            @test 1 <= ks <= 16
            @test ispow2(ks)
            ns >= nsm && (@test ks <= 8)
        end

        # (a) LJ_UNIFORM (plain & DISP)
        tab_u = CP.lj_type_table([0.315 0.0; 0.0 0.0], [0.64 0.0; 0.0 0.0], [rc 0.0; 0.0 0.0]; T=Float32)
        ty_u = Int32[iszero(i % 3) ? 1 : 2 for i in 1:N]; tyg_u = CuArray(ty_u)
        for disp_arg in (nothing, dp)
            eng = CP.ClusterPairEngine(Float32, N, Lbox; lj=(table=tab_u, ntypes=2), coulomb=cp,
                                       dispersion=disp_arg, rmax=rc, skin=0.2, exceptions=exc_rows,
                                       lj_excluded=(disp_arg !== nothing), force_accumulation=:fixed64, typ=tyg_u, c_size=8)
            CP.update_list!(eng, rx, ry, rz, qg, tyg_u, Lbox)
            L0 = eng.list
            rp2 = nextfloat(max(Float32(Float64(eng.rmax)^2), eng.lrc2u, eng.coul.rc2, eng.disp.rc2))
            kf = @cuda launch=false maxregs=mr CP._cluster_pair_kernel_f32shift_fast!(
                CP._slot_forces(eng), L0.posq, L0.ts, L0.s6, L0.sciw, L0.cjw, L0.m8w, L0.xidw, L0.masks, L0.counts,
                L0.geom, eng.ljp2_act, eng.s6t_act, eng.lj_uniform, eng.ntypes, eng.coul, eng.disp,
                Int32(0), rp2, Val(CP.LJ_UNIFORM), Val(eng.lj_excluded), Val(eng.dispersion), Val(256))
            @test CUDA.memory(kf).local == 0
            @test CUDA.memory(kf).shared <= 4800
            if disp_arg === nothing
                kf64 = @cuda launch=false maxregs=64 CP._cluster_pair_kernel_f32shift_fast!(
                    CP._slot_forces(eng), L0.posq, L0.ts, L0.s6, L0.sciw, L0.cjw, L0.m8w, L0.xidw, L0.masks, L0.counts,
                    L0.geom, eng.ljp2_act, eng.s6t_act, eng.lj_uniform, eng.ntypes, eng.coul, eng.disp,
                    Int32(0), rp2, Val(CP.LJ_UNIFORM), Val(eng.lj_excluded), Val(false), Val(256))
                @test CUDA.memory(kf64).local == 0
            end
            for (em, tr) in ((:none, false), (:none, true), (:scalar, false))
                kv = @cuda launch=false maxregs=mr CP._cluster_pair_kernel_f32shift_v3!(
                    CP._slot_forces(eng), eng.E_scalar, L0.posq, L0.ts, L0.s6, L0.s12,
                    L0.sciw, L0.cjw, L0.m8w, L0.xidw, L0.masks, L0.counts, L0.geom,
                    eng.ljp, eng.ljp2_act, eng.s6t_act, eng.lj_uniform, eng.ntypes, eng.lrc2u, eng.irc6,
                    eng.coul, eng.disp, eng.ljsw, Int32(0), rp2, Val(CP.LJ_UNIFORM), Val(eng.lj_excluded),
                    Val(true), Val(false), eng.vtrace, Val(tr), Val(eng.dispersion), Val(eng.same_rc),
                    Val(em), Val(256))
                @test CUDA.memory(kv).local == 0
                if disp_arg === nothing && em === :none && !tr
                    @test CUDA.memory(kv).shared <= 3200  # epilogue aliased over pair SMEM
                end
            end
        end

        # (b) LJ_TABLE_SHARED across all 4 SLJP2 tiers (including OPLS-AA promoted CAP=400!)
        for (n_act, cap, is_opls) in ((16, 256, false), (20, 400, true), (24, 576, false), (32, 1024, false))
            tab, sig, eps, rcm, nt = is_opls ? _build_opls_table(n_act, 2, rc; T=Float32) :
                                               let r = _build_lb_table(n_act, 2, rc; T=Float32); (r[1], r[2], r[3], r[4], r[7]) end
            ty = Int32[1 + (i % nt) for i in 1:N]; tyg = CuArray(ty)
            for disp_arg in (nothing, dp)
                eng = CP.ClusterPairEngine(Float32, N, Lbox;
                                           lj=(table=tab, ntypes=nt, sigma=sig, epsilon=eps, rcut=rcm),
                                           coulomb=cp, dispersion=disp_arg, rmax=rc, skin=0.2,
                                           exceptions=exc_rows, lj_excluded=(disp_arg !== nothing),
                                           force_accumulation=:fixed64, typ=tyg, c_size=8)
                CP.update_list!(eng, rx, ry, rz, qg, tyg, Lbox)
                L0 = eng.list
                rp2 = nextfloat(max(Float32(Float64(eng.rmax)^2), eng.lrc2u, eng.coul.rc2, eng.disp.rc2))
                kf = @cuda launch=false maxregs=mr CP._cluster_pair_kernel_f32shift_fast!(
                    CP._slot_forces(eng), L0.posq, L0.ts, L0.s6, L0.sciw, L0.cjw, L0.m8w, L0.xidw, L0.masks, L0.counts,
                    L0.geom, eng.ljp2_act, eng.s6t_act, eng.lj_uniform, eng.n_act, eng.coul, eng.disp,
                    Int32(0), rp2, Val(CP.LJ_TABLE_SHARED), Val(eng.lj_excluded), Val(eng.dispersion), Val(cap))
                @test CUDA.memory(kf).local == 0
                if disp_arg === nothing
                    @test CUDA.memory(kf).shared <= 5000  # direct LDG.64 ljp2 (4.8 KB vs 6.9-13.0 KB before!)
                end
                kv = @cuda launch=false maxregs=mr CP._cluster_pair_kernel_f32shift_v3!(
                    CP._slot_forces(eng), eng.E_scalar, L0.posq, L0.ts, L0.s6, L0.s12,
                    L0.sciw, L0.cjw, L0.m8w, L0.xidw, L0.masks, L0.counts, L0.geom,
                    eng.ljp_act, eng.ljp2_act, eng.s6t_act, eng.lj_uniform, eng.n_act, eng.lrc2u, eng.irc6,
                    eng.coul, eng.disp, eng.ljsw, Int32(0), rp2, Val(CP.LJ_TABLE_SHARED), Val(eng.lj_excluded),
                    Val(true), Val(false), eng.vtrace, Val(false), Val(eng.dispersion), Val(eng.same_rc),
                    Val(:none), Val(cap))
                @test CUDA.memory(kv).local == 0
                if disp_arg === nothing
                    @test CUDA.memory(kv).shared <= 3200  # direct LDG.64 ljp2 + aliased epilogue (3.1 KB!)
                end
            end
        end

        # (c) LJ_LB_SHARED (n_act=48, plain & DISP, :none/:scalar/trace) + helper kernels
        tab48, sig48, eps48, rcm48, _, _, nt48 = _build_lb_table(48, 8, rc; T=Float32)
        ty48 = Int32[1 + (i % nt48) for i in 1:N]; tyg48 = CuArray(ty48)
        for disp_arg in (nothing, dp)
            eng = CP.ClusterPairEngine(Float32, N, Lbox;
                                       lj=(table=tab48, ntypes=nt48, sigma=sig48, epsilon=eps48, rcut=rcm48),
                                       coulomb=cp, dispersion=disp_arg, rmax=rc, skin=0.2,
                                       exceptions=exc_rows, lj_excluded=(disp_arg !== nothing),
                                       force_accumulation=:fixed64, typ=tyg48, c_size=8)
            CP.update_list!(eng, rx, ry, rz, qg, tyg48, Lbox)
            L0 = eng.list
            rp2 = nextfloat(max(Float32(Float64(eng.rmax)^2), eng.lrc2u, eng.coul.rc2, eng.disp.rc2))
            for (em, tr) in ((:none, false), (:none, true), (:scalar, false))
                kv = @cuda launch=false maxregs=mr CP._cluster_pair_kernel_f32shift_v3!(
                    CP._slot_forces(eng), eng.E_scalar, L0.posq, L0.ts, L0.s6, L0.s12,
                    L0.sciw, L0.cjw, L0.m8w, L0.xidw, L0.masks, L0.counts, L0.geom,
                    eng.lb_ljp_act, eng.ljp2_act, eng.s6t_act, eng.lj_uniform, eng.n_act, eng.lrc2u, eng.irc6,
                    eng.coul, eng.disp, eng.ljsw, Int32(0), rp2, Val(CP.LJ_LB_SHARED), Val(eng.lj_excluded),
                    Val(true), Val(false), eng.vtrace, Val(tr), Val(eng.dispersion), Val(eng.same_rc),
                    Val(em), Val(256))
                @test CUDA.memory(kv).local == 0
                if disp_arg === nothing && em === :none && !tr
                    @test CUDA.memory(kv).shared <= 4608  # dropped stb (256B) + aliased epilogue (3KB)
                end
            end
            if disp_arg === nothing
                fx = CUDA.zeros(Float32, N); fy = CUDA.zeros(Float32, N); fz = CUDA.zeros(Float32, N)
                Ep = CUDA.zeros(Float32, N); V = CUDA.zeros(Float32, N, 6)
                k_asgn = @cuda launch=false CP._cluster_assign_pack_bbox_order_kernel!(
                    L0.perm, L0.slot_of, L0.occ, L0.xs, L0.ys, L0.zs, L0.posq, L0.qs, L0.ts, L0.ts8, L0.s6, L0.s12,
                    L0.bcx, L0.bcy, L0.bcz, L0.bhx, L0.bhy, L0.bhz, L0.bcx_f, L0.bcy_f, L0.bcz_f,
                    L0.sbcx, L0.sbcy, L0.sbcz, L0.sbhx, L0.sbhy, L0.sbhz, L0.bb_lo, L0.bb_hi, L0.order,
                    L0.border, L0.sc_first, L0.sc_n, L0.counts, rx, ry, rz,
                    qg, tyg48, eng.s6t, eng.s12t, eng.typ_map, eng.has_lj_t, L0.perm, L0.geom,
                    Val(true), Val(false), Val(false), Val(false), Val(false), Val(true), Val(false), Val(false),
                    Val(false), Val(true), Val(false))
                @test CUDA.memory(k_asgn).local == 0
                k_sc17 = @cuda launch=false CP._scatter_kernel!(
                    fx, fy, fz, Ep, V, CP._slot_forces(eng), eng.Ec, eng.Vc, L0.perm, qg, 0.0f0,
                    Val(false), Val(true), Val(false), L0.s6, 0.0f0, Val(false))
                k_sc18 = @cuda launch=false CP._scatter_kernel!(
                    fx, fy, fz, Ep, V, CP._slot_forces(eng), eng.Ec, eng.Vc, L0.perm, qg, 0.0f0,
                    Val(true), Val(true), Val(true), L0.s6, 0.0f0, Val(false), L0.counts)
                k_scs = @cuda launch=false CP._scatter_scalar_kernel!(
                    fx, fy, fz, eng.E_scalar, CP._slot_forces(eng), L0.perm, qg, 0.0f0,
                    Val(true), Val(false), L0.s6, 0.0f0, Val(false), L0.counts)
                k_pq = @cuda launch=false CP._pack_posq_f32_kernel!(
                    L0.posq, L0.bcx_f, L0.bcy_f, L0.bcz_f, L0.perm, rx, ry, rz, qg, L0.geom, L0.counts, Val(true))
                k_ps = @cuda launch=false CP._pack_static_compact_kernel!(
                    L0.qs, L0.ts, L0.s6, L0.s12, L0.perm, qg, tyg48, eng.s6t, eng.s12t, eng.typ_map, L0.counts,
                    Val(true), Val(false), Val(false), Val(false), Val(true), Val(false))
                @test CUDA.memory(k_sc17).local == 0
                @test CUDA.memory(k_sc18).local == 0
                @test CUDA.memory(k_scs).local == 0
                @test CUDA.memory(k_pq).local == 0
                @test CUDA.memory(k_ps).local == 0
            end
        end
    end
end

end # module P1DEClusterPerfGPUChecks
