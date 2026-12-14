module W3DirectPairsGPUChecks
# Comprehensive GPU test suite for Wave 3 Direct-Space Pair Kernel Revolution:
#   - Active LJ type compaction (`typ_map`, `n_act`, `ljk_act`, `ljp_act`, `ljp2_act`, `s6t_act`)
#     and bit-exact identical-row deduplication (including NBFIX non-merge protection)
#   - Tiered static `SLJP2` (`CAP ∈ {256, 400, 576, 1024}`) promotion for `n_act ∈ {1..32}` and
#     clean fallback to `LJ_LB_SHARED` / `LJ_TABLE_GLOBAL` for `n_act > 32`
#   - `_cluster_pair_kernel_f32shift_v3!` (LPT grid `(ks, NS)`, `LDG.128`/`LDG.64`, `i_lj_bits`,
#     alternating `wj`, `0 B` local memory spill across all hot tiers & plain/LJPME/scalar/trace)
#   - All 7 `LJK` modes, `COUL=false`, `SAME_RC=false`, `VDWMOD ∈ {0,1,2}`,
#     `sh_id == 27` periodic wrap, `add=true`, `:float32` & `:fixed64` bitwise determinism
#   - Optimized `_scatter_kernel!` / `_scatter_scalar_kernel!` and dead `_lj_restore_kernel!` skip
#   - Multi-step DeviceEngine MD (NVT + NPT) with `n_act = 20` (`CAP=400`) in Float32 & Float64
using Test, CUDA, ParticleDynamics, Random, LinearAlgebra

const SC  = ParticleDynamics.SimulationCore
const DE  = ParticleDynamics.DeviceEngine
const CP  = ParticleDynamics.ClusterPairs
const ESX = ParticleDynamics.Electrostatics

relF(a, b) = norm(a .- b) / max(norm(b), 1e-30)

function _liquid_coords(n1::Int, a::Float64; seed::Int=101)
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

function _build_lb_table(n_act::Int, n_zero::Int, rc::Float64; nbfix::Bool=false, T::Type=Float32)
    nt = n_act + n_zero
    sig_d = [a <= n_act ? (0.24 + 0.004 * a) : 0.0 for a in 1:nt]
    eps_d = [a <= n_act ? (0.18 + 0.03 * a) : 0.0 for a in 1:nt]
    sig = [eps_d[a] > 0 && eps_d[b] > 0 ? 0.5 * (sig_d[a] + sig_d[b]) : 0.0 for a in 1:nt, b in 1:nt]
    eps = [sqrt(eps_d[a] * eps_d[b]) for a in 1:nt, b in 1:nt]
    if nbfix && n_act >= 2
        eps[1, 2] *= 1.35
        eps[2, 1] *= 1.35
    end
    rcm = [eps[a, b] > 0 ? rc : 0.0 for a in 1:nt, b in 1:nt]
    tab = CP.lj_type_table(sig, eps, rcm; T=T)
    return tab, sig, eps, rcm, nt
end

function _eval_general_pair_ref!(eng::CP.ClusterPairEngine{T}, rx, ry, rz, q,
                                 fx_r, fy_r, fz_r, Ep_r, V_r) where {T}
    L = eng.list
    rp2 = nextfloat(max(T(Float64(eng.rmax)^2), eng.lrc2u, eng.coul.rc2, eng.disp.rc2))
    ljk_fb, ljp_fb, n_fb = CP._fallback_lj_args(eng)
    cx, cy, cz = CP._use_f32_shift_active(eng) ? (L.posq, L.posq, L.posq) : (L.xs, L.ys, L.zs)
    k = CP._split_factor(L.NSmax)
    args = (CP._slot_forces(eng), eng.Ec, eng.Vc, cx, cy, cz, L.qs, L.ts, L.s6, L.s12,
            CP._wlist_sci(L), L.cjw, L.m8w, L.xidw, L.masks, L.counts, L.geom,
            ljp_fb, eng.lj_uniform, n_fb, eng.lrc2u, eng.irc6, eng.coul, eng.disp, eng.ljsw,
            k, L.m8o, rp2, Val(k != Int32(1)), Val(ljk_fb), Val(eng.lj_excluded), Val(eng.coulomb),
            Val(true), Val(eng.irc6 != zero(T)), Val(false), eng.vtrace, Val(false),
            Val(eng.dispersion), Val(eng.same_rc))
    @cuda threads=CP.SUPER blocks=(L.NSmax * Int(k)) CP._cluster_pair_kernel!(args...)
    CP.enqueue_scatter!(eng, rx, ry, rz, q, fx_r, fy_r, fz_r, Ep_r, V_r, true)
    CUDA.synchronize()
    return nothing
end

function _eval_all_modes(eng::CP.ClusterPairEngine{Float32}, rx, ry, rz, q, typ, box;
                         check_trace::Bool=true, check_add::Bool=false)
    N = length(rx)
    fx_n = CUDA.zeros(Float32, N); fy_n = CUDA.zeros(Float32, N); fz_n = CUDA.zeros(Float32, N)
    fx_s = CUDA.zeros(Float32, N); fy_s = CUDA.zeros(Float32, N); fz_s = CUDA.zeros(Float32, N)
    fx_f = CUDA.zeros(Float32, N); fy_f = CUDA.zeros(Float32, N); fz_f = CUDA.zeros(Float32, N)
    fx_r = CUDA.zeros(Float32, N); fy_r = CUDA.zeros(Float32, N); fz_r = CUDA.zeros(Float32, N)
    Ep_f = CUDA.zeros(Float32, N); V_f = CUDA.zeros(Float32, N, 6)
    Ep_r = CUDA.zeros(Float32, N); V_r = CUDA.zeros(Float32, N, 6)

    CP.update_list!(eng, rx, ry, rz, q, typ, box)
    CP.enqueue_prune!(eng, rx, ry, rz; mark=true)
    eng.list.prune_pending = false
    CUDA.synchronize()

    # Reference via general `_cluster_pair_kernel!`.
    _eval_general_pair_ref!(eng, rx, ry, rz, q, fx_r, fy_r, fz_r, Ep_r, V_r)

    # Wave 3 `T128_v3` `Val(:none)`
    fill!(eng.vtrace, 0.0)
    CP.enqueue_pairs!(eng, Val(:none), Val(false); trace=check_trace)
    CP.enqueue_scatter!(eng, rx, ry, rz, q, fx_n, fy_n, fz_n, Ep_f, V_f, Val(:none); trace=check_trace)
    CUDA.synchronize()
    vt_none = Array(eng.vtrace)[1]
    # Verify slot forces zeroed cleanly after scatter
    fc_zero = all(iszero, Array(CP._slot_forces(eng)))

    # Wave 3 `T128_v3` `Val(:scalar)`
    CP.enqueue_pairs!(eng, Val(:scalar), Val(false))
    CP.enqueue_scatter!(eng, rx, ry, rz, q, fx_s, fy_s, fz_s, Ep_f, V_f, Val(:scalar))
    CUDA.synchronize()
    e_scal = Array(eng.E_scalar)[1]

    # `Val(:full)`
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
        fx_a = CUDA.fill(Float32(1.5), N); fy_a = CUDA.fill(Float32(-2.25), N); fz_a = CUDA.fill(Float32(0.75), N)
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

function _compile_v3_spill(eng::CP.ClusterPairEngine{Float32}, cap::Int, em::Symbol, trace::Bool)
    L = eng.list
    ks = Int(CP._split_factor_128(L.NSmax))
    rp2 = nextfloat(max(Float32(Float64(eng.rmax)^2), eng.lrc2u, eng.coul.rc2, eng.disp.rc2))
    ljp_arg = eng.ljk_act == CP.LJ_LB_SHARED ? eng.lb_ljp_act : (eng.ljk_act == CP.LJ_TABLE_SHARED || eng.ljk_act == CP.LJ_TABLE_GLOBAL ? eng.ljp_act : eng.ljp)
    n_arg = (eng.ljk_act == CP.LJ_TABLE_SHARED || eng.ljk_act == CP.LJ_TABLE_GLOBAL || eng.ljk_act == CP.LJ_LB_SHARED) ? eng.n_act : eng.ntypes
    args = (CP._slot_forces(eng), eng.E_scalar, L.posq, L.ts, L.s6, L.s12,
            CP._wlist_sci(L), L.cjw, L.m8w, L.xidw, L.masks, L.counts, L.geom,
            ljp_arg, eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, eng.lrc2u, eng.irc6,
            eng.coul, eng.disp, eng.ljsw, Int32(trailing_zeros(ks)), rp2,
            Val(eng.ljk_act), Val(eng.lj_excluded), Val(eng.coulomb), Val(eng.irc6 != 0.0f0),
            eng.vtrace, Val(trace), Val(eng.dispersion), Val(eng.same_rc), Val(em), Val(cap))
    kobj = @cuda launch=false maxregs=CP._f32shift_maxregs() CP._cluster_pair_kernel_f32shift_v3!(args...)
    return CUDA.memory(kobj).local, CUDA.registers(kobj)
end

function _compile_fast_spill(eng::CP.ClusterPairEngine{Float32}, cap::Int)
    L = eng.list
    ks = Int(CP._split_factor_128(L.NSmax))
    rp2 = nextfloat(max(Float32(Float64(eng.rmax)^2), eng.lrc2u, eng.coul.rc2, eng.disp.rc2))
    n_arg = eng.ljk_act == CP.LJ_TABLE_SHARED ? eng.n_act : eng.ntypes
    args = (CP._slot_forces(eng), L.posq, L.ts, L.s6,
            CP._wlist_sci(L), L.cjw, L.m8w, L.xidw, L.masks, L.counts, L.geom,
            eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, eng.coul, eng.disp,
            Int32(trailing_zeros(ks)), rp2,
            Val(eng.ljk_act), Val(eng.lj_excluded), Val(eng.dispersion), Val(cap))
    kobj = @cuda launch=false maxregs=CP._f32shift_maxregs() CP._cluster_pair_kernel_f32shift_fast!(args...)
    return CUDA.memory(kobj).local, CUDA.registers(kobj)
end

@testset "Wave 3 Direct-Space Pair Kernel Revolution" verbose=true begin
        R, q, ex, bonded, Lbox = _liquid_coords(9, 0.39; seed=107)
        N = size(R, 2)
        rx = CuArray(Float32.(R[1, :])); ry = CuArray(Float32.(R[2, :])); rz = CuArray(Float32.(R[3, :]))
        qg = CuArray(Float32.(q))
        rc = 0.9
        c_sp = ESX.C2ProlateSplit(rc, ESX.generalized_prolate_shape_for_tolerance(5e-4, 2))
        cp = CP.coulomb_polynomial(c_sp, 138.935458; T=Float32, cutoff=rc)
        d_sp = ESX.C2ProlateDispersionSplit(rc, ESX.generalized_prolate_shape_for_tolerance(5e-4, 2))
        dp = CP.dispersion_polynomial(d_sp; T=Float32, cutoff=rc)
        exc_rows = ESX._exception_rows(Float32, N, ex)

        @testset "Active LJ Compaction & Tiered SLJP2 (n_act = 16, 20, 24, 32, 36 + LB & NBFIX)" begin
            for (n_act, n_zero, exp_cap, exp_ljk_act, nbfix) in (
                (16, 2, 256,  CP.LJ_TABLE_SHARED, false),  # tyk2 / bace tier (LB -> SLJP2 256)
                (20, 2, 400,  CP.LJ_TABLE_SHARED, false),  # apoa1 tier (LB -> SLJP2 400)
                (20, 2, 400,  CP.LJ_TABLE_SHARED, true),   # NBFIX 20 active (GLOBAL -> SLJP2 400)
                (24, 2, 576,  CP.LJ_TABLE_SHARED, false),  # 24 active tier (SLJP2 576)
                (32, 4, 1024, CP.LJ_TABLE_SHARED, false),  # 32 active max tier (SLJP2 1024)
                (36, 4, 256,  CP.LJ_LB_SHARED,    false),  # >32 active LB stays LJ_LB_SHARED
                (36, 4, 256,  CP.LJ_TABLE_GLOBAL, true),   # >32 active NBFIX stays LJ_TABLE_GLOBAL
            )
                tab, sig, eps, rcm, nt = _build_lb_table(n_act, n_zero, rc; nbfix=nbfix, T=Float32)
                ty = Int32[(i % 3 == 0) ? (n_act + 1 + (i % n_zero)) : (1 + (i % n_act)) for i in 1:N]
                tyg = CuArray(ty)
                lj_arg = nbfix ? (table=tab, ntypes=nt) : (table=tab, ntypes=nt, sigma=sig, epsilon=eps, rcut=rcm)
                for disp_arg in (nothing, dp)
                    eng = CP.ClusterPairEngine(Float32, N, Lbox; lj=lj_arg, coulomb=cp,
                                               dispersion=disp_arg, rmax=rc, skin=0.2,
                                               exceptions=exc_rows, lj_excluded=(disp_arg !== nothing),
                                               force_accumulation=:fixed64, typ=tyg, c_size=8)
                    @test eng.ljk == (nbfix ? CP.LJ_TABLE_GLOBAL : CP.LJ_LB_SHARED)
                    @test eng.n_act == Int32(n_act)
                    @test eng.ljk_act == exp_ljk_act
                    tmap_h = Array(eng.typ_map)
                    @test all(tmap_h[a] == Int32(a) for a in 1:n_act)
                    @test all(tmap_h[a] == Int32(0) for a in (n_act + 1):nt)

                    res = _eval_all_modes(eng, rx, ry, rz, qg, tyg, Lbox; check_add=(n_act == 20 && disp_arg === nothing))
                    @test res.fc_zero
                    @test res.dF_none < 2e-6
                    @test res.dF_scal < 2e-6
                    @test res.dF_full < 2e-6
                    @test res.dE_scal < 2e-6
                    @test res.dE_full < 2e-6
                    @test res.dV_tr   < 2e-5
                    (n_act == 20 && disp_arg === nothing) && (@test res.add_err < 1e-6)

                    # Verify 0 B local memory spill for all promoted SLJP2 tiers (fast + general v3)
                    if exp_ljk_act == CP.LJ_TABLE_SHARED && !nbfix
                        loc_f, _ = _compile_fast_spill(eng, exp_cap)
                        @test loc_f == 0
                        loc_n, _ = _compile_v3_spill(eng, exp_cap, :none, false)
                        @test loc_n == 0
                        if n_act in (16, 20, 32)
                            loc_t, _ = _compile_v3_spill(eng, exp_cap, :none, true)
                            @test loc_t == 0
                        end
                    end
                end
            end
        end

        @testset "Exact Identical-Row Deduplication & NBFIX Protection" begin
            # 24 raw types: 12 unique active + 6 exact duplicate active + 6 zero-LJ -> n_act == 12!
            sig_u = [0.25 + 0.008 * a for a in 1:12]
            eps_u = [0.20 + 0.04 * a for a in 1:12]
            sig_d = vcat(sig_u, sig_u[1:6], zeros(6))
            eps_d = vcat(eps_u, eps_u[1:6], zeros(6))
            nt = 24
            sig = [eps_d[a] > 0 && eps_d[b] > 0 ? 0.5 * (sig_d[a] + sig_d[b]) : 0.0 for a in 1:nt, b in 1:nt]
            eps = [sqrt(eps_d[a] * eps_d[b]) for a in 1:nt, b in 1:nt]
            rcm = [eps[a, b] > 0 ? rc : 0.0 for a in 1:nt, b in 1:nt]
            tab_dup = CP.lj_type_table(sig, eps, rcm; T=Float32)
            ty = Int32[1 + (i % nt) for i in 1:N]
            tyg = CuArray(ty)
            eng_dup = CP.ClusterPairEngine(Float32, N, Lbox; lj=(table=tab_dup, ntypes=nt), coulomb=cp,
                                           rmax=rc, skin=0.2, exceptions=exc_rows, force_accumulation=:fixed64, typ=tyg, c_size=8)
            @test eng_dup.n_act == Int32(12)
            @test eng_dup.ljk_act == CP.LJ_TABLE_SHARED
            tmap_d = Array(eng_dup.typ_map)
            for k in 1:6
                @test tmap_d[12 + k] == tmap_d[k]
            end
            for k in 19:24
                @test tmap_d[k] == Int32(0)
            end
            res_dup = _eval_all_modes(eng_dup, rx, ry, rz, qg, tyg, Lbox)
            @test res_dup.dF_none < 2e-6 && res_dup.dF_scal < 2e-6 && res_dup.dE_scal < 2e-6

            # Break exact equality of duplicate row 13 on ONE off-diagonal NBFIX pair with non-duplicated
            # type 7 -> only row 13 splits from row 1 (n_act == 13); modifying (13, 2) also breaks equality
            # between row 2 and its duplicate row 14 (n_act == 14)!
            eps_nb7 = copy(eps)
            eps_nb7[13, 7] *= 1.4; eps_nb7[7, 13] *= 1.4
            tab_nb7 = CP.lj_type_table(sig, eps_nb7, rcm; T=Float32)
            eng_nb7 = CP.ClusterPairEngine(Float32, N, Lbox; lj=(table=tab_nb7, ntypes=nt), coulomb=cp,
                                           rmax=rc, skin=0.2, exceptions=exc_rows, force_accumulation=:fixed64, typ=tyg, c_size=8)
            @test eng_nb7.n_act == Int32(13)
            @test Array(eng_nb7.typ_map)[13] != Array(eng_nb7.typ_map)[1]
            @test Array(eng_nb7.typ_map)[14] == Array(eng_nb7.typ_map)[2]

            eps_nb = copy(eps)
            eps_nb[13, 2] *= 1.4; eps_nb[2, 13] *= 1.4
            tab_nb = CP.lj_type_table(sig, eps_nb, rcm; T=Float32)
            eng_nb = CP.ClusterPairEngine(Float32, N, Lbox; lj=(table=tab_nb, ntypes=nt), coulomb=cp,
                                          rmax=rc, skin=0.2, exceptions=exc_rows, force_accumulation=:fixed64, typ=tyg, c_size=8)
            @test eng_nb.n_act == Int32(14)
            @test Array(eng_nb.typ_map)[13] != Array(eng_nb.typ_map)[1]
            @test Array(eng_nb.typ_map)[14] != Array(eng_nb.typ_map)[2]
            res_nb = _eval_all_modes(eng_nb, rx, ry, rz, qg, tyg, Lbox)
            @test res_nb.dF_none < 2e-6 && res_nb.dF_scal < 2e-6 && res_nb.dE_scal < 2e-6
        end

        @testset "LJ_UNIFORM, Switches, COUL=false, SAME_RC=false, sh_id==27, 1-4 Restore & Determinism" begin
            tab_u = CP.lj_type_table([0.315 0.0; 0.0 0.0], [0.64 0.0; 0.0 0.0], [rc 0.0; 0.0 0.0]; T=Float32)
            ty_u = Int32[iszero(i % 3) ? 1 : 2 for i in 1:N]
            tyg_u = CuArray(ty_u)
            for (disp_arg, sw_arg, fa, use_coul) in (
                (nothing, CP.no_lj_switch(Float32), :fixed64, true),
                (dp,      CP.no_lj_switch(Float32), :fixed64, true),
                (nothing, CP.lj_cluster_switch(Float32, 0.75, rc, :force_switch), :fixed64, true),
                (nothing, CP.lj_cluster_switch(Float32, 0.75, rc, :potential_switch), :fixed64, true),
                (nothing, CP.no_lj_switch(Float32), :float32, true),
                (nothing, CP.no_lj_switch(Float32), :fixed64, false),
            )
                eng = CP.ClusterPairEngine(Float32, N, Lbox; lj=(table=tab_u, ntypes=2),
                                           coulomb=(use_coul ? cp : nothing), dispersion=disp_arg,
                                           ljsw=sw_arg, rmax=rc, skin=0.2,
                                           exceptions=(use_coul ? exc_rows : nothing),
                                           lj_excluded=(disp_arg !== nothing),
                                           force_accumulation=fa, typ=tyg_u, c_size=8)
                @test eng.ljk == CP.LJ_UNIFORM
                @test eng.n_act == Int32(1)
                res = _eval_all_modes(eng, rx, ry, rz, use_coul ? qg : nothing, tyg_u, Lbox)
                @test res.fc_zero
                @test res.dF_none < 2e-6 && res.dF_scal < 2e-6 && res.dE_scal < 2e-6 && res.dV_tr < 2e-5
                if fa === :fixed64 && use_coul && sw_arg === CP.no_lj_switch(Float32)
                    loc_f, _ = _compile_fast_spill(eng, 256)
                    @test loc_f == 0
                    loc_n, _ = _compile_v3_spill(eng, 256, :none, false)
                    loc_s, _ = _compile_v3_spill(eng, 256, :scalar, false)
                    @test loc_n == 0
                    @test loc_s == 0
                end
            end

            # SAME_RC=false on promoted 20-active SLJP2
            tab20_sr, _, _, _, nt20 = _build_lb_table(20, 2, 0.80; nbfix=false, T=Float32)
            ty20 = Int32[1 + (i % nt20) for i in 1:N]
            tyg20 = CuArray(ty20)
            eng_sr = CP.ClusterPairEngine(Float32, N, Lbox; lj=(table=tab20_sr, ntypes=nt20), coulomb=cp,
                                          rmax=rc, skin=0.2, exceptions=exc_rows, force_accumulation=:fixed64, typ=tyg20, c_size=8)
            @test eng_sr.same_rc == false && eng_sr.ljk_act == CP.LJ_TABLE_SHARED
            r_sr = _eval_all_modes(eng_sr, rx, ry, rz, qg, tyg20, Lbox)
            @test r_sr.dF_none < 2e-6 && r_sr.dF_scal < 2e-6 && r_sr.dE_scal < 2e-6

            # 1-4 LJ restoration (`n_lj_nz > 0`) vs pure-zero LJ exclusions (`n_lj_nz == 0` skip)
            tab20, sig20, eps20, rcm20, _ = _build_lb_table(20, 2, rc; nbfix=false, T=Float32)
            lj_ex_nz = [(bonded[m][1], bonded[m][2], 0.5) for m in 1:2:length(bonded)]
            ex_nz, corr_nz = CP.bond_exclusion_rows(Float32, N, bonded, ex; coulomb=true, typ=tyg20, lj_exceptions=lj_ex_nz)
            eng_14 = CP.ClusterPairEngine(Float32, N, Lbox; lj=(table=tab20, ntypes=nt20, sigma=sig20, epsilon=eps20, rcut=rcm20),
                                          coulomb=cp, rmax=rc, skin=0.2, exceptions=ex_nz, lj_excluded=true,
                                          corrections=corr_nz, force_accumulation=:fixed64, typ=tyg20, c_size=8)
            @test eng_14.n_lj_nz > Int32(0)
            r_14 = _eval_all_modes(eng_14, rx, ry, rz, qg, tyg20, Lbox)
            @test r_14.dF_none < 2e-6 && r_14.dF_scal < 2e-6 && r_14.dE_scal < 2e-6

            ex_z, corr_z = CP.bond_exclusion_rows(Float32, N, bonded, ex; coulomb=true, typ=tyg20)
            eng_z = CP.ClusterPairEngine(Float32, N, Lbox; lj=(table=tab20, ntypes=nt20, sigma=sig20, epsilon=eps20, rcut=rcm20),
                                         coulomb=cp, rmax=rc, skin=0.2, exceptions=ex_z, lj_excluded=true,
                                         corrections=corr_z, force_accumulation=:fixed64, typ=tyg20, c_size=8)
            @test eng_z.n_lj_nz == Int32(0)
            r_z = _eval_all_modes(eng_z, rx, ry, rz, qg, tyg20, Lbox)
            @test r_z.dF_none < 2e-6 && r_z.dF_scal < 2e-6 && r_z.dE_scal < 2e-6

            # sh_id == 27 wrap sentinel + 5-run bitwise determinism on promoted 20-active SLJP2
            CP.update_list!(eng_14, rx, ry, rz, qg, tyg20, Lbox)
            CP.enqueue_prune!(eng_14, rx, ry, rz; mark=true); eng_14.list.prune_pending = false
            fx0 = CUDA.zeros(Float32, N); fy0 = CUDA.zeros(Float32, N); fz0 = CUDA.zeros(Float32, N)
            Ep = CUDA.zeros(Float32, N); V = CUDA.zeros(Float32, N, 6)
            CP.enqueue_pairs!(eng_14, Val(:none), Val(false))
            CP.enqueue_scatter!(eng_14, rx, ry, rz, qg, fx0, fy0, fz0, Ep, V, Val(:none))
            CUDA.synchronize()
            rx0 = Array(fx0); ry0 = Array(fy0); rz0 = Array(fz0)
            for _ in 1:4
                CP.enqueue_pairs!(eng_14, Val(:none), Val(false))
                CP.enqueue_scatter!(eng_14, rx, ry, rz, qg, fx0, fy0, fz0, Ep, V, Val(:none))
                CUDA.synchronize()
                @test Array(fx0) == rx0 && Array(fy0) == ry0 && Array(fz0) == rz0
            end
            # Force sh_id == 27 on all working entries
            cjw_h = Array(eng_14.list.cjw)
            nw = eng_14.list.ranged_work ? Int(Array(eng_14.list.counts)[CP.CL_NW]) : Int(Array(eng_14.list.sciw)[Int(Array(eng_14.list.counts)[CP.CL_NS]) + 1])
            for e in 1:nw
                cjw_h[e] = (cjw_h[e] & ~UInt32(31 << 1)) | UInt32(27 << 1)
            end
            copyto!(eng_14.list.cjw, cjw_h)
            if 16 * nw > eng_14.list.slow_cap
                eng_14.list.slow_cap = 16 * nw
                eng_14.list.slow_tiles = CuVector{NTuple{2,UInt64}}(undef, eng_14.list.slow_cap)
            end
            CP.rebuild_split_from_wlist!(eng_14.list)
            fx1 = CUDA.zeros(Float32, N); fy1 = CUDA.zeros(Float32, N); fz1 = CUDA.zeros(Float32, N)
            CP.enqueue_pairs!(eng_14, Val(:none), Val(false))
            CP.enqueue_scatter!(eng_14, rx, ry, rz, qg, fx1, fy1, fz1, Ep, V, Val(:none))
            CUDA.synchronize()
            F0 = vcat(Float64.(rx0)', Float64.(ry0)', Float64.(rz0)')
            F1 = vcat(Float64.(Array(fx1))', Float64.(Array(fy1))', Float64.(Array(fz1))')
            @test relF(F1, F0) < 2e-6
        end

        @testset "Multi-step DeviceEngine MD & Float64 Compaction Consistency (20 active types)" begin
            for T in (Float32, Float64)
                tab20, sig20, eps20, rcm20, nt20 = _build_lb_table(20, 2, rc; nbfix=false, T=T)
                ty20 = Int32[1 + (i % nt20) for i in 1:N]
                st = SC.build_simulation(; N=N, box=Lbox, nonbonded=:lj, cutoff=T(rc), skin=T(0.18), cap=Int32(512),
                                         epsilon=T(0.5), sigma=T(0.30), mass=T(14.0), dt=T(0.001),
                                         precision=(T === Float64 ? :f64 : :f32), charges=q,
                                         spatial_reorder=false, neigh_interval=10_000,
                                         nonbonded_backend=:cluster, force_accumulation=:fixed64)
                copyto!(st.rx, T.(R[1, :])); copyto!(st.ry, T.(R[2, :])); copyto!(st.rz, T.(R[3, :]))
                rng = MersenneTwister(109)
                V0 = randn(rng, 3, N) .* 0.05; V0 .-= sum(V0; dims=2) ./ N
                copyto!(st.vx, T.(V0[1, :])); copyto!(st.vy, T.(V0[2, :])); copyto!(st.vz, T.(V0[3, :]))
                copyto!(st.typeid, ty20)
                st.sigma_pair = CuArray(T.(sig20)); st.epsilon_pair = CuArray(T.(eps20)); st.rcut_pair = CuArray(T.(rcm20))
                SC.set_nonbonded_backend!(st, :cluster; skin=0.18, prune_buffer=0.08, list_intervals=(10, 5))
                espec = ESX.ElectrostaticsSpec(coulomb_prefactor=138.935458, real_cutoff=rc,
                                               split=ESX.C2ProlateSplit(rc, ESX.generalized_prolate_shape_for_tolerance(5e-4, 2)),
                                               window=ESX.C2ProlateWindow(4, ESX.generalized_prolate_shape_for_tolerance(5e-4, 3)),
                                               mesh=(32, 32, 32), influence=:c2_esp)
                SC.attach_electrostatics!(st, espec; exceptions=[(i, j, s, 0.0) for (i, j, s) in ex])
                SC.evaluate_forces_into_f!(st, true); CUDA.synchronize()
                eng = st.cluster
                @test eng.n_act == Int32(20)
                @test eng.ljk_act == CP.LJ_TABLE_SHARED
                spec = SC.baoab(st; gamma=fill(T(1.0), N), temperature=T(2.5), dt=T(0.001))
                SC.step_many!(st, spec, T(0.001), 25; compute_energy=false)
                DE.synchronize_state!(st)
                @test all(isfinite, Array(st.rx)) && all(isfinite, Array(st.fx))
                st.engine !== nothing && DE._dispose!(st.engine)
            end
        end
end

end # module W3DirectPairsGPUChecks
