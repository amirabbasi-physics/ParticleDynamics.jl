module W2DirectPairsGPUChecks
# Comprehensive GPU test suite for Wave 2 Direct-Space Pair Kernel & Zero-LJ Segregation:
#   - `LJ_UNIFORM` detection & physics (plain, shifted, switches, LJPME, pure LJ, all-zero -> `LJ_NONE`)
#   - Intra-`C_8` zero-LJ segregation (`ZERO_LJ_SEG[] = 1`) invariants (`0.000 nm` AABB invariance,
#     `perm`/`slot_of` bijection, low-slot LJ packing, upper-`J_4` zero-LJ rate, force/energy parity)
#   - Single-kernel `T128_reg` + exact inline `fast_mask`/`slow_mask` + SoA `fc`/`fc_i64` across
#     all 7 `LJK` modes, exclusions & 1-4 scaling, `DISP` (diagonal `dc6` snap + non-geometric LB),
#     `VDWMOD ∈ {0,1,2}`, `SAME_RC=false`, `COUL=false`, `sh_id == 27` wrap, `Val(:none)/:scalar/:full`,
#     `trace=true`, `add=true`, `FAST_PAIR_BODY=false`, `:fixed64` bitwise determinism, `0 B` spill
#   - Dynamic hardware-general `_split_factor_128` / `_f32shift_maxregs` & multi-step DeviceEngine MD/NPT
using Test, CUDA, ParticleDynamics, Random, LinearAlgebra

const SC  = ParticleDynamics.SimulationCore
const DE  = ParticleDynamics.DeviceEngine
const CP  = ParticleDynamics.ClusterPairs
const ESX = ParticleDynamics.Electrostatics

relF(a, b) = norm(a .- b) / max(norm(b), 1e-30)

function _water_coords(nm::Int, L::NTuple{3,Float64}; seed::Int=42)
    rng = MersenneTwister(seed)
    N = 3 * nm
    R = zeros(3, N)
    ex = Tuple{Int,Int,Float64}[]
    bonded = Tuple{Int,Int}[]
    n1 = ceil(Int, cbrt(nm))
    ax, ay, az = L[1] / n1, L[2] / n1, L[3] / n1
    idx = 0
    for ix in 0:(n1 - 1), iy in 0:(n1 - 1), iz in 0:(n1 - 1)
        idx >= nm && break
        idx += 1
        o = 3 * idx - 2
        R[1, o] = mod((ix + 0.5) * ax + 0.03 * randn(rng), L[1])
        R[2, o] = mod((iy + 0.5) * ay + 0.03 * randn(rng), L[2])
        R[3, o] = mod((iz + 0.5) * az + 0.03 * randn(rng), L[3])
        u = normalize(randn(rng, 3))
        v = normalize(cross(u, randn(rng, 3)))
        R[:, o + 1] .= R[:, o] .+ 0.09572 .* u
        R[:, o + 2] .= R[:, o] .+ 0.09572 .* (cosd(104.52) .* u .+ sind(104.52) .* v)
        push!(ex, (o, o + 1, 0.0), (o, o + 2, 0.0), (o + 1, o + 2, 0.5))
        push!(bonded, (o, o + 1), (o, o + 2), (o + 1, o + 2))
    end
    q = repeat([-0.834, 0.417, 0.417], nm)
    ty = repeat(Int32[1, 2, 2], nm)
    return R, q, ty, ex, bonded
end

# Well-separated liquid coordinates (`r_min >= 0.30 nm`) so arbitrary LJ types never
# overlap at bonded distances (`0.095 nm`) and overflow `:fixed64` clamp.
function _liquid_coords(n1::Int, a::Float64; seed::Int=41)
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
    return R, q, ex, L
end

function _eval_direct_modes(eng::CP.ClusterPairEngine{Float32}, rx, ry, rz, q, typ, box;
                            check_scalar::Bool=true, check_trace::Bool=true, check_add::Bool=false)
    N = length(rx)
    fx_n = CUDA.zeros(Float32, N); fy_n = CUDA.zeros(Float32, N); fz_n = CUDA.zeros(Float32, N)
    fx_s = CUDA.zeros(Float32, N); fy_s = CUDA.zeros(Float32, N); fz_s = CUDA.zeros(Float32, N)
    fx_f = CUDA.zeros(Float32, N); fy_f = CUDA.zeros(Float32, N); fz_f = CUDA.zeros(Float32, N)
    fx_r = CUDA.zeros(Float32, N); fy_r = CUDA.zeros(Float32, N); fz_r = CUDA.zeros(Float32, N)
    Ep_f = CUDA.zeros(Float32, N); V_f = CUDA.zeros(Float32, N, 6)
    Ep_r = CUDA.zeros(Float32, N); V_r = CUDA.zeros(Float32, N, 6)

    # Build & prune once so all modes share the exact same working list `cjw/m8w`.
    CP.update_list!(eng, rx, ry, rz, q, typ, box)
    CP.enqueue_prune!(eng, rx, ry, rz; mark=true)
    eng.list.prune_pending = false
    CUDA.synchronize()

    # Reference via fallback `_cluster_pair_kernel!` (`CP4E_OPT[] = false`).
    old_opt = CP.CP4E_OPT[]
    try
        CP.CP4E_OPT[] = false
        CP.enqueue_pairs!(eng, true, Val(false))
        CP.enqueue_scatter!(eng, rx, ry, rz, q, fx_r, fy_r, fz_r, Ep_r, V_r, true)
        CUDA.synchronize()
    finally
        CP.CP4E_OPT[] = old_opt
    end

    # Optimized `T128_reg` `Val(:none)`
    fill!(eng.vtrace, 0.0)
    CP.enqueue_pairs!(eng, Val(:none), Val(false); trace=check_trace)
    CP.enqueue_scatter!(eng, rx, ry, rz, q, fx_n, fy_n, fz_n, Ep_f, V_f, Val(:none); trace=check_trace)
    CUDA.synchronize()
    vt_none = Array(eng.vtrace)[1]

    # Optimized `T128_reg` `Val(:scalar)`
    e_scal = 0.0
    if check_scalar
        CP.enqueue_pairs!(eng, Val(:scalar), Val(false))
        CP.enqueue_scatter!(eng, rx, ry, rz, q, fx_s, fy_s, fz_s, Ep_f, V_f, Val(:scalar))
        CUDA.synchronize()
        e_scal = Array(eng.E_scalar)[1]
    end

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

    # Optional `add=true` check
    add_err = 0.0
    if check_add
        fx_a = CUDA.fill(Float32(1.25), N); fy_a = CUDA.fill(Float32(-2.5), N); fz_a = CUDA.fill(Float32(0.75), N)
        CP.enqueue_pairs!(eng, Val(:none), Val(false))
        CP.enqueue_scatter!(eng, rx, ry, rz, q, fx_a, fy_a, fz_a, Ep_f, V_f, Val(:none); add=true)
        CUDA.synchronize()
        Fa = vcat((Float64.(Array(fx_a)) .- 1.25)', (Float64.(Array(fy_a)) .+ 2.5)', (Float64.(Array(fz_a)) .- 0.75)')
        add_err = relF(Fa, Fn)
    end

    return (
        dF_none = relF(Fn, Fr),
        dF_scal = check_scalar ? relF(Fs, Fr) : 0.0,
        dF_full = relF(Ff, Fr),
        dE_scal = check_scalar ? abs(e_scal - Er) / max(abs(Er), 1.0) : 0.0,
        dE_full = abs(Ef - Er) / max(abs(Er), 1.0),
        dV_tr   = check_trace ? abs(vt_none - Vr_tr) / max(abs(Vr_tr), 1.0) : 0.0,
        add_err = add_err,
    )
end

@testset "Wave 2 Direct-Space Pair Kernel & Zero-LJ Segregation" verbose=true begin
    old_cm = CP.CELL_MATRIX[]
    old_seg = CP.ZERO_LJ_SEG[]
    old_opt = CP.CP4E_OPT[]
    old_fast = CP.FAST_PAIR_BODY[]
    old_lb = CP.LB_SHARED[]
    try
        CP.CELL_MATRIX[] = false
        CP.ZERO_LJ_SEG[] = 1
        CP.CP4E_OPT[] = true
        CP.FAST_PAIR_BODY[] = true
        CP.LB_SHARED[] = true

        @testset "Hardware-general helpers" begin
            mr = CP._f32shift_maxregs()
            @test 1 <= mr <= 72
            for ns in (1, 16, 128, 390, 1608, 100_000)
                ks = Int(CP._split_factor_128(ns))
                @test 1 <= ks <= 16
                @test ispow2(ks)
            end
        end

        @testset "LJ_UNIFORM detection & edge cases" begin
            L = (3.6, 3.6, 3.6)
            R, q, ty, ex, _ = _water_coords(512, L; seed=11)
            N = size(R, 2)
            # Water 2-type (O active, H zero) -> LJ_UNIFORM + has_zero_lj
            sig = [0.315061 0.0; 0.0 0.0]; eps = [0.636386 0.0; 0.0 0.0]; rcm = [0.9 0.0; 0.0 0.0]
            tab = CP.lj_type_table(sig, eps, rcm; T=Float32)
            eng_u = CP.ClusterPairEngine(Float32, N, L; lj=(table=tab, ntypes=2), rmax=0.9, skin=0.2,
                                         force_accumulation=:fixed64, typ=CuArray(ty))
            @test eng_u.ljk == CP.LJ_UNIFORM
            @test eng_u.has_zero_lj == true
            @test Array(eng_u.has_lj_t) == UInt8[1, 0]
            @test size(eng_u.fc, 2) == 3
            @test size(eng_u.fc_i64, 2) == 3

            # All-zero LJ table -> LJ_NONE
            tab0 = CP.lj_type_table(zeros(2, 2), zeros(2, 2), zeros(2, 2); T=Float32)
            eng_0 = CP.ClusterPairEngine(Float32, N, L; lj=(table=tab0, ntypes=2), rmax=0.9, skin=0.2,
                                         force_accumulation=:fixed64)
            @test eng_0.ljk == CP.LJ_NONE
            @test eng_0.has_zero_lj == false

            # Single-type Argon -> LJ_UNIFORM, has_zero_lj == false, COUL == false parity vs fallback
            R_ar, _, _, L_ar = _liquid_coords(10, 0.38; seed=12)
            N_ar = size(R_ar, 2)
            tab_ar = CP.lj_type_table(fill(0.34, 1, 1), fill(0.996, 1, 1), fill(0.9, 1, 1); T=Float32, shift=true)
            eng_ar = CP.ClusterPairEngine(Float32, N_ar, L_ar; lj=(table=tab_ar, ntypes=1), rmax=0.9, skin=0.2,
                                          force_accumulation=:fixed64, typ=CUDA.ones(Int32, N_ar))
            @test eng_ar.ljk == CP.LJ_UNIFORM
            @test eng_ar.has_zero_lj == false
            rx_ar = CuArray(Float32.(R_ar[1, :])); ry_ar = CuArray(Float32.(R_ar[2, :])); rz_ar = CuArray(Float32.(R_ar[3, :]))
            res_ar = _eval_direct_modes(eng_ar, rx_ar, ry_ar, rz_ar, nothing, CUDA.ones(Int32, N_ar), L_ar; check_add=true)
            @test res_ar.dF_none < 2e-6
            @test res_ar.dF_scal < 2e-6
            @test res_ar.dF_full < 2e-6
            @test res_ar.dE_scal < 2e-6
            @test res_ar.dE_full < 2e-6
            @test res_ar.dV_tr   < 2e-5
            @test res_ar.add_err < 1e-6

            # Non-uniform 2-type (distinct active types) -> NOT LJ_UNIFORM
            sig2 = [0.30 0.35; 0.35 0.40]; eps2 = [0.5 0.7; 0.7 1.0]; rcm2 = fill(0.9, 2, 2)
            tab2 = CP.lj_type_table(sig2, eps2, rcm2; T=Float32)
            eng_2 = CP.ClusterPairEngine(Float32, N, L; lj=(table=tab2, ntypes=2), rmax=0.9, skin=0.2)
            @test eng_2.ljk != CP.LJ_UNIFORM
        end

        @testset "Intra-C8 Zero-LJ Segregation (0.000 nm AABB & invariants)" begin
            L = (3.6, 3.6, 3.6)
            R, q, ty, ex, _ = _water_coords(512, L; seed=17)
            N = size(R, 2)
            rx = CuArray(Float32.(R[1, :])); ry = CuArray(Float32.(R[2, :])); rz = CuArray(Float32.(R[3, :]))
            qg = CuArray(Float32.(q)); tyg = CuArray(ty)
            spec = ESX.ElectrostaticsSpec(coulomb_prefactor=138.935458, real_cutoff=0.9,
                                          split=ESX.C2ProlateSplit(0.9, ESX.generalized_prolate_shape_for_tolerance(5e-4, 2)),
                                          window=ESX.C2ProlateWindow(4, ESX.generalized_prolate_shape_for_tolerance(5e-4, 3)),
                                          mesh=(32, 32, 32), influence=:c2_esp)
            cp = CP.coulomb_polynomial(spec.split, spec.coulomb_prefactor; T=Float32, cutoff=0.9)
            tab = CP.lj_type_table([0.315061 0.0; 0.0 0.0], [0.636386 0.0; 0.0 0.0], [0.9 0.0; 0.0 0.0]; T=Float32)
            exc_rows = ESX._exception_rows(Float32, N, ex)

            eng0 = CP.ClusterPairEngine(Float32, N, L; lj=(table=tab, ntypes=2), coulomb=cp, rmax=0.9, skin=0.2,
                                        exceptions=exc_rows, force_accumulation=:fixed64, typ=tyg)
            eng1 = CP.ClusterPairEngine(Float32, N, L; lj=(table=tab, ntypes=2), coulomb=cp, rmax=0.9, skin=0.2,
                                        exceptions=exc_rows, force_accumulation=:fixed64, typ=tyg)

            CP.ZERO_LJ_SEG[] = 0
            CP.update_list!(eng0, rx, ry, rz, qg, tyg, L)
            CP.ZERO_LJ_SEG[] = 1
            CP.update_list!(eng1, rx, ry, rz, qg, tyg, L)
            CUDA.synchronize()

            L0, L1 = eng0.list, eng1.list
            ns0 = Int(Array(L0.counts)[CP.CL_NS]); ns1 = Int(Array(L1.counts)[CP.CL_NS])
            @test ns0 == ns1 && ns1 > 0
            nc = 8 * ns1

            # Exact 0.000 nm C8 membership & AABB invariance: compare `_cluster_assign_kernel!`
            # vs `_cluster_assign_lj_kernel!` on the identical input `L1.border`/`sc_first`/`sc_n`
            # (independent of `_bin_scatter_kernel!` atomic z-bin order).
            perm_noseg = CUDA.zeros(Int32, L1.nslot)
            sof_noseg  = CUDA.zeros(Int32, N)
            @cuda threads=CP.SUPER blocks=L1.NSmax CP._cluster_assign_kernel!(
                perm_noseg, sof_noseg, L1.border, L1.sc_first, L1.sc_n, L1.counts, rx, ry, rz, L1.geom)
            CUDA.synchronize()
            perm0_same = Array(perm_noseg); perm1 = Array(L1.perm)
            for c in 0:(nc - 1)
                base = 8 * c
                a0 = sort!(filter(!iszero, perm0_same[(base + 1):(base + 8)]))
                a1 = sort!(filter(!iszero, perm1[(base + 1):(base + 8)]))
                @test a0 == a1   # exact identical C8 membership -> 0.000 nm AABB inflation!
            end

            # Bijection & intra-C8 low-slot LJ / high-slot zero-LJ packing & ts[s] == 0
            sof1 = Array(L1.slot_of); ts1 = Array(L1.ts)
            seen = falses(N)
            for i in 1:N
                s = sof1[i]
                @test 0 <= s < length(perm1)
                @test perm1[s + 1] == i
                seen[i] = true
            end
            @test all(seen)

            upper_zlj_0 = 0; upper_zlj_1 = 0; non_empty_c = 0
            ts0 = Array(L0.ts)
            for c in 0:(nc - 1)
                base = 8 * c
                any_occ = any(perm1[base + k] != 0 for k in 1:8)
                any_occ || continue
                non_empty_c += 1
                seen_zero = false
                for k in 1:8
                    s = base + k
                    p = perm1[s]
                    if p == 0
                        @test ts1[s] == Int32(0)
                        seen_zero = true
                    else
                        is_lj = (ty[p] == Int32(1))
                        @test ts1[s] == (is_lj ? ty[p] : Int32(0))
                        if is_lj
                            @test !seen_zero   # LJ atoms strictly precede zero-LJ/padding slots!
                        else
                            seen_zero = true
                        end
                    end
                end
                all(ts0[base + k] == Int32(0) for k in 5:8) && (upper_zlj_0 += 1)
                all(ts1[base + k] == Int32(0) for k in 5:8) && (upper_zlj_1 += 1)
            end
            @test upper_zlj_1 / non_empty_c > 0.90
            @test upper_zlj_1 > upper_zlj_0

            # Force & energy parity between SEG=0 and SEG=1
            fx0 = CUDA.zeros(Float32, N); fy0 = CUDA.zeros(Float32, N); fz0 = CUDA.zeros(Float32, N)
            fx1 = CUDA.zeros(Float32, N); fy1 = CUDA.zeros(Float32, N); fz1 = CUDA.zeros(Float32, N)
            Ep0 = CUDA.zeros(Float32, N); V0 = CUDA.zeros(Float32, N, 6)
            Ep1 = CUDA.zeros(Float32, N); V1 = CUDA.zeros(Float32, N, 6)
            CP.enqueue_prune!(eng0, rx, ry, rz; mark=true); eng0.list.prune_pending = false
            CP.enqueue_prune!(eng1, rx, ry, rz; mark=true); eng1.list.prune_pending = false
            CP.enqueue_pairs!(eng0, Val(:scalar), Val(false))
            CP.enqueue_scatter!(eng0, rx, ry, rz, qg, fx0, fy0, fz0, Ep0, V0, Val(:scalar))
            CP.enqueue_pairs!(eng1, Val(:scalar), Val(false))
            CP.enqueue_scatter!(eng1, rx, ry, rz, qg, fx1, fy1, fz1, Ep1, V1, Val(:scalar))
            CUDA.synchronize()
            F0 = vcat(Float64.(Array(fx0))', Float64.(Array(fy0))', Float64.(Array(fz0))')
            F1 = vcat(Float64.(Array(fx1))', Float64.(Array(fy1))', Float64.(Array(fz1))')
            @test relF(F1, F0) < 1e-6
            @test abs(Array(eng1.E_scalar)[1] - Array(eng0.E_scalar)[1]) / abs(Array(eng0.E_scalar)[1]) < 1e-6
        end

        @testset "All 7 LJK modes, DISP, VDWMOD, exclusions, sh_id==27 wrap, determinism & 0B spill" begin
            L = (3.6, 3.6, 3.6)
            R, q, ty_w, ex_w, bond_w = _water_coords(512, L; seed=23)
            N = size(R, 2)
            rx = CuArray(Float32.(R[1, :])); ry = CuArray(Float32.(R[2, :])); rz = CuArray(Float32.(R[3, :]))
            qg = CuArray(Float32.(q)); tyg_w = CuArray(ty_w)
            rc = 0.9
            c_sp = ESX.C2ProlateSplit(rc, ESX.generalized_prolate_shape_for_tolerance(5e-4, 2))
            cp = CP.coulomb_polynomial(c_sp, 138.935458; T=Float32, cutoff=rc)
            d_sp = ESX.C2ProlateDispersionSplit(rc, ESX.generalized_prolate_shape_for_tolerance(5e-4, 2))
            dp = CP.dispersion_polynomial(d_sp; T=Float32, cutoff=rc)
            exc_w = ESX._exception_rows(Float32, N, ex_w)

            # 1. LJ_NONE (pure Coulomb + exclusions)
            eng_none = CP.ClusterPairEngine(Float32, N, L; lj=nothing, coulomb=cp, rmax=rc, skin=0.2,
                                            exceptions=exc_w, force_accumulation=:fixed64)
            @test eng_none.ljk == CP.LJ_NONE
            r = _eval_direct_modes(eng_none, rx, ry, rz, qg, CUDA.ones(Int32, N), L)
            @test r.dF_none < 2e-6 && r.dF_scal < 2e-6 && r.dE_scal < 2e-6 && r.dV_tr < 2e-5

            # 2. LJ_UNIFORM (plain, LJPME DISP, force_switch, potential_switch, SAME_RC=false, FAST=false, :float32)
            tab_u = CP.lj_type_table([0.315061 0.0; 0.0 0.0], [0.636386 0.0; 0.0 0.0], [rc 0.0; 0.0 0.0]; T=Float32)
            for (tag, disp_arg, sw_arg, fa) in (
                ("uniform_plain",    nothing, CP.no_lj_switch(Float32), :fixed64),
                ("uniform_disp",     dp,      CP.no_lj_switch(Float32), :fixed64),
                ("uniform_fswitch",  nothing, CP.lj_cluster_switch(Float32, 0.75, rc, :force_switch), :fixed64),
                ("uniform_pswitch",  nothing, CP.lj_cluster_switch(Float32, 0.75, rc, :potential_switch), :fixed64),
                ("uniform_f32acc",   nothing, CP.no_lj_switch(Float32), :float32),
            )
                eng = CP.ClusterPairEngine(Float32, N, L; lj=(table=tab_u, ntypes=2), coulomb=cp,
                                           dispersion=disp_arg, ljsw=sw_arg, rmax=rc, skin=0.2,
                                           exceptions=exc_w, lj_excluded=(disp_arg !== nothing),
                                           force_accumulation=fa, typ=tyg_w)
                @test eng.ljk == CP.LJ_UNIFORM
                res = _eval_direct_modes(eng, rx, ry, rz, qg, tyg_w, L)
                @test res.dF_none < 2e-6
                @test res.dF_scal < 2e-6
                @test res.dE_scal < 2e-6
                @test res.dV_tr   < 2e-5
            end
            # SAME_RC=false + FAST_PAIR_BODY=false
            tab_u_s = CP.lj_type_table([0.315061 0.0; 0.0 0.0], [0.636386 0.0; 0.0 0.0], [0.80 0.0; 0.0 0.0]; T=Float32)
            eng_src = CP.ClusterPairEngine(Float32, N, L; lj=(table=tab_u_s, ntypes=2), coulomb=cp, rmax=rc, skin=0.2,
                                           exceptions=exc_w, force_accumulation=:fixed64, typ=tyg_w)
            @test eng_src.same_rc == false
            res_src = _eval_direct_modes(eng_src, rx, ry, rz, qg, tyg_w, L)
            @test res_src.dF_none < 2e-6 && res_src.dF_scal < 2e-6 && res_src.dE_scal < 2e-6
            CP.FAST_PAIR_BODY[] = false
            res_nf = _eval_direct_modes(eng_src, rx, ry, rz, qg, tyg_w, L)
            CP.FAST_PAIR_BODY[] = true
            @test res_nf.dF_none < 2e-6 && res_nf.dF_scal < 2e-6 && res_nf.dE_scal < 2e-6

            # Well-separated liquid coordinates (`r_min >= 0.30 nm`) for multi-type LJ modes
            R_liq, q_liq, ex_liq, L_liq = _liquid_coords(10, 0.38; seed=29)
            N_liq = size(R_liq, 2)
            rx_l = CuArray(Float32.(R_liq[1, :])); ry_l = CuArray(Float32.(R_liq[2, :])); rz_l = CuArray(Float32.(R_liq[3, :]))
            qg_l = CuArray(Float32.(q_liq))
            exc_l = ESX._exception_rows(Float32, N_liq, ex_liq)

            # 3. LJ_SEPARABLE (geometric-mean 3-type with zero-LJ type 3, plain + DISP)
            s6v = [0.05, 0.03, 0.0]; s12v = [0.002, 0.0009, 0.0]
            tab_sep = [let c6 = s6v[a] * s6v[b], c12 = s12v[a] * s12v[b]
                           (Float32(c6), Float32(c12), (c6 > 0 || c12 > 0) ? Float32(rc^2) : 0.0f0, 0.0f0)
                       end for a in 1:3 for b in 1:3]
            ty3 = Int32[iszero(i % 3) ? 3 : (iseven(i) ? 2 : 1) for i in 1:N_liq]
            tyg3 = CuArray(ty3)
            for disp_arg in (nothing, dp)
                eng = CP.ClusterPairEngine(Float32, N_liq, L_liq; lj=(table=tab_sep, ntypes=3), coulomb=cp,
                                           dispersion=disp_arg, rmax=rc, skin=0.2, exceptions=exc_l,
                                           lj_excluded=(disp_arg !== nothing), force_accumulation=:fixed64, typ=tyg3)
                @test eng.ljk == CP.LJ_SEPARABLE
                res = _eval_direct_modes(eng, rx_l, ry_l, rz_l, qg_l, tyg3, L_liq)
                @test res.dF_none < 2e-6 && res.dF_scal < 2e-6 && res.dE_scal < 2e-6 && res.dV_tr < 2e-5
            end

            # 4. LJ_TABLE_SHARED (non-separable LB 4-type with zero-LJ type 4 + 1-4 LJ & Coulomb scaling + DISP!)
            sig4_d = [0.315061, 0.34, 0.28, 0.0]; eps4_d = [0.636386, 0.45, 0.25, 0.0]
            sig4 = [eps4_d[a] > 0 && eps4_d[b] > 0 ? 0.5 * (sig4_d[a] + sig4_d[b]) : 0.0 for a in 1:4, b in 1:4]
            eps4 = [sqrt(eps4_d[a] * eps4_d[b]) for a in 1:4, b in 1:4]
            rcm4 = [eps4[a, b] > 0 ? rc : 0.0 for a in 1:4, b in 1:4]
            tab4 = CP.lj_type_table(sig4, eps4, rcm4; T=Float32)
            ty4 = Int32[i % 3 == 0 ? 4 : ((i % 3 == 2) ? 4 : (1 + ((i ÷ 3) % 3))) for i in 1:N]
            tyg4 = CuArray(ty4)
            lj_ex4 = [(o, o + 2, 0.5) for o in 1:3:(N - 2)]
            ex_lj_rows, corr4 = CP.bond_exclusion_rows(Float32, N, bond_w, ex_w; coulomb=true, typ=tyg4, lj_exceptions=lj_ex4)
            for disp_arg in (nothing, dp)
                eng = CP.ClusterPairEngine(Float32, N, L; lj=(table=tab4, ntypes=4), coulomb=cp,
                                           dispersion=disp_arg, rmax=rc, skin=0.2,
                                           exceptions=ex_lj_rows, lj_excluded=true, corrections=corr4,
                                           force_accumulation=:fixed64, typ=tyg4)
                @test eng.ljk == CP.LJ_TABLE_SHARED
                @test eng.has_zero_lj == true
                res = _eval_direct_modes(eng, rx, ry, rz, qg, tyg4, L)
                @test res.dF_none < 2e-6 && res.dF_scal < 2e-6 && res.dE_scal < 2e-6 && res.dV_tr < 2e-5

                # Verify 0 B local memory spill on Val(:none) for LJ_TABLE_SHARED (both plain & LJPME DISP)!
                L_e = eng.list
                ks = Int(CP._split_factor_128(L_e.NSmax))
                rp2 = nextfloat(max(Float32(Float64(eng.rmax)^2), eng.lrc2u, eng.coul.rc2, eng.disp.rc2))
                kargs = (CP._slot_forces(eng), eng.E_scalar, L_e.posq, L_e.ts, L_e.s6, L_e.s12,
                         L_e.sciw, L_e.cjw, L_e.m8w, L_e.xidw, L_e.masks, L_e.counts, L_e.geom,
                         eng.ljp, eng.s6t, eng.lj_uniform, eng.ntypes, eng.lrc2u, eng.irc6,
                         eng.coul, eng.disp, eng.ljsw, Int32(trailing_zeros(ks)), rp2,
                         Val(eng.ljk), Val(eng.lj_excluded), Val(eng.coulomb), Val(eng.irc6 != 0.0f0),
                         eng.vtrace, Val(false), Val(eng.dispersion), Val(eng.same_rc), Val(true), Val(:none))
                kobj = @cuda launch=false maxregs=CP._f32shift_maxregs() CP._cluster_pair_kernel_f32shift!(kargs...)
                @test CUDA.memory(kobj).local == 0
            end

            # 5. LJ_LB_SHARED (`ntypes = 20` > 16, exact LB) & 6. LJ_TABLE_GLOBAL (`ntypes = 20`, non-LB)
            nt20 = 20
            sig20_d = [a <= 15 ? (0.26 + 0.01 * a) : 0.0 for a in 1:nt20]
            eps20_d = [a <= 15 ? (0.20 + 0.05 * a) : 0.0 for a in 1:nt20]
            sig20 = [eps20_d[a] > 0 && eps20_d[b] > 0 ? 0.5 * (sig20_d[a] + sig20_d[b]) : 0.0 for a in 1:nt20, b in 1:nt20]
            eps20 = [sqrt(eps20_d[a] * eps20_d[b]) for a in 1:nt20, b in 1:nt20]
            rcm20 = [eps20[a, b] > 0 ? rc : 0.0 for a in 1:nt20, b in 1:nt20]
            tab20_lb = CP.lj_type_table(sig20, eps20, rcm20; T=Float32)
            ty20 = Int32[i % 3 == 0 ? 20 : (1 + (i % 15)) for i in 1:N_liq]
            tyg20 = CuArray(ty20)
            for disp_arg in (nothing, dp)
                eng_lb = CP.ClusterPairEngine(Float32, N_liq, L_liq; lj=(table=tab20_lb, ntypes=nt20, sigma=sig20, epsilon=eps20, rcut=rcm20),
                                              coulomb=cp, dispersion=disp_arg, rmax=rc, skin=0.2,
                                              exceptions=exc_l, lj_excluded=(disp_arg !== nothing),
                                              force_accumulation=:fixed64, typ=tyg20)
                @test eng_lb.ljk == CP.LJ_LB_SHARED
                res_lb = _eval_direct_modes(eng_lb, rx_l, ry_l, rz_l, qg_l, tyg20, L_liq)
                @test res_lb.dF_none < 2e-6 && res_lb.dF_scal < 2e-6 && res_lb.dE_scal < 2e-6
            end
            # Break LB on pair (1, 2) -> forces LJ_TABLE_GLOBAL
            eps20_g = copy(eps20); eps20_g[1, 2] *= 1.35; eps20_g[2, 1] *= 1.35
            tab20_g = CP.lj_type_table(sig20, eps20_g, rcm20; T=Float32)
            for disp_arg in (nothing, dp)
                eng_gl = CP.ClusterPairEngine(Float32, N_liq, L_liq; lj=(table=tab20_g, ntypes=nt20),
                                              coulomb=cp, dispersion=disp_arg, rmax=rc, skin=0.2,
                                              exceptions=exc_l, lj_excluded=(disp_arg !== nothing),
                                              force_accumulation=:fixed64, typ=tyg20)
                @test eng_gl.ljk == CP.LJ_TABLE_GLOBAL
                res_gl = _eval_direct_modes(eng_gl, rx_l, ry_l, rz_l, qg_l, tyg20, L_liq)
                @test res_gl.dF_none < 2e-6 && res_gl.dF_scal < 2e-6 && res_gl.dE_scal < 2e-6
            end

            # 7. LJ_MIXED (per-particle sigma)
            sig_p = CuArray(Float32[0.28 + 0.03 * (i % 3) for i in 1:N_liq])
            eng_mx = CP.ClusterPairEngine(Float32, N_liq, L_liq;
                                          lj=(mixed=(sigma=sig_p, epsilon=0.6, factor=2.5, energy_shift=0.0),),
                                          coulomb=cp, rmax=rc, skin=0.2, exceptions=exc_l,
                                          force_accumulation=:fixed64)
            @test eng_mx.ljk == CP.LJ_MIXED
            res_mx = _eval_direct_modes(eng_mx, rx_l, ry_l, rz_l, qg_l, CUDA.ones(Int32, N_liq), L_liq)
            @test res_mx.dF_none < 2e-6 && res_mx.dF_scal < 2e-6 && res_mx.dE_scal < 2e-6

            # 8. Explicit `sh_id == 27` periodic wrap sentinel test!
            eng_wrap = CP.ClusterPairEngine(Float32, N, L; lj=(table=tab4, ntypes=4), coulomb=cp,
                                            rmax=rc, skin=0.2, exceptions=exc_w, force_accumulation=:fixed64, typ=tyg4)
            CP.update_list!(eng_wrap, rx, ry, rz, qg, tyg4, L)
            CP.enqueue_prune!(eng_wrap, rx, ry, rz; mark=true)
            eng_wrap.list.prune_pending = false
            # Reference before forcing sentinel
            fx_w0 = CUDA.zeros(Float32, N); fy_w0 = CUDA.zeros(Float32, N); fz_w0 = CUDA.zeros(Float32, N)
            Ep_w = CUDA.zeros(Float32, N); V_w = CUDA.zeros(Float32, N, 6)
            CP.enqueue_pairs!(eng_wrap, Val(:scalar), Val(false))
            CP.enqueue_scatter!(eng_wrap, rx, ry, rz, qg, fx_w0, fy_w0, fz_w0, Ep_w, V_w, Val(:scalar))
            CUDA.synchronize()
            Fw0 = vcat(Float64.(Array(fx_w0))', Float64.(Array(fy_w0))', Float64.(Array(fz_w0))')
            Ew0 = Array(eng_wrap.E_scalar)[1]
            # Force every entry's 5-bit shift field `(ent >> 1) & 31` to sentinel `27`!
            cjw_h = Array(eng_wrap.list.cjw)
            nw_w = Int(Array(eng_wrap.list.sciw)[Int(Array(eng_wrap.list.counts)[CP.CL_NS]) + 1])
            for e in 1:nw_w
                cjw_h[e] = (cjw_h[e] & ~UInt32(31 << 1)) | UInt32(27 << 1)
            end
            copyto!(eng_wrap.list.cjw, cjw_h)
            fx_w1 = CUDA.zeros(Float32, N); fy_w1 = CUDA.zeros(Float32, N); fz_w1 = CUDA.zeros(Float32, N)
            CP.enqueue_pairs!(eng_wrap, Val(:scalar), Val(false))
            CP.enqueue_scatter!(eng_wrap, rx, ry, rz, qg, fx_w1, fy_w1, fz_w1, Ep_w, V_w, Val(:scalar))
            CUDA.synchronize()
            Fw1 = vcat(Float64.(Array(fx_w1))', Float64.(Array(fy_w1))', Float64.(Array(fz_w1))')
            Ew1 = Array(eng_wrap.E_scalar)[1]
            @test relF(Fw1, Fw0) < 2e-6
            @test abs(Ew1 - Ew0) / max(abs(Ew0), 1.0) < 2e-6

            # 9. Bitwise `:fixed64` determinism across 5 runs (`Val(:none)` & `Val(:scalar)`)
            eng_det = CP.ClusterPairEngine(Float32, N, L; lj=(table=tab_u, ntypes=2), coulomb=cp, rmax=rc, skin=0.2,
                                           exceptions=exc_w, force_accumulation=:fixed64, typ=tyg_w)
            CP.update_list!(eng_det, rx, ry, rz, qg, tyg_w, L)
            CP.enqueue_prune!(eng_det, rx, ry, rz; mark=true); eng_det.list.prune_pending = false
            fx_d0 = CUDA.zeros(Float32, N); fy_d0 = CUDA.zeros(Float32, N); fz_d0 = CUDA.zeros(Float32, N)
            CP.enqueue_pairs!(eng_det, Val(:none), Val(false))
            CP.enqueue_scatter!(eng_det, rx, ry, rz, qg, fx_d0, fy_d0, fz_d0, Ep_w, V_w, Val(:none))
            CUDA.synchronize()
            ref_x = Array(fx_d0); ref_y = Array(fy_d0); ref_z = Array(fz_d0)
            for _ in 1:5
                CP.enqueue_pairs!(eng_det, Val(:none), Val(false))
                CP.enqueue_scatter!(eng_det, rx, ry, rz, qg, fx_d0, fy_d0, fz_d0, Ep_w, V_w, Val(:none))
                CUDA.synchronize()
                @test Array(fx_d0) == ref_x
                @test Array(fy_d0) == ref_y
                @test Array(fz_d0) == ref_z
            end

            # 10. Verify 0 B local spill on LJ_UNIFORM (plain & DISP)
            for disp_arg in (nothing, dp)
                eng_sp = CP.ClusterPairEngine(Float32, N, L; lj=(table=tab_u, ntypes=2), coulomb=cp,
                                              dispersion=disp_arg, rmax=rc, skin=0.2,
                                              exceptions=exc_w, force_accumulation=:fixed64, typ=tyg_w)
                CP.update_list!(eng_sp, rx, ry, rz, qg, tyg_w, L)
                L_e = eng_sp.list
                ks = Int(CP._split_factor_128(L_e.NSmax))
                rp2 = nextfloat(max(Float32(Float64(eng_sp.rmax)^2), eng_sp.lrc2u, eng_sp.coul.rc2, eng_sp.disp.rc2))
                kargs = (CP._slot_forces(eng_sp), eng_sp.E_scalar, L_e.posq, L_e.ts, L_e.s6, L_e.s12,
                         L_e.sciw, L_e.cjw, L_e.m8w, L_e.xidw, L_e.masks, L_e.counts, L_e.geom,
                         eng_sp.ljp, eng_sp.s6t, eng_sp.lj_uniform, eng_sp.ntypes, eng_sp.lrc2u, eng_sp.irc6,
                         eng_sp.coul, eng_sp.disp, eng_sp.ljsw, Int32(trailing_zeros(ks)), rp2,
                         Val(eng_sp.ljk), Val(eng_sp.lj_excluded), Val(eng_sp.coulomb), Val(eng_sp.irc6 != 0.0f0),
                         eng_sp.vtrace, Val(false), Val(eng_sp.dispersion), Val(eng_sp.same_rc), Val(true), Val(:none))
                kobj = @cuda launch=false maxregs=CP._f32shift_maxregs() CP._cluster_pair_kernel_f32shift!(kargs...)
                @test CUDA.memory(kobj).local == 0
            end
        end

        @testset "Multi-step DeviceEngine MD, rebuilds, prunes, NPT box change & Float64" begin
            L = (3.6, 3.6, 3.6)
            R, q, ty, ex, _ = _water_coords(512, L; seed=31)
            N = size(R, 2)
            rng = MersenneTwister(32)
            V = randn(rng, 3, N) .* 0.08
            V .-= sum(V; dims=2) ./ N
            spec = ESX.ElectrostaticsSpec(coulomb_prefactor=138.935458, real_cutoff=0.9,
                                          split=ESX.C2ProlateSplit(0.9, ESX.generalized_prolate_shape_for_tolerance(5e-4, 2)),
                                          window=ESX.C2ProlateWindow(4, ESX.generalized_prolate_shape_for_tolerance(5e-4, 3)),
                                          mesh=(32, 32, 32), influence=:c2_esp)
            for T in (Float32, Float64)
                st = SC.build_simulation(; N=N, box=L, nonbonded=:lj, cutoff=T(0.9), skin=T(0.16), cap=Int32(600),
                                         epsilon=T(0.636386), sigma=T(0.315061), mass=T(12.0), dt=T(0.0005),
                                         precision=(T === Float64 ? :f64 : :f32), charges=q,
                                         spatial_reorder=false, neigh_interval=10_000)
                copyto!(st.rx, T.(R[1, :])); copyto!(st.ry, T.(R[2, :])); copyto!(st.rz, T.(R[3, :]))
                copyto!(st.vx, T.(V[1, :])); copyto!(st.vy, T.(V[2, :])); copyto!(st.vz, T.(V[3, :]))
                copyto!(st.typeid, ty)
                st.sigma_pair = CuArray(T.([0.315061 0.0; 0.0 0.0]))
                st.epsilon_pair = CuArray(T.([0.636386 0.0; 0.0 0.0]))
                st.rcut_pair = CuArray(T.([0.9 0.0; 0.0 0.0]))
                attach_electrostatics!(st, spec; exceptions=ex)
                set_nonbonded_backend!(st, :cluster)
                integ = SC.nve(st)
                for step_i in 1:30
                    SC.step!(st, integ, st.dt; compute_energy=(step_i % 10 == 0))
                end
                DE.synchronize_state!(st)
                @test st.cluster isa CP.ClusterPairEngine
                @test st.cluster.ljk == CP.LJ_UNIFORM
                @test st.cluster.has_zero_lj == true
                c = Array(CP.engine_counts(st.cluster))
                @test c[CP.CL_ERR] == 0
                @test c[CP.CL_NBUILD] >= 1
                @test c[CP.CL_NPRUNE] >= c[CP.CL_NBUILD]
                @test all(isfinite, Array(st.fx))
                @test all(isfinite, Array(st.Epot))
                # Mid-run NPT box scaling + 10 more steps
                if T === Float32
                    s_box = Float32(1.015)
                    st.box3 = (st.box3[1] * s_box, st.box3[2] * s_box, st.box3[3] * s_box)
                    st.rx .*= s_box; st.ry .*= s_box; st.rz .*= s_box
                    for step_i in 1:10
                        SC.step!(st, integ, st.dt; compute_energy=(step_i == 10))
                    end
                    DE.synchronize_state!(st)
                    c2 = Array(CP.engine_counts(st.cluster))
                    @test c2[CP.CL_ERR] == 0
                    @test all(isfinite, Array(st.fx))
                end
                CUDA.device_synchronize()
            end
        end
    finally
        CUDA.device_synchronize()
        CP.CELL_MATRIX[] = old_cm
        CP.ZERO_LJ_SEG[] = old_seg
        CP.CP4E_OPT[] = old_opt
        CP.FAST_PAIR_BODY[] = old_fast
        CP.LB_SHARED[] = old_lb
    end
end

end # module
