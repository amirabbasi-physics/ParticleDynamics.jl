module P1E2DirectPairsGPUChecks
# Targeted GPU test suite for Phase 1E-Final Direct-Space Pair Kernel optimizations:
#   1. Fused intra-C8 zero-LJ segregation (`_cluster_assign_pack_bbox_order_kernel!` `Val(SEG_ZLJ)`):
#      - 0.000 nm AABB invariance (bit-exact cluster & super-cluster AABBs and C8 membership)
#      - intra-C8 ordering (`has_lj == 1` in 0..k-1, `has_lj == 0` in k..7, padding after)
#      - `zero_LJ_J4 > 40%` on water (`LJ_UNIFORM`, no `corrections`), NaCl+water, and protein-like
#        (`LJ_TABLE_SHARED`, with `corrections.typ`) via both `build!` and `DeviceEngine`
#   2. Warp-uniform `COUL_ONLY` (`!j_has_lj`) fast path & `i_lj_bits` register masking on
#      `_cluster_pair_kernel_f32shift_fast!` and `_cluster_pair_kernel_f32shift_v3!` across
#      `LJ_UNIFORM`, `LJ_TABLE_SHARED`, `LJ_LB_SHARED`, `LJ_SEPARABLE`, `COUL=false`, `DISP`,
#      `:none` / `trace=true` / `:scalar` / `:full`, and `:fixed64` bitwise determinism
#   3. Lean single-branch `_to_fixed64_checked`: bit-exact parity across normal, clamp-only,
#      overflow-latch (`CL_ERR_FIXED64_OVERFLOW`), nonfinite-latch (`CL_ERR_FIXED64_NONFINITE`),
#      and adaptive scales
#   4. `0 B` PTX `.local` spills on all modified assign and F32 pair kernels
using Test, CUDA, ParticleDynamics, Random, LinearAlgebra

const SC  = ParticleDynamics.SimulationCore
const DE  = ParticleDynamics.DeviceEngine
const CP  = ParticleDynamics.ClusterPairs
const ESX = ParticleDynamics.Electrostatics

relF(a, b) = norm(a .- b) / max(norm(b), 1e-30)

function _water_coords(nm::Int, L::NTuple{3,Float64}; seed::Int=301)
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
        push!(ex, (o, o + 1, 0.0), (o, o + 2, 0.0), (o + 1, o + 2, 0.0))
        push!(bonded, (o, o + 1), (o, o + 2), (o + 1, o + 2))
    end
    q = repeat([-0.834, 0.417, 0.417], nm)
    ty = repeat(Int32[1, 2, 2], nm)
    return R, q, ty, ex, bonded
end

function _liquid_coords(n1::Int, a::Float64; seed::Int=307)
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

function _build_lb_table(n_act::Int, n_zero::Int, rc::Float64; T::Type=Float32)
    nt = n_act + n_zero
    sig_d = [a <= n_act ? (0.24 + 0.004 * a) : 0.0 for a in 1:nt]
    eps_d = [a <= n_act ? (0.18 + 0.028 * a) : 0.0 for a in 1:nt]
    sig = [eps_d[a] > 0 && eps_d[b] > 0 ? 0.5 * (sig_d[a] + sig_d[b]) : 0.0 for a in 1:nt, b in 1:nt]
    eps = [sqrt(eps_d[a] * eps_d[b]) for a in 1:nt, b in 1:nt]
    rcm = [eps[a, b] > 0 ? rc : 0.0 for a in 1:nt, b in 1:nt]
    tab = CP.lj_type_table(sig, eps, rcm; T=T)
    return tab, sig, eps, rcm, nt
end

function _zero_lj_j4_fraction(eng::CP.ClusterPairEngine)
    L = eng.list
    cnt = Array(L.counts)
    ns = Int(cnt[CP.CL_NS])
    ne_w = L.ranged_work ? Int(cnt[CP.CL_NW]) : Int(Array(L.sciw)[ns + 1])
    cjw = Array(L.cjw)[1:ne_w]
    ts = Array(L.ts)
    zlj = 0
    tot = 0
    if CP.list_c_size(eng) == 4
        m8w = Array(L.m8w)[1:ne_w]
        @inbounds for e in 1:ne_w
            m8w[e] == 0 && continue
            cj = Int(cjw[e] >> 6)
            tot += 1
            all0 = true
            for t in 1:4
                ts[cj * 4 + t] != 0 && (all0 = false; break)
            end
            all0 && (zlj += 1)
        end
    else
        m8w = Array(L.m8w)[1:(2 * ne_w)]
        @inbounds for e in 1:ne_w
            cj = Int(cjw[e] >> 6)
            for wj in 0:1
                m8w[2 * e - 1 + wj] == 0 && continue
                tot += 1
                all0 = true
                for t in 1:4
                    ts[cj * 8 + wj * 4 + t] != 0 && (all0 = false; break)
                end
                all0 && (zlj += 1)
            end
        end
    end
    return tot == 0 ? 0.0 : zlj / tot
end

function _eval_general_ref!(eng::CP.ClusterPairEngine{T}, rx, ry, rz, q,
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

function _build_prune_seg!(eng::CP.ClusterPairEngine{T}, rx, ry, rz, q, typ, box; seg_zlj::Bool=true) where {T}
    L = eng.list
    CP.setup!(eng, box)
    CP.build!(L, rx, ry, rz; exo=eng.exo, exj=eng.exj, exs=eng.exs, exlj=eng.exlj,
              disp=eng.dispersion, coul=eng.coulomb, safe_pad=CP._safe_pad(eng),
              typ=typ, has_lj_t=eng.has_lj_t, seg_zlj=seg_zlj)
    while CP.ensure_capacity!(L)
        CP.build!(L, rx, ry, rz; exo=eng.exo, exj=eng.exj, exs=eng.exs, exlj=eng.exlj,
                  disp=eng.dispersion, coul=eng.coulomb, safe_pad=CP._safe_pad(eng),
                  typ=typ, has_lj_t=eng.has_lj_t, seg_zlj=seg_zlj)
    end
    CP._pack!(eng, rx, ry, rz, q, typ)
    CP.enqueue_prune!(eng, rx, ry, rz; mark=true)
    L.prune_pending = false
    CUDA.synchronize()
    return nothing
end

function _eval_seg_parity(eng::CP.ClusterPairEngine{Float32}, rx, ry, rz, q, typ, box;
                          check_trace::Bool=true, check_det::Bool=false)
    N = length(rx)
    fx_n = CUDA.zeros(Float32, N); fy_n = CUDA.zeros(Float32, N); fz_n = CUDA.zeros(Float32, N)
    fx_s = CUDA.zeros(Float32, N); fy_s = CUDA.zeros(Float32, N); fz_s = CUDA.zeros(Float32, N)
    fx_r = CUDA.zeros(Float32, N); fy_r = CUDA.zeros(Float32, N); fz_r = CUDA.zeros(Float32, N)
    Ep_f = CUDA.zeros(Float32, N); V_f = CUDA.zeros(Float32, N, 6)
    Ep_r = CUDA.zeros(Float32, N); V_r = CUDA.zeros(Float32, N, 6)

    _build_prune_seg!(eng, rx, ry, rz, q, typ, box; seg_zlj=true)
    zlj_frac = _zero_lj_j4_fraction(eng)
    _eval_general_ref!(eng, rx, ry, rz, q, fx_r, fy_r, fz_r, Ep_r, V_r)

    CP.enqueue_pairs!(eng, Val(:none), Val(false); trace=false)
    CP.enqueue_scatter!(eng, rx, ry, rz, q, fx_n, fy_n, fz_n, Ep_f, V_f, Val(:none); trace=false)
    CUDA.synchronize()
    fc_zero = all(iszero, Array(CP._slot_forces(eng)))

    det_exact = true
    if check_det
        fx_d = CUDA.zeros(Float32, N); fy_d = CUDA.zeros(Float32, N); fz_d = CUDA.zeros(Float32, N)
        CP.enqueue_pairs!(eng, Val(:none), Val(false); trace=false)
        CP.enqueue_scatter!(eng, rx, ry, rz, q, fx_d, fy_d, fz_d, Ep_f, V_f, Val(:none); trace=false)
        CUDA.synchronize()
        det_exact = (Array(fx_d) == Array(fx_n)) && (Array(fy_d) == Array(fy_n)) && (Array(fz_d) == Array(fz_n))
    end

    vt_none = 0.0
    if check_trace
        fx_t = CUDA.zeros(Float32, N); fy_t = CUDA.zeros(Float32, N); fz_t = CUDA.zeros(Float32, N)
        fill!(eng.vtrace, 0.0)
        CP.enqueue_pairs!(eng, Val(:none), Val(false); trace=true)
        CP.enqueue_scatter!(eng, rx, ry, rz, q, fx_t, fy_t, fz_t, Ep_f, V_f, Val(:none); trace=true)
        CUDA.synchronize()
        vt_none = Array(eng.vtrace)[1]
    end

    CP.enqueue_pairs!(eng, Val(:scalar), Val(false))
    CP.enqueue_scatter!(eng, rx, ry, rz, q, fx_s, fy_s, fz_s, Ep_f, V_f, Val(:scalar))
    CUDA.synchronize()
    e_scal = Array(eng.E_scalar)[1]

    Fn = vcat(Float64.(Array(fx_n))', Float64.(Array(fy_n))', Float64.(Array(fz_n))')
    Fs = vcat(Float64.(Array(fx_s))', Float64.(Array(fy_s))', Float64.(Array(fz_s))')
    Fr = vcat(Float64.(Array(fx_r))', Float64.(Array(fy_r))', Float64.(Array(fz_r))')
    Er = sum(Float64, Array(Ep_r))
    Vr_tr = sum(Float64, Array(V_r)[:, 1:3])

    return (
        zlj_frac = zlj_frac,
        dF_none  = relF(Fn, Fr),
        dF_scal  = relF(Fs, Fr),
        dE_scal  = abs(e_scal - Er) / max(abs(Er), 1.0),
        dV_tr    = check_trace ? abs(vt_none - Vr_tr) / max(abs(Vr_tr), 1.0) : 0.0,
        fc_zero  = fc_zero,
        det_exact = det_exact,
    )
end

@testset "Phase 1E-Final Direct-Space Pair Kernel Breakthrough" verbose=true begin
    rc = 0.90
    c_sp = ESX.C2ProlateSplit(rc, ESX.generalized_prolate_shape_for_tolerance(5e-4, 2))
    d_sp = ESX.C2ProlateDispersionSplit(rc, ESX.generalized_prolate_shape_for_tolerance(5e-4, 2))
    cp32 = CP.coulomb_polynomial(c_sp, 138.935458; T=Float32, cutoff=rc)
    dp32 = CP.dispersion_polynomial(d_sp; T=Float32, cutoff=rc)

    @testset "1. Fused Intra-C8 Zero-LJ Segregation: 0.000 nm AABB Invariance & zero_LJ_J4 > 40%" begin
        # 1a. Water (512 molecules = 1536 atoms, 1/3 O + 2/3 H) -> bit-exact AABB invariance
        Lbox = (3.4, 3.4, 3.4)
        R, q, ty, ex, _ = _water_coords(512, Lbox; seed=311)
        N = size(R, 2)
        rx = CuArray(Float32.(R[1, :])); ry = CuArray(Float32.(R[2, :])); rz = CuArray(Float32.(R[3, :]))
        qg = CuArray(Float32.(q)); tyg = CuArray(ty)
        tab_u = CP.lj_type_table([0.315061 0.0; 0.0 0.0], [0.636386 0.0; 0.0 0.0], [rc 0.0; 0.0 0.0]; T=Float32)
        exc_rows = ESX._exception_rows(Float32, N, ex)

        eng_noseg = CP.ClusterPairEngine(Float32, N, Lbox; lj=(table=tab_u, ntypes=2), coulomb=cp32,
                                         rmax=rc, skin=0.20, exceptions=exc_rows, force_accumulation=:fixed64, c_size=8)
        eng_seg   = CP.ClusterPairEngine(Float32, N, Lbox; lj=(table=tab_u, ntypes=2), coulomb=cp32,
                                         rmax=rc, skin=0.20, exceptions=exc_rows, force_accumulation=:fixed64, c_size=8)

        # Compare `_cluster_assign_pack_bbox_order_kernel!` `Val(false)` vs `Val(true)` on the EXACT SAME
        # binned supercluster ordering (`L0.border, L0.sc_first, L0.sc_n`) BEFORE pruning overwrites
        # `bb_lo`/`bb_hi` with per-J4 bounds, isolating exact 0.000 nm AABB & C8 invariance.
        L0 = eng_noseg.list
        CP.setup!(eng_noseg, Lbox)
        CP._build_bin_and_cols!(L0, rx, ry, rz)
        @cuda threads=CP.SUPER blocks=L0.NSmax CP._cluster_assign_pack_bbox_order_kernel!(
            L0.perm, L0.slot_of, L0.occ, L0.xs, L0.ys, L0.zs, L0.posq, L0.qs, L0.ts, L0.ts8, L0.s6, L0.s12,
            L0.bcx, L0.bcy, L0.bcz, L0.bhx, L0.bhy, L0.bhz, L0.bcx_f, L0.bcy_f, L0.bcz_f,
            L0.sbcx, L0.sbcy, L0.sbcz, L0.sbhx, L0.sbhy, L0.sbhz, L0.bb_lo, L0.bb_hi, L0.order,
            L0.border, L0.sc_first, L0.sc_n, L0.counts, rx, ry, rz,
            qg, tyg, eng_noseg.s6t, eng_noseg.s12t, eng_noseg.typ_map, eng_noseg.has_lj_t, L0.perm, L0.geom,
            Val(true), Val(false), Val(false), Val(false), Val(false), Val(true), Val(false), Val(false),
            Val(false), Val(true), Val(false))
        CUDA.synchronize()
        ns0 = Int(Array(L0.counts)[CP.CL_NS])
        @test ns0 > 0
        nc = 8 * ns0
        snap0 = Dict(f => Array(getfield(L0, f))[1:nc] for f in (:bcx, :bcy, :bcz, :bhx, :bhy, :bhz, :bcx_f, :bcy_f, :bcz_f))
        ssnap0 = Dict(f => Array(getfield(L0, f))[1:ns0] for f in (:sbcx, :sbcy, :sbcz, :sbhx, :sbhy, :sbhz))
        bb_lo0 = Array(L0.bb_lo)[1:(2 * nc)]; bb_hi0 = Array(L0.bb_hi)[1:(2 * ns0)]
        p0 = Array(L0.perm)

        @cuda threads=CP.SUPER blocks=L0.NSmax CP._cluster_assign_pack_bbox_order_kernel!(
            L0.perm, L0.slot_of, L0.occ, L0.xs, L0.ys, L0.zs, L0.posq, L0.qs, L0.ts, L0.ts8, L0.s6, L0.s12,
            L0.bcx, L0.bcy, L0.bcz, L0.bhx, L0.bhy, L0.bhz, L0.bcx_f, L0.bcy_f, L0.bcz_f,
            L0.sbcx, L0.sbcy, L0.sbcz, L0.sbhx, L0.sbhy, L0.sbhz, L0.bb_lo, L0.bb_hi, L0.order,
            L0.border, L0.sc_first, L0.sc_n, L0.counts, rx, ry, rz,
            qg, tyg, eng_noseg.s6t, eng_noseg.s12t, eng_noseg.typ_map, eng_noseg.has_lj_t, L0.perm, L0.geom,
            Val(true), Val(true), Val(false), Val(false), Val(false), Val(true), Val(false), Val(false),
            Val(false), Val(true), Val(false))
        CUDA.synchronize()

        # Exact 0.000 nm AABB invariance across EVERY cluster and super-cluster
        for f in (:bcx, :bcy, :bcz, :bhx, :bhy, :bhz, :bcx_f, :bcy_f, :bcz_f)
            a0 = snap0[f]
            a1 = Array(getfield(L0, f))[1:nc]
            @test all((isnan(x) && isnan(y)) || (x === y) for (x, y) in zip(a0, a1))
        end
        for f in (:sbcx, :sbcy, :sbcz, :sbhx, :sbhy, :sbhz)
            a0 = ssnap0[f]
            a1 = Array(getfield(L0, f))[1:ns0]
            @test all((isnan(x) && isnan(y)) || (x === y) for (x, y) in zip(a0, a1))
        end
        bb_lo1 = Array(L0.bb_lo)[1:(2 * nc)]; bb_hi1 = Array(L0.bb_hi)[1:(2 * ns0)]
        @test all(all((isnan(a) && isnan(b)) || (a === b) for (a, b) in zip(u, v)) for (u, v) in zip(bb_lo0, bb_lo1))
        @test all(all((isnan(a) && isnan(b)) || (a === b) for (a, b) in zip(u, v)) for (u, v) in zip(bb_hi0, bb_hi1))

        # Exact C8 membership preservation, bijection, and intra-C8 has_lj==1 before has_lj==0 ordering
        p1 = Array(L0.perm); sof1 = Array(L0.slot_of)
        for i in 1:N
            @test p1[sof1[i] + 1] == i
        end
        for c in 0:(nc - 1)
            s0 = p0[(8 * c + 1):(8 * c + 8)]
            s1 = p1[(8 * c + 1):(8 * c + 8)]
            @test Set(filter(!=(Int32(0)), s0)) == Set(filter(!=(Int32(0)), s1))
            seen_zlj = false
            seen_pad = false
            for idx in s1
                if idx == Int32(0)
                    seen_pad = true
                else
                    @test !seen_pad
                    has_lj = (ty[idx] == Int32(1))
                    if !has_lj
                        seen_zlj = true
                    else
                        @test !seen_zlj
                    end
                end
            end
        end

        _build_prune_seg!(eng_noseg, rx, ry, rz, qg, tyg, Lbox; seg_zlj=false)
        _build_prune_seg!(eng_seg,   rx, ry, rz, qg, tyg, Lbox; seg_zlj=true)
        ord1 = Array(eng_seg.list.order)
        @test length(ord1) == N && sort(ord1) == collect(1:N)
        zlj_noseg = _zero_lj_j4_fraction(eng_noseg)
        zlj_seg   = _zero_lj_j4_fraction(eng_seg)
        @test zlj_noseg < 0.25
        @test zlj_seg > 0.40

        # 1b. DeviceEngine end-to-end check:
        #     (i)  NaCl+water LJPME (`LJ_TABLE_SHARED` + `dispersion`, NO `corrections`, uses `eng.source[12]`)
        #          at rc=1.20 (auto C_8) -> auto `seg_zlj=true`, `zero_LJ_J4 > 40%` across MD rebuilds!
        #     (ii) Water (`LJ_UNIFORM`) at rc=0.90 (auto C_4) -> finite forces across MD rebuilds!
        rc_s1b = 1.20
        Lbox_s1b = (3.6, 3.6, 3.6)
        R_s1b, q_s1b, ty_s1b, ex_s1b, _ = _water_coords(512, Lbox_s1b; seed=312)
        ty_salt = Int32[i <= 60 ? (isodd(i) ? 3 : 4) : ty_s1b[i] for i in 1:N]
        sig_s = Float32[0.315061 0.0 0.285 0.378; 0.0 0.0 0.0 0.0; 0.285 0.0 0.255 0.348; 0.378 0.0 0.348 0.440]
        eps_s = Float32[0.636386 0.0 0.300 0.450; 0.0 0.0 0.0 0.0; 0.300 0.0 0.141 0.212; 0.450 0.0 0.212 0.318]
        rc_s  = Float32[eps_s[a, b] > 0 ? Float32(rc_s1b) : 0.0f0 for a in 1:4, b in 1:4]
        q_salt = Float64[i <= 60 ? (isodd(i) ? 1.0 : -1.0) : q_s1b[i] for i in 1:N]
        st_s = SC.build_simulation(; N=N, box=Lbox_s1b, nonbonded=:lj, cutoff=Float32(rc_s1b), skin=0.20f0,
                                   cap=Int32(256), epsilon=0.636386f0, sigma=0.315061f0, mass=16.0f0,
                                   dt=0.002f0, precision=:f32, charges=q_salt, spatial_reorder=false,
                                   neigh_interval=10_000, nonbonded_backend=:cluster, force_accumulation=:fixed64)
        copyto!(st_s.rx, Float32.(R_s1b[1, :])); copyto!(st_s.ry, Float32.(R_s1b[2, :])); copyto!(st_s.rz, Float32.(R_s1b[3, :]))
        copyto!(st_s.typeid, ty_salt)
        st_s.sigma_pair = CuArray(sig_s)
        st_s.epsilon_pair = CuArray(eps_s)
        st_s.rcut_pair = CuArray(rc_s)
        SC.set_nonbonded_backend!(st_s, :cluster; skin=0.20, prune_buffer=0.09, list_intervals=(10, 5))
        c_sp_s = ESX.C2ProlateSplit(rc_s1b, ESX.generalized_prolate_shape_for_tolerance(5e-4, 2))
        d_sp_s = ESX.C2ProlateDispersionSplit(rc_s1b, ESX.generalized_prolate_shape_for_tolerance(5e-4, 2))
        espec_s = ESX.ElectrostaticsSpec(coulomb_prefactor=138.935458, real_cutoff=rc_s1b, split=c_sp_s,
                                         window=ESX.C2ProlateWindow(4, ESX.generalized_prolate_shape_for_tolerance(5e-4, 3)),
                                         mesh=(32, 32, 32), influence=:c2_esp)
        dspec_s = ESX.DispersionSpec(real_cutoff=rc_s1b, split=d_sp_s,
                                     window=ESX.C2ProlateWindow(4, ESX.generalized_prolate_shape_for_tolerance(5e-4, 3)),
                                     mesh=(24, 24, 24), influence=:c2_esp)
        SC.attach_electrostatics!(st_s, espec_s; exceptions=ex_s1b)
        SC.attach_dispersion!(st_s, dspec_s)
        SC.evaluate_forces_into_f!(st_s, true); CUDA.synchronize()
        @test CP.list_c_size(st_s.cluster) == 8
        @test st_s.cluster.corrections === nothing
        @test st_s.cluster.ljk_act == CP.LJ_TABLE_SHARED
        @test st_s.cluster.dispersion == true
        @test st_s.cluster.has_zero_lj == true
        @test _zero_lj_j4_fraction(st_s.cluster) > 0.40
        spec_s = SC.baoab(st_s; gamma=fill(1.0f0, N), temperature=2.5f0, dt=0.002f0)
        SC.step_many!(st_s, spec_s, 0.002f0, 12; compute_energy=false)
        DE.synchronize_state!(st_s)
        @test all(isfinite, Array(st_s.fx))
        @test _zero_lj_j4_fraction(st_s.cluster) > 0.40
        st_s.engine !== nothing && DE._dispose!(st_s.engine)

        espec = ESX.ElectrostaticsSpec(coulomb_prefactor=138.935458, real_cutoff=rc, split=c_sp,
                                       window=ESX.C2ProlateWindow(4, ESX.generalized_prolate_shape_for_tolerance(5e-4, 3)),
                                       mesh=(32, 32, 32), influence=:c2_esp)

        st_w = SC.build_simulation(; N=N, box=Lbox, nonbonded=:lj, cutoff=Float32(rc), skin=0.20f0,
                                   cap=Int32(256), epsilon=0.636386f0, sigma=0.315061f0, mass=16.0f0,
                                   dt=0.002f0, precision=:f32, charges=q, spatial_reorder=false,
                                   neigh_interval=10_000, nonbonded_backend=:cluster, force_accumulation=:fixed64)
        copyto!(st_w.rx, Float32.(R[1, :])); copyto!(st_w.ry, Float32.(R[2, :])); copyto!(st_w.rz, Float32.(R[3, :]))
        copyto!(st_w.typeid, ty)
        st_w.sigma_pair = CuArray(Float32[0.315061 0.0; 0.0 0.0])
        st_w.epsilon_pair = CuArray(Float32[0.636386 0.0; 0.0 0.0])
        st_w.rcut_pair = CuArray(Float32[rc 0.0; 0.0 0.0])
        SC.set_nonbonded_backend!(st_w, :cluster; skin=0.20, prune_buffer=0.09, list_intervals=(10, 5))
        SC.attach_electrostatics!(st_w, espec; exceptions=ex)
        SC.evaluate_forces_into_f!(st_w, true); CUDA.synchronize()
        @test st_w.cluster.ljk_act == CP.LJ_UNIFORM
        @test st_w.cluster.has_zero_lj == true
        spec_w = SC.baoab(st_w; gamma=fill(1.0f0, N), temperature=2.5f0, dt=0.002f0)
        SC.step_many!(st_w, spec_w, 0.002f0, 12; compute_energy=false)
        DE.synchronize_state!(st_w)
        @test all(isfinite, Array(st_w.fx))
        st_w.engine !== nothing && DE._dispose!(st_w.engine)

        # 1c. Auto `seg_zlj=true` via `enqueue_build!` on LJPME (`DISP=true`) NaCl+water & protein-like,
        #     plus high-type-count `LJ_LB_SHARED` (`n_act=36`, plain truncated LJ)
        for (n_act, n_zero, with_corr, disp_arg, exp_ljk) in (
            (3,  1, false, dp32,    CP.LJ_TABLE_SHARED),
            (16, 2, true,  dp32,    CP.LJ_TABLE_SHARED),
            (36, 4, true,  nothing, CP.LJ_LB_SHARED),
        )
            tab, sig, eps, rcm, nt = _build_lb_table(n_act, n_zero, rc; T=Float32)
            # ~66% zero-LJ H atoms, ~34% active heavy atoms (matches water+ions / solvated protein)
            ty_m = Int32[ty[i] == Int32(2) ? Int32(n_act + 1 + (i % n_zero)) : Int32(1 + (i % n_act)) for i in 1:N]
            tyg_m = CuArray(ty_m)
            if with_corr
                ex_m, corr_m = CP.bond_exclusion_rows(Float32, N, [(3m - 2, 3m - 1) for m in 1:(N ÷ 3)], ex;
                                                      coulomb=true, typ=tyg_m)
            else
                ex_m, corr_m = exc_rows, nothing
            end
            eng_m = CP.ClusterPairEngine(Float32, N, Lbox;
                                         lj=(table=tab, ntypes=nt, sigma=sig, epsilon=eps, rcut=rcm),
                                         coulomb=cp32, dispersion=disp_arg, rmax=rc, skin=0.20,
                                         exceptions=ex_m, lj_excluded=with_corr, corrections=corr_m,
                                         force_accumulation=:fixed64, c_size=8)
            @test eng_m.ljk_act == exp_ljk
            @test eng_m.has_zero_lj == true
            CP.setup!(eng_m, Lbox)
            CP.enqueue_build!(eng_m, rx, ry, rz; typ=tyg_m)
            while CP.ensure_capacity!(eng_m.list)
                CP.enqueue_build!(eng_m, rx, ry, rz; typ=tyg_m)
            end
            CP._pack!(eng_m, rx, ry, rz, qg, tyg_m)
            CP.enqueue_prune!(eng_m, rx, ry, rz; mark=true)
            CUDA.synchronize()
            @test _zero_lj_j4_fraction(eng_m) > 0.40
        end
    end

    @testset "2. Warp-Uniform COUL_ONLY & i_lj_bits Parity Across LJK Modes, DISP & COUL=false" begin
        R, q, ex, bonded, Lbox = _liquid_coords(9, 0.39; seed=317)
        N = size(R, 2)
        rx = CuArray(Float32.(R[1, :])); ry = CuArray(Float32.(R[2, :])); rz = CuArray(Float32.(R[3, :]))
        qg = CuArray(Float32.(q))
        exc_rows = ESX._exception_rows(Float32, N, ex)

        # 2a. LJ_UNIFORM (plain + DISP, ~67% zero-LJ -> high COUL_ONLY fraction)
        tab_u = CP.lj_type_table([0.315 0.0; 0.0 0.0], [0.64 0.0; 0.0 0.0], [rc 0.0; 0.0 0.0]; T=Float32)
        ty_u = Int32[(i % 3 == 0) ? 1 : 2 for i in 1:N]; tyg_u = CuArray(ty_u)
        ex_u, corr_u = CP.bond_exclusion_rows(Float32, N, bonded, ex; coulomb=true, typ=tyg_u)
        for disp_arg in (nothing, dp32)
            eng = CP.ClusterPairEngine(Float32, N, Lbox; lj=(table=tab_u, ntypes=2), coulomb=cp32,
                                       dispersion=disp_arg, rmax=rc, skin=0.20, exceptions=ex_u,
                                       lj_excluded=true, corrections=corr_u, force_accumulation=:fixed64, c_size=8)
            res = _eval_seg_parity(eng, rx, ry, rz, qg, tyg_u, Lbox; check_det=(disp_arg === nothing))
            @test res.zlj_frac > 0.40
            @test res.fc_zero && res.det_exact
            @test res.dF_none < 2e-6 && res.dF_scal < 2e-6 && res.dE_scal < 2e-6 && res.dV_tr < 2e-5
        end

        # 2b. LJ_TABLE_SHARED (n_act = 16, plain + DISP, ~67% zero-LJ -> COUL_ONLY + i_lj_bits)
        tab16, sig16, eps16, rcm16, nt16 = _build_lb_table(16, 2, rc; T=Float32)
        ty16 = Int32[(i % 3 == 0) ? (1 + (i % 16)) : (17 + (i % 2)) for i in 1:N]; tyg16 = CuArray(ty16)
        lj_ex16 = [(bonded[m][1], bonded[m][2], 0.5) for m in 1:2:length(bonded)]
        ex16, corr16 = CP.bond_exclusion_rows(Float32, N, bonded, ex; coulomb=true, typ=tyg16, lj_exceptions=lj_ex16)
        for disp_arg in (nothing, dp32)
            eng = CP.ClusterPairEngine(Float32, N, Lbox;
                                       lj=(table=tab16, ntypes=nt16, sigma=sig16, epsilon=eps16, rcut=rcm16),
                                       coulomb=cp32, dispersion=disp_arg, rmax=rc, skin=0.20,
                                       exceptions=ex16, lj_excluded=true, corrections=corr16,
                                       force_accumulation=:fixed64, c_size=8)
            @test eng.ljk_act == CP.LJ_TABLE_SHARED
            res = _eval_seg_parity(eng, rx, ry, rz, qg, tyg16, Lbox; check_det=(disp_arg === nothing))
            @test res.zlj_frac > 0.40
            @test res.fc_zero && res.det_exact
            @test res.dF_none < 2e-6 && res.dF_scal < 2e-6 && res.dE_scal < 2e-6 && res.dV_tr < 2e-5
        end

        # 2c. LJ_LB_SHARED (n_act = 36 -> v3! COUL_ONLY path, plain + DISP)
        tab36, sig36, eps36, rcm36, nt36 = _build_lb_table(36, 4, rc; T=Float32)
        ty36 = Int32[(i % 3 == 0) ? (1 + (i % 36)) : (37 + (i % 4)) for i in 1:N]; tyg36 = CuArray(ty36)
        ex36, corr36 = CP.bond_exclusion_rows(Float32, N, bonded, ex; coulomb=true, typ=tyg36)
        for disp_arg in (nothing, dp32)
            eng = CP.ClusterPairEngine(Float32, N, Lbox;
                                       lj=(table=tab36, ntypes=nt36, sigma=sig36, epsilon=eps36, rcut=rcm36),
                                       coulomb=cp32, dispersion=disp_arg, rmax=rc, skin=0.20,
                                       exceptions=ex36, lj_excluded=true, corrections=corr36,
                                       force_accumulation=:fixed64, c_size=8)
            @test eng.ljk_act == CP.LJ_LB_SHARED
            res = _eval_seg_parity(eng, rx, ry, rz, qg, tyg36, Lbox)
            @test res.zlj_frac > 0.40
            @test res.fc_zero && res.dF_none < 2e-6 && res.dF_scal < 2e-6 && res.dE_scal < 2e-6 && res.dV_tr < 2e-5
        end

        # 2d. 100% zero-LJ particle assignment (every J4 takes !j_has_lj COUL_ONLY) + COUL=false mixed zero-LJ
        ty_az = fill(Int32(2), N); tyg_az = CuArray(ty_az)
        eng_az = CP.ClusterPairEngine(Float32, N, Lbox; lj=(table=tab_u, ntypes=2), coulomb=cp32,
                                      rmax=rc, skin=0.20, exceptions=exc_rows, force_accumulation=:fixed64, c_size=8)
        res_az = _eval_seg_parity(eng_az, rx, ry, rz, qg, tyg_az, Lbox; check_det=true)
        @test res_az.zlj_frac == 1.0
        @test res_az.fc_zero && res_az.det_exact && res_az.dF_none < 2e-6 && res_az.dF_scal < 2e-6 && res_az.dE_scal < 2e-6

        eng_nc = CP.ClusterPairEngine(Float32, N, Lbox; lj=(table=tab_u, ntypes=2), coulomb=nothing,
                                      rmax=rc, skin=0.20, force_accumulation=:fixed64, c_size=8)
        res_nc = _eval_seg_parity(eng_nc, rx, ry, rz, nothing, tyg_u, Lbox)
        @test res_nc.zlj_frac > 0.40
        @test res_nc.fc_zero && res_nc.dF_none < 2e-6 && res_nc.dF_scal < 2e-6 && res_nc.dE_scal < 2e-6 && res_nc.dV_tr < 2e-5

        # 2e. Compact _FastCoul / _FastDisp descriptors + non-pow2 interleaved ks parity
        c_nm = CP._fast_coul_arg(cp32)
        d_nm = CP._fast_disp_arg(dp32)
        @test c_nm isa CP._FastCoul && c_nm.pf == cp32.pf && c_nm.sx == cp32.sx
        @test d_nm isa CP._FastDisp && d_nm.pf == dp32.pf && d_nm.sx == dp32.sx
        # Large Angstrom cutoff (rc = 12.0, rc^2 = 144) stays exact in centered x ∈ [-1, 1]
        c_ang_sp = ESX.C2ProlateSplit(12.0, ESX.generalized_prolate_shape_for_tolerance(5e-4, 2))
        cp_ang = CP.coulomb_polynomial(c_ang_sp, 332.0637; T=Float32, cutoff=12.0)
        c_ang = CP._fast_coul_arg(cp_ang)
        @test c_ang isa CP._FastCoul && c_ang.pf == cp_ang.pf
        # Non-power-of-two interleaved ks ∈ (3, 5, 7) exact parity on BOTH 128-th LJ_TABLE_SHARED & 64-th LJ_UNIFORM
        eng_np = CP.ClusterPairEngine(Float32, N, Lbox; lj=(table=tab16, ntypes=nt16, sigma=sig16, epsilon=eps16, rcut=rcm16),
                                      coulomb=cp32, rmax=rc, skin=0.20, exceptions=ex16,
                                      lj_excluded=true, corrections=corr16, force_accumulation=:fixed64, c_size=8)
        _build_prune_seg!(eng_np, rx, ry, rz, qg, tyg16, Lbox; seg_zlj=true)
        Lnp = eng_np.list; fc_np = CP._slot_forces(eng_np)
        rp2_np = nextfloat(max(Float32(Float64(eng_np.rmax)^2), eng_np.lrc2u, eng_np.coul.rc2, eng_np.disp.rc2))
        fill!(fc_np.data, Int64(0))
        @cuda threads=2*CP.SUPER blocks=(2, Lnp.NSmax) maxregs=72 CP._cluster_pair_kernel_f32shift_fast!(
            fc_np, Lnp.posq, Lnp.ts, Lnp.s6, CP._wlist_sci(Lnp), Lnp.cjw, Lnp.m8w, Lnp.xidw, Lnp.masks, Lnp.counts,
            Lnp.geom, eng_np.ljp2_act, eng_np.s6t_act, eng_np.lj_uniform, eng_np.n_act, c_nm, eng_np.disp,
            Int32(0), rp2_np, Val(CP.LJ_TABLE_SHARED), Val(true), Val(false), Val(256))
        CUDA.synchronize()
        fref_np = Float64.(Array(fc_np.data))
        for ks_np in (1, 3, 5, 7)
            fill!(fc_np.data, Int64(0))
            @cuda threads=2*CP.SUPER blocks=(ks_np, Lnp.NSmax) maxregs=72 CP._cluster_pair_kernel_f32shift_fast!(
                fc_np, Lnp.posq, Lnp.ts, Lnp.s6, CP._wlist_sci(Lnp), Lnp.cjw, Lnp.m8w, Lnp.xidw, Lnp.masks, Lnp.counts,
                Lnp.geom, eng_np.ljp2_act, eng_np.s6t_act, eng_np.lj_uniform, eng_np.n_act, c_nm, eng_np.disp,
                Int32(0), rp2_np, Val(CP.LJ_TABLE_SHARED), Val(true), Val(false), Val(256))
            CUDA.synchronize()
            @test relF(Float64.(Array(fc_np.data)), fref_np) < 5e-7
        end
        eng_npu = CP.ClusterPairEngine(Float32, N, Lbox; lj=(table=tab_u, ntypes=2),
                                       coulomb=cp32, rmax=rc, skin=0.20, exceptions=ex_u,
                                       lj_excluded=true, corrections=corr_u, force_accumulation=:fixed64, c_size=8)
        _build_prune_seg!(eng_npu, rx, ry, rz, qg, tyg_u, Lbox; seg_zlj=false)
        Lnpu = eng_npu.list; fc_npu = CP._slot_forces(eng_npu)
        rp2_npu = nextfloat(max(Float32(Float64(eng_npu.rmax)^2), eng_npu.lrc2u, eng_npu.coul.rc2, eng_npu.disp.rc2))
        fill!(fc_npu.data, Int64(0))
        @cuda threads=CP.SUPER blocks=(2, Lnpu.NSmax) maxregs=64 CP._cluster_pair_kernel_f32shift_fast!(
            fc_npu, Lnpu.posq, Lnpu.ts, Lnpu.s6, CP._wlist_sci(Lnpu), Lnpu.cjw, Lnpu.m8w, Lnpu.xidw, Lnpu.masks, Lnpu.counts,
            Lnpu.geom, eng_npu.ljp2_act, eng_npu.s6t_act, eng_npu.lj_uniform, eng_npu.ntypes, c_nm, eng_npu.disp,
            Int32(0), rp2_npu, Val(CP.LJ_UNIFORM), Val(true), Val(false), Val(256))
        CUDA.synchronize()
        fref_npu = Float64.(Array(fc_npu.data))
        for ks_np in (3, 5, 7)
            fill!(fc_npu.data, Int64(0))
            @cuda threads=CP.SUPER blocks=(ks_np, Lnpu.NSmax) maxregs=64 CP._cluster_pair_kernel_f32shift_fast!(
                fc_npu, Lnpu.posq, Lnpu.ts, Lnpu.s6, CP._wlist_sci(Lnpu), Lnpu.cjw, Lnpu.m8w, Lnpu.xidw, Lnpu.masks, Lnpu.counts,
                Lnpu.geom, eng_npu.ljp2_act, eng_npu.s6t_act, eng_npu.lj_uniform, eng_npu.ntypes, c_nm, eng_npu.disp,
                Int32(0), rp2_npu, Val(CP.LJ_UNIFORM), Val(true), Val(false), Val(256))
            CUDA.synchronize()
            @test relF(Float64.(Array(fc_npu.data)), fref_npu) < 5e-7
        end
    end

    @testset "3. Lean Single-Branch _to_fixed64_checked Exact Semantics" begin
        function _checked_ref(f::Float32, scale::Float32)
            if !isfinite(f)
                return Int64(0), CP.CL_ERR_FIXED64_NONFINITE
            end
            s = f * scale
            if !(abs(s) <= CP.FIXED64_OVERFLOW_LIMIT)
                return (f >= 0.0f0 ? CP.FIXED64_CLAMP_I64 : -CP.FIXED64_CLAMP_I64), CP.CL_ERR_FIXED64_OVERFLOW
            end
            sc = clamp(s, -CP.FIXED64_CLAMP, CP.FIXED64_CLAMP)
            return Int64(round(Float64(sc))), Int32(0)
        end
        function _k_checked!(out, errs, inp, scale::Float32)
            i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
            i > length(inp) && return
            # Use a per-element count slice offset via temporary 1-element view pattern: test single value per launch
            @inbounds out[i] = CP._to_fixed64_checked(inp[i], scale, errs)
            return
        end

        test_vals = Float32[
            0.0f0, -0.0f0, nextfloat(0.0f0), prevfloat(0.0f0),
            Float32(0.5 * 2.0^-30), Float32(-0.5 * 2.0^-30),
            Float32(1.5 * 2.0^-30), Float32(-1.5 * 2.0^-30),
            Float32(2.5 * 2.0^-30), Float32(-2.5 * 2.0^-30),
            1.0f0, -1.0f0, 42.75f0, -12345.625f0,
            Float32(2.0^29), Float32(-2.0^29),
            Float32(2.0^30), Float32(-2.0^30),          # |s| == FIXED64_CLAMP
            nextfloat(Float32(2.0^30)), -nextfloat(Float32(2.0^30)),  # clamp-only zone (no overflow latch!)
            Float32(2.0^32), Float32(-2.0^32),          # |s| = 4.6e18 <= 9.0e18 (clamp-only, no overflow latch!)
            Float32(8.0f18 / 2.0^30), -Float32(8.0f18 / 2.0^30),      # clamp-only
            Float32(9.5f18 / 2.0^30), -Float32(9.5f18 / 2.0^30),      # overflow latch!
            Float32(1.0f30), -Float32(1.0f30),          # s overflows to +-Inf -> overflow latch!
            floatmax(Float32), -floatmax(Float32),      # finite f, s = +-Inf -> overflow latch!
            Inf32, -Inf32, NaN32, -NaN32,               # nonfinite latch!
        ]
        # Verify each edge value individually for exact return AND exact CL_ERR latch!
        d_in1 = CUDA.zeros(Float32, 1)
        d_out1 = CUDA.zeros(Int64, 1)
        d_cnt = CUDA.zeros(Int32, CP.CL_LEN)
        for sc in (CP.FIXED64_SCALE, ldexp(1.0f0, -30), ldexp(1.0f0, 60))
            for v in test_vals
                copyto!(d_in1, Float32[v])
                fill!(d_cnt, Int32(0))
                @cuda threads=1 blocks=1 _k_checked!(d_out1, d_cnt, d_in1, sc)
                CUDA.synchronize()
                got_v = Array(d_out1)[1]
                got_e = Array(d_cnt)[CP.CL_ERR]
                exp_v, exp_e = _checked_ref(v, sc)
                @test got_v == exp_v
                @test got_e == exp_e
            end
        end
        # Verify NONFINITE overrides OVERFLOW (while OVERFLOW does not overwrite existing error)
        copyto!(d_cnt, Int32[k == CP.CL_ERR ? CP.CL_ERR_FIXED64_OVERFLOW : 0 for k in 1:CP.CL_LEN])
        copyto!(d_in1, Float32[NaN32])
        @cuda threads=1 blocks=1 _k_checked!(d_out1, d_cnt, d_in1, CP.FIXED64_SCALE)
        CUDA.synchronize()
        @test Array(d_out1)[1] == Int64(0)
        @test Array(d_cnt)[CP.CL_ERR] == CP.CL_ERR_FIXED64_NONFINITE

        copyto!(d_cnt, Int32[k == CP.CL_ERR ? CP.CL_ERR_FIXED64_NONFINITE : 0 for k in 1:CP.CL_LEN])
        copyto!(d_in1, Float32[1.0f30])
        @cuda threads=1 blocks=1 _k_checked!(d_out1, d_cnt, d_in1, CP.FIXED64_SCALE)
        CUDA.synchronize()
        @test Array(d_out1)[1] == CP.FIXED64_CLAMP_I64
        @test Array(d_cnt)[CP.CL_ERR] == CP.CL_ERR_FIXED64_NONFINITE
    end

    @testset "4. Zero-Spill (0 B .local) PTX Check on Assign & F32 Pair Kernels" begin
        R, q, ex, _, Lbox = _liquid_coords(8, 0.42; seed=331)
        N = size(R, 2)
        rx = CuArray(Float32.(R[1, :])); ry = CuArray(Float32.(R[2, :])); rz = CuArray(Float32.(R[3, :]))
        qg = CuArray(Float32.(q))
        exc_rows = ESX._exception_rows(Float32, N, ex)
        mr = CP._f32shift_maxregs()

        tab_u = CP.lj_type_table([0.315 0.0; 0.0 0.0], [0.64 0.0; 0.0 0.0], [rc 0.0; 0.0 0.0]; T=Float32)
        ty_u = Int32[iszero(i % 3) ? 1 : 2 for i in 1:N]; tyg_u = CuArray(ty_u)
        eng_u = CP.ClusterPairEngine(Float32, N, Lbox; lj=(table=tab_u, ntypes=2), coulomb=cp32,
                                     rmax=rc, skin=0.20, exceptions=exc_rows, force_accumulation=:fixed64, c_size=8)
        _build_prune_seg!(eng_u, rx, ry, rz, qg, tyg_u, Lbox; seg_zlj=true)
        L0 = eng_u.list

        # Segregated and unsegregated `_cluster_assign_pack_bbox_order_kernel!` (Float32)
        for seg_v in (false, true)
            k_a32 = @cuda launch=false CP._cluster_assign_pack_bbox_order_kernel!(
                L0.perm, L0.slot_of, L0.occ, L0.xs, L0.ys, L0.zs, L0.posq, L0.qs, L0.ts, L0.ts8, L0.s6, L0.s12,
                L0.bcx, L0.bcy, L0.bcz, L0.bhx, L0.bhy, L0.bhz, L0.bcx_f, L0.bcy_f, L0.bcz_f,
                L0.sbcx, L0.sbcy, L0.sbcz, L0.sbhx, L0.sbhy, L0.sbhz, L0.bb_lo, L0.bb_hi, L0.order,
                L0.border, L0.sc_first, L0.sc_n, L0.counts, rx, ry, rz,
                qg, tyg_u, eng_u.s6t, eng_u.s12t, eng_u.typ_map, eng_u.has_lj_t, L0.perm, L0.geom,
                Val(true), Val(seg_v), Val(false), Val(false), Val(false), Val(true), Val(false), Val(false),
                Val(false), Val(true), Val(false))
            @test CUDA.memory(k_a32).local == 0
        end

        # `_cluster_pair_kernel_f32shift_fast!` & `_v3!` across LJ_UNIFORM and LJ_TABLE_SHARED (plain + DISP)
        tab16, sig16, eps16, rcm16, nt16 = _build_lb_table(16, 2, rc; T=Float32)
        ty16 = Int32[(i % 3 == 0) ? (1 + (i % 16)) : (17 + (i % 2)) for i in 1:N]; tyg16 = CuArray(ty16)
        for (lj_arg, ty_arg, exp_ljk) in (
            ((table=tab_u, ntypes=2), tyg_u, CP.LJ_UNIFORM),
            ((table=tab16, ntypes=nt16, sigma=sig16, epsilon=eps16, rcut=rcm16), tyg16, CP.LJ_TABLE_SHARED),
        )
            for disp_arg in (nothing, dp32)
                eng = CP.ClusterPairEngine(Float32, N, Lbox; lj=lj_arg, coulomb=cp32, dispersion=disp_arg,
                                           rmax=rc, skin=0.20, exceptions=exc_rows,
                                           lj_excluded=(disp_arg !== nothing), force_accumulation=:fixed64, c_size=8)
                _build_prune_seg!(eng, rx, ry, rz, qg, ty_arg, Lbox; seg_zlj=true)
                Le = eng.list
                rp2 = nextfloat(max(Float32(Float64(eng.rmax)^2), eng.lrc2u, eng.coul.rc2, eng.disp.rc2))
                n_arg = exp_ljk == CP.LJ_TABLE_SHARED ? eng.n_act : eng.ntypes
                mr_f = exp_ljk == CP.LJ_UNIFORM ? min(64, mr) : mr
                c_f = CP._fast_coul_arg(eng.coul)
                d_f = eng.dispersion ? CP._fast_disp_arg(eng.disp) : eng.disp
                kf = @cuda launch=false maxregs=mr_f CP._cluster_pair_kernel_f32shift_fast!(
                    CP._slot_forces(eng), Le.posq, Le.ts, Le.s6, CP._wlist_sci(Le), Le.cjw, Le.m8w, Le.xidw, Le.masks, Le.counts,
                    Le.geom, eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, c_f, d_f,
                    Int32(0), rp2, Val(exp_ljk), Val(eng.lj_excluded), Val(eng.dispersion), Val(256))
                @test CUDA.memory(kf).local == 0
                smem_lim = (exp_ljk == CP.LJ_UNIFORM) ? 1600 : (eng.dispersion ? 5300 : 5000)
                @test CUDA.memory(kf).shared <= smem_lim
                kf_raw = @cuda launch=false maxregs=mr_f CP._cluster_pair_kernel_f32shift_fast!(
                    CP._slot_forces(eng), Le.posq, Le.ts, Le.s6, CP._wlist_sci(Le), Le.cjw, Le.m8w, Le.xidw, Le.masks, Le.counts,
                    Le.geom, eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, eng.coul, eng.disp,
                    Int32(0), rp2, Val(exp_ljk), Val(eng.lj_excluded), Val(eng.dispersion), Val(256))
                @test CUDA.memory(kf_raw).local == 0
                kv = @cuda launch=false maxregs=mr CP._cluster_pair_kernel_f32shift_v3!(
                    CP._slot_forces(eng), eng.E_scalar, Le.posq, Le.ts, Le.s6, Le.s12,
                    CP._wlist_sci(Le), Le.cjw, Le.m8w, Le.xidw, Le.masks, Le.counts, Le.geom,
                    eng.ljp_act, eng.ljp2_act, eng.s6t_act, eng.lj_uniform, n_arg, eng.lrc2u, eng.irc6,
                    eng.coul, eng.disp, eng.ljsw, Int32(0), rp2, Val(exp_ljk), Val(eng.lj_excluded),
                    Val(true), Val(false), eng.vtrace, Val(false), Val(eng.dispersion), Val(eng.same_rc),
                    Val(:none), Val(256))
                @test CUDA.memory(kv).local == 0
            end
        end
    end
end

end # module P1E2DirectPairsGPUChecks
