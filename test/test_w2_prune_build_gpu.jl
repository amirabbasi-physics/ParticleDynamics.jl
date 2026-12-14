module W2PruneBuildGPUChecks
# Wave 2 Fast AABB Prune & Outer List Rebuild verification suite:
# - Zero missed pairs vs O(N^2) brute-force and exact pairwise `_prune_only_kernel_fast!` reference
# - Exact CPU outer-list & exclusion oracle parity (Float32 & Float64) + unpruned outer-list force/energy/virial parity
# - Edge cases: non-multiple-of-8 N, partial halves, high-degree uneven exclusions,
#   sh_id==27 huge-box sentinel, small box, NPT box shrink/expand, capacity overflow recovery,
#   non-finite coordinates, LJPME dispersion, and fixed64 deterministic multi-step trajectories.
using Test, CUDA, ParticleDynamics, Random, LinearAlgebra
const SC = ParticleDynamics.SimulationCore
const DE = ParticleDynamics.DeviceEngine
const CP = ParticleDynamics.ClusterPairs
const ES = ParticleDynamics.Electrostatics

function _eval_fev(st)
    SC.invalidate_forces!(st)
    SC.evaluate_forces_into_f!(st, true)
    CUDA.synchronize()
    F = vcat(Float64.(Array(st.fx))', Float64.(Array(st.fy))', Float64.(Array(st.fz))')
    E = sum(Float64, Array(st.Epot))
    W = virial_tensor(st)
    return E, F, [W.xx, W.yy, W.zz, W.xy, W.xz, W.yz]
end

_relerr(a, b) = norm(a .- b) / max(norm(b), 1e-30)

function _eval_allpairs_lj_ref(R, Lb, rc, eps, sig; T=Float32)
    N = size(R, 2)
    st = SC.build_simulation(; N=N, box=T.(Lb), nonbonded=:lj, cutoff=T(rc), skin=T(0.2),
                             epsilon=T(eps), sigma=T(sig), mass=T(10.0), dt=T(0.001),
                             precision=(T === Float64 ? :f64 : :f32),
                             use_neighborlist=false, spatial_reorder=false)
    copyto!(st.rx, T.(R[1, :])); copyto!(st.ry, T.(R[2, :])); copyto!(st.rz, T.(R[3, :]))
    return _eval_fev(st)
end

function _exact_pair_prune_ref(eng::CP.ClusterPairEngine{T}, rp::Real) where {T}
    L = eng.list
    ne_outer = Int(Array(L.counts)[CP.CL_NE])
    k = CP._split_factor_prune(L.NSmax)
    off_arg = L.ranged_outer ? L.sc_off : L.scio
    len_arg = L.ranged_outer ? L.sc_len : L.scio
    @cuda threads=4*CP.SUPER blocks=L.NSmax * Int(k) CP._prune_only_kernel_fast!(
        L.m8o, L.xs, L.ys, L.zs, L.qs, off_arg, len_arg, L.cjf, L.m8f, L.xido, L.masks,
        L.counts, L.geom, T(rp)^2, k, Val(4), Val(k != Int32(1)), Val(L.ranged_outer), Val(L.triclinic))
    CUDA.synchronize()
    return Array(L.m8o)[1:2*ne_outer]
end

function _eval_direct_list(eng::CP.ClusterPairEngine{T}, rx, ry, rz, q; outer::Bool) where {T}
    L = eng.list
    N = length(rx)
    fx = CUDA.zeros(T, N); fy = CUDA.zeros(T, N); fz = CUDA.zeros(T, N)
    Ep = CUDA.zeros(T, N); V = CUDA.zeros(T, N, 6)
    if outer
        rp2 = nextfloat(max(T(Float64(eng.rmax)^2), eng.lrc2u, eng.coul.rc2, eng.disp.rc2))
        ljk_fb, ljp_fb, n_fb = CP._fallback_lj_args(eng)
        k = CP._split_factor(L.NSmax)
        scio_arg, cjf_arg, m8f_arg, xido_arg = L.scio, L.cjf, L.m8f, L.xido
        if L.ranged_outer
            NS = Int(Array(L.counts)[CP.CL_NS])
            off_h = Array(L.sc_off)[1:NS]; len_h = Array(L.sc_len)[1:NS]
            cjf_h = Array(L.cjf); m8f_h = Array(L.m8f); xido_h = Array(L.xido)
            scio_h = zeros(Int32, L.NSmax + 1)
            tot = Int32(0)
            for S in 1:NS; tot += len_h[S]; scio_h[S + 1] = tot; end
            for S in (NS + 1):L.NSmax; scio_h[S + 1] = tot; end
            cjf_o = Vector{UInt32}(undef, max(Int(tot), 1))
            m8f_o = Vector{UInt8}(undef, max(2 * Int(tot), 2))
            xido_o = Vector{Int32}(undef, max(Int(tot), 1))
            pos = 0
            for S in 1:NS
                e0 = Int(off_h[S]); n = Int(len_h[S])
                for t in 1:n
                    pos += 1
                    cjf_o[pos] = cjf_h[e0 + t]
                    m8f_o[2pos - 1] = m8f_h[2(e0 + t) - 1]
                    m8f_o[2pos]     = m8f_h[2(e0 + t)]
                    xido_o[pos]     = xido_h[e0 + t]
                end
            end
            scio_arg = CuArray(scio_h); cjf_arg = CuArray(cjf_o)
            m8f_arg = CuArray(m8f_o); xido_arg = CuArray(xido_o)
        end
        args = (CP._slot_forces(eng), eng.Ec, eng.Vc, L.xs, L.ys, L.zs, L.qs, L.ts, L.s6, L.s12,
                scio_arg, cjf_arg, m8f_arg, xido_arg, L.masks, L.counts, L.geom,
                ljp_fb, eng.lj_uniform, n_fb, eng.lrc2u, eng.irc6, eng.coul, eng.disp, eng.ljsw,
                k, L.m8o, rp2, Val(k != Int32(1)), Val(ljk_fb), Val(eng.lj_excluded), Val(eng.coulomb),
                Val(true), Val(eng.irc6 != zero(T)), Val(false), eng.vtrace, Val(false),
                Val(eng.dispersion), Val(eng.same_rc))
        @cuda threads=CP.SUPER blocks=(L.NSmax * Int(k)) CP._cluster_pair_kernel!(args...)
    else
        CP.enqueue_pairs!(eng, true, Val(false))
    end
    CP.enqueue_scatter!(eng, rx, ry, rz, q, fx, fy, fz, Ep, V, true)
    CUDA.synchronize()
    F = vcat(Float64.(Array(fx))', Float64.(Array(fy))', Float64.(Array(fz))')
    E = sum(Float64, Array(Ep))
    Vh = Array(V)
    W = [sum(Float64, @view Vh[:, d]) for d in 1:6]
    return E, F, W
end

function _cpu_outer_list_oracle(eng::CP.ClusterPairEngine{T}) where {T}
    L = eng.list
    c = Array(L.counts)
    NS = Int(c[CP.CL_NS])
    Lx, Ly, Lz = L.box
    hx, hy, hz = T(0.5) * Lx, T(0.5) * Ly, T(0.5) * Lz
    rl2 = T(L.rlist)^2
    if T === Float32
        nc = 8 * NS
        bblo = Array(L.bb_lo); bbhi = Array(L.bb_hi)
        bcx = T[bblo[2c - 1][1] for c in 1:nc]; bcy = T[bblo[2c - 1][2] for c in 1:nc]; bcz = T[bblo[2c - 1][3] for c in 1:nc]
        bhx = T[bblo[2c - 1][4] for c in 1:nc]; bhy = T[bblo[2c][1]     for c in 1:nc]; bhz = T[bblo[2c][2]     for c in 1:nc]
        sbcx = T[bbhi[2s - 1][1] for s in 1:NS]; sbcy = T[bbhi[2s - 1][2] for s in 1:NS]; sbcz = T[bbhi[2s - 1][3] for s in 1:NS]
        sbhx = T[bbhi[2s - 1][4] for s in 1:NS]; sbhy = T[bbhi[2s][1]     for s in 1:NS]; sbhz = T[bbhi[2s][2]     for s in 1:NS]
    else
        bcx, bcy, bcz = Array(L.bcx), Array(L.bcy), Array(L.bcz)
        bhx, bhy, bhz = Array(L.bhx), Array(L.bhy), Array(L.bhz)
        sbcx, sbcy, sbcz = Array(L.sbcx), Array(L.sbcy), Array(L.sbcz)
        sbhx, sbhy, sbhz = Array(L.sbhx), Array(L.sbhy), Array(L.sbhz)
    end
    sc_col = Array(L.sc_col); col_sc_off = Array(L.col_sc_off)
    ncx, ncy, mx, my = Int(L.ncx), Int(L.ncy), Int(L.mx), Int(L.my)
    nxr = min(2 * mx + 1, ncx); nyr = min(2 * my + 1, ncy)

    scio_ref = Vector{Int32}(undef, NS + 1)
    scio_ref[1] = Int32(0)
    cjo_ref = UInt32[]
    for S in 1:NS
        col = Int(sc_col[S])
        cx = col % ncx; cy = col ÷ ncx
        x0 = nxr == ncx ? 0 : cx - mx
        y0 = nyr == ncy ? 0 : cy - my
        s2s = Int[]
        for dy in 0:(nyr - 1), dx in 0:(nxr - 1)
            cc = mod(x0 + dx, ncx) + ncx * mod(y0 + dy, ncy) + 1
            for S2 in (Int(col_sc_off[cc]) + 1):Int(col_sc_off[cc + 1])
                CP._owns_sc_pair(Int32(S), Int32(S2)) || continue
                if CP._bbgap2_h(sbcx[S], sbcy[S], sbcz[S], sbhx[S], sbhy[S], sbhz[S],
                                sbcx[S2], sbcy[S2], sbcz[S2], sbhx[S2], sbhy[S2], sbhz[S2],
                                hx, hy, hz, Lx, Ly, Lz) < rl2
                    push!(s2s, S2)
                end
            end
        end
        sort!(s2s)
        ci0 = (S - 1) * 8
        for S2 in s2s, sub in 1:8
            cj = (S2 - 1) * 8 + sub
            isnan(bcx[cj]) && continue
            m = UInt32(0)
            for k in 0:7
                ci = ci0 + k + 1
                (!isnan(bcx[ci]) && (S2 != S || cj >= ci) &&
                 CP._bbgap2_h(bcx[ci], bcy[ci], bcz[ci], bhx[ci], bhy[ci], bhz[ci],
                              bcx[cj], bcy[cj], bcz[cj], bhx[cj], bhy[cj], bhz[cj],
                              hx, hy, hz, Lx, Ly, Lz) < rl2) && (m |= UInt32(1) << k)
            end
            m != UInt32(0) && push!(cjo_ref, (UInt32(cj - 1) << 9) | m)
        end
        scio_ref[S + 1] = Int32(length(cjo_ref))
    end
    exo = Array(eng.exo); exj = Array(eng.exj); exs = Array(eng.exs)
    haslj = eng.exlj !== nothing
    exlj = haslj ? Array(eng.exlj) : T[]
    slot_of = Array(L.slot_of)
    masks_ref = Dict{Int,Vector{UInt64}}()
    np_ref = 0; nlj_ref = 0
    for i in 1:length(slot_of)
        si = Int(slot_of[i]); ci = si >> 3; si_loc = si & 7
        for p in Int(exo[i]):(Int(exo[i + 1]) - 1)
            j = Int(exj[p])
            sj = Int(slot_of[j]); cj = sj >> 3; sj_loc = sj & 7
            CP._owns_slot_pair(Int32(si), Int32(sj)) || continue
            S = (ci >> 3) + 1; k = ci & 7
            lo = Int(scio_ref[S]) + 1; hi = Int(scio_ref[S + 1])
            found = 0
            for e in lo:hi
                ent = cjo_ref[e]
                if Int(ent >> 9) == cj && (((ent >> k) & UInt32(1)) != UInt32(0))
                    found = e; break
                end
            end
            s = exs[p]
            if found > 0
                cjo_ref[found] |= UInt32(1) << 8
                mv = get!(masks_ref, found) do; zeros(UInt64, 8); end
                mv[k + 1] |= UInt64(1) << (si_loc * 8 + sj_loc)
                (eng.coulomb && s != zero(T)) && (np_ref += 1)
                (haslj && exlj[p] != zero(T)) && (nlj_ref += 1)
            else
                (eng.coulomb && s != one(T)) && (np_ref += 1)
                (haslj && eng.dispersion && exlj[p] != one(T)) && (nlj_ref += 1)
            end
        end
    end
    return (scio=scio_ref, cjo=cjo_ref, masks=masks_ref, np=np_ref, nlj=nlj_ref)
end

# Collect the exact set of unordered canonical atom pairs (min(i,j), max(i,j)) covered by the
# working list (sciw, cjw, m8w), plus verify every excluded mask bit is present in a live tile.
function _working_list_tile_coverage(eng::CP.ClusterPairEngine)
    L = eng.list
    c = Array(L.counts)
    NS = Int(c[CP.CL_NS])
    if L.ranged_work
        scw_off = Array(L.scw_off)[1:NS]; scw_len = Array(L.scw_len)[1:NS]
        nw = Int(c[CP.CL_NW])
    else
        sciw = Array(L.sciw)[1:NS+1]
        scw_off = sciw[1:NS]; scw_len = sciw[2:NS+1] .- sciw[1:NS]
        nw = sciw[end]
    end
    cjw = Array(L.cjw)[1:nw]
    m8w = Array(L.m8w)[1:2nw]
    perm = Array(L.perm)
    covered = Set{Tuple{Int32,Int32}}()
    for S in 0:(NS-1)
        e0 = scw_off[S+1]; elen = scw_len[S+1]
        for e in (e0+1):(e0+elen)
            ent = cjw[e]
            cj = Int(ent >> 6)
            m0 = m8w[2 * e - 1]; m1 = m8w[2 * e]
            for h in 0:1
                mh = h == 0 ? m0 : m1
                mh == 0 && continue
                for k in 0:7
                    ((mh >> k) & 1) == 0 && continue
                    ci = S * 8 + k
                    for ti in 0:7
                        ai = perm[ci * 8 + ti + 1]
                        ai == 0 && continue
                        for tj4 in 0:3
                            tj = h * 4 + tj4
                            (cj == ci && tj <= ti) && continue
                            aj = perm[cj * 8 + tj + 1]
                            aj == 0 && continue
                            push!(covered, ai < aj ? (ai, aj) : (aj, ai))
                        end
                    end
                end
            end
        end
    end
    return covered
end

@testset verbose=true "Wave 2 FastPrune & FastBuild GPU Suite" begin
    try
        @testset "1. Zero-missed-pairs vs O(N^2) brute-force & exact pair prune (N=507, partial halves)" begin
            rng = MersenneTwister(20261123)
            # Build jittered lattice so minimum distance > 0.35 nm and N is not a multiple of 4/8/64
            n = 8; a = 0.52f0; Lb = (n * a, n * a + 0.11f0, n * a + 0.23f0)
            pts = Float32[]
            for ix in 0:n-1, iy in 0:n-1, iz in 0:n-1
                push!(pts, (ix + 0.5f0) * a - Lb[1]/2 + 0.04f0 * randn(rng, Float32))
                push!(pts, (iy + 0.5f0) * a - Lb[2]/2 + 0.04f0 * randn(rng, Float32))
                push!(pts, (iz + 0.5f0) * a - Lb[3]/2 + 0.04f0 * randn(rng, Float32))
            end
            # Drop 5 atoms so N = 507 (not multiple of 4/8/64)
            N = n^3 - 5
            R = reshape(pts, 3, n^3)[:, 1:N]
            rc = 1.0f0; skin = 0.22f0; pbuf = 0.09f0
            st = SC.build_simulation(; N=N, box=Lb, nonbonded=:lj, cutoff=rc, skin=skin, cap=Int32(256),
                                     epsilon=0.65f0, sigma=0.31f0, mass=18.0f0, dt=0.002f0,
                                     precision=:f32, spatial_reorder=false, force_accumulation=:fixed64)
            copyto!(st.rx, R[1, :]); copyto!(st.ry, R[2, :]); copyto!(st.rz, R[3, :])
            set_nonbonded_backend!(st, :cluster; skin=skin, prune_buffer=pbuf)
            SC.evaluate_forces_into_f!(st, false) # lazily constructs st.cluster (default C_4)
            tab1 = CP.lj_type_table(fill(0.31, 1, 1), fill(0.65, 1, 1), fill(Float64(rc), 1, 1); T=Float32)
            eng = CP.ClusterPairEngine(Float32, N, Lb; lj=(table=tab1, ntypes=1), rmax=rc, skin=skin,
                                       prune_buffer=pbuf, force_accumulation=:fixed64, c_size=8)
            CP.setup!(eng, Lb)

            # Build once, then compare exact pairwise `_prune_only_kernel_fast!` vs AABB `enqueue_prune!` on SAME outer list
            CP.enqueue_build!(eng, st.rx, st.ry, st.rz)
            while CP.ensure_capacity!(eng.list)
                CP.enqueue_build!(eng, st.rx, st.ry, st.rz)
            end
            CP._pack!(eng, st.rx, st.ry, st.rz, st.charge, st.typeid)
            CUDA.synchronize()
            ne_outer = Int(Array(eng.list.counts)[CP.CL_NE])

            rp = Float64(rc + pbuf)
            m8o_ref = _exact_pair_prune_ref(eng, rp)

            CP.enqueue_prune!(eng, st.rx, st.ry, st.rz; mark=false)
            CUDA.synchronize()
            m8o_new = Array(eng.list.m8o)[1:2*ne_outer]
            covered = _working_list_tile_coverage(eng)

            # Force/energy/virial parity vs unpruned outer list AND independent all-pairs GPU reference
            E_ref, F_ref, W_ref = _eval_direct_list(eng, st.rx, st.ry, st.rz, st.charge; outer=true)
            E_new, F_new, W_new = _eval_direct_list(eng, st.rx, st.ry, st.rz, st.charge; outer=false)
            E_ap, F_ap, W_ap = _eval_allpairs_lj_ref(R, Lb, rc, 0.65f0, 0.31f0; T=Float32)

            # Brute-force check: EVERY pair with r < rc + pbuf MUST be in `covered`
            missed_bf = 0
            for i in 1:(N-1), j in (i+1):N
                dx = Float64(R[1, i]) - Float64(R[1, j]); dx -= Float64(Lb[1]) * round(dx / Float64(Lb[1]))
                dy = Float64(R[2, i]) - Float64(R[2, j]); dy -= Float64(Lb[2]) * round(dy / Float64(Lb[2]))
                dz = Float64(R[3, i]) - Float64(R[3, j]); dz -= Float64(Lb[3]) * round(dz / Float64(Lb[3]))
                if dx*dx + dy*dy + dz*dz < (rp - 1e-5)^2
                    ((Int32(i), Int32(j)) in covered) || (missed_bf += 1)
                end
            end
            @test missed_bf == 0
            @test length(m8o_new) == length(m8o_ref)
            @test sum(k -> count_ones(m8o_ref[k] & ~m8o_new[k]), eachindex(m8o_ref)) == 0
            @test _relerr(F_new, F_ref) < 1e-6
            @test abs(E_new - E_ref) / max(abs(E_ref), 1.0) < 1e-6
            @test _relerr(W_new, W_ref) < 1e-6
            @test _relerr(F_new, F_ap) < 1e-5
            @test abs(E_new - E_ap) / max(abs(E_ap), 1.0) < 1e-5
            @test _relerr(W_new, W_ap) < 1e-5
        end

        @testset "2. Uneven high-degree exclusions, 1-4 scaling, and LJPME dispersion ($T, disp=$use_disp)" for T in (Float32, Float64), use_disp in (false, true)
            rng = MersenneTwister(77)
            n = 10; a = 0.42; Lb = (n * a, n * a, n * a)
            N = n^3
            R = hcat([collect(((i, j, k) .+ 0.5) .* a .- n * a / 2) .+ 0.03 .* randn(rng, 3)
                      for i in 0:n-1 for j in 0:n-1 for k in 0:n-1]...)
            q = [isodd(i) ? 0.4 : -0.4 for i in 1:N]
            q .-= sum(q) / N
            ty = Int32[1 + (i % 3) for i in 1:N]
            sig_m = T.([0.31 0.30 0.29; 0.30 0.28 0.27; 0.29 0.27 0.25])
            eps_m = T.([0.65 0.40 0.30; 0.40 0.25 0.15; 0.30 0.15 0.0])
            rc = 0.90
            rc_m = fill(T(rc), 3, 3)

            # Mix of high-degree hub atoms (deg ~ 35, exceeding 1 warp step!) and low-degree / zero-degree atoms,
            # plus long-range out-of-list exclusions (pair distance > rlist!).
            exc_tuples = Tuple{Int32,Int32,Float64,Float64}[]
            seen = Set{Tuple{Int32,Int32}}()
            add_exc!(a, b, sc, slj) = begin
                a == b && return
                p = a < b ? (Int32(a), Int32(b)) : (Int32(b), Int32(a))
                p in seen && return
                push!(seen, p)
                push!(exc_tuples, (p[1], p[2], sc, slj))
            end
            # Hub atoms 1..16 with 35 exclusions each (mix of excluded, scaled 1-4, and far out-of-list)
            for hub in 1:16
                for off in 1:35
                    j = 1 + ((hub + off * 7) % N)
                    sc = (off % 3 == 0) ? 0.8333333 : ((off % 5 == 0) ? 0.5 : 0.0)
                    slj = (off % 3 == 0) ? 0.5 : ((off % 4 == 0) ? 1.0 : 0.0)
                    add_exc!(hub, j, sc, slj)
                end
            end
            # Chain exclusions across remaining atoms
            for i in 100:3:(N-3)
                add_exc!(i, i + 1, 0.0, 0.0)
                add_exc!(i, i + 2, 0.5, 0.5)
            end

            st = SC.build_simulation(; N=N, box=T.(Lb), nonbonded=:lj, cutoff=T(rc), skin=T(0.20),
                                     cap=Int32(256), epsilon=T(0.65), sigma=T(0.31), mass=T(12.0),
                                     dt=T(0.001), precision=T === Float64 ? :f64 : :f32,
                                     charges=T.(q), spatial_reorder=false,
                                     force_accumulation=(T === Float32 ? :fixed64 : :float32))
            copyto!(st.rx, T.(R[1, :])); copyto!(st.ry, T.(R[2, :])); copyto!(st.rz, T.(R[3, :]))
            copyto!(st.typeid, ty)
            st.sigma_pair = CuArray(sig_m); st.epsilon_pair = CuArray(eps_m); st.rcut_pair = CuArray(rc_m)
            set_nonbonded_backend!(st, :cluster; skin=0.20, prune_buffer=0.09)
            spec = ES.ElectrostaticsSpec(coulomb_prefactor=138.935, real_cutoff=rc,
                                         split=ES.GaussianSplit(3.2), window=ES.BSplineWindow(5),
                                         mesh=(32, 32, 32), influence=:spme)
            attach_electrostatics!(st, spec; exceptions=exc_tuples)
            if use_disp
                dspec = ParticleDynamics.Workflow.dispersion_spec(
                    DispersionESP(real_cutoff=rc, tolerance=1e-3, mesh=(32, 32, 32), order=5), T)
                attach_dispersion!(st, dspec)
            end
            SC.evaluate_forces_into_f!(st, false) # lazily constructs st.cluster
            st_eng = st.cluster
            if T === Float32
                tab2 = CP.lj_type_table(sig_m, eps_m, rc_m; T=T)
                exc2 = (st_eng.exo, st_eng.exj, st_eng.exs, st_eng.exlj)
                eng = CP.ClusterPairEngine(T, N, T.(Lb); lj=(table=tab2, ntypes=3),
                                           coulomb=st_eng.coul, selfc=st_eng.selfc,
                                           dispersion=(use_disp ? st_eng.disp : nothing),
                                           dselfc=st_eng.dselfc, rmax=rc, skin=0.20, prune_buffer=0.09,
                                           exceptions=exc2, lj_excluded=st_eng.lj_excluded,
                                           corrections=st_eng.corrections,
                                           force_accumulation=:fixed64, typ=st.typeid, c_size=8)
                CP.setup!(eng, T.(Lb))
            else
                eng = st_eng
            end
            L = eng.list

            # 1. Exact CPU oracle outer-list & exclusion bit-for-bit verification
            CP.enqueue_build!(eng, st.rx, st.ry, st.rz)
            while CP.ensure_capacity!(L)
                CP.enqueue_build!(eng, st.rx, st.ry, st.rz)
            end
            CP._pack!(eng, st.rx, st.ry, st.rz, st.charge, st.typeid)
            CUDA.synchronize()
            c_new = Array(L.counts)
            ns_new = Int(c_new[CP.CL_NS]); ne_new = Int(c_new[CP.CL_NE])
            ref = _cpu_outer_list_oracle(eng)
            @test ne_new == length(ref.cjo)
            @test Int(c_new[CP.CL_NP]) == ref.np
            @test Int(c_new[CP.CL_NLJ]) == ref.nlj
            cjo_h = Array(L.cjo); xido_h = Array(L.xido); masks_h = Array(L.masks)
            if L.ranged_outer
                off_h = Array(L.sc_off)[1:ns_new]; len_h = Array(L.sc_len)[1:ns_new]
                for S in 1:ns_new
                    lo_r = Int(ref.scio[S]) + 1; hi_r = Int(ref.scio[S + 1])
                    @test Int(len_h[S]) == (hi_r - lo_r + 1)
                    lo_g = Int(off_h[S]) + 1; hi_g = Int(off_h[S]) + Int(len_h[S])
                    @test cjo_h[lo_g:hi_g] == ref.cjo[lo_r:hi_r]
                    for k in 0:(hi_r - lo_r)
                        e_ref = lo_r + k
                        if haskey(ref.masks, e_ref)
                            xid = Int(xido_h[lo_g + k])
                            @test xid > 0
                            @test masks_h[((xid - 1) * 8 + 1):(xid * 8)] == ref.masks[e_ref]
                        end
                    end
                end
            else
                @test Array(L.scio)[1:ns_new+1] == ref.scio
                @test cjo_h[1:ne_new] == ref.cjo
                for (e, mv_ref) in ref.masks
                    xid = Int(xido_h[e])
                    @test xid > 0
                    @test masks_h[((xid - 1) * 8 + 1):(xid * 8)] == mv_ref
                end
            end

            # 2. Full end-to-end build+prune+forces parity: pruned working list vs unpruned outer list
            CP.enqueue_prune!(eng, st.rx, st.ry, st.rz; mark=false)
            CUDA.synchronize()
            E_ref, F_ref, W_ref = _eval_direct_list(eng, st.rx, st.ry, st.rz, st.charge; outer=true)
            E_new, F_new, W_new = _eval_direct_list(eng, st.rx, st.ry, st.rz, st.charge; outer=false)
            tol = T === Float64 ? 1e-12 : 1e-6
            @test _relerr(F_new, F_ref) < tol
            @test abs(E_new - E_ref) / max(abs(E_ref), 1.0) < tol
            @test _relerr(W_new, W_ref) < tol
            E_tot, F_tot, _ = _eval_fev(st)
            @test isfinite(E_tot) && all(isfinite, F_tot)
        end

        @testset "3. Sparse/huge-box sh_id==27 sentinel & NPT box shrink/expand (Float32)" begin
            # Huge box L > 40 * rlist exercises periodic fallback
            rng = MersenneTwister(99)
            # Put atoms in 2 non-overlapping mini-lattices spanning periodic boundary x = ±25
            N = 200
            Lb = (50.0f0, 50.0f0, 50.0f0)
            R = zeros(Float32, 3, N)
            idx = 0
            for side in (-1, 1), ix in 0:1, iy in 0:4, iz in 0:9
                idx += 1
                R[1, idx] = Float32(side) * (24.8f0 - 0.42f0 * ix) + 0.02f0 * randn(rng, Float32)
                R[2, idx] = (iy - 2.0f0) * 0.42f0 + 0.02f0 * randn(rng, Float32)
                R[3, idx] = (iz - 4.5f0) * 0.42f0 + 0.02f0 * randn(rng, Float32)
            end
            st = SC.build_simulation(; N=N, box=Lb, nonbonded=:lj, cutoff=1.0f0, skin=0.2f0,
                                     cap=Int32(256), epsilon=0.5f0, sigma=0.3f0, mass=10.0f0,
                                     dt=0.001f0, precision=:f32, spatial_reorder=false,
                                     force_accumulation=:fixed64)
            copyto!(st.rx, R[1, :]); copyto!(st.ry, R[2, :]); copyto!(st.rz, R[3, :])
            set_nonbonded_backend!(st, :cluster; skin=0.2, prune_buffer=0.1)

            E_ref, F_ref, _ = _eval_allpairs_lj_ref(R, Lb, 1.0f0, 0.5f0, 0.3f0; T=Float32)
            E_new, F_new, _ = _eval_fev(st)
            @test _relerr(F_new, F_ref) < 1e-5
            @test abs(E_new - E_ref) / max(abs(E_ref), 1.0) < 1e-5

            # Huge box with dense 9x9x9 lattice (N=729)
            nb = 9; ab = 0.38f0; N_big = nb^3
            R_big = hcat([Float32.(((i, j, k) .- 4.0) .* ab) .+ 0.02f0 .* randn(rng, Float32, 3)
                          for i in 0:nb-1 for j in 0:nb-1 for k in 0:nb-1]...)
            st_big = SC.build_simulation(; N=N_big, box=Lb, nonbonded=:lj, cutoff=1.0f0, skin=0.2f0,
                                         cap=Int32(512), epsilon=0.5f0, sigma=0.3f0, mass=10.0f0,
                                         dt=0.001f0, precision=:f32, spatial_reorder=false,
                                         force_accumulation=:fixed64)
            copyto!(st_big.rx, R_big[1, :]); copyto!(st_big.ry, R_big[2, :]); copyto!(st_big.rz, R_big[3, :])
            set_nonbonded_backend!(st_big, :cluster; skin=0.2, prune_buffer=0.1)
            E_bref, F_bref, _ = _eval_allpairs_lj_ref(R_big, Lb, 1.0f0, 0.5f0, 0.3f0; T=Float32)
            E_bnew, F_bnew, _ = _eval_fev(st_big)
            @test _relerr(F_bnew, F_bref) < 1e-5
            @test abs(E_bnew - E_bref) / max(abs(E_bref), 1.0) < 1e-5

            # NPT box contraction (0.985x) + expansion (1.03x)
            n = 8; a = 0.50f0; Lb2 = (n * a, n * a, n * a); N2 = n^3
            R2 = hcat([Float32.(((i, j, k) .+ 0.5) .* a .- n * a / 2) .+ 0.03f0 .* randn(rng, Float32, 3)
                       for i in 0:n-1 for j in 0:n-1 for k in 0:n-1]...)
            st2 = SC.build_simulation(; N=N2, box=Lb2, nonbonded=:lj, cutoff=1.0f0, skin=0.2f0,
                                      cap=Int32(256), epsilon=0.6f0, sigma=0.32f0, mass=14.0f0,
                                      dt=0.001f0, precision=:f32, spatial_reorder=false,
                                      force_accumulation=:fixed64)
            copyto!(st2.rx, R2[1, :]); copyto!(st2.ry, R2[2, :]); copyto!(st2.rz, R2[3, :])
            set_nonbonded_backend!(st2, :cluster; skin=0.2, prune_buffer=0.1, list_intervals=(10, 2))
            SC.evaluate_forces_into_f!(st2, false) # lazily constructs st2.cluster
            for scale in (0.985f0, 1.03f0)
                set_box!(st2, Lb2 .* scale)
                copyto!(st2.rx, R2[1, :] .* scale)
                copyto!(st2.ry, R2[2, :] .* scale)
                copyto!(st2.rz, R2[3, :] .* scale)
                CP.request_build!(st2.cluster.list)
                En, Fn, _ = _eval_fev(st2)
                Er, Fr, _ = _eval_allpairs_lj_ref(R2 .* scale, Lb2 .* scale, 1.0f0, 0.6f0, 0.32f0; T=Float32)
                @test _relerr(Fn, Fr) < 1e-5
                @test abs(En - Er) / max(abs(Er), 1.0) < 1e-5
            end
        end

        @testset "4. Capacity overflow recovery & non-finite guard (Float32 & Float64)" begin
            for T in (Float32, Float64)
                rng = MersenneTwister(123)
                n = 8; a = T(1.12); Lb = (n * a, n * a, n * a); N = n^3
                R = hcat([T.(((i, j, k) .+ 0.5) .* a .- n * a / 2) .+ T(0.02) .* randn(rng, T, 3)
                          for i in 0:n-1 for j in 0:n-1 for k in 0:n-1]...)
                V = T(0.1) .* randn(rng, T, 3, N)
                mk() = begin
                    st = SC.build_simulation(; N=N, box=Lb, nonbonded=:lj, cutoff=T(2.5), skin=T(0.4),
                                             cap=Int32(160), epsilon=T(1), sigma=T(1), mass=T(1),
                                             dt=T(0.001), precision=T === Float64 ? :f64 : :f32,
                                             spatial_reorder=false,
                                             force_accumulation=(T === Float32 ? :fixed64 : :float32))
                    copyto!(st.rx, R[1, :]); copyto!(st.ry, R[2, :]); copyto!(st.rz, R[3, :])
                    copyto!(st.vx, V[1, :]); copyto!(st.vy, V[2, :]); copyto!(st.vz, V[3, :])
                    set_nonbonded_backend!(st, :cluster; prune_buffer=0.1, list_intervals=(8, 2))
                    st
                end
                A = mk(); B = mk()
                sa = SC.nve(A); sb = SC.nve(B)
                for _ in 1:5; SC.step!(A, sa, A.dt; compute_energy=false); SC.step!(B, sb, B.dt; compute_energy=false); end
                DE.tighten_cluster_capacity!(A)
                n0 = A.cluster.list.necap
                for _ in 1:25; SC.step!(A, sa, A.dt; compute_energy=false); SC.step!(B, sb, B.dt; compute_energy=false); end
                DE.synchronize_state!(A); DE.synchronize_state!(B)
                @test A.engine.recoveries >= 1 && A.cluster.list.necap > n0
                tol = T === Float64 ? 1e-11 : 1e-5
                @test _relerr(Array(A.rx), Array(B.rx)) <= tol
                @test _relerr(Array(A.fx), Array(B.fx)) <= tol

                # Non-finite coordinates must latch CL_ERR_NONFINITE and throw ArgumentError
                CUDA.@allowscalar A.rx[13] = T(NaN)
                for _ in 1:2; SC.step!(A, sa, A.dt; compute_energy=false); end
                @test_throws ArgumentError DE.synchronize_state!(A)
                CUDA.synchronize(); CUDA.device_synchronize()
                A.engine = nothing; B.engine = nothing
                GC.gc(); GC.gc(); CUDA.device_synchronize()
                A = nothing; B = nothing
                GC.gc(); GC.gc(); CUDA.reclaim(); CUDA.device_synchronize()
            end
        end
    finally
        CUDA.synchronize(); CUDA.device_synchronize()
        GC.gc(); GC.gc(); CUDA.reclaim(); CUDA.device_synchronize()
    end
end
end
