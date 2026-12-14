module W3FastPruneGPUChecks
# Wave 3 Stream 2 FastPrune & Outer Build GPU Verification Suite:
# - Zero missed pairs vs O(N^2) brute-force and exact pairwise `_prune_only_kernel_fast!` across partial clusters
#   (N=507, N=13), empty trailing I_4/J_4 halves, diagonal self-clusters, sh_id==27 huge-box periodic wrap +
#   nslow>256 overflow fallback, kp=1/2/4 multi-block splits, high-degree exclusions (incl. excluded pairs with
#   r >= r_prune), LJPME dispersion, NPT box shrink/expand, Float32 & Float64.
# - Exact bit-for-bit CPU oracle outer-list (`scio`, `cjo`, exclusions) parity for V2 1-warp S2-sorted
#   `_search_sort_1pass_kernel!` and exact compaction parity for V2 `_compact_from_cjf_kernel!`
#   (empty, full-live, partial-live, >64 entries).
# - Zero PTX local-memory register spills (`0 B` spills) across all hot F32 prune/compact/search kernels.
using Test, CUDA, ParticleDynamics, Random, LinearAlgebra
const SC = ParticleDynamics.SimulationCore
const DE = ParticleDynamics.DeviceEngine
const CP = ParticleDynamics.ClusterPairs
const ES = ParticleDynamics.Electrostatics

CUDA.allowscalar(false)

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

function _count_ptx_local_spills(f, args)
    io = IOBuffer()
    tt = Tuple{map(typeof ∘ CUDA.cudaconvert, args)...}
    CUDA.code_ptx(io, f, tt; kernel=true)
    ptx = String(take!(io))
    return count(l -> occursin(".local", l) || occursin("ld.local", l) || occursin("st.local", l),
                 split(ptx, '\n'))
end

@testset verbose=true "Wave 3 FastPrune & Outer Build GPU Suite" begin
    try
        @testset "1. Zero-missed-pairs vs O(N^2) brute-force & exact pair prune (N=507 & N=13 partial/empty halves + kp=1,2,4)" begin
            for (tag, N_drop, n_lat) in (("N=507", 5, 8), ("N=13", 14, 3))
                rng = MersenneTwister(20261123 + N_drop)
                a = 0.52f0
                Lb = n_lat == 8 ? (n_lat * a, n_lat * a + 0.11f0, n_lat * a + 0.23f0) : (4.2f0, 4.3f0, 4.4f0)
                pts = Float32[]
                for ix in 0:n_lat-1, iy in 0:n_lat-1, iz in 0:n_lat-1
                    push!(pts, (ix + 0.5f0) * a - Lb[1] / 2 + 0.04f0 * randn(rng, Float32))
                    push!(pts, (iy + 0.5f0) * a - Lb[2] / 2 + 0.04f0 * randn(rng, Float32))
                    push!(pts, (iz + 0.5f0) * a - Lb[3] / 2 + 0.04f0 * randn(rng, Float32))
                end
                N = n_lat^3 - N_drop
                R = reshape(pts, 3, n_lat^3)[:, 1:N]
                rc = 1.0f0; skin = 0.22f0; pbuf = 0.09f0
                st = SC.build_simulation(; N=N, box=Lb, nonbonded=:lj, cutoff=rc, skin=skin, cap=Int32(256),
                                         epsilon=0.65f0, sigma=0.31f0, mass=18.0f0, dt=0.002f0,
                                         precision=:f32, spatial_reorder=false, force_accumulation=:fixed64)
                copyto!(st.rx, R[1, :]); copyto!(st.ry, R[2, :]); copyto!(st.rz, R[3, :])
                set_nonbonded_backend!(st, :cluster; skin=skin, prune_buffer=pbuf)
                SC.evaluate_forces_into_f!(st, false)
                tab1 = CP.lj_type_table(fill(0.31, 1, 1), fill(0.65, 1, 1), fill(Float64(rc), 1, 1); T=Float32)
                eng = CP.ClusterPairEngine(Float32, N, Lb; lj=(table=tab1, ntypes=1), rmax=rc, skin=skin,
                                           prune_buffer=pbuf, force_accumulation=:fixed64, c_size=8)
                CP.setup!(eng, Lb)
                L = eng.list

                CP.enqueue_build!(eng, st.rx, st.ry, st.rz)
                while CP.ensure_capacity!(L)
                    CP.enqueue_build!(eng, st.rx, st.ry, st.rz)
                end
                CP._pack!(eng, st.rx, st.ry, st.rz, st.charge, st.typeid)
                CUDA.synchronize()
                c_arr = Array(L.counts)
                NS = Int(c_arr[CP.CL_NS]); ne_outer = Int(c_arr[CP.CL_NE])

                # Compare exact pairwise `_prune_only_kernel_fast!`, AABB `enqueue_prune!`, and kp=1,2,4 on SAME outer list
                rp = Float64(rc + pbuf)
                m8o_ref = _exact_pair_prune_ref(eng, rp)

                CP.enqueue_prune!(eng, st.rx, st.ry, st.rz; mark=false)
                CUDA.synchronize()
                covered = _working_list_tile_coverage(eng)

                # Brute-force check: EVERY pair with r < rc + pbuf MUST be in working list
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

                # Multi-block kp=1,2,4 split invariance check on the SAME outer list (legacy 2-pass AABB prune kernel)
                th, bl = CP._launch1(L.nslot)
                off_arg = L.ranged_outer ? L.sc_off : L.scio
                len_arg = L.ranged_outer ? L.sc_len : L.scio
                vr = Val(L.ranged_outer); vt = Val(L.triclinic)
                m8o_kp1 = UInt8[]; cntc_kp1 = Int32[]
                for kp in (1, 2, 4)
                    kp_sh = Int32(trailing_zeros(kp))
                    @cuda threads=th blocks=bl CP._update_bbox_f32_kernel!(L.bb_lo, L.bb_hi, L.cntc, L.posq, Int32(CP.CLUSTER * L.NSmax), Int32(L.NSmax))
                    @cuda threads=4*CP.SUPER blocks=(L.NSmax, kp) CP._prune_aabb_f32_kernel!(L.m8o, L.cntc, L.posq, L.bb_lo, L.bb_hi,
                        off_arg, len_arg, L.cjf, L.m8f, L.xido, L.masks, L.counts, L.geom, Float32(rp), kp_sh, Val(false), vr, vt)
                    CUDA.synchronize()
                    if kp == 1
                        m8o_kp1 = Array(L.m8o)[1:2*ne_outer]
                        cntc_kp1 = Array(L.cntc)[1:NS]
                        tot_ref_tiles = max(1, sum(count_ones, m8o_ref))
                        missed_tiles = sum(k -> count_ones(m8o_ref[k] & ~m8o_kp1[k]), eachindex(m8o_ref))
                        extra_tiles  = sum(k -> count_ones(m8o_kp1[k] & ~m8o_ref[k]), eachindex(m8o_ref))
                        @test missed_tiles == 0
                        @test extra_tiles / tot_ref_tiles <= 1e-4
                    else
                        @test Array(L.m8o)[1:2*ne_outer] == m8o_kp1
                        @test Array(L.cntc)[1:NS] == cntc_kp1
                    end
                end
                # Restore working list via enqueue_prune! for subsequent force parity check
                CP.enqueue_prune!(eng, st.rx, st.ry, st.rz; mark=false)
                CUDA.synchronize()

                # Force/energy/virial parity vs unpruned outer list AND independent all-pairs GPU reference
                E_ref, F_ref, W_ref = _eval_direct_list(eng, st.rx, st.ry, st.rz, st.charge; outer=true)
                E_new, F_new, W_new = _eval_direct_list(eng, st.rx, st.ry, st.rz, st.charge; outer=false)
                E_ap, F_ap, W_ap = _eval_allpairs_lj_ref(R, Lb, rc, 0.65f0, 0.31f0; T=Float32)

                @test _relerr(F_new, F_ref) < 1e-6
                @test abs(E_new - E_ref) / max(abs(E_ref), 1.0) < 1e-6
                @test _relerr(W_new, W_ref) < 1e-6
                @test _relerr(F_new, F_ap) < 1e-5
                @test abs(E_new - E_ap) / max(abs(E_ap), 1.0) < 1e-5
                @test _relerr(W_new, W_ap) < 1e-5
            end
        end

        @testset "2. Uneven high-degree exclusions (incl. far r>=r_prune), LJPME, Float32/64 & CPU outer-list oracle ($T, disp=$use_disp)" for T in (Float32, Float64), use_disp in (false, true)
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
            rc = 0.90; rc_m = fill(T(rc), 3, 3)

            exc_tuples = Tuple{Int32,Int32,Float64,Float64}[]
            seen = Set{Tuple{Int32,Int32}}()
            add_exc!(ai, aj, sc, slj) = begin
                ai == aj && return
                p = ai < aj ? (Int32(ai), Int32(aj)) : (Int32(aj), Int32(ai))
                p in seen && return
                push!(seen, p); push!(exc_tuples, (p[1], p[2], sc, slj))
            end
            for hub in 1:16, off in 1:35
                j = 1 + ((hub + off * 7) % N)
                sc = (off % 3 == 0) ? 0.8333333 : ((off % 5 == 0) ? 0.5 : 0.0)
                slj = (off % 3 == 0) ? 0.5 : ((off % 4 == 0) ? 1.0 : 0.0)
                add_exc!(hub, j, sc, slj)
            end
            # Add explicit excluded pairs sitting in the outer shell [r_prune, r_list) so fast-path must keep tile by exclusion bit!
            far_exc_pairs = Tuple{Int32,Int32}[]
            for i in 1:200, j in (i+1):N
                dx = R[1, i] - R[1, j]; dx -= Lb[1] * round(dx / Lb[1])
                dy = R[2, i] - R[2, j]; dy -= Lb[2] * round(dy / Lb[2])
                dz = R[3, i] - R[3, j]; dz -= Lb[3] * round(dz / Lb[3])
                r = sqrt(dx*dx + dy*dy + dz*dz)
                if 1.01 < r < 1.08
                    add_exc!(i, j, 0.0, 0.0)
                    push!(far_exc_pairs, (Int32(i), Int32(j)))
                    break
                end
            end
            @test !isempty(far_exc_pairs)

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
            SC.evaluate_forces_into_f!(st, false)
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

            # Exact bit-for-bit outer-list & exclusion verification against independent CPU oracle
            # (tests V2 1-warp S2-sorted _search_sort_direct_kernel! + 2-pass edge exclusions)
            CP.enqueue_build!(eng, st.rx, st.ry, st.rz)
            while CP.ensure_capacity!(L)
                CP.enqueue_build!(eng, st.rx, st.ry, st.rz)
            end
            CP._pack!(eng, st.rx, st.ry, st.rz, st.charge, st.typeid)
            CUDA.synchronize()
            c_new = Array(L.counts); ns_new = Int(c_new[CP.CL_NS]); ne_new = Int(c_new[CP.CL_NE])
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

            # Prune and verify far outer-shell excluded pair survives in working list + exact force/energy/virial parity
            CP.enqueue_prune!(eng, st.rx, st.ry, st.rz; mark=false)
            CUDA.synchronize()
            covered_exc = _working_list_tile_coverage(eng)
            for p in far_exc_pairs
                @test p in covered_exc
            end

            E_ref, F_ref, W_ref = _eval_direct_list(eng, st.rx, st.ry, st.rz, st.charge; outer=true)
            E_new, F_new, W_new = _eval_direct_list(eng, st.rx, st.ry, st.rz, st.charge; outer=false)
            tol = T === Float64 ? 1e-12 : 1e-6
            @test _relerr(F_new, F_ref) < tol
            @test abs(E_new - E_ref) / max(abs(E_ref), 1.0) < tol
            @test _relerr(W_new, W_ref) < tol
            E_tot, F_tot, _ = _eval_fev(st)
            @test isfinite(E_tot) && all(isfinite, F_tot)
        end

        @testset "3. sh_id==27 periodic wrap, nslow>256 overflow fallback, and NPT box shrink/expand (Float32)" begin
            rng = MersenneTwister(99)
            N = 200; Lb = (50.0f0, 50.0f0, 50.0f0)
            R = zeros(Float32, 3, N); idx = 0
            for side in (-1, 1), ix in 0:1, iy in 0:4, iz in 0:9
                idx += 1
                R[1, idx] = Float32(side) * (24.8f0 - 0.42f0 * ix) + 0.02f0 * randn(rng, Float32)
                R[2, idx] = (iy - 2.0f0) * 0.42f0 + 0.02f0 * randn(rng, Float32)
                R[3, idx] = (iz - 4.5f0) * 0.42f0 + 0.02f0 * randn(rng, Float32)
            end
            st = SC.build_simulation(; N=N, box=Lb, nonbonded=:lj, cutoff=1.0f0, skin=0.2f0,
                                     cap=Int32(256), epsilon=0.5f0, sigma=0.3f0, mass=10.0f0,
                                     dt=0.001f0, precision=:f32, spatial_reorder=false, force_accumulation=:fixed64)
            copyto!(st.rx, R[1, :]); copyto!(st.ry, R[2, :]); copyto!(st.rz, R[3, :])
            set_nonbonded_backend!(st, :cluster; skin=0.2, prune_buffer=0.1)
            E_ref, F_ref, _ = _eval_allpairs_lj_ref(R, Lb, 1.0f0, 0.5f0, 0.3f0; T=Float32)
            E_new, F_new, _ = _eval_fev(st)
            @test _relerr(F_new, F_ref) < 1e-5
            @test abs(E_new - E_ref) / max(abs(E_ref), 1.0) < 1e-5

            # Dense huge-box 10x10x10 (N=1000) + direct _prune_aabb_f32_kernel! call to guarantee nslow > 256 overflow path!
            nb = 10; ab = 0.36f0; N_big = nb^3
            R_big = hcat([Float32.(((i, j, k) .- 4.5) .* ab) .+ 0.02f0 .* randn(rng, Float32, 3)
                          for i in 0:nb-1 for j in 0:nb-1 for k in 0:nb-1]...)
            st_big = SC.build_simulation(; N=N_big, box=Lb, nonbonded=:lj, cutoff=1.0f0, skin=0.3f0,
                                         cap=Int32(512), epsilon=0.5f0, sigma=0.3f0, mass=10.0f0,
                                         dt=0.001f0, precision=:f32, spatial_reorder=false, force_accumulation=:fixed64)
            copyto!(st_big.rx, R_big[1, :]); copyto!(st_big.ry, R_big[2, :]); copyto!(st_big.rz, R_big[3, :])
            set_nonbonded_backend!(st_big, :cluster; skin=0.3, prune_buffer=0.1)
            E_bref, F_bref, _ = _eval_allpairs_lj_ref(R_big, Lb, 1.0f0, 0.5f0, 0.3f0; T=Float32)
            E_bnew, F_bnew, _ = _eval_fev(st_big)
            @test _relerr(F_bnew, F_bref) < 1e-5
            @test abs(E_bnew - E_bref) / max(abs(E_bref), 1.0) < 1e-5

            # Also test direct _prune_aabb_f32_kernel! on huge box (bypasses _use_f32_shift_active 40*rlist guard!)
            Lb_huge = (60.0f0, 60.0f0, 60.0f0)
            tab_big = CP.lj_type_table(fill(0.3, 1, 1), fill(0.5, 1, 1), fill(1.0, 1, 1); T=Float32)
            eng_big8 = CP.ClusterPairEngine(Float32, N_big, Lb_huge; lj=(table=tab_big, ntypes=1),
                                            rmax=1.0f0, skin=0.3f0, prune_buffer=0.1f0,
                                            force_accumulation=:fixed64, c_size=8)
            CP.update_list!(eng_big8, st_big.rx, st_big.ry, st_big.rz, st_big.charge, st_big.typeid, Lb_huge)
            L_big = eng_big8.list
            th, bl = CP._launch1(L_big.nslot)
            @cuda threads=th blocks=bl CP._pack_posq_f32_kernel!(L_big.posq, L_big.bcx_f, L_big.bcy_f, L_big.bcz_f,
                L_big.perm, st_big.rx, st_big.ry, st_big.rz, st_big.charge, L_big.geom, Val(false))
            @cuda threads=th blocks=bl CP._update_bbox_f32_kernel!(L_big.bb_lo, L_big.bb_hi, L_big.cntc, L_big.posq,
                Int32(CP.CLUSTER * L_big.NSmax), Int32(L_big.NSmax))
            off_b = L_big.ranged_outer ? L_big.sc_off : L_big.scio
            len_b = L_big.ranged_outer ? L_big.sc_len : L_big.scio
            @cuda threads=4*CP.SUPER blocks=(L_big.NSmax, 1) CP._prune_aabb_f32_kernel!(L_big.m8o, L_big.cntc, L_big.posq,
                L_big.bb_lo, L_big.bb_hi, off_b, len_b, L_big.cjf, L_big.m8f, L_big.xido, L_big.masks, L_big.counts,
                L_big.geom, 1.1f0, Int32(0), Val(false), Val(L_big.ranged_outer), Val(L_big.triclinic))
            CUDA.synchronize()
            ne_big = Int(Array(L_big.counts)[CP.CL_NE])
            m8o_sh27 = Array(L_big.m8o)[1:2*ne_big]
            # Huge box > 40*rlist automatically routes enqueue_prune! through exact pairwise _prune_only_kernel_fast!
            CP.enqueue_prune!(eng_big8, st_big.rx, st_big.ry, st_big.rz; mark=false)
            CUDA.synchronize()
            m8o_sh27_ref = Array(L_big.m8o)[1:2*ne_big]
            @test sum(k -> count_ones(m8o_sh27_ref[k] & ~m8o_sh27[k]), eachindex(m8o_sh27_ref)) == 0
            @test sum(k -> count_ones(m8o_sh27[k] & ~m8o_sh27_ref[k]), eachindex(m8o_sh27_ref)) / max(1, sum(count_ones, m8o_sh27_ref)) <= 1e-3

            # NPT shrink (0.96x) & expand (1.05x)
            n = 8; a = 0.50f0; Lb2 = (n * a, n * a, n * a); N2 = n^3
            R2 = hcat([Float32.(((i, j, k) .+ 0.5) .* a .- n * a / 2) .+ 0.03f0 .* randn(rng, Float32, 3)
                       for i in 0:n-1 for j in 0:n-1 for k in 0:n-1]...)
            st2 = SC.build_simulation(; N=N2, box=Lb2, nonbonded=:lj, cutoff=1.0f0, skin=0.2f0,
                                      cap=Int32(256), epsilon=0.6f0, sigma=0.32f0, mass=14.0f0,
                                      dt=0.001f0, precision=:f32, spatial_reorder=false, force_accumulation=:fixed64)
            copyto!(st2.rx, R2[1, :]); copyto!(st2.ry, R2[2, :]); copyto!(st2.rz, R2[3, :])
            set_nonbonded_backend!(st2, :cluster; skin=0.2, prune_buffer=0.1, list_intervals=(10, 2))
            SC.evaluate_forces_into_f!(st2, false)
            for scale in (0.96f0, 1.05f0)
                set_box!(st2, Lb2 .* scale)
                copyto!(st2.rx, R2[1, :] .* scale); copyto!(st2.ry, R2[2, :] .* scale); copyto!(st2.rz, R2[3, :] .* scale)
                CP.request_build!(st2.cluster.list)
                En, Fn, _ = _eval_fev(st2)
                Er, Fr, _ = _eval_allpairs_lj_ref(R2 .* scale, Lb2 .* scale, 1.0f0, 0.6f0, 0.32f0; T=Float32)
                @test _relerr(Fn, Fr) < 1e-5
                @test abs(En - Er) / max(abs(Er), 1.0) < 1e-5
            end
        end

        @testset "4. V2 _compact_from_cjf_kernel! edge cases (empty, full-live, partial >64 with hasx)" begin
            # 4 super-clusters: S1 empty (0/10), S2 full-live (75/75), S3 partial (37/91), S4 tail-hit (1/65)
            NS = 4
            lens = [10, 75, 91, 65]
            scio_h = Int32[0, 10, 85, 176, 241]
            ne = Int(scio_h[end])
            cjf_h = UInt32[(UInt32(i) << 6) | UInt32(i % 3 == 0 ? 1 : 0) for i in 1:ne]
            xido_h = Int32[(cjf_h[i] & 1) != 0 ? Int32(100 + i) : Int32(0) for i in 1:ne]
            m8_h = zeros(UInt8, 2 * ne)
            # S2 full-live
            for e in 11:85; m8_h[2e - 1] = UInt8(0x55); m8_h[2e] = UInt8(0xaa); end
            # S3 partial
            for e in 86:176
                if (e % 5 != 0) && (e % 3 != 1)
                    m8_h[2e - 1] = UInt8(e & 0xff) | UInt8(1)
                end
            end
            # S4 single entry at very end (index 241)
            m8_h[2 * 241] = UInt8(0x80)

            counts_h = zeros(Int32, 16); counts_h[CP.CL_NS] = NS; counts_h[CP.CL_ERR] = 0
            cnt_d = CUDA.zeros(Int32, NS); scio_d = CuArray(scio_h); sciw_d = CUDA.zeros(Int32, NS + 1)
            cjf_d = CuArray(cjf_h); m8_d = CuArray(m8_h); xido_d = CuArray(xido_h)
            cjw_d = CUDA.zeros(UInt32, ne); m8w_d = CUDA.zeros(UInt8, 2 * ne); xidw_d = CUDA.zeros(Int32, ne)
            counts_d = CuArray(counts_h)

            @cuda threads=128 blocks=cld(NS, 4) CP._compact_from_cjf_kernel!(cnt_d, cjw_d, m8w_d, xidw_d, sciw_d,
                counts_d, cjf_d, m8_d, xido_d, scio_d, Val(false))
            @cuda threads=256 blocks=1 CP._scan_sciw_1block_kernel!(sciw_d, cnt_d, Int32(NS))
            @cuda threads=128 blocks=cld(NS, 4) CP._compact_from_cjf_kernel!(cnt_d, cjw_d, m8w_d, xidw_d, sciw_d,
                counts_d, cjf_d, m8_d, xido_d, scio_d, Val(true))
            CUDA.synchronize()

            sciw_out = Array(sciw_d); cjw_out = Array(cjw_d); m8w_out = Array(m8w_d); xidw_out = Array(xidw_d)
            # CPU reference
            ref_cjw = UInt32[]; ref_m8w = UInt8[]; ref_xidw = Int32[]; ref_sciw = Int32[0]
            for S in 1:NS
                for e in (scio_h[S] + 1):scio_h[S + 1]
                    b0 = m8_h[2e - 1]; b1 = m8_h[2e]
                    if b0 != 0 || b1 != 0
                        push!(ref_cjw, cjf_h[e]); push!(ref_m8w, b0); push!(ref_m8w, b1)
                        push!(ref_xidw, (cjf_h[e] & 1) != 0 ? xido_h[e] : Int32(0))
                    end
                end
                push!(ref_sciw, Int32(length(ref_cjw)))
            end
            nw = length(ref_cjw)
            @test sciw_out == ref_sciw
            @test cjw_out[1:nw] == ref_cjw
            @test m8w_out[1:2nw] == ref_m8w
            @test all(i -> ((ref_cjw[i] & 1) == 0) || (xidw_out[i] == ref_xidw[i]), 1:nw)
        end

        @testset "5. Zero PTX local-memory register spills across all hot F32 FastPrune kernels" begin
            N = 256; Lb = (4.0f0, 4.0f0, 4.0f0)
            L = CP.ClusterPairList(N, Lb, Float32)
            CP.setup!(L, Lb, 1.2f0, 64)
            rx = CUDA.rand(Float32, N) .* 4.0f0 .- 2.0f0
            ry = CUDA.rand(Float32, N) .* 4.0f0 .- 2.0f0
            rz = CUDA.rand(Float32, N) .* 4.0f0 .- 2.0f0
            CP.build!(L, rx, ry, rz)
            while CP.ensure_capacity!(L); CP.build!(L, rx, ry, rz); end
            bargs = (L.counts, L.sc_col, L.col_sc_off, L.ncx, L.ncy, L.mx, L.my,
                     L.bcx, L.bcy, L.bcz, L.bhx, L.bhy, L.bhz,
                     L.sbcx, L.sbcy, L.sbcz, L.sbhx, L.sbhy, L.sbhz)
            @test _count_ptx_local_spills(CP._update_bbox_f32_kernel!,
                (L.bb_lo, L.bb_hi, L.cntc, L.posq, Int32(CP.CLUSTER * L.NSmax), Int32(L.NSmax))) == 0
            @test _count_ptx_local_spills(CP._prune_aabb_f32_kernel!,
                (L.m8o, L.cntc, L.posq, L.bb_lo, L.bb_hi, L.sc_off, L.sc_len, L.cjf, L.m8f, L.xido, L.masks,
                 L.counts, L.geom, 1.0f0, Int32(0), Val(false), Val(true), Val(false))) == 0
            @test _count_ptx_local_spills(CP._prune_aabb_c4_kernel!,
                (L.m8o, L.cntc, L.posq, L.bb_lo, L.bb_hi, L.sc_off, L.sc_len, L.cjf, L.m8f, L.xido, L.masks16,
                 L.counts, L.geom, 1.0f0, Int32(0), Val(true), Val(false))) == 0
            @test _count_ptx_local_spills(CP._compact_from_cjf_kernel!,
                (L.cntc, L.cjw, L.m8w, L.xidw, L.sciw, L.counts, L.cjf, L.m8o, L.xido, L.scio, Val(true))) == 0
            @test _count_ptx_local_spills(CP._scan_sciw_1block_kernel!,
                (L.sciw, L.cntc, Int32(L.NSmax))) == 0
            @test _count_ptx_local_spills(CP._search_sort_1pass_kernel!,
                (L.cntc, L.sciw, L.cjw, bargs..., L.bb_lo, L.bb_hi, L.geom, 1.44f0, Int32(L.necap), Val(true))) == 0
        end
    finally
        CUDA.synchronize(); CUDA.device_synchronize()
        GC.gc(); GC.gc(); CUDA.reclaim(); CUDA.device_synchronize()
    end
end
end
