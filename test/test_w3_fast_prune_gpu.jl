module W3FastPruneGPUChecks
# Wave 3 Stream 2 FastPrune & Outer Build GPU Verification Suite:
# - Zero missed pairs vs O(N^2) brute-force and FAST_PRUNE=false across partial clusters (N=507, N=13),
#   empty trailing I_4/J_4 halves, diagonal self-clusters, sh_id==27 huge-box periodic wrap + nslow>256
#   overflow fallback, kp=1/2/4 multi-block splits, high-degree exclusions (incl. excluded pairs with
#   r >= r_prune), LJPME dispersion, NPT box shrink/expand, Float32 & Float64.
# - Exact bit-for-bit outer-list (`scio`, `cjo`) parity for V2 1-warp S2-sorted `_search_sort_1pass_kernel!`
#   and exact compaction parity for V2 `_compact_from_cjf_kernel!` (empty, full-live, partial-live, >64 entries).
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

function _working_list_tile_coverage(eng::CP.ClusterPairEngine)
    L = eng.list
    c = Array(L.counts)
    NS = Int(c[CP.CL_NS])
    sciw = Array(L.sciw)[1:NS+1]
    nw = sciw[end]
    cjw = Array(L.cjw)[1:nw]
    m8w = Array(L.m8w)[1:2nw]
    perm = Array(L.perm)
    covered = Set{Tuple{Int32,Int32}}()
    for S in 0:(NS-1)
        for e in (sciw[S+1]+1):sciw[S+2]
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
    old_cm = CP.CELL_MATRIX[]
    old_fb = CP.FAST_BUILD[]
    old_fp = CP.FAST_PRUNE[]
    old_fs = CP.FAST_SEARCH[]
    CP.CELL_MATRIX[] = false
    try
        @testset "1. Zero-missed-pairs vs O(N^2) brute-force & FAST_PRUNE=false (N=507 & N=13 partial/empty halves + kp=1,2,4)" begin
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
                eng = st.cluster; L = eng.list

                CP.FAST_BUILD[] = true; CP.FAST_PRUNE[] = true
                CP.enqueue_build!(eng, st.rx, st.ry, st.rz)
                CUDA.synchronize()
                c_arr = Array(L.counts)
                NS = Int(c_arr[CP.CL_NS]); ne_outer = Int(c_arr[CP.CL_NE])

                # Compare FAST_PRUNE=false, FAST_PRUNE=true, and kp=1,2,4 ALL on the IDENTICAL outer list
                CP.FAST_PRUNE[] = false
                CP._pack!(eng, st.rx, st.ry, st.rz, st.charge, st.typeid)
                CP.enqueue_prune!(eng, st.rx, st.ry, st.rz; mark=false)
                CUDA.synchronize()
                m8o_ref = Array(L.m8o)[1:2*ne_outer]

                CP.FAST_PRUNE[] = true
                CP._pack!(eng, st.rx, st.ry, st.rz, st.charge, st.typeid)
                CP.enqueue_prune!(eng, st.rx, st.ry, st.rz; mark=false)
                CUDA.synchronize()
                m8o_new = Array(L.m8o)[1:2*ne_outer]
                cntc_base = Array(L.cntc)[1:NS]
                covered = _working_list_tile_coverage(eng)

                # Brute-force check: EVERY pair with r < rc + pbuf MUST be in working list
                rp = Float64(rc + pbuf)
                missed_bf = 0
                for i in 1:(N-1), j in (i+1):N
                    dx = Float64(R[1, i]) - Float64(R[1, j]); dx -= Float64(Lb[1]) * round(dx / Float64(Lb[1]))
                    dy = Float64(R[2, i]) - Float64(R[2, j]); dy -= Float64(Lb[2]) * round(dy / Float64(Lb[2]))
                    dz = Float64(R[3, i]) - Float64(R[3, j]); dz -= Float64(Lb[3]) * round(dz / Float64(Lb[3]))
                    if dx*dx + dy*dy + dz*dz < (rp - 1e-5)^2
                        ((Int32(i), Int32(j)) in covered) || (missed_bf += 1)
                    end
                end
                tot_ref_tiles = max(1, sum(count_ones, m8o_ref))
                missed_tiles = sum(k -> count_ones(m8o_ref[k] & ~m8o_new[k]), eachindex(m8o_ref))
                extra_tiles  = sum(k -> count_ones(m8o_new[k] & ~m8o_ref[k]), eachindex(m8o_ref))
                @test missed_bf == 0
                @test missed_tiles == 0
                @test extra_tiles / tot_ref_tiles <= 1e-4

                # Multi-block kp=1,2,4 split invariance check on the SAME outer list
                th, bl = CP._launch1(L.nslot)
                for kp in (1, 2, 4)
                    kp_sh = Int32(trailing_zeros(kp))
                    @cuda threads=th blocks=bl CP._update_bbox_f32_kernel!(L.bb_lo, L.bb_hi, L.cntc, L.posq, Int32(CP.CLUSTER * L.NSmax), Int32(L.NSmax))
                    @cuda threads=4*CP.SUPER blocks=(L.NSmax, kp) CP._prune_aabb_f32_kernel!(L.m8o, L.cntc, L.posq, L.bb_lo, L.bb_hi,
                        L.scio, L.cjf, L.m8f, L.xido, L.masks, L.counts, L.geom, Float32(rp), kp_sh)
                    CUDA.synchronize()
                    @test Array(L.m8o)[1:2*ne_outer] == m8o_new
                    @test Array(L.cntc)[1:NS] == cntc_base
                end

                # Force/energy/virial parity via full evaluation
                CP.FAST_PRUNE[] = false
                CP._pack!(eng, st.rx, st.ry, st.rz, st.charge, st.typeid)
                CP.enqueue_prune!(eng, st.rx, st.ry, st.rz; mark=false)
                E_ref, F_ref, W_ref = _eval_fev(st)

                CP.FAST_PRUNE[] = true
                CP._pack!(eng, st.rx, st.ry, st.rz, st.charge, st.typeid)
                CP.enqueue_prune!(eng, st.rx, st.ry, st.rz; mark=false)
                E_new, F_new, W_new = _eval_fev(st)

                @test _relerr(F_new, F_ref) < 1e-6
                @test abs(E_new - E_ref) / max(abs(E_ref), 1.0) < 1e-6
                @test _relerr(W_new, W_ref) < 1e-6
            end
        end

        @testset "2. Uneven high-degree exclusions (incl. far r>=r_prune), LJPME, Float32/64 & exact FAST_BUILD parity ($T, disp=$use_disp)" for T in (Float32, Float64), use_disp in (false, true)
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
            for i in 1:200, j in (i+1):N
                dx = R[1, i] - R[1, j]; dx -= Lb[1] * round(dx / Lb[1])
                dy = R[2, i] - R[2, j]; dy -= Lb[2] * round(dy / Lb[2])
                dz = R[3, i] - R[3, j]; dz -= Lb[3] * round(dz / Lb[3])
                r = sqrt(dx*dx + dy*dy + dz*dz)
                if 1.01 < r < 1.08
                    add_exc!(i, j, 0.0, 0.0)
                    break
                end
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
            SC.evaluate_forces_into_f!(st, false)
            eng = st.cluster; L = eng.list

            # Exact bit-for-bit outer-list parity (tests V2 1-warp S2-sorted _search_sort_1pass_kernel!)
            CP.FAST_BUILD[] = true; CP.FAST_PRUNE[] = true
            CP.enqueue_build!(eng, st.rx, st.ry, st.rz)
            CUDA.synchronize()
            spad = CP._safe_pad(eng)

            CP.FAST_BUILD[] = false
            CUDA.@allowscalar (L.counts[CP.CL_NP] = 0; L.counts[CP.CL_NLJ] = 0; L.counts[CP.CL_UNSORTED] = 0)
            CP._build_search_excl_cjf!(L, st.rx, st.ry, st.rz, eng.exo, eng.exj, eng.exs, eng.exlj,
                                       eng.dispersion, eng.coulomb, spad)
            CUDA.synchronize()
            c_ref = Array(L.counts); ns_ref = Int(c_ref[CP.CL_NS]); ne_ref = Int(c_ref[CP.CL_NE])
            scio_ref = Array(L.scio)[1:ns_ref+1]; cjo_ref = Array(L.cjo)[1:ne_ref]

            CP.FAST_BUILD[] = true
            CUDA.@allowscalar (L.counts[CP.CL_NP] = 0; L.counts[CP.CL_NLJ] = 0; L.counts[CP.CL_UNSORTED] = 0)
            CP._build_search_excl_cjf!(L, st.rx, st.ry, st.rz, eng.exo, eng.exj, eng.exs, eng.exlj,
                                       eng.dispersion, eng.coulomb, spad)
            CUDA.synchronize()
            c_new = Array(L.counts); ns_new = Int(c_new[CP.CL_NS]); ne_new = Int(c_new[CP.CL_NE])
            @test ns_new == ns_ref
            @test ne_new == ne_ref
            @test Array(L.scio)[1:ns_new+1] == scio_ref
            @test Array(L.cjo)[1:ne_new] == cjo_ref
            @test c_new[CP.CL_NP] == c_ref[CP.CL_NP]
            @test c_new[CP.CL_NLJ] == c_ref[CP.CL_NLJ]

            # Full build+prune+forces parity
            CP.FAST_BUILD[] = false; CP.FAST_PRUNE[] = false
            CP.enqueue_build!(eng, st.rx, st.ry, st.rz)
            CP._pack!(eng, st.rx, st.ry, st.rz, st.charge, st.typeid)
            CP.enqueue_prune!(eng, st.rx, st.ry, st.rz; mark=false)
            E_ref, F_ref, W_ref = _eval_fev(st)

            CP.FAST_BUILD[] = true; CP.FAST_PRUNE[] = true
            CP.enqueue_build!(eng, st.rx, st.ry, st.rz)
            CP._pack!(eng, st.rx, st.ry, st.rz, st.charge, st.typeid)
            CP.enqueue_prune!(eng, st.rx, st.ry, st.rz; mark=false)
            E_new, F_new, W_new = _eval_fev(st)

            tol = T === Float64 ? 1e-12 : 1e-6
            @test _relerr(F_new, F_ref) < tol
            @test abs(E_new - E_ref) / max(abs(E_ref), 1.0) < tol
            @test _relerr(W_new, W_ref) < tol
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
            CP.FAST_BUILD[] = false; CP.FAST_PRUNE[] = false
            E_ref, F_ref, _ = _eval_fev(st)
            CP.FAST_BUILD[] = true; CP.FAST_PRUNE[] = true
            CP.request_build!(st.cluster.list)
            E_new, F_new, _ = _eval_fev(st)
            @test _relerr(F_new, F_ref) < 1e-6
            @test abs(E_new - E_ref) / max(abs(E_ref), 1.0) < 1e-6

            # Dense huge-box 10x10x10 (N=1000) + direct _prune_aabb_f32_kernel! call to guarantee nslow > 256 overflow path!
            nb = 10; ab = 0.36f0; N_big = nb^3
            R_big = hcat([Float32.(((i, j, k) .- 4.5) .* ab) .+ 0.02f0 .* randn(rng, Float32, 3)
                          for i in 0:nb-1 for j in 0:nb-1 for k in 0:nb-1]...)
            st_big = SC.build_simulation(; N=N_big, box=Lb, nonbonded=:lj, cutoff=1.0f0, skin=0.3f0,
                                         cap=Int32(512), epsilon=0.5f0, sigma=0.3f0, mass=10.0f0,
                                         dt=0.001f0, precision=:f32, spatial_reorder=false, force_accumulation=:fixed64)
            copyto!(st_big.rx, R_big[1, :]); copyto!(st_big.ry, R_big[2, :]); copyto!(st_big.rz, R_big[3, :])
            set_nonbonded_backend!(st_big, :cluster; skin=0.3, prune_buffer=0.1)
            CP.FAST_BUILD[] = false; CP.FAST_PRUNE[] = false
            E_bref, F_bref, _ = _eval_fev(st_big)
            CP.FAST_BUILD[] = true; CP.FAST_PRUNE[] = true
            CP.request_build!(st_big.cluster.list)
            E_bnew, F_bnew, _ = _eval_fev(st_big)
            @test _relerr(F_bnew, F_bref) < 1e-6
            @test abs(E_bnew - E_bref) / max(abs(E_bref), 1.0) < 1e-6

            # Also test direct _prune_aabb_f32_kernel! on huge box (bypasses _use_f32_shift_active 40*rlist guard!)
            L_big = st_big.cluster.list
            th, bl = CP._launch1(L_big.nslot)
            @cuda threads=th blocks=bl CP._pack_posq_f32_kernel!(L_big.posq, L_big.bcx_f, L_big.bcy_f, L_big.bcz_f,
                L_big.perm, st_big.rx, st_big.ry, st_big.rz, st_big.charge, L_big.geom, Val(false))
            @cuda threads=th blocks=bl CP._update_bbox_f32_kernel!(L_big.bb_lo, L_big.bb_hi, L_big.cntc, L_big.posq,
                Int32(CP.CLUSTER * L_big.NSmax), Int32(L_big.NSmax))
            @cuda threads=4*CP.SUPER blocks=(L_big.NSmax, 1) CP._prune_aabb_f32_kernel!(L_big.m8o, L_big.cntc, L_big.posq,
                L_big.bb_lo, L_big.bb_hi, L_big.scio, L_big.cjf, L_big.m8f, L_big.xido, L_big.masks, L_big.counts,
                L_big.geom, 1.1f0, Int32(0))
            CUDA.synchronize()
            ne_big = Int(Array(L_big.counts)[CP.CL_NE])
            m8o_sh27 = Array(L_big.m8o)[1:2*ne_big]
            CP.FAST_PRUNE[] = false
            CP.enqueue_prune!(st_big.cluster, st_big.rx, st_big.ry, st_big.rz; mark=false)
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
                CP.FAST_BUILD[] = false; CP.FAST_PRUNE[] = false
                CP.request_build!(st2.cluster.list)
                Er, Fr, _ = _eval_fev(st2)
                CP.FAST_BUILD[] = true; CP.FAST_PRUNE[] = true
                CP.request_build!(st2.cluster.list)
                En, Fn, _ = _eval_fev(st2)
                @test _relerr(Fn, Fr) < 1e-6
                @test abs(En - Er) / max(abs(Er), 1.0) < 1e-6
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
                (L.m8o, L.cntc, L.posq, L.bb_lo, L.bb_hi, L.scio, L.cjf, L.m8f, L.xido, L.masks,
                 L.counts, L.geom, 1.0f0, Int32(0))) == 0
            @test _count_ptx_local_spills(CP._compact_from_cjf_kernel!,
                (L.cntc, L.cjw, L.m8w, L.xidw, L.sciw, L.counts, L.cjf, L.m8o, L.xido, L.scio, Val(true))) == 0
            @test _count_ptx_local_spills(CP._scan_sciw_1block_kernel!,
                (L.sciw, L.cntc, Int32(L.NSmax))) == 0
            @test _count_ptx_local_spills(CP._search_sort_1pass_kernel!,
                (L.cntc, L.sciw, L.cjw, bargs..., L.bb_lo, L.bb_hi, L.geom, 1.44f0, Int32(L.necap), Val(true))) == 0
        end
    finally
        CP.CELL_MATRIX[] = old_cm
        CP.FAST_BUILD[] = old_fb
        CP.FAST_PRUNE[] = old_fp
        CP.FAST_SEARCH[] = old_fs
        CUDA.synchronize(); CUDA.device_synchronize()
        GC.gc(); GC.gc(); CUDA.reclaim(); CUDA.device_synchronize()
    end
end
end
