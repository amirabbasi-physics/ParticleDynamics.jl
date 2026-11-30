# Direct-kernel GPU smoke driver for NVIDIA `compute-sanitizer`
# `--tool synccheck` and `--tool racecheck` (invokes device kernels directly
# outside CUDA Graph conditional nodes to avoid compute-sanitizer's conditional
# child-graph shadow-state tracking bug while thoroughly validating every
# shared-memory / warp-shuffle / barrier kernel in ParticleDynamics).

using Random
using StaticArrays
using CUDA
using ParticleDynamics
using ParticleDynamics: SimulationCore, Definitions, BondedForces,
                        ClusterPairs, Electrostatics, RigidWaterConstraints,
                        ConstraintClusters, Workflow

CUDA.allowscalar(false)

const SC = SimulationCore
const BF = BondedForces
const CP = ClusterPairs
const ES = Electrostatics
const RWC = RigidWaterConstraints
const CC = ConstraintClusters

function run_direct_kernel_smoke()
    println("[1/7] Multi-iteration DeviceScan & 1-block warp scans (non-multiple-of-32 + 3+ iters)")
    flush(stdout)
    begin
        for n in (1, 31, 33, 37, 255, 700)
            sc = CP.DeviceScan(n)
            CP.scan!(sc, CUDA.ones(Int32, n))
        end
        sciw = CUDA.zeros(Int32, 2501); cntc = CUDA.ones(Int32, 2500)
        @cuda threads=256 blocks=1 CP._scan_sciw_1block_kernel!(sciw, cntc, Int32(2500))
        scio = CUDA.zeros(Int32, 2501); counts = CUDA.zeros(Int32, CP.CL_LEN)
        copyto!(view(counts, CP.CL_NS:CP.CL_NS), Int32[2500])
        @cuda threads=256 blocks=1 CP._scan_scio_1block_kernel!(scio, cntc, counts, Int32(2500), Int32(100000))
        # Multi-iteration _cols_to_super_1block_kernel! (ncol=600 -> 3 loop iterations!)
        ncol = 600; nzb = 2
        bin_incl = CuArray(Int32.(collect(1:(ncol * nzb)) .* 2))
        colstart = CUDA.zeros(Int32, ncol); cnt = CUDA.zeros(Int32, ncol); nsc = CUDA.zeros(Int32, ncol)
        col_sc_off = CUDA.zeros(Int32, ncol + 1)
        sc_first = CUDA.zeros(Int32, 2 * ncol); sc_n = CUDA.zeros(Int32, 2 * ncol); sc_col = CUDA.zeros(Int32, 2 * ncol)
        @cuda threads=256 blocks=1 CP._cols_to_super_1block_kernel!(
            colstart, cnt, nsc, col_sc_off, sc_first, sc_n, sc_col, counts, bin_incl, Int32(ncol), Int32(nzb))
        CUDA.synchronize()
    end

    println("[2/7] PBC wrap + 2D & 3D ELL neighbor build + pair forces")
    flush(stdout)
    begin
        rx = CuArray(Float32[-12.3, 0.5, 19.7, 5.0])
        ry = CuArray(Float32[11.2, -7.8, 0.0, -5.0])
        rz = CuArray(Float32[8.4, -9.1, 3.3, 4.0])
        Definitions.wrap_pbc2!(rx, ry, (10.0f0, 10.0f0))
        Definitions.wrap_pbc3!(rx, ry, rz, (10.0f0, 10.0f0, 8.0f0))

        st2 = build_simulation(; N=64, box=(12.0f0, 12.0f0), cutoff=2.4f0, skin=0.35f0,
                               cap=Int32(64), temperature=0.8f0, dt=0.002f0, precision=:f32)
        hx2 = Float32[-6.0 + (ix + 0.5) * 1.5 for iy in 0:7 for ix in 0:7]
        hy2 = Float32[-6.0 + (iy + 0.5) * 1.5 for iy in 0:7 for ix in 0:7]
        copyto!(st2.rx, hx2); copyto!(st2.ry, hy2)
        SC.evaluate_configuration!(st2, SC.EvaluationRequest(energy=true, virial=true))
        CUDA.synchronize()
    end

    println("[3/7] ClusterPairs direct build + prune + F32/F64 pair kernels + Fixed64 scatter")
    flush(stdout)
    begin
        for T in (Float32, Float64)
            N = 256; n = ceil(Int, cbrt(N)); L = T(1.45 * n)
            st = build_simulation(; N, box=(L, L, L), cutoff=T(2.4), skin=T(0.35), cap=Int32(128),
                                  epsilon=T(1.0), sigma=T(1.0), temperature=T(0.8), dt=T(0.002),
                                  precision=(T === Float32 ? :f32 : :f64),
                                  nonbonded_backend=:cluster, force_accumulation=:fixed64,
                                  vdw_modifier=:force_switch, vdw_switch_distance=T(2.0))
            copyto!(st.rx, T[-0.5 * L + ((k - 1) % n + 0.5) * (L / n) for k in 1:N])
            copyto!(st.ry, T[-0.5 * L + (((k - 1) ÷ n) % n + 0.5) * (L / n) for k in 1:N])
            copyto!(st.rz, T[-0.5 * L + ((k - 1) ÷ (n * n) + 0.5) * (L / n) for k in 1:N])
            SC.evaluate_configuration!(st, SC.EvaluationRequest(energy=true, virial=true))
            CUDA.synchronize()
        end
    end

    println("[4/7] Typed bonded families (direct & grouped kernels: bond, angle, dihedral, improper)")
    flush(stdout)
    begin
        N = 64; n = 4; L = 8.0f0; box = (L, L, L)
        pos = Matrix{Float32}(undef, N, 3)
        k = 0
        for iz in 0:3, iy in 0:3, ix in 0:3
            k += 1
            pos[k, 1] = -0.5f0 * L + (ix + 0.5f0) * (L / 4)
            pos[k, 2] = -0.5f0 * L + (iy + 0.5f0) * (L / 4)
            pos[k, 3] = -0.5f0 * L + (iz + 0.5f0) * (L / 4)
        end
        for c in 0:7
            i0 = 4c + 1
            pos[i0 + 1, 2] += 0.35f0; pos[i0 + 2, 3] += 0.35f0
            pos[i0 + 3, 2] -= 0.30f0; pos[i0 + 3, 3] -= 0.25f0
        end
        rx = CuArray(pos[:, 1]); ry = CuArray(pos[:, 2]); rz = CuArray(pos[:, 3])
        fx = CUDA.zeros(Float32, N); fy = CUDA.zeros(Float32, N); fz = CUDA.zeros(Float32, N)
        E = CUDA.zeros(Float32, N); V = CUDA.zeros(Float32, N, 6)
        b_pairs = Tuple{Int,Int}[]; a_triples = NTuple{3,Int}[]; d_quads = NTuple{4,Int}[]
        for c in 0:7
            i0 = 4c + 1
            push!(b_pairs, (i0, i0 + 1), (i0 + 1, i0 + 2), (i0 + 2, i0 + 3))
            push!(a_triples, (i0, i0 + 1, i0 + 2), (i0 + 1, i0 + 2, i0 + 3))
            push!(d_quads, (i0, i0 + 1, i0 + 2, i0 + 3))
        end
        fb = BF.BondedFamily(BF.HarmonicBondKind(),
            BF.build_interaction_table(N, b_pairs, fill(1, length(b_pairs))),
            (CuArray(Float32[40.0]), CuArray(Float32[1.45])), Float32, 3; name=:hb)
        fa = BF.BondedFamily(BF.HarmonicAngleKind(),
            BF.build_interaction_table(N, a_triples, fill(1, length(a_triples))),
            (CuArray(Float32[15.0]), CuArray(Float32[2.0])), Float32, 3; name=:ha)
        fd = BF.BondedFamily(BF.RyckaertBellemansKind(),
            BF.build_interaction_table(N, d_quads, fill(1, length(d_quads))),
            ntuple(j -> CuArray(Float32[j == 1 ? 1.0 : 0.2]), 6), Float32, 3; name=:rb)
        fi = BF.BondedFamily(BF.HarmonicImproperKind(),
            BF.build_interaction_table(N, d_quads, fill(1, length(d_quads))),
            (CuArray(Float32[10.0]), CuArray(Float32[0.1])), Float32, 3; name=:hi)
        terms = BF.BondedTerms((fb, fa, fd, fi), 3)
        for direct in (false, true), ev in (false, true, :energy)
            BF.evaluate_bonded!(terms, rx, ry, rz, box, fx, fy, fz, E, V, ev; direct=direct)
        end
        CUDA.synchronize()
    end

    println("[5/7] Rigid water SETTLE (:df64 & :f64) + RATTLE + General Constraint Clusters (SMEM)")
    flush(stdout)
    begin
        # Rigid water direct kernels
        oh = 0.1; hh = 0.163298; n = 4; L = 2.2
        Nw = 3 * n^3; pos_w = Matrix{Float32}(undef, Nw, 3); masses_w = Vector{Float32}(undef, Nw)
        triples = NTuple{3,Int}[]; a = L / n; half_hh = 0.5 * hh; h_dy = sqrt(oh^2 - half_hh^2); idx = 0
        for iz in 0:(n - 1), iy in 0:(n - 1), ix in 0:(n - 1)
            ox = -0.5 * L + (ix + 0.5) * a; oy = -0.5 * L + (iy + 0.5) * a; oz = -0.5 * L + (iz + 0.5) * a
            o_i = idx + 1; h1_i = idx + 2; h2_i = idx + 3
            pos_w[o_i, :] = Float32[ox, oy, oz]; masses_w[o_i] = 15.9994f0
            pos_w[h1_i, :] = Float32[ox + half_hh, oy + h_dy, oz]; masses_w[h1_i] = 1.008f0
            pos_w[h2_i, :] = Float32[ox - half_hh, oy + h_dy, oz]; masses_w[h2_i] = 1.008f0
            push!(triples, (o_i, h1_i, h2_i)); idx += 3
        end
        rx = CuArray(pos_w[:, 1]); ry = CuArray(pos_w[:, 2]); rz = CuArray(pos_w[:, 3])
        vx = CUDA.randn(Float32, Nw) .* 0.1f0; vy = CUDA.randn(Float32, Nw) .* 0.1f0; vz = CUDA.randn(Float32, Nw) .* 0.1f0
        boxw = (Float32(L), Float32(L), Float32(L))
        for smode in (:df64, :f64)
            ws = RWC.WaterWorkspace(Float32, triples, masses_w; oh=oh, hh=hh, settle_mode=smode)
            RWC.save_reference!(ws, rx, ry, rz)
            rx .+= 0.001f0 .* vx; ry .+= 0.001f0 .* vy; rz .+= 0.001f0 .* vz
            RWC.constrain_positions!(ws, rx, ry, rz, vx, vy, vz, boxw, 0.001f0)
            RWC.constrain_velocities!(ws, rx, ry, rz, vx, vy, vz, boxw)
            CUDA.synchronize()
        end

        # General constraint clusters SMEM SHAKE/RATTLE
        box_c = (4.8f0, 4.8f0, 4.8f0)
        pos_c = SVector{3,Float64}[]; masses_c = Float64[]; cons = Tuple{Int,Int,Float64}[]
        for m in 0:7
            cx = -1.8 + (m % 4) * 1.2; cy = -0.8 + (m ÷ 4) * 1.6
            iC = length(pos_c) + 1; push!(pos_c, SVector(cx, cy, 0.0)); push!(masses_c, 12.0)
            for (dx, dy, dz) in ((0.109, 0.0, 0.0), (-0.036, 0.103, 0.0), (-0.036, -0.051, 0.089))
                iH = length(pos_c) + 1; push!(pos_c, SVector(cx + dx, cy + dy, dz)); push!(masses_c, 1.008)
                push!(cons, (iC, iH, sqrt(dx^2 + dy^2 + dz^2)))
            end
        end
        Nc = length(pos_c)
        rxc = CuArray(Float32[p[1] for p in pos_c]); ryc = CuArray(Float32[p[2] for p in pos_c]); rzc = CuArray(Float32[p[3] for p in pos_c])
        vxc = CUDA.randn(Float32, Nc) .* 0.1f0; vyc = CUDA.randn(Float32, Nc) .* 0.1f0; vzc = CUDA.randn(Float32, Nc) .* 0.1f0
        wsc = CC.ConstraintClusterWorkspace(Float32, cons, Float32.(masses_c); tolerance=1e-6, maxiter=80)
        CC.save_reference!(wsc, rxc, ryc, rzc)
        rxc .+= 0.001f0 .* vxc; ryc .+= 0.001f0 .* vyc; rzc .+= 0.001f0 .* vzc
        CC.constrain_positions!(wsc, rxc, ryc, rzc, vxc, vyc, vzc, box_c, 0.001f0)
        CC.constrain_velocities!(wsc, rxc, ryc, rzc, vxc, vyc, vzc, box_c)
        CUDA.synchronize()
    end

    println("[6/7] Dual-mesh ESP + DispersionESP (compact FFT + SMEM spread/gather + virial)")
    flush(stdout)
    begin
        N = 128; n = ceil(Int, cbrt(N)); L = max(0.55 * n, 6.0); box_e = (Float32(L), Float32(L), Float32(L))
        rc = 0.9; q = [isodd(i) ? 0.4 : -0.4 for i in 1:N]
        P = 6; c1 = Workflow.c2_esp_window_shape(1e-4, P, Float32); mesh = (32, 32, 32)
        st_e = build_simulation(; N, box=box_e, nonbonded=:lj, epsilon=0.65f0, sigma=0.3166f0,
                                cutoff=Float32(rc), skin=0.12f0, cap=Int32(128), precision=:f32,
                                spatial_reorder=false, nonbonded_backend=:cluster, charges=q, dt=0.002f0)
        copyto!(st_e.rx, Float32[-0.5 * L + ((k - 1) % n + 0.5) * (L / n) for k in 1:N])
        copyto!(st_e.ry, Float32[-0.5 * L + (((k - 1) ÷ n) % n + 0.5) * (L / n) for k in 1:N])
        copyto!(st_e.rz, Float32[-0.5 * L + ((k - 1) ÷ (n * n) + 0.5) * (L / n) for k in 1:N])
        sp_q = electrostatics_spec(ESP(coulomb_prefactor=138.935, real_cutoff=rc, tolerance=1e-4,
                                       continuity=:c2, order=P, window_shape=c1, mesh=mesh), Float32)
        sp_d = dispersion_spec(DispersionESP(real_cutoff=rc, tolerance=1e-4,
                                             order=P, window_shape=c1, mesh=mesh), Float32)
        attach_electrostatics!(st_e, sp_q)
        attach_dispersion!(st_e, sp_d)
        SC.evaluate_configuration!(st_e, SC.EvaluationRequest(energy=true, virial=true))
        CUDA.synchronize()
    end

    println("[7/7] PME (B-spline) direct mesh_transform! + mesh_gather! (energy + virial)")
    flush(stdout)
    begin
        N = 128; n = ceil(Int, cbrt(N)); L = max(0.55 * n, 6.0); box_p = (Float32(L), Float32(L), Float32(L))
        rc = 0.9; q = [isodd(i) ? 0.35 : -0.35 for i in 1:N]
        st_p = build_simulation(; N, box=box_p, nonbonded=:lj, epsilon=0.5f0, sigma=0.31f0,
                                cutoff=Float32(rc), skin=0.12f0, cap=Int32(128), precision=:f32,
                                spatial_reorder=false, nonbonded_backend=:cluster, charges=q, dt=0.002f0)
        copyto!(st_p.rx, Float32[-0.5 * L + ((k - 1) % n + 0.5) * (L / n) for k in 1:N])
        copyto!(st_p.ry, Float32[-0.5 * L + (((k - 1) ÷ n) % n + 0.5) * (L / n) for k in 1:N])
        copyto!(st_p.rz, Float32[-0.5 * L + ((k - 1) ÷ (n * n) + 0.5) * (L / n) for k in 1:N])
        sp_pme = electrostatics_spec(PME(coulomb_prefactor=138.935, real_cutoff=rc,
                                         real_space_tolerance=1e-4, order=4, mesh=(24, 24, 24)), Float32)
        attach_electrostatics!(st_p, sp_pme)
        SC.evaluate_configuration!(st_p, SC.EvaluationRequest(energy=true, virial=true))
        CUDA.synchronize()
    end

    println("ALL 7 DIRECT KERNEL SANITIZER SUBSYSTEMS COMPLETED CLEANLY.")
    return nothing
end

run_direct_kernel_smoke()
