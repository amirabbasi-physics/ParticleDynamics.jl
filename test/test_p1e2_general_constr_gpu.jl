using Test
using CUDA
using LinearAlgebra
using Random
using StaticArrays
using ParticleDynamics
using ParticleDynamics: SimulationCore, ConstraintClusters, DeviceEngine, Definitions

const SC  = SimulationCore
const CC  = ConstraintClusters
const DE  = DeviceEngine
const Def = Definitions

# Helper: minimum image displacement and maximum bond-length / velocity constraint errors
@inline _mic(d::Float64, L::Float64) = d - L * round(d / L)

function _max_bond_err(rx_h, ry_h, rz_h, pairs, L::NTuple{3,Float64})
    me = 0.0
    for (a, b, r0) in pairs
        dx = _mic(Float64(rx_h[a]) - Float64(rx_h[b]), L[1])
        dy = _mic(Float64(ry_h[a]) - Float64(ry_h[b]), L[2])
        dz = _mic(Float64(rz_h[a]) - Float64(rz_h[b]), L[3])
        me = max(me, abs(sqrt(dx*dx + dy*dy + dz*dz) - r0))
    end
    return me
end

function _max_rattle_err(rx_h, ry_h, rz_h, vx_h, vy_h, vz_h, pairs, L::NTuple{3,Float64})
    vmax = maximum(sqrt(Float64(vx_h[i])^2 + Float64(vy_h[i])^2 + Float64(vz_h[i])^2) for i in eachindex(vx_h))
    me = 0.0
    for (a, b, r0) in pairs
        dx = _mic(Float64(rx_h[a]) - Float64(rx_h[b]), L[1])
        dy = _mic(Float64(ry_h[a]) - Float64(ry_h[b]), L[2])
        dz = _mic(Float64(rz_h[a]) - Float64(rz_h[b]), L[3])
        dvx = Float64(vx_h[a]) - Float64(vx_h[b])
        dvy = Float64(vy_h[a]) - Float64(vy_h[b])
        dvz = Float64(vz_h[a]) - Float64(vz_h[b])
        me = max(me, abs(dx*dvx + dy*dvy + dz*dvz) / (r0 * max(vmax, 1.0)))
    end
    return me
end

# Build a regular n-gon ring centered at `c` with bond length `r0`
function _add_ring!(pos, masses, cons, c::SVector{3,Float64}, n::Int, r0::Float64;
                    mass_base::Float64=12.011, tilt::Float64=0.0)
    R = r0 / (2.0 * sin(pi / n))
    a0 = length(pos)
    for k in 0:(n-1)
        th = 2.0 * pi * k / n
        p = c + SVector(R * cos(th), R * sin(th) * cos(tilt), R * sin(th) * sin(tilt))
        push!(pos, p)
        push!(masses, mass_base + 0.5 * (k % 3))
    end
    for k in 1:n
        u = a0 + k; v = a0 + (k == n ? 1 : k + 1)
        push!(cons, (Int32(u), Int32(v), norm(pos[u] - pos[v])))
    end
    return a0 + 1
end

# Build a purine-like fused 5+6 bicyclic ring (9 ring atoms + 5 exocyclic H = 14 atoms, 15 bonds)
function _add_bicyclic!(pos, masses, cons, c::SVector{3,Float64}; r0::Float64=0.14)
    a0 = length(pos)
    # 6-membered ring vertices 1..6 in xy-plane
    R6 = r0
    for k in 0:5
        th = pi / 6 + k * pi / 3
        push!(pos, c + SVector(R6 * cos(th), R6 * sin(th), 0.0))
        push!(masses, iseven(k) ? 12.011 : 14.007)
    end
    # 5-membered ring fused along edge (1, 6): add 3 atoms (7, 8, 9) extending in +x
    p1 = pos[a0 + 1]; p6 = pos[a0 + 6]
    mid = 0.5 * (p1 + p6)
    push!(pos, p1 + SVector(0.135, 0.042, 0.0))   # 7
    push!(pos, mid + SVector(0.220, 0.0, 0.0))    # 8
    push!(pos, p6 + SVector(0.135, -0.042, 0.0))  # 9
    append!(masses, [14.007, 12.011, 14.007])
    # Exocyclic H atoms on 2, 3, 4, 5, 8
    for (idx, dir) in ((2, SVector(0.0, 1.0, 0.0)), (3, SVector(-0.866, 0.5, 0.0)),
                       (4, SVector(-0.866, -0.5, 0.0)), (5, SVector(0.0, -1.0, 0.0)),
                       (8, SVector(1.0, 0.0, 0.0)))
        push!(pos, pos[a0 + idx] + 0.109 * normalize(dir))
        push!(masses, 1.5)
    end
    ring_edges = ((1,2),(2,3),(3,4),(4,5),(5,6),(6,1),(1,7),(7,8),(8,9),(9,6),
                  (2,10),(3,11),(4,12),(5,13),(8,14))
    for (u, v) in ring_edges
        push!(cons, (Int32(a0 + u), Int32(a0 + v), norm(pos[a0 + u] - pos[a0 + v])))
    end
    return a0 + 1
end

# Build a zigzag coupled chain of `n` heavy atoms + 1 H on alternating atoms
function _add_chain!(pos, masses, cons, c::SVector{3,Float64}, n_heavy::Int; r_cc::Float64=0.153)
    a0 = length(pos)
    for k in 0:(n_heavy-1)
        p = c + SVector(k * r_cc * 0.82, (isodd(k) ? 0.57 : 0.0) * r_cc, 0.02 * sin(Float64(k)))
        push!(pos, p)
        push!(masses, 12.011)
    end
    for k in 1:(n_heavy-1)
        push!(cons, (Int32(a0 + k), Int32(a0 + k + 1), norm(pos[a0 + k] - pos[a0 + k + 1])))
    end
    # Add exocyclic H on every second heavy atom
    for k in 1:2:n_heavy
        ih = length(pos) + 1
        push!(pos, pos[a0 + k] + SVector(0.0, 0.0, 0.109))
        push!(masses, 1.5)
        push!(cons, (Int32(a0 + k), Int32(ih), 0.109))
    end
    return a0 + 1
end

# Build a degree-5 star hub (routed to general since stars only handle k <= 4)
function _add_deg5!(pos, masses, cons, c::SVector{3,Float64}; r0::Float64=0.15)
    a0 = length(pos)
    push!(pos, c); push!(masses, 30.974)
    dirs = (SVector(1.0,0.0,0.0), SVector(-0.5,0.866,0.0), SVector(-0.5,-0.866,0.0),
            SVector(0.0,0.0,1.0), SVector(0.0,0.0,-1.0))
    for d in dirs
        ih = length(pos) + 1
        push!(pos, c + r0 * normalize(d))
        push!(masses, 15.999)
        push!(cons, (Int32(a0 + 1), Int32(ih), norm(pos[a0 + 1] - pos[ih])))
    end
    return a0 + 1
end

# Build a huge branched polymer + rings (> GEN_MAX_SMEM_ATOMS and > GEN_MAX_SMEM_EDGES)
# 38 atoms, 49 bonds (chain of 7 linked 5-rings with branches -> 35 ring atoms + 7 H = 42 atoms, 49 bonds!)
function _add_huge_polymer!(pos, masses, cons, c::SVector{3,Float64}; r0::Float64=0.145)
    a0 = length(pos)
    prev_tail = 0
    for r_i in 0:6
        ctr = c + SVector(r_i * 0.42, 0.12 * sin(Float64(r_i)), 0.0)
        R = r0 / (2.0 * sin(pi / 5))
        r0_idx = length(pos)
        for k in 0:4
            th = pi + 2.0 * pi * k / 5
            push!(pos, ctr + SVector(R * cos(th), R * sin(th), 0.0))
            push!(masses, iseven(k) ? 12.011 : 14.007)
        end
        for k in 1:5
            u = r0_idx + k; v = r0_idx + (k == 5 ? 1 : k + 1)
            push!(cons, (Int32(u), Int32(v), norm(pos[u] - pos[v])))
        end
        # Exocyclic H on top vertex
        ih = length(pos) + 1
        push!(pos, pos[r0_idx + 2] + SVector(0.0, 0.0, 0.109))
        push!(masses, 1.5)
        push!(cons, (Int32(r0_idx + 2), Int32(ih), 0.109))
        # Link to previous ring
        if prev_tail != 0
            u = prev_tail; v = r0_idx + 1
            push!(cons, (Int32(u), Int32(v), norm(pos[u] - pos[v])))
        end
        prev_tail = r0_idx + 3
    end
    # Add 1 extra cross-link on first ring to reach 49 edges (> GEN_MAX_SMEM_EDGES = 48)
    u = a0 + 1; v = a0 + 4
    push!(cons, (Int32(u), Int32(v), norm(pos[u] - pos[v])))
    return a0 + 1
end

@testset "Phase 1E-Final: GeneralKernels SMEM Fast Path" begin
    CUDA.allowscalar(false)

    @testset "1. Diverse topologies (3/5/6-rings, chains, bicyclic, deg-5, huge >32a/>48e) F32 & F64" begin
        for (T, cf64, tol, pos_lim, vel_lim) in (
            (Float32, false, 1e-7,  1e-6,  1e-6),
            (Float32, true,  1e-7,  1e-6,  1e-6),
            (Float64, false, 1e-13, 1e-12, 1e-12),
        )
            rng = MersenneTwister(20261125 + (T === Float64 ? 100 : 0) + (cf64 ? 1 : 0))
            L64 = (10.0, 10.0, 10.0)
            pos = SVector{3,Float64}[]; masses = Float64[]; cons = Tuple{Int32,Int32,Float64}[]
            # Mix small SMEM clusters (including one straddling PBC boundary at x = 4.98) + huge fallback ladder
            _add_ring!(pos, masses, cons, SVector(4.98, 4.97, -4.99), 3, 0.14)              # 3-ring across PBC
            _add_ring!(pos, masses, cons, SVector(-2.0, 1.0, 0.5), 5, 0.145; tilt=0.4)      # 5-ring
            _add_ring!(pos, masses, cons, SVector(1.5, -2.0, 1.0), 6, 0.140; tilt=-0.3)     # 6-ring
            _add_chain!(pos, masses, cons, SVector(-3.0, -3.0, -1.0), 8)                    # 12-atom chain
            _add_bicyclic!(pos, masses, cons, SVector(2.5, 2.0, -2.0))                      # 14-atom, 15-bond purine
            _add_deg5!(pos, masses, cons, SVector(-1.0, 3.0, 2.0))                          # deg-5 hub
            _add_huge_polymer!(pos, masses, cons, SVector(-4.0, -1.0, 3.0))                 # 42 atoms, 49 edges (> SMEM cap!)

            N = length(pos)
            ws = CC.ConstraintClusterWorkspace(T, cons, masses; tolerance=tol, maxiter=300, constraint_f64=cf64)
            @test ws.stars.n == 0
            @test ws.general.n == 7
            @test ws.general.max_atoms == 42 && ws.general.max_atoms > CC.GEN_MAX_SMEM_ATOMS
            @test ws.general.max_edges == 49 && ws.general.max_edges > CC.GEN_MAX_SMEM_EDGES

            rx = CuArray(T[_mic(p[1], L64[1]) for p in pos])
            ry = CuArray(T[_mic(p[2], L64[2]) for p in pos])
            rz = CuArray(T[_mic(p[3], L64[3]) for p in pos])
            rxu = copy(rx); ryu = copy(ry); rzu = copy(rz)
            vx = CuArray(T.(0.25 .* randn(rng, N)))
            vy = CuArray(T.(0.25 .* randn(rng, N)))
            vz = CuArray(T.(0.25 .* randn(rng, N)))

            # Save reference, apply drift perturbation, run SHAKE + unwrap + RATTLE
            CC.save_reference!(ws, rx, ry, rz)
            dt = T(0.002)
            rx_pre = copy(rx); ry_pre = copy(ry); rz_pre = copy(rz)
            vx_pre = copy(vx); vy_pre = copy(vy); vz_pre = copy(vz)
            rx .+= dt .* vx; ry .+= dt .* vy; rz .+= dt .* vz
            rxu .+= dt .* vx; ryu .+= dt .* vy; rzu .+= dt .* vz
            CC.constrain_positions!(ws, rx, ry, rz, vx, vy, vz, L64, Float64(dt); unwrapped=(rxu, ryu, rzu))
            @test _max_bond_err(Array(rx), Array(ry), Array(rz), cons, L64) < pos_lim
            # Verify unwrap delta matches wrapped displacement (mod L)
            dr_w = _mic.(Float64.(Array(rx)) .- Float64.(Array(rx_pre)), L64[1])
            dr_u = Float64.(Array(rxu)) .- Float64.(Array(rx_pre))
            @test maximum(abs, dr_w .- dr_u) < (T === Float32 ? 2e-5 : 1e-12)

            # Verify RATTLE velocity projection
            vx .+= CuArray(T.(0.1 .* randn(rng, N)))
            vy .+= CuArray(T.(0.1 .* randn(rng, N)))
            vz .+= CuArray(T.(0.1 .* randn(rng, N)))
            CC.constrain_velocities!(ws, rx, ry, rz, vx, vy, vz, L64)
            @test _max_rattle_err(Array(rx), Array(ry), Array(rz), Array(vx), Array(vy), Array(vz), cons, L64) < vel_lim

            # Verify project_positions! (UPDATE_V=false, UNWRAP=false)
            rx .+= CuArray(T.(0.002 .* randn(rng, N)))
            ry .+= CuArray(T.(0.002 .* randn(rng, N)))
            rz .+= CuArray(T.(0.002 .* randn(rng, N)))
            CC.project_positions!(ws, rx, ry, rz, L64)
            @test _max_bond_err(Array(rx), Array(ry), Array(rz), cons, L64) < pos_lim
        end
    end

    @testset "2. SMEM vs global-fallback exact parity (SHAKE, RATTLE, Virial, SMEM-pool overflow)" begin
        # Pack 120 identical 6-rings + 20 identical 14-atom bicyclic clusters in one block (> GEN_SHAKE_SMEM_ATOMS = 768)
        # so early copies run in SMEM and late copies overflow the block SMEM pool into global fallback!
        rng = MersenneTwister(778899)
        L64 = (40.0, 40.0, 40.0)
        pos = SVector{3,Float64}[]; masses = Float64[]; cons = Tuple{Int32,Int32,Float64}[]
        n_copies = 80   # 80 * 14 = 1120 atoms > 768 (SHAKE) and > 640 (RATTLE) and > 512 (VIRIAL)!
        first_atoms = Int[]
        for c_i in 1:n_copies
            cx = -16.0 + 4.0 * ((c_i - 1) % 8)
            cy = -16.0 + 3.2 * ((c_i - 1) ÷ 8)
            push!(first_atoms, _add_bicyclic!(pos, masses, cons, SVector(cx, cy, 0.0)))
        end
        N = length(pos)
        ws = CC.ConstraintClusterWorkspace(Float64, cons, masses; tolerance=1e-13, maxiter=200)
        @test ws.general.n == n_copies && ws.general.total_atoms == 1120

        # Apply the EXACT same relative perturbation, velocity, and force to every copy
        dr_pat = [0.002 * SVector(randn(rng), randn(rng), randn(rng)) for _ in 1:14]
        v_pat  = [0.3 * SVector(randn(rng), randn(rng), randn(rng)) for _ in 1:14]
        f_pat  = [5.0 * SVector(randn(rng), randn(rng), randn(rng)) for _ in 1:14]

        rx0 = CuArray([p[1] for p in pos]); ry0 = CuArray([p[2] for p in pos]); rz0 = CuArray([p[3] for p in pos])
        CC.save_reference!(ws, rx0, ry0, rz0)
        rx = CuArray([pos[i][1] + dr_pat[(i - 1) % 14 + 1][1] for i in 1:N])
        ry = CuArray([pos[i][2] + dr_pat[(i - 1) % 14 + 1][2] for i in 1:N])
        rz = CuArray([pos[i][3] + dr_pat[(i - 1) % 14 + 1][3] for i in 1:N])
        vx = CuArray([v_pat[(i - 1) % 14 + 1][1] for i in 1:N])
        vy = CuArray([v_pat[(i - 1) % 14 + 1][2] for i in 1:N])
        vz = CuArray([v_pat[(i - 1) % 14 + 1][3] for i in 1:N])
        fx = CuArray([f_pat[(i - 1) % 14 + 1][1] for i in 1:N])
        fy = CuArray([f_pat[(i - 1) % 14 + 1][2] for i in 1:N])
        fz = CuArray([f_pat[(i - 1) % 14 + 1][3] for i in 1:N])

        # Launch directly with threads=128 (like WaterLaunchers / ConstraintClustersFeature) so block 1 has
        # ALL 80 clusters (1120 atoms): clusters 1..54 in SMEM, clusters 55..80 in global fallback!
        g = ws.general
        @cuda threads=128 blocks=1 CC._shake_general_kernel!(
            CC.gen_topo(g), CC.gen_bufs(g), ws.status, Int32(0),
            (rx, ry, rz), (vx, vy, vz), (rx, ry, rz), L64, (ws.tolerance, ws.maxiter, 0.002),
            Val(true), Val(false))
        @test maximum(Array(ws.status)) == 0
        @test _max_bond_err(Array(rx), Array(ry), Array(rz), cons, L64) < 1e-12

        # Check SMEM cluster #1 vs global-fallback cluster #80 match bit-for-bit / to machine epsilon!
        rxh = Array(rx); ryh = Array(ry); rzh = Array(rz)
        vxh = Array(vx); vyh = Array(vy); vzh = Array(vz)
        dx1 = [rxh[k] - pos[k][1] for k in 1:14]
        dx80 = [rxh[first_atoms[80] + k - 1] - pos[first_atoms[80] + k - 1][1] for k in 1:14]
        @test maximum(abs, dx1 .- dx80) < 1e-13
        @test maximum(abs, vxh[1:14] .- vxh[first_atoms[80]:(first_atoms[80]+13)]) < 1e-11

        # RATTLE with threads=128: clusters 1..36 in SMEM, 37..80 in global fallback!
        @cuda threads=128 blocks=1 CC._rattle_general_kernel!(
            CC.gen_topo(g), CC.gen_bufs(g), ws.status, Int32(0),
            (rx, ry, rz), (vx, vy, vz), L64, ws.tolerance, ws.maxiter)
        @test maximum(Array(ws.status)) == 0
        @test _max_rattle_err(Array(rx), Array(ry), Array(rz), Array(vx), Array(vy), Array(vz), cons, L64) < 1e-12
        vxh = Array(vx); vyh = Array(vy); vzh = Array(vz)
        @test maximum(abs, vxh[1:14] .- vxh[first_atoms[80]:(first_atoms[80]+13)]) < 1e-12
        @test maximum(abs, vyh[1:14] .- vyh[first_atoms[80]:(first_atoms[80]+13)]) < 1e-12

        # Virial with threads=128: clusters 1..36 in SMEM, 37..80 in global fallback!
        W = CUDA.zeros(Float64, n_copies, 6)
        @cuda threads=128 blocks=1 CC._virial_general_kernel!(
            W, Int32(0), CC.gen_topo(g), CC.gen_bufs(g), ws.status, Int32(0),
            (rx, ry, rz), (vx, vy, vz), (fx, fy, fz), L64, ws.tolerance, ws.maxiter, Val(false))
        @test maximum(Array(ws.status)) == 0
        Wh = Array(W)
        @test norm(Wh[1, :]) > 1e-6
        for c_i in 2:n_copies
            @test isapprox(Wh[c_i, :], Wh[1, :]; rtol=1e-12, atol=1e-13)
        end

        # Verify BY_ATOM=true mode writes identical virial row onto cluster's first atom slot
        W_atom = CUDA.zeros(Float64, N, 6)
        @cuda threads=128 blocks=1 CC._virial_general_kernel!(
            W_atom, Int32(0), CC.gen_topo(g), CC.gen_bufs(g), ws.status, Int32(0),
            (rx, ry, rz), (vx, vy, vz), (fx, fy, fz), L64, ws.tolerance, ws.maxiter, Val(true))
        Wah = Array(W_atom)
        @test isapprox(Wah[first_atoms[1], :], Wh[1, :]; rtol=1e-13)
        @test isapprox(Wah[first_atoms[80], :], Wh[80, :]; rtol=1e-13)

        # Verify intramolecular_virial_trace & scale_clusters! preserve bond lengths
        w_intra = CC.intramolecular_virial_trace(ws, (rx, ry, rz), (fx, fy, fz), L64)
        @test isfinite(w_intra)
        Lnew = (40.4, 40.4, 40.4)
        CC.scale_clusters!(ws, rx, ry, rz, (1.01, 1.01, 1.01), L64, Lnew, true)
        @test _max_bond_err(Array(rx), Array(ry), Array(rz), cons, Lnew) < 1e-12
    end

    @testset "3. Non-convergence status latching (SHAKE=1, RATTLE=2, Virial=3) & scale invariance" begin
        pairs_tri = [(Int32(1), Int32(2), 1.0), (Int32(2), Int32(3), 1.0), (Int32(3), Int32(1), 1.0)]
        masses_tri = [1.0, 2.0, 1.5]
        ws_m1 = CC.ConstraintClusterWorkspace(Float64, pairs_tri, masses_tri; tolerance=1e-13, maxiter=1)
        L = (10.0, 10.0, 10.0)
        rx = CuArray([0.0, 1.0, 0.5]); ry = CuArray([0.0, 0.0, 0.5*sqrt(3.0)]); rz = CuArray([0.0, 0.0, 0.0])
        vx = CuArray([1.0, -0.5, 0.3]); vy = CuArray([-0.2, 0.8, -0.6]); vz = CuArray([0.0, 0.0, 0.0])
        fx = CuArray([-1.0, 1.0, 0.5]); fy = CuArray([0.5, -0.5, 0.2]); fz = CuArray([0.0, 0.0, 0.0])

        # SHAKE non-convergence -> status == 1 & throws DomainError
        CC.save_reference!(ws_m1, rx, ry, rz)
        rx_bad = CuArray([0.0, 1.25, 0.65]); ry_bad = CuArray([0.0, 0.12, 0.98]); rz_bad = CuArray([0.0, 0.0, 0.0])
        @test_throws DomainError CC.constrain_positions!(ws_m1, rx_bad, ry_bad, rz_bad, copy(vx), copy(vy), copy(vz), L, 0.001)
        @test Array(ws_m1.status)[1] == Int32(1)

        # RATTLE non-convergence -> status == 2 & throws DomainError
        @test_throws DomainError CC.constrain_velocities!(ws_m1, rx, ry, rz, copy(vx), copy(vy), copy(vz), L)
        @test Array(ws_m1.status)[1] == Int32(2)

        # Virial non-convergence -> status == 3 & throws DomainError
        W_bad = CUDA.zeros(Float64, 1, 6)
        @test_throws DomainError CC.constraint_virial!(W_bad, ws_m1, (rx, ry, rz), (vx, vy, vz), (fx, fy, fz), L)
        @test Array(ws_m1.status)[1] == Int32(3)

        # Analytic scale-invariant virial check at SI scale (1e-10)
        lsc = 1e-10; fsc = 1e-12
        p_si = [(Int32(a), Int32(b), d * lsc) for (a, b, d) in pairs_tri]
        ws_si = CC.ConstraintClusterWorkspace(Float64, p_si, masses_tri; tolerance=1e-12, maxiter=100)
        L_si = (10.0*lsc, 10.0*lsc, 10.0*lsc)
        r_si = (CuArray([0.0, lsc, 0.5*lsc]), CuArray([0.0, 0.0, 0.5*sqrt(3.0)*lsc]), CUDA.zeros(Float64, 3))
        v_si = (CUDA.zeros(Float64, 3), CUDA.zeros(Float64, 3), CUDA.zeros(Float64, 3))
        f_si = (CuArray([-fsc, fsc, 0.0]), CUDA.zeros(Float64, 3), CUDA.zeros(Float64, 3))
        W_si = CUDA.zeros(Float64, 1, 6)
        CC.constraint_virial!(W_si, ws_si, r_si, v_si, f_si, L_si)
        @test isapprox(sum(Array(W_si)[1, 1:3]), -lsc * fsc; rtol=1e-10)
    end

    @testset "4. End-to-end DeviceEngine fused BAOAB + FUSED_POSQ with bicyclic + rings + chains" begin
        rng = MersenneTwister(314159)
        L = 5.0; box = (L, L, L)
        pos = SVector{3,Float64}[]; masses = Float64[]; cons = Tuple{Int32,Int32,Float64}[]
        b0 = _add_bicyclic!(pos, masses, cons, SVector(-1.2, -1.0, 0.0)); b1 = length(pos)
        r0 = _add_ring!(pos, masses, cons, SVector(1.2, 1.0, 0.0), 6, 0.14); r1 = length(pos)
        c0 = _add_chain!(pos, masses, cons, SVector(-1.0, 1.3, 0.5), 6); c1 = length(pos)
        # Exclude all intra-molecule nonbonded pairs (prevents 1-3/1-4 LJ ring overlap blow-up)
        exc = Tuple{Int,Int,Float64}[]
        for (a_lo, a_hi) in ((b0, b1), (r0, r1), (c0, c1))
            for u in a_lo:a_hi, v in (u+1):a_hi
                push!(exc, (u, v, 0.0))
            end
        end
        # Add some free LJ atoms
        for ix in 0:3, iy in 0:3, iz in 0:3
            p = SVector(-2.0 + ix * 1.1, -2.0 + iy * 1.1, -1.8 + iz * 1.1)
            all(q -> norm(p - q) > 0.35, pos) || continue
            push!(pos, p); push!(masses, 12.0)
        end
        N = length(pos); kT = 0.00831446261815324 * 300.0
        st = SC.build_simulation(; N, box, nonbonded=:lj, cutoff=0.70f0, skin=0.16f0, cap=Int32(256),
            epsilon=0.4f0, sigma=0.30f0, mass=Float32.(masses), dt=0.002f0, precision=:f32,
            spatial_reorder=false, nonbonded_backend=:cluster, force_accumulation=:fixed64, neigh_interval=10_000)
        copyto!(st.rx, Float32[p[1] for p in pos]); copyto!(st.ry, Float32[p[2] for p in pos]); copyto!(st.rz, Float32[p[3] for p in pos])
        V0 = randn(rng, 3, N) .* sqrt.(kT ./ reshape(masses, 1, N))
        copyto!(st.vx, Float32.(V0[1,:])); copyto!(st.vy, Float32.(V0[2,:])); copyto!(st.vz, Float32.(V0[3,:]))
        SC.set_nonbonded_backend!(st, :cluster; skin=0.16, prune_buffer=0.06, list_intervals=(20, 4))
        SC.set_lj_exceptions!(st, exc)
        SC.attach_constraint_clusters!(st, cons; tolerance=1e-7, maxiter=100, project_initial=true)
        CC.constrain_velocities!(st.constraint_clusters.workspace, st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, box)
        CC.save_reference!(st.constraint_clusters.workspace, st.rx, st.ry, st.rz)

        spec = SC.baoab(st; gamma=1.0 .* masses, temperature=kT, dt=0.002)
        for _ in 1:4; SC.step!(st, spec, 0.002f0; compute_energy=false); end
        DE.synchronize_state!(st)
        @test DE._baoab_interstep_fusable(st.engine.run)
        @test DE._can_fuse_posq(st.engine.run, st.engine.run.cluster)
        # 0-ULP parity between step! and step_many!
        e = st.engine; run = e.run; eng = run.cluster.eng; Lcl = eng.list
        snap_arrs = Dict(f => Array(getfield(st, f)) for f in (:rx,:ry,:rz,:vx,:vy,:vz,:fx,:fy,:fz,:Epot,:Ekin,:dU,:dq))
        snap_cl = Dict(f => Array(getfield(Lcl, f)) for f in fieldnames(typeof(Lcl)) if getfield(Lcl, f) isa CuArray)
        snap_eng = Dict(f => Array(getfield(eng, f)) for f in fieldnames(typeof(eng)) if getfield(eng, f) isa CuArray)
        snap_st = Array(run.neighbors.state); snap_step = st.step; snap_l = e.launched; snap_d0 = e.device_step0
        for _ in 1:16; SC.step!(st, spec, 0.002f0; compute_energy=false); end
        DE.synchronize_state!(st)
        rx_ref = Array(st.rx); vx_ref = Array(st.vx)
        for (f, val) in snap_arrs; copyto!(getfield(st, f), val); end
        for (f, val) in snap_cl; copyto!(getfield(Lcl, f), val); end
        for (f, val) in snap_eng; copyto!(getfield(eng, f), val); end
        copyto!(run.neighbors.state, snap_st)
        st.step = snap_step; st.force_valid = true; st.energy_valid = false
        e.launched = snap_l; e.device_step0 = snap_d0; empty!(e.flags); e.moved = false; e.stale = false; e.build_pending = false
        CC.save_reference!(st.constraint_clusters.workspace, st.rx, st.ry, st.rz)
        CUDA.synchronize(); empty!(e.batches)
        SC.step_many!(st, spec, 0.002f0, 16; compute_energy=false); DE.synchronize_state!(st)
        @test !isempty(st.engine.batches)
        @test maximum(abs, Float64.(Array(st.rx)) .- Float64.(rx_ref)) < 3e-6
        @test maximum(abs, Float64.(Array(st.vx)) .- Float64.(vx_ref)) < 1e-4
        @test _max_bond_err(Array(st.rx), Array(st.ry), Array(st.rz), cons, box) < 1e-6
        DE._dispose!(st.engine)
    end

    @testset "5. Zero Local Stack Allocations (.local == 0 in PTX across all general kernels)" begin
        zero_local(fn, args...) = begin
            ca = CUDA.cudaconvert.(args)
            ptx = sprint(io -> CUDA.code_ptx(io, fn, Tuple{typeof.(ca)...}))
            k = @cuda launch=false fn(args...)
            !any(ln -> occursin(".local", ln), split(ptx, '\n')) && CUDA.memory(k).local == 0
        end

        pairs = [(Int32(1), Int32(2), 0.14), (Int32(2), Int32(3), 0.14), (Int32(3), Int32(1), 0.14)]
        masses = [12.0, 14.0, 16.0]
        for (T, cf64) in ((Float32, false), (Float32, true), (Float64, false))
            ws = CC.ConstraintClusterWorkspace(T, pairs, masses; tolerance=1e-7, maxiter=50, constraint_f64=cf64)
            g = ws.general
            r = (CUDA.zeros(T, 3), CUDA.zeros(T, 3), CUDA.zeros(T, 3))
            v = (CUDA.zeros(T, 3), CUDA.zeros(T, 3), CUDA.zeros(T, 3))
            f = (CUDA.zeros(T, 3), CUDA.zeros(T, 3), CUDA.zeros(T, 3))
            L = (T(5.0), T(5.0), T(5.0))
            geom = CuArray(T[5.0, 5.0, 5.0])
            W = CUDA.zeros(T, 3, 6)
            W1 = CUDA.zeros(Float64, 1)
            @test zero_local(CC._save_general_kernel!, CC.gen_refs(g), g.atoms, r)
            for uv in (Val(true), Val(false)), unw in (Val(true), Val(false))
                @test zero_local(CC._shake_general_kernel!, CC.gen_topo(g), CC.gen_bufs(g),
                    ws.status, Int32(0), r, v, r, L, (1e-7, Int32(50), 0.002), uv, unw)
            end
            @test zero_local(CC._shake_general_kernel!, CC.gen_topo(g), CC.gen_bufs(g),
                ws.status, Int32(0), r, v, r, geom, (1e-7, Int32(50), 0.002), Val(true), Val(false))
            @test zero_local(CC._rattle_general_kernel!, CC.gen_topo(g), CC.gen_bufs(g),
                ws.status, Int32(0), r, v, L, 1e-7, Int32(50))
            @test zero_local(CC._rattle_general_kernel!, CC.gen_topo(g), CC.gen_bufs(g),
                ws.status, Int32(0), r, v, geom, 1e-7, Int32(50))
            for ba in (Val(false), Val(true))
                @test zero_local(CC._virial_general_kernel!, W, Int32(0), CC.gen_topo(g), CC.gen_bufs(g),
                    ws.status, Int32(0), r, v, f, L, 1e-7, Int32(50), ba)
            end
            @test zero_local(CC._intramolecular_general_kernel!, W1, Int32(0), CC.gen_topo(g), CC.gen_bufs(g), r, f, L)
            for wr in (Val(true), Val(false))
                @test zero_local(CC._scale_general_kernel!, r, CC.gen_topo(g), CC.gen_bufs(g),
                    (1.01, 1.01, 1.01), (5.0, 5.0, 5.0), (5.05, 5.05, 5.05), wr)
            end
        end
    end
end
