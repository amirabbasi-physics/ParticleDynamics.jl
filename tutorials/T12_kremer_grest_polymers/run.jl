#!/usr/bin/env julia
# Tutorial T12: Kremer-Grest Polymer Melts — Rouse Dynamics, Entanglement Onset & Checkpoint Restarts
# ==============================================================================
# Showcases the ParticleDynamics v1.0.0 Polymer & Restart Workflow API:
#   - Canonical Kremer-Grest melt via Workflow API:
#       `WCA(epsilon=1.0, sigma=1.0, exclude_bonded_pairs=false)` +
#       `FENEBondForce(k=30.0, R0=1.5)` + `BAOABFast()` / `Langevin(gamma=0.5, kT=1.0)`
#   - Auhl-style rapid melt equilibration: correlated non-reversing random walks
#     sampled from the isolated-triplet 1-3 WCA + bending Boltzmann distribution,
#     rigid-chain pre-packing MC, and staged `SoftRepulsive` -> `WCA` push-off
#   - Semi-flexible chain extension via `CosineSquaredAngleForce(k=k_bend, theta0=pi)`
#     on `Topology(bonds=..., angles=...)` (k_bend = 0, 2, 4, 8 at rho* = 0.85, T* = 1.0)
#   - Multi-stage `GSDWriter(..., write_unwrapped=true)` + `ParticleSystem.from_gsd`
#     checkpoint/restart continuation with unwrapped coordinate restoration,
#     energy/conformation continuity audit, and dual-schedule (`Every` + `Between`)
#     unwrapped trajectory capture spanning > 4 decades of lag time
#
# Literature context:
#   1. Kremer & Grest (1990), J. Chem. Phys. 92, 5057-5086
#      (KG melt conformation <l_b> ~ 0.97, <Ree^2>/<Rg^2> ~ 6.0, C_inf ~ 1.7-1.8;
#       Rouse dynamics for N = 20 and sub-Rouse slowing down at N = 100)
#   2. Auhl, Everaers, Grest, Kremer & Plimpton (2003), J. Chem. Phys. 119, 12718-12728
#      (rapid melt equilibration and internal distance plateau <R^2(n)>/(n l_b^2) -> C_inf)
#   3. Everaers et al. (2004), Science 303, 823; Sukumaran et al. (2005);
#      Hoy, Foteinopoulou & Kroeger (2009); Hsu & Kremer (2016), J. Chem. Phys. 144, 154907
#      (primitive-path entanglement length N_e,ppa ~ 85-87 => N = 100 has Z ~ 1.15,
#       probing entanglement onset rather than asymptotic t^(1/4) reptation)
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T12_kremer_grest_polymers/run.jl
#   julia --project tutorials/T12_kremer_grest_polymers/run.jl

using ParticleDynamics
using CUDA
using Random
using Statistics
using Printf
using StaticArrays

CUDA.allowscalar(false)
include(joinpath(@__DIR__, "..", "_common.jl"))

# ------------------------------------------------------------------------------
# 1. Auhl-Style Equilibrated Chain Generator & Rigid-Chain Pre-Packing
# ------------------------------------------------------------------------------

@inline _mimg(d::Float64, L::Float64) = d - L * round(d / L)

"""
Build an inverse-CDF sampler for the bond-to-bond deflection cosine `c = cos(psi) = -cos(theta)`
from the isolated-triplet Boltzmann weight:
  w(c) = exp(-[U_WCA(l_b * sqrt(2*(1 + c))) + 0.5 * k_bend * (1 - c)^2] / kT)
Used as an approximate initial chain generator (in the dense melt, packing reduces <cos psi>
while longer-range correlation-hole effects elevate C_inf above the Markovian FRC value).
"""
function build_deflection_cdf(k_bend::Float64; l_b::Float64=0.97, kT::Float64=1.0, ngrid::Int=4001)
    cs = collect(range(-1.0, 1.0; length=ngrid))
    rc = 2.0^(1.0 / 6.0)
    w = Vector{Float64}(undef, ngrid)
    @inbounds for i in 1:ngrid
        c = cs[i]
        r13 = l_b * sqrt(max(2.0 * (1.0 + c), 1.0e-12))
        u_wca = if r13 < rc
            invr2 = 1.0 / (r13 * r13)
            invr6 = invr2 * invr2 * invr2
            min(4.0 * (invr6 * invr6 - invr6) + 1.0, 1.0e6)
        else
            0.0
        end
        u_ang = 0.5 * k_bend * (1.0 - c)^2
        w[i] = exp(-(u_wca + u_ang) / kT)
    end
    cdf = zeros(Float64, ngrid)
    @inbounds for i in 2:ngrid
        cdf[i] = cdf[i - 1] + 0.5 * (w[i - 1] + w[i]) * (cs[i] - cs[i - 1])
    end
    cdf ./= cdf[end]
    return cs, cdf
end

function sample_cos_psi(rng::AbstractRNG, cs::Vector{Float64}, cdf::Vector{Float64})
    u = rand(rng)
    idx = searchsortedfirst(cdf, u)
    idx <= 1 && return cs[1]
    idx >= length(cs) && return cs[end]
    t = (u - cdf[idx - 1]) / max(cdf[idx] - cdf[idx - 1], 1.0e-30)
    return cs[idx - 1] + t * (cs[idx] - cs[idx - 1])
end

function random_unit_vec(rng::AbstractRNG)
    z = 2.0 * rand(rng) - 1.0
    phi = 2.0 * pi * rand(rng)
    r = sqrt(max(0.0, 1.0 - z * z))
    return SVector{3,Float64}(r * cos(phi), r * sin(phi), z)
end

function next_bond_dir(rng::AbstractRNG, prev::SVector{3,Float64}, c::Float64)
    s = sqrt(max(0.0, 1.0 - c * c))
    ref = abs(prev[3]) < 0.9 ? SVector{3,Float64}(0.0, 0.0, 1.0) : SVector{3,Float64}(1.0, 0.0, 0.0)
    e1 = cross(prev, ref)
    e1 /= sqrt(sum(abs2, e1))
    e2 = cross(prev, e1)
    phi = 2.0 * pi * rand(rng)
    v = c * prev + s * (cos(phi) * e1 + sin(phi) * e2)
    return v / sqrt(sum(abs2, v))
end

@inline function cross(a::SVector{3,Float64}, b::SVector{3,Float64})
    return SVector{3,Float64}(
        a[2] * b[3] - a[3] * b[2],
        a[3] * b[1] - a[1] * b[3],
        a[1] * b[2] - a[2] * b[1],
    )
end

"""
Generate an M-chain x NB-bead melt at bead density `rho` using correlated
non-reversing random walks matching the equilibrium stiffness of `k_bend`,
followed by Auhl-style rigid-chain center-of-mass MC packing to suppress
long-wavelength density fluctuations before soft-repulsive push-off.
"""
function build_kg_melt_initial_config(M::Int, NB::Int;
                                      rho::Float64=0.85,
                                      l_b::Float64=0.97,
                                      k_bend::Float64=0.0,
                                      kT::Float64=1.0,
                                      pack_sweeps::Int=250,
                                      seed::Int=42)
    rng = MersenneTwister(seed)
    N = M * NB
    L = cbrt(N / rho)
    cs, cdf = build_deflection_cdf(k_bend; l_b=l_b, kT=kT)

    # Generate internal chain coordinates relative to first bead, plus random COM shift
    rel = Vector{Vector{SVector{3,Float64}}}(undef, M)
    shifts = Vector{SVector{3,Float64}}(undef, M)
    for c in 1:M
        pts = Vector{SVector{3,Float64}}(undef, NB)
        pts[1] = SVector{3,Float64}(0.0, 0.0, 0.0)
        bvec = random_unit_vec(rng)
        for b in 2:NB
            if b > 2
                cpsi = sample_cos_psi(rng, cs, cdf)
                bvec = next_bond_dir(rng, bvec, cpsi)
            end
            pts[b] = pts[b - 1] + l_b * bvec
        end
        cm = sum(pts) / NB
        for b in 1:NB
            pts[b] -= cm
        end
        rel[c] = pts
        shifts[c] = SVector{3,Float64}((rand(rng) - 0.5) * L, (rand(rng) - 0.5) * L, (rand(rng) - 0.5) * L)
    end

    # Auhl-style rigid-chain MC pre-packing on a coarse cubic density grid (cell ~ 2.2 sigma)
    ng = max(4, round(Int, L / 2.2))
    ncells = ng * ng * ng
    counts = zeros(Int, ncells)
    inv_cell = ng / L

    @inline function cell_idx(x::Float64, y::Float64, z::Float64)
        wx = _mimg(x, L) + 0.5 * L
        wy = _mimg(y, L) + 0.5 * L
        wz = _mimg(z, L) + 0.5 * L
        ix = clamp(floor(Int, wx * inv_cell), 0, ng - 1)
        iy = clamp(floor(Int, wy * inv_cell), 0, ng - 1)
        iz = clamp(floor(Int, wz * inv_cell), 0, ng - 1)
        return (iz * ng + iy) * ng + ix + 1
    end

    chain_cells = [Vector{Int}(undef, NB) for _ in 1:M]
    for c in 1:M
        sh = shifts[c]
        pts = rel[c]
        cc = chain_cells[c]
        @inbounds for b in 1:NB
            cid = cell_idx(pts[b][1] + sh[1], pts[b][2] + sh[2], pts[b][3] + sh[3])
            cc[b] = cid
            counts[cid] += 1
        end
    end

    trial_cells = Vector{Int}(undef, NB)
    step_amp = 0.35 * L
    for sweep in 1:pack_sweeps
        amp = sweep > pack_sweeps ÷ 2 ? 0.15 * L : step_amp
        for c in 1:M
            sh_old = shifts[c]
            sh_new = SVector{3,Float64}(
                _mimg(sh_old[1] + (2.0 * rand(rng) - 1.0) * amp, L),
                _mimg(sh_old[2] + (2.0 * rand(rng) - 1.0) * amp, L),
                _mimg(sh_old[3] + (2.0 * rand(rng) - 1.0) * amp, L),
            )
            pts = rel[c]
            cc = chain_cells[c]
            # Remove chain c from grid, evaluate delta sum(n^2)
            dE = 0
            @inbounds for b in 1:NB
                cid = cc[b]
                dE -= 2 * counts[cid] - 1
                counts[cid] -= 1
            end
            @inbounds for b in 1:NB
                cid = cell_idx(pts[b][1] + sh_new[1], pts[b][2] + sh_new[2], pts[b][3] + sh_new[3])
                trial_cells[b] = cid
                dE += 2 * counts[cid] + 1
                counts[cid] += 1
            end
            if dE <= 0
                shifts[c] = sh_new
                copyto!(cc, trial_cells)
            else
                # Revert
                @inbounds for b in 1:NB
                    counts[trial_cells[b]] -= 1
                end
                @inbounds for b in 1:NB
                    counts[cc[b]] += 1
                end
            end
        end
    end

    positions = Vector{SVector{3,Float64}}(undef, N)
    idx = 0
    for c in 1:M
        sh = shifts[c]
        pts = rel[c]
        @inbounds for b in 1:NB
            idx += 1
            p = pts[b] + sh
            positions[idx] = SVector{3,Float64}(_mimg(p[1], L), _mimg(p[2], L), _mimg(p[3], L))
        end
    end

    bonds = Tuple{Int32,Int32}[]
    sizehint!(bonds, M * (NB - 1))
    angles = NTuple{3,Int32}[]
    sizehint!(angles, M * max(0, NB - 2))
    for c in 0:(M - 1)
        off = c * NB
        for b in 1:(NB - 1)
            push!(bonds, (Int32(off + b), Int32(off + b + 1)))
        end
        for b in 1:(NB - 2)
            push!(angles, (Int32(off + b), Int32(off + b + 1), Int32(off + b + 2)))
        end
    end

    return (; positions, box=(L, L, L), L, bonds, angles, N)
end

# ------------------------------------------------------------------------------
# 2. Fast O(N) Host Geometry Diagnostics (Min Pair Distance & Max Bond Length)
# ------------------------------------------------------------------------------

function max_bond_length_state(st, bonds::Vector{Tuple{Int32,Int32}}, L::Float64)
    rx = Float64.(Array(st.rx)); ry = Float64.(Array(st.ry)); rz = Float64.(Array(st.rz))
    m2 = 0.0
    @inbounds for (a, b) in bonds
        dx = _mimg(rx[a] - rx[b], L)
        dy = _mimg(ry[a] - ry[b], L)
        dz = _mimg(rz[a] - rz[b], L)
        d2 = dx * dx + dy * dy + dz * dz
        d2 > m2 && (m2 = d2)
    end
    return sqrt(m2)
end

function min_pair_distance_state(st, L::Float64; rcut::Float64=1.5)
    rx = Float64.(Array(st.rx)); ry = Float64.(Array(st.ry)); rz = Float64.(Array(st.rz))
    N = length(rx)
    nc = max(3, floor(Int, L / rcut))
    inv_c = nc / L
    head = zeros(Int, nc, nc, nc)
    nxt = zeros(Int, N)
    @inbounds for i in 1:N
        cx = clamp(floor(Int, (_mimg(rx[i], L) + 0.5 * L) * inv_c), 0, nc - 1) + 1
        cy = clamp(floor(Int, (_mimg(ry[i], L) + 0.5 * L) * inv_c), 0, nc - 1) + 1
        cz = clamp(floor(Int, (_mimg(rz[i], L) + 0.5 * L) * inv_c), 0, nc - 1) + 1
        nxt[i] = head[cx, cy, cz]
        head[cx, cy, cz] = i
    end
    m2 = rcut * rcut
    @inbounds for cz in 1:nc, cy in 1:nc, cx in 1:nc
        i = head[cx, cy, cz]
        while i != 0
            xi = rx[i]; yi = ry[i]; zi = rz[i]
            for dzc in -1:1, dyc in -1:1, dxc in -1:1
                nx = mod(cx - 1 + dxc, nc) + 1
                ny = mod(cy - 1 + dyc, nc) + 1
                nz = mod(cz - 1 + dzc, nc) + 1
                j = head[nx, ny, nz]
                while j != 0
                    if j > i
                        dx = _mimg(xi - rx[j], L)
                        dy = _mimg(yi - ry[j], L)
                        dz = _mimg(zi - rz[j], L)
                        d2 = dx * dx + dy * dy + dz * dz
                        d2 < m2 && (m2 = d2)
                    end
                    j = nxt[j]
                end
            end
            i = nxt[i]
        end
    end
    return sqrt(m2)
end

# ------------------------------------------------------------------------------
# 3. Staged Soft-Repulsive Push-Off -> Canonical WCA + FENE (+ Angle) Builder
# ------------------------------------------------------------------------------

function build_melt_forces(k_bend::Float64; capacity::Int=64, rebuild_interval::Int=10)
    wca = WCA(
        epsilon=1.0,
        sigma=1.0,
        pairs=:neighborlist,
        neighborlist=CellList(buffer=0.4, capacity=capacity, rebuild_interval=rebuild_interval),
        exclude_bonded_pairs=false,
    )
    fene = FENEBondForce(k=30.0, R0=1.5)
    if k_bend > 0.0
        return Force[wca, fene, CosineSquaredAngleForce(k=k_bend, theta0=pi)]
    else
        return Force[wca, fene]
    end
end

"""
Remove initial nonbonded overlaps smoothly using a staged `SoftRepulsive` ramp
with `FENEBondForce` (+ optional `CosineSquaredAngleForce`), then transfer
coordinates into the canonical `WCA(exclude_bonded_pairs=false) + FENE` Workflow
`Simulation` and run a brief damped WCA switch-on + equilibration.
"""
function prepare_equilibrated_melt(M::Int, NB::Int;
                                   rho::Float64=0.85,
                                   kT::Float64=1.0,
                                   gamma::Float64=0.5,
                                   dt::Float64=0.008,
                                   k_bend::Float64=0.0,
                                   eq_steps::Int=50_000,
                                   push_steps_per_rung::Int=2_500,
                                   warmup_steps_per_rung::Int=1_500,
                                   precision=Float32,
                                   seed::Int=42,
                                   label::AbstractString="melt")
    init = build_kg_melt_initial_config(M, NB; rho=rho, l_b=0.97, k_bend=k_bend, kT=kT, seed=seed)
    topo = k_bend > 0.0 ? Topology(bonds=init.bonds, angles=init.angles) : Topology(bonds=init.bonds)
    all_grp = Group(:all, AllSelection())

    # Stage 0: Soft-repulsive push-off via Workflow API (bounded force removes overlaps cleanly)
    # Using the same floating-point precision as production avoids redundant CUDA kernel JIT.
    pos_cur = init.positions
    rungs = (
        (10.0,  1.00, 1.0e-3),
        (50.0,  1.05, 8.0e-4),
        (200.0, 1.10, 5.0e-4),
        (500.0, 1.15, 5.0e-4),
    )
    sys_push = ParticleSystem(
        pos_cur;
        box=PeriodicBox(init.box),
        types=[:B],
        typeids=fill(Int32(1), init.N),
        masses=1.0,
        topology=topo,
    )
    sr_forces = Force[
        SoftRepulsive(
            epsilon=10.0, sigma=1.0, cutoff=1.20,
            pairs=:neighborlist,
            neighborlist=CellList(buffer=0.45, capacity=96, rebuild_interval=5),
            exclude_bonded_pairs=false,
        ),
        FENEBondForce(k=30.0, R0=1.5),
    ]
    k_bend > 0.0 && push!(sr_forces, CosineSquaredAngleForce(k=k_bend, theta0=pi))
    sim_push = Simulation(
        sys_push;
        groups=Groups(all_grp),
        integrator=Integrator(
            dt=1.0e-3, scheme=BAOABFast(), forces=sr_forces,
            methods=[Langevin(all_grp; gamma=2.0, kT=kT)],
        ),
        precision=precision,
        seed=seed + 1000,
    )
    prepare!(sim_push)
    stp = state(sim_push)
    Tp = eltype(stp.rx)
    for (eps_p, sig_p, dtp) in rungs
        stp.softrep = SoftRepulsiveParams{Tp}(Tp(eps_p), Tp(sig_p))
        invalidate_forces!(stp)
        sp = baoab_fast(stp; gamma=Tp(2.0), temperature=Tp(kT), dt=Tp(dtp))
        step_many!(stp, sp, Tp(dtp), push_steps_per_rung; compute_energy=false)
    end
    # Hold the top soft-core rung if any extreme close pair remains < 0.82 sigma
    mpd = min_pair_distance_state(stp, init.L)
    mb = max_bond_length_state(stp, init.bonds, init.L)
    hold = 0
    while mpd < 0.82 && hold < 15
        hold += 1
        sp = baoab_fast(stp; gamma=Tp(2.0), temperature=Tp(kT), dt=Tp(4.0e-4))
        step_many!(stp, sp, Tp(4.0e-4), push_steps_per_rung; compute_energy=false)
        mpd = min_pair_distance_state(stp, init.L)
        mb = max_bond_length_state(stp, init.bonds, init.L)
    end
    mb < 1.42 || error("[$label] push-off overstretched bond: max_l = $mb")
    mpd >= 0.78 || error("[$label] push-off left close contact: min_r = $mpd")

    rx_h = Float64.(Array(stp.rx)); ry_h = Float64.(Array(stp.ry)); rz_h = Float64.(Array(stp.rz))
    pos_pushed = [SVector{3,Float64}(rx_h[i], ry_h[i], rz_h[i]) for i in 1:init.N]
    @printf("  [%s] push-off done (holds=%d): min_r=%.3f, max_l=%.3f\n", label, hold, mpd, mb)

    # Stage 1: Canonical WCA(exclude_bonded_pairs=false) + FENE (+ CosineSquaredAngleForce)
    rng_v = MersenneTwister(seed + 2000)
    sv = sqrt(kT)
    vx = sv .* randn(rng_v, init.N); vx .-= mean(vx)
    vy = sv .* randn(rng_v, init.N); vy .-= mean(vy)
    vz = sv .* randn(rng_v, init.N); vz .-= mean(vz)
    vels = [SVector{3,Float64}(vx[i], vy[i], vz[i]) for i in 1:init.N]

    sys_wca = ParticleSystem(
        pos_pushed;
        box=PeriodicBox(init.box),
        types=[:B],
        typeids=fill(Int32(1), init.N),
        masses=1.0,
        velocities=vels,
        topology=topo,
    )
    forces = build_melt_forces(k_bend; capacity=64, rebuild_interval=10)
    thermo = ThermodynamicObservable(all_grp; name=:thermo)
    press = PressureObservable(name=:press)
    sim = Simulation(
        sys_wca;
        groups=Groups(all_grp),
        integrator=Integrator(
            dt=dt, scheme=BAOABFast(), forces=forces,
            methods=[Langevin(all_grp; gamma=gamma, kT=kT)],
        ),
        observables=Observable[thermo, press],
        writers=Writer[],
        precision=precision,
        seed=seed + 3000,
    )
    prepare!(sim)
    st = state(sim)
    Tprec = eltype(st.rx)

    # Smooth WCA switch-on under damped Langevin before full production dt
    for (dtw, gw) in ((1.0e-4, 5.0), (5.0e-4, 2.0), (2.0e-3, 1.0), (min(5.0e-3, dt), gamma))
        sp = baoab_fast(st; gamma=Tprec(gw), temperature=Tprec(kT), dt=Tprec(dtw))
        step_many!(st, sp, Tprec(dtw), warmup_steps_per_rung; compute_energy=false)
    end
    mb_w = max_bond_length_state(st, init.bonds, init.L)
    mb_w < 1.40 || error("[$label] WCA switch-on overstretched bond: max_l = $mb_w")

    # Fast GPU-batched equilibration at canonical gamma=0.5, kT=1.0, dt
    if eq_steps > 0
        t0 = time()
        step_many!(st, sim.lowlevel_integrator, Tprec(dt), eq_steps; compute_energy=false)
        CUDA.synchronize()
        teq = time() - t0
        mb_eq = max_bond_length_state(st, init.bonds, init.L)
        @printf("  [%s] equilibrated %d steps (%.1f tau) in %.2f s (%.0f steps/s), max_l=%.3f\n",
                label, eq_steps, eq_steps * dt, teq, eq_steps / max(teq, 1e-6), mb_eq)
    end

    # Package equilibrated snapshot as a fresh ParticleSystem for clean production staging
    rx_e = Float64.(Array(st.rx)); ry_e = Float64.(Array(st.ry)); rz_e = Float64.(Array(st.rz))
    vx_e = Float64.(Array(st.vx)); vy_e = Float64.(Array(st.vy)); vz_e = Float64.(Array(st.vz))
    sys_eq = ParticleSystem(
        [SVector{3,Float64}(rx_e[i], ry_e[i], rz_e[i]) for i in 1:init.N];
        box=PeriodicBox(init.box),
        types=[:B],
        typeids=fill(Int32(1), init.N),
        masses=1.0,
        velocities=[SVector{3,Float64}(vx_e[i], vy_e[i], vz_e[i]) for i in 1:init.N],
        topology=topo,
    )
    return sys_eq, init.L, init.bonds
end

# ------------------------------------------------------------------------------
# 4. Main Simulation Driver (Production & TUTORIAL_FAST=1 Smoke Mode)
# ------------------------------------------------------------------------------

function main()
    t_wall0 = time()
    fast = tutorial_fast()
    outdir = tutorial_out_dir(@__DIR__)

    rho = 0.85
    kT = 1.0
    gamma = 0.5
    dt = 0.005
    prec = Float32
    kbend_list = [2.0, 4.0, 8.0]

    # Production vs TUTORIAL_FAST=1 configuration
    if fast
        M_short, N_short = 30, 20
        eq_short, prod_short = 4_000, 16_000         # 20 tau eq, 80 tau prod
        frame_short, thermo_short = 400, 400         # 2.0 tau frames (40 frames)
        burst_end_short, burst_every_short = 2_000, 40  # 0.2 tau frames for 10 tau

        M_ent, N_ent = 16, 60
        eq_ent = 4_000
        stage1_ent, stage2_ent = 12_000, 12_000      # 60 + 60 = 120 tau
        frame_ent, thermo_ent = 800, 800             # 4.0 tau frames (15 + 15)
        burst_end_ent, burst_every_ent = 3_200, 80   # 0.4 tau frames for 16 tau

        M_semi, N_semi = 25, 20
        eq_semi, prod_semi = 4_000, 12_000
        frame_semi, thermo_semi = 800, 800

        push_steps = 800
        warm_steps = 400
    else
        M_short, N_short = 120, 20                   # 2,400 beads (unentangled Rouse)
        eq_short, prod_short = 160_000, 800_000      # 800 tau eq, 4,000 tau prod (> 7 tau_R)
        frame_short, thermo_short = 800, 800         # 4.0 tau frames (1,000 frames)
        burst_end_short, burst_every_short = 8_000, 40  # 0.2 tau frames for 40 tau (200 frames)

        M_ent, N_ent = 70, 100                       # 7,000 beads (entanglement onset Z ~ 1.15; L=20.19 < 2 Ree)
        eq_ent = 400_000                             # 2,000 tau eq on Auhl pre-equilibrated chains
        stage1_ent, stage2_ent = 3_000_000, 3_000_000  # 15,000 + 15,000 = 30,000 tau total
        frame_ent, thermo_ent = 8_000, 4_000         # 40.0 tau GSD frames (375 + 375), 20 tau thermo
        burst_end_ent, burst_every_ent = 32_000, 80  # 0.4 tau burst frames for 160 tau (400 frames)

        M_semi, N_semi = 120, 20                     # 2,400 beads per k_bend (L=14.13 sigma)
        eq_semi, prod_semi = 160_000, 320_000        # 800 tau eq, 1,600 tau prod
        frame_semi, thermo_semi = 1_600, 800         # 8.0 tau frames (200 frames)

        push_steps = 2_000
        warm_steps = 1_500
    end

    println("="^78)
    @printf("Tutorial T12: Kremer-Grest Polymer Melts (%s mode)\n", fast ? "TUTORIAL_FAST" : "PRODUCTION")
    @printf("  GPU: %s  |  rho*=%.2f  T*=%.2f  gamma=%.2f  dt=%.4f  prec=%s\n",
            CUDA.name(CUDA.device()), rho, kT, gamma, dt, string(prec))
    println("="^78)

    all_grp = Group(:all, AllSelection())

    # ------------------------------------------------------------------
    # Part A: Short Unentangled Flexible Rouse Melt (N = 20 << N_e,ppa ~ 85-87)
    # ------------------------------------------------------------------
    println("\n--- Part A: Unentangled Flexible Rouse Melt (N=$(N_short), M=$(M_short)) ---")
    sys_short, L_short, bonds_short = prepare_equilibrated_melt(
        M_short, N_short;
        rho=rho, kT=kT, gamma=gamma, dt=dt, k_bend=0.0,
        eq_steps=eq_short, push_steps_per_rung=push_steps, warmup_steps_per_rung=warm_steps,
        precision=prec, seed=1201, label="short_N$(N_short)",
    )
    thermo_a = ThermodynamicObservable(all_grp; name=:thermo)
    press_a = PressureObservable(name=:press)
    sim_short = Simulation(
        sys_short;
        groups=Groups(all_grp),
        integrator=Integrator(
            dt=dt, scheme=BAOABFast(),
            forces=build_melt_forces(0.0; capacity=64, rebuild_interval=10),
            methods=[Langevin(all_grp; gamma=gamma, kT=kT)],
        ),
        observables=Observable[thermo_a, press_a],
        writers=Writer[
            TableWriter(
                joinpath(outdir, "short_N$(N_short)_thermo.csv");
                every=thermo_short,
                observables=[
                    thermo_a => [:temperature, :kinetic_energy, :potential_energy, :total_energy],
                    press_a  => [:pressure],
                ],
                mode=:replace,
            ),
            GSDWriter(
                joinpath(outdir, "short_N$(N_short).gsd");
                every=frame_short,
                write_start=true,
                write_unwrapped=true,
                diameter=1.0,
                mode=:replace,
            ),
            GSDWriter(
                joinpath(outdir, "short_N$(N_short)_burst.gsd");
                schedule=Between(0, burst_end_short; every=burst_every_short),
                write_start=true,
                write_unwrapped=true,
                diameter=1.0,
                mode=:replace,
            ),
        ],
        precision=prec,
        seed=1202,
    )
    t_a0 = time()
    run!(sim_short, Stage(:prod_short, steps=prod_short; reset_step=0, progress=false))
    CUDA.synchronize()
    t_a = time() - t_a0
    @printf("  [short_N%d] production %d steps (%.1f tau) in %.2f s (%.0f steps/s), max_l=%.3f\n",
            N_short, prod_short, prod_short * dt, t_a, prod_short / max(t_a, 1e-6),
            max_bond_length_state(state(sim_short), bonds_short, L_short))

    # ------------------------------------------------------------------
    # Part B: Entanglement-Onset Melt (N = 100, Z = N/N_e,ppa ~ 1.15) + GSD Checkpoint Restart
    # ------------------------------------------------------------------
    println("\n--- Part B: Entanglement-Onset Melt (N=$(N_ent), M=$(M_ent)) + GSD Checkpoint Restart ---")
    sys_ent, L_ent, bonds_ent = prepare_equilibrated_melt(
        M_ent, N_ent;
        rho=rho, kT=kT, gamma=gamma, dt=dt, k_bend=0.0,
        eq_steps=eq_ent, push_steps_per_rung=push_steps, warmup_steps_per_rung=warm_steps,
        precision=prec, seed=2201, label="ent_N$(N_ent)",
    )

    stage1_gsd = joinpath(outdir, "ent_N$(N_ent)_stage1.gsd")
    stage2_gsd = joinpath(outdir, "ent_N$(N_ent)_stage2.gsd")
    burst_ent_gsd = joinpath(outdir, "ent_N$(N_ent)_burst.gsd")
    stage1_csv = joinpath(outdir, "ent_N$(N_ent)_stage1_thermo.csv")
    stage2_csv = joinpath(outdir, "ent_N$(N_ent)_stage2_thermo.csv")

    thermo_b1 = ThermodynamicObservable(all_grp; name=:thermo)
    press_b1 = PressureObservable(name=:press)
    sim_s1 = Simulation(
        sys_ent;
        groups=Groups(all_grp),
        integrator=Integrator(
            dt=dt, scheme=BAOABFast(),
            forces=build_melt_forces(0.0; capacity=64, rebuild_interval=10),
            methods=[Langevin(all_grp; gamma=gamma, kT=kT)],
        ),
        observables=Observable[thermo_b1, press_b1],
        writers=Writer[
            TableWriter(
                stage1_csv;
                every=thermo_ent,
                observables=[
                    thermo_b1 => [:temperature, :kinetic_energy, :potential_energy, :total_energy],
                    press_b1  => [:pressure],
                ],
                mode=:replace,
            ),
            GSDWriter(
                stage1_gsd;
                every=frame_ent,
                write_start=true,
                write_unwrapped=true,
                diameter=1.0,
                mode=:replace,
            ),
            GSDWriter(
                burst_ent_gsd;
                schedule=Between(0, burst_end_ent; every=burst_every_ent),
                write_start=true,
                write_unwrapped=true,
                diameter=1.0,
                mode=:replace,
            ),
        ],
        precision=prec,
        seed=2202,
    )
    t_b1_0 = time()
    run!(sim_s1, Stage(:ent_stage1, steps=stage1_ent; reset_step=0, progress=false))
    CUDA.synchronize()
    t_b1 = time() - t_b1_0
    @printf("  [ent_N%d stage1] %d steps (%.1f tau) in %.2f s (%.0f steps/s), max_l=%.3f\n",
            N_ent, stage1_ent, stage1_ent * dt, t_b1, stage1_ent / max(t_b1, 1e-6),
            max_bond_length_state(state(sim_s1), bonds_ent, L_ent))

    # --- GSD Checkpoint Reload via `ParticleSystem.from_gsd` ---
    sys_ckpt = ParticleSystem.from_gsd(stage1_gsd; frame=-1)
    thermo_b2 = ThermodynamicObservable(all_grp; name=:thermo)
    press_b2 = PressureObservable(name=:press)
    sim_s2 = Simulation(
        sys_ckpt;
        groups=Groups(all_grp),
        integrator=Integrator(
            dt=dt, scheme=BAOABFast(),
            forces=build_melt_forces(0.0; capacity=64, rebuild_interval=10),
            methods=[Langevin(all_grp; gamma=gamma, kT=kT)],
        ),
        observables=Observable[thermo_b2, press_b2],
        writers=Writer[
            TableWriter(
                stage2_csv;
                every=thermo_ent,
                observables=[
                    thermo_b2 => [:temperature, :kinetic_energy, :potential_energy, :total_energy],
                    press_b2  => [:pressure],
                ],
                mode=:replace,
            ),
            GSDWriter(
                stage2_gsd;
                every=frame_ent,
                write_start=true,
                write_unwrapped=true,
                diameter=1.0,
                mode=:replace,
            ),
        ],
        precision=prec,
        seed=2203,
    )
    prepare!(sim_s2)

    # Restore unwrapped coordinates from checkpoint metadata so unwrapped trajectories
    # and multi-origin MSD remain continuous across the restart boundary.
    pos_u = sys_ckpt.metadata[:particle_properties][:position_unwrapped]
    st2 = state(sim_s2)
    T2 = eltype(st2.rx_unwrap)
    copyto!(st2.rx_unwrap, T2.(pos_u[:, 1]))
    copyto!(st2.ry_unwrap, T2.(pos_u[:, 2]))
    copyto!(st2.rz_unwrap, T2.(pos_u[:, 3]))

    # Live GPU checkpoint boundary audit (Stage 1 end vs freshly reloaded Stage 2 start)
    st1 = state(sim_s1)
    evaluate_configuration!(st1, EvaluationRequest(forces=true, energy=true, virial=false))
    evaluate_configuration!(st2, EvaluationRequest(forces=true, energy=true, virial=false))
    N_tot_ent = M_ent * N_ent
    U_s1 = Float64(total_potential_energy(st1)) / N_tot_ent
    U_s2 = Float64(total_potential_energy(st2)) / N_tot_ent
    T_s1 = 2.0 * Float64(total_kinetic_energy(st1)) / (3.0 * N_tot_ent)
    T_s2 = 2.0 * Float64(total_kinetic_energy(st2)) / (3.0 * N_tot_ent)
    max_dr = max(
        maximum(abs.(Float64.(Array(st2.rx)) .- Float64.(Array(st1.rx)))),
        maximum(abs.(Float64.(Array(st2.ry)) .- Float64.(Array(st1.ry)))),
        maximum(abs.(Float64.(Array(st2.rz)) .- Float64.(Array(st1.rz)))),
    )
    max_dv = max(
        maximum(abs.(Float64.(Array(st2.vx)) .- Float64.(Array(st1.vx)))),
        maximum(abs.(Float64.(Array(st2.vy)) .- Float64.(Array(st1.vy)))),
        maximum(abs.(Float64.(Array(st2.vz)) .- Float64.(Array(st1.vz)))),
    )
    max_du = max(
        maximum(abs.(Float64.(Array(st2.rx_unwrap)) .- Float64.(Array(st1.rx_unwrap)))),
        maximum(abs.(Float64.(Array(st2.ry_unwrap)) .- Float64.(Array(st1.ry_unwrap)))),
        maximum(abs.(Float64.(Array(st2.rz_unwrap)) .- Float64.(Array(st1.rz_unwrap)))),
    )
    nbonds_match = (length(sys_ckpt.topology.bonds) == length(bonds_ent))
    write_csv(
        joinpath(outdir, "checkpoint_live_audit.csv"),
        ["key", "value"],
        [
            ["step_s1", st1.step],
            ["step_s2", st2.step],
            ["nbonds_s1", length(bonds_ent)],
            ["nbonds_s2", length(sys_ckpt.topology.bonds)],
            ["nbonds_match", nbonds_match],
            ["max_dr", @sprintf("%.12e", max_dr)],
            ["max_dv", @sprintf("%.12e", max_dv)],
            ["max_du", @sprintf("%.12e", max_du)],
            ["U_per_N_s1", @sprintf("%.12e", U_s1)],
            ["U_per_N_s2", @sprintf("%.12e", U_s2)],
            ["dU_per_N_abs", @sprintf("%.12e", abs(U_s2 - U_s1))],
            ["T_s1", @sprintf("%.12e", T_s1)],
            ["T_s2", @sprintf("%.12e", T_s2)],
            ["dT_abs", @sprintf("%.12e", abs(T_s2 - T_s1))],
        ],
    )
    @printf("  [checkpoint live audit] step %d->%d | max|dr|=%.2e max|dv|=%.2e max|du|=%.2e | |dU/N|=%.2e |dT|=%.2e\n",
            st1.step, st2.step, max_dr, max_dv, max_du, abs(U_s2 - U_s1), abs(T_s2 - T_s1))

    t_b2_0 = time()
    run!(sim_s2, Stage(:ent_stage2, steps=stage2_ent; progress=false))
    CUDA.synchronize()
    t_b2 = time() - t_b2_0
    @printf("  [ent_N%d stage2] %d steps (%.1f tau) in %.2f s (%.0f steps/s), max_l=%.3f\n",
            N_ent, stage2_ent, stage2_ent * dt, t_b2, stage2_ent / max(t_b2, 1e-6),
            max_bond_length_state(state(sim_s2), bonds_ent, L_ent))

    # ------------------------------------------------------------------
    # Part C: Semi-Flexible Melts (`CosineSquaredAngleForce(k=k_bend, theta0=pi)`)
    # ------------------------------------------------------------------
    println("\n--- Part C: Semi-Flexible Melts (N=$(N_semi), M=$(M_semi), CosineSquaredAngleForce) ---")
    for (idx_k, kb) in enumerate(kbend_list)
        ktag = @sprintf("k%d", round(Int, kb))
        sys_sf, L_sf, bonds_sf = prepare_equilibrated_melt(
            M_semi, N_semi;
            rho=rho, kT=kT, gamma=gamma, dt=dt, k_bend=kb,
            eq_steps=eq_semi, push_steps_per_rung=push_steps, warmup_steps_per_rung=warm_steps,
            precision=prec, seed=3200 + 10 * idx_k, label="semi_$(ktag)",
        )
        thermo_c = ThermodynamicObservable(all_grp; name=:thermo)
        press_c = PressureObservable(name=:press)
        sim_sf = Simulation(
            sys_sf;
            groups=Groups(all_grp),
            integrator=Integrator(
                dt=dt, scheme=BAOABFast(),
                forces=build_melt_forces(kb; capacity=64, rebuild_interval=10),
                methods=[Langevin(all_grp; gamma=gamma, kT=kT)],
            ),
            observables=Observable[thermo_c, press_c],
            writers=Writer[
                TableWriter(
                    joinpath(outdir, "semi_$(ktag)_thermo.csv");
                    every=thermo_semi,
                    observables=[
                        thermo_c => [:temperature, :kinetic_energy, :potential_energy, :total_energy],
                        press_c  => [:pressure],
                    ],
                    mode=:replace,
                ),
                GSDWriter(
                    joinpath(outdir, "semi_$(ktag).gsd");
                    every=frame_semi,
                    write_start=true,
                    write_unwrapped=true,
                    diameter=1.0,
                    mode=:replace,
                ),
            ],
            precision=prec,
            seed=3205 + 10 * idx_k,
        )
        t_c0 = time()
        run!(sim_sf, Stage(:prod_semi, steps=prod_semi; reset_step=0, progress=false))
        CUDA.synchronize()
        t_c = time() - t_c0
        @printf("  [semi_%s] k_bend=%.1f production %d steps (%.1f tau) in %.2f s (%.0f steps/s), max_l=%.3f\n",
                ktag, kb, prod_semi, prod_semi * dt, t_c, prod_semi / max(t_c, 1e-6),
                max_bond_length_state(state(sim_sf), bonds_sf, L_sf))
    end

    wall_s = time() - t_wall0
    write_csv(
        joinpath(outdir, "run_config.csv"),
        ["key", "value"],
        [
            ["fast_mode", fast],
            ["gpu_name", CUDA.name(CUDA.device())],
            ["precision", string(prec)],
            ["rho", rho],
            ["kT", kT],
            ["gamma", gamma],
            ["dt", dt],
            ["M_short", M_short],
            ["N_short", N_short],
            ["eq_short", eq_short],
            ["prod_short", prod_short],
            ["frame_short", frame_short],
            ["burst_every_short", burst_every_short],
            ["M_ent", M_ent],
            ["N_ent", N_ent],
            ["eq_ent", eq_ent],
            ["stage1_ent", stage1_ent],
            ["stage2_ent", stage2_ent],
            ["frame_ent", frame_ent],
            ["burst_every_ent", burst_every_ent],
            ["M_semi", M_semi],
            ["N_semi", N_semi],
            ["eq_semi", eq_semi],
            ["prod_semi", prod_semi],
            ["frame_semi", frame_semi],
            ["kbend_list", join(string.(kbend_list), ";")],
            ["wall_seconds", @sprintf("%.2f", wall_s)],
        ],
    )
    println("\n" * "="^78)
    @printf("T12 run.jl finished in %.2f s. Outputs written to %s\n", wall_s, outdir)
    println("="^78)
end

main()
