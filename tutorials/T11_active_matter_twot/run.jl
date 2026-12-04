# Tutorial T11: Active Matter & Nonequilibrium Phase Separation:
#               AOUPs & Two-Temperature Binary Mixtures
# ==============================================================================
# Exercises the ParticleDynamics v1.2.0 active-matter & multi-bath stack:
#   Part A — Active Ornstein–Uhlenbeck Particles (AOUPs):
#     - `ActiveOrnsteinUhlenbeck` with `EulerHeun()` in 2D `PeriodicBox`
#     - Multi-mode `OUSpectrum(taus, scales)` & thermal `Brownian` + AOUP coupling
#     - `MSDObservable` free-particle analytical calibration
#     - `SoftRepulsive` 2D persistence-time (`tau`) sweep from near-equilibrium
#       (asymptotic detailed balance) into bimodal Motility-Induced Phase Separation
#       plus a `dt/2` discretization-convergence check at the smallest `tau`
#     - `GSDWriter` 2D trajectory archival for structural & local-density analysis
#   Part B — Two-Temperature Binary 2D Purely Repulsive WCA Mixture:
#     - Multi-group `Group(:cold, TypeSelection(:C))` + `Group(:hot, TypeSelection(:H))`
#     - Purely repulsive `WCA` (`r_c = 2^(1/6) sigma`, zero attraction) in the fluid regime
#     - Distinct `Langevin(cold; gamma, kT=T_C)` + `Langevin(hot; gamma, kT=T_H)` under `BAOAB`
#     - Per-group `ThermodynamicObservable` (`:cold`, `:hot`, `:all`)
#     - `BathExchangeObservable` (`:heat`, `:entropy_production_rate`)
#     - `CollisionObservable` (`:pair_rates`)
#     - `GSDWriter` -> `ParticleSystem.from_gsd` checkpoint restart continuation audit
#
# Literature References (2D reduced units sigma=1, epsilon=1, m=1):
#   1. Fodor, Nardini, Cates, Tailleur, Visco & van Wijland (2016),
#      Phys. Rev. Lett. 117, 038103 — AOUP entropy production & effective equilibrium.
#   2. Tailleur & Cates (2008), Phys. Rev. Lett. 100, 218103;
#      Fily & Marchetti (2012), Phys. Rev. Lett. 108, 235702;
#      Cates & Tailleur (2015), Annu. Rev. Condens. Matter Phys. 6, 219;
#      Martin et al. (2021), Phys. Rev. E 103, 032607 — MIPS & AOUP phase behavior.
#   3. Weber, Weber & Frey (2016),
#      Phys. Rev. Lett. 116, 058301 — "Binary Mixtures of Particles with Different
#      Diffusivities Demix" (purely repulsive 2D WCA demixing; with Grosberg &
#      Joanny 2015, Phys. Rev. E 92, 032118 for two-temperature thermodynamics).
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T11_active_matter_twot/run.jl
#   julia --project tutorials/T11_active_matter_twot/run.jl

using ParticleDynamics
using CUDA
using Random
using Statistics
using Printf
using StaticArrays

const SC = ParticleDynamics.SimulationCore
const WF = ParticleDynamics.Workflow

include(joinpath(@__DIR__, "..", "_common.jl"))

const FAST    = tutorial_fast()
const OUT_DIR = tutorial_out_dir(@__DIR__)

@inline mic(d::Float64, L::Float64) = d - L * round(d / L)

# Discrete-time OU noise_scale giving free-particle diffusivity D_a
# for all dt / tau:  D_a = S^2 / (2 gamma^2 dt) * (1 + exp(-dt/tau)) / (1 - exp(-dt/tau))
# => S = gamma * sqrt(2 D_a dt tanh(dt / (2 tau))) -> gamma * dt * sqrt(D_a / tau) as dt << tau.
function aoup_noise_scale(gamma::Float64, D_a::Float64, tau::Float64, dt::Float64)::Float64
    tau <= 0.0 && return gamma * sqrt(2.0 * D_a * dt)
    return gamma * sqrt(2.0 * D_a * dt * tanh(dt / (2.0 * tau)))
end

function read_unpermuted(st::SC.SimulationState, arr::CuVector)
    h = Float64.(Array(arr))
    st.tag === nothing && return h
    out = similar(h)
    out[Array(st.tag)] = h
    return out
end

function read_unpermuted_i32(st::SC.SimulationState, arr::CuVector{Int32})
    h = Int32.(Array(arr))
    st.tag === nothing && return h
    out = similar(h)
    out[Array(st.tag)] = h
    return out
end

# ------------------------------------------------------------------------------
# 2D Structural Diagnostics (O(N) periodic cell list on CPU)
# ------------------------------------------------------------------------------

"""Compute local packing fraction phi_loc inside disk radius R_loc around each particle."""
function local_packing_fractions(rx::Vector{Float64}, ry::Vector{Float64},
                                 Lx::Float64, Ly::Float64; R_loc::Float64=3.5)
    N = length(rx)
    nx = max(1, floor(Int, Lx / R_loc))
    ny = max(1, floor(Int, Ly / R_loc))
    cx_w = Lx / nx
    cy_w = Ly / ny
    head = fill(0, nx, ny)
    next_p = fill(0, N)
    @inbounds for i in 1:N
        ix = clamp(floor(Int, (rx[i] + 0.5 * Lx) / cx_w) + 1, 1, nx)
        iy = clamp(floor(Int, (ry[i] + 0.5 * Ly) / cy_w) + 1, 1, ny)
        next_p[i] = head[ix, iy]
        head[ix, iy] = i
    end
    R2 = R_loc * R_loc
    counts = ones(Int, N)
    @inbounds for ix in 1:nx, iy in 1:ny
        i = head[ix, iy]
        while i != 0
            xi = rx[i]; yi = ry[i]
            for dx_c in -1:1, dy_c in -1:1
                jx = mod1(ix + dx_c, nx)
                jy = mod1(iy + dy_c, ny)
                j = head[jx, jy]
                while j != 0
                    if j > i
                        dx = mic(rx[j] - xi, Lx)
                        dy = mic(ry[j] - yi, Ly)
                        if dx * dx + dy * dy < R2
                            counts[i] += 1
                            counts[j] += 1
                        end
                    end
                    j = next_p[j]
                end
            end
            i = next_p[i]
        end
    end
    # Area of N_loc disks of diameter sigma=1 inside circle of radius R_loc: N_loc * (pi/4) / (pi R_loc^2)
    return Float64.(counts) ./ (4.0 * R_loc * R_loc)
end

"""Summarize local packing fraction distribution: std, Sarle bimodality BC, dense fraction, quantiles."""
function summarize_phi_loc(phi_loc::Vector{Float64})
    m = mean(phi_loc)
    s = std(phi_loc)
    z = s > 0 ? (phi_loc .- m) ./ s : zeros(length(phi_loc))
    skew = mean(z .^ 3)
    kurt = mean(z .^ 4)
    bc = kurt > 0 ? (skew^2 + 1.0) / kurt : 0.0
    return (
        phi_mean = m,
        phi_std  = s,
        bc       = bc,
        f_dense  = mean(phi_loc .> 0.70),
        f_gas    = mean(phi_loc .< 0.45),
        q10      = quantile(phi_loc, 0.10),
        q90      = quantile(phi_loc, 0.90),
    )
end

"""
Stratonovich midpoint estimator of Fodor et al. (2016) Eq. (8) entropy production rate
per particle for 2D SoftRepulsive pair potential u(r) = (eps/2) * (1 - r/sigma)^2 (r < sigma):
    s_dot = (mu * tau^2 / (2 * D_a * N)) * sum_{i<j} (v_{m,ij} . nabla)^3 u(r_{m,ij})
where (v . nabla)^3 u(r) = 3 * (eps / (sigma * r^2)) * v_par * v_perp^2.
Evaluating at the midpoint r_m = (r0 + r1)/2 with v_m = (r1 - r0)/dt is antisymmetric
under time reversal (r0 <-> r1), avoiding Ito discretization bias.
"""
function sample_fodor_midpoint_sr(sim, gamma::Float64, D_a::Float64, tau::Float64,
                                  dt::Float64, eps_p::Float64, sig_p::Float64)
    st = sim.state
    SC._engine_boundary!(st.engine, st)
    Lx = Float64(st.box2[1])
    Ly = Float64(st.box2[2])
    rx0 = read_unpermuted(st, st.rx)
    ry0 = read_unpermuted(st, st.ry)

    SC.step!(st, sim.lowlevel_integrator, dt; compute_energy=false)
    SC._engine_boundary!(st.engine, st)
    rx1 = read_unpermuted(st, st.rx)
    ry1 = read_unpermuted(st, st.ry)

    N = length(rx0)
    rmx = Vector{Float64}(undef, N)
    rmy = Vector{Float64}(undef, N)
    vx  = Vector{Float64}(undef, N)
    vy  = Vector{Float64}(undef, N)
    inv_dt = 1.0 / dt
    @inbounds for i in 1:N
        dx = mic(rx1[i] - rx0[i], Lx)
        dy = mic(ry1[i] - ry0[i], Ly)
        rmx[i] = mic(rx0[i] + 0.5 * dx, Lx)
        rmy[i] = mic(ry0[i] + 0.5 * dy, Ly)
        vx[i]  = dx * inv_dt
        vy[i]  = dy * inv_dt
    end

    rc = sig_p
    rc2 = rc * rc
    nx = max(1, floor(Int, Lx / rc))
    ny = max(1, floor(Int, Ly / rc))
    cx_w = Lx / nx
    cy_w = Ly / ny
    head = fill(0, nx, ny)
    next_p = fill(0, N)
    @inbounds for i in 1:N
        ix = clamp(floor(Int, (rmx[i] + 0.5 * Lx) / cx_w) + 1, 1, nx)
        iy = clamp(floor(Int, (rmy[i] + 0.5 * Ly) / cy_w) + 1, 1, ny)
        next_p[i] = head[ix, iy]
        head[ix, iy] = i
    end

    d3u_sum = 0.0
    @inbounds for ix in 1:nx, iy in 1:ny
        i = head[ix, iy]
        while i != 0
            xi = rmx[i]; yi = rmy[i]; vxi = vx[i]; vyi = vy[i]
            for dx_c in -1:1, dy_c in -1:1
                jx = mod1(ix + dx_c, nx)
                jy = mod1(iy + dy_c, ny)
                j = head[jx, jy]
                while j != 0
                    if j > i
                        dx = mic(xi - rmx[j], Lx)
                        dy = mic(yi - rmy[j], Ly)
                        r2 = dx * dx + dy * dy
                        if r2 > 0.0 && r2 < rc2
                            r = sqrt(r2)
                            invr = 1.0 / r
                            dvx = vxi - vx[j]
                            dvy = vyi - vy[j]
                            vpar = (dvx * dx + dvy * dy) * invr
                            vperp2 = max(0.0, dvx * dvx + dvy * dvy - vpar * vpar)
                            B = eps_p / (sig_p * r2)
                            d3u_sum += 3.0 * B * vpar * vperp2
                        end
                    end
                    j = next_p[j]
                end
            end
            i = next_p[i]
        end
    end

    fx = Float64.(Array(st.fx))
    fy = Float64.(Array(st.fy))
    f2_mean = mean(fx .^ 2 .+ fy .^ 2)
    mu = 1.0 / gamma
    s_fodor = (mu * tau^2 / (2.0 * D_a * N)) * d3u_sum
    tkin_ratio = 1.0 - (tau / (2.0 * gamma^2 * D_a)) * f2_mean
    return (s_fodor=s_fodor, f2_mean=f2_mean, tkin_ratio=tkin_ratio, rx=rx1, ry=ry1)
end

"""
Compute Weber, Weber & Frey (2016) 2D two-temperature structural order parameters:
  - f_like, f_like_C: global and cold-species like-neighbor fractions (r < r_nn = 1.5)
  - comp_std: standard deviation of coarse-grained local cold fraction (R_comp = 3.5)
  - scc_kmin: static composition structure factor S_CC(k_min) at fundamental wavevectors
  - phi_loc_C, phi_loc_H: mean local packing fraction around cold vs hot particles (R_loc = 2.0)
  - psi6_C, psi6_H: mean local 6-fold hexatic bond-orientational order (1/6)|sum_{r<r_hex} e^{6i theta}|
    for cold domains vs hot fluid (r_hex = 1.38, first-shell cutoff)
  - Psi6_global: coherent global 6-fold bond-orientational order |(1/N) sum_i psi6_i|
"""
function twot_structural_metrics(rx::Vector{Float64}, ry::Vector{Float64}, tid::Vector{Int32},
                                 Lx::Float64, Ly::Float64;
                                 r_nn::Float64=1.5, r_hex::Float64=1.38,
                                 R_loc::Float64=2.0, R_comp::Float64=3.5)
    N = length(rx)
    rc_max = max(r_nn, r_hex, R_loc, R_comp)
    nx = max(1, floor(Int, Lx / rc_max))
    ny = max(1, floor(Int, Ly / rc_max))
    cx_w = Lx / nx
    cy_w = Ly / ny
    head = fill(0, nx, ny)
    next_p = fill(0, N)
    @inbounds for i in 1:N
        ix = clamp(floor(Int, (rx[i] + 0.5 * Lx) / cx_w) + 1, 1, nx)
        iy = clamp(floor(Int, (ry[i] + 0.5 * Ly) / cy_w) + 1, 1, ny)
        next_p[i] = head[ix, iy]
        head[ix, iy] = i
    end

    r2_nn   = r_nn * r_nn
    r2_hex  = r_hex * r_hex
    R2_loc  = R_loc * R_loc
    R2_comp = R_comp * R_comp

    like = 0; tot = 0
    like_c = 0; tot_c = 0
    nC_comp = [tid[i] == Int32(1) ? 1 : 0 for i in 1:N]
    nT_comp = ones(Int, N)
    nT_loc  = ones(Int, N)
    psi6_re = zeros(Float64, N)
    psi6_im = zeros(Float64, N)

    @inbounds for ix in 1:nx, iy in 1:ny
        i = head[ix, iy]
        while i != 0
            xi = rx[i]; yi = ry[i]; ti = tid[i]
            for dx_c in -1:1, dy_c in -1:1
                jx = mod1(ix + dx_c, nx)
                jy = mod1(iy + dy_c, ny)
                j = head[jx, jy]
                while j != 0
                    if j > i
                        dx = mic(rx[j] - xi, Lx)
                        dy = mic(ry[j] - yi, Ly)
                        r2 = dx * dx + dy * dy
                        if r2 < R2_comp
                            nT_comp[i] += 1
                            nT_comp[j] += 1
                            tid[j] == Int32(1) && (nC_comp[i] += 1)
                            ti == Int32(1) && (nC_comp[j] += 1)
                        end
                        if r2 < R2_loc
                            nT_loc[i] += 1
                            nT_loc[j] += 1
                        end
                        if r2 < r2_nn
                            same = (tid[j] == ti)
                            tot += 1
                            like += same ? 1 : 0
                            if ti == Int32(1)
                                tot_c += 1
                                like_c += same ? 1 : 0
                            end
                            if tid[j] == Int32(1)
                                tot_c += 1
                                like_c += same ? 1 : 0
                            end
                        end
                        if r2 > 0.0 && r2 < r2_hex
                            # 6-fold bond angle: exp(6 i theta) is symmetric under dx,dy -> -dx,-dy
                            ang6 = 6.0 * atan(dy, dx)
                            c6 = cos(ang6)
                            s6 = sin(ang6)
                            psi6_re[i] += c6; psi6_im[i] += s6
                            psi6_re[j] += c6; psi6_im[j] += s6
                        end
                    end
                    j = next_p[j]
                end
            end
            i = next_p[i]
        end
    end

    phi_loc = Float64.(nT_loc) ./ (4.0 * R_loc * R_loc)
    c_loc   = Float64.(nC_comp) ./ Float64.(nT_comp)
    # 6-fold normalized hexatic order (avoids artificial |psi6|=1 for isolated dimers)
    psi6_abs = Vector{Float64}(undef, N)
    @inbounds for i in 1:N
        psi6_abs[i] = hypot(psi6_re[i], psi6_im[i]) / 6.0
    end
    Psi6_global = hypot(sum(psi6_re), sum(psi6_im)) / (6.0 * N)

    is_c = (tid .== Int32(1))
    is_h = (tid .== Int32(2))

    # Fundamental composition structure factor S_CC(k_min)
    kx = 2.0 * pi / Lx
    ky = 2.0 * pi / Ly
    c1 = 0.0; s1 = 0.0; c2 = 0.0; s2 = 0.0
    @inbounds for i in 1:N
        sgn = tid[i] == Int32(1) ? 1.0 : -1.0
        c1 += sgn * cos(kx * rx[i]); s1 += sgn * sin(kx * rx[i])
        c2 += sgn * cos(ky * ry[i]); s2 += sgn * sin(ky * ry[i])
    end
    scc = 0.5 * ((c1 * c1 + s1 * s1) + (c2 * c2 + s2 * s2)) / N

    return (
        f_like      = tot > 0 ? like / tot : 0.5,
        f_like_C    = tot_c > 0 ? like_c / tot_c : 0.5,
        comp_std    = std(c_loc),
        scc_kmin    = scc,
        phi_loc_C   = mean(phi_loc[is_c]),
        phi_loc_H   = mean(phi_loc[is_h]),
        psi6_C      = mean(psi6_abs[is_c]),
        psi6_H      = mean(psi6_abs[is_h]),
        Psi6_global = Psi6_global,
    )
end

# ------------------------------------------------------------------------------
# PART A0: Zero-Interaction Free-Particle AOUP MSD Analytical Calibration
# ------------------------------------------------------------------------------

function run_part_a0_msd_calibration()
    println("\n--- Part A0: Free-Particle AOUP MSD Calibration (1-mode, 2-mode OUSpectrum, Thermal AOUP) ---")
    N = FAST ? 400 : 2000
    L = 100.0
    dt = 0.005
    gamma = 1.0
    rng = MersenneTwister(101)
    pos = [(rand(rng) * L - 0.5 * L, rand(rng) * L - 0.5 * L) for _ in 1:N]

    # Log-lin spaced sampling schedule from t = 0.025 to t = 5.0 (step counts)
    sample_steps = [5, 10, 15, 20, 30, 40, 60, 80, 100, 140, 180, 240, 320, 420, 560, 740, 1000]
    rows = Vector{Vector{String}}()

    models = [
        (
            name = "single_mode",
            methods = (allp) -> WF.Method[
                ActiveOrnsteinUhlenbeck(allp; gamma=gamma, tau=0.5,
                                        noise_scale=aoup_noise_scale(gamma, 2.0, 0.5, dt)),
            ],
            exact = (t) -> 4.0 * 2.0 * (t - 0.5 * (1.0 - exp(-t / 0.5))),
        ),
        (
            name = "two_mode_spectrum",
            methods = (allp) -> WF.Method[
                ActiveOrnsteinUhlenbeck(allp; gamma=gamma,
                    spectrum=OUSpectrum(
                        [0.2, 1.5],
                        [aoup_noise_scale(gamma, 1.0, 0.2, dt),
                         aoup_noise_scale(gamma, 2.0, 1.5, dt)],
                    )),
            ],
            exact = (t) -> 4.0 * 1.0 * (t - 0.2 * (1.0 - exp(-t / 0.2))) +
                           4.0 * 2.0 * (t - 1.5 * (1.0 - exp(-t / 1.5))),
        ),
        (
            name = "thermal_aoup",
            methods = (allp) -> WF.Method[
                Brownian(allp; gamma=gamma, kT=1.0),
                ActiveOrnsteinUhlenbeck(allp; gamma=gamma, tau=1.0,
                                        noise_scale=aoup_noise_scale(gamma, 2.0, 1.0, dt)),
            ],
            exact = (t) -> 4.0 * 1.0 * t + 4.0 * 2.0 * (t - 1.0 * (1.0 - exp(-t / 1.0))),
        ),
    ]

    for (idx_m, m) in enumerate(models)
        sys = ParticleSystem(pos; box=PeriodicBox((L, L)), types=[:A],
                             typeids=fill(Int32(1), N), masses=Dict(:A => 0.0))
        allp = Group(:all, AllSelection())
        msd_obs = MSDObservable(allp; name=:msd)
        sim = Simulation(
            sys;
            groups=Groups(allp),
            integrator=Integrator(dt=dt, scheme=EulerHeun(), forces=Force[], methods=m.methods(allp)),
            observables=[msd_obs],
            seed=UInt64(1000 + idx_m),
            precision=Float64,
        )
        prepare!(sim)
        # Equilibrate OU modes before setting MSD origin
        run!(sim, Stage(:eq, steps=400; progress=false))
        reset_observables!(sim)
        prev_s = 0
        max_rel = 0.0
        for s in sample_steps
            run!(sim, Stage(:prod, steps=(s - prev_s); progress=false))
            prev_s = s
            d = WF.sample_observable(sim, msd_obs)
            t = d.elapsed_time
            ex = m.exact(t)
            re = (d.msd - ex) / ex
            max_rel = max(max_rel, abs(re))
            push!(rows, [m.name, @sprintf("%.6f", t), @sprintf("%.8f", d.msd),
                         @sprintf("%.8f", ex), @sprintf("%.6f", re)])
        end
        @printf("  [A0] %-18s (N=%d): max |rel_err| = %.2f%% across t in [%.3f, %.2f]\n",
                m.name, N, 100.0 * max_rel, sample_steps[1] * dt, sample_steps[end] * dt)
    end

    write_csv(
        joinpath(OUT_DIR, "aoup_msd_calibration.csv"),
        ["model", "t", "msd_sim", "msd_exact", "rel_err"],
        rows,
    )
end

# ------------------------------------------------------------------------------
# PART A: 2D AOUP Persistence-Time Sweep — MIPS & Fodor et al. (2016) EPR
# ------------------------------------------------------------------------------

function run_aoup_point(cfg, N::Int, L::Float64, gamma::Float64, D_a::Float64,
                        eps_sr::Float64, sigma::Float64, tau::Float64, dt::Float64,
                        n_eq::Int, nsamp_epr::Int, stride_epr::Int;
                        gsd_tag::String="", nframes_gsd::Int=0, seed::UInt64=UInt64(2000))
    S = aoup_noise_scale(gamma, D_a, tau, dt)
    sys = ParticleSystem(cfg; types=[:A], typeids=fill(Int32(1), N), masses=Dict(:A => 0.0))
    allp = Group(:all, AllSelection())

    writers = Any[]
    gsd_stride = max(100, min(800, round(Int, max(0.3, 0.015 * tau) / dt)))
    if !isempty(gsd_tag) && nframes_gsd > 0
        gsd_path = joinpath(OUT_DIR, "aoup_$(gsd_tag).gsd")
        push!(writers, GSDWriter(gsd_path; every=gsd_stride, group=allp,
                                 write_start=false, mode=:replace, diameter=sigma))
    end

    sim = Simulation(
        sys;
        groups=Groups(allp),
        integrator=Integrator(
            dt=dt,
            scheme=EulerHeun(),
            forces=[SoftRepulsive(epsilon=eps_sr, sigma=sigma, cutoff=sigma,
                                  pairs=:neighborlist,
                                  neighborlist=CellList(buffer=0.4, capacity=64, rebuild_interval=10))],
            methods=[ActiveOrnsteinUhlenbeck(allp; gamma=gamma, tau=tau, noise_scale=S)],
        ),
        writers=writers,
        seed=seed,
        precision=Float64,
    )
    prepare!(sim)

    # Equilibrate to nonequilibrium steady state (GPU-batched loop)
    SC.step_many!(sim.state, sim.lowlevel_integrator, dt, n_eq; compute_energy=false)

    # Write GSD production frames via Workflow Stage(:production) for structural regimes
    gsd_written = 0
    if !isempty(gsd_tag) && nframes_gsd > 0
        reset_step!(sim, 0)
        run!(sim, Stage(:production, steps=nframes_gsd * gsd_stride; progress=false))
        gsd_written = nframes_gsd
    end

    s_vals = Float64[]; f2_vals = Float64[]; tkin_vals = Float64[]
    pstd_vals = Float64[]; bc_vals = Float64[]; fd_vals = Float64[]
    q10_vals = Float64[]; q90_vals = Float64[]

    for _ in 1:nsamp_epr
        SC.step_many!(sim.state, sim.lowlevel_integrator, dt, stride_epr; compute_energy=false)
        fe = sample_fodor_midpoint_sr(sim, gamma, D_a, tau, dt, eps_sr, sigma)
        phi_loc = local_packing_fractions(fe.rx, fe.ry, L, L; R_loc=3.5)
        st_phi  = summarize_phi_loc(phi_loc)

        push!(s_vals, fe.s_fodor)
        push!(f2_vals, fe.f2_mean)
        push!(tkin_vals, fe.tkin_ratio)
        push!(pstd_vals, st_phi.phi_std)
        push!(bc_vals, st_phi.bc)
        push!(fd_vals, st_phi.f_dense)
        push!(q10_vals, st_phi.q10)
        push!(q90_vals, st_phi.q90)
    end

    return (;
        S, gsd_written,
        s_vals, f2_vals, tkin_vals, pstd_vals, bc_vals, fd_vals, q10_vals, q90_vals,
        bs_s    = block_stats(s_vals; nblocks=8),
        bs_taus = block_stats(tau .* s_vals; nblocks=8),
        bs_tkin = block_stats(tkin_vals; nblocks=8),
        bs_pstd = block_stats(pstd_vals; nblocks=8),
        bs_bc   = block_stats(bc_vals; nblocks=8),
        bs_fd   = block_stats(fd_vals; nblocks=8),
        bs_q10  = block_stats(q10_vals; nblocks=8),
        bs_q90  = block_stats(q90_vals; nblocks=8),
    )
end

function run_part_a_aoup_sweep()
    println("\n--- Part A: 2D AOUP Persistence Sweep (MIPS & Fodor et al. 2016 EPR) ---")
    N      = FAST ? 400 : 2000
    phi    = 0.58
    sigma  = 1.0
    eps_sr = 100.0
    gamma  = 1.0
    D_a    = 8.0

    cfg = hex_random_2d(N, sigma, phi; T=Float64, rng=MersenneTwister(42))
    L   = cfg.box[1]

    # (tau, dt, n_eq, gsd_tag)
    schedule = FAST ? [
        (0.003, 1.5e-4,  4_000, ""),
        (0.050, 5.0e-4,  6_000, "homog"),
        (1.500, 1.5e-3, 10_000, "mid"),
        (40.00, 1.5e-3, 25_000, ""),
        (160.0, 1.5e-3, 45_000, "mips"),
    ] : [
        (0.001, 1.0e-4,  15_000, ""),
        (0.003, 1.5e-4,  15_000, ""),
        (0.010, 2.5e-4,  15_000, ""),
        (0.050, 5.0e-4,  20_000, "homog"),
        (0.250, 1.0e-3,  20_000, ""),
        (1.500, 1.5e-3,  25_000, ""),
        (10.00, 1.5e-3,  50_000, "mid"),
        (40.00, 1.5e-3, 140_000, ""),
        (120.0, 1.5e-3, 220_000, ""),
        (200.0, 1.5e-3, 280_000, "mips"),
    ]

    nsamp_epr   = FAST ? 24 : 64
    nframes_gsd = FAST ? 8  : 16

    block_rows   = Vector{Vector{String}}()
    summary_rows = Vector{Vector{String}}()
    dt_conv_rows = Vector{Vector{String}}()
    gsd_counts   = Dict{String,Int}()

    for (idx_t, (tau, dt, n_eq, gsd_tag)) in enumerate(schedule)
        t0 = time()
        Pe = sqrt(2.0 * D_a * tau) / sigma
        stride_epr = max(25, min(300, n_eq ÷ max(nsamp_epr, 1)))

        res = run_aoup_point(cfg, N, L, gamma, D_a, eps_sr, sigma, tau, dt,
                             n_eq, nsamp_epr, stride_epr;
                             gsd_tag=gsd_tag, nframes_gsd=nframes_gsd,
                             seed=UInt64(2000 + idx_t))
        if res.gsd_written > 0
            gsd_counts[gsd_tag] = res.gsd_written
        end

        for k in 1:nsamp_epr
            push!(block_rows, [
                @sprintf("%.6g", tau),
                string(k),
                @sprintf("%.6e", res.s_vals[k]),
                @sprintf("%.6e", tau * res.s_vals[k]),
                @sprintf("%.6f", res.tkin_vals[k]),
                @sprintf("%.6e", res.f2_vals[k]),
                @sprintf("%.6f", res.pstd_vals[k]),
                @sprintf("%.6f", res.bc_vals[k]),
                @sprintf("%.6f", res.fd_vals[k]),
                @sprintf("%.6f", res.q10_vals[k]),
                @sprintf("%.6f", res.q90_vals[k]),
            ])
        end

        el = time() - t0
        @printf("  [A] tau=%7.3f Pe=%5.1f dt=%.1e (%.1fs): pstd=%.3f BC=%.3f [%.2f,%.2f] s_Fod=%+.3e±%.1e tau*s=%+.2e Tkin/Ta=%.4f\n",
                tau, Pe, dt, el, res.bs_pstd.mean, res.bs_bc.mean, res.bs_q10.mean, res.bs_q90.mean,
                res.bs_s.mean, res.bs_s.sem, res.bs_taus.mean, res.bs_tkin.mean)

        push!(summary_rows, [
            @sprintf("%.6g", tau),
            @sprintf("%.4f", Pe),
            @sprintf("%.6e", dt),
            @sprintf("%.6e", res.S),
            gsd_tag,
            @sprintf("%.6e", res.bs_s.mean),    @sprintf("%.6e", res.bs_s.sem),
            @sprintf("%.6e", res.bs_taus.mean), @sprintf("%.6e", res.bs_taus.sem),
            @sprintf("%.6f", res.bs_tkin.mean), @sprintf("%.6f", res.bs_tkin.sem),
            @sprintf("%.6f", res.bs_pstd.mean), @sprintf("%.6f", res.bs_pstd.sem),
            @sprintf("%.6f", res.bs_bc.mean),   @sprintf("%.6f", res.bs_bc.sem),
            @sprintf("%.6f", res.bs_fd.mean),   @sprintf("%.6f", res.bs_fd.sem),
            @sprintf("%.6f", res.bs_q10.mean),  @sprintf("%.6f", res.bs_q90.mean),
            @sprintf("%.2f", el),
        ])

        # Discretization convergence audit at smallest tau (where dt/tau is largest):
        # repeat at dt/2 with identical physical equilibration and sampling intervals.
        if idx_t == 1
            push!(dt_conv_rows, [
                @sprintf("%.6g", tau), @sprintf("%.6e", dt), @sprintf("%.4f", dt / tau),
                @sprintf("%.6e", res.bs_s.mean),    @sprintf("%.6e", res.bs_s.sem),
                @sprintf("%.6f", res.bs_tkin.mean), @sprintf("%.6f", res.bs_tkin.sem),
                @sprintf("%.6f", res.bs_pstd.mean), @sprintf("%.6f", res.bs_pstd.sem),
            ])
            t_dt = time()
            dt_half = 0.5 * dt
            res_half = run_aoup_point(cfg, N, L, gamma, D_a, eps_sr, sigma, tau, dt_half,
                                      2 * n_eq, nsamp_epr, 2 * stride_epr;
                                      seed=UInt64(2501))
            push!(dt_conv_rows, [
                @sprintf("%.6g", tau), @sprintf("%.6e", dt_half), @sprintf("%.4f", dt_half / tau),
                @sprintf("%.6e", res_half.bs_s.mean),    @sprintf("%.6e", res_half.bs_s.sem),
                @sprintf("%.6f", res_half.bs_tkin.mean), @sprintf("%.6f", res_half.bs_tkin.sem),
                @sprintf("%.6f", res_half.bs_pstd.mean), @sprintf("%.6f", res_half.bs_pstd.sem),
            ])
            @printf("  [A-dt/2] tau=%7.3f dt=%.1e (dt/tau=%.3f, %.1fs): s_Fod=%+.3e±%.1e Tkin/Ta=%.4f±%.4f (coarse: %.4f±%.4f)\n",
                    tau, dt_half, dt_half / tau, time() - t_dt,
                    res_half.bs_s.mean, res_half.bs_s.sem,
                    res_half.bs_tkin.mean, res_half.bs_tkin.sem,
                    res.bs_tkin.mean, res.bs_tkin.sem)
        end
    end

    write_csv(
        joinpath(OUT_DIR, "aoup_tau_blocks.csv"),
        ["tau", "sample", "s_fodor", "tau_s_fodor", "tkin_ratio", "f2_mean",
         "phi_std", "bc", "f_dense", "q10", "q90"],
        block_rows,
    )
    write_csv(
        joinpath(OUT_DIR, "aoup_tau_summary.csv"),
        ["tau", "Pe", "dt", "noise_scale", "gsd_tag",
         "s_fodor_mean", "s_fodor_sem", "tau_s_mean", "tau_s_sem",
         "tkin_mean", "tkin_sem", "phi_std_mean", "phi_std_sem",
         "bc_mean", "bc_sem", "f_dense_mean", "f_dense_sem",
         "q10_mean", "q90_mean", "wall_s"],
        summary_rows,
    )
    write_csv(
        joinpath(OUT_DIR, "aoup_dt_convergence.csv"),
        ["tau", "dt", "dt_over_tau",
         "s_fodor_mean", "s_fodor_sem", "tkin_mean", "tkin_sem",
         "phi_std_mean", "phi_std_sem"],
        dt_conv_rows,
    )

    return (; N, phi, L, gamma, D_a, eps_sr, sigma, gsd_counts)
end

# ------------------------------------------------------------------------------
# PART B: Two-Temperature Binary 2D Purely Repulsive WCA Mixture
#         (Weber, Weber & Frey 2016, PRL 116, 058301)
#         + BathExchangeObservable + CollisionObservable + GSD Checkpoint Restart
# ------------------------------------------------------------------------------

function build_twot_sim(sys::ParticleSystem, T_C::Float64, T_H::Float64,
                        gamma::Float64, dt::Float64, sigma::Float64;
                        gsd_path::Union{Nothing,String}=nothing,
                        gsd_every::Int=1000,
                        seed::UInt64=UInt64(3000))
    cold = Group(:cold, TypeSelection(:C))
    hot  = Group(:hot, TypeSelection(:H))
    allp = Group(:all, AllSelection())

    t_all  = ThermodynamicObservable(allp; name=:all)
    t_cold = ThermodynamicObservable(cold; name=:cold)
    t_hot  = ThermodynamicObservable(hot; name=:hot)
    bath   = BathExchangeObservable(name=:bath)
    coll   = CollisionObservable(name=:collisions)

    writers = Any[]
    if gsd_path !== nothing
        push!(writers, GSDWriter(gsd_path; every=gsd_every, group=allp,
                                 write_start=false, mode=:replace, diameter=sigma))
    end

    # Purely repulsive WCA (r_c = 2^(1/6) sigma, shifted to zero at r_c)
    sim = Simulation(
        sys;
        groups=Groups(cold, hot, allp),
        integrator=Integrator(
            dt=dt,
            scheme=BAOAB(track_thermo=true),
            forces=[WCA(epsilon=1.0, sigma=sigma,
                        pairs=:neighborlist,
                        neighborlist=CellList(buffer=0.45, capacity=48, rebuild_interval=10))],
            methods=[
                Langevin(cold; gamma=gamma, kT=T_C),
                Langevin(hot; gamma=gamma, kT=T_H),
            ],
        ),
        observables=[t_all, t_cold, t_hot, bath, coll],
        writers=writers,
        seed=seed,
        precision=Float64,
    )
    prepare!(sim)
    return (; sim, t_all, t_cold, t_hot, bath, coll)
end

function sample_twot_blocks!(block_rows::Vector{Vector{String}}, bundle, stage_label::String,
                             ratio::Float64, T_C::Float64, T_H::Float64,
                             dt::Float64, nblocks::Int, block_steps::Int,
                             t_offset::Float64, L::Float64)
    sim = bundle.sim
    st  = sim.state
    block_time = block_steps * dt
    t_cur = t_offset

    for b in 1:nblocks
        reset_observables!(sim)
        run!(sim, Stage(:production, steps=block_steps; progress=false))
        t_cur += block_time
        SC._engine_boundary!(st.engine, st)

        da   = WF.sample_observable(sim, bundle.t_all;  fields=[:temperature, :kinetic_energy, :potential_energy])
        dc   = WF.sample_observable(sim, bundle.t_cold; fields=[:temperature, :kinetic_energy])
        dh   = WF.sample_observable(sim, bundle.t_hot;  fields=[:temperature, :kinetic_energy])
        db   = WF.sample_observable(sim, bundle.bath;   fields=[:heat, :entropy, :entropy_production_rate])
        dcol = WF.sample_observable(sim, bundle.coll;   fields=[:pair_rates])

        # Species-resolved bath heat flow from the same BAOAB st.dq accumulator
        # (sgn = -1 -> heat transferred from particles to bath = -dq * dt)
        dq_h  = Float64.(Array(st.dq))
        tid_h = Int32.(Array(st.typeid))
        qdot_cold = -sum(dq_h[tid_h .== Int32(1)]) * dt / block_time
        qdot_hot  = -sum(dq_h[tid_h .== Int32(2)]) * dt / block_time
        qdot_net  = db.heat / block_time
        sdot_obs  = db.entropy_production_rate
        sdot_man  = qdot_cold / T_C + qdot_hot / T_H

        g_cc = get(dcol.pair_rates, :C_C, 0.0)
        g_ch = get(dcol.pair_rates, :C_H, 0.0)
        g_hh = get(dcol.pair_rates, :H_H, 0.0)

        rx = Float64.(Array(st.rx))
        ry = Float64.(Array(st.ry))
        op = twot_structural_metrics(rx, ry, tid_h, L, L; r_nn=1.5, r_hex=1.38, R_loc=2.0, R_comp=3.5)

        push!(block_rows, [
            stage_label,
            @sprintf("%.1f", ratio),
            string(b),
            @sprintf("%.4f", t_cur),
            @sprintf("%.6f", dc.temperature),
            @sprintf("%.6f", dh.temperature),
            @sprintf("%.6f", da.temperature),
            @sprintf("%.6e", qdot_cold),
            @sprintf("%.6e", qdot_hot),
            @sprintf("%.6e", qdot_net),
            @sprintf("%.6e", sdot_obs),
            @sprintf("%.6e", sdot_man),
            @sprintf("%.6f", op.f_like),
            @sprintf("%.6f", op.f_like_C),
            @sprintf("%.6f", op.comp_std),
            @sprintf("%.6f", op.scc_kmin),
            @sprintf("%.6f", op.phi_loc_C),
            @sprintf("%.6f", op.phi_loc_H),
            @sprintf("%.6f", op.psi6_C),
            @sprintf("%.6f", op.psi6_H),
            @sprintf("%.6f", op.Psi6_global),
            @sprintf("%.4f", g_cc),
            @sprintf("%.4f", g_ch),
            @sprintf("%.4f", g_hh),
        ])
    end
    return t_cur
end

function run_part_b_twot_mixture()
    println("\n--- Part B: Two-Temperature Binary 2D WCA Mixture (Weber, Weber & Frey 2016 PRL 116, 058301) ---")
    # Purely repulsive 2D WCA disks (r_c = 2^(1/6) sigma, zero attraction) in the dense
    # isotropic fluid phase: phi = 0.52 (rho = 0.662, WCA-cutoff area fraction phi_WCA = 0.655),
    # T_C = 0.05 (effective diameter d_eff ~ 1.085 sigma -> phi_eff ~ 0.612 < 0.70 freezing),
    # strong Langevin damping gamma = 20.0 approaching Weber, Weber & Frey's overdamped limit.
    N     = FAST ? 400 : 2000
    phi   = 0.52
    sigma = 1.0
    rcut  = sigma * 2.0^(1.0 / 6.0)
    T_C   = 0.05
    gamma = 20.0

    cfg = hex_random_2d(N, sigma, phi; T=Float64, rng=MersenneTwister(123))
    L   = cfg.box[1]
    tids = vcat(fill(Int32(1), N ÷ 2), fill(Int32(2), N - N ÷ 2))
    shuffle!(MersenneTwister(456), tids)

    ratios       = [1.0, 5.0, 20.0, 50.0, 80.0]
    ratio_hi     = ratios[end]
    nblocks_prod = FAST ? 6    : 16
    t_block_neq  = FAST ? 10.0 : 20.0
    t_block_eq   = FAST ? 40.0 : 100.0

    block_rows   = Vector{Vector{String}}()
    restart_rows = Vector{Vector{String}}()
    stage1_time  = nblocks_prod * t_block_neq
    stage2_time  = nblocks_prod * t_block_neq

    for (idx_r, ratio) in enumerate(ratios)
        t0 = time()
        T_H = T_C * ratio
        # Scale dt down at high T_H so steep WCA collisions stay numerically stable
        dt = if T_H >= 3.5
            0.0020
        elseif T_H >= 2.0
            0.0025
        elseif T_H >= 0.8
            0.0030
        elseif T_H >= 0.2
            0.0040
        else
            0.0050
        end
        t_eq_r = if FAST
            ratio >= 50.0 ? 900.0 : 600.0
        else
            ratio >= 50.0 ? 2400.0 : 2000.0
        end
        t_blk_r     = ratio == 1.0 ? t_block_eq : t_block_neq
        n_eq        = round(Int, t_eq_r / dt)
        block_steps = round(Int, t_blk_r / dt)

        sys = ParticleSystem(cfg; types=[:C, :H], typeids=tids, masses=Dict(:C => 1.0, :H => 1.0))

        gsd_path = if ratio == 1.0
            joinpath(OUT_DIR, "twot_eq.gsd")
        elseif ratio == ratio_hi
            joinpath(OUT_DIR, "twot_stage1.gsd")
        else
            nothing
        end

        bundle = build_twot_sim(sys, T_C, T_H, gamma, dt, sigma;
                                gsd_path=gsd_path, gsd_every=block_steps,
                                seed=UInt64(3100 + idx_r))

        # Equilibrate to steady state via GPU-batched step_many! (no equilibration GSD frames)
        SC.step_many!(bundle.sim.state, bundle.sim.lowlevel_integrator, dt, n_eq; compute_energy=false)
        reset_step!(bundle.sim, 0)
        reset_observables!(bundle.sim)

        stage_lbl = ratio == ratio_hi ? "stage1" : "prod"
        sample_twot_blocks!(block_rows, bundle, stage_lbl, ratio, T_C, T_H,
                            dt, nblocks_prod, block_steps, 0.0, L)

        # Print live summary of this ratio
        sub_idx = findall(r -> r[1] == stage_lbl && parse(Float64, r[2]) == ratio, block_rows)
        fl_m  = mean(parse(Float64, block_rows[i][13]) for i in sub_idx)
        phC_m = mean(parse(Float64, block_rows[i][17]) for i in sub_idx)
        phH_m = mean(parse(Float64, block_rows[i][18]) for i in sub_idx)
        psC_m = mean(parse(Float64, block_rows[i][19]) for i in sub_idx)
        psH_m = mean(parse(Float64, block_rows[i][20]) for i in sub_idx)
        P6_m  = mean(parse(Float64, block_rows[i][21]) for i in sub_idx)
        tc_m  = mean(parse(Float64, block_rows[i][5])  for i in sub_idx)
        th_m  = mean(parse(Float64, block_rows[i][6])  for i in sub_idx)
        sd_m  = mean(parse(Float64, block_rows[i][11]) for i in sub_idx)
        @printf("  [B] TH/TC=%4.1f dt=%.4f (%.1fs): f_like=%.3f phiC=%.3f phiH=%.3f psi6C=%.3f psi6H=%.3f |Psi6|=%.3f TC_k=%.3f TH_k=%.3f Sdot=%.1f\n",
                ratio, dt, time() - t0, fl_m, phC_m, phH_m, psC_m, psH_m, P6_m, tc_m, th_m, sd_m)

        # Checkpoint restart verification at highest temperature contrast
        if ratio == ratio_hi
            t1 = time()
            st1 = bundle.sim.state
            SC._engine_boundary!(st1.engine, st1)
            rx_end  = read_unpermuted(st1, st1.rx)
            ry_end  = read_unpermuted(st1, st1.ry)
            vx_end  = read_unpermuted(st1, st1.vx)
            vy_end  = read_unpermuted(st1, st1.vy)
            tid_end = read_unpermuted_i32(st1, st1.typeid)
            step_end = st1.step

            # Reload checkpoint from GSD via ParticleSystem.from_gsd
            sys_res = ParticleSystem.from_gsd(gsd_path)
            max_dr = maximum(hypot(mic(Float64(sys_res.positions[i][1]) - rx_end[i], L),
                                   mic(Float64(sys_res.positions[i][2]) - ry_end[i], L)) for i in 1:N)
            max_dv = maximum(hypot(Float64(sys_res.velocities[i][1]) - vx_end[i],
                                   Float64(sys_res.velocities[i][2]) - vy_end[i]) for i in 1:N)
            tid_mismatch = count(i -> sys_res.typeids[i] != tid_end[i], 1:N)
            box_err = max(abs(Float64(sys_res.box[1]) - L), abs(Float64(sys_res.box[2]) - L))
            step_loaded = Int(get(sys_res.metadata, :step, -1))

            @printf("  [B-RESTART] from_gsd: N=%d step=%d (ref %d) max|dr|=%.3e max|dv|=%.3e tid_err=%d box_err=%.3e\n",
                    length(sys_res), step_loaded, step_end, max_dr, max_dv, tid_mismatch, box_err)

            push!(restart_rows, ["N_loaded",       string(length(sys_res))])
            push!(restart_rows, ["step_stage1",    string(step_end)])
            push!(restart_rows, ["step_loaded",    string(step_loaded)])
            push!(restart_rows, ["max_dr",         @sprintf("%.6e", max_dr)])
            push!(restart_rows, ["max_dv",         @sprintf("%.6e", max_dv)])
            push!(restart_rows, ["tid_mismatches", string(tid_mismatch)])
            push!(restart_rows, ["box_err",        @sprintf("%.6e", box_err)])

            # Continue into Stage 2 with a fresh Simulation built from sys_res
            stage2_gsd = joinpath(OUT_DIR, "twot_stage2.gsd")
            bundle2 = build_twot_sim(sys_res, T_C, T_H, gamma, dt, sigma;
                                     gsd_path=stage2_gsd, gsd_every=block_steps,
                                     seed=UInt64(3200))
            sample_twot_blocks!(block_rows, bundle2, "stage2", ratio, T_C, T_H,
                                dt, nblocks_prod, block_steps, stage1_time, L)

            sub2 = findall(r -> r[1] == "stage2", block_rows)
            fl2 = mean(parse(Float64, block_rows[i][13]) for i in sub2)
            sd2 = mean(parse(Float64, block_rows[i][11]) for i in sub2)
            tc2 = mean(parse(Float64, block_rows[i][5])  for i in sub2)
            th2 = mean(parse(Float64, block_rows[i][6])  for i in sub2)
            @printf("  [B-STAGE2]  TH/TC=%4.1f (%.1fs): f_like=%.3f TC_k=%.3f TH_k=%.3f Sdot=%.1f\n",
                    ratio, time() - t1, fl2, tc2, th2, sd2)
        end
    end

    write_csv(
        joinpath(OUT_DIR, "twot_blocks.csv"),
        ["stage", "ratio", "block", "time",
         "T_kin_C", "T_kin_H", "T_kin_all",
         "Qdot_C", "Qdot_H", "Qdot_net",
         "Sdot_obs", "Sdot_manual",
         "f_like", "f_like_C", "comp_std", "S_CC",
         "phi_loc_C", "phi_loc_H", "psi6_C", "psi6_H", "Psi6_global",
         "rate_CC", "rate_CH", "rate_HH"],
        block_rows,
    )
    write_csv(
        joinpath(OUT_DIR, "twot_restart_audit.csv"),
        ["metric", "value"],
        restart_rows,
    )

    return (; N, phi, L, T_C, gamma, sigma, rcut, ratio_hi, nblocks_prod, stage1_time, stage2_time)
end

function main()
    t_start = time()
    gpu_name = CUDA.functional() ? CUDA.name(CUDA.device()) : "CPU"
    println("========================================================================")
    @printf("Tutorial T11: Active Matter (AOUPs) & Two-Temperature Binary Mixtures\n")
    @printf("  Mode: %s | Device: %s | Out: %s\n", FAST ? "FAST SMOKE" : "PRODUCTION", gpu_name, OUT_DIR)
    println("========================================================================")

    run_part_a0_msd_calibration()
    t_a_start = time()
    info_a = run_part_a_aoup_sweep()
    wall_a = time() - t_a_start

    t_b_start = time()
    info_b = run_part_b_twot_mixture()
    wall_b = time() - t_b_start

    wall_tot = time() - t_start
    meta_rows = [
        ["fast",             string(FAST)],
        ["gpu_name",         gpu_name],
        ["aoup_N",           string(info_a.N)],
        ["aoup_phi",         @sprintf("%.4f", info_a.phi)],
        ["aoup_L",           @sprintf("%.6f", info_a.L)],
        ["aoup_gamma",       @sprintf("%.4f", info_a.gamma)],
        ["aoup_Da",          @sprintf("%.4f", info_a.D_a)],
        ["aoup_eps",         @sprintf("%.4f", info_a.eps_sr)],
        ["aoup_sigma",       @sprintf("%.4f", info_a.sigma)],
        ["aoup_gsd_nframes", string(get(info_a.gsd_counts, "mips", 0))],
        ["twot_potential",   "WCA"],
        ["twot_N",           string(info_b.N)],
        ["twot_phi",         @sprintf("%.4f", info_b.phi)],
        ["twot_L",           @sprintf("%.6f", info_b.L)],
        ["twot_TC",          @sprintf("%.4f", info_b.T_C)],
        ["twot_gamma",       @sprintf("%.4f", info_b.gamma)],
        ["twot_sigma",       @sprintf("%.4f", info_b.sigma)],
        ["twot_rcut",        @sprintf("%.6f", info_b.rcut)],
        ["twot_ratio_hi",    @sprintf("%.1f", info_b.ratio_hi)],
        ["twot_nblocks",     string(info_b.nblocks_prod)],
        ["twot_stage1_time", @sprintf("%.4f", info_b.stage1_time)],
        ["twot_stage2_time", @sprintf("%.4f", info_b.stage2_time)],
        ["wall_partA_s",     @sprintf("%.2f", wall_a)],
        ["wall_partB_s",     @sprintf("%.2f", wall_b)],
        ["wall_total_s",     @sprintf("%.2f", wall_tot)],
    ]
    write_csv(joinpath(OUT_DIR, "metadata.csv"), ["key", "value"], meta_rows)

    println("========================================================================")
    @printf("Tutorial T11 run.jl completed in %.1f s (Part A: %.1f s, Part B: %.1f s)\n",
            wall_tot, wall_a, wall_b)
    println("========================================================================")
end

main()
