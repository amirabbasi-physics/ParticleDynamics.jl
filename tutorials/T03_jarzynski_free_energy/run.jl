#!/usr/bin/env julia
# Tutorial T03: Nonequilibrium Work & Free Energy Reconstruction via the Jarzynski Equality
#
# Showcases ParticleDynamics v1.0.0:
# - Custom native-Julia GPU-capturable AbstractExternalPotential
#   (`external_force_mode = :replace`, `is_device_capturable = true`,
#   `needs_neighbor_list = false`, `enqueue_external_forces!`, `external_energy`,
#   `external_fingerprint`)
# - Zero-host-callback time-dependent pulling protocol driven directly by the
#   device step counter `run.neighbors.state[NL.DN_STEP]` inside CUDA graphs
# - Massive GPU parallelization: M independent non-interacting trajectories run
#   simultaneously in a single ParticleDynamics Simulation
# - BAOAB Langevin dynamics (Float64) with on-the-fly work (W) and bath heat (dq)
#   tracking for discrete-time shadow-work auditing (Sivak, Chodera & Crooks 2013),
#   Jarzynski equality (1997), and Hummer–Szabo (2001) equilibrium PMF reconstruction.
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T03_jarzynski_free_energy/run.jl
#   julia --project tutorials/T03_jarzynski_free_energy/run.jl

include(joinpath(@__DIR__, "..", "_common.jl"))

using CUDA
using ParticleDynamics
using Random

const SC = ParticleDynamics.SimulationCore
const DE = ParticleDynamics.DeviceEngine
const NL = ParticleDynamics.NeighborLists

# ----------------------------------------------------------------------------
# 1. Custom GPU-Capturable External Potential:
#    Asymmetric Double Well + Linearly Moving Harmonic Optical Trap
#    V(x, t) = Eb * ((x/a)^2 - 1)^2 - c * (x/a) + 0.5 * k_trap * (x - lambda(t))^2
# ----------------------------------------------------------------------------

struct MovingTrapDoubleWell{T<:AbstractFloat} <: AbstractExternalPotential
    Eb::T
    a::T
    c::T
    k_trap::T
    lambda0::T
    lambda1::T
    step_start::Int64
    n_pull::Int64
    # Device-resident per-trajectory work accumulators & energy scratch (zero host syncs!)
    work::CuVector{T}
    x_prev::CuVector{T}
    e_scratch::CuVector{T}
    last_step::CuVector{Int64}
    # Host diagnostic counter: verifies zero host callbacks during step_many!
    enqueue_calls::Base.RefValue{Int}
end

function MovingTrapDoubleWell(::Type{T}, M::Integer;
                              Eb::Real=4.0, a::Real=1.0, c::Real=1.2,
                              k_trap::Real=8.0, lambda0::Real=-1.5, lambda1::Real=1.5,
                              step_start::Integer=0, n_pull::Integer=1000) where {T<:AbstractFloat}
    return MovingTrapDoubleWell{T}(
        T(Eb), T(a), T(c), T(k_trap), T(lambda0), T(lambda1),
        Int64(step_start), Int64(n_pull),
        CUDA.zeros(T, Int(M)),
        CUDA.zeros(T, Int(M)),
        CUDA.zeros(T, Int(M)),
        CuArray(Int64[0]),
        Ref(0),
    )
end

ParticleDynamics.external_force_mode(::MovingTrapDoubleWell) = :replace
ParticleDynamics.is_device_capturable(::MovingTrapDoubleWell) = true
ParticleDynamics.needs_neighbor_list(::MovingTrapDoubleWell) = false
ParticleDynamics.provides_virial(::MovingTrapDoubleWell) = false
ParticleDynamics.external_fingerprint(p::MovingTrapDoubleWell) = (
    typeof(p), p.Eb, p.a, p.c, p.k_trap, p.lambda0, p.lambda1,
    p.step_start, p.n_pull,
    pointer(p.work), pointer(p.x_prev), pointer(p.last_step),
)

@inline function _protocol_lambda(s::Int64, step_start::Int64, n_pull::Int64,
                                  lambda0::T, lambda1::T) where {T<:AbstractFloat}
    if s <= step_start || n_pull <= 0
        return lambda0
    elseif s >= step_start + n_pull
        return lambda1
    else
        frac = T(s - step_start) / T(n_pull)
        return muladd(frac, lambda1 - lambda0, lambda0)
    end
end

function _moving_trap_dw_kernel!(
    r::NTuple{D,<:CuDeviceVector{T}},
    f::NTuple{D,<:CuDeviceVector{T}},
    energy::CuDeviceVector{T},
    state::CuDeviceVector{Int64},
    work::CuDeviceVector{T},
    x_prev::CuDeviceVector{T},
    last_step::CuDeviceVector{Int64},
    Eb::T, inv_a::T, c::T, k_trap::T,
    lambda0::T, lambda1::T, step_start::Int64, n_pull::Int64,
    ::Val{E},
) where {D,T,E}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(r[1]) && return nothing
    @inbounds begin
        s = state[NL.DN_STEP]
        prev_s = last_step[1]
        lam = _protocol_lambda(s, step_start, n_pull, lambda0, lambda1)

        x = r[1][i]
        u = x * inv_a
        u2m1 = u * u - one(T)

        # Conservative force: F_x = -dU0/dx - k_trap*(x - lam), F_y = F_z = 0
        f[1][i] = (-T(4) * Eb * u * u2m1 + c) * inv_a - k_trap * (x - lam)
        f[2][i] = zero(T)
        if D == 3
            f[3][i] = zero(T)
        end

        if E
            dx_trap = x - lam
            energy[i] = Eb * u2m1 * u2m1 - c * u + T(0.5) * k_trap * dx_trap * dx_trap
        end

        # Time-centered trapezoidal Jarzynski work increment (matches BAOAB B1/B2 symmetry):
        #   dW_n = 0.5 * [dV/dlam(x_{n-1}, lam_{n-1}) + dV/dlam(x_n, lam_n)] * (lam_n - lam_{n-1})
        #        = -k_trap * (0.5*(x_{n-1} + x_n) - 0.5*(lam_{n-1} + lam_n)) * (lam_n - lam_{n-1})
        if s <= step_start
            x_prev[i] = x
        elseif s > prev_s && s <= step_start + n_pull
            lam_old = _protocol_lambda(prev_s, step_start, n_pull, lambda0, lambda1)
            dlam = lam - lam_old
            x_mid = T(0.5) * (x_prev[i] + x)
            lam_mid = T(0.5) * (lam_old + lam)
            work[i] += -k_trap * (x_mid - lam_mid) * dlam
            x_prev[i] = x
        end
    end
    return nothing
end

function _advance_last_step_kernel!(state::CuDeviceVector{Int64}, last_step::CuDeviceVector{Int64})
    if threadIdx().x == 1 && blockIdx().x == 1
        @inbounds begin
            s = state[NL.DN_STEP]
            if s > last_step[1]
                last_step[1] = s
            end
        end
    end
    return nothing
end

function ParticleDynamics.enqueue_external_forces!(
    p::MovingTrapDoubleWell{T}, run, energy::Bool, virial::Bool,
) where {T}
    p.enqueue_calls[] += 1
    N = length(run.r[1])
    ws = run.neighbors
    inv_a = inv(p.a)
    @cuda threads=256 blocks=cld(N, 256) NL._device_if_valid!(
        ws.state, _moving_trap_dw_kernel!,
        run.r, run.f, run.energy, ws.state,
        p.work, p.x_prev, p.last_step,
        p.Eb, inv_a, p.c, p.k_trap,
        p.lambda0, p.lambda1, p.step_start, p.n_pull,
        energy ? Val(true) : Val(false),
    )
    @cuda threads=1 blocks=1 NL._device_if_valid!(
        ws.state, _advance_last_step_kernel!, ws.state, p.last_step,
    )
    return nothing
end

function _moving_trap_energy_kernel!(
    out::CuDeviceVector{T},
    rx::CuDeviceVector{T},
    Eb::T, inv_a::T, c::T, k_trap::T, lam::T,
) where {T}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(rx) && return nothing
    @inbounds begin
        x = rx[i]
        u = x * inv_a
        u2m1 = u * u - one(T)
        dx = x - lam
        out[i] = Eb * u2m1 * u2m1 - c * u + T(0.5) * k_trap * dx * dx
    end
    return nothing
end

function ParticleDynamics.external_energy(p::MovingTrapDoubleWell{T}, st::SimulationState{T}) where {T}
    lam = _protocol_lambda(Int64(st.step), p.step_start, p.n_pull, p.lambda0, p.lambda1)
    N = length(st.rx)
    @cuda threads=256 blocks=cld(N, 256) _moving_trap_energy_kernel!(
        p.e_scratch, st.rx, p.Eb, inv(p.a), p.c, p.k_trap, lam,
    )
    return sum(Float64, Array(p.e_scratch))
end

# ----------------------------------------------------------------------------
# 2. Helper Utilities
# ----------------------------------------------------------------------------

function build_replica_positions(M::Int, x0::Float64, Lx::Float64, Ly::Float64, Lz::Float64)
    ny = ceil(Int, sqrt(M))
    nz = cld(M, ny)
    dy = Ly / ny
    dz = Lz / nz
    pos = Vector{NTuple{3,Float64}}(undef, M)
    idx = 0
    for iy in 0:(ny - 1), iz in 0:(nz - 1)
        idx >= M && break
        idx += 1
        y = (iy + 0.5) * dy - 0.5 * Ly
        z = (iz + 0.5) * dz - 0.5 * Lz
        pos[idx] = (x0, y, z)
    end
    return pos
end

function log_mean_exp_neg(W::AbstractVector{Float64}, beta::Float64)
    wmin = minimum(W)
    s = 0.0
    @inbounds for w in W
        s += exp(-beta * (w - wmin))
    end
    return log(s / length(W)) - beta * wmin
end

# ----------------------------------------------------------------------------
# 3. Single Pulling-Speed GPU Experiment
# ----------------------------------------------------------------------------

function run_pulling_speed(;
    name::String,
    tau::Float64,
    M::Int,
    n_blocks::Int,
    n_equil::Int,
    n_frames::Int,
    Eb::Float64,
    a::Float64,
    c::Float64,
    k_trap::Float64,
    lambda0::Float64,
    lambda1::Float64,
    gamma::Float64,
    kT::Float64,
    dt::Float64,
    box::NTuple{3,Float64},
    x_edges::Vector{Float64},
    seed::Int,
)
    beta = 1.0 / kT
    n_pull = Int(round(tau / dt))
    # Ensure exact divisibility by n_frames for uniform Hummer–Szabo time slices
    n_pull = n_frames * max(1, Int(round(n_pull / n_frames)))
    stride = n_pull ÷ n_frames
    tau_eff = n_pull * dt
    velocity = (lambda1 - lambda0) / tau_eff

    Lx, Ly, Lz = box
    positions = build_replica_positions(M, -1.1, Lx, Ly, Lz)
    system = ParticleSystem(
        positions;
        box=PeriodicBox(box),
        types=[:P],
        typeids=fill(Int32(1), M),
        masses=Dict(:P => 1.0),
    )

    pot = MovingTrapDoubleWell(
        Float64, M;
        Eb=Eb, a=a, c=c, k_trap=k_trap,
        lambda0=lambda0, lambda1=lambda1,
        step_start=n_equil, n_pull=n_pull,
    )

    # Pre-build O(M) cell-list SimulationState (avoids O(M^2) all-pairs build for nonbonded=:none
    # when scaling to M = 32,768 simultaneous trajectories) and pass it into the high-level Simulation.
    t_prep0 = time_ns()
    Random.seed!(seed)
    CUDA.seed!(UInt64(seed))
    st_init = build_simulation(;
        N=M, box=box,
        cutoff=1.0, skin=0.4, cap=Int32(64),
        nonbonded=:none, use_neighborlist=true,
        spatial_reorder=false,
        gamma=gamma, temperature=kT, dt=dt, mass=1.0,
        precision=:f64,
    )
    copyto!(st_init.rx, Float64[p[1] for p in positions])
    copyto!(st_init.ry, Float64[p[2] for p in positions])
    copyto!(st_init.rz, Float64[p[3] for p in positions])
    invalidate_forces!(st_init)

    all_particles = Group(:all, AllSelection())
    sim = Simulation(
        system;
        groups=Groups(all_particles),
        integrator=Integrator(
            dt=dt,
            scheme=BAOAB(track_thermo=true),
            forces=[ExternalPotentialForce(pot)],
            methods=[Langevin(all_particles; gamma=gamma, kT=kT)],
        ),
        observables=[
            ThermodynamicObservable(all_particles; name=:thermo),
            BathExchangeObservable(; name=:bath),
        ],
        precision=Float64,
        seed=seed,
        state=st_init,
    )

    prepare!(sim)
    t_prep_s = (time_ns() - t_prep0) / 1.0e9
    st = state(sim)
    spec = sim.lowlevel_integrator

    # Stage 1: Canonical equilibration in the initial trap at lambda = lambda0
    t_start = time_ns()
    run!(sim, Stage(:equilibration, steps=n_equil; progress=false))
    evaluate_configuration!(st, EvaluationRequest(energy=true))
    DE.synchronize_state!(st)
    t_eq_s = (time_ns() - t_start) / 1.0e9

    @assert st.step == n_equil "Expected st.step == $n_equil after equilibration, got $(st.step)"
    used_cuda_graph = (st.engine isa DE.StateEngine) && !(st.engine.plain isa DE.SplitStep) && !DE._host_forces(st.engine.run)
    @assert used_cuda_graph "MovingTrapDoubleWell must run inside DeviceEngine CUDA graphs!"

    # Initial energies E_0 = K_0 + V(x_0, lambda0) & reset bath heat accumulators
    Epot0 = Array(st.Epot)
    vx0 = Array(st.vx); vy0 = Array(st.vy); vz0 = Array(st.vz)
    Ekin0 = 0.5 .* (vx0 .^ 2 .+ vy0 .^ 2 .+ vz0 .^ 2)
    E0 = Epot0 .+ Ekin0

    # Verify external_energy hook matches total_potential_energy at lambda0
    ext_E0 = external_energy(pot, st)
    tot_E0 = total_potential_energy(st)
    ext_err0 = abs(ext_E0 - tot_E0) / max(abs(tot_E0), 1.0)

    reset_bath_exchange_accumulators!(st, spec)
    CUDA.synchronize()
    @assert maximum(abs, Array(pot.work)) == 0.0 "Work buffer must be zero before pulling"

    # Hummer–Szabo per-block accumulators (8 independent trajectory blocks)
    nbins = length(x_edges) - 1
    x_min = x_edges[1]; x_max = x_edges[end]
    dx = (x_max - x_min) / nbins
    xc = [x_min + (b - 0.5) * dx for b in 1:nbins]
    blen = M ÷ n_blocks

    hs_num = zeros(Float64, n_blocks, nbins)
    hs_den = zeros(Float64, n_blocks, nbins)

    # Time-dependent free-energy profile rows along lambda_m
    df_profile_rows = Vector{Any}(undef, n_frames + 1)

    function accumulate_snapshot!(frame_idx::Int, lam::Float64, x_host::Vector{Float64}, W_host::Vector{Float64})
        # Full-ensemble time-dependent Jarzynski estimate and mean work
        logZ_all = log_mean_exp_neg(W_host, beta)
        dF_all = -logZ_all / beta
        W_mean_all = mean(W_host)

        # Per-block Jarzynski estimates and Hummer–Szabo weighted histograms
        dF_blocks = Vector{Float64}(undef, n_blocks)
        for blk in 1:n_blocks
            i0 = (blk - 1) * blen + 1
            i1 = blk * blen
            W_blk = @view W_host[i0:i1]
            x_blk = @view x_host[i0:i1]
            wmin = minimum(W_blk)
            avg_w = 0.0
            @inbounds for j in 1:blen
                avg_w += exp(-beta * (W_blk[j] - wmin))
            end
            avg_w /= blen
            logZ_blk = log(avg_w) - beta * wmin
            dF_blocks[blk] = -logZ_blk / beta

            # Numerator: sum_m <delta(x - x(t_m)) e^{-beta W(t_m)}> / <e^{-beta W(t_m)}>
            inv_norm = 1.0 / (blen * dx * avg_w)
            @inbounds for j in 1:blen
                xj = x_blk[j]
                if xj >= x_min && xj < x_max
                    bin = Int(floor((xj - x_min) / dx)) + 1
                    if 1 <= bin <= nbins
                        hs_num[blk, bin] += exp(-beta * (W_blk[j] - wmin)) * inv_norm
                    end
                end
            end

            # Denominator: sum_m exp(-beta * u_bias(x, lam_m)) / <e^{-beta W(t_m)}>
            @inbounds for bin in 1:nbins
                ub = 0.5 * k_trap * (xc[bin] - lam)^2
                hs_den[blk, bin] += exp(-beta * ub - logZ_blk)
            end
        end

        dF_sem = std(dF_blocks) / sqrt(n_blocks)
        df_profile_rows[frame_idx] = (
            name, frame_idx - 1, lam, dF_all, dF_sem, W_mean_all,
        )
        return nothing
    end

    # Snapshot m = 0 (equilibrium at lambda0, W = 0)
    accumulate_snapshot!(1, lambda0, Array(st.rx), zeros(Float64, M))

    # Stage 2: Pulling protocol (1 hold step at DN_STEP=step_start + n_pull pulling steps)
    # Verify ZERO host callbacks inside enqueue_external_forces! throughout the entire pull!
    calls_before_pull = pot.enqueue_calls[]
    t_pull0 = time_ns()
    step!(st, spec, dt; compute_energy=false)

    for m in 1:n_frames
        if stride >= 2
            step_many!(st, spec, dt, stride; compute_energy=false)
        else
            step!(st, spec, dt; compute_energy=false)
        end
        DE.synchronize_state!(st)
        lam_m = lambda0 + (m / n_frames) * (lambda1 - lambda0)
        accumulate_snapshot!(m + 1, lam_m, Array(st.rx), Array(pot.work))
    end
    t_pull_s = (time_ns() - t_pull0) / 1.0e9
    calls_delta = pot.enqueue_calls[] - calls_before_pull

    # Final energy & heat evaluation at lambda1 (read-only on work buffer!)
    evaluate_configuration!(st, EvaluationRequest(energy=true))
    DE.synchronize_state!(st)
    ext_E1 = external_energy(pot, st)
    tot_E1 = total_potential_energy(st)
    ext_err1 = abs(ext_E1 - tot_E1) / max(abs(tot_E1), 1.0)
    ext_energy_err = max(ext_err0, ext_err1)

    Epot1 = Array(st.Epot)
    vx1 = Array(st.vx); vy1 = Array(st.vy); vz1 = Array(st.vz)
    Ekin1 = 0.5 .* (vx1 .^ 2 .+ vy1 .^ 2 .+ vz1 .^ 2)
    E1 = Epot1 .+ Ekin1
    dE = E1 .- E0

    W_final = Array(pot.work)
    Q_sys = Array(st.dq) .* dt
    obs_end = collect_step_observables(st, spec)
    bath_heat_per_particle = obs_end.bath_heat_total / M

    # Discrete-time stochastic 1st-law residual / O(dt^2) shadow work (Sivak, Chodera & Crooks 2013):
    #   shadow_res = dE - (W + Q_sys)
    res_1st = dE .- (W_final .+ Q_sys)
    first_law_mean_err = abs(mean(res_1st))
    first_law_rms_err = sqrt(mean(res_1st .^ 2))

    wall_s = (time_ns() - t_start) / 1.0e9
    steps_per_s = (n_pull + 1) / max(t_pull_s, 1e-9)

    dF_je = -log_mean_exp_neg(W_final, beta) / beta
    @printf("  [%-8s] tau=%5.1f v=%6.4f n=%5d | <W>=%7.4f dF_JE=%8.4f | shadow |<dE-W-Q>|=%.2e (rms=%.2e) | calls=%d | prep=%.2fs eq=%.2fs pull=%.2fs (%.0f st/s)\n",
            name, tau_eff, velocity, n_pull, mean(W_final), dF_je,
            first_law_mean_err, first_law_rms_err, calls_delta, t_prep_s, t_eq_s, t_pull_s, steps_per_s)

    return (;
        summary_row=(
            name, tau_eff, velocity, n_pull, calls_delta,
            used_cuda_graph ? 1 : 0, ext_energy_err,
            wall_s, t_pull_s, steps_per_s,
            bath_heat_per_particle, mean(dE), mean(W_final), mean(Q_sys),
            first_law_mean_err, first_law_rms_err,
        ),
        W_final,
        Q_sys,
        dE,
        df_profile_rows,
        hs_num,
        hs_den,
        xc,
    )
end

# ----------------------------------------------------------------------------
# 4. Main Entry Point
# ----------------------------------------------------------------------------

function main()
    fast = tutorial_fast()
    out_dir = tutorial_out_dir(@__DIR__)

    # Physical parameters (reduced units: kB*T = 1, m = 1, a = 1)
    Eb = 4.0
    a = 1.0
    c = 1.2
    k_trap = 8.0
    lambda0 = -1.5
    lambda1 = 1.5
    gamma = 0.8
    kT = 1.0
    dt = 0.005

    M = fast ? 512 : 65_536
    n_blocks = 8
    # 1 + 20*k steps pre-caches single-step and K=20 CUDA batch graphs during equilibration;
    # all pulling strides are multiples of 20 so Stage 2 executes with strictly 0 host callbacks.
    n_equil = fast ? 601 : 2_001
    n_frames = fast ? 30 : 60
    box = fast ? (40.0, 60.0, 60.0) : (40.0, 310.0, 310.0)

    nbins = 54
    x_min = -1.35
    x_max = 1.35
    x_edges = collect(range(x_min, x_max; length=nbins + 1))

    # 4 pulling speeds spanning near-equilibrium to strongly irreversible (non-Gaussian)
    speeds = [
        ("slow",     120.0, 31001),
        ("moderate",  60.0, 31002),
        ("fast",      30.0, 31003),
        ("vfast",     18.0, 31004),
    ]

    println("==========================================================================")
    println("Tutorial T03: Jarzynski Equality & Hummer–Szabo PMF Reconstruction")
    @printf("Mode: %s | M = %d trajectories (%d blocks) | dt = %.4f | GPU = %s\n",
            fast ? "TUTORIAL_FAST=1 (smoke)" : "PRODUCTION",
            M, n_blocks, dt, CUDA.name(CUDA.device()))
    println("==========================================================================")

    t_all0 = time_ns()
    summary_rows = Any[]
    work_rows = Any[]
    df_rows = Any[]
    hs_rows = Any[]

    blen = M ÷ n_blocks
    for (name, tau, seed) in speeds
        res = run_pulling_speed(;
            name=name, tau=tau, M=M, n_blocks=n_blocks,
            n_equil=n_equil, n_frames=n_frames,
            Eb=Eb, a=a, c=c, k_trap=k_trap,
            lambda0=lambda0, lambda1=lambda1,
            gamma=gamma, kT=kT, dt=dt,
            box=box, x_edges=x_edges, seed=seed,
        )
        push!(summary_rows, res.summary_row)
        append!(df_rows, res.df_profile_rows)

        for i in 1:M
            blk = ((i - 1) ÷ blen) + 1
            push!(work_rows, (
                name, blk,
                @sprintf("%.12e", res.W_final[i]),
                @sprintf("%.12e", res.Q_sys[i]),
                @sprintf("%.12e", res.dE[i]),
            ))
        end

        for blk in 1:n_blocks, bin in 1:nbins
            push!(hs_rows, (
                name, blk, bin,
                @sprintf("%.6f", res.xc[bin]),
                @sprintf("%.10e", res.hs_num[blk, bin]),
                @sprintf("%.10e", res.hs_den[blk, bin]),
            ))
        end
    end

    total_wall_s = (time_ns() - t_all0) / 1.0e9

    write_csv(
        joinpath(out_dir, "metadata.csv"),
        ["key", "value"],
        [
            ("fast", fast ? 1 : 0),
            ("M", M),
            ("n_blocks", n_blocks),
            ("n_equil", n_equil),
            ("n_frames", n_frames),
            ("nbins", nbins),
            ("x_min", x_min),
            ("x_max", x_max),
            ("Eb", Eb),
            ("a", a),
            ("c", c),
            ("k_trap", k_trap),
            ("lambda0", lambda0),
            ("lambda1", lambda1),
            ("gamma", gamma),
            ("kT", kT),
            ("dt", dt),
            ("total_wall_s", @sprintf("%.3f", total_wall_s)),
        ],
    )

    write_csv(
        joinpath(out_dir, "protocol_summary.csv"),
        [
            "speed", "tau", "velocity", "n_pull", "enqueue_calls_delta",
            "used_cuda_graph", "ext_energy_err",
            "wall_s", "pull_s", "steps_per_s",
            "bath_heat_per_particle", "mean_dE", "mean_W", "mean_Q_sys",
            "first_law_mean_err", "first_law_rms_err",
        ],
        summary_rows,
    )

    write_csv(
        joinpath(out_dir, "work_samples.csv"),
        ["speed", "block", "W", "Q_sys", "dE"],
        work_rows,
    )

    write_csv(
        joinpath(out_dir, "df_profile.csv"),
        ["speed", "frame", "lambda", "dF_JE", "dF_JE_sem", "W_mean"],
        df_rows,
    )

    write_csv(
        joinpath(out_dir, "hs_blocks.csv"),
        ["speed", "block", "bin", "x", "hs_num", "hs_den"],
        hs_rows,
    )

    @printf("Completed all %d speeds in %.2f s. Outputs written to %s\n",
            length(speeds), total_wall_s, out_dir)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
