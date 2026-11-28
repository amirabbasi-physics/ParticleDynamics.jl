# Tutorial T01: Equation of State & Transport of the Lennard-Jones Fluid
# ======================================================================
# Showcases the ParticleDynamics v1.0.0 high-level Workflow API:
#   - `ParticleSystem`, `LennardJones` (`vdw_modifier=:none` vs `:potential_shift`)
#   - `:ell` fused `VelocityVerlet()` NVE + `CSVR()` equilibration + `step_many!`
#   - `ThermodynamicObservable`, `VirialObservable`, `PressureObservable`
#   - `MSDObservable`, `VACFObservable`, `TableWriter`, `InMemoryWriter`
#
# Compares GPU NVE output against:
#   1. Johnson, Zollweg & Gubbins (1993), Mol. Phys. 78, 591-618 (33-param MBWR EOS)
#      and Thol et al. (2016), J. Phys. Chem. Ref. Data 45, 023101 (full LJ EOS);
#      plus Thol et al. (2015), Int. J. Thermophys. 36, 25-43 for LJTS (rc = 2.5)
#   2. Meier, Laesecke & Kabelac (2004), J. Chem. Phys. 121, 9526-9535 (self-diffusion)
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T01_lj_eos_transport/run.jl
#   julia --project tutorials/T01_lj_eos_transport/run.jl

using ParticleDynamics
using CUDA
using Random
using Statistics
using Printf
using StaticArrays

include(joinpath(@__DIR__, "..", "_common.jl"))

# ------------------------------------------------------------------
# Helpers: exact cubic FCC lattice & zero-COM Maxwell-Boltzmann init
# ------------------------------------------------------------------

"""Build an exact `nc × nc × nc` cubic FCC lattice (`N = 4*nc^3`) at reduced density `rho`."""
function make_fcc_positions(nc::Int, rho::Float64)
    N = 4 * nc^3
    L = cbrt(N / rho)
    a = L / nc
    half = 0.5 * a
    basis = (
        SVector{3,Float64}(0.0, 0.0, 0.0),
        SVector{3,Float64}(0.0, half, half),
        SVector{3,Float64}(half, 0.0, half),
        SVector{3,Float64}(half, half, 0.0),
    )
    pos = Vector{SVector{3,Float64}}(undef, N)
    idx = 0
    for ix in 0:(nc - 1), iy in 0:(nc - 1), iz in 0:(nc - 1)
        origin = SVector{3,Float64}(ix * a - 0.5 * L, iy * a - 0.5 * L, iz * a - 0.5 * L)
        for b in basis
            idx += 1
            pos[idx] = origin + b
        end
    end
    return (box=(L, L, L), positions=pos, N=N, L=L)
end

"""Generate 3D Maxwell-Boltzmann velocities with zero COM drift and exact `T_star`."""
function maxwell_boltzmann_velocities(N::Int, T_star::Float64; rng::AbstractRNG)
    vx = randn(rng, N)
    vy = randn(rng, N)
    vz = randn(rng, N)
    vx .-= mean(vx)
    vy .-= mean(vy)
    vz .-= mean(vz)
    ke = 0.5 * sum(i -> vx[i]^2 + vy[i]^2 + vz[i]^2, 1:N)
    # 3N - 3 degrees of freedom when COM momentum is removed
    T_curr = 2.0 * ke / (3 * N - 3)
    scale = sqrt(T_star / T_curr)
    return [SVector{3,Float64}(vx[i] * scale, vy[i] * scale, vz[i] * scale) for i in 1:N]
end

"""Subtract center-of-mass velocity on GPU and optionally shift kinetic energy by `dK_total`."""
function zero_com_and_shift_ke!(sim::Simulation; dK_total::Float64=0.0)
    st = state(sim)
    SimulationCore._engine_boundary!(st.engine, st)
    vx = Array(st.vx)
    vy = Array(st.vy)
    vz = Array(st.vz)
    vx .-= mean(vx)
    vy .-= mean(vy)
    vz .-= mean(vz)
    if dK_total != 0.0
        K_curr = 0.5 * sum(i -> vx[i]^2 + vy[i]^2 + vz[i]^2, eachindex(vx))
        K_new = max(0.25 * K_curr, K_curr + dK_total)
        scale = sqrt(K_new / K_curr)
        vx .*= scale
        vy .*= scale
        vz .*= scale
    end
    copyto!(st.vx, vx)
    copyto!(st.vy, vy)
    copyto!(st.vz, vz)
    SimulationCore.invalidate_forces!(st)
    return sim
end

"""Construct a Workflow `LennardJones` force using `:ell` `CellList` when `L >= 3*(rc+buffer)`."""
function make_lj_force(rc::Float64, L::Float64; vdw_modifier::Symbol=:none)
    buffer = 0.4
    if L >= 3.0 * (rc + buffer)
        return LennardJones(
            epsilon=1.0,
            sigma=1.0,
            cutoff=rc,
            vdw_modifier=vdw_modifier,
            pairs=:neighborlist,
            neighborlist=CellList(buffer=buffer, capacity=384, rebuild_interval=10),
        )
    else
        # Small smoke boxes (N=256) have fewer than 3 cell-list divisions per axis;
        # fall back to exact GPU all-pairs traversal while keeping the same ELL NVE engine.
        return LennardJones(
            epsilon=1.0,
            sigma=1.0,
            cutoff=rc,
            vdw_modifier=vdw_modifier,
            pairs=:all,
        )
    end
end

# ------------------------------------------------------------------
# Equilibration (CSVR -> NVE target-T lock) and EOS production
# ------------------------------------------------------------------

function build_and_equilibrate_nve(;
    nc::Int,
    rho::Float64,
    T_target::Float64,
    rc::Float64,
    vdw_modifier::Symbol,
    dt::Float64,
    eq_steps::Int,
    settle_steps::Int,
    seed::UInt64,
)
    rng = MersenneTwister(seed)
    cfg = make_fcc_positions(nc, rho)
    N, L = cfg.N, cfg.L
    vels = maxwell_boltzmann_velocities(N, T_target; rng=rng)

    system = ParticleSystem(
        cfg;
        velocities=vels,
        types=[:LJ],
        typeids=fill(Int32(1), N),
        masses=Dict(:LJ => 1.0),
    )

    all_grp = Group(:all, AllSelection())
    groups = Groups(all_grp)
    lj = make_lj_force(rc, L; vdw_modifier=vdw_modifier)

    thermo   = ThermodynamicObservable(all_grp; name=:thermo)
    virial   = VirialObservable(all_grp; name=:virial)
    press    = PressureObservable(name=:press)
    # Attach MSD & VACF observables uniformly so the GPU engine compiles only one
    # unwrapped-coordinate kernel specialization across EOS and transport runs.
    msd_obs  = MSDObservable(all_grp; name=:msd)
    vacf_obs = VACFObservable(all_grp; name=:vacf)
    obs_list = Observable[thermo, virial, press, msd_obs, vacf_obs]

    # Stage 1: Canonical CSVR equilibration (melts FCC lattice & reaches target T*)
    csvr_integrator = Integrator(
        dt=dt,
        scheme=VelocityVerlet(),
        forces=[lj],
        methods=[ConstantVolume(all_grp; thermostat=CSVR(kT=T_target, tau=0.2, interval=1))],
    )

    sim = Simulation(
        system;
        groups=groups,
        integrator=csvr_integrator,
        observables=obs_list,
        writers=Writer[],
        precision=Float64,
        seed=seed,
    )
    prepare!(sim)

    # Explicitly showcase GPU-batched `step_many!` for zero-overhead CSVR equilibration
    step_many!(state(sim), sim.lowlevel_integrator, dt, eq_steps; compute_energy=false)
    zero_com_and_shift_ke!(sim)

    # Stage 2: Switch seamlessly to microcanonical `:ell` fused VelocityVerlet NVE
    sim.integrator = Integrator(
        dt=dt,
        scheme=VelocityVerlet(),
        forces=[lj],
        methods=[ConstantVolume(all_grp)],
    )
    prepare!(sim)
    reset_step!(sim, 0)
    reset_observables!(sim)

    # Two brief NVE settle + one-shot total-energy lock iterations so <T*>_NVE sits within ~0.2% of T_target
    settle_mem = InMemoryWriter(every=20, observables=[thermo => [:temperature]])
    sim.writers = Writer[settle_mem]
    prepare!(sim)

    for _ in 1:2
        empty!(settle_mem)
        run!(sim, Stage(:nve_settle, steps=settle_steps; reset_step=0, reset_observables=true, progress=false))
        T_meas = mean(recorded_data(settle_mem).thermo.temperature)
        # In a dense LJ liquid, Cv ≈ 2.65 kB (1.5 kinetic + 1.15 configurational),
        # so shifting total energy via K by dE = Cv * N * (T_target - T_meas) locks <T*>_NVE.
        dE_shift = 2.65 * N * (T_target - T_meas)
        zero_com_and_shift_ke!(sim; dK_total=dE_shift)
        step_many!(state(sim), sim.lowlevel_integrator, dt, settle_steps ÷ 2; compute_energy=false)
    end

    sim.writers = Writer[]
    prepare!(sim)
    reset_step!(sim, 0)
    reset_observables!(sim)
    return (; sim, N, L, all_grp, thermo, virial, press, msd_obs, vacf_obs)
end

function run_eos_production!(ctx, csv_path::String; prod_steps::Int, sample_every::Int)
    sim = ctx.sim
    table = TableWriter(
        csv_path;
        every=sample_every,
        observables=[
            ctx.thermo => [:temperature, :kinetic_energy, :potential_energy, :total_energy],
            ctx.virial => [:virial],
            ctx.press  => [:pressure, :volume, :density],
        ],
        mode=:replace,
    )
    sim.writers = Writer[table]
    prepare!(sim)
    run!(sim, Stage(:eos_production, steps=prod_steps; reset_step=0, reset_observables=true, progress=false))
    sim.writers = Writer[]
    prepare!(sim)
    return csv_path
end

# ------------------------------------------------------------------
# Transport production: multi-window MSDObservable + VACFObservable
# ------------------------------------------------------------------

function run_transport_production!(
    ctx;
    dt::Float64,
    msd_windows::Int,
    msd_win_steps::Int,
    msd_every::Int,
    vacf_windows::Int,
    vacf_win_steps::Int,
    vacf_every::Int,
    msd_path::String,
    vacf_path::String,
)
    sim = ctx.sim
    zero_com_and_shift_ke!(sim)

    # --- 1. Einstein MSD via MSDObservable + InMemoryWriter (automatic step_many! super-batches) ---
    n_msd_pts = msd_win_steps ÷ msd_every + 1
    msd_mat = zeros(Float64, n_msd_pts, msd_windows)
    msd_times = zeros(Float64, n_msd_pts)
    temps_msd = Float64[]

    msd_writer = InMemoryWriter(
        schedule=Between(0, msd_win_steps; every=msd_every),
        observables=[
            ctx.msd_obs => [:msd, :elapsed_time],
            ctx.thermo  => [:temperature],
        ],
        write_start=false,
    )
    sim.writers = Writer[msd_writer]
    prepare!(sim)

    for w in 1:msd_windows
        empty!(msd_writer)
        run!(sim, Stage(:msd_win, steps=msd_win_steps; reset_step=0, reset_observables=true, progress=false))
        d = recorded_data(msd_writer)
        @assert length(d.msd.msd) == n_msd_pts "Expected $(n_msd_pts) MSD points, got $(length(d.msd.msd))"
        if w == 1
            msd_times .= Float64.(d.msd.elapsed_time)
        end
        msd_mat[:, w] .= Float64.(d.msd.msd)
        append!(temps_msd, Float64.(d.thermo.temperature))
    end

    # Write MSD curves (time, mean, sem, and individual windows)
    msd_header = vcat(["elapsed_time", "msd_mean", "msd_sem"], ["win_$(w)" for w in 1:msd_windows])
    msd_rows = Vector{Vector{String}}(undef, n_msd_pts)
    for i in 1:n_msd_pts
        vals = @view msd_mat[i, :]
        m = mean(vals)
        s = msd_windows > 1 ? std(vals) / sqrt(msd_windows) : 0.0
        row = Vector{String}(undef, 3 + msd_windows)
        row[1] = @sprintf("%.8f", msd_times[i])
        row[2] = @sprintf("%.10e", m)
        row[3] = @sprintf("%.10e", s)
        for w in 1:msd_windows
            row[3 + w] = @sprintf("%.10e", msd_mat[i, w])
        end
        msd_rows[i] = row
    end
    write_csv(msd_path, msd_header, msd_rows)

    # --- 2. Green-Kubo VACF via VACFObservable + InMemoryWriter (multi-origin GPU dot product) ---
    n_vacf_pts = vacf_win_steps ÷ vacf_every + 1
    vacf_mat = zeros(Float64, n_vacf_pts, vacf_windows)
    vacf_times = zeros(Float64, n_vacf_pts)
    temps_vacf = Float64[]

    vacf_writer = InMemoryWriter(
        schedule=Between(0, vacf_win_steps; every=vacf_every),
        observables=[
            ctx.vacf_obs => [:vacf, :elapsed_time],
            ctx.thermo   => [:temperature],
        ],
        write_start=false,
    )
    sim.writers = Writer[vacf_writer]
    prepare!(sim)

    for w in 1:vacf_windows
        empty!(vacf_writer)
        run!(sim, Stage(:vacf_win, steps=vacf_win_steps; reset_step=0, reset_observables=true, progress=false))
        d = recorded_data(vacf_writer)
        @assert length(d.vacf.vacf) == n_vacf_pts "Expected $(n_vacf_pts) VACF points, got $(length(d.vacf.vacf))"
        if w == 1
            vacf_times .= Float64.(d.vacf.elapsed_time)
        end
        vacf_mat[:, w] .= Float64.(d.vacf.vacf)
        push!(temps_vacf, mean(Float64.(d.thermo.temperature)))
    end

    # Group VACF windows into 8 contiguous equal-length blocks for clean block-averaged GK SEM
    nblocks = min(8, vacf_windows)
    blen = vacf_windows ÷ nblocks
    blk_mat = zeros(Float64, n_vacf_pts, nblocks)
    for b in 1:nblocks
        cols = ((b - 1) * blen + 1):(b * blen)
        for i in 1:n_vacf_pts
            blk_mat[i, b] = mean(@view vacf_mat[i, cols])
        end
    end

    vacf_header = vcat(["elapsed_time", "vacf_mean", "vacf_sem"], ["blk_$(b)" for b in 1:nblocks])
    vacf_rows = Vector{Vector{String}}(undef, n_vacf_pts)
    for i in 1:n_vacf_pts
        bvals = @view blk_mat[i, :]
        m = mean(bvals)
        s = nblocks > 1 ? std(bvals) / sqrt(nblocks) : 0.0
        row = Vector{String}(undef, 3 + nblocks)
        row[1] = @sprintf("%.8f", vacf_times[i])
        row[2] = @sprintf("%.10e", m)
        row[3] = @sprintf("%.10e", s)
        for b in 1:nblocks
            row[3 + b] = @sprintf("%.10e", blk_mat[i, b])
        end
        vacf_rows[i] = row
    end
    write_csv(vacf_path, vacf_header, vacf_rows)

    sim.writers = Writer[]
    prepare!(sim)
    return (T_mean_msd=mean(temps_msd), T_mean_vacf=mean(temps_vacf))
end

# ------------------------------------------------------------------
# Main driver
# ------------------------------------------------------------------

function main()
    t_start = time()
    fast = tutorial_fast()
    outdir = tutorial_out_dir(@__DIR__)

    nc            = fast ? 4 : 8               # N = 256 (fast) or 2048 (production)
    dt            = 0.004
    rc_full       = fast ? 3.0 : 3.5           # 3.5 fits 3-cell ELL at N=2048, rho<=0.90; 3.0 < L/2 at N=256
    rc_shift      = 2.5
    eq_steps      = fast ? 1_500 : 6_000
    settle_steps  = fast ? 400 : 1_500
    prod_steps    = fast ? 2_000 : 20_000
    sample_every  = fast ? 20 : 25

    msd_windows   = fast ? 4 : 16
    msd_win_steps = fast ? 1_500 : 3_000       # 6.0 tau (fast) / 12.0 tau (production)
    msd_every     = 25                         # 0.1 tau (plain_chunk=24 -> step_many!)
    vacf_windows  = fast ? 16 : 160
    vacf_win_steps = 1_000                     # 4.0 tau (reduces hydrodynamic t^{-3/2} tail truncation)
    vacf_every    = 4                          # 0.016 tau (plain_chunk=3 -> step_many!)

    println("==================================================================")
    println("Tutorial T01: Lennard-Jones Fluid EOS & Self-Diffusion Transport")
    @printf("  Mode      : %s (N = %d, dt = %.4f)\n", fast ? "TUTORIAL_FAST" : "PRODUCTION", 4 * nc^3, dt)
    @printf("  Cutoffs   : rc_full = %.2f (:none + tail), rc_shift = %.2f (:potential_shift & matched :none)\n", rc_full, rc_shift)
    println("  Output dir: ", outdir)
    println("==================================================================")

    # Full-LJ states (rc = 3.5 + analytical tail; compared against JZG 1993 MBWR),
    # LJTS states (:potential_shift, rc = 2.5; distinct truncated-and-shifted fluid),
    # and a matched-cutoff (:none, rc = 2.5) run for an unconfounded NVE energy-conservation check.
    # Note: keep labels comma-free for pure-stdlib CSV parsing in `_common.jl`.
    eos_specs = [
        (id="full_T085_r8442",       label="T*=0.85 | rho*=0.8442",              T=0.85, rho=0.8442, rc=rc_full,  mod=:none,            transport=false, seed=UInt64(101)),
        (id="full_T090_r0800",       label="T*=0.90 | rho*=0.8000",              T=0.90, rho=0.8000, rc=rc_full,  mod=:none,            transport=true,  seed=UInt64(102)),
        (id="full_T100_r0850",       label="T*=1.00 | rho*=0.8500",              T=1.00, rho=0.8500, rc=rc_full,  mod=:none,            transport=true,  seed=UInt64(103)),
        (id="full_T100_r0700",       label="T*=1.00 | rho*=0.7000",              T=1.00, rho=0.7000, rc=rc_full,  mod=:none,            transport=false, seed=UInt64(104)),
        (id="full_T100_r0900",       label="T*=1.00 | rho*=0.9000",              T=1.00, rho=0.9000, rc=rc_full,  mod=:none,            transport=false, seed=UInt64(105)),
        # Truncated-and-shifted LJTS states (vdw_modifier=:potential_shift, rc=2.5)
        (id="shift_T085_r8442",      label="T*=0.85 | rho*=0.8442 (LJTS)",       T=0.85, rho=0.8442, rc=rc_shift, mod=:potential_shift, transport=false, seed=UInt64(201)),
        (id="shift_T090_r0800",      label="T*=0.90 | rho*=0.8000 (LJTS)",       T=0.90, rho=0.8000, rc=rc_shift, mod=:potential_shift, transport=false, seed=UInt64(202)),
        (id="shift_T100_r0850",      label="T*=1.00 | rho*=0.8500 (LJTS)",       T=1.00, rho=0.8500, rc=rc_shift, mod=:potential_shift, transport=false, seed=UInt64(203)),
        # Matched-cutoff unshifted control (rc=2.5, :none) isolating potential-shift NVE energy conservation
        (id="unshifted_rc25_T090_r0800", label="T*=0.90 | rho*=0.8000 (rc=2.5 :none)", T=0.90, rho=0.8000, rc=rc_shift, mod=:none, transport=false, seed=UInt64(202)),
    ]

    eos_manifest_rows = Vector{Vector{String}}()
    transport_manifest_rows = Vector{Vector{String}}()

    for spec in eos_specs
        t0 = time()
        @printf("\n[EOS] Running %-30s (rc=%.2f, modifier=:%s)...\n", spec.label, spec.rc, spec.mod)
        ctx = build_and_equilibrate_nve(;
            nc=nc,
            rho=spec.rho,
            T_target=spec.T,
            rc=spec.rc,
            vdw_modifier=spec.mod,
            dt=dt,
            eq_steps=eq_steps,
            settle_steps=settle_steps,
            seed=spec.seed,
        )
        csv_name = "eos_$(spec.id).csv"
        csv_path = joinpath(outdir, csv_name)
        run_eos_production!(ctx, csv_path; prod_steps=prod_steps, sample_every=sample_every)
        @printf("      EOS finished in %.2f s -> %s\n", time() - t0, csv_name)

        push!(eos_manifest_rows, String[
            spec.id,
            spec.label,
            @sprintf("%.4f", spec.T),
            @sprintf("%.4f", spec.rho),
            string(ctx.N),
            @sprintf("%.8f", ctx.L),
            @sprintf("%.4f", spec.rc),
            string(spec.mod),
            @sprintf("%.6f", dt),
            string(eq_steps),
            string(prod_steps),
            string(sample_every),
            csv_name,
        ])

        if spec.transport
            t1 = time()
            @printf("  [Transport] Running NVE MSD (%dx%d steps) + VACF (%dx%d steps) at T*=%.2f, rho*=%.2f...\n",
                    msd_windows, msd_win_steps, vacf_windows, vacf_win_steps, spec.T, spec.rho)
            msd_name = "msd_$(spec.id).csv"
            vacf_name = "vacf_$(spec.id).csv"
            tr = run_transport_production!(
                ctx;
                dt=dt,
                msd_windows=msd_windows,
                msd_win_steps=msd_win_steps,
                msd_every=msd_every,
                vacf_windows=vacf_windows,
                vacf_win_steps=vacf_win_steps,
                vacf_every=vacf_every,
                msd_path=joinpath(outdir, msd_name),
                vacf_path=joinpath(outdir, vacf_name),
            )
            T_tr = 0.5 * (tr.T_mean_msd + tr.T_mean_vacf)
            @printf("      Transport finished in %.2f s (<T*> = %.4f)\n", time() - t1, T_tr)
            push!(transport_manifest_rows, String[
                spec.id,
                @sprintf("%.4f", spec.T),
                @sprintf("%.6f", T_tr),
                @sprintf("%.4f", spec.rho),
                string(ctx.N),
                @sprintf("%.8f", ctx.L),
                @sprintf("%.4f", spec.rc),
                @sprintf("%.6f", dt),
                string(msd_windows),
                string(msd_win_steps),
                string(msd_every),
                string(vacf_windows),
                string(vacf_win_steps),
                string(vacf_every),
                msd_name,
                vacf_name,
            ])
        end
    end

    write_csv(
        joinpath(outdir, "eos_manifest.csv"),
        ["run_id", "label", "T_target", "rho", "N", "L", "rc", "vdw_modifier", "dt", "eq_steps", "prod_steps", "sample_every", "csv_file"],
        eos_manifest_rows,
    )
    write_csv(
        joinpath(outdir, "transport_manifest.csv"),
        ["state_id", "T_target", "T_mean", "rho", "N", "L", "rc", "dt", "msd_windows", "msd_win_steps", "msd_every", "vacf_windows", "vacf_win_steps", "vacf_every", "msd_file", "vacf_file"],
        transport_manifest_rows,
    )

    elapsed = time() - t_start
    write_csv(
        joinpath(outdir, "run_meta.csv"),
        ["mode", "N", "rc_full", "rc_shift", "dt", "elapsed_seconds"],
        [[fast ? "fast" : "production", string(4 * nc^3), @sprintf("%.4f", rc_full), @sprintf("%.4f", rc_shift), @sprintf("%.6f", dt), @sprintf("%.3f", elapsed)]],
    )
    @printf("\nT01 run.jl completed in %.2f s (%s mode).\n", elapsed, fast ? "TUTORIAL_FAST" : "PRODUCTION")
end

main()
