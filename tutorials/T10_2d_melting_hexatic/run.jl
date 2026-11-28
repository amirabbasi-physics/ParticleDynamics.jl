#!/usr/bin/env julia
# Tutorial T10: 2D Melting & the Hexatic Phase Transition
# ==============================================================================
# Showcases the full ParticleDynamics v1.0.0 2D GPU simulation stack:
#   - 2D `PeriodicBox((Lx, Ly))` (`Box2`) with zero-strain commensurate aspect ratio
#   - `InitGenerators.hex_sites_in_box_2d` (commensurate crystal) & `hex_random_2d` (liquid)
#   - Built-in 2D `WCA` on `:ell` `CellList` + custom GPU-isbits 2D `AbstractPairPotential`
#     (`InversePower12Potential`, U(r) = eps*(sigma/r)^12 - U(rc), Kapfer & Krauth 2015)
#   - `BAOABFast()` local canonical Langevin thermostat + `CSVR()` cross-check
#   - `ThermodynamicObservable`, `VirialObservable` (P_2D = (2K + W)/(2A)),
#     `PressureObservable`, `CollisionObservable`
#   - `TableWriter` (thermodynamics/virial/collision series) & `GSDWriter` (2D trajectories)
#
# Investigates finite-size signatures (N = 4,096, 256x smaller than Bernard & Krauth
# 2011's 1024^2 ~ 10^6) of two-step 2D melting motivated by:
#   1. Bernard & Krauth (2011), Phys. Rev. Lett. 107, 155704
#      (two-step 2D melting: first-order liquid-hexatic + continuous hexatic-solid)
#   2. Kapfer & Krauth (2015), Phys. Rev. Lett. 114, 035702
#      (Mayer-Wood pressure loop for n ≳ 6 steep soft disks & WCA; KTHNY eta_6 <= 1/4)
#   3. Khali, Chakraborty & Chaudhuri (2021), Soft Matter 17, 3473-3485
#      (2D WCA phase boundaries at T* = 1.0: rho_L ~ 0.90, rho_H ~ 0.916-0.918, rho_s ~ 0.920)
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T10_2d_melting_hexatic/run.jl
#   julia --project tutorials/T10_2d_melting_hexatic/run.jl

using ParticleDynamics
using CUDA
using Random
using Statistics
using Printf
using StaticArrays

include(joinpath(@__DIR__, "..", "_common.jl"))

const SC = ParticleDynamics.SimulationCore

# ------------------------------------------------------------------------------
# 1. Custom 2D GPU-isbits AbstractPairPotential: Inverse-Power n=12 Soft Disks
#    (Kapfer & Krauth 2015, Phys. Rev. Lett. 114, 035702)
# ------------------------------------------------------------------------------

"""
    InversePower12Potential(; epsilon=1.0, sigma=1.0, rcut=2.0, T=Float64)

Purely repulsive shifted inverse-power-12 pair potential:
`U(r) = epsilon * (sigma / r)^12 - epsilon * (sigma / rcut)^12` for `r < rcut`.
Executes natively on GPU inside `DeviceEngine`'s 2D & 3D `:ell` pair kernel via
`AbstractPairPotential` (`pair_cutoff` + `@inline pair_eval`).
"""
struct InversePower12Potential{T<:AbstractFloat} <: AbstractPairPotential
    epsilon::T
    sigma::T
    rcut::T
    rc2::T
    ushift::T
end

function InversePower12Potential(; epsilon::Real=1.0, sigma::Real=1.0, rcut::Real=2.0,
                                 T::Type{<:AbstractFloat}=Float64)
    ef = Float64(epsilon); sf = Float64(sigma); rcf = Float64(rcut)
    (isfinite(ef) && ef > 0.0) || throw(ArgumentError("epsilon must be positive"))
    (isfinite(sf) && sf > 0.0) || throw(ArgumentError("sigma must be positive"))
    (isfinite(rcf) && rcf > 0.0) || throw(ArgumentError("rcut must be positive"))
    ush = ef * (sf / rcf)^12
    return InversePower12Potential{T}(T(ef), T(sf), T(rcf), T(rcf * rcf), T(ush))
end

SC.pair_cutoff(p::InversePower12Potential) = p.rcut

@inline function SC.pair_eval(p::InversePower12Potential, data, ctx, j, r2::T) where {T}
    rc2 = T(p.rc2)
    inside = (r2 > zero(T)) & (r2 < rc2)
    inside || return false, zero(T), zero(T)
    invr2 = one(T) / r2
    s2 = T(p.sigma) * T(p.sigma) * invr2
    s6 = s2 * s2 * s2
    s12 = s6 * s6
    eps = T(p.epsilon)
    u = eps * s12 - T(p.ushift)
    f_over_r = T(12) * eps * s12 * invr2
    return true, f_over_r, u
end

"""Direct O(N^2) CPU reference evaluator for `InversePower12Potential` parity testing."""
function reference_r12_forces_energy(rx::Vector{Float64}, ry::Vector{Float64},
                                     Lx::Float64, Ly::Float64, pot::InversePower12Potential{Float64})
    N = length(rx)
    fx = zeros(Float64, N)
    fy = zeros(Float64, N)
    epot = 0.0
    hLx = 0.5 * Lx
    hLy = 0.5 * Ly
    rc2 = pot.rc2
    sig2 = pot.sigma^2
    eps = pot.epsilon
    ush = pot.ushift
    @inbounds for i in 1:(N - 1)
        xi = rx[i]; yi = ry[i]
        for j in (i + 1):N
            dx = xi - rx[j]
            if dx > hLx; dx -= Lx; elseif dx < -hLx; dx += Lx; end
            dy = yi - ry[j]
            if dy > hLy; dy -= Ly; elseif dy < -hLy; dy += Ly; end
            r2 = dx * dx + dy * dy
            if r2 > 0.0 && r2 < rc2
                invr2 = 1.0 / r2
                s2 = sig2 * invr2
                s6 = s2 * s2 * s2
                s12 = s6 * s6
                fr = 12.0 * eps * s12 * invr2
                fij_x = fr * dx
                fij_y = fr * dy
                fx[i] += fij_x; fy[i] += fij_y
                fx[j] -= fij_x; fy[j] -= fij_y
                epot += eps * s12 - ush
            end
        end
    end
    return (; fx, fy, epot)
end

# ------------------------------------------------------------------------------
# 2. 2D Initializers: Zero-Strain Commensurate Triangular Crystal & Velocities
# ------------------------------------------------------------------------------

"""
    make_commensurate_hex_2d(nx, ny, rho)

Build an exact zero-strain periodic `nx × ny` triangular crystal (`ny` even) at
2D number density `rho = N / (Lx * Ly)` using `InitGenerators.hex_sites_in_box_2d`.
Box lengths satisfy `Lx = nx * a`, `Ly = ny * (sqrt(3)/2) * a` with lattice constant
`a = sqrt(2 / (sqrt(3) * rho))`, eliminating periodic shear strain in the 2D solid.
"""
function make_commensurate_hex_2d(nx::Int, ny::Int, rho::Float64)
    iseven(ny) || throw(ArgumentError("ny must be even for exact periodic y-commensurability"))
    N = nx * ny
    a = sqrt(2.0 / (sqrt(3.0) * rho))
    ay = a * sqrt(3.0) / 2.0
    Lx = nx * a
    Ly = ny * ay
    # Pad Lx by 0.51*a so `hex_sites_in_box_2d` retains all `nx` columns on staggered odd rows,
    # then re-center into exact commensurate [-Lx/2, Lx/2) x [-Ly/2, Ly/2).
    xpad = 0.51 * a
    raw = hex_sites_in_box_2d((Lx + xpad, Ly + 1.0e-6 * a), a)
    length(raw) == N || error("Expected $N hex sites from hex_sites_in_box_2d, got $(length(raw))")
    xshift = 0.5 * xpad
    pos = [SVector{2,Float64}(p[1] + xshift, p[2]) for p in raw]
    return (box=PeriodicBox((Lx, Ly)), positions=pos, N=N, Lx=Lx, Ly=Ly, a=a)
end

"""Generate 2D Maxwell-Boltzmann velocities with zero COM drift and exact `T_star`."""
function maxwell_velocities_2d(N::Int, T_star::Float64; rng::AbstractRNG)
    vx = randn(rng, N)
    vy = randn(rng, N)
    vx .-= mean(vx)
    vy .-= mean(vy)
    ke = 0.5 * sum(i -> vx[i]^2 + vy[i]^2, 1:N)
    T_curr = 2.0 * ke / (2 * N - 2)
    scale = sqrt(T_star / T_curr)
    return [SVector{2,Float64}(vx[i] * scale, vy[i] * scale) for i in 1:N]
end

"""Zero center-of-mass velocity on GPU (preserving internal temperature)."""
function zero_com_2d!(sim::Simulation)
    st = state(sim)
    SC._engine_boundary!(st.engine, st)
    vx = Array(st.vx)
    vy = Array(st.vy)
    vx .-= mean(vx)
    vy .-= mean(vy)
    copyto!(st.vx, vx)
    copyto!(st.vy, vy)
    SC.invalidate_forces!(st)
    return sim
end

# ------------------------------------------------------------------------------
# 3. Single 2D WCA State-Point Runner (Full 2D Workflow Stack)
# ------------------------------------------------------------------------------

function run_wca_state!(;
    run_id::String,
    rho::Float64,
    nx::Int,
    ny::Int,
    T_target::Float64,
    dt::Float64,
    eq_steps::Int,
    prod_steps::Int,
    sample_every::Int,
    n_gsd_frames::Int,
    seed::UInt64,
    precision::DataType,
    thermostat_kind::Symbol,      # :baoab or :csvr
    init_mode::Symbol,            # :crystal, :liquid_quench, or :hex_random
    outdir::String,
)
    rng = MersenneTwister(seed)
    local cfg, positions, box, N, Lx, Ly, a
    if init_mode === :hex_random
        # Showcase `InitGenerators.hex_random_2d` directly for isotropic liquid initialization
        N = nx * ny
        phi_disk = (pi / 4.0) * rho
        aspect = (nx) / (ny * sqrt(3.0) / 2.0)
        rcfg = hex_random_2d(N, 0.85, phi_disk * (0.85^2); T=Float64, rng=rng, fit_box=true, aspect=aspect)
        box = PeriodicBox(rcfg.box)
        Lx = Float64(rcfg.box[1])
        Ly = Float64(rcfg.box[2])
        positions = rcfg.positions
        a = sqrt(2.0 / (sqrt(3.0) * (N / (Lx * Ly))))
    else
        cfg = make_commensurate_hex_2d(nx, ny, rho)
        box = cfg.box
        Lx = cfg.Lx
        Ly = cfg.Ly
        N = cfg.N
        positions = cfg.positions
        a = cfg.a
    end

    vels = maxwell_velocities_2d(N, T_target; rng=rng)
    system = ParticleSystem(
        positions;
        box=box,
        velocities=vels,
        types=[:D],
        typeids=fill(Int32(1), N),
        masses=Dict(:D => 1.0),
    )

    all_grp = Group(:all, AllSelection())
    groups = Groups(all_grp)
    wca = WCA(
        epsilon=1.0,
        sigma=1.0,
        pairs=:neighborlist,
        neighborlist=CellList(buffer=0.45, capacity=48, rebuild_interval=10),
    )

    thermo = ThermodynamicObservable(all_grp; name=:thermo)
    virial = VirialObservable(all_grp; name=:virial)
    press  = PressureObservable(name=:press)
    coll   = CollisionObservable(name=:coll)
    obs_list = Observable[thermo, virial, press, coll]

    # Build initial integrator (if :liquid_quench, first melt at T*=4.0)
    if init_mode === :liquid_quench
        hot_integ = Integrator(
            dt=dt,
            scheme=BAOABFast(),
            forces=[wca],
            methods=[Langevin(all_grp; gamma=2.0, kT=4.0)],
        )
        sim = Simulation(
            system;
            groups=groups,
            integrator=hot_integ,
            observables=obs_list,
            writers=Writer[],
            precision=precision,
            seed=seed,
        )
        prepare!(sim)
        melt_steps = min(12_000, max(2_000, eq_steps ÷ 10))
        step_many!(state(sim), sim.lowlevel_integrator, dt, melt_steps; compute_energy=false)
    else
        eq_integ = Integrator(
            dt=dt,
            scheme=BAOABFast(),
            forces=[wca],
            methods=[Langevin(all_grp; gamma=1.0, kT=T_target)],
        )
        sim = Simulation(
            system;
            groups=groups,
            integrator=eq_integ,
            observables=obs_list,
            writers=Writer[],
            precision=precision,
            seed=seed,
        )
        prepare!(sim)
    end

    # Stage 1: Equilibration at T_target using chosen thermostat
    prod_integ = if thermostat_kind === :baoab
        Integrator(
            dt=dt,
            scheme=BAOABFast(),
            forces=[wca],
            methods=[Langevin(all_grp; gamma=1.0, kT=T_target)],
        )
    elseif thermostat_kind === :csvr
        Integrator(
            dt=dt,
            scheme=VelocityVerlet(),
            forces=[wca],
            methods=[ConstantVolume(all_grp; thermostat=CSVR(kT=T_target, tau=0.2, interval=1))],
        )
    else
        error("Unknown thermostat_kind: $thermostat_kind")
    end

    if init_mode === :liquid_quench || thermostat_kind === :csvr
        sim.integrator = prod_integ
        prepare!(sim)
        thermostat_kind === :csvr && zero_com_2d!(sim)
    end

    # Fast GPU-batched equilibration via step_many!
    step_many!(state(sim), sim.lowlevel_integrator, dt, eq_steps; compute_energy=false)
    thermostat_kind === :csvr && zero_com_2d!(sim)

    # Stage 2: Production with TableWriter (thermo + virial + pressure + collisions) & GSDWriter
    thermo_csv = "thermo_$(run_id).csv"
    gsd_file   = "traj_$(run_id).gsd"
    gsd_every  = max(sample_every, prod_steps ÷ n_gsd_frames)
    # Keep prod_steps an exact multiple of gsd_every so n_gsd_frames matches cleanly
    n_frames_actual = prod_steps ÷ gsd_every

    tbl_writer = TableWriter(
        joinpath(outdir, thermo_csv);
        every=sample_every,
        observables=[
            thermo => [:temperature, :kinetic_energy, :potential_energy, :total_energy],
            virial => [:virial],
            press  => [:pressure, :volume, :density],
            coll   => [:counts, :rate],
        ],
        mode=:replace,
    )
    gsd_writer = GSDWriter(
        joinpath(outdir, gsd_file);
        every=gsd_every,
        write_start=false,
        mode=:replace,
    )

    sim.writers = Writer[tbl_writer, gsd_writer]
    prepare!(sim)
    run!(sim, Stage(:production, steps=prod_steps; reset_step=0, reset_observables=true, progress=false))
    sim.writers = Writer[]
    prepare!(sim)

    return (;
        run_id,
        rho=N / (Lx * Ly),
        N,
        Lx,
        Ly,
        a,
        precision=string(precision),
        thermostat=string(thermostat_kind),
        init_mode=string(init_mode),
        eq_steps,
        prod_steps,
        sample_every,
        gsd_every,
        n_frames=n_frames_actual,
        thermo_csv,
        gsd_file,
    )
end

# ------------------------------------------------------------------------------
# 4. Custom 2D GPU AbstractPairPotential Showcase (Kapfer & Krauth 2015 r^-12)
# ------------------------------------------------------------------------------

function run_custom_r12_benchmark!(; fast::Bool, outdir::String)
    dt = 0.004
    T_target = 1.0
    rc = 2.0
    pot64 = InversePower12Potential(epsilon=1.0, sigma=1.0, rcut=rc, T=Float64)

    # 4A. GPU vs direct O(N^2) CPU force & potential-energy parity check in Float64
    cfg_par = make_commensurate_hex_2d(12, 12, 0.85)
    rng_par = MersenneTwister(9001)
    # Displace slightly from exact lattice to produce nonzero asymmetric forces on every particle
    pos_pert = [SVector{2,Float64}(
        p[1] + 0.14 * (2.0 * rand(rng_par) - 1.0),
        p[2] + 0.14 * (2.0 * rand(rng_par) - 1.0),
    ) for p in cfg_par.positions]
    rx_h = Float64[p[1] for p in pos_pert]
    ry_h = Float64[p[2] for p in pos_pert]

    st_par = build_simulation(;
        N=cfg_par.N,
        box=(cfg_par.Lx, cfg_par.Ly),
        cutoff=rc,
        skin=0.35,
        cap=Int32(96),
        neigh_interval=10,
        epsilon=1.0,
        sigma=1.0,
        temperature=T_target,
        dt=dt,
        mass=1.0,
        nonbonded=:none,
        precision=:f64,
        spatial_reorder=false,
    )
    copyto!(st_par.rx, rx_h)
    copyto!(st_par.ry, ry_h)
    fill!(st_par.vx, 0.0)
    fill!(st_par.vy, 0.0)
    attach_pair_potential!(st_par, pot64)
    evaluate_configuration!(st_par, EvaluationRequest(forces=true, energy=true, virial=true))
    fx_gpu = Array(st_par.fx)
    fy_gpu = Array(st_par.fy)
    epot_gpu = total_potential_energy(st_par)

    ref = reference_r12_forces_energy(rx_h, ry_h, cfg_par.Lx, cfg_par.Ly, pot64)
    f_err_num = sqrt(sum((fx_gpu .- ref.fx).^2 .+ (fy_gpu .- ref.fy).^2))
    f_err_den = max(sqrt(sum(ref.fx.^2 .+ ref.fy.^2)), 1.0e-30)
    force_rel_err = f_err_num / f_err_den
    energy_rel_err = abs(epot_gpu - ref.epot) / max(abs(ref.epot), 1.0e-30)
    @printf("  [Custom r^-12 parity] force_rel_err = %.3e, energy_rel_err = %.3e (Float64 GPU vs O(N^2) ref)\n",
            force_rel_err, energy_rel_err)

    # 4B. 3-regime 2D melting demonstration for Kapfer & Krauth (2015) r^-12 soft disks
    # For U(r) = eps*(sigma/r)^12 at kT = eps, Kapfer & Krauth (PRL 114, 035702)
    # locate the liquid-hexatic-solid window near Gamma = rho*(beta*eps)^(1/6) ~ 0.99-1.01.
    nx_r12 = fast ? 16 : 32
    ny_r12 = fast ? 16 : 32
    eq_r12   = fast ? 5_000 : 40_000
    prod_r12 = fast ? 5_000 : 30_000
    n_fr_r12 = fast ? 10 : 25
    stride_r12 = prod_r12 ÷ n_fr_r12

    r12_specs = [
        (id="r12_liquid",  rho=0.850, label="r12_liquid",  seed=UInt64(9101)),
        (id="r12_hexatic", rho=0.995, label="r12_hexatic", seed=UInt64(9102)),
        (id="r12_solid",   rho=1.100, label="r12_solid",   seed=UInt64(9103)),
    ]

    r12_rows = Vector{Vector{String}}()
    for spec in r12_specs
        t0 = time()
        cfg = make_commensurate_hex_2d(nx_r12, ny_r12, spec.rho)
        rng = MersenneTwister(spec.seed)
        vels = maxwell_velocities_2d(cfg.N, T_target; rng=rng)
        CUDA.seed!(spec.seed)
        st = build_simulation(;
            N=cfg.N,
            box=(cfg.Lx, cfg.Ly),
            cutoff=rc,
            skin=0.35,
            cap=Int32(96),
            neigh_interval=10,
            epsilon=1.0,
            sigma=1.0,
            temperature=T_target,
            dt=dt,
            mass=1.0,
            nonbonded=:none,
            precision=:f64,
        )
        copyto!(st.rx, Float64[p[1] for p in cfg.positions])
        copyto!(st.ry, Float64[p[2] for p in cfg.positions])
        copyto!(st.vx, Float64[v[1] for v in vels])
        copyto!(st.vy, Float64[v[2] for v in vels])
        attach_pair_potential!(st, pot64)

        b_spec = baoab_fast(st; gamma=1.0, temperature=T_target, dt=dt)
        step_many!(st, b_spec, dt, eq_r12; compute_energy=false)

        gsd_name = "traj_$(spec.id).gsd"
        gsd_path = joinpath(outdir, gsd_name)
        P_vals = Float64[]
        T_vals = Float64[]
        U_vals = Float64[]

        gsd_open(gsd_path; append=false) do h
            for f in 1:n_fr_r12
                sub_steps = stride_r12 ÷ 4
                for _ in 1:4
                    step_many!(st, b_spec, dt, sub_steps - 1; compute_energy=false)
                    step!(st, b_spec, dt; compute_energy=true)
                    SC._engine_boundary!(st.engine, st)
                    K = total_kinetic_energy(st)
                    push!(T_vals, 2.0 * K / (2 * cfg.N))
                    push!(P_vals, mechanical_pressure(st))
                    push!(U_vals, total_potential_energy(st) / cfg.N)
                end
                write_gsd_frame!(h, st; step=f * stride_r12, types_names=["D"])
            end
        end

        nb = fast ? 4 : 8
        P_st = block_stats(P_vals; nblocks=nb)
        T_st = block_stats(T_vals; nblocks=nb)
        U_st = block_stats(U_vals; nblocks=nb)
        @printf("  [Custom r^-12] %-11s rho*=%.2f -> T*=%.4f, P*=%.4f±%.4f (%.2f s)\n",
                spec.id, spec.rho, T_st.mean, P_st.mean, P_st.sem, time() - t0)

        push!(r12_rows, String[
            spec.id,
            spec.label,
            @sprintf("%.4f", spec.rho),
            string(cfg.N),
            @sprintf("%.8f", cfg.Lx),
            @sprintf("%.8f", cfg.Ly),
            @sprintf("%.8f", cfg.a),
            @sprintf("%.6f", T_st.mean),
            @sprintf("%.6f", T_st.sem),
            @sprintf("%.6f", P_st.mean),
            @sprintf("%.6f", P_st.sem),
            @sprintf("%.6f", U_st.mean),
            string(n_fr_r12),
            gsd_name,
        ])
    end

    write_csv(
        joinpath(outdir, "r12_manifest.csv"),
        ["run_id", "label", "rho", "N", "Lx", "Ly", "a", "T_mean", "T_sem", "P_mean", "P_sem", "U_per_N", "n_frames", "gsd_file"],
        r12_rows,
    )
    return (; force_rel_err, energy_rel_err)
end

# ------------------------------------------------------------------------------
# 5. Main Driver
# ------------------------------------------------------------------------------

function main()
    t_start = time()
    fast = tutorial_fast()
    outdir = tutorial_out_dir(@__DIR__)

    nx = fast ? 24 : 64
    ny = fast ? 24 : 64
    N  = nx * ny
    T_target = 1.0
    dt = 0.004
    # Fast smoke mode uses uniform Float64 across Parts A/B/C to avoid dual-precision CUDA JIT;
    # production uses Float32 for the N=4096 WCA sweep (22k steps/s for ~2000 tau equilibration).
    wca_prec = fast ? Float64 : Float32

    println("==========================================================================")
    println("Tutorial T10: 2D Melting & the Hexatic Phase Transition (WCA + r^-12)")
    @printf("  Mode      : %s (N = %d = %dx%d commensurate hex, dt = %.4f, T* = %.2f)\n",
            fast ? "TUTORIAL_FAST" : "PRODUCTION", N, nx, ny, dt, T_target)
    println("  Output dir: ", outdir)
    println("==========================================================================")

    # Primary 2D WCA density sweep spanning liquid -> coexistence region -> putative hexatic -> solid
    wca_specs = if fast
        [
            (id="wca_r0820", rho=0.820, eq=5_000, prod=5_000, samp=200, nfr=10, seed=UInt64(1001)),
            (id="wca_r0880", rho=0.880, eq=5_000, prod=5_000, samp=200, nfr=10, seed=UInt64(1002)),
            (id="wca_r0900", rho=0.900, eq=6_000, prod=5_000, samp=200, nfr=10, seed=UInt64(1003)),
            (id="wca_r0910", rho=0.910, eq=6_000, prod=5_000, samp=200, nfr=10, seed=UInt64(1004)),
            (id="wca_r0918", rho=0.918, eq=6_000, prod=5_000, samp=200, nfr=10, seed=UInt64(1005)),
            (id="wca_r0945", rho=0.945, eq=5_000, prod=5_000, samp=200, nfr=10, seed=UInt64(1006)),
        ]
    else
        [
            # Isotropic liquid branch
            (id="wca_r0800", rho=0.800, eq=50_000,  prod=80_000,  samp=400, nfr=40, seed=UInt64(1001)),
            (id="wca_r0850", rho=0.850, eq=50_000,  prod=80_000,  samp=400, nfr=40, seed=UInt64(1002)),
            (id="wca_r0880", rho=0.880, eq=80_000,  prod=120_000, samp=400, nfr=40, seed=UInt64(1003)),
            (id="wca_r0892", rho=0.892, eq=140_000, prod=240_000, samp=600, nfr=40, seed=UInt64(1004)),
            # Liquid-hexatic coexistence window (finite-size N = 4,096)
            (id="wca_r0898", rho=0.898, eq=160_000, prod=280_000, samp=700, nfr=40, seed=UInt64(1005)),
            (id="wca_r0903", rho=0.903, eq=160_000, prod=280_000, samp=700, nfr=40, seed=UInt64(1006)),
            (id="wca_r0908", rho=0.908, eq=160_000, prod=280_000, samp=700, nfr=40, seed=UInt64(1007)),
            (id="wca_r0912", rho=0.912, eq=160_000, prod=280_000, samp=700, nfr=40, seed=UInt64(1008)),
            # Putative hexatic-to-solid crossover window (finite-size N = 4,096)
            (id="wca_r0916", rho=0.916, eq=160_000, prod=280_000, samp=700, nfr=40, seed=UInt64(1009)),
            (id="wca_r0919", rho=0.919, eq=160_000, prod=280_000, samp=700, nfr=40, seed=UInt64(1010)),
            # 2D triangular solid branch (long-range g6(r) plateau, quasi-long-range g_G(r) with eta_G <= 1/3)
            (id="wca_r0924", rho=0.924, eq=100_000, prod=160_000, samp=400, nfr=40, seed=UInt64(1011)),
            (id="wca_r0935", rho=0.935, eq=80_000,  prod=120_000, samp=400, nfr=40, seed=UInt64(1012)),
            (id="wca_r0955", rho=0.955, eq=50_000,  prod=80_000,  samp=400, nfr=40, seed=UInt64(1013)),
        ]
    end

    wca_rows = Vector{Vector{String}}()
    println("\n--- Part A: 2D WCA Equation of State & Melting Sweep (BAOABFast) ---")
    for spec in wca_specs
        t0 = time()
        res = run_wca_state!(;
            run_id=spec.id,
            rho=spec.rho,
            nx=nx,
            ny=ny,
            T_target=T_target,
            dt=dt,
            eq_steps=spec.eq,
            prod_steps=spec.prod,
            sample_every=spec.samp,
            n_gsd_frames=spec.nfr,
            seed=spec.seed,
            precision=wca_prec,
            thermostat_kind=:baoab,
            init_mode=:crystal,
            outdir=outdir,
        )
        @printf("  [WCA] %-10s rho*=%.4f (%6d eq + %6d prod) finished in %5.2f s -> %s, %s\n",
                res.run_id, res.rho, res.eq_steps, res.prod_steps, time() - t0, res.thermo_csv, res.gsd_file)
        push!(wca_rows, String[
            res.run_id,
            @sprintf("%.6f", res.rho),
            string(res.N),
            @sprintf("%.8f", res.Lx),
            @sprintf("%.8f", res.Ly),
            @sprintf("%.8f", res.a),
            res.precision,
            res.thermostat,
            res.init_mode,
            string(res.eq_steps),
            string(res.prod_steps),
            string(res.sample_every),
            string(res.gsd_every),
            string(res.n_frames),
            res.thermo_csv,
            res.gsd_file,
        ])
    end

    write_csv(
        joinpath(outdir, "wca_manifest.csv"),
        ["run_id", "rho", "N", "Lx", "Ly", "a", "precision", "thermostat", "init_mode",
         "eq_steps", "prod_steps", "sample_every", "gsd_every", "n_frames", "thermo_csv", "gsd_file"],
        wca_rows,
    )

    # Part B: Cross-checks (hex_random_2d + Float64 CSVR parity + liquid-quenched coexistence hysteresis)
    println("\n--- Part B: 2D API Cross-Checks (hex_random_2d + Float64 CSVR & Coexistence Hysteresis) ---")
    cc_specs = if fast
        [
            (id="cc_csvr_f64_r0820", rho=0.820, eq=4_000, prod=4_000, samp=200, nfr=8,  seed=UInt64(2001), prec=Float64, thermo=:csvr,  init=:hex_random),
            (id="cc_quench_r0900",   rho=0.900, eq=8_000, prod=8_000, samp=200, nfr=16, seed=UInt64(2002), prec=Float64, thermo=:baoab, init=:liquid_quench),
        ]
    else
        [
            (id="cc_csvr_f64_r0850", rho=0.850, eq=40_000,  prod=60_000,  samp=400, nfr=20, seed=UInt64(2001), prec=Float64, thermo=:csvr,  init=:hex_random),
            (id="cc_quench_r0903",   rho=0.903, eq=200_000, prod=200_000, samp=800, nfr=25, seed=UInt64(2002), prec=Float32, thermo=:baoab, init=:liquid_quench),
        ]
    end

    cc_rows = Vector{Vector{String}}()
    for spec in cc_specs
        t0 = time()
        res = run_wca_state!(;
            run_id=spec.id,
            rho=spec.rho,
            nx=nx,
            ny=ny,
            T_target=T_target,
            dt=dt,
            eq_steps=spec.eq,
            prod_steps=spec.prod,
            sample_every=spec.samp,
            n_gsd_frames=spec.nfr,
            seed=spec.seed,
            precision=spec.prec,
            thermostat_kind=spec.thermo,
            init_mode=spec.init,
            outdir=outdir,
        )
        @printf("  [CrossCheck] %-18s rho*=%.4f (%s/%s/%s) finished in %5.2f s\n",
                res.run_id, res.rho, res.precision, res.thermostat, res.init_mode, time() - t0)
        push!(cc_rows, String[
            res.run_id,
            @sprintf("%.6f", res.rho),
            string(res.N),
            @sprintf("%.8f", res.Lx),
            @sprintf("%.8f", res.Ly),
            @sprintf("%.8f", res.a),
            res.precision,
            res.thermostat,
            res.init_mode,
            string(res.eq_steps),
            string(res.prod_steps),
            string(res.sample_every),
            string(res.gsd_every),
            string(res.n_frames),
            res.thermo_csv,
            res.gsd_file,
        ])
    end

    write_csv(
        joinpath(outdir, "crosscheck_manifest.csv"),
        ["run_id", "rho", "N", "Lx", "Ly", "a", "precision", "thermostat", "init_mode",
         "eq_steps", "prod_steps", "sample_every", "gsd_every", "n_frames", "thermo_csv", "gsd_file"],
        cc_rows,
    )

    # Part C: Custom 2D GPU-isbits AbstractPairPotential (InversePower12Potential, Kapfer & Krauth 2015)
    println("\n--- Part C: Custom 2D GPU AbstractPairPotential (InversePower12Potential, r^-12) ---")
    r12_parity = run_custom_r12_benchmark!(; fast=fast, outdir=outdir)

    elapsed = time() - t_start
    write_csv(
        joinpath(outdir, "run_meta.csv"),
        ["key", "value"],
        [
            ["mode", fast ? "fast" : "production"],
            ["fast_mode", fast ? "1" : "0"],
            ["N", string(N)],
            ["nx", string(nx)],
            ["ny", string(ny)],
            ["T_target", @sprintf("%.4f", T_target)],
            ["dt", @sprintf("%.6f", dt)],
            ["r12_force_rel_err", @sprintf("%.6e", r12_parity.force_rel_err)],
            ["r12_energy_rel_err", @sprintf("%.6e", r12_parity.energy_rel_err)],
            ["elapsed_seconds", @sprintf("%.3f", elapsed)],
        ],
    )

    @printf("\nT10 run.jl completed in %.2f s (%s mode).\n", elapsed, fast ? "TUTORIAL_FAST" : "PRODUCTION")
end

main()
