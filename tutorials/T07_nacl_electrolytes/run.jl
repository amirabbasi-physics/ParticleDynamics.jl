# Tutorial T07: Aqueous NaCl Electrolytes — Hydration Shells, Solution Density & Ionic Transport (0–5 m)
# ======================================================================================================
# Showcases the ParticleDynamics v1.0.0 high-level Workflow API for multi-component aqueous electrolytes:
#   - Multi-type `PairTable` with automatic Lorentz-Berthelot mixing across 4 types (`:OW, :HW, :Na, :Cl`)
#     and active LJ type compaction (`HW` compacted out: 4 types -> 3 active LJ types)
#   - `ClusterPairList(force_accumulation=:fixed64)` associative 64-bit fixed-point pair accumulation on Float32
#   - C²-continuous `ESP(continuity=:c2)` with `CompactFFT` (real_cutoff = 1.00 nm in production)
#   - `RigidWaterConstraint` (`SETTLE` with `:df64` double-float precision) + intramolecular topology exclusions
#   - GPU-resident `StochasticCellRescaling` (`DeviceCRescale`) NPT density equilibration at 298.15 K, 1 bar
#   - Per-species `Group` / `TypeSelection(:OW / :Na / :Cl)` `MSDObservable` + `GSDWriter(write_unwrapped=true)`
#     for single-particle diffusion, Nernst-Einstein vs collective Einstein-Helfand ionic conductivity, and RDFs
#
# Force field (nm / kJ·mol⁻¹ / ps / amu / e):
#   - SPC/E water (Berendsen et al. 1987)
#   - Joung & Cheatham (2008) SPC/E NaCl parameters (J. Phys. Chem. B 112:9020, Table 4)
#
# Literature reproduced:
#   - Joung & Cheatham (2008), J. Phys. Chem. B 112, 9020-9041
#   - Joung & Cheatham (2009), J. Phys. Chem. B 113, 13279-13290
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T07_nacl_electrolytes/run.jl
#   julia --project tutorials/T07_nacl_electrolytes/run.jl

using ParticleDynamics
using CUDA
using Random
using LinearAlgebra
using Statistics
using Printf
using StaticArrays

include(joinpath(@__DIR__, "..", "_common.jl"))

# ------------------------------------------------------------------
# Physical constants & force field parameters (nm / kJ·mol⁻¹ / ps / e)
# ------------------------------------------------------------------

const KB_KJ       = 0.00831446261815324    # kJ / (mol·K)
const NA_MOL      = 6.02214076e23          # mol⁻¹
const BAR_TO_SIM  = 0.0602214076           # 1 bar = 0.0602214076 kJ/(mol·nm³)
const COULOMB_F   = 138.935458             # kJ·nm / (mol·e²)

const T_TARGET_K  = 298.15                 # K
const KT_TARGET   = KB_KJ * T_TARGET_K     # 2.47895703 kJ/mol
const P_TARGET_B  = 1.0                    # bar
const P_TARGET    = P_TARGET_B * BAR_TO_SIM
const KAPPA_T_BAR = 4.5e-5                 # bar⁻¹ (liquid water compressibility at 298.15 K)
const KAPPA_T     = KAPPA_T_BAR / BAR_TO_SIM

# SPC/E water geometry (r_OH = 0.10 nm, theta_HOH = 109.47 deg => r_HH = 0.163298 nm)
const SPCE_ROH    = 0.10
const SPCE_RHH    = 0.163298

# Atomic masses (amu = g/mol)
const MASS_OW     = 15.9994
const MASS_HW     = 1.008
const MASS_NA     = 22.98977
const MASS_CL     = 35.453
const MASS_H2O    = MASS_OW + 2.0 * MASS_HW
const MASS_NACL   = MASS_NA + MASS_CL

# Partial charges (e)
const Q_OW        = -0.8476
const Q_HW        = +0.4238
const Q_NA        = +1.0
const Q_CL        = -1.0

# Lennard-Jones sigma (nm) and epsilon (kJ/mol): SPC/E + Joung & Cheatham (2008) Table 4
const SIGMA_OW    = 0.316557
const EPS_OW      = 0.650194
const SIGMA_HW    = 0.0
const EPS_HW      = 0.0
const SIGMA_NA    = 0.2159538              # Rmin/2 = 1.212 Å -> σ = 2*1.212 / 2^(1/6) = 2.159538 Å
const EPS_NA      = 1.4754533              # 0.3526418 kcal/mol
const SIGMA_CL    = 0.4830453              # Rmin/2 = 2.711 Å -> σ = 2*2.711 / 2^(1/6) = 4.830453 Å
const EPS_CL      = 0.05349244             # 0.0127850 kcal/mol

# ------------------------------------------------------------------
# Initial configuration builder: dispersed aqueous NaCl + exact SPC/E
# ------------------------------------------------------------------

"""
    build_nacl_system(n_water, n_pairs; seed) -> (; system, triples, L0, total_mass, molality)

Place `n_water` rigid SPC/E water molecules (random orientations, exact `r_OH` and
`r_HH`) and `n_pairs` dispersed `Na+`/`Cl-` ion pairs on a randomized cubic site
lattice with zero initial overlaps, Maxwell-Boltzmann velocities at `T_TARGET_K`,
and intramolecular water exclusions in `Topology`.
"""
function build_nacl_system(n_water::Int, n_pairs::Int; seed::UInt64)
    rng = MersenneTwister(seed)
    n_sites = n_water + 2 * n_pairs
    ng = ceil(Int, cbrt(n_sites))

    # Start ~3% expanded above equilibrium L so NPT settles rapidly with zero grid-shrink replays
    v_est = n_water * 0.0303 + n_pairs * 0.029
    L0 = cbrt(v_est) * 1.03
    a = L0 / ng

    # Generate all cubic grid centers and randomly permute so ions start homogeneously dispersed
    grid_pts = Vector{SVector{3,Float64}}(undef, ng^3)
    idx = 0
    for ix in 0:(ng - 1), iy in 0:(ng - 1), iz in 0:(ng - 1)
        idx += 1
        grid_pts[idx] = SVector{3,Float64}(
            (ix + 0.5) * a - 0.5 * L0,
            (iy + 0.5) * a - 0.5 * L0,
            (iz + 0.5) * a - 0.5 * L0,
        )
    end
    perm = randperm(rng, length(grid_pts))

    function mic_dist(p1::SVector{3,Float64}, p2::SVector{3,Float64}, L::Float64)
        dx = p1[1] - p2[1]; dx -= L * round(dx / L)
        dy = p1[2] - p2[2]; dy -= L * round(dy / L)
        dz = p1[3] - p2[3]; dz -= L * round(dz / L)
        return sqrt(dx*dx + dy*dy + dz*dz)
    end

    # Place Cl- (largest sigma = 0.483 nm) first with min spacing >= 0.42 nm, then Na+ (>= 0.30 nm from ions),
    # then assign remaining sites to rigid water molecules.
    used = falses(length(grid_pts))
    cl_sites = Int[]
    na_sites = Int[]
    w_sites  = Int[]

    for p_idx in perm
        length(cl_sites) >= n_pairs && break
        pt = grid_pts[p_idx]
        if all(s -> mic_dist(pt, grid_pts[s], L0) >= 0.42, cl_sites)
            push!(cl_sites, p_idx)
            used[p_idx] = true
        end
    end
    for p_idx in perm
        length(cl_sites) >= n_pairs && break
        used[p_idx] && continue
        push!(cl_sites, p_idx)
        used[p_idx] = true
    end

    for p_idx in perm
        length(na_sites) >= n_pairs && break
        used[p_idx] && continue
        pt = grid_pts[p_idx]
        if all(s -> mic_dist(pt, grid_pts[s], L0) >= 0.30, cl_sites) &&
           all(s -> mic_dist(pt, grid_pts[s], L0) >= 0.30, na_sites)
            push!(na_sites, p_idx)
            used[p_idx] = true
        end
    end
    for p_idx in perm
        length(na_sites) >= n_pairs && break
        used[p_idx] && continue
        push!(na_sites, p_idx)
        used[p_idx] = true
    end

    for p_idx in perm
        length(w_sites) >= n_water && break
        used[p_idx] && continue
        push!(w_sites, p_idx)
        used[p_idx] = true
    end
    @assert length(cl_sites) == n_pairs && length(na_sites) == n_pairs && length(w_sites) == n_water

    # Exact H-O-H half-angle geometry
    theta = 2.0 * asin(SPCE_RHH / (2.0 * SPCE_ROH))
    cos_th = cos(theta)
    sin_th = sin(theta)

    N = 3 * n_water + 2 * n_pairs
    positions  = Vector{SVector{3,Float64}}(undef, N)
    velocities = Vector{SVector{3,Float64}}(undef, N)
    typeids    = Vector{Int32}(undef, N)
    triples    = Vector{NTuple{3,Int32}}(undef, n_water)
    exclusions = Vector{Tuple{Int32,Int32}}(undef, 3 * n_water)

    wrap(x, L) = x - L * round(x / L)
    wrap3(v, L) = SVector{3,Float64}(wrap(v[1], L), wrap(v[2], L), wrap(v[3], L))

    # 1. Rigid SPC/E water molecules (indices 1 .. 3*n_water)
    for w in 1:n_water
        o_pos = grid_pts[w_sites[w]]
        # Uniform random 3D molecular orientation
        u = normalize(SVector{3,Float64}(randn(rng), randn(rng), randn(rng)))
        t = SVector{3,Float64}(randn(rng), randn(rng), randn(rng))
        p = normalize(cross(u, t))
        h1_pos = wrap3(o_pos + SPCE_ROH * u, L0)
        h2_pos = wrap3(o_pos + SPCE_ROH * (cos_th * u + sin_th * p), L0)

        io  = Int32(3 * w - 2)
        ih1 = Int32(3 * w - 1)
        ih2 = Int32(3 * w)
        positions[io]  = wrap3(o_pos, L0)
        positions[ih1] = h1_pos
        positions[ih2] = h2_pos

        typeids[io]  = Int32(1)   # :OW
        typeids[ih1] = Int32(2)   # :HW
        typeids[ih2] = Int32(2)   # :HW

        triples[w] = (io, ih1, ih2)
        exclusions[3 * w - 2] = (io, ih1)
        exclusions[3 * w - 1] = (io, ih2)
        exclusions[3 * w]     = (ih1, ih2)
    end

    # 2. Na+ ions
    base_na = 3 * n_water
    for k in 1:n_pairs
        p = grid_pts[na_sites[k]]
        positions[base_na + k] = wrap3(p, L0)
        typeids[base_na + k]   = Int32(3)   # :Na
    end

    # 3. Cl- ions
    base_cl = 3 * n_water + n_pairs
    for k in 1:n_pairs
        p = grid_pts[cl_sites[k]]
        positions[base_cl + k] = wrap3(p, L0)
        typeids[base_cl + k]   = Int32(4)   # :Cl
    end

    # Maxwell-Boltzmann initial velocities with zero total linear momentum
    mass_by_tid = (MASS_OW, MASS_HW, MASS_NA, MASS_CL)
    px = 0.0; py = 0.0; pz = 0.0; mtot = 0.0
    vx = Vector{Float64}(undef, N)
    vy = Vector{Float64}(undef, N)
    vz = Vector{Float64}(undef, N)
    for i in 1:N
        mi = mass_by_tid[typeids[i]]
        sig_v = sqrt(KT_TARGET / mi)
        vx[i] = sig_v * randn(rng)
        vy[i] = sig_v * randn(rng)
        vz[i] = sig_v * randn(rng)
        px += mi * vx[i]; py += mi * vy[i]; pz += mi * vz[i]
        mtot += mi
    end
    vx .-= px / mtot; vy .-= py / mtot; vz .-= pz / mtot
    for i in 1:N
        velocities[i] = SVector{3,Float64}(vx[i], vy[i], vz[i])
    end

    system = ParticleSystem(
        positions;
        box        = PeriodicBox((L0, L0, L0)),
        velocities = velocities,
        types      = [:OW, :HW, :Na, :Cl],
        typeids    = typeids,
        masses     = Dict(:OW => MASS_OW, :HW => MASS_HW, :Na => MASS_NA, :Cl => MASS_CL),
        charges    = Dict(:OW => Q_OW, :HW => Q_HW, :Na => Q_NA, :Cl => Q_CL),
        topology   = Topology(exclusions=exclusions),
    )

    molality = n_pairs / (n_water * MASS_H2O * 1e-3)   # mol NaCl / kg H2O
    total_mass = n_water * MASS_H2O + n_pairs * MASS_NACL
    return (; system, triples, L0, total_mass, molality, N)
end

"""Subtract total mass-weighted center-of-mass velocity on GPU."""
function zero_com_momentum!(sim::Simulation)
    st = state(sim)
    SimulationCore._engine_boundary!(st.engine, st)
    T = eltype(st.vx)
    vx = Float64.(Array(st.vx))
    vy = Float64.(Array(st.vy))
    vz = Float64.(Array(st.vz))
    m  = Float64.(Array(st.mass_particle))
    mtot = sum(m)
    vcmx = sum(m .* vx) / mtot
    vcmy = sum(m .* vy) / mtot
    vcmz = sum(m .* vz) / mtot
    copyto!(st.vx, T.(vx .- vcmx))
    copyto!(st.vy, T.(vy .- vcmy))
    copyto!(st.vz, T.(vz .- vcmz))
    if st.rigid_water !== nothing
        ws = st.rigid_water.workspace
        box = ParticleDynamics.RigidWaterConstraints._water_box(ws, st.box3)
        ParticleDynamics.RigidWaterConstraints.constrain_velocities!(
            ws, st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, box
        )
    end
    SimulationCore.invalidate_forces!(st)
    return sim
end

"""Measure maximum rigid-water bond/HH constraint error (nm) on host."""
function max_settle_error(st::SimulationState, triples::Vector{NTuple{3,Int32}})
    SimulationCore._engine_boundary!(st.engine, st)
    rx = Float64.(Array(st.rx)); ry = Float64.(Array(st.ry)); rz = Float64.(Array(st.rz))
    Lx, Ly, Lz = Float64.(st.box3)
    maxerr = 0.0
    for (o, h1, h2) in triples
        for (a, b, target) in ((o, h1, SPCE_ROH), (o, h2, SPCE_ROH), (h1, h2, SPCE_RHH))
            dx = rx[b] - rx[a]; dx -= Lx * round(dx / Lx)
            dy = ry[b] - ry[a]; dy -= Ly * round(dy / Ly)
            dz = rz[b] - rz[a]; dz -= Lz * round(dz / Lz)
            err = abs(sqrt(dx*dx + dy*dy + dz*dz) - target)
            err > maxerr && (maxerr = err)
        end
    end
    return maxerr
end

# ------------------------------------------------------------------
# Single concentration driver: NPT density -> NVT structure & transport
# ------------------------------------------------------------------

function run_concentration(;
    id::String,
    label::String,
    n_water::Int,
    n_pairs::Int,
    rc::Float64,
    buffer::Float64,
    dt::Float64,
    npt_eq_steps::Int,
    npt_prod_steps::Int,
    npt_sample_every::Int,
    nvt_settle_steps::Int,
    nvt_windows::Int,
    nvt_win_steps::Int,
    msd_every::Int,
    gsd_every::Int,
    seed::UInt64,
    outdir::String,
)
    t0 = time()
    built = build_nacl_system(n_water, n_pairs; seed=seed)
    has_ions = n_pairs > 0

    @printf("\n[%s] %s  (N_H2O=%d, N_NaCl=%d, N_atoms=%d, m=%.3f mol/kg, L0=%.3f nm, rc=%.2f nm)\n",
            id, label, n_water, n_pairs, built.N, built.molality, built.L0, rc)

    # Groups & TypeSelection for per-species observables
    all_grp = Group(:all, AllSelection())
    ow_grp  = Group(:ow, TypeSelection(:OW))
    na_grp  = Group(:na, TypeSelection(:Na))
    cl_grp  = Group(:cl, TypeSelection(:Cl))
    groups  = has_ions ? Groups(all_grp, ow_grp, na_grp, cl_grp) : Groups(all_grp, ow_grp)

    # Multi-type PairTable with automatic Lorentz-Berthelot mixing + active LJ type compaction
    # (4 types -> 3 active LJ types: OW, Na, Cl; HW has epsilon=0 and is compacted out!)
    pt = PairTable(
        type_names = [:OW, :HW, :Na, :Cl],
        sigma      = [SIGMA_OW, SIGMA_HW, SIGMA_NA, SIGMA_CL],
        epsilon    = [EPS_OW,   EPS_HW,   EPS_NA,   EPS_CL],
        cutoff     = rc,
    )

    lj_force = LennardJones(
        pair_table   = pt,
        pairs        = :neighborlist,
        neighborlist = ClusterPairList(buffer=buffer, force_accumulation=:fixed64),
        vdw_modifier = :none,
    )
    esp_force = ESP(
        coulomb_prefactor = COULOMB_F,
        real_cutoff       = rc,
        tolerance         = 1e-4,
        continuity        = :c2,
        exclusions        = :topology,
    )
    forces = Force[lj_force, esp_force]

    rw_constraint = RigidWaterConstraint(
        built.triples;
        oh          = SPCE_ROH,
        hh          = SPCE_RHH,
        settle_mode = :df64,
    )

    # Observables (include MSDObservable from initial build so unwrapped buffers are allocated on GPU)
    thermo = ThermodynamicObservable(all_grp; name=:thermo)
    press  = PressureObservable(name=:press)
    msd_ow = MSDObservable(ow_grp; name=:msd_ow)
    obs_list = if has_ions
        msd_na = MSDObservable(na_grp; name=:msd_na)
        msd_cl = MSDObservable(cl_grp; name=:msd_cl)
        Observable[thermo, press, msd_ow, msd_na, msd_cl]
    else
        msd_na = nothing
        msd_cl = nothing
        Observable[thermo, press, msd_ow]
    end

    # --- Stage 1 & 2: NPT equilibration + production (reuse same DeviceCRescale & CSVR engine!) ---
    baro_npt = StochasticCellRescaling(
        pressure        = P_TARGET,
        kT              = KT_TARGET,
        compressibility = KAPPA_T,
        tau             = 1.5,
        interval        = 10,
        seed            = seed + UInt64(1000),
    )
    sim = Simulation(
        built.system;
        groups      = groups,
        integrator  = Integrator(
            dt          = dt,
            scheme      = VelocityVerlet(),
            forces      = forces,
            methods     = [ConstantVolume(all_grp; thermostat=CSVR(kT=KT_TARGET, tau=0.5, interval=1))],
            constraints = [rw_constraint],
            barostat    = baro_npt,
        ),
        observables = obs_list,
        writers     = Writer[],
        precision   = Float32,
        seed        = seed,
    )
    t_prep = time()
    prepare!(sim)
    prep_s = time() - t_prep

    st = state(sim)
    npt_device_attached = sim.metadata[:barostat_context].device_attached
    es_mesh = ParticleDynamics.Electrostatics.solver_mesh(st.electrostatics)
    has_compact_fft = st.electrostatics.ws.compact_fft !== nothing

    @printf("  Engine check (prep %.2f s): DeviceCRescale=%s, ESP(:c2) mesh=%s, CompactFFT=%s\n",
            prep_s, string(npt_device_attached), string(es_mesh), string(has_compact_fft))

    t_eq = time()
    run!(sim, Stage(:npt_eq, steps=npt_eq_steps; reset_step=0, progress=false))
    eq_s = time() - t_eq

    # Inspect cluster engine diagnostics after first run initializes DeviceEngine
    SimulationCore._engine_boundary!(st.engine, st)
    cl_eng = st.cluster
    n_act_lj = cl_eng === nothing ? -1 : Int(cl_eng.n_act)
    use_fixed64 = cl_eng === nothing ? false : cl_eng.use_fixed64
    @printf("  ClusterPairList check (npt_eq %.2f s): active_LJ_types=%d (from 4 types), fixed64=%s, L_after_eq=%.4f nm\n",
            eq_s, n_act_lj, string(use_fixed64), Float64(st.box3[1]))

    # --- Stage 2: NPT production for equilibrium density (same integrator, zero rebuild) ---
    npt_csv_name = "npt_$(id).csv"
    npt_csv_path = joinpath(outdir, npt_csv_name)
    npt_writer = TableWriter(
        npt_csv_path;
        every       = npt_sample_every,
        observables = [
            thermo => [:temperature, :potential_energy],
            press  => [:pressure, :volume, :Lx],
        ],
        mode        = :replace,
    )
    sim.writers = Writer[npt_writer]
    prepare!(sim)
    t_npt = time()
    run!(sim, Stage(:npt_prod, steps=npt_prod_steps; reset_step=0, reset_observables=true, progress=false))
    npt_elapsed = time() - t_npt

    # Compute equilibrium NPT mean volume and target cubic box length L_eq
    npt_cols = read_csv_columns(npt_csv_path)
    vols_npt = col_f64(npt_cols, "press.volume")
    T_npt_vec = col_f64(npt_cols, "thermo.temperature") ./ KB_KJ
    V_eq = mean(vols_npt)
    L_eq = cbrt(V_eq)
    rho_eq = built.total_mass / (602.214076 * V_eq)
    @printf("  NPT prod (%.1f ps, %.2f s, %.0f st/s): <T>=%.2f K, <L>=%.4f nm, <rho>=%.4f g/cm³\n",
            npt_prod_steps * dt, npt_elapsed, npt_prod_steps / max(npt_elapsed, 1e-6),
            mean(T_npt_vec), L_eq, rho_eq)

    # --- Stage 3: Lock exact equilibrium volume L_eq and switch to NVT (weak CSVR tau=2.0 ps) ---
    sim.writers = Writer[]
    SimulationCore._engine_boundary!(st.engine, st)
    set_cell_and_molecules!(st, (L_eq, L_eq, L_eq))
    zero_com_momentum!(sim)

    sim.integrator = Integrator(
        dt          = dt,
        scheme      = VelocityVerlet(),
        forces      = forces,
        methods     = [ConstantVolume(all_grp; thermostat=CSVR(kT=KT_TARGET, tau=2.0, interval=1))],
        constraints = [rw_constraint],
        barostat    = nothing,
    )
    prepare!(sim)
    run!(sim, Stage(:nvt_settle, steps=nvt_settle_steps; reset_step=0, progress=false))
    SimulationCore._engine_boundary!(st.engine, st)
    SimulationCore.sync_unwrapped!(st)

    # --- Stage 4: NVT production with multi-window GPU MSDObservable + continuous unwrapped GSD ---
    gsd_name = "traj_$(id).gsd"
    gsd_path = joinpath(outdir, gsd_name)
    rm(gsd_path; force=true)

    msd_obs_reqs = if has_ions
        Any[
            msd_ow => [:msd, :elapsed_time],
            msd_na => [:msd],
            msd_cl => [:msd],
            thermo => [:temperature],
        ]
    else
        Any[
            msd_ow => [:msd, :elapsed_time],
            thermo => [:temperature],
        ]
    end

    n_msd_samples = nvt_win_steps ÷ msd_every
    n_msd_pts     = n_msd_samples + 1
    msd_times     = zeros(Float64, n_msd_pts)
    msd_ow_mat    = zeros(Float64, n_msd_pts, nvt_windows)
    msd_na_mat    = has_ions ? zeros(Float64, n_msd_pts, nvt_windows) : zeros(Float64, 0, 0)
    msd_cl_mat    = has_ions ? zeros(Float64, n_msd_pts, nvt_windows) : zeros(Float64, 0, 0)
    nvt_temps_K   = Float64[]

    msd_writer = InMemoryWriter(
        every       = msd_every,
        observables = msd_obs_reqs,
        write_start = false,
    )
    gsd_writer = GSDWriter(
        gsd_path;
        every           = gsd_every,
        write_unwrapped = true,
        write_start     = false,
        sync_on_write   = false,
        mode            = :replace,
    )
    sim.writers = Writer[msd_writer, gsd_writer]
    prepare!(sim)
    reset_step!(sim, 0)

    t_nvt = time()
    for w in 1:nvt_windows
        # Re-zero total COM velocity at the start of every NVT window so residual Float32
        # PME/SETTLE force drift does not accumulate across consecutive windows and bias
        # lab-frame online MSDObservable relative to COM-subtracted offline GSD MSD.
        # (Positions and unwrapped coordinates are untouched, keeping the GSD continuous.)
        zero_com_momentum!(sim)
        empty!(msd_writer)
        run!(sim, Stage(:nvt_prod, steps=nvt_win_steps; reset_observables=true, progress=false))
        d = recorded_data(msd_writer)
        @assert length(d.msd_ow.msd) == n_msd_samples "Expected $(n_msd_samples) MSD pts, got $(length(d.msd_ow.msd))"
        if w == 1
            msd_times[1] = 0.0
            msd_times[2:end] .= Float64.(d.msd_ow.elapsed_time)
        end
        msd_ow_mat[1, w] = 0.0
        msd_ow_mat[2:end, w] .= Float64.(d.msd_ow.msd)
        if has_ions
            msd_na_mat[1, w] = 0.0
            msd_na_mat[2:end, w] .= Float64.(d.msd_na.msd)
            msd_cl_mat[1, w] = 0.0
            msd_cl_mat[2:end, w] .= Float64.(d.msd_cl.msd)
        end
        append!(nvt_temps_K, Float64.(d.thermo.temperature) ./ KB_KJ)
    end
    nvt_elapsed = time() - t_nvt
    total_nvt_steps = nvt_windows * nvt_win_steps

    # Write GPU MSDObservable curves (mean, sem, and individual windows for OW, Na, Cl)
    msd_csv_name = "msd_gpu_$(id).csv"
    msd_csv_path = joinpath(outdir, msd_csv_name)
    msd_header = String["elapsed_time", "ow_mean", "ow_sem"]
    for w in 1:nvt_windows
        push!(msd_header, "ow_w$(w)")
    end
    if has_ions
        append!(msd_header, ["na_mean", "na_sem"])
        for w in 1:nvt_windows; push!(msd_header, "na_w$(w)"); end
        append!(msd_header, ["cl_mean", "cl_sem"])
        for w in 1:nvt_windows; push!(msd_header, "cl_w$(w)"); end
    end
    msd_rows = Vector{Vector{String}}(undef, n_msd_pts)
    for k in 1:n_msd_pts
        row = String[@sprintf("%.6f", msd_times[k])]
        ow_v = @view msd_ow_mat[k, :]
        push!(row, @sprintf("%.10e", mean(ow_v)), @sprintf("%.10e", nvt_windows > 1 ? std(ow_v) / sqrt(nvt_windows) : 0.0))
        for w in 1:nvt_windows; push!(row, @sprintf("%.10e", msd_ow_mat[k, w])); end
        if has_ions
            na_v = @view msd_na_mat[k, :]
            push!(row, @sprintf("%.10e", mean(na_v)), @sprintf("%.10e", nvt_windows > 1 ? std(na_v) / sqrt(nvt_windows) : 0.0))
            for w in 1:nvt_windows; push!(row, @sprintf("%.10e", msd_na_mat[k, w])); end
            cl_v = @view msd_cl_mat[k, :]
            push!(row, @sprintf("%.10e", mean(cl_v)), @sprintf("%.10e", nvt_windows > 1 ? std(cl_v) / sqrt(nvt_windows) : 0.0))
            for w in 1:nvt_windows; push!(row, @sprintf("%.10e", msd_cl_mat[k, w])); end
        end
        msd_rows[k] = row
    end
    write_csv(msd_csv_path, msd_header, msd_rows)

    settle_err = max_settle_error(st, built.triples)
    n_gsd_frames = total_nvt_steps ÷ gsd_every
    @printf("  NVT prod (%.1f ps, %.2f s, %.0f st/s): <T>=%.2f K, GSD=%d frames, max_SETTLE_err=%.2e nm\n",
            total_nvt_steps * dt, nvt_elapsed, total_nvt_steps / max(nvt_elapsed, 1e-6),
            mean(nvt_temps_K), n_gsd_frames, settle_err)

    sim.writers = Writer[]
    return String[
        id,
        label,
        string(n_water),
        string(n_pairs),
        string(built.N),
        @sprintf("%.6f", built.molality),
        @sprintf("%.6f", built.total_mass),
        @sprintf("%.6f", rc),
        @sprintf("%.6f", dt),
        @sprintf("%.8f", L_eq),
        @sprintf("%.8f", V_eq),
        string(npt_prod_steps),
        string(total_nvt_steps),
        string(nvt_windows),
        string(nvt_win_steps),
        string(msd_every),
        string(gsd_every),
        string(n_gsd_frames),
        string(n_act_lj),
        string(use_fixed64),
        string(has_compact_fft),
        string(npt_device_attached),
        @sprintf("%.4e", settle_err),
        @sprintf("%.4f", mean(nvt_temps_K)),
        @sprintf("%.2f", time() - t0),
        npt_csv_name,
        msd_csv_name,
        gsd_name,
    ]
end

# ------------------------------------------------------------------
# Main sweep across 0 m, 1 m, 3 m, 5 m aqueous NaCl
# ------------------------------------------------------------------

function main()
    t_start = time()
    fast = tutorial_fast()
    outdir = tutorial_out_dir(@__DIR__)

    dt = 0.002   # 2 fs

    if fast
        # Smoke mode (< 60 s GPU execution): 216 H2O (L ≈ 1.88-1.93 nm), rc = 0.80 nm
        n_water          = 216
        rc               = 0.80
        buffer           = 0.08
        npt_eq_steps     = 3_000      # 6 ps
        npt_prod_steps   = 5_000      # 10 ps
        npt_sample_every = 100        # 0.2 ps
        nvt_settle_steps = 1_000      # 2 ps
        nvt_windows_pure = 2
        nvt_windows_salt = 2
        nvt_win_steps    = 6_000      # 12 ps/window -> 24 ps total
        msd_every        = 200        # 0.4 ps (aligned with GSD for 199-step superbatches)
        gsd_every        = 200        # 0.4 ps -> 60 frames
        pair_counts      = (0, 4, 12, 20)
    else
        # Production mode: 1000 H2O (L ≈ 3.11-3.20 nm), rc = 1.00 nm
        n_water          = 1_000
        rc               = 1.00
        buffer           = 0.10
        npt_eq_steps     = 40_000     # 80 ps NPT equilibration
        npt_prod_steps   = 150_000    # 300 ps NPT density production
        npt_sample_every = 500        # 1.0 ps (300 samples)
        nvt_settle_steps = 10_000     # 20 ps NVT settle at <L>_NPT
        nvt_windows_pure = 10         # 500 ps NVT for pure water (0 m)
        nvt_windows_salt = 16         # 800 ps NVT for 1 m, 3 m, 5 m (8 blocks x 100 ps!)
        nvt_win_steps    = 25_000     # 50 ps/window
        msd_every        = 500        # 1.0 ps (aligned with GSD -> 499-step superbatches)
        gsd_every        = 500        # 1.0 ps -> 500 frames (pure), 800 frames (salt)
        pair_counts      = (0, 18, 54, 90)
    end

    specs = [
        (id="c0_pure", label="0.0 m (pure SPC/E)", n_pairs=pair_counts[1], nwin=nvt_windows_pure, seed=UInt64(701)),
        (id="c1_1m",   label="1.0 m NaCl",         n_pairs=pair_counts[2], nwin=nvt_windows_salt, seed=UInt64(702)),
        (id="c3_3m",   label="3.0 m NaCl",         n_pairs=pair_counts[3], nwin=nvt_windows_salt, seed=UInt64(703)),
        (id="c5_5m",   label="5.0 m NaCl",         n_pairs=pair_counts[4], nwin=nvt_windows_salt, seed=UInt64(704)),
    ]

    println("==========================================================================")
    println("Tutorial T07: Aqueous NaCl Electrolytes (SPC/E + Joung & Cheatham 2008)")
    @printf("  Mode       : %s (N_H2O = %d, dt = %.3f ps, rc = %.2f nm)\n",
            fast ? "TUTORIAL_FAST" : "PRODUCTION", n_water, dt, rc)
    @printf("  State      : T = %.2f K (kT = %.4f kJ/mol), P = %.1f bar\n",
            T_TARGET_K, KT_TARGET, P_TARGET_B)
    println("  Output dir : ", outdir)
    println("==========================================================================")

    manifest_rows = Vector{Vector{String}}()
    for sp in specs
        row = run_concentration(;
            id               = sp.id,
            label            = sp.label,
            n_water          = n_water,
            n_pairs          = sp.n_pairs,
            rc               = rc,
            buffer           = buffer,
            dt               = dt,
            npt_eq_steps     = npt_eq_steps,
            npt_prod_steps   = npt_prod_steps,
            npt_sample_every = npt_sample_every,
            nvt_settle_steps = nvt_settle_steps,
            nvt_windows      = sp.nwin,
            nvt_win_steps    = nvt_win_steps,
            msd_every        = msd_every,
            gsd_every        = gsd_every,
            seed             = sp.seed,
            outdir           = outdir,
        )
        push!(manifest_rows, row)
    end

    write_csv(
        joinpath(outdir, "manifest.csv"),
        [
            "run_id", "label", "n_water", "n_pairs", "N_atoms", "molality", "total_mass",
            "rc", "dt", "L_eq", "V_eq", "npt_prod_steps", "nvt_prod_steps",
            "nvt_windows", "nvt_win_steps", "msd_every", "gsd_every", "n_gsd_frames",
            "active_lj_types", "use_fixed64", "compact_fft", "device_crescale",
            "max_settle_err_nm", "T_nvt_mean_K", "elapsed_s",
            "npt_csv", "msd_csv", "gsd_file",
        ],
        manifest_rows,
    )

    elapsed = time() - t_start
    write_csv(
        joinpath(outdir, "run_meta.csv"),
        ["mode", "n_water", "rc", "dt", "elapsed_seconds"],
        [[fast ? "fast" : "production", string(n_water), @sprintf("%.4f", rc), @sprintf("%.4f", dt), @sprintf("%.3f", elapsed)]],
    )
    @printf("\nT07 run.jl completed in %.2f s (%s mode).\n", elapsed, fast ? "TUTORIAL_FAST" : "PRODUCTION")
end

main()
