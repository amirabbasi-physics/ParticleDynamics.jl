# Tutorial T04: Rigid Water Benchmark — SPC/E vs TIP3P Bulk Structure,
#               Thermodynamics & Dielectric Constant
# ======================================================================
# Showcases the ParticleDynamics v1.0.0 high-level biomolecular/aqueous
# Workflow stack in GROMACS units (nm / kJ·mol⁻¹ / u / ps / e), Float32
# with deterministic fixed-point force accumulation:
#   - `ClusterPairList(force_accumulation=:fixed64)` + `PairTable`
#   - `ESP(continuity=:c2)` + `CompactFFT` + `tune_electrostatics`
#   - `RigidWaterConstraint` (`SETTLE`/`RATTLE`, `settle_mode=:df64`)
#   - BOTH GPU-resident barostats:
#       1. `StochasticCellRescaling` (`DeviceCRescale`)
#       2. `MonteCarloBarostat(scale=:molecules)` (`DeviceMonteCarloBarostat`)
#   - BOTH thermostats: `BAOABFast()` (`Langevin`) and `CSVR`
#   - `ThermodynamicObservable`, `PressureObservable`, `BoxObservable`,
#     `TableWriter`, `InMemoryWriter`, and GPU-batched `step_many!`
#
# Reproduces:
#   1. Berendsen, Grigera & Straatsma (1987), J. Phys. Chem. 91, 6269 (SPC/E)
#   2. Jorgensen et al. (1983), J. Chem. Phys. 79, 926 (TIP3P)
#   3. Vega & Abascal (2011), Phys. Chem. Chem. Phys. 13, 19663-19688
#      (density, compressibility, dielectric constant, and g_OO(r) structure)
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T04_rigid_water_spce_tip3p/run.jl
#   julia --project tutorials/T04_rigid_water_spce_tip3p/run.jl

using ParticleDynamics
using CUDA
using LinearAlgebra
using Random
using Statistics
using Printf
using StaticArrays

include(joinpath(@__DIR__, "..", "_common.jl"))

# ------------------------------------------------------------------
# Physical constants (CODATA 2018, GROMACS units: nm, kJ/mol, u, ps)
# ------------------------------------------------------------------

const NA_MOL        = 6.02214076e23
const KB_GROMACS    = 0.00831446261815324    # kJ / (mol * K)
const KE_GROMACS    = 138.93545764498226     # kJ * nm / (mol * e^2)
const BAR_TO_GM     = 0.0602214076           # kJ / (mol * nm^3) per bar
const TEMP_K        = 298.15                 # K
const KT_GROMACS    = KB_GROMACS * TEMP_K    # 2.47895703 kJ/mol
const P_1BAR_GM     = 1.0 * BAR_TO_GM        # 0.0602214076 kJ/(mol*nm^3)
const KAPPA_WATER   = 4.5e-5 / BAR_TO_GM     # nm^3 * mol / kJ (nominal water compressibility)

const MASS_O        = 15.9994                # u (g/mol)
const MASS_H        = 1.008                  # u (g/mol)
const MASS_H2O      = MASS_O + 2.0 * MASS_H  # 18.0154 g/mol

# Classic 3-site rigid water models (Vega & Abascal 2011, Table 1)
struct WaterModel
    id::String
    label::String
    sigma_o::Float64     # nm
    epsilon_o::Float64   # kJ/mol
    q_o::Float64         # e
    q_h::Float64         # e
    oh::Float64          # nm
    hh::Float64          # nm
end

const SPCE_MODEL = WaterModel(
    "spce",
    "SPC/E",
    0.316557,
    0.650194,
    -0.8476,
    0.4238,
    0.1000,
    0.1632980861840232,  # 2 * 0.1 * sin(109.47 deg / 2)
)

const TIP3P_MODEL = WaterModel(
    "tip3p",
    "TIP3P",
    0.315061,
    0.636386,
    -0.8340,
    0.4170,
    0.09572,
    0.15139006545247014, # 2 * 0.09572 * sin(104.52 deg / 2)
)

@inline mic(d::Float64, L::Float64) = d - L * round(d / L)

# ------------------------------------------------------------------
# System builder: cubic lattice of rigid waters with exact geometry
# ------------------------------------------------------------------

"""Build an `nc × nc × nc` cubic box of `nc^3` rigid water molecules with exact `(oh, hh)` geometry."""
function build_water_system(model::WaterModel, nc::Int; rho_init_gcm3::Float64=0.985, seed::UInt64=UInt64(42))
    rng = MersenneTwister(seed)
    n_mol = nc^3
    N = 3 * n_mol
    # Volume in nm^3 from target mass density: rho = n_mol * M_w / (602.214076 * V)
    V0 = n_mol * MASS_H2O / (602.214076 * rho_init_gcm3)
    L0 = cbrt(V0)
    a = L0 / nc
    theta = 2.0 * asin(model.hh / (2.0 * model.oh))
    c_th = cos(theta)
    s_th = sin(theta)

    positions = Vector{SVector{3,Float64}}(undef, N)
    typeids = Vector{Int32}(undef, N)
    masses_vec = Vector{Float64}(undef, N)
    triples = Vector{NTuple{3,Int32}}(undef, n_mol)
    exclusions = Vector{Tuple{Int32,Int32}}(undef, 3 * n_mol)
    molecules = Vector{Vector{Int32}}(undef, n_mol)

    m_idx = 0
    for ix in 0:(nc - 1), iy in 0:(nc - 1), iz in 0:(nc - 1)
        m_idx += 1
        io = Int32(3 * m_idx - 2)
        ih1 = Int32(3 * m_idx - 1)
        ih2 = Int32(3 * m_idx)

        # Oxygen on cubic lattice with tiny jitter to break symmetry cleanly without overlap
        ox = -0.5 * L0 + (ix + 0.5) * a + 0.015 * a * (2.0 * rand(rng) - 1.0)
        oy = -0.5 * L0 + (iy + 0.5) * a + 0.015 * a * (2.0 * rand(rng) - 1.0)
        oz = -0.5 * L0 + (iz + 0.5) * a + 0.015 * a * (2.0 * rand(rng) - 1.0)
        o_pos = SVector{3,Float64}(ox, oy, oz)

        # Uniform random 3D molecular orientation
        u = normalize(SVector{3,Float64}(randn(rng), randn(rng), randn(rng)))
        vtmp = SVector{3,Float64}(randn(rng), randn(rng), randn(rng))
        p = normalize(cross(u, vtmp))

        h1_pos = o_pos + model.oh * u
        h2_pos = o_pos + model.oh * (c_th * u + s_th * p)

        # Wrap into centered periodic box [-L0/2, L0/2)
        positions[io]  = SVector{3,Float64}(mic(o_pos[1], L0),  mic(o_pos[2], L0),  mic(o_pos[3], L0))
        positions[ih1] = SVector{3,Float64}(mic(h1_pos[1], L0), mic(h1_pos[2], L0), mic(h1_pos[3], L0))
        positions[ih2] = SVector{3,Float64}(mic(h2_pos[1], L0), mic(h2_pos[2], L0), mic(h2_pos[3], L0))

        typeids[io]  = Int32(1)
        typeids[ih1] = Int32(2)
        typeids[ih2] = Int32(2)

        masses_vec[io]  = MASS_O
        masses_vec[ih1] = MASS_H
        masses_vec[ih2] = MASS_H

        triples[m_idx] = (io, ih1, ih2)
        exclusions[3 * m_idx - 2] = (io, ih1)
        exclusions[3 * m_idx - 1] = (io, ih2)
        exclusions[3 * m_idx]     = (ih1, ih2)
        molecules[m_idx] = Int32[io, ih1, ih2]
    end

    # Initial Maxwell-Boltzmann velocities with zero COM drift
    vx = randn(rng, N) .* sqrt.(KT_GROMACS ./ masses_vec)
    vy = randn(rng, N) .* sqrt.(KT_GROMACS ./ masses_vec)
    vz = randn(rng, N) .* sqrt.(KT_GROMACS ./ masses_vec)
    mtot = sum(masses_vec)
    vx .-= sum(masses_vec .* vx) / mtot
    vy .-= sum(masses_vec .* vy) / mtot
    vz .-= sum(masses_vec .* vz) / mtot
    velocities = [SVector{3,Float64}(vx[i], vy[i], vz[i]) for i in 1:N]

    system = ParticleSystem(
        positions;
        box=PeriodicBox((L0, L0, L0)),
        types=[:O, :H],
        typeids=typeids,
        masses=Dict(:O => MASS_O, :H => MASS_H),
        charges=Dict(:O => model.q_o, :H => model.q_h),
        velocities=velocities,
        topology=Topology(exclusions=exclusions, molecules=molecules),
    )
    return (; system, triples, n_mol, N, L0)
end

# ------------------------------------------------------------------
# Post-block host diagnostics: total dipole M(t), O-O RDF, constraints
# ------------------------------------------------------------------

"""Compute total box dipole moment M = sum_m q_H * (MIC(r_H1 - r_O) + MIC(r_H2 - r_O)) in e·nm."""
function frame_total_dipole(pos_frame::AbstractMatrix{<:AbstractFloat},
                            triples::Vector{NTuple{3,Int32}},
                            q_h::Float64,
                            Lx::Float64, Ly::Float64, Lz::Float64)
    mx = 0.0; my = 0.0; mz = 0.0
    @inbounds for (io, ih1, ih2) in triples
        ox = Float64(pos_frame[io, 1]); oy = Float64(pos_frame[io, 2]); oz = Float64(pos_frame[io, 3])
        dx1 = mic(Float64(pos_frame[ih1, 1]) - ox, Lx)
        dy1 = mic(Float64(pos_frame[ih1, 2]) - oy, Ly)
        dz1 = mic(Float64(pos_frame[ih1, 3]) - oz, Lz)
        dx2 = mic(Float64(pos_frame[ih2, 1]) - ox, Lx)
        dy2 = mic(Float64(pos_frame[ih2, 2]) - oy, Ly)
        dz2 = mic(Float64(pos_frame[ih2, 3]) - oz, Lz)
        mx += dx1 + dx2
        my += dy1 + dy2
        mz += dz1 + dz2
    end
    return (q_h * mx, q_h * my, q_h * mz)
end

"""Check max rigid O-H / H-H bond errors (nm) and NaN count on a coordinate frame."""
function check_frame_geometry(pos_frame::AbstractMatrix{<:AbstractFloat},
                              triples::Vector{NTuple{3,Int32}},
                              oh::Float64, hh::Float64,
                              Lx::Float64, Ly::Float64, Lz::Float64)
    max_doh = 0.0
    max_dhh = 0.0
    n_nan = 0
    @inbounds for i in axes(pos_frame, 1), d in 1:3
        isfinite(pos_frame[i, d]) || (n_nan += 1)
    end
    n_nan > 0 && return (Inf, Inf, n_nan)
    @inbounds for (io, ih1, ih2) in triples
        ox = Float64(pos_frame[io, 1]);  oy = Float64(pos_frame[io, 2]);  oz = Float64(pos_frame[io, 3])
        x1 = Float64(pos_frame[ih1, 1]); y1 = Float64(pos_frame[ih1, 2]); z1 = Float64(pos_frame[ih1, 3])
        x2 = Float64(pos_frame[ih2, 1]); y2 = Float64(pos_frame[ih2, 2]); z2 = Float64(pos_frame[ih2, 3])

        d1 = sqrt(mic(x1 - ox, Lx)^2 + mic(y1 - oy, Ly)^2 + mic(z1 - oz, Lz)^2)
        d2 = sqrt(mic(x2 - ox, Lx)^2 + mic(y2 - oy, Ly)^2 + mic(z2 - oz, Lz)^2)
        dh = sqrt(mic(x2 - x1, Lx)^2 + mic(y2 - y1, Ly)^2 + mic(z2 - z1, Lz)^2)

        max_doh = max(max_doh, abs(d1 - oh), abs(d2 - oh))
        max_dhh = max(max_dhh, abs(dh - hh))
    end
    return (max_doh, max_dhh, n_nan)
end

"""Accumulate O-O pair distance histogram for one frame into `hist` (`[0, r_max)` with width `dr`)."""
function accumulate_oo_rdf!(hist::AbstractVector{Float64},
                            pos_frame::AbstractMatrix{<:AbstractFloat},
                            oxygen_ids::Vector{Int32},
                            Lx::Float64, Ly::Float64, Lz::Float64,
                            r_max::Float64, dr::Float64)
    n_o = length(oxygen_ids)
    nbins = length(hist)
    rmax2 = r_max * r_max
    inv_dr = 1.0 / dr
    ox = Vector{Float64}(undef, n_o)
    oy = Vector{Float64}(undef, n_o)
    oz = Vector{Float64}(undef, n_o)
    @inbounds for i in 1:n_o
        id = oxygen_ids[i]
        ox[i] = Float64(pos_frame[id, 1])
        oy[i] = Float64(pos_frame[id, 2])
        oz[i] = Float64(pos_frame[id, 3])
    end
    @inbounds for i in 1:(n_o - 1)
        xi = ox[i]; yi = oy[i]; zi = oz[i]
        for j in (i + 1):n_o
            dx = mic(ox[j] - xi, Lx)
            dy = mic(oy[j] - yi, Ly)
            dz = mic(oz[j] - zi, Lz)
            r2 = dx * dx + dy * dy + dz * dz
            if r2 < rmax2
                b = Int(floor(sqrt(r2) * inv_dr)) + 1
                if 1 <= b <= nbins
                    hist[b] += 2.0
                end
            end
        end
    end
    return hist
end

# ------------------------------------------------------------------
# Force builders & C²-ESP tuning via `tune_electrostatics`
# ------------------------------------------------------------------

function make_water_lj(model::WaterModel, rc::Float64, skin::Float64; use_ljpme::Bool=false)
    tbl = PairTable(
        sigma=[model.sigma_o, 0.0],
        epsilon=[model.epsilon_o, 0.0],
        cutoff=[rc, 0.0],
        type_names=[:O, :H],
    )
    # Truncated LJ uses `vdw_modifier=:potential_shift` (GROMACS default) so u_LJ(r) is
    # continuous at r_c, eliminating the unshifted cutoff impulse (~ -58 bar) between virial
    # C-rescale and energy-difference MonteCarloBarostat. When full long-range dispersion is
    # included via DispersionESP (LJPME), use `vdw_modifier=:none` so the C^2 prolate split
    # handles cutoff continuity without introducing a spurious +c6/r_c^6 shift.
    return LennardJones(
        pair_table=tbl,
        pairs=:neighborlist,
        vdw_modifier=use_ljpme ? :none : :potential_shift,
        neighborlist=ClusterPairList(buffer=skin, force_accumulation=:fixed64),
    )
end

function tune_c2_esp(model::WaterModel, nc::Int, rc::Float64, skin::Float64, dt::Float64;
                     target::Float64=5e-4, eq_steps::Int=500, orders=(4, 5), seed::UInt64=UInt64(9001))
    built = build_water_system(model, nc; rho_init_gcm3=0.994, seed=seed)
    all_grp = Group(:all, AllSelection())
    lj = make_water_lj(model, rc, skin)
    rw_constr = RigidWaterConstraint(built.triples; oh=model.oh, hh=model.hh, settle_mode=:df64)
    esp_init = ESP(
        coulomb_prefactor=KE_GROMACS,
        real_cutoff=rc,
        tolerance=target,
        continuity=:c2,
        net_charge=:error,
        boundary=:tin_foil,
    )
    sim = Simulation(
        built.system;
        groups=Groups(all_grp),
        integrator=Integrator(
            dt=dt,
            scheme=VelocityVerlet(),
            forces=[lj, esp_init],
            methods=[ConstantVolume(all_grp; thermostat=CSVR(kT=KT_GROMACS, tau=0.1))],
            constraints=[rw_constr],
        ),
        precision=Float32,
        seed=seed,
    )
    prepare!(sim)
    # Brief NVT thermalization before force-error tuning so coordinates are liquid-like
    if eq_steps > 0
        step_many!(state(sim), sim.lowlevel_integrator, dt, eq_steps; compute_energy=false)
        ParticleDynamics.SimulationCore._engine_boundary!(state(sim).engine, state(sim))
    end

    tuned = tune_electrostatics(state(sim), esp_init; target=target, objective=:time, orders=orders)
    # Pin the tuned C²-ESP parameters & CompactFFT-compatible mesh for stable NPT dynamics
    esp_pinned = ESP(
        coulomb_prefactor=KE_GROMACS,
        real_cutoff=rc,
        tolerance=tuned.force.tolerance,
        order=tuned.force.order,
        continuity=:c2,
        mesh=tuned.mesh,
        net_charge=:error,
        boundary=:tin_foil,
    )
    spec_pinned = electrostatics_spec(esp_pinned, Float32)
    cfft_active = ParticleDynamics.Electrostatics.maybe_compact_fft_plan(Float32, tuned.mesh) !== nothing
    return (; esp_pinned, mesh=tuned.mesh, order=spec_pinned.window.order,
            split_shape=spec_pinned.split.shape, window_shape=spec_pinned.window.shape,
            rel_force_err=tuned.error, force_time_ms=tuned.time_ms,
            compact_fft_active=cfft_active)
end

# ------------------------------------------------------------------
# Run one NPT rigid-water benchmark (C-rescale or MC barostat)
# ------------------------------------------------------------------

function run_water_npt(;
    run_id::String,
    model::WaterModel,
    barostat_kind::Symbol,    # :crescale or :mc
    thermostat_kind::Symbol,  # :baoab or :csvr
    esp_force::ESP,
    use_ljpme::Bool=false,
    ljpme_tol::Float64=5e-4,
    nc::Int,
    rc::Float64,
    skin::Float64,
    dt::Float64,
    nvt_eq_steps::Int,
    npt_eq_steps::Int,
    prod_steps::Int,
    nblocks::Int,
    sample_every::Int,
    collect_dipole_rdf::Bool,
    rdf_stride::Int,
    r_max_rdf::Float64,
    dr_rdf::Float64,
    outdir::String,
    seed::UInt64,
)
    t0 = time()
    rho_init = model.id == "spce" ? (use_ljpme ? 0.998 : 0.992) : 0.980
    built = build_water_system(model, nc; rho_init_gcm3=rho_init, seed=seed)
    all_grp = Group(:all, AllSelection())
    lj = make_water_lj(model, rc, skin; use_ljpme=use_ljpme)
    forces = Force[lj, esp_force]
    if use_ljpme
        push!(forces, DispersionESP(real_cutoff=rc, tolerance=ljpme_tol))
    end
    rw_constr = RigidWaterConstraint(built.triples; oh=model.oh, hh=model.hh, settle_mode=:df64)

    thermo_obs = ThermodynamicObservable(all_grp; name=:thermo)
    press_obs  = PressureObservable(name=:press)
    box_obs    = BoxObservable(name=:box)

    # Helper to construct the target thermostat scheme & methods
    scheme, methods = if thermostat_kind === :baoab
        (BAOABFast(), [Langevin(all_grp; gamma=1.0, kT=KT_GROMACS)])
    elseif thermostat_kind === :csvr
        (VelocityVerlet(), [ConstantVolume(all_grp; thermostat=CSVR(kT=KT_GROMACS, tau=0.2))])
    else
        throw(ArgumentError("Unknown thermostat_kind: $(thermostat_kind)"))
    end

    # Stage 1: Brief NVT thermalization (GPU step_many!)
    sim = Simulation(
        built.system;
        groups=Groups(all_grp),
        integrator=Integrator(
            dt=dt,
            scheme=scheme,
            forces=forces,
            methods=methods,
            constraints=[rw_constr],
        ),
        observables=[thermo_obs, press_obs, box_obs],
        writers=Writer[],
        precision=Float32,
        seed=seed,
    )
    prepare!(sim)
    cfft_ok = (state(sim).electrostatics !== nothing &&
               state(sim).electrostatics.ws.compact_fft !== nothing)
    @assert cfft_ok "CompactFFT expected to be active for mesh $(esp_force.mesh)"
    step_many!(state(sim), sim.lowlevel_integrator, dt, nvt_eq_steps; compute_energy=false)

    # Stage 2: NPT Equilibration on GPU-resident barostat via step_many!
    baro_eq = if barostat_kind === :crescale
        StochasticCellRescaling(
            pressure=P_1BAR_GM,
            kT=KT_GROMACS,
            compressibility=KAPPA_WATER,
            tau=1.0,
            interval=10,
            seed=seed + UInt64(1000),
        )
    elseif barostat_kind === :mc
        # Adaptive volume-step tuning during equilibration only
        MonteCarloBarostat(
            pressure=P_1BAR_GM,
            kT=KT_GROMACS,
            interval=25,
            log_volume_step=0.004,
            scale=:molecules,
            tune=true,
            seed=seed + UInt64(2000),
        )
    else
        throw(ArgumentError("Unknown barostat_kind: $(barostat_kind)"))
    end

    sim.integrator = Integrator(
        dt=dt,
        scheme=scheme,
        forces=forces,
        methods=methods,
        constraints=[rw_constr],
        barostat=baro_eq,
    )
    prepare!(sim)
    @assert sim.metadata[:barostat_context].device_attached "Expected GPU-resident barostat for $(run_id)"
    step_many!(state(sim), sim.lowlevel_integrator, dt, npt_eq_steps; compute_energy=false)

    # For MC barostat, lock the tuned volume step size (`tune=false`) for exact detailed balance in production
    if barostat_kind === :mc
        eq_diag = barostat_diagnostics(sim)
        tuned_frac = clamp(eq_diag.log_volume_step, 5e-4, 0.05)
        baro_prod = MonteCarloBarostat(
            pressure=P_1BAR_GM,
            kT=KT_GROMACS,
            interval=25,
            log_volume_step=tuned_frac,
            scale=:molecules,
            tune=false,
            seed=seed + UInt64(3000),
        )
        sim.integrator = Integrator(
            dt=dt,
            scheme=scheme,
            forces=forces,
            methods=methods,
            constraints=[rw_constr],
            barostat=baro_prod,
        )
        prepare!(sim)
        @assert sim.metadata[:barostat_context].device_attached "Expected GPU-resident MC barostat in production"
    end

    # Stage 3: NPT Production in `nblocks` contiguous blocks (low peak RAM, GPU super-batched)
    @assert prod_steps % nblocks == 0
    blk_steps = prod_steps ÷ nblocks
    @assert blk_steps % sample_every == 0

    thermo_csv = joinpath(outdir, "thermo_$(run_id).csv")
    table = TableWriter(
        thermo_csv;
        every=sample_every,
        observables=[
            thermo_obs => [:temperature, :kinetic_energy, :potential_energy, :total_energy],
            press_obs  => [:pressure, :volume, :density],
            box_obs    => [:Lx, :Ly, :Lz],
        ],
        mode=:replace,
    )
    mem = InMemoryWriter(
        every=sample_every,
        fields=[:positions],
        observables=[box_obs => [:Lx, :Ly, :Lz, :volume]],
        write_start=false,
    )
    sim.writers = Writer[table, mem]
    prepare!(sim)
    reset_step!(sim, 0)
    reset_observables!(sim)

    oxygen_ids = Int32[t[1] for t in built.triples]
    nbins_rdf = Int(round(r_max_rdf / dr_rdf))
    rdf_blocks = zeros(Float64, nbins_rdf, nblocks)
    rdf_counts = zeros(Int, nblocks)
    rdf_vol_sum = zeros(Float64, nblocks)

    dipole_rows = Vector{Vector{String}}()
    max_doh = 0.0
    max_dhh = 0.0
    total_nans = 0
    frames_checked = 0

    for b in 1:nblocks
        empty!(mem)
        run!(sim, Stage(Symbol("prod_blk_$(b)"), steps=blk_steps; progress=false))
        rec = recorded_data(mem)
        nframes = length(rec.step)
        pos = rec.positions   # N × 3 × nframes (Float32)

        for f in 1:nframes
            pframe = @view pos[:, :, f]
            Lx = Float64(rec.box.Lx[f])
            Ly = Float64(rec.box.Ly[f])
            Lz = Float64(rec.box.Lz[f])
            V  = Float64(rec.box.volume[f])
            step_f = rec.step[f]
            t_ps = step_f * dt

            if collect_dipole_rdf
                mx, my, mz = frame_total_dipole(pframe, built.triples, model.q_h, Lx, Ly, Lz)
                push!(dipole_rows, String[
                    string(step_f),
                    @sprintf("%.6f", t_ps),
                    @sprintf("%.8f", V),
                    @sprintf("%.8e", mx),
                    @sprintf("%.8e", my),
                    @sprintf("%.8e", mz),
                ])
                if f % rdf_stride == 0
                    accumulate_oo_rdf!(@view(rdf_blocks[:, b]), pframe, oxygen_ids, Lx, Ly, Lz, r_max_rdf, dr_rdf)
                    rdf_counts[b] += 1
                    rdf_vol_sum[b] += V
                end
            end

            # Verify rigid geometry on regular frames (every rdf_stride frame, plus final frame)
            if (f % rdf_stride == 0) || (f == nframes)
                doh, dhh, nnan = check_frame_geometry(pframe, built.triples, model.oh, model.hh, Lx, Ly, Lz)
                max_doh = max(max_doh, doh)
                max_dhh = max(max_dhh, dhh)
                total_nans += nnan
                frames_checked += 1
            end
        end
    end

    # Collect final barostat diagnostics
    bdiag = barostat_diagnostics(sim)
    mc_attempts = hasproperty(bdiag, :attempts) ? Int(bdiag.attempts) : 0
    mc_accept   = hasproperty(bdiag, :acceptance) ? Float64(bdiag.acceptance) : NaN
    mc_dv_step  = hasproperty(bdiag, :log_volume_step) ? Float64(bdiag.log_volume_step) : NaN
    cr_events   = hasproperty(bdiag, :events) ? Int(bdiag.events) : 0

    if collect_dipole_rdf
        write_csv(
            joinpath(outdir, "dipole_$(run_id).csv"),
            ["step", "time_ps", "volume_nm3", "Mx_enm", "My_enm", "Mz_enm"],
            dipole_rows,
        )

        # Normalize per-block g_OO(r) using each block's mean density
        g_blk = zeros(Float64, nbins_rdf, nblocks)
        r_mid = [(k - 0.5) * dr_rdf for k in 1:nbins_rdf]
        for b in 1:nblocks
            nf = rdf_counts[b]
            nf > 0 || continue
            V_avg = rdf_vol_sum[b] / nf
            rho_num = built.n_mol / V_avg
            for k in 1:nbins_rdf
                r_lo = (k - 1) * dr_rdf
                r_hi = k * dr_rdf
                shell_vol = (4.0 / 3.0) * pi * (r_hi^3 - r_lo^3)
                ideal = built.n_mol * rho_num * shell_vol * nf
                g_blk[k, b] = rdf_blocks[k, b] / ideal
            end
        end
        rdf_header = vcat(["r_nm", "g_mean", "g_sem"], ["blk_$(b)" for b in 1:nblocks])
        rdf_rows = Vector{Vector{String}}(undef, nbins_rdf)
        for k in 1:nbins_rdf
            vals = @view g_blk[k, :]
            m = mean(vals)
            s = nblocks > 1 ? std(vals) / sqrt(nblocks) : 0.0
            row = Vector{String}(undef, 3 + nblocks)
            row[1] = @sprintf("%.6f", r_mid[k])
            row[2] = @sprintf("%.8f", m)
            row[3] = @sprintf("%.8f", s)
            for b in 1:nblocks
                row[3 + b] = @sprintf("%.8f", g_blk[k, b])
            end
            rdf_rows[k] = row
        end
        write_csv(joinpath(outdir, "rdf_$(run_id).csv"), rdf_header, rdf_rows)
    end

    write_csv(
        joinpath(outdir, "constraints_$(run_id).csv"),
        ["run_id", "frames_checked", "max_dOH_nm", "max_dHH_nm", "nan_count"],
        [[run_id, string(frames_checked), @sprintf("%.4e", max_doh), @sprintf("%.4e", max_dhh), string(total_nans)]],
    )

    elapsed = time() - t0
    rate_ns_day = (prod_steps * dt * 1e-3) / (elapsed / 86400.0)
    @printf("      Finished %-15s in %6.2f s (%5.1f ns/day eff.) | max|dOH|=%.2e nm, max|dHH|=%.2e nm, NaNs=%d",
            run_id, elapsed, rate_ns_day, max_doh, max_dhh, total_nans)
    if barostat_kind === :mc
        @printf(" | MC acc=%.1f%% (dV/V=%.4f)\n", 100.0 * mc_accept, mc_dv_step)
    else
        @printf(" | C-rescale events=%d\n", cr_events)
    end

    # Free GPU memory cleanly between independent runs
    sim.writers = Writer[]
    CUDA.reclaim()

    return (;
        run_id,
        model_id=model.id,
        model_label=model.label,
        barostat=String(barostat_kind),
        thermostat=String(thermostat_kind),
        use_ljpme,
        n_mol=built.n_mol,
        N=built.N,
        rc,
        dt,
        prod_steps,
        prod_ns=prod_steps * dt * 1e-3,
        sample_every,
        collect_dipole_rdf,
        max_doh,
        max_dhh,
        total_nans,
        mc_attempts,
        mc_accept,
        mc_dv_step,
        cr_events,
        elapsed,
        thermo_file="thermo_$(run_id).csv",
        dipole_file=collect_dipole_rdf ? "dipole_$(run_id).csv" : "",
        rdf_file=collect_dipole_rdf ? "rdf_$(run_id).csv" : "",
    )
end

# ------------------------------------------------------------------
# Main driver
# ------------------------------------------------------------------

function main()
    t_start = time()
    fast = tutorial_fast()
    outdir = tutorial_out_dir(@__DIR__)

    nc            = fast ? 6 : 10          # N_mol = 216 (fast) or 1000 (production)
    dt            = 0.002                  # 2 fs in ps
    # Truncating LJ at rc = 1.20 nm omits dP_tail ~ -116 bar (SPC/E) / -107 bar (TIP3P),
    # lowering bulk density by ~0.0053 g/cm^3 (SPC/E) and ~0.0060 g/cm^3 (TIP3P) relative
    # to full-dispersion water. We therefore also run an optional/standard DispersionESP
    # (LJPME) SPC/E check alongside the truncated 2x2 barostat-parity matrix.
    # In fast smoke mode (N_mol = 216, L ≈ 1.86 nm), rc = 0.78 nm respects L > 2*(rc+skin).
    rc            = fast ? 0.78 : 1.20
    skin          = fast ? 0.09 : 0.12
    esp_target    = 5e-4

    nvt_eq_steps  = fast ? 500 : 2_500     # 1 ps (fast) / 5 ps (production)
    npt_eq_steps  = fast ? 2_500 : 25_000  # 5 ps (fast) / 50 ps (production)
    prod_long     = fast ? 4_000 : 640_000 # 8 ps (fast) / 1.28 ns (production) for dielectric + RDF + kT
    # Match MC barostat horizon to C-rescale (1.28 ns) so volume fluctuations (kappa_T) converge comparably
    prod_parity   = fast ? 3_200 : 640_000 # 6.4 ps (fast) / 1.28 ns (production) for MC barostat parity
    prod_ljpme    = fast ? 3_200 : 320_000 # 6.4 ps (fast) / 0.64 ns (production) for full-dispersion LJPME check
    nblocks       = 8
    sample_every  = fast ? 50 : 200        # 0.1 ps (fast) / 0.4 ps (production)
    rdf_stride    = fast ? 2 : 8           # 40 frames (fast) / 400 frames (production)
    r_max_rdf     = fast ? 0.85 : 1.40     # < L/2
    dr_rdf        = 0.005                  # 0.05 A bin width

    println("==========================================================================")
    println("Tutorial T04: Rigid Water Benchmark — SPC/E vs TIP3P (GROMACS Units, F32)")
    @printf("  Mode      : %s (N_mol = %d, N_atoms = %d, dt = %.4f ps)\n",
            fast ? "TUTORIAL_FAST" : "PRODUCTION", nc^3, 3 * nc^3, dt)
    @printf("  State     : T = %.2f K (kT = %.5f kJ/mol), P = 1.0 bar (%.6f kJ/mol/nm^3)\n",
            TEMP_K, KT_GROMACS, P_1BAR_GM)
    @printf("  Cutoffs   : rc = %.2f nm, ClusterPairList skin = %.2f nm (:fixed64)\n", rc, skin)
    @printf("  Horizons  : C-rescale = %.3f ns, MC-parity = %.3f ns\n",
            prod_long * dt * 1e-3, prod_parity * dt * 1e-3)
    println("  Output dir: ", outdir)
    println("==========================================================================")

    # Step 1: Tune C²-ESP + CompactFFT once on liquid SPC/E via `tune_electrostatics`
    println("\n[ESP] Tuning C²-ESP + CompactFFT via tune_electrostatics (target = $(esp_target))...")
    t_tune = time()
    esp_res = tune_c2_esp(SPCE_MODEL, nc, rc, skin, dt; target=esp_target,
                          eq_steps=(fast ? 0 : 1_000), orders=(fast ? (4,) : (4, 5)), seed=UInt64(9001))
    @printf("      Tuned C²-ESP in %.2f s: mesh=%s, order=%d, rel_err=%.2e, force_time=%.3f ms, CompactFFT=%s\n",
            time() - t_tune, string(esp_res.mesh), esp_res.order,
            esp_res.rel_force_err, esp_res.force_time_ms, string(esp_res.compact_fft_active))

    write_csv(
        joinpath(outdir, "esp_tuning.csv"),
        ["rc_nm", "target_err", "measured_err", "mesh_x", "mesh_y", "mesh_z", "order",
         "split_shape", "window_shape", "force_time_ms", "compact_fft_active"],
        [[
            @sprintf("%.4f", rc),
            @sprintf("%.2e", esp_target),
            @sprintf("%.4e", esp_res.rel_force_err),
            string(esp_res.mesh[1]), string(esp_res.mesh[2]), string(esp_res.mesh[3]),
            string(esp_res.order),
            @sprintf("%.6f", esp_res.split_shape),
            @sprintf("%.6f", esp_res.window_shape),
            @sprintf("%.4f", esp_res.force_time_ms),
            string(esp_res.compact_fft_active),
        ]],
    )

    # Step 2: Execute 2x2 Truncated Matrix (SPC/E & TIP3P × C-rescale & MC) + SPC/E DispersionESP (LJPME)
    # Use identical thermostat within each model pair so barostat parity tests C-rescale vs MC
    # equivalence on the same Hamiltonian, while showcasing CSVR (SPC/E), BAOABFast (TIP3P), and LJPME.
    specs = [
        (id="spce_crescale",       model=SPCE_MODEL,  baro=:crescale, thermo=:csvr,  ljpme=false, steps=prod_long,   dip_rdf=true,  seed=UInt64(401)),
        (id="spce_mc",             model=SPCE_MODEL,  baro=:mc,       thermo=:csvr,  ljpme=false, steps=prod_parity, dip_rdf=false, seed=UInt64(402)),
        (id="tip3p_crescale",      model=TIP3P_MODEL, baro=:crescale, thermo=:baoab, ljpme=false, steps=prod_long,   dip_rdf=true,  seed=UInt64(403)),
        (id="tip3p_mc",            model=TIP3P_MODEL, baro=:mc,       thermo=:baoab, ljpme=false, steps=prod_parity, dip_rdf=false, seed=UInt64(404)),
        (id="spce_ljpme_crescale", model=SPCE_MODEL,  baro=:crescale, thermo=:csvr,  ljpme=true,  steps=prod_ljpme,  dip_rdf=false, seed=UInt64(405)),
    ]

    manifest_rows = Vector{Vector{String}}()
    for sp in specs
        @printf("\n[NPT] Running %-20s (%s | %s + %s | ljpme=%s | %.3f ns)...\n",
                sp.id, sp.model.label, String(sp.baro), String(sp.thermo), string(sp.ljpme), sp.steps * dt * 1e-3)
        res = run_water_npt(;
            run_id=sp.id,
            model=sp.model,
            barostat_kind=sp.baro,
            thermostat_kind=sp.thermo,
            esp_force=esp_res.esp_pinned,
            use_ljpme=sp.ljpme,
            ljpme_tol=esp_target,
            nc=nc,
            rc=rc,
            skin=skin,
            dt=dt,
            nvt_eq_steps=nvt_eq_steps,
            npt_eq_steps=npt_eq_steps,
            prod_steps=sp.steps,
            nblocks=nblocks,
            sample_every=sample_every,
            collect_dipole_rdf=sp.dip_rdf,
            rdf_stride=rdf_stride,
            r_max_rdf=r_max_rdf,
            dr_rdf=dr_rdf,
            outdir=outdir,
            seed=sp.seed,
        )
        push!(manifest_rows, String[
            res.run_id,
            res.model_id,
            res.model_label,
            res.barostat,
            res.thermostat,
            string(res.use_ljpme),
            string(res.n_mol),
            string(res.N),
            @sprintf("%.4f", res.rc),
            @sprintf("%.6f", res.dt),
            string(res.prod_steps),
            @sprintf("%.4f", res.prod_ns),
            string(res.sample_every),
            string(res.collect_dipole_rdf),
            @sprintf("%.4e", res.max_doh),
            @sprintf("%.4e", res.max_dhh),
            string(res.total_nans),
            string(res.mc_attempts),
            isfinite(res.mc_accept) ? @sprintf("%.6f", res.mc_accept) : "NaN",
            isfinite(res.mc_dv_step) ? @sprintf("%.6f", res.mc_dv_step) : "NaN",
            string(res.cr_events),
            @sprintf("%.3f", res.elapsed),
            res.thermo_file,
            res.dipole_file,
            res.rdf_file,
        ])
    end

    write_csv(
        joinpath(outdir, "run_manifest.csv"),
        [
            "run_id", "model_id", "model_label", "barostat", "thermostat", "use_ljpme",
            "n_mol", "N", "rc_nm", "dt_ps", "prod_steps", "prod_ns", "sample_every",
            "has_dipole_rdf", "max_dOH_nm", "max_dHH_nm", "nan_count",
            "mc_attempts", "mc_accept", "mc_dv_step", "cr_events", "elapsed_s",
            "thermo_file", "dipole_file", "rdf_file",
        ],
        manifest_rows,
    )

    elapsed = time() - t_start
    write_csv(
        joinpath(outdir, "run_meta.csv"),
        ["mode", "n_mol", "rc_nm", "dt_ps", "prod_long_ns", "prod_parity_ns", "elapsed_seconds"],
        [[
            fast ? "fast" : "production",
            string(nc^3),
            @sprintf("%.4f", rc),
            @sprintf("%.6f", dt),
            @sprintf("%.4f", prod_long * dt * 1e-3),
            @sprintf("%.4f", prod_parity * dt * 1e-3),
            @sprintf("%.3f", elapsed),
        ]],
    )
    @printf("\nT04 run.jl completed in %.2f s (%s mode).\n", elapsed, fast ? "TUTORIAL_FAST" : "PRODUCTION")
end

main()
