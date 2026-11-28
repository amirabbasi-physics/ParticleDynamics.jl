# Tutorial T05: Hydrodynamic Finite-Size Scaling of Self-Diffusion in Periodic Boxes
# ==================================================================================
# Showcases the ParticleDynamics v1.0.0 rigid-water & transport stack:
#   - Multi-box-size GPU scaling with `step_many!` across N_mol in {256, 512, 1024, 4096}
#   - `ClusterPairList` (`force_accumulation=:fixed64`) + `PairTable` zero-LJ H segregation
#   - `ESP(continuity=:c2)` + `CompactFFT` shared cubic mesh across all box sizes
#   - `RigidWaterConstraint` (`SETTLE`, `settle_mode=:df64`)
#   - `CSVR` equilibration (half-step Bussi rescaling -> 298 K configurational T)
#     -> microcanonical `NVE` production (+ weak `CSVR` tau=2.0 ps hydrodynamic parity)
#   - `UnwrapFeature` via online `MSDObservable` on oxygen sites AND `GSDWriter(...; write_unwrapped=true)`
#     verified frame-by-frame against offline `read_gsd_frame!` in `analyze.jl`,
#     plus multi-origin sliding-window block-averaged MSD across independent NVE blocks
#
# Reproduces:
#   - Yeh & Hummer (2004), J. Phys. Chem. B 108, 15873-15879:
#       D_PBC(L) = D_0 - (xi * k_B * T) / (6 * pi * eta * L),   xi = 2.837297
#     (TIP3P benchmark at rho = 0.986 g/cm^3, T = 298 K)
#   - Gonzalez & Abascal (2010), J. Chem. Phys. 132, 096101 (SPC/E & TIP3P shear viscosities)
#   - Tazi et al. (2012), J. Phys.: Condens. Matter 24, 284117 (SPC/E 1/L diffusion scaling)
#   for rigid SPC/E (rho = 0.997 g/cm^3, T = 298 K) and rigid TIP3P (rho = 0.986 g/cm^3, T = 298 K).
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T05_yeh_hummer_diffusion/run.jl
#   julia --project tutorials/T05_yeh_hummer_diffusion/run.jl

using ParticleDynamics
using CUDA
using Random
using LinearAlgebra
using Statistics
using Printf
using StaticArrays

include(joinpath(@__DIR__, "..", "_common.jl"))

# ------------------------------------------------------------------
# Physical constants (GROMACS units: nm, kJ/mol, u, ps, e)
# ------------------------------------------------------------------
const KB_KJ      = 0.00831446261815324   # kJ / (mol * K)
const KE_GROMACS = 138.93545764498226    # kJ * nm / (mol * e^2)
const NA_MOL     = 6.02214076e23         # mol^-1
const M_O        = 15.9994               # u (g/mol)
const M_H        = 1.008                 # u (g/mol)
const M_WATER    = M_O + 2.0 * M_H       # 18.0154 g/mol
const T_TARGET   = 298.0                 # K (thermodynamic / half-step CSVR state temperature)
const KT_TARGET  = KB_KJ * T_TARGET      # 2.47770986 kJ/mol
const DT_PS      = 0.002                 # 2 fs (verify shadow-T shift with dt = 1 fs control if needed)
const RC_NM      = 0.90                  # nm

struct WaterModelSpec
    id::String
    name::String
    sigma_O::Float64   # nm
    eps_O::Float64     # kJ/mol
    q_O::Float64       # e
    q_H::Float64       # e
    oh::Float64        # nm
    hh::Float64        # nm
    rho_gcm3::Float64  # g/cm^3 at 298 K, 1 bar
end

# Berendsen, Grigera & Straatsma (1987) SPC/E (exact GROMACS spce.itp)
const SPCE_MODEL = WaterModelSpec(
    "spce", "SPC/E",
    0.316557, 0.650194,
    -0.8476, 0.4238,
    0.1000, 0.1632993161855452,
    0.997,
)

# Jorgensen et al. (1983) original rigid TIP3P (as used in Yeh & Hummer 2004)
const TIP3P_MODEL = WaterModelSpec(
    "tip3p", "TIP3P",
    0.315061, 0.636386,
    -0.834, 0.417,
    0.09572, 2.0 * 0.09572 * sin(deg2rad(104.52) / 2.0),
    0.986,
)

# ------------------------------------------------------------------
# Exact cavity-free crystal builders for N_mol in {256, 343, 512, 1024, 2048, 4096}
# ------------------------------------------------------------------

"""Return `nmol` uniformly distributed oxygen coordinates strictly inside `[-L/2, L/2]^3`."""
function lattice_oxygens(nmol::Int, L::Float64)
    pts = Vector{SVector{3,Float64}}()
    sizehint!(pts, nmol)
    if nmol == 256
        # Exact 4x4x4 FCC lattice (4 * 4^3 = 256), shifted 0.25*a from faces (>= 0.123 nm clearance)
        nc = 4
        a = L / nc
        basis = (
            SVector(0.25, 0.25, 0.25),
            SVector(0.25, 0.75, 0.75),
            SVector(0.75, 0.25, 0.75),
            SVector(0.75, 0.75, 0.25),
        )
        for ix in 0:(nc - 1), iy in 0:(nc - 1), iz in 0:(nc - 1), b in basis
            push!(pts, SVector(-0.5 * L + (ix + b[1]) * a,
                               -0.5 * L + (iy + b[2]) * a,
                               -0.5 * L + (iz + b[3]) * a))
        end
    elseif nmol == 1024
        # Exact 8x8x8 BCC lattice (2 * 8^3 = 1024, nearest-neighbor 0.339 nm > sigma_OO)
        nc = 8
        a = L / nc
        basis = (SVector(0.25, 0.25, 0.25), SVector(0.75, 0.75, 0.75))
        for ix in 0:(nc - 1), iy in 0:(nc - 1), iz in 0:(nc - 1), b in basis
            push!(pts, SVector(-0.5 * L + (ix + b[1]) * a,
                               -0.5 * L + (iy + b[2]) * a,
                               -0.5 * L + (iz + b[3]) * a))
        end
    elseif nmol == 2048
        # Exact 8x8x8 FCC lattice (4 * 8^3 = 2048)
        nc = 8
        a = L / nc
        basis = (
            SVector(0.25, 0.25, 0.25),
            SVector(0.25, 0.75, 0.75),
            SVector(0.75, 0.25, 0.75),
            SVector(0.75, 0.75, 0.25),
        )
        for ix in 0:(nc - 1), iy in 0:(nc - 1), iz in 0:(nc - 1), b in basis
            push!(pts, SVector(-0.5 * L + (ix + b[1]) * a,
                               -0.5 * L + (iy + b[2]) * a,
                               -0.5 * L + (iz + b[3]) * a))
        end
    else
        # Exact simple cubic lattice (343 = 7^3, 512 = 8^3, 4096 = 16^3)
        nc_try = round(Int, cbrt(nmol))
        nc = nc_try^3 >= nmol ? nc_try : ceil(Int, cbrt(nmol))
        a = L / nc
        for ix in 0:(nc - 1), iy in 0:(nc - 1), iz in 0:(nc - 1)
            length(pts) >= nmol && break
            push!(pts, SVector(-0.5 * L + (ix + 0.5) * a,
                               -0.5 * L + (iy + 0.5) * a,
                               -0.5 * L + (iz + 0.5) * a))
        end
    end
    @assert length(pts) == nmol
    return pts
end

"""Build a rigid 3-site water `ParticleSystem` with every molecule strictly intact inside `[-L/2, L/2]^3`."""
function make_water_system(model::WaterModelSpec, nmol::Int; seed::UInt64)
    rng = MersenneTwister(seed)
    V = nmol * M_WATER / (model.rho_gcm3 * NA_MOL * 1.0e-21)  # nm^3
    L = cbrt(V)
    halfL = 0.5 * L - 1.0e-4
    oxy_pts = lattice_oxygens(nmol, L)

    oh = model.oh
    hh = model.hh
    theta = 2.0 * asin(hh / (2.0 * oh))
    ct = cos(theta)
    st = sin(theta)

    N = 3 * nmol
    pos = Vector{SVector{3,Float64}}(undef, N)
    vel = Vector{SVector{3,Float64}}(undef, N)
    tids = Vector{Int32}(undef, N)
    charges = Vector{Float64}(undef, N)
    triples = Vector{NTuple{3,Int32}}(undef, nmol)
    excls = Tuple{Int32,Int32}[]
    sizehint!(excls, 3 * nmol)

    for w in 1:nmol
        op = oxy_pts[w]
        # Keep H1, H2 strictly inside the primary cell so `sync_unwrapped!` initializes
        # every water molecule 100% intact in unwrapped space with zero periodic splits.
        local h1::SVector{3,Float64}, h2::SVector{3,Float64}
        placed = false
        for _ in 1:64
            u = normalize(SVector(randn(rng), randn(rng), randn(rng)))
            rv = SVector(randn(rng), randn(rng), randn(rng))
            c = cross(u, rv)
            norm(c) < 1.0e-8 && continue
            p = normalize(c)
            c1 = op + oh * u
            c2 = op + oh * (ct * u + st * p)
            if maximum(abs, c1) < halfL && maximum(abs, c2) < halfL
                h1 = c1
                h2 = c2
                placed = true
                break
            end
        end
        if !placed
            inward = normalize(SVector(op[1] >= 0 ? -1.0 : 1.0,
                                       op[2] >= 0 ? -1.0 : 1.0,
                                       op[3] >= 0 ? -1.0 : 1.0))
            p = normalize(cross(inward, SVector(0.0, 0.0, 1.0)))
            h1 = op + oh * inward
            h2 = op + oh * (ct * inward + st * p)
        end

        o = 3 * w - 2
        pos[o]     = op
        pos[o + 1] = h1
        pos[o + 2] = h2
        tids[o]     = Int32(1)
        tids[o + 1] = Int32(2)
        tids[o + 2] = Int32(2)
        charges[o]     = model.q_O
        charges[o + 1] = model.q_H
        charges[o + 2] = model.q_H
        triples[w] = (Int32(o), Int32(o + 1), Int32(o + 2))
        push!(excls, (Int32(o), Int32(o + 1)), (Int32(o), Int32(o + 2)), (Int32(o + 1), Int32(o + 2)))
    end

    # Zero-COM rigid-body translational Maxwell-Boltzmann velocities at T_TARGET
    vcm = [SVector(randn(rng), randn(rng), randn(rng)) * sqrt(KT_TARGET / M_WATER) for _ in 1:nmol]
    vbar = mean(vcm)
    for w in 1:nmol
        vw = vcm[w] - vbar
        o = 3 * w - 2
        vel[o]     = vw
        vel[o + 1] = vw
        vel[o + 2] = vw
    end

    sys = ParticleSystem(
        pos;
        box=PeriodicBox((L, L, L)),
        velocities=vel,
        types=[:O, :H],
        typeids=tids,
        masses=Dict(:O => M_O, :H => M_H),
        charges=charges,
        topology=Topology(exclusions=excls),
    )
    return (; sys, triples, L, V, N)
end

# ------------------------------------------------------------------
# Velocity COM removal, energy-trim helper, constraint health & sliding MSD
# ------------------------------------------------------------------

"""Remove global COM velocity on GPU, optionally shift kinetic energy by `dK_total`, and re-project RATTLE."""
function zero_com_and_shift_ke!(sim::Simulation; dK_total::Float64=0.0)
    st = state(sim)
    SimulationCore._engine_boundary!(st.engine, st)
    m = Float64.(Array(st.mass_particle))
    Mtot = sum(m)
    vx = Float64.(Array(st.vx))
    vy = Float64.(Array(st.vy))
    vz = Float64.(Array(st.vz))

    vx_cm = sum(m[i] * vx[i] for i in eachindex(m)) / Mtot
    vy_cm = sum(m[i] * vy[i] for i in eachindex(m)) / Mtot
    vz_cm = sum(m[i] * vz[i] for i in eachindex(m)) / Mtot
    vx .-= vx_cm
    vy .-= vy_cm
    vz .-= vz_cm

    if dK_total != 0.0
        K_curr = 0.5 * sum(m[i] * (vx[i]^2 + vy[i]^2 + vz[i]^2) for i in eachindex(m))
        K_new = clamp(K_curr + dK_total, 0.5 * K_curr, 1.5 * K_curr)
        scale = sqrt(K_new / K_curr)
        vx .*= scale
        vy .*= scale
        vz .*= scale
    end

    T = eltype(st.vx)
    copyto!(st.vx, T.(vx))
    copyto!(st.vy, T.(vy))
    copyto!(st.vz, T.(vz))

    if st.rigid_water !== nothing
        ws = st.rigid_water.workspace
        ParticleDynamics.RigidWaterConstraints.constrain_velocities!(
            ws, st.rx, st.ry, st.rz, st.vx, st.vy, st.vz, st.box3,
        )
        ParticleDynamics.RigidWaterConstraints.save_reference!(ws, st.rx, st.ry, st.rz)
    end
    SimulationCore.invalidate_forces!(st)
    return (; vx_cm, vy_cm, vz_cm)
end

"""Read current full-step kinetic temperature (K) and optionally total energy (kJ/mol) from GPU state."""
function read_state_thermo(st; with_energy::Bool=false)
    SimulationCore._engine_boundary!(st.engine, st)
    K = total_kinetic_energy(st)
    T_K = 2.0 * K / (kinetic_dof(st) * KB_KJ)
    if with_energy
        U = total_potential_energy(st)
        return (; T_K, Etot=K + U)
    end
    return (; T_K, Etot=NaN)
end

"""Measure worst-case rigid water O-H and H-H bond-length errors (nm) and NaN count on GPU state."""
function check_water_health(sim::Simulation, triples, oh::Float64, hh::Float64)
    st = state(sim)
    SimulationCore._engine_boundary!(st.engine, st)
    rx = Float64.(Array(st.rx))
    ry = Float64.(Array(st.ry))
    rz = Float64.(Array(st.rz))
    vx = Float64.(Array(st.vx))
    vy = Float64.(Array(st.vy))
    vz = Float64.(Array(st.vz))
    n_nan = count(!isfinite, rx) + count(!isfinite, ry) + count(!isfinite, rz) +
            count(!isfinite, vx) + count(!isfinite, vy) + count(!isfinite, vz)
    L = Float64.(st.box3)
    mic(d, l) = d - l * round(d / l)
    max_oh = 0.0
    max_hh = 0.0
    for (o, h1, h2) in triples
        for (a, b, tgt, is_hh) in ((o, h1, oh, false), (o, h2, oh, false), (h1, h2, hh, true))
            dx = mic(rx[b] - rx[a], L[1])
            dy = mic(ry[b] - ry[a], L[2])
            dz = mic(rz[b] - rz[a], L[3])
            err = abs(sqrt(dx * dx + dy * dy + dz * dz) - tgt)
            if is_hh
                max_hh = max(max_hh, err)
            else
                max_oh = max(max_oh, err)
            end
        end
    end
    return (; max_oh, max_hh, n_nan)
end

"""
    compute_sliding_msd(ux, uy, uz, max_lag) -> (; msd, max_com_drift)

Compute multi-origin sliding-window mean-squared displacement for lags `0:max_lag`
from an unwrapped oxygen coordinate trajectory `ux, uy, uz` of shape `(nmol, n_frames)`.
Measures the maximum Euclidean oxygen center-of-mass drift `|R_COM(t) - R_COM(0)|` across
the block before subtracting the instantaneous frame-wise oxygen center of mass to
eliminate residual Float32 reciprocal-mesh/SETTLE COM drift.
"""
function compute_sliding_msd(
    ux::Matrix{Float64},
    uy::Matrix{Float64},
    uz::Matrix{Float64},
    max_lag::Int,
)
    nmol, nframes = size(ux)
    @assert max_lag < nframes
    inv_n = 1.0 / nmol
    cx0 = 0.0; cy0 = 0.0; cz0 = 0.0
    max_com_drift = 0.0
    # Measure and remove instantaneous system COM drift frame-by-frame (restores P_tot = 0 frame)
    @inbounds for f in 1:nframes
        cx = 0.0; cy = 0.0; cz = 0.0
        for i in 1:nmol
            cx += ux[i, f]; cy += uy[i, f]; cz += uz[i, f]
        end
        cx *= inv_n; cy *= inv_n; cz *= inv_n
        if f == 1
            cx0 = cx; cy0 = cy; cz0 = cz
        else
            dcom = sqrt((cx - cx0)^2 + (cy - cy0)^2 + (cz - cz0)^2)
            dcom > max_com_drift && (max_com_drift = dcom)
        end
        for i in 1:nmol
            ux[i, f] -= cx; uy[i, f] -= cy; uz[i, f] -= cz
        end
    end
    msd = zeros(Float64, max_lag + 1)
    for lag in 1:max_lag
        n_orig = nframes - lag
        acc = 0.0
        @inbounds for t0 in 1:n_orig
            t1 = t0 + lag
            for i in 1:nmol
                dx = ux[i, t1] - ux[i, t0]
                dy = uy[i, t1] - uy[i, t0]
                dz = uz[i, t1] - uz[i, t0]
                acc += dx * dx + dy * dy + dz * dz
            end
        end
        msd[lag + 1] = acc / (n_orig * nmol)
    end
    return (; msd, max_com_drift)
end

# ------------------------------------------------------------------
# Build, equilibrate (CSVR -> NVE / weak-CSVR), GSD parity, and sliding MSD
# ------------------------------------------------------------------

function run_box_simulation(;
    model::WaterModelSpec,
    nmol::Int,
    ensemble::Symbol,           # :nve or :csvr_weak
    outdir::String,
    mesh::NTuple{3,Int},
    eq1_steps::Int,
    eq2_steps::Int,
    settle_steps::Int,
    n_blocks::Int,
    blk_frames::Int,            # number of sample intervals per block (e.g. 150 -> 150 ps)
    sample_steps::Int,          # steps between unwrapped snapshots (e.g. 500 -> 1.0 ps)
    max_lag::Int,               # max lag in sample units (e.g. 25 -> 25 ps)
    write_gsd_check::Bool,
    gsd_steps::Int,
    gsd_every::Int,
    seed::UInt64,
    T_full_target::Union{Nothing,Float64}=nothing,
)
    t0 = time()
    run_id = "$(model.id)_N$(nmol)_$(ensemble)"
    wsys = make_water_system(model, nmol; seed=seed)
    L = wsys.L
    # Keep rc + buffer strictly below L/2 (L/2 = 0.9865 nm at N=256 -> buffer=0.08 nm; 0.12 nm for N>=512)
    cpl_buffer = nmol <= 256 ? 0.08 : 0.12

    tbl = PairTable(
        sigma=[model.sigma_O, 0.0],
        epsilon=[model.eps_O, 0.0],
        cutoff=[RC_NM, 0.0],
        type_names=[:O, :H],
    )
    lj = LennardJones(
        pair_table=tbl,
        vdw_modifier=:potential_shift,
        pairs=:neighborlist,
        neighborlist=ClusterPairList(buffer=cpl_buffer, force_accumulation=:fixed64),
    )
    es = ESP(
        coulomb_prefactor=KE_GROMACS,
        real_cutoff=RC_NM,
        tolerance=5.0e-4,
        continuity=:c2,
        mesh=mesh,
    )
    rw = RigidWaterConstraint(wsys.triples; oh=model.oh, hh=model.hh, settle_mode=:df64)

    all_grp = Group(:all, AllSelection())
    oxy_grp = Group(:O, TypeSelection(:O))
    thermo  = ThermodynamicObservable(all_grp; name=:thermo)
    msd_obs = MSDObservable(oxy_grp; name=:msd)

    # Stage 1a: Fast CSVR thermalization (tau = 0.1 ps) to melt lattice & absorb H-bond latent heat
    sim = Simulation(
        wsys.sys;
        groups=Groups(all_grp, oxy_grp),
        integrator=Integrator(
            dt=DT_PS,
            scheme=VelocityVerlet(),
            forces=[lj, es],
            methods=[ConstantVolume(all_grp; thermostat=CSVR(kT=KT_TARGET, tau=0.1, interval=1))],
            constraints=[rw],
        ),
        observables=[thermo, msd_obs],
        writers=Writer[],
        precision=Float32,
        seed=seed,
    )
    prepare!(sim)
    st = state(sim)
    used_compact_fft = st.electrostatics.ws.compact_fft !== nothing
    actual_mesh = st.electrostatics.ws.mesh

    step_many!(st, sim.lowlevel_integrator, DT_PS, eq1_steps; compute_energy=false)

    # Stage 1b: Gentle CSVR equilibration (tau = 0.5 ps) to relax the hydrogen-bond network at 298 K.
    # CSVR thermostats the leapfrog half-step kinetic energy v(t + dt/2) at T_conf = 298.0 K.
    # Because the shadow-temperature offset (T_conf - T_full) depends on each water model's
    # librational spectrum (SPC/E vs softer-librating TIP3P) and timestep dt, we measure <T_full>
    # directly per model during the second half of CSVR equilibration when `T_full_target === nothing`,
    # rather than assuming a single hardcoded T_full across models. All NVE box sizes of a given
    # model can then share that model's measured `T_full_eq` (and can be cross-checked with dt = 1 fs).
    sim.integrator = Integrator(
        dt=DT_PS,
        scheme=VelocityVerlet(),
        forces=[lj, es],
        methods=[ConstantVolume(all_grp; thermostat=CSVR(kT=KT_TARGET, tau=0.5, interval=1))],
        constraints=[rw],
    )
    prepare!(sim)
    eq2_relax = eq2_steps ÷ 2
    eq2_meas  = eq2_steps - eq2_relax
    step_many!(st, sim.lowlevel_integrator, DT_PS, eq2_relax; compute_energy=false)
    T_eq_samps = Float64[]
    n_eq_samp = max(10, eq2_meas ÷ 100)
    eq_sub = max(1, eq2_meas ÷ n_eq_samp)
    for _ in 1:n_eq_samp
        step_many!(st, sim.lowlevel_integrator, DT_PS, eq_sub; compute_energy=false)
        push!(T_eq_samps, read_state_thermo(st; with_energy=false).T_K)
    end
    T_full_eq = T_full_target === nothing ? mean(T_eq_samps) : Float64(T_full_target)
    zero_com_and_shift_ke!(sim)

    # Stage 1c: Switch cleanly to production ensemble (microcanonical NVE or weak CSVR tau = 2.0 ps)
    if ensemble === :nve
        sim.integrator = Integrator(
            dt=DT_PS,
            scheme=VelocityVerlet(),
            forces=[lj, es],
            methods=[ConstantVolume(all_grp)],
            constraints=[rw],
        )
        prepare!(sim)
        # Two short NVE settle + total-energy lock passes pinning every box of this model to
        # the model-specific measured equilibrium full-step temperature `T_full_eq`
        # (C_v ~ 9.0 R per rigid water molecule).
        for _ in 1:2
            t_samps = Float64[]
            n_sub = max(4, settle_steps ÷ 250)
            sub_st = max(1, settle_steps ÷ n_sub)
            for _ in 1:n_sub
                step_many!(st, sim.lowlevel_integrator, DT_PS, sub_st; compute_energy=false)
                push!(t_samps, read_state_thermo(st; with_energy=false).T_K)
            end
            T_meas = mean(t_samps)
            dE_shift = 9.0 * KB_KJ * nmol * (T_full_eq - T_meas)
            zero_com_and_shift_ke!(sim; dK_total=dE_shift)
            step_many!(st, sim.lowlevel_integrator, DT_PS, max(250, settle_steps ÷ 2); compute_energy=false)
        end
        zero_com_and_shift_ke!(sim)
    elseif ensemble === :csvr_weak
        sim.integrator = Integrator(
            dt=DT_PS,
            scheme=VelocityVerlet(),
            forces=[lj, es],
            methods=[ConstantVolume(all_grp; thermostat=CSVR(kT=KT_TARGET, tau=2.0, interval=1))],
            constraints=[rw],
        )
        prepare!(sim)
        step_many!(st, sim.lowlevel_integrator, DT_PS, settle_steps; compute_energy=false)
        zero_com_and_shift_ke!(sim)
    else
        error("Unsupported ensemble: $ensemble")
    end

    used_rw_fast = ParticleDynamics.DeviceEngine.rw_fast_path(st.engine.run)

    # Stage 2a (Optional): Dedicated simultaneous online `MSDObservable` + `GSDWriter(write_unwrapped=true)`
    # parity trajectory for frame-by-frame offline `read_gsd_frame!` verification in `analyze.jl`.
    gsd_file = ""
    gsd_online_csv = ""
    if write_gsd_check
        gsd_file = "traj_$(run_id)_verify.gsd"
        gsd_path = joinpath(outdir, gsd_file)
        gsd_online_csv = "online_msd_$(run_id)_verify.csv"
        mem_v = InMemoryWriter(
            schedule=Between(0, gsd_steps; every=gsd_every),
            observables=[msd_obs => [:msd, :elapsed_time]],
            write_start=false,
        )
        gw_v = GSDWriter(
            gsd_path;
            schedule=Between(0, gsd_steps; every=gsd_every),
            write_start=false,
            mode=:replace,
            write_unwrapped=true,
            sync_on_write=false,
        )
        sim.writers = Writer[mem_v, gw_v]
        prepare!(sim)
        run!(sim, Stage(:gsd_verify, steps=gsd_steps; reset_step=0, reset_observables=true, progress=false))
        dv = recorded_data(mem_v)
        write_csv(
            joinpath(outdir, gsd_online_csv),
            ["elapsed_time_ps", "msd_online_O_nm2"],
            [[@sprintf("%.6f", Float64(dv.msd.elapsed_time[k])),
              @sprintf("%.10e", Float64(dv.msd.msd[k]))] for k in eachindex(dv.msd.msd)],
        )
        sim.writers = Writer[]
        prepare!(sim)
        zero_com_and_shift_ke!(sim)
    end

    # Stage 2b: Multi-block production via GPU-batched `step_many!` + multi-origin sliding-window MSD.
    # Every block runs uninterrupted Hamiltonian NVE (or weak CSVR) with zero-COM start,
    # sampling unwrapped oxygen coordinates every `sample_steps` steps (1.0 ps) via `UnwrapFeature`.
    o_idx = collect(1:3:(3 * nmol))
    dt_samp_ps = sample_steps * DT_PS
    lag_times_ps = [k * dt_samp_ps for k in 0:max_lag]
    msd_blk = zeros(Float64, max_lag + 1, n_blocks)
    blk_T_means = zeros(Float64, n_blocks)
    blk_dE_rms = zeros(Float64, n_blocks)
    blk_dE_drift = zeros(Float64, n_blocks)
    blk_com_drift = zeros(Float64, n_blocks)

    ux = Matrix{Float64}(undef, nmol, blk_frames + 1)
    uy = Matrix{Float64}(undef, nmol, blk_frames + 1)
    uz = Matrix{Float64}(undef, nmol, blk_frames + 1)

    track_energy = (ensemble === :nve)
    energy_stride = max(1, blk_frames ÷ 10)

    t_prod_start = time()
    for b in 1:n_blocks
        if b > 1
            # Remove residual mesh/SETTLE COM drift between independent blocks; in Float32 NVE
            # runs, apply an overdamped (0.5 * C_v = 4.5 R) energy trim whenever the previous
            # block mean drifts > 0.20 K from the model's measured `T_full_eq`.
            if ensemble === :nve
                prev_T = blk_T_means[b - 1]
                if abs(prev_T - T_full_eq) > 0.20
                    dE_trim = 4.5 * KB_KJ * nmol * (T_full_eq - prev_T)
                    zero_com_and_shift_ke!(sim; dK_total=dE_trim)
                    step_many!(st, sim.lowlevel_integrator, DT_PS, 500; compute_energy=false)
                else
                    zero_com_and_shift_ke!(sim)
                end
            else
                zero_com_and_shift_ke!(sim)
            end
        end

        # Record frame 0 of block b
        th0 = read_state_thermo(st; with_energy=false)
        T_samples = Float64[th0.T_K]
        E_samples = Float64[]
        rxu = Array(st.rx_unwrap)
        ryu = Array(st.ry_unwrap)
        rzu = Array(st.rz_unwrap)
        @inbounds for m in 1:nmol
            j = o_idx[m]
            ux[m, 1] = Float64(rxu[j])
            uy[m, 1] = Float64(ryu[j])
            uz[m, 1] = Float64(rzu[j])
        end

        for f in 1:blk_frames
            need_e = track_energy && (f == 1 || f % energy_stride == 0 || f == blk_frames)
            if need_e
                step_many!(st, sim.lowlevel_integrator, DT_PS, sample_steps - 1; compute_energy=false)
                step!(st, sim.lowlevel_integrator, DT_PS; compute_energy=true)
            else
                step_many!(st, sim.lowlevel_integrator, DT_PS, sample_steps; compute_energy=false)
            end
            need_t = need_e || (f % 5 == 0)
            if need_t
                th = read_state_thermo(st; with_energy=need_e)
                push!(T_samples, th.T_K)
                need_e && push!(E_samples, th.Etot)
            else
                SimulationCore._engine_boundary!(st.engine, st)
            end
            rxu = Array(st.rx_unwrap)
            ryu = Array(st.ry_unwrap)
            rzu = Array(st.rz_unwrap)
            @inbounds for m in 1:nmol
                j = o_idx[m]
                ux[m, f + 1] = Float64(rxu[j])
                uy[m, f + 1] = Float64(ryu[j])
                uz[m, f + 1] = Float64(rzu[j])
            end
        end

        msd_res = compute_sliding_msd(ux, uy, uz, max_lag)
        msd_blk[:, b] .= msd_res.msd
        blk_com_drift[b] = msd_res.max_com_drift
        blk_T_means[b] = mean(T_samples)
        if track_energy && length(E_samples) > 1
            blk_dE_rms[b] = std(E_samples) / max(abs(mean(E_samples)), 1.0e-30)
            blk_dE_drift[b] = abs(E_samples[end] - E_samples[1]) / max(abs(E_samples[1]), 1.0e-30)
        end
    end
    CUDA.synchronize()
    prod_wall_s = time() - t_prod_start

    health = check_water_health(sim, wsys.triples, model.oh, model.hh)
    total_prod_ns = n_blocks * blk_frames * sample_steps * DT_PS / 1000.0
    ns_per_day = total_prod_ns / (prod_wall_s / 86400.0)

    # Save per-box block-averaged sliding-window MSD CSV
    msd_file = "msd_$(run_id).csv"
    msd_header = vcat(["elapsed_time_ps", "msd_mean_nm2", "msd_sem_nm2"], ["blk_$(b)" for b in 1:n_blocks])
    msd_rows = Vector{Vector{String}}(undef, max_lag + 1)
    for k in 1:(max_lag + 1)
        vals = @view msd_blk[k, :]
        m = mean(vals)
        s = n_blocks > 1 ? std(vals) / sqrt(n_blocks) : 0.0
        row = Vector{String}(undef, 3 + n_blocks)
        row[1] = @sprintf("%.6f", lag_times_ps[k])
        row[2] = @sprintf("%.10e", m)
        row[3] = @sprintf("%.10e", s)
        for b in 1:n_blocks
            row[3 + b] = @sprintf("%.10e", msd_blk[k, b])
        end
        msd_rows[k] = row
    end
    write_csv(joinpath(outdir, msd_file), msd_header, msd_rows)

    # Save per-block thermodynamic stability and COM drift CSV
    thermo_file = "thermo_$(run_id).csv"
    thermo_rows = [
        String[
            string(b),
            @sprintf("%.4f", blk_T_means[b]),
            @sprintf("%.4e", blk_dE_rms[b]),
            @sprintf("%.4e", blk_dE_drift[b]),
            @sprintf("%.4e", blk_com_drift[b]),
        ] for b in 1:n_blocks
    ]
    write_csv(
        joinpath(outdir, thermo_file),
        ["block", "T_full_K", "rel_dE_rms", "rel_dE_drift", "max_com_drift_nm"],
        thermo_rows,
    )

    T_all_mean = mean(blk_T_means)
    T_all_sem  = n_blocks > 1 ? std(blk_T_means) / sqrt(n_blocks) : 0.0
    med_dE_rms = median(blk_dE_rms)
    max_com_drift_nm = maximum(blk_com_drift)
    elapsed = time() - t0

    @printf("  %-18s L=%.4f nm (1/L=%.4f nm^-1) | %.2f ns in %5.1fs (%6.0f ns/day) | <T_full>=%.2f±%.2fK (eq=%.2fK) | |dE/E|=%.2e | COM=%.2e nm | dOH=%.2e dHH=%.2e NaN=%d\n",
            run_id, L, 1.0 / L, total_prod_ns, prod_wall_s, ns_per_day,
            T_all_mean, T_all_sem, T_full_eq, med_dE_rms, max_com_drift_nm, health.max_oh, health.max_hh, health.n_nan)

    sim = nothing
    st = nothing
    GC.gc()
    CUDA.reclaim()

    row = String[
        run_id,
        model.id,
        model.name,
        string(ensemble),
        string(nmol),
        string(wsys.N),
        @sprintf("%.6f", model.rho_gcm3),
        @sprintf("%.8f", L),
        @sprintf("%.8f", 1.0 / L),
        @sprintf("%.4f", RC_NM),
        @sprintf("%.6f", DT_PS),
        string(actual_mesh[1]),
        string(used_compact_fft),
        string(used_rw_fast),
        string(n_blocks),
        string(blk_frames),
        string(sample_steps),
        string(max_lag),
        @sprintf("%.6f", total_prod_ns),
        @sprintf("%.4f", T_TARGET),
        @sprintf("%.4f", T_full_eq),
        @sprintf("%.4f", T_all_mean),
        @sprintf("%.4f", T_all_sem),
        @sprintf("%.4e", med_dE_rms),
        @sprintf("%.4e", maximum(blk_dE_drift)),
        @sprintf("%.4e", max_com_drift_nm),
        @sprintf("%.4e", health.max_oh),
        @sprintf("%.4e", health.max_hh),
        string(health.n_nan),
        @sprintf("%.3f", prod_wall_s),
        @sprintf("%.1f", ns_per_day),
        @sprintf("%.3f", elapsed),
        msd_file,
        thermo_file,
        gsd_file,
        gsd_online_csv,
    ]
    return (; row, T_full_eq)
end

# ------------------------------------------------------------------
# Main driver
# ------------------------------------------------------------------

function main()
    t_start = time()
    fast = tutorial_fast()
    outdir = tutorial_out_dir(@__DIR__)

    # Shared power-of-2 CompactFFT mesh (32, 32, 32) across all box sizes:
    # compiles CompactFFT kernels once for all 4 box sizes and both water models.
    # For C^2 prolate ESP(rc = 0.90 nm, tol = 5e-4), the automatic mesh spacing is
    # h_auto = 0.1762 nm (30^3 auto mesh in the L = 4.99 nm N = 4096 box), so the
    # shared 32^3 mesh gives h = L/32 in [0.062, 0.156] nm (12% finer than auto at N = 4096).
    # Box ladder N_mol in {256, 512, 1024, 4096} spans L = 1.97 to 4.99 nm
    # (1/L in [0.200, 0.507] nm^-1) for a 2.5x lever arm.
    shared_mesh = (32, 32, 32)
    box_sizes = [256, 512, 1024, 4096]

    println("==========================================================================")
    println("Tutorial T05: Hydrodynamic Finite-Size Scaling of Water Self-Diffusion")
    println("  References: Yeh & Hummer (2004) [TIP3P]; Gonzalez & Abascal (2010); Tazi et al. (2012) [SPC/E]")
    @printf("  Mode      : %s (T = %.1f K, dt = %.3f ps, rc = %.2f nm, mesh = %s)\n",
            fast ? "TUTORIAL_FAST" : "PRODUCTION", T_TARGET, DT_PS, RC_NM, string(shared_mesh))
    println("  Output dir: ", outdir)
    println("==========================================================================")

    manifest_rows = Vector{Vector{String}}()

    if fast
        # Smoke mode (< 20 s GPU execution): 4 SPC/E box sizes using momentum-conserving
        # weak CSVR (single integrator specialization) + GSD unwrap parity check.
        eq1_steps    = 600     # 1.2 ps fast CSVR melt (tau = 0.1 ps)
        eq2_steps    = 1_000   # 2.0 ps gentle CSVR eq (tau = 0.5 ps)
        settle_steps = 250     # 0.5 ps weak CSVR settle (tau = 2.0 ps)
        n_blocks     = 4
        sample_steps = 250     # 0.5 ps between unwrapped snapshots
        blk_frames_map = Dict(256 => 20, 512 => 20, 1024 => 20, 4096 => 16)
        max_lag      = 12      # 6.0 ps max lag

        println("\n[SPC/E Weak-CSVR Smoke Sweep across 4 box sizes]")
        for (idx, nmol) in enumerate(box_sizes)
            res = run_box_simulation(;
                model=SPCE_MODEL,
                nmol=nmol,
                ensemble=:csvr_weak,
                outdir=outdir,
                mesh=shared_mesh,
                eq1_steps=eq1_steps,
                eq2_steps=eq2_steps,
                settle_steps=settle_steps,
                n_blocks=n_blocks,
                blk_frames=blk_frames_map[nmol],
                sample_steps=sample_steps,
                max_lag=max_lag,
                write_gsd_check=(nmol == 512),
                gsd_steps=3_000,
                gsd_every=150,
                seed=UInt64(500 + idx),
            )
            push!(manifest_rows, res.row)
        end
    else
        # Production mode: BOTH SPC/E and TIP3P across all 4 cubic box sizes in microcanonical NVE
        # plus a momentum-conserving weak CSVR (tau = 2.0 ps) parity run at SPC/E N = 512.
        # For each water model, run N = 4096 first so its measured equilibrium full-step kinetic
        # temperature <T_full> (lowest thermal variance) defines that model's shared NVE lock
        # target across all 4 box sizes, then store rows in ascending N_mol order.
        eq1_steps    = 2_500    # 5 ps fast CSVR (tau = 0.1 ps)
        eq2_steps    = 5_000    # 10 ps gentle CSVR (tau = 0.5 ps)
        settle_steps = 2_500    # 5 ps NVE settle / temperature lock per iteration
        sample_steps = 500      # 1.0 ps between unwrapped snapshots (500-step GPU step_many! batches)
        max_lag      = 16       # 16.0 ps max lag (diffusive linear fit over [3, 8] ps)
        # Balanced sampling allocation tuned to hydrodynamic shear-mode variance 1/(L * T_blk)
        n_blocks_map   = Dict(256 => 14, 512 => 12, 1024 => 10, 4096 => 10)
        blk_frames_map = Dict(
            256  => 90,   # 14 x 90 ps = 1.26 ns
            512  => 85,   # 12 x 85 ps = 1.02 ns
            1024 => 80,   # 10 x 80 ps = 0.80 ns
            4096 => 55,   # 10 x 55 ps = 0.55 ns
        )
        run_order = [4096, 1024, 512, 256]

        println("\n[1/3] SPC/E Microcanonical NVE Finite-Size Scaling Sweep (rho = 0.997 g/cm^3)")
        spce_rows = Dict{Int,Vector{String}}()
        T_full_spce = nothing
        for nmol in run_order
            idx = findfirst(==(nmol), box_sizes)
            res = run_box_simulation(;
                model=SPCE_MODEL,
                nmol=nmol,
                ensemble=:nve,
                outdir=outdir,
                mesh=shared_mesh,
                eq1_steps=eq1_steps,
                eq2_steps=eq2_steps,
                settle_steps=settle_steps,
                n_blocks=n_blocks_map[nmol],
                blk_frames=blk_frames_map[nmol],
                sample_steps=sample_steps,
                max_lag=max_lag,
                write_gsd_check=(nmol == 512),
                gsd_steps=10_000,   # 20 ps GSD + MSDObservable parity window (41 frames)
                gsd_every=250,      # 0.5 ps cadence
                seed=UInt64(1030 + idx),
                T_full_target=T_full_spce,
            )
            if T_full_spce === nothing
                T_full_spce = res.T_full_eq
            end
            spce_rows[nmol] = res.row
        end
        for nmol in box_sizes
            push!(manifest_rows, spce_rows[nmol])
        end

        println("\n[2/3] TIP3P Microcanonical NVE Finite-Size Scaling Sweep (rho = 0.986 g/cm^3)")
        tip3p_rows = Dict{Int,Vector{String}}()
        T_full_tip3p = nothing
        for nmol in run_order
            idx = findfirst(==(nmol), box_sizes)
            res = run_box_simulation(;
                model=TIP3P_MODEL,
                nmol=nmol,
                ensemble=:nve,
                outdir=outdir,
                mesh=shared_mesh,
                eq1_steps=eq1_steps,
                eq2_steps=eq2_steps,
                settle_steps=settle_steps,
                n_blocks=n_blocks_map[nmol],
                blk_frames=blk_frames_map[nmol],
                sample_steps=sample_steps,
                max_lag=max_lag,
                write_gsd_check=false,
                gsd_steps=0,
                gsd_every=250,
                seed=UInt64(2030 + idx),
                T_full_target=T_full_tip3p,
            )
            if T_full_tip3p === nothing
                T_full_tip3p = res.T_full_eq
            end
            tip3p_rows[nmol] = res.row
        end
        for nmol in box_sizes
            push!(manifest_rows, tip3p_rows[nmol])
        end

        println("\n[3/3] Weak CSVR (tau = 2.0 ps) vs NVE Hydrodynamic Parity Check (SPC/E, N = 512)")
        res_csvr = run_box_simulation(;
            model=SPCE_MODEL,
            nmol=512,
            ensemble=:csvr_weak,
            outdir=outdir,
            mesh=shared_mesh,
            eq1_steps=eq1_steps,
            eq2_steps=eq2_steps,
            settle_steps=settle_steps,
            n_blocks=10,
            blk_frames=45,          # 10 x 45 ps = 0.45 ns weak CSVR
            sample_steps=sample_steps,
            max_lag=max_lag,
            write_gsd_check=false,
            gsd_steps=0,
            gsd_every=250,
            seed=UInt64(3031),
        )
        push!(manifest_rows, res_csvr.row)
    end

    write_csv(
        joinpath(outdir, "diffusion_manifest.csv"),
        [
            "run_id", "model_id", "model_name", "ensemble",
            "N_mol", "N_atoms", "rho_gcm3", "L_nm", "inv_L_nm",
            "rc_nm", "dt_ps", "mesh_K", "compact_fft", "rw_fast_path",
            "n_blocks", "blk_frames", "sample_steps", "max_lag", "total_prod_ns",
            "T_target_K", "T_full_eq_K", "T_mean_K", "T_sem_K",
            "rel_dE_rms", "max_dE_drift", "max_com_drift_nm",
            "max_dOH_nm", "max_dHH_nm", "n_nan",
            "prod_wall_s", "ns_per_day", "total_wall_s",
            "msd_file", "thermo_file", "gsd_file", "gsd_online_csv",
        ],
        manifest_rows,
    )

    elapsed = time() - t_start
    write_csv(
        joinpath(outdir, "run_meta.csv"),
        ["mode", "T_target_K", "dt_ps", "rc_nm", "mesh_K", "elapsed_seconds"],
        [[fast ? "fast" : "production", @sprintf("%.2f", T_TARGET), @sprintf("%.6f", DT_PS),
          @sprintf("%.4f", RC_NM), string(shared_mesh[1]), @sprintf("%.3f", elapsed)]],
    )
    @printf("\nT05 run.jl completed in %.2f s (%s mode).\n", elapsed, fast ? "TUTORIAL_FAST" : "PRODUCTION")
end

main()
