# Tutorial T06: Why Long-Range Dispersion Matters — Liquid–Vapor Surface Tension
#               with `DispersionESP` (`LJPME`)
# ==============================================================================
# Exercises the ParticleDynamics v1.2.0 long-range dispersion & slab API:
#   - Standalone `DispersionESP` on uncharged Lennard-Jones (`1/r⁶` lattice sum)
#   - Automatic co-gridded dual-mesh `(q, √c₆)` `ESP(continuity=:c2)` + `DispersionESP`
#   - `tune_dispersion` empirical force-accuracy tuning on GPU
#   - `vdw_modifier = :none` vs `:force_switch` vs `:potential_switch`
#   - Non-cubic `1:1:3` orthorhombic liquid–vapor slab geometry
#   - `PressureObservable` (`surface_tension = (Lz/2) * (Pzz - 0.5*(Pxx + Pyy))`)
#   - `ClusterPairList(force_accumulation=:fixed64)`, `RigidWaterConstraint` (`SETTLE`)
#   - `BAOABFast` thermalization, `CSVR` canonical production, and GPU `step_many!`
#
# Reproduces:
#   1. Part A — Lennard-Jones liquid–vapor slab (T* = 0.85, reduced units):
#      Vega & de Miguel (2007), J. Chem. Phys. 126, 154707;
#      Isele-Holder, Mitchell & Ismail (2012), J. Chem. Phys. 137, 174107.
#   2. Part B — SPC/E rigid water liquid–vapor slab (T = 300 K, GROMACS units):
#      Vega & de Miguel (2007), J. Chem. Phys. 126, 154707;
#      Wennberg et al. (2013), J. Chem. Theory Comput. 9, 3527–3537.
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T06_ljpme_surface_tension/run.jl
#   julia --project tutorials/T06_ljpme_surface_tension/run.jl

using ParticleDynamics
using CUDA
using Random
using LinearAlgebra
using Statistics
using Printf
using StaticArrays

const SC = ParticleDynamics.SimulationCore
const ES = ParticleDynamics.Electrostatics
const WF = ParticleDynamics.Workflow
const RW = ParticleDynamics.RigidWaterConstraints

include(joinpath(@__DIR__, "..", "_common.jl"))

# ------------------------------------------------------------------------------
# Physical Constants (CODATA 2018) & SPC/E Parameters (GROMACS units: nm, kJ/mol, u, ps)
# ------------------------------------------------------------------------------
const NA_MOL        = 6.02214076e23
const KB_GROMACS    = 0.00831446261815324       # kJ / (mol * K)
const KE_GROMACS    = 138.93545764498226        # kJ * nm / (mol * e^2)
const KJ_NM2_TO_MNM = 1.0e24 / NA_MOL           # 1 kJ/(mol*nm^2) = 10^21 / N_A N/m = 1.6605390666 mN/m
const U_NM3_TO_KGM3 = 1.0e24 / NA_MOL           # 1 u/nm^3 = 1.6605390666 kg/m^3
@assert isapprox(KJ_NM2_TO_MNM, 1.6605390666; rtol=1e-7)

const SPCE_SIGMA_NM = 0.316557
const SPCE_EPS_KJ   = 0.650194                  # harmonized with T04/T05/T07/T14 (GROMACS spce.itp)
const SPCE_MO_U     = 15.9994
const SPCE_MH_U     = 1.008
const SPCE_MW_U     = SPCE_MO_U + 2.0 * SPCE_MH_U
const SPCE_QO       = -0.8476
const SPCE_QH       = 0.4238
const SPCE_OH_NM    = 0.1
const SPCE_HH_NM    = 0.1632993161855452        # exact tetrahedral angle 109.47122 deg

@inline mic(d::Float64, L::Float64) = d - L * round(d / L)

# ------------------------------------------------------------------------------
# Helper: Unpermuted device reads, zero-COM momentum, slab centering & binning
# ------------------------------------------------------------------------------
function read_unpermuted(st::SC.SimulationState, arr::CuVector)
    h = Float64.(Array(arr))
    st.tag === nothing && return h
    out = similar(h)
    out[Array(st.tag)] = h
    return out
end

function zero_com_momentum!(st::SC.SimulationState{T}) where {T}
    SC._engine_boundary!(st.engine, st)
    vx = Float64.(Array(st.vx))
    vy = Float64.(Array(st.vy))
    vz = Float64.(Array(st.vz))
    if st.mass_particle === nothing
        vx .-= mean(vx)
        vy .-= mean(vy)
        vz .-= mean(vz)
    else
        m = Float64.(Array(st.mass_particle))
        mtot = sum(m)
        vx .-= sum(m .* vx) / mtot
        vy .-= sum(m .* vy) / mtot
        vz .-= sum(m .* vz) / mtot
    end
    copyto!(st.vx, T.(vx))
    copyto!(st.vy, T.(vy))
    copyto!(st.vz, T.(vz))
    SC.invalidate_forces!(st)
    return st
end

"""Circular-mean center of mass along periodic z in [-Lz/2, Lz/2)."""
function circular_z_com(z::AbstractVector{Float64}, w::AbstractVector{Float64}, Lz::Float64)
    s = 0.0
    c = 0.0
    twopi_invL = 2.0 * pi / Lz
    @inbounds for i in eachindex(z)
        ang = z[i] * twopi_invL
        s += w[i] * sin(ang)
        c += w[i] * cos(ang)
    end
    return atan(s, c) / twopi_invL
end

"""Accumulate one centered z-density histogram frame into `hist_blocks[block_idx, :]`."""
function accumulate_z_profile!(hist_blocks::Matrix{Float64}, block_counts::Vector{Int},
                               block_idx::Int, z::AbstractVector{Float64},
                               w::AbstractVector{Float64}, Lx::Float64, Ly::Float64, Lz::Float64)
    nbins = size(hist_blocks, 2)
    zcom = circular_z_com(z, w, Lz)
    dz = Lz / nbins
    vol_bin = Lx * Ly * dz
    half_Lz = 0.5 * Lz
    @inbounds for i in eachindex(z)
        zc = mic(z[i] - zcom, Lz)
        b = floor(Int, (zc + half_Lz) / dz) + 1
        b = clamp(b, 1, nbins)
        hist_blocks[block_idx, b] += w[i] / vol_bin
    end
    block_counts[block_idx] += 1
    return nothing
end

function summarize_profile_blocks(hist_blocks::Matrix{Float64}, block_counts::Vector{Int}, Lz::Float64)
    nblocks, nbins = size(hist_blocks)
    dz = Lz / nbins
    z_centers = [-0.5 * Lz + (b - 0.5) * dz for b in 1:nbins]
    valid = [b for b in 1:nblocks if block_counts[b] > 0]
    nv = length(valid)
    means = zeros(Float64, nbins)
    sems = zeros(Float64, nbins)
    for k in 1:nbins
        vals = [hist_blocks[b, k] / block_counts[b] for b in valid]
        means[k] = mean(vals)
        sems[k] = nv > 1 ? std(vals) / sqrt(nv) : 0.0
    end
    return z_centers, means, sems
end

function check_water_geometry(st::SC.SimulationState, waters::Vector{NTuple{3,Int}},
                              Lx::Float64, Ly::Float64, Lz::Float64)
    rx = read_unpermuted(st, st.rx)
    ry = read_unpermuted(st, st.ry)
    rz = read_unpermuted(st, st.rz)
    doh = 0.0
    dhh = 0.0
    for (o, h1, h2) in waters
        for (a, b, tgt, is_hh) in ((o, h1, SPCE_OH_NM, false),
                                   (o, h2, SPCE_OH_NM, false),
                                   (h1, h2, SPCE_HH_NM, true))
            dx = mic(rx[b] - rx[a], Lx)
            dy = mic(ry[b] - ry[a], Ly)
            dz = mic(rz[b] - rz[a], Lz)
            err = abs(sqrt(dx * dx + dy * dy + dz * dz) - tgt)
            if is_hh
                dhh = max(dhh, err)
            else
                doh = max(doh, err)
            end
        end
    end
    return (; max_dOH=doh, max_dHH=dhh)
end

function count_nans(st::SC.SimulationState)
    n = 0
    for arr in (st.rx, st.ry, st.rz, st.vx, st.vy, st.vz)
        h = Array(arr)
        n += count(x -> !isfinite(x), h)
    end
    return n
end

function mesh_string(solver)
    solver === nothing && return "none"
    m = ES.solver_mesh(solver)
    return "$(m[1])x$(m[2])x$(m[3])"
end

# ------------------------------------------------------------------------------
# Part A: Lennard-Jones Liquid–Vapor Slab (T* = 0.85, reduced units)
# ------------------------------------------------------------------------------
function build_lj_slab_positions(nx::Int, ny::Int, nz::Int, Lx::Float64, Ly::Float64,
                                 slab_z::Float64; seed::Int=42)
    rng = MersenneTwister(seed)
    pos = Vector{SVector{3,Float64}}(undef, nx * ny * nz)
    dx, dy, dz = Lx / nx, Ly / ny, slab_z / nz
    idx = 0
    for ix in 0:(nx - 1), iy in 0:(ny - 1), iz in 0:(nz - 1)
        idx += 1
        pos[idx] = SVector{3,Float64}(
            -0.5 * Lx + (ix + 0.5) * dx + 0.05 * dx * (rand(rng) - 0.5),
            -0.5 * Ly + (iy + 0.5) * dy + 0.05 * dy * (rand(rng) - 0.5),
            -0.5 * slab_z + (iz + 0.5) * dz + 0.05 * dz * (rand(rng) - 0.5),
        )
    end
    return pos
end

function run_part_a!(outdir::String, fast::Bool, tuning_rows::Vector{Vector{String}})
    println("\n========================================================================")
    println("Part A: Lennard-Jones Liquid–Vapor Slab (T* = 0.85, 1:1:3 orthorhombic)")
    println("========================================================================")

    T_star = 0.85
    dt     = 0.005
    skin   = 0.30

    if fast
        nx, ny, nz = 8, 8, 6              # N = 384
        Lx, Ly, Lz = 9.0, 9.0, 27.0       # 1:1:3; 2*(4.0 + 0.3) = 8.6 < 9.0
        slab_z     = 6.4
        eq_steps   = 600
        prod_steps = 1_000
        sample_every = 20                 # 50 samples
        profile_every = 100               # 10 frames
        nbins = 54
    else
        nx, ny, nz = 10, 10, 14           # N = 1400
        Lx, Ly, Lz = 12.0, 12.0, 36.0     # 1:1:3; liquid core ~12.5 sigma, vapor ~23.5 sigma
        slab_z     = 12.6
        eq_steps   = 25_000               # 125 tau equilibration per Hamiltonian
        prod_steps = 160_000              # 800 tau production (~0.015 SEM)
        sample_every = 50                 # 3,200 samples (8 blocks x 400 = 100 tau/block)
        profile_every = 250               # 640 frames (8 blocks x 80 frames)
        nbins = 90
    end
    N = nx * ny * nz
    nblocks = 8

    base_pos = build_lj_slab_positions(nx, ny, nz, Lx, Ly, slab_z; seed=106)
    allp = Group(:all, AllSelection())
    thermo = ThermodynamicObservable(allp; name=:thermo)
    press  = PressureObservable(name=:press)
    p_fields = [:pressure, :pressure_tensor, :surface_tension, :box]

    # Pre-tune DispersionESP using `tune_dispersion`
    # In fast smoke mode use target=1e-2 / ref=1e-3 (P=4 only) to minimize cold CUDA JIT time.
    tune_target = fast ? 1e-2 : 1e-4
    tune_ref    = fast ? 1e-3 : 1e-6
    tune_rcs    = fast ? (2.5,) : (2.5, 3.5)
    tuned_forces = Dict{Float64,DispersionESP}()
    for rc_t in tune_rcs
        sys_t = ParticleSystem(base_pos; box=(Lx, Ly, Lz), masses=1.0)
        sim_t = Simulation(sys_t; groups=Groups(allp), precision=:f32, seed=42,
            integrator=Integrator(dt=dt, scheme=BAOABFast(),
                forces=[LennardJones(epsilon=1.0, sigma=1.0, cutoff=rc_t, pairs=:neighborlist,
                                     neighborlist=ClusterPairList(buffer=skin, force_accumulation=:fixed64),
                                     vdw_modifier=:none)],
                methods=[Langevin(allp; gamma=1.0, kT=T_star)]))
        prepare!(sim_t)
        st_t = state(sim_t)
        SC.step_many!(st_t, sim_t.lowlevel_integrator, st_t.dt, 100; compute_energy=false)
        tuned = tune_dispersion(st_t, DispersionESP(real_cutoff=rc_t);
                                target=tune_target, reference_tolerance=tune_ref)
        tuned_forces[rc_t] = tuned.force
        @printf("  tune_dispersion(LJ, rc=%.1f): tol=%.1e, mesh=%s, rel_force_err=%.3e\n",
                rc_t, tuned.force.tolerance, string(tuned.mesh), tuned.relative_force_error)
        push!(tuning_rows, [
            "LJ_slab", @sprintf("%.2f", rc_t), @sprintf("%.1e", tune_target),
            @sprintf("%.6g", tuned.force.tolerance),
            string(tuned.mesh[1]), string(tuned.mesh[2]), string(tuned.mesh[3]),
            @sprintf("%.6e", tuned.relative_force_error),
        ])
        sim_t = nothing; st_t = nothing; GC.gc(); CUDA.reclaim()
    end
    if !haskey(tuned_forces, 3.5)
        tuned_forces[3.5] = DispersionESP(real_cutoff=3.5, tolerance=tuned_forces[2.5].tolerance)
    end

    cases = [
        (id="lj_trunc_rc25_none",    label="Truncated :none (rc=2.5)",             method="truncated", rc=2.5, mod=:none,             use_ljpme=false),
        (id="lj_trunc_rc25_fswitch", label="Truncated :force_switch (rc=2.5)",     method="truncated", rc=2.5, mod=:force_switch,     use_ljpme=false),
        (id="lj_trunc_rc25_pswitch", label="Truncated :potential_switch (rc=2.5)", method="truncated", rc=2.5, mod=:potential_switch, use_ljpme=false),
        (id="lj_trunc_rc40_none",    label="Truncated :none (rc=4.0)",             method="truncated", rc=4.0, mod=:none,             use_ljpme=false),
        (id="lj_ljpme_rc25",         label="DispersionESP LJPME (rc=2.5)",         method="ljpme",     rc=2.5, mod=:none,             use_ljpme=true),
        (id="lj_ljpme_rc35",         label="DispersionESP LJPME (rc=3.5)",         method="ljpme",     rc=3.5, mod=:none,             use_ljpme=true),
    ]

    manifest_rows = Vector{Vector{String}}()
    ones_w = ones(Float64, N)

    for (ci, c) in enumerate(cases)
        sys = ParticleSystem(base_pos; box=(Lx, Ly, Lz), masses=1.0)
        lj_force = LennardJones(
            epsilon=1.0, sigma=1.0, cutoff=c.rc,
            pairs=:neighborlist,
            neighborlist=ClusterPairList(buffer=skin, force_accumulation=:fixed64),
            vdw_modifier=c.mod,
        )
        forces = Force[lj_force]
        if c.use_ljpme
            push!(forces, tuned_forces[c.rc])
        end

        sim = Simulation(
            sys;
            groups=Groups(allp),
            observables=[thermo, press],
            precision=:f32,
            seed=1000 + ci,
            integrator=Integrator(
                dt=dt,
                scheme=BAOABFast(),
                forces=forces,
                methods=[Langevin(allp; gamma=1.0, kT=T_star)],
            ),
        )
        prepare!(sim)
        st = state(sim)

        # Stage 1: BAOABFast equilibration using GPU-batched step_many!
        SC.step_many!(st, sim.lowlevel_integrator, st.dt, eq_steps; compute_energy=false)
        zero_com_momentum!(st)

        # Stage 2: Lower-friction BAOABFast canonical production (guarantees isothermal liquid & vapor)
        sim.integrator = Integrator(
            dt=dt,
            scheme=BAOABFast(),
            forces=forces,
            methods=[Langevin(allp; gamma=0.5, kT=T_star)],
        )
        prepare!(sim)
        st = state(sim)
        spec = sim.lowlevel_integrator
        dtT = st.dt

        n_samples = prod_steps ÷ sample_every
        series_rows = Vector{Vector{String}}()
        sizehint!(series_rows, n_samples)

        hist_blocks = zeros(Float64, nblocks, nbins)
        block_counts = zeros(Int, nblocks)
        max_st_err = 0.0
        nans = 0
        gammas = Vector{Float64}(undef, n_samples)
        temps  = Vector{Float64}(undef, n_samples)

        # 1-step warmup with energy/virial so JIT is excluded from throughput timing
        SC.step!(st, spec, dtT; compute_energy=true)
        CUDA.synchronize()
        t0 = time()
        for s in 1:n_samples
            if sample_every > 1
                SC.step_many!(st, spec, dtT, sample_every - 1; compute_energy=false)
            end
            SC.step!(st, spec, dtT; compute_energy=true)

            ps = WF.sample_observable(sim, press; fields=p_fields)
            ts = WF.sample_observable(sim, thermo; fields=[:temperature, :potential_energy])
            pt = ps.pressure_tensor
            g_obs = ps.surface_tension
            g_chk = 0.5 * ps.box.Lz * (pt.Pzz - 0.5 * (pt.Pxx + pt.Pyy))
            max_st_err = max(max_st_err, abs(g_obs - g_chk))
            if !(isfinite(g_obs) && isfinite(ts.temperature) && isfinite(ts.potential_energy))
                nans += 1
            end
            gammas[s] = g_obs
            temps[s]  = ts.temperature

            step_cur = s * sample_every
            push!(series_rows, [
                string(step_cur),
                @sprintf("%.4f", step_cur * dt),
                @sprintf("%.6f", ts.temperature),
                @sprintf("%.6f", pt.Pxx),
                @sprintf("%.6f", pt.Pyy),
                @sprintf("%.6f", pt.Pzz),
                @sprintf("%.6f", ps.pressure),
                @sprintf("%.6f", g_obs),
                @sprintf("%.6f", g_chk),
                @sprintf("%.6f", ts.potential_energy),
            ])

            if step_cur % profile_every == 0
                bidx = clamp(div((s - 1) * nblocks, n_samples) + 1, 1, nblocks)
                rz_h = read_unpermuted(st, st.rz)
                accumulate_z_profile!(hist_blocks, block_counts, bidx, rz_h, ones_w, Lx, Ly, Lz)
            end
        end
        CUDA.synchronize()
        elapsed = time() - t0
        sps = prod_steps / max(elapsed, 1e-6)
        nans += count_nans(st)

        # Save series & centered density profile
        write_csv(
            joinpath(outdir, "lj_series_$(c.id).csv"),
            ["step", "time", "T", "Pxx", "Pyy", "Pzz", "P_iso", "gamma_star", "gamma_check", "U_pot"],
            series_rows,
        )
        zc, rm, rs = summarize_profile_blocks(hist_blocks, block_counts, Lz)
        prof_rows = [[@sprintf("%.5f", zc[k]), @sprintf("%.6f", rm[k]), @sprintf("%.6f", rs[k])] for k in eachindex(zc)]
        write_csv(joinpath(outdir, "lj_profile_$(c.id).csv"), ["z", "rho_mean", "rho_sem"], prof_rows)

        gstat = block_stats(gammas; nblocks=nblocks)
        tstat = block_stats(temps; nblocks=nblocks)
        mstr = mesh_string(st.dispersion)
        @printf("  %-24s | gamma* = %6.4f ± %6.4f | T* = %.4f | mesh = %-10s | %.0f steps/s | id_err = %.1e | NaN = %d\n",
                c.id, gstat.mean, gstat.sem, tstat.mean, mstr, sps, max_st_err, nans)

        push!(manifest_rows, [
            c.id, c.label, c.method, string(c.mod), @sprintf("%.2f", c.rc), mstr, "false",
            string(n_samples), @sprintf("%.1f", sps), @sprintf("%.3e", max_st_err),
            string(nans), @sprintf("%.6f", tstat.mean),
        ])

        sim = nothing; st = nothing; GC.gc(); CUDA.reclaim()
    end

    write_csv(
        joinpath(outdir, "lj_manifest.csv"),
        ["run_id", "label", "method", "vdw_modifier", "rc", "mesh", "dual_mesh",
         "n_samples", "steps_per_s", "max_st_identity_err", "nan_count", "T_mean"],
        manifest_rows,
    )
    return (; N, Lx, Ly, Lz, T_star, dt, eq_steps, prod_steps)
end

# ------------------------------------------------------------------------------
# Part B: SPC/E Rigid Water Liquid–Vapor Slab (T = 300 K, GROMACS units, dt = 2 fs)
# ------------------------------------------------------------------------------
function build_spce_slab_system(nx::Int, ny::Int, nz::Int, Lx::Float64, Ly::Float64,
                                Lz::Float64, slab_z::Float64; seed::Int=206)
    rng = MersenneTwister(seed)
    n_mol = nx * ny * nz
    n_atoms = 3 * n_mol
    th = 2.0 * asin(SPCE_HH_NM / (2.0 * SPCE_OH_NM))

    pos = Vector{SVector{3,Float64}}()
    sizehint!(pos, n_atoms)
    typeids = Vector{Int32}()
    sizehint!(typeids, n_atoms)
    masses = Vector{Float64}()
    sizehint!(masses, n_atoms)
    charges = Vector{Float64}()
    sizehint!(charges, n_atoms)
    waters = Vector{NTuple{3,Int}}()
    sizehint!(waters, n_mol)
    excls = Vector{Tuple{Int32,Int32}}()
    sizehint!(excls, 3 * n_mol)

    dx, dy, dz = Lx / nx, Ly / ny, slab_z / nz
    for ix in 0:(nx - 1), iy in 0:(ny - 1), iz in 0:(nz - 1)
        op = SVector{3,Float64}(
            -0.5 * Lx + (ix + 0.5) * dx + 0.03 * dx * (rand(rng) - 0.5),
            -0.5 * Ly + (iy + 0.5) * dy + 0.03 * dy * (rand(rng) - 0.5),
            -0.5 * slab_z + (iz + 0.5) * dz + 0.03 * dz * (rand(rng) - 0.5),
        )
        u = normalize(SVector{3,Float64}(randn(rng), randn(rng), randn(rng)))
        p = normalize(cross(u, SVector{3,Float64}(randn(rng), randn(rng), randn(rng))))
        h1 = op + SPCE_OH_NM * u
        h2 = op + SPCE_OH_NM * (cos(th) * u + sin(th) * p)
        o_idx = length(pos) + 1
        push!(pos, op, h1, h2)
        append!(typeids, (Int32(1), Int32(2), Int32(2)))
        append!(masses, (SPCE_MO_U, SPCE_MH_U, SPCE_MH_U))
        append!(charges, (SPCE_QO, SPCE_QH, SPCE_QH))
        push!(waters, (o_idx, o_idx + 1, o_idx + 2))
        push!(excls, (Int32(o_idx), Int32(o_idx + 1)),
                     (Int32(o_idx), Int32(o_idx + 2)),
                     (Int32(o_idx + 1), Int32(o_idx + 2)))
    end

    sys = ParticleSystem(
        pos;
        box=(Lx, Ly, Lz),
        types=[:O, :H],
        typeids=typeids,
        masses=masses,
        charges=charges,
        topology=Topology(exclusions=excls),
    )
    return (; sys, waters, masses, charges, typeids, excls, n_mol)
end

function extract_water_positions_velocities(st::SC.SimulationState)
    SC._engine_boundary!(st.engine, st)
    rx = read_unpermuted(st, st.rx)
    ry = read_unpermuted(st, st.ry)
    rz = read_unpermuted(st, st.rz)
    vx = read_unpermuted(st, st.vx)
    vy = read_unpermuted(st, st.vy)
    vz = read_unpermuted(st, st.vz)
    pos = [SVector{3,Float64}(rx[i], ry[i], rz[i]) for i in eachindex(rx)]
    vel = [SVector{3,Float64}(vx[i], vy[i], vz[i]) for i in eachindex(vx)]
    return pos, vel
end

function make_spce_forces(rc::Float64, skin::Float64; use_ljpme::Bool, tol::Float64=1e-4)
    pt = PairTable(
        sigma=[SPCE_SIGMA_NM, 0.0],
        epsilon=[SPCE_EPS_KJ, 0.0],
        cutoff=[rc, rc],
        type_names=[:O, :H],
    )
    forces = Force[
        LennardJones(
            pair_table=pt,
            pairs=:neighborlist,
            neighborlist=ClusterPairList(buffer=skin, force_accumulation=:fixed64),
            vdw_modifier=:none,
        ),
        ESP(
            coulomb_prefactor=KE_GROMACS,
            real_cutoff=rc,
            tolerance=tol,
            continuity=:c2,
        ),
    ]
    if use_ljpme
        push!(forces, DispersionESP(real_cutoff=rc, tolerance=tol))
    end
    return forces
end

function run_part_b!(outdir::String, fast::Bool, tuning_rows::Vector{Vector{String}})
    println("\n========================================================================")
    println("Part B: SPC/E Rigid Water Liquid–Vapor Slab (T = 300 K, 1:1:3 slab)")
    println("========================================================================")

    T_K  = 300.0
    kT   = KB_GROMACS * T_K
    dt   = 0.002    # 2 fs

    if fast
        nx, ny, nz   = 8, 8, 4              # 256 waters (768 atoms)
        Lx, Ly, Lz   = 2.6, 2.6, 7.8        # 1:1:3; 2*(1.20 + 0.08) = 2.56 < 2.60
        slab_z       = 1.30
        skin         = 0.08
        melt_steps   = 1_500                # 3.0 ps tight CSVR melt (tau=0.05 ps) -> 300 K
        shared_eq    = 1_000                # 2.0 ps shared CSVR slab equilibration
        branch_eq    = 300                  # 0.6 ps per-Hamiltonian settle
        prod_steps   = 600                  # 1.2 ps smoke production
        sample_every = 20                   # 30 samples
        profile_every = 60                  # 10 frames
        nbins        = 60
    else
        nx, ny, nz   = 10, 10, 10           # 1000 waters (3000 atoms); Lx/sigma = 10.11 > 10
        Lx, Ly, Lz   = 3.2, 3.2, 9.6        # 1:1:3; liquid core ~3.0 nm, vapor ~6.6 nm
        slab_z       = 3.30                 # dz = 0.33 nm > sigma_O = 0.3166 nm
        skin         = 0.12
        melt_steps   = 5_000                # 10 ps tight CSVR melt (tau=0.05 ps)
        shared_eq    = 25_000               # 50 ps shared CSVR slab equilibration
        branch_eq    = 25_000               # 50 ps per-Hamiltonian re-equilibration
        prod_steps   = 600_000              # 1.2 ns production per run (12,000 samples, 8 blocks x 150 ps)
        sample_every = 50                   # every 0.1 ps
        profile_every = 1_000               # every 2.0 ps (600 frames across 8 blocks)
        nbins        = 96
    end
    nblocks = 8
    sp_tol  = fast ? 1e-3 : 1e-4            # P=4 in fast smoke mode, P=6 in production

    init = build_spce_slab_system(nx, ny, nz, Lx, Ly, Lz, slab_z; seed=206)
    allp = Group(:all, AllSelection())
    thermo = ThermodynamicObservable(allp; name=:thermo)
    press  = PressureObservable(name=:press)
    p_fields = [:pressure, :pressure_tensor, :surface_tension, :box]
    rw_constraint = RigidWaterConstraint(init.waters; oh=SPCE_OH_NM, hh=SPCE_HH_NM, settle_mode=:df64)

    # Shared melting & initial slab formation via CSVR (tau=0.05 ps melt -> tau=0.2 ps equil)
    println("  Equilibrating shared SPC/E liquid–vapor slab ($(init.n_mol) waters, $(Lx)×$(Ly)×$(Lz) nm)...")
    forces_init = make_spce_forces(0.90, skin; use_ljpme=true, tol=sp_tol)
    sim_eq = Simulation(
        init.sys;
        groups=Groups(allp),
        observables=[thermo, press],
        precision=:f32,
        seed=2001,
        integrator=Integrator(
            dt=dt,
            scheme=VelocityVerlet(),
            forces=forces_init,
            methods=[ConstantVolume(allp; thermostat=CSVR(kT=kT, tau=0.05))],
            constraints=[rw_constraint],
        ),
    )
    prepare!(sim_eq)
    st_eq = state(sim_eq)
    SC.step_many!(st_eq, sim_eq.lowlevel_integrator, st_eq.dt, melt_steps; compute_energy=false)

    sim_eq.integrator = Integrator(
        dt=dt,
        scheme=VelocityVerlet(),
        forces=forces_init,
        methods=[ConstantVolume(allp; thermostat=CSVR(kT=kT, tau=0.2))],
        constraints=[rw_constraint],
    )
    prepare!(sim_eq)
    st_eq = state(sim_eq)
    zero_com_momentum!(st_eq)
    SC.step_many!(st_eq, sim_eq.lowlevel_integrator, st_eq.dt, shared_eq; compute_energy=false)
    zero_com_momentum!(st_eq)

    eq_pos, eq_vel = extract_water_positions_velocities(st_eq)
    g0 = check_water_geometry(st_eq, init.waters, Lx, Ly, Lz)
    @printf("  Shared SPC/E slab ready: max|dOH| = %.2e nm, max|dHH| = %.2e nm\n", g0.max_dOH, g0.max_dHH)
    sim_eq = nothing; st_eq = nothing; GC.gc(); CUDA.reclaim()

    # Audit `tune_dispersion` on the equilibrated SPC/E slab oxygen LJ Hamiltonian
    # (measuring pure dispersion relative RMS force error without Coulomb denominator dilution)
    sp_tune_target = fast ? 1e-2 : 1e-4
    sp_tune_ref    = fast ? 1e-3 : 1e-6
    sp_tune_rcs    = fast ? () : (0.70, 0.90)
    for rc_t in sp_tune_rcs
        pt_t = PairTable(sigma=[SPCE_SIGMA_NM, 0.0], epsilon=[SPCE_EPS_KJ, 0.0],
                         cutoff=[rc_t, rc_t], type_names=[:O, :H])
        sys_t = ParticleSystem(eq_pos; velocities=eq_vel, box=(Lx, Ly, Lz),
            types=[:O, :H], typeids=init.typeids, masses=init.masses)
        sim_t = Simulation(sys_t; groups=Groups(allp), precision=:f32, seed=2100,
            integrator=Integrator(dt=dt, scheme=VelocityVerlet(),
                forces=[LennardJones(pair_table=pt_t, pairs=:neighborlist,
                                     neighborlist=ClusterPairList(buffer=skin, force_accumulation=:fixed64),
                                     vdw_modifier=:none)],
                methods=[ConstantVolume(allp; thermostat=CSVR(kT=kT, tau=0.2))]))
        prepare!(sim_t)
        tuned = tune_dispersion(state(sim_t), DispersionESP(real_cutoff=rc_t);
                                target=sp_tune_target, reference_tolerance=sp_tune_ref)
        @printf("  tune_dispersion(SPC/E, rc=%.2f nm): tol=%.1e, mesh=%s, rel_force_err=%.3e\n",
                rc_t, tuned.force.tolerance, string(tuned.mesh), tuned.relative_force_error)
        push!(tuning_rows, [
            "SPCE_slab", @sprintf("%.2f", rc_t), @sprintf("%.1e", sp_tune_target),
            @sprintf("%.6g", tuned.force.tolerance),
            string(tuned.mesh[1]), string(tuned.mesh[2]), string(tuned.mesh[3]),
            @sprintf("%.6e", tuned.relative_force_error),
        ])
        sim_t = nothing; GC.gc(); CUDA.reclaim()
    end

    cases = [
        (id="spce_trunc_rc09", label="Truncated LJ (rc=0.90 nm) + C²-ESP",       method="truncated", rc=0.90, use_ljpme=false),
        (id="spce_trunc_rc12", label="Truncated LJ (rc=1.20 nm) + C²-ESP",       method="truncated", rc=1.20, use_ljpme=false),
        (id="spce_ljpme_rc07", label="Dual-mesh C²-ESP + DispersionESP (0.70 nm)", method="ljpme",   rc=0.70, use_ljpme=true),
        (id="spce_ljpme_rc09", label="Dual-mesh C²-ESP + DispersionESP (0.90 nm)", method="ljpme",   rc=0.90, use_ljpme=true),
    ]

    manifest_rows = Vector{Vector{String}}()
    # Mass weights in kg/m^3 per nm^3 (using all O+H atoms weighted by atomic mass * U_NM3_TO_KGM3)
    mass_w_kgm3 = init.masses .* U_NM3_TO_KGM3

    for (ci, c) in enumerate(cases)
        sys = ParticleSystem(
            eq_pos;
            velocities=eq_vel,
            box=(Lx, Ly, Lz),
            types=[:O, :H],
            typeids=init.typeids,
            masses=init.masses,
            charges=init.charges,
            topology=Topology(exclusions=init.excls),
        )
        forces = make_spce_forces(c.rc, skin; use_ljpme=c.use_ljpme, tol=sp_tol)
        sim = Simulation(
            sys;
            groups=Groups(allp),
            observables=[thermo, press],
            precision=:f32,
            seed=3000 + ci,
            integrator=Integrator(
                dt=dt,
                scheme=VelocityVerlet(),
                forces=forces,
                methods=[ConstantVolume(allp; thermostat=CSVR(kT=kT, tau=0.2))],
                constraints=[rw_constraint],
            ),
        )
        prepare!(sim)
        st = state(sim)
        SC.evaluate_forces_into_f!(st, true)

        dual_active = c.use_ljpme ? (st.engine.run.cluster.dual !== nothing) : false
        if c.use_ljpme && !dual_active
            error("Expected fused dual-mesh (q, √c6) pipeline for $(c.id), but b.dual === nothing!")
        end

        spec = sim.lowlevel_integrator
        dtT = st.dt

        # Per-Hamiltonian re-equilibration
        zero_com_momentum!(st)
        SC.step_many!(st, spec, dtT, branch_eq; compute_energy=false)
        zero_com_momentum!(st)

        n_samples = prod_steps ÷ sample_every
        series_rows = Vector{Vector{String}}()
        sizehint!(series_rows, n_samples)

        hist_blocks = zeros(Float64, nblocks, nbins)
        block_counts = zeros(Int, nblocks)
        max_st_err = 0.0
        nans = 0
        gammas_mNm = Vector{Float64}(undef, n_samples)
        temps_K    = Vector{Float64}(undef, n_samples)

        # 1-step warmup with energy/virial so JIT is excluded from throughput timing
        SC.step!(st, spec, dtT; compute_energy=true)
        CUDA.synchronize()
        t0 = time()
        for s in 1:n_samples
            if sample_every > 1
                SC.step_many!(st, spec, dtT, sample_every - 1; compute_energy=false)
            end
            SC.step!(st, spec, dtT; compute_energy=true)

            ps = WF.sample_observable(sim, press; fields=p_fields)
            ts = WF.sample_observable(sim, thermo; fields=[:temperature, :potential_energy])
            pt = ps.pressure_tensor
            g_kJ = ps.surface_tension
            g_chk_kJ = 0.5 * ps.box.Lz * (pt.Pzz - 0.5 * (pt.Pxx + pt.Pyy))
            max_st_err = max(max_st_err, abs(g_kJ - g_chk_kJ))

            g_mNm = g_kJ * KJ_NM2_TO_MNM
            g_chk_mNm = g_chk_kJ * KJ_NM2_TO_MNM
            T_cur = ts.temperature / KB_GROMACS

            if !(isfinite(g_mNm) && isfinite(T_cur) && isfinite(ts.potential_energy))
                nans += 1
            end
            gammas_mNm[s] = g_mNm
            temps_K[s]    = T_cur

            step_cur = s * sample_every
            push!(series_rows, [
                string(step_cur),
                @sprintf("%.3f", step_cur * dt),
                @sprintf("%.3f", T_cur),
                @sprintf("%.6f", pt.Pxx),
                @sprintf("%.6f", pt.Pyy),
                @sprintf("%.6f", pt.Pzz),
                @sprintf("%.6f", g_kJ),
                @sprintf("%.4f", g_mNm),
                @sprintf("%.4f", g_chk_mNm),
                @sprintf("%.4f", ts.potential_energy),
            ])

            if step_cur % profile_every == 0
                bidx = clamp(div((s - 1) * nblocks, n_samples) + 1, 1, nblocks)
                rz_h = read_unpermuted(st, st.rz)
                accumulate_z_profile!(hist_blocks, block_counts, bidx, rz_h, mass_w_kgm3, Lx, Ly, Lz)
            end
        end
        CUDA.synchronize()
        elapsed = time() - t0
        sps = prod_steps / max(elapsed, 1e-6)
        ns_day = sps * dt * 86.4
        nans += count_nans(st)
        geom = check_water_geometry(st, init.waters, Lx, Ly, Lz)

        write_csv(
            joinpath(outdir, "spce_series_$(c.id).csv"),
            ["step", "time_ps", "T_K", "Pxx_kJ", "Pyy_kJ", "Pzz_kJ", "gamma_kJ",
             "gamma_mNm", "gamma_check_mNm", "U_pot_kJ"],
            series_rows,
        )
        zc, rm, rs = summarize_profile_blocks(hist_blocks, block_counts, Lz)
        mol_factor = 1.0 / (SPCE_MW_U * U_NM3_TO_KGM3)
        prof_rows = [
            [@sprintf("%.5f", zc[k]), @sprintf("%.4f", rm[k]), @sprintf("%.4f", rs[k]),
             @sprintf("%.5f", rm[k] * mol_factor)]
            for k in eachindex(zc)
        ]
        write_csv(
            joinpath(outdir, "spce_profile_$(c.id).csv"),
            ["z_nm", "rho_kgm3_mean", "rho_kgm3_sem", "rho_mol_nm3_mean"],
            prof_rows,
        )

        gstat = block_stats(gammas_mNm; nblocks=nblocks)
        tstat = block_stats(temps_K; nblocks=nblocks)
        dmesh = mesh_string(st.dispersion)
        emesh = mesh_string(st.electrostatics)
        @printf("  %-16s | gamma = %6.2f ± %4.2f mN/m | T = %6.2f K | dual=%-5s | mesh=%-9s | %.0f steps/s (%.0f ns/d) | dOH=%.1e | NaN=%d\n",
                c.id, gstat.mean, gstat.sem, tstat.mean, string(dual_active),
                c.use_ljpme ? dmesh : emesh, sps, ns_day, geom.max_dOH, nans)

        push!(manifest_rows, [
            c.id, c.label, c.method, "none", @sprintf("%.2f", c.rc), dmesh, emesh,
            string(dual_active), string(n_samples), @sprintf("%.1f", sps), @sprintf("%.2f", ns_day),
            @sprintf("%.3e", max_st_err), @sprintf("%.3e", geom.max_dOH), @sprintf("%.3e", geom.max_dHH),
            string(nans), @sprintf("%.3f", tstat.mean),
        ])

        sim = nothing; st = nothing; GC.gc(); CUDA.reclaim()
    end

    write_csv(
        joinpath(outdir, "spce_manifest.csv"),
        ["run_id", "label", "method", "vdw_modifier", "rc", "mesh", "elec_mesh", "dual_mesh",
         "n_samples", "steps_per_s", "ns_per_day", "max_st_identity_err",
         "max_dOH_nm", "max_dHH_nm", "nan_count", "T_K_mean"],
        manifest_rows,
    )
    return (; n_mol=init.n_mol, Lx, Ly, Lz, T_K, dt, prod_steps)
end

# ------------------------------------------------------------------------------
# Main entry point
# ------------------------------------------------------------------------------
function main()
    fast = tutorial_fast()
    outdir = tutorial_out_dir(@__DIR__)
    gpu_name = CUDA.name(CUDA.device())

    println("========================================================================")
    println("Tutorial T06: Liquid–Vapor Surface Tension with DispersionESP (LJPME)")
    println("  GPU  : ", gpu_name)
    println("  Mode : ", fast ? "TUTORIAL_FAST=1 (smoke)" : "PRODUCTION (full validation)")
    println("  Out  : ", outdir)
    println("========================================================================")

    t_all = time()
    tuning_rows = Vector{Vector{String}}()

    t_a0 = time()
    info_a = run_part_a!(outdir, fast, tuning_rows)
    @printf("  [Phase Timing] Part A elapsed: %.2f s\n", time() - t_a0)
    t_b0 = time()
    info_b = run_part_b!(outdir, fast, tuning_rows)
    @printf("  [Phase Timing] Part B elapsed: %.2f s\n", time() - t_b0)

    elapsed_all = time() - t_all
    write_csv(
        joinpath(outdir, "tuning.csv"),
        ["system", "rc", "target", "tuned_tol", "mesh_x", "mesh_y", "mesh_z", "rel_force_err"],
        tuning_rows,
    )
    write_csv(
        joinpath(outdir, "metadata.csv"),
        ["key", "value"],
        [
            ["mode", fast ? "fast" : "production"],
            ["gpu_name", gpu_name],
            ["lj_N", string(info_a.N)],
            ["lj_Lx", @sprintf("%.3f", info_a.Lx)],
            ["lj_Lz", @sprintf("%.3f", info_a.Lz)],
            ["lj_T_star", @sprintf("%.3f", info_a.T_star)],
            ["lj_dt", @sprintf("%.4f", info_a.dt)],
            ["lj_prod_steps", string(info_a.prod_steps)],
            ["spce_N_mol", string(info_b.n_mol)],
            ["spce_Lx_nm", @sprintf("%.3f", info_b.Lx)],
            ["spce_Lz_nm", @sprintf("%.3f", info_b.Lz)],
            ["spce_T_K", @sprintf("%.2f", info_b.T_K)],
            ["spce_dt_ps", @sprintf("%.4f", info_b.dt)],
            ["spce_prod_steps", string(info_b.prod_steps)],
            ["elapsed_s", @sprintf("%.2f", elapsed_all)],
        ],
    )

    @printf("\nTutorial T06 run.jl complete in %.2f s.\n", elapsed_all)
end

main()
