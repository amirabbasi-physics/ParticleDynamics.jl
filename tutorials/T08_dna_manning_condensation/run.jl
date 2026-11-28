#!/usr/bin/env julia
# ==============================================================================
# Tutorial T08: Primitive Cylindrical Polyelectrolyte Electrostatics & Manning
#               Counterion Condensation (DNA-like Linear Charge Density xi = 4.2)
# ==============================================================================
#
# Reproduces the polyelectrolyte counterion condensation benchmarks of
# Manning (1969) and Deserno, Holm & May (2000) in a primitive-model (implicit-
# solvent) cylindrical rod system in reduced Bjerrum / WCA units
# (sigma = 1, epsilon = 1, k_B T = 1, m = 1):
#   1. G. S. Manning (1969), J. Chem. Phys. 51, 924–933
#   2. M. Deserno, C. Holm & S. May (2000), Macromolecules 33, 199–206
#      ("Fraction of Condensed Counterions around a Charged Rod: Comparison of
#       Poisson-Boltzmann Theory and Computer Simulations")
#
# Showcases ParticleDynamics APIs:
#   - High-charge periodic polyelectrolyte rod along z pinned with `FreezeGroup(:hold)`
#   - `WCA` excluded volume via multi-type `PairTable` (zero rod-rod WCA work)
#   - `ClusterPairList(force_accumulation=:fixed64)` in Float32 (associative
#     64-bit fixed-point pair-force accumulation)
#   - `ESP(continuity=:c2)` + `CompactFFT` (audited against Float64 reference)
#   - Strict electroneutral salt-free cells (`net_charge=:error`) vs explicit
#     uniform neutralizing jellium background (`net_charge=:background`)
#   - `BAOAB` Langevin dynamics on mobile counterions (`FreezeGroup` DOF-aware)
#   - `TableWriter` (thermodynamic traces) and `InMemoryWriter` (radial profiles)
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T08_dna_manning_condensation/run.jl
#   julia --project tutorials/T08_dna_manning_condensation/run.jl
# ==============================================================================

using CUDA
using ParticleDynamics
using StaticArrays
using LinearAlgebra
using Random
using Statistics
using Printf

include(joinpath(@__DIR__, "..", "_common.jl"))

const ES = ParticleDynamics.Electrostatics
const SC = ParticleDynamics.SimulationCore

# ------------------------------------------------------------------------------
# Physical & geometric constants (reduced units: sigma = eps = kT = m = 1)
# ------------------------------------------------------------------------------

const SIGMA   = 1.0
const EPSILON = 1.0
const KT      = 1.0
const WCA_RC  = 2.0^(1.0 / 6.0) * SIGMA   # 1.122462048309373 sigma

const B_ROD   = 0.25                       # rod monomer axial spacing (sigma; gives b = 0.17 nm for sigma = 0.68 nm, thinner than B-DNA r0 ~ 1.0-1.2 nm where b/r0 ~ 0.14-0.17)
const N_ROD   = 160                        # rod monomers spanning periodic Lz
const LZ      = N_ROD * B_ROD              # 40.0 sigma
const LX      = 28.0                       # transverse box width (sigma)
const LY      = 28.0
const R0      = 1.0                        # effective rod-ion contact radius (sigma)
const R_CELL  = LX / sqrt(pi)              # equivalent cylindrical WS radius (~15.797 sigma)
const R_INSCR = 0.5 * LX                   # inscribed cylinder radius (14.0 sigma)
const R_MAX   = LX / sqrt(2.0)             # box corner distance (~19.799 sigma)

const RC_ELEC = 6.0                        # C2-ESP real-space cutoff (2*rc = 12 < LX = 28)
const ESP_TOL = 1e-4                       # C2-ESP tolerance (auto-resolves P=6, mesh=(24,24,32), CompactFFT)
const SKIN    = 0.5                        # ClusterPairList skin buffer
const DT      = 0.004                      # BAOAB timestep (tau)
const GAMMA   = 0.5                        # Langevin friction (fast radial diffusion D ~ 2)

@inline mic(d::Float64, L::Float64) = d - L * round(d / L)

# ------------------------------------------------------------------------------
# Case descriptors
# ------------------------------------------------------------------------------

struct RodCase
    id::String
    label::String
    q_rod::Float64
    q_ion::Float64
    n_ion::Int
    l_B::Float64
    net_charge::Symbol
    seed::UInt64
end

function make_cases()
    return [
        # Case 1: Primitive rod at DNA-like linear charge density with z=+1 counterions: xi = l_B / b = 1.05 / 0.25 = 4.2, Xi = 4.41
        RodCase("mono_bdna",    "Primitive Rod Monovalent (z=+1; xi=4.2)",
                -1.0, 1.0, N_ROD,      1.05, :error,      UInt64(801)),
        # Case 2: Primitive rod at DNA-like linear charge density with z=+2 counterions: z*xi = 8.4, strong coupling Xi = 35.3
        RodCase("diva_bdna",    "Primitive Rod Divalent (z=+2; z*xi=8.4)",
                -1.0, 2.0, N_ROD ÷ 2,  1.05, :error,      UInt64(802)),
        # Case 3: Sub-critical weak-charge control, xi = |q_rod|*q_ion*l_B/b = 0.50 < 1
        RodCase("subcrit_weak", "Sub-critical Weak Rod (z=+1; xi=0.5)",
                -0.5, 1.0, N_ROD ÷ 2,  0.25, :error,      UInt64(803)),
        # Case 4: Partial neutralization in uniform jellium background (Q_net = -80 e)
        RodCase("bg_partial",   "Partial Neutralization (net_charge=:background)",
                -1.0, 1.0, N_ROD ÷ 2,  1.05, :background, UInt64(804)),
    ]
end

# ------------------------------------------------------------------------------
# System builder: periodic rod along z + non-overlapping mobile counterions
# ------------------------------------------------------------------------------

function build_rod_system(c::RodCase)
    rng = MersenneTwister(c.seed)
    N = N_ROD + c.n_ion
    positions = Vector{SVector{3,Float64}}(undef, N)
    typeids = Vector{Int32}(undef, N)

    # Rod monomers along (x, y) = (0, 0), spanning [-LZ/2, LZ/2) uniformly
    for m in 1:N_ROD
        zm = -0.5 * LZ + (m - 0.5) * B_ROD
        positions[m] = SVector{3,Float64}(0.0, 0.0, zm)
        typeids[m] = Int32(1)
    end

    # Mobile counterions placed outside rod core (r >= 1.45 sigma) with min spacing 1.25 sigma
    min_d2 = 1.25^2
    r_inner = 1.45
    r_outer = R_INSCR - 0.4
    placed = 0
    attempts = 0
    while placed < c.n_ion
        attempts += 1
        attempts < 2_000_000 || error("Failed to place counterions for $(c.id)")
        # Uniform random initial placement across the cylindrical annulus (unbiased)
        u = rand(rng)
        rad = sqrt(r_inner^2 + u * (r_outer^2 - r_inner^2))
        phi = 2.0 * pi * rand(rng)
        x = rad * cos(phi)
        y = rad * sin(phi)
        z = (rand(rng) - 0.5) * LZ

        ok = true
        for k in 1:placed
            pk = positions[N_ROD + k]
            dx = mic(x - pk[1], LX)
            dy = mic(y - pk[2], LY)
            dz = mic(z - pk[3], LZ)
            if dx * dx + dy * dy + dz * dz < min_d2
                ok = false
                break
            end
        end
        if ok
            placed += 1
            positions[N_ROD + placed] = SVector{3,Float64}(x, y, z)
            typeids[N_ROD + placed] = Int32(2)
        end
    end

    # Initial Maxwell-Boltzmann velocities on mobile ions, exact zero on frozen rod
    velocities = Vector{SVector{3,Float64}}(undef, N)
    for m in 1:N_ROD
        velocities[m] = SVector{3,Float64}(0.0, 0.0, 0.0)
    end
    for k in 1:c.n_ion
        velocities[N_ROD + k] = SVector{3,Float64}(
            randn(rng) * sqrt(KT),
            randn(rng) * sqrt(KT),
            randn(rng) * sqrt(KT),
        )
    end

    system = ParticleSystem(
        positions;
        box=PeriodicBox((LX, LY, LZ)),
        types=[:Rod, :Ion],
        typeids=typeids,
        masses=Dict(:Rod => 1.0, :Ion => 1.0),
        charges=Dict(:Rod => c.q_rod, :Ion => c.q_ion),
        velocities=velocities,
    )
    return (; system, rod_positions0=positions[1:N_ROD])
end

"""Build multi-type WCA excluded volume with zero rod-rod WCA work on `ClusterPairList(:fixed64)`."""
function make_rod_wca()
    # Rod beads are spaced by b = 0.25*sigma and held rigid by FreezeGroup(:hold);
    # setting epsilon_Rod,Rod = 0 skips rod-rod steric overlap & pair work while
    # preserving WCA repulsion for Rod-Ion and Ion-Ion pairs.
    pt = PairTable(
        sigma=[SIGMA SIGMA; SIGMA SIGMA],
        epsilon=[0.0 EPSILON; EPSILON EPSILON],
        cutoff=[0.0 WCA_RC; WCA_RC WCA_RC],
        type_names=[:Rod, :Ion],
    )
    return WCA(
        pair_table=pt,
        pairs=:neighborlist,
        neighborlist=ClusterPairList(buffer=SKIN, force_accumulation=:fixed64),
    )
end

# ------------------------------------------------------------------------------
# Configure & optionally audit C2-ESP + CompactFFT on the monovalent primitive-rod cell
# ------------------------------------------------------------------------------

function configure_bdna_c2_esp(c_mono::RodCase; audit_f64_ref::Bool=true)
    esp_proto = ESP(
        coulomb_prefactor=c_mono.l_B,
        real_cutoff=RC_ELEC,
        tolerance=ESP_TOL,
        continuity=:c2,
        net_charge=:error,
        boundary=:tin_foil,
    )
    spec = electrostatics_spec(esp_proto, Float32)
    mesh = ES.resolve_mesh(spec, (LX, LY, LZ))
    cfft_active = ES.maybe_compact_fft_plan(Float32, mesh) !== nothing
    @assert cfft_active "Expected CompactFFT active for C2-ESP mesh $(mesh)"

    rel_err_ion = NaN
    force_time_ms = NaN
    if audit_f64_ref
        built = build_rod_system(c_mono)
        all_grp = Group(:all, AllSelection())
        wca = make_rod_wca()

        function _eval_coul(T, esp_f)
            sim = Simulation(
                built.system;
                groups=Groups(all_grp),
                integrator=Integrator(
                    dt=DT,
                    scheme=BAOAB(track_thermo=false),
                    forces=[wca, esp_f],
                    methods=[Langevin(all_grp; gamma=GAMMA, kT=KT)],
                ),
                precision=T,
                seed=UInt64(9801),
            )
            prepare!(sim)
            st = state(sim)
            SC.invalidate_forces!(st); SC.evaluate_current_configuration!(st, false)
            Ftot = vcat(permutedims(Float64.(Array(st.fx))),
                        permutedims(Float64.(Array(st.fy))),
                        permutedims(Float64.(Array(st.fz))))
            t_ms = NaN
            if T === Float32
                SC.invalidate_forces!(st); SC.evaluate_current_configuration!(st, false)
                CUDA.synchronize()
                ts = sort!([1e3 * CUDA.@elapsed(begin
                    SC.invalidate_forces!(st)
                    SC.evaluate_current_configuration!(st, false)
                end) for _ in 1:9])
                t_ms = ts[5]
            end
            SC.detach_electrostatics!(st)
            SC.invalidate_forces!(st); SC.evaluate_current_configuration!(st, false)
            Fnb = vcat(permutedims(Float64.(Array(st.fx))),
                       permutedims(Float64.(Array(st.fy))),
                       permutedims(Float64.(Array(st.fz))))
            sim = nothing
            CUDA.reclaim()
            return Ftot .- Fnb, t_ms
        end

        esp_pinned = ESP(
            coulomb_prefactor=c_mono.l_B,
            real_cutoff=RC_ELEC,
            tolerance=ESP_TOL,
            order=spec.window.order,
            continuity=:c2,
            mesh=mesh,
            net_charge=:error,
            boundary=:tin_foil,
        )
        esp_ref = ESP(
            coulomb_prefactor=c_mono.l_B,
            real_cutoff=RC_ELEC,
            tolerance=1e-8,
            continuity=:c2,
            net_charge=:error,
            boundary=:tin_foil,
        )
        F32, force_time_ms = _eval_coul(Float32, esp_pinned)
        Fref, _ = _eval_coul(Float64, esp_ref)
        F32_ion = @view F32[:, (N_ROD + 1):end]
        Fref_ion = @view Fref[:, (N_ROD + 1):end]
        rel_err_ion = norm(F32_ion .- Fref_ion) / norm(Fref_ion)
    end

    return (;
        mesh=mesh,
        order=spec.window.order,
        tolerance=ESP_TOL,
        split_shape=spec.split.shape,
        window_shape=spec.window.shape,
        rel_force_err=rel_err_ion,
        force_time_ms=force_time_ms,
        compact_fft_active=cfft_active,
    )
end

# ------------------------------------------------------------------------------
# Guard check: verify `net_charge=:error` rejects non-neutral charged rod
# ------------------------------------------------------------------------------

function verify_net_charge_guard(c_bg::RodCase, esp_cfg)
    built = build_rod_system(c_bg)
    rod_grp = Group(:rod, TypeSelection(:Rod))
    ion_grp = Group(:ion, TypeSelection(:Ion))
    wca = make_rod_wca()
    esp_strict = ESP(
        coulomb_prefactor=c_bg.l_B,
        real_cutoff=RC_ELEC,
        tolerance=esp_cfg.tolerance,
        order=esp_cfg.order,
        continuity=:c2,
        mesh=esp_cfg.mesh,
        net_charge=:error,
        boundary=:tin_foil,
    )
    sim = Simulation(
        built.system;
        groups=Groups(rod_grp, ion_grp),
        integrator=Integrator(
            dt=DT,
            scheme=BAOAB(track_thermo=false),
            forces=[wca, esp_strict],
            methods=[
                Langevin(ion_grp; gamma=GAMMA, kT=KT),
                Langevin(rod_grp; gamma=GAMMA, kT=0.0),
            ],
            constraints=[FreezeGroup(rod_grp; mode=:hold)],
        ),
        precision=Float32,
        seed=UInt64(9802),
    )
    rejected = false
    err_msg = ""
    try
        prepare!(sim)
    catch e
        if e isa ArgumentError && occursin("net charge", lowercase(sprint(showerror, e)))
            rejected = true
            err_msg = sprint(showerror, e)
        else
            rethrow(e)
        end
    end
    @assert rejected "Expected ESP(net_charge=:error) to reject non-neutral system!"
    return rejected, err_msg
end

# ------------------------------------------------------------------------------
# Radial histogram & condensed axial pair correlation accumulation
# ------------------------------------------------------------------------------

"""Accumulate radial counts into `hist_r` (bin width `dr`) and axial condensed-ion pair histogram."""
function accumulate_frame_histograms!(
    hist_r::AbstractVector{Float64},
    hist_dz::AbstractVector{Float64},
    n_cond_ref::Base.RefValue{Int},
    pos_frame::AbstractMatrix{<:AbstractFloat},
    n_rod::Int,
    n_ion::Int,
    dr::Float64,
    dz_bin::Float64,
    r_cond_cut::Float64,
)
    nb_r = length(hist_r)
    nb_dz = length(hist_dz)
    inv_dr = 1.0 / dr
    inv_dz = 1.0 / dz_bin
    z_max = nb_dz * dz_bin

    cond_z = Float64[]
    sizehint!(cond_z, n_ion)
    n_nan = 0

    @inbounds for k in 1:n_ion
        idx = n_rod + k
        x = Float64(pos_frame[idx, 1])
        y = Float64(pos_frame[idx, 2])
        z = Float64(pos_frame[idx, 3])
        if !(isfinite(x) && isfinite(y) && isfinite(z))
            n_nan += 1
            continue
        end
        dx = mic(x, LX)
        dy = mic(y, LY)
        r = hypot(dx, dy)
        b = Int(floor(r * inv_dr)) + 1
        if 1 <= b <= nb_r
            hist_r[b] += 1.0
        end
        if r <= r_cond_cut
            push!(cond_z, z)
        end
    end

    nc = length(cond_z)
    n_cond_ref[] += nc
    @inbounds for i in 1:(nc - 1)
        zi = cond_z[i]
        for j in (i + 1):nc
            adz = abs(mic(cond_z[j] - zi, LZ))
            if adz < z_max
                b = Int(floor(adz * inv_dz)) + 1
                if 1 <= b <= nb_dz
                    hist_dz[b] += 2.0
                end
            end
        end
    end
    return n_nan
end

# ------------------------------------------------------------------------------
# Single-case GPU driver
# ------------------------------------------------------------------------------

function run_case(
    c::RodCase,
    esp_cfg;
    eq_steps::Int,
    prod_steps::Int,
    nblocks::Int,
    sample_every::Int,
    dr::Float64,
    dz_bin::Float64,
    dz_max::Float64,
    r_cond_cut::Float64,
    outdir::String,
)
    t0 = time()
    built = build_rod_system(c)
    all_grp = Group(:all, AllSelection())
    rod_grp = Group(:rod, TypeSelection(:Rod))
    ion_grp = Group(:ion, TypeSelection(:Ion))

    wca = make_rod_wca()
    esp = ESP(
        coulomb_prefactor=c.l_B,
        real_cutoff=RC_ELEC,
        tolerance=esp_cfg.tolerance,
        order=esp_cfg.order,
        continuity=:c2,
        mesh=esp_cfg.mesh,
        net_charge=c.net_charge,
        boundary=:tin_foil,
    )

    thermo_ion = ThermodynamicObservable(ion_grp; name=:thermo_ion)
    thermo_all = ThermodynamicObservable(all_grp; name=:thermo_all)

    sim = Simulation(
        built.system;
        groups=Groups(all_grp, rod_grp, ion_grp),
        integrator=Integrator(
            dt=DT,
            scheme=BAOAB(track_thermo=false),
            forces=[wca, esp],
            methods=[
                Langevin(ion_grp; gamma=GAMMA, kT=KT),
                Langevin(rod_grp; gamma=GAMMA, kT=0.0),
            ],
            constraints=[FreezeGroup(rod_grp; mode=:hold)],
        ),
        observables=[thermo_ion, thermo_all],
        writers=Writer[],
        precision=Float32,
        seed=c.seed,
    )
    prepare!(sim)

    st = state(sim)
    cfft_ok = (st.electrostatics !== nothing && st.electrostatics.ws.compact_fft !== nothing)
    @assert cfft_ok "CompactFFT not active for $(c.id)"
    @assert st.force_accumulation === :fixed64 "ClusterPairList(:fixed64) not configured for $(c.id)"

    # Exact background energy check from ElectrostaticsSolver
    s_elec = st.electrostatics
    Q_net = N_ROD * c.q_rod + c.n_ion * c.q_ion
    V_box = LX * LY * LZ
    u_bg_solver = ES.background_energy(s_elec)
    u_bg_exact  = (c.net_charge === :background) ? (-c.l_B * s_elec.bgcoef * Q_net^2 / V_box) : 0.0

    # Stage 1: BAOAB equilibration (GPU step_many!)
    step_many!(st, sim.lowlevel_integrator, DT, eq_steps; compute_energy=false)
    f64_ok = (st.cluster !== nothing && st.cluster.use_fixed64)
    @assert f64_ok "ClusterPairList(:fixed64) not active on device for $(c.id)"

    # Stage 2: Production in `nblocks` contiguous blocks with TableWriter + InMemoryWriter
    @assert prod_steps % nblocks == 0
    blk_steps = prod_steps ÷ nblocks
    @assert blk_steps % sample_every == 0

    thermo_csv = joinpath(outdir, "thermo_$(c.id).csv")
    table_w = TableWriter(
        thermo_csv;
        every=sample_every,
        observables=[
            thermo_ion => [:temperature, :kinetic_energy],
            thermo_all => [:potential_energy, :total_energy],
        ],
        mode=:replace,
    )
    mem_w = InMemoryWriter(
        every=sample_every,
        fields=[:positions, :forces],
        observables=[
            thermo_ion => [:temperature],
            thermo_all => [:potential_energy],
        ],
        write_start=false,
    )
    sim.writers = Writer[table_w, mem_w]
    prepare!(sim)
    reset_step!(sim, 0)
    reset_observables!(sim)

    nb_r = Int(ceil(R_MAX / dr))
    nb_dz = Int(round(dz_max / dz_bin))

    P_blk = zeros(Float64, nb_r, nblocks)
    n_blk = zeros(Float64, nb_r, nblocks)
    gz_blk = zeros(Float64, nb_dz, nblocks)
    cond_frac_blk = zeros(Float64, nblocks)

    T_all = Float64[]
    U_all = Float64[]
    rod_max_disp = 0.0
    total_nans = 0
    rod_q_total = N_ROD * abs(c.q_rod)

    for b in 1:nblocks
        empty!(mem_w)
        run!(sim, Stage(Symbol("prod_$(c.id)_b$(b)"), steps=blk_steps; progress=false))
        rec = recorded_data(mem_w)
        nf = length(rec.step)
        pos = rec.positions   # N x 3 x nf
        frc = rec.forces      # N x 3 x nf

        append!(T_all, Float64.(rec.thermo_ion.temperature))
        append!(U_all, Float64.(rec.thermo_all.potential_energy))

        hist_r = zeros(Float64, nb_r)
        hist_dz = zeros(Float64, nb_dz)
        n_cond_ref = Ref(0)

        for f in 1:nf
            pframe = @view pos[:, :, f]
            total_nans += accumulate_frame_histograms!(
                hist_r, hist_dz, n_cond_ref, pframe, N_ROD, c.n_ion, dr, dz_bin, r_cond_cut,
            )
            # Check force finiteness on sampled frames
            fframe = @view frc[:, :, f]
            @inbounds for i in axes(fframe, 1), d in 1:3
                isfinite(fframe[i, d]) || (total_nans += 1)
            end
        end

        # Verify immobility of frozen rod beads at end of every block
        p_end = @view pos[:, :, end]
        @inbounds for m in 1:N_ROD
            p0 = built.rod_positions0[m]
            dmax = max(
                abs(Float64(p_end[m, 1]) - Float64(Float32(p0[1]))),
                abs(Float64(p_end[m, 2]) - Float64(Float32(p0[2]))),
                abs(Float64(p_end[m, 3]) - Float64(Float32(p0[3]))),
            )
            rod_max_disp = max(rod_max_disp, dmax)
        end

        # Convert raw counts into cumulative charge fraction P(r_hi) and cylindrical density n(r)
        cum_cnt = 0.0
        for k in 1:nb_r
            cum_cnt += hist_r[k]
            P_blk[k, b] = (cum_cnt * c.q_ion) / (nf * rod_q_total)
            r_lo = (k - 1) * dr
            r_hi = k * dr
            if r_hi <= R_INSCR + 1e-9
                shell_vol = pi * (r_hi^2 - r_lo^2) * LZ
                n_blk[k, b] = hist_r[k] / (nf * shell_vol)
            else
                n_blk[k, b] = NaN
            end
        end

        # Normalize 1D axial pair correlation g_z(dz) of condensed ions (r <= r_cond_cut)
        mean_nc = n_cond_ref[] / nf
        cond_frac_blk[b] = mean_nc / c.n_ion
        # Ideal pair count per dz bin (folded |dz| in [0, dz_max)): 2 * dz_bin / LZ per ordered pair
        if mean_nc > 1.5
            ideal_pairs_per_frame = mean_nc * (mean_nc - 1.0) * (2.0 * dz_bin / LZ)
            for k in 1:nb_dz
                gz_blk[k, b] = hist_dz[k] / (nf * ideal_pairs_per_frame)
            end
        else
            gz_blk[:, b] .= NaN
        end
    end

    # Write radial profile CSV with per-block columns for independent analyze.jl block stats
    rad_header = vcat(
        ["r_lo", "r_mid", "r_hi", "P_mean", "P_sem", "n_mean", "n_sem"],
        ["P_blk_$(b)" for b in 1:nblocks],
        ["n_blk_$(b)" for b in 1:nblocks],
    )
    rad_rows = Vector{Vector{String}}(undef, nb_r)
    for k in 1:nb_r
        r_lo = (k - 1) * dr
        r_hi = k * dr
        r_mid = 0.5 * (r_lo + r_hi)
        pvals = @view P_blk[k, :]
        nvals = @view n_blk[k, :]
        pm = mean(pvals)
        ps = nblocks > 1 ? std(pvals) / sqrt(nblocks) : 0.0
        n_ok = all(isfinite, nvals)
        nm = n_ok ? mean(nvals) : NaN
        ns = (n_ok && nblocks > 1) ? std(nvals) / sqrt(nblocks) : NaN

        row = Vector{String}(undef, 7 + 2 * nblocks)
        row[1] = @sprintf("%.6f", r_lo)
        row[2] = @sprintf("%.6f", r_mid)
        row[3] = @sprintf("%.6f", r_hi)
        row[4] = @sprintf("%.8f", pm)
        row[5] = @sprintf("%.8f", ps)
        row[6] = isfinite(nm) ? @sprintf("%.8e", nm) : "NaN"
        row[7] = isfinite(ns) ? @sprintf("%.8e", ns) : "NaN"
        for b in 1:nblocks
            row[7 + b] = @sprintf("%.8f", P_blk[k, b])
            row[7 + nblocks + b] = isfinite(n_blk[k, b]) ? @sprintf("%.8e", n_blk[k, b]) : "NaN"
        end
        rad_rows[k] = row
    end
    write_csv(joinpath(outdir, "radial_$(c.id).csv"), rad_header, rad_rows)

    # Write axial condensed-ion pair correlation CSV
    gz_header = vcat(["dz_mid", "gz_mean", "gz_sem"], ["gz_blk_$(b)" for b in 1:nblocks])
    gz_rows = Vector{Vector{String}}(undef, nb_dz)
    for k in 1:nb_dz
        dz_mid = (k - 0.5) * dz_bin
        vals = @view gz_blk[k, :]
        ok = all(isfinite, vals)
        gm = ok ? mean(vals) : NaN
        gs = (ok && nblocks > 1) ? std(vals) / sqrt(nblocks) : NaN
        row = Vector{String}(undef, 3 + nblocks)
        row[1] = @sprintf("%.6f", dz_mid)
        row[2] = isfinite(gm) ? @sprintf("%.8f", gm) : "NaN"
        row[3] = isfinite(gs) ? @sprintf("%.8f", gs) : "NaN"
        for b in 1:nblocks
            row[3 + b] = isfinite(gz_blk[k, b]) ? @sprintf("%.8f", gz_blk[k, b]) : "NaN"
        end
        gz_rows[k] = row
    end
    write_csv(joinpath(outdir, "axial_corr_$(c.id).csv"), gz_header, gz_rows)

    T_st = block_stats(T_all; nblocks=nblocks)
    U_st = block_stats(U_all; nblocks=nblocks)
    xi = abs(c.q_rod) * c.l_B / B_ROD
    xi_eff = c.q_ion * xi
    Xi_coup = (c.q_ion^3) * c.l_B * xi / R0
    elapsed = time() - t0

    @printf("  [%-12s] z=%+.0f xi=%4.2f z*xi=%4.2f Xi=%5.1f | T*=%.4f±%.4f | U=%9.2f±%5.2f | U_bg=%8.3f | rod_disp=%.1e | NaN=%d | %.2f s\n",
            c.id, c.q_ion, xi, xi_eff, Xi_coup, T_st.mean, T_st.sem, U_st.mean, U_st.sem,
            u_bg_solver, rod_max_disp, total_nans, elapsed)
    flush(stdout)

    # Release GPU memory between cases
    sim.writers = Writer[]
    sim = nothing
    CUDA.reclaim()

    return (;
        case_id=c.id,
        label=c.label,
        z_ion=c.q_ion,
        q_rod=c.q_rod,
        n_rod=N_ROD,
        n_ion=c.n_ion,
        l_B=c.l_B,
        xi=xi,
        xi_eff=xi_eff,
        Xi_coup=Xi_coup,
        net_charge=String(c.net_charge),
        Q_net=Q_net,
        T_mean=T_st.mean,
        T_sem=T_st.sem,
        U_mean=U_st.mean,
        U_sem=U_st.sem,
        u_bg_solver=u_bg_solver,
        u_bg_exact=u_bg_exact,
        rod_max_disp=rod_max_disp,
        nan_count=total_nans,
        compact_fft=cfft_ok ? 1 : 0,
        fixed64=f64_ok ? 1 : 0,
        cond_frac_mean=mean(cond_frac_blk),
        elapsed_s=elapsed,
    )
end

# ------------------------------------------------------------------------------
# Main driver
# ------------------------------------------------------------------------------

function main()
    t_start = time()
    fast = tutorial_fast()
    outdir = tutorial_out_dir(@__DIR__)

    eq_steps     = fast ? 12_000  : 60_000
    prod_steps   = fast ? 24_000  : 320_000
    nblocks      = 8
    sample_every = fast ? 40      : 100
    dr           = 0.05
    dz_bin       = 0.15
    dz_max       = 8.10
    r_cond_cut   = 2.25

    cases = make_cases()

    println("==============================================================================")
    println("Tutorial T08: DNA / Polyelectrolyte Manning Counterion Condensation")
    @printf("  Mode      : %s (N_rod = %d, b = %.2f sigma, Box = %.1f x %.1f x %.1f sigma^3)\n",
            fast ? "TUTORIAL_FAST" : "PRODUCTION", N_ROD, B_ROD, LX, LY, LZ)
    @printf("  WS Cell   : R = L_x / sqrt(pi) = %.4f sigma, r0 = %.2f sigma, ln(R/r0) = %.4f\n",
            R_CELL, R0, log(R_CELL / R0))
    @printf("  Integrator: BAOAB (dt = %.4f, gamma = %.2f, kT = %.2f), Float32 + ClusterPairList(:fixed64)\n",
            DT, GAMMA, KT)
    @printf("  Horizons  : eq = %d steps (%.1f tau), prod = %d steps (%.1f tau), %d blocks\n",
            eq_steps, eq_steps * DT, prod_steps, prod_steps * DT, nblocks)
    println("  Output dir: ", outdir)
    println("==============================================================================")

    # Step 1: Resolve C2-ESP + CompactFFT (and audit Float32 vs Float64 tol=1e-8 reference in production)
    println("\n[ESP] Configuring C2-ESP + CompactFFT (rc = $(RC_ELEC) sigma, tol = $(ESP_TOL))...")
    t_esp = time()
    esp_cfg = configure_bdna_c2_esp(cases[1]; audit_f64_ref=!fast)
    if isfinite(esp_cfg.rel_force_err)
        @printf("      C2-ESP audited in %.2f s: mesh=%s, P=%d, err_ion=%.2e, force=%.3f ms, CompactFFT=%s\n",
                time() - t_esp, string(esp_cfg.mesh), esp_cfg.order,
                esp_cfg.rel_force_err, esp_cfg.force_time_ms, string(esp_cfg.compact_fft_active))
    else
        @printf("      C2-ESP resolved in %.2f s: mesh=%s, P=%d, CompactFFT=%s (F64 ref audit skipped in FAST mode)\n",
                time() - t_esp, string(esp_cfg.mesh), esp_cfg.order, string(esp_cfg.compact_fft_active))
    end

    # Step 2: Verify `net_charge=:error` guard rejects non-neutral Case 4
    println("\n[API] Verifying ESP(net_charge=:error) guard on charged rod (Q_net = $(Int(round(N_ROD * cases[4].q_rod + cases[4].n_ion * cases[4].q_ion))) e)...")
    guard_ok, guard_msg = verify_net_charge_guard(cases[4], esp_cfg)
    println("      Guard rejected non-neutral cell as expected: ", first(split(guard_msg, '\n')))

    # Step 3: Run all 4 polyelectrolyte cells
    println("\n[MD ] Running 4 polyelectrolyte cells on GPU...")
    summaries = Any[]
    for c in cases
        res = run_case(
            c, esp_cfg;
            eq_steps=eq_steps,
            prod_steps=prod_steps,
            nblocks=nblocks,
            sample_every=sample_every,
            dr=dr,
            dz_bin=dz_bin,
            dz_max=dz_max,
            r_cond_cut=r_cond_cut,
            outdir=outdir,
        )
        push!(summaries, res)
    end

    # Write per-case summary CSV
    write_csv(
        joinpath(outdir, "case_summary.csv"),
        [
            "case_id", "label", "z_ion", "q_rod", "n_rod", "n_ion", "l_B",
            "xi", "xi_eff", "Xi_coupling", "net_charge", "Q_net",
            "T_mean", "T_sem", "U_mean", "U_sem",
            "u_bg_solver", "u_bg_exact", "rod_max_disp", "nan_count",
            "compact_fft", "fixed64", "cond_frac_r225", "elapsed_s",
        ],
        [
            String[
                r.case_id, r.label,
                @sprintf("%.4f", r.z_ion), @sprintf("%.4f", r.q_rod),
                string(r.n_rod), string(r.n_ion), @sprintf("%.4f", r.l_B),
                @sprintf("%.6f", r.xi), @sprintf("%.6f", r.xi_eff), @sprintf("%.4f", r.Xi_coup),
                r.net_charge, @sprintf("%.4f", r.Q_net),
                @sprintf("%.6f", r.T_mean), @sprintf("%.6f", r.T_sem),
                @sprintf("%.6f", r.U_mean), @sprintf("%.6f", r.U_sem),
                @sprintf("%.8f", r.u_bg_solver), @sprintf("%.8f", r.u_bg_exact),
                @sprintf("%.4e", r.rod_max_disp), string(r.nan_count),
                string(r.compact_fft), string(r.fixed64),
                @sprintf("%.6f", r.cond_frac_mean), @sprintf("%.3f", r.elapsed_s),
            ] for r in summaries
        ],
    )

    elapsed = time() - t_start
    write_csv(
        joinpath(outdir, "metadata.csv"),
        ["key", "value"],
        [
            ["fast_mode", fast ? "1" : "0"],
            ["sigma", @sprintf("%.6f", SIGMA)],
            ["epsilon", @sprintf("%.6f", EPSILON)],
            ["kT", @sprintf("%.6f", KT)],
            ["b_rod", @sprintf("%.6f", B_ROD)],
            ["n_rod", string(N_ROD)],
            ["Lx", @sprintf("%.6f", LX)],
            ["Ly", @sprintf("%.6f", LY)],
            ["Lz", @sprintf("%.6f", LZ)],
            ["r0", @sprintf("%.6f", R0)],
            ["R_cell", @sprintf("%.8f", R_CELL)],
            ["R_inscr", @sprintf("%.6f", R_INSCR)],
            ["rc_elec", @sprintf("%.6f", RC_ELEC)],
            ["skin", @sprintf("%.6f", SKIN)],
            ["dt", @sprintf("%.6f", DT)],
            ["gamma", @sprintf("%.6f", GAMMA)],
            ["eq_steps", string(eq_steps)],
            ["prod_steps", string(prod_steps)],
            ["nblocks", string(nblocks)],
            ["sample_every", string(sample_every)],
            ["dr", @sprintf("%.6f", dr)],
            ["dz_bin", @sprintf("%.6f", dz_bin)],
            ["r_cond_cut", @sprintf("%.6f", r_cond_cut)],
            ["esp_mesh_x", string(esp_cfg.mesh[1])],
            ["esp_mesh_y", string(esp_cfg.mesh[2])],
            ["esp_mesh_z", string(esp_cfg.mesh[3])],
            ["esp_order", string(esp_cfg.order)],
            ["esp_tolerance", @sprintf("%.6e", esp_cfg.tolerance)],
            ["esp_split_shape", @sprintf("%.6f", esp_cfg.split_shape)],
            ["esp_window_shape", @sprintf("%.6f", esp_cfg.window_shape)],
            ["esp_rel_force_err", isfinite(esp_cfg.rel_force_err) ? @sprintf("%.6e", esp_cfg.rel_force_err) : "NaN"],
            ["esp_force_time_ms", isfinite(esp_cfg.force_time_ms) ? @sprintf("%.4f", esp_cfg.force_time_ms) : "NaN"],
            ["compact_fft_active", esp_cfg.compact_fft_active ? "1" : "0"],
            ["net_charge_guard_rejected", guard_ok ? "1" : "0"],
            ["elapsed_seconds", @sprintf("%.3f", elapsed)],
        ],
    )

    println("\n==============================================================================")
    @printf("Tutorial T08 GPU run finished in %.2f s -> %s\n", elapsed, outdir)
    println("==============================================================================")
end

main()
