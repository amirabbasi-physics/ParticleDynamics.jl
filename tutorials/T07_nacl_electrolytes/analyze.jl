# Tutorial T07: Quantitative Analysis & Literature Verification
# ==============================================================
# Analyzes GPU trajectories and observables produced by `run.jl` against:
#   - Joung & Cheatham (2008), J. Phys. Chem. B 112, 9020-9041 (SPC/E NaCl parameters & hydration)
#   - Joung & Cheatham (2009), J. Phys. Chem. B 113, 13279-13290 (concentrated solutions)
#   - Nezbeda, Moucka & Smith (2016), Mol. Phys. 114, 1665-1690 (JC-SPC/E solubility ~3.6-3.7 m)
#   - Mancinelli et al. (2007), J. Phys. Chem. B 111, 13570-13577 (experimental NaCl hydration shells)
#   - Lo Surdo et al. (1982), J. Chem. Thermodyn. 14, 649-662 (experimental density & V_phi at 298.15 K)
#   - Chambers, Stokes & Stokes (1956), J. Phys. Chem. 60, 985-986 (experimental NaCl conductivity)
#
# Computes with 8-block standard errors of the mean (SEM):
#   1. NPT solution density rho(m), apparent molar volume V_phi(m), molarity c(m), T, and P
#   2. Partial radial distribution functions g_Na-O(r), g_Cl-O(r), g_Na-Cl(r), g_O-O(r) and
#      running coordination numbers CN(Na-O), CN(Cl-O), CN_CIP(Na-Cl) at explicit r_min cutoffs
#   3. Per-species self-diffusion D_OW, D_Na+, D_Cl- (both GPU MSDObservable and unwrapped GSD
#      COM-corrected multi-origin MSD on aligned fit windows), Nernst-Einstein conductivity
#      sigma_NE, collective Einstein-Helfand conductivity sigma_EH (using target T = 298.15 K),
#      and inverse Haven ratio H_R^-1 = sigma_EH / sigma_NE.
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T07_nacl_electrolytes/analyze.jl
#   julia --project tutorials/T07_nacl_electrolytes/analyze.jl

using ParticleDynamics: read_gsd_frame!
using Statistics
using Printf

include(joinpath(@__DIR__, "..", "_common.jl"))

# ------------------------------------------------------------------
# Constants & literature reference tables (298.15 K, 1 bar)
# ------------------------------------------------------------------

const KB_KJ           = 0.00831446261815324    # kJ / (mol·K)
const T_TARGET_K      = 298.15                 # K (thermodynamic target temperature)
const BAR_TO_SIM      = 0.0602214076           # 1 bar in kJ / (mol·nm³)
const NA_NM3_TO_GCM3  = 602.214076             # N_A * 1e-21
const NA_NM3_TO_MOLAR = 0.602214076            # N_A * 1e-24 (ion pairs/nm³ -> mol/L)

# SI conductivity conversion: e² * (1 nm²/ps) / (1 nm³ * 1 kJ/mol) in S/m
const COND_SIM_TO_SM  = 15458.65456

const MASS_OW   = 15.9994
const MASS_HW   = 1.008
const MASS_NA   = 22.98977
const MASS_CL   = 35.453
const MASS_NACL = MASS_NA + MASS_CL

# Experimental aqueous NaCl mass density at 298.15 K, 1 bar (Lo Surdo et al. 1982 / CRC Handbook)
# Interpolated smoothly by molality m (mol/kg):
#   0 m -> 0.9970 g/cm³, 1 m -> 1.0362, 3 m -> 1.1058, 5 m -> 1.1678 g/cm³
function exp_nacl_density(m::Float64)
    # Polynomial fit to Lo Surdo et al. (1982) / CRC experimental density at 298.15 K (0..6 m)
    return 0.997048 + 0.04056 * m - 0.00148 * m^2 + 3.9e-5 * m^3
end

"""Apparent molar volume V_phi (cm^3/mol) from solution density rho and pure-solvent density rho0."""
function apparent_molar_volume(m::Float64, rho::Float64, rho0::Float64)
    m > 0.0 || return NaN
    return 1000.0 * (rho0 - rho) / (m * rho * rho0) + MASS_NACL / rho
end

"""Propagated SE on V_phi from independent SEs on rho and pure-solvent rho0."""
function apparent_molar_volume_se(m::Float64, rho::Float64, rho_se::Float64, rho0::Float64, rho0_se::Float64)
    m > 0.0 || return 0.0
    d_drho  = -(1000.0 / m + MASS_NACL) / (rho * rho)
    d_drho0 = (1000.0 / m) / (rho0 * rho0)
    return hypot(d_drho * rho_se, d_drho0 * rho0_se)
end

# Experimental aqueous NaCl specific conductivity (S/m) at 298.15 K interpolated from
# Chambers, Stokes & Stokes (1956), J. Phys. Chem. 60, 985-986 (rises monotonically to ~25.1 S/m near saturation ~5.3 M / 6.1 m)
function exp_nacl_conductivity_Sm(molarity_M::Float64)
    # Piecewise linear interpolation over Chambers, Stokes & Stokes (1956) 25 C table (M -> S/m)
    c_tab = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 4.5, 5.0, 5.3)
    k_tab = (0.0, 4.68, 8.58, 14.95, 19.67, 22.85, 23.80, 24.65, 25.10)
    c = clamp(molarity_M, c_tab[1], c_tab[end])
    for j in 1:(length(c_tab) - 1)
        if c_tab[j] <= c <= c_tab[j + 1]
            t = (c - c_tab[j]) / (c_tab[j + 1] - c_tab[j])
            return (1.0 - t) * k_tab[j] + t * k_tab[j + 1]
        end
    end
    return k_tab[end]
end

# ------------------------------------------------------------------
# Linear regression & RDF helpers
# ------------------------------------------------------------------

function linear_fit(t::AbstractVector{Float64}, y::AbstractVector{Float64}, idx)
    ts = @view t[idx]
    ys = @view y[idx]
    tm = mean(ts)
    ym = mean(ys)
    num = sum((ts[k] - tm) * (ys[k] - ym) for k in eachindex(ts))
    den = sum((ts[k] - tm)^2 for k in eachindex(ts))
    slope = den > 0 ? num / den : 0.0
    intercept = ym - slope * tm
    ss_res = sum((ys[k] - (slope * ts[k] + intercept))^2 for k in eachindex(ts))
    ss_tot = sum((ys[k] - ym)^2 for k in eachindex(ys))
    r2 = ss_tot > 0 ? 1.0 - ss_res / ss_tot : 1.0
    return (; slope, intercept, r2)
end

"""Accumulate minimum-image pair distance histogram between index sets `idxA` and `idxB`."""
function accumulate_rdf_frame!(
    hist::Vector{Float64},
    rx::AbstractVector{Float64},
    ry::AbstractVector{Float64},
    rz::AbstractVector{Float64},
    idxA::Vector{Int},
    idxB::Vector{Int},
    same_species::Bool,
    Lx::Float64, Ly::Float64, Lz::Float64,
    dr::Float64, nbins::Int,
)
    rcut = nbins * dr
    rcut2 = rcut * rcut
    inv_dr = 1.0 / dr
    invLx = 1.0 / Lx; invLy = 1.0 / Ly; invLz = 1.0 / Lz
    nA = length(idxA); nB = length(idxB)
    if same_species
        @inbounds for a in 1:(nA - 1)
            i = idxA[a]
            xi = rx[i]; yi = ry[i]; zi = rz[i]
            for b in (a + 1):nA
                j = idxA[b]
                dx = rx[j] - xi; dx -= Lx * round(dx * invLx)
                dy = ry[j] - yi; dy -= Ly * round(dy * invLy)
                dz = rz[j] - zi; dz -= Lz * round(dz * invLz)
                r2 = dx*dx + dy*dy + dz*dz
                if r2 < rcut2
                    bin = floor(Int, sqrt(r2) * inv_dr) + 1
                    if 1 <= bin <= nbins
                        hist[bin] += 2.0
                    end
                end
            end
        end
    else
        @inbounds for a in 1:nA
            i = idxA[a]
            xi = rx[i]; yi = ry[i]; zi = rz[i]
            for b in 1:nB
                j = idxB[b]
                dx = rx[j] - xi; dx -= Lx * round(dx * invLx)
                dy = ry[j] - yi; dy -= Ly * round(dy * invLy)
                dz = rz[j] - zi; dz -= Lz * round(dz * invLz)
                r2 = dx*dx + dy*dy + dz*dz
                if r2 < rcut2
                    bin = floor(Int, sqrt(r2) * inv_dr) + 1
                    if 1 <= bin <= nbins
                        hist[bin] += 1.0
                    end
                end
            end
        end
    end
    return hist
end

"""Normalize pair histogram `hist` (summed over `nframes`) to `g(r)` and running coordination `n(r)`."""
function normalize_rdf(hist::Vector{Float64}, nA::Int, nB::Int, V::Float64, nframes::Int, dr::Float64)
    nbins = length(hist)
    r_mid = [(k - 0.5) * dr for k in 1:nbins]
    g = zeros(Float64, nbins)
    cn = zeros(Float64, nbins)
    if nA == 0 || nB == 0 || nframes == 0
        return r_mid, g, cn
    end
    rhoB = nB / V
    acc = 0.0
    for k in 1:nbins
        r_lo = (k - 1) * dr
        r_hi = k * dr
        shell_vol = (4.0 / 3.0) * pi * (r_hi^3 - r_lo^3)
        per_A = hist[k] / (nframes * nA)
        acc += per_A
        cn[k] = acc
        g[k] = per_A / (rhoB * shell_vol)
    end
    return r_mid, g, cn
end

"""Find first RDF peak `(r_peak, g_peak)` in `[r_lo, r_hi]` and first minimum `r_min` in `[min_lo, min_hi]`."""
function rdf_shell_features(
    r::Vector{Float64},
    g::Vector{Float64},
    cn::Vector{Float64};
    peak_window::Tuple{Float64,Float64},
    min_window::Tuple{Float64,Float64},
)
    p_idx = findall(x -> peak_window[1] <= x <= peak_window[2], r)
    pk_rel = argmax(@view g[p_idx])
    k_pk = p_idx[pk_rel]

    # Parabolic sub-bin interpolation around peak for clean r_max
    r_peak = r[k_pk]
    g_peak = g[k_pk]
    if 1 < k_pk < length(r) && g[k_pk] >= g[k_pk - 1] && g[k_pk] >= g[k_pk + 1]
        y1 = g[k_pk - 1]; y2 = g[k_pk]; y3 = g[k_pk + 1]
        denom = y1 - 2.0 * y2 + y3
        if denom < -1e-12
            delta = 0.5 * (y1 - y3) / denom
            r_peak = r[k_pk] + clamp(delta, -0.5, 0.5) * (r[2] - r[1])
        end
    end

    m_idx = findall(x -> min_window[1] <= x <= min_window[2], r)
    # Use a 5-point moving average to avoid picking a single noisy bin as the first minimum
    g_smooth = copy(g)
    for k in 3:(length(g) - 2)
        g_smooth[k] = 0.2 * (g[k-2] + g[k-1] + g[k] + g[k+1] + g[k+2])
    end
    mn_rel = argmin(@view g_smooth[m_idx])
    k_min = m_idx[mn_rel]
    return (; r_peak, g_peak, r_min=r[k_min], cn_first=cn[k_min], k_min)
end

# ------------------------------------------------------------------
# Multi-origin unwrapped MSD & Einstein-Helfand charge displacement
# ------------------------------------------------------------------

"""
Compute sliding-origin single-species MSD curves across `nblocks` contiguous
blocks of frames `[b_start : b_end]`, with lag indices `0:max_lag`.
Positions `pos` have shape `(3, n_species, n_frames)` (already COM-drift corrected).
"""
function block_species_msd(pos::Array{Float64,3}, max_lag::Int, nblocks::Int)
    _, n_sp, n_fr = size(pos)
    blen = n_fr ÷ nblocks
    eff_lag = min(max_lag, blen - 2)
    msd_blk = zeros(Float64, eff_lag + 1, nblocks)
    for b in 1:nblocks
        i0 = (b - 1) * blen + 1
        i1 = b * blen
        for lag in 1:eff_lag
            n_orig = i1 - i0 + 1 - lag
            s = 0.0
            @inbounds for f in i0:(i1 - lag)
                f2 = f + lag
                for p in 1:n_sp
                    dx = pos[1, p, f2] - pos[1, p, f]
                    dy = pos[2, p, f2] - pos[2, p, f]
                    dz = pos[3, p, f2] - pos[3, p, f]
                    s += dx*dx + dy*dy + dz*dz
                end
            end
            msd_blk[lag + 1, b] = s / (n_orig * n_sp)
        end
    end
    return msd_blk
end

"""
Compute sliding-origin collective charge-current MSD `<|ΔM_q(t)|²>` across `nblocks`
contiguous blocks from `Mq` of shape `(3, n_frames)` (`M_q(t) = Σ q_i r_i^unwrap(t)`).
"""
function block_collective_eh(Mq::Matrix{Float64}, max_lag::Int, nblocks::Int)
    _, n_fr = size(Mq)
    blen = n_fr ÷ nblocks
    eff_lag = min(max_lag, blen - 2)
    eh_blk = zeros(Float64, eff_lag + 1, nblocks)
    for b in 1:nblocks
        i0 = (b - 1) * blen + 1
        i1 = b * blen
        for lag in 1:eff_lag
            n_orig = i1 - i0 + 1 - lag
            s = 0.0
            @inbounds for f in i0:(i1 - lag)
                f2 = f + lag
                dx = Mq[1, f2] - Mq[1, f]
                dy = Mq[2, f2] - Mq[2, f]
                dz = Mq[3, f2] - Mq[3, f]
                s += dx*dx + dy*dy + dz*dz
            end
            eh_blk[lag + 1, b] = s / n_orig
        end
    end
    return eh_blk
end

# ------------------------------------------------------------------
# Main verification routine
# ------------------------------------------------------------------

function main()
    fast = tutorial_fast()
    outdir = tutorial_out_dir(@__DIR__)

    println("==========================================================================")
    println("Tutorial T07 Analysis: Aqueous NaCl Electrolytes (Joung & Cheatham 2008/09)")
    println("  Mode: ", fast ? "TUTORIAL_FAST (relaxed statistical tolerances)" : "PRODUCTION (strict validation)")
    println("==========================================================================")

    man = read_csv_columns(joinpath(outdir, "manifest.csv"))
    n_runs = length(man["run_id"])
    checks_ok = true
    phys_ok   = true

    density_rows   = Vector{Vector{String}}()
    structure_rows = Vector{Vector{String}}()
    transport_rows = Vector{Vector{String}}()

    # Track arrays across concentrations for monotonicity, V_phi & hierarchy checks
    m_list     = Float64[]
    rho_list   = Float64[]
    rho_sems   = Float64[]
    rho0_sim   = NaN
    rho0_sem   = 0.0
    D_ow_list  = Float64[]
    D_na_list  = Float64[]
    D_cl_list  = Float64[]
    hr_inv_map = Dict{String,Tuple{Float64,Float64}}()
    cn_nacl_5m = (NaN, 0.0)

    dr = 0.002             # 0.002 nm = 0.02 Å fine RDF grid
    r_max_rdf = fast ? 0.78 : 0.90
    nbins = floor(Int, r_max_rdf / dr)
    nblocks = fast ? 4 : 8

    for idx in 1:n_runs
        run_id      = man["run_id"][idx]
        label       = man["label"][idx]
        n_water     = parse(Int, man["n_water"][idx])
        n_pairs     = parse(Int, man["n_pairs"][idx])
        N_atoms     = parse(Int, man["N_atoms"][idx])
        molality    = parse(Float64, man["molality"][idx])
        total_mass  = parse(Float64, man["total_mass"][idx])
        dt          = parse(Float64, man["dt"][idx])
        L_eq        = parse(Float64, man["L_eq"][idx])
        V_eq        = parse(Float64, man["V_eq"][idx])
        nvt_windows = parse(Int, man["nvt_windows"][idx])
        gsd_every   = parse(Int, man["gsd_every"][idx])
        n_frames    = parse(Int, man["n_gsd_frames"][idx])
        act_lj      = parse(Int, man["active_lj_types"][idx])
        fixed64     = man["use_fixed64"][idx] == "true"
        cfft        = man["compact_fft"][idx] == "true"
        dev_cr      = man["device_crescale"][idx] == "true"
        settle_err  = parse(Float64, man["max_settle_err_nm"][idx])
        T_nvt_K     = parse(Float64, man["T_nvt_mean_K"][idx])
        npt_csv     = man["npt_csv"][idx]
        msd_csv     = man["msd_csv"][idx]
        gsd_file    = man["gsd_file"][idx]
        has_ions    = n_pairs > 0

        @printf("\n==========================================================================\n")
        @printf("State %d/%d: %s  (m = %.3f mol/kg, N_H2O=%d, N_NaCl=%d)\n",
                idx, n_runs, label, molality, n_water, n_pairs)
        checks_ok &= verify_check("API/Engine ($(run_id))",
                                  (act_lj == 3) && fixed64 && dev_cr && (settle_err < 1e-5),
                                  @sprintf("act_LJ=%d, fixed64=%s, CompactFFT=%s, DeviceCRescale=%s, SETTLE=%.2e nm",
                                           act_lj, string(fixed64), string(cfft), string(dev_cr), settle_err))

        # --- Part A: NPT Density, Apparent Molar Volume V_phi & Thermodynamics ---
        npt_cols = read_csv_columns(joinpath(outdir, npt_csv))
        T_npt_vec = col_f64(npt_cols, "thermo.temperature") ./ KB_KJ
        P_npt_vec = col_f64(npt_cols, "press.pressure") ./ BAR_TO_SIM
        V_npt_vec = col_f64(npt_cols, "press.volume")
        L_npt_vec = col_f64(npt_cols, "press.Lx")
        rho_vec   = total_mass ./ (NA_NM3_TO_GCM3 .* V_npt_vec)
        molar_vec = n_pairs ./ (NA_NM3_TO_MOLAR .* V_npt_vec)

        T_st    = block_stats(T_npt_vec; nblocks=nblocks)
        P_st    = block_stats(P_npt_vec; nblocks=nblocks)
        L_st    = block_stats(L_npt_vec; nblocks=nblocks)
        V_st    = block_stats(V_npt_vec; nblocks=nblocks)
        rho_st  = block_stats(rho_vec;   nblocks=nblocks)
        mol_st  = block_stats(molar_vec; nblocks=nblocks)
        rho_exp = exp_nacl_density(molality)
        rho_diff = rho_st.mean - rho_exp
        rho_z    = rho_st.sem > 0 ? abs(rho_diff) / rho_st.sem : Inf
        rho_err_pct = 100.0 * rho_diff / rho_exp

        if !has_ions
            rho0_sim = rho_st.mean
            rho0_sem = rho_st.sem
        end
        V_phi_sim = has_ions && isfinite(rho0_sim) ? apparent_molar_volume(molality, rho_st.mean, rho0_sim) : NaN
        V_phi_sem = has_ions && isfinite(rho0_sim) ? apparent_molar_volume_se(molality, rho_st.mean, rho_st.sem, rho0_sim, rho0_sem) : 0.0
        V_phi_exp = has_ions ? apparent_molar_volume(molality, rho_exp, exp_nacl_density(0.0)) : NaN
        V_phi_pct = isfinite(V_phi_sim) ? 100.0 * (V_phi_sim - V_phi_exp) / V_phi_exp : NaN

        @printf("  [NPT] <T_full> = %.2f ± %.2f K | <P> = %.1f ± %.1f bar | <L> = %.4f ± %.4f nm\n",
                T_st.mean, T_st.sem, P_st.mean, P_st.sem, L_st.mean, L_st.sem)
        @printf("  [NPT] <rho> = %.4f ± %.4f g/cm³ (exp: %.4f, Δ=%+.4f ± %.4f g/cm³, %+.2f%%, %.1fσ) | c = %.3f ± %.3f M\n",
                rho_st.mean, rho_st.sem, rho_exp, rho_diff, rho_st.sem, rho_err_pct, rho_z, mol_st.mean, mol_st.sem)
        if isfinite(V_phi_sim)
            report_diagnostic("Apparent molar volume V_phi ($(run_id))", V_phi_sim, V_phi_sem;
                              unit="cm³/mol",
                              note=@sprintf("exp=%.2f, Δ=%+.2f (%+.1f%%)", V_phi_exp, V_phi_sim - V_phi_exp, V_phi_pct))
        end

        # Verify density within JC-SPC/E model expectation (~2.5% of experimental curve; note signed V_phi trend)
        phys_ok &= verify_range("rho($(run_id)) vs exp", rho_st.mean, rho_st.sem,
                                rho_exp * 0.975, rho_exp * 1.025; unit="g/cm³", fast_relax=fast)

        push!(m_list, molality)
        push!(rho_list, rho_st.mean)
        push!(rho_sems, rho_st.sem)

        push!(density_rows, String[
            run_id, label, string(n_water), string(n_pairs),
            @sprintf("%.4f", molality),
            @sprintf("%.4f", mol_st.mean), @sprintf("%.4f", mol_st.sem),
            @sprintf("%.3f", T_st.mean), @sprintf("%.3f", T_st.sem),
            @sprintf("%.2f", P_st.mean), @sprintf("%.2f", P_st.sem),
            @sprintf("%.6f", L_st.mean), @sprintf("%.6f", L_st.sem),
            @sprintf("%.6f", V_st.mean), @sprintf("%.6f", V_st.sem),
            @sprintf("%.6f", rho_st.mean), @sprintf("%.6f", rho_st.sem),
            @sprintf("%.6f", rho_exp), @sprintf("%.3f", rho_err_pct),
            isfinite(V_phi_sim) ? @sprintf("%.3f", V_phi_sim) : "NaN",
            isfinite(V_phi_sim) ? @sprintf("%.3f", V_phi_sem) : "NaN",
            isfinite(V_phi_exp) ? @sprintf("%.3f", V_phi_exp) : "NaN",
            isfinite(V_phi_pct) ? @sprintf("%.2f", V_phi_pct) : "NaN",
        ])

        # --- Load GSD unwrapped + wrapped trajectory via public read_gsd_frame! ---
        gsd_path = joinpath(outdir, gsd_file)
        f1 = read_gsd_frame!(gsd_path; frame=1)
        @assert haskey(f1.particle_properties, :position_unwrapped) "GSD missing particles/position_unwrapped"
        tid1 = f1.typeid
        idx_ow = findall(==(Int32(1)), tid1)
        idx_na = findall(==(Int32(3)), tid1)
        idx_cl = findall(==(Int32(4)), tid1)
        @assert length(idx_ow) == n_water
        @assert length(idx_na) == n_pairs
        @assert length(idx_cl) == n_pairs

        # Pre-allocate per-species unwrapped coordinate arrays (COM-drift subtracted)
        # and collective ion dipole M_q(t) = sum_i q_i r_i^unwrap(t)
        pos_ow = Array{Float64,3}(undef, 3, n_water, n_frames)
        pos_na = has_ions ? Array{Float64,3}(undef, 3, n_pairs, n_frames) : Array{Float64,3}(undef, 3, 0, n_frames)
        pos_cl = has_ions ? Array{Float64,3}(undef, 3, n_pairs, n_frames) : Array{Float64,3}(undef, 3, 0, n_frames)
        Mq     = has_ions ? zeros(Float64, 3, n_frames) : zeros(Float64, 3, 0)

        # Mass vector for exact COM subtraction on unwrapped trajectory
        masses = Vector{Float64}(undef, N_atoms)
        mass_by_tid = (MASS_OW, MASS_HW, MASS_NA, MASS_CL)
        @inbounds for i in 1:N_atoms
            masses[i] = mass_by_tid[tid1[i]]
        end
        inv_mtot = 1.0 / sum(masses)

        # Block RDF histograms (subsampled cleanly to ~300-600 frames for fast analysis)
        rdf_stride = max(1, n_frames ÷ (fast ? 60 : 400))
        h_oo_blk   = [zeros(Float64, nbins) for _ in 1:nblocks]
        h_nao_blk  = [zeros(Float64, nbins) for _ in 1:nblocks]
        h_clo_blk  = [zeros(Float64, nbins) for _ in 1:nblocks]
        h_nacl_blk = [zeros(Float64, nbins) for _ in 1:nblocks]
        nf_rdf_blk = zeros(Int, nblocks)
        blen_fr = n_frames ÷ nblocks

        for f in 1:n_frames
            fr = (f == 1) ? f1 : read_gsd_frame!(gsd_path; frame=f)
            pu = fr.particle_properties[:position_unwrapped]

            # Exact total-system COM position at frame f
            cmx = 0.0; cmy = 0.0; cmz = 0.0
            @inbounds for i in 1:N_atoms
                mi = masses[i]
                cmx += mi * Float64(pu[i, 1])
                cmy += mi * Float64(pu[i, 2])
                cmz += mi * Float64(pu[i, 3])
            end
            cmx *= inv_mtot; cmy *= inv_mtot; cmz *= inv_mtot

            @inbounds for (k, i) in enumerate(idx_ow)
                pos_ow[1, k, f] = Float64(pu[i, 1]) - cmx
                pos_ow[2, k, f] = Float64(pu[i, 2]) - cmy
                pos_ow[3, k, f] = Float64(pu[i, 3]) - cmz
            end
            if has_ions
                mx = 0.0; my = 0.0; mz = 0.0
                @inbounds for (k, i) in enumerate(idx_na)
                    ux = Float64(pu[i, 1]); uy = Float64(pu[i, 2]); uz = Float64(pu[i, 3])
                    pos_na[1, k, f] = ux - cmx
                    pos_na[2, k, f] = uy - cmy
                    pos_na[3, k, f] = uz - cmz
                    mx += ux; my += uy; mz += uz
                end
                @inbounds for (k, i) in enumerate(idx_cl)
                    ux = Float64(pu[i, 1]); uy = Float64(pu[i, 2]); uz = Float64(pu[i, 3])
                    pos_cl[1, k, f] = ux - cmx
                    pos_cl[2, k, f] = uy - cmy
                    pos_cl[3, k, f] = uz - cmz
                    mx -= ux; my -= uy; mz -= uz
                end
                Mq[1, f] = mx; Mq[2, f] = my; Mq[3, f] = mz
            end

            if (f - 1) % rdf_stride == 0
                b = min(nblocks, (f - 1) ÷ blen_fr + 1)
                nf_rdf_blk[b] += 1
                rx64 = Float64.(fr.rx); ry64 = Float64.(fr.ry); rz64 = Float64.(fr.rz)
                Lx, Ly, Lz = Float64.(fr.box)
                accumulate_rdf_frame!(h_oo_blk[b], rx64, ry64, rz64, idx_ow, idx_ow, true, Lx, Ly, Lz, dr, nbins)
                if has_ions
                    accumulate_rdf_frame!(h_nao_blk[b],  rx64, ry64, rz64, idx_na, idx_ow, false, Lx, Ly, Lz, dr, nbins)
                    accumulate_rdf_frame!(h_clo_blk[b],  rx64, ry64, rz64, idx_cl, idx_ow, false, Lx, Ly, Lz, dr, nbins)
                    accumulate_rdf_frame!(h_nacl_blk[b], rx64, ry64, rz64, idx_na, idx_cl, false, Lx, Ly, Lz, dr, nbins)
                end
            end
        end

        # --- Part B: Partial RDFs & Hydration Shell Coordination Numbers ---
        tot_rdf_frames = sum(nf_rdf_blk)
        h_oo_tot   = sum(h_oo_blk)
        h_nao_tot  = sum(h_nao_blk)
        h_clo_tot  = sum(h_clo_blk)
        h_nacl_tot = sum(h_nacl_blk)

        r_grid, g_oo,   cn_oo   = normalize_rdf(h_oo_tot,   n_water, n_water, V_eq, tot_rdf_frames, dr)
        _,      g_nao,  cn_nao  = normalize_rdf(h_nao_tot,  n_pairs, n_water, V_eq, tot_rdf_frames, dr)
        _,      g_clo,  cn_clo  = normalize_rdf(h_clo_tot,  n_pairs, n_water, V_eq, tot_rdf_frames, dr)
        _,      g_nacl, cn_nacl = normalize_rdf(h_nacl_tot, n_pairs, n_pairs, V_eq, tot_rdf_frames, dr)

        # Save full RDF & running coordination curves for plotting
        rdf_rows = Vector{Vector{String}}(undef, nbins)
        for k in 1:nbins
            rdf_rows[k] = String[
                @sprintf("%.5f", r_grid[k]),
                @sprintf("%.6f", g_oo[k]),   @sprintf("%.6f", cn_oo[k]),
                @sprintf("%.6f", g_nao[k]),  @sprintf("%.6f", cn_nao[k]),
                @sprintf("%.6f", g_clo[k]),  @sprintf("%.6f", cn_clo[k]),
                @sprintf("%.6f", g_nacl[k]), @sprintf("%.6f", cn_nacl[k]),
            ]
        end
        write_csv(
            joinpath(outdir, "summary_rdf_$(run_id).csv"),
            ["r_nm", "g_oo", "cn_oo", "g_nao", "cn_nao", "g_clo", "cn_clo", "g_nacl", "cn_nacl"],
            rdf_rows,
        )

        # O-O shell features
        oo_tot = rdf_shell_features(r_grid, g_oo, cn_oo; peak_window=(0.25, 0.31), min_window=(0.31, 0.36))
        oo_rpk_b = Float64[]; oo_cn_b = Float64[]
        for b in 1:nblocks
            _, gb, cnb = normalize_rdf(h_oo_blk[b], n_water, n_water, V_eq, nf_rdf_blk[b], dr)
            fb = rdf_shell_features(r_grid, gb, cnb; peak_window=(0.25, 0.31), min_window=(0.31, 0.36))
            push!(oo_rpk_b, fb.r_peak)
            push!(oo_cn_b, cnb[oo_tot.k_min])
        end
        r_oo_sem  = std(oo_rpk_b) / sqrt(nblocks)
        cn_oo_sem = std(oo_cn_b) / sqrt(nblocks)

        r_nao_pk = NaN; r_nao_sem = 0.0; g_nao_pk = NaN; r_nao_min = NaN; cn_nao_val = NaN; cn_nao_sem = 0.0
        r_clo_pk = NaN; r_clo_sem = 0.0; g_clo_pk = NaN; r_clo_min = NaN; cn_clo_val = NaN; cn_clo_sem = 0.0
        r_nacl_pk = NaN; g_nacl_pk = NaN; r_nacl_min = NaN; cn_nacl_val = NaN; cn_nacl_sem = 0.0

        if has_ions
            nao_tot  = rdf_shell_features(r_grid, g_nao,  cn_nao;  peak_window=(0.21, 0.27), min_window=(0.29, 0.35))
            clo_tot  = rdf_shell_features(r_grid, g_clo,  cn_clo;  peak_window=(0.28, 0.35), min_window=(0.35, 0.42))
            nacl_tot = rdf_shell_features(r_grid, g_nacl, cn_nacl; peak_window=(0.25, 0.33), min_window=(0.33, 0.40))

            r_nao_pk = nao_tot.r_peak; g_nao_pk = nao_tot.g_peak; r_nao_min = nao_tot.r_min; cn_nao_val = nao_tot.cn_first
            r_clo_pk = clo_tot.r_peak; g_clo_pk = clo_tot.g_peak; r_clo_min = clo_tot.r_min; cn_clo_val = clo_tot.cn_first
            r_nacl_pk = nacl_tot.r_peak; g_nacl_pk = nacl_tot.g_peak; r_nacl_min = nacl_tot.r_min; cn_nacl_val = nacl_tot.cn_first

            # Block SEMs for Na-O, Cl-O, Na-Cl using fixed total first-minimum cutoff for CN consistency
            nao_r_b = Float64[]; nao_cn_b = Float64[]
            clo_r_b = Float64[]; clo_cn_b = Float64[]
            nacl_cn_b = Float64[]
            for b in 1:nblocks
                _, gb_na, cnb_na = normalize_rdf(h_nao_blk[b],  n_pairs, n_water, V_eq, nf_rdf_blk[b], dr)
                _, gb_cl, cnb_cl = normalize_rdf(h_clo_blk[b],  n_pairs, n_water, V_eq, nf_rdf_blk[b], dr)
                _, _,     cnb_nc = normalize_rdf(h_nacl_blk[b], n_pairs, n_pairs, V_eq, nf_rdf_blk[b], dr)
                push!(nao_r_b,  rdf_shell_features(r_grid, gb_na, cnb_na; peak_window=(0.21, 0.27), min_window=(0.29, 0.35)).r_peak)
                push!(nao_cn_b, cnb_na[nao_tot.k_min])
                push!(clo_r_b,  rdf_shell_features(r_grid, gb_cl, cnb_cl; peak_window=(0.28, 0.35), min_window=(0.35, 0.42)).r_peak)
                push!(clo_cn_b, cnb_cl[clo_tot.k_min])
                push!(nacl_cn_b, cnb_nc[nacl_tot.k_min])
            end
            r_nao_sem   = std(nao_r_b) / sqrt(nblocks)
            cn_nao_sem  = std(nao_cn_b) / sqrt(nblocks)
            r_clo_sem   = std(clo_r_b) / sqrt(nblocks)
            cn_clo_sem  = std(clo_cn_b) / sqrt(nblocks)
            cn_nacl_sem = std(nacl_cn_b) / sqrt(nblocks)

            @printf("  [RDF] O-O   : r_max = %.4f ± %.4f nm (g=%.2f), CN(r_min=%.3f) = %.2f ± %.2f\n",
                    oo_tot.r_peak, r_oo_sem, oo_tot.g_peak, oo_tot.r_min, oo_tot.cn_first, cn_oo_sem)
            @printf("  [RDF] Na-O  : r_max = %.4f ± %.4f nm (g=%.2f), CN(r_min=%.3f) = %.2f ± %.2f\n",
                    r_nao_pk, r_nao_sem, g_nao_pk, r_nao_min, cn_nao_val, cn_nao_sem)
            @printf("  [RDF] Cl-O  : r_max = %.4f ± %.4f nm (g=%.2f), CN(r_min=%.3f) = %.2f ± %.2f\n",
                    r_clo_pk, r_clo_sem, g_clo_pk, r_clo_min, cn_clo_val, cn_clo_sem)
            @printf("  [RDF] Na-Cl : r_max = %.4f nm (g=%.2f), CN_CIP(r_min=%.3f) = %.3f ± %.3f\n",
                    r_nacl_pk, g_nacl_pk, r_nacl_min, cn_nacl_val, cn_nacl_sem)

            phys_ok &= verify_range("r_max(Na-O) ($(run_id))", r_nao_pk, r_nao_sem, 0.233, 0.244; unit="nm", fast_relax=fast)
            phys_ok &= verify_range("CN(Na-O) ($(run_id))",    cn_nao_val, cn_nao_sem, 5.1, 6.0; fast_relax=fast)
            phys_ok &= verify_range("r_max(Cl-O) ($(run_id))", r_clo_pk, r_clo_sem, 0.308, 0.324; unit="nm", fast_relax=fast)
            phys_ok &= verify_range("CN(Cl-O) ($(run_id))",    cn_clo_val, cn_clo_sem, 6.0, 7.5; fast_relax=fast)
            if molality > 4.0
                cn_nacl_5m = (cn_nacl_val, cn_nacl_sem)
                # Note: 5 m exceeds JC-SPC/E equilibrium solubility (~3.6-3.7 m, Nezbeda et al. 2016);
                # low CN_CIP over ~1 ns verifies short-time metastable dispersion, not thermodynamic stability.
                report_diagnostic("Metastable 5m CN_CIP(Na-Cl)", cn_nacl_val, cn_nacl_sem;
                                  note=@sprintf("r_min=%.3f nm; supersaturated vs JC sol. ~3.7 m", r_nacl_min))
            end
        else
            @printf("  [RDF] O-O   : r_max = %.4f ± %.4f nm (g=%.2f), CN(r_min=%.3f) = %.2f ± %.2f\n",
                    oo_tot.r_peak, r_oo_sem, oo_tot.g_peak, oo_tot.r_min, oo_tot.cn_first, cn_oo_sem)
        end

        push!(structure_rows, String[
            run_id, label, @sprintf("%.4f", molality),
            @sprintf("%.5f", oo_tot.r_peak), @sprintf("%.5f", r_oo_sem), @sprintf("%.3f", oo_tot.g_peak),
            @sprintf("%.4f", oo_tot.r_min), @sprintf("%.4f", oo_tot.cn_first), @sprintf("%.4f", cn_oo_sem),
            @sprintf("%.5f", r_nao_pk), @sprintf("%.5f", r_nao_sem), @sprintf("%.3f", g_nao_pk),
            @sprintf("%.4f", r_nao_min), @sprintf("%.4f", cn_nao_val), @sprintf("%.4f", cn_nao_sem),
            @sprintf("%.5f", r_clo_pk), @sprintf("%.5f", r_clo_sem), @sprintf("%.3f", g_clo_pk),
            @sprintf("%.4f", r_clo_min), @sprintf("%.4f", cn_clo_val), @sprintf("%.4f", cn_clo_sem),
            @sprintf("%.5f", r_nacl_pk), @sprintf("%.3f", g_nacl_pk),
            @sprintf("%.4f", r_nacl_min), @sprintf("%.4f", cn_nacl_val), @sprintf("%.4f", cn_nacl_sem),
        ])

        # --- Part C: Per-Species Self-Diffusion (GPU MSDObservable + GSD Unwrapped) & Conductivity ---
        # Align the online GPU MSDObservable fit interval with the offline GSD sliding-window
        # fit interval ([8.0, 36.0] ps in production) for an apples-to-apples comparison.
        dt_frame = gsd_every * dt    # ps per GSD frame
        max_lag_ps = fast ? 4.8 : 40.0
        max_lag = max(4, floor(Int, max_lag_ps / dt_frame))
        msd_ow_blk = block_species_msd(pos_ow, max_lag, nblocks)
        n_lag = size(msd_ow_blk, 1)
        t_lag = [(k - 1) * dt_frame for k in 1:n_lag]

        fit_lo_u = fast ? max(1.2, 0.25 * t_lag[end]) : 8.0
        fit_hi_u = fast ? t_lag[end] : min(36.0, t_lag[end])
        uidx = findall(t -> fit_lo_u <= t <= fit_hi_u, t_lag)
        @assert length(uidx) >= 3 "Insufficient lag points for MSD fit: $(length(uidx))"

        # 1. GPU MSDObservable linear slope across windows on the SAME [fit_lo_u, fit_hi_u] window
        msd_cols = read_csv_columns(joinpath(outdir, msd_csv))
        t_gpu    = col_f64(msd_cols, "elapsed_time")
        fit_lo_g = fit_lo_u
        fit_hi_g = min(fit_hi_u, t_gpu[end])
        gidx = findall(t -> fit_lo_g <= t <= fit_hi_g, t_gpu)
        @assert length(gidx) >= 3 "Insufficient GPU MSD points in [$fit_lo_g, $fit_hi_g]"

        function fit_gpu_species(prefix::String)
            ds = Float64[]
            for w in 1:nvt_windows
                yw = col_f64(msd_cols, "$(prefix)_w$(w)")
                push!(ds, linear_fit(t_gpu, yw, gidx).slope / 6.0)
            end
            return mean(ds), (nvt_windows > 1 ? std(ds) / sqrt(nvt_windows) : 0.0)
        end

        D_ow_gpu, D_ow_gpu_sem = fit_gpu_species("ow")
        D_na_gpu, D_na_gpu_sem = has_ions ? fit_gpu_species("na") : (NaN, 0.0)
        D_cl_gpu, D_cl_gpu_sem = has_ions ? fit_gpu_species("cl") : (NaN, 0.0)

        # 2. Sliding-origin COM-corrected unwrapped GSD MSD & Einstein-Helfand collective charge MSD
        D_ow_b = [linear_fit(t_lag, @view(msd_ow_blk[:, b]), uidx).slope / 6.0 for b in 1:nblocks]
        D_ow_u = mean(D_ow_b); D_ow_u_sem = std(D_ow_b) / sqrt(nblocks)

        D_na_u = NaN; D_na_u_sem = 0.0
        D_cl_u = NaN; D_cl_u_sem = 0.0
        sig_ne = NaN; sig_ne_sem = 0.0
        sig_eh = NaN; sig_eh_sem = 0.0
        hr_inv = NaN; hr_inv_sem = 0.0

        msd_na_blk = zeros(Float64, n_lag, nblocks)
        msd_cl_blk = zeros(Float64, n_lag, nblocks)
        eh_blk     = zeros(Float64, n_lag, nblocks)
        ne_curve_blk = zeros(Float64, n_lag, nblocks)

        if has_ions
            msd_na_blk = block_species_msd(pos_na, n_lag - 1, nblocks)
            msd_cl_blk = block_species_msd(pos_cl, n_lag - 1, nblocks)
            eh_blk     = block_collective_eh(Mq, n_lag - 1, nblocks)
            # Nernst-Einstein uncorrelated charge displacement curve: N_pair * (MSD_Na + MSD_Cl)
            ne_curve_blk .= n_pairs .* (msd_na_blk .+ msd_cl_blk)

            # Use the thermodynamic state temperature T_TARGET_K = 298.15 K (half-step CSVR
            # equilibrium state), not the depressed full-step Velocity-Verlet T_nvt_K (~296 K).
            kT_eff = KB_KJ * T_TARGET_K
            pref_cond = COND_SIM_TO_SM / (V_eq * kT_eff)

            D_na_b = Float64[]; D_cl_b = Float64[]
            sig_ne_b = Float64[]; sig_eh_b = Float64[]; hr_inv_b = Float64[]

            # Slightly shorter upper lag for collective EH reduces variance of single collective vector
            eh_hi = fast ? t_lag[end] : min(35.0, t_lag[end])
            eh_idx = findall(t -> fit_lo_u <= t <= eh_hi, t_lag)

            for b in 1:nblocks
                dna = linear_fit(t_lag, @view(msd_na_blk[:, b]), uidx).slope / 6.0
                dcl = linear_fit(t_lag, @view(msd_cl_blk[:, b]), uidx).slope / 6.0
                s_ne = pref_cond * n_pairs * (dna + dcl)
                s_eh = pref_cond * (linear_fit(t_lag, @view(eh_blk[:, b]), eh_idx).slope / 6.0)
                push!(D_na_b, dna); push!(D_cl_b, dcl)
                push!(sig_ne_b, s_ne); push!(sig_eh_b, s_eh)
                push!(hr_inv_b, s_eh / max(s_ne, 1e-12))
            end

            D_na_u = mean(D_na_b); D_na_u_sem = std(D_na_b) / sqrt(nblocks)
            D_cl_u = mean(D_cl_b); D_cl_u_sem = std(D_cl_b) / sqrt(nblocks)
            sig_ne = mean(sig_ne_b); sig_ne_sem = std(sig_ne_b) / sqrt(nblocks)
            sig_eh = mean(sig_eh_b); sig_eh_sem = std(sig_eh_b) / sqrt(nblocks)
            # Ratio of means with jackknife / block propagation for clean stability
            hr_inv = sig_eh / sig_ne
            hr_inv_sem = std(hr_inv_b) / sqrt(nblocks)
            hr_inv_map[run_id] = (hr_inv, hr_inv_sem)
        end

        # Export multi-origin MSD & collective Einstein-Helfand curves for plotting
        msd_out_rows = Vector{Vector{String}}(undef, n_lag)
        for k in 1:n_lag
            ow_m = mean(@view msd_ow_blk[k, :]); ow_s = std(@view msd_ow_blk[k, :]) / sqrt(nblocks)
            na_m = has_ions ? mean(@view msd_na_blk[k, :]) : 0.0
            na_s = has_ions ? std(@view msd_na_blk[k, :]) / sqrt(nblocks) : 0.0
            cl_m = has_ions ? mean(@view msd_cl_blk[k, :]) : 0.0
            cl_s = has_ions ? std(@view msd_cl_blk[k, :]) / sqrt(nblocks) : 0.0
            eh_m = has_ions ? mean(@view eh_blk[k, :]) : 0.0
            eh_s = has_ions ? std(@view eh_blk[k, :]) / sqrt(nblocks) : 0.0
            ne_m = has_ions ? mean(@view ne_curve_blk[k, :]) : 0.0
            ne_s = has_ions ? std(@view ne_curve_blk[k, :]) / sqrt(nblocks) : 0.0
            msd_out_rows[k] = String[
                @sprintf("%.5f", t_lag[k]),
                @sprintf("%.8e", ow_m), @sprintf("%.8e", ow_s),
                @sprintf("%.8e", na_m), @sprintf("%.8e", na_s),
                @sprintf("%.8e", cl_m), @sprintf("%.8e", cl_s),
                @sprintf("%.8e", ne_m), @sprintf("%.8e", ne_s),
                @sprintf("%.8e", eh_m), @sprintf("%.8e", eh_s),
            ]
        end
        write_csv(
            joinpath(outdir, "summary_msd_eh_$(run_id).csv"),
            ["t_ps", "msd_ow", "msd_ow_sem", "msd_na", "msd_na_sem", "msd_cl", "msd_cl_sem",
             "mq2_ne", "mq2_ne_sem", "mq2_eh", "mq2_eh_sem"],
            msd_out_rows,
        )

        # Print diffusion in 10^-9 m²/s (= 1000 * nm²/ps)
        @printf("  [MSD] D_OW (GSD/GPU) = %.3f ± %.3f / %.3f ± %.3f × 10⁻⁹ m²/s\n",
                1000 * D_ow_u, 1000 * D_ow_u_sem, 1000 * D_ow_gpu, 1000 * D_ow_gpu_sem)
        verify_consistent("Online vs Offline D_OW ($(run_id))", 1000 * D_ow_gpu, 1000 * D_ow_gpu_sem,
                          1000 * D_ow_u; ref_err=1000 * D_ow_u_sem, zmax=2.5,
                          unit="10⁻⁹ m²/s", fast_relax=true)
        if has_ions
            sig_exp = exp_nacl_conductivity_Sm(mol_st.mean)
            @printf("  [MSD] D_Na (GSD/GPU) = %.3f ± %.3f / %.3f ± %.3f × 10⁻⁹ m²/s\n",
                    1000 * D_na_u, 1000 * D_na_u_sem, 1000 * D_na_gpu, 1000 * D_na_gpu_sem)
            @printf("  [MSD] D_Cl (GSD/GPU) = %.3f ± %.3f / %.3f ± %.3f × 10⁻⁹ m²/s\n",
                    1000 * D_cl_u, 1000 * D_cl_u_sem, 1000 * D_cl_gpu, 1000 * D_cl_gpu_sem)
            @printf("  [Cond] sigma_NE = %.2f ± %.2f S/m | sigma_EH = %.2f ± %.2f S/m (exp ~%.1f S/m) | H_R⁻¹ = %.3f ± %.3f\n",
                    sig_ne, sig_ne_sem, sig_eh, sig_eh_sem, sig_exp, hr_inv, hr_inv_sem)
            report_diagnostic("NVT <T_full> ($(run_id))", T_nvt_K; unit="K",
                              note="kT_eff uses target 298.15 K")
            phys_ok &= verify_range("D_Cl > D_Na ($(run_id))", 1000 * (D_cl_u - D_na_u),
                                    1000 * hypot(D_cl_u_sem, D_na_u_sem), 0.0, 2.5;
                                    unit="10⁻⁹ m²/s", fast_relax=fast)
            if molality >= 2.5
                phys_ok &= verify_range("Haven ratio H_R⁻¹ < 1 ($(run_id))", hr_inv, hr_inv_sem,
                                        0.20, 0.98; fast_relax=fast)
            end
        end

        push!(D_ow_list, 1000.0 * D_ow_u)
        if has_ions
            push!(D_na_list, 1000.0 * D_na_u)
            push!(D_cl_list, 1000.0 * D_cl_u)
        end

        push!(transport_rows, String[
            run_id, label, @sprintf("%.4f", molality), @sprintf("%.4f", mol_st.mean),
            @sprintf("%.3f", T_nvt_K), @sprintf("%.6f", L_eq),
            @sprintf("%.5f", 1000 * D_ow_u), @sprintf("%.5f", 1000 * D_ow_u_sem),
            @sprintf("%.5f", 1000 * D_ow_gpu), @sprintf("%.5f", 1000 * D_ow_gpu_sem),
            @sprintf("%.5f", 1000 * D_na_u), @sprintf("%.5f", 1000 * D_na_u_sem),
            @sprintf("%.5f", 1000 * D_na_gpu), @sprintf("%.5f", 1000 * D_na_gpu_sem),
            @sprintf("%.5f", 1000 * D_cl_u), @sprintf("%.5f", 1000 * D_cl_u_sem),
            @sprintf("%.5f", 1000 * D_cl_gpu), @sprintf("%.5f", 1000 * D_cl_gpu_sem),
            @sprintf("%.4f", sig_ne), @sprintf("%.4f", sig_ne_sem),
            @sprintf("%.4f", sig_eh), @sprintf("%.4f", sig_eh_sem),
            @sprintf("%.4f", hr_inv), @sprintf("%.4f", hr_inv_sem),
        ])
    end

    # --- Global cross-concentration monotonicity checks ---
    println("\n==========================================================================")
    println("Global Concentration-Sweep Verification Checks")
    println("==========================================================================")

    rho_mono = all(rho_list[k + 1] > rho_list[k] for k in 1:(length(rho_list) - 1))
    @printf("  [%-9s] Monotonic density increase rho(0m < 1m < 3m < 5m): %s\n",
            rho_mono ? "PASS" : (fast ? "FAST_WARN" : "FAIL"),
            join([@sprintf("%.4f", r) for r in rho_list], " < "))
    phys_ok &= (rho_mono || fast)

    dow_mono = all(D_ow_list[k + 1] < D_ow_list[k] for k in 1:(length(D_ow_list) - 1))
    @printf("  [%-9s] Monotonic water slowing D_OW(0m > 1m > 3m > 5m): %s\n",
            dow_mono ? "PASS" : (fast ? "FAST_WARN" : "FAIL"),
            join([@sprintf("%.3f", d) for d in D_ow_list], " > "))
    phys_ok &= (dow_mono || fast)

    dna_mono = all(D_na_list[k + 1] < D_na_list[k] for k in 1:(length(D_na_list) - 1))
    @printf("  [%-9s] Monotonic Na+ slowing D_Na(1m > 3m > 5m): %s\n",
            dna_mono ? "PASS" : (fast ? "FAST_WARN" : "FAIL"),
            join([@sprintf("%.3f", d) for d in D_na_list], " > "))
    phys_ok &= (dna_mono || fast)

    dcl_mono = all(D_cl_list[k + 1] < D_cl_list[k] for k in 1:(length(D_cl_list) - 1))
    @printf("  [%-9s] Monotonic Cl- slowing D_Cl(1m > 3m > 5m): %s\n",
            dcl_mono ? "PASS" : (fast ? "FAST_WARN" : "FAIL"),
            join([@sprintf("%.3f", d) for d in D_cl_list], " > "))
    phys_ok &= (dcl_mono || fast)

    # Save master summary CSVs for plot.py and docs
    write_csv(
        joinpath(outdir, "summary_density.csv"),
        [
            "run_id", "label", "n_water", "n_pairs", "molality",
            "molarity_M", "molarity_sem",
            "T_K", "T_sem_K", "P_bar", "P_sem_bar",
            "L_nm", "L_sem_nm", "V_nm3", "V_sem_nm3",
            "rho_gcm3", "rho_sem_gcm3", "rho_exp_gcm3", "rho_rel_err_pct",
            "V_phi_cm3_mol", "V_phi_sem_cm3_mol", "V_phi_exp_cm3_mol", "V_phi_rel_err_pct",
        ],
        density_rows,
    )
    write_csv(
        joinpath(outdir, "summary_structure.csv"),
        [
            "run_id", "label", "molality",
            "r_oo_pk", "r_oo_sem", "g_oo_pk", "r_oo_min", "cn_oo", "cn_oo_sem",
            "r_nao_pk", "r_nao_sem", "g_nao_pk", "r_nao_min", "cn_nao", "cn_nao_sem",
            "r_clo_pk", "r_clo_sem", "g_clo_pk", "r_clo_min", "cn_clo", "cn_clo_sem",
            "r_nacl_pk", "g_nacl_pk", "r_nacl_min", "cn_nacl", "cn_nacl_sem",
        ],
        structure_rows,
    )
    write_csv(
        joinpath(outdir, "summary_transport.csv"),
        [
            "run_id", "label", "molality", "molarity_M", "T_nvt_K", "L_eq_nm",
            "D_ow_gsd", "D_ow_gsd_sem", "D_ow_gpu", "D_ow_gpu_sem",
            "D_na_gsd", "D_na_gsd_sem", "D_na_gpu", "D_na_gpu_sem",
            "D_cl_gsd", "D_cl_gsd_sem", "D_cl_gpu", "D_cl_gpu_sem",
            "sigma_ne_Sm", "sigma_ne_sem", "sigma_eh_Sm", "sigma_eh_sem",
            "hr_inv", "hr_inv_sem",
        ],
        transport_rows,
    )

    println("\n==========================================================================")
    @printf("  Software/API checks : %s\n", checks_ok ? "PASS" : "FAIL")
    @printf("  Physical validation : %s\n", phys_ok ? "PASS" : "FAIL")
    if checks_ok && phys_ok
        println("OVERALL T07 VALIDATION: PASS")
    else
        println("OVERALL T07 VALIDATION: FAIL")
        exit(1)
    end
    println("==========================================================================")
end

main()
