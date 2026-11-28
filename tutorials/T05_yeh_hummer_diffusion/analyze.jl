# Tutorial T05: Quantitative Yeh-Hummer Finite-Size Scaling & Offline GSD Analysis
# ================================================================================
# Verifies GPU simulation output against primary literature benchmarks:
#   - Yeh & Hummer (2004), J. Phys. Chem. B 108, 15873-15879:
#       D_PBC(L) = D_0 - (xi * k_B * T) / (6 * pi * eta * L), xi = 2.837297
#       (TIP3P: D_0 = 6.05 x 10^-5 cm^2/s, eta_PBC = 0.31 ± 0.01 mPa*s; no SPC/E reported)
#   - Gonzalez & Abascal (2010), J. Chem. Phys. 132, 096101:
#       Green-Kubo viscosities at 298 K: SPC/E 0.729 mPa*s, TIP3P 0.321 mPa*s
#   - Tazi et al. (2012), J. Phys.: Condens. Matter 24, 284117:
#       SPC/E 1/L extrapolation: D_0 = 2.97 ± 0.05 x 10^-5 cm^2/s at 300 K (0.998 g/cm^3),
#       scaling to ~2.80 x 10^-5 cm^2/s at 298 K
#
# Separates software/API checks (`verify_check`) and non-gated diagnostics
# (`report_diagnostic`) from physical validation (`verify_range`, `verify_consistent`).
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T05_yeh_hummer_diffusion/analyze.jl
#   julia --project tutorials/T05_yeh_hummer_diffusion/analyze.jl

using ParticleDynamics: read_gsd_frame!
using Statistics
using Printf

include(joinpath(@__DIR__, "..", "_common.jl"))

# ------------------------------------------------------------------
# Constants & primary literature benchmarks at T = 298 K
# ------------------------------------------------------------------
const YEH_HUMMER_XI = 2.837297            # cubic periodic lattice Ewald constant
const KB_SI         = 1.380649e-23        # J / K (exact SI)
const M_O           = 15.9994
const M_H           = 1.008
const M_WATER       = M_O + 2.0 * M_H
const NM2_PER_PS_TO_1E5_CM2_S = 1000.0    # 1 nm^2/ps = 10^-2 cm^2/s = 1000 * 10^-5 cm^2/s

const TRANSPORT_LIT = Dict(
    "spce" => (
        name        = "SPC/E",
        D0_lit      = 2.80,   # x 10^-5 cm^2/s at 298 K (scaled from Tazi et al. 2012: 2.97±0.05 at 300 K)
        D0_lit_err  = 0.05,
        D0_ref_src  = "Tazi et al. (2012, 298 K scaled)",
        D0_lo       = 2.60,
        D0_hi       = 3.00,
        eta_lit     = 0.729,  # mPa*s (Gonzalez & Abascal 2010, Green-Kubo at 298 K)
        eta_lit_err = 0.000,
        eta_ref_src = "Gonzalez & Abascal (2010)",
        eta_lo      = 0.60,
        eta_hi      = 0.85,
    ),
    "tip3p" => (
        name        = "TIP3P",
        D0_lit      = 6.05,   # x 10^-5 cm^2/s (Yeh & Hummer 2004, 298 K, 0.986 g/cm^3)
        D0_lit_err  = 0.00,
        D0_ref_src  = "Yeh & Hummer (2004)",
        D0_lo       = 5.70,
        D0_hi       = 6.30,
        eta_lit     = 0.310,  # mPa*s (Yeh & Hummer 2004: 0.31 ± 0.01; Gonzalez & Abascal 2010 GK: 0.321)
        eta_lit_err = 0.010,
        eta_gk_lit  = 0.321,
        eta_ref_src = "Yeh & Hummer (2004)",
        eta_lo      = 0.27,
        eta_hi      = 0.36,
    ),
)

# ------------------------------------------------------------------
# Regression helpers (OLS & inverse-variance Weighted Least Squares)
# ------------------------------------------------------------------

"""Ordinary least-squares fit `y = slope * x + intercept` over indices `idx`."""
function linear_fit(x::AbstractVector{Float64}, y::AbstractVector{Float64}, idx=eachindex(x))
    xs = @view x[idx]
    ys = @view y[idx]
    xm = mean(xs)
    ym = mean(ys)
    sxx = sum((xs[k] - xm)^2 for k in eachindex(xs))
    sxy = sum((xs[k] - xm) * (ys[k] - ym) for k in eachindex(xs))
    slope = sxy / sxx
    intercept = ym - slope * xm
    ss_res = sum((ys[k] - (slope * xs[k] + intercept))^2 for k in eachindex(xs))
    ss_tot = sum((ys[k] - ym)^2 for k in eachindex(ys))
    r2 = ss_tot > 0 ? 1.0 - ss_res / ss_tot : 1.0
    return (; slope, intercept, r2)
end

"""
    wls_linear_fit(x, y, sigma) -> (; intercept, intercept_se, slope, slope_se, r2_ols, chi2_red)

Weighted least-squares fit of `y = intercept + slope * x` with weights `w_i = 1 / sigma_i^2`,
returning analytical propagated standard errors on `intercept` and `slope`.
"""
function wls_linear_fit(x::Vector{Float64}, y::Vector{Float64}, sigma::Vector{Float64})
    n = length(x)
    @assert n >= 2
    w = [s > 0.0 ? 1.0 / (s * s) : 1.0 for s in sigma]
    S   = sum(w)
    Sx  = sum(w[i] * x[i] for i in 1:n)
    Sy  = sum(w[i] * y[i] for i in 1:n)
    Sxx = sum(w[i] * x[i]^2 for i in 1:n)
    Sxy = sum(w[i] * x[i] * y[i] for i in 1:n)
    Delta = S * Sxx - Sx^2
    intercept = (Sxx * Sy - Sx * Sxy) / Delta
    slope     = (S * Sxy - Sx * Sy) / Delta
    var_a = Sxx / Delta
    var_b = S / Delta
    chi2 = sum(w[i] * (y[i] - (intercept + slope * x[i]))^2 for i in 1:n)
    dof = max(1, n - 2)
    chi2_red = chi2 / dof
    # Guard against underestimating SE when chi2_red > 1 (Birge factor)
    birge = n > 2 ? max(1.0, sqrt(chi2_red)) : 1.0
    ols = linear_fit(x, y)
    return (
        intercept     = intercept,
        intercept_se  = sqrt(var_a) * birge,
        slope         = slope,
        slope_se      = sqrt(var_b) * birge,
        r2_ols        = ols.r2,
        chi2_red      = chi2_red,
        ols_intercept = ols.intercept,
        ols_slope     = ols.slope,
    )
end

# ------------------------------------------------------------------
# Offline GSD unwrapped trajectory verification via `read_gsd_frame!`
# ------------------------------------------------------------------

"""
    analyze_gsd_unwrapped(gsd_path, online_msd)

Read every frame of `gsd_path` using `ParticleDynamics.read_gsd_frame!`, and compute:
  1. Oxygen-site unwrapped MSD (cross-checked frame-by-frame against online `MSDObservable`).
  2. Exact mass-weighted water molecular center-of-mass (COM) unwrapped MSD.
  3. Wrapped oxygen MSD (to contrast periodic boundary jumps/saturation vs unwrapped diffusion).
  4. Global system COM drift `|Delta R_COM(t)|` and unwrapped intramolecular O-H integrity.
"""
function analyze_gsd_unwrapped(gsd_path::String, online_msd::Vector{Float64})
    nframes = length(online_msd)
    f1 = read_gsd_frame!(gsd_path; frame=1)
    @assert haskey(f1.particle_properties, :position_unwrapped) "GSD missing particles/position_unwrapped"
    p0_u = Float64.(f1.particle_properties[:position_unwrapped])
    p0_w = hcat(Float64.(f1.rx), Float64.(f1.ry), Float64.(f1.rz))
    N = size(p0_u, 1)
    @assert N % 3 == 0
    nmol = N ÷ 3
    o_idx = collect(1:3:N)

    wO = M_O / M_WATER
    wH = M_H / M_WATER
    com0 = zeros(Float64, nmol, 3)
    @inbounds for m in 1:nmol
        o = 3 * m - 2
        for d in 1:3
            com0[m, d] = wO * p0_u[o, d] + wH * (p0_u[o + 1, d] + p0_u[o + 2, d])
        end
    end
    sys_com0 = vec(mean(com0; dims=1))

    msd_off_O    = zeros(Float64, nframes)
    msd_off_com  = zeros(Float64, nframes)
    msd_wrapped  = zeros(Float64, nframes)
    sys_com_disp = zeros(Float64, nframes)
    max_unwrap_bond_dev = 0.0
    oh_ref = sqrt(sum((p0_u[2, d] - p0_u[1, d])^2 for d in 1:3))

    for fi in 1:nframes
        fk = fi == 1 ? f1 : read_gsd_frame!(gsd_path; frame=fi)
        pu = Float64.(fk.particle_properties[:position_unwrapped])
        pw = hcat(Float64.(fk.rx), Float64.(fk.ry), Float64.(fk.rz))

        s_u = 0.0
        s_w = 0.0
        @inbounds for idx in o_idx
            dxu = pu[idx, 1] - p0_u[idx, 1]
            dyu = pu[idx, 2] - p0_u[idx, 2]
            dzu = pu[idx, 3] - p0_u[idx, 3]
            s_u += dxu * dxu + dyu * dyu + dzu * dzu

            dxw = pw[idx, 1] - p0_w[idx, 1]
            dyw = pw[idx, 2] - p0_w[idx, 2]
            dzw = pw[idx, 3] - p0_w[idx, 3]
            s_w += dxw * dxw + dyw * dyw + dzw * dzw
        end
        msd_off_O[fi]   = s_u / nmol
        msd_wrapped[fi] = s_w / nmol

        s_c = 0.0
        scx = 0.0; scy = 0.0; scz = 0.0
        @inbounds for m in 1:nmol
            o = 3 * m - 2
            cx = wO * pu[o, 1] + wH * (pu[o + 1, 1] + pu[o + 2, 1])
            cy = wO * pu[o, 2] + wH * (pu[o + 1, 2] + pu[o + 2, 2])
            cz = wO * pu[o, 3] + wH * (pu[o + 1, 3] + pu[o + 2, 3])
            dx = cx - com0[m, 1]; dy = cy - com0[m, 2]; dz = cz - com0[m, 3]
            s_c += dx * dx + dy * dy + dz * dz
            scx += cx; scy += cy; scz += cz

            # Check unwrapped O-H length (Float32 step accumulation gives ~1e-5 nm over 20k steps,
            # whereas a periodic box tear would jump by L ~ 2.0-5.0 nm).
            d1 = sqrt((pu[o + 1, 1] - pu[o, 1])^2 + (pu[o + 1, 2] - pu[o, 2])^2 + (pu[o + 1, 3] - pu[o, 3])^2)
            d2 = sqrt((pu[o + 2, 1] - pu[o, 1])^2 + (pu[o + 2, 2] - pu[o, 2])^2 + (pu[o + 2, 3] - pu[o, 3])^2)
            max_unwrap_bond_dev = max(max_unwrap_bond_dev, abs(d1 - oh_ref), abs(d2 - oh_ref))
        end
        msd_off_com[fi] = s_c / nmol
        sys_com_disp[fi] = sqrt((scx / nmol - sys_com0[1])^2 +
                                (scy / nmol - sys_com0[2])^2 +
                                (scz / nmol - sys_com0[3])^2)
    end

    return (;
        nframes,
        msd_off_O,
        msd_off_com,
        msd_wrapped,
        sys_com_disp,
        max_online_offline_diff = maximum(abs.(msd_off_O .- online_msd)),
        max_O_vs_com_diff       = maximum(abs.(msd_off_O .- msd_off_com)),
        max_unwrap_bond_dev,
        max_sys_com_drift       = maximum(sys_com_disp),
    )
end

# ------------------------------------------------------------------
# Main verification pipeline
# ------------------------------------------------------------------

function main()
    fast = tutorial_fast()
    outdir = tutorial_out_dir(@__DIR__)

    println("==========================================================================")
    println("Tutorial T05 Analysis: Yeh & Hummer (2004) Hydrodynamic Finite-Size Scaling")
    println("  Mode: ", fast ? "TUTORIAL_FAST (relaxed statistical tolerances)" : "PRODUCTION (strict validation)")
    println("==========================================================================")

    man = read_csv_columns(joinpath(outdir, "diffusion_manifest.csv"))
    n_runs = length(man["run_id"])
    has_com_col = haskey(man, "max_com_drift_nm")

    checks_ok = true
    phys_ok   = true
    box_summary_rows = Vector{Vector{String}}()
    gsd_summary_rows = Vector{Vector{String}}()
    run_results = Dict{String,NamedTuple}()

    println("\n--- Part A: Per-Box Self-Diffusion D_PBC(L), Software Checks & Diagnostics ---")
    for idx in 1:n_runs
        run_id         = man["run_id"][idx]
        model_id       = man["model_id"][idx]
        model_name     = man["model_name"][idx]
        ensemble       = man["ensemble"][idx]
        N_mol          = parse(Int, man["N_mol"][idx])
        N_atoms        = parse(Int, man["N_atoms"][idx])
        rho_gcm3       = parse(Float64, man["rho_gcm3"][idx])
        L_nm           = parse(Float64, man["L_nm"][idx])
        inv_L_nm       = parse(Float64, man["inv_L_nm"][idx])
        n_blocks       = parse(Int, man["n_blocks"][idx])
        total_ns       = parse(Float64, man["total_prod_ns"][idx])
        T_target_K     = parse(Float64, man["T_target_K"][idx])
        T_full_eq_K    = parse(Float64, man["T_full_eq_K"][idx])
        T_mean_K       = parse(Float64, man["T_mean_K"][idx])
        T_sem_K        = parse(Float64, man["T_sem_K"][idx])
        rel_dE_rms     = parse(Float64, man["rel_dE_rms"][idx])
        max_dE_drift   = parse(Float64, man["max_dE_drift"][idx])
        max_com_drift  = has_com_col ? parse(Float64, man["max_com_drift_nm"][idx]) : NaN
        max_dOH        = parse(Float64, man["max_dOH_nm"][idx])
        max_dHH        = parse(Float64, man["max_dHH_nm"][idx])
        n_nan          = parse(Int, man["n_nan"][idx])
        ns_per_day     = parse(Float64, man["ns_per_day"][idx])
        msd_file       = man["msd_file"][idx]
        gsd_file       = strip(man["gsd_file"][idx])
        gsd_online_csv = strip(man["gsd_online_csv"][idx])

        msd_cols = read_csv_columns(joinpath(outdir, msd_file))
        t_ps     = col_f64(msd_cols, "elapsed_time_ps")
        msd_mean = col_f64(msd_cols, "msd_mean_nm2")
        msd_sem  = col_f64(msd_cols, "msd_sem_nm2")

        # Diffusive linear fit window on multi-origin sliding-window MSD:
        # production: lag in [3.0, 8.0] ps (past the ~1.5 ps water cage/VACF relaxation,
        # <0.4% invariant vs [5, 15] ps while limiting Qian-Sheetz-Elson finite-block slope variance);
        # smoke: lag in [2.0, 5.5] ps.
        t_max = t_ps[end]
        fit_lo = fast ? max(1.5, 0.30 * t_max) : 3.0
        fit_hi = fast ? 0.90 * t_max : 8.0
        fit_idx = findall(t -> fit_lo <= t <= fit_hi, t_ps)
        @assert length(fit_idx) >= 5 "Too few points in MSD fit window [$fit_lo, $fit_hi]"

        # Independent block slopes -> block mean & SEM
        D_blks_1e5 = Float64[]
        for b in 1:n_blocks
            yb = col_f64(msd_cols, "blk_$(b)")
            fb = linear_fit(t_ps, yb, fit_idx)
            push!(D_blks_1e5, (fb.slope / 6.0) * NM2_PER_PS_TO_1E5_CM2_S)
        end
        D_mean = mean(D_blks_1e5)
        D_sem  = n_blocks > 1 ? std(D_blks_1e5) / sqrt(n_blocks) : 0.0
        mean_fit = linear_fit(t_ps, msd_mean, fit_idx)
        msd_fit_curve = mean_fit.slope .* t_ps .+ mean_fit.intercept

        # Export per-box MSD summary curve for plot.py
        write_csv(
            joinpath(outdir, "summary_msd_$(run_id).csv"),
            ["elapsed_time_ps", "msd_mean_nm2", "msd_sem_nm2", "msd_fit_nm2"],
            [[@sprintf("%.4f", t_ps[k]), @sprintf("%.10e", msd_mean[k]),
              @sprintf("%.10e", msd_sem[k]), @sprintf("%.10e", msd_fit_curve[k])] for k in eachindex(t_ps)],
        )

        # Software/constraint health checks (separated from physics validation)
        checks_ok &= verify_check("SETTLE & finiteness ($(run_id))",
                                  (n_nan == 0) && (max_dOH < 1.0e-6) && (max_dHH < 1.0e-6),
                                  @sprintf("max|dOH|=%.2e nm, max|dHH|=%.2e nm, NaN=%d", max_dOH, max_dHH, n_nan))
        report_diagnostic("<T_full> ($(run_id))", T_mean_K, T_sem_K; unit="K",
                          note=@sprintf("eq=%.2f K, target T_conf=%.1f K", T_full_eq_K, T_target_K))
        if isfinite(max_com_drift)
            report_diagnostic("Max block COM drift ($(run_id))", max_com_drift; unit="nm",
                              note="subtracted frame-wise before MSD")
        end

        @printf("  %-18s N=%4d L=%.4f nm (1/L=%.4f) | D_PBC = %.4f ± %.4f (1e-5 cm^2/s, R^2=%.6f) | %.0f ns/day\n",
                run_id, N_mol, L_nm, inv_L_nm, D_mean, D_sem, mean_fit.r2, ns_per_day)

        # Offline GSD verification via `read_gsd_frame!` (software/API parity check)
        gsd_diff = NaN
        gsd_com_diff = NaN
        gsd_bond_dev = NaN
        if !isempty(gsd_file) && !isempty(gsd_online_csv)
            gsd_path = joinpath(outdir, gsd_file)
            @assert isfile(gsd_path) "Missing GSD trajectory file: $gsd_path"
            on_cols = read_csv_columns(joinpath(outdir, gsd_online_csv))
            tg_ps = col_f64(on_cols, "elapsed_time_ps")
            online_msd = col_f64(on_cols, "msd_online_O_nm2")
            g = analyze_gsd_unwrapped(gsd_path, online_msd)
            gsd_diff     = g.max_online_offline_diff
            gsd_com_diff = g.max_O_vs_com_diff
            gsd_bond_dev = g.max_unwrap_bond_dev

            @printf("    [GSD read_gsd_frame!] %d frames | max|MSD_off - MSD_on| = %.3e nm^2 | max|O - COM| = %.3e nm^2 | unwrap bond dev = %.2e nm | COM drift = %.2e nm\n",
                    g.nframes, gsd_diff, gsd_com_diff, gsd_bond_dev, g.max_sys_com_drift)

            checks_ok &= verify_check("GSD offline vs online MSD ($(run_id))", gsd_diff < 1.0e-6,
                                      @sprintf("max|diff| = %.3e nm^2 (< 1e-6)", gsd_diff))
            checks_ok &= verify_check("Unwrapped O-H intact ($(run_id))", gsd_bond_dev < 1.0e-3,
                                      @sprintf("max|dOH| = %.2e nm (< 1e-3)", gsd_bond_dev))
            report_diagnostic("GSD 20-ps system COM drift ($(run_id))", g.max_sys_com_drift; unit="nm")

            write_csv(
                joinpath(outdir, "summary_gsd_parity_$(run_id).csv"),
                ["elapsed_time_ps", "msd_online_O_nm2", "msd_offline_O_nm2", "msd_offline_com_nm2", "msd_wrapped_O_nm2", "sys_com_drift_nm"],
                [[@sprintf("%.4f", tg_ps[k]), @sprintf("%.10e", online_msd[k]),
                  @sprintf("%.10e", g.msd_off_O[k]), @sprintf("%.10e", g.msd_off_com[k]),
                  @sprintf("%.10e", g.msd_wrapped[k]), @sprintf("%.6e", g.sys_com_disp[k])] for k in eachindex(tg_ps)],
            )

            push!(gsd_summary_rows, String[
                run_id, model_id, string(N_mol), @sprintf("%.6f", L_nm), string(g.nframes),
                @sprintf("%.4e", gsd_diff), @sprintf("%.4e", gsd_com_diff),
                @sprintf("%.4e", gsd_bond_dev), @sprintf("%.4e", g.max_sys_com_drift),
                @sprintf("%.6e", g.msd_off_O[end]), @sprintf("%.6e", g.msd_wrapped[end]),
            ])
        end

        res = (;
            run_id, model_id, model_name, ensemble, N_mol, N_atoms, rho_gcm3,
            L_nm, inv_L_nm, n_blocks, total_ns, T_target_K, T_full_eq_K, T_mean_K, T_sem_K,
            rel_dE_rms, max_dE_drift, max_com_drift, max_dOH, max_dHH, n_nan, ns_per_day,
            D_mean, D_sem, msd_r2=mean_fit.r2, fit_lo, fit_hi,
        )
        run_results[run_id] = res

        push!(box_summary_rows, String[
            run_id, model_id, model_name, ensemble,
            string(N_mol), string(N_atoms), @sprintf("%.4f", rho_gcm3),
            @sprintf("%.6f", L_nm), @sprintf("%.6f", inv_L_nm),
            string(n_blocks), @sprintf("%.4f", total_ns),
            @sprintf("%.4f", T_target_K), @sprintf("%.4f", T_full_eq_K),
            @sprintf("%.4f", T_mean_K), @sprintf("%.4f", T_sem_K),
            @sprintf("%.4e", rel_dE_rms), @sprintf("%.4e", max_dE_drift),
            isnan(max_com_drift) ? "" : @sprintf("%.4e", max_com_drift),
            @sprintf("%.4e", max_dOH), @sprintf("%.4e", max_dHH), string(n_nan),
            @sprintf("%.6f", D_mean), @sprintf("%.6f", D_sem), @sprintf("%.6f", mean_fit.r2),
            @sprintf("%.2f", fit_lo), @sprintf("%.2f", fit_hi),
            @sprintf("%.1f", ns_per_day),
            isnan(gsd_diff) ? "" : @sprintf("%.4e", gsd_diff),
        ])
    end

    write_csv(
        joinpath(outdir, "summary_boxes.csv"),
        [
            "run_id", "model_id", "model_name", "ensemble",
            "N_mol", "N_atoms", "rho_gcm3", "L_nm", "inv_L_nm",
            "n_blocks", "total_prod_ns", "T_target_K", "T_full_eq_K", "T_mean_K", "T_sem_K",
            "rel_dE_rms", "max_dE_drift", "max_com_drift_nm", "max_dOH_nm", "max_dHH_nm", "n_nan",
            "D_pbc_1e5", "D_pbc_sem_1e5", "msd_r2", "fit_lo_ps", "fit_hi_ps",
            "ns_per_day", "gsd_max_diff_nm2",
        ],
        box_summary_rows,
    )
    if !isempty(gsd_summary_rows)
        write_csv(
            joinpath(outdir, "summary_gsd_parity.csv"),
            [
                "run_id", "model_id", "N_mol", "L_nm", "nframes",
                "max_online_offline_nm2", "max_O_vs_com_nm2",
                "max_unwrap_bond_dev_nm", "max_sys_com_drift_nm",
                "final_unwrapped_msd_nm2", "final_wrapped_msd_nm2",
            ],
            gsd_summary_rows,
        )
    end

    # --- Part B: Yeh-Hummer 1/L Scaling Fits -> D_0 & Shear Viscosity eta ---
    println("\n--- Part B: Physical Validation — 1/L Scaling Fits (D_0 and Shear Viscosity eta) ---")
    yh_rows = Vector{Vector{String}}()
    corrected_rows = Vector{Vector{String}}()

    primary_ens = count(r -> r.ensemble == "nve", values(run_results)) >= 3 ? "nve" : "csvr_weak"
    present_models = unique([r.model_id for r in values(run_results) if r.ensemble == primary_ens])
    sort!(present_models)

    for mid in present_models
        pts = sort([r for r in values(run_results) if r.model_id == mid && r.ensemble == primary_ens];
                   by=r -> r.inv_L_nm)
        @assert length(pts) >= 3 "Need at least 3 box sizes for Yeh-Hummer fit of $mid"
        x   = [p.inv_L_nm for p in pts]
        y   = [p.D_mean   for p in pts]
        sig = [p.D_sem    for p in pts]
        # Thermodynamic state temperature T = 298.0 K (half-step CSVR equilibrium state)
        T_state = mean(p.T_target_K for p in pts)
        T_full_vals = [p.T_mean_K for p in pts]
        T_full_avg = mean(T_full_vals)
        T_full_span = maximum(T_full_vals) - minimum(T_full_vals)

        fit = wls_linear_fit(x, y, sig)
        D0      = fit.intercept
        D0_se   = fit.intercept_se
        m_neg   = -fit.slope
        m_se    = fit.slope_se
        eta_mPas = m_neg > 0.0 ? (1.0e3 * YEH_HUMMER_XI * KB_SI * T_state) / (6.0 * pi * (m_neg * 1.0e-18)) : NaN
        eta_se   = (isfinite(eta_mPas) && m_neg > 0.0) ? eta_mPas * (m_se / m_neg) : NaN
        R_H_nm   = (isfinite(eta_mPas) && D0 > 0.0) ?
                   1.0e9 * (KB_SI * T_state) / (6.0 * pi * (eta_mPas * 1.0e-3) * (D0 * 1.0e-9)) : NaN

        lit = TRANSPORT_LIT[mid]
        @printf("\n  Model: %s (T_state = %.1f K, <T_full> = %.2f K, span = %.2f K, %d boxes, 1/L in [%.3f, %.3f] nm^-1)\n",
                lit.name, T_state, T_full_avg, T_full_span, length(pts), minimum(x), maximum(x))
        @printf("    WLS Fit   : D_0 = %.4f ± %.4f (1e-5 cm^2/s)   [%s: %.2f ± %.2f]\n",
                D0, D0_se, lit.D0_ref_src, lit.D0_lit, lit.D0_lit_err)
        @printf("    Slope (-m): %.4f ± %.4f (1e-5 cm^2/s * nm)  [R^2 (OLS) = %.5f, chi2_red = %.2f]\n",
                m_neg, m_se, fit.r2_ols, fit.chi2_red)
        @printf("    Viscosity : eta = %.4f ± %.4f mPa*s (rel SE %.1f%%)  [%s: %.3f ± %.3f mPa*s]\n",
                eta_mPas, eta_se, 100.0 * eta_se / max(eta_mPas, 1e-12), lit.eta_ref_src, lit.eta_lit, lit.eta_lit_err)
        report_diagnostic("Hydrodynamic radius R_H ($(mid))", R_H_nm; unit="nm", note="Stokes-Einstein")
        report_diagnostic("Box-to-box <T_full> span ($(mid))", T_full_span; unit="K")

        ok_r2  = verify_range("1/L linear R^2 ($(mid))", fit.r2_ols, 0.0, 0.98, 1.0001; fast_relax=fast)
        ok_D0  = verify_consistent("D_0 vs $(lit.D0_ref_src) ($(mid))", D0, D0_se, lit.D0_lit;
                                   ref_err=lit.D0_lit_err, zmax=2.5, unit="1e-5 cm^2/s", fast_relax=fast)
        ok_eta = verify_consistent("eta vs $(lit.eta_ref_src) ($(mid))", eta_mPas, eta_se, lit.eta_lit;
                                   ref_err=lit.eta_lit_err, zmax=2.5, unit="mPa*s", fast_relax=fast)
        if haskey(lit, :eta_gk_lit)
            verify_consistent("eta vs Gonzalez-Abascal 2010 ($(mid))", eta_mPas, eta_se, lit.eta_gk_lit;
                              ref_err=0.0, zmax=2.5, unit="mPa*s", fast_relax=true)
        end
        phys_ok &= (ok_r2 && ok_D0 && ok_eta)

        for p in pts
            dD_yh = m_neg * p.inv_L_nm
            D_corr = p.D_mean + dD_yh
            D_corr_se = hypot(p.D_sem, m_se * p.inv_L_nm)
            artifact_pct = 100.0 * dD_yh / D0
            push!(corrected_rows, String[
                mid, lit.name, string(p.N_mol),
                @sprintf("%.6f", p.L_nm), @sprintf("%.6f", p.inv_L_nm),
                @sprintf("%.6f", p.D_mean), @sprintf("%.6f", p.D_sem),
                @sprintf("%.6f", dD_yh), @sprintf("%.6f", D_corr), @sprintf("%.6f", D_corr_se),
                @sprintf("%.2f", artifact_pct),
            ])
        end

        push!(yh_rows, String[
            mid, lit.name, string(length(pts)), @sprintf("%.3f", T_state), @sprintf("%.3f", T_full_avg),
            @sprintf("%.6f", D0), @sprintf("%.6f", D0_se), @sprintf("%.4f", lit.D0_lit),
            @sprintf("%.6f", m_neg), @sprintf("%.6f", m_se),
            @sprintf("%.6f", fit.r2_ols), @sprintf("%.4f", fit.chi2_red),
            @sprintf("%.6f", eta_mPas), @sprintf("%.6f", eta_se),
            @sprintf("%.4f", haskey(lit, :eta_gk_lit) ? lit.eta_gk_lit : lit.eta_lit),
            @sprintf("%.5f", R_H_nm),
            @sprintf("%.6f", fit.ols_intercept), @sprintf("%.6f", -fit.ols_slope),
        ])
    end

    write_csv(
        joinpath(outdir, "summary_yeh_hummer.csv"),
        [
            "model_id", "model_name", "n_boxes", "T_state_K", "T_full_avg_K",
            "D0_1e5", "D0_se_1e5", "D0_lit_1e5",
            "slope_neg_1e5_nm", "slope_se_1e5_nm",
            "r2_ols", "chi2_red",
            "eta_mPas", "eta_se_mPas", "eta_lit_mPas",
            "R_H_nm", "ols_D0_1e5", "ols_slope_neg_1e5_nm",
        ],
        yh_rows,
    )
    write_csv(
        joinpath(outdir, "summary_finite_size_collapse.csv"),
        [
            "model_id", "model_name", "N_mol", "L_nm", "inv_L_nm",
            "D_pbc_1e5", "D_pbc_sem_1e5", "dD_yh_1e5", "D_corr_1e5", "D_corr_se_1e5", "artifact_pct",
        ],
        corrected_rows,
    )

    # --- Part C: Weak CSVR (tau = 2.0 ps) vs Pure NVE Hydrodynamic Parity ---
    if haskey(run_results, "spce_N512_csvr_weak") && haskey(run_results, "spce_N512_nve")
        println("\n--- Part C: Weak CSVR (tau = 2.0 ps) vs Pure NVE Parity (SPC/E, N = 512) ---")
        r_nve  = run_results["spce_N512_nve"]
        r_csvr = run_results["spce_N512_csvr_weak"]
        dT = r_csvr.T_mean_K - r_nve.T_mean_K
        dT_se = hypot(r_csvr.T_sem_K, r_nve.T_sem_K)
        @printf("  NVE       : D_PBC(512) = %.4f ± %.4f (1e-5 cm^2/s) at <T_full> = %.2f ± %.2f K\n",
                r_nve.D_mean, r_nve.D_sem, r_nve.T_mean_K, r_nve.T_sem_K)
        @printf("  Weak CSVR : D_PBC(512) = %.4f ± %.4f (1e-5 cm^2/s) at <T_full> = %.2f ± %.2f K\n",
                r_csvr.D_mean, r_csvr.D_sem, r_csvr.T_mean_K, r_csvr.T_sem_K)
        report_diagnostic("Weak CSVR - NVE <T_full> offset", dT, dT_se; unit="K")
        ok_csvr = verify_consistent("Weak CSVR vs NVE D_PBC(512)", r_csvr.D_mean, r_csvr.D_sem, r_nve.D_mean;
                                    ref_err=r_nve.D_sem, zmax=2.5, unit="1e-5 cm^2/s", fast_relax=fast)
        phys_ok &= ok_csvr
    end

    println("\n==========================================================================")
    @printf("  Software/API checks : %s\n", checks_ok ? "PASS" : "FAIL")
    @printf("  Physical validation : %s\n", phys_ok ? "PASS" : "FAIL")
    if checks_ok && phys_ok
        println("OVERALL T05 VALIDATION: PASS")
    else
        println("OVERALL T05 VALIDATION: FAIL")
        exit(1)
    end
    println("==========================================================================")
end

main()
