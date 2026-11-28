#!/usr/bin/env julia
# ==============================================================================
# Tutorial T09 Analysis & Quantitative Benchmark Verification
# ==============================================================================
# Pure-Julia stdlib analysis separating software/identity regression checks from
# physical validation and non-gated diagnostics:
#   Software / API / Identity checks:
#     1. Zero host callbacks/step for GPU-capturable `:additive` Steele 9–3 wall
#     2. FIRE minimization convergence & zero displacement of FreezeGroup walls
#     3. Clausius mechanical–virial normal pressure identity (P_zz^wall == P_zz^vir)
#   Physical validation:
#     4. Canonical thermostat temperature control (including FreezeGroup DOF exclusion)
#     5. Oscillatory density layering rho(z) (Snook & Henderson 1978; Magda et al. 1985)
#     6. Oscillatory solvation pressure swings and period ~0.9–1.0 sigma
#     7. Widom chemical-potential check mu(H) vs mu_bulk across smooth slits
#     8. Anisotropic transport: D_parallel confinement suppression & narrow-pore
#        transverse <dz^2> saturation against empirical 2*Var(z) from rho(z)
#   Diagnostics (non-gated):
#     - Wide-pore P_zz(8.0 sigma) vs P_bulk loading check
#     - Smooth 9–3 vs atomistic FCC(100) wall comparison (composite wall-model difference)
#     - Transverse MSD convergence ratio <dz^2> / (2*Var(z)) across all widths
# ==============================================================================

include(joinpath(@__DIR__, "..", "_common.jl"))

function read_metadata(path::AbstractString)
    cols = read_csv_columns(path)
    return Dict(k => v for (k, v) in zip(cols["key"], cols["value"]))
end

function main()
    out_dir = tutorial_out_dir(@__DIR__)
    meta = read_metadata(joinpath(out_dir, "metadata.csv"))
    fast = tutorial_fast() || (get(meta, "fast_mode", "0") == "1")

    sum_cols = read_csv_columns(joinpath(out_dir, "summary_sweep.csv"))
    ts_cols = read_csv_columns(joinpath(out_dir, "pressure_timeseries.csv"))
    dens_cols = read_csv_columns(joinpath(out_dir, "density_profiles.csv"))

    T_target = parse(Float64, meta["T_star"])
    P_bulk = parse(Float64, meta["bulk_P_mean"])
    P_bulk_sem = parse(Float64, meta["bulk_P_sem"])
    mu_bulk = parse(Float64, meta["bulk_mu_mean"])
    mu_bulk_sem = parse(Float64, meta["bulk_mu_sem"])
    D_bulk = parse(Float64, meta["bulk_D_mean"])
    D_bulk_sem = parse(Float64, meta["bulk_D_sem"])

    kinds = sum_cols["kind"]
    Hs = col_f64(sum_cols, "H")
    N_fls = parse.(Int, sum_cols["N_fluid"])
    N_ws = parse.(Int, sum_cols["N_wall"])
    rho_effs = col_f64(sum_cols, "rho_eff")
    T_means = col_f64(sum_cols, "T_mean")
    T_sems = col_f64(sum_cols, "T_sem")
    Pw_means = col_f64(sum_cols, "Pzz_wall_mean")
    Pw_sems = col_f64(sum_cols, "Pzz_wall_sem")
    Pv_means = col_f64(sum_cols, "Pzz_vir_mean")
    Pv_sems = col_f64(sum_cols, "Pzz_vir_sem")
    mu_means = col_f64(sum_cols, "mu_mean")
    mu_sems = col_f64(sum_cols, "mu_sem")
    D_means = col_f64(sum_cols, "D_par_mean")
    D_sems = col_f64(sum_cols, "D_par_sem")
    msdz_plats = col_f64(sum_cols, "msd_z_plateau")
    msdz_2vars = col_f64(sum_cols, "msd_z_static_2var")
    rmax_ratios = col_f64(sum_cols, "rho_max_ratio")
    n_layers = parse.(Int, sum_cols["n_layers"])
    dz_layers = col_f64(sum_cols, "layer_spacing")
    fire_convs = parse.(Int, sum_cols["fire_converged"])
    wall_disps = col_f64(sum_cols, "wall_max_disp")
    ext_calls = parse.(Int, sum_cols["ext_calls_per_100"])

    # Independent block-averaging re-check from raw pressure timeseries
    ts_kinds = ts_cols["kind"]
    ts_Hs = col_f64(ts_cols, "H")
    ts_Pw = col_f64(ts_cols, "Pzz_wall")
    ts_Pv = col_f64(ts_cols, "Pzz_vir")
    nb = fast ? 4 : 8

    println("==============================================================================")
    println("Tutorial T09 Quantitative Analysis (mode=", fast ? "FAST" : "PRODUCTION", ")")
    @printf("Bulk LJ reference (rho*=%.2f, T*=%.2f): P_bulk = %.4f ± %.4f, mu_bulk = %.3f ± %.3f, D_bulk = %.4f ± %.4f\n",
            parse(Float64, meta["rho_bulk"]), T_target, P_bulk, P_bulk_sem,
            mu_bulk, mu_bulk_sem, D_bulk, D_bulk_sem)
    println("==============================================================================")
    println("\n| Wall | H/σ | N_fl | ρ̄_eff | T* | P_zz^wall | P_zz^vir | μ(H) | Δμ (z) | Layers | Δz_layer | D_∥ | ⟨Δz²⟩ / 2Var(z) |")
    println("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for i in eachindex(kinds)
        pv_str = isnan(Pv_means[i]) ? "—" : @sprintf("%6.3f±%.3f", Pv_means[i], Pv_sems[i])
        if isnan(mu_means[i])
            mu_str = "—"
            dmu_str = "—"
        else
            dmu_i = mu_means[i] - mu_bulk
            dmu_e = hypot(mu_sems[i], mu_bulk_sem)
            z_i = dmu_e > 0 ? dmu_i / dmu_e : 0.0
            mu_str = @sprintf("%6.3f±%.3f", mu_means[i], mu_sems[i])
            dmu_str = @sprintf("%+.2f±%.2f (%+.1fσ)", dmu_i, dmu_e, z_i)
        end
        sat_ratio = msdz_plats[i] / max(msdz_2vars[i], 1e-12)
        @printf("| %-9s | %4.2f | %4d | %.3f | %.3f±%.3f | %6.3f±%.3f | %12s | %12s | %16s | %2d | %.3f | %.4f±%.4f | %.3f / %.3f (%.0f%%) |\n",
                kinds[i], Hs[i], N_fls[i], rho_effs[i], T_means[i], T_sems[i],
                Pw_means[i], Pw_sems[i], pv_str, mu_str, dmu_str, n_layers[i],
                dz_layers[i], D_means[i], D_sems[i], msdz_plats[i], msdz_2vars[i], 100.0 * sat_ratio)
    end

    # Lookup helper for smooth runs by H
    smooth_idx = findall(==("smooth"), kinds)
    atom_idx = only(findall(==("atomistic"), kinds))
    by_H(h) = begin
        j = findfirst(i -> kinds[i] == "smooth" && abs(Hs[i] - h) < 1e-3, eachindex(kinds))
        j === nothing && error("Missing smooth width H=$h in summary_sweep.csv")
        j
    end

    # ------------------------------------------------------------------
    # 1. Software, API & Mechanical-Identity Checks (non-physics regression)
    # ------------------------------------------------------------------
    println("\n--- Software, API & Mechanical-Identity Checks ---")
    checks_ok = true
    n_checks = 0
    n_checks_pass = 0
    record_check(ok::Bool) = (n_checks += 1; ok && (n_checks_pass += 1); checks_ok &= ok)

    graph_idx = findfirst(i -> ext_calls[i] >= 0, eachindex(ext_calls))
    graph_calls = graph_idx === nothing ? -1 : ext_calls[graph_idx]
    record_check(verify_check("CUDA graph host callbacks / 100 steps", graph_calls == 0,
                              @sprintf("measured = %d, expected = 0", graph_calls)))
    record_check(verify_check("FIRE minimization convergence (all runs)", mean(fire_convs) == 1.0,
                              @sprintf("%d/%d converged", sum(fire_convs), length(fire_convs))))
    record_check(verify_check("FreezeGroup wall max displacement", wall_disps[atom_idx] == 0.0,
                              @sprintf("max |Δr_wall| = %.1e σ", wall_disps[atom_idx])))

    max_pv_diff = 0.0
    max_pv_err = 0.0
    max_pv_z = 0.0
    max_pv_H = NaN
    for i in smooth_idx
        sel = [k for k in eachindex(ts_kinds) if ts_kinds[k] == "smooth" && abs(ts_Hs[k] - Hs[i]) < 1e-3]
        diff_st = block_stats(ts_Pw[sel] .- ts_Pv[sel]; nblocks=nb)
        z_pv = diff_st.sem > 0 ? abs(diff_st.mean) / diff_st.sem : 0.0
        if abs(diff_st.mean) > max_pv_diff
            max_pv_diff = abs(diff_st.mean)
            max_pv_err = diff_st.sem
            max_pv_z = z_pv
            max_pv_H = Hs[i]
        end
    end
    pv_tol = fast ? 0.12 : 0.06
    record_check(verify_check("Clausius identity P_zz^wall == P_zz^vir", max_pv_diff <= pv_tol,
                              @sprintf("max |ΔP| = %.4f ± %.4f (%.2fσ) at H=%.2fσ",
                                       max_pv_diff, max_pv_err, max_pv_z, max_pv_H)))

    # ------------------------------------------------------------------
    # 2. Physical Validation Checks
    # ------------------------------------------------------------------
    println("\n--- Physical Validation Checks ---")
    phys_ok = true
    n_phys = 0
    n_phys_pass = 0
    record_phys(ok::Bool) = (n_phys += 1; ok && (n_phys_pass += 1); phys_ok &= ok)

    # Thermostat temperature control (including FreezeGroup DOF exclusion)
    max_T_err = maximum(abs.(T_means .- T_target))
    record_phys(verify_range("Max |T* - T_target| (all runs)", max_T_err, maximum(T_sems), 0.0, 0.03; fast_relax=fast))
    record_phys(verify_consistent("Atomistic fluid T* (CSVR+Freeze)", T_means[atom_idx], T_sems[atom_idx], T_target;
                                  zmax=fast ? 5.0 : 3.0, fast_relax=fast))

    # Oscillatory density layering rho(z)
    min_rmax = minimum(rmax_ratios)
    record_phys(verify_range("Min wall-contact peak rho_max/rho_bar", min_rmax, 0.0, 2.0, 6.0))
    i80 = by_H(8.0)
    i35 = by_H(3.5)
    i45 = by_H(4.5)
    record_phys(verify_range("Layer spacing Δz (H=3.5σ, 3 layers)", dz_layers[i35], 0.02, 0.85, 0.98; unit="σ"))
    record_phys(verify_range("Layer spacing Δz (H=8.0σ, center decay)", dz_layers[i80], 0.03, 0.85, 0.98; unit="σ", fast_relax=fast))

    d_kinds = dens_cols["kind"]
    d_Hs = col_f64(dens_cols, "H")
    d_z = col_f64(dens_cols, "z")
    d_rho = col_f64(dens_cols, "rho_z")
    sel8 = [k for k in eachindex(d_kinds) if d_kinds[k] == "smooth" && abs(d_Hs[k] - 8.0) < 1e-3]
    z8 = d_z[sel8]; rho8 = d_rho[sel8]
    mid_mask = abs.(z8) .<= 1.2
    wall_peak8 = maximum(rho8)
    center_amp8 = maximum(rho8[mid_mask]) - minimum(rho8[mid_mask])
    center_mean8 = mean(rho8[mid_mask])
    decay_ratio8 = (wall_peak8 - center_mean8) / max(1e-6, 0.5 * center_amp8)
    record_phys(verify_range("H=8σ wall-to-center layering decay", decay_ratio8, 0.0, 2.5, 50.0; fast_relax=fast))
    record_phys(verify_range("H=8σ mid-pore density vs rho_bulk", center_mean8, 0.03, 0.65, 0.80; fast_relax=fast))

    # Oscillatory solvation pressure P_zz(H)
    i30 = by_H(3.0)
    i40 = by_H(4.0)
    i50 = by_H(5.0)
    dP_35_30 = Pw_means[i35] - Pw_means[i30]
    dP_35_30_err = hypot(Pw_sems[i35], Pw_sems[i30])
    dP_35_40 = Pw_means[i35] - Pw_means[i40]
    dP_35_40_err = hypot(Pw_sems[i35], Pw_sems[i40])
    dP_45_40 = Pw_means[i45] - Pw_means[i40]
    dP_45_40_err = hypot(Pw_sems[i45], Pw_sems[i40])
    dP_45_50 = Pw_means[i45] - Pw_means[i50]
    dP_45_50_err = hypot(Pw_sems[i45], Pw_sems[i50])

    record_phys(verify_range("Solvation swing P_zz(3.5) - P_zz(3.0)", dP_35_30, dP_35_30_err, 1.0, 5.0; fast_relax=fast))
    record_phys(verify_range("Solvation swing P_zz(3.5) - P_zz(4.0)", dP_35_40, dP_35_40_err, 0.8, 4.0; fast_relax=fast))
    record_phys(verify_range("Solvation swing P_zz(4.5) - P_zz(4.0)", dP_45_40, dP_45_40_err, 0.4, 3.0; fast_relax=fast))
    record_phys(verify_range("Solvation swing P_zz(4.5) - P_zz(5.0)", dP_45_50, dP_45_50_err, 0.15, 2.0; fast_relax=fast))

    # Estimate oscillation period from local maxima in smooth P_zz(H)
    H_sm = Hs[smooth_idx]; P_sm = Pw_means[smooth_idx]
    perm = sortperm(H_sm); H_sm = H_sm[perm]; P_sm = P_sm[perm]
    p_pks = Float64[]
    for k in eachindex(H_sm)
        left_ok = (k == 1) ? (P_sm[k] > P_sm[k + 1]) : (P_sm[k] > P_sm[k - 1])
        right_ok = (k == length(H_sm)) ? false : (P_sm[k] > P_sm[k + 1])
        if left_ok && right_ok && H_sm[k] <= 5.6
            push!(p_pks, H_sm[k])
        end
    end
    if length(p_pks) >= 2
        solv_period = mean(diff(p_pks))
        record_phys(verify_range("Solvation pressure period λ_solv", solv_period, 0.05, 0.80, 1.10; unit="σ"))
    end

    # Widom chemical potential consistency check across smooth slits
    mu_sm_vals = [mu_means[i] for i in smooth_idx if isfinite(mu_means[i])]
    mu_sm_sems = [mu_sems[i] for i in smooth_idx if isfinite(mu_means[i])]
    if !isempty(mu_sm_vals)
        mu_sm_avg = mean(mu_sm_vals)
        mu_sm_avg_sem = sqrt(sum(mu_sm_sems .^ 2)) / length(mu_sm_sems)
        record_phys(verify_consistent("Mean slit Widom μ(H) vs μ_bulk", mu_sm_avg, mu_sm_avg_sem, mu_bulk;
                                      ref_err=mu_bulk_sem, zmax=3.0, unit="ε", fast_relax=fast))
        if isfinite(mu_means[i80])
            record_phys(verify_consistent("H=8.0σ Widom μ(8.0) vs μ_bulk", mu_means[i80], mu_sems[i80], mu_bulk;
                                          ref_err=mu_bulk_sem, zmax=3.0, unit="ε", fast_relax=fast))
        end
    end

    # Anisotropic transport: D_parallel confinement suppression & empirical 2*Var(z) saturation
    ratio_35_80 = D_means[i35] / D_means[i80]
    ratio_35_80_err = ratio_35_80 * hypot(D_sems[i35] / D_means[i35], D_sems[i80] / D_means[i80])
    record_phys(verify_range("Confinement D_∥(3.5σ) / D_∥(8.0σ)", ratio_35_80, ratio_35_80_err, 0.40, 0.88; fast_relax=fast))

    ratio_30_bulk = D_means[i30] / D_bulk
    ratio_30_bulk_err = ratio_30_bulk * hypot(D_sems[i30] / D_means[i30], D_bulk_sem / D_bulk)
    record_phys(verify_range("Confinement D_∥(3.0σ) / D_bulk", ratio_30_bulk, ratio_30_bulk_err, 0.40, 0.90; fast_relax=fast))

    # Narrow-pore transverse saturation compared against empirical 2*Var(z) from rho(z)
    # (NOT (H-sigma)^2/6, which assumes a uniform density profile and is not an upper bound
    #  for strongly wetting walls).
    z_sat_ratio_35 = msdz_plats[i35] / msdz_2vars[i35]
    record_phys(verify_range("H=3.5σ <Δz²>_∞ / (2 Var(z))", z_sat_ratio_35, 0.05, 0.85, 1.15; fast_relax=fast))

    # ------------------------------------------------------------------
    # 3. Non-Gated Diagnostics (loading, wall-model comparison, finite-time z-MSD)
    # ------------------------------------------------------------------
    println("\n--- Diagnostics (Non-Gated) ---")

    # Wide-pore pressure vs bulk (exposes any loading offset relative to grand-canonical mu_bulk)
    dP8_w = Pw_means[i80] - P_bulk
    dP8_w_err = hypot(Pw_sems[i80], P_bulk_sem)
    z8_w = dP8_w_err > 0 ? dP8_w / dP8_w_err : 0.0
    report_diagnostic("H=8.0σ P_zz^wall - P_bulk", dP8_w, dP8_w_err;
                      unit="ε/σ³", note=@sprintf("%+.2fσ; loading sensitivity check", z8_w))

    if isfinite(Pv_means[i80])
        dP8_v = Pv_means[i80] - P_bulk
        dP8_v_err = hypot(Pv_sems[i80], P_bulk_sem)
        z8_v = dP8_v_err > 0 ? dP8_v / dP8_v_err : 0.0
        report_diagnostic("H=8.0σ P_zz^vir  - P_bulk", dP8_v, dP8_v_err;
                          unit="ε/σ³", note=@sprintf("%+.2fσ; virial loading sensitivity", z8_v))
    end

    # Widom chemical-potential spread across all smooth slit widths
    if !isempty(mu_sm_vals)
        max_dmu = 0.0; max_dmu_err = 0.0; max_dmu_z = 0.0; max_dmu_H = NaN
        for i in smooth_idx
            isfinite(mu_means[i]) || continue
            dm = mu_means[i] - mu_bulk
            de = hypot(mu_sems[i], mu_bulk_sem)
            zi = de > 0 ? dm / de : 0.0
            if abs(dm) > abs(max_dmu)
                max_dmu = dm; max_dmu_err = de; max_dmu_z = zi; max_dmu_H = Hs[i]
            end
        end
        report_diagnostic("Max |μ(H) - μ_bulk| (smooth)", max_dmu, max_dmu_err;
                          unit="ε", note=@sprintf("%+.2fσ at H=%.2fσ", max_dmu_z, max_dmu_H))
    end

    # Smooth 9–3 vs Atomistic FCC(100) wall comparison at H = 5.0 sigma
    # (composite comparison mixing corrugation, well shape, cutoff, L_x, and normal pressure)
    dD_atom = D_means[atom_idx] - D_means[i50]
    dD_atom_err = hypot(D_sems[atom_idx], D_sems[i50])
    ratio_atom_smooth = D_means[atom_idx] / D_means[i50]
    ratio_atom_err = ratio_atom_smooth * hypot(D_sems[atom_idx] / D_means[atom_idx], D_sems[i50] / D_means[i50])
    dP_atom = Pw_means[atom_idx] - Pw_means[i50]
    dP_atom_err = hypot(Pw_sems[atom_idx], Pw_sems[i50])
    zP_atom = dP_atom_err > 0 ? dP_atom / dP_atom_err : 0.0
    report_diagnostic("FCC vs 9–3 D_∥ ratio (H=5σ)", ratio_atom_smooth, ratio_atom_err;
                      note=@sprintf("ΔD=%+.4f±%.4f; composite wall-model shift", dD_atom, dD_atom_err))
    report_diagnostic("FCC vs 9–3 P_zz diff (H=5σ)", dP_atom, dP_atom_err;
                      unit="ε/σ³", note=@sprintf("%+.2fσ (%.1f%%); wall-model/pressure mismatch",
                                                 zP_atom, 100.0 * dP_atom / Pw_means[i50]))

    # Transverse MSD convergence ratio against empirical 2*Var(z) at wide pore H = 8.0 sigma
    z_sat_ratio_80 = msdz_plats[i80] / msdz_2vars[i80]
    tau_z_est = (Hs[i80] - 1.0)^2 / (2.0 * D_bulk)
    report_diagnostic("H=8.0σ <Δz²> / (2 Var(z))", z_sat_ratio_80;
                      note=@sprintf("2Var(z)=%.3f vs unif=%.3f; τ_z≈%.0f τ (> t_prod -> unconverged)",
                                    msdz_2vars[i80], (Hs[i80] - 1.0)^2 / 6.0, tau_z_est))

    println("==============================================================================")
    @printf("Software/identity checks : %d/%d OK\n", n_checks_pass, n_checks)
    @printf("Physical validation      : %d/%d PASS\n", n_phys_pass, n_phys)
    if checks_ok && phys_ok
        println("RESULT: T09 software checks and physical validation passed.")
        exit(0)
    else
        println("RESULT: T09 had one or more failed checks — inspect output above.")
        exit(1)
    end
end

main()
