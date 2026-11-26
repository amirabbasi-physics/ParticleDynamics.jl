#!/usr/bin/env julia
# ==============================================================================
# Tutorial T09 Analysis & Quantitative Benchmark Verification
# ==============================================================================
# Pure-Julia stdlib analysis verifying:
#   1. Zero host callbacks/step for GPU-capturable `:additive` Steele 9–3 wall
#   2. FIRE minimization convergence & exact 0.0 displacement of FreezeGroup walls
#   3. Exact mechanical–virial normal pressure consistency (P_zz^wall == P_zz^vir)
#   4. Oscillatory density layering rho(z) (Snook & Henderson 1978; Magda et al. 1985)
#   5. Oscillatory solvation pressure P_zz(H) alternating between commensurate
#      integer-layer peaks and incommensurate troughs with period ~0.9–1.0 sigma
#   6. Anisotropic transport: D_parallel suppression under confinement + atomistic
#      corrugation drag, and transverse <dz^2(t)> saturation bounded by (H-sigma)^2/6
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
    msdz_bnds = col_f64(sum_cols, "msd_z_bound")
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
    println("\n| Wall | H/σ | N_fl | ρ̄_eff | T* | P_zz^wall | P_zz^vir | Layers | ρ_max/ρ̄ | Δz_layer | D_∥ | ⟨Δz²⟩_∞ / ((H-σ)²/6) |")
    println("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for i in eachindex(kinds)
        pv_str = isnan(Pv_means[i]) ? "—" : @sprintf("%6.3f±%.3f", Pv_means[i], Pv_sems[i])
        @printf("| %-9s | %4.2f | %4d | %.3f | %.3f±%.3f | %6.3f±%.3f | %12s | %2d | %.2f | %.3f | %.4f±%.4f | %.3f / %.3f |\n",
                kinds[i], Hs[i], N_fls[i], rho_effs[i], T_means[i], T_sems[i],
                Pw_means[i], Pw_sems[i], pv_str, n_layers[i], rmax_ratios[i],
                dz_layers[i], D_means[i], D_sems[i], msdz_plats[i], msdz_bnds[i])
    end

    println("\n--- Quantitative Validation Checks ---")
    all_ok = true

    # Lookup helper for smooth runs by H
    smooth_idx = findall(==("smooth"), kinds)
    atom_idx = only(findall(==("atomistic"), kinds))
    by_H(h) = begin
        j = findfirst(i -> kinds[i] == "smooth" && abs(Hs[i] - h) < 1e-3, eachindex(kinds))
        j === nothing && error("Missing smooth width H=$h in summary_sweep.csv")
        j
    end

    # 1. API & CUDA-graph integrity checks
    graph_idx = findfirst(i -> ext_calls[i] >= 0, eachindex(ext_calls))
    graph_calls = graph_idx === nothing ? -1 : ext_calls[graph_idx]
    all_ok &= verify_range("CUDA graph host callbacks / 100 steps", graph_calls, 0.0, 0.0, 0.0)
    all_ok &= verify_range("FIRE converged fraction (all runs)", mean(fire_convs), 0.0, 1.0, 1.0)
    all_ok &= verify_range("Atomistic FreezeGroup max |Δr_wall|", wall_disps[atom_idx], 0.0, 0.0, 0.0; unit="σ")

    # 2. Thermostat temperature control (including FreezeGroup DOF exclusion)
    max_T_err = maximum(abs.(T_means .- T_target))
    all_ok &= verify_range("Max |T* - T_target| (all runs)", max_T_err, maximum(T_sems), 0.0, 0.03; fast_relax=fast)
    all_ok &= verify_range("Atomistic fluid T* (CSVR+Freeze)", T_means[atom_idx], T_sems[atom_idx], 0.97, 1.03; fast_relax=fast)

    # 3. Mechanical vs virial normal pressure identity across all smooth slits
    max_pv_diff = 0.0
    max_pv_err = 0.0
    for i in smooth_idx
        sel = [k for k in eachindex(ts_kinds) if ts_kinds[k] == "smooth" && abs(ts_Hs[k] - Hs[i]) < 1e-3]
        diff_st = block_stats(ts_Pw[sel] .- ts_Pv[sel]; nblocks=nb)
        if abs(diff_st.mean) > max_pv_diff
            max_pv_diff = abs(diff_st.mean)
            max_pv_err = diff_st.sem
        end
    end
    all_ok &= verify_range("Max |P_zz^wall - P_zz^vir| (smooth)", max_pv_diff, max_pv_err, 0.0, 0.06; fast_relax=fast)

    # 4. Oscillatory density layering rho(z)
    min_rmax = minimum(rmax_ratios)
    all_ok &= verify_range("Min wall-contact peak rho_max/rho_bar", min_rmax, 0.0, 2.0, 6.0)
    i80 = by_H(8.0)
    i35 = by_H(3.5)
    i45 = by_H(4.5)
    all_ok &= verify_range("Layer spacing Δz (H=3.5σ, 3 layers)", dz_layers[i35], 0.02, 0.85, 0.98; unit="σ")
    all_ok &= verify_range("Layer spacing Δz (H=8.0σ, center decay)", dz_layers[i80], 0.03, 0.85, 0.98; unit="σ", fast_relax=fast)

    # Verify layering decay toward pore center at H = 8.0 sigma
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
    all_ok &= verify_range("H=8σ wall-to-center layering decay", decay_ratio8, 0.0, 2.5, 50.0; fast_relax=fast)
    all_ok &= verify_range("H=8σ mid-pore density vs rho_bulk", center_mean8, 0.03, 0.65, 0.80; fast_relax=fast)

    # 5. Oscillatory solvation pressure P_zz(H)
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

    all_ok &= verify_range("Solvation swing P_zz(3.5) - P_zz(3.0)", dP_35_30, dP_35_30_err, 1.0, 5.0; fast_relax=fast)
    all_ok &= verify_range("Solvation swing P_zz(3.5) - P_zz(4.0)", dP_35_40, dP_35_40_err, 0.8, 4.0; fast_relax=fast)
    all_ok &= verify_range("Solvation swing P_zz(4.5) - P_zz(4.0)", dP_45_40, dP_45_40_err, 0.4, 3.0; fast_relax=fast)
    all_ok &= verify_range("Solvation swing P_zz(4.5) - P_zz(5.0)", dP_45_50, dP_45_50_err, 0.15, 2.0; fast_relax=fast)
    all_ok &= verify_range("Asymptotic |P_zz(8.0) - P_bulk|", abs(Pw_means[i80] - P_bulk),
                           hypot(Pw_sems[i80], P_bulk_sem), 0.0, 0.25; fast_relax=fast)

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
        all_ok &= verify_range("Solvation pressure period λ_solv", solv_period, 0.05, 0.80, 1.10; unit="σ")
    end

    # 6. Anisotropic transport: D_parallel confinement suppression & bounded <dz^2(t)>
    ratio_35_80 = D_means[i35] / D_means[i80]
    ratio_35_80_err = ratio_35_80 * hypot(D_sems[i35] / D_means[i35], D_sems[i80] / D_means[i80])
    all_ok &= verify_range("Confinement D_∥(3.5σ) / D_∥(8.0σ)", ratio_35_80, ratio_35_80_err, 0.40, 0.88; fast_relax=fast)

    ratio_30_bulk = D_means[i30] / D_bulk
    ratio_30_bulk_err = ratio_30_bulk * hypot(D_sems[i30] / D_means[i30], D_bulk_sem / D_bulk)
    all_ok &= verify_range("Confinement D_∥(3.0σ) / D_bulk", ratio_30_bulk, ratio_30_bulk_err, 0.40, 0.90; fast_relax=fast)

    ratio_atom_smooth = D_means[atom_idx] / D_means[i50]
    ratio_atom_err = ratio_atom_smooth * hypot(D_sems[atom_idx] / D_means[atom_idx], D_sems[i50] / D_means[i50])
    all_ok &= verify_range("Corrugation D_∥(FCC 5σ) / D_∥(9-3 5σ)", ratio_atom_smooth, ratio_atom_err, 0.45, 0.95; fast_relax=fast)

    max_msdz_ratio = maximum(msdz_plats ./ msdz_bnds)
    all_ok &= verify_range("Max <Δz²>_∞ / ((H-σ)²/6) (all runs)", max_msdz_ratio, 0.0, 0.10, 1.00)

    # Check narrow-pore transverse saturation matches static 2*Var(z)
    z_sat_ratio_35 = msdz_plats[i35] / msdz_2vars[i35]
    all_ok &= verify_range("H=3.5σ <Δz²>_∞ / (2 Var(z)) plateau", z_sat_ratio_35, 0.05, 0.85, 1.15; fast_relax=fast)

    println("==============================================================================")
    if all_ok
        println("RESULT: ALL TUTORIAL T09 CHECKS PASSED!")
        exit(0)
    else
        println("RESULT: ONE OR MORE TUTORIAL T09 CHECKS FAILED!")
        exit(1)
    end
end

main()
