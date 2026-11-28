# Tutorial T06: Quantitative Surface Tension & Cutoff-Independence Analysis
# ==========================================================================
# Pure-Julia analysis (stdlib only) comparing GPU simulation output against:
#   1. Part A — Lennard-Jones liquid–vapor slab (T* = 0.85):
#      Vega & de Miguel (2007), J. Chem. Phys. 126, 154707 (gamma* ≈ 0.77, rho_l* ≈ 0.776, rho_v* ≈ 0.010);
#      Isele-Holder, Mitchell & Ismail (2012), J. Chem. Phys. 137, 174107 (cutoff-independent LJPME).
#   2. Part B — SPC/E rigid water liquid–vapor slab (T = 300 K):
#      Vega & de Miguel (2007), J. Chem. Phys. 126, 154707 (gamma = 63.6 mN/m);
#      Isele-Holder et al. (2012), J. Chem. Phys. 137, 174107 (~62–64 mN/m);
#      Wennberg et al. (2013), J. Chem. Theory Comput. 9, 3527–3537.
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T06_ljpme_surface_tension/analyze.jl
#   julia --project tutorials/T06_ljpme_surface_tension/analyze.jl

using Statistics
using Printf

include(joinpath(@__DIR__, "..", "_common.jl"))

# ------------------------------------------------------------------------------
# Interfacial density profile analysis & hyperbolic-tangent fit:
#   rho(z) = 0.5*(rho_l + rho_v) - 0.5*(rho_l - rho_v) * tanh(2*(|z| - z0)/d)
# ------------------------------------------------------------------------------
function extract_slab_coexistence(z::Vector{Float64}, rho::Vector{Float64}, Lz::Float64)
    az = abs.(z)
    # Initial Gibbs dividing surface estimate from half-max crossing
    rho_hi = maximum(rho)
    rho_lo = minimum(rho)
    half_rough = 0.5 * (rho_hi + rho_lo)
    above = az[rho .>= half_rough]
    z0_rough = isempty(above) ? 0.15 * Lz : maximum(above)

    # Core liquid strictly inside flat center (|z| <= 0.55 * z0); far vapor (|z| >= max(z0 + 0.12*Lz, 0.35*Lz))
    core_rad = max(0.03 * Lz, 0.55 * z0_rough)
    vap_rad  = min(0.44 * Lz, max(z0_rough + 0.12 * Lz, 0.35 * Lz))
    core_mask = az .<= core_rad
    vap_mask  = az .>= vap_rad
    rho_l = any(core_mask) ? mean(rho[core_mask]) : rho_hi
    rho_v = any(vap_mask)  ? mean(rho[vap_mask])  : rho_lo
    rho_l_std = count(core_mask) > 1 ? std(rho[core_mask]) / sqrt(count(core_mask)) : 0.0
    rho_v_std = count(vap_mask) > 1  ? std(rho[vap_mask]) / sqrt(count(vap_mask))   : 0.0

    # Grid + coordinate refinement for Gibbs dividing surface z0 and 10-90 interfacial width d
    z0_init = z0_rough
    d_init = 0.05 * Lz

    loss(z0, d) = begin
        d <= 1e-4 && return Inf
        s = 0.0
        @inbounds for k in eachindex(az)
            pred = 0.5 * (rho_l + rho_v) - 0.5 * (rho_l - rho_v) * tanh(2.0 * (az[k] - z0) / d)
            diff = rho[k] - pred
            s += diff * diff
        end
        return s
    end

    # Coarse grid search followed by coordinate refinement
    best_z0 = z0_init
    best_d  = d_init
    best_l  = loss(best_z0, best_d)
    for z0_c in range(max(0.05 * Lz, z0_init - 0.10 * Lz), min(0.40 * Lz, z0_init + 0.10 * Lz); length=41)
        for d_c in range(0.01 * Lz, 0.20 * Lz; length=40)
            l = loss(z0_c, d_c)
            if l < best_l
                best_l = l
                best_z0 = z0_c
                best_d = d_c
            end
        end
    end
    step_z = 0.005 * Lz
    step_d = 0.005 * Lz
    for _ in 1:18
        improved = false
        for (dz0, dd) in ((step_z, 0.0), (-step_z, 0.0), (0.0, step_d), (0.0, -step_d))
            l = loss(best_z0 + dz0, best_d + dd)
            if l < best_l
                best_l = l
                best_z0 += dz0
                best_d += dd
                improved = true
            end
        end
        if !improved
            step_z *= 0.5
            step_d *= 0.5
        end
    end

    return (; rho_l, rho_l_sem=rho_l_std, rho_v, rho_v_sem=rho_v_std, z0=best_z0, d_width=best_d)
end

function running_mean_downsample(t::Vector{Float64}, y::Vector{Float64}; max_pts::Int=120)
    n = length(y)
    cmean = Vector{Float64}(undef, n)
    acc = 0.0
    @inbounds for i in 1:n
        acc += y[i]
        cmean[i] = acc / i
    end
    if n <= max_pts
        return t, cmean
    end
    idxs = unique!(round.(Int, range(1, n; length=max_pts)))
    return t[idxs], cmean[idxs]
end

function main()
    fast = tutorial_fast()
    outdir = tutorial_out_dir(@__DIR__)

    meta_cols = read_csv_columns(joinpath(outdir, "metadata.csv"))
    meta = Dict(meta_cols["key"][i] => meta_cols["value"][i] for i in eachindex(meta_cols["key"]))
    lj_Lz   = parse(Float64, meta["lj_Lz"])
    spce_Lz = parse(Float64, meta["spce_Lz_nm"])

    println("==========================================================================")
    println("Tutorial T06 Analysis: Liquid–Vapor Surface Tension with DispersionESP")
    println("  Mode: ", fast ? "TUTORIAL_FAST (relaxed statistical ranges, strict invariants)" : "PRODUCTION (literature validation)")
    println("  GPU : ", get(meta, "gpu_name", "unknown"))
    println("==========================================================================")

    checks_ok = true
    phys_ok   = true

    # ------------------------------------------------------------------
    # 0. tune_dispersion Force-Accuracy Audit (Software/API Check)
    # ------------------------------------------------------------------
    println("\n--- 0. Software/API Check: DispersionESP Force-Accuracy Tuning (`tune_dispersion`) ---")
    tcols = read_csv_columns(joinpath(outdir, "tuning.csv"))
    for i in eachindex(tcols["system"])
        sys_lbl = tcols["system"][i]
        rc_s = tcols["rc"][i]
        rerr = parse(Float64, tcols["rel_force_err"][i])
        tgt  = parse(Float64, tcols["target"][i])
        mstr = "$(tcols["mesh_x"][i])x$(tcols["mesh_y"][i])x$(tcols["mesh_z"][i])"
        checks_ok &= verify_check("tune_dispersion($sys_lbl, rc=$rc_s)", rerr <= tgt,
                                  @sprintf("rel_force_err = %.3e <= %.1e (mesh %s, tol=%s)", rerr, tgt, mstr, tcols["tuned_tol"][i]))
    end

    # ------------------------------------------------------------------
    # 1. Part A: Lennard-Jones Liquid–Vapor Slab (T* = 0.85)
    # ------------------------------------------------------------------
    println("\n--- Part A: Lennard-Jones Slab (T* = 0.85; Vega & de Miguel 2007 / Isele-Holder 2012) ---")
    lj_man = read_csv_columns(joinpath(outdir, "lj_manifest.csv"))
    lj_summary_rows = Vector{Vector{String}}()
    lj_cumul_rows   = Vector{Vector{String}}()
    lj_results = Dict{String,NamedTuple}()

    for i in eachindex(lj_man["run_id"])
        rid    = lj_man["run_id"][i]
        label  = lj_man["label"][i]
        method = lj_man["method"][i]
        mod    = lj_man["vdw_modifier"][i]
        rc     = parse(Float64, lj_man["rc"][i])
        mesh   = lj_man["mesh"][i]
        sps    = parse(Float64, lj_man["steps_per_s"][i])
        id_err = parse(Float64, lj_man["max_st_identity_err"][i])
        nans   = parse(Int, lj_man["nan_count"][i])

        sc = read_csv_columns(joinpath(outdir, "lj_series_$(rid).csv"))
        t_v = col_f64(sc, "time")
        T_v = col_f64(sc, "T")
        Pxx = col_f64(sc, "Pxx")
        Pyy = col_f64(sc, "Pyy")
        Pzz = col_f64(sc, "Pzz")
        gam = col_f64(sc, "gamma_star")

        gs = block_stats(gam; nblocks=8)
        Ts = block_stats(T_v; nblocks=8)
        Pns = block_stats(Pzz; nblocks=8)
        Pts = block_stats(0.5 .* (Pxx .+ Pyy); nblocks=8)

        pc = read_csv_columns(joinpath(outdir, "lj_profile_$(rid).csv"))
        zp = col_f64(pc, "z")
        rp = col_f64(pc, "rho_mean")
        coex = extract_slab_coexistence(zp, rp, lj_Lz)

        tc, gc = running_mean_downsample(t_v, gam; max_pts=140)
        for k in eachindex(tc)
            push!(lj_cumul_rows, [rid, @sprintf("%.4f", tc[k]), @sprintf("%.6f", gc[k])])
        end

        checks_ok &= verify_check("LJ $rid invariants", (nans == 0 && id_err < 1e-5),
                                  @sprintf("NaN=%d, max|gamma_obs - gamma_P|=%.2e", nans, id_err))

        lj_results[rid] = (;
            rid, label, method, mod, rc, mesh, sps, id_err, nans,
            gamma_mean=gs.mean, gamma_sem=gs.sem,
            T_mean=Ts.mean, T_sem=Ts.sem,
            Pn_mean=Pns.mean, Pt_mean=Pts.mean,
            rho_l=coex.rho_l, rho_l_sem=coex.rho_l_sem,
            rho_v=coex.rho_v, rho_v_sem=coex.rho_v_sem,
            z0=coex.z0, d_width=coex.d_width,
        )

        push!(lj_summary_rows, [
            rid, label, method, mod, @sprintf("%.2f", rc), mesh,
            @sprintf("%.5f", gs.mean), @sprintf("%.5f", gs.sem),
            @sprintf("%.5f", Ts.mean), @sprintf("%.5f", Ts.sem),
            @sprintf("%.5f", Pns.mean), @sprintf("%.5f", Pts.mean),
            @sprintf("%.5f", coex.rho_l), @sprintf("%.5f", coex.rho_l_sem),
            @sprintf("%.5f", coex.rho_v), @sprintf("%.5f", coex.rho_v_sem),
            @sprintf("%.4f", coex.z0), @sprintf("%.4f", coex.d_width),
            @sprintf("%.1f", sps), @sprintf("%.3e", id_err), string(nans),
        ])
    end

    r_ljpme25 = lj_results["lj_ljpme_rc25"]
    r_ljpme35 = lj_results["lj_ljpme_rc35"]
    r_tr25    = lj_results["lj_trunc_rc25_none"]
    r_tr25fs  = lj_results["lj_trunc_rc25_fswitch"]
    r_tr25ps  = lj_results["lj_trunc_rc25_pswitch"]
    r_tr40    = lj_results["lj_trunc_rc40_none"]

    g_ljpme_avg    = 0.5 * (r_ljpme25.gamma_mean + r_ljpme35.gamma_mean)
    under_25_pct   = 100.0 * (1.0 - r_tr25.gamma_mean / g_ljpme_avg)
    under_25ps_pct = 100.0 * (1.0 - r_tr25ps.gamma_mean / g_ljpme_avg)
    under_40_pct   = 100.0 * (1.0 - r_tr40.gamma_mean / g_ljpme_avg)

    println("\n  Physical LJ Validation:")
    # Full untruncated LJ at T*=0.85: Vega & de Miguel (2007) / Isele-Holder (2012) / Potoff (2000): gamma* ~ 0.78-0.84
    phys_ok &= verify_range("LJ LJPME rc=2.5 gamma*", r_ljpme25.gamma_mean, r_ljpme25.gamma_sem, 0.74, 0.85; fast_relax=fast)
    phys_ok &= verify_range("LJ LJPME rc=3.5 gamma*", r_ljpme35.gamma_mean, r_ljpme35.gamma_sem, 0.74, 0.85; fast_relax=fast)
    phys_ok &= verify_consistent("LJ LJPME cutoff parity g(2.5) vs g(3.5)", r_ljpme25.gamma_mean, r_ljpme25.gamma_sem,
                                 r_ljpme35.gamma_mean; ref_err=r_ljpme35.gamma_sem, zmax=2.5, fast_relax=fast)
    # Truncated LJ at T*=0.85 (Trokhymchuk & Alejandre 1999): mechanical virial at rc=2.5 ~ 0.34,
    # :force_switch (r_sw=2.125) ~ 0.23, :potential_switch (restores cutoff impulse) ~ 0.45, rc=4.0 ~ 0.64
    phys_ok &= verify_range("LJ Trunc rc=2.5 (:none) gamma*", r_tr25.gamma_mean, r_tr25.gamma_sem, 0.28, 0.42; fast_relax=fast)
    phys_ok &= verify_range("LJ Trunc rc=2.5 (:fswitch) gamma*", r_tr25fs.gamma_mean, r_tr25fs.gamma_sem, 0.18, 0.34; fast_relax=fast)
    phys_ok &= verify_range("LJ Trunc rc=2.5 (:pswitch) gamma*", r_tr25ps.gamma_mean, r_tr25ps.gamma_sem, 0.40, 0.54; fast_relax=fast)
    phys_ok &= verify_range("LJ Trunc rc=4.0 (:none) gamma*", r_tr40.gamma_mean, r_tr40.gamma_sem, 0.58, 0.72; fast_relax=fast)
    report_diagnostic("LJ rc=2.5 (:none) underestimation", under_25_pct; unit="%")
    report_diagnostic("LJ rc=2.5 (:pswitch) underestimation", under_25ps_pct; unit="%")
    report_diagnostic("LJ rc=4.0 (:none) underestimation", under_40_pct; unit="%")
    phys_ok &= verify_range("LJ LJPME rc=2.5 rho_l*", r_ljpme25.rho_l, r_ljpme25.rho_l_sem, 0.755, 0.795; fast_relax=fast)
    phys_ok &= verify_consistent("LJ LJPME rho_l*(2.5) vs rho_l*(3.5)", r_ljpme25.rho_l, r_ljpme25.rho_l_sem,
                                 r_ljpme35.rho_l; ref_err=r_ljpme35.rho_l_sem, zmax=2.5, fast_relax=fast)
    phys_ok &= verify_range("LJ LJPME rc=2.5 rho_v*", r_ljpme25.rho_v, r_ljpme25.rho_v_sem, 0.006, 0.015; fast_relax=fast)

    write_csv(
        joinpath(outdir, "summary_lj.csv"),
        ["run_id", "label", "method", "vdw_modifier", "rc", "mesh",
         "gamma_mean", "gamma_sem", "T_mean", "T_sem", "Pn_mean", "Pt_mean",
         "rho_l", "rho_l_sem", "rho_v", "rho_v_sem", "z0", "d_width",
         "steps_per_s", "max_st_identity_err", "nan_count"],
        lj_summary_rows,
    )
    write_csv(joinpath(outdir, "summary_lj_cumul.csv"), ["run_id", "time", "gamma_cumul"], lj_cumul_rows)

    # ------------------------------------------------------------------
    # 2. Part B: SPC/E Rigid Water Liquid–Vapor Slab (T = 300 K)
    # ------------------------------------------------------------------
    println("\n--- Part B: SPC/E Rigid Water Slab (T = 300 K; Vega & de Miguel 2007 / Wennberg 2013) ---")
    sp_man = read_csv_columns(joinpath(outdir, "spce_manifest.csv"))
    sp_summary_rows = Vector{Vector{String}}()
    sp_cumul_rows   = Vector{Vector{String}}()
    sp_results = Dict{String,NamedTuple}()

    for i in eachindex(sp_man["run_id"])
        rid    = sp_man["run_id"][i]
        label  = sp_man["label"][i]
        method = sp_man["method"][i]
        rc     = parse(Float64, sp_man["rc"][i])
        dmesh  = sp_man["mesh"][i]
        emesh  = sp_man["elec_mesh"][i]
        dual   = sp_man["dual_mesh"][i] == "true"
        sps    = parse(Float64, sp_man["steps_per_s"][i])
        ns_day = parse(Float64, sp_man["ns_per_day"][i])
        id_err = parse(Float64, sp_man["max_st_identity_err"][i])
        doh    = parse(Float64, sp_man["max_dOH_nm"][i])
        dhh    = parse(Float64, sp_man["max_dHH_nm"][i])
        nans   = parse(Int, sp_man["nan_count"][i])

        sc = read_csv_columns(joinpath(outdir, "spce_series_$(rid).csv"))
        t_ps = col_f64(sc, "time_ps")
        T_K  = col_f64(sc, "T_K")
        Pxx  = col_f64(sc, "Pxx_kJ")
        Pyy  = col_f64(sc, "Pyy_kJ")
        Pzz  = col_f64(sc, "Pzz_kJ")
        gam  = col_f64(sc, "gamma_mNm")

        gs = block_stats(gam; nblocks=8)
        Ts = block_stats(T_K; nblocks=8)
        Pns = block_stats(Pzz; nblocks=8)
        Pts = block_stats(0.5 .* (Pxx .+ Pyy); nblocks=8)

        pc = read_csv_columns(joinpath(outdir, "spce_profile_$(rid).csv"))
        zp = col_f64(pc, "z_nm")
        rp = col_f64(pc, "rho_kgm3_mean")
        coex = extract_slab_coexistence(zp, rp, spce_Lz)

        tc, gc = running_mean_downsample(t_ps, gam; max_pts=140)
        for k in eachindex(tc)
            push!(sp_cumul_rows, [rid, @sprintf("%.3f", tc[k]), @sprintf("%.4f", gc[k])])
        end

        inv_ok = (nans == 0) && (id_err < 1e-4) && (doh < 1e-6) && (dhh < 1e-6) &&
                 (method != "ljpme" || dual)
        checks_ok &= verify_check("SPC/E $rid invariants", inv_ok,
                                  @sprintf("dual=%s, max|dOH|=%.2e nm, max|dHH|=%.2e nm, id_err=%.2e, NaN=%d",
                                           string(dual), doh, dhh, id_err, nans))

        sp_results[rid] = (;
            rid, label, method, rc, dmesh, emesh, dual, sps, ns_day, id_err, doh, dhh, nans,
            gamma_mean=gs.mean, gamma_sem=gs.sem,
            T_mean=Ts.mean, T_sem=Ts.sem,
            Pn_mean=Pns.mean, Pt_mean=Pts.mean,
            rho_l=coex.rho_l, rho_l_sem=coex.rho_l_sem,
            rho_v=coex.rho_v, z0=coex.z0, d_width=coex.d_width,
        )

        push!(sp_summary_rows, [
            rid, label, method, @sprintf("%.2f", rc), dmesh, emesh, string(dual),
            @sprintf("%.3f", gs.mean), @sprintf("%.3f", gs.sem),
            @sprintf("%.3f", Ts.mean), @sprintf("%.3f", Ts.sem),
            @sprintf("%.4f", coex.rho_l), @sprintf("%.4f", coex.rho_l_sem),
            @sprintf("%.4f", coex.z0), @sprintf("%.4f", coex.d_width),
            @sprintf("%.1f", sps), @sprintf("%.2f", ns_day),
            @sprintf("%.3e", id_err), @sprintf("%.3e", doh), @sprintf("%.3e", dhh), string(nans),
        ])
    end

    w_tr09 = sp_results["spce_trunc_rc09"]
    w_tr12 = sp_results["spce_trunc_rc12"]
    w_lp07 = sp_results["spce_ljpme_rc07"]
    w_lp09 = sp_results["spce_ljpme_rc09"]

    w_lp_avg = 0.5 * (w_lp07.gamma_mean + w_lp09.gamma_mean)
    w_under09_pct = 100.0 * (1.0 - w_tr09.gamma_mean / w_lp_avg)

    println("\n  Physical SPC/E Water Validation:")
    phys_ok &= verify_consistent("SPC/E LJPME rc=0.70 vs Vega-deMiguel", w_lp07.gamma_mean, w_lp07.gamma_sem,
                                 63.6; ref_err=1.5, zmax=2.5, unit="mN/m", fast_relax=fast)
    phys_ok &= verify_consistent("SPC/E LJPME rc=0.90 vs Vega-deMiguel", w_lp09.gamma_mean, w_lp09.gamma_sem,
                                 63.6; ref_err=1.5, zmax=2.5, unit="mN/m", fast_relax=fast)
    phys_ok &= verify_consistent("SPC/E LJPME cutoff parity 0.70 vs 0.90", w_lp07.gamma_mean, w_lp07.gamma_sem,
                                 w_lp09.gamma_mean; ref_err=w_lp09.gamma_sem, zmax=2.5, unit="mN/m", fast_relax=fast)
    phys_ok &= verify_range("SPC/E Truncated rc=0.90 nm", w_tr09.gamma_mean, w_tr09.gamma_sem, 49.0, 57.5; unit="mN/m", fast_relax=fast)
    phys_ok &= verify_range("SPC/E Truncated rc=1.20 nm", w_tr12.gamma_mean, w_tr12.gamma_sem, 55.0, 62.5; unit="mN/m", fast_relax=fast)
    report_diagnostic("SPC/E rc=0.90 underestimation vs LJPME", w_under09_pct; unit="%")
    report_diagnostic("SPC/E LJPME rc=0.90 <T_full>", w_lp09.T_mean, w_lp09.T_sem; unit="K", note="half-step CSVR at 300 K")
    # Full-dispersion SPC/E bulk density at 300 K sits around 994-998 kg/m^3 across literature (exp. water 996.5 kg/m^3)
    phys_ok &= verify_range("SPC/E LJPME rc=0.90 rho_l", w_lp09.rho_l, w_lp09.rho_l_sem, 990.0, 1002.0; unit="kg/m^3", fast_relax=fast)
    phys_ok &= verify_consistent("SPC/E LJPME rho_l(0.70) vs rho_l(0.90)", w_lp07.rho_l, w_lp07.rho_l_sem,
                                 w_lp09.rho_l; ref_err=w_lp09.rho_l_sem, zmax=2.5, unit="kg/m^3", fast_relax=fast)

    write_csv(
        joinpath(outdir, "summary_spce.csv"),
        ["run_id", "label", "method", "rc", "mesh", "elec_mesh", "dual_mesh",
         "gamma_mNm_mean", "gamma_mNm_sem", "T_K_mean", "T_K_sem",
         "rho_l_kgm3", "rho_l_sem", "z0_nm", "d_width_nm",
         "steps_per_s", "ns_per_day", "max_st_identity_err",
         "max_dOH_nm", "max_dHH_nm", "nan_count"],
        sp_summary_rows,
    )
    write_csv(joinpath(outdir, "summary_spce_cumul.csv"), ["run_id", "time_ps", "gamma_cumul_mNm"], sp_cumul_rows)

    println("\n==========================================================================")
    @printf("  Software/API checks : %s\n", checks_ok ? "PASS" : "FAIL")
    @printf("  Physical validation : %s\n", phys_ok ? "PASS" : "FAIL")
    if checks_ok && phys_ok
        println("OVERALL T06 VALIDATION: PASS")
    else
        println("OVERALL T06 VALIDATION: FAIL")
        exit(1)
    end
    println("==========================================================================")
end

main()
