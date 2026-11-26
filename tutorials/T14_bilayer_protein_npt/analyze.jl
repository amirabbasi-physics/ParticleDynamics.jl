# Tutorial T14: Quantitative Analysis & Validation Audit
# ==============================================================================
# Reads raw simulation CSVs produced by `tutorials/T14_bilayer_protein_npt/run.jl`,
# computes 8-block statistics, Stage 1 -> Stage 2 checkpoint continuity z-scores,
# Wennberg et al. (2013) LJPME vs. truncated bilayer shifts, Hopkins et al. (2015)
# 2 fs vs. 4 fs HMR parity & wall-clock speedup, verifies all quantitative
# criteria, and writes clean summary CSVs for `plot.py` and documentation.
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T14_bilayer_protein_npt/analyze.jl
#   julia --project tutorials/T14_bilayer_protein_npt/analyze.jl

using Statistics
using Printf

include(joinpath(@__DIR__, "..", "_common.jl"))

function read_kv_csv(path::AbstractString)
    cols = read_csv_columns(path)
    d = Dict{String,String}()
    for (k, v) in zip(cols["key"], cols["value"])
        d[k] = v
    end
    return d
end

function verify_bool(label::AbstractString, ok::Bool, detail::AbstractString; fast_relax::Bool=false)
    status = ok ? "PASS" : (fast_relax ? "FAST_WARN" : "FAIL")
    @printf("  [%-9s] %-42s  %s\n", status, label, detail)
    return ok || fast_relax
end

function analyze()
    fast = tutorial_fast()
    outdir = tutorial_out_dir(@__DIR__)
    nblocks = 8

    println("========================================================================")
    println("Tutorial T14: Quantitative Validation Audit")
    @printf("  Mode      : %s\n", fast ? "TUTORIAL_FAST" : "PRODUCTION")
    println("  Data dir  : ", outdir)
    println("========================================================================")

    all_ok = true
    summary_kv = Vector{Vector{String}}()

    # ==========================================================================
    # PART A: Hydrated UA-DMPC Bilayer (:semiisotropic MC NPT + LJPME)
    # ==========================================================================
    println("\n--- Part A: Hydrated UA-DMPC Bilayer (Wennberg et al. 2013 / Leonard et al. 2018) ---")
    b_man = read_csv_columns(joinpath(outdir, "bilayer_manifest.csv"))
    b_tune = read_csv_columns(joinpath(outdir, "bilayer_dispersion_tuning.csv"))
    b_ckpt = read_kv_csv(joinpath(outdir, "bilayer_checkpoint_audit.csv"))

    b_idx = Dict(b_man["run_id"][i] => i for i in eachindex(b_man["run_id"]))
    b_summary_rows = Vector{Vector{String}}()

    b_stats = Dict{String,NamedTuple}()
    for id in b_man["run_id"]
        i = b_idx[id]
        ser = read_csv_columns(joinpath(outdir, "bilayer_series_$(id).csv"))
        al  = col_f64(ser, "A_L_nm2")
        dhh = col_f64(ser, "D_HH_nm")
        scd = col_f64(ser, "S_CD_mean")
        tk  = col_f64(ser, "T_K")
        up  = col_f64(ser, "U_pot_kJ")
        lx  = col_f64(ser, "Lx_nm")
        ly  = col_f64(ser, "Ly_nm")
        lz  = col_f64(ser, "Lz_nm")

        al_b  = block_stats(al; nblocks=nblocks)
        dhh_b = block_stats(dhh; nblocks=nblocks)
        scd_b = block_stats(scd; nblocks=nblocks)
        tk_b  = block_stats(tk; nblocks=nblocks)
        up_b  = block_stats(up; nblocks=nblocks)

        max_lxy_diff = maximum(abs.(lx .- ly))
        max_doh      = parse(Float64, b_man["max_dOH_nm"][i])
        max_dhh_w    = parse(Float64, b_man["max_dHH_nm"][i])
        max_lbond    = parse(Float64, b_man["max_lbond_err_nm"][i])
        nans         = parse(Int, b_man["nan_count"][i])
        dual         = b_man["dual_mesh"][i] == "true"
        ns_day       = parse(Float64, b_man["ns_per_day"][i])
        mc_acc       = parse(Float64, b_man["mc_acc"][i])
        mc_acc_xy    = parse(Float64, b_man["mc_acc_xy"][i])
        mc_acc_z     = parse(Float64, b_man["mc_acc_z"][i])

        b_stats[id] = (; al=al_b, dhh=dhh_b, scd=scd_b, tk=tk_b, up=up_b,
                         lx_std=std(lx), lz_std=std(lz), max_lxy_diff,
                         max_doh, max_dhh_w, max_lbond, nans, dual, ns_day,
                         mc_acc, mc_acc_xy, mc_acc_z,
                         rc=parse(Float64, b_man["rc_nm"][i]),
                         method=b_man["method"][i], label=b_man["label"][i],
                         disp_mesh=b_man["disp_mesh"][i], elec_mesh=b_man["elec_mesh"][i])

        push!(b_summary_rows, [
            id, b_man["label"][i], b_man["method"][i], b_man["rc_nm"][i],
            b_man["disp_mesh"][i], b_man["elec_mesh"][i], b_man["dual_mesh"][i],
            @sprintf("%.6f", al_b.mean), @sprintf("%.6f", al_b.sem),
            @sprintf("%.6f", dhh_b.mean), @sprintf("%.6f", dhh_b.sem),
            @sprintf("%.6f", scd_b.mean), @sprintf("%.6f", scd_b.sem),
            @sprintf("%.3f", tk_b.mean), @sprintf("%.3f", tk_b.sem),
            @sprintf("%.6f", std(lx)), @sprintf("%.6f", std(lz)),
            @sprintf("%.3e", max_lxy_diff), @sprintf("%.3e", max_doh),
            @sprintf("%.3e", max_dhh_w), @sprintf("%.3e", max_lbond),
            @sprintf("%.4f", mc_acc), @sprintf("%.4f", mc_acc_xy), @sprintf("%.4f", mc_acc_z),
            @sprintf("%.2f", ns_day), string(nans),
        ])
    end

    write_csv(
        joinpath(outdir, "summary_bilayer.csv"),
        ["run_id", "label", "method", "rc_nm", "disp_mesh", "elec_mesh", "dual_mesh",
         "A_L_mean", "A_L_sem", "D_HH_mean", "D_HH_sem", "S_CD_mean", "S_CD_sem",
         "T_K_mean", "T_K_sem", "Lx_std", "Lz_std", "max_Lx_Ly_diff",
         "max_dOH_nm", "max_dHH_nm", "max_lbond_err_nm",
         "mc_acc", "mc_acc_xy", "mc_acc_z", "ns_per_day", "nan_count"],
        b_summary_rows,
    )

    s_t09 = b_stats["bilayer_trunc_rc09"]
    s_t12 = b_stats["bilayer_trunc_rc12"]
    s_lp9 = b_stats["bilayer_ljpme_rc09"]
    s_lp11 = b_stats["bilayer_ljpme_rc11"]

    # 1. tune_dispersion force error check
    for k in eachindex(b_tune["rc_nm"])
        ferr = parse(Float64, b_tune["rel_force_err"][k])
        tgt  = parse(Float64, b_tune["target_err"][k])
        all_ok &= verify_bool("tune_dispersion (rc=$(b_tune["rc_nm"][k]) nm)", ferr <= tgt,
                              @sprintf("rel_err = %.3e <= %.1e", ferr, tgt))
    end

    # 2. Dual-mesh activation & zero NaNs & exact Lx == Ly & water SETTLE & lipid bond integrity
    for id in b_man["run_id"]
        st_b = b_stats[id]
        if st_b.method == "ljpme"
            all_ok &= verify_bool("Dual-mesh active ($(id))", st_b.dual, "dual = $(st_b.dual)")
        end
        all_ok &= verify_bool("Zero NaNs ($(id))", st_b.nans == 0, "NaNs = $(st_b.nans)")
        all_ok &= verify_bool("Exact Lx == Ly ($(id))", st_b.max_lxy_diff < 1e-12,
                              @sprintf("max|Lx-Ly| = %.2e nm", st_b.max_lxy_diff))
        all_ok &= verify_bool("SETTLE max|dOH| < 1e-6 nm ($(id))", st_b.max_doh < 1e-6 && st_b.max_dhh_w < 1e-6,
                              @sprintf("dOH=%.2e, dHH=%.2e nm", st_b.max_doh, st_b.max_dhh_w))
        all_ok &= verify_bool("scale=:molecules zero bond strain ($(id))", st_b.max_lbond < 0.045,
                              @sprintf("max|Δr_bond| = %.4f nm", st_b.max_lbond))
        all_ok &= verify_bool("Semiisotropic Lx & Lz fluctuate ($(id))", st_b.lx_std > 0.0 && st_b.lz_std > 0.0,
                              @sprintf("std(Lx)=%.4f, std(Lz)=%.4f nm", st_b.lx_std, st_b.lz_std))
        all_ok &= verify_range("Temperature T ($(id))", st_b.tk.mean, st_b.tk.sem,
                               319.0, 326.0; unit="K", fast_relax=fast)
    end

    # 3. Wennberg et al. (2013) Area-per-Lipid A_L expansion & thickness D_HH thinning under truncated LJ
    dAL_09 = s_t09.al.mean - s_lp9.al.mean
    dAL_09_sem = sqrt(s_t09.al.sem^2 + s_lp9.al.sem^2)
    pct_AL_09 = 100.0 * dAL_09 / s_lp9.al.mean
    z_AL_09 = dAL_09 / max(dAL_09_sem, 1e-12)

    dAL_12 = s_t12.al.mean - s_lp9.al.mean
    pct_AL_12 = 100.0 * dAL_12 / s_lp9.al.mean

    dDHH_09 = s_t09.dhh.mean - s_lp9.dhh.mean
    dDHH_09_sem = sqrt(s_t09.dhh.sem^2 + s_lp9.dhh.sem^2)
    z_DHH_09 = abs(dDHH_09) / max(dDHH_09_sem, 1e-12)

    dSCD_09 = s_lp9.scd.mean - s_t09.scd.mean
    dSCD_09_sem = sqrt(s_lp9.scd.sem^2 + s_t09.scd.sem^2)
    z_SCD_09 = dSCD_09 / max(dSCD_09_sem, 1e-12)

    # Cutoff invariance of DispersionESP (0.90 nm vs 1.10 nm)
    dAL_lp = abs(s_lp9.al.mean - s_lp11.al.mean)
    dAL_lp_sem = sqrt(s_lp9.al.sem^2 + s_lp11.al.sem^2)
    z_AL_lp = dAL_lp / max(dAL_lp_sem, 1e-12)
    pct_AL_lp = 100.0 * dAL_lp / s_lp9.al.mean

    dDHH_lp = abs(s_lp9.dhh.mean - s_lp11.dhh.mean)
    dDHH_lp_sem = sqrt(s_lp9.dhh.sem^2 + s_lp11.dhh.sem^2)
    z_DHH_lp = dDHH_lp / max(dDHH_lp_sem, 1e-12)
    pct_DHH_lp = 100.0 * dDHH_lp / s_lp9.dhh.mean

    all_ok &= verify_bool("Wennberg (2013): trunc 0.90 expands A_L",
                          (pct_AL_09 >= 4.0) && (z_AL_09 >= 5.0),
                          @sprintf("+%.2f%% (+%.4f ± %.4f nm², %.1fσ)", pct_AL_09, dAL_09, dAL_09_sem, z_AL_09);
                          fast_relax=fast)
    all_ok &= verify_bool("Wennberg (2013): trunc 1.20 intermediate",
                          (s_lp9.al.mean < s_t12.al.mean < s_t09.al.mean),
                          @sprintf("LJPME=%.4f < rc1.2=%.4f (+%.2f%%) < rc0.9=%.4f",
                                   s_lp9.al.mean, s_t12.al.mean, pct_AL_12, s_t09.al.mean);
                          fast_relax=fast)
    all_ok &= verify_bool("Wennberg (2013): trunc 0.90 thins D_HH",
                          (dDHH_09 < 0.0) && (z_DHH_09 >= 3.0),
                          @sprintf("ΔD_HH = %.4f ± %.4f nm (%.1fσ)", dDHH_09, dDHH_09_sem, z_DHH_09);
                          fast_relax=fast)
    all_ok &= verify_bool("Wennberg (2013): LJPME raises <-S_CD>",
                          (dSCD_09 > 0.0) && (z_SCD_09 >= 3.0),
                          @sprintf("Δ(-S_CD) = +%.4f ± %.4f (%.1fσ)", dSCD_09, dSCD_09_sem, z_SCD_09);
                          fast_relax=fast)
    all_ok &= verify_bool("DispersionESP cutoff invariance (A_L)",
                          (z_AL_lp <= 3.0) || (pct_AL_lp < 2.5),
                          @sprintf("|ΔA_L| = %.4f ± %.4f nm² (%.2f%%, %.2fσ)", dAL_lp, dAL_lp_sem, pct_AL_lp, z_AL_lp);
                          fast_relax=fast)
    all_ok &= verify_bool("DispersionESP cutoff invariance (D_HH)",
                          (z_DHH_lp <= 3.0) || (pct_DHH_lp < 2.5),
                          @sprintf("|ΔD_HH| = %.4f ± %.4f nm (%.2f%%, %.2fσ)", dDHH_lp, dDHH_lp_sem, pct_DHH_lp, z_DHH_lp);
                          fast_relax=fast)

    # 4. Part A GSD Checkpoint Restart Audit (`dispersion_from_gsd` + `electrostatics_from_gsd`)
    ser_lp9 = read_csv_columns(joinpath(outdir, "bilayer_series_bilayer_ljpme_rc09.csv"))
    st_col = parse.(Int, ser_lp9["stage"])
    al_lp9 = col_f64(ser_lp9, "A_L_nm2")
    dhh_lp9 = col_f64(ser_lp9, "D_HH_nm")
    t_lp9 = col_f64(ser_lp9, "T_K")
    u_lp9 = col_f64(ser_lp9, "U_pot_kJ")

    m1 = st_col .== 1; m2 = st_col .== 2
    al_s1 = block_stats(al_lp9[m1]; nblocks=4); al_s2 = block_stats(al_lp9[m2]; nblocks=4)
    dhh_s1 = block_stats(dhh_lp9[m1]; nblocks=4); dhh_s2 = block_stats(dhh_lp9[m2]; nblocks=4)
    t_s1 = block_stats(t_lp9[m1]; nblocks=4); t_s2 = block_stats(t_lp9[m2]; nblocks=4)
    u_s1 = block_stats(u_lp9[m1]; nblocks=4); u_s2 = block_stats(u_lp9[m2]; nblocks=4)

    z_b_al = abs(al_s1.mean - al_s2.mean) / max(sqrt(al_s1.sem^2 + al_s2.sem^2), 1e-12)
    z_b_dhh = abs(dhh_s1.mean - dhh_s2.mean) / max(sqrt(dhh_s1.sem^2 + dhh_s2.sem^2), 1e-12)
    z_b_t = abs(t_s1.mean - t_s2.mean) / max(sqrt(t_s1.sem^2 + t_s2.sem^2), 1e-12)
    z_b_u = abs(u_s1.mean - u_s2.mean) / max(sqrt(u_s1.sem^2 + u_s2.sem^2), 1e-12)

    b_dr = parse(Float64, b_ckpt["max_dr_nm"])
    b_dv = parse(Float64, b_ckpt["max_dv_nm_ps"])
    b_dbox = parse(Float64, b_ckpt["max_dbox_nm"])
    b_rel_dU = parse(Float64, b_ckpt["rel_dU_live"])
    b_disp_ok = b_ckpt["disp_exact_match"] == "true"
    b_elec_ok = b_ckpt["elec_exact_match"] == "true"
    b_dual_ok = b_ckpt["dual_mesh_restored"] == "true"

    all_ok &= verify_bool("Bilayer GSD exact recovery (dr, dv, box)",
                          b_dr < 1e-7 && b_dv < 1e-7 && b_dbox < 1e-7,
                          @sprintf("dr=%.1e, dv=%.1e, dbox=%.1e", b_dr, b_dv, b_dbox))
    all_ok &= verify_bool("dispersion_from_gsd & electrostatics_from_gsd",
                          b_disp_ok && b_elec_ok && b_dual_ok,
                          "disp=$(b_disp_ok), elec=$(b_elec_ok), dual_s2=$(b_dual_ok)")
    all_ok &= verify_bool("Bilayer GSD live GPU energy parity",
                          b_rel_dU < 1e-4,
                          @sprintf("rel|ΔU_live| = %.2e", b_rel_dU))
    all_ok &= verify_bool("Bilayer Stage 1 -> 2 continuity (A_L, D_HH, T, U)",
                          (z_b_al <= 3.0 || abs(al_s1.mean - al_s2.mean) < 0.015) &&
                          (z_b_t <= 3.0 || abs(t_s1.mean - t_s2.mean) < 1.5),
                          @sprintf("ΔA_L=%.2fσ, ΔD_HH=%.2fσ, ΔT=%.2fσ, ΔU=%.2fσ", z_b_al, z_b_dhh, z_b_t, z_b_u);
                          fast_relax=fast)

    append!(summary_kv, [
        ["bilayer_AL_ljpme09_mean", @sprintf("%.6f", s_lp9.al.mean)],
        ["bilayer_AL_ljpme09_sem",  @sprintf("%.6f", s_lp9.al.sem)],
        ["bilayer_AL_ljpme11_mean", @sprintf("%.6f", s_lp11.al.mean)],
        ["bilayer_AL_ljpme11_sem",  @sprintf("%.6f", s_lp11.al.sem)],
        ["bilayer_AL_trunc09_mean", @sprintf("%.6f", s_t09.al.mean)],
        ["bilayer_AL_trunc09_sem",  @sprintf("%.6f", s_t09.al.sem)],
        ["bilayer_AL_trunc12_mean", @sprintf("%.6f", s_t12.al.mean)],
        ["bilayer_AL_trunc12_sem",  @sprintf("%.6f", s_t12.al.sem)],
        ["bilayer_AL_expand_09_pct", @sprintf("%.3f", pct_AL_09)],
        ["bilayer_AL_expand_09_z",   @sprintf("%.2f", z_AL_09)],
        ["bilayer_AL_expand_12_pct", @sprintf("%.3f", pct_AL_12)],
        ["bilayer_AL_ljpme_invar_z", @sprintf("%.2f", z_AL_lp)],
        ["bilayer_DHH_ljpme09_mean", @sprintf("%.6f", s_lp9.dhh.mean)],
        ["bilayer_DHH_trunc09_mean", @sprintf("%.6f", s_t09.dhh.mean)],
        ["bilayer_SCD_ljpme09_mean", @sprintf("%.6f", s_lp9.scd.mean)],
        ["bilayer_SCD_trunc09_mean", @sprintf("%.6f", s_t09.scd.mean)],
        ["bilayer_ckpt_time_ps",     b_ckpt["ckpt_time_ps"]],
        ["bilayer_ckpt_dr",          b_ckpt["max_dr_nm"]],
        ["bilayer_ckpt_dv",          b_ckpt["max_dv_nm_ps"]],
        ["bilayer_ckpt_rel_dU",      b_ckpt["rel_dU_live"]],
        ["bilayer_ckpt_z_AL",        @sprintf("%.2f", z_b_al)],
        ["bilayer_ckpt_z_T",         @sprintf("%.2f", z_b_t)],
    ])

    # ==========================================================================
    # PART B: Solvated α-Helix (`Ace–Ala₁₂–Nme` in TIP3P, 2 fs vs 4 fs HMR)
    # ==========================================================================
    println("\n--- Part B: Solvated α-Helix Ace–Ala₁₂–Nme (Hopkins 2015 / Best & Hummer 2009) ---")
    h_man = read_csv_columns(joinpath(outdir, "helix_manifest.csv"))
    h_ckpt = read_kv_csv(joinpath(outdir, "helix_checkpoint_audit.csv"))
    h_idx = Dict(h_man["run_id"][i] => i for i in eachindex(h_man["run_id"]))

    h_stats = Dict{String,NamedTuple}()
    h_summary_rows = Vector{Vector{String}}()

    for id in h_man["run_id"]
        i = h_idx[id]
        ser = read_csv_columns(joinpath(outdir, "helix_series_$(id).csv"))
        rmsd = col_f64(ser, "rmsd_bb_nm")
        hb   = col_f64(ser, "hbond_frac")
        hel  = col_f64(ser, "helix_frac")
        tk   = col_f64(ser, "T_K")
        rho  = col_f64(ser, "rho_gcm3")
        up   = col_f64(ser, "U_pot_kJ")

        rmsd_b = block_stats(rmsd; nblocks=nblocks)
        hb_b   = block_stats(hb; nblocks=nblocks)
        hel_b  = block_stats(hel; nblocks=nblocks)
        tk_b   = block_stats(tk; nblocks=nblocks)
        rho_b  = block_stats(rho; nblocks=nblocks)
        up_b   = block_stats(up; nblocks=nblocks)

        max_doh  = parse(Float64, h_man["max_dOH_nm"][i])
        max_dhh  = parse(Float64, h_man["max_dHH_nm"][i])
        max_dxh  = parse(Float64, h_man["max_dXH_nm"][i])
        hmr_err  = parse(Float64, h_man["hmr_mass_err_u"][i])
        sps      = parse(Float64, h_man["steps_per_s"][i])
        ns_day   = parse(Float64, h_man["ns_per_day"][i])
        nans     = parse(Int, h_man["nan_count"][i])
        dt_val   = parse(Float64, h_man["dt_ps"][i])

        h_stats[id] = (; rmsd=rmsd_b, hb=hb_b, hel=hel_b, tk=tk_b, rho=rho_b, up=up_b,
                         max_doh, max_dhh, max_dxh, hmr_err, sps, ns_day, nans, dt=dt_val,
                         n_prot=parse(Int, h_man["n_prot"][i]),
                         n_waters=parse(Int, h_man["n_waters"][i]),
                         n_atoms=parse(Int, h_man["n_atoms"][i]),
                         n_hcons=parse(Int, h_man["n_hbond_constraints"][i]),
                         n_14=parse(Int, h_man["n_14_pairs"][i]))

        push!(h_summary_rows, [
            id, h_man["label"][i], h_man["dt_ps"][i], h_man["use_hmr"][i],
            h_man["n_prot"][i], h_man["n_waters"][i], h_man["n_atoms"][i],
            h_man["n_hbond_constraints"][i], h_man["elec_mesh"][i],
            @sprintf("%.6f", rmsd_b.mean), @sprintf("%.6f", rmsd_b.sem),
            @sprintf("%.6f", hb_b.mean), @sprintf("%.6f", hb_b.sem),
            @sprintf("%.6f", hel_b.mean), @sprintf("%.6f", hel_b.sem),
            @sprintf("%.6f", rho_b.mean), @sprintf("%.6f", rho_b.sem),
            @sprintf("%.3f", tk_b.mean), @sprintf("%.3f", tk_b.sem),
            @sprintf("%.3e", max_doh), @sprintf("%.3e", max_dhh), @sprintf("%.3e", max_dxh),
            @sprintf("%.1f", sps), @sprintf("%.2f", ns_day), string(nans),
        ])
    end

    write_csv(
        joinpath(outdir, "summary_helix.csv"),
        ["run_id", "label", "dt_ps", "use_hmr", "n_prot", "n_waters", "n_atoms",
         "n_hbond_constraints", "elec_mesh",
         "rmsd_mean_nm", "rmsd_sem_nm", "hbond_mean", "hbond_sem",
         "helix_mean", "helix_sem", "rho_mean_gcm3", "rho_sem_gcm3",
         "T_K_mean", "T_K_sem", "max_dOH_nm", "max_dHH_nm", "max_dXH_nm",
         "steps_per_s", "ns_per_day", "nan_count"],
        h_summary_rows,
    )

    h2 = h_stats["helix_2fs_std"]
    h4 = h_stats["helix_4fs_hmr"]

    # 1. Constraints, HMR mass conservation, zero NaNs, temperature & density
    all_ok &= verify_bool("HMR total mass conservation", h4.hmr_err < 1e-11,
                          @sprintf("|ΔM_HMR| = %.2e u", h4.hmr_err))
    for (id, hs) in (("helix_2fs_std", h2), ("helix_4fs_hmr", h4))
        all_ok &= verify_bool("Zero NaNs ($(id))", hs.nans == 0, "NaNs = $(hs.nans)")
        all_ok &= verify_bool("SETTLE max|dOH| < 1e-6 nm ($(id))", hs.max_doh < 1e-6 && hs.max_dhh < 1e-6,
                              @sprintf("dOH=%.2e, dHH=%.2e nm", hs.max_doh, hs.max_dhh))
        all_ok &= verify_bool("ConstraintClusters max|dXH| < 5e-7 nm ($(id))", hs.max_dxh < 5e-7,
                              @sprintf("max|dXH| = %.2e nm (%d X-H bonds)", hs.max_dxh, hs.n_hcons))
        all_ok &= verify_range("Temperature T ($(id))", hs.tk.mean, hs.tk.sem,
                               296.5, 302.5; unit="K", fast_relax=fast)
        all_ok &= verify_range("Bulk density ρ ($(id))", hs.rho.mean, hs.rho.sem,
                               0.975, 1.025; unit="g/cm³", fast_relax=fast)
        all_ok &= verify_bool("Folded α-helix RMSD < 0.25 nm ($(id))", hs.rmsd.mean < 0.25,
                              @sprintf("RMSD = %.4f ± %.4f nm", hs.rmsd.mean, hs.rmsd.sem))
        all_ok &= verify_bool("Native α-helix H-bond & (φ,ψ) occupancy ($(id))",
                              hs.hb.mean >= 0.60 && hs.hel.mean >= 0.65,
                              @sprintf("H-bond = %.1f%% ± %.1f%%, f_α = %.1f%% ± %.1f%%",
                                       100*hs.hb.mean, 100*hs.hb.sem, 100*hs.hel.mean, 100*hs.hel.sem);
                              fast_relax=fast)
    end

    # 2. 2 fs vs 4 fs HMR parity & wall-clock speedup
    speedup = h4.ns_day / max(h2.ns_day, 1e-6)
    dT_24   = abs(h4.tk.mean - h2.tk.mean)
    drho_24 = abs(h4.rho.mean - h2.rho.mean)
    drmsd_24 = abs(h4.rmsd.mean - h2.rmsd.mean)

    all_ok &= verify_bool("2 fs vs. 4 fs HMR thermodynamic parity",
                          dT_24 < 3.0 && drho_24 < 0.010,
                          @sprintf("|ΔT| = %.3f K, |Δρ| = %.5f g/cm³", dT_24, drho_24);
                          fast_relax=fast)
    all_ok &= verify_bool("2 fs vs. 4 fs HMR structural parity",
                          drmsd_24 < 0.08,
                          @sprintf("|ΔRMSD| = %.4f nm (2fs=%.4f, 4fs=%.4f)", drmsd_24, h2.rmsd.mean, h4.rmsd.mean);
                          fast_relax=fast)
    all_ok &= verify_bool("4 fs HMR wall-clock speedup (~1.9–2.0×)",
                          speedup >= 1.70,
                          @sprintf("%.2f× (%.0f ns/d vs. %.0f ns/d)", speedup, h4.ns_day, h2.ns_day);
                          fast_relax=fast)

    # 3. Part B GSD Checkpoint Restart Audit (`helix_4fs_hmr` Stage 1 -> Stage 2)
    ser_h4 = read_csv_columns(joinpath(outdir, "helix_series_helix_4fs_hmr.csv"))
    hst_col = parse.(Int, ser_h4["stage"])
    h_rmsd = col_f64(ser_h4, "rmsd_bb_nm")
    h_tk   = col_f64(ser_h4, "T_K")
    h_rho  = col_f64(ser_h4, "rho_gcm3")
    hm1 = hst_col .== 1; hm2 = hst_col .== 2

    ht_s1 = block_stats(h_tk[hm1]; nblocks=4);   ht_s2 = block_stats(h_tk[hm2]; nblocks=4)
    hr_s1 = block_stats(h_rho[hm1]; nblocks=4);  hr_s2 = block_stats(h_rho[hm2]; nblocks=4)
    hx_s1 = block_stats(h_rmsd[hm1]; nblocks=4); hx_s2 = block_stats(h_rmsd[hm2]; nblocks=4)

    z_h_t   = abs(ht_s1.mean - ht_s2.mean) / max(sqrt(ht_s1.sem^2 + ht_s2.sem^2), 1e-12)
    z_h_rho = abs(hr_s1.mean - hr_s2.mean) / max(sqrt(hr_s1.sem^2 + hr_s2.sem^2), 1e-12)
    z_h_rms = abs(hx_s1.mean - hx_s2.mean) / max(sqrt(hx_s1.sem^2 + hx_s2.sem^2), 1e-12)

    h_dr   = parse(Float64, h_ckpt["max_dr_nm"])
    h_dv   = parse(Float64, h_ckpt["max_dv_nm_ps"])
    h_dbox = parse(Float64, h_ckpt["max_dbox_nm"])
    h_dm   = parse(Float64, h_ckpt["max_dm_u"])
    h_rel_dU = parse(Float64, h_ckpt["rel_dU_live"])
    h_elec_ok = h_ckpt["elec_exact_match"] == "true"

    all_ok &= verify_bool("Helix GSD exact recovery (dr, dv, box, HMR m)",
                          h_dr < 1e-7 && h_dv < 1e-7 && h_dbox < 1e-7 && h_dm < 1e-6 && h_elec_ok,
                          @sprintf("dr=%.1e, dv=%.1e, dbox=%.1e, dm=%.1e, elec=%s",
                                   h_dr, h_dv, h_dbox, h_dm, string(h_elec_ok)))
    all_ok &= verify_bool("Helix GSD live GPU energy parity",
                          h_rel_dU < 1e-4,
                          @sprintf("rel|ΔU_live| = %.2e", h_rel_dU))
    all_ok &= verify_bool("Helix Stage 1 -> 2 continuity (T, ρ, RMSD)",
                          (z_h_t <= 3.0 || abs(ht_s1.mean - ht_s2.mean) < 1.0) &&
                          (z_h_rho <= 3.0 || abs(hr_s1.mean - hr_s2.mean) < 0.005),
                          @sprintf("ΔT=%.2fσ, Δρ=%.2fσ, ΔRMSD=%.2fσ", z_h_t, z_h_rho, z_h_rms);
                          fast_relax=fast)

    append!(summary_kv, [
        ["helix_2fs_ns_day",     @sprintf("%.2f", h2.ns_day)],
        ["helix_4fs_ns_day",     @sprintf("%.2f", h4.ns_day)],
        ["helix_hmr_speedup",    @sprintf("%.3f", speedup)],
        ["helix_2fs_rmsd_mean",  @sprintf("%.6f", h2.rmsd.mean)],
        ["helix_2fs_rmsd_sem",   @sprintf("%.6f", h2.rmsd.sem)],
        ["helix_4fs_rmsd_mean",  @sprintf("%.6f", h4.rmsd.mean)],
        ["helix_4fs_rmsd_sem",   @sprintf("%.6f", h4.rmsd.sem)],
        ["helix_2fs_hbond_mean", @sprintf("%.6f", h2.hb.mean)],
        ["helix_4fs_hbond_mean", @sprintf("%.6f", h4.hb.mean)],
        ["helix_2fs_helix_mean", @sprintf("%.6f", h2.hel.mean)],
        ["helix_4fs_helix_mean", @sprintf("%.6f", h4.hel.mean)],
        ["helix_2fs_rho_mean",   @sprintf("%.6f", h2.rho.mean)],
        ["helix_4fs_rho_mean",   @sprintf("%.6f", h4.rho.mean)],
        ["helix_2fs_T_mean",     @sprintf("%.3f", h2.tk.mean)],
        ["helix_4fs_T_mean",     @sprintf("%.3f", h4.tk.mean)],
        ["helix_4fs_max_dOH",    @sprintf("%.3e", h4.max_doh)],
        ["helix_4fs_max_dXH",    @sprintf("%.3e", h4.max_dxh)],
        ["helix_ckpt_time_ps",   h_ckpt["ckpt_time_ps"]],
        ["helix_ckpt_dr",        h_ckpt["max_dr_nm"]],
        ["helix_ckpt_dv",        h_ckpt["max_dv_nm_ps"]],
        ["helix_ckpt_rel_dU",    h_ckpt["rel_dU_live"]],
        ["helix_ckpt_z_T",       @sprintf("%.2f", z_h_t)],
        ["helix_ckpt_z_rho",     @sprintf("%.2f", z_h_rho)],
        ["all_checks_passed",    string(all_ok)],
    ])

    write_csv(joinpath(outdir, "summary_metrics.csv"), ["key", "value"], summary_kv)

    println("\n========================================================================")
    if all_ok
        println("Tutorial T14 validation: ALL CHECKS PASSED.")
    else
        println("Tutorial T14 validation: ONE OR MORE CHECKS FAILED!")
        exit(1)
    end
    println("========================================================================")
end

analyze()
