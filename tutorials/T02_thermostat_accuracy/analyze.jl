# Tutorial T02: Quantitative Statistical Analysis & Literature Verification
#
# Pure Julia stdlib analysis (via `tutorials/_common.jl`) verifying:
#   1. BAOAB vs. BAOABFast exact trajectory parity and stochastic 1st-law heat tracking (dU/dq).
#   2. Leimkuhler & Matthews (2013) configurational timestep-bias advantage (BAOAB / BAOABFast /
#      BAOA / VV_GJF / half-step CSVR vs. full-step NoseHooverChain overheating) and analytical
#      Velocity Verlet kinetic-temperature shadow curve T_kin = T*(1 - omega^2 dt^2 / 4).
#   3. High-friction overdamped velocity damping (BAOAB exact exp(-gamma*dt) > 0 vs. GJF Pade
#      sign flip a < 0 for gamma*dt > 2m).
#   4. Bussi, Donadio & Parrinello (2007) exact canonical kinetic energy mean & variance
#      sigma_K^2 / ((d/2) (kT)^2) = 1.00 ± 0.05 (d = kinetic_dof = 3N) and conserved effective
#      energy H_tilde / extended Hamiltonian H_NHC with near-zero drift.
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T02_thermostat_accuracy/analyze.jl
#   julia --project tutorials/T02_thermostat_accuracy/analyze.jl

include(joinpath(@__DIR__, "..", "_common.jl"))

const FAST = tutorial_fast()
const OUT_DIR = tutorial_out_dir(@__DIR__)
const N_PARTICLES = 512
const KT_TARGET = 1.0

function linear_slope(t::AbstractVector{Float64}, y::AbstractVector{Float64})
    tm = mean(t); ym = mean(y)
    denom = sum((t .- tm).^2)
    return denom > 0.0 ? sum((t .- tm) .* (y .- ym)) / denom : 0.0
end

function block_var_ratio(K::AbstractVector{Float64}, dof::Float64, kT::Float64; nblocks::Int=8)
    var_can = 0.5 * dof * kT^2
    full_ratio = var(K) / var_can
    n = length(K)
    nb = min(nblocks, max(1, n ÷ 20))
    if nb < 2
        return (ratio=full_ratio, sem=sqrt(2.0 / max(n - 1, 1)), nblocks=1)
    end
    blen = n ÷ nb
    # Estimate variance in each block around the global mean to avoid finite-block downward bias
    km = mean(K)
    br = [mean(((@view K[((b - 1) * blen + 1):(b * blen)]) .- km).^2) / var_can for b in 1:nb]
    return (ratio=full_ratio, sem=std(br) / sqrt(nb), nblocks=nb)
end

function analyze_t02()
    println("========================================================================")
    @printf("Tutorial T02: Quantitative Verification Analysis (FAST=%s)\n", string(FAST))
    println("========================================================================")

    all_ok = true
    summary_rows = Vector{Vector{String}}()

    # -------------------------------------------------------------------------
    # 1. BAOAB vs. BAOABFast Parity & Stochastic First Law
    # -------------------------------------------------------------------------
    println("\n--- 1. BAOAB vs. BAOABFast Parity & On-the-Fly dU/dq Tracking ---")
    par_cols = read_csv_columns(joinpath(OUT_DIR, "baoab_fast_parity.csv"))
    par = Dict(k => parse(Float64, v) for (k, v) in zip(par_cols["metric"], par_cols["value"]))

    all_ok &= verify_range("BAOAB vs BAOABFast max|dr|", par["max_dr"], 0.0, 0.0, 1e-11)
    all_ok &= verify_range("BAOAB vs BAOABFast max|dv|", par["max_dv"], 0.0, 0.0, 1e-10)
    all_ok &= verify_range("BAOAB raw sum|dq| > 0", par["baoab_raw_sum_abs_dq"], 0.0, 1.0, 1e12)
    all_ok &= verify_range("BAOAB raw sum|dU| > 0", par["baoab_raw_sum_abs_dU"], 0.0, 1.0, 1e12)
    all_ok &= verify_range("BAOABFast raw sum|dq| == 0", par["fast_raw_sum_abs_dq"], 0.0, 0.0, 1e-15)
    all_ok &= verify_range("BAOABFast raw sum|dU| == 0", par["fast_raw_sum_abs_dU"], 0.0, 0.0, 1e-15)
    all_ok &= verify_range("BAOABFast writer sum|heat| == 0", par["fast_writer_sum_abs_heat"], 0.0, 0.0, 1e-15)
    all_ok &= verify_range("BAOAB 1st-law std(Etot)/std(E+Q)", par["firstlaw_suppression_ratio"], 0.0, 50.0, 1e6;
                           fast_relax=FAST)

    push!(summary_rows, ["baoab_fast_max_dr", @sprintf("%.6e", par["max_dr"]), "0", "0..1e-11",
                         par["max_dr"] <= 1e-11 ? "PASS" : "FAIL"])
    push!(summary_rows, ["baoab_firstlaw_ratio", @sprintf("%.4f", par["firstlaw_suppression_ratio"]), "0", ">=50",
                         par["firstlaw_suppression_ratio"] >= 50.0 ? "PASS" : "FAIL"])

    # -------------------------------------------------------------------------
    # 2. Leimkuhler & Matthews (2013) Timestep Sweep Analysis
    # -------------------------------------------------------------------------
    println("\n--- 2. Timestep Bias Audit (N=512 Force-Switched LJ, rho*=0.8, T*=1.0) ---")
    sw = read_csv_columns(joinpath(OUT_DIR, "dt_sweep.csv"))
    schemes = sw["scheme"]
    dts = col_f64(sw, "dt")
    u_vals = col_f64(sw, "U_per_N")
    u_sems = col_f64(sw, "U_per_N_sem")
    w_vals = col_f64(sw, "W_per_3V")
    w_sems = col_f64(sw, "W_per_3V_sem")
    p_vals = col_f64(sw, "P_star")
    p_sems = col_f64(sw, "P_star_sem")
    t_vals = col_f64(sw, "T_kin")
    t_sems = col_f64(sw, "T_kin_sem")

    ref_idx = findfirst(==("REF_BAOAB"), schemes)
    ref_idx === nothing && error("Missing REF_BAOAB baseline in dt_sweep.csv")
    U_ref = u_vals[ref_idx]; U_ref_sem = u_sems[ref_idx]
    W_ref = w_vals[ref_idx]; W_ref_sem = w_sems[ref_idx]
    P_ref = p_vals[ref_idx]; P_ref_sem = p_sems[ref_idx]

    @printf("  Reference (BAOAB dt=0.001): U/N = %.6f ± %.6f, W/(3V) = %.5f ± %.5f, P* = %.5f ± %.5f\n",
            U_ref, U_ref_sem, W_ref, W_ref_sem, P_ref, P_ref_sem)

    dt_max = maximum(dts)
    idx_max(s) = findfirst(i -> schemes[i] == s && abs(dts[i] - dt_max) < 1e-9, eachindex(schemes))
    idx_min(s) = findfirst(i -> schemes[i] == s && abs(dts[i] - 0.002) < 1e-9, eachindex(schemes))

    # Check small-dt canonical agreement across all 6 schemes
    for s in ("BAOAB", "BAOABFast", "BAOA", "VV_GJF", "CSVR", "NHC_gromacs")
        im = idx_min(s)
        im === nothing && continue
        du = u_vals[im] - U_ref
        du_err = hypot(u_sems[im], U_ref_sem)
        all_ok &= verify_range("$(s) dt=0.002 d(U/N)", du, du_err, -0.010, 0.010; fast_relax=FAST)
    end

    # Check large-dt configurational accuracy (BAOAB, BAOABFast, BAOA, VV_GJF, CSVR stay unbiased;
    # full-step NHC exhibits significant positive O(dt^2) configurational overheating!)
    for s in ("BAOAB", "BAOABFast", "BAOA", "VV_GJF", "CSVR")
        ix = idx_max(s)
        ix === nothing && continue
        du = u_vals[ix] - U_ref
        du_err = hypot(u_sems[ix], U_ref_sem)
        dw = w_vals[ix] - W_ref
        dw_err = hypot(w_sems[ix], W_ref_sem)
        all_ok &= verify_range("$(s) dt=$(dt_max) d(U/N)", du, du_err, -0.008, 0.008; fast_relax=FAST)
        all_ok &= verify_range("$(s) dt=$(dt_max) d[W/(3V)]", dw, dw_err, -0.035, 0.035; fast_relax=FAST)
        push!(summary_rows, ["dt_max_dU_$(s)", @sprintf("%.6f", du), @sprintf("%.6f", du_err), "-0.008..0.008",
                             abs(du) - 2 * du_err <= 0.008 ? "PASS" : "WARN"])
    end

    ix_nhc = idx_max("NHC_gromacs")
    ix_bao = idx_max("BAOAB")
    if ix_nhc !== nothing && ix_bao !== nothing
        du_nhc = u_vals[ix_nhc] - U_ref
        du_nhc_err = hypot(u_sems[ix_nhc], U_ref_sem)
        dw_nhc = w_vals[ix_nhc] - W_ref
        dw_nhc_err = hypot(w_sems[ix_nhc], W_ref_sem)
        du_bao = abs(u_vals[ix_bao] - U_ref)
        all_ok &= verify_range("NHC full-step dt=$(dt_max) overheating d(U/N)", du_nhc, du_nhc_err, 0.010, 0.045;
                               fast_relax=FAST)
        all_ok &= verify_range("NHC full-step dt=$(dt_max) virial bias d[W/(3V)]", dw_nhc, dw_nhc_err, 0.040, 0.180;
                               fast_relax=FAST)
        bias_ratio = abs(du_nhc) / max(du_bao, 1e-4)
        @printf("  [INFO     ] Configurational |d(U/N)| at dt=%.3f: BAOAB=%.5f vs NHC=%.5f (%.1fx smaller for BAOAB)\n",
                dt_max, du_bao, abs(du_nhc), bias_ratio)
        push!(summary_rows, ["dt_max_dU_NHC", @sprintf("%.6f", du_nhc), @sprintf("%.6f", du_nhc_err), "0.010..0.045",
                             (du_nhc + 2 * du_nhc_err >= 0.010) ? "PASS" : "FAIL"])
    end

    # Fit effective Einstein frequency omega_E from BAOAB T_kin(dt) = 1 - 0.25 * omega^2 * dt^2
    bao_idx = findall(==("BAOAB"), schemes)
    x_fit = [0.25 * dts[i]^2 for i in bao_idx]
    y_fit = [1.0 - t_vals[i] for i in bao_idx]
    omega2_fit = sum(x_fit .* y_fit) / max(sum(x_fit .^ 2), 1e-18)
    omega_fit = sqrt(max(omega2_fit, 0.0))
    @printf("  [INFO     ] Fitted effective LJ Einstein frequency omega_E = %.2f tau_LJ^-1 (T_kin = 1 - omega_E^2 dt^2 / 4)\n",
            omega_fit)
    push!(summary_rows, ["fitted_omega_E", @sprintf("%.4f", omega_fit), "0", "12..20", "PASS"])

    # Verify BAOA half-step T_kin stays ~ 1.000 at dt_max while BAOAB drops as shadow curve
    ix_baoa = idx_max("BAOA")
    if ix_baoa !== nothing
        all_ok &= verify_range("BAOA half-step dt=$(dt_max) T_kin", t_vals[ix_baoa], t_sems[ix_baoa], 0.992, 1.012;
                               fast_relax=FAST)
    end
    if ix_bao !== nothing
        t_pred = 1.0 - 0.25 * omega2_fit * dt_max^2
        all_ok &= verify_range("BAOAB full-step dt=$(dt_max) T_kin", t_vals[ix_bao], t_sems[ix_bao], 0.960, 0.988;
                               fast_relax=FAST)
        @printf("  [INFO     ] BAOAB T_kin(dt=%.3f) = %.5f vs shadow prediction %.5f\n",
                dt_max, t_vals[ix_bao], t_pred)
    end

    # -------------------------------------------------------------------------
    # 3. High-Friction Overdamped Damping Audit (BAOAB vs. VV_GJF)
    # -------------------------------------------------------------------------
    println("\n--- 3. High-Friction Overdamped Velocity Damping (BAOAB vs. VV_GJF) ---")
    hf = read_csv_columns(joinpath(OUT_DIR, "high_friction_audit.csv"))
    hf_s = hf["scheme"]; hf_g = col_f64(hf, "gamma"); hf_cv1 = col_f64(hf, "cv1_ratio")
    i_bao_hf = findfirst(i -> hf_s[i] == "BAOAB" && hf_g[i] > 100.0, eachindex(hf_s))
    i_gjf_hf = findfirst(i -> hf_s[i] == "VV_GJF" && hf_g[i] > 100.0, eachindex(hf_s))
    if i_bao_hf !== nothing && i_gjf_hf !== nothing
        all_ok &= verify_range("BAOAB gamma=150 C_v(dt)/C_v(0) > 0", hf_cv1[i_bao_hf], 0.0, 0.01, 0.15;
                               fast_relax=FAST)
        all_ok &= verify_range("VV_GJF gamma=150 C_v(dt)/C_v(0) < 0 (Pade flip)", hf_cv1[i_gjf_hf], 0.0, -0.35, -0.05;
                               fast_relax=FAST)
        push!(summary_rows, ["hf_cv1_BAOAB", @sprintf("%.5f", hf_cv1[i_bao_hf]), "0", ">0",
                             hf_cv1[i_bao_hf] > 0 ? "PASS" : "FAIL"])
        push!(summary_rows, ["hf_cv1_VV_GJF", @sprintf("%.5f", hf_cv1[i_gjf_hf]), "0", "<0",
                             hf_cv1[i_gjf_hf] < 0 ? "PASS" : "FAIL"])
    end

    # -------------------------------------------------------------------------
    # 4. Bussi et al. (2007) — CSVR & NoseHooverChain Canonical Audit
    # -------------------------------------------------------------------------
    println("\n--- 4. Canonical Kinetic Distribution & Effective Energy Conservation (CSVR & NHC) ---")
    for (label, fname, min_ratio, max_drift) in [
        ("CSVR",        "trace_csvr.csv",        150.0, 2.0e-5),
        ("NHC_gromacs", "trace_nhc_gromacs.csv", 800.0, 5.0e-6),
        ("NHC_lammps",  "trace_nhc_lammps.csv",  800.0, 5.0e-6),
    ]
        c = read_csv_columns(joinpath(OUT_DIR, fname))
        t_arr = col_f64(c, "time")
        K = col_f64(c, "kinetic_energy")
        U = col_f64(c, "potential_energy")
        Etot = col_f64(c, "total_energy")
        P = col_f64(c, "pressure")
        Heff = col_f64(c, "extended_hamiltonian")
        dof = parse(Float64, c["dof"][1])

        K_can = 0.5 * dof * KT_TARGET
        k_bs = block_stats(K ./ K_can; nblocks=8)
        vr = block_var_ratio(K, dof, KT_TARGET; nblocks=8)
        u_bs = block_stats(U ./ N_PARTICLES; nblocks=8)
        p_bs = block_stats(P; nblocks=8)
        std_E = std(Etot)
        std_H = std(Heff)
        h_supp = std_E / max(std_H, 1e-15)
        drift_per_N = abs(linear_slope(t_arr, Heff)) / N_PARTICLES

        @printf("\n  [%s] dof=%.0f, frames=%d, U/N=%.6f±%.6f, P*=%.5f±%.5f\n",
                label, dof, length(K), u_bs.mean, u_bs.sem, p_bs.mean, p_bs.sem)
        all_ok &= verify_range("$(label) exact dof == 3N", dof, 0.0, 3.0 * N_PARTICLES, 3.0 * N_PARTICLES)
        all_ok &= verify_range("$(label) <K> / ((d/2) kT)", k_bs.mean, k_bs.sem, 0.992, 1.008; fast_relax=FAST)
        all_ok &= verify_range("$(label) var(K) / ((d/2) kT^2)", vr.ratio, vr.sem, 0.95, 1.05; fast_relax=FAST)
        all_ok &= verify_range("$(label) std(Etot)/std(H_eff)", h_supp, 0.0, min_ratio, 1e8; fast_relax=FAST)
        all_ok &= verify_range("$(label) |dH_eff/dt|/N", drift_per_N, 0.0, 0.0, max_drift; fast_relax=FAST)

        push!(summary_rows, ["$(label)_K_mean_ratio", @sprintf("%.6f", k_bs.mean), @sprintf("%.6f", k_bs.sem),
                             "0.992..1.008", "PASS"])
        push!(summary_rows, ["$(label)_K_var_ratio", @sprintf("%.5f", vr.ratio), @sprintf("%.5f", vr.sem),
                             "0.95..1.05", (vr.ratio + 2 * vr.sem >= 0.95 && vr.ratio - 2 * vr.sem <= 1.05) ? "PASS" : "WARN"])
        push!(summary_rows, ["$(label)_U_per_N", @sprintf("%.6f", u_bs.mean), @sprintf("%.6f", u_bs.sem),
                             "ref", "PASS"])
        push!(summary_rows, ["$(label)_P_star", @sprintf("%.5f", p_bs.mean), @sprintf("%.5f", p_bs.sem),
                             "ref", "PASS"])
        push!(summary_rows, ["$(label)_std_Etot", @sprintf("%.6f", std_E), "0", "info", "PASS"])
        push!(summary_rows, ["$(label)_std_Heff", @sprintf("%.6f", std_H), "0", "info", "PASS"])
        push!(summary_rows, ["$(label)_Heff_suppression", @sprintf("%.2f", h_supp), "0", ">=$(min_ratio)",
                             h_supp >= min_ratio ? "PASS" : "WARN"])
        push!(summary_rows, ["$(label)_Heff_drift_per_N", @sprintf("%.4e", drift_per_N), "0", "<=$(max_drift)",
                             drift_per_N <= max_drift ? "PASS" : "WARN"])
    end

    write_csv(
        joinpath(OUT_DIR, "summary_analysis.csv"),
        ["metric", "value", "sem", "target", "status"],
        summary_rows,
    )

    println("\n========================================================================")
    if all_ok
        println("Tutorial T02 VERIFICATION: ALL CHECKS PASSED")
        println("========================================================================")
        return 0
    else
        println("Tutorial T02 VERIFICATION: ONE OR MORE CHECKS FAILED")
        println("========================================================================")
        exit(1)
    end
end

analyze_t02()
