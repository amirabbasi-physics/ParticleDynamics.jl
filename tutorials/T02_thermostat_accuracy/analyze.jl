# Tutorial T02: Quantitative Statistical Analysis & Literature Verification
#
# Pure Julia stdlib analysis (via `tutorials/_common.jl`) evaluating:
#   1. Software/API checks: BAOAB vs. BAOABFast trajectory parity, zero-heat flag behavior,
#      BAOAB stochastic first-law drift, and kinetic_dof == 3N (separated from physics gates).
#   2. Leimkuhler & Matthews (2013) configurational vs. kinetic timestep-bias audit across
#      BAOAB, BAOABFast, BAOA, VV_GJF, half-step CSVR, and full-step NoseHooverChain:
#      - Independent Einstein frequency omega_E from <|F|^2> / (3 N m kT) (no circular fit)
#      - Quantitative linear-response prediction Delta(U/N) ≈ c_{v,conf} * Delta T_NHC
#      - Explicit P* ± SE and Delta P* ± SE_comb exposing full-step T_kin pressure depression
#   3. High-friction (gamma * dt / m = 3.0) discrete-time integrator stability diagnostic
#      compared against exact discrete harmonic Lyapunov C_v(dt)/C_v(0) for BAOAB vs. GJF
#      (GJF Pade sign flip reported via report_diagnostic, never scored as PASS).
#   4. Bussi, Donadio & Parrinello (2007) canonical kinetic energy mean & variance with
#      explicit z-scores, plus effective-energy linear drift |dH_tilde/dt|/N benchmarked
#      against a matched-dt microcanonical NVE run.
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T02_thermostat_accuracy/analyze.jl
#   julia --project tutorials/T02_thermostat_accuracy/analyze.jl

include(joinpath(@__DIR__, "..", "_common.jl"))

const FAST = tutorial_fast()
const OUT_DIR = tutorial_out_dir(@__DIR__)
const N_PARTICLES = 512
const KT_TARGET = 1.0
const RHO_STAR = 0.8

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

"""
    harmonic_lyapunov_cv1(scheme::Symbol, omega::Float64, gamma::Float64, dt::Float64)

Exact discrete-time 1-step velocity autocorrelation `C_v(dt) / C_v(0)` for a 1D
harmonic oscillator (`m = 1`, angular frequency `omega`) integrated with `:baoab`
or `:gjf` via iterative solution of the 2x2 stationary Lyapunov equation
`Sigma = M * Sigma * M' + Q`.
"""
function harmonic_lyapunov_cv1(scheme::Symbol, omega::Float64, gamma::Float64, dt::Float64)
    w2 = omega * omega
    if scheme === :baoab
        c = exp(-gamma * dt)
        B = [1.0 0.0; -0.5 * dt * w2 1.0]
        A = [1.0 0.5 * dt; 0.0 1.0]
        O = [1.0 0.0; 0.0 c]
        M = B * A * O * A * B
        g = (B * A) * [0.0; sqrt(max(0.0, 1.0 - c * c))]
        Q = g * transpose(g)
    elseif scheme === :gjf
        q = 0.5 * gamma * dt
        b = 1.0 / (1.0 + q)
        a = (1.0 - q) / (1.0 + q)
        m00 = 1.0 - 0.5 * b * dt * dt * w2
        m01 = b * dt
        m10 = -0.5 * dt * w2 * (a + m00)
        m11 = a - 0.5 * dt * w2 * m01
        M = [m00 m01; m10 m11]
        s = sqrt(2.0 * gamma * dt)
        g = [0.5 * b * dt * s; (b - 0.25 * b * dt * dt * w2) * s]
        Q = g * transpose(g)
    else
        error("Unknown scheme: $scheme")
    end
    Sig = [1.0 0.0; 0.0 1.0]
    for _ in 1:2000
        Sig = M * Sig * transpose(M) + Q
    end
    C1 = M * Sig
    return C1[2, 2] / Sig[2, 2]
end

function analyze_t02()
    println("========================================================================")
    @printf("Tutorial T02: Quantitative Verification Analysis (FAST=%s)\n", string(FAST))
    println("========================================================================")

    phys_ok = true
    checks_ok = true
    n_phys = 0; n_phys_pass = 0
    n_checks = 0; n_checks_pass = 0

    function record_phys(ok::Bool)
        n_phys += 1
        ok && (n_phys_pass += 1)
        phys_ok &= ok
        return ok
    end

    function record_check(ok::Bool)
        n_checks += 1
        ok && (n_checks_pass += 1)
        checks_ok &= ok
        return ok
    end

    summary_rows = Vector{Vector{String}}()

    # -------------------------------------------------------------------------
    # 1. Software/API Checks: BAOAB vs. BAOABFast Parity & First-Law Tracking
    # -------------------------------------------------------------------------
    println("\n--- 1. Software/API Checks: BAOAB vs. BAOABFast Parity & dU/dq Tracking ---")
    par_cols = read_csv_columns(joinpath(OUT_DIR, "baoab_fast_parity.csv"))
    par = Dict(k => parse(Float64, v) for (k, v) in zip(par_cols["metric"], par_cols["value"]))

    ok_dr = verify_check("BAOAB vs BAOABFast max|dr| < 1e-11", par["max_dr"] <= 1e-11,
                         @sprintf("max|dr| = %.2e", par["max_dr"]))
    ok_dv = verify_check("BAOAB vs BAOABFast max|dv| < 1e-10", par["max_dv"] <= 1e-10,
                         @sprintf("max|dv| = %.2e", par["max_dv"]))
    ok_bdq = verify_check("BAOAB raw sum|dq| > 0", par["baoab_raw_sum_abs_dq"] > 1.0,
                          @sprintf("sum|dq| = %.2e", par["baoab_raw_sum_abs_dq"]))
    ok_bdU = verify_check("BAOAB raw sum|dU| > 0", par["baoab_raw_sum_abs_dU"] > 1.0,
                          @sprintf("sum|dU| = %.2e", par["baoab_raw_sum_abs_dU"]))
    ok_fdq = verify_check("BAOABFast raw sum|dq| == 0", par["fast_raw_sum_abs_dq"] <= 1e-15,
                          @sprintf("sum|dq| = %.2e", par["fast_raw_sum_abs_dq"]))
    ok_fdU = verify_check("BAOABFast raw sum|dU| == 0", par["fast_raw_sum_abs_dU"] <= 1e-15,
                          @sprintf("sum|dU| = %.2e", par["fast_raw_sum_abs_dU"]))
    ok_fht = verify_check("BAOABFast writer sum|heat| == 0", par["fast_writer_sum_abs_heat"] <= 1e-15,
                          @sprintf("sum|heat| = %.2e", par["fast_writer_sum_abs_heat"]))
    ok_fl  = verify_check("BAOAB 1st-law drift |d(E+Q)|/N < 1e-3", par["firstlaw_drift_per_N"] < 1e-3,
                          @sprintf("drift/N = %.2e", par["firstlaw_drift_per_N"]))
    for ok in (ok_dr, ok_dv, ok_bdq, ok_bdU, ok_fdq, ok_fdU, ok_fht, ok_fl)
        record_check(ok)
    end
    report_diagnostic("BAOAB std(Etot) / std(E+Q)", par["firstlaw_suppression_ratio"];
                      note=@sprintf("canonical std(E)=%.2f vs std(E+Q)=%.4f",
                                    par["firstlaw_std_Etot"], par["firstlaw_std_Etot_plus_Q"]))

    push!(summary_rows, ["baoab_fast_max_dr", @sprintf("%.6e", par["max_dr"]), "0", "<=1e-11",
                         ok_dr ? "CHECK_OK" : "CHECK_FAIL"])
    push!(summary_rows, ["baoab_firstlaw_drift_per_N", @sprintf("%.6e", par["firstlaw_drift_per_N"]), "0", "<1e-3",
                         ok_fl ? "CHECK_OK" : "CHECK_FAIL"])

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

    # Independent Einstein frequency omega_E from <|F|^2> / (3 N m kT)
    ef_path = joinpath(OUT_DIR, "einstein_frequency.csv")
    omega_E_indep = NaN
    omega_E_sem = 0.0
    if isfile(ef_path)
        ef_cols = read_csv_columns(ef_path)
        ef = Dict(k => (parse(Float64, v), parse(Float64, s))
                  for (k, v, s) in zip(ef_cols["metric"], ef_cols["value"], ef_cols["sem"]))
        omega_E_indep, omega_E_sem = ef["omega_E"]
        report_diagnostic("Independent omega_E from <|F|^2>", omega_E_indep, omega_E_sem;
                          unit="tau_LJ^-1", note="omega_E^2 = <|F|^2>/(3 N m kT)")
        push!(summary_rows, ["independent_omega_E", @sprintf("%.4f", omega_E_indep),
                             @sprintf("%.4f", omega_E_sem), "from <|F|^2>", "DIAG"])
    else
        @printf("  [DIAG     ] einstein_frequency.csv absent; cannot compute non-circular omega_E from <|F|^2>\n")
    end

    dt_max = maximum(dts)
    idx_max(s) = findfirst(i -> schemes[i] == s && abs(dts[i] - dt_max) < 1e-9, eachindex(schemes))
    idx_min(s) = findfirst(i -> schemes[i] == s && abs(dts[i] - 0.002) < 1e-9, eachindex(schemes))

    # Check small-dt canonical consistency across all 6 schemes
    for s in ("BAOAB", "BAOABFast", "BAOA", "VV_GJF", "CSVR", "NHC_gromacs")
        im = idx_min(s)
        im === nothing && continue
        record_phys(verify_consistent("$(s) dt=0.002 U/N vs ref", u_vals[im], u_sems[im], U_ref;
                                      ref_err=U_ref_sem, zmax=3.0, unit="eps", fast_relax=FAST))
    end

    # Check large-dt configurational accuracy (BAOAB, BAOABFast, BAOA, VV_GJF, CSVR stay
    # statistically consistent with REF_BAOAB; full-step NHC exhibits significant O(dt^2) overheating)
    for s in ("BAOAB", "BAOABFast", "BAOA", "VV_GJF", "CSVR")
        ix = idx_max(s)
        ix === nothing && continue
        du = u_vals[ix] - U_ref
        du_err = hypot(u_sems[ix], U_ref_sem)
        dp = p_vals[ix] - P_ref
        dp_err = hypot(p_sems[ix], P_ref_sem)
        dp_z = dp_err > 0 ? dp / dp_err : 0.0
        ok_u = record_phys(verify_consistent("$(s) dt=$(dt_max) U/N vs ref", u_vals[ix], u_sems[ix], U_ref;
                                             ref_err=U_ref_sem, zmax=3.0, unit="eps", fast_relax=FAST))
        record_phys(verify_consistent("$(s) dt=$(dt_max) W/(3V) vs ref", w_vals[ix], w_sems[ix], W_ref;
                                      ref_err=W_ref_sem, zmax=3.0, fast_relax=FAST))
        report_diagnostic("$(s) dt=$(dt_max) P* (full-step K)", p_vals[ix], p_sems[ix];
                          note=@sprintf("ΔP*=%+.4f ± %.4f (%+.2fσ), ideal ρ*(T-1)=%+.4f",
                                        dp, dp_err, dp_z, RHO_STAR * (t_vals[ix] - KT_TARGET)))
        push!(summary_rows, ["dt_max_dU_$(s)", @sprintf("%.6f", du), @sprintf("%.6f", du_err),
                             "|z|<=3.0", ok_u ? "PASS" : "FAIL"])
    end

    # Read CSVR canonical trace to estimate configurational heat capacity c_{v,conf} = var(E)/(N kT^2) - 3/2
    csvr_trace_path = joinpath(OUT_DIR, "trace_csvr.csv")
    cv_conf = NaN
    if isfile(csvr_trace_path)
        c_tmp = read_csv_columns(csvr_trace_path)
        e_tmp = col_f64(c_tmp, "total_energy")
        cv_tot = var(e_tmp) / (N_PARTICLES * KT_TARGET^2)
        cv_conf = cv_tot - 1.5
        report_diagnostic("Canonical c_{v,conf} (from CSVR var E)", cv_conf;
                          unit="k_B", note=@sprintf("c_v = %.3f k_B", cv_tot))
    end

    ix_nhc = idx_max("NHC_gromacs")
    ix_bao = idx_max("BAOAB")
    if ix_nhc !== nothing && ix_bao !== nothing
        du_nhc = u_vals[ix_nhc] - U_ref
        du_nhc_err = hypot(u_sems[ix_nhc], U_ref_sem)
        du_nhc_z = du_nhc_err > 0 ? du_nhc / du_nhc_err : 0.0
        dw_nhc = w_vals[ix_nhc] - W_ref
        dw_nhc_err = hypot(w_sems[ix_nhc], W_ref_sem)
        dp_nhc = p_vals[ix_nhc] - P_ref
        dp_nhc_err = hypot(p_sems[ix_nhc], P_ref_sem)

        record_phys(verify_range("NHC full-step dt=$(dt_max) d(U/N)", du_nhc, du_nhc_err, 0.010, 0.045;
                                 unit="eps", fast_relax=FAST))
        record_phys(verify_range("NHC full-step dt=$(dt_max) d[W/(3V)]", dw_nhc, dw_nhc_err, 0.040, 0.180;
                                 fast_relax=FAST))
        report_diagnostic("NHC full-step dt=$(dt_max) P*", p_vals[ix_nhc], p_sems[ix_nhc];
                          note=@sprintf("ΔP*=%+.4f ± %.4f (%+.2fσ)", dp_nhc, dp_nhc_err, dp_nhc / dp_nhc_err))

        # Quantitative linear-response prediction: Delta(U/N) ≈ c_{v,conf} * Delta T_NHC
        if isfinite(cv_conf)
            dT_nhc = if isfinite(omega_E_indep)
                KT_TARGET / (1.0 - 0.25 * omega_E_indep^2 * dt_max^2) - KT_TARGET
            else
                KT_TARGET / t_vals[ix_bao] - KT_TARGET
            end
            du_nhc_pred = cv_conf * dT_nhc
            record_phys(verify_consistent("NHC d(U/N) vs c_{v,conf}*dT_NHC", du_nhc, du_nhc_err, du_nhc_pred;
                                          zmax=3.0, unit="eps", fast_relax=FAST))
        end
        push!(summary_rows, ["dt_max_dU_NHC", @sprintf("%.6f", du_nhc), @sprintf("%.6f", du_nhc_err),
                             @sprintf("+%.1fσ overheating", du_nhc_z),
                             (du_nhc >= 0.010) ? "PASS" : "FAIL"])
    end

    # Kinetic temperature checks at dt_max:
    # BAOA half-step velocity stays consistent with T* = 1.000;
    # BAOAB full-step velocity follows shadow curve 1 - omega_E^2 dt^2 / 4 (tested non-circularly if omega_E_indep available).
    ix_baoa = idx_max("BAOA")
    if ix_baoa !== nothing
        record_phys(verify_consistent("BAOA half-step dt=$(dt_max) T_kin", t_vals[ix_baoa], t_sems[ix_baoa], KT_TARGET;
                                      zmax=3.0, fast_relax=FAST))
    end
    if ix_bao !== nothing
        if isfinite(omega_E_indep)
            t_shadow = KT_TARGET * (1.0 - 0.25 * omega_E_indep^2 * dt_max^2)
            t_shadow_err = 0.5 * KT_TARGET * omega_E_indep * omega_E_sem * dt_max^2
            record_phys(verify_consistent("BAOAB T_kin vs indep. shadow", t_vals[ix_bao], t_sems[ix_bao], t_shadow;
                                          ref_err=t_shadow_err, zmax=3.0, fast_relax=FAST))
        else
            record_phys(verify_range("BAOAB full-step dt=$(dt_max) T_kin", t_vals[ix_bao], t_sems[ix_bao], 0.960, 0.988;
                                     fast_relax=FAST))
        end
    end

    # -------------------------------------------------------------------------
    # 3. High-Friction Integrator Stability Diagnostic (BAOAB vs. VV_GJF)
    # -------------------------------------------------------------------------
    println("\n--- 3. High-Friction Discrete-Time Integrator Stability Diagnostic (gamma*dt/m = 3) ---")
    hf = read_csv_columns(joinpath(OUT_DIR, "high_friction_audit.csv"))
    hf_s = hf["scheme"]; hf_g = col_f64(hf, "gamma"); hf_dt = col_f64(hf, "dt"); hf_cv1 = col_f64(hf, "cv1_ratio")
    i_bao_hf = findfirst(i -> hf_s[i] == "BAOAB" && hf_g[i] > 100.0, eachindex(hf_s))
    i_gjf_hf = findfirst(i -> hf_s[i] == "VV_GJF" && hf_g[i] > 100.0, eachindex(hf_s))
    if i_bao_hf !== nothing && i_gjf_hf !== nothing
        w_for_lyap = isfinite(omega_E_indep) ? omega_E_indep : 16.8
        cv1_lyap_bao = harmonic_lyapunov_cv1(:baoab, w_for_lyap, hf_g[i_bao_hf], hf_dt[i_bao_hf])
        cv1_lyap_gjf = harmonic_lyapunov_cv1(:gjf,   w_for_lyap, hf_g[i_gjf_hf], hf_dt[i_gjf_hf])
        report_diagnostic("BAOAB gamma=150 C_v(dt)/C_v(0)", hf_cv1[i_bao_hf];
                          note=@sprintf("free exp(-3)=+0.0498; harmonic Lyapunov=%+.4f (stable >0)", cv1_lyap_bao))
        report_diagnostic("VV_GJF gamma=150 C_v(dt)/C_v(0)", hf_cv1[i_gjf_hf];
                          note=@sprintf("free Pade a=-0.2000; harmonic Lyapunov=%+.4f (Pade sign-flip defect)", cv1_lyap_gjf))
        push!(summary_rows, ["hf_cv1_BAOAB", @sprintf("%.5f", hf_cv1[i_bao_hf]), "0",
                             @sprintf("Lyapunov %+.4f", cv1_lyap_bao), "DIAG"])
        push!(summary_rows, ["hf_cv1_VV_GJF", @sprintf("%.5f", hf_cv1[i_gjf_hf]), "0",
                             @sprintf("Lyapunov %+.4f (defect)", cv1_lyap_gjf), "DIAG"])
    end

    # -------------------------------------------------------------------------
    # 4. Bussi et al. (2007) — CSVR & NoseHooverChain Canonical Audit vs NVE Drift
    # -------------------------------------------------------------------------
    println("\n--- 4. Canonical Kinetic Distribution & Effective-Energy Drift (vs Matched-dt NVE) ---")
    nve_path = joinpath(OUT_DIR, "trace_nve.csv")
    nve_drift_per_N = NaN
    if isfile(nve_path)
        cn = read_csv_columns(nve_path)
        t_nve = col_f64(cn, "time")
        e_nve = col_f64(cn, "total_energy")
        nve_drift_per_N = abs(linear_slope(t_nve, e_nve)) / N_PARTICLES
        report_diagnostic("Matched-dt NVE |dE/dt|/N", nve_drift_per_N;
                          unit="eps/tau_LJ", note=@sprintf("std(E_NVE)=%.5f", std(e_nve)))
        push!(summary_rows, ["NVE_drift_per_N", @sprintf("%.4e", nve_drift_per_N), "0", "baseline", "DIAG"])
    end

    for (label, fname, max_drift) in [
        ("CSVR",        "trace_csvr.csv",        2.0e-5),
        ("NHC_gromacs", "trace_nhc_gromacs.csv", 5.0e-6),
        ("NHC_lammps",  "trace_nhc_lammps.csv",  5.0e-6),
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
        vr_z = vr.sem > 0 ? (vr.ratio - 1.0) / vr.sem : 0.0

        @printf("\n  [%s] dof=%.0f, frames=%d, U/N=%.6f±%.6f, P*=%.5f±%.5f\n",
                label, dof, length(K), u_bs.mean, u_bs.sem, p_bs.mean, p_bs.sem)
        record_check(verify_check("$(label) kinetic_dof == 3N", dof == 3.0 * N_PARTICLES,
                                  @sprintf("dof = %.0f", dof)))
        ok_km = record_phys(verify_consistent("$(label) <K> / ((d/2) kT)", k_bs.mean, k_bs.sem, 1.0;
                                              zmax=3.0, fast_relax=FAST))
        ok_kv = record_phys(verify_consistent("$(label) var(K) / ((d/2) kT^2)", vr.ratio, vr.sem, 1.0;
                                              zmax=3.0, fast_relax=FAST))
        if abs(vr_z) > 2.0
            @printf("  [NOTE     ] %s var(K)/var_can shows %.2fσ deviation (check finite-block autocorrelation)\n",
                    label, vr_z)
        end
        ok_drf = record_phys(verify_range("$(label) |dH_eff/dt|/N", drift_per_N, 0.0, 0.0, max_drift;
                                          unit="eps/tau_LJ", fast_relax=FAST))
        # std(E_tot)/std(H_eff) primarily reflects O(sqrt(N)) canonical thermal fluctuations,
        # so report it strictly as a diagnostic rather than a conservation quality gate.
        drift_note = isfinite(nve_drift_per_N) ?
            @sprintf("std(E)=%.2f, std(H)=%.4f; drift/NVE=%.2fx", std_E, std_H, drift_per_N / max(nve_drift_per_N, 1e-18)) :
            @sprintf("std(E)=%.2f (canonical ~sqrt(N)), std(H)=%.4f", std_E, std_H)
        report_diagnostic("$(label) std(Etot)/std(H_eff)", h_supp; note=drift_note)

        push!(summary_rows, ["$(label)_K_mean_ratio", @sprintf("%.6f", k_bs.mean), @sprintf("%.6f", k_bs.sem),
                             "1.000 (|z|<=3)", ok_km ? "PASS" : "FAIL"])
        push!(summary_rows, ["$(label)_K_var_ratio", @sprintf("%.5f", vr.ratio), @sprintf("%.5f", vr.sem),
                             @sprintf("1.000 (%+.2fσ)", vr_z), ok_kv ? "PASS" : "FAIL"])
        push!(summary_rows, ["$(label)_U_per_N", @sprintf("%.6f", u_bs.mean), @sprintf("%.6f", u_bs.sem),
                             "ref", "DIAG"])
        push!(summary_rows, ["$(label)_P_star", @sprintf("%.5f", p_bs.mean), @sprintf("%.5f", p_bs.sem),
                             "ref", "DIAG"])
        push!(summary_rows, ["$(label)_std_Etot", @sprintf("%.6f", std_E), "0", "canonical", "DIAG"])
        push!(summary_rows, ["$(label)_std_Heff", @sprintf("%.6f", std_H), "0", "info", "DIAG"])
        push!(summary_rows, ["$(label)_Heff_suppression", @sprintf("%.2f", h_supp), "0", "info (~sqrt(N))", "DIAG"])
        push!(summary_rows, ["$(label)_Heff_drift_per_N", @sprintf("%.4e", drift_per_N), "0", "<=$(max_drift)",
                             ok_drf ? "PASS" : "FAIL"])
    end

    write_csv(
        joinpath(OUT_DIR, "summary_analysis.csv"),
        ["metric", "value", "sem", "target", "status"],
        summary_rows,
    )

    println("\n========================================================================")
    @printf("T02 Software/API Checks  : %d/%d CHECK_OK\n", n_checks_pass, n_checks)
    @printf("T02 Physical Validations : %d/%d PASS\n", n_phys_pass, n_phys)
    if phys_ok && checks_ok
        println("OVERALL T02 STATUS: PASS")
        println("========================================================================")
        return 0
    else
        println("OVERALL T02 STATUS: FAIL")
        println("========================================================================")
        exit(1)
    end
end

analyze_t02()
