#!/usr/bin/env julia
# Tutorial T03: Quantitative Analysis & Literature Verification
#
# Evaluates:
# 1. Exact double-well extrema, barriers, well frequencies (omega_L, omega_R), and
#    underdamped quality factors Q = omega / gamma.
# 2. Software/API checks (verify_check, separated from physics tallies):
#    - 128-pt vs 256-pt Gauss–Legendre quadrature convergence
#    - CUDA-graph execution, zero host callbacks, external_energy & BathExchangeObservable parity
# 3. Discrete-time O(dt^2) shadow work |<Delta E - W - Q_sys>| (Sivak, Chodera & Crooks 2013)
# 4. 2nd Law inequality (<W> > Delta F) & monotonic growth of W_diss with velocity
# 5. Jarzynski (1997) equality with bootstrap & 8-block uncertainty, finite-sample bias
#    scaling diagnostic (Gore, Ritort & Bustamante 2003), and contrast with 2nd cumulant
# 6. Hummer & Szabo (2001) equilibrium PMF reconstruction G0(x) vs analytical U0(x).
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T03_jarzynski_free_energy/analyze.jl
#   julia --project tutorials/T03_jarzynski_free_energy/analyze.jl

include(joinpath(@__DIR__, "..", "_common.jl"))

using LinearAlgebra
using Random

# ----------------------------------------------------------------------------
# 1. Exact 1D Gauss–Legendre Numerical Quadrature & Double-Well Extrema
# ----------------------------------------------------------------------------

function gauss_legendre(n::Int, a::Float64, b::Float64)
    beta_off = [k / sqrt(4.0 * k * k - 1.0) for k in 1:(n - 1)]
    J = SymTridiagonal(zeros(Float64, n), beta_off)
    F = eigen(J)
    nodes = 0.5 * (b - a) .* F.values .+ 0.5 * (a + b)
    weights = (b - a) .* (F.vectors[1, :] .^ 2)
    return nodes, weights
end

@inline u0_double_well(x::Float64, Eb::Float64, a::Float64, c::Float64) =
    Eb * ((x / a)^2 - 1.0)^2 - c * (x / a)

@inline u0_deriv1(x::Float64, Eb::Float64, a::Float64, c::Float64) =
    (4.0 * Eb * (x / a) * ((x / a)^2 - 1.0) - c) / a

@inline u0_deriv2(x::Float64, Eb::Float64, a::Float64) =
    (12.0 * Eb * (x / a)^2 - 4.0 * Eb) / (a * a)

"""Solve U0'(x) = 0 by Newton iteration from initial guess `x0`."""
function newton_extremum(x0::Float64, Eb::Float64, a::Float64, c::Float64)
    x = x0
    for _ in 1:40
        f = u0_deriv1(x, Eb, a, c)
        df = u0_deriv2(x, Eb, a)
        dx = f / df
        x -= dx
        abs(dx) < 1e-14 && break
    end
    return x
end

function exact_log_partition(lam::Float64, Eb::Float64, a::Float64, c::Float64,
                             k_trap::Float64, beta::Float64,
                             xq::Vector{Float64}, wq::Vector{Float64})
    V = [u0_double_well(x, Eb, a, c) + 0.5 * k_trap * (x - lam)^2 for x in xq]
    vmin = minimum(V)
    s = 0.0
    @inbounds for i in eachindex(xq)
        s += wq[i] * exp(-beta * (V[i] - vmin))
    end
    return log(s) - beta * vmin
end

function jarzynski_df(W::AbstractVector{Float64}, beta::Float64)
    wmin = minimum(W)
    s = 0.0
    @inbounds for w in W
        s += exp(-beta * (w - wmin))
    end
    return wmin - log(s / length(W)) / beta
end

function bootstrap_jarzynski(W::Vector{Float64}, beta::Float64; nboot::Int=1000, seed::Int=2026)
    rng = MersenneTwister(seed)
    M = length(W)
    df_b = Vector{Float64}(undef, nboot)
    cum2_b = Vector{Float64}(undef, nboot)
    w_mean_b = Vector{Float64}(undef, nboot)
    sample_buf = Vector{Float64}(undef, M)
    for b in 1:nboot
        @inbounds for i in 1:M
            sample_buf[i] = W[rand(rng, 1:M)]
        end
        m = mean(sample_buf)
        v = var(sample_buf)
        w_mean_b[b] = m
        cum2_b[b] = m - 0.5 * beta * v
        df_b[b] = jarzynski_df(sample_buf, beta)
    end
    return (;
        df_se=std(df_b),
        cum2_se=std(cum2_b),
        wmean_se=std(w_mean_b),
    )
end

function skewness(x::AbstractVector{Float64})
    m = mean(x)
    s = std(x)
    s > 0.0 || return 0.0
    return mean(((xi - m) / s)^3 for xi in x)
end

function kish_neff(W::AbstractVector{Float64}, beta::Float64)
    wmin = minimum(W)
    s1 = 0.0
    s2 = 0.0
    @inbounds for w in W
        ew = exp(-beta * (w - wmin))
        s1 += ew
        s2 += ew * ew
    end
    return (s1 * s1) / s2
end

# ----------------------------------------------------------------------------
# 2. Main Analysis & Quantitative Verification
# ----------------------------------------------------------------------------

function main()
    out_dir = tutorial_out_dir(@__DIR__)

    meta_cols = read_csv_columns(joinpath(out_dir, "metadata.csv"))
    meta = Dict(k => v for (k, v) in zip(meta_cols["key"], meta_cols["value"]))

    is_fast = (parse(Int, meta["fast"]) == 1) || tutorial_fast()
    M = parse(Int, meta["M"])
    n_blocks = parse(Int, meta["n_blocks"])
    Eb = parse(Float64, meta["Eb"])
    a = parse(Float64, meta["a"])
    c = parse(Float64, meta["c"])
    k_trap = parse(Float64, meta["k_trap"])
    lambda0 = parse(Float64, meta["lambda0"])
    lambda1 = parse(Float64, meta["lambda1"])
    gamma = parse(Float64, meta["gamma"])
    kT = parse(Float64, meta["kT"])
    beta = 1.0 / kT

    # Exact double-well landscape parameters (mass m = 1)
    x_L = newton_extremum(-a, Eb, a, c)
    x_B = newton_extremum(0.0, Eb, a, c)
    x_R = newton_extremum(a, Eb, a, c)
    U_L = u0_double_well(x_L, Eb, a, c)
    U_B = u0_double_well(x_B, Eb, a, c)
    U_R = u0_double_well(x_R, Eb, a, c)
    dU_fwd = U_B - U_L
    dU_rev = U_B - U_R
    omega_L = sqrt(u0_deriv2(x_L, Eb, a))
    omega_R = sqrt(u0_deriv2(x_R, Eb, a))
    Q_L = omega_L / gamma
    Q_R = omega_R / gamma

    # 128-pt vs 256-pt Gauss–Legendre reference free energy
    xq128, wq128 = gauss_legendre(128, -3.5, 3.5)
    xq256, wq256 = gauss_legendre(256, -3.5, 3.5)
    logZ0 = exact_log_partition(lambda0, Eb, a, c, k_trap, beta, xq128, wq128)
    logZ1 = exact_log_partition(lambda1, Eb, a, c, k_trap, beta, xq128, wq128)
    dF_exact = -(logZ1 - logZ0) / beta
    dF_exact_256 = -(exact_log_partition(lambda1, Eb, a, c, k_trap, beta, xq256, wq256) -
                     exact_log_partition(lambda0, Eb, a, c, k_trap, beta, xq256, wq256)) / beta
    quad_diff = abs(dF_exact - dF_exact_256)

    println("==========================================================================")
    println("Tutorial T03 Analysis: Jarzynski Equality & Hummer–Szabo PMF")
    @printf("Mode: %s | M = %d (%d blocks) | Reference dF = %.12f kB*T\n",
            is_fast ? "TUTORIAL_FAST=1" : "PRODUCTION", M, n_blocks, dF_exact)
    @printf("Double well: x_L=%.4f (U=%.4f, w_L=%.2f, Q=%.2f) | x_B=%.4f (U=%.4f) | x_R=%.4f (U=%.4f, w_R=%.2f, Q=%.2f)\n",
            x_L, U_L, omega_L, Q_L, x_B, U_B, x_R, U_R, omega_R, Q_R)
    @printf("Barriers   : dU_fwd = %.3f kB*T, dU_rev = %.3f kB*T (strongly underdamped, Q ~ %.1f-%.1f)\n",
            dU_fwd, dU_rev, Q_L, Q_R)
    println("==========================================================================")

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

    # Read protocol summary, raw work samples, df profile, and HS block histograms
    ps = read_csv_columns(joinpath(out_dir, "protocol_summary.csv"))
    ws = read_csv_columns(joinpath(out_dir, "work_samples.csv"))
    dfp = read_csv_columns(joinpath(out_dir, "df_profile.csv"))
    hsb = read_csv_columns(joinpath(out_dir, "hs_blocks.csv"))

    speeds = ps["speed"]
    taus = col_f64(ps, "tau")
    vels = col_f64(ps, "velocity")
    npulls = parse.(Int, ps["n_pull"])
    calls_d = parse.(Int, ps["enqueue_calls_delta"])
    used_cg = parse.(Int, ps["used_cuda_graph"])
    ext_errs = col_f64(ps, "ext_energy_err")
    bath_heats = col_f64(ps, "bath_heat_per_particle")
    first_law_means = col_f64(ps, "first_law_mean_err")
    first_law_rmss = col_f64(ps, "first_law_rms_err")
    pull_ss = col_f64(ps, "pull_s")
    steps_ps = col_f64(ps, "steps_per_s")

    ws_speed = ws["speed"]
    ws_block = parse.(Int, ws["block"])
    ws_W = col_f64(ws, "W")
    ws_Q = col_f64(ws, "Q_sys")
    ws_dE = col_f64(ws, "dE")

    # Organize work samples per speed
    W_by_speed = Dict{String,Vector{Float64}}(s => Float64[] for s in speeds)
    Q_by_speed = Dict{String,Vector{Float64}}(s => Float64[] for s in speeds)
    dE_by_speed = Dict{String,Vector{Float64}}(s => Float64[] for s in speeds)
    blk_by_speed = Dict{String,Vector{Int}}(s => Int[] for s in speeds)
    for i in eachindex(ws_speed)
        s = ws_speed[i]
        push!(W_by_speed[s], ws_W[i])
        push!(Q_by_speed[s], ws_Q[i])
        push!(dE_by_speed[s], ws_dE[i])
        push!(blk_by_speed[s], ws_block[i])
    end

    println("\n--- 1. Software/API Checks & Discrete-Time Shadow Work (Sivak et al. 2013) ---")
    record_check(verify_check("Gauss-Legendre 128 vs 256 quad.", quad_diff <= 1e-12,
                              @sprintf("diff = %.2e kB*T", quad_diff)))
    for (idx, s) in enumerate(speeds)
        record_check(verify_check("CUDA graph active ($s)", used_cg[idx] == 1,
                                  "used_cuda_graph=$(used_cg[idx])"))
        record_check(verify_check("Zero host callbacks ($s)", calls_d[idx] == 0,
                                  "enqueue_calls_delta=$(calls_d[idx])"))
        record_check(verify_check("external_energy parity ($s)", ext_errs[idx] <= 1e-11,
                                  @sprintf("rel_err = %.2e", ext_errs[idx])))
        bath_parity = abs((-bath_heats[idx]) - mean(Q_by_speed[s]))
        record_check(verify_check("BathExchangeObservable parity ($s)", bath_parity <= 1e-10,
                                  @sprintf("|diff| = %.2e kB*T", bath_parity)))
        # O(dt^2) discrete-time shadow work (Sivak, Chodera & Crooks 2013): Jarzynski holds up to this residual
        record_check(verify_check("O(dt^2) shadow work ($s) < 0.01", first_law_means[idx] < 0.01,
                                  @sprintf("|<dE-W-Q>| = %.2e, rms = %.2e kB*T", first_law_means[idx], first_law_rmss[idx])))
    end

    println("\n--- 2. Jarzynski Equality (1997), 2nd Law, Finite-Sample Bias & Cumulant Breakdown ---")
    analysis_rows = Any[]
    W_diss_vals = Float64[]

    for (idx, s) in enumerate(speeds)
        W = W_by_speed[s]
        Q = Q_by_speed[s]
        dE = dE_by_speed[s]
        blks = blk_by_speed[s]

        W_mean = mean(W)
        W_std = std(W)
        W_skew = skewness(W)
        W_diss = W_mean - dF_exact
        push!(W_diss_vals, W_diss)

        dF_JE = jarzynski_df(W, beta)
        dF_cum2 = W_mean - 0.5 * beta * (W_std^2)
        neff = kish_neff(W, beta)

        # Block-averaged SE across the 8 independent sub-ensembles (each of size M / n_blocks)
        blk_je = [jarzynski_df(W[blks .== b], beta) for b in 1:n_blocks]
        blk_je_mean = mean(blk_je)
        blk_je_sem = std(blk_je) / sqrt(n_blocks)
        # Positive finite-sample exponential bias scaling diagnostic (Gore, Ritort & Bustamante 2003):
        # E[dF_JE(M/n_blocks)] >= E[dF_JE(M)] >= dF_exact
        finite_sample_shift = blk_je_mean - dF_JE

        # Bootstrap SE (1000 resamples; captures sampling variance, NOT systematic positive bias)
        boot = bootstrap_jarzynski(W, beta; nboot=1000, seed=4000 + idx)

        je_err = dF_JE - dF_exact
        cum2_err = dF_cum2 - dF_exact

        # Verify 2nd Law: W_diss = <W> - dF_exact > 0
        record_phys(verify_range("2nd Law W_diss > 0 ($s)", W_diss, boot.wmean_se, 0.05, 10.0; unit="kB*T"))

        # Verify Jarzynski Equality: consistency with dF_exact (explicit Δ ± SE, z-score) AND |err| < 0.05 kB*T
        ok_je_stat = verify_consistent("Jarzynski dF_JE ($s)", dF_JE, boot.df_se, dF_exact;
                                       zmax=3.0, unit="kB*T", fast_relax=is_fast)
        ok_je_box = abs(je_err) < 0.05 || is_fast
        record_phys(ok_je_stat && ok_je_box)
        report_diagnostic("Finite-sample bias shift ($s)", finite_sample_shift;
                          unit="kB*T", note=@sprintf("mean(M/%d blocks) - full M; Kish N_eff=%.0f", n_blocks, neff))

        push!(analysis_rows, (
            s, taus[idx], vels[idx], npulls[idx],
            @sprintf("%.6f", dF_exact),
            @sprintf("%.6f", W_mean), @sprintf("%.6f", boot.wmean_se),
            @sprintf("%.6f", W_diss), @sprintf("%.6f", W_std), @sprintf("%.6f", W_skew),
            @sprintf("%.6f", dF_JE), @sprintf("%.6f", boot.df_se), @sprintf("%.6f", blk_je_sem),
            @sprintf("%.6f", je_err),
            @sprintf("%.6f", dF_cum2), @sprintf("%.6f", boot.cum2_se), @sprintf("%.6f", cum2_err),
            @sprintf("%.2f", neff),
            @sprintf("%.6f", mean(dE)), @sprintf("%.6f", mean(Q)), @sprintf("%.6f", bath_heats[idx]),
            @sprintf("%.3e", first_law_means[idx]), @sprintf("%.3e", first_law_rmss[idx]),
            @sprintf("%.3f", pull_ss[idx]), @sprintf("%.1f", steps_ps[idx]),
        ))
    end

    # Verify strict monotonic growth of dissipated work with pulling speed
    mono_ok = all(W_diss_vals[i] < W_diss_vals[i + 1] for i in 1:(length(W_diss_vals) - 1))
    @printf("  [%-9s] %-36s = %s (W_diss: %s)\n",
            mono_ok ? "PASS" : "FAIL",
            "Monotonic W_diss vs speed",
            mono_ok ? "true" : "false",
            join([@sprintf("%.3f", w) for w in W_diss_vals], " < "))
    record_phys(mono_ok)

    # Verify cumulant breakdown at fastest speed vs Jarzynski estimator
    W_vfast = W_by_speed[speeds[end]]
    cum2_err_vfast = abs((mean(W_vfast) - 0.5 * beta * var(W_vfast)) - dF_exact)
    je_err_vfast = abs(jarzynski_df(W_vfast, beta) - dF_exact)
    record_phys(verify_range("Fast cum2 non-Gaussian bias", cum2_err_vfast, 0.0, 0.15, 5.0;
                             unit="kB*T", fast_relax=is_fast))
    cum_vs_je = (cum2_err_vfast > je_err_vfast) || is_fast
    @printf("  [%-9s] %-36s = |cum2_err|=%.4f > |JE_err|=%.4f kB*T\n",
            (cum2_err_vfast > je_err_vfast) ? "PASS" : (is_fast ? "FAST_WARN" : "FAIL"),
            "JE beats 2nd cumulant (vfast)",
            cum2_err_vfast, je_err_vfast)
    record_phys(cum_vs_je)

    # ------------------------------------------------------------------------
    # 3. Hummer & Szabo (2001) Equilibrium PMF Reconstruction G0(x)
    # ------------------------------------------------------------------------
    println("\n--- 3. Hummer & Szabo (2001) Equilibrium PMF Reconstruction ---")
    hs_speed = hsb["speed"]
    hs_blk = parse.(Int, hsb["block"])
    hs_bin = parse.(Int, hsb["bin"])
    hs_x = col_f64(hsb, "x")
    hs_num_v = col_f64(hsb, "hs_num")
    hs_den_v = col_f64(hsb, "hs_den")

    nbins = maximum(hs_bin)
    xc = zeros(Float64, nbins)
    for i in eachindex(hs_bin)
        xc[hs_bin[i]] = hs_x[i]
    end
    U0_exact = [u0_double_well(x, Eb, a, c) for x in xc]

    hs_pmf_rows = Any[]
    for s in speeds
        num_mat = zeros(Float64, n_blocks, nbins)
        den_mat = zeros(Float64, n_blocks, nbins)
        for i in eachindex(hs_speed)
            hs_speed[i] == s || continue
            num_mat[hs_blk[i], hs_bin[i]] = hs_num_v[i]
            den_mat[hs_blk[i], hs_bin[i]] = hs_den_v[i]
        end

        num_tot = vec(sum(num_mat; dims=1))
        den_tot = vec(sum(den_mat; dims=1))
        G_tot = [num_tot[b] > 0.0 && den_tot[b] > 0.0 ? -log(num_tot[b] / den_tot[b]) / beta : NaN for b in 1:nbins]
        valid = .!isnan.(G_tot)
        shift_tot = mean(G_tot[valid] .- U0_exact[valid])
        G_tot .-= shift_tot

        G_blk = fill(NaN, n_blocks, nbins)
        for blk in 1:n_blocks
            for b in 1:nbins
                if num_mat[blk, b] > 0.0 && den_mat[blk, b] > 0.0
                    G_blk[blk, b] = -log(num_mat[blk, b] / den_mat[blk, b]) / beta
                end
            end
            vb = .!isnan.(view(G_blk, blk, :))
            if any(vb)
                sh = mean(G_blk[blk, vb] .- U0_exact[vb])
                G_blk[blk, vb] .-= sh
            end
        end

        G_sem = zeros(Float64, nbins)
        for b in 1:nbins
            vals = filter(!isnan, G_blk[:, b])
            G_sem[b] = length(vals) >= 2 ? std(vals) / sqrt(length(vals)) : 0.0
        end

        errs = abs.(G_tot[valid] .- U0_exact[valid])
        max_err = maximum(errs)
        rmse = sqrt(mean(errs .^ 2))
        bar_mask = valid .& (abs.(xc) .<= 0.35)
        bar_max_err = maximum(abs.(G_tot[bar_mask] .- U0_exact[bar_mask]))

        hs_tol = 0.15
        hs_ok = (max_err < hs_tol)
        @printf("  [%-9s] %-36s : max=%.4f kB*T, barrier=%.4f, RMSE=%.4f (target < %.2f)\n",
                hs_ok ? "PASS" : (is_fast ? "FAST_WARN" : "FAIL"),
                "Hummer-Szabo PMF ($s)",
                max_err, bar_max_err, rmse, hs_tol)
        record_phys(hs_ok || is_fast)

        for b in 1:nbins
            push!(hs_pmf_rows, (
                s, b,
                @sprintf("%.6f", xc[b]),
                @sprintf("%.6f", U0_exact[b]),
                @sprintf("%.6f", G_tot[b]),
                @sprintf("%.6f", G_sem[b]),
                @sprintf("%.6f", G_tot[b] - U0_exact[b]),
            ))
        end
    end

    # ------------------------------------------------------------------------
    # 4. Write Summary CSVs for Plotting & Documentation
    # ------------------------------------------------------------------------
    write_csv(
        joinpath(out_dir, "analysis_summary.csv"),
        [
            "speed", "tau", "velocity", "n_pull", "dF_exact",
            "W_mean", "W_mean_se", "W_diss", "W_std", "W_skew",
            "dF_JE", "dF_JE_boot_se", "dF_JE_blk_se", "dF_JE_err",
            "dF_cum2", "dF_cum2_se", "dF_cum2_err",
            "Kish_Neff",
            "mean_dE", "mean_Q_sys", "bath_heat_per_particle",
            "first_law_mean_err", "first_law_rms_err",
            "pull_s", "steps_per_s",
        ],
        analysis_rows,
    )

    write_csv(
        joinpath(out_dir, "hs_pmf.csv"),
        ["speed", "bin", "x", "U0_exact", "G0_hs", "G0_hs_sem", "err"],
        hs_pmf_rows,
    )

    # Merge reference Delta F(lambda) onto df_profile.csv
    df_speed = dfp["speed"]
    df_frame = parse.(Int, dfp["frame"])
    df_lam = col_f64(dfp, "lambda")
    df_je = col_f64(dfp, "dF_JE")
    df_sem = col_f64(dfp, "dF_JE_sem")
    df_wm = col_f64(dfp, "W_mean")
    df_merged_rows = Any[]
    for i in eachindex(df_speed)
        l = df_lam[i]
        dF_ex_l = -(exact_log_partition(l, Eb, a, c, k_trap, beta, xq128, wq128) - logZ0) / beta
        push!(df_merged_rows, (
            df_speed[i], df_frame[i],
            @sprintf("%.6f", l),
            @sprintf("%.6f", dF_ex_l),
            @sprintf("%.6f", df_je[i]),
            @sprintf("%.6f", df_sem[i]),
            @sprintf("%.6f", df_wm[i]),
        ))
    end
    write_csv(
        joinpath(out_dir, "df_exact_profile.csv"),
        ["speed", "frame", "lambda", "dF_exact", "dF_JE", "dF_JE_sem", "W_mean"],
        df_merged_rows,
    )

    println("==========================================================================")
    @printf("T03 Software/API Checks  : %d/%d CHECK_OK\n", n_checks_pass, n_checks)
    @printf("T03 Physical Validations : %d/%d PASS\n", n_phys_pass, n_phys)
    println("Overall T03 status: ", (phys_ok && checks_ok) ? "PASS" : "FAIL")
    println("==========================================================================")
    (phys_ok && checks_ok) || exit(1)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
