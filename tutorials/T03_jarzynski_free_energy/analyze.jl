#!/usr/bin/env julia
# Tutorial T03: Quantitative Analysis & Literature Verification
#
# Verifies:
# 1. Exact 128-point Gauss–Legendre free energy difference Delta F_exact (12+ digits)
# 2. CUDA-graph zero-callback execution & external_energy hook parity
# 3. 1st Law of Stochastic Thermodynamics: Delta E = W + Q_sys = W - Q_bath
# 4. 2nd Law inequality (<W> > Delta F) & monotonic growth of W_diss with velocity
# 5. Jarzynski (1997) equality: Delta F_JE = -beta^-1 ln <exp(-beta W)> = Delta F_exact
#    within < 0.05 kB*T across all pulling speeds, contrasted with 2nd-order cumulant
# 6. Hummer & Szabo (2001) PMF reconstruction G0(x) vs analytical U0(x) to < 0.15 kB*T
#    across both wells and the barrier peak.
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T03_jarzynski_free_energy/analyze.jl
#   julia --project tutorials/T03_jarzynski_free_energy/analyze.jl

include(joinpath(@__DIR__, "..", "_common.jl"))

using LinearAlgebra
using Random

# ----------------------------------------------------------------------------
# 1. Exact 1D Gauss–Legendre Numerical Quadrature (Golub–Welsch)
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
    kT = parse(Float64, meta["kT"])
    beta = 1.0 / kT

    # 128-pt vs 256-pt Gauss–Legendre exact free energy (converged to machine precision;
    # at |x| = 3.5, V(x, lam) > 500 kB*T so exp(-beta*V) < 1e-217)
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
    @printf("Mode: %s | M = %d (%d blocks) | Exact dF = %.12f kB*T (quad err = %.2e)\n",
            is_fast ? "TUTORIAL_FAST=1" : "PRODUCTION", M, n_blocks, dF_exact, quad_diff)
    println("==========================================================================")

    all_ok = true
    all_ok &= verify_range("Gauss-Legendre quadrature conv.", quad_diff, 0.0, 0.0, 1e-12; unit="kB*T")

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

    println("\n--- 1. GPU Engine, CUDA-Graph Capture & 1st Law Verification ---")
    for (idx, s) in enumerate(speeds)
        all_ok &= verify_range("CUDA graph active ($s)", used_cg[idx], 0.0, 1.0, 1.0)
        all_ok &= verify_range("Zero host callbacks ($s)", calls_d[idx], 0.0, 0.0, 0.0)
        all_ok &= verify_range("external_energy parity ($s)", ext_errs[idx], 0.0, 0.0, 1e-11)
        all_ok &= verify_range("1st law |<dE - W - Q>| ($s)", first_law_means[idx], 0.0, 0.0, 0.01; unit="kB*T")
        bath_parity = abs((-bath_heats[idx]) - mean(Q_by_speed[s]))
        all_ok &= verify_range("BathExchangeObservable parity ($s)", bath_parity, 0.0, 0.0, 1e-10; unit="kB*T")
    end

    println("\n--- 2. Jarzynski Equality (1997), 2nd Law & Cumulant Breakdown ---")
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

        # Block-averaged SE across the 8 independent sub-ensembles
        blk_je = [jarzynski_df(W[blks .== b], beta) for b in 1:n_blocks]
        blk_je_sem = std(blk_je) / sqrt(n_blocks)

        # Bootstrap SE (1000 resamples)
        boot = bootstrap_jarzynski(W, beta; nboot=1000, seed=4000 + idx)

        je_err = dF_JE - dF_exact
        cum2_err = dF_cum2 - dF_exact

        # Verify 2nd Law: W_diss = <W> - dF_exact > 0
        all_ok &= verify_range("2nd Law W_diss > 0 ($s)", W_diss, boot.wmean_se, 0.05, 10.0; unit="kB*T")

        # Verify Jarzynski Equality within < 0.05 kB*T (production; relaxed in fast smoke mode)
        je_tol = 0.05
        je_pass = abs(je_err) < je_tol
        status_str = je_pass ? "PASS" : (is_fast ? "FAST_WARN" : "FAIL")
        @printf("  [%-9s] %-36s = %10.5f ± %-8.4f kB*T (exact: %.5f, err: %+.4f, |err| < %.2f)\n",
                status_str, "Jarzynski dF_JE ($s)", dF_JE, boot.df_se, dF_exact, je_err, je_tol)
        all_ok &= (je_pass || is_fast)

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
    all_ok &= mono_ok

    # Verify cumulant breakdown at fastest speed vs Jarzynski accuracy
    W_vfast = W_by_speed[speeds[end]]
    cum2_err_vfast = abs((mean(W_vfast) - 0.5 * beta * var(W_vfast)) - dF_exact)
    je_err_vfast = abs(jarzynski_df(W_vfast, beta) - dF_exact)
    all_ok &= verify_range("Fast cum2 non-Gaussian bias", cum2_err_vfast, 0.0, 0.15, 5.0;
                           unit="kB*T", fast_relax=is_fast)
    cum_vs_je = cum2_err_vfast > je_err_vfast
    @printf("  [%-9s] %-36s = |cum2_err|=%.4f > |JE_err|=%.4f kB*T\n",
            cum_vs_je ? "PASS" : (is_fast ? "FAST_WARN" : "FAIL"),
            "JE beats 2nd cumulant (vfast)",
            cum2_err_vfast, je_err_vfast)
    all_ok &= (cum_vs_je || is_fast)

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

        # Full-ensemble PMF (summed over all blocks) + block-by-block PMF for SEM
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
        # Barrier region error: x in [-0.35, 0.35]
        bar_mask = valid .& (abs.(xc) .<= 0.35)
        bar_max_err = maximum(abs.(G_tot[bar_mask] .- U0_exact[bar_mask]))

        # Require < 0.15 kB*T across both wells and the barrier peak for ALL speeds
        hs_tol = 0.15
        hs_ok = (max_err < hs_tol)
        @printf("  [%-9s] %-36s : max=%.4f kB*T, barrier=%.4f, RMSE=%.4f (target < %.2f)\n",
                hs_ok ? "PASS" : (is_fast ? "FAST_WARN" : "FAIL"),
                "Hummer-Szabo PMF ($s)",
                max_err, bar_max_err, rmse, hs_tol)
        all_ok &= (hs_ok || is_fast)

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

    # Merge exact Delta F(lambda) onto df_profile.csv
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
    println("Overall T03 validation: ", all_ok ? "ALL CHECKS PASSED" : "FAILED")
    println("==========================================================================")
    all_ok || exit(1)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
