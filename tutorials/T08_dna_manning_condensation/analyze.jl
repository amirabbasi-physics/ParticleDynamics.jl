#!/usr/bin/env julia
# ==============================================================================
# Tutorial T08 Quantitative Analysis & Manning / Poisson-Boltzmann Verification
# ==============================================================================
# Pure-Julia stdlib analysis solving the exact analytical Fuoss-Katchalsky-
# Lifson / Deserno-Holm-May (2000) cylindrical Poisson-Boltzmann (PB) cell
# model (both trigonometric Branch A for xi_eff > xi_c and hyperbolic Branch B
# for sub-critical xi_eff < xi_c) and verifying:
#   1. Software/API & engine integrity (separated via `verify_check`):
#      - FreezeGroup rod immobility (max |dr_rod| == 0)
#      - C2-ESP + CompactFFT active & measured relative force error <= 5e-4
#      - ClusterPairList(:fixed64) deterministic accumulation active
#      - BAOAB canonical temperature control on mobile counterions
#      - net_charge=:error rejects charged rod; net_charge=:background matches
#        analytical background energy U_bg with zero NaNs
#   2. Case 1 — Primitive Rod Monovalent (z = +1, xi = 4.2, DNA-like linear charge density):
#      - P(r) matches PB over [r0, Lx/2] (RMSE < 0.04) with WCA steric depletion near contact
#      - P(R_M) reproduces Manning fraction f_M = 1 - 1/xi = 0.762 (0.72-0.80)
#   3. Case 2 — Primitive Rod Divalent (z = +2, z*xi = 8.4, strong coupling Xi = 35.3):
#      - Higher Manning condensation P(R_M) >= 0.88 (PB: 1 - 1/(2*xi) = 0.881)
#      - Correlation-driven over-condensation beyond mean-field PB near the rod:
#        P_MD(r) > P_PB(r) for r in [1.2, 3.0] sigma (Deserno, Holm & May 2000)
#   4. Case 3 — Sub-critical weak-charge control (xi = 0.5 < 1):
#      - Matches exact hyperbolic Branch B PB curve (RMSE < 0.04)
#      - Zero Manning condensation / no inflection point (convex in ln r)
#   5. Case 4 — Partial neutralization with net_charge=:background:
#      - Stable finite dynamics, exact U_bg, enhanced condensation of available
#        explicit counterions when jellium replaces 50% of counterions
# ==============================================================================

include(joinpath(@__DIR__, "..", "_common.jl"))

# ------------------------------------------------------------------------------
# Exact Analytical Cylindrical Poisson-Boltzmann Cell Model
# (Fuoss, Katchalsky & Lifson 1951; Deserno, Holm & May 2000, Macromolecules 33:199)
# ------------------------------------------------------------------------------

struct PBCellSolution
    xi_eff::Float64
    r0::Float64
    R::Float64
    branch::Symbol          # :trig (xi_eff > xi_c), :crit (== xi_c), :hyp (< xi_c)
    gamma::Float64          # real gamma > 0 (trig) or gamma_tilde > 0 (hyp)
    R_M::Float64            # Deserno-Holm-May inflection radius (NaN if xi_eff <= 1)
    f_manning::Float64      # 1 - 1/xi_eff (0.0 if xi_eff <= 1)
    osmotic_phi::Float64    # Fuoss-Katchalsky-Lifson osmotic coefficient
end

"""Solve the exact 1-parameter cylindrical PB cell-model equation to 1e-14 accuracy."""
function solve_pb_cell(xi_eff::Float64, r0::Float64, R::Float64)::PBCellSolution
    ln_ratio = log(R / r0)
    xi_c = ln_ratio / (1.0 + ln_ratio)

    if xi_eff > xi_c + 1e-12
        # Branch A (trigonometric): gamma * ln(R/r0) = atan((xi_eff - 1)/gamma) + atan(1/gamma)
        f_trig(g) = g * ln_ratio - (atan((xi_eff - 1.0) / g) + atan(1.0 / g))
        lo = 1e-12
        hi = 1.0
        while f_trig(hi) < 0.0
            hi *= 2.0
        end
        for _ in 1:120
            mid = 0.5 * (lo + hi)
            if f_trig(mid) > 0.0
                hi = mid
            else
                lo = mid
            end
        end
        gam = 0.5 * (lo + hi)
        R_M = xi_eff > 1.0 ? R * exp(-atan(1.0 / gam) / gam) : NaN
        f_M = xi_eff > 1.0 ? (1.0 - 1.0 / xi_eff) : 0.0
        phi = (1.0 + gam * gam) / (2.0 * xi_eff)
        return PBCellSolution(xi_eff, r0, R, :trig, gam, R_M, f_M, phi)
    elseif xi_eff < xi_c - 1e-12
        # Branch B (hyperbolic, sub-critical):
        # gamma_t * ln(R/r0) = atanh(gamma_t / (1 - xi_eff)) - atanh(gamma_t)
        a = 1.0 - xi_eff
        f_hyp(gt) = gt * ln_ratio - (atanh(gt / a) - atanh(gt))
        # f_hyp(0+) > 0 since ln(R/r0) > xi_eff/(1 - xi_eff); f_hyp(a-) -> -Inf
        lo = 1e-12 * a
        hi = a * (1.0 - 1e-14)
        for _ in 1:120
            mid = 0.5 * (lo + hi)
            if f_hyp(mid) > 0.0
                lo = mid
            else
                hi = mid
            end
        end
        gt = 0.5 * (lo + hi)
        phi = (1.0 - gt * gt) / (2.0 * xi_eff)
        return PBCellSolution(xi_eff, r0, R, :hyp, gt, NaN, 0.0, phi)
    else
        # Exact critical limit gamma -> 0
        phi = 1.0 / (2.0 * xi_eff)
        return PBCellSolution(xi_eff, r0, R, :crit, 0.0, NaN, 0.0, phi)
    end
end

"""Exact analytical integrated counterion charge fraction P_PB(r) in [r0, R]."""
function pb_P(sol::PBCellSolution, r::Float64)::Float64
    r <= sol.r0 && return 0.0
    r >= sol.R  && return 1.0
    if sol.branch === :trig
        g = sol.gamma
        # gamma * ln(r / R_M) = atan(1/g) - g * ln(R / r)  (valid even when xi_eff <= 1)
        arg = atan(1.0 / g) - g * log(sol.R / r)
        return 1.0 - 1.0 / sol.xi_eff + (g / sol.xi_eff) * tan(arg)
    elseif sol.branch === :hyp
        gt = sol.gamma
        theta = atanh(gt) + gt * log(sol.R / r)
        return 1.0 - 1.0 / sol.xi_eff + (gt / sol.xi_eff) / tanh(theta)
    else
        return 1.0 - 1.0 / sol.xi_eff + 1.0 / (sol.xi_eff * (1.0 + log(sol.R / r)))
    end
end

"""Exact analytical cylindrical counterion number density n_PB(r) for valency z and Bjerrum length l_B."""
function pb_n(sol::PBCellSolution, r::Float64, z::Float64, l_B::Float64)::Float64
    (r < sol.r0 || r > sol.R) && return 0.0
    pref = 1.0 / (2.0 * pi * z * z * l_B * r * r)
    if sol.branch === :trig
        g = sol.gamma
        arg = atan(1.0 / g) - g * log(sol.R / r)
        c = cos(arg)
        return pref * (g * g) / (c * c)
    elseif sol.branch === :hyp
        gt = sol.gamma
        theta = atanh(gt) + gt * log(sol.R / r)
        s = sinh(theta)
        return pref * (gt * gt) / (s * s)
    else
        d = 1.0 + log(sol.R / r)
        return pref / (d * d)
    end
end

"""Exact uniform ideal-gas cumulative fraction in the cylindrical cell [r0, R]."""
ideal_P(r::Float64, r0::Float64, R::Float64) =
    r <= r0 ? 0.0 : (r >= R ? 1.0 : (r * r - r0 * r0) / (R * R - r0 * r0))

# ------------------------------------------------------------------------------
# Interpolation & block-stat helpers
# ------------------------------------------------------------------------------

function read_metadata(path::AbstractString)
    cols = read_csv_columns(path)
    return Dict(k => v for (k, v) in zip(cols["key"], cols["value"]))
end

"""Linearly interpolate a cumulative radial curve `y(r)` at query radius `rq`."""
function interp_at(rs::AbstractVector{Float64}, ys::AbstractVector{Float64}, rq::Float64)::Float64
    rq <= rs[1] && return ys[1]
    rq >= rs[end] && return ys[end]
    idx = searchsortedlast(rs, rq)
    idx == length(rs) && return ys[end]
    t = (rq - rs[idx]) / (rs[idx + 1] - rs[idx])
    return (1.0 - t) * ys[idx] + t * ys[idx + 1]
end

"""Evaluate `P(rq)` across all blocks and return `(; mean, sem)`."""
function block_P_at(r_hi::Vector{Float64}, P_blks::Matrix{Float64}, rq::Float64)
    nb = size(P_blks, 2)
    vals = [interp_at(r_hi, @view(P_blks[:, b]), rq) for b in 1:nb]
    return (; mean=mean(vals), sem=(nb > 1 ? std(vals) / sqrt(nb) : 0.0))
end

# ------------------------------------------------------------------------------
# Main analysis
# ------------------------------------------------------------------------------

function main()
    out_dir = tutorial_out_dir(@__DIR__)
    meta = read_metadata(joinpath(out_dir, "metadata.csv"))
    fast = tutorial_fast() || (get(meta, "fast_mode", "0") == "1")

    r0      = parse(Float64, meta["r0"])
    R_cell  = parse(Float64, meta["R_cell"])
    R_inscr = parse(Float64, meta["R_inscr"])
    nblocks = parse(Int, meta["nblocks"])
    kT      = parse(Float64, meta["kT"])
    esp_err = parse(Float64, meta["esp_rel_force_err"])
    cfft_ok = parse(Int, meta["compact_fft_active"])
    guard_ok = parse(Int, meta["net_charge_guard_rejected"])

    cs = read_csv_columns(joinpath(out_dir, "case_summary.csv"))
    case_ids = cs["case_id"]
    labels   = cs["label"]
    z_ions   = col_f64(cs, "z_ion")
    q_rods   = col_f64(cs, "q_rod")
    n_rods   = parse.(Int, cs["n_rod"])
    n_ions   = parse.(Int, cs["n_ion"])
    l_Bs     = col_f64(cs, "l_B")
    xis      = col_f64(cs, "xi")
    xi_effs  = col_f64(cs, "xi_eff")
    Xis      = col_f64(cs, "Xi_coupling")
    net_chgs = cs["net_charge"]
    Q_nets   = col_f64(cs, "Q_net")
    u_bg_sol = col_f64(cs, "u_bg_solver")
    u_bg_ex  = col_f64(cs, "u_bg_exact")
    rod_disp = col_f64(cs, "rod_max_disp")
    nancnts  = parse.(Int, cs["nan_count"])
    cfft_cs  = parse.(Int, cs["compact_fft"])
    f64_cs   = parse.(Int, cs["fixed64"])

    # Independent re-verification of TableWriter thermodynamic CSVs
    T_means = Float64[]; T_sems = Float64[]
    U_means = Float64[]; U_sems = Float64[]
    for cid in case_ids
        tc = read_csv_columns(joinpath(out_dir, "thermo_$(cid).csv"))
        # TableWriter column naming: "<obs_name>.<field>"
        t_col = haskey(tc, "thermo_ion.temperature") ? col_f64(tc, "thermo_ion.temperature") : col_f64(tc, "temperature")
        u_col = haskey(tc, "thermo_all.potential_energy") ? col_f64(tc, "thermo_all.potential_energy") : col_f64(tc, "potential_energy")
        ts = block_stats(t_col; nblocks=nblocks)
        us = block_stats(u_col; nblocks=nblocks)
        push!(T_means, ts.mean); push!(T_sems, ts.sem)
        push!(U_means, us.mean); push!(U_sems, us.sem)
    end

    # Solve exact analytical PB cell model for each case
    pb_sols = [solve_pb_cell(xi_effs[i], r0, R_cell) for i in eachindex(case_ids)]
    idx_mono = only(findall(==("mono_bdna"), case_ids))
    idx_diva = only(findall(==("diva_bdna"), case_ids))
    idx_sub  = only(findall(==("subcrit_weak"), case_ids))
    idx_bg   = only(findall(==("bg_partial"), case_ids))

    R_M_mono = pb_sols[idx_mono].R_M
    R_M_diva = pb_sols[idx_diva].R_M

    # Parse radial profiles and compute quantitative PB / correlation metrics per case
    curve_rows = Vector{Vector{String}}()
    metric_rows = Vector{Vector{String}}()
    metrics = Dict{String,NamedTuple}()

    for i in eachindex(case_ids)
        cid = case_ids[i]
        sol = pb_sols[i]
        rc = read_csv_columns(joinpath(out_dir, "radial_$(cid).csv"))
        r_lo  = col_f64(rc, "r_lo")
        r_mid = col_f64(rc, "r_mid")
        r_hi  = col_f64(rc, "r_hi")
        nb_r  = length(r_hi)

        P_blks = hcat([col_f64(rc, "P_blk_$(b)") for b in 1:nblocks]...)
        n_blks = hcat([col_f64(rc, "n_blk_$(b)") for b in 1:nblocks]...)

        P_mean = [mean(@view P_blks[k, :]) for k in 1:nb_r]
        P_sem  = [std(@view P_blks[k, :]) / sqrt(nblocks) for k in 1:nb_r]
        n_mean = [all(isfinite, @view n_blks[k, :]) ? mean(@view n_blks[k, :]) : NaN for k in 1:nb_r]
        n_sem  = [all(isfinite, @view n_blks[k, :]) ? std(@view n_blks[k, :]) / sqrt(nblocks) : NaN for k in 1:nb_r]

        P_pb_hi  = [pb_P(sol, r) for r in r_hi]
        n_pb_mid = [pb_n(sol, r, z_ions[i], l_Bs[i]) for r in r_mid]
        P_id_hi  = [ideal_P(r, r0, R_cell) for r in r_hi]

        # Evaluation window r in [r0, Lx/2]
        mask_fit = (r_hi .>= r0 - 1e-9) .& (r_hi .<= R_inscr + 1e-9)
        rmse_blks = [sqrt(mean((P_blks[mask_fit, b] .- P_pb_hi[mask_fit]) .^ 2)) for b in 1:nblocks]
        rmse_mean = sqrt(mean((P_mean[mask_fit] .- P_pb_hi[mask_fit]) .^ 2))
        rmse_sem  = std(rmse_blks) / sqrt(nblocks)

        # Near-rod correlation / steric-crowding window r in [1.2, 3.0] sigma
        mask_near = (r_hi .>= 1.2 - 1e-9) .& (r_hi .<= 3.0 + 1e-9)
        dP_near_blks = [mean(P_blks[mask_near, b] .- P_pb_hi[mask_near]) for b in 1:nblocks]
        dP_near_mean = mean(dP_near_blks)
        dP_near_sem  = std(dP_near_blks) / sqrt(nblocks)
        dP_vec = P_mean .- P_pb_hi
        near_indices = findall(mask_near)
        peak_idx_rel = argmax(dP_vec[mask_near])
        peak_idx = near_indices[peak_idx_rel]
        dP_peak_mean = dP_vec[peak_idx]
        dP_peak_sem  = P_sem[peak_idx]
        dP_peak_r    = r_hi[peak_idx]
        # Minimum (most negative) near-contact deviation (captures WCA finite-ion excluded-volume depletion)
        mask_contact = (r_hi .>= r0 - 1e-9) .& (r_hi .<= 3.0 + 1e-9)
        contact_indices = findall(mask_contact)
        min_idx = contact_indices[argmin(dP_vec[mask_contact])]
        dP_min_mean = dP_vec[min_idx]
        dP_min_sem  = P_sem[min_idx]
        dP_min_r    = r_hi[min_idx]

        # P(R_M) evaluated at the case's own inflection radius (or R_M_mono for sub-critical / bg)
        r_eval = isfinite(sol.R_M) ? sol.R_M : R_M_mono
        P_RM_st = block_P_at(r_hi, P_blks, r_eval)
        P_RM_mono_st = block_P_at(r_hi, P_blks, R_M_mono)
        P_pb_eval = pb_P(sol, r_eval)

        # Log-derivative slope ratio outer vs inner to test convexity (no inflection) on sub-critical
        # Inner [1.5, 4.0] vs outer [5.0, 12.0] in ln(r)
        slope_in_blks = [(interp_at(r_hi, @view(P_blks[:, b]), 4.0) - interp_at(r_hi, @view(P_blks[:, b]), 1.5)) / log(4.0 / 1.5)
                         for b in 1:nblocks]
        slope_out_blks = [(interp_at(r_hi, @view(P_blks[:, b]), 12.0) - interp_at(r_hi, @view(P_blks[:, b]), 5.0)) / log(12.0 / 5.0)
                          for b in 1:nblocks]
        slope_ratio_blks = slope_out_blks ./ max.(1e-9, slope_in_blks)
        slope_ratio_mean = mean(slope_ratio_blks)
        slope_ratio_sem  = std(slope_ratio_blks) / sqrt(nblocks)

        # Available explicit fraction (equals 2 * P_rod for Case 4 partial neutralization)
        avail_scale = (n_rods[i] * abs(q_rods[i])) / (n_ions[i] * z_ions[i])
        P_avail_RM_mean = P_RM_mono_st.mean * avail_scale
        P_avail_RM_sem  = P_RM_mono_st.sem  * avail_scale

        metrics[cid] = (;
            sol, rmse_mean, rmse_sem,
            dP_near_mean, dP_near_sem,
            dP_peak_mean, dP_peak_sem, dP_peak_r,
            dP_min_mean, dP_min_sem, dP_min_r,
            r_eval, P_RM_mean=P_RM_st.mean, P_RM_sem=P_RM_st.sem, P_pb_eval,
            P_RM_mono_mean=P_RM_mono_st.mean, P_RM_mono_sem=P_RM_mono_st.sem,
            P_avail_RM_mean, P_avail_RM_sem,
            slope_ratio_mean, slope_ratio_sem,
        )

        # Append radial curve rows for plotting (up to inscribed radius R_inscr)
        for k in 1:nb_r
            r_hi[k] <= R_inscr + 1e-9 || continue
            push!(curve_rows, String[
                cid,
                @sprintf("%.6f", r_mid[k]),
                @sprintf("%.6f", r_hi[k]),
                @sprintf("%.6f", r_hi[k] > 0 ? log(r_hi[k] / r0) : NaN),
                @sprintf("%.8f", P_mean[k]),
                @sprintf("%.8f", P_sem[k]),
                @sprintf("%.8f", P_pb_hi[k]),
                @sprintf("%.8f", P_mean[k] - P_pb_hi[k]),
                @sprintf("%.8f", P_id_hi[k]),
                isfinite(n_mean[k]) ? @sprintf("%.8e", n_mean[k]) : "NaN",
                isfinite(n_sem[k])  ? @sprintf("%.8e", n_sem[k])  : "NaN",
                @sprintf("%.8e", n_pb_mid[k]),
            ])
        end

        push!(metric_rows, String[
            cid, labels[i],
            @sprintf("%.1f", z_ions[i]), @sprintf("%.2f", q_rods[i]),
            string(n_ions[i]), @sprintf("%.2f", l_Bs[i]),
            @sprintf("%.3f", xis[i]), @sprintf("%.3f", xi_effs[i]), @sprintf("%.2f", Xis[i]),
            net_chgs[i], @sprintf("%.1f", Q_nets[i]),
            String(sol.branch), @sprintf("%.6f", sol.gamma),
            isfinite(sol.R_M) ? @sprintf("%.6f", sol.R_M) : "NaN",
            @sprintf("%.6f", sol.f_manning),
            @sprintf("%.6f", P_RM_st.mean), @sprintf("%.6f", P_RM_st.sem),
            @sprintf("%.6f", P_pb_eval),
            @sprintf("%.6f", rmse_mean), @sprintf("%.6f", rmse_sem),
            @sprintf("%.6f", dP_near_mean), @sprintf("%.6f", dP_near_sem),
            @sprintf("%.6f", dP_peak_mean), @sprintf("%.6f", dP_peak_sem), @sprintf("%.4f", dP_peak_r),
            @sprintf("%.6f", P_avail_RM_mean), @sprintf("%.6f", P_avail_RM_sem),
            @sprintf("%.6f", T_means[i]), @sprintf("%.6f", T_sems[i]),
            @sprintf("%.4f", U_means[i]), @sprintf("%.4f", U_sems[i]),
            @sprintf("%.8f", u_bg_sol[i]), @sprintf("%.8f", u_bg_ex[i]),
            @sprintf("%.4e", rod_disp[i]), string(nancnts[i]),
        ])
    end

    # Write plot-ready summary CSVs
    write_csv(
        joinpath(out_dir, "summary_curves.csv"),
        ["case_id", "r_mid", "r_hi", "ln_r_r0", "P_md", "P_sem", "P_pb", "dP_corr", "P_ideal", "n_md", "n_sem", "n_pb"],
        curve_rows,
    )
    write_csv(
        joinpath(out_dir, "summary_metrics.csv"),
        [
            "case_id", "label", "z_ion", "q_rod", "n_ion", "l_B",
            "xi", "xi_eff", "Xi_coupling", "net_charge", "Q_net",
            "pb_branch", "pb_gamma", "R_M", "f_manning",
            "P_RM_mean", "P_RM_sem", "P_pb_eval",
            "rmse_mean", "rmse_sem",
            "dP_near_mean", "dP_near_sem", "dP_peak_mean", "dP_peak_sem", "dP_peak_r",
            "P_avail_RM_mean", "P_avail_RM_sem",
            "T_mean", "T_sem", "U_mean", "U_sem",
            "u_bg_solver", "u_bg_exact", "rod_max_disp", "nan_count",
        ],
        metric_rows,
    )

    # Print formatted quantitative report
    println("==============================================================================")
    println("Tutorial T08 Quantitative Analysis (mode=", fast ? "FAST" : "PRODUCTION", ")")
    @printf("  WS cell: R = %.4f sigma, r0 = %.2f sigma, ln(R/r0) = %.4f, R_inscr = %.1f sigma\n",
            R_cell, r0, log(R_cell / r0), R_inscr)
    @printf("  C2-ESP : mesh = (%s, %s, %s), P = %s, rel_err = %.2e, CompactFFT = %d\n",
            meta["esp_mesh_x"], meta["esp_mesh_y"], meta["esp_mesh_z"],
            meta["esp_order"], esp_err, cfft_ok)
    println("==============================================================================")
    println("\n| Case | z | ξ_eff | Ξ | PB branch (γ) | R_M (σ) | P_MD(R_M) | f_Manning | RMSE vs PB | ΔP_[1.2,3] | T*_ion |")
    println("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|")
    for i in eachindex(case_ids)
        cid = case_ids[i]
        m = metrics[cid]
        rm_str = isfinite(m.sol.R_M) ? @sprintf("%5.2f", m.sol.R_M) : " none"
        fm_str = isfinite(m.sol.R_M) ? @sprintf("%.4f", m.sol.f_manning) : "  0.000"
        @printf("| %-12s | %+2.0f | %4.2f | %5.1f | %-4s (%.4f) | %5s | %.4f±%.4f | %7s | %.4f±%.4f | %+.4f±%.4f | %.4f±%.4f |\n",
                cid, z_ions[i], xi_effs[i], Xis[i], String(m.sol.branch), m.sol.gamma,
                rm_str, m.P_RM_mean, m.P_RM_sem, fm_str,
                m.rmse_mean, m.rmse_sem, m.dP_near_mean, m.dP_near_sem,
                T_means[i], T_sems[i])
    end

    # --------------------------------------------------------------------------
    # Software/API Checks, Physical Diagnostics, and Physical Validation
    # --------------------------------------------------------------------------
    println("\n--- Software/API & Engine Integrity Checks ---")
    checks_ok = true
    phys_ok   = true

    m_mono = metrics["mono_bdna"]
    m_diva = metrics["diva_bdna"]
    m_sub  = metrics["subcrit_weak"]
    m_bg   = metrics["bg_partial"]

    # 1. Software/API & Engine Integrity (separated from physical validation)
    if isfinite(esp_err)
        checks_ok &= verify_check("C2-ESP ion rel. force error vs F64", esp_err <= 5.0e-4,
                                  @sprintf("%.2e <= 5.0e-4", esp_err))
    else
        println("  [INFO      ] C2-ESP F64 reference audit skipped in TUTORIAL_FAST mode")
    end
    checks_ok &= verify_check("CompactFFT active across cases", sum(cfft_cs) == 4, "$(sum(cfft_cs))/4")
    checks_ok &= verify_check("ClusterPairList(:fixed64) active", sum(f64_cs) == 4, "$(sum(f64_cs))/4")
    checks_ok &= verify_check("FreezeGroup max |dr_rod| == 0", maximum(rod_disp) == 0.0,
                              @sprintf("max|dr_rod| = %.2e sigma", maximum(rod_disp)))
    checks_ok &= verify_check("Zero NaN coordinates/forces", sum(nancnts) == 0, "NaNs = $(sum(nancnts))")
    checks_ok &= verify_check("net_charge=:error guard rejected", guard_ok == 1, "guard_ok = $(guard_ok)")
    ubg_err = abs(u_bg_sol[idx_bg] - u_bg_ex[idx_bg])
    checks_ok &= verify_check("net_charge=:background |dU_bg|", ubg_err <= 1.0e-4 && u_bg_sol[idx_bg] < -0.1,
                              @sprintf("U_bg=%.6f, |dU_bg|=%.2e", u_bg_sol[idx_bg], ubg_err))
    report_diagnostic("Max |T*_ion - 1.0| (BAOAB)", maximum(abs.(T_means .- kT)), maximum(T_sems))

    println("\n--- Physical Validation vs. Cylindrical PB & Manning Theory ---")

    # 2. Case 1 — Primitive Rod Monovalent (z = +1, xi = 4.2): Manning & PB agreement + steric depletion
    phys_ok &= verify_range("Mono PB RMSE(P_MD, P_PB) [r0,Lx/2]", m_mono.rmse_mean, m_mono.rmse_sem, 0.0, 0.04; fast_relax=fast)
    phys_ok &= verify_range("Mono Manning fraction P(R_M)", m_mono.P_RM_mean, m_mono.P_RM_sem, 0.72, 0.80; fast_relax=fast)
    mono_dP_z = m_mono.dP_near_sem > 0 ? m_mono.dP_near_mean / m_mono.dP_near_sem : 0.0
    report_diagnostic("Mono steric depletion <dP>_[1.2,3]", m_mono.dP_near_mean, m_mono.dP_near_sem;
                      note=@sprintf("%.1fσ vs point-ion PB; min %+.4f±%.4f at r=%.2fσ (WCA excluded volume)",
                                    mono_dP_z, m_mono.dP_min_mean, m_mono.dP_min_sem, m_mono.dP_min_r))

    # 3. Case 2 — Primitive Rod Divalent (z = +2, z*xi = 8.4): Stronger condensation & correlation excess
    phys_ok &= verify_range("Diva Manning fraction P(R_M)", m_diva.P_RM_mean, m_diva.P_RM_sem, 0.88, 0.99; fast_relax=fast)
    phys_ok &= verify_range("Diva > Mono condensation gap",
                            m_diva.P_RM_mean - m_mono.P_RM_mean,
                            hypot(m_diva.P_RM_sem, m_mono.P_RM_sem), 0.08, 0.30; fast_relax=fast)
    phys_ok &= verify_range("Diva over-condensation <dP>_[1.2,3]", m_diva.dP_near_mean, m_diva.dP_near_sem, 0.02, 0.30; fast_relax=fast)
    phys_ok &= verify_range("Diva peak excess max dP_[1.2,3]", m_diva.dP_peak_mean, m_diva.dP_peak_sem, 0.04, 0.40; fast_relax=fast)

    # 4. Case 3 — Sub-critical weak rod (xi = 0.5 < 1): Branch B PB match & zero condensation
    phys_ok &= verify_range("Subcrit PB RMSE(P_MD, P_PB) [r0,Lx/2]", m_sub.rmse_mean, m_sub.rmse_sem, 0.0, 0.04; fast_relax=fast)
    phys_ok &= verify_consistent("Subcrit P(R_M^mono) vs Branch B PB", m_sub.P_RM_mono_mean, m_sub.P_RM_mono_sem,
                                 m_sub.P_pb_eval; zmax=2.5, fast_relax=fast)
    phys_ok &= verify_range("Subcrit convex slope ratio out/in", m_sub.slope_ratio_mean, m_sub.slope_ratio_sem, 1.5, 10.0; fast_relax=fast)

    # 5. Case 4 — Partial neutralization in uniform jellium background
    phys_ok &= verify_range("BG explicit avail. fraction at R_M", m_bg.P_avail_RM_mean, m_bg.P_avail_RM_sem, 0.84, 1.00; fast_relax=fast)

    println("==============================================================================")
    @printf("  Software/API checks : %s\n", checks_ok ? "PASS" : "FAIL")
    @printf("  Physical validation : %s\n", phys_ok ? "PASS" : "FAIL")
    if checks_ok && phys_ok
        println("OVERALL T08 VALIDATION: PASS")
        exit(0)
    else
        println("OVERALL T08 VALIDATION: FAIL")
        exit(1)
    end
end

main()
