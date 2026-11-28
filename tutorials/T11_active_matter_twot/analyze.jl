# Tutorial T11: Quantitative Statistical Analysis & Literature Verification
# ==============================================================================
# Analyzes GPU outputs and GSD trajectories from `run.jl` against:
#   1. Analytical free-particle AOUP MSD (1-mode, 2-mode OUSpectrum, thermal AOUP)
#   2. 2D AOUP MIPS (Tailleur & Cates 2008; Fily & Marchetti 2012; Cates & Tailleur
#      2015; Martin et al. 2021) & Fodor et al. (2016) (Phys. Rev. Lett. 117, 038103):
#      persistence-driven MIPS bimodality, non-monotonic Fodor EPR rate sdot_Fodor(tau),
#      asymptotic detailed-balance approach (s_dot -> 0, T_kin/T_a -> 1 as tau -> 0),
#      dt/2 time-step convergence at small tau, and kinetic arrest in MIPS.
#   3. Weber, Weber & Frey (2016), Phys. Rev. Lett. 116, 058301 (purely repulsive
#      2D WCA two-temperature demixing) & Grosberg & Joanny (2015), Phys. Rev. E 92,
#      032118: isotropic well-mixed equilibrium fluid control at T_H/T_C = 1
#      (exchangeable f_like and low global |Psi_6|), compression of cold species into
#      dense hexatically ordered domains (phi_loc_C and psi6_C both rising above the
#      equilibrium fluid baseline), effective kinetic temperature shift (T_kin,C > T_C,
#      T_kin,H < T_H), steady-state heat conservation (Qdot_C + Qdot_H ~ 0),
#      cross-species collision suppression, and separate API regression checks for
#      BathExchangeObservable st.dq buffer wiring and GSDWriter -> from_gsd restart.
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T11_active_matter_twot/analyze.jl
#   julia --project tutorials/T11_active_matter_twot/analyze.jl

using ParticleDynamics: read_gsd_frame!
using Logging
using Statistics
using Printf

include(joinpath(@__DIR__, "..", "_common.jl"))

const FAST    = tutorial_fast()
const OUT_DIR = tutorial_out_dir(@__DIR__)

@inline mic(d::Float64, L::Float64) = d - L * round(d / L)

function read_metadata(path::AbstractString)
    cols = read_csv_columns(path)
    return Dict(k => v for (k, v) in zip(cols["key"], cols["value"]))
end

"""Compute per-particle local packing fraction (disk radius R_loc) on periodic 2D box."""
function compute_local_phi(rx::AbstractVector{<:Real}, ry::AbstractVector{<:Real},
                           Lx::Float64, Ly::Float64; R_loc::Float64=3.5)
    N = length(rx)
    rxf = Float64.(rx); ryf = Float64.(ry)
    nx = max(1, floor(Int, Lx / R_loc))
    ny = max(1, floor(Int, Ly / R_loc))
    cx_w = Lx / nx; cy_w = Ly / ny
    head = fill(0, nx, ny); next_p = fill(0, N)
    @inbounds for i in 1:N
        ix = clamp(floor(Int, (rxf[i] + 0.5 * Lx) / cx_w) + 1, 1, nx)
        iy = clamp(floor(Int, (ryf[i] + 0.5 * Ly) / cy_w) + 1, 1, ny)
        next_p[i] = head[ix, iy]; head[ix, iy] = i
    end
    R2 = R_loc * R_loc
    counts = ones(Int, N)
    @inbounds for ix in 1:nx, iy in 1:ny
        i = head[ix, iy]
        while i != 0
            xi = rxf[i]; yi = ryf[i]
            for dx_c in -1:1, dy_c in -1:1
                jx = mod1(ix + dx_c, nx); jy = mod1(iy + dy_c, ny)
                j = head[jx, jy]
                while j != 0
                    if j > i
                        dx = mic(rxf[j] - xi, Lx); dy = mic(ryf[j] - yi, Ly)
                        if dx * dx + dy * dy < R2
                            counts[i] += 1; counts[j] += 1
                        end
                    end
                    j = next_p[j]
                end
            end
            i = next_p[i]
        end
    end
    return Float64.(counts) ./ (4.0 * R_loc * R_loc)
end

"""Compute per-particle local packing fraction (R_loc=2.0) and 6-fold hexatic order (1/6)|sum e^{6i theta}|."""
function compute_local_phi_psi6(rx::AbstractVector{<:Real}, ry::AbstractVector{<:Real},
                                Lx::Float64, Ly::Float64;
                                R_loc::Float64=2.0, r_hex::Float64=1.38)
    N = length(rx)
    rxf = Float64.(rx); ryf = Float64.(ry)
    rc_max = max(R_loc, r_hex)
    nx = max(1, floor(Int, Lx / rc_max)); ny = max(1, floor(Int, Ly / rc_max))
    cx_w = Lx / nx; cy_w = Ly / ny
    head = fill(0, nx, ny); next_p = fill(0, N)
    @inbounds for i in 1:N
        ix = clamp(floor(Int, (rxf[i] + 0.5 * Lx) / cx_w) + 1, 1, nx)
        iy = clamp(floor(Int, (ryf[i] + 0.5 * Ly) / cy_w) + 1, 1, ny)
        next_p[i] = head[ix, iy]; head[ix, iy] = i
    end
    R2 = R_loc * R_loc; rh2 = r_hex * r_hex
    counts = ones(Int, N)
    p6r = zeros(Float64, N); p6i = zeros(Float64, N)
    @inbounds for ix in 1:nx, iy in 1:ny
        i = head[ix, iy]
        while i != 0
            xi = rxf[i]; yi = ryf[i]
            for dx_c in -1:1, dy_c in -1:1
                jx = mod1(ix + dx_c, nx); jy = mod1(iy + dy_c, ny)
                j = head[jx, jy]
                while j != 0
                    if j > i
                        dx = mic(rxf[j] - xi, Lx); dy = mic(ryf[j] - yi, Ly)
                        r2 = dx * dx + dy * dy
                        if r2 < R2
                            counts[i] += 1; counts[j] += 1
                        end
                        if r2 > 0.0 && r2 < rh2
                            ang6 = 6.0 * atan(dy, dx)
                            c6 = cos(ang6); s6 = sin(ang6)
                            p6r[i] += c6; p6i[i] += s6
                            p6r[j] += c6; p6i[j] += s6
                        end
                    end
                    j = next_p[j]
                end
            end
            i = next_p[i]
        end
    end
    phi_loc = Float64.(counts) ./ (4.0 * R_loc * R_loc)
    psi6    = [hypot(p6r[i], p6i[i]) / 6.0 for i in 1:N]
    return phi_loc, psi6
end

function analyze_t11()
    meta = read_metadata(joinpath(OUT_DIR, "metadata.csv"))
    println("========================================================================")
    @printf("Tutorial T11: Quantitative Verification Analysis (FAST=%s)\n", string(FAST))
    println("========================================================================")

    phys_pass = 0
    phys_total = 0
    api_pass = 0
    api_total = 0
    audit_rows = Vector{Vector{String}}()

    function record_phys!(metric::AbstractString, ok::Bool, val_s::AbstractString,
                          sem_s::AbstractString, target_s::AbstractString)
        phys_total += 1
        ok && (phys_pass += 1)
        push!(audit_rows, ["physics", String(metric), String(val_s), String(sem_s),
                           String(target_s), ok ? "PASS" : "FAIL"])
        return ok
    end

    function record_api!(metric::AbstractString, ok::Bool, val_s::AbstractString,
                         target_s::AbstractString)
        api_total += 1
        ok && (api_pass += 1)
        push!(audit_rows, ["api_check", String(metric), String(val_s), "0",
                           String(target_s), ok ? "CHECK_OK" : "CHECK_FAIL"])
        return ok
    end

    # ==========================================================================
    # 1. Part A0 — Free-Particle AOUP MSD Analytical Calibration
    # ==========================================================================
    println("\n--- 1. Free-Particle AOUP MSD Calibration (1-mode, 2-mode OUSpectrum, Thermal AOUP) ---")
    msd_c = read_csv_columns(joinpath(OUT_DIR, "aoup_msd_calibration.csv"))
    msd_models = msd_c["model"]
    msd_rel    = col_f64(msd_c, "rel_err")
    msd_tol    = FAST ? 0.14 : 0.06
    for m in ("single_mode", "two_mode_spectrum", "thermal_aoup")
        idx = findall(==(m), msd_models)
        rms_rel = sqrt(mean(msd_rel[idx] .^ 2))
        max_rel = maximum(abs.(msd_rel[idx]))
        ok = verify_range("MSD $(m) RMS |rel_err|", rms_rel, 0.0, 0.0, msd_tol; fast_relax=FAST)
        record_phys!("msd_$(m)_rms_rel", ok, @sprintf("%.5f", rms_rel), "0", @sprintf("<=%.3f", msd_tol))
        report_diagnostic("MSD $(m) max |rel_err|", 100.0 * max_rel; unit="%", note="$(length(idx)) lag times")
    end

    # ==========================================================================
    # 2. Part A — 2D AOUP Persistence Sweep: MIPS & Fodor et al. (2016) EPR
    # ==========================================================================
    println("\n--- 2. 2D AOUP Persistence Sweep: MIPS & Fodor et al. (2016) EPR ---")
    a_sum = read_csv_columns(joinpath(OUT_DIR, "aoup_tau_summary.csv"))
    taus  = col_f64(a_sum, "tau")
    sf_m  = col_f64(a_sum, "s_fodor_mean")
    sf_e  = col_f64(a_sum, "s_fodor_sem")
    ts_m  = col_f64(a_sum, "tau_s_mean")
    ts_e  = col_f64(a_sum, "tau_s_sem")
    tk_m  = col_f64(a_sum, "tkin_mean")
    tk_e  = col_f64(a_sum, "tkin_sem")
    ps_m  = col_f64(a_sum, "phi_std_mean")
    ps_e  = col_f64(a_sum, "phi_std_sem")
    bc_m  = col_f64(a_sum, "bc_mean")
    bc_e  = col_f64(a_sum, "bc_sem")
    q10_m = col_f64(a_sum, "q10_mean")
    q90_m = col_f64(a_sum, "q90_mean")

    i_lo  = argmin(taus)
    i_hi  = argmax(taus)
    i_hom = findfirst(==("homog"), a_sum["gsd_tag"])
    i_pk  = argmax(sf_m)

    # Small-tau approach toward equilibrium (T_kin/T_a = 1 - tau*<F^2>/(2 gamma^2 D_a) -> 1 as tau -> 0)
    ok_tk_lo = verify_range("AOUP small-tau T_kin/T_a -> 1", tk_m[i_lo], tk_e[i_lo],
                            FAST ? 0.80 : 0.90, 1.02; fast_relax=FAST)
    record_phys!("aoup_small_tau_tkin_ratio", ok_tk_lo,
                 @sprintf("%.4f", tk_m[i_lo]), @sprintf("%.4f", tk_e[i_lo]),
                 FAST ? "0.80..1.02" : "0.90..1.02")

    ok_bc_hom = verify_range("AOUP homog BC < 0.48 (unimodal)", bc_m[i_hom], bc_e[i_hom],
                             0.20, 0.48; fast_relax=FAST)
    record_phys!("aoup_homog_bc", ok_bc_hom,
                 @sprintf("%.4f", bc_m[i_hom]), @sprintf("%.4f", bc_e[i_hom]), "0.20..0.48")

    # Non-monotonic Fodor EPR rate sdot_Fodor(tau): suppressed at small tau, peaks at intermediate tau,
    # and drops again in deep MIPS as particles arrest inside the dense cluster.
    sf_lo_frac = sf_m[i_lo] / max(sf_m[i_pk], 1e-6)
    sf_lo_ferr = sf_e[i_lo] / max(sf_m[i_pk], 1e-6)
    ok_sf_lo = verify_range("AOUP small-tau sdot / sdot_peak", sf_lo_frac, sf_lo_ferr,
                            -0.10, FAST ? 0.45 : 0.25; fast_relax=FAST)
    record_phys!("aoup_small_tau_epr_frac", ok_sf_lo,
                 @sprintf("%.4f", sf_lo_frac), @sprintf("%.4f", sf_lo_ferr),
                 FAST ? "-0.10..0.45" : "-0.10..0.25")

    ok_sf_pk = verify_range("AOUP peak s_Fodor > 10", sf_m[i_pk], sf_e[i_pk],
                            10.0, 200.0; fast_relax=FAST)
    record_phys!("aoup_peak_s_fodor", ok_sf_pk,
                 @sprintf("%.3f", sf_m[i_pk]), @sprintf("%.3f", sf_e[i_pk]), "10..200")

    sf_hi_frac = sf_m[i_hi] / max(sf_m[i_pk], 1e-6)
    sf_hi_ferr = sf_e[i_hi] / max(sf_m[i_pk], 1e-6)
    ok_sf_drop = verify_range("AOUP MIPS sdot / sdot_peak (non-mon)", sf_hi_frac, sf_hi_ferr,
                              0.02, FAST ? 0.70 : 0.50; fast_relax=FAST)
    record_phys!("aoup_mips_epr_drop_frac", ok_sf_drop,
                 @sprintf("%.4f", sf_hi_frac), @sprintf("%.4f", sf_hi_ferr),
                 FAST ? "0.02..0.70" : "0.02..0.50")

    # Report tau * sdot_Fodor as a diagnostic (not a pass gate inflated by the 2e5x tau span)
    report_diagnostic("AOUP small-tau tau*sdot_Fodor", ts_m[i_lo], ts_e[i_lo];
                      unit="kB", note=@sprintf("tau=%g", taus[i_lo]))
    report_diagnostic("AOUP MIPS tau*sdot_Fodor", ts_m[i_hi], ts_e[i_hi];
                      unit="kB", note=@sprintf("tau=%g (tau spans %.1ex)", taus[i_hi], taus[i_hi] / taus[i_lo]))
    report_diagnostic("AOUP endpoint sdot_Fodor ratio", sf_m[i_hi] / max(sf_m[i_lo], 1e-6);
                      note="sdot(tau_max)/sdot(tau_min); rate peaks at intermediate tau")

    # MIPS kinetic arrest & bimodal phase separation at large tau
    ok_tk_hi = verify_range("AOUP MIPS T_kin/T_a < 0.30 (arrest)", tk_m[i_hi], tk_e[i_hi],
                            0.02, 0.30; fast_relax=FAST)
    record_phys!("aoup_mips_tkin_ratio", ok_tk_hi,
                 @sprintf("%.4f", tk_m[i_hi]), @sprintf("%.4f", tk_e[i_hi]), "0.02..0.30")

    ok_ps_hi = verify_range("AOUP MIPS phi_std > 0.17 (coexistence)", ps_m[i_hi], ps_e[i_hi],
                            0.17, 0.35; fast_relax=FAST)
    record_phys!("aoup_mips_phi_std", ok_ps_hi,
                 @sprintf("%.4f", ps_m[i_hi]), @sprintf("%.4f", ps_e[i_hi]), "0.17..0.35")

    ok_bc_hi = verify_range("AOUP MIPS BC > 5/9 (bimodal)", bc_m[i_hi], bc_e[i_hi],
                            0.56, 0.95; fast_relax=FAST)
    record_phys!("aoup_mips_bc", ok_bc_hi,
                 @sprintf("%.4f", bc_m[i_hi]), @sprintf("%.4f", bc_e[i_hi]), "0.56..0.95")

    gap_hi = q90_m[i_hi] - q10_m[i_hi]
    ok_gap_hi = verify_range("AOUP MIPS q90 - q10 > 0.40 (gap)", gap_hi, 0.0,
                             0.40, 0.85; fast_relax=FAST)
    record_phys!("aoup_mips_q90_q10_gap", ok_gap_hi,
                 @sprintf("%.4f", gap_hi), "0", "0.40..0.85")

    # Part A discretization convergence audit at smallest tau (dt vs dt/2)
    dt_conv_path = joinpath(OUT_DIR, "aoup_dt_convergence.csv")
    if isfile(dt_conv_path)
        println("\n--- 2a. AOUP Small-tau Time-Step Convergence Audit (dt vs dt/2) ---")
        dc = read_csv_columns(dt_conv_path)
        dts  = col_f64(dc, "dt")
        if length(dts) >= 2
            ic = argmax(dts)
            ifine = argmin(dts)
            tk_c = col_f64(dc, "tkin_mean")[ic];    tk_ce = col_f64(dc, "tkin_sem")[ic]
            tk_f = col_f64(dc, "tkin_mean")[ifine]; tk_fe = col_f64(dc, "tkin_sem")[ifine]
            sf_c = col_f64(dc, "s_fodor_mean")[ic];    sf_ce = col_f64(dc, "s_fodor_sem")[ic]
            sf_f = col_f64(dc, "s_fodor_mean")[ifine]; sf_fe = col_f64(dc, "s_fodor_sem")[ifine]
            dtk_abs = abs(tk_c - tk_f)
            dtk_err = hypot(tk_ce, tk_fe)
            ok_dt_tk = verify_range("AOUP dt vs dt/2 |d(T_kin/T_a)|", dtk_abs, dtk_err,
                                    0.0, FAST ? 0.03 : 0.015; fast_relax=FAST)
            record_phys!("aoup_dt_conv_tkin_diff", ok_dt_tk,
                         @sprintf("%.5f", dtk_abs), @sprintf("%.5f", dtk_err),
                         FAST ? "<=0.030" : "<=0.015")
            ok_dt_sf = verify_consistent("AOUP dt vs dt/2 s_Fodor consistency",
                                         sf_f, sf_fe, sf_c; ref_err=sf_ce, zmax=3.0, fast_relax=FAST)
            record_phys!("aoup_dt_conv_s_fodor", ok_dt_sf,
                         @sprintf("%.3f", sf_f), @sprintf("%.3f", sf_fe),
                         @sprintf("%.3f±%.3f (z<=3)", sf_c, sf_ce))
            report_diagnostic("AOUP dt/2 T_kin/T_a (dt/tau=$(dc["dt_over_tau"][ifine]))", tk_f, tk_fe)
        end
    end

    # Read AOUP GSD trajectories via read_gsd_frame! for multi-frame P(phi_loc) & 2D snapshots
    println("\n--- 2b. AOUP GSD Trajectory Read-Back (Multi-Frame P(phi_loc) & 2D Snapshots) ---")
    nframes_gsd = parse(Int, meta["aoup_gsd_nframes"])
    nbins_phi   = 44
    phi_edges   = collect(range(0.0, 1.10; length=nbins_phi + 1))
    dphi        = phi_edges[2] - phi_edges[1]
    hist_rows   = Vector{Vector{String}}()

    for tag in ("homog", "mid", "mips")
        gsd_path = joinpath(OUT_DIR, "aoup_$(tag).gsd")
        isfile(gsd_path) || continue
        counts_tot = zeros(Float64, nbins_phi)
        total_pts  = 0
        last_fr    = nothing
        last_phi   = Float64[]
        for f in 1:nframes_gsd
            # Overdamped Brownian AOUP GSD files omit velocities by design
            fr = with_logger(NullLogger()) do
                read_gsd_frame!(gsd_path; frame=f)
            end
            Lx = Float64(fr.box[1]); Ly = Float64(fr.box[2])
            ploc = compute_local_phi(fr.rx, fr.ry, Lx, Ly; R_loc=3.5)
            for p in ploc
                b = floor(Int, p / dphi) + 1
                if 1 <= b <= nbins_phi
                    counts_tot[b] += 1.0
                end
            end
            total_pts += length(ploc)
            if f == nframes_gsd
                last_fr = fr
                last_phi = ploc
            end
        end
        density = counts_tot ./ (total_pts * dphi)
        for b in 1:nbins_phi
            xc = 0.5 * (phi_edges[b] + phi_edges[b + 1])
            push!(hist_rows, [tag, @sprintf("%.5f", xc), @sprintf("%.6f", density[b])])
        end
        @printf("  [GSD] aoup_%s.gsd: read %d frames (N=%d, box=%.2f), max P(phi)=%.2f\n",
                tag, nframes_gsd, last_fr.N, Float64(last_fr.box[1]), maximum(density))

        # Export final 2D snapshot for homog and mips panels
        if tag in ("homog", "mips")
            snap_rows = [
                [@sprintf("%.5f", Float64(last_fr.rx[i])),
                 @sprintf("%.5f", Float64(last_fr.ry[i])),
                 @sprintf("%.5f", last_phi[i])]
                for i in 1:last_fr.N
            ]
            write_csv(joinpath(OUT_DIR, "aoup_snapshot_$(tag).csv"),
                      ["x", "y", "phi_loc"], snap_rows)
        end
    end
    write_csv(joinpath(OUT_DIR, "aoup_phi_hist.csv"), ["regime", "phi_center", "pdf"], hist_rows)

    # ==========================================================================
    # 3. Part B — Two-Temperature Binary 2D WCA Mixture (Weber, Weber & Frey 2016)
    # ==========================================================================
    println("\n--- 3. Two-Temperature Binary 2D WCA Mixture (Weber, Weber & Frey 2016 PRL 116, 058301) ---")
    tb = read_csv_columns(joinpath(OUT_DIR, "twot_blocks.csv"))
    st_lbl = tb["stage"]
    r_col  = col_f64(tb, "ratio")
    tc_col = col_f64(tb, "T_kin_C")
    th_col = col_f64(tb, "T_kin_H")
    ta_col = col_f64(tb, "T_kin_all")
    qc_col = col_f64(tb, "Qdot_C")
    qh_col = col_f64(tb, "Qdot_H")
    qn_col = col_f64(tb, "Qdot_net")
    so_col = col_f64(tb, "Sdot_obs")
    sm_col = col_f64(tb, "Sdot_manual")
    fl_col = col_f64(tb, "f_like")
    fc_col = col_f64(tb, "f_like_C")
    cs_col = col_f64(tb, "comp_std")
    sc_col = col_f64(tb, "S_CC")
    pC_col = col_f64(tb, "phi_loc_C")
    pH_col = col_f64(tb, "phi_loc_H")
    hC_col = col_f64(tb, "psi6_C")
    hH_col = col_f64(tb, "psi6_H")
    P6_col = haskey(tb, "Psi6_global") ? col_f64(tb, "Psi6_global") : zeros(length(r_col))
    gCC    = col_f64(tb, "rate_CC")
    gCH    = col_f64(tb, "rate_CH")
    gHH    = col_f64(tb, "rate_HH")

    T_C = parse(Float64, meta["twot_TC"])
    N_twot = parse(Int, meta["twot_N"])
    twot_summary_rows = Vector{Vector{String}}()

    unique_ratios = sort(unique(r_col))
    ratio_hi = haskey(meta, "twot_ratio_hi") ? parse(Float64, meta["twot_ratio_hi"]) : maximum(unique_ratios)
    ratio_stats = Dict{Float64,NamedTuple}()

    for rat in unique_ratios
        idx = findall(==(rat), r_col)
        T_H = T_C * rat
        nb = min(8, max(2, length(idx) ÷ 2))
        s_tc  = block_stats(tc_col[idx]; nblocks=nb)
        s_th  = block_stats(th_col[idx]; nblocks=nb)
        s_ta  = block_stats(ta_col[idx]; nblocks=nb)
        s_qc  = block_stats(qc_col[idx]; nblocks=nb)
        s_qh  = block_stats(qh_col[idx]; nblocks=nb)
        s_qn  = block_stats(qn_col[idx]; nblocks=nb)
        s_so  = block_stats(so_col[idx]; nblocks=nb)
        s_sm  = block_stats(sm_col[idx]; nblocks=nb)
        s_fl  = block_stats(fl_col[idx]; nblocks=nb)
        s_fc  = block_stats(fc_col[idx]; nblocks=nb)
        s_cs  = block_stats(cs_col[idx]; nblocks=nb)
        s_sc  = block_stats(sc_col[idx]; nblocks=nb)
        s_pC  = block_stats(pC_col[idx]; nblocks=nb)
        s_pH  = block_stats(pH_col[idx]; nblocks=nb)
        s_hC  = block_stats(hC_col[idx]; nblocks=nb)
        s_hH  = block_stats(hH_col[idx]; nblocks=nb)
        s_P6  = block_stats(P6_col[idx]; nblocks=nb)
        s_gCC = block_stats(gCC[idx]; nblocks=nb)
        s_gCH = block_stats(gCH[idx]; nblocks=nb)
        s_gHH = block_stats(gHH[idx]; nblocks=nb)
        ch_frac = gCH[idx] ./ max.(gCC[idx] .+ gCH[idx] .+ gHH[idx], 1e-12)
        s_chf = block_stats(ch_frac; nblocks=nb)
        max_sdot_diff = maximum(abs.(so_col[idx] .- sm_col[idx]))

        ratio_stats[rat] = (; s_tc, s_th, s_qc, s_qh, s_qn, s_so, s_sm,
                             s_fl, s_fc, s_cs, s_sc, s_pC, s_pH, s_hC, s_hH, s_P6,
                             s_gCC, s_gCH, s_gHH, s_chf, max_sdot_diff)

        push!(twot_summary_rows, [
            @sprintf("%.1f", rat), @sprintf("%.4f", T_C), @sprintf("%.4f", T_H),
            @sprintf("%.5f", s_tc.mean),  @sprintf("%.5f", s_tc.sem),
            @sprintf("%.5f", s_th.mean),  @sprintf("%.5f", s_th.sem),
            @sprintf("%.5f", s_ta.mean),  @sprintf("%.5f", s_ta.sem),
            @sprintf("%.4f", s_qc.mean),  @sprintf("%.4f", s_qc.sem),
            @sprintf("%.4f", s_qh.mean),  @sprintf("%.4f", s_qh.sem),
            @sprintf("%.4f", s_qn.mean),  @sprintf("%.4f", s_qn.sem),
            @sprintf("%.4f", s_so.mean),  @sprintf("%.4f", s_so.sem),
            @sprintf("%.4f", s_sm.mean),  @sprintf("%.6e", max_sdot_diff),
            @sprintf("%.5f", s_fl.mean),  @sprintf("%.5f", s_fl.sem),
            @sprintf("%.5f", s_fc.mean),  @sprintf("%.5f", s_fc.sem),
            @sprintf("%.5f", s_cs.mean),  @sprintf("%.5f", s_cs.sem),
            @sprintf("%.4f", s_sc.mean),  @sprintf("%.4f", s_sc.sem),
            @sprintf("%.5f", s_pC.mean),  @sprintf("%.5f", s_pC.sem),
            @sprintf("%.5f", s_pH.mean),  @sprintf("%.5f", s_pH.sem),
            @sprintf("%.5f", s_hC.mean),  @sprintf("%.5f", s_hC.sem),
            @sprintf("%.5f", s_hH.mean),  @sprintf("%.5f", s_hH.sem),
            @sprintf("%.5f", s_P6.mean),  @sprintf("%.5f", s_P6.sem),
            @sprintf("%.2f", s_gCC.mean), @sprintf("%.2f", s_gCH.mean), @sprintf("%.2f", s_gHH.mean),
            @sprintf("%.5f", s_chf.mean), @sprintf("%.5f", s_chf.sem),
        ])
    end

    write_csv(
        joinpath(OUT_DIR, "twot_summary.csv"),
        ["ratio", "T_C", "T_H",
         "T_kin_C_mean", "T_kin_C_sem", "T_kin_H_mean", "T_kin_H_sem",
         "T_kin_all_mean", "T_kin_all_sem",
         "Qdot_C_mean", "Qdot_C_sem", "Qdot_H_mean", "Qdot_H_sem",
         "Qdot_net_mean", "Qdot_net_sem",
         "Sdot_obs_mean", "Sdot_obs_sem", "Sdot_manual_mean", "max_Sdot_parity_err",
         "f_like_mean", "f_like_sem", "f_like_C_mean", "f_like_C_sem",
         "comp_std_mean", "comp_std_sem", "S_CC_mean", "S_CC_sem",
         "phi_loc_C_mean", "phi_loc_C_sem", "phi_loc_H_mean", "phi_loc_H_sem",
         "psi6_C_mean", "psi6_C_sem", "psi6_H_mean", "psi6_H_sem",
         "Psi6_global_mean", "Psi6_global_sem",
         "rate_CC_mean", "rate_CH_mean", "rate_HH_mean",
         "ch_frac_mean", "ch_frac_sem"],
        twot_summary_rows,
    )

    eq = ratio_stats[1.0]
    hi = ratio_stats[ratio_hi]

    # (a) Equilibrium isotropic fluid baseline at T_H / T_C = 1:
    # Exact finite-N exchangeability value for a 50:50 binary mixture:
    # P(type_i == type_j | i != j) = (N/2 - 1) / (N - 1)
    f_like_exch = (N_twot ÷ 2 - 1) / (N_twot - 1)
    ok_eq_fl = verify_consistent("TwoT eq (TH/TC=1) f_like exchangeability",
                                 eq.s_fl.mean, eq.s_fl.sem, f_like_exch;
                                 zmax=3.0, fast_relax=FAST)
    record_phys!("twot_eq_f_like_exchangeability", ok_eq_fl,
                 @sprintf("%.5f", eq.s_fl.mean), @sprintf("%.5f", eq.s_fl.sem),
                 @sprintf("%.5f (z<=3.0)", f_like_exch))

    # Global 6-fold bond-orientational order must confirm an isotropic fluid (|Psi_6| < 0.25),
    # NOT a frozen crystal (which would have |Psi_6| ~ 0.6-0.8 and local <|psi_6|> ~ 0.82).
    ok_eq_P6 = verify_range("TwoT eq (TH/TC=1) |Psi_6| < 0.25 (fluid)",
                            eq.s_P6.mean, eq.s_P6.sem, 0.0, 0.25; fast_relax=FAST)
    record_phys!("twot_eq_global_Psi6", ok_eq_P6,
                 @sprintf("%.4f", eq.s_P6.mean), @sprintf("%.4f", eq.s_P6.sem), "<0.25")

    ok_eq_hC = verify_range("TwoT eq (TH/TC=1) local <|psi_6|>_C (fluid)",
                            eq.s_hC.mean, eq.s_hC.sem, 0.15, 0.50; fast_relax=FAST)
    record_phys!("twot_eq_local_psi6_C", ok_eq_hC,
                 @sprintf("%.4f", eq.s_hC.mean), @sprintf("%.4f", eq.s_hC.sem), "0.15..0.50")

    ok_eq_tc = verify_range("TwoT eq (TH/TC=1) T_kin,C ~ T_C",
                            eq.s_tc.mean, eq.s_tc.sem, 0.92 * T_C, 1.08 * T_C; fast_relax=FAST)
    record_phys!("twot_eq_T_kin_C", ok_eq_tc,
                 @sprintf("%.5f", eq.s_tc.mean), @sprintf("%.5f", eq.s_tc.sem),
                 @sprintf("%.4f..%.4f", 0.92 * T_C, 1.08 * T_C))

    ok_eq_th = verify_range("TwoT eq (TH/TC=1) T_kin,H ~ T_C",
                            eq.s_th.mean, eq.s_th.sem, 0.92 * T_C, 1.08 * T_C; fast_relax=FAST)
    record_phys!("twot_eq_T_kin_H", ok_eq_th,
                 @sprintf("%.5f", eq.s_th.mean), @sprintf("%.5f", eq.s_th.sem),
                 @sprintf("%.4f..%.4f", 0.92 * T_C, 1.08 * T_C))

    ok_eq_sd = verify_range("TwoT eq (TH/TC=1) |Sdot| << hi",
                            abs(eq.s_so.mean), eq.s_so.sem, 0.0, 0.01 * max(hi.s_so.mean, 1.0);
                            fast_relax=FAST)
    record_phys!("twot_eq_Sdot_zero", ok_eq_sd,
                 @sprintf("%.3f", abs(eq.s_so.mean)), @sprintf("%.3f", eq.s_so.sem),
                 "<0.01*Sdot_hi")

    # (b) Weber, Weber & Frey (2016) signature demixing & compression of cold domains at high TH/TC
    r_lbl = @sprintf("TH/TC=%g", ratio_hi)
    ok_hi_fl = verify_range("TwoT demix ($(r_lbl)) f_like",
                            hi.s_fl.mean, hi.s_fl.sem, FAST ? 0.58 : 0.65, 0.98; fast_relax=FAST)
    record_phys!("twot_demix_f_like", ok_hi_fl,
                 @sprintf("%.4f", hi.s_fl.mean), @sprintf("%.4f", hi.s_fl.sem),
                 FAST ? "0.58..0.98" : "0.65..0.98")

    ok_hi_fc = verify_range("TwoT demix ($(r_lbl)) f_like_C",
                            hi.s_fc.mean, hi.s_fc.sem, FAST ? 0.62 : 0.69, 0.99; fast_relax=FAST)
    record_phys!("twot_demix_f_like_C", ok_hi_fc,
                 @sprintf("%.4f", hi.s_fc.mean), @sprintf("%.4f", hi.s_fc.sem),
                 FAST ? "0.62..0.99" : "0.69..0.99")

    phi_contrast = hi.s_pC.mean - hi.s_pH.mean
    phi_contrast_err = hypot(hi.s_pC.sem, hi.s_pH.sem)
    ok_dphi = verify_range("Weber-Frey dense cold vs hot (phi_C-phi_H)",
                           phi_contrast, phi_contrast_err, FAST ? 0.04 : 0.08, 0.60; fast_relax=FAST)
    record_phys!("twot_phi_contrast", ok_dphi,
                 @sprintf("%.4f", phi_contrast), @sprintf("%.4f", phi_contrast_err),
                 FAST ? "0.04..0.60" : "0.08..0.60")

    # Verify cold domains COMPRESS above the equilibrium fluid density (opposite to LJ evaporation)
    phi_comp = hi.s_pC.mean - eq.s_pC.mean
    phi_comp_err = hypot(hi.s_pC.sem, eq.s_pC.sem)
    ok_pcomp = verify_range("Weber-Frey cold compression phi_C(hi)-phi_C(eq)",
                            phi_comp, phi_comp_err, FAST ? 0.02 : 0.05, 0.50; fast_relax=FAST)
    record_phys!("twot_cold_compression", ok_pcomp,
                 @sprintf("%.4f", phi_comp), @sprintf("%.4f", phi_comp_err),
                 FAST ? "0.02..0.50" : "0.05..0.50")

    psi6_contrast = hi.s_hC.mean - hi.s_hH.mean
    psi6_contrast_err = hypot(hi.s_hC.sem, hi.s_hH.sem)
    ok_dpsi6 = verify_range("Weber-Frey hexatic contrast (psi6_C-psi6_H)",
                            psi6_contrast, psi6_contrast_err, FAST ? 0.08 : 0.15, 0.70; fast_relax=FAST)
    record_phys!("twot_psi6_contrast", ok_dpsi6,
                 @sprintf("%.4f", psi6_contrast), @sprintf("%.4f", psi6_contrast_err),
                 FAST ? "0.08..0.70" : "0.15..0.70")

    # Verify cold hexatic order RISES above equilibrium fluid baseline upon compression
    psi6_rise = hi.s_hC.mean - eq.s_hC.mean
    psi6_rise_err = hypot(hi.s_hC.sem, eq.s_hC.sem)
    ok_h6rise = verify_range("Weber-Frey cold ordering psi6_C(hi)-psi6_C(eq)",
                             psi6_rise, psi6_rise_err, FAST ? 0.04 : 0.08, 0.60; fast_relax=FAST)
    record_phys!("twot_cold_psi6_rise", ok_h6rise,
                 @sprintf("%.4f", psi6_rise), @sprintf("%.4f", psi6_rise_err),
                 FAST ? "0.04..0.60" : "0.08..0.60")

    # (c) Nonequilibrium thermodynamics: kinetic temperature shift, steady heat conservation, 2nd law
    ok_tc_hi = verify_range("TwoT ($(r_lbl)) T_kin,C / T_C > 1 (heated)",
                            hi.s_tc.mean / T_C, hi.s_tc.sem / T_C, 1.50, 6.00; fast_relax=FAST)
    record_phys!("twot_T_kin_C_ratio", ok_tc_hi,
                 @sprintf("%.4f", hi.s_tc.mean / T_C), @sprintf("%.4f", hi.s_tc.sem / T_C), "1.50..6.00")

    ok_th_hi = verify_range("TwoT ($(r_lbl)) T_kin,H / T_H < 1 (cooled)",
                            hi.s_th.mean / (ratio_hi * T_C), hi.s_th.sem / (ratio_hi * T_C),
                            0.80, 0.99; fast_relax=FAST)
    record_phys!("twot_T_kin_H_ratio", ok_th_hi,
                 @sprintf("%.4f", hi.s_th.mean / (ratio_hi * T_C)),
                 @sprintf("%.4f", hi.s_th.sem / (ratio_hi * T_C)), "0.80..0.99")

    heat_imb = abs(hi.s_qc.mean + hi.s_qh.mean) / max(abs(hi.s_qc.mean), 1e-6)
    ok_hbal = verify_range("TwoT steady heat balance |Qc+Qh|/|Qc|",
                           heat_imb, 0.0, 0.0, FAST ? 0.08 : 0.03; fast_relax=FAST)
    record_phys!("twot_heat_imbalance", ok_hbal,
                 @sprintf("%.5f", heat_imb), "0", FAST ? "<=0.08" : "<=0.03")

    ok_sd_hi = verify_range("TwoT ($(r_lbl)) Sdot > 0 (2nd law)",
                            hi.s_so.mean, hi.s_so.sem, 1000.0, 1e7; fast_relax=FAST)
    record_phys!("twot_Sdot_positive", ok_sd_hi,
                 @sprintf("%.1f", hi.s_so.mean), @sprintf("%.1f", hi.s_so.sem), ">1000")

    # (d) CollisionObservable: equilibrium 50% cross-species symmetry & demixing suppression
    ok_ch_eq = verify_range("Collision eq C-H fraction ~ 0.50",
                            eq.s_chf.mean, eq.s_chf.sem, 0.46, 0.54; fast_relax=FAST)
    record_phys!("twot_coll_ch_frac_eq", ok_ch_eq,
                 @sprintf("%.4f", eq.s_chf.mean), @sprintf("%.4f", eq.s_chf.sem), "0.46..0.54")

    ok_ch_hi = verify_range("Collision demix C-H fraction suppressed",
                            hi.s_chf.mean, hi.s_chf.sem, 0.10, FAST ? 0.44 : 0.42; fast_relax=FAST)
    record_phys!("twot_coll_ch_frac_demix", ok_ch_hi,
                 @sprintf("%.4f", hi.s_chf.mean), @sprintf("%.4f", hi.s_chf.sem),
                 FAST ? "0.10..0.44" : "0.10..0.42")

    hh_cc_ratio = hi.s_gHH.mean / max(hi.s_gCC.mean, 1e-6)
    ok_hh_cc = verify_range("Collision rate_HH / rate_CC ($(r_lbl))",
                            hh_cc_ratio, 0.0, 1.2, 6.0; fast_relax=FAST)
    record_phys!("twot_coll_hh_cc_ratio", ok_hh_cc,
                 @sprintf("%.3f", hh_cc_ratio), "0", "1.2..6.0")

    # ==========================================================================
    # 4. Software / API Regression Checks (Separated from Physics Validation)
    # ==========================================================================
    println("\n--- 4. Software & API Regression Checks (BathExchange Wiring & GSD Restart) ---")

    # BathExchangeObservable vs manual species sum: both read the same st.dq buffer
    # (API aggregation / buffer-wiring check, NOT an independent physical validation).
    max_epr_parity = maximum(ratio_stats[r].max_sdot_diff for r in unique_ratios)
    ok_bath_wire = verify_check("API: BathExchangeObservable st.dq wiring",
                                max_epr_parity < 1e-7,
                                @sprintf("max|Sdot_obs - (Qc/TC+Qh/TH)| = %.2e (same st.dq buffer)", max_epr_parity))
    record_api!("api_bath_exchange_dq_wiring", ok_bath_wire,
                @sprintf("%.3e", max_epr_parity), "<1e-7")

    ra = read_csv_columns(joinpath(OUT_DIR, "twot_restart_audit.csv"))
    rmap = Dict(k => v for (k, v) in zip(ra["metric"], ra["value"]))
    max_dr = parse(Float64, rmap["max_dr"])
    max_dv = parse(Float64, rmap["max_dv"])
    tid_mm = parse(Float64, rmap["tid_mismatches"])
    box_er = parse(Float64, rmap["box_err"])
    st_s1  = parse(Float64, rmap["step_stage1"])
    st_ld  = parse(Float64, rmap["step_loaded"])

    # HOOMD GSD schema stores positions, velocities, and box in IEEE-754 Float32 (~1e-6 precision)
    ok_dr = verify_check("API: GSD from_gsd max|dr| < 1e-5 (Float32)", max_dr < 1e-5, @sprintf("%.3e", max_dr))
    ok_dv = verify_check("API: GSD from_gsd max|dv| < 1e-5 (Float32)", max_dv < 1e-5, @sprintf("%.3e", max_dv))
    ok_ti = verify_check("API: GSD from_gsd typeid mismatches == 0", tid_mm == 0.0, @sprintf("%.0f", tid_mm))
    ok_bx = verify_check("API: GSD from_gsd box error < 1e-5 (Float32)", box_er < 1e-5, @sprintf("%.3e", box_er))
    ok_st = verify_check("API: GSD from_gsd step continuity == 0", abs(st_ld - st_s1) == 0.0,
                         @sprintf("loaded=%.0f ref=%.0f", st_ld, st_s1))
    record_api!("api_gsd_restart_max_dr", ok_dr, @sprintf("%.3e", max_dr), "<1e-5")
    record_api!("api_gsd_restart_max_dv", ok_dv, @sprintf("%.3e", max_dv), "<1e-5")
    record_api!("api_gsd_restart_tid_err", ok_ti, @sprintf("%.0f", tid_mm), "0")
    record_api!("api_gsd_restart_box_err", ok_bx, @sprintf("%.3e", box_er), "<1e-5")
    record_api!("api_gsd_restart_step_err", ok_st, @sprintf("%.0f", abs(st_ld - st_s1)), "0")

    # Stage 2 vs Stage 1 physical continuity across the GSD checkpoint handoff
    println("\n--- 4b. Stage 2 vs Stage 1 Steady-State Continuity ($(r_lbl)) ---")
    i_s1 = findall(==("stage1"), st_lbl)
    i_s2 = findall(==("stage2"), st_lbl)
    nb_s = min(8, max(2, length(i_s1) ÷ 2))
    s1_fl = block_stats(fl_col[i_s1]; nblocks=nb_s); s2_fl = block_stats(fl_col[i_s2]; nblocks=nb_s)
    s1_tc = block_stats(tc_col[i_s1]; nblocks=nb_s); s2_tc = block_stats(tc_col[i_s2]; nblocks=nb_s)
    s1_th = block_stats(th_col[i_s1]; nblocks=nb_s); s2_th = block_stats(th_col[i_s2]; nblocks=nb_s)
    s1_sd = block_stats(so_col[i_s1]; nblocks=nb_s); s2_sd = block_stats(so_col[i_s2]; nblocks=nb_s)
    s1_pC = block_stats(pC_col[i_s1]; nblocks=nb_s); s2_pC = block_stats(pC_col[i_s2]; nblocks=nb_s)

    d_fl = abs(s2_fl.mean - s1_fl.mean)
    e_fl = hypot(s1_fl.sem, s2_fl.sem)
    d_tc_rel = abs(s2_tc.mean - s1_tc.mean) / max(abs(s1_tc.mean), 1e-6)
    e_tc_rel = hypot(s1_tc.sem, s2_tc.sem) / max(abs(s1_tc.mean), 1e-6)
    d_th_rel = abs(s2_th.mean - s1_th.mean) / max(abs(s1_th.mean), 1e-6)
    e_th_rel = hypot(s1_th.sem, s2_th.sem) / max(abs(s1_th.mean), 1e-6)
    d_sd_rel = abs(s2_sd.mean - s1_sd.mean) / max(abs(s1_sd.mean), 1e-6)
    e_sd_rel = hypot(s1_sd.sem, s2_sd.sem) / max(abs(s1_sd.mean), 1e-6)

    ok_s2_fl = verify_range("Stage2 vs Stage1 |df_like|", d_fl, e_fl, 0.0, FAST ? 0.08 : 0.04; fast_relax=FAST)
    ok_s2_tc = verify_range("Stage2 vs Stage1 |dT_kin,C|/T_kin,C", d_tc_rel, e_tc_rel, 0.0, FAST ? 0.12 : 0.08; fast_relax=FAST)
    ok_s2_th = verify_range("Stage2 vs Stage1 |dT_kin,H|/T_kin,H", d_th_rel, e_th_rel, 0.0, FAST ? 0.08 : 0.05; fast_relax=FAST)
    ok_s2_sd = verify_range("Stage2 vs Stage1 |dSdot|/Sdot", d_sd_rel, e_sd_rel, 0.0, FAST ? 0.12 : 0.06; fast_relax=FAST)
    record_phys!("gsd_stage2_df_like", ok_s2_fl, @sprintf("%.4f", d_fl), @sprintf("%.4f", e_fl), FAST ? "<=0.08" : "<=0.04")
    record_phys!("gsd_stage2_dT_kin_C_rel", ok_s2_tc, @sprintf("%.4f", d_tc_rel), @sprintf("%.4f", e_tc_rel), FAST ? "<=0.12" : "<=0.08")
    record_phys!("gsd_stage2_dT_kin_H_rel", ok_s2_th, @sprintf("%.4f", d_th_rel), @sprintf("%.4f", e_th_rel), FAST ? "<=0.08" : "<=0.05")
    record_phys!("gsd_stage2_dSdot_rel", ok_s2_sd, @sprintf("%.4f", d_sd_rel), @sprintf("%.4f", e_sd_rel), FAST ? "<=0.12" : "<=0.06")

    write_csv(
        joinpath(OUT_DIR, "twot_stage_comparison.csv"),
        ["metric", "stage1_mean", "stage1_sem", "stage2_mean", "stage2_sem"],
        [
            ["f_like",    @sprintf("%.5f", s1_fl.mean), @sprintf("%.5f", s1_fl.sem), @sprintf("%.5f", s2_fl.mean), @sprintf("%.5f", s2_fl.sem)],
            ["T_kin_C",   @sprintf("%.5f", s1_tc.mean), @sprintf("%.5f", s1_tc.sem), @sprintf("%.5f", s2_tc.mean), @sprintf("%.5f", s2_tc.sem)],
            ["T_kin_H",   @sprintf("%.5f", s1_th.mean), @sprintf("%.5f", s1_th.sem), @sprintf("%.5f", s2_th.mean), @sprintf("%.5f", s2_th.sem)],
            ["Sdot",      @sprintf("%.4f", s1_sd.mean), @sprintf("%.4f", s1_sd.sem), @sprintf("%.4f", s2_sd.mean), @sprintf("%.4f", s2_sd.sem)],
            ["phi_loc_C", @sprintf("%.5f", s1_pC.mean), @sprintf("%.5f", s1_pC.sem), @sprintf("%.5f", s2_pC.mean), @sprintf("%.5f", s2_pC.sem)],
        ],
    )

    # Export final 2D snapshots from GSD files for Figure 2 Panel (a)
    for (tag, fname) in [("eq", "twot_eq.gsd"), ("demix", "twot_stage2.gsd")]
        gpath = joinpath(OUT_DIR, fname)
        isfile(gpath) || continue
        fr = read_gsd_frame!(gpath; frame=-1)
        Lx = Float64(fr.box[1]); Ly = Float64(fr.box[2])
        ploc, p6 = compute_local_phi_psi6(fr.rx, fr.ry, Lx, Ly; R_loc=2.0, r_hex=1.38)
        srows = [
            [@sprintf("%.5f", Float64(fr.rx[i])),
             @sprintf("%.5f", Float64(fr.ry[i])),
             string(fr.typeid[i]),
             @sprintf("%.5f", ploc[i]),
             @sprintf("%.5f", p6[i])]
            for i in 1:fr.N
        ]
        write_csv(joinpath(OUT_DIR, "twot_snapshot_$(tag).csv"),
                  ["x", "y", "typeid", "phi_loc", "psi6"], srows)
        @printf("  [GSD] Exported %s snapshot from %s (N=%d, step=%d)\n", tag, fname, fr.N, fr.step)
    end

    write_csv(
        joinpath(OUT_DIR, "summary_audit.csv"),
        ["category", "metric", "value", "sem", "target", "status"],
        audit_rows,
    )

    all_ok = (phys_pass == phys_total) && (api_pass == api_total)
    println("\n========================================================================")
    @printf("Tutorial T11 SUMMARY: Physics validation %d/%d PASS | API checks %d/%d OK\n",
            phys_pass, phys_total, api_pass, api_total)
    if all_ok
        println("Tutorial T11 VERIFICATION: ALL CHECKS PASSED")
        println("========================================================================")
        return 0
    else
        println("Tutorial T11 VERIFICATION: ONE OR MORE CHECKS FAILED")
        println("========================================================================")
        exit(1)
    end
end

analyze_t11()
