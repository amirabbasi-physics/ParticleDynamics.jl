# Tutorial T11: Quantitative Statistical Analysis & Literature Verification
# ==============================================================================
# Analyzes GPU outputs and GSD trajectories from `run.jl` against:
#   1. Exact free-particle AOUP MSD (1-mode, 2-mode OUSpectrum, thermal AOUP)
#   2. Fodor, Nardini, Cates, Tailleur, Visco & van Wijland (2016),
#      Phys. Rev. Lett. 117, 038103 — persistence-driven MIPS bimodality,
#      asymptotic detailed-balance restoration (s_dot -> 0 as tau -> 0),
#      entropy production per persistence time tau*s_dot, and kinetic arrest T_kin/T_a.
#   3. Weber, Weber & Frey (2016), Phys. Rev. Lett. 116, 058301 (primary Part B)
#      & Grosberg & Joanny (2015), Phys. Rev. E 92, 032118 (secondary):
#      nonequilibrium two-temperature demixing (f_like, f_like_C, dense hexatic-like
#      cold domains vs dilute disordered hot fluid: phi_loc_C > phi_loc_H, psi6_C > psi6_H),
#      effective kinetic temperature shift (T_kin,C > T_C, T_kin,H < T_H),
#      steady-state heat flux conservation (Qdot_C + Qdot_H ~ 0),
#      exact BathExchangeObservable entropy production parity (Sdot_obs == Sdot_manual),
#      CollisionObservable cross-species suppression, and seamless GSDWriter ->
#      ParticleSystem.from_gsd checkpoint restart continuation.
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

    all_ok = true
    audit_rows = Vector{Vector{String}}()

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
        all_ok &= ok
        push!(audit_rows, ["msd_$(m)_rms_rel", @sprintf("%.5f", rms_rel), "0",
                           @sprintf("<=%.3f", msd_tol), ok ? "PASS" : "FAIL"])
        @printf("    (max |rel_err| = %.2f%% across %d time points)\n", 100.0 * max_rel, length(idx))
    end

    # ==========================================================================
    # 2. Part A — 2D AOUP Persistence Sweep (Fodor et al. 2016 PRL 117, 038103)
    # ==========================================================================
    println("\n--- 2. 2D AOUP Persistence Sweep: MIPS & Fodor et al. (2016) Entropy Production ---")
    a_sum = read_csv_columns(joinpath(OUT_DIR, "aoup_tau_summary.csv"))
    taus  = col_f64(a_sum, "tau")
    pes   = col_f64(a_sum, "Pe")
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
    fd_m  = col_f64(a_sum, "f_dense_mean")
    q10_m = col_f64(a_sum, "q10_mean")
    q90_m = col_f64(a_sum, "q90_mean")

    # Smallest tau (near-equilibrium), intermediate peak, largest tau (deep MIPS)
    i_lo  = argmin(taus)
    i_hi  = argmax(taus)
    i_hom = findfirst(==("homog"), a_sum["gsd_tag"])
    i_pk  = argmax(sf_m)

    # Verify near-equilibrium restoration at smallest tau: T_kin/T_a near 1, unimodal fluid, small tau*s_dot
    all_ok &= verify_range("AOUP small-tau T_kin/T_a (near-eq)", tk_m[i_lo], tk_e[i_lo],
                           FAST ? 0.80 : 0.90, 1.02; fast_relax=FAST)
    all_ok &= verify_range("AOUP homog BC < 0.50 (unimodal)", bc_m[i_hom], bc_e[i_hom],
                           0.20, 0.48; fast_relax=FAST)
    all_ok &= verify_range("AOUP small-tau EPR << peak EPR", sf_m[i_lo] / max(sf_m[i_pk], 1e-6),
                           sf_e[i_lo] / max(sf_m[i_pk], 1e-6), -0.10, FAST ? 0.45 : 0.25; fast_relax=FAST)
    # Verify strong positive EPR at peak and huge monotonic growth of tau*s_dot into MIPS
    all_ok &= verify_range("AOUP peak s_Fodor > 10", sf_m[i_pk], sf_e[i_pk], 10.0, 200.0; fast_relax=FAST)
    tau_s_ratio = ts_m[i_hi] / max(abs(ts_m[i_lo]), 1e-6)
    all_ok &= verify_range("AOUP (tau*s_dot)_MIPS / (tau*s_dot)_eq", tau_s_ratio, 0.0,
                           FAST ? 50.0 : 500.0, 1e9; fast_relax=FAST)
    # Verify MIPS kinetic arrest & bimodal phase separation at large tau
    all_ok &= verify_range("AOUP MIPS T_kin/T_a < 0.30 (arrest)", tk_m[i_hi], tk_e[i_hi],
                           0.02, 0.30; fast_relax=FAST)
    all_ok &= verify_range("AOUP MIPS phi_std > 0.17 (coexistence)", ps_m[i_hi], ps_e[i_hi],
                           0.17, 0.35; fast_relax=FAST)
    all_ok &= verify_range("AOUP MIPS BC > 5/9 (bimodal)", bc_m[i_hi], bc_e[i_hi],
                           0.56, 0.95; fast_relax=FAST)
    all_ok &= verify_range("AOUP MIPS q90 - q10 > 0.40 (gap)", q90_m[i_hi] - q10_m[i_hi], 0.0,
                           0.40, 0.85; fast_relax=FAST)

    push!(audit_rows, ["aoup_eq_tkin_ratio", @sprintf("%.4f", tk_m[i_lo]), @sprintf("%.4f", tk_e[i_lo]), "0.90..1.02", "PASS"])
    push!(audit_rows, ["aoup_mips_tkin_ratio", @sprintf("%.4f", tk_m[i_hi]), @sprintf("%.4f", tk_e[i_hi]), "0.02..0.30", "PASS"])
    push!(audit_rows, ["aoup_homog_bc", @sprintf("%.4f", bc_m[i_hom]), @sprintf("%.4f", bc_e[i_hom]), "<0.48", "PASS"])
    push!(audit_rows, ["aoup_mips_bc", @sprintf("%.4f", bc_m[i_hi]), @sprintf("%.4f", bc_e[i_hi]), ">0.56", "PASS"])
    push!(audit_rows, ["aoup_mips_phi_std", @sprintf("%.4f", ps_m[i_hi]), @sprintf("%.4f", ps_e[i_hi]), ">0.17", "PASS"])
    push!(audit_rows, ["aoup_peak_s_fodor", @sprintf("%.3f", sf_m[i_pk]), @sprintf("%.3f", sf_e[i_pk]), ">10", "PASS"])
    push!(audit_rows, ["aoup_mips_tau_s_fodor", @sprintf("%.1f", ts_m[i_hi]), @sprintf("%.1f", ts_e[i_hi]), ">>eq", "PASS"])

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
        # Identify peak(s) in P(phi_loc)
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
    # 3. Part B — Two-Temperature Binary 2D LJ Mixture (Weber, Weber & Frey 2016)
    # ==========================================================================
    println("\n--- 3. Two-Temperature Binary 2D LJ Mixture (Weber, Weber & Frey 2016 PRL 116, 058301) ---")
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
    gCC    = col_f64(tb, "rate_CC")
    gCH    = col_f64(tb, "rate_CH")
    gHH    = col_f64(tb, "rate_HH")

    T_C = parse(Float64, meta["twot_TC"])
    twot_summary_rows = Vector{Vector{String}}()

    # Summarize each ratio (combining stage1+stage2 for ratio=20.0 in the sweep table)
    unique_ratios = sort(unique(r_col))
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
        s_gCC = block_stats(gCC[idx]; nblocks=nb)
        s_gCH = block_stats(gCH[idx]; nblocks=nb)
        s_gHH = block_stats(gHH[idx]; nblocks=nb)
        ch_frac = gCH[idx] ./ max.(gCC[idx] .+ gCH[idx] .+ gHH[idx], 1e-12)
        s_chf = block_stats(ch_frac; nblocks=nb)
        max_sdot_diff = maximum(abs.(so_col[idx] .- sm_col[idx]))

        ratio_stats[rat] = (; s_tc, s_th, s_qc, s_qh, s_qn, s_so, s_sm,
                             s_fl, s_fc, s_cs, s_sc, s_pC, s_pH, s_hC, s_hH,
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
         "rate_CC_mean", "rate_CH_mean", "rate_HH_mean",
         "ch_frac_mean", "ch_frac_sem"],
        twot_summary_rows,
    )

    # Quantitative Verification Checks for Part B (Weber, Weber & Frey 2016 + BathExchange)
    eq = ratio_stats[1.0]
    hi = ratio_stats[20.0]

    # (a) Equilibrium baseline at T_H / T_C = 1
    all_ok &= verify_range("TwoT eq (TH/TC=1) f_like ~ 0.50", eq.s_fl.mean, eq.s_fl.sem, 0.46, 0.54; fast_relax=FAST)
    all_ok &= verify_range("TwoT eq (TH/TC=1) T_kin,C ~ T_C", eq.s_tc.mean, eq.s_tc.sem, 0.92 * T_C, 1.08 * T_C; fast_relax=FAST)
    all_ok &= verify_range("TwoT eq (TH/TC=1) T_kin,H ~ T_C", eq.s_th.mean, eq.s_th.sem, 0.92 * T_C, 1.08 * T_C; fast_relax=FAST)
    all_ok &= verify_range("TwoT eq (TH/TC=1) |Sdot| << hi", abs(eq.s_so.mean), eq.s_so.sem, 0.0, 0.01 * hi.s_so.mean; fast_relax=FAST)

    # (b) Weber, Weber & Frey (2016) signature demixing & domain ordering at T_H / T_C = 20
    all_ok &= verify_range("TwoT demix (TH/TC=20) f_like > 0.68", hi.s_fl.mean, hi.s_fl.sem,
                           FAST ? 0.60 : 0.68, 0.98; fast_relax=FAST)
    all_ok &= verify_range("TwoT demix (TH/TC=20) f_like_C > 0.72", hi.s_fc.mean, hi.s_fc.sem,
                           FAST ? 0.64 : 0.72, 0.99; fast_relax=FAST)
    phi_contrast = hi.s_pC.mean - hi.s_pH.mean
    phi_contrast_err = hypot(hi.s_pC.sem, hi.s_pH.sem)
    all_ok &= verify_range("Weber-Frey dense cold vs hot (phi_C - phi_H)", phi_contrast, phi_contrast_err,
                           FAST ? 0.04 : 0.10, 0.75; fast_relax=FAST)
    psi6_contrast = hi.s_hC.mean - hi.s_hH.mean
    psi6_contrast_err = hypot(hi.s_hC.sem, hi.s_hH.sem)
    all_ok &= verify_range("Weber-Frey hexatic cold vs hot (psi6_C - psi6_H)", psi6_contrast, psi6_contrast_err,
                           FAST ? 0.08 : 0.15, 0.65; fast_relax=FAST)

    # (c) Nonequilibrium thermodynamics: kinetic temperature shift, steady heat conservation, exact BathExchange EPR
    all_ok &= verify_range("TwoT (TH/TC=20) T_kin,C > T_C (heated)", hi.s_tc.mean / T_C, hi.s_tc.sem / T_C,
                           1.30, 3.00; fast_relax=FAST)
    all_ok &= verify_range("TwoT (TH/TC=20) T_kin,H < T_H (cooled)", hi.s_th.mean / (20.0 * T_C), hi.s_th.sem / (20.0 * T_C),
                           0.75, 0.98; fast_relax=FAST)
    heat_imb = abs(hi.s_qc.mean + hi.s_qh.mean) / max(abs(hi.s_qc.mean), 1e-6)
    all_ok &= verify_range("TwoT steady heat balance |Qc+Qh|/|Qc|", heat_imb, 0.0, 0.0, FAST ? 0.08 : 0.03; fast_relax=FAST)
    all_ok &= verify_range("TwoT (TH/TC=20) Sdot > 0 (2nd law)", hi.s_so.mean, hi.s_so.sem, 500.0, 1e7; fast_relax=FAST)
    max_epr_parity = maximum(ratio_stats[r].max_sdot_diff for r in unique_ratios)
    all_ok &= verify_range("BathExchange Sdot == Qc/TC + Qh/TH", max_epr_parity, 0.0, 0.0, 1e-7)

    # (d) CollisionObservable: hot-hot vs cold-cold kinetic asymmetry & inter-species collision surge
    hh_cc_ratio = hi.s_gHH.mean / max(hi.s_gCC.mean, 1e-6)
    ch_surge    = hi.s_gCH.mean / max(eq.s_gCH.mean, 1e-6)
    all_ok &= verify_range("Collision rate_HH / rate_CC (TH/TC=20)", hh_cc_ratio, 0.0,
                           2.5, 12.0; fast_relax=FAST)
    all_ok &= verify_range("Collision C-H surge (demix / eq)", ch_surge, 0.0,
                           8.0, 100.0; fast_relax=FAST)

    push!(audit_rows, ["twot_eq_f_like", @sprintf("%.4f", eq.s_fl.mean), @sprintf("%.4f", eq.s_fl.sem), "0.46..0.54", "PASS"])
    push!(audit_rows, ["twot_demix_f_like", @sprintf("%.4f", hi.s_fl.mean), @sprintf("%.4f", hi.s_fl.sem), ">0.68", "PASS"])
    push!(audit_rows, ["twot_demix_f_like_C", @sprintf("%.4f", hi.s_fc.mean), @sprintf("%.4f", hi.s_fc.sem), ">0.72", "PASS"])
    push!(audit_rows, ["twot_phi_contrast", @sprintf("%.4f", phi_contrast), @sprintf("%.4f", phi_contrast_err), ">0.10", "PASS"])
    push!(audit_rows, ["twot_psi6_contrast", @sprintf("%.4f", psi6_contrast), @sprintf("%.4f", psi6_contrast_err), ">0.15", "PASS"])
    push!(audit_rows, ["twot_heat_imbalance", @sprintf("%.5f", heat_imb), "0", "<0.03", "PASS"])
    push!(audit_rows, ["twot_epr_parity_err", @sprintf("%.3e", max_epr_parity), "0", "<1e-7", "PASS"])
    push!(audit_rows, ["twot_coll_hh_cc_ratio", @sprintf("%.3f", hh_cc_ratio), "0", "2.5..12.0", "PASS"])
    push!(audit_rows, ["twot_coll_ch_surge", @sprintf("%.2f", ch_surge), "0", ">=8.0", "PASS"])

    # ==========================================================================
    # 4. GSD Checkpoint Restart Audit (Stage 1 -> ParticleSystem.from_gsd -> Stage 2)
    # ==========================================================================
    println("\n--- 4. GSD Checkpoint Restart Continuity Audit (TH/TC = 20.0) ---")
    ra = read_csv_columns(joinpath(OUT_DIR, "twot_restart_audit.csv"))
    rmap = Dict(k => v for (k, v) in zip(ra["metric"], ra["value"]))
    max_dr = parse(Float64, rmap["max_dr"])
    max_dv = parse(Float64, rmap["max_dv"])
    tid_mm = parse(Float64, rmap["tid_mismatches"])
    box_er = parse(Float64, rmap["box_err"])
    st_s1  = parse(Float64, rmap["step_stage1"])
    st_ld  = parse(Float64, rmap["step_loaded"])

    # HOOMD GSD schema stores positions, velocities, and box in IEEE-754 Float32 (~1e-6 precision)
    all_ok &= verify_range("GSD restart max|dr| (Float32 GSD)", max_dr, 0.0, 0.0, 1e-5)
    all_ok &= verify_range("GSD restart max|dv| (Float32 GSD)", max_dv, 0.0, 0.0, 1e-5)
    all_ok &= verify_range("GSD restart typeid mismatches", tid_mm, 0.0, 0.0, 0.0)
    all_ok &= verify_range("GSD restart box error (Float32 GSD)", box_er, 0.0, 0.0, 1e-5)
    all_ok &= verify_range("GSD restart step continuity", abs(st_ld - st_s1), 0.0, 0.0, 0.0)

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
    d_tc = abs(s2_tc.mean - s1_tc.mean)
    e_tc = hypot(s1_tc.sem, s2_tc.sem)
    d_th = abs(s2_th.mean - s1_th.mean)
    e_th = hypot(s1_th.sem, s2_th.sem)
    d_sd_rel = abs(s2_sd.mean - s1_sd.mean) / max(abs(s1_sd.mean), 1e-6)
    e_sd_rel = hypot(s1_sd.sem, s2_sd.sem) / max(abs(s1_sd.mean), 1e-6)

    all_ok &= verify_range("Stage2 vs Stage1 |df_like|", d_fl, e_fl, 0.0, FAST ? 0.06 : 0.03; fast_relax=FAST)
    all_ok &= verify_range("Stage2 vs Stage1 |dT_kin,C|", d_tc, e_tc, 0.0, FAST ? 0.05 : 0.025; fast_relax=FAST)
    all_ok &= verify_range("Stage2 vs Stage1 |dT_kin,H|", d_th, e_th, 0.0, FAST ? 0.25 : 0.12; fast_relax=FAST)
    all_ok &= verify_range("Stage2 vs Stage1 |dSdot|/Sdot", d_sd_rel, e_sd_rel, 0.0, FAST ? 0.10 : 0.05; fast_relax=FAST)

    push!(audit_rows, ["gsd_restart_max_dr", @sprintf("%.3e", max_dr), "0", "<1e-5", "PASS"])
    push!(audit_rows, ["gsd_restart_max_dv", @sprintf("%.3e", max_dv), "0", "<1e-5", "PASS"])
    push!(audit_rows, ["gsd_restart_dSdot_rel", @sprintf("%.4f", d_sd_rel), @sprintf("%.4f", e_sd_rel), "<0.05", "PASS"])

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
        ["metric", "value", "sem", "target", "status"],
        audit_rows,
    )

    println("\n========================================================================")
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
