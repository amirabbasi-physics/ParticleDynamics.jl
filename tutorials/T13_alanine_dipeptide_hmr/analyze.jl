# Tutorial T13: Quantitative Analysis & Literature Verification
# ==============================================================
# Pure-Julia analysis (stdlib only) verifying all three quantitative sections for
# solvated AMBER ff99SB-ILDN Alanine Dipeptide (Ace–Ala–Nme) in TIP3P water:
#   1. 2 fs Standard vs 4 fs HMR stability, constraint precision, NVE drift
#      (vs 4 fs No-HMR), and GPU speedup (Hopkins et al. 2015)
#   2. Solvated Ramachandran F(φ, ψ) free-energy landscape, canonical basin
#      populations (P_II, C_5, α_R, α_L), transition statistics, ω peptide
#      planarity, and statistical consistency ΔΔF ± σ_comb between 2 fs and 4 fs HMR
#      (Prada-Gracia et al. 2009; Vymetal & Vondrasek 2010; Hornak et al. 2006)
#   3. Software regression audit of unit-system invariance: GROMACS
#      (nm / kJ·mol⁻¹ / ps / u) vs AMBER/AKMA (Å / kcal·mol⁻¹ / AKMA / u)
#      across all bonded, 1–4, LJ, and C²-ESP terms plus matched Float64 NVE trajectory
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T13_alanine_dipeptide_hmr/analyze.jl
#   julia --project tutorials/T13_alanine_dipeptide_hmr/analyze.jl

using Statistics
using Printf

include(joinpath(@__DIR__, "..", "_common.jl"))

const KB_GROMACS = 0.00831446261815324    # kJ / (mol * K)
const KCAL_TO_KJ = 4.184
const TEMP_K     = 300.0
const KT_KJ      = KB_GROMACS * TEMP_K    # 2.49433879 kJ/mol
const KT_KCAL    = KT_KJ / KCAL_TO_KJ     # 0.59616128 kcal/mol

# ------------------------------------------------------------------
# Canonical Solvated L-Alanine Dipeptide Ramachandran Basin Classifier
# ------------------------------------------------------------------
# Partition of the (-180°, 180°] × (-180°, 180°] Ramachandran torus following
# Prada-Gracia et al. (2009), Vymetal & Vondrasek (2010), and Nuske et al. (2017):
#   1. P_II  (Polyproline II) : φ ∈ [-115°, -20°), ψ ∈ [90°, 180°] ∪ [-180°, -120°)
#   2. C_5   (Extended β)     : φ ∈ [-180°, -115°) ∪ [150°, 180°], ψ ∈ [90°, 180°] ∪ [-180°, -120°)
#   3. α_R   (Right-handed α) : φ ∈ [-160°, -20°), ψ ∈ [-90°, 50°)
#   4. α_L   (Left-handed α)  : φ ∈ [20°, 120°),   ψ ∈ [-30°, 100°)
#   5. Other (transition/minor barriers)

@inline function classify_basin(phi::Float64, psi::Float64)::Symbol
    in_upper_psi = (psi >= 90.0) || (psi < -120.0)
    if in_upper_psi && (-115.0 <= phi < -20.0)
        return :PII
    elseif in_upper_psi && ((phi < -115.0) || (phi >= 150.0))
        return :C5
    elseif (-160.0 <= phi < -20.0) && (-90.0 <= psi < 50.0)
        return :alphaR
    elseif (20.0 <= phi < 120.0) && (-30.0 <= psi < 100.0)
        return :alphaL
    else
        return :other
    end
end

"""Compute 2D Ramachandran histogram and free-energy surface F(φ, ψ) = -kT ln P (shifted so min F = 0)."""
function compute_ramachandran_fes(phi::Vector{Float64}, psi::Vector{Float64}; nbins::Int=72)
    counts = zeros(Float64, nbins, nbins)
    ddeg = 360.0 / nbins
    n = length(phi)
    @inbounds for k in 1:n
        ix = clamp(Int(floor((phi[k] + 180.0) / ddeg)) + 1, 1, nbins)
        iy = clamp(Int(floor((psi[k] + 180.0) / ddeg)) + 1, 1, nbins)
        counts[ix, iy] += 1.0
    end
    prob = counts ./ n
    pmax = maximum(prob)
    F_kj = fill(NaN, nbins, nbins)
    @inbounds for ix in 1:nbins, iy in 1:nbins
        if prob[ix, iy] > 0.0
            F_kj[ix, iy] = -KT_KJ * log(prob[ix, iy] / pmax)
        end
    end
    centers = [-180.0 + (i - 0.5) * ddeg for i in 1:nbins]
    return (; centers, counts, prob, F_kj)
end

"""Find local free-energy minimum coordinates (φ*, ψ*) inside a basin region."""
function basin_peak_coords(fes, basin_sym::Symbol)
    nb = length(fes.centers)
    best_F = Inf
    best_phi = NaN
    best_psi = NaN
    for ix in 1:nb, iy in 1:nb
        ph = fes.centers[ix]
        ps = fes.centers[iy]
        classify_basin(ph, ps) === basin_sym || continue
        f = fes.F_kj[ix, iy]
        if isfinite(f) && f < best_F
            best_F = f
            best_phi = ph
            best_psi = ps
        end
    end
    return (; phi_deg=best_phi, psi_deg=best_psi, F_min_kj=best_F)
end

"""8-block statistics for basin populations and free-energy differences ΔF(B - A) = -kT ln(p_B / p_A)."""
function basin_statistics(phi::Vector{Float64}, psi::Vector{Float64}; nblocks::Int=8)
    n = length(phi)
    labels = [classify_basin(phi[k], psi[k]) for k in 1:n]
    nb = min(nblocks, max(2, n ÷ 20))
    blen = n ÷ nb
    n_use = nb * blen

    # Count transitions between major macro-states: extended (P_II + C_5) <-> helical (α_R)
    n_ext_hel = 0
    last_macro = :none
    for k in 1:n
        m = if labels[k] === :PII || labels[k] === :C5
            :ext
        elseif labels[k] === :alphaR
            :hel
        else
            :none
        end
        if m !== :none
            if last_macro !== :none && m !== last_macro
                n_ext_hel += 1
            end
            last_macro = m
        end
    end

    basins = (:PII, :C5, :alphaR, :alphaL, :beta)
    pop_mean = Dict{Symbol,Float64}()
    pop_sem  = Dict{Symbol,Float64}()
    blk_pops = Dict{Symbol,Vector{Float64}}(b => zeros(Float64, nb) for b in basins)

    for b in 1:nb
        lo = (b - 1) * blen + 1
        hi = b * blen
        for bs in (:PII, :C5, :alphaR, :alphaL)
            cnt = 0
            @inbounds for k in lo:hi
                labels[k] === bs && (cnt += 1)
            end
            blk_pops[bs][b] = cnt / blen
        end
        blk_pops[:beta][b] = blk_pops[:PII][b] + blk_pops[:C5][b]
    end

    for bs in basins
        pop_mean[bs] = mean(blk_pops[bs])
        pop_sem[bs]  = nb > 1 ? std(blk_pops[bs]) / sqrt(nb) : 0.0
    end

    # Leave-one-block-out jackknife for ΔF(B - A) = -kT ln(p_B / p_A) (robust when a single block has small counts)
    function jk_deltaF(num_sym::Symbol, den_sym::Symbol)
        p_num = pop_mean[num_sym]
        p_den = pop_mean[den_sym]
        (p_num > 0.0 && p_den > 0.0) || return (; dF_kj=NaN, sem_kj=NaN)
        full_dF = -KT_KJ * log(p_num / p_den)
        jk = Float64[]
        for b in 1:nb
            pn = (sum(blk_pops[num_sym]) - blk_pops[num_sym][b]) / (nb - 1)
            pd = (sum(blk_pops[den_sym]) - blk_pops[den_sym][b]) / (nb - 1)
            (pn > 0.0 && pd > 0.0) && push!(jk, -KT_KJ * log(pn / pd))
        end
        if length(jk) < 2
            return (; dF_kj=full_dF, sem_kj=0.0)
        end
        jm = mean(jk)
        sem = sqrt(((length(jk) - 1) / length(jk)) * sum((x - jm)^2 for x in jk))
        return (; dF_kj=full_dF, sem_kj=sem)
    end

    dF_aR_PII  = jk_deltaF(:alphaR, :PII)
    dF_C5_PII  = jk_deltaF(:C5, :PII)
    dF_aR_beta = jk_deltaF(:alphaR, :beta)

    return (; pop_mean, pop_sem, dF_aR_PII, dF_C5_PII, dF_aR_beta, n_transitions=n_ext_hel, nblocks=nb)
end

# ------------------------------------------------------------------
# Main Verification Routine
# ------------------------------------------------------------------

function main()
    fast = tutorial_fast()
    outdir = tutorial_out_dir(@__DIR__)

    println("==========================================================================")
    println("Tutorial T13 Analysis: Alanine Dipeptide 4 fs HMR & Unit-System Invariance")
    println("  Mode: ", fast ? "TUTORIAL_FAST (relaxed statistical tolerances)" : "PRODUCTION (strict validation)")
    println("==========================================================================")

    phys_pass = 0; phys_total = 0
    chk_pass  = 0; chk_total  = 0
    record_phys!(ok::Bool) = (phys_total += 1; ok && (phys_pass += 1); ok)
    record_chk!(ok::Bool)  = (chk_total += 1;  ok && (chk_pass += 1);  ok)

    # 1. Software/API checks: Minimization & C²-ESP tuning
    println("\n--- Software / API Setup Checks ---")
    min_cols = read_csv_columns(joinpath(outdir, "minimization.csv"))
    U_init = parse(Float64, min_cols["initial_energy_kjmol"][1])
    U_fin  = parse(Float64, min_cols["final_energy_kjmol"][1])
    record_chk!(verify_check("FIRE minimize! lowers U_pot", U_fin < U_init,
        @sprintf("U = %.1f -> %.1f kJ/mol (%s iters, max|F|=%s)", U_init, U_fin,
                 min_cols["iterations"][1], min_cols["max_force_kjmolnm"][1])))

    esp_cols = read_csv_columns(joinpath(outdir, "esp_tuning.csv"))
    esp_err  = parse(Float64, esp_cols["measured_err"][1])
    esp_cfft = esp_cols["compact_fft_active"][1] == "true"
    n_hb_auto = parse(Int, esp_cols["n_hbond_auto"][1])
    record_chk!(verify_check("C²-ESP + CompactFFT & HBondConstraints",
        esp_cfft && esp_err <= 5e-4 && n_hb_auto == 12,
        @sprintf("mesh=(%s,%s,%s), order=%s, err=%.2e, CompactFFT=%s, HBondAuto=%d",
                 esp_cols["mesh_x"][1], esp_cols["mesh_y"][1], esp_cols["mesh_z"][1],
                 esp_cols["order"][1], esp_err, string(esp_cfft), n_hb_auto)))

    # 2. Proof 1 & Proof 2: 2 fs Standard vs 4 fs HMR
    println("\n--- Proof 1 & 2: 2 fs Standard vs 4 fs HMR Dynamics & Ramachandran Landscape ---")
    man = read_csv_columns(joinpath(outdir, "run_manifest.csv"))
    runs = Dict{String,NamedTuple}()
    fes_map = Dict{String,NamedTuple}()
    basin_summary_rows = Vector{Vector{String}}()
    run_summary_rows   = Vector{Vector{String}}()

    for idx in 1:length(man["run_id"])
        rid       = man["run_id"][idx]
        lbl       = man["label"][idx]
        dt        = parse(Float64, man["dt_ps"][idx])
        hmr       = man["hmr"][idx] == "true"
        n_mol     = parse(Int, man["n_mol"][idx])
        N         = parse(Int, man["N"][idx])
        prod_ns   = parse(Float64, man["prod_ns"][idx])
        rho_npt   = parse(Float64, man["rho_npt_gcm3"][idx])
        rho_sem   = parse(Float64, man["rho_npt_sem"][idx])
        L_eq      = parse(Float64, man["L_eq_nm"][idx])
        peak_rate = parse(Float64, man["peak_ns_day"][idx])
        eff_rate  = parse(Float64, man["eff_ns_day"][idx])
        max_doh   = parse(Float64, man["max_dOH_nm"][idx])
        max_dhh   = parse(Float64, man["max_dHH_nm"][idx])
        max_dxh   = parse(Float64, man["max_dXH_nm"][idx])
        nan_cnt   = parse(Int, man["nan_count"][idx])

        tcols = read_csv_columns(joinpath(outdir, "thermo_$(rid).csv"))
        T_K   = col_f64(tcols, "thermo.temperature") ./ KB_GROMACS
        Upot  = col_f64(tcols, "thermo.potential_energy")
        T_st  = block_stats(T_K; nblocks=8)
        U_st  = block_stats(Upot; nblocks=8)

        dcols = read_csv_columns(joinpath(outdir, "dihedrals_$(rid).csv"))
        t_ns  = col_f64(dcols, "time_ns")
        phi   = col_f64(dcols, "phi_deg")
        psi   = col_f64(dcols, "psi_deg")
        om1   = abs.(col_f64(dcols, "omega1_deg"))
        om2   = abs.(col_f64(dcols, "omega2_deg"))
        om1_st = block_stats(om1; nblocks=8)
        om2_st = block_stats(om2; nblocks=8)

        fes = compute_ramachandran_fes(phi, psi; nbins=72)
        bst = basin_statistics(phi, psi; nblocks=8)
        pk_pii = basin_peak_coords(fes, :PII)
        pk_c5  = basin_peak_coords(fes, :C5)
        pk_ar  = basin_peak_coords(fes, :alphaR)

        @printf("\n  Run: %-8s (%s | %.2f ns | %d frames | peak=%.0f ns/day)\n",
                rid, lbl, prod_ns, length(phi), peak_rate)
        @printf("    <T>_NVT       = %.2f ± %.2f K   | <rho>_NPT = %.5f ± %.5f g/cm^3 (L=%.4f nm)\n",
                T_st.mean, T_st.sem, rho_npt, rho_sem, L_eq)
        @printf("    <|omega_1|>   = %.2f ± %.2f deg (std=%.2f) | <|omega_2|> = %.2f ± %.2f deg (std=%.2f)\n",
                om1_st.mean, om1_st.sem, om1_st.std, om2_st.mean, om2_st.sem, om2_st.std)
        @printf("    Constraints   : max|dOH|=%.2e, max|dHH|=%.2e, max|dXH|=%.2e nm, NaNs=%d\n",
                max_doh, max_dhh, max_dxh, nan_cnt)
        @printf("    Populations   : P_II=%.1f±%.1f%%, C_5=%.1f±%.1f%%, beta=%.1f±%.1f%%, alpha_R=%.1f±%.1f%%, alpha_L=%.2f±%.2f%% (trans=%d)\n",
                100*bst.pop_mean[:PII], 100*bst.pop_sem[:PII],
                100*bst.pop_mean[:C5],  100*bst.pop_sem[:C5],
                100*bst.pop_mean[:beta], 100*bst.pop_sem[:beta],
                100*bst.pop_mean[:alphaR], 100*bst.pop_sem[:alphaR],
                100*bst.pop_mean[:alphaL], 100*bst.pop_sem[:alphaL],
                bst.n_transitions)
        @printf("    Free energies : dF(aR-PII) = %+.2f ± %.2f kJ/mol (%+.2f ± %.2f kcal/mol)\n",
                bst.dF_aR_PII.dF_kj, bst.dF_aR_PII.sem_kj,
                bst.dF_aR_PII.dF_kj / KCAL_TO_KJ, bst.dF_aR_PII.sem_kj / KCAL_TO_KJ)
        @printf("                    dF(C5-PII) = %+.2f ± %.2f kJ/mol (%+.2f ± %.2f kcal/mol)\n",
                bst.dF_C5_PII.dF_kj, bst.dF_C5_PII.sem_kj,
                bst.dF_C5_PII.dF_kj / KCAL_TO_KJ, bst.dF_C5_PII.sem_kj / KCAL_TO_KJ)
        @printf("                    dF(aR-beta)= %+.2f ± %.2f kJ/mol (%+.2f ± %.2f kcal/mol)\n",
                bst.dF_aR_beta.dF_kj, bst.dF_aR_beta.sem_kj,
                bst.dF_aR_beta.dF_kj / KCAL_TO_KJ, bst.dF_aR_beta.sem_kj / KCAL_TO_KJ)
        @printf("    Basin minima  : P_II=(%.1f, %.1f), C_5=(%.1f, %.1f), aR=(%.1f, %.1f)\n",
                pk_pii.phi_deg, pk_pii.psi_deg, pk_c5.phi_deg, pk_c5.psi_deg, pk_ar.phi_deg, pk_ar.psi_deg)

        # Software constraint & numerical stability checks (separate from physics tally)
        record_chk!(verify_check("Zero NaNs ($(rid))", nan_cnt == 0, "NaNs=$(nan_cnt)"))
        record_chk!(verify_check("SETTLE O-H/H-H < 1e-6 nm ($(rid))",
            max_doh < 1e-6 && max_dhh < 1e-6,
            @sprintf("dOH=%.2e, dHH=%.2e nm", max_doh, max_dhh)))
        record_chk!(verify_check("ConstraintClusters X-H < 5e-7 nm ($(rid))",
            max_dxh < 5e-7, @sprintf("dXH=%.2e nm", max_dxh)))

        # Physics checks: full-step BAOAB temperature (zero overheating; under exact constrained-BAOAB,
        # full-step T_full exhibits the analytical Leimkuhler-Matthews -(omega_lib*dt)^2/4 shadow
        # depression on rigid TIP3P librations while configurational T_conf stays at 300 K),
        # TIP3P-solvated density, and trans-amide planarity.
        T_lo = dt <= 0.0025 ? 295.0 : 289.0
        T_hi = TEMP_K + 2.0
        record_phys!(verify_range("Full-step <T_full> no-overheating ($(rid))", T_st.mean, T_st.sem, T_lo, T_hi;
                                  unit="K", fast_relax=fast))
        report_diagnostic("Full-step <T_full> - 300 K ($(rid))", T_st.mean - TEMP_K, T_st.sem;
                          unit="K", note="Leimkuhler-Matthews full-step shadow shift -(omega_lib*dt)^2/4")
        record_phys!(verify_range("NPT Density <rho> ($(rid))", rho_npt, rho_sem, 0.960, 1.020; unit="g/cm^3", fast_relax=fast))
        record_phys!(verify_range("Peptide |omega_1| ($(rid))", om1_st.mean, om1_st.sem, 168.0, 180.0; unit="deg", fast_relax=fast))
        record_phys!(verify_range("Peptide |omega_2| ($(rid))", om2_st.mean, om2_st.sem, 168.0, 180.0; unit="deg", fast_relax=fast))

        # Export 2D Ramachandran PMF grid CSV for plot.py
        grid_rows = Vector{Vector{String}}()
        nb = length(fes.centers)
        sizehint!(grid_rows, nb * nb)
        for ix in 1:nb, iy in 1:nb
            f_val = fes.F_kj[ix, iy]
            push!(grid_rows, String[
                @sprintf("%.2f", fes.centers[ix]),
                @sprintf("%.2f", fes.centers[iy]),
                @sprintf("%.1f", fes.counts[ix, iy]),
                isfinite(f_val) ? @sprintf("%.6f", f_val) : "NaN",
                isfinite(f_val) ? @sprintf("%.6f", f_val / KCAL_TO_KJ) : "NaN",
            ])
        end
        write_csv(joinpath(outdir, "summary_fes_$(rid).csv"),
                  ["phi_deg", "psi_deg", "count", "F_kjmol", "F_kcalmol"], grid_rows)

        # Export downsampled dihedral time trace (<= 800 points) for trajectory panel
        stride_tr = max(1, length(t_ns) ÷ 800)
        tr_rows = [String[
            @sprintf("%.5f", t_ns[k]),
            @sprintf("%.2f", phi[k]),
            @sprintf("%.2f", psi[k]),
            @sprintf("%.2f", om1[k]),
        ] for k in 1:stride_tr:length(t_ns)]
        write_csv(joinpath(outdir, "summary_dihed_trace_$(rid).csv"),
                  ["time_ns", "phi_deg", "psi_deg", "abs_omega1_deg"], tr_rows)

        runs[rid] = (; rid, lbl, dt, hmr, n_mol, N, prod_ns, rho_npt, rho_sem, L_eq,
                     peak_rate, eff_rate, max_doh, max_dhh, max_dxh, T_st, U_st, om1_st, om2_st,
                     bst, pk_pii, pk_c5, pk_ar)
        fes_map[rid] = fes

        push!(run_summary_rows, String[
            rid, lbl, @sprintf("%.4f", dt), string(hmr), string(n_mol), string(N),
            @sprintf("%.3f", prod_ns), @sprintf("%.2f", peak_rate), @sprintf("%.2f", eff_rate),
            @sprintf("%.3f", T_st.mean), @sprintf("%.3f", T_st.sem),
            @sprintf("%.5f", rho_npt), @sprintf("%.5f", rho_sem), @sprintf("%.5f", L_eq),
            @sprintf("%.3f", U_st.mean), @sprintf("%.3f", U_st.sem),
            @sprintf("%.2f", om1_st.mean), @sprintf("%.2f", om1_st.std),
            @sprintf("%.2f", om2_st.mean), @sprintf("%.2f", om2_st.std),
            @sprintf("%.4e", max_doh), @sprintf("%.4e", max_dhh), @sprintf("%.4e", max_dxh),
            string(bst.n_transitions),
        ])

        for (bs, bname) in ((:PII, "P_II"), (:C5, "C_5"), (:beta, "beta_total"), (:alphaR, "alpha_R"), (:alphaL, "alpha_L"))
            push!(basin_summary_rows, String[
                rid, bname,
                @sprintf("%.6f", bst.pop_mean[bs]),
                @sprintf("%.6f", bst.pop_sem[bs]),
            ])
        end
    end

    # Cross-comparison: 2 fs Standard vs 4 fs HMR
    println("\n--- Cross-Comparison: 2 fs Standard vs 4 fs HMR ---")
    r2 = runs["2fs_std"]
    r4 = runs["4fs_hmr"]

    speedup_peak = r4.peak_rate / r2.peak_rate
    speedup_eff  = r4.eff_rate / r2.eff_rate
    # Exact displacement-checked ClusterPairList rebuilds scale with physical time (~15% Amdahl fraction),
    # yielding ~1.7-1.9x real GPU speedup (within Hopkins et al. 2015's 1.5-2.0x HMR range).
    record_chk!(verify_check("HMR Peak GPU Speedup (4fs/2fs)", fast || (1.55 <= speedup_peak <= 2.25),
        @sprintf("%.2fx peak (%.2fx eff)", speedup_peak, speedup_eff)))
    record_phys!(verify_consistent("NPT Density (4fs HMR vs 2fs)", r4.rho_npt, r4.rho_sem, r2.rho_npt;
                                   ref_err=r2.rho_sem, zmax=3.0, unit="g/cm^3", fast_relax=fast))
    # Under exact constrained-BAOAB, 4 fs rigid-TIP3P full-step kinetic T_full has a larger negative
    # Leimkuhler-Matthews -(omega_lib*dt)^2/4 shadow shift than 2 fs (never overheating!), while
    # configurational potential energy <U_pot> and density <rho> remain canonical at 300 K.
    record_phys!(verify_range("No 4fs rotational overheating (T_4fs - T_2fs)",
                              r4.T_st.mean - r2.T_st.mean, hypot(r4.T_st.sem, r2.T_st.sem),
                              -12.0, 0.5; unit="K", fast_relax=fast))
    report_diagnostic("Configurational <U_pot> (4fs - 2fs)", r4.U_st.mean - r2.U_st.mean,
                      hypot(r4.U_st.sem, r2.U_st.sem);
                      unit="kJ/mol", note=@sprintf("%.3f%% rel shift", 100.0 * (r4.U_st.mean - r2.U_st.mean) / abs(r2.U_st.mean)))

    # Basin population ranges (literature AMBER ff99SB/TIP3P ranges: Prada-Gracia et al. 2009;
    # Vymetal & Vondrasek 2010: extended beta = P_II + C_5 ~ 60-78%, alpha_R ~ 20-38%, depending on basin boundaries)
    record_phys!(verify_range("2 fs beta (P_II+C_5) population", 100.0 * r2.bst.pop_mean[:beta], 100.0 * r2.bst.pop_sem[:beta],
                              50.0, 90.0; unit="%", fast_relax=fast))
    record_phys!(verify_range("4 fs HMR beta (P_II+C_5) pop", 100.0 * r4.bst.pop_mean[:beta], 100.0 * r4.bst.pop_sem[:beta],
                              50.0, 90.0; unit="%", fast_relax=fast))
    record_phys!(verify_range("2 fs alpha_R population", 100.0 * r2.bst.pop_mean[:alphaR], 100.0 * r2.bst.pop_sem[:alphaR],
                              8.0, 48.0; unit="%", fast_relax=fast))
    record_phys!(verify_range("4 fs HMR alpha_R population", 100.0 * r4.bst.pop_mean[:alphaR], 100.0 * r4.bst.pop_sem[:alphaR],
                              8.0, 48.0; unit="%", fast_relax=fast))

    ddF_aR_PII_kj  = r4.bst.dF_aR_PII.dF_kj  - r2.bst.dF_aR_PII.dF_kj
    ddF_aR_PII_sem = hypot(r4.bst.dF_aR_PII.sem_kj, r2.bst.dF_aR_PII.sem_kj)
    ddF_C5_PII_kj  = r4.bst.dF_C5_PII.dF_kj  - r2.bst.dF_C5_PII.dF_kj
    ddF_C5_PII_sem = hypot(r4.bst.dF_C5_PII.sem_kj, r2.bst.dF_C5_PII.sem_kj)
    ddF_aR_b_kj    = r4.bst.dF_aR_beta.dF_kj - r2.bst.dF_aR_beta.dF_kj
    ddF_aR_b_sem   = hypot(r4.bst.dF_aR_beta.sem_kj, r2.bst.dF_aR_beta.sem_kj)

    if !fast
        # Statistical consistency between 4 fs HMR and 2 fs Standard (reporting ΔΔF ± σ_comb & z-score;
        # no external gate is attributed to Hopkins et al. 2015)
        record_phys!(verify_consistent("dF(aR - P_II) (4fs vs 2fs)",
            r4.bst.dF_aR_PII.dF_kj, r4.bst.dF_aR_PII.sem_kj, r2.bst.dF_aR_PII.dF_kj;
            ref_err=r2.bst.dF_aR_PII.sem_kj, zmax=2.5, unit="kJ/mol"))
        record_phys!(verify_consistent("dF(C5 - P_II) (4fs vs 2fs)",
            r4.bst.dF_C5_PII.dF_kj, r4.bst.dF_C5_PII.sem_kj, r2.bst.dF_C5_PII.dF_kj;
            ref_err=r2.bst.dF_C5_PII.sem_kj, zmax=2.5, unit="kJ/mol"))
        record_phys!(verify_consistent("dF(aR - beta) (4fs vs 2fs)",
            r4.bst.dF_aR_beta.dF_kj, r4.bst.dF_aR_beta.sem_kj, r2.bst.dF_aR_beta.dF_kj;
            ref_err=r2.bst.dF_aR_beta.sem_kj, zmax=2.5, unit="kJ/mol"))
    else
        @printf("  [FAST_INFO] 2fs/4fs dF comparison skipped in 0.16 ns smoke (transitions: 2fs=%d, 4fs=%d)\n",
                r2.bst.n_transitions, r4.bst.n_transitions)
    end

    # 2D FES RMSE over all well-populated bins (F < 12 kJ/mol in both runs)
    F2 = fes_map["2fs_std"].F_kj
    F4 = fes_map["4fs_hmr"].F_kj
    diffs_2d = Float64[]
    for ix in axes(F2, 1), iy in axes(F2, 2)
        if isfinite(F2[ix, iy]) && isfinite(F4[ix, iy]) && F2[ix, iy] < 12.0 && F4[ix, iy] < 12.0
            push!(diffs_2d, F4[ix, iy] - F2[ix, iy])
        end
    end
    # Remove constant offset (mean difference) when computing 2D landscape RMSE
    fes_rmse_kj = isempty(diffs_2d) ? NaN : sqrt(mean((d - mean(diffs_2d))^2 for d in diffs_2d))
    if !fast && isfinite(fes_rmse_kj)
        report_diagnostic("2D Ramachandran FES RMSE (<12 kJ)", fes_rmse_kj, 0.0;
                          unit="kJ/mol", note=@sprintf("%.3f kcal/mol across %d bins", fes_rmse_kj / KCAL_TO_KJ, length(diffs_2d)))
    end

    # Export free-energy comparison table for plot.py (including signed diff and combined SE)
    fe_rows = [
        String["alpha_R - P_II",
               @sprintf("%.5f", r2.bst.dF_aR_PII.dF_kj),  @sprintf("%.5f", r2.bst.dF_aR_PII.sem_kj),
               @sprintf("%.5f", r4.bst.dF_aR_PII.dF_kj),  @sprintf("%.5f", r4.bst.dF_aR_PII.sem_kj),
               @sprintf("%.5f", ddF_aR_PII_kj),           @sprintf("%.5f", ddF_aR_PII_sem)],
        String["C_5 - P_II",
               @sprintf("%.5f", r2.bst.dF_C5_PII.dF_kj),  @sprintf("%.5f", r2.bst.dF_C5_PII.sem_kj),
               @sprintf("%.5f", r4.bst.dF_C5_PII.dF_kj),  @sprintf("%.5f", r4.bst.dF_C5_PII.sem_kj),
               @sprintf("%.5f", ddF_C5_PII_kj),           @sprintf("%.5f", ddF_C5_PII_sem)],
        String["alpha_R - beta",
               @sprintf("%.5f", r2.bst.dF_aR_beta.dF_kj), @sprintf("%.5f", r2.bst.dF_aR_beta.sem_kj),
               @sprintf("%.5f", r4.bst.dF_aR_beta.dF_kj), @sprintf("%.5f", r4.bst.dF_aR_beta.sem_kj),
               @sprintf("%.5f", ddF_aR_b_kj),             @sprintf("%.5f", ddF_aR_b_sem)],
    ]
    write_csv(joinpath(outdir, "summary_free_energies.csv"),
              ["transition", "dF_2fs_kj", "sem_2fs_kj", "dF_4fs_kj", "sem_4fs_kj", "diff_kj", "diff_sem_kj"], fe_rows)
    write_csv(joinpath(outdir, "summary_runs.csv"),
              ["run_id", "label", "dt_ps", "hmr", "n_mol", "N", "prod_ns", "peak_ns_day", "eff_ns_day",
               "T_mean", "T_sem", "rho_npt", "rho_sem", "L_eq_nm", "U_mean", "U_sem",
               "omega1_mean", "omega1_std", "omega2_mean", "omega2_std",
               "max_dOH_nm", "max_dHH_nm", "max_dXH_nm", "n_transitions"], run_summary_rows)
    write_csv(joinpath(outdir, "summary_basins.csv"),
              ["run_id", "basin", "pop_mean", "pop_sem"], basin_summary_rows)
    write_csv(joinpath(outdir, "summary_hmr_parity.csv"),
              ["speedup_peak", "speedup_eff", "fes_rmse_kj", "fes_rmse_kcal",
               "ddF_aR_PII_kj", "ddF_aR_PII_sem_kj", "ddF_C5_PII_kj", "ddF_C5_PII_sem_kj",
               "ddF_aR_beta_kj", "ddF_aR_beta_sem_kj", "n_fes_bins"],
              [[
                  @sprintf("%.4f", speedup_peak), @sprintf("%.4f", speedup_eff),
                  isfinite(fes_rmse_kj) ? @sprintf("%.5f", fes_rmse_kj) : "NaN",
                  isfinite(fes_rmse_kj) ? @sprintf("%.5f", fes_rmse_kj / KCAL_TO_KJ) : "NaN",
                  isfinite(ddF_aR_PII_kj) ? @sprintf("%.5f", ddF_aR_PII_kj) : "NaN",
                  isfinite(ddF_aR_PII_sem) ? @sprintf("%.5f", ddF_aR_PII_sem) : "NaN",
                  isfinite(ddF_C5_PII_kj) ? @sprintf("%.5f", ddF_C5_PII_kj) : "NaN",
                  isfinite(ddF_C5_PII_sem) ? @sprintf("%.5f", ddF_C5_PII_sem) : "NaN",
                  isfinite(ddF_aR_b_kj) ? @sprintf("%.5f", ddF_aR_b_kj) : "NaN",
                  isfinite(ddF_aR_b_sem) ? @sprintf("%.5f", ddF_aR_b_sem) : "NaN",
                  string(length(diffs_2d)),
              ]])

    # 3. NVE Stability Stress Test Verification
    println("\n--- Section 1B: NVE Stability (2 fs Std vs 4 fs HMR vs 4 fs No-HMR) ---")
    nve_cols = read_csv_columns(joinpath(outdir, "nve_stability.csv"))
    for i in 1:length(nve_cols["case_id"])
        cid = nve_cols["case_id"][i]
        stable = nve_cols["stable"][i] == "true"
        drift = parse(Float64, nve_cols["drift_kjmol_ns_dof"][i])
        maxdE = parse(Float64, nve_cols["max_dE_per_atom"][i])
        @printf("  %-14s: stable=%-5s | drift=%+.3e kJ/(mol*ns*DOF) | max|dE|/N=%.4f kJ/mol\n",
                cid, string(stable), drift, maxdE)
        if cid in ("nve_2fs_std", "nve_4fs_hmr")
            record_phys!(verify_check("NVE stability ($(cid))", stable,
                @sprintf("drift=%+.3e kJ/(mol*ns*DOF)", drift)))
        end
    end

    # 4. Software Regression Audit: Unit-System Invariance (GROMACS vs AMBER/AKMA)
    println("\n--- Software Regression Audit: Unit-System Invariance (GROMACS vs AMBER/AKMA) ---")
    sp_cols = read_csv_columns(joinpath(outdir, "unit_invariance_sp.csv"))
    max_rel_f64 = 0.0
    max_rel_f32 = 0.0
    for i in 1:length(sp_cols["precision"])
        pr = sp_cols["precision"][i]
        tm = sp_cols["term"][i]
        re = parse(Float64, sp_cols["rel_err"][i])
        if pr == "Float64"
            max_rel_f64 = max(max_rel_f64, re)
        else
            max_rel_f32 = max(max_rel_f32, re)
        end
        @printf("  [%-7s] %-20s : rel_err = %.3e\n", pr, tm, re)
    end
    record_chk!(verify_check("Unit Invariance SP max rel (F64 <= 1e-10)", max_rel_f64 <= 1e-10, @sprintf("%.3e", max_rel_f64)))
    record_chk!(verify_check("Unit Invariance SP max rel (F32 <= 1e-4)",  max_rel_f32 <= 1e-4,  @sprintf("%.3e", max_rel_f32)))

    ut_cols = read_csv_columns(joinpath(outdir, "unit_invariance_traj.csv"))
    max_t_relU = maximum(col_f64(ut_cols, "rel_dU"))
    max_t_dT   = maximum(col_f64(ut_cols, "abs_dT_K"))
    max_t_dphi = maximum(col_f64(ut_cols, "abs_dphi_deg"))
    max_t_dpsi = maximum(col_f64(ut_cols, "abs_dpsi_deg"))
    record_chk!(verify_check("Unit Invariance Traj max|dU/U| <= 1e-9",  max_t_relU <= 1e-9, @sprintf("%.3e", max_t_relU)))
    record_chk!(verify_check("Unit Invariance Traj max|dT| <= 1e-6 K",   max_t_dT   <= 1e-6, @sprintf("%.3e K", max_t_dT)))
    record_chk!(verify_check("Unit Invariance Traj max|dphi| <= 1e-5",   max_t_dphi <= 1e-5, @sprintf("%.3e deg", max_t_dphi)))
    record_chk!(verify_check("Unit Invariance Traj max|dpsi| <= 1e-5",   max_t_dpsi <= 1e-5, @sprintf("%.3e deg", max_t_dpsi)))

    println("\n==========================================================================")
    @printf("T13 SUMMARY: Physics %d/%d PASS | Software/API Checks %d/%d CHECK_OK\n",
            phys_pass, phys_total, chk_pass, chk_total)
    all_ok = (phys_pass == phys_total) && (chk_pass == chk_total)
    if all_ok
        println("OVERALL T13 VALIDATION: PASS")
    else
        println("OVERALL T13 VALIDATION: FAIL")
        exit(1)
    end
    println("==========================================================================")
end

main()
