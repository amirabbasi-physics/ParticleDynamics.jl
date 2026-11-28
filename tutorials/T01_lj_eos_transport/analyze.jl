# Tutorial T01: Quantitative Analysis & Literature Verification
# ==============================================================
# Pure-Julia analysis (stdlib only) comparing GPU simulation output against:
#   1. Empirical 33-parameter MBWR equation of state of Johnson, Zollweg & Gubbins
#      (1993), Mol. Phys. 78, 591-618 (Tables 5-7, gamma = 3; ~0.5-1% pressure fit
#      uncertainty at dense liquid states; see also Thol et al. 2016, J. Phys.
#      Chem. Ref. Data 45, 023101).
#   2. Truncated-and-shifted Lennard-Jones (LJTS, rc = 2.5) fluid reported as a
#      distinct thermodynamic model (see Thol et al. 2015, Int. J. Thermophys.
#      36, 25-43) rather than validated against the full-LJ correlation.
#   3. Self-diffusion benchmarks of Meier, Laesecke & Kabelac (2004),
#      J. Chem. Phys. 121, 9526-9535, with Einstein MSD vs Green-Kubo VACF
#      comparison and Yeh & Hummer (2004), J. Phys. Chem. B 108, 15873
#      finite-size correction applied at a single box size N.
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T01_lj_eos_transport/analyze.jl
#   julia --project tutorials/T01_lj_eos_transport/analyze.jl

using Statistics
using Printf

include(joinpath(@__DIR__, "..", "_common.jl"))

# ------------------------------------------------------------------
# 1. Empirical 33-parameter Johnson, Zollweg & Gubbins (1993) MBWR EOS
#    (32 linear coefficients x[1..32] + nonlinear gamma = 3.0)
# ------------------------------------------------------------------

const JZG_GAMMA = 3.0
const JZG_X = (
     0.8623085097507421,       # x1
     2.976218765822098,        # x2
    -8.402230115796038,        # x3
     0.1054136629203555,       # x4
    -0.8564583828174598,       # x5
     1.582759470107601,        # x6
     0.7639421948305453,       # x7
     1.753173414312048,        # x8
     2.798291772190376e03,     # x9
    -4.8394220260857657e-2,    # x10
     0.9963265197721935,       # x11
    -3.698000291272493e01,     # x12
     2.084012299434647e01,     # x13
     8.305402124717285e01,     # x14
    -9.574799715203068e02,     # x15
    -1.477746229234994e02,     # x16
     6.398607852471505e01,     # x17
     1.603993673294834e01,     # x18
     6.805916615864377e01,     # x19
    -2.791293578795945e03,     # x20
    -6.245128304568454,        # x21
    -8.116836104958410e03,     # x22
     1.488735559561229e01,     # x23
    -1.059346754655084e04,     # x24
    -1.131607632802822e02,     # x25
    -8.867771540418822e03,     # x26
    -3.986982844450543e01,     # x27
    -4.689270299917261e03,     # x28
     2.593535277438717e02,     # x29
    -2.694523589434903e03,     # x30
    -7.218487631550215e02,     # x31
     1.721802063863269e02,     # x32
)

"""
    johnson_mbwr_eos(T_star, rho_star) -> (; P, U_conf, A_res)

Evaluate the empirical 33-parameter MBWR equation of state of Johnson, Zollweg &
Gubbins (1993), Mol. Phys. 78, 591-618 for the full untruncated Lennard-Jones
fluid in reduced units (`sigma = 1, epsilon = 1`).
Returns reduced pressure `P`, residual (configurational) internal energy per
particle `U_conf = U_pot / N`, and residual Helmholtz free energy per particle
`A_res`. Note that the JZG MBWR fit carries ~0.5-1% pressure uncertainty at dense
liquid states (see Thol et al. 2016, J. Phys. Chem. Ref. Data 45, 023101).
"""
function johnson_mbwr_eos(T::Float64, rho::Float64)
    x = JZG_X
    g = JZG_GAMMA
    sT  = sqrt(T)
    iT  = 1.0 / T
    iT2 = iT * iT
    iT3 = iT2 * iT
    iT4 = iT2 * iT2

    # Table 5 of Johnson, Zollweg & Gubbins (1993)
    a = (
        x[1]*T + x[2]*sT + x[3] + x[4]*iT + x[5]*iT2,
        x[6]*T + x[7] + x[8]*iT + x[9]*iT2,
        x[10]*T + x[11] + x[12]*iT,
        x[13],
        x[14]*iT + x[15]*iT2,
        x[16]*iT,
        x[17]*iT + x[18]*iT2,
        x[19]*iT2,
    )
    # Table 6 of Johnson, Zollweg & Gubbins (1993)
    b = (
        x[20]*iT2 + x[21]*iT3,
        x[22]*iT2 + x[23]*iT4,
        x[24]*iT2 + x[25]*iT3,
        x[26]*iT2 + x[27]*iT4,
        x[28]*iT2 + x[29]*iT3,
        x[30]*iT2 + x[31]*iT3 + x[32]*iT4,
    )

    rho2 = rho * rho
    F = exp(-g * rho2)

    P = rho * T
    rp = rho2
    for i in 1:8
        P += a[i] * rp
        rp *= rho
    end
    rp = rho2 * rho
    for i in 1:6
        P += F * b[i] * rp
        rp *= rho2
    end

    # Table 7: G_i(rho) = integral_0^rho r^(2i-1) exp(-gamma r^2) dr
    G1 = (1.0 - F) / (2.0 * g)
    G2 = -(F * rho2 - 2.0 * G1) / (2.0 * g)
    G3 = -(F * rho2^2 - 4.0 * G2) / (2.0 * g)
    G4 = -(F * rho2^3 - 6.0 * G3) / (2.0 * g)
    G5 = -(F * rho2^4 - 8.0 * G4) / (2.0 * g)
    G6 = -(F * rho2^5 - 10.0 * G5) / (2.0 * g)
    G = (G1, G2, G3, G4, G5, G6)

    # Residual Helmholtz free energy per particle
    A_res = 0.0
    rp = rho
    for i in 1:8
        A_res += a[i] * rp / i
        rp *= rho
    end
    for i in 1:6
        A_res += b[i] * G[i]
    end

    # Residual internal energy per particle: U_conf = A_res - T * (dA_res/dT)_rho
    c = (
        0.5*x[2]*sT + x[3] + 2.0*x[4]*iT + 3.0*x[5]*iT2,
        x[7] + 2.0*x[8]*iT + 3.0*x[9]*iT2,
        x[11] + 2.0*x[12]*iT,
        x[13],
        2.0*x[14]*iT + 3.0*x[15]*iT2,
        2.0*x[16]*iT,
        2.0*x[17]*iT + 3.0*x[18]*iT2,
        3.0*x[19]*iT2,
    )
    d = (
        3.0*x[20]*iT2 + 4.0*x[21]*iT3,
        3.0*x[22]*iT2 + 5.0*x[23]*iT4,
        3.0*x[24]*iT2 + 4.0*x[25]*iT3,
        3.0*x[26]*iT2 + 5.0*x[27]*iT4,
        3.0*x[28]*iT2 + 4.0*x[29]*iT3,
        3.0*x[30]*iT2 + 4.0*x[31]*iT3 + 5.0*x[32]*iT4,
    )

    U_conf = 0.0
    rp = rho
    for i in 1:8
        U_conf += c[i] * rp / i
        rp *= rho
    end
    for i in 1:6
        U_conf += d[i] * G[i]
    end

    return (; P, U_conf, A_res)
end

"""Standard isotropic long-range Lennard-Jones tail corrections (`g(r) = 1` for `r > rc`)."""
function lj_tail_corrections(rho::Float64, rc::Float64)
    inv_rc3 = 1.0 / rc^3
    inv_rc9 = inv_rc3^3
    dU = (8.0 / 3.0) * pi * rho * (inv_rc9 / 3.0 - inv_rc3)
    dP = (16.0 / 3.0) * pi * rho^2 * (2.0 * inv_rc9 / 3.0 - inv_rc3)
    return (; dU, dP)
end

# ------------------------------------------------------------------
# 2. Regression & quadrature helpers for MSD and VACF
# ------------------------------------------------------------------

"""Ordinary least-squares slope & intercept of `y(t)` over mask indices `idx`."""
function linear_fit(t::AbstractVector{Float64}, y::AbstractVector{Float64}, idx)
    ts = @view t[idx]
    ys = @view y[idx]
    tm = mean(ts)
    ym = mean(ys)
    num = sum((ts[k] - tm) * (ys[k] - ym) for k in eachindex(ts))
    den = sum((ts[k] - tm)^2 for k in eachindex(ts))
    slope = num / den
    intercept = ym - slope * tm
    ss_res = sum((ys[k] - (slope * ts[k] + intercept))^2 for k in eachindex(ts))
    ss_tot = sum((ys[k] - ym)^2 for k in eachindex(ys))
    r2 = ss_tot > 0 ? 1.0 - ss_res / ss_tot : 1.0
    return (; slope, intercept, r2)
end

"""Composite trapezoidal running integral `I[k] = integral_{t[1]}^{t[k]} y(s) ds`."""
function cumulative_trapezoid(t::AbstractVector{Float64}, y::AbstractVector{Float64})
    n = length(t)
    out = zeros(Float64, n)
    for k in 2:n
        out[k] = out[k - 1] + 0.5 * (y[k - 1] + y[k]) * (t[k] - t[k - 1])
    end
    return out
end

# Yeh-Hummer (2004) cubic-box Ewald self-interaction constant xi = 2.837297
const YEH_HUMMER_XI = 2.837297

# Shear viscosity eta* from Meier, Laesecke & Kabelac (2004), JCP 121, 3671 (Part I)
# and thermodynamic-limit self-diffusion D*_inf from Meier, Laesecke & Kabelac (2004),
# JCP 121, 9526 (Part II, N=1372 extrapolated to N -> inf via Yeh & Hummer 2004).
# Note: in T01 the Yeh-Hummer correction is *applied* at a single box size N using
# these literature viscosities; independent 1/L scaling verification is performed in T05.
const MEIER_LITERATURE = Dict(
    "full_T090_r0800" => (D_inf_lo=0.060, D_inf_hi=0.068, D_pbc_ref=0.059, eta_lit=2.14, label="T*=0.90 | rho*=0.80"),
    "full_T100_r0850" => (D_inf_lo=0.051, D_inf_hi=0.060, D_pbc_ref=0.051, eta_lit=2.76, label="T*=1.00 | rho*=0.85"),
)

# ------------------------------------------------------------------
# 3. Main verification routine
# ------------------------------------------------------------------

function main()
    fast = tutorial_fast()
    outdir = tutorial_out_dir(@__DIR__)

    println("==========================================================================")
    println("Tutorial T01 Analysis: Lennard-Jones EOS (JZG 1993) & Transport (Meier 2004)")
    println("  Mode: ", fast ? "TUTORIAL_FAST (relaxed statistical tolerances)" : "PRODUCTION")
    println("==========================================================================")

    phys_ok = true
    checks_ok = true
    n_phys = 0
    n_phys_pass = 0
    n_checks = 0
    n_checks_pass = 0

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

    # Software/math self-check: MBWR thermodynamic derivative identity
    println("\n--- Software & Mathematical Consistency Checks ---")
    cp = johnson_mbwr_eos(1.313, 0.310)
    eps_fd = 1e-6
    P_fd = 0.85 * 1.0 + 0.85^2 * (johnson_mbwr_eos(1.0, 0.85 + eps_fd).A_res - johnson_mbwr_eos(1.0, 0.85 - eps_fd).A_res) / (2 * eps_fd)
    U_fd = johnson_mbwr_eos(1.0, 0.85).A_res - 1.0 * (johnson_mbwr_eos(1.0 + eps_fd, 0.85).A_res - johnson_mbwr_eos(1.0 - eps_fd, 0.85).A_res) / (2 * eps_fd)
    ref_chk = johnson_mbwr_eos(1.0, 0.85)
    record_check(verify_check("MBWR critical point self-check",
                              isapprox(cp.P, 0.12994; atol=1e-4),
                              @sprintf("P_c = %.5f", cp.P)))
    record_check(verify_check("MBWR thermodynamic derivative identity",
                              abs(ref_chk.P - P_fd) < 1e-6 && abs(ref_chk.U_conf - U_fd) < 1e-6,
                              @sprintf("|dP|=%.2e, |dU|=%.2e", abs(ref_chk.P - P_fd), abs(ref_chk.U_conf - U_fd))))

    # --- Part A: Equation of State ---
    eos_man = read_csv_columns(joinpath(outdir, "eos_manifest.csv"))
    n_eos = length(eos_man["run_id"])

    println("\n--- Part A: Equation of State (Full LJ + Tail vs JZG 1993; LJTS Diagnostics) ---")
    eos_summary_rows = Vector{Vector{String}}()
    nve_records = Dict{String,NamedTuple}()

    for idx in 1:n_eos
        run_id   = eos_man["run_id"][idx]
        label    = eos_man["label"][idx]
        T_target = parse(Float64, eos_man["T_target"][idx])
        rho      = parse(Float64, eos_man["rho"][idx])
        N        = parse(Int, eos_man["N"][idx])
        L        = parse(Float64, eos_man["L"][idx])
        rc       = parse(Float64, eos_man["rc"][idx])
        vdw_mod  = eos_man["vdw_modifier"][idx]
        csv_file = eos_man["csv_file"][idx]

        cols = read_csv_columns(joinpath(outdir, csv_file))
        T_vec    = col_f64(cols, "thermo.temperature")
        Ekin_vec = col_f64(cols, "thermo.kinetic_energy")
        Epot_vec = col_f64(cols, "thermo.potential_energy")
        Etot_vec = col_f64(cols, "thermo.total_energy")
        W_vec    = col_f64(cols, "virial.virial")
        P_vec    = col_f64(cols, "press.pressure")
        V_vec    = col_f64(cols, "press.volume")

        # Software API consistency check: PressureObservable == (2 K + W) / (3 V)
        # (Not a physics test: both read the same GPU kinetic energy and virial buffers.)
        P_from_W = (2.0 .* Ekin_vec .+ W_vec) ./ (3.0 .* V_vec)
        max_vp_diff = maximum(abs.(P_vec .- P_from_W))
        record_check(verify_check("PressureObservable API parity ($(run_id))",
                                  max_vp_diff < 1e-6,
                                  @sprintf("max|P - (2K+W)/3V| = %.2e", max_vp_diff)))

        T_st    = block_stats(T_vec; nblocks=8)
        U_sim   = block_stats(Epot_vec ./ N; nblocks=8)
        P_sim   = block_stats(P_vec; nblocks=8)
        Etot_st = block_stats(Etot_vec ./ N; nblocks=8)
        rel_dE_rms   = Etot_st.std / abs(Etot_st.mean)
        rel_dE_drift = abs(Etot_vec[end] - Etot_vec[1]) / abs(Etot_vec[1])
        nve_records[run_id] = (; rc, vdw_mod, rel_dE_rms, rel_dE_drift, U_mean=U_sim.mean, U_sem=U_sim.sem, P_mean=P_sim.mean, P_sem=P_sim.sem)

        tail = lj_tail_corrections(rho, rc)
        is_full_eos = startswith(run_id, "full_")
        is_ljts     = (vdw_mod == "potential_shift")
        is_rc25_ctrl = startswith(run_id, "unshifted_rc25_")

        U_corr = is_full_eos ? (U_sim.mean + tail.dU) : U_sim.mean
        P_corr = is_full_eos ? (P_sim.mean + tail.dP) : P_sim.mean

        mbwr_at_Tmeas   = johnson_mbwr_eos(T_st.mean, rho)
        mbwr_at_Ttarget = johnson_mbwr_eos(T_target, rho)

        U_abs_err     = U_corr - mbwr_at_Tmeas.U_conf
        U_rel_err_pct = 100.0 * U_abs_err / abs(mbwr_at_Tmeas.U_conf)
        U_z           = U_sim.sem > 0 ? U_abs_err / U_sim.sem : 0.0
        P_abs_err     = P_corr - mbwr_at_Tmeas.P
        P_rel_err_pct = 100.0 * P_abs_err / max(abs(mbwr_at_Tmeas.P), 1e-6)
        P_z           = P_sim.sem > 0 ? P_abs_err / P_sim.sem : 0.0

        @printf("\n  State: %-34s (N=%d, rc=%.2f, modifier=:%s)\n", label, N, rc, vdw_mod)
        @printf("    <T*>           = %.5f ± %.5f  (target: %.4f)\n", T_st.mean, T_st.sem, T_target)
        if is_full_eos
            @printf("    U*_sim / N     = %.5f ± %.5f  (tail: %+.5f -> U*_full = %.5f)\n",
                    U_sim.mean, U_sim.sem, tail.dU, U_corr)
            @printf("    P*_sim         = %.5f ± %.5f  (tail: %+.5f -> P*_full = %.5f)\n",
                    P_sim.mean, P_sim.sem, tail.dP, P_corr)
            @printf("    JZG MBWR(<T*>) : U* = %.5f (Δ = %+.5f ± %.5f, %+.2f%%, %+.1fσ)\n",
                    mbwr_at_Tmeas.U_conf, U_abs_err, U_sim.sem, U_rel_err_pct, U_z)
            @printf("                     P* = %.5f (Δ = %+.5f ± %.5f, %+.2f%%, %+.1fσ)\n",
                    mbwr_at_Tmeas.P, P_abs_err, P_sim.sem, P_rel_err_pct, P_z)
        else
            @printf("    U*_sim / N     = %.5f ± %.5f  (no tail applied)\n", U_sim.mean, U_sim.sem)
            @printf("    P*_sim         = %.5f ± %.5f  (no tail applied)\n", P_sim.mean, P_sim.sem)
        end
        @printf("    NVE |dE/E| rms = %.2e, drift = %.2e\n", rel_dE_rms, rel_dE_drift)

        if is_full_eos
            # Empirical correlation tolerance: JZG (1993) MBWR has ~0.5-1% pressure fit uncertainty
            # at dense liquid states (plus finite-size N=2048 and isotropic tail approximations).
            u_tol = 0.015 * abs(mbwr_at_Tmeas.U_conf)
            p_tol = max(0.03 * abs(mbwr_at_Tmeas.P), 0.025)
            record_phys(verify_range("U*_full/N vs JZG MBWR ($(run_id))", U_corr, U_sim.sem,
                                     mbwr_at_Tmeas.U_conf - u_tol, mbwr_at_Tmeas.U_conf + u_tol;
                                     fast_relax=fast))
            record_phys(verify_range("P*_full vs JZG MBWR ($(run_id))", P_corr, P_sim.sem,
                                     mbwr_at_Tmeas.P - p_tol, mbwr_at_Tmeas.P + p_tol;
                                     fast_relax=fast))
        elseif is_ljts
            # Truncated-and-shifted LJ (LJTS, rc = 2.5) is a distinct fluid governed by the
            # Thol et al. (2015) EOS, NOT the full-LJ MBWR correlation. Report as diagnostic only.
            report_diagnostic("LJTS U*/N ($(run_id))", U_sim.mean, U_sim.sem;
                              note=@sprintf("offset vs full-LJ MBWR: %+.3f (Thol 2015 LJTS fluid)", U_abs_err))
            report_diagnostic("LJTS P*   ($(run_id))", P_sim.mean, P_sim.sem;
                              note=@sprintf("offset vs full-LJ MBWR: %+.3f (Thol 2015 LJTS fluid)", P_abs_err))
        elseif is_rc25_ctrl
            report_diagnostic("Unshifted rc=2.5 NVE |dE/E| rms", rel_dE_rms;
                              note=@sprintf("drift=%.2e (matched-rc control)", rel_dE_drift))
        end

        push!(eos_summary_rows, String[
            run_id, label, vdw_mod,
            string(N), @sprintf("%.4f", rc),
            @sprintf("%.4f", T_target), @sprintf("%.4f", rho),
            @sprintf("%.6f", T_st.mean), @sprintf("%.6f", T_st.sem),
            @sprintf("%.6f", U_sim.mean), @sprintf("%.6f", U_sim.sem),
            @sprintf("%.6f", is_full_eos ? tail.dU : 0.0), @sprintf("%.6f", U_corr),
            @sprintf("%.6f", mbwr_at_Tmeas.U_conf), @sprintf("%.6f", mbwr_at_Ttarget.U_conf),
            @sprintf("%.4f", U_rel_err_pct),
            @sprintf("%.6f", P_sim.mean), @sprintf("%.6f", P_sim.sem),
            @sprintf("%.6f", is_full_eos ? tail.dP : 0.0), @sprintf("%.6f", P_corr),
            @sprintf("%.6f", mbwr_at_Tmeas.P), @sprintf("%.6f", mbwr_at_Ttarget.P),
            @sprintf("%.4f", P_rel_err_pct), @sprintf("%.6f", P_abs_err),
            @sprintf("%.4e", rel_dE_rms), @sprintf("%.4e", rel_dE_drift),
            @sprintf("%.4e", max_vp_diff),
        ])
    end

    # Matched-cutoff NVE energy-conservation diagnostic (unshifted vs shifted at identical rc = 2.5)
    if haskey(nve_records, "unshifted_rc25_T090_r0800") && haskey(nve_records, "shift_T090_r0800")
        r_un = nve_records["unshifted_rc25_T090_r0800"]
        r_sh = nve_records["shift_T090_r0800"]
        ratio_rms = r_un.rel_dE_rms / max(r_sh.rel_dE_rms, 1e-18)
        println("\n--- Matched-Cutoff NVE Energy Conservation (rc = 2.5, T* = 0.90, rho* = 0.80) ---")
        report_diagnostic("NVE |dE/E| rms ratio (:none/:shift)", ratio_rms;
                          note=@sprintf("rc=2.5 matched: :none=%.2e vs :potential_shift=%.2e",
                                        r_un.rel_dE_rms, r_sh.rel_dE_rms))
    end

    write_csv(
        joinpath(outdir, "summary_eos.csv"),
        [
            "run_id", "label", "vdw_modifier", "N", "rc",
            "T_target", "rho", "T_mean", "T_sem",
            "U_sim", "U_sem", "dU_tail", "U_full",
            "U_mbwr_Tmeas", "U_mbwr_Ttarget", "U_rel_err_pct",
            "P_sim", "P_sem", "dP_tail", "P_full",
            "P_mbwr_Tmeas", "P_mbwr_Ttarget", "P_rel_err_pct", "P_abs_err",
            "rel_dE_rms", "rel_dE_drift", "max_vp_diff",
        ],
        eos_summary_rows,
    )

    # Export smooth Johnson (1993) MBWR curves along T* = 0.85, 0.90, 1.00 for plotting
    mbwr_curve_rows = Vector{Vector{String}}()
    for T_iso in (0.85, 0.90, 1.00)
        for rho_val in range(0.65, 0.93; length=85)
            e = johnson_mbwr_eos(T_iso, rho_val)
            push!(mbwr_curve_rows, String[
                @sprintf("%.2f", T_iso),
                @sprintf("%.6f", rho_val),
                @sprintf("%.8f", e.P),
                @sprintf("%.8f", e.U_conf),
            ])
        end
    end
    write_csv(joinpath(outdir, "summary_mbwr_curves.csv"), ["T_star", "rho_star", "P_mbwr", "U_mbwr"], mbwr_curve_rows)

    # --- Part B: Self-Diffusion Transport (Einstein MSD vs Green-Kubo VACF) ---
    println("\n--- Part B: Self-Diffusion Transport (Einstein MSD vs Green-Kubo VACF) ---")
    tr_man = read_csv_columns(joinpath(outdir, "transport_manifest.csv"))
    n_tr = length(tr_man["state_id"])
    tr_summary_rows = Vector{Vector{String}}()

    for idx in 1:n_tr
        sid         = tr_man["state_id"][idx]
        T_target    = parse(Float64, tr_man["T_target"][idx])
        T_mean      = parse(Float64, tr_man["T_mean"][idx])
        rho         = parse(Float64, tr_man["rho"][idx])
        N           = parse(Int, tr_man["N"][idx])
        L           = parse(Float64, tr_man["L"][idx])
        rc          = parse(Float64, tr_man["rc"][idx])
        msd_windows = parse(Int, tr_man["msd_windows"][idx])
        msd_file    = tr_man["msd_file"][idx]
        vacf_file   = tr_man["vacf_file"][idx]

        # 1. Einstein MSD slope: fit linear diffusive window on each trajectory window
        msd_cols = read_csv_columns(joinpath(outdir, msd_file))
        t_msd    = col_f64(msd_cols, "elapsed_time")
        msd_mean = col_f64(msd_cols, "msd_mean")
        msd_sem  = col_f64(msd_cols, "msd_sem")

        fit_t_lo = fast ? 2.0 : 3.0
        fit_t_hi = fast ? 5.5 : 10.5
        fit_idx  = findall(t -> fit_t_lo <= t <= fit_t_hi, t_msd)

        D_msd_wins = Float64[]
        for w in 1:msd_windows
            yw = col_f64(msd_cols, "win_$(w)")
            fw = linear_fit(t_msd, yw, fit_idx)
            push!(D_msd_wins, fw.slope / 6.0)
        end
        D_msd_mean = mean(D_msd_wins)
        D_msd_sem  = msd_windows > 1 ? std(D_msd_wins) / sqrt(msd_windows) : 0.0
        mean_fit   = linear_fit(t_msd, msd_mean, fit_idx)
        msd_fit_curve = mean_fit.slope .* t_msd .+ mean_fit.intercept

        # Save MSD summary curve for plot.py
        write_csv(
            joinpath(outdir, "summary_msd_$(sid).csv"),
            ["elapsed_time", "msd_mean", "msd_sem", "msd_fit"],
            [[@sprintf("%.6f", t_msd[k]), @sprintf("%.10e", msd_mean[k]), @sprintf("%.10e", msd_sem[k]), @sprintf("%.10e", msd_fit_curve[k])] for k in eachindex(t_msd)],
        )

        # 2. Green-Kubo VACF integral across the 8 independent blocks
        vacf_cols = read_csv_columns(joinpath(outdir, vacf_file))
        t_vacf    = col_f64(vacf_cols, "elapsed_time")
        vacf_mean = col_f64(vacf_cols, "vacf_mean")
        vacf_sem  = col_f64(vacf_cols, "vacf_sem")
        blk_keys  = sort(filter(k -> startswith(k, "blk_"), collect(keys(vacf_cols)));
                         by=k -> parse(Int, split(k, "_")[2]))
        nblocks   = length(blk_keys)

        gk_blk = zeros(Float64, length(t_vacf), nblocks)
        for (b, bk) in enumerate(blk_keys)
            vb = col_f64(vacf_cols, bk)
            gk_blk[:, b] .= cumulative_trapezoid(t_vacf, vb) ./ 3.0
        end
        gk_mean = [mean(@view gk_blk[k, :]) for k in eachindex(t_vacf)]
        gk_sem  = [nblocks > 1 ? std(@view gk_blk[k, :]) / sqrt(nblocks) : 0.0 for k in eachindex(t_vacf)]

        # Adaptive plateau window: [3.0, 4.0] tau for 4.0 tau runs, [1.5, 2.0] tau for legacy 2.0 tau runs
        t_vacf_max = t_vacf[end]
        plat_lo = t_vacf_max >= 3.5 ? 3.0 : 0.75 * t_vacf_max
        plat_hi = t_vacf_max
        plat_idx = findall(t -> plat_lo <= t <= plat_hi, t_vacf)
        D_gk_blocks = [mean(@view gk_blk[plat_idx, b]) for b in 1:nblocks]
        D_gk_mean = mean(D_gk_blocks)
        D_gk_sem  = nblocks > 1 ? std(D_gk_blocks) / sqrt(nblocks) : 0.0

        # Equipartition identity check: Z(0) == 3 * <T*>
        Z0_expected = 3.0 * T_mean
        Z0_err_pct  = 100.0 * abs(vacf_mean[1] - Z0_expected) / Z0_expected
        record_check(verify_check("VACF equipartition Z(0) == 3<T*> ($(sid))",
                                  Z0_err_pct < 1.0,
                                  @sprintf("Z(0)=%.5f vs 3<T*>=%.5f (%.2f%%)", vacf_mean[1], Z0_expected, Z0_err_pct)))

        # Save VACF + running GK integral for plot.py
        write_csv(
            joinpath(outdir, "summary_vacf_gk_$(sid).csv"),
            ["elapsed_time", "vacf_mean", "vacf_sem", "d_gk_mean", "d_gk_sem"],
            [[@sprintf("%.6f", t_vacf[k]), @sprintf("%.10e", vacf_mean[k]), @sprintf("%.10e", vacf_sem[k]),
              @sprintf("%.10e", gk_mean[k]), @sprintf("%.10e", gk_sem[k])] for k in eachindex(t_vacf)],
        )

        # Einstein vs Green-Kubo difference, combined SE, and z-score
        D_diff     = D_msd_mean - D_gk_mean
        D_comb_sem = hypot(D_msd_sem, D_gk_sem)
        D_z        = D_comb_sem > 0 ? D_diff / D_comb_sem : 0.0
        D_avg      = 0.5 * (D_msd_mean + D_gk_mean)
        parity_pct = 100.0 * abs(D_diff) / D_avg
        parity_sem_pct = 100.0 * D_comb_sem / D_avg

        # Yeh-Hummer (2004) finite-size correction applied at single box size N using
        # Meier et al. (2004, Part I) viscosity eta* (1/L scaling itself is tested in T05).
        lit = MEIER_LITERATURE[sid]
        dD_yh = YEH_HUMMER_XI * T_mean / (6.0 * pi * lit.eta_lit * L)
        D_msd_inf = D_msd_mean + dD_yh
        D_gk_inf  = D_gk_mean + dD_yh

        @printf("\n  Transport State: %s  (N=%d, L=%.3f, <T*>=%.4f)\n", lit.label, N, L, T_mean)
        @printf("    Einstein D*_MSD  = %.5f ± %.5f  (R^2 = %.6f over t in [%.1f, %.1f])\n",
                D_msd_mean, D_msd_sem, mean_fit.r2, fit_t_lo, fit_t_hi)
        @printf("    Green-Kubo D*_GK = %.5f ± %.5f  (plateau t in [%.2f, %.2f] tau)\n",
                D_gk_mean, D_gk_sem, plat_lo, plat_hi)
        @printf("    D*_MSD - D*_GK   = %+.5f ± %.5f  (%+.2f%% ± %.2f%%, %+.2fσ)\n",
                D_diff, D_comb_sem, 100.0 * D_diff / D_avg, parity_sem_pct, D_z)
        @printf("    Yeh-Hummer shift = +%.5f (applied at single L=%.2f with Meier eta*=%.2f) -> D*_inf(MSD)=%.5f, D*_inf(GK)=%.5f\n",
                dD_yh, L, lit.eta_lit, D_msd_inf, D_gk_inf)

        record_phys(verify_consistent("D*_MSD vs D*_GK ($(sid))", D_msd_mean, D_msd_sem, D_gk_mean;
                                      ref_err=D_gk_sem, zmax=3.0, fast_relax=fast))
        record_phys(verify_range("D*_inf(MSD) vs Meier ($(sid))", D_msd_inf, D_msd_sem, lit.D_inf_lo, lit.D_inf_hi; fast_relax=fast))
        record_phys(verify_range("D*_inf(GK)  vs Meier ($(sid))", D_gk_inf,  D_gk_sem,  lit.D_inf_lo, lit.D_inf_hi; fast_relax=fast))

        push!(tr_summary_rows, String[
            sid, lit.label, string(N), @sprintf("%.6f", L), @sprintf("%.4f", rc),
            @sprintf("%.4f", T_target), @sprintf("%.6f", T_mean), @sprintf("%.4f", rho),
            @sprintf("%.6f", D_msd_mean), @sprintf("%.6f", D_msd_sem), @sprintf("%.6f", mean_fit.r2),
            @sprintf("%.6f", D_gk_mean),  @sprintf("%.6f", D_gk_sem),
            @sprintf("%.3f", parity_pct),
            @sprintf("%.6f", lit.eta_lit), @sprintf("%.6f", dD_yh),
            @sprintf("%.6f", D_msd_inf), @sprintf("%.6f", D_gk_inf),
            @sprintf("%.4f", lit.D_inf_lo), @sprintf("%.4f", lit.D_inf_hi),
            @sprintf("%.6f", vacf_mean[1]),
        ])
    end

    write_csv(
        joinpath(outdir, "summary_transport.csv"),
        [
            "state_id", "label", "N", "L", "rc",
            "T_target", "T_mean", "rho",
            "D_msd", "D_msd_sem", "msd_r2",
            "D_gk", "D_gk_sem",
            "parity_pct",
            "eta_lit", "dD_yh",
            "D_msd_inf", "D_gk_inf",
            "D_lit_lo", "D_lit_hi",
            "Z0",
        ],
        tr_summary_rows,
    )

    println("\n==========================================================================")
    @printf("T01 Software/API Checks  : %d/%d CHECK_OK\n", n_checks_pass, n_checks)
    @printf("T01 Physical Validations : %d/%d PASS\n", n_phys_pass, n_phys)
    if phys_ok && checks_ok
        println("OVERALL T01 STATUS: PASS")
    else
        println("OVERALL T01 STATUS: FAIL")
        exit(1)
    end
    println("==========================================================================")
end

main()
