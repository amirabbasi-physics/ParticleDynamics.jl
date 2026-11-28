# Tutorial T04: Quantitative Analysis & Literature Verification
# ==============================================================
# Pure-Julia analysis (stdlib only) comparing GPU NPT rigid-water output against:
#   1. Berendsen, Grigera & Straatsma (1987), J. Phys. Chem. 91, 6269 (SPC/E)
#   2. Jorgensen et al. (1983), J. Chem. Phys. 79, 926 (TIP3P)
#   3. Vega & Abascal (2011), Phys. Chem. Chem. Phys. 13, 19663-19688
#      (bulk density, compressibility, dielectric constant eps_0 = 68 for SPC/E
#      and 94 for TIP3P, enthalpy of vaporization raw 11.79 kcal/mol = 49.33 kJ/mol
#      -> 44.11 kJ/mol after Berendsen's -5.22 kJ/mol E_pol, and g_OO(r) structure)
#   4. Reddy & Berkowitz (1989), Chem. Phys. Lett. 155, 173-176 (SPC/E eps_0 = 70.7)
#
# Usage:
#   TUTORIAL_FAST=1 julia --project tutorials/T04_rigid_water_spce_tip3p/analyze.jl
#   julia --project tutorials/T04_rigid_water_spce_tip3p/analyze.jl

using Statistics
using Printf

include(joinpath(@__DIR__, "..", "_common.jl"))

# ------------------------------------------------------------------
# Physical constants (GROMACS units: nm, kJ/mol, u, ps, e)
# ------------------------------------------------------------------

const KB_GROMACS  = 0.00831446261815324    # kJ / (mol * K)
const KE_GROMACS  = 138.93545764498226     # kJ * nm / (mol * e^2)
const BAR_TO_GM   = 0.0602214076           # kJ / (mol * nm^3) per bar
const GM_TO_BAR   = 1.0 / BAR_TO_GM        # 16.60539067 bar per (kJ/mol/nm^3)
const TEMP_K      = 298.15                 # K
const KT_GROMACS  = KB_GROMACS * TEMP_K    # 2.47895703 kJ/mol
const MASS_H2O    = 15.9994 + 2.0 * 1.008  # 18.0154 g/mol
const RHO_CONST   = 602.214076             # N_A * 1e-21 cm^3 / nm^3

# Berendsen et al. (1987) SPC/E self-polarization energy correction (kJ/mol)
const SPCE_E_POL  = 5.22

# Model parameters for analytical LJ dispersion tail reporting & dipole mu
const MODEL_PARAMS = Dict(
    "spce"  => (sigma_o=0.316557, eps_o=0.650194, q_h=0.4238, oh=0.1000,  hh=0.1632980861840232, e_pol=SPCE_E_POL),
    "tip3p" => (sigma_o=0.315061, eps_o=0.636386, q_h=0.4170, oh=0.09572, hh=0.15139006545247014, e_pol=0.0),
)

# Vega & Abascal (2011), PCCP 13, 19663-19688 benchmark values (298.15 K, 1 bar)
# Note: Vega & Abascal report eps_0 = 68 for SPC/E (70.7 is Reddy & Berkowitz 1989)
# and raw dH_vap = 11.79 kcal/mol = 49.33 kJ/mol (44.11 kJ/mol after -5.22 kJ/mol E_pol).
# Full-dispersion SPC/E density at 298.15 K is ~0.998-0.999 g/cm^3 (Berendsen 1987 / NIST SRSW);
# truncated rc = 1.20 nm omits dP_tail = -116 bar, shifting density down by ~0.0053 g/cm^3.
const VEGA_ABASCAL_REF = Dict(
    "spce" => (
        rho_lit=0.994,     rho_full_lit=0.998,  rho_lo=0.989, rho_hi=1.002,
        kappa_lit=46.1,    kappa_lo=38.0, kappa_hi=56.0,
        eps_lit=68.0,      eps_rb89=70.7,  eps_lo=60.0, eps_hi=80.0,
        dhvap_raw_lit=49.33,
        dhvap_lit=44.11,   # raw 11.79 kcal/mol (49.33 kJ/mol) - 5.22 kJ/mol Berendsen E_pol
        r1_lit=0.275,      g1_lo=2.85, g1_hi=3.25,
        g2_lo=1.06,        g2_hi=1.22,
    ),
    "tip3p" => (
        rho_lit=0.980,     rho_full_lit=0.985,  rho_lo=0.974, rho_hi=0.990,
        kappa_lit=57.4,    kappa_lo=50.0, kappa_hi=72.0,
        eps_lit=94.0,      eps_rb89=NaN,   eps_lo=82.0, eps_hi=112.0,
        dhvap_raw_lit=42.05,
        dhvap_lit=42.05,
        r1_lit=0.277,      g1_lo=2.55, g1_hi=2.92,
        g2_lo=0.96,        g2_hi=1.06,
    ),
)

# ------------------------------------------------------------------
# Statistical estimators: leave-one-block-out Jackknife for variance
# observables (compressibility kappa_T & dielectric constant eps_0)
# ------------------------------------------------------------------

"""Isothermal compressibility kappa_T (in 1e-6 bar^-1) from volume vector `V` (nm^3)."""
function compute_kappa_T(V::AbstractVector{Float64}, kT::Float64)
    vm = mean(V)
    vvar = mean((v - vm)^2 for v in V)
    return (vvar / (kT * vm)) * BAR_TO_GM * 1.0e6
end

"""Jackknife mean & SEM of isothermal compressibility across `nblocks` contiguous blocks."""
function jackknife_kappa_T(V::AbstractVector{Float64}, kT::Float64; nblocks::Int=8)
    n = length(V)
    nb = min(nblocks, max(2, n ÷ 4))
    blen = n ÷ nb
    n_use = nb * blen
    Vu = @view V[1:n_use]
    full_val = compute_kappa_T(Vu, kT)
    if nb < 2 || blen < 2
        return (; val=full_val, sem=0.0, nblocks=1)
    end
    jk = Vector{Float64}(undef, nb)
    for b in 1:nb
        lo = (b - 1) * blen + 1
        hi = b * blen
        cnt = n_use - blen
        s1 = 0.0
        @inbounds for i in 1:n_use
            (lo <= i <= hi) && continue
            s1 += Vu[i]
        end
        vm = s1 / cnt
        s2 = 0.0
        @inbounds for i in 1:n_use
            (lo <= i <= hi) && continue
            d = Vu[i] - vm
            s2 += d * d
        end
        jk[b] = ((s2 / cnt) / (kT * vm)) * BAR_TO_GM * 1.0e6
    end
    jk_mean = mean(jk)
    sem = sqrt(((nb - 1) / nb) * sum((x - jk_mean)^2 for x in jk))
    return (; val=full_val, sem=sem, nblocks=nb)
end

"""
Static dielectric constant eps_0 (tin-foil Ewald BC, Neumann 1983):
    eps_0 = 1 + (4*pi*k_e / (3 * <V> * kT)) * (<|M|^2> - |<M>|^2)
"""
function compute_dielectric(V::AbstractVector{Float64},
                            Mx::AbstractVector{Float64},
                            My::AbstractVector{Float64},
                            Mz::AbstractVector{Float64},
                            kT::Float64)
    n = length(V)
    vm = mean(V)
    mxm = mean(Mx); mym = mean(My); mzm = mean(Mz)
    m2 = 0.0
    @inbounds for i in 1:n
        m2 += Mx[i]^2 + My[i]^2 + Mz[i]^2
    end
    var_M = (m2 / n) - (mxm^2 + mym^2 + mzm^2)
    pref = 4.0 * pi * KE_GROMACS / (3.0 * vm * kT)
    return 1.0 + pref * var_M
end

"""Jackknife mean & SEM of static dielectric constant eps_0 across `nblocks` contiguous blocks."""
function jackknife_dielectric(V::AbstractVector{Float64},
                              Mx::AbstractVector{Float64},
                              My::AbstractVector{Float64},
                              Mz::AbstractVector{Float64},
                              kT::Float64; nblocks::Int=8)
    n = length(V)
    nb = min(nblocks, max(2, n ÷ 4))
    blen = n ÷ nb
    n_use = nb * blen
    Vu  = @view V[1:n_use]
    Mxu = @view Mx[1:n_use]
    Myu = @view My[1:n_use]
    Mzu = @view Mz[1:n_use]
    full_val = compute_dielectric(Vu, Mxu, Myu, Mzu, kT)
    if nb < 2 || blen < 2
        return (; val=full_val, sem=0.0, nblocks=1)
    end
    jk = Vector{Float64}(undef, nb)
    for b in 1:nb
        lo = (b - 1) * blen + 1
        hi = b * blen
        cnt = n_use - blen
        sv = 0.0; sx = 0.0; sy = 0.0; sz = 0.0; sm2 = 0.0
        @inbounds for i in 1:n_use
            (lo <= i <= hi) && continue
            sv += Vu[i]
            x = Mxu[i]; y = Myu[i]; z = Mzu[i]
            sx += x; sy += y; sz += z
            sm2 += x * x + y * y + z * z
        end
        vm = sv / cnt
        var_M = (sm2 / cnt) - ((sx / cnt)^2 + (sy / cnt)^2 + (sz / cnt)^2)
        jk[b] = 1.0 + (4.0 * pi * KE_GROMACS / (3.0 * vm * kT)) * var_M
    end
    jk_mean = mean(jk)
    sem = sqrt(((nb - 1) / nb) * sum((x - jk_mean)^2 for x in jk))
    return (; val=full_val, sem=sem, nblocks=nb)
end

"""Analytical isotropic O-O LJ dispersion tail + potential-shift undo for energy (kJ/mol/mol) and pressure (bar)."""
function water_lj_tail(rho_num_nm3::Float64, sigma_o::Float64, eps_o::Float64, rc::Float64)
    sr3 = (sigma_o / rc)^3
    sr6 = sr3 * sr3
    sr9 = sr6 * sr3
    sr12 = sr6 * sr6
    dU_tail = (8.0 / 3.0) * pi * rho_num_nm3 * eps_o * sigma_o^3 * (sr9 / 3.0 - sr3)
    # Undo vdw_modifier=:potential_shift (-u_LJ(rc) added to pairs inside rc)
    u_rc = 4.0 * eps_o * (sr12 - sr6)
    dU_unshift = (2.0 / 3.0) * pi * rho_num_nm3 * rc^3 * u_rc
    dP_gm = (16.0 / 3.0) * pi * rho_num_nm3^2 * eps_o * sigma_o^3 * (2.0 * sr9 / 3.0 - sr3)
    return (; dU_kjmol=dU_tail + dU_unshift, dU_tail_only=dU_tail, dP_bar=dP_gm * GM_TO_BAR)
end

"""Molecular dipole moment magnitude (in e·nm and Debye) of rigid 3-site water."""
function molecular_dipole(p)
    cos_half = sqrt(max(0.0, 1.0 - (p.hh / (2.0 * p.oh))^2))
    mu_enm = 2.0 * p.q_h * p.oh * cos_half
    mu_debye = mu_enm / 0.020819434
    return (; mu_enm, mu_debye)
end

"""Extract structural landmarks from oxygen-oxygen RDF g_OO(r)."""
function analyze_rdf(r::Vector{Float64}, g::Vector{Float64}, rho_num_nm3::Float64)
    i1_pool = findall(x -> 0.24 <= x <= 0.31, r)
    i1 = i1_pool[argmax(@view g[i1_pool])]
    r1 = r[i1]; g1 = g[i1]

    im_pool = findall(x -> 0.30 <= x <= 0.38, r)
    im = im_pool[argmin(@view g[im_pool])]
    r_min1 = r[im]; g_min1 = g[im]

    i2_pool = findall(x -> 0.40 <= x <= 0.50, r)
    i2 = i2_pool[argmax(@view g[i2_pool])]
    r2 = r[i2]; g2 = g[i2]

    dr = r[2] - r[1]
    nc = 0.0
    for k in 1:im
        nc += 4.0 * pi * rho_num_nm3 * r[k]^2 * g[k] * dr
    end

    return (; r1, g1, r_min1, g_min1, r2, g2, coord_n1=nc)
end

# ------------------------------------------------------------------
# Main verification routine
# ------------------------------------------------------------------

function main()
    fast = tutorial_fast()
    outdir = tutorial_out_dir(@__DIR__)

    println("==========================================================================")
    println("Tutorial T04 Analysis: Rigid Water SPC/E vs TIP3P (Vega & Abascal 2011)")
    println("  Mode: ", fast ? "TUTORIAL_FAST (relaxed statistical tolerances)" : "PRODUCTION")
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

    # Software/API checks on C²-ESP tuning
    println("\n--- Software/API Checks: Electrostatics Tuning & Constraints ---")
    esp_cols = read_csv_columns(joinpath(outdir, "esp_tuning.csv"))
    mesh_str = "($(esp_cols["mesh_x"][1]), $(esp_cols["mesh_y"][1]), $(esp_cols["mesh_z"][1]))"
    esp_err = parse(Float64, esp_cols["measured_err"][1])
    esp_cfft = esp_cols["compact_fft_active"][1] == "true"
    @printf("  [ESP] C²-ESP + CompactFFT: mesh=%s, order=%s, measured rel_err=%.2e, CompactFFT=%s\n",
            mesh_str, esp_cols["order"][1], esp_err, string(esp_cfft))
    record_check(verify_check("CompactFFT active for tuned mesh", esp_cfft, "mesh=$mesh_str"))
    record_check(verify_check("Tuned C²-ESP rel. force err <= 5e-4", esp_err <= 5e-4,
                              @sprintf("rel_err = %.2e", esp_err)))

    man = read_csv_columns(joinpath(outdir, "run_manifest.csv"))
    n_runs = length(man["run_id"])
    has_ljpme_col = haskey(man, "use_ljpme")

    summary_rows = Vector{Vector{String}}()
    results = Dict{String,NamedTuple}()
    trace_cols_dict = Dict{String,Tuple{Vector{Float64},Vector{Float64}}}()
    rdf_storage = Dict{String,NamedTuple}()
    dielec_running = Dict{String,Tuple{Vector{Float64},Vector{Float64}}}()

    println("\n--- Part A: Bulk Thermodynamics, Compressibility, Dispersion Tail & Constraints ---")
    for idx in 1:n_runs
        run_id      = man["run_id"][idx]
        model_id    = man["model_id"][idx]
        model_lbl   = man["model_label"][idx]
        baro        = man["barostat"][idx]
        thermo      = man["thermostat"][idx]
        use_ljpme   = has_ljpme_col ? (man["use_ljpme"][idx] == "true") : false
        n_mol       = parse(Int, man["n_mol"][idx])
        rc          = parse(Float64, man["rc_nm"][idx])
        dt          = parse(Float64, man["dt_ps"][idx])
        prod_ns     = parse(Float64, man["prod_ns"][idx])
        has_dip_rdf = man["has_dipole_rdf"][idx] == "true"
        max_doh     = parse(Float64, man["max_dOH_nm"][idx])
        max_dhh     = parse(Float64, man["max_dHH_nm"][idx])
        nan_count   = parse(Int, man["nan_count"][idx])
        mc_acc      = parse(Float64, man["mc_accept"][idx])
        thermo_file = man["thermo_file"][idx]

        tcols = read_csv_columns(joinpath(outdir, thermo_file))
        steps = col_f64(tcols, "step")
        t_ps  = steps .* dt
        kT_vec   = col_f64(tcols, "thermo.temperature")
        T_K_vec  = kT_vec ./ KB_GROMACS
        Epot_vec = col_f64(tcols, "thermo.potential_energy") ./ n_mol
        P_bar    = col_f64(tcols, "press.pressure") .* GM_TO_BAR
        V_vec    = col_f64(tcols, "press.volume")
        rho_vec  = (n_mol * MASS_H2O / RHO_CONST) ./ V_vec

        npts = length(t_ps)
        stride_tr = max(1, npts ÷ 250)
        trace_cols_dict[run_id] = (t_ps[1:stride_tr:end], rho_vec[1:stride_tr:end])

        T_st    = block_stats(T_K_vec; nblocks=8)
        rho_st  = block_stats(rho_vec; nblocks=8)
        U_st    = block_stats(Epot_vec; nblocks=8)
        P_st    = block_stats(P_bar; nblocks=8)
        V_st    = block_stats(V_vec; nblocks=8)
        kap_st  = jackknife_kappa_T(V_vec, KT_GROMACS; nblocks=8)
        se_of_se_pct = 100.0 / sqrt(2.0 * max(kap_st.nblocks - 1, 1))

        mp = MODEL_PARAMS[model_id]
        ref = VEGA_ABASCAL_REF[model_id]
        rho_num = n_mol / V_st.mean
        tail = water_lj_tail(rho_num, mp.sigma_o, mp.eps_o, rc)
        dU_corr = use_ljpme ? 0.0 : tail.dU_kjmol
        dP_omitted = use_ljpme ? 0.0 : tail.dP_bar
        # Omitting negative dP_tail lowers truncated density by d_rho = rho * kappa_T * dP_tail < 0
        drho_omitted = rho_st.mean * (ref.kappa_lit * 1e-6) * dP_omitted
        rho_extrap_full = rho_st.mean - drho_omitted
        U_full = U_st.mean + dU_corr
        dH_vap_raw = -U_full + KT_GROMACS
        dH_vap_pol = dH_vap_raw - mp.e_pol

        eps_val = NaN; eps_sem = NaN; gK_val = NaN; M_mean_norm = NaN
        if has_dip_rdf
            dcols = read_csv_columns(joinpath(outdir, man["dipole_file"][idx]))
            td = col_f64(dcols, "time_ps")
            Vd = col_f64(dcols, "volume_nm3")
            Mx = col_f64(dcols, "Mx_enm")
            My = col_f64(dcols, "My_enm")
            Mz = col_f64(dcols, "Mz_enm")

            d_st = jackknife_dielectric(Vd, Mx, My, Mz, KT_GROMACS; nblocks=8)
            eps_val = d_st.val
            eps_sem = d_st.sem
            M_mean_norm = sqrt(mean(Mx)^2 + mean(My)^2 + mean(Mz)^2)

            mu = molecular_dipole(mp)
            var_M = mean(i -> Mx[i]^2 + My[i]^2 + Mz[i]^2, eachindex(Mx)) - M_mean_norm^2
            gK_val = var_M / (n_mol * mu.mu_enm^2)

            n_d = length(td)
            n_chk = min(120, n_d)
            chk_ids = unique(round.(Int, range(max(10, n_d ÷ 50), n_d; length=n_chk)))
            t_run = Float64[]; e_run = Float64[]
            for ci in chk_ids
                push!(t_run, td[ci] * 1e-3)
                push!(e_run, compute_dielectric(@view(Vd[1:ci]), @view(Mx[1:ci]),
                                                @view(My[1:ci]), @view(Mz[1:ci]), KT_GROMACS))
            end
            dielec_running[model_id] = (t_run, e_run)
        end

        r1 = NaN; g1 = NaN; r_min1 = NaN; g_min1 = NaN; r2 = NaN; g2 = NaN; coord_n1 = NaN
        if has_dip_rdf
            rcols = read_csv_columns(joinpath(outdir, man["rdf_file"][idx]))
            r_nm = col_f64(rcols, "r_nm")
            g_m  = col_f64(rcols, "g_mean")
            g_s  = col_f64(rcols, "g_sem")
            lm = analyze_rdf(r_nm, g_m, rho_num)
            r1 = lm.r1; g1 = lm.g1; r_min1 = lm.r_min1; g_min1 = lm.g_min1
            r2 = lm.r2; g2 = lm.g2; coord_n1 = lm.coord_n1
            rdf_storage[model_id] = (; r_nm, g_m, g_s, lm)
        end

        @printf("\n  Run: %-20s (%s | %s + %s | ljpme=%s | N_mol=%d | rc=%.2f nm | %.3f ns)\n",
                run_id, model_lbl, baro, thermo, string(use_ljpme), n_mol, rc, prod_ns)
        @printf("    <T_full>       = %.2f ± %.2f K   (bath target: %.2f K; rigid librational shadow ~ 1 - w_L^2 dt^2 / 8)\n",
                T_st.mean, T_st.sem, TEMP_K)
        if use_ljpme
            @printf("    <rho> (LJPME)  = %.5f ± %.5f g/cm^3  (full-dispersion ref: ~%.3f g/cm^3)\n",
                    rho_st.mean, rho_st.sem, ref.rho_full_lit)
        else
            @printf("    <rho> (trunc.) = %.5f ± %.5f g/cm^3  (omitted dP_tail=%+.1f bar -> d_rho=%+.4f -> extrap full ~%.4f)\n",
                    rho_st.mean, rho_st.sem, dP_omitted, drho_omitted, rho_extrap_full)
        end
        @printf("    <U_pot>/N_mol  = %.3f ± %.3f kJ/mol  (tail+shift: %+.3f -> dH_vap raw=%.2f, pol=%.2f vs %.2f kJ/mol)\n",
                U_st.mean, U_st.sem, dU_corr, dH_vap_raw, dH_vap_pol, ref.dhvap_lit)
        @printf("    <P>            = %+.2f ± %.2f bar\n", P_st.mean, P_st.sem)
        @printf("    kappa_T        = %.2f ± %.2f x 10^-6 bar^-1  (Vega & Abascal: %.1f; 8-blk SE-of-SE ~%.1f%%)\n",
                kap_st.val, kap_st.sem, ref.kappa_lit, se_of_se_pct)
        if has_dip_rdf
            z_va = eps_sem > 0 ? (eps_val - ref.eps_lit) / eps_sem : 0.0
            if isfinite(ref.eps_rb89)
                z_rb = eps_sem > 0 ? (eps_val - ref.eps_rb89) / eps_sem : 0.0
                @printf("    eps_0          = %.2f ± %.2f (g_K=%.3f; vs Vega&Abascal %.1f: %+.2fσ; vs Reddy&Berkowitz %.1f: %+.2fσ; SE-of-SE ~%.1f%%)\n",
                        eps_val, eps_sem, gK_val, ref.eps_lit, z_va, ref.eps_rb89, z_rb, se_of_se_pct)
            else
                @printf("    eps_0          = %.2f ± %.2f (g_K=%.3f; vs Vega&Abascal %.1f: %+.2fσ; SE-of-SE ~%.1f%%)\n",
                        eps_val, eps_sem, gK_val, ref.eps_lit, z_va, se_of_se_pct)
            end
            @printf("    g_OO(r)        : r1=%.3f nm (g1=%.3f), r_min=%.3f nm (n_c=%.2f), r2=%.3f nm (g2=%.3f)\n",
                    r1, g1, r_min1, coord_n1, r2, g2)
        end
        if isfinite(mc_acc)
            @printf("    MC acceptance  = %.1f%%\n", 100.0 * mc_acc)
        end

        # Software/constraint checks (separated from physical validation)
        record_check(verify_check("Zero NaNs ($(run_id))", nan_count == 0, "nans=$nan_count"))
        record_check(verify_check("SETTLE rigid geometry ($(run_id))",
                                  max_doh < 1e-6 && max_dhh < 1e-6,
                                  @sprintf("max|dOH|=%.2e, max|dHH|=%.2e nm", max_doh, max_dhh)))

        # Physical validation gates
        record_phys(verify_range("Full-step T_kin ($(run_id))", T_st.mean, T_st.sem, 288.0, 302.0; unit="K", fast_relax=fast))
        record_phys(verify_range("Density ($(run_id))", rho_st.mean, rho_st.sem, ref.rho_lo, ref.rho_hi; unit="g/cm^3", fast_relax=fast))
        record_phys(verify_range("Compressibility ($(run_id))", kap_st.val, kap_st.sem, ref.kappa_lo, ref.kappa_hi; unit="1e-6/bar", fast_relax=fast))

        if has_dip_rdf
            record_phys(verify_consistent("Dielectric eps_0 vs V&A ($(run_id))", eps_val, eps_sem, ref.eps_lit;
                                          zmax=3.0, fast_relax=fast))
            record_phys(verify_range("RDF 1st peak g1 ($(run_id))", g1, 0.02, ref.g1_lo, ref.g1_hi; fast_relax=fast))
            record_phys(verify_range("RDF 2nd peak g2 ($(run_id))", g2, 0.02, ref.g2_lo, ref.g2_hi; fast_relax=fast))
        end

        results[run_id] = (;
            run_id, model_id, model_lbl, baro, thermo, use_ljpme, n_mol, rc, prod_ns,
            T_mean=T_st.mean, T_sem=T_st.sem,
            rho_mean=rho_st.mean, rho_sem=rho_st.sem,
            U_mean=U_st.mean, U_sem=U_st.sem,
            dU_tail=dU_corr, dP_tail=dP_omitted, dH_vap_raw, dH_vap_pol,
            P_mean=P_st.mean, P_sem=P_st.sem,
            kappa=kap_st.val, kappa_sem=kap_st.sem,
            eps=eps_val, eps_sem=eps_sem, gK=gK_val,
            r1, g1, r_min1, g_min1, r2, g2, coord_n1,
            max_doh, max_dhh, nan_count, mc_acc,
        )

        push!(summary_rows, String[
            run_id, model_id, model_lbl, baro, thermo,
            string(n_mol), @sprintf("%.4f", rc), @sprintf("%.4f", prod_ns),
            @sprintf("%.4f", T_st.mean), @sprintf("%.4f", T_st.sem),
            @sprintf("%.6f", rho_st.mean), @sprintf("%.6f", rho_st.sem),
            @sprintf("%.4f", use_ljpme ? ref.rho_full_lit : ref.rho_lit),
            @sprintf("%.5f", U_st.mean), @sprintf("%.5f", U_st.sem),
            @sprintf("%.5f", dU_corr), @sprintf("%.4f", dH_vap_pol),
            @sprintf("%.4f", P_st.mean), @sprintf("%.4f", P_st.sem),
            @sprintf("%.4f", kap_st.val), @sprintf("%.4f", kap_st.sem),
            @sprintf("%.2f", ref.kappa_lit),
            isfinite(eps_val) ? @sprintf("%.4f", eps_val) : "NaN",
            isfinite(eps_sem) ? @sprintf("%.4f", eps_sem) : "NaN",
            @sprintf("%.2f", ref.eps_lit),
            isfinite(gK_val) ? @sprintf("%.4f", gK_val) : "NaN",
            isfinite(r1) ? @sprintf("%.4f", r1) : "NaN",
            isfinite(g1) ? @sprintf("%.4f", g1) : "NaN",
            isfinite(r2) ? @sprintf("%.4f", r2) : "NaN",
            isfinite(g2) ? @sprintf("%.4f", g2) : "NaN",
            isfinite(coord_n1) ? @sprintf("%.3f", coord_n1) : "NaN",
            @sprintf("%.4e", max_doh), @sprintf("%.4e", max_dhh), string(nan_count),
            isfinite(mc_acc) ? @sprintf("%.4f", mc_acc) : "NaN",
        ])
    end

    # --- Part B: Barostat Parity (Explicit Combined SEMs, NO Silent Pooling) & Model Ordering ---
    println("\n--- Part B: Barostat Parity (StochasticCellRescaling vs MonteCarloBarostat) & Model Ordering ---")
    parity_rows = Vector{Vector{String}}()
    for (mid, mlbl) in (("spce", "SPC/E"), ("tip3p", "TIP3P"))
        r_cr = results["$(mid)_crescale"]
        r_mc = results["$(mid)_mc"]
        rho_avg  = 0.5 * (r_cr.rho_mean + r_mc.rho_mean)
        drho     = r_cr.rho_mean - r_mc.rho_mean
        drho_se  = hypot(r_cr.rho_sem, r_mc.rho_sem)
        drho_pct = 100.0 * abs(drho) / rho_avg
        drho_sem = 100.0 * drho_se / rho_avg

        U_avg  = abs(0.5 * (r_cr.U_mean + r_mc.U_mean))
        dU     = r_cr.U_mean - r_mc.U_mean
        dU_se  = hypot(r_cr.U_sem, r_mc.U_sem)
        dU_pct = 100.0 * abs(dU) / U_avg
        dU_sem = 100.0 * dU_se / U_avg

        dkap    = r_cr.kappa - r_mc.kappa
        dkap_se = hypot(r_cr.kappa_sem, r_mc.kappa_sem)
        dkap_z  = dkap_se > 0 ? dkap / dkap_se : 0.0

        @printf("  %s C-rescale vs MC: Δρ/ρ = %+.3f ± %.3f%% (%+.2fσ) | ΔU/|U| = %+.3f ± %.3f%% (%+.2fσ)\n",
                mlbl, 100.0 * drho / rho_avg, drho_sem, drho / max(drho_se, 1e-15),
                100.0 * dU / U_avg, dU_sem, dU / max(dU_se, 1e-15))
        record_phys(verify_consistent("Barostat rho parity ($(mlbl))", r_cr.rho_mean, r_cr.rho_sem, r_mc.rho_mean;
                                      ref_err=r_mc.rho_sem, zmax=3.0, unit="g/cm^3", fast_relax=fast))
        record_phys(verify_consistent("Barostat U_pot parity ($(mlbl))", r_cr.U_mean, r_cr.U_sem, r_mc.U_mean;
                                      ref_err=r_mc.U_sem, zmax=3.0, unit="kJ/mol", fast_relax=fast))
        # Report kappa_T separately (NEVER silently inverse-variance pool C-rescale and MC)
        report_diagnostic("Barostat kappa_T diff ($(mlbl))", dkap, dkap_se;
                          unit="1e-6/bar", note=@sprintf("%+.2fσ (CR=%.1f±%.1f vs MC=%.1f±%.1f)",
                                                         dkap_z, r_cr.kappa, r_cr.kappa_sem, r_mc.kappa, r_mc.kappa_sem))

        push!(parity_rows, String[
            mid, mlbl,
            @sprintf("%.6f", r_cr.rho_mean), @sprintf("%.6f", r_cr.rho_sem),
            @sprintf("%.6f", r_mc.rho_mean), @sprintf("%.6f", r_mc.rho_sem),
            @sprintf("%.4f", drho_pct), @sprintf("%.4f", drho_sem),
            @sprintf("%.5f", r_cr.U_mean), @sprintf("%.5f", r_cr.U_sem),
            @sprintf("%.5f", r_mc.U_mean), @sprintf("%.5f", r_mc.U_sem),
            @sprintf("%.4f", dU_pct), @sprintf("%.4f", dU_sem),
        ])
    end

    # If LJPME SPC/E run is present, compare its full-dispersion density directly against truncated SPC/E
    if haskey(results, "spce_ljpme_crescale")
        r_tr = results["spce_crescale"]
        r_lp = results["spce_ljpme_crescale"]
        dr_lp = r_lp.rho_mean - r_tr.rho_mean
        dr_lp_se = hypot(r_lp.rho_sem, r_tr.rho_sem)
        report_diagnostic("SPC/E LJPME - trunc. density shift", dr_lp, dr_lp_se;
                          unit="g/cm^3", note=@sprintf("LJPME=%.5f vs trunc=%.5f (analytical tail shift ~+0.0053)",
                                                       r_lp.rho_mean, r_tr.rho_mean))
    end

    spce = results["spce_crescale"]
    tip3p = results["tip3p_crescale"]
    record_phys(verify_range("SPC/E denser than TIP3P (d_rho)", spce.rho_mean - tip3p.rho_mean,
                             hypot(spce.rho_sem, tip3p.rho_sem), 0.008, 0.025; unit="g/cm^3", fast_relax=fast))
    record_phys(verify_range("TIP3P more compressible (d_kappa)", tip3p.kappa - spce.kappa,
                             hypot(tip3p.kappa_sem, spce.kappa_sem), 4.0, 30.0; unit="1e-6/bar", fast_relax=fast))
    record_phys(verify_range("TIP3P higher eps_0 (d_eps)", tip3p.eps - spce.eps,
                             hypot(tip3p.eps_sem, spce.eps_sem), 5.0, 45.0; fast_relax=fast))
    record_phys(verify_range("SPC/E stronger 2nd peak (d_g2)", spce.g2 - tip3p.g2,
                             0.02, 0.05, 0.25; fast_relax=fast))

    # Export summary CSVs for plot.py
    write_csv(
        joinpath(outdir, "summary_thermo.csv"),
        [
            "run_id", "model_id", "model_label", "barostat", "thermostat",
            "n_mol", "rc_nm", "prod_ns",
            "T_mean", "T_sem",
            "rho_mean", "rho_sem", "rho_lit",
            "U_mean", "U_sem", "dU_tail", "dH_vap_pol",
            "P_mean", "P_sem",
            "kappa_mean", "kappa_sem", "kappa_lit",
            "eps_mean", "eps_sem", "eps_lit", "gK",
            "r1_nm", "g1", "r2_nm", "g2", "coord_n1",
            "max_dOH_nm", "max_dHH_nm", "nan_count", "mc_accept",
        ],
        summary_rows,
    )
    write_csv(
        joinpath(outdir, "summary_parity.csv"),
        [
            "model_id", "model_label",
            "rho_cr", "rho_cr_sem", "rho_mc", "rho_mc_sem", "drho_pct", "drho_sem_pct",
            "U_cr", "U_cr_sem", "U_mc", "U_mc_sem", "dU_pct", "dU_sem_pct",
        ],
        parity_rows,
    )

    trace_rows = Vector{Vector{String}}()
    for rid in ("spce_crescale", "spce_mc", "tip3p_crescale", "tip3p_mc")
        haskey(trace_cols_dict, rid) || continue
        ts, rs = trace_cols_dict[rid]
        for k in eachindex(ts)
            push!(trace_rows, String[rid, @sprintf("%.6f", ts[k] * 1e-3), @sprintf("%.6f", rs[k])])
        end
    end
    write_csv(joinpath(outdir, "summary_density_trace.csv"), ["run_id", "time_ns", "rho_gcm3"], trace_rows)

    if haskey(rdf_storage, "spce") && haskey(rdf_storage, "tip3p")
        rs = rdf_storage["spce"]
        rt = rdf_storage["tip3p"]
        rdf_out = Vector{Vector{String}}(undef, length(rs.r_nm))
        for k in eachindex(rs.r_nm)
            rdf_out[k] = String[
                @sprintf("%.6f", rs.r_nm[k]),
                @sprintf("%.6f", rs.g_m[k]), @sprintf("%.6f", rs.g_s[k]),
                @sprintf("%.6f", rt.g_m[k]), @sprintf("%.6f", rt.g_s[k]),
            ]
        end
        write_csv(
            joinpath(outdir, "summary_rdf.csv"),
            ["r_nm", "spce_g", "spce_sem", "tip3p_g", "tip3p_sem"],
            rdf_out,
        )
    end

    if haskey(dielec_running, "spce") && haskey(dielec_running, "tip3p")
        drun_rows = Vector{Vector{String}}()
        for mid in ("spce", "tip3p")
            ts, es = dielec_running[mid]
            for k in eachindex(ts)
                push!(drun_rows, String[mid, @sprintf("%.6f", ts[k]), @sprintf("%.4f", es[k])])
            end
        end
        write_csv(joinpath(outdir, "summary_dielectric_running.csv"), ["model_id", "time_ns", "eps_running"], drun_rows)
    end

    println("\n==========================================================================")
    @printf("T04 Software/API Checks  : %d/%d CHECK_OK\n", n_checks_pass, n_checks)
    @printf("T04 Physical Validations : %d/%d PASS\n", n_phys_pass, n_phys)
    if phys_ok && checks_ok
        println("OVERALL T04 STATUS: PASS")
    else
        println("OVERALL T04 STATUS: FAIL")
        exit(1)
    end
    println("==========================================================================")
end

main()
