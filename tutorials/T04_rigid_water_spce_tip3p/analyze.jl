# Tutorial T04: Quantitative Analysis & Literature Verification
# ==============================================================
# Pure-Julia analysis (stdlib only) comparing GPU NPT rigid-water output against:
#   1. Berendsen, Grigera & Straatsma (1987), J. Phys. Chem. 91, 6269 (SPC/E)
#   2. Jorgensen et al. (1983), J. Chem. Phys. 79, 926 (TIP3P)
#   3. Vega & Abascal (2011), Phys. Chem. Chem. Phys. 13, 19663-19688
#      (Table 3/5 bulk density, isothermal compressibility, static dielectric
#      constant, enthalpy of vaporization, and O-O tetrahedral structure)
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

# Vega & Abascal (2011), PCCP 13, 19663-19688 benchmark table (298.15 K, 1 bar)
const VEGA_ABASCAL_REF = Dict(
    "spce" => (
        rho_lit=0.994,     rho_lo=0.989, rho_hi=0.999,
        kappa_lit=46.1,    kappa_lo=40.0, kappa_hi=54.0,
        eps_lit=70.7,      eps_lo=62.0, eps_hi=80.0,
        dhvap_lit=44.10,   # with Berendsen polarization correction (raw 49.32 kJ/mol)
        r1_lit=0.275,      g1_lo=2.85, g1_hi=3.25,
        g2_lo=1.06,        g2_hi=1.22,
    ),
    "tip3p" => (
        rho_lit=0.980,     rho_lo=0.975, rho_hi=0.988,
        kappa_lit=57.4,    kappa_lo=52.0, kappa_hi=72.0,
        eps_lit=94.0,      eps_lo=82.0, eps_hi=112.0,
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
    # kappa_T [nm^3/(kJ/mol)] = Var(V) / (kT * <V>); convert to 1e-6 bar^-1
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
        # Compute mean and variance of V excluding block b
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
    # First peak in [0.24, 0.31] nm
    i1_pool = findall(x -> 0.24 <= x <= 0.31, r)
    i1 = i1_pool[argmax(@view g[i1_pool])]
    r1 = r[i1]; g1 = g[i1]

    # First minimum in [0.30, 0.38] nm
    im_pool = findall(x -> 0.30 <= x <= 0.38, r)
    im = im_pool[argmin(@view g[im_pool])]
    r_min1 = r[im]; g_min1 = g[im]

    # Second tetrahedral peak in [0.40, 0.50] nm
    i2_pool = findall(x -> 0.40 <= x <= 0.50, r)
    i2 = i2_pool[argmax(@view g[i2_pool])]
    r2 = r[i2]; g2 = g[i2]

    # First-shell coordination number n_c = 4*pi*rho_N * integral_0^{r_min1} r^2 g(r) dr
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
    println("  Mode: ", fast ? "TUTORIAL_FAST (relaxed statistical tolerances)" : "PRODUCTION (strict validation)")
    println("==========================================================================")

    all_ok = true

    # Report C²-ESP tuning summary
    esp_cols = read_csv_columns(joinpath(outdir, "esp_tuning.csv"))
    mesh_str = "($(esp_cols["mesh_x"][1]), $(esp_cols["mesh_y"][1]), $(esp_cols["mesh_z"][1]))"
    esp_err = parse(Float64, esp_cols["measured_err"][1])
    esp_cfft = esp_cols["compact_fft_active"][1] == "true"
    @printf("\n[ESP] C²-ESP + CompactFFT: mesh=%s, order=%s, measured rel_err=%.2e, CompactFFT=%s\n",
            mesh_str, esp_cols["order"][1], esp_err, string(esp_cfft))
    @assert esp_cfft "CompactFFT must be active!"
    @assert esp_err <= 5e-4 "Tuned C²-ESP error exceeded 5e-4!"

    man = read_csv_columns(joinpath(outdir, "run_manifest.csv"))
    n_runs = length(man["run_id"])

    summary_rows = Vector{Vector{String}}()
    results = Dict{String,NamedTuple}()
    trace_cols_dict = Dict{String,Tuple{Vector{Float64},Vector{Float64}}}()
    rdf_storage = Dict{String,NamedTuple}()
    dielec_running = Dict{String,Tuple{Vector{Float64},Vector{Float64}}}()

    println("\n--- Part A: Bulk Thermodynamics, Compressibility & Rigid Constraints ---")
    for idx in 1:n_runs
        run_id      = man["run_id"][idx]
        model_id    = man["model_id"][idx]
        model_lbl   = man["model_label"][idx]
        baro        = man["barostat"][idx]
        thermo      = man["thermostat"][idx]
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
        # Note: TableWriter logs `thermo.temperature` in energy units (k_B T in kJ/mol)
        kT_vec   = col_f64(tcols, "thermo.temperature")
        T_K_vec  = kT_vec ./ KB_GROMACS
        Epot_vec = col_f64(tcols, "thermo.potential_energy") ./ n_mol   # kJ/mol per molecule
        P_bar    = col_f64(tcols, "press.pressure") .* GM_TO_BAR
        V_vec    = col_f64(tcols, "press.volume")
        rho_vec  = (n_mol * MASS_H2O / RHO_CONST) ./ V_vec              # g/cm^3

        # Downsample density trace to <= 250 points for clean plotting CSV
        npts = length(t_ps)
        stride_tr = max(1, npts ÷ 250)
        trace_cols_dict[run_id] = (t_ps[1:stride_tr:end], rho_vec[1:stride_tr:end])

        T_st    = block_stats(T_K_vec; nblocks=8)
        rho_st  = block_stats(rho_vec; nblocks=8)
        U_st    = block_stats(Epot_vec; nblocks=8)
        P_st    = block_stats(P_bar; nblocks=8)
        V_st    = block_stats(V_vec; nblocks=8)
        # BAOAB & half-step CSVR sample the exact canonical configurational ensemble at T_bath = 298.15 K
        # (while full-step kinetic T_kin is depressed by ~3-5 K from water's librational shadow factor).
        kap_st  = jackknife_kappa_T(V_vec, KT_GROMACS; nblocks=8)

        mp = MODEL_PARAMS[model_id]
        rho_num = n_mol / V_st.mean
        tail = water_lj_tail(rho_num, mp.sigma_o, mp.eps_o, rc)
        U_full = U_st.mean + tail.dU_kjmol
        dH_vap_raw = -U_full + KT_GROMACS
        dH_vap_pol = dH_vap_raw - mp.e_pol

        # Dielectric constant & Kirkwood g_K (for long C-rescale runs)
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

            # Running cumulative eps_0(t) curve at ~120 evenly spaced checkpoints
            n_d = length(td)
            n_chk = min(120, n_d)
            chk_ids = unique(round.(Int, range(max(10, n_d ÷ 50), n_d; length=n_chk)))
            t_run = Float64[]; e_run = Float64[]
            for ci in chk_ids
                push!(t_run, td[ci] * 1e-3)  # ns
                push!(e_run, compute_dielectric(@view(Vd[1:ci]), @view(Mx[1:ci]),
                                                @view(My[1:ci]), @view(Mz[1:ci]), KT_GROMACS))
            end
            dielec_running[model_id] = (t_run, e_run)
        end

        # O-O RDF analysis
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

        @printf("\n  Run: %-15s (%s | %s + %s | N_mol=%d | rc=%.2f nm | %.3f ns)\n",
                run_id, model_lbl, baro, thermo, n_mol, rc, prod_ns)
        @printf("    <T>            = %.2f ± %.2f K   (target: %.2f K)\n", T_st.mean, T_st.sem, TEMP_K)
        @printf("    <rho>          = %.5f ± %.5f g/cm^3  (Vega & Abascal: %.3f)\n",
                rho_st.mean, rho_st.sem, VEGA_ABASCAL_REF[model_id].rho_lit)
        @printf("    <U_pot>/N_mol  = %.3f ± %.3f kJ/mol  (LJ tail: %+.3f -> dH_vap=%.2f kJ/mol)\n",
                U_st.mean, U_st.sem, tail.dU_kjmol, dH_vap_pol)
        @printf("    <P>            = %+.2f ± %.2f bar   (LJ tail dP: %+.1f bar)\n",
                P_st.mean, P_st.sem, tail.dP_bar)
        @printf("    kappa_T        = %.2f ± %.2f x 10^-6 bar^-1  (Vega & Abascal: %.1f)\n",
                kap_st.val, kap_st.sem, VEGA_ABASCAL_REF[model_id].kappa_lit)
        if has_dip_rdf
            @printf("    eps_0          = %.2f ± %.2f  (g_K = %.3f | Vega & Abascal: %.1f)\n",
                    eps_val, eps_sem, gK_val, VEGA_ABASCAL_REF[model_id].eps_lit)
            @printf("    g_OO(r)        : r1=%.3f nm (g1=%.3f), r_min=%.3f nm (n_c=%.2f), r2=%.3f nm (g2=%.3f)\n",
                    r1, g1, r_min1, coord_n1, r2, g2)
        end
        if isfinite(mc_acc)
            @printf("    MC acceptance  = %.1f%%\n", 100.0 * mc_acc)
        end
        @printf("    Constraints    : max|dOH|=%.2e nm, max|dHH|=%.2e nm, NaNs=%d\n",
                max_doh, max_dhh, nan_count)

        # Quantitative verification gates
        ref = VEGA_ABASCAL_REF[model_id]
        ok_nan = (nan_count == 0)
        ok_oh  = (max_doh < 1e-6)
        ok_hh  = (max_dhh < 1e-6)
        @assert ok_nan "NaNs detected in $(run_id)!"
        @assert ok_oh && ok_hh "Rigid water constraint exceeded 1e-6 nm in $(run_id): dOH=$(max_doh), dHH=$(max_dhh)"

        ok_T   = verify_range("Full-step T_kin ($(run_id))", T_st.mean, T_st.sem, 288.0, 302.0; unit="K", fast_relax=fast)
        ok_rho = verify_range("Density ($(run_id))", rho_st.mean, rho_st.sem, ref.rho_lo, ref.rho_hi; unit="g/cm^3", fast_relax=fast)
        ok_kap = verify_range("Compressibility ($(run_id))", kap_st.val, kap_st.sem, ref.kappa_lo, ref.kappa_hi; unit="1e-6/bar", fast_relax=fast)
        all_ok &= (ok_T && ok_rho && ok_kap)

        if has_dip_rdf
            ok_eps = verify_range("Dielectric eps_0 ($(run_id))", eps_val, eps_sem, ref.eps_lo, ref.eps_hi; fast_relax=fast)
            ok_g1  = verify_range("RDF 1st peak g1 ($(run_id))", g1, 0.02, ref.g1_lo, ref.g1_hi; fast_relax=fast)
            ok_g2  = verify_range("RDF 2nd peak g2 ($(run_id))", g2, 0.02, ref.g2_lo, ref.g2_hi; fast_relax=fast)
            all_ok &= (ok_eps && ok_g1 && ok_g2)
        end

        results[run_id] = (;
            run_id, model_id, model_lbl, baro, thermo, n_mol, rc, prod_ns,
            T_mean=T_st.mean, T_sem=T_st.sem,
            rho_mean=rho_st.mean, rho_sem=rho_st.sem,
            U_mean=U_st.mean, U_sem=U_st.sem,
            dU_tail=tail.dU_kjmol, dP_tail=tail.dP_bar, dH_vap_pol,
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
            @sprintf("%.4f", ref.rho_lit),
            @sprintf("%.5f", U_st.mean), @sprintf("%.5f", U_st.sem),
            @sprintf("%.5f", tail.dU_kjmol), @sprintf("%.4f", dH_vap_pol),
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

    # --- Part B: Cross-Model Ordering & Barostat Parity Checks ---
    println("\n--- Part B: Barostat Parity (StochasticCellRescaling vs MonteCarloBarostat) & Model Ordering ---")
    parity_rows = Vector{Vector{String}}()
    for (mid, mlbl) in (("spce", "SPC/E"), ("tip3p", "TIP3P"))
        r_cr = results["$(mid)_crescale"]
        r_mc = results["$(mid)_mc"]
        drho_pct = 100.0 * abs(r_cr.rho_mean - r_mc.rho_mean) / (0.5 * (r_cr.rho_mean + r_mc.rho_mean))
        drho_sem = 100.0 * hypot(r_cr.rho_sem, r_mc.rho_sem) / (0.5 * (r_cr.rho_mean + r_mc.rho_mean))
        dU_pct   = 100.0 * abs(r_cr.U_mean - r_mc.U_mean) / abs(0.5 * (r_cr.U_mean + r_mc.U_mean))
        dU_sem   = 100.0 * hypot(r_cr.U_sem, r_mc.U_sem) / abs(0.5 * (r_cr.U_mean + r_mc.U_mean))
        ok_pr = verify_range("Barostat rho parity ($(mlbl))", drho_pct, 0.0, 0.0, 0.30; unit="%", fast_relax=fast)
        ok_pu = verify_range("Barostat U_pot parity ($(mlbl))", dU_pct, 0.0, 0.0, 0.30; unit="%", fast_relax=fast)
        all_ok &= (ok_pr && ok_pu)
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

    spce = results["spce_crescale"]
    tip3p = results["tip3p_crescale"]
    ok_ord_rho = verify_range("SPC/E denser than TIP3P (d_rho)", spce.rho_mean - tip3p.rho_mean,
                              hypot(spce.rho_sem, tip3p.rho_sem), 0.008, 0.025; unit="g/cm^3", fast_relax=fast)
    ok_ord_kap = verify_range("TIP3P more compressible (d_kappa)", tip3p.kappa - spce.kappa,
                              hypot(tip3p.kappa_sem, spce.kappa_sem), 4.0, 30.0; unit="1e-6/bar", fast_relax=fast)
    ok_ord_eps = verify_range("TIP3P higher eps_0 (d_eps)", tip3p.eps - spce.eps,
                              hypot(tip3p.eps_sem, spce.eps_sem), 5.0, 45.0; fast_relax=fast)
    ok_ord_g2  = verify_range("SPC/E stronger 2nd peak (d_g2)", spce.g2 - tip3p.g2,
                              0.02, 0.05, 0.25; fast_relax=fast)
    all_ok &= (ok_ord_rho && ok_ord_kap && ok_ord_eps && ok_ord_g2)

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

    # Export downsampled density time traces
    trace_rows = Vector{Vector{String}}()
    for rid in ("spce_crescale", "spce_mc", "tip3p_crescale", "tip3p_mc")
        ts, rs = trace_cols_dict[rid]
        for k in eachindex(ts)
            push!(trace_rows, String[rid, @sprintf("%.6f", ts[k] * 1e-3), @sprintf("%.6f", rs[k])])
        end
    end
    write_csv(joinpath(outdir, "summary_density_trace.csv"), ["run_id", "time_ns", "rho_gcm3"], trace_rows)

    # Export combined RDF table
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

    # Export running dielectric convergence curves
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
    if all_ok
        println("OVERALL T04 VALIDATION: PASS")
    else
        println("OVERALL T04 VALIDATION: FAIL")
        exit(1)
    end
    println("==========================================================================")
end

main()
