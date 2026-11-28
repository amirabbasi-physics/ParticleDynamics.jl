#!/usr/bin/env python3
"""
Tutorial T02: Publication-grade 300-DPI Matplotlib figures for
Canonical Thermostat Accuracy — Configurational Timestep Bias & Conserved Effective Energy.

Reads CSV outputs from `tutorials/T02_thermostat_accuracy/out/` (or `TUTORIAL_OUT`)
and writes:
  - docs/src/assets/tutorials/t02_timestep_bias.png
  - docs/src/assets/tutorials/t02_canonical_audit.png
"""

import csv
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Palette mandated by ParticleDynamics v1.0.0 tutorial style guide
NAVY = "#0F2942"
TEAL = "#00897B"
COBALT = "#1976D2"
AMBER = "#D97706"
CRIMSON = "#C62828"
SLATE = "#475569"
LIGHT_GRID = "#E2E8F0"

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
OUT_DIR = Path(os.environ.get("TUTORIAL_OUT", str(SCRIPT_DIR / "out")))
ASSET_DIR = REPO_ROOT / "docs" / "src" / "assets" / "tutorials"
ASSET_DIR.mkdir(parents=True, exist_ok=True)


def read_csv_cols(path: Path) -> dict[str, list[str]]:
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        cols: dict[str, list[str]] = {k: [] for k in (reader.fieldnames or [])}
        for row in reader:
            for k, v in row.items():
                cols[k].append(v.strip())
    return cols


def col_float(cols: dict[str, list[str]], key: str) -> np.ndarray:
    return np.array([float(x) for x in cols[key]], dtype=np.float64)


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": LIGHT_GRID,
        "grid.linewidth": 0.7,
        "savefig.dpi": 300,
    })


def gamma_pdf_per_n(k_per_n: np.ndarray, dof: float, kT: float, N: int) -> np.ndarray:
    """Exact canonical Gamma(d/2, kT) probability density transformed to K/N."""
    alpha = 0.5 * dof
    K = k_per_n * N
    log_pK = (alpha - 1.0) * np.log(K) - K / kT - alpha * math.log(kT) - math.lgamma(alpha)
    return N * np.exp(log_pK)


def plot_timestep_bias() -> Path:
    sw = read_csv_cols(OUT_DIR / "dt_sweep.csv")
    schemes = sw["scheme"]
    dts = col_float(sw, "dt")
    u_vals = col_float(sw, "U_per_N")
    u_sems = col_float(sw, "U_per_N_sem")
    w_vals = col_float(sw, "W_per_3V")
    w_sems = col_float(sw, "W_per_3V_sem")
    t_vals = col_float(sw, "T_kin")
    t_sems = col_float(sw, "T_kin_sem")

    ref_i = schemes.index("REF_BAOAB")
    U_ref, U_ref_sem = u_vals[ref_i], u_sems[ref_i]
    W_ref, W_ref_sem = w_vals[ref_i], w_sems[ref_i]

    # Use independent Einstein frequency omega_E from <|F|^2>/(3 N m kT) if available;
    # fall back to fitted label only for legacy outputs without einstein_frequency.csv.
    ef_path = OUT_DIR / "einstein_frequency.csv"
    if ef_path.exists():
        ef_cols = read_csv_cols(ef_path)
        ef_map = dict(zip(ef_cols["metric"], ef_cols["value"]))
        omega_E = float(ef_map["omega_E"])
        shadow_lbl = rf"Shadow $1 - \omega_E^2 \Delta t^2 / 4$ ($\omega_E={omega_E:.1f}$ from $\langle|\mathbf{{F}}|^2\rangle$)"
    else:
        bao_mask = np.array([s == "BAOAB" for s in schemes])
        x_fit = 0.25 * dts[bao_mask] ** 2
        y_fit = 1.0 - t_vals[bao_mask]
        omega_E = math.sqrt(max(float(np.dot(x_fit, y_fit) / np.dot(x_fit, x_fit)), 0.0))
        shadow_lbl = rf"Shadow $1 - \omega_E^2 \Delta t^2 / 4$ (fitted $\omega_E={omega_E:.1f}$)"

    # Fit quadratic overheating curve for NHC_gromacs
    nhc_mask = np.array([s == "NHC_gromacs" for s in schemes])
    dt_nhc = dts[nhc_mask]
    c_u_nhc = float(np.dot(dt_nhc**2, u_vals[nhc_mask] - U_ref) / np.dot(dt_nhc**2, dt_nhc**2))
    c_w_nhc = float(np.dot(dt_nhc**2, w_vals[nhc_mask] - W_ref) / np.dot(dt_nhc**2, dt_nhc**2))

    # Slight visual x-offsets only if needed? Keep exact dt with distinct markers/fills!
    series_cfg = [
        ("BAOAB",       "BAOAB",            NAVY,    "o", "-",  5.8, NAVY,   1.8, 6),
        ("BAOABFast",   "BAOABFast",        TEAL,    "o", "--", 7.2, "none", 1.5, 5),
        ("BAOA",        "BAOA (half-step)", COBALT,  "s", "-",  5.2, COBALT, 1.5, 4),
        ("VV_GJF",      "VV (GJF)",         AMBER,   "^", "-.", 5.6, AMBER,  1.5, 4),
        ("CSVR",        "CSVR (half-step)", SLATE,   "D", ":",  4.8, "white",1.5, 4),
        ("NHC_gromacs", "NHC (:gromacs)",   CRIMSON, "v", "-",  6.0, CRIMSON,2.0, 7),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7), constrained_layout=False)
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.145, top=0.79, wspace=0.28)

    dt_grid = np.linspace(0.0, float(np.max(dts)) * 1.04, 200)

    # Reference 2-sigma uncertainty bands on panels (a) and (b)
    axes[0].axhspan(-2.0 * U_ref_sem, 2.0 * U_ref_sem, color=NAVY, alpha=0.07, zorder=1)
    axes[0].axhline(0.0, color=NAVY, lw=0.9, ls=":", alpha=0.6, zorder=1)
    axes[0].plot(dt_grid, c_u_nhc * dt_grid**2, color=CRIMSON, lw=1.1, ls="--", alpha=0.55, zorder=2)

    axes[1].axhspan(-2.0 * W_ref_sem, 2.0 * W_ref_sem, color=NAVY, alpha=0.07, zorder=1)
    axes[1].axhline(0.0, color=NAVY, lw=0.9, ls=":", alpha=0.6, zorder=1)
    axes[1].plot(dt_grid, c_w_nhc * dt_grid**2, color=CRIMSON, lw=1.1, ls="--", alpha=0.55, zorder=2)

    axes[2].axhline(1.0, color=NAVY, lw=0.9, ls=":", alpha=0.6, zorder=1)
    axes[2].plot(
        dt_grid,
        1.0 - 0.25 * (omega_E**2) * (dt_grid**2),
        color=NAVY,
        lw=1.3,
        ls="--",
        alpha=0.7,
        zorder=2,
        label=shadow_lbl,
    )

    handles_top = []
    labels_top = []
    for key, label, color, marker, ls, ms, mfc, lw, z in series_cfg:
        mask = np.array([s == key for s in schemes])
        x = dts[mask]
        order = np.argsort(x)
        x = x[order]
        du = u_vals[mask][order] - U_ref
        du_e = np.hypot(u_sems[mask][order], U_ref_sem)
        dw = w_vals[mask][order] - W_ref
        dw_e = np.hypot(w_sems[mask][order], W_ref_sem)
        tk = t_vals[mask][order]
        tk_e = t_sems[mask][order]

        eb0 = axes[0].errorbar(
            x, du, yerr=du_e, color=color, marker=marker, linestyle=ls,
            markersize=ms, markerfacecolor=mfc, markeredgewidth=1.3,
            linewidth=lw, capsize=2.5, elinewidth=1.0, zorder=z, label=label,
        )
        axes[1].errorbar(
            x, dw, yerr=dw_e, color=color, marker=marker, linestyle=ls,
            markersize=ms, markerfacecolor=mfc, markeredgewidth=1.3,
            linewidth=lw, capsize=2.5, elinewidth=1.0, zorder=z,
        )
        axes[2].errorbar(
            x, tk, yerr=tk_e, color=color, marker=marker, linestyle=ls,
            markersize=ms, markerfacecolor=mfc, markeredgewidth=1.3,
            linewidth=lw, capsize=2.5, elinewidth=1.0, zorder=z,
        )
        handles_top.append(eb0)
        labels_top.append(label)

    # Panel labels & annotations
    axes[0].set_title(r"(a) Configurational Energy Bias $\Delta\langle U/N\rangle$")
    axes[0].set_xlabel(r"Timestep $\Delta t$ ($\tau_{\mathrm{LJ}}$)")
    axes[0].set_ylabel(r"$\langle U/N \rangle(\Delta t) - \langle U/N \rangle_{\mathrm{ref}}$ ($\varepsilon$)")
    axes[0].grid(True, alpha=0.7)
    axes[0].set_ylim(-0.011, 0.031)
    axes[0].annotate(
        r"Full-step NHC: $\mathcal{O}(\Delta t^2)$" + "\noverheating",
        xy=(0.0178, c_u_nhc * 0.0178**2),
        xytext=(0.0045, 0.0205),
        fontsize=8.5, color=CRIMSON, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0, connectionstyle="arc3,rad=-0.12"),
    )

    axes[1].set_title(r"(b) Configurational Virial Bias $\Delta\langle W / 3V\rangle$")
    axes[1].set_xlabel(r"Timestep $\Delta t$ ($\tau_{\mathrm{LJ}}$)")
    axes[1].set_ylabel(r"$\langle W/3V \rangle(\Delta t) - \langle W/3V \rangle_{\mathrm{ref}}$ ($\varepsilon/\sigma^3$)")
    axes[1].grid(True, alpha=0.7)
    axes[1].set_ylim(-0.058, 0.128)
    axes[1].annotate(
        r"BAOAB, BAOABFast, BAOA," + "\n" + r"VV (GJF), CSVR stay unbiased",
        xy=(0.006, 0.004),
        xytext=(0.0022, 0.082),
        fontsize=8.3, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor=NAVY, lw=0.75, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.9, connectionstyle="arc3,rad=0.14"),
    )

    axes[2].set_title(r"(c) Kinetic Temperature $\langle T_{\mathrm{kin}}\rangle(\Delta t)$")
    axes[2].set_xlabel(r"Timestep $\Delta t$ ($\tau_{\mathrm{LJ}}$)")
    axes[2].set_ylabel(r"Measured $\langle T_{\mathrm{kin}} \rangle$ ($\varepsilon/k_B$)")
    axes[2].grid(True, alpha=0.7)
    axes[2].legend(loc="lower left", frameon=True, facecolor="white", edgecolor=LIGHT_GRID, fontsize=8.3)
    axes[2].annotate(
        r"BAOA: half-step $v$" + "\n" + r"($T_{\mathrm{kin}}\approx 1$, unbiased $U$)",
        xy=(0.014, 1.0032),
        xytext=(0.0042, 1.0078),
        fontsize=8.2, color=COBALT,
        arrowprops=dict(arrowstyle="->", color=COBALT, lw=0.95, connectionstyle="arc3,rad=-0.1"),
    )
    axes[2].set_ylim(0.962, 1.0155)

    for ax in axes:
        ax.set_xlim(0.001, 0.0212)
        ax.set_xticks([0.002, 0.006, 0.010, 0.014, 0.018, 0.020])
        ax.set_xticklabels(["0.002", "0.006", "0.010", "0.014", "0.018", "0.020"])

    fig.suptitle(
        r"Dense 3D Lennard-Jones Liquid ($N=512,\;\rho^*=0.80,\;T^*=1.00$, Force-Switched $r_c=2.5\sigma$, Float64): Timestep Accuracy Audit",
        fontsize=11.5, fontweight="bold", color=NAVY, y=0.97,
    )
    fig.legend(
        handles_top, labels_top, loc="upper center", bbox_to_anchor=(0.51, 0.915),
        ncol=6, frameon=True, facecolor="#F8FAFC", edgecolor=LIGHT_GRID, columnspacing=1.2,
    )

    out_path = ASSET_DIR / "t02_timestep_bias.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Wrote {out_path}")
    return out_path


def plot_canonical_audit() -> Path:
    c_csvr = read_csv_cols(OUT_DIR / "trace_csvr.csv")
    c_nhcg = read_csv_cols(OUT_DIR / "trace_nhc_gromacs.csv")
    c_nhcl = read_csv_cols(OUT_DIR / "trace_nhc_lammps.csv")
    fl = read_csv_cols(OUT_DIR / "baoab_firstlaw_trace.csv")
    par_cols = read_csv_cols(OUT_DIR / "baoab_fast_parity.csv")
    par = {k: float(v) for k, v in zip(par_cols["metric"], par_cols["value"])}
    hf = read_csv_cols(OUT_DIR / "high_friction_audit.csv")

    N = 512
    dof = float(c_csvr["dof"][0])
    kT = 1.0
    K_can = 0.5 * dof * kT
    var_can = 0.5 * dof * kT**2

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), constrained_layout=False)
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.075, top=0.905, wspace=0.25, hspace=0.32)

    # -------------------------------------------------------------------------
    # Panel (a): Canonical Kinetic Energy Distribution P(K/N) vs Exact Gamma
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    k_csvr = col_float(c_csvr, "kinetic_energy")
    k_nhcg = col_float(c_nhcg, "kinetic_energy")
    k_nhcl = col_float(c_nhcl, "kinetic_energy")

    bins = np.linspace(1.30, 1.70, 46)
    ax.hist(k_csvr / N, bins=bins, density=True, histtype="step", lw=1.8, color=TEAL,
            label=rf"CSVR ($\sigma_K^2/\sigma_{{can}}^2 = {np.var(k_csvr, ddof=1)/var_can:.3f}$)")
    ax.hist(k_csvr / N, bins=bins, density=True, histtype="stepfilled", alpha=0.12, color=TEAL)
    ax.hist(k_nhcg / N, bins=bins, density=True, histtype="step", lw=1.6, ls="--", color=COBALT,
            label=rf"NHC :gromacs ($\sigma_K^2/\sigma_{{can}}^2 = {np.var(k_nhcg, ddof=1)/var_can:.3f}$)")
    ax.hist(k_nhcl / N, bins=bins, density=True, histtype="step", lw=1.6, ls="-.", color=AMBER,
            label=rf"NHC :lammps ($\sigma_K^2/\sigma_{{can}}^2 = {np.var(k_nhcl, ddof=1)/var_can:.3f}$)")

    k_grid = np.linspace(1.30, 1.70, 400)
    ax.plot(k_grid, gamma_pdf_per_n(k_grid, dof, kT, N), color=NAVY, lw=2.2,
            label=rf"Analytical $\mathrm{{Gamma}}(d/2, k_B T)$ ($d={int(dof)}$)")

    ax.axvline(K_can / N, color=SLATE, lw=0.9, ls=":", alpha=0.8)
    ax.set_title("(a) Canonical Kinetic Energy Distribution (Bussi et al. 2007)")
    ax.set_xlabel(r"Kinetic energy per particle $K / N$ ($\varepsilon$)")
    ax.set_ylabel(r"Probability density $P(K/N)$")
    ax.set_xlim(1.31, 1.69)
    ax.set_ylim(0.0, 9.7)
    ax.grid(True, alpha=0.65)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=LIGHT_GRID, fontsize=8.3)
    ax.text(
        0.03, 0.94,
        f"$\\langle K \\rangle / K_{{\\mathrm{{can}}}}$:\n"
        f"  CSVR:  {np.mean(k_csvr)/K_can:.4f}\n"
        f"  NHC-G: {np.mean(k_nhcg)/K_can:.4f}\n"
        f"  NHC-L: {np.mean(k_nhcl)/K_can:.4f}",
        transform=ax.transAxes, va="top", ha="left", fontsize=8.1,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor=LIGHT_GRID),
    )

    # -------------------------------------------------------------------------
    # Panel (b): CSVR Conserved Effective Energy H_tilde(t) vs E_tot(t)
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    t_c = col_float(c_csvr, "time")
    e_c = col_float(c_csvr, "total_energy")
    h_c = col_float(c_csvr, "extended_hamiltonian")
    de_c = e_c - np.mean(e_c)
    dh_c = h_c - h_c[0]
    ratio_c = float(np.std(e_c, ddof=1) / max(np.std(h_c, ddof=1), 1e-15))
    slope_c = float(np.polyfit(t_c, h_c, 1)[0]) / N

    ax.plot(t_c, de_c, color=CRIMSON, lw=0.72, alpha=0.60, label=rf"$\Delta E_{{\mathrm{{tot}}}}(t)$ ($\sigma={np.std(e_c, ddof=1):.1f}\,\varepsilon$)")
    ax.plot(t_c, dh_c, color=NAVY, lw=1.9, label=rf"$\Delta \tilde{{H}}(t) = \Delta(E_{{\mathrm{{tot}}}} + Q_{{\mathrm{{bath}}}})$ ($\sigma={np.std(h_c, ddof=1):.3f}\,\varepsilon$)")
    ax.set_title(r"(b) CSVR Conserved Effective Energy $\tilde{H}(t)$ ($\Delta t=0.002,\;\tau=0.5$)")
    ax.set_xlabel(r"Production time $t$ ($\tau_{\mathrm{LJ}}$)")
    ax.set_ylabel(r"Energy deviation ($\varepsilon$)")
    ax.grid(True, alpha=0.65)
    ax.set_ylim(-235, 175)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=LIGHT_GRID, fontsize=8.3)

    # Zoomed inset cleanly placed in dedicated lower-right stage (zero overlap)
    ax_in = ax.inset_axes([0.50, 0.11, 0.47, 0.30])
    ax_in.set_facecolor("white")
    ax_in.patch.set_alpha(0.98)
    ax_in.plot(t_c, dh_c, color=TEAL, lw=0.95)
    ax_in.axhline(0.0, color=NAVY, lw=0.7, ls=":")
    ax_in.set_title(rf"Zoom: $\Delta\tilde{{H}}(t)$ ({ratio_c:.0f}$\times$ tighter)", fontsize=7.9, color=NAVY, pad=2.5, fontweight="bold")
    ax_in.set_xticks([0, 200, 400])
    ax_in.tick_params(labelsize=7.3)
    ax_in.grid(True, alpha=0.5)
    for sp in ("top", "right"):
        ax_in.spines[sp].set_visible(True)
        ax_in.spines[sp].set_color("#94A3B8")
    ax.text(
        0.03, 0.08,
        f"Linear drift:\n$|d\\tilde{{H}}/dt|/N = {abs(slope_c):.2e}\\,\\varepsilon/\\tau_{{\\mathrm{{LJ}}}}$",
        transform=ax.transAxes, fontsize=8.0, color=NAVY, va="bottom",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor=LIGHT_GRID),
    )

    # -------------------------------------------------------------------------
    # Panel (c): NHC Extended Hamiltonian H_NHC(t) (:gromacs SY5 vs :lammps)
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    t_g = col_float(c_nhcg, "time")
    e_g = col_float(c_nhcg, "total_energy")
    h_g = col_float(c_nhcg, "extended_hamiltonian")
    t_l = col_float(c_nhcl, "time")
    e_l = col_float(c_nhcl, "total_energy")
    h_l = col_float(c_nhcl, "extended_hamiltonian")
    dh_g = h_g - h_g[0]
    dh_l = h_l - h_l[0]
    ratio_g = float(np.std(e_g, ddof=1) / max(np.std(h_g, ddof=1), 1e-15))
    ratio_l = float(np.std(e_l, ddof=1) / max(np.std(h_l, ddof=1), 1e-15))
    slope_g = float(np.polyfit(t_g, h_g, 1)[0]) / N
    slope_l = float(np.polyfit(t_l, h_l, 1)[0]) / N

    ax.plot(t_g, e_g - np.mean(e_g), color=CRIMSON, lw=0.70, alpha=0.52,
            label=rf"$\Delta E_{{\mathrm{{tot}}}}(t)$ ($\sigma={np.std(e_g, ddof=1):.1f}\,\varepsilon$)")
    ax.plot(t_g, dh_g, color=COBALT, lw=1.9,
            label=rf"$\Delta H_{{\mathrm{{NHC}}}}$ :gromacs SY5 ({ratio_g:.0f}$\times$ tighter)")
    ax.plot(t_l, dh_l, color=AMBER, lw=1.4, ls="--",
            label=rf"$\Delta H_{{\mathrm{{NHC}}}}$ :lammps MTTK ({ratio_l:.0f}$\times$ tighter)")
    ax.set_title(r"(c) Nosé–Hoover Chain Extended Hamiltonian $H_{\mathrm{NHC}}(t)$")
    ax.set_xlabel(r"Production time $t$ ($\tau_{\mathrm{LJ}}$)")
    ax.set_ylabel(r"Energy deviation ($\varepsilon$)")
    ax.grid(True, alpha=0.65)
    ax.set_ylim(-235, 175)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=LIGHT_GRID, fontsize=8.2)

    ax_in2 = ax.inset_axes([0.50, 0.11, 0.47, 0.30])
    ax_in2.set_facecolor("white")
    ax_in2.patch.set_alpha(0.98)
    ax_in2.plot(t_g, dh_g, color=COBALT, lw=0.80)
    ax_in2.plot(t_l, dh_l, color=AMBER, lw=0.80, alpha=0.85)
    ax_in2.axhline(0.0, color=NAVY, lw=0.7, ls=":")
    ax_in2.set_title(r"Zoom: $\Delta H_{\mathrm{NHC}}(t)$ ($\pm 0.04\,\varepsilon$)", fontsize=7.9, color=NAVY, pad=2.5, fontweight="bold")
    ax_in2.set_xticks([0, 200, 400])
    ax_in2.set_yticks([-0.04, 0.0, 0.04])
    ax_in2.tick_params(labelsize=7.3)
    ax_in2.grid(True, alpha=0.5)
    for sp in ("top", "right"):
        ax_in2.spines[sp].set_visible(True)
        ax_in2.spines[sp].set_color("#94A3B8")
    ax.text(
        0.03, 0.08,
        f"Drift $|dH_{{\\mathrm{{NHC}}}}/dt|/N$:\n"
        f"  :gromacs {abs(slope_g):.1e}\n"
        f"  :lammps  {abs(slope_l):.1e}",
        transform=ax.transAxes, fontsize=7.9, color=NAVY, va="bottom",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor=LIGHT_GRID),
    )

    # -------------------------------------------------------------------------
    # Panel (d): BAOAB Stochastic First Law (dU/dq) & High-Friction Damping Audit
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    t_fl = col_float(fl, "time")
    e_fl = col_float(fl, "total_energy")
    b_fl = col_float(fl, "etot_plus_qcum")
    de_fl = e_fl - e_fl[0]
    db_fl = b_fl - b_fl[0]
    ratio_fl = par["firstlaw_suppression_ratio"]

    ax.plot(t_fl, de_fl, color=CRIMSON, lw=1.15, alpha=0.78,
            label=rf"$\Delta E_{{\mathrm{{tot}}}}(t)$ ($\sigma={np.std(e_fl, ddof=1):.1f}\,\varepsilon$)")
    ax.plot(t_fl, db_fl, color=NAVY, lw=2.0,
            label=rf"$\Delta(E_{{\mathrm{{tot}}}} + Q_{{\mathrm{{bath}}}})$ ({ratio_fl:.0f}$\times$ tighter)")
    ax.set_title(r"(d) BAOAB First Law ($\mathrm{d}U/\mathrm{d}q$) & High-Friction Diagnostic")
    ax.set_xlabel(r"Time $t$ ($\tau_{\mathrm{LJ}}$)")
    ax.set_ylabel(r"Energy change from $t_1$ ($\varepsilon$)")
    ax.grid(True, alpha=0.65)
    y_hi = max(float(np.max(de_fl)), 80.0) * 1.48
    y_lo = -max(float(np.max(np.abs(de_fl))), 80.0) * 1.55
    ax.set_ylim(y_lo, y_hi)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=LIGHT_GRID, fontsize=8.3)

    # Inset bar chart cleanly placed in dedicated lower-right stage
    hf_s = hf["scheme"]
    hf_g = col_float(hf, "gamma")
    hf_cv = col_float(hf, "cv1_ratio")
    cv_bao = hf_cv[[i for i in range(len(hf_s)) if hf_s[i] == "BAOAB" and hf_g[i] > 100][0]]
    cv_gjf = hf_cv[[i for i in range(len(hf_s)) if hf_s[i] == "VV_GJF" and hf_g[i] > 100][0]]

    ax_hf = ax.inset_axes([0.52, 0.11, 0.45, 0.30])
    ax_hf.set_facecolor("white")
    ax_hf.patch.set_alpha(0.98)
    bars = ax_hf.bar([0, 1], [cv_bao, cv_gjf], color=[TEAL, AMBER], width=0.48, edgecolor=NAVY, lw=0.8)
    ax_hf.set_xticks([0, 1])
    ax_hf.set_xticklabels(["BAOAB", "VV (GJF)"])
    ax_hf.set_xlim(-0.55, 1.55)
    ax_hf.axhline(0.0, color=NAVY, lw=0.8)
    ax_hf.set_ylim(-0.34, 0.16)
    ax_hf.set_yticks([-0.3, -0.15, 0.0, 0.1])
    ax_hf.set_title(r"$\gamma\Delta t/m = 3$: $C_v(\Delta t)/C_v(0)$", fontsize=7.9, color=NAVY, pad=2.5, fontweight="bold")
    ax_hf.tick_params(labelsize=7.4)
    ax_hf.grid(True, axis="y", alpha=0.5)
    for sp in ("top", "right"):
        ax_hf.spines[sp].set_visible(True)
        ax_hf.spines[sp].set_color("#94A3B8")
    for rect, val in zip(bars, [cv_bao, cv_gjf]):
        va = "bottom" if val >= 0 else "top"
        off = 0.015 if val >= 0 else -0.018
        ax_hf.text(rect.get_x() + rect.get_width() / 2.0, val + off, f"{val:+.3f}",
                   ha="center", va=va, fontsize=7.4, fontweight="bold", color=NAVY)

    ax.text(
        0.03, 0.08,
        f"BAOAB vs BAOABFast\n"
        f"(200 steps, same seed):\n"
        f"max|Δr| = {par['max_dr']:.1e}\n"
        f"BAOABFast heat = 0",
        transform=ax.transAxes, fontsize=7.8, color=NAVY, va="bottom",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor=LIGHT_GRID),
    )

    fig.suptitle(
        r"Canonical Distribution & Conserved Effective Energy Audit ($N=512$ Force-Switched LJ, Float64, $d=3N=1536$)",
        fontsize=11.8, fontweight="bold", color=NAVY, y=0.965,
    )

    out_path = ASSET_DIR / "t02_canonical_audit.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Wrote {out_path}")
    return out_path


def main() -> None:
    setup_style()
    plot_timestep_bias()
    plot_canonical_audit()


if __name__ == "__main__":
    main()
