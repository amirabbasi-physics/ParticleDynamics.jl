#!/usr/bin/env python3
"""Generate publication-grade 300-DPI figures for Tutorial T04.

Reads summary CSVs produced by `tutorials/T04_rigid_water_spce_tip3p/analyze.jl`
and writes:
  - docs/src/assets/tutorials/t04_thermodynamics_barostats.png
  - docs/src/assets/tutorials/t04_structure_dielectric.png

Usage:
  python3 tutorials/T04_rigid_water_spce_tip3p/plot.py
  python3 tutorials/T04_rigid_water_spce_tip3p/plot.py --data-dir /path/to/summary_csvs
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Cohesive palette shared across the v1.0.0 tutorial curriculum
NAVY = "#0F2942"
TEAL = "#00897B"
COBALT = "#1976D2"
AMBER = "#D97706"
CRIMSON = "#C62828"
SLATE = "#475569"
LIGHT_GRID = "#E2E8F0"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 10.2,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.6,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.4,
            "legend.frameon": True,
            "legend.framealpha": 0.93,
            "legend.edgecolor": "#CBD5E1",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.14,
        }
    )


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, color=LIGHT_GRID, zorder=0)
    ax.tick_params(direction="out", length=4, width=0.8, colors="#1E293B")


def plot_thermodynamics_figure(data_dir: Path, out_path: Path) -> None:
    thermo_rows = read_csv_rows(data_dir / "summary_thermo.csv")
    parity_rows = read_csv_rows(data_dir / "summary_parity.csv")
    trace_rows = read_csv_rows(data_dir / "summary_density_trace.csv")

    by_id = {r["run_id"]: r for r in thermo_rows}
    par_by_model = {r["model_id"]: r for r in parity_rows}

    n_mol = int(by_id["spce_crescale"]["n_mol"])
    rc_nm = float(by_id["spce_crescale"]["rc_nm"])

    fig, (ax_tr, ax_rho, ax_kap) = plt.subplots(1, 3, figsize=(15.0, 4.7), dpi=300)
    fig.subplots_adjust(wspace=0.30)

    # ------------------------------------------------------------------
    # Panel (a): Density Traces rho(t) (C-rescale vs MonteCarloBarostat)
    # ------------------------------------------------------------------
    style_axes(ax_tr)
    trace_cfg = [
        ("spce_crescale", NAVY, "-", "SPC/E — C-rescale (CSVR)"),
        ("spce_mc", COBALT, "-", "SPC/E — MC barostat (CSVR)"),
        ("tip3p_crescale", TEAL, "-", "TIP3P — C-rescale (BAOAB)"),
        ("tip3p_mc", AMBER, "-", "TIP3P — MC barostat (BAOAB)"),
    ]
    t_max = 0.0
    for rid, color, ls, lbl in trace_cfg:
        sub = [r for r in trace_rows if r["run_id"] == rid]
        t_ns = np.array([float(r["time_ns"]) for r in sub])
        rho = np.array([float(r["rho_gcm3"]) for r in sub])
        t_max = max(t_max, float(t_ns[-1]))
        # Light raw trace + crisp rolling average for visual clarity
        ax_tr.plot(t_ns, rho, color=color, linestyle=ls, linewidth=0.75, alpha=0.28, zorder=2)
        win = max(3, min(11, len(rho) // 10))
        if len(rho) >= win:
            kernel = np.ones(win) / win
            rho_sm = np.convolve(rho, kernel, mode="valid")
            t_sm = t_ns[(win - 1) // 2 : (win - 1) // 2 + len(rho_sm)]
            ax_tr.plot(t_sm, rho_sm, color=color, linestyle=ls, linewidth=1.85, alpha=0.95, label=lbl, zorder=4)
        else:
            ax_tr.plot(t_ns, rho, color=color, linestyle=ls, linewidth=1.5, alpha=0.90, label=lbl, zorder=4)

    # Literature reference lines
    ax_tr.axhline(0.997, color=CRIMSON, linestyle=":", linewidth=1.35, zorder=3, label="Expt. (0.997 g/cm³)")
    ax_tr.axhline(0.994, color=NAVY, linestyle="--", linewidth=1.0, alpha=0.55, zorder=2)
    ax_tr.axhline(0.980, color=TEAL, linestyle="--", linewidth=1.0, alpha=0.55, zorder=2)

    ax_tr.set_xlabel("Production time $t$ (ns)")
    ax_tr.set_ylabel(r"Bulk mass density $\rho$ (g cm$^{-3}$)")
    ax_tr.set_title("(a) NPT Density Trajectories", pad=8)
    ax_tr.set_xlim(0.0, t_max)
    ax_tr.set_ylim(0.945, 1.040)
    ax_tr.legend(loc="upper right", fontsize=7.5, ncol=1)

    # ------------------------------------------------------------------
    # Panel (b): Bulk Density Barostat Parity vs Vega & Abascal (2011)
    # ------------------------------------------------------------------
    style_axes(ax_rho)
    models = [("spce", "SPC/E"), ("tip3p", "TIP3P")]
    x_pos = np.array([0.0, 1.0])
    width = 0.28

    cr_vals = [float(by_id[f"{m}_crescale"]["rho_mean"]) for m, _ in models]
    cr_errs = [2.0 * float(by_id[f"{m}_crescale"]["rho_sem"]) for m, _ in models]
    mc_vals = [float(by_id[f"{m}_mc"]["rho_mean"]) for m, _ in models]
    mc_errs = [2.0 * float(by_id[f"{m}_mc"]["rho_sem"]) for m, _ in models]
    lit_vals = [float(by_id[f"{m}_crescale"]["rho_lit"]) for m, _ in models]

    bars_cr = ax_rho.bar(
        x_pos - width / 2 - 0.02,
        cr_vals,
        width=width,
        yerr=cr_errs,
        capsize=4,
        color=NAVY,
        edgecolor="white",
        linewidth=0.8,
        error_kw=dict(ecolor="#1E293B", elinewidth=1.2),
        label="StochasticCellRescaling (DeviceCRescale)",
        zorder=3,
    )
    bars_mc = ax_rho.bar(
        x_pos + width / 2 + 0.02,
        mc_vals,
        width=width,
        yerr=mc_errs,
        capsize=4,
        color=COBALT,
        edgecolor="white",
        linewidth=0.8,
        error_kw=dict(ecolor="#1E293B", elinewidth=1.2),
        label="MonteCarloBarostat (scale=:molecules)",
        zorder=3,
    )

    # Vega & Abascal (2011) diamond markers (with long-range LJ dispersion)
    ax_rho.scatter(
        x_pos,
        lit_vals,
        marker="D",
        s=58,
        facecolor="white",
        edgecolor=AMBER,
        linewidth=2.0,
        zorder=5,
        label="Vega & Abascal (2011) (LJ tail)",
    )
    ax_rho.axhline(0.997, color=CRIMSON, linestyle=":", linewidth=1.4, zorder=2, label="Experiment (0.997)")

    # Parity & numeric callouts above each pair (with combined SEMs)
    for i, (m, _) in enumerate(models):
        drho = float(par_by_model[m]["drho_pct"])
        drho_sem = float(par_by_model[m]["drho_sem_pct"])
        du = float(par_by_model[m]["dU_pct"])
        du_sem = float(par_by_model[m]["dU_sem_pct"])
        y_top = max(cr_vals[i] + cr_errs[i], mc_vals[i] + mc_errs[i], lit_vals[i])
        ax_rho.text(
            x_pos[i],
            y_top + 0.0022,
            f"$|\\Delta\\rho| = {drho:.3f} \\pm {drho_sem:.3f}\\%$\n$|\\Delta U| = {du:.3f} \\pm {du_sem:.3f}\\%$",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=NAVY,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7),
        )

    ax_rho.set_xticks(x_pos)
    ax_rho.set_xticklabels([lbl for _, lbl in models], fontsize=10.2, fontweight="bold")
    ax_rho.set_ylabel(r"Mean density $\langle\rho\rangle$ (g cm$^{-3}$)")
    ax_rho.set_title("(b) Barostat Parity: Density & Energy", pad=8)
    ax_rho.set_ylim(0.960, 1.016)
    ax_rho.set_xlim(-0.55, 1.55)
    ax_rho.legend(loc="lower left", fontsize=7.6)

    # ------------------------------------------------------------------
    # Panel (c): Isothermal Compressibility kappa_T (Volume Fluctuations)
    # ------------------------------------------------------------------
    style_axes(ax_kap)
    k_cr = [float(by_id[f"{m}_crescale"]["kappa_mean"]) for m, _ in models]
    k_cr_e = [float(by_id[f"{m}_crescale"]["kappa_sem"]) for m, _ in models]
    k_mc = [float(by_id[f"{m}_mc"]["kappa_mean"]) for m, _ in models]
    k_mc_e = [float(by_id[f"{m}_mc"]["kappa_sem"]) for m, _ in models]
    k_lit = [float(by_id[f"{m}_crescale"]["kappa_lit"]) for m, _ in models]

    ax_kap.bar(
        x_pos - width / 2 - 0.02,
        k_cr,
        width=width,
        yerr=k_cr_e,
        capsize=4,
        color=TEAL,
        edgecolor="white",
        linewidth=0.8,
        error_kw=dict(ecolor="#1E293B", elinewidth=1.2),
        label="C-rescale (±1 SEM jackknife)",
        zorder=3,
    )
    ax_kap.bar(
        x_pos + width / 2 + 0.02,
        k_mc,
        width=width,
        yerr=k_mc_e,
        capsize=4,
        color=AMBER,
        edgecolor="white",
        linewidth=0.8,
        error_kw=dict(ecolor="#1E293B", elinewidth=1.2),
        label="MC barostat (±1 SEM jackknife)",
        zorder=3,
    )
    ax_kap.scatter(
        x_pos,
        k_lit,
        marker="D",
        s=58,
        facecolor="white",
        edgecolor=NAVY,
        linewidth=2.0,
        zorder=5,
        label="Vega & Abascal (2011)",
    )
    ax_kap.axhline(45.3, color=CRIMSON, linestyle=":", linewidth=1.4, zorder=2, label="Experiment (45.3)")

    for i in range(len(models)):
        ax_kap.text(
            x_pos[i] - width / 2 - 0.02,
            k_cr[i] + k_cr_e[i] + 1.2,
            f"{k_cr[i]:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#0F766E",
            fontweight="bold",
        )
        ax_kap.text(
            x_pos[i] + width / 2 + 0.02,
            k_mc[i] + k_mc_e[i] + 1.2,
            f"{k_mc[i]:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#B45309",
            fontweight="bold",
        )

    ax_kap.set_xticks(x_pos)
    ax_kap.set_xticklabels([lbl for _, lbl in models], fontsize=10.2, fontweight="bold")
    ax_kap.set_ylabel(r"Isothermal compressibility $\kappa_T$ ($10^{-6}$ bar$^{-1}$)")
    ax_kap.set_title(r"(c) Compressibility $\kappa_T = \langle\Delta V^2\rangle/(k_B T \langle V\rangle)$", pad=8)
    y_hi = max(max(k_cr[i] + k_cr_e[i], k_mc[i] + k_mc_e[i], k_lit[i]) for i in range(2))
    ax_kap.set_ylim(0.0, max(94.0, y_hi * 1.48))
    ax_kap.set_xlim(-0.55, 1.55)
    ax_kap.legend(loc="upper left", fontsize=7.5)

    fig.suptitle(
        f"Rigid Water NPT Thermodynamics & GPU Barostat Parity (N = {n_mol} H₂O, 298.15 K, 1 bar, $r_c$ = {rc_nm:.2f} nm, Float32 :fixed64)",
        fontsize=11.8,
        fontweight="bold",
        color=NAVY,
        y=1.03,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_structure_dielectric_figure(data_dir: Path, out_path: Path) -> None:
    thermo_rows = read_csv_rows(data_dir / "summary_thermo.csv")
    rdf_rows = read_csv_rows(data_dir / "summary_rdf.csv")
    drun_rows = read_csv_rows(data_dir / "summary_dielectric_running.csv")

    by_id = {r["run_id"]: r for r in thermo_rows}
    spce_r = by_id["spce_crescale"]
    tip3p_r = by_id["tip3p_crescale"]
    n_mol = int(spce_r["n_mol"])
    prod_ns = float(spce_r["prod_ns"])

    r_nm = np.array([float(r["r_nm"]) for r in rdf_rows])
    g_spce = np.array([float(r["spce_g"]) for r in rdf_rows])
    s_spce = np.array([float(r["spce_sem"]) for r in rdf_rows])
    g_tip3p = np.array([float(r["tip3p_g"]) for r in rdf_rows])
    s_tip3p = np.array([float(r["tip3p_sem"]) for r in rdf_rows])

    fig, (ax_rdf, ax_eps) = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=300)
    fig.subplots_adjust(wspace=0.26)

    # ------------------------------------------------------------------
    # Panel (a): Oxygen-Oxygen RDF g_OO(r) with tetrahedral second-shell inset
    # ------------------------------------------------------------------
    style_axes(ax_rdf)
    ax_rdf.axhline(1.0, color=SLATE, linestyle=":", linewidth=1.0, zorder=1)

    ax_rdf.plot(
        r_nm,
        g_spce,
        color=NAVY,
        linewidth=2.1,
        label=f"SPC/E ($r_1={float(spce_r['r1_nm']):.3f}$ nm, $g_1={float(spce_r['g1']):.2f}$, $g_2={float(spce_r['g2']):.2f}$)",
        zorder=4,
    )
    ax_rdf.fill_between(r_nm, g_spce - 2 * s_spce, g_spce + 2 * s_spce, color=NAVY, alpha=0.16, zorder=3)

    ax_rdf.plot(
        r_nm,
        g_tip3p,
        color=AMBER,
        linewidth=2.1,
        linestyle="--",
        label=f"TIP3P ($r_1={float(tip3p_r['r1_nm']):.3f}$ nm, $g_1={float(tip3p_r['g1']):.2f}$, $g_2={float(tip3p_r['g2']):.2f}$)",
        zorder=4,
    )
    ax_rdf.fill_between(r_nm, g_tip3p - 2 * s_tip3p, g_tip3p + 2 * s_tip3p, color=AMBER, alpha=0.18, zorder=3)

    ax_rdf.set_xlabel(r"Oxygen–oxygen separation $r$ (nm)")
    ax_rdf.set_ylabel(r"Radial distribution function $g_{\mathrm{OO}}(r)$")
    ax_rdf.set_title(r"(a) Oxygen–Oxygen Structure $g_{\mathrm{OO}}(r)$", pad=8)
    ax_rdf.set_xlim(0.20, 0.85)
    ax_rdf.set_ylim(0.0, max(3.45, float(np.max(g_spce)) * 1.14))
    ax_rdf.legend(loc="upper right", fontsize=8.0)

    # Zoomed inset on the second tetrahedral hydration shell (r in [0.31, 0.58] nm),
    # placed cleanly in upper-middle whitespace above the g_OO(r) = 1.0 tail.
    ax_in = ax_rdf.inset_axes([0.46, 0.39, 0.50, 0.40])
    ax_in.set_facecolor("#F8FAFC")
    mask = (r_nm >= 0.31) & (r_nm <= 0.58)
    ax_in.axhline(1.0, color=SLATE, linestyle=":", linewidth=0.9)
    ax_in.plot(r_nm[mask], g_spce[mask], color=NAVY, linewidth=1.8)
    ax_in.fill_between(
        r_nm[mask],
        g_spce[mask] - 2 * s_spce[mask],
        g_spce[mask] + 2 * s_spce[mask],
        color=NAVY,
        alpha=0.18,
    )
    ax_in.plot(r_nm[mask], g_tip3p[mask], color=AMBER, linewidth=1.8, linestyle="--")
    ax_in.fill_between(
        r_nm[mask],
        g_tip3p[mask] - 2 * s_tip3p[mask],
        g_tip3p[mask] + 2 * s_tip3p[mask],
        color=AMBER,
        alpha=0.20,
    )
    ax_in.annotate(
        "Tetrahedral\n2nd shell",
        xy=(float(spce_r["r2_nm"]), float(spce_r["g2"])),
        xytext=(0.485, 1.175),
        fontsize=7.3,
        color=NAVY,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.9),
    )
    ax_in.annotate(
        "TIP3P\nover-fluidized",
        xy=(0.45, float(tip3p_r["g2"])),
        xytext=(0.39, 0.82),
        fontsize=7.2,
        color="#B45309",
        ha="center",
        va="top",
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=0.9),
    )
    ax_in.set_xlim(0.31, 0.58)
    ax_in.set_ylim(0.72, 1.24)
    ax_in.tick_params(labelsize=7.5)
    ax_in.set_title("2nd Hydration Shell Zoom", fontsize=8.0, fontweight="bold", color=NAVY, pad=3)
    for sp in ("top", "right"):
        ax_in.spines[sp].set_visible(False)

    # ------------------------------------------------------------------
    # Panel (b): Static Dielectric Constant eps_0 Running Convergence
    # ------------------------------------------------------------------
    style_axes(ax_eps)
    for mid, color, lbl_base, lit_val, ls_lit in [
        ("tip3p", AMBER, "TIP3P", 94.0, "--"),
        ("spce", NAVY, "SPC/E", 68.0, "--"),
    ]:
        sub = [r for r in drun_rows if r["model_id"] == mid]
        t_ns = np.array([float(r["time_ns"]) for r in sub])
        eps_t = np.array([float(r["eps_running"]) for r in sub])
        row_m = by_id[f"{mid}_crescale"]
        e_fin = float(row_m["eps_mean"])
        e_sem = float(row_m["eps_sem"])

        ax_eps.plot(
            t_ns,
            eps_t,
            color=color,
            linewidth=2.1,
            label=f"{lbl_base}: $\\varepsilon_0 = {e_fin:.1f} \\pm {e_sem:.1f}$ (V&A 2011: {lit_val:.0f})",
            zorder=4,
        )
        # Final jackknife error bar at t_end
        ax_eps.errorbar(
            t_ns[-1],
            e_fin,
            yerr=e_sem,
            fmt="o",
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.9,
            markersize=6.5,
            capsize=4,
            elinewidth=1.4,
            zorder=5,
        )
        ax_eps.axhline(lit_val, color=color, linestyle=ls_lit, linewidth=1.25, alpha=0.65, zorder=2)

    ax_eps.axhline(78.4, color=CRIMSON, linestyle=":", linewidth=1.5, zorder=2, label="Experiment (78.4)")

    # Clean non-overlapping labels for literature dashed lines in open whitespace
    ax_eps.text(prod_ns * 0.04, 96.2, "TIP3P V&A (94)", fontsize=8.0, color="#B45309")
    ax_eps.text(prod_ns * 0.45, 69.5, "SPC/E V&A (68; RB89: 70.7)", fontsize=7.8, color=NAVY)
    ax_eps.text(prod_ns * 0.04, 80.1, "Expt. (78.4)", fontsize=7.8, color=CRIMSON)

    ax_eps.set_xlabel("Cumulative sampling time $t$ (ns)")
    ax_eps.set_ylabel(r"Static dielectric constant $\varepsilon_0(t)$")
    ax_eps.set_title(r"(b) Dielectric Constant Convergence ($\mathbf{M}$ Fluctuations)", pad=8)
    ax_eps.set_xlim(0.0, prod_ns * 1.04)
    ax_eps.set_ylim(30.0, 125.0)
    ax_eps.legend(loc="lower right", fontsize=8.1)

    fig.suptitle(
        f"Liquid Water Structure & Dielectric Response (N = {n_mol} H₂O, {prod_ns:.2f} ns C²-ESP + CompactFFT): SPC/E vs TIP3P",
        fontsize=11.8,
        fontweight="bold",
        color=NAVY,
        y=1.03,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent.parent

    parser = argparse.ArgumentParser(description="Generate T04 publication figures.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=script_dir / "out",
        help="Directory containing analyze.jl summary CSVs (default: tutorials/T04_rigid_water_spce_tip3p/out)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "docs" / "src" / "assets" / "tutorials",
        help="Output directory for PNG assets",
    )
    args = parser.parse_args()

    configure_style()
    fig1 = args.out_dir / "t04_thermodynamics_barostats.png"
    fig2 = args.out_dir / "t04_structure_dielectric.png"

    plot_thermodynamics_figure(args.data_dir, fig1)
    plot_structure_dielectric_figure(args.data_dir, fig2)
    print(f"Wrote {fig1}")
    print(f"Wrote {fig2}")


if __name__ == "__main__":
    main()
