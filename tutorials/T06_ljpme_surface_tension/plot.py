#!/usr/bin/env python3
"""Generate publication-grade 300-DPI figures for Tutorial T06:
Why Long-Range Dispersion Matters — Liquid–Vapor Surface Tension with DispersionESP (LJPME).

Reads summary and profile CSVs produced by `run.jl` and `analyze.jl` in
`tutorials/T06_ljpme_surface_tension/out/` (or `--data-dir` / `$TUTORIAL_OUT`) and writes:
  - docs/src/assets/tutorials/t06_lj_slab_ljpme.png
  - docs/src/assets/tutorials/t06_spce_water_ljpme.png

Usage:
  python3 tutorials/T06_ljpme_surface_tension/plot.py
  python3 tutorials/T06_ljpme_surface_tension/plot.py --data-dir /path/to/out
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Cohesive ParticleDynamics v1.0.0 documentation palette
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
            "font.size": 10.0,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.4,
            "axes.labelcolor": NAVY,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.4,
            "ytick.labelsize": 9.4,
            "xtick.color": "#1E293B",
            "ytick.color": "#1E293B",
            "legend.fontsize": 8.2,
            "legend.frameon": True,
            "legend.framealpha": 0.94,
            "legend.edgecolor": "#CBD5E1",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
            "mathtext.fontset": "dejavusans",
        }
    )


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def read_metadata(path: Path) -> dict[str, str]:
    return {r["key"]: r["value"] for r in read_csv_rows(path)}


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.55, color=LIGHT_GRID, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(direction="out", length=4, width=0.8, colors="#1E293B")


def plot_lj_figure(data_dir: Path, out_path: Path) -> None:
    meta = read_metadata(data_dir / "metadata.csv")
    rows = {r["run_id"]: r for r in read_csv_rows(data_dir / "summary_lj.csv")}
    cumul_all = read_csv_rows(data_dir / "summary_lj_cumul.csv")

    n_atoms = int(meta["lj_N"])
    lx = float(meta["lj_Lx"])
    lz = float(meta["lj_Lz"])

    fig, (ax_g, ax_c, ax_p) = plt.subplots(1, 3, figsize=(14.8, 4.7), dpi=300)
    fig.subplots_adjust(wspace=0.28)

    # ------------------------------------------------------------------
    # Panel (a): Surface tension gamma* vs cutoff & dispersion treatment
    # ------------------------------------------------------------------
    style_axes(ax_g)

    # Full-LJ literature band at T* = 0.85 (Vega & de Miguel 2007 / Isele-Holder 2012 / Potoff 2000: ~0.78-0.84)
    ax_g.axhspan(0.78, 0.84, color=TEAL, alpha=0.15, zorder=1)
    ax_g.axhline(
        0.81,
        color=TEAL,
        linestyle="--",
        linewidth=1.5,
        zorder=2,
        label=r"Full LJ lit. ($0.81 \pm 0.03$)",
    )

    # Truncated (:none) trendline across rc = 2.5 -> 4.0
    r_tr25 = rows["lj_trunc_rc25_none"]
    r_tr40 = rows["lj_trunc_rc40_none"]
    r_fs25 = rows["lj_trunc_rc25_fswitch"]
    r_ps25 = rows["lj_trunc_rc25_pswitch"]
    r_lp25 = rows["lj_ljpme_rc25"]
    r_lp35 = rows["lj_ljpme_rc35"]

    tr_rc = np.array([float(r_tr25["rc"]), float(r_tr40["rc"])])
    tr_g = np.array([float(r_tr25["gamma_mean"]), float(r_tr40["gamma_mean"])])
    tr_e = np.array([float(r_tr25["gamma_sem"]), float(r_tr40["gamma_sem"])])

    lp_rc = np.array([float(r_lp25["rc"]), float(r_lp35["rc"])])
    lp_g = np.array([float(r_lp25["gamma_mean"]), float(r_lp35["gamma_mean"])])
    lp_e = np.array([float(r_lp25["gamma_sem"]), float(r_lp35["gamma_sem"])])

    ax_g.plot(tr_rc, tr_g, color=CRIMSON, linestyle=":", linewidth=1.6, alpha=0.85, zorder=3)
    ax_g.errorbar(
        tr_rc,
        tr_g,
        yerr=tr_e,
        fmt="o",
        color=CRIMSON,
        markeredgecolor="white",
        markeredgewidth=0.9,
        markersize=7.6,
        capsize=3.5,
        elinewidth=1.35,
        zorder=5,
        label=r"Truncated LJ (:none)",
    )

    ax_g.errorbar(
        [float(r_fs25["rc"]) - 0.08],
        [float(r_fs25["gamma_mean"])],
        yerr=[float(r_fs25["gamma_sem"])],
        fmt="s",
        color=AMBER,
        markeredgecolor="white",
        markeredgewidth=0.9,
        markersize=7.0,
        capsize=3.2,
        elinewidth=1.3,
        zorder=5,
        label=r"Force-switch ($r_c=2.5$)",
    )

    ax_g.errorbar(
        [float(r_ps25["rc"]) + 0.08],
        [float(r_ps25["gamma_mean"])],
        yerr=[float(r_ps25["gamma_sem"])],
        fmt="D",
        color=COBALT,
        markerfacecolor="white",
        markeredgecolor=COBALT,
        markeredgewidth=1.6,
        markersize=6.4,
        capsize=3.2,
        elinewidth=1.3,
        zorder=5,
        label=r"Potential-switch ($r_c=2.5$)",
    )

    ax_g.plot(lp_rc, lp_g, color=NAVY, linestyle="-", linewidth=1.8, alpha=0.9, zorder=4)
    ax_g.errorbar(
        lp_rc,
        lp_g,
        yerr=lp_e,
        fmt="*",
        color=NAVY,
        markeredgecolor="white",
        markeredgewidth=0.6,
        markersize=11.5,
        capsize=3.5,
        elinewidth=1.4,
        zorder=6,
        label=r"DispersionESP (LJPME)",
    )

    # Annotate systematic underestimation at rc = 2.5 and rc = 4.0
    g_lp_avg = 0.5 * (lp_g[0] + lp_g[1])
    under25 = 100.0 * (1.0 - tr_g[0] / g_lp_avg)
    under40 = 100.0 * (1.0 - tr_g[1] / g_lp_avg)

    ax_g.annotate(
        "",
        xy=(2.5, tr_g[0] + 0.025),
        xytext=(2.5, lp_g[0] - 0.025),
        arrowprops=dict(arrowstyle="<->", color=CRIMSON, lw=1.25, ls="--"),
        zorder=4,
    )
    ax_g.text(
        2.59,
        0.5 * (tr_g[0] + lp_g[0]),
        f"$-{under25:.0f}\\%$\nmissing tail",
        color=CRIMSON,
        fontsize=8.3,
        fontweight="bold",
        ha="left",
        va="center",
    )

    ax_g.annotate(
        "",
        xy=(4.0, tr_g[1] + 0.018),
        xytext=(4.0, g_lp_avg - 0.012),
        arrowprops=dict(arrowstyle="<->", color=SLATE, lw=1.15, ls="--"),
        zorder=4,
    )
    ax_g.text(
        3.92,
        0.5 * (tr_g[1] + g_lp_avg),
        f"$-{under40:.0f}\\%$",
        color=SLATE,
        fontsize=8.3,
        fontweight="bold",
        ha="right",
        va="center",
    )

    ax_g.set_xlim(2.15, 4.30)
    ax_g.set_ylim(0.14, 0.94)
    ax_g.set_xlabel(r"Real-space cutoff $r_c / \sigma$")
    ax_g.set_ylabel(r"Reduced surface tension $\gamma^* = \gamma\sigma^2 / \varepsilon$")
    ax_g.set_title(r"(a) Cutoff Dependence & LJPME Invariance", pad=9)
    ax_g.legend(loc="lower right", fontsize=7.5, framealpha=0.95)

    # ------------------------------------------------------------------
    # Panel (b): Running cumulative mean gamma*(t) convergence
    # ------------------------------------------------------------------
    style_axes(ax_c)
    ax_c.axhspan(0.78, 0.84, color=TEAL, alpha=0.14, zorder=1)
    ax_c.axhline(0.81, color=TEAL, linestyle="--", linewidth=1.35, zorder=2)

    cumul_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for rid in rows:
        sub = [r for r in cumul_all if r["run_id"] == rid]
        cumul_map[rid] = (
            np.array([float(r["time"]) for r in sub]),
            np.array([float(r["gamma_cumul"]) for r in sub]),
        )

    cumul_specs = [
        ("lj_ljpme_rc25", NAVY, "-", 2.0, r"LJPME $r_c=2.5$"),
        ("lj_ljpme_rc35", TEAL, "--", 1.85, r"LJPME $r_c=3.5$"),
        ("lj_trunc_rc40_none", COBALT, "-.", 1.65, r"Trunc :none $r_c=4.0$"),
        ("lj_trunc_rc25_pswitch", SLATE, (0, (3, 1, 1, 1)), 1.55, r"Pot.-switch $r_c=2.5$"),
        ("lj_trunc_rc25_none", CRIMSON, "-", 1.7, r"Trunc :none $r_c=2.5$"),
        ("lj_trunc_rc25_fswitch", AMBER, ":", 1.85, r"Force-switch $r_c=2.5$"),
    ]
    t_max = 0.0
    for rid, col, ls, lw, lbl in cumul_specs:
        t_v, g_v = cumul_map[rid]
        t_max = max(t_max, float(t_v[-1]))
        # Skip initial noisy 2% transient in cumulative plot for clean framing
        start_i = max(1, len(t_v) // 35)
        ax_c.plot(t_v[start_i:], g_v[start_i:], color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=4)

    ax_c.set_xlim(0.0, t_max)
    ax_c.set_ylim(0.14, 1.08)
    ax_c.set_xlabel(r"Production time $t / \tau_{\mathrm{LJ}}$")
    ax_c.set_ylabel(r"Cumulative mean $\bar{\gamma}^*(t)$")
    ax_c.set_title(r"(b) Cumulative Tension Convergence", pad=9)
    ax_c.legend(loc="upper center", ncol=2, fontsize=7.2, columnspacing=0.9, handlelength=1.8, framealpha=0.95)

    # ------------------------------------------------------------------
    # Panel (c): Centered slab density profiles rho*(z) + vapor zoom inset
    # ------------------------------------------------------------------
    style_axes(ax_p)
    ax_p.axhline(0.776, color=TEAL, linestyle="--", linewidth=1.2, alpha=0.85, zorder=2)

    prof_specs = [
        ("lj_ljpme_rc25", NAVY, "-", 2.0, r"LJPME $r_c=2.5$"),
        ("lj_ljpme_rc35", TEAL, "--", 1.75, r"LJPME $r_c=3.5$"),
        ("lj_trunc_rc40_none", COBALT, "-.", 1.55, r"Trunc :none $r_c=4.0$"),
        ("lj_trunc_rc25_none", CRIMSON, "-", 1.65, r"Trunc :none $r_c=2.5$"),
        ("lj_trunc_rc25_fswitch", AMBER, ":", 1.8, r"Force-switch $r_c=2.5$"),
    ]
    profiles: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for rid, col, ls, lw, lbl in prof_specs:
        pr = read_csv_rows(data_dir / f"lj_profile_{rid}.csv")
        z = np.array([float(x["z"]) for x in pr])
        rm = np.array([float(x["rho_mean"]) for x in pr])
        rs = np.array([float(x["rho_sem"]) for x in pr])
        profiles[rid] = (z, rm, rs)
        ax_p.plot(z, rm, color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=4)
        ax_p.fill_between(z, np.maximum(0.0, rm - rs), rm + rs, color=col, alpha=0.10, zorder=2)

    ax_p.text(
        -0.47 * lz,
        0.798,
        r"Lit. $\rho_l^* = 0.776$",
        ha="left",
        va="bottom",
        fontsize=8.0,
        color=TEAL,
        fontweight="bold",
    )
    ax_p.set_xlim(-0.5 * lz, 0.5 * lz)
    ax_p.set_ylim(-0.02, 0.92)
    ax_p.set_xlabel(r"Centered slab coordinate $z / \sigma$")
    ax_p.set_ylabel(r"Local number density $\rho^*(z)$")
    ax_p.set_title(r"(c) Coexistence Density Profile $\rho^*(z)$", pad=9)
    ax_p.legend(loc="lower center", fontsize=7.3, framealpha=0.95)

    # Inset zooming into the right vapor phase cleanly in upper-right open whitespace
    ax_in = ax_p.inset_axes([0.66, 0.58, 0.32, 0.34])
    ax_in.set_facecolor("white")
    ax_in.set_zorder(8)
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)
    ax_in.grid(True, linestyle=":", linewidth=0.5, color=LIGHT_GRID)
    ax_in.axhline(0.010, color=TEAL, linestyle="--", linewidth=1.0, alpha=0.85)
    z_vap_lo = 0.30 * lz
    for rid, col, ls, lw, _ in prof_specs:
        z, rm, _ = profiles[rid]
        m = z >= z_vap_lo
        ax_in.plot(z[m], rm[m], color=col, linestyle=ls, linewidth=lw * 0.85)
    ax_in.set_xlim(z_vap_lo, 0.5 * lz)
    ax_in.set_ylim(0.0, 0.048)
    ax_in.set_title(r"Vapor $\rho_v^*$", fontsize=7.7, color=NAVY, pad=2)
    ax_in.tick_params(labelsize=6.8)
    ax_in.set_xlabel(r"$z/\sigma$", fontsize=7.1, labelpad=1.0)

    fig.suptitle(
        f"Part A — Lennard-Jones Liquid–Vapor Slab ($T^*=0.85$, $N={n_atoms}$, ${lx:.0f}\\times{lx:.0f}\\times{lz:.0f}\\,\\sigma^3$): "
        "Cutoff-Independent Surface Tension via Standalone DispersionESP (LJPME)",
        fontsize=11.5,
        fontweight="bold",
        color=NAVY,
        y=1.03,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_spce_figure(data_dir: Path, out_path: Path) -> None:
    meta = read_metadata(data_dir / "metadata.csv")
    rows = {r["run_id"]: r for r in read_csv_rows(data_dir / "summary_spce.csv")}
    cumul_all = read_csv_rows(data_dir / "summary_spce_cumul.csv")

    n_mol = int(meta["spce_N_mol"])
    lx = float(meta["spce_Lx_nm"])
    lz = float(meta["spce_Lz_nm"])

    fig, (ax_g, ax_c, ax_p) = plt.subplots(1, 3, figsize=(14.8, 4.7), dpi=300)
    fig.subplots_adjust(wspace=0.28)

    # ------------------------------------------------------------------
    # Panel (a): SPC/E Surface Tension gamma (mN/m) vs cutoff & dual-mesh LJPME
    # ------------------------------------------------------------------
    style_axes(ax_g)

    # Vega & de Miguel (2007) 63.6 ± 1.5 mN/m & Isele-Holder/Wennberg 62-64 mN/m band
    ax_g.axhspan(62.1, 65.1, color=TEAL, alpha=0.16, zorder=1)
    ax_g.axhline(
        63.6,
        color=TEAL,
        linestyle="--",
        linewidth=1.5,
        zorder=2,
        label=r"Vega & de Miguel (2007): $63.6 \pm 1.5$ mN/m",
    )

    r_tr09 = rows["spce_trunc_rc09"]
    r_tr12 = rows["spce_trunc_rc12"]
    r_lp07 = rows["spce_ljpme_rc07"]
    r_lp09 = rows["spce_ljpme_rc09"]

    tr_rc = np.array([float(r_tr09["rc"]), float(r_tr12["rc"])])
    tr_g = np.array([float(r_tr09["gamma_mNm_mean"]), float(r_tr12["gamma_mNm_mean"])])
    tr_e = np.array([float(r_tr09["gamma_mNm_sem"]), float(r_tr12["gamma_mNm_sem"])])

    lp_rc = np.array([float(r_lp07["rc"]), float(r_lp09["rc"])])
    lp_g = np.array([float(r_lp07["gamma_mNm_mean"]), float(r_lp09["gamma_mNm_mean"])])
    lp_e = np.array([float(r_lp07["gamma_mNm_sem"]), float(r_lp09["gamma_mNm_sem"])])

    ax_g.plot(tr_rc, tr_g, color=CRIMSON, linestyle=":", linewidth=1.7, alpha=0.88, zorder=3)
    ax_g.errorbar(
        tr_rc,
        tr_g,
        yerr=tr_e,
        fmt="o",
        color=CRIMSON,
        markeredgecolor="white",
        markeredgewidth=0.9,
        markersize=7.8,
        capsize=3.6,
        elinewidth=1.4,
        zorder=5,
        label=r"Truncated LJ + C$^2$-ESP",
    )

    ax_g.plot(lp_rc, lp_g, color=NAVY, linestyle="-", linewidth=1.9, alpha=0.92, zorder=4)
    ax_g.errorbar(
        lp_rc,
        lp_g,
        yerr=lp_e,
        fmt="*",
        color=NAVY,
        markeredgecolor="white",
        markeredgewidth=0.6,
        markersize=11.8,
        capsize=3.6,
        elinewidth=1.45,
        zorder=6,
        label=r"Dual-mesh C$^2$-ESP + DispersionESP",
    )

    # Annotate systematic underestimation at rc = 0.90 nm
    g_lp_avg = 0.5 * (lp_g[0] + lp_g[1])
    under09 = 100.0 * (1.0 - tr_g[0] / g_lp_avg)
    ax_g.annotate(
        "",
        xy=(0.90, tr_g[0] + 1.1),
        xytext=(0.90, lp_g[1] - 1.1),
        arrowprops=dict(arrowstyle="<->", color=CRIMSON, lw=1.3, ls="--"),
        zorder=4,
    )
    ax_g.text(
        0.925,
        0.5 * (tr_g[0] + lp_g[1]),
        f"$-{under09:.1f}\\%$\n($-{g_lp_avg - tr_g[0]:.1f}$ mN/m)",
        color=CRIMSON,
        fontsize=8.3,
        fontweight="bold",
        ha="left",
        va="center",
    )

    # Highlight cutoff independence cleanly in upper open whitespace above the band
    ax_g.annotate(
        rf"Cutoff-independent ($\Delta = {abs(lp_g[0]-lp_g[1]):.2f}$ mN/m)",
        xy=(0.80, 0.5 * (lp_g[0] + lp_g[1]) + 0.5),
        xytext=(0.93, 68.8),
        color=NAVY,
        fontsize=8.0,
        fontweight="bold",
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.1, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
    )

    ax_g.set_xlim(0.62, 1.28)
    ax_g.set_ylim(43.0, 72.5)
    ax_g.set_xlabel(r"Real-space cutoff $r_c$ (nm)")
    ax_g.set_ylabel(r"Surface tension $\gamma$ (mN$\cdot$m$^{-1}$)")
    ax_g.set_title(r"(a) SPC/E Surface Tension vs. Cutoff", pad=9)
    ax_g.legend(loc="lower right", fontsize=7.5, framealpha=0.95)

    # ------------------------------------------------------------------
    # Panel (b): Cumulative running mean gamma(t) convergence
    # ------------------------------------------------------------------
    style_axes(ax_c)
    ax_c.axhspan(62.1, 65.1, color=TEAL, alpha=0.14, zorder=1)
    ax_c.axhline(63.6, color=TEAL, linestyle="--", linewidth=1.35, zorder=2)

    cumul_specs = [
        ("spce_ljpme_rc07", NAVY, "-", 2.0, r"Dual-mesh LJPME $r_c=0.70$ nm"),
        ("spce_ljpme_rc09", TEAL, "--", 1.9, r"Dual-mesh LJPME $r_c=0.90$ nm"),
        ("spce_trunc_rc12", COBALT, "-.", 1.75, r"Truncated LJ $r_c=1.20$ nm"),
        ("spce_trunc_rc09", CRIMSON, "-", 1.75, r"Truncated LJ $r_c=0.90$ nm"),
    ]
    t_max = 0.0
    for rid, col, ls, lw, lbl in cumul_specs:
        sub = [r for r in cumul_all if r["run_id"] == rid]
        t_v = np.array([float(r["time_ps"]) for r in sub])
        g_v = np.array([float(r["gamma_cumul_mNm"]) for r in sub])
        t_max = max(t_max, float(t_v[-1]))
        start_i = max(1, len(t_v) // 25)
        ax_c.plot(t_v[start_i:], g_v[start_i:], color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=4)

    ax_c.set_xlim(0.0, t_max)
    ax_c.set_ylim(43.0, 72.0)
    ax_c.set_xlabel(r"Production time $t$ (ps)")
    ax_c.set_ylabel(r"Cumulative mean $\bar{\gamma}(t)$ (mN$\cdot$m$^{-1}$)")
    ax_c.set_title(r"(b) Statistical Convergence ($\Delta t = 2$ fs)", pad=9)
    ax_c.legend(loc="lower right", fontsize=7.6, framealpha=0.95)

    # ------------------------------------------------------------------
    # Panel (c): Centered water mass density profile rho(z) (kg/m^3)
    # ------------------------------------------------------------------
    style_axes(ax_p)
    ax_p.axhspan(994.0, 998.0, color=TEAL, alpha=0.12, zorder=1)
    ax_p.axhline(996.5, color=TEAL, linestyle="--", linewidth=1.25, alpha=0.85, zorder=2)

    spce_profiles: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for rid, col, ls, lw, lbl in cumul_specs:
        pr = read_csv_rows(data_dir / f"spce_profile_{rid}.csv")
        z = np.array([float(x["z_nm"]) for x in pr])
        rm = np.array([float(x["rho_kgm3_mean"]) for x in pr])
        rs = np.array([float(x["rho_kgm3_sem"]) for x in pr])
        spce_profiles[rid] = (z, rm)
        ax_p.plot(z, rm, color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=4)
        ax_p.fill_between(z, np.maximum(0.0, rm - rs), rm + rs, color=col, alpha=0.10, zorder=2)

    z0_lp = float(r_lp09["z0_nm"])
    d_lp = float(r_lp09["d_width_nm"])
    rho_lp = float(r_lp09["rho_l_kgm3"])

    ax_p.text(
        -0.47 * lz,
        1030.0,
        r"Exp. $\mathrm{H_2O}$ (300 K): $996.5$ kg/m$^3$"
        + "\n"
        + rf"SPC/E lit.: $994$–$998$ (LJPME: ${rho_lp:.1f}$)",
        ha="left",
        va="bottom",
        fontsize=7.3,
        color=TEAL,
        fontweight="bold",
    )
    ax_p.annotate(
        rf"$z_0 = \pm {z0_lp:.2f}$ nm" + "\n" + rf"$d = {d_lp:.2f}$ nm",
        xy=(-z0_lp, 500.0),
        xytext=(-z0_lp - 1.65, 560.0),
        color=NAVY,
        fontsize=7.8,
        fontweight="bold",
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
    )

    # Clean inset comparing block-averaged core liquid densities (kg/m^3) across the 4 runs
    ax_in_w = ax_p.inset_axes([0.66, 0.56, 0.32, 0.36])
    ax_in_w.set_facecolor("white")
    ax_in_w.set_zorder(8)
    ax_in_w.spines["top"].set_visible(False)
    ax_in_w.spines["right"].set_visible(False)
    ax_in_w.grid(True, axis="y", linestyle=":", linewidth=0.5, color=LIGHT_GRID)
    ax_in_w.axhspan(994.0, 998.0, color=TEAL, alpha=0.14, zorder=1)
    ax_in_w.axhline(996.5, color=TEAL, linestyle="--", linewidth=1.1, alpha=0.9, zorder=2)

    core_specs = [
        ("spce_trunc_rc09", CRIMSON, "o", "0.9\ntr"),
        ("spce_trunc_rc12", COBALT, "o", "1.2\ntr"),
        ("spce_ljpme_rc07", NAVY, "*", "0.7\nLP"),
        ("spce_ljpme_rc09", TEAL, "*", "0.9\nLP"),
    ]
    for xi, (rid, col, mk, _) in enumerate(core_specs):
        rm_c = float(rows[rid]["rho_l_kgm3"])
        rs_c = float(rows[rid]["rho_l_sem"])
        ax_in_w.errorbar(
            [xi],
            [rm_c],
            yerr=[rs_c],
            fmt=mk,
            color=col,
            markersize=7.8 if mk == "*" else 5.4,
            capsize=2.5,
            elinewidth=1.1,
            zorder=5,
        )
    ax_in_w.set_xlim(-0.5, 3.5)
    ax_in_w.set_ylim(980.0, 1002.0)
    ax_in_w.set_xticks([0, 1, 2, 3])
    ax_in_w.set_xticklabels([s[3] for s in core_specs], fontsize=6.4)
    ax_in_w.set_title(r"Core $\rho_l$ (kg/m$^3$)", fontsize=7.4, color=NAVY, pad=2)
    ax_in_w.tick_params(axis="y", labelsize=6.6)

    ax_p.set_xlim(-0.5 * lz, 0.5 * lz)
    ax_p.set_ylim(-25.0, 1185.0)
    ax_p.set_xlabel(r"Centered slab coordinate $z$ (nm)")
    ax_p.set_ylabel(r"Mass density $\rho(z)$ (kg$\cdot$m$^{-3}$)")
    ax_p.set_title(r"(c) Water Slab Density Profile $\rho(z)$", pad=9)
    ax_p.legend(loc="lower center", fontsize=7.3, framealpha=0.95)

    fig.suptitle(
        f"Part B — SPC/E Rigid Water Slab ($T=300$ K, {n_mol} H$_2$O, ${lx:.1f}\\times{lx:.1f}\\times{lz:.1f}$ nm$^3$, SETTLE): "
        r"Fused Dual-Mesh $(q, \sqrt{c_6})$ C$^2$-ESP + DispersionESP",
        fontsize=11.4,
        fontweight="bold",
        color=NAVY,
        y=1.03,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent.parent
    out_env = os.environ.get("TUTORIAL_OUT", "").strip()
    default_data = Path(out_env) if out_env else (script_dir / "out")

    parser = argparse.ArgumentParser(description="Generate Tutorial T06 publication figures.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=default_data,
        help="Directory containing run.jl and analyze.jl CSVs",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "docs" / "src" / "assets" / "tutorials",
        help="Output directory for PNG assets",
    )
    args = parser.parse_args()

    configure_style()
    plot_lj_figure(args.data_dir, args.out_dir / "t06_lj_slab_ljpme.png")
    plot_spce_figure(args.data_dir, args.out_dir / "t06_spce_water_ljpme.png")


if __name__ == "__main__":
    main()
