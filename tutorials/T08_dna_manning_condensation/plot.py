#!/usr/bin/env python3
"""Generate publication-grade 300-DPI figures for Tutorial T08.

Reads summary CSVs produced by `tutorials/T08_dna_manning_condensation/analyze.jl`
and `run.jl`, and writes:
  - docs/src/assets/tutorials/t08_manning_condensation.png
  - docs/src/assets/tutorials/t08_correlations_and_background.png

Usage:
  python3 tutorials/T08_dna_manning_condensation/plot.py
  python3 tutorials/T08_dna_manning_condensation/plot.py --data-dir /path/to/out
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Cohesive palette shared across the ParticleDynamics v1.0.0 tutorial curriculum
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
            "axes.titlesize": 11.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.6,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.4,
            "legend.frameon": True,
            "legend.framealpha": 0.94,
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


def read_metadata(path: Path) -> dict[str, str]:
    return {r["key"]: r["value"] for r in read_csv_rows(path)}


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, color=LIGHT_GRID, zorder=0)
    ax.tick_params(direction="out", length=4, width=0.8, colors="#1E293B")


def load_case_curves(curve_rows: list[dict[str, str]], cid: str) -> dict[str, np.ndarray]:
    sub = [r for r in curve_rows if r["case_id"] == cid]
    return {
        "r_mid": np.array([float(r["r_mid"]) for r in sub]),
        "r_hi": np.array([float(r["r_hi"]) for r in sub]),
        "ln_r": np.array([float(r["ln_r_r0"]) for r in sub]),
        "P_md": np.array([float(r["P_md"]) for r in sub]),
        "P_sem": np.array([float(r["P_sem"]) for r in sub]),
        "P_pb": np.array([float(r["P_pb"]) for r in sub]),
        "dP": np.array([float(r["dP_corr"]) for r in sub]),
        "P_ideal": np.array([float(r["P_ideal"]) for r in sub]),
        "n_md": np.array([float(r["n_md"]) for r in sub]),
        "n_sem": np.array([float(r["n_sem"]) for r in sub]),
        "n_pb": np.array([float(r["n_pb"]) for r in sub]),
    }


def plot_manning_condensation(data_dir: Path, out_path: Path) -> None:
    meta = read_metadata(data_dir / "metadata.csv")
    curve_rows = read_csv_rows(data_dir / "summary_curves.csv")
    metric_rows = read_csv_rows(data_dir / "summary_metrics.csv")
    met = {r["case_id"]: r for r in metric_rows}

    r0 = float(meta["r0"])
    R_cell = float(meta["R_cell"])
    R_inscr = float(meta["R_inscr"])
    ln_max = math.log(R_inscr / r0)

    c_mono = load_case_curves(curve_rows, "mono_bdna")
    c_diva = load_case_curves(curve_rows, "diva_bdna")
    c_sub = load_case_curves(curve_rows, "subcrit_weak")

    fig, (ax_p, ax_dp) = plt.subplots(1, 2, figsize=(13.8, 5.05), dpi=300)
    fig.subplots_adjust(wspace=0.25)

    # ------------------------------------------------------------------
    # Panel (a): Integrated Counterion Fraction P(r) vs ln(r/r0)
    # ------------------------------------------------------------------
    style_axes(ax_p)

    # Plot for r >= 0.90*r0 up to R_inscr so WCA contact onset & full PB domain are crisp
    m_plot = c_mono["r_hi"] >= 0.85 * r0
    m_pb = c_mono["r_hi"] >= r0

    # Uniform ideal gas reference
    ax_p.plot(
        c_mono["ln_r"][m_pb],
        c_mono["P_ideal"][m_pb],
        color=SLATE,
        linestyle=":",
        linewidth=1.35,
        label=r"Uniform gas $(r^2 - r_0^2)/(R^2 - r_0^2)$",
        zorder=2,
    )

    # Sub-critical control (xi = 0.5)
    ax_p.plot(
        c_sub["ln_r"][m_pb],
        c_sub["P_pb"][m_pb],
        color=TEAL,
        linestyle="--",
        linewidth=1.45,
        alpha=0.85,
        zorder=3,
    )
    ax_p.plot(
        c_sub["ln_r"][m_plot],
        c_sub["P_md"][m_plot],
        color=TEAL,
        linewidth=2.1,
        label=rf"Sub-critical ($\xi=0.5$, MD vs PB: RMSE={float(met['subcrit_weak']['rmse_mean']):.3f})",
        zorder=4,
    )
    ax_p.fill_between(
        c_sub["ln_r"][m_plot],
        c_sub["P_md"][m_plot] - 2 * c_sub["P_sem"][m_plot],
        c_sub["P_md"][m_plot] + 2 * c_sub["P_sem"][m_plot],
        color=TEAL,
        alpha=0.16,
        zorder=3,
    )

    # Monovalent primitive rod (z=+1, xi=4.2)
    ax_p.plot(
        c_mono["ln_r"][m_pb],
        c_mono["P_pb"][m_pb],
        color=NAVY,
        linestyle="--",
        linewidth=1.55,
        alpha=0.88,
        zorder=3,
    )
    ax_p.plot(
        c_mono["ln_r"][m_plot],
        c_mono["P_md"][m_plot],
        color=NAVY,
        linewidth=2.2,
        label=rf"Monovalent $z=+1$ ($\xi=4.2$, RMSE={float(met['mono_bdna']['rmse_mean']):.3f})",
        zorder=5,
    )
    ax_p.fill_between(
        c_mono["ln_r"][m_plot],
        c_mono["P_md"][m_plot] - 2 * c_mono["P_sem"][m_plot],
        c_mono["P_md"][m_plot] + 2 * c_mono["P_sem"][m_plot],
        color=NAVY,
        alpha=0.16,
        zorder=4,
    )

    # Divalent primitive rod (z=+2, z*xi=8.4)
    ax_p.plot(
        c_diva["ln_r"][m_pb],
        c_diva["P_pb"][m_pb],
        color=CRIMSON,
        linestyle="--",
        linewidth=1.55,
        alpha=0.85,
        zorder=3,
    )
    ax_p.plot(
        c_diva["ln_r"][m_plot],
        c_diva["P_md"][m_plot],
        color=CRIMSON,
        linewidth=2.2,
        label=rf"Divalent $z=+2$ ($z\xi=8.4, \Xi={float(met['diva_bdna']['Xi_coupling']):.0f}$, MD > PB)",
        zorder=5,
    )
    ax_p.fill_between(
        c_diva["ln_r"][m_plot],
        c_diva["P_md"][m_plot] - 2 * c_diva["P_sem"][m_plot],
        c_diva["P_md"][m_plot] + 2 * c_diva["P_sem"][m_plot],
        color=CRIMSON,
        alpha=0.16,
        zorder=4,
    )

    # Highlight divalent over-condensation area between MD and PB near rod
    m_over = (c_diva["r_hi"] >= r0) & (c_diva["r_hi"] <= 4.0) & (c_diva["P_md"] > c_diva["P_pb"])
    ax_p.fill_between(
        c_diva["ln_r"][m_over],
        c_diva["P_pb"][m_over],
        c_diva["P_md"][m_over],
        color=CRIMSON,
        alpha=0.11,
        zorder=2,
    )

    # Mark Deserno-Holm-May inflection points (R_M, f_Manning) for both z=1 and z=2
    for cid, color, dy_txt in [
        ("mono_bdna", NAVY, -0.095),
        ("diva_bdna", CRIMSON, 0.040),
    ]:
        rm = float(met[cid]["R_M"])
        fm = float(met[cid]["f_manning"])
        p_md_rm = float(met[cid]["P_RM_mean"])
        x_rm = math.log(rm / r0)
        ax_p.scatter(
            [x_rm],
            [fm],
            marker="D",
            s=52,
            facecolor="white",
            edgecolor=color,
            linewidth=1.8,
            zorder=7,
        )
        ax_p.scatter(
            [x_rm],
            [p_md_rm],
            marker="o",
            s=36,
            facecolor=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=8,
        )
        ax_p.vlines(x_rm, 0.0, max(fm, p_md_rm), color=color, linestyle=":", linewidth=0.95, alpha=0.55)

    rm_m = float(met["mono_bdna"]["R_M"])
    fm_m = float(met["mono_bdna"]["f_manning"])
    pm_m = float(met["mono_bdna"]["P_RM_mean"])
    rm_d = float(met["diva_bdna"]["R_M"])
    fm_d = float(met["diva_bdna"]["f_manning"])
    pm_d = float(met["diva_bdna"]["P_RM_mean"])

    ax_p.annotate(
        rf"$R_M={rm_m:.2f}\,\sigma$: $P_{{\mathrm{{MD}}}}={pm_m:.3f}$" + "\n" + rf"(Manning $1-1/\xi={fm_m:.3f}$)",
        xy=(math.log(rm_m / r0), pm_m),
        xytext=(math.log(rm_m / r0) - 0.16, 0.56),
        fontsize=7.9,
        color=NAVY,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.75),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0),
        zorder=9,
    )
    ax_p.annotate(
        rf"$z=+2$ at $R_M={rm_d:.2f}\,\sigma$: $P_{{\mathrm{{MD}}}}={pm_d:.3f}$ (PB: {fm_d:.3f})",
        xy=(math.log(rm_d / r0), pm_d),
        xytext=(0.10, 0.99),
        fontsize=7.9,
        color=CRIMSON,
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.23", facecolor="#FEF2F2", edgecolor="#FECACA", lw=0.75),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0, connectionstyle="arc3,rad=-0.10"),
        zorder=9,
    )

    # Subtle key noting solid=MD, dashed=exact analytical PB
    ax_p.plot([], [], color=SLATE, linestyle="-", lw=1.8, label="Solid: MD (±2 SEM) · Dashed: Exact PB")
    ax_p.set_xlabel(r"Logarithmic radial coordinate $\ln(r / r_0)$")
    ax_p.set_ylabel(r"Integrated counterion charge fraction $P(r)$")
    ax_p.set_title("(a) Manning Condensation & Exact PB Cell Model", pad=30)
    ax_p.set_xlim(-0.08, ln_max + 0.04)
    ax_p.set_ylim(-0.02, 1.05)
    ax_p.legend(loc="center left", bbox_to_anchor=(0.08, 0.28), fontsize=7.15)

    # Secondary top x-axis showing physical radius r / sigma
    ax_top = ax_p.twiny()
    ax_top.set_xlim(ax_p.get_xlim())
    r_ticks = [1.0, 2.0, 3.0, 5.0, 8.0, 14.0]
    ax_top.set_xticks([math.log(rt / r0) for rt in r_ticks])
    ax_top.set_xticklabels([f"{rt:g}" for rt in r_ticks], fontsize=8.4, color=SLATE)
    ax_top.set_xlabel(r"Radial distance $r / \sigma$", fontsize=8.8, color=SLATE, labelpad=3)
    ax_top.spines["right"].set_visible(False)
    ax_top.spines["top"].set_color("#94A3B8")
    ax_top.tick_params(colors=SLATE, length=3, width=0.7)

    # ------------------------------------------------------------------
    # Panel (b): Correlation-Driven Excess dP(r) = P_MD(r) - P_PB(r)
    # ------------------------------------------------------------------
    style_axes(ax_dp)
    ax_dp.axhline(0.0, color=SLATE, linestyle="--", linewidth=1.2, zorder=2, label="Mean-field PB baseline ($\\Delta P = 0$)")
    ax_dp.axvspan(1.2, 3.0, color="#FEE2E2", alpha=0.45, zorder=1, label=r"Near-rod correlation zone (1.2–3.0 $\sigma$)")

    m_r = (c_mono["r_hi"] >= r0 + 0.05) & (c_mono["r_hi"] <= R_inscr)
    for cid, cdata, color, lbl in [
        ("diva_bdna", c_diva, CRIMSON, rf"Divalent $z=+2$ ($\Xi={float(met['diva_bdna']['Xi_coupling']):.0f}$, $\langle\Delta P\rangle={float(met['diva_bdna']['dP_near_mean']):+.3f}$)"),
        ("mono_bdna", c_mono, NAVY, rf"Monovalent $z=+1$ ($\Xi={float(met['mono_bdna']['Xi_coupling']):.1f}$, $\langle\Delta P\rangle={float(met['mono_bdna']['dP_near_mean']):+.3f}$)"),
        ("subcrit_weak", c_sub, TEAL, rf"Sub-critical $\xi=0.5$ ($\langle\Delta P\rangle={float(met['subcrit_weak']['dP_near_mean']):+.3f}$)"),
    ]:
        r_arr = cdata["r_hi"][m_r]
        dp_arr = cdata["dP"][m_r]
        se_arr = cdata["P_sem"][m_r]
        ax_dp.plot(r_arr, dp_arr, color=color, linewidth=2.15, label=lbl, zorder=4)
        ax_dp.fill_between(r_arr, dp_arr - 2 * se_arr, dp_arr + 2 * se_arr, color=color, alpha=0.17, zorder=3)

    # Annotate peak divalent over-condensation beyond PB
    pk_r = float(met["diva_bdna"]["dP_peak_r"])
    pk_v = float(met["diva_bdna"]["dP_peak_mean"])
    pk_s = float(met["diva_bdna"]["dP_peak_sem"])
    ax_dp.scatter([pk_r], [pk_v], color=CRIMSON, edgecolor="white", s=48, zorder=6)
    ax_dp.annotate(
        f"Correlation over-condensation\n"
        + rf"peak $\Delta P = +{pk_v:.3f} \pm {pk_s:.3f}$ at $r = {pk_r:.2f}\,\sigma$",
        xy=(pk_r, pk_v),
        xytext=(pk_r + 2.3, pk_v * 0.88),
        fontsize=8.2,
        color=CRIMSON,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FEF2F2", edgecolor="#FECACA", lw=0.8),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.1),
        zorder=7,
    )

    y_hi = max(0.22, pk_v * 1.25)
    y_lo = min(-0.065, float(np.min(c_mono["dP"][m_r])) - 0.025)
    ax_dp.set_xlabel(r"Radial distance from charged rod axis $r / \sigma$")
    ax_dp.set_ylabel(r"Deviation from point-ion PB $\Delta P(r) = P_{\mathrm{MD}}(r) - P_{\mathrm{PB}}(r)$")
    ax_dp.set_title(r"(b) Beyond Point-Ion PB: Divalent Excess & Steric Depletion", pad=30)
    ax_dp.set_xlim(1.0, R_inscr)
    ax_dp.set_ylim(y_lo, y_hi)
    ax_dp.legend(loc="upper right", fontsize=7.8)

    fig.suptitle(
        f"Primitive Cylindrical Polyelectrolyte Model ($\\xi = 4.2$, $R = {R_cell:.2f}\\,\\sigma$, $r_0 = {r0:.1f}\\,\\sigma$, C²-ESP + CompactFFT)",
        fontsize=11.6,
        fontweight="bold",
        color=NAVY,
        y=1.10,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_correlations_and_background(data_dir: Path, out_path: Path) -> None:
    meta = read_metadata(data_dir / "metadata.csv")
    curve_rows = read_csv_rows(data_dir / "summary_curves.csv")
    metric_rows = read_csv_rows(data_dir / "summary_metrics.csv")
    met = {r["case_id"]: r for r in metric_rows}

    gz_mono_rows = read_csv_rows(data_dir / "axial_corr_mono_bdna.csv")
    gz_diva_rows = read_csv_rows(data_dir / "axial_corr_diva_bdna.csv")

    r0 = float(meta["r0"])
    R_inscr = float(meta["R_inscr"])
    r_cond_cut = float(meta["r_cond_cut"])

    c_mono = load_case_curves(curve_rows, "mono_bdna")
    c_diva = load_case_curves(curve_rows, "diva_bdna")
    c_sub = load_case_curves(curve_rows, "subcrit_weak")
    c_bg = load_case_curves(curve_rows, "bg_partial")

    fig, (ax_n, ax_bg) = plt.subplots(1, 2, figsize=(13.8, 4.95), dpi=300)
    fig.subplots_adjust(wspace=0.25)

    # ------------------------------------------------------------------
    # Panel (a): Cylindrical Density Profile n(r) + Axial g_z(dz) Inset
    # ------------------------------------------------------------------
    style_axes(ax_n)
    m_n = (c_mono["r_mid"] >= 0.85) & (c_mono["r_mid"] <= 10.5) & np.isfinite(c_mono["n_md"])
    m_npb = (c_mono["r_mid"] >= r0) & (c_mono["r_mid"] <= 10.5)

    for cdata, color, lbl in [
        (c_mono, NAVY, r"Monovalent $z=+1$ ($\xi=4.2$)"),
        (c_diva, CRIMSON, r"Divalent $z=+2$ ($z\xi=8.4$)"),
        (c_sub, TEAL, r"Sub-critical ($\xi=0.5$)"),
    ]:
        r_m = cdata["r_mid"][m_n]
        n_m = cdata["n_md"][m_n]
        n_s = cdata["n_sem"][m_n]
        pos_mask = n_m > 0.0
        ax_n.plot(r_m[pos_mask], n_m[pos_mask], color=color, linewidth=2.05, label=lbl, zorder=4)
        lo_band = np.maximum(1e-6, n_m[pos_mask] - 2 * n_s[pos_mask])
        hi_band = n_m[pos_mask] + 2 * n_s[pos_mask]
        ax_n.fill_between(r_m[pos_mask], lo_band, hi_band, color=color, alpha=0.16, zorder=3)

        r_p = cdata["r_mid"][m_npb]
        n_p = cdata["n_pb"][m_npb]
        ax_n.plot(r_p, n_p, color=color, linestyle="--", linewidth=1.35, alpha=0.80, zorder=3)

    ax_n.plot([], [], color=SLATE, linestyle="--", lw=1.4, label="Dashed: Exact analytical $n_{\\mathrm{PB}}(r)$")
    ax_n.set_yscale("log")
    ax_n.set_xlim(0.85, 10.5)
    ax_n.set_ylim(2e-5, 3.5)
    ax_n.set_xlabel(r"Radial distance $r / \sigma$")
    ax_n.set_ylabel(r"Counterion number density $n(r)$ ($\sigma^{-3}$)")
    ax_n.set_title(r"(a) Radial Counterion Density $n(r)$ & Condensed Ordering", pad=10)
    ax_n.legend(loc="lower left", fontsize=7.8)

    # Inset: 1D axial pair correlation g_z(dz) of condensed ions (r <= r_cond_cut),
    # placed strictly in upper-right whitespace well above all density curves
    ax_in = ax_n.inset_axes([0.44, 0.56, 0.53, 0.40])
    ax_in.set_facecolor("#F8FAFC")
    dz_m = np.array([float(r["dz_mid"]) for r in gz_mono_rows])
    gz_m = np.array([float(r["gz_mean"]) for r in gz_mono_rows])
    gs_m = np.array([float(r["gz_sem"]) for r in gz_mono_rows])
    dz_d = np.array([float(r["dz_mid"]) for r in gz_diva_rows])
    gz_d = np.array([float(r["gz_mean"]) for r in gz_diva_rows])
    gs_d = np.array([float(r["gz_sem"]) for r in gz_diva_rows])

    ax_in.axhline(1.0, color=SLATE, linestyle=":", linewidth=0.9)
    ax_in.plot(dz_m, gz_m, color=NAVY, linewidth=1.6, label=r"$z=+1$")
    ax_in.fill_between(dz_m, gz_m - 2 * gs_m, gz_m + 2 * gs_m, color=NAVY, alpha=0.16)
    ax_in.plot(dz_d, gz_d, color=CRIMSON, linewidth=1.75, label=r"$z=+2$")
    ax_in.fill_between(dz_d, gz_d - 2 * gs_d, gz_d + 2 * gs_d, color=CRIMSON, alpha=0.18)

    # Highlight divalent correlation hole near dz -> 0
    ax_in.annotate(
        "Divalent\ncorr. hole",
        xy=(0.45, float(gz_d[2]) if len(gz_d) > 2 else 0.71),
        xytext=(1.75, 0.71),
        fontsize=7.2,
        color=CRIMSON,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.9),
    )
    ax_in.set_xlim(0.0, 4.5)
    ax_in.set_ylim(0.60, 1.12)
    ax_in.set_xlabel(r"Axial separation $|\Delta z| / \sigma$", fontsize=7.6, labelpad=1)
    ax_in.set_ylabel(r"$g_z(\Delta z)$", fontsize=7.8, labelpad=2)
    ax_in.set_title(rf"Condensed Axial $g_z(\Delta z)$ ($r \leq {r_cond_cut:.2f}\,\sigma$)",
                    fontsize=7.9, fontweight="bold", color=NAVY, pad=3)
    ax_in.tick_params(labelsize=7.3)
    ax_in.legend(loc="lower right", fontsize=7.2, frameon=True)
    for sp in ("top", "right"):
        ax_in.spines[sp].set_visible(False)

    # ------------------------------------------------------------------
    # Panel (b): net_charge=:background Jellium vs Electroneutral Cell
    # ------------------------------------------------------------------
    style_axes(ax_bg)
    m_b = (c_mono["r_hi"] >= 0.85 * r0) & (c_mono["r_hi"] <= R_inscr)
    r_b = c_mono["r_hi"][m_b]

    n_mono = int(met["mono_bdna"]["n_ion"])
    n_bg = int(met["bg_partial"]["n_ion"])
    q_bg = int(round(float(met["bg_partial"]["Q_net"])))

    # Electroneutral monovalent cell (Q_net = 0)
    ax_bg.plot(
        r_b,
        c_mono["P_md"][m_b],
        color=NAVY,
        linewidth=2.15,
        label=rf"Electroneutral (net_charge=:error, $N_{{\mathrm{{ion}}}}={n_mono}$, $Q_{{\mathrm{{net}}}}=0$)",
        zorder=4,
    )
    ax_bg.fill_between(
        r_b,
        c_mono["P_md"][m_b] - 2 * c_mono["P_sem"][m_b],
        c_mono["P_md"][m_b] + 2 * c_mono["P_sem"][m_b],
        color=NAVY,
        alpha=0.15,
        zorder=3,
    )

    # Partial neutralization in uniform jellium (Q_net < 0)
    # 1. Rod-charge neutralization by explicit ions (saturates at 0.50)
    ax_bg.plot(
        r_b,
        c_bg["P_md"][m_b],
        color=COBALT,
        linewidth=2.15,
        linestyle="-",
        label=rf"Partial cell (:background, $N_{{\mathrm{{ion}}}}={n_bg}$, $Q_{{\mathrm{{net}}}}={q_bg}\,e$): rod $P_{{\mathrm{{rod}}}}(r)$",
        zorder=5,
    )
    ax_bg.fill_between(
        r_b,
        c_bg["P_md"][m_b] - 2 * c_bg["P_sem"][m_b],
        c_bg["P_md"][m_b] + 2 * c_bg["P_sem"][m_b],
        color=COBALT,
        alpha=0.16,
        zorder=3,
    )
    ax_bg.axhline(0.50, color=COBALT, linestyle=":", linewidth=1.2, alpha=0.75, zorder=2)

    # 2. Fraction of available explicit counterions condensed (2 * P_rod)
    p_avail = 2.0 * c_bg["P_md"][m_b]
    s_avail = 2.0 * c_bg["P_sem"][m_b]
    ax_bg.plot(
        r_b,
        p_avail,
        color=AMBER,
        linewidth=2.15,
        linestyle="--",
        label=r"Partial cell (:background): fraction of available ions $N(<r)/N_{\mathrm{ion}}$",
        zorder=5,
    )
    ax_bg.fill_between(
        r_b,
        p_avail - 2 * s_avail,
        np.minimum(1.02, p_avail + 2 * s_avail),
        color=AMBER,
        alpha=0.16,
        zorder=3,
    )

    rm_m = float(met["mono_bdna"]["R_M"])
    p_av_rm = float(met["bg_partial"]["P_avail_RM_mean"])
    p_av_se = float(met["bg_partial"]["P_avail_RM_sem"])
    u_bg = float(met["bg_partial"]["u_bg_solver"])
    u_bg_ex = float(met["bg_partial"]["u_bg_exact"])
    t_bg = float(met["bg_partial"]["T_mean"])

    ax_bg.axvline(rm_m, color=SLATE, linestyle=":", linewidth=1.0, alpha=0.6)
    ax_bg.scatter([rm_m], [p_av_rm], color=AMBER, edgecolor="white", s=46, zorder=7)
    ax_bg.annotate(
        rf"{100*p_av_rm:.1f}% $\pm$ {100*p_av_se:.1f}% of explicit ions"
        + " condensed at $R_M$ ($\\xi_{\\mathrm{rem}} = 2.1 > 1$)",
        xy=(rm_m, p_av_rm),
        xytext=(5.8, 1.075),
        fontsize=7.8,
        color="#B45309",
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFBEB", edgecolor="#FDE68A", lw=0.8),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.0),
        zorder=8,
    )

    # Clean API & analytical background energy callout box in lower-right whitespace
    info_txt = (
        "ESP(..., net_charge=:background) Audit\n"
        f"• :error guard rejected Q_net = {q_bg} e\n"
        f"• U_bg (solver) = {u_bg:.4f} (exact: {u_bg_ex:.4f})\n"
        f"• T*_ion = {t_bg:.3f}, NaN forces = 0"
    )
    ax_bg.text(
        0.97,
        0.04,
        info_txt,
        transform=ax_bg.transAxes,
        fontsize=7.5,
        color=NAVY,
        ha="right",
        va="bottom",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.85),
        zorder=8,
    )

    ax_bg.set_xlabel(r"Radial distance from charged rod axis $r / \sigma$")
    ax_bg.set_ylabel(r"Cumulative counterion fraction")
    ax_bg.set_title("(b) Uniform Jellium (net_charge=:background) vs. Neutral Cell", pad=10)
    ax_bg.set_xlim(0.85, R_inscr)
    ax_bg.set_ylim(-0.02, 1.15)
    ax_bg.legend(loc="center right", bbox_to_anchor=(0.98, 0.31), fontsize=7.3)

    fig.suptitle(
        "Microscopic Counterion Structure, Axial Correlations & Uniform Neutralizing Background API",
        fontsize=11.6,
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

    parser = argparse.ArgumentParser(description="Generate T08 publication figures.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=script_dir / "out",
        help="Directory containing analyze.jl summary CSVs (default: tutorials/T08_dna_manning_condensation/out)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "docs" / "src" / "assets" / "tutorials",
        help="Output directory for PNG assets",
    )
    args = parser.parse_args()

    configure_style()
    fig1 = args.out_dir / "t08_manning_condensation.png"
    fig2 = args.out_dir / "t08_correlations_and_background.png"

    plot_manning_condensation(args.data_dir, fig1)
    plot_correlations_and_background(args.data_dir, fig2)
    print(f"Wrote {fig1}")
    print(f"Wrote {fig2}")


if __name__ == "__main__":
    main()
