#!/usr/bin/env python3
"""Generate publication-grade 300-DPI figures for Tutorial T10 (2D Melting & Hexatic Phase).

Reads summary & snapshot CSVs produced by `tutorials/T10_2d_melting_hexatic/analyze.jl`
and writes:
  - docs/src/assets/tutorials/t10_eos_order_correlations.png
  - docs/src/assets/tutorials/t10_spatial_phase_maps.png

Usage:
  python3 tutorials/T10_2d_melting_hexatic/plot.py
  python3 tutorials/T10_2d_melting_hexatic/plot.py --data-dir /path/to/out
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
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
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.6,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "legend.fontsize": 8.2,
            "legend.frameon": True,
            "legend.framealpha": 0.95,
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
    ax.grid(True, linestyle="--", linewidth=0.55, color=LIGHT_GRID, zorder=0)
    ax.tick_params(direction="out", length=4, width=0.8, colors="#1E293B")


def shade_phase_bands(ax: plt.Axes, coex_lo: float, coex_hi: float, hex_hi: float) -> None:
    ax.axvspan(coex_lo, coex_hi, color="#FEF3C7", alpha=0.68, zorder=0)
    ax.axvspan(coex_hi, hex_hi, color="#CCFBF1", alpha=0.70, zorder=0)
    ax.axvline(coex_lo, color=AMBER, linestyle=":", linewidth=0.9, alpha=0.85, zorder=1)
    ax.axvline(coex_hi, color=TEAL, linestyle=":", linewidth=0.9, alpha=0.85, zorder=1)
    ax.axvline(hex_hi, color=NAVY, linestyle=":", linewidth=0.9, alpha=0.75, zorder=1)


def plot_eos_order_correlations(data_dir: Path, out_path: Path) -> None:
    eos_rows = read_csv_rows(data_dir / "summary_eos.csv")
    corr_rows = read_csv_rows(data_dir / "summary_correlations.csv")
    env_rows = read_csv_rows(data_dir / "summary_gG_envelope.csv")
    cc_rows = read_csv_rows(data_dir / "summary_crosschecks.csv")

    rho = np.array([float(r["rho"]) for r in eos_rows])
    P = np.array([float(r["P_mean"]) for r in eos_rows])
    P_sem = np.array([float(r["P_sem"]) for r in eos_rows])
    Psi6 = np.array([float(r["Psi6_mean"]) for r in eos_rows])
    Psi6_sem = np.array([float(r["Psi6_sem"]) for r in eos_rows])
    f_def = np.array([float(r["f_def_mean"]) for r in eos_rows])
    f_def_sem = np.array([float(r["f_def_sem"]) for r in eos_rows])
    coll = np.array([float(r["coll_per_N"]) for r in eos_rows])
    coll_sem = np.array([float(r["coll_sem"]) for r in eos_rows])
    n_part = int(eos_rows[0]["N"])

    # Phase window boundaries (2D WCA at T*=1.0, Khali et al. 2021 + measured EOS/g6/gG)
    coex_lo, coex_hi, hex_hi = 0.895, 0.914, 0.921

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.6), dpi=300)
    fig.subplots_adjust(hspace=0.31, wspace=0.29)
    ax_eos, ax_ord = axes[0]
    ax_g6, ax_gG = axes[1]

    # ------------------------------------------------------------------
    # Panel (a): 2D Equation of State P*(rho*) + Mayer-Wood Loop Inset
    # ------------------------------------------------------------------
    style_axes(ax_eos)
    shade_phase_bands(ax_eos, coex_lo, coex_hi, hex_hi)

    ax_eos.errorbar(
        rho,
        P,
        yerr=2.0 * P_sem,
        fmt="-o",
        color=NAVY,
        markerfacecolor=NAVY,
        markeredgecolor="white",
        markeredgewidth=0.75,
        markersize=6.0,
        linewidth=1.8,
        capsize=2.5,
        elinewidth=1.1,
        label=f"2D WCA GPU (BAOABFast, $N={n_part}$)",
        zorder=4,
    )

    for r in cc_rows:
        r_cc = float(r["rho"])
        p_cc = float(r["P_mean"])
        pe_cc = float(r["P_sem"])
        if r["thermostat"] == "csvr":
            ax_eos.errorbar(
                r_cc,
                p_cc,
                yerr=2.0 * pe_cc,
                fmt="D",
                color=COBALT,
                markerfacecolor="white",
                markeredgecolor=COBALT,
                markeredgewidth=1.7,
                markersize=6.6,
                capsize=2.5,
                zorder=5,
                label="CSVR Float64 (hex_random_2d)",
            )
        elif r["init_mode"] == "liquid_quench":
            ax_eos.errorbar(
                r_cc,
                p_cc,
                yerr=2.0 * pe_cc,
                fmt="*",
                color=CRIMSON,
                markeredgecolor="white",
                markeredgewidth=0.5,
                markersize=10.5,
                capsize=2.5,
                zorder=6,
                label="Liquid-quench hysteresis check",
            )

    ax_eos.set_ylim(5.6, 13.45)
    ax_eos.set_xlim(rho.min() - 0.008, rho.max() + 0.008)
    ax_eos.text(0.840, 10.65, "Liquid", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=SLATE)
    ax_eos.text(0.9045, 12.88, "Coex.", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#B45309")
    ax_eos.text(0.941, 12.88, "Solid", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=NAVY)
    ax_eos.annotate(
        "Hex.",
        xy=(0.9175, 12.60),
        xytext=(0.9255, 12.15),
        ha="left",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color=TEAL,
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9),
    )

    ax_eos.set_xlabel(r"2D Reduced Density $\rho^* = N\sigma^2 / A$")
    ax_eos.set_ylabel(r"2D Reduced Pressure $P^* = P\sigma^2 / \varepsilon$")
    ax_eos.set_title(r"(a) 2D Equation of State $P^*(\rho^*)$ & Coexistence Plateau", pad=8)
    ax_eos.legend(loc="upper left", fontsize=7.9)

    # Clean inset positioned in open lower-right area with zero overlap against main curve
    ax_ins = inset_axes(
        ax_eos,
        width="100%",
        height="100%",
        bbox_to_anchor=(0.51, 0.06, 0.46, 0.36),
        bbox_transform=ax_eos.transAxes,
        borderpad=0.0,
    )
    ax_ins.set_facecolor("white")
    ax_ins.patch.set_alpha(0.98)
    ax_ins.set_zorder(10)
    style_axes(ax_ins)
    shade_phase_bands(ax_ins, coex_lo, coex_hi, hex_hi)
    win = (rho >= 0.890) & (rho <= 0.926)
    ax_ins.errorbar(
        rho[win],
        P[win],
        yerr=2.0 * P_sem[win],
        fmt="-o",
        color=NAVY,
        markerfacecolor=NAVY,
        markeredgecolor="white",
        markeredgewidth=0.55,
        markersize=4.5,
        linewidth=1.45,
        capsize=2.0,
        elinewidth=0.95,
        zorder=4,
    )
    coex_m = (rho >= coex_lo) & (rho <= coex_hi)
    if np.any(coex_m):
        p_coex = float(np.mean(P[coex_m]))
        ax_ins.axhline(p_coex, color=AMBER, linestyle="--", linewidth=1.15, zorder=2)
    for r in cc_rows:
        if r["init_mode"] == "liquid_quench":
            ax_ins.errorbar(
                float(r["rho"]),
                float(r["P_mean"]),
                yerr=2.0 * float(r["P_sem"]),
                fmt="*",
                color=CRIMSON,
                markersize=8.2,
                zorder=6,
            )
    ax_ins.set_xlim(0.889, 0.927)
    ax_ins.set_ylim(9.90, 10.28)
    ax_ins.set_xticks([0.89, 0.90, 0.91, 0.92])
    ax_ins.set_yticks([9.9, 10.0, 10.1, 10.2])
    ax_ins.set_title("Coexistence Region Zoom", fontsize=8.3, fontweight="bold", color=NAVY, pad=3)
    ax_ins.tick_params(labelsize=7.5)

    # ------------------------------------------------------------------
    # Panel (b): Global |Psi_6|, Defect Fraction f_def, & Collision Rate
    # ------------------------------------------------------------------
    style_axes(ax_ord)
    shade_phase_bands(ax_ord, coex_lo, coex_hi, hex_hi)

    l1 = ax_ord.errorbar(
        rho,
        Psi6,
        yerr=2.0 * Psi6_sem,
        fmt="-o",
        color=COBALT,
        markeredgecolor="white",
        markeredgewidth=0.7,
        markersize=6.0,
        linewidth=1.9,
        capsize=2.5,
        label=r"Global bond order $|\Psi_6|$",
        zorder=4,
    )
    l2 = ax_ord.errorbar(
        rho,
        f_def,
        yerr=2.0 * f_def_sem,
        fmt="-s",
        color=CRIMSON,
        markeredgecolor="white",
        markeredgewidth=0.7,
        markersize=5.4,
        linewidth=1.7,
        capsize=2.5,
        label=r"Voronoi defects $f_{\mathrm{def}}$ ($z \neq 6$)",
        zorder=4,
    )

    ax_ord.set_xlabel(r"2D Reduced Density $\rho^* = N\sigma^2 / A$")
    ax_ord.set_ylabel(r"Order Parameter $|\Psi_6|$ / Defect Fraction $f_{\mathrm{def}}$", color=NAVY)
    ax_ord.set_ylim(-0.02, 1.00)
    ax_ord.set_xlim(rho.min() - 0.008, rho.max() + 0.008)

    ax_coll = ax_ord.twinx()
    ax_coll.spines["top"].set_visible(False)
    ax_coll.spines["right"].set_color(TEAL)
    ax_coll.tick_params(axis="y", colors=TEAL, labelsize=9.1)
    l3 = ax_coll.errorbar(
        rho,
        coll,
        yerr=2.0 * coll_sem,
        fmt="--^",
        color=TEAL,
        markerfacecolor="white",
        markeredgecolor=TEAL,
        markeredgewidth=1.4,
        markersize=5.5,
        linewidth=1.5,
        capsize=2.2,
        label=r"WCA collision rate $\Gamma_{\mathrm{coll}} / (N\tau)$",
        zorder=3,
    )
    ax_coll.set_ylabel(r"Collision Rate $\Gamma_{\mathrm{coll}} / (N\tau)$", color=TEAL)
    ax_coll.set_ylim(4.25, 6.65)

    ax_ord.text(0.842, 0.915, "Liquid", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=SLATE)
    ax_ord.text(0.9035, 0.915, "Coex.", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#B45309")
    ax_ord.text(0.941, 0.915, "Solid", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=NAVY)
    ax_ord.annotate(
        "Hex.",
        xy=(0.9175, 0.89),
        xytext=(0.9225, 0.955),
        ha="left",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color=TEAL,
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.85),
    )

    handles = [l1, l2, l3]
    labels = [h.get_label() for h in handles]
    ax_ord.legend(handles, labels, loc="center left", bbox_to_anchor=(0.01, 0.62), fontsize=7.9)
    ax_ord.set_title(r"(b) Bond Order $|\Psi_6|$, Disclinations $f_{\mathrm{def}}$, & Collisions", pad=8)

    # ------------------------------------------------------------------
    # Panel (c): Orientational Correlation Function g_6(r) (Log-Log)
    # ------------------------------------------------------------------
    style_axes(ax_g6)

    by_rid_corr: dict[str, list[dict[str, str]]] = {}
    for row in corr_rows:
        by_rid_corr.setdefault(row["run_id"], []).append(row)
    by_rid_env: dict[str, list[dict[str, str]]] = {}
    for row in env_rows:
        by_rid_env.setdefault(row["run_id"], []).append(row)

    target_curves = [
        (0.850, CRIMSON, "-",  "Liquid"),
        (0.880, AMBER,   "-.", "Dense liquid"),
        (0.903, COBALT,  "--", "Coexistence"),
        (0.916, TEAL,    "-",  "Hexatic"),
        (0.935, NAVY,    "-",  "Solid"),
    ]
    used_rids: list[tuple[str, float, str, str, str]] = []
    seen = set()
    for target_r, color, ls, name in target_curves:
        k = int(np.argmin(np.abs(rho - target_r)))
        rid = eos_rows[k]["run_id"]
        if rid in seen:
            continue
        seen.add(rid)
        used_rids.append((rid, float(eos_rows[k]["rho"]), color, ls, name))

    for rid, r_val, color, ls, name in used_rids:
        sub = by_rid_corr[rid]
        rv = np.array([float(x["r"]) for x in sub])
        g6 = np.array([float(x["g6_r"]) for x in sub])
        mask = (rv >= 1.0) & (g6 > 4e-4)
        erow = next(r for r in eos_rows if r["run_id"] == rid)
        eta6 = float(erow["eta6"])
        eta6_sem = float(erow["eta6_sem"]) if "eta6_sem" in erow and erow["eta6_sem"] != "NaN" else float("nan")
        xi6 = float(erow["xi6"])
        if name == "Liquid":
            lbl = rf"{name} ($\rho^*={r_val:.3f},\ \xi_6={xi6:.1f}\sigma$)"
            lw = 1.9
        elif name == "Coexistence":
            eta_txt = rf"{eta6:.2f}\pm{eta6_sem:.2f}" if np.isfinite(eta6_sem) and eta6_sem > 0 else rf"{eta6:.2f}"
            lbl = rf"{name} ($\rho^*={r_val:.3f},\ \eta_6={eta_txt}$)"
            lw = 2.0
        elif name == "Hexatic":
            eta_txt = rf"{eta6:.3f}\pm{eta6_sem:.3f}" if np.isfinite(eta6_sem) and eta6_sem > 0 else rf"{eta6:.3f}"
            lbl = rf"{name} ($\rho^*={r_val:.3f},\ \eta_6={eta_txt}$)"
            lw = 2.4
        elif name == "Solid":
            eta_txt = rf"{eta6:.3f}\pm{eta6_sem:.3f}" if np.isfinite(eta6_sem) and eta6_sem > 0 else rf"{eta6:.3f}"
            lbl = rf"{name} ($\rho^*={r_val:.3f},\ \eta_6={eta_txt}$)"
            lw = 2.3
        else:
            lbl = rf"{name} ($\rho^*={r_val:.3f},\ \xi_6={xi6:.1f}\sigma$)"
            lw = 1.9
        ax_g6.plot(rv[mask], g6[mask], color=color, linestyle=ls, linewidth=lw, label=lbl, zorder=4)

    r_ref = np.linspace(2.2, 24.0, 100)
    ax_g6.plot(
        r_ref,
        0.58 * (r_ref / 2.2) ** (-0.25),
        color="#334155",
        linestyle=":",
        linewidth=1.8,
        label=r"KTHNY bound $\propto r^{-1/4}$ ($\eta_6 = 1/4$)",
        zorder=3,
    )

    ax_g6.set_xscale("log")
    ax_g6.set_yscale("log")
    ax_g6.set_xlim(1.0, 27.0)
    ax_g6.set_ylim(1.5e-3, 1.25)
    ax_g6.set_xlabel(r"Pair Separation $r / \sigma$")
    ax_g6.set_ylabel(r"Orientational Correlation $g_6(r)$")
    ax_g6.set_title(r"(c) Bond-Orientational Correlation $g_6(r)$ (Log–Log)", pad=8)
    ax_g6.legend(loc="lower left", fontsize=7.6)

    # ------------------------------------------------------------------
    # Panel (d): Bragg Positional Envelope g_G(r) (Log-Log) + g(r) Inset
    # ------------------------------------------------------------------
    style_axes(ax_gG)
    for rid, r_val, color, ls, name in used_rids:
        sub = by_rid_env[rid]
        rv = np.array([float(x["r"]) for x in sub])
        gp = np.array([float(x["gG_peak"]) for x in sub])
        mask = (rv >= 1.5) & (gp > 8e-3)
        erow = next(r for r in eos_rows if r["run_id"] == rid)
        etaG = float(erow["etaG"])
        etaG_sem = float(erow["etaG_sem"]) if "etaG_sem" in erow and erow["etaG_sem"] != "NaN" else float("nan")
        if name in ("Hexatic", "Solid"):
            eG_txt = rf"{etaG:.2f}\pm{etaG_sem:.2f}" if np.isfinite(etaG_sem) and etaG_sem > 0 else rf"{etaG:.2f}"
            lbl = rf"{name} ($\rho^*={r_val:.3f},\ \eta_G={eG_txt}$)"
            lw = 2.3
        else:
            lbl = rf"{name} ($\rho^*={r_val:.3f}$)"
            lw = 1.8
        ax_gG.plot(rv[mask], gp[mask], color=color, linestyle=ls, linewidth=lw, marker="o", markersize=3.1, label=lbl, zorder=4)

    ax_gG.plot(
        r_ref,
        0.82 * (r_ref / 2.2) ** (-1.0 / 3.0),
        color="#334155",
        linestyle=":",
        linewidth=1.8,
        label=r"KTHNY bound $\propto r^{-1/3}$ ($\eta_G = 1/3$)",
        zorder=3,
    )

    ax_gG.set_xscale("log")
    ax_gG.set_yscale("log")
    ax_gG.set_xlim(1.4, 24.0)
    # Generous top headroom [1.0, 9.5] keeps the g(r) inset & its x-label completely clear of ALL curves
    ax_gG.set_ylim(2.2e-2, 9.5)
    ax_gG.set_yticks([0.05, 0.1, 0.2, 0.5, 1.0])
    ax_gG.get_yaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax_gG.set_xlabel(r"Pair Separation $r / \sigma$")
    ax_gG.set_ylabel(r"Positional Bragg Envelope $g_{\mathbf{G}}(r)$")
    ax_gG.set_title(r"(d) Positional Order $g_{\mathbf{G}}(r)$ & Pair Structure $g(r)$", pad=8)
    ax_gG.legend(loc="lower left", fontsize=7.5)

    # Compact inset in clean upper-right whitespace (y > 1.1) -> zero curve overlap!
    ax_gr = inset_axes(
        ax_gG,
        width="100%",
        height="100%",
        bbox_to_anchor=(0.48, 0.69, 0.49, 0.29),
        bbox_transform=ax_gG.transAxes,
        borderpad=0.0,
    )
    ax_gr.set_facecolor("white")
    style_axes(ax_gr)
    rid_liq = used_rids[0][0]
    rid_sol = used_rids[-1][0]
    for rid_i, c_i, lbl_i in ((rid_liq, CRIMSON, "Liquid"), (rid_sol, NAVY, "Solid")):
        sub = by_rid_corr[rid_i]
        rv = np.array([float(x["r"]) for x in sub])
        gr = np.array([float(x["g_r"]) for x in sub])
        m = rv <= 4.6
        ax_gr.plot(rv[m], gr[m], color=c_i, linewidth=1.35, label=lbl_i)
    ax_gr.axhline(1.0, color=SLATE, linestyle=":", linewidth=0.7)
    ax_gr.set_xlim(0.8, 4.6)
    ax_gr.set_ylim(0.0, 4.3)
    ax_gr.set_xlabel(r"$r/\sigma$", fontsize=7.6, labelpad=1)
    ax_gr.set_ylabel(r"$g(r)$", fontsize=7.6, labelpad=1)
    ax_gr.tick_params(labelsize=7.0)
    ax_gr.legend(loc="upper right", fontsize=6.9, handlelength=1.4, frameon=True)

    fig.suptitle(
        f"Finite-Size 2D Melting Signatures (2D WCA Disks, T* = 1.0, N = {n_part}): EOS, Order Parameters & Correlations",
        fontsize=12.1,
        fontweight="bold",
        color=NAVY,
        y=0.992,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_spatial_phase_maps(data_dir: Path, out_path: Path) -> None:
    eos_rows = read_csv_rows(data_dir / "summary_eos.csv")
    rhos = np.array([float(r["rho"]) for r in eos_rows])

    panels = [
        ("snapshot_liquid.csv",  0.880, "(a) Isotropic Liquid"),
        ("snapshot_coex.csv",    0.903, "(b) Liquid–Hexatic Coexistence"),
        ("snapshot_hexatic.csv", 0.916, "(c) Hexatic Phase"),
        ("snapshot_solid.csv",   0.935, "(d) 2D Triangular Solid"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(15.4, 4.45), dpi=300)
    fig.subplots_adjust(wspace=0.14, bottom=0.22, top=0.84)

    cmap = plt.get_cmap("twilight_shifted")
    norm = Normalize(vmin=-np.pi, vmax=np.pi)

    for ax, (fname, target_r, title_base) in zip(axes, panels):
        fpath = data_dir / fname
        rows = read_csv_rows(fpath)
        x = np.array([float(r["x"]) for r in rows])
        y = np.array([float(r["y"]) for r in rows])
        phi = np.array([float(r["arg_psi6"]) for r in rows])
        coord = np.array([int(r["coord"]) for r in rows])

        k = int(np.argmin(np.abs(rhos - target_r)))
        erow = eos_rows[k]
        r_actual = float(erow["rho"])
        Lx = float(erow["Lx"])
        Ly = float(erow["Ly"])
        psi6_m = float(erow["Psi6_mean"])
        fdef_m = float(erow["f_def_mean"])
        n_part = len(x)

        msize = 5.4 if n_part >= 2000 else 20.0
        is_def = coord != 6

        ax.scatter(
            x[~is_def],
            y[~is_def],
            c=phi[~is_def],
            cmap=cmap,
            norm=norm,
            s=msize,
            edgecolors="none",
            rasterized=True,
            zorder=2,
        )
        ax.scatter(
            x[is_def],
            y[is_def],
            c=phi[is_def],
            cmap=cmap,
            norm=norm,
            s=msize * 1.15,
            edgecolors="#0F172A" if r_actual >= 0.900 else "none",
            linewidths=0.38 if r_actual >= 0.900 else 0.0,
            rasterized=True,
            zorder=3,
        )

        ax.set_xlim(-0.5 * Lx, 0.5 * Lx)
        ax.set_ylim(-0.5 * Ly, 0.5 * Ly)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")
            sp.set_linewidth(0.95)
        ax.set_facecolor("#F1F5F9")

        ax.set_title(
            f"{title_base}\n"
            rf"$\rho^*={r_actual:.3f},\ |\Psi_6|={psi6_m:.2f},\ f_{{\mathrm{{def}}}}={100.0*fdef_m:.1f}\%$",
            fontsize=9.6,
            fontweight="bold",
            color=NAVY,
            pad=6,
        )

    cax = fig.add_axes([0.24, 0.085, 0.52, 0.042])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_ticks([-np.pi, -0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi])
    cbar.set_ticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$ (crystal axis)", r"$+\pi/2$", r"$+\pi$"])
    cbar.set_label(
        r"Local 6-Fold Bond-Orientational Phase Angle $\arg\psi_6(\mathbf{r}_j)$ (rad)  —  dark rims mark Voronoi $z \neq 6$ defects",
        fontsize=9.4,
        color=NAVY,
        labelpad=5,
    )
    cbar.ax.tick_params(labelsize=8.8)

    n_tot = int(eos_rows[0]["N"])
    fig.suptitle(
        f"Real-Space 6-Fold Bond-Orientational Phase Maps Across 2D Melting (N = {n_tot} WCA Disks, T* = 1.0)",
        fontsize=12.0,
        fontweight="bold",
        color=NAVY,
        y=0.975,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent.parent

    parser = argparse.ArgumentParser(description="Generate Tutorial T10 publication figures.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=script_dir / "out",
        help="Directory containing analyze.jl summary & snapshot CSVs",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "docs" / "src" / "assets" / "tutorials",
        help="Output directory for 300-DPI PNG figures",
    )
    args = parser.parse_args()

    configure_style()
    fig1 = args.out_dir / "t10_eos_order_correlations.png"
    fig2 = args.out_dir / "t10_spatial_phase_maps.png"

    plot_eos_order_correlations(args.data_dir, fig1)
    plot_spatial_phase_maps(args.data_dir, fig2)
    print(f"Wrote {fig1}")
    print(f"Wrote {fig2}")


if __name__ == "__main__":
    main()
