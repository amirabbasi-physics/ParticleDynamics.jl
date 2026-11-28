#!/usr/bin/env python3
"""Generate publication-grade 300-DPI figures for Tutorial T11:
Active Matter & Nonequilibrium Phase Separation — AOUPs & Two-Temperature Mixtures.

Reads summary, block, histogram, and snapshot CSVs produced by `run.jl` and `analyze.jl`
in `tutorials/T11_active_matter_twot/out/` (or `--data-dir` / `$TUTORIAL_OUT`) and writes:
  - docs/src/assets/tutorials/t11_aoup_mips_fodor.png
  - docs/src/assets/tutorials/t11_twot_demixing_weber.png

Usage:
  python3 tutorials/T11_active_matter_twot/plot.py
  python3 tutorials/T11_active_matter_twot/plot.py --data-dir /path/to/out
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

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
            "font.size": 9.8,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "axes.labelcolor": NAVY,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "xtick.color": "#1E293B",
            "ytick.color": "#1E293B",
            "legend.fontsize": 8.0,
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


# ==============================================================================
# Figure 1: Part A — AOUP Free Calibration, Persistence-Driven MIPS & Fodor EPR
# ==============================================================================


def plot_aoup_figure(data_dir: Path, out_path: Path) -> None:
    meta = read_metadata(data_dir / "metadata.csv")
    msd_rows = read_csv_rows(data_dir / "aoup_msd_calibration.csv")
    tau_rows = read_csv_rows(data_dir / "aoup_tau_summary.csv")
    hist_rows = read_csv_rows(data_dir / "aoup_phi_hist.csv")
    snap_hom = read_csv_rows(data_dir / "aoup_snapshot_homog.csv")
    snap_mips = read_csv_rows(data_dir / "aoup_snapshot_mips.csv")

    n_aoup = int(meta["aoup_N"])
    phi_aoup = float(meta["aoup_phi"])
    L_aoup = float(meta["aoup_L"])
    Da_aoup = float(meta["aoup_Da"])

    fig = plt.figure(figsize=(13.6, 9.6), dpi=300)
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.33, wspace=0.28)

    # ------------------------------------------------------------------
    # Panel (a): Free-Particle AOUP MSD Analytical Calibration
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(outer[0, 0])
    style_axes(ax_a)

    msd_specs = [
        ("single_mode", NAVY, "o", r"1-mode AOUP ($D_a=2, \tau=0.5$)"),
        ("two_mode_spectrum", TEAL, "s", r"2-mode OUSpectrum ($\tau_1=0.2, \tau_2=1.5$)"),
        ("thermal_aoup", AMBER, "^", r"Thermal + AOUP ($D_{\mathrm{th}}=1, D_a=2, \tau=1$)"),
    ]
    for mkey, col, mk, lbl in msd_specs:
        sub = [r for r in msd_rows if r["model"] == mkey]
        t_v = np.array([float(r["t"]) for r in sub])
        m_sim = np.array([float(r["msd_sim"]) for r in sub])
        m_ex = np.array([float(r["msd_exact"]) for r in sub])
        ax_a.plot(t_v, m_ex, color=col, linestyle="-", linewidth=1.8, alpha=0.88, zorder=3)
        ax_a.scatter(
            t_v,
            m_sim,
            s=28,
            marker=mk,
            color=col,
            edgecolors="white",
            linewidths=0.6,
            zorder=5,
            label=lbl,
        )

    # Ballistic (~t^2) and diffusive (~t^1) reference guide lines
    t_bal = np.array([0.03, 0.14])
    ax_a.plot(t_bal, 2.2 * (t_bal**2), color=SLATE, linestyle=":", linewidth=1.2, zorder=2)
    ax_a.text(0.068, 0.0065, r"$\propto t^2$ (ballistic)", color=SLATE, fontsize=8.0, rotation=32)

    t_dif = np.array([1.2, 4.5])
    ax_a.plot(t_dif, 16.5 * t_dif, color=SLATE, linestyle="--", linewidth=1.2, zorder=2)
    ax_a.text(1.75, 42.0, r"$\propto t^1$ (diffusive)", color=SLATE, fontsize=8.0, rotation=16)

    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(0.02, 6.0)
    ax_a.set_ylim(2e-3, 120.0)
    ax_a.set_xlabel(r"Lag time $t$")
    ax_a.set_ylabel(r"Mean-squared displacement $\langle \Delta r^2(t) \rangle$")
    ax_a.set_title(r"(a) Free-Particle AOUP & OUSpectrum Calibration", pad=8)
    ax_a.legend(loc="lower right", fontsize=7.6)
    ax_a.text(
        0.04,
        0.92,
        "Solid lines: analytical MSD\nMarkers: GPU EulerHeun()",
        transform=ax_a.transAxes,
        fontsize=7.6,
        color=NAVY,
        va="top",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7),
    )

    # ------------------------------------------------------------------
    # Panel (b): Persistence-Driven MIPS — Local Density Distributions P(phi_loc)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(outer[0, 1])
    style_axes(ax_b)

    taus_all = np.array([float(r["tau"]) for r in tau_rows])
    bc_all = np.array([float(r["bc_mean"]) for r in tau_rows])
    bc_sem = np.array([float(r["bc_sem"]) for r in tau_rows])

    tag_to_row = {r["gsd_tag"]: r for r in tau_rows if r["gsd_tag"]}
    reg_specs = [
        ("homog", COBALT, "--", 1.8, r"Homogeneous"),
        ("mid", AMBER, "-.", 1.8, r"Near onset"),
        ("mips", CRIMSON, "-", 2.2, r"Deep MIPS"),
    ]
    ymax_smooth = 0.0
    for reg, col, ls, lw, short_lbl in reg_specs:
        sub = [r for r in hist_rows if r["regime"] == reg]
        if not sub:
            continue
        x = np.array([float(r["phi_center"]) for r in sub])
        y_raw = np.array([float(r["pdf"]) for r in sub])
        # Suppress discrete integer-count Moire beating (delta_phi = 1/(4 R^2) = 0.0204 vs bin 0.025)
        # via norm-preserving 3-point [0.25, 0.50, 0.25] binomial kernel
        y = np.convolve(np.pad(y_raw, 1, mode="edge"), [0.25, 0.50, 0.25], mode="valid")
        ymax_smooth = max(ymax_smooth, float(np.max(y)))
        rinfo = tag_to_row[reg]
        tau_v = float(rinfo["tau"])
        pe_v = float(rinfo["Pe"])
        bc_v = float(rinfo["bc_mean"])
        lbl = rf"{short_lbl} ($\tau={tau_v:g}$, $\mathrm{{Pe}}={pe_v:.1f}$, $\mathrm{{BC}}={bc_v:.2f}$)"
        ax_b.plot(x, y, color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=4)
        ax_b.fill_between(x, 0.0, y, color=col, alpha=0.12 if reg == "mips" else 0.07, zorder=2)

    ax_b.set_xlim(0.05, 1.02)
    ymax_b = max(ymax_smooth * 1.42, 7.5)
    ax_b.set_ylim(0.0, ymax_b)
    ax_b.axvline(phi_aoup, color=SLATE, linestyle=":", linewidth=1.2, zorder=2)
    ax_b.text(
        phi_aoup + 0.015,
        ymax_b * 0.72,
        rf"$\bar{{\phi}}={phi_aoup:.2f}$",
        color=SLATE,
        fontsize=8.2,
        fontweight="bold",
        ha="left",
        va="center",
    )

    ax_b.set_xlabel(r"Local packing fraction $\phi_{\mathrm{loc}}$ ($R = 3.5\,\sigma$)")
    ax_b.set_ylabel(r"Probability density $P(\phi_{\mathrm{loc}})$")
    ax_b.set_title(r"(b) Persistence-Driven MIPS Coexistence $P(\phi_{\mathrm{loc}})$", pad=8)
    ax_b.legend(loc="upper left", fontsize=7.4)

    # Inset: Sarle bimodality coefficient BC(tau) crossing 5/9 = 0.556
    ax_bin = ax_b.inset_axes([0.08, 0.36, 0.35, 0.34])
    ax_bin.set_facecolor("white")
    ax_bin.patch.set_alpha(1.0)
    ax_bin.set_zorder(10)
    ax_bin.spines["top"].set_visible(False)
    ax_bin.spines["right"].set_visible(False)
    ax_bin.grid(True, linestyle=":", linewidth=0.5, color=LIGHT_GRID)
    ax_bin.axhline(5.0 / 9.0, color=CRIMSON, linestyle="--", linewidth=1.0, zorder=2)
    ax_bin.errorbar(
        taus_all,
        bc_all,
        yerr=bc_sem,
        fmt="o-",
        color=NAVY,
        markersize=3.4,
        linewidth=1.2,
        capsize=2.0,
        zorder=4,
    )
    ax_bin.set_xscale("log")
    ax_bin.set_ylim(0.25, 0.85)
    ax_bin.set_xlabel(r"$\tau$", fontsize=7.3, labelpad=1.0)
    ax_bin.set_ylabel(r"$\mathrm{BC}$", fontsize=7.3, labelpad=1.5)
    ax_bin.set_title(r"Bimodality ($\mathrm{BC} > 5/9$)", fontsize=7.2, color=NAVY, pad=2)
    ax_bin.tick_params(labelsize=6.6)

    # ------------------------------------------------------------------
    # Panel (c): Real-Space 2D Snapshots Colored by Local Packing Fraction
    # ------------------------------------------------------------------
    sub_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 0], wspace=0.08)
    ax_c1 = fig.add_subplot(sub_c[0, 0])
    ax_c2 = fig.add_subplot(sub_c[0, 1])

    cmap_phi = LinearSegmentedColormap.from_list(
        "pd_phi", ["#EFF6FF", COBALT, TEAL, AMBER, CRIMSON, NAVY]
    )
    vmin_p, vmax_p = 0.15, 0.90

    for ax_s, srows, title_s in [
        (ax_c1, snap_hom, rf"Homogeneous ($\tau={float(tag_to_row['homog']['tau']):g}$)"),
        (ax_c2, snap_mips, rf"MIPS Cluster ($\tau={float(tag_to_row['mips']['tau']):g}$)"),
    ]:
        xs = np.array([float(r["x"]) for r in srows])
        ys = np.array([float(r["y"]) for r in srows])
        ps = np.array([float(r["phi_loc"]) for r in srows])
        sc = ax_s.scatter(
            xs,
            ys,
            c=ps,
            cmap=cmap_phi,
            vmin=vmin_p,
            vmax=vmax_p,
            s=4.8 if n_aoup >= 1500 else 14.0,
            edgecolors="none",
            rasterized=True,
        )
        ax_s.set_xlim(-0.5 * L_aoup, 0.5 * L_aoup)
        ax_s.set_ylim(-0.5 * L_aoup, 0.5 * L_aoup)
        ax_s.set_aspect("equal", adjustable="box")
        ax_s.set_title(title_s, fontsize=9.6, color=NAVY, pad=5)
        ax_s.set_xlabel(r"$x / \sigma$", fontsize=9.0)
        ax_s.tick_params(labelsize=8.0)

    ax_c1.set_ylabel(r"$y / \sigma$", fontsize=9.0)
    ax_c2.set_yticklabels([])
    cbar = fig.colorbar(sc, ax=[ax_c1, ax_c2], orientation="horizontal", fraction=0.065, pad=0.16, aspect=32)
    cbar.set_label(r"Local packing fraction $\phi_{\mathrm{loc}}$", fontsize=8.8, color=NAVY)
    cbar.ax.tick_params(labelsize=8.0)

    ax_c1.text(
        0.0,
        1.14,
        r"(c) 2D Real-Space Configurations ($N=" + f"{n_aoup}" + r"$)",
        transform=ax_c1.transAxes,
        fontsize=10.5,
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="bottom",
    )

    # ------------------------------------------------------------------
    # Panel (d): Fodor et al. (2016) Entropy Production & Active Kinetic Arrest
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(outer[1, 1])
    style_axes(ax_d)

    s_mean = np.array([float(r["s_fodor_mean"]) for r in tau_rows])
    s_sem = np.array([float(r["s_fodor_sem"]) for r in tau_rows])
    ts_mean = np.array([float(r["tau_s_mean"]) for r in tau_rows])
    ts_sem = np.array([float(r["tau_s_sem"]) for r in tau_rows])
    tk_mean = np.array([float(r["tkin_mean"]) for r in tau_rows])
    tk_sem = np.array([float(r["tkin_sem"]) for r in tau_rows])

    pos_m = ts_mean > 0
    l1 = ax_d.errorbar(
        taus_all[pos_m],
        ts_mean[pos_m],
        yerr=np.minimum(ts_sem[pos_m], 0.8 * ts_mean[pos_m]),
        fmt="o-",
        color=CRIMSON,
        markeredgecolor="white",
        markeredgewidth=0.7,
        markersize=6.4,
        linewidth=1.8,
        capsize=3.0,
        zorder=5,
        label=r"Entropy per $\tau$, $\tau\,\dot{s}_{\mathrm{Fodor}}$",
    )
    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    ax_d.set_xlabel(r"Persistence time $\tau$")
    ax_d.set_ylabel(r"Entropy per $\tau$, $\tau\,\dot{s}_{\mathrm{Fodor}}$ ($k_B$)", color=CRIMSON)
    ax_d.tick_params(axis="y", colors=CRIMSON)
    ax_d.set_ylim(8e-4, max(ts_mean) * 120.0)

    # Twin axis: Active kinetic ratio T_kin / T_a -> 1 (as tau -> 0) to ~0.12 (MIPS)
    ax_d2 = ax_d.twinx()
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_color(NAVY)
    ax_d2.axhline(1.0, color=TEAL, linestyle=":", linewidth=1.1, alpha=0.80, zorder=2)
    l2 = ax_d2.errorbar(
        taus_all,
        tk_mean,
        yerr=tk_sem,
        fmt="s--",
        color=NAVY,
        markeredgecolor="white",
        markeredgewidth=0.7,
        markersize=5.8,
        linewidth=1.65,
        capsize=2.8,
        zorder=4,
        label=r"Active kinetic ratio $T_{\mathrm{kin}}^{\mathrm{act}} / T_a$",
    )
    ax_d2.set_ylabel(r"Active kinetic ratio $T_{\mathrm{kin}}^{\mathrm{act}} / T_a$", color=NAVY)
    ax_d2.tick_params(axis="y", colors=NAVY)
    ax_d2.set_ylim(0.0, 1.56)

    # Inset: non-monotonic physical EPR rate sdot_Fodor(tau)
    ax_din = ax_d2.inset_axes([0.23, 0.67, 0.44, 0.27])
    ax_din.set_facecolor("white")
    ax_din.patch.set_alpha(1.0)
    ax_din.set_zorder(12)
    ax_din.spines["top"].set_visible(False)
    ax_din.spines["right"].set_visible(False)
    ax_din.grid(True, linestyle=":", linewidth=0.5, color=LIGHT_GRID)
    ax_din.axhline(0.0, color=SLATE, linestyle=":", linewidth=0.8)
    ax_din.errorbar(
        taus_all,
        s_mean,
        yerr=s_sem,
        fmt="D-",
        color=TEAL,
        markersize=3.2,
        linewidth=1.2,
        capsize=2.0,
        zorder=4,
    )
    ax_din.set_xscale("log")
    ax_din.set_xlabel(r"$\tau$", fontsize=7.1, labelpad=0.8)
    ax_din.set_ylabel(r"$\dot{s}_{\mathrm{Fodor}}$", fontsize=7.1, labelpad=1.2)
    ax_din.set_title(r"Non-monotonic rate $\dot{s}_{\mathrm{Fodor}}(\tau)$", fontsize=6.9, color=NAVY, pad=2)
    ax_din.tick_params(labelsize=6.4)

    handles = [l1, l2]
    labels = [h.get_label() for h in handles]
    ax_d2.legend(handles, labels, loc="lower center", fontsize=7.5, framealpha=0.96)
    ax_d.set_title(r"(d) Fodor et al. (2016) Irreversibility & Kinetic Arrest", pad=8)

    fig.suptitle(
        f"Part A — 2D Active Ornstein–Uhlenbeck Particles ($N={n_aoup}$, $\\phi={phi_aoup:.2f}$, $D_a={Da_aoup:g}$, EulerHeun): "
        "Persistence-Driven MIPS & Fodor et al. (2016) Entropy Production",
        fontsize=11.4,
        fontweight="bold",
        color=NAVY,
        y=0.985,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Wrote {out_path}")


# ==============================================================================
# Figure 2: Part B — Two-Temperature Binary 2D WCA Mixture (Weber, Weber & Frey 2016)
# ==============================================================================


def plot_twot_figure(data_dir: Path, out_path: Path) -> None:
    meta = read_metadata(data_dir / "metadata.csv")
    sum_rows = read_csv_rows(data_dir / "twot_summary.csv")
    blk_rows = read_csv_rows(data_dir / "twot_blocks.csv")
    stg_rows = {r["metric"]: r for r in read_csv_rows(data_dir / "twot_stage_comparison.csv")}
    snap_eq = read_csv_rows(data_dir / "twot_snapshot_eq.csv")
    snap_dm = read_csv_rows(data_dir / "twot_snapshot_demix.csv")

    n_twot = int(meta["twot_N"])
    phi_twot = float(meta["twot_phi"])
    L_twot = float(meta["twot_L"])
    T_C = float(meta["twot_TC"])
    gamma_twot = float(meta["twot_gamma"])
    t_ckpt = float(meta["twot_stage1_time"])
    pot_lbl = meta.get("twot_potential", "WCA")

    ratios = np.array([float(r["ratio"]) for r in sum_rows])
    ratio_hi = float(meta.get("twot_ratio_hi", f"{float(np.max(ratios)):g}"))

    fig = plt.figure(figsize=(13.6, 9.6), dpi=300)
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.28)

    # ------------------------------------------------------------------
    # Panel (a): 2D Real-Space Snapshots (Equilibrium Fluid vs Weber-Frey Demixed)
    # ------------------------------------------------------------------
    sub_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 0], wspace=0.08)
    ax_a1 = fig.add_subplot(sub_a[0, 0])
    ax_a2 = fig.add_subplot(sub_a[0, 1])

    for ax_s, srows, title_s in [
        (ax_a1, snap_eq, r"Equilibrium Fluid ($T_H / T_C = 1$)"),
        (ax_a2, snap_dm, rf"Demixed ($T_H / T_C = {ratio_hi:g}$)"),
    ]:
        xs = np.array([float(r["x"]) for r in srows])
        ys = np.array([float(r["y"]) for r in srows])
        tids = np.array([int(r["typeid"]) for r in srows])
        cold_m = tids == 1
        hot_m = tids == 2
        sz = 5.2 if n_twot >= 1500 else 15.0
        # Plot hot fluid first, then cold dense domains on top for clear contrast
        ax_s.scatter(
            xs[hot_m],
            ys[hot_m],
            s=sz,
            color=CRIMSON,
            alpha=0.68,
            edgecolors="none",
            rasterized=True,
            label=r"Hot ($T_H$)",
        )
        ax_s.scatter(
            xs[cold_m],
            ys[cold_m],
            s=sz,
            color=COBALT,
            alpha=0.92,
            edgecolors="none",
            rasterized=True,
            label=r"Cold ($T_C$)",
        )
        ax_s.set_xlim(-0.5 * L_twot, 0.5 * L_twot)
        ax_s.set_ylim(-0.5 * L_twot, 0.5 * L_twot)
        ax_s.set_aspect("equal", adjustable="box")
        ax_s.set_title(title_s, fontsize=9.6, color=NAVY, pad=5)
        ax_s.set_xlabel(r"$x / \sigma$", fontsize=9.0)
        ax_s.tick_params(labelsize=8.0)

    ax_a1.set_ylabel(r"$y / \sigma$", fontsize=9.0)
    ax_a2.set_yticklabels([])
    ax_a2.legend(loc="lower right", markerscale=2.2, fontsize=7.6, framealpha=0.92)
    ax_a1.text(
        0.0,
        1.12,
        r"(a) Weber, Weber & Frey (2016) Repulsive WCA Demixing",
        transform=ax_a1.transAxes,
        fontsize=10.5,
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="bottom",
    )

    # ------------------------------------------------------------------
    # Panel (b): Demixing Order, Local Density Contrast & Hexatic Ordering vs T_H/T_C
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(outer[0, 1])
    style_axes(ax_b)

    fl_m = np.array([float(r["f_like_mean"]) for r in sum_rows])
    fl_e = np.array([float(r["f_like_sem"]) for r in sum_rows])
    fc_m = np.array([float(r["f_like_C_mean"]) for r in sum_rows])
    fc_e = np.array([float(r["f_like_C_sem"]) for r in sum_rows])
    pC_m = np.array([float(r["phi_loc_C_mean"]) for r in sum_rows])
    pC_e = np.array([float(r["phi_loc_C_sem"]) for r in sum_rows])
    pH_m = np.array([float(r["phi_loc_H_mean"]) for r in sum_rows])
    pH_e = np.array([float(r["phi_loc_H_sem"]) for r in sum_rows])
    hC_m = np.array([float(r["psi6_C_mean"]) for r in sum_rows])
    hC_e = np.array([float(r["psi6_C_sem"]) for r in sum_rows])
    hH_m = np.array([float(r["psi6_H_mean"]) for r in sum_rows])
    hH_e = np.array([float(r["psi6_H_sem"]) for r in sum_rows])

    ax_b.axhline(0.50, color=SLATE, linestyle=":", linewidth=1.2, zorder=2, label=r"Exchangeable mix ($0.50$)")
    ax_b.errorbar(
        ratios,
        fl_m,
        yerr=fl_e,
        fmt="o-",
        color=NAVY,
        markeredgecolor="white",
        markeredgewidth=0.7,
        markersize=6.6,
        linewidth=1.9,
        capsize=3.0,
        zorder=5,
        label=r"Like-neighbor fraction $f_{\mathrm{like}}$",
    )
    ax_b.errorbar(
        ratios,
        fc_m,
        yerr=fc_e,
        fmt="s--",
        color=COBALT,
        markeredgecolor="white",
        markeredgewidth=0.7,
        markersize=5.8,
        linewidth=1.6,
        capsize=2.8,
        zorder=4,
        label=r"Cold-domain purity $f_{\mathrm{like}, C}$",
    )
    ax_b.errorbar(
        ratios,
        pC_m,
        yerr=pC_e,
        fmt="^-",
        color=TEAL,
        markeredgecolor="white",
        markeredgewidth=0.7,
        markersize=6.2,
        linewidth=1.65,
        capsize=2.8,
        zorder=4,
        label=r"Cold local density $\langle\phi_{\mathrm{loc}}\rangle_C$",
    )
    ax_b.errorbar(
        ratios,
        pH_m,
        yerr=pH_e,
        fmt="v-",
        color=CRIMSON,
        markeredgecolor="white",
        markeredgewidth=0.7,
        markersize=6.2,
        linewidth=1.65,
        capsize=2.8,
        zorder=4,
        label=r"Hot local density $\langle\phi_{\mathrm{loc}}\rangle_H$",
    )

    ax_b.set_xscale("log")
    ax_b.set_xticks(ratios)
    ax_b.set_xticklabels([f"{r:g}" for r in ratios])
    ax_b.set_xlim(0.85, ratio_hi * 1.28)
    ax_b.set_ylim(0.06, 0.98)
    ax_b.set_xlabel(r"Bath temperature ratio $T_H / T_C$")
    ax_b.set_ylabel(r"Demixing fraction & local packing fraction")
    ax_b.set_title(r"(b) Demixing, Cold Compression & Hexatic Ordering", pad=8)
    ax_b.legend(loc="upper left", fontsize=7.2, framealpha=0.95)

    # Inset: Local 6-fold hexatic order |psi_6| rising in cold domains from fluid baseline
    ax_bin = ax_b.inset_axes([0.09, 0.09, 0.42, 0.30])
    ax_bin.set_facecolor("white")
    ax_bin.patch.set_alpha(1.0)
    ax_bin.set_zorder(10)
    ax_bin.spines["top"].set_visible(False)
    ax_bin.spines["right"].set_visible(False)
    ax_bin.grid(True, linestyle=":", linewidth=0.5, color=LIGHT_GRID)
    ax_bin.errorbar(ratios, hC_m, yerr=hC_e, fmt="^-", color=COBALT, markersize=3.8, linewidth=1.3, label=r"Cold $|\psi_6|$")
    ax_bin.errorbar(ratios, hH_m, yerr=hH_e, fmt="v--", color=CRIMSON, markersize=3.8, linewidth=1.3, label=r"Hot $|\psi_6|$")
    ax_bin.set_xscale("log")
    inset_ticks = [ratios[0], ratios[len(ratios) // 2], ratios[-1]]
    ax_bin.set_xticks(inset_ticks)
    ax_bin.set_xticklabels([f"{r:g}" for r in inset_ticks], fontsize=6.6)
    ax_bin.set_ylim(0.18, max(0.82, float(np.max(hC_m)) * 1.18))
    ax_bin.set_xlabel(r"$T_H / T_C$", fontsize=6.9, labelpad=0.4)
    ax_bin.set_ylabel(r"$\langle|\psi_6|\rangle$", fontsize=6.9, labelpad=1.2)
    ax_bin.set_title(r"6-fold hexatic order", fontsize=7.0, color=NAVY, pad=2)
    ax_bin.tick_params(labelsize=6.6)
    ax_bin.legend(loc="upper left", fontsize=6.3, framealpha=0.94)

    # ------------------------------------------------------------------
    # Panel (c): Steady-State Heat Flux, BathExchange EPR & Kinetic Temp Shift
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(outer[1, 0])
    style_axes(ax_c)

    qc_m = np.array([float(r["Qdot_C_mean"]) for r in sum_rows])
    qc_e = np.array([float(r["Qdot_C_sem"]) for r in sum_rows])
    qh_m = np.array([float(r["Qdot_H_mean"]) for r in sum_rows])
    qh_e = np.array([float(r["Qdot_H_sem"]) for r in sum_rows])
    so_m = np.array([float(r["Sdot_obs_mean"]) for r in sum_rows])
    so_e = np.array([float(r["Sdot_obs_sem"]) for r in sum_rows])
    sm_m = np.array([float(r["Sdot_manual_mean"]) for r in sum_rows])
    tc_m = np.array([float(r["T_kin_C_mean"]) for r in sum_rows])
    th_m = np.array([float(r["T_kin_H_mean"]) for r in sum_rows])
    th_bath = np.array([float(r["T_H"]) for r in sum_rows])

    nz = ratios > 1.0
    ax_c.errorbar(
        ratios[nz],
        so_m[nz],
        yerr=so_e[nz],
        fmt="o-",
        color=CRIMSON,
        markeredgecolor="white",
        markeredgewidth=0.7,
        markersize=7.0,
        linewidth=1.9,
        capsize=3.0,
        zorder=5,
        label=r"BathExchangeObservable $\dot{S}_{\mathrm{obs}}$",
    )
    ax_c.plot(
        ratios[nz],
        sm_m[nz],
        color=NAVY,
        linestyle="none",
        marker="x",
        markersize=7.2,
        markeredgewidth=1.6,
        zorder=6,
        label=r"$\dot{Q}_C/T_C + \dot{Q}_H/T_H$ (species $\Delta q$ sum)",
    )
    ax_c.errorbar(
        ratios[nz],
        qc_m[nz],
        yerr=qc_e[nz],
        fmt="s--",
        color=TEAL,
        markeredgecolor="white",
        markeredgewidth=0.7,
        markersize=6.0,
        linewidth=1.65,
        capsize=2.8,
        zorder=4,
        label=r"Cold bath heat flux $\dot{Q}_C > 0$",
    )
    ax_c.errorbar(
        ratios[nz],
        -qh_m[nz],
        yerr=qh_e[nz],
        fmt="D:",
        color=AMBER,
        markerfacecolor="white",
        markeredgecolor=AMBER,
        markeredgewidth=1.5,
        markersize=5.6,
        linewidth=1.5,
        capsize=2.6,
        zorder=4,
        label=r"Hot bath heat input $-\dot{Q}_H > 0$",
    )

    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_xticks(ratios[nz])
    ax_c.set_xticklabels([f"{r:g}" for r in ratios[nz]])
    ax_c.set_xlim(float(np.min(ratios[nz])) * 0.78, ratio_hi * 1.28)
    ax_c.set_ylim(max(1e-2, float(np.min(qc_m[nz])) * 0.06), float(np.max(so_m[nz])) * 4.5)
    ax_c.set_xlabel(r"Bath temperature ratio $T_H / T_C$")
    ax_c.set_ylabel(r"Steady heat flux $\dot{Q}$ & EPR $\dot{S}$")
    ax_c.set_title(r"(c) Steady Heat Flux & Entropy Production Rate", pad=8)
    ax_c.legend(loc="upper left", fontsize=7.3, framealpha=0.95)

    # Inset: Effective kinetic temperature shifts in lower right
    ax_cin = ax_c.inset_axes([0.55, 0.10, 0.42, 0.30])
    ax_cin.set_facecolor("white")
    ax_cin.patch.set_alpha(1.0)
    ax_cin.set_zorder(10)
    ax_cin.spines["top"].set_visible(False)
    ax_cin.spines["right"].set_visible(False)
    ax_cin.grid(True, linestyle=":", linewidth=0.5, color=LIGHT_GRID)
    ax_cin.axhline(1.0, color=SLATE, linestyle=":", linewidth=0.9)
    ax_cin.plot(ratios, tc_m / T_C, "o-", color=COBALT, markersize=4.0, linewidth=1.35, label=r"$T_{\mathrm{kin},C}/T_C$")
    ax_cin.plot(ratios, th_m / th_bath, "s--", color=CRIMSON, markersize=4.0, linewidth=1.35, label=r"$T_{\mathrm{kin},H}/T_H$")
    ax_cin.set_xscale("log")
    ax_cin.set_xticks(inset_ticks)
    ax_cin.set_xticklabels([f"{r:g}" for r in inset_ticks], fontsize=6.6)
    ax_cin.set_ylim(0.70, float(np.max(tc_m / T_C)) * 1.18)
    ax_cin.set_xlabel(r"$T_H / T_C$", fontsize=7.0, labelpad=1.0)
    ax_cin.set_ylabel(r"$T_{\mathrm{kin}} / T_{\mathrm{bath}}$", fontsize=6.9, labelpad=1.5)
    ax_cin.set_title(r"Kinetic shift ($T_C\uparrow, T_H\downarrow$)", fontsize=7.0, color=NAVY, pad=2)
    ax_cin.tick_params(labelsize=6.6)
    ax_cin.legend(loc="upper left", fontsize=6.3, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (d): GSDWriter -> ParticleSystem.from_gsd Checkpoint Restart Continuity
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(outer[1, 1])
    style_axes(ax_d)

    s1_rows = [r for r in blk_rows if r["stage"] == "stage1"]
    s2_rows = [r for r in blk_rows if r["stage"] == "stage2"]
    t1 = np.array([float(r["time"]) for r in s1_rows])
    t2 = np.array([float(r["time"]) for r in s2_rows])
    fl1 = np.array([float(r["f_like"]) for r in s1_rows])
    fl2 = np.array([float(r["f_like"]) for r in s2_rows])
    pC1 = np.array([float(r["phi_loc_C"]) for r in s1_rows])
    pC2 = np.array([float(r["phi_loc_C"]) for r in s2_rows])
    sd1 = np.array([float(r["Sdot_obs"]) for r in s1_rows])
    sd2 = np.array([float(r["Sdot_obs"]) for r in s2_rows])

    t_all_max = float(t2[-1])
    ax_d.axvline(t_ckpt, color=NAVY, linestyle="--", linewidth=1.6, zorder=6)
    ax_d.axvspan(t_ckpt, t_all_max * 1.02, color="#F1F5F9", alpha=0.55, zorder=1)

    l1 = ax_d.plot(t1, fl1, "o-", color=NAVY, markersize=4.5, linewidth=1.6, label=r"$f_{\mathrm{like}}(t)$ (Stage 1 $\to$ 2)", zorder=5)[0]
    ax_d.plot(t2, fl2, "o-", color=NAVY, markersize=4.5, linewidth=1.6, zorder=5)
    l2 = ax_d.plot(t1, pC1, "^--", color=TEAL, markersize=4.5, linewidth=1.45, label=r"$\langle\phi_{\mathrm{loc}}\rangle_C(t)$", zorder=4)[0]
    ax_d.plot(t2, pC2, "^--", color=TEAL, markersize=4.5, linewidth=1.45, zorder=4)

    fl1_m = float(stg_rows["f_like"]["stage1_mean"])
    fl2_m = float(stg_rows["f_like"]["stage2_mean"])
    ax_d.hlines(fl1_m, 0.0, t_ckpt, colors=COBALT, linestyles=":", linewidth=1.3, zorder=3)
    ax_d.hlines(fl2_m, t_ckpt, t_all_max, colors=COBALT, linestyles=":", linewidth=1.3, zorder=3)

    ax_d.set_xlim(0.0, t_all_max * 1.02)
    y_lo = max(0.38, min(float(np.min(fl1)), float(np.min(fl2)), float(np.min(pC1)), float(np.min(pC2))) - 0.12)
    y_hi = min(1.04, max(float(np.max(fl1)), float(np.max(fl2)), float(np.max(pC1)), float(np.max(pC2))) + 0.18)
    ax_d.set_ylim(y_lo, y_hi)
    ax_d.set_xlabel(rf"Production time $t / \tau_{{\mathrm{{WCA}}}}$ ($T_H / T_C = {ratio_hi:g}$)")
    ax_d.set_ylabel(r"Order parameter $f_{\mathrm{like}}$ & $\langle\phi_{\mathrm{loc}}\rangle_C$", color=NAVY)

    # Twin axis for entropy production rate Sdot(t) across checkpoint
    ax_d2 = ax_d.twinx()
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_color(CRIMSON)
    sd_max_raw = max(float(np.max(sd1)), float(np.max(sd2)))
    if sd_max_raw > 5e4:
        sd_scale = 1e4
        sd_lbl = r"$\dot{S}(t)\;/\;10^4$"
    elif sd_max_raw > 2e3:
        sd_scale = 1e3
        sd_lbl = r"$\dot{S}(t)\;/\;10^3$"
    else:
        sd_scale = 1.0
        sd_lbl = r"$\dot{S}(t)$"
    l3 = ax_d2.plot(t1, sd1 / sd_scale, "s-", color=CRIMSON, markersize=4.2, linewidth=1.5, alpha=0.88, label=r"$\dot{S}(t)$ (BathExchange)", zorder=4)[0]
    ax_d2.plot(t2, sd2 / sd_scale, "s-", color=CRIMSON, markersize=4.2, linewidth=1.5, alpha=0.88, zorder=4)
    sd_min = min(float(np.min(sd1)), float(np.min(sd2))) / sd_scale
    sd_max = sd_max_raw / sd_scale
    ax_d2.set_ylim(sd_min * 0.70, sd_max * 1.28)
    ax_d2.set_ylabel(sd_lbl, color=CRIMSON)
    ax_d2.tick_params(axis="y", colors=CRIMSON)

    y_span = y_hi - y_lo
    ax_d.text(t_ckpt * 0.06, y_hi - 0.04 * y_span, "Stage 1", fontsize=8.4, fontweight="bold", color=SLATE, va="top")
    ax_d.text(t_ckpt * 1.06, y_hi - 0.04 * y_span, "Stage 2 (from_gsd restart)", fontsize=8.4, fontweight="bold", color=SLATE, va="top")
    ax_d.annotate(
        "GSDWriter $\\to$ from_gsd\n($\\max|\\Delta r| < 10^{-5}$)",
        xy=(t_ckpt, y_hi - 0.16 * y_span),
        xytext=(t_ckpt * 0.44, y_hi - 0.16 * y_span),
        fontsize=7.3,
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.05),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", lw=0.8),
        zorder=9,
    )

    handles_d = [l1, l2, l3]
    ax_d2.legend(handles_d, [h.get_label() for h in handles_d], loc="lower right", fontsize=7.3, framealpha=0.96)
    ax_d.set_title(r"(d) GSD Checkpoint Restart Continuity", pad=8)

    fig.suptitle(
        f"Part B — Two-Temperature Binary 2D {pot_lbl} Mixture ($N={n_twot}$, $\\phi={phi_twot:.2f}$, $T_C={T_C:g}$, $\\gamma={gamma_twot:g}$, BAOAB): "
        "Weber, Weber & Frey (2016) Demixing, Heat/EPR & GSD Restart",
        fontsize=11.0,
        fontweight="bold",
        color=NAVY,
        y=0.985,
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

    parser = argparse.ArgumentParser(description="Generate Tutorial T11 publication figures.")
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
    plot_aoup_figure(args.data_dir, args.out_dir / "t11_aoup_mips_fodor.png")
    plot_twot_figure(args.data_dir, args.out_dir / "t11_twot_demixing_weber.png")


if __name__ == "__main__":
    main()
