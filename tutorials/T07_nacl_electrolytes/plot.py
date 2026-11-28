#!/usr/bin/env python3
"""Generate publication-grade 300-DPI figures for Tutorial T07.

Reads summary CSVs produced by `tutorials/T07_nacl_electrolytes/analyze.jl` and
writes:
  - docs/src/assets/tutorials/t07_structure_density.png
  - docs/src/assets/tutorials/t07_ionic_transport.png

Usage:
  python3 tutorials/T07_nacl_electrolytes/plot.py
  python3 tutorials/T07_nacl_electrolytes/plot.py --data-dir /path/to/out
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
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.4,
            "ytick.labelsize": 9.4,
            "legend.fontsize": 8.2,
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


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, color=LIGHT_GRID, zorder=0)
    ax.tick_params(direction="out", length=4, width=0.8, colors="#1E293B")


def exp_nacl_density(m: np.ndarray) -> np.ndarray:
    return 0.997048 + 0.04056 * m - 0.00148 * m**2 + 3.9e-5 * m**3


def plot_structure_density(data_dir: Path, out_path: Path) -> None:
    den_rows = read_csv_rows(data_dir / "summary_density.csv")
    str_rows = read_csv_rows(data_dir / "summary_structure.csv")

    rdf_1m = read_csv_rows(data_dir / "summary_rdf_c1_1m.csv")
    rdf_3m = read_csv_rows(data_dir / "summary_rdf_c3_3m.csv")
    rdf_5m = read_csv_rows(data_dir / "summary_rdf_c5_5m.csv")

    r1 = np.array([float(x["r_nm"]) for x in rdf_1m])
    r3 = np.array([float(x["r_nm"]) for x in rdf_3m])
    r5 = np.array([float(x["r_nm"]) for x in rdf_5m])

    fig, (ax_hyd, ax_ip, ax_den) = plt.subplots(1, 3, figsize=(16.0, 4.9), dpi=300)
    fig.subplots_adjust(wspace=0.38)

    # --- Panel (a): Ion-Water Hydration Shells (Na+-O and Cl--O) ---
    style_axes(ax_hyd)
    g_nao_1 = np.array([float(x["g_nao"]) for x in rdf_1m])
    g_clo_1 = np.array([float(x["g_clo"]) for x in rdf_1m])
    g_nao_5 = np.array([float(x["g_nao"]) for x in rdf_5m])
    g_clo_5 = np.array([float(x["g_clo"]) for x in rdf_5m])

    ax_hyd.axhline(1.0, color=SLATE, linestyle=":", linewidth=0.9, zorder=1)
    ax_hyd.plot(r1, g_nao_1, color=COBALT, linewidth=2.1, label=r"$\mathrm{Na^+-O}$ (1 m)", zorder=4)
    ax_hyd.plot(r5, g_nao_5, color=NAVY, linewidth=1.6, linestyle="--", label=r"$\mathrm{Na^+-O}$ (5 m)", zorder=3)
    ax_hyd.plot(r1, g_clo_1, color=TEAL, linewidth=2.1, label=r"$\mathrm{Cl^--O}$ (1 m)", zorder=4)
    ax_hyd.plot(r5, g_clo_5, color=AMBER, linewidth=1.6, linestyle="--", label=r"$\mathrm{Cl^--O}$ (5 m)", zorder=3)

    # Literature JC (2008) peak guides
    ax_hyd.axvline(0.238, color=COBALT, linestyle=":", linewidth=1.1, alpha=0.75, zorder=2)
    ax_hyd.axvline(0.315, color=TEAL, linestyle=":", linewidth=1.1, alpha=0.75, zorder=2)

    s1 = next(r for r in str_rows if r["run_id"] == "c1_1m")
    r_na_pk = float(s1["r_nao_pk"])
    g_na_pk = float(s1["g_nao_pk"])
    cn_na = float(s1["cn_nao"])
    r_cl_pk = float(s1["r_clo_pk"])
    g_cl_pk = float(s1["g_clo_pk"])
    cn_cl = float(s1["cn_clo"])

    ax_hyd.annotate(
        f"Na⁺–O: {r_na_pk:.3f} nm\nCN = {cn_na:.2f} (JC: 0.238, ~5.6)",
        xy=(r_na_pk + 0.004, g_na_pk * 0.92),
        xytext=(0.350, 5.75),
        fontsize=8.0,
        color=NAVY,
        arrowprops=dict(arrowstyle="->", color=COBALT, lw=1.05, connectionstyle="arc3,rad=-0.16"),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor="#BFDBFE", lw=0.8),
        zorder=5,
    )
    ax_hyd.annotate(
        f"Cl⁻–O: {r_cl_pk:.3f} nm\nCN = {cn_cl:.2f} (JC: 0.315, ~6.7)",
        xy=(r_cl_pk + 0.006, g_cl_pk * 0.96),
        xytext=(0.415, 3.25),
        fontsize=8.0,
        color="#065F46",
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.05, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#A7F3D0", lw=0.8),
        zorder=5,
    )

    ax_hyd.set_xlabel(r"Pair distance $r$ (nm)")
    ax_hyd.set_ylabel(r"Radial distribution function $g(r)$")
    ax_hyd.set_title(r"(a) First-Shell Hydration ($g_{\mathrm{Na-O}},\, g_{\mathrm{Cl-O}}$)", pad=8)
    ax_hyd.set_xlim(0.15, 0.72)
    ax_hyd.set_ylim(0.0, max(g_na_pk, g_cl_pk) * 1.15)
    ax_hyd.legend(loc="upper right")

    # --- Panel (b): Na+-Cl- Ion Pairing & No-Precipitation Verification ---
    style_axes(ax_ip)
    g_nacl_1 = np.array([float(x["g_nacl"]) for x in rdf_1m])
    g_nacl_3 = np.array([float(x["g_nacl"]) for x in rdf_3m])
    g_nacl_5 = np.array([float(x["g_nacl"]) for x in rdf_5m])
    cn_nacl_5 = np.array([float(x["cn_nacl"]) for x in rdf_5m])

    ax_ip.axhline(1.0, color=SLATE, linestyle=":", linewidth=0.9, zorder=1)
    ax_ip.plot(r1, g_nacl_1, color=COBALT, linewidth=1.35, alpha=0.60, label=r"$g_{\mathrm{Na-Cl}}(r)$ (1 m)", zorder=2)
    ax_ip.plot(r3, g_nacl_3, color=TEAL, linewidth=1.85, alpha=0.95, label=r"$g_{\mathrm{Na-Cl}}(r)$ (3 m)", zorder=3)
    ax_ip.plot(r5, g_nacl_5, color=CRIMSON, linewidth=2.15, label=r"$g_{\mathrm{Na-Cl}}(r)$ (5 m)", zorder=4)

    # Twin axis for running coordination number n_Na-Cl(r) at 5 m
    ax_cn = ax_ip.twinx()
    ax_cn.spines["top"].set_visible(False)
    ax_cn.spines["right"].set_color(AMBER)
    ax_cn.plot(r5, cn_nacl_5, color=AMBER, linestyle="-.", linewidth=1.85, label=r"$n_{\mathrm{Na-Cl}}(r)$ (5 m)", zorder=2)
    ax_cn.set_ylabel(r"$n_{\mathrm{Na-Cl}}(r)$ (5 m)", color="#B45309", labelpad=5)
    ax_cn.tick_params(axis="y", colors="#B45309", labelsize=9.1)
    ax_cn.set_ylim(0.0, max(3.5, float(np.interp(0.70, r5, cn_nacl_5)) * 1.25))

    s5 = next(r for r in str_rows if r["run_id"] == "c5_5m")
    r_cip = float(s5["r_nacl_pk"])
    g_cip = float(s5["g_nacl_pk"])
    r_cip_min = float(s5["r_nacl_min"])
    cn_cip_5 = float(s5["cn_nacl"])
    cn_cip_sem = float(s5["cn_nacl_sem"])

    ax_ip.axvline(r_cip_min, color=AMBER, linestyle=":", linewidth=1.1, alpha=0.85)
    ax_ip.annotate(
        f"CIP peak ({r_cip:.2f} nm)\nMetastable 5 m (800 ps):\nCN = {cn_cip_5:.2f} ± {cn_cip_sem:.2f} (r_min={r_cip_min:.2f})",
        xy=(r_cip, g_cip + 0.05),
        xytext=(0.215, 2.38),
        fontsize=7.9,
        color="#991B1B",
        ha="left",
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.05, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#FECACA", lw=0.8),
        zorder=5,
    )
    ax_ip.annotate(
        "SSIP\n(~0.50 nm)",
        xy=(0.50, 2.78),
        xytext=(0.565, 2.48),
        fontsize=7.8,
        color=NAVY,
        ha="left",
        arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7),
        zorder=5,
    )

    ax_ip.set_xlabel(r"Ion–ion distance $r$ (nm)")
    ax_ip.set_ylabel(r"Pair distribution $g_{\mathrm{Na-Cl}}(r)$")
    ax_ip.set_title(r"(b) Ion Pairing & Short-Time Dispersion ($g_{\mathrm{Na-Cl}}$)", pad=8)
    ax_ip.set_xlim(0.20, 0.72)
    ymax_ip = max(float(np.max(g_nacl_1)), float(np.max(g_nacl_3)), float(np.max(g_nacl_5)))
    ax_ip.set_ylim(0.0, ymax_ip * 1.25)

    h1, l1 = ax_ip.get_legend_handles_labels()
    h2, l2 = ax_cn.get_legend_handles_labels()
    ax_ip.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.6)

    # --- Panel (c): Solution Mass Density vs Molality ---
    style_axes(ax_den)
    m_sim = np.array([float(r["molality"]) for r in den_rows])
    rho_sim = np.array([float(r["rho_gcm3"]) for r in den_rows])
    rho_sem = np.array([float(r["rho_sem_gcm3"]) for r in den_rows])
    max_err_pct = max(abs(float(r["rho_rel_err_pct"])) for r in den_rows)

    m_grid = np.linspace(0.0, 5.4, 100)
    rho_exp_curve = exp_nacl_density(m_grid)

    ax_den.plot(
        m_grid,
        rho_exp_curve,
        color=NAVY,
        linewidth=2.1,
        label="Experiment (298.15 K, 1 bar)",
        zorder=2,
    )
    ax_den.fill_between(
        m_grid,
        rho_exp_curve * 0.99,
        rho_exp_curve * 1.01,
        color=NAVY,
        alpha=0.10,
        label="±1% experimental band",
        zorder=1,
    )
    ax_den.errorbar(
        m_sim,
        rho_sim,
        yerr=2.0 * rho_sem,
        fmt="o",
        color=TEAL,
        markeredgecolor="white",
        markeredgewidth=1.0,
        markersize=7.6,
        capsize=3.5,
        elinewidth=1.4,
        label="GPU NPT (DeviceCRescale, ±2 SEM)",
        zorder=4,
    )

    label_offsets = [
        (8, -11, "left"),     # 0 m
        (8, -13, "left"),     # 1 m
        (-8, 9, "right"),     # 3 m
        (-8, -18, "right"),   # 5 m
    ]
    for (mv, rv, rerr), (dx, dy, ha) in zip(
        zip(m_sim, rho_sim, [float(r["rho_rel_err_pct"]) for r in den_rows]),
        label_offsets,
    ):
        ax_den.annotate(
            f"{rv:.3f} ({rerr:+.1f}%)",
            xy=(mv, rv),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            color="#0F766E",
            ha=ha,
            fontweight="semibold",
        )

    ax_den.set_xlabel(r"NaCl molality $m$ (mol kg$^{-1}$)")
    ax_den.set_ylabel(r"Solution mass density $\rho$ (g cm$^{-3}$)")
    ax_den.set_title(r"(c) NPT Density Equation of State ($\rho$ vs $m$)", pad=8)
    ax_den.set_xlim(-0.30, 5.45)
    ax_den.set_ylim(0.968, 1.215)
    ax_den.legend(loc="upper left", fontsize=8.0)

    n_w = int(den_rows[0]["n_water"])
    fig.suptitle(
        f"Aqueous NaCl Electrolytes (SPC/E + Joung & Cheatham 2008, {n_w} H₂O, 298.15 K, 1 bar): "
        f"Hydration Structure & Solution Density  [max |Δρ| = {max_err_pct:.2f}%]",
        fontsize=11.6,
        fontweight="bold",
        color=NAVY,
        y=1.03,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_ionic_transport(data_dir: Path, out_path: Path) -> None:
    tr_rows = read_csv_rows(data_dir / "summary_transport.csv")
    salt_rows = [r for r in tr_rows if float(r["molality"]) > 0.0]

    fig, (ax_d, ax_eh, ax_cond) = plt.subplots(1, 3, figsize=(15.8, 4.9), dpi=300)
    fig.subplots_adjust(wspace=0.32)

    # --- Panel (a): Species Self-Diffusion D vs Molality ---
    style_axes(ax_d)
    m_all = np.array([float(r["molality"]) for r in tr_rows])
    d_ow = np.array([float(r["D_ow_gsd"]) for r in tr_rows])
    d_ow_s = np.array([float(r["D_ow_gsd_sem"]) for r in tr_rows])
    d_ow_gpu = np.array([float(r["D_ow_gpu"]) for r in tr_rows])

    m_s = np.array([float(r["molality"]) for r in salt_rows])
    d_na = np.array([float(r["D_na_gsd"]) for r in salt_rows])
    d_na_s = np.array([float(r["D_na_gsd_sem"]) for r in salt_rows])
    d_cl = np.array([float(r["D_cl_gsd"]) for r in salt_rows])
    d_cl_s = np.array([float(r["D_cl_gsd_sem"]) for r in salt_rows])

    ax_d.errorbar(
        m_all, d_ow, yerr=d_ow_s, fmt="-o", color=NAVY, linewidth=2.0,
        markersize=7.0, markeredgecolor="white", markeredgewidth=0.9, capsize=3.2,
        label=r"$D_{\mathrm{H_2O}}$ (unwrapped GSD)", zorder=4,
    )
    ax_d.scatter(
        m_all, d_ow_gpu, marker="x", s=44, color=AMBER, linewidths=1.55,
        label=r"$D_{\mathrm{H_2O}}$ (GPU MSDObservable)", zorder=5,
    )
    ax_d.errorbar(
        m_s, d_cl, yerr=d_cl_s, fmt="-s", color=TEAL, linewidth=2.0,
        markersize=6.8, markeredgecolor="white", markeredgewidth=0.9, capsize=3.2,
        label=r"$D_{\mathrm{Cl^-}}$ ($\sigma=0.483$ nm)", zorder=4,
    )
    ax_d.errorbar(
        m_s, d_na, yerr=d_na_s, fmt="-^", color=COBALT, linewidth=2.0,
        markersize=7.2, markeredgecolor="white", markeredgewidth=0.9, capsize=3.2,
        label=r"$D_{\mathrm{Na^+}}$ ($\sigma=0.216$ nm)", zorder=4,
    )

    ax_d.annotate(
        r"$D_{\mathrm{Cl^-}} > D_{\mathrm{Na^+}}$ across 1–5 m" + "\n(tighter Na⁺ hydration shell)",
        xy=(m_s[1], 0.5 * (d_cl[1] + d_na[1])),
        xytext=(0.15, 0.22),
        fontsize=8.0,
        color="#065F46",
        ha="left",
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.05, connectionstyle="arc3,rad=0.18"),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#A7F3D0", lw=0.8),
        zorder=5,
    )

    ax_d.set_xlabel(r"NaCl molality $m$ (mol kg$^{-1}$)")
    ax_d.set_ylabel(r"Self-diffusion $D$ ($10^{-9}\ \mathrm{m^2\ s^{-1}}$)")
    ax_d.set_title(r"(a) Species Self-Diffusion ($D_{\mathrm{H_2O}},\, D_{\mathrm{Cl^-}},\, D_{\mathrm{Na^+}}$)", pad=8)
    ax_d.set_xlim(-0.30, 5.45)
    ax_d.set_ylim(0.0, max(d_ow) * 1.18)
    ax_d.legend(loc="upper right", fontsize=7.9)

    # --- Panel (b): Collective Einstein-Helfand vs Nernst-Einstein Charge MSD ---
    style_axes(ax_eh)
    eh_palette = [
        ("c1_1m", COBALT, "1 m"),
        ("c3_3m", TEAL, "3 m"),
        ("c5_5m", CRIMSON, "5 m"),
    ]
    n_pairs_by_id: dict[str, int] = {}
    for r in read_csv_rows(data_dir / "summary_density.csv"):
        if int(r["n_pairs"]) > 0:
            n_pairs_by_id[r["run_id"]] = int(r["n_pairs"])

    t_max_eh = 0.0
    for rid, col, tag in eh_palette:
        rows_m = read_csv_rows(data_dir / f"summary_msd_eh_{rid}.csv")
        t_ps = np.array([float(x["t_ps"]) for x in rows_m])
        npair = n_pairs_by_id[rid]
        ne_y = np.array([float(x["mq2_ne"]) for x in rows_m]) / npair
        eh_y = np.array([float(x["mq2_eh"]) for x in rows_m]) / npair
        eh_s = np.array([float(x["mq2_eh_sem"]) for x in rows_m]) / npair
        t_max_eh = max(t_max_eh, float(t_ps[-1]))

        ax_eh.plot(t_ps, ne_y, color=col, linestyle="--", linewidth=1.5, alpha=0.85, zorder=2)
        ax_eh.plot(t_ps, eh_y, color=col, linestyle="-", linewidth=2.15,
                   label=f"EH collective ({tag})", zorder=4)
        ax_eh.fill_between(t_ps, eh_y - eh_s, eh_y + eh_s, color=col, alpha=0.14, zorder=3)

    if t_max_eh >= 35.0:
        ax_eh.axvspan(8.0, 35.0, color="#F1F5F9", alpha=0.70, zorder=0, label="Slope fit [8, 35] ps")
    ax_eh.plot([], [], color=SLATE, linestyle="--", linewidth=1.5, label="Dashed: Nernst–Einstein (uncorr.)")
    ax_eh.set_xlabel(r"Lag time $t$ (ps)")
    ax_eh.set_ylabel(r"$\langle |\Delta \mathbf{M}_q(t)|^2 \rangle / N_{\mathrm{pair}}$ ($e^2\,\mathrm{nm}^2$)")
    ax_eh.set_title(r"(b) Charge-Current MSD: EH vs NE", pad=8)
    ax_eh.set_xlim(0.0, min(t_max_eh, 40.0))
    ax_eh.set_ylim(bottom=0.0)
    ax_eh.legend(loc="upper left", fontsize=7.9)

    # --- Panel (c): Nernst-Einstein vs Einstein-Helfand Conductivity & Haven Ratio ---
    style_axes(ax_cond)
    sig_ne = np.array([float(r["sigma_ne_Sm"]) for r in salt_rows])
    sig_ne_s = np.array([float(r["sigma_ne_sem"]) for r in salt_rows])
    sig_eh = np.array([float(r["sigma_eh_Sm"]) for r in salt_rows])
    sig_eh_s = np.array([float(r["sigma_eh_sem"]) for r in salt_rows])
    hr_inv = np.array([float(r["hr_inv"]) for r in salt_rows])
    hr_inv_s = np.array([float(r["hr_inv_sem"]) for r in salt_rows])

    x_pos = np.arange(len(salt_rows))
    width = 0.34
    ax_cond.bar(
        x_pos - width / 2, sig_ne, width=width, yerr=sig_ne_s, capsize=3.5,
        color=COBALT, alpha=0.86, edgecolor=NAVY, linewidth=0.8,
        label=r"Nernst–Einstein $\sigma_{\mathrm{NE}}$", zorder=3,
    )
    ax_cond.bar(
        x_pos + width / 2, sig_eh, width=width, yerr=sig_eh_s, capsize=3.5,
        color=TEAL, alpha=0.90, edgecolor="#065F46", linewidth=0.8,
        label=r"Einstein–Helfand $\sigma_{\mathrm{EH}}$", zorder=3,
    )

    # Experimental NaCl(aq) specific conductivity at 298.15 K (Chambers, Stokes & Stokes 1956)
    c_tab = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 4.5, 5.0, 5.3])
    k_tab = np.array([0.0, 4.68, 8.58, 14.95, 19.67, 22.85, 23.80, 24.65, 25.10])
    molarities = np.array([float(r["molarity_M"]) for r in salt_rows])
    sig_exp = np.interp(molarities, c_tab, k_tab)
    ax_cond.plot(
        x_pos, sig_exp, "o--", color=AMBER, linewidth=1.7, markersize=6.4,
        markeredgecolor="#78350F", markeredgewidth=0.8,
        label=r"Exp. $\sigma$ (Chambers et al. 1956)", zorder=4,
    )

    # Twin axis for inverse Haven ratio H_R^-1 = sigma_EH / sigma_NE
    ax_hr = ax_cond.twinx()
    ax_hr.spines["top"].set_visible(False)
    ax_hr.spines["right"].set_color(CRIMSON)
    ax_hr.axhline(1.0, color=CRIMSON, linestyle=":", linewidth=1.05, alpha=0.65)
    ax_hr.errorbar(
        x_pos, hr_inv, yerr=hr_inv_s, fmt="-D", color=CRIMSON, linewidth=1.9,
        markersize=6.6, markerfacecolor="white", markeredgewidth=1.7, capsize=3.2,
        label=r"Ionicity $H_R^{-1} = \sigma_{\mathrm{EH}}/\sigma_{\mathrm{NE}}$", zorder=5,
    )
    ax_hr.set_ylabel(r"Inverse Haven ratio $H_R^{-1} = \sigma_{\mathrm{EH}} / \sigma_{\mathrm{NE}}$", color=CRIMSON)
    ax_hr.tick_params(axis="y", colors=CRIMSON, labelsize=9.1)
    ax_hr.set_ylim(0.0, 1.48)

    hr_offsets = [
        (10, 4, "left"),     # 1 m
        (10, 5, "left"),     # 3 m
        (10, -2, "left"),    # 5 m
    ]
    for xi, hval, (dx, dy, ha) in zip(x_pos, hr_inv, hr_offsets):
        ax_hr.annotate(
            f"{hval:.2f}",
            xy=(xi, hval),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color=CRIMSON,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#FECACA", alpha=0.90, lw=0.6),
            zorder=6,
        )

    ax_cond.set_xticks(x_pos)
    ax_cond.set_xticklabels([f"{float(r['molality']):.0f} m\n({float(r['molarity_M']):.2f} M)" for r in salt_rows])
    ax_cond.set_xlabel("Aqueous NaCl concentration")
    ax_cond.set_ylabel(r"Ionic conductivity $\sigma$ (S m$^{-1}$)")
    ax_cond.set_title(r"(c) Ionic Conductivity & Haven Ratio ($H_R^{-1} < 1$)", pad=8)
    ax_cond.set_xlim(-0.55, len(salt_rows) - 0.35)
    ax_cond.set_ylim(0.0, max(float(np.max(sig_ne + sig_ne_s)), float(np.max(sig_eh + sig_eh_s)), float(np.max(sig_exp))) * 1.38)

    h1, l1 = ax_cond.get_legend_handles_labels()
    h2, l2 = ax_hr.get_legend_handles_labels()
    ax_cond.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8)

    fig.suptitle(
        "Aqueous NaCl Ionic Transport (298.15 K): Concentration-Dependent Slowing, Mobility Hierarchy & Ion–Ion Anticorrelation",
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

    parser = argparse.ArgumentParser(description="Generate T07 publication figures.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=script_dir / "out",
        help="Directory containing analyze.jl summary CSVs (default: tutorials/T07_nacl_electrolytes/out)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "docs" / "src" / "assets" / "tutorials",
        help="Output directory for PNG assets",
    )
    args = parser.parse_args()

    configure_style()
    fig1 = args.out_dir / "t07_structure_density.png"
    fig2 = args.out_dir / "t07_ionic_transport.png"

    plot_structure_density(args.data_dir, fig1)
    plot_ionic_transport(args.data_dir, fig2)
    print(f"Wrote {fig1}")
    print(f"Wrote {fig2}")


if __name__ == "__main__":
    main()
