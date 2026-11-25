#!/usr/bin/env python3
"""Generate publication-grade 300-DPI figures for Tutorial T12 (Kremer-Grest Polymers).

Reads summary CSVs produced by `tutorials/T12_kremer_grest_polymers/analyze.jl`
and writes:
  - docs/src/assets/tutorials/t12_conformation_stiffness.png
  - docs/src/assets/tutorials/t12_reptation_checkpoint.png

Usage:
  python3 tutorials/T12_kremer_grest_polymers/plot.py
  python3 tutorials/T12_kremer_grest_polymers/plot.py --data-dir /path/to/out
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np

# Cohesive palette shared across the ParticleDynamics.jl v1.0.0 tutorial curriculum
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
            "axes.labelsize": 10.3,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.1,
            "ytick.labelsize": 9.1,
            "legend.fontsize": 8.0,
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


def read_kv(path: Path) -> dict[str, str]:
    return {r["key"]: r["value"] for r in read_csv_rows(path)}


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.55, color=LIGHT_GRID, zorder=0)
    ax.tick_params(direction="out", length=4, width=0.8, colors="#1E293B")


def plot_conformation_stiffness(data_dir: Path, out_path: Path) -> None:
    metrics = read_kv(data_dir / "summary_metrics.csv")
    bhist = read_csv_rows(data_dir / "summary_bond_hist.csv")
    int_ent = read_csv_rows(data_dir / "summary_internal_entangled.csv")
    semi_sum = read_csv_rows(data_dir / "summary_semiflexible.csv")
    int_semi = read_csv_rows(data_dir / "summary_internal_semiflexible.csv")
    cb_semi = read_csv_rows(data_dir / "summary_cb_semiflexible.csv")
    th_semi = read_csv_rows(data_dir / "summary_semiflexible_theory.csv")

    N_short = int(metrics["N_short"])
    M_short = int(metrics["M_short"])
    N_ent = int(metrics["N_ent"])
    M_ent = int(metrics["M_ent"])
    lb_ent = float(metrics["lb_ent_mean"])
    max_lb_ent = float(metrics["max_lb_ent"])
    cinf_ent = float(metrics["Cinf_ent_mean"])
    cinf_ent_sem = float(metrics["Cinf_ent_sem"])
    ratio_ent = float(metrics["ratio_ent_mean"])
    ratio_ent_sem = float(metrics["ratio_ent_sem"])

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.7), dpi=300)
    fig.subplots_adjust(hspace=0.31, wspace=0.25)
    ax_b, ax_int = axes[0]
    ax_sf, ax_cb = axes[1]

    # ------------------------------------------------------------------
    # Panel (a): FENE + WCA Bond Length Distribution P(l_b)
    # ------------------------------------------------------------------
    style_axes(ax_b)
    lb = np.array([float(r["l_b"]) for r in bhist])
    p_s = np.array([float(r["P_short_N20"]) for r in bhist])
    p_e1 = np.array([float(r["P_ent_stage1"]) for r in bhist])
    p_e2 = np.array([float(r["P_ent_stage2"]) for r in bhist])
    p_k4 = np.array([float(r["P_semi_k4"]) for r in bhist])

    ax_b.plot(lb, p_e1, color=NAVY, lw=2.3, label=rf"Entangled $N={N_ent}$ (Stage 1)", zorder=4)
    ax_b.plot(lb, p_e2, color=TEAL, lw=2.0, ls="--", label=rf"Entangled $N={N_ent}$ (Stage 2 restart)", zorder=5)
    ax_b.plot(lb, p_s, color=COBALT, lw=1.6, ls=":", label=rf"Flexible $N={N_short}$ (Rouse)", zorder=3)
    ax_b.plot(lb, p_k4, color=AMBER, lw=1.6, ls="-.", label=rf"Semi-flexible $k_{{\mathrm{{bend}}}}=4$", zorder=3)

    ymax_b = max(float(np.max(p_e1)), float(np.max(p_s))) * 1.18
    ax_b.axvspan(1.50, 1.56, color="#FEE2E2", alpha=0.85, zorder=1)
    ax_b.axvline(1.50, color=CRIMSON, lw=1.5, ls="-", zorder=3)
    ax_b.axvline(0.97, color=SLATE, lw=1.2, ls=":", zorder=2)
    ax_b.axvline(max_lb_ent, color=CRIMSON, lw=1.1, ls="--", alpha=0.85, zorder=3)

    ax_b.annotate(
        rf"KG $\langle l_b \rangle = 0.97\,\sigma$" + "\n" + rf"(meas. ${lb_ent:.4f}\,\sigma$)",
        xy=(0.97, ymax_b * 0.60),
        xytext=(1.015, ymax_b * 0.58),
        fontsize=7.6,
        color=NAVY,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.9),
    )
    ax_b.annotate(
        rf"Global $\max l_b = {max_lb_ent:.2f}\,\sigma$" + "\n(zero bond crossings)",
        xy=(max_lb_ent, ymax_b * 0.14),
        xytext=(1.22, ymax_b * 0.25),
        fontsize=7.9,
        color=CRIMSON,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.9),
    )
    ax_b.text(
        1.486,
        ymax_b * 0.45,
        r"FENE wall $R_0 = 1.5\,\sigma$",
        rotation=90,
        ha="right",
        va="center",
        fontsize=7.9,
        color=CRIMSON,
        fontweight="bold",
    )

    ax_b.set_xlim(0.80, 1.56)
    ax_b.set_ylim(0.0, ymax_b)
    ax_b.set_xlabel(r"Bond Length $l_b / \sigma$")
    ax_b.set_ylabel(r"Probability Density $P(l_b)\ [\sigma^{-1}]$")
    ax_b.set_title(r"(a) FENE + WCA Bond Integrity & Restart Invariance", pad=8)
    ax_b.legend(loc="upper right", bbox_to_anchor=(0.92, 0.99), fontsize=7.5)

    # ------------------------------------------------------------------
    # Panel (b): Internal Distance Scaling <R^2(n)> / (n <l_b^2>) for Flexible KG
    # ------------------------------------------------------------------
    style_axes(ax_int)
    n_e = np.array([int(r["n"]) for r in int_ent])
    dn_s1 = np.array([float(r["dn_s1"]) for r in int_ent])
    dn_s1_e = np.array([float(r["dn_s1_sem"]) for r in int_ent])
    dn_s2 = np.array([float(r["dn_s2"]) for r in int_ent])
    dn_s2_e = np.array([float(r["dn_s2_sem"]) for r in int_ent])
    dn_frc = np.array([float(r["dn_frc_13wca"]) for r in int_ent])

    semi_k0 = [r for r in int_semi if abs(float(r["k_bend"])) < 1e-6]
    n_s = np.array([int(r["n"]) for r in semi_k0])
    dn_short = np.array([float(r["dn_mean"]) for r in semi_k0])
    dn_short_e = np.array([float(r["dn_sem"]) for r in semi_k0])

    # Auhl et al. (2003) / Kremer & Grest (1990) plateau band
    ax_int.axhspan(1.74, 1.82, color="#CCFBF1", alpha=0.65, zorder=1, label=r"KG (1990) / Auhl (2003) $C_\infty = 1.74$–$1.82$")

    ax_int.fill_between(n_e, dn_s1 - 2 * dn_s1_e, dn_s1 + 2 * dn_s1_e, color=NAVY, alpha=0.14, zorder=2)
    ax_int.plot(n_e, dn_s1, color=NAVY, lw=2.2, label=rf"Entangled $N={N_ent}$ Stage 1 ($M={M_ent}$)", zorder=4)
    ax_int.fill_between(n_e, dn_s2 - 2 * dn_s2_e, dn_s2 + 2 * dn_s2_e, color=TEAL, alpha=0.14, zorder=2)
    ax_int.plot(n_e, dn_s2, color=TEAL, lw=2.0, ls="--", label=rf"Entangled $N={N_ent}$ Stage 2 (restart)", zorder=5)
    ax_int.errorbar(
        n_s, dn_short, yerr=2 * dn_short_e, fmt="o", color=COBALT,
        markersize=4.0, capsize=2.0, elinewidth=0.9,
        label=rf"Flexible $N={N_short}$ ($M={M_short}$)", zorder=6,
    )
    ax_int.plot(n_e, dn_frc, color=SLATE, lw=1.5, ls=":", label=r"1–3 WCA Freely Rotating Chain ($C_\infty = 1.75$)", zorder=3)

    ax_int.text(
        0.97, 0.06,
        rf"$N={N_ent}$ plateau: $C_\infty = {cinf_ent:.2f} \pm {cinf_ent_sem:.2f}$" + "\n"
        + rf"$\langle R_{{\mathrm{{ee}}}}^2\rangle / \langle R_g^2\rangle = {ratio_ent:.2f} \pm {ratio_ent_sem:.2f}$ (Gaussian $= 6.0$)",
        transform=ax_int.transAxes,
        ha="right", va="bottom",
        fontsize=8.1, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
    )

    ax_int.set_xlim(0, N_ent)
    ax_int.set_ylim(0.95, 2.08)
    ax_int.set_xlabel(r"Chemical Separation $n = |i - j|$ (bonds)")
    ax_int.set_ylabel(r"Internal Distance $\langle R^2(n) \rangle / (n \langle l_b^2 \rangle)$")
    ax_int.set_title(r"(b) Melt Equilibration & Internal Distance Plateau (Auhl 2003)", pad=8)
    ax_int.legend(loc="lower right", bbox_to_anchor=(0.98, 0.23), fontsize=7.5)

    # ------------------------------------------------------------------
    # Panel (c): Semi-Flexible Stiffening (CosineSquaredAngleForce)
    # ------------------------------------------------------------------
    style_axes(ax_sf)
    k_styles = [
        (0.0, NAVY,   "o", r"$k_{\mathrm{bend}} = 0$ (flexible KG)"),
        (2.0, COBALT, "s", r"$k_{\mathrm{bend}} = 2$ (CosineSquaredAngle)"),
        (4.0, TEAL,   "^", r"$k_{\mathrm{bend}} = 4$"),
        (8.0, AMBER,  "D", r"$k_{\mathrm{bend}} = 8$"),
    ]
    by_k_int: dict[float, list[dict[str, str]]] = {}
    for row in int_semi:
        by_k_int.setdefault(round(float(row["k_bend"]), 1), []).append(row)

    max_y_sf = 1.0
    for kv, col, mk, lbl in k_styles:
        sub = by_k_int.get(kv, [])
        if not sub:
            continue
        nv = np.array([int(r["n"]) for r in sub])
        dv = np.array([float(r["dn_mean"]) for r in sub])
        de = np.array([float(r["dn_sem"]) for r in sub])
        d_frc = np.array([float(r["dn_frc_meas"]) for r in sub])
        d_wlc = np.array([float(r["dn_wlc_int"]) for r in sub])
        max_y_sf = max(max_y_sf, float(np.max(dv + 2 * de)), float(np.max(d_frc)))

        ax_sf.errorbar(
            nv, dv, yerr=2 * de, fmt=mk, color=col,
            markeredgecolor="white", markeredgewidth=0.55,
            markersize=4.8, capsize=2.0, elinewidth=0.95, label=lbl, zorder=5,
        )
        ax_sf.plot(nv, d_frc, color=col, lw=1.6, ls="-", alpha=0.88, zorder=4)
        ax_sf.plot(nv, d_wlc, color=col, lw=1.15, ls="--", alpha=0.65, zorder=3)

    # Legend guide entries for FRC solid vs WLC dashed
    ax_sf.plot([], [], color=SLATE, lw=1.6, ls="-", label=r"Freely Rotating Chain (exact discrete)")
    ax_sf.plot([], [], color=SLATE, lw=1.2, ls="--", label=r"Wormlike Chain (Kratky–Porod)")

    ax_sf.set_xlim(0.5, N_short - 0.3)
    ax_sf.set_ylim(0.9, max_y_sf * 1.12)
    ax_sf.set_xlabel(r"Chemical Separation $n = |i - j|$ (bonds)")
    ax_sf.set_ylabel(r"Internal Distance $\langle R^2(n) \rangle / (n \langle l_b^2 \rangle)$")
    ax_sf.set_title(r"(c) Semi-Flexible Stiffening (CosineSquaredAngleForce, $N=20$)", pad=8)
    ax_sf.legend(loc="upper left", fontsize=7.4, ncol=1)

    # ------------------------------------------------------------------
    # Panel (d): Bond-Vector Autocorrelation C_b(s) + Inset C_19 & l_p vs k_bend
    # ------------------------------------------------------------------
    style_axes(ax_cb)
    by_k_cb: dict[float, list[dict[str, str]]] = {}
    for row in cb_semi:
        by_k_cb.setdefault(round(float(row["k_bend"]), 1), []).append(row)

    for kv, col, mk, _ in k_styles:
        sub = by_k_cb.get(kv, [])
        if not sub:
            continue
        sv = np.array([int(r["s"]) for r in sub])
        cv = np.array([float(r["cb_mean"]) for r in sub])
        ce = np.array([float(r["cb_sem"]) for r in sub])
        srow = next(r for r in semi_sum if abs(float(r["k_bend"]) - kv) < 1e-3)
        lp_int = float(srow["lp_int"])
        mask = (sv <= 12) & (cv > 1.8e-2)
        ax_cb.errorbar(
            sv[mask], cv[mask], yerr=np.minimum(2 * ce[mask], 0.5 * cv[mask]),
            fmt=f"-{mk}", color=col, markeredgecolor="white", markeredgewidth=0.5,
            markersize=4.8, lw=1.8, capsize=2.0,
            label=rf"$k_{{\mathrm{{bend}}}}={kv:.0f}$ ($l_p={lp_int:.2f}\,\sigma$)", zorder=4,
        )

    ax_cb.set_yscale("log")
    ax_cb.set_xlim(-0.3, 9.6)
    ax_cb.set_ylim(1.8e-2, 1.35)
    ax_cb.set_xlabel(r"Bond Separation $s$ (bonds)")
    ax_cb.set_ylabel(r"Bond Autocorrelation $C_b(s) = \langle \hat{\mathbf{b}}_i \cdot \hat{\mathbf{b}}_{i+s} \rangle$")
    ax_cb.set_title(r"(d) Tangent-Vector Decay $C_b(s)$ & Stiffness Scaling", pad=8)
    ax_cb.legend(loc="lower left", fontsize=7.6)

    # Clean upper-right inset: C_19 and l_p/l_b vs k_bend against exact isolated-triplet Boltzmann theory
    ax_ins = inset_axes(
        ax_cb,
        width="100%",
        height="100%",
        bbox_to_anchor=(0.48, 0.57, 0.49, 0.40),
        bbox_transform=ax_cb.transAxes,
        borderpad=0.0,
    )
    ax_ins.set_facecolor("white")
    style_axes(ax_ins)
    kt = np.array([float(r["k_bend"]) for r in th_semi])
    c19_th = np.array([float(r["C19_13"]) for r in th_semi])
    lp_th = np.array([float(r["lp_over_lb_13"]) for r in th_semi])

    km = np.array([float(r["k_bend"]) for r in semi_sum])
    cm = np.array([float(r["C_end_mean"]) for r in semi_sum])
    ce_m = np.array([float(r["C_end_sem"]) for r in semi_sum])
    lpm = np.array([float(r["lp_int"]) / float(r["lb_mean"]) for r in semi_sum])

    ax_ins.plot(kt, c19_th, color=NAVY, lw=1.35, ls="-", label=r"$C_{19}$ (1–3 WCA theory)")
    ax_ins.errorbar(km, cm, yerr=2 * ce_m, fmt="o", color=NAVY, markersize=4.2, capsize=2.0, zorder=5)
    ax_ins.plot(kt, lp_th, color=TEAL, lw=1.35, ls="--", label=r"$l_p / l_b$ (theory)")
    ax_ins.plot(km, lpm, "s", color=TEAL, markersize=4.0, zorder=5)
    ax_ins.set_xlim(-0.4, 8.6)
    ax_ins.set_ylim(0.5, max(float(np.max(c19_th)), float(np.max(cm))) * 1.12)
    ax_ins.set_xlabel(r"$k_{\mathrm{bend}}\ [\varepsilon]$", fontsize=7.8, labelpad=1)
    ax_ins.set_ylabel(r"$C_{19},\ l_p/l_b$", fontsize=7.8, labelpad=1)
    ax_ins.tick_params(labelsize=7.2)
    ax_ins.legend(loc="upper left", fontsize=6.8, handlelength=1.4)

    fig.suptitle(
        rf"Kremer–Grest Polymer Melts ($\rho^* = 0.85,\ T^* = 1.0$): FENE Bond Integrity, Melt Equilibration & Semi-Flexible Stiffening",
        fontsize=12.0, fontweight="bold", color=NAVY, y=0.992,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_reptation_checkpoint(data_dir: Path, out_path: Path) -> None:
    metrics = read_kv(data_dir / "summary_metrics.csv")
    msd_s = read_csv_rows(data_dir / "summary_msd_short.csv")
    msd_e = read_csv_rows(data_dir / "summary_msd_entangled.csv")
    ck_th = read_csv_rows(data_dir / "summary_checkpoint_thermo.csv")
    ck_fr = read_csv_rows(data_dir / "summary_checkpoint_frames.csv")

    N_short = int(metrics["N_short"])
    N_ent = int(metrics["N_ent"])
    tau_e = float(metrics["tau_e"])
    g1_te = float(metrics["g1_tau_e"])
    alpha_e_r = float(metrics["alpha_ent_rouse"])
    alpha_e_rep = float(metrics["alpha_ent_rep"])
    alpha_s_r = float(metrics["alpha_short_rouse"])
    alpha_s_d = float(metrics["alpha_short_diff"])
    t_ckpt = float(metrics["t_ckpt"])
    disk_dr = float(metrics["disk_dr"])
    disk_dv = float(metrics["disk_dv"])
    disk_du = float(metrics["disk_du"])
    live_dU = float(metrics["live_dU"])
    kink_z = float(metrics["boundary_kink_z"])
    dT_z = float(metrics["dT_stage_z"])
    dU_z = float(metrics["dU_stage_z"])

    ts = np.array([float(r["t"]) for r in msd_s])
    g1s = np.array([float(r["g1"]) for r in msd_s])
    g1s_e = np.array([float(r["g1_sem"]) for r in msd_s])
    g2s = np.array([float(r["g2"]) for r in msd_s])
    g3s = np.array([float(r["g3"]) for r in msd_s])
    ns_s = np.array([float(r["g1_over_sqrt_t"]) for r in msd_s])
    als_s = np.array([float(r["alpha_local"]) if r["alpha_local"] != "NaN" else np.nan for r in msd_s])

    te = np.array([float(r["t"]) for r in msd_e])
    g1e = np.array([float(r["g1"]) for r in msd_e])
    g1e_e = np.array([float(r["g1_sem"]) for r in msd_e])
    g2e = np.array([float(r["g2"]) for r in msd_e])
    g3e = np.array([float(r["g3"]) for r in msd_e])
    ns_e = np.array([float(r["g1_over_sqrt_t"]) for r in msd_e])
    als_e = np.array([float(r["alpha_local"]) if r["alpha_local"] != "NaN" else np.nan for r in msd_e])

    fig = plt.figure(figsize=(13.5, 9.8), dpi=300)
    outer = GridSpec(2, 2, figure=fig, hspace=0.31, wspace=0.25)
    ax_msd = fig.add_subplot(outer[0, 0])
    ax_norm = fig.add_subplot(outer[0, 1])
    ax_alp = fig.add_subplot(outer[1, 0])
    gs_ck = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1, 1], hspace=0.14)
    ax_ck_th = fig.add_subplot(gs_ck[0])
    ax_ck_tr = fig.add_subplot(gs_ck[1], sharex=ax_ck_th)

    # ------------------------------------------------------------------
    # Panel (a): g_1(t), g_2(t), g_3(t) Log-Log Across 4.5 Decades
    # ------------------------------------------------------------------
    style_axes(ax_msd)
    ax_msd.plot(te, g1e, color=NAVY, lw=2.3, label=rf"$N={N_ent}$ inner $g_1(t)$ (stitched S1+S2)", zorder=5)
    ax_msd.plot(te, g2e, color=TEAL, lw=1.7, ls="--", label=rf"$N={N_ent}$ COM-frame $g_2(t)$", zorder=4)
    ax_msd.plot(te, g3e, color=COBALT, lw=1.6, ls="-.", label=rf"$N={N_ent}$ chain COM $g_3(t)$", zorder=3)
    ax_msd.plot(ts, g1s, color=AMBER, lw=2.0, label=rf"$N={N_short}$ inner $g_1(t)$ (Rouse)", zorder=5)
    ax_msd.plot(ts, g3s, color=CRIMSON, lw=1.45, ls=":", label=rf"$N={N_short}$ chain COM $g_3(t)$", zorder=3)

    # Reference power-law guides placed cleanly away from curves
    t_r_ref = np.geomspace(45.0, 500.0, 40)
    idx_r = int(np.argmin(np.abs(te - 160.0)))
    ax_msd.plot(t_r_ref, 2.0 * g1e[idx_r] * (t_r_ref / te[idx_r]) ** 0.5, color=SLATE, lw=1.35, ls="--", zorder=2)
    ax_msd.text(105.0, 2.55 * g1e[idx_r] * (105.0 / te[idx_r]) ** 0.5, r"$\propto t^{1/2}$", fontsize=8.3, fontweight="bold", color=SLATE, ha="center")

    t_rep_ref = np.geomspace(3000.0, max(18000.0, float(te[-1])), 40)
    idx_p = int(np.argmin(np.abs(te - 7000.0)))
    ax_msd.plot(t_rep_ref, 1.55 * g1e[idx_p] * (t_rep_ref / te[idx_p]) ** 0.25, color=CRIMSON, lw=1.45, ls="--", zorder=2)
    ax_msd.text(7800.0, 1.92 * g1e[idx_p], r"$\propto t^{1/4}$ (reptation)", fontsize=8.1, fontweight="bold", color=CRIMSON, ha="center")

    t_d_ref = np.geomspace(500.0, 2200.0, 30)
    idx_d = int(np.argmin(np.abs(ts - 1100.0)))
    ax_msd.plot(t_d_ref, 2.2 * g1s[idx_d] * (t_d_ref / ts[idx_d]) ** 1.0, color=AMBER, lw=1.3, ls="--", zorder=2)
    ax_msd.text(720.0, 3.0 * g1s[idx_d] * (720.0 / ts[idx_d]), r"$\propto t^{1}$", fontsize=8.3, fontweight="bold", color="#B45309", ha="right")

    ax_msd.axvline(tau_e, color=CRIMSON, lw=1.0, ls=":", alpha=0.8, zorder=2)
    ax_msd.text(tau_e * 1.14, 0.042, rf"$\tau_e \approx {tau_e:.0f}\,\tau$", fontsize=7.9, color=CRIMSON, fontweight="bold")

    ax_msd.set_xscale("log")
    ax_msd.set_yscale("log")
    ax_msd.set_xlim(max(0.25, float(te[0]) * 0.8), float(te[-1]) * 1.35)
    ax_msd.set_ylim(2.5e-2, max(float(np.max(g1s)), float(np.max(g1e))) * 2.8)
    ax_msd.set_xlabel(r"Lag Time $t / \tau_{\mathrm{LJ}}$")
    ax_msd.set_ylabel(r"Mean-Square Displacement $g_i(t)\ [\sigma^2]$")
    ax_msd.set_title(r"(a) Monomer & COM Dynamics $g_1(t), g_2(t), g_3(t)$ (KG 1990)", pad=8)
    ax_msd.legend(loc="upper left", fontsize=7.3)

    # ------------------------------------------------------------------
    # Panel (b): Rouse-Normalized Crossover Diagnostic g_1(t) / t^(1/2)
    # ------------------------------------------------------------------
    style_axes(ax_norm)
    ms_mask = ts >= 2.0
    me_mask = te >= 2.0
    ax_norm.fill_between(
        ts[ms_mask],
        (g1s[ms_mask] - g1s_e[ms_mask]) / np.sqrt(ts[ms_mask]),
        (g1s[ms_mask] + g1s_e[ms_mask]) / np.sqrt(ts[ms_mask]),
        color=AMBER, alpha=0.18, zorder=2,
    )
    ax_norm.plot(ts[ms_mask], ns_s[ms_mask], color=AMBER, lw=2.2, label=rf"Unentangled $N={N_short}$ (Rouse $\to t^{{+1/2}}$)", zorder=4)

    ax_norm.fill_between(
        te[me_mask],
        (g1e[me_mask] - g1e_e[me_mask]) / np.sqrt(te[me_mask]),
        (g1e[me_mask] + g1e_e[me_mask]) / np.sqrt(te[me_mask]),
        color=NAVY, alpha=0.20, zorder=3,
    )
    ax_norm.plot(te[me_mask], ns_e[me_mask], color=NAVY, lw=2.4, label=rf"Entangled $N={N_ent}$ (Rouse $\to t^{{-1/4}}$ downturn)", zorder=5)

    # Show canonical KG Rouse asymptote A_R intersecting tube-Rouse asymptote A_rep * t^(-1/4) at tau_e
    a_r = g1_te / np.sqrt(tau_e)
    ax_norm.plot([60.0, tau_e * 1.15], [a_r, a_r], color=SLATE, lw=1.25, ls=":", zorder=3)
    t_dn = np.geomspace(max(tau_e * 0.75, 1500.0), float(te[-1]), 35)
    ax_norm.plot(t_dn, a_r * (t_dn / tau_e) ** (-0.25), color=TEAL, lw=1.45, ls="--", zorder=3)
    t_lbl = min(float(te[-1]) * 0.65, max(tau_e * 2.6, 8000.0))
    ax_norm.text(t_lbl, a_r * (t_lbl / tau_e) ** (-0.25) * 1.12,
                 r"$\propto t^{-1/4}$", fontsize=8.4, fontweight="bold", color=TEAL, ha="center")

    ax_norm.axvline(tau_e, color=CRIMSON, lw=1.2, ls="--", alpha=0.85, zorder=2)
    ax_norm.scatter([tau_e], [a_r], color=CRIMSON, s=40, zorder=6, edgecolor="white", linewidth=0.8)
    ax_norm.annotate(
        rf"Crossover $\tau_e \approx {tau_e:.0f}\,\tau$" + "\n" + rf"$g_1(\tau_e) \approx {g1_te:.1f}\,\sigma^2$",
        xy=(tau_e, a_r),
        xytext=(tau_e * 1.18, a_r * 1.56),
        ha="left",
        fontsize=7.9, color=CRIMSON, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0),
    )

    ax_norm.set_xscale("log")
    ax_norm.set_xlim(2.0, float(te[-1]) * 1.35)
    ymax_n = min(float(np.max(ns_s[ms_mask])) * 1.08, a_r * 2.35)
    ax_norm.set_ylim(0.0, max(ymax_n, a_r * 1.95))
    ax_norm.set_xlabel(r"Lag Time $t / \tau_{\mathrm{LJ}}$")
    ax_norm.set_ylabel(r"Rouse-Normalized $g_1(t) / t^{1/2}\ [\sigma^2 \tau^{-1/2}]$")
    ax_norm.set_title(r"(b) Rouse-to-Reptation Crossover Diagnostic $g_1(t)/t^{1/2}$", pad=8)
    ax_norm.legend(loc="upper left", fontsize=7.8)

    # ------------------------------------------------------------------
    # Panel (c): Local Logarithmic Slope alpha(t) = d ln g_1 / d ln t
    # ------------------------------------------------------------------
    style_axes(ax_alp)
    ax_alp.axhspan(0.22, 0.38, color="#FEE2E2", alpha=0.55, zorder=1, label=r"Reptation sub-diffusion ($\alpha \approx 0.25$–$0.36$)")
    ax_alp.axhline(1.00, color=SLATE, lw=1.1, ls=":", zorder=2)
    ax_alp.axhline(0.50, color=TEAL, lw=1.25, ls="--", zorder=2)
    ax_alp.axhline(0.25, color=CRIMSON, lw=1.25, ls="--", zorder=2)
    ax_alp.axvline(tau_e, color=CRIMSON, lw=1.0, ls=":", alpha=0.8, zorder=2)

    ok_s = np.isfinite(als_s) & (ts >= 3.0)
    ok_e = np.isfinite(als_e) & (te >= 3.0)
    ax_alp.plot(ts[ok_s], als_s[ok_s], "-o", color=AMBER, lw=2.0, markersize=3.2,
                label=rf"$N={N_short}$ ($\alpha_R={alpha_s_r:.2f} \to \alpha_D={alpha_s_d:.2f}$)", zorder=4)
    ax_alp.plot(te[ok_e], als_e[ok_e], "-s", color=NAVY, lw=2.2, markersize=3.2,
                label=rf"$N={N_ent}$ ($\alpha_R={alpha_e_r:.2f} \to \alpha_{{\mathrm{{rep}}}}={alpha_e_rep:.2f}$)", zorder=5)

    ax_alp.text(4.0, 1.025, r"Fickian $\alpha = 1$", fontsize=7.9, color=SLATE, fontweight="bold")
    ax_alp.text(4.0, 0.525, r"Rouse $\alpha = 1/2$", fontsize=7.9, color=TEAL, fontweight="bold")
    ax_alp.text(float(te[-1]) * 1.05, 0.268, r"Reptation $\alpha = 1/4$", fontsize=7.9, color=CRIMSON, fontweight="bold", ha="right")
    ax_alp.text(tau_e * 1.12, 1.055, rf"$\tau_e \approx {tau_e:.0f}\,\tau$", fontsize=7.9, color=CRIMSON, fontweight="bold")

    ax_alp.set_xscale("log")
    ax_alp.set_xlim(3.0, float(te[-1]) * 1.20)
    ax_alp.set_ylim(0.15, 1.16)
    ax_alp.set_xlabel(r"Lag Time $t / \tau_{\mathrm{LJ}}$")
    ax_alp.set_ylabel(r"Local Scaling Exponent $\alpha(t) = \mathrm{d}\ln g_1 / \mathrm{d}\ln t$")
    ax_alp.set_title(r"(c) Effective Dynamical Scaling Exponent $\alpha(t)$", pad=8)
    ax_alp.legend(loc="lower left", fontsize=7.5)

    # ------------------------------------------------------------------
    # Panel (d): GSD Checkpoint Restart Continuity Audit (Stage 1 -> Stage 2)
    # ------------------------------------------------------------------
    t_th = np.array([float(r["t"]) for r in ck_th])
    st_th = np.array([int(r["stage"]) for r in ck_th])
    T_th = np.array([float(r["T"]) for r in ck_th])
    U_th = np.array([float(r["U_per_N"]) for r in ck_th])

    # Zoom symmetrically around checkpoint boundary t_ckpt (+/- 3000 tau, or full span in fast mode)
    half_win = min(t_ckpt, 4000.0)
    t_lo, t_hi = t_ckpt - half_win, t_ckpt + half_win

    style_axes(ax_ck_th)
    m1 = (st_th == 1) & (t_th >= t_lo) & (t_th <= t_hi)
    m2 = (st_th == 2) & (t_th >= t_lo) & (t_th <= t_hi)
    ax_ck_th.plot(t_th[m1], T_th[m1], color=NAVY, lw=1.1, alpha=0.85, label="Stage 1 $T^*$")
    ax_ck_th.plot(t_th[m2], T_th[m2], color=TEAL, lw=1.1, alpha=0.85, label="Stage 2 $T^*$")
    ax_ck_th.axvline(t_ckpt, color=CRIMSON, lw=1.5, ls="--", zorder=6)
    ax_ck_th.set_ylabel(r"$T^*$", color=NAVY, fontsize=9.2)
    ax_ck_th.tick_params(axis="y", colors=NAVY, labelsize=8.3)
    ax_ck_th.tick_params(labelbottom=False)
    ax_ck_th.set_ylim(0.955, 1.045)

    ax_u = ax_ck_th.twinx()
    ax_u.spines["top"].set_visible(False)
    ax_u.spines["right"].set_color(COBALT)
    ax_u.plot(t_th[m1], U_th[m1], color=COBALT, lw=1.0, alpha=0.75)
    ax_u.plot(t_th[m2], U_th[m2], color=AMBER, lw=1.0, alpha=0.75)
    ax_u.set_ylabel(r"$U^*/N$", color=COBALT, fontsize=9.2)
    ax_u.tick_params(axis="y", colors=COBALT, labelsize=8.3)
    u_mid = float(np.mean(U_th))
    ax_u.set_ylim(u_mid - 0.25, u_mid + 0.25)
    ax_ck_th.set_title(r"(d) GSD Checkpoint Restart Audit (ParticleSystem.from_gsd)", pad=8)

    ax_ck_th.text(
        0.02, 0.94,
        "Stage 1", transform=ax_ck_th.transAxes, ha="left", va="top",
        fontsize=8.0, fontweight="bold", color=NAVY,
    )
    ax_ck_th.text(
        0.98, 0.94,
        "Stage 2 (from GSD)", transform=ax_ck_th.transAxes, ha="right", va="top",
        fontsize=8.0, fontweight="bold", color=TEAL,
    )

    # Bottom sub-axis: Continuous unwrapped monomer trajectories across t = t_ckpt
    style_axes(ax_ck_tr)
    t_fr = np.array([float(r["t"]) for r in ck_fr])
    u1x = np.array([float(r["u1_x"]) for r in ck_fr])
    u2y = np.array([float(r["u2_y"]) for r in ck_fr])
    u3z = np.array([float(r["u3_z"]) for r in ck_fr])
    mf = (t_fr >= t_lo) & (t_fr <= t_hi)

    ax_ck_tr.plot(t_fr[mf], u1x[mf], color=NAVY, lw=1.45, label=r"Bead $b_1$: $\Delta x_{\mathrm{unwrap}}$")
    ax_ck_tr.plot(t_fr[mf], u2y[mf], color=TEAL, lw=1.45, label=r"Bead $b_2$: $\Delta y_{\mathrm{unwrap}}$")
    ax_ck_tr.plot(t_fr[mf], u3z[mf], color=AMBER, lw=1.45, label=r"Bead $b_3$: $\Delta z_{\mathrm{unwrap}}$")
    ax_ck_tr.axvline(t_ckpt, color=CRIMSON, lw=1.5, ls="--", zorder=6)
    ax_ck_tr.scatter([t_ckpt], [0.0], color=CRIMSON, s=36, zorder=7, edgecolor="white", linewidth=0.7)

    ax_ck_tr.set_xlim(t_lo, t_hi)
    tr_min = float(min(np.min(u1x[mf]), np.min(u2y[mf]), np.min(u3z[mf])))
    tr_max = float(max(np.max(u1x[mf]), np.max(u2y[mf]), np.max(u3z[mf])))
    tr_span = max(tr_max - tr_min, 2.0)
    ax_ck_tr.set_ylim(tr_min - 0.50 * tr_span, tr_max + 0.16 * tr_span)
    ax_ck_tr.set_xlabel(r"Simulation Time $t / \tau_{\mathrm{LJ}}$ (restart at $t_{\mathrm{ckpt}}$)")
    ax_ck_tr.set_ylabel(r"$r_{\mathrm{u}}(t) - r_{\mathrm{u}}(t_{\mathrm{ckpt}})\ [\sigma]$", fontsize=8.8)
    ax_ck_tr.legend(loc="lower left", fontsize=6.9, ncol=1, handlelength=1.4)

    audit_txt = (
        f"max|Δr| = {disk_dr:.1e}, max|Δv| = {disk_dv:.1e}\n"
        f"max|Δr_u| = {disk_du:.1e}, |ΔU/N| = {live_dU:.1e}\n"
        f"Stage 1→2: ΔT={dT_z:.2f}σ, ΔU={dU_z:.2f}σ, kink={kink_z:.2f}σ"
    )
    ax_ck_tr.text(
        0.98, 0.05, audit_txt,
        transform=ax_ck_tr.transAxes, ha="right", va="bottom",
        fontsize=6.9, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
    )

    fig.suptitle(
        rf"Rouse-to-Reptation Dynamical Crossover ($N={N_short}$ vs. $N={N_ent}$) & Zero-Drift GSD Checkpoint Restart Continuity",
        fontsize=12.0, fontweight="bold", color=NAVY, y=0.992,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent.parent

    parser = argparse.ArgumentParser(description="Generate Tutorial T12 publication figures.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=script_dir / "out",
        help="Directory containing analyze.jl summary CSVs",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "docs" / "src" / "assets" / "tutorials",
        help="Output directory for 300-DPI PNG figures",
    )
    args = parser.parse_args()

    configure_style()
    fig1 = args.out_dir / "t12_conformation_stiffness.png"
    fig2 = args.out_dir / "t12_reptation_checkpoint.png"

    plot_conformation_stiffness(args.data_dir, fig1)
    plot_reptation_checkpoint(args.data_dir, fig2)
    print(f"Wrote {fig1}")
    print(f"Wrote {fig2}")


if __name__ == "__main__":
    main()
