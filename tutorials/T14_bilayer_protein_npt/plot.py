#!/usr/bin/env python3
"""Generate publication-grade 300-DPI figures for Tutorial T14
(Anisotropic Bilayer Membranes + LJPME & Solvated α-Helix 4 fs HMR).

Reads simulation and summary CSVs produced by
`tutorials/T14_bilayer_protein_npt/{run.jl,analyze.jl}` and writes:
  - docs/src/assets/tutorials/t14_bilayer_ljpme_npt.png
  - docs/src/assets/tutorials/t14_protein_hmr_restart.png

Usage:
  python3 tutorials/T14_bilayer_protein_npt/plot.py
  python3 tutorials/T14_bilayer_protein_npt/plot.py --data-dir /path/to/out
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
            "font.size": 10.0,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.1,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 7.9,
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


def moving_average(y: np.ndarray, win: int) -> np.ndarray:
    if win <= 1 or len(y) < win:
        return y
    kernel = np.ones(win, dtype=float) / win
    pad_l = win // 2
    pad_r = win - 1 - pad_l
    yp = np.pad(y, (pad_l, pad_r), mode="edge")
    return np.convolve(yp, kernel, mode="valid")


def plot_bilayer_figure(data_dir: Path, out_path: Path) -> None:
    summary = {r["run_id"]: r for r in read_csv_rows(data_dir / "summary_bilayer.csv")}
    metrics = read_kv(data_dir / "summary_metrics.csv")
    scd_rows = read_csv_rows(data_dir / "bilayer_scd.csv")

    series = {}
    for rid in ("bilayer_trunc_rc09", "bilayer_trunc_rc12", "bilayer_ljpme_rc09", "bilayer_ljpme_rc11"):
        rows = read_csv_rows(data_dir / f"bilayer_series_{rid}.csv")
        series[rid] = {
            "stage": np.array([int(r["stage"]) for r in rows]),
            "t_ns": np.array([float(r["time_ps"]) * 1e-3 for r in rows]),
            "AL": np.array([float(r["A_L_nm2"]) for r in rows]),
            "DHH": np.array([float(r["D_HH_nm"]) for r in rows]),
            "Lx": np.array([float(r["Lx_nm"]) for r in rows]),
            "Ly": np.array([float(r["Ly_nm"]) for r in rows]),
            "Lz": np.array([float(r["Lz_nm"]) for r in rows]),
            "T": np.array([float(r["T_K"]) for r in rows]),
        }

    prof_lp = read_csv_rows(data_dir / "bilayer_profile_bilayer_ljpme_rc09.csv")
    prof_tr = read_csv_rows(data_dir / "bilayer_profile_bilayer_trunc_rc09.csv")

    t_ckpt_ns = float(metrics["bilayer_ckpt_time_ps"]) * 1e-3
    exp_pct = float(metrics["bilayer_AL_expand_09_pct"])
    exp_z = float(metrics["bilayer_AL_expand_09_z"])
    invar_z = float(metrics["bilayer_AL_ljpme_invar_z"])
    b_dr = float(metrics["bilayer_ckpt_dr"])
    b_rel_du = float(metrics["bilayer_ckpt_rel_dU"])

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.8), dpi=300)
    fig.subplots_adjust(hspace=0.32, wspace=0.26)
    ax_ts, ax_bar = axes[0]
    ax_prof, ax_scd = axes[1]

    # ------------------------------------------------------------------
    # Panel (a): Area per Lipid A_L(t) & GSD Checkpoint Restart Continuity
    # ------------------------------------------------------------------
    style_axes(ax_ts)
    sm_win = max(1, len(series["bilayer_ljpme_rc09"]["AL"]) // 60)

    s_t09 = series["bilayer_trunc_rc09"]
    s_t12 = series["bilayer_trunc_rc12"]
    s_lp9 = series["bilayer_ljpme_rc09"]
    s_lp11 = series["bilayer_ljpme_rc11"]

    ax_ts.plot(s_t09["t_ns"], s_t09["AL"], color=CRIMSON, lw=0.6, alpha=0.22, zorder=2)
    ax_ts.plot(s_t09["t_ns"], moving_average(s_t09["AL"], sm_win), color=CRIMSON, lw=2.0,
               label=r"Truncated LJ ($r_c = 0.90\ \mathrm{nm}$)", zorder=4)

    ax_ts.plot(s_t12["t_ns"], s_t12["AL"], color=AMBER, lw=0.6, alpha=0.22, zorder=2)
    ax_ts.plot(s_t12["t_ns"], moving_average(s_t12["AL"], sm_win), color=AMBER, lw=1.9,
               label=r"Truncated LJ ($r_c = 1.20\ \mathrm{nm}$)", zorder=4)

    ax_ts.plot(s_lp11["t_ns"], s_lp11["AL"], color=COBALT, lw=0.6, alpha=0.20, zorder=2)
    ax_ts.plot(s_lp11["t_ns"], moving_average(s_lp11["AL"], sm_win), color=COBALT, lw=1.8, ls="--",
               label=r"Dual-Mesh DispersionESP ($r_c = 1.10\ \mathrm{nm}$)", zorder=5)

    m1 = s_lp9["stage"] == 1
    m2 = s_lp9["stage"] == 2
    ax_ts.plot(s_lp9["t_ns"][m1], s_lp9["AL"][m1], color=NAVY, lw=0.65, alpha=0.22, zorder=2)
    ax_ts.plot(s_lp9["t_ns"][m1], moving_average(s_lp9["AL"][m1], sm_win), color=NAVY, lw=2.2,
               label=r"DispersionESP ($0.90\ \mathrm{nm}$, Stage 1)", zorder=6)
    ax_ts.plot(s_lp9["t_ns"][m2], s_lp9["AL"][m2], color=TEAL, lw=0.65, alpha=0.22, zorder=2)
    ax_ts.plot(s_lp9["t_ns"][m2], moving_average(s_lp9["AL"][m2], sm_win), color=TEAL, lw=2.2,
               label=r"DispersionESP ($0.90\ \mathrm{nm}$, Stage 2 from GSD)", zorder=6)

    ax_ts.axvline(t_ckpt_ns, color=SLATE, lw=1.35, ls=":", zorder=7)
    al_all = np.concatenate([s_t09["AL"], s_t12["AL"], s_lp9["AL"], s_lp11["AL"]])
    ylo = float(np.percentile(al_all, 1)) - 0.025
    yhi = float(np.percentile(al_all, 99)) + 0.045
    ax_ts.set_ylim(ylo, yhi)
    ax_ts.set_xlim(0.0, float(s_lp9["t_ns"][-1]) * 1.01)

    ax_ts.text(
        t_ckpt_ns + 0.015 * float(s_lp9["t_ns"][-1]),
        ylo + 0.05 * (yhi - ylo),
        f"GSD restart\n(dr={b_dr:.0e}, |ΔU/U|={b_rel_du:.1e})",
        fontsize=7.3, color=SLATE, fontweight="bold", ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7),
    )

    ax_ts.set_xlabel(r"Production Time $t\ [\mathrm{ns}]$")
    ax_ts.set_ylabel(r"Area per Lipid $A_L = L_x L_y / N_{\mathrm{leaflet}}\ [\mathrm{nm}^2]$")
    ax_ts.set_title(r"(a) Semiisotropic NPT Area per Lipid $A_L(t)$ & GSD Restart", pad=8)
    ax_ts.legend(loc="upper right", fontsize=7.2, ncol=1)

    # ------------------------------------------------------------------
    # Panel (b): Wennberg (2013) A_L Expansion & D_HH Thinning Summary
    # ------------------------------------------------------------------
    style_axes(ax_bar)
    order_ids = ["bilayer_trunc_rc09", "bilayer_trunc_rc12", "bilayer_ljpme_rc09", "bilayer_ljpme_rc11"]
    xlabels = [
        "Trunc. LJ\n(0.90 nm)",
        "Trunc. LJ\n(1.20 nm)",
        "DispersionESP\n(0.90 nm)",
        "DispersionESP\n(1.10 nm)",
    ]
    colors_b = [CRIMSON, AMBER, NAVY, COBALT]
    x = np.arange(len(order_ids))

    al_m = np.array([float(summary[k]["A_L_mean"]) for k in order_ids])
    al_e = np.array([float(summary[k]["A_L_sem"]) for k in order_ids])
    dhh_m = np.array([float(summary[k]["D_HH_mean"]) for k in order_ids])
    dhh_e = np.array([float(summary[k]["D_HH_sem"]) for k in order_ids])

    bars = ax_bar.bar(
        x - 0.16, al_m, width=0.32, color=colors_b, alpha=0.88, edgecolor=NAVY, linewidth=0.7,
        yerr=2 * al_e, capsize=3.5, error_kw=dict(ecolor="#1E293B", lw=1.1),
        label=r"Area per lipid $A_L$ ($\pm 2\,$SEM)", zorder=3,
    )
    ax_bar.axhline(al_m[2], color=NAVY, lw=1.1, ls="--", alpha=0.55, zorder=2)

    al_min_b = float(np.min(al_m - 2 * al_e))
    al_max_b = float(np.max(al_m + 2 * al_e))
    al_span = max(al_max_b - al_min_b, 0.05)
    ax_bar.set_ylim(al_min_b - 0.45 * al_span, al_max_b + 0.72 * al_span)
    ax_bar.set_ylabel(r"Area per Lipid $A_L\ [\mathrm{nm}^2]$", color=NAVY)
    ax_bar.tick_params(axis="y", colors=NAVY)

    # Value labels above bars (white halo prevents dashed reference line crossing through digits)
    for bi, (xv, mv, ev) in enumerate(zip(x - 0.16, al_m, al_e)):
        ax_bar.text(xv, mv + 2 * ev + 0.04 * al_span, f"{mv:.3f}", ha="center", va="bottom",
                    fontsize=7.8, fontweight="bold", color=colors_b[bi], zorder=7,
                    bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.88))

    ax_dhh = ax_bar.twinx()
    ax_dhh.spines["top"].set_visible(False)
    ax_dhh.spines["right"].set_color(TEAL)
    ax_dhh.errorbar(
        x + 0.18, dhh_m, yerr=2 * dhh_e, fmt="D-", color=TEAL, markersize=6.0,
        markeredgecolor="white", markeredgewidth=0.7, lw=1.7, capsize=3.2,
        label=r"Headgroup thickness $D_{HH}$ ($\pm 2\,$SEM)", zorder=5,
    )
    d_min_b = float(np.min(dhh_m - 2 * dhh_e))
    d_max_b = float(np.max(dhh_m + 2 * dhh_e))
    d_span = max(d_max_b - d_min_b, 0.08)
    ax_dhh.set_ylim(d_min_b - 0.65 * d_span, d_max_b + 0.65 * d_span)
    ax_dhh.set_ylabel(r"Bilayer Thickness $D_{HH}\ [\mathrm{nm}]$", color=TEAL)
    ax_dhh.tick_params(axis="y", colors=TEAL)

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(xlabels, fontsize=8.5)
    ax_bar.set_title(r"(b) Cutoff Sensitivity: $A_L$ Expansion & Thickness $D_{HH}$ (Wennberg 2013)", pad=8)

    invar_pct = 100.0 * abs(al_m[2] - al_m[3]) / al_m[2]
    d_tr_lp = al_m[0] - al_m[2]
    e_tr_lp = float(np.hypot(al_e[0], al_e[2]))
    d_lp_lp = al_m[2] - al_m[3]
    e_lp_lp = float(np.hypot(al_e[2], al_e[3]))
    callout = (
        f"Trunc. 0.90 vs. LJPME:\n"
        f"  ΔA_L = {d_tr_lp:+.4f} ± {e_tr_lp:.4f} nm² (+{exp_pct:.1f}%)\n"
        f"LJPME 0.90 vs. 1.10 nm:\n"
        f"  ΔA_L = {d_lp_lp:+.4f} ± {e_lp_lp:.4f} nm² ({invar_pct:.1f}%)"
    )
    ax_bar.text(
        0.97, 0.96, callout, transform=ax_bar.transAxes, ha="right", va="top",
        fontsize=7.6, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
    )

    h1, l1 = ax_bar.get_legend_handles_labels()
    h2, l2 = ax_dhh.get_legend_handles_labels()
    ax_bar.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.4)

    # ------------------------------------------------------------------
    # Panel (c): Component Transmembrane Density Profiles rho(z)
    # ------------------------------------------------------------------
    style_axes(ax_prof)
    z_lp = np.array([float(r["z_nm"]) for r in prof_lp])
    rw_lp = np.array([float(r["rho_water_nm3"]) for r in prof_lp])
    rpo_lp = np.array([float(r["rho_PO_nm3"]) for r in prof_lp])
    rnc_lp = np.array([float(r["rho_NC_nm3"]) for r in prof_lp])
    rt_lp = np.array([float(r["rho_tail_nm3"]) for r in prof_lp])

    z_tr = np.array([float(r["z_nm"]) for r in prof_tr])
    rw_tr = np.array([float(r["rho_water_nm3"]) for r in prof_tr])
    rpo_tr = np.array([float(r["rho_PO_nm3"]) for r in prof_tr])
    rt_tr = np.array([float(r["rho_tail_nm3"]) for r in prof_tr])

    # Scale PO & NC by 5x for visual legibility alongside bulk water (~33 nm^-3) and CH2 tails (~30 nm^-3)
    ax_prof.fill_between(z_lp, 0.0, rw_lp, color=COBALT, alpha=0.10, zorder=1)
    ax_prof.fill_between(z_lp, 0.0, rt_lp, color=AMBER, alpha=0.12, zorder=1)

    ax_prof.plot(z_lp, rw_lp, color=COBALT, lw=2.1, label=r"Water $\mathrm{O_W}$ (LJPME 0.90)", zorder=4)
    ax_prof.plot(z_tr, rw_tr, color=COBALT, lw=1.4, ls="--", alpha=0.85, label=r"Water $\mathrm{O_W}$ (Trunc. 0.90)", zorder=3)

    ax_prof.plot(z_lp, rt_lp, color=AMBER, lw=2.1, label=r"Hydrocarbon tails $\mathrm{CH_2/CH_3}$ (LJPME)", zorder=4)
    ax_prof.plot(z_tr, rt_tr, color=CRIMSON, lw=1.4, ls="--", alpha=0.85, label=r"Hydrocarbon tails (Trunc. 0.90)", zorder=3)

    ax_prof.plot(z_lp, 5.0 * rpo_lp, color=NAVY, lw=2.1, label=r"Phosphate $\mathrm{PO}_4^-\times 5$ (LJPME)", zorder=5)
    ax_prof.plot(z_tr, 5.0 * rpo_tr, color=NAVY, lw=1.4, ls=":", alpha=0.85, label=r"Phosphate $\mathrm{PO}_4^-\times 5$ (Trunc.)", zorder=4)
    ax_prof.plot(z_lp, 5.0 * rnc_lp, color=TEAL, lw=1.8, label=r"Choline $\mathrm{N(CH_3)_3^+}\times 5$ (LJPME)", zorder=5)

    dhh_lp = float(summary["bilayer_ljpme_rc09"]["D_HH_mean"])
    dhh_tr = float(summary["bilayer_trunc_rc09"]["D_HH_mean"])
    y_data_max = max(float(np.max(rw_lp)), float(np.max(rt_lp)), float(np.max(5.0 * rpo_lp)))
    ytop_p = y_data_max * 1.46
    ax_prof.annotate(
        "", xy=(-0.5 * dhh_lp, y_data_max * 1.06), xytext=(0.5 * dhh_lp, y_data_max * 1.06),
        arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.35),
    )
    ax_prof.text(0.0, y_data_max * 1.08, rf"$D_{{HH}} = {dhh_lp:.2f}\ \mathrm{{nm}}$ (LJPME) vs. ${dhh_tr:.2f}\ \mathrm{{nm}}$ (Trunc.)",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=NAVY)

    ax_prof.set_xlim(-3.20, 3.20)
    ax_prof.set_ylim(0.0, ytop_p)
    ax_prof.set_xlabel(r"Distance from Bilayer Midplane $z\ [\mathrm{nm}]$")
    ax_prof.set_ylabel(r"Number Density $\rho(z)\ [\mathrm{nm}^{-3}]$")
    ax_prof.set_title(r"(c) Transmembrane Density Profile $\rho(z)$: Hydration & Core Packing", pad=8)
    ax_prof.legend(loc="upper center", ncol=2, fontsize=6.4, columnspacing=0.9, handlelength=1.6)

    # ------------------------------------------------------------------
    # Panel (d): Tail Segmental Order -S_CD(k) + Semiisotropic Box Inset
    # ------------------------------------------------------------------
    style_axes(ax_scd)
    by_id_scd: dict[str, list[dict[str, str]]] = {}
    for row in scd_rows:
        by_id_scd.setdefault(row["run_id"], []).append(row)

    styles_scd = [
        ("bilayer_ljpme_rc09", NAVY,    "o", "-",  r"DispersionESP ($0.90\ \mathrm{nm}$)"),
        ("bilayer_ljpme_rc11", COBALT,  "s", "--", r"DispersionESP ($1.10\ \mathrm{nm}$)"),
        ("bilayer_trunc_rc12", AMBER,   "^", "-.", r"Truncated LJ ($1.20\ \mathrm{nm}$)"),
        ("bilayer_trunc_rc09", CRIMSON, "D", ":",  r"Truncated LJ ($0.90\ \mathrm{nm}$)"),
    ]
    ymax_s = 0.05
    ymin_s = 0.50
    max_ck = 11
    for rid, col, mk, ls, lbl in styles_scd:
        sub = sorted(by_id_scd[rid], key=lambda r: int(r["carbon_idx"]))
        ck = np.array([int(r["carbon_idx"]) for r in sub])
        sm = np.array([float(r["S_CD_mean"]) for r in sub])
        se = np.array([float(r["S_CD_sem"]) for r in sub])
        max_ck = max(max_ck, int(np.max(ck)))
        ymax_s = max(ymax_s, float(np.max(sm + 2 * se)))
        ymin_s = min(ymin_s, float(np.min(sm - 2 * se)))
        ax_scd.errorbar(
            ck, sm, yerr=2 * se, fmt=f"{mk}{ls}", color=col,
            markeredgecolor="white", markeredgewidth=0.55,
            markersize=5.0, lw=1.9, capsize=2.5, label=lbl, zorder=4,
        )

    ax_scd.set_xlim(1.6, max_ck + 0.4)
    ax_scd.set_xticks(range(2, max_ck + 1))
    ax_scd.set_xticklabels([f"C{k}" for k in range(2, max_ck + 1)], fontsize=8.0)
    ax_scd.set_ylim(max(0.0, ymin_s - 0.04), ymax_s * 1.24)
    ax_scd.set_xlabel(r"Acyl Tail Carbon Index $k$ (Hybrid UA-DMPC $\mathrm{C}_{14}$)")
    ax_scd.set_ylabel(r"Deuterium Order Parameter $-S_{\mathrm{CD}}(k)$")
    ax_scd.set_title(r"(d) Acyl Chain Order $-S_{\mathrm{CD}}(k)$ & Semiisotropic Box Breathing", pad=8)
    ax_scd.legend(loc="upper right", fontsize=7.5)

    # Clean lower-left inset: Semiisotropic box breathing (ΔLx/Lx == ΔLy/Ly vs ΔLz/Lz)
    ax_ins = inset_axes(
        ax_scd, width="100%", height="100%",
        bbox_to_anchor=(0.09, 0.11, 0.44, 0.36),
        bbox_transform=ax_scd.transAxes, borderpad=0.0,
    )
    ax_ins.set_facecolor("white")
    style_axes(ax_ins)
    t_lp = s_lp9["t_ns"]
    dlx = 100.0 * (s_lp9["Lx"] / np.mean(s_lp9["Lx"]) - 1.0)
    dlz = 100.0 * (s_lp9["Lz"] / np.mean(s_lp9["Lz"]) - 1.0)
    ax_ins.plot(t_lp, dlx, color=NAVY, lw=1.1, label=r"$L_x = L_y$")
    ax_ins.plot(t_lp, dlz, color=TEAL, lw=1.1, alpha=0.88, label=r"$L_z$")
    ax_ins.axvline(t_ckpt_ns, color=SLATE, lw=0.9, ls=":")
    ax_ins.set_xlabel(r"$t\ [\mathrm{ns}]$", fontsize=7.4, labelpad=1)
    ax_ins.set_ylabel(r"$\Delta L / \langle L \rangle\ [\%]$", fontsize=7.4, labelpad=1)
    ax_ins.tick_params(labelsize=6.8)
    ax_ins.legend(loc="upper right", fontsize=6.6, handlelength=1.2, ncol=2)

    fig.suptitle(
        r"Part A: Hydrated Hybrid UA-DMPC Lipid Bilayer under Semiisotropic MC NPT ($323\ \mathrm{K},\ 1\ \mathrm{bar}$) — Truncated LJ vs. Dual-Mesh DispersionESP",
        fontsize=11.4, fontweight="bold", color=NAVY, y=0.992,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_protein_figure(data_dir: Path, out_path: Path) -> None:
    summary = {r["run_id"]: r for r in read_csv_rows(data_dir / "summary_helix.csv")}
    metrics = read_kv(data_dir / "summary_metrics.csv")
    hb_rows = read_csv_rows(data_dir / "helix_hbonds.csv")

    s2_raw = read_csv_rows(data_dir / "helix_series_helix_2fs_std.csv")
    s4_raw = read_csv_rows(data_dir / "helix_series_helix_4fs_hmr.csv")
    rama4 = read_csv_rows(data_dir / "helix_rama_helix_4fs_hmr.csv")

    def parse_hser(rows):
        return {
            "stage": np.array([int(r["stage"]) for r in rows]),
            "t_ns": np.array([float(r["time_ps"]) * 1e-3 for r in rows]),
            "T": np.array([float(r["T_K"]) for r in rows]),
            "rho": np.array([float(r["rho_gcm3"]) for r in rows]),
            "rmsd": np.array([float(r["rmsd_bb_nm"]) for r in rows]),
            "hb": np.array([float(r["hbond_frac"]) for r in rows]),
            "hel": np.array([float(r["helix_frac"]) for r in rows]),
            "dOH": np.array([float(r["max_dOH_nm"]) for r in rows]),
            "dXH": np.array([float(r["max_dXH_nm"]) for r in rows]),
        }

    s2 = parse_hser(s2_raw)
    s4 = parse_hser(s4_raw)

    t_ckpt_ns = float(metrics["helix_ckpt_time_ps"]) * 1e-3
    speedup = float(metrics["helix_hmr_speedup"])
    nsd_2 = float(metrics["helix_2fs_ns_day"])
    nsd_4 = float(metrics["helix_4fs_ns_day"])
    h_dr = float(metrics["helix_ckpt_dr"])
    h_rel_du = float(metrics["helix_ckpt_rel_dU"])

    fig = plt.figure(figsize=(13.6, 9.8), dpi=300)
    outer = GridSpec(2, 2, figure=fig, hspace=0.33, wspace=0.25)
    ax_rms = fig.add_subplot(outer[0, 0])
    ax_hb = fig.add_subplot(outer[0, 1])
    gs_c = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1, 0], hspace=0.16)
    ax_th = fig.add_subplot(gs_c[0])
    ax_con = fig.add_subplot(gs_c[1], sharex=ax_th)
    ax_spd = fig.add_subplot(outer[1, 1])

    # ------------------------------------------------------------------
    # Panel (a): Backbone Heavy-Atom RMSD(t) — 2 fs std vs 4 fs HMR + GSD Restart
    # ------------------------------------------------------------------
    style_axes(ax_rms)
    sm_w = max(1, len(s4["rmsd"]) // 80)

    ax_rms.axhspan(0.0, 0.20, color="#CCFBF1", alpha=0.35, zorder=1, label=r"Folded $\alpha$-helix regime ($< 0.20\ \mathrm{nm}$)")
    ax_rms.plot(s2["t_ns"], s2["rmsd"], color=NAVY, lw=0.6, alpha=0.24, zorder=2)
    ax_rms.plot(s2["t_ns"], moving_average(s2["rmsd"], sm_w), color=NAVY, lw=2.0,
                label=rf"2 fs Standard ($\langle\mathrm{{RMSD}}\rangle = {float(summary['helix_2fs_std']['rmsd_mean_nm']):.3f}\ \mathrm{{nm}}$)", zorder=4)

    m1 = s4["stage"] == 1
    m2 = s4["stage"] == 2
    ax_rms.plot(s4["t_ns"][m1], s4["rmsd"][m1], color=TEAL, lw=0.65, alpha=0.25, zorder=2)
    ax_rms.plot(s4["t_ns"][m1], moving_average(s4["rmsd"][m1], sm_w), color=TEAL, lw=2.1,
                label=r"4 fs HMR Stage 1 ($m_{\mathrm{H}} = 3.024\ \mathrm{u}$)", zorder=5)
    ax_rms.plot(s4["t_ns"][m2], s4["rmsd"][m2], color=COBALT, lw=0.65, alpha=0.25, zorder=2)
    ax_rms.plot(s4["t_ns"][m2], moving_average(s4["rmsd"][m2], sm_w), color=COBALT, lw=2.1,
                label=r"4 fs HMR Stage 2 (restarted from GSD)", zorder=5)

    ax_rms.axvline(t_ckpt_ns, color=CRIMSON, lw=1.4, ls="--", zorder=6)
    ymax_r = max(0.24, float(np.max(np.concatenate([s2["rmsd"], s4["rmsd"]]))) * 1.32)
    ax_rms.set_ylim(0.0, ymax_r)
    ax_rms.set_xlim(0.0, float(s4["t_ns"][-1]) * 1.01)

    ax_rms.text(
        t_ckpt_ns + 0.02 * float(s4["t_ns"][-1]), ymax_r * 0.94,
        f"GSD restart (t = {t_ckpt_ns:.2f} ns)\ndr={h_dr:.0e}, |ΔU/U|={h_rel_du:.1e}",
        fontsize=7.3, color=CRIMSON, fontweight="bold", ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF1F2", edgecolor="#FECDD3", lw=0.7),
    )

    ax_rms.set_xlabel(r"Production Time $t\ [\mathrm{ns}]$")
    ax_rms.set_ylabel(r"Backbone Heavy-Atom RMSD $[\mathrm{nm}]$")
    ax_rms.set_title(r"(a) $\alpha$-Helix Kinetic Persistence (Ace–Ala$_{12}$–Nme): 2 fs vs. 4 fs HMR", pad=8)
    ax_rms.legend(loc="upper left", fontsize=7.2)

    # ------------------------------------------------------------------
    # Panel (b): Native (i, i+4) H-Bond Occupancy & Ramachandran Inset
    # ------------------------------------------------------------------
    style_axes(ax_hb)
    hb2 = sorted([r for r in hb_rows if r["run_id"] == "helix_2fs_std"], key=lambda r: int(r["hbond_idx"]))
    hb4 = sorted([r for r in hb_rows if r["run_id"] == "helix_4fs_hmr"], key=lambda r: int(r["hbond_idx"]))
    idx_hb = np.array([int(r["hbond_idx"]) for r in hb2])
    occ2 = np.array([100.0 * float(r["occ_mean"]) for r in hb2])
    err2 = np.array([100.0 * float(r["occ_sem"]) for r in hb2])
    occ4 = np.array([100.0 * float(r["occ_mean"]) for r in hb4])
    err4 = np.array([100.0 * float(r["occ_sem"]) for r in hb4])

    w = 0.36
    ax_hb.bar(idx_hb - w / 2, occ2, width=w, color=NAVY, alpha=0.88, yerr=2 * err2, capsize=2.2,
              error_kw=dict(ecolor="#1E293B", lw=0.9), label=r"2 fs Standard", zorder=3)
    ax_hb.bar(idx_hb + w / 2, occ4, width=w, color=TEAL, alpha=0.88, yerr=2 * err4, capsize=2.2,
              error_kw=dict(ecolor="#1E293B", lw=0.9), label=r"4 fs HMR (S1 + S2)", zorder=3)

    ax_hb.set_xlim(0.3, 10.7)
    ax_hb.set_ylim(0.0, 188.0)
    ax_hb.set_yticks([0, 20, 40, 60, 80, 100])
    ax_hb.set_xticks(idx_hb)
    ax_hb.set_xticklabels([f"{k}→{k+4}" for k in range(0, 10)], fontsize=7.7, rotation=20)
    ax_hb.set_xlabel(r"Native $\alpha$-Helix $(i \to i+4)$ Backbone H-Bond Pair")
    ax_hb.set_ylabel(r"H-Bond Occupancy $[\%]$")
    ax_hb.set_title(r"(b) Native $(i, i+4)$ H-Bonds & Ramachandran $(\phi, \psi)$ Basin", pad=8)
    ax_hb.legend(loc="upper left", fontsize=7.6)

    # Upper-right Ramachandran inset cleanly above 100% with crisp margin above all error bars
    ax_ram = inset_axes(
        ax_hb, width="100%", height="100%",
        bbox_to_anchor=(0.57, 0.64, 0.41, 0.34),
        bbox_transform=ax_hb.transAxes, borderpad=0.0,
    )
    ax_ram.set_facecolor("white")
    style_axes(ax_ram)
    phi_v = np.array([float(r["phi_deg"]) for r in rama4])
    psi_v = np.array([float(r["psi_deg"]) for r in rama4])
    ax_ram.add_patch(plt.Rectangle((-105, -80), 80, 80, facecolor="#CCFBF1", edgecolor=TEAL, lw=0.8, alpha=0.55, zorder=1))
    ax_ram.scatter(phi_v, psi_v, s=3.5, color=NAVY, alpha=0.28, edgecolors="none", zorder=3)
    ax_ram.scatter([-57.0], [-47.0], s=26, color=CRIMSON, marker="*", zorder=5, label=r"Ideal $\alpha$")
    ax_ram.set_xlim(-180, 60)
    ax_ram.set_ylim(-120, 120)
    ax_ram.set_xticks([-150, -60, 30])
    ax_ram.set_yticks([-90, 0, 90])
    ax_ram.set_xlabel(r"$\phi\ [^\circ]$", fontsize=7.0, labelpad=0.5)
    ax_ram.set_ylabel(r"$\psi\ [^\circ]$", fontsize=7.0, labelpad=0.5)
    ax_ram.tick_params(labelsize=6.4)
    ax_ram.text(-105, 86, rf"$f_\alpha = {100*float(summary['helix_4fs_hmr']['helix_mean']):.1f}\%$",
                fontsize=6.8, fontweight="bold", color=NAVY)

    # ------------------------------------------------------------------
    # Panel (c): Thermodynamic Continuity (T, rho) & Holonomic Constraint Errors
    # ------------------------------------------------------------------
    style_axes(ax_th)
    ax_th.plot(s4["t_ns"][m1], s4["T"][m1], color=NAVY, lw=0.95, alpha=0.82, label=r"$T_{\mathrm{full}}$ (S1)")
    ax_th.plot(s4["t_ns"][m2], s4["T"][m2], color=TEAL, lw=0.95, alpha=0.82, label=r"$T_{\mathrm{full}}$ (S2)")
    ax_th.axhline(float(summary["helix_2fs_std"]["T_K_mean"]), color=SLATE, lw=1.0, ls=":", zorder=2)
    ax_th.axvline(t_ckpt_ns, color=CRIMSON, lw=1.35, ls="--", zorder=5)
    ax_th.set_ylabel(r"$T_{\mathrm{full}}\ [\mathrm{K}]$", color=NAVY, fontsize=9.2)
    ax_th.tick_params(axis="y", colors=NAVY, labelsize=8.3)
    ax_th.tick_params(labelbottom=False)
    ax_th.set_ylim(280.0, 320.0)

    ax_rho = ax_th.twinx()
    ax_rho.spines["top"].set_visible(False)
    ax_rho.spines["right"].set_color(AMBER)
    ax_rho.plot(s4["t_ns"][m1], s4["rho"][m1], color=AMBER, lw=0.90, alpha=0.72, label=r"$\rho$ (S1)")
    ax_rho.plot(s4["t_ns"][m2], s4["rho"][m2], color=COBALT, lw=0.90, alpha=0.72, label=r"$\rho$ (S2)")
    ax_rho.set_ylabel(r"$\rho\ [\mathrm{g/cm}^3]$", color=AMBER, fontsize=9.2)
    ax_rho.tick_params(axis="y", colors=AMBER, labelsize=8.3)
    rho_mid = float(np.mean(s4["rho"]))
    ax_rho.set_ylim(rho_mid - 0.036, rho_mid + 0.042)
    ht1, lt1 = ax_th.get_legend_handles_labels()
    ht2, lt2 = ax_rho.get_legend_handles_labels()
    ax_th.legend(ht1 + ht2, lt1 + lt2, loc="upper center", ncol=4, fontsize=6.6, columnspacing=0.9, handlelength=1.2)
    ax_th.set_title(r"(c) GSD Checkpoint Continuity ($T, \rho$) & Holonomic Constraint Accuracy", pad=8)

    # Bottom sub-panel: semi-log max|dOH| (SETTLE) and max|dXH| (ConstraintClusters)
    style_axes(ax_con)
    doh_plot = np.maximum(s4["dOH"], 1e-9)
    dxh_plot = np.maximum(s4["dXH"], 1e-9)
    ax_con.plot(s4["t_ns"], doh_plot, color=TEAL, lw=1.2, alpha=0.9, label=r"SETTLE $\max|\Delta r_{\mathrm{OH}}|$")
    ax_con.plot(s4["t_ns"], dxh_plot, color=NAVY, lw=1.2, alpha=0.9, label=r"ConstraintClusters $\max|\Delta r_{\mathrm{XH}}|$")
    ax_con.axhline(1e-6, color=CRIMSON, lw=1.1, ls="--", zorder=4)
    ax_con.axhline(5e-7, color=AMBER, lw=1.1, ls=":", zorder=4)
    ax_con.axvline(t_ckpt_ns, color=CRIMSON, lw=1.35, ls="--", zorder=5)
    ax_con.set_yscale("log")
    ax_con.set_ylim(5e-9, 3e-6)
    ax_con.set_xlim(0.0, float(s4["t_ns"][-1]) * 1.01)
    ax_con.set_xlabel(r"Production Time $t\ [\mathrm{ns}]$ (4 fs HMR + DeviceCRescale)")
    ax_con.set_ylabel(r"Max Bond Error $[\mathrm{nm}]$", fontsize=8.8)
    ax_con.text(float(s4["t_ns"][-1]) * 0.99, 1.15e-6, r"SETTLE limit $10^{-6}\ \mathrm{nm}$",
                ha="right", va="bottom", fontsize=6.9, color=CRIMSON, fontweight="bold")
    ax_con.text(float(s4["t_ns"][-1]) * 0.99, 5.4e-7, r"X–H limit $5\times 10^{-7}\ \mathrm{nm}$",
                ha="right", va="bottom", fontsize=6.9, color="#B45309", fontweight="bold")
    ax_con.legend(loc="lower left", fontsize=7.0, ncol=2)

    # ------------------------------------------------------------------
    # Panel (d): Wall-Clock Speedup (`2 fs` vs `4 fs` HMR) & Parity Scorecard
    # ------------------------------------------------------------------
    style_axes(ax_spd)
    xp = np.array([0, 1])
    vals = np.array([nsd_2, nsd_4])
    cols = [NAVY, TEAL]
    ax_spd.bar(xp, vals, width=0.48, color=cols, alpha=0.90, edgecolor=NAVY, lw=0.8, zorder=3)

    for xv, vv, col in zip(xp, vals, cols):
        ax_spd.text(xv, vv + 0.03 * max(vals), f"{vv:,.0f} ns/day", ha="center", va="bottom",
                    fontsize=9.6, fontweight="bold", color=col)

    # Clean speedup arrow neatly between left bar label and top-left scorecard (zero overlap!)
    ax_spd.annotate(
        f"{speedup:.2f}× speedup\n(Hopkins 2015 HMR)",
        xy=(0.74, nsd_4 * 0.90), xytext=(0.14, nsd_2 * 1.38),
        ha="center", va="center", fontsize=8.4, fontweight="bold", color=CRIMSON,
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.6, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFF1F2", edgecolor="#FECDD3", lw=0.9),
        zorder=6,
    )

    ax_spd.set_xticks(xp)
    ax_spd.set_xticklabels([
        "Standard Masses\n(Δt = 2 fs, m_H = 1.008 u)",
        "HMR Masses\n(Δt = 4 fs, m_H = 3.024 u)",
    ], fontsize=8.8)
    ax_spd.set_xlim(-0.55, 1.55)
    ax_spd.set_ylim(0.0, max(vals) * 1.42)
    ax_spd.set_ylabel(r"GPU NPT Throughput $[\mathrm{ns / day}]$")
    ax_spd.set_title(r"(d) GPU Throughput Gain & 2 fs vs. 4 fs HMR Parity", pad=8)

    scorecard = (
        f"2 fs vs. 4 fs HMR Parity:\n"
        f"  T_full : {float(summary['helix_2fs_std']['T_K_mean']):.2f} vs. {float(summary['helix_4fs_hmr']['T_K_mean']):.2f} K\n"
        f"  ρ : {float(summary['helix_2fs_std']['rho_mean_gcm3']):.4f} vs. {float(summary['helix_4fs_hmr']['rho_mean_gcm3']):.4f} g/cm³\n"
        f"  RMSD : {float(summary['helix_2fs_std']['rmsd_mean_nm']):.3f} vs. {float(summary['helix_4fs_hmr']['rmsd_mean_nm']):.3f} nm\n"
        f"  max|dXH| = {float(summary['helix_4fs_hmr']['max_dXH_nm']):.2e} nm\n"
        f"  HMR ΔM = 0.0 u (67 X–H constraints)"
    )
    ax_spd.text(
        0.03, 0.97, scorecard, transform=ax_spd.transAxes, ha="left", va="top",
        fontsize=7.3, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
    )

    fig.suptitle(
        r"Part B: Solvated $\alpha$-Helix (Ace–Ala$_{12}$–Nme in TIP3P, $300\ \mathrm{K},\ 1\ \mathrm{bar}$) — 4 fs HMR, Constraints & GSD Checkpoint Restart",
        fontsize=11.8, fontweight="bold", color=NAVY, y=0.992,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent.parent

    parser = argparse.ArgumentParser(description="Generate Tutorial T14 publication figures.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=script_dir / "out",
        help="Directory containing run.jl and analyze.jl CSVs",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "docs" / "src" / "assets" / "tutorials",
        help="Output directory for 300-DPI PNG figures",
    )
    args = parser.parse_args()

    configure_style()
    fig1 = args.out_dir / "t14_bilayer_ljpme_npt.png"
    fig2 = args.out_dir / "t14_protein_hmr_restart.png"

    plot_bilayer_figure(args.data_dir, fig1)
    plot_protein_figure(args.data_dir, fig2)
    print(f"Wrote {fig1}")
    print(f"Wrote {fig2}")


if __name__ == "__main__":
    main()
