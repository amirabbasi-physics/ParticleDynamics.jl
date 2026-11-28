#!/usr/bin/env python3
"""Generate publication-grade 300-DPI figures for Tutorial T05.

Reads summary CSVs produced by `tutorials/T05_yeh_hummer_diffusion/analyze.jl` and
writes:
  - docs/src/assets/tutorials/t05_yeh_hummer_scaling.png
  - docs/src/assets/tutorials/t05_msd_unwrap_diagnostics.png

Usage:
  python3 tutorials/T05_yeh_hummer_diffusion/plot.py
  python3 tutorials/T05_yeh_hummer_diffusion/plot.py --data-dir /path/to/out
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Shared ParticleDynamics v1.0.0 tutorial palette
NAVY = "#0F2942"
TEAL = "#00897B"
COBALT = "#1976D2"
AMBER = "#D97706"
CRIMSON = "#C62828"
SLATE = "#475569"
LIGHT_GRID = "#E2E8F0"
SHADE_BG = "#F1F5F9"

EXP_WATER_D0 = 2.30     # 10^-5 cm^2/s at 298 K (Holz, Heil & Sacco 2000)
EXP_WATER_ETA = 0.890   # mPa*s at 298 K (NIST / CRC)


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
            "legend.fontsize": 8.6,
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


def wls_fit_band(x: np.ndarray, y: np.ndarray, sig: np.ndarray, x_grid: np.ndarray):
    """Compute WLS line y = a + b*x and 1-sigma pointwise confidence band on x_grid."""
    w = np.where(sig > 0.0, 1.0 / (sig**2), 1.0)
    S = np.sum(w)
    Sx = np.sum(w * x)
    Sy = np.sum(w * y)
    Sxx = np.sum(w * x**2)
    Sxy = np.sum(w * x * y)
    det = S * Sxx - Sx**2
    a = (Sxx * Sy - Sx * Sxy) / det
    b = (S * Sxy - Sx * Sy) / det
    chi2 = np.sum(w * (y - (a + b * x)) ** 2)
    birge = max(1.0, np.sqrt(chi2 / max(1, len(x) - 2))) if len(x) > 2 else 1.0
    var_a = (Sxx / det) * birge**2
    var_b = (S / det) * birge**2
    cov_ab = (-Sx / det) * birge**2
    y_hat = a + b * x_grid
    y_se = np.sqrt(np.maximum(var_a + 2.0 * cov_ab * x_grid + var_b * x_grid**2, 0.0))
    return y_hat, y_se


def plot_yeh_hummer_scaling(data_dir: Path, out_path: Path) -> None:
    box_rows = read_csv_rows(data_dir / "summary_boxes.csv")
    yh_rows = read_csv_rows(data_dir / "summary_yeh_hummer.csv")
    col_rows = read_csv_rows(data_dir / "summary_finite_size_collapse.csv")

    yh_map = {r["model_id"]: r for r in yh_rows}
    nve_cnt = sum(1 for r in box_rows if r["ensemble"] == "nve")
    primary_ens = "nve" if nve_cnt >= 3 else "csvr_weak"
    parity_ens = "csvr_weak" if primary_ens == "nve" else "nve"
    ens_tag = "GPU NVE" if primary_ens == "nve" else r"GPU CSVR ($\tau=2\,$ps)"
    parity_lbl = (
        r"SPC/E Weak CSVR ($\tau=2\,$ps, $N=512$)"
        if parity_ens == "csvr_weak"
        else r"SPC/E Pure NVE ($N=512$, parity)"
    )

    model_style = {
        "spce": {"color": NAVY, "marker": "o", "label": f"SPC/E ({ens_tag})"},
        "tip3p": {"color": COBALT, "marker": "s", "label": f"TIP3P ({ens_tag})"},
    }

    fig, (ax_lin, ax_col, ax_eta) = plt.subplots(
        1, 3, figsize=(15.0, 4.8), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.05, 0.90]}
    )
    fig.subplots_adjust(wspace=0.28)

    # ------------------------------------------------------------------
    # Panel (a): D_PBC(L) vs 1/L linear Yeh-Hummer scaling
    # ------------------------------------------------------------------
    style_axes(ax_lin)
    x_grid = np.linspace(0.0, 0.545, 200)

    for mid in ("spce", "tip3p"):
        if mid not in yh_map:
            continue
        st = model_style[mid]
        sub = sorted(
            [r for r in box_rows if r["model_id"] == mid and r["ensemble"] == primary_ens],
            key=lambda r: float(r["inv_L_nm"]),
        )
        x = np.array([float(r["inv_L_nm"]) for r in sub])
        y = np.array([float(r["D_pbc_1e5"]) for r in sub])
        sem = np.array([float(r["D_pbc_sem_1e5"]) for r in sub])
        yh = yh_map[mid]
        d0 = float(yh["D0_1e5"])
        d0_se = float(yh["D0_se_1e5"])
        d0_lit = float(yh["D0_lit_1e5"])
        eta = float(yh["eta_mPas"])
        r2 = float(yh["r2_ols"])

        y_hat, y_se = wls_fit_band(x, y, sem, x_grid)
        ax_lin.plot(x_grid, y_hat, color=st["color"], linewidth=2.0, zorder=2)
        ax_lin.fill_between(
            x_grid,
            y_hat - 1.96 * y_se,
            y_hat + 1.96 * y_se,
            color=st["color"],
            alpha=0.14,
            zorder=1,
        )
        ax_lin.errorbar(
            x,
            y,
            yerr=2.0 * sem,
            fmt=st["marker"],
            color=st["color"],
            markeredgecolor="white",
            markeredgewidth=0.9,
            markersize=7.2,
            capsize=3.2,
            elinewidth=1.25,
            zorder=4,
            label=f"{st['label']} ($R^2={r2:.4f}$)",
        )
        # Extrapolated D_0 at 1/L = 0
        ax_lin.errorbar(
            [0.0],
            [d0],
            yerr=[2.0 * d0_se],
            fmt="D",
            color=st["color"],
            markerfacecolor="white",
            markeredgecolor=st["color"],
            markeredgewidth=1.8,
            markersize=7.0,
            capsize=3.0,
            elinewidth=1.2,
            zorder=5,
        )
        # Literature D_0 reference star at 1/L = 0
        # Yeh & Hummer (2004) studied TIP3P (D_0 = 6.05); Tazi et al. (2012) is the SPC/E 1/L reference (~2.80 at 298 K)
        lit_d0_label = (
            f"SPC/E Tazi (2012, 298 K): $D_0={d0_lit:.2f}$"
            if mid == "spce"
            else f"TIP3P YH (2004): $D_0={d0_lit:.2f}$"
        )
        ax_lin.scatter(
            [0.0],
            [d0_lit],
            marker="*",
            s=115,
            color=AMBER if mid == "spce" else TEAL,
            edgecolor="#1E293B",
            linewidth=0.5,
            zorder=6,
            label=lit_d0_label,
        )

        # Label N_mol for SPC/E points cleanly without crossing the Exp. water line
        if mid == "spce":
            for r in sub:
                xi = float(r["inv_L_nm"])
                yi = float(r["D_pbc_1e5"])
                nm = int(r["N_mol"])
                if nm == 4096:
                    offset, va_align = (0, 10), "bottom"
                elif nm == 1024:
                    offset, va_align = (0, 10), "bottom"
                else:
                    offset, va_align = (0, -14), "top"
                ax_lin.annotate(
                    f"$N={nm}$",
                    xy=(xi, yi),
                    xytext=offset,
                    textcoords="offset points",
                    ha="center",
                    va=va_align,
                    fontsize=7.8,
                    color=SLATE,
                )

    # Hydrodynamic ensemble parity point at SPC/E N=512 (NVE vs Weak CSVR)
    par_rows = [r for r in box_rows if r["ensemble"] == parity_ens]
    if par_rows:
        rc = par_rows[0]
        ax_lin.errorbar(
            [float(rc["inv_L_nm"])],
            [float(rc["D_pbc_1e5"])],
            yerr=[2.0 * float(rc["D_pbc_sem_1e5"])],
            fmt="^",
            color=AMBER,
            markeredgecolor="#78350F",
            markeredgewidth=0.9,
            markersize=7.6,
            capsize=3.0,
            elinewidth=1.2,
            zorder=6,
            label=parity_lbl,
        )

    # Experimental liquid water self-diffusion at 298 K
    ax_lin.axhline(
        EXP_WATER_D0,
        color=TEAL,
        linestyle=":",
        linewidth=1.5,
        zorder=2,
        label=f"Exp. water (298 K): $D_0={EXP_WATER_D0:.2f}$",
    )

    # Compact summary text boxes for fitted parameters
    if "spce" in yh_map:
        ys = yh_map["spce"]
        ax_lin.text(
            0.005,
            3.18,
            f"SPC/E WLS fit:\n"
            f"$D_0 = {float(ys['D0_1e5']):.2f} \\pm {float(ys['D0_se_1e5']):.2f}$\n"
            f"$\\eta = {float(ys['eta_mPas']):.3f} \\pm {float(ys['eta_se_mPas']):.3f}$ mPa$\\cdot$s",
            fontsize=7.8,
            color=NAVY,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
            zorder=7,
        )
    if "tip3p" in yh_map:
        yt = yh_map["tip3p"]
        ax_lin.text(
            0.275,
            5.75,
            f"TIP3P WLS fit:\n"
            f"$D_0 = {float(yt['D0_1e5']):.2f} \\pm {float(yt['D0_se_1e5']):.2f}$\n"
            f"$\\eta = {float(yt['eta_mPas']):.3f} \\pm {float(yt['eta_se_mPas']):.3f}$ mPa$\\cdot$s",
            fontsize=7.8,
            color=COBALT,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#EFF6FF", edgecolor="#BFDBFE", lw=0.8),
            zorder=7,
        )

    ax_lin.set_xlabel(r"Inverse cubic box length $1 / L\ (\mathrm{nm}^{-1})$")
    ax_lin.set_ylabel(r"Self-diffusion $D\ (10^{-5}\ \mathrm{cm}^2/\mathrm{s})$")
    ax_lin.set_title(r"(a) Yeh–Hummer $1/L$ Scaling ($T = 298\,$K)", pad=8)
    ax_lin.set_xlim(-0.025, 0.555)
    ax_lin.set_ylim(1.75, 6.70)
    ax_lin.legend(loc="center right", bbox_to_anchor=(0.995, 0.435), fontsize=7.3, handlelength=1.7)

    # ------------------------------------------------------------------
    # Panel (b): Normalized finite-size artifact collapse D(L) / D_0
    # ------------------------------------------------------------------
    style_axes(ax_col)
    ax_col.axhspan(0.985, 1.015, color=SHADE_BG, alpha=0.95, zorder=0)
    ax_col.axhline(1.0, color=SLATE, linestyle="--", linewidth=1.2, zorder=1, label=r"Thermodynamic limit ($D / D_0 = 1$)")

    for mid in ("spce", "tip3p"):
        if mid not in yh_map:
            continue
        st = model_style[mid]
        d0 = float(yh_map[mid]["D0_1e5"])
        sub = sorted([r for r in col_rows if r["model_id"] == mid], key=lambda r: int(r["N_mol"]))
        nm = np.array([int(r["N_mol"]) for r in sub], dtype=float)
        d_raw = np.array([float(r["D_pbc_1e5"]) for r in sub]) / d0
        s_raw = np.array([float(r["D_pbc_sem_1e5"]) for r in sub]) / d0
        d_cor = np.array([float(r["D_corr_1e5"]) for r in sub]) / d0
        s_cor = np.array([float(r["D_corr_se_1e5"]) for r in sub]) / d0

        # Slight x-jitter for visual clarity between SPC/E and TIP3P on log axis
        jit = 0.96 if mid == "spce" else 1.04

        ax_col.errorbar(
            nm * jit,
            d_raw,
            yerr=2.0 * s_raw,
            fmt=st["marker"] + "--",
            color=st["color"],
            markerfacecolor="white",
            markeredgecolor=st["color"],
            markeredgewidth=1.6,
            markersize=6.8,
            linewidth=1.3,
            capsize=2.8,
            elinewidth=1.0,
            zorder=3,
            label=f"{yh_map[mid]['model_name']} uncorrected $D_{{\\mathrm{{PBC}}}}/D_0$",
        )
        ax_col.errorbar(
            nm * jit,
            d_cor,
            yerr=2.0 * s_cor,
            fmt=st["marker"] + "-",
            color=st["color"],
            markeredgecolor="white",
            markeredgewidth=0.8,
            markersize=7.0,
            linewidth=1.5,
            capsize=2.8,
            elinewidth=1.0,
            zorder=4,
            label=f"{yh_map[mid]['model_name']} YH-corrected $D_{{\\mathrm{{corr}}}}/D_0$",
        )

    # Annotate finite-size suppression at N = 512
    spce_512 = next((r for r in col_rows if r["model_id"] == "spce" and int(r["N_mol"]) == 512), None)
    if spce_512 is not None:
        art_pct = float(spce_512["artifact_pct"])
        y_raw_512 = float(spce_512["D_pbc_1e5"]) / float(yh_map["spce"]["D0_1e5"])
        ax_col.annotate(
            "",
            xy=(512 * 0.96, 0.992),
            xytext=(512 * 0.96, y_raw_512 + 0.010),
            arrowprops=dict(arrowstyle="<->", color=CRIMSON, lw=1.3, ls="--"),
            zorder=5,
        )
        ax_col.text(
            585,
            0.948,
            f"$-{art_pct:.1f}\\%$\nfinite-size\ndrag ($N=512$)",
            fontsize=7.9,
            color=CRIMSON,
            ha="left",
            va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#FECACA", lw=0.7),
            zorder=6,
        )

    all_nmols = sorted({int(r["N_mol"]) for r in col_rows})
    ax_col.set_xscale("log", base=2)
    ax_col.set_xticks(all_nmols)
    ax_col.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_col.set_xlabel(r"System size $N_{\mathrm{mol}}$ (water molecules)")
    ax_col.set_ylabel(r"Normalized self-diffusion $D(L) / D_0$")
    ax_col.set_title("(b) Finite-Size Artifact & Collapse", pad=8)
    ax_col.set_xlim(min(all_nmols) * 0.78, max(all_nmols) * 1.35)
    ax_col.set_ylim(0.76, 1.065)
    ax_col.legend(loc="lower right", fontsize=7.6, handlelength=1.8)

    # ------------------------------------------------------------------
    # Panel (c): Extracted Shear Viscosity eta vs Literature Benchmarks
    # ------------------------------------------------------------------
    style_axes(ax_eta)
    ax_eta.xaxis.grid(False)

    categories = []
    gpu_vals = []
    gpu_errs = []
    lit_vals = []
    bar_colors = []
    for mid, c in (("spce", NAVY), ("tip3p", COBALT)):
        if mid in yh_map:
            categories.append(yh_map[mid]["model_name"])
            gpu_vals.append(float(yh_map[mid]["eta_mPas"]))
            gpu_errs.append(float(yh_map[mid]["eta_se_mPas"]))
            lit_vals.append(float(yh_map[mid]["eta_lit_mPas"]))
            bar_colors.append(c)

    idx = np.arange(len(categories))
    width = 0.34
    bars_gpu = ax_eta.bar(
        idx - width / 2,
        gpu_vals,
        width=width,
        yerr=[2.0 * e for e in gpu_errs],
        color=bar_colors,
        edgecolor="#1E293B",
        linewidth=0.8,
        capsize=4.0,
        error_kw={"elinewidth": 1.3, "ecolor": "#1E293B"},
        label="ParticleDynamics GPU (1/L slope)",
        zorder=3,
    )
    bars_lit = ax_eta.bar(
        idx + width / 2,
        lit_vals,
        width=width,
        color="#CBD5E1",
        edgecolor="#475569",
        linewidth=0.9,
        hatch="///",
        label="González & Abascal (2010, GK)",
        zorder=3,
    )
    # Also mark Yeh & Hummer (2004) TIP3P 1/L viscosity (0.31 ± 0.01 mPa·s)
    if "tip3p" in yh_map:
        tip3p_idx = categories.index(yh_map["tip3p"]["model_name"])
        ax_eta.errorbar(
            [tip3p_idx + width / 2],
            [0.31],
            yerr=[0.01],
            fmt="*",
            color=AMBER,
            markeredgecolor="#1E293B",
            markeredgewidth=0.6,
            markersize=9.0,
            capsize=2.8,
            elinewidth=1.1,
            zorder=5,
            label="Yeh & Hummer (2004, TIP3P): 0.31±0.01",
        )
    ax_eta.axhline(
        EXP_WATER_ETA,
        color=TEAL,
        linestyle="--",
        linewidth=1.5,
        zorder=2,
        label=f"Exp. water (298 K): {EXP_WATER_ETA:.2f}",
    )

    for b, val, err in zip(bars_gpu, gpu_vals, gpu_errs):
        ax_eta.text(
            b.get_x() + b.get_width() / 2.0,
            val + 2.0 * err + 0.025,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=NAVY,
        )
    for b, val in zip(bars_lit, lit_vals):
        ax_eta.text(
            b.get_x() + b.get_width() / 2.0,
            val + 0.025,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            color=SLATE,
        )

    ax_eta.set_xticks(idx)
    ax_eta.set_xticklabels(categories, fontweight="bold")
    ax_eta.set_ylabel(r"Shear viscosity $\eta\ (\mathrm{mPa\cdot s})$")
    ax_eta.set_title(r"(c) Extracted Viscosity $\eta$ from $1/L$ Slope", pad=8)
    ax_eta.set_ylim(0.0, 1.32)
    ax_eta.legend(loc="upper right", fontsize=7.5)

    fig.suptitle(
        "Hydrodynamic Finite-Size Scaling of Rigid Water Self-Diffusion (ParticleDynamics GPU vs. Literature)",
        fontsize=12.0,
        fontweight="bold",
        color=NAVY,
        y=1.03,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_msd_unwrap_diagnostics(data_dir: Path, out_path: Path) -> None:
    box_rows = read_csv_rows(data_dir / "summary_boxes.csv")
    gsd_rows = read_csv_rows(data_dir / "summary_gsd_parity.csv")
    box_map = {r["run_id"]: r for r in box_rows}

    fig, (ax_msd, ax_gsd) = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=300)
    fig.subplots_adjust(wspace=0.25)

    # ------------------------------------------------------------------
    # Panel (a): Multi-box Einstein MSD curves (SPC/E & TIP3P, smallest vs largest box)
    # ------------------------------------------------------------------
    style_axes(ax_msd)
    nve_cnt = sum(1 for r in box_rows if r["ensemble"] == "nve")
    primary_ens = "nve" if nve_cnt >= 3 else "csvr_weak"
    nm_sorted = sorted({int(r["N_mol"]) for r in box_rows if r["ensemble"] == primary_ens})
    n_lo, n_hi = nm_sorted[0], nm_sorted[-1]
    def _lbl(mid: str, name: str, n: int) -> str:
        rid = f"{mid}_N{n}_{primary_ens}"
        L_val = float(box_map[rid]["L_nm"]) if rid in box_map else 0.0
        return rf"{name} $N={n}$ ($L={L_val:.2f}\,$nm)"
    plot_specs = [
        (f"tip3p_N{n_hi}_{primary_ens}", COBALT, "-",  _lbl("tip3p", "TIP3P", n_hi)),
        (f"tip3p_N{n_lo}_{primary_ens}", AMBER,  "--", _lbl("tip3p", "TIP3P", n_lo)),
        (f"spce_N{n_hi}_{primary_ens}",  NAVY,   "-",  _lbl("spce",  "SPC/E", n_hi)),
        (f"spce_N{n_lo}_{primary_ens}",  TEAL,   "--", _lbl("spce",  "SPC/E", n_lo)),
    ]

    t_max = 0.0
    fit_lo, fit_hi = 6.0, 20.0
    for rid, color, ls, lbl in plot_specs:
        msd_csv = data_dir / f"summary_msd_{rid}.csv"
        if not msd_csv.exists() or rid not in box_map:
            continue
        rows = read_csv_rows(msd_csv)
        t = np.array([float(r["elapsed_time_ps"]) for r in rows])
        m = np.array([float(r["msd_mean_nm2"]) for r in rows])
        s = np.array([float(r["msd_sem_nm2"]) for r in rows])
        t_max = max(t_max, float(t[-1]))
        fit_lo = float(box_map[rid]["fit_lo_ps"])
        fit_hi = float(box_map[rid]["fit_hi_ps"])
        d_val = float(box_map[rid]["D_pbc_1e5"])
        d_sem = float(box_map[rid]["D_pbc_sem_1e5"])

        ax_msd.plot(
            t,
            m,
            color=color,
            linestyle=ls,
            linewidth=2.1,
            zorder=3,
            label=f"{lbl}: $D={d_val:.2f}\\pm{d_sem:.2f}$",
        )
        ax_msd.fill_between(t, m - 2.0 * s, m + 2.0 * s, color=color, alpha=0.16, zorder=2)

    ax_msd.axvspan(fit_lo, fit_hi, color=SHADE_BG, alpha=0.90, zorder=0, label=f"Diffusive fit [{fit_lo:.0f}, {fit_hi:.0f}] ps")

    # Add visual bracket between N=4096 and N=256 TIP3P & SPC/E slopes
    ax_msd.set_xlabel(r"Elapsed time $t\ (\mathrm{ps})$")
    ax_msd.set_ylabel(r"Oxygen MSD $\langle |\Delta \mathbf{r}_O(t)|^2 \rangle\ (\mathrm{nm}^2)$")
    ax_msd.set_title("(a) Einstein Diffusive MSD Across Box Sizes & Models", pad=8)
    ax_msd.set_xlim(0.0, t_max)
    ax_msd.set_ylim(bottom=0.0)
    ax_msd.legend(loc="upper left", fontsize=8.0, handlelength=2.1)

    # ------------------------------------------------------------------
    # Panel (b): UnwrapFeature Parity (Online MSDObservable vs Offline GSD read_gsd_frame!)
    # ------------------------------------------------------------------
    style_axes(ax_gsd)
    # Pick SPC/E N=512 (or first available GSD parity run)
    gsd_pick = next((r for r in gsd_rows if r["model_id"] == "spce" and int(r["N_mol"]) == 512), gsd_rows[0])
    rid_g = gsd_pick["run_id"]
    p_rows = read_csv_rows(data_dir / f"summary_gsd_parity_{rid_g}.csv")
    tg = np.array([float(r["elapsed_time_ps"]) for r in p_rows])
    m_on = np.array([float(r["msd_online_O_nm2"]) for r in p_rows])
    m_off = np.array([float(r["msd_offline_O_nm2"]) for r in p_rows])
    m_com = np.array([float(r["msd_offline_com_nm2"]) for r in p_rows])
    m_wrp = np.array([float(r["msd_wrapped_O_nm2"]) for r in p_rows])

    ax_gsd.plot(
        tg,
        m_on,
        color=NAVY,
        linewidth=2.4,
        zorder=3,
        label=r"Online MSDObservable (O sites, GPU)",
    )
    # Subsample markers cleanly so every circle is distinct
    stride = max(1, len(tg) // 18)
    ax_gsd.plot(
        tg[::stride],
        m_off[::stride],
        linestyle="none",
        marker="o",
        markersize=6.2,
        markerfacecolor="none",
        markeredgecolor=TEAL,
        markeredgewidth=1.6,
        zorder=5,
        label=r"Offline read_gsd_frame! (unwrapped O)",
    )
    ax_gsd.plot(
        tg,
        m_com,
        color=AMBER,
        linestyle="--",
        linewidth=1.5,
        zorder=4,
        label=r"Offline read_gsd_frame! (molecular $\mathrm{H_2O}$ COM)",
    )
    ax_gsd.plot(
        tg,
        m_wrp,
        color=CRIMSON,
        linestyle="-.",
        linewidth=1.8,
        zorder=3,
        label=r"Naive wrapped coordinates (periodic jumps)",
    )

    max_diff = float(gsd_pick["max_online_offline_nm2"])
    max_com = float(gsd_pick["max_O_vs_com_nm2"])
    bond_dev = float(gsd_pick["max_unwrap_bond_dev_nm"])
    com_dr = float(gsd_pick["max_sys_com_drift_nm"])
    max_doh = max(float(r["max_dOH_nm"]) for r in box_rows)

    model_pretty = "SPC/E" if gsd_pick["model_id"] == "spce" else gsd_pick["model_id"].upper()
    ax_gsd.text(
        0.97,
        0.23,
        f"Trajectory verification ({model_pretty}, $N={gsd_pick['N_mol']}$, {gsd_pick['nframes']} frames):\n"
        f"$\\max|\\mathrm{{MSD}}_{{\\mathrm{{off}}}} - \\mathrm{{MSD}}_{{\\mathrm{{on}}}}| = {max_diff:.2e}\\ \\mathrm{{nm}}^2$\n"
        f"$\\max|\\mathrm{{MSD}}_O - \\mathrm{{MSD}}_{{\\mathrm{{COM}}}}| = {max_com:.2e}\\ \\mathrm{{nm}}^2$\n"
        f"Unwrapped O–H intact: $\\max|\\Delta r_{{OH}}| = {bond_dev:.2e}$ nm\n"
        f"SETTLE health (all boxes): $\\max|\\Delta r_{{OH}}| = {max_doh:.2e}$ nm\n"
        f"System COM drift: ${com_dr:.2e}$ nm",
        transform=ax_gsd.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.6,
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.85),
        zorder=6,
    )

    ax_gsd.set_xlabel(r"Elapsed time $t\ (\mathrm{ps})$")
    ax_gsd.set_ylabel(r"Window-1 MSD $\langle |\Delta \mathbf{r}(t)|^2 \rangle\ (\mathrm{nm}^2)$")
    ax_gsd.set_title("(b) UnwrapFeature: Online vs Offline GSD Parity", pad=8)
    ax_gsd.set_xlim(0.0, float(tg[-1]))
    ax_gsd.set_ylim(bottom=0.0, top=max(float(m_on[-1]), float(m_wrp.max())) * 1.18)
    ax_gsd.legend(loc="upper left", fontsize=8.0, handlelength=2.0)

    fig.suptitle(
        "Mean-Squared Displacement Diffusive Convergence & GSDWriter(write_unwrapped=true) Offline Trajectory Parity",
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

    parser = argparse.ArgumentParser(description="Generate T05 publication figures.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=script_dir / "out",
        help="Directory containing analyze.jl summary CSVs (default: tutorials/T05_yeh_hummer_diffusion/out)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "docs" / "src" / "assets" / "tutorials",
        help="Output directory for PNG assets",
    )
    args = parser.parse_args()

    configure_style()
    yh_png = args.out_dir / "t05_yeh_hummer_scaling.png"
    msd_png = args.out_dir / "t05_msd_unwrap_diagnostics.png"

    plot_yeh_hummer_scaling(args.data_dir, yh_png)
    plot_msd_unwrap_diagnostics(args.data_dir, msd_png)
    print(f"Wrote {yh_png}")
    print(f"Wrote {msd_png}")


if __name__ == "__main__":
    main()
