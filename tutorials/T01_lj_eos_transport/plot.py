#!/usr/bin/env python3
"""Generate publication-grade 300-DPI figures for Tutorial T01.

Reads summary CSVs produced by `tutorials/T01_lj_eos_transport/analyze.jl` and
writes:
  - docs/src/assets/tutorials/t01_eos_mbwr.png
  - docs/src/assets/tutorials/t01_transport_diffusion.png

Usage:
  python3 tutorials/T01_lj_eos_transport/plot.py
  python3 tutorials/T01_lj_eos_transport/plot.py --data-dir /path/to/summary_csvs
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
SLATE = "#475569"
LIGHT_GRID = "#E2E8F0"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11.0,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "legend.fontsize": 9.0,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CBD5E1",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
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


def plot_eos_figure(data_dir: Path, out_path: Path) -> None:
    eos_rows = read_csv_rows(data_dir / "summary_eos.csv")
    curve_rows = read_csv_rows(data_dir / "summary_mbwr_curves.csv")

    iso_colors = {
        "1.00": NAVY,
        "0.90": COBALT,
        "0.85": TEAL,
    }
    iso_styles = {
        "1.00": "-",
        "0.90": "--",
        "0.85": "-.",
    }

    curves: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for t_key in ("0.85", "0.90", "1.00"):
        sub = [r for r in curve_rows if f"{float(r['T_star']):.2f}" == t_key]
        rho = np.array([float(r["rho_star"]) for r in sub])
        p_val = np.array([float(r["P_mbwr"]) for r in sub])
        u_val = np.array([float(r["U_mbwr"]) for r in sub])
        curves[t_key] = (rho, p_val, u_val)

    full_rows = [r for r in eos_rows if r["run_id"].startswith("full_")]
    shift_rows = [r for r in eos_rows if r["vdw_modifier"] == "potential_shift"]

    rc_full = float(full_rows[0]["rc"])
    rc_shift = float(shift_rows[0]["rc"])
    n_part = int(full_rows[0]["N"])

    fig, (ax_p, ax_u) = plt.subplots(1, 2, figsize=(11.8, 4.7), dpi=300)
    fig.subplots_adjust(wspace=0.26)

    # --- Panel (a): Reduced Pressure P* vs rho* ---
    style_axes(ax_p)
    for t_key in ("1.00", "0.90", "0.85"):
        rho, p_val, _ = curves[t_key]
        ax_p.plot(
            rho,
            p_val,
            color=iso_colors[t_key],
            linestyle=iso_styles[t_key],
            linewidth=2.0,
            label=f"Johnson (1993) MBWR, $T^*={t_key}$",
            zorder=2,
        )

    labeled_full_p = False
    for r in full_rows:
        t_key = f"{float(r['T_target']):.2f}"
        rho = float(r["rho"])
        p_full = float(r["P_full"])
        p_sem = float(r["P_sem"])
        ax_p.errorbar(
            rho,
            p_full,
            yerr=max(2.0 * p_sem, 0.0),
            fmt="o",
            color=iso_colors.get(t_key, NAVY),
            markeredgecolor="white",
            markeredgewidth=0.9,
            markersize=7.5,
            capsize=3.0,
            elinewidth=1.2,
            zorder=4,
            label=(
                f"GPU NVE (:none, $r_c={rc_full:.1f}$ + tail)"
                if not labeled_full_p
                else None
            ),
        )
        labeled_full_p = True

    labeled_shift_p = False
    for r in shift_rows:
        rho = float(r["rho"])
        p_sh = float(r["P_full"])  # no tail correction applied for shifted-potential
        p_sem = float(r["P_sem"])
        ax_p.errorbar(
            rho,
            p_sh,
            yerr=max(2.0 * p_sem, 0.0),
            fmt="D",
            color=AMBER,
            markerfacecolor="white",
            markeredgecolor=AMBER,
            markeredgewidth=1.8,
            markersize=6.8,
            capsize=3.0,
            elinewidth=1.2,
            zorder=5,
            label=(
                f"GPU NVE LJTS (:potential_shift, $r_c={rc_shift:.1f}$)"
                if not labeled_shift_p
                else None
            ),
        )
        labeled_shift_p = True

    # Draw a clean shift arrow at T*=0.90, rho*=0.80 showing missing dispersion tail
    r_ref_full = next(r for r in full_rows if r["run_id"] == "full_T090_r0800")
    r_ref_sh = next(r for r in shift_rows if r["run_id"] == "shift_T090_r0800")
    rho_a = float(r_ref_full["rho"])
    p_lo = float(r_ref_full["P_full"])
    p_hi = float(r_ref_sh["P_full"])
    ax_p.annotate(
        "",
        xy=(rho_a, p_hi - 0.10),
        xytext=(rho_a, p_lo + 0.10),
        arrowprops=dict(arrowstyle="<->", color=AMBER, lw=1.35, ls="--"),
        zorder=3,
    )
    ax_p.annotate(
        f"$\\Delta P^* = +{p_hi - p_lo:.2f}$\n(no tail)",
        xy=(rho_a - 0.002, 0.5 * (p_lo + p_hi) + 0.08),
        xytext=(rho_a - 0.032, p_hi + 0.42),
        color="#B45309",
        fontsize=8.6,
        ha="right",
        va="center",
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.0, connectionstyle="arc3,rad=0.12"),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFBEB", edgecolor="#FDE68A", lw=0.8),
    )

    ax_p.set_xlabel(r"Reduced density $\rho^* = N\sigma^3 / V$")
    ax_p.set_ylabel(r"Reduced pressure $P^* = P\sigma^3 / \varepsilon$")
    ax_p.set_title(r"(a) Pressure Equation of State ($P^*$ vs $\rho^*$)", pad=8)
    ax_p.set_xlim(0.67, 0.925)
    ax_p.legend(loc="upper left", handlelength=2.2)

    # --- Panel (b): Reduced Configurational Internal Energy U*/N vs rho* ---
    style_axes(ax_u)
    for t_key in ("1.00", "0.90", "0.85"):
        rho, _, u_val = curves[t_key]
        ax_u.plot(
            rho,
            u_val,
            color=iso_colors[t_key],
            linestyle=iso_styles[t_key],
            linewidth=2.0,
            label=f"MBWR, $T^*={t_key}$",
            zorder=2,
        )

    labeled_full_u = False
    for r in full_rows:
        t_key = f"{float(r['T_target']):.2f}"
        rho = float(r["rho"])
        u_full = float(r["U_full"])
        u_sem = float(r["U_sem"])
        ax_u.errorbar(
            rho,
            u_full,
            yerr=max(2.0 * u_sem, 0.0),
            fmt="o",
            color=iso_colors.get(t_key, NAVY),
            markeredgecolor="white",
            markeredgewidth=0.9,
            markersize=7.5,
            capsize=3.0,
            elinewidth=1.2,
            zorder=4,
            label=f":none ($r_c={rc_full:.1f}$) + tail" if not labeled_full_u else None,
        )
        labeled_full_u = True

    labeled_shift_u = False
    for r in shift_rows:
        rho = float(r["rho"])
        u_sh = float(r["U_full"])
        u_sem = float(r["U_sem"])
        ax_u.errorbar(
            rho,
            u_sh,
            yerr=max(2.0 * u_sem, 0.0),
            fmt="D",
            color=AMBER,
            markerfacecolor="white",
            markeredgecolor=AMBER,
            markeredgewidth=1.8,
            markersize=6.8,
            capsize=3.0,
            elinewidth=1.2,
            zorder=5,
            label=f"LJTS :potential_shift ($r_c={rc_shift:.1f}$)" if not labeled_shift_u else None,
        )
        labeled_shift_u = True

    u_lo = float(r_ref_full["U_full"])
    u_hi = float(r_ref_sh["U_full"])
    ax_u.annotate(
        "",
        xy=(rho_a, u_hi - 0.05),
        xytext=(rho_a, u_lo + 0.05),
        arrowprops=dict(arrowstyle="<->", color=AMBER, lw=1.35, ls="--"),
        zorder=3,
    )
    ax_u.annotate(
        f"$\\Delta U^*/N = +{u_hi - u_lo:.2f}$\n(shift + cutoff)",
        xy=(rho_a - 0.002, u_hi - 0.20),
        xytext=(rho_a - 0.025, u_hi - 0.14),
        color="#B45309",
        fontsize=8.6,
        ha="right",
        va="center",
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFBEB", edgecolor="#FDE68A", lw=0.8),
    )

    ax_u.set_xlabel(r"Reduced density $\rho^* = N\sigma^3 / V$")
    ax_u.set_ylabel(r"Configurational energy $U^* / (N\varepsilon)$")
    ax_u.set_title(r"(b) Configurational Internal Energy ($U^*/N$ vs $\rho^*$)", pad=8)
    ax_u.set_xlim(0.67, 0.925)
    ax_u.legend(loc="lower left", handlelength=2.2)

    max_u_err = max(abs(float(r["U_rel_err_pct"])) for r in full_rows)
    fig.suptitle(
        f"Lennard-Jones Fluid Equation of State: ParticleDynamics GPU NVE (N = {n_part}) vs Johnson et al. (1993) MBWR  "
        f"[max |ΔU*| = {max_u_err:.2f}%]",
        fontsize=12.0,
        fontweight="bold",
        color=NAVY,
        y=1.02,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_transport_figure(data_dir: Path, out_path: Path) -> None:
    tr_rows = read_csv_rows(data_dir / "summary_transport.csv")

    state_palette = {
        "full_T090_r0800": (COBALT, TEAL, r"$T^*=0.90,\ \rho^*=0.80$"),
        "full_T100_r0850": (NAVY, AMBER, r"$T^*=1.00,\ \rho^*=0.85$"),
    }

    fig, (ax_v, ax_gk, ax_msd) = plt.subplots(1, 3, figsize=(14.4, 4.5), dpi=300)
    fig.subplots_adjust(wspace=0.27)

    style_axes(ax_v)
    style_axes(ax_gk)
    style_axes(ax_msd)

    ax_v.axhline(0.0, color=SLATE, linewidth=0.9, linestyle=":", zorder=1)

    n_part = int(tr_rows[0]["N"])
    t_msd_max = 0.0
    t_vacf_max = 2.0

    for r in tr_rows:
        sid = r["state_id"]
        c_main, c_fit, nice_lbl = state_palette.get(sid, (NAVY, TEAL, r["label"]))
        d_msd = float(r["D_msd"])
        d_msd_sem = float(r["D_msd_sem"])
        d_gk = float(r["D_gk"])
        d_gk_sem = float(r["D_gk_sem"])
        parity = float(r["parity_pct"])

        vacf_rows = read_csv_rows(data_dir / f"summary_vacf_gk_{sid}.csv")
        t_v = np.array([float(x["elapsed_time"]) for x in vacf_rows])
        t_vacf_max = max(t_vacf_max, float(t_v[-1]))
        z_m = np.array([float(x["vacf_mean"]) for x in vacf_rows])
        z_s = np.array([float(x["vacf_sem"]) for x in vacf_rows])
        gk_m = np.array([float(x["d_gk_mean"]) for x in vacf_rows])
        gk_s = np.array([float(x["d_gk_sem"]) for x in vacf_rows])

        z0 = z_m[0]
        ax_v.plot(t_v, z_m / z0, color=c_main, linewidth=2.0, label=nice_lbl, zorder=3)
        ax_v.fill_between(
            t_v,
            (z_m - z_s) / z0,
            (z_m + z_s) / z0,
            color=c_main,
            alpha=0.18,
            zorder=2,
        )

        # Panel (b): Running Green-Kubo integral vs Einstein MSD horizontal line
        ax_gk.plot(
            t_v,
            gk_m,
            color=c_main,
            linewidth=2.0,
            label=f"GK {nice_lbl}: {d_gk:.4f} ± {d_gk_sem:.4f}",
            zorder=3,
        )
        ax_gk.fill_between(
            t_v,
            gk_m - gk_s,
            gk_m + gk_s,
            color=c_main,
            alpha=0.18,
            zorder=2,
        )
        par_str = f"{parity:.2f}%" if parity < 0.1 else f"{parity:.1f}%"
        ax_gk.axhline(
            d_msd,
            color=c_fit,
            linestyle="--",
            linewidth=1.6,
            label=f"MSD slope: {d_msd:.4f} ± {d_msd_sem:.4f} (Δ={par_str})",
            zorder=4,
        )

        # Panel (c): Einstein MSD + linear fit
        msd_rows = read_csv_rows(data_dir / f"summary_msd_{sid}.csv")
        t_m = np.array([float(x["elapsed_time"]) for x in msd_rows])
        msd_m = np.array([float(x["msd_mean"]) for x in msd_rows])
        msd_s = np.array([float(x["msd_sem"]) for x in msd_rows])
        msd_f = np.array([float(x["msd_fit"]) for x in msd_rows])
        t_msd_max = max(t_msd_max, float(t_m[-1]))

        ax_msd.plot(t_m, msd_m, color=c_main, linewidth=2.1, label=nice_lbl, zorder=3)
        ax_msd.fill_between(t_m, msd_m - msd_s, msd_m + msd_s, color=c_main, alpha=0.18, zorder=2)

        fit_mask = (t_m >= 3.0) & (t_m <= min(10.5, t_m[-1]))
        if not np.any(fit_mask):
            fit_mask = t_m >= 2.0
        ax_msd.plot(
            t_m[fit_mask],
            msd_f[fit_mask],
            color=c_fit,
            linestyle="--",
            linewidth=1.7,
            label=f"$6 D^*_{{\\mathrm{{MSD}}}} t$ ($D^*={d_msd:.4f}$)",
            zorder=4,
        )

    # Panel labels & annotations
    ax_v.annotate(
        "Cage backscattering\n($Z(t) < 0$)",
        xy=(0.20, -0.098),
        xytext=(0.56, -0.20),
        fontsize=8.6,
        color=NAVY,
        arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.0, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7),
    )
    plat_lo = 3.0 if t_vacf_max >= 3.5 else 0.75 * t_vacf_max
    ax_gk.axvspan(
        plat_lo,
        t_vacf_max,
        color="#F1F5F9",
        alpha=0.85,
        zorder=0,
        label=f"Plateau window [{plat_lo:.1f}, {t_vacf_max:.1f}]",
    )

    ax_v.set_xlabel(r"Lag time $t / \tau_{\mathrm{LJ}}$")
    ax_v.set_ylabel(r"Normalized VACF $Z(t) / Z(0)$")
    ax_v.set_title("(a) Velocity Autocorrelation (VACF)", pad=8)
    ax_v.set_xlim(0.0, t_vacf_max)
    ax_v.set_ylim(-0.30, 1.08)
    ax_v.legend(loc="upper right")

    ax_gk.set_xlabel(r"Upper integration limit $t / \tau_{\mathrm{LJ}}$")
    ax_gk.set_ylabel(r"Running integral $D^*_{\mathrm{GK}}(t)$")
    ax_gk.set_title("(b) Green-Kubo vs Einstein Comparison", pad=8)
    ax_gk.set_xlim(0.0, t_vacf_max)
    ax_gk.set_ylim(0.0, max(0.115, ax_gk.get_ylim()[1] * 1.18))
    ax_gk.legend(loc="upper right", fontsize=8.0)

    if t_msd_max >= 10.5:
        ax_msd.axvspan(3.0, 10.5, color="#F1F5F9", alpha=0.85, zorder=0, label="Fit window [3.0, 10.5]")
    ax_msd.set_xlabel(r"Elapsed time $t / \tau_{\mathrm{LJ}}$")
    ax_msd.set_ylabel(r"Mean-squared displacement $\langle |\Delta \mathbf{r}(t)|^2 \rangle / \sigma^2$")
    ax_msd.set_title("(c) Einstein MSD Diffusive Regime", pad=8)
    ax_msd.set_xlim(0.0, t_msd_max)
    ax_msd.set_ylim(bottom=0.0)
    ax_msd.legend(loc="upper left", fontsize=8.1)

    fig.suptitle(
        f"Lennard-Jones Self-Diffusion in NVE (N = {n_part}): Green-Kubo VACF & Einstein MSD vs Meier et al. (2004)",
        fontsize=12.0,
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

    parser = argparse.ArgumentParser(description="Generate T01 publication figures.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=script_dir / "out",
        help="Directory containing analyze.jl summary CSVs (default: tutorials/T01_lj_eos_transport/out)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "docs" / "src" / "assets" / "tutorials",
        help="Output directory for PNG assets",
    )
    args = parser.parse_args()

    configure_style()
    eos_png = args.out_dir / "t01_eos_mbwr.png"
    tr_png = args.out_dir / "t01_transport_diffusion.png"

    plot_eos_figure(args.data_dir, eos_png)
    plot_transport_figure(args.data_dir, tr_png)
    print(f"Wrote {eos_png}")
    print(f"Wrote {tr_png}")


if __name__ == "__main__":
    main()
