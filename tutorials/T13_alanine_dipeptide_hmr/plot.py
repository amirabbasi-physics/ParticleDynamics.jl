#!/usr/bin/env python3
"""Generate publication-grade 300-DPI figures for Tutorial T13.

Reads summary CSVs produced by `tutorials/T13_alanine_dipeptide_hmr/analyze.jl`
and writes:
  - docs/src/assets/tutorials/t13_ramachandran_hmr.png
  - docs/src/assets/tutorials/t13_hmr_speedup_units.png

Usage:
  python3 tutorials/T13_alanine_dipeptide_hmr/plot.py
  python3 tutorials/T13_alanine_dipeptide_hmr/plot.py --data-dir /path/to/out
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# Cohesive palette shared across the v1.0.0 tutorial curriculum
NAVY = "#0F2942"
TEAL = "#00897B"
COBALT = "#1976D2"
AMBER = "#D97706"
CRIMSON = "#C62828"
SLATE = "#475569"
LIGHT_GRID = "#E2E8F0"

KCAL_TO_KJ = 4.184


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 10.0,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.4,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "legend.fontsize": 8.3,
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


def style_axes(ax: plt.Axes, grid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(True, linestyle="--", linewidth=0.6, color=LIGHT_GRID, zorder=0)
    ax.tick_params(direction="out", length=4, width=0.8, colors="#1E293B")


def load_fes_grid(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows = read_csv_rows(path)
    phis = sorted({float(r["phi_deg"]) for r in rows})
    psis = sorted({float(r["psi_deg"]) for r in rows})
    n_phi, n_psi = len(phis), len(psis)
    phi_idx = {v: i for i, v in enumerate(phis)}
    psi_idx = {v: i for i, v in enumerate(psis)}
    F = np.full((n_psi, n_phi), np.nan, dtype=float)
    C = np.zeros((n_psi, n_phi), dtype=float)
    for r in rows:
        ix = phi_idx[float(r["phi_deg"])]
        iy = psi_idx[float(r["psi_deg"])]
        F[iy, ix] = float(r["F_kjmol"])
        C[iy, ix] = float(r["count"])
    return np.array(phis), np.array(psis), F, C


def smooth_periodic_2d(arr: np.ndarray, sigma: float = 0.75) -> np.ndarray:
    """Periodic 2D Gaussian smoothing (pure numpy) for clean iso-free-energy contours on the torus."""
    rad = max(1, int(np.ceil(2.5 * sigma)))
    kx = np.arange(-rad, rad + 1, dtype=float)
    k1d = np.exp(-0.5 * (kx / sigma) ** 2)
    k1d /= k1d.sum()
    tmp = np.zeros_like(arr, dtype=float)
    for shift, w in zip(range(-rad, rad + 1), k1d):
        tmp += w * np.roll(arr, shift, axis=1)
    out = np.zeros_like(arr, dtype=float)
    for shift, w in zip(range(-rad, rad + 1), k1d):
        out += w * np.roll(tmp, shift, axis=0)
    return out


def make_fes_cmap() -> LinearSegmentedColormap:
    """Perceptually smooth Navy -> Cobalt -> Teal -> Amber -> Soft Cream colormap for F(phi, psi)."""
    cmap = LinearSegmentedColormap.from_list(
        "pd_rama",
        [
            (0.00, "#0B1F3A"),
            (0.22, "#144B7A"),
            (0.45, "#00897B"),
            (0.70, "#7EC8A7"),
            (0.88, "#F2C572"),
            (1.00, "#FBF7EF"),
        ],
    )
    cmap.set_bad(color="#F8FAFC")
    return cmap


def fmt_sci_tex(val: float) -> str:
    """Format a positive float as clean LaTeX scientific notation, e.g. 1.5 \\times 10^{-7}."""
    exp = int(np.floor(np.log10(val)))
    mant = val / (10.0**exp)
    return rf"{mant:.1f}\times 10^{{{exp}}}"


def annotate_ramachandran_basins(ax: plt.Axes) -> None:
    """Add crisp, non-overlapping canonical basin labels cleanly offset from minimum cores."""
    labels = [
        (r"$P_{\mathrm{II}}$", -42.0, 152.0),
        (r"$C_5$", -154.0, 114.0),
        (r"$\alpha_R$", -44.0, -48.0),
        (r"$\alpha_L$", 62.0, 42.0),
    ]
    for txt, x, y in labels:
        ax.text(
            x,
            y,
            txt,
            ha="center",
            va="center",
            fontsize=9.4,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#94A3B8", alpha=0.90, lw=0.7),
            zorder=8,
        )


def plot_ramachandran_figure(data_dir: Path, out_path: Path) -> None:
    run_rows = {r["run_id"]: r for r in read_csv_rows(data_dir / "summary_runs.csv")}
    basin_rows = read_csv_rows(data_dir / "summary_basins.csv")
    fe_rows = read_csv_rows(data_dir / "summary_free_energies.csv")
    parity = read_csv_rows(data_dir / "summary_hmr_parity.csv")[0]

    r2 = run_rows["2fs_std"]
    r4 = run_rows["4fs_hmr"]
    prod_ns = float(r2["prod_ns"])
    n_mol = int(r2["n_mol"])

    phis2, psis2, F2, C2 = load_fes_grid(data_dir / "summary_fes_2fs_std.csv")
    phis4, psis4, F4, C4 = load_fes_grid(data_dir / "summary_fes_4fs_hmr.csv")

    fig = plt.figure(figsize=(13.6, 10.4), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 0.92], hspace=0.31, wspace=0.25)

    ax_f2 = fig.add_subplot(gs[0, 0])
    ax_f4 = fig.add_subplot(gs[0, 1])
    ax_pop = fig.add_subplot(gs[1, 0])
    ax_tr = fig.add_subplot(gs[1, 1])

    cmap = make_fes_cmap()
    vmax = 20.0
    kT_kj = 0.00831446261815324 * 300.0
    contour_levels = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]

    # ------------------------------------------------------------------
    # Panels (a) & (b): Side-by-side 2D Ramachandran Free Energy Surfaces
    # ------------------------------------------------------------------
    for ax, phis, psis, F, C, title_txt, run_d in [
        (ax_f2, phis2, psis2, F2, C2, f"(a) Ramachandran $F(\\phi, \\psi)$ — 2 fs Standard ({prod_ns:.0f} ns)", r2),
        (ax_f4, phis4, psis4, F4, C4, f"(b) Ramachandran $F(\\phi, \\psi)$ — 4 fs HMR ({prod_ns:.0f} ns)", r4),
    ]:
        # Smooth probability lightly on the periodic torus for clean, artifact-free contours
        C_sm = smooth_periodic_2d(C, sigma=0.75)
        p_sm = C_sm / max(float(C_sm.sum()), 1.0)
        p_max = float(p_sm.max())
        F_sm = np.where(C_sm > 0.35, -kT_kj * np.log(np.maximum(p_sm, 1e-12) / p_max), np.nan)
        F_disp = np.clip(F_sm, 0.0, vmax)

        im = ax.imshow(
            F_disp,
            origin="lower",
            extent=[-180.0, 180.0, -180.0, 180.0],
            cmap=cmap,
            vmin=0.0,
            vmax=vmax,
            interpolation="bilinear",
            aspect="equal",
            zorder=2,
        )
        # Draw smooth iso-free-energy contours ONLY inside populated basins (no NaN wall clutter)
        ax.contour(
            phis,
            psis,
            np.ma.masked_invalid(F_sm),
            levels=contour_levels,
            colors="#1E293B",
            linewidths=0.62,
            alpha=0.52,
            zorder=3,
        )
        ax.axhline(0.0, color="#64748B", linestyle=":", linewidth=0.75, alpha=0.7, zorder=4)
        ax.axvline(0.0, color="#64748B", linestyle=":", linewidth=0.75, alpha=0.7, zorder=4)
        annotate_ramachandran_basins(ax)

        ax.set_xlim(-180.0, 180.0)
        ax.set_ylim(-180.0, 180.0)
        ax.set_xticks([-180, -120, -60, 0, 60, 120, 180])
        ax.set_yticks([-180, -120, -60, 0, 60, 120, 180])
        ax.set_xlabel(r"Backbone torsion $\phi$ (deg)")
        ax.set_ylabel(r"Backbone torsion $\psi$ (deg)")
        ax.set_title(title_txt, pad=8)
        ax.tick_params(direction="out", length=4, width=0.8, colors="#1E293B")

        om_m = float(run_d["omega1_mean"])
        om_s = float(run_d["omega1_std"])
        ntrans = int(run_d["n_transitions"])
        ax.text(
            0.97,
            0.04,
            f"$\\beta\\leftrightarrow\\alpha_R$: {ntrans} trans.\n$|\\omega_1| = {om_m:.1f}^\\circ \\pm {om_s:.1f}^\\circ$",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.0,
            color=NAVY,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CBD5E1", alpha=0.93, lw=0.7),
            zorder=9,
        )

    rmse_kj = float(parity["fes_rmse_kj"])
    rmse_kcal = float(parity["fes_rmse_kcal"])
    if np.isfinite(rmse_kj):
        ax_f4.text(
            0.03,
            0.04,
            f"2D FES RMSE ($F < 12$ kJ/mol):\n{rmse_kj:.2f} kJ/mol ({rmse_kcal:.2f} kcal/mol)",
            transform=ax_f4.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#0F766E",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDFA", edgecolor="#99F6E4", alpha=0.95, lw=0.8),
            zorder=9,
        )

    cax = fig.add_axes([0.925, 0.535, 0.017, 0.345])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label(r"Free energy $F(\phi, \psi)$ (kJ mol$^{-1}$)", fontsize=9.8, labelpad=6)
    cbar.set_ticks([0, 4, 8, 12, 16, 20])
    cbar.ax.text(
        0.5,
        1.03,
        f"({vmax / KCAL_TO_KJ:.1f}\nkcal/mol)",
        transform=cbar.ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.6,
        color=SLATE,
    )

    # ------------------------------------------------------------------
    # Panel (c): Basin Populations & Relative Free Energies ΔF Parity
    # ------------------------------------------------------------------
    style_axes(ax_pop)
    pop_lookup = {
        (r["run_id"], r["basin"]): (100.0 * float(r["pop_mean"]), 100.0 * float(r["pop_sem"]))
        for r in basin_rows
    }
    basins_plot = [
        ("P_II", r"$P_{\mathrm{II}}$"),
        ("C_5", r"$C_5$"),
        ("beta_total", r"$\beta$ ($P_{\mathrm{II}}+C_5$)"),
        ("alpha_R", r"$\alpha_R$"),
    ]
    x = np.arange(len(basins_plot), dtype=float)
    w = 0.34

    p2 = [pop_lookup[("2fs_std", b)][0] for b, _ in basins_plot]
    e2 = [2.0 * pop_lookup[("2fs_std", b)][1] for b, _ in basins_plot]
    p4 = [pop_lookup[("4fs_hmr", b)][0] for b, _ in basins_plot]
    e4 = [2.0 * pop_lookup[("4fs_hmr", b)][1] for b, _ in basins_plot]

    ax_pop.bar(
        x - w / 2 - 0.02,
        p2,
        width=w,
        yerr=e2,
        capsize=3.5,
        color=NAVY,
        edgecolor="white",
        linewidth=0.8,
        error_kw=dict(ecolor="#1E293B", elinewidth=1.1),
        label="2 fs Standard (±2 SEM)",
        zorder=3,
    )
    ax_pop.bar(
        x + w / 2 + 0.02,
        p4,
        width=w,
        yerr=e4,
        capsize=3.5,
        color=TEAL,
        edgecolor="white",
        linewidth=0.8,
        error_kw=dict(ecolor="#1E293B", elinewidth=1.1),
        label="4 fs HMR (±2 SEM)",
        zorder=3,
    )

    for i in range(len(basins_plot)):
        ax_pop.text(
            x[i] - w / 2 - 0.02,
            p2[i] + e2[i] + 1.2,
            f"{p2[i]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=NAVY,
            fontweight="bold",
        )
        ax_pop.text(
            x[i] + w / 2 + 0.02,
            p4[i] + e4[i] + 1.2,
            f"{p4[i]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#0F766E",
            fontweight="bold",
        )

    fe_by_tr = {r["transition"]: r for r in fe_rows}
    ar_pii = fe_by_tr["alpha_R - P_II"]
    c5_pii = fe_by_tr["C_5 - P_II"]
    ar_d = float(ar_pii.get("diff_kj", ar_pii.get("abs_diff_kj", "0.0"))) / KCAL_TO_KJ
    ar_s = float(ar_pii.get("diff_sem_kj", np.hypot(float(ar_pii["sem_2fs_kj"]), float(ar_pii["sem_4fs_kj"])))) / KCAL_TO_KJ
    c5_d = float(c5_pii.get("diff_kj", c5_pii.get("abs_diff_kj", "0.0"))) / KCAL_TO_KJ
    c5_s = float(c5_pii.get("diff_sem_kj", np.hypot(float(c5_pii["sem_2fs_kj"]), float(c5_pii["sem_4fs_kj"])))) / KCAL_TO_KJ
    df_box = (
        r"$\Delta F(\alpha_R - P_{\mathrm{II}})$: "
        f"{float(ar_pii['dF_2fs_kj']) / KCAL_TO_KJ:+.2f} vs {float(ar_pii['dF_4fs_kj']) / KCAL_TO_KJ:+.2f} kcal/mol "
        f"($\\Delta\\Delta F = {ar_d:+.2f} \\pm {ar_s:.2f}$)\n"
        r"$\Delta F(C_5 - P_{\mathrm{II}})$: "
        f"{float(c5_pii['dF_2fs_kj']) / KCAL_TO_KJ:+.2f} vs {float(c5_pii['dF_4fs_kj']) / KCAL_TO_KJ:+.2f} kcal/mol "
        f"($\\Delta\\Delta F = {c5_d:+.2f} \\pm {c5_s:.2f}$)"
    )
    ax_pop.text(
        0.50,
        0.96,
        df_box,
        transform=ax_pop.transAxes,
        ha="center",
        va="top",
        fontsize=7.9,
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
        zorder=7,
    )

    ax_pop.set_xticks(x)
    ax_pop.set_xticklabels([lbl for _, lbl in basins_plot], fontsize=9.8, fontweight="bold")
    ax_pop.set_ylabel("Equilibrium basin population (%)")
    ax_pop.set_title(r"(c) Basin Populations & $\Delta F$ Parity (2 fs vs 4 fs HMR)", pad=8)
    ax_pop.set_ylim(0.0, max(100.0, max(max(p2), max(p4)) * 1.44))
    ax_pop.legend(loc="upper left", bbox_to_anchor=(0.0, 0.78), fontsize=8.1)

    # ------------------------------------------------------------------
    # Panel (d): Backbone ψ(t) Basin Hopping & Trans-Amide |ω₁(t)| Planarity
    # ------------------------------------------------------------------
    style_axes(ax_tr)
    tr4 = read_csv_rows(data_dir / "summary_dihed_trace_4fs_hmr.csv")
    t4 = np.array([float(r["time_ns"]) for r in tr4])
    psi4 = np.array([float(r["psi_deg"]) for r in tr4])
    om4 = np.array([float(r["abs_omega1_deg"]) for r in tr4])

    ax_tr.axhspan(90.0, 180.0, color=COBALT, alpha=0.08, zorder=1)
    ax_tr.axhspan(-180.0, -120.0, color=COBALT, alpha=0.08, zorder=1)
    ax_tr.axhspan(-90.0, 50.0, color=AMBER, alpha=0.08, zorder=1)

    ax_tr.scatter(t4, psi4, s=7.5, color=TEAL, alpha=0.66, edgecolors="none", label=r"4 fs HMR $\psi(t)$", zorder=4)
    ax_tr.plot(t4, om4, color=NAVY, linewidth=0.95, alpha=0.84, label=r"Peptide planarity $|\omega_1(t)|$", zorder=5)

    # Place band labels in crisp opaque pills in uncluttered regions
    ax_tr.text(
        t4[-1] * 0.98,
        103.0,
        r"$\beta / P_{\mathrm{II}}$ band",
        ha="right",
        va="center",
        fontsize=8.0,
        color=COBALT,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#BFDBFE", alpha=0.93, lw=0.7),
        zorder=8,
    )
    ax_tr.text(
        t4[-1] * 0.98,
        -75.0,
        r"$\alpha_R$ helix band",
        ha="right",
        va="center",
        fontsize=8.0,
        color="#B45309",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#FDE68A", alpha=0.93, lw=0.7),
        zorder=8,
    )

    ax_tr.set_xlim(0.0, t4[-1])
    ax_tr.set_ylim(-185.0, 194.0)
    ax_tr.set_yticks([-180, -120, -60, 0, 60, 120, 180])
    ax_tr.set_xlabel("Production time $t$ (ns)")
    ax_tr.set_ylabel(r"Dihedral angle $\psi(t)$, $|\omega_1(t)|$ (deg)")
    ax_tr.set_title(r"(d) Conformational Transitions & Amide Planarity (4 fs HMR)", pad=8)
    ax_tr.legend(loc="lower right", fontsize=8.0)

    fig.suptitle(
        f"Solvated Alanine Dipeptide (AMBER ff99SB-ILDN + {n_mol} TIP3P Waters, 300 K): 2 fs Standard vs 4 fs HMR",
        fontsize=12.4,
        fontweight="bold",
        color=NAVY,
        y=0.955,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_hmr_units_figure(data_dir: Path, out_path: Path) -> None:
    run_rows = {r["run_id"]: r for r in read_csv_rows(data_dir / "summary_runs.csv")}
    nve_rows = {r["case_id"]: r for r in read_csv_rows(data_dir / "nve_stability.csv")}
    sp_rows = read_csv_rows(data_dir / "unit_invariance_sp.csv")
    traj_rows = read_csv_rows(data_dir / "unit_invariance_traj.csv")
    parity = read_csv_rows(data_dir / "summary_hmr_parity.csv")[0]

    r2 = run_rows["2fs_std"]
    r4 = run_rows["4fs_hmr"]

    fig, (ax_nve, ax_spd, ax_uni) = plt.subplots(1, 3, figsize=(16.0, 5.0), dpi=300)
    fig.subplots_adjust(wspace=0.40)

    # ------------------------------------------------------------------
    # Panel (a): 100 ps Microcanonical NVE Energy Conservation
    # ------------------------------------------------------------------
    style_axes(ax_nve)
    nve_cfg = [
        ("nve_2fs_std",   NAVY,    "-",  "2 fs Standard (1.008 u)"),
        ("nve_4fs_hmr",   TEAL,    "-",  "4 fs HMR (3.024 u)"),
        ("nve_4fs_nohmr", CRIMSON, "--", "4 fs No-HMR (1.008 u)"),
    ]
    t_max_nve = 0.0
    max_amp = 0.005
    for cid, col, ls, lbl in nve_cfg:
        tr = read_csv_rows(data_dir / f"nve_trace_{cid}.csv")
        t_ps = np.array([float(r["time_ps"]) for r in tr])
        # Center around trajectory mean so symplectic shadow fluctuations sit cleanly around 0
        dE_raw = np.array([float(r["dE_per_atom_kjmol"]) for r in tr])
        dE = dE_raw - np.mean(dE_raw)
        t_max_nve = max(t_max_nve, float(t_ps[-1]))
        max_amp = max(max_amp, float(np.max(np.abs(dE))))
        ax_nve.plot(t_ps, dE, color=col, linestyle=ls, linewidth=1.55, alpha=0.92, label=lbl, zorder=4)

    ax_nve.axhline(0.0, color=SLATE, linestyle=":", linewidth=0.9, zorder=1)
    y_lim = max(0.012, max_amp * 1.85)
    ax_nve.set_xlim(0.0, max(t_max_nve, 1.0))
    ax_nve.set_ylim(-y_lim * 0.95, y_lim * 1.15)
    ax_nve.set_xlabel("NVE integration time $t$ (ps)")
    ax_nve.set_ylabel(r"Energy fluctuation $(E - \langle E \rangle)/N$ (kJ mol$^{-1}$ atom$^{-1}$)")
    ax_nve.set_title("(a) 100 ps NVE Symplectic Energy Conservation", pad=8)
    ax_nve.legend(loc="upper left", fontsize=7.9)

    dr2 = abs(float(nve_rows["nve_2fs_std"]["drift_kjmol_ns_dof"]))
    dr4 = abs(float(nve_rows["nve_4fs_hmr"]["drift_kjmol_ns_dof"]))
    ax_nve.text(
        0.97,
        0.05,
        f"Linear drift $|dE/dt|$ (kJ mol$^{{-1}}$ ns$^{{-1}}$ DOF$^{{-1}}$):\n"
        f"2 fs Std: {dr2:.3f}  |  4 fs HMR: {dr4:.3f}",
        transform=ax_nve.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.4,
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.94, lw=0.7),
        zorder=7,
    )

    # ------------------------------------------------------------------
    # Panel (b): GPU Throughput (ns/day) & Constraint Precision
    # ------------------------------------------------------------------
    style_axes(ax_spd)
    x_pos = np.array([0.0, 1.0])
    w = 0.32
    peak_vals = [float(r2["peak_ns_day"]), float(r4["peak_ns_day"])]
    eff_vals = [float(r2["eff_ns_day"]), float(r4["eff_ns_day"])]
    sp_pk = float(parity["speedup_peak"])
    sp_ef = float(parity["speedup_eff"])

    ax_spd.bar(
        x_pos - w / 2 - 0.02,
        peak_vals,
        width=w,
        color=[NAVY, TEAL],
        edgecolor="white",
        linewidth=0.8,
        label="Peak GPU (step_many!)",
        zorder=3,
    )
    ax_spd.bar(
        x_pos + w / 2 + 0.02,
        eff_vals,
        width=w,
        color=[COBALT, "#4DB6AC"],
        edgecolor="white",
        linewidth=0.8,
        alpha=0.88,
        label="Effective production (incl. I/O)",
        zorder=3,
    )

    for i in range(2):
        ax_spd.text(
            x_pos[i] - w / 2 - 0.02,
            peak_vals[i] + 90.0,
            f"{peak_vals[i]:.0f}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=NAVY if i == 0 else "#0F766E",
        )
        ax_spd.text(
            x_pos[i] + w / 2 + 0.02,
            eff_vals[i] + 90.0,
            f"{eff_vals[i]:.0f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            color=SLATE,
        )

    # Speedup callout in clean upper-center space
    ax_spd.annotate(
        f"{sp_pk:.2f}× peak speedup\n({sp_ef:.2f}× end-to-end)",
        xy=(1.0 - w / 2 - 0.02, peak_vals[1] * 0.90),
        xytext=(0.06, peak_vals[1] * 0.95),
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FDFA", edgecolor=TEAL, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.35, connectionstyle="arc3,rad=-0.10"),
        zorder=7,
    )

    # Constraint precision badge cleanly placed well above the 2646 bar label (no overlap!)
    doh_tex = fmt_sci_tex(float(r4["max_dOH_nm"]))
    dxh_tex = fmt_sci_tex(float(r4["max_dXH_nm"]))
    c_box = (
        "4 fs HMR max errors (0 NaNs):\n"
        rf"SETTLE $|\Delta r_{{\mathrm{{OH}}}}| = {doh_tex}$ nm" + "\n"
        rf"Clusters $|\Delta r_{{\mathrm{{XH}}}}| = {dxh_tex}$ nm"
    )
    ax_spd.text(
        0.03,
        0.65,
        c_box,
        transform=ax_spd.transAxes,
        ha="left",
        va="top",
        fontsize=7.3,
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7),
        zorder=7,
    )

    ax_spd.set_xticks(x_pos)
    ax_spd.set_xticklabels(
        ["2 fs Standard\n($m_{\\mathrm{H}} = 1.008$ u)", "4 fs HMR\n($m_{\\mathrm{H}} = 3.024$ u)"],
        fontsize=9.3,
        fontweight="bold",
    )
    ax_spd.set_ylabel("GPU throughput (ns / day)")
    ax_spd.set_title("(b) RTX 3090 Speedup & Constraint Precision", pad=8)
    ax_spd.set_ylim(0.0, max(peak_vals) * 1.32)
    ax_spd.set_xlim(-0.55, 1.55)
    ax_spd.legend(loc="upper left", fontsize=7.6)

    # ------------------------------------------------------------------
    # Panel (c): Exact Unit-System Invariance Audit (GROMACS vs AMBER/AKMA)
    # ------------------------------------------------------------------
    style_axes(ax_uni)
    term_labels = [
        ("harmonic_bonds",     "Harmonic bonds"),
        ("harmonic_angles",    "Harmonic angles"),
        ("fourier_dihedrals",  "Fourier dihedrals"),
        ("harmonic_impropers", "Harmonic impropers"),
        ("c2_esp_coulomb",     r"C$^2$-ESP Coulomb"),
        ("lennard_jones_14",   "LJ + 1–4 scaling"),
        ("total_potential",    r"Total $U_{\mathrm{pot}}$"),
        ("forces_rms",         r"All $3N$ forces (RMS)"),
        ("virial_trace",       "Virial trace"),
    ]
    sp_lookup = {(r["precision"], r["term"]): float(r["rel_err"]) for r in sp_rows}
    max_traj_relU = max(float(r["rel_dU"]) for r in traj_rows)

    y_labels = [lbl for _, lbl in term_labels] + [r"NVE traj. $\max|\Delta U/U|$"]
    f64_errs = [max(sp_lookup[("Float64", k)], 1e-16) for k, _ in term_labels] + [max(max_traj_relU, 1e-16)]
    f32_errs = [max(sp_lookup[("Float32", k)], 1e-16) for k, _ in term_labels] + [np.nan]

    y = np.arange(len(y_labels), dtype=float)
    ax_uni.scatter(f64_errs, y, color=NAVY, s=48, marker="o", label="Float64 (exact)", zorder=5)
    ax_uni.hlines(y, 1e-17, f64_errs, color=NAVY, linewidth=1.35, alpha=0.65, zorder=4)

    valid_f32 = [i for i, v in enumerate(f32_errs) if np.isfinite(v)]
    ax_uni.scatter(
        [f32_errs[i] for i in valid_f32],
        [y[i] for i in valid_f32],
        color=AMBER,
        s=46,
        marker="D",
        edgecolor="white",
        linewidth=0.6,
        label="Float32 (:fixed64)",
        zorder=6,
    )

    ax_uni.axvline(1e-10, color=NAVY, linestyle="--", linewidth=1.1, alpha=0.65, zorder=2)
    ax_uni.axvline(1e-4, color=CRIMSON, linestyle=":", linewidth=1.25, alpha=0.82, zorder=2)
    # Place gate annotations vertically in open central whitespace (zero overlap with ticks or markers!)
    ax_uni.text(
        4.5e-11,
        4.5,
        r"F64 gate ($10^{-10}$)",
        fontsize=7.6,
        color=NAVY,
        rotation=90,
        ha="right",
        va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.82),
    )
    ax_uni.text(
        2.3e-4,
        3.5,
        r"F32 gate ($10^{-4}$)",
        fontsize=7.6,
        color=CRIMSON,
        rotation=90,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.82),
    )

    ax_uni.set_xscale("log")
    ax_uni.set_xlim(1e-16, 2e-3)
    ax_uni.set_xticks([1e-16, 1e-13, 1e-10, 1e-7, 1e-4])
    ax_uni.set_yticks(y)
    ax_uni.set_yticklabels(y_labels, fontsize=8.5)
    ax_uni.set_ylim(len(y_labels) - 0.35, -0.65)
    ax_uni.set_xlabel("Relative discrepancy (GROMACS vs AMBER/AKMA)")
    ax_uni.set_title("(c) Unit-System Invariance Audit", pad=8)
    ax_uni.legend(loc="lower right", fontsize=7.8)

    fig.suptitle(
        "4 fs Hydrogen Mass Repartitioning Stability, GPU Speedup & Unit-System Invariance (nm/kJ·mol⁻¹ vs Å/kcal·mol⁻¹)",
        fontsize=11.9,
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

    parser = argparse.ArgumentParser(description="Generate T13 publication figures.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=script_dir / "out",
        help="Directory containing T13 analyze.jl summary CSVs",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "docs" / "src" / "assets" / "tutorials",
        help="Output directory for PNG assets",
    )
    args = parser.parse_args()

    configure_style()
    fig1 = args.out_dir / "t13_ramachandran_hmr.png"
    fig2 = args.out_dir / "t13_hmr_speedup_units.png"

    plot_ramachandran_figure(args.data_dir, fig1)
    plot_hmr_units_figure(args.data_dir, fig2)
    print(f"Wrote {fig1}")
    print(f"Wrote {fig2}")


if __name__ == "__main__":
    main()
