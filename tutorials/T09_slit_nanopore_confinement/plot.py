#!/usr/bin/env python3
"""
Generate publication-grade 300-DPI figures for Tutorial T09:
Confined Fluids in Slit Nanopores — Oscillatory Solvation Layering & Anisotropic Diffusion.

Reads CSV outputs from `tutorials/T09_slit_nanopore_confinement/out/` (or $TUTORIAL_OUT)
and writes:
  - docs/src/assets/tutorials/t09_layering_solvation.png
  - docs/src/assets/tutorials/t09_anisotropic_transport.png
"""

import csv
import os
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

# Palette matching ParticleDynamics v1.0.0 documentation guidelines
NAVY = "#0F2942"
TEAL = "#00897B"
COBALT = "#1976D2"
AMBER = "#D97706"
CRIMSON = "#C62828"
SLATE = "#475569"
LIGHT_GRAY = "#E2E8F0"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10.0,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.4,
    "axes.labelcolor": NAVY,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "xtick.labelsize": 9.4,
    "ytick.labelsize": 9.4,
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "legend.fontsize": 8.4,
    "legend.frameon": True,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#CBD5E1",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "mathtext.fontset": "dejavusans",
})


def load_csv(path: Path):
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def load_metadata(path: Path):
    rows = load_csv(path)
    return {r["key"]: r["value"] for r in rows}


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.55, color=LIGHT_GRAY, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)


def make_layering_and_solvation_figure(out_dir: Path, assets_dir: Path):
    meta = load_metadata(out_dir / "metadata.csv")
    summary = load_csv(out_dir / "summary_sweep.csv")
    dens = load_csv(out_dir / "density_profiles.csv")

    rho_bulk = float(meta["rho_bulk"])
    P_bulk = float(meta["bulk_P_mean"])
    P_bulk_sem = float(meta["bulk_P_sem"])

    profiles = {}
    for r in dens:
        key = (r["kind"], round(float(r["H"]), 2))
        profiles.setdefault(key, []).append(
            (float(r["z"]), float(r["rho_z"]), float(r["rho_z_sem"]))
        )
    for key in profiles:
        profiles[key] = np.array(sorted(profiles[key], key=lambda t: t[0]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.3))
    fig.subplots_adjust(wspace=0.30)

    # ------------------------------------------------------------------
    # Panel (a): Stacked oscillatory density profiles rho(z)
    # ------------------------------------------------------------------
    style_axes(ax1)
    # Vertical spacing = 4.1 gives generous separation above 3.0-high contact peaks
    stack_specs = [
        ("smooth", 8.0, 0.0, TEAL, r"$H = 8.0\,\sigma$ (bulk center decay)", 2.95),
        ("smooth", 5.0, 4.1, COBALT, r"$H = 5.0\,\sigma$ (9–3 vs. FCC)", 3.05),
        ("smooth", 3.5, 8.2, CRIMSON, r"$H = 3.5\,\sigma$ (3 layers, peak)", 3.05),
        ("smooth", 3.0, 12.3, AMBER, r"$H = 3.0\,\sigma$ (2 layers, trough)", 2.75),
    ]

    for kind, H_val, y0, col, label, lbl_dy in stack_specs:
        arr = profiles.get((kind, round(H_val, 2)))
        if arr is None:
            continue
        z, rho = arr[:, 0], arr[:, 1]
        ax1.axhline(y0, color="#CBD5E1", lw=0.75, ls="-", zorder=1)
        ax1.fill_between(z, y0, y0 + rho, color=col, alpha=0.14, zorder=2)
        ax1.plot(z, y0 + rho, color=col, lw=1.85, zorder=4,
                 label=(r"Steele 9–3 smooth wall" if H_val == 5.0 else None))
        # Subtle wall boundaries
        ax1.plot([-0.5 * H_val, -0.5 * H_val], [y0, y0 + 3.0], color=col, lw=0.9, ls=":", alpha=0.55)
        ax1.plot([0.5 * H_val, 0.5 * H_val], [y0, y0 + 3.0], color=col, lw=0.9, ls=":", alpha=0.55)

        if H_val == 8.0:
            ax1.plot([-1.95, 1.95], [y0 + rho_bulk, y0 + rho_bulk],
                     color=NAVY, lw=1.05, ls="--", alpha=0.88, zorder=5)
            ax1.text(0.0, y0 + rho_bulk + 0.36,
                     rf"$\rho_b^* = {rho_bulk:.2f}$",
                     ha="center", va="bottom", fontsize=8.3, color=NAVY, fontweight="bold")
        if H_val == 5.0 and ("atomistic", 5.0) in profiles:
            arr_a = profiles[("atomistic", 5.0)]
            ax1.plot(arr_a[:, 0], y0 + arr_a[:, 1], color=NAVY, lw=1.55, ls="--", zorder=5,
                     label=r"Frozen FCC(100) wall ($H=5\sigma$)")

        # Curve label positioned cleanly in whitespace without touching peaks
        if H_val in (8.0, 5.0):
            ax1.text(0.0, y0 + 2.45, label, ha="center", va="bottom",
                     fontsize=8.3, fontweight="bold", color=col)
        else:
            ax1.text(4.02, y0 + lbl_dy, label, ha="right", va="top",
                     fontsize=8.3, fontweight="bold", color=col)

    # Annotate interlayer spacing cleanly ABOVE the H = 3.5 sigma peaks
    if ("smooth", 3.5) in profiles:
        arr35 = profiles[("smooth", 3.5)]
        z35, r35 = arr35[:, 0], arr35[:, 1]
        r_mask = z35 > 0.45
        p_right = z35[r_mask][np.argmax(r35[r_mask])]
        y_arr = 8.2 + 3.32
        ax1.annotate("", xy=(p_right, y_arr), xytext=(0.0, y_arr),
                     arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.15))
        ax1.text(0.5 * p_right, y_arr + 0.14, rf"$\Delta z = {p_right:.2f}\,\sigma$",
                 ha="center", va="bottom", fontsize=8.2, color=NAVY, fontweight="bold")

    ax1.set_xlim(-4.15, 4.15)
    ax1.set_ylim(-0.35, 16.5)
    ax1.set_yticks([0.0, 2.0, 4.1, 6.1, 8.2, 10.2, 12.3, 14.3])
    ax1.set_yticklabels(["0", "2", "0", "2", "0", "2", "0", "2"])
    ax1.set_xlabel(r"Transverse coordinate $z / \sigma$")
    ax1.set_ylabel(r"Local number density $\rho(z)\,\sigma^3$ (offset vertically)")
    ax1.set_title("(a) Solvation Layering & Smooth vs. FCC Walls", pad=10)
    # Place legend cleanly in top-left open area above H = 3.0 left wing
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.995), ncol=1, fontsize=7.9,
               handlelength=1.8, borderpad=0.35)

    # ------------------------------------------------------------------
    # Panel (b): Oscillatory Solvation Pressure P_zz(H)
    # ------------------------------------------------------------------
    style_axes(ax2)
    smooth_rows = sorted([r for r in summary if r["kind"] == "smooth"],
                         key=lambda r: float(r["H"]))
    atom_rows = [r for r in summary if r["kind"] == "atomistic"]

    H_sm = np.array([float(r["H"]) for r in smooth_rows])
    Pw_sm = np.array([float(r["Pzz_wall_mean"]) for r in smooth_rows])
    Pw_sem = np.array([float(r["Pzz_wall_sem"]) for r in smooth_rows])
    Pv_sm = np.array([float(r["Pzz_vir_mean"]) for r in smooth_rows])
    Pv_sem = np.array([float(r["Pzz_vir_sem"]) for r in smooth_rows])
    nl_sm = np.array([int(r["n_layers"]) for r in smooth_rows])

    ax2.axhline(0.0, color=SLATE, lw=0.85, ls=":", alpha=0.75, zorder=1)
    ax2.axhspan(P_bulk - P_bulk_sem, P_bulk + P_bulk_sem, color=TEAL, alpha=0.14, zorder=1)
    ax2.axhline(P_bulk, color=TEAL, lw=1.25, ls="--", zorder=2,
                label=rf"Bulk $P_{{\mathrm{{bulk}}}} = {P_bulk:.2f}\,\varepsilon/\sigma^3$")

    ax2.plot(H_sm, Pw_sm, color=NAVY, lw=1.75, alpha=0.85, zorder=3)
    ax2.errorbar(H_sm, Pw_sm, yerr=Pw_sem, fmt="o", color=NAVY, markersize=6.2,
                 elinewidth=1.2, capsize=3.0, zorder=5,
                 label=r"Steele 9–3 wall $P_{zz}^{\mathrm{wall}} = F_{\mathrm{wall}}/A$")

    ax2.errorbar(H_sm, Pv_sm, yerr=Pv_sem, fmt="D", mfc="white", mec=COBALT, mew=1.4,
                 ecolor=COBALT, markersize=5.6, elinewidth=1.0, capsize=2.4, zorder=6,
                 label=r"Clausius virial $P_{zz}^{\mathrm{vir}}$")

    if atom_rows:
        ra = atom_rows[0]
        ax2.errorbar([float(ra["H"])], [float(ra["Pzz_wall_mean"])],
                     yerr=[float(ra["Pzz_wall_sem"])],
                     fmt="*", color=CRIMSON, markersize=11.0, elinewidth=1.3,
                     capsize=3.2, zorder=7,
                     label=r"Frozen FCC(100) wall ($H=5\sigma$)")

    # Label commensurate integer-layer peaks cleanly
    peak_annotations = []
    for k in range(len(H_sm)):
        left_ok = (k == 0) or (Pw_sm[k] > Pw_sm[k - 1])
        right_ok = (k < len(H_sm) - 1) and (Pw_sm[k] > Pw_sm[k + 1])
        if left_ok and right_ok and H_sm[k] <= 5.6:
            peak_annotations.append((H_sm[k], Pw_sm[k], nl_sm[k]))
            ax2.annotate(rf"$n={nl_sm[k]}$",
                         xy=(H_sm[k], Pw_sm[k]),
                         xytext=(H_sm[k], Pw_sm[k] + 0.16),
                         ha="center", va="bottom", fontsize=8.5,
                         fontweight="bold", color=NAVY)

    # Show mean solvation wavelength between the well-resolved n=4 (4.50) and n=5 (5.40) peaks
    if len(peak_annotations) >= 4:
        h_a, p_a, _ = peak_annotations[2]
        h_b, p_b, _ = peak_annotations[3]
        mean_lam = (peak_annotations[-1][0] - peak_annotations[0][0]) / (len(peak_annotations) - 1)
        y_per = max(p_a, p_b) + 0.45
        ax2.annotate("", xy=(h_b, y_per), xytext=(h_a, y_per),
                     arrowprops=dict(arrowstyle="<->", color=AMBER, lw=1.25))
        ax2.text(0.5 * (h_a + h_b), y_per + 0.08,
                 rf"$\bar{{\lambda}}_{{\mathrm{{solv}}}} = {mean_lam:.2f}\,\sigma$",
                 ha="center", va="bottom", fontsize=8.4, color=AMBER, fontweight="bold")

    y_min = min(np.min(Pw_sm - Pw_sem) - 0.35, -0.82)
    y_max = max(np.max(Pw_sm + Pw_sem) + 0.72, 2.75)
    ax2.axhspan(y_min, 0.0, color=CRIMSON, alpha=0.05, zorder=0)
    ax2.text(8.2, y_min + 0.10, r"Attractive solvation ($P_{zz} < 0$)",
             ha="right", va="bottom", fontsize=8.1, style="italic", color=CRIMSON)

    ax2.set_xlim(2.35, 8.35)
    ax2.set_ylim(y_min, y_max)
    ax2.set_xlabel(r"Slit width $H / \sigma$")
    ax2.set_ylabel(r"Normal pressure $P_{zz}\,(\varepsilon / \sigma^3)$")
    ax2.set_title("(b) Solvation Pressure & Mechanical–Virial Check", pad=10)
    ax2.legend(loc="upper right", fontsize=8.0, framealpha=0.95)

    out_path = assets_dir / "t09_layering_solvation.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Wrote {out_path}")


def make_anisotropic_transport_figure(out_dir: Path, assets_dir: Path):
    meta = load_metadata(out_dir / "metadata.csv")
    summary = load_csv(out_dir / "summary_sweep.csv")
    msd_rows = load_csv(out_dir / "msd_curves.csv")

    D_bulk = float(meta["bulk_D_mean"])
    D_bulk_sem = float(meta["bulk_D_sem"])

    curves = {}
    for r in msd_rows:
        h_key = r["H"] if r["kind"] == "bulk" else f"{float(r['H']):.2f}"
        key = (r["kind"], h_key)
        curves.setdefault(key, []).append((
            float(r["lag_t"]), float(r["msd_xy"]), float(r["msd_xy_sem"]),
            float(r["msd_z"]), float(r["msd_z_sem"]),
        ))
    for key in curves:
        curves[key] = np.array(sorted(curves[key], key=lambda t: t[0]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.3))
    fig.subplots_adjust(wspace=0.30)

    # ------------------------------------------------------------------
    # Panel (a): Anisotropic MSD <dr_||^2(t)> vs bounded <dz^2(t)>
    # ------------------------------------------------------------------
    style_axes(ax1)
    if ("bulk", "Inf") in curves:
        arr_b = curves[("bulk", "Inf")]
        ax1.plot(arr_b[:, 0], arr_b[:, 1], color=SLATE, lw=1.35, ls=":", zorder=2,
                 label=r"Bulk LJ $\langle\Delta r_\parallel^2\rangle$ ($4 D_{\mathrm{bulk}} t$)")

    plot_specs = [
        ("smooth", "8.00", TEAL, r"$H = 8.0\,\sigma$ (smooth)"),
        ("smooth", "5.00", COBALT, r"$H = 5.0\,\sigma$ (smooth)"),
        ("atomistic", "5.00", CRIMSON, r"$H = 5.0\,\sigma$ (frozen FCC)"),
        ("smooth", "3.00", AMBER, r"$H = 3.0\,\sigma$ (smooth)"),
    ]

    t_max = 0.0
    for kind, h_str, col, lbl in plot_specs:
        arr = curves.get((kind, h_str))
        if arr is None:
            continue
        t = arr[:, 0]
        t_max = max(t_max, float(t[-1]))
        mxy, sxy = arr[:, 1], arr[:, 2]
        mz, sz = arr[:, 3], arr[:, 4]

        ax1.plot(t, mxy, color=col, lw=2.0, ls="-", zorder=4, label=lbl)
        ax1.fill_between(t, mxy - sxy, mxy + sxy, color=col, alpha=0.13, zorder=3)

        ax1.plot(t, mz, color=col, lw=1.65, ls="--", zorder=4)
        ax1.fill_between(t, np.maximum(0.0, mz - sz), mz + sz, color=col, alpha=0.10, zorder=3)

    ax1.plot([], [], color=NAVY, lw=2.0, ls="-", label=r"Solid: lateral $\langle\Delta r_\parallel^2(t)\rangle$")
    ax1.plot([], [], color=NAVY, lw=1.65, ls="--", label=r"Dashed: transverse $\langle\Delta z^2(t)\rangle$")

    # Subtle direct family cues placed cleanly in open whitespace wedges
    ax1.text(t_max * 0.99, 5.10, r"Unbounded $\propto 4 D_\parallel t$",
             ha="right", va="center", fontsize=8.2, color=NAVY, style="italic",
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.2))
    ax1.text(t_max * 0.99, 1.88, r"Bounded $\langle\Delta z^2(t)\rangle \to 2\,\mathrm{Var}(z)$",
             ha="right", va="center", fontsize=8.0, color=SLATE, style="italic",
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.2))

    ax1.set_xlim(0.0, t_max * 1.04)
    ax1.set_ylim(0.0, 9.6)
    ax1.set_xlabel(r"Lag time $t / \tau$")
    ax1.set_ylabel(r"Mean-squared displacement ($\sigma^2$)")
    ax1.set_title(r"(a) Anisotropic MSD: Lateral vs. Transverse", pad=10)
    ax1.legend(loc="upper left", fontsize=7.9, ncol=1, framealpha=0.95)

    # ------------------------------------------------------------------
    # Panel (b): Lateral Diffusion D_||(H)/D_bulk + z-plateau inset
    # ------------------------------------------------------------------
    style_axes(ax2)
    smooth_rows = sorted([r for r in summary if r["kind"] == "smooth"],
                         key=lambda r: float(r["H"]))
    atom_rows = [r for r in summary if r["kind"] == "atomistic"]

    H_sm = np.array([float(r["H"]) for r in smooth_rows])
    D_sm = np.array([float(r["D_par_mean"]) for r in smooth_rows])
    D_sem = np.array([float(r["D_par_sem"]) for r in smooth_rows])
    mz_plat = np.array([float(r["msd_z_plateau"]) for r in smooth_rows])
    mz_2var = np.array([float(r["msd_z_static_2var"]) for r in smooth_rows])

    ratio = D_sm / D_bulk
    ratio_sem = ratio * np.hypot(D_sem / D_sm, D_bulk_sem / D_bulk)

    ax2.axhspan(1.0 - D_bulk_sem / D_bulk, 1.0 + D_bulk_sem / D_bulk,
                color=TEAL, alpha=0.14, zorder=1)
    ax2.axhline(1.0, color=TEAL, lw=1.25, ls="--", zorder=2,
                label=rf"Bulk $D_{{\mathrm{{bulk}}}} = {D_bulk:.4f}\,\sigma^2/\tau$")

    ax2.plot(H_sm, ratio, color=NAVY, lw=1.75, alpha=0.85, zorder=3)
    ax2.errorbar(H_sm, ratio, yerr=ratio_sem, fmt="o", color=NAVY, markersize=6.2,
                 elinewidth=1.2, capsize=3.0, zorder=5,
                 label=r"Smooth 9–3 wall $D_\parallel(H) / D_{\mathrm{bulk}}$")

    if atom_rows:
        ra = atom_rows[0]
        Da = float(ra["D_par_mean"])
        Da_sem = float(ra["D_par_sem"])
        ra_ratio = Da / D_bulk
        ra_sem = ra_ratio * np.hypot(Da_sem / Da, D_bulk_sem / D_bulk)
        ax2.errorbar([float(ra["H"])], [ra_ratio], yerr=[ra_sem],
                     fmt="*", color=CRIMSON, markersize=11.8, elinewidth=1.3,
                     capsize=3.2, zorder=7,
                     label=r"Frozen FCC(100) wall ($H=5\sigma$)")
        sm5 = [r for r in smooth_rows if abs(float(r["H"]) - 5.0) < 1e-2]
        if sm5:
            r5 = float(sm5[0]["D_par_mean"]) / D_bulk
            drop_pct = 100.0 * (1.0 - ra_ratio / r5)
            # Place annotation cleanly in open bottom-left whitespace to the LEFT of the star
            ax2.annotate(rf"$-{drop_pct:.0f}\%$ FCC vs. smooth" "\n(corrugation + wall model)",
                         xy=(4.88, ra_ratio),
                         xytext=(3.20, ra_ratio - 0.02),
                         arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.25),
                         fontsize=8.0, color=CRIMSON, fontweight="bold",
                         ha="center", va="center")

    ax2.set_xlim(2.35, 8.35)
    ax2.set_ylim(0.36, 1.28)
    ax2.set_xlabel(r"Slit width $H / \sigma$")
    ax2.set_ylabel(r"Normalized lateral diffusivity $D_\parallel(H) / D_{\mathrm{bulk}}$")
    ax2.set_title("(b) Confinement Suppression: Smooth vs. FCC Wall", pad=10)
    ax2.legend(loc="upper left", fontsize=8.0, framealpha=0.95)

    # Clean inset in lower-right open quadrant (H > 5.4, y < 0.78)
    ax_in = ax2.inset_axes([0.59, 0.10, 0.39, 0.37])
    ax_in.set_facecolor("white")
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)
    ax_in.grid(True, linestyle=":", linewidth=0.5, color=LIGHT_GRAY)
    H_grid = np.linspace(2.5, 8.2, 100)
    ax_in.plot(H_grid, (H_grid - 1.0) ** 2 / 6.0, color=AMBER, lw=1.35, ls="--",
               label=r"Uniform $(H-\sigma)^2/6$")
    ax_in.plot(H_sm, mz_2var, color=COBALT, lw=1.15, ls="-", alpha=0.85,
               label=r"$2\,\mathrm{Var}(z)$")
    ax_in.scatter(H_sm, mz_plat, color=NAVY, s=18, zorder=5, label=r"$\langle\Delta z^2\rangle_\infty$")
    ax_in.set_xlabel(r"$H/\sigma$", fontsize=7.6, labelpad=1.5)
    ax_in.set_ylabel(r"$\langle\Delta z^2\rangle_\infty$", fontsize=7.6, labelpad=1.5)
    ax_in.tick_params(labelsize=7.2)
    ax_in.legend(loc="upper left", fontsize=6.7, frameon=True, framealpha=0.92,
                 handlelength=1.3, borderpad=0.25, labelspacing=0.18)

    out_path = assets_dir / "t09_anisotropic_transport.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Wrote {out_path}")


def main():
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent.parent
    out_env = os.environ.get("TUTORIAL_OUT", "").strip()
    out_dir = Path(out_env) if out_env else (script_dir / "out")
    assets_dir = repo_root / "docs" / "src" / "assets" / "tutorials"
    assets_dir.mkdir(parents=True, exist_ok=True)

    make_layering_and_solvation_figure(out_dir, assets_dir)
    make_anisotropic_transport_figure(out_dir, assets_dir)


if __name__ == "__main__":
    main()
