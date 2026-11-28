#!/usr/bin/env python3
"""
Tutorial T03: Publication-Grade 300-DPI Figure Generator
Produces:
  - docs/src/assets/tutorials/t03_jarzynski_work_free_energy.png
  - docs/src/assets/tutorials/t03_hummer_szabo_pmf.png

Usage:
  python3 tutorials/T03_jarzynski_free_energy/plot.py
"""

from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Shared ParticleDynamics v1.0.0 tutorial palette
NAVY = "#0F2942"
TEAL = "#00897B"
COBALT = "#1976D2"
AMBER = "#D97706"
CRIMSON = "#C62828"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"
GRID_COLOR = "#E2E8F0"

SPEED_STYLE = {
    "slow":     {"color": COBALT,  "marker": "o", "label": r"Slow ($v = 0.025$)"},
    "moderate": {"color": TEAL,    "marker": "s", "label": r"Moderate ($v = 0.050$)"},
    "fast":     {"color": AMBER,   "marker": "^", "label": r"Fast ($v = 0.100$)"},
    "vfast":    {"color": CRIMSON, "marker": "D", "label": r"Very fast ($v = 0.167$)"},
}
SPEED_ORDER = ["slow", "moderate", "fast", "vfast"]


def setup_style():
    plt.rcParams.update({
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
        "legend.fontsize": 9.2,
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CBD5E1",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.12,
    })


def read_csv_rows(path: Path):
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def load_data(out_dir: Path):
    meta = {r["key"]: r["value"] for r in read_csv_rows(out_dir / "metadata.csv")}
    summary_rows = read_csv_rows(out_dir / "analysis_summary.csv")
    summary = {r["speed"]: r for r in summary_rows}

    work_by_speed = {s: [] for s in SPEED_ORDER}
    for r in read_csv_rows(out_dir / "work_samples.csv"):
        s = r["speed"]
        if s in work_by_speed:
            work_by_speed[s].append(float(r["W"]))
    work_by_speed = {s: np.array(v, dtype=np.float64) for s, v in work_by_speed.items()}

    hs_by_speed = {s: [] for s in SPEED_ORDER}
    for r in read_csv_rows(out_dir / "hs_pmf.csv"):
        s = r["speed"]
        if s in hs_by_speed:
            hs_by_speed[s].append((
                float(r["x"]),
                float(r["U0_exact"]),
                float(r["G0_hs"]),
                float(r["G0_hs_sem"]),
                float(r["err"]),
            ))
    hs_by_speed = {s: np.array(v, dtype=np.float64) for s, v in hs_by_speed.items()}

    df_by_speed = {s: [] for s in SPEED_ORDER}
    for r in read_csv_rows(out_dir / "df_exact_profile.csv"):
        s = r["speed"]
        if s in df_by_speed:
            df_by_speed[s].append((
                float(r["lambda"]),
                float(r["dF_exact"]),
                float(r["dF_JE"]),
                float(r["dF_JE_sem"]),
                float(r["W_mean"]),
            ))
    df_by_speed = {s: np.array(v, dtype=np.float64) for s, v in df_by_speed.items()}

    return meta, summary, work_by_speed, hs_by_speed, df_by_speed


def make_figure_1(meta, summary, work_by_speed, out_path: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0), gridspec_kw={"wspace": 0.25})

    dF_exact = float(summary["slow"]["dF_exact"])
    M = int(meta["M"])

    # ---- Panel (a): Work Distributions P(W) ----
    all_w = np.concatenate([work_by_speed[s] for s in SPEED_ORDER])
    w_lo = max(np.percentile(all_w, 0.05) - 0.4, dF_exact - 4.2)
    w_hi = np.percentile(all_w, 99.85) + 0.5
    bins = np.linspace(w_lo, w_hi, 85)
    centers = 0.5 * (bins[:-1] + bins[1:])

    # Highlight rare W < dF_exact tail region
    ax1.axvspan(w_lo, dF_exact, color=COBALT, alpha=0.06, zorder=0)

    peak_max = 0.0
    for s in SPEED_ORDER:
        st = SPEED_STYLE[s]
        W = work_by_speed[s]
        hist, _ = np.histogram(W, bins=bins, density=True)
        peak_max = max(peak_max, float(hist.max()))
        W_mean = float(summary[s]["W_mean"])
        W_skew = float(summary[s]["W_skew"])
        lbl = f"{st['label']}  ($\\gamma_1={W_skew:+.2f}$)"
        ax1.fill_between(centers, hist, color=st["color"], alpha=0.14, zorder=2)
        ax1.plot(centers, hist, color=st["color"], lw=2.0, label=lbl, zorder=3)
        # Mark mean work along x-axis baseline
        ax1.plot([W_mean], [0.006], marker="v", ms=6.5, color=st["color"],
                 markeredgecolor="white", markeredgewidth=0.6, zorder=5, clip_on=False)

    ax1.axvline(dF_exact, color=NAVY, ls="--", lw=2.0, zorder=4,
                label=rf"Exact $\Delta F = {dF_exact:.3f}\,k_B T$")

    ax1.annotate(
        "Rare $W < \\Delta F$ tail\n(dominates $\\langle e^{-\\beta W}\\rangle$)",
        xy=(dF_exact - 0.12, 0.62 * peak_max),
        xytext=(w_lo + 0.20, 0.80 * peak_max),
        fontsize=8.6,
        color=NAVY,
        fontweight="medium",
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.1, connectionstyle="arc3,rad=-0.12"),
    )

    ax1.set_xlim(w_lo, w_hi + 0.8)
    ax1.set_ylim(0.0, peak_max * 1.28)
    ax1.set_xlabel(r"Nonequilibrium Work $W$ ($k_B T$)")
    ax1.set_ylabel(r"Probability Density $P(W)$")
    ax1.set_title(f"(a) Work Distributions ($M = {M:,}$ GPU Trajectories)", pad=9)
    ax1.grid(True, color=GRID_COLOR, lw=0.7, ls="-", alpha=0.8)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # ---- Panel (b): Estimators vs Pulling Velocity ----
    vels = np.array([float(summary[s]["velocity"]) for s in SPEED_ORDER])
    w_mean = np.array([float(summary[s]["W_mean"]) for s in SPEED_ORDER])
    w_se = np.array([float(summary[s]["W_mean_se"]) for s in SPEED_ORDER])
    df_je = np.array([float(summary[s]["dF_JE"]) for s in SPEED_ORDER])
    df_je_se = np.array([float(summary[s]["dF_JE_boot_se"]) for s in SPEED_ORDER])
    df_cum2 = np.array([float(summary[s]["dF_cum2"]) for s in SPEED_ORDER])
    df_cum2_se = np.array([float(summary[s]["dF_cum2_se"]) for s in SPEED_ORDER])
    max_fl_err = max(float(summary[s]["first_law_mean_err"]) for s in SPEED_ORDER)
    fl_exp = int(np.floor(np.log10(max_fl_err)))
    fl_mant = max_fl_err / (10.0 ** fl_exp)

    ax2.axhspan(dF_exact - 0.05, dF_exact + 0.05, color=NAVY, alpha=0.10, zorder=1,
                label=r"$\Delta F_{\mathrm{exact}} \pm 0.05\,k_B T$")
    ax2.axhline(dF_exact, color=NAVY, ls="--", lw=1.8, zorder=2)

    ax2.errorbar(
        vels, w_mean, yerr=2.0 * w_se, fmt="s-", color=CRIMSON, lw=2.0, ms=6.5,
        capsize=3.5, elinewidth=1.2, zorder=4,
        label=r"Mean work $\langle W \rangle$ (2nd Law: $\langle W \rangle > \Delta F$)",
    )
    ax2.errorbar(
        vels, df_cum2, yerr=2.0 * df_cum2_se, fmt="^--", color=AMBER, lw=1.9, ms=7.0,
        capsize=3.5, elinewidth=1.2, zorder=4,
        label=r"2nd cumulant $\langle W \rangle - \frac{\beta}{2}\sigma_W^2$",
    )
    ax2.errorbar(
        vels, df_je, yerr=2.0 * df_je_se, fmt="o-", color=TEAL, lw=2.2, ms=7.2,
        markeredgecolor="white", markeredgewidth=0.8,
        capsize=4.0, elinewidth=1.4, zorder=5,
        label=r"Jarzynski $-\beta^{-1}\ln\langle e^{-\beta W}\rangle$ ($\pm 2\sigma$)",
    )

    # Annotate W_diss arrow at fastest pulling speed
    v_last = vels[-1]
    w_diss_last = w_mean[-1] - dF_exact
    ax2.annotate(
        "",
        xy=(v_last, w_mean[-1] - 0.09),
        xytext=(v_last, dF_exact + 0.09),
        arrowprops=dict(arrowstyle="<->", color=SLATE, lw=1.3),
    )
    ax2.text(
        v_last - 0.006, 0.5 * (w_mean[-1] + dF_exact),
        rf"$W_{{\mathrm{{diss}}}} = {w_diss_last:.2f}\,k_B T$",
        ha="right", va="center", fontsize=8.9, color=SLATE, fontweight="semibold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.94),
    )

    # Discrete-time shadow-work badge (Sivak, Chodera & Crooks 2013)
    ax2.text(
        0.025, 0.965,
        rf"Shadow work: $\max|\langle\Delta E - W - Q\rangle| = {fl_mant:.1f}\times 10^{{{fl_exp}}}\,k_B T$",
        transform=ax2.transAxes, ha="left", va="top", fontsize=8.3, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=LIGHT_BG, edgecolor="#CBD5E1"),
    )

    ax2.set_xlim(0.012, vels[-1] * 1.12)
    y_bot = min(dF_exact - 0.45, float(df_je.min()) - 0.40)
    y_top = float(w_mean.max()) + 1.35
    ax2.set_ylim(y_bot, y_top)
    ax2.set_xlabel(r"Trap Pulling Velocity $v = (\lambda_1 - \lambda_0)/\tau$")
    ax2.set_ylabel(r"Free Energy / Work ($k_B T$)")
    ax2.set_title("(b) Jarzynski Equality vs. 2nd-Order Cumulant", pad=9)
    ax2.grid(True, color=GRID_COLOR, lw=0.7, ls="-", alpha=0.8)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.012, 0.875), fontsize=8.5, frameon=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


def make_figure_2(meta, summary, hs_by_speed, df_by_speed, out_path: Path):
    fig = plt.figure(figsize=(12.8, 5.4))
    gs_outer = GridSpec(1, 2, figure=fig, wspace=0.25, width_ratios=[1.05, 1.0])
    gs_left = gs_outer[0].subgridspec(2, 1, height_ratios=[3.3, 1.05], hspace=0.08)

    ax_pmf = fig.add_subplot(gs_left[0])
    ax_res = fig.add_subplot(gs_left[1], sharex=ax_pmf)
    ax_df = fig.add_subplot(gs_outer[1])

    Eb = float(meta["Eb"])
    a = float(meta["a"])
    c = float(meta["c"])

    # Dense exact analytical U0(x)
    x_dense = np.linspace(-1.42, 1.42, 400)
    u0_dense = Eb * ((x_dense / a) ** 2 - 1.0) ** 2 - c * (x_dense / a)

    # ---- Panel (a): Hummer–Szabo PMF Reconstruction ----
    ax_pmf.plot(x_dense, u0_dense, color=NAVY, lw=2.5, zorder=4,
                label=r"Exact $U_0(x) = E_b(x^2-1)^2 - c x$")

    # Plot slow, moderate, fast with clean striding so markers never crowd
    for s, offset in [("slow", 0), ("moderate", 1), ("fast", 2)]:
        arr = hs_by_speed[s]
        x = arr[:, 0]
        g0 = arr[:, 2]
        sem = arr[:, 3]
        err = arr[:, 4]
        st = SPEED_STYLE[s]
        max_e = float(np.nanmax(np.abs(err)))
        idx = np.arange(offset, len(x), 3)
        ax_pmf.errorbar(
            x[idx], g0[idx], yerr=2.0 * sem[idx],
            fmt=st["marker"], color=st["color"], ms=5.0,
            markeredgecolor="white", markeredgewidth=0.5,
            capsize=2.2, elinewidth=1.0, alpha=0.92, zorder=5,
            label=f"HS {s} (max $|\\Delta| = {max_e:.3f}\\,k_B T$)",
        )
        ax_res.plot(x, err, color=st["color"], lw=1.4, alpha=0.9)
        ax_res.fill_between(x, err - 2.0 * sem, err + 2.0 * sem, color=st["color"], alpha=0.14)

    # Annotate barrier peak potential and forward barrier height on U0(x)
    x_bar = x_dense[np.argmax(u0_dense[(x_dense > -0.5) & (x_dense < 0.5)]) + np.where(x_dense > -0.5)[0][0]]
    u_bar = Eb * ((x_bar / a) ** 2 - 1.0) ** 2 - c * (x_bar / a)
    u_left = float(np.min(u0_dense[x_dense < -0.3]))
    ax_pmf.annotate(
        rf"Barrier peak ($U_0={u_bar:.2f},\;\Delta U_f={u_bar - u_left:.2f}\,k_B T$)",
        xy=(x_bar, u_bar),
        xytext=(0.18, u_bar + 0.85),
        fontsize=8.5, color=NAVY, fontweight="medium",
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0),
    )

    ax_pmf.set_ylim(-1.75, 5.7)
    ax_pmf.set_ylabel(r"Potential of Mean Force $G_0(x)$ ($k_B T$)")
    ax_pmf.set_title("(a) Hummer–Szabo (2001) Equilibrium PMF Reconstruction", pad=9)
    ax_pmf.grid(True, color=GRID_COLOR, lw=0.7, alpha=0.8)
    ax_pmf.legend(loc="lower left", fontsize=8.4, frameon=True)
    ax_pmf.spines["top"].set_visible(False)
    ax_pmf.spines["right"].set_visible(False)
    plt.setp(ax_pmf.get_xticklabels(), visible=False)

    # Residual strip
    ax_res.axhline(0.0, color=NAVY, lw=1.0, ls="-")
    ax_res.axhline(0.15, color=SLATE, lw=0.9, ls="--", alpha=0.7)
    ax_res.axhline(-0.15, color=SLATE, lw=0.9, ls="--", alpha=0.7)
    ax_res.axhspan(-0.15, 0.15, color=TEAL, alpha=0.06)
    ax_res.text(1.36, 0.165, r"$\pm 0.15\,k_B T$ target", ha="right", va="bottom",
                fontsize=7.6, color=SLATE)
    ax_res.set_xlim(-1.40, 1.40)
    ax_res.set_ylim(-0.24, 0.26)
    ax_res.set_yticks([-0.15, 0.0, 0.15])
    ax_res.set_xlabel(r"Reaction Coordinate $x$")
    ax_res.set_ylabel(r"$G_0 - U_0$", fontsize=9.5)
    ax_res.grid(True, color=GRID_COLOR, lw=0.6, alpha=0.8)
    ax_res.spines["top"].set_visible(False)
    ax_res.spines["right"].set_visible(False)

    # ---- Panel (b): Free Energy & Mean Work Profile Along lambda ----
    arr_ref = df_by_speed["slow"]
    lam_ref = arr_ref[:, 0]
    df_ex_ref = arr_ref[:, 1]

    # Plot mean work <W(lambda)> (dashed) for all 4 speeds
    for s in SPEED_ORDER:
        arr = df_by_speed[s]
        lam = arr[:, 0]
        w_m = arr[:, 4]
        st = SPEED_STYLE[s]
        ax_df.plot(lam, w_m, color=st["color"], ls="--", lw=1.8, alpha=0.90,
                   label=rf"$\langle W(\lambda)\rangle$ — {st['label']}")

    # Exact Delta F(lambda)
    ax_df.plot(lam_ref, df_ex_ref, color=NAVY, lw=2.6, zorder=5,
               label=r"Exact $\Delta F_{\mathrm{exact}}(\lambda)$")

    # Overlaid Jarzynski Delta F_JE(lambda) markers for slow & fast
    for s, skip, offset, ms in [("slow", 6, 0, 4.7), ("fast", 6, 3, 5.1)]:
        arr = df_by_speed[s]
        idx = np.arange(offset, len(arr), skip)
        if idx[-1] != len(arr) - 1:
            idx = np.append(idx, len(arr) - 1)
        st = SPEED_STYLE[s]
        ax_df.errorbar(
            arr[idx, 0], arr[idx, 2], yerr=2.0 * arr[idx, 3],
            fmt=st["marker"], color=st["color"], ms=ms,
            markeredgecolor="white", markeredgewidth=0.5,
            capsize=2.0, elinewidth=1.0, zorder=6,
            label=rf"$\Delta F_{{\mathrm{{JE}}}}(\lambda)$ ({s})",
        )

    # Shade barrier-crossing dissipation zone
    ax_df.axvspan(-0.25, 0.35, color=AMBER, alpha=0.07, zorder=0)
    y_max_df = float(df_by_speed["vfast"][:, 4].max()) + 0.65
    ax_df.text(
        0.05, y_max_df - 0.12, "Barrier\ncrossing", ha="center", va="top",
        fontsize=8.5, color="#92400E", fontweight="medium",
    )

    ax_df.set_xlim(-1.55, 1.55)
    y_min_df = min(float(df_ex_ref.min()) - 0.45, -3.75)
    ax_df.set_ylim(y_min_df, y_max_df)
    ax_df.set_xlabel(r"Optical Trap Center $\lambda(t)$")
    ax_df.set_ylabel(r"Cumulative Work / Free Energy ($k_B T$)")
    ax_df.set_title(r"(b) Work Dissipation & $\Delta F(\lambda)$ Along Pulling Path", pad=9)
    ax_df.grid(True, color=GRID_COLOR, lw=0.7, alpha=0.8)
    ax_df.legend(loc="lower left", fontsize=8.0, ncol=1, frameon=True)
    ax_df.spines["top"].set_visible(False)
    ax_df.spines["right"].set_visible(False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    setup_style()
    tutorial_dir = Path(__file__).resolve().parent
    repo_root = tutorial_dir.parent.parent
    out_dir = tutorial_dir / "out"
    assets_dir = repo_root / "docs" / "src" / "assets" / "tutorials"

    meta, summary, work_by_speed, hs_by_speed, df_by_speed = load_data(out_dir)
    make_figure_1(meta, summary, work_by_speed, assets_dir / "t03_jarzynski_work_free_energy.png")
    make_figure_2(meta, summary, hs_by_speed, df_by_speed, assets_dir / "t03_hummer_szabo_pmf.png")


if __name__ == "__main__":
    main()
