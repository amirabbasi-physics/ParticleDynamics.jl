#!/usr/bin/env python3
"""Render eye-catching studio Fresnel dashboard movies (MP4) for flagship tutorials.

Each movie follows the exact aesthetic of ``examples/kg_fresnel_movie.py``:
* Left half: studio path-traced Fresnel trajectory (``fresnel.light.lightbox()``,
  ``#f7f9fc`` clean canvas, tactile rough spheres & minimum-image bonds, subtle
  cinematic camera sway on 3D boxes, crisp live timestamp).
* Right half: live-animated scientific validation curves drawing frame-by-frame
  against dashed peer-reviewed reference lines, with a live running-average
  legend and final translucent validation summary badge.
* Encoded to web-ready fast-start H.264 MP4 (1280x720, 24 fps, ~1.5-2.5 MB).

Usage::

    python tutorials/render_movies.py --media-dir /path/to/media \\
        --p2-root /path/to/plan-p2 --out-dir docs/src/assets/tutorials \\
        --targets T06 T07 T12 --threads 16
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Callable

import gsd.hoomd
import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _fresnel_studio as fs  # noqa: E402
import render_snapshots as rs  # noqa: E402


def _make_dashboard_fig(title: str, subtitle: str, width: int = 1280, height: int = 720):
    fs.apply_matplotlib_style()
    dpi = 100
    fig = Figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor=fs.BG_HEX)
    canvas = FigureCanvasAgg(fig)
    fig.text(0.5, 0.962, title, color=fs.TEXT_HEX, fontsize=20, fontweight="bold", ha="center", va="top")
    fig.text(0.5, 0.908, subtitle, color=fs.MUTED_HEX, fontsize=12.5, ha="center", va="top")
    gs = fig.add_gridspec(
        2, 2, width_ratios=(1.15, 1.0),
        left=0.025, right=0.965, bottom=0.10, top=0.84, wspace=0.12, hspace=0.44,
    )
    ax_ren = fig.add_subplot(gs[:, 0])
    ax_top = fig.add_subplot(gs[0, 1])
    ax_bot = fig.add_subplot(gs[1, 1])
    ax_ren.set_facecolor(fs.BG_HEX)
    ax_ren.set_axis_off()
    im = ax_ren.imshow(np.zeros((32, 32, 4), dtype=np.uint8), interpolation="bilinear")
    tb = ax_ren.get_subplotspec().get_position(fig)
    cap = fig.text(tb.x0 + 0.5 * tb.width, 0.045, "", ha="center", va="center",
                   color=fs.TEXT_HEX, fontsize=20, fontweight="bold")
    fs.style_dashboard_axis(ax_top, tick_size=11)
    fs.style_dashboard_axis(ax_bot, tick_size=11)
    return fig, canvas, ax_ren, im, cap, ax_top, ax_bot


def _stream_movie(
    out_mp4: Path,
    n_frames: int,
    render_frame_fn: Callable[[int], tuple[np.ndarray, str]],
    update_plots_fn: Callable[[int], None],
    fig: Figure,
    canvas: FigureCanvasAgg,
    im,
    cap,
    badge_patch,
    badge_texts,
    *,
    fps: int = 24,
    hold_sec: float = 1.5,
    width: int = 1280,
    height: int = 720,
    crf: int = 24,
) -> None:
    t0 = time.time()
    n_hold = max(1, int(round(hold_sec * fps)))
    with fs.FFmpegWriter(out_mp4, width, height, fps=fps, crf=crf) as writer:
        last_img = None
        last_cap = ""
        for k in range(n_frames):
            img, cap_text = render_frame_fn(k)
            last_img, last_cap = img, cap_text
            im.set_data(img)
            im.set_extent((0, img.shape[1], img.shape[0], 0))
            im.axes.set_xlim(0, img.shape[1])
            im.axes.set_ylim(img.shape[0], 0)
            cap.set_text(cap_text)
            update_plots_fn(k)
            badge_patch.set_visible(False)
            for bt in badge_texts:
                bt.set_visible(False)
            canvas.draw()
            writer.write(np.asarray(canvas.buffer_rgba(), dtype=np.uint8).tobytes())
        # Final validation hold
        if last_img is not None:
            badge_patch.set_visible(True)
            for bt in badge_texts:
                bt.set_visible(True)
            canvas.draw()
            hold_bytes = np.asarray(canvas.buffer_rgba(), dtype=np.uint8).tobytes()
            for _ in range(n_hold):
                writer.write(hold_bytes)
    dt = time.time() - t0
    mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"  -> {out_mp4.name} ({mb:.2f} MB, {n_frames + n_hold} frames in {dt:.1f} s)", flush=True)


# ---------------------------------------------------------------------------
# 1. T04: Rigid SPC/E Water Hydrogen-Bond Network (NPT 298 K, 1 bar)
# ---------------------------------------------------------------------------
def movie_t04(dev, media_dir: Path, p2_root: Path, out_dir: Path, samples: int, fps: int) -> None:
    # Use converged production NPT trace (thermo_spce_crescale.csv) for exact validated density & temperature
    prod_csv = p2_root / "p2-t04/tutorials/T04_rigid_water_spce_tip3p/out_prod/thermo_spce_crescale.csv"
    if prod_csv.exists():
        raw = np.genfromtxt(prod_csv, delimiter=",", names=True)
        # step every 200 * 0.002 ps = 0.4 ps; density column is in amu/nm^3? Wait: check conversion from box Lx & 1000 H2O!
        steps = np.atleast_1d(raw["step"]).astype(np.float64)
        t = (steps - steps[0]) * 0.002  # ps (production window)
        # thermo.temperature is kB*T in kJ/mol -> T_K = kBT / 0.008314462618
        T_K = np.atleast_1d(raw["thermotemperature"]).astype(np.float64) / 0.008314462618
        Lx = np.atleast_1d(raw["boxLx"]).astype(np.float64)
        # T04 prod uses 10x10x10 = 1000 H2O (M_H2O = 18.01528 g/mol)
        rho = (1000.0 * 18.01528 / (Lx ** 3)) * (1e21 / 6.02214076e23)
        # Downsample cleanly to 180 points spanning the full production trace
        pick = np.linspace(0, len(t) - 1, 180, dtype=int)
        t = t[pick]
        rho = rho[pick]
        T_K = T_K[pick]
    else:
        csv = np.genfromtxt(media_dir / "t04_live.csv", delimiter=",", names=True)
        t = np.atleast_1d(csv["t_ps"])
        rho = np.atleast_1d(csv["rho_gcm3"])
        T_K = np.atleast_1d(csv["T_K"])
    with gsd.hoomd.open(media_dir / "t04_spce_water.gsd", "r") as traj:
        n = min(len(traj), len(t), 180)
        types = list(traj[0].particles.types)
        o_tid = types.index("O") if "O" in types else 0
        h_tid = types.index("H") if "H" in types else 1

        fig, canvas, ax_ren, im, cap, ax1, ax2 = _make_dashboard_fig(
            "ParticleDynamics  ·  Rigid SPC/E Water (NPT 298 K, 1 bar)",
            "C²-ESP + CompactFFT + SETTLE + StochasticCellRescaling  ·  Production Validation",
        )
        ax1.set_title("Liquid Mass Density  ρ(t)", fontsize=14, fontweight="bold", pad=6)
        ax1.set_xlabel("production time  t  [ps]", fontsize=12)
        ax1.set_ylabel("ρ  [g/cm³]", fontsize=12)
        ax1.set_xlim(0.0, float(t[n - 1]))
        ax1.set_ylim(0.970, 1.018)
        ax1.axhline(0.994, color=fs.CRIMSON_HEX, lw=1.8, ls="--")
        (l1,) = ax1.plot([], [], color=fs.NAVY_HEX, lw=2.2)
        (d1,) = ax1.plot([], [], "o", color=fs.CRIMSON_HEX, ms=5)
        leg1 = fs.LiveLegend(ax1, "Vega & Abascal (2011): 0.994 g/cm³", "Running mean: ", loc="upper right")

        ax2.set_title("Kinetic Temperature  T(t)  (BAOABFast)", fontsize=14, fontweight="bold", pad=6)
        ax2.set_xlabel("production time  t  [ps]", fontsize=12)
        ax2.set_ylabel("T  [K]", fontsize=12)
        ax2.set_xlim(0.0, float(t[n - 1]))
        ax2.set_ylim(280.0, 316.0)
        ax2.axhline(298.15, color=fs.CRIMSON_HEX, lw=1.8, ls="--")
        (l2,) = ax2.plot([], [], color=fs.TEAL_HEX, lw=2.0)
        (d2,) = ax2.plot([], [], "o", color=fs.CRIMSON_HEX, ms=5)
        leg2 = fs.LiveLegend(ax2, "Target thermostat: 298.15 K", "Running mean: ", loc="upper right", line_color=fs.TEAL_HEX)

        bp, bt = fs.add_validation_badge(ax_ren, "SPC/E NPT Validation", [
            f"⟨ρ⟩ = {np.mean(rho[:n]):.4f} g/cm³  (Ref: 0.994)",
            f"⟨T⟩ = {np.mean(T_K[:n]):.2f} K  ·  CRescale vs MC: 0.01%",
            "SETTLE max|Δr_OH| ≤ 2.8 × 10⁻⁷ nm",
        ])

        def render_k(k: int):
            s = traj[k]
            az = 34.0 + 18.0 * math.sin(2.0 * math.pi * k / max(n, 1))
            el = 23.0 + 4.0 * math.cos(2.0 * math.pi * k / max(n, 1))
            img = rs.render_water_scene(dev, s.particles.position, np.asarray(s.particles.typeid, dtype=np.int32),
                                        np.asarray(s.configuration.box[:3], dtype=np.float32),
                                        o_tid=o_tid, h_tid=h_tid, az=az, el=el, w=680, h=560,
                                        samples=samples, light_samples=2)
            return img, rf"$t = {t[k]:.0f}\ \mathrm{{ps}}$"

        def update_k(k: int):
            sl = slice(0, k + 1)
            l1.set_data(t[sl], rho[sl]); d1.set_data([t[k]], [rho[k]])
            leg1.set_value(f"{np.mean(rho[sl]):.4f}")
            l2.set_data(t[sl], T_K[sl]); d2.set_data([t[k]], [T_K[k]])
            leg2.set_value(f"{np.mean(T_K[sl]):.1f} K")

        _stream_movie(out_dir / "t04_movie.mp4", n, render_k, update_k, fig, canvas, im, cap, bp, bt, fps=fps)


# ---------------------------------------------------------------------------
# 2. T06: SPC/E Water Liquid-Vapor Slab with Dual-Mesh DispersionESP (LJPME)
# ---------------------------------------------------------------------------
def movie_t06(dev, media_dir: Path, p2_root: Path, out_dir: Path, samples: int, fps: int) -> None:
    # Load full 1.2 ns cumulative tension from production for rock-solid converging curve + live slab trajectory!
    prod_cum = np.genfromtxt(
        p2_root / "p2-t06/tutorials/T06_ljpme_surface_tension/out/summary_spce_cumul.csv",
        delimiter=",", names=True, dtype=None, encoding="utf-8",
    )
    m_lp = prod_cum["run_id"] == "spce_ljpme_rc09"
    m_tr = prod_cum["run_id"] == "spce_trunc_rc09"
    t_lp = np.asarray(prod_cum["time_ps"][m_lp], dtype=np.float64)
    g_lp = np.asarray(prod_cum["gamma_cumul_mNm"][m_lp], dtype=np.float64)
    t_tr = np.asarray(prod_cum["time_ps"][m_tr], dtype=np.float64)
    g_tr = np.asarray(prod_cum["gamma_cumul_mNm"][m_tr], dtype=np.float64)

    live = np.genfromtxt(media_dir / "t06_live.csv", delimiter=",", names=True)
    t_live = np.atleast_1d(live["t_ps"])
    g_live = np.atleast_1d(live["gamma_mNm"])

    with gsd.hoomd.open(media_dir / "t06_spce_slab.gsd", "r") as traj:
        n = min(len(traj), len(t_live), 180)
        types = list(traj[0].particles.types)
        o_tid = types.index("O") if "O" in types else 0
        h_tid = types.index("H") if "H" in types else 1

        fig, canvas, ax_ren, im, cap, ax1, ax2 = _make_dashboard_fig(
            "ParticleDynamics  ·  LJPME Water Surface Tension (1,000 H₂O)",
            "Dual-Mesh (q, √c₆) C²-ESP + DispersionESP Slab  ·  Validation vs Vega & de Miguel (2007)",
        )
        ax1.set_title("Cumulative Surface Tension  γ̄(t)  (1.2 ns prod.)", fontsize=13.5, fontweight="bold", pad=6)
        ax1.set_xlabel("production time  t  [ps]", fontsize=11.5)
        ax1.set_ylabel("γ̄  [mN/m]", fontsize=11.5)
        ax1.set_xlim(0.0, float(t_lp[-1]))
        ax1.set_ylim(49.0, 68.5)
        ax1.axhspan(62.1, 65.1, color=fs.TEAL_HEX, alpha=0.14)
        ax1.axhline(63.6, color=fs.TEAL_HEX, lw=1.6, ls="--")
        (l_lp,) = ax1.plot([], [], color=fs.NAVY_HEX, lw=2.6, label="Dual-Mesh LJPME")
        (l_tr,) = ax1.plot([], [], color=fs.CRIMSON_HEX, lw=2.0, ls="-.", label="Truncated 0.90 nm")
        (d_lp,) = ax1.plot([], [], "o", color=fs.NAVY_HEX, ms=5)
        leg1 = fs.LiveLegend(ax1, "Vega & de Miguel (2007): 63.6 ± 1.5", "LJPME γ̄: ", loc="lower right", ref_color=fs.TEAL_HEX)

        ax2.set_title("Instantaneous Capillary Fluctuations  γ(t)", fontsize=13.5, fontweight="bold", pad=6)
        ax2.set_xlabel("trajectory window  t  [ps]", fontsize=11.5)
        ax2.set_ylabel("γ_inst  [mN/m]", fontsize=11.5)
        ax2.set_xlim(0.0, float(t_live[n - 1]))
        lo, hi = float(np.percentile(g_live[:n], 2)) - 25, float(np.percentile(g_live[:n], 98)) + 25
        ax2.set_ylim(lo, hi)
        ax2.axhline(62.38, color=fs.TEAL_HEX, lw=1.6, ls="--")
        (l2,) = ax2.plot([], [], color=fs.COBALT_HEX, lw=1.9)
        (d2,) = ax2.plot([], [], "o", color=fs.CRIMSON_HEX, ms=5)

        bp, bt = fs.add_validation_badge(ax_ren, "LJPME Cutoff Invariance", [
            "LJPME 0.70 nm: 62.37 ± 1.09 mN/m",
            "LJPME 0.90 nm: 62.38 ± 1.03 mN/m",
            "Truncated 0.90 nm: 54.84 (−12.1% bias!)",
        ])

        def render_k(k: int):
            s = traj[k]
            az = 15.0 * math.sin(2.0 * math.pi * k / max(n, 1))
            el = 10.0 + 4.0 * math.cos(2.0 * math.pi * k / max(n, 1))
            img = rs.render_t06_frame(dev, s.particles.position, np.asarray(s.particles.typeid, dtype=np.int32),
                                      np.asarray(s.configuration.box[:3], dtype=np.float32),
                                      o_tid=o_tid, h_tid=h_tid, az=az, el=el, w=680, h=520,
                                      samples=samples, light_samples=2)
            return img, rf"$t = {t_live[k]:.1f}\ \mathrm{{ps}}$"

        def update_k(k: int):
            frac = (k + 1) / n
            m1 = max(1, int(round(frac * len(t_lp))))
            m2 = max(1, int(round(frac * len(t_tr))))
            l_lp.set_data(t_lp[:m1], g_lp[:m1]); d_lp.set_data([t_lp[m1 - 1]], [g_lp[m1 - 1]])
            l_tr.set_data(t_tr[:m2], g_tr[:m2])
            leg1.set_value(f"{g_lp[m1 - 1]:.2f} mN/m")
            l2.set_data(t_live[: k + 1], g_live[: k + 1]); d2.set_data([t_live[k]], [g_live[k]])

        _stream_movie(out_dir / "t06_movie.mp4", n, render_k, update_k, fig, canvas, im, cap, bp, bt, fps=fps)


# ---------------------------------------------------------------------------
# 3. T07: 5 m Aqueous NaCl Brine (from existing 800-frame production GSD!)
# ---------------------------------------------------------------------------
def movie_t07(dev, p2_root: Path, out_dir: Path, samples: int, fps: int) -> None:
    t07_out = p2_root / "p2-t07/tutorials/T07_nacl_electrolytes/out"
    rdf = np.genfromtxt(t07_out / "summary_rdf_c5_5m.csv", delimiter=",", names=True)
    r_nm = np.asarray(rdf["r_nm"], dtype=np.float64)
    g_nao = np.asarray(rdf["g_nao"], dtype=np.float64)
    g_clo = np.asarray(rdf["g_clo"], dtype=np.float64)

    msd = np.genfromtxt(t07_out / "summary_msd_eh_c5_5m.csv", delimiter=",", names=True)
    t_msd = np.asarray(msd["t_ps"], dtype=np.float64)
    m_na = np.asarray(msd["msd_na"], dtype=np.float64)
    m_cl = np.asarray(msd["msd_cl"], dtype=np.float64)

    with gsd.hoomd.open(t07_out / "traj_c5_5m.gsd", "r") as traj:
        n = 180
        idxs = np.linspace(0, min(len(traj) - 1, 360), n, dtype=int)
        types = list(traj[0].particles.types)

        fig, canvas, ax_ren, im, cap, ax1, ax2 = _make_dashboard_fig(
            "ParticleDynamics  ·  5 m Aqueous NaCl Electrolyte (3,180 Atoms)",
            "Joung–Cheatham SPC/E Brine  ·  Octahedral Hydration Shells & Ionic Diffusion",
        )
        ax1.set_title("Ion–Oxygen Hydration Structure  g(r)", fontsize=14, fontweight="bold", pad=6)
        ax1.set_xlabel("separation  r  [nm]", fontsize=12)
        ax1.set_ylabel("g(r)", fontsize=12)
        ax1.set_xlim(0.18, 0.72)
        ax1.set_ylim(0.0, max(float(np.max(g_nao)), 6.0) * 1.12)
        ax1.axvline(0.238, color=fs.AMBER_HEX, lw=1.4, ls="--", alpha=0.8)
        ax1.axvline(0.313, color=fs.TEAL_HEX, lw=1.4, ls="--", alpha=0.8)
        (l_na,) = ax1.plot([], [], color=fs.AMBER_HEX, lw=2.5, label="Na⁺–O  (CN = 5.79)")
        (l_cl,) = ax1.plot([], [], color=fs.TEAL_HEX, lw=2.5, label="Cl⁻–O  (CN = 7.07)")
        ax1.legend(loc="upper right", fontsize=10, frameon=True, facecolor="white", framealpha=0.92)

        ax2.set_title("Per-Species Ionic MSD  (D_Cl⁻ > D_Na⁺)", fontsize=14, fontweight="bold", pad=6)
        ax2.set_xlabel("lag time  t  [ps]", fontsize=12)
        ax2.set_ylabel("MSD  [nm²]", fontsize=12)
        ax2.set_xlim(0.0, float(t_msd[-1]))
        ax2.set_ylim(0.0, max(float(np.max(m_cl)), float(np.max(m_na))) * 1.12)
        (lm_cl,) = ax2.plot([], [], color=fs.TEAL_HEX, lw=2.5, label="Cl⁻ MSD")
        (lm_na,) = ax2.plot([], [], color=fs.AMBER_HEX, lw=2.5, label="Na⁺ MSD")
        (dm_cl,) = ax2.plot([], [], "o", color=fs.TEAL_HEX, ms=5)
        (dm_na,) = ax2.plot([], [], "o", color=fs.AMBER_HEX, ms=5)
        ax2.legend(loc="upper left", fontsize=10, frameon=True, facecolor="white", framealpha=0.92)

        bp, bt = fs.add_validation_badge(ax_ren, "Joung–Cheatham 5 m Validation", [
            "Density: 1.171 g/cm³  (within 0.80% of exp.)",
            "Zero salt precipitation  (CN_CIP = 0.105 ≪ 1.2)",
            "D(Cl⁻) > D(Na⁺) by +21–33%  ·  H_R⁻¹ = 0.703",
        ])

        def render_k(k: int):
            s = traj[int(idxs[k])]
            az = 36.0 + 22.0 * math.sin(2.0 * math.pi * k / n)
            el = 22.0 + 4.0 * math.cos(2.0 * math.pi * k / n)
            img = rs.render_t07_frame(dev, s.particles.position, np.asarray(s.particles.typeid, dtype=np.int32),
                                      types, np.asarray(s.configuration.box[:3], dtype=np.float32),
                                      az=az, el=el, w=680, h=560, samples=samples, light_samples=2)
            return img, rf"$t = {k * 0.5:.1f}\ \mathrm{{ps}}\ \ (5\,m\ \mathrm{{NaCl}})$"

        def update_k(k: int):
            frac = (k + 1) / n
            ir = max(2, int(round(frac * len(r_nm))))
            l_na.set_data(r_nm[:ir], g_nao[:ir])
            l_cl.set_data(r_nm[:ir], g_clo[:ir])
            im_i = max(2, int(round(frac * len(t_msd))))
            lm_cl.set_data(t_msd[:im_i], m_cl[:im_i]); dm_cl.set_data([t_msd[im_i - 1]], [m_cl[im_i - 1]])
            lm_na.set_data(t_msd[:im_i], m_na[:im_i]); dm_na.set_data([t_msd[im_i - 1]], [m_na[im_i - 1]])

        _stream_movie(out_dir / "t07_movie.mp4", n, render_k, update_k, fig, canvas, im, cap, bp, bt, fps=fps)


# ---------------------------------------------------------------------------
# 4. T08: DNA Manning Counterion Condensation (Split Na+ vs Mg2+ + Live P(R_M))
# ---------------------------------------------------------------------------
def movie_t08(dev, media_dir: Path, p2_root: Path, out_dir: Path, samples: int, fps: int) -> None:
    live = np.genfromtxt(media_dir / "t08_live.csv", delimiter=",", names=True)
    t = np.atleast_1d(live["t_tau"])
    pm = np.atleast_1d(live["P_mono"])
    pd = np.atleast_1d(live["P_diva"])

    # Load production radial P(r) vs exact PB
    t08_out = p2_root / "p2-t08/tutorials/T08_dna_manning_condensation/out"
    curves = np.genfromtxt(t08_out / "summary_curves.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
    mm = curves["case_id"] == "mono_bdna"
    md = curves["case_id"] == "diva_bdna"
    r_grid = np.asarray(curves["r_mid"][mm], dtype=np.float64)
    Pm_md = np.asarray(curves["P_md"][mm], dtype=np.float64)
    Pm_pb = np.asarray(curves["P_pb"][mm], dtype=np.float64)
    Pd_md = np.asarray(curves["P_md"][md], dtype=np.float64)
    Pd_pb = np.asarray(curves["P_pb"][md], dtype=np.float64)

    with gsd.hoomd.open(media_dir / "t08_dna_mono.gsd", "r") as f1, \
         gsd.hoomd.open(media_dir / "t08_dna_diva.gsd", "r") as f2:
        n = min(len(f1), len(f2), len(t), 180)
        fig, canvas, ax_ren, im, cap, ax1, ax2 = _make_dashboard_fig(
            "ParticleDynamics  ·  DNA Manning Condensation (z = +1 vs z = +2)",
            "C²-ESP + CompactFFT + FreezeGroup  ·  Manning (1969) & Deserno, Holm & May (2000)",
        )
        ax1.set_title("Condensed Fraction  P(R_M, t)  (Manning Shell)", fontsize=13.5, fontweight="bold", pad=6)
        ax1.set_xlabel("time  t  [τ]", fontsize=11.5)
        ax1.set_ylabel("P(R_M)", fontsize=11.5)
        ax1.set_xlim(0.0, float(t[n - 1]))
        ax1.set_ylim(0.66, 0.99)
        ax1.axhline(0.7619, color=fs.COBALT_HEX, lw=1.4, ls="--")
        ax1.axhline(0.8810, color=fs.CRIMSON_HEX, lw=1.4, ls="--")
        (l1d,) = ax1.plot([], [], color=fs.CRIMSON_HEX, lw=2.4, label="Mg²⁺ MD (over-condensed)")
        (l1m,) = ax1.plot([], [], color=fs.COBALT_HEX, lw=2.4, label="Na⁺ MD (matches PB)")
        (d1d,) = ax1.plot([], [], "o", color=fs.CRIMSON_HEX, ms=5)
        (d1m,) = ax1.plot([], [], "o", color=fs.COBALT_HEX, ms=5)
        ax1.legend(loc="lower right", fontsize=9.5, frameon=True, facecolor="white", framealpha=0.92)

        ax2.set_title("Integrated Radial Charge  P(r)  vs Exact PB", fontsize=13.5, fontweight="bold", pad=6)
        ax2.set_xlabel("radial distance  r / σ", fontsize=11.5)
        ax2.set_ylabel("P(r)", fontsize=11.5)
        ax2.set_xlim(1.0, 14.0)
        ax2.set_ylim(0.0, 1.03)
        ax2.plot(r_grid, Pm_pb, color=fs.COBALT_HEX, lw=1.5, ls="--")
        ax2.plot(r_grid, Pd_pb, color=fs.CRIMSON_HEX, lw=1.5, ls="--")
        (l2d,) = ax2.plot([], [], color=fs.CRIMSON_HEX, lw=2.6, label="z = +2 MD (Ξ = 35)")
        (l2m,) = ax2.plot([], [], color=fs.COBALT_HEX, lw=2.6, label="z = +1 MD (ξ = 4.2)")
        ax2.legend(loc="lower right", fontsize=9.5, frameon=True, facecolor="white", framealpha=0.92)

        bp, bt = fs.add_validation_badge(ax_ren, "Manning & Deserno Validation", [
            "Na⁺ (z=+1): P(R_M) = 0.764 vs exact PB 0.762",
            "Mg²⁺ (z=+2): P(R_M) = 0.922 > PB 0.881 (+0.145 peak)",
            "Frozen B-DNA rod drift: 0.0 σ bitwise exact",
        ])

        def render_k(k: int):
            s1, s2 = f1[k], f2[k]
            L = np.asarray(s1.configuration.box[:3], dtype=np.float32)
            az = 24.0 * math.sin(2.0 * math.pi * k / n)
            el = 14.0
            i1 = rs.render_t08_panel(dev, s1.particles.position, np.asarray(s1.particles.typeid), L,
                                     ion_srgb=fs.PALETTE_SRGB["cobalt"], az=az, el=el, w=340, h=540,
                                     samples=samples, light_samples=2)
            i2 = rs.render_t08_panel(dev, s2.particles.position, np.asarray(s2.particles.typeid), L,
                                     ion_srgb=fs.PALETTE_SRGB["crimson"], az=az, el=el, w=340, h=540,
                                     samples=samples, light_samples=2)
            # Clean thin divider between Na+ (left) and Mg2+ (right)
            sep = np.full((540, 4, 4), 210, dtype=np.uint8); sep[:, :, 3] = 255
            combo = np.concatenate([i1, sep, i2], axis=1)
            return combo, rf"$\mathrm{{Na^+}}\ (z=+1)\ \ \mid\ \ \mathrm{{Mg^{{2+}}}}\ (z=+2)\quad t = {t[k]:.1f}\,\tau$"

        def update_k(k: int):
            sl = slice(0, k + 1)
            l1d.set_data(t[sl], pd[sl]); d1d.set_data([t[k]], [pd[k]])
            l1m.set_data(t[sl], pm[sl]); d1m.set_data([t[k]], [pm[k]])
            ir = max(2, int(round((k + 1) / n * len(r_grid))))
            l2d.set_data(r_grid[:ir], Pd_md[:ir])
            l2m.set_data(r_grid[:ir], Pm_md[:ir])

        _stream_movie(out_dir / "t08_movie.mp4", n, render_k, update_k, fig, canvas, im, cap, bp, bt, fps=fps)


# ---------------------------------------------------------------------------
# 5. T09: Slit Nanopore Oscillatory Solvation Layering
# ---------------------------------------------------------------------------
def movie_t09(dev, media_dir: Path, p2_root: Path, out_dir: Path, samples: int, fps: int) -> None:
    live = np.genfromtxt(media_dir / "t09_live.csv", delimiter=",", names=True)
    t = np.atleast_1d(live["t_tau"])
    pzz = np.atleast_1d(live["P_zz"])

    prof = np.genfromtxt(
        p2_root / "p2-t09/tutorials/T09_slit_nanopore_confinement/out/density_profiles.csv",
        delimiter=",", names=True, dtype=None, encoding="utf-8",
    )
    m_p = (prof["kind"] == "atomistic") & (np.abs(np.asarray(prof["H"], dtype=np.float64) - 5.0) < 0.25)
    if not np.any(m_p):
        m_p = (prof["kind"] == prof["kind"][0]) & (np.abs(np.asarray(prof["H"], dtype=np.float64) - 5.0) < 0.25)
    z_prof = np.asarray(prof["z"][m_p], dtype=np.float64)
    rho_z = np.asarray(prof["rho_z"][m_p], dtype=np.float64)

    with gsd.hoomd.open(media_dir / "t09_nanopore.gsd", "r") as traj:
        n = min(len(traj), len(t), 180)
        fig, canvas, ax_ren, im, cap, ax1, ax2 = _make_dashboard_fig(
            "ParticleDynamics  ·  Confined Fluid in FCC(100) Slit Nanopore",
            "FreezeGroup Crystal Walls + Selective FIRE  ·  Snook & Henderson (1978) / Magda et al. (1985)",
        )
        ax1.set_title("Oscillatory Density Profile  ρ*(z)  (Δz ≈ 0.92 σ)", fontsize=13.5, fontweight="bold", pad=6)
        ax1.set_xlabel("slit coordinate  z / σ", fontsize=11.5)
        ax1.set_ylabel("ρ*(z)", fontsize=11.5)
        ax1.set_xlim(float(np.min(z_prof)), float(np.max(z_prof)))
        ax1.set_ylim(0.0, float(np.max(rho_z)) * 1.15)
        (l1,) = ax1.plot([], [], color=fs.NAVY_HEX, lw=2.5)

        ax2.set_title("Mechanical Wall Normal Pressure  P_zz(t)", fontsize=13.5, fontweight="bold", pad=6)
        ax2.set_xlabel("time  t  [τ]", fontsize=11.5)
        ax2.set_ylabel("P*_zz", fontsize=11.5)
        ax2.set_xlim(0.0, float(t[n - 1]))
        lo, hi = float(np.min(pzz[:n])), float(np.max(pzz[:n]))
        pad = max(0.25, 0.15 * (hi - lo))
        ax2.set_ylim(lo - pad, hi + pad)
        mean_p = float(np.mean(pzz[:n]))
        ax2.axhline(mean_p, color=fs.CRIMSON_HEX, lw=1.6, ls="--")
        (l2,) = ax2.plot([], [], color=fs.TEAL_HEX, lw=2.1)
        (d2,) = ax2.plot([], [], "o", color=fs.CRIMSON_HEX, ms=5)
        leg2 = fs.LiveLegend(ax2, f"Mean solvation P*_zz = {mean_p:.2f}", "Running mean: ", loc="upper right", line_color=fs.TEAL_HEX)

        bp, bt = fs.add_validation_badge(ax_ren, "Nanopore Confinement Validation", [
            "Oscillatory solvation period: Δz = 0.92 ± 0.05 σ",
            "Mechanical vs virial parity: 0.047 ± 0.029",
            "FCC corrugation drag: −46% on parallel D_∥",
        ])

        def render_k(k: int):
            s = traj[k]
            az = 12.0 * math.sin(2.0 * math.pi * k / n)
            el = 9.0 + 3.0 * math.cos(2.0 * math.pi * k / n)
            img = rs.render_t09_frame(dev, s.particles.position, np.asarray(s.particles.typeid),
                                      np.asarray(s.configuration.box[:3], dtype=np.float32),
                                      az=az, el=el, w=680, h=540, samples=samples, light_samples=2)
            return img, rf"$t = {t[k]:.1f}\,\tau_{{\mathrm{{LJ}}}}\ \ (H = 5.0\,\sigma)$"

        def update_k(k: int):
            iz = max(2, int(round((k + 1) / n * len(z_prof))))
            l1.set_data(z_prof[:iz], rho_z[:iz])
            sl = slice(0, k + 1)
            l2.set_data(t[sl], pzz[sl]); d2.set_data([t[k]], [pzz[k]])
            leg2.set_value(f"{np.mean(pzz[sl]):.2f}")

        _stream_movie(out_dir / "t09_movie.mp4", n, render_k, update_k, fig, canvas, im, cap, bp, bt, fps=fps)


# ---------------------------------------------------------------------------
# 6. T10: 2D Melting & Hexatic Phase Transition (4,096 WCA Disks)
# ---------------------------------------------------------------------------
def movie_t10(dev, media_dir: Path, p2_root: Path, out_dir: Path, samples: int, fps: int) -> None:
    live = np.genfromtxt(media_dir / "t10_live.csv", delimiter=",", names=True)
    t = np.atleast_1d(live["t_tau"])
    P_live = np.atleast_1d(live["P_star"])

    eos = np.genfromtxt(p2_root / "p2-t10/tutorials/T10_2d_melting_hexatic/out/summary_eos.csv", delimiter=",", names=True)
    rho_e = np.asarray(eos["rho"], dtype=np.float64)
    P_e = np.asarray(eos["P_mean"], dtype=np.float64)
    psi_e = np.asarray(eos["Psi6_mean"], dtype=np.float64)

    with gsd.hoomd.open(media_dir / "t10_coex_movie.gsd", "r") as traj:
        n = min(len(traj), len(t), 180)
        fig, canvas, ax_ren, im, cap, ax1, ax2 = _make_dashboard_fig(
            "ParticleDynamics  ·  2D Melting & Hexatic Transition (4,096 Disks)",
            "Liquid–Hexatic Coexistence (ρ* = 0.903)  ·  Bernard & Krauth (2011) Mayer–Wood Loop",
        )
        ax1.set_title("2D Equation of State  P*(ρ*)  & Mayer–Wood Loop", fontsize=13.5, fontweight="bold", pad=6)
        ax1.set_xlabel("2D density  ρ* = Nσ²/A", fontsize=11.5)
        ax1.set_ylabel("P*", fontsize=11.5)
        ax1.set_xlim(0.79, 0.965)
        ax1.set_ylim(5.8, 12.8)
        ax1.axvspan(0.895, 0.916, color=fs.AMBER_HEX, alpha=0.14)
        ax1.plot(rho_e, P_e, "-o", color=fs.NAVY_HEX, lw=2.2, ms=4)
        (mark_p,) = ax1.plot([0.903], [P_live[0]], "*", color=fs.CRIMSON_HEX, ms=13, zorder=6)

        ax2.set_title("Global 6-Fold Bond Order  |Ψ₆|(ρ*)", fontsize=13.5, fontweight="bold", pad=6)
        ax2.set_xlabel("2D density  ρ*", fontsize=11.5)
        ax2.set_ylabel("|Ψ₆|", fontsize=11.5)
        ax2.set_xlim(0.79, 0.965)
        ax2.set_ylim(0.0, 0.95)
        ax2.axvspan(0.895, 0.916, color=fs.AMBER_HEX, alpha=0.14)
        ax2.plot(rho_e, psi_e, "-o", color=fs.COBALT_HEX, lw=2.2, ms=4)
        (mark_psi,) = ax2.plot([], [], "*", color=fs.CRIMSON_HEX, ms=13, zorder=6)
        leg2 = fs.LiveLegend(ax2, "Hexatic onset (ρ* ≈ 0.916): η₆ ≤ 1/4", "Live |Ψ₆|: ", loc="upper left", line_color=fs.COBALT_HEX)

        bp, bt = fs.add_validation_badge(ax_ren, "2D Melting Validation", [
            "Mayer–Wood loop: ΔP = −0.113 ± 0.019 (6σ)",
            "Hexatic: η₆ ≤ 0.01 ≤ 1/4 while η_G = 0.36 > 1/3",
            "Custom GPU r⁻¹² force error: 3.98 × 10⁻¹⁵",
        ])

        psi_cache = [0.45]

        def render_k(k: int):
            s = traj[k]
            L = np.asarray(s.configuration.box[:3], dtype=np.float32)
            # Compute live |Psi6| cleanly on current frame
            p2 = s.particles.position[:, :2].astype(np.float64)
            p2[:, 0] -= L[0] * np.floor(p2[:, 0] / L[0] + 0.5)
            p2[:, 1] -= L[1] * np.floor(p2[:, 1] / L[1] + 0.5)
            psi6, _ = rs.compute_psi6_2d(p2, float(L[0]), float(L[1]), r_cut=1.42)
            psi_cache[0] = float(np.abs(np.mean(psi6)))
            img = rs.render_t10_frame(dev, s.particles.position, L, w=680, h=560,
                                      samples=samples, light_samples=2)
            return img, rf"$t = {t[k]:.1f}\,\tau\ \ (\rho^* = 0.903,\ |\Psi_6| = {psi_cache[0]:.2f})$"

        def update_k(k: int):
            mark_p.set_data([0.903], [P_live[k]])
            mark_psi.set_data([0.903], [psi_cache[0]])
            leg2.set_value(f"{psi_cache[0]:.3f}")

        _stream_movie(out_dir / "t10_movie.mp4", n, render_k, update_k, fig, canvas, im, cap, bp, bt, fps=fps)


# ---------------------------------------------------------------------------
# 7. T11: Live AOUP MIPS Nucleation & Weber, Weber & Frey (2016) Two-T Demixing
# ---------------------------------------------------------------------------
def _compute_twot_metrics_2d(pos2d: np.ndarray, tids: np.ndarray, Lx: float, Ly: float):
    """Compute exact like-neighbor fraction and local cold/hot packing fractions directly from GSD."""
    p2 = pos2d[:, :2].astype(np.float64).copy()
    p2[:, 0] -= Lx * np.floor(p2[:, 0] / Lx + 0.5)
    p2[:, 1] -= Ly * np.floor(p2[:, 1] / Ly + 0.5)
    phi = rs.local_density_2d(p2, Lx, Ly, radius=3.5)
    phi_c = float(np.mean(phi[tids == 0]))
    phi_h = float(np.mean(phi[tids == 1]))
    # Like-neighbor fraction within r_cut = 1.65 sigma
    r_cut = 1.65
    nx = max(1, int(Lx / r_cut))
    ny = max(1, int(Ly / r_cut))
    cx = np.floor((p2[:, 0] + 0.5 * Lx) / Lx * nx).astype(np.int64) % nx
    cy = np.floor((p2[:, 1] + 0.5 * Ly) / Ly * ny).astype(np.int64) % ny
    cells: dict[tuple[int, int], list[int]] = {}
    for i in range(len(p2)):
        cells.setdefault((int(cx[i]), int(cy[i])), []).append(i)
    rc2 = r_cut * r_cut
    like = 0
    tot = 0
    for (ix, iy), idxs in cells.items():
        cand = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                cand.extend(cells.get(((ix + dx) % nx, (iy + dy) % ny), ()))
        ca = np.asarray(cand, dtype=np.int64)
        cp = p2[ca]
        ct = tids[ca]
        for i in idxs:
            dv = cp - p2[i]
            dv[:, 0] -= Lx * np.floor(dv[:, 0] / Lx + 0.5)
            dv[:, 1] -= Ly * np.floor(dv[:, 1] / Ly + 0.5)
            m = (dv[:, 0] ** 2 + dv[:, 1] ** 2 > 1e-8) & (dv[:, 0] ** 2 + dv[:, 1] ** 2 < rc2)
            cnt = int(np.sum(m))
            tot += cnt
            like += int(np.sum(ct[m] == tids[i]))
    return (like / max(tot, 1)), phi_c, phi_h


def movie_t11(dev, media_dir: Path, out_dir: Path, samples: int, fps: int) -> None:
    with gsd.hoomd.open(media_dir / "t11_aoup_mips_movie.gsd", "r") as fa, \
         gsd.hoomd.open(media_dir / "t11_twot_demix_movie.gsd", "r") as fb:
        n = min(len(fa), len(fb), 180)
        t = np.arange(n, dtype=np.float64) * (800.0 * 0.003)
        fl = np.zeros(n, dtype=np.float64)
        pc = np.zeros(n, dtype=np.float64)
        ph = np.zeros(n, dtype=np.float64)
        for k in range(n):
            sb = fb[k]
            Lb = sb.configuration.box[:3]
            fl[k], pc[k], ph[k] = _compute_twot_metrics_2d(
                sb.particles.position, np.asarray(sb.particles.typeid, dtype=np.int32),
                float(Lb[0]), float(Lb[1]),
            )

        fig, canvas, ax_ren, im, cap, ax1, ax2 = _make_dashboard_fig(
            "ParticleDynamics  ·  Active Matter (AOUP MIPS) & Two-T Demixing",
            "Live Phase Separation  ·  Fodor et al. (2016) & Weber, Weber & Frey (2016)",
        )
        ax1.set_title("Weber et al. Demixing  f_like(t)  (TH / TC = 20)", fontsize=13.5, fontweight="bold", pad=6)
        ax1.set_xlabel("demixing time  t  [τ]", fontsize=11.5)
        ax1.set_ylabel("like-neighbor fraction  f_like", fontsize=11.5)
        ax1.set_xlim(0.0, float(t[n - 1]))
        ax1.set_ylim(0.45, max(0.80, float(np.max(fl)) + 0.04))
        ax1.axhline(0.50, color=fs.MUTED_HEX, lw=1.3, ls=":")
        ax1.axhline(0.725, color=fs.CRIMSON_HEX, lw=1.6, ls="--")
        (l1,) = ax1.plot([], [], color=fs.NAVY_HEX, lw=2.6)
        (d1,) = ax1.plot([], [], "o", color=fs.CRIMSON_HEX, ms=5)
        leg1 = fs.LiveLegend(ax1, "Steady demixed plateau: 0.725", "Live f_like: ", loc="lower right")

        ax2.set_title("Cold vs Hot Local Density Contrast  ⟨φ_loc⟩", fontsize=13.5, fontweight="bold", pad=6)
        ax2.set_xlabel("demixing time  t  [τ]", fontsize=11.5)
        ax2.set_ylabel("local packing fraction  φ_loc", fontsize=11.5)
        ax2.set_xlim(0.0, float(t[n - 1]))
        lo_p = min(float(np.min(ph)), float(np.min(pc))) - 0.04
        hi_p = max(float(np.max(ph)), float(np.max(pc))) + 0.05
        ax2.set_ylim(lo_p, hi_p)
        (l2c,) = ax2.plot([], [], color=fs.COBALT_HEX, lw=2.5, label="Cold domains ⟨φ_loc⟩_C")
        (l2h,) = ax2.plot([], [], color=fs.CRIMSON_HEX, lw=2.5, label="Hot fluid ⟨φ_loc⟩_H")
        (d2c,) = ax2.plot([], [], "o", color=fs.COBALT_HEX, ms=5)
        (d2h,) = ax2.plot([], [], "o", color=fs.CRIMSON_HEX, ms=5)
        ax2.legend(loc="center right", fontsize=9.5, frameon=True, facecolor="white", framealpha=0.92)

        bp, bt = fs.add_validation_badge(ax_ren, "Nonequilibrium Validation", [
            "AOUP MIPS (τ=200): BC = 0.722, 5×10⁵× EPR",
            "Weber Two-T: f_like 0.48 → 0.725 (91σ)",
            "BathExchange EPR parity: 0.00e+00",
        ])

        def render_k(k: int):
            sa, sb = fa[k], fb[k]
            # Render each 2D box as a true 1:1 square (336x336) with zero cropping!
            ia = rs.render_t11_aoup_frame(dev, sa.particles.position, sa.configuration.box[:3],
                                          w=336, h=336, samples=samples, light_samples=2)
            ib = rs.render_t11_twot_frame(dev, sb.particles.position, np.asarray(sb.particles.typeid),
                                          sb.configuration.box[:3], w=336, h=336, samples=samples, light_samples=2)
            sep = np.full((336, 10, 4), [247, 249, 252, 255], dtype=np.uint8)
            return np.concatenate([ia, sep, ib], axis=1), rf"$\mathrm{{AOUP\ MIPS\ (\tau=200)}}\ \ \mid\ \ \mathrm{{Weber\ Two\text{{-}}T}}\quad t = {t[k]:.0f}\,\tau$"

        def update_k(k: int):
            sl = slice(0, k + 1)
            l1.set_data(t[sl], fl[sl]); d1.set_data([t[k]], [fl[k]])
            leg1.set_value(f"{fl[k]:.3f}")
            l2c.set_data(t[sl], pc[sl]); d2c.set_data([t[k]], [pc[k]])
            l2h.set_data(t[sl], ph[sl]); d2h.set_data([t[k]], [ph[k]])

        _stream_movie(out_dir / "t11_movie.mp4", n, render_k, update_k, fig, canvas, im, cap, bp, bt, fps=fps)


# ---------------------------------------------------------------------------
# 8. T12: Entangled Kremer-Grest Polymer Melt (N=100, 7,000 Beads!)
# ---------------------------------------------------------------------------
def movie_t12(dev, p2_root: Path, out_dir: Path, samples: int, fps: int) -> None:
    t12_out = p2_root / "p2-t12/tutorials/T12_kremer_grest_polymers/out"
    msd_e = np.genfromtxt(t12_out / "summary_msd_entangled.csv", delimiter=",", names=True)
    msd_s = np.genfromtxt(t12_out / "summary_msd_short.csv", delimiter=",", names=True)
    t_e = np.asarray(msd_e["t"], dtype=np.float64)
    g1_e = np.asarray(msd_e["g1"], dtype=np.float64)
    t_s = np.asarray(msd_s["t"], dtype=np.float64)
    g1_s = np.asarray(msd_s["g1"], dtype=np.float64)
    m_e = (t_e >= 2.0) & (g1_e > 0)
    m_s = (t_s >= 2.0) & (g1_s > 0)
    t_e, g1_e = t_e[m_e], g1_e[m_e]
    t_s, g1_s = t_s[m_s], g1_s[m_s]

    with gsd.hoomd.open(t12_out / "ent_N100_stage1.gsd", "r") as traj:
        n = 180
        idxs = np.linspace(0, min(len(traj) - 1, 270), n, dtype=int)
        groups = np.asarray(traj[0].bonds.group, dtype=np.int64)

        fig, canvas, ax_ren, im, cap, ax1, ax2 = _make_dashboard_fig(
            "ParticleDynamics  ·  Entangled Kremer–Grest Polymer Melt (N = 100)",
            "70 Chains × 100 Beads (7,000 Beads)  ·  Rouse-to-Reptation Validation (Kremer & Grest 1990)",
        )
        ax1.set_title("Inner-Monomer MSD  g₁(t)  (Log–Log Scaling)", fontsize=13.5, fontweight="bold", pad=6)
        ax1.set_xlabel("lag time  t  [τ_LJ]", fontsize=11.5)
        ax1.set_ylabel("g₁(t)  [σ²]", fontsize=11.5)
        ax1.set_xscale("log"); ax1.set_yscale("log")
        ax1.set_xlim(2.0, 2.5e4); ax1.set_ylim(0.5, 130.0)
        ax1.axvline(3230.0, color=fs.CRIMSON_HEX, lw=1.3, ls=":")
        (l1_s,) = ax1.plot([], [], color=fs.AMBER_HEX, lw=2.3, label="Unentangled N = 20 (Rouse)")
        (l1_e,) = ax1.plot([], [], color=fs.NAVY_HEX, lw=2.8, label="Entangled N = 100 (Reptation)")
        (d1_e,) = ax1.plot([], [], "o", color=fs.CRIMSON_HEX, ms=5)
        ax1.legend(loc="upper left", fontsize=9.5, frameon=True, facecolor="white", framealpha=0.92)

        ax2.set_title("Rouse-Normalized Diagnostic  g₁(t) / t¹ᐟ²", fontsize=13.5, fontweight="bold", pad=6)
        ax2.set_xlabel("lag time  t  [τ_LJ]", fontsize=11.5)
        ax2.set_ylabel("g₁(t) / t¹ᐟ²", fontsize=11.5)
        ax2.set_xscale("log")
        ax2.set_xlim(2.0, 2.5e4); ax2.set_ylim(0.25, 1.15)
        ax2.axvline(3230.0, color=fs.CRIMSON_HEX, lw=1.3, ls=":")
        (l2_s,) = ax2.plot([], [], color=fs.AMBER_HEX, lw=2.3)
        (l2_e,) = ax2.plot([], [], color=fs.NAVY_HEX, lw=2.8)
        (d2_e,) = ax2.plot([], [], "o", color=fs.CRIMSON_HEX, ms=5)
        leg2 = fs.LiveLegend(ax2, "Entanglement crossover τ_e = 3,230 τ", "N=100 g₁/t¹ᐟ²: ", loc="upper left")

        bp, bt = fs.add_validation_badge(ax_ren, "Kremer–Grest (1990) Validation", [
            "C_∞ = 1.81 ± 0.04  ·  Ree²/Rg² = 6.03 ± 0.06",
            "Reptation downturn −26.4% at τ_e = 3,230 τ",
            "GSD checkpoint restart: 0.0 bitwise drift",
        ])

        def render_k(k: int):
            s = traj[int(idxs[k])]
            L = np.asarray(s.configuration.box[:3], dtype=np.float32)
            az = 36.0 + 24.0 * math.sin(2.0 * math.pi * k / n)
            el = 25.0 + 4.0 * math.cos(2.0 * math.pi * k / n)
            img = rs.render_t12_frame(dev, s.particles.position, groups, L, az=az, el=el,
                                      w=680, h=560, samples=samples, light_samples=2)
            t_cur = float(s.configuration.step) * 0.005
            return img, rf"$t = {t_cur:,.0f}\,\tau_{{\mathrm{{LJ}}}}\ \ (N = 100)$"

        def update_k(k: int):
            frac = (k + 1) / n
            ie = max(2, int(round(frac * len(t_e))))
            is_ = max(2, int(round(frac * len(t_s))))
            l1_s.set_data(t_s[:is_], g1_s[:is_])
            l1_e.set_data(t_e[:ie], g1_e[:ie]); d1_e.set_data([t_e[ie - 1]], [g1_e[ie - 1]])
            y_s = g1_s[:is_] / np.sqrt(t_s[:is_])
            y_e = g1_e[:ie] / np.sqrt(t_e[:ie])
            l2_s.set_data(t_s[:is_], y_s)
            l2_e.set_data(t_e[:ie], y_e); d2_e.set_data([t_e[ie - 1]], [y_e[-1]])
            leg2.set_value(f"{y_e[-1]:.3f}")

        _stream_movie(out_dir / "t12_movie.mp4", n, render_k, update_k, fig, canvas, im, cap, bp, bt, fps=fps)


# ---------------------------------------------------------------------------
# 9. T13: Solvated Alanine Dipeptide 4 fs HMR + Live Ramachandran (phi, psi) Map!
# ---------------------------------------------------------------------------
def movie_t13(dev, media_dir: Path, p2_root: Path, out_dir: Path, samples: int, fps: int) -> None:
    live = np.genfromtxt(media_dir / "t13_live.csv", delimiter=",", names=True)
    t = np.atleast_1d(live["t_ps"])
    phi = np.atleast_1d(live["phi_deg"])
    psi = np.atleast_1d(live["psi_deg"])

    # Load full 10 ns production 2D Ramachandran FES background contour!
    fes_csv = np.genfromtxt(
        p2_root / "p2-t13/tutorials/T13_alanine_dipeptide_hmr/out/summary_fes_4fs_hmr.csv",
        delimiter=",", names=True,
    )
    phi_u = np.unique(fes_csv["phi_deg"])
    psi_u = np.unique(fes_csv["psi_deg"])
    F_grid = fes_csv["F_kjmol"].reshape(len(phi_u), len(psi_u)).T

    with gsd.hoomd.open(media_dir / "t13_alad_movie.gsd", "r") as traj:
        n = min(len(traj), len(t), 200)
        types = list(traj[0].particles.types)
        tids = np.asarray(traj[0].particles.typeid, dtype=np.int32)

        fig, canvas, ax_ren, im, cap, ax1, ax2 = _make_dashboard_fig(
            "ParticleDynamics  ·  Alanine Dipeptide (4 fs HMR · 4,535 ns/day)",
            "AMBER ff99SB-ILDN in Explicit TIP3P Water  ·  Live Ramachandran Free-Energy Landscape",
        )
        # Top right: 2D Ramachandran FES contour with live glowing trajectory marker!
        ax1.set_title("Live Ramachandran Trajectory on F(φ, ψ)", fontsize=13.5, fontweight="bold", pad=6)
        ax1.set_xlabel("φ  [deg]", fontsize=11.5)
        ax1.set_ylabel("ψ  [deg]", fontsize=11.5)
        ax1.set_xlim(-180, 180); ax1.set_ylim(-180, 180)
        ax1.set_xticks([-180, -90, 0, 90, 180]); ax1.set_yticks([-180, -90, 0, 90, 180])
        F_clip = np.where(np.isfinite(F_grid) & (F_grid <= 18.0), F_grid, np.nan)
        ax1.contourf(phi_u, psi_u, F_clip, levels=np.linspace(0, 18, 13), cmap="YlGnBu_r", alpha=0.88)
        ax1.contour(phi_u, psi_u, F_clip, levels=np.linspace(0, 16, 9), colors="#0f2942", linewidths=0.5, alpha=0.5)
        ax1.text(-70, 148, "PII", fontsize=10, fontweight="bold", color="white", ha="center")
        ax1.text(-145, 135, "C5", fontsize=10, fontweight="bold", color="white", ha="center")
        ax1.text(-72, -32, "αR", fontsize=10, fontweight="bold", color="white", ha="center")
        (trail,) = ax1.plot([], [], "-", color=fs.AMBER_HEX, lw=1.4, alpha=0.75)
        (dot_r,) = ax1.plot([], [], "o", color=fs.CRIMSON_HEX, ms=9, mec="white", mew=1.6, zorder=8)

        # Bottom right: live psi(t) switching between beta/PII and alpha_R bands!
        ax2.set_title("Backbone Torsion  ψ(t)  (β/PII ↔ αR Switching)", fontsize=13.5, fontweight="bold", pad=6)
        ax2.set_xlabel("time  t  [ps]", fontsize=11.5)
        ax2.set_ylabel("ψ  [deg]", fontsize=11.5)
        ax2.set_xlim(0.0, float(t[n - 1]))
        ax2.set_ylim(-180, 180)
        ax2.axhspan(90, 180, color=fs.COBALT_HEX, alpha=0.10)
        ax2.axhspan(-75, 45, color=fs.AMBER_HEX, alpha=0.12)
        (l2,) = ax2.plot([], [], "o-", color=fs.NAVY_HEX, lw=1.4, ms=2.8)
        (d2,) = ax2.plot([], [], "o", color=fs.CRIMSON_HEX, ms=6)

        bp, bt = fs.add_validation_badge(ax_ren, "4 fs HMR & Unit Parity", [
            "4,535 ns/day peak (1.71× over 2 fs)",
            "|ΔΔF(αR − PII)| = 0.045 kcal/mol vs 2 fs",
            "GROMACS vs AMBER/AKMA F64 err ≤ 5 × 10⁻¹⁵",
        ])

        def render_k(k: int):
            s = traj[k]
            az = 26.0 + 18.0 * math.sin(2.0 * math.pi * k / n)
            el = 18.0 + 4.0 * math.cos(2.0 * math.pi * k / n)
            img = rs.render_t13_frame(dev, s.particles.position, tids, types,
                                      np.asarray(s.configuration.box[:3], dtype=np.float32),
                                      az=az, el=el, w=680, h=560, samples=samples, light_samples=2)
            return img, rf"$t = {t[k]:.0f}\ \mathrm{{ps}}\ \ (\phi={phi[k]:.0f}^\circ,\ \psi={psi[k]:.0f}^\circ)$"

        def update_k(k: int):
            i0 = max(0, k - 14)
            trail.set_data(phi[i0 : k + 1], psi[i0 : k + 1])
            dot_r.set_data([phi[k]], [psi[k]])
            l2.set_data(t[: k + 1], psi[: k + 1]); d2.set_data([t[k]], [psi[k]])

        _stream_movie(out_dir / "t13_movie.mp4", n, render_k, update_k, fig, canvas, im, cap, bp, bt, fps=fps)


# ---------------------------------------------------------------------------
# 10. T14: Hydrated UA-DMPC Lipid Bilayer (LJPME) + Folded alpha-Helix (4 fs HMR)
# ---------------------------------------------------------------------------
def movie_t14(dev, media_dir: Path, out_dir: Path, samples: int, fps: int) -> None:
    lb = np.genfromtxt(media_dir / "t14_bilayer_live.csv", delimiter=",", names=True)
    lh = np.genfromtxt(media_dir / "t14_helix_live.csv", delimiter=",", names=True)
    tb = np.atleast_1d(lb["t_ps"])
    al = np.atleast_1d(lb["AL_nm2"])
    th = np.atleast_1d(lh["t_ps"])
    rmsd = np.atleast_1d(lh["rmsd_nm"])

    with gsd.hoomd.open(media_dir / "t14_bilayer_movie.gsd", "r") as fb, \
         gsd.hoomd.open(media_dir / "t14_helix_movie.gsd", "r") as fh:
        n = min(len(fb), len(fh), len(tb), len(th), 180)
        b_types = list(fb[0].particles.types)
        b_tids = np.asarray(fb[0].particles.typeid, dtype=np.int32)
        b_groups = np.asarray(fb[0].bonds.group, dtype=np.int64)
        h_types = list(fh[0].particles.types)
        h_tids = np.asarray(fh[0].particles.typeid, dtype=np.int32)

        fig, canvas, ax_ren, im, cap, ax1, ax2 = _make_dashboard_fig(
            "ParticleDynamics  ·  UA-DMPC Lipid Bilayer & Folded α-Helix Protein",
            "Semiisotropic LJPME MC NPT (15,872 Atoms)  ·  4 fs HMR Ace–Ala₁₂–Nme (3,957 Atoms)",
        )
        ax1.set_title("Bilayer Area per Lipid  A_L(t)  (LJPME vs Trunc.)", fontsize=13.5, fontweight="bold", pad=6)
        ax1.set_xlabel("continuation time  t  [ps]", fontsize=11.5)
        ax1.set_ylabel("A_L  [nm²]", fontsize=11.5)
        ax1.set_xlim(0.0, float(tb[n - 1]))
        ax1.set_ylim(0.495, 0.595)
        ax1.axhline(0.578, color=fs.CRIMSON_HEX, lw=1.6, ls="--")
        ax1.axhline(0.524, color=fs.TEAL_HEX, lw=1.6, ls=":")
        (l1,) = ax1.plot([], [], color=fs.NAVY_HEX, lw=2.5)
        (d1,) = ax1.plot([], [], "o", color=fs.TEAL_HEX, ms=5)
        leg1 = fs.LiveLegend(ax1, "Truncated 0.90 nm bias: 0.578 nm² (+10.4%)", "LJPME ⟨A_L⟩: ", loc="upper right")

        ax2.set_title("Solvated α-Helix Backbone RMSD(t)  (4 fs HMR)", fontsize=13.5, fontweight="bold", pad=6)
        ax2.set_xlabel("continuation time  t  [ps]", fontsize=11.5)
        ax2.set_ylabel("RMSD  [nm]", fontsize=11.5)
        ax2.set_xlim(0.0, float(th[n - 1]))
        ax2.set_ylim(0.0, 0.14)
        ax2.axhline(0.045, color=fs.TEAL_HEX, lw=1.6, ls="--")
        (l2,) = ax2.plot([], [], color=fs.COBALT_HEX, lw=2.4)
        (d2,) = ax2.plot([], [], "o", color=fs.CRIMSON_HEX, ms=5)
        leg2 = fs.LiveLegend(ax2, "2 fs standard ref: 0.046 nm", "4 fs HMR ⟨RMSD⟩: ", loc="upper right",
                             ref_color=fs.TEAL_HEX, line_color=fs.COBALT_HEX)

        bp, bt = fs.add_validation_badge(ax_ren, "Capstone Biomolecular Validation", [
            "Bilayer LJPME: 844 ns/d  ·  removes +10.4% (25σ) bias",
            "Helix 4 fs HMR: 2,992 ns/d (1.71×)  ·  RMSD 0.044 nm",
            "GSD dispersion/elec restart: bitwise dr = dv = 0",
        ])

        def render_k(k: int):
            sb, sh = fb[k], fh[k]
            az = 14.0 * math.sin(2.0 * math.pi * k / n)
            ib = rs.render_t14_bilayer_frame(dev, sb.particles.position, b_tids, b_types, b_groups,
                                             np.asarray(sb.configuration.box[:3], dtype=np.float32),
                                             az=az, el=8.0, w=340, h=540, samples=samples, light_samples=2)
            ih = rs.render_t14_helix_frame(dev, sh.particles.position, h_tids, h_types,
                                           np.asarray(sh.configuration.box[:3], dtype=np.float32),
                                           az=28.0 + 30.0 * math.sin(2.0 * math.pi * k / n), el=14.0,
                                           w=340, h=540, samples=samples, light_samples=2)
            sep = np.full((540, 4, 4), 210, dtype=np.uint8); sep[:, :, 3] = 255
            return np.concatenate([ib, sep, ih], axis=1), rf"$\mathrm{{UA\text{{-}}DMPC\ Bilayer}}\ \ \mid\ \ \mathrm{{\alpha\text{{-}}Helix}}\quad t = {tb[k]:.0f}\ \mathrm{{ps}}$"

        def update_k(k: int):
            sl = slice(0, k + 1)
            l1.set_data(tb[sl], al[sl]); d1.set_data([tb[k]], [al[k]])
            leg1.set_value(f"{np.mean(al[sl]):.4f} nm²")
            l2.set_data(th[sl], rmsd[sl]); d2.set_data([th[k]], [rmsd[k]])
            leg2.set_value(f"{np.mean(rmsd[sl]):.4f} nm")

        _stream_movie(out_dir / "t14_movie.mp4", n, render_k, update_k, fig, canvas, im, cap, bp, bt, fps=fps)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render studio Fresnel dashboard movies.")
    ap.add_argument("--media-dir", type=Path, required=True)
    ap.add_argument("--p2-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--targets", nargs="+", default=["all"])
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    all_ids = ["T04", "T06", "T07", "T08", "T09", "T10", "T11", "T12", "T13", "T14"]
    targets = all_ids if "all" in args.targets else [t.upper() for t in args.targets]
    dev = fs.make_device(mode="cpu", threads=args.threads)

    dispatch = {
        "T04": lambda: movie_t04(dev, args.media_dir, args.p2_root, args.out_dir, args.samples, args.fps),
        "T06": lambda: movie_t06(dev, args.media_dir, args.p2_root, args.out_dir, args.samples, args.fps),
        "T07": lambda: movie_t07(dev, args.p2_root, args.out_dir, args.samples, args.fps),
        "T08": lambda: movie_t08(dev, args.media_dir, args.p2_root, args.out_dir, args.samples, args.fps),
        "T09": lambda: movie_t09(dev, args.media_dir, args.p2_root, args.out_dir, args.samples, args.fps),
        "T10": lambda: movie_t10(dev, args.media_dir, args.p2_root, args.out_dir, args.samples, args.fps),
        "T11": lambda: movie_t11(dev, args.media_dir, args.out_dir, args.samples, args.fps),
        "T12": lambda: movie_t12(dev, args.p2_root, args.out_dir, args.samples, args.fps),
        "T13": lambda: movie_t13(dev, args.media_dir, args.p2_root, args.out_dir, args.samples, args.fps),
        "T14": lambda: movie_t14(dev, args.media_dir, args.out_dir, args.samples, args.fps),
    }

    for tid in targets:
        print(f"[MOVIE] Rendering {tid} (samples={args.samples}, fps={args.fps}, threads={args.threads})...", flush=True)
        dispatch[tid]()


if __name__ == "__main__":
    main()
