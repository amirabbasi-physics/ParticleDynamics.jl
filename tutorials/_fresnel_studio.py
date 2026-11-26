#!/usr/bin/env python3
"""Shared Fresnel path-tracing studio library for ParticleDynamics v1.0.0 tutorials.

Reproduces the signature studio lighting, material, and dashboard aesthetic of
``examples/kg_fresnel_movie.py``:

* Studio lightbox global illumination (``fresnel.light.lightbox()``) on a clean
  bright canvas (``#f7f9fc``).
* Rough, tactile diffuse+specular spheres (``roughness=0.72, specular=0.34``)
  and minimum-image bond cylinders (``roughness=0.64, specular=0.28``) with
  crisp scale-normalized outlines.
* Deep navy periodic box frame and gentle orthographic / orbital studio cameras.
* Unified ``ParticleDynamics`` header, live-animated validation panels with
  ``LiveLegend`` running averages, and fast-start H.264 MP4 encoding via FFmpeg.
"""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path
from typing import Iterable, Sequence

import fresnel
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.offsetbox import (  # noqa: E402
    AnchoredOffsetbox,
    DrawingArea,
    HPacker,
    TextArea,
    VPacker,
)
from matplotlib.patches import FancyBboxPatch  # noqa: E402

# ---------------------------------------------------------------------------
# House palette (matches examples/kg_fresnel_movie.py & tutorial plots)
# ---------------------------------------------------------------------------
BG_HEX = "#f7f9fc"
PANEL_HEX = "#ffffff"
TEXT_HEX = "#172554"
MUTED_HEX = "#526075"
NAVY_HEX = "#0f2942"
TEAL_HEX = "#00897b"
COBALT_HEX = "#1976d2"
AMBER_HEX = "#d97706"
CRIMSON_HEX = "#c62828"
GRID_HEX = "#d8e0ec"

STUDIO_BG_SRGB = [0.965, 0.975, 0.990]
BOX_NAVY_SRGB = [0.10, 0.27, 0.58]

# Signature Kremer-Grest blue-toned chain palette (exact match to kg_fresnel_movie.py)
KG_CHAIN_PALETTE = np.asarray(
    [
        [0.12, 0.31, 0.72],
        [0.16, 0.48, 0.91],
        [0.10, 0.62, 0.79],
        [0.31, 0.32, 0.82],
        [0.09, 0.41, 0.64],
        [0.38, 0.56, 0.94],
    ],
    dtype=np.float32,
)

# High-contrast studio accents in sRGB [0, 1]
PALETTE_SRGB = {
    "navy": np.array([0.07, 0.18, 0.38], dtype=np.float32),
    "cobalt": np.array([0.14, 0.45, 0.85], dtype=np.float32),
    "sky": np.array([0.36, 0.69, 0.95], dtype=np.float32),
    "mist": np.array([0.74, 0.86, 0.96], dtype=np.float32),
    "teal": np.array([0.04, 0.58, 0.54], dtype=np.float32),
    "emerald": np.array([0.10, 0.68, 0.46], dtype=np.float32),
    "amber": np.array([0.92, 0.56, 0.08], dtype=np.float32),
    "gold": np.array([0.96, 0.72, 0.18], dtype=np.float32),
    "coral": np.array([0.88, 0.28, 0.22], dtype=np.float32),
    "crimson": np.array([0.78, 0.14, 0.18], dtype=np.float32),
    "violet": np.array([0.45, 0.26, 0.74], dtype=np.float32),
    "slate": np.array([0.38, 0.44, 0.52], dtype=np.float32),
    "charcoal": np.array([0.22, 0.25, 0.30], dtype=np.float32),
    "pearl": np.array([0.93, 0.95, 0.98], dtype=np.float32),
}


def apply_matplotlib_style() -> None:
    """Apply clean publication typography matching kg_fresnel_movie.py."""
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "axes.edgecolor": "#1e293b",
            "axes.linewidth": 1.3,
            "xtick.color": "#1e293b",
            "ytick.color": "#1e293b",
            "text.color": TEXT_HEX,
            "mathtext.fontset": "dejavusans",
            "figure.facecolor": BG_HEX,
            "axes.facecolor": PANEL_HEX,
        }
    )


def make_device(mode: str = "cpu", threads: int | None = None) -> fresnel.Device:
    """Create a Fresnel rendering device (CPU Embree by default on conda-forge)."""
    return fresnel.Device(mode=mode, n=threads)


def create_studio_scene(
    device: fresnel.Device,
    bg_srgb: Sequence[float] = STUDIO_BG_SRGB,
) -> fresnel.Scene:
    """Create a Fresnel scene configured with Amir's exact KG lightbox lighting."""
    scene = fresnel.Scene(device=device)
    scene.background_color = fresnel.color.linear(bg_srgb)
    scene.background_alpha = 1.0
    scene.lights = fresnel.light.lightbox()
    return scene


def sphere_material(
    roughness: float = 0.72,
    specular: float = 0.34,
    metal: float = 0.0,
) -> fresnel.material.Material:
    """Exact rough tactile sphere material from kg_fresnel_movie.py."""
    return fresnel.material.Material(
        roughness=roughness,
        specular=specular,
        metal=metal,
        primitive_color_mix=1.0,
    )


def bond_material(
    roughness: float = 0.64,
    specular: float = 0.28,
) -> fresnel.material.Material:
    """Exact cylinder bond material from kg_fresnel_movie.py."""
    return fresnel.material.Material(
        roughness=roughness,
        specular=specular,
        primitive_color_mix=1.0,
    )


def linear_cyl_colors(srgb_n23) -> np.ndarray:
    """Convert an (N, 2, 3) sRGB cylinder endpoint color array to linear RGB."""
    arr = np.asarray(srgb_n23, dtype=np.float32)
    return np.asarray(fresnel.color.linear(arr.reshape(-1, 3)), dtype=np.float32).reshape(-1, 2, 3)


def add_periodic_box(
    scene: fresnel.Scene,
    lengths: Sequence[float],
    *,
    radius_frac: float = 0.0024,
    color_srgb: Sequence[float] = BOX_NAVY_SRGB,
) -> fresnel.geometry.Box:
    """Add a clean navy periodic box wireframe sized proportionally to the box."""
    Lx, Ly, Lz = float(lengths[0]), float(lengths[1]), float(lengths[2])
    longest = max(Lx, Ly, Lz, 1e-3)
    if Lz <= 1e-6:
        box = [Lx, Ly, 0.0, 0.0, 0.0, 0.0]
        g = fresnel.geometry.Box(scene, box, box_radius=radius_frac * longest)
    else:
        box = [Lx, Ly, Lz, 0.0, 0.0, 0.0]
        g = fresnel.geometry.Box(scene, box, box_radius=radius_frac * longest)
    g.box_color = fresnel.color.linear(color_srgb)
    return g


def set_camera_iso(
    scene: fresnel.Scene,
    lengths: Sequence[float],
    *,
    azimuth_deg: float = 40.0,
    elevation_deg: float = 28.0,
    height_scale: float = 1.55,
    look_at: Sequence[float] = (0.0, 0.0, 0.0),
    up: Sequence[float] = (0.0, 0.0, 1.0),
) -> None:
    """Position an orthographic camera along an isometric / orbital view angle."""
    Lx, Ly, Lz = float(lengths[0]), float(lengths[1]), float(lengths[2])
    longest = max(Lx, Ly, Lz, 1e-3)
    dist = 3.4 * longest
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    cx = look_at[0] + dist * math.cos(el) * math.cos(az)
    cy = look_at[1] + dist * math.cos(el) * math.sin(az)
    cz = look_at[2] + dist * math.sin(el)
    scene.camera = fresnel.camera.Orthographic(
        position=(cx, cy, cz),
        look_at=tuple(look_at),
        up=tuple(up),
        height=height_scale * longest,
    )


def set_camera_front(
    scene: fresnel.Scene,
    lengths: Sequence[float],
    *,
    azimuth_deg: float = 12.0,
    elevation_deg: float = 8.0,
    height_scale: float = 1.18,
    look_at: Sequence[float] = (0.0, 0.0, 0.0),
    up: Sequence[float] = (0.0, 0.0, 1.0),
) -> None:
    """Side/front studio view ideal for slabs, bilayers, nanopores, and rods."""
    Lx, Ly, Lz = float(lengths[0]), float(lengths[1]), float(lengths[2])
    longest = max(Lx, Ly, Lz, 1e-3)
    dist = 3.6 * longest
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    cx = look_at[0] + dist * math.cos(el) * math.cos(az)
    cy = look_at[1] + dist * math.cos(el) * math.sin(az)
    cz = look_at[2] + dist * math.sin(el)
    # Height fitted to Z (or vertical extent) + slight perspective margin
    v_span = max(Lz, 0.85 * max(Lx, Ly))
    scene.camera = fresnel.camera.Orthographic(
        position=(cx, cy, cz),
        look_at=tuple(look_at),
        up=tuple(up),
        height=height_scale * v_span,
    )


def set_camera_top_2d(
    scene: fresnel.Scene,
    Lx: float,
    Ly: float,
    *,
    margin: float = 1.07,
) -> None:
    """Crisp top-down orthographic studio camera for 2D simulations."""
    span = max(Lx, Ly)
    scene.camera = fresnel.camera.Orthographic(
        position=(0.0, 0.0, 2.5 * span),
        look_at=(0.0, 0.0, 0.0),
        up=(0.0, 1.0, 0.0),
        height=margin * Ly,
    )


def minimum_image_bond_points(
    positions: np.ndarray,
    groups: np.ndarray,
    lengths: np.ndarray,
) -> np.ndarray:
    """Return short minimum-image bond segments centered inside the primary box."""
    first = positions[groups[:, 0]]
    delta = positions[groups[:, 1]] - first
    for axis in range(3):
        L = float(lengths[axis])
        if L > 1e-6:
            delta[:, axis] -= L * np.floor(delta[:, axis] / L + 0.5)
    middle = first + 0.5 * delta
    for axis in range(3):
        L = float(lengths[axis])
        if L > 1e-6:
            middle[:, axis] -= L * np.floor(middle[:, axis] / L + 0.5)
    return np.stack((middle - 0.5 * delta, middle + 0.5 * delta), axis=1).astype(
        np.float32
    )


def wrap_positions(positions: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Wrap coordinates into [-L/2, L/2) along all positive periodic axes."""
    pos = np.asarray(positions, dtype=np.float32).copy()
    for axis in range(3):
        L = float(lengths[axis])
        if L > 1e-6:
            pos[:, axis] -= L * np.floor(pos[:, axis] / L + 0.5)
    return pos


def pathtrace_rgb(
    scene: fresnel.Scene,
    width: int,
    height: int,
    *,
    samples: int = 32,
    light_samples: int = 4,
    seed: int = 7,
) -> np.ndarray:
    """Path-trace a Fresnel scene and return an (H, W, 4) uint8 RGBA array."""
    scene.camera  # ensure camera is configured
    out = fresnel.pathtrace(
        scene,
        w=int(width),
        h=int(height),
        samples=int(samples),
        light_samples=int(light_samples),
    )
    return np.asarray(out[:], dtype=np.uint8)


def colormap_srgb(values: np.ndarray, cmap_name: str, vmin: float, vmax: float) -> np.ndarray:
    """Map scalar array to sRGB float32 colors in [0, 1] via a Matplotlib colormap."""
    cmap = matplotlib.colormaps[cmap_name]
    norm = np.clip((np.asarray(values, dtype=np.float64) - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    rgba = cmap(norm)
    return np.asarray(rgba[:, :3], dtype=np.float32)


def style_dashboard_axis(axis, tick_size: int = 12) -> None:
    """Apply clean house plot styling matching kg_fresnel_movie.py."""
    axis.set_facecolor(PANEL_HEX)
    axis.tick_params(colors="#1e293b", labelsize=tick_size, direction="in", length=6, width=1.2)
    for spine in axis.spines.values():
        spine.set_color("#1e293b")
        spine.set_linewidth(1.2)
    axis.grid(True, color=GRID_HEX, linestyle="--", linewidth=0.7)
    axis.set_axisbelow(True)
    axis.xaxis.label.set_color("#1e293b")
    axis.yaxis.label.set_color("#1e293b")
    axis.title.set_color(NAVY_HEX)


class LiveLegend:
    """Two-row live legend highlighting the running average in bold crimson."""

    def __init__(
        self,
        axis,
        reference: str,
        average_label: str,
        *,
        loc: str = "lower right",
        fontsize: int = 10,
        ref_color: str = CRIMSON_HEX,
        line_color: str = NAVY_HEX,
    ) -> None:
        self.value = TextArea(
            "",
            textprops={"color": ref_color, "fontsize": fontsize + 1, "fontweight": "bold"},
        )
        ref_row = HPacker(
            children=(self._swatch(ref_color, "--"), self._label(reference, fontsize)),
            align="center",
            pad=0,
            sep=5,
        )
        avg_row = HPacker(
            children=(self._swatch(line_color, "-"), self._label(average_label, fontsize), self.value),
            align="center",
            pad=0,
            sep=4,
        )
        box = VPacker(children=(ref_row, avg_row), align="left", pad=0, sep=2)
        self.artist = AnchoredOffsetbox(
            loc=loc,
            child=box,
            frameon=True,
            pad=0.35,
            borderpad=0.45,
        )
        self.artist.patch.set_facecolor((1.0, 1.0, 1.0, 0.90))
        self.artist.patch.set_edgecolor("#cbd5e1")
        self.artist.patch.set_linewidth(0.9)
        axis.add_artist(self.artist)

    @staticmethod
    def _label(text: str, fontsize: int) -> TextArea:
        return TextArea(text, textprops={"color": "#1e293b", "fontsize": fontsize})

    @staticmethod
    def _swatch(color: str, linestyle: str) -> DrawingArea:
        area = DrawingArea(24, 10, 0, 0)
        area.add_artist(Line2D((1, 23), (5, 5), color=color, linewidth=2.2, linestyle=linestyle))
        return area

    def set_value(self, text: str) -> None:
        self.value.set_text(text)


class FFmpegWriter:
    """Stream RGBA frames directly into a web-ready H.264 MP4 movie."""

    def __init__(
        self,
        output_path: Path | str,
        width: int,
        height: int,
        *,
        fps: int = 30,
        crf: int = 21,
        preset: str = "medium",
    ) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg executable not found in PATH")
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "warning",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgba",
            "-video_size",
            f"{int(width)}x{int(height)}",
            "-framerate",
            str(int(fps)),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            str(int(crf)),
            "-preset",
            preset,
            "-movflags",
            "+faststart",
            str(self.output_path),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, rgba_bytes: bytes) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(rgba_bytes)

    def close(self) -> None:
        if self.proc.stdin is not None:
            self.proc.stdin.close()
        rc = self.proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with code {rc} for {self.output_path}")

    def __enter__(self) -> "FFmpegWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def compose_snapshot_card(
    panels: Sequence[tuple[np.ndarray, str]],
    *,
    title: str,
    subtitle: str,
    badges: Sequence[tuple[str, str]] = (),
    footer: str = "",
    output_path: Path | str,
    width: int = 1600,
    height: int = 900,
) -> None:
    """Compose 1 or 2 studio path-traced panels into a crisp 300-DPI-feel hero PNG card."""
    apply_matplotlib_style()
    dpi = 100
    fig = Figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor=BG_HEX)
    canvas = FigureCanvasAgg(fig)

    fig.text(
        0.5,
        0.962,
        title,
        color=TEXT_HEX,
        fontsize=22,
        fontweight="bold",
        ha="center",
        va="top",
    )
    fig.text(
        0.5,
        0.912,
        subtitle,
        color=MUTED_HEX,
        fontsize=13.5,
        ha="center",
        va="top",
    )

    n = len(panels)
    bottom = 0.115 if (badges or footer) else 0.055
    top = 0.825
    gs = fig.add_gridspec(
        1,
        n,
        left=0.03,
        right=0.97,
        bottom=bottom,
        top=top,
        wspace=0.04,
    )
    for idx, (img, cap) in enumerate(panels):
        ax = fig.add_subplot(gs[0, idx])
        ax.set_facecolor(BG_HEX)
        ax.imshow(img, interpolation="bilinear")
        ax.set_axis_off()
        if cap:
            ax.set_title(cap, fontsize=14, fontweight="bold", color=NAVY_HEX, pad=8)

    if badges:
        # Draw a crisp legend / swatch strip at bottom-center
        x0 = 0.5 - 0.095 * (len(badges) - 1)
        items = []
        for label, color_hex in badges:
            dot = DrawingArea(16, 14, 0, 0)
            from matplotlib.patches import Circle

            dot.add_artist(
                Circle((8, 7), radius=5.5, facecolor=color_hex, edgecolor="#1e293b", linewidth=0.9)
            )
            txt = TextArea(label, textprops={"color": TEXT_HEX, "fontsize": 12, "fontweight": "bold"})
            items.append(HPacker(children=(dot, txt), align="center", pad=0, sep=5))
        strip = HPacker(children=items, align="center", pad=4, sep=20)
        pill = AnchoredOffsetbox(
            loc="lower center",
            child=strip,
            frameon=True,
            pad=0.35,
            borderpad=0.3,
            bbox_to_anchor=(0.5, 0.042 if footer else 0.025),
            bbox_transform=fig.transFigure,
        )
        pill.patch.set_facecolor((1.0, 1.0, 1.0, 0.94))
        pill.patch.set_edgecolor("#cbd5e1")
        pill.patch.set_linewidth(1.1)
        fig.add_artist(pill)

    if footer:
        fig.text(
            0.5,
            0.014,
            footer,
            color=MUTED_HEX,
            fontsize=11,
            ha="center",
            va="bottom",
        )

    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba(), dtype=np.uint8)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").convert("RGB").save(out, optimize=True)


def add_validation_badge(ax, title: str, lines: Sequence[str], *, visible: bool = False):
    """Create a clean translucent summary overlay box matching kg_fresnel_movie.py."""
    patch = FancyBboxPatch(
        (0.07, 0.35),
        0.86,
        0.30,
        transform=ax.transAxes,
        boxstyle="round,pad=0.025",
        facecolor=(1.0, 1.0, 1.0, 0.94),
        edgecolor=TEAL_HEX,
        linewidth=1.8,
        visible=visible,
        zorder=8,
    )
    ax.add_patch(patch)
    texts = []
    t_title = ax.text(
        0.5,
        0.595,
        title,
        transform=ax.transAxes,
        ha="center",
        va="center",
        color=NAVY_HEX,
        fontsize=14,
        fontweight="bold",
        visible=visible,
        zorder=9,
    )
    texts.append(t_title)
    ys = np.linspace(0.51, 0.405, max(len(lines), 1))
    for y, line in zip(ys, lines):
        texts.append(
            ax.text(
                0.5,
                float(y),
                line,
                transform=ax.transAxes,
                ha="center",
                va="center",
                color=TEXT_HEX,
                fontsize=11.0,
                fontweight="bold",
                visible=visible,
                zorder=9,
            )
        )
    return patch, texts
