#!/usr/bin/env python3
"""Render studio path-traced Fresnel hero snapshots (T01–T14) for ParticleDynamics.

Uses the exact studio lightbox lighting, tactile rough materials, crisp ink
outlines, and clean bright backdrop from ``examples/kg_fresnel_movie.py`` via
``tutorials/_fresnel_studio.py``.

Usage::

    python tutorials/render_snapshots.py --media-dir /path/to/gsd_dir \\
        --out-dir docs/src/assets/tutorials --targets all --threads 16
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import fresnel
import gsd.hoomd
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _fresnel_studio as fs  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers for molecular geometry & visual structure detection
# ---------------------------------------------------------------------------
def water_oh_bonds(pos: np.ndarray, typeids: np.ndarray, lengths: np.ndarray, o_tid: int, h_tid: int) -> np.ndarray:
    """Infer covalent O-H bonds for sequential (O, H, H) water molecules."""
    o_idx = np.flatnonzero(typeids == o_tid)
    pairs = []
    N = len(typeids)
    for oi in o_idx:
        if oi + 2 < N and typeids[oi + 1] == h_tid and typeids[oi + 2] == h_tid:
            pairs.append((oi, oi + 1))
            pairs.append((oi, oi + 2))
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(pairs, dtype=np.int64)


def water_hbonds(pos: np.ndarray, o_idx: np.ndarray, lengths: np.ndarray, r_oo_max: float = 0.33) -> np.ndarray:
    """Detect water-water H-bond O...O bridges (geometric O-O + donor H angle check)."""
    if len(o_idx) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    o_pos = pos[o_idx]
    h1_pos = pos[o_idx + 1]
    h2_pos = pos[o_idx + 2]
    L = np.asarray(lengths, dtype=np.float32)
    pairs = []
    n = len(o_idx)
    for i in range(n):
        d = o_pos - o_pos[i]
        d -= L * np.floor(d / L + 0.5)
        r2 = np.sum(d * d, axis=1)
        nbrs = np.flatnonzero((r2 > 0.04) & (r2 < r_oo_max * r_oo_max))
        if len(nbrs) == 0:
            continue
        # Unit O->H vectors for donor i
        oh1 = h1_pos[i] - o_pos[i]
        oh1 -= L * np.floor(oh1 / L + 0.5)
        oh1 /= max(np.linalg.norm(oh1), 1e-8)
        oh2 = h2_pos[i] - o_pos[i]
        oh2 -= L * np.floor(oh2 / L + 0.5)
        oh2 /= max(np.linalg.norm(oh2), 1e-8)
        for j in nbrs:
            u = d[j] / max(math.sqrt(float(r2[j])), 1e-8)
            if float(np.dot(oh1, u)) > 0.866 or float(np.dot(oh2, u)) > 0.866:
                pairs.append((int(o_idx[i]), int(o_idx[j])))
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(pairs, dtype=np.int64)


def compute_psi6_2d(pos2d: np.ndarray, Lx: float, Ly: float, r_cut: float = 1.45):
    """Compute local 6-fold bond-orientational order psi6 and coordination count."""
    N = len(pos2d)
    # Fast cell list for 2D periodic disks
    nx = max(1, int(Lx / r_cut))
    ny = max(1, int(Ly / r_cut))
    cx = np.floor((pos2d[:, 0] + 0.5 * Lx) / Lx * nx).astype(np.int64) % nx
    cy = np.floor((pos2d[:, 1] + 0.5 * Ly) / Ly * ny).astype(np.int64) % ny
    cells: dict[tuple[int, int], list[int]] = {}
    for i in range(N):
        cells.setdefault((int(cx[i]), int(cy[i])), []).append(i)
    psi6 = np.zeros(N, dtype=np.complex128)
    zcnt = np.zeros(N, dtype=np.int32)
    rc2 = r_cut * r_cut
    for (ix, iy), idxs in cells.items():
        cand = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                cand.extend(cells.get(((ix + dx) % nx, (iy + dy) % ny), ()))
        cand_arr = np.asarray(cand, dtype=np.int64)
        cpos = pos2d[cand_arr]
        for i in idxs:
            dv = cpos - pos2d[i]
            dv[:, 0] -= Lx * np.floor(dv[:, 0] / Lx + 0.5)
            dv[:, 1] -= Ly * np.floor(dv[:, 1] / Ly + 0.5)
            d2 = dv[:, 0] ** 2 + dv[:, 1] ** 2
            m = (d2 > 1e-8) & (d2 < rc2)
            cnt = int(np.sum(m))
            zcnt[i] = cnt
            if cnt > 0:
                ang = np.arctan2(dv[m, 1], dv[m, 0])
                psi6[i] = np.mean(np.exp(6j * ang))
    return psi6, zcnt


def local_density_2d(pos2d: np.ndarray, Lx: float, Ly: float, radius: float = 3.5) -> np.ndarray:
    """Compute local 2D packing fraction around each disk of diameter 1."""
    N = len(pos2d)
    nx = max(1, int(Lx / radius))
    ny = max(1, int(Ly / radius))
    cx = np.floor((pos2d[:, 0] + 0.5 * Lx) / Lx * nx).astype(np.int64) % nx
    cy = np.floor((pos2d[:, 1] + 0.5 * Ly) / Ly * ny).astype(np.int64) % ny
    cells: dict[tuple[int, int], list[int]] = {}
    for i in range(N):
        cells.setdefault((int(cx[i]), int(cy[i])), []).append(i)
    r2_lim = radius * radius
    area_disk = 0.25 * math.pi
    area_win = math.pi * r2_lim
    phi = np.zeros(N, dtype=np.float64)
    for (ix, iy), idxs in cells.items():
        cand = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                cand.extend(cells.get(((ix + dx) % nx, (iy + dy) % ny), ()))
        cpos = pos2d[np.asarray(cand, dtype=np.int64)]
        for i in idxs:
            dv = cpos - pos2d[i]
            dv[:, 0] -= Lx * np.floor(dv[:, 0] / Lx + 0.5)
            dv[:, 1] -= Ly * np.floor(dv[:, 1] / Ly + 0.5)
            cnt = int(np.sum(dv[:, 0] ** 2 + dv[:, 1] ** 2 <= r2_lim))
            phi[i] = cnt * area_disk / area_win
    return phi


# ---------------------------------------------------------------------------
# Individual Studio Snapshot Renderers (T01 – T14)
# ---------------------------------------------------------------------------
def render_t01(dev, media_dir: Path, out_dir: Path, samples: int) -> None:
    with gsd.hoomd.open(media_dir / "t01_lj_liquid.gsd", "r") as f:
        s = f[-1]
    L = np.asarray(s.configuration.box[:3], dtype=np.float32)
    pos = fs.wrap_positions(s.particles.position, L)
    vel = np.asarray(s.particles.velocity, dtype=np.float32)
    speed = np.linalg.norm(vel, axis=1)

    sc = fs.create_studio_scene(dev)
    g = fresnel.geometry.Sphere(sc, N=len(pos), radius=0.47)
    g.position[:] = pos
    g.material = fs.sphere_material()
    g.outline_width = 0.018
    # Clean cobalt-to-amber thermal speed gradient
    srgb = fs.colormap_srgb(speed, "viridis", float(np.percentile(speed, 5)), float(np.percentile(speed, 95)))
    g.color[:] = fresnel.color.linear(srgb)
    fs.add_periodic_box(sc, L)
    fs.set_camera_iso(sc, L, azimuth_deg=38, elevation_deg=26, height_scale=1.50)
    img = fs.pathtrace_rgb(sc, 1080, 820, samples=samples, light_samples=4)

    fs.compose_snapshot_card(
        [(img, "Equilibrated Dense LJ Liquid (N = 2,048, T* = 0.90, ρ* = 0.80)")],
        title="ParticleDynamics  ·  Tutorial T01",
        subtitle="Lennard-Jones Equation of State & Transport  ·  Particles Colored by Thermal Speed |v|",
        badges=[
            ("Slow / caged atoms", "#3b528b"),
            ("Mean thermal speed", "#21918c"),
            ("Fast mobile atoms", "#fde725"),
        ],
        footer="MBWR EOS agreement: U*/N within 0.04–0.23%, P* within 0.16–1.0%  ·  Einstein vs Green–Kubo parity: 0.03%",
        output_path=out_dir / "t01_snapshot.png",
        width=1360,
        height=900,
    )


def render_t02(dev, media_dir: Path, out_dir: Path, samples: int) -> None:
    with gsd.hoomd.open(media_dir / "t01_lj_liquid.gsd", "r") as f:
        s = f[-1]
    L = np.asarray(s.configuration.box[:3], dtype=np.float32)
    pos = fs.wrap_positions(s.particles.position, L)
    vel = np.asarray(s.particles.velocity, dtype=np.float32)
    ke = 0.5 * np.sum(vel * vel, axis=1)

    # Cut open the front octant to reveal the canonical interior thermal distribution
    mask = ~((pos[:, 0] > 0.0) & (pos[:, 1] > 0.0) & (pos[:, 2] > 0.0))
    pos_c = pos[mask]
    ke_c = ke[mask]

    sc = fs.create_studio_scene(dev)
    g = fresnel.geometry.Sphere(sc, N=len(pos_c), radius=0.47)
    g.position[:] = pos_c
    g.material = fs.sphere_material()
    g.outline_width = 0.018
    srgb = fs.colormap_srgb(ke_c, "RdYlBu_r", 0.2, 3.4)
    g.color[:] = fresnel.color.linear(srgb)
    fs.add_periodic_box(sc, L)
    fs.set_camera_iso(sc, L, azimuth_deg=44, elevation_deg=29, height_scale=1.50)
    img = fs.pathtrace_rgb(sc, 1080, 820, samples=samples, light_samples=4)

    fs.compose_snapshot_card(
        [(img, "Octant Cutaway Colored by Single-Particle Kinetic Energy Kᵢ / kBT")],
        title="ParticleDynamics  ·  Tutorial T02",
        subtitle="Canonical Thermostat Accuracy (BAOAB, CSVR & Nosé–Hoover Chains)  ·  Exact Maxwell–Boltzmann Ensemble",
        badges=[
            ("Low Kᵢ (cold tail)", "#313695"),
            ("Equipartition 3/2 kBT", "#fee090"),
            ("High Kᵢ (hot tail)", "#a50026"),
        ],
        footer="BAOAB config bias 13.6× smaller than NHC at Δt = 0.02  ·  CSVR ⟨K⟩/K_can = 1.0002, var(K)/var_can = 0.975",
        output_path=out_dir / "t02_snapshot.png",
        width=1360,
        height=900,
    )


def render_t03(dev, media_dir: Path, out_dir: Path, samples: int) -> None:
    """Studio 3D visualization of an optical-trap pulling ensemble across an asymmetric double well."""
    rng = np.random.default_rng(303)
    # Build a crisp 3D double-well potential surface U(x) = 3.0(x^2 - 1)^2 - 0.85x as tiled spheres/ribs
    xs = np.linspace(-1.85, 1.85, 58)
    ys = np.linspace(-1.35, 1.35, 22)
    XX, YY = np.meshgrid(xs, ys)
    # Asymmetric double well matching T03 (barrier ~3 kBT, ΔF = -2.559 kBT)
    ZZ = 0.22 * (3.0 * (XX ** 2 - 1.0) ** 2 - 0.85 * XX) - 0.85
    surf_pts = np.column_stack([XX.ravel(), YY.ravel(), ZZ.ravel()]).astype(np.float32)

    sc = fs.create_studio_scene(dev)
    # Potential landscape surface mesh of fine rough slate/blue beads
    gs = fresnel.geometry.Sphere(sc, N=len(surf_pts), radius=0.058)
    gs.position[:] = surf_pts
    gs.material = fs.sphere_material(roughness=0.82, specular=0.22)
    gs.outline_width = 0.004
    z_norm = (ZZ.ravel() - ZZ.min()) / max(ZZ.max() - ZZ.min(), 1e-6)
    surf_rgb = fs.colormap_srgb(z_norm, "Blues_r", -0.25, 1.15)
    gs.color[:] = fresnel.color.linear(surf_rgb)

    # Ensemble of colloidal particles being pulled across the barrier at 3 protocol snapshots
    lambdas = [-1.05, 0.05, 1.08]
    y_lanes = [-0.85, 0.0, 0.85]
    bead_pos = []
    bead_col = []
    trap_pts = []
    trap_cols = []
    lane_colors = [fs.PALETTE_SRGB["cobalt"], fs.PALETTE_SRGB["amber"], fs.PALETTE_SRGB["teal"]]
    for lam, y0, col in zip(lambdas, y_lanes, lane_colors):
        # 18 replica beads clustered near the trap with realistic lag behind lam
        x_b = lam - 0.14 + rng.normal(0.0, 0.11, size=18)
        y_b = y0 + rng.uniform(-0.26, 0.26, size=18)
        z_b = 0.22 * (3.0 * (x_b ** 2 - 1.0) ** 2 - 0.85 * x_b) - 0.68
        for k in range(18):
            bead_pos.append([x_b[k], y_b[k], z_b[k]])
            bead_col.append(col)
        # Moving laser trap beam cylinder above each lane center
        z_top = 1.45
        z_bot = 0.22 * (3.0 * (lam ** 2 - 1.0) ** 2 - 0.85 * lam) - 0.68
        trap_pts.append([[lam, y0, z_bot], [lam, y0, z_top]])
        trap_cols.append([fs.PALETTE_SRGB["crimson"], fs.PALETTE_SRGB["crimson"]])

    gb = fresnel.geometry.Sphere(sc, N=len(bead_pos), radius=0.095)
    gb.position[:] = np.asarray(bead_pos, dtype=np.float32)
    gb.material = fs.sphere_material(roughness=0.58, specular=0.45)
    gb.outline_width = 0.012
    gb.color[:] = fresnel.color.linear(np.asarray(bead_col, dtype=np.float32))

    gt = fresnel.geometry.Cylinder(sc, N=len(trap_pts))
    gt.points[:] = np.asarray(trap_pts, dtype=np.float32)
    gt.radius[:] = 0.036
    gt.material = fs.bond_material()
    gt.outline_width = 0.008
    gt.color[:] = fs.linear_cyl_colors(trap_cols)

    # Direction arrow cylinder along top
    ga = fresnel.geometry.Cylinder(sc, N=1)
    ga.points[:] = np.asarray([[[-1.1, 0.0, 1.38], [1.1, 0.0, 1.38]]], dtype=np.float32)
    ga.radius[:] = 0.028
    ga.material = fs.bond_material()
    ga.color[:] = fs.linear_cyl_colors([[fs.PALETTE_SRGB["navy"], fs.PALETTE_SRGB["navy"]]])

    sc.camera = fresnel.camera.Orthographic(
        position=(0.25, -6.2, 3.6),
        look_at=(0.0, 0.0, 0.12),
        up=(0.0, 0.0, 1.0),
        height=3.95,
    )
    img = fs.pathtrace_rgb(sc, 1180, 780, samples=samples, light_samples=4)

    fs.compose_snapshot_card(
        [(img, "GPU-Parallel Optical-Trap Pulling Across an Asymmetric Double-Well Landscape")],
        title="ParticleDynamics  ·  Tutorial T03",
        subtitle="Jarzynski Equality & Hummer–Szabo PMF  ·  262,144 Zero-Sync GPU Pulling Trajectories",
        badges=[
            ("Initial basin (λ₀)", "#1976d2"),
            ("Barrier crossing (λ_mid)", "#d97706"),
            ("Target basin (λ₁)", "#00897b"),
            ("Moving harmonic trap", "#c62828"),
        ],
        footer="Exact ΔF = −2.559 kBT recovered within 0.004–0.035 kBT across all 4 pulling speeds  ·  PMF RMSE = 0.0099 kBT",
        output_path=out_dir / "t03_snapshot.png",
        width=1380,
        height=880,
    )


def render_water_scene(dev, pos, typeids, L, *, o_tid=0, h_tid=1, az=38.0, el=24.0, height_scale=1.42, w=960, h=820, samples=32, light_samples=4):
    """Render a crisp studio 3D rigid water box with covalent O-H bonds & teal H-bonds."""
    sc = fs.create_studio_scene(dev)
    pos = fs.wrap_positions(pos, L)
    o_mask = typeids == o_tid
    h_mask = typeids == h_tid
    o_idx = np.flatnonzero(o_mask)

    # Oxygen & Hydrogen spheres
    radii = np.where(o_mask, 0.082, 0.052).astype(np.float32)
    colors = np.zeros((len(pos), 3), dtype=np.float32)
    colors[o_mask] = fs.PALETTE_SRGB["cobalt"]
    colors[h_mask] = fs.PALETTE_SRGB["pearl"]

    gs = fresnel.geometry.Sphere(sc, N=len(pos))
    gs.position[:] = pos
    gs.radius[:] = radii
    gs.material = fs.sphere_material()
    gs.outline_width = 0.0055
    gs.color[:] = fresnel.color.linear(colors)

    # Covalent O-H bonds
    oh_pairs = water_oh_bonds(pos, typeids, L, o_tid, h_tid)
    if len(oh_pairs) > 0:
        gb = fresnel.geometry.Cylinder(sc, N=len(oh_pairs))
        gb.points[:] = fs.minimum_image_bond_points(pos, oh_pairs, L)
        gb.radius[:] = 0.026
        gb.material = fs.bond_material()
        gb.outline_width = 0.0035
        c_oh = np.stack((fs.PALETTE_SRGB["cobalt"], fs.PALETTE_SRGB["pearl"]), axis=0)
        gb.color[:] = fs.linear_cyl_colors(np.broadcast_to(c_oh, (len(oh_pairs), 2, 3)))

    # Hydrogen bonds (O...O bridges) in vibrant teal
    hb_pairs = water_hbonds(pos, o_idx, L, r_oo_max=0.335)
    if len(hb_pairs) > 0:
        gh = fresnel.geometry.Cylinder(sc, N=len(hb_pairs))
        gh.points[:] = fs.minimum_image_bond_points(pos, hb_pairs, L)
        gh.radius[:] = 0.013
        gh.material = fs.bond_material(roughness=0.50, specular=0.45)
        gh.outline_width = 0.0018
        c_hb = np.broadcast_to(fs.PALETTE_SRGB["teal"], (len(hb_pairs), 2, 3))
        gh.color[:] = fs.linear_cyl_colors(c_hb)

    fs.add_periodic_box(sc, L, radius_frac=0.0032)
    fs.set_camera_iso(sc, L, azimuth_deg=az, elevation_deg=el, height_scale=height_scale)
    return fs.pathtrace_rgb(sc, w, h, samples=samples, light_samples=light_samples)


def render_t04(dev, media_dir: Path, out_dir: Path, samples: int) -> None:
    with gsd.hoomd.open(media_dir / "t04_spce_water.gsd", "r") as f:
        s = f[-1]
    L = np.asarray(s.configuration.box[:3], dtype=np.float32)
    tids = np.asarray(s.particles.typeid, dtype=np.int32)
    types = list(s.particles.types)
    o_tid = types.index("O") if "O" in types else 0
    h_tid = types.index("H") if "H" in types else 1
    img = render_water_scene(dev, s.particles.position, tids, L, o_tid=o_tid, h_tid=h_tid, samples=samples, w=1040, h=820)

    fs.compose_snapshot_card(
        [(img, "SPC/E Rigid Water Tetrahedral Hydrogen-Bond Network (512 H₂O, 298 K, 1 bar)")],
        title="ParticleDynamics  ·  Tutorial T04",
        subtitle="Rigid Water Benchmark (SPC/E vs TIP3P)  ·  C²-ESP + CompactFFT + SETTLE + NPT Barostats",
        badges=[
            ("Oxygen (O)", "#1976d2"),
            ("Hydrogen (H)", "#eef2f8"),
            ("Detected H-bond network", "#00897b"),
        ],
        footer="SPC/E ρ = 0.9938 g/cm³, ε₀ = 66 ± 3  ·  StochasticCellRescaling vs MonteCarloBarostat parity: 0.01%",
        output_path=out_dir / "t04_snapshot.png",
        width=1360,
        height=900,
    )


def render_t05(dev, media_dir: Path, p2_root: Path, out_dir: Path, samples: int) -> None:
    """True-to-scale Yeh–Hummer finite-size comparison: small periodic cube vs 8× larger cube."""
    gsd_path = p2_root / "p2-t05/tutorials/T05_yeh_hummer_diffusion/out/traj_spce_N512_nve_verify.gsd"
    if not gsd_path.exists():
        gsd_path = media_dir / "t04_spce_water.gsd"
    with gsd.hoomd.open(gsd_path, "r") as f:
        s = f[-1]
    L1 = np.asarray(s.configuration.box[:3], dtype=np.float32)
    pos1 = fs.wrap_positions(s.particles.position, L1)
    tids1 = np.asarray(s.particles.typeid, dtype=np.int32)
    types = list(s.particles.types)
    o_tid = types.index("O") if "O" in types else 0
    h_tid = types.index("H") if "H" in types else 1

    # Left panel: N = 512 box rendered at the SAME camera height as N = 4096 (true scale!)
    L2 = 2.0 * L1
    sc1 = fs.create_studio_scene(dev)
    o1 = tids1 == o_tid
    g1 = fresnel.geometry.Sphere(sc1, N=int(np.sum(o1)), radius=0.115)
    g1.position[:] = pos1[o1]
    g1.material = fs.sphere_material()
    g1.outline_width = 0.008
    g1.color[:] = fresnel.color.linear(np.broadcast_to(fs.PALETTE_SRGB["crimson"], (int(np.sum(o1)), 3)))
    fs.add_periodic_box(sc1, L1, radius_frac=0.006, color_srgb=fs.PALETTE_SRGB["crimson"])
    fs.set_camera_iso(sc1, L2, azimuth_deg=38, elevation_deg=25, height_scale=1.52)
    img1 = fs.pathtrace_rgb(sc1, 760, 760, samples=samples, light_samples=4)

    # Right panel: 2x2x2 periodic supercell = N = 4,096 molecules at exact same scale
    shifts = np.array([[ix, iy, iz] for ix in (-0.5, 0.5) for iy in (-0.5, 0.5) for iz in (-0.5, 0.5)], dtype=np.float32)
    o_pos = pos1[o1]
    pos_big = np.concatenate([o_pos + sh * L1 for sh in shifts], axis=0)
    sc2 = fs.create_studio_scene(dev)
    g2 = fresnel.geometry.Sphere(sc2, N=len(pos_big), radius=0.115)
    g2.position[:] = pos_big
    g2.material = fs.sphere_material()
    g2.outline_width = 0.008
    # Highlight one octant in cobalt and surrounding images in soft sky/teal
    col_big = np.zeros((len(pos_big), 3), dtype=np.float32)
    n_o = len(o_pos)
    for k in range(8):
        col_big[k * n_o : (k + 1) * n_o] = fs.PALETTE_SRGB["cobalt"] if k == 7 else fs.PALETTE_SRGB["sky"]
    g2.color[:] = fresnel.color.linear(col_big)
    fs.add_periodic_box(sc2, L2, radius_frac=0.0032)
    fs.set_camera_iso(sc2, L2, azimuth_deg=38, elevation_deg=25, height_scale=1.52)
    img2 = fs.pathtrace_rgb(sc2, 760, 760, samples=samples, light_samples=4)

    fs.compose_snapshot_card(
        [
            (img1, "N = 512 H₂O  (L = 2.49 nm  ·  −12.2% PBC drag)"),
            (img2, "N = 4,096 H₂O  (L = 4.97 nm  ·  −6.6% drag, same scale)"),
        ],
        title="ParticleDynamics  ·  Tutorial T05",
        subtitle="Yeh–Hummer Hydrodynamic 1/L Scaling of Self-Diffusion  ·  True-to-Scale Periodic Box Comparison",
        badges=[
            ("Small box (strong image drag)", "#c62828"),
            ("Large box N = 4,096 (8× volume)", "#1976d2"),
        ],
        footer="Extracted infinite-box D₀ = 2.775 ± 0.037 × 10⁻⁵ cm²/s (+0.9% vs YH 2004)  ·  η = 0.738 mPa·s (+1.2%)",
        output_path=out_dir / "t05_snapshot.png",
        width=1600,
        height=880,
    )


def render_t06_frame(dev, pos, typeids, L, *, o_tid=0, h_tid=1, az=16.0, el=9.0, w=880, h=820, samples=32, light_samples=4):
    """Render tall 1:1:3 SPC/E water slab with interfacial capillary waves highlighted."""
    sc = fs.create_studio_scene(dev)
    pos = fs.wrap_positions(pos, L)
    # Center liquid slab along z using circular mean of oxygen positions
    o_mask = typeids == o_tid
    o_z = pos[o_mask, 2]
    Lz = float(L[2])
    ang = 2.0 * math.pi * o_z / Lz
    z_com = (Lz / (2.0 * math.pi)) * math.atan2(float(np.mean(np.sin(ang))), float(np.mean(np.cos(ang))))
    pos[:, 2] -= z_com
    pos = fs.wrap_positions(pos, L)

    # Rotate slab horizontally? No — keep tall upright or horizontal! Horizontal (z along X) fills widescreen dramatically!
    pos_h = np.column_stack([pos[:, 2], pos[:, 0], pos[:, 1]]).astype(np.float32)
    L_h = np.array([L[2], L[0], L[1]], dtype=np.float32)

    abs_x = np.abs(pos_h[:, 0])
    radii = np.where(o_mask, 0.092, 0.056).astype(np.float32)
    colors = np.zeros((len(pos), 3), dtype=np.float32)
    # Bulk core = deep cobalt, interfacial capillary zone (1.15 < |z| < 1.85 nm) = bright teal, vapor = amber!
    for i in range(len(pos)):
        if o_mask[i]:
            ax = abs_x[i]
            if ax > 1.95:
                colors[i] = fs.PALETTE_SRGB["amber"]
            elif ax > 1.12:
                colors[i] = fs.PALETTE_SRGB["teal"]
            else:
                colors[i] = fs.PALETTE_SRGB["cobalt"]
        else:
            colors[i] = fs.PALETTE_SRGB["pearl"]

    gs = fresnel.geometry.Sphere(sc, N=len(pos_h))
    gs.position[:] = pos_h
    gs.radius[:] = radii
    gs.material = fs.sphere_material()
    gs.outline_width = 0.008
    gs.color[:] = fresnel.color.linear(colors)

    oh_pairs = water_oh_bonds(pos_h, typeids, L_h, o_tid, h_tid)
    if len(oh_pairs) > 0:
        gb = fresnel.geometry.Cylinder(sc, N=len(oh_pairs))
        gb.points[:] = fs.minimum_image_bond_points(pos_h, oh_pairs, L_h)
        gb.radius[:] = 0.028
        gb.material = fs.bond_material()
        gb.outline_width = 0.004
        gb.color[:] = fs.linear_cyl_colors(np.stack((colors[oh_pairs[:, 0]], colors[oh_pairs[:, 1]]), axis=1))

    fs.add_periodic_box(sc, L_h, radius_frac=0.0028)
    # Front-angled view ensuring full 9.6 nm horizontal slab fits cleanly at any viewport aspect
    dist = 3.2 * float(L_h[0])
    az_r = math.radians(az)
    el_r = math.radians(el)
    aspect = float(w) / max(float(h), 1.0)
    cam_h = max(0.58 * float(L_h[0]), 1.18 * float(L_h[0]) / max(aspect, 0.5))
    sc.camera = fresnel.camera.Orthographic(
        position=(dist * math.sin(az_r), -dist * math.cos(az_r) * math.cos(el_r), dist * math.sin(el_r)),
        look_at=(0.0, 0.0, 0.0),
        up=(0.0, 0.0, 1.0),
        height=cam_h,
    )
    return fs.pathtrace_rgb(sc, w, h, samples=samples, light_samples=light_samples)


def render_t06(dev, media_dir: Path, out_dir: Path, samples: int) -> None:
    with gsd.hoomd.open(media_dir / "t06_spce_slab.gsd", "r") as f:
        s = f[-1]
    L = np.asarray(s.configuration.box[:3], dtype=np.float32)
    tids = np.asarray(s.particles.typeid, dtype=np.int32)
    types = list(s.particles.types)
    o_tid = types.index("O") if "O" in types else 0
    h_tid = types.index("H") if "H" in types else 1
    img = render_t06_frame(dev, s.particles.position, tids, L, o_tid=o_tid, h_tid=h_tid, samples=samples, w=1320, h=700)

    fs.compose_snapshot_card(
        [(img, "SPC/E Liquid–Vapor Slab (1,000 H₂O, 3.2 × 3.2 × 9.6 nm³, Dual-Mesh C²-ESP + DispersionESP)")],
        title="ParticleDynamics  ·  Tutorial T06",
        subtitle="Why Long-Range Dispersion Matters  ·  Liquid–Vapor Surface Tension with LJPME",
        badges=[
            ("Bulk liquid core (ρ = 996.5 kg/m³)", "#1976d2"),
            ("Gibbs capillary interface", "#00897b"),
            ("Vapor phase", "#d97706"),
        ],
        footer="Dual-mesh LJPME: γ = 62.37 mN/m (0.70 nm) & 62.38 mN/m (0.90 nm) vs Vega & de Miguel 63.6 ± 1.5 mN/m (−12.1% truncated bias eliminated)",
        output_path=out_dir / "t06_snapshot.png",
        width=1520,
        height=880,
    )


def render_t07_frame(dev, pos, typeids, types, L, *, az=38.0, el=24.0, w=960, h=820, samples=32, light_samples=4):
    """Render concentrated 5 m NaCl brine with golden Na+, emerald Cl-, and glowing first-shell waters."""
    sc = fs.create_studio_scene(dev)
    pos = fs.wrap_positions(pos, L)
    ow_tid = types.index("OW")
    hw_tid = types.index("HW")
    na_tid = types.index("Na")
    cl_tid = types.index("Cl")

    na_idx = np.flatnonzero(typeids == na_tid)
    cl_idx = np.flatnonzero(typeids == cl_tid)
    ow_idx = np.flatnonzero(typeids == ow_tid)

    # Identify first-shell hydration waters around Na+ (<0.30 nm) or Cl- (<0.35 nm)
    na_pos = pos[na_idx]
    cl_pos = pos[cl_idx]
    ow_pos = pos[ow_idx]
    shell_o = np.zeros(len(ow_idx), dtype=bool)
    for k, op in enumerate(ow_pos):
        d_na = na_pos - op
        d_na -= L * np.floor(d_na / L + 0.5)
        if np.any(np.sum(d_na * d_na, axis=1) < 0.305 ** 2):
            shell_o[k] = True
            continue
        d_cl = cl_pos - op
        d_cl -= L * np.floor(d_cl / L + 0.5)
        if np.any(np.sum(d_cl * d_cl, axis=1) < 0.355 ** 2):
            shell_o[k] = True

    # Build filtered visible atoms: ALL Na+, ALL Cl-, ALL first-shell waters (full ball-and-stick),
    # plus sparse muted background water oxygens so ions & hydration cages shine!
    vis_pos = []
    vis_rad = []
    vis_col = []
    bond_pairs_pos = []
    bond_cols = []

    for idx in na_idx:
        vis_pos.append(pos[idx])
        vis_rad.append(0.145)
        vis_col.append(fs.PALETTE_SRGB["gold"])
    for idx in cl_idx:
        vis_pos.append(pos[idx])
        vis_rad.append(0.185)
        vis_col.append(fs.PALETTE_SRGB["emerald"])

    for k, oi in enumerate(ow_idx):
        if shell_o[k]:
            # Show front/mid subset of hydration waters at crisp size so box isn't opaque
            if k % 2 == 0:
                vis_pos.append(pos[oi])
                vis_rad.append(0.068)
                vis_col.append(fs.PALETTE_SRGB["cobalt"])
                for hi in (oi + 1, oi + 2):
                    if hi < len(pos) and typeids[hi] == hw_tid:
                        vis_pos.append(pos[hi])
                        vis_rad.append(0.044)
                        vis_col.append(fs.PALETTE_SRGB["pearl"])
                        seg = fs.minimum_image_bond_points(pos, np.array([[oi, hi]], dtype=np.int64), L)[0]
                        bond_pairs_pos.append(seg)
                        bond_cols.append([fs.PALETTE_SRGB["cobalt"], fs.PALETTE_SRGB["pearl"]])
        else:
            # Soft mist dot for bulk water context
            if k % 3 == 0:
                vis_pos.append(pos[oi])
                vis_rad.append(0.038)
                vis_col.append(fs.PALETTE_SRGB["mist"])

    gs = fresnel.geometry.Sphere(sc, N=len(vis_pos))
    gs.position[:] = np.asarray(vis_pos, dtype=np.float32)
    gs.radius[:] = np.asarray(vis_rad, dtype=np.float32)
    gs.material = fs.sphere_material(roughness=0.65, specular=0.40)
    gs.outline_width = 0.007
    gs.color[:] = fresnel.color.linear(np.asarray(vis_col, dtype=np.float32))

    if bond_pairs_pos:
        gb = fresnel.geometry.Cylinder(sc, N=len(bond_pairs_pos))
        gb.points[:] = np.asarray(bond_pairs_pos, dtype=np.float32)
        gb.radius[:] = 0.020
        gb.material = fs.bond_material()
        gb.outline_width = 0.0025
        gb.color[:] = fs.linear_cyl_colors(bond_cols)

    fs.add_periodic_box(sc, L, radius_frac=0.003)
    fs.set_camera_iso(sc, L, azimuth_deg=az, elevation_deg=el, height_scale=1.62)
    return fs.pathtrace_rgb(sc, w, h, samples=samples, light_samples=light_samples)


def render_t07(dev, p2_root: Path, out_dir: Path, samples: int) -> None:
    gsd_path = p2_root / "p2-t07/tutorials/T07_nacl_electrolytes/out/traj_c5_5m.gsd"
    with gsd.hoomd.open(gsd_path, "r") as f:
        s = f[-1]
    L = np.asarray(s.configuration.box[:3], dtype=np.float32)
    tids = np.asarray(s.particles.typeid, dtype=np.int32)
    types = list(s.particles.types)
    img = render_t07_frame(dev, s.particles.position, tids, types, L, samples=samples, w=1040, h=820)

    fs.compose_snapshot_card(
        [(img, "Concentrated 5 m Aqueous NaCl Brine (3,180 Atoms · Zero Salt Precipitation)")],
        title="ParticleDynamics  ·  Tutorial T07",
        subtitle="Aqueous NaCl Electrolytes (Joung–Cheatham SPC/E)  ·  Hydration Shells & Ionic Transport",
        badges=[
            ("Na⁺ (CN_O = 5.79, r = 0.238 nm)", "#f5b82e"),
            ("Cl⁻ (CN_O = 7.07, r = 0.313 nm)", "#1aad75"),
            ("1st-shell hydration H₂O", "#1976d2"),
            ("Bulk solvent", "#bddbf5"),
        ],
        footer="0–5 m solution density within 0.80% of experiment  ·  D(Cl⁻) > D(Na⁺) by +21–33%  ·  H_R⁻¹ = 0.703",
        output_path=out_dir / "t07_snapshot.png",
        width=1380,
        height=900,
    )


def render_t08_panel(dev, pos, typeids, L, *, ion_srgb, az=22.0, el=14.0, w=760, h=760, samples=32, light_samples=4):
    """Render periodic B-DNA rod + condensed counterion atmosphere."""
    sc = fs.create_studio_scene(dev)
    pos = fs.wrap_positions(pos, L)
    rod_mask = typeids == 0
    ion_mask = typeids == 1

    # Add subtle DNA helix groove hint by slight alternating offset? Keep exact physical rod coordinates!
    radii = np.where(rod_mask, 0.72, 0.56).astype(np.float32)
    cols = np.zeros((len(pos), 3), dtype=np.float32)
    cols[rod_mask] = fs.PALETTE_SRGB["navy"]
    # Color condensed ions (r <= 5.5 sigma) vivid, outer free ions pale sky/amber!
    r_cyl = np.hypot(pos[:, 0], pos[:, 1])
    for i in np.flatnonzero(ion_mask):
        if r_cyl[i] <= 5.5:
            cols[i] = ion_srgb
        else:
            cols[i] = 0.45 * ion_srgb + 0.55 * fs.PALETTE_SRGB["mist"]

    gs = fresnel.geometry.Sphere(sc, N=len(pos))
    gs.position[:] = pos
    gs.radius[:] = radii
    gs.material = fs.sphere_material(roughness=0.68, specular=0.38)
    gs.outline_width = 0.055
    gs.color[:] = fresnel.color.linear(cols)

    # Manning cylinder reference rings at z = -14, 0, +14 (r = 5.4 sigma)
    ring_pts = []
    n_seg = 48
    for z0 in (-13.0, 0.0, 13.0):
        for k in range(n_seg):
            a0 = 2.0 * math.pi * k / n_seg
            a1 = 2.0 * math.pi * (k + 1) / n_seg
            ring_pts.append([[5.4 * math.cos(a0), 5.4 * math.sin(a0), z0],
                             [5.4 * math.cos(a1), 5.4 * math.sin(a1), z0]])
    gr = fresnel.geometry.Cylinder(sc, N=len(ring_pts))
    gr.points[:] = np.asarray(ring_pts, dtype=np.float32)
    gr.radius[:] = 0.075
    gr.material = fs.bond_material()
    gr.color[:] = fs.linear_cyl_colors(np.broadcast_to(fs.PALETTE_SRGB["teal"], (len(ring_pts), 2, 3)))

    fs.add_periodic_box(sc, L, radius_frac=0.0024)
    fs.set_camera_front(sc, L, azimuth_deg=az, elevation_deg=el, height_scale=1.18)
    return fs.pathtrace_rgb(sc, w, h, samples=samples, light_samples=light_samples)


def render_t08(dev, media_dir: Path, out_dir: Path, samples: int) -> None:
    with gsd.hoomd.open(media_dir / "t08_dna_mono.gsd", "r") as f1, \
         gsd.hoomd.open(media_dir / "t08_dna_diva.gsd", "r") as f2:
        s1, s2 = f1[-1], f2[-1]
    L = np.asarray(s1.configuration.box[:3], dtype=np.float32)
    img1 = render_t08_panel(dev, s1.particles.position, np.asarray(s1.particles.typeid), L,
                            ion_srgb=fs.PALETTE_SRGB["cobalt"], samples=samples)
    img2 = render_t08_panel(dev, s2.particles.position, np.asarray(s2.particles.typeid), L,
                            ion_srgb=fs.PALETTE_SRGB["crimson"], samples=samples)

    fs.compose_snapshot_card(
        [
            (img1, "Monovalent z = +1 (Na⁺, ξ = 4.2 · P(R_M) = 0.764 vs PB 0.762)"),
            (img2, "Divalent z = +2 (Mg²⁺, Ξ = 35.3 · P(R_M) = 0.922 > PB 0.881)"),
        ],
        title="ParticleDynamics  ·  Tutorial T08",
        subtitle="DNA Manning Counterion Condensation  ·  Mean-Field PB vs Divalent Correlation Over-Condensation",
        badges=[
            ("Frozen B-DNA rod (q = −1e/bead)", "#122e61"),
            ("Condensed Na⁺ (z = +1)", "#1976d2"),
            ("Over-condensed Mg²⁺ (z = +2)", "#c62828"),
            ("Manning radius R_M ring", "#00897b"),
        ],
        footer="C²-ESP + CompactFFT + FreezeGroup (0.0 σ rod drift)  ·  Deserno, Holm & May (2000) correlation excess ΔP = +0.145",
        output_path=out_dir / "t08_snapshot.png",
        width=1600,
        height=900,
    )


def render_t09_frame(dev, pos, typeids, L, *, az=10.0, el=8.0, w=960, h=760, samples=32, light_samples=4):
    """Render atomistic FCC(100) slit nanopore walls + z-layer-colored confined LJ liquid."""
    sc = fs.create_studio_scene(dev)
    pos = fs.wrap_positions(pos, L)
    fl_mask = typeids == 0
    wl_mask = typeids == 1

    # Crop slightly along y for crystal-clear side cutaway into the stratified layers
    vis_mask = pos[:, 1] > -0.35 * L[1]
    p_v = pos[vis_mask]
    fl_v = fl_mask[vis_mask]

    radii = np.where(fl_v, 0.48, 0.45).astype(np.float32)
    cols = np.zeros((len(p_v), 3), dtype=np.float32)
    # Color fluid layers symmetrically by |z| (wall contact layers crimson/amber, inner layers teal/cobalt!)
    abs_z = np.abs(p_v[:, 2])
    for i in range(len(p_v)):
        if not fl_v[i]:
            cols[i] = fs.PALETTE_SRGB["slate"]
        else:
            az_i = abs_z[i]
            if az_i > 1.25:
                cols[i] = fs.PALETTE_SRGB["crimson"]
            elif az_i > 0.42:
                cols[i] = fs.PALETTE_SRGB["teal"]
            else:
                cols[i] = fs.PALETTE_SRGB["amber"]

    gs = fresnel.geometry.Sphere(sc, N=len(p_v))
    gs.position[:] = p_v
    gs.radius[:] = radii
    gs.material = fs.sphere_material(roughness=0.68, specular=0.38)
    gs.outline_width = 0.018
    gs.color[:] = fresnel.color.linear(cols)

    # Box spanning the nanopore region cleanly
    box_vis = np.array([L[0], L[1], min(float(L[2]), 10.2)], dtype=np.float32)
    fs.add_periodic_box(sc, box_vis, radius_frac=0.0026)
    dist = 3.2 * float(max(L[0], L[1]))
    az_r = math.radians(az)
    el_r = math.radians(el)
    sc.camera = fresnel.camera.Orthographic(
        position=(dist * math.sin(az_r), -dist * math.cos(az_r) * math.cos(el_r), dist * math.sin(el_r)),
        look_at=(0.0, 0.0, 0.0),
        up=(0.0, 0.0, 1.0),
        height=1.08 * float(box_vis[2]),
    )
    return fs.pathtrace_rgb(sc, w, h, samples=samples, light_samples=light_samples)


def render_t09(dev, media_dir: Path, out_dir: Path, samples: int) -> None:
    with gsd.hoomd.open(media_dir / "t09_nanopore.gsd", "r") as f:
        s = f[-1]
    L = np.asarray(s.configuration.box[:3], dtype=np.float32)
    img = render_t09_frame(dev, s.particles.position, np.asarray(s.particles.typeid), L, samples=samples, w=1160, h=760)

    fs.compose_snapshot_card(
        [(img, "Stratified Lennard-Jones Fluid Confined Between Frozen FCC(100) Walls (H = 5.0 σ)")],
        title="ParticleDynamics  ·  Tutorial T09",
        subtitle="Confined Fluids in Slit Nanopores  ·  Oscillatory Solvation Layering & Anisotropic Diffusion",
        badges=[
            ("Frozen FCC(100) wall (0.0 σ drift)", "#617085"),
            ("Wall-contact solvation layer", "#c62828"),
            ("Intermediate fluid layers", "#00897b"),
            ("Central midplane layer", "#d97706"),
        ],
        footer="Snook & Henderson (1978) / Magda et al. (1985): layering period Δz = 0.92 σ  ·  FCC corrugation drag −46% on D_∥",
        output_path=out_dir / "t09_snapshot.png",
        width=1420,
        height=880,
    )


def render_t10_frame(dev, pos, L, *, w=820, h=720, samples=24, light_samples=4):
    """Top-down studio Fresnel render of 4,096 2D WCA disks colored by arg(psi6) with defect highlights."""
    Lx, Ly = float(L[0]), float(L[1])
    p2 = pos[:, :2].astype(np.float64).copy()
    p2[:, 0] -= Lx * np.floor(p2[:, 0] / Lx + 0.5)
    p2[:, 1] -= Ly * np.floor(p2[:, 1] / Ly + 0.5)
    psi6, zcnt = compute_psi6_2d(p2, Lx, Ly, r_cut=1.42)
    ang = np.angle(psi6)  # [-pi, pi]
    # Center orientation phase around global director
    mean_ang = float(np.angle(np.mean(psi6)))
    rel_ang = (ang - mean_ang + math.pi) % (2.0 * math.pi) - math.pi
    srgb = fs.colormap_srgb(rel_ang, "twilight_shifted", -math.pi, math.pi)
    defects = zcnt != 6
    # Slightly lift defect disks so subtle shadows mark topological disclinations/dislocations
    p3 = np.column_stack([p2[:, 0], p2[:, 1], np.where(defects, 0.22, 0.0)]).astype(np.float32)
    srgb[defects] = 0.55 * srgb[defects] + 0.45 * fs.PALETTE_SRGB["crimson"]

    sc = fs.create_studio_scene(dev)
    gs = fresnel.geometry.Sphere(sc, N=len(p3), radius=0.47)
    gs.position[:] = p3
    gs.material = fs.sphere_material(roughness=0.72, specular=0.30)
    gs.outline_width = 0.045
    gs.color[:] = fresnel.color.linear(srgb)
    fs.add_periodic_box(sc, (Lx, Ly, 0.0), radius_frac=0.0025)
    fs.set_camera_top_2d(sc, Lx, Ly, margin=1.06)
    return fs.pathtrace_rgb(sc, w, h, samples=samples, light_samples=light_samples)


def render_t10(dev, p2_root: Path, out_dir: Path, samples: int) -> None:
    t10_out = p2_root / "p2-t10/tutorials/T10_2d_melting_hexatic/out"
    with gsd.hoomd.open(t10_out / "traj_wca_r0903.gsd", "r") as f1, \
         gsd.hoomd.open(t10_out / "traj_wca_r0935.gsd", "r") as f2:
        s1, s2 = f1[-1], f2[-1]
    img1 = render_t10_frame(dev, s1.particles.position, s1.configuration.box[:3], samples=samples, w=780, h=680)
    img2 = render_t10_frame(dev, s2.particles.position, s2.configuration.box[:3], samples=samples, w=780, h=680)

    fs.compose_snapshot_card(
        [
            (img1, "Liquid–Hexatic Coexistence (ρ* = 0.903 · |Ψ₆| = 0.45)"),
            (img2, "2D Triangular Solid (ρ* = 0.935 · |Ψ₆| = 0.78)"),
        ],
        title="ParticleDynamics  ·  Tutorial T10",
        subtitle="2D Melting & the Hexatic Phase Transition (N = 4,096 WCA Disks)  ·  Colored by arg ψ₆(rⱼ)",
        badges=[
            ("Crystal axis (arg ψ₆ ≈ 0)", "#e2d9d0"),
            ("Rotated domains (±π/2)", "#4a7aa8"),
            ("Anti-phase / disordered (±π)", "#3c2052"),
            ("Topological z ≠ 6 defects", "#c62828"),
        ],
        footer="Bernard & Krauth (2011) / Kapfer & Krauth (2015): 6σ Mayer–Wood loop  ·  Hexatic η₆ ≤ 1/4 while η_G = 0.36 > 1/3",
        output_path=out_dir / "t10_snapshot.png",
        width=1600,
        height=880,
    )


def render_t11_aoup_frame(dev, pos, L, *, w=760, h=760, samples=24, light_samples=4):
    """Top-down Fresnel render of 2D AOUP MIPS colored by local packing fraction."""
    Lx, Ly = float(L[0]), float(L[1])
    p2 = pos[:, :2].astype(np.float64).copy()
    p2[:, 0] -= Lx * np.floor(p2[:, 0] / Lx + 0.5)
    p2[:, 1] -= Ly * np.floor(p2[:, 1] / Ly + 0.5)
    phi = local_density_2d(p2, Lx, Ly, radius=3.5)
    srgb = fs.colormap_srgb(phi, "YlGnBu", 0.22, 0.88)
    p3 = np.column_stack([p2[:, 0], p2[:, 1], np.zeros(len(p2))]).astype(np.float32)

    sc = fs.create_studio_scene(dev)
    gs = fresnel.geometry.Sphere(sc, N=len(p3), radius=0.47)
    gs.position[:] = p3
    gs.material = fs.sphere_material(roughness=0.70, specular=0.34)
    gs.outline_width = 0.042
    gs.color[:] = fresnel.color.linear(srgb)
    fs.add_periodic_box(sc, (Lx, Ly, 0.0), radius_frac=0.0028)
    fs.set_camera_top_2d(sc, Lx, Ly, margin=1.06)
    return fs.pathtrace_rgb(sc, w, h, samples=samples, light_samples=light_samples)


def render_t11_twot_frame(dev, pos, typeids, L, *, w=760, h=760, samples=24, light_samples=4):
    """Top-down Fresnel render of Weber, Weber & Frey (2016) Two-T demixing (icy blue cold vs coral hot)."""
    Lx, Ly = float(L[0]), float(L[1])
    p2 = pos[:, :2].astype(np.float64).copy()
    p2[:, 0] -= Lx * np.floor(p2[:, 0] / Lx + 0.5)
    p2[:, 1] -= Ly * np.floor(p2[:, 1] / Ly + 0.5)
    p3 = np.column_stack([p2[:, 0], p2[:, 1], np.where(typeids == 0, 0.06, 0.0)]).astype(np.float32)

    cols = np.zeros((len(p3), 3), dtype=np.float32)
    cols[typeids == 0] = fs.PALETTE_SRGB["cobalt"]
    cols[typeids == 1] = fs.PALETTE_SRGB["coral"]

    sc = fs.create_studio_scene(dev)
    gs = fresnel.geometry.Sphere(sc, N=len(p3), radius=0.47)
    gs.position[:] = p3
    gs.material = fs.sphere_material(roughness=0.68, specular=0.36)
    gs.outline_width = 0.042
    gs.color[:] = fresnel.color.linear(cols)
    fs.add_periodic_box(sc, (Lx, Ly, 0.0), radius_frac=0.0028)
    fs.set_camera_top_2d(sc, Lx, Ly, margin=1.06)
    return fs.pathtrace_rgb(sc, w, h, samples=samples, light_samples=light_samples)


def render_t11(dev, p2_root: Path, out_dir: Path, samples: int) -> None:
    t11_out = p2_root / "p2-t11/tutorials/T11_active_matter_twot/out"
    with gsd.hoomd.open(t11_out / "aoup_mips.gsd", "r") as f1, \
         gsd.hoomd.open(t11_out / "twot_stage2.gsd", "r") as f2:
        s1, s2 = f1[-1], f2[-1]
    img1 = render_t11_aoup_frame(dev, s1.particles.position, s1.configuration.box[:3], samples=samples)
    img2 = render_t11_twot_frame(dev, s2.particles.position, np.asarray(s2.particles.typeid),
                                 s2.configuration.box[:3], samples=samples)

    fs.compose_snapshot_card(
        [
            (img1, "AOUP Motility-Induced Phase Separation (τ = 200, BC = 0.72)"),
            (img2, "Weber, Weber & Frey (2016) Two-T Demixing (TH / TC = 20)"),
        ],
        title="ParticleDynamics  ·  Tutorial T11",
        subtitle="Active Matter (Fodor et al. 2016) & Two-Temperature Binary Mixtures (Weber, Weber & Frey 2016)",
        badges=[
            ("Dense MIPS cluster (φ ≈ 0.88)", "#0f2942"),
            ("Dilute active gas", "#a1dab4"),
            ("Cold species TC (hexatic domains)", "#1976d2"),
            ("Hot species TH (dilute fluid)", "#e04738"),
        ],
        footer="AOUP irreversibility surges 5×10⁵× into MIPS  ·  Two-T cold hexatic excess 91σ, BathExchange EPR parity 0.00e+00",
        output_path=out_dir / "t11_snapshot.png",
        width=1600,
        height=900,
    )


def render_t12_frame(dev, pos, groups, L, *, chain_len=100, highlight_chains=(3, 27), az=40.0, el=27.0, w=960, h=820, samples=32, light_samples=4):
    """Signature Kremer-Grest rough-blue entangled melt with 2 bright gold/coral reptating tracer chains."""
    sc = fs.create_studio_scene(dev)
    pos = fs.wrap_positions(pos, L)
    N = len(pos)
    chain_id = np.arange(N) // chain_len

    cols = fs.KG_CHAIN_PALETTE[chain_id % len(fs.KG_CHAIN_PALETTE)].copy()
    radii = np.full(N, 0.42, dtype=np.float32)
    b_rad = np.full(len(groups), 0.13, dtype=np.float32)
    # Soften background chains slightly so the 2 reptating tracer chains pop!
    cols = 0.72 * cols + 0.28 * fs.PALETTE_SRGB["mist"]
    tracer_palette = [fs.PALETTE_SRGB["gold"], fs.PALETTE_SRGB["crimson"]]
    for k, cid in enumerate(highlight_chains):
        m = chain_id == cid
        cols[m] = tracer_palette[k % len(tracer_palette)]
        radii[m] = 0.49
        bm = (chain_id[groups[:, 0]] == cid)
        b_rad[bm] = 0.19

    lin_cols = fresnel.color.linear(cols)
    gs = fresnel.geometry.Sphere(sc, N=N)
    gs.position[:] = pos
    gs.radius[:] = radii
    gs.material = fs.sphere_material(roughness=0.72, specular=0.34)
    gs.outline_width = 0.020
    gs.color[:] = lin_cols

    gb = fresnel.geometry.Cylinder(sc, N=len(groups))
    gb.points[:] = fs.minimum_image_bond_points(pos, groups, L)
    gb.radius[:] = b_rad
    gb.material = fs.bond_material(roughness=0.64, specular=0.28)
    gb.outline_width = 0.013
    gb.color[:] = np.stack((lin_cols[groups[:, 0]], lin_cols[groups[:, 1]]), axis=1)

    fs.add_periodic_box(sc, L, radius_frac=0.0024)
    fs.set_camera_iso(sc, L, azimuth_deg=az, elevation_deg=el, height_scale=1.56)
    return fs.pathtrace_rgb(sc, w, h, samples=samples, light_samples=light_samples)


def render_t12(dev, p2_root: Path, out_dir: Path, samples: int) -> None:
    gsd_path = p2_root / "p2-t12/tutorials/T12_kremer_grest_polymers/out/ent_N100_stage2.gsd"
    with gsd.hoomd.open(gsd_path, "r") as f:
        s = f[-1]
    L = np.asarray(s.configuration.box[:3], dtype=np.float32)
    groups = np.asarray(s.bonds.group, dtype=np.int64)
    img = render_t12_frame(dev, s.particles.position, groups, L, samples=samples, w=1040, h=820)

    fs.compose_snapshot_card(
        [(img, "Entangled Kremer–Grest Melt (70 Chains × 100 Beads = 7,000 Beads · 2 Reptating Tracer Chains)")],
        title="ParticleDynamics  ·  Tutorial T12",
        subtitle="Entangled Polymer Melts (Kremer & Grest 1990)  ·  Rouse-to-Reptation Crossover & GSD Restarts",
        badges=[
            ("Entangled melt matrix (N = 100)", "#297ae8"),
            ("Reptating tracer chain A", "#f5b82e"),
            ("Reptating tracer chain B", "#c62828"),
        ],
        footer="C_∞ = 1.81 ± 0.04, Ree²/Rg² = 6.03 ± 0.06  ·  Rouse → reptation crossover τ_e = 3,230 τ  ·  Bitwise 0.0 GSD restart",
        output_path=out_dir / "t12_snapshot.png",
        width=1380,
        height=900,
    )


def _alad_bonds():
    """Exact 21 covalent bonds of the 22-atom Ace-Ala-Nme peptide (0-based indices)."""
    # Ace: CH3(0)-H(1,2,3), C(4)=O(5); Ala: N(6)-H(7), CA(8)-HA(9), CB(10)-HB(11,12,13), C(14)=O(15); Nme: N(16)-H(17), CH3(18)-H(19,20,21)
    # Infer dynamically by distance < 0.175 nm on unwrapped peptide so ordering is always 100% exact!
    return None


def unwrap_molecule(pos: np.ndarray, L: np.ndarray, root: int = 0) -> np.ndarray:
    """Unwrap a compact solute molecule cleanly around its center of geometry."""
    p = pos.copy()
    ref = p[root].copy()
    d = p - ref
    for a in range(3):
        d[:, a] -= L[a] * np.floor(d[:, a] / L[a] + 0.5)
    p = ref + d
    p -= np.mean(p, axis=0, keepdims=True)
    return p


def infer_covalent_bonds(pos_local: np.ndarray, max_dist: float = 0.168) -> np.ndarray:
    n = len(pos_local)
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(pos_local[i] - pos_local[j]))
            if 0.06 < d < max_dist:
                pairs.append((i, j))
    return np.asarray(pairs, dtype=np.int64) if pairs else np.zeros((0, 2), dtype=np.int64)


def cpk_style(atom_type: str):
    t = atom_type.upper()
    if t.startswith("O"):
        return fs.PALETTE_SRGB["crimson"], 0.064
    if t.startswith("N"):
        return fs.PALETTE_SRGB["cobalt"], 0.066
    if t.startswith("H"):
        return fs.PALETTE_SRGB["pearl"], 0.042
    return fs.PALETTE_SRGB["charcoal"], 0.072


def render_t13_frame(dev, pos, typeids, types, L, *, az=32.0, el=20.0, w=880, h=760, samples=32, light_samples=4):
    """Close-up studio Fresnel render of Ace-Ala-Nme peptide inside a soft TIP3P hydration cage."""
    n_pep = 22
    # Center the entire box on the peptide center of geometry!
    pep_raw = pos[:n_pep].astype(np.float32)
    pep_u = unwrap_molecule(pep_raw, L, root=8)
    # Shift all waters relative to peptide anchor (atom 8 = CA)
    shift = pep_raw[8] - pep_u[8]
    all_rel = pos.astype(np.float32) - shift
    all_rel = fs.wrap_positions(all_rel, L)
    # Re-insert exact unwrapped peptide
    all_rel[:n_pep] = pep_u

    # Find nearby hydration waters within 0.62 nm of peptide center (excluding front viewing cone)
    w_pos = all_rel[n_pep:]
    w_tids = typeids[n_pep:]
    ow_tid = types.index("OW") if "OW" in types else types.index("O")
    hw_tid = types.index("HW") if "HW" in types else types.index("H")
    shell_pos = []
    shell_rad = []
    shell_col = []
    shell_bonds = []
    shell_bcols = []
    n_w = len(w_pos) // 3
    for m in range(n_w):
        oi = 3 * m
        if w_tids[oi] != ow_tid:
            continue
        op = w_pos[oi]
        r_dist = float(np.linalg.norm(op))
        if 0.25 < r_dist < 0.68 and op[1] > -0.22:  # keep front viewing window open!
            shell_pos.append(op)
            shell_rad.append(0.036)
            shell_col.append(fs.PALETTE_SRGB["sky"])
            for k in (1, 2):
                hp = w_pos[oi + k]
                dh = hp - op
                dh -= L * np.floor(dh / L + 0.5)
                hp_u = op + dh
                shell_pos.append(hp_u)
                shell_rad.append(0.024)
                shell_col.append(fs.PALETTE_SRGB["mist"])
                shell_bonds.append([op, hp_u])
                shell_bcols.append([fs.PALETTE_SRGB["sky"], fs.PALETTE_SRGB["mist"]])

    # Peptide CPK spheres + bonds
    pep_cols = []
    pep_rads = []
    for i in range(n_pep):
        c, r = cpk_style(types[typeids[i]])
        pep_cols.append(c)
        pep_rads.append(r)
    pep_bonds = infer_covalent_bonds(pep_u, max_dist=0.17)

    sc = fs.create_studio_scene(dev)
    all_p = np.vstack([pep_u, np.asarray(shell_pos, dtype=np.float32)]) if shell_pos else pep_u
    all_r = np.concatenate([np.asarray(pep_rads, dtype=np.float32), np.asarray(shell_rad, dtype=np.float32)]) if shell_pos else np.asarray(pep_rads, dtype=np.float32)
    all_c = np.vstack([np.asarray(pep_cols, dtype=np.float32), np.asarray(shell_col, dtype=np.float32)]) if shell_pos else np.asarray(pep_cols, dtype=np.float32)

    gs = fresnel.geometry.Sphere(sc, N=len(all_p))
    gs.position[:] = all_p
    gs.radius[:] = all_r
    gs.material = fs.sphere_material(roughness=0.55, specular=0.45)
    gs.outline_width = 0.0045
    gs.color[:] = fresnel.color.linear(all_c)

    # Peptide covalent bonds (highlight heavy-heavy backbone bonds slightly warmer!)
    b_pts = []
    b_rads = []
    b_cols = []
    for a, b in pep_bonds:
        b_pts.append([pep_u[a], pep_u[b]])
        is_heavy = (not types[typeids[a]].startswith("H")) and (not types[typeids[b]].startswith("H"))
        b_rads.append(0.030 if is_heavy else 0.019)
        if is_heavy:
            b_cols.append([fs.PALETTE_SRGB["amber"], fs.PALETTE_SRGB["amber"]])
        else:
            b_cols.append([pep_cols[a], pep_cols[b]])
    for seg, col2 in zip(shell_bonds, shell_bcols):
        b_pts.append(seg)
        b_rads.append(0.012)
        b_cols.append(col2)

    if b_pts:
        gb = fresnel.geometry.Cylinder(sc, N=len(b_pts))
        gb.points[:] = np.asarray(b_pts, dtype=np.float32)
        gb.radius[:] = np.asarray(b_rads, dtype=np.float32)
        gb.material = fs.bond_material(roughness=0.52, specular=0.42)
        gb.outline_width = 0.0025
        gb.color[:] = fs.linear_cyl_colors(b_cols)

    dist = 3.2
    az_r = math.radians(az)
    el_r = math.radians(el)
    sc.camera = fresnel.camera.Orthographic(
        position=(dist * math.sin(az_r) * math.cos(el_r), -dist * math.cos(az_r) * math.cos(el_r), dist * math.sin(el_r)),
        look_at=(0.0, 0.0, 0.0),
        up=(0.0, 0.0, 1.0),
        height=1.18,
    )
    return fs.pathtrace_rgb(sc, w, h, samples=samples, light_samples=light_samples)


def render_t13(dev, media_dir: Path, out_dir: Path, samples: int) -> None:
    csv_path = media_dir / "t13_live.csv"
    data = np.genfromtxt(csv_path, delimiter=",", names=True)
    psi = np.atleast_1d(data["psi_deg"])
    # Pick one clean extended beta/P_II frame (psi > 100) and one alpha_R frame (-70 < psi < 20)
    idx_beta = int(np.argmax(psi > 100.0)) if np.any(psi > 100.0) else 0
    idx_alpha = int(np.argmax((psi > -70.0) & (psi < 20.0))) if np.any((psi > -70.0) & (psi < 20.0)) else len(psi) - 1

    with gsd.hoomd.open(media_dir / "t13_alad_movie.gsd", "r") as f:
        s_b = f[min(idx_beta, len(f) - 1)]
        s_a = f[min(idx_alpha, len(f) - 1)]
    L = np.asarray(s_b.configuration.box[:3], dtype=np.float32)
    types = list(s_b.particles.types)
    tids = np.asarray(s_b.particles.typeid, dtype=np.int32)
    img1 = render_t13_frame(dev, s_b.particles.position, tids, types, L, az=25, el=18, samples=samples, w=760, h=720)
    img2 = render_t13_frame(dev, s_a.particles.position, tids, types, L, az=25, el=18, samples=samples, w=760, h=720)

    fs.compose_snapshot_card(
        [
            (img1, f"Extended β / PII Basin (φ = {data['phi_deg'][idx_beta]:.0f}°, ψ = {data['psi_deg'][idx_beta]:.0f}°)"),
            (img2, f"Right-Handed αR Helix Basin (φ = {data['phi_deg'][idx_alpha]:.0f}°, ψ = {data['psi_deg'][idx_alpha]:.0f}°)"),
        ],
        title="ParticleDynamics  ·  Tutorial T13",
        subtitle="AMBER ff99SB-ILDN Alanine Dipeptide (4 fs HMR in Explicit TIP3P Water)  ·  Live Conformational States",
        badges=[
            ("Carbon (C)", "#38404d"),
            ("Nitrogen (N)", "#1976d2"),
            ("Oxygen (O)", "#c62828"),
            ("Backbone φ/ψ torsions", "#d97706"),
            ("TIP3P hydration shell", "#5cb0f2"),
        ],
        footer="4,535 ns/day (1.71× HMR speedup)  ·  |ΔΔF| = 0.045 kcal/mol vs 2 fs  ·  Exact nm/kJ vs Å/kcal invariance (≤ 5e−15)",
        output_path=out_dir / "t13_snapshot.png",
        width=1600,
        height=880,
    )


def render_t14_bilayer_frame(dev, pos, typeids, types, groups, L, *, az=14.0, el=8.0, w=820, h=760, samples=32, light_samples=4):
    """Side-view studio render of 15,872-atom UA-DMPC lipid bilayer with hydrated SPC/E slabs."""
    sc = fs.create_studio_scene(dev)
    pos = fs.wrap_positions(pos, L)
    # Center hydrophobic tail core at z = 0 using circular mean of LP2/LP3 beads
    tail_tids = {types.index(t) for t in ("LP2", "LP3") if t in types}
    tail_mask = np.isin(typeids, list(tail_tids))
    Lz = float(L[2])
    ang = 2.0 * math.pi * pos[tail_mask, 2] / Lz
    z_com = (Lz / (2.0 * math.pi)) * math.atan2(float(np.mean(np.sin(ang))), float(np.mean(np.cos(ang))))
    pos[:, 2] -= z_com
    pos = fs.wrap_positions(pos, L)

    ow_tid = types.index("OW")
    hw_tid = types.index("HW")
    phos_tids = {types.index(t) for t in ("LP", "LOM", "LOS") if t in types}
    chol_tids = {types.index(t) for t in ("LNL", "LC3", "LC2") if t in types}
    ester_tids = {types.index(t) for t in ("LC", "LO") if t in types}

    # Build lipid atoms (ALL) + sparse soft water oxygens for clear hydration context
    keep = np.ones(len(pos), dtype=bool)
    keep[typeids == hw_tid] = False
    ow_idx = np.flatnonzero(typeids == ow_tid)
    keep[ow_idx[1::2]] = False  # keep 50% of water oxygens as delicate mist spheres

    idx_map = np.full(len(pos), -1, dtype=np.int64)
    vis_idx = np.flatnonzero(keep)
    idx_map[vis_idx] = np.arange(len(vis_idx))

    p_v = pos[vis_idx]
    t_v = typeids[vis_idx]
    cols = np.zeros((len(vis_idx), 3), dtype=np.float32)
    rads = np.zeros(len(vis_idx), dtype=np.float32)
    for k, tid in enumerate(t_v):
        if tid == ow_tid:
            cols[k] = fs.PALETTE_SRGB["sky"]
            rads[k] = 0.085
        elif tid in phos_tids:
            cols[k] = fs.PALETTE_SRGB["crimson"]
            rads[k] = 0.145
        elif tid in chol_tids:
            cols[k] = fs.PALETTE_SRGB["cobalt"]
            rads[k] = 0.138
        elif tid in ester_tids:
            cols[k] = fs.PALETTE_SRGB["teal"]
            rads[k] = 0.125
        else:
            cols[k] = fs.PALETTE_SRGB["gold"]
            rads[k] = 0.122

    gs = fresnel.geometry.Sphere(sc, N=len(p_v))
    gs.position[:] = p_v
    gs.radius[:] = rads
    gs.material = fs.sphere_material(roughness=0.68, specular=0.36)
    gs.outline_width = 0.011
    gs.color[:] = fresnel.color.linear(cols)

    # All lipid covalent bonds (groups indices map directly to full atom indices!)
    if len(groups) > 0:
        valid_b = (idx_map[groups[:, 0]] >= 0) & (idx_map[groups[:, 1]] >= 0)
        g_use = groups[valid_b]
        if len(g_use) > 0:
            gb = fresnel.geometry.Cylinder(sc, N=len(g_use))
            gb.points[:] = fs.minimum_image_bond_points(pos, g_use, L)
            gb.radius[:] = 0.052
            gb.material = fs.bond_material()
            gb.outline_width = 0.006
            c0 = cols[idx_map[g_use[:, 0]]]
            c1 = cols[idx_map[g_use[:, 1]]]
            gb.color[:] = fs.linear_cyl_colors(np.stack((c0, c1), axis=1))

    fs.add_periodic_box(sc, L, radius_frac=0.0028)
    fs.set_camera_front(sc, L, azimuth_deg=az, elevation_deg=el, height_scale=1.18)
    return fs.pathtrace_rgb(sc, w, h, samples=samples, light_samples=light_samples)


def render_t14_helix_frame(dev, pos, typeids, types, L, *, az=28.0, el=16.0, w=820, h=760, samples=32, light_samples=4):
    """Centered studio render of folded all-atom AMBER Ace-Ala12-Nme alpha-helix in TIP3P water."""
    ow_tid = types.index("OW")
    hw_tid = types.index("HW")
    prot_mask = (typeids != ow_tid) & (typeids != hw_tid)
    prot_idx = np.flatnonzero(prot_mask)
    n_prot = len(prot_idx)

    # Unwrap protein sequentially from N-terminus to C-terminus!
    prot_u = pos[prot_idx].astype(np.float32).copy()
    for i in range(1, n_prot):
        d = prot_u[i] - prot_u[i - 1]
        d -= L * np.floor(d / L + 0.5)
        prot_u[i] = prot_u[i - 1] + d
    com_p = np.mean(prot_u, axis=0)
    prot_u -= com_p

    # Align principal helix axis vertically (along Z) for breathtaking vertical portrait!
    cov = np.cov(prot_u.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis_z = eigvecs[:, 2]
    # Keep consistent sign (N-term at bottom, C-term at top)
    if float(np.dot(prot_u[-1] - prot_u[0], axis_z)) < 0:
        axis_z = -axis_z
    axis_x = eigvecs[:, 0]
    axis_y = np.cross(axis_z, axis_x)
    R = np.column_stack([axis_x, axis_y, axis_z]).astype(np.float32)
    prot_rot = prot_u @ R

    # Water shell around helix
    w_idx = np.flatnonzero(typeids == ow_tid)
    w_rel = pos[w_idx].astype(np.float32) - (pos[prot_idx[n_prot // 2]] - prot_u[n_prot // 2] + com_p)
    w_rel = fs.wrap_positions(w_rel, L) @ R
    # Keep a subtle halo behind/around the helix (open front window!)
    r_w = np.hypot(w_rel[:, 0], w_rel[:, 1])
    w_keep = (r_w > 0.42) & (r_w < 0.95) & (np.abs(w_rel[:, 2]) < 1.15) & (w_rel[:, 1] > -0.25)
    w_shell = w_rel[w_keep]

    p_cols = []
    p_rads = []
    for idx in prot_idx:
        c, r = cpk_style(types[typeids[idx]])
        p_cols.append(c)
        p_rads.append(r * 1.05)

    all_p = np.vstack([prot_rot, w_shell]) if len(w_shell) > 0 else prot_rot
    all_r = np.concatenate([np.asarray(p_rads, dtype=np.float32), np.full(len(w_shell), 0.042, dtype=np.float32)]) if len(w_shell) > 0 else np.asarray(p_rads, dtype=np.float32)
    all_c = np.vstack([np.asarray(p_cols, dtype=np.float32), np.broadcast_to(fs.PALETTE_SRGB["mist"], (len(w_shell), 3))]) if len(w_shell) > 0 else np.asarray(p_cols, dtype=np.float32)

    sc = fs.create_studio_scene(dev)
    gs = fresnel.geometry.Sphere(sc, N=len(all_p))
    gs.position[:] = all_p
    gs.radius[:] = all_r
    gs.material = fs.sphere_material(roughness=0.58, specular=0.44)
    gs.outline_width = 0.005
    gs.color[:] = fresnel.color.linear(all_c)

    # Covalent bonds + glowing teal native (i->i+4) backbone O...N H-bond cylinders!
    cov_b = infer_covalent_bonds(prot_rot, max_dist=0.168)
    b_pts = []
    b_rads = []
    b_cols = []
    for a, b in cov_b:
        ta, tb = types[typeids[prot_idx[a]]], types[typeids[prot_idx[b]]]
        b_pts.append([prot_rot[a], prot_rot[b]])
        heavy = (not ta.startswith("H")) and (not tb.startswith("H"))
        b_rads.append(0.032 if heavy else 0.018)
        b_cols.append([fs.PALETTE_SRGB["amber"], fs.PALETTE_SRGB["amber"]] if heavy else [p_cols[a], p_cols[b]])

    # Backbone O...N hydrogen bonds (distance 0.25 - 0.34 nm, sequence separation >= 15 atoms)
    o_local = [i for i in range(n_prot) if types[typeids[prot_idx[i]]] == "O"]
    n_local = [i for i in range(n_prot) if types[typeids[prot_idx[i]]] == "N"]
    for oi in o_local:
        for ni in n_local:
            if ni - oi > 12:
                d = float(np.linalg.norm(prot_rot[ni] - prot_rot[oi]))
                if 0.24 < d < 0.345:
                    b_pts.append([prot_rot[oi], prot_rot[ni]])
                    b_rads.append(0.017)
                    b_cols.append([fs.PALETTE_SRGB["teal"], fs.PALETTE_SRGB["teal"]])

    if b_pts:
        gb = fresnel.geometry.Cylinder(sc, N=len(b_pts))
        gb.points[:] = np.asarray(b_pts, dtype=np.float32)
        gb.radius[:] = np.asarray(b_rads, dtype=np.float32)
        gb.material = fs.bond_material()
        gb.outline_width = 0.003
        gb.color[:] = fs.linear_cyl_colors(b_cols)

    dist = 5.5
    az_r = math.radians(az)
    el_r = math.radians(el)
    sc.camera = fresnel.camera.Orthographic(
        position=(dist * math.sin(az_r) * math.cos(el_r), -dist * math.cos(az_r) * math.cos(el_r), dist * math.sin(el_r)),
        look_at=(0.0, 0.0, 0.0),
        up=(0.0, 0.0, 1.0),
        height=2.65,
    )
    return fs.pathtrace_rgb(sc, w, h, samples=samples, light_samples=light_samples)


def render_t14(dev, media_dir: Path, p2_root: Path, out_dir: Path, samples: int) -> None:
    b_path = media_dir / "t14_bilayer_movie.gsd"
    if not b_path.exists():
        b_path = p2_root / "p2-t14/tutorials/T14_bilayer_protein_npt/out/bilayer_ljpme_ckpt.gsd"
    h_path = media_dir / "t14_helix_movie.gsd"
    if not h_path.exists():
        h_path = p2_root / "p2-t14/tutorials/T14_bilayer_protein_npt/out/helix_4fs_hmr_ckpt.gsd"

    with gsd.hoomd.open(b_path, "r") as fb, gsd.hoomd.open(h_path, "r") as fh:
        sb, sh = fb[-1], fh[-1]

    img1 = render_t14_bilayer_frame(
        dev, sb.particles.position, np.asarray(sb.particles.typeid), list(sb.particles.types),
        np.asarray(sb.bonds.group, dtype=np.int64), np.asarray(sb.configuration.box[:3], dtype=np.float32),
        samples=samples, w=780, h=740,
    )
    img2 = render_t14_helix_frame(
        dev, sh.particles.position, np.asarray(sh.particles.typeid), list(sh.particles.types),
        np.asarray(sh.configuration.box[:3], dtype=np.float32),
        samples=samples, w=780, h=740,
    )

    fs.compose_snapshot_card(
        [
            (img1, "Hydrated UA-DMPC Bilayer (15,872 Atoms · Semiisotropic LJPME NPT)"),
            (img2, "Folded α-Helix Ace–Ala₁₂–Nme (3,957 Atoms · 4 fs HMR, 2,992 ns/day)"),
        ],
        title="ParticleDynamics  ·  Tutorial T14",
        subtitle="Anisotropic Lipid Bilayer (Wennberg 2013) & Solvated Protein Stability (Hopkins 2015)  ·  GSD Restarts",
        badges=[
            ("Acyl tails (CH₂/CH₃)", "#f5b82e"),
            ("Phosphate / Carbonyl O", "#c62828"),
            ("Choline / Backbone N", "#1976d2"),
            ("Native α-helix H-bonds", "#00897b"),
            ("Hydration water", "#5cb0f2"),
        ],
        footer="Bilayer LJPME removes +10.4% (25σ) truncated A_L expansion  ·  Helix RMSD = 0.044 nm, dXH = 2.4e−7 nm",
        output_path=out_dir / "t14_snapshot.png",
        width=1600,
        height=900,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Render studio Fresnel snapshots (T01–T14).")
    ap.add_argument("--media-dir", type=Path, required=True)
    ap.add_argument("--p2-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--targets", nargs="+", default=["all"])
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    all_ids = [f"T{i:02d}" for i in range(1, 15)]
    targets = all_ids if "all" in args.targets else [t.upper() for t in args.targets]
    dev = fs.make_device(mode="cpu", threads=args.threads)

    dispatch = {
        "T01": lambda: render_t01(dev, args.media_dir, args.out_dir, args.samples),
        "T02": lambda: render_t02(dev, args.media_dir, args.out_dir, args.samples),
        "T03": lambda: render_t03(dev, args.media_dir, args.out_dir, args.samples),
        "T04": lambda: render_t04(dev, args.media_dir, args.out_dir, args.samples),
        "T05": lambda: render_t05(dev, args.media_dir, args.p2_root, args.out_dir, args.samples),
        "T06": lambda: render_t06(dev, args.media_dir, args.out_dir, args.samples),
        "T07": lambda: render_t07(dev, args.p2_root, args.out_dir, args.samples),
        "T08": lambda: render_t08(dev, args.media_dir, args.out_dir, args.samples),
        "T09": lambda: render_t09(dev, args.media_dir, args.out_dir, args.samples),
        "T10": lambda: render_t10(dev, args.p2_root, args.out_dir, args.samples),
        "T11": lambda: render_t11(dev, args.p2_root, args.out_dir, args.samples),
        "T12": lambda: render_t12(dev, args.p2_root, args.out_dir, args.samples),
        "T13": lambda: render_t13(dev, args.media_dir, args.out_dir, args.samples),
        "T14": lambda: render_t14(dev, args.media_dir, args.p2_root, args.out_dir, args.samples),
    }

    for tid in targets:
        print(f"[SNAPSHOT] Rendering {tid} (samples={args.samples}, threads={args.threads})...", flush=True)
        dispatch[tid]()
        print(f"  -> {args.out_dir / (tid.lower() + '_snapshot.png')}", flush=True)


if __name__ == "__main__":
    main()
