"""Figures of the Rayleigh-Benard tutorial: the temperature, with the velocity as streamlines.

The streamlines are traced through the computed velocity, linearly interpolated from its vertex values
onto a regular grid; the temperature is the computed P1 field.

    python rayleigh_benard_2d.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pT, pv, tris, T, vel, t = (data[k] for k in ("points_T", "points_v", "triangles", "T", "velocity", "t"))
Lx, Ly, Ra, Pr = data["box"]
tri = mtri.Triangulation(pT[:, 0], pT[:, 1], tris)
# the P2 velocity at the mesh vertices (the P1 nodes) for the interpolation onto a grid
idx = np.array([np.argmin(np.sum((pv - p) ** 2, axis=1)) for p in pT])
gx, gy = np.linspace(0, Lx, 160), np.linspace(0, Ly, 80)
GX, GY = np.meshgrid(gx, gy)
# the same seeds in every frame, so the lines move continuously from one frame to the next
SEEDS = np.array([(x, y) for x in np.linspace(0.08, Lx - 0.08, 14) for y in np.linspace(0.1, Ly - 0.1, 5)])


def velocity_grid(k):
    u = mtri.LinearTriInterpolator(tri, vel[k, idx, 0])(GX, GY)
    v = mtri.LinearTriInterpolator(tri, vel[k, idx, 1])(GX, GY)
    return np.ma.filled(u, 0.0), np.ma.filled(v, 0.0)


def draw(ax, k, *, bar=True, scale=0.5):
    fs.field(ax, tri, T[k], vmin=0.0, vmax=1.0, cmap="inferno", bar=bar, scale=scale)
    u, v = velocity_grid(k)
    speed = np.hypot(u, v)
    if speed.max() > 1e-6:
        ax.streamplot(
            gx,
            gy,
            u,
            v,
            color="white",
            linewidth=0.35 + 0.9 * speed / speed.max(),
            density=3.0,
            arrowsize=0.5,
            start_points=SEEDS,
            broken_streamlines=True,
            maxlength=1.2,
        )
    ax.set_xlim(0, Lx)
    ax.set_ylim(0, Ly)


k = len(t) - 1
fig, ax = plt.subplots(figsize=(5.2, 2.75))
draw(ax, k)
fs.label(ax, f"temperature $T$,  t = {t[k]:.2f}")
fs.save(fig, out / "rayleigh_benard_2d.png")

fig, ax = fs.card_axes()
draw(ax, k, bar=False, scale=False)
ax.set_xlim(Lx / 2 - Ly * 8 / 9, Lx / 2 + Ly * 8 / 9)  # full height, a 16:9 crop of the width
ax.set_aspect("auto")
fs.save_card(fig, out / "rayleigh_benard_2d_card.png")

if make_gif:
    gif = fs.Gif(fps=24, dpi=120)
    fig, ax = plt.subplots(figsize=(5.2, 2.75))
    for k in range(len(t)):
        ax.clear()
        for a in fig.axes[1:]:
            a.remove()
        draw(ax, k)
        fs.label(ax, f"t = {t[k]:.2f}")
        gif.add(fig)
    gif.save(out / "rayleigh_benard_2d.gif", hold_last=1.5, colors=255)
