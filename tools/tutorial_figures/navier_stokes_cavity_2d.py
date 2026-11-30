"""Figures of the lid-driven cavity tutorial: the speed |u| with streamlines, from rest to steady state.

The speed is that of the computed velocity at the mesh vertices, drawn with Gouraud shading; the streamlines
are traced through the same velocity, linearly interpolated onto a regular grid, from the same start points in
every frame, so they move continuously.

    python navier_stokes_cavity_2d.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from PIL import Image
from scipy.spatial import cKDTree

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
V, cells, vel, t = data["vertices"], data["cells"], data["velocity"], data["t"]
vel = vel[:, cKDTree(data["points"]).query(V)[1]]  # the P2 velocity at the vertices
tri = mtri.Triangulation(V[:, 0], V[:, 1], cells)
speed = np.linalg.norm(vel, axis=-1)
VMAX = 0.6  # the lid peaks at 1: its thin layer saturates
g = np.linspace(0, 1, 120)
GX, GY = np.meshgrid(g, g)
SEEDS = np.array([(x, y) for x in np.linspace(0.08, 0.92, 7) for y in np.linspace(0.08, 0.92, 7)])


def draw(ax, k, *, bar=True, scale=0.2):
    fs.field(ax, tri, speed[k], vmin=0.0, vmax=VMAX, cmap="viridis", bar=bar, scale=scale)
    if speed[k].max() > 1e-3:
        u = np.ma.filled(mtri.LinearTriInterpolator(tri, vel[k, :, 0])(GX, GY), 0.0)
        v = np.ma.filled(mtri.LinearTriInterpolator(tri, vel[k, :, 1])(GX, GY), 0.0)
        ax.streamplot(
            g,
            g,
            u,
            v,
            color="white",
            linewidth=0.5,
            density=1.5,
            arrowstyle="-",
            start_points=SEEDS,
            broken_streamlines=True,
            maxlength=2.0,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)


k = len(t) - 1
fig, ax = fs.card_axes()
draw(ax, k, bar=False, scale=False)
ax.set_ylim(1 - 9 / 16, 1)  # the lid and the vortex: a 16:9 crop of the top
ax.set_aspect("auto")
fs.save_card(fig, out / "navier_stokes_cavity_2d_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=105)
    fig, ax = plt.subplots(figsize=(3.9, 3.5))
    for k in range(len(t)):
        ax.clear()
        for a in fig.axes[1:]:
            a.remove()
        draw(ax, k)
        fs.label(ax, f"speed $|u|$,  t = {t[k]:.1f}")
        gif.add(fig)
    # a palette from every 4th frame, so the viridis ramp does not band
    ramp = np.tile(
        (plt.get_cmap("viridis")(np.linspace(0, 1, gif.frames[0].shape[1]))[:, :3] * 255).astype(np.uint8), (150, 1, 1)
    )
    sample = np.concatenate(gif.frames[::4] + [ramp])  # the colour ramp too, so the bar does not band
    pal = Image.fromarray(sample).quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in gif.frames]
    ms = int(round(1000 / gif.fps))
    q[0].save(
        out / "navier_stokes_cavity_2d.gif",
        save_all=True,
        append_images=q[1:],
        optimize=True,
        loop=0,
        duration=[ms] * (len(q) - 1) + [1500],
        disposal=1,
    )
