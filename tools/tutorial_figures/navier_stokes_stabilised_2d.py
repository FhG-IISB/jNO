"""Figure of the stabilised Kovasznay tutorial: the speed |u| (P1, as computed) with streamlines.

The streamlines are traced through the computed velocity, linearly interpolated onto a regular grid, from
fixed start points; their width is constant.

    python navier_stokes_stabilised_2d.py DATA.npz OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
P, cells, uv = data["points"], data["cells"], data["velocity"]
x0, y0, x1, y1, Re = data["box"]
tri = mtri.Triangulation(P[:, 0], P[:, 1], cells)
speed = np.linalg.norm(uv, axis=1)
gx, gy = np.linspace(x0, x1, 220), np.linspace(y0, y1, 300)
GX, GY = np.meshgrid(gx, gy)
u = np.ma.filled(mtri.LinearTriInterpolator(tri, uv[:, 0])(GX, GY), 0.0)
v = np.ma.filled(mtri.LinearTriInterpolator(tri, uv[:, 1])(GX, GY), 0.0)
SEEDS = np.array([(x, y) for x in np.linspace(x0 + 0.05, x1 - 0.05, 8) for y in np.linspace(y0 + 0.07, y1 - 0.07, 14)])


def draw(ax, *, bar=True, scale=0.5):
    fs.field(ax, tri, speed, cmap="cividis", bar=bar, scale=scale)
    ax.streamplot(gx, gy, u, v, color="white", linewidth=0.5, arrowsize=0.6, start_points=SEEDS, maxlength=3.0)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)


fig, ax = plt.subplots(figsize=(3.9, 4.6))
draw(ax)
fs.label(ax, "speed $|u|$")
fs.save(fig, out / "navier_stokes_stabilised_2d.png")

fig, ax = fs.card_axes()
draw(ax, bar=False, scale=False)
h, yc = (x1 - x0) * 9 / 16, 0.15  # a 16:9 crop, centred on a pair of eddies and a jet
ax.set_ylim(yc - h / 2, yc + h / 2)
ax.set_aspect("auto")
fs.save_card(fig, out / "navier_stokes_stabilised_2d_card.png")
