"""Figures of the forward-facing-step tutorial: a numerical schlieren of the density as the shocks form.

The schlieren is derived from the computed cell densities: the cell values are interpolated linearly on the
Delaunay triangles of the cell centres onto a regular grid (the half cell next to a wall takes the nearest
cell's value), the gradient is taken on that grid, and the picture shows 1 - exp(-|grad rho| / g0), so a
strong density gradient is dark and a uniform state is white. g0 is one number for every frame.

    python forward_facing_step_fvm.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from scipy.interpolate import NearestNDInterpolator

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
cells, t, rho, h = data["cells"], data["t"], data["rho"], float(data["h"])
LX, LY, X0, STEP = 3.0, 1.0, 0.6, 0.2
CMAP = "BuPu"

nx = int(round(LX / (h / 3)))
ny = int(round(LY / (h / 3)))
gx = (np.arange(nx) + 0.5) * LX / nx
gy = (np.arange(ny) + 0.5) * LY / ny
GX, GY = np.meshgrid(gx, gy)
solid = (GX > X0) & (GY < STEP)

tri = mtri.Triangulation(cells[:, 0], cells[:, 1])
cx, cy = cells[tri.triangles, 0].mean(1), cells[tri.triangles, 1].mean(1)
edge = np.max(np.hypot(*(cells[tri.triangles] - cells[tri.triangles[:, [1, 2, 0]]]).transpose(2, 0, 1)), axis=1)
tri.set_mask((cx > X0 - 0.5 * h) & (cy < STEP + 0.5 * h) | (edge > 3 * h))  # the step and the gaps beside it
finder = tri.get_trifinder()
nearest = NearestNDInterpolator(cells, np.arange(len(cells)))
hole = np.asarray(finder(GX, GY)) < 0
near = nearest(GX[hole], GY[hole]).astype(int)


def grid(k):
    z = mtri.LinearTriInterpolator(tri, rho[k].astype(float))(GX, GY)
    z = np.ma.filled(z, 0.0)
    z[hole] = rho[k][near]
    return z


def grad(k):
    gy_, gx_ = np.gradient(grid(k), LY / ny, LX / nx)
    return np.hypot(gx_, gy_)


G0 = np.percentile(grad(len(t) - 1)[~solid], 99.5) / 4.0


def schlieren(k):
    return np.ma.array(1.0 - np.exp(-grad(k) / G0), mask=solid)


SIZE = (6.4, 2.35)


def draw(ax, k, **kw):
    im = fs.grid_field(ax, schlieren(k), (0, LX, 0, LY), vmin=0.0, vmax=1.0, cmap=CMAP, bar=False, scale=False, **kw)
    ax.fill([X0, LX, LX, X0], [0, 0, STEP, STEP], color="white", zorder=3)
    ax.plot([X0, X0, LX], [0, STEP, STEP], color=fs.INK, lw=0.8, zorder=4)
    return im


def frame(k):
    fig, ax = plt.subplots(figsize=SIZE)
    draw(ax, k)
    fs.label(ax, f"$t = {t[k]:.2f}$")
    return fig, ax


fig, ax = frame(len(t) - 1)
fs.save(fig, out / "forward_facing_step_fvm.png", dpi=170)

# card: the field edge to edge, 16:9, the part of the tunnel with the shocks
fig, ax = fs.card_axes()
s = schlieren(len(t) - 1)
ax.imshow(s, extent=(0, LX, 0, LY), origin="lower", cmap=CMAP, vmin=0, vmax=1, interpolation="bilinear")
ax.fill([X0, LX, LX, X0], [0, 0, STEP, STEP], color="white", zorder=3)
ax.plot([X0, X0, LX], [0, STEP, STEP], color=fs.INK, lw=1.6, zorder=4)
ax.set_xlim(0.0, 0.0 + 1.78 * 1.0 * 1.0)
ax.set_ylim(0, 1.0)
ax.set_aspect("auto")
fs.save_card(fig, out / "forward_facing_step_fvm_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=90)
    fig, ax = frame(0)
    for k in range(0, len(t), 2):
        plt.close(fig)
        fig, ax = frame(k)
        gif.add(fig)
    gif.save(out / "forward_facing_step_fvm.gif", hold_last=1.5, colors=255)
