"""Figure of the DFG 2D-1 tutorial: the pressure p (P1, as computed) with streamlines of the computed velocity.

The streamlines are traced through the P2 velocity at the mesh vertices, linearly interpolated onto a regular
grid, from fixed start points on the inlet and in the wake; their width is constant.

    python navier_stokes_cylinder_dfg.py DATA.npz OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from matplotlib.patches import Circle
from scipy.spatial import cKDTree

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
L, H, CX, CY, RR = data["geometry"]
P, cells, p = data["points"], data["cells"], data["pressure"]
assert np.allclose(P, data["vertices"])  # the pressure nodes are the mesh vertices
vel = data["velocity"][cKDTree(data["vel_points"]).query(P)[1]]
tri = mtri.Triangulation(P[:, 0], P[:, 1], cells)
XMAX = 1.2
gx, gy = np.linspace(0, XMAX, 600), np.linspace(0, H, 205)
GX, GY = np.meshgrid(gx, gy)
u = mtri.LinearTriInterpolator(tri, vel[:, 0])(GX, GY)
v = mtri.LinearTriInterpolator(tri, vel[:, 1])(GX, GY)
inlet = [(0.01, y) for y in np.linspace(0.015, H - 0.015, 13)]
wake = [(CX + RR + 0.01 + 0.015 * i, CY + dy) for i in range(5) for dy in (-0.025, -0.012, 0.012, 0.025)]
SEEDS = np.array(inlet + wake)
vmax = fs.nice(np.abs(p).max())


def draw(ax, *, bar=True, scale=0.1):
    fs.field(ax, tri, p, vmin=-vmax, vmax=vmax, cmap="PuOr", bar=bar, scale=scale)
    ax.streamplot(gx, gy, u, v, color=fs.INK, linewidth=0.45, arrowsize=0.5, start_points=SEEDS, maxlength=4.0)
    ax.add_patch(Circle((CX, CY), RR, facecolor="white", edgecolor=fs.INK, lw=0.6, zorder=3))
    ax.set_xlim(0, XMAX)
    ax.set_ylim(0, H)


fig, ax = plt.subplots(figsize=(5.0, 1.85))
draw(ax)
fs.label(ax, "pressure $p$")
fs.save(fig, out / "navier_stokes_cylinder_dfg.png")

fig, ax = fs.card_axes()
draw(ax, bar=False, scale=False)
ax.set_xlim(0.0, H * 16 / 9)  # the cylinder and its wake, edge to edge
ax.set_aspect("auto")
fs.save_card(fig, out / "navier_stokes_cylinder_dfg_card.png")
