"""Figure of the mixed-boundary-conditions tutorial: the field u and the heat flux q = -grad u.

The flux is derived from the computed nodal field (the gradient of the P1 field itself, constant on each
triangle); the streamlines are traced through it from fixed seeds.

    python mixed_bc_fdm.py DATA.npz OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
p, u = data["points"], data["u"]
tri = mtri.Triangulation(p[:, 0], p[:, 1], data["triangles"])
g = np.linspace(0, 1, 201)
GX, GY = np.meshgrid(g, g)
gx, gy = mtri.LinearTriInterpolator(tri, u).gradient(GX, GY)  # the P1 field's own gradient, per cell
qx, qy = -np.ma.filled(gx, 0.0), -np.ma.filled(gy, 0.0)
speed = np.hypot(qx, qy)
SEEDS = np.array([(x, 0.985) for x in np.linspace(0.04, 0.96, 12)])  # from the hot edge, downhill


def draw(ax, *, bar=True, scale=0.2):
    fs.field(ax, tri, u, cmap="viridis", bar=bar, scale=scale)
    ax.streamplot(
        g,
        g,
        qx,
        qy,
        color=fs.INK,
        linewidth=0.7,
        arrowsize=0.6,
        start_points=SEEDS,
        maxlength=3.0,
        integration_direction="forward",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)


fig, ax = plt.subplots(figsize=(3.6, 3.0))
draw(ax)
fs.label(ax, r"$u$ and flux $-\nabla u$")
fs.save(fig, out / "mixed_bc_fdm.png")

fig, ax = fs.card_axes()
draw(ax, bar=False, scale=False)
ax.set_ylim(0.5 - 9 / 32, 0.5 + 9 / 32)
ax.set_aspect("auto")
fs.save_card(fig, out / "mixed_bc_fdm_card.png")
