"""Figures of the diffusivity-recovery tutorial: the true k(x) next to the recovered nodal field, over the
Adam iterations (every 5th). One colour scale for both panels.

    python inverse_diffusivity_field.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pts, cells, true, path = data["points"], data["triangles"], data["true"], data["path"]
tri = mtri.Triangulation(pts[:, 0], pts[:, 1], cells)
EVERY = 5  # iterations between saved states
LOOK = dict(cmap="cividis", vmin=1.0, vmax=1.8, scale=0.5)
size = fs.field_size(2, 1.0)


def panels(axes, k):
    for ax in axes:
        ax.clear()
    fs.field(axes[0], tri, true, bar=False, **LOOK)
    fs.label(axes[0], "true  $k$")
    fs.field(axes[1], tri, path[k], **LOOK)
    fs.label(axes[1], f"recovered  $k$,  iteration {k * EVERY}")


fig, axes = plt.subplots(1, 2, figsize=size)
panels(axes, len(path) - 1)
fs.save(fig, out / "inverse_diffusivity_field.png")

fig, ax = fs.card_axes()
fs.field(ax, tri, path[-1], bar=False, **{**LOOK, "scale": False})
ax.set_ylim(0.5 - 9 / 32, 0.5 + 9 / 32)
ax.set_aspect("auto")
fs.save_card(fig, out / "inverse_diffusivity_field_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    fig, axes = plt.subplots(1, 2, figsize=size)
    for k in range(len(path)):
        panels(axes, k)
        for a in fig.axes[2:]:
            a.remove()
        gif.add(fig)
    gif.save(out / "inverse_diffusivity_field.gif", hold_last=1.5, colors=255)
