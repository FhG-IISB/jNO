"""Figures of the diffusivity-recovery tutorial: the hidden k(x) ("jNO") above the recovered nodal field,
over the Adam iterations. One colour scale for both panels.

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
EVERY = 10  # Adam steps between saved states
LOOK = dict(cmap="cividis", vmin=1.0, vmax=2.5)
SIZE = (5.0, 5.0)


def panels(fig, k):
    fig.clf()
    top, bottom = fig.add_axes([0.06, 0.53, 0.8, 0.4]), fig.add_axes([0.06, 0.07, 0.8, 0.4])  # same size
    fs.field(top, tri, true, bar=False, scale=False, **LOOK)
    fs.label(top, "hidden  $k$")
    fs.field(bottom, tri, path[k], scale=0.5, **LOOK)
    fs.label(bottom, f"recovered  $k$,  step {k * EVERY}")


fig = plt.figure(figsize=SIZE, layout=None)
panels(fig, len(path) - 1)
fs.save(fig, out / "inverse_diffusivity_field.png")

fig, ax = fs.card_axes()
fs.field(ax, tri, path[-1], bar=False, scale=False, **LOOK)
ax.set_xlim(1.0 - 8 / 9, 1.0 + 8 / 9)  # full height, a 16:9 crop of the width
ax.set_aspect("auto")
fs.save_card(fig, out / "inverse_diffusivity_field_card.png")

if make_gif:  # the early steps change most, so they are all kept; later ones are thinned
    keep = sorted(set(np.round(np.geomspace(1, len(path), 90)).astype(int) - 1) | {0})
    gif = fs.Gif(fps=15, dpi=100)
    fig = plt.figure(figsize=SIZE, layout=None)
    for k in keep:
        panels(fig, k)
        gif.add(fig)
    gif.save(out / "inverse_diffusivity_field.gif", hold_last=2.0, colors=255)
