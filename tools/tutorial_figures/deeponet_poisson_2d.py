"""Figures of the DeepONet tutorial: the trained operator's own output for held-out coefficients k (top row),
next to the finite-element reference k Δu + 1 = 0 (bottom row), on one colour scale. The animation is the
top row while the network trains (the same run, in chunks of epochs).

    python deeponet_poisson_2d.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pts, cells, ks, ref, frames, epochs = (data[n] for n in ("points", "triangles", "k", "ref", "frames", "epochs"))
tri = mtri.Triangulation(pts[:, 0], pts[:, 1], cells)
VMAX = fs.nice(float(ref.max()))
LOOK = dict(cmap="viridis", vmin=0.0, vmax=VMAX, scale=0.5)
SIZE = (fs.SIZE["full"][0], 2.55)


def sheet(pred):
    """Top row: prediction; bottom row: reference. Returns the figure, the prediction images and their labels."""
    fig, axes = plt.subplots(2, len(ks), figsize=SIZE)
    ims, tags = [], []
    for j, k in enumerate(ks):
        last = j == len(ks) - 1
        ims.append(fs.field(axes[0, j], tri, pred[j], bar=last, **LOOK))
        fs.field(axes[1, j], tri, ref[j], bar=last, **LOOK)
        tags.append(fs.label(axes[0, j], f"DeepONet,  $k$ = {k:g}"))
        fs.label(axes[1, j], f"reference,  $k$ = {k:g}")
    return fig, ims, tags


fig, _, _ = sheet(frames[-1])
fs.save(fig, out / "deeponet_poisson_2d.png", dpi=150)

fig, ax = fs.card_axes()
fs.field(ax, tri, frames[-1][len(ks) // 2], bar=False, **{**LOOK, "scale": False})
ax.set_xlim(1 - 8 / 9, 1 + 8 / 9)  # full height, a 16:9 crop of the width
ax.set_ylim(0, 1)
ax.set_aspect("auto")
fs.save_card(fig, out / "deeponet_poisson_2d_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    fig, ims, tags = sheet(frames[0])
    for i in range(len(epochs)):
        for j, im in enumerate(ims):
            im.set_array(frames[i][j])
        tags[0].set_text(f"DeepONet,  $k$ = {ks[0]:g},  epoch {epochs[i]}")
        gif.add(fig)
    gif.save(out / "deeponet_poisson_2d.gif", hold_last=1.5, colors=255)
