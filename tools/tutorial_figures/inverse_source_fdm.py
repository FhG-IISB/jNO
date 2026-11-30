"""Figures of the source-recovery tutorial: the true source next to the recovered one, s_k f, as the
amplitude s runs from the wrong start to the truth. One colour scale for every panel.

    python inverse_source_fdm.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pts, cells, f, s = data["points"], data["triangles"], data["f"], data["s"]
tri = mtri.Triangulation(pts[:, 0], pts[:, 1], cells)
VMAX = float(s.max() * f.max())
LOOK = dict(cmap="viridis", vmin=0.0, vmax=VMAX, scale=0.5)


def panels(fig, axes, k):
    """Truth on the left, the recovery at iteration k on the right (colour bar on the last panel)."""
    for ax in axes:
        ax.clear()
    fs.field(axes[0], tri, f, bar=False, **LOOK)
    fs.label(axes[0], "true source  $f$")
    fs.field(axes[-1], tri, s[k] * f, **LOOK)
    fs.label(axes[-1], f"recovered  $s f$,  iteration {k},  $s$ = {s[k]:.3f}")


size = fs.field_size(2, 1.0)
fig, axes = plt.subplots(1, 3, figsize=(fs.SIZE["full"][0], fs.field_size(3, 1.0)[1]))
fs.field(axes[0], tri, f, bar=False, **LOOK)
fs.label(axes[0], "true $f$")
fs.field(axes[1], tri, s[0] * f, bar=False, **LOOK)
fs.label(axes[1], f"start,  $s$ = {s[0]:g}")
fs.field(axes[2], tri, s[-1] * f, **LOOK)
fs.label(axes[2], f"recovered,  $s$ = {s[-1]:.4f}")
fs.save(fig, out / "inverse_source_fdm.png")

fig, ax = fs.card_axes()  # the start, edge to edge: the source on its way to the truth
fs.field(ax, tri, s[2] * f, bar=False, **{**LOOK, "scale": False})
ax.set_ylim(0.5 - 9 / 32, 0.5 + 9 / 32)
ax.set_aspect("auto")
fs.save_card(fig, out / "inverse_source_fdm_card.png")

if make_gif:
    gif = fs.Gif(fps=8, dpi=100)
    fig, axes = plt.subplots(1, 2, figsize=size)
    for k in range(0, 31):  # the first 30 steps; after that s sits on 1
        panels(fig, axes, k)
        for a in fig.axes[2:]:
            a.remove()
        gif.add(fig)
    gif.save(out / "inverse_source_fdm.gif", hold_last=2.0, colors=255)
