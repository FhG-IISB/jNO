"""Figure of the soft-enrichment tutorial: the weight of every node over the projected-gradient iterations.

Each node of the coarse mesh carries a weight w in [0, 1] (white: plain P1, dark: the full cover space), shown
over the iterations of the budgeted optimisation for one budget of enriched nodes. Next to it, at the end, the
mask the greedy `enrich` loop chose for the same budget (orange) and the thresholded optimum (ink rings).

    python soft_enrichment_l_shape.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pts, cells, W, steps, k = data["points"], data["cells"], data["weights"], data["steps"], int(data["budget"])
tri = mtri.Triangulation(pts[:, 0], pts[:, 1], cells)
greedy, final = data["greedy_mask"], data["final_mask"]
CMAP = "YlGnBu"


def weights(ax, i, *, bar=True):
    ax.triplot(tri, color=fs.MUTED, lw=0.3, alpha=0.6)
    sc = ax.scatter(
        pts[:, 0], pts[:, 1], c=W[i], cmap=CMAP, vmin=0, vmax=1, s=26, edgecolors=fs.INK, linewidths=0.25, zorder=3
    )
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    if bar:
        fs.colorbar(ax, sc, [0, 0.25, 0.5, 0.75, 1])


def masks(ax):
    ax.triplot(tri, color=fs.MUTED, lw=0.3, alpha=0.6)
    ax.scatter(pts[greedy, 0], pts[greedy, 1], s=34, color=fs.ORANGE, linewidths=0, zorder=3)
    ax.scatter(pts[final, 0], pts[final, 1], s=34, facecolors="none", edgecolors=fs.INK, linewidths=0.7, zorder=4)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)


def draw(fig, axes, i):
    for a in axes:
        a.clear()
    for a in fig.axes[2:]:
        a.remove()
    weights(axes[0], i)
    fs.label(axes[0], f"weights $w$, iteration {steps[i]}")
    masks(axes[1])
    fs.label(axes[1], f"orange: greedy, rings: optimum ({k} nodes)")


fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9))
draw(fig, axes, len(steps) - 1)
fig, ax = fs.card_axes()
weights(ax, len(steps) - 1, bar=False)
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.02, -0.02 + 1.04 * 9 / 16)
ax.set_aspect("auto")
fs.save_card(fig, out / "soft_enrichment_l_shape_card.png")

if make_gif:
    gif = fs.Gif(fps=15, dpi=100)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9))
    for i in range(len(steps)):
        draw(fig, axes, i)
        gif.add(fig)
    gif.save(out / "soft_enrichment_l_shape.gif", hold_last=2.0, colors=255)
