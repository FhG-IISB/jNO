"""Figures of the corrosion tutorial: the copper left along the bar, cell by cell, as the optimiser
finds the lost fraction. The profile is 1 - loss x (1 in the corroded stretch), constant per lattice cell.

    python inverse_corrosion.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs
from matplotlib.lines import Line2D

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
x, corroded, path, truth, w = data["x"], data["corroded"], data["path"], float(data["truth"]), float(data["width"])
edges = np.append(x - w / 2, x[-1] + w / 2)
left = lambda loss: 1.0 - loss * corroded  # noqa: E731  the copper left in each cell
SIZE = (fs.SIZE["full"][0], 2.3)


def build():
    fig, ax = plt.subplots(figsize=SIZE)
    ax.stairs(left(truth), edges, color=fs.INK, lw=0.8, ls=(0, (4, 2)), zorder=5)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("position along the bar (mm)")
    ax.set_ylabel("copper left")
    keys = [Line2D([], [], color=fs.INK, lw=0.8, ls=(0, (4, 2))), Line2D([], [], color=fs.ORANGE, lw=1.6)]
    ax.legend(keys, ["true", "recovered"], loc="lower right", bbox_to_anchor=(1, 1.01), ncol=2, borderaxespad=0)
    return fig, ax


def show(ax, k):
    for art in [a for a in ax.patches + ax.lines if getattr(a, "_recovered", False)]:
        art.remove()
    ln = ax.stairs(left(path[k]), edges, fill=True, color=fs.ORANGE, alpha=0.35, lw=0)
    ln2 = ax.stairs(left(path[k]), edges, color=fs.ORANGE, lw=1.6, label=None)
    ln._recovered = ln2._recovered = True
    return ln2


fig, ax = build()
show(ax, len(path) - 1)
ax.stairs(left(path[0]), edges, color=fs.MUTED, lw=0.9)
fs.label(ax, f"start: {path[0]:g} lost")
fs.save(fig, out / "inverse_corrosion.png")

fig, ax = fs.card_axes()  # the recovered profile, edge to edge
ax.stairs(left(path[-1]), edges, fill=True, color=fs.ORANGE, alpha=0.35, lw=0)
ax.stairs(left(path[-1]), edges, color=fs.ORANGE, lw=3)
ax.set_xlim(edges[0] - 1, edges[-1] + 1)
ax.set_ylim(0.15, 1.08)
fs.save_card(fig, out / "inverse_corrosion_card.png")

if make_gif:
    gif = fs.Gif(fps=24, dpi=100)
    fig, ax = build()
    txt = fs.label(ax, "")
    for k in range(len(path)):
        show(ax, k)
        txt.set_text(f"iteration {2 * k},  lost fraction {path[k]:.3f}  (true {truth:g})")
        gif.add(fig)
    gif.save(out / "inverse_corrosion.gif", hold_last=1.5, colors=255)
