"""Figures of the SENT tutorial: the damage field on the deformed specimen as the grip is pulled.

Each frame is one load step the solver actually took (a point of the explicit, uniform load path), drawn on the exact mesh
displaced by the computed displacement times FACTOR (named on the page); the thin grey line is the undeformed
square. Nothing is interpolated between load steps.

    python phase_field_fracture_sent.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

FACTOR = 20.0  # displacement exaggeration, written on the page

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pts, cells, dmg, U = data["points"], data["cells"], data["damage"], data["displacement"]
delta = float(data["delta"]) * data["tau"]  # grip displacement of every frame
ytop = float((pts[:, 1] + FACTOR * U[..., 1]).max())
square = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]])


def draw(ax, k, *, bar=True, scale=0.2, rest=True):
    tri = mtri.Triangulation(pts[:, 0] + FACTOR * U[k, :, 0], pts[:, 1] + FACTOR * U[k, :, 1], cells)
    fs.field(ax, tri, dmg[k], vmin=0.0, vmax=1.0, cmap="bone_r", bar=bar, scale=scale)
    if rest:
        ax.plot(*square.T, color=fs.MUTED, lw=0.5, zorder=4)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, ytop + 0.02)


def tag(k):
    return f"damage $d$,  grip displacement {delta[k]:.4f}  (shape $\\times${FACTOR:g})"


k_last = len(dmg) - 1
fig, ax = plt.subplots(figsize=(5.4, 5.7))
draw(ax, k_last)
fs.label(ax, tag(k_last))
fs.save(fig, out / "phase_field_fracture_sent.png")

fig, ax = fs.card_axes()
draw(ax, k_last, bar=False, scale=False, rest=False)
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(0.5 + 0.5 * (ytop - 1) - 9 / 32 * 1.04, 0.5 + 0.5 * (ytop - 1) + 9 / 32 * 1.04)
ax.set_aspect("auto")
fs.save_card(fig, out / "phase_field_fracture_sent_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    fig, ax = plt.subplots(figsize=(5.4, 5.7))
    for k in range(len(dmg)):
        ax.clear()
        for a in fig.axes[1:]:
            a.remove()
        draw(ax, k)
        fs.label(ax, f"damage $d$,  grip displacement {delta[k]:.4f}")
        gif.add(fig)
    gif.save(out / "phase_field_fracture_sent.gif", hold_last=1.5, colors=255)
