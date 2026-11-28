"""Figures of the fourth-order fracture tutorial: the damage field d (0 = intact, 1 = broken) as the crack grows.

Every frame is the damage solved at one load step (the vertex values of the Morley damage field, clipped to
[0, 1] as in the solve), drawn on the exact mesh; nothing is interpolated between load steps.

    python phase_field_fracture_2d.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pts, cells, dmg, loads = data["points"], data["cells"], data["damage"], data["loads"]
tri = mtri.Triangulation(pts[:, 0], pts[:, 1], cells)
front = np.array([pts[s > 0.5, 0].max() if (s > 0.5).any() else 0.0 for s in dmg])
k_still = int(np.argmax(front >= 0.95))  # the first load step at which the crack spans the specimen


def draw(ax, k, *, bar=True, scale=0.25):
    fs.field(ax, tri, dmg[k], vmin=0.0, vmax=1.0, cmap="Greys", bar=bar, scale=scale)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)


fig, ax = plt.subplots(figsize=(5.6, 4.95))
draw(ax, k_still)
fs.label(ax, f"damage $d$,  $\\delta$ = {loads[k_still]:.3f}")
fs.save(fig, out / "phase_field_fracture_2d.png")

fig, ax = fs.card_axes()
draw(ax, k_still, bar=False, scale=False)
ax.set_xlim(0, 1)
ax.set_ylim(0.5 - 9 / 32, 0.5 + 9 / 32)
ax.set_aspect("auto")
fs.save_card(fig, out / "phase_field_fracture_2d_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    fig, ax = plt.subplots(figsize=(5.6, 4.95))
    for k in range(len(loads)):
        ax.clear()
        for a in fig.axes[1:]:
            a.remove()
        draw(ax, k)
        fs.label(ax, f"damage $d$,  $\\delta$ = {loads[k]:.3f}")
        gif.add(fig)
    gif.save(out / "phase_field_fracture_2d.gif", hold_last=1.5, colors=255)
