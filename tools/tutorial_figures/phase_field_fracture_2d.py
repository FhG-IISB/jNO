"""Figures of the fourth-order fracture tutorial: the damage d (0 = intact, 1 = broken) of a notched plate with holes.

Every frame is the damage solved at one load step (the vertex values of the Morley damage field, clipped to [0, 1]
as in the solve), drawn on the exact mesh; nothing is interpolated between load steps. The thin grey line is the
boundary of the plate: the outer edge, the notch and the holes. The animation is every accepted load step (at most
MAXF of them, evenly spread), then holds the broken plate.

    python phase_field_fracture_2d.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

MAXF = 110

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pts, cells, dmg, loads = data["points"], data["cells"], data["damage"], data["loads"]
tri = mtri.Triangulation(pts[:, 0], pts[:, 1], cells)
frames = np.unique(np.linspace(0, len(dmg) - 1, min(MAXF, len(dmg))).round().astype(int))

# boundary edges: those that belong to exactly one triangle
e = np.sort(np.concatenate([cells[:, [0, 1]], cells[:, [1, 2]], cells[:, [2, 0]]]), axis=1)
u, cnt = np.unique(e, axis=0, return_counts=True)
rim = u[cnt == 1]
segments = pts[rim]


def draw(ax, k, *, bar=True, scale=0.25):
    fs.field(ax, tri, dmg[k], vmin=0.0, vmax=1.0, cmap="Greys", bar=bar, scale=scale)
    ax.add_collection(plt.matplotlib.collections.LineCollection(segments, colors=fs.MUTED, linewidths=0.5, zorder=4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)


fig, ax = plt.subplots(figsize=(5.6, 4.95))
draw(ax, len(dmg) - 1)
fs.label(ax, f"damage $d$,  $\\delta$ = {loads[-1]:.3f}")
fs.save(fig, out / "phase_field_fracture_2d.png")

fig, ax = fs.card_axes()
draw(ax, len(dmg) - 1, bar=False, scale=False)
ax.set_xlim(0, 1)
ax.set_ylim(0.5 - 9 / 32, 0.5 + 9 / 32)
ax.set_aspect("auto")
fs.save_card(fig, out / "phase_field_fracture_2d_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    fig, ax = plt.subplots(figsize=(5.6, 4.95))
    for k in frames:
        ax.clear()
        for a in fig.axes[1:]:
            a.remove()
        draw(ax, k)
        fs.label(ax, f"damage $d$,  $\\delta$ = {loads[k]:.3f}")
        gif.add(fig)
    gif.save(out / "phase_field_fracture_2d.gif", hold_last=2.0, colors=255)
