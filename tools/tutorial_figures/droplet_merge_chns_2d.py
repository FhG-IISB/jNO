"""Figures of the Cahn-Hilliard droplet tutorial: the computed phase field (Blues), its zero contour as the interface.

Every frame is drawn on the mesh that step ran on (the mesh follows the interface, so it changes between
remeshes). The ink line is the contour phi = 0 of the computed P1 field. The window is the central band of
the unit square; nothing of the field is cut away that is not at its constant bulk value.

    python droplet_merge_chns_2d.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
npt, nce = data["n_points"], data["n_cells"]
po, co = np.concatenate([[0], np.cumsum(npt)]), np.concatenate([[0], np.cumsum(nce)])
pts, phi, cells, t = data["points"], data["phi"], data["cells"], data["t"]
WIN = (0.04, 0.96, 0.23, 0.77)
SIZE = (6.4, 2.85)


def frame(k):
    sl = slice(po[k], po[k + 1])
    return mtri.Triangulation(pts[sl, 0], pts[sl, 1], cells[co[k] : co[k + 1]]), phi[sl]


def draw(ax, k, *, bar=True, scale=0.2):
    tri, val = frame(k)
    fs.field(ax, tri, val, vmin=-1.0, vmax=1.0, cmap="Blues", bar=bar, scale=False)
    ax.tricontour(tri, val, levels=[0.0], colors=fs.INK, linewidths=0.9)
    ax.set_xlim(WIN[0], WIN[1])
    ax.set_ylim(WIN[2], WIN[3])
    if scale:
        fs.scale_L(ax, scale)


def bridge(k):  # phi at the node nearest the midpoint between the drops
    tri, val = frame(k)
    return val[np.argmin(np.hypot(tri.x - 0.5, tri.y - 0.5))]


touch = next(k for k in range(len(t)) if bridge(k) > 0.0)  # the card shows the first frame with a bridge
fig, ax = fs.card_axes()
draw(ax, touch + 4, bar=False, scale=False)
c = 0.5 * (WIN[0] + WIN[1])
ax.set_xlim(c - 0.3 * 16 / 9, c + 0.3 * 16 / 9)
ax.set_ylim(0.2, 0.8)
ax.set_aspect("auto")
fs.save_card(fig, out / "droplet_merge_chns_2d_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    fig, ax = plt.subplots(figsize=SIZE)
    keep = [
        k for k in range(len(t)) if t[k] < 0.4 or k % 2 == 0 or k == len(t) - 1
    ]  # every step through the merger, then every second
    for k in keep:
        ax.clear()
        for a in fig.axes[1:]:
            a.remove()
        draw(ax, k)
        fs.label(ax, f"t = {t[k]:.2f}")
        gif.add(fig)
    gif.save(out / "droplet_merge_chns_2d.gif", hold_last=1.5, colors=255)
