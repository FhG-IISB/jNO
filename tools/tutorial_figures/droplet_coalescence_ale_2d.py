"""Figures of the ALE droplet tutorial: the moving mesh itself, the liquid filled teal.

Each frame is the mesh the step ran on (its nodes move with the fluid and are re-triangulated, so two bodies
become one): every triangle is drawn filled, with its edges as thin lines. Nothing else is drawn.

    python droplet_coalescence_ale_2d.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from matplotlib.colors import ListedColormap

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
npt, nce = data["n_points"], data["n_cells"]
po, co = np.concatenate([[0], np.cumsum(npt)]), np.concatenate([[0], np.cumsum(nce)])
pts, cells, t = data["points"], data["cells"], data["t"]
TEAL, TEAL_DARK, FILL = "#0D9488", "#2F8F86", ListedColormap(["#8FD3CB"])
XL, YL = (-0.43, 0.43), (-0.31, 0.31)


def draw(ax, k, *, scale=0.2, lw=0.25):
    tri = mtri.Triangulation(pts[po[k] : po[k + 1], 0], pts[po[k] : po[k + 1], 1], cells[co[k] : co[k + 1]])
    ax.tripcolor(tri, facecolors=np.zeros(len(tri.triangles)), cmap=FILL, vmin=0, vmax=1, rasterized=True)
    ax.triplot(tri, color=TEAL_DARK, lw=lw)
    ax.set_xlim(*XL)
    ax.set_ylim(*YL)
    ax.set_aspect("equal")
    ax.set_axis_off()
    if scale:
        fs.scale_L(ax, scale)


mid = int(np.argmax(data["bodies"] == 1)) + 6  # a few frames after the touch: the neck opening
fig, ax = fs.card_axes()
draw(ax, mid, scale=False)
ax.set_xlim(-0.3 * 16 / 9 * 0.9, 0.3 * 16 / 9 * 0.9)
ax.set_ylim(-0.27, 0.27)
ax.set_aspect("auto")
fs.save_card(fig, out / "droplet_coalescence_ale_2d_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    fig, ax = plt.subplots(figsize=(6.0, 6.0 * (YL[1] - YL[0]) / (XL[1] - XL[0])))
    keep = [
        k for k in range(len(t)) if k < 16 or (k < 50 and k % 2 == 0) or k % 3 == 0 or k == len(t) - 1
    ]  # fewer frames as it slows
    for k in keep:
        ax.clear()
        draw(ax, k)
        fs.label(ax, rf"t = {t[k]:.2f} $t_\sigma$")
        gif.add(fig)
    gif.save(out / "droplet_coalescence_ale_2d.gif", hold_last=1.5, colors=255)
