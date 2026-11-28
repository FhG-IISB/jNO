"""Figures of the DFG 2D-2 tutorial: the vorticity of the von Karman street.

The vorticity w = dv/dx - du/dy is the exact derivative of the computed P1 velocity on each cell,
averaged to the nodes with the cell areas as weights (so it can be shaded smoothly). Nothing else is
smoothed or interpolated. The colour scale is set by the wake, so the attached shear layers saturate.

    python vortex_shedding_dfg_2d2.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from matplotlib.patches import Circle
from PIL import Image

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pts, cells, U, t = data["points"], data["cells"], data["velocity"], data["t"]
L, H, CX, CY, RR = data["geometry"]
tri = mtri.Triangulation(pts[:, 0], pts[:, 1], cells)

# per-cell gradient of the P1 velocity, then area-weighted to the nodes
P = pts[cells]
X, Y = P[..., 0], P[..., 1]
A2 = (X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (Y[:, 1] - Y[:, 0])
bx = np.stack([Y[:, 1] - Y[:, 2], Y[:, 2] - Y[:, 0], Y[:, 0] - Y[:, 1]], 1) / A2[:, None]
by = np.stack([X[:, 2] - X[:, 1], X[:, 0] - X[:, 2], X[:, 1] - X[:, 0]], 1) / A2[:, None]
w_cell = np.einsum("ck,fck->fc", bx, U[:, cells, 1]) - np.einsum("ck,fck->fc", by, U[:, cells, 0])
area = np.abs(A2) / 2
weight = np.zeros(len(pts))
np.add.at(weight, cells.ravel(), np.repeat(area, 3))
w = np.zeros((len(t), len(pts)))
for j in range(3):
    np.add.at(w.T, cells[:, j], (w_cell * area).T)
w /= weight

wake = pts[:, 0] > CX + 3 * RR
vmax = float(np.percentile(np.abs(w[:, wake]), 99.5))  # the colour bar rounds it


def save_gif(gif, path, hold):
    """Write the frames with one palette built from every 4th frame (the colour ramp then does not band)."""
    pal = Image.fromarray(np.concatenate(gif.frames[::4])).quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in gif.frames]
    ms = int(round(1000 / gif.fps))
    q[0].save(
        path,
        save_all=True,
        append_images=q[1:],
        optimize=True,
        loop=0,
        duration=[ms] * (len(q) - 1) + [int(1000 * hold)],
        disposal=1,
    )


def draw(ax, k, *, bar=True, scale=None):
    fs.field(ax, tri, w[k], vmin=-vmax, vmax=vmax, bar=bar, scale=scale, contours=0)
    ax.add_patch(Circle((CX, CY), RR, facecolor="white", edgecolor=fs.INK, lw=0.6, zorder=3))
    ax.set_xlim(0, L)
    ax.set_ylim(0, H)


k0 = len(t) // 3  # the instant on the card

# gallery card: the near wake, edge to edge
fig, ax = fs.card_axes()
fs.field(ax, tri, w[k0], vmin=-vmax, vmax=vmax, bar=False, scale=False)
ax.add_patch(Circle((CX, CY), RR, facecolor="white", edgecolor=fs.INK, lw=0.8, zorder=3))
ax.set_xlim(0.02, 0.02 + H * 16 / 9)
ax.set_ylim(0, H)
ax.set_aspect("auto")
fs.save_card(fig, out / "vortex_shedding_dfg_2d2_card.png")

if make_gif:  # one shedding cycle, looping
    per = int(round(float(data["period"]) / (t[1] - t[0])))
    gif = fs.Gif(fps=24, dpi=100)
    fig, ax = plt.subplots(figsize=(6.4, 1.55))
    for k in range(len(t) - per, len(t), 2):  # every other step: a seamless loop
        ax.clear()
        for a in fig.axes[1:]:
            a.remove()
        draw(ax, k, scale=0.1)
        ax.texts[-1].set_text("0.1 m")
        fs.label(ax, f"vorticity $\\omega$,  t = {t[k]:.2f} s")
        gif.add(fig)
    save_gif(gif, out / "vortex_shedding_dfg_2d2.gif", 1 / 24)
