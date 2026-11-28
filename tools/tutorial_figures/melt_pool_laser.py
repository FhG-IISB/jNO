"""Figures of the melt-pool tutorial: the computed temperature (inferno) with the melt pool as a contour.

The white line is the contour T = T_solidus of the computed P1 temperature: the boundary of the molten region.
The small triangle above the plate marks where the prescribed laser spot is. Lengths in micrometres.

    python melt_pool_laser.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pts, cells, T, t = data["points"] * 1e6, data["cells"], data["T"], data["t"] * 1e3
LX, LY = data["box"] * 1e6
x_start, v_scan, _r0 = data["laser"]
T_SOL = float(data["melting"][0])
tri = mtri.Triangulation(pts[:, 0], pts[:, 1], cells)
VMIN, VMAX = 300.0, 2800.0
spot = lambda tm: x_start * 1e6 + v_scan * 1e6 * tm * 1e-3  # um at time tm (ms)


def draw(ax, k, *, bar=True, scale=True):
    fs.field(ax, tri, T[k], vmin=VMIN, vmax=VMAX, cmap="inferno", bar=bar, scale=False)
    if T[k].max() > T_SOL:
        ax.tricontour(tri, T[k], levels=[T_SOL], colors="white", linewidths=0.9)
    if scale:
        fs.scale_L(ax, 200, text="200 µm")
    xs = spot(t[k])
    if xs < LX:
        ax.plot([xs], [LY + 0.035 * LY], marker="v", color=fs.INK, ms=4, clip_on=False, mew=0)
    ax.set_xlim(0, LX)
    ax.set_ylim(0, LY)


kpeak = int(np.argmax(T.max(axis=1)))
fig, ax = fs.card_axes()
draw(ax, kpeak, bar=False, scale=False)
xc, w = spot(t[kpeak]) - 60, LY * 0.62 * 16 / 9
ax.set_xlim(xc - 0.5 * w, xc + 0.5 * w)
ax.set_ylim(LY * 0.38, LY)
ax.set_aspect("auto")
fs.save_card(fig, out / "melt_pool_laser_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    fig, ax = plt.subplots(figsize=(6.4, 2.45))
    for k in range(0, len(t), 2):
        ax.clear()
        for a in fig.axes[1:]:
            a.remove()
        draw(ax, k)
        fs.label(ax, f"temperature $T$ (K),  t = {t[k]:.1f} ms")
        gif.add(fig)
    gif.save(out / "melt_pool_laser.gif", hold_last=1.5, colors=255)
