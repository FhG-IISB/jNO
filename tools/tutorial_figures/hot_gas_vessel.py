"""Figures of the hot-gas-vessel tutorial: one temperature scale (magma) over both domains, the gas cooling into the wall.

A quarter of the section. The gas (finite volumes, radius 0.5) is drawn as flat cells, the wall (finite
elements, 0.5 < r < 1) as its P1 field; both are the computed temperature and share one colour range, so the
heat that leaves the gas is seen entering the wall across the bore.

    python hot_gas_vessel.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
gp, gc, gT = data["gas_points"], data["gas_cells"], data["gas_T"]
wp, wc, wT, t = data["wall_points"], data["wall_cells"], data["wall_T"], data["t"]
A, B = data["geometry"]
gtri, wtri = mtri.Triangulation(gp[:, 0], gp[:, 1], gc), mtri.Triangulation(wp[:, 0], wp[:, 1], wc)
n_win = len(wT) - 1
gas_k = np.linspace(0, len(gT) - 1, n_win + 1).round().astype(int)  # the gas frames that end each coupling window
ticks, VMIN, VMAX = fs.value_range(np.r_[gT.min(), gT.max(), wT.min(), wT.max()], 1.0, 3.0)
SIZE = (6.4, 5.4)


def draw(ax, k, *, bar=True, scale=True):
    im = ax.tripcolor(gtri, facecolors=gT[gas_k[k]], cmap="magma", vmin=VMIN, vmax=VMAX, rasterized=True)
    ax.tripcolor(wtri, wT[k], shading="gouraud", cmap="magma", vmin=VMIN, vmax=VMAX, rasterized=True)
    ax.set_xlim(0, B)
    ax.set_ylim(0, B)
    ax.set_aspect("equal")
    ax.set_axis_off()
    if scale:
        fs.scale_L(ax, 0.25)
    if bar:
        fs.colorbar(ax, im, ticks)


fig, ax = fs.card_axes()
draw(ax, 0, bar=False, scale=False)
ax.set_xlim(0, B * 16 / 9 * 0.9)
ax.set_ylim(0, B * 0.9)
ax.set_aspect("auto")
fs.save_card(fig, out / "hot_gas_vessel_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    fig, ax = plt.subplots(figsize=SIZE)
    for k in range(n_win + 1):
        ax.clear()
        for a in fig.axes[1:]:
            a.remove()
        draw(ax, k)
        fs.label(ax, f"temperature $T$,  t = {t[gas_k[k]]:.2f}")
        gif.add(fig)
    gif.save(out / "hot_gas_vessel.gif", hold_last=1.5, colors=255)
