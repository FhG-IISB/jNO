"""Figure of the rocket-nozzle tutorial: both domains on their own meshes and colour maps, joined at the liner.

The gas (finite volumes) is drawn as flat cells coloured by its Mach number (viridis); the wall (finite
elements) as its P1 temperature (magma), above the liner (the white line, where the two meshes meet). The meridian plane (x right, r up), as solved;
the axis is the bottom edge. Two bars: Mach number for the gas, temperature for the wall.

    python rocket_nozzle_wall.py DATA.npz OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.tri as mtri
import numpy as np
import style as fs
from matplotlib.collections import LineCollection

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
gp, gc, mach = data["gas_points"], data["gas_cells"], data["mach"]
wp, wc, wT = data["wall_points"], data["wall_cells"], data["wall_T"]
gtri, wtri = mtri.Triangulation(gp[:, 0], gp[:, 1], gc), mtri.Triangulation(wp[:, 0], wp[:, 1], wc)
mt, wt_ = fs.value_range(mach, 0.0, mach.max()), fs.value_range(wT, wT.min(), wT.max())
e = np.sort(np.concatenate([gc[:, [0, 1]], gc[:, [1, 2]], gc[:, [2, 0]]]), axis=1)
edges, count = np.unique(e, axis=0, return_counts=True)
edges = edges[count == 1]  # the gas outline
tol = 1e-6 * np.ptp(gp[:, 0])
off = (gp[:, 1] < tol) | (gp[:, 0] < gp[:, 0].min() + tol) | (gp[:, 0] > gp[:, 0].max() - tol)  # axis, inlet, outlet
LINER = gp[edges[~off[edges].all(axis=1)]]  # the rest of the gas outline is the liner, where the wall meets it


def draw(ax):
    gi = ax.tripcolor(gtri, facecolors=mach, cmap="viridis", vmin=mt[1], vmax=mt[2], rasterized=True)
    wi = ax.tripcolor(wtri, wT, shading="gouraud", cmap="magma", vmin=wt_[1], vmax=wt_[2], rasterized=True)
    ax.add_collection(LineCollection(LINER, colors="white", linewidths=0.9))
    ax.set_xlim(0, 2.4)
    ax.set_ylim(0, 1.2)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return gi, wi


fig = plt.figure(figsize=(6.4, 3.3))
ax = fig.add_axes([0.05, 0.1, 0.8, 0.78])
gi, wi = draw(ax)
fs.scale_L(ax, 0.5)
for (y0, h), im, tk, title in (((0.12, 0.33), gi, mt[0], "Mach"), ((0.55, 0.33), wi, wt_[0], "$T$")):
    cax = fig.add_axes([0.9, y0, 0.014, h])  # a thin bar like fs.colorbar, two of them here
    cb = fig.colorbar(im, cax=cax)
    cax.grid(False)
    cb.outline.set_visible(False)
    cb.minorticks_off()
    cb.ax.tick_params(length=0, pad=2)
    cb.set_ticks(tk)
    cb.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    for lab in cb.ax.get_yticklabels():
        lab.set_fontstyle("italic")
    cb.ax.set_title(title, fontsize=8, pad=4, loc="left")
fs.save(fig, out / "rocket_nozzle_wall.png")

fig, ax = fs.card_axes()
draw(ax)
ax.set_xlim(0.2, 2.4)
ax.set_ylim(0.0, 2.2 * 9 / 16)
ax.set_aspect("auto")
fs.save_card(fig, out / "rocket_nozzle_wall_card.png")
