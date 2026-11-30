"""Figures of the hot-gas-vessel tutorial: the gas cooling into the wall, each on its own temperature scale.

A quarter of the section. The gas (finite volumes, radius 0.5) is drawn as flat cells on magma, the wall
(finite elements, 0.5 < r < 1) as its P1 field on viridis with its own, narrower range: the wall warms by
less than a fifth of what the gas loses in temperature, and on one shared scale it would look unchanged.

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
SIZE = (6.6, 5.2)


GAS_TICKS, GAS_LO, GAS_HI = fs.value_range(gT, 1.0, 3.0)
WALL_TICKS, WALL_LO, WALL_HI = fs.value_range(wT, 1.0, float(wT.max()))


def draw(ax, k, *, bar=True, scale=True):
    gas = ax.tripcolor(gtri, facecolors=gT[gas_k[k]], cmap="magma", vmin=GAS_LO, vmax=GAS_HI, rasterized=True)
    wall = ax.tripcolor(wtri, wT[k], shading="gouraud", cmap="viridis", vmin=WALL_LO, vmax=WALL_HI, rasterized=True)
    th = np.linspace(0, np.pi / 2, 120)
    ax.plot(A * np.cos(th), A * np.sin(th), color="white", lw=0.8)  # the bore: the interface
    ax.set_xlim(0, B)
    ax.set_ylim(0, B)
    ax.set_aspect("equal")
    ax.set_axis_off()
    if scale:
        fs.scale_L(ax, 0.25)
    if bar:
        cb = fs.colorbar(ax, gas, GAS_TICKS, title="gas")
        cb.ax.set_position([1.03, 0.0, 0.035, 1.0])
        cw = ax.inset_axes([1.2, 0.0, 0.035, 1.0])
        cbw = ax.figure.colorbar(wall, cax=cw)
        cbw.outline.set_visible(False)
        cbw.ax.tick_params(length=0, pad=2)
        cbw.set_ticks(WALL_TICKS)
        cbw.ax.yaxis.set_major_formatter(fs.mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        for lab in cbw.ax.get_yticklabels():
            lab.set_fontstyle("italic")
        cbw.ax.set_title("wall", fontsize=fs.mpl.rcParams["legend.fontsize"], pad=4)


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
