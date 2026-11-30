"""Figure of the transformer tutorial: the windings' current density for three cores, at one volt on the primary.

Each winding is a loop of filaments; a filament's colour is its current density |I| / cross-section as the
solution exports it, on one logarithmic scale for the three cores. The secondary is open, so it carries
no current (drawn dashed, uncoloured). The core's own magnetisation is not drawn; its outline is the input
geometry, in light grey.

    python cored_transformer.py DATA.npz OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs
from matplotlib import cm
from matplotlib.colors import LogNorm
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
nodes, bars, dens, mu, ratio = data["nodes"], data["bars"], data["density"] / 1e6, data["mu_r"], data["ratio"]  # A/mm^2
OUT, WIN, DEP = data["core"]
CMAP, EDGE = "cividis", "#B8C2CC"
live = dens.max(0) > 1e-3 * dens.max()  # filaments that carry current in some case (the primary)
lo, hi = dens[:, live].min(), dens[:, live].max()
norm = LogNorm(10 ** np.floor(np.log10(lo)), 10 ** np.ceil(np.log10(hi)))
segments = nodes[bars]  # (filaments, 2, 3)
corner = [(0, 0), (OUT, 0), (OUT, OUT), (0, OUT), (0, 0)]
window = [(WIN, WIN), (OUT - WIN, WIN), (OUT - WIN, OUT - WIN), (WIN, OUT - WIN), (WIN, WIN)]


def scene(ax, k, *, zoom=1.0):
    # the core ring, from the input geometry: the top face as four quads, the bottom and window edges as lines
    quads = [
        [(0, 0), (WIN, WIN), (WIN, OUT - WIN), (0, OUT)],
        [(OUT, 0), (OUT, OUT), (OUT - WIN, OUT - WIN), (OUT - WIN, WIN)],
        [(0, 0), (OUT, 0), (OUT - WIN, WIN), (WIN, WIN)],
        [(0, OUT), (WIN, OUT - WIN), (OUT - WIN, OUT - WIN), (OUT, OUT)],
    ]
    ax.add_collection3d(
        Poly3DCollection(
            [[(x, y, DEP) for x, y in q] for q in quads], facecolors="#EDF2F4", edgecolors=EDGE, linewidths=0.6
        )
    )
    for outline in (corner, window):
        xy = np.array(outline)
        ax.plot(xy[:, 0], xy[:, 1], 0 * xy[:, 0], color=EDGE, lw=0.6)
        for x, y in outline[:4]:
            ax.plot([x, x], [y, y], [0, DEP], color=EDGE, lw=0.6)
    on = live
    ax.add_collection3d(
        Line3DCollection(segments[on], colors=plt.get_cmap(CMAP)(norm(dens[k, on])), linewidths=3.2, capstyle="round")
    )
    ax.add_collection3d(Line3DCollection(segments[~on], colors=fs.INK, linewidths=0.9, linestyles=(0, (3, 2))))
    ax.set_xlim(-0.006, OUT + 0.006)
    ax.set_ylim(0, OUT)
    ax.set_zlim(-0.006, 0.014)
    ax.set_box_aspect((1.15, 0.8, 0.7), zoom=zoom)
    ax.view_init(elev=26, azim=-62)
    ax.set_axis_off()


fig = plt.figure(figsize=(6.4, 2.4), layout=None)
for k in range(3):
    ax = fig.add_axes([0.0 + 0.3 * k, 0.0, 0.3, 0.88], projection="3d")
    scene(ax, k, zoom=1.35)
    fig.text(
        0.015 + 0.3 * k,
        0.9,
        f"$\\mu_r$ = {mu[k]:g},  $V_{{sec}}/V_{{pri}}$ = {ratio[k]:.3f}",
        fontsize=fs.mpl.rcParams["legend.fontsize"],
    )
cax = fig.add_axes([0.93, 0.15, 0.014, 0.6])
cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax)
cax.grid(False)
cb.outline.set_visible(False)
cb.minorticks_off()
cb.ax.tick_params(length=0, pad=2)
cb.ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
for t in cb.ax.get_yticklabels():
    t.set_fontstyle("italic")
cb.ax.set_title("primary $J$, A/mm$^2$", fontsize=fs.mpl.rcParams["legend.fontsize"], pad=4, loc="right")
fs.save(fig, out / "cored_transformer.png", dpi=160)

fig = plt.figure(figsize=fs.SIZE["card"], layout=None)
ax = fig.add_axes([0, 0, 1, 1], projection="3d")
scene(ax, 1, zoom=1.9)
fs.save_card(fig, out / "cored_transformer_card.png")
