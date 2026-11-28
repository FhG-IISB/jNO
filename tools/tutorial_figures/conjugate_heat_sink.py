"""Figures of the conjugate-heat-sink tutorial: the sink warming up in a stream of air.

One temperature field on one mesh, drawn with two colour scales because the metal and the air differ in range:
the metal on magma, the air on YlGnBu, the sink's outline where they meet. The streamlines are traced through
the computed velocity (P2 values at the vertices, linearly interpolated onto a grid), seeded in the same places in
every frame; the flow is steady, so they do not change.

    python conjugate_heat_sink.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from matplotlib.collections import LineCollection
from PIL import Image

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pts, cells, T, vel, solid, t = (data[k] for k in ("points", "cells", "T", "velocity", "solid", "t"))
L, HC, X0, W, T_BASE, T_FIN, H_FIN, N_FIN = data["geometry"]
N_FIN = int(N_FIN)
tri_all = mtri.Triangulation(pts[:, 0], pts[:, 1], cells)
tri_sink, tri_air = (mtri.Triangulation(pts[:, 0], pts[:, 1], cells[m]) for m in (solid, ~solid))

# the sink's outline: the mesh edges with metal on one side and air on the other
edges = np.sort(np.concatenate([cells[:, [0, 1]], cells[:, [1, 2]], cells[:, [2, 0]]]), axis=1)
owner = np.tile(solid, 3)
uniq, inv = np.unique(edges, axis=0, return_inverse=True)
n_solid = np.bincount(inv.ravel(), weights=owner, minlength=len(uniq))
n_all = np.bincount(inv.ravel(), minlength=len(uniq))
outline = pts[uniq[(n_solid == 1) & (n_all == 2)]]

# velocity on a grid, zero in the metal
X_LO, X_HI = 1.4, 6.6
gx, gy = np.linspace(X_LO, X_HI, 520), np.linspace(0, HC, 190)
GX, GY = np.meshgrid(gx, gy)
finder = tri_all.get_trifinder()
idx = finder(GX, GY)
air = (idx >= 0) & ~solid[np.where(idx >= 0, idx, 0)]
ux = np.ma.array(mtri.LinearTriInterpolator(tri_all, vel[:, 0])(GX, GY), mask=~air)
uy = np.ma.array(mtri.LinearTriInterpolator(tri_all, vel[:, 1])(GX, GY), mask=~air)
gap = (W - T_FIN) / (N_FIN - 1) - T_FIN  # the clear width between two fins
gap_x = [X0 + i * (W - T_FIN) / (N_FIN - 1) + T_FIN + gap / 2 for i in range(N_FIN - 1)]
SEEDS = np.array([(1.5, y) for y in np.linspace(0.12, HC - 0.12, 11)])  # across the channel at the inlet side
EDDY_SEEDS = np.array([(x, T_BASE + h) for x in gap_x for h in (0.35, 0.7)])  # in each gap, where the air recirculates

SOLID_LO, SOLID_HI = 0.0, float(T[:, np.unique(cells[solid])].max())
AIR_LO, AIR_HI = 0.0, float(T[:, np.unique(cells[~solid])].max())
SOLID_TICKS, SOLID_LO, SOLID_HI = fs.colorbar_ticks(SOLID_LO, SOLID_HI)
AIR_TICKS, AIR_LO, AIR_HI = fs.colorbar_ticks(AIR_LO, AIR_HI)


def draw(ax, k, *, bar=True, scale=True):
    air_im = ax.tripcolor(tri_air, T[k], shading="gouraud", cmap="YlGnBu", vmin=AIR_LO, vmax=AIR_HI, rasterized=True)
    sink_im = ax.tripcolor(tri_sink, T[k], shading="gouraud", cmap="magma", vmin=SOLID_LO, vmax=SOLID_HI, rasterized=True)
    ax.add_collection(LineCollection(outline, colors="white", linewidths=0.6))
    for seeds, length in ((SEEDS, 8), (EDDY_SEEDS, 1.6)):  # the eddies' lines are cut after about one turn
        ax.streamplot(
            gx,
            gy,
            ux,
            uy,
            color="#1A202C",
            linewidth=0.45,
            arrowsize=0.0,
            start_points=seeds,
            broken_streamlines=False,
            maxlength=length,
        )
    ax.set_xlim(X_LO, X_HI)
    ax.set_ylim(0, HC)
    ax.set_aspect("equal")
    ax.set_axis_off()
    if scale:
        fs.scale_L(ax, 1.0)
    if bar:
        ax.apply_aspect()
        box = ax.get_position()
        for dx, im, ticks, title in ((0.015, air_im, AIR_TICKS, "air"), (0.085, sink_im, SOLID_TICKS, "metal")):
            cax = ax.figure.add_axes([box.x1 + dx, box.y0, 0.015, box.height])
            cb = ax.figure.colorbar(im, cax=cax)
            cb.outline.set_visible(False)
            cb.ax.tick_params(length=0, pad=2)
            cb.set_ticks(ticks)
            cb.ax.yaxis.set_major_formatter(fs.mticker.FuncFormatter(lambda v, _: f"{v:g}"))
            for lab in cb.ax.get_yticklabels():
                lab.set_fontstyle("italic")
            cb.ax.set_title(title, fontsize=fs.mpl.rcParams["legend.fontsize"], pad=4)
    return air_im, sink_im


k = len(t) - 1
fig, ax = fs.card_axes()
draw(ax, k, bar=False, scale=False)
ax.set_xlim(2.0, 2.0 + HC * 16 / 9)
ax.set_aspect("auto")
fs.save_card(fig, out / "conjugate_heat_sink_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    fig = plt.figure(figsize=(6.4, 2.6), layout=None)
    ax = fig.add_axes([0.03, 0.06, 0.80, 0.86])
    frames = np.unique(np.round(np.linspace(0, len(t) - 1, 100)).astype(int))
    for k in frames:
        ax.clear()
        for a in fig.axes[1:]:
            fig.delaxes(a)
        draw(ax, k)
        fs.label(ax, f"temperature $T$,  t = {t[k]:.0f}")
        gif.add(fig)
    pal = Image.fromarray(np.concatenate(gif.frames[::5])).quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in gif.frames]
    q[0].save(
        out / "conjugate_heat_sink.gif",
        save_all=True,
        append_images=q[1:],
        optimize=True,
        loop=0,
        disposal=1,
        duration=[50] * (len(q) - 1) + [1500],
    )
