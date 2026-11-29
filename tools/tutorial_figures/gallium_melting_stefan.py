"""Figures of the gallium-melting (Stefan) tutorial: the temperature along the strip as it melts.

Top, the computed temperature of the strip (inferno) with the melt front, the isoline of liquid fraction 1/2; below,
the computed temperature along the strip (markers: the mesh nodes) with the exact solution dashed, and the melting
range shaded. The temperature is recovered from the computed enthalpy by the model's own law.

    python gallium_melting_stefan.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pts, tris, T, T_ex, t, front = (data[k] for k in ("points", "triangles", "T", "T_exact", "t", "front"))
L, HEIGHT, STE, TH_F, D_TH = data["params"]
XMAX = 0.75  # the part of the strip where anything happens
tri = mtri.Triangulation(pts[:, 0], pts[:, 1], tris)
line_nodes = np.flatnonzero(pts[:, 1] < 1e-9)  # the nodes along the bottom edge
order = line_nodes[np.argsort(pts[line_nodes, 0])]
xs = pts[order, 0]
shown = xs <= XMAX


def draw_strip(ax, k):
    ax.tripcolor(tri, T[k], shading="gouraud", cmap="inferno", vmin=0.0, vmax=1.0, rasterized=True)
    ax.tricontour(tri, T[k], levels=[TH_F], colors=["white"], linewidths=0.8)  # the melting point
    ax.set_xlim(0, XMAX)
    ax.set_ylim(0, HEIGHT)
    ax.set_axis_off()


def draw_lines(ax, k):
    ax.axhspan(TH_F - D_TH / 2, TH_F + D_TH / 2, color=fs.MUTED, alpha=0.18, lw=0)  # the melting range
    ax.plot(xs[shown], T_ex[k][order][shown], **fs.REFERENCE)
    fs.line(ax, xs[shown], T[k][order][shown], 0, markers=True, lw=0, ms=2.6)
    ax.set_xlim(0, XMAX)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("distance from the hot wall")
    ax.set_ylabel("temperature")
    fs.tidy(ax)


k = len(t) - 1
fig, ax = fs.card_axes()
fig.patch.set_facecolor("white")
ax.set_axis_on()
draw_lines(ax, k)
fig.subplots_adjust(0.1, 0.18, 0.97, 0.95)
ax.set_position([0.1, 0.18, 0.87, 0.77])
fs.save_card(fig, out / "gallium_melting_stefan_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    fig = plt.figure(figsize=(6.4, 3.4))
    for k in range(1, len(t)):
        fig.clf()
        a1 = fig.add_axes([0.1, 0.84, 0.87, 0.1])
        a2 = fig.add_axes([0.1, 0.14, 0.87, 0.62])
        draw_strip(a1, k)
        draw_lines(a2, k)
        fs.label(a1, f"computed temperature,  t = {t[k]:.3f}", loc="upper left")
        gif.add(fig)
    gif.save(out / "gallium_melting_stefan.gif", hold_last=1.5, colors=255)
