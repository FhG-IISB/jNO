"""Figures of the piezo-bimorph tutorial: the beam bending as the voltage swings, coloured by the field along the poling.

The model is linear, so the solved state at the amplitude is scaled by V(t)/V_max for every frame of one sine
period of the voltage (the script checks the scaling with a second solve). The beam is drawn at its displacement
times EXAG. The colour is E.p, the electric field component along each layer's poling axis, from the vertex
potential's gradient on every triangle (flat cells: one value per cell); the thin lines are the potential,
every 100 V, and the heavy lines the two electrodes.

    python piezo_bimorph.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
V, cells, up, U, P = (data[k] for k in ("vertices", "cells", "upper", "displacement", "potential"))
L, T, VOLTS, D31 = data["geometry"]
EXAG, CMAP, N_FRAMES = 60.0, "BrBG", 96
E_MAX = VOLTS / T  # V/mm, the field across the layers at the amplitude
TICKS = [-E_MAX, -E_MAX / 2, 0.0, E_MAX / 2, E_MAX]
tri0 = mtri.Triangulation(V[:, 0], V[:, 1], cells)
# dphi/dy on every triangle of the vertex potential (a linear interpolant: one gradient per cell)
pa, pb, pc = (V[cells[:, i]] for i in range(3))
det = (pb[:, 0] - pa[:, 0]) * (pc[:, 1] - pa[:, 1]) - (pc[:, 0] - pa[:, 0]) * (pb[:, 1] - pa[:, 1])
dphi_dy = (
    -(pc[:, 0] - pa[:, 0]) * (P[cells[:, 1]] - P[cells[:, 0]]) + (pb[:, 0] - pa[:, 0]) * (P[cells[:, 2]] - P[cells[:, 0]])
) / det
EP = np.where(up, 1.0, -1.0) * -dphi_dy  # field along the poling: E_y = -dphi/dy, poling +y above, -y below
levels = np.arange(-VOLTS, VOLTS + 1, 100.0)
top = np.where(np.isclose(V[:, 1], T))[0]
top, bottom = top[np.argsort(V[top, 0])], (lambda b: b[np.argsort(V[b, 0])])(np.where(np.isclose(V[:, 1], 0.0))[0])


def draw(ax, a, *, bar=True, scale=True, exag=EXAG):
    """The state at a fraction `a` of the amplitude voltage."""
    xy = V + exag * a * U
    tri = mtri.Triangulation(xy[:, 0], xy[:, 1], cells)
    im = ax.tripcolor(tri, facecolors=a * EP, cmap=CMAP, vmin=-E_MAX, vmax=E_MAX, rasterized=True)
    for lv in levels:
        if min(a * P.min(), a * P.max()) < lv < max(a * P.min(), a * P.max()):
            ax.tricontour(tri, a * P, levels=[lv], colors="white", linewidths=0.35, alpha=0.9)
    for edge in (top, bottom):
        ax.plot(xy[edge, 0], xy[edge, 1], color=fs.INK, lw=1.4, solid_capstyle="butt")
    ax.set_xlim(-0.8, L + 0.8)
    ax.set_ylim(-4.2, 4.2)
    ax.set_aspect("equal")
    ax.set_axis_off()
    if scale:
        fs.scale_L(ax, 5.0, "mm")
    if bar:
        fs.colorbar(ax, im, TICKS, title="E·p (V/mm)")


SIZE = (6.4, 2.75)
fig, axk = fs.card_axes()
draw(axk, 1.0, bar=False, scale=False, exag=100.0)  # the card bends it a little more
axk.set_xlim(-0.3, L + 0.3)
axk.set_ylim(-7.4, 3.85)
axk.set_aspect("auto")
fs.save_card(fig, out / "piezo_bimorph_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    fig = plt.figure(figsize=SIZE, layout=None)
    ax = fig.add_axes([0.04, 0.12, 0.84, 0.76])
    for k in range(N_FRAMES):
        a = np.sin(2 * np.pi * k / N_FRAMES)
        ax.clear()
        for ch in ax.child_axes:
            ch.remove()
        draw(ax, a)
        fs.label(ax, rf"$V$ = {a * VOLTS:+4.0f} V,  displacement $\times${EXAG:g}")
        gif.add(fig)
    gif.save(out / "piezo_bimorph.gif", hold_last=1.0, colors=255)
