"""Figures of the footing-consolidation tutorial: pore pressure on the settling ground, and the settlement in time.

The computed half of the ground (the left edge is the axis of symmetry) is mirrored about the axis. The pore
pressure p (P1, a sequential map from 0 to its largest value, the same in every frame) is drawn on the mesh
displaced by the computed u times EXAG, with the original ground surface dashed; the strip underneath is the
footing's computed settlement on the axis against time (log axis), with a marker at the frame's time.

    python footing_consolidation.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
V, cells, U, P, t = (data[k] for k in ("vertices", "cells", "displacement", "pressure", "t"))
settle, times = data["settlement"], data["times"]
WIDTH, DEPTH, FOOT, Q, cv = data["geometry"]
EXAG, CMAP = 10.0, "YlOrBr"
TICKS, PLO, PHI = [0, 20, 40, 60, 80], 0.0, float(P.max())  # the bar ends at the largest pressure computed
XLIM, SIZE = 12.0, (6.4, 3.7)
top = np.where(np.isclose(V[:, 1], DEPTH) & (V[:, 0] <= FOOT + 1e-9))[0]
top = top[np.argsort(V[top, 0])]  # the footing's contact line


def draw(ax, k, *, bar=True, scale=True, arrows=True):
    xy = V + EXAG * U[k]
    for sgn in (1.0, -1.0):  # the computed half and its mirror image
        tri = mtri.Triangulation(sgn * xy[:, 0], xy[:, 1], cells)
        im = ax.tripcolor(tri, P[k], shading="gouraud", cmap=CMAP, vmin=PLO, vmax=PHI, rasterized=True)
        ax.plot(sgn * xy[top, 0], xy[top, 1], color=fs.INK, lw=2.4, solid_capstyle="butt")  # the footing
    ax.plot([-XLIM, XLIM], [DEPTH, DEPTH], color=fs.INK, lw=0.6, ls=(0, (3, 2)))  # the ground surface before loading
    if arrows:
        for xa in np.linspace(-FOOT, FOOT, 5):
            ax.annotate("", (xa, DEPTH + 0.15), (xa, DEPTH + 0.95), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=fs.INK))
    ax.set_xlim(-XLIM, XLIM)
    ax.set_ylim(0, DEPTH + 1.1)
    ax.set_aspect("equal")
    ax.set_axis_off()
    if scale:
        fs.scale_L(ax, 2.0, "m")
    if bar:
        fs.colorbar(ax, im, TICKS, title="p (kPa)")


kc = int(np.searchsorted(t, FOOT**2 / cv))  # the card's instant: the footing's own drainage time A^2/cv has passed


def curve(axc, k):
    axc.clear()
    fs.line(axc, times[1:], settle[1:], 0, markers=False, ls="-")
    axc.plot(
        [t[k] if k else times[1]],
        [np.interp(t[k], times, settle) if k else settle[1]],
        "o",
        color=fs.VERMILLION,
        ms=4.5,
        mec="white",
        mew=0.5,
    )
    axc.set_xscale("log")
    axc.set_xlim(times[1], times[-1])
    axc.set_ylim(0, 0.25)
    axc.set_xlabel("t (days)")
    axc.set_ylabel("settlement (m)")
    fs.tidy(axc)


# card: the same instant
fig, axk = fs.card_axes()
draw(axk, kc, bar=False, scale=False, arrows=False)
axk.set_xlim(-8, 8)
axk.set_ylim(DEPTH + 1.0 - 9.0, DEPTH + 1.0)
axk.set_aspect("auto")
fs.save_card(fig, out / "footing_consolidation_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    fig = plt.figure(figsize=SIZE, layout=None)
    ax = fig.add_axes([0.03, 0.40, 0.84, 0.52])
    axc = fig.add_axes([0.14, 0.14, 0.72, 0.16])
    for k in range(len(t)):
        ax.clear()
        for a in ax.child_axes:
            a.remove()
        for a in fig.axes[2:]:
            a.remove()
        draw(ax, k)
        curve(axc, k)
        fs.label(ax, rf"pore pressure,  displacement $\times${EXAG:g},  t = {t[k]:.2f} days")
        gif.add(fig)
    # a fixed palette: the colour map in many steps, ramps from white to the ink, the line and the marker
    from PIL import Image

    ramp = lambda c, n: (
        np.linspace(1.0, 0.0, n)[:, None] * 1.0 + np.linspace(0.0, 1.0, n)[:, None] * np.array(mpl.colors.to_rgb(c))
    )
    colors = np.concatenate(
        [
            plt.get_cmap(CMAP)(np.linspace(0, 1, 170))[:, :3],
            ramp(fs.INK, 40),
            ramp(fs.ORANGE, 20),
            ramp(fs.VERMILLION, 15),
            ramp(fs.MUTED, 10),
        ]
    )
    from scipy.spatial import cKDTree

    rgb = (np.clip(colors, 0, 1) * 255).astype(np.uint8)
    tree = cKDTree(rgb.astype(float))  # nearest palette colour by hand: Pillow's own lookup is coarse near white
    q = []
    for fr in gif.frames:
        im = Image.fromarray(tree.query(fr.reshape(-1, 3).astype(float))[1].reshape(fr.shape[:2]).astype(np.uint8), "P")
        im.putpalette(rgb.ravel().tolist())
        q.append(im)
    ms = [50] * (len(q) - 1) + [1500]
    q[0].save(
        out / "footing_consolidation.gif",
        save_all=True,
        append_images=q[1:],
        duration=ms,
        loop=0,
        optimize=True,
        disposal=1,
    )
