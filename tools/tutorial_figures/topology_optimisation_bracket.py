"""Figures of the bracket tutorial: the physical density (black material on white) on the deforming mesh.

The density is one value per triangle, drawn flat on the triangles' current positions: nothing is
thresholded, smoothed or interpolated. The bolt holes are outlined; the arrows above the deck show the
load, their length following the pressure, which rises linearly from 1 to 3 along the top.

    python topology_optimisation_bracket.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
STEM = "topology_optimisation_bracket"
cells, pts, rho, every = data["cells"], data["points"], data["density"], int(data["every"])
L, H = (float(v) for v in data["box"][:2])
holes = data["holes"]
DRAW = dict(cmap="Greys", vmin=0.0, vmax=1.0, edgecolors="face", linewidth=0.6, rasterized=True)
ARROW_TOP = H + 7.0  # the arrows sit above the deck, up to this height


def load(ax):
    """Arrows on the deck, their length proportional to the pressure 1 + 2x/L."""
    for x in np.linspace(2.0, L - 2.0, 11):
        length = 2.0 * (1 + 2 * x / L)
        ax.annotate(
            "",
            xy=(x, H + 0.4),
            xytext=(x, H + 0.4 + length),
            arrowprops=dict(arrowstyle="-|>", color=fs.INK, lw=0.8, mutation_scale=7, shrinkA=0, shrinkB=0),
        )


def draw(ax, k, *, mesh=False, arrows=True):
    tri = mtri.Triangulation(pts[k][:, 0], pts[k][:, 1], cells)
    im = ax.tripcolor(tri, facecolors=rho[k], **DRAW)
    if mesh:
        ax.triplot(tri, color=fs.MUTED, lw=0.3, alpha=0.9)
    th = np.linspace(0, 2 * np.pi, 120)
    for cx, cy, r in holes:  # the bolt holes, clamped on their rims
        ax.plot(cx + r * np.cos(th), cy + r * np.sin(th), color=fs.VERMILLION, lw=1.0)
    if arrows:
        load(ax)
    ax.plot([0, L, L, 0, 0], [0, 0, H, H, 0], color=fs.FAINT, lw=0.5, zorder=0)  # the design domain
    ax.set_xlim(-0.5, L + 0.5)
    ax.set_ylim(-0.5, ARROW_TOP if arrows else H + 0.5)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return im


def frame(ax, k):
    ax.clear()
    for a in ax.figure.axes[1:]:
        a.remove()
    im = draw(ax, k)
    fs.scale_L(ax, 10, text="10")
    fs.colorbar(ax, im, [0.0, 0.5, 1.0])
    fs.label(ax, f"iteration {every * k + 1}")


k = len(rho) - 1
fig, (ax, zoom) = plt.subplots(2, 1, figsize=(6.4, 5.2), height_ratios=[1.0, 0.55])
im = draw(ax, k)
fs.scale_L(ax, 10, text="10")
fs.colorbar(ax, im, [0.0, 0.5, 1.0])
fs.label(ax, "physical density $\\bar\\rho$")
draw(zoom, k, mesh=True, arrows=False)
zoom.set_xlim(2, 30)  # a window on the left bolt, with the mesh the optimiser moved
zoom.set_ylim(0, 14)
fs.label(zoom, "the same design with its mesh")
fs.save(fig, out / f"{STEM}.png", dpi=170)

fig, ax = fs.card_axes()
draw(ax, k, arrows=False)
ax.set_xlim(0, L)
ax.set_ylim(H / 2 - L * 9 / 32, H / 2 + L * 9 / 32)  # 16:9 around the plate
ax.set_aspect("auto")
fs.save_card(fig, out / f"{STEM}_card.png")

if make_gif:
    gif = fs.Gif(fps=24, dpi=100)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    # every saved iteration while the layout forms, every fourth one while it is refined
    for k in [*range(20), *range(20, len(rho), 4)]:
        frame(ax, k)
        gif.add(fig)
    gif.save(out / f"{STEM}.gif", hold_last=2.0, colors=255)
