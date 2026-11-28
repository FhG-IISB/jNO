"""Figures of the topology-optimisation tutorial: the physical density (black material on white) on the
deforming mesh, one frame every few iterations. The density is one value per triangle, drawn flat, on the
triangles' current positions: nothing is smoothed or interpolated.

    python topology_optimisation_cantilever.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
cells, pts, rho, every = data["cells"], data["points"], data["density"], int(data["every"])
L, H = (float(v) for v in data["box"][:2])
SIZE = (fs.SIZE["full"][0], 3.45)
DRAW = dict(cmap="Greys", vmin=0.0, vmax=1.0, edgecolors="face", linewidth=0.6, rasterized=True)


def draw(ax, k, *, mesh=False, bar=True):
    tri = mtri.Triangulation(pts[k][:, 0], pts[k][:, 1], cells)
    im = ax.tripcolor(tri, facecolors=rho[k], **DRAW)
    if mesh:
        ax.triplot(tri, color=fs.MUTED, lw=0.3, alpha=0.9)
    ax.set_xlim(0, L)
    ax.set_ylim(0, H)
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
fig, (ax, zoom) = plt.subplots(2, 1, figsize=(6.4, 4.5), height_ratios=[1.0, 0.5])
im = draw(ax, k)
fs.scale_L(ax, 10, text="10")
fs.colorbar(ax, im, [0.0, 0.5, 1.0])
fs.label(ax, "physical density $\\bar\\rho$")
draw(zoom, k, mesh=True)
zoom.set_xlim(0, 24)  # a window on the root, with the mesh the optimiser moved
zoom.set_ylim(0, 10)
fs.label(zoom, "the same design with its mesh")
fs.save(fig, out / "topology_optimisation_cantilever.png", dpi=170)

fig, ax = fs.card_axes()
draw(ax, k)
ax.set_xlim(0, L)
ax.set_ylim(H / 2 - L * 9 / 32, H / 2 + L * 9 / 32)  # 16:9 around the beam, white above and below
ax.set_aspect("auto")
fs.save_card(fig, out / "topology_optimisation_cantilever_card.png")

if make_gif:
    gif = fs.Gif(fps=24, dpi=100)
    fig, ax = plt.subplots(figsize=SIZE)
    # every saved iteration while the layout forms, every fourth one while it is refined: 65 frames
    for k in [*range(20), *range(20, len(rho), 4)]:
        frame(ax, k)
        gif.add(fig)
    gif.save(out / "topology_optimisation_cantilever.gif", hold_last=2.0, colors=255)
