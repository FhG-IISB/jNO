"""Figure of the four-way Poisson tutorial: the same solution, each method drawn as what it computes.

FEM: the P1 field over its triangles (mesh edges drawn). FVM: one flat value per triangle, the cell average.
FDM: one value per mesh node, drawn as a dot. Spectral: the Chebyshev interpolant evaluated on a fine grid,
with the lines through its Gauss-Lobatto nodes (they crowd towards the walls). One diverging colour scale.

    python poisson_2d.py DATA.npz OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from PIL import Image

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
LOOK = dict(cmap="RdBu_r", vmin=-1.0, vmax=1.0)
names = ("FEM", "FDM", "FVM", "spectral")
unknowns = dict(zip(names, data["unknowns"][:, -1]))


def fem(ax):
    t = mtri.Triangulation(*data["fem_points"].T, data["fem_tri"])
    ax.tripcolor(t, data["fem_u"], shading="gouraud", rasterized=True, **LOOK)
    ax.triplot(t, color="white", lw=0.25, alpha=0.6)


def fvm(ax):
    t = mtri.Triangulation(*data["fvm_points"].T, data["fvm_tri"])
    ax.tripcolor(t, facecolors=data["fvm_u"], edgecolors="white", linewidth=0.25, rasterized=True, **LOOK)


def fdm(ax, size=9.0):
    p = data["fdm_points"]
    ax.scatter(*p.T, c=data["fdm_u"], s=size, linewidths=0, rasterized=True, **LOOK)


def spectral(ax):
    g = data["sp_grid"]
    ax.imshow(data["sp_fine"].T, origin="lower", extent=(0, 1, 0, 1), interpolation="bilinear", **LOOK)
    nodes = np.unique(np.round(data["sp_nodes"][:, 0], 12))
    for c in nodes:  # the lines through the Chebyshev-Gauss-Lobatto nodes
        ax.plot([c, c], [g[0], g[-1]], color="white", lw=0.4, alpha=0.85)
        ax.plot([g[0], g[-1]], [c, c], color="white", lw=0.4, alpha=0.85)


DRAW = {"FEM": fem, "FDM": fdm, "FVM": fvm, "spectral": spectral}
TITLE = {
    "FEM": f"FEM:  P1 on {unknowns['FEM']} nodes",
    "FDM": f"FDM:  {unknowns['FDM']} node values",
    "FVM": f"FVM:  {unknowns['FVM']} cell averages",
    "spectral": f"spectral:  {int(np.sqrt(unknowns['spectral']))}$^2$ Chebyshev nodes",
}


def tidy(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_axis_off()


fig, axes = plt.subplots(2, 2, figsize=(6.4, 6.6), layout="none")
for ax, name in zip(axes.ravel(), names):
    DRAW[name](ax)
    tidy(ax)
    fs.label(ax, TITLE[name])
fig.subplots_adjust(left=0.02, right=0.88, top=0.95, bottom=0.02, wspace=0.06, hspace=0.12)
cax = fig.add_axes([0.9, 0.3, 0.018, 0.4])
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=LOOK["cmap"], norm=plt.Normalize(-1, 1)), cax=cax)
cb.outline.set_visible(False)
cb.ax.tick_params(length=0, pad=2, labelsize=8)
cb.set_ticks([-1, -0.5, 0, 0.5, 1])
cb.ax.set_title("$u$", fontsize=8, pad=4)
fs.save(fig, out / "poisson_2d.png", dpi=120)
Image.open(out / "poisson_2d.png").convert("RGB").quantize(colors=255).save(out / "poisson_2d.png", optimize=True)

fig = plt.figure(figsize=(6.4, 3.6), dpi=100)  # the card: the four side by side, edge to edge in height
w = 3.6 / 6.4 / 2  # each panel a quarter of the square, two rows
for k, name in enumerate(names):
    ax = fig.add_axes([0.5 - w + (k % 2) * w, 0.5 - (k // 2) * 0.5, w, 0.5])
    DRAW[name](ax) if name != "FDM" else fdm(ax, size=4.0)
    tidy(ax)
fs.save_card(fig, out / "poisson_2d_card.png")
