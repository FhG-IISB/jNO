"""Figures of the coarse-spaces tutorial: the problem, and what each coarse space does to the CG error.

Still: the layered block (contrast 1e4) sagging under its own weight, displacement magnified, soft and stiff layers
in two tints, the clamp on the left and the 64 subdomains as thin outlines.

GIF: the CG error |u_k - u_ref| over the block during the iterations of three preconditioners one above the other,
on one shared log colour scale, the layers and the subdomain boundaries drawn faintly:
one-level Schwarz S, rigid-body coarse space Q >> S >> Q, GenEO G >> S >> G.

    python coarse_spaces_layered_elasticity.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import Patch, Rectangle

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
make_gif = "--gif" in sys.argv
fs.apply()
pts, cells, part = data["points"], data["cells"], data["part"]
u_ref, ks = data["u_ref"], data["ks"]
err, energy, iters = data["err_mag"], data["err_energy"], data["iterations"]
n_parts = int(data["n_parts"])
tri = mtri.Triangulation(pts[:, 0], pts[:, 1], cells)
LAYERS = (0.0, 0.25, 0.5, 0.75, 1.0)
SOFT = (1, 3)  # layers 1 and 3 are soft
STIFF_TINT, SOFT_TINT = "#BFCBD8", "#F3C98B"

# The clamped nodes carry an extra label (n_parts). The part of a triangle is the majority of its other nodes;
# the outline is every edge between two different parts.
cp = part[cells]
cp = np.where(cp == n_parts, np.sort(cp, axis=1)[:, :1], cp)
cell_part = np.where(cp[:, 1] == cp[:, 2], cp[:, 1], cp[:, 0])
edges = np.sort(np.concatenate([cells[:, [0, 1]], cells[:, [1, 2]], cells[:, [2, 0]]]), axis=1)
owner = np.tile(cell_part, 3)
order = np.lexsort((edges[:, 1], edges[:, 0]))
e_s, o_s = edges[order], owner[order]
shared = np.all(e_s[1:] == e_s[:-1], axis=1) & (o_s[1:] != o_s[:-1])
cut_edges = e_s[np.flatnonzero(shared)]
assert len(np.unique(cell_part)) == n_parts
layer_of_cell = np.digitize(pts[cells].mean(axis=1)[:, 1], LAYERS[1:-1])
is_soft = np.isin(layer_of_cell, SOFT).astype(float)


def outline(ax, xy):
    ax.add_collection(LineCollection(xy[cut_edges], colors=fs.INK, linewidths=0.3, alpha=0.3))


# ---- the still: the sagging block -------------------------------------------------------------------------
MAG = 4  # displacement magnification, stated in the page
moved = pts + MAG * u_ref
fig = plt.figure(figsize=(6.4, 2.75), layout=None)
ax = fig.add_axes([0.03, 0.02, 0.94, 0.96])
ax.tripcolor(
    mtri.Triangulation(moved[:, 0], moved[:, 1], cells),
    facecolors=is_soft,
    cmap=ListedColormap([STIFF_TINT, SOFT_TINT]),
    vmin=0,
    vmax=1,
    rasterized=True,
)
outline(ax, moved)
ax.plot([0, 4, 4, 0, 0], [0, 0, 1, 1, 0], color=fs.INK, lw=0.5, ls=(0, (3, 2)))  # the block before loading
ax.add_patch(Rectangle((-0.12, -0.05), 0.12, 1.1, fill=False, hatch="////", ec=fs.INK, lw=0.5))
ax.plot([0, 0], [0, 1], color=fs.INK, lw=1.2)
ax.set_aspect("equal")
ax.set_axis_off()
ax.set_xlim(-0.2, 4.1)
ax.set_ylim(moved[:, 1].min() - 0.08, 1.05)
ax.legend(
    handles=[
        Patch(fc=STIFF_TINT, ec="none", label="stiff layer, $E = 10^4$"),
        Patch(fc=SOFT_TINT, ec="none", label="soft layer, $E = 1$"),
        plt.Line2D([], [], color=fs.INK, lw=0.5, ls=(0, (3, 2)), label="block before loading"),
        plt.Line2D([], [], color=fs.INK, lw=0.4, alpha=0.5, label=f"{n_parts} subdomains"),
    ],
    loc="lower left",
    ncol=2,
    fontsize=7,
)
fs.label(ax, f"displacement $\\times${MAG}", loc="upper right")
fs.save(fig, out / "coarse_spaces_layered_elasticity.png")

# ---- the GIF: the error through the iterations --------------------------------------------------------------
LO, HI = -6.0, 0.0  # colour range: log10 of |error| / max |u_ref|
scale = np.log10(np.maximum(err / np.abs(u_ref).max(), 10**LO))
CMAP = "magma"
TITLES = (
    "one-level Schwarz   $S$",
    "rigid-body coarse space   $Q \\gg S \\gg Q$",
    "GenEO coarse space   $G \\gg S \\gg G$",
)


def sci(v):
    e = int(np.floor(np.log10(v)))
    m = int(round(v / 10**e))
    if m == 10:
        e, m = e + 1, 1
    return "1" if (m, e) == (1, 0) else f"{m}\\times10^{{{e}}}"


def frame(j):
    fig = plt.figure(figsize=(6.4, 5.8), layout=None)
    k = int(ks[j])
    for i in range(3):
        ax = fig.add_axes([0.03, 0.695 - 0.3 * i, 0.855, 0.2359])
        ax.tripcolor(tri, scale[i, j], shading="gouraud", cmap=CMAP, vmin=LO, vmax=HI, rasterized=True)
        outline(ax, pts)
        for y in LAYERS[1:-1]:
            ax.plot([0, 4], [y, y], color="white", lw=0.4, alpha=0.35, solid_capstyle="butt")
        ax.plot([0, 0], [0, 1], color=fs.INK, lw=1.2, clip_on=False)
        ax.set_xlim(0, 4)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_axis_off()
        for n, (y0, y1) in enumerate(zip(LAYERS[:-1], LAYERS[1:])):  # layer key: a strip of the two tints
            soft = n in SOFT
            ax.add_patch(
                Rectangle((4.04, y0), 0.07, y1 - y0, fc=SOFT_TINT if soft else STIFF_TINT, ec="none", clip_on=False)
            )
            ax.text(4.14, 0.5 * (y0 + y1), "soft" if soft else "stiff", fontsize=7, va="center", ha="left", color=fs.INK)
        ax.text(0.0, 1.04, TITLES[i], fontsize=9, ha="left", va="bottom", color=fs.INK)
        note = "converged" if k >= iters[i] else f"$\\|e\\|_A/\\|e_0\\|_A = {sci(energy[i, j] / energy[i, 0])}$"
        ax.text(4.0, 1.04, f"$k = {min(k, int(iters[i]))}$   {note}", fontsize=8, ha="right", va="bottom", color=fs.INK)
    cax = fig.add_axes([0.03, 0.05, 0.855, 0.014])
    cb = fig.colorbar(plt.cm.ScalarMappable(Normalize(LO, HI), CMAP), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    decades = range(int(LO), int(HI) + 1)
    cb.set_ticks(list(decades))
    cb.set_ticklabels([f"$10^{{{e}}}$" if e else "1" for e in decades])
    cb.ax.tick_params(length=0, pad=2, labelsize=7)
    cax.grid(False)
    fig.text(
        0.03, 0.008, "error $|u_k - u|$, relative to the largest displacement of the solution", fontsize=7, color=fs.INK
    )
    return fig


if make_gif:
    gif = fs.Gif(fps=10, dpi=100)
    for j in range(len(ks)):
        fig = frame(j)
        gif.add(fig)
        plt.close(fig)
    gif.save(out / "coarse_spaces_layered_elasticity.gif", hold_last=2.0)

# card: the three errors side by side at one iteration, a window of the block, edge to edge
j_card = int(np.argmin(np.abs(ks - 77)))
fig = plt.figure(figsize=fs.SIZE["card"], layout=None)
W, GAP, X0 = 1.0 / 3, 0.006, 1.5
for i in range(3):
    ax = fig.add_axes([i * W, 0, W - GAP, 1])
    ax.tripcolor(tri, scale[i, j_card], shading="gouraud", cmap=CMAP, vmin=LO, vmax=HI, rasterized=True)
    outline(ax, pts)
    ax.set_xlim(X0, X0 + (W - GAP) * 6.4 / 3.6)
    ax.set_ylim(0, 1)
    ax.set_aspect("auto")
    ax.set_axis_off()
fs.save_card(fig, out / "coarse_spaces_layered_elasticity_card.png")
