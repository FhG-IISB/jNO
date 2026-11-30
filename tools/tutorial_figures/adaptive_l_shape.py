"""Figures of the adaptivity tutorial: the three ways to adapt, as the meshes (and enriched nodes) themselves.

Animation: h (the mesh gaining elements, one frame per refinement round), r (the same nodes moving, one frame per
descent iteration) and p (the nodes whose cover is switched on, one frame per enrichment round), side by side
on the coarse start; the rounds of h and p are spread over the iterations of r and each is held until its
next round. Still: the fine reference solution and the three final states. The bump's support (circle) and the
re-entrant corner (cross) are marked.

    python adaptive_l_shape.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
cx, cy, R, _ = data["bump"]
corner = data["corner"]
hp, hc, hn, hm = data["h_points"], data["h_cells"], data["h_n_points"], data["h_n_cells"]
ho, hco = np.concatenate([[0], np.cumsum(hn)]), np.concatenate([[0], np.cumsum(hm)])
r_pts, r_cells = data["r_points"], data["r_cells"]
p_pts, p_cells, p_masks = data["p_points"], data["p_cells"], data["p_masks"]
TEAL = "#0D9488"


def mesh_h(k):
    return hp[ho[k] : ho[k + 1]], hc[hco[k] : hco[k + 1]]


def marks(ax):
    ax.add_patch(plt.Circle((cx, cy), R, fill=False, ec=fs.BLUE, lw=0.7, alpha=0.8))
    ax.plot(*corner, "x", color=fs.VERMILLION, ms=5, mew=1.3)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    ax.set_axis_off()


def panel_h(ax, k):
    p, c = mesh_h(k)
    ax.triplot(mtri.Triangulation(p[:, 0], p[:, 1], c), color=fs.INK, lw=0.4)
    marks(ax)
    return f"h: add elements, {len(p)} nodes"


def panel_r(ax, k):
    ax.triplot(mtri.Triangulation(r_pts[k, :, 0], r_pts[k, :, 1], r_cells), color=TEAL, lw=0.45)
    marks(ax)
    return f"r: move the nodes, iteration {k}"


def panel_p(ax, k):
    ax.triplot(mtri.Triangulation(p_pts[:, 0], p_pts[:, 1], p_cells), color=fs.MUTED, lw=0.3, alpha=0.7)
    ax.scatter(p_pts[p_masks[k], 0], p_pts[p_masks[k], 1], s=7, color=fs.ORANGE, linewidths=0)
    marks(ax)
    return f"p: raise the order, {p_masks[k].mean():.0%} of nodes"


# the still: the reference solution and the three final states
fig, axes = plt.subplots(1, 4, figsize=(6.4, 1.9))
ref = mtri.Triangulation(data["ref_points"][:, 0], data["ref_points"][:, 1], data["ref_cells"])
fs.field(axes[0], ref, data["ref_u"], cmap="magma", bar=False, scale=0.25)
axes[0].plot(*corner, "x", color="white", ms=5, mew=1.3)
axes[0].set_xlim(-0.02, 1.02)
axes[0].set_ylim(-0.02, 1.02)
fs.label(axes[0], "reference $u$")
for ax, fn, k in (
    (axes[1], panel_h, len(hn) - 1),
    (axes[2], panel_r, len(r_pts) - 1),
    (axes[3], panel_p, len(p_masks) - 1),
):
    fs.label(ax, fn(ax, k))
fs.save(fig, out / "adaptive_l_shape.png")

fig, ax = fs.card_axes()
ax.triplot(mtri.Triangulation(*mesh_h(len(hn) - 1)[0].T, mesh_h(len(hn) - 1)[1]), color=fs.INK, lw=0.5)
ax.set_xlim(-0.1, 1.1)
ax.set_ylim(0.5 - 0.6 * 9 / 16 * 1.0, 0.5 + 0.6 * 9 / 16 * 1.0)
ax.set_xlim(0.5 - 0.6, 0.5 + 0.6)
ax.set_aspect("auto")
fs.save_card(fig, out / "adaptive_l_shape_card.png")

if make_gif:
    gif = fs.Gif(fps=8, dpi=100)
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.35))
    n, nh, npm = len(r_pts), len(hn), len(p_masks)
    for i in range(n):
        for a, fn, k in zip(
            axes, (panel_h, panel_r, panel_p), (round(i / (n - 1) * (nh - 1)), i, round(i / (n - 1) * (npm - 1)))
        ):
            a.clear()
            fs.label(a, fn(a, k))
        gif.add(fig)
    gif.save(out / "adaptive_l_shape.gif", hold_last=2.0, colors=255)
