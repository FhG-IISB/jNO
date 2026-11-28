"""Figure of the 3-D equal-order cavity tutorial: speed on two planes through the cube, with streamlines.

Left: the plane y = 1/2 (the lid moves right along the top). Right: the plane z = 3/4, a quarter of the
height below the lid. Speed is |u| of the stabilised P1/P1 solution on a finer cube than the head-to-head
of the page; the streamlines follow the in-plane velocity components interpolated bilinearly between nodes.

    python cavity_3d_equal_order.py DATA.npz OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs
from matplotlib.tri import Triangulation

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
U, n = data["u"].astype(float), int(data["n"])  # U[ix, iy, iz, component]
g = np.linspace(0, 1, n + 1)
speed3 = np.linalg.norm(U, axis=-1)


def lattice_tri():
    """The (n+1)^2 plane lattice as triangles (two per square), so P1 values are drawn as they are."""
    a, b = np.meshgrid(g, g, indexing="ij")
    k = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    lo, hi = k[:-1, :-1].ravel(), k[1:, 1:].ravel()
    tris = np.concatenate([np.stack([lo, k[1:, :-1].ravel(), hi], 1), np.stack([lo, hi, k[:-1, 1:].ravel()], 1)])
    return Triangulation(a.ravel(), b.ravel(), tris)


tri = lattice_tri()
iy, iz = n // 2, int(round(0.75 * n))
# plane A: horizontal axis x, vertical axis z, (ux, uz); plane B: horizontal x, vertical y, (ux, uy)
planes = [
    (speed3[:, iy, :], U[:, iy, :, 0], U[:, iy, :, 2], "$y = 1/2$"),
    (speed3[:, :, iz], U[:, :, iz, 0], U[:, :, iz, 1], "$z = 3/4$"),
]
vmax = max(p[0].max() for p in planes)


def draw(ax, s, a, b, *, bar, scale, name=None):
    fs.field(ax, tri, s.ravel(), vmin=0.0, vmax=vmax, cmap="viridis", bar=bar, scale=scale)
    ax.streamplot(g, g, a.T, b.T, color="white", linewidth=0.55, density=0.5, arrowsize=0.0, broken_streamlines=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    if name:
        fs.label(ax, name)


fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.0))
for k, (ax, (s, a, b, name)) in enumerate(zip(axs, planes)):
    draw(ax, s, a, b, bar=(k == 1), scale=(0.2 if k == 0 else False), name=name)
fs.save(fig, out / "cavity_3d_equal_order.png", dpi=150)

fig, ax = fs.card_axes()
s, a, b, _ = planes[0]
ax.tripcolor(tri, s.ravel(), shading="gouraud", cmap="viridis", vmin=0.0, vmax=vmax)
ax.streamplot(g, g, a.T, b.T, color="white", linewidth=1.0, density=0.5, arrowsize=0.0, broken_streamlines=False)
ax.set_xlim(0, 1)
ax.set_ylim(1 - 9 / 16, 1.0)  # the 16:9 band under the lid
ax.set_aspect("auto")
fs.save_card(fig, out / "cavity_3d_equal_order_card.png")
