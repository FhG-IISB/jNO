"""Figure of the coarse-spaces tutorial: the 64 subdomains of the layered block, and one GenEO mode.

Top: the block cut into its 64 METIS subdomains (one flat colour each) with the three layer interfaces as black
lines; the subdomains ignore the layers. Bottom: the magnitude of the last GenEO vector the subdomain with the most
vectors keeps, at contrast 1e4. It lives on that one subdomain, which straddles the soft layers, and is the
sliding motion that the rigid-body modes cannot represent.

    python coarse_spaces_layered_elasticity.py DATA.npz OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
pts, part, p = data["points"], data["part"], int(data["n_parts"])
Z, counts = data["geneo_dense"], data["geneo_counts"]
tri = mtri.Triangulation(pts[:, 0], pts[:, 1])  # the nodes are the mesh's; Delaunay re-joins them
ids = (np.arange(part.max() + 1) * 7) % 20  # neighbouring subdomains rarely share a colour
cell_part = part[tri.triangles[:, 0]]
k = int(np.argmax(counts))  # the subdomain with the most vectors (counts is indexed like part)
col = int(np.cumsum(counts)[k] - 1)  # its last kept vector (the highest eigenvalue below tau)
mode = Z[:, col].reshape(-1, 2)
mag = np.hypot(mode[:, 0], mode[:, 1])
assert counts.sum() == Z.shape[1] and mag.max() > 0


def layers(ax):
    for y in (0.25, 0.5, 0.75):
        ax.plot([pts[:, 0].min(), pts[:, 0].max()], [y, y], color=fs.INK, lw=0.5)


c = np.array([pts[part == k, 0].mean(), pts[part == k, 1].mean()])
HALF = 0.5  # half height of the zoom window, the block's height; the window is 16:9
c[0] = np.clip(c[0], pts[:, 0].min() + HALF * 16 / 9, pts[:, 0].max() - HALF * 16 / 9)
c[1] = 0.5 * (pts[:, 1].min() + pts[:, 1].max())
fig = plt.figure(figsize=(6.4, 4.6))
a0 = fig.add_axes([0.02, 0.62, 0.96, 0.36])
a1 = fig.add_axes([0.1, 0.02, 0.62, 0.52])
a0.tripcolor(tri, facecolors=ids[cell_part], cmap="tab20", vmin=0, vmax=19, rasterized=True)
layers(a0)
a0.set_aspect("equal")
a0.set_axis_off()
a0.add_patch(plt.Rectangle((c[0] - HALF * 16 / 9, c[1] - HALF), HALF * 32 / 9, 2 * HALF, fill=False, ec=fs.INK, lw=1.0))
fs.field(a1, tri, mag, cmap="viridis", vmin=0, bar=True, scale=0.5)
layers(a1)
a1.set_xlim(c[0] - HALF * 16 / 9, c[0] + HALF * 16 / 9)
a1.set_ylim(c[1] - HALF, c[1] + HALF)
fs.save(fig, out / "coarse_spaces_layered_elasticity.png")

# card: the mode, cropped on its subdomain
fig, ax = fs.card_axes()
fs.field(ax, tri, mag, cmap="viridis", vmin=0, bar=False, scale=False)
ax.set_aspect("auto")
ax.set_xlim(c[0] - HALF * 16 / 9, c[0] + HALF * 16 / 9)
ax.set_ylim(c[1] - HALF, c[1] + HALF)
fs.save_card(fig, out / "coarse_spaces_layered_elasticity_card.png")
