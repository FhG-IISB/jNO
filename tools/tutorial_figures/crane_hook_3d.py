"""Figures of the crane-hook tutorial: the hook as a lit 3-D surface coloured by the von Mises stress.

The surface is the boundary mesh of the solid, drawn deformed by the computed displacement times SCALE (named on
the page). The von Mises stress is derived from the computed P2 displacement (gradient at the vertices, averaged
over the tetrahedra around each vertex, see the tutorial) and interpolated linearly inside every surface triangle;
each triangle is split into SUB^2 smaller ones so the colours and the Lambert shade (smoothed vertex normals) vary
within it. Colour map plasma, range 0 to the 99.8th percentile (the clamp and the load patch are the extremes).

    python crane_hook_3d.py DATA.npz OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs
from matplotlib import cm
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

SCALE = 60.0  # displacement exaggeration, written on the page
SUB = 3  # each surface triangle is split into SUB x SUB
LIGHT = np.array([-0.35, -0.75, 0.55]) / np.linalg.norm([-0.35, -0.75, 0.55])

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
X, faces, tets, vm, U = data["points"], data["faces"], data["tets"], data["von_mises"], data["displacement"]
Xd = X + SCALE * U

# orient every boundary face outward: away from the centroid of the tetrahedron that owns it
key = lambda f: np.sort(f, axis=1)
owned = np.concatenate([tets[:, [1, 2, 3]], tets[:, [0, 2, 3]], tets[:, [0, 1, 3]], tets[:, [0, 1, 2]]])
owner = np.tile(np.arange(len(tets)), 4)
order = np.lexsort(key(owned).T[::-1])
sorted_keys = key(owned)[order]
fk = key(faces)
lo = np.searchsorted(np.rec.fromarrays(sorted_keys.T), np.rec.fromarrays(fk.T))
tet_of = owner[order][lo]
cen = X[tets[tet_of]].mean(1)
n = np.cross(X[faces[:, 1]] - X[faces[:, 0]], X[faces[:, 2]] - X[faces[:, 0]])
faces = np.where((np.einsum("ij,ij->i", n, X[faces[:, 0]] - cen) < 0)[:, None], faces[:, [0, 2, 1]], faces)

# smoothed vertex normals of the deformed surface
fn = np.cross(Xd[faces[:, 1]] - Xd[faces[:, 0]], Xd[faces[:, 2]] - Xd[faces[:, 0]])
vn = np.zeros_like(Xd)
for k in range(3):
    np.add.at(vn, faces[:, k], fn)
vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-300

# barycentric split of every face
bary = [(i / SUB, j / SUB) for i in range(SUB + 1) for j in range(SUB + 1 - i)]
idx = {b: m for m, b in enumerate([(i, j) for i in range(SUB + 1) for j in range(SUB + 1 - i)])}
cells = []
for i in range(SUB):
    for j in range(SUB - i):
        cells.append([(i, j), (i + 1, j), (i, j + 1)])
        if i + j < SUB - 1:
            cells.append([(i + 1, j), (i + 1, j + 1), (i, j + 1)])
W = np.array([[1 - a - b, a, b] for a, b in bary])  # (nb, 3) weights
sub = np.array([[idx[c] for c in cell] for cell in cells])  # (ns, 3) indices into the nb points


def build(sel):
    f = faces[sel]
    P = np.einsum("nb,fbd->fnd", W, Xd[f])  # (nf, nb, 3)
    Nn = np.einsum("nb,fbd->fnd", W, vn[f])
    Z = np.einsum("nb,fb->fn", W, vm[f])
    tri = P[:, sub].reshape(-1, 3, 3)
    nrm = Nn[:, sub].mean(2).reshape(-1, 3)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-300
    z = Z[:, sub].mean(2).reshape(-1)
    return tri, nrm, z


def render(sel, norm, ax):
    tri, nrm, z = build(sel)
    shade = 0.45 + 0.55 * np.clip(nrm @ LIGHT, 0, 1)
    col = cm.plasma(norm(z))[:, :3] * shade[:, None]
    ax.add_collection3d(Poly3DCollection(tri, facecolors=col, edgecolors=col, linewidths=0.25))


vmax = float(np.percentile(vm[np.unique(faces)], 99.8))
ticks, _, vmax = fs.value_range(vm, 0.0, vmax)
norm = Normalize(0.0, vmax)
box = np.array([Xd.min(0), Xd.max(0)])
mid, half = box.mean(0), (box[1] - box[0]) / 2


def scene(fig, rect, azim, elev):
    ax = fig.add_axes(rect, projection="3d")
    render(np.arange(len(faces)), norm, ax)
    ax.set_xlim(mid[0] - half[0], mid[0] + half[0])
    ax.set_ylim(mid[1] - half[0], mid[1] + half[0])
    ax.set_zlim(mid[2] - half[2], mid[2] + half[2])
    ax.set_box_aspect((half[0], half[0], half[2]))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    return ax


fig = plt.figure(figsize=(6.4, 4.6), layout=None)
scene(fig, [-0.05, -0.12, 0.95, 1.2], -62, 16)
holder = fig.add_axes([0.04, 0.1, 0.86, 0.78])  # carries the colour bar, as in the 2-D figures
holder.set_axis_off()
fs.colorbar(holder, cm.ScalarMappable(norm, "plasma"), ticks, title="MPa")
fs.label(holder, f"von Mises stress,  displacement $\\times${SCALE:g}")
fs.save(fig, out / "crane_hook_3d.png", dpi=150)

fig = plt.figure(figsize=fs.SIZE["card"], layout=None)
scene(fig, [-0.08, -0.2, 1.16, 1.4], -62, 16)
fs.save_card(fig, out / "crane_hook_3d_card.png")
