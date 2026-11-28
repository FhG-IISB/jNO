"""Figures of the cantilever tutorial: the deformed beam coloured by the von Mises stress.

The von Mises stress is derived from the computed P2 displacement: its gradient is evaluated exactly at the
three vertices of every triangle, sigma = lambda tr(eps) I + 2 mu eps (plane stress), and the cell values
are averaged to the vertices with the cell areas as weights. The beam is drawn deformed (displacement
exaggerated by FACTOR, named on the page) on the exact vertex positions; the undeformed outline is the
thin grey line. The colour scale ends at the 99.5th percentile, so the singular clamped corners saturate.

    python linear_elasticity_cantilever.py DATA.npz OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from scipy.spatial import cKDTree

FACTOR = 5.0  # displacement exaggeration, written on the page

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
pts, cells, vert, U = data["points"], data["cells"], data["vertices"], data["displacement"]
E, nu = data["material"]
L, H = data["geometry"]
lam, mu = E * nu / (1 - nu**2), E / (2 * (1 + nu))

# P2 node of every vertex and every edge midpoint of every triangle
tree = cKDTree(pts)
V = cells  # (nc, 3) vertex ids in `vert`
vn = tree.query(vert[V])[1]  # (nc, 3) P2 node of vertex k
mid = {(0, 1): 0, (1, 2): 1, (0, 2): 2}
mn = {e: tree.query(0.5 * (vert[V[:, e[0]]] + vert[V[:, e[1]]]))[1] for e in mid}
assert tree.query(vert[V[:, 0]])[0].max() < 1e-9

P = vert[V]
X, Y = P[..., 0], P[..., 1]
A2 = (X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (Y[:, 1] - Y[:, 0])
gl = (
    np.stack(  # gradients of the three P1 barycentric functions, (nc, 3, 2)
        [
            np.stack([Y[:, 1] - Y[:, 2], X[:, 2] - X[:, 1]], 1),
            np.stack([Y[:, 2] - Y[:, 0], X[:, 0] - X[:, 2]], 1),
            np.stack([Y[:, 0] - Y[:, 1], X[:, 1] - X[:, 0]], 1),
        ],
        1,
    )
    / A2[:, None, None]
)
edge = lambda a, b: mn[(min(a, b), max(a, b))]  # noqa: E731

# svm[c, k]: von Mises stress of cell c at its vertex k
svm = np.zeros((len(V), 3))
for k in range(3):
    # grad u at vertex k of a P2 field: 3 u_k grad(l_k) - sum_{i!=k} u_i grad(l_i) + 4 sum_{j!=k} u_kj grad(l_j)
    G = np.zeros((len(V), 2, 2))  # G[c, comp, direction]
    for comp in range(2):
        g = 3 * U[vn[:, k], comp][:, None] * gl[:, k]
        for i in range(3):
            if i != k:
                g = g - U[vn[:, i], comp][:, None] * gl[:, i] + 4 * U[edge(k, i), comp][:, None] * gl[:, i]
        G[:, comp] = g
    exx, eyy, exy = G[:, 0, 0], G[:, 1, 1], 0.5 * (G[:, 0, 1] + G[:, 1, 0])
    tr = exx + eyy
    sxx, syy, sxy = lam * tr + 2 * mu * exx, lam * tr + 2 * mu * eyy, 2 * mu * exy
    svm[:, k] = np.sqrt(sxx**2 - sxx * syy + syy**2 + 3 * sxy**2)
area = np.abs(A2) / 2
w = np.zeros(len(vert))
s = np.zeros(len(vert))
np.add.at(w, V.ravel(), np.repeat(area, 3))
np.add.at(s, V.ravel(), (svm * area[:, None]).ravel())
s /= w
vmax = float(np.percentile(s, 99.5))

Ud = U[tree.query(vert)[1]]  # displacement at the vertices
tri_ref = mtri.Triangulation(vert[:, 0], vert[:, 1], cells)
tri_def = mtri.Triangulation(vert[:, 0] + FACTOR * Ud[:, 0], vert[:, 1] + FACTOR * Ud[:, 1], cells)
outline = np.array([[0, 0], [L, 0], [L, H], [0, H], [0, 0]])


def draw(ax, *, bar=True, scale=1.0):
    fs.field(ax, tri_def, s, vmin=0.0, vmax=vmax, cmap="plasma", bar=bar, scale=scale, unit="")
    ax.plot(*outline.T, color=fs.MUTED, lw=0.5, zorder=4)


fig, ax = plt.subplots(figsize=(6.4, 2.45))
draw(ax)
ax.texts[-1].set_text("1")
fs.label(ax, f"von Mises stress,  displacement $\\times${FACTOR:g}")
fs.save(fig, out / "linear_elasticity_cantilever.png")

# gallery card: the root half of the beam, edge to edge
fig, ax = fs.card_axes()
fs.field(ax, tri_def, s, vmin=0.0, vmax=vmax, cmap="plasma", bar=False, scale=False)
x0, x1 = -0.15, 5.0
sel = (tri_def.x > x0) & (tri_def.x < x1)
yc = 0.5 * (tri_def.y[sel].min() + tri_def.y[sel].max())
hh = (x1 - x0) * 9 / 32
ax.set_xlim(x0, x1)
ax.set_ylim(yc - hh, yc + hh)
ax.set_aspect("auto")
fs.save_card(fig, out / "linear_elasticity_cantilever_card.png")
