"""Figures of the bimetallic strip: the strip curling as it is heated, true scale, coloured by the axial stress.

The axial stress sigma_xx = (lambda + 2 mu) eps_xx + lambda eps_yy - E alpha dT / (1 - nu) is derived from the
computed P2 displacement: its gradient is evaluated exactly at the three vertices of every triangle (one linear
map from the displacement to the vertex strains, applied to every frame), and the cell values are averaged to
the vertices layer by layer, because the stress jumps at the bonded interface. The strip is drawn at its
true displacement (factor 1). The colour is the stress in percent of the soft layer's modulus.

    python bimetallic_strip.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from scipy.spatial import cKDTree

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pts, vert, cells, U, t, dT = (data[k] for k in ("points", "vertices", "cells", "displacement", "t", "temperature"))
E1, E2, A1, A2, nu = data["material"]
L, T1, T2 = data["geometry"]
U = U.astype(float)

# P2 node of every vertex and every edge midpoint of every triangle
tree = cKDTree(pts)
V = cells
vn = tree.query(vert[V])[1]
edge_pairs = [(0, 1), (1, 2), (0, 2)]
mn = {e: tree.query(0.5 * (vert[V[:, e[0]]] + vert[V[:, e[1]]]))[1] for e in edge_pairs}
edge = lambda a, b: mn[(min(a, b), max(a, b))]
P = vert[V]
X, Y = P[..., 0], P[..., 1]
A2c = (X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (Y[:, 1] - Y[:, 0])
gl = (
    np.stack(
        [
            np.stack([Y[:, 1] - Y[:, 2], X[:, 2] - X[:, 1]], 1),
            np.stack([Y[:, 2] - Y[:, 0], X[:, 0] - X[:, 2]], 1),
            np.stack([Y[:, 0] - Y[:, 1], X[:, 1] - X[:, 0]], 1),
        ],
        1,
    )
    / A2c[:, None, None]
)
area = np.abs(A2c) / 2
layer1 = P[..., 1].mean(axis=1) > T2  # the top layer: stiff, expands little
E = np.where(layer1, E1, E2)[:, None]
alpha = np.where(layer1, A1, A2)[:, None]
lam, mu = E * nu / (1 - nu**2), E / (2 * (1 + nu))


def sigma_xx(Uk, dTk):
    """Axial stress at the vertices, averaged onto the vertices within each layer: (n_vert,) per layer."""
    s = np.zeros((len(V), 3))
    for k in range(3):
        g = np.zeros((len(V), 2, 2))  # g[cell, component, direction]: P2 gradient at vertex k
        for c in range(2):
            gg = 3 * Uk[vn[:, k], c][:, None] * gl[:, k]
            for i in range(3):
                if i != k:
                    gg = gg - Uk[vn[:, i], c][:, None] * gl[:, i] + 4 * Uk[edge(k, i), c][:, None] * gl[:, i]
            g[:, c] = gg
        exx, eyy = g[:, 0, 0], g[:, 1, 1]
        s[:, k] = ((lam[:, 0] + 2 * mu[:, 0]) * exx + lam[:, 0] * eyy - (E * alpha)[:, 0] * dTk / (1 - nu)) / E2 * 100.0
    out_ = []
    for sel in (layer1, ~layer1):
        w, a = np.zeros(len(vert)), np.zeros(len(vert))
        np.add.at(w, V[sel].ravel(), np.repeat(area[sel], 3))
        np.add.at(a, V[sel].ravel(), (s[sel] * area[sel, None]).ravel())
        out_.append(a / np.maximum(w, 1e-30))
    return out_


vd = U[:, tree.query(vert)[1]]  # displacement at the vertices of every frame
vmax = float(np.percentile(np.abs(np.concatenate(sigma_xx(U[-1], dT[-1]))), 99.0))
ylo, yhi = float((vert[:, 1] + vd[..., 1].min(axis=0)).min()), float((vert[:, 1] + vd[..., 1].max(axis=0)).max())
WIN = (-0.4, L + 0.4, ylo - 0.4, yhi + 0.4)
SIZE = (6.4, 6.4 * (WIN[3] - WIN[2]) / (WIN[1] - WIN[0]) + 0.45)
CMAP = "PRGn"


def draw(ax, k, *, bar=True, scale=1.0):
    s1, s2 = sigma_xx(U[k], dT[k])
    xy = vert + vd[k]
    for sel, s, last in ((layer1, s1, False), (~layer1, s2, True)):
        tri = mtri.Triangulation(xy[:, 0], xy[:, 1], V[sel])
        fs.field(ax, tri, s, vmin=-vmax, vmax=vmax, cmap=CMAP, bar=bar and last, scale=False)
    ax.set_xlim(WIN[0], WIN[1])
    ax.set_ylim(WIN[2], WIN[3])
    if scale:
        fs.scale_L(ax, scale)


fig, ax = plt.subplots(figsize=SIZE)
draw(ax, len(t) - 1)
fs.label(ax, rf"$\sigma_{{xx}}$ (% of $E_2$),  $\Delta T$ = {dT[-1]:.2f}, displacement $\times$1")
fs.save(fig, out / "bimetallic_strip.png")

fig, ax = fs.card_axes()
draw(ax, len(t) - 1, bar=False, scale=False)
x0, x1 = 0.0, L + 0.2
hh = (x1 - x0) * 9 / 32
yc = 0.5 * (ylo + yhi)
ax.set_xlim(x0, x1)
ax.set_ylim(yc - hh, yc + hh)
ax.set_aspect("auto")
fs.save_card(fig, out / "bimetallic_strip_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    fig, ax = plt.subplots(figsize=SIZE)
    for k in range(len(t)):
        ax.clear()
        for a in fig.axes[1:]:
            a.remove()
        draw(ax, k)
        fs.label(ax, rf"$\Delta T$ = {dT[k]:.2f}")
        gif.add(fig)
    gif.save(out / "bimetallic_strip.gif", hold_last=1.5, colors=255)
