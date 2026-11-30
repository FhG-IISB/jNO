"""Figure of the LES tutorial: the eddy viscosity of the three models in the lid-driven cavity.

The plane y = 1/2 of the cube, nu_t / nu of Smagorinsky, Vreman and WALE on one colour scale: the
projected nodal nu_t of the solve, drawn as the P1 field it is.

    python les_subgrid_3d.py DATA.npz OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs
from matplotlib.tri import Triangulation

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
n = int(data["n"])
g = np.linspace(0, 1, n + 1)
a, b = np.meshgrid(g, g, indexing="ij")
k = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
lo, hi = k[:-1, :-1].ravel(), k[1:, 1:].ravel()
tris = np.concatenate([np.stack([lo, k[1:, :-1].ravel(), hi], 1), np.stack([lo, hi, k[:-1, 1:].ravel()], 1)])
tri = Triangulation(a.ravel(), b.ravel(), tris)
names = [("smagorinsky", "Smagorinsky"), ("vreman", "Vreman"), ("wale", "WALE")]
slices = {m: data[m][:, n // 2, :] for m, _ in names}
vmax = max(s.max() for s in slices.values())

FW, FH, S, GAP = 6.4, 2.45, 1.8, 0.1  # inches: three square panels with room for the colour bar on the right
fig = plt.figure(figsize=(FW, FH), layout=None)
for i, (m, label) in enumerate(names):
    ax = fig.add_axes([(0.15 + i * (S + GAP)) / FW, 0.3 / FH, S / FW, S / FH])
    fs.field(ax, tri, slices[m].ravel(), vmin=0.0, vmax=vmax, cmap="plasma", bar=(i == 2), scale=(0.2 if i == 0 else False))
    fs.label(ax, label)
fs.save(fig, out / "les_subgrid_3d.png")

fig, ax = fs.card_axes()
ax.tripcolor(tri, slices["smagorinsky"].ravel(), shading="gouraud", cmap="plasma", vmin=0.0, vmax=vmax)
ax.set_xlim(0, 1)
ax.set_ylim(1 - 9 / 16, 1.0)  # the 16:9 band under the lid
ax.set_aspect("auto")
fs.save_card(fig, out / "les_subgrid_3d_card.png")
