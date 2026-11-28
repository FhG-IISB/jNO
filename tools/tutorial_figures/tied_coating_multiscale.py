"""Figures of the tied-coating tutorial: the computed temperature on both meshes, and the interface in close-up.

Left, the whole body (the coating is the sliver on top); right, a window on the interface with both meshes
drawn, so the two node layouts that the mortar tie joins can be seen. YlOrRd, one range for both panels.

    python tied_coating_multiscale.py DATA.npz OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
pts, cells, T = data["points"], data["cells"], data["T"]
L_SUB, L_FILM = data["geometry"]
tri = mtri.Triangulation(pts[:, 0], pts[:, 1], cells)
CMAP, ZOOM = "YlOrRd", (0.0, 0.4, 0.82, L_SUB + L_FILM)
rng = dict(vmin=0.0, vmax=0.1, cmap=CMAP)

fig = plt.figure(figsize=(6.4, 2.45))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 2.0], wspace=0.08)
a, b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
fs.field(a, tri, T, bar=False, scale=0.5, **rng)
a.axhline(L_SUB, color=fs.INK, lw=0.6)
x0, x1, y0, y1 = ZOOM
a.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=fs.INK, lw=0.5, ls=(0, (3, 2)))
fs.label(a, "temperature $T$")
fs.field(b, tri, T, unit="", scale=0.1, **rng)
b.triplot(tri, color=fs.INK, lw=0.3, alpha=0.55)
b.axhline(L_SUB, color=fs.INK, lw=0.9)
b.set_xlim(x0, x1)
b.set_ylim(y0, y1)
fs.label(b, "the interface, both meshes")
fs.save(fig, out / "tied_coating_multiscale.png")

fig, ax = fs.card_axes()
ax.tripcolor(tri, T, shading="gouraud", **rng)
ax.axhline(L_SUB, color=fs.INK, lw=0.8)
ax.set_xlim(0, 1)
ax.set_ylim(L_SUB + L_FILM - 9 / 16, L_SUB + L_FILM)
ax.set_aspect("auto")
fs.save_card(fig, out / "tied_coating_multiscale_card.png")
