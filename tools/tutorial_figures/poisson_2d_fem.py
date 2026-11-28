"""Figure of the Poisson FEM tutorial: the computed field, with its level lines."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
tri = mtri.Triangulation(data["points"][:, 0], data["points"][:, 1], data["triangles"])
u = data["u"]
LOOK = dict(cmap="magma", contours=9, contour_color="white")

fig, ax = plt.subplots(figsize=(3.6, 3.0))
fs.field(ax, tri, u, **LOOK)
fs.label(ax, "$u_h$")
fs.save(fig, out / "poisson_2d_fem.png")

fig, ax = fs.card_axes()
fs.field(ax, tri, u, bar=False, scale=False, **LOOK)
ax.set_ylim(0.5 - 9 / 32, 0.5 + 9 / 32)  # a 16:9 crop of the middle
ax.set_aspect("auto")
fs.save_card(fig, out / "poisson_2d_fem_card.png")
