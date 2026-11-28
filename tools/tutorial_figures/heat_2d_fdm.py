"""Figures of the transient-heat tutorial: the temperature field decaying, one colour scale throughout.

python heat_2d_fdm.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
p, u, t = data["points"], data["u"], data["t"]
tri = mtri.Triangulation(p[:, 0], p[:, 1], data["triangles"])
LOOK = dict(cmap="plasma", vmin=0.0, vmax=1.0)

fig, ax = plt.subplots(figsize=(3.6, 3.0))
fs.field(ax, tri, u[-1], **LOOK)
fs.label(ax, f"$u$,  t = {t[-1]:.2f}")
fs.save(fig, out / "heat_2d_fdm.png")

fig, ax = fs.card_axes()
k = int(np.argmin(np.abs(t - 0.1)))  # early enough that the bump is still bright
fs.field(ax, tri, u[k], bar=False, scale=False, **LOOK)
ax.set_ylim(0.5 - 9 / 32, 0.5 + 9 / 32)
ax.set_aspect("auto")
fs.save_card(fig, out / "heat_2d_fdm_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=130)
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    for k in np.linspace(0, len(t) - 1, 61).round().astype(int):  # 61 of the 101 saved steps (size budget)
        ax.clear()
        for a in fig.axes[1:]:
            a.remove()
        fs.field(ax, tri, u[k], **LOOK)
        fs.label(ax, f"t = {t[k]:.2f}")
        gif.add(fig)
    gif.save(out / "heat_2d_fdm.gif", hold_last=1.5, colors=255)
