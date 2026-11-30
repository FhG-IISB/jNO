"""Figure of the 2-D Bayesian PINN tutorial: the field u (top row) and the source f (bottom row), each as the
truth with the sensor positions, the posterior mean and the posterior standard deviation.

Mean and truth share one colour scale; the spread has its own. The sensors are white dots with a dark rim.

    python bayesian_poisson_source_2d.py DATA.npz OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
STEM = "bayesian_poisson_source_2d"
nodes, sensors = data["nodes"], data["sensors"]
tri = mtri.Triangulation(nodes[:, 0], nodes[:, 1])


def dots(ax):
    ax.plot(sensors[:, 0], sensors[:, 1], "o", ms=3.4, mfc="white", mec=fs.INK, mew=0.7)


fig, axes = plt.subplots(2, 3, figsize=(6.4, 4.5))
rows = [
    ("u", data["u_true"], data["u_mean"], data["u_std"], dict(cmap="cividis")),
    ("f", data["f_true"], data["f_mean"], data["f_std"], dict(cmap="RdBu_r")),
]
for r, (name, truth, mean, std, look) in enumerate(rows):
    lo, hi = min(truth.min(), mean.min()), max(truth.max(), mean.max())
    v = max(abs(lo), abs(hi))
    shared = dict(vmin=-v, vmax=v) if name == "f" else dict(vmin=0.0, vmax=hi)
    fs.field(axes[r, 0], tri, truth, bar=False, scale=0.5 if r else False, **shared, **look)
    fs.field(axes[r, 1], tri, mean, bar=True, scale=False, **shared, **look)
    fs.field(axes[r, 2], tri, std, bar=True, scale=False, vmin=0.0, vmax=float(std.max()), cmap="magma")
    fs.label(axes[r, 0], f"true ${name}$")
    fs.label(axes[r, 1], f"posterior mean of ${name}$")
    fs.label(axes[r, 2], f"posterior std of ${name}$")
    for ax in (axes[r, 0], axes[r, 2]):
        dots(ax)
fs.save(fig, out / f"{STEM}.png", dpi=105)

fig, ax = fs.card_axes()
fs.field(ax, tri, data["u_std"], bar=False, scale=False, vmin=0.0, vmax=float(data["u_std"].max()), cmap="magma")
dots(ax)
ax.set_xlim(0, 1)
ax.set_ylim(0.5 - 9 / 32, 0.5 + 9 / 32)
ax.set_aspect("auto")
fs.save_card(fig, out / f"{STEM}_card.png")
