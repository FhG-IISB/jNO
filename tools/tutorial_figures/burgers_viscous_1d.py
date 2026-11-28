"""Figures of the viscous Burgers tutorial: the trained network's u(x, t) marching through time against the
manufactured solution (dashed), with the collocation points the RAD sampler left as a rug below.

The network is a continuous function of (x, t), so it is evaluated on a fine space-time grid after training.

    python burgers_viscous_1d.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
STEM = "burgers_viscous_1d"
x, t, u, exact, points = data["x"], data["t"], data["u"], data["exact"], data["points"]
order = np.argsort(x)


def frame(k, fig=None):
    fig = fig or plt.figure(figsize=(4.6, 3.0))
    fig.clf()
    ax = fig.add_subplot()
    ax.fill_between(x[order], 0, u[k][order], color=fs.ORANGE, alpha=0.18, lw=0)
    ax.plot(x[order], exact[k][order], **fs.REFERENCE, label="exact")
    ax.plot(x[order], u[k][order], color=fs.ORANGE, lw=1.6, label="network")
    ax.plot(points, np.full_like(points, -0.04), "|", color=fs.BLUE, ms=6, mew=0.6, label="collocation points")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.08, 1.05)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$u$")
    fs.legend(ax)
    fs.label(ax, f"t = {t[k]:.2f}", loc="upper right")
    return fig


fs.save(frame(len(t) // 2), out / f"{STEM}.png")

cfig, cax = fs.card_axes()
for j, k in enumerate(np.linspace(0, len(t) - 1, 4).astype(int)):
    cax.plot(x[order], exact[k][order], **{**fs.REFERENCE, "lw": 1.0})
    cax.plot(x[order], u[k][order], color=fs.CYCLE[j], lw=2.6, solid_capstyle="round")
cax.set_xlim(0, 1)
cax.set_ylim(-0.05, 1.1)
fs.save_card(cfig, out / f"{STEM}_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=140)
    fig = plt.figure(figsize=(4.6, 3.0))
    for k in range(len(t)):
        gif.add(frame(k, fig))
    gif.save(out / f"{STEM}.gif", hold_last=1.5, colors=255)
