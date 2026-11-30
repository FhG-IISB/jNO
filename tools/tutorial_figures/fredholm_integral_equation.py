"""Figures of the Fredholm tutorial: the network's u(x) during training against the exact solution sin(pi x).

python fredholm_integral_equation.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
STEM = "fredholm_integral_equation"
x, u, epochs = data["x"], data["u"], data["epochs"]
exact = np.sin(np.pi * x)
lo, hi = min(u.min(), 0.0), max(u.max(), 1.0)
pad = 0.05 * (hi - lo)


def panel():
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    ax.plot(x, exact, **fs.REFERENCE, label=r"exact $\sin\pi x$")
    line = ax.plot(x, u[0], color=fs.ORANGE, lw=1.6, label="network")[0]
    ax.set_xlim(0, 1)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$u$")
    fs.legend(ax)
    return fig, line, fs.label(ax, "", loc="upper right")


def show(k, line, tag):
    line.set_ydata(u[k])
    tag.set_text(f"epoch {epochs[k]}")


fig, line, tag = panel()
show(len(epochs) - 1, line, tag)

# card: the network at a few epochs, edge to edge, fading in
cfig, cax = fs.card_axes()
pick = [int(np.argmin(np.abs(epochs - e))) for e in (0, 30, 300, 1000, 3000, 10000, 50000)]
for j, k in enumerate(pick):
    cax.plot(x, u[k], color=fs.ORANGE, lw=2.4, alpha=0.25 + 0.75 * j / (len(pick) - 1), solid_capstyle="round")
cax.plot(x, exact, **{**fs.REFERENCE, "lw": 1.2})
cax.set_xlim(0, 1)
cax.set_ylim(lo - pad, hi + pad)
fs.save_card(cfig, out / f"{STEM}_card.png")

if make_gif:
    gif = fs.Gif(fps=22, dpi=140)
    for k in range(len(epochs)):
        show(k, line, tag)
        gif.add(fig)
    gif.save(out / f"{STEM}.gif", hold_last=1.5, colors=255)
plt.close(fig)
