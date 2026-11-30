"""Figures of the 1-D Laplace tutorial: the network's u(x) during training against the exact line u = x.

Top: u(x). Bottom: u - x, which is the whole of what the network still has to learn (the ansatz
carries the boundary values), on its own scale.

    python laplace_1d.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
x, u, epochs = data["x"], data["u"], data["epochs"]
dev = u - x  # (frames, points)
LIM = fs.nice(float(np.abs(dev).max()))


def panels():
    fig, (a, b) = plt.subplots(2, 1, figsize=(4.6, 3.2), sharex=True, height_ratios=[1, 1], layout="constrained")
    a.plot(x, x, **fs.REFERENCE, label="exact $u=x$")
    line = a.plot(x, u[0], color=fs.ORANGE, lw=1.4, label="network")[0]
    a.set_ylabel("$u$")
    a.set_ylim(0, 1)
    fs.legend(a)
    b.axhline(0, **fs.REFERENCE)
    dline = b.plot(x, dev[0] * 1e3, color=fs.ORANGE, lw=1.4)[0]
    b.set_ylim(-LIM * 1e3, LIM * 1e3)
    b.set_ylabel(r"$u-x$  ($\times10^{-3}$)")
    b.set_xlabel("$x$")
    b.set_xlim(0, 1)
    tag = fs.label(a, "", loc="upper right")
    return fig, line, dline, tag


def show(k, line, dline, tag):
    line.set_ydata(u[k])
    dline.set_ydata(dev[k] * 1e3)
    tag.set_text(f"epoch {epochs[k]}")


fig, line, dline, tag = panels()
show(len(epochs) - 1, line, dline, tag)
dline.remove()  # the still shows the correction at a few epochs instead of one
for j, e in enumerate((1, 30, 300, 5000)):
    k = int(np.argmin(np.abs(epochs - e)))
    fig.axes[1].plot(x, dev[k] * 1e3, color=fs.CYCLE[j], lw=1.2, ls=fs.DASHES[j], label=f"epoch {epochs[k]}")
fs.legend(fig.axes[1])
tag.set_text("")
fs.save(fig, out / "laplace_1d.png")

# card: u - x at a few epochs, the correction shrinking, edge to edge
fig, ax = fs.card_axes()
pick = [np.argmin(np.abs(epochs - e)) for e in (0, 10, 30, 100, 300, 1000, 5000)]
for j, k in enumerate(pick):
    ax.plot(x, dev[k], color=fs.ORANGE, lw=2.4, alpha=0.25 + 0.75 * j / (len(pick) - 1), solid_capstyle="round")
ax.axhline(0, **{**fs.REFERENCE, "lw": 1.2})
ax.set_xlim(0, 1)
m = float(np.abs(dev[pick[0]]).max())
ax.set_ylim(-1.15 * m, 1.15 * m)
fs.save_card(fig, out / "laplace_1d_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=140)
    fig, line, dline, tag = panels()
    for k in range(len(epochs)):
        show(k, line, dline, tag)
        gif.add(fig)
    gif.save(out / "laplace_1d.gif", hold_last=1.5, colors=255)
