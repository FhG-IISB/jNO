"""Figures of the Burgers shock tutorial: u(x, t) as the shock moves, against the exact step.

The filled area is the computed cell values; the thin dashed line is the exact solution, the step
u = 1 for x < x0 + t/2, 0 beyond (Rankine-Hugoniot).

    python burgers_shock_fvm.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
x, t, u, x0 = data["x"], data["t"], data["u"], float(data["x0"])
SIZE = (6.4, 2.5)


def exact(k):
    xs = x0 + 0.5 * t[k]
    return np.array([0.0, xs, xs, 1.0]), np.array([1.0, 1.0, 0.0, 0.0])


def setup():
    fig, ax = plt.subplots(figsize=SIZE)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.2)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$u$")
    ax.set_yticks([0, 0.5, 1.0])
    (ref,) = ax.plot(*exact(0), **fs.REFERENCE)
    (ln,) = ax.plot(x, u[0], color=fs.ORANGE, lw=1.4)
    fill = [ax.fill_between(x, 0, u[0], color=fs.ORANGE, alpha=0.18, lw=0)]
    tag = fs.label(ax, "")
    return fig, ax, ref, ln, fill, tag


def show(k, ax, ref, ln, fill, tag):
    ref.set_data(*exact(k))
    ln.set_ydata(u[k])
    fill[0].remove()
    fill[0] = ax.fill_between(x, 0, u[k], color=fs.ORANGE, alpha=0.18, lw=0)
    tag.set_text(f"$t = {t[k]:.2f}$")


fig, ax = fs.card_axes()
for k in np.linspace(0, len(t) - 1, 6).astype(int):
    ax.plot(x, u[k], color=fs.ORANGE, lw=2.4, alpha=0.3 + 0.7 * k / (len(t) - 1), solid_capstyle="round")
    ax.fill_between(x, 0, u[k], color=fs.ORANGE, alpha=0.06, lw=0)
ax.set_xlim(0, 1)
ax.set_ylim(-0.12, 1.15)
fs.save_card(fig, out / "burgers_shock_fvm_card.png")

if make_gif:
    gif = fs.Gif(fps=24, dpi=100)
    state = setup()
    for k in range(len(t)):
        show(k, *state[1:])
        gif.add(state[0])
    gif.save(out / "burgers_shock_fvm.gif", hold_last=1.5, colors=255)
