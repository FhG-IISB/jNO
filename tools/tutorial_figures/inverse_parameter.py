"""Figures of the coefficient-recovery tutorial: the three coefficients walking to their true values
(each divided by its true value, so one axis serves all), and the fitted field settling onto the data.

    python inverse_parameter.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
it, path, truth = data["iterations"], data["path"], data["truth"]
rel = path / truth  # 1 = recovered
x = np.linspace(0.0, 1.0, 201)
basis = np.stack([np.sin(np.pi * x), np.cos(np.pi * x), x * (1 - x)])  # (3, nx)
fit = path @ basis  # (frames, nx)
target = truth @ basis
NAMES = ["$a$", "$b$", "$c$"]
SIZE = (fs.SIZE["full"][0], 2.5)


def build():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=SIZE, width_ratios=[1.15, 1])
    ax1.axhline(1.0, **fs.REFERENCE)
    ax1.set_xscale("log")
    ax1.set_xlim(1, it[-1])
    ax1.set_ylim(-0.05, 1.05 * max(1.0, rel.max()))
    ax1.set_xlabel("iteration")
    ax1.set_ylabel("coefficient / true value")
    lines1 = [fs.line(ax1, [], [], i, label=NAMES[i], markers=False) for i in range(3)]
    ax2.plot(x, target, **fs.REFERENCE, label="data")
    ax2.set_xlim(0, 1)
    lo, hi = min(fit.min(), target.min()), max(fit.max(), target.max())
    ax2.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    ax2.set_xlabel("$x$")
    ax2.set_ylabel("field")
    (line2,) = ax2.plot(x, fit[0], color=fs.ORANGE, label="fit")
    fs.legend(ax1)
    fs.legend(ax2)
    fs.tidy(fig)
    return fig, lines1, line2


def show(lines1, line2, k):
    for i, ln in enumerate(lines1):
        ln.set_data(it[1 : k + 1], rel[1 : k + 1, i])
    line2.set_ydata(fit[k])


fig, lines1, line2 = build()
show(lines1, line2, len(it) - 1)
fs.save(fig, out / "inverse_parameter.png")

fig, ax = fs.card_axes()  # the coefficient paths, edge to edge
ax.axhline(1.0, **fs.REFERENCE)
for i in range(3):
    ax.plot(np.log10(it[1:]), rel[1:, i], color=fs.CYCLE[i], lw=2.4, ls=fs.DASHES[i])
ax.set_xlim(0, np.log10(it[-1]))
ax.set_ylim(-0.08, 1.05 * max(1.0, rel.max()))
fs.save_card(fig, out / "inverse_parameter_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    fig, lines1, line2 = build()
    for k in range(1, len(it)):
        show(lines1, line2, k)
        gif.add(fig)
    gif.save(out / "inverse_parameter.gif", hold_last=1.5, colors=255)
