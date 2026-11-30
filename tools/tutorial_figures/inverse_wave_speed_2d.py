"""Figures of the wave-speed tutorial: the membrane at one instant, as observed (true speed) and as computed
with the speed recovered so far, and the receiver's seismogram, observed against the recovered one.

    python inverse_wave_speed_2d.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pts, cells, t, c2, c2_true = data["points"], data["triangles"], data["t"], data["c2"], float(data["c2_true"])
field, rx = data["field"], int(data["receiver"])  # field[k, step, node]: the wave at the k-th recovered speed
tri = mtri.Triangulation(pts[:, 0], pts[:, 1], cells)
obs = field[-1]  # at convergence: the observed wave
snap = int(np.argmin(np.abs(t - 0.5)))  # the instant drawn: where a wrong speed shows most
LOOK = dict(cmap="PuOr", vmin=-1.0, vmax=1.0, scale=0.5)
SIZE = (fs.SIZE["full"][0], 2.55)


def build(start=False):
    fig = plt.figure(figsize=SIZE)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.5], wspace=0.12)
    ax = [fig.add_subplot(gs[0, i]) for i in range(3)]
    fs.field(ax[0], tri, field_true, bar=False, **LOOK)
    fs.label(ax[0], f"observed,  $c^2$ = {c2_true:g}")
    ax[2].plot(t, obs[:, rx], **fs.REFERENCE, zorder=5, label="observed")
    if start:
        ax[2].plot(t, field[0, :, rx], color=fs.MUTED, lw=0.9, label=f"start,  $c^2$ = {c2[0]:g}")
    ax[2].axvline(t[snap], color=fs.MUTED, lw=0.6)
    ax[2].set_xlim(t[0], t[-1])
    ax[2].set_ylim(-1.05, 1.05)
    ax[2].set_xlabel("time")
    ax[2].set_ylabel("receiver displacement")
    (line,) = ax[2].plot(t, obs[:, rx], color=fs.ORANGE, label="recovered")
    fs.legend(ax[2])
    fs.tidy(fig)
    return fig, ax, line


def show(fig, ax, line, k):
    ax[1].clear()
    for a in fig.axes[3:]:
        a.remove()
    fs.field(ax[1], tri, field[k, snap], **LOOK)
    fs.label(ax[1], f"$c^2$ = {c2[k]:.3f}")
    line.set_ydata(field[k, :, rx])


field_true = obs[snap]
fig, ax, line = build(start=True)
show(fig, ax, line, len(c2) - 1)
fs.save(fig, out / "inverse_wave_speed_2d.png")

fig, a = fs.card_axes()  # the wave at the wrong start, edge to edge
fs.field(a, tri, field[0, snap], bar=False, **{**LOOK, "scale": False})
a.set_ylim(0.5 - 9 / 32, 0.5 + 9 / 32)
a.set_aspect("auto")
fs.save_card(fig, out / "inverse_wave_speed_2d_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    fig, ax, line = build()
    for k in range(len(c2)):
        show(fig, ax, line, k)
        gif.add(fig)
    gif.save(out / "inverse_wave_speed_2d.gif", hold_last=1.5, colors=255)
