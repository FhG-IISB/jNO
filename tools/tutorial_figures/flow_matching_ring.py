"""Animation of the flow-matching tutorial: 2000 draws of the Gaussian prior carried along the trained velocity
field (100 Heun steps, one frame each) into the eight-mode ring. Every dot is a sample at that instant of the
march; the faint grey dots are the training data.

    python flow_matching_ring.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
path, ring = data["path"], data["data"]  # (steps + 1, samples, 2), (samples, 2)
TEAL, LIM = "#0D9488", 3.3
t = np.linspace(0.0, 1.0, len(path))


def frame():
    fig, ax = plt.subplots(figsize=(3.2, 3.2), layout=None)
    fig.subplots_adjust(0.02, 0.02, 0.98, 0.98)
    ax.scatter(ring[:, 0], ring[:, 1], s=1.0, color="#E2E8F0", alpha=1.0, linewidths=0)
    dots = ax.scatter(path[0, :, 0], path[0, :, 1], s=2.0, color=TEAL, alpha=1.0, linewidths=0)
    ax.set_xlim(-LIM, LIM)
    ax.set_ylim(-LIM, LIM)
    ax.set_aspect("equal")
    ax.set_axis_off()
    fs.scale_L(ax, 1.0, "")
    tag = ax.text(0.0, 1.0, "", transform=ax.transAxes, ha="left", va="top", fontsize=8, color=fs.INK)
    return fig, ax, dots, tag


fig, ax, dots, tag = frame()

card, cax = fs.card_axes()  # the ring with a few of the paths that built it
shown = path[:, ::25, :]
cax.plot(shown[..., 0], shown[..., 1], color=TEAL, lw=0.5, alpha=0.5)
cax.scatter(path[-1, :, 0], path[-1, :, 1], s=3.5, color=TEAL, alpha=0.7, linewidths=0)
cax.set_xlim(-2.9 * 16 / 9, 2.9 * 16 / 9)
cax.set_ylim(-2.9, 2.9)
cax.set_aspect("auto")
fs.save_card(card, out / "flow_matching_ring_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=200)
    for i in range(len(path)):
        dots.set_offsets(path[i])
        tag.set_text(f"$t$ = {t[i]:.2f}")
        gif.add(fig)
    gif.save(out / "flow_matching_ring.gif", hold_last=1.5, colors=255)
