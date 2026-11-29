"""Figures of the optimiser-comparison tutorial: the network's u(x, y) under four optimisers, from one initialisation.

The still is the exact solution and the four trained fields on one scale; the animation is the four fields
during training (a snapshot every CHUNK steps), on the same scale. The dashed circle is the exact layer, r = 0.3.

    python optimizer_comparison_2d.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
STEM, CMAP = "optimizer_comparison_2d", "BuGn"
tri = mtri.Triangulation(data["x"], data["y"])
names, frames, exact, steps = list(data["names"]), data["frames"].astype(float), data["exact"], data["steps"]
LO, HI = np.floor(exact.min() * 20) / 20, np.ceil(exact.max() * 20) / 20  # round to 0.05
LOOK = dict(cmap=CMAP, vmin=LO, vmax=HI, bar=False, scale=False)
θ = np.linspace(0, 2 * np.pi, 200)
RING = (0.5 + 0.3 * np.cos(θ), 0.5 + 0.3 * np.sin(θ))


def ring(ax):
    ax.plot(*RING, color=fs.INK, lw=0.5, ls=(0, (3, 3)), alpha=0.7)


def bar(fig, ax, im):
    cax = ax.inset_axes([0.12, 0.45, 0.76, 0.06])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[LO, HI])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, pad=2)
    for t in cb.ax.get_xticklabels():
        t.set_fontstyle("italic")


fig, axes = plt.subplots(2, 3, figsize=(6.4, 4.4))
panels = [("exact", exact)] + [(n, frames[i, -1]) for i, n in enumerate(names)]
for ax, (name, z) in zip(axes.ravel(), panels):
    im = fs.field(ax, tri, z, **LOOK)
    ring(ax)
    fs.label(ax, name)
fs.scale_L(axes[0, 0], 0.5)
last = axes.ravel()[-1]
last.set_axis_off()
bar(fig, last, im)
fs.save(fig, out / f"{STEM}.png", dpi=150)

fig, ax = fs.card_axes()
fs.field(ax, tri, frames[names.index("Adam, then SSBroyden"), -1], **LOOK)
ring(ax)
ax.set_ylim(0.5 - 9 / 32, 0.5 + 9 / 32)
ax.set_aspect("auto")
fs.save_card(fig, out / f"{STEM}_card.png")

if make_gif:
    fig, axes = plt.subplots(2, 2, figsize=(4.4, 4.5))
    ims, tags = [], []
    for ax, name, z in zip(axes.ravel(), names, frames[:, 0]):
        ims.append(fs.field(ax, tri, z, **LOOK))
        ring(ax)
        tags.append(fs.label(ax, name))
    fs.scale_L(axes[1, 0], 0.5)
    gif = fs.Gif(fps=12, dpi=112)
    for k in range(frames.shape[1]):
        for im, z in zip(ims, frames[:, k]):
            im.set_array(z)
        for tag, name in zip(tags, names):
            tag.set_text(f"{name}, step {steps[k]}")
        gif.add(fig)
    gif.save(out / f"{STEM}.gif", hold_last=2.0, colors=128)
plt.close("all")
