"""Figures of the viscous Burgers tutorial: the network's u(x, t) on the space-time rectangle with the collocation
points drawn on top, for four point strategies (fixed, RAD, RAR-D, R3) from the same initialisation.

The still shows each final network next to its error against the Cole-Hopf solution; the animation shows the
network and the points every 250 epochs of the training. x runs to the right and t upward, as in a space-time
diagram: the shock is the steep line at x = 0 that appears for t above about 0.3.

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
names = [str(n) for n in data["names"]]
x, t, exact, epochs = data["x"], data["t"], data["exact"], data["epochs"]
fields, points = data["fields"], data["points"].astype(float)
EXTENT = (x[0], x[-1], t[0], t[-1])
LOOK = dict(cmap="RdBu_r", vmin=-1.0, vmax=1.0)
DOTS = dict(s=0.9, c=fs.INK, alpha=0.55, lw=0, rasterized=True)


def panel(ax, k, f, name, *, bar=False, scale=False):
    """The network at snapshot f of strategy k with the points of that moment; returns the image and the dots."""
    im = fs.grid_field(ax, fields[k, f], EXTENT, bar=bar, scale=0.5 if scale else False, **LOOK)
    dots = ax.scatter(points[k, f, :, 0], points[k, f, :, 1], **DOTS)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(t[0], t[-1])
    fs.label(ax, name, loc="upper left")
    return [im, dots]


# ---- the still: final network + points, and the error, per strategy ----
fig, axes = plt.subplots(len(names), 2, figsize=(6.4, 6.3), gridspec_kw=dict(wspace=0.12, hspace=0.12))
for k, name in enumerate(names):
    panel(axes[k, 0], k, -1, name, bar=k == 0, scale=False)
    err = np.abs(fields[k, -1] - exact)
    fs.grid_field(axes[k, 1], err, EXTENT, cmap="magma_r", vmin=0.0, vmax=0.5, bar=k == 0, scale=False)
    fs.label(axes[k, 1], "|u - exact|")
fs.save(fig, out / f"{STEM}.png", dpi=100)
plt.close(fig)

# ---- the card: RAD's final network with its points, 16:9 ----
k = names.index("RAD")
cfig, cax = fs.card_axes()
cax.imshow(fields[k, -1], extent=EXTENT, origin="lower", aspect="auto", rasterized=True, **LOOK)
cax.scatter(points[k, -1, :, 0], points[k, -1, :, 1], **{**DOTS, "s": 2.0})
w = 0.5 * (EXTENT[3] - EXTENT[2]) * 16 / 9  # crop the 2:1 rectangle to 16:9 around x = 0
cax.set_xlim(-w, w)
cax.set_ylim(t[0], t[-1])
fs.save_card(cfig, out / f"{STEM}_card.png")

# ---- the animation: one column per strategy, the network and its points above, the error below ----
if make_gif:
    n = len(names)
    fig, axes = plt.subplots(
        2, n, figsize=(8.8, 3.9), gridspec_kw=dict(wspace=0.04, hspace=0.05, right=0.93, left=0.01, top=0.99, bottom=0.01)
    )
    shown = []
    for k in range(n):
        shown.append(panel(axes[0, k], k, 0, names[k], bar=k == n - 1, scale=False))
        err = fs.grid_field(
            axes[1, k],
            np.abs(fields[k, 0] - exact),
            EXTENT,
            cmap="magma_r",
            vmin=0.0,
            vmax=0.5,
            bar=k == n - 1,
            scale=False,
        )
        fs.label(axes[1, k], "|u - exact|")
        shown[-1] += (err,)
        for ax in axes[:, k]:
            ax.set_aspect("auto")
    tag = axes[1, 0].text(0.04, 0.04, "", transform=axes[1, 0].transAxes, fontsize=7, color=fs.INK)
    gif = fs.Gif(fps=12, dpi=80)
    for f in range(0, len(epochs), 2):  # every 500 epochs (the size budget)
        for k, (im, dots, err) in enumerate(shown):
            im.set_array(fields[k, f])
            dots.set_offsets(points[k, f])
            err.set_array(np.abs(fields[k, f] - exact))
        tag.set_text(f"epoch {epochs[f]}")
        gif.add(fig)
    gif.save(out / f"{STEM}.gif", hold_last=2.0, colors=255)
    print(f"gif: {len(gif.frames)} frames")
    plt.close(fig)
