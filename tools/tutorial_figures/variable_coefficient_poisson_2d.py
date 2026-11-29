"""Figures of the variable-coefficient Poisson tutorial: the network's u(x, y) during training, next to the exact solution.

The field is the trained network evaluated on a fine regular mesh (the network is a continuous function), on
the exact solution's colour range. The still is the last frame; the dashed line is the diagonal where kappa jumps.

    python variable_coefficient_poisson_2d.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs


def save_gif(gif, path, cmap, hold_last=1.5):
    """fs.Gif.save with a fixed palette: the colormap's own ramp plus greys for the text, so a smooth field does not
    band (a palette fitted to the frames spends its entries on the dark regions)."""
    from PIL import Image

    ramp = (plt.get_cmap(cmap)(np.linspace(0, 1, 230))[:, :3] * 255).round()
    ink = np.array([0x1A, 0x20, 0x2C], float)
    greys = np.array([ink + (255 - ink) * w for w in np.linspace(0, 1, 25)]).round()
    pal = Image.new("P", (1, 1))
    pal.putpalette(np.concatenate([ramp, greys]).astype(np.uint8).ravel().tolist())
    q = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in gif.frames]
    ms = int(round(1000 / gif.fps))
    durations = [ms] * (len(q) - 1) + [int(1000 * hold_last)]
    q[0].save(path, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True, disposal=1)


data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
MAX_FRAMES = 60  # keeps the GIF under 2 MB
STEM = "variable_coefficient_poisson_2d"
tri = mtri.Triangulation(data["x"], data["y"])
u, epochs, exact = data["u"].astype(float), data["epochs"], data["exact"].astype(float)
V = fs.nice(float(np.abs(exact).max()))
LOOK = dict(cmap="viridis", vmin=-V * 0.4, vmax=V, scale=False, bar=False)

fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.3))
im = fs.field(axes[0], tri, u[0], **LOOK)
fs.field(axes[1], tri, exact, **LOOK)
for ax in axes:
    ax.plot([0, 1], [1, 0], color="white", lw=0.6, ls=(0, (3, 3)), alpha=0.8)
fs.scale_L(axes[0], 0.2)
fs.label(axes[1], "exact")
tag = fs.label(axes[0], "")


def show(k):
    im.set_array(u[k])
    tag.set_text(f"network, epoch {epochs[k]}")


show(len(epochs) - 1)

fig2, ax2 = fs.card_axes()
fs.field(ax2, tri, u[-1], **LOOK)
ax2.set_ylim(0.5 - 9 / 32, 0.5 + 9 / 32)
ax2.set_aspect("auto")
fs.save_card(fig2, out / f"{STEM}_card.png")

if make_gif:
    gif = fs.Gif(fps=22, dpi=100)
    for k in np.unique(np.linspace(0, len(epochs) - 1, MAX_FRAMES).round().astype(int)):
        show(k)
        gif.add(fig)
    save_gif(gif, out / f"{STEM}.gif", "viridis")
