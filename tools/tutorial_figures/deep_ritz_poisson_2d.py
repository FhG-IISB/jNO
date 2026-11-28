"""Figures of the deep_ritz_poisson_2d tutorial: the network's u(x, y) during training.

The field is the trained network evaluated on a fine regular mesh (the network is a continuous function),
drawn on the exact solution's colour range. The still is the last frame.

    python deep_ritz_poisson_2d.py DATA.npz OUT_DIR [--gif]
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
STEM = "deep_ritz_poisson_2d"
tri = mtri.Triangulation(data["x"], data["y"])
u, epochs = data["u"].astype(float), data["epochs"]
LOOK = dict(cmap="inferno", vmin=0.0, vmax=float(data["exact"].max()), scale=0.2)

fig, ax = plt.subplots(figsize=(3.6, 3.3))
im = fs.field(ax, tri, u[0], bar=False, **LOOK)
im.set_clim(0.0, LOOK["vmax"])  # the bar ends at the exact solution's peak, not at the next round number
step = fs.nice(LOOK["vmax"] / 4)
fs.colorbar(ax, im, list(np.arange(0.0, LOOK["vmax"] + 1e-12, step)))
tag = fs.label(ax, "")


def show(k):
    im.set_array(u[k])
    tag.set_text(f"epoch {epochs[k]}")


show(len(epochs) - 1)

fig2, ax2 = fs.card_axes()
fs.field(ax2, tri, u[-1], bar=False, **{**LOOK, "scale": False})
ax2.set_ylim(0.5 - 9 / 32, 0.5 + 9 / 32)
ax2.set_aspect("auto")
fs.save_card(fig2, out / f"{STEM}_card.png")

if make_gif:
    gif = fs.Gif(fps=22, dpi=150)
    for k in np.unique(np.linspace(0, len(epochs) - 1, MAX_FRAMES).round().astype(int)):
        show(k)
        gif.add(fig)
    save_gif(gif, out / f"{STEM}.gif", "inferno")
plt.close(fig)
