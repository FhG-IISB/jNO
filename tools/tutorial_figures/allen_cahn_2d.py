"""Figures of the Allen-Cahn tutorial: the trained network's field u(x, y, t) over time, t = 0 to 1.

The network is evaluated on a fine space-time grid (it is a continuous function of x, y and t). The colours are the
green half of PiYG, from 0 to 1, fixed for every frame. The card shows t = 0.

    python allen_cahn_2d.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from matplotlib.colors import ListedColormap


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
STEM, MAX_FRAMES = "allen_cahn_2d", 40
tri = mtri.Triangulation(data["x"], data["y"])
u, t = data["u"].astype(float), data["t"]
LOOK = dict(cmap=ListedColormap(plt.get_cmap("PiYG")(np.linspace(0.5, 1.0, 256))), vmin=0.0, vmax=1.0, scale=0.2)

fig, ax = plt.subplots(figsize=(3.6, 3.3))
im = fs.field(ax, tri, u[0], **LOOK)
tag = fs.label(ax, "")


def show(k):
    im.set_array(u[k])
    tag.set_text(f"$t$ = {t[k]:.2f}")


show(0)
cfig, cax = fs.card_axes()
fs.field(cax, tri, u[0], bar=False, **{**LOOK, "scale": False})
cax.set_ylim(0.5 - 9 / 32, 0.5 + 9 / 32)
cax.set_aspect("auto")
fs.save_card(cfig, out / f"{STEM}_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=150)
    for k in np.unique(np.linspace(0, len(t) - 1, MAX_FRAMES).round().astype(int)):
        show(k)
        gif.add(fig)
    save_gif(gif, out / f"{STEM}.gif", LOOK["cmap"])
plt.close(fig)
