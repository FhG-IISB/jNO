"""Figures of the Fokker-Planck tutorial: the network's density p(x, y) on the disc during training.

The density is the network evaluated on a fine mesh of the disc (the network is a continuous function), on the
exact Gaussian's colour range. Values below 0 are drawn in the lowest colour.

    python fokker_planck_2d.py DATA.npz OUT_DIR [--gif]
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
STEM = "fokker_planck_2d"
tri = mtri.Triangulation(data["x"], data["y"])
p, epochs = data["p"].astype(float), data["epochs"]
PEAK = float(data["exact"].max())  # 1/pi
LOOK = dict(cmap="magma", vmin=0.0, vmax=PEAK, scale=1.0)

fig, ax = plt.subplots(figsize=(3.6, 3.3))
im = fs.field(ax, tri, p[0], bar=False, **LOOK)
im.set_clim(0.0, PEAK)  # the bar ends at the Gaussian's peak, not at the next round number
fs.colorbar(ax, im, [0.0, 0.1, 0.2, 0.3])
tag = fs.label(ax, "")


def show(k):
    im.set_array(p[k])
    tag.set_text(f"epoch {epochs[k]}")


show(len(epochs) - 1)

cfig, cax = fs.card_axes()
fs.field(cax, tri, p[-1], bar=False, **{**LOOK, "scale": False})
cax.set_xlim(-2.4, 2.4)
cax.set_ylim(-2.4 * 9 / 16, 2.4 * 9 / 16)
cax.set_aspect("auto")
fs.save_card(cfig, out / f"{STEM}_card.png")

if make_gif:
    gif = fs.Gif(fps=22, dpi=150)
    for k in np.unique(np.linspace(0, len(epochs) - 1, MAX_FRAMES).round().astype(int)):
        show(k)
        gif.add(fig)
    save_gif(gif, out / f"{STEM}.gif", "magma")
plt.close(fig)
