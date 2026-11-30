"""Figures of the Allen-Cahn tutorial: the trained network's field u(x, y, t) next to the exact shrinking front.

Both are drawn on the same fixed scale, PiYG from -1 to 1, on a fine space-time grid (the network is a continuous
function of x, y and t). The card shows the network at t = 0.5.

    python allen_cahn_2d.py DATA.npz OUT_DIR [--gif]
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
STEM = "allen_cahn_2d"
tri = mtri.Triangulation(data["x"], data["y"])
u, exact, t = data["u"].astype(float), data["exact"].astype(float), data["t"]
LOOK = dict(cmap="PiYG", vmin=-1.0, vmax=1.0, scale=False, bar=False)

fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.3))
ims = [fs.field(axes[0], tri, u[0], **LOOK), fs.field(axes[1], tri, exact[0], **LOOK)]
fs.scale_L(axes[0], 0.2)
fs.label(axes[0], "network")
fs.label(axes[1], "exact")
tag = fs.label(axes[1], "", loc="upper right")


def show(k):
    ims[0].set_array(u[k])
    ims[1].set_array(exact[k])
    tag.set_text(f"$t$ = {t[k]:.2f}")


cfig, cax = fs.card_axes()
fs.field(cax, tri, u[len(t) // 2], **LOOK)
cax.set_ylim(0.5 - 9 / 32, 0.5 + 9 / 32)
cax.set_aspect("auto")
fs.save_card(cfig, out / f"{STEM}_card.png")

if make_gif:
    gif = fs.Gif(fps=16, dpi=100)
    for k in range(len(t)):
        show(k)
        gif.add(fig)
    save_gif(gif, out / f"{STEM}.gif", "PiYG")
