"""Figures of the H^-1 residual-loss tutorial: the exact solution and the networks trained on r.mse and on
r.norm("H-1")**2, over the Adam steps, on one colour scale. The networks are evaluated on a fine lattice (they are
continuous functions).

    python h_minus_1_residual_loss.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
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
STEM, MAX_FRAMES = "h_minus_1_residual_loss", 60
n = int(round(np.sqrt(data["x"].size)))
order = np.lexsort((data["x"], data["y"]))  # rows = y, columns = x


def grid(a):
    return np.asarray(a, float)[..., order].reshape(*np.shape(a)[:-1], n, n)


exact, mse, h1, epochs = grid(data["exact"]), grid(data["mse"]), grid(data["h1"]), data["epochs"]
v = fs.nice(float(np.abs(exact).max()))
LOOK = dict(cmap="cividis", vmin=-v, vmax=v, scale=0.2)
EXT = (0, 1, 0, 1)

fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.35))
fs.grid_field(axes[0], exact, EXT, bar=False, **LOOK)
fs.label(axes[0], "exact")
im_m = fs.grid_field(axes[1], mse[0], EXT, bar=False, **{**LOOK, "scale": False})
fs.label(axes[1], r"loss $r$.mse")
im_h = fs.grid_field(axes[2], h1[0], EXT, **{**LOOK, "scale": False})
fs.label(axes[2], r"loss $\|r\|^2_{H^{-1}}$")
tag = fig.text(0.995, 0.985, "", ha="right", va="top", fontsize=8)


def show(k):
    im_m.set_data(mse[k])
    im_h.set_data(h1[k])
    tag.set_text(f"step {epochs[k]}")


show(len(epochs) - 1)

cfig, cax = fs.card_axes()
fs.grid_field(cax, h1[-1], EXT, bar=False, **{**LOOK, "scale": False})
cax.set_ylim(0.5 - 9 / 32, 0.5 + 9 / 32)
cax.set_aspect("auto")
fs.save_card(cfig, out / f"{STEM}_card.png")

if make_gif:
    gif = fs.Gif(fps=22, dpi=110)
    for k in np.unique(np.linspace(0, len(epochs) - 1, MAX_FRAMES).round().astype(int)):
        show(k)
        gif.add(fig)
    save_gif(gif, out / f"{STEM}.gif", "cividis")
plt.close(fig)
