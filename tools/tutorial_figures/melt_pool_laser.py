"""Figures of the melt-pool tutorial: the computed temperature (inferno) with the melt pool as a contour, and
under it the von Mises stress of the solid (viridis, GPa).

The white line is the contour T = T_solidus of the computed P1 temperature: the boundary of the molten region.
The small triangle above the plate marks where the prescribed laser spot is. Lengths in micrometres. The stress
is the cell von Mises value of the computed displacement and temperature, averaged onto the nodes.

    python melt_pool_laser.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from PIL import Image

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pts, cells, T, t = data["points"] * 1e6, data["cells"], data["T"], data["t"] * 1e3
VM = data["mises"]
LX, LY = data["box"] * 1e6
x_start, v_scan, _r0 = data["laser"]
T_SOL = float(data["melting"][0])
tri = mtri.Triangulation(pts[:, 0], pts[:, 1], cells)
VMIN, VMAX = 300.0, 2800.0
SMAX = fs.value_range(VM, 0.0, float(VM.max()))[2]  # one stress scale for every frame
spot = lambda tm: x_start * 1e6 + v_scan * 1e6 * tm * 1e-3  # um at time tm (ms)


def outline(ax, k, scale):
    if T[k].max() > T_SOL:
        ax.tricontour(tri, T[k], levels=[T_SOL], colors="white", linewidths=0.9)
    if scale:
        fs.scale_L(ax, 200, text="200 µm")
    ax.set_xlim(0, LX)
    ax.set_ylim(0, LY)


def draw(ax, k, *, bar=True, scale=True):
    fs.field(ax, tri, T[k], vmin=VMIN, vmax=VMAX, cmap="inferno", bar=bar, scale=False)
    outline(ax, k, scale)
    xs = spot(t[k])
    if xs < LX:
        ax.plot([xs], [LY + 0.035 * LY], marker="v", color=fs.INK, ms=4, clip_on=False, mew=0)


def draw_stress(ax, k):
    fs.field(ax, tri, VM[k], vmin=0.0, vmax=SMAX, cmap="viridis", scale=False)
    outline(ax, k, False)


def save_gif(gif, path, hold):
    """Write the frames with one palette built from every 3rd frame (the two colour ramps then share it)."""
    pal = Image.fromarray(np.concatenate(gif.frames[::3])).quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in gif.frames]
    ms = int(round(1000 / gif.fps))
    q[0].save(
        path,
        save_all=True,
        append_images=q[1:],
        optimize=True,
        loop=0,
        duration=[ms] * (len(q) - 1) + [int(1000 * hold)],
        disposal=1,
    )


kpeak = int(np.argmax(T.max(axis=1)))
fig, ax = fs.card_axes()
draw(ax, kpeak, bar=False, scale=False)
xc, w = spot(t[kpeak]) - 60, LY * 0.62 * 16 / 9
ax.set_xlim(xc - 0.5 * w, xc + 0.5 * w)
ax.set_ylim(LY * 0.38, LY)
ax.set_aspect("auto")
fs.save_card(fig, out / "melt_pool_laser_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 4.0))
    for k in range(0, 84):  # to 16.8 ms: the rest is the track cooling quietly
        for ax in axes:
            ax.clear()
        for a in fig.axes[2:]:
            a.remove()
        draw(axes[0], k, scale=False)
        draw_stress(axes[1], k)
        fs.scale_L(axes[1], 200, text="200 µm")
        fs.label(axes[0], f"temperature $T$ (K),  t = {t[k]:.1f} ms")
        fs.label(axes[1], "von Mises stress of the solid (GPa)")
        gif.add(fig)
    save_gif(gif, out / "melt_pool_laser.gif", 1.5)
