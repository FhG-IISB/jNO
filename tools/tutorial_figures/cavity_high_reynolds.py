"""Figure of the high-Reynolds cavity tutorial: the speed |u| with streamlines along the continuation in Re.

Every frame is one rung of the ladder (the converged steady solution at that Re). The speed is the computed P1
velocity; the streamlines are traced through it, linearly interpolated onto a regular grid, from the same
start points in every frame, with a constant width.

    python cavity_high_reynolds.py DATA.npz OUT_DIR [--gif]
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
P, cells, vel, Re = data["points"], data["cells"], data["velocity"], data["reynolds"]
tri = mtri.Triangulation(P[:, 0], P[:, 1], cells)
speed = np.linalg.norm(vel, axis=-1)
g = np.linspace(0, 1, 140)
GX, GY = np.meshgrid(g, g)
SEEDS = np.array([(x, y) for x in np.linspace(0.08, 0.92, 7) for y in np.linspace(0.08, 0.92, 7)])


def draw(ax, k, *, bar=True, scale=0.2):
    fs.field(ax, tri, speed[k], vmin=0.0, vmax=0.8, cmap="magma", bar=bar, scale=scale)
    u = np.ma.filled(mtri.LinearTriInterpolator(tri, vel[k, :, 0])(GX, GY), 0.0)
    v = np.ma.filled(mtri.LinearTriInterpolator(tri, vel[k, :, 1])(GX, GY), 0.0)
    ax.streamplot(
        g,
        g,
        u,
        v,
        color="white",
        linewidth=0.5,
        density=1.5,
        arrowstyle="-",
        start_points=SEEDS,
        broken_streamlines=True,
        maxlength=2.0,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)


k = len(Re) - 1
fig, ax = plt.subplots(figsize=(3.9, 3.5))
draw(ax, k)
fs.label(ax, f"speed $|u|$,  Re = {Re[k]:.0f}")
fs.save(fig, out / "cavity_high_reynolds.png", dpi=170)

fig, ax = fs.card_axes()
draw(ax, k, bar=False, scale=False)
ax.set_ylim(1 - 9 / 16, 1)  # the lid and the vortex: a 16:9 crop of the top
ax.set_aspect("auto")
fs.save_card(fig, out / "cavity_high_reynolds_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=110)
    fig, ax = plt.subplots(figsize=(3.9, 3.5))
    for k in range(0, len(Re), 2):  # every other rung: 44 frames
        ax.clear()
        for a in fig.axes[1:]:
            a.remove()
        draw(ax, k)
        fs.label(ax, f"speed $|u|$,  Re = {Re[k]:.0f}")
        gif.add(fig)
    ramp = np.tile(
        (plt.get_cmap("magma")(np.linspace(0, 1, gif.frames[0].shape[1]))[:, :3] * 255).astype(np.uint8), (150, 1, 1)
    )
    sample = np.concatenate(gif.frames[::4] + [ramp])  # the colour ramp too, so the bar does not band
    pal = Image.fromarray(sample).quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in gif.frames]
    ms = int(round(1000 / gif.fps))
    q[0].save(
        out / "cavity_high_reynolds.gif",
        save_all=True,
        append_images=q[1:],
        optimize=True,
        loop=0,
        duration=[ms] * (len(q) - 1) + [1500],
        disposal=1,
    )
