"""Figures of the thermal-shock tutorial: the damage (cracks, dark) over the temperature field of a quenched slab.

Temperature on its own light sequential map (cold = teal, hot = pale yellow), damage as black with opacity equal to
the damage d. Both are the computed P1 fields, interpolated linearly (LinearTriInterpolator) onto a fine pixel grid
and composed there (Gouraud shading cannot carry an opacity). The cooled edge is at the bottom. Every frame is one
time level of the march; nothing is interpolated in time.

    python thermal_shock_cracking.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from matplotlib.colors import LinearSegmentedColormap

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pts, cells, dmg, temp, t = data["points"], data["cells"], data["damage"], data["temperature"], data["t"]
W, D = float(pts[:, 0].max()), float(pts[:, 1].max())
VIEW = float(data["view_depth"])  # the part of the depth that is drawn
tri = mtri.Triangulation(pts[:, 0], pts[:, 1], cells)
base = plt.get_cmap("YlGnBu")
cmap_T = LinearSegmentedColormap.from_list("cold", base(np.linspace(0.05, 0.62, 256))[::-1])  # hot = light
INK = np.array([0.05, 0.05, 0.05])
NX = 1000
xi, yi = np.meshgrid(np.linspace(0, W, NX), np.linspace(0, VIEW, int(NX * VIEW / W)))
finder = tri.get_trifinder()
MAXF = 110
frames = np.unique(np.linspace(0, len(dmg) - 1, min(MAXF, len(dmg))).round().astype(int))


def save_gif(gif, path, hold_last=2.0):
    """fs.Gif.save with a palette fitted to every third frame (the smooth temperature gradient bands with fewer)."""
    from PIL import Image

    sample = Image.fromarray(np.concatenate(gif.frames[::3] + [gif.frames[-1]]))
    pal = sample.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in gif.frames]
    ms = int(round(1000 / gif.fps))
    q[0].save(
        path,
        save_all=True,
        append_images=q[1:],
        duration=[ms] * (len(q) - 1) + [int(1000 * hold_last)],
        loop=0,
        optimize=True,
        disposal=1,
    )


def draw(ax, k, *, bar=True, scale=True):
    Tg = mtri.LinearTriInterpolator(tri, temp[k], trifinder=finder)(xi, yi)
    dg = np.clip(mtri.LinearTriInterpolator(tri, dmg[k], trifinder=finder)(xi, yi), 0.0, 1.0)[..., None]
    rgb = cmap_T(plt.Normalize(-1.0, 0.0)(Tg))[..., :3] * (1 - dg) + INK * dg
    ax.imshow(rgb, extent=(0, W, 0, VIEW), origin="lower", interpolation="bilinear", rasterized=True)
    ax.set_aspect("equal")
    ax.set_axis_off()
    if scale:
        fs.scale_L(ax, 5.0, "$\\ell$")
    if bar:
        sm = plt.cm.ScalarMappable(cmap=cmap_T, norm=plt.Normalize(-1.0, 0.0))
        fs.colorbar(ax, sm, [-1.0, -0.5, 0.0], title="$T - T_0$")


fig, ax = plt.subplots(figsize=(float(data["fig_w"]), float(data["fig_h"])))
draw(ax, len(dmg) - 1)
fs.label(ax, f"damage over temperature,  t = {t[-1]:.0f}")
fs.save(fig, out / "thermal_shock_cracking.png")

fig, ax = fs.card_axes()
draw(ax, frames[int(0.8 * len(frames))], bar=False, scale=False)
ax.set_xlim(0, W)
ax.set_ylim(0, W * 9 / 16)
ax.set_aspect("auto")
fs.save_card(fig, out / "thermal_shock_cracking_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    fig, ax = plt.subplots(figsize=(float(data["fig_w"]), float(data["fig_h"])))
    for k in frames:
        ax.clear()
        for a in fig.axes[1:]:
            a.remove()
        draw(ax, k)
        fs.label(ax, f"damage over temperature,  t = {t[k]:.0f}")
        gif.add(fig)
    save_gif(gif, out / "thermal_shock_cracking.gif")
