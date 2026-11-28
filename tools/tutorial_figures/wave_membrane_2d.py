"""Figures of the membrane tutorial: the computed displacement as a 3-D surface over one period.

Every frame draws the computed P1 displacement of one time step, as a surface over the drum head, with
one symmetric colour range and one height range for all frames.

    python wave_membrane_2d.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from matplotlib import cm
from matplotlib.colors import LightSource, Normalize

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pts, tris, U, t = data["points"], data["triangles"], data["u"], data["t"]
tri = mtri.Triangulation(pts[:, 0], pts[:, 1], tris)
A = fs.value_range(U)[2]  # the colour bar rounds the amplitude
ticks = fs.value_range(U)[0]
norm = Normalize(-A, A)
CMAP = "PuOr"


# the computed P1 field interpolated linearly onto a fine regular grid (exactly its piecewise-linear shape)
GX, GY = np.meshgrid(np.linspace(pts[:, 0].min(), pts[:, 0].max(), 121), np.linspace(pts[:, 1].min(), pts[:, 1].max(), 121))
light = LightSource(azdeg=300, altdeg=50)
BOX = (1.0, 1.0, 0.45)


def surface(ax, k):
    """The displacement as a lit surface over the drum head."""
    Z = np.ma.filled(mtri.LinearTriInterpolator(tri, U[k])(GX, GY), 0.0)
    shade = light.hillshade(Z, vert_exag=0.5, dx=1 / 120, dy=1 / 120)  # 0 to 1
    rgba = plt.get_cmap(CMAP)(norm(Z))
    rgba[..., :3] *= (0.72 + 0.28 * shade)[..., None]
    # near rest the membrane fades into the white ground, at full swing it has its full colour: a flat sheet
    # does not read as a block (blending to white rather than alpha avoids seams between the facets)
    w = (0.06 + 0.94 * np.clip(np.abs(Z) / (0.6 * A), 0.0, 1.0))[..., None]
    rgba[..., :3] = w * rgba[..., :3] + (1.0 - w)
    ax.plot_surface(
        GX, GY, Z, facecolors=rgba, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False, rasterized=True
    )
    x0, x1, y0, y1 = GX.min(), GX.max(), GY.min(), GY.max()
    ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], 0.0, color=fs.INK, lw=0.6)  # the clamped rim
    ax.set_zlim(-A, A)
    ax.set_box_aspect(BOX, zoom=1.0)
    ax.view_init(elev=30, azim=-58)
    ax.set_axis_off()


def thin_bar(fig, rect):
    """The same thin colour bar as fs.colorbar, on its own axes (a 3-D axes has no inset)."""
    cax = fig.add_axes(rect)
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax)
    cax.grid(False)
    cb.outline.set_visible(False)
    cb.minorticks_off()
    cb.ax.tick_params(length=0, pad=2)
    cb.set_ticks(ticks)
    cb.ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
    for lab in cb.ax.get_yticklabels():
        lab.set_fontstyle("italic")
    cb.ax.get_yticklabels()[0].set_verticalalignment("bottom")
    cb.ax.get_yticklabels()[-1].set_verticalalignment("top")


def frame(k, size=(6.4, 3.3)):
    fig = plt.figure(figsize=size, layout=None)
    ax = fig.add_axes([0.0, -0.05, 0.9, 1.1], projection="3d")
    surface(ax, k)
    thin_bar(fig, [0.9, 0.2, 0.014, 0.6])
    fig.text(0.02, 0.93, f"displacement $u$,  t / T = {t[k] / t[-1]:.2f}", fontsize=fs.mpl.rcParams["legend.fontsize"])
    return fig


# still: the plucked shape at t = 0, the largest swing
k0 = 0
fs.save(frame(k0), out / "wave_membrane_2d.png")
if "--check" in sys.argv:
    fs.save(frame(len(t) // 2), out / "wave_membrane_2d_half.png")

fig = plt.figure(figsize=fs.SIZE["card"], layout=None)
ax = fig.add_axes([0, 0, 1, 1], projection="3d")
surface(ax, 0)
ax.set_box_aspect(BOX, zoom=1.15)
fs.save_card(fig, out / "wave_membrane_2d_card.png")

if make_gif:  # one period, looping: the last step equals the first, so it is left out
    gif = fs.Gif(fps=24, dpi=100)
    for k in range(len(t) - 1):
        fig = frame(k)
        gif.add(fig)
        plt.close(fig)
    gif.save(out / "wave_membrane_2d.gif", hold_last=1 / 24, colors=255)
