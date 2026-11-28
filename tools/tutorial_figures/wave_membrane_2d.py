"""Figures of the struck-drum tutorial: the computed displacement as a 3-D surface over the disk.

Each frame is the computed P1 displacement of one time step, interpolated linearly (exactly its
piecewise-linear shape) onto a polar grid so the rim is round, and drawn as a lit surface. One symmetric
colour range (clipped at the 99.5 % quantile, so the strike itself saturates and the ripples show) and one
height range (the full amplitude) serve every frame. The thin circle is the clamped rim, u = 0.

    python wave_membrane_2d.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from matplotlib import cm
from matplotlib.colors import Normalize

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pts, tris, U, t = data["points"], data["triangles"], data["u"], data["t"]
tri = mtri.Triangulation(pts[:, 0], pts[:, 1], tris)
Z_MAX = float(np.abs(U).max())
ticks, _, C_MAX = fs.value_range(np.array([-1, 1]) * np.quantile(np.abs(U), 0.995))
norm = Normalize(-C_MAX, C_MAX)
CMAP = "PuOr"
BOX = (1.0, 1.0, 0.8)

RG, TG = np.meshgrid(np.linspace(0, 1, 110), np.linspace(0, 2 * np.pi, 220))
GX, GY = RG * np.cos(TG), RG * np.sin(TG)
LIGHT = np.array([-0.5, -0.6, 0.8]) / np.linalg.norm([-0.5, -0.6, 0.8])
rim = np.linspace(0, 2 * np.pi, 400)


def surface(ax, k):
    Z = np.ma.filled(mtri.LinearTriInterpolator(tri, U[k])(GX, GY), 0.0)
    P = np.stack([GX, GY, Z], -1)  # (theta, r, 3): normals from the two grid tangents
    n = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    n *= np.where(n[..., 2:3] < 0, -1, 1)
    shade = np.clip(n @ LIGHT, 0, 1)
    shade[:, 0] = shade[:, 1]  # the pole of the polar grid has no tangent
    lit = np.clip(1 + 0.7 * (shade - LIGHT[2]), 0.5, 1.0)  # a flat patch (rest) stays white
    rgb = plt.get_cmap(CMAP)(norm(Z))[..., :3] * lit[..., None]
    ax.plot_surface(
        GX, GY, Z, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False, rasterized=True
    )
    ax.plot(np.cos(rim), np.sin(rim), 0 * rim, color=fs.INK, lw=0.7, zorder=10)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-Z_MAX, Z_MAX)
    ax.set_box_aspect(BOX, zoom=1.3)
    ax.view_init(elev=27, azim=-62)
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


def frame(k, size=(6.4, 3.6)):
    fig = plt.figure(figsize=size, layout=None)
    ax = fig.add_axes([0.0, -0.05, 0.9, 1.1], projection="3d")
    surface(ax, k)
    thin_bar(fig, [0.9, 0.2, 0.014, 0.6])
    fig.text(0.02, 0.93, f"displacement $u$,  t = {t[k]:.2f}", fontsize=fs.mpl.rcParams["legend.fontsize"])
    return fig


KSTILL = int(np.argmin(np.abs(t - 0.9)))  # after the first reflection starts: the rings have a rich structure
fs.save(frame(KSTILL), out / "wave_membrane_2d.png", dpi=150)

fig = plt.figure(figsize=fs.SIZE["card"], layout=None)
ax = fig.add_axes([0, 0, 1, 1], projection="3d")
surface(ax, KSTILL)
ax.set_box_aspect(BOX, zoom=1.45)
fs.save_card(fig, out / "wave_membrane_2d_card.png")

if make_gif:
    gif = fs.Gif(fps=24, dpi=92)
    for k in range(len(t)):
        fig = frame(k)
        gif.add(fig)
        plt.close(fig)
    gif.save(out / "wave_membrane_2d.gif", hold_last=1.0, colors=255)
