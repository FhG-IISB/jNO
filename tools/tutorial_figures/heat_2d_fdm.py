"""Figures of the transient-heat tutorial: the temperature as a lit surface, a rough patchwork smoothing out.

The height and the colour are both the computed temperature u (one fixed scale for every frame, diverging:
hot red, cold blue, zero pale yellow); matplotlib's light source shades the surface. Nothing is smoothed: the
surface is the triangulation of the finite-difference nodes.

python heat_2d_fdm.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from matplotlib.colors import LightSource

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
p, u, t = data["points"], data["u"], data["t"]
tri = mtri.Triangulation(p[:, 0], p[:, 1], data["triangles"])
ticks, lo, hi = fs.value_range(u[0], float(-np.abs(u[0]).max()), float(np.abs(u[0]).max()))
LIGHT = LightSource(azdeg=300, altdeg=35)


def surface(ax, k, *, label=True):
    ax.clear()
    ax.plot_trisurf(
        tri, u[k], cmap="RdYlBu_r", vmin=lo, vmax=hi, linewidth=0, antialiased=False, shade=True, lightsource=LIGHT
    )
    ax.set_zlim(lo, hi)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.view_init(elev=32, azim=-58)
    ax.set_box_aspect((1, 1, 1.0))
    ax.set_axis_off()
    if label:
        ax.text2D(0.02, 0.95, f"temperature $u$,  t = {t[k]:.3f}", transform=ax.transAxes, fontsize=8, color=fs.INK)


def figure(size):
    fig = plt.figure(figsize=size)
    ax = fig.add_axes([0.0, 0.0, 0.86, 1.0], projection="3d")
    cax = fig.add_axes([0.88, 0.2, 0.018, 0.6])
    sm = plt.cm.ScalarMappable(cmap="RdYlBu_r", norm=plt.Normalize(lo, hi))
    cb = fig.colorbar(sm, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, pad=2, labelsize=8)
    cb.set_ticks(ticks)
    return fig, ax


fig, ax = figure((4.6, 3.4))
surface(ax, int(np.argmin(np.abs(t - 0.02))))  # early: still rough
fs.save(fig, out / "heat_2d_fdm.png")

fig = plt.figure(figsize=(6.4, 3.6), dpi=100)
ax = fig.add_axes([-0.05, -0.12, 1.1, 1.24], projection="3d")
surface(ax, 0, label=False)
fig.savefig(out / "heat_2d_fdm_card.png", dpi=100, facecolor="white")

if make_gif:
    gif = fs.Gif(fps=18, dpi=100)
    fig, ax = figure((6.4, 4.4))
    for k in range(len(u)):
        surface(ax, k)
        gif.add(fig)
    gif.save(out / "heat_2d_fdm.gif", hold_last=2.0, colors=255)
