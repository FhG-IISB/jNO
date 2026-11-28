"""Figures of the Joule-fuse tutorial: the strip heating up to the melting temperature of its neck.

Two panels, the same strip: the computed temperature (inferno, room temperature to melting point), and the
current density J = -sigma(T) grad(phi) (viridis) with the lines of the current. J is built from the P1
potential's cell gradient and the computed temperature, so the panels show only what the solve computed.

    python joule_fuse.py DATA.npz OUT_DIR [--gif]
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
pts, cells, T, phi, t = (data[k] for k in ("points", "cells", "T", "phi", "t"))
L, WID, XC, YC = data["geometry"]
SIG0, ALPHA, T0, TM = data["material"]
k_melt = int(data["k_melt"])
tri = mtri.Triangulation(pts[:, 0], pts[:, 1], cells)
gx, gy = np.linspace(0, L, 400), np.linspace(0, WID, 120)
GX, GY = np.meshgrid(gx, gy)
SEEDS = np.array([(0.4, y) for y in np.linspace(0.45, WID - 0.45, 10)])  # the same lines in every frame


def cell_current(k):
    a, b, c = pts[cells[:, 0]], pts[cells[:, 1]], pts[cells[:, 2]]
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    f = phi[k][cells]
    gxc = ((f[:, 1] - f[:, 0]) * (c[:, 1] - a[:, 1]) - (f[:, 2] - f[:, 0]) * (b[:, 1] - a[:, 1])) / det
    gyc = ((f[:, 2] - f[:, 0]) * (b[:, 0] - a[:, 0]) - (f[:, 1] - f[:, 0]) * (c[:, 0] - a[:, 0])) / det
    sigma = SIG0 / (1 + ALPHA * (T[k][cells].mean(axis=1) - T0))
    return -sigma * gxc, -sigma * gyc


def grid_current(k):
    jx, jy = cell_current(k)
    finder = tri.get_trifinder()
    idx = finder(GX, GY)
    ok = idx >= 0
    ux, uy = np.where(ok, jx[np.where(ok, idx, 0)], 0.0), np.where(ok, jy[np.where(ok, idx, 0)], 0.0)
    return np.ma.array(ux, mask=~ok), np.ma.array(uy, mask=~ok)


jmag = [np.hypot(*cell_current(k)) for k in range(0, k_melt + 1, 4)]
J_MAX = max(m.max() for m in jmag)
J_TICKS, J_LO, J_HI = fs.colorbar_ticks(0.0, J_MAX)
T_TICKS, T_LO, T_HI = [T0, 600.0, 900.0, 1200.0, TM], T0, TM  # from room temperature to the melting point


def panel(ax, z, ticks, lo, hi, cmap, *, bar, title, unit=None):
    im = ax.tripcolor(tri, z, shading="gouraud", cmap=cmap, vmin=lo, vmax=hi, rasterized=True)
    ax.set_aspect("equal")
    ax.set_axis_off()
    if unit:
        fs.scale_L(ax, 2.0, unit)
    if bar:
        fs.colorbar(ax, im, ticks, title=title)


def vertex_current(k):
    """The cell current averaged to the vertices, for a smooth picture of |J| (a derived field)."""
    jx, jy = cell_current(k)
    area = np.ones(len(cells))
    num, den = np.zeros(len(pts)), np.zeros(len(pts))
    m = np.hypot(jx, jy)
    for j in range(3):
        np.add.at(num, cells[:, j], m * area)
        np.add.at(den, cells[:, j], area)
    return num / den


def lines(ax, k, seeds=SEEDS, color="white", lw=0.45):
    ux, uy = grid_current(k)
    ax.streamplot(
        gx,
        gy,
        ux,
        uy,
        color=color,
        linewidth=lw,
        density=4,
        arrowsize=0.0,
        start_points=seeds,
        broken_streamlines=False,
        maxlength=60,
    )


def draw(axs, k, *, bar=True):
    panel(axs[0], T[k], T_TICKS, T_LO, T_HI, "inferno", bar=bar, title="K")
    if len(axs) > 1:
        panel(axs[1], vertex_current(k), J_TICKS, J_LO, J_HI, "viridis", bar=bar, title="A/mm$^2$", unit="mm")
        lines(axs[1], k, SEEDS[::1])
    for a in axs:
        a.set_xlim(0, L)
        a.set_ylim(0, WID)


k = k_melt
fig, ax = fs.card_axes()
draw([ax], k, bar=False)
lines(ax, k, SEEDS[::2])  # the lines of the current over the temperature
ax.set_xlim(XC - WID * 8 / 9, XC + WID * 8 / 9)
ax.set_ylim(0, WID)
ax.set_aspect("auto")
fs.save_card(fig, out / "joule_fuse_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    fig, axs = plt.subplots(2, 1, figsize=(6.4, 4.0))
    frames = np.unique(np.round(np.linspace(1, k_melt, 80)).astype(int))
    for k in frames:
        for ax in axs:
            ax.clear()
        for a in fig.axes[2:]:
            a.remove()
        draw(list(axs), k)
        fs.label(axs[0], f"temperature $T$,  t = {t[k] * 1e3:.1f} ms")
        fs.label(axs[1], "current density $|J|$ and lines of current")
        gif.add(fig)
    ramp = lambda name: (plt.get_cmap(name)(np.tile(np.linspace(0, 1, 640), (100, 1)))[..., :3] * 255).astype(np.uint8)
    stripes = np.concatenate(
        [ramp("inferno"), ramp("viridis")] * 2
    )  # the two colour ramps in full, so the palette keeps them smooth
    pal = Image.fromarray(np.concatenate(gif.frames[::4] + [stripes])).quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [
        Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in gif.frames
    ]  # one palette from every 4th frame
    q[0].save(
        out / "joule_fuse.gif",
        save_all=True,
        append_images=q[1:],
        optimize=True,
        loop=0,
        disposal=1,
        duration=[50] * (len(q) - 1) + [1500],
    )
