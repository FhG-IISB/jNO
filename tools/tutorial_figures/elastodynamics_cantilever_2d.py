"""Figures of the elastodynamics tutorial: the beam vibrating in its fundamental mode.

The beam is drawn deformed by the computed displacement at SCALE = 1 (no exaggeration: the mode is normalised
to unit maximum displacement, the beam is 1 high), coloured by the vertical displacement u_y (viridis, symmetric range), on the exact
vertex positions. The thin grey line is the undeformed outline. The animation is one fundamental period,
every second time step of the march, so it loops.

    python elastodynamics_cantilever_2d.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from scipy.spatial import cKDTree

SCALE = 1.0  # displacement exaggeration, written on the page

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pts, cells, vert, D, t = (data[k] for k in ("points", "cells", "vertices", "displacement", "t"))
omega = data["omega"][0]
L, H = data["geometry"]
D = D[:, cKDTree(pts).query(vert)[1]]  # displacement at the vertices, (nt, nv, 2)
mag = np.linalg.norm(D, axis=-1)
umax = fs.value_range(D[..., 1], -np.abs(D[..., 1]).max(), np.abs(D[..., 1]).max())[2]
period = 2 * np.pi / omega
per = int(round(period / (t[1] - t[0])))  # steps per period
outline = np.array([[0, 0], [L, 0], [L, H], [0, H], [0, 0]])
ylim = (-1.15 * SCALE * mag.max() - 0.05, H + 1.15 * SCALE * mag.max() + 0.05)


def draw(ax, k, *, bar=True, scale=1.0, ghost=None, rest=True):
    tri = mtri.Triangulation(vert[:, 0] + SCALE * D[k, :, 0], vert[:, 1] + SCALE * D[k, :, 1], cells)
    fs.field(ax, tri, D[k, :, 1], vmin=-umax, vmax=umax, cmap="viridis", bar=bar, scale=scale)
    if rest:
        ax.plot(*outline.T, color=fs.MUTED, lw=0.5, zorder=4)
    if ghost is not None:  # the beam half a period later, as a thin outline
        top = vert[:, 1] > H - 1e-9
        bot = vert[:, 1] < 1e-9
        for m in (top, bot):
            o = np.argsort(vert[m, 0])
            ax.plot(
                vert[m, 0][o] + SCALE * D[ghost, m, 0][o],
                vert[m, 1][o] + SCALE * D[ghost, m, 1][o],
                color=fs.INK,
                lw=0.5,
                ls=(0, (4, 2)),
                zorder=4,
            )
    ax.set_xlim(-0.1, L + 0.1)
    ax.set_ylim(*ylim)


k0 = 0  # released from the mode at rest: t = 0 is the instant of largest deflection
fig, ax = plt.subplots(figsize=(6.4, 2.1))
draw(ax, k0, ghost=k0 + per // 2)
fs.label(ax, f"vertical displacement $u_y$,  t = {t[k0]:.1f}  (dashed: t + T/2)")
fs.save(fig, out / "elastodynamics_cantilever_2d.png")

fig, ax = fs.card_axes()
draw(ax, k0, bar=False, scale=False, rest=False)
x0, x1 = L - 4.3, L + 0.1
in_window = vert[:, 0] > x0
yc = vert[in_window, 1].mean() + SCALE * D[k0, in_window, 1].mean()  # centred on the displaced beam
ax.set_xlim(x0, x1)
ax.set_ylim(yc - (x1 - x0) * 9 / 32, yc + (x1 - x0) * 9 / 32)
ax.set_aspect("auto")
fs.save_card(fig, out / "elastodynamics_cantilever_2d_card.png")

if make_gif:
    gif = fs.Gif(fps=24, dpi=100)
    fig, ax = plt.subplots(figsize=(6.4, 2.1))
    for k in range(per):  # one period from the largest deflection: a seamless loop
        ax.clear()
        for a in fig.axes[1:]:
            a.remove()
        draw(ax, k)
        fs.label(ax, f"vertical displacement $u_y$,  t = {t[k]:.1f}")
        gif.add(fig)
    gif.save(out / "elastodynamics_cantilever_2d.gif", hold_last=1 / 24, colors=255)
