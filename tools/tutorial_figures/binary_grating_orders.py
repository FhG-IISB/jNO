"""Figures of the binary-grating tutorial: the orders against the period, and the field inside the cell.

jno.rcwa exposes |E|^2 (not the complex field), so there is no phase animation; the animation steps the
period across the Rayleigh anomaly. Top: efficiencies against Lambda / lambda with a marker at the current
period. Bottom: |E|^2 on the x-z slice through the middle of the cell (the cell repeated to fill the
width, the ridge outlined from the input geometry, light entering from the top).

    python binary_grating_orders.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs
from matplotlib.patches import Rectangle

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
P, R, T0, T1 = (data[k] for k in ("periods", "R", "T0", "T1"))
E2, zext, lz, duty = data["intensity"], data["extent_z"], data["layer_z"], float(data["duty"])
XMAX = 4.0
VMAX = fs.nice(float(np.percentile(E2, 99.5)))
CMAP = "PuBu"
XS = np.linspace(0, XMAX, 700)


def cell_image(k):
    """|E|^2 of frame k, the one period repeated across [0, XMAX]."""
    nx = E2.shape[2]
    col = np.minimum(((XS % P[k]) / P[k] * nx).astype(int), nx - 1)
    return E2[k][:, col]


def field_axes(ax, k, *, bar=True):
    z0, z1 = zext[k]
    im = ax.imshow(
        cell_image(k),
        extent=(0, XMAX, z1, z0),
        cmap=CMAP,
        vmin=0,
        vmax=VMAX,
        interpolation="bilinear",
        aspect="equal",
        rasterized=True,
    )
    for n in range(int(np.ceil(XMAX / P[k]))):  # the ridge, from the input geometry
        w = min(duty * P[k], XMAX - n * P[k])
        ax.add_patch(Rectangle((n * P[k], lz[k][0]), w, lz[k][1] - lz[k][0], fill=False, ec="white", lw=0.5))
    ax.set_xlim(0, XMAX)
    ax.set_ylim(z1, z0)
    ax.set_axis_off()
    if bar:
        ticks, _, _ = fs.colorbar_ticks(0, VMAX)
        fs.colorbar(ax, im, ticks, title="$|E|^2$")
    return im


def efficiency_axes(ax):
    kw = dict(markers=False)
    fs.line(ax, P, T0, 0, label="$T(0)$", **kw)
    fs.line(ax, P, T1, 1, label="$T(+1)+T(-1)$", **kw)
    fs.line(ax, P, R, 2, label="$R$", **kw)
    ax.axvline(1.0, **fs.REFERENCE)
    ax.set_xlim(P[0], P[-1])
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"period $\Lambda\,/\,\lambda$")
    ax.set_ylabel("efficiency")
    fs.legend(ax)
    return [ax.plot([], [], "o", color=fs.CYCLE[i], mec="white", mew=0.6, ms=5, zorder=5)[0] for i in range(3)]


def frame(k, dots, ax_f, tag=None):
    for dot, y in zip(dots, (T0[k], T1[k], R[k])):
        dot.set_data([P[k]], [y])
    ax_f.clear()
    field_axes(ax_f, k)
    fs.label(ax_f, f"$\\Lambda = {P[k]:.2f}\\,\\lambda$")


def new_figure():
    fig = plt.figure(figsize=(5.2, 4.9), layout=None)
    ax_e = fig.add_axes([0.1, 0.62, 0.87, 0.31])
    ax_f = fig.add_axes([0.05, 0.02, 0.84, 0.5])  # equal aspect keeps the cell's proportions
    return fig, ax_e, ax_f, efficiency_axes(ax_e)


k = int(np.argmin(np.abs(P - 1.5)))
fig, ax_e, ax_f, dots = new_figure()
frame(k, dots, ax_f)
fs.save(fig, out / "binary_grating_orders.png", dpi=150)

fig, ax = fs.card_axes()
field_axes(ax, k, bar=False)
ax.set_xlim(0.0, XMAX)
fs.save_card(fig, out / "binary_grating_orders_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=90)
    fig, ax_e, ax_f, dots = new_figure()
    for k in np.unique(np.linspace(0, len(P) - 1, 60).round().astype(int)):  # 60 of the 72 periods (size budget)
        for a in fig.axes[2:]:
            a.remove()
        frame(k, dots, ax_f)
        gif.add(fig)
    gif.save(out / "binary_grating_orders.gif", hold_last=1.5, colors=255)
