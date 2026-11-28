"""Figures of the electro-osmotic-flow tutorial: the space charge (PRGn) above, the speed (viridis) with streamlines below.

Both are computed fields on the P1 mesh (the P2 velocity at the vertices). The streamlines are traced through the
computed velocity, interpolated linearly onto a regular grid, from the same seeds in every frame. Lengths in channel
widths; the speed unit is the one of the page.

    python electro_osmotic_flow.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
verts, cells, rho, vel, t = (data[k] for k in ("vertices", "cells", "charge", "velocity", "t"))
L, END, PITCH, N, EPS, ZETA0, T_ON, T_RAMP = data["geometry"]
tri = mtri.Triangulation(verts[:, 0], verts[:, 1], cells)
speed = np.hypot(vel[..., 0], vel[..., 1])
QMAX = fs.value_range(rho, -float(np.abs(rho).max()), float(np.abs(rho).max()))[2]
SMAX = fs.value_range(speed, 0.0, float(speed[-1].max()))[
    2
]  # the range of the developed flow; the first steps, while the layers form, saturate
gx, gy = np.linspace(0, L, 330), np.linspace(0, 1, 76)
GX, GY = np.meshgrid(gx, gy)
SEEDS = np.array([(x, y) for x in np.linspace(0.1, L - 0.1, 24) for y in np.linspace(0.1, 0.9, 6)])


def streams(ax, k, seeds=SEEDS):
    if speed[k].mean() < 0.2:  # before the field is on, only the faint flow at the open ends
        return
    u = np.ma.filled(mtri.LinearTriInterpolator(tri, vel[k, :, 0])(GX, GY), 0.0)
    v = np.ma.filled(mtri.LinearTriInterpolator(tri, vel[k, :, 1])(GX, GY), 0.0)
    ax.streamplot(
        gx,
        gy,
        u,
        v,
        color="white",
        linewidth=0.5,
        density=3.0,
        arrowsize=0.5,
        start_points=seeds,
        broken_streamlines=True,
        maxlength=1.5,
    )


def draw_charge(ax, k, *, bar=True, scale=False):
    fs.field(ax, tri, rho[k], vmin=-QMAX, vmax=QMAX, cmap="PRGn", bar=bar, scale=False)
    ax.set_xlim(0, L)
    ax.set_ylim(0, 1)


def draw_speed(ax, k, *, bar=True, scale=True, seeds=SEEDS):
    fs.field(ax, tri, speed[k], vmin=0.0, vmax=SMAX, cmap="viridis", bar=bar, scale=False)
    streams(ax, k, seeds)
    if scale:
        fs.scale_L(ax, 1.0, text="channel width")
    ax.set_xlim(0, L)
    ax.set_ylim(0, 1)


k = len(t) - 1
fig, ax = fs.card_axes()
draw_speed(ax, k, bar=False, scale=False, seeds=SEEDS[::2])
ax.set_xlim(END - 0.1, END - 0.1 + 16 / 9)
ax.set_aspect("auto")
fs.save_card(fig, out / "electro_osmotic_flow_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 3.5))
    for k in range(8, len(t)):  # from t = 0.05: the first steps, while the layers form, are left out
        for ax in axes:
            ax.clear()
        for a in fig.axes[2:]:
            a.remove()
        draw_charge(axes[0], k)
        draw_speed(axes[1], k)
        fs.label(axes[0], f"space charge $\\rho_e$,  t = {t[k]:.2f}")
        fs.label(axes[1], f"speed $|u|$ and streamlines,  applied field {0.5 * (1 + np.tanh((t[k] - T_ON) / T_RAMP)):.0%}")
        gif.add(fig)
    gif.save(out / "electro_osmotic_flow.gif", hold_last=1.5, colors=255)
