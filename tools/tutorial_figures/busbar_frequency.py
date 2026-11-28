"""Figures of the busbar tutorial: where the current flows, across the frequency sweep.

The solve gives one current per filament (a bar between two neighbouring cell centres of the lattice) at
every frequency. Each filament's current density is |I| / its cross-section. A cell's value is the mean
over the filaments that meet in it, per direction, combined in quadrature, so the drawing is a flat-cell
picture of the lattice itself; cells without metal (the gap) stay blank. The values are divided by the
density a uniform current would have (port current / bar cross-section), so 1 means an even spread and the
colour scale (logarithmic, 0.1 to 10) is the same in every frame; hotter cells saturate.

    python busbar_frequency.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
nodes, bars, dens, freq = data["nodes"], data["bars"], data["density"], data["freq"]
Z, R, L = data["impedance"], data["R"], data["L"]
LB, WB, GAP, TB = data["geometry"]
mm = 1e-3

# the lattice: cell centres on a regular grid
pitch = [np.min(np.diff(np.unique(np.round(nodes[:, a], 9)))) for a in range(2)]
idx = np.round((nodes[:, :2] - nodes[:, :2].min(0)) / np.array(pitch)).astype(int)
nx, ny = idx.max(0) + 1
axis = np.abs(nodes[bars[:, 1]] - nodes[bars[:, 0]]).argmax(1)  # the direction of each filament


def cell_density(j):
    """|J| per lattice cell, in units of the uniform-spread density at this frequency."""
    uniform = (1.0 / abs(Z[j])) / (WB * TB)  # one volt drives |1/Z| amps through the bar section
    total = np.zeros(nx * ny)
    for a in (0, 1):  # a bar along z would have no neighbour: the bars are one cell thick
        s, n = np.zeros(nx * ny), np.zeros(nx * ny)
        for end in (0, 1):
            cell = idx[bars[axis == a, end], 0] * ny + idx[bars[axis == a, end], 1]
            np.add.at(s, cell, dens[j, axis == a])
            np.add.at(n, cell, 1.0)
        total += (s / np.maximum(n, 1)) ** 2
    return np.sqrt(total).reshape(nx, ny).T / uniform  # rows = y


metal = np.zeros(nx * ny, bool)
metal[idx[:, 0] * ny + idx[:, 1]] = True
mask = ~metal.reshape(nx, ny).T
x0, y0 = nodes[:, 0].min() - pitch[0] / 2, nodes[:, 1].min() - pitch[1] / 2
extent = np.array([x0, x0 + nx * pitch[0], y0, y0 + ny * pitch[1]]) / mm
fields = np.stack([cell_density(j) for j in range(len(freq))])
LO, HI = 0.1, 10.0  # a logarithmic scale: the spread (1) and the crowding (10) both show; hot spots above 10 saturate
norm = LogNorm(LO, HI)


def fmt(f):
    return f"{f / 1e3:.3g} kHz" if f < 1e6 else f"{f / 1e6:.3g} MHz"


def draw(ax, j, *, bar=True, scale=10.0, ground=True):
    if ground:  # the gap between the bars, where there is no metal
        ax.add_patch(
            Rectangle(extent[[0, 2]], extent[1] - extent[0], extent[3] - extent[2], color=fs.FAINT, lw=0, zorder=0)
        )
    im = ax.imshow(
        np.ma.array(fields[j], mask=mask),
        extent=extent,
        origin="lower",
        cmap="magma",
        norm=norm,
        interpolation="nearest",
        rasterized=True,
        zorder=1,
    )
    ax.set_aspect("equal")
    ax.set_axis_off()
    if scale:
        fs.scale_L(ax, scale, "mm")
    if bar:
        fs.colorbar(ax, im, [LO, 1.0, HI], title="$J/J_0$")


def frame(j, size=(6.4, 1.95)):
    fig, ax = plt.subplots(figsize=size)
    draw(ax, j)
    fs.label(ax, f"$f$ = {fmt(freq[j])},   $R$ = {R[j] * 1e3:.2f} m$\\Omega$,   $L$ = {L[j] * 1e9:.1f} nH")
    return fig


fs.save(frame(len(freq) - 1), out / "busbar_frequency.png")

fig, ax = fs.card_axes()
draw(ax, len(freq) - 1, bar=False, scale=False)
ax.set_xlim(extent[1] - (extent[3] - extent[2]) * 16 / 9, extent[1])  # the far end, where the bars are shorted
ax.set_ylim(extent[2], extent[3])
ax.set_aspect("auto")
fs.save_card(fig, out / "busbar_frequency_card.png")

if make_gif:
    gif = fs.Gif(fps=24, dpi=100)
    for j in range(len(freq)):
        fig = frame(j)
        gif.add(fig)
        plt.close(fig)
    gif.save(out / "busbar_frequency.gif", hold_last=1.5, colors=255)
