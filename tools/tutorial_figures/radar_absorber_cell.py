"""Figures of the radar absorber cell tutorial: the optimised ink pattern, the reflectance of the uniform sheet and the
patterned sheet against frequency, and the reflectance map of the patterned cell over frequency and angle.

The reflectances are RCWA solves of the periodic cell on the metal ground, E along the surface, on the grids in the data.

    python radar_absorber_cell.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs
from PIL import Image

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
f_map, th_map = data["f_map"], data["theta_map"]
db = lambda r: 10 * np.log10(np.maximum(r, 1e-6))
density, frames = data["density"], data["frames"]
period = float(data["period"])
tile = lambda d, n=2: np.tile(d, (n, n))  # n x n cells, to show the periodicity
INK_MAP = "YlGnBu"


def pattern(ax, d, n=2):
    ax.imshow(
        tile(d, n),
        cmap=INK_MAP,
        vmin=0,
        vmax=1,
        origin="lower",
        extent=(0, n * period, 0, n * period),
        interpolation="bilinear",
    )
    ax.set_axis_off()
    ax.set_aspect("equal")
    for k in range(1, n):  # cell edges
        ax.axvline(k * period, color="white", lw=0.5, ls=(0, (3, 2)))
        ax.axhline(k * period, color="white", lw=0.5, ls=(0, (3, 2)))


# ---- the card: the ink pattern, tiled ----
fig, ax = fs.card_axes()
ax.imshow(
    tile(density, 5)[10 : 10 + 90, :], cmap=INK_MAP, vmin=0, vmax=1, origin="lower", interpolation="bilinear", aspect="auto"
)
card = fs.save_card(fig, out / "radar_absorber_cell_card.png")
Image.open(card).convert("RGB").quantize(colors=255, dither=Image.Dither.NONE).save(card, optimize=True)

# ---- the still: pattern, reflectance against frequency, reflectance over frequency and angle ----
fig = plt.figure(figsize=(6.4, 2.7))
ax = fig.add_axes([0.01, 0.12, 0.25, 0.7])
pattern(ax, density)
fs.label(ax, "ink density, 2 x 2 cells")
ax = fig.add_axes([0.36, 0.19, 0.27, 0.6])
for i, (th, key, name) in enumerate(
    (
        (0, "R_uniform", "uniform"),
        (50, "R_uniform", "uniform"),
        (0, "R_patterned", "patterned"),
        (50, "R_patterned", "patterned"),
    )
):
    k = int(np.argmin(abs(th_map - th)))
    fs.line(ax, f_map, db(data[key][k]), i, markers=False, label=f"{name} {th} deg", lw=1.1)
ax.axvspan(0.7, 1.3, color=fs.FAINT, zorder=0)
ax.set_xlabel("frequency (design = 1)")
ax.set_ylabel("reflectance (dB)")
ax.set_xlim(f_map[0], f_map[-1])
ax.set_ylim(-35, 0)
handles, labels = ax.get_legend_handles_labels()
ax.legend(
    handles,
    labels,
    loc="lower left",
    bbox_to_anchor=(-0.05, 1.01),
    ncol=2,
    borderaxespad=0,
    columnspacing=1.0,
    fontsize=6.5,
)
ax = fig.add_axes([0.73, 0.19, 0.2, 0.6])
im = ax.pcolormesh(
    f_map, th_map, db(data["R_patterned"]), cmap="magma_r", vmin=-30, vmax=0, shading="gouraud", rasterized=True
)
ax.contour(f_map, th_map, db(data["R_patterned"]), levels=[-20, -10], colors="white", linewidths=0.6)
ax.set_xlabel("frequency")
ax.set_ylabel("angle (degrees)")
fs.label(ax, "patterned (dB)")
cax = fig.add_axes([0.95, 0.19, 0.012, 0.6])
cb = fig.colorbar(im, cax=cax, ticks=[-30, -20, -10, 0])
cb.ax.tick_params(labelsize=7)
fs.save(fig, out / "radar_absorber_cell.png", dpi=170)

if make_gif:  # the pattern forming over the optimisation
    gif = fs.Gif(fps=10, dpi=100)
    for n, d in enumerate(frames):
        fig, ax = plt.subplots(figsize=(6.4, 3.3))
        pattern(ax, d, 3)
        fs.label(ax, f"ink density after {5 * (n + 1)} steps, 3 x 3 cells")
        fig.subplots_adjust(left=0.0, right=1.0, top=0.92, bottom=0.0)
        gif.add(fig)
        plt.close(fig)
    gif.save(out / "radar_absorber_cell.gif", hold_last=1.5, colors=255)
