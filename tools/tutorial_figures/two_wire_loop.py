"""Figure of the two-wire-loop tutorial: the magnetic flux density of the solved currents, in the plane of the loop.

A partial-element solve never meshes the air; the field off the metal is a Biot-Savart sum over the solved
filament currents (``sol.field``), evaluated here on a grid in the plane of the hairpin; the white band around the wires is where no
readout is made (closer than 1.5 radii to a wire; inside the copper the readout is refused). The current itself is the same 222 A in every filament at DC (a series loop), so it has no
picture; the flux density it makes does. Out of the plane everywhere: |B| is |B_z|.

    python two_wire_loop.py DATA.npz OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
x, y, route = data["x"], data["y"], data["route"]
B = np.abs(data["Bz"])
logB = np.log10(B)  # NaN inside the exclusion zone around the wires
lo, hi = -5.0, np.ceil(np.nanmax(logB))  # the cut-off only clips the null lines where B changes sign
extent = (x[0], x[-1], y[0], y[-1])
CMAP = "cividis"


def draw(ax, *, bar=True, scale=0.02):
    im = ax.imshow(
        np.ma.masked_invalid(logB),
        extent=extent,
        origin="lower",
        cmap=CMAP,
        vmin=lo,
        vmax=hi,
        interpolation="bilinear",
        rasterized=True,
    )
    ax.set_aspect("equal")
    ax.set_axis_off()
    if scale is not False:
        fs.scale_L(ax, scale, "m")
    if bar:
        fs.colorbar(ax, im, list(np.arange(lo, hi + 1e-9, 1.0)), title=r"$\log_{10}|B|$ (T)")


fig, ax = plt.subplots(figsize=(5.0, 1.9))
draw(ax)
fs.label(ax, "flux density in the plane of the loop")
fs.save(fig, out / "two_wire_loop.png")

fig, ax = fs.card_axes()
draw(ax, bar=False, scale=False)
ax.set_xlim(0.0, 0.108)  # a 16:9 crop around the hairpin
ax.set_ylim(0.0025 - 0.0305, 0.0025 + 0.0305)
ax.set_aspect("auto")
fs.save_card(fig, out / "two_wire_loop_card.png")
