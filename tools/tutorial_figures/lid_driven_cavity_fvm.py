"""Figure of the lid-driven cavity FVM tutorial: the cell speed, one flat colour per cell, with streamlines.

The streamlines go through the cell-centre velocity interpolated bilinearly (held constant in the
half-cell next to the walls); the lid moves right along the top edge.

    python lid_driven_cavity_fvm.py DATA.npz OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs
from matplotlib.collections import PolyCollection
from scipy.interpolate import RegularGridInterpolator

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
c, u, v, n = data["centroids"], data["u"], data["v"], int(data["n"])
speed = np.hypot(u, v)
ticks, vmin, vmax = fs.value_range(speed, 0.0, float(speed.max()))
CMAP = "cividis"
h = 1.0 / n

# cell-centre grid (rows = y, columns = x) from the unordered centroids
ix, iy = np.rint((c[:, 0] - h / 2) / h).astype(int), np.rint((c[:, 1] - h / 2) / h).astype(int)
U, V = np.zeros((n, n)), np.zeros((n, n))
U[iy, ix], V[iy, ix] = u, v
xc = (np.arange(n) + 0.5) * h
fu = RegularGridInterpolator((xc, xc), U.T, bounds_error=False, fill_value=None)
fv = RegularGridInterpolator((xc, xc), V.T, bounds_error=False, fill_value=None)
xs = np.linspace(0, 1, 401)
gx, gy = np.meshgrid(np.clip(xs, xc[0], xc[-1]), np.clip(xs, xc[0], xc[-1]))
pts = np.stack([gx.ravel(), gy.ravel()], -1)
SU, SV = fu(pts).reshape(gx.shape), fv(pts).reshape(gx.shape)

# the cells as squares
sq = np.array([[[-1, -1], [1, -1], [1, 1], [-1, 1]]]) * h / 2 + c[:, None, :]


def draw(ax, *, bar=True, scale=0.2):
    poly = PolyCollection(sq, array=speed, cmap=CMAP, clim=(vmin, vmax), edgecolors="face", linewidths=0.2, rasterized=True)
    ax.add_collection(poly)
    ax.streamplot(xs, xs, SU, SV, color="white", linewidth=0.6, density=0.75, arrowsize=0.0, broken_streamlines=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_axis_off()
    if scale is not False:
        fs.scale_L(ax, scale)
    if bar:
        fs.colorbar(ax, poly, ticks)


fig, ax = plt.subplots(figsize=(3.6, 3.0))
draw(ax)
fs.label(ax, "speed per cell")
fs.save(fig, out / "lid_driven_cavity_fvm.png")

fig, ax = fs.card_axes()
draw(ax, bar=False, scale=False)
ax.set_ylim(0.5 - 9 / 32, 0.5 + 9 / 32)
ax.set_aspect("auto")
fs.save_card(fig, out / "lid_driven_cavity_fvm_card.png")
