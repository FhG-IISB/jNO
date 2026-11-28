"""Figure of the Poisson FVM tutorial: the cell-centred solution, one flat colour per triangle.

python poisson_2d_fvm.py DATA.npz OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs
from matplotlib.collections import PolyCollection
from PIL import Image

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
pts, cells, u = data["points"], data["triangles"], data["u"]
assert len(u) == len(cells), "the cell-centred solve returns one value per triangle"
ticks, vmin, vmax = fs.value_range(u)
CMAP = "cividis"


def shrink(path):
    """The mesh lines make a heavy PNG; an adaptive 255-colour palette keeps it light without visible change."""
    im = Image.open(path).convert("RGB")
    im.quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(path, optimize=True)


def draw(ax, *, bar=True, scale=0.2):
    poly = PolyCollection(
        pts[cells], array=u, cmap=CMAP, clim=(vmin, vmax), edgecolors="face", linewidths=0.2, rasterized=True
    )
    ax.add_collection(poly)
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
fs.label(ax, "$u_h$ per cell")
shrink(fs.save(fig, out / "poisson_2d_fvm.png"))

fig, ax = fs.card_axes()
draw(ax, bar=False, scale=False)
ax.set_ylim(0.5 - 9 / 32, 0.5 + 9 / 32)  # a 16:9 crop of the middle
ax.set_aspect("auto")
shrink(fs.save_card(fig, out / "poisson_2d_fvm_card.png"))
