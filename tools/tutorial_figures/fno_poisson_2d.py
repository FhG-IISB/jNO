"""Figure of the FNO tutorial: the trained operator's own output for held-out forcings (top row) next to the
exact solutions (bottom row), on one signed colour scale. The operator was trained on a coarse grid and the fields
are drawn as the cells it was given, bilinearly interpolated.

    python fno_poisson_2d.py DATA.npz OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
pred, truth, rel = data["pred"], data["truth"], data["rel"]
SHOW = [0, 1, 3]  # held-out samples drawn
VMAX = fs.nice(float(np.abs(truth[SHOW]).max()))
LOOK = dict(cmap="magma", vmin=-VMAX, vmax=VMAX, extent=(0, 1, 0, 1), scale=0.5)

fig, axes = plt.subplots(2, len(SHOW), figsize=(fs.SIZE["full"][0], 3.7))
for j, s in enumerate(SHOW):
    last = j == len(SHOW) - 1
    fs.grid_field(axes[0, j], pred[s].T, bar=last, **LOOK)
    fs.grid_field(axes[1, j], truth[s].T, bar=last, **LOOK)
    fs.label(axes[0, j], f"FNO, held-out forcing {j + 1}")
    fs.label(axes[1, j], f"exact, held-out forcing {j + 1}")
fs.save(fig, out / "fno_poisson_2d.png")

fig, ax = fs.card_axes()
fs.grid_field(ax, pred[SHOW[1]].T, bar=False, **{**LOOK, "scale": False})
ax.set_xlim(0, 1)
ax.set_ylim(0.5 - 9 / 32, 0.5 + 9 / 32)  # a 16:9 crop of the middle
ax.set_aspect("auto")
fs.save_card(fig, out / "fno_poisson_2d_card.png")
