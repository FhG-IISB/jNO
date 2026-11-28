"""Figure of the advection-diffusion FVM tutorial: the cell values of every scheme against the exact layer.

Left: first order and the unlimited second-order scheme. Right: the three limited schemes. The dashed
curve is the exact solution (exp(x/eps) - 1) / (exp(1/eps) - 1) of the continuous problem.

    python advection_diffusion_fvm.py DATA.npz OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
x, names, u, eps = data["x"], list(data["names"]), data["u"], float(data["eps"])
xe = np.linspace(0.7, 1.0, 2000)
exact = np.expm1(xe / eps) / np.expm1(1 / eps)  # u' = eps u'', u(0) = 0, u(1) = 1


def panel(ax, which):
    ax.plot(xe, exact, **fs.REFERENCE, label="exact")
    for j, n in enumerate(which):  # the limited schemes nearly coincide: later ones get smaller markers
        i = names.index(n)
        fs.line(ax, x, u[i], i, label=n.replace("HLL + van Leer", "HLL, van Leer"), lw=1.0, ms=7 - 1.5 * j)
    ax.set_xlim(0.7, 1.0)
    ax.set_ylim(-0.1, 0.3)
    ax.set_xlabel("$x$")
    ax.legend(loc="upper left")


fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.7), sharey=True)
panel(a, ["first order", "unlimited"])
panel(b, ["van Albada", "minmod", "HLL + van Leer"])
a.set_ylabel("$u$")
a.axhline(0, color=fs.INK, lw=0.4)
b.axhline(0, color=fs.INK, lw=0.4)
fs.save(fig, out / "advection_diffusion_fvm.png")

# card: the unlimited scheme's undershoot beside the exact layer, edge to edge
fig, ax = fs.card_axes()
ax.plot(xe, exact, **{**fs.REFERENCE, "lw": 1.2})
ax.plot(x, u[names.index("first order")], color=fs.ORANGE, lw=2.4, marker="o", ms=6, mec="white", mew=0.8)
ax.plot(x, u[names.index("unlimited")], color=fs.VERMILLION, lw=2.4, marker="D", ms=6, mec="white", mew=0.8)
ax.axhline(0, color=fs.INK, lw=0.8)
ax.set_xlim(0.45, 1.0)
ax.set_ylim(-0.13, 0.33)
fs.save_card(fig, out / "advection_diffusion_fvm_card.png")
