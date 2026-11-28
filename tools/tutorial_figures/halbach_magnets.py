"""Figure of the Halbach-cylinder tutorial: |B| of a 16-segment ring with the field lines (contours of A_z, which
are exactly the lines of B = curl A_z e_z) and the segments drawn with arrows along their magnetisation.

    python halbach_magnets.py DATA.npz OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from matplotlib.patches import Polygon

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
P, tri = data["points"], data["triangles"]
A, Bmag = data["A"], np.hypot(data["Bx"], data["By"])
phi = data["phi"]
BR, RI, RO, RFAR = data["geometry"]
n = len(phi)
R = 1.7 * RO  # the window; the truncation circle is further out
T = mtri.Triangulation(P[:, 0], P[:, 1], tri)
LOOK = dict(cmap="BuPu", vmin=0.0, vmax=1.4)


def segment_outline(a):
    th = np.linspace(a - np.pi / n, a + np.pi / n, 12)
    return np.vstack([np.c_[RI * np.cos(th), RI * np.sin(th)], np.c_[RO * np.cos(th[::-1]), RO * np.sin(th[::-1])]])


def draw(ax, *, bar, arrows=True, lines=16, scale=False):
    fs.field(ax, T, Bmag, bar=bar, unit="m", scale=scale, title="$|B|$ [T]", **LOOK)
    ax.tricontour(
        T,
        A,
        levels=np.linspace(A.min(), A.max(), lines + 2)[1:-1],
        colors=fs.INK,
        linewidths=0.5,
        alpha=0.8,
        linestyles="solid",
    )
    for a in phi:
        ax.add_patch(Polygon(segment_outline(a), closed=True, fill=False, ec=fs.INK, lw=0.7))
        if arrows:  # magnetisation 2 phi, drawn at the segment centre
            r = 0.5 * (RI + RO)
            c, m = r * np.array([np.cos(a), np.sin(a)]), np.array([np.cos(2 * a), np.sin(2 * a)])
            L = 0.0125
            ax.annotate(
                "",
                xy=c + L * m,
                xytext=c - L * m,
                arrowprops=dict(
                    arrowstyle="-|>",
                    color="white",
                    lw=1.6,
                    mutation_scale=9,
                    path_effects=[pe.withStroke(linewidth=3.2, foreground=fs.INK)],
                ),
            )
    ax.set_xlim(-R, R)
    ax.set_ylim(-R, R)


fig, ax = plt.subplots(figsize=(4.4, 4.0))
draw(ax, bar=True)
fs.scale_L(ax, 0.02, text="20 mm")
fs.label(ax, "16 segments")
fs.save(fig, out / "halbach_magnets.png")

card, cax = fs.card_axes()
draw(cax, bar=False, arrows=False, lines=18, scale=False)
cax.set_xlim(-1.3 * RO * 16 / 9, 1.3 * RO * 16 / 9)
cax.set_ylim(-1.3 * RO, 1.3 * RO)
cax.set_aspect("equal")
cax.set_axis_off()
fs.save_card(card, out / "halbach_magnets_card.png")
