"""Figures of the Halbach-cylinder tutorial: |B| of a 16-segment ring (magma), the field lines (white contours of
A_z, which are exactly the lines of B = curl A_z e_z) and the segments with arrows along their magnetisation.

The animation turns every magnetisation by the same angle. The problem is linear, so the field for a common turn
is cos(turn) times the solved field plus sin(turn) times the field solved with every magnet turned by 90 degrees:
two solves, exact for every frame. The uniform bore field turns with the magnets; outside the ring it stays near zero.

    python halbach_magnets.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from matplotlib.patches import Polygon

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
P, tri = data["points"], data["triangles"]
A0, A1 = data["A"], data["A_quarter"]
B0, B1 = np.stack([data["Bx"], data["By"]]), np.stack([data["Bx_quarter"], data["By_quarter"]])
phi = data["phi"]
BR, RI, RO, RFAR = data["geometry"]
n = len(phi)
R = 1.3 * RO  # the window
T = mtri.Triangulation(P[:, 0], P[:, 1], tri)
near = np.hypot(*P.T) < 1.5 * R  # the colour range is set by what the window shows
ticks, LO, HI = fs.value_range(np.hypot(*B0)[near], 0.0, float(np.hypot(*B0)[near].max()))
A_SPAN = float(np.abs(A0[near]).max())
LEVELS = (np.arange(30) - 14.5) * A_SPAN / 15  # equal flux between neighbours, the same for every frame; no line
# at A = 0, which outside the ring is only where a near-zero potential changes sign, not a field line


def segment_outline(a):
    th = np.linspace(a - np.pi / n, a + np.pi / n, 12)
    return np.vstack([np.c_[RI * np.cos(th), RI * np.sin(th)], np.c_[RO * np.cos(th[::-1]), RO * np.sin(th[::-1])]])


def draw(ax, turn=0.0, *, bar=True, arrows=True):
    c, s = np.cos(turn), np.sin(turn)
    A, B = c * A0 + s * A1, c * B0 + s * B1
    im = ax.tripcolor(T, np.hypot(*B), shading="gouraud", cmap="magma", vmin=LO, vmax=HI, rasterized=True)
    ax.tricontour(T, A, levels=LEVELS, colors="white", linewidths=0.45, alpha=0.75, linestyles="solid")
    for a in phi:
        ax.add_patch(Polygon(segment_outline(a), closed=True, fill=False, ec="white", lw=0.5, alpha=0.5))
        if arrows:  # magnetisation 2 phi + turn, drawn at the segment centre
            r = 0.5 * (RI + RO)
            cen, m = r * np.array([np.cos(a), np.sin(a)]), np.array([np.cos(2 * a + turn), np.sin(2 * a + turn)])
            L = 0.011
            ax.annotate(
                "",
                xy=cen + L * m,
                xytext=cen - L * m,
                arrowprops=dict(
                    arrowstyle="-|>",
                    color="white",
                    lw=1.5,
                    mutation_scale=9,
                    path_effects=[pe.withStroke(linewidth=3.0, foreground=fs.INK)],
                ),
            )
    ax.set_xlim(-R, R)
    ax.set_ylim(-R, R)
    ax.set_aspect("equal")
    ax.set_axis_off()
    if bar:
        fs.colorbar(ax, im, ticks, title="$|B|$ [T]")
    return im


fig, ax = plt.subplots(figsize=(4.4, 4.0))
draw(ax)
fs.scale_L(ax, 0.02, text="20 mm")
fs.label(ax, "16 segments")
fs.save(fig, out / "halbach_magnets.png", dpi=150)

card, cax = fs.card_axes()
draw(cax, bar=False, arrows=False)
cax.set_xlim(-R * 16 / 9, R * 16 / 9)
cax.set_aspect("equal")
fs.save_card(card, out / "halbach_magnets_card.png")

if make_gif:
    gif = fs.Gif(fps=10, dpi=100)
    fig, ax = plt.subplots(figsize=(4.6, 4.1))
    for turn in np.linspace(0.0, 2 * np.pi, 40, endpoint=False):  # 9 degrees a frame
        ax.clear()
        for a in fig.axes[1:]:
            a.remove()
        draw(ax, turn)
        fs.scale_L(ax, 0.02, text="20 mm")
        fs.label(ax, f"every magnet turned by {np.degrees(turn):.0f}°")
        gif.add(fig)
    gif.save(out / "halbach_magnets.gif", hold_last=1 / 10, colors=255)
