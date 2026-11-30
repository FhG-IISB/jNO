"""Figures of the balloon tutorial: the wall's cross-section while it is inflated, beside the pressure curve.

Left: the meridian section of the wall (the computed quarter, mirrored about the axis and the equator), drawn at the
computed displacement, coloured by the hoop stretch (current over reference distance from the centre, which is the
hoop stretch of the spherical solution, evaluated at the mesh nodes from the computed displacement). Right: the
pressure the solver read as the reaction at the inner wall against the inner stretch, the exact curve dashed, a marker
at the instant drawn on the left. Every frame is one solve of the continuation, nothing is interpolated in between.

    python inflating_balloon.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
X, cells, U = data["points"], data["cells"], data["displacement"]  # vertices (nv, 2), triangles, (frames, nv, 2)
stretch_in, p_fem, p_ex_a, p_ex = data["inner_stretch"], data["pressure"], data["exact_stretch"], data["exact_pressure"]
CMAP = "PuRd"
rho0 = np.hypot(*X.T)
hoop = lambda k: np.hypot(X[:, 0] + U[k, :, 0], X[:, 1] + U[k, :, 1]) / rho0  # current / reference distance from the centre
vmax = float(hoop(len(U) - 1).max())
reach = 1.04 * float(np.hypot(X[:, 0] + U[-1, :, 0], X[:, 1] + U[-1, :, 1]).max())

# the quarter mirrored into the four quadrants, one triangulation
mirrors = [(1, 1), (-1, 1)]  # the meridian section above the equator plane: a half ring, an arch
Cm = np.concatenate([cells + i * len(X) for i in range(len(mirrors))])


def section(ax, k, *, bar=True, scale=True, outline=True, window=None):
    d = np.concatenate([(X + U[k]) * np.array(m) for m in mirrors])
    tri = mtri.Triangulation(d[:, 0], d[:, 1], Cm)
    fs.field(ax, tri, np.tile(hoop(k), len(mirrors)), vmin=1.0, vmax=vmax, cmap=CMAP, scale=False, bar=bar)
    th = np.linspace(0, np.pi, 200)
    for radius in (1.0, 1.3) if outline else ():  # the unloaded wall, dashed
        ax.plot(radius * np.cos(th), radius * np.sin(th), color=fs.MUTED, lw=0.5, ls=(0, (3, 2)), zorder=3)
    x0, x1, y0, y1 = window or (-reach, reach, 0.0, reach)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    if scale:
        fs.scale_L(ax, 0.5, "A")


def curve(ax, k):
    ax.plot(p_ex_a, p_ex, **fs.REFERENCE, label="exact")
    ax.plot(stretch_in[: k + 1], p_fem[: k + 1], color=fs.ORANGE, lw=1.4, label="computed")
    ax.plot(stretch_in[k], p_fem[k], marker="o", color=fs.ORANGE, markeredgecolor="white", markeredgewidth=0.8, ms=7)
    ax.set_xlim(1.0, stretch_in[-1])
    ax.set_ylim(0.0, 0.36)
    ax.set_xlabel("inner stretch $a/A$")
    ax.set_ylabel("pressure $p/\\mu$")
    fs.legend(ax)


def panels():
    fig = plt.figure(figsize=(6.4, 3.3))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0])
    return fig, fig.add_subplot(gs[0]), fig.add_subplot(gs[1])


k_still = int(np.argmin(np.abs(stretch_in - 1.7)))  # a state past the pressure maximum
fig, a1, a2 = panels()
section(a1, k_still)
fs.label(a1, "hoop stretch")
curve(a2, k_still)
fs.save(fig, out / "inflating_balloon.png")

fig, ax = fs.card_axes()
section(ax, k_still, bar=False, scale=False, outline=False, window=(-1.15, 1.15, 0.8, 0.8 + 2.3 * 9 / 16))
ax.set_aspect("auto")
fs.save_card(fig, out / "inflating_balloon_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    fig, a1, a2 = panels()
    for k in np.unique(np.linspace(0, len(U) - 1, 100).astype(int)):
        for a in fig.axes:
            a.remove()
        a1, a2 = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)
        section(a1, k)
        fs.label(a1, f"hoop stretch,  inner stretch {stretch_in[k]:.2f}")
        curve(a2, k)
        gif.add(fig)
    gif.save(out / "inflating_balloon.gif", hold_last=1.5, colors=255)
