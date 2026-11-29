"""Figures of the ship in waves: the hull girder coloured by its axial stress, riding on the computed wave.

The data holds the solved fields as two parts, c cos(wt) + s sin(wt), so every frame is an exact linear
combination at the phase wt: the wave surface eta = -psi / g, the ship's displacement and its sigma_xx. The
rigid motion of the ship (a least-squares translation and rotation of the displacement) is drawn true to
scale; what is left, the bending of the hull, is magnified so that it can be seen. The wave is drawn at its
true elevation. The colour is sigma_xx in MPa.

    python ship_in_waves.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from matplotlib.colors import LinearSegmentedColormap

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
V, cells, U, S = (
    data[k].astype(float) if k != "cells" else data[k] for k in ("vertices", "cells", "displacement", "sigma_xx")
)
outline, sx, psi = data["outline"], data["surface_x"], data["surface_psi"]
A_W, L, W, G, H = data["wave"]

# the rigid part of the displacement: translation (tx, tz) and rotation r about the origin, per cos / sin part
rigid = np.zeros((2, 3))  # translation (x, z) and rotation
elastic = np.zeros_like(U)
for i in range(2):
    M = np.zeros((2 * len(V), 3))
    M[0::2, 0], M[1::2, 1] = 1, 1
    M[0::2, 2], M[1::2, 2] = -V[:, 1], V[:, 0]
    rigid[i] = np.linalg.lstsq(M, U[i].reshape(-1), rcond=None)[0]
    elastic[i] = U[i] - (M @ rigid[i]).reshape(-1, 2)
rigid[:, 0] = 0  # surge is held by the springs; the ship is drawn at its place
at = lambda f, th: f[0] * np.cos(th) + f[1] * np.sin(th)  # a (cos, sin) pair at the phase th
move = lambda P, th: (lambda t, r: P + t + r * np.stack([-P[:, 1], P[:, 0]], 1))(at(rigid[:, :2], th), at(rigid[:, 2], th))
bend = np.abs(elastic).max()
MAG = float(max(1, np.floor(1.2 / bend / 10) * 10)) if bend < 0.12 else 1.0  # bending shows as about 1.2 m
smax = max(
    np.percentile(np.abs(at(S, th)), 97) for th in np.linspace(0, 2 * np.pi, 25)
)  # the colours span the usual stress; corners clip
ticks, vlo, vhi = fs.value_range(np.array([-smax, smax]))
# own colour map: tension warm, compression cool, grey through zero (a hull is steel, not a heat map)
CMAP = LinearSegmentedColormap.from_list("hull", ["#1B5E9E", "#7FB2D9", "#D8DCE0", "#E8A07A", "#B8412B"])
SEA, SEA_EDGE = "#CFE5F4", "#3B7DB5"
ZBOT = -45.0


def draw(ax, th, *, bar=True, xlim=(-85, 85), ylim=None):
    ax.cla()
    ax.set_axis_off()
    eta = -at(psi, th) / G
    ax.fill_between(sx, ZBOT, eta, color=SEA, lw=0, zorder=1)
    ax.plot(sx, eta, color=SEA_EDGE, lw=1.2, zorder=2)
    pts = move(V, th) + (MAG * at(elastic, th)) - at(rigid[:, :2], th) * 0  # rigid at scale 1, bending magnified
    hull = move(outline, th)
    ax.fill(*hull.T, color="#F4F5F6", zorder=3)  # the hull's inside is dry
    tri = mtri.Triangulation(pts[:, 0], pts[:, 1], cells)
    im = ax.tripcolor(tri, at(S, th), shading="gouraud", cmap=CMAP, vmin=vlo, vmax=vhi, rasterized=True, zorder=4)
    ax.plot(*np.vstack([hull, hull[:1]]).T, color=fs.INK, lw=0.5, zorder=5)
    ax.set_aspect("equal")
    ax.set_xlim(*xlim)
    ax.set_ylim(*(ylim or (ZBOT, ZBOT + (xlim[1] - xlim[0]) * 9 / 16)))
    if bar:
        fs.colorbar(ax, im, ticks, title=r"$\sigma_{xx}$ (MPa)")
    return im


def note(ax, th):
    ax.text(
        0.0,
        1.02,
        rf"wave elevation $\times$1, hull bending $\times${MAG:g},  $\omega t$ = {np.degrees(th) % 360:3.0f}°",
        transform=ax.transAxes,
        fontsize=plt.rcParams["legend.fontsize"],
        color=fs.INK,
        va="bottom",
    )


# still: the instant of the largest hogging moment (the crest amidships), then the sagging one
Mc, Ms = data["moment"]
th_hog = np.arctan2(Ms, Mc)
fig, ax = plt.subplots(figsize=(6.4, 2.9))
draw(ax, th_hog, xlim=(-80, 80), ylim=(-22, 32))
note(ax, th_hog)
fs.scale_L(ax, 20, "m")
fs.save(fig, out / "ship_in_waves.png")

fig, ax = fs.card_axes()
draw(ax, th_hog, bar=False, xlim=(-64, 64), ylim=(-30, 42))
fs.save_card(fig, out / "ship_in_waves_card.png")

if make_gif:
    n = 48  # one wave period, a frame every 7.5 degrees
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    fig.subplots_adjust(left=0.01, right=0.9, top=0.93, bottom=0.01)
    gif = fs.Gif(fps=12)
    for k in range(n):
        th = th_hog + 2 * np.pi * k / n
        draw(ax, th, xlim=(-70, 70), ylim=(-26, 37))
        note(ax, th)
        gif.add(fig)
    gif.save(out / "ship_in_waves.gif")
