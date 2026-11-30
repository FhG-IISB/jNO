"""Figures of the microwave-oven tutorial: the field in the cavity and the temperature in the load, over the heating.

Left, the magnitude |E| of the complex amplitude of E_z (PuBuGn) over the whole cavity and the feeding guide, the
metal drawn as a thin line and the load outlined. Right, the temperature of the load alone (OrRd), on its own scale
and enlarged. |E| is the nodal magnitude of the quadratic field, drawn on the mesh cut once more through its
edge-midpoint nodes (where the P2 field is exactly the piecewise-linear interpolant of its nodal values).

    python microwave_oven_runaway.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from PIL import Image
from scipy.spatial import cKDTree

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pts, mp, cells, ptsT = data["points"], data["mesh_points"], data["triangles"], data["points_T"]
Er, Ei, T, t = data["Er"], data["Ei"], data["T"], data["t"]
LC, HC, A_G, L_G, XL, YL, RL, T0 = data["geometry"]
Y0, Y1 = (HC - A_G) / 2, (HC + A_G) / 2

# the mesh cut through the edge midpoints: 4 sub-triangles per cell, indices into the P2 nodes
tree = cKDTree(pts)
vi = tree.query(mp)[1]
mid = lambda a, b: tree.query(0.5 * (mp[cells[:, a]] + mp[cells[:, b]]))[1]
v0, v1, v2, m01, m12, m02 = vi[cells[:, 0]], vi[cells[:, 1]], vi[cells[:, 2]], mid(0, 1), mid(1, 2), mid(0, 2)
sub = np.concatenate([np.c_[v0, m01, m02], np.c_[v1, m12, m01], np.c_[v2, m02, m12], np.c_[m01, m12, m02]])
tri_E = mtri.Triangulation(pts[:, 0], pts[:, 1], sub)
mag = np.hypot(Er, Ei)  # (steps+1, nodes)
V_E = fs.colorbar_ticks(0.0, float(np.percentile(mag[1:], 99.9)))  # ticks, lo, hi: one range for every frame

# the load: the cells whose centroid lies in the disk, and the T nodes they use
cen = mp[cells].mean(axis=1)
inside = np.hypot(cen[:, 0] - XL, cen[:, 1] - YL) < RL
vt = cKDTree(ptsT).query(mp)[1]
tri_T = mtri.Triangulation(ptsT[:, 0], ptsT[:, 1], vt[cells[inside]])
used = np.unique(vt[cells[inside]])
T_TICKS, T_LO, T_HI = fs.colorbar_ticks(T0 - 273.15, float(T[:, used].max()) - 273.15 + 1e-9)
th = np.linspace(0, 2 * np.pi, 200)
metal = np.array([(-L_G, Y0), (0, Y0), (0, 0), (LC, 0), (LC, HC), (0, HC), (0, Y1), (-L_G, Y1)])


def draw_E(ax, k, *, bar=True, scale=True):
    im = ax.tripcolor(
        tri_E,
        mag[max(k, 1)],  # step 0 is the start: no field yet, so the first frame shows step 1's
        shading="gouraud",
        cmap="PuBuGn",
        vmin=V_E[1],
        vmax=V_E[2],
        rasterized=True,
    )
    ax.plot(*metal.T, color=fs.INK, lw=0.7, solid_joinstyle="miter")
    ax.plot(XL + RL * np.cos(th), YL + RL * np.sin(th), color=fs.INK, lw=0.7)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_xlim(-L_G, LC)
    ax.set_ylim(0, HC)
    if scale:
        fs.scale_L(ax, 0.1, "m")
    if bar:
        fs.colorbar(ax, im, V_E[0], title="V/m")


def draw_T(ax, k, *, bar=True, scale=True):
    im = ax.tripcolor(tri_T, T[k] - 273.15, shading="gouraud", cmap="OrRd", vmin=T_LO, vmax=T_HI, rasterized=True)
    ax.plot(XL + RL * np.cos(th), YL + RL * np.sin(th), color=fs.INK, lw=0.7)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_xlim(XL - 1.05 * RL, XL + 1.05 * RL)
    ax.set_ylim(YL - 1.05 * RL, YL + 1.05 * RL)
    if scale:
        fs.scale_L(ax, 0.02, "m")
    if bar:
        fs.colorbar(ax, im, T_TICKS, title="$^\\circ$C")


k = len(t) - 1
fig, ax = fs.card_axes()  # the card: |E| with the hot load drawn over it, cropped to 16:9
draw_E(ax, k, bar=False, scale=False)
ax.tripcolor(tri_T, T[k] - 273.15, shading="gouraud", cmap="OrRd", vmin=T_LO, vmax=T_HI, rasterized=True)
w = LC + L_G
ax.set_xlim(-L_G, LC)
ax.set_ylim(HC / 2 - w / (16 / 9) / 2, HC / 2 + w / (16 / 9) / 2)
ax.set_aspect("auto")
card = fs.save_card(fig, out / "microwave_oven_runaway_card.png")
Image.open(card).convert("RGB").quantize(256, dither=Image.Dither.NONE).save(card, optimize=True)  # under 200 kB

if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    fig = plt.figure(figsize=(6.4, 3.2))
    for k in range(0, len(t), 2):  # every other step keeps the file under 2 MB
        fig.clf()
        a1 = fig.add_axes([0.03, 0.12, 0.56, 0.76])
        a2 = fig.add_axes([0.72, 0.22, 0.2, 0.5])
        draw_E(a1, k)
        draw_T(a2, k)
        fs.label(a1, f"electric field $|E|$,  t = {t[k]:.0f} s")
        fs.label(a2, "load temperature")
        gif.add(fig)
    gif.save(out / "microwave_oven_runaway.gif", hold_last=1.5, colors=255)
