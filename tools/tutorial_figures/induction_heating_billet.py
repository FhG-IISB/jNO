"""Figures of the induction-heating tutorial: the section through the axis, the billet heating and the field around it.

The axis of the coil lies horizontally and the section is mirrored about it, so the picture reads as the billet cut open
along its axis. In the billet the temperature (inferno) is drawn, in the air around it the magnitude |A| of the complex
amplitude of the vector potential (BuPu), and the coil's eight turns as their cross-sections. |A| is the nodal magnitude of
the quadratic field, drawn on the mesh cut once more through its edge-midpoint nodes (where the P2 field is exactly the
piecewise-linear interpolant of its nodal values). Below the section, the temperature and the Joule heat along the radius
at the mid-plane z = 0: earlier steps in grey, the present one in colour.

    python induction_heating_billet.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from PIL import Image
from scipy.spatial import cKDTree

STEM = "induction_heating_billet"
data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pts, mp, cells, ptsT = data["points"], data["mesh_points"], data["triangles"], data["points_T"]
Ar, Ai, T, t = data["Ar"].astype(float), data["Ai"].astype(float), data["T"].astype(float), data["t"]
RB, ZB, R_IN, SIDE, RO, ZO, T0, W, SIG0, ALPHA = data["geometry"]
z_turns = data["z_turns"]
VZ, VR = 0.10, 0.10 * 9 / 16 / (1 + 0.0)  # the window: |z| < 0.1 m, |r| < 0.056 m (16:9, the card)

# the mesh cut through the edge midpoints: 4 sub-triangles per cell, indices into the P2 nodes
tree = cKDTree(pts)
vi = tree.query(mp)[1]
mid = lambda a, b: tree.query(0.5 * (mp[cells[:, a]] + mp[cells[:, b]]))[1]
v0, v1, v2, m01, m12, m02 = vi[cells[:, 0]], vi[cells[:, 1]], vi[cells[:, 2]], mid(0, 1), mid(1, 2), mid(0, 2)
sub = np.concatenate([np.c_[v0, m01, m02], np.c_[v1, m12, m01], np.c_[v2, m02, m12], np.c_[m01, m12, m02]])
mag = np.hypot(Ar, Ai) * 1e3  # mWb/m
air_node = ~((pts[:, 0] < RB + 1e-9) & (np.abs(pts[:, 1]) < ZB + 1e-9))
A_TICKS, A_LO, A_HI = fs.colorbar_ticks(0.0, float(np.percentile(mag[1:][:, air_node & (np.abs(pts[:, 1]) < VZ)], 99.5)))

cen = mp[cells].mean(axis=1)
inside = (cen[:, 0] < RB) & (np.abs(cen[:, 1]) < ZB)  # the billet's cells and the T nodes they use
vt = cKDTree(ptsT).query(mp)[1]
bil = vt[cells[inside]]
used = np.unique(bil)
T_LO, T_HI = (
    T0 - 273.15,
    float(np.ceil((T[:, used].max() - 273.15) / 50) * 50),
)  # the bar ends at the hottest value, rounded up
T_TICKS = [v for v in np.arange(100.0, T_HI + 1, 100.0)]
TEMP = mpl.colors.LinearSegmentedColormap.from_list("t", mpl.colormaps["inferno"](np.linspace(0.0, 0.93, 256)))
AIR = mpl.colors.LinearSegmentedColormap.from_list("a", mpl.colormaps["BuPu"](np.linspace(0.04, 0.80, 256)))
COPPER = fs.GREEN

# the mid-plane z = 0: the fields along the radius, read off the piecewise-linear interpolants of the nodal values
RAD = np.linspace(0.0, RB, 200)
plain_T = mtri.Triangulation(ptsT[:, 0], ptsT[:, 1], bil)
plain_A = mtri.Triangulation(pts[:, 0], pts[:, 1], sub)
rT = RAD * 1e3
Tm = np.stack([mtri.LinearTriInterpolator(plain_T, row)(RAD, 0 * RAD) for row in T]) - 273.15
Am = [mtri.LinearTriInterpolator(plain_A, f)(RAD, 0 * RAD) for f in np.concatenate([Ar, Ai])]
Am = np.stack(Am).reshape(2, len(t), -1)
Qm = 0.5 * SIG0 / (1 + ALPHA * (Tm + 273.15 - T0)) * W**2 * (Am[0] ** 2 + Am[1] ** 2) / 1e6  # MW/m^3
Q_HI = fs.colorbar_ticks(0.0, float(Qm[1:].max()))[2]
rA = rT


def mirrored(x, y, tri, sign):
    return mtri.Triangulation(x, sign * y, tri)


TRI_A = [mirrored(pts[:, 1], pts[:, 0], sub, s) for s in (1, -1)]
TRI_T = [mirrored(ptsT[:, 1], ptsT[:, 0], bil, s) for s in (1, -1)]


def draw_section(ax, k, *, bars=True, scale=True):
    for ta, tt in zip(TRI_A, TRI_T):
        ia = ax.tripcolor(ta, mag[max(k, 1)], shading="gouraud", cmap=AIR, vmin=A_LO, vmax=A_HI, rasterized=True)
        it = ax.tripcolor(tt, T[k] - 273.15, shading="gouraud", cmap=TEMP, vmin=T_LO, vmax=T_HI, rasterized=True)
    for sgn in (1, -1):
        for zc in z_turns:
            r0 = R_IN if sgn > 0 else -R_IN - SIDE
            ax.add_patch(mpl.patches.Rectangle((zc - SIDE / 2, r0), SIDE, SIDE, fc=COPPER, ec=fs.INK, lw=0.5, zorder=3))
    ax.add_patch(mpl.patches.Rectangle((-ZB, -RB), 2 * ZB, 2 * RB, fc="none", ec=fs.INK, lw=0.6, zorder=3))
    ax.axhline(0, color=fs.INK, lw=0.4, ls=(0, (6, 3)), zorder=2, alpha=0.35)
    ax.set_xlim(-VZ, VZ)
    ax.set_ylim(-VR, VR)
    ax.set_aspect("equal")
    ax.set_axis_off()
    if scale:
        fs.scale_L(ax, 0.02, "m")
    if bars:
        for x0, im, ticks, title in ((1.03, it, T_TICKS, "$^\\circ$C billet"), (1.17, ia, A_TICKS, "mWb/m air")):
            cax = ax.inset_axes([x0, 0.0, 0.025, 1.0])
            cb = ax.figure.colorbar(im, cax=cax)
            cb.outline.set_visible(False)
            cb.ax.tick_params(length=0, pad=2)
            cb.set_ticks(ticks)
            cb.ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            for lab in cb.ax.get_yticklabels():
                lab.set_fontstyle("italic")
            cb.ax.set_title(title, fontsize=mpl.rcParams["legend.fontsize"], pad=4, loc="left")


def draw_profile(ax, k, y, ylim, ylabel, colour):
    for j in range(1, len(t), 6):
        if j < k:
            ax.plot(*(y(j)), color=fs.MUTED, lw=0.6)
    ax.plot(*(y(max(k, 1) if ylabel.startswith("Joule") else k)), color=colour, lw=1.6)
    ax.set_xlim(0, RB * 1e3)
    ax.set_ylim(*ylim)
    ax.set_xlabel("radius (mm)")
    ax.set_ylabel(ylabel)


k = len(t) - 1
fig, ax = fs.card_axes()  # the card: the section at the end, cropped to 16:9
draw_section(ax, k, bars=False, scale=False)
card = fs.save_card(fig, out / f"{STEM}_card.png")
Image.open(card).convert("RGB").quantize(256, dither=Image.Dither.NONE).save(card, optimize=True)  # under 200 kB
print(f"[{STEM}] card written", flush=True)


def frame(fig, k):
    fig.clf()
    a0 = fig.add_axes([0.02, 0.40, 0.78, 0.50])
    a1 = fig.add_axes([0.095, 0.115, 0.38, 0.19])
    a2 = fig.add_axes([0.60, 0.115, 0.38, 0.19])
    draw_section(a0, k)
    fs.label(a0, f"t = {t[k]:.0f} s")
    draw_profile(a1, k, lambda j: (rT, Tm[j]), (0, T_HI), "billet $T$ ($^\\circ$C)", fs.VERMILLION)
    draw_profile(a2, k, lambda j: (rA, Qm[j]), (0, Q_HI), "Joule heat (MW/m$^3$)", fs.BLUE)
    for a in (a1, a2):
        a.grid(False)


if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    fig = plt.figure(figsize=(6.4, 4.6))
    step = int(sys.argv[sys.argv.index("--step") + 1]) if "--step" in sys.argv else 1
    for k in range(0, len(t), step):
        frame(fig, k)
        gif.add(fig)
    gif.save(out / f"{STEM}.gif", hold_last=1.5, colors=255)
    print(f"[{STEM}] gif written, {(out / f'{STEM}.gif').stat().st_size / 1e6:.2f} MB", flush=True)
