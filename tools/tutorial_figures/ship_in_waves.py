"""Figures of the ship tutorial: the sea surface over the horizontal plane as a lit 3-D surface, the ship afloat in it.

The tank solve gives the complex amplitude psi of phi_t at the surface nodes, as three parts: the incident wave, the
wave the held hull scatters, and the waves the heaving, pitching, surging hull radiates. The sea is their sum,
eta = -psi / g, interpolated (linearly, as the P1 solve is) onto a regular grid over the half y >= 0 and mirrored; each
frame is eta(t) = Re(eta e^{i w t}). The ship is the computed hull's plan with the above-water structure drawn on it
(topsides, deck, deckhouse, funnel: for orientation, not part of the model), moved by the computed motion; the deck
is coloured by the computed deck stress at its station.
Vertical displacements (waves, heave, pitch, surge) are drawn EXAG times larger; lengths, beam, draft and
freeboard are true. The strip under the sea is the hull girder's deck stress, sigma(x, t) = Re(sigma e^{i w t}).

    python ship_in_waves.py DATA.npz OUT_DIR [--gif]
"""

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from matplotlib import cm
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy import ndimage

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
A_W, LAM, W, G, H, K = data["wave"]
L, B, T, FB = data["ship"]
XG, ZG = data["centre"]
X = data["motion"]  # surge, heave, pitch (complex)
XST, SIGMA, HB = data["stations"], data["sigma_deck"], data["half_beam"]
EXAG = 4.0
RELIEF = 1.6  # vertical displacements drawn this many times larger
CMAP = "BrBG"
PERIOD = 2 * np.pi / W

# ---- the sea on a grid (y >= 0, mirrored) ------------------------------------------------------------------------
sn = data["surface_nodes"]
tri = mtri.Triangulation(sn[:, 0], sn[:, 1], data["surface_triangles"])
eta_hat = -(data["psi_incident"] + data["psi_scattered"] + data["psi_radiated"]) / G
XV, YV, DX = 85.0, 42.0, 0.8
gx, gy = np.arange(-XV, XV + 1e-9, DX), np.arange(0, YV + 1e-9, DX)
GX, GY = np.meshgrid(gx, gy)
hole = mtri.LinearTriInterpolator(tri, eta_hat.real)(GX, GY).mask  # the waterplane: the hull covers it
_, near = ndimage.distance_transform_edt(hole, return_indices=True)  # filled from the nearest sea point, so no gap shows


def fill(f):
    g = np.ma.filled(mtri.LinearTriInterpolator(tri, f)(GX, GY), 0.0)[tuple(near)]
    for _ in range(200):  # relax the filled cells towards their neighbours: a smooth, quiet patch under the hull
        pad = np.pad(g, 1, mode="edge")
        g = np.where(hole, 0.25 * (pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:]), g)
    return g


grid = lambda psi: -(fill(psi.real) + 1j * fill(psi.imag)) / G
ETA = grid(data["psi_incident"] + data["psi_scattered"] + data["psi_radiated"])
ETA_SHIP = grid(data["psi_scattered"] + data["psi_radiated"])  # what the ship adds: reflected, shadowed and radiated waves
mirror = lambda f: np.concatenate([f[:0:-1], f], axis=0)  # y from -YV to YV
ETA, ETA_SHIP = mirror(ETA), mirror(ETA_SHIP)
GXF = np.concatenate([GX[:0:-1], GX], axis=0)
GYF = np.concatenate([-GY[:0:-1], GY], axis=0)
COLOUR = os.environ.get("SHIPCOL", "total")
A_C = A_W if COLOUR == "total" else 0.45
norm = Normalize(-A_C, A_C)
LIGHT = np.array([-0.5, -0.6, 0.8]) / np.linalg.norm([-0.5, -0.6, 0.8])


def lit(normals, base=0.5):
    shade = np.clip(normals @ LIGHT, 0, 1)
    return np.clip(1 + 1.0 * (shade - LIGHT[2]), base, 1.0)


# ---- the ship above the water, in body axes (x forward is +x, the bow at -x) -------------------------------------
def ship_polys():
    xs = np.linspace(-L / 2, L / 2, 61)
    hb = np.interp(xs, XST, HB)
    deck = FB + 1.2 * np.clip((-xs - L / 4) / (L / 4), 0, 1) ** 2  # the bow is raised a little (sheer)
    low = -1.2  # the topsides reach a little below the waterline, so no gap shows as the sea moves
    polys = []
    for s in (1, -1):
        for i in range(len(xs) - 1):  # topsides
            polys.append(
                (
                    [
                        (xs[i], s * hb[i], low),
                        (xs[i + 1], s * hb[i + 1], low),
                        (xs[i + 1], s * hb[i + 1], deck[i + 1]),
                        (xs[i], s * hb[i], deck[i]),
                    ],
                    "side",
                )
            )
    for i in range(len(xs) - 1):  # deck
        polys.append(
            (
                [
                    (xs[i], -hb[i], deck[i]),
                    (xs[i + 1], -hb[i + 1], deck[i + 1]),
                    (xs[i + 1], hb[i + 1], deck[i + 1]),
                    (xs[i], hb[i], deck[i]),
                ],
                "deck",
            )
        )
    polys.append(
        ([(L / 2, -hb[-1], low), (L / 2, hb[-1], low), (L / 2, hb[-1], deck[-1]), (L / 2, -hb[-1], deck[-1])], "side")
    )  # transom

    def box(x0, x1, hw, z0, z1, kind):
        c = lambda x, y, z: (x, y, z)
        return [
            ([c(x0, -hw, z0), c(x1, -hw, z0), c(x1, -hw, z1), c(x0, -hw, z1)], kind),
            ([c(x0, hw, z0), c(x1, hw, z0), c(x1, hw, z1), c(x0, hw, z1)], kind),
            ([c(x0, -hw, z0), c(x0, hw, z0), c(x0, hw, z1), c(x0, -hw, z1)], kind),
            ([c(x1, -hw, z0), c(x1, hw, z0), c(x1, hw, z1), c(x1, -hw, z1)], kind),
            ([c(x0, -hw, z1), c(x1, -hw, z1), c(x1, hw, z1), c(x0, hw, z1)], "roof" if kind == "house" else kind),
        ]

    z0 = FB
    polys += box(8.0, 22.0, 0.30 * B, z0, z0 + 4.2, "house")  # deckhouse aft of amidships
    polys += box(12.0, 17.0, 0.30 * B, z0 + 4.2, z0 + 6.2, "house")  # the bridge on top
    polys += box(14.0, 16.5, 0.10 * B, z0 + 6.2, z0 + 8.6, "funnel")
    polys += box(-22.0, -21.2, 0.34 * B, z0, z0 + 1.0, "side")  # a low bulwark ahead of the deck, at the forecastle
    return polys


SHIP = ship_polys()
BASE = {"side": "#3B4A5C", "deck": "#C9CFD6", "house": "#F2F4F6", "roof": "#DADFE5", "funnel": "#E69F00"}
SHIP_V = [np.array(p) for p, _ in SHIP]
SHIP_RGB = np.array([mpl_c for mpl_c in (plt.matplotlib.colors.to_rgb(BASE[k]) for _, k in SHIP)])
DECK = np.array([k == "deck" for _, k in SHIP])  # deck panels: coloured by the deck stress at their station
X_FACE = np.array([p[:, 0].mean() for p in SHIP_V])
S_MAX = float(np.abs(SIGMA).max())
S_NORM = plt.Normalize(-S_MAX, S_MAX)
S_CMAP = plt.get_cmap("RdBu_r")  # tension red, compression blue


def move(P, phase):
    """Body points (N,3) -> world: heave, pitch about the centre of gravity and surge of Re(X e^{i phase}), drawn EXAG times larger."""
    u, w, th = (np.real(X[k] * np.exp(1j * phase)) for k in range(3))
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    return np.stack([x + EXAG * (u - th * (z - ZG)), y, z + EXAG * (w + th * (x - XG))], 1)


def frame_polys(phase):
    eta = EXAG * np.real(ETA * np.exp(1j * phase))
    P = np.stack([GXF, GYF, eta], -1)
    quad = np.stack([P[:-1, :-1], P[:-1, 1:], P[1:, 1:], P[1:, :-1]], 2)  # (ny-1, nx-1, 4, 3)
    ok = np.isfinite(quad[..., 2]).all(-1)
    flat = quad * np.array([1, 1, RELIEF])  # the light sees the relief RELIEF times steeper than the geometry drawn
    n = np.cross(flat[:, :, 2] - flat[:, :, 0], flat[:, :, 3] - flat[:, :, 1])
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    n *= np.where(n[..., 2:3] < 0, -1, 1)
    z_mean = np.real((ETA if COLOUR == "total" else ETA_SHIP) * np.exp(1j * phase))
    z_mean = 0.25 * (z_mean[:-1, :-1] + z_mean[:-1, 1:] + z_mean[1:, 1:] + z_mean[1:, :-1])
    rgb = plt.get_cmap(CMAP)(norm(z_mean))[..., :3] * lit(n)[..., None]
    sv = np.array([move(p, phase) for p in SHIP_V])  # (faces, 4, 3)
    sn_ = np.array([np.cross(v[2] - v[0], v[3] - v[1]) for v in sv])
    sn_ /= np.linalg.norm(sn_, axis=1, keepdims=True) + 1e-12
    shade = np.clip(np.abs(sn_ @ LIGHT), 0, 1)
    sig = np.interp(X_FACE, XST, np.real(SIGMA * np.exp(1j * phase)))  # sigma_xx(x, t) at each panel's station
    base = np.where(DECK[:, None], S_CMAP(S_NORM(sig))[:, :3], SHIP_RGB)
    scols = base * np.clip(0.55 + 0.45 * shade, 0, 1)[:, None]
    return list(quad[ok]), rgb[ok], list(sv), scols


Z_LO, Z_HI = -EXAG * 2.2 * A_W, FB + 9.5
BOX = (2 * XV, 2 * YV, 2 * XV * 0.2)


def draw_sea(ax, phase):
    sea, sea_c, ship, ship_c = frame_polys(phase)
    for z_order, (polys, colors) in enumerate(((sea, sea_c), (ship, ship_c))):  # the ship after the sea: drawn over it
        ax.add_collection3d(
            Poly3DCollection(polys, facecolors=colors, edgecolors="none", linewidths=0, antialiased=False, zorder=z_order)
        )
    ax.set_xlim(-XV, XV)
    ax.set_ylim(-YV, YV)
    ax.set_zlim(Z_LO, Z_LO + 2 * XV * 0.2)
    ax.set_box_aspect(BOX, zoom=2.5)
    ax.view_init(elev=26, azim=-62)
    ax.set_axis_off()


def thin_bar(fig, rect):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax)
    cax.grid(False)
    cb.outline.set_visible(False)
    cb.minorticks_off()
    cb.ax.tick_params(length=0, pad=2)
    ticks = [-A_C, 0, A_C]
    cb.set_ticks(ticks)
    cb.ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
    for lab in cb.ax.get_yticklabels():
        lab.set_fontstyle("italic")
    cb.ax.set_title("$\\eta$ (m)", fontsize=fs.mpl.rcParams["legend.fontsize"], pad=4)


def frame(phase, size=(6.4, 3.6)):
    fig = plt.figure(figsize=size, layout=None)
    ax = fig.add_axes([-0.02, 0.10, 0.92, 0.95], projection="3d", computed_zorder=False)
    draw_sea(ax, phase)
    thin_bar(fig, [0.905, 0.42, 0.014, 0.4])
    sx = fig.add_axes([0.10, 0.045, 0.62, 0.15])
    s = np.real(SIGMA * np.exp(1j * phase))
    sx.fill_between(XST, 0, s, where=s >= 0, color=S_CMAP(0.85), lw=0, interpolate=True)  # the deck's colours
    sx.fill_between(XST, 0, s, where=s <= 0, color=S_CMAP(0.15), lw=0, interpolate=True)
    sx.plot(XST, s, color=fs.INK, lw=0.8)
    sx.axhline(0, color=fs.INK, lw=0.5)
    sx.set_xlim(-L / 2, L / 2)
    sx.set_ylim(-1.15 * S_MAX, 1.15 * S_MAX)
    for sp in ("top", "right", "bottom"):
        sx.spines[sp].set_visible(False)
    sx.set_xticks([])
    sx.set_yticks([-S_MAX, 0, S_MAX])
    sx.set_yticklabels([f"{-S_MAX:.1f}", "0", f"{S_MAX:.1f}"], fontsize=fs.mpl.rcParams["legend.fontsize"], style="italic")
    sx.tick_params(length=0, pad=2)
    sx.grid(False)
    fig.text(
        0.74,
        0.12,
        "deck stress $\\sigma_{xx}$ (MPa)\nred tension, blue compression",
        fontsize=fs.mpl.rcParams["legend.fontsize"],
        va="center",
    )
    fig.text(0.02, 0.94, f"$t/T$ = {phase / (2 * np.pi) % 1:.2f}", fontsize=fs.mpl.rcParams["legend.fontsize"])
    return fig


# ---- the gallery card, the animation ----------------------------------------------------------------------------
PH_CARD = 2 * np.pi * 0.15
fig = plt.figure(figsize=fs.SIZE["card"], layout=None)
ax = fig.add_axes([-0.12, -0.2, 1.24, 1.5], projection="3d", computed_zorder=False)
draw_sea(ax, PH_CARD)
ax.set_box_aspect(BOX, zoom=2.7)
fs.save_card(fig, out / "ship_in_waves_card.png")

if make_gif:
    N = int(os.environ.get("SHIPN", 64))
    gif = fs.Gif(fps=24, dpi=92)
    for k in range(N):
        fig = frame(2 * np.pi * k / N)
        gif.add(fig)
        plt.close(fig)
    gif.save(out / "ship_in_waves.gif", hold_last=0.0, colors=255)

# ---- the second figure: the hull girder from the side, at the hogging and the sagging instant -------------------------
ZREF = (FB - T) / 2
M_MID = data["moment"][len(XST) // 2]
fig, axes = plt.subplots(2, 1, figsize=(6.4, 3.3), layout=None)
fig.subplots_adjust(left=0.02, right=0.88, top=0.99, bottom=0.04, hspace=0.0)
bx, bz = np.meshgrid(np.linspace(-L / 2, L / 2, 241), np.linspace(-T, FB + 1.3, 60))
deck = FB + 1.2 * np.clip((-bx - L / 4) / (L / 4), 0, 1) ** 2
S_NORM = Normalize(-S_MAX, S_MAX)
yrow = int(np.argmin(np.abs(GYF[:, 0])))
sea_x = GXF[yrow]
top_x = np.linspace(-L / 2, L / 2, 61)
top_z = FB + 1.2 * np.clip((-top_x - L / 4) / (L / 4), 0, 1) ** 2
outline = np.vstack(
    [[(-L / 2, -T + 1.5), (-L / 2 + 3, -T), (L / 2, -T)], np.stack([top_x, top_z], 1)[::-1], [(-L / 2, -T + 1.5)]]
)  # the side view
for ax, (name, ph) in zip(axes, (("sagging", -np.angle(M_MID)), ("hogging", np.pi - np.angle(M_MID)))):
    u, w, th = (np.real(X[k] * np.exp(1j * ph)) for k in range(3))  # the true motion at this instant
    world = lambda x_, z_: (x_ - th * (z_ - ZG) + u, z_ + w + th * (x_ - XG))
    sig = (
        np.real(np.interp(bx, XST, SIGMA) * np.exp(1j * ph)) * (bz - ZREF) / (FB - ZREF)
    )  # beam theory: linear over the depth
    eta = np.real(ETA[yrow] * np.exp(1j * ph))
    ax.fill_between(sea_x, -9, eta, color="#DCE8EF", lw=0)
    ax.plot(sea_x, eta, color=fs.INK, lw=0.6, zorder=1)
    ax.pcolormesh(
        *world(bx, bz),
        np.ma.array(sig, mask=bz > deck),
        cmap="RdBu_r",
        norm=S_NORM,
        shading="gouraud",
        rasterized=True,
        zorder=2,
    )
    ax.plot(*world(*outline.T), color=fs.INK, lw=0.8, zorder=3)
    ax.set_xlim(-0.78 * L, 0.78 * L)
    ax.set_ylim(-7.5, FB + 3.2)
    ax.set_aspect("equal")
    ax.set_axis_off()
    fs.label(ax, f"{name}")
cax = fig.add_axes([0.905, 0.2, 0.014, 0.6])
cb = fig.colorbar(cm.ScalarMappable(norm=S_NORM, cmap="RdBu_r"), cax=cax)
cb.outline.set_visible(False)
cb.ax.tick_params(length=0, pad=2)
cb.set_ticks([-S_MAX, 0, S_MAX])
cb.ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}" if v else "0")
cb.ax.set_title("$\\sigma_{xx}$ (MPa)", fontsize=fs.mpl.rcParams["legend.fontsize"], pad=14)
fs.save(fig, out / "ship_in_waves_girder.png", dpi=170)
