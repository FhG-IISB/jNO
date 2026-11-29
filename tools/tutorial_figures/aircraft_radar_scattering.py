"""Figures of the aircraft radar tutorial: the radar wave over one period with and without the designed coating, the echo
width of three coatings, and the coating drawn along the outline.

The solves give the complex scattered field u_s on the quadratic mesh nodes; the total field at time t is
Re((u_s + u_inc) exp(-i omega t)) with the incident wave u_inc = exp(i k x), so a frame is exact. The quadratic field is
drawn on the mesh with every triangle cut into four (the edge midpoints are nodes of the quadratic space).

    python aircraft_radar_scattering.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm
from matplotlib.patches import Polygon
from PIL import Image
from scipy.spatial import cKDTree
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.ops import unary_union

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
K, LH = data["geometry"]
pts, tris = data["points"], data["triangles"]


def refined(points, tris):
    """Every triangle cut into four through the quadratic nodes at its edge midpoints."""
    tree = cKDTree(points)
    mid = lambda a, b: tree.query((points[a] + points[b]) / 2)[1]
    a, b, c = tris.T
    ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
    return mtri.Triangulation(
        points[:, 0], points[:, 1], np.r_[np.c_[a, ab, ca], np.c_[ab, b, bc], np.c_[ca, bc, c], np.c_[ab, bc, ca]]
    )


tri = refined(pts, tris)
parts = [data["fuselage"], data["wings"], data["tail"]]
outline = ShapelyPolygon(unary_union([ShapelyPolygon(p).buffer(0) for p in parts]).exterior)
ring = np.asarray(outline.exterior.coords)
CMAP, NFRAMES, VMAX = "PRGn", 30, 1.6
inc = np.exp(1j * K * pts[:, 0])  # the radar wave travels along +x, towards the nose
fields = {"bare": data["u_bare"].astype(complex), "coated": data["u_designed"].astype(complex)}
phase = lambda z, j: (z * np.exp(-2j * np.pi * j / NFRAMES)).real  # Re(u exp(-i omega t)), t = j T / NFRAMES


def draw_plane(ax, face="#EDF2F4"):
    ax.add_patch(Polygon(ring, closed=True, facecolor=face, edgecolor=fs.INK, lw=0.7, zorder=5))


def panels(j, *, bars=True, size=(6.4, 3.3)):
    fig, axes = plt.subplots(1, 2, figsize=size)
    for ax, (name, u_s) in zip(axes, fields.items()):
        ax.tripcolor(tri, phase(u_s + inc, j), shading="gouraud", cmap=CMAP, vmin=-VMAX, vmax=VMAX, rasterized=True)
        draw_plane(ax)
        ax.set_xlim(-LH, LH)
        ax.set_ylim(-LH, LH)
        ax.set_aspect("equal")
        ax.set_axis_off()
        fs.label(ax, "bare aircraft" if name == "bare" else "designed coating")
        if name == "bare":
            fs.scale_L(ax, 2.0, "wavelengths")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.01, wspace=0.03)
    return fig


# ---- the card: the field the bare aircraft scatters, edge to edge ----
fig, ax = fs.card_axes()
ax.tripcolor(
    tri, phase(fields["bare"], 0), shading="gouraud", cmap=CMAP, vmin=-VMAX * 0.8, vmax=VMAX * 0.8, rasterized=True
)
draw_plane(ax, face="white")
ax.set_xlim(-LH, LH)
ax.set_ylim(-LH * 9 / 16, LH * 9 / 16)
ax.set_aspect("auto")
card = fs.save_card(fig, out / "aircraft_radar_scattering_card.png")
Image.open(card).convert("RGB").quantize(colors=255, dither=Image.Dither.NONE).save(card, optimize=True)

# ---- the echo width: all angles for a nose-on radar, and the monostatic echo against the radar direction ----
db = lambda s: 10 * np.log10(np.maximum(s, 1e-12))
names = [("bare", "bare conductor"), ("uniform", "uniform coating"), ("designed", "designed coating")]
fig = plt.figure(figsize=(6.4, 2.9))
pol = fig.add_axes([0.09, 0.04, 0.38, 0.84], projection="polar")
phis = np.r_[data["phis"], data["phis"][:1] + 2 * np.pi]
FLOOR = -30.0
for i, (key, name) in enumerate(names):
    s = db(data[f"sigma_{key}"])
    pol.plot(
        phis, np.maximum(np.r_[s, s[:1]], FLOOR) - FLOOR, color=fs.CYCLE[[0, 1, 2][i]], ls=fs.DASHES[i], lw=1.1, label=name
    )
pol.set_ylim(0, 50)
pol.set_yticks([10, 20, 30, 40])
pol.set_yticklabels([f"{v + FLOOR:.0f}" for v in (10, 20, 30, 40)], fontsize=6.5, color=fs.MUTED)
pol.set_xticks(np.deg2rad([0, 90, 180, 270]))
pol.set_xticklabels(["", "", "", ""])
pol.grid(color=fs.FAINT, lw=0.6)
pol.spines["polar"].set_visible(False)
pol.text(np.pi, 60, "radar", ha="center", va="center", fontsize=8, color=fs.INK)
fs.label(pol, "echo width over all angles (dB re wavelength)")
mono = fig.add_axes([0.62, 0.17, 0.36, 0.5])
for i, (key, name) in enumerate(names):
    fs.line(mono, data["sweep_deg"], db(data[f"mono_{key}"]), i, label=name, markers=True, ms=3.5, lw=1.0)
mono.axvspan(0, 30, color=fs.FAINT, zorder=0)
mono.set_xlabel("radar direction off the nose (degrees)")
mono.set_ylabel("monostatic echo width (dB)")
mono.set_xlim(0, 60)
mono.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=1, borderaxespad=0, fontsize=6.5)
fs.tidy(mono)  # fs.save would tidy the polar axes too, which have no left spine
fig.savefig(out / "aircraft_radar_scattering.png", dpi=170, facecolor="white")
plt.close(fig)

# ---- the coating along the outline: sheet resistance and spacer thickness of the Salisbury cell at every point ----
body, rho, spacer = data["body_xy"], data["rho"], data["spacer"]
nearest = cKDTree(body).query(ring)[1]
segments = np.stack([ring[:-1], ring[1:]], axis=1)
seg_idx = nearest[:-1]


def coated_outline(ax, values, cmap, norm, lw=3.0):
    ax.add_patch(Polygon(ring, closed=True, facecolor="#F5F7F8", edgecolor="none", zorder=1))
    lc = LineCollection(segments, array=values[seg_idx], cmap=cmap, norm=norm, linewidths=lw, capstyle="round", zorder=3)
    ax.add_collection(lc)
    ax.set_xlim(ring[:, 0].min() - 0.4, ring[:, 0].max() + 0.4)
    ax.set_ylim(ring[:, 1].min() - 0.4, ring[:, 1].max() + 0.4)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return lc


ETA0 = 376.73  # ohm, only to label the sheet resistance in ohms per square
all_rho, all_d = data["designs"][:, 0].ravel() * ETA0, data["designs"][:, 1].ravel()
R_LO, R_HI = 0.9 * min(all_rho.min(), rho.min() * ETA0), 1.1 * max(all_rho.max(), rho.max() * ETA0)
D_LO, D_HI = min(all_d.min(), spacer.min()) - 0.01, max(all_d.max(), spacer.max()) + 0.01
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.25))
lc = coated_outline(axes[0], rho * ETA0, "viridis", LogNorm(vmin=R_LO, vmax=R_HI))
cb = fig.colorbar(lc, ax=axes[0], fraction=0.035, pad=0.01, aspect=22)
cb.ax.tick_params(labelsize=7)
fs.label(axes[0], "sheet resistance (ohm per square)")
lc = coated_outline(axes[1], spacer, "magma", plt.Normalize(D_LO, D_HI))
cb = fig.colorbar(lc, ax=axes[1], fraction=0.035, pad=0.01, aspect=22)
cb.ax.tick_params(labelsize=7)
fs.label(axes[1], "spacer thickness (wavelengths)")
fs.scale_L(axes[0], 2.0, "wavelengths")
fig.subplots_adjust(left=0.01, right=0.97, top=0.92, bottom=0.02, wspace=0.12)
fs.save(fig, out / "aircraft_radar_scattering_coating.png", dpi=170)

if make_gif:
    gif = fs.Gif(fps=20, dpi=72)
    for j in range(NFRAMES):  # one period, looping
        fig = panels(j)
        gif.add(fig)
        plt.close(fig)
    gif.save(out / "aircraft_radar_scattering.gif", hold_last=1 / 24, colors=255)

    # the design forming: the optimiser's coating after every iteration (coarse mesh), both cell parameters
    dxy, frames = data["design_xy"], data["designs"].reshape(len(data["designs"]), 2, -1)
    near = cKDTree(dxy).query(ring)[1]
    seg = near[:-1]
    gif = fs.Gif(fps=10, dpi=100)
    for n, (r_, d_) in enumerate(frames):
        fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.05))
        for ax, vals, cmap, norm, text in (
            (axes[0], r_ * ETA0, "viridis", LogNorm(R_LO, R_HI), "sheet resistance"),
            (axes[1], d_, "magma", plt.Normalize(D_LO, D_HI), "spacer thickness"),
        ):
            ax.add_patch(Polygon(ring, closed=True, facecolor="#F5F7F8", edgecolor="none", zorder=1))
            ax.add_collection(
                LineCollection(segments, array=vals[seg], cmap=cmap, norm=norm, linewidths=3.0, capstyle="round", zorder=3)
            )
            ax.set_xlim(ring[:, 0].min() - 0.4, ring[:, 0].max() + 0.4)
            ax.set_ylim(ring[:, 1].min() - 0.4, ring[:, 1].max() + 0.4)
            ax.set_aspect("equal")
            ax.set_axis_off()
            fs.label(ax, text)
        fs.label(axes[1], f"iteration {n + 1}", loc="upper right")
        fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.02, wspace=0.04)
        gif.add(fig)
        plt.close(fig)
    gif.save(out / "aircraft_radar_scattering_design.gif", hold_last=1.5, colors=255)
