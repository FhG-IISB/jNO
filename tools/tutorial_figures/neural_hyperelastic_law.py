"""Figures of the neural hyperelastic law tutorial.

GIF/still of the plate: the true law, the learned law and the displacement difference, the plate drawn at its
computed deformation (the quarter mirrored into four), coloured by the larger principal stretch of every triangle
(from the computed displacement, averaged to the vertices). Strip: the same three panels for the bending test
the law was not trained on. Curves: the true and the learned law in three homogeneous tests, the trained range shaded.

    python neural_hyperelastic_law.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
STRETCH, ERROR = "PuBuGn", "Purples"
MIRRORS = [(1, 1), (-1, 1), (1, -1), (-1, -1)]


def stretch_field(X, T, U):
    """Larger principal stretch per vertex: per triangle from the displacement gradient, averaged over the triangles at a vertex."""
    edge = lambda A: (A[T[:, 1:]] - A[T[:, :1]]).transpose(0, 2, 1)
    Fe = np.eye(2) + edge(U) @ np.linalg.inv(edge(X))
    s = np.linalg.svd(Fe, compute_uv=False)[:, 0]
    acc, cnt = np.zeros(len(X)), np.zeros(len(X))
    for k in range(3):
        np.add.at(acc, T[:, k], s)
        np.add.at(cnt, T[:, k], 1)
    return acc / cnt


def body(X, T, mirrors):
    """Triangulation of the mirrored copies: returns a function (displacement) -> Triangulation, and the tiled indices."""
    Tm = np.concatenate([T + i * len(X) for i in range(len(mirrors))])
    M = np.array(mirrors, float)
    return lambda U: mtri.Triangulation(*np.concatenate([(X + U) * m for m in M]).T, Tm)


def panels(
    ax_list, tri_fn, X, T, Ut, Un, mirrors, *, vmax, emax, bar=True, texts=("true law", "learned law", "difference")
):
    lt, ln = stretch_field(X, T, Ut), stretch_field(X, T, Un)
    err = np.hypot(*(Un - Ut).T)
    tile = lambda z: np.tile(z, len(mirrors))
    a1, a2, a3 = ax_list
    fs.field(a1, tri_fn(Ut), tile(lt), vmin=1.0, vmax=vmax, cmap=STRETCH, scale=False, bar=False)
    fs.field(
        a2, tri_fn(Un), tile(ln), vmin=1.0, vmax=vmax, cmap=STRETCH, scale=False, bar=bar, title="stretch" if bar else None
    )
    fs.field(
        a3,
        tri_fn(Ut),
        tile(err),
        vmin=0.0,
        vmax=emax,
        cmap=ERROR,
        scale=False,
        bar=bar,
        title="$|\\Delta u|$" if bar else None,
    )
    for a, t in zip(ax_list, texts):
        fs.label(a, t)


# ---- plate ------------------------------------------------------------------------------------------
Xp, Tp = data["plate_points"], data["plate_cells"]
UPt, UPn, loads = data["plate_true"].astype(float), data["plate_net"].astype(float), data["loads"]
plate_tri = body(Xp, Tp, MIRRORS)
vmax_p = float(np.ceil(stretch_field(Xp, Tp, UPt[-1]).max() * 10) / 10)
emax_p = float(np.hypot(*(UPn - UPt).transpose(2, 0, 1)).max())
reach = [(Xp[:, i] + UPt[-1][:, i]).max() * 1.03 for i in (0, 1)]


def plate_frame(fig, k):
    axes = [fig.add_subplot(1, 3, i + 1) for i in range(3)]
    panels(axes, plate_tri, Xp, Tp, UPt[k], UPn[k], MIRRORS, vmax=vmax_p, emax=emax_p, bar=True)
    for a in axes:
        a.set_xlim(-reach[0], reach[0])
        a.set_ylim(-reach[1], reach[1])
    fs.scale_L(axes[0], 1.0, "")
    fs.label(axes[0], f"true law, load {loads[k]:.2f}")
    return axes


size = (6.4, 3.5)
fig = plt.figure(figsize=size)
plate_frame(fig, len(loads) - 1)
fs.save(fig, out / "neural_hyperelastic_law_plate.png")

fig, ax = fs.card_axes()
tri = plate_tri(UPn[-1])
fs.field(ax, tri, np.tile(stretch_field(Xp, Tp, UPn[-1]), 4), vmin=1.0, vmax=vmax_p, cmap=STRETCH, scale=False, bar=False)
ax.set_aspect("auto")
w = 1.9
ax.set_xlim(-w, w)
ax.set_ylim(-w * 9 / 16 + 0.3, w * 9 / 16 + 0.3)
fs.save_card(fig, out / "neural_hyperelastic_law_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    fig = plt.figure(figsize=size)
    for k in list(range(len(loads))):
        fig.clf()
        plate_frame(fig, k)
        gif.add(fig)
    gif.save(out / "neural_hyperelastic_law.gif", hold_last=1.5, colors=255)

# ---- strip ------------------------------------------------------------------------------------------
Xs, Ts = data["strip_points"], data["strip_cells"]
USt, USn = data["strip_true"].astype(float), data["strip_net"].astype(float)
strip_tri = body(Xs, Ts, [(1, 1)])
vmax_s = float(np.ceil(max(stretch_field(Xs, Ts, USt[-1]).max(), stretch_field(Xs, Ts, USn[-1]).max()) * 10) / 10)
emax_s = float(np.hypot(*(USn[-1] - USt[-1]).T).max())
fig = plt.figure(figsize=(6.4, 2.5))
axes = [fig.add_subplot(1, 3, i + 1) for i in range(3)]
panels(axes, strip_tri, Xs, Ts, USt[-1], USn[-1], [(1, 1)], vmax=vmax_s, emax=emax_s, bar=True)
for a in axes:
    a.set_xlim(-0.1, 2.8)
    a.set_ylim(-1.08, 1.08)
fs.scale_L(axes[0], 1.0, "")
fs.save(fig, out / "neural_hyperelastic_law_strip.png")

# ---- curves -----------------------------------------------------------------------------------------
lam, gam, (lo, hi) = data["lam"], data["gam"], data["trained"]
fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.3))
spec = [
    ("planar_tension", lam, "stretch $\\lambda$", "$P_{xx}$", (lo, hi)),
    ("equibiaxial", lam, "stretch $\\lambda$", "$P_{xx}$", (lo, hi)),
    ("simple_shear", gam, "shear $\\gamma$", "$P_{xy}$", (0.0, hi - 1 / hi)),
]
for ax, (name, xs, xl, yl, rng) in zip(axes, spec):
    ax.axvspan(*rng, color=fs.FAINT, zorder=0, lw=0)
    ax.plot(xs, data[f"{name}_true"], **fs.REFERENCE, label="true law")
    ax.plot(xs, data[f"{name}_net"], color=fs.ORANGE, lw=1.4, label="learned law")
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.set_xlim(xs[0], xs[-1])
    fs.label(ax, name.replace("_", " "))
axes[0].legend(loc="upper left", bbox_to_anchor=(0.02, 0.9))
fs.save(fig, out / "neural_hyperelastic_law_curves.png")
