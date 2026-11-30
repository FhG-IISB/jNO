"""Figures of the Chladni plate: the computed Argyris modes of a free square plate, drawn as sand figures.

The Argyris field is a quintic on each triangle. Each cell's polynomial is rebuilt from its 21 DOFs (value,
gradient and Hessian at the vertices, the normal slope at the edge midpoints; the layout of the DOF vector is
the one of jno's tests) and evaluated on a fine grid, so the zero contours are those of the computed mode itself,
not of a vertex interpolation. The sand is a derived picture: its density falls off with |w| / max|w| over
a width of 4.5 % of the peak, so grains pile up where the plate does not move. The thin line is the zero contour
of w. Degenerate pairs (the fourth and fifth, the eighth and ninth mode) show whichever combination the
eigensolver returns.

    python chladni_plate_argyris.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
STEM = "chladni_plate_argyris"
P, TRI, EV, CE = data["points"], data["triangles"], data["edge_vertices"], data["cell_edges"]
OMEGA, MODES = data["omega"][3:], data["modes"]
NV = len(P)
PLATE, SAND = "#1A202C", "#F4E7C4"
CMAP = LinearSegmentedColormap.from_list("sand", [PLATE, "#4B4A52", "#B9AD92", SAND])
POW = [(i, j) for i in range(6) for j in range(6 - i)]  # the 21 monomials of degree <= 5


def cell_polynomials(dofs):
    """(cells, 21) coefficients of each triangle's quintic in the scaled monomials xi^i eta^j."""
    coef = np.empty((len(TRI), 21))
    for c, tri in enumerate(TRI):
        p = P[tri]
        ctr, h = p.mean(0), np.linalg.norm(p[1] - p[0])

        def row(pt, kind, n=None):  # a functional of the monomials at the physical point pt
            xi, eta = (pt - ctr) / h
            r = np.zeros(21)
            for m, (i, j) in enumerate(POW):
                g = lambda a, b: xi**a * eta**b if a >= 0 and b >= 0 else 0.0
                if kind == "u":
                    r[m] = g(i, j)
                elif kind == "x":
                    r[m] = i * g(i - 1, j) / h
                elif kind == "y":
                    r[m] = j * g(i, j - 1) / h
                elif kind == "xx":
                    r[m] = i * (i - 1) * g(i - 2, j) / h**2
                elif kind == "xy":
                    r[m] = i * j * g(i - 1, j - 1) / h**2
                elif kind == "yy":
                    r[m] = j * (j - 1) * g(i, j - 2) / h**2
                elif kind == "n":
                    r[m] = n[0] * i * g(i - 1, j) / h + n[1] * j * g(i, j - 1) / h
            return r

        B, rhs = [], []
        for v in tri:
            for k, kind in enumerate(("u", "x", "y", "xx", "xy", "yy")):
                B.append(row(P[v], kind))
                rhs.append(dofs[6 * v + k])
        for e in CE[c]:
            lo, hi = EV[e]
            dv = P[hi] - P[lo]
            n = np.array([-dv[1], dv[0]]) / np.linalg.norm(dv)  # the global normal of the DOF
            B.append(row(0.5 * (P[lo] + P[hi]), "n", n))
            rhs.append(dofs[6 * NV + e])
        coef[c] = np.linalg.solve(np.array(B), np.array(rhs))
    return coef


FINDER = mtri.Triangulation(P[:, 0], P[:, 1], TRI).get_trifinder()
CTR = P[TRI].mean(1)
H = np.linalg.norm(P[TRI[:, 1]] - P[TRI[:, 0]], axis=1)


def evaluate(coef, X, Y):
    c = FINDER(X, Y)
    c = np.where(c < 0, 0, c)  # points on the border may fall just outside: the nearest cell's polynomial
    xi, eta = (X - CTR[c, 0]) / H[c], (Y - CTR[c, 1]) / H[c]
    return sum(coef[c, m] * xi**i * eta**j for m, (i, j) in enumerate(POW))


def sand(w, width=0.045):
    return np.exp(-(((w / np.abs(w).max()) / width) ** 2))


N_PLOT = 220
GX, GY = np.meshgrid(np.linspace(0, 1, N_PLOT), np.linspace(0, 1, N_PLOT))
COEF = [cell_polynomials(m) for m in MODES]
W = np.array([evaluate(c, GX, GY) for c in COEF])  # (modes, N_PLOT, N_PLOT)

# the field is C1: the polynomials of the two cells of an inner edge agree on it, to round-off (a wrong DOF layout shows here)
sides = {}
for c, es in enumerate(CE):
    for ed in es:
        sides.setdefault(int(ed), []).append(c)
jump = 0.0
for ed, (c0, c1) in ((e, cs) for e, cs in sides.items() if len(cs) == 2):
    q = P[EV[ed, 0]] * np.linspace(0, 1, 7)[:, None] + P[EV[ed, 1]] * np.linspace(1, 0, 7)[:, None]
    for coef in COEF[:3]:
        v = [
            sum(
                coef[c, m] * (((q[:, 0] - CTR[c, 0]) / H[c]) ** i) * (((q[:, 1] - CTR[c, 1]) / H[c]) ** j)
                for m, (i, j) in enumerate(POW)
            )
            for c in (c0, c1)
        ]
        jump = max(jump, np.abs(v[0] - v[1]).max())
print(f"[{STEM}] jump of the field across inner edges: {jump:.1e}")


def tile(ax, k, dark=True, lw=0.9):
    ax.pcolormesh(GX, GY, sand(W[k]), cmap=CMAP, vmin=0, vmax=1, shading="gouraud", rasterized=True)
    ax.contour(GX, GY, W[k], levels=[0.0], colors=SAND, linewidths=lw)
    ax.set_aspect("equal")
    ax.set_axis_off()


def grid(rows, cols, size, path, dpi, fontsize):
    """rows x cols square tiles (as large as the figure allows) centred on a white figure, each with its Omega above."""
    fw, fh = size
    lab, gap = 1.8 * fontsize / 72, 0.1 * min(fw / cols, fh / rows)  # inches
    tile_in = min((fw - gap * (cols + 1)) / cols, (fh - (lab + gap) * rows - gap) / rows)
    x_off, y_off = (fw - cols * tile_in - gap * (cols - 1)) / 2, (fh - rows * (tile_in + lab) - gap * (rows - 1)) / 2
    fig = plt.figure(figsize=size, layout=None)
    for k in range(rows * cols):
        r, c = divmod(k, cols)
        x0 = x_off + c * (tile_in + gap)
        y0 = fh - y_off - (r + 1) * (tile_in + lab) - r * gap
        ax = fig.add_axes([x0 / fw, y0 / fh, tile_in / fw, tile_in / fh])
        tile(ax, k)
        fig.text(
            x0 / fw,
            (y0 + tile_in + 0.15 * lab) / fh,
            f"{OMEGA[k]:.2f}",
            ha="left",
            va="bottom",
            color=fs.INK,
            fontsize=fontsize,
        )
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)
    Image.open(path).convert("RGB").quantize(colors=255, method=Image.Quantize.MEDIANCUT).save(path, optimize=True)


grid(3, 4, (6.4, 5.3), out / f"{STEM}.png", 200, 8)
grid(3, 5, (6.4, 3.6), out / f"{STEM}_card.png", 100, 6)
print(f"[{STEM}] still and card written")

if make_gif:  # the plate vibrating in its first modes, one period each, sand drawn on the moving surface
    SEQ, PER = [0, 1, 2, 3, 5, 7, 8], 12
    GRID_N = 140
    sub = slice(None, None, N_PLOT // GRID_N + 1)
    X3, Y3 = GX[sub, sub], GY[sub, sub]
    LIGHT = np.array([-0.45, -0.55, 0.7]) / np.linalg.norm([-0.45, -0.55, 0.7])
    AMP = 0.3
    gif = fs.Gif(fps=16, dpi=100)
    for k in SEQ:
        w = W[k][sub, sub] / np.abs(W[k]).max()
        dens = CMAP(sand(W[k][sub, sub]))[..., :3]
        for f in range(PER):
            Z = AMP * np.cos(2 * np.pi * (f + 0.5) / PER) * w
            Pt = np.stack([X3, Y3, Z], -1)
            nrm = np.cross(np.gradient(Pt, axis=1), np.gradient(Pt, axis=0))
            nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-12
            nrm *= np.where(nrm[..., 2:3] < 0, -1, 1)
            lit = np.clip(0.55 + 0.6 * (nrm @ LIGHT), 0.45, 1.0)
            fig = plt.figure(figsize=(6.4, 3.6), layout=None)
            ax = fig.add_axes([0, -0.12, 1, 1.2], projection="3d")
            surf = ax.plot_surface(
                X3,
                Y3,
                Z,
                facecolors=dens * lit[..., None],
                rstride=1,
                cstride=1,
                linewidth=0,
                antialiased=False,
                shade=False,
                rasterized=True,
            )
            surf.set_clip_on(False)
            ax.set_zlim(-AMP, AMP)
            ax.set_box_aspect((1, 1, 0.4), zoom=1.22)
            ax.view_init(elev=34, azim=-58)
            ax.set_axis_off()
            fig.text(0.02, 0.93, f"mode {k + 1}", ha="left", va="top", color=fs.INK, fontsize=9)
            fig.text(0.02, 0.86, f"Ω = {OMEGA[k]:.2f}", ha="left", va="top", color=fs.INK, fontsize=9)
            fig.set_dpi(200)  # drawn at twice the size, then averaged down: smooth edges
            fig.canvas.draw()
            frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).resize((640, 360), Image.LANCZOS)
            gif.frames.append(np.asarray(frame))
            plt.close(fig)
    path = gif.save(out / f"{STEM}.gif", hold_last=0.5)
    print(f"[{STEM}] gif written: {len(gif.frames)} frames, {path.stat().st_size / 1e6:.2f} MB")
