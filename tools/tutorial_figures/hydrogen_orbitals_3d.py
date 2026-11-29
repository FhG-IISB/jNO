"""Figures of the hydrogen tutorial: the computed orbitals as surfaces of constant psi, rendered with Blender.

Each orbital is the computed field psi of the fine mesh (P2), evaluated by linear interpolation of its nodal values on a
regular grid of 91 x 46 x 91 points that covers the half y >= 0 (every orbital is mirror-symmetric in that plane); the
surfaces are the level sets of that grid field, and the grid plane y = 0 is the flat cut that shows the inner nodes.
Two surfaces per orbital: psi = +c (orange) and psi = -c (blue), with c the level inside which the orbital holds 90 %
of its probability (counted on the P2 field cut into eight linear tetrahedra per element). Every orbital is drawn at
its own scale (its surface fills the same space), so the sizes differ by an order of magnitude: the largest distance
of the surface from the nucleus (in Bohr radii) is printed on every panel.

    python hydrogen_orbitals_3d.py DATA.npz OUT_DIR [--gif]
"""

import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import mesh3d
import numpy as np
import style as fs
from PIL import Image
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay, cKDTree

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
STEM = "hydrogen_orbitals_3d"
names, orbitals, E, EXACT = [str(n) for n in data["names"]], data["orbitals"].astype(float), data["energies"], data["exact"]
pts, X, tets = data["points"].astype(float), data["vertices"].astype(float), data["tets"]
LEVEL_OF = {"1s": 0, "2s": 1, "2p_z": 1, "3p_z": 5, "3d_xz": 5, "3d_z2": 5}  # a state of the level, for its energy
TEX = {"1s": "1s", "2s": "2s", "2p_z": "2p$_z$", "3p_z": "3p$_z$", "3d_xz": "3d$_{xz}$", "3d_z2": "3d$_{z^2}$"}
POS, NEG = (213, 94, 0, 255), (0, 114, 178, 255)
SPAN, CAM_DIST, CAM_H = 1.6, 6.2, 2.7  # half-size of the scaled orbital, camera distance and height
GIF_W, GIF_FRAMES = 480, 48


def sub_tetrahedra():
    """Eight linear tetrahedra in every P2 element, as indices into pts (nodes found by position)."""
    tree = cKDTree(pts)
    corner = tree.query(X)[1]
    mid = lambda i, j: tree.query(0.5 * (X[tets[:, i]] + X[tets[:, j]]))[1]
    a, b, c, d = (corner[tets[:, i]] for i in range(4))
    ab, ac, ad, bc, bd, cd = mid(0, 1), mid(0, 2), mid(0, 3), mid(1, 2), mid(1, 3), mid(2, 3)
    corners = [(a, ab, ac, ad), (b, ab, bc, bd), (c, ac, bc, cd), (d, ad, bd, cd)]
    ring = [ac, ad, bd, bc]  # the octahedron of the six midpoints, cut along its diagonal ab-cd
    inner = [(ab, cd, ring[k], ring[(k + 1) % 4]) for k in range(4)]
    return np.concatenate([np.stack(t, 1) for t in corners + inner])


SUB = sub_tetrahedra()
VOL = np.abs(
    np.einsum(
        "ij,ij->i",
        np.cross(pts[SUB[:, 1]] - pts[SUB[:, 0]], pts[SUB[:, 2]] - pts[SUB[:, 0]]),
        pts[SUB[:, 3]] - pts[SUB[:, 0]],
    )
)


def block_tets(shape):
    """Tetrahedra (six per cube) of a regular grid of the given shape, as indices into its C-ordered points."""
    idx = np.arange(np.prod(shape)).reshape(shape)
    cube = np.stack(
        [idx[:-1, :-1, :-1], idx[1:, :-1, :-1], idx[1:, 1:, :-1], idx[:-1, 1:, :-1]]
        + [idx[:-1, :-1, 1:], idx[1:, :-1, 1:], idx[1:, 1:, 1:], idx[:-1, 1:, 1:]],
        -1,
    ).reshape(-1, 8)
    return cube[:, [[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]]].reshape(-1, 4)


TRI = Delaunay(pts)  # to evaluate the computed field between its nodes (linear interpolation of the nodal values)


def surfaces(psi, mass=0.9, n=91):
    """The two level surfaces of one orbital on its half block y >= 0, scaled to the common size; returns (parts,
    radius in Bohr radii, level). The level encloses `mass` of the probability (on the eight-fold refined mesh)."""
    cell = np.abs(psi[SUB]).mean(1)
    weight = VOL * (psi[SUB] ** 2).mean(1)
    o = np.argsort(-cell)
    level = cell[o][np.searchsorted(np.cumsum(weight[o]) / weight.sum(), mass)]
    outside = np.abs(psi[SUB]).max(1) >= level  # the sub-tetrahedra the surface passes through or encloses
    reach = np.linalg.norm(pts[SUB[outside]].reshape(-1, 3), axis=1).max()  # an upper bound for the grid
    g = np.linspace(-1.08 * reach, 1.08 * reach, n)
    gy = g[n // 2 :]  # the half y >= 0: the grid plane y = 0 is the cut
    P = np.stack(np.meshgrid(g, gy, g, indexing="ij"), -1).reshape(-1, 3)
    U = np.nan_to_num(LinearNDInterpolator(TRI, psi)(P))
    T = block_tets((n, len(gy), n))
    parts = []
    for sign, colour in ((1, POS), (-1, NEG)):
        v, f = mesh3d.level_surface(P, T, sign * U, level)
        if len(f):
            parts.append((v, f, colour))
    radius = max(np.linalg.norm(v, axis=1).max() for v, _, _ in parts)
    s = SPAN / radius
    return [(v * s, f, c) for v, f, c in parts], radius, level


def render(parts, png, az=-55.0, fast=False):
    verts, faces, cols, base = [], [], [], 0
    for v, f, c in parts:
        verts.append(v)
        faces.append(f + base)
        cols.append(np.tile(c, (len(v), 1)))
        base += len(v)
    cam = (CAM_DIST * np.cos(np.radians(az)), CAM_DIST * np.sin(np.radians(az)), CAM_H)
    with tempfile.TemporaryDirectory() as tmp:
        ply = Path(tmp) / "orbital.ply"
        mesh3d.write_ply(ply, np.concatenate(verts), np.concatenate(faces), np.concatenate(cols).astype(np.uint8))
        script = mesh3d.RENDER_SCRIPT
        if fast:  # a lighter copy of the render script for the animation's frames
            script = Path(tmp) / "render_fast.py"
            script.write_text(
                Path(mesh3d.RENDER_SCRIPT)
                .read_text()
                .replace("samples = 96", "samples = 24")
                .replace(
                    "resolution_x, sc.render.resolution_y = 1500, 1100", "resolution_x, sc.render.resolution_y = 1000, 733"
                )
            )
        saved, mesh3d.RENDER_SCRIPT = mesh3d.RENDER_SCRIPT, script
        try:
            mesh3d.blender_render(ply, png, cam=cam, target=(0, 0, 0), floor=-SPAN - 0.05)
        finally:
            mesh3d.RENDER_SCRIPT = saved


def on_white(png, box=None, width=None, pad=16):
    """The render composited on white, cropped to `box` (default: its own content), optionally resized."""
    im = Image.open(png)
    flat = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im).convert("RGB")
    a = np.asarray(im)[..., 3] > 8
    ys, xs = np.flatnonzero(a.any(1)), np.flatnonzero(a.any(0))
    own = (max(xs[0] - pad, 0), max(ys[0] - pad, 0), min(xs[-1] + pad, im.width), min(ys[-1] + pad, im.height))
    if box is None:
        return flat.crop(own), own
    flat = flat.crop(box)
    if width:
        flat = flat.resize((width, round(flat.height * width / flat.width)), Image.LANCZOS)
    return flat, own


with tempfile.TemporaryDirectory() as tmp:
    shots, radii = {}, {}
    for k, name in enumerate(names):
        parts, radii[name], level = surfaces(orbitals[k])
        png = Path(tmp) / f"{name}.png"
        render(parts, png)
        shots[name] = png
        print(f"{name}: surface psi = +-{level:.4f}, radius {radii[name]:.1f} a0", flush=True)
    boxes = np.array([on_white(p)[1] for p in shots.values()])
    BOX = (boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max())  # one crop for every orbital

    # ---- the sheet: all orbitals at their own scale, with the computed energy of their level ----
    fig, axes = plt.subplots(
        2, 3, figsize=(6.4, 4.0), gridspec_kw=dict(wspace=0.02, hspace=0.06, left=0.01, right=0.99, top=0.95, bottom=0.01)
    )
    for ax, name in zip(axes.ravel(), names):
        ax.imshow(on_white(shots[name], BOX)[0])
        ax.set_axis_off()
        i = LEVEL_OF[name]
        fs.label(ax, f"{TEX[name]}  E = {E[i]:.4f}")
        ax.text(
            0.97,
            0.03,
            f"radius {radii[name]:.1f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7,
            color=fs.INK,
        )
    fs.save(fig, out / f"{STEM}.png", dpi=130)
    plt.close(fig)

    # ---- the card: 2p_z and 3d_z2 side by side ----
    card = Image.new("RGB", (640, 360), "white")
    for n, name in enumerate(("2p_z", "3d_z2")):
        im = on_white(shots[name], BOX)[0]
        k = min(320 / im.width, 350 / im.height)
        im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
        card.paste(im, (n * 320 + (320 - im.width) // 2, (360 - im.height) // 2))
    card.quantize(colors=255).save(out / f"{STEM}_card.png", optimize=True)
print(f"[{STEM}] still and card written")

if make_gif:  # the camera circles the 3d_z2 orbital once
    parts, _, _ = surfaces(orbitals[names.index("3d_z2")])
    with tempfile.TemporaryDirectory() as tmp:
        pngs = []
        for k in range(GIF_FRAMES):
            png = Path(tmp) / f"f{k:03d}.png"
            render(parts, png, az=-55.0 + 360.0 * k / GIF_FRAMES, fast=True)
            pngs.append(png)
            print(f"frame {k + 1}/{GIF_FRAMES}", flush=True)
        boxes = np.array([on_white(p)[1] for p in pngs])
        box = (boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max())
        frames = [on_white(p, box, GIF_W)[0] for p in pngs]
    sample = Image.fromarray(np.concatenate([np.asarray(f) for f in frames[::4]]))
    palette = sample.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    ms = [50] * (len(q) - 1) + [800]
    q[0].save(out / f"{STEM}.gif", save_all=True, append_images=q[1:], duration=ms, loop=0, optimize=True, disposal=1)
    print(f"[{STEM}] gif written: {len(q)} frames, {(out / f'{STEM}.gif').stat().st_size / 1e6:.2f} MB")
