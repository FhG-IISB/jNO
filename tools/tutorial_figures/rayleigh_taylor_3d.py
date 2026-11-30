"""Figures of the Rayleigh-Taylor tutorial: the mid-density surface s = 0 of the computed 3-D run, rendered with
Blender (gallery card, still and animation), seen from the heavy side (vermillion) and from the light side (sky).

Every saved density field (one value per Fourier node) is interpolated spectrally onto nodes twice as fine along
each axis and closed periodically; the surface is the level set s = 0 of the P1 field on the tetrahedra that split
every grid cube (mesh3d.level_surface), cropped to the slab of heights the mixing reaches (the faces that lie on the
cut planes are dropped, so only the interface itself is drawn). The camera is fixed.

    python rayleigh_taylor_3d.py DATA.npz OUT_DIR [--gif]
"""

import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs
from mesh3d import BLENDER, _contour_tets, write_ply
from PIL import Image

STEM = "rayleigh_taylor_3d"
data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
s, t, z = data["s"], data["t"], data["z"]
LXY, LZ, Z1, Z2 = (float(v) for v in data["params"][:4])
UP = 2
HEAVY, LIGHT = "0.84,0.18,0.0", "0.09,0.4,0.72"  # linear RGB of vermillion (heavy side) and sky/blue (light side)
CAM, TARGET, SCALE = (2.3, -3.2, 0.85), (0.0, -0.02, 0.03), 0.8
LENS_CARD, LENS_GIF = 68, 50  # the card is zoomed in, the animation keeps the whole mixing layer in frame
RES = (800, 450)
CARD_T = 1.75

# the slab of heights that the mixing reaches, from the whole run (fixed for every frame)
inside = (np.abs(s) < 0.99).any((0, 1, 2))
lo_z = z[np.flatnonzero(inside & (z < 0.5 * (Z1 + Z2)))].min()
hi_z = z[np.flatnonzero(inside & (z < 0.5 * (Z1 + Z2)))].max()
ZMID, ZHALF = 0.5 * (lo_z + hi_z), 0.5 * (hi_z - lo_z) + 0.06


def refine(f):
    """Spectral interpolation of f (nx, ny, nz) onto UP-times finer nodes, closed with the periodic image."""
    F = np.fft.fftn(f.astype(np.float64))
    n = F.shape
    G = np.zeros([UP * m for m in n], complex)
    ks = [np.fft.fftfreq(m, 1 / m).astype(int) for m in n]
    keep = [np.flatnonzero(np.abs(k) < m // 2) for k, m in zip(ks, n)]  # odd n: no Nyquist mode to drop
    G[np.ix_(*[k[kp] % (UP * m) for k, kp, m in zip(ks, keep, n)])] = F[np.ix_(*keep)]
    g = (np.fft.ifftn(G).real * UP**3).astype(np.float32)
    return np.pad(g, (0, 1), mode="wrap")


def cube_tets(active, shape):
    """Six tetrahedra (Kuhn split along the main diagonal) in each active grid cube; node index = C order."""
    ny, nz = shape[1], shape[2]
    ix, iy, iz = np.unravel_index(np.flatnonzero(active), tuple(m - 1 for m in shape))
    base = ix * ny * nz + iy * nz + iz
    step = np.array([ny * nz, nz, 1])
    tets = []
    for p in [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]:
        path = [0, step[p[0]], step[p[0]] + step[p[1]], step.sum()]
        tets.append(np.stack([base + o for o in path], 1))
    return np.concatenate(tets)


def contour(points, tets, values, level=0.0):
    """The interior contour {values = level} of a P1 field on tetrahedra, without the caps that mesh3d.level_surface
    adds: vertices (V, 3) and triangles oriented with their normal against the gradient (towards smaller values)."""
    points, tets, v = np.asarray(points, float), np.asarray(tets), np.asarray(values, float) - level
    v = np.where(v == 0, 1e-12, v)
    n = len(points)
    keys, owner = _contour_tets(points, tets, v)
    uniq, inv = np.unique(keys.ravel(), return_inverse=True)
    i, j = np.divmod(uniq - n, n)
    i, j = np.where(uniq < n, uniq, i), np.where(uniq < n, uniq, j)
    w = np.where(uniq < n, 0.0, v[i] / np.where(uniq < n, 1.0, v[i] - v[j]))
    verts = points[i] + w[:, None] * (points[j] - points[i])
    faces = inv.reshape(-1, 3)
    tt = tets[owner]
    x0 = points[tt[:, 0]]
    J = np.stack([points[tt[:, m]] - x0 for m in (1, 2, 3)], 1)
    grad = np.einsum("tij,tj->ti", np.linalg.pinv(J), np.stack([v[tt[:, m]] - v[tt[:, 0]] for m in (1, 2, 3)], 1))
    nrm = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    faces[np.einsum("ij,ij->i", nrm, grad) > 0] = faces[np.einsum("ij,ij->i", nrm, grad) > 0][:, ::-1]
    return verts, faces


def surface(f):
    """Vertices (box centred on the origin, the slab centred in z) and faces of the level set s = 0 of one state."""
    g = refine(f)
    h = np.array([LXY / (g.shape[0] - 1), LXY / (g.shape[1] - 1), LZ / (g.shape[2] - 1)])  # node spacings
    keep = np.flatnonzero(abs(np.arange(g.shape[2]) * h[2] - ZMID) <= ZHALF)
    g = g[:, :, keep[0] : keep[-1] + 1]
    cmax = np.max(
        [
            g[i : g.shape[0] - 1 + i, j : g.shape[1] - 1 + j, k : g.shape[2] - 1 + k]
            for i in (0, 1)
            for j in (0, 1)
            for k in (0, 1)
        ],
        axis=0,
    )
    cmin = np.min(
        [
            g[i : g.shape[0] - 1 + i, j : g.shape[1] - 1 + j, k : g.shape[2] - 1 + k]
            for i in (0, 1)
            for j in (0, 1)
            for k in (0, 1)
        ],
        axis=0,
    )
    tets = cube_tets((cmax >= 0) & (cmin < 0), g.shape)  # the cubes the interface crosses
    used, inv = np.unique(tets, return_inverse=True)
    lim = np.array([LXY / 2, LXY / 2, h[2] * (g.shape[2] - 1) / 2])  # half the sides of the cropped box
    pts = np.stack(np.unravel_index(used, g.shape), 1) * h - lim
    return contour(pts, inv.reshape(tets.shape), g.ravel()[used], 0.0)


def render(ks, size, folder, samples=48, lens=LENS_GIF):
    """PLYs for the saved states ks and one Blender process that renders them all."""
    with Pool(min(len(ks), 6)) as pool:  # the surfaces of the frames are independent
        surf = pool.map(surface, [s[k] for k in ks])
    plys = []
    for k, (v, f) in zip(ks, surf):
        path = folder / f"f{k:03d}.ply"
        write_ply(path, v, f, np.full((len(v), 4), 255))
        plys.append(str(path))
    script = Path(__file__).with_name(f"{STEM}_blender.py")
    cmd = [BLENDER, "-b", "-noaudio", "-P", str(script), "--", str(folder), str(size[0]), str(size[1]), str(samples)]
    cmd += [f"cam={','.join(map(str, CAM))}", f"target={','.join(map(str, TARGET))}", f"floor={-ZHALF - 0.02}"]
    cmd += [f"lens={lens}", f"scale={SCALE}", f"front={LIGHT}", f"back={HEAVY}"] + plys
    subprocess.run(cmd, check=True, capture_output=True)
    white = lambda p: Image.alpha_composite(Image.new("RGBA", size, "white"), Image.open(p).convert("RGBA")).convert("RGB")
    return [white(folder / f"f{k:03d}.png") for k in ks]


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    k_card = int(np.argmin(abs(t - CARD_T)))  # the instant on the card: mushroom caps rolled up
    card = render([k_card], (1280, 720), tmp, samples=96, lens=LENS_CARD)[0]
    card.save(tmp / "still.png")
    card.resize((640, 360), Image.LANCZOS).save(out / f"{STEM}_card.png", optimize=True)
    if make_gif:
        ks = sorted(set(np.linspace(0, len(t) - 1, 90).astype(int)))  # 90 frames keep the file under 2 MB
        imgs = render(ks, RES, tmp)
        gif = fs.Gif(fps=20, dpi=100)
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        fig.subplots_adjust(0, 0, 1, 1)
        for k, im in zip(ks, imgs):
            ax.clear()
            ax.imshow(im, interpolation="lanczos")
            ax.set_axis_off()
            fs.label(ax, f"$t = {t[k]:.1f}$")
            gif.add(fig)
        gif.save(out / f"{STEM}.gif", hold_last=2.0, colors=255)
