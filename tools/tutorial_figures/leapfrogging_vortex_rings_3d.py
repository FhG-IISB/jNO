"""Figures of the leapfrogging-rings tutorial: iso-surfaces of the vorticity magnitude, rendered with Blender.

For every saved state the computed |w| (one value per Fourier node) is interpolated spectrally onto a grid twice as
fine and shifted along the axis so that the rings' mean position stays in the middle of the picture (the camera is
fixed and travels with the rings, the box being periodic). Two level sets are drawn: a translucent outer one and a
solid inner one, each a fixed fraction of the peak vorticity of the first state. Surfaces are the level sets of
the P1 field on the tetrahedra that split every grid cube (mesh3d.level_surface).

    python leapfrogging_vortex_rings_3d.py DATA.npz OUT_DIR [--gif]
"""

import os
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs
from mesh3d import BLENDER, level_surface, write_ply
from PIL import Image

STEM = "leapfrogging_vortex_rings_3d"
data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
w, t, zc = data["w"], data["t"], data["zc"]
LXY, LZ = (float(v) for v in data["box"])
FRAC = (0.22, 0.60)  # outer and inner level, as a fraction of the initial peak |w|
LEVELS = [f * float(w[0].max()) for f in FRAC]
UP, HALF_XY, HALF_Z = 2, 2.1, 3.0  # spectral refinement, and the half-extents of the drawn window
CAM, TARGET, FLOOR = (5.1, -7.3, 3.2), (0.0, 0.0, 0.0), -2.1
RES = (800, 450)  # animation frame
Q = float(os.environ.get("JNO_RENDER_QUALITY", 1.0))  # scales the Blender samples
ZHOLD = np.linspace(zc[0], zc[-1], len(zc))  # the mean motion: the window follows a straight line


def refine_shift(f, shift):
    """Spectral interpolation of f (nx, ny, nz) onto UP-times finer nodes, translated by `shift` along z."""
    F = np.fft.fftn(f.astype(np.float64))
    n = F.shape
    G = np.zeros([UP * m for m in n], complex)
    ix = []
    for a, m in enumerate(n):
        k = np.fft.fftfreq(m, 1 / m).astype(int)
        keep = np.abs(k) < m // 2  # the Nyquist mode is dropped
        ix.append((np.flatnonzero(keep), k[keep] % (UP * m)))
    kz = 2 * np.pi * np.fft.fftfreq(n[2], LZ / n[2])
    F = F * np.exp(1j * kz * shift)[None, None, :]
    src = np.ix_(*[i for i, _ in ix])
    dst = np.ix_(*[j for _, j in ix])
    G[dst] = F[src]
    return (np.fft.ifftn(G).real * UP**3).astype(np.float32)


def cube_tets(active, shape):
    """Six tetrahedra (Kuhn split along the main diagonal) in each active grid cube; node index = C order."""
    ny, nz = shape[1], shape[2]
    ix, iy, iz = np.unravel_index(np.flatnonzero(active), tuple(s - 1 for s in shape))
    base = ix * ny * nz + iy * nz + iz
    step = np.array([ny * nz, nz, 1])
    perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    tets = []
    for p in perms:
        path = [0, step[p[0]], step[p[0]] + step[p[1]], step.sum()]
        tets.append(np.stack([base + o for o in path], 1))
    return np.concatenate(tets)


def surfaces(f, shift):
    """Vertices (in units of R, ring axis along x, centred) and faces of the two level sets of |w| at one state."""
    g = refine_shift(f, shift)
    nx, ny, nz = g.shape
    h = LXY / nx, LXY / ny, LZ / nz
    cx, cy = int(round(HALF_XY / h[0])), int(round(HALF_XY / h[1]))
    z0 = int(round((LZ / 2 - HALF_Z) / h[2]))
    z1 = int(round((LZ / 2 + HALF_Z) / h[2])) + 1
    g = g[nx // 2 - cx : nx // 2 + cx + 1, ny // 2 - cy : ny // 2 + cy + 1, z0:z1]
    out_ = []
    for lev in LEVELS:
        cmax = np.max(
            [
                g[i : g.shape[0] - 1 + i, j : g.shape[1] - 1 + j, k : g.shape[2] - 1 + k]
                for i in (0, 1)
                for j in (0, 1)
                for k in (0, 1)
            ],
            axis=0,
        )
        tets = cube_tets(cmax >= lev, g.shape)
        idx = np.indices(g.shape).reshape(3, -1).T
        pts = (idx - [cx, cy, (z1 - z0 - 1) / 2]) * h
        v, fcs = level_surface(pts, tets, g.ravel(), lev)
        out_.append((np.stack([v[:, 2], v[:, 0], v[:, 1]], 1), fcs))  # blender: x = ring axis, y = depth, z = up
    return out_


def render(frames, size, folder, samples=48):
    """PLYs for the frames [(index, shift)] and one Blender process that renders them all."""
    samples = max(4, int(samples * Q))
    plys = []
    with Pool(min(len(frames), 4)) as pool:  # the level sets of the frames are independent
        surf = pool.starmap(surfaces, [(w[k], shift) for k, shift in frames])
    for (k, _), ((vo, fo), (vi, fi)) in zip(frames, surf):
        verts = np.concatenate([vo, vi])
        faces = np.concatenate([fo, fi + len(vo)])
        col = np.concatenate([np.tile([86, 150, 205, 70], (len(vo), 1)), np.tile([213, 94, 0, 255], (len(vi), 1))])
        path = folder / f"f{k:03d}.ply"
        write_ply(path, verts, faces, col)
        plys.append(str(path))
    script = Path(__file__).with_name(f"{STEM}_blender.py")
    cmd = [BLENDER, "-b", "-noaudio", "-P", str(script), "--", str(folder), str(size[0]), str(size[1]), str(samples)]
    cmd += [f"cam={','.join(map(str, CAM))}", f"target={','.join(map(str, TARGET))}", f"floor={FLOOR}"] + plys
    subprocess.run(cmd, check=True, capture_output=True)
    white = lambda p: Image.alpha_composite(Image.new("RGBA", size, "white"), Image.open(p).convert("RGBA")).convert("RGB")
    return [white(folder / f"f{k:03d}.png") for k, _ in frames]


shifts = zc - LZ / 2  # the window's centre follows the rings' mean position (fixed camera, moving box)
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    k_card = int(data["k_card"])
    card = render([(k_card, shifts[k_card])], (1280, 720), tmp, samples=96)[0]
    card.resize((640, 360), Image.LANCZOS).save(out / f"{STEM}_card.png", optimize=True)
    if make_gif:
        ks = list(range(0, len(t), int(data["every"])))
        imgs = render([(k, shifts[k]) for k in ks], RES, tmp)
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
