"""Figures of the buoyant-plume tutorial: iso-surfaces of the computed temperature rendered with Blender (gallery
card and animation).

For every saved state the temperature (one value per Fourier node) is interpolated spectrally onto nodes twice as
fine and closed periodically; three level sets (fixed temperatures, the same in every frame), the lowest
translucent, are the level sets of the P1 field on the tetrahedra that split every grid cube
(mesh3d.level_surface). The camera is fixed.

    python buoyant_plume_3d.py DATA.npz OUT_DIR [--gif]
"""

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

STEM = "buoyant_plume_3d"
data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
theta, t = data["theta"], data["t"]
LXY, LZ, H, ZS, ZA = (float(v) for v in data["params"])
UP = 2
LEVELS = [0.02, 0.1, 0.3]  # temperatures of the three surfaces
RGBA = [(148, 163, 184, 60), (230, 159, 0, 120), (213, 94, 0, 255)]  # smoke grey (translucent), orange, vermillion
CAM, TARGET, FLOOR, LENS, SCALE = (3.4, -4.6, 1.3), (0.0, 0.0, 0.0), -1.45, 50, 1.2
RES = (800, 450)
CARD_VIEW = ((3.4, -4.6, 1.5), (0.0, 0.0, 0.2), 75)  # the card looks at the cap and the upper stem
CARD_T = 3.6  # the instant on the card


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
    ix, iy, iz = np.unravel_index(np.flatnonzero(active), tuple(s - 1 for s in shape))
    base = ix * ny * nz + iy * nz + iz
    step = np.array([ny * nz, nz, 1])
    tets = []
    for p in [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]:
        path = [0, step[p[0]], step[p[0]] + step[p[1]], step.sum()]
        tets.append(np.stack([base + o for o in path], 1))
    return np.concatenate(tets)


def surfaces(f):
    """Vertices (box centred on the origin, blender axes) and faces of the level sets of the temperature of one state."""
    g = refine(f)
    h = np.array([LXY / (g.shape[0] - 1), LXY / (g.shape[1] - 1), LZ / (g.shape[2] - 1)])  # node spacings
    half = np.array([LXY / 2, LXY / 2, LZ / 2])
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
        if not len(tets):
            out_.append((np.zeros((0, 3)), np.zeros((0, 3), int)))
            continue
        used, inv = np.unique(tets, return_inverse=True)  # only the nodes of the active cubes
        pts = np.stack(np.unravel_index(used, g.shape), 1) * h - half
        v, fcs = level_surface(pts, inv.reshape(tets.shape), g.ravel()[used], lev)
        out_.append((v, fcs))
    return out_


def render(ks, size, folder, samples=48, card=False):
    """PLYs for the saved states ks and one Blender process that renders them all."""
    with Pool(min(len(ks), 3)) as pool:  # the level sets of the frames are independent
        surf = pool.map(surfaces, [theta[k] for k in ks])
    plys = []
    for k, levels in zip(ks, surf):
        verts = np.concatenate([v for v, _ in levels])
        faces, off = [], 0
        for v, f in levels:
            faces.append(f + off)
            off += len(v)
        col = np.concatenate([np.tile(c, (len(v), 1)) for (v, _), c in zip(levels, RGBA)])
        faces = np.concatenate(faces)
        if not len(faces):  # nothing above the lowest level yet: a speck below the floor keeps the file loadable
            verts, faces, col = (
                np.array([[0, 0, -9.0], [1e-3, 0, -9.0], [0, 1e-3, -9.0]]),
                np.array([[0, 1, 2]]),
                np.zeros((3, 4)),
            )
        path = folder / f"f{k:03d}.ply"
        write_ply(path, verts, faces, col)
        plys.append(str(path))
    script = Path(__file__).with_name(f"{STEM}_blender.py")
    cmd = [BLENDER, "-b", "-noaudio", "-P", str(script), "--", str(folder), str(size[0]), str(size[1]), str(samples)]
    cam, target, lens = CARD_VIEW if card else (CAM, TARGET, LENS)
    cmd += [f"cam={','.join(map(str, cam))}", f"target={','.join(map(str, target))}", f"floor={FLOOR}"]
    cmd += [f"lens={lens}", f"scale={SCALE}"] + plys
    subprocess.run(cmd, check=True, capture_output=True)
    white = lambda p: Image.alpha_composite(Image.new("RGBA", size, "white"), Image.open(p).convert("RGBA")).convert("RGB")
    return [white(folder / f"f{k:03d}.png") for k in ks]


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    k_card = int(np.argmin(abs(t - (float(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3][0].isdigit() else CARD_T))))
    card = render([k_card], (1280, 720), tmp, samples=96, card=True)[0]
    card.save(tmp / "still.png")
    card.resize((640, 360), Image.LANCZOS).save(out / f"{STEM}_card.png", optimize=True)
    if make_gif:
        ks = list(range(len(t)))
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
