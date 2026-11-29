"""Figures of the Taylor-Green tutorial: iso-surfaces of the vorticity magnitude rendered with Blender (gallery
card and animation), and the energy, dissipation and dissipation spectrum.

For every saved state the computed |w| (one value per Fourier node) is interpolated spectrally onto a grid twice as
fine and closed periodically; three level sets (fixed values of |w|, the same in every frame) are drawn, the
lowest translucent. Surfaces are the level sets of the P1 field on the tetrahedra that split every grid cube
(mesh3d.level_surface). The camera is fixed.

    python taylor_green_vortex_3d.py DATA.npz OUT_DIR [--gif]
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
from scipy.interpolate import CubicSpline

STEM = "taylor_green_vortex_3d"
data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
w, t, E, Z, spectra = data["w"], data["t"], data["E"], data["Z"], data["spectra"]
LEN, NU, N, T_PEAK, EPS_PEAK = (float(v) for v in data["params"])
LEVELS = [1.0, 3.5, 7.0]  # |w| of the three surfaces
RGBA = [(86, 180, 233, 70), (0, 158, 115, 200), (213, 94, 0, 255)]  # sky (translucent), green, vermillion
CAM, TARGET, FLOOR, LENS, SCALE = (10.5, -15.0, 7.1), (0.0, 0.0, -0.4), -3.3, 50, 1.5
RES = (640, 360)


def refine(f, up):
    """Spectral interpolation of f (n, n, n) onto up-times finer nodes, closed with the periodic image."""
    F = np.fft.fftn(f.astype(np.float64))
    n = F.shape[0]
    G = np.zeros([up * n] * 3, complex)
    k = np.fft.fftfreq(n, 1 / n).astype(int)
    keep = np.flatnonzero(np.abs(k) < n // 2)  # odd n: the full spectrum, no Nyquist mode to drop
    G[np.ix_(*[k[keep] % (up * n)] * 3)] = F[np.ix_(*[keep] * 3)]
    g = (np.fft.ifftn(G).real * up**3).astype(np.float32)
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


def surfaces(f, up):
    """Vertices (box centred on the origin, blender axes) and faces of the level sets of |w| of one state."""
    g = refine(f, up)
    h = LEN / (g.shape[0] - 1)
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
        pts = (np.stack(np.unravel_index(used, g.shape), 1) * h) - LEN / 2
        v, fcs = level_surface(pts, inv.reshape(tets.shape), g.ravel()[used], lev)
        out_.append((v, fcs))
    return out_


def render(ks, size, folder, samples=32, up=1):
    """PLYs for the saved states ks and one Blender process that renders them all."""
    with Pool(
        min(len(ks), 2)
    ) as pool:  # two workers: a surface of the fine grid takes a few GB  # the level sets of the frames are independent
        surf = pool.starmap(surfaces, [(w[k], up) for k in ks])
    plys = []
    for k, levels in zip(ks, surf):
        verts = np.concatenate([v for v, _ in levels])
        faces, off = [], 0
        for v, f in levels:
            faces.append(f + off)
            off += len(v)
        col = np.concatenate([np.tile(c, (len(v), 1)) for (v, _), c in zip(levels, RGBA)])
        path = folder / f"f{k:03d}.ply"
        write_ply(path, verts, np.concatenate(faces), col)
        plys.append(str(path))
    script = Path(__file__).with_name(f"{STEM}_blender.py")
    cmd = [BLENDER, "-b", "-noaudio", "-P", str(script), "--", str(folder), str(size[0]), str(size[1]), str(samples)]
    cmd += [f"cam={','.join(map(str, CAM))}", f"target={','.join(map(str, TARGET))}", f"floor={FLOOR}"]
    cmd += [f"lens={LENS}", f"scale={SCALE}"] + plys
    subprocess.run(cmd, check=True, capture_output=True)
    white = lambda p: Image.alpha_composite(Image.new("RGBA", size, "white"), Image.open(p).convert("RGBA")).convert("RGB")
    return [white(folder / f"f{k:03d}.png") for k in ks]


# energy, dissipation and its spectrum
tt = np.linspace(0, t[-1], 600)
eps = 2 * NU * CubicSpline(t, Z)(tt)
fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.4, 2.3))
fs.line(a, t, E / E[0], 0, markers=False, ls="-")
a.set(xlabel="$t$", ylabel="$E / E_0$")
fs.label(a, "kinetic energy")
b.plot(tt, eps, color=fs.VERMILLION, lw=1.4, label=r"$2\nu Z$")
fs.line(b, t[::3], -np.gradient(E, t)[::3], 1, label=r"$-\mathrm{d}E/\mathrm{d}t$", ls="", ms=3.5)
b.axvline(T_PEAK, **fs.REFERENCE)
b.set(xlabel="$t$", ylabel=r"$\varepsilon$")
fs.label(b, "dissipation")
b.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=7)
k = np.arange(1, int(N) // 2 + 1)
kp = int(data["k_peak"])
for i, (idx, name) in enumerate(
    ((int(np.argmin(abs(t - 4))), "$t = 4$"), (int(np.argmin(abs(t - 6))), "$t = 6$"), (kp, r"$t = t_\varepsilon$"))
):
    c.loglog(
        k, 2 * NU * k**2 * spectra[idx, 1 : len(k) + 1], color=[fs.SKY, fs.GREEN, fs.VERMILLION][i], lw=1.3, label=name
    )
c.set(xlabel="$k$", ylabel=r"$2\nu k^2 E(k)$", xlim=(1, 60), ylim=(1e-9, 1e-2))
fs.label(c, "dissipation spectrum")
c.legend(loc="lower left", frameon=False, fontsize=7)
fig.subplots_adjust(wspace=0.55, bottom=0.2, top=0.88)
fs.save(fig, out / f"{STEM}_budget.png")

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    k_card = int(np.argmin(abs(t - T_PEAK)))
    card = render([k_card], (1280, 720), tmp, samples=96, up=1)[0]
    card.save(tmp / "still.png")
    card.resize((640, 360), Image.LANCZOS).save(out / f"{STEM}_card.png", optimize=True)
    if make_gif:
        ks = list(range(0, len(t), 2))
        imgs = render(ks, RES, tmp)
        gif = fs.Gif(fps=12, dpi=100)
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        fig.subplots_adjust(0, 0, 1, 1)
        for k, im in zip(ks, imgs):
            ax.clear()
            ax.imshow(im, interpolation="lanczos")
            ax.set_axis_off()
            fs.label(ax, f"$t = {t[k]:.1f}$")
            gif.add(fig)
        gif.save(out / f"{STEM}.gif", hold_last=2.0, colors=255)
