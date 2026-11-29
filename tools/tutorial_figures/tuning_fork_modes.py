"""Figures of the tuning-fork tutorial: the computed vibration modes of the steel fork, rendered with Blender.

The fork lies on a white ground, stem to the left. The surface of the tetrahedral mesh is cut once more through the
quadratic (P2) edge-midpoint nodes of each face, so the drawn surface is the computed displacement field of the
modes, not a coarser copy of it. A mode is drawn at one phase of its oscillation u(x, t) = a phi(x) cos(2 pi f t): the
shape phi is normalised to a largest displacement of 1 and drawn with amplitude AMP (mm), far larger than a real ring.
The colour is the displacement magnitude |u| on one range (0 to AMP) for every picture.

    python tuning_fork_modes.py DATA.npz OUT_DIR [--gif]

Writes tuning_fork_modes.png (the sheet of the first modes), tuning_fork_modes.gif (one period of the fundamental)
and tuning_fork_modes_card.png.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import style as fs
from mesh3d import BLENDER, write_ply
from PIL import Image
from scipy.spatial import cKDTree

STEM = "tuning_fork_modes"
data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
V, TRI, P, U, freq = data["vertices"], data["triangles"], data["nodes"], data["modes"], data["freq"]
T_PRONG, GAP, B, L, R_STEM, L_STEM = data["geometry"]
NAMES = [  # what each mode does, read off the computed displacements at the prong tips and the stem
    "prongs open and close",
    "prongs twist out of plane, opposed",
    "prongs sway together, in plane",
    "prongs flex out of plane together",
    "overtone: prongs open and close",
    "sway, second overtone",
]
AMP, SC = 5.0, 1 / 50.0  # amplitude drawn (mm) and scene units per mm
CMAP = mpl.colors.LinearSegmentedColormap.from_list("d", mpl.colormaps["viridis"](np.linspace(0.0, 0.97, 256)))
CAM_DIST, AZ, EL = 7.4, -32.0, 40.0
SHEET = [int(k) for k in sys.argv[sys.argv.index("--sheet") + 1].split(",")] if "--sheet" in sys.argv else list(range(6))

# the surface: every boundary triangle becomes four, through the P2 node at each edge midpoint
tree = cKDTree(P)
node = tree.query(V)[1]  # the P2 node of every mesh vertex
edges = np.sort(np.concatenate([TRI[:, [0, 1]], TRI[:, [1, 2]], TRI[:, [0, 2]]]), axis=1)
uniq, inv = np.unique(edges, axis=0, return_inverse=True)
mid = tree.query(0.5 * (V[uniq[:, 0]] + V[uniq[:, 1]]))[1]
nt = len(TRI)
m01, m12, m02 = (mid[inv[i * nt : (i + 1) * nt]] for i in range(3))
a, b, c = (node[TRI[:, i]] for i in range(3))
sub = np.concatenate([np.c_[a, m01, m02], np.c_[b, m12, m01], np.c_[c, m02, m12], np.c_[m01, m12, m02]])
used, back = np.unique(sub, return_inverse=True)
FACES, REST = back.reshape(-1, 3), P[used]
SHAPE = U[used] / np.linalg.norm(U, axis=1).max(axis=0)  # (nodes, 3, modes), largest |phi| = 1 in each mode

# the fork lies flat: its length along X (prongs to +X), the plane of the U in the ground plane, its depth up
ROT = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)
CENTRE = np.array([0.0, 0.5 * (L - L_STEM - T_PRONG * 2 - GAP) / 2, B / 2])
TARGET = tuple(ROT @ (CENTRE * (1, 1, 0.5)) * SC)
FLOOR = -0.03
az, el = np.radians(AZ), np.radians(EL)
CAM = tuple(np.array(TARGET) + CAM_DIST * np.array([np.sin(-az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)]))


def scene(mode, phase):
    """The vertices and colours of the fork in `mode` at the cosine of `phase`: displacement drawn at amplitude AMP."""
    disp = AMP * np.cos(phase) * SHAPE[:, :, mode]
    colours = (CMAP(np.clip(np.linalg.norm(disp, axis=1) / AMP, 0, 1)) * 255).astype(np.uint8)
    return ((REST + disp) @ ROT.T * SC), FACES, colours


def render(jobs, size, samples, folder):
    """jobs: [(mode, phase)] -> RGBA images, all in one Blender process."""
    plys = []
    for i, (mode, phase) in enumerate(jobs):
        write_ply(folder / f"f{i:03d}.ply", *scene(mode, phase))
        plys.append(str(folder / f"f{i:03d}.ply"))
    script = Path(__file__).with_name(f"{STEM}_blender.py")
    cmd = [BLENDER, "-b", "-noaudio", "-P", str(script), "--", str(folder), str(size[0]), str(size[1]), str(samples)]
    cmd += [f"cam={','.join(f'{c:g}' for c in CAM)}", f"target={','.join(f'{c:g}' for c in TARGET)}", f"floor={FLOOR}"]
    subprocess.run(cmd + plys, check=True, capture_output=True)
    return [Image.open(folder / f"f{i:03d}.png").convert("RGBA") for i in range(len(jobs))]


def on_white(im, box=None, pad=14):
    flat = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im).convert("RGB")
    if box is None:
        al = np.asarray(im)[..., 3] > 8
        ys, xs = np.flatnonzero(al.any(1)), np.flatnonzero(al.any(0))
        box = (max(xs[0] - pad, 0), max(ys[0] - pad, 0), min(xs[-1] + pad, im.width), min(ys[-1] + pad, im.height))
    return flat.crop(box), box


def colorbar(fig, rect):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(mpl.cm.ScalarMappable(mpl.colors.Normalize(0, AMP), CMAP), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, pad=2)
    cb.set_ticks(np.linspace(0, AMP, 6))
    cb.ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
    cb.ax.set_title("displacement as drawn (mm)", fontsize=mpl.rcParams["legend.fontsize"], pad=3, loc="left")


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    # the fundamental at its extreme, for the card and as the crop box of every picture
    (raw,) = render([(0, 0.0)], (2000, 1125), 96, tmp)
    still, BOX = on_white(raw)
    card = still.resize((640, round(still.height * 640 / still.width)), Image.LANCZOS)
    top = max((card.height - 360) // 2, 0)
    bg = Image.new("RGB", (640, 360), "white")
    bg.paste(card.crop((0, top, 640, top + 360)), (0, max((360 - card.height) // 2, 0)))
    bg.save(out / f"{STEM}_card.png", optimize=True)
    print(f"[{STEM}] card written, crop box {BOX}", flush=True)

    # the sheet: the first modes, each at its extreme
    raws = render([(m, 0.0) for m in SHEET], (2000, 1125), 96, tmp)
    tiles = [on_white(r, BOX)[0] for r in raws]
    ncol = 2
    nrow = -(-len(tiles) // ncol)
    W = 6.4
    th = W / ncol * tiles[0].height / tiles[0].width / 0.88  # the cell, with room above each tile for its label
    fig = plt.figure(figsize=(W, nrow * th + 0.55), layout="none")
    H = fig.get_figheight()
    for i, (m, im) in enumerate(zip(SHEET, tiles)):
        ax = fig.add_axes([(i % ncol) / ncol, 0.55 / H + (nrow - 1 - i // ncol) * th / H, 1 / ncol, 0.88 * th / H])
        ax.imshow(np.asarray(im), interpolation="lanczos")
        ax.set_axis_off()
        name = f"  {NAMES[m]}" if NAMES else ""
        fs.label(ax, f"{freq[m]:.0f} Hz{name}")
    colorbar(fig, [0.07, 0.17 / H, 0.30, 0.09 / H])
    fs.save(fig, out / f"{STEM}.png")
    print(f"[{STEM}] sheet written", flush=True)

    if make_gif:  # one period of the fundamental, slowed down: 36 frames, looping
        n = 36
        phases = 2 * np.pi * np.arange(n) / n
        frames = render([(0, p) for p in phases], (1280, 720), 24, tmp)
        box = tuple(round(v * 1280 / 2000) for v in BOX)
        gif = fs.Gif(fps=20, dpi=100)
        for k, im in enumerate(frames):
            flat, _ = on_white(im, box)
            fig = plt.figure(figsize=(6.4, 6.4 * flat.height / flat.width), layout="none")
            ax = fig.add_axes([0, 0, 1, 1])
            ax.imshow(np.asarray(flat), interpolation="lanczos")
            ax.set_axis_off()
            fs.label(ax, f"{freq[0]:.0f} Hz, $t = {k / n / freq[0] * 1e3:.2f}$ ms")
            gif.add(fig)
            plt.close(fig)
        gif.save(out / f"{STEM}.gif", hold_last=0.0, colors=255)
        print(f"[{STEM}] gif written: {n} frames, {(out / f'{STEM}.gif').stat().st_size / 1e6:.2f} MB", flush=True)
