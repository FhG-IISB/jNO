"""Figures of the two-layer room: iso-surfaces of the computed pressure, rendered with Blender.

Each frame draws the surfaces u = +LEVEL (vermillion) and u = -LEVEL (blue) of the computed pulse, resampled from
the spectral nodes to a uniform grid by cubic splines (a smooth interpolant of the Q5 polynomial; the surface is
the level set of the P1 field on that grid, no smoothing). A pale plane marks the interface between the slow
layer (below) and the fast layer; the thin frame is the room. One fixed pair of levels serves every frame, so the
pulse fades as it spreads. Blender (the render script `BLENDER_RENDER_SCRIPT`) lights the scene, the colours carry
the sign of the pressure only.

    python spectral_wave_layers_3d.py DATA.npz OUT_DIR [--gif]
"""

import sys
import tempfile
from pathlib import Path

import mesh3d
import numpy as np
from PIL import Image

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
STEM = "spectral_wave_layers_3d"
U, T, GRID, SRC = data["u"], data["t"], data["grid"], data["src"]
LEVEL = 0.04  # the pressure of the surfaces
CARD_FRAME = 22  # the state drawn on the gallery card
POS, NEG, PLANE = (213, 94, 0, 255), (0, 114, 178, 255), (86, 180, 233, 60)
INK = (26, 32, 44, 255)
SCALE, CAM, TARGET = 2.4, (3.6, -5.6, 3.4), (0.1, 0.1, -0.1)
GIF_W = 520  # animation width in pixels (the size budget is 2 MB)

n = len(GRID)
IDX = np.arange(n**3).reshape(n, n, n)
CUBE = np.stack(
    [
        IDX[:-1, :-1, :-1],
        IDX[1:, :-1, :-1],
        IDX[1:, 1:, :-1],
        IDX[:-1, 1:, :-1],
        IDX[:-1, :-1, 1:],
        IDX[1:, :-1, 1:],
        IDX[1:, 1:, 1:],
        IDX[:-1, 1:, 1:],
    ],
    -1,
).reshape(-1, 8)
TETS = CUBE[:, [[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]]].reshape(-1, 4)
PTS = np.stack(np.meshgrid(GRID, GRID, GRID, indexing="ij"), -1).reshape(-1, 3)
CENTRE = np.array([0.5, 0.5, 0.5])


def bar(a, b, r=0.004, k=8):
    """A thin closed cylinder between two points (an edge of the room frame)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ax = (b - a) / np.linalg.norm(b - a)
    e1 = np.cross(ax, [1, 0, 0] if abs(ax[0]) < 0.9 else [0, 1, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(ax, e1)
    t = np.linspace(0, 2 * np.pi, k, endpoint=False)
    ring = np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2
    v = np.concatenate([a + r * ring, b + r * ring, [a, b]])
    i, j = np.arange(k), (np.arange(k) + 1) % k
    f = [
        np.stack([i, j, k + j], 1),
        np.stack([i, k + j, k + i], 1),
        np.stack([np.full(k, 2 * k), j, i], 1),
        np.stack([np.full(k, 2 * k + 1), k + i, k + j], 1),
    ]
    return v, np.concatenate(f)


HALF = n // 2  # the room is cut open at y = 1/2: only y >= 1/2 is drawn
SUB = np.arange(n**3).reshape(n, n, n)[:, HALF:, :]
SUBPTS = np.unique(SUB)


def half_tets():
    """Tetrahedra of the half block y >= 1/2, with node numbers local to the block."""
    keep = np.isin(CUBE, SUBPTS).all(1)
    t = TETS.reshape(len(CUBE), 6, 4)[keep].reshape(-1, 4)
    remap = np.full(n**3, -1)
    remap[SUBPTS] = np.arange(len(SUBPTS))
    return remap[t]


HT = half_tets()
HP = PTS[SUBPTS]


def scene(frame):
    parts = []
    for sign, colour in ((1, POS), (-1, NEG)):
        v, f = mesh3d.level_surface(HP, HT, sign * U[frame].reshape(-1)[SUBPTS], LEVEL)
        if len(f):
            parts.append((v, f, colour))
    corners = np.array([[x, y, z] for z in (0, 1) for y in (0.5, 1) for x in (0, 1)], float)
    edges = [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    for i, j in edges:
        parts.append((*bar(corners[i], corners[j]), INK))
    plane = np.array([[0, 0.5, 0.5], [1, 0.5, 0.5], [1, 1, 0.5], [0, 1, 0.5]], float)
    for tri in ([[0, 1, 2], [0, 2, 3]], [[0, 2, 1], [0, 3, 2]]):  # the interface, seen from both sides
        parts.append((plane, np.array(tri), PLANE))
    verts, faces, cols, base = [], [], [], 0
    for v, f, c in parts:
        verts.append((v - CENTRE) * SCALE)
        faces.append(f + base)
        cols.append(np.tile(c, (len(v), 1)))
        base += len(v)
    return np.concatenate(verts), np.concatenate(faces), np.concatenate(cols).astype(np.uint8)


def render(frame, png, fast=False):
    with tempfile.TemporaryDirectory() as tmp:
        ply = Path(tmp) / "scene.ply"
        mesh3d.write_ply(ply, *scene(frame))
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
            mesh3d_script, mesh3d.RENDER_SCRIPT = mesh3d.RENDER_SCRIPT, script
        try:
            mesh3d.blender_render(ply, png, cam=CAM, target=TARGET, floor=-0.5 * SCALE - 0.02)
        finally:
            if fast:
                mesh3d.RENDER_SCRIPT = mesh3d_script


def on_white(png, width, box=None):
    im = Image.open(png)
    flat = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im).convert("RGB")
    if box is None:
        a = np.asarray(im)[..., 3] > 8
        ys, xs = np.flatnonzero(a.any(1)), np.flatnonzero(a.any(0))
        pad = 20
        box = (max(xs[0] - pad, 0), max(ys[0] - pad, 0), min(xs[-1] + pad, im.width), min(ys[-1] + pad, im.height))
    flat = flat.crop(box)
    return flat.resize((width, round(flat.height * width / flat.width)), Image.LANCZOS), box


with tempfile.TemporaryDirectory() as tmp:
    raw = Path(tmp) / "still.png"
    render(CARD_FRAME, raw)
    _, BOX = on_white(raw, 100)  # the crop box, reused for the animation's frames
    box, _ = on_white(raw, 600)  # the whole room, as large as a 640 x 360 card holds, centred on white
    box = box.resize((round(box.width * 352 / box.height), 352), Image.LANCZOS)
    card = Image.new("RGB", (640, 360), "white")
    card.paste(box, ((640 - box.width) // 2, 4))
    card.quantize(colors=255).save(out / f"{STEM}_card.png", optimize=True)
print(f"[{STEM}] card written")

if make_gif:  # every frame cropped to the card render's box (scaled to the fast render), one shared palette
    frames = []
    with tempfile.TemporaryDirectory() as tmp:
        for k in [k for k in range(1, len(T)) if k % 4]:  # 45 of the 60 saved states: the size budget
            png = Path(tmp) / f"f{k:03d}.png"
            render(k, png, fast=True)
            if k == 1:
                scale = Image.open(png).width / 1500
                crop = tuple(int(round(b * scale)) for b in BOX)
            frames.append(on_white(png, GIF_W, crop)[0])
            print(f"frame {k}/{len(T) - 1}", flush=True)
    h = min(f.height for f in frames)
    frames = [f.crop((0, (f.height - h) // 2, GIF_W, (f.height - h) // 2 + h)) for f in frames]
    sample = Image.fromarray(np.concatenate([np.asarray(f) for f in frames[::4]]))
    palette = sample.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    ms = [66] * (len(q) - 1) + [1500]
    q[0].save(out / f"{STEM}.gif", save_all=True, append_images=q[1:], duration=ms, loop=0, optimize=True, disposal=1)
    print(f"[{STEM}] gif written: {len(q)} frames, {(out / f'{STEM}.gif').stat().st_size / 1e6:.2f} MB")
