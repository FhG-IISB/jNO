"""Figures of the shaft-and-flange tutorial: the CAD part twice, temperature (left) and von Mises stress (right), in Blender.

The surface of the tetrahedral mesh (the faces that belong to one tetrahedron) is drawn with the computed nodal values
as vertex colours: temperature rise with a warm map, von Mises stress with a cool one, each on one fixed range for every
frame. The renders are lit and cast a soft shadow on a white ground; the colour bars are added afterwards. The still is
the instant of the largest von Mises stress, the animation runs over the whole warm-up, dense while the shaft heats.

    python shaft_flange_thermal_stress.py DATA.npz OUT_DIR [--gif]
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import style as fs
from mesh3d import BLENDER, _boundary_faces, write_ply
from PIL import Image

STEM = "shaft_flange_thermal_stress"
data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
X, tets, t, theta, mises = data["points"], data["tets"], data["t"], data["theta"], data["mises"] / 1e6  # MPa
SC, DX, CAM_DIST, AZ, EL = 4.0, 0.31, 8.2, -24.0, 20.0  # scene units per metre, offset of the two parts (m), camera
TARGET, FLOOR = (0.0, 0.0, 0.2 * SC), -0.02
TEMP = mpl.colors.LinearSegmentedColormap.from_list("t", mpl.colormaps["inferno"](np.linspace(0.18, 0.95, 256)))
STRESS = mpl.colors.LinearSegmentedColormap.from_list("s", mpl.colormaps["YlGnBu"](np.linspace(0.25, 1.0, 256)))

faces = _boundary_faces(X, tets)  # the part's surface
used, inv = np.unique(faces, return_inverse=True)
surf, faces = X[used], inv.reshape(-1, 3)
theta, mises = theta[:, used], mises[:, used]
TMAX = float(np.ceil(theta.max() / 10) * 10)
SMAX = float(np.ceil(np.percentile(mises[:, :], 99.95) / 5) * 5)
K_STILL = int(np.argmax(mises.max(axis=1)))  # the instant of the largest stress
print(f"temperature range 0 to {TMAX:g} K, stress 0 to {SMAX:g} MPa, still at t = {t[K_STILL] / 60:.0f} min")

az, el = np.radians(AZ), np.radians(EL)
CAM = tuple(np.array(TARGET) + CAM_DIST * np.array([np.sin(-az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)]))


def scene(k):
    """Two copies of the surface side by side: temperature on the left, von Mises stress on the right."""
    cols = [
        (TEMP(np.clip(theta[k] / TMAX, 0, 1)) * 255).astype(np.uint8),
        (STRESS(np.clip(mises[k] / SMAX, 0, 1)) * 255).astype(np.uint8),
    ]
    verts = np.concatenate([(surf + [s * DX, 0, 0]) * SC for s in (-1, 1)])
    return verts, np.concatenate([faces, faces + len(surf)]), np.concatenate(cols)


def render(ks, size, samples, folder):
    plys = []
    for k in ks:
        write_ply(folder / f"f{k:03d}.ply", *scene(k))
        plys.append(str(folder / f"f{k:03d}.ply"))
    script = Path(__file__).with_name(f"{STEM}_blender.py")
    cmd = [BLENDER, "-b", "-noaudio", "-P", str(script), "--", str(folder), str(size[0]), str(size[1]), str(samples)]
    cmd += [f"cam={','.join(f'{c:g}' for c in CAM)}", f"target={','.join(map(str, TARGET))}", f"floor={FLOOR}"] + plys
    subprocess.run(cmd, check=True, capture_output=True)
    return [Image.open(folder / f"f{k:03d}.png").convert("RGBA") for k in ks]


def on_white(im, box=None):
    flat = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im).convert("RGB")
    if box is None:
        a = np.asarray(im)[..., 3] > 8
        ys, xs = np.flatnonzero(a.any(1)), np.flatnonzero(a.any(0))
        pad = 24
        box = (max(xs[0] - pad, 0), max(ys[0] - pad, 0), min(xs[-1] + pad, im.width), min(ys[-1] + pad, im.height))
    return flat.crop(box), box


def composite(img, label=None):
    """A figure of the render (above) with a colour bar under each part."""
    W, bars, head = 6.4, 0.55, 0.25  # inches: the figure, the colour bars under it, the label over it
    H = W * img.shape[0] / img.shape[1] + bars + head
    fig = plt.figure(figsize=(W, H), layout="none")
    ax = fig.add_axes([0, bars / H, 1, 1 - (bars + head) / H])
    ax.imshow(img, interpolation="lanczos")
    ax.set_axis_off()
    for x0, cmap, vmax, name in (
        (0.07, TEMP, TMAX, "temperature rise (K)"),
        (0.57, STRESS, SMAX, "von Mises stress (MPa)"),
    ):
        cax = fig.add_axes([x0, 0.17 / H, 0.36, 0.09 / H])
        cb = fig.colorbar(mpl.cm.ScalarMappable(mpl.colors.Normalize(0, vmax), cmap), cax=cax, orientation="horizontal")
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0, pad=2)
        cb.set_ticks(np.linspace(0, vmax, 5))
        cb.ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
        cb.ax.set_title(name, fontsize=mpl.rcParams["legend.fontsize"], pad=3, loc="left")
    if label:
        fs.label(ax, label)
    return fig


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (raw,) = render([K_STILL], (2000, 1125), 96, tmp)
    still, box = on_white(raw)
    still_w = still.width
    fs.save(composite(np.asarray(still), f"$t = {t[K_STILL] / 60:.0f}$ min"), out / f"{STEM}.png")
    big = Image.open(out / f"{STEM}.png").convert(
        "RGB"
    )  # shrink to keep the page light (smooth shading does not palettise)
    big.resize((900, round(big.height * 900 / big.width)), Image.LANCZOS).save(out / f"{STEM}.png", optimize=True)
    card = still.resize((640, round(still.height * 640 / still.width)), Image.LANCZOS)
    top = max((card.height - 360) // 2, 0)
    card.crop((0, top, 640, top + 360)).save(out / f"{STEM}_card.png", optimize=True)
    print(f"[{STEM}] png and card written", flush=True)

    if make_gif:
        ks = list(range(len(t)))
        raws = render(ks, (1280, 720), 24, tmp)
        gif = fs.Gif(fps=20, dpi=100)
        crop = None
        for k, im in zip(ks, raws):
            flat, crop = on_white(im, crop if crop else tuple(round(b * 1280 / 2000) for b in box))
            fig = composite(np.asarray(flat), f"$t = {t[k] / 60:.0f}$ min")
            gif.add(fig)
            plt.close(fig)
        gif.save(out / f"{STEM}.gif", hold_last=2.0, colors=255)
        print(f"[{STEM}] gif written: {len(ks)} frames, {(out / f'{STEM}.gif').stat().st_size / 1e6:.2f} MB", flush=True)
