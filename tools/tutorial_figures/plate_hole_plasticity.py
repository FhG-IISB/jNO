"""Figures of the plate-with-a-hole plasticity tutorial: plastic strain and von Mises stress on the deformed plate.

The solve is the quarter plate x, y >= 0; the picture reflects it across the two symmetry axes (the displacement
components flip sign with the reflection), so the whole hole is seen. Each frame is one load step of the march, drawn on
the exact mesh displaced by the computed displacement times FACTOR (named on the page), the hole's undeformed outline
dashed. Plastic strain is in units of the yield strain sigma_y/E, stress in units of sigma_y. Nothing is interpolated
between load steps.

    python plate_hole_plasticity.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from matplotlib.colors import LinearSegmentedColormap
from scipy.spatial import cKDTree

FACTOR = 60.0  # displacement exaggeration, written on the page
HALF = 3.5  # the window shows |x|, |y| <= HALF around the hole (hole radius a)

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pts, cells, upts = data["points"], data["cells"], data["u_points"]
a, sy, pull = float(data["a"]), float(data["sy"]), data["pull"]
vm, pe = data["mises"] / sy, data["plastic_strain"] * 200.0 / sy  # E = 200 in the tutorial; strain in yield strains
U = data["displacement"][:, cKDTree(upts).query(pts)[1]]  # displacement at the vertices (the P2 field's vertex values)
k_peak = int(np.argmax(pull))
order = np.argsort(np.arctan2(pts[:, 1], pts[:, 0]))
arc = order[np.abs(np.hypot(*pts[order].T) - a) < 1e-6]  # hole-edge vertices, by angle
mirrors = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
PE_MAX, VM_MAX = float(np.ceil(pe.max())), float(np.ceil(vm.max() * 5) / 5)
WHITE_OR = LinearSegmentedColormap.from_list(
    "white_orrd", ["white"] + [plt.cm.OrRd(t) for t in np.linspace(0.12, 1, 8)]
)  # zero is white


def draw(ax, k, z, cmap, vmax, *, bar=True, scale=True, outline=True):
    im = None
    for sx, sy_ in mirrors:
        tri = mtri.Triangulation(sx * (pts[:, 0] + FACTOR * U[k, :, 0]), sy_ * (pts[:, 1] + FACTOR * U[k, :, 1]), cells)
        im = ax.tripcolor(tri, z[k], shading="gouraud", cmap=cmap, vmin=0.0, vmax=vmax, rasterized=True)
        if outline:
            ax.plot(
                sx * (pts[arc, 0] + FACTOR * U[k, arc, 0]),
                sy_ * (pts[arc, 1] + FACTOR * U[k, arc, 1]),
                color=fs.INK,
                lw=0.6,
            )
    th = np.linspace(0, 2 * np.pi, 200)
    if outline:
        ax.plot(a * np.cos(th), a * np.sin(th), color=fs.MUTED, lw=0.4, ls=(0, (3, 2)), zorder=3)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_xlim(-HALF, HALF)
    ax.set_ylim(-HALF, HALF)
    if scale:
        fs.scale_L(ax, 2.0, "a")
        ax.texts[-1].set_text("2a")
    if bar:
        ticks = np.arange(0, vmax + 1e-9, 1.0 if vmax > 3 else 0.5 if vmax > 1.5 else 0.2)
        fs.colorbar(ax, im, ticks)
    return im


def save_gif(gif, path, hold_last=1.5):
    """fs.Gif.save with a fixed palette: the two colour ramps plus greys for the text, so the smooth fields do not band."""
    from PIL import Image

    ramps = [(c(np.linspace(0, 1, 105))[:, :3] * 255).round() for c in (plt.get_cmap("viridis"), WHITE_OR)]
    greys = np.array(
        [
            np.array(fs.INK_RGB if hasattr(fs, "INK_RGB") else [26, 32, 44]) * (1 - w) + 255 * w
            for w in np.linspace(0, 1, 40)
        ]
    ).round()
    pal = Image.new("P", (1, 1))
    pal.putpalette(np.concatenate([*ramps, greys]).astype(np.uint8).ravel().tolist())
    q = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in gif.frames]
    ms = int(round(1000 / gif.fps))
    q[0].save(
        path,
        save_all=True,
        append_images=q[1:],
        duration=[ms] * (len(q) - 1) + [int(1000 * hold_last)],
        loop=0,
        optimize=True,
        disposal=1,
    )


def panel_label(ax, text):
    fs.label(ax, text)


k = k_peak
fig, axs = plt.subplots(1, 2, figsize=fs.field_size(2, 1.0))
draw(axs[0], k, pe, WHITE_OR, PE_MAX)
draw(axs[1], k, vm, "viridis", VM_MAX)
panel_label(axs[0], f"plastic strain / yield strain,  load {pull[k] / sy:.2f} $\\sigma_y$")
panel_label(axs[1], f"von Mises stress / $\\sigma_y$  (shape $\\times${FACTOR:g})")
fs.save(fig, out / "plate_hole_plasticity.png")

fig, ax = fs.card_axes()
draw(ax, k, vm, "viridis", VM_MAX, bar=False, scale=False, outline=False)
ax.set_aspect("auto")
ax.set_xlim(-HALF * 16 / 9 * 0.55, HALF * 16 / 9 * 0.55)
ax.set_ylim(-HALF * 0.55, HALF * 0.55)
fs.save_card(fig, out / "plate_hole_plasticity_card.png")

if make_gif:
    gif = fs.Gif(fps=20, dpi=100)
    for k in range(len(pull)):
        fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.3))
        draw(axs[0], k, pe, WHITE_OR, PE_MAX)
        draw(axs[1], k, vm, "viridis", VM_MAX)
        panel_label(axs[0], "plastic strain / yield strain")
        panel_label(
            axs[1], f"von Mises stress / $\\sigma_y$,   load {pull[k] / sy:.2f} $\\sigma_y$ ({'up' if k <= 70 else 'down'})"
        )
        gif.add(fig)
        plt.close(fig)
    save_gif(gif, out / "plate_hole_plasticity.gif")
