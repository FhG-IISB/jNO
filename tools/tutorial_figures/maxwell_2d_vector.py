"""Figures of the Maxwell tutorial: the magnitude of the in-plane electric field over one period.

The solve gives the complex amplitude E = (Ex, Ey) of a time-harmonic field. At time t the real field is
Re(E exp(-i omega t)); the frame shows its magnitude |E(t)| = sqrt(Re(Ex e)^2 + Re(Ey e)^2), computed
from the amplitude, so every phase is exact. The P2 field is drawn on the triangulation refined once
(each triangle cut into four through its edge-midpoint nodes), where the quadratic field is exactly the
piecewise-linear interpolant of its nodal values, so nothing is smoothed. One colour range for all frames.

    python maxwell_2d_vector.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from PIL import Image
from scipy.spatial import cKDTree

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pts, vtx, tris, E = data["points"], data["mesh_points"], data["triangles"], data["E"]

# the P2 triangulation: corners and edge midpoints are all nodes
tree = cKDTree(pts)
corner = tree.query(vtx[tris].reshape(-1, 2))[1].reshape(-1, 3)
mid = lambda i, j: tree.query(0.5 * (vtx[tris[:, i]] + vtx[tris[:, j]]))[1]
a, b, c, ab, bc, ca = (*corner.T, mid(0, 1), mid(1, 2), mid(2, 0))
fine = np.concatenate([np.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
tri = mtri.Triangulation(pts[:, 0], pts[:, 1], fine)

NFRAMES = 40
phases = np.exp(-2j * np.pi * np.arange(NFRAMES) / NFRAMES)
mag = np.sqrt(((E[None, :, :] * phases[:, None, None]).real ** 2).sum(-1))  # (frames, nodes)
vmax = fs.value_range(mag)[2]
cmap = "plasma"


def draw(ax, j, *, bar=True, scale=0.25):
    fs.field(ax, tri, mag[j], vmin=0.0, vmax=vmax, cmap=cmap, bar=bar, scale=scale)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)


def frame(j, size=(3.6, 3.0)):
    fig, ax = plt.subplots(figsize=size)
    draw(ax, j)
    fs.label(ax, f"$|E|$,  phase {360 * j / NFRAMES:.0f}\u00b0")
    return fig


fs.save(frame(NFRAMES // 8), out / "maxwell_2d_vector.png")

fig, ax = fs.card_axes()
draw(ax, NFRAMES // 8, bar=False, scale=False)
ax.set_ylim(0.5 - 9 / 32, 0.5 + 9 / 32)
ax.set_aspect("auto")
fs.save_card(fig, out / "maxwell_2d_vector_card.png")


class PaletteGif(fs.Gif):
    """fs.Gif with its shared palette built from every 5th frame, so the many levels of |E| do not band."""

    def save(self, path, *, colors=255, hold_last=1.0):
        sample = Image.fromarray(np.concatenate(self.frames[:: max(1, len(self.frames) // 8)], axis=0))
        palette = sample.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
        q = [Image.fromarray(f).quantize(palette=palette, dither=Image.Dither.NONE) for f in self.frames]
        ms = int(round(1000 / self.fps))
        q[0].save(
            path,
            save_all=True,
            append_images=q[1:],
            duration=[ms] * (len(q) - 1) + [int(1000 * hold_last)],
            loop=0,
            optimize=True,
            disposal=1,
        )
        return Path(path)


if make_gif:  # one period, looping
    gif = PaletteGif(fps=20, dpi=130)
    for j in range(NFRAMES):
        fig = frame(j)
        gif.add(fig)
        plt.close(fig)
    gif.save(out / "maxwell_2d_vector.gif", hold_last=1 / 20, colors=255)
