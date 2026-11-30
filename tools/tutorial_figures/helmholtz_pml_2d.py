"""Figures of the Helmholtz + PML tutorial: the field over one period of the wave, with and without the PML.

The solve gives the complex amplitude u; the field at time t is Re(u exp(-i omega t)), computed from it, so
a frame is exact, not interpolated in time. Both panels share one symmetric colour range, clipped at a
quantile of |u| (the source's peak is far above the wavefronts).

    python helmholtz_pml_2d.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from PIL import Image

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pts, tris = data["points"], data["triangles"]
u = {"pml": data["u_pml"], "off": data["u_off"]}
L, w, k = data["geometry"]
tri = mtri.Triangulation(pts[:, 0], pts[:, 1], tris)
CMAP, NFRAMES = "BrBG", 30
vmax = fs.value_range(np.array([-1, 1]) * np.quantile(np.abs(u["pml"]), 0.97))[2]
phase = lambda z, j: (z * np.exp(-2j * np.pi * j / NFRAMES)).real  # Re(u exp(-i omega t)), t = j T / NFRAMES


def panels(j, *, bars=True, size=(6.4, 3.2)):
    fig, axes = plt.subplots(1, 2, figsize=size)
    for ax, key, name in zip(axes, ("pml", "off"), ("with PML", "no PML")):
        fs.field(ax, tri, phase(u[key], j), vmin=-vmax, vmax=vmax, cmap=CMAP, bar=bars and key == "off", scale=0.25)
        ax.set_xlim(0, L)
        ax.set_ylim(0, L)
        fs.label(ax, name)
        if key == "pml":  # the PML interface
            ax.plot([w, L - w, L - w, w, w], [w, w, L - w, L - w, w], color=fs.INK, lw=0.5, ls=(0, (3, 2)))
    return fig


fs.save(panels(0), out / "helmholtz_pml_2d.png", dpi=120)  # smooth gradients: a lower DPI keeps the file small

fig, ax = fs.card_axes()
fs.field(ax, tri, phase(u["pml"], 0), vmin=-vmax, vmax=vmax, cmap=CMAP, bar=False, scale=False)
ax.set_xlim(0, L)
ax.set_ylim(0.5 - L * 9 / 32, 0.5 + L * 9 / 32)
ax.set_aspect("auto")
card = fs.save_card(fig, out / "helmholtz_pml_2d_card.png")
Image.open(card).convert("RGB").quantize(colors=255, dither=Image.Dither.NONE).save(
    card, optimize=True
)  # keep it under 200 kB

if make_gif:  # one period, looping
    gif = fs.Gif(fps=20, dpi=84)
    for j in range(NFRAMES):
        fig = panels(j)
        gif.add(fig)
        plt.close(fig)
    gif.save(out / "helmholtz_pml_2d.gif", hold_last=1 / 24, colors=255)
