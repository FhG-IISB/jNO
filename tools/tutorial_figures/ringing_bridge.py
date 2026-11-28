"""Figures of the ringing-bridge tutorial: the bridge vibrating after the release, and its first four modes.

The bridge is drawn deformed by the computed displacement times SCALE (named on the page) on the exact mesh
vertices, coloured by the displacement magnitude |u| (viridis, one range for every frame); the thin grey
line is the undeformed outline (the boundary edges of the mesh). The animation shows the first three periods
of the ringing, slowed down (28 frames per period, 15 frames per second). The still shows the four lowest modes, each drawn at its own scale (written in the panel).

    python ringing_bridge.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from matplotlib.collections import LineCollection

SCALE = 2500.0  # displacement exaggeration of the animation, written on the page
PERIODS, PER_PERIOD, FPS = 3, 28, 15  # the animation: the first three periods, slowly (about 2 s each)

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
pts, cells, D, t = data["points"], data["cells"], data["displacement"].astype(float), data["t"]
modes, freq = data["modes"], data["freq"]
mag = np.linalg.norm(D, axis=-1)
umax = fs.value_range(mag, 0.0, mag.max())[2]

e = np.sort(np.concatenate([cells[:, [0, 1]], cells[:, [1, 2]], cells[:, [2, 0]]]), axis=1)
u_, cnt = np.unique(e, axis=0, return_counts=True)
rim = pts[u_[cnt == 1]]  # the boundary edges of the undeformed bridge
pad = 0.6 + SCALE * np.abs(D).max()


def draw(ax, disp, scale, vmax, *, bar=True, sc=2.0, pad=pad):
    tri = mtri.Triangulation(pts[:, 0] + scale * disp[:, 0], pts[:, 1] + scale * disp[:, 1], cells)
    fs.field(ax, tri, np.linalg.norm(disp, axis=1), vmin=0.0, vmax=vmax, cmap="viridis", bar=bar, scale=sc, unit="m")
    ax.add_collection(LineCollection(rim, colors=fs.MUTED, linewidths=0.4, zorder=4))
    ax.set_xlim(-pad, 20 + pad)
    ax.set_ylim(-0.3, 8.8 + pad)


# the still: the first four modes
fig, axes = plt.subplots(2, 2, figsize=(6.4, 3.9))
for j, ax in enumerate(axes.ravel()):
    phi = modes[:, :, j]
    s = 1.2 / np.abs(phi).max()  # the largest displacement drawn is 1.2 m
    draw(ax, phi, s, np.linalg.norm(phi, axis=1).max(), bar=False, sc=False if j else 2.0, pad=2.0)
    fs.label(ax, f"mode {j + 1}:  {freq[j]:.1f} Hz")
fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01, wspace=0.02, hspace=0.02)
fs.save(fig, out / "ringing_bridge.png")

k0 = int(np.argmax(mag.max(1)))
fig, ax = fs.card_axes()
draw(ax, D[k0], SCALE, umax, bar=False, sc=False)
ax.set_xlim(-0.2, 20.2)
ax.set_ylim(4.25 - 20.4 * 9 / 32, 4.25 + 20.4 * 9 / 32)
ax.set_aspect("auto")
fs.save_card(fig, out / "ringing_bridge_card.png")

if make_gif:
    gif = fs.Gif(fps=FPS, dpi=100)
    dt = float(t[1] - t[0])
    n_show = int(round(PERIODS / (float(freq[0]) * dt)))  # steps in the first PERIODS periods
    stride = max(1, round(n_show / (PERIODS * PER_PERIOD)))
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for k in range(0, min(n_show + 1, len(t)), stride):
        ax.clear()
        for a in fig.axes[1:]:
            a.remove()
        draw(ax, D[k], SCALE, umax)
        fs.label(ax, f"|u|,  t = {1000 * t[k]:.0f} ms  (shape $\\times${SCALE:g})")
        gif.add(fig)
    gif.save(out / "ringing_bridge.gif", hold_last=1 / FPS, colors=255)
