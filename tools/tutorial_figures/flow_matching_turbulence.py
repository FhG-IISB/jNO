"""Figures of the flow-matching turbulence tutorial: a GIF of four noise draws flowing into vorticity fields along the
learned velocity, a still grid of solver fields against generated ones, the statistics they are checked on (E(k) and the
vorticity histogram), and the gallery card.

    python flow_matching_turbulence.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
path, gen, real = data["path"], data["samples"], data["test"]  # (steps, 4, N, N), (16, N, N), (16, N, N)
L, NU, T, N = (float(v) for v in data["params"])
CMAP = "PRGn"
vm = float(fs.nice(np.percentile(np.abs(real), 99.8)))
ticks = fs.colorbar_ticks(-vm, vm)[0]
ext = (0, L, 0, L)

# Still: five held-out solver fields above five generated ones, one signed scale.
ncol = 5
fig, axes = plt.subplots(2, ncol, figsize=fs.field_size(ncol, 2 * 1.0 + 0.1, width=6.4, extra=0.2))
for r, (name, a) in enumerate((("solver (held out)", real), ("flow matching", gen))):
    for c in range(ncol):
        ax = axes[r, c]
        im = fs.grid_field(
            ax,
            a[c].T,
            ext,
            vmin=-vm,
            vmax=vm,
            cmap=CMAP,
            bar=False,
            scale=(1.0 if (r, c) == (1, 0) else False),
            interpolation="bicubic",
        )
        if c == 0:
            fs.label(ax, name)
fs.colorbar(axes[0, -1], im, ticks, title="$\\omega$")
fs.save(fig, out / "flow_matching_turbulence.png", dpi=120)

# Statistics: isotropic energy spectrum and the vorticity histogram, generated against the two sets of solver fields.
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.6))
k = data["k"]
fs.line(a1, k, data["spec_train"], 1, markers=False, label="solver, training")
fs.line(a1, k, data["spec_test"], 0, markers=False, label="solver, held out")
fs.line(a1, k, data["spec_gen"], 3, markers=False, lw=1.3, label="flow matching")
a1.set_xscale("log")
a1.set_yscale("log")
a1.set_xlabel("wavenumber $k$")
a1.set_ylabel("$E(k)$")
a1.set_xlim(1, k[-1])
a1.legend(loc="lower left")
edges = np.linspace(-4, 4, 41)
mid = 0.5 * (edges[1:] + edges[:-1])
fs.line(a2, mid, data["hist_test"], 0, markers=False, label="solver, held out")
fs.line(a2, mid, data["hist_gen"], 3, markers=False, lw=1.3, label="flow matching")
a2.set_yscale("log")
a2.set_ylim(1e-5, 1e-1)
a2.set_xlabel("$\\omega\\,/\\,\\omega_\\mathrm{rms}$")
a2.set_ylabel("probability per bin")
a2.legend(loc="lower center")
fs.save(fig, out / "flow_matching_turbulence_statistics.png")

# Card: a generated field, cropped to 16:9, edge to edge.
card, cax = fs.card_axes()
cax.imshow(gen[1].T, extent=ext, origin="lower", cmap=CMAP, vmin=-vm, vmax=vm, interpolation="bicubic")
half = 0.5 * L * 9 / 16
cax.set_ylim(0.5 * L - half, 0.5 * L + half)
cax.set_aspect("auto")
fs.save_card(card, out / "flow_matching_turbulence_card.png")

if make_gif:
    fig, axs = plt.subplots(1, 2, figsize=(4.8, 2.4), layout=None)
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99, 0.03, 0.03)
    ims = []
    for i, ax in enumerate(axs):
        ims.append(
            ax.imshow(path[0, i].T, extent=ext, origin="lower", cmap=CMAP, vmin=-vm, vmax=vm, interpolation="bilinear")
        )
        ax.set_axis_off()
    tag = axs[0].text(0.03, 0.97, "", transform=axs[0].transAxes, ha="left", va="top", fontsize=8, color=fs.INK)
    gif = fs.Gif(fps=20, dpi=100)
    steps = list(range(0, len(path), 3))
    for i in steps:
        for im, a in zip(ims, path[i]):
            im.set_data(a.T)
        tag.set_text(f"$t$ = {i / (len(path) - 1):.2f}")
        gif.add(fig)
    gif.save(out / "flow_matching_turbulence.gif", hold_last=1.5, colors=255)
