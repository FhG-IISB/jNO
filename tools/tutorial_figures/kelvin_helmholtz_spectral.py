"""Figures of the Kelvin-Helmholtz spectral channel tutorial: vorticity billow GIF, gallery card, and modal decay.

python kelvin_helmholtz_spectral.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import style as fs
from PIL import Image

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
w, t = data["w"], data["t"]
LX, RE, NX, NY = (float(v) for v in data["params"])
i_peak = int(data["i_peak"])
vmax = float(np.percentile(np.abs(w), 99.8))

# Warm ivory at irrotational background (w = 0) -> seafoam -> teal -> deep cobalt -> midnight for vortex cores (w < 0).
KH_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "kh_ivory_cobalt",
    [
        (0.0, "#0b1936"),
        (0.28, "#163f73"),
        (0.56, "#28768f"),
        (0.82, "#87c2b3"),
        (1.0, "#faf6ed"),
    ],
)


def save_gif(gif, path, hold):
    """Build one shared palette across evenly sampled frames."""
    step = max(1, len(gif.frames) // 16)
    pal = Image.fromarray(np.concatenate(gif.frames[::step] + [gif.frames[-1]])).quantize(
        colors=192, method=Image.Quantize.MEDIANCUT
    )
    q = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in gif.frames]
    ms = int(round(1000 / gif.fps))
    q[0].save(
        path,
        save_all=True,
        append_images=q[1:],
        optimize=True,
        loop=0,
        duration=[ms] * (len(q) - 1) + [int(1000 * hold)],
        disposal=1,
    )


# Gallery card: vortex pairing spiral near peak vertical kinetic energy, cropped 16:9 edge-to-edge.
k_card = min(len(t) - 1, i_peak + 4)
fig_c, ax_c = fs.card_axes()
fs.grid_field(
    ax_c,
    w[k_card].T,
    (0, LX, -1.0, 1.0),
    vmin=-8.0,
    vmax=0.0,
    cmap=KH_CMAP,
    bar=False,
    scale=False,
    interpolation="bicubic",
)
ax_c.set_xlim(0.0, LX)
ax_c.set_ylim(-1.0, 1.0)
ax_c.set_aspect("auto")
card_path = fs.save_card(fig_c, out / "kelvin_helmholtz_spectral_card.png")
Image.open(card_path).convert("RGB").quantize(colors=255, method=Image.Quantize.MEDIANCUT).save(card_path, optimize=True)

# Companion physics plot: vertical kinetic energy growth (left) and Fourier / Chebyshev spectral decay (right).
fig_m, (ax1, ax2) = plt.subplots(1, 2, figsize=fs.SIZE["full"])
ev = data["ev"]
fs.line(ax1, t[1:], ev[1:], 4, markers=False, ls="-", lw=1.4, label=r"$E_v = \frac{1}{2}\int v^2\,\mathrm{d}A$")
ax1.axvline(t[i_peak], **fs.REFERENCE, label=f"peak pairing $t = {t[i_peak]:.1f}$")
ax1.set_yscale("log")
ax1.set_xlim(0.0, t[-1])
ax1.set_ylim(2e-3, 1.0)
ax1.set_xlabel("time $t$")
ax1.set_ylabel("vertical kinetic energy $E_v$")
ax1.xaxis.set_major_locator(mticker.FixedLocator([0, 4, 8, 12, 16]))
fs.legend(ax1)

f_modes, t_modes = data["f_modes"], data["t_modes"]
fs.line(
    ax2,
    np.arange(len(f_modes)),
    np.maximum(f_modes / f_modes.max(), 1e-14),
    2,
    markers=False,
    ls="-",
    lw=1.3,
    label="Fourier ($x$)",
)
fs.line(
    ax2,
    np.arange(len(t_modes)),
    np.maximum(t_modes / t_modes.max(), 1e-14),
    0,
    markers=False,
    ls="-",
    lw=1.3,
    label="Chebyshev ($y$)",
)
ax2.set_yscale("log")
ax2.set_xlim(0, max(len(f_modes), len(t_modes)) - 1)
ax2.set_ylim(1e-5, 2.0)
ax2.set_xlabel("mode index $m$")
ax2.set_ylabel("normalised modal amplitude")
fs.legend(ax2)
fs.save(fig_m, out / "kelvin_helmholtz_spectral_modes.png")

if make_gif:
    frame_idx = np.linspace(0, len(t) - 1, 49, dtype=int)
    gif = fs.Gif(fps=12, dpi=106)
    fig, ax = plt.subplots(figsize=(5.2, 2.75))
    im = fs.grid_field(
        ax,
        w[0].T,
        (0, LX, -1.0, 1.0),
        vmin=-8.0,
        vmax=0.0,
        cmap=KH_CMAP,
        scale=1.0,
        interpolation="bicubic",
    )
    lbl = fs.label(ax, f"vorticity $\\omega$,  $t = {t[0]:.1f}$")
    for k_idx in frame_idx:
        im.set_data(w[k_idx].T)
        lbl.set_text(f"vorticity $\\omega$,  $t = {t[k_idx]:.1f}$")
        gif.add(fig)
    plt.close(fig)
    save_gif(gif, out / "kelvin_helmholtz_spectral.gif", hold=1.6)
