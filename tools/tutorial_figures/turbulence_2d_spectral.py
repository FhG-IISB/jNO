"""Figures of the 2-D spectral turbulence tutorial: vorticity field GIF, gallery card, and energy spectra.

python turbulence_2d_spectral.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import style as fs
from PIL import Image

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
w, t = data["w"], data["t"]
L, NU, N = (float(v) for v in data["params"])
i_peak = int(data["i_peak"])
vmax = float(np.percentile(np.abs(w[1:]), 99.5))


def save_gif(gif, path, hold):
    """Build one shared palette across evenly sampled frames so subtle filaments do not flicker."""
    step = max(1, len(gif.frames) // 16)
    pal = Image.fromarray(np.concatenate(gif.frames[::step] + [gif.frames[-1]])).quantize(
        colors=255, method=Image.Quantize.MEDIANCUT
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


# Gallery card: vivid filament & merger state shortly after peak palinstrophy, cropped 16:9 edge-to-edge.
k_card = min(len(t) - 1, i_peak + 10)
fig_c, ax_c = fs.card_axes()
fs.grid_field(ax_c, w[k_card].T, (0, L, 0, L), vmin=-vmax, vmax=vmax, cmap="BrBG_r", bar=False, scale=False)
cy, half_h = 0.5 * L, 0.5 * L * 9 / 16
ax_c.set_xlim(0.0, L)
ax_c.set_ylim(cy - half_h, cy + half_h)
ax_c.set_aspect("auto")
card_path = fs.save_card(fig_c, out / "turbulence_2d_spectral_card.png")
Image.open(card_path).convert("RGB").quantize(colors=255, method=Image.Quantize.MEDIANCUT).save(card_path, optimize=True)

# Companion physics plot: dual cascade in Fourier shells (left) and global E, Z, P histories (right).
fig_s, (ax1, ax2) = plt.subplots(1, 2, figsize=fs.SIZE["full"])
k = data["k"]
k_end = 100
sel = (k >= 1) & (k <= k_end)
fs.line(ax1, k[sel], np.maximum(data["ek0"][sel], 1e-12), 0, markers=False, lw=1.2, label="$t = 0$")
fs.line(
    ax1,
    k[sel],
    np.maximum(data["ekp"][sel], 1e-12),
    2,
    markers=False,
    lw=1.3,
    label=f"$t = {t[i_peak]:.1f}$ (peak $P$)",
)
fs.line(ax1, k[sel], np.maximum(data["ekf"][sel], 1e-12), 4, markers=False, lw=1.3, label=f"$t = {t[-1]:.0f}$")
ax1.set_xscale("log")
ax1.set_yscale("log")
ax1.set_xlim(1, k_end)
ax1.set_ylim(1e-7, 10.0)
ax1.set_xlabel("wavenumber $k$")
ax1.set_ylabel("kinetic energy spectrum $E(k)$")
fs.slope_triangle(ax1, 14.0, 2.5e-2, -3.0, width=0.35, below=False)
fs.legend(ax1)

E, Z, P = data["E"], data["Z"], data["P"]
fs.line(ax2, t, E / E[0], 4, markers=False, lw=1.3, label="$E / E_0$")
fs.line(ax2, t, Z / Z[0], 3, markers=False, lw=1.3, label="$Z / Z_0$")
fs.line(ax2, t, P / P.max(), 0, markers=False, lw=1.2, label="$P / P_{\\max}$")
ax2.set_xlim(0.0, t[-1])
ax2.set_ylim(0.0, 1.0)
ax2.xaxis.set_major_locator(mticker.FixedLocator([0, 6, 12, 18, 24]))
ax2.yaxis.set_major_locator(mticker.FixedLocator([0, 0.25, 0.5, 0.75, 1.0]))
ax2.set_xlabel("time $t$")
ax2.set_ylabel("normalised invariant")
fs.legend(ax2)
fs.save(fig_s, out / "turbulence_2d_spectral_spectrum.png")

if make_gif:
    # Keep GIF under the 2 MB repo budget with 255 colours and smooth playback.
    frame_idx = np.linspace(0, len(t) - 1, 42, dtype=int)
    gif = fs.Gif(fps=13, dpi=74)
    fig, ax = plt.subplots(figsize=(4.2, 3.7))
    im = fs.grid_field(
        ax,
        w[0].T,
        (0, L, 0, L),
        vmin=-vmax,
        vmax=vmax,
        cmap="BrBG_r",
        scale=1.0,
        interpolation="bilinear",
    )
    lbl = fs.label(ax, f"vorticity $\\omega$,  $t = {t[0]:.1f}$")
    for k_idx in frame_idx:
        im.set_data(w[k_idx].T)
        lbl.set_text(f"vorticity $\\omega$,  $t = {t[k_idx]:.1f}$")
        gif.add(fig)
    plt.close(fig)
    save_gif(gif, out / "turbulence_2d_spectral.gif", hold=1.5)
