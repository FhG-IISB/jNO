"""Figures of the Swift-Hohenberg defect-labyrinth tutorial: GIF, gallery card, and energy / defect / spectrum plots.

python swift_hohenberg_spectral.py DATA.npz OUT_DIR [--gif]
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
u, t = data["u"], data["t"]
L, R_PARAM, N = (float(v) for v in data["params"])
i_sat = int(data["i_sat"])
n_defects = data["n_defects"]
offsets_p, offsets_m = data["offsets_p"], data["offsets_m"]
xp_all, yp_all = data["xp"], data["yp"]
xm_all, ym_all = data["xm"], data["ym"]
vmax = float(np.percentile(np.abs(u[-1]), 99.5))

# Symmetric diverging pine-teal <-> warm ivory <-> deep plum palette centred at u = 0 so stripes and defect cores pop cleanly.
INK_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "pine_plum",
    [
        (0.0, "#173f3a"),
        (0.28, "#5d998d"),
        (0.50, "#faf6ed"),
        (0.72, "#b36a8a"),
        (1.0, "#471439"),
    ],
)
PLUS_COLOR = fs.ORANGE  # +1/2 hairpin cap (gold circles)
MINUS_COLOR = fs.SKY  # -1/2 Y-junction (sky triangles)


def upsample(field, factor=2):
    """Exact periodic Fourier upsampling with symmetric Nyquist splitting so curves have zero pixel blur."""
    n = field.shape[0]
    m = int(round(n * factor))
    if m == n:
        return field
    f_hat = np.fft.rfft2(field)
    pad = np.zeros((m, m // 2 + 1), dtype=f_hat.dtype)
    h = n // 2
    pad[:h, :h] = f_hat[:h, :h]
    pad[m - h + 1 :, :h] = f_hat[h + 1 :, :h]
    pad[h, :h] = 0.5 * f_hat[h, :h]
    pad[m - h, :h] = 0.5 * f_hat[h, :h]
    pad[:h, h] = 0.5 * f_hat[:h, h]
    pad[m - h + 1 :, h] = 0.5 * f_hat[h + 1 :, h]
    pad[h, h] = 0.25 * f_hat[h, h]
    pad[m - h, h] = 0.25 * f_hat[h, h]
    return np.fft.irfft2(pad, s=(m, m)) * (m / n) ** 2


def wrapped_grid(field, factor=2):
    """Upsample and append the periodic seam so node 0 sits at 0 and node M sits at L with no half-cell shift."""
    up = upsample(field, factor=factor)
    m = up.shape[0]
    h = L / m
    ext = (-0.5 * h, L + 0.5 * h, -0.5 * h, L + 0.5 * h)
    return np.pad(up, ((0, 1), (0, 1)), mode="wrap").T, ext


def get_cores(m):
    s0, s1 = int(offsets_p[m]), int(offsets_p[m + 1])
    t0, t1 = int(offsets_m[m]), int(offsets_m[m + 1])
    return xp_all[s0:s1], yp_all[s0:s1], xm_all[t0:t1], ym_all[t0:t1]


def save_gif(gif, path, hold, colors=220):
    """Build one shared palette across sampled frames so neither stripes nor defect markers flicker."""
    step = max(1, len(gif.frames) // 16)
    pal = Image.fromarray(np.concatenate(gif.frames[::step] + [gif.frames[-1]])).quantize(
        colors=colors, method=Image.Quantize.MEDIANCUT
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


def top_legend(ax):
    h, lb = ax.get_legend_handles_labels()
    ax.legend(h, lb, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=1, borderaxespad=0, frameon=False)


# Gallery card: crisp 2x-upsampled (768^2) annealed labyrinth, cropped 16:9 edge-to-edge (no markers).
k_card = len(t) - 1
u_card, ext_card = wrapped_grid(u[k_card], factor=2)
fig_c, ax_c = fs.card_axes()
fs.grid_field(ax_c, u_card, ext_card, vmin=-vmax, vmax=vmax, cmap=INK_CMAP, bar=False, scale=False)
cy, half_h = 0.5 * L, 0.5 * L * 9 / 16
y_lo, y_hi = cy - half_h, cy + half_h
ax_c.set_xlim(0.0, L)
ax_c.set_ylim(y_lo, y_hi)
ax_c.set_aspect("auto")
card_path = fs.save_card(fig_c, out / "swift_hohenberg_spectral_card.png")
Image.open(card_path).convert("RGB").quantize(colors=255, method=Image.Quantize.MEDIANCUT).save(card_path, optimize=True)

# Companion 3-panel physics plot: (1) Lyapunov energy F/L^2, (2) +-1/2 defect coarsening, (3) azimuthal power P(k).
fig_e, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(6.4, 2.95))

F_density = data["F_density"]
f_roll = -(R_PARAM**2) / 6
fs.line(ax1, t, F_density, 4, markers=False, ls="-", lw=1.4, label="$F[u] / L^2$")
ax1.axhline(f_roll, **fs.REFERENCE, label="1-D roll $-r^2 / 6$")
ax1.set_xlim(0.0, t[-1])
ax1.set_ylim(f_roll * 1.08, 0.002)
ax1.set_xlabel("time $t$")
ax1.set_ylabel("free energy $F / L^2$")
ax1.xaxis.set_major_locator(mticker.FixedLocator([0, 60, 120, 180]))
top_legend(ax1)

t_def = t[i_sat:]
nd_sat = n_defects[i_sat:]
fs.line(ax2, t_def, nd_sat, 3, markers=False, ls="-", lw=1.4, label="total $N_{\\pm 1/2}$")
fs.line(ax2, t_def, 0.5 * nd_sat, 1, markers=False, lw=1.2, label="$N_{+1/2} = N_{-1/2}$")
ax2.set_xlim(0.0, t[-1])
ax2.set_ylim(0.0, 160.0)
ax2.set_xlabel("time $t$")
ax2.set_ylabel("disclination cores")
ax2.xaxis.set_major_locator(mticker.FixedLocator([0, 60, 120, 180]))
ax2.yaxis.set_major_locator(mticker.FixedLocator([0, 40, 80, 120, 160]))
top_legend(ax2)

k = data["k"]
p_sat = data["p_rad_sat"][: len(k)]
p_end = data["p_rad_end"][: len(k)]
sel = (k > 0) & (k <= 4.5)
fs.line(ax3, k[sel], np.maximum(p_sat[sel], 1e-12), 0, markers=False, lw=1.1, label=f"$t = {t[i_sat]:.0f}$")
fs.line(ax3, k[sel], np.maximum(p_end[sel], 1e-12), 2, markers=False, ls="-", lw=1.4, label=f"$t = {t[-1]:.0f}$")
ax3.axvline(1.0, **fs.REFERENCE, label="$k_c = 1,\\; 3k_c$")
ax3.axvline(3.0, color=fs.INK, lw=0.6, ls=":")
ax3.set_yscale("log")
ax3.set_xlim(0.0, 4.5)
ax3.set_ylim(1e-11, 0.5)
ax3.xaxis.set_major_locator(mticker.FixedLocator([0, 1, 2, 3, 4]))
ax3.set_xlabel("wavenumber $k$")
ax3.set_ylabel("azimuthal power $P(k)$")
top_legend(ax3)

fs.save(fig_e, out / "swift_hohenberg_spectral_energy.png")

if make_gif:
    # Crisp 2x Fourier-upsampled marker-free labyrinth GIF (94 dpi, < 2 MB).
    early = np.linspace(0, int(0.20 * (len(t) - 1)), 12, dtype=int)
    late = np.linspace(int(0.20 * (len(t) - 1)) + 1, len(t) - 1, 22, dtype=int)
    frame_idx = np.unique(np.concatenate([early, late]))
    gif = fs.Gif(fps=11, dpi=94)
    fig, ax = plt.subplots(figsize=(4.2, 3.7))
    u0_vis, ext_gif = wrapped_grid(u[0], factor=2)
    im = fs.grid_field(
        ax,
        u0_vis,
        ext_gif,
        vmin=-vmax,
        vmax=vmax,
        cmap=INK_CMAP,
        scale=10.0,
        interpolation="bicubic",
    )
    ax.set_xlim(0.0, L)
    ax.set_ylim(0.0, L)
    lbl = fs.label(ax, f"order parameter $u$,  $t = {t[0]:.0f}$")
    for k_idx in frame_idx:
        uk_vis, _ = wrapped_grid(u[k_idx], factor=2)
        im.set_data(uk_vis)
        lbl.set_text(f"order parameter $u$,  $t = {t[k_idx]:.0f}$")
        gif.add(fig)
    plt.close(fig)
    save_gif(gif, out / "swift_hohenberg_spectral.gif", hold=1.8, colors=112)
