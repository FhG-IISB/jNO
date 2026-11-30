"""Figures of the double-slit tutorial: |psi|^2 with the phase as hue (domain colouring) as an animation, and the
time-integrated intensity on the screen with the predicted fringe spacing.

Colour: the hue is arg(psi) on a perceptually even wheel (OKLCH, fixed lightness and chroma), the density sets how
far the colour departs from the white ground (sqrt, so the tails show). Nothing else is drawn but the wall (ink)
and the screen (dashed line).

    python schrodinger_double_slit.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
re, im, xs, ys, ts = data["re"], data["im"], data["x"], data["y"], data["t"]  # (frames, nx, ny)
K0, GAP, SLIT, WALL, XS, V0 = data["params"]
XLIM, YLIM = (-12.0, 30.0), (-12.5, 12.5)  # wide: the slits on the left, the fringes fanning out to the right
ix = np.flatnonzero((xs >= XLIM[0]) & (xs <= XLIM[1]))
iy = np.flatnonzero((ys >= YLIM[0]) & (ys <= YLIM[1]))
dx, dy = xs[1] - xs[0], ys[1] - ys[0]
EXTENT = (xs[ix[0]] - dx / 2, xs[ix[-1]] + dx / 2, ys[iy[0]] - dy / 2, ys[iy[-1]] + dy / 2)
INK_RGB = np.array([0.10, 0.125, 0.17])


def oklch(L, C, h):
    """sRGB (clipped) of OKLCH colours; h in radians."""
    a, b = C * np.cos(h), C * np.sin(h)
    l_, m_, s_ = (
        (L + 0.3963377774 * a + 0.2158037573 * b) ** 3,
        (L - 0.1055613458 * a - 0.0638541728 * b) ** 3,
        (L - 0.0894841775 * a - 1.2914855480 * b) ** 3,
    )
    lin = np.stack(
        [
            4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_,
            -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_,
            -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_,
        ],
        -1,
    )
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


# the wall, exactly as the tutorial writes it
X, Y = np.meshgrid(xs[ix], ys[iy], indexing="ij")
slits = (np.abs(Y - GAP / 2) < SLIT / 2) | (np.abs(Y + GAP / 2) < SLIT / 2)
wall = (np.abs(X) < WALL / 2) & ~slits  # (nx, ny)
rho0 = (re[0] ** 2 + im[0] ** 2).max()
IMAX = 0.2 * rho0


def colour(k):
    r, i = re[k][np.ix_(ix, iy)], im[k][np.ix_(ix, iy)]
    rho = r**2 + i**2
    w = np.clip(np.sqrt(rho / IMAX), 0, 1)[..., None]
    rgb = 1 - w * (1 - oklch(0.62, 0.15, np.arctan2(i, r))[:])
    rgb[wall] = INK_RGB
    return np.transpose(rgb, (1, 0, 2))  # rows = y


def wheel(ax):
    n = 90
    g = np.linspace(-1, 1, n)
    gx, gy = np.meshgrid(g, g)
    rr = np.hypot(gx, gy)
    rgba = np.concatenate([oklch(0.62, 0.15, np.arctan2(gy, gx)), ((rr < 1) & (rr > 0.55))[..., None].astype(float)], -1)
    ax.imshow(rgba, origin="lower", extent=(-1, 1, -1, 1), interpolation="bilinear")
    ax.set_axis_off()
    ax.text(0, 0, r"arg $\psi$", ha="center", va="center", fontsize=6.5, color=fs.INK)


def frame_axes(figsize):
    fig = plt.figure(figsize=figsize, layout=None)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    im_ = ax.imshow(colour(0), origin="lower", extent=EXTENT, interpolation="bilinear", rasterized=True)
    ax.set_xlim(EXTENT[:2])
    ax.set_ylim(EXTENT[2:])
    ax.axvline(XS, color=fs.INK, lw=0.5, ls=(0, (3, 3)))
    return fig, ax, im_


W = 3.4
size = (W, W * (EXTENT[3] - EXTENT[2]) / (EXTENT[1] - EXTENT[0]))
fig, ax, img = frame_axes(size)
ax.plot([EXTENT[0] + 2.0, EXTENT[0] + 7.0], [EXTENT[2] + 1.0] * 2, color=fs.INK, lw=0.8)
ax.text(EXTENT[0] + 4.5, EXTENT[2] + 1.6, "5 length units", ha="center", va="bottom", fontsize=6.5, color=fs.INK)
wax = fig.add_axes([0.01, 0.80, 0.16, 0.16 * size[0] / size[1]])
wheel(wax)
tag = ax.text(0.98, 0.97, "", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=fs.INK)

# the screen: the intensity the packet leaves on the dashed line, with the predicted fringes
screen = data["screen"]
screen = screen / screen.max()
lam, L = 2 * np.pi / K0, XS - WALL / 2
fig2, ax2 = plt.subplots(figsize=fs.SIZE["full"])
sel = np.abs(ys) <= 14
fs.line(ax2, ys[sel], screen[sel], 0, markers=False, ls="-", lw=1.4, label="computed")
pred = float(data["expected"])
for m in range(-4, 5):
    ax2.axvline(m * pred, **{**fs.REFERENCE, "lw": 0.6}, label=r"$\lambda L/d$ apart" if m == -4 else None)
ax2.set_xlim(-14, 14)
ax2.set_ylim(0, 1.05)
ax2.set_xlabel("position along the screen $y$")
ax2.set_ylabel(r"$\int|\psi|^2\,dt$ (relative)")
fs.legend(ax2)
fs.save(fig2, out / "schrodinger_double_slit_screen.png")

# gallery card: the pattern behind the wall, one frame
kcard = int(np.argmin(np.abs(ts - 3.6)))
card, cax = fs.card_axes()
cax.imshow(colour(kcard), origin="lower", extent=EXTENT, interpolation="bilinear")
cax.set_xlim(-3.0, 3.0 + 27.0 - 6.0 + 0.0)
cax.set_xlim(-2.0, 25.0)
cax.set_ylim(-7.6, 7.6)
cax.set_aspect("auto")
cax.set_axis_off()
fs.save_card(card, out / "schrodinger_double_slit_card.png")

if make_gif:
    gif = fs.Gif(fps=14, dpi=int(640 / size[0]))  # 640 px wide
    for k in range(0, len(ts), 3):
        img.set_data(colour(k))
        tag.set_text(f"$t$ = {ts[k]:.2f}")
        gif.add(fig)
    gif.save(out / "schrodinger_double_slit.gif", hold_last=1.5, colors=160)
