"""Figures of the Sod shock tube tutorial: density, velocity and pressure as the waves run (Roe flux).

The thin dashed line is the exact Riemann solution of the same initial jump (gamma = 1.4). The L1 errors
of density against it, at the final time, are printed for the page text.

    python sod_shock_tube_fvm.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs
from scipy.optimize import brentq

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
x, t, q, gamma = data["x"], data["t"], data["q"], float(data["gamma"])
G = gamma
rho = q[:, 0]
vel = q[:, 1] / rho
pres = (G - 1) * (q[:, 2] - 0.5 * q[:, 1] * vel)
X0 = 0.5
L, R = (1.0, 0.0, 1.0), (0.125, 0.0, 0.1)  # (rho, u, p)


def riemann(xs, time):
    """Exact solution of the Euler Riemann problem with a left rarefaction and a right shock (the Sod case)."""
    (rl, ul, pl), (rr, ur, pr) = L, R
    cl, cr = np.sqrt(G * pl / rl), np.sqrt(G * pr / rr)
    if time <= 0:
        s = xs < X0
        return np.where(s, rl, rr), np.zeros_like(xs), np.where(s, pl, pr)

    def fr(p):  # right shock
        a, b = 2 / ((G + 1) * rr), (G - 1) / (G + 1) * pr
        return (p - pr) * np.sqrt(a / (p + b))

    def fl(p):  # left rarefaction
        return 2 * cl / (G - 1) * ((p / pl) ** ((G - 1) / (2 * G)) - 1)

    ps = brentq(lambda p: fl(p) + fr(p) + ur - ul, 1e-8, 10.0)
    us = 0.5 * (ul + ur) + 0.5 * (fr(ps) - fl(ps))
    rsl = rl * (ps / pl) ** (1 / G)
    rsr = rr * ((ps / pr + (G - 1) / (G + 1)) / ((G - 1) / (G + 1) * ps / pr + 1))
    sh = ur + cr * np.sqrt((G + 1) / (2 * G) * ps / pr + (G - 1) / (2 * G))  # shock speed
    head, tail = ul - cl, us - np.sqrt(G * ps / rsl)
    xi = (xs - X0) / time
    r, u, p = np.empty_like(xs), np.empty_like(xs), np.empty_like(xs)
    for m, (a, b, c) in (
        (xi < head, L),
        ((xi >= tail) & (xi < us), (rsl, us, ps)),
        ((xi >= us) & (xi < sh), (rsr, us, ps)),
        (xi >= sh, R),
    ):
        r[m], u[m], p[m] = a, b, c
    m = (xi >= head) & (xi < tail)  # inside the fan
    uf = 2 / (G + 1) * (cl + xi[m] + (G - 1) / 2 * ul)
    cf = 2 / (G + 1) * (cl + (G - 1) / 2 * (ul - xi[m]))
    r[m], u[m], p[m] = rl * (cf / cl) ** (2 / (G - 1)), uf, pl * (cf / cl) ** (2 * G / (G - 1))
    return r, u, p


xe = np.linspace(0, 1, 2001)
ex = [riemann(xe, tk) for tk in t]
for name, key in (("roe", "q"), ("rusanov", "q_rusanov")):
    qq = data[key][-1]
    rexact = riemann(x, t[-1])[0]
    print(f"{name:8s} density L1 error at t = {t[-1]:.2f}: {np.sum(np.abs(qq[0] - rexact)) * (x[1] - x[0]):.2e}")

FIELDS = [(rho, "density $\\rho$", (0.0, 1.1)), (vel, "velocity $u$", (-0.1, 1.0)), (pres, "pressure $p$", (0.0, 1.1))]


def setup():
    fig, axs = plt.subplots(3, 1, figsize=(6.4, 4.6), sharex=True)
    arts = []
    for ax, (f, name, lim), i in zip(axs, FIELDS, range(3)):
        (ref,) = ax.plot(xe, ex[0][i], **fs.REFERENCE)
        (ln,) = ax.plot(x, f[0], color=fs.ORANGE, lw=1.4)
        ax.set_ylim(*lim)
        ax.set_xlim(0, 1)
        ax.set_ylabel(name)
        arts.append((ref, ln))
    axs[-1].set_xlabel("$x$")
    tag = fs.label(axs[0], "")
    fs.tidy(fig)
    return fig, arts, tag


def show(k, arts, tag):
    for i, (ref, ln) in enumerate(arts):
        ref.set_ydata(ex[k][i])
        ln.set_ydata(FIELDS[i][0][k])
    tag.set_text(f"$t = {t[k]:.3f}$")


fig, ax = fs.card_axes()
for f, c in ((rho[-1], fs.ORANGE), (pres[-1], fs.BLUE), (vel[-1], fs.GREEN)):
    ax.plot(x, f, color=c, lw=2.4, solid_capstyle="round")
ax.set_xlim(0.0, 1.0)
ax.set_ylim(-0.12, 1.12)
fs.save_card(fig, out / "sod_shock_tube_fvm_card.png")

if make_gif:
    gif = fs.Gif(fps=24, dpi=100)
    fig, arts, tag = setup()
    for k in range(len(t)):
        show(k, arts, tag)
        gif.add(fig)
    gif.save(out / "sod_shock_tube_fvm.gif", hold_last=1.5, colors=255)
