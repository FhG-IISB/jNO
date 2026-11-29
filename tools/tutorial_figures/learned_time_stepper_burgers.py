"""Figures of the learned time-stepper tutorial: the solver and the FNO rollout as x-t diagrams with the error, a GIF of
both side by side in u(x), and the gallery card (one held-out state, the one with the median final rollout error).

    python learned_time_stepper_burgers.py DATA.npz OUT_DIR [--gif]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs

data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
truth, roll, err, ts = data["truth"], data["rollout"], data["err"], data["ts"]
L, NU, DT, T_TRAIN = (float(v) for v in data["params"])
j = int(np.argsort(err[:, -1])[len(err) // 2])  # the held-out state with the median final error
u, r = truth[j], roll[j]  # (steps, N)
x = np.linspace(0.0, L, u.shape[1], endpoint=False)
vm = float(np.ceil(10 * np.abs(u).max()) / 10)
emax = float(fs.nice(np.abs(r - u).max()))

fig, axes = plt.subplots(3, 1, figsize=(6.4, 4.5), sharex=True)
extent = (ts[0] - DT / 2, ts[-1] + DT / 2, 0.0, L)
panels = [
    (u.T, "solver", "RdBu_r", -vm, vm, "$u$"),
    (r.T, "FNO rollout", "RdBu_r", -vm, vm, "$u$"),
    (np.abs(r - u).T, "absolute error", "magma_r", 0.0, emax, "$|u_\\mathrm{FNO} - u|$"),
]
for ax, (z, name, cmap, lo, hi, title) in zip(axes, panels):
    ticks, lo, hi = fs.colorbar_ticks(lo, hi)
    im = ax.imshow(z, extent=extent, origin="lower", aspect="auto", cmap=cmap, vmin=lo, vmax=hi, rasterized=True)
    ax.axvline(T_TRAIN, color=fs.INK, lw=0.7, ls=(0, (4, 2)))
    ax.grid(False)
    ax.set_ylabel("$x$")
    ax.set_yticks([0, np.pi, 2 * np.pi], ["0", "$\\pi$", "$2\\pi$"])
    fs.label(ax, name)
    fs.colorbar(ax, im, ticks, title=title)
axes[-1].set_xlabel("time $t$   (dashed: end of the training window)")
fs.save(fig, out / "learned_time_stepper_burgers.png", dpi=150)

# Gallery card: the rollout field, edge to edge.
card, cax = fs.card_axes()
cax.imshow(r.T, extent=extent, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-vm, vmax=vm)
fs.save_card(card, out / "learned_time_stepper_burgers_card.png")

if make_gif:
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.set_xlim(0, L)
    ax.set_ylim(-vm * 1.05, vm * 1.05)
    ax.set_xticks([0, np.pi, 2 * np.pi], ["0", "$\\pi$", "$2\\pi$"])
    ax.set_xlabel("$x$")
    ax.set_ylabel("$u$")
    (l_true,) = ax.plot(x, u[0], **{**fs.REFERENCE, "lw": 1.2}, label="solver")
    (l_roll,) = ax.plot(x, r[0], color=fs.ORANGE, lw=1.4, label="FNO rollout")
    fs.legend(ax)
    tag = ax.text(1.0, 1.02, "", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=fs.INK)
    gif = fs.Gif(fps=20, dpi=110)
    for k in range(0, len(ts), 2):
        l_true.set_ydata(u[k])
        l_roll.set_ydata(r[k])
        tag.set_text(f"$t$ = {ts[k]:.2f}" + ("   beyond the training window" if ts[k] > T_TRAIN else ""))
        gif.add(fig)
    gif.save(out / "learned_time_stepper_burgers.gif", hold_last=1.5, colors=255)
