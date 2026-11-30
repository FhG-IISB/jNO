"""Figure of the Bayesian inverse tutorial: the posterior of the reaction coefficient k. Left, the noisy sensors
and the surrogate fitted to them; middle, the four NUTS chains with the 90 % credible band and the true k; right,
the posterior density that the chains sample (samples drawn as a histogram, same vertical axis as the chains).

    python bayesian_inverse_coefficient.py DATA.npz OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
x, u_obs, u_hat, chain, k_true, ci = (data[n] for n in ("x", "u_obs", "u_hat", "chain", "k_true", "ci"))
k_true = float(k_true)
n_chains, n_keep = chain.shape

fig, (a, b, c) = plt.subplots(1, 3, figsize=(fs.SIZE["full"][0], 2.3), width_ratios=[1.15, 1.6, 0.6])
a.plot(x, np.sin(np.pi * x), **fs.REFERENCE, label=r"truth $\sin\pi x$")
a.plot(x, u_obs, ls="", marker=".", ms=2.5, color=fs.SKY, alpha=0.8, label="noisy sensors")
a.plot(x, u_hat, color=fs.ORANGE, lw=1.3, label="surrogate")
a.set_xlabel("$x$")
a.set_ylabel("$u$")
a.set_xlim(0, 1)
a.legend(loc="lower center", handlelength=1.4)

b.axhspan(*ci, color=fs.SKY, alpha=0.25, lw=0)
for i in range(n_chains):
    b.plot(np.arange(n_keep), chain[i], color=fs.CYCLE[i], lw=0.5, alpha=0.9)
b.axhline(k_true, **fs.REFERENCE)
b.set_xlabel("NUTS iteration")
b.set_ylabel("$k$")
b.set_xlim(0, n_keep)

flat = chain.ravel()
lim = (min(flat.min(), k_true) - 0.03, max(flat.max(), k_true) + 0.03)
c.hist(flat, bins=36, range=lim, orientation="horizontal", color=fs.SKY, alpha=0.9, density=True)
c.axhspan(*ci, color=fs.SKY, alpha=0.25, lw=0)
c.axhline(k_true, **fs.REFERENCE)
c.set_xticks([])
c.set_xlabel("density")
b.set_ylim(*lim)
c.set_ylim(*lim)
c.set_yticklabels([])
fs.label(b, f"$k$ = {flat.mean():.2f} ± {flat.std():.2f},  truth {k_true:g} (dashed)")
fs.save(fig, out / "bayesian_inverse_coefficient.png")

fig, ax = fs.card_axes()  # the chains' posterior: density of k, truth dashed
ax.axvspan(*ci, color=fs.SKY, alpha=0.25, lw=0, zorder=1)
ax.hist(flat, bins=40, range=lim, color=fs.SKY, zorder=2)
ax.axvline(k_true, color=fs.INK, lw=1.4, ls=(0, (4, 2)), zorder=3)
ax.set_xlim(*lim)
fs.save_card(fig, out / "bayesian_inverse_coefficient_card.png")
