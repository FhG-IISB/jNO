"""Figure of the gradient-conflict tutorial: what u.grad(net) tells about a PINN. Left, the cosine similarity of the
left and right half's sensitivities during training; middle, the eigenvalues of the neural tangent kernel
K = J J^T after training; right, the trained network on the exact solution.

    python gradient_conflict.py DATA.npz OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
STEM = "gradient_conflict"
x, u, exact = data["x"], data["u"], data["u_exact"]
order = np.argsort(x)
eigs = data["eigs"]
eigs = eigs[eigs > 0]

fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.4, 2.3))
a.plot(data["cos_epochs"][: data["cos_track"].size], data["cos_track"], color=fs.SKY, lw=1.4)
a.axhline(0, **fs.REFERENCE)
a.set_ylim(-1, 1)
a.set_xlim(0, float(data["cos_epochs"].max()))
a.set_xlabel("epoch")
fs.label(a, "cosine similarity")

b.semilogy(np.arange(1, eigs.size + 1), eigs, color=fs.VERMILLION, lw=1.4)
b.set_xlabel("index $i$")
fs.label(b, r"NTK eigenvalue $\lambda_i$")

c.plot(x[order], exact[order], **fs.REFERENCE, label="exact")
c.plot(x[order], u[order], color=fs.ORANGE, lw=1.6, label="network")
c.set_xlim(0, 1)
c.set_xlabel("$x$")
c.set_ylabel("$u$")
fs.legend(c)
fs.save(fig, out / f"{STEM}.png")

cfig, cax = fs.card_axes()
cax.semilogy(np.arange(1, eigs.size + 1), eigs, color=fs.VERMILLION, lw=2.8)
cax.set_xlim(0.5, eigs.size + 0.5)
cax.set_ylim(eigs[-1] / 3, eigs[0] * 3)
fs.save_card(cfig, out / f"{STEM}_card.png")
