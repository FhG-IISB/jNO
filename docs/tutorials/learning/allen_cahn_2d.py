import os
from pathlib import Path

import numpy as np

# --8<-- [start:code]
"""2-D Allen-Cahn equation, u_t = ε² Δu + u - u³ + f, checked against a manufactured solution."""

import foundax
import jax
import optax

import jno

run = jno.setup(__file__)
π, sin, exp = jno.np.pi, jno.np.sin, jno.np.exp
ε, T = 0.1, 1.0

# --8<-- [start:setup]
d = jno.shape.rect(0, 0, 1, 1, size=0.05).domain(time=(0, T, 4))
x, y, t = d.variable("interior")
x0, y0, t0 = d.variable("initial")

S = sin(π * x) * sin(π * y)
u_exact = exp(-t) * S
f = exp(-t) * S * (2 * ε**2 * π**2 - 2) + exp(-3 * t) * S**3  # makes u_exact a solution
# --8<-- [end:setup]

# --8<-- [start:net]
net = jno.nn(
    foundax.deeponet(
        n_sensors=1, coord_dim=2, n_outputs=1, n_layers=3, basis_functions=64, hidden_dim=40, key=jax.random.PRNGKey(42)
    )
)
net.optimizer(optax.adam(1)).scale(jno.fn.adaptive.dlrs(lr0=1e-3, window=10))  # loss-adaptive learning rate
# --8<-- [end:net]

# --8<-- [start:residual]
u = (net(t, jno.np.concat([x, y])) * x * (1 - x) * y * (1 - y)).scalar.bind(x=x, y=y, t=t)  # hard u = 0 on the sides
pde = u.t - ε**2 * (u.xx + u.yy) - u + u**3 - f
u_0 = net(t0, jno.np.concat([x0, y0])) * x0 * (1 - x0) * y0 * (1 - y0)  # the same field at t = 0
ini = u_0 - sin(π * x0) * sin(π * y0)
# --8<-- [end:residual]

# --8<-- [start:solve]
crux = jno.core([pde.mse, ini.mse])
crux.solve(5000)

u_h, u_ref = crux.eval([u, u_exact])
rel_l2 = float(jax.numpy.linalg.norm(u_h - u_ref) / jax.numpy.linalg.norm(u_ref))  # reference: e^-t sin(πx) sin(πy)
print(f"Relative L2 error: {rel_l2:.4e}")
assert rel_l2 < 1e-1, f"relative L2 error too large: {rel_l2:.3e}"
# --8<-- [end:solve]
# --8<-- [end:code]

# ---- data for the figures (tools/tutorial_figures/allen_cahn_2d.py), only when asked ----
if out := os.environ.get("JNO_FIGURE_DATA"):  # the trained network on a fine space-time grid
    n_t = 100
    fine = jno.shape.rect(0, 0, 1, 1, size=0.0125).domain(time=(0, T, n_t))
    xs, ys, us = (np.asarray(v) for v in crux.eval([x, y, u], domain=fine, min_consecutive=n_t))
    np.savez_compressed(
        Path(out) / "allen_cahn_2d.npz",
        x=xs[0, 0, :, 0],
        y=ys[0, 0, :, 0],
        t=np.linspace(0, T, n_t),
        u=us[0, :, :, 0].astype(np.float32),
        rel_l2=rel_l2,
    )
