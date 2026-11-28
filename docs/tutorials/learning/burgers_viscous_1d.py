import os
from pathlib import Path

import numpy as np

# --8<-- [start:code]
"""1-D viscous Burgers equation, u_t + u u_x = ν u_xx + f, checked against a manufactured solution."""

import foundax
import jax
import optax

import jno

run = jno.setup(__file__)
π, sin, exp = jno.np.pi, jno.np.sin, jno.np.exp
ν, T = 0.05, 1.0

# --8<-- [start:setup]
d = jno.Path(0.0, 0.0).line_to(1.0, 0.0).curve(size=0.02).domain(time=(0, T, 4))
rad = jno.sampler.rad(resample_every=200, resample_fraction=0.2, start_epoch=500, k=10)  # points follow the residual
x, t = d.variable("interior", resampling_strategy=rad)
x0, t0 = d.variable("initial")

u_exact = exp(-t) * sin(π * x)
f = exp(-t) * (ν * π**2 - 1) * sin(π * x) + (π / 2) * exp(-2 * t) * sin(2 * π * x)  # makes u_exact a solution
# --8<-- [end:setup]

# --8<-- [start:net]
net = jno.nn(
    foundax.deeponet(
        n_sensors=1, coord_dim=1, n_outputs=1, n_layers=4, basis_functions=64, hidden_dim=48, key=jax.random.PRNGKey(3)
    )
)
net.optimizer(optax.adam(optax.warmup_cosine_decay_schedule(0.0, 1e-3, 10, 5000, 1e-5)))
# --8<-- [end:net]

# --8<-- [start:residual]
u = (net(t, x) * x * (1 - x)).scalar.bind(x=x, t=t)  # hard u(0, t) = u(1, t) = 0
pde = u.t + u * u.x - ν * u.xx - f
u_0 = net(t0, x0) * x0 * (1 - x0)  # the same field at t = 0
ini = u_0 - sin(π * x0)
# --8<-- [end:residual]

# --8<-- [start:solve]
crux = jno.core([pde.mse, ini.mse])
crux.solve(5000)

u_h, u_ref = crux.eval([u, u_exact])
rel_l2 = float(jax.numpy.linalg.norm(u_h - u_ref) / jax.numpy.linalg.norm(u_ref))  # reference: e^-t sin(πx)
print(f"Relative L2 error: {rel_l2:.4e}")
assert rel_l2 < 1e-1, f"relative L2 error too large: {rel_l2:.3e}"
# --8<-- [end:solve]
# --8<-- [end:code]

# ---- data for the figures (tools/tutorial_figures/burgers_viscous_1d.py), only when asked ----
if out := os.environ.get("JNO_FIGURE_DATA"):  # the trained network on a fine space-time grid
    fine = jno.Path(0.0, 0.0).line_to(1.0, 0.0).curve(size=0.005).domain(time=(0, T, 81))
    xs, ts, uh, ue = (np.asarray(v).reshape(81, -1) for v in crux.eval([x, t, u, u_exact], domain=fine, min_consecutive=81))
    np.savez_compressed(
        Path(out) / "burgers_viscous_1d.npz",
        x=xs[0],
        t=ts[:, 0],
        u=uh.astype(np.float32),
        exact=ue.astype(np.float32),
        points=np.asarray(crux.eval([x])[0]).ravel(),  # the collocation points RAD left after the last resampling
    )
