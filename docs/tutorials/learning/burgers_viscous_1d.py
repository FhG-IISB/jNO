import os
from pathlib import Path

# --8<-- [start:code]
"""1-D viscous Burgers equation u_t + u u_x = ν u_xx with ν = 0.01/π: a smooth start that steepens into a shock."""

import foundax
import jax
import numpy as np
import optax

import jno

run = jno.setup(__file__)
π, sin = jno.np.pi, jno.np.sin
ν, T = 0.01 / np.pi, 1.0

# --8<-- [start:setup]
d = jno.Path(-1.0, 0.0).line_to(1.0, 0.0).curve(size=0.01).domain(time=(0, T, 41))
rad = jno.sampler.rad(resample_every=200, resample_fraction=0.2, start_epoch=500, k=10)  # points follow the residual
x, t = d.variable("interior", resampling_strategy=rad)
x0, t0 = d.variable("initial")
# --8<-- [end:setup]

# --8<-- [start:net]
net = jno.nn(
    foundax.deeponet(
        n_sensors=1, coord_dim=1, n_outputs=1, n_layers=4, basis_functions=64, hidden_dim=48, key=jax.random.PRNGKey(3)
    )
)
net.optimizer(optax.adam(optax.warmup_cosine_decay_schedule(0.0, 2e-3, 10, 10_000, 1e-5)))
# --8<-- [end:net]

# --8<-- [start:residual]
u = (net(t, x) * (1 - x**2)).scalar.bind(x=x, t=t)  # hard u(-1, t) = u(1, t) = 0
pde = u.t + u * u.x - ν * u.xx
u_0 = net(t0, x0) * (1 - x0**2)  # the same field at t = 0
ini = u_0 + sin(π * x0)  # u(x, 0) = -sin(πx)
# --8<-- [end:residual]

# --8<-- [start:solve]
crux = jno.core([pde.mse, ini.mse])
crux.solve(10_000, min_consecutive=None)  # every step sees the whole space-time cloud
# --8<-- [end:solve]


# --8<-- [start:reference]
def cole_hopf(x, t, nu, n=100):
    """The exact solution: the Cole-Hopf transform turns Burgers into the heat equation, whose kernel is integrated
    by Gauss-Hermite quadrature."""
    z, w = np.polynomial.hermite.hermgauss(n)
    y = x[..., None] - 2 * np.sqrt(nu * t[..., None]) * z
    log_kernel = -np.cos(np.pi * y) / (2 * np.pi * nu)
    e = np.exp(log_kernel - log_kernel.max(-1, keepdims=True)) * w
    return -(np.sin(np.pi * y) * e).sum(-1) / e.sum(-1)


N_T = 81
fine = jno.Path(-1.0, 0.0).line_to(1.0, 0.0).curve(size=0.01).domain(time=(0, T, N_T))
xs, ts, u_h = (np.asarray(v).reshape(N_T, -1) for v in crux.eval([x, t, u], domain=fine, min_consecutive=N_T))
ts = np.broadcast_to(ts[:, :1], xs.shape)
u_ref = cole_hopf(xs, np.maximum(ts, 1e-9), ν)
late, shock = ts > 0.3, np.abs(xs) < 0.1  # after the front has formed; within 0.1 of it
rel = lambda m: float(np.linalg.norm((u_h - u_ref)[m]) / np.linalg.norm(u_ref[m]))
rel_l2, rel_shock, rel_away = rel(ts >= 0), rel(late & shock), rel(late & ~shock)
print(f"Relative L2 error: {rel_l2:.4e} everywhere, {rel_shock:.4e} within 0.1 of the shock, {rel_away:.4e} away from it")
assert rel_away < 0.15, (
    f"error away from the shock too large: {rel_away:.3e}"
)  # reference: Cole-Hopf, above; the shock itself is not expected to pass
# --8<-- [end:reference]
# --8<-- [end:code]

# ---- data for the figures (tools/tutorial_figures/burgers_viscous_1d.py), only when asked ----
if out := os.environ.get("JNO_FIGURE_DATA"):
    np.savez_compressed(
        Path(out) / "burgers_viscous_1d.npz",
        x=xs[0],
        t=ts[:, 0],
        u=u_h.astype(np.float32),
        exact=u_ref.astype(np.float32),
        points=np.asarray(crux.eval([x])[0]).ravel(),  # the collocation points RAD left after the last resampling
        rel_l2=rel_l2,
    )
