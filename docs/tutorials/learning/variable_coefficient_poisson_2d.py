import os
from pathlib import Path

import numpy as np

# --8<-- [start:code]
"""Variable-coefficient Poisson, -div(kappa grad u) = f on the unit square: a PINN with a hard boundary condition."""

import foundax
import jax
import optax

import jno

run = jno.setup(__file__)
π, sin, cos = jno.np.pi, jno.np.sin, jno.np.cos

# --8<-- [start:setup]
d = jno.shape.rect(0, 0, 1, 1, size=0.05).domain()
x, y, _ = d.variable("interior")

κ = 1 + x + y
u_exact = sin(π * x) * sin(π * y)
f = 2 * π**2 * κ * u_exact - π * cos(π * x) * sin(π * y) - π * sin(π * x) * cos(π * y)  # -div(κ grad u_exact)
# --8<-- [end:setup]

# --8<-- [start:residual]
net = jno.nn(foundax.mlp(in_features=2, hidden_dims=32, num_layers=3, key=jax.random.PRNGKey(13)))
net.optimizer(optax.adam(optax.exponential_decay(1e-3, 1000, 0.5, end_value=1e-5)))

u = (net(x, y) * x * (1 - x) * y * (1 - y)).scalar.bind(x=x, y=y)  # hard u = 0 on the boundary
pde = -jno.np.vector(κ * u.x, κ * u.y).div(x, y) - f  # -div(κ grad u) = f
# --8<-- [end:residual]

# --8<-- [start:solve]
crux = jno.core([pde.mse])
crux.solve(5_000)

u_h, u_ref = crux.eval([u, u_exact])
rel_l2 = float(jax.numpy.linalg.norm(u_h - u_ref) / jax.numpy.linalg.norm(u_ref))  # reference: sin(πx) sin(πy)
print(f"Relative L2 error: {rel_l2:.4e}")
assert rel_l2 < 1e-1, f"relative L2 error too large: {rel_l2:.3e}"
# --8<-- [end:solve]
# --8<-- [end:code]

# ---- data for the figures (tools/tutorial_figures/variable_coefficient_poisson_2d.py), only when asked ----
if out := os.environ.get("JNO_FIGURE_DATA"):  # the same training again, in chunks, for the animation
    fine = jno.shape.rect(0, 0, 1, 1, size=0.0125).domain()
    single = np.asarray(crux.eval([u], domain=fine)[0]).ravel()  # the single call, on the fine grid
    net = jno.nn(foundax.mlp(in_features=2, hidden_dims=32, num_layers=3, key=jax.random.PRNGKey(13)))
    net.optimizer(optax.adam(optax.exponential_decay(1e-3, 1000, 0.5, end_value=1e-5)))
    u = (net(x, y) * x * (1 - x) * y * (1 - y)).scalar.bind(x=x, y=y)
    crux = jno.core([(-jno.np.vector(κ * u.x, κ * u.y).div(x, y) - f).mse])
    epochs = np.unique(np.round(np.geomspace(1, 5000, 100)).astype(int))
    frames = [np.asarray(crux.eval([u], domain=fine)[0]).ravel()]  # the untrained network
    xs, ys = (np.asarray(crux.eval([c], domain=fine)[0]).ravel() for c in (x, y))
    for done, upto in zip([0, *epochs[:-1]], epochs):
        crux.solve(int(upto - done), log=False)
        frames.append(np.asarray(crux.eval([u], domain=fine)[0]).ravel())
    ref = np.asarray(crux.eval([u_exact], domain=fine)[0]).ravel()
    print(f"chunked run vs single call on the fine grid: max |difference| = {np.abs(frames[-1] - single).max():.2e}")
    np.savez_compressed(
        Path(out) / "variable_coefficient_poisson_2d.npz",
        x=xs,
        y=ys,
        u=np.array(frames, dtype=np.float32),
        exact=ref,
        epochs=np.array([0, *epochs]),
        rel_l2=rel_l2,
    )
