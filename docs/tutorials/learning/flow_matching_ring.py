import os
from pathlib import Path

# --8<-- [start:code]
"""Conditional flow matching: train a velocity, march it as an ODE

The target is a ring of eight Gaussian modes. It is chosen because it fails *loudly* in two
independent ways: a collapsed velocity puts the sample radius somewhere other than 2, and a
mode-dropping one leaves visible gaps around the circle.

Lipman et al., "Flow Matching for Generative Modeling", ICLR 2023 (§3, the conditional objective).
"""

import foundax
import jax
import numpy as np
import optax

import jno

run = jno.setup(__file__)
KEY, D, N, EPOCHS, POINTS = jax.random.PRNGKey(0), 2, 4096, 4000, 512  # POINTS: the point axis, not the sample axis

# Eight modes on a circle of radius 2.
rng = np.random.default_rng(0)
angle = 2 * np.pi * rng.integers(0, 8, N) / 8
data = (np.stack([np.cos(angle), np.sin(angle)], -1) * 2.0 + 0.15 * rng.normal(size=(N, D))).astype(np.float32)

domain = jno.domain.from_array({"data": data})
d0, d1, _ = domain.variable("data")
x1 = jno.np.concatenate([d0, d1])  # the data sample

# The probability path as the formula it is. `like=` takes the draw's shape from the expression, so the prior
# tracks solve(points=...); a shape written down by hand would go stale and fail by broadcasting.
x0 = jno.noise.gaussian(std=1.0, like=x1)  # prior draw
t = jno.noise.uniform(low=0.0, high=1.0, like=d0)  # path time, one per point
x_t = (1 - t) * x0 + t * x1  # the linear (optimal-transport) path
target = x1 - x0  # its velocity, constant along the path

v = jno.nn(foundax.mlp(D + 1, output_dim=D, hidden_dims=128, num_layers=3, activation=jax.nn.swish, key=KEY))
v.optimizer(optax.adam(3e-3))

crux = jno.core([(v(x_t, t) - target).mse])  # the whole objective
stats = crux.solve(epochs=EPOCHS, points=POINTS)
final_loss = float(stats.training_logs[-1]["total_loss"][-1])
print(f"final CFM loss: {final_loss:.4f}   (an O(1) plateau is correct: the objective is irreducible)")

# Sample: march the trained velocity from Gaussian draws, state first and time second, 100 Heun steps.
z = jax.random.normal(jax.random.PRNGKey(1), (2000, D))
path = np.asarray(v.flow(z, time=(0.0, 1.0, 101), save=True))  # (101, 2000, D)
samples = path[-1]

radius = np.linalg.norm(samples, axis=-1)
mode = (np.arctan2(samples[:, 1], samples[:, 0]) % (2 * np.pi)) / (2 * np.pi / 8)
occupancy = np.histogram(mode, bins=8, range=(0, 8))[0]
print(f"generated radius: {radius.mean():.3f} ± {radius.std():.3f}   (data: 2.0)")
print(f"mode occupancy:   {occupancy}   (min {occupancy.min()})")
# --8<-- [end:code]

# ---- data for the figures (tools/tutorial_figures/flow_matching_ring.py), only when asked ----
if out := os.environ.get("JNO_FIGURE_DATA"):
    np.savez_compressed(Path(out) / "flow_matching_ring.npz", path=path.astype(np.float32), data=data[:2000])
