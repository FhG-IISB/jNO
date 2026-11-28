# --8<-- [start:code]
"""Recover a hidden diffusivity field k(x) from one measured response:  -div(k grad u) = f,  u = 0 on the boundary."""

import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

import jno

run = jno.setup(__file__)

d = jno.shape.rect(0, 0, 1, 1, size=0.025).domain()
x, y, _ = d.variable("interior", split=True)
xb, yb, _ = d.variable("boundary", split=True)
u = d.unknown()
v = u.test()
grad = lambda w: jno.np.jacobian(w, [x, y])
f = 30 * (x * (1 - x) + y * (1 - y))  # a strong source, so u is sensitive to k


def forward(k):
    return jno.fem([k * jno.np.inner(grad(u), grad(v)) - f * v, u(xb, yb) - 0.0], quad_degree=3).solve()


k_true = lambda x, y: 1 + 0.8 * jnp.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / (2 * 0.12**2))
u_obs = jnp.asarray(forward(jno.np.parameter(v).initialize(k_true).freeze()))  # the data

k = jno.np.parameter(v, name="k").initialize(jax.nn.initializers.constant(1.0)).optimizer(optax.adam(2e-2))
crux = jno.core([(forward(k) - u_obs).mse, 1e-3 * k.regularize("h1seminorm").mean])
path = [np.ravel(crux.eval([k]))]
for _ in range(100):
    crux.solve(5, log=False)
    path.append(np.ravel(crux.eval([k])))

nodes = np.asarray(d.built_mesh.points)[:, :2]
true, rec = np.asarray(k_true(*nodes.T)), path[-1]
rel = float(np.linalg.norm(rec - true) / np.linalg.norm(true))
print(f"{len(nodes)} nodes:  k(x) rel_L2 = {rel:.3e},  peak recovered / true = {rec.max():.3f} / {true.max():.3f}")
assert rel < 0.1
# --8<-- [end:code]

if out := os.environ.get("JNO_FIGURE_DATA"):
    cells = np.asarray(d.built_mesh.cells_dict["triangle"])
    np.savez_compressed(Path(out) / "inverse_diffusivity_field.npz", points=nodes, triangles=cells, true=true, path=path)
