# --8<-- [start:code]
"""Three coefficients recovered from a synthetic field: a sin(pi x) + b cos(pi x) + c x (1 - x)."""

import os
from pathlib import Path

import jax
import numpy as np
import optax

import jno

run = jno.setup(__file__)
π = jno.np.pi
truth = np.array([3.14, -2.71, 42.0])

d = jno.Path(0.0, 0.0).line_to(1.0, 0.0).curve(size=0.01).domain()
x, _ = d.variable("interior")
field = lambda a, b, c: a * jno.np.sin(π * x) + b * jno.np.cos(π * x) + c * x * (1 - x)

k1, k2, k3 = jax.random.split(jax.random.PRNGKey(0), 3)
a = jno.np.parameter((1,), key=k1, name="a").optimizer(optax.adam(1e-2))
b = jno.np.parameter((1,), key=k2, name="b").optimizer(optax.adam(1e-2))
c = jno.np.parameter((1,), key=k3, name="c").optimizer(optax.adam(1e-2))

crux = jno.core([(field(a, b, c) - field(*truth)).mse])
steps = np.diff(np.unique(np.geomspace(1, 30_000, 100).astype(int)), prepend=0)  # 30 000 iterations in chunks
path = [np.ravel(crux.eval([a, b, c]))]
for n in steps:
    crux.solve(int(n), log=False)
    path.append(np.ravel(crux.eval([a, b, c])))

rec = path[-1]
print(f"Recovered: a={rec[0]:.3f}  b={rec[1]:.3f}  c={rec[2]:.3f}    (truth: {truth[0]}, {truth[1]}, {truth[2]})")
assert np.all(np.abs(rec - truth) / np.abs(truth) < 1e-1)
# --8<-- [end:code]

if out := os.environ.get("JNO_FIGURE_DATA"):
    np.savez_compressed(Path(out) / "inverse_parameter.npz", iterations=np.cumsum([0, *steps]), path=path, truth=truth)
