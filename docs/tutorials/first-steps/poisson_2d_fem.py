import os
from pathlib import Path

# --8<-- [start:code]
"""2-D Poisson equation, -Δu = f on the unit square with u = 0 on the boundary, by finite elements.

Manufactured solution u*(x, y) = x(1-x) y(1-y), so f = 2[x(1-x) + y(1-y)].
"""

import jax

jax.config.update("jax_enable_x64", True)  # CG's tolerance of 1e-8 is out of reach in float32

import jax.numpy as jnp
import numpy as np

import jno

run = jno.setup(__file__)
d = jno.shape.rect(0, 0, 1, 1, size=0.03).domain()
x, y, _ = d.variable("interior", split=True)
xb, yb, _ = d.variable("boundary", split=True)

u = d.unknown()
v = u.test()
grad = lambda w: jno.np.jacobian(w, [x, y])
f = 2 * (x * (1 - x) + y * (1 - y))

fem = jno.fem([jno.np.inner(grad(u), grad(v)) - f * v, u(xb, yb) - 0.0], quad_degree=3)  # weak form, u = 0 on the boundary
u_h = jnp.asarray(fem.solve(linear=jno.solve.cg(), precond=jno.precond.jacobi()))  # SPD: conjugate gradients

p = np.asarray(fem.points)  # where the DOFs live
exact = p[:, 0] * (1 - p[:, 0]) * p[:, 1] * (1 - p[:, 1])
rel_l2 = float(jnp.linalg.norm(u_h - exact) / jnp.linalg.norm(exact))
print(f"Poisson via jno.fem: dofs={fem.dofs}  rel_L2={rel_l2:.3e}")
assert fem.is_linear and rel_l2 < 5e-2
# --8<-- [end:code]

# ---- data for the figures (tools/tutorial_figures/poisson_2d_fem.py), only when asked ----
if out := os.environ.get("JNO_FIGURE_DATA"):
    tri = np.asarray(d.mesh_connectivity["triangles"])
    np.savez_compressed(Path(out) / "poisson_2d_fem.npz", points=p[:, :2], triangles=tri, u=np.asarray(u_h))
