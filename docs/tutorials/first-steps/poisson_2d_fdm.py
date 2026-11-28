import os
from pathlib import Path

# --8<-- [start:code]
"""2-D Poisson equation, -Δu = f on the unit square with u = 0 on the boundary, by finite differences.

Manufactured solution u*(x, y) = sin(πx) sin(πy), so f = 2π² sin(πx) sin(πy). The strong form is
collocated at the mesh nodes: ``ui.xx`` is the finite-difference second derivative.
"""

import jax

jax.config.update("jax_enable_x64", True)  # the strong-form solve accumulates in float64

import numpy as np

import jno

run = jno.setup(__file__)
d = jno.shape.rect(0, 0, 1, 1, size=0.02).domain()
x, y, _ = d.variable("interior", split=True)
xb, yb, _ = d.variable("boundary", split=True)

u = d.unknown()
ui = u.bind(x=x, y=y)
f = 2 * np.pi**2 * jno.np.sin(np.pi * x) * jno.np.sin(np.pi * y)

sol = np.asarray(jno.fdm([-ui.xx - ui.yy - f, u(xb, yb) - 0.0]).solve()).ravel()  # -Δu = f, u = 0 on the boundary

p = np.asarray(d.mesh_connectivity["points"])[:, :2]  # the nodes the DOFs live on
exact = np.sin(np.pi * p[:, 0]) * np.sin(np.pi * p[:, 1])
rel_l2 = float(np.linalg.norm(sol - exact) / np.linalg.norm(exact))
print(f"Poisson via jno.fdm: nodes={p.shape[0]}  rel_L2={rel_l2:.3e}")
assert rel_l2 < 3e-2, f"relative L2 error too large: {rel_l2:.3e}"
# --8<-- [end:code]

# ---- data for the figures (tools/tutorial_figures/poisson_2d_fdm.py), only when asked ----
if out := os.environ.get("JNO_FIGURE_DATA"):
    tri = np.asarray(d.mesh_connectivity["triangles"])
    np.savez_compressed(Path(out) / "poisson_2d_fdm.npz", points=p, triangles=tri, u=sol)
