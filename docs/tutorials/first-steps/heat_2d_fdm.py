import os
from pathlib import Path

# --8<-- [start:code]
"""Transient heat equation, u_t = ν Δu on the unit square with u = 0 on the boundary, by finite differences.

Initial condition u0 = sin(πx) sin(πy), so u(x, y, t) = exp(-2νπ² t) sin(πx) sin(πy). A problem is
transient when its term list carries an initial condition ``u(xi, yi) - u0``; ``jno.fdm`` then marches the
semi-discrete system (method of lines) over the domain's time window and returns the trajectory.
"""

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np

import jno

run = jno.setup(__file__)
nu, T, steps = 0.05, 0.5, 200
d = jno.shape.rect(0, 0, 1, 1, size=0.02).domain(time=(0.0, T, steps))
x, y, t = d.variable("interior", split=True)
xb, yb, _ = d.variable("boundary", split=True)
xi, yi, _ = d.variable("initial", split=True)  # the t = 0 slice

u = d.unknown()
ui = u.bind(x=x, y=y, t=t)
u0 = jno.np.sin(np.pi * xi) * jno.np.sin(np.pi * yi)

traj = np.asarray(jno.fdm([ui.t - nu * (ui.xx + ui.yy), u(xb, yb) - 0.0, u(xi, yi) - u0]).solve())  # (steps, nodes)

p = np.asarray(d.mesh_connectivity["points"])[:, :2]
exact = np.exp(-2 * nu * np.pi**2 * T) * np.sin(np.pi * p[:, 0]) * np.sin(np.pi * p[:, 1])
rel_l2 = float(np.linalg.norm(traj[-1] - exact) / np.linalg.norm(exact))
print(f"Transient heat via jno.fdm: steps={steps}  rel_L2(t={T})={rel_l2:.3e}")
assert rel_l2 < 2e-2, f"relative L2 error too large: {rel_l2:.3e}"
# --8<-- [end:code]

# ---- data for the figures (tools/tutorial_figures/heat_2d_fdm.py), only when asked ----
if out := os.environ.get("JNO_FIGURE_DATA"):
    frames = np.unique(np.r_[0:steps:2, steps - 1])  # from the initial state to t = T, every second step
    np.savez_compressed(
        Path(out) / "heat_2d_fdm.npz",
        points=p,
        triangles=np.asarray(d.mesh_connectivity["triangles"]),
        u=traj[frames].astype(np.float32),
        t=np.linspace(0.0, T, steps)[frames],
    )
