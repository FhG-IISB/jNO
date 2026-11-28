import os
from pathlib import Path

# --8<-- [start:code]
"""2-D Poisson equation, -Δu = f on the unit square with u = 0 on the boundary, by finite volumes.

Manufactured solution u*(x, y) = sin(πx) sin(πy), so f = 2π² sin(πx) sin(πy). The constraint list is the
one ``jno.fdm`` reads; ``jno.fvm`` integrates each term over a control volume. Cell-centred: one value per
triangle. Vertex-centred: one value per node, on median-dual volumes.
"""

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np

import jno

run = jno.setup(__file__)


def solve(h, centering):
    d = jno.shape.rect(0, 0, 1, 1, size=h).domain()
    x, y, _ = d.variable("interior", split=True)
    xb, yb, _ = d.variable("boundary", split=True)
    u = d.unknown()
    ui = u.bind(x=x, y=y)
    f = 2 * np.pi**2 * jno.np.sin(np.pi * x) * jno.np.sin(np.pi * y)
    prob = jno.fvm([-(ui.xx + ui.yy) - f, u(xb, yb) - 0.0], centering=centering)
    sol, c = np.asarray(prob.solve()), prob.centroids  # prob.centroids: where the values live
    exact = np.sin(np.pi * c[:, 0]) * np.sin(np.pi * c[:, 1])
    return float(np.linalg.norm(sol - exact) / np.linalg.norm(exact)), d, sol


finest = {}
for centering in ("cell", "vertex"):
    errs = []
    for h in (0.1, 0.05, 0.025):
        err, d, sol = solve(h, centering)
        errs.append(err)
    finest[centering] = (d, sol)
    print(f"{centering}-centred: rel-L2 " + " -> ".join(f"{e:.2e}" for e in errs) + "  (h = 0.1, 0.05, 0.025)")
    assert errs[1] < 4e-3 and errs[0] / errs[1] > 3.5 and errs[1] / errs[2] > 3.5  # second order: h/2 gives 4x
# --8<-- [end:code]

# ---- data for the figures (tools/tutorial_figures/poisson_2d_fvm.py), only when asked ----
if out := os.environ.get("JNO_FIGURE_DATA"):
    d, sol = finest["cell"]
    np.savez_compressed(
        Path(out) / "poisson_2d_fvm.npz",
        points=np.asarray(d.mesh_connectivity["points"])[:, :2],
        triangles=np.asarray(d.mesh_connectivity["triangles"]),
        u=sol,
    )
