import os
from pathlib import Path

# --8<-- [start:code]
"""Linear-elastic cantilever under an end load: P2 vector elasticity, checked against beam theory."""

import jax
import jax.numpy as jnp
import numpy as np

import jno

jax.config.update("jax_enable_x64", True)  # the fine P2 stiffness matrix is too ill-conditioned for float32
run = jno.setup(__file__)
E, nu, L, H, q = 1000.0, 0.3, 10.0, 1.0, 0.1  # q: downward shear traction on the tip
lam, mu = E * nu / (1 - nu**2), E / (2 * (1 + nu))  # plane-stress Lame parameters

d = jno.shape.rect(0, 0, L, H, size=0.05).domain()
x, y, _ = d.variable("interior", split=True)
xl, yl, _ = d.variable("left", split=True)  # clamped root
xr, yr, _ = d.variable("right", split=True)  # loaded tip
u = d.unknown.vector(2, order=2)  # P2: constant-strain TRI3 is too stiff in bending
v = u.test()

eps = lambda w: jno.np.symgrad(w, [x, y])
ddot, tr = lambda a, b: jno.np.inner(a, b, n_contract=2), jno.np.trace

fem = jno.fem(
    [
        lam * tr(eps(u)) * tr(eps(v)) + 2 * mu * ddot(eps(u), eps(v)),  # sigma(u) : eps(v)
        u(xl, yl) - (0.0, 0.0),
        jno.np.inner(jnp.array([0.0, q]), v.bind(x=xr, y=yr)),  # traction (0, -q)
    ]
)
sol = np.asarray(fem.solve(linear=jno.solve.lu())).reshape(-1, 2)

tip = np.asarray(fem.points)[:, 0] > L - 1e-6
delta = float(-sol[tip, 1].mean())
euler_bernoulli = q * H * L**3 / (3 * E * H**3 / 12)  # P L^3 / (3 E I)
print(
    f"cantilever: dofs={fem.dofs}  tip={delta:.4f}  Euler-Bernoulli={euler_bernoulli:.4f}  ratio={delta / euler_bernoulli:.3f}"
)
assert fem.is_linear and abs(delta - euler_bernoulli) / euler_bernoulli < 0.05  # Timoshenko & Goodier: ~1 %
# --8<-- [end:code]

if out := os.environ.get("JNO_FIGURE_DATA"):
    np.savez_compressed(
        Path(out) / "linear_elasticity_cantilever.npz",
        points=np.asarray(fem.points),
        cells=np.asarray(d.mesh.cells_dict["triangle"]),
        vertices=np.asarray(d.built_mesh.points)[:, :2],
        displacement=sol,
        material=[E, nu],
        geometry=[L, H],
    )
