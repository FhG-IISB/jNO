import os
from pathlib import Path

# --8<-- [start:code]
"""A ringing cantilever: elastodynamics released from its fundamental mode, checked against modal analysis."""

import jax
import numpy as np

import jno

jax.config.update("jax_enable_x64", True)  # the soft bending mode is not resolvable in float32
run = jno.setup(__file__)
E, nu, rho, L, H = 1000.0, 0.3, 1.0, 8.0, 1.0
lam, mu = E * nu / (1 - nu**2), E / (2 * (1 + nu))  # plane-stress Lame parameters
omega_eb = (1.875 / L) ** 2 * np.sqrt(E * (H**3 / 12) / (rho * H))  # Euler-Bernoulli fundamental frequency

d = jno.shape.rect(0, 0, L, H, size=0.1).domain(time=(0.0, 4 * np.pi / omega_eb, 200))  # two periods
x, y, t = d.variable("interior", split=True)
xl, yl, _ = d.variable("left", split=True)  # clamped root
x0, y0, t0 = d.variable("initial", split=True)
u = d.unknown.vector(2, order=2)
v = u.test()

eps = lambda w: jno.np.symgrad(w, [x, y])
dot, ddot, tr = jno.np.inner, lambda a, b: jno.np.inner(a, b, n_contract=2), jno.np.trace
stiffness = lam * tr(eps(u)) * tr(eps(v)) + 2 * mu * ddot(eps(u), eps(v))  # sigma(u) : eps(v)

# rho u_tt = div sigma(u); the second time derivative is reduced to [u, u_t] and marched by the trapezoidal rule
fem = jno.fem(
    [
        rho * dot(u.bind(x=x, y=y, t=t).tt, v) + stiffness,
        u(xl, yl) - (0.0, 0.0),
        u(x0, y0) - (0.0, 0.0),
        u.bind(x=x0, y=y0, t=t0).t - (0.0, 0.0),
    ]
)

# modal analysis K phi = omega^2 M phi: the stiffness alone, the mass as a second form
K = jno.fem([stiffness, u(xl, yl) - (0.0, 0.0)])
mass = rho * dot(u.bind(x=x, y=y), v.bind(x=x, y=y))
M = jno.fem([mass])
w2, modes = K.eigs(mass=[mass], k=1)
omega1 = float(np.sqrt(np.asarray(w2).ravel()[0]))
phi1 = np.asarray(modes)[:, 0]
phi1 = phi1 / np.abs(phi1).max()  # unit maximum displacement

# release from phi1 at rest
N = fem.offsets[1]
traj = np.asarray(fem.solve(x0=np.concatenate([phi1, np.zeros(N)]), linear=jno.solve.lu()).eval())
disp, vel = traj[:, :N], traj[:, N:]
ts = np.linspace(fem.t0, fem.t1, len(traj))

pts = np.asarray(fem.points)
tip = int(np.argmax(pts[:, 0]))
tip_y = disp[:, 2 * tip + 1]  # node-major interleaved (u_x, u_y)
modal = tip_y[0] * np.cos(omega1 * ts)  # exact solution released from phi1: u(t) = phi1 cos(omega1 t)
rel = np.linalg.norm(tip_y - modal) / np.linalg.norm(modal)
energy = lambda A, w: 0.5 * np.einsum("ti,ti->t", w, np.asarray(A @ w.T).T)
total = energy(M.A, vel) + energy(K.A, disp)  # kinetic + strain energy
drift = float(np.abs(total / total[0] - 1).max())
clamp = float(np.abs(disp.reshape(len(ts), -1, 2)[:, pts[:, 0] < 1e-9]).max())
print(
    f"ringing cantilever: dofs={fem.dofs}  omega1={omega1:.4f}  Euler-Bernoulli={omega_eb:.4f}  ratio={omega1 / omega_eb:.3f}"
)
print(f"  tip vs phi1 cos(omega1 t): rel L2 = {rel:.4f}   energy drift = {drift:.4f}   clamped-root max |u| = {clamp:.2e}")
assert rel < 0.05 and drift < 0.02 and clamp < 1e-8  # the tip rings as the exact modal cosine, conserving energy
assert abs(omega1 - omega_eb) / omega_eb < 0.15  # beam theory (Timoshenko & Goodier)
# --8<-- [end:code]

if out := os.environ.get("JNO_FIGURE_DATA"):
    np.savez_compressed(
        Path(out) / "elastodynamics_cantilever_2d.npz",
        points=pts,
        cells=np.asarray(d.mesh.cells_dict["triangle"]),
        vertices=np.asarray(d.built_mesh.points)[:, :2],
        displacement=disp.reshape(len(ts), -1, 2),
        t=ts,
        omega=[omega1, omega_eb],
        geometry=[L, H],
    )
