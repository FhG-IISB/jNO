# --8<-- [start:code]
"""Vibrating membrane: the 2-D wave equation, second order in time.

A square drum head clamped on all four edges, plucked into the fundamental mode and released:

    u_tt = c^2 Delta u ,   u = 0 on the boundary ,   u(t=0) = sin(pi x) sin(pi y) ,   u_t(t=0) = 0 .

The exact solution is the standing wave sin(pi x) sin(pi y) cos(omega t), omega = c pi sqrt(2). The second
time derivative ``u.tt`` is reduced to the first-order system [u, u_t] and marched with the
energy-conserving trapezoidal rule (backward Euler would damp the wave); it needs two initial conditions.
"""

import jax
import numpy as np

import jno

jax.config.update("jax_enable_x64", True)  # u_tt: float32 gets soft-mode frequencies wrong
run = jno.setup(__file__)
C = 1.0  # wave speed
OMEGA = C * np.pi * np.sqrt(2.0)  # fundamental modal frequency
PERIOD = 2 * np.pi / OMEGA

d = jno.shape.rect(0, 0, 1, 1, size=0.02).domain(time=(0.0, PERIOD, 120))  # one period, 120 steps
x, y, t = d.variable("interior", split=True)
b = d.variable("boundary", split=True)
ci = d.variable("initial", split=True)
u, v = d.fem_symbols()  # the pair that carries u_tt
ub, vb = u.bind(x=x, y=y, t=t), v.bind(x=x, y=y, t=t)
grad = lambda w: jno.np.jacobian(w, [x, y])

fem = jno.fem(
    [
        ub.tt * vb + C**2 * jno.np.inner(grad(u), grad(v)),  # int u_tt phi + c^2 grad u . grad phi = 0
        u(*b) - 0.0,
        u(*ci) - jno.np.sin(np.pi * ci[0]) * jno.np.sin(np.pi * ci[1]),  # plucked
        u.bind(x=ci[0], y=ci[1], t=ci[2]).t - 0.0,  # released from rest
    ]
)
assert fem.is_transient and fem.is_linear

N = fem.offsets[1]  # the state is [u; u_t]: displacement first
sol = fem.solve()
state = np.asarray(jno.core([sol.mse]).eval([sol]))  # (steps + 1, 2N)
U, V = state[:, :N], state[:, N:]
ts = np.linspace(fem.t0, fem.t1, len(U))

# against the analytic standing wave at the node nearest the centre, and the discrete energy
pts = np.asarray(fem.points)
c = int(np.argmin(np.sum((pts - 0.5) ** 2, axis=1)))
exact = np.sin(np.pi * pts[c, 0]) * np.sin(np.pi * pts[c, 1]) * np.cos(OMEGA * ts)
rel = np.linalg.norm(U[:, c] - exact) / np.linalg.norm(exact)
M, K = fem.M[:N, :N], fem.operator.A[N:, :N]  # mass and stiffness blocks of the augmented system
energy = 0.5 * np.einsum("ti,ti->t", V, np.asarray(M @ V.T).T) + 0.5 * np.einsum("ti,ti->t", U, np.asarray(K @ U.T).T)
amp = np.linalg.norm(U[-1]) / np.linalg.norm(U[0])
print(f"Membrane: dofs={fem.dofs}, omega={OMEGA:.4f}, period={PERIOD:.4f}")
print(f"  centre node vs cos(omega t): rel L2 = {rel:.1e};  ||u(T)|| / ||u(0)|| = {amp:.5f}")
assert rel < 0.05 and 0.95 < amp < 1.05 and abs(energy[len(energy) // 2] / energy[1] - 1) < 0.05
# --8<-- [end:code]

# ---- data for the figures (tools/tutorial_figures/wave_membrane_2d.py), only when asked ----
import os  # noqa: E402
from pathlib import Path  # noqa: E402

if out := os.environ.get("JNO_FIGURE_DATA"):
    np.savez_compressed(
        Path(out) / "wave_membrane_2d.npz",
        points=pts[:, :2],
        triangles=np.asarray(d.mesh_connectivity["triangles"]),
        u=U.astype(np.float32),
        t=ts,
    )
