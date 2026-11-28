import os
from pathlib import Path

# --8<-- [start:code]
"""Fourth-order phase-field fracture on the Morley element, by alternate minimization."""

import jax
import numpy as np

import jno

jax.config.update("jax_enable_x64", True)
run = jno.setup(__file__)
E, nu = 1.0, 0.3
lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
Gc, ell, eta = 2.0e-3, 0.08, 1e-3  # toughness, regularization length, degradation floor
h_min, h_max, w_notch = 0.008, 0.04, 0.036  # mesh size on the crack path y = 0.5 and far from it; notch half-width

d = jno.shape.rect(0, 0, 1, 1).sized(lambda x, y, z: np.minimum(h_max, h_min + 0.1 * np.abs(y - 0.5))).domain()
x, y, _ = d.variable("interior", split=True)
cb, ct, cl = (d.variable(side, split=True) for side in ("bottom", "top", "left"))
nodes, cells = np.asarray(d.built_mesh.points)[:, :2], np.asarray(d.mesh.cells_dict["triangle"])

u, dd, g = d.unknown.vector(2), d.unknown.scalar(space="Morley"), d.unknown.scalar(name="g")
v, q = u.test(), dd.test()
H = jno.np.parameter(g.test(), name="H")  # tensile-energy history, drives damage
gd = jno.np.parameter(g.test(), name="gd")  # stiffness degradation g(d)

eps = lambda w: jno.np.symgrad(w, [x, y])
ddot, tr = lambda a, b: jno.np.inner(a, b, n_contract=2), jno.np.trace
hess = lambda w: jno.np.hessian(w, [x, y])
di, qi = dd.bind(x=x, y=y), q.bind(x=x, y=y)
# Morley is non-conforming: the biharmonic term is the full Hessian product, not the Laplacian one
regularization = 2 * Gc * ell * (di.x * qi.x + di.y * qi.y) + Gc * ell**3 * ddot(hess(di), hess(qi))

damage = jno.fem([(2 * H + Gc / ell) * di * qi + regularization - 2 * H * qi])
elasticity = jno.fem(  # unit top displacement; by linearity u = delta * u_hat
    [gd * (lam * tr(eps(u)) * tr(eps(v)) + 2 * mu * ddot(eps(u), eps(v))), u(*cb) - (0.0, 0.0), u(*ct) - (0.0, 1.0)]
)
profile = jno.fem([(Gc / ell) * di * qi + regularization, dd(*cl) - 1.0, dd.dn(*cl) - 0.0])  # d = 1 on the left edge

solve = lambda fem, **values: jax.jit(lambda **kw: fem.solve(linear=jno.solve.lu(), **kw))(**values)

# Part 1: the 1-D profile (1 + r/ell) exp(-r/ell) of the fourth-order model
nv, nc = len(nodes), len(cells)
d_profile = np.asarray(solve(profile))[:nv]  # the first nv Morley DOFs are the vertex values
r = nodes[:, 0]
rms = lambda ref: float(np.sqrt(np.mean((d_profile - ref) ** 2)))
e4, e2 = rms((1 + r / ell) * np.exp(-r / ell)), rms(np.exp(-r / ell))

# Part 2: P1 shape gradients give the strain; psi+ is the tensile energy (Miehe's spectral split)
P = nodes[cells]
a2 = (P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1]) - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1])
area = np.abs(a2) / 2
gradN = (
    np.stack(
        [np.roll(P[..., 1], -1, 1) - np.roll(P[..., 1], 1, 1), np.roll(P[..., 0], 1, 1) - np.roll(P[..., 0], -1, 1)], -1
    )
    / a2[:, None, None]
)


def tensile_energy(w):  # per cell: 1/2 lam <tr e>^2 + mu (<e1>^2 + <e2>^2), e1, e2 the principal strains
    e = 0.5 * (np.einsum("cid,cie->cde", w[cells], gradN) + np.einsum("cid,cie->ced", w[cells], gradN))
    t, s = e[:, 0, 0] + e[:, 1, 1], np.sqrt(((e[:, 0, 0] - e[:, 1, 1]) / 2) ** 2 + e[:, 0, 1] ** 2)
    pos = lambda a: np.maximum(a, 0.0)
    return 0.5 * lam * pos(t) ** 2 + mu * (pos(t / 2 + s) ** 2 + pos(t / 2 - s) ** 2)


notch = (nodes[:, 0] < 0.3) & (np.abs(nodes[:, 1] - 0.5) < w_notch)  # a short seeded notch
Hist = np.where(notch, 1e2, 0.0)
dvals = np.clip(np.asarray(solve(damage, H=Hist))[:nv], 0.0, 1.0)
loads = np.linspace(0.03, 0.14, 60)
force, front, snaps = [], [], []
for delta in loads:
    for _ in range(3):  # alternate: displacement given damage, damage given the history
        u_hat = np.asarray(solve(elasticity, gd=(1 - dvals) ** 2 + eta)).reshape(-1, 2)
        psi = tensile_energy(u_hat)
        cell_max = np.zeros(nv)
        np.maximum.at(cell_max, cells.ravel(), np.repeat(psi, 3))
        Hist = np.maximum(Hist, delta**2 * cell_max)  # irreversible: no healing
        dvals = np.clip(np.asarray(solve(damage, H=Hist))[:nv], 0.0, 1.0)
    g_cell = (1 - dvals[cells].mean(1)) ** 2 + eta
    force.append(2 * delta * float(np.sum(g_cell * psi * area)))  # reaction ~ dPi/d delta
    front.append(nodes[dvals > 0.5, 0].max())
    snaps.append(dvals)
force, snaps = np.array(force), np.array(snaps)

print(f"phase-field fracture, Morley: nv={nv} nc={nc} damage dofs={damage.dofs}  ell={ell}  h_min/ell={h_min / ell:.2f}")
print(f"  profile RMS vs 4th-order {e4:.3f}, vs 2nd-order {e2:.3f}  ({e2 / e4:.1f}x better)")
print(f"  crack front x: {front[0]:.2f} -> {front[-1]:.2f}  ({(dvals > 0.5).sum()}/{nv} damaged)")
print(f"  peak reaction {force.max():.3e} at delta={loads[force.argmax()]:.3f}; final {force[-1]:.3e} (softening)")
assert e4 < 0.05 and e4 < 0.4 * e2  # the profile is the fourth-order one
assert front[-1] > front[0] + 0.3 and (dvals > 0.5).sum() > 2 * notch.sum()  # the crack propagates and localizes
assert force[-1] < 0.7 * force.max()  # brittle: the reaction drops after the peak
# --8<-- [end:code]

if out := os.environ.get("JNO_FIGURE_DATA"):
    np.savez_compressed(
        Path(out) / "phase_field_fracture_2d.npz", points=nodes, cells=cells, damage=snaps, loads=loads, force=force
    )
