# --8<-- [start:code]
"""Topology optimisation on a deformable mesh: the density AND the node positions are design variables.

The classic SIMP cantilever, but the optimiser drives one vector [rho, x, y]: an element density per
triangle plus the position of every interior node, so the boundary is resolved by moving nodes onto it.
Method: K. Jung and D.-N. Kim, "Density-based topology optimization using a deformable mesh",
Computers & Structures (2025), doi:10.1016/j.compstruc.2025.107879; perimeter control after
R.B. Haber, C.S. Jog and M.P. Bendsoe, Struct. Optim. 11 (1996) 1-12.

The run ends with a reanalysis: the converged density is transferred to a clean, undistorted mesh and
solved again, to tell a better structure from distorted elements that under-integrate the strain energy.
"""

import os
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

import jno
from jno.utils.adaptive.callbacks import Callback

jax.config.update("jax_enable_x64", True)  # the p = 50 geometric aggregates need the exponent range
run = jno.setup(__file__)

L, H, h = 60.0, 30.0, 0.5  # domain and target edge length (the paper's constants below are scaled from h = 1)
E0, EMIN, NU, PENAL, VOLFRAC = 1.0, 1e-9, 0.3, 3.0, 0.4
LAM, MU = E0 * NU / (1 - NU**2), E0 / (2 * (1 + NU))  # plane stress
THETA_MIN, PNORM = np.deg2rad(20.0), 50.0  # min interior angle; p-norm aggregation exponent
V0MAX, V0MIN = 0.75 * h**2, 0.05 * h**2  # element-volume bounds, scaled from edge length 1
MOVE_BOUND, SPAN, TOL, ITERS = 2.0 * h, 2.0, 1e-6 * L, 400  # node move bound; load patch height; tolerance
PSTAR, BETA, GAMMA, BETA_MIN = 650.0, 2e-4, 0.997, 1e-4  # perimeter target and barrier schedule


def cantilever(d, density, penal, physical=None):
    """The SIMP cantilever on domain d: clamped root, unit load over the tip.
    Returns the density parameter, the compliance C = a(u, u) and the FEM problem."""
    x, y, _ = d.variable("interior", split=True)
    xl, yl, _ = d.variable("left", split=True)
    xt, yt, _ = d.variable("tip", where=lambda x, y: (x > L - TOL) & (y < SPAN + TOL), split=True)
    u = d.unknown.vector(2)
    v = u.test()
    rho = jno.np.parameter(d.unknown.scalar(space="P0", name="r").test(), name="rho").initialize(density)
    rho.dtype(jnp.float64)
    if physical:
        rho.constrain(physical)  # the physics sees the physical density
    eps = lambda w: jno.np.symgrad(w, [x, y])
    a = lambda p, q: LAM * jno.np.trace(p) * jno.np.trace(q) + 2 * MU * jno.np.inner(p, q, n_contract=2)
    E = EMIN + rho**penal * (E0 - EMIN)  # SIMP
    fem = jno.fem(
        [
            E * a(eps(u), eps(v)),
            u(xl, yl) - (0.0, 0.0),
            jno.np.inner(jnp.array([0.0, 1.0 / SPAN]), v.bind(x=xt, y=yt)),
        ],
        quad_degree=2,
    )
    return rho, (E * a(eps(u), eps(u))).integrate(fem).name("C"), fem


class Frames(Callback):
    """Keeps the design variables every `every` iterations, for the animation."""

    def __init__(self, every, *params):
        self.every, self.params, self.frames = every, params, []

    def on_epoch_end(self, *, epoch, trainable, **kw):
        if epoch % self.every == 0:
            leaves = lambda p: jax.tree_util.tree_leaves(trainable[p.model.layer_id])
            self.frames.append(
                [np.concatenate([np.ravel(a) for a in leaves(p) if eqx.is_inexact_array(a)]) for p in self.params]
            )


d = jno.shape.rect(0, 0, L, H, size=h).domain()
pts0 = np.asarray(d.mesh.points)[:, :2]
cells = np.asarray(d.mesh_connectivity["triangles"])

# design variables 2 and 3: the interior node coordinates, each free within MOVE_BOUND of where it started
interior = lambda x, y: (x > TOL) & (x < L - TOL) & (y > TOL) & (y < H - TOL)
xm, ym, _ = d.variable("mv", where=interior, split=True)
mesh_x, mesh_y = xm.trainable(name="mesh_x"), ym.trainable(name="mesh_y")  # before jno.fem(...)
ids = np.flatnonzero(interior(*pts0.T))
for p, axis in ((mesh_x, 0), (mesh_y, 1)):
    x0 = pts0[ids, axis]
    p.optimizer(
        jno.optimizers.mma(move=0.02, lower=x0 - MOVE_BOUND, upper=x0 + MOVE_BOUND, move_gamma=0.9985, move_min=0.001)
    )

# design variable 1: one density per element; solid, non-designable material where the load is applied
penal = jno.np.parameter((1,), name="penal").initialize(lambda k, sh, dtype=None: jnp.full(sh, PENAL))
penal.dtype(jnp.float64)
penal.optimizer(optax.sgd(1.0))  # a runtime parameter, so the continuation can raise it without a recompile
loaded = jnp.asarray((pts0[cells].mean(axis=1)[:, 0] > L - SPAN) & (pts0[cells].mean(axis=1)[:, 1] < SPAN))
patch = d.patch_filter()  # eq. (17)-(19): no one-node connections, no lone dense elements
physical = lambda r: jnp.where(loaded, 1.0, patch(r))
rho, compliance, fem = cantilever(d, jax.nn.initializers.constant(VOLFRAC), penal, physical)
rho.optimizer(jno.optimizers.mma(move=0.15, lower=1e-3, upper=1.0, move_gamma=0.9985, move_min=0.0075))

# constraints: volume, and the mesh staying valid while its nodes move (eq. 24, 26, 28)
cellv, angles, rho_e = d.cell_volume(), d.cell_angles(), rho.reshape(-1)
volume = (rho_e * cellv).sum / (VOLFRAC * cellv.sum)
g_ang = ((2 * jnp.pi - angles) / (2 * jnp.pi - THETA_MIN)).reshape(-1).pnorm(PNORM, normalize=True)
g_vmx = (cellv / ((2.0 - rho_e) * V0MAX)).pnorm(PNORM, normalize=True)
g_vmn = ((2 * V0MAX - cellv) / (2 * V0MAX - V0MIN)).pnorm(PNORM, normalize=True)

# perimeter control, an interior penalty -beta log(P* - P) whose weight decays (eq. 38-41)
perim = rho.perimeter(zeta=0.1)
beta = jno.np.parameter((1,), name="beta").initialize(lambda k, sh, dtype=None: jnp.full(sh, BETA))
beta.dtype(jnp.float64)
beta.optimizer(optax.sgd(1.0))
frames = Frames(2, rho, mesh_x, mesh_y)
callbacks = [
    jno.optimizers.simp_continuation(penal, rho, physical=patch, every=25, watch=0),
    jno.optimizers.geometric_decay(beta, GAMMA, start=BETA, minimum=BETA_MIN),
    frames,
]

terms = [compliance, (beta[0] * perim.log_barrier(PSTAR)).name("R")]
terms += [jno.le(volume, 1.0), jno.le(g_ang, 1.0), jno.le(g_vmx, 1.0), jno.le(g_vmn, 1.0)]
crux = jno.core(terms, domain=jno.domain.from_array({"_": np.zeros((1, 1))}))
crux.solve(ITERS, callbacks=callbacks)

rho_f = np.ravel(crux.eval([rho]))  # the physical density
pts_f = pts0.copy()
pts_f[ids, 0], pts_f[ids, 1] = (np.ravel(crux.eval([p])) for p in (mesh_x, mesh_y))
C, P = (float(np.ravel(crux.eval([q]))[0]) for q in (compliance, perim))
vol = np.ravel(crux.eval([cellv]))

# reanalysis: the same density on a clean mesh twice as fine, calibrated against a uniform density
# (no design, no distortion), whose gap between the two meshes is pure discretisation
clean = lambda size, dens: cantilever(jno.shape.rect(0, 0, L, H, size=size).domain(), dens, PENAL)[1]
d_ref = jno.shape.rect(0, 0, L, H, size=h / 2).domain()
rho_ref = d.transfer_cell_field(rho_f, d_ref, points=pts_f, outside=1e-3)  # points= -> deformed source
uniform = jax.nn.initializers.constant(VOLFRAC)
C_ref, C_u_coarse, C_u_fine = (
    float(np.ravel(jno.core([c]).eval([c]))[0])
    for c in (
        cantilever(d_ref, lambda k, sh, dtype=None: jnp.asarray(rho_ref).reshape(sh), PENAL)[1],
        clean(h, uniform),
        clean(h / 2, uniform),
    )
)
discretisation = C_u_fine / C_u_coarse
excess = (C_ref / C) / discretisation - 1.0  # what the node movement bought that was not real

print(
    f"\nTopology optimisation: {len(cells)} elements, {fem.dofs} dofs, {ITERS} iterations"
    f"\n  compliance (own deformed mesh)          = {C:9.4f}"
    f"\n  compliance (clean mesh, {len(d_ref.mesh_connectivity['triangles'])} elements) = {C_ref:9.4f}   raw gap {100 * (C_ref - C) / C:+.1f} %"
    f"\n  control, uniform density, no distortion = {C_u_coarse:9.4f} -> {C_u_fine:9.4f}   ({100 * (discretisation - 1):+.1f} % is pure discretisation)"
    f"\n  => stiffness over-report attributable to the moved nodes: {100 * excess:+.1f} %"
    f"\n  perimeter P = {P:.3f} against target P* = {PSTAR:.1f}"
    f"\n  volume fraction = {np.sum(rho_f * vol) / np.sum(vol):.4f}   M_nd = {4 * np.mean(rho_f * (1 - rho_f)):.4f}   inverted elements = {int((vol <= 0).sum())}"
)
assert P < PSTAR  # the barrier kept the perimeter under its bound
assert np.sum(rho_f * vol) / np.sum(vol) < VOLFRAC * 1.05  # volume constraint respected
assert int((vol <= 0).sum()) == 0  # the geometric constraints kept every element valid
# --8<-- [end:code]

if out := os.environ.get("JNO_FIGURE_DATA"):
    raw = jnp.asarray([f[0] for f in frames.frames])
    design = np.array([np.ravel(physical(r)) for r in raw])
    moved = np.repeat(pts0[None], len(frames.frames), 0)
    moved[:, ids, 0], moved[:, ids, 1] = (np.array([f[k] for f in frames.frames]) for k in (1, 2))
    np.savez_compressed(
        Path(out) / "topology_optimisation_cantilever.npz",
        cells=cells,
        points=moved.astype(np.float32),
        density=design.astype(np.float32),
        every=frames.every,
        box=np.array([L, H, C, P]),
    )
    np.savez_compressed(
        Path(out) / "topology_optimisation_design.npz", pts=pts_f, cells=cells, rho_e=rho_f
    )  # for the reanalysis script
