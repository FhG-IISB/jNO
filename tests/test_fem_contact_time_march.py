"""`fem.solve(contact=...)` on a time march: the contact search runs again at EVERY time step.

The oracle is kinematic. A block slides sideways and down onto a fixed disk; nothing touches it until it
lands, so until then it translates rigidly, and the trapezoidal rule marches a rigid translation exactly.
The landing time is then a property of the two meshes alone: the first instant a quadrature point of the
block's bottom edge crosses the disk's boundary polygon. It is computed here from the mesh coordinates,
independently of jNO's gap code.

With the frozen pairing (no `contact=`) the block's points stay tied to the disk facets beneath where
they STARTED, which slope away from where they land: the block falls through the disk without ever
feeling it. Re-paired per step, it decelerates at the first time step after the discrete landing time.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq

import jno

X0, YB, W, H, VX, VY, R = -0.6, 1.05, 0.3, 0.2, 0.6, -0.2, 1.0
T, NT = 0.5, 26


@pytest.fixture(autouse=True)
def _x64():
    import jax

    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", prev)


def _landing_block(first_order=False, per_region=False):
    """The block over the left flank of a fixed disk, moving at (VX, VY); a penalty contact on its bottom.
    Second order: launched at (VX, VY). First order (``u.t``): driven at that rate by a uniform load, so
    both translate the same way until they land. ``per_region``: one inertia + stiffness term per body,
    the disk's ten times stiffer and denser -- clamped, so the march is the same."""
    blk = jno.shape.rect(X0 - W / 2, YB, X0 + W / 2, YB + H)
    d = jno.shape.regions(disk=jno.shape.disk(0, 0, R).sized(0.1), blk=blk.sized(0.05), conforming=False).domain(
        time=(0.0, T, NT)
    )
    _ = d.built_mesh
    d.tag("s_blk", lambda x, y: y < YB + 1e-6, region="blk")
    d.tag("s_disk", lambda x, y: y > 0.3, region="disk")
    u, v = d.fem_symbols(value_shape=(2,))
    x, y, t = d.variable("interior", split=True)
    U, V = u.bind(x=x, y=y, t=t), v.bind(x=x, y=y, t=t)
    ε = lambda w: jno.np.symgrad(w, [x, y])  # noqa: E731
    sb, nb = d.variable("s_blk", split=True), d.variable("s_blk", normals=True)
    g = u.gap("s_blk", "s_disk", domain=d)
    xd, yd, _ = d.variable("disk", split=True)
    x0, y0, t0 = d.variable("initial", split=True)
    rate = U.t if first_order else U.tt
    # first order: a uniform drive (VX, VY) makes u̇ = (VX, VY) on the free block, the same kinematics
    drive = -jno.np.inner((VX, VY), V, n_contract=1) if first_order else 0.0
    body = [jno.np.inner(rate, V, n_contract=1) + jno.np.inner(ε(U), ε(V), n_contract=2) + drive]
    if per_region:
        body = []
        for tag, c in (("blk", 1.0), ("disk", 10.0)):
            xr, yr, tr = d.variable(tag, split=True)
            Ur, Vr = u.bind(x=xr, y=yr, t=tr), v.bind(x=xr, y=yr, t=tr)
            εr = jno.np.symgrad(Ur, [xr, yr])
            body.append(
                c * jno.np.inner(Ur.tt, Vr, n_contract=1) + c * jno.np.inner(εr, jno.np.symgrad(Vr, [xr, yr]), n_contract=2)
            )
    terms = body + [
        jno.np.maximum(0.0, -1.0e3 * g) * jno.np.inner(nb, v.bind(x=sb[0], y=sb[1]), n_contract=1),
        u(xd, yd) - 0.0,
        u(x0, y0) - (0.0, 0.0),
    ]
    if not first_order:
        terms.append(u.bind(x=x0, y=y0, t=t0).t - (VX, VY))
    return jno.fem(terms)


def _discrete_landing_time(pts, blk):
    """When the first 2-point Gauss point of the block's bottom edge, translating at (VX, VY), crosses the
    disk's boundary polygon (its mesh nodes on the circle)."""
    on_circle = (np.abs(np.hypot(pts[:, 0], pts[:, 1]) - R) < 1e-6) & (pts[:, 1] > 0.3)
    P = pts[on_circle][np.argsort(pts[on_circle, 0])]
    bot = np.sort(pts[blk & (np.abs(pts[:, 1] - YB) < 1e-6), 0])
    gp = np.array([0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3)])
    qx = np.concatenate([a + gp * (b - a) for a, b in zip(bot[:-1], bot[1:])])
    return brentq(lambda t: ((YB + VY * t) - np.interp(qx + VX * t, P[:, 0], P[:, 1])).min(), 0.0, T)


def _first_deceleration(traj, n, blk, ts):
    """The first saved time at which any block node's velocity left (VX, VY), or ``nan``."""
    dv = np.abs(traj[:, n:][:, 0::2][:, blk] - VX).max(1) + np.abs(traj[:, n:][:, 1::2][:, blk] - VY).max(1)
    hit = dv > 1e-6
    return ts[np.argmax(hit)] if hit.any() else float("nan")


def test_the_block_lands_at_the_first_step_after_the_discrete_landing_time():
    """Measured (dt = 0.02 / 0.01 / 0.005): it first decelerates at 0.400 / 0.390 / 0.390 against a
    discrete landing time of 0.385 -- the first step after it, every time. The frozen pairing never lands
    and ends 0.038 inside the disk."""
    fem = _landing_block()
    pts = np.asarray(fem.points)[:, :2]
    n, blk, ts = 2 * pts.shape[0], pts[:, 1] > YB - 1e-6, np.linspace(0.0, T, NT)
    t_land = _discrete_landing_time(pts, blk)
    dt = T / (NT - 1)
    expected = ts[np.searchsorted(ts, t_land)]

    traj = np.asarray(fem.solve(contact=jno.solve.contact()))
    assert traj.shape == (NT, 2 * n)
    assert _first_deceleration(traj, n, blk, ts) == pytest.approx(expected, abs=1e-9), (
        f"landed at {_first_deceleration(traj, n, blk, ts)}, the first step after {t_land:.4f} is {expected}"
    )
    # until it lands the march is the rigid translation, to round-off
    before = ts < expected - 0.5 * dt
    rigid = np.zeros_like(traj[before, :n])
    rigid[:, 0::2][:, blk], rigid[:, 1::2][:, blk] = VX * ts[before, None], VY * ts[before, None]
    np.testing.assert_allclose(traj[before, :n], rigid, atol=1e-10)

    frozen = fem.solve()
    frozen = np.asarray(frozen.eval() if hasattr(frozen, "eval") else frozen)
    assert np.isnan(_first_deceleration(frozen, n, blk, ts)), (
        "the frozen pairing now catches the landing too: this test no longer shows what the per-step search is for"
    )


def test_one_term_per_body_marches_the_same_landing():
    """The two-body form written the way an impact of one material on another is: an inertia + stiffness
    term per region. The disk is clamped, so its material cannot change the march."""
    one = np.asarray(_landing_block().solve(contact=jno.solve.contact()))
    per = np.asarray(_landing_block(per_region=True).solve(contact=jno.solve.contact()))
    np.testing.assert_allclose(per, one, rtol=0, atol=1e-9 * np.abs(one).max())


def _first_departure(traj, n, blk, ts):
    """The first saved time at which any block node left the rigid translation (VX, VY)·t, or ``nan``."""
    du = np.abs(traj[:, :n][:, 0::2][:, blk] - VX * ts[:, None]).max(1)
    du += np.abs(traj[:, :n][:, 1::2][:, blk] - VY * ts[:, None]).max(1)
    # landing moves a node by ~1e-2 in one step; the default Newton tolerance leaves ~1e-8 per step
    hit = du > 1e-5
    return ts[np.argmax(hit)] if hit.any() else float("nan")


def test_a_first_order_march_lands_at_the_first_step_after_the_landing_time_too():
    """`u.t` + contact. The contact law sits in a SURFACE term; the first-order route judged linearity on
    the volume terms only, so the block was assembled linear at u = 0, where the penalty is off, and the
    contact never acted. Same oracle as the second-order march: rigid until the first step after the
    discrete landing time, then held back; the frozen pairing never lands."""
    fem = _landing_block(first_order=True)
    assert not fem.is_linear, "a u.gap surface term depends on u: the block must be nonlinear"
    pts = np.asarray(fem.points)[:, :2]
    n, blk, ts = 2 * pts.shape[0], pts[:, 1] > YB - 1e-6, np.linspace(0.0, T, NT)
    expected = ts[np.searchsorted(ts, _discrete_landing_time(pts, blk))]

    traj = np.asarray(fem.solve(contact=jno.solve.contact()))
    assert traj.shape == (NT, n)
    assert _first_departure(traj, n, blk, ts) == pytest.approx(expected, abs=1e-9)

    frozen = fem.solve()
    frozen = np.asarray(frozen.eval() if hasattr(frozen, "eval") else frozen)
    assert np.isnan(_first_departure(frozen, n, blk, ts))


def test_unsupported_slots_are_refused_by_name():
    fem = _landing_block()
    with pytest.raises(NotImplementedError, match="linear"):
        fem.solve(contact=jno.solve.contact(), linear=jno.solve.cg())
    with pytest.raises(ValueError, match="relax"):
        fem.solve(contact=jno.solve.contact(relax=1.5))
