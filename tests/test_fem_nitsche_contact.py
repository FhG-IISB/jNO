"""Nitsche contact written in the form, against Hertz line contact on a rigid flat.

Penalty contact ``max(0, -c g)`` makes ``c`` a physical parameter in disguise: the load at a given
indentation and the penetration move with it. Nitsche's method (Chouly & Hild, SIAM J. Numer. Anal. 51,
2013, eq. (2.6); Chouly, Hild & Renard, ESAIM M2AN 49, 2015, §2) is consistent -- the exact solution
satisfies the discrete equations for any ``gamma0`` above a stability threshold -- and needs no new jNO
feature: it is a surface term built from ``sigma_n(u)``, ``sigma_n(phi)`` and ``min(., 0)``::

    -(thN/gam) sn(u) sn(phi) + (1/gam) [sn(u) + gam g]_- (thN sn(phi) + gam dg[phi])

Against a rigid flat ``y = 0`` the gap is closed-form, ``g = y + u_y``, ``dg[phi] = phi_y``, and
``sn(w) = n_p . sigma(w) . n`` with ``n_p = (0, -1)`` the flat's normal and ``n`` the body's. Oracle:
Johnson, *Contact Mechanics* §4.2, a cylinder on a rigid flat in plane strain, ``a = sqrt(4 P R / (pi E*))``,
``p0 = 2 P / (pi a)``, ``E* = E / (1 - nu^2)``. ``P`` is measured as the reaction on the driven top, the
patch half-width from the contact force's second moment (``int x^2 p / int p = a^2 / 4`` for the Hertz
pressure), which unlike the last touching node is not quantised to the surface spacing.
"""

from __future__ import annotations

import numpy as np
import pytest

import jno

inner, symgrad, tr = jno.np.inner, jno.np.symgrad, jno.np.trace
E, NU, R, H, HF, DELTA = 1.0, 0.3, 1.0, 0.1, 0.02, 0.01
ESTAR = E / (1 - NU**2)


@pytest.fixture(autouse=True)
def _x64():
    import jax

    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def _hertz(thN, gam0, penalty=False):
    """``(P, a, p0, arc_force, penetration)`` for the disk pressed DELTA into the flat."""
    import jax.numpy as jnp

    lam, mu = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))
    D = jno.shape.disk(0.0, R, R)
    d = ((D & jno.shape.rect(-0.35, 0.0, 0.35, 0.2)).name("tip").size(HF) + D.name("cyl")).sized(H).domain()
    _ = d.built_mesh
    d.tag("arc", lambda x, y: y < 0.3)
    d.tag("top", lambda x, y: y > 2 * R - 0.05)
    x, y = d.variable("interior", split=True)[:2]
    xs, ys = d.variable("arc", split=True)[:2]
    n = d.variable("arc", normals=True)
    xt, yt = d.variable("top", split=True)[:2]
    u, v = d.fem_symbols(value_shape=(2,))
    U, V, Us, Vs = u.bind(x=x, y=y), v.bind(x=x, y=y), u.bind(x=xs, y=ys), v.bind(x=xs, y=ys)

    Id = jno.np.identity(2)
    ε = lambda w, X: symgrad(w, X)  # noqa: E731
    σ = lambda e: lam * tr(e) * Id + 2.0 * mu * e  # noqa: E731
    n_p = jno.np.vector(0.0 * xs, -1.0 + 0.0 * xs)
    σn = lambda w: jno.np.einsum("...i,...ij,...j->...", n_p, σ(ε(w, [xs, ys])), n)  # noqa: E731
    γ = gam0 * E / HF
    g, δg = ys + Us[1], Vs[1]

    bulk = inner(σ(ε(U, [x, y])), ε(V, [x, y]), n_contract=2)
    if penalty:
        contact = jno.np.minimum(γ * g, 0.0) * δg
    else:
        contact = -(thN / γ) * σn(Us) * σn(Vs) + (1 / γ) * jno.np.minimum(σn(Us) + γ * g, 0.0) * (thN * σn(Vs) + γ * δg)
    fem = jno.fem([bulk, contact, u(xt, yt) - (0.0, -DELTA)])
    uu = np.asarray(fem.solve(nonlinear=jno.solve.newton(direct=True))).reshape(-1, 2)

    A, b = jno.fem([bulk])._op
    f = np.asarray(A @ jnp.asarray(uu.reshape(-1)) - b).reshape(-1, 2)  # the bulk's free internal force
    pts = np.asarray(d.built_mesh.points)[:, :2]
    P = abs(float(f[pts[:, 1] > 2 * R - 0.05, 1].sum()))
    arc = pts[:, 1] < 0.3
    fc = np.abs(f[arc, 1])
    a = 2.0 * np.sqrt((pts[arc, 0] ** 2 * fc).sum() / fc.sum())
    c0 = arc & (np.abs(pts[:, 0]) < 1e-9) & (pts[:, 1] < 1e-9)
    assert c0.sum() == 1, "the mesh must have a node at the first point of contact"
    p0 = float(fc[c0[arc]].sum()) / HF
    pen = -float((pts[arc, 1] + uu[arc, 1]).min())
    return P, a, p0, float(fc.sum()), pen


@pytest.mark.parametrize("thN", [-1.0, 0.0, 1.0])
def test_nitsche_contact_reproduces_hertz(thN):
    """Half-width and peak pressure within a few percent of Hertz at a patch of ~7 surface nodes.

    Measured (hf = 0.02, gamma0 = 100), thN = -1 / 0 / +1: half-width +2.4 / +1.0 / +2.2 %, p0 -0.5 / -0.8 /
    -1.0 %, penetration 1.2e-6 for all three."""
    P, a, p0, _fc, pen = _hertz(thN, 100.0)
    a_h = np.sqrt(4 * P * R / (np.pi * ESTAR))
    p0_h = 2 * P / (np.pi * a_h)
    assert abs(a / a_h - 1) < 0.03, f"thN={thN}: half-width {a:.4f} against Hertz {a_h:.4f}"
    assert abs(p0 / p0_h - 1) < 0.03, f"thN={thN}: peak pressure {p0:.4f} against Hertz {p0_h:.4f}"
    assert pen < 1e-3 * HF, f"thN={thN}: penetration {pen:.2e} is not small against the patch spacing {HF}"


def test_incomplete_nitsche_puts_the_whole_contact_force_on_the_contact_nodes():
    """With thN = 0 the contact term tests only ``dg[phi] = phi_y``, so its force sits on the contact
    face's nodes and equals the load on the top (equilibrium, to solver tolerance). With thN != 0 the
    ``sigma_n(phi)`` part spreads to the face cells' interior nodes, so the same check would fail there."""
    P, _a, _p0, fc, _pen = _hertz(0.0, 10.0)
    assert abs(fc / P - 1) < 1e-6, f"arc force {fc:.6e} against the top reaction {P:.6e}"


def test_the_load_at_a_given_indentation_does_not_drift_with_gamma0_but_the_penalty_does():
    """The point of Nitsche over penalty. Measured at hf = 0.02, P at delta = 0.01: Nitsche thN = 0,
    gamma0 = 10 / 100: 3.2654e-3 / 3.2647e-3 (penetration 1.0e-5 / 1.2e-6); penalty with c = gamma0 E / h,
    gamma0 = 1 / 100: 3.1173e-3 / 3.2630e-3 (penetration 6.1e-4 / 6.9e-6), its half-width +14 % off Hertz at
    gamma0 = 1. The penalty converges as c grows, but c is then the knob that sets the answer."""
    P10, *_r, pen10 = _hertz(0.0, 10.0)
    P100, *_r = _hertz(0.0, 100.0)
    Pp1, *_r, penp1 = _hertz(0.0, 1.0, penalty=True)
    assert abs(P10 / P100 - 1) < 2e-3, f"Nitsche P moved from {P10:.5e} to {P100:.5e} with gamma0"
    assert abs(Pp1 / P100 - 1) > 1e-2, f"penalty at c = E/h gave {Pp1:.5e}, against {P100:.5e}"
    assert penp1 > 10 * pen10, f"penalty penetration {penp1:.2e} against Nitsche's {pen10:.2e}"
