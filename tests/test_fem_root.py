"""``jno.np.root(fn, x0)``: a small nonlinear equation solved at every quadrature point inside a weak form.

A return map with nonlinear hardening (Voce), a rate law (Perzyna) or a finite-strain update needs the plastic
multiplier from an equation with no closed form. ``root`` solves it per point by Newton and differentiates it by
the implicit function theorem (``jax.lax.custom_root``), so the FEM Newton tangent stays exact and a gradient to a
parameter does not run through the iterations.

Oracles:
* scalar: ``g^3 + g = a(x)`` has the Cardano closed form, so a form projecting ``root(...)`` and one projecting
  the closed form give the same solution;
* the unknown inside the root: ``G(v) = f(x)`` with ``G`` the inverse of ``h(g) = g^3 + g`` is solved by
  ``v = h(f)``; the assembled tangent matches central differences of the residual (the implicit derivative,
  not a truncated iteration);
* vector: a 2-unknown system built around a known solution returns it;
* a parameter inside the residual: d(mean v)/dk against the closed-form derivative and finite differences;
* inside a march's ``.evolves``: a scalar update with a known closed form, step by step;
* cost: a root referenced three times in a term is solved once (one ``while`` loop in the residual's jaxpr), and
  a 2x2 system uses no LU;
* refusals: a residual that does not depend on its unknown; a root that does not converge makes the solve fail
  with a message naming ``jno.np.root``.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _x64():
    """Float64, restored afterwards (the session default is x64-off, see tests/conftest.py)."""
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


import jno
from jno.utils.solver.newton_krylov import exact_steps

root, sqrt, cbrt, inner, grad = jno.np.root, jno.np.sqrt, jno.np.cbrt, jno.np.inner, jno.np.grad
ATOL = 1e-8  # the linear solve's tolerance


def _rect(**kw):
    d = jno.shape.rect(0.0, 0.0, 1.0, 1.0, size=0.25).domain(**kw)
    return d


def _cardano(a):
    """The real root of g^3 + g = a."""
    s = sqrt(a * a / 4.0 + 1.0 / 27.0)
    return cbrt(a / 2.0 + s) + cbrt(a / 2.0 - s)


def _project(expr_of, d, x, y):
    v, q = d.fem_symbols()
    fem = jno.fem([(v - expr_of(x, y)) * q])
    with exact_steps():
        return np.asarray(fem.solve())


def test_scalar_root_matches_the_closed_form():
    d = _rect()
    x, y = d.variable("interior", split=True)[:2]
    a = lambda x, y: 1.0 + 3.0 * x * y  # noqa: E731
    got = _project(lambda x, y: root(lambda g: g**3 + g - a(x, y), x0=0.0), d, x, y)
    want = _project(lambda x, y: _cardano(a(x, y)), d, x, y)
    np.testing.assert_allclose(got, want, rtol=0, atol=ATOL)


def test_the_unknown_inside_a_root_and_its_exact_tangent():
    d = _rect()
    x, y = d.variable("interior", split=True)[:2]
    v, q = d.fem_symbols()
    f = 0.5 + x
    G = root(lambda g: g**3 + g - v, x0=0.0)  # G(v): the inverse of h(g) = g^3 + g
    fem = jno.fem([(G - f) * q])
    with exact_steps():
        got = np.asarray(fem.solve())
    w, p = d.fem_symbols()
    ref = jno.fem([(_cardano(w) - f) * p])  # the same discrete problem with G in closed form
    with exact_steps():
        want = np.asarray(ref.solve())
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)

    # The assembled tangent is the implicit derivative dG/dv = 1/h'(G): central differences of the residual.
    op = fem._op
    u = jnp.asarray(got) + 0.1
    J = op.jacobian(u)
    J = jnp.asarray(J.todense() if hasattr(J, "todense") else J)
    dvec = jnp.asarray(np.random.default_rng(0).standard_normal(u.shape))
    r = lambda uu: jnp.asarray(op.residual(uu))  # noqa: E731
    fd = (r(u + 1e-6 * dvec) - r(u - 1e-6 * dvec)) / 2e-6
    np.testing.assert_allclose(np.asarray(J @ dvec), np.asarray(fd), rtol=1e-6, atol=1e-8)


def test_vector_root_returns_the_known_solution():
    """A strongly monotone 2x2 system (symmetric part of its Jacobian positive definite), so its root is unique,
    built around a known solution."""
    d = _rect()
    x, y = d.variable("interior", split=True)[:2]
    g0s, g1s = 1.0 + x, 2.0 - y
    a = g0s + 0.1 * g0s**3 + 0.2 * g1s
    b = g1s + 0.1 * g1s**3 - 0.2 * g0s

    def r(g):
        return jno.np.stack([g[0] + 0.1 * g[0] ** 3 + 0.2 * g[1] - a, g[1] + 0.1 * g[1] ** 3 - 0.2 * g[0] - b])

    sol = root(r, x0=[0.0, 0.0])
    got0 = _project(lambda x, y: sol[0], d, x, y)
    got1 = _project(lambda x, y: sol[1], d, x, y)
    want0 = _project(lambda x, y: 1.0 + x, d, x, y)
    want1 = _project(lambda x, y: 2.0 - y, d, x, y)
    np.testing.assert_allclose(got0, want0, rtol=0, atol=ATOL)
    np.testing.assert_allclose(got1, want1, rtol=0, atol=ATOL)


def test_a_parameter_inside_the_residual_reaches_the_gradient():
    k = jno.np.parameter((1,), name="k")
    kk = jno.np.reshape(k, ())
    d = jno.shape.rect(0.0, 0.0, 1.0, 1.0, size=0.25).domain(tau=(0.0, 1.0, 2))
    x, y, _tau = d.variable("interior", split=True)
    v, q = d.fem_symbols()
    s, _ = d.fem_symbols()
    # a march (the parametric path the plasticity use takes): v is the root of g^3 + g = k at every step
    fem = jno.fem([(1.0 + x) * (v - root(lambda g: g**3 + g - kk + 0.0 * s.i(-1), x0=0.0)) * q, s.evolves(s.i(-1))])
    node = fem.solve()

    def m(kv):
        return jnp.mean(node.fn(jnp.reshape(kv, (1,)))[-1])

    k0 = 2.0
    with exact_steps():
        val, g = float(m(k0)), float(jax.grad(m)(k0))
        fd = float((m(k0 + 1e-5) - m(k0 - 1e-5)) / 2e-5)
    g_star = 1.0  # g^3 + g = 2 has the root 1
    assert np.isclose(val, g_star, atol=ATOL)
    assert np.isclose(g, 1.0 / (3 * g_star**2 + 1), rtol=1e-8), g  # dG/dk = 1/h'(G)
    assert np.isclose(g, fd, rtol=1e-6), (g, fd)


def test_root_inside_an_evolves_update():
    """s_k solves s^3 + s = s_{k-1} + 1, step by step; v reads s.i(-1)."""
    n = 4
    d = jno.shape.rect(0.0, 0.0, 1.0, 1.0, size=0.5).domain(tau=(0.0, 1.0, n))
    x, y, _tau = d.variable("interior", split=True)
    v, q = d.fem_symbols()
    s, _ = d.fem_symbols()
    fem = jno.fem([(1.0 + x) * (v - s.i(-1)) * q, s.evolves(root(lambda g: g**3 + g - s.i(-1) - 1.0, x0=0.0))])
    with exact_steps():
        traj = np.asarray(fem.solve())
    want, sk = [], 0.0
    for _ in range(n):
        want.append(sk)  # read at .i(-1): the value before this step's update
        sk = float(
            np.real(np.roots([1.0, 0.0, 1.0, -(sk + 1.0)])[np.isclose(np.roots([1.0, 0.0, 1.0, -(sk + 1.0)]).imag, 0)][0])
        )
    np.testing.assert_allclose(traj, np.broadcast_to(np.asarray(want)[:, None], traj.shape), rtol=0, atol=ATOL)


def _while_count(jaxpr):
    return str(jaxpr).count("while[")


def test_a_root_referenced_three_times_is_solved_once():
    d = _rect()
    x, y = d.variable("interior", split=True)[:2]
    v, q = d.fem_symbols()
    G = root(lambda g: g**3 + g - v, x0=0.0)
    once = jno.fem([(G - 0.5 - x) * q])
    thrice = jno.fem([(G + G + G - 1.5 - 3.0 * x) * q])
    u = jnp.full((int(once._op.size),), 0.3)
    n1 = _while_count(jax.make_jaxpr(lambda uu: once._op.residual(uu))(u))
    n3 = _while_count(jax.make_jaxpr(lambda uu: thrice._op.residual(uu))(u))
    assert n1 >= 1, "the root's Newton loop should appear in the residual"
    assert n3 == n1, f"a root referenced three times was solved {n3 // max(n1, 1)} times"


def test_a_small_system_uses_no_lu():
    d = _rect()
    x, y = d.variable("interior", split=True)[:2]
    v, q = d.fem_symbols()
    sol = root(lambda g: jno.np.stack([g[0] + 0.1 * g[1] ** 3 - v, g[1] - g[0] - x]), x0=jno.np.asarray([0.0, 0.0]))
    fem = jno.fem([(sol[0] - 0.5) * q])
    u = jnp.full((int(fem._op.size),), 0.3)
    jp = str(jax.make_jaxpr(lambda uu: fem._op.residual(uu))(u))
    assert " lu[" not in jp and "lu_pivots" not in jp, "a 2x2 per-point system should not call LU"


def test_a_residual_that_ignores_its_unknown_raises():
    d = _rect()
    x, _y = d.variable("interior", split=True)[:2]
    with pytest.raises(ValueError, match="does not depend on"):
        root(lambda g: x - 1.0, x0=0.0)


def test_a_root_that_does_not_converge_fails_loud():
    d = jno.shape.rect(0.0, 0.0, 1.0, 1.0, size=0.5).domain(tau=(0.0, 1.0, 2))
    x, y, _tau = d.variable("interior", split=True)
    v, q = d.fem_symbols()
    s, _ = d.fem_symbols()
    # g^2 + 1 = 0 has no real root
    fem = jno.fem([(1.0 + x) * (v - root(lambda g: g * g + 1.0 + 0.0 * s.i(-1), x0=0.5)) * q, s.evolves(s.i(-1))])
    with pytest.raises(Exception, match="jno.np.root"):
        fem.solve()
