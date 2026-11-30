"""A vector Dirichlet value that depends on the boundary coordinates, written as one term.

``u(xb, yb) - (g0, g1)`` with traced components is the two component conditions, as the constant
``u(xb, yb) - (0.0, 0.0)`` is. ``jno.np.stack(...)`` puts the components FIRST, ``(2, n, 1)``; flattened,
that used to be read as a node-major ``(n, 2)`` and gave a wrong solution with no warning. It is refused.

The field is harmonic, ``(e^x cos y, e^x sin y)``, so the exact solution equals the boundary data.
"""

import jax
import numpy as np
import pytest

import jno


@pytest.fixture(autouse=True)
def _x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def _problem():
    d = jno.shape.rect(0, 0, 1, 1, size=0.1).domain()
    x, y, _ = d.variable("interior", split=True)
    xb, yb, _ = d.variable("boundary", split=True)
    u = d.unknown.vector(2)
    v = u.test()
    form = jno.np.inner(jno.np.jacobian(u, [x, y]), jno.np.jacobian(v, [x, y]), n_contract=2)
    g = (jno.np.exp(xb) * jno.np.cos(yb), jno.np.exp(xb) * jno.np.sin(yb))
    return u, xb, yb, form, g


def _solve(form, bcs):
    fem = jno.fem([form, *bcs])
    return np.asarray(fem.solve()).reshape(-1, 2), np.asarray(fem.points)


def test_a_tuple_of_traced_components_is_the_component_conditions():
    u, xb, yb, form, g = _problem()
    one, p = _solve(form, [u(xb, yb) - g])
    each, _ = _solve(form, [u(xb, yb)[0] - g[0], u(xb, yb)[1] - g[1]])
    np.testing.assert_allclose(one, each, atol=1e-12)
    exact = np.stack([np.exp(p[:, 0]) * np.cos(p[:, 1]), np.exp(p[:, 0]) * np.sin(p[:, 1])], -1)
    assert np.linalg.norm(one - exact) / np.linalg.norm(exact) < 1e-3


def test_a_tuple_may_mix_a_constant_and_a_formula():
    u, xb, yb, form, g = _problem()
    one, _ = _solve(form, [u(xb, yb) - (g[0], 0.0)])
    each, _ = _solve(form, [u(xb, yb)[0] - g[0], u(xb, yb)[1] - 0.0])
    np.testing.assert_allclose(one, each, atol=1e-12)


def test_a_stacked_value_with_the_components_first_is_refused():
    u, xb, yb, form, g = _problem()
    with pytest.raises(ValueError, match="components"):
        _solve(form, [u(xb, yb) - jno.np.stack(g)])
