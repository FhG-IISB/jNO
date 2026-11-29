"""A bound view called at other coordinates is the same field there: ``u(*d.variable("initial"))``.

A PINN field with a hard-boundary ansatz is written once, ``u = (net(x, t) * x * (1 - x)).scalar.bind(x=x, t=t)``.
Its initial condition is ``u(*ci) - g``, as for FEM and FDM unknowns, instead of the ansatz repeated at the initial
coordinates. The coordinates are matched by axis, not by position, so a network written ``net(t, x)`` is called
with ``(x0, t0)`` without swapping them.
"""

import foundax
import jax
import numpy as np
import pytest

import jno


def _setup(order="xt"):
    d = jno.Path(0.0, 0.0).line_to(1.0, 0.0).curve(size=0.1).domain(time=(0, 1.0, 4))
    x, t = d.variable("interior")
    ci = d.variable("initial")
    net = jno.nn(foundax.mlp(in_features=2, hidden_dims=8, num_layers=2, key=jax.random.PRNGKey(0)))
    raw = net(x, t) if order == "xt" else net(t, x)
    u = (raw * x * (1 - x)).scalar.bind(x=x, t=t)
    by_hand = (net(*ci) if order == "xt" else net(ci[1], ci[0])) * ci[0] * (1 - ci[0])
    return d, u, ci, by_hand


@pytest.mark.parametrize("order", ["xt", "tx"])
def test_a_bound_view_called_at_the_initial_coordinates_is_the_ansatz_there(order):
    d, u, ci, by_hand = _setup(order)
    called = u(*ci)
    crux = jno.core([(called - jno.np.sin(jno.np.pi * ci[0])).mse], domain=d)
    a, b = crux.eval([called, by_hand])
    assert np.asarray(a).size > 1
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-12)


def test_keywords_name_the_bound_coordinates():
    d, u, ci, by_hand = _setup()
    called = u(x=ci[0], t=ci[1])
    a, b = jno.core([(called - 0.0).mse], domain=d).eval([called, by_hand])
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-12)


def test_the_called_view_keeps_its_derivatives():
    """``u(*ci).x`` is the x-derivative of the field at the initial points."""
    d, u, ci, by_hand = _setup()
    called = u(*ci)
    a, b = jno.core([(called.x - 0.0).mse], domain=d).eval([called.x, jno.np.grad(by_hand, ci[0])])
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-12)


def test_an_unknown_coordinate_name_is_refused():
    _, u, ci, _ = _setup()
    with pytest.raises(TypeError, match="bound"):
        u(y=ci[0])
