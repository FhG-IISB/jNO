"""A typed view is a constraint of ``jno.core`` like the Placeholder it wraps.

A network field's derivatives are written through a bound view, ``u = (net(x, y) * ansatz).scalar.bind(x=x, y=y)``
then ``u.x``. Integrated, that stays a view; handed to ``jno.core`` it used to be kept as the view, the models of the
problem were collected from the Placeholders only, and the evaluation failed with "No model for Model 1".
"""

import foundax
import jax
import numpy as np
import pytest

import jno


@pytest.mark.parametrize("quadrature", ["gauss", "nodal"])
def test_a_bound_view_derivative_integrates_like_jnp_grad(quadrature):
    d = jno.shape.rect(0, 0, 1, 1, size=0.2).domain()
    x, y, _ = d.variable("interior", split=True)
    net = jno.nn(foundax.mlp(2, hidden_dims=8, num_layers=2, key=jax.random.PRNGKey(0)))
    w = net(x, y) * x * (1 - x) * y * (1 - y)

    by_grad = (jno.np.grad(w, x) ** 2).integrate(quadrature=quadrature)
    by_view = (w.scalar.bind(x=x, y=y).x ** 2).integrate(quadrature=quadrature)
    a = np.asarray(jno.core([by_grad], domain=d).eval([by_grad]))
    b = np.asarray(jno.core([by_view], domain=d).eval([by_view]))
    assert np.all(np.isfinite(a)) and float(np.abs(a).max()) > 0
    np.testing.assert_allclose(b, a, rtol=1e-6)
