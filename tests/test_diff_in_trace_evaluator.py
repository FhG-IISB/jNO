"""``jno.np.diff`` evaluated pointwise outside ``jno.fem``: an energy fitted to stress-like data in ``jno.core``.

``W = a x^2`` on a point cloud, ``dW/dx = 2 a x`` against data ``6 x``: training ``a`` must reach 3, and the
derivative of a tensor argument keeps that argument's shape per point.
"""

import jax
import numpy as np
import optax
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


def test_a_parameter_of_an_energy_is_fitted_to_its_derivative():
    pts = np.linspace(0.1, 1.0, 16)[:, None]
    d = jno.domain.from_array({"obs": pts})
    (x,) = d.variable("obs", split=True)[:1]
    a = jno.np.parameter((1,), name="a").initialize(jax.nn.initializers.constant(1.0)).optimizer(optax.adam(0.05))
    stress = jno.np.diff(a * x * x, x)
    crux = jno.core([(stress - 6.0 * x).mse], domain=d)
    crux.solve(800)
    np.testing.assert_allclose(float(np.asarray(crux.eval(a)).reshape(-1)[0]), 3.0, rtol=1e-3)


def test_the_derivative_by_a_stacked_tensor_has_its_shape():
    pts = np.stack([np.linspace(0.1, 1.0, 8), np.linspace(1.0, 2.0, 8)], -1)
    d = jno.domain.from_array({"obs": pts})
    x, y = d.variable("obs", split=True)[:2]
    F = jno.np.stack([x, y], -1)  # a 2-vector per point
    P = jno.np.diff(jno.np.sum(F * F * x, axis=-1), F)  # d/dF (|F|^2 x) with x held: 2 x F
    crux = jno.core([P.mse], domain=d)
    val = np.asarray(crux.eval(P)).reshape(len(pts), -1)
    np.testing.assert_allclose(val, 2 * pts[:, :1] * pts, rtol=1e-12)
