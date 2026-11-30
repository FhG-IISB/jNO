"""A layer thickness of ``jno.Rcwa`` that is a traced design value: the reflectance is differentiable in it.

A Salisbury screen (a resistive sheet a spacer above a mirror): d(R)/d(spacer) from a compiled ``jax.grad`` must match a
central finite difference, and the half-spaces (``inf``) stay half-spaces.
"""

import importlib.util

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jno

INF = np.inf
pytestmark = pytest.mark.skipif(importlib.util.find_spec("fmmax") is None, reason="fmmax (jno.rcwa backend) not installed")


@pytest.fixture(autouse=True)
def _x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def test_the_reflectance_is_differentiable_in_a_layer_thickness():
    rc = jno.Rcwa(
        [(INF, 1.0), (0.001, 1 + 80j), (0.25, 1.0), (INF, -1e6 + 0j)],
        period=(0.3, 0.3),
        orders=9,
        wavelength=1.0,
        assume_periodic=True,
        polarization="y",
    )

    def R(d):
        return rc.solve(layers=[(INF, 1.0), (0.001, 1 + 80j), (d, 1.0), (INF, -1e6 + 0j)]).efficiency("R")

    d0, eps = 0.2, 1e-5
    g = float(jax.jit(jax.grad(lambda d: jnp.real(R(d))))(d0))  # compiled, as jno.core runs it
    fd = (float(np.real(R(d0 + eps))) - float(np.real(R(d0 - eps)))) / (2 * eps)
    assert abs(fd) > 1e-3
    np.testing.assert_allclose(g, fd, rtol=1e-5)
