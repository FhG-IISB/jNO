"""The vector operators of a bound spectral unknown inside a ``jno.spectral`` equation.

The pressure equation of incompressible flow, ``Delta P = -div(w x u)`` with ``w = curl u``, written with
``u.curl().cross(u).div(...)`` must give the same pressure as the same equation written component by component.
The 3-D curl used to stack its per-point ``(n, 1)`` components into ``(n, 1, 3)``; crossed with an ``(n, 3)``
field that broadcast to ``(n, n, 3)``.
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


def _pressure(spelling, N=6):
    L = 2 * np.pi
    d = jno.shape.box(0, 0, 0, L, L, L).domain(time=(0.0, 0.05, 3))
    U = d.unknown(space="fourier", value_shape=(3,), order=(N, N, N))
    S = d.unknown(space="fourier", order=(N, N, N))
    x, y, z, t = d.variable("interior", split=True)
    ci = d.variable("initial", split=True)
    ties = [
        (d.variable(a, split=True), d.variable(b, split=True))
        for a, b in (("left", "right"), ("bottom", "top"), ("front", "back"))
    ]
    u, s = U.bind(x=x, y=y, z=z, t=t), S.bind(x=x, y=y, z=z)
    # an ABC-like field with a non-zero curl that is not parallel to u
    ic = jno.np.stack(
        [jno.np.sin(ci[1]) + jno.np.cos(ci[2]), jno.np.sin(ci[2]), jno.np.cos(ci[0]) * jno.np.sin(ci[1])], axis=-1
    )
    if spelling == "vector":
        source = u.curl().cross(u).div(x, y, z)
    else:
        u1, u2, u3 = u[0], u[1], u[2]
        w1, w2, w3 = u3.y - u2.z, u1.z - u3.x, u2.x - u1.y
        source = (w2 * u3 - w3 * u2).d(x) + (w3 * u1 - w1 * u3).d(y) + (w1 * u2 - w2 * u1).d(z)
    _, P = jno.spectral(
        [
            u.t - 0.1 * u.laplacian(),
            s.xx + s.yy + s.zz + source,
            s.mean,
            U(*ci) - ic,
            *[F(*lo) - F(*hi) for F in (U, S) for lo, hi in ties],
        ]
    ).solve(time=jno.solve.etdrk4())
    return np.asarray(P)


def test_a_pressure_equation_written_with_the_vector_operators_matches_the_components():
    vec, comp = _pressure("vector"), _pressure("components")
    assert np.abs(comp).max() > 1e-2  # a field whose source does not vanish
    np.testing.assert_allclose(vec, comp, rtol=1e-10, atol=1e-12)
