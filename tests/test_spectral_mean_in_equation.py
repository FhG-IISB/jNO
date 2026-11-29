"""A box mean inside a ``jno.spectral`` equation: ``u - u.mean`` is the fluctuation, and the row stays a PDE row.

On the periodic square, ``u.t - nu lap u + c (u - u.mean) = 0`` from ``u0 = 1 + cos x`` keeps its mean (the mean
of the fluctuation is zero) and damps ``cos x`` at the rate ``nu + c``: ``u = 1 + exp(-(nu + c) t) cos x``. A
constraint that is a reduction on its own (``s.mean``) is still a gauge row.
"""

import jax
import numpy as np
import pytest

import jno

NU, C, T = 0.1, 2.0, 0.5


@pytest.fixture(autouse=True)
def _x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


@pytest.mark.parametrize("time", ["etdrk4", "theta"])
def test_the_fluctuation_about_the_box_mean_damps_and_the_mean_stays(time):
    L, N = 2 * np.pi, 8
    d = jno.shape.rect(0, 0, L, L).domain(time=(0.0, T, 21))
    U = d.unknown(space="fourier", order=(N, N))
    x, y, t = d.variable("interior", split=True)
    ci = d.variable("initial", split=True)
    ties = [(d.variable(a, split=True), d.variable(b, split=True)) for a, b in (("left", "right"), ("bottom", "top"))]
    u = U.bind(x=x, y=y, t=t)
    prob = jno.spectral(
        [
            u.t - NU * u.laplacian() + C * (u - u.mean),
            U(*ci) - (1.0 + jno.np.cos(ci[0])),
            *[U(*lo) - U(*hi) for lo, hi in ties],
        ]
    )
    traj = prob.solve(time=jno.solve.etdrk4() if time == "etdrk4" else jno.solve.theta(0.5))
    xs = U.basis.nodes[:, 0]
    tol = 1e-12 if time == "etdrk4" else 1e-3  # exact in time / Crank-Nicolson at dt = 2.5e-2
    np.testing.assert_allclose(np.asarray(traj[-1]), 1.0 + np.exp(-(NU + C) * T) * np.cos(xs), atol=tol)


def test_a_mean_on_its_own_is_still_a_gauge_row():
    from jno._spectral.trace import _is_global

    d = jno.shape.rect(0, 0, 2 * np.pi, 2 * np.pi).domain()
    S = d.unknown(space="fourier", order=(4, 4))
    x, y, _ = d.variable("interior", split=True)
    s = S.bind(x=x, y=y)
    assert _is_global(s.mean) and _is_global(s.mean - 0.0)
    assert not _is_global(s.laplacian() - (s - s.mean))
