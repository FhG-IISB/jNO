"""A ``.constrain(fn)``ed parameter in a ``jno.fvm`` problem reads as ``fn(raw)``, eagerly and inside ``jno.core``.

``Model.constrain`` stores the parameter's array inside a paramax wrapper, which ``jno.core`` resolves before each
forward pass. The strong-form solvers read the stored module themselves, and used to get the wrapper: an eager
solve failed with "multiply requires ndarray or scalar arguments, got Parameterize", a solve inside ``jno.core``
with "'Parameterize' object has no attribute 'dtype'". A design variable under a filter and projection (topology
optimisation) is exactly this case.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

pytest.importorskip("shapely")

import jno  # noqa: E402

LR = 1e-3


@pytest.fixture(autouse=True)
def _x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", prev)


@pytest.fixture(scope="module")
def square():
    d = jno.shape.rect(0, 0, 1, 1).structured(n=(5, 5)).quad().domain()
    n = np.asarray(d.mesh_connectivity["points"]).shape[0]
    return d, n, np.linspace(0.2, 0.8, n)


def _problem(d, src):
    x, y = d.variable("interior", split=True)[:2]
    b = d.variable("boundary", split=True)[:2]
    T = d.unknown()
    Ti = T.bind(x=x, y=y)
    return jno.fvm([-(Ti.xx + Ti.yy) - src, T(*b) - 0.0])


def _data(n, values, name):
    p = jno.np.parameter((n,), name=name)
    p.model.module = eqx.tree_at(lambda m: m.value, p.model.module, jnp.asarray(values))
    return p


def _solve(p):
    return np.asarray(p.solve(linear=jno.solve.lu()))


def test_eager_solve_reads_the_constrained_value(square):
    d, n, v0 = square
    want = _solve(_problem(d, _data(n, v0**2, "want")))
    g = _data(n, v0, "g_eager").constrain(lambda v: v**2)
    np.testing.assert_allclose(_solve(_problem(d, g)), want, rtol=1e-12, atol=1e-14)


def test_eager_solve_applies_the_initial_value_under_the_constraint(square):
    """``.initialize`` is lazy: the stored array is still zeros. The transform must see the initial value."""
    d, n, v0 = square
    want = _solve(_problem(d, _data(n, v0**2, "want_init")))
    g = jno.np.parameter((n,), name="g_init")
    g.dtype(jnp.float64)
    g.initialize(lambda k, sh, dtype=None: jnp.asarray(v0))
    g.constrain(lambda v: v**2)
    np.testing.assert_allclose(_solve(_problem(d, g)), want, rtol=1e-12, atol=1e-14)


def _one_sgd_step(d, n, start, transform, name):
    """The raw parameter after one SGD step on sum(T), and its gradient."""
    g = jno.np.parameter((n,), name=name)
    g.dtype(jnp.float64)
    g.initialize(lambda k, sh, dtype=None: jnp.asarray(start))
    if transform is not None:
        g.constrain(transform)
    g.optimizer(optax.sgd(LR))
    node = _problem(d, g).solve(linear=jno.solve.lu())
    snap = jno.callbacks.snapshot([g], every=1)
    jno.core([node.sum]).solve(1, callbacks=[snap])
    return -(snap.frames[0][0] - start) / LR


def test_core_differentiates_through_the_constraint(square):
    """sum(T) is linear in the source s, so with s = v**2 the gradient in v is 2 v times the one in s."""
    d, n, v0 = square
    grad_s = _one_sgd_step(d, n, v0**2, None, "g_plain")
    grad_v = _one_sgd_step(d, n, v0, lambda v: v**2, "g_constrained")
    assert np.all(np.isfinite(grad_v)) and np.abs(grad_s).max() > 0
    np.testing.assert_allclose(grad_v, 2 * v0 * grad_s, rtol=1e-8, atol=1e-14)
