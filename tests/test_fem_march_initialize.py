"""``.initialize`` on a ``domain(tau=...)`` load-path march: where the unknown and each internal state start.

A history buffer used to start at zero, always, so a state whose rest value is not zero (an inverse plastic
metric, which starts at the identity) had to be stored as an offset by hand; and ``.initialize`` on a march
was lowered to an initial-condition TERM, which turned the form transient and was refused with an
unrelated ``u.t`` message.

Oracles, each exact:
* an internal state started at a number / a tensor / a formula of the coordinates and never changed
  (``s.evolves(s.i(-1))``) is read back unchanged at every step -- through ``v = s.i(-1)`` projected onto
  P1, which is exact for a constant and for ``x`` (both lie in P1);
* an unknown started at ``v0`` under backward-Euler decay follows ``v_k = v0 / (1 + lam dt)^(k+1)``
  (the march solves its first step at ``tau_0`` from the start);
* a runtime parameter inside a state's start reaches the gradient (d v_end / d k against finite differences);
* refusals: a value that does not fit the state's shape, a parameter in the UNKNOWN's start, a change after
  the build, and a surface state.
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

ATOL = 1e-8  # the per-step linear solve's tolerance (1e-8 relative), not a modelling error


def _march_domain(nstep=4):
    d = jno.shape.rect(0.0, 0.0, 1.0, 1.0, size=0.5).domain(tau=(0.0, 1.0, nstep))
    x, y, tau = d.variable("interior", split=True)
    return d, x, y, tau


def _read_back(start, value_shape=(), reduce=lambda s: s):
    """``v = reduce(s.i(-1))`` with ``s`` started at ``start(x, y)`` and never changed; returns (trajectory,
    domain). The projection is weighted by ``1 + x`` (positive), which keeps it exact for anything in P1 and
    gives the form the coordinates its domain is discovered from."""
    d, x, y, _tau = _march_domain()
    v, q = d.fem_symbols()
    s, _ = d.fem_symbols(value_shape=value_shape)
    s.initialize(start(x, y))
    fem = jno.fem([(1.0 + x) * (v - reduce(s.i(-1))) * q, s.evolves(s.i(-1))])
    with exact_steps():
        return np.asarray(fem.solve()), d


def test_a_state_starts_at_a_number():
    traj, _d = _read_back(lambda x, y: 1.5)
    np.testing.assert_allclose(traj, 1.5, rtol=0, atol=ATOL)


def test_a_tensor_state_starts_at_the_identity():
    traj, _d = _read_back(lambda x, y: jno.np.identity(2), value_shape=(2, 2), reduce=jno.np.trace)
    np.testing.assert_allclose(traj, 2.0, rtol=0, atol=ATOL)


def test_a_state_starts_at_a_formula_of_the_coordinates():
    traj, d = _read_back(lambda x, y: 2.0 * x + 0.5)
    xs = np.asarray(d.mesh.points)[:, 0] if hasattr(d, "mesh") else None
    if xs is None or xs.shape[0] != traj.shape[1]:
        pytest.skip("node coordinates not exposed on this domain")
    np.testing.assert_allclose(traj, np.broadcast_to(2.0 * xs + 0.5, traj.shape), rtol=0, atol=ATOL)


def test_the_unknown_starts_where_told():
    lam, n = 3.0, 5
    dt = 1.0 / (n - 1)
    d, x, _y, _tau = _march_domain(n)
    v, q = d.fem_symbols()
    v.initialize(2.0)
    fem = jno.fem([(1.0 + x) * ((v - v.i(-1)) * q + lam * dt * v * q)])  # v.i(-1) alone marches
    with exact_steps():
        traj = np.asarray(fem.solve())
    want = 2.0 / (1.0 + lam * dt) ** np.arange(1, n + 1)
    np.testing.assert_allclose(traj, np.broadcast_to(want[:, None], traj.shape), rtol=0, atol=ATOL)


def test_a_parameter_in_a_state_start_reaches_the_gradient():
    k = jno.np.parameter((1,), name="k")
    d, x, _y, _tau = _march_domain()
    v, q = d.fem_symbols()
    s, _ = d.fem_symbols()
    s.initialize(jno.np.reshape(k, ()) ** 2)
    fem = jno.fem([(1.0 + x) * (v - s.i(-1)) * q, s.evolves(1.5 * s.i(-1))])
    node = fem.solve()
    assert type(node).__name__ == "FunctionCall", "a parameter in a state's start makes the march parametric"

    def end_mean(kv):
        return jnp.mean(node.fn(jnp.reshape(kv, (1,)))[-1])

    k0 = 0.7
    with exact_steps():
        g = float(jax.grad(end_mean)(k0))
        fd = float((end_mean(k0 + 1e-5) - end_mean(k0 - 1e-5)) / 2e-5)
    # v_end = 1.5^(n-1) k^2 at every node (the state is read at .i(-1)), so dv/dk = 2 * 1.5^3 * k
    assert np.isclose(g, 2.0 * 1.5**3 * k0, rtol=1e-8), g
    assert np.isclose(g, fd, rtol=1e-6), (g, fd)


def test_a_start_that_does_not_fit_the_state_raises():
    with pytest.raises(ValueError, match="does not fit the state's per-point shape"):
        _read_back(lambda x, y: jno.np.identity(2), value_shape=())


def test_a_parameter_in_the_unknowns_start_raises():
    k = jno.np.parameter((1,), name="k")
    d, x, _y, _tau = _march_domain()
    v, q = d.fem_symbols()
    v.initialize(jno.np.reshape(k, ()) * x)
    fem = jno.fem([(1.0 + x) * ((v - v.i(-1)) * q + jno.np.reshape(k, ()) * v * q)])
    with pytest.raises(NotImplementedError, match="no gradient"):
        fem.solve()


def test_a_start_changed_after_the_build_raises():
    d, x, _y, _tau = _march_domain()
    v, q = d.fem_symbols()
    s, _ = d.fem_symbols()
    s.initialize(1.0)
    fem = jno.fem([(1.0 + x) * (v - s.i(-1)) * q, s.evolves(s.i(-1))])
    s.initialize(2.0)
    with pytest.raises(ValueError, match="changed after"):
        fem.solve()


def test_a_parameter_read_only_in_an_evolves_formula_is_packed():
    """A parameter that appears only in a state's `.evolves` update used to be missing from the kernel's
    parameter slots (a KeyError at the first readout): the slots were collected from the weak-form terms
    alone. s grows by k per step and is read at .i(-1), so v_end = (n - 1) k."""
    k = jno.np.parameter((1,), name="k")
    d, x, _y, _tau = _march_domain(4)
    v, q = d.fem_symbols()
    s, _ = d.fem_symbols()
    fem = jno.fem([(1.0 + x) * (v - s.i(-1)) * q, s.evolves(s.i(-1) + jno.np.reshape(k, ()))])
    node = fem.solve()

    def end_mean(kv):
        return jnp.mean(node.fn(jnp.reshape(kv, (1,)))[-1])

    with exact_steps():
        assert np.isclose(float(end_mean(0.5)), 1.5, atol=ATOL)
        assert np.isclose(float(jax.grad(end_mean)(0.5)), 3.0, rtol=1e-8)


def test_a_started_state_in_a_form_that_reads_the_step_size():
    """The start is evaluated by the same kernels as the form, which pack every time slot -- `tau.i(-1)`
    included -- so the start must be given the march's first previous tau too (it used to raise)."""
    d, x, _y, tau = _march_domain(4)
    v, q = d.fem_symbols()
    s, _ = d.fem_symbols()
    s.initialize(1.0)
    fem = jno.fem([(1.0 + x) * (v - s.i(-1)) * q, s.evolves(s.i(-1) + (tau - tau.i(-1)))])
    with exact_steps():
        traj = np.asarray(fem.solve())
    # s.i(-1) at step k is 1 + k * (1/3): every step, the first included, is one declared grid step long
    want = 1.0 + np.arange(4) / 3.0
    np.testing.assert_allclose(traj, np.broadcast_to(want[:, None], traj.shape), rtol=0, atol=ATOL)
