"""A subexpression read several times in a weak form is computed ONCE per evaluation.

The FEM evaluator walks the expression tree; without a memo, every reference to a shared node re-traces it, and
the copies multiply along the tree (``dev(A)`` reads ``A`` twice, a stress reads its strain three times, a flow
direction ``xi / |xi|`` doubles that again). XLA merges identical operations when the program is compiled on its
own, but NOT inside a ``while_loop`` body -- which is where a Newton step evaluates its tangent -- so a
finite-strain march ran its per-point ``eigh`` hundreds of times per tangent.

Oracles, structural (no timing):
* the residual and the tangent of a form that reads ``logm(C)`` once and of one that reads it five times trace
  the same number of ``eigh``;
* the same for a return map, whose stress is read inside the per-point ``root`` and outside it;
* the memo changes no number: the solution of the many-reference form equals the single-reference one.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.extend.core import ClosedJaxpr, Jaxpr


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


@pytest.fixture(autouse=True)
def _lapack_eigh(monkeypatch):
    """Count copies by LAPACK ``eigh``: the spectral functions run the elementwise ``small_eigh`` on a 3x3, which
    leaves no single primitive per copy to count. The structure under test -- how often a node is traced -- is the
    same either way."""
    import jno.trace.views as views

    monkeypatch.setattr(views, "_eig_and_matmul", lambda: (jnp.linalg.eigh, jnp.matmul))


n = jno.np
jac, inner, trace, logm, einsum = n.jacobian, n.inner, n.trace, n.logm, n.einsum
mm = lambda A, B: einsum("...ij,...jk->...ik", A, B)  # noqa: E731
tp = lambda A: einsum("...ij->...ji", A)  # noqa: E731
I2 = n.identity(2)


def _count(jaxpr, name):
    """Equations named ``name`` in a jaxpr, every call site of a sub-jaxpr counted (what XLA receives)."""
    total = 0
    for e in jaxpr.eqns:
        total += e.primitive.name == name
        for v in e.params.values():
            for s in v if isinstance(v, (tuple, list)) else (v,):
                j = s.jaxpr if isinstance(s, ClosedJaxpr) else s if isinstance(s, Jaxpr) else None
                if j is not None:
                    total += _count(j, name)
    return total


def _hencky(reads):
    """Plane Hencky elasticity, ``tau = K tr(E) I + 2 mu dev(E)`` with ``E = 1/2 logm(F^T F)``, the log strain read
    ``reads`` times (``reads=1``: once, through a stress built from its own copy of every quantity)."""
    d = jno.shape.rect(0.0, 0.0, 1.0, 1.0, size=0.5).domain()
    x, y = d.variable("interior", split=True)[:2]
    left, right = d.variable("left", split=True)[:2], d.variable("right", split=True)[:2]
    u, phi = d.fem_symbols(value_shape=(2,), names=("u", "phi"))
    F = I2 + jac(u, [x, y])
    K, mu = 3.0, 1.0
    if reads == 1:
        C = mm(tp(F), F)
        E = 0.5 * logm(C)
        tau = (K - mu) * trace(E) * I2 + 2.0 * mu * E  # tr(E) and E: two reads, the minimum a stress needs
    else:
        E = 0.5 * logm(mm(tp(F), F))
        dev = lambda A: A - 0.5 * trace(A) * I2  # noqa: E731  -- reads A twice
        tau = K * trace(E) * I2 + 2.0 * mu * dev(E)  # three reads of E
        tau = 0.5 * (tau + tp(tau))  # two reads of tau: six of E
    P = mm(tau, tp(n.inv(F)))
    fem = jno.fem([inner(P, jac(phi, [x, y]), 2), u(*left) - (0.0, 0.0), u(*right) - (0.1, 0.0)])
    return fem


def _eighs(fem):
    op = fem._op
    u0 = jnp.full((int(op.size),), 0.01)
    res = _count(jax.make_jaxpr(lambda u: op.residual(u))(u0).jaxpr, "eigh")
    tan = _count(jax.make_jaxpr(lambda u: op.jacobian(u))(u0).jaxpr, "eigh")
    return res, tan


def test_a_subexpression_read_many_times_is_traced_once():
    one, many = _eighs(_hencky(1)), _eighs(_hencky(6))
    assert many == one, f"eigh traced (residual, tangent): {many} for six reads of logm, {one} for one"


def _return_map(reads):
    """A plane return map: Hencky trial stress, a per-point ``root`` for the multiplier, the returned stress. With
    ``reads > 1`` the stress is read through ``dev`` and a flow direction ``s / |s|`` (as a J2 return map does);
    with ``reads == 1`` the same quantities are written once each."""
    d = jno.shape.rect(0.0, 0.0, 1.0, 1.0, size=0.5).domain()
    x, y = d.variable("interior", split=True)[:2]
    left, right = d.variable("left", split=True)[:2], d.variable("right", split=True)[:2]
    u, phi = d.fem_symbols(value_shape=(2,), names=("u", "phi"))
    F = I2 + jac(u, [x, y])
    E = 0.5 * logm(mm(tp(F), F))
    tau = 3.0 * trace(E) * I2 + 2.0 * (E - 0.5 * trace(E) * I2)
    if reads == 1:
        s = 2.0 * (E - 0.5 * trace(E) * I2)
        q = n.sqrt(inner(s, s, 2) + 1e-30)
        nd = s / q
    else:
        dev = lambda A: A - 0.5 * trace(A) * I2  # noqa: E731
        q = n.sqrt(inner(dev(tau), dev(tau), 2) + 1e-30)
        nd = dev(tau) / n.sqrt(inner(dev(tau), dev(tau), 2) + 1e-30)
    dg = n.root(lambda g: g + g**3 - 0.1 * n.maximum(q - 0.01, 0.0), x0=0.0)
    P = mm(tau - 2.0 * dg * nd, tp(n.inv(F)))
    return jno.fem([inner(P, jac(phi, [x, y]), 2), u(*left) - (0.0, 0.0), u(*right) - (0.1, 0.0)])


def test_a_return_map_reads_its_stress_once_inside_and_outside_the_root():
    """The finite-strain symptom: a return map reads its trial stress through ``dev`` and a flow direction, inside
    the per-point ``root`` (its residual and its implicit tangent) and outside it. The copies the evaluator traced
    reached the compiled Newton step, where XLA did not merge them inside the while_loop."""
    one, many = _eighs(_return_map(1)), _eighs(_return_map(6))
    assert many == one, f"eigh traced (residual, tangent): {many} with the stress read many times, {one} once"


def test_the_memo_changes_no_number():
    with exact_steps():
        a = np.asarray(_hencky(1).solve())
        b = np.asarray(_hencky(6).solve())
    np.testing.assert_allclose(b, a, rtol=0, atol=1e-10)
