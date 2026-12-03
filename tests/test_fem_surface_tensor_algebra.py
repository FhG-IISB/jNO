"""Tensor algebra on a test function inside a SURFACE term behaves as it does in a volume term.

A Nitsche term reads the normal stress of the test function on a face, ``n . sigma(eps(phi)) . n`` with
``sigma(e) = lam tr(e) I + 2 mu e``. The volume path evaluates the test function as a seeded field, so
``tr(eps(phi)) * I`` is an ordinary per-point product; the surface path carried the test basis as extra
array axes instead, and the constant tensor ``I`` could not align with them -- a raw broadcast
``TypeError`` for an expression that assembles exactly one term over. Oracle: the same operator written
with ``sigma`` expanded by hand, ``n . sigma . n = lam tr(e) + 2 mu n . e . n`` (``|n| = 1``), which never
multiplies a constant tensor.
"""

from __future__ import annotations

import numpy as np
import pytest

import jno

inner, symgrad, tr = jno.np.inner, jno.np.symgrad, jno.np.trace


@pytest.fixture(autouse=True)
def _x64():
    import jax

    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def _dense(fem):
    A = fem.A
    return np.asarray(A.todense() if hasattr(A, "todense") else A)


@pytest.mark.parametrize("Id", [jno.np.identity(2), jno.np.eye(2)], ids=["identity", "eye"])
@pytest.mark.parametrize("side", ["test", "trial", "both"])
def test_normal_stress_of_the_test_function_on_a_face(Id, side):
    lam, mu = 0.7, 0.4
    d = jno.shape.rect(0.0, 0.0, 1.0, 1.0, size=0.3).domain()
    x, y = d.variable("interior", split=True)[:2]
    xb, yb = d.variable("boundary", split=True)[:2]
    n = d.variable("boundary", normals=True)
    u, v = d.fem_symbols(value_shape=(2,))
    U, V, Ub, Vb = u.bind(x=x, y=y), v.bind(x=x, y=y), u.bind(x=xb, y=yb), v.bind(x=xb, y=yb)

    ε = lambda w: symgrad(w, [xb, yb])  # noqa: E731
    σ = lambda e: lam * tr(e) * Id + 2.0 * mu * e  # noqa: E731
    nen = lambda e: jno.np.einsum("...i,...ij,...j->...", n, e, n)  # noqa: E731
    σn = lambda w: nen(σ(ε(w)))  # noqa: E731
    σn_expanded = lambda w: lam * tr(ε(w)) + 2.0 * mu * nen(ε(w))  # noqa: E731

    face = {
        "test": lambda s: Ub[1] * s(Vb),
        "trial": lambda s: s(Ub) * Vb[1],
        "both": lambda s: s(Ub) * s(Vb),
    }[side]
    bulk = inner(symgrad(U, [x, y]), symgrad(V, [x, y]), n_contract=2)
    A = _dense(jno.fem([bulk, face(σn)]))
    A_ref = _dense(jno.fem([bulk, face(σn_expanded)]))
    assert np.abs(A_ref).max() > 0.1
    np.testing.assert_allclose(A, A_ref, rtol=0.0, atol=1e-12 * np.abs(A_ref).max())
