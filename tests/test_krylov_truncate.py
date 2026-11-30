"""``jno.solve.cg(maxiter=k, truncate=True)`` returns iterate k instead of refusing it.

To see what a preconditioner does to the error, a reader wants the early iterates, the ones far from the
answer. Without ``truncate`` a solve that stops short of the residual gate raises, so they were out of reach.
CG minimises the energy norm of the error over growing Krylov spaces, so that norm falls at every step.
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


def _elasticity():
    d = jno.shape.rect(0, 0, 4, 1).sized(0.2).domain()
    x, y, _ = d.variable("interior", split=True)
    left = d.variable("left", split=True)
    u = d.unknown.vector(2)
    v = u.test()
    eps = lambda w: jno.np.symgrad(w, [x, y])  # noqa: E731
    return jno.fem([jno.np.inner(eps(u), eps(v), n_contract=2) + 0.1 * v[1], u(*left) - (0.0, 0.0)])


def test_without_truncate_a_short_run_is_still_refused():
    fem = _elasticity()
    with pytest.raises(Exception, match="did not solve the system"):
        np.asarray(fem.solve(linear=jno.solve.cg(maxiter=3)))


def test_truncated_iterates_close_in_on_the_answer():
    fem = _elasticity()
    ref = np.asarray(fem.solve(linear=jno.solve.lu())).ravel()
    A = np.asarray(fem.A.todense() if hasattr(fem.A, "todense") else fem.A)
    energy = lambda e: float(np.sqrt(e @ A @ e))  # noqa: E731
    errs = [
        energy(np.asarray(fem.solve(linear=jno.solve.cg(maxiter=k, truncate=True))).ravel() - ref) for k in (1, 2, 4, 8, 16)
    ]
    assert all(b < a for a, b in zip(errs, errs[1:])), errs
    assert errs[0] > 1e-3 * energy(ref)  # an early iterate, far from the answer


def test_truncate_changes_nothing_for_a_converged_solve():
    fem = _elasticity()
    full = np.asarray(fem.solve(linear=jno.solve.cg(tol=1e-10)))
    trunc = np.asarray(fem.solve(linear=jno.solve.cg(tol=1e-10, truncate=True)))
    np.testing.assert_array_equal(trunc, full)
