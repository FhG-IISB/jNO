"""jno.solve.lu(float32=True): single-precision cuDSS factorization, double iterative refinement (LU-IR).

Oracle: the double-precision solve of the same system (the answer must be the double one) and the residual of the
returned vector against the double matrix; the factor's precision is read off the cuDSS cache entry.
"""

from __future__ import annotations

import jax
import jax.experimental.sparse as jsp
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp

import jno
from jno.utils.solver import linear

pytestmark = pytest.mark.skipif(not linear._cudss_available(), reason="needs the cuDSS stack and a GPU")


@pytest.fixture(autouse=True)
def _x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    linear._CUDSS_CACHE.clear()
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def _lap3d(n, conv=0.0):
    e = np.ones(n)
    T = sp.diags([-e[:-1], 2 * e, -e[:-1]], [-1, 0, 1])
    Id = sp.identity(n)
    A = (
        sp.kron(sp.kron(Id, Id), T + conv * sp.diags([-e[:-1], e], [-1, 0]))
        + sp.kron(sp.kron(Id, T), Id)
        + sp.kron(sp.kron(T, Id), Id)
    )
    return A.tocoo()


def _bcoo(A):
    return jsp.BCOO((jnp.asarray(A.data), jnp.asarray(np.stack([A.row, A.col], 1))), shape=A.shape)


def _rel(A, x, b):
    return np.linalg.norm(A @ x - b) / np.linalg.norm(b)


@pytest.mark.parametrize("conv", [0.0, 0.5])  # symmetric (LDL^T) and general (LU) factorization
def test_the_answer_is_the_double_one_and_the_factor_is_single(conv):
    A = _lap3d(12, conv)
    b = np.random.default_rng(0).standard_normal(A.shape[0])
    x = np.asarray(linear.cudss_lu_solve(_bcoo(A), jnp.asarray(b), float32=True))
    ref = sp.linalg.spsolve(A.tocsc(), b)
    assert _rel(A.tocsr(), x, b) < 1e-13
    np.testing.assert_allclose(x, ref, rtol=1e-11, atol=1e-12 * np.abs(ref).max())
    (entry,) = linear._CUDSS_CACHE.values()
    assert entry["As"] is not None and entry["As"].dtype == np.float32
    assert entry["Ag"].dtype == np.float64


def test_block_rhs_and_gradient_match_double():
    A = _bcoo(_lap3d(8, 0.3))
    B = jnp.asarray(np.random.default_rng(1).standard_normal((A.shape[0], 3)))
    np.testing.assert_allclose(
        linear.cudss_lu_solve(A, B, float32=True), linear.cudss_lu_solve(A, B), rtol=1e-11, atol=1e-13
    )
    w = jnp.linspace(0.0, 1.0, A.shape[0])
    g32 = jax.grad(lambda b: w @ linear.cudss_lu_solve(A, b, float32=True))(B[:, 0])
    g64 = jax.grad(lambda b: w @ linear.cudss_lu_solve(A, b))(B[:, 0])
    np.testing.assert_allclose(g32, g64, rtol=1e-11, atol=1e-13)


def test_too_ill_conditioned_for_single_falls_back_to_double():
    n = 10
    H = sp.coo_matrix(1.0 / (np.arange(n)[:, None] + np.arange(n)[None, :] + 1.0))  # Hilbert, cond ~1.6e13
    b = H @ np.ones(n)
    linear._warned_f32_fallback = False
    with pytest.warns(RuntimeWarning, match="too ill-conditioned for float32") as rec:
        x = np.asarray(linear.cudss_lu_solve(_bcoo(H), jnp.asarray(b), float32=True))
    assert _rel(H.tocsr(), x, b) < 1e-10
    assert not any("badly scaled" in str(w.message) for w in rec)  # the single factor is not judged as a double one
    (entry,) = linear._CUDSS_CACHE.values()
    assert entry["As"] is None  # double from now on for this pattern


def test_fem_solve_matches_double_lu():
    d = jno.shape.rect(0.0, 0.0, 1.0, 1.0, size=0.04).domain()
    x, y = d.variable("interior", split=True)[:2]
    u, phi = d.fem_symbols()
    cb = d.variable("boundary", split=True)
    ui, vi = u.bind(x=x, y=y), phi.bind(x=x, y=y)
    fem = jno.fem([ui.x * vi.x + ui.y * vi.y - 10.0 * vi, u(cb[0], cb[1]) - 0.0])
    ref = np.asarray(jax.tree_util.tree_leaves(fem.solve(linear=jno.solve.lu(backend="cudss")))[0]).reshape(-1)
    got = np.asarray(jax.tree_util.tree_leaves(fem.solve(linear=jno.solve.lu(float32=True)))[0]).reshape(-1)
    np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-12)
    assert any(e["As"] is not None for e in linear._CUDSS_CACHE.values())  # the single factorization ran


def test_flag_is_validated():
    with pytest.raises(ValueError, match="'cudss' only"):
        jno.solve.lu(backend="pardiso", float32=True)
    with pytest.raises(TypeError, match="True or False"):
        jno.solve.lu(float32="yes")
    assert jno.solve.lu(float32=True).name == "lu-cudss"
