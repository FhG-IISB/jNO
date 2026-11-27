"""``small_eigh``: the eigen-decomposition of a batch of symmetric 2x2 / 3x3 matrices as elementwise work.

``jnp.linalg.eigh`` runs a LAPACK / cuSOLVER call per small matrix, which XLA cannot fuse into the element loop
around it; finite-strain plasticity takes one per quadrature point for every ``logm`` / ``expm``. Cyclic Jacobi on
the six entries is a few hundred multiply-adds, fused like the rest of the kernel.

Oracles: the decomposition reproduces the matrix with orthonormal vectors to round-off, on random matrices and on
the cases a closed-form solver gets wrong (repeated and nearly repeated eigenvalues, a rotated repeated pair, zero,
wide scales); the eigenvalues equal LAPACK's; ``logm`` / ``expm`` through it equal the LAPACK path in value and in
derivative, through repeated eigenvalues; and the jaxpr of a batched ``logm`` holds no ``eigh``.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jno.utils.solver.small_linalg import small_eigh


@pytest.fixture(autouse=True)
def _x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def _rot(n, rng):
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return q


def _cases(n, rng):
    """Random symmetric matrices, then the hard ones."""
    out = [0.5 * (m + m.T) for m in rng.standard_normal((400, n, n))]
    q = _rot(n, rng)
    hard = [np.eye(n), np.zeros((n, n)), 1e8 * np.eye(n), -np.eye(n)]
    if n == 3:
        hard += [np.diag([1.0, 1.0, 2.0]), np.diag([2.0, 1.0, 1.0]), np.diag([1.0, 2.0, 1.0])]
        hard += [q @ np.diag([1.0, 1.0, 2.0]) @ q.T, q @ np.diag([1.0, 1.0 + 1e-10, 2.0]) @ q.T]
        hard += [q @ np.diag([1e-8, 1.0, 1e8]) @ q.T, q @ np.diag([3.0, 3.0, 3.0 + 1e-14]) @ q.T]
    else:
        hard += [q @ np.diag([1.0, 1.0 + 1e-10]) @ q.T, q @ np.diag([1e-8, 1e8]) @ q.T]
    return np.stack(out + hard)


@pytest.mark.parametrize("n", [2, 3])
def test_the_decomposition_reproduces_the_matrix_with_orthonormal_vectors(n):
    a = _cases(n, np.random.default_rng(n))
    w, v = small_eigh(jnp.asarray(a))
    w, v = np.asarray(w), np.asarray(v)
    scale = np.maximum(np.abs(a).max(axis=(1, 2)), 1e-300)[:, None, None]
    recon = np.abs(np.einsum("bij,bj,bkj->bik", v, w, v) - a) / scale
    ortho = np.abs(np.einsum("bji,bjk->bik", v, v) - np.eye(n))
    assert recon.max() < 1e-14, recon.max()
    assert ortho.max() < 1e-14, ortho.max()
    lapack = np.linalg.eigvalsh(a)
    np.testing.assert_allclose(np.sort(w, axis=1), lapack, rtol=0, atol=1e-14 * scale[:, :, 0].max())


def _logm_ref(a):
    """``logm`` through LAPACK's ``eigh``: the path ``small_eigh`` replaces."""
    w, v = jnp.linalg.eigh(a)
    return (v * jnp.log(w)[..., None, :]) @ jnp.swapaxes(v, -2, -1)


def test_logm_and_expm_through_it_match_the_lapack_path_in_value_and_derivative():
    rng = np.random.default_rng(7)
    q = _rot(3, rng)
    spd = [m @ m.T + 0.5 * np.eye(3) for m in rng.standard_normal((50, 3, 3))]
    spd += [np.eye(3), q @ np.diag([1.0, 1.0, 2.0]) @ q.T, np.diag([2.0, 2.0, 2.0])]  # repeated eigenvalues
    a = jnp.asarray(np.stack(spd))
    da = jnp.asarray(np.stack([0.5 * (m + m.T) for m in rng.standard_normal((len(spd), 3, 3))]))

    from jno.trace.views import _spectral_matrix_function

    lg = lambda x: _spectral_matrix_function(x, "log", 0.0)  # noqa: E731
    val, tan = jax.jvp(lg, (a,), (da,))
    np.testing.assert_allclose(val, _logm_ref(a), rtol=0, atol=1e-13)
    ex = _spectral_matrix_function(val, "exp", 0.0)
    np.testing.assert_allclose(ex, a, rtol=0, atol=1e-12 * float(jnp.abs(a).max()))  # expm(logm(A)) = A
    # the derivative against a central difference, including the isotropic matrices (where eigh's own fails)
    h = 1e-6
    fd = (_logm_ref(a + h * da) - _logm_ref(a - h * da)) / (2 * h)
    gen = np.asarray(fd)[:-3]  # repeated eigenvalues: LAPACK's eigenvectors jump, so its difference is not a check
    np.testing.assert_allclose(np.asarray(tan)[:-3], gen, rtol=0, atol=1e-7)
    iso = np.asarray(da)[-1] / 2.0  # d logm at 2I along a symmetric dA is dA / 2
    np.testing.assert_allclose(np.asarray(tan)[-1], iso, rtol=0, atol=1e-13)


def _prims(jaxpr):
    """Every primitive in a jaxpr, sub-jaxprs included (a ``custom_jvp`` keeps its body in one)."""
    from jax.extend.core import ClosedJaxpr, Jaxpr

    out = set()
    for e in jaxpr.eqns:
        out.add(e.primitive.name)
        for v in e.params.values():
            for s in v if isinstance(v, (tuple, list)) else (v,):
                j = s.jaxpr if isinstance(s, ClosedJaxpr) else s if isinstance(s, Jaxpr) else None
                if j is not None:
                    out |= _prims(j)
    return out


def test_a_batched_logm_of_3x3s_runs_no_lapack_eigh():
    from jno.trace.views import _spectral_matrix_function

    a = jnp.broadcast_to(jnp.eye(3) * 2.0, (64, 3, 3))
    lg = lambda x: _spectral_matrix_function(x, "log", 0.0)  # noqa: E731
    for f in (lg, lambda x: jax.jvp(lg, (x,), (x,))[1]):
        prims = _prims(jax.make_jaxpr(f)(a).jaxpr)
        assert "eigh" not in prims, prims
        assert "dot_general" not in prims, prims  # the 3x3 products are elementwise too (`small_matmul`)


def test_its_derivative_is_eighs_and_stays_finite_near_repeated_eigenvalues():
    """A gradient through a finite-strain plastic march differentiates the eigensolver itself (a second-order
    term); the Jacobi rotations' own derivative overflowed near repeated eigenvalues and gave NaN."""
    rng = np.random.default_rng(3)
    q = _rot(3, rng)
    a = jnp.asarray(np.stack([q @ np.diag([1.0, 1.0 + 1e-9, 2.0]) @ q.T, q @ np.diag([0.5, 1.0, 2.0]) @ q.T]))
    da = jnp.asarray(np.stack([0.5 * (m + m.T) for m in rng.standard_normal((2, 3, 3))]))
    f = lambda x: jnp.sum(small_eigh(x)[0] ** 2)  # noqa: E731  -- smooth in A: tr(A^2)
    g = jax.grad(f)(a)
    assert np.isfinite(np.asarray(g)).all()
    np.testing.assert_allclose(g, 2 * a, rtol=0, atol=1e-12)  # d tr(A^2) / dA = 2A
    # the distinct-eigenvalue matrix: eigenvalue derivatives equal LAPACK eigh's
    _, dw = jax.jvp(lambda x: jnp.sort(small_eigh(x)[0]), (a[1:],), (da[1:],))
    _, dw_ref = jax.jvp(lambda x: jnp.linalg.eigh(x)[0], (a[1:],), (da[1:],))
    np.testing.assert_allclose(dw, dw_ref, rtol=0, atol=1e-12)
