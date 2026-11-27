"""Closed-form determinant and inverse of the small (1x1, 2x2, 3x3) matrices of element geometry, and their
symmetric eigen-decomposition (:func:`small_eigh`).

``jnp.linalg.inv`` / ``det`` factorise with LU even for a 3x3: on a GPU a batch of them becomes separate
cuSOLVER/cuBLAS ``getrf`` + ``trsm`` kernels that XLA cannot fuse into the element loop around them. The
cofactor formulas are a few dozen multiply-adds per matrix, fused like any other elementwise work.
Measured on a 3-D P1 nonlinear Poisson solve (87k DOF, RTX 3070): the element Jacobian inverses were
~30 ms of a 163 ms element loop. Differentiable like any other jnp expression; larger matrices fall
back to ``jnp.linalg``.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

__all__ = ["small_det", "small_inv", "small_matmul", "small_einsum", "small_eigh"]

#: Per-instance multiply-adds (``M·N·K`` of one pairwise contraction, batch axes excluded) up to which a
#: contraction is lowered as a broadcast multiply and a sum rather than a ``dot_general``: 8x8x8. Not a
#: speed measurement -- both lowerings do the same ``M·N·K`` multiply-adds, and a GEMM only earns its
#: keep by reusing operands across a tile, which a contraction this small does not have. On a GPU, XLA
#: sends a batched ``dot_general`` to a Triton GEMM whose smallest tile is 16 wide: a batch of 3x3
#: products ran ~200x slower than the elementwise form (see :func:`small_einsum`).
SMALL_CONTRACTION = 512


def _n(J):
    s = jnp.shape(J)
    return s[-1] if len(s) >= 2 and s[-1] == s[-2] else None


def small_det(J):
    """``det(J)`` over the last two axes; closed form up to 3x3."""
    n = _n(J)
    if n == 1:
        return J[..., 0, 0]
    if n == 2:
        return J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
    if n == 3:
        a, b, c = J[..., 0, 0], J[..., 0, 1], J[..., 0, 2]
        d, e, f = J[..., 1, 0], J[..., 1, 1], J[..., 1, 2]
        g, h, i = J[..., 2, 0], J[..., 2, 1], J[..., 2, 2]
        return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    return jnp.linalg.det(J)


def small_inv(J):
    """``inv(J)`` over the last two axes; adjugate over determinant up to 3x3."""
    n = _n(J)
    if n == 1:
        return 1.0 / J
    if n == 2:
        det = small_det(J)[..., None, None]
        adj = jnp.stack([jnp.stack([J[..., 1, 1], -J[..., 0, 1]], -1), jnp.stack([-J[..., 1, 0], J[..., 0, 0]], -1)], -2)
        return adj / det
    if n == 3:
        a, b, c = J[..., 0, 0], J[..., 0, 1], J[..., 0, 2]
        d, e, f = J[..., 1, 0], J[..., 1, 1], J[..., 1, 2]
        g, h, i = J[..., 2, 0], J[..., 2, 1], J[..., 2, 2]
        adj = jnp.stack(
            [
                jnp.stack([e * i - f * h, c * h - b * i, b * f - c * e], -1),
                jnp.stack([f * g - d * i, a * i - c * g, c * d - a * f], -1),
                jnp.stack([d * h - e * g, b * g - a * h, a * e - b * d], -1),
            ],
            -2,
        )
        return adj / small_det(J)[..., None, None]
    return jnp.linalg.inv(J)


#: Cyclic Jacobi sweeps of :func:`small_eigh` (3 rotations each on a 3x3, 1 on a 2x2, which is exact in one).
#: Jacobi converges quadratically once the off-diagonal is below the eigenvalue gaps and stays accurate where
#: they vanish: 5 sweeps take the reconstruction and the orthogonality to float64 round-off on random matrices
#: and on repeated, nearly repeated and widely scaled spectra (``tests/test_small_eigh.py``).
JACOBI_SWEEPS = 5


def small_eigh(a, sweeps: int | None = None):
    """``(w, V)`` with ``A = V diag(w) Vᵀ`` for a batch of SYMMETRIC 2x2 or 3x3 matrices (see :func:`_small_eigh`)."""
    a = jnp.asarray(a)
    if _n(a) not in (2, 3):
        return jnp.linalg.eigh(a)
    return _small_eigh_ad(a, JACOBI_SWEEPS if sweeps is None else int(sweeps))


@partial(jax.custom_jvp, nondiff_argnums=(1,))
def _small_eigh_ad(a, sweeps):
    return _small_eigh(a, sweeps)


@_small_eigh_ad.defjvp
def _small_eigh_jvp(sweeps, primals, tangents):
    """``eigh``'s own derivative (the rule of ``jax.lax.linalg.eigh``): ``dw = diag(Vᵀ dA V)``,
    ``dV = V (F ∘ Vᵀ dA V)`` with ``F_ij = 1 / (w_j - w_i)``. Differentiating the Jacobi rotations instead
    overflows where eigenvalues nearly repeat (the rotation angle's ``θ²``) and gave NaN gradients through a
    finite-strain plastic march, where LAPACK's ``eigh`` with this rule gave the finite-difference value."""
    (a,), (da,) = primals, tangents
    w, v = _small_eigh(a, sweeps)
    n = a.shape[-1]
    eye = jnp.eye(n, dtype=w.dtype)
    F = 1.0 / (eye + w[..., None, :] - w[..., :, None]) - eye
    vt = jnp.swapaxes(v, -2, -1)
    das = 0.5 * (da + jnp.swapaxes(da, -2, -1))
    vav = small_matmul(small_matmul(vt, das), v)
    return (w, v), (jnp.diagonal(vav, axis1=-2, axis2=-1), small_matmul(v, F * vav))


def _small_eigh(a, sweeps: int):
    """``(w, V)`` with ``A = V diag(w) Vᵀ`` for a batch of SYMMETRIC 2x2 or 3x3 matrices (last two axes), by
    cyclic Jacobi on the matrix entries: elementwise work that fuses with the kernel around it. Larger matrices
    go to ``jnp.linalg.eigh`` (in :func:`small_eigh`).

    Why not ``jnp.linalg.eigh``: it is a LAPACK (CPU) or cuSOLVER (GPU) call per small matrix, which XLA cannot
    fuse; finite-strain plasticity takes one per quadrature point for every ``logm`` / ``expm``. Why Jacobi and
    not the closed-form (trigonometric) eigenvalues: those lose the eigenVECTORS where eigenvalues repeat -- an
    isotropic state, ``C = I`` at the first step -- while Jacobi keeps ``V`` orthonormal to round-off there.

    Unlike ``eigh``, the eigenvalues are NOT sorted (a spectral function ``V f(w) Vᵀ`` does not need it). Only the
    symmetric part of ``a`` is read. Differentiated (through :func:`small_eigh`) by ``eigh``'s own rule, which is
    ill-posed where eigenvalues repeat, as ``eigh``'s is: differentiate a spectral FUNCTION of it instead
    (``jno.np.logm`` carries a stable rule)."""
    n = _n(a)
    A = {(i, j): 0.5 * (a[..., i, j] + a[..., j, i]) for i in range(n) for j in range(i, n)}
    one, zero = jnp.ones_like(A[0, 0]), jnp.zeros_like(A[0, 0])
    V = {(i, j): one if i == j else zero for i in range(n) for j in range(n)}

    def ent(i, j):
        return A[(i, j) if i <= j else (j, i)]

    def put(i, j, x):
        A[(i, j) if i <= j else (j, i)] = x

    pairs = [(0, 1)] if n == 2 else [(0, 1), (0, 2), (1, 2)]
    for _sweep in range(1 if n == 2 else sweeps):
        for p, q in pairs:
            # The rotation that zeroes A[p, q] (Golub & Van Loan, Matrix Computations, 4th ed., Alg. 8.5.1),
            # in the form of Press et al., Numerical Recipes, 3rd ed., Sec. 11.1, eqs. 11.1.8-11.1.18.
            # A[p, q] = 0 exactly gives t = 0 (no rotation) without dividing by it.
            apq, app, aqq = ent(p, q), ent(p, p), ent(q, q)
            nz = apq != 0
            theta = (aqq - app) / (2.0 * jnp.where(nz, apq, 1.0))
            t = jnp.where(theta >= 0, 1.0, -1.0) / (jnp.abs(theta) + jnp.sqrt(theta * theta + 1.0))
            t = jnp.where(nz, t, 0.0)
            c = 1.0 / jnp.sqrt(t * t + 1.0)
            s = t * c
            put(p, p, app - t * apq)
            put(q, q, aqq + t * apq)
            put(p, q, zero)
            for r in range(n):
                if r not in (p, q):
                    arp, arq = ent(r, p), ent(r, q)
                    put(r, p, c * arp - s * arq)
                    put(r, q, s * arp + c * arq)
            for r in range(n):
                vrp, vrq = V[r, p], V[r, q]
                V[r, p], V[r, q] = c * vrp - s * vrq, s * vrp + c * vrq
    w = jnp.stack([A[i, i] for i in range(n)], axis=-1)
    vecs = jnp.stack([jnp.stack([V[i, j] for j in range(n)], axis=-1) for i in range(n)], axis=-2)
    return w, vecs


def small_matmul(a, b, limit: int | None = None):
    """``jnp.matmul(a, b)``, with a small product lowered as a broadcast multiply and a sum.

    Same semantics as ``matmul`` (a 1-D operand gets a temporary axis, batch axes broadcast). When one
    product is at most ``limit`` (default :data:`SMALL_CONTRACTION`) multiply-adds (``M·N·K``, batch
    excluded) it avoids the ``dot_general`` that a GPU runs as a padded batched GEMM (see
    :func:`small_einsum`): in a 3-D St.Venant-Kirchhoff residual the two 3x3 products ``FᵀF`` and ``F·S``
    were 79% of the GPU time that way. Larger products are plain ``jnp.matmul``."""
    a, b = jnp.asarray(a), jnp.asarray(b)
    if a.ndim == 0 or b.ndim == 0:
        return jnp.matmul(a, b)  # raises like numpy
    va, vb = a.ndim == 1, b.ndim == 1
    a2 = a[None, :] if va else a
    b2 = b[:, None] if vb else b
    m, k, n = a2.shape[-2], a2.shape[-1], b2.shape[-1]
    if k != b2.shape[-2] or m * n * k > (SMALL_CONTRACTION if limit is None else limit):
        return jnp.matmul(a, b)
    # The k-sum unrolled into multiplies and adds: all elementwise, so XLA fuses the product into the
    # operations around it. A `reduce_sum` here is a fusion boundary, and under `jacfwd` each one became a
    # separate write of a (cells, tangents, points, m, n) array.
    out = a2[..., :, 0:1] * b2[..., 0:1, :]
    for j in range(1, k):
        out = out + a2[..., :, j : j + 1] * b2[..., j : j + 1, :]
    if vb:
        out = out[..., 0]
    if va:
        out = out[..., 0, :] if not vb else out[..., 0]
    return out


def small_einsum(subscripts: str, *operands, limit: int | None = None):
    """``jnp.einsum(subscripts, *operands)``, with small contractions lowered as broadcast-multiply-sum.

    A per-point tensor contraction -- ``g gᵀ``, ``A:B``, a 3x3 metric applied to a vector -- inside an
    element loop is a BATCHED ``dot_general`` once ``vmap`` adds the cell axis, and XLA's GPU backend
    hands that to a Triton GEMM tiled for matrices, padding each 3x3 product into a 16x8 tile. In a 3-D
    stabilised Navier-Stokes residual (442k DOFs, RTX 3070) the Vreman invariant
    ``einsum("...ik,...jk,...jl,...il->...", g, g, g, g)`` ran as such a GEMM: 19 of 99 ms per residual
    for ~1 MFLOP of work per chunk. Written as a multiply and a reduction it fuses into the element loop.

    The operands are contracted pairwise, left to right. If EVERY pairwise contraction is at most
    ``limit`` (default :data:`SMALL_CONTRACTION`) multiply-adds per instance (its ``M·N·K``; axes shared by
    both operands and kept in the result are batch, and do not count), the multiply-sum form is used;
    otherwise the whole call is ``jnp.einsum``, which keeps its optimised contraction order and its GEMM
    for real matrices. A form this does not parse (no ``->``, a repeated index within one operand) is
    passed to ``jnp.einsum`` unchanged. Same values up to summation order; differentiable like any jnp
    expression.
    """
    plan = _small_einsum_plan(subscripts, operands, SMALL_CONTRACTION if limit is None else limit)
    if plan is None:
        return jnp.einsum(subscripts, *operands)
    (xs, X), rest, out = plan
    for ys, Y, rs in rest:
        union = xs + "".join(c for c in ys if c not in xs)
        P = _expand(X, xs, union) * _expand(Y, ys, union)
        X = jnp.sum(P, axis=tuple(i for i, c in enumerate(union) if c not in rs)) if set(union) - set(rs) else P
        xs = "".join(c for c in union if c in rs)
    if set(xs) - set(out):  # one operand, or indices no operand pair summed away
        X = jnp.sum(X, axis=tuple(i for i, c in enumerate(xs) if c not in out))
        xs = "".join(c for c in xs if c in out)
    return jnp.transpose(X, [xs.index(c) for c in out]) if xs != out else X


def _expand(X, xs, union):
    """``X`` (indices ``xs``) transposed into ``union`` order, with a size-1 axis for each absent index."""
    present = [c for c in union if c in xs]
    X = jnp.transpose(X, [xs.index(c) for c in present]) if "".join(present) != xs else X
    it = iter(jnp.shape(X))
    return jnp.reshape(X, tuple(next(it) if c in xs else 1 for c in union))


def _small_einsum_plan(subscripts, operands, limit):
    """``((xs, X), [(ys, Y, result)...], out)`` with explicit indices, or ``None`` to use ``jnp.einsum``."""
    import string

    spec = subscripts.replace(" ", "")
    if "->" not in spec or not operands:
        return None
    lhs, out = spec.split("->")
    ins = lhs.split(",")
    if len(ins) != len(operands):
        return None
    used = set(spec) - set(".,->")
    free = [c for c in string.ascii_letters if c not in used]
    shapes = [tuple(jnp.shape(o)) for o in operands]
    n_ell = []
    for s, sh in zip(ins, shapes):
        if s.count("...") > 1 or ("." in s.replace("...", "")):
            return None
        k = len(sh) - len(s.replace("...", ""))
        if k < 0 or (k > 0 and "..." not in s):
            return None
        n_ell.append(k)
    E = "".join(free[: max(n_ell + [0])])
    if E and "..." not in out:
        return None
    if "..." in out and len(E) == 0:
        out = out.replace("...", "")
    ins = [s.replace("...", E[len(E) - k :] if k else "") for s, k in zip(ins, n_ell)]
    out = out.replace("...", E)
    if any(len(set(s)) != len(s) for s in ins) or len(set(out)) != len(out) or set(out) - set("".join(ins)):
        return None
    size = {}
    for s, sh in zip(ins, shapes):
        for c, n in zip(s, sh):
            size[c] = max(size.get(c, 1), int(n))
    prod = lambda cs: int(np.prod([size[c] for c in cs])) if cs else 1  # noqa: E731
    xs, steps = ins[0], []
    for k in range(1, len(ins)):
        ys = ins[k]
        need = set("".join(ins[k + 1 :])) | set(out)
        union = xs + "".join(c for c in ys if c not in xs)
        rs = "".join(c for c in union if c in need)
        M = prod([c for c in xs if c in rs and c not in ys])
        N = prod([c for c in ys if c in rs and c not in xs])
        K = prod([c for c in union if c not in rs])
        if M * N * K > limit:
            return None
        steps.append((ys, operands[k], rs))
        xs = rs
    return (ins[0], operands[0]), steps, out
