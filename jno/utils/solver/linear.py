"""Linear-solve building blocks: a differentiable sparse-**direct** default and a diagonal (Jacobi)
preconditioner for the iterative path.

Both are pure JAX with **no external dependency** -- ``sparse_lu_solve`` wraps
``jax.experimental.sparse.linalg.spsolve`` (cuSolver on a CUDA GPU, a native LU on CPU), which is
``jit``-compatible and reverse-mode differentiable in both the matrix entries and the right-hand side
(verified against finite differences on non-symmetric systems). It therefore needs no hand-written
factorisation loop and no ``custom_linear_solve`` wrapper. A direct factorisation is robust on the
indefinite saddle-point systems (Stokes / Boussinesq / Biot) where unpreconditioned Krylov stalls.

Users always remain free to extract ``fem.operator`` and pass their own ``solve_fn`` to ``fem.solve``.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import os
import warnings
from collections import OrderedDict
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental.sparse.linalg import spsolve

from ..sets import unique_values

__all__ = ["sparse_lu_solve", "jacobi", "matrix_diagonal"]


#: Host SuperLU factorizations, keyed on the CONTENT of the operator that produced them.
#:
#: The transient march compiles into ONE ``lax.scan``, so :func:`host_lu_solve` runs its Python body
#: once, at trace time, and the ``pure_callback`` is what executes per step. A cache outside the
#: callback would therefore never see a repeat. Inside it, the constant-operator path -- where
#: ``solver_api`` forms ``M + theta*dt*A`` once and then hands the SAME matrix to every step -- goes
#: from N factorizations to one.
#:
#: Keyed on content rather than identity for the same reason the facet cache is: under a trace there
#: is no stable object to key on, only the values arriving at the callback. Hashing costs a pass over
#: ``data + indices`` (~16 MB at 1M nonzeros, ~1-2% of a factorization of that size), which a
#: workload that never repeats -- a Newton loop, whose tangent changes every step -- pays for nothing.
#: That is the deliberate trade: a small tax on the case that cannot benefit, against removing all
#: but one factorization from the case that can.
#:
#: Bounded because the win is a repeated operator, not a diverse population of them, and a sparse
#: factorization is the biggest object either side of the solve (fill-in): holding a stale one costs
#: host memory for nothing.
#:
#: The bound is 8, not 2. Two covers an alternating pair (a coupled two-field march), which is what
#: a MONOLITHIC solve produces -- but a BLOCK preconditioner does not: `triangular((T, inner(lu())),
#: (u, ...), (p, ...), (w, ...))` calls this once per block with a different operator, and again on
#: every Krylov application. Below the block count no entry survives to be reused, so the hit rate is
#: not merely reduced, it is exactly zero. Measured on the 4-field melt pool at h=8um, 120 steps,
#: same answer throughout (peak T 1917 K, |u| 5.1616e-01 m/s):
#:     bound 2, reuse=True    OOM -- SIGKILL, RSS climbs until the kernel intervenes
#:     bound 2, reuse=False   3330 s
#:     bound 8, reuse=True    1998 s
#: The OOM is the thrash, not the caching: evicting and re-factorising every application strands
#: per-thread glibc arenas faster than they are reused.
#:
#: Raising the cap cannot cost the monolithic case anything -- it is a CAP, not an allocation, and
#: that case only ever inserts one key. 8 covers a four-field system and its transpose solves.
class _FactorCache(OrderedDict):
    """The kept host factorizations, plus what decides which factorization is kept (see ``_host_solve``).

    A factorization enters the dict only when its operator RECURS. ``seen`` remembers, as bare content keys,
    the operators factored once and not kept (bounded by ``_FACTOR_SEEN_MAX``); ``last`` holds the most recent
    factorization with the number of times it was asked for, so a forward solve and its adjoint on one
    operator share a factorization without the dict keeping it. ``clear()`` empties all three."""

    def __init__(self):
        super().__init__()
        self.seen: "OrderedDict[tuple, None]" = OrderedDict()
        self.last: list | None = None  # [key, factorization, times asked for]

    def clear(self):
        super().clear()
        self.seen.clear()
        self.last = None


_FACTOR_WORKER = None


def _factor_worker():
    """The ONE thread that factorises, solves with and frees every kept host factorization.

    XLA runs each ``pure_callback`` on whichever thread is free, so a factorization built in one callback was
    freed in a later one on another thread, and glibc does not give back what a thread's arena freed for another
    thread: measured on a 3-D Laplacian (20^3, ~1.9M factor entries), 25 factorizations built on one thread and
    dropped on others stranded 1.2 GB, against 150 MB when one thread did all of it. Serialising the factorizations
    onto one thread costs nothing a single-threaded SuperLU would not (it runs one core per factorization), but
    two host solves no longer factor at the same time."""
    global _FACTOR_WORKER
    if _FACTOR_WORKER is None:
        from concurrent.futures import ThreadPoolExecutor

        _FACTOR_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="jno-host-lu")
    return _FACTOR_WORKER


def _forget_factor_worker():
    """A forked child inherits the executor but not its thread, so its first submit would wait forever."""
    global _FACTOR_WORKER
    _FACTOR_WORKER = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_factor_worker)


_FACTOR_CACHE: "_FactorCache" = _FactorCache()
_FACTOR_CACHE_MAX = 8
#: Content keys (16-byte digests) remembered between a first factorization and the operator's return.
_FACTOR_SEEN_MAX = 256

#: Whether a host factorization built now may be KEPT in :data:`_FACTOR_CACHE`, read when
#: :func:`host_lu_solve` is traced with ``reuse=None`` (the default). A Newton driver traces its forward
#: steps inside :func:`factorizations_not_kept`: its tangent changes every step, so a kept factorization is
#: never hit again and only holds memory -- up to ``_FACTOR_CACHE_MAX`` full factorizations. Measured on a
#: 28,675-DOF coupled flow problem: RSS grew 0.3 GB per Newton step with caching and stayed at 3.0 GB
#: without; at 44,313 DOFs the cached solve peaked at 38.9 GB.
_KEEP_FACTORIZATIONS: contextvars.ContextVar[bool] = contextvars.ContextVar("jno_keep_factorizations", default=True)


@contextlib.contextmanager
def factorizations_not_kept():
    """Trace the solves inside with ``reuse=False`` unless they asked for ``reuse=True`` explicitly."""
    token = _KEEP_FACTORIZATIONS.set(False)
    try:
        yield
    finally:
        _KEEP_FACTORIZATIONS.reset(token)


#: cuDSS solvers, keyed on the operator's **SPARSITY** rather than its full content.
#:
#: This is the difference that makes cuDSS worth having, and it is why this cache is separate from
#: :data:`_FACTOR_CACHE`. A cuDSS solver owns two things: a *symbolic plan* (reordering + symbolic
#: factorization), which depends only on the sparsity pattern, and a *numeric factorization*, which
#: depends on the values. A Newton loop changes the values every iteration and holds the pattern
#: fixed -- so keying on the pattern lets the expensive plan survive and only the numeric phase
#: repeat. Measured on lap3d 40^3 (n=64,000, RTX 3070, fp64): a full solve is 564 ms, a subsequent
#: Newton step reusing the plan is **192 ms**, against scipy SuperLU's 12,395 ms -- 64.7x per step,
#: with ONE plan serving six solves. This is precisely the case :func:`host_lu_solve` documents that
#: it cannot help.
#:
#: Each entry additionally remembers the value hash, so an operator that repeats EXACTLY (a
#: constant-operator transient) skips the numeric factorization too and goes straight to the solve.
#:
#: Bounded small and evicted with ``solver.free()``: an entry pins a GPU copy of the matrix *and* its
#: factors, which are the largest objects in the solve (fill-in measured 69x-218x the operator's nnz
#: at lap3d 20^3-40^3), so an unbounded cache would exhaust device memory. Verified: 10 distinct
#: matrices leave 4 live and 6 evicted, and clearing returns the pool to its baseline exactly.
_CUDSS_CACHE: "OrderedDict[tuple, Any]" = OrderedDict()
_CUDSS_CACHE_MAX = 4

#: MKL PARDISO solvers, keyed on the operator's SPARSITY -- the same idea as :data:`_CUDSS_CACHE`,
#: because PARDISO splits into the same phases: 11 (symbolic analysis, sparsity only), 22 (numeric
#: factorization, values), 33 (solve). Driving those phases directly is the entire point: pypardiso's
#: own reuse is keyed on the WHOLE matrix, so a Newton step whose values changed would redo the
#: analysis, exactly the gap :func:`host_lu_solve` has.
#:
#: Measured on this machine (20 cores, MKL chose 14 threads) against single-threaded scipy SuperLU:
#: lap3d 50^3 (n=125,000) factorization **298 ms vs 65,212 ms**, and a Newton re-factorization
#: reusing the analysis is **296 ms -- 220x**. For comparison cuDSS on the same problem factors in
#: 576 ms and re-factors at 115x, so PARDISO is the faster FACTORIZATION; cuDSS keeps the faster
#: repeated SOLVE (3.5 ms against 40 ms), which is what makes the two complementary rather than
#: redundant.
#:
#: Unlike cuDSS there is **no transpose entry**: PARDISO solves ``A^T x = b`` from the SAME
#: factorization via ``iparm[12] = 2`` (verified to 2e-16), so the adjoint pass costs a solve rather
#: than a whole second factorization.
_PARDISO_CACHE: "OrderedDict[tuple, Any]" = OrderedDict()
_PARDISO_CACHE_MAX = 4
# The matrix TYPE each pattern was last solved as, so a lookup tries that plan first (see `_typed_lookup`).
_CUDSS_LAST_KIND: dict = {}
_PARDISO_LAST_KIND: dict = {}


def _typed_lookup(cache, last_kind, skey, dhash, data):
    """``(entry | None, data)`` for a factorization cache keyed by ``(pattern key, matrix type)``.

    The type (symmetric or general) is detected from the values and baked into the symbolic analysis, so
    each type keeps its own plan: values that switch type on one pattern (a Navier-Stokes tangent that is
    the symmetric Stokes matrix at u = 0 and unsymmetric afterwards) reuse both plans instead of redoing the
    analysis on every switch. The plan the pattern last used is tried first, and the type is only
    re-detected when the values changed, so a repeated solve still costs no detection. ``data`` comes back
    in the form the returned entry's type needs (symmetrized for a symmetric plan)."""
    kind = last_kind.get(skey)
    entry = cache.get((skey, kind)) if kind is not None else None
    if entry is not None and entry["dhash"] != dhash:
        kind_now, data = _symmetrized_kind_and_values(data, entry["order"], entry["orderT"], entry["pat"])
        if kind_now != entry["kind"]:
            entry = cache.get((skey, kind_now))
    return entry, data


def matrix_diagonal(A):
    """Diagonal of ``A`` as a 1-D array, for a BCOO or dense operator (cheap: ``O(nnz)`` for BCOO)."""
    if hasattr(A, "indices"):  # BCOO
        idx = A.indices
        on_diag = idx[:, 0] == idx[:, 1]
        return jnp.zeros(A.shape[0], A.data.dtype).at[idx[:, 0]].add(jnp.where(on_diag, A.data, 0.0))
    if getattr(A, "matrix_free", False):  # an unstored operator (``jno.fem(matrix_free=True)``) knows its diagonal
        return jnp.asarray(A.diag())
    return jnp.diagonal(jnp.asarray(A))


def sparse_matvec(A, *, transpose: bool = False, padded=None):
    """``v -> A @ v`` (or ``A^T @ v``) with the BCOO index work done ONCE, for use inside a solver loop.

    The storage it applies is chosen per operator by :mod:`jno.utils.solver.matvec_format`: cuSPARSE
    CSR or the split COO below, whichever MEASURES faster on this device for this operator (override:
    ``jno.setup(matvec_format=...)``). The COO side:

    ``BCOO @ v`` is not only a gather and a scatter-add: each call first splits ``indices`` into its
    row and column arrays, wraps negative indices and bounds-checks them -- a separate kernel as large
    as the operator. XLA does not hoist that kernel out of a ``while_loop``, so an iterative solve pays
    it on every matvec. Measured in a fixed-iteration CG loop (RTX 3070, JAX 0.10.2, float64, 1M-row
    2-D P1 pattern): it is 150-210 us of an 844 us iteration. Splitting once here and applying
    ``zeros.at[rows].add(data * v[cols])`` gives 630 -> 352 us per matvec and 844 -> 565 us per CG
    iteration, within 7 % of cuSPARSE CSR (526 us) while keeping ``vmap``/``jacfwd`` (CSR's matvec has
    no batching rule).

    Call it OUTSIDE the loop and hand the returned closure to the solver: the split happens where this
    is called. The map is exactly BCOO's -- duplicates are summed, and out-of-bound (padding) triplets
    contribute nothing, because the gather fills with zero and the scatter drops. It is reverse- and
    forward-mode differentiable in both ``A.data`` and ``v`` and batches under ``vmap``.

    ``padded``: whether ``A`` has out-of-bound entries, for a caller that knows (see ``matvec_format.has_padding``) while
    ``A``'s indices are traced; unknown, they have to be masked, which at the first solve is the largest temporary there is.

    Only a plain 2-D BCOO (``n_batch == n_dense == 0``) is rewritten; anything else -- a dense array, a
    batched BCOO, a jNO ``LinearOperator`` -- falls back to its own ``@`` unchanged. Do not pass
    ``indices_are_sorted=True`` to the scatter here: XLA's sorted-scatter path measured 4-7x SLOWER.
    """
    if not _plain_bcoo(A):
        if transpose:
            return lambda v: v @ A if jnp.ndim(v) == 1 else (v.T @ A).T
        return lambda v: A @ v
    from . import matvec_format

    if matvec_format.choose(A) == "csr":
        return matvec_format.csr_matvec(matvec_format.csr_parts(A, padded=padded), tuple(A.shape), transpose)
    return _split_coo_matvec(A, transpose)


def _split_coo_matvec(A, transpose: bool = False):
    """The COO side of :func:`sparse_matvec`: row/column split once, gather + scatter-add per product."""
    idx, data = A.indices, A.data
    out_idx, in_idx = (idx[:, 1], idx[:, 0]) if transpose else (idx[:, 0], idx[:, 1])
    n_out = A.shape[1] if transpose else A.shape[0]

    def mv(v):
        v = jnp.asarray(v)
        gathered = v.at[in_idx].get(mode="fill", fill_value=0)
        prod = data.reshape(data.shape + (1,) * (v.ndim - 1)) * gathered
        return jnp.zeros((n_out,) + v.shape[1:], prod.dtype).at[out_idx].add(prod, mode="drop")

    return mv


def _plain_bcoo(A) -> bool:
    try:
        import jax.experimental.sparse as jsp
    except ImportError:  # pragma: no cover - jax always ships it
        return False
    return isinstance(A, jsp.BCOO) and A.n_batch == 0 and A.n_dense == 0 and A.ndim == 2


def jacobi(A):
    """Diagonal (Jacobi) preconditioner ``M^{-1} x ~ x / diag(A)`` for an iterative solver.

    Zero / near-zero diagonals (e.g. the pressure block of a saddle-point system) are left **unscaled**,
    so it never produces ``inf`` / ``NaN``. Note Jacobi accelerates diagonally-dominant (elliptic)
    systems -- heat, elasticity -- but does **not** rescue indefinite saddle systems; use a direct
    solver (``sparse_lu_solve``) there.
    """
    d = matrix_diagonal(A)
    safe = jnp.where(jnp.abs(d) > 1e-30, d, 1.0)
    inv = 1.0 / safe
    return lambda x: inv * x


#: ``spsolve``'s singularity threshold, RELATIVE to the largest entry (the operator is divided by it first). The
#: default ``1e-6`` is an absolute pivot threshold of cuSolver's sparse QR: a stiff but nonsingular block (unit
#: Dirichlet rows beside stiffness entries scaled by a 1e-4 floor) was called "Singular matrix" on a GPU while the
#: CPU's LU factored it, and ``1e-12`` solved it. A truly singular block still yields a zero pivot, far below this.
_SPSOLVE_TOL = 1e-12


@jax.jit
def _sparse_lu_solve(A, b):
    """The triplets-to-CSR conversion and the ``spsolve`` itself, as ONE compiled program.

    Left uncompiled, this ran as ~43 separately compiled single-primitive programs -- the lexsort, the
    gathers, the ``searchsorted``, each its own XLA module. On a Morley (C1) problem, whose 4th-order
    system needs the sparse-direct path, that was **1520 ms of the 1751 ms first solve**: 87% of the
    solve spent compiling fragments of a conversion. It is not a Morley problem -- every
    ``jno.solve.lu()``, the 1-D default and every non-nodal solve goes through here.

    Module level and array-only, so ``jax.jit`` keys on shapes and hits across calls and across
    problems of the same size; under an enclosing trace it simply inlines.

    ``A`` and ``b`` are divided by ``max |A|`` first: on the GPU ``spsolve`` calls a pivot below its
    ``tol=1e-6`` singular, an ABSOLUTE threshold, so a form in SI units on millimetre cells (entries
    ~1e-12) was rejected as singular while the same form in other units solved. ``tol`` is a static
    parameter and cannot follow a traced scale; dividing makes it relative to the largest entry, which is
    what it was for an operator of order one. The solution is unchanged, and the scale is held constant
    for differentiation (``x`` does not depend on it).

    ``lax.custom_linear_solve``, as for the other backends: ``spsolve``'s own derivative rule solves again for the
    tangent's right-hand side and differentiates through both, so one reverse pass ran one extra solve in its forward
    pass and two in its backward pass, a whole factorisation each.
    """
    b = jnp.asarray(b).reshape(-1)
    n = b.shape[0]
    # static nse -> jit-safe; merges any repeated (i, j) entries. `remove_zeros=False`: by default an entry whose value is
    # 0 is dropped WITH its derivative, so a stored zero that varies (a right-angled P1 cell, a coefficient at 0) gave a
    # silently wrong gradient
    A = A.sum_duplicates(nse=A.nse, remove_zeros=False)
    idx = jax.lax.stop_gradient(A.indices)
    data0 = jax.lax.stop_gradient(A.data)
    scale = jnp.max(jnp.abs(data0), initial=0.0)
    scale = jnp.where(scale > 0.0, scale, 1.0)

    def _solve(first, second, rhs):
        order = jnp.lexsort((second, first))  # CSR ordering: by row, then column
        rows = first[order]
        indptr = jnp.searchsorted(rows, jnp.arange(n + 1, dtype=rows.dtype)).astype(jnp.int32)
        return spsolve(
            data0[order] / scale,
            second[order].astype(jnp.int32),
            indptr,
            rhs / scale.astype(rhs.dtype),
            tol=_SPSOLVE_TOL,
        )

    return jax.lax.custom_linear_solve(
        lambda x: A @ x,
        b,
        lambda _matvec, rhs: _solve(idx[:, 0], idx[:, 1], rhs),
        transpose_solve=lambda _matvec, rhs: _solve(idx[:, 1], idx[:, 0], rhs),
    )


def sparse_lu_solve(A, b):
    """Differentiable sparse-direct solve ``A x = b`` via JAX's ``spsolve`` (cuSolver GPU / native CPU).

    ``A`` is a BCOO (or dense) operator. ``jit``-compatible and reverse-mode differentiable in both
    ``A``'s stored values and ``b`` -- no external dependency, no hand-written factorisation. Returns a
    solution containing ``NaN`` (rather than raising) for a singular ``A``; wrap it in a residual check
    if you need a hard failure. Drop-in for the ``(A, b) -> u`` solver contract of ``fem.solve``.

    The densification of a non-sparse ``A`` stays out here: it needs a concrete ``nse``, so it cannot
    live inside the compiled body (see :func:`_sparse_lu_solve`).
    """
    import jax.experimental.sparse as jsp

    if not (hasattr(A, "indices") and hasattr(A, "sum_duplicates")):
        A = jsp.BCOO.fromdense(jnp.asarray(A))
    try:
        x = _sparse_lu_solve(A, b)
        if not isinstance(x, jax.core.Tracer):
            jax.block_until_ready(x)  # dispatch is asynchronous: the device's refusal surfaces here, not at the caller
        return x
    except jax.errors.JaxRuntimeError as e:
        if "Singular matrix" not in str(e):
            raise
        raise RuntimeError(
            f"jno: the sparse direct solve (backend 'device': JAX spsolve, a sparse QR on a GPU) reports a singular "
            f"{A.shape[0]} x {A.shape[0]} matrix. After scaling to its largest entry no pivot is above "
            f"{_SPSOLVE_TOL:g}, so the operator is singular or numerically so (a missing boundary condition or "
            "gauge, a zero row, a mesh with an unconnected node). If it should be nonsingular, factor it elsewhere: "
            "linear=jno.solve.lu(backend='host') (CPU SuperLU), 'pardiso' (CPU) or, in float64 on a GPU, 'cudss'. "
            f"Original error: {e}"
        ) from e


_CUDSS_PIN = "nvidia-cudss-cu12>=0.8,<0.9"  # what nvmath-python 1.0.x asks for (`nvidia-cudss-cu12==0.8.*`)


@functools.lru_cache(maxsize=1)
def _cudss_version_problem() -> str | None:
    """Why the installed cuDSS cannot be used by the installed nvmath-python, or ``None`` if it can.

    nvmath-python binds ONE cuDSS minor version and refuses any other at its first solve ("nvmath-python requires
    cuDSS version 0.8, while you have cuDSS version 1.0"), whereas a fresh install of the unpinned ``nvidia-cudss-cu12``
    resolves to the newest. nvmath's own check is run here, at selection, so the mismatch is found before a solve and
    named with the versions and the pin that works. A nvmath-python without that private hook is taken as compatible
    (its own error then stays the one at the first solve)."""
    try:
        import importlib
        from importlib.metadata import PackageNotFoundError, version

        # by module path: `nvmath.sparse.advanced.direct_solver` as an attribute is the function of that name
        direct_solver = importlib.import_module("nvmath.sparse.advanced.direct_solver")
    except Exception:
        return None
    check = getattr(direct_solver, "_check_cudss_version", None)
    if check is None:
        return None
    try:
        check()
    except RuntimeError as err:  # "nvmath-python requires cuDSS version 0.8, while you have cuDSS version 1.0."
        found = {}
        for dist in ("nvidia-cudss-cu12", "nvidia-cudss-cu13", "nvmath-python"):
            try:
                found[dist] = version(dist)
            except PackageNotFoundError:
                pass
        installed = ", ".join(f"{k} {v}" for k, v in found.items()) or "versions not found"
        return (
            f"{err} Installed: {installed}. jNO's cuDSS backend goes through nvmath-python, so the two must agree: "
            f"install `{_CUDSS_PIN}` (nvmath-python's own requirement), or use backend='pardiso' / 'host'."
        )
    except Exception:  # the check could not run (library not loadable): leave it to the solve's own error
        return None
    return None


def _cudss_available() -> bool:
    """True when the optional cuDSS stack (nvmath-python + cuDSS + a GPU array library) imports AND its versions
    agree (see :func:`_cudss_version_problem`). A version mismatch is warned about, by name, and reads as
    unavailable: the default backend then falls back to ``device`` instead of failing at its first solve."""
    try:
        import cupy  # noqa: F401
        import nvmath.sparse.advanced  # noqa: F401
    except Exception:
        return False
    problem = _cudss_version_problem()
    if problem is not None:
        warnings.warn(f"cuDSS is installed but unusable, so it is not selected: {problem}", RuntimeWarning, stacklevel=2)
        return False
    return True


def _cudss_sym_perms(rows, cols):
    """Orderings of the COO entries by ``(row, col)`` and by ``(col, row)``, plus whether they MATCH.

    If they match, entry ``k`` of the first ordering and entry ``k`` of the second are the transposed
    pair ``(i,j)`` / ``(j,i)`` -- so comparing the two permuted value arrays is the whole symmetry
    test. Both permutations are properties of the SPARSITY, so they are computed once per plan and
    cached; re-testing a Newton step's new values then costs a gather and a compare (measured 1.7 ms
    at 438k nonzeros, against a 125 ms factorization) instead of two sorts (18 ms).
    """
    import numpy as _np

    order = _np.lexsort((cols, rows))
    orderT = _np.lexsort((rows, cols))
    pat = _np.array_equal(rows[order], cols[orderT]) and _np.array_equal(cols[order], rows[orderT])
    return order, orderT, pat


def _cudss_matrix_kind(values, order, orderT, pat) -> str:
    """``"symmetric"`` / ``"hermitian"`` / ``"general"`` -- which factorization cuDSS may use.

    Worth detecting: ``SYMMETRIC`` (LDL^T) measured 1.41x faster than general LU with **1.38x less
    peak device memory** on lap3d 40^3, and memory is what bounds a sparse direct solve in 3-D.

    Tested by EXACT (bitwise) equality on purpose. A symmetric factorization reads one triangle, so
    accepting a matrix that is symmetric only to ~1e-15 would quietly factor ``(A+Aᵀ)/2`` instead of
    ``A`` -- an error of order ``cond(A) * 1e-15``, negligible on a well-conditioned system and ~1e-4
    at cond 1e11. Falling back to general LU costs 1.41x; a quietly different answer on an
    ill-conditioned system is not a trade jNO makes.

    **SPD is never inferred.** It requires definiteness, which no cheap test establishes, and guessing
    it wrong returns NaN (measured on an indefinite saddle). ``SYMMETRIC`` is valid for ANY symmetric
    matrix -- indefinite Stokes/Biot saddles included -- and captures 1.41x of SPD's 1.74x while
    saving the same memory, so the safe inference gets essentially all of the win.
    """
    import numpy as _np

    if not pat:
        return "general"
    lower, upper = values[order], values[orderT]
    if _np.array_equal(lower, upper):
        return "symmetric"
    if _np.iscomplexobj(values) and _np.array_equal(lower, _np.conj(upper)):
        return "hermitian"
    return "general"


#: How far from bitwise symmetric a matrix may be and still be treated as symmetric, in units of
#: machine epsilon relative to ``max|A|``. Measured on this repo's own assemblies: a vector elasticity
#: tangent lands at **0.29-0.50 ulps** (the element block contracts components in a different order for
#: ``(a,i),(b,j)`` than for ``(b,j),(a,i)``), while the weakest GENUINE asymmetry that can be
#: constructed -- an advection coefficient of 1e-12, physically meaningless beside the Laplacian -- is
#: **191 ulps**. The gate sits between two populations nearly three orders apart, not on a continuum.
_SYM_ULPS = 64.0


def _symmetrized_kind_and_values(values, order, orderT, pat):
    """``(kind, values)`` — the matrix type, and the values the factorization should actually use.

    An assembled tangent for a symmetric form is symmetric only up to **assembly round-off**, so a
    bitwise test rejects it and the matrix is factored as a general LU — throwing away LDLᵀ, which is
    1.41x faster with 1.38x less peak device memory on cuDSS and up to 1.9x on PARDISO. That is the
    common case, not a corner: every vector or coupled FEM tangent is in it.

    When the two triangles agree to within :data:`_SYM_ULPS`, this averages them. That is a bounded
    correction rather than a guess:

    * the perturbation is ``||A - Aᵀ||/2``, i.e. at most ``(_SYM_ULPS/2)·eps·max|A|`` — the same order
      as the round-off already in ``A``, so it adds no error the assembly had not already made. For an
      operator that genuinely IS symmetric, ``(A + Aᵀ)/2`` is strictly the *better* estimate: it
      averages two round-off-perturbed measurements of the same number.
    * the margin is large and was measured, not assumed (see :data:`_SYM_ULPS`).

    Anything outside the gate is left strictly alone — a genuinely non-symmetric operator is never
    averaged, which is the failure this must not have. This deliberately relaxes the *bitwise* test
    :func:`_cudss_matrix_kind` still applies on its own; that stricter rule was written to stop a
    backend silently factoring ``(A+Aᵀ)/2`` for a matrix whose asymmetry might be meaningful, and the
    gate here is three orders tighter than the regime it was guarding against.
    """
    import numpy as _np

    if not pat:
        return "general", values
    lower, upper = values[order], values[orderT]
    if _np.array_equal(lower, upper):
        return "symmetric", values  # already bitwise: nothing to do
    if _np.iscomplexobj(values) and _np.array_equal(lower, _np.conj(upper)):
        return "hermitian", values
    scale = float(_np.abs(values).max()) if values.size else 0.0
    if scale == 0.0:
        return "symmetric", values
    gap = float(_np.abs(lower - upper).max())
    if gap > _SYM_ULPS * float(_np.finfo(values.real.dtype).eps) * scale:
        return "general", values
    sym = values.copy()
    avg = 0.5 * (lower + upper)  # float addition is commutative, so this IS bitwise symmetric
    sym[order] = avg
    sym[orderT] = avg
    return "symmetric", sym


# A perturbed factorization raises two separate questions and they need separate numbers.
#
# _SINGULAR_REL answers "is this operator rank deficient?". A genuinely unconstrained mode leaves the
# residual at O(1) after refinement -- measured 1.0 for cuDSS and 0.5 for PARDISO on rank-deficient
# matrices -- because the correction lives in the null space and never reduces it. Anything above this
# is rank deficiency; anything far below it is arithmetic.
#
# _REFINE_TARGET is the accuracy refinement aims for, and _CLEAN_REL the level below which a recovered
# factorization is considered clean. Falling between _CLEAN_REL and _SINGULAR_REL is REPORTED, not
# fatal: the callers here are a Newton step and a Krylov preconditioner, and an inexact linear solve
# makes those take another iteration rather than return a wrong answer -- each has its own convergence
# test on the quantity that actually matters. The old code used a single 1e-6 for both questions, so a
# 165k saddle whose refinement landed at 1.4e-6 -- four orders clear of the singular signature, and a
# perfectly usable inexact-Newton step -- was rejected as SINGULAR.
_SINGULAR_REL = 1e-4

#: What to check when a direct factorization finds the operator singular -- one text for every backend.
SINGULAR_HINTS = (
    "Check for an unconstrained mode (a pure-Neumann problem with no gauge term, a floating region, or a "
    "saddle system whose constraint block has an empty row), or a mixed formulation whose field spaces "
    "are not compatible (not inf-sup stable), which leaves a whole family of modes undetermined."
)

#: What host SuperLU (scipy) says when it cannot factorize: an internal ABORT on a rank-deficient panel
#: (``failed to factorize matrix at line ... dpanel_bmod.c``, preceded by BLAS "illegal value" lines
#: printed from C) or, from ``splu``, ``Factor is exactly singular``.
_SUPERLU_FAILURES = ("failed to factorize matrix", "Factor is exactly singular")

#: The fixed phrase every SuperLU singular error below carries, so a caller can recognise it after JAX
#: has wrapped it into a callback error.
SUPERLU_SINGULAR_PHRASE = "singular / structurally rank-deficient operator"


def superlu_singular_message(shape, detail, *, known_size=True):
    """The named error for a host SuperLU factorization that failed: what happened, the size, the hints.

    ``known_size=False`` when the size is the caller's best knowledge (the system ``fem.solve`` solves)
    rather than the factorized matrix itself, which JAX's own ``spsolve`` callback does not report."""
    what = (
        f"the {shape[0]}x{shape[1]} operator"
        if known_size
        else f"the operator (the solved system is {shape[0]}x{shape[1]})"
    )
    return (
        f"host SuperLU could not factorize {what}: a {SUPERLU_SINGULAR_PHRASE} (SuperLU said: "
        f"{detail.strip()!r}). The sparse-direct solve has no answer to give. {SINGULAR_HINTS}"
    )


def superlu_failure_detail(text: str):
    """The SuperLU failure line inside ``text`` (an exception message, possibly a JAX-wrapped callback
    traceback), or ``None`` when ``text`` is not a SuperLU factorization failure.

    Only SuperLU's OWN message counts -- a line that starts with it, after any ``RuntimeError:`` prefix.
    A jNO error that quotes it (``jno.precond.ilu`` names the empty rows behind "Factor is exactly
    singular") is already more specific than this one and must not be replaced by it."""
    for line in reversed(str(text).splitlines()):
        msg = line.split("RuntimeError:", 1)[-1].strip()
        if msg.startswith(_SUPERLU_FAILURES):
            return msg
    return None


_CLEAN_REL = 1e-8
_REFINE_TARGET = 1e-10
_REFINE_MAX = 50  # a backstop; the contraction test below is what decides
#: Target of the refinement after a SINGLE-precision factorization (`jno.solve.lu(float32=True)`): the f64 answer,
#: not the 1e-10 that suffices to repair a replaced pivot. Where round-off floors the residual above it, refinement
#: stops at the floor (the non-contraction test), one step later.
_REFINE_TARGET_F32 = 1e-14
_warned_f32_fallback = False
_warned_perturbed = False


def _cudss_refine(solver, Ag, bg, x, b, cp, _max_steps=None, target=_REFINE_TARGET):
    """Fixed-precision iterative refinement against the TRUE matrix. Returns ``(x, rel, stalled)``.

    Wilkinson's classical scheme (Rounding Errors in Algebraic Processes, 1963, ch. 3; also Higham,
    Accuracy and Stability of Numerical Algorithms, 2nd ed., ch. 12): the residual ``r = b - A x`` is
    formed with the matrix actually asked for, the correction solves against the (possibly
    pivot-perturbed) factorization, and each step contracts the error by ~||A - LU||/||A||. This is
    exactly what the cuDSS documentation prescribes after pivot replacement: the perturbed
    factorization is a fine preconditioner one or two steps away from the unperturbed answer.

    Stops early the moment the residual fails to contract -- on a genuinely singular operator the
    correction lives in the null space and iterating further is pure waste. That is reported as
    ``stalled``: it separates "this operator has a null space" from "the step budget ran out while
    still converging", which the residual alone cannot say and which the caller must not confuse.
    ``bg`` is the
    solver's bound operand buffer; it is left holding the LAST residual pushed through it, so callers
    needing the original rhs must rebind afterwards. ``b`` may alias ``bg`` (the check-time probe
    does): the right-hand side is copied before the buffer is first overwritten.

    The same loop is **mixed-precision** refinement (LU-IR; Carson & Higham, SIAM J. Sci. Comput. 40, 2018)
    when ``solver`` holds a single-precision factorization: ``Ag``, ``x`` and ``b`` are double, ``bg`` is the
    solver's single-precision buffer, so the residual is formed in double and only the correction solve runs in
    single. ``target`` is then the double-precision one (:data:`_REFINE_TARGET_F32`).
    """
    denom = float(cp.linalg.norm(b))
    denom = denom if denom > 0.0 else 1.0
    rel = float(cp.linalg.norm(Ag @ x - b) / denom)
    b0 = None  # the rhs is only copied if refinement actually runs; the probe path stays SpMV-only
    stalled = False
    # The budget is a backstop, not the decision-maker -- the non-contraction break below is what
    # separates recoverable from singular. Measured on a 64k Taylor-Hood saddle with 16 replaced
    # pivots: still contracting at 3 steps (8.7e-6 -> 1.7e-6), through the gate by 8. It was set to 8,
    # which made it the decision-maker on a larger, worse-scaled operator: a 165k saddle with 434
    # replaced pivots was still contracting when the loop ran out and was then reported as singular.
    for _ in range(_REFINE_MAX if _max_steps is None else _max_steps):
        if rel <= target:
            break
        if b0 is None:
            b0 = b.copy()
        bg[...] = b0 - Ag @ x
        solver.reset_operands(b=bg)
        x = x + solver.solve().astype(x.dtype)
        new = float(cp.linalg.norm(Ag @ x - b0) / denom)
        if new >= rel:
            rel = new
            stalled = True  # not contracting: the factorization is not a usable preconditioner here
            break
        rel = new
    if b0 is not None:
        bg[...] = b0
    return x, rel, stalled


def _cudss_check_factorization(solver, Ag, bg, cp, shape):
    """Raise if cuDSS silently factored a singular operator.

    cuDSS does NOT report singularity through an exception, and -- unlike ``spsolve``, which returns
    ``NaN`` -- it returns a FINITE, plausible-looking vector. Measured on ``diag(1, 2, 0, 4)``: it
    returns ``1e+13`` in the null component with relative residual 1.0 and ``info == 0``. A wrong
    number that looks right is the worst failure mode jNO can have, so this path checks.

    ``npivots`` is the signal: it counts pivots cuDSS had to REPLACE, so a nonzero value means the
    factorization is of a perturbed matrix, not the one asked for. Measured 0 on lap3d 30^3, on an
    indefinite Stokes-shaped saddle, and on a cond-1e11 system -- i.e. it does not fire on
    merely-hard problems -- and 1 on both a zero-pivot and a rank-deficient matrix.

    The residual is only computed WHEN ``npivots`` fires, so the common path pays a host-side
    attribute read and no SpMV. A perturbed pivot that still yields a good answer passes.

    Returns ``False`` for a clean factorization, ``True`` for a perturbed one whose answer is
    recoverable -- the solve path must then run :func:`_cudss_refine` on every solve, because the
    factorization is of a perturbed matrix and each raw solve carries an O(rel) error -- and raises
    only for a residual in the SINGULAR regime (:data:`_SINGULAR_REL`), which is what an unconstrained
    mode leaves behind. A residual between :data:`_CLEAN_REL` and that is reported once and accepted:
    it is a badly scaled operator, not a rank-deficient one.
    """
    global _warned_perturbed
    try:
        npivots = int(solver.factorization_info.npivots)
    except Exception:  # an older cuDSS that does not expose it -- do not fail the solve over this
        return False
    if npivots == 0:
        return False
    x = solver.solve()
    x, rel, stalled = _cudss_refine(solver, Ag, bg, x, bg, cp)
    solver.reset_operands(b=bg)  # leave the operand bound to the caller's rhs buffer
    if rel > _SINGULAR_REL:
        why = (
            "refinement STALLED -- the correction stopped reducing the residual, which is exactly what "
            "an unconstrained mode looks like"
            if stalled
            else f"refinement was still converging after {_REFINE_MAX} steps and could not get there"
        )
        raise RuntimeError(
            f"cuDSS factorized a SINGULAR operator ({shape[0]}x{shape[1]}): it replaced {npivots} "
            f"pivot(s) and {why}, leaving relative residual {rel:.2e}. cuDSS reports this through "
            f"neither an exception nor a NaN, so jNO checks it -- the returned vector would have been "
            f"finite and wrong. {SINGULAR_HINTS}"
        )
    if rel > _CLEAN_REL and not _warned_perturbed:
        _warned_perturbed = True
        warnings.warn(
            f"cuDSS replaced {npivots} pivot(s) on a {shape[0]}x{shape[1]} operator and iterative "
            f"refinement settled at relative residual {rel:.2e}, short of {_CLEAN_REL:.0e}. The "
            f"operator is badly scaled rather than singular, so every solve against this "
            f"factorization is refined and the answer is good to that residual -- an inexact step for "
            f"a Newton or Krylov caller, which its own convergence test still has to pass. Rescaling "
            f"the worst-conditioned block (a stiff penalty term is the usual source) removes it.",
            RuntimeWarning,
            stacklevel=2,
        )
    return True


def _cudss_host_solve(data, indices, rhs, shape, transpose, float32=False):
    """One cuDSS solve, with the plan/factorization cache described on :data:`_CUDSS_CACHE`.

    ``float32``: factor a single-precision copy (float32, or complex64) and refine every answer against the
    double matrix to :data:`_REFINE_TARGET_F32` (:func:`_cudss_refine`). A factorization whose refinement cannot
    get below :data:`_CLEAN_REL` is replaced by a double one for this pattern, with one warning.

    Runs inside a ``pure_callback``, so it sees concrete numpy arrays. The transpose direction is
    obtained by swapping the COO row/column arrays -- cuDSS exposes no ``trans`` flag on ``solve``
    (unlike SuperLU), so the adjoint gets its own plan and factorization under its own cache key.
    """
    import hashlib

    import cupy as cp
    import cupyx.scipy.sparse as csp
    import numpy as _np
    import nvmath.sparse.advanced as nsa
    import scipy.sparse as _sp

    def _h(*arrs):
        d = hashlib.blake2b(digest_size=16)
        for a in arrs:
            a = _np.ascontiguousarray(a)
            d.update(_np.asarray(a.shape, dtype=_np.int64).view(_np.uint8))
            d.update(a.view(_np.uint8))
        return d.digest()

    _KIND = {
        "symmetric": nsa.DirectSolverMatrixType.SYMMETRIC,
        "hermitian": nsa.DirectSolverMatrixType.HERMITIAN,
        "general": nsa.DirectSolverMatrixType.GENERAL,
    }

    def _to_device_rhs(r):
        # cuDSS requires a COL-MAJOR multi-RHS block and raises on a C-ordered one.
        return cp.asfortranarray(cp.asarray(r)) if r.ndim > 1 else cp.asarray(r)

    if _np.ndim(rhs) == 2 and rhs.shape[1] == 1:  # one column: the plan of a vector, whose device arrays are (n,)
        return _cudss_host_solve(data, indices, _np.asarray(rhs)[:, 0], shape, transpose, float32)[:, None]
    data = _np.ascontiguousarray(data)
    idx = _np.ascontiguousarray(_np.asarray(indices))
    rhs = _np.ascontiguousarray(rhs)
    rows, cols = (idx[:, 1], idx[:, 0]) if transpose else (idx[:, 0], idx[:, 1])
    nrhs = 1 if rhs.ndim == 1 else int(rhs.shape[1])

    # nrhs is in the key because a cuDSS solver is planned against a specific operand shape; a Newton
    # loop is always 1 and an eigen block always m, so this does not fragment the cache in practice.
    # single precision only where the values are double: on float32/complex64 data the flag changes nothing
    lo = (_np.complex64 if _np.iscomplexobj(data) else _np.float32) if float32 and data.dtype.itemsize >= 8 else None
    skey = (_h(rows, cols), shape, data.dtype.str, bool(transpose), nrhs, lo is not None)
    dhash = _h(data)  # the VALUES: what a numeric factorization depends on
    # The values can change the matrix TYPE (a Newton tangent that starts symmetric need not stay so), and
    # the type is baked into the plan: one plan per type, see `_typed_lookup`.
    entry, data = _typed_lookup(_CUDSS_CACHE, _CUDSS_LAST_KIND, skey, dhash, data)

    if entry is None:
        order, orderT, pat = _cudss_sym_perms(rows, cols)
        kind, data = _symmetrized_kind_and_values(data, order, orderT, pat)
        mtype = _KIND[kind]
        csr = _sp.coo_matrix((data, (rows, cols)), shape=shape).tocsr()
        csr.sum_duplicates()
        Ag = csp.csr_matrix(csr)
        As = Ag.astype(lo) if lo is not None else None  # the single-precision copy cuDSS factors; Ag stays for residuals
        bg = _to_device_rhs(rhs).astype(lo if lo is not None else rhs.dtype)
        opts = {"sparse_system_type": mtype, "sparse_system_view": nsa.DirectSolverMatrixViewType.FULL}
        solver = nsa.DirectSolver(Ag if As is None else As, bg, options=opts)
        solver.plan()
        solver.factorize()
        try:
            # a single factorization is always refined (_cudss_mixed_solve), and one it cannot refine is replaced by a
            # double one, which gets this check: judging the single factor here would call ill-conditioned singular
            perturbed = False if As is not None else _cudss_check_factorization(solver, Ag, bg, cp, shape)
        except Exception:
            solver.free()  # never cached, so nothing else will ever free it
            raise
        _CUDSS_CACHE[(skey, kind)] = entry = {
            "solver": solver,
            "Ag": Ag,
            "As": As,
            "opts": opts,
            "bg": bg,
            "perturbed": perturbed,
            "dhash": dhash,
            "rows": rows,
            "cols": cols,
            "order": order,
            "orderT": orderT,
            "pat": pat,
            "kind": kind,
        }
        while len(_CUDSS_CACHE) > _CUDSS_CACHE_MAX:
            _, old = _CUDSS_CACHE.popitem(last=False)
            old["solver"].free()  # WITHOUT this an evicted factorization leaks device memory
    else:
        _CUDSS_CACHE.move_to_end((skey, entry["kind"]))
        if entry["dhash"] != dhash:
            # same sparsity AND same type, new values -> refresh the CSR values IN PLACE and
            # re-factorize; the plan (the expensive half) survives. Getting this test wrong would
            # silently reuse a STALE factorization, so it hashes the values rather than trusting
            # the caller.
            csr = _sp.coo_matrix((data, (entry["rows"], entry["cols"])), shape=shape).tocsr()
            csr.sum_duplicates()
            entry["Ag"].data[:] = cp.asarray(csr.data)
            if entry["As"] is not None:
                entry["As"].data[:] = entry["Ag"].data.astype(entry["As"].dtype)
            entry["solver"].factorize()
            if entry["As"] is None:  # see the build above: a single factorization is judged by its refinement
                entry["perturbed"] = _cudss_check_factorization(entry["solver"], entry["Ag"], entry["bg"], cp, shape)
            entry["dhash"] = dhash

    _CUDSS_LAST_KIND[skey] = entry["kind"]
    if entry["As"] is not None:
        return _np.asarray(
            _cudss_mixed_solve(entry, _to_device_rhs(rhs), shape, cp, nsa).get().reshape(rhs.shape), dtype=rhs.dtype
        )
    entry["bg"][...] = _to_device_rhs(rhs)
    entry["solver"].reset_operands(b=entry["bg"])
    x = entry["solver"].solve()
    if entry["perturbed"]:
        # The factorization is of a PERTURBED matrix (see _cudss_check_factorization), so every raw
        # solve against it carries the relative error the check measured -- fine for a probe, not for a Newton
        # step that jNO's own guards will hold to a much tighter residual. Refinement makes each
        # answer exact-to-1e-10 at the cost of one SpMV per step, only on flagged factorizations.
        x, _, _ = _cudss_refine(entry["solver"], entry["Ag"], entry["bg"], x, entry["bg"], cp)
        entry["solver"].reset_operands(b=entry["bg"])
    out = cp.asnumpy(x)
    return _np.asarray(out.reshape(rhs.shape), dtype=rhs.dtype)


def _cudss_mixed_solve(entry, b, shape, cp, nsa):
    """Solve against a cached SINGLE-precision factorization and refine in double (LU-IR). ``b`` is the double
    right-hand side on the device; returns the double answer there. Falls back to a double factorization of
    ``entry``'s matrix (kept for the pattern) when refinement does not get below :data:`_CLEAN_REL`."""
    global _warned_f32_fallback
    solver, Ag, bg = entry["solver"], entry["Ag"], entry["bg"]
    bg[...] = b
    solver.reset_operands(b=bg)
    x = solver.solve().astype(b.dtype)
    x, rel, _ = _cudss_refine(solver, Ag, bg, x, b, cp, target=_REFINE_TARGET_F32)
    solver.reset_operands(b=bg)
    if rel <= _CLEAN_REL:
        return x
    # The single-precision factor is not a usable preconditioner here (too ill-conditioned for float32):
    # factor in double instead, for this pattern from now on.
    if not _warned_f32_fallback:
        _warned_f32_fallback = True
        warnings.warn(
            f"jno.solve.lu(float32=True): refinement of the single-precision factorization of a "
            f"{shape[0]}x{shape[1]} operator stopped at relative residual {rel:.2e}, short of {_CLEAN_REL:.0e} -- "
            f"the operator is too ill-conditioned for float32. It is factored in float64 instead, from now on "
            f"for this sparsity pattern; float32=False saves the wasted single-precision factorization.",
            RuntimeWarning,
            stacklevel=2,
        )
    solver.free()
    bg = entry["bg"] = cp.asfortranarray(b.copy()) if b.ndim > 1 else b.copy()
    solver = entry["solver"] = nsa.DirectSolver(Ag, bg, options=entry["opts"])
    entry["As"] = None
    solver.plan()
    solver.factorize()
    entry["perturbed"] = _cudss_check_factorization(solver, Ag, bg, cp, shape)
    x = solver.solve()
    if entry["perturbed"]:
        x, _, _ = _cudss_refine(solver, Ag, bg, x, bg, cp)
        solver.reset_operands(b=bg)
    return x


def cudss_lu_solve(A, b, *, float32: bool = False):
    """Sparse-direct solve factored on the GPU by **NVIDIA cuDSS**, driven from the device.

    Same contract as :func:`sparse_lu_solve` -- ``(A, b) -> x``, jit-compatible, reverse-mode
    differentiable -- and the same ``pure_callback`` + ``lax.custom_linear_solve`` structure as
    :func:`host_lu_solve`. What differs is the cache: cuDSS separates the symbolic plan from the
    numeric factorization, so :data:`_CUDSS_CACHE` keys on the SPARSITY and a Newton loop re-uses the
    plan (measured 64.7x per step against scipy at n=64,000; see that cache's note for the full
    figures and for why cuSolver is not the comparison).

    Measured against host SuperLU on an RTX 3070 (fp64 at 1/64 rate -- i.e. the *unfavourable* card):
    factorization 3.4 ms vs 79.9 ms on a Taylor-Hood Stokes saddle, 576 ms vs 64,856 ms on lap3d
    50^3. It also factors systems cuSolver refuses outright (that same Stokes saddle returns
    "Singular matrix" there), and its residuals are consistently smaller.

    **Not a substitute for a preconditioner.** Fill-in still governs 3-D: measured 69x -> 141x -> 218x
    growth in nonzeros at lap3d 20^3/30^3/40^3. cuDSS moves the ceiling and makes device memory the
    binding constraint; it does not change the asymptotics.

    Two things happen automatically. A **block right-hand side** (``b`` of shape ``(n, k)``) is
    solved in one call -- 1.9x at k=4 to 5.5x at k=32 over the same factorization solved column by
    column. And the operator's **matrix type is detected**: an exactly symmetric operator is factored
    as ``SYMMETRIC`` (LDL^T) rather than general LU, measured 1.41x faster with 1.38x less peak device
    memory on lap3d 40^3. Symmetry is tested bitwise and SPD is never inferred -- see
    ``_cudss_matrix_kind`` for why both of those are deliberate.

    A **replaced pivot** does not immediately mean failure: cuDSS perturbs a pivot it cannot use and
    factorizes the perturbed matrix, so jNO runs fixed-precision **iterative refinement** against the
    true matrix (Wilkinson 1963, ch. 3; the remedy cuDSS's own documentation prescribes) -- a
    zero-leading-pivot but nonsingular operator is thereby solved exactly rather than refused, and
    every subsequent solve against a flagged factorization is refined to ~1e-10 relative residual at
    the cost of one SpMV per step. Only an operator refinement cannot recover (the residual stops
    contracting: a genuinely unconstrained mode) raises.

    **Under ``vmap`` it factors once**: a batch against one matrix (``jax.jacrev`` / ``jax.jacfwd``
    w.r.t. the right-hand side) arrives as ONE block right-hand side -- see
    :func:`_vmapped_direct_solve`.

    ``float32=True`` factors in single precision and refines each answer in double to the double answer
    (:func:`_cudss_mixed_solve`), the adjoint's transpose solves too: measured 2.2x (8k unknowns) to 6.0x (216k)
    faster per factorize + solve than double on lap3d, RTX 3070, in 1-2 refinement steps.

    Requires the optional stack (``nvmath-python``, ``cudss``, ``cupy``) and a GPU; raises a clear
    ``ImportError`` otherwise. The callback is forward-only (the ``custom_linear_solve`` firewall
    means it need not be differentiable itself).
    """
    import jax
    import jax.experimental.sparse as jsp

    if not _cudss_available():
        if (problem := _cudss_version_problem()) is not None:
            raise ImportError(f"jno.solve.lu(backend='cudss'): {problem}")
        raise ImportError(
            "jno.solve.lu(backend='cudss') needs the optional cuDSS stack. Install it with "
            "`pip install nvmath-python[cu12] cupy-cuda12x` (NVIDIA ships cuDSS as a wheel; no source "
            "build and no MPI is required), and note that it needs a CUDA GPU at run time. Use "
            "backend='host' for the CPU SuperLU path instead."
        )
    if not (hasattr(A, "indices") and hasattr(A, "sum_duplicates")):
        A = jsp.BCOO.fromdense(jnp.asarray(A))
    n = int(A.shape[0])
    shape = tuple(int(s) for s in A.shape)
    b = jnp.asarray(b)
    # A BLOCK right-hand side is solved in ONE cuDSS call rather than column by column: measured
    # 1.9x at 4 columns rising to 5.5x at 32 against the same factorization solved sequentially.
    # That is the shift-invert eigensolver's inner apply (see eigen._apply_C), which needs the k+guard
    # columns of a subspace-iteration block every sweep.
    bshape = (n,) if b.ndim == 1 else (n, int(b.shape[1]))

    # only an explicit choice changes the call, so what wraps or stubs _cudss_host_solve need not know the option
    kw = {"float32": True} if float32 else {}

    def _call(rhs, transpose):
        return jax.pure_callback(
            lambda d, i, r: _vmapped_direct_solve(
                lambda dd, ii, rr, tt: _cudss_host_solve(dd, ii, rr, shape, tt, **kw), d, i, r, len(bshape), transpose
            ),
            jax.ShapeDtypeStruct(bshape, rhs.dtype),
            A.data,
            A.indices,
            rhs,
            vmap_method="expand_dims",
        )

    return jax.lax.custom_linear_solve(
        lambda x: A @ x,
        b.reshape(bshape),
        lambda _matvec, rhs: _call(rhs, False),
        transpose_solve=lambda _matvec, rhs: _call(rhs, True),
    )


#: cuDSS LDL^T plans (device slots) for the in-program symmetric path, keyed on (owner, pattern, kind); each
#: entry a list, so a program that solves the same pattern twice gets a slot per solve (see `_ldl_plan`).
_LDL_PLANS: dict = {}


def _symmetric_pattern(rows, cols) -> bool:
    """True if the (row, col) set of a COO pattern equals its transpose (duplicates allowed)."""
    import numpy as np

    n = int(max(rows.max(initial=0), cols.max(initial=0))) + 1
    a = unique_values(rows.astype(np.int64) * n + cols)
    return bool(np.array_equal(a, unique_values(cols.astype(np.int64) * n + rows)))


def _symmetric_values(data, rows, cols, complex_n) -> bool:
    """True if the matrix (``R + jI`` read off a fused block when ``complex_n`` is set) equals its transpose
    to round-off. Concrete values only."""
    import numpy as np
    import scipy.sparse as sp

    v = np.asarray(data)
    if complex_n is None:
        M = sp.coo_matrix((v, (rows, cols))).tocsr()
    else:
        n = int(complex_n)
        tl, bl = (rows < n) & (cols < n), (rows >= n) & (cols < n)
        M = sp.coo_matrix(
            (
                np.concatenate([v[tl], 1j * v[bl]]),
                (np.concatenate([rows[tl], rows[bl] - n]), np.concatenate([cols[tl], cols[bl]])),
            ),
            shape=(n, n),
        ).tocsr()
    scale = abs(M).max() if M.nnz else 0.0
    return bool(M.nnz == 0 or abs(M - M.T).max() <= 1e-12 * scale)


def _current_trace(x):
    """The JAX trace a value belongs to (``None`` for a concrete array)."""
    return getattr(x, "_trace", None) if isinstance(x, jax.core.Tracer) else None


def _ldl_plan(owner, rows, cols, n, complex_values, trace, digests=None):
    """A cuDSS slot for this pattern. A slot holds ONE factorisation per program (the adjoint reuses it), so a
    second solve of the same pattern inside the same trace gets a slot of its own instead of overwriting the
    first one's factors between its forward and its adjoint (which would return a wrong gradient silently)."""
    import hashlib
    import weakref

    import numpy as np

    from . import cudss_sym as cs

    # `digests`: the owner's cache of this pattern's digest (per kind), so a pattern is hashed once per form, not per solve
    h = None if digests is None else digests.get(bool(complex_values))
    if h is None:
        h = hashlib.sha1(np.ascontiguousarray(rows).tobytes() + np.ascontiguousarray(cols).tobytes()).hexdigest()
        if digests is not None:
            digests[bool(complex_values)] = h
    key = (id(owner), h, int(n), bool(complex_values))
    pool = _LDL_PLANS.get(key)
    if pool is None:
        pool = _LDL_PLANS[key] = []
        if owner is not None:  # the plans go with their form: each slot holds the pattern and a values buffer on the device
            try:
                weakref.finalize(owner, _LDL_PLANS.pop, key, None)
            except TypeError:
                pass
    for entry in pool:
        last = entry["trace"]
        used_here = trace is not None and last is not None and last() is trace
        if not used_here:
            try:
                entry["trace"] = weakref.ref(trace) if trace is not None else None
            except TypeError:
                entry["trace"] = None
            return entry["plan"]
    with jax.ensure_compile_time_eval():  # the plan's index arrays are constants, never tracers of this trace
        plan = cs.plan(rows, cols, n, complex_values=complex_values)
    try:
        ref = weakref.ref(trace) if trace is not None else None
    except TypeError:
        ref = None
    pool.append({"plan": plan, "trace": ref})
    return plan


def release_idle_ldl() -> int:
    """Free the factors of every EXTRA cuDSS slot of the in-program LDL^T path; returns how many.

    A form keeps its first slot's factors: it is refactored in place by the next program, so its memory is
    reused, not grown. The extra slots exist because a program solved the same form more than once (each
    solve must keep its factors for its own adjoint); after that program their factors are dead weight, and
    they accumulate across programs of different structure (an evaluation, a gradient, a Jacobian) until the
    card runs out. Call between programs; jno.core does after each optimisation step and evaluation."""
    n = 0
    for pool in _LDL_PLANS.values():
        for entry in pool[1:]:
            entry["plan"].release()
            n += 1
    return n


def cudss_ldl_solve(A, b, context=None):
    """Symmetric (LDL^T) solve on cuDSS INSIDE the compiled program, or ``None`` where it does not apply.

    ``A x = b`` for a BCOO ``A`` whose pattern is symmetric, factored by :mod:`cudss_sym` (XLA custom calls:
    no host round trip, so ``jax.jit(jax.grad(...))`` runs assembly, factorisation, solve and adjoint on the
    GPU). A fused complex system -- the real-equivalent block ``[[R, -I], [I, R]]`` jNO builds for a complex
    form, flagged by ``context["complex_n"]`` -- is solved as the complex SYMMETRIC ``n x n`` matrix
    ``R + jI``: half the unknowns of the block, LDL^T instead of LU.

    Under a trace the pattern is not a concrete array, so it comes from ``context["pattern"]`` (the FEM's
    operator pattern, from one compiled evaluation); a mismatch in size raises. Symmetric VALUES cannot be
    checked under a trace: the residual of the block is (one matvec, :func:`residual_gate`), so an operator
    that is not symmetric raises instead of returning the solution of its symmetric part. ``None`` (no GPU
    extension, no pattern, a non-symmetric pattern) leaves the caller on its general path.
    """
    import numpy as np

    from . import cudss_sym as cs
    from .solver_api import residual_gate

    if not cs.available():
        return None
    ctx = context or {}
    if isinstance(A.indices, jax.core.Tracer):
        pat = ctx.get("pattern")
        if pat is None:
            return None
        if tuple(pat.shape) != tuple(A.indices.shape):
            raise RuntimeError(
                f"jno.solve.lu(backend='cudss'): the operator's pattern has {A.indices.shape[0]} entries under this "
                f"trace and {pat.shape[0]} in the FEM's compiled pattern; refusing to factor values against the "
                "wrong pattern."
            )
        idx = np.asarray(pat)
        digests = ctx.setdefault("_ldl_digests", {})  # this pattern's digest, computed once per form rather than per solve
    else:
        idx = np.asarray(
            A.indices
        )  # in its own order: a concrete operator may list the entries differently from the pattern
        digests = None
    rows, cols, m = idx[:, 0], idx[:, 1], int(A.shape[0])
    trace = _current_trace(A.data)
    b = jnp.asarray(b)
    b = b if b.ndim == 2 else b.reshape(-1)  # (m,) or a block (m, k): k right-hand sides on one factorisation
    cn = ctx.get("complex_n")
    if cn is not None and m == 2 * int(cn):
        n = int(cn)
        tl, bl = (rows < n) & (cols < n), (rows >= n) & (cols < n)
        if not (_symmetric_pattern(rows[tl], cols[tl]) and (not bl.any() or _symmetric_pattern(rows[bl] - n, cols[bl]))):
            return None
        if not isinstance(A.data, jax.core.Tracer) and not _symmetric_values(A.data, rows, cols, n):
            return None  # concrete values, not symmetric: the general LU path solves it
        plan = _ldl_plan(ctx.get("owner"), rows % n, cols % n, n, True, trace, digests)
        weight = jnp.asarray(np.where(tl, 1.0 + 0j, np.where(bl, 1j, 0j)))
        xc = cs.solve(plan, A.data * weight, b[:n] + 1j * b[n:])
        x = jnp.concatenate([xc.real, xc.imag])
    else:
        # The weak form can show the operator symmetric (`ctx["symmetric"]`, operator_key.symmetric_operator): then the
        # pattern and the values are not checked here, as under a trace they cannot be, and the residual gate below
        # still guards the solution. The two host checks took 0.6 s of a 3.3 s solve at 11 M entries.
        if not ctx.get("symmetric"):
            if not _symmetric_pattern(rows, cols):
                return None
            if not isinstance(A.data, jax.core.Tracer) and not _symmetric_values(A.data, rows, cols, None):
                return None
        plan = _ldl_plan(ctx.get("owner"), rows, cols, m, False, trace, digests)
        x = cs.solve(plan, A.data, b)
    x = residual_gate(lambda v: A @ v, b, x, "lu(backend='cudss') [LDL^T]", rtol=1e-6)
    if not isinstance(x, jax.core.Tracer):
        # An EAGER solve: nothing can come back for its factors (no adjoint, no refactorisation in place), so they
        # are freed now. Kept, every eagerly solved form held its factors for the rest of the process -- twelve
        # load cases of one operator held twelve factorisations (3.6 GB at 65 k complex unknowns).
        jax.block_until_ready(x)
        plan.release()
    return x


def _pardiso_available() -> bool:
    """True when pypardiso imports AND exposes the private phase hooks this backend drives."""
    try:
        from pypardiso import PyPardisoSolver
    except Exception:
        return False
    return all(hasattr(PyPardisoSolver, m) for m in ("_check_A", "_call_pardiso", "set_phase", "set_iparm"))


#: real/complex x general/symmetric/hermitian -> PARDISO ``mtype``. The symmetric entries are the
#: INDEFINITE ones (-2, -4) rather than the definite ones (2, 4) on purpose: they cost the same, they
#: cover indefinite saddles, and claiming definiteness that does not hold is a way to be wrong.
_PARDISO_MTYPE = {
    (False, "general"): 11,
    (False, "symmetric"): -2,
    (False, "hermitian"): -2,
    (True, "general"): 13,
    (True, "symmetric"): 6,
    (True, "hermitian"): -4,
}


def _pardiso_upper_with_diag(A, sp, np):
    """Upper triangle with the diagonal stored EXPLICITLY -- what PARDISO's symmetric modes require.

    The explicit diagonal is not a detail. A saddle system's constraint block sits entirely in the
    LOWER triangle, so its rows would come back empty and PARDISO would reject the matrix as
    structurally singular -- which is precisely the class of system (Stokes, Biot) this backend is
    most wanted for. Storing a zero diagonal keeps those rows present.
    """
    C = A.tocoo()
    keep = C.col >= C.row
    d = np.arange(A.shape[0])
    rows = np.concatenate([C.row[keep], d])
    cols = np.concatenate([C.col[keep], d])
    vals = np.concatenate([C.data[keep], np.zeros(A.shape[0], dtype=C.data.dtype)])
    return sp.coo_matrix((vals, (rows, cols)), shape=A.shape).tocsr()


def _pardiso_matrix(values, rows, cols, shape, mtype):
    """The CSR matrix PARDISO is handed for ``mtype``: the full matrix, or its upper triangle for a symmetric type."""
    import numpy as _np
    import scipy.sparse as _sp

    A = _sp.coo_matrix((values, (rows, cols)), shape=shape).tocsr()
    A.sum_duplicates()
    return _pardiso_upper_with_diag(A, _sp, _np) if mtype in _PARDISO_TRIANGLE_MTYPES else A


def _pardiso_new_entry(data, rows, cols, shape, b, dhash):
    """Detect the matrix type, analyse (phase 11) and factor (phase 22) once: ``(kind, data, entry)``, where
    ``entry`` is what :func:`_pardiso_host_solve` caches and :class:`FactorOnce` keeps."""
    import numpy as _np
    from pypardiso import PyPardisoSolver

    order, orderT, pat = _cudss_sym_perms(rows, cols)
    kind, data = _symmetrized_kind_and_values(data, order, orderT, pat)
    mtype = _PARDISO_MTYPE[(bool(_np.iscomplexobj(data)), kind)]
    A = _pardiso_matrix(data, rows, cols, shape, mtype)
    solver = PyPardisoSolver(mtype=mtype)
    _pardiso_set_pivoting(solver)
    _pardiso_check_A(solver, A, _np)
    threads = _pardiso_mkl(solver).MKL_Get_Max_Threads()  # of THIS thread: what the analysis plans for
    solver.set_phase(11)  # symbolic analysis: the half that survives a value change
    solver._call_pardiso(A, b)
    solver.set_phase(22)
    solver._call_pardiso(A, b)
    entry = {
        "solver": solver,
        "A": A,
        "dhash": dhash,
        "order": order,
        "orderT": orderT,
        "pat": pat,
        "kind": kind,
        "mtype": mtype,
        "threads": threads,
    }
    return kind, data, entry


class FactorOnce:
    """A sparse matrix factored ONCE on the host and applied to many right-hand sides: what a
    preconditioner's direct inner solve is. MKL PARDISO where it is installed (real or complex, the
    symmetric type when the matrix is one), else SuperLU; both keep a COMPLEX matrix as itself.

    ``solve(b)`` solves ``A x = b`` and ``solve_t(b)`` the plain transpose ``A^T x = b`` from the same
    factors. Not a differentiable solve: a preconditioner is never differentiated through."""

    def __init__(self, A):
        import threading
        import weakref

        import numpy as np
        import scipy.sparse as sp

        A = sp.csr_matrix(A)
        A.sum_duplicates()
        self.shape = tuple(A.shape)
        self.dtype = np.complex128 if np.iscomplexobj(A.data) else np.float64
        self._lock = threading.Lock()  # one factorization, called from whichever pool thread applies it
        self._entry = None
        self._lu = None
        A = A.astype(self.dtype)
        if _pardiso_available():
            C = A.tocoo()
            if not (np.isfinite(C.data).all()):
                raise FloatingPointError("FactorOnce: the matrix has non-finite entries.")
            b0 = np.zeros((self.shape[0], 1), dtype=self.dtype, order="F")
            _kind, _data, self._entry = _pardiso_new_entry(C.data, C.row, C.col, self.shape, b0, None)
            weakref.finalize(self, _pardiso_release, self._entry)
        else:
            import scipy.sparse.linalg as spla

            self._lu = spla.splu(A.tocsc())

    def _apply(self, b, transpose):
        import numpy as np

        b = np.asarray(b)
        if np.iscomplexobj(b) and self.dtype == np.float64:  # a real matrix, a complex vector: two real solves
            return self._apply(b.real, transpose) + 1j * self._apply(b.imag, transpose)
        out_dtype = np.result_type(b.dtype, self.dtype)
        with self._lock:
            if self._lu is not None:
                x = self._lu.solve(np.asarray(b, dtype=self.dtype), trans="T" if transpose else "N")
                return np.asarray(x, dtype=out_dtype)
            e = self._entry
            solver = e["solver"]
            rhs = np.asfortranarray(b.reshape(b.shape[0], -1).astype(self.dtype, copy=False))
            with _pardiso_thread_count(solver, e["threads"]):
                if e.get("perturbed") is None:  # once per factorization, as lu(backend="pardiso"): a singular
                    # operator raises, a perturbed pivot on a nonsingular one is reported and every solve refined
                    e["perturbed"] = _pardiso_check_factorization(solver, e["A"], rhs, np, self.shape, transpose)
                solver.set_iparm(12, 2 if transpose else 0)  # A^T x = b from the SAME factorization
                solver.set_phase(33)
                try:
                    x = solver._call_pardiso(e["A"], rhs)
                    if e["perturbed"]:  # the factors are of a perturbed matrix: refine against the true one
                        x = _pardiso_refine(solver, e["A"], rhs, x, np, transpose)[0]
                finally:
                    solver.set_iparm(12, 0)
            return np.asarray(np.asarray(x).reshape(b.shape), dtype=out_dtype)

    def solve(self, b):
        """Solve ``A x = b`` with the kept factorization; ``b`` is one right-hand side or a block of them
        (columns), and ``x`` comes back in ``b``'s shape."""
        return self._apply(b, False)

    def solve_t(self, b):
        """Solve ``A^T x = b`` with the same factorization (no second one is built); ``b`` as in :meth:`solve`."""
        return self._apply(b, True)


def _pardiso_release(entry):
    """Hand a factorization's MKL-owned memory back (a finalizer: never raises)."""
    try:
        with _pardiso_thread_count(entry["solver"], entry["threads"]):
            entry["solver"].free_memory()
    except Exception:  # noqa: BLE001 -- interpreter shutdown, MKL already gone
        pass


def _pardiso_host_solve(data, indices, rhs, shape, transpose):
    """One MKL PARDISO solve, with the phase-separated cache described on :data:`_PARDISO_CACHE`.

    Runs inside a ``pure_callback``, so it sees concrete numpy arrays.

    Driving the phases means reaching for ``PyPardisoSolver._check_A`` / ``._call_pardiso``, which are
    private. That is deliberate and unavoidable -- the public ``solve``/``factorize`` decide phases
    from their own whole-matrix hash, which is the behaviour this cache exists to replace -- but it
    does mean the backend is coupled to pypardiso internals, so :func:`_pardiso_available` checks for
    them and the import error says so.
    """
    import hashlib

    import numpy as _np

    def _h(*arrs):
        d = hashlib.blake2b(digest_size=16)
        for a in arrs:
            a = _np.ascontiguousarray(a)
            d.update(_np.asarray(a.shape, dtype=_np.int64).view(_np.uint8))
            d.update(a.view(_np.uint8))
        return d.digest()

    data = _np.ascontiguousarray(data)
    idx = _np.ascontiguousarray(_np.asarray(indices))
    rhs2 = _np.asarray(rhs).reshape(rhs.shape[0], -1)
    out_dtype = rhs2.dtype  # the solution goes back in the right-hand side's precision
    # PyPardiso factorises float64 / complex128 only and raises a TypeError on anything else. A run without
    # jax_enable_x64 hands it float32, so the system is factored in double precision and the answer cast back
    # (the cache key below sees the widened dtype, so a float32 and a float64 operator never share a factor).
    cplx = _np.iscomplexobj(data)
    data = data.astype(_np.complex128 if cplx else _np.float64, copy=False)
    rhs2 = rhs2.astype(_np.complex128 if cplx or _np.iscomplexobj(rhs2) else _np.float64, copy=False)
    rows, cols = idx[:, 0], idx[:, 1]
    # BCOO marks padding with an out-of-bounds index; JAX's own CSR conversion sorts it past the last row
    # and never reads it, but scipy refuses it, so it is dropped here
    keep = (rows < shape[0]) & (cols < shape[1])
    if not keep.all():
        data, rows, cols = data[keep], rows[keep], cols[keep]

    # MKL PARDISO does not defend itself against a non-finite operator: handed one it corrupts its
    # own heap and the PROCESS dies -- "double free or corruption", SIGABRT, no exception, nothing
    # above it runs. Measured on a 3-D SIMP run whose density carried `constrain(patch_filter())`:
    # the diagonal read 2.0e-3, then 4.8e-1, then NaN, and the next free aborted. The crash surfaces
    # far from the cause (glibc notices at an unrelated `free`, inside JAX's callback teardown), so
    # without this check the report is a heap message naming numpy, and the actual NaN is invisible.
    #
    # Checked here rather than trusted from above because this is the last point that can still
    # raise: everything after it is inside MKL. O(nnz), against a factorization -- unmeasurable.
    if not _np.isfinite(data).all() or not _np.isfinite(rhs2).all():
        _nd = int((~_np.isfinite(data)).sum())
        _nr = int((~_np.isfinite(rhs2)).sum())
        raise FloatingPointError(
            f"MKL PARDISO was handed a non-finite system and would abort the process: "
            f"{_nd} of {data.size} matrix value(s) and {_nr} of {rhs2.size} right-hand-side "
            f"entr(ies) are NaN or Inf. PARDISO has no guard for this -- it corrupts its heap and "
            f"raises SIGABRT, which no `except` can catch -- so jNO refuses the call instead. "
            f"The operator went non-finite BEFORE the solver: look for a density or material field "
            f"that left its bounds (a negative value under a fractional SIMP exponent gives NaN), a "
            f"reparameterisation that divides by a vanishing quantity, or a diverging Newton step."
        )

    # NO transpose in the key: one factorization serves both directions (iparm[12]). The matrix TYPE
    # is not in the key either -- it is a property of the values, so it lives in the entry and is
    # re-checked only when the values change. Detecting it up front would put two lexsorts on EVERY
    # call, which is ruinous for the workload this backend most wants: ARPACK's shift-invert applies
    # one factorization ~70 times, and paying a sort per application made it 3x slower than scipy.
    skey = (_h(rows, cols), shape, data.dtype.str)
    dhash = _h(data)
    entry, data = _typed_lookup(_PARDISO_CACHE, _PARDISO_LAST_KIND, skey, dhash, data)

    def _build(values, mtype):
        return _pardiso_matrix(values, rows, cols, shape, mtype)

    b = _np.asfortranarray(rhs2)

    if entry is None:
        kind, data, entry = _pardiso_new_entry(data, rows, cols, shape, b, dhash)
        _PARDISO_CACHE[(skey, kind)] = entry
        while len(_PARDISO_CACHE) > _PARDISO_CACHE_MAX:
            _, old = _PARDISO_CACHE.popitem(last=False)
            with _pardiso_thread_count(old["solver"], old["threads"]):
                old["solver"].free_memory()  # PARDISO holds its factors in MKL-owned memory
    else:
        _PARDISO_CACHE.move_to_end((skey, entry["kind"]))

    _PARDISO_LAST_KIND[skey] = entry["kind"]
    solver = entry["solver"]
    with _pardiso_thread_count(solver, entry["threads"]):
        if entry["dhash"] != dhash:
            entry["A"] = _build(data, entry["mtype"])  # same sparsity -> phase 22 only
            solver.set_phase(22)
            solver._call_pardiso(entry["A"], b)
            entry["dhash"] = dhash
            entry["perturbed"] = None  # a new factorization: checked again below
        A = entry["A"]
        if entry.get("perturbed") is None:  # once per factorization; a raise leaves it unset, so it raises again
            entry["perturbed"] = _pardiso_check_factorization(solver, A, b, _np, shape, transpose)
        solver.set_iparm(12, 2 if transpose else 0)  # A^T x = b from the SAME factorization
        solver.set_phase(33)
        try:
            x = solver._call_pardiso(A, b)
            if entry["perturbed"]:  # the factorization is of a perturbed matrix: refine against the true one
                x = _pardiso_refine(solver, A, b, x, _np, transpose)[0]
        finally:
            solver.set_iparm(12, 0)
    return _np.asarray(x.reshape(rhs.shape), dtype=out_dtype)


def _pardiso_set_pivoting(solver):
    """Switch on scaling and weighted matching for the symmetric indefinite matrix types.

    MKL enables both by default for the general types (11, 13) and neither for the symmetric indefinite
    ones (-2, -4, 6), where a diagonal entry that cannot serve as a pivot is then replaced by a
    perturbation. A saddle-point system has a whole zero diagonal block: measured on a 3-D Taylor-Hood
    Stokes system, 12 pivots were perturbed and the field agreed with a pivoting LU to 2e-7 only; with
    matching on, none was perturbed. MKL recommends the pair for exactly this class
    (``iparm(11) = iparm(13) = 1``, "highly indefinite symmetric matrices, e.g. saddle point problems").
    On a positive definite matrix it changed nothing that was measured: the same number of factor entries,
    no pivot perturbed either way.

    The defaults come from ``pardisoinit``, because an ``iparm`` set by hand is only read with
    ``iparm(1) = 1``, and then every other entry must be given as well.
    """
    if solver.mtype not in (-2, -4, 6):
        return
    import ctypes

    _pardiso_mkl(solver).pardisoinit(
        solver.pt.ctypes.data_as(ctypes.c_void_p),
        ctypes.byref(ctypes.c_int32(solver.mtype)),
        solver.iparm.ctypes.data_as(ctypes.c_void_p),
    )
    solver.set_iparm(11, 1)  # scaling
    solver.set_iparm(13, 1)  # weighted matching; needs the values in the analysis, which phase 11 gets


def _pardiso_mkl(solver):
    """The MKL runtime behind a ``PyPardisoSolver`` (a ``ctypes`` handle), for the thread-count calls."""
    mkl = getattr(solver, "libmkl", None)
    if mkl is None or not hasattr(mkl, "MKL_Set_Num_Threads_Local"):
        raise RuntimeError(
            "jno.solve.lu(backend='pardiso') cannot reach MKL's thread-count calls through this pypardiso "
            "(PyPardisoSolver.libmkl with MKL_Set_Num_Threads_Local / MKL_Get_Max_Threads). Without them a "
            "factorization can be entered with a thread count it was not analysed for, which corrupts memory "
            "inside MKL, so jNO refuses the solve. Pin pypardiso>=0.4.4, or use backend='host'."
        )
    return mkl


@contextlib.contextmanager
def _pardiso_thread_count(solver, threads):
    """Run this thread's MKL calls with exactly ``threads`` threads, then restore its own setting.

    MKL PARDISO lays out its parallel schedule in the symbolic analysis (phase 11), for the thread count
    of the thread that ran it. A later phase entered with another count is not refused: measured with an
    analysis on 14 threads and a numeric factorization (phase 22) on 1, the solution came back with a
    relative residual of order 1, or as NaN, or the process died with a glibc heap message. The count is
    per CALLING thread (the OpenMP setting, ``mkl_set_num_threads_local``), and one cached factorization
    is called from several: a pool thread under ``jax.jit``, the main thread when the solve is not
    compiled. The main thread's count is lowered by anything that sets its own (a mesh generator, a
    ``threadpoolctl`` limit), so compiling a solve and then calling it un-compiled was enough.

    Nothing is lost by keeping the analysed count: a factorization analysed on one thread and refactored
    from a 14-thread caller was measured slower than on one thread, not faster.
    """
    mkl = _pardiso_mkl(solver)
    previous = mkl.MKL_Set_Num_Threads_Local(int(threads))  # returns this thread's earlier local setting
    try:
        yield
    finally:
        mkl.MKL_Set_Num_Threads_Local(previous)


def _pardiso_check_A(solver, A, np):
    """pypardiso's ``_check_A`` (square, CSR, sorted indices, no empty row), which also refuses any dtype
    but float64. MKL PARDISO itself factors complex matrices (mtype 13, 6, -4), and ``_call_pardiso``
    only passes the data pointer, so a complex operator is checked here and factored as itself rather
    than as its real-equivalent ``2n`` block (half the factor memory)."""
    if not np.iscomplexobj(A.data):
        solver._check_A(A)
        return
    if A.shape[0] != A.shape[1] or A.format != "csr":
        raise ValueError(f"MKL PARDISO needs a square CSR matrix, got {A.format} {A.shape}.")
    solver.set_iparm(12, 0)
    if not A.has_sorted_indices:
        A.sort_indices()
    if not np.diff(A.indptr).all():
        raise ValueError("Matrix A is singular, because it contains empty row(s)")
    if A.dtype != np.complex128:
        raise TypeError(f"MKL PARDISO here takes float64 or complex128, got {A.dtype}.")


#: the matrix types PARDISO is handed as an upper triangle (:func:`_pardiso_upper_with_diag`)
_PARDISO_TRIANGLE_MTYPES = (-2, 6, -4, 2, 4)


def _pardiso_apply(A, x, mtype):
    """``M @ x`` for the operator ``M`` that PARDISO factored, given the matrix ``A`` it was handed.

    For the symmetric and Hermitian types ``A`` is the upper triangle only, so ``A @ x`` is NOT the
    operator: a residual taken with it is of order 1 for a correct solution. That is what the singularity
    check did, so every symmetric system with a perturbed pivot was refused as singular -- a 3-D
    Taylor-Hood saddle whose solution satisfied the full system to 7e-9 was reported with a relative
    residual of 5.3.
    """
    if mtype not in _PARDISO_TRIANGLE_MTYPES:
        return A @ x
    lower = (A.conj().T if mtype in (-4, 4) else A.T) @ x
    diagonal = A.diagonal()
    return A @ x + lower - (diagonal[:, None] * x if x.ndim == 2 else diagonal * x)


def _pardiso_residual(solver, A, x, b, np, transpose=False):
    """Relative residual ``||M x - b|| / ||b||`` of the operator ``M`` PARDISO factored (``M^T`` for the
    transposed direction, which is what ``iparm(12) = 2`` solves), and the residual vector."""
    if transpose:
        # M^T x: M is symmetric (A^T = A) except the Hermitian types, where M^T = conj(M)
        if solver.mtype in (-4, 4):
            mx = np.conj(_pardiso_apply(A, np.conj(x), solver.mtype))
        elif solver.mtype in _PARDISO_TRIANGLE_MTYPES:
            mx = _pardiso_apply(A, x, solver.mtype)
        else:
            mx = A.T @ x
    else:
        mx = _pardiso_apply(A, x, solver.mtype)
    r = b - mx
    denom = float(np.linalg.norm(b))
    return float(np.linalg.norm(r)) / (denom if denom > 0 else 1.0), r


def _pardiso_refine(solver, A, b, x, np, transpose=False, max_steps=None):
    """Iterative refinement of ``x`` against the TRUE operator, reusing PARDISO's factorization of the perturbed one.

    ``x += M_perturbed^-1 (b - M x)`` contracts by about ``||M - M_perturbed|| / ||M||`` per step when the
    perturbation is small, which is the recoverable case (:func:`_cudss_refine` is the same loop for cuDSS).
    It stops at :data:`_REFINE_TARGET`, or as soon as a step fails to reduce the residual (the factorization is
    then no usable preconditioner: a null space), keeping the best ``x``. Returns ``(x, rel, stalled)`` with
    ``rel`` the relative residual of the returned ``x``. The solver's phase and ``iparm(12)`` must already be
    set for the direction asked.
    """
    rel, r = _pardiso_residual(solver, A, x, b, np, transpose)
    stalled = False
    for _ in range(_REFINE_MAX if max_steps is None else max_steps):
        if rel <= _REFINE_TARGET:
            break
        trial = x + solver._call_pardiso(A, np.asfortranarray(r))
        new, r_new = _pardiso_residual(solver, A, trial, b, np, transpose)
        if not new < rel:
            stalled = True  # not contracting: the correction lives in a null space
            break
        x, rel, r = trial, new, r_new
    return x, rel, stalled


_warned_pardiso_perturbed = False


def _pardiso_check_factorization(solver, A, b, np, shape, transpose=False):
    """Raise if PARDISO silently factored a singular operator; report a perturbed one it recovered.

    PARDISO behaves exactly like cuDSS here and exactly unlike ``spsolve``: measured on a rank-3
    4x4 matrix it returned ``[-1e13, 5e12, 0.2, 0.4]`` -- finite, plausible, residual 0.5, no
    exception. ``iparm[13]`` (perturbed pivots) is the tell, the direct analogue of cuDSS's
    ``npivots``; it read 1 on that matrix. As there, the residual is only computed once the pivot
    count fires, so a healthy factorization pays a single integer read.

    A perturbed pivot on a NONSINGULAR operator returns a less accurate vector with nothing said (a residual
    of 1e-7 is under the singularity gate), so, as for cuDSS, the answer is refined against the true operator
    (:func:`_pardiso_refine`) and the refinement decides: a residual that stays in the singular regime raises,
    one that recovers is reported once (the pivots, the residual before and after) and accepted.

    Returns the number of perturbed pivots: nonzero means every solve against this factorization must be
    refined too, because each raw solve carries the perturbation's error.

    pypardiso separately rejects a STRUCTURALLY singular matrix (an empty row or column) up front in
    ``_check_A`` with its own clear message; this covers the numerically singular case it cannot see.
    """
    global _warned_pardiso_perturbed
    try:
        perturbed = int(solver.get_iparm(14))
    except Exception:  # a pypardiso that does not expose it -- do not fail a working solve over this
        return 0
    if perturbed == 0:
        return 0
    solver.set_iparm(12, 2 if transpose else 0)  # the direction the caller's right-hand side belongs to
    solver.set_phase(33)
    try:
        x = solver._call_pardiso(A, b)
        raw = _pardiso_residual(solver, A, x, b, np, transpose)[0]
        x, rel, stalled = _pardiso_refine(solver, A, b, x, np, transpose)
    finally:
        solver.set_iparm(12, 0)
    if rel > _SINGULAR_REL:  # the same singularity test as cuDSS; see _SINGULAR_REL
        raise RuntimeError(
            f"MKL PARDISO factorized a SINGULAR operator ({shape[0]}x{shape[1]}): it perturbed "
            f"{perturbed} pivot(s) and iterative refinement "
            f"{'stalled' if stalled else f'could not get there in {_REFINE_MAX} steps'}, leaving relative residual "
            f"{rel:.2e} (before refinement {raw:.2e}). PARDISO reports this through neither an exception nor a "
            f"NaN, so jNO checks it -- the returned vector would have been finite and wrong. {SINGULAR_HINTS}"
        )
    if raw > _CLEAN_REL and not _warned_pardiso_perturbed:
        _warned_pardiso_perturbed = True
        warnings.warn(
            f"MKL PARDISO perturbed {perturbed} pivot(s) on a {shape[0]}x{shape[1]} operator: the raw solution had "
            f"relative residual {raw:.2e}, iterative refinement against the true operator brought it to {rel:.2e}"
            f"{'' if rel <= _CLEAN_REL else f', still short of {_CLEAN_REL:.0e}'}. The operator is badly scaled "
            f"rather than singular, so every solve against this factorization is refined. Rescaling the "
            f"worst-conditioned block (a stiff penalty term is the usual source) removes the perturbation.",
            RuntimeWarning,
            stacklevel=2,
        )
    return perturbed


def pardiso_lu_solve(A, b):
    """Sparse-direct solve factored on the CPU by **Intel MKL PARDISO**, driven from the device.

    Same contract as :func:`sparse_lu_solve` -- ``(A, b) -> x``, jit-compatible, reverse-mode
    differentiable -- and the same structure as :func:`cudss_lu_solve`, including a cache keyed on the
    SPARSITY so a Newton loop reuses the symbolic analysis (see :data:`_PARDISO_CACHE`).

    **Fastest factorization of the three backends, measured.** lap3d 50^3 (n=125,000): factorization
    298 ms against cuDSS's 576 ms and host SuperLU's 65,212 ms; the Newton re-factorization is 296 ms,
    i.e. **220x** SuperLU where cuDSS reaches 115x. It runs on the CPU, so it is also the answer when
    a factorization does not fit in device memory. cuDSS keeps the faster repeated SOLVE (3.5 ms vs
    40 ms), which is what a shift-invert eigensolve or a constant-operator transient is made of -- so
    pick by which phase your problem repeats.

    An exactly symmetric operator is factored as symmetric-indefinite (LDL^T), which additionally
    needs only the upper triangle. Measured 1.9x on the factorization at lap3d 50^3 and 13x on a
    saddle. Symmetry is detected exactly, by the same :func:`_cudss_matrix_kind` the cuDSS path uses.

    A **block right-hand side is not a win here** and is simply passed through: measured 0.32x at 4
    columns and 1.12x at 32 against the same factorization solved column by column, PARDISO's
    single-RHS solve already being threaded. Only cuDSS advertises ``multi_rhs``.

    **Under ``vmap`` it factors once**: a batch against one matrix arrives as ONE block right-hand side
    (see :func:`_vmapped_direct_solve`) -- one factorization, however the solve phase handles the block.

    Requires ``pypardiso`` (which bundles MKL); raises a clear ``ImportError`` otherwise. The callback
    is forward-only.
    """
    import jax
    import jax.experimental.sparse as jsp

    if not _pardiso_available():
        raise ImportError(
            "jno.solve.lu(backend='pardiso') needs MKL PARDISO. Install it with "
            "`pip install jax-numerical-operators[pardiso]` (or `pip install pypardiso`, which "
            "bundles the MKL runtime; x86-64 only). If it IS installed, this jNO build drives "
            "PARDISO's phases directly and needs PyPardisoSolver._check_A / ._call_pardiso, which "
            "this pypardiso version does not expose -- pin pypardiso>=0.4.4. Use backend='host' for "
            "the dependency-free CPU path."
        )
    if not (hasattr(A, "indices") and hasattr(A, "sum_duplicates")):
        A = jsp.BCOO.fromdense(jnp.asarray(A))
    n = int(A.shape[0])
    shape = tuple(int(s) for s in A.shape)
    b = jnp.asarray(b)
    bshape = (n,) if b.ndim == 1 else (n, int(b.shape[1]))

    def _call(rhs, transpose):
        return jax.pure_callback(
            lambda d, i, r: _vmapped_direct_solve(
                lambda dd, ii, rr, tt: _pardiso_host_solve(dd, ii, rr, shape, tt), d, i, r, len(bshape), transpose
            ),
            jax.ShapeDtypeStruct(bshape, rhs.dtype),
            A.data,
            A.indices,
            rhs,
            vmap_method="expand_dims",
        )

    return jax.lax.custom_linear_solve(
        lambda x: A @ x,
        b.reshape(bshape),
        lambda _matvec, rhs: _call(rhs, False),
        transpose_solve=lambda _matvec, rhs: _call(rhs, True),
    )


def _vmapped_direct_solve(solve, data, indices, rhs, core_ndim, transpose):
    """The ``pure_callback`` body of a factor-once backend under ``vmap_method="expand_dims"``.

    Every vmapped level adds a leading axis (size 1 on an operand that is not batched). ``rhs``'s last
    ``core_ndim`` axes are the solve's own right-hand side -- ``(n,)``, or a block ``(n, k)``.

    * one matrix for the whole batch (``jax.jacrev`` / ``jax.jacfwd`` w.r.t. the right-hand side, a vmap
      over loads): the batch is folded into the columns of ONE block right-hand side, so the backend
      factors once and solves everything in a single call;
    * batched matrix values: one solve per item (each backend's cache still catches repeats).

    ``solve(data, indices, rhs, transpose)`` is the backend's single-matrix host solve, which already
    accepts ``(n,)`` or ``(n, k)``.
    """
    import numpy as _np

    data, indices, rhs = _np.asarray(data), _np.asarray(indices), _np.asarray(rhs)
    core = rhs.shape[rhs.ndim - core_ndim :]
    batch = _np.broadcast_shapes(data.shape[:-1], indices.shape[:-2], rhs.shape[: rhs.ndim - core_ndim])
    if not batch:
        return solve(data, indices, rhs, transpose)
    n, k = core[0], int(_np.prod(core[1:], dtype=int))
    B = int(_np.prod(batch))
    R = _np.broadcast_to(rhs, batch + core).reshape(B, n, k)
    if all(s == 1 for s in data.shape[:-1] + indices.shape[:-2]):
        cols = _np.ascontiguousarray(R.transpose(1, 0, 2).reshape(n, B * k))
        X = _np.asarray(solve(data.reshape(-1), indices.reshape(-1, 2), cols, transpose)).reshape(n, B, k)
        return _np.ascontiguousarray(X.transpose(1, 0, 2)).reshape(batch + core)
    D = _np.broadcast_to(data, batch + data.shape[-1:]).reshape(B, -1)
    Ix = _np.broadcast_to(indices, batch + indices.shape[-2:]).reshape(B, -1, 2)
    out = [_np.asarray(solve(D[j], Ix[j], R[j].reshape(core), transpose)) for j in range(B)]
    return _np.stack(out).reshape(batch + core)


def host_lu_solve(A, b, *, reuse: bool | None = None):
    """Sparse-direct solve factored on the HOST (SuperLU), driven from the device.

    Same contract as :func:`sparse_lu_solve` -- ``(A, b) -> x``, jit-compatible, reverse-mode
    differentiable -- but the factorisation runs in host memory instead of on the GPU. That is the
    whole point: cuSolver's sparse LU is the ceiling on jNO's two hardest cases (an H(curl) eddy
    problem stops near 20k complex DOFs, and a Taylor-Hood Stokes system returns "Singular matrix"
    at a mesh the CPU factors without complaint), while host SuperLU was measured reaching 57,746
    DOFs on the same problem -- 3.1x.

    **Why moving THIS across PCIe is affordable when moving a Krylov iteration is not.** A direct
    solve factorises once: the operator crosses once (nnz x 12 bytes -- ~12 MB, ~0.5 ms, against a
    multi-second factorisation) and thereafter only ``b`` and ``x`` move. Streaming a Krylov vector
    every iteration would instead pay the full PCIe-vs-device bandwidth penalty (~25 GB/s against
    448 GB/s on this card, ~18x) on every one of them. Offload what is touched once per solve;
    never what is touched per iteration.

    Differentiability is preserved by wrapping the host solve in ``lax.custom_linear_solve``, which
    needs a transpose solve -- supplied by the same factorisation via SuperLU's ``trans="T"``. So
    ``jax.grad`` flows to the operator entries and the right-hand side exactly as for the GPU path.

    **The factorization is reused when the operator repeats** (see :data:`_FACTOR_CACHE`). A
    constant-operator transient forms ``M + theta*dt*A`` once and solves against it at every step, so
    this turns N factorizations into one -- measured on a 200-step heat march, and the reuse extends
    to the TRANSPOSE solve, so the adjoint pass costs no factorization at all. What it does NOT help
    is a Newton loop: the tangent's VALUES change every iteration, so every call legitimately misses,
    and reusing only the symbolic analysis (the part that does not change) is not something SuperLU
    exposes through scipy. That gap is now closed by :func:`cudss_lu_solve` (``lu(backend="cudss")``),
    which keys its cache on the sparsity and re-uses the plan across a Newton loop -- measured 64.7x
    per step against this function at n=64,000.

    ``reuse=None`` (the default) keeps the factorization, except while a Newton driver traces its forward
    steps (:func:`factorizations_not_kept`): there no step's tangent is seen again, and keeping each one
    held up to ``_FACTOR_CACHE_MAX`` full factorizations. ``reuse=True`` / ``False`` override that.

    **Under ``vmap`` it factors once.** ``jax.jacrev`` / ``jax.jacfwd`` through this solve with respect
    to the right-hand side, or any vmap over a batch of loads, reaches the host as ONE callback with the
    whole block of right-hand sides, solved against a single factorization; batched matrix values are
    factored one by one.

    Limitation inherited from ``pure_callback``: the callback is forward-only, so this cannot appear
    inside a transformation that needs to differentiate *through* the callback itself (the
    ``custom_linear_solve`` firewall means it does not have to).
    """
    import jax
    import jax.experimental.sparse as jsp

    if reuse is None:  # the caller's choice: kept, except in a Newton driver's forward steps
        reuse = _KEEP_FACTORIZATIONS.get()
    if not (hasattr(A, "indices") and hasattr(A, "sum_duplicates")):
        A = jsp.BCOO.fromdense(jnp.asarray(A))
    # deliberately NOT A.sum_duplicates(): it needs a concrete ``nse`` and so cannot run inside a
    # jitted body. scipy sums duplicate (i, j) entries when building the matrix anyway.
    n = int(A.shape[0])
    shape = tuple(int(s) for s in A.shape)

    def _host_solve(data, indices, rhs, transpose):
        import hashlib

        import numpy as _np
        import scipy.sparse as _sp
        import scipy.sparse.linalg as _spla

        rhs = _np.asarray(rhs)
        dat = _np.ascontiguousarray(data)
        idx = _np.ascontiguousarray(_np.asarray(indices))

        # One hasher over both arrays: together they ARE the matrix, so this identifies the
        # factorization exactly -- a changed coefficient misses and re-factors, which is the whole
        # correctness requirement. `transpose` is deliberately NOT in the key: one factorization
        # serves both directions via SuperLU's trans="T", so the adjoint reuses the forward's.
        if reuse:
            h = hashlib.blake2b(digest_size=16)
            h.update(dat.view(_np.uint8))
            h.update(idx.view(_np.uint8))
            key = (h.digest(), shape, dat.dtype.str)

        # ``reuse=False`` factorises and FREES within this one callback. That matters for a march,
        # not just for the hash it saves: XLA:CPU runs each pure_callback on a different thread, so a
        # factorisation retained past the callback that built it is freed on some LATER thread, and
        # glibc cannot return that arena to the allocator. The result is one factorisation's worth of
        # unreclaimable RSS per Newton iteration. Measured on a 4-field melt pool, 13,278 DOFs, 200
        # steps: cached OOM-kills a 62 GB machine, uncached peaks at 2.08 GB, and the two answers
        # agree to ten significant figures.
        def _splu(mat):
            # Factor the NONZEROS, not the stored pattern: an assembled form stores every entry its cell
            # blocks could touch (all fields against all fields, and a `region=` field's pinned outside
            # DOFs with their full pattern), and SuperLU orders and fills whatever is stored. On a coupled
            # five-field form 96% of the stored entries were zeros, and factoring them made each Newton
            # step minutes instead of seconds (tests/test_host_lu_stored_zeros.py).
            mat.eliminate_zeros()
            # A singular operator fails INSIDE SuperLU, with a message that names neither the matrix nor
            # the cause; name both. Only the failure path pays anything.
            try:
                return _spla.splu(mat)
            except RuntimeError as exc:
                detail = superlu_failure_detail(str(exc))
                if detail is None:
                    raise
                raise RuntimeError(superlu_singular_message(shape, detail)) from exc

        if not reuse:
            mat = _sp.csc_matrix((dat, (idx[:, 0], idx[:, 1])), shape=shape)
            lu = _splu(mat)
            out = _np.asarray(lu.solve(rhs, trans="T" if transpose else "N"), dtype=rhs.dtype)
            del lu, mat
            return out

        # Kept only once the operator RECURS. A re-solve loop (a coefficient rescaled on every call) meets each
        # operator only in one solve and its adjoint, so keeping every factorization held `_FACTOR_CACHE_MAX`
        # dead ones (13,116 unknowns: RSS 886 -> 2441 MB in 13 calls, against 997 MB with reuse=False). So:
        #   * the latest factorization is held in `last` (not in the dict) and answers the adjoint, or the
        #     next step of a constant-operator march, for free;
        #   * an operator met a second time anywhere else (a block sweep returns to its first block) has been
        #     factored once already and is now kept in the dict, up to `_FACTOR_CACHE_MAX`, which stays what it
        #     was; the price is ONE extra factorization per operator;
        #   * an operator that `last` has answered three times is a constant operator and is kept too.
        def _cached():
            cache = _FACTOR_CACHE
            lu = cache.get(key)
            if lu is not None:
                cache.move_to_end(key)
            else:
                last = cache.last
                if last is not None and last[0] == key:
                    lu = last[1]
                    last[2] += 1
                    keep = last[2] >= 3
                else:
                    mat = _sp.csc_matrix((dat, (idx[:, 0], idx[:, 1])), shape=shape)
                    lu = _splu(mat)
                    keep = key in cache.seen
                    if not keep:
                        cache.seen[key] = None
                        if len(cache.seen) > _FACTOR_SEEN_MAX:
                            cache.seen.popitem(last=False)
                    cache.last = [key, lu, 1]
                if keep:
                    cache.seen.pop(key, None)
                    cache[key] = lu
                    if len(cache) > _FACTOR_CACHE_MAX:
                        cache.popitem(last=False)
            return _np.asarray(lu.solve(rhs, trans="T" if transpose else "N"), dtype=rhs.dtype)

        return _factor_worker().submit(_cached).result()

    def _call(rhs, transpose):
        return jax.pure_callback(
            lambda d, i, r: _vmapped_direct_solve(_host_solve, d, i, r, 1, transpose),
            jax.ShapeDtypeStruct((n,), rhs.dtype),
            A.data,
            A.indices,
            rhs,
            vmap_method="expand_dims",
        )

    return jax.lax.custom_linear_solve(
        lambda x: A @ x,
        jnp.asarray(b).reshape(-1),
        lambda _matvec, rhs: _call(rhs, False),
        transpose_solve=lambda _matvec, rhs: _call(rhs, True),
        symmetric=False,
    )
