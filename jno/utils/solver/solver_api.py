"""Slot-based solver API: the contracts behind ``fem.solve(x0=, nonlinear=, linear=, precond=)``.

Design (see ``plans/fem-solver-api.md``): the FEM solver space factorises into four orthogonal
slots -- warm start, linearization driver, inner linear solve, preconditioner. Every slot takes a
**callable** (no strings); the shipped defaults live in the ``jno.solve`` / ``jno.precond``
namespaces and are pure JAX (jit- + vmap-native), reusing ``jax.scipy.sparse.linalg`` and the
existing ``sparse_lu_solve`` rather than re-implementing solvers. ``fem.solve(solve_fn=...)``
remains the total override and is unchanged.

Contracts
---------
* linear solver: ``fn(A, b, *, M=None, x0=None) -> x`` with ``A`` a :class:`LinearOperator`
  (``.mv(v)``, ``.T.mv(v)``, ``.diag()``, ``.bcoo``, ``.dense()``). Pure-JAX implementations
  inherit ``jit``/``vmap``/AD; the ``jax.scipy`` Krylov wrappers are built on
  ``lax.custom_linear_solve`` upstream, so they are implicitly differentiable already.
* nonlinear driver: ``fn(residual_fn, u0, *, linear_solve=None) -> u`` where ``linear_solve`` is
  a matrix-free ``(matvec, rhs) -> x`` built from the ``linear`` slot.
* preconditioner spec: an object with ``materialize(ctx) -> (v -> M^{-1} v)`` (or a bare
  ``ctx -> apply`` callable). Specs are declarative -- jno materializes them at solve time with a
  :class:`PrecondContext` carrying the assembled operator. A preconditioner only changes
  convergence *speed*, never the converged solution, so it needs **no** gradient path
  (the differentiability firewall of ``custom_linear_solve`` / ``custom_root``).
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np

from .linear import matrix_diagonal

__all__ = [
    "LinearOperator",
    "LinearSolver",
    "NonlinearSolver",
    "PrecondApplier",
    "PrecondContext",
    "materialize_precond",
    "prepare_precond",
    "compose_linear_solve_fn",
    "compose_nonlinear_solve_fn",
    "compose_transient_step_solvers",
]


class PrecondApplier:
    """A preconditioner application ``v -> M^{-1} v`` that also carries its **transpose** applier
    ``.T`` (``v -> M^{-T} v``).

    The reverse pass of a differentiable solve preconditions ``A^T`` and must use ``M^T``, not
    ``M``: a preconditioner never changes the converged solution, so reusing ``M`` is *correct*,
    but for a non-symmetric ``M`` (block-triangular Schur, ILU, ...) ``M`` approximates ``A^{-1}``
    and is near-useless for ``A^T`` -- the adjoint Krylov solve then runs almost unpreconditioned
    and dominates reverse-mode cost. Preconditioner specs build the transpose applier structurally
    (transpose each block, swap the substitution direction, transpose the coupling matvecs), which
    ``jax.linear_transpose`` cannot do through inner iterative/direct sub-solves.

    ``fwd`` is the forward applier; ``t`` the transpose applier, or ``None`` for a **symmetric**
    preconditioner (Jacobi, an SPD auxiliary form) -- then ``.T`` is the applier itself. A bare
    callable preconditioner (no ``.T``) still works: callers fall back to reusing ``M``.

    Args:
        fwd: the forward applier ``v -> M^{-1} v``.
        t: the transpose applier, or ``None`` for a symmetric preconditioner.
        low_precision: applied in a lower precision than the solve, so only approximately
            symmetric and linear (``jno.solve.cg`` then switches to flexible CG).
    """

    __slots__ = ("_fwd", "_t", "low_precision", "nonsymmetric")

    def __init__(self, fwd, t=None, *, low_precision=False):
        self._fwd = fwd
        self._t = t
        # Applied in a lower precision than the solve (``float32=True`` on the spec): its rounding makes it
        # only APPROXIMATELY symmetric and linear, which `jno.solve.cg` answers with flexible CG.
        self.low_precision = low_precision
        # A deliberately non-symmetric preconditioner (restricted Schwarz): `jno.solve.cg` needs flexible CG.
        self.nonsymmetric = False

    def __call__(self, v):
        return self._fwd(v)

    @property
    def T(self) -> "PrecondApplier":
        """The transpose applier ``v -> M^{-T} v`` (the applier itself for a symmetric preconditioner)."""
        return self if self._t is None else PrecondApplier(self._t, self._fwd, low_precision=self.low_precision)


def _concrete_matvecs(A):
    """For a CONCRETE plain BCOO: ``(A @ v, A^T @ v)`` in the measured-fastest storage, built once, lazily --
    or ``None`` (not a plain BCOO, or traced: :func:`_split_matvecs` handles that at construction).

    BCOO's own ``@`` is a scatter-add re-deriving its indices on every product. Inside a jitted solve a
    concrete operator is a constant, so the index work folds away, but the scatter stays -- where CSR is
    measured faster, every product paid the difference: a float64 Chebyshev preconditioner (8 products per
    application) on 3-D elasticity ran 1029 ms against 344 ms once its products went through
    ``sparse_matvec``. Built under ``ensure_compile_time_eval`` so the conversion happens once, eagerly,
    even when the first product is requested inside a trace; the operator keeps it for its lifetime."""
    from .linear import _plain_bcoo, sparse_matvec

    if not _plain_bcoo(A) or isinstance(A.data, jax.core.Tracer) or isinstance(A.indices, jax.core.Tracer):
        return None
    with jax.ensure_compile_time_eval():
        return sparse_matvec(A), sparse_matvec(A, transpose=True)


def _split_matvecs(A):
    """``(A @ v, A^T @ v)`` closures with the index split done now, or ``None`` to keep ``A``'s own ``@``.

    Only for a BCOO whose indices are TRACED -- the operator arrived as a ``jit`` argument, which is how
    every compiled solve (:func:`_compiled_linear_solve`, the default solve) receives it. There the
    split must be made here, once, because BCOO re-derives it on every ``@`` and XLA does not hoist
    that out of the Krylov loop (see :func:`jno.utils.solver.linear.sparse_matvec`). A CONCRETE
    operator is left alone: inside a trace it is a compile-time constant, XLA folds the same index work
    away (measured: the same 630 -> 352 us per matvec), and a cached split would hold 8 bytes/nonzero of
    device memory for as long as the operator lives, for nothing."""
    from .linear import _plain_bcoo, sparse_matvec

    if not _plain_bcoo(A) or not isinstance(A.indices, jax.core.Tracer):
        return None
    return sparse_matvec(A), sparse_matvec(A, transpose=True)


class LinearOperator:
    """Uniform handle over an assembled operator (BCOO, dense array, or bare matvec).

    Gives every linear solver one interface regardless of the storage the assembler produced:
    ``.mv(v)`` (also ``@``), lazy transpose ``.T``, ``.diag()``, ``.dense()``, and ``.bcoo``
    (``None`` when not sparse). A matvec-only operator (``from_matvec``) supports ``mv`` and a
    transpose via ``jax.linear_transpose``; ``diag``/``dense`` raise -- direct solvers and
    diagonal preconditioners need an assembled matrix.
    """

    def __init__(self, A: Any, *, _transposed: bool = False):
        if callable(A) and not hasattr(A, "shape"):
            raise TypeError("Wrap a bare matvec with LinearOperator.from_matvec(fn).")
        self._A = A
        self._mv = None
        self._t_mv = None
        self._diag_fn = None
        self._dense_fn = None
        self._shape = None
        self._transposed = _transposed
        self._split = _split_matvecs(A)

    @classmethod
    def from_matvec(
        cls,
        mv: Callable,
        *,
        t_mv: Optional[Callable] = None,
        diag_fn: Optional[Callable] = None,
        dense_fn: Optional[Callable] = None,
        shape: Optional[tuple] = None,
        _transposed: bool = False,
    ) -> "LinearOperator":
        """Wrap a bare matvec. Optional hooks upgrade it: ``t_mv`` (transposed matvec — else
        derived exactly via ``jax.linear_transpose``), ``diag_fn``/``dense_fn`` (else those
        accessors raise), ``shape`` (else ``None``).

        Args:
            mv: the matvec ``v -> A v``.
            t_mv: the transposed matvec ``v -> A^T v``.
            diag_fn: ``() -> diag(A)``.
            dense_fn: ``() -> A`` as a dense array.
            shape: ``(n, m)``.

        Returns:
            LinearOperator: the operator.
        """
        op = cls.__new__(cls)
        op._A = None
        op._mv = mv
        op._t_mv = t_mv
        op._diag_fn = diag_fn
        op._dense_fn = dense_fn
        op._shape = shape
        op._transposed = _transposed
        return op

    @property
    def shape(self):
        """``(n, m)``, or ``None`` for a matvec-only operator built without a shape."""
        if self._A is None:
            s = self._shape
        else:
            s = self._A.shape
        if s is None:
            return None
        return (s[1], s[0]) if self._transposed else tuple(s)

    def mv(self, v):
        """Apply the operator, ``A v`` (``Aᵀ v`` for a transposed view).

        Args:
            v: the vector.

        Returns:
            The product.
        """
        if self._mv is not None:
            if self._transposed:
                if self._t_mv is not None:
                    return self._t_mv(v)
                # transpose of a linear map, via JAX's transposition (exact, not an approximation)
                (out,) = jax.linear_transpose(self._mv, jnp.zeros_like(v))(v)
                return out
            return self._mv(v)
        if self._split is None and jnp.ndim(v) == 1:
            self._split = _concrete_matvecs(self._A)
        if self._split is not None and jnp.ndim(v) == 1:
            fwd, rev = self._split
            return rev(v) if self._transposed else fwd(v)
        # ``v @ A`` is the transposed matvec for both BCOO and dense -- no transpose materialised
        return (v @ self._A) if self._transposed else (self._A @ v)

    __matmul__ = mv
    __call__ = mv

    @property
    def T(self) -> "LinearOperator":
        """The transposed operator (exact: ``t_mv`` if given, else ``jax.linear_transpose`` of the matvec)."""
        if self._mv is not None:
            op = LinearOperator.from_matvec(
                self._mv,
                t_mv=self._t_mv,
                diag_fn=self._diag_fn,
                dense_fn=self._dense_fn,
                shape=self._shape,
                _transposed=not self._transposed,
            )
            return op
        op = LinearOperator.__new__(LinearOperator)
        op.__dict__.update(self.__dict__)
        op._transposed = not self._transposed  # shares the prepared split: no second index slice
        return op

    def diag(self):
        """The diagonal of the assembled operator.

        Returns:
            The diagonal vector.

        Raises:
            TypeError: for a matvec-only operator without ``diag_fn``.
        """
        if self._A is None:
            if self._diag_fn is not None:
                return self._diag_fn()  # a (square) block's diagonal is transpose-invariant
            raise TypeError("LinearOperator.diag(): a matvec-only operator has no assembled diagonal.")
        return matrix_diagonal(self._A)  # transpose shares the diagonal

    def dense(self):
        """The operator as a dense matrix (small systems and tests only).

        Returns:
            The dense array.

        Raises:
            TypeError: for a matvec-only operator without ``dense_fn``.
        """
        if self._A is None:
            if self._dense_fn is not None:
                M = self._dense_fn()
                return M.T if self._transposed else M
            raise TypeError("LinearOperator.dense(): a matvec-only operator cannot densify.")
        M = self._A.todense() if hasattr(self._A, "todense") else jnp.asarray(self._A)
        return M.T if self._transposed else M

    @property
    def bcoo(self):
        """The assembled sparse BCOO matrix, or ``None`` for a matvec-only operator."""
        return self._A if hasattr(self._A, "todense") else None

    def astype(self, dtype) -> "LinearOperator":
        """This operator with its STORED values in ``dtype`` (an assembled one), or with every product cast
        to ``dtype`` (a matvec-only one -- its own arithmetic is whatever the matvec does). The sparsity
        pattern and the transpose flag are kept."""
        if self._A is not None:
            A = self._A
            if hasattr(A, "todense") and hasattr(A, "data"):
                import jax.experimental.sparse as jsp

                B = jsp.BCOO(
                    (A.data.astype(dtype), A.indices),
                    shape=A.shape,
                    indices_sorted=getattr(A, "indices_sorted", False),
                    unique_indices=getattr(A, "unique_indices", False),
                )
            else:
                B = jnp.asarray(A).astype(dtype)
            op = LinearOperator(B, _transposed=self._transposed)
            if hasattr(B, "todense") and op._split is None:
                from .linear import _plain_bcoo, sparse_matvec

                if _plain_bcoo(B):
                    # Products in the measured-fastest storage even for a concrete copy: BCOO's own `@` is a
                    # scatter-add, which in float32 compiles to a compare-and-swap loop on GPUs -- measured
                    # 0.91x (slower than float64) for a float32 Chebyshev preconditioner before this.
                    # ...and in the copy's own precision whatever arrives (a spectrum probe, say, in float64).
                    fwd, rev = sparse_matvec(B), sparse_matvec(B, transpose=True)
                    op._split = (lambda v: fwd(jnp.asarray(v).astype(dtype)), lambda v: rev(jnp.asarray(v).astype(dtype)))
            return op

        def cast(f):
            return None if f is None else (lambda *a: jnp.asarray(f(*a)).astype(dtype))

        return LinearOperator.from_matvec(
            cast(self._mv),
            t_mv=cast(self._t_mv),
            diag_fn=cast(self._diag_fn),
            dense_fn=cast(self._dense_fn),
            shape=self._shape,
            _transposed=self._transposed,
        )


def _slice_bcoo(src, si: slice, sj: slice):
    """The ``[si, sj]`` sub-block of a BCOO, as a BCOO — or ``None`` if it cannot be taken.

    Masks rather than filters, deliberately. Selecting the in-block entries would give an array
    whose length depends on their VALUES, which has no static shape and so cannot run under ``jit``.
    Instead every entry is kept: those outside the block are zeroed and parked at ``(0, 0)``, where
    they sum to nothing. ``nse`` therefore stays static and the block is exact -- at the cost of
    carrying the parent's nse, which is why only the diagonal blocks are built this way.
    """
    try:
        import jax.experimental.sparse as jsp

        idx = src.indices
        if idx.ndim != 2 or idx.shape[-1] != 2:  # batched / non-2D BCOO: leave it to the matvec path
            return None
        rows, cols = idx[:, 0], idx[:, 1]
        keep = (rows >= si.start) & (rows < si.stop) & (cols >= sj.start) & (cols < sj.stop)
        shape = (si.stop - si.start, sj.stop - sj.start)

        # When the entries are CONCRETE, drop the out-of-block ones outright. The masked form below
        # is numerically identical, but it leaves the parent's zeros in the pattern -- and an
        # algebraic solver reads the PATTERN, not just the values: AMG builds its coarsening from a
        # strength-of-connection graph, so spurious zero entries give it a graph that is not the
        # block's. Measured, the difference is not subtle.
        if not any(isinstance(v, jax.core.Tracer) for v in (src.data, idx)):
            sel = np.asarray(keep)
            local = np.stack([np.asarray(rows)[sel] - si.start, np.asarray(cols)[sel] - sj.start], axis=-1)
            return jsp.BCOO((jnp.asarray(np.asarray(src.data)[sel]), jnp.asarray(local)), shape=shape)

        # Traced: the selection has no static length, so keep every entry and zero the outsiders.
        data = jnp.where(keep, src.data, jnp.zeros_like(src.data))
        local = jnp.stack([jnp.where(keep, rows - si.start, 0), jnp.where(keep, cols - sj.start, 0)], axis=-1)
        return jsp.BCOO((data, local), shape=shape)
    except Exception:
        return None  # any exotic layout falls back to the matvec-only block


#: Relative-residual gate shared by the eager and traced convergence checks.
_GATE_RTOL = 1e-4

#: Set while a ``jno.solve`` solver is being used as a PRECONDITIONER application. A preconditioner
#: is inexact by definition -- ``jno.precond.inner(jno.solve.cg(tol=1e-2, maxiter=30))`` asks for two
#: digits on purpose, which is the whole reason FGMRES exists -- so its inner solve has no
#: convergence contract to check and :func:`residual_gate` must stand down. It is a property of the
#: CALL, not of the solver: the same ``cg()`` spec gated as an outer solve is ungated as an inner one.
_GATE_SUSPENDED = False
#: Set with the gate unless the call is a solve in its own right (a Newton step): a preconditioner
#: application is an inner iteration, so its count is not a solve's count either.
_RECORD_SUSPENDED = False


# The point a Newton driver assembled the tangent it is solving at -- read by a preconditioner whose setup needs
# more than the tangent's values (GenEO's per-cell matrices: `jno.space.geneo` under `reuse=1`). Set around ONE
# linear solve, while it is traced, and reset after, so no iterate outlives the solve it belongs to.
_LINEARIZATION = __import__("contextvars").ContextVar("jno_linearization", default=None)


@contextlib.contextmanager
def linearized_at(u, frozen=None):
    """Mark the linear solve(s) inside as solving the tangent assembled at ``u``. ``frozen``: ``(n,)`` bool, the
    unknowns this solve holds fixed (the other blocks of a staggered step: identity rows in the tangent)."""
    token = _LINEARIZATION.set((u, frozen))
    try:
        yield
    finally:
        _LINEARIZATION.reset(token)


# The step operator a march is solving, as `a M + b J` at time `t`: what a preconditioner reading per-cell matrices
# has to combine them into. Set around the step's solves while they are traced, like `linearized_at`.
_STEP_FORM = __import__("contextvars").ContextVar("jno_step_form", default=None)


@contextlib.contextmanager
def step_form(a, b, t=0.0):
    """Mark the solves inside as being on the step operator ``a M + b J(u, t)`` of a transient block."""
    token = _STEP_FORM.set((a, b, t))
    try:
        yield
    finally:
        _STEP_FORM.reset(token)


def current_step_form():
    """``(a, b, t)`` set by :func:`step_form`, or ``None`` (not inside a march's step)."""
    return _STEP_FORM.get()


def _build_step_spaces(precond, fem, A_step, a, b, t, u=None):
    """Set up the spaces computed from the operator (GenEO, ``jno.space.eigvecs``, a callable) on the step operator
    itself: GenEO's cell matrices combine as ``a M + b J`` at this state, and a build from the representative pattern
    (``M`` and ``A`` merely side by side) would measure them against a different matrix."""
    for s in _specs_in(precond):
        space = getattr(s, "space", getattr(s, "coarse", None))
        computed = callable(space) or hasattr(space, "basis") or getattr(s, "_can_follow", False)
        if computed and getattr(s, "_pattern", None) is None:
            with step_form(a, b, t), linearized_at(u):
                s.build(A_step, fem)


# The arguments the tangent being solved was assembled with: a march's history buffers and load level, a parametric
# solve's values. Set around the driver's solves; a preconditioner that assembles its own cells needs the same ones.
_TANGENT_ARGS = __import__("contextvars").ContextVar("jno_tangent_args", default=None)


@contextlib.contextmanager
def tangent_args(args, t=0.0):
    """Mark the solves inside as being on a tangent assembled with ``args`` at time or load level ``t``."""
    token = _TANGENT_ARGS.set((args, t))
    try:
        yield
    finally:
        _TANGENT_ARGS.reset(token)


def current_tangent_args():
    """``(args, t)`` set by :func:`tangent_args`, or ``None``."""
    return _TANGENT_ARGS.get()


def current_linearization():
    """``(u, frozen)`` set by :func:`linearized_at` around the solve being built, or ``None`` (a linear problem's
    solve, or a driver that does not say: a lagged tangent, a matrix-free step)."""
    return _LINEARIZATION.get()


@contextlib.contextmanager
def gate_suspended(*, record=False):
    """Run a solver call ungated: a preconditioner application, inexact by design. ``record=True`` for a
    solve that is inexact on purpose but still a solve (an inexact-Newton step): its iteration count still
    reaches ``fem.stats``."""
    global _GATE_SUSPENDED, _RECORD_SUSPENDED
    prev = _GATE_SUSPENDED, _RECORD_SUSPENDED
    _GATE_SUSPENDED = True
    _RECORD_SUSPENDED = not record
    try:
        yield
    finally:
        _GATE_SUSPENDED, _RECORD_SUSPENDED = prev


#: Set while ``jno.core`` TRACES its compiled design step (see :func:`poison_gates`): a traced
#: :func:`residual_gate` that fails returns NaN instead of calling back to the host.
_GATE_POISON = False


@contextlib.contextmanager
def poison_gates():
    """Trace a program whose traced residual gates return NaN on failure instead of calling back to the host.

    JAX never writes a program with a host callback to its persistent compilation cache, and every traced gate
    (``jax.debug.callback`` in a ``lax.cond``) is one -- so a design loop's step, which can take many minutes
    to compile, was recompiled on every run. Under this mode a failed gate (relative residual above the hard
    limit, or not finite) makes the solve's result NaN: it reaches every value computed from it, and the
    caller MUST check the program's outputs for finiteness and raise -- ``jno.core.solve`` does, on every step
    it runs this way. What the mode gives up: the failing solve's name and residual in the message (an eager
    evaluation of the same expression reports them), and the warning-level messages of a residual between the
    solver's own tolerance and the hard limit."""
    global _GATE_POISON
    prev = _GATE_POISON
    _GATE_POISON = True
    try:
        yield
    finally:
        _GATE_POISON = prev


#: Convergence failures seen by a TRACED :func:`residual_gate`, drained by :func:`raise_if_gate_failed`
#: at the eager boundary. Raising from inside the callback instead is not reliable: measured, the same
#: refusal propagates on the CPU backend and is SWALLOWED into a log line on GPU, so the residual
#: firewall was silently off on the platform this library targets for real work. Recording is
#: platform-independent; the raise happens where a Python exception is guaranteed to land.
_GATE_FAILURES: list = []


class UnconvergedSolveWarning(RuntimeWarning):
    """A Krylov solve returned without reaching the tolerance it was asked for (but under the hard gate)."""


def gate_rtol_for(tol) -> float:
    """The WARNING level for a solve that was asked for relative tolerance ``tol``.

    The fixed hard gate ``_GATE_RTOL`` alone let a Krylov solve asked for 1e-8 leave on its step cap at
    1.8e-5 and pass in silence -- measured on a degree-2 eddy-current solve, the result was 1.7 % off.
    It cannot simply follow the request and raise, because a consistent SINGULAR system (Stokes with
    its pressure constant, an ungauged curl-curl) floors its residual at round-off far above any tight
    tolerance however long the solve runs, and those solutions are right. So between this level -- 100x
    the request, never tighter than 1e-12 -- and the hard gate the solve WARNS, naming the tolerance it
    missed; above the hard gate it still raises."""
    if tol is None or not np.isfinite(tol) or tol <= 0:
        return _GATE_RTOL
    return float(min(_GATE_RTOL, max(100.0 * float(tol), 1e-12)))


def _warn_unconverged(rel: float, who: str, side: str, soft: float):
    import warnings

    warnings.warn(
        f"{who} ({side}) stopped at relative residual {rel:.1e}, short of the {soft / 100:g} it was asked "
        f"for (warning level {soft:g}): it most likely hit its iteration cap. The result is kept -- on a "
        "consistent singular system the residual floors and the solution can still be right -- but check "
        "it, or raise maxiter / improve the preconditioner.",
        UnconvergedSolveWarning,
        stacklevel=3,
    )


def _gate_message(rel: float, who: str, side: str) -> str:
    advice = (
        "The problem may be singular/ill-posed or need a preconditioner: try jno.solve.lu(), a "
        "precond= spec, or your own solve_fn."
        if side == "forward"
        else (
            "This is the ADJOINT (transpose) solve, not the forward one -- the solution itself is "
            "fine and only the GRADIENT is affected. A Krylov method can break down on A^T where it "
            "converges on A, so reach for a transposable-robust inner solver (jno.solve.gmres(), "
            "jno.solve.lu()) or a preconditioner rather than loosening the tolerance."
        )
    )
    return f"{who} did not solve the system: relative residual {rel:.1e} against a {_GATE_RTOL:g} gate. {advice}"


def _record_unconverged(rel, who: str, side: str, soft: float = None):
    """Callback side of a TRACED gate: record FIRST, then raise.

    Both, because neither alone is enough. Raising from inside a ``jax.debug.callback`` propagates in
    some configurations and is swallowed into a log line in others -- measured on the very same
    refusal, it reaches the caller on the CPU backend and does not on GPU, which left the residual
    firewall silently off on the platform this library targets for real work. So the failure is
    recorded before the raise is attempted, and :func:`raise_if_gate_failed` drains it at the eager
    boundary for the cases where the raise is lost.

    Where the raise DOES propagate it is strictly better -- it lands at the failing solve rather than
    at the end of the enclosing ``fem.solve``, and it is the only signal available under a caller's
    own ``jax.grad``, where jNO has no post-execution hook to drain from.

    Re-checks the residual on the host rather than trusting the branch it was reached from: ``vmap``
    turns the ``lax.cond`` below into a ``select`` that runs both branches, so under a batch this is
    reached on converged solves too, and must record nothing there.
    """
    rel = float(rel)
    if np.isfinite(rel) and rel <= _GATE_RTOL:
        if soft is not None and rel > soft:
            _warn_unconverged(rel, who, side, soft)
        return
    msg = _gate_message(rel, who, side)
    _GATE_FAILURES.append(msg)
    raise RuntimeError(msg)


#: Krylov iteration counts of the linear solves the last ``fem.solve`` ran, in the order they finished:
#: ``[{"who", "side", "iterations"}, ...]`` (#104). ``iterations`` is ``None`` for a solver whose loop does not
#: expose a count (upstream ``jax.scipy`` GMRES), and an entry carries ``"breakdown": True`` when BiCGStab
#: stopped on one. Written by :func:`record_iterations` -- one host callback per solve, never per iteration --
#: and read by ``fem.stats`` once the result is concrete.
LAST_LINEAR_STATS: list = []


def _append_uncounted(_dummy, who: str, side: str):
    LAST_LINEAR_STATS.append({"who": who, "side": side, "iterations": None, "note": "not counted"})


def _append_iterations(k, broke, who: str, side: str):
    k = np.asarray(k)
    entry = {"who": who, "side": side, "iterations": int(k) if k.ndim == 0 else k.astype(int).tolist()}
    if broke is not None and bool(np.any(np.asarray(broke))):
        entry["breakdown"] = True
    LAST_LINEAR_STATS.append(entry)


from jax._src import config as _jax_config  # noqa: E402 -- a jit-keyed config state (see below)

#: Whether a solve TRACED now records its iteration count (one host callback per solve). OFF by default and
#: switched on by ``fem.solve`` only around an eager, steady, non-adaptive solve -- so a march's compiled
#: step, a deferred node evaluated under ``jno.core``, and a solver called directly carry no callback.
#: A JAX config state with ``include_in_jit_key``: the switch is part of every jit cache key, so a program
#: compiled with the callback is never reused where recording is off (a plain Python flag would be baked
#: into whichever trace happened first and leak into the other context through the cache).
_RECORD_ITERATIONS = _jax_config.bool_state(
    "jno_record_linear_iterations",
    False,
    "jNO: record Krylov iteration counts for fem.stats (set by fem.solve; not a user option).",
    include_in_jit_key=True,
    include_in_trace_context=True,
)


def iterations_recorded(on: bool = True):
    """Context manager: solves traced inside record (``on``) or do not record their iteration counts."""
    return _RECORD_ITERATIONS(bool(on))


def iterations_suspended():
    """No iteration counts for solves traced inside: a march (its step makes no host call; its record is
    ``fem.stats["march"]``). Recording is off by default; this keeps a march off even inside a recording solve."""
    return _RECORD_ITERATIONS(False)


def record_iterations(k, who: str, *, side: str = "forward", broke=None):
    """Record a linear solve's iteration count ``k`` for ``fem.stats`` -- eagerly, or from inside a trace.

    A traced count reaches the host through one ``jax.debug.callback`` per solve: the solve's ``x``-only
    return contract is untouched, and the loop itself carries nothing new. ``k=None`` records a solve whose
    count is not available, so its absence is reported rather than silently omitted. Suspended (like the
    residual gate) inside a preconditioner application, which is an inner iteration, not a solve.

    Cost: the callback is a fixed ~0.08 ms (CPU) / ~0.15 ms (GPU) per solve, measured on the default
    Jacobi-BiCGStab -- +7-11% on a 790-DOF solve, unmeasurable (1.000x) at 46,691 DOFs."""
    if _RECORD_SUSPENDED or not _RECORD_ITERATIONS.value:
        return
    if k is None:
        # Still at RUN time: this is usually called while a solve is traced, and a solve traced (the
        # transpose of a custom_linear_solve) is not a solve run, nor is a cached program re-traced.
        from jax._src import core as _core

        if _core.trace_state_clean():
            _append_uncounted(None, who, side)
        else:
            jax.debug.callback(_append_uncounted, jnp.zeros(()), who, side)
        return
    if not any(isinstance(v, jax.core.Tracer) for v in (k, broke)):
        _append_iterations(k, broke, who, side)
        return
    jax.debug.callback(_append_iterations, k, broke, who, side)


def clear_gate_failures():
    """Drop anything recorded by an earlier solve, so a drain cannot report a stale failure."""
    _GATE_FAILURES.clear()


def raise_if_gate_failed():
    """Raise if a traced solve recorded a convergence failure. Call once the result is CONCRETE.

    The callback fires while the compiled program runs, so the caller must have materialised the
    result (``jax.block_until_ready``) before draining, or the failure may not have been recorded yet.
    """
    if not _GATE_FAILURES:
        return
    msgs = list(_GATE_FAILURES)
    _GATE_FAILURES.clear()
    extra = f" ({len(msgs)} failures; first shown)" if len(msgs) > 1 else ""
    raise RuntimeError(msgs[0] + extra)


def _raise_unconverged(rel, who: str, side: str, soft: float = None):
    """Host side of an EAGER gate -- raises directly, since a concrete call has a caller to raise to."""
    rel = float(rel)
    if np.isfinite(rel) and rel <= _GATE_RTOL:
        if soft is not None and rel > soft:
            _warn_unconverged(rel, who, side, soft)
        return
    raise RuntimeError(_gate_message(rel, who, side))


def residual_gate(mv, b, x, who: str, *, side: str = "forward", rtol: float = None):
    """Refuse a linear solve that did not converge -- **under a trace as well as eagerly**.

    ``_maybe_residual_check`` below is concrete-only, and every iterative solve in the library runs
    under ``jit``/``grad`` in anger, so its guard was off exactly when it was needed. Worse, it only
    ever saw the FORWARD solve: ``lax.custom_linear_solve``'s ``transpose_solve`` -- the adjoint every
    gradient flows through -- was unguarded end to end. A Krylov iteration that leaves on its step cap
    returns its last iterate with no signal, so a broken adjoint came back as a plausible number.
    Measured on a 2-D strong-form Poisson: BiCGStab converged on ``A`` (2.9e-05) and diverged to
    5.5e+26 on ``A^T`` on the same problem, and the gradient it produced was wrong by twenty orders.

    The check costs **one extra matvec** with the operator that was actually used -- which is why it
    lives here, inside the solve callback, where ``custom_linear_solve`` has already handed us ``A``
    or ``A^T`` as appropriate, rather than at a call site that only knows one of them.

    Traced values are checked on the host through ``jax.debug.callback``, which raises. The callback
    sits in the failing branch of a ``lax.cond`` so a converged solve never pays for a host
    round-trip -- measured 0.40 ms against 0.26 ms per solve when it fires unconditionally on a small
    dense GMRES, i.e. the transfer, not the extra matvec, is what costs. ``vmap`` turns that ``cond``
    into a ``select`` that runs both branches, so under a batch the callback fires either way; that
    is why :func:`_raise_unconverged` re-checks the residual on the host instead of trusting the
    branch it was reached from. Degrading to "always transfer" under ``vmap`` is slower, not wrong.

    An all-zero right-hand side is skipped: it is the adjoint's "this output has no cotangent" case,
    the relative residual has no scale, and every solver returns zero for it.
    """
    if _GATE_SUSPENDED:  # a preconditioner application -- inexact on purpose, nothing to check
        return x
    bn = jnp.linalg.norm(b)
    rel = jnp.linalg.norm(b - mv(x)) / jnp.where(bn > 0, bn, 1.0)
    rel = jnp.where(bn > 0, rel, 0.0)
    soft = None if rtol is None else float(rtol)  # warning level from gate_rtol_for; the hard gate is fixed
    if not isinstance(rel, jax.core.Tracer):
        _raise_unconverged(rel, who, side, soft)
        return x
    if _GATE_POISON:  # no host callback in this program: a failed solve is NaN, and the caller checks for it
        return jnp.where(jnp.isfinite(rel) & (rel <= _GATE_RTOL), x, jnp.nan)
    ok = rel <= (_GATE_RTOL if soft is None else soft)
    jax.lax.cond(
        jnp.isfinite(rel) & ok,
        lambda _r: None,
        lambda r: jax.debug.callback(_record_unconverged, r, who, side, soft),
        rel,
    )
    return x


def _maybe_residual_check(op: LinearOperator, b, x, who: str, *, rtol: float = 1e-4):
    """Eager-only convergence guard: raise on a garbage solution when values are concrete.

    Under ``jit``/``vmap``/``grad`` (tracers) it is a no-op. Prefer :func:`residual_gate`, which
    checks under a transform as well and covers the transpose solve; this remains for the callers
    that hold an assembled ``op`` and only ever run eagerly.
    """
    if any(isinstance(v, jax.core.Tracer) for v in (x, b)):
        return x
    import numpy as np

    rel = float(jnp.linalg.norm(b - op.mv(x)) / (jnp.linalg.norm(b) + 1e-30))
    if not np.isfinite(rel) or rel > rtol:
        raise RuntimeError(
            f"jno.solve.{who} did not solve the system (relative residual {rel:.1e}); the problem may be "
            "singular/ill-posed or need a preconditioner. Try jno.solve.lu(), a precond= spec, or your own solve_fn."
        )
    return x


class LinearSolver:
    """A configured linear solver: ``solver(A, b, *, M=None, x0=None) -> x``.

    ``M`` is the preconditioner **application** ``v -> M^-1 v``. A ``jno.precond.*`` **spec** is
    accepted too and materialized against ``A`` on the way in, so ``jno.solve.cg()(A, b,
    M=jno.precond.jacobi())`` works without spelling out ``materialize_precond``. A **bare callable**
    is always taken as the applier, never as a ``ctx -> applier`` factory -- as a ``precond=`` slot it
    would be the latter, and nothing about a callable distinguishes the two, so the ambiguous case
    keeps the meaning the Krylov routines already give it. Specs needing eager preparation
    (``jno.precond.form``, which assembles an auxiliary operator) still need ``fem.solve(precond=...)``:
    a direct call has no owning FEM to prepare against.

    ``fn`` receives ``(op: LinearOperator, b, M, x0)``. ``traits`` documents transform support
    (``vmap: "native" | "sequential" | "no"``, ``jit: True | False``) so composition layers (and,
    later, the auto policy) can pick honestly instead of silently host-looping. ``jit=False`` marks
    a solver whose iteration cannot run *inside* a trace -- Chebyshev measures its spectrum bounds
    and branches on the measured values, which a tracer has no answer for.

    ``key`` is the solver's **value identity**: the constructor arguments that change what it does.
    It exists because the compiled slot path (:func:`compose_linear_solve_fn`) hands the spec to
    ``jax.jit`` as a static argument, and ``jax`` keys its compilation cache on ``hash``. Hashing by
    identity would mean ``fem.solve(linear=jno.solve.cg())`` -- the spec written inline, as the docs
    themselves write it -- recompiling on every call: measured 0.4 ms against 83.5 ms on a 513-DOF
    Poisson solve, i.e. far worse than never compiling. With a key, two equivalently configured
    specs are one cache entry.

    A spec with **no** key falls back to identity, and the composer then declines to compile at all.
    That default is deliberate: a key that omits a parameter would serve a cached solve configured
    the *other* way, which is a wrong answer, while no key merely forgoes a speed-up. So a new
    solver is slow until its key is written, never silently wrong.

    Args:
        fn: the solve, ``(op, b, M, x0) -> x``.
        name: display name (``jno.info`` and logs).
        traits: transform support, ``{"vmap": "native" | "sequential" | "no", "jit": bool}``.
        direct: whether it is a direct (factorising) solver.
        key: the value identity (see above); ``None`` disables compiling the slot path.
        settings: the configured options, for reporting.
        accepts_rtol: whether a per-call ``rtol=`` (inexact Newton forcing) is accepted.
    """

    def __init__(
        self,
        fn: Callable,
        *,
        name: str,
        traits: Optional[dict] = None,
        direct: bool = False,
        key: Any = None,
        settings: Optional[dict] = None,
        accepts_rtol: bool = False,
    ):
        self._fn = fn
        # A Krylov solver takes a per-call relative tolerance (``solver(A, b, rtol=eta)``, traced allowed) in
        # place of its configured ``tol``: the inexact-Newton forcing term (``newton_direct``) asks for it.
        self.accepts_rtol = accepts_rtol
        self.name = name
        self.traits = {"vmap": "native", "jit": True, **(traits or {})}
        self.direct = direct  # a direct solver ignores x0 and takes no preconditioner
        # A choice left open until the solve: a callable returning the spec to use, or None (see `at_solve_spec`).
        self.at_solve = None
        self.key = None if key is None else (type(self), name, key)
        # What this spec was configured with, by name: `tol`, `atol`, `maxiter`, and whatever else the
        # method takes (GMRES's `restart`). A caller that runs its own loop rather than calling `fn` --
        # jno.fdm's structured paths, which need the true residual and their own preconditioner -- reads
        # the configuration here instead of unpacking `key` by position or assuming a default.
        self.settings = dict(settings or {})
        # The relative tolerance asked for. Falls back to `key`'s first float for a spec that declares no
        # settings, which is what the older builders pass.
        self.tolerance = self.settings.get("tol")
        if self.tolerance is None and isinstance(key, tuple) and key and isinstance(key[0], float):
            self.tolerance = key[0]

    def __call__(self, A, b, *, M=None, x0=None, rtol=None):
        op = A if isinstance(A, LinearOperator) else LinearOperator(A)
        b = jnp.asarray(b).reshape(-1)
        if self.direct and M is not None:
            raise ValueError(f"jno.solve.{self.name} is a direct solver -- it takes no preconditioner (precond=).")
        # ``M`` is the APPLIER ``v -> M^-1 v``, which is what the Krylov routines want. A caller who
        # hands over a ``jno.precond.*`` SPEC instead means the obvious thing, so materialize it here
        # rather than let it reach `jax.scipy.sparse.linalg` and fail there with "linear operator must
        # be either a function or ndarray" -- an error that names neither the spec nor the fix.
        # Only ``.materialize``-bearing specs convert: a BARE CALLABLE stays an applier, because as a
        # `precond=` slot it would duck-type as a ``ctx -> applier`` factory and the two are
        # indistinguishable by callability alone. Silently guessing wrong there would apply a
        # preconditioner that is not the one asked for.
        if M is not None and hasattr(M, "materialize"):
            M = materialize_precond(M, PrecondContext(op, None))
        if rtol is not None and not self.accepts_rtol:
            raise TypeError(
                f"jno.solve.{self.name} takes no per-call rtol= -- only the Krylov solvers (cg, bicgstab, gmres, "
                "fgmres, minres, cocg) do; configure its tolerance on the spec instead."
            )
        prior = len(_GATE_FAILURES)
        x = self._fn(op, b, M=M, x0=x0) if rtol is None else self._fn(op, b, M=M, x0=x0, rtol=rtol)
        # An EAGER call is a boundary where a Python exception has somewhere to land, so drain the
        # traced gate here. The block is the point: dispatch is asynchronous, so `residual_gate`'s
        # callback has typically not run yet when this returns, and the refusal it raises surfaces
        # only once something materialises the result. That is why the same failing solve raised on
        # the CPU backend (callbacks run inline) and returned a plausible-but-wrong vector on GPU.
        # Skipped when the result is traced -- nothing has executed and there is nothing to drain.
        if not _GATE_SUSPENDED and not isinstance(x, jax.core.Tracer):
            jax.block_until_ready(x)
            if len(_GATE_FAILURES) > prior:
                raise_if_gate_failed()
        return x

    def __eq__(self, other):
        if self.key is None or not isinstance(other, LinearSolver) or other.key is None:
            return self is other
        return self.key == other.key

    def __hash__(self):
        return id(self) if self.key is None else hash(self.key)

    def __repr__(self):
        return f"jno.solve.{self.name}({', '.join(f'{k}={v}' for k, v in self.traits.items())})"


class NonlinearSolver:
    """A configured nonlinear driver: ``driver(residual_fn, u0, *, linear_solve=None, jacobian=None) -> u``.

    ``direct=True`` marks an **assembled-Jacobian, sparse-direct** Newton: it factorizes the assembled
    tangent (``jacobian=`` — a callable ``u -> BCOO``) each step instead of the matrix-free Krylov inner
    solve, so it is robust on indefinite/ill-conditioned systems (Taylor-Hood saddles, stiff drag). It
    composes only where the assembler provides that Jacobian (native nonlinear FEM / the transient
    stepper), which threads it in via ``jacobian=``.

    Args:
        fn: the driver, ``(residual_fn, u0, *, linear_solve, jacobian) -> u``.
        name: display name.
        traits: transform support, as for :class:`LinearSolver`.
        direct: assembled-Jacobian sparse-direct Newton (see above).
        config: the configured options, for reporting.
    """

    def __init__(
        self,
        fn: Callable,
        *,
        name: str,
        traits: Optional[dict] = None,
        direct: Optional[bool] = False,
        config: Optional[dict] = None,
    ):
        self._fn = fn
        self.name = name
        self.direct = direct
        self.traits = {"vmap": "native", "jit": True, **(traits or {})}
        # Every constructor argument, for the repr -- which is the solver's VALUE identity: the compiled-solve
        # caches key on it (`_composed.cache_key`), so two specs that differ in any argument must print
        # differently or the second silently reuses the first's compiled solve.
        self.config = dict(config or {})

    def __call__(self, residual_fn, u0, *, linear_solve=None, jacobian=None, project=None, **carry):
        kw = {"project": project} if project is not None else {}
        return self._fn(residual_fn, u0, linear_solve=linear_solve, jacobian=jacobian, **kw, **carry)

    def __repr__(self):
        return f"jno.solve.{self.name}({', '.join(f'{k}={v!r}' for k, v in self.config.items())})"


def _fem_reductions(fem):
    """The DOF reductions ``u = P u_red`` a solve on ``fem`` may run on, as periodic-format dicts.

    One slot serves every elimination jNO performs -- periodic/Bloch ties, the exact slip ``n·u = 0``
    elimination and hanging-node constraints all build a dict of the same shape onto ``fem._periodic``.
    A complex form solved as its fused real-equivalent ``2n`` block reduces by ``fem._periodic_2n``
    (``blkdiag(P, P)``) instead, so that is a candidate too.
    """
    return [p for p in (getattr(fem, "_periodic", None), getattr(fem, "_periodic_2n", None)) if p is not None]


def _matching_reduction(fem, n):
    """The reduction (a periodic-format dict) whose REDUCED space has ``n`` DOFs and whose per-field full
    offsets are ``fem.blocks``' -- i.e. the one a length-``n`` vector on ``fem``'s system lives in -- or
    ``None``."""
    full = getattr(fem, "blocks", None)
    if full is None or n is None:
        return None
    from .fem_utils import _periodic_blocks

    starts = [int(s.start) for s in full] + [int(full[-1].stop)]
    for per in _fem_reductions(fem):
        _b, off_f, off_r = _periodic_blocks(per)
        if int(off_r[-1]) == int(n) and len(off_f) == len(starts) and [int(o) for o in off_f] == starts:
            return per
    return None


def _field_layout(fem, n):
    """``(slices, red_blocks)``: the per-field slices of a length-``n`` vector on ``fem``'s system.

    ``fem.blocks`` slice the FULL solution -- the layout ``fem.solve`` returns. A reduction (periodic tie,
    slip elimination, hanging nodes) makes the solver work on ``P^T A P`` instead, and it reduces BLOCK-WISE:
    the reduced vector is each field's reduced DOFs concatenated in block order (``off_red``). A
    preconditioner is handed that reduced operator, so slicing it with the full offsets cut it in the wrong
    places -- the last field's slice ran past the end and came back EMPTY (a 3-D periodic Navier-Stokes
    ``triangular`` preconditioner failed with "incompatible shapes (729,), (0,)"), or, where it happened to
    fit, a "block" straddled two fields.

    So the layout is read off the operator's SIZE: ``n`` equal to the full size gives ``fem.blocks``
    (``red_blocks`` is ``None``); equal to a reduction's size gives that reduction's per-field slices, and
    ``red_blocks`` its per-field ``P_i`` dicts (what an auxiliary form on one field's full space is reduced
    with). A size that matches neither is refused by name -- there is no correct way to guess.
    """
    full = getattr(fem, "blocks", None)
    if full is None:
        return None, None
    n_full = int(full[-1].stop)
    if n is None or int(n) == n_full:
        return list(full), None
    n = int(n)
    from .fem_utils import _periodic_blocks

    per = _matching_reduction(fem, n)
    if per is not None:
        blocks, _off_f, off_r = _periodic_blocks(per)
        return [slice(int(off_r[i]), int(off_r[i + 1])) for i in range(len(full))], list(blocks)
    sizes = [int(_periodic_blocks(p)[2][-1]) for p in _fem_reductions(fem)]
    reduced = f" (reduced: {', '.join(str(s) for s in sizes)})" if sizes else ""
    fused = (
        " A complex form is solved as its fused real-equivalent [Re; Im] block, where a field's DOFs are "
        "not one contiguous slice: precondition it with a complex-native block composition (a child such as "
        "jno.precond.ams(), which routes the solve onto the complex operator), or with a whole-system "
        "preconditioner."
        if getattr(fem, "_complex_n", None) is not None
        else ""
    )
    raise ValueError(
        f"jno.precond: the operator being preconditioned has {n} rows, but this system's field blocks cover "
        f"{n_full} DOFs{reduced}, so it cannot be split by field -- a per-field slice would cut it in the "
        f"wrong places.{fused}"
    )


def _field_reduction(block: dict) -> dict:
    """One field's block of a multifield reduction (``{"P", "kept", "vec", "is_selection"}``) as a
    single-field reduction dict -- what ``reduce_matrix_periodic`` takes to form ``P_i^T M P_i``."""
    return {
        "P": block["P"],
        "kept_nodes": block.get("kept"),
        "vec": block.get("vec", 1),
        "is_selection": block.get("is_selection"),
    }


_UNRESOLVED = object()


class PrecondContext:
    """What a preconditioner spec sees at materialization time.

    ``ctx.A`` is the assembled :class:`LinearOperator` (matvec-only on the Jacobian-free
    nonlinear path), ``ctx.fem`` the owning :class:`jno.FEM` (``None`` outside ``fem.solve``),
    ``ctx.diag()`` the operator diagonal. For multifield systems ``ctx.blocks`` are the
    per-field DOF slices **of** ``ctx.A`` (from ``fem.offsets``, or — when a periodic tie, slip
    elimination or hanging-node constraint reduced the system to ``P^T A P`` — the per-field
    slices of that reduced system), ``ctx.block_slice(field)`` resolves a trial symbol (or
    integer index) to its slice, and ``ctx.sub(i, j=None)`` is the ``(i, j)``
    sub-operator as a :class:`LinearOperator` — applied through the *full* operator's matvec
    (embed into block ``j``, extract block ``i``), so it stays sparse/matrix-free; ``diag`` and
    ``dense`` are exact views for ``i == j`` direct/diagonal inner solvers.

    ``ctx.assemble(terms, quad_degree=...)`` assembles an **auxiliary weak form** with the
    ordinary ``jno.fem`` machinery and returns its operator — the "preconditioners are weak
    forms" primitive (weighted mass matrices, low-order proxies, shifted operators). On a
    reduced system the form (assembled on the full finite-element space) is reduced with the
    same ``P`` as ``ctx.A``, so the two act on the same space.

    Args:
        A: the operator being preconditioned.
        fem: the owning :class:`jno.FEM`, or ``None``.
        grid: the structured-grid descriptor, for geometric multigrid.
        mesh: the device mesh of a sharded solve, or ``None``.
    """

    def __init__(self, A: LinearOperator, fem: Any = None, grid: Any = None, mesh: Any = None):
        self.A = A
        self.fem = fem
        self._grid = grid
        # The device mesh of a SHARDED solve (``None`` otherwise): a spec that distributes itself partitions
        # its own data over it (see ``sharding.sharded_solve``).
        self.mesh = mesh
        # The reduction ``u = P u_red`` from the full finite-element space onto the space ``A`` acts on (a
        # periodic-format dict; ``None``: ``A`` is on the full space). Resolved from the FEM for a
        # whole-system context; a per-field child context (``_block_context``) carries its own field's P.
        self._space = _UNRESOLVED
        # The field block this context IS, for a per-field child of a block preconditioner (``None`` for a
        # whole-system context). A child applies what it builds to exactly that block's vector, so an
        # auxiliary form of any other size is an error there -- not so on the whole system, where a user's
        # own block scheme may legitimately build a one-field form and apply it to that field's slice.
        self._field = None

    def _n(self):
        shape = getattr(self.A, "shape", None) if self.A is not None else None
        return None if shape is None else int(shape[0])

    def _space_reduction(self):
        """The reduction mapping the full FE space onto ``A``'s space, or ``None`` (see ``_space``)."""
        if self._space is not _UNRESOLVED:
            return self._space
        n = self._n()
        if n is None:
            return None
        from .fem_utils import _periodic_blocks

        for per in _fem_reductions(self.fem):
            _b, off_f, off_r = _periodic_blocks(per)
            if n == int(off_r[-1]) and n != int(off_f[-1]):
                return per
        return None

    def _on(self, A, grid: Any = None) -> "PrecondContext":
        """A context for another operator on the SAME space as this one (a precision cast, the inner
        solve's own operator), keeping what that space is -- its reduction."""
        ctx = PrecondContext(A, self.fem, grid)
        ctx._space = self._space_reduction()
        ctx._field = self._field
        return ctx

    def _block_context(self, field) -> "PrecondContext":
        """The context a per-field child of a block preconditioner is materialized against: ``sub(field)``,
        on that field's own space -- the field's REDUCED space on a reduced system, so an auxiliary form
        the child assembles on the full field space is reduced with that field's ``P_i``."""
        idx = field if isinstance(field, int) else self.fem.block_index(field)
        ctx = PrecondContext(self.sub(idx), self.fem)
        _slices, red = _field_layout(self.fem, self._n())
        ctx._space = None if red is None else _field_reduction(red[idx])
        ctx._field = idx
        return ctx

    def _to_space(self, op: LinearOperator, *, what: str = "the auxiliary operator") -> LinearOperator:
        """``op``, assembled on the full finite-element space, carried onto the space ``A`` acts on.

        On a reduced system that is the Galerkin reduction ``P^T op P`` with the same ``P`` as ``A`` -- the
        preconditioner then approximates the operator actually being solved. On a whole reduced system a
        form over ONE field's full space (a user's own block scheme, applied to that field's slice) is
        reduced with that field's ``P_i`` when the field is unambiguous. A per-field child context refuses a
        size nothing explains; a whole-system one returns such an operator unchanged, as it always did.
        """
        n = self._n()
        m = None if op.shape is None else int(op.shape[0])
        if n is None or m is None or m == n:
            return op
        red = self._space_reduction()
        if red is not None:
            from .fem_utils import _periodic_blocks, reduce_matrix_periodic

            blocks, off_f, off_r = _periodic_blocks(red)
            target = None
            if m == int(off_f[-1]) and n == int(off_r[-1]):
                target = red
            elif self._field is None and len(blocks) > 1:
                hits = [i for i in range(len(blocks)) if int(off_f[i + 1] - off_f[i]) == m]
                if hits and len({id(blocks[i]["P"]) for i in hits}) == 1:  # one field space: unambiguous
                    target = _field_reduction(blocks[hits[0]])
            if target is not None:
                # CONCRETE even when materialized inside a trace (the matrix-free Newton materializes in its
                # loop body): the form and P are both concrete, and a host-side consumer -- the default
                # factor-once LU, an AMG setup -- needs the reduced matrix as data, not as a tracer.
                with jax.ensure_compile_time_eval():
                    # A complex operator is reduced by the Hermitian P^H op P (P itself is complex under a Bloch tie).
                    mat = reduce_matrix_periodic(
                        target,
                        op.bcoo if op.bcoo is not None else op.dense(),
                        conj=self._is_complex() or _is_complex_op(op),
                    )
                return LinearOperator(mat)
        if self._field is not None:
            raise ValueError(
                f"jno.precond: {what} is {m} x {m}, but the operator it preconditions is {n} x {n}"
                + (" (a reduced system: periodic ties / slip / hanging nodes)" if red is not None else "")
                + ". A form must be written on the same space as the (sub-)system it preconditions -- over "
                "one field's symbols inside block_diag/triangular, over every field for the whole system."
            )
        return op

    def _is_complex(self) -> bool:
        return _is_complex_op(self.A)

    def diag(self):
        """The diagonal of ``ctx.A``."""
        return self.A.diag()

    @property
    def grid(self):
        """Structured-grid descriptor ``{shape, spacing, origin}`` when the operator lives on a regular
        grid (``jno.shape.rect(...).structured().domain()``), else ``None`` — needed by geometric multigrid
        (:func:`jno.precond.gmg`). An explicit override if given, else derived from the owning FEM's
        domain (``ctx.fem.domain.mesh_connectivity["grid"]``)."""
        if self._grid is not None:
            return self._grid
        dom = getattr(self.fem, "domain", None)
        mc = getattr(dom, "mesh_connectivity", None)
        return mc.get("grid") if isinstance(mc, dict) else None

    @property
    def blocks(self):
        """Per-field ``slice``s of ``A`` -- of the REDUCED system when the solve runs on one (see
        :func:`_field_layout`); ``fem.blocks`` itself always slices the full solution.

        Raises:
            TypeError: when there is no per-field block structure.
        """
        blocks, _red = _field_layout(self.fem, self._n())
        if blocks is None:
            raise TypeError("PrecondContext.blocks: no per-field block structure (single field, or no FEM attached).")
        return blocks

    def block_slice(self, field) -> slice:
        """The DOF slice of one field.

        Args:
            field: a trial symbol of the owning FEM, or a block index.

        Returns:
            slice: the field's slice of ``ctx.A``.

        Raises:
            TypeError: if a symbol is given and no FEM is attached.
        """
        if isinstance(field, int):  # plain block index
            return self.blocks[field]
        if self.fem is None:
            raise TypeError("PrecondContext.block_slice: resolving a trial symbol needs the owning FEM.")
        return self.blocks[self.fem.block_index(field)]

    def sub(self, i, j=None) -> LinearOperator:
        """The ``(i, j)`` sub-operator, applied through the full operator's matvec.

        Args:
            i: the row field (symbol or index).
            j: the column field; ``None`` means ``i`` (a diagonal block).

        Returns:
            LinearOperator: the block.
        """
        si = self.block_slice(i)
        sj = si if j is None else self.block_slice(j)
        A = self.A
        n = A.shape[0]

        # A DIAGONAL block is the one a block preconditioner SOLVES (the off-diagonals are only ever
        # applied). Handing it back as matvec-only silently restricted the inner solver to
        # matrix-free methods: `inner(jno.solve.amg())` and `inner(jno.solve.lu())` were refused with
        # "needs an assembled (sparse) operator", which rules out the standard saddle-point recipe --
        # multigrid on the velocity block of a Stokes system. Give it the assembled sub-block instead
        # when the parent operator has one; everything else (mv, diag, dense) then follows for free.
        if sj == si and A.bcoo is not None:
            block = _slice_bcoo(A.bcoo, si, sj)
            if block is not None:
                return LinearOperator(block)

        def _embed(v, s):
            return jnp.zeros((n,), v.dtype).at[s].set(v)

        mv = lambda v: A.mv(_embed(v, sj))[si]
        t_mv = lambda v: A.T.mv(_embed(v, si))[sj]
        diag_fn = (lambda: A.diag()[si]) if sj == si else None
        dense_fn = lambda: A.dense()[si, sj]
        ni = si.stop - si.start
        nj = sj.stop - sj.start
        return LinearOperator.from_matvec(mv, t_mv=t_mv, diag_fn=diag_fn, dense_fn=dense_fn, shape=(ni, nj))

    def assemble(self, terms, *, quad_degree: int | None = None) -> LinearOperator:
        """Assemble an auxiliary weak form as a preconditioner operator (see above).

        Args:
            terms: the weak-form term list, as for ``jno.fem``.
            quad_degree: quadrature degree; ``None`` uses ``jno.fem``'s default.

        Returns:
            LinearOperator: the assembled (and, on a reduced system, reduced) operator.
        """
        return self._to_space(self._assemble_form(terms, quad_degree)[0])

    def _assemble_form(self, terms, quad_degree: int | None = None):
        """``(operator, is_complex)``: the auxiliary form assembled on the FULL finite-element space, not yet
        reduced. A complex form's operator is the fused real-equivalent ``2n`` block ``[[Re,-Im],[Im,Re]]``."""
        import jax.experimental.sparse as jsp

        from ... import fem as _fem_entry

        aux = _fem_entry(list(terms), quad_degree=quad_degree)
        # steady linear, real (mode "linear") OR complex (mode "complex"); transient/nonlinear rejected
        if aux.is_transient or not (aux.is_linear or aux.is_complex):
            raise ValueError(
                "PrecondContext.assemble: the auxiliary preconditioner form must be steady linear (real or complex)."
            )

        def _bcoo(A):
            # small systems may assemble dense; convert NOW (concrete) so a sparse-direct inner
            # solver stays jit-safe when the applier later runs inside a traced Krylov loop
            if hasattr(A, "indices"):
                return A
            return jsp.BCOO.fromdense(jnp.asarray(A.todense() if hasattr(A, "todense") else A))

        if aux.is_complex:
            # A COMPLEX auxiliary operator (e.g. the shifted-Laplacian twin of a complex Helmholtz)
            # must precondition the outer complex solve's 2n real-equivalent system, i.e. the block
            # ``[[Mr,-Mi],[Mi,Mr]]``. This used to rebuild that block by hand from the form's Re/Im legs.
            # It no longer has to: a complex form is FUSED into exactly that 2n block at assembly, so
            # ``aux.A`` already IS it (verified bit-identical to the hand-built version). The remaining
            # complex-specific concern is periodic ties, and only that.
            if getattr(aux, "_periodic", None) is not None:
                raise NotImplementedError(
                    "PrecondContext.assemble: a complex auxiliary form with periodic ties is not supported "
                    "(the outer P-reduction is not mirrored onto the preconditioner block)."
                )
        # On a reduced system (periodic ties, slip, hanging nodes) `ctx.A` is `P^T A P`, while the form was
        # assembled on the full finite-element space; `_to_space` reduces it with the same P so the two act
        # on the same space (a form of any other size -- one field's, inside a user's own block scheme --
        # is returned as assembled).
        if aux.is_complex:
            return LinearOperator(_bcoo(aux.A)), True  # the fused 2n block IS `.A`
        # `.A` is DOCUMENTED dense ("use fem.operator for the raw sparse form on large problems"), so
        # reaching for it here cost n^2 on every auxiliary -- 1.74 GB for a velocity-space mass at
        # 14,739 dofs, which is a preconditioner running out of memory doing the one thing it exists
        # to avoid. Take the sparse operator and only fall back to the dense property.
        raw = getattr(aux, "operator", None)
        if raw is not None:
            A_raw = raw.evaluate(None)[0] if hasattr(raw, "evaluate") else (raw[0] if isinstance(raw, tuple) else raw)
            if hasattr(A_raw, "indices"):  # already a BCOO -- keep it sparse end to end
                return LinearOperator(A_raw), False
        return LinearOperator(_bcoo(aux.A)), False


def _is_complex_op(op) -> bool:
    """Does the (assembled) operator carry complex values? ``False`` for a matrix-free one with no dtype."""
    if op is None:
        return False
    bcoo = getattr(op, "bcoo", None)
    if bcoo is not None:
        return bool(jnp.iscomplexobj(bcoo.data))
    dt = getattr(op, "dtype", None)
    return dt is not None and bool(jnp.issubdtype(dt, jnp.complexfloating))


def materialize_precond(spec: Any, ctx: PrecondContext) -> Callable:
    """Turn a preconditioner spec into the ``v -> M^{-1} v`` applier for this solve."""
    if hasattr(spec, "materialize"):
        return spec.materialize(ctx)
    if callable(spec):  # duck-typed: a bare ``ctx -> apply`` factory
        return spec(ctx)
    raise TypeError(
        f"precond= expects a jno.precond.* spec or a callable (ctx) -> (v -> M^-1 v); got {type(spec).__name__}."
    )


def _spec_children(spec) -> list:
    """The specs directly inside ``spec``, duck-typed: ``.spec`` is a wrapper (``reuse=``), ``.pairs`` a block
    preconditioner's ``(field, spec)`` list, ``.children`` a combination's operands (``+``, ``@``, ``>>``)."""
    out = []
    inner = getattr(spec, "spec", None)
    if inner is not None:
        out.append(inner)
    out.extend(p[1] if isinstance(p, tuple) else p for p in getattr(spec, "pairs", None) or ())
    out.extend(getattr(spec, "children", None) or ())
    return out


def _is_leaf(spec) -> bool:
    """A spec that is not a container (a wrapper, a block preconditioner or a combination)."""
    return not _spec_children(spec)


def _iter_specs(spec):
    """Every spec in a (possibly nested) preconditioner tree (see :func:`_spec_children`). Used to reach
    hooks like ``refresh_from`` wherever they sit -- a solution-dependent Schur form typically lives one
    level down, inside ``triangular``'s pressure pair. A spec shared by several branches (``Q >> M >> Q``)
    is yielded once, so its hook fires once."""
    seen = set()

    def walk(s):
        if s is None or id(s) in seen:
            return
        seen.add(id(s))
        yield s
        for c in _spec_children(s):
            yield from walk(c)

    yield from walk(spec)


def refresh_hooks(precond, sol, fem) -> None:
    """Fire every leaf's ``refresh_from`` (the Picard lag) once, from the concrete solution ``sol``. Leaves
    only: a combination's own ``refresh_from`` forwards to the same leaves and would fire them twice."""
    for s in _iter_specs(precond):
        hook = getattr(s, "refresh_from", None) if _is_leaf(s) else None
        if hook is not None:
            hook(sol, fem)


def prepare_precond(spec: Any, fem: Any) -> None:
    """Run a spec's eager preparation (optional ``spec.prepare(fem)``) once, at compose time.

    Auxiliary-assembly work (``jno.precond.form``) must happen OUTSIDE any trace: on the
    matrix-free nonlinear path ``materialize`` runs inside the Newton/Picard ``while_loop``
    body, where a fresh ``jno.fem`` assembly entangles with the loop tracers (and would
    re-assemble per re-trace anyway). Specs without a ``prepare`` hook need no eager work.
    """
    prep = getattr(spec, "prepare", None)
    if prep is not None and fem is not None:
        prep(fem)


_KRYLOV_SCALE_THRESHOLD = 1e8  # normalize the system only when the operator magnitude is genuinely extreme


def _normalize_extreme_scale(op, b, precond):
    """Guard the Krylov path against extreme operator magnitude. A mass-dominated eddy operator
    (``|A| ~ jωσ ~ 1e12``) makes jax's GMRES Arnoldi break down and return ~0 *regardless of the
    preconditioner* (plain Jacobi stalls identically). Scale the operator and RHS by a concrete scalar
    ``α`` so the iteration runs on an ``O(1)`` system; the solution is invariant (``Â x = b̂ ⟺ A x = b``),
    so nothing downstream changes and no un-scaling is needed.

    Fires ONLY for a **concrete** BCOO operator (a forward solve) whose magnitude exceeds the threshold —
    a traced/parametric operator (its magnitude is a tracer, so ``float(...)`` raises) and a normally
    scaled one are returned untouched. A frozen AMS auxiliary (assembled from the *un-scaled* operator) is
    reset so the coming ``materialize`` re-freezes it from the scaled operator; that reset only happens on
    this concrete forward path, so a traced/parametric network is never disturbed."""
    import math

    import jax.experimental.sparse as jsp

    bc = getattr(op, "bcoo", None)
    if bc is None:
        return op, b
    try:
        alpha = float(jnp.max(jnp.abs(bc.data)))  # concrete forward operator only; a tracer raises here
    except Exception:  # noqa: BLE001 — traced operator: leave the frozen-aux path untouched
        return op, b
    if not math.isfinite(alpha) or alpha <= _KRYLOV_SCALE_THRESHOLD:
        return op, b
    op_scaled = LinearOperator(jsp.BCOO((bc.data / alpha, bc.indices), shape=bc.shape))
    if precond is not None and getattr(precond, "_frozen", None) is not None:
        precond._frozen = None  # re-freeze the AMS auxiliaries from the scaled operator (forward path only)
    return op_scaled, jnp.asarray(b) / alpha


def _shardable(op: LinearOperator, linear, precond) -> bool:
    """Can this slot-composed solve be partitioned across devices?

    The set is narrow, and narrow on purpose -- each exclusion is a case where sharding would either
    fail outright or quietly gather the whole operator back onto one device, which is the worst
    outcome (the memory saving disappears and only the collectives remain).

    * **No assembled matrix** -- a matvec-only or dense operator has no triplet axis to partition.
    * **A direct solver** -- ``lu``/``dense`` factorise the matrix themselves; ``spsolve`` is
      single-device with no batching rule, so there is nothing to distribute.
    * **A preconditioner other than Jacobi** -- the applier is materialised from the assembled
      operator and closes over it (Chebyshev needs matvecs with ``A``, ``form`` holds an auxiliary
      BCOO, ``amg``/``ams`` build host-side through scipy/pyamg). A closed-over array is baked in as
      a compile-time constant and replicated to every device, so sharding the main operator while the
      preconditioner drags a full copy along saves nothing. Jacobi is the exception because it needs
      only the diagonal, and the diagonal is the same scatter-add the matvec already performs -- so it
      is computed *from the sharded triplets* and never touches an assembled matrix.
      Also admitted: a spec that distributes ITSELF (``shardable = True``, :func:`jno.precond.schwarz`),
      materialised inside the sharded run from the sharded operator and handed the device mesh.
    A **traced** operator is covered, by a different mechanism: ``device_put`` cannot place a tracer,
    so the parametric and differentiate-through paths take the ``with_sharding_constraint`` route in
    :func:`~.sharding.constrain_operator` instead of the ``device_put`` + ``in_shardings`` one.

    Anything outside the set falls back silently to the ordinary path. It must not raise: the user
    asked for a solver configuration, not for sharding, and automatic placement is not a request they
    can be held to.
    """
    from ...precond import _Jacobi

    A = op.bcoo
    if A is None:
        return False
    if getattr(linear, "direct", False):
        return False
    # ...and a spec that distributes ITSELF: it is materialised inside the sharded run, from the sharded
    # triplets, and partitions its own data over the device mesh (jno.precond.schwarz: one block of
    # subdomains per device).
    return precond is None or isinstance(precond, _Jacobi) or bool(getattr(precond, "shardable", False))


def _is_traced(A) -> bool:
    """Is this operator's data a tracer? Decides which of the two sharding mechanisms applies."""
    return isinstance(A.data, jax.core.Tracer) or isinstance(A.indices, jax.core.Tracer)


def _compilable(linear, precond) -> bool:
    """Can this slot pair run as ONE compiled function, cached across ``fem.solve()`` calls?

    Both halves must clear two independent bars, and both default to "no" so that an unrecognised or
    newly added slot is merely eager rather than quietly broken.

    * It must **trace**. ``jacobi`` materialises from the traced operator's diagonal;
      ``amg``/``ams``/``form`` assemble an auxiliary operator host-side through scipy/pyamg, and
      ``chebyshev`` (either as a solver or as a preconditioner) branches on measured spectrum bounds
      -- a tracer has no answer for ``if hi <= 0``. Solvers declare this as the ``jit`` trait,
      preconditioners as :attr:`_Spec.traceable`.
    * It must have a stable **value key**. ``jax.jit`` caches on the hash of its static arguments, so
      a spec that hashes by identity would compile once per call -- the very cost this is buying off.
      See :class:`LinearSolver` for the measurement.

    A wrong "yes" would surface as a trace error at solve time, or worse as a cache hit on a
    differently configured solver; a wrong "no" costs only the speed-up. Hence the asymmetry.
    """
    # Read both slots through `getattr`: the documented extension contract lets a **bare callable**
    # stand in for either spec, and a bare callable has neither declaration -- so it lands on the
    # eager path, which is the right answer for code jNO knows nothing about.
    if not getattr(linear, "traits", {}).get("jit", True) or getattr(linear, "key", None) is None:
        return False
    return precond is None or (getattr(precond, "traceable", False) and getattr(precond, "key", None) is not None)


class _StateKeyed:
    """A preconditioner as a STATIC jit argument, compared by structure (``repr`` + state signature) -- its
    built arrays travel as a separate traced argument (see :func:`precond_state`)."""

    __slots__ = ("spec", "_k")

    def __init__(self, spec):
        self.spec = spec
        _specs, states, tags = precond_state(spec)
        self._k = (repr(spec), getattr(spec, "key", None) if not _specs else None, state_signature(states, tags))

    def __eq__(self, other):
        return isinstance(other, _StateKeyed) and self._k == other._k

    def __hash__(self):
        return hash(self._k)


@partial(jax.jit, static_argnames=("linear", "keyed"))
def _composed_compiled_stated(A, b, x0, states, *, linear, keyed):
    specs = precond_state(keyed.spec)[0]
    with bound_state(specs, states):
        return _composed_compiled.__wrapped__(A, b, x0, linear=linear, precond=keyed.spec)


@partial(jax.jit, static_argnames=("linear", "precond"))
def _composed_compiled(A, b, x0, *, linear, precond):
    """The slot-composed linear solve, COMPILED -- and cached by ``jax.jit`` across ``fem.solve()``
    calls rather than by hand.

    The slot path called its Krylov solver from eager Python, so every iteration paid dispatch. What
    removing that is worth depends on the DEVICE, and in a way worth stating because it is not
    obvious: eager cost is host-bound (the Python dispatch per iteration), so it barely moves between
    machines, while compiled cost is device-bound. The ratio therefore tracks how fast the GPU is.

    Measured on an RTX 3070 at n=13759 -- ``bicgstab+jacobi`` 114.1 -> 18.1 ms (6.3x), ``cg+jacobi``
    97.5 -> 14.5 (6.7x), ``minres+jacobi`` 115.2 -> 20.2 (5.7x), ``gmres+jacobi`` 398.4 -> 183.2
    (2.2x), ``fgmres+jacobi`` 536.3 -> 300.8 (1.8x). On CPU, 1.8-4.2x. On a faster GPU the same
    ``bicgstab+jacobi`` was 104.7 -> 6.3 ms (16.6x) at n=13861: nearly the same EAGER cost, a 3x
    quicker compiled one. ``fgmres`` gains least everywhere -- it is jNO's own restart loop, so more
    of its time was always arithmetic rather than dispatch. Answers are unchanged (max |diff| 1.4e-12
    down to 3e-16).

    This has to live at MODULE level. Wrapping the closure inside ``compose_linear_solve_fn`` looks
    equivalent and is not: ``FEM.solve`` re-composes on every call, so the wrapper would be a new
    function object each time, miss ``jax.jit``'s cache, and recompile -- measured 115 ms against
    5.9 ms for the same callable reused, i.e. slower than not compiling at all. One module-level
    function with the slots as STATIC arguments means jax's own cache spans calls, with no hand-rolled
    memo to keep coherent. That only works because the specs hash by VALUE (:class:`LinearSolver`);
    with identity hashing, module level or not, an inline ``linear=jno.solve.cg()`` recompiles.

    Staleness is handled by the same mechanism rather than by bookkeeping: the specs are static, so a
    different solver is a different cache entry, while ``A``/``b`` are traced, so a changed operator
    re-runs the compiled graph -- the Jacobi diagonal is recomputed from the new values, not reused.
    Only host-side preconditioner setup would break that, which is exactly what :func:`_compilable`
    excludes; ``prepare_precond`` stays eager in the composer.

    There is deliberately no ``fem`` argument. Nothing that gets here needs one -- a traceable
    preconditioner builds from the operator by definition -- and holding a FEM object as a static
    argument would key the cache on a problem that is rebuilt each sweep step, recompiling every
    time and pinning every FEM ever solved in ``jax``'s compilation cache.
    """
    op = LinearOperator(A)  # the triplets arrive as jit ARGUMENTS; the wrapper is rebuilt inside
    M = materialize_precond(precond, PrecondContext(op, None)) if precond is not None else None
    return linear(op, jnp.asarray(b).reshape(-1), M=M, x0=x0)


def at_solve_spec(linear):
    """The spec to solve with: ``linear``, unless it left a choice open until the solve (``jno.solve.lu()``)."""
    pick = getattr(linear, "at_solve", None)
    return linear if pick is None else pick()


def compose_linear_solve_fn(linear, precond, x0, fem=None, shard=None) -> Callable:
    """Compose the linear-mode slots into the classic ``(A, b) -> x`` ``solve_fn`` contract.

    The composed callable is handed to the *existing* dispatch (plain / periodic-reduced /
    parametric ``FemLinearSystem`` / complex real-block), so every path keeps its current
    reduction and implicit-differentiation behaviour. It accepts the assembler's BCOO operator
    directly -- no densification.

    This is the single ``LinearOperator`` construction point for **every** slot-composed linear
    solve, so partitioning it here covers all the Krylov solvers at once rather than one at a time.
    It cannot be a decorator around ``linear``, though: ``composed`` closes over the operator, while
    sharding requires ``data``/``indices`` to arrive as ``jit`` *arguments* (a closed-over array is
    replicated to every device, giving right answers with zero collectives and zero memory saving).
    So the call structure is inverted -- the triplets are threaded in as arguments and the matvec is
    rebuilt as a ``segment_sum`` inside. See :func:`_shardable` for what is and is not covered.
    """
    if linear is None:
        from ... import solve as _solve_ns

        linear = _solve_ns.bicgstab()  # matches the historic matrix-free default
    linear = at_solve_spec(linear)
    if precond is not None:
        prepare_precond(precond, fem)  # eager auxiliary assembly (safe for traced/parametric solves)
    x0_flat = None if x0 is None else jnp.asarray(x0).reshape(-1)

    from .sharding import resolve_devices

    devices = resolve_devices(shard)
    # `None`/`True` mean "automatic"; anything else is an explicit request. Only an explicit one may
    # shard a TRACED operator -- see the comment at the traced branch below for why that distinction
    # is a safety property and not caution.
    shard_explicit = shard is not None and shard is not True

    def composed(A, b):
        op = A if isinstance(A, LinearOperator) else LinearOperator(A)
        # Extreme-magnitude systems (the physical eddy regime) break the Krylov Arnoldi; scale to O(1)
        # first — solution-invariant, and a no-op for normally scaled / traced operators.
        op, b = _normalize_extreme_scale(op, b, precond)
        rhs = jnp.asarray(b).reshape(-1)
        _traced = _shardable(op, linear, precond) and _is_traced(op.bcoo)
        if devices and _traced and shard_explicit:
            # Parametric / differentiate-through: we are already INSIDE a trace, so there is no jit
            # boundary of ours to hang `in_shardings` on -- and adding one would close over the
            # operator, which constant-folds and replicates it. `with_sharding_constraint` partitions
            # the same axis from inside the trace instead, and gradients flow through.
            #
            # OPT-IN ONLY, and that is a safety property rather than caution. Inside a trace we are a
            # guest in someone else's computation, and a sharding constraint must agree with the
            # device commitments of every other value in that jit. Under `crux` it does not: the
            # optimiser's parameters arrive committed to one device while our constraint spans all of
            # them, and JAX rejects the mix. That conflict cannot be detected in advance
            # (`get_abstract_mesh()` is empty there) and cannot be caught locally -- it surfaces when
            # the OUTER jit compiles, long after this function returned -- so there is no fallback to
            # write. Automatic placement must never be able to fail a user's compile, so `shard=None`
            # leaves traced operators alone; an explicit `shard=N` is a request we can honour and the
            # user can diagnose.
            from .sharding import constrain_operator

            n = int(op.shape[0])
            matvec, diag_fn = constrain_operator(op.bcoo, devices)
            mf = LinearOperator.from_matvec(matvec, diag_fn=diag_fn, shape=(n, n))
            if getattr(precond, "shardable", False):
                # Factored from the operator's values (not its matvec), partitioned over the same mesh.
                from .sharding import operator_mesh

                M = materialize_precond(precond, PrecondContext(op, fem, mesh=operator_mesh(devices)))
            else:
                M = materialize_precond(precond, PrecondContext(mf, fem)) if precond is not None else None
            return linear(mf, rhs, M=M, x0=x0_flat)
        if devices and not _traced and _shardable(op, linear, precond):
            from .sharding import jacobi_from_diagonal, sharded_solve

            n = int(op.shape[0])

            def _run(matvec, r, M, guess):
                return linear(LinearOperator.from_matvec(matvec, shape=(n, n)), r, M=M, x0=guess)

            from ...precond import _Jacobi

            is_jacobi = isinstance(precond, _Jacobi)
            return sharded_solve(
                op.bcoo,
                rhs,
                _run,
                devices,
                precond_fn=jacobi_from_diagonal if is_jacobi else None,
                precond_spec=None if (precond is None or is_jacobi) else precond,
                fem=fem,
                x0=x0_flat,
            )
        M = materialize_precond(precond, PrecondContext(op, fem)) if precond is not None else None
        context = getattr(fem, "_linear_solver_context", None)  # jno.fdm has none: the solver goes without
        if context is not None and getattr(linear, "traits", {}).get("solver_context"):
            # what a direct solver may know beyond the values: the operator's pattern (concrete, for a
            # factorisation planned inside a trace) and whether it is a fused complex block
            op.solver_context = context()
        return linear(op, rhs, M=M, x0=x0_flat)

    if not _compilable(linear, precond):
        return composed

    def composed_jit(A, b):
        """The compiled path, with the cases it must hand back to ``composed`` untouched.

        A **matrix-free or dense-wrapped** operator arrives as a ``LinearOperator``, which is not a
        pytree and so cannot be a ``jit`` argument at all (its matvec is a Python closure).

        A **sharded** solve compiles itself, with ``in_shardings`` on the triplets; compiling it again
        from here would close over the operator and replicate it, which is how sharding silently
        becomes a full copy per device.

        **Extreme magnitude** is why the scaling guard runs out here rather than inside. It fires only
        on a *concrete* operator -- ``float(max|A|)`` on a tracer raises, and it reads that as "traced,
        leave alone". Inside the compiled function every operator is a tracer, so an eddy-regime
        ``|A| ~ 1e12`` would sail past the guard into the Arnoldi breakdown it exists to prevent. The
        scaling is host-side work on one scalar, so hoisting it costs nothing.

        The **convergence guard** is hoisted for the same reason, and it is the subtler of the two.
        Every Krylov solver ends in :func:`_maybe_residual_check`, which needs a concrete residual and
        steps aside on a tracer -- so compiling the solver does not disable the check loudly, it
        disables it silently, trading "raise rather than return garbage" for the speed. A solve that
        exhausts its iteration budget then returns an unconverged vector as if it had succeeded.
        Re-running it out here on the result costs one matvec against hundreds of iterations, and the
        split is the same one the default steady-linear path makes.
        """
        if isinstance(A, LinearOperator):
            return composed(A, b)
        from .matvec_format import prime

        prime(A)  # CSR or COO, measured on THIS operator before the compiled solve traces it
        op = LinearOperator(A)
        if devices and _shardable(op, linear, precond):
            return composed(A, b)
        op, rhs = _normalize_extreme_scale(op, b, precond)
        # Re-decide AFTER the scaling guard, because that guard MUTATES the preconditioner: on an
        # extreme-magnitude operator it drops a frozen AMS auxiliary so the coming materialize
        # re-freezes from the scaled matrix. That un-freezes the very state `_compilable` keyed on at
        # compose time, and materialising an unfrozen AMS inside the trace means scipy on a tracer.
        if not _compilable(linear, precond):
            return composed(A, b)
        rhs = jnp.asarray(rhs).reshape(-1)
        mat = op.bcoo if op.bcoo is not None else A
        _states = precond_state(precond)[1]
        if _states:  # built arrays as arguments: a rebuilt spec of the same shapes reuses the program
            x = _composed_compiled_stated(mat, rhs, x0_flat, _states, linear=linear, keyed=_StateKeyed(precond))
        else:
            x = _composed_compiled(mat, rhs, x0_flat, linear=linear, precond=precond)
        if (getattr(linear, "settings", None) or {}).get("truncate"):
            return x  # `truncate=True`: the iterate is wanted as it is, converged or not
        return _maybe_residual_check(op, rhs, x, getattr(linear, "name", "solve"))

    return composed_jit


def compose_nonlinear_solve_fn(nonlinear, linear, precond, fem=None) -> Callable:
    """Compose the nonlinear-mode slots into the ``(residual_fn, u0) -> u`` ``solve_fn`` contract.

    The default ``newton()`` (``direct=None``) hands the inner linear solve the ASSEMBLED tangent
    wherever the assembler provides one, so a ``precond=`` spec materializes against an assembled
    operator (``jacobi`` included). On the **matrix-free** paths -- ``newton(direct=False)``,
    ``picard()``, or a problem with no assembled tangent -- each outer iteration linearizes the
    residual into a JVP matvec ``J(u_k) v``, and the spec is materialized *per linearization*
    against that matvec-only operator (wrapped with the system size, so block slicing and
    power-iteration bounds work). The same preconditioned solve serves the
    implicit-differentiation tangent/adjoint solve of ``custom_root``.

    What composes on the matrix-free paths: ``form`` (auxiliary operators assemble independently -- and are cached,
    so the assembly happens once even though materialization runs per iteration),
    ``inner(<krylov>)``, ``chebyshev`` (bounds by power iteration on the JVP), a **pre-built**
    ``amg`` (``spec.build(A_representative)``), and ``block_diag``/``triangular`` over those.
    ``jacobi`` composes there too when the assembler provides a diagonal-only pass (the native FEM
    assembler does): the matrix-free Newton hands its operator ``diag J(u)`` without the matrix.
    What cannot: specs that need the assembled matrix -- ``lu``/``dense`` inner solvers on sub-blocks,
    or ``jacobi`` on a residual with no diagonal pass -- these raise their own targeted errors when
    materialized.

    An unbuilt ``amg`` (any leaf whose setup cannot run under a trace) composes anyway: it is frozen
    ONCE, eagerly, from the assembled tangent at the entry iterate ``x0``, outside the Newton
    ``while_loop`` (:func:`_freeze_precond_for_newton`) -- on a **transient march** from the step tangent
    at the initial state, outside the scan (:func:`_freeze_precond_for_march`). A frozen preconditioner
    changes how fast each Krylov solve converges, never what Newton converges to.

    **A DIRECT ``linear=`` slot picks the direct Newton.** ``lu``/``dense``/``amg`` need an assembled
    matrix, and a matrix-free tangent has none to give them, so pairing one with the matrix-free
    Newton cannot work -- it used to surface as ``LinearOperator.dense(): a matvec-only operator
    cannot densify`` from six frames inside the Krylov loop, on the perfectly reasonable
    ``fem.solve(linear=jno.solve.lu(backend="host"))`` over a nonlinear or transient problem. jNO already
    has the path that honours it (``newton(direct=True)``, which assembles the tangent), so the
    default nonlinear driver follows the linear slot instead of crashing inside it. An EXPLICIT
    matrix-free ``nonlinear=`` with a direct ``linear=`` is a genuine contradiction and says so.
    """
    from ... import solve as _solve_ns

    linear = at_solve_spec(linear)

    # ``LinearSolver.direct`` is exactly the "needs an assembled operator" flag: lu, dense, amg.
    needs_assembled = bool(getattr(linear, "direct", False))
    if nonlinear is None:
        # the assembled tangent by default (direct=None); a direct linear slot pins the sparse-direct mode
        nonlinear = _solve_ns.newton(direct=True if needs_assembled else None)
    elif needs_assembled and getattr(nonlinear, "direct", False) is False:
        raise ValueError(
            f"fem.solve: linear={getattr(linear, 'name', linear)!r} is a DIRECT solver and needs the "
            f"assembled tangent, but nonlinear={getattr(nonlinear, 'name', nonlinear)!r} linearizes "
            "matrix-free (a JVP), so there is no matrix to factorize. Use "
            "nonlinear=jno.solve.newton(direct=True) to assemble the tangent, or an iterative "
            "linear= (cg/bicgstab/gmres/fgmres)."
        )

    # A nonlinear spec may need eager setup against the assembled problem, for the same reason a precond
    # spec does: it must not happen inside the traced Newton loop. ``jno.solve.staggered`` uses it to
    # resolve the trial symbols it was given into DOF blocks — information the driver protocol
    # (``residual_fn, u0``) deliberately does not carry.
    _prep = getattr(nonlinear, "prepare", None)
    if _prep is not None and fem is not None:
        _prep(fem)

    solver = None
    if linear is not None or precond is not None:
        solver = linear if linear is not None else _solve_ns.bicgstab()  # historic matrix-free default
        if precond is not None:
            prepare_precond(precond, fem)  # aux assembly now, NOT inside the traced Newton loop

    def _inner_with(pc):
        def inner(operator, rhs, rtol=None):
            # The direct Newton hands us the ASSEMBLED tangent, the matrix-free one a JVP callable.
            # ``LinearOperator`` is the uniform handle over both, so the same composed inner serves
            # either -- an assembled operator keeps its ``.bcoo``/``.diag()``, which is the whole
            # point of routing a direct solver here.
            n = rhs.shape[0]
            # A matrix-free tangent may carry its assembled DIAGONAL (`diag_fn`, the assembler's diagonal-only
            # pass): `jno.precond.jacobi()` then works without the matrix.
            op = (
                LinearOperator.from_matvec(operator, shape=(n, n), diag_fn=getattr(operator, "diag_fn", None))
                if callable(operator) and not hasattr(operator, "shape")
                else LinearOperator(operator)
            )
            if getattr(operator, "sem_fn", None) is not None:  # spectral-element preconditioners' data (sem_precond)
                op.sem_fn = operator.sem_fn
            M = materialize_precond(pc, PrecondContext(op, fem)) if pc is not None else None
            # ``rtol``: the inexact-Newton forcing term for this step, taken by the Krylov solvers only.
            return solver(op, rhs, M=M) if rtol is None else solver(op, rhs, M=M, rtol=rtol)

        inner.accepts_rtol = bool(getattr(solver, "accepts_rtol", False))
        return inner

    inner = None if solver is None else _inner_with(precond)

    def _composed(residual_fn, u0, *, jacobian=None, project=None, **carry):
        # Solution-dependent preconditioner refresh -- the Picard lag. Every Newton driver's loop is
        # a ``lax.while_loop``, so the per-step iterate is a tracer no host assembly can see; the
        # solve's ENTRY iterate (warm start / previous march step) is the one concrete solution a
        # solution-dependent auxiliary form can be assembled from, and it is refreshed here, once
        # per composed invocation. A fully traced caller passes a tracer and skips the refresh --
        # the spec then raises its own loud error at materialization if it was never assembled.
        lin = inner
        if precond is not None and fem is not None and not isinstance(u0, jax.core.Tracer):
            refresh_hooks(precond, u0, fem)
            # A spec whose setup needs a CONCRETE matrix (an unbuilt amg: pyamg; ilu: scipy) cannot set up
            # inside the loop; it is built ONCE, eagerly, from the tangent at the entry iterate. Everything
            # else keeps materializing per linearization, exactly as before.
            if getattr(precond, "host_setup", False):
                lin = _inner_with(_freeze_precond_for_newton(precond, fem, u0, jacobian))
        return nonlinear(residual_fn, u0, linear_solve=lin, jacobian=jacobian, project=project, **carry)

    # A carried tangent (a march, step to step) is honoured by a driver that keeps its tangent (reuse=True).
    _traits_nl = getattr(nonlinear, "traits", None) or {}
    _composed.carries_tangent = bool(_traits_nl.get("carries_tangent", False))
    # ...and hands back its own residual norms (a march reports them per step instead of re-evaluating).
    _composed.reports_info = bool(_traits_nl.get("reports_info", False))
    # A direct (assembled-Jacobian) Newton needs the step Jacobian threaded in; flag it so the caller
    # (SemidiscreteTimeBlock.step) builds ``M/dt + jacobian`` and passes it via ``jacobian=``.
    # ``direct=None`` (newton's default) assembles the tangent whenever one is offered, so it wants it too.
    _composed.wants_jacobian = getattr(nonlinear, "direct", False) is not False
    # ...but only ``direct=True`` cannot run WITHOUT one. A caller that cannot assemble the tangent (the
    # compiled load-path contact march, whose gap tables are traced) may still use the others matrix-free.
    _composed.needs_jacobian = getattr(nonlinear, "direct", False) is True
    # The matrix-free Newton takes no matrix, but preconditions with the assembler's DIAGONAL when there is one.
    _composed.wants_jacobian_diag = getattr(nonlinear, "direct", None) is False
    # An over-relaxed driver steps past its sub-solve's answer and needs the box projector to stay
    # feasible; the `bounds` wrapper is the only thing that owns one.
    _composed.wants_project = bool(getattr(nonlinear, "wants_project", False))
    # The driver's own convergence tolerances, forwarded so a caller that runs it inside a trace (the
    # load-path march's ``lax.scan``, where the driver's eager check self-disables) can re-check the
    # result outside the trace against the tolerance the user actually configured.
    _traits = getattr(nonlinear, "traits", None) or {}
    if "rtol" in _traits and "atol" in _traits:
        _composed.tolerances = (float(_traits["rtol"]), float(_traits["atol"]))
    # A stable identity for the composed solver, by VALUE rather than by object. `fem.solve` composes a
    # fresh one on every call, so anything caching a compiled solve against `id(solve_fn)` would miss
    # every time and re-stage -- which is exactly what happened, and cost the parametric solve its whole
    # advantage. The specs' reprs describe the solver completely, which is what "the same solver" means.
    # ...and by the SHAPE of what its preconditioner has built: the arrays themselves are arguments of the
    # compiled solve (`precond_state`), so a spec rebuilt between solves reuses the program with its new arrays.
    _composed.precond = precond
    _ps = precond_state(precond)
    _composed.cache_key = ("nl", repr(nonlinear), repr(linear), repr(precond), state_signature(_ps[1], _ps[2]))
    return _composed


def _uncached(spec):
    """Strip ``reuse=`` wrappers from a spec tree, keeping the structure around them.

    A march that honours a cadence rebuilds once per chunk, so the wrapper's own "every k-th
    materialization" counter must not apply on top: with chunks of k steps it would rebuild every k
    CHUNKS, i.e. every k^2 steps, and the setup the user asked to refresh every k steps would go stale
    exactly as before. The chunk length is the policy; the wrapper's memoisation is what it replaces.
    """
    inner = getattr(spec, "spec", None)
    if inner is not None and hasattr(spec, "refresh"):
        return _uncached(inner)
    pairs = getattr(spec, "pairs", None)
    if pairs:
        return type(spec)([(f, _uncached(child)) for f, child in pairs])
    children = getattr(spec, "children", None)
    if children:
        return spec._rebuilt([_uncached(c) for c in children])
    return spec


def _refresh_cadence(precond):
    """Steps between preconditioner rebuilds, from ``reuse=k`` on the preconditioner.

    That spelling already documents this exact policy -- "an ``int k`` rebuilds every k-th
    materialization -- the cadence policy for a Newton loop or transient march whose operator values
    drift step by step" -- so honouring it needs no new argument anywhere. ``reuse=False`` / ``True``
    (rebuild every solve / keep it) leave the march as a single scan.
    """
    for spec in _specs_in(precond):
        r = getattr(spec, "refresh", None)
        if isinstance(r, bool) or not isinstance(r, int):
            continue
        if r > 0:
            return int(r)
    return None


def _specs_in(spec):
    """Every spec in a (possibly nested) preconditioner tree (see :func:`_spec_children`). A tree is
    non-traceable as soon as ONE leaf is, so the whole tree has to be walked rather than just its root."""
    yield from _iter_specs(spec)


# ---- a built preconditioner's arrays as ARGUMENTS of a compiled solve -----------------------------------
# A compiled solve that closed over a built preconditioner baked its arrays in as constants: a spec rebuilt
# between solves (an optimisation loop refreshing its AMG) then either hit the old program and was silently
# ignored, or -- keyed by identity -- compiled a new program per rebuild (~7 s at 100k DOFs) and kept every
# one with its hierarchy until the card ran out of memory. Passed as arguments instead, a rebuild with the
# same shapes reuses the program with the new arrays. The state is bound by POSITION in the spec tree: the
# program holds the spec objects of its first trace, a later call hands in another object's arrays.
_STATE_OVERRIDE: dict = {}  # id(spec) -> its traced state, while a compiled solve is being traced


def precond_state(precond):
    """``(specs, states, tags)`` for every spec in ``precond`` holding BUILT arrays a compiled solve takes as
    arguments -- a built ``amg``'s levels, a kept (``reuse=``) spec's stored applier. ``tags`` name what is
    not in the arrays' shapes (a kept applier's computation), so two states share a program only when their
    computation is the same. A spec with state covers what it wraps."""
    specs, states, tags = [], [], []

    def walk(s):
        get = getattr(s, "_state", None)
        st = get() if callable(get) else None
        if st is not None:
            specs.append(s)
            states.append(st)
            tag = getattr(s, "_state_tag", None)
            tags.append(tag() if callable(tag) else None)
            return
        for c in _spec_children(s):
            if not any(c is k for k in specs):  # a child shared by two branches (`Q >> M >> Q`) is one state
                walk(c)

    if precond is not None:
        walk(precond)
    return specs, states, tags


def state_signature(states, tags) -> tuple:
    """What a compiled solve's program depends on in ``states``: tree structure, leaf shapes and dtypes, tags."""
    leaves, tree = jax.tree_util.tree_flatten(states)
    return (str(tree), tuple((tuple(jnp.shape(x)), str(jnp.result_type(x))) for x in leaves), tuple(tags))


class bound_state:
    """``with bound_state(specs, states):`` -- each spec materializes from ``states`` (traced) while inside."""

    def __init__(self, specs, states):
        self.pairs = list(zip(specs, states))

    def __enter__(self):
        self.prev = [(id(s), _STATE_OVERRIDE.get(id(s), _MISS_STATE)) for s, _ in self.pairs]
        for s, st in self.pairs:
            _STATE_OVERRIDE[id(s)] = st
        return self

    def __exit__(self, *exc):
        for k, v in self.prev:
            if v is _MISS_STATE:
                _STATE_OVERRIDE.pop(k, None)
            else:
                _STATE_OVERRIDE[k] = v
        return False


_MISS_STATE = object()


def precond_compiles(spec) -> bool:
    """Whether a solve holding ``spec`` may be compiled once and reused across ``fem.solve`` calls.

    Not when anything in the tree holds state built from CONCRETE values that a reused program would keep
    stale: a ``refresh_from`` hook (a Picard-lagged form, re-assembled from each solve's entry iterate) or
    a leaf set up on the host per solve (a plain ``amg``/``ilu``: "(re)built at each solve"). Everything
    else is materialized inside the trace from the operator it is handed (``jacobi``), or is frozen on
    request and already built (``amg(reuse=True)`` after its first solve, which runs eagerly to build) --
    and a compiled solve reusing it is exactly what was asked for."""

    def ok(s) -> bool:
        if getattr(s, "refresh_from", None) is not None:
            return False
        child = getattr(s, "spec", None)
        if child is not None and getattr(s, "traceable", False):
            return True  # a frozen cache that has built: no setup left, whatever it wraps
        if _is_leaf(s):
            return bool(getattr(s, "traceable", True))
        return all(ok(c) for c in _spec_children(s))

    return spec is None or ok(spec)


class _FrozenMarchPrecond:
    """A preconditioner applier materialized ONCE, outside the trace, and reused by every step.

    Wraps the applier as a bare ``ctx -> apply`` spec (the duck type ``materialize_precond`` already
    accepts), so nothing downstream needs to know a march is what it came from.
    """

    __slots__ = ("_apply", "_of", "_n")

    def __init__(self, apply, of, n=None):
        self._apply, self._of, self._n = apply, of, n

    def __call__(self, ctx):
        m = getattr(ctx, "_n", lambda: None)()
        if self._n is not None and m is not None and m != self._n:
            # A driver that solves SUB-systems (jno.solve.staggered sweeps one field group at a time) hands the
            # inner solve a smaller operator than the tangent this was built from; applying it would fail
            # deep inside the Krylov loop with a broadcasting error.
            raise ValueError(
                f"fem.solve(precond={self._of!r}): this preconditioner was built once, from the {self._n} x "
                f"{self._n} tangent, but is being applied to a {m} x {m} system (a driver that solves "
                "sub-systems, e.g. jno.solve.staggered). Use a traceable preconditioner there "
                "(jno.precond.jacobi()), or staggered(direct=True) with a linear= slot."
            )
        return self._apply

    def __repr__(self):
        return f"frozen-for-march({self._of!r})"


def _freeze_precond_for_march(precond, fem, block, state=None, scale=None):
    """Materialize a NON-traceable preconditioner once, from the step tangent at the initial state.

    ``spec.traceable`` is the library's own word for "can materialize inside a trace". ``jacobi`` reads
    its diagonal off the traced operator and is left exactly as it was; ``amg``/``ilu`` run a host-side
    setup (pyamg, scipy) that a tracer cannot reach, and used to die several frames inside the Newton
    loop with "AMG setup needs a concrete matrix but got a traced one" -- on the perfectly reasonable
    ``fem.solve(precond=jno.precond.amg())`` over a transient problem.

    The tangent drifts as the march proceeds; the hierarchy built here does not follow it. That is the
    standard frozen-preconditioner trade and it is always CORRECT: a preconditioner changes how fast the
    Krylov solve converges, never what it converges to. It is also what the LINEAR transient path already
    does one branch below, where the step operator is formed once and materialized before the scan.

    Built from ``M + scale*J(u0, t0)``, which is ``dt`` times the true step tangent ``M/dt + theta*J`` for
    ``scale = theta*dt``. A uniform scaling of the operator leaves the Krylov iterates unchanged (it
    rescales the preconditioned residual, not the subspace), so the extra factor costs nothing. ``scale``
    comes from the time scheme (:meth:`step_scales`); without one, from ``metadata["theta"]`` (default 1).
    A block whose metadata carried no theta used to be preconditioned for backward Euler under any scheme.
    """
    if precond is None:
        return None
    cadence = next((s._follow for s in _specs_in(precond) if (getattr(s, "_follow", None) or 1) > 1), None)
    if cadence is not None:
        raise NotImplementedError(
            f"fem.solve(precond=jno.precond.<spec>(reuse={cadence})): a nonlinear march runs as one compiled loop, "
            "where no count of solves can be kept, so a recompute every "
            f"{cadence} solves would never fire. Use reuse=1 (recompute at every linearization) or leave reuse out "
            "(the setup's space; the coarse matrix still follows the operator)."
        )
    # ``state`` is the state to linearise about. The block's own ``state0`` is the INITIAL condition,
    # which for a melt pool is cold and fully solid -- Carman-Kozeny ~1e13, PSPG tau ~1e-9, a stiffness
    # 1e6x its molten value -- so a setup frozen there describes an operator the march leaves behind.
    # A driver that re-composes (a refresh cadence, or the adaptive loop between remeshes) passes the
    # live state instead.
    # Only a LEAF decides this. A block container (`triangular`, `block_diag`) inherits the base
    # `traceable = False`, but it assembles nothing itself -- freezing a tree of jacobi leaves because
    # of its wrapper took a configuration that worked (measured 0.18 s/step on the melt pool's T+w) and
    # refused it at the probe, since a block-triangular applier is not required to reduce a full
    # residual in one application the way a V-cycle is.
    leaves, untraceable = _untraceable_leaves(precond)
    if not untraceable:
        return precond  # nothing here needs a concrete matrix -- leave the per-linearization path alone

    name = getattr(precond, "name", type(precond).__name__)
    at = block.state0 if state is None else state
    if block.jacobian is None or (block.mass is None and block.mass_residual_jac is None):
        raise TypeError(
            f"fem.solve(precond={name}): this preconditioner needs an assembled matrix, and this march "
            "cannot offer one -- its block carries neither a mass matrix nor an assembled mass-residual "
            "Jacobian to form the step tangent from. Use a traceable preconditioner "
            "(jno.precond.jacobi()), or pre-build this one yourself with spec.build(A)."
        )
    if at is None or block.dt is None:
        raise TypeError(
            f"fem.solve(precond={name}): this preconditioner needs an assembled matrix, and the step "
            "tangent cannot be formed here because the block carries no initial state / step size. Use "
            "jno.precond.jacobi(), or pre-build with spec.build(A)."
        )
    theta = float((block.metadata or {}).get("theta", 1.0))
    t0 = float((block.metadata or {}).get("t0", 0.0))
    dt = float(block.dt)
    scale = theta * dt if scale is None else float(scale)
    J = block.jacobian(at, t0, None)
    if block.mass is None:
        # STATE-DEPENDENT mass (``c(u) u_t``, e.g. an enthalpy-porosity heat capacity): there is no mass
        # MATRIX, the mass action lives in a residual whose Jacobian is assembled per state, and the step
        # tangent is ``J_spatial + J_mass/dt`` -- the same combination `SemidiscreteTimeBlock.step` forms.
        # ``mass_residual_jac`` reads the previous state off the load-path channel, so it is delivered
        # here exactly as the stepper delivers it, from the initial state.
        J_mass = block.mass_residual_jac(at, t0, {"__loadpath__": block.prev_state_loadpath(at)})
        A_rep = _add_step_operator(J, J_mass, 1.0 / scale)  # ∝ J_mass + scale·J; scale = dt for backward Euler
        return _frozen_at(precond, fem, A_rep, name, leaves)
    M = block.mass(t0, None)
    A_rep = _add_step_operator(M, J, scale)
    _build_step_spaces(precond, fem, A_rep, 1.0, scale, t0, at)
    if all(getattr(s, "_follow", None) == 1 for s in _specs_in(precond) if getattr(s, "_can_follow", False)):
        leaves, untraceable = _untraceable_leaves(precond)
        if not untraceable:  # built now, and recomputed at every Newton step of the scan: nothing to freeze
            return precond
    return _frozen_at(precond, fem, A_rep, name, leaves)


def _untraceable_leaves(precond):
    """``(leaves, any_untraceable)`` of a preconditioner tree. Only a LEAF decides whether a tree needs a
    concrete matrix: a block container (``triangular``, ``block_diag``) assembles nothing itself."""
    leaves = [s for s in _specs_in(precond) if _is_leaf(s)]
    return leaves, not all(bool(getattr(s, "traceable", True)) for s in leaves)


def _frozen_at(precond, fem, A_rep, name, leaves, *, where="march"):
    """Materialize ``precond`` once against the concrete ``A_rep`` and wrap it as a frozen spec (probed once:
    a lone leaf that amplifies a residual is refused rather than left to stall the Krylov solve)."""
    op = LinearOperator(A_rep)
    prepare_precond(precond, fem)
    applier = materialize_precond(precond, PrecondContext(op, fem))
    single = len(leaves) == 1 and leaves[0] is precond
    _refuse_a_useless_applier(applier, A_rep, name, single_leaf=single, where=where)
    return _FrozenMarchPrecond(applier, precond, n=int(A_rep.shape[0]))


def _assembled_tangent_at(fem, u):
    """The problem's ASSEMBLED tangent at ``u``, on the space ``u`` lives in, or ``None`` if it has none.

    For a driver that is not handed one (``newton(direct=False)``, ``picard()``): the full-space
    ``fem._op.jacobian`` at the prolonged iterate, carried onto the reduced space (``P^T J P``, reduced
    Dirichlet rows eliminated) when a periodic tie / slip / hanging nodes reduce the solve."""
    op = getattr(fem, "_op", None)
    jac, size = getattr(op, "jacobian", None), getattr(op, "size", None)
    if not callable(jac) or size is None:
        return None
    u = jnp.asarray(u).reshape(-1)
    if int(u.shape[0]) == int(size):
        J = jac(u, {})
        return J if hasattr(J, "shape") else None
    per = _matching_reduction(fem, int(u.shape[0]))
    if per is None:
        return None
    from ...precond import _on_solved_space
    from .fem_utils import prolong_periodic

    J = jac(prolong_periodic(per, u), {})
    return _on_solved_space(fem, J) if hasattr(J, "todense") else None


def _freeze_precond_for_newton(precond, fem, u0, jacobian=None):
    """Materialize a preconditioner with a NON-traceable leaf once, from the tangent at the entry iterate.

    Only a spec whose ``host_setup`` says so (an unbuilt ``amg``, ``ilu``, ``hypre``, an unbuilt
    ``schwarz``/``fsai``, or a block / sum / ``cached`` holding one) -- a ``form``, ``lsc`` or ``jacobi``
    tree keeps materializing per linearization inside the loop, as it always did.

    A steady nonlinear solve runs Newton as a ``lax.while_loop``, so the tangent it hands the inner
    linear solve is traced, and a host-side setup (``amg``: pyamg; ``ilu``: scipy) died inside it with
    "AMG setup needs a concrete matrix but got a traced one" -- on the ordinary
    ``fem.solve(linear=jno.solve.fgmres(), precond=jno.precond.amg())`` over a nonlinear problem. The
    march solved this before its scan (:func:`_freeze_precond_for_march`); this is the same move before
    the Newton loop: the tangent at ``x0`` (the default guess is zero) is assembled eagerly -- the one the
    Newton driver itself uses when it is handed one (``jacobian``), else the problem's own assembled
    tangent on the solve's space -- and the whole tree is materialized against it once.

    The frozen setup does not follow the tangent as Newton moves. That is always CORRECT (a preconditioner
    changes the Krylov convergence speed, never the root Newton converges to); how much speed it costs
    depends on how far the tangent drifts from ``x0``. A ``reuse=k`` cadence cannot be
    honoured inside the single ``while_loop`` (rebuilding every k Newton iterations would need the loop cut
    into chunks), so it is refused rather than silently ignored.
    """
    leaves, _ = _untraceable_leaves(precond)
    name = getattr(precond, "name", type(precond).__name__)
    cadence = _refresh_cadence(precond)
    if cadence is not None:
        raise NotImplementedError(
            f"fem.solve(precond=jno.precond.<spec>(reuse={cadence})): a steady nonlinear solve builds "
            "this preconditioner ONCE, from the tangent at the initial guess, because the Newton loop is a "
            f"single lax.while_loop -- a rebuild every {cadence} iterations cannot happen inside it, and would "
            "silently never fire. Drop the cadence (the frozen setup is always correct, only slower as the "
            "tangent drifts), or re-solve from a better x0= to rebuild it there."
        )
    A_rep = jacobian(u0) if jacobian is not None else _assembled_tangent_at(fem, u0)
    if A_rep is None or not hasattr(A_rep, "shape") or isinstance(getattr(A_rep, "data", A_rep), jax.core.Tracer):
        raise TypeError(
            f"fem.solve(precond={name}): this preconditioner is set up on the host from a CONCRETE matrix, and "
            "this nonlinear solve offers no assembled tangent to build it from. Use the default "
            "jno.solve.newton() (it assembles the tangent), a traceable preconditioner (jno.precond.jacobi()), "
            "or pre-build this one yourself with spec.build(A)."
        )
    return _frozen_at(precond, fem, A_rep, name, leaves, where="newton")


def _refuse_a_useless_applier(applier, A, name, *, single_leaf, where="march"):
    """One probe: does ``M^-1`` actually reduce a residual on the operator it was built from?

    A preconditioner is free to be mediocre, but one that AMPLIFIES is worse than none, and inside a
    march that surfaces only as ``fgmres did not solve the system`` from a debug callback several
    frames deep, after the whole trajectory has been traced. Measured here it costs one apply.

    Smoothed aggregation is the case that hits this. It assumes a Laplacian-like operator, and a
    Newton tangent need not be one: for ``(1 + u^2) grad u . grad phi`` the tangent carries an extra
    ``2u grad u . delta u`` term, and its V-cycle amplifies a random residual 7.5x (measured, 4751
    dofs) -- while the same problem's LINEAR step operator contracts by 0.32. Symmetrising it,
    rescaling it and lagging the coefficient were each measured to change nothing.
    """
    import numpy as _np

    if not single_leaf:
        # ONLY a spec that stands alone. For a BLOCK composition this measure is not evidence: what a
        # Krylov solve needs is a clustered spectrum of M^-1 A, not a residual drop from one application,
        # and on a system whose scales span 1e13 (Carman-Kozeny drag) to 1e-12 (a PSPG pressure block) the
        # two part company. Measured on the 4-field melt pool: `triangular` with an inner LU per block
        # "amplifies" 735x by this probe and converges perfectly well in the march (26.5 s for 10 steps);
        # jacobi likewise, at 319x. Refusing on that basis blocked configurations that work.
        return
    apply_fn = getattr(applier, "fwd", applier)
    n = A.shape[0]
    r = _np.asarray(jax.random.normal(jax.random.PRNGKey(0), (n,)), dtype=float)
    try:
        z = _np.asarray(apply_fn(jnp.asarray(r))).reshape(-1)
        left = _np.linalg.norm(r - _np.asarray((A @ jnp.asarray(z))).reshape(-1)) / _np.linalg.norm(r)
    except Exception:  # noqa: BLE001 -- a spec that cannot be probed is left alone; the solve will say so
        return
    if not (left == left) or left <= 1.0:
        return
    raise ValueError(
        f"fem.solve(precond={name}): {'on this march' if where == 'march' else 'in this nonlinear solve'} the "
        "preconditioner makes a random residual "
        f"{left:.1f}x WORSE, so the Krylov solve cannot converge with it -- it would stall inside the "
        f"{'time' if where == 'march' else 'Newton'} loop instead of failing here. This is what an algebraic-multigrid hierarchy does on a "
        "tangent that is not Laplacian-like (a strongly nonlinear coefficient contributes a term that "
        "breaks its strength-of-connection assumption). Use jno.precond.jacobi(), which reads the "
        "diagonal off the tangent itself, or precondition a problem whose step operator is definite."
    )


def _add_step_operator(M, A, scale, plan=None):
    """Form the theta-step operator ``M + scale * A`` once, eagerly.

    Both BCOO: concatenate triplets (duplicates are legal COO — every consumer sums them:
    matvec, ``matrix_diagonal``, ``sparse_lu_solve``, the AMG CSR conversion). Anything else:
    dense addition.

    Concatenation is itself a duplicate source: ``M`` and ``A`` overlap almost entirely, so the step
    operator carries ~2x the triplets of either even when both arrive compressed — and it is applied
    on every step of the march. ``sum_duplicate_triplets`` collapses that for the eager
    constant-operator path; for the per-step callers in ``backend_blocks`` the operands are traced, so
    it returns them untouched (correct, just uncompressed) until the pattern is hoisted host-side.
    """
    if hasattr(M, "todense") and hasattr(A, "todense"):
        import jax.experimental.sparse as jsp

        from .fem_utils import compress_plan, sum_duplicate_triplets

        data = jnp.concatenate([M.data, scale * A.data])
        if plan is not None and (int(M.nse), int(A.nse), tuple(M.shape)) == plan[1]:
            # Planned, host-side, before the march was traced (`_plan_step_tangent_merge`): an O(nnz) scatter
            # into the sorted, duplicate-free union pattern, flagged as such so the CSR conversion does not
            # sort it again. The flags are static pytree data, so they survive the closure conversion a
            # Newton driver applies to the tangent -- where the indices themselves become tracers.
            (idx, inverse, nse), _sig = plan
            return jsp.BCOO(
                (jax.ops.segment_sum(data, inverse, num_segments=nse), idx),
                shape=M.shape,
                indices_sorted=True,
                unique_indices=True,
            )
        if not isinstance(M.indices, jax.core.Tracer) and not isinstance(A.indices, jax.core.Tracer):
            # The PATTERN is concrete even when the values are traced (a march builds its step tangent under
            # `backend_blocks._concrete_pattern`), so the merge is decided once, host-side -- `compress_plan`,
            # content-cached -- and applied as an O(nnz) scatter into a sorted, duplicate-free pattern. Without
            # it the step operator kept every triplet of both operands (M and A overlap almost entirely) and
            # the CSR conversion argsorted them on every Newton iteration: 6.15M triplets and ~300 MiB of
            # sort scratch on a 24^3 P1/P1 Navier-Stokes march.
            plan = compress_plan(np.concatenate([np.asarray(M.indices), np.asarray(A.indices)], axis=0))
            if plan is not None:
                idx, inverse, nse = plan
                return jsp.BCOO(
                    (jax.ops.segment_sum(data, inverse, num_segments=nse), idx),
                    shape=M.shape,
                    indices_sorted=True,
                    unique_indices=True,
                )
        indices = jnp.concatenate([M.indices, A.indices], axis=0)
        return sum_duplicate_triplets(jsp.BCOO((data, indices), shape=M.shape))
    dense = lambda x: x.todense() if hasattr(x, "todense") else jnp.asarray(x)
    return dense(M) + scale * dense(A)


def _plan_step_tangent_merge(block, state=None):
    """Plan, host-side and once, how a nonlinear march merges its step tangent ``J + M/dt``.

    ``SemidiscreteTimeBlock.step`` forms the tangent as ``_add_step_operator(J, M, 1/dt)`` inside the march's
    trace, where every index array is a tracer: the merge could not be planned, so the operator reached the
    linear solve as a raw concatenation of both operands (they overlap almost entirely) and the CSR
    conversion ARGSORTED it on every Newton iteration. Measured on a 24^3 periodic P1/P1 Navier-Stokes
    march: 6.15M raw triplets and ~300 MiB of sort scratch, the largest buffer of the compiled step.

    The pattern is fixed by mesh and constraints, so it is read here from ONE eager evaluation of the same
    two operands at the initial state, compressed once (``compress_plan``, content-cached), and stored on
    the block. ``_add_step_operator`` applies it only when both operands arrive with the planned sizes.

    Not planned -- the unplanned path stays, correct and as before -- when the pattern can move during the
    march: a runtime topology (``metadata["pattern_moves"]``: reconnection, contact re-pairing), or when the
    operands cannot be evaluated eagerly here.
    """
    from .fem_utils import compress_plan

    meta = block.metadata or {}
    if meta.get("pattern_moves") or block.jacobian is None or block.dt is None:
        return None
    at = block.state0 if state is None else state
    if at is None:
        return None
    t0 = float(meta.get("t0", 0.0))
    try:
        J = block.jacobian(at, t0, None)
        if block.mass is None:
            if block.mass_residual_jac is None:
                return None
            S = block.mass_residual_jac(at, t0, {"__loadpath__": block.prev_state_loadpath(at)})
        else:
            S = block.mass(t0, None)
    except Exception:  # noqa: BLE001 -- an operand that needs runtime args: leave the march unplanned
        return None
    if not (hasattr(J, "indices") and hasattr(S, "indices")):
        return None
    if isinstance(J.indices, jax.core.Tracer) or isinstance(S.indices, jax.core.Tracer):
        return None
    plan = compress_plan(np.concatenate([np.asarray(J.indices), np.asarray(S.indices)], axis=0))
    if plan is None:
        return None
    idx, inverse, nse = plan
    # DEVICE arrays, made once: every consumer of the merged operator slices its indices
    # (`A.indices[:, 0]`, validity masks), and on a NumPy array each slice is a fresh host array the trace
    # captures as its own constant -- measured 6 copies of the pattern and 6 masks in one compiled march.
    # A single device constant is sliced by staged ops instead, and captured once.
    return (jnp.asarray(idx), jnp.asarray(inverse), int(nse)), (int(J.nse), int(S.nse), tuple(J.shape))


def _is_saddle_block(block, state=None) -> bool:
    """Whether the block's step operator has an index-2 row (see ``backend_blocks._index2_rows``). Eager:
    read from the assembled mass and operator, or from the tangent at ``state`` for a nonlinear block."""
    from .backend_blocks import _block_index2_rows

    try:
        rows = _block_index2_rows(block, None, state)
    except (KeyError, TypeError):  # an operator or tangent that needs runtime arguments: keep the default
        return False
    return rows is not None and not isinstance(rows, jax.core.Tracer) and bool(jnp.any(rows))


def compose_transient_step_solvers(nonlinear, linear, precond, fem, block, scheme=None, state=None):
    """Compose the slots into per-step solvers for the transient integrator.

    Returns ``(linear_step_solve, nonlinear_step_solve)`` (one is ``None``), matching
    :meth:`SemidiscreteTimeBlock.step`'s injection points:

    * **nonlinear block** — the per-step implicit solve ``G(u_next) = 0`` gets the same
      composed driver as the steady nonlinear path (``nonlinear=`` slot + matrix-free inner
      ``linear``/``precond``), so ``picard(damping=…)`` with ``jno.lag`` coefficients works per
      time step.
    * **linear block** — the theta-step system ``(M + θ dt A) u_next = rhs`` is what the
      ``linear`` solver and ``precond`` spec see. When the operator is **time-independent**
      (``operator_fn is None``) the step matrix is formed once, eagerly, and the preconditioner
      is materialized **once before the scan** — the AMG hierarchy / auxiliary ``form`` operator
      is then reused by every step (the whole point of preconditioning a time loop). A
      time-dependent ``operator_fn(t, args)`` falls back to per-step materialization against a
      matvec-only operator that still exposes the exact step diagonal (so ``jacobi`` works).
    """
    linear_step = bool(getattr(scheme, "needs_linear_step", False))
    if block.is_nonlinear():
        # A preconditioner that must SEE a matrix cannot be materialized in here: the per-step solve runs
        # inside the march's scan, so both the matrix-free JVP and the `direct=True` assembled tangent are
        # traced by the time it is asked for. Build it once, now, from the step tangent at the initial
        # state, and freeze it for the march.
        # The step operator's coefficient on J, from the scheme: θ·Δt for a θ-scheme, and the 2Δt/3 of the
        # BDF2 steps (the last of `step_scales`, which every step but the first uses).
        scales = tuple(scheme.step_scales(block)) if scheme is not None and hasattr(scheme, "step_scales") else ()
        precond = _freeze_precond_for_march(precond, fem, block, state, scale=scales[-1] if scales else None)
        if block.step_merge_plan is None:
            block.step_merge_plan = _plan_step_tangent_merge(block, state)
        if not linear_step:
            if nonlinear is None:
                # The march's own default Newton KEEPS its tangent while it contracts (reuse=True): within a
                # step, and -- carried by the marcher -- from step to step. A march's tangent changes little
                # from one step to the next, and assembling it is the dominant cost of a long integrand
                # (measured, a stabilised 3-D flow at 55k DOFs: 220 of ~300 ms per Newton iteration); the
                # contraction rule refreshes it the moment it stops paying, so it never costs more than one
                # wasted solve. An explicit `nonlinear=` keeps exactly what it asked for.
                from ... import solve as _solve_ns

                # (A space that follows the tangent reads the iterate it was assembled at: no lagged tangent.)
                keep = not any(getattr(s, "_follow", None) for s in _specs_in(precond)) if precond is not None else True
                nonlinear = _solve_ns.newton(direct=True if getattr(linear, "direct", False) else None, reuse=keep)
            return None, compose_nonlinear_solve_fn(nonlinear, linear, precond, fem)
        # A LINEARLY implicit scheme (Rosenbrock) solves linear systems with the stage matrix even on a
        # nonlinear block: it takes the linear step solve composed below, not a Newton driver.
        if nonlinear is not None:
            raise ValueError(
                f"fem.solve(time={scheme!r}): this scheme is linearly implicit -- one linear solve per stage, no "
                "Newton -- so nonlinear= has nothing to drive. Drop nonlinear=, or use jno.solve.sdirk() / "
                "bdf2() / theta() for a Newton-per-step scheme."
            )
    elif nonlinear is not None:
        raise ValueError("fem.solve: nonlinear= given, but this transient block is linear (no linearization).")

    if linear is None and precond is None:
        # The C0/C1 vertex families (Hermite/Argyris/Morley) take a sparse-direct step, as their steady solve
        # does: the mass carries derivative DOFs (on Argyris its free block has a condition number near 1e9),
        # and the Krylov default leaves noise in the step that does not shrink with dt. An adaptive march
        # then takes every step at its floor: measured, all four controllers pinned at dt_min on a transient
        # Argyris plate that a sparse-direct step finishes in under 250 attempts.
        if not _is_saddle_block(block, state) and not getattr(getattr(fem, "domain", None), "_fem_prefer_direct", False):
            # No linear/precond slots: defer to SemidiscreteTimeBlock.step's built-in per-step solve, a
            # Jacobi-preconditioned BiCGStab at tol=1e-10. The historic default here was a *bare* bicgstab()
            # with NO preconditioner, which silently under-converged each step — invisible on homogeneous
            # decay (the warm-start is already near the answer) but corrupting any forced/growing solution.
            return None, None
        # A SADDLE step operator (an index-2 row: zero mass and a zero diagonal, the incompressibility row),
        # or a C0/C1 vertex family (above), gets a sparse-direct solve. Jacobi has nothing to scale on those rows and the Schur complement
        # shrinks with dt, so the Krylov default broke down: measured on unsteady Stokes (P2/P1), fine at
        # dt = 1e-3 and NaN at dt = 1e-4 and below -- where an adaptive march starts.
        from ... import solve as _solve_ns

        linear = at_solve_spec(_solve_ns.lu())  # the backend lu() resolves to where this solve runs

    if linear is None:
        from ... import solve as _solve_ns

        solver = _solve_ns.bicgstab()
    else:
        solver = linear
    _constant_operator = (
        block.operator_fn is None and block.mass_fn is None and block.A is not None and block.dt is not None
    )
    _default_scale = (float(block.metadata.get("theta", 1.0)) if block.metadata else 1.0) * float(block.dt or 0.0)
    if precond is not None:
        if _constant_operator:
            _t0 = float((block.metadata or {}).get("t0", 0.0))
            _build_step_spaces(precond, fem, _add_step_operator(block.M, block.A, _default_scale), 1.0, _default_scale, _t0)
        prepare_precond(precond, fem)

    # Constant-operator fast path: one step matrix, one preconditioner, reused by every step -- and
    # keyed by the step SCALE (the coefficient of A), because a scheme need not take the block's own
    # theta*dt. BDF2 takes 2dt/3 after a full-dt startup step, so it uses two; building the block's
    # default for both would silently solve the wrong system.
    _static: dict = {}
    # ...and a constant MASS: a `mass_fn` re-assembles M per step, and a prebuilt `block.M + kA` would then
    # disagree with the right-hand side the step forms from it -- a different system, solved silently.

    def _build(key):
        A, scale = block.A, key
        if key == 0.0:  # forward Euler: the constraint (zero-mass) rows are still imposed at t+dt, with dt·A
            from .backend_blocks import _algebraic_rows, _row_scaled

            alg = _algebraic_rows(block.M, block.M.shape[0], block.M.dtype)
            A, scale = _row_scaled(A, alg.astype(block.M.dtype)), float(block.dt)
        op = LinearOperator(_add_step_operator(block.M, A, scale))
        with step_form(1.0, scale, float((block.metadata or {}).get("t0", 0.0))):
            _static[key] = (op, materialize_precond(precond, PrecondContext(op, fem)) if precond is not None else None)

    if _constant_operator:
        # EAGERLY, outside any trace: an AMG/ILU setup needs a concrete matrix, and `step_solve` runs
        # inside the march's scan. A scheme that takes a step other than the block's own theta*dt says
        # so here (BDF2: a full-dt startup step, then 2dt/3), so every operator it will ask for is
        # built now rather than discovered mid-trace.
        _scales = getattr(scheme, "step_scales", None)
        for _k in (_scales(block) if _scales is not None else ()) or (_default_scale,):
            _build(float(_k))

    def _static_for(scale):
        """``(operator, preconditioner)`` pre-built for this step scale. A scale that was NOT pre-built (a
        traced adaptive step, or a scheme that did not declare it) gets no operator — the step then uses
        its own true matvec — but may keep the default scale's preconditioner, which only affects speed.
        It used to return the default scale's OPERATOR, so the step solved the wrong system."""
        if not _constant_operator:
            return None, None
        try:
            key = float(scale) if scale is not None else _default_scale
        except (TypeError, ValueError):
            key = None  # a TRACED step size (an adaptive march)
        hit = _static.get(key) if key is not None else None
        if hit is not None:
            return hit
        # A scale nobody prebuilt, or a traced one: no operator, so the step solves with its OWN product
        # (the prebuilt default-scale operator would be a different system, solved without complaint). The
        # prebuilt preconditioner is kept: for a nearby operator it changes only the convergence speed.
        return None, (_static.get(_default_scale) or (None, None))[1]

    def step_solve(matvec, rhs, x0, diag_fn, scale=None, operator=None):
        op, M = _static_for(scale)
        if op is None:
            # `operator`: the ASSEMBLED step matrix when the scheme has one (a Rosenbrock stage matrix built
            # from an assembled tangent) -- a direct solver can factorise it and a matrix-reading
            # preconditioner can see it; otherwise only the matvec is known.
            op = (
                LinearOperator(operator)
                if operator is not None
                else LinearOperator.from_matvec(matvec, diag_fn=diag_fn, shape=(rhs.shape[0], rhs.shape[0]))
            )
            if M is None:
                M = materialize_precond(precond, PrecondContext(op, fem)) if precond is not None else None
        if getattr(solver, "direct", False):
            # A DIRECT solver (lu/dense) factorizes the step operator itself — it takes no preconditioner,
            # so don't synthesize the Jacobi one below (which it would reject). Needs a materializable
            # operator: the constant-operator ``static_op`` (a real M+θdt·A matrix) provides it, letting a
            # direct solve compose with the transient stepper — e.g. a Taylor-Hood saddle under adapt=.
            return solver(op, rhs, x0=x0)
        if M is None:  # iterative: never run the per-step solve unpreconditioned -> Jacobi (the step diagonal)
            diag = op.diag() if hasattr(op, "diag") else diag_fn()
            inv = 1.0 / jnp.where(jnp.abs(diag) > 1e-30, diag, 1.0)
            M = lambda x: inv * x  # noqa: E731
        return solver(op, rhs, M=M, x0=x0)

    # A CAPABILITY FLAG, read with getattr at the call site -- same convention as `wants_jacobian` /
    # `wants_project` on the nonlinear side. `linear_solve` is a documented extension point whose
    # contract is `(matvec, rhs, x0, diag_fn) -> x`; passing `scale=` unconditionally broke every
    # bring-your-own solver that implements exactly that signature (caught by the moving-mesh march,
    # whose `_step_solve` takes the four documented arguments and nothing else).
    step_solve.wants_scale = True
    step_solve.wants_operator = True
    step_solve.direct = bool(getattr(solver, "direct", False))
    # Value identity for the march cache (`backend_blocks._value_identity`): a fresh closure per fem.solve, but
    # the same solver and preconditioner for the same block (the cache lives on the block) is the same step.
    step_solve.cache_key = (
        "transient_step", repr(solver), repr(precond), getattr(precond, "key", None), getattr(precond, "float32", False)
    )  # fmt: skip
    return step_solve, None


# ---------------------------------------------------------------------------
# Parameter continuation -- sweeps, load stepping, homotopy
# ---------------------------------------------------------------------------
@dataclass
class ContinuationSpec:
    """March one or more runtime parameters across a value sequence, warm-starting every solve from
    the previous one. Built by :func:`jno.solve.continuation`; consumed by ``fem.solve(continuation=)``.

    ``params`` maps runtime-parameter names to equal-length value sequences (marched together, zipped);
    ``keep`` is ``"last"`` (the final solution -- homotopy) or ``"all"`` (the whole family -- a sweep)."""

    params: dict
    keep: str = "last"


def _reduced_size(periodic):
    """Width of the reduced space. The key differs by builder -- a single-field reduction carries
    ``n_red``, a multifield one only the block offsets -- so it is read in that order rather than
    assumed, which is how this first showed up as a bare ``KeyError: 'n_red'``."""
    if "n_red" in periodic:
        return int(periodic["n_red"])
    if periodic.get("off_red") is not None:
        return int(periodic["off_red"][-1])
    return int(periodic["P"].shape[1])


def record_nonlinear_verdict(residual_at, u, u0, nonlinear, who: str) -> tuple:
    """Judge a nonlinear solve OUTSIDE the trace, and record it for ``fem.stats``.

    The drivers' own ``_convergence_check`` needs a concrete residual, so it self-disables under jit --
    and a solve that is jitted precisely to avoid re-staging is then the case with no verdict at all,
    leaving ``fem.stats`` holding whatever an earlier eager solve left behind. This makes the same
    judgement here, against the tolerances the ``nonlinear=`` spec carries for exactly this reason, and
    returns ``(residual, bound, converged)``.

    ``residual_at`` must be the residual the SOLVER worked on: on a reduced system that is the reduced
    one, ``Pᵀr``. The full residual of a constrained problem keeps the constraint's reaction, which is
    physical and stays O(1) however well converged the solve is, so a verdict read off it never sees
    success.
    """
    from .newton_krylov import LAST_NEWTON_STATS

    traits = getattr(nonlinear, "traits", None) or {}
    rtol, atol = float(traits.get("rtol", 1e-8)), float(traits.get("atol", 1e-8))
    if any(isinstance(v, jax.core.Tracer) for v in (u, u0)):
        # The CALLER is tracing (jit/grad/vmap over the solve). The verdict needs a concrete residual,
        # so it cannot be made here -- the same trade, and the same guard, as the driver's own check in
        # `newton_krylov`. Recording nothing would leave `fem.stats` holding an earlier eager solve's
        # verdict, which is worse than none, so the verdict is cleared and says why. Without this the
        # `float()` below raises a ConcretizationTypeError and a differentiable parametric solve --
        # `jax.grad` of `fem.solve(param=value)`, the whole point of fitting a coefficient through the
        # solve -- is impossible.
        LAST_NEWTON_STATS.clear()
        LAST_NEWTON_STATS.update(
            driver=who,
            residual=None,
            bound=None,
            steps=None,
            converged=None,
            note="no verdict: the solve was traced (jit/grad/vmap); the solver's iteration cap is all there is",
        )
        return None, None, None
    r_end = float(jnp.linalg.norm(jnp.asarray(residual_at(u)).reshape(-1)))
    bound = atol + rtol * float(jnp.linalg.norm(jnp.asarray(residual_at(u0)).reshape(-1)))
    ok = bool(np.isfinite(r_end)) and r_end <= bound
    LAST_NEWTON_STATS.clear()
    LAST_NEWTON_STATS.update(driver=who, residual=r_end, bound=bound, steps=None, converged=ok)
    return r_end, bound, ok


def run_continuation(fem, spec, *, nonlinear=None, linear=None, precond=None, x0=None, kwargs=None):
    """Drive ``fem.solve(continuation=...)``: solve the steady problem at each parameter value in turn,
    warm-starting from the previous solution.

    One driver, three names for one mechanism. In EM it is the **frequency / material sweep** (march
    ``omega`` or a conductivity across a band; each solve seeds the next, which is what carries a Krylov
    or Newton iteration through resonances). In mechanics it is **load stepping** (ramp a traction so
    Newton always starts near the solution). In numerics it is **homotopy** (reach a parameter value the
    cold solve cannot). The measured teeth: cold *default* Newton on the finite-strain cantilever fails
    at ``load = 0.1`` while the four-step ramp reaches it -- with no line search and no tuning.

    Scope (fail loud on the rest): **steady** linear or nonlinear, real or fused-complex, non-periodic.
    A transient sweep is a plain Python loop over ``fem.solve()`` -- there is no warm start to transfer
    between trajectories, so this driver adds nothing there. Composes with the ``nonlinear=`` /
    ``linear=`` / ``precond=`` slots (each step's solve uses them; a ``precond`` is re-prepared per
    step); ``x0=`` seeds the *first* step. A **direct** linear solve ignores warm starts by nature --
    the sweep still buys the family collection and per-step failure localization.

    **The march is staged once.** The per-step solve is a single ``jax.jit`` taking the parameter
    values as a *traced* argument, so an N-value ramp costs one compilation and N executions rather
    than N compilations -- which is the whole reason to prefer this over a Python loop that rebuilds
    the form. jit keys on shape and dtype, not value, so no enumeration of the sweep is involved: one
    executable serves any value, including ones chosen adaptively. **Nonlinear only** -- the linear
    branch re-assembles ``A, b`` per value and still stages per step.

    Every step is checked finite on the host (the *loop* stays eager; only the step is traced): a step
    that diverges or hits a singular operator raises naming the parameter values and the step index,
    instead of returning NaN from three steps later. The nonlinear driver's own stalled-solve guard
    goes blind inside that jit -- it needs a concrete residual -- so the equivalent check is made out
    here against the tolerances the ``nonlinear=`` spec carries, and ``fem.stats`` reports the rung
    that was actually last solved. Returns concrete arrays -- ``(n_dofs,)`` for
    ``keep="last"``, ``(n_values, n_dofs)`` for ``keep="all"`` -- complex-valued when the problem is.
    """
    kwargs = dict(kwargs or {})
    mode = getattr(fem, "_mode", None)
    if mode not in ("linear", "nonlinear"):
        raise NotImplementedError(
            f"fem.solve(continuation=...) supports steady problems (linear/nonlinear); this FEM is "
            f"{mode!r}. Sweep a transient by looping over fem.solve() yourself -- a warm start has no "
            "meaning across independent trajectories."
        )
    # A REDUCED system (a periodic/mortar tie, or a slip elimination -- they share this format) is
    # solved on the constraint manifold: u = P u~. This driver talks to `op` directly rather than
    # through FEM.solve, so it has to apply that reduction itself, exactly as `_fem._reduced` does --
    # residual reduced by Pᵀ, iterate carried in the REDUCED space, prolonged on the way out. It used
    # to refuse instead, which is why a slip-constrained problem could not be continued at all.
    periodic = getattr(fem, "_periodic", None)
    if periodic is not None and mode != "nonlinear":
        raise NotImplementedError(
            "fem.solve(continuation=...) on a reduced system (a periodic tie or a slip condition) "
            "supports the NONLINEAR path; this problem is steady-linear. The linear path assembles "
            "A and b directly, and reducing those is PᵀAP / Pᵀb -- wire it there if you need it."
        )
    if spec.keep not in ("last", "all"):
        raise ValueError(f"continuation keep={spec.keep!r}: expected 'last' or 'all'.")
    if not spec.params:
        raise ValueError("jno.solve.continuation(): no parameter sequences given -- nothing to sweep.")

    op = fem._op
    available = set(getattr(op, "runtime_parameter_exprs", None) or {})
    swept = set(spec.params)
    overlap = swept & set(kwargs)
    if overlap:
        raise ValueError(
            f"fem.solve(continuation=...): {sorted(overlap)!r} appear both in the sweep and as fixed "
            "keyword values. A parameter is either marched or held, not both."
        )
    unknown = (swept | set(kwargs)) - available
    if unknown:
        raise TypeError(
            f"fem.solve(continuation=...): unknown runtime parameter(s) {sorted(unknown)!r}. "
            f"This problem exposes {sorted(available)!r}."
        )

    seqs = {k: np.asarray(v) for k, v in spec.params.items()}
    lengths = {k: int(s.shape[0]) if s.ndim else -1 for k, s in seqs.items()}
    # `>= 1` is not decoration: with an EMPTY sequence every length agrees (they are all 0), the march
    # loop below never runs, and the return hit an unbound local instead of saying what was wrong.
    if -1 in lengths.values() or len(set(lengths.values())) != 1 or next(iter(lengths.values()), 0) < 1:
        raise ValueError(
            f"jno.solve.continuation(): all parameter sequences must share one length >= 1; got "
            f"{ {k: (int(s.shape[0]) if s.ndim else 'scalar') for k, s in seqs.items()} }."
        )
    n_steps = next(iter(lengths.values()))

    def _step_value(arr, k):
        v = jnp.asarray(arr[k])
        return v.reshape(1) if v.ndim == 0 else v  # a scalar parameter is stored shape-(1,)

    fixed = {k: jnp.asarray(v) for k, v in kwargs.items()}

    # Complex problems solve as the real 2n block; recombine on the way out exactly as FEM.solve does
    # (u = x[:n] + i x[n:]). Warm starts stay in the REAL block layout.
    n_c = getattr(fem, "_complex_n", None)
    _fin = (lambda x: x[:n_c] + 1j * x[n_c : 2 * n_c]) if n_c is not None else (lambda x: x)

    # The same per-family linear defaults as FEM.solve: the fused-complex block is indefinite and the
    # C1 families are 4th-order, where the matrix-free default does not converge -- both take the
    # sparse-direct solve unless the caller picked slots.
    prefer_direct = (
        n_c is not None
        or bool(getattr(fem.domain, "_fem_prefer_direct", False))
        or getattr(fem.domain, "dimension", None) == 1
    )
    use_slots = (linear is not None) or (precond is not None)

    if mode == "nonlinear":
        nl = compose_nonlinear_solve_fn(nonlinear, linear, precond, fem)
        prev = jnp.zeros((_reduced_size(periodic) if periodic is not None else int(op.size),))

        # ONE staging for the whole march. Nothing on the steady nonlinear path is jitted, and
        # `lax.while_loop`/`custom_root`/`linearize` stage their bodies on every Python call -- so
        # without this the form is re-traced at every rung (MEASURED: 6 traces per step, and a
        # hoisted stable closure does not help, because there is no jit cache to hit). The parameter
        # values enter as a TRACED argument, so every rung shares one executable: jit keys on shape
        # and dtype, not value, and each rung passes the same shapes. The warm start rides along as
        # the second argument.
        if periodic is None:

            def _residual_at(vals, uu):
                return jnp.asarray(op.residual(uu, vals)).reshape(-1)

        else:
            from .fem_utils import prolong_periodic, reduce_vector_periodic, wrap_reduced_dirichlet
            from .slip_runtime import bind_periodic

            def _residual_at(vals, ur):
                # reduced system: solve on the constraint manifold, u = P u~. `Pᵀ` sums an eliminated
                # DOF's equation into the rows it ties to, so a prescribed DOF that is a tie target
                # loses the row holding its value -- re-imposed here, per load step, because the
                # closure binds `vals` and the wrap has to happen inside it. A slip surface on runtime
                # coordinates gets the P of THIS rung's coordinates.
                pb = bind_periodic(periodic, vals)

                def _free(uu):
                    full = op.residual(prolong_periodic(pb, uu), vals)
                    return reduce_vector_periodic(pb, jnp.asarray(full).reshape(-1))

                return wrap_reduced_dirichlet(pb, _free)[0](ur)

        # A sparse-direct Newton (`newton(direct=True)`, or any direct `linear=` slot, which selects it)
        # flags `wants_jacobian` and factorizes the ASSEMBLED tangent. The march used to hand its driver a
        # residual closure and nothing else, and a closure has no tangent to give -- so a direct Newton
        # under a continuation REFUSED outright, which is exactly the pairing a stiff homotopy wants:
        # reach a parameter value the cold solve cannot, on a saddle where the matrix-free Newton has no
        # preconditioner. The steady path already threads the tangent this way (`FemResidualOperator`),
        # and the load-path march was fixed to match; this is the third caller. On a REDUCED system the
        # tangent is reduced with the same prolongation as the residual, P^T J P.
        _jac_at = None
        if getattr(nl, "wants_jacobian", False) and getattr(op, "jacobian", None) is not None:
            if periodic is None:

                def _jac_at(vals, uu):
                    return op.jacobian(uu, vals)

            else:
                from .fem_utils import reduce_matrix_periodic, wrap_reduced_dirichlet

                def _jac_at(vals, ur):
                    pb = bind_periodic(periodic, vals)

                    def _free(uu):
                        return reduce_matrix_periodic(pb, op.jacobian(prolong_periodic(pb, uu), vals))

                    return wrap_reduced_dirichlet(pb, None, _free)[1](ur)

        if _jac_at is None:
            _step = jax.jit(lambda vals, u_prev: nl(lambda uu: _residual_at(vals, uu), u_prev))
        else:
            _step = jax.jit(
                lambda vals, u_prev: nl(lambda uu: _residual_at(vals, uu), u_prev, jacobian=lambda uu: _jac_at(vals, uu))
            )

        # `_convergence_check` inside the driver self-disables under jit (it needs a concrete
        # residual), so the stalled-solve guard it provides would be lost -- and `fem.stats` would
        # keep a stale entry. Re-checked here instead, eagerly, against the tolerances the spec
        # carries for precisely this case. One extra residual evaluation per rung, against a Newton
        # solve: negligible.
        _who = f"continuation/{getattr(nonlinear, 'name', None) or 'newton'}"
    else:
        nl = None
        A0, b0 = op.evaluate({**fixed, **{k: _step_value(s, 0) for k, s in seqs.items()}})
        prev = jnp.zeros((jnp.asarray(b0).reshape(-1).shape[0],))
    if x0 is not None:
        x0 = jnp.asarray(x0).reshape(-1)
        if jnp.iscomplexobj(x0):  # complex seed enters the real-equivalent layout
            x0 = jnp.concatenate([jnp.real(x0), jnp.imag(x0)])
        if periodic is not None and mode == "nonlinear":
            # The march iterates in the REDUCED space; `x0` is a full state like every other `fem.solve`
            # warm start (and like what this driver returns), so restrict it -- the same gather the plain
            # reduced solve applies. It used to be taken as-is and failed inside the first residual with
            # a bare shape mismatch.
            from .fem_utils import restrict_state_periodic

            n_full = int(op.size)
            if x0.shape[0] != n_full:
                raise ValueError(
                    f"fem.solve(continuation=..., x0=...): x0 has {x0.shape[0]} entries, but this problem's "
                    f"state has {n_full} (a full state, as fem.solve returns it)."
                )
            x0 = jnp.asarray(restrict_state_periodic(periodic, x0)).reshape(-1)
        prev = x0

    outs = []
    # Per-step record for `fem.stats["march"]`. Every rung is materialised (`u_host` below), so its wall
    # time is compute, not dispatch -- unlike a `lax.scan` march, a step here IS a host-visible event.
    # Written in `finally`, so a sweep that fails at rung k still reports rungs 1..k-1.
    import time as _time

    from .history_march import _record_march

    _step_s, _res, _bnd = [], [], []
    try:
        for k in range(n_steps):
            _t_step = _time.perf_counter()
            vals = {**fixed, **{name: _step_value(s, k) for name, s in seqs.items()}}
            at = ", ".join(f"{name}={np.asarray(s[k])!r}" for name, s in seqs.items())
            try:
                if mode == "nonlinear":
                    step = _step(vals, prev)
                    # The in-driver guard is blind under jit; judge this rung's solve out here, where the
                    # residual is concrete, and record it so `fem.stats` describes the step just taken.
                    # Verdict is computed inside the try (it forces the sync) but RAISED below, next to
                    # the finiteness check, so a stalled rung reports as itself rather than being
                    # re-wrapped as the surrounding "failed to converge".
                    _r_end, _bound, _conv = record_nonlinear_verdict(
                        lambda uu: _residual_at(vals, uu), step, prev, nonlinear, _who
                    )
                    if periodic is not None:
                        from .slip_runtime import check_pruned

                        check_pruned(periodic, vals)
                    # `None` means the rung was TRACED, so no verdict could be made -- that is not a stall.
                    _stalled = _conv is False
                    if periodic is None:
                        u = step
                    else:
                        prev_red, u = step, prolong_periodic(bind_periodic(periodic, vals), step)
                else:
                    A, b = op.evaluate(vals)
                    b = jnp.asarray(b).reshape(-1)
                    if use_slots or not prefer_direct:
                        solve = compose_linear_solve_fn(linear, precond, prev, fem)  # per step: x0 changes
                        u = solve(A, b)
                    else:
                        from ..._fem import _preferred_direct_solve

                        u = _preferred_direct_solve(A, b)  # direct: warm start is meaningless, robustness is not
                # Materialize INSIDE the try: dispatch is async, so a GPU-side failure (cuSolver raises on
                # a singular matrix where the CPU path returns NaN) surfaces at the first host read -- which
                # must be here, where the step context exists, not at the caller's first use.
                u_host = np.asarray(u)
            except RuntimeError as e:
                raise RuntimeError(
                    f"fem.solve(continuation=...): step {k + 1}/{n_steps} at {at} failed to converge. "
                    f"Refine the value sequence around this point, or pass "
                    f"nonlinear=jno.solve.newton(line_search=True). Original error: {e}"
                ) from e
            # Recorded BEFORE the verdicts below, so a rung that is refused still appears in the record.
            _step_s.append(_time.perf_counter() - _t_step)
            _res.append(_r_end if mode == "nonlinear" else None)
            _bnd.append(_bound if mode == "nonlinear" else None)
            if mode == "nonlinear" and _stalled:
                raise RuntimeError(
                    f"fem.solve(continuation=...): step {k + 1}/{n_steps} at {at} did not converge: "
                    f"residual norm {_r_end:.3e} against the tolerance atol + rtol*||r(x0)|| = "
                    f"{_bound:.3e}. The rung's iterate is NOT a root -- the march would carry it into "
                    "every later step as a warm start. Refine the value sequence around this point, "
                    "raise max_steps, or pass nonlinear=jno.solve.newton(line_search=True)."
                )
            if not bool(np.isfinite(u_host).all()):
                raise RuntimeError(
                    f"fem.solve(continuation=...): step {k + 1}/{n_steps} at {at} produced a non-finite "
                    "solution (a singular or diverging system). Refine the value sequence around this point."
                )
            prev = prev_red if periodic is not None and mode == "nonlinear" else u
            if spec.keep == "all":
                outs.append(_fin(u))
    finally:
        _done = len(_step_s)
        _grid = np.asarray(next(iter(seqs.values()))) if seqs else np.arange(n_steps)
        _judged = mode == "nonlinear" and _done and all(r is not None for r in _res)
        _record_march(
            what="continuation",
            coord=", ".join(seqs) or "step",
            grid=np.asarray(_grid, dtype=float).reshape(n_steps, -1)[:_done, 0],
            residual=_res if _judged else None,
            bound=_bnd if _judged else None,
            step_s=_step_s,
        )
    if spec.keep == "all":
        return jnp.stack(outs)
    return _fin(u)  # `prev` may be the REDUCED iterate; `u` is always the full-space solution
