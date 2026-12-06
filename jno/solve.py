"""``jno.solve`` -- the callables-only solver namespace for ``fem.solve``'s slots.

Every factory returns a configured **callable** (no strings anywhere): a linear solver
``(A, b, *, M=None, x0=None) -> x`` or a nonlinear driver ``(residual_fn, u0, *,
linear_solve=None) -> u``. All shipped solvers are pure JAX -- ``jit``- and ``vmap``-native,
differentiable through ``lax.custom_linear_solve`` / ``lax.custom_root`` -- and they *reuse*
existing implementations (``jax.scipy.sparse.linalg`` Krylov, the differentiable sparse-direct
``spsolve``) rather than re-implementing them. A user-written callable with the same signature
drops into the same slot; if it is pure JAX it inherits every transform automatically.

Usage::

    fem.solve(linear=jno.solve.cg(tol=1e-10), precond=jno.precond.jacobi())
    fem.solve(linear=jno.solve.lu())                      # differentiable sparse-direct
    fem.solve(nonlinear=jno.solve.newton(), x0=u_guess)   # warm-started Newton

Defaults when a slot is ``None``: Jacobi-preconditioned BiCGStab (steady linear) and :func:`newton` --
Newton on the assembled tangent with a Jacobi-BiCGStab inner solve, matrix-free Newton-Krylov where the
problem has no assembled tangent (nonlinear).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional

import jax
import jax.numpy as jnp
import numpy as _np

if TYPE_CHECKING:  # runtime import stays lazy inside remesh()/relocate()
    from .utils.solver.fem_adapt import AdaptSpec
    from .utils.solver.hmatrix import HierarchicalSpec
    from .utils.solver.march_checkpoint import CheckpointSpec

from .utils.solver.solver_api import (
    ContinuationSpec,
    LinearOperator,
    LinearSolver,
    NonlinearSolver,
    PrecondApplier,
)

__all__ = [
    "continuation",
    "LinearOperator",
    "LinearSolver",
    "NonlinearSolver",
    "lu",
    "dense",
    "cg",
    "bicgstab",
    "gmres",
    "fgmres",
    "minres",
    "cocg",
    "chebyshev",
    "amg",
    "hierarchical",
    "newton",
    "picard",
    "staggered",
    "eigs",
    "contour",
    "logdet",
    "trace",
    "applyfun",
    "diagonal",
    "svd",
    "lstsq",
    "bdf",
    "bdf2",
    "sdirk",
    "rosenbrock",
    "theta",
    "etdrk4",
    "coupling",
    "erk",
    "imex",
    "ptc",
    "piso",
    "simple",
    "exponential",
    "adaptive",
    "arclength",
    "remesh",
    "checkpoint",
    "enrich",
    "refine",
    "relocate",
]


def _preferred_direct_backend() -> str:
    """The backend of ``lu()`` when none is named: cuDSS where it runs, else JAX's ``spsolve``.

    Not a choice that depends on the problem: cuSolver's ``spsolve`` is a QR, and on a GPU with cuDSS it lost by more
    with every size (one parametric solve, RTX 3070: 280 ms against 11 ms at 7.6 k P2 dofs, 2.4 s against 36 ms at 13 k P1
    elasticity dofs, over 240 s against 0.13 s at 49 k P2 dofs). float64 only: the cuDSS extension's values are doubles."""
    import jax

    from .utils.solver.linear import _cudss_available
    from .utils.solver.placement import solve_device

    if jax.config.jax_enable_x64 and solve_device().platform == "gpu" and _cudss_available():
        return "cudss"
    return "device"


def lu(
    *, backend: str | None = None, host: bool | None = None, reuse: bool | None = None, float32: bool = False
) -> LinearSolver:
    """Differentiable sparse-direct solve (JAX ``spsolve``: cuSolver on GPU, native LU on CPU).

    Wraps the existing :func:`jno.utils.solver.linear.sparse_lu_solve` -- robust on the
    indefinite saddle-point systems where Jacobi-preconditioned Krylov stalls, reverse-mode
    differentiable in the matrix entries and the right-hand side. Direct: ignores ``x0`` and
    rejects a preconditioner. ``jit`` yes, and ``vmap`` -- so ``jax.jacrev`` / ``jax.jacfwd`` through
    a solve -- on every backend. How a batch is solved depends on the backend:

    * ``"host"``, ``"cudss"``, ``"pardiso"`` **factor once** for a batch against one matrix and solve the whole block of
      right-hand sides in one call -- the batch to pick for Jacobians and sensitivities. Measured
      (RTX 3070 box, float64, factorising on every call): ``jacrev`` over 32 outputs of a 2-D
      20k-DOF solve 108 ms against 58 ms for ONE solve, where ``"device"`` took 16.7 s.
    * ``"device"`` (cuSolver's sparse QR) takes one right-hand side, so it factorises every system:
      one per call by default, or ``jno.setup(lu_stack=k)`` stacked per call.

    Args:
        backend: WHERE the factorization happens. All three obey the same ``(A, b) -> x`` contract and
            are equally differentiable; they differ in speed, reach, and what they need installed.

            ``None`` (default) -- ``"cudss"`` where the solve runs on a GPU, it is installed and float64 is on, else
            ``"device"``. Decided when ``fem.solve`` (or ``jno.fdm``'s) composes the solve, under the ``jax.default_device``
            in force then; the solve's log line names which one ran. A caller that takes the spec without composing a
            solve (``jno.solve.eigs(linear=)``, a preconditioner's ``inner=``) gets ``"device"``.

            ``"device"`` -- JAX's ``spsolve``: cuSolver on a CUDA GPU, a native LU on CPU.
            No extra dependency, and the only one of the three that needs nothing installed.

            ``"host"`` -- SuperLU on the CPU via ``scipy``, keeping the rest of the solve where it is.
            Affordable because a direct solve factorises ONCE, so the operator crosses PCIe once
            rather than per iteration. It runs meshes cuSolver refuses outright (Stokes 26,908,
            H(curl) 26,154, 3-D Poisson 87,284), and on this machine beat cuSolver in all 12 measured
            points (0.15x-0.81x of its time). Read that as *cuSolver's sparse LU is weak*, not as
            *GPUs lose*: see ``"cudss"``. Its factorization is cached on the operator's CONTENT, so a
            constant-operator march factorizes once for the trajectory (measured 2.9x at 23,934 DOFs
            over 51 steps) and the adjoint reuses it; a Newton loop's steps are not kept (see ``reuse``).
            It is the CPU fallback for 3-D problems of moderate size, not the backend meant for them: its
            factors are the largest of the four (P2 elasticity, 36,648 unknowns: 48 M entries and 6 s), so on a
            3-D problem past a few 10k unknowns take ``"pardiso"`` (CPU) or ``"cudss"`` (GPU). SuperLU's
            symmetric ordering (``MMD_AT_PLUS_A``) stores 1.4-1.7x fewer entries on these operators but is
            slower overall (its ordering costs more than it saves; 15 s against 6 s there), so the default
            ordering stays.

            ``"cudss"`` -- NVIDIA cuDSS on the GPU. **The fastest of the three wherever it runs**, and
            on a COMPLEX form whose operator is complex symmetric (eddy currents: ``nu curl curl + j w
            sigma``) it factors the ``n x n`` complex matrix with LDL^T inside the compiled program (no host
            round trip; jit and grad run on the GPU) rather than LU on the real ``2n`` block. A REAL steady
            linear form whose operator jNO can show symmetric (its bilinear terms are the same set with trial
            and test swapped, its essential conditions eliminated symmetrically) is factored LDL^T inside the
            program too; anything it cannot show symmetric stays on LU, through a host callback. A pattern
            that is not symmetric stays on LU; values that are not (only checkable after the solve, under
            a trace) fail the residual gate. Two solves of one form in one program get a factor slot each. Values the slot's
            factors already came from are not factored again (a constant operator at every step of a march, a frozen
            solve inside an optimisation step): one compare on the device.
            The in-program path compiles a small extension with ``nvcc`` on first use (cached afterwards).
            It is the one to reach for on a Newton loop or a shift-invert eigensolve, because it separates
            the symbolic plan from the numeric factorization and jNO caches on the SPARSITY: the plan
            survives a change of values. Measured on an RTX 3070 (fp64 at 1/64 rate -- the
            *unfavourable* card) against host SuperLU: factorization 3.4 ms vs 79.9 ms on a
            Taylor-Hood Stokes saddle, 576 ms vs 64,856 ms on lap3d 50^3, and **64.7x per Newton step**
            at n=64,000. It also factors that Stokes saddle cuSolver calls singular, with smaller
            residuals. Needs the optional stack (``nvmath-python``, ``cudss``, ``cupy``) and a GPU;
            raises a clear ``ImportError`` otherwise. Fill-in still governs 3-D (69x-218x nnz growth
            at lap3d 20^3-40^3), so it moves the ceiling and makes device memory the binding
            constraint -- it is not a substitute for a preconditioner.

            ``"pardiso"`` -- Intel MKL PARDISO on the CPU, multithreaded. **The fastest
            FACTORIZATION of the four**, and the one to pick for a Newton loop: like cuDSS it splits
            symbolic analysis from numeric factorization, so the analysis survives a change of values.
            Measured on lap3d 50^3 (n=125,000) against single-threaded SuperLU's 65,212 ms:
            factorization **298 ms**, and a Newton re-factorization **296 ms -- 220x**, where cuDSS
            reaches 115x. Being on the CPU it is also the answer when a factorization will not fit in
            device memory. Its adjoint is cheaper than cuDSS's too: ``A^T x = b`` comes from the SAME
            factorization rather than a second one. On a COMPLEX steady form it factors the ``n x n`` complex
            operator ``A_r + i A_i`` itself (MKL's complex matrix types) instead of LU on the real ``2n``
            block: measured on a periodic Maxwell cell with exact faces (degree-2 N1E, 24k DOFs), half the
            factor memory and fewer host copies. A runtime-parameter override (``fem.solve(values=...)``)
            is refused on that route. Needs ``pypardiso`` (x86-64).

            **Choosing between the last two: pick by the phase your problem repeats.** A Newton loop
            re-FACTORIZES, so PARDISO wins. A shift-invert eigensolve or a constant-operator transient
            re-SOLVES against one factorization, and there cuDSS is 11x faster per solve (3.5 ms vs
            40 ms at lap3d 50^3) and additionally takes a whole block of right-hand sides at once.

            Between those two jNO does not choose: which wins depends on the phase your problem repeats and on
            hardware it cannot inspect.
        host: Deprecated alias for ``backend="host"``, kept so existing calls keep working. Passing
            both is an error.
        reuse: keep the factorization for a repeating operator (``"host"`` only; the other backends
            manage their own plan caches). Default ``None``: kept -- right for a constant-operator march and
            for an adjoint, where ``A^T x = b`` comes free from the forward factorization -- except in a
            Newton driver's forward steps. A Newton tangent changes every iteration, so the cache never hits
            there; keeping the factorizations held up to 8 of them (measured: 38.9 GB at 44,313 DOFs, against
            a flat 3.0 GB uncached at 28,675). The factorization at the converged root is kept, so the
            gradient's transpose solve reuses it. ``True`` / ``False`` force the choice everywhere.
            A factorization enters the cache only once its operator recurs (a second sighting after another
            operator was factored, or a third consecutive solve), so a re-solve loop that rescales a
            coefficient on every call keeps one factorization in memory, not eight: a block sweep over
            several operators pays one extra factorization per operator the first time round. In such a loop
            ``reuse=False`` is the leanest choice (nothing outlives its solve) and costs the adjoint a second
            factorization; measured on 13,116 unknowns, 3-D elasticity: RSS 997 MB with ``False``, 1079 MB
            by default, 2441 MB before the change.
        float32: factor in SINGLE precision and refine every answer in double (mixed-precision iterative
            refinement, LU-IR: Carson & Higham, SIAM J. Sci. Comput. 40, 2018) -- the same promise as every
            ``jno.precond`` constructor's ``float32=``: the answer is the double one, only the arithmetic is
            cheaper. The residual ``b - A x`` is formed with the double operator, the correction solves against
            the single factorization, and the loop stops at the double answer (relative residual ~1e-14, or where
            round-off floors it). ``"cudss"`` only (``backend=None`` means it): the factorization is where the
            time goes, and a consumer GPU runs float64 at 1/64 of its float32 rate. Measured on an RTX 3070
            (lap3d, symmetric and convective; factorize + solve + refinement): 2.2x at 8k unknowns, 3.3x at 64k,
            6.0x at 216k, in 1-2 refinement steps to a relative residual of 3e-16. It runs through the host
            callback with general/symmetric LU, never the in-program LDL^T path (that extension is double-only).
            An operator too ill-conditioned for single precision (refinement stalls above 1e-8) is factored in
            double instead, with one warning. A transpose (adjoint) solve gets its own single factorization.
    """
    if host is not None:
        if backend is not None:
            raise ValueError(
                f"jno.solve.lu() got both backend={backend!r} and host={host!r}. `host=` is the "
                f'deprecated spelling of backend="host" -- pass only backend=.'
            )
        backend = "host" if host else "device"
    if not isinstance(float32, bool):
        raise TypeError(f"jno.solve.lu(float32={float32!r}): must be True or False.")
    if float32:
        if backend not in (None, "cudss"):
            raise ValueError(
                f"jno.solve.lu(backend={backend!r}, float32=True): the single-precision factorization with "
                f"double refinement runs on 'cudss' only. Use backend='cudss' (or leave backend out), or float32=False."
            )
        backend = "cudss"
    if backend is None:
        # Which backend is known only at the solve: `jax.default_device` says where that runs, and it need not be
        # where this spec was built. Until then (a caller that does not compose it) this is the device's own solve.
        spec = lu(backend="device", reuse=reuse)
        spec.at_solve = lambda: lu(backend=_preferred_direct_backend(), reuse=reuse)
        return spec
    if backend not in ("device", "host", "cudss", "pardiso"):
        raise ValueError(
            f"jno.solve.lu(backend={backend!r}) is not a known backend. Use 'device' (JAX spsolve: "
            f"cuSolver on GPU, native LU on CPU), 'host' (CPU SuperLU via scipy), 'cudss' (NVIDIA "
            f"cuDSS on GPU -- fastest repeated SOLVE), or 'pardiso' (Intel MKL PARDISO on CPU -- "
            f"fastest FACTORIZATION). Install the last two with jax-numerical-operators[fem]."
        )

    def _fn(op: LinearOperator, b, *, M, x0):
        from .utils.solver.linear import cudss_lu_solve, host_lu_solve, pardiso_lu_solve, sparse_lu_solve

        solve = {
            "device": sparse_lu_solve,
            "host": host_lu_solve,
            "cudss": cudss_lu_solve,
            "pardiso": pardiso_lu_solve,
        }[backend]
        if op.bcoo is not None and float32:  # single factorization + double refinement: host-callback LU only
            return cudss_lu_solve(op.bcoo, b, float32=True)
        if op.bcoo is not None and backend == "cudss" and getattr(op, "solver_context", None):
            # A fused COMPLEX form ([[R, -I], [I, R]]) with a symmetric R + jI: factor the n x n complex
            # symmetric matrix (LDL^T) inside the compiled program instead of LU on the real 2n block through
            # a host callback. A REAL form whose operator is provably symmetric (the weak form is, and there are
            # no essential-BC rows -- `operator_key.symmetric_operator`): LDL^T inside the program too, so no host
            # round trip and the adjoint reuses the factors. None where it does not apply (no GPU extension, a
            # non-symmetric pattern): LU below.
            ctx = op.solver_context
            if ctx.get("complex_n") is not None or ctx.get("symmetric"):
                from .utils.solver.linear import cudss_ldl_solve

                x = cudss_ldl_solve(op.bcoo, b, ctx)
                if x is not None:
                    return x
        if op.bcoo is not None:
            # Only an explicit choice changes the call: the default keeps the two-argument convention, so
            # nothing that wraps or stubs host_lu_solve has to know this option exists.
            if backend == "host" and reuse is not None:
                return solve(op.bcoo, b, reuse=reuse)
            return solve(op.bcoo, b)
        # a dense operator gets the dense direct solve — BCOO.fromdense would need a concrete
        # nse, which does not exist under jit/vmap tracing. SAY SO when that silently drops a
        # backend the caller asked for by name: the answer is the same, but `backend="pardiso"`
        # is chosen for speed, and getting LAPACK instead without a word is the kind of silent
        # substitution that makes a benchmark meaningless. (The sparse path above raises a clear
        # ImportError when the backend's stack is absent; this branch never reaches it.)
        if backend not in ("device", "host"):
            logging.getLogger("jno").info(
                "jno.solve.lu(backend=%r): the operator is dense, so the backend is not used — a dense "
                "operator cannot be handed to a sparse factorization without a concrete nse. Falling back "
                "to jnp.linalg.solve (same answer, LAPACK not %s).",
                backend,
                backend,
            )
        return jnp.linalg.solve(op.dense(), b)

    # No `key`, so the composer leaves this on the eager path. What compiling the composed solve buys
    # is the removal of per-ITERATION Python dispatch; a direct solver issues one `spsolve` and has
    # none to remove, so it would pay a compile for nothing.
    # the name carries the placement, so two specs that factor in different memories are not
    # reported (or cached) as though they were the same solver
    name = {"device": "lu", "host": "lu-host", "cudss": "lu-cudss", "pardiso": "lu-pardiso"}[backend]
    # `multi_rhs` lets a caller holding a BLOCK of right-hand sides (the shift-invert eigensolver's
    # block Krylov sweep) hand the whole block over in one call instead of looping its columns.
    # `host_kernel` names the numpy-level solve this spec corresponds to, for the callers that run
    # on the host and cannot go back through JAX -- notably ARPACK's shift-invert OPinv in the
    # non-symmetric eigensolver. "device" has none: it IS a JAX primitive.
    traits = {
        "vmap": "yes",
        "multi_rhs": backend == "cudss",
        "host_kernel": None if backend == "device" else backend,
        "solver_context": backend == "cudss",
        # factors a COMPLEX form's n x n operator itself (MKL complex mtypes), so fem.solve hands it the
        # complex operator rather than the real-equivalent 2n block: half the factor memory, and the
        # periodic reduction and host copies run on the n-sized legs. NOT cuDSS: its complex LDL^T
        # (``cudss_ldl_solve``) takes the fused 2n block and factors R + jI from it inside the program, with
        # runtime parameters and gradients; handed the complex legs it saw an operator of the wrong size
        "complex_native": backend == "pardiso",
    }
    return LinearSolver(_fn, name=name, direct=True, traits=traits, settings={"reuse": reuse, "float32": float32})


def dense() -> LinearSolver:
    """Dense LAPACK solve (``jnp.linalg.solve``) on the densified operator.

    ``O(N^2)`` memory / ``O(N^3)`` time -- the right answer for small systems and coarse
    blocks; ``vmap``-native. Direct: ignores ``x0``, rejects a preconditioner.
    """

    def _fn(op: LinearOperator, b, *, M, x0):
        return jnp.linalg.solve(op.dense(), b)

    return LinearSolver(_fn, name="dense", direct=True)  # one LAPACK call: no iteration to compile away


def _unit_scaled(M, b):
    """``M`` rescaled so that ``‖M b‖ = ‖b‖``, for a left-preconditioned GMRES.

    Left-preconditioned GMRES stops when the PRECONDITIONED residual ``‖M(b − Ax)‖`` falls below
    ``tol·‖b‖``, an UNpreconditioned norm. A preconditioner far from unit scale moves that test by its
    scale: with Jacobi on rows of size ~2e4 (a Newmark wave step), a warm start at a true residual of
    1.5e-4 read as 7.5e-9 and was returned without a single iteration. A constant multiple of ``M``
    leaves the Krylov iterates unchanged and puts both norms on the same scale, so ``tol`` means what
    it says."""
    Mb = jnp.linalg.norm(M(b))
    scale = jnp.where(Mb > 0, jnp.linalg.norm(b) / jnp.where(Mb > 0, Mb, 1.0), 1.0)
    return lambda r: scale * M(r)


def _krylov(name: str, tol: float, atol: float, maxiter: Optional[int], truncate: bool = False, **fixed):
    # Routed through `_firewalled` for the same reason the raw solvers are: `jax.scipy.sparse.linalg`
    # wraps itself in `custom_linear_solve`, so its transpose solve is JAX's -- out of reach, and
    # unchecked. Taking the firewall ourselves makes the adjoint an explicit call we can gate, and
    # lets a non-symmetric preconditioner be transposed for it (see `_firewalled`). The extra
    # `custom_linear_solve` costs nothing: the outer one intercepts differentiation, so the inner is
    # never transposed.
    def _fn(op: LinearOperator, b, *, M, x0, rtol=None):
        tol_ = tol if rtol is None else rtol  # a per-call tolerance (traced allowed) replaces the spec's
        if name == "cg" and (getattr(M, "low_precision", False) or getattr(M, "nonsymmetric", False)):
            # A float32 preconditioner is only approximately symmetric: standard CG's beta then loses
            # conjugacy and was measured stopping at a TRUE residual of 6e-6 against a requested 1e-8
            # (float32 FSAI, 3-D elasticity), silently. Flexible CG is robust to that at no extra products.
            from .utils.solver.krylov import flexible_cg

            raw = _counting(
                lambda mv, rhs, M, x0: flexible_cg(
                    mv, rhs, M=M, x0=x0, tol=tol_, atol=atol, maxiter=maxiter or 20_000, return_iters=True
                ),
                "jno.solve.cg (flexible)",
            )
        elif name in ("cg", "bicgstab"):
            # jax.scipy's own loops, keeping the iteration count they discard (fem.stats, #104).
            from .utils.solver.krylov import bicgstab_counted, cg_counted

            method = cg_counted if name == "cg" else bicgstab_counted
            raw = _counting(
                lambda mv, rhs, M, x0: method(mv, rhs, x0=x0, tol=tol_, atol=atol, maxiter=maxiter, M=M),
                f"jno.solve.{name}",
            )
        elif name == "gmres":
            # Ours, not jax's: jax's batched GMRES finishes every restart cycle whatever the residual
            # (30 preconditioner applies where 3 suffice, under a multigrid M), and its incremental one
            # reads a loop predicate back to the host several times per step, which on a GPU drains
            # the stream each time. `gmres_chunked` checks every few steps. Left-preconditioned with
            # M rescaled, so it stops on the same quantity jax's did and `tol` keeps its meaning.
            from .utils.solver.krylov import gmres_chunked
            from .utils.solver.solver_api import record_iterations

            restart = fixed["restart"]

            def raw(mv, rhs, M, x0, _side="forward"):
                if M is not None:
                    M = _unit_scaled(M, rhs)
                # `maxiter` counts restart cycles, as it does for jax's (whose default is 10 n of them)
                cycles = maxiter if maxiter is not None else 10 * rhs.shape[0]
                x, it = gmres_chunked(
                    mv,
                    rhs,
                    M=M,
                    x0=x0,
                    tol=tol_,
                    atol=atol,
                    restart=restart,
                    maxiter=cycles * restart,
                    side="left",
                    return_iters=True,
                )
                record_iterations(it, f"jno.solve.{name}", side=_side)
                return x
        else:
            from .utils.solver.krylov import gmres as _scaled_gmres
            from .utils.solver.solver_api import record_iterations

            def raw(mv, rhs, M, x0, _side="forward"):
                if M is not None:
                    M = _unit_scaled(M, rhs)
                # Upstream restarted GMRES exposes no count; say so in fem.stats rather than omit it.
                record_iterations(None, f"jno.solve.{name}", side=_side)
                return _scaled_gmres(mv, rhs, x0=x0, tol=tol_, atol=atol, maxiter=maxiter, M=M, **fixed)[0]

        gate = None if atol or rtol is not None else tol
        return _firewalled(raw, op, b, M=M, x0=x0, symmetric=(name == "cg"), name=name, tol=gate, check=not truncate)

    # `key` must name every argument that changes the iteration -- see LinearSolver. `fixed` is
    # per-method extra configuration (GMRES's restart), so it goes in sorted rather than by position.
    return LinearSolver(
        _fn,
        name=name,
        key=(tol, atol, maxiter, truncate, tuple(sorted(fixed.items()))),
        settings=dict(tol=tol, atol=atol, maxiter=maxiter, truncate=truncate, **fixed),
        accepts_rtol=True,
    )


def cg(*, tol: float = 1e-8, atol: float = 0.0, maxiter: Optional[int] = 20_000, truncate: bool = False) -> LinearSolver:
    """Conjugate gradients (``jax.scipy.sparse.linalg.cg``) -- **symmetric positive-definite**
    systems only (Poisson, elasticity, mass matrices). Cheapest per iteration; takes ``M`` and
    ``x0``. Implicitly differentiable upstream via ``lax.custom_linear_solve``.

    ``truncate=True`` returns the iterate the loop stops at, after ``maxiter`` steps or at ``tol``, without the
    residual check that otherwise refuses an unconverged solve: ``cg(maxiter=k, truncate=True)`` is iterate
    ``k`` from ``x0``, to watch the error fall step by step. Not for answers: nothing says it converged."""
    return _krylov("cg", tol, atol, maxiter, truncate)


def bicgstab(
    *, tol: float = 1e-8, atol: float = 0.0, maxiter: Optional[int] = 20_000, truncate: bool = False
) -> LinearSolver:
    """BiCGStab (``jax.scipy.sparse.linalg.bicgstab``) -- general non-symmetric systems.
    With ``precond=jno.precond.jacobi()`` this reproduces the historic ``fem.solve()``
    steady-linear default exactly.

    ``truncate=True`` returns the iterate the loop stops at, after ``maxiter`` steps or at ``tol``, without the
    residual check that otherwise refuses an unconverged solve: ``bicgstab(maxiter=k, truncate=True)`` is iterate
    ``k`` from ``x0``, to watch the error fall step by step. Not for answers: nothing says it converged."""
    return _krylov("bicgstab", tol, atol, maxiter, truncate)


def gmres(
    *, tol: float = 1e-8, atol: float = 0.0, maxiter: Optional[int] = None, restart: int = 30, truncate: bool = False
) -> LinearSolver:
    """Restarted GMRES (:func:`jno.utils.solver.krylov.gmres_chunked`) --
    non-symmetric systems where BiCGStab's erratic convergence hurts; memory grows with ``restart``.
    Stops on the preconditioned residual, as JAX's GMRES does. For an *iterative*
    (e.g. multigrid-with-tolerance) preconditioner a flexible variant (FGMRES) is required --
    planned; see ``plans/fem-solver-api.md``.

    ``truncate=True`` returns the iterate the loop stops at, after ``maxiter`` steps or at ``tol``, without the
    residual check that otherwise refuses an unconverged solve: ``gmres(maxiter=k, truncate=True)`` is the iterate
    after ``k`` steps from ``x0``, to watch the error fall step by step. Not for answers: nothing says it converged."""
    return _krylov("gmres", tol, atol, maxiter, truncate, restart=restart)


def _raw_on(raw, mv, rhs, M, x0, side):
    """Call a raw iteration, labelled with the side it solves when it records (:func:`_counting`); a raw
    handed to :func:`_firewalled` from elsewhere takes no label."""
    import inspect

    if "_side" in inspect.signature(raw).parameters:
        return raw(mv, rhs, M=M, x0=x0, _side=side)
    return raw(mv, rhs, M=M, x0=x0)


def _counting(counted, who: str):
    """A raw ``(mv, rhs, M, x0) -> x`` iteration from one returning ``(x, k[, broke])``, recording ``k`` for
    ``fem.stats`` (#104). ``_side`` tells the firewall's transpose solve apart from the forward one."""

    def raw(mv, rhs, M, x0, _side="forward"):
        from .utils.solver.solver_api import record_iterations

        out = counted(mv, rhs, M, x0)
        record_iterations(out[1], who, side=_side, broke=out[2] if len(out) > 2 else None)
        return out[0]

    return raw


def _firewalled(raw, op: LinearOperator, b, *, M, x0, symmetric: bool, name: str, tol=None, check: bool = True):
    """Run a raw (non-differentiable) iteration inside ``lax.custom_linear_solve``.

    The differentiability firewall: gradients w.r.t. ``b`` and anything the matvec closes over
    come from the implicit transpose solve — the loop itself is never differentiated, and the
    preconditioner needs no gradient path at all. The transpose solve runs the same iteration
    on ``A^T`` (on ``A`` itself when ``symmetric``), reusing ``M`` (legitimate: a preconditioner
    only affects convergence speed, never the converged solution).
    """
    from .utils.solver.solver_api import gate_rtol_for, residual_gate

    # the gate follows the tolerance the solve was asked for (gate_rtol_for): a fixed 1e-4 gate let a
    # solve asked for 1e-8 stop on its step cap at 1.8e-5 and return a 1.7 %-wrong answer without a word
    g = gate_rtol_for(tol)
    if not check:  # `truncate=True`: the iterate is wanted as it is, converged or not
        residual_gate = lambda mv, rhs, x, *a, **k: x  # noqa: E731
    fwd = lambda _mv, rhs: residual_gate(
        op.mv, rhs, raw(op.mv, rhs, M=M, x0=x0), f"jno.solve.{name}", side="forward", rtol=g
    )
    if symmetric:
        # custom_linear_solve runs the SAME solve for the transpose; label it as such in fem.stats.
        rev = lambda _mv, rhs: residual_gate(  # noqa: E731
            op.mv, rhs, _raw_on(raw, op.mv, rhs, M, x0, "transpose"), f"jno.solve.{name}", side="transpose", rtol=g
        )
    else:
        # The reverse pass solves A^T y = v and MUST be preconditioned by M^T, not M: a
        # preconditioner never changes the converged solution, but for a non-symmetric M
        # (block-triangular Schur, ILU) M approximates A^{-1} and is near-useless for A^T, so the
        # adjoint Krylov solve runs almost unpreconditioned -- orders of magnitude more iterations
        # than the forward (empirically ~90x the forward step for a Taylor-Hood Navier-Stokes
        # step). jno.precond appliers carry a structural transpose (PrecondApplier.T); a bare
        # callable preconditioner has none, so we fall back to reusing M (correct, maybe slow).
        M_T = M.T if isinstance(M, PrecondApplier) else M
        # The adjoint every gradient flows through, and until now the one solve here with no
        # convergence check of any kind: the check this replaced saw only the forward `x`, and was a
        # no-op under tracers besides. A Krylov iteration that leaves on its step cap returns its last
        # iterate silently, so a broken adjoint arrived as a perfectly plausible gradient.
        rev = lambda _mv, rhs: residual_gate(
            op.T.mv, rhs, _raw_on(raw, op.T.mv, rhs, M_T, None, "transpose"), f"jno.solve.{name}", side="transpose", rtol=g
        )
    return jax.lax.custom_linear_solve(op.mv, b, fwd, transpose_solve=rev, symmetric=symmetric)


def fgmres(*, tol: float = 1e-8, restart: int = 30, maxiter: int = 1000) -> LinearSolver:
    """Flexible restarted GMRES (Saad 1993, Alg. 2.2; see
    :func:`jno.utils.solver.krylov.fgmres`) — the outer solver to use when the preconditioner is
    itself **iterative** (an inner Krylov sweep, a multigrid cycle with a tolerance, a block/Schur
    recipe with inexact inner solves), which plain GMRES's fixed-``M`` assumption forbids.
    Memory: two ``(restart, n)`` bases."""

    def _fn(op: LinearOperator, b, *, M, x0, rtol=None):
        from .utils.solver.krylov import fgmres as _raw

        tol_ = tol if rtol is None else rtol
        raw = _counting(
            lambda mv, rhs, M, x0: _raw(mv, rhs, M=M, x0=x0, tol=tol_, restart=restart, maxiter=maxiter, return_iters=True),
            "jno.solve.fgmres",
        )
        return _firewalled(raw, op, b, M=M, x0=x0, symmetric=False, name="fgmres", tol=tol if rtol is None else None)

    return LinearSolver(_fn, name="fgmres", key=(tol, restart, maxiter), accepts_rtol=True)


def minres(*, tol: float = 1e-8, maxiter: int = 2000) -> LinearSolver:
    """MINRES (Paige & Saunders 1975, §5; see :func:`jno.utils.solver.krylov.minres`) — the
    Krylov method for **symmetric indefinite** systems: Stokes/Biot saddle points, biharmonic
    (Argyris/Morley), shifted Helmholtz-like operators. Monotone residual where BiCGStab is
    erratic; ``O(1)`` memory where GMRES grows with ``restart``. The preconditioner must be
    symmetric positive definite even when ``A`` is indefinite."""

    def _fn(op: LinearOperator, b, *, M, x0, rtol=None):
        from .utils.solver.krylov import minres as _raw

        tol_ = tol if rtol is None else rtol
        raw = _counting(
            lambda mv, rhs, M, x0: _raw(mv, rhs, M=M, x0=x0, tol=tol_, maxiter=maxiter, return_iters=True),
            "jno.solve.minres",
        )
        return _firewalled(raw, op, b, M=M, x0=x0, symmetric=True, name="minres", tol=tol if rtol is None else None)

    return LinearSolver(_fn, name="minres", key=(tol, maxiter), settings=dict(tol=tol, maxiter=maxiter), accepts_rtol=True)


def cocg(*, tol: float = 1e-8, maxiter: int = 2000) -> LinearSolver:
    """COCG (van der Vorst & Melissen 1990; see :func:`jno.utils.solver.krylov.cocg`) — the Krylov
    method for **complex-symmetric** systems, ``A = A^T`` and not ``A = A^H``: time-harmonic
    eddy-current (A-V), Helmholtz, RCWA. Replacing the Hermitian inner product by the bilinear
    ``x^T y`` keeps CG's short recurrence, so this costs ``O(n)`` memory and one matvec per
    iteration where GMRES needs a ``(restart, n)`` basis and a restart parameter.

    Use it only when the operator really is complex-symmetric — ``jno.fem`` gives that after the
    ``V = jw*Vt`` column scaling of an A-V system, and a Helmholtz form is symmetric as assembled.
    On a Hermitian or non-symmetric operator the recurrence is not valid; use ``minres`` or
    ``fgmres``. Unlike CG on an SPD matrix, COCG can break down (the bilinear form is indefinite);
    it then returns its last iterate and the residual guard raises."""

    def _fn(op: LinearOperator, b, *, M, x0, rtol=None):
        from .utils.solver.krylov import cocg as _raw

        tol_ = tol if rtol is None else rtol
        raw = _counting(
            lambda mv, rhs, M, x0: _raw(mv, rhs, M=M, x0=x0, tol=tol_, maxiter=maxiter, return_iters=True),
            "jno.solve.cocg",
        )
        # symmetric=True means A == A^T, which is exactly COCG's precondition — so
        # lax.custom_linear_solve reuses the forward solve for the transpose (adjoint) solve.
        return _firewalled(raw, op, b, M=M, x0=x0, symmetric=True, name="cocg", tol=tol if rtol is None else None)

    return LinearSolver(_fn, name="cocg", key=(tol, maxiter), settings=dict(tol=tol, maxiter=maxiter), accepts_rtol=True)


def chebyshev(
    *,
    lmin: Optional[float] = None,
    lmax: Optional[float] = None,
    tol: float = 1e-8,
    maxiter: int = 500,
    bound_iters: int = 30,
    lmin_ratio: float = 1.0 / 30.0,
    safety: float = 1.05,
) -> LinearSolver:
    """Chebyshev semi-iteration for **SPD** systems (Golub & Varga 1961; Saad 2003 §12.3,
    Alg. 12.1; see :func:`jno.utils.solver.krylov.chebyshev_iteration`). Inner-product free —
    matvecs and AXPYs only, no reductions — so it shines under ``vmap`` and on GPU where CG's
    dot products serialise. Needs spectrum bounds of ``M^{-1} A``: pass ``lmin``/``lmax`` when
    known; otherwise **both** ends are measured by ``bound_iters`` steps of Lanczos (Lanczos 1950,
    §II — the extreme Ritz values of the tridiagonal), for the same one-matvec-per-step cost as
    the power iteration it replaces. Without the optional :mod:`matfree` package this falls back
    to power iteration for ``lmax`` and the ``lmin = lmin_ratio * lmax`` guess, which converges
    more slowly and, when the true ratio is smaller than assumed, leaves the lowest modes outside
    the fitted interval where the polynomial amplifies them."""

    def _fn(op: LinearOperator, b, *, M, x0):
        from .utils.solver.krylov import chebyshev_iteration, spectrum_bounds

        lo, hi = spectrum_bounds(
            op.mv,
            b.shape[0],
            dtype=b.dtype,
            iters=bound_iters,
            M=M,
            lmin=lmin,
            lmax=lmax,
            safety=safety,
            lmin_ratio=lmin_ratio,
        )
        raw = _counting(
            lambda mv, rhs, M, x0: chebyshev_iteration(
                mv, rhs, lmin=lo, lmax=hi, M=M, x0=x0, tol=tol, maxiter=maxiter, return_iters=True
            ),
            "jno.solve.chebyshev",
        )
        return _firewalled(raw, op, b, M=M, x0=x0, symmetric=True, name="chebyshev")

    # `jit: False` -- `spectrum_bounds` measures the spectrum and then branches on what it measured
    # (a collapsed or inverted Lanczos interval is rejected), which a tracer cannot answer. Passing
    # explicit lmin=/lmax= does not change that: the same code path still validates them.
    return LinearSolver(_fn, name="chebyshev", traits={"jit": False})


def _require_jaxamg():
    try:
        import jaxamg
    except ImportError as e:  # optional GPU dependency — see the message for the system requirements
        raise ImportError(
            "jno.solve.amg() needs the optional dependency `jaxamg` (NVIDIA AmgX wrapped as a JAX "
            "primitive). Install it with `pip install jax-numerical-operators[amg]` (the `amg` extra); it "
            "also requires a prebuilt AmgX 2.5+, CUDA Toolkit 12+, JAX-with-CUDA, and an MPI stack "
            "(mpi4py / mpi4jax). Install those into your environment, then retry."
        ) from e
    return jaxamg


def amg(
    *, tol: float = 1e-6, maxiter: int = 500, krylov: Optional[str] = "PBICGSTAB", config: Optional[dict] = None
) -> LinearSolver:
    """GPU algebraic-multigrid solve via **jaxamg** (NVIDIA AmgX wrapped as a JAX primitive).

    A self-contained solver: it runs an AMG-preconditioned Krylov iteration (or pure AMG) entirely on
    the GPU/device — the on-device counterpart to the host-side pyamg used by ``jno.precond.amg``.
    Ideal for large H¹-elliptic systems (Poisson, diffusion, elasticity) and, via
    ``jno.precond.inner(jno.solve.amg(...))``, as the smoother inside an outer flexible-Krylov solve
    (e.g. the auxiliary nodal solves of a future H(curl) AMS preconditioner). Plain AMG will **not**
    converge on a raw curl-curl (H(curl)) system — that needs AMS on top.

    ``config`` (a full AmgX-format dict) overrides the convenience args entirely; otherwise a config is
    built from ``tol``/``maxiter``/``krylov`` (``krylov=None`` → pure AMG, else an AMG-preconditioned
    ``krylov`` Krylov, e.g. ``"PBICGSTAB"``/``"GMRES"``/``"PCG"``). Needs an **assembled** operator
    (hands the sparse matrix to jaxamg); errors on a matrix-free operator. Direct-style: takes no outer
    ``precond=`` (it owns its AMG preconditioner) and ignores ``x0``.

    Optional dependency — jaxamg is imported lazily; see :func:`_require_jaxamg` for the requirements.

    Reference: Liu, Fan & Wang, *JAX-AMG: A GPU-Accelerated Differentiable Sparse Linear Solver Library
    for JAX*, arXiv:2606.09001 (2026); wraps NVIDIA AmgX (Naumov et al., 2015).
    """

    def _fn(op: LinearOperator, b, *, M, x0):
        A = op.bcoo
        if A is None:
            raise ValueError(
                "jno.solve.amg() needs an assembled (sparse) operator — it cannot solve a matrix-free "
                "operator. Use a Krylov solver (cg/bicgstab/fgmres) for matrix-free systems."
            )
        jaxamg = _require_jaxamg()
        if config is not None:
            cfg = dict(config)
        elif krylov:
            cfg = {
                "solver": krylov,
                "preconditioner": {"solver": "AMG"},
                "tolerance": float(tol),
                "max_iters": int(maxiter),
            }
        else:
            cfg = {"solver": "AMG", "tolerance": float(tol), "max_iters": int(maxiter)}
        x, _info = jaxamg.solve(A, b, config=cfg)
        return jnp.asarray(x).reshape(-1)

    # AmgX owns the solve; treat as direct (no outer preconditioner). vmap left "no" (AmgX/MPI primitive
    # is not a pure-JAX batching op) — loop for batched solves. No `key`, so the composer keeps this
    # eager: AmgX builds its hierarchy from the matrix VALUES, and whether that setup survives a tracer
    # is unverified here (jaxamg needs a GPU + AmgX, absent from this environment). Nothing is lost —
    # the solve is one AmgX call, with no per-iteration Python dispatch to compile away.
    return LinearSolver(_fn, name="amg", direct=True, traits={"vmap": "no"})


def _root_driver(
    name, *, damping, rtol, atol, max_steps, inner_tol, inner_maxit, line_search, ls_max, ls_c, direct=False,
    reuse=False, anderson=0, stall=None, ptc=None,
) -> NonlinearSolver:  # fmt: skip
    from .utils.solver.newton_krylov import _ptc_check, _stall_check

    stall = _stall_check(stall)
    ptc = _ptc_check(ptc)
    if ptc is not None and direct is False:
        raise ValueError(
            f"jno.solve.{name}(ptc=...) scales its pseudo-time term by the diagonal of the ASSEMBLED tangent; the "
            f"matrix-free mode (direct=False) never assembles one: use direct=True or the default direct=None."
        )
    if ptc is not None and reuse:
        raise ValueError(
            f"jno.solve.{name}(ptc=...) shifts the tangent by a new pseudo-time step every step, so there is no "
            f"tangent to reuse: drop reuse=True."
        )
    if reuse and direct is False:
        raise ValueError(
            f"jno.solve.{name}(reuse=True) keeps the ASSEMBLED tangent between steps (and, for the sparse-direct "
            f"driver, its factorization). The matrix-free mode (direct=False) never assembles one, so there is "
            f"nothing to reuse: use the default direct=None (assembled tangent, iterative solve) or direct=True."
        )

    # direct: True = assembled tangent + sparse LU; None = assembled tangent + iterative inner solve when the
    # assembler provides one, matrix-free otherwise (newton's default); False = always matrix-free.
    def _fn(residual_fn, u0, *, linear_solve=None, jacobian=None, tangent0=None, info=None):
        # `tangent0`: a tangent the caller carries between calls (a time march, step to step) -- honoured only
        # with reuse=True and an assembled tangent. `info` (a dict) receives the solve's own residual norms
        # and, with reuse, its last tangent; see newton_direct.
        carry = {"info": info} if jacobian is not None and direct is not False else {}
        # (``reuse`` keeps an assembled tangent between steps; with none assembled it has nothing to keep, and a
        # march's default Newton asks for it, so it is not refused.)
        if direct is None and getattr(jacobian, "matrix_free", False) and ptc is not None:
            raise ValueError(
                f"jno.solve.{name}(ptc=...) shifts the ASSEMBLED tangent, and jno.fem(matrix_free=True) assembles "
                f"none: pass direct=True to assemble it anyway, or drop ptc."
            )
        if ptc is not None:
            if jacobian is None and not direct:
                raise ValueError(
                    f"jno.solve.{name}(ptc=...) needs the assembled tangent, and this problem has none (a residual-only "
                    f"operator): use direct=True, which materialises it, or drop ptc."
                )
            carry["ptc"] = ptc
        if reuse and jacobian is not None and direct is not False:
            carry["tangent0"] = tangent0
        if direct is None and jacobian is not None and not getattr(jacobian, "matrix_free", False):
            # The default: Newton on the ASSEMBLED tangent, solved iteratively -- the composed
            # ``linear=``/``precond=`` slots if given, else Jacobi-BiCGStab (see newton_default).
            from .utils.solver.newton_krylov import assembled_krylov_solve, newton_direct

            return newton_direct(
                residual_fn,
                jacobian,
                u0,
                rtol=rtol,
                atol=atol,
                max_steps=max_steps,
                damping=damping,
                line_search=line_search,
                ls_max=ls_max,
                ls_c=ls_c,
                linear_solve=linear_solve if linear_solve is not None else assembled_krylov_solve(inner_tol, inner_maxit),
                reuse=reuse,
                stall=stall,
                **carry,
            )
        if direct:
            # Sparse-direct Newton: factorize the ASSEMBLED tangent each step (robust on saddles / stiff
            # drag where the matrix-free Krylov inner solve stalls). Needs the assembler-provided Jacobian.
            if jacobian is None:
                # No assembled tangent (a residual-only operator, or a nonlocal term that did not declare
                # which DOFs it touches): the user asked for a direct solve, so materialise the Jacobian DENSELY.
                jacobian, linear_solve = _dense_tangent(residual_fn, u0, linear_solve)
            from .utils.solver.newton_krylov import newton_direct

            return newton_direct(
                residual_fn,
                jacobian,
                u0,
                rtol=rtol,
                atol=atol,
                max_steps=max_steps,
                damping=damping,
                line_search=line_search,
                ls_max=ls_max,
                ls_c=ls_c,
                # the composed ``linear=``/``precond=`` slots, over the ASSEMBLED tangent; None keeps
                # the historic sparse-LU default
                linear_solve=linear_solve,
                reuse=reuse,
                stall=stall,
                **carry,
            )
        from .utils.solver.newton_krylov import newton_krylov

        return newton_krylov(
            residual_fn,
            u0,
            rtol=rtol,
            atol=atol,
            max_steps=max_steps,
            inner_tol=inner_tol,
            inner_maxit=inner_maxit,
            linear_solve=linear_solve,
            # the assembler's diagonal-only pass, when it offers one: Jacobi without the matrix
            jacobian_diag=getattr(jacobian, "diag", None),
            jacobian_sem=getattr(jacobian, "sem", None),
            damping=damping,
            line_search=line_search,
            ls_max=ls_max,
            ls_c=ls_c,
            anderson=anderson,
            stall=stall,
        )

    # The tolerances travel WITH the spec, not just inside the closure: a driver run under `lax.scan`
    # (the load-path march) cannot raise on non-convergence from inside the trace, so the caller
    # re-checks outside it — and it must judge against the tolerance the user actually asked for.
    config = dict(
        damping=damping, rtol=rtol, atol=atol, max_steps=max_steps, inner_tol=inner_tol, inner_maxit=inner_maxit,
        line_search=line_search, ls_max=ls_max, ls_c=ls_c, direct=direct,
    )  # fmt: skip
    if anderson:
        config["anderson"] = anderson
    if reuse:
        config["reuse"] = reuse
    if stall is not None:
        config["stall"] = stall
    if ptc is not None:
        config["ptc"] = ptc
    return NonlinearSolver(
        _fn,
        name=name,
        direct=direct,
        traits={"rtol": rtol, "atol": atol, "carries_tangent": bool(reuse), "reports_info": direct is not False},
        config=config,
    )


def _dense_tangent(residual_fn, u0, linear_solve):
    """``(jacobian, linear_solve)`` for a direct Newton on a problem with no assembled tangent.

    The Jacobian is formed by forward-mode AD of the whole residual -- ``n`` JVPs per Newton step into an
    ``n x n`` dense matrix -- and factorised with dense LU unless a ``linear=`` slot was given (it then
    receives the dense matrix). Exact and differentiable, but its cost is ``O(n^2)`` memory and ``O(n^3)``
    per factorisation, so it is announced with its size. There is no cap: what fits depends on the machine,
    and an allocation that does not fit fails where it is made."""
    from .utils.logger import get_logger

    n = int(_np.size(u0))
    get_logger().warning(
        f"newton(direct=True): this problem has no assembled tangent (a residual-only operator, or a "
        f"nonlocal term that does not declare the DOFs it touches), so its Jacobian is materialised DENSE by "
        f"forward-mode AD: {n} x {n} = {8 * n * n / 2**20:.1f} MB, {n} JVPs and a dense LU per Newton step. "
        f"Fine for small problems; for large ones use the matrix-free default (drop direct=True)."
    )

    def jacobian(u):
        return jax.jacfwd(lambda v: jnp.asarray(residual_fn(v)).reshape(-1))(jnp.asarray(u).reshape(-1))

    return jacobian, linear_solve if linear_solve is not None else (lambda A, b: jnp.linalg.solve(A, b))


def newton(
    *,
    damping: float = 1.0,
    rtol: float = 1e-8,
    atol: float = 1e-8,
    max_steps: int = 100,
    inner_tol: float = 1e-10,
    inner_maxit: int = 2000,
    line_search: bool = False,
    ls_max: int = 25,
    ls_c: float = 1e-4,
    direct: bool | None = None,
    reuse: bool = False,
    stall: int | None = None,
    ptc: float | None = None,
) -> NonlinearSolver:
    """Newton root-find, as a configurable slot. Three inner-solve modes:

    * **default (``direct=None``) -- the ASSEMBLED tangent, solved iteratively.** Wherever the assembler
      provides the tangent (native nonlinear FEM, the transient stepper), each step assembles ``J(u)`` and
      solves it with the ``linear=``/``precond=`` slots -- by default Jacobi-BiCGStab -- so an inner
      iteration is one SpMV instead of two Jacobian-vector products through the element loop, and a
      preconditioner that needs an assembled matrix (``jacobi``, a built ``amg``) composes. Measured on a
      3-D P1 ``-div((1+u^2) grad u)`` problem (RTX 3070): 2.3-3.4x faster than the matrix-free Newton at
      10k-87k DOF, same root. A problem with no assembled tangent (a residual-only operator) falls back to
      the matrix-free mode automatically.
    * **``direct=False`` (matrix-free)** -- ``J @ v`` from a JVP, inner matrix-free solve (default
      Jacobi-BiCGStab, its diagonal from a diagonal-only pass of the assembler; or the ``linear=`` /
      ``precond=`` slots, ``precond=jno.precond.jacobi()`` included). No tangent is ever stored, so it is the
      choice when the assembled tangent would not fit in memory. The previous default.
    * **``direct=True`` (sparse-direct)** -- factorize the ASSEMBLED tangent each step with a sparse LU
      (or the ``linear=`` slot's direct solver). Robust on **indefinite / ill-conditioned** systems -- a
      Taylor-Hood velocity/pressure saddle, a stiff Carman-Kozeny phase-change drag -- where an iterative
      inner solve has no saddle-point preconditioner and stalls.

    All three are differentiable (implicit differentiation via ``lax.custom_root``).

    **Inexact steps.** With an iterative linear step (the default Jacobi-BiCGStab, or ``cg``/``bicgstab``/
    ``gmres``/``fgmres``/``minres``/``cocg`` in ``linear=``), on the assembled and the matrix-free path alike,
    each step is solved to the Eisenstat-Walker forcing term (choice 2), not to ``inner_tol`` or the slot's
    ``tol``. Newton still stops on its own residual, ``||r|| <= atol + rtol * ||r0||``, so the root is that
    accurate and no more: ask for ``rtol``/``atol`` below the default to compare a solve tighter than 1e-8.
    ``inner_tol`` applies where steps are exact -- a residual linear in the unknown, a direct linear step.

    ``damping < 1`` relaxes each update; ``line_search=True`` adds residual-norm Armijo backtracking (up
    to ``ls_max`` halvings, constant ``ls_c``) so a stiff problem converges without hand-tuning.

    ``reuse=True`` is **lagged-Jacobian Newton**: step against the last ASSEMBLED tangent until its
    contraction drops below 1/2, then refresh -- fewer assemblies (and, with ``direct=True``,
    factorizations) for more, cheaper steps. A step on a stale tangent that does not reduce the residual is
    rejected, so it cannot diverge where the fresh Newton would not. It pays wherever assembling the tangent
    costs more than a solve -- a long element integrand (a stabilised flow), or a backend that keeps its
    factorization (``lu(backend="cudss" | "pardiso")``; ``backend="device"`` refactorizes anyway). Refused
    with ``direct=False``, which never assembles a tangent. ``fem.stats["nonlinear"]["factorizations"]``
    reports the count. See :func:`jno.utils.solver.newton_krylov.newton_direct` for the rule and its source.

    **A transient march's own default Newton is** ``newton(reuse=True)``, and an eager march carries the
    tangent from step to step as well: the tangent of a march changes little between steps, so it is
    assembled a handful of times per march rather than at every Newton iteration (measured on a stabilised
    3-D flow: once for 8 steps, 0.80 -> 0.30 s per step). An explicit ``nonlinear=newton()`` keeps a fresh
    tangent per iteration.

    ``stall=N`` ends the solve once ``N`` steps in a row have not brought the residual norm 1% below the best
    it had reached, and raises saying it stalled (with the residual, the step it stopped at, and what to try),
    instead of spending the rest of ``max_steps`` at the same residual. A globalised Newton (``damping``,
    ``line_search``) that meets a minimum of ``||r||`` that is no root, or a tangent that does not match the
    residual, can sit there for every remaining step, each a full assembly and factorization; a caller with a
    fallback (another damping, a continuation) gets to it at once. ``None`` (the default) runs to ``max_steps``
    as before. A converging solve is unchanged: every step that lowers the residual 1% resets the count.

    ``ptc=dtau0`` (a number > 0) is **pseudo-transient continuation**, for a steady problem whose Newton diverges
    from where it starts (a buoyant flow from rest, a stiff source): each step solves
    ``(V / dtau_k + J) delta = -r`` with ``V = |diag J|``, starting at ``dtau_0 = dtau0``. An accepted step grows
    ``dtau`` by the factor the residual fell (switched evolution relaxation; Kelley & Keyes, SIAM J. Numer. Anal.
    35(2), 1998, Sec. 2; Mulder & van Leer, J. Comput. Phys. 59, 1985), at least 2x and at most 4x per step; a step that does not
    lower the residual is REJECTED (the iterate stays) and ``dtau`` shrinks 4x -- except the first step, which
    is always taken: it satisfies the linear constraints (continuity), which a small ``dtau`` cannot relax. The safeguard is there because
    uncapped growth reached full Newton too early on a buoyant flow, at a residual where full Newton still
    diverged. Far from the root the pseudo-time term damps and stabilises the step per row; as the residual
    falls ``dtau`` grows and the step becomes Newton's (a rejected step counts as one of ``max_steps`` and of
    ``stall``). The
    residual is unchanged, so the root and its implicit gradient are too. ``V = |diag J|`` makes the term
    unit-free (rows in different units each get their own scale) and leaves rows with a zero diagonal alone --
    a Taylor-Hood pressure, a multiplier: constraints get no time term. ``dtau0 = 1`` doubles the first step's
    diagonal; smaller is more cautious. It composes with ``damping`` and ``line_search``. It needs an assembled
    tangent (``direct=True`` or the default; refused with ``direct=False``) and a fresh one each step (refused
    with ``reuse=True``)."""
    return _root_driver(
        "newton",
        damping=damping,
        rtol=rtol,
        atol=atol,
        max_steps=max_steps,
        inner_tol=inner_tol,
        inner_maxit=inner_maxit,
        line_search=line_search,
        ls_max=ls_max,
        ls_c=ls_c,
        direct=direct,
        reuse=reuse,
        stall=stall,
        ptc=ptc,
    )


def picard(
    *,
    damping: float = 1.0,
    rtol: float = 1e-8,
    atol: float = 1e-8,
    max_steps: int = 200,
    inner_tol: float = 1e-10,
    inner_maxit: int = 2000,
    line_search: bool = False,
    ls_max: int = 25,
    ls_c: float = 1e-4,
    anderson: int = 0,
) -> NonlinearSolver:
    """Damped Picard (lagged-coefficient / fixed-point) iteration — pair with :func:`jno.lag`.

    Freeze the troublesome solution-dependent coefficients in the weak form with
    ``jno.lag(...)``; the linearization of the residual is then the *Picard* operator (the
    lagged system re-solved at each iterate), and this driver iterates it with optional damping.
    The classic trade: more outer iterations than Newton's quadratic convergence, but each
    linearized system keeps the structure (symmetry, definiteness) that block preconditioners
    and multigrid need — e.g. a non-Newtonian Stokes flow whose full-Newton velocity block is
    strongly nonsymmetric while its Picard block is a plain symmetric Stokes operator.

    Without any ``jno.lag`` marker in the residual this is exactly damped Newton. The default
    ``max_steps`` is higher than Newton's — linear (not quadratic) convergence. ``line_search=True``
    adds residual-norm Armijo backtracking (up to ``ls_max`` halvings, sufficient-decrease constant
    ``ls_c``): essential when the lagged operator's step overshoots from a stiff initial state (a
    rigid-plastic cold start whose effective viscosity spans orders of magnitude), where fixed
    damping alone either diverges or crawls. See the ``jno.lag`` docstring for the inverse-problem
    (Picard-adjoint) caveat.

    ``anderson=m`` (``m >= 1``; 0 = off) applies **Anderson acceleration** over the last ``m`` iterates
    (Walker & Ni, SIAM J. Numer. Anal. 49(4), 2011): each step extrapolates from the history of Picard
    updates, which often turns linear convergence into much faster convergence for the same one linear
    solve per step. Safeguarded: an extrapolated point that does not decrease the residual retreats toward
    the plain Picard iterate, so it is never worse than ``anderson=0``. Costs ``2 m`` vectors of memory and
    one thin QR of an ``n x m`` matrix per step; ``m`` of 3-10 is usual. Gradients are unchanged (implicit
    differentiation at the root).
    """
    return _root_driver(
        "picard",
        anderson=anderson,
        damping=damping,
        rtol=rtol,
        atol=atol,
        max_steps=max_steps,
        inner_tol=inner_tol,
        inner_maxit=inner_maxit,
        line_search=line_search,
        ls_max=ls_max,
        ls_c=ls_c,
    )


def continuation(keep: str = "last", **params: Any) -> ContinuationSpec:
    """**Parameter continuation** for ``fem.solve(continuation=...)``: march runtime parameters across
    a value sequence, warm-starting each solve from the previous one::

        cap = jno.np.parameter((1,), name="cap")
        fem = jno.fem([... cap ...])                      # built ONCE
        u = fem.solve(continuation=jno.solve.continuation(cap=np.geomspace(G / 2000, G, 8)))

    One driver, three names for one mechanism: a **frequency or material sweep** in EM, **load
    stepping** in mechanics, **homotopy** in numerics -- reaching a parameter value the cold solve
    cannot. Sequences given together are marched **zipped**, not as a grid, so two coefficients can
    ramp in step.

    ``keep="last"`` returns the final solution (homotopy); ``keep="all"`` returns the whole family,
    ``(n_values, n_dofs)`` -- a sweep.

    **Why this instead of a Python loop that rebuilds the form.** The form is traced and compiled once
    and the parameter arrives as a runtime argument, so an 8-step ramp is 8 solves, not 8 rebuilds
    and 8 XLA compilations. That is the difference between a continuation being a tool and being the
    dominant cost of a run.

    Fixed (unswept) parameter values are passed as ordinary keywords to ``fem.solve`` alongside this
    spec; naming one in both places raises rather than silently picking a winner.

    Scope, refused by name elsewhere: **steady** problems (linear or nonlinear), real or
    fused-complex. A transient sweep is a plain loop over ``fem.solve()`` -- there is no warm start to
    carry between independent trajectories, so this driver would add nothing.
    """
    return ContinuationSpec(params=dict(params), keep=keep)


def staggered(
    fields,
    *,
    rtol: float = 1e-8,
    atol: float = 1e-8,
    max_sweeps: int = 200,
    inner_steps: int = 20,
    inner_tol: float = 1e-10,
    inner_maxit: int = 2000,
    line_search="backtrack",
    damping: float = 1.0,
    ls_max: int = 25,
    ls_c: float = 1e-4,
    direct: bool = False,
    over_relax: float = 1.0,
    anderson: int = 0,
) -> NonlinearSolver:
    """**Alternate minimization** — solve a coupled system one field at a time, sweeping until the full
    residual converges. ``fields`` is the trial symbols in the order to sweep them::

        fem.solve(nonlinear=jno.solve.staggered([u, dm]))

    Reach for it when the coupled energy is **non-convex in the fields jointly but convex in each
    separately** — the case where a monolithic Newton has no descent guarantee and diverges outright.
    Variational phase-field fracture is the canonical one: the ``(1-d)^2 |grad u|^2`` coupling is quartic
    in the pair, while ``u`` alone solves a linear elasticity problem and ``d`` alone a linear elliptic
    one. Alternate minimization turns that into a sequence of convex solves, each decreasing the energy.
    Fixed-stress Biot poroelasticity and thermo-mechanical staggering have the same shape.

    Algorithm: Bourdin, Francfort & Marigo, *Numerical experiments in revisited brittle fracture*,
    J. Mech. Phys. Solids **48** (2000), §3 — as the staggered operator split with a history field,
    Miehe, Welschinger & Hofacker, IJNME **83** (2010).

    **The trade is the convergence rate, and it is not small.** Alternate minimization converges
    *linearly* where Newton is quadratic, so it can need hundreds of sweeps near a propagating crack —
    hence ``max_sweeps=200``. It buys robustness, not speed; on a problem where Newton converges,
    Newton is the better choice (Farrell & Maurini, CMAME **312**, 2017, compare the two directly).

    Sweeping is Gauss-Seidel: each sub-solve sees the updates made earlier in the same sweep, so the
    ORDER of ``fields`` matters. Every block must be listed — an omitted field's equations would never be
    solved, which is rejected rather than silently skipped.

    Differentiable in the ordinary way: at convergence the full residual is zero, so the sweep is just a
    way of *finding* that root, and ``lax.custom_root`` supplies the gradient from the full Jacobian.

    **``direct=True`` factorizes each field's assembled diagonal block** instead of solving it
    matrix-free, and pairs with a ``linear=`` slot::

        fem.solve(nonlinear=jno.solve.staggered([u, dm], direct=True), linear=jno.solve.lu(backend="pardiso"))

    Reach for it when a *sub-block* is ill-conditioned — near-incompressible elasticity (ν → 0.5) is the
    common one. The matrix-free default cannot help there: a ``precond=`` spec materializes against an
    assembled operator, and a sub-solve is a restriction *closure* with none, so the block is solved by
    **unpreconditioned** BiCGStab. The trade is that the full tangent is assembled to use one block of
    it; a sparsity-caching backend (``pardiso``/``cudss``) then pays only the numeric re-factorization
    per sweep. On a well-conditioned problem the matrix-free default is cheaper — this is not a
    free upgrade, and it is not the default.

    Scope: composes through ``fem.solve(nonlinear=...)`` on a multifield problem, which is where the
    block layout comes from; it has no meaning on a single field and says so. On a system reduced by
    periodic ties, a slip elimination or hanging nodes the driver is handed the reduced iterate and sweeps
    each field's REDUCED DOFs (the layout is read off the iterate's size).

    **Groups.** An entry of ``fields`` may be a LIST of trial symbols, which are then solved *together*
    inside one sweep rather than alternated against each other::

        fem.solve(nonlinear=jno.solve.staggered([[v, p], [T]], direct=True))

    That is not a convenience. A velocity/pressure pair **cannot** be swept apart: the pressure block is
    the constraint block (no diagonal — the one :func:`jno.precond.saddle` finds structurally), so
    solving ``p`` with ``v`` frozen is not a well-posed sub-problem. Any flow staggered against a solid
    or a temperature therefore has to group its Stokes pair. A bare symbol among lists is its own group,
    so ``[[v, p], T]`` is legal and ``[u, dm]`` keeps meaning exactly what it did — one field per sweep.

    A group holding a constraint field is **indefinite**, so it wants ``direct=True``: the matrix-free
    default puts *unpreconditioned* BiCGStab on a saddle block, for the reason given above — a sub-solve
    is a restriction closure and a ``precond=`` spec has no operator to materialize against. This is
    documented rather than enforced; ``fem.solve``'s own saddle warning already fires on that shape.

    ``anderson=m`` (``m >= 1``; 0 = off) applies **Anderson acceleration** to the sweep, which is the
    fixed-point map (Walker & Ni, SIAM J. Numer. Anal. 49(4), 2011) -- the standard remedy for the slow,
    linear convergence of alternate minimization. Safeguarded: an extrapolated point that does not
    decrease the full residual retreats toward the plain sweep's answer. It composes with ``over_relax``
    (the over-relaxed sweep is then the map being accelerated). Memory ``2 m`` vectors.
    """
    resolved: dict = {"blocks": None, "names": None, "constrained": None}

    def _prepare(fem):
        blocks = getattr(fem, "blocks", None)
        if blocks is None or len(blocks) < 2:
            raise ValueError(
                "jno.solve.staggered: this problem has a single field block, so there is nothing to "
                "alternate between. Use jno.solve.newton() (or picard) instead."
            )
        # A group is a list of symbols swept together; a bare symbol is a group of one. `[u, dm]` is
        # therefore unchanged, and `[[v, p], [T]]` groups the Stokes pair.
        groups = [list(g) if isinstance(g, (list, tuple)) else [g] for g in fields]
        for gi, g in enumerate(groups):
            if not g:
                raise ValueError(
                    f"jno.solve.staggered: group {gi} is empty. A group is the set of fields solved "
                    "together in one sweep; an empty one has nothing to solve."
                )
        gidx = [[fem.block_index(f) for f in g] for g in groups]
        flat = [i for g in gidx for i in g]
        if len(set(flat)) != len(flat):
            raise ValueError(
                f"jno.solve.staggered: a field is listed twice (resolved block indices {gidx}). "
                "Each block must belong to exactly one group."
            )
        if set(flat) != set(range(len(blocks))):
            missing = sorted(set(range(len(blocks))) - set(flat))
            raise ValueError(
                f"jno.solve.staggered: every field block must be swept, but blocks {missing} were not "
                f"listed (got {gidx} of {len(blocks)}). An unlisted field's equations would never be "
                "solved — list all of them, in the order you want them swept."
            )
        # One index array per GROUP. `staggered_newton` consumes these as plain index arrays (`u[b]`,
        # `u.at[b].set`, `setdiff1d`) and its direct path zeroes the COMPLEMENT rather than slicing a
        # submatrix out, so a group spanning non-adjacent DOF ranges needs nothing special there.
        resolved["blocks"] = [
            _np.concatenate([_np.arange(int(blocks[i].start), int(blocks[i].stop), dtype=_np.int32) for i in g])
            for g in gidx
        ]
        resolved["names"] = gidx
        resolved["fem"] = fem
        resolved["n_full"] = int(blocks[-1].stop)
        # Essential-condition dofs, so over-relaxation can leave them alone (see staggered_newton).
        _dd = getattr(getattr(fem, "_op", None), "dirichlet_dofs", None)
        resolved["constrained"] = None if _dd is None else _np.asarray(_dd, dtype=_np.int64)

    def _layout_for(n):
        """``(group index arrays, constrained dofs)`` for an iterate of length ``n``.

        On a system a periodic tie, slip ``n·u = 0`` or hanging-node constraint reduced to ``P^T A P``
        the driver is handed the REDUCED iterate, whose fields sit at the reduced offsets -- sweeping it
        with ``fem.blocks`` (the full layout) would solve "fields" that straddle the real ones, and clamp
        the last one's out-of-range indices. The layout is therefore read off the iterate's size (one
        source of truth: :func:`~jno.utils.solver.solver_api._field_layout`), and the essential-condition
        dofs are mapped into the reduced space with it."""
        if n == resolved["n_full"]:
            return resolved["blocks"], resolved["constrained"]
        from .utils.solver.fem_utils import reduced_dirichlet_pairs
        from .utils.solver.solver_api import _field_layout, _matching_reduction

        fem = resolved["fem"]
        slices, _red = _field_layout(fem, n)  # raises by name when no reduction explains n
        groups = [
            _np.concatenate([_np.arange(int(slices[i].start), int(slices[i].stop), dtype=_np.int32) for i in g])
            for g in resolved["names"]
        ]
        con = resolved["constrained"]
        if con is not None and len(con) and float(over_relax) != 1.0:  # only over-relaxation reads them
            pairs = reduced_dirichlet_pairs(_matching_reduction(fem, n), [(int(d), 0.0) for d in con], all_rows=True)
            con = _np.asarray(sorted(r for r, _g in pairs), dtype=_np.int64)
        return groups, con

    if line_search not in (True, False, "backtrack"):
        raise ValueError(
            f"jno.solve.staggered: line_search={line_search!r} is not a known choice. True (the default) "
            "is the EXACT line search — bisection for the minimizer of the energy along the Newton "
            'direction; "backtrack" is the older residual-norm Armijo; False takes the fixed `damping`.'
        )
    if not (0.0 < float(over_relax) < 2.0):
        raise ValueError(
            f"jno.solve.staggered: over_relax must lie in (0, 2), got {over_relax}. Kahan's condition — "
            "outside that range the over-relaxed Gauss-Seidel iteration is not guaranteed to converge "
            "(Farrell & Maurini, IJNME 109 (2017), section 2.1). over_relax=1 is plain alternate "
            "minimization."
        )

    def _fn(residual_fn, u0, *, linear_solve=None, jacobian=None, project=None, constrained=None):
        if resolved["blocks"] is None:
            raise ValueError(
                "jno.solve.staggered needs the problem's block layout, which only `fem.solve(...)` can "
                "supply — it resolves the trial symbols you passed to their DOF blocks. Used as a bare "
                "callable there is nothing to alternate over."
            )
        from .utils.solver.newton_krylov import staggered_newton

        groups, layout_constrained = _layout_for(int(_np.size(u0)))
        if direct and jacobian is None:
            raise ValueError(
                "jno.solve.staggered(direct=True) factorizes each field's ASSEMBLED diagonal block, and "
                "nothing supplied the tangent. It composes where the assembler provides one — a native "
                "nonlinear FEM problem, steady or on a `tau=` load-path march — reached via "
                "fem.solve(nonlinear=jno.solve.staggered([...], direct=True)). On a matrix-free-only "
                "problem drop direct= (the sub-solves are then unpreconditioned Krylov)."
            )
        return staggered_newton(
            residual_fn,
            u0,
            groups,
            rtol=rtol,
            atol=atol,
            max_sweeps=max_sweeps,
            inner_steps=inner_steps,
            inner_tol=inner_tol,
            inner_maxit=inner_maxit,
            linear_solve=linear_solve,
            jacobian=jacobian if direct else None,
            over_relax=float(over_relax),
            project=project,
            constrained=constrained if constrained is not None else layout_constrained,
            damping=damping,
            line_search=line_search,
            ls_max=ls_max,
            ls_c=ls_c,
            anderson=anderson,
        )

    def _label(f):
        """A field's value identity for the repr, which compiled-solve caches key on: its name AND its
        ``field_key``, since two fields may share a name. A ``domain.unknown()`` field is labelled by the
        trial symbol it stands for (its own ``name`` is a method, the same for every field). A field
        with no key falls back to its repr."""
        if isinstance(f, (list, tuple)):
            return tuple(_label(g) for g in f)
        f = getattr(getattr(f, "model", None), "__dict__", {}).get("_unknown_symbol", f)
        f = getattr(f, "_expr", f)  # a typed view labels as the field it views
        name, key = getattr(f, "name", None), getattr(f, "field_key", None)
        if isinstance(name, str) and key is not None:
            return f"{name}#{key}"
        return name if isinstance(name, str) and name else repr(f)

    config = dict(
        fields=tuple(_label(f) for f in fields), rtol=rtol, atol=atol, max_sweeps=max_sweeps,
        inner_steps=inner_steps, inner_tol=inner_tol, inner_maxit=inner_maxit, line_search=line_search,
        damping=damping, ls_max=ls_max, ls_c=ls_c, direct=direct, over_relax=over_relax,
    )  # fmt: skip
    if anderson:
        config["anderson"] = anderson
    spec = NonlinearSolver(
        _fn,
        name="staggered",
        direct=direct,
        traits={"vmap": "native", "jit": True, "rtol": rtol, "atol": atol},
        config=config,
    )
    # Over-relaxation steps PAST the sub-solve's answer, so a box-constrained field needs the projector
    # the `bounds` wrapper owns; ask for it only when it is actually needed.
    spec.wants_project = float(over_relax) != 1.0
    spec.prepare = _prepare  # eager block resolution at compose time (mirrors a precond spec's .prepare)
    return spec


class _Contour:
    """Spec for the contour-integral eigensolver; see :func:`contour`."""

    __slots__ = ("centre", "radius", "points", "probes", "rank", "tol", "maxiter", "seed")

    def __init__(self, centre, radius, points, probes, rank, tol, maxiter, seed):
        self.centre, self.radius, self.points = complex(centre), float(radius), int(points)
        self.probes, self.rank = probes, rank
        self.tol, self.maxiter, self.seed = float(tol), int(maxiter), int(seed)

    def __repr__(self):
        return f"jno.solve.contour(centre={self.centre}, radius={self.radius}, points={self.points}, rank={self.rank})"


def contour(
    *,
    centre,
    radius,
    points: int = 48,
    probes: int | None = None,
    rank: int | None = None,
    tol: float = 1e-11,
    maxiter: int = 1500,
    seed: int = 0,
) -> _Contour:
    """Ask for every eigenvalue **inside a circle in the complex plane** — Beyn's contour-integral
    method — instead of "the k smallest".

    ``fem.eigs(mass=[...], contour=jno.solve.contour(centre=10.0, radius=8.0))``

    That is the question a band structure or a resonance search actually asks, and answering it this
    way buys three things the Krylov paths cannot give:

    * **Differentiable, eigenVECTORS included.** The method is ``points`` shifted linear solves, an
      SVD and one small dense eigenproblem — all pure JAX — so ``jax.grad`` flows through the modes,
      not just the eigenvalues. A mode-shape objective (radiative Q, mode volume, field overlap)
      differentiates here; on the Arnoldi path it returns NaN by construction.
    * **Non-Hermitian and even NONLINEAR pencils are native.** ``centre``/``radius`` name a region;
      whatever is inside comes back. A frequency-dependent material needs no auxiliary field and no
      polynomial linearisation — measured on a Lorentz slab, the dispersive problem solved directly
      at half the system size and 3e-14 relative accuracy.
    * **The shifted solves are independent**, so they ``vmap``; the work is ``points x probes``
      matrix-free solves rather than one long serial iteration.

    ``points`` sets the accuracy (trapezoid on a circle is spectrally accurate, so digits come
    quickly). ``probes`` is the size of the random probing block and must EXCEED the number of
    eigenvalues inside — saturation is detected and raises rather than returning a wrong answer.
    ``rank`` defaults to reading the singular-value gap, which is correct but data-dependent; pass it
    explicitly when differentiating, and prefer **one more than the number of eigenvalues inside**
    (measured: one spare is exact and differentiable, two spare still gives the right values but
    breaks the gradient by differentiating the SVD through numerically-zero singular values).
    """
    if radius <= 0:
        raise ValueError(f"jno.solve.contour: radius must be positive, got {radius}.")
    if points < 8:
        raise ValueError(f"jno.solve.contour: points={points} is too few for the quadrature (>= 8).")
    if probes is not None and rank is not None and probes <= rank:
        raise ValueError(
            f"jno.solve.contour: probes={probes} must exceed rank={rank} — the probing block has to "
            f"be wider than the invariant subspace it is sampling, or saturation cannot be detected."
        )
    return _Contour(centre, radius, points, probes, rank, tol, maxiter, seed)


def eigs(
    *,
    k: int = 6,
    which: str = "smallest",
    sigma=None,
    linear=None,
    precond=None,
    tol=None,
    maxiter=None,
    X0=None,
    deflate=None,
):
    """Generalized **symmetric eigensolver** ``K x = λ M x`` (K symmetric, M SPD). Returns a callable
    ``(K, M=None) -> (λ, X)``: the ``k`` eigenvalues at the requested end (``which='smallest'`` /
    ``'largest'``) and their **M-orthonormal** eigenvectors (``Xᵀ M X = I``). ``M=None`` is the standard
    problem ``K x = λ x``.

    Use it for modal analysis (vibration), buckling, EM cavity/waveguide resonances and photonic band
    structure — everything that is ``Kx=λMx`` rather than ``Ax=b``. Build ``K``/``M`` as source-less
    ``jno.fem`` bilinear forms (or via :meth:`FEM.eigs`).

    **Three paths, selected by the arguments.** With no iterative argument the pencil is reduced
    **densely** (Cholesky ``M=LLᵀ`` → ``jnp.linalg.eigh`` on ``L⁻¹KL⁻ᵀ``) — exact, and the right answer
    when you want the whole low spectrum of a small problem, but ``O(N²)`` memory because it
    materializes the operator. Passing ``precond=`` switches to **preconditioned LOBPCG**
    (:func:`jno.utils.solver.eigen.lobpcg_geneigh`, Knyazev 2001), which only ever applies ``K``/``M`` as
    matvecs and so runs at a scale the dense reduction cannot. Passing ``sigma=`` targets the ``k``
    eigenvalues **nearest the shift** — interior modes (cavity resonances, band structure away from the
    band edge), which no extremal-end iteration can reach — via the spectral transformation
    ``θ = 1/(λ−σ)`` (:func:`jno.utils.solver.eigen.shift_invert_geneigh`, Ericsson & Ruhe 1980 §2); the
    inner solves against ``K − σM`` default to a once-factorized host sparse LU, and ``linear=`` picks a
    different inner solver (e.g. ``jno.solve.amg()`` when a factorization is too big)::

        lam, X = K.eigs(mass=mass, k=6)                              # dense
        lam, X = K.eigs(mass=mass, k=6, precond=jno.precond.amg())   # LOBPCG, matrix-free
        lam, X = K.eigs(mass=mass, k=4, sigma=60.0)                  # the 4 modes nearest λ = 60

    ``sigma=`` replaces ``which=`` (the target is "nearest σ") and needs no ``precond=`` — the
    transformation is its own preconditioner. The Rayleigh-Ritz runs in the **M-inner product**, so the
    consistent (non-lumped) mass matrix of an ordinary FEM form is handled directly. ``tol``/``maxiter``
    tune the iterative paths (defaults ``1e-6`` / ``200``) and are rejected on the dense path, so a
    tolerance can never be silently ignored. If the budget is exhausted before ``tol`` the LOBPCG
    result is **NaN-poisoned** rather than silently under-converged. The shift-invert path **raises**
    ``ShiftInvertNotConverged`` (from :mod:`jno.utils.solver.eigen`, a ``RuntimeError``) instead -- for
    an exhausted budget, and for a shift on an eigenvalue whose inner factorization degenerates -- and
    NaN-poisons only under ``jit``/``vmap``, where nothing can be raised. jNO never fails silently.

    ``deflate=Y`` (an ``(n, m)`` array) keeps the LOBPCG iteration M-orthogonal to ``span Y`` and so returns
    the eigenpairs on its complement: with ``Y`` known eigenvectors -- a free body's rigid-body modes, the
    constant of a Neumann problem -- the next ``k`` pairs instead of the known ones again (Knyazev 2001,
    Sec. 4); with any other ``Y`` the constrained ones. It needs ``precond=`` (the LOBPCG path);
    :meth:`FEM.eigs` also takes it as formulas.

    **Differentiable** on both paths: ``∂λ/∂θ`` for **simple** eigenvalues (degenerate/crossing
    eigenvalues make the derivative ill-defined — use the trace of the cluster). The dense path
    differentiates through ``eigh``; LOBPCG freezes the converged eigenvector and differentiates the
    Rayleigh quotient, which is the same derivative exactly (``∂R/∂x = 0`` at an eigenvector) — but its
    **eigenvectors** carry no gradient, where the dense path's do.
    """
    if which not in ("smallest", "largest", "SM", "LM", "SA", "LA"):
        raise ValueError(f"jno.solve.eigs: which={which!r} — use 'smallest' or 'largest'.")
    if sigma is not None:
        if which not in ("smallest", "SM", "SA"):  # the default — anything else is a contradiction
            raise ValueError(
                "jno.solve.eigs: sigma= targets the k eigenvalues NEAREST the shift; which= does not "
                "apply. Drop which=, or drop sigma=."
            )
        if precond is not None:
            raise ValueError(
                "jno.solve.eigs: sigma= needs no precond= — the spectral transformation is its own "
                "preconditioner (the gaps near the shift become the largest in the transformed "
                "spectrum). Pass linear= to change the INNER solver against K - sigma*M instead."
            )
    elif linear is not None:
        raise ValueError(
            "jno.solve.eigs: linear= picks the inner solver of the shift-invert path and means "
            "nothing without sigma=. Pass sigma=, or drop linear=."
        )
    if X0 is not None:
        if sigma is not None:
            raise NotImplementedError(
                "jno.solve.eigs: X0= (warm start) is not wired into the shift-invert path yet — the "
                "spectral transformation converges from random in a handful of sweeps anyway. Drop "
                "X0=, or drop sigma= and warm-start the LOBPCG path."
            )
        if precond is None:
            raise ValueError(
                "jno.solve.eigs: X0= seeds the iterative (LOBPCG) block, but no precond= was given, "
                "so the dense reduction would run and silently ignore it. Pass precond= (e.g. "
                "jno.precond.jacobi()), or drop X0=."
            )
    if deflate is not None:
        if sigma is not None:
            raise NotImplementedError(
                "jno.solve.eigs: deflate= runs on the LOBPCG path; the shift-invert path does not take it. Drop "
                "sigma= (and pass precond=), or drop deflate=."
            )
        if precond is None:
            raise ValueError(
                "jno.solve.eigs: deflate= constrains the iterative (LOBPCG) block, but no precond= was given, so "
                "the dense reduction would run and silently ignore it. Pass precond= (e.g. jno.precond.jacobi())."
            )
        if isinstance(deflate, (list, dict)) or callable(deflate):
            raise TypeError(
                "jno.solve.eigs(deflate=...) takes an (n, m) array; a space written as formulas is evaluated at a "
                "problem's DOFs -- pass it to fem.eigs(deflate=...) instead."
            )
    if precond is None and sigma is None and (tol is not None or maxiter is not None):
        raise ValueError(
            "jno.solve.eigs: tol=/maxiter= configure the iterative paths, but neither precond= nor "
            "sigma= was given, so the dense reduction would run and silently ignore them. Pass "
            "precond= (e.g. jno.precond.jacobi() for unpreconditioned-strength LOBPCG) or sigma=, "
            "or drop tol=/maxiter=."
        )
    _tol = 1e-6 if tol is None else float(tol)
    _maxiter = 200 if maxiter is None else int(maxiter)

    def _fn(K, M=None):
        from .utils.solver.eigen import (
            _require_symmetric,
            _symmetry_verdict,
            dense_geneigh,
            lobpcg_geneigh,
            nonsymmetric_geneigh,
            shift_invert_geneigh,
        )

        # The symmetric paths below Hermitianize by construction, so a non-self-adjoint operator
        # would be silently answered with the spectrum of its symmetric part. Probe the bilinear
        # form and ROUTE on the answer: Arnoldi (complex spectrum) rather than a refusal. A traced
        # or unsized operator cannot be probed and keeps the historical symmetric assumption.
        if "nonsymmetric" in (_symmetry_verdict(K), _symmetry_verdict(M)):
            if deflate is not None:
                raise NotImplementedError("jno.solve.eigs: deflate= is not supported on the non-symmetric (Arnoldi) path.")
            if precond is not None:
                raise ValueError(
                    "jno.solve.eigs: precond= is not used by the non-symmetric (Arnoldi) path -- its "
                    "shift-invert is ARPACK's own sparse LU. Drop precond=, and pass sigma= to target "
                    "an interior region."
                )
            return nonsymmetric_geneigh(
                K,
                M,
                k,
                sigma,
                which,
                inner_solve=linear,
                tol=0.0 if tol is None else float(tol),
                maxiter=maxiter,
            )
        _require_symmetric(K, "K")
        _require_symmetric(M, "M")
        if sigma is not None:
            return shift_invert_geneigh(K, M, k, sigma, inner_solve=linear, tol=_tol, maxiter=_maxiter)
        if precond is None:
            return dense_geneigh(K, M, k, which)

        from .utils.solver.solver_api import LinearOperator, PrecondContext, materialize_precond

        op = K if isinstance(K, LinearOperator) else LinearOperator(K)
        apply = materialize_precond(precond, PrecondContext(op))
        lam, X, res = lobpcg_geneigh(K, M, k, which, precond=apply, tol=_tol, maxiter=_maxiter, X0=X0, Y=deflate)
        bad = res > _tol  # budget exhausted -> poison, never a quietly under-converged spectrum
        return jnp.where(bad, jnp.nan, lam), jnp.where(bad, jnp.nan, X)

    return _fn


def logdet(A, *, samples: int = 32, order: int = 25, key=None):
    """Differentiable, matrix-free ``log det A`` (symmetric positive-definite) — stochastic Lanczos
    quadrature via the optional ``matfree`` package. Scales where a direct factorisation cannot; the
    key use is **Bayesian log-evidence / marginal likelihood** of a FEM precision operator. Returns an
    unbiased estimate (variance ↓ with ``samples``, bias ↓ with ``order``). See
    :func:`jno.utils.solver.matfun.logdet`."""
    from .utils.solver.matfun import logdet as _logdet

    return _logdet(A, samples=samples, order=order, key=key)


def trace(A, *, fun=None, samples: int = 32, order: int = 25, key=None, deflate=None):
    """Differentiable, matrix-free ``tr A`` (Hutchinson) or ``tr f(A)`` (``fun=``, Lanczos quadrature) —
    e.g. ``fun=lambda z: 1/z`` for ``tr(A⁻¹)`` (uncertainty / effective degrees of freedom). Optional
    ``matfree``. ``deflate=Z`` (an ``(n, m)`` array) takes ``tr(QᵀAQ)`` on ``span Z`` exactly and samples
    only the rest -- with ``Z`` the dominant directions the variance drops (plain trace only). See
    :func:`jno.utils.solver.matfun.trace`."""
    from .utils.solver.matfun import trace as _trace

    return _trace(A, fun=fun, samples=samples, order=order, key=key, deflate=deflate)


def applyfun(A, v, *, fun, order: int = 30, symmetric: bool = True):
    """Matrix-free ``f(A)·v`` — e.g. one exact exponential-integrator step ``exp(-dt·A)·v`` with
    ``fun=lambda z: jnp.exp(-dt*z)``. ``order`` **bounds** the Krylov dimension rather than fixing it:
    the iteration stops at the order that has actually converged, so raising it can only help (unlike
    the stochastic estimators above, where ``order`` is a real request). ``symmetric=True`` (default, Lanczos) assumes ``A = Aᵀ``;
    ``symmetric=False`` (Arnoldi + an eigendecomposition of the Hessenberg with an analytic Daleckii–Krein
    derivative) handles a **non-symmetric** ``A`` (advection–diffusion). Both are **differentiable and
    GPU-capable** — the non-symmetric path for any **holomorphic** ``fun`` on a **diagonalizable** ``A``.
    Optional ``matfree``. See :func:`jno.utils.solver.matfun.applyfun`."""
    from .utils.solver.matfun import applyfun as _applyfun

    return _applyfun(A, v, fun=fun, order=order, symmetric=symmetric)


def diagonal(A, *, fun=None, samples: int = 32, order: int = 25, key=None):
    """Differentiable, matrix-free estimate of the **diagonal** of ``A`` (Hutchinson) or ``f(A)`` (``fun=``,
    ``A`` symmetric) — the per-DOF **field** counterpart of :func:`trace`. The key use is
    ``fun=lambda z: 1/z`` → ``diag(A⁻¹)``, the **pointwise posterior variance / uncertainty map** of a FEM
    precision, plottable on the mesh. Stochastic (variance ↓ ``samples``, bias ↓ ``order``); optional
    ``matfree``. See :func:`jno.utils.solver.matfun.diagonal`."""
    from .utils.solver.matfun import diagonal as _diagonal

    return _diagonal(A, fun=fun, samples=samples, order=order, key=key)


def svd(A, *, k: int = 6, depth: int | None = None, v0=None):
    """Differentiable, matrix-free **partial SVD** — the ``k`` largest singular triplets of a possibly
    **rectangular** operator (Golub–Kahan bidiagonalization, 1965). The non-symmetric counterpart to
    :func:`eigs`: use it for **POD / reduced-order bases** from a snapshot matrix, and for the
    **ill-posedness** of an inverse problem — the singular spectrum of the parameter-to-observable map
    says which modes are recoverable at all. ``A`` is touched only through its matvec, so it may be the
    JVP of a differentiable FEM solve rather than an assembled matrix. ``depth`` (default ``2k+10``)
    must exceed ``k`` — see :func:`jno.utils.solver.matfun.svd` for why, and for the clustered-spectrum
    caveat. Returns ``(U, s, Vt)``. Optional ``matfree``."""
    from .utils.solver.matfun import svd as _svd

    return _svd(A, k=k, depth=depth, v0=v0)


def lstsq(A, b, *, damp: float = 0.0, atol: float = 1e-6, btol: float = 1e-6, maxiter: int = 100_000, x0=None):
    """Differentiable, matrix-free **least-squares** ``min_x ‖A x − b‖²`` for a **rectangular** ``A`` (LSMR) —
    the gap left by the square ``Ax=b`` solvers. ``damp`` adds Tikhonov ``+ damp²‖x‖²`` (ill-posed /
    rank-deficient inverse problems); ``x0`` an initial guess. Real operators; optional ``matfree``.
    See :func:`jno.utils.solver.matfun.lstsq`."""
    from .utils.solver.matfun import lstsq as _lstsq

    return _lstsq(A, b, damp=damp, atol=atol, btol=btol, maxiter=maxiter, x0=x0)


def checkpoint(
    path: str,
    *,
    every: int = 500,
    keep: str = "last",
    resume: bool = True,
) -> CheckpointSpec:
    """**Checkpoint a march** to disk: ``fem.solve(checkpoint=...)``.

    A march holds every frame in memory and returns them only when ``solve()`` returns, so a run
    that dies -- OOM, a kill, a power cut -- yields **nothing**, however far it got. This writes
    frames to ``path`` as they are produced and records what the march needs to restart, so a dead
    run costs the last partial chunk instead of everything. Three marches write themselves down:

    - a **transient** (``u.t``) march, with a built-in scheme -- the default theta, or ``time=``
      ``theta`` / ``bdf2`` / ``sdirk`` / ``rosenbrock`` / ``exponential``;
    - a **load-path** march (``.i(k)`` with ``domain(tau=...)``), on its fixed grid or an explicit
      ``tau=<schedule>``;
    - a **moving mesh** (a geometry term) with ``adapt=jno.solve.remesh(...)``. Its restart is the
      tuple a topology rebuild already re-enters the march with,
      ``{"start", "old": (points, cells, state, layout), "budget", "carry"}``.

    The fixed-mesh marches (transient, load path) are compiled loops, and checkpointing runs them as a
    host loop of compiled chunks of ``every`` steps instead. The arithmetic is the same -- the transient
    trajectory is bit-identical on CPU and within 1 ulp on GPU, the load path agrees to round-off (2.8e-17) -- but a chain of
    scans is not one scan, so **a checkpointed march cannot be differentiated**: under ``jit`` / ``grad`` /
    ``jno.core`` it raises. Checkpoint the forward run (``fem.solve(<param>=value, checkpoint=...)``) and
    differentiate without it. (Unrelated to ``jax.checkpoint``, which is gradient rematerialisation.)

    Every other solve refuses ``checkpoint=`` rather than accept it and write nothing: a steady solve, an
    adaptive time step, a sharded or ``solve_fn=`` integrator, adaptive / arc-length / contact load
    stepping, and a fixed-mesh ``adapt=``.

    ``every`` -- steps between writes. A moving mesh also writes at every rebuild, which is where the
    field layout changes and therefore where a restart has to begin anyway.

    ``keep`` -- ``"last"`` (default) **drops written frames from memory**: a moving mesh's trajectory
    loads them from disk on demand, and a fixed-mesh march returns its frames as a ``numpy.memmap`` of
    ``<path>/frames.npy``. ``"all"`` keeps everything resident, and checkpoints purely for
    crash-resilience.

    ``resume`` -- when ``path`` holds an unfinished run, continue it instead of starting over. A finished
    run (``complete`` in its manifest) is never resumed; delete the directory to redo it. A fixed-mesh
    store records what identifies its march (grid, sizes, scheme, initial state, parameters, operators),
    and resuming a DIFFERENT march into it raises instead of splicing the two together.

    Example::

        traj = fem.solve(
            nonlinear=jno.solve.newton(direct=True),
            adapt=jno.solve.remesh(alpha=1.2, every=1),
            checkpoint=jno.solve.checkpoint("runs/ball", every=500),
        )
        u = fem_heat.solve(checkpoint=jno.solve.checkpoint("runs/heat", every=200)).fn()  # transient

    Returns:
        CheckpointSpec: pass as ``fem.solve(checkpoint=...)``.
    """
    from .utils.solver.march_checkpoint import CheckpointSpec

    return CheckpointSpec(path=str(path), every=int(every), keep=str(keep), resume=bool(resume))


def remesh(
    *,
    criterion: Any = None,
    anisotropic: bool = False,
    max_dofs: int | None = None,
    every: int = 5,
    alpha: float | None = None,
    metric_field: int = 0,
    hmin: float | None = None,
    hmax: float | None = None,
    theta: float = 0.5,
    refine_factor: float = 2.0,
    max_iters: int = 8,
    tol: float | None = None,
    eps: float | None = None,
) -> AdaptSpec:
    """**h-adaptivity** for ``fem.solve(adapt=...)``: change the mesh to follow the solution.

    **``criterion=``** refines on a **traced expression** instead of the recovery error estimator --
    which is how production AMR codes actually mark, on a physical quantity rather than an error
    estimate. It carries **no test function**; a criterion is a field, not an equation::

        ui = u.bind(x=xi, y=yi)

        remesh(criterion=jno.np.sqrt(ui.x**2 + ui.y**2))   # gradient / shock detector
        remesh(criterion=phi * (1.0 - phi))                # phase-field interface
        remesh(criterion=jno.np.abs(uy.x - ux.y))          # 2-D vorticity, on a vector field
        remesh(criterion=d._by_region({"weld": 1.0, "plate": 0.0}))   # refine one material

    The expression is assembled against this problem's own test function, normalised by the lumped
    mass to a nodal field, and integrated per cell; ``theta``, ``refine_factor`` and the remesh
    mechanism are unchanged, so it composes with everything else here. On a multifield problem
    ``metric_field`` selects which field's space it is assembled in. A term that already carries the
    test function is accepted too.

    Second derivatives in a criterion (a Löhner-style ``|D2u|/|Du|`` detector) need ``order >= 2``:
    a P1 Hessian is identically zero, so at order 1 such a criterion evaluates to nothing.

    **A criterion may instead be a per-CELL geometry quantity** -- ``d.cell_aspect()``,
    ``d.cell_volume()``, or anything built from them. It carries no trial or test function, which is
    how it is told apart, and it is evaluated rather than assembled. It must be one value per cell;
    reduce a multi-component one yourself (``jno.np.min(d.cell_angles(), axis=1)``).

    **A criterion may be a CONDITION rather than a ranking** -- ``jno.le(expr, bound)`` /
    ``jno.ge(...)``. Then its signed margin marks every cell that breaks it (not a ``theta`` fraction,
    and ``theta`` is refused), and the march stops when none does. This is what lets a mesh condition
    be its own trigger, with no cadence or threshold argument::

        remesh(criterion=lambda d: jno.le(d.cell_aspect(), 2.0))   # keep every element decent

    Measured on a deliberately stretched mesh: worst aspect 2.87 -> 1.57 in one round, 0 marked on the
    next. Set a bound the mesher can reach -- an unstructured 2-D mesh bottoms out near 1.2-1.5, and a
    tighter bound never settles. A bare comparison (``q > 2.0``) is refused: it says which cells are
    bad but not by how much, so marking would take a fraction of them and leave the rest.

    **Pass a callable** (``criterion=lambda d: ...``) for a geometry criterion. A geometry node
    captures the cell table when it is constructed, so a single node keeps answering for the mesh it
    was built on; once refinement changes the topology it is refused by name rather than read as a
    shape mistake.

    On a **steady** problem this is the refine loop — solve, estimate (Zienkiewicz–Zhu), mark
    (Dörfler ``theta``), refine by ``refine_factor``, repeat up to ``max_iters`` — growing the mesh
    toward convergence. On a **transient** problem it remeshes every ``every`` steps and carries the
    state across (basis-aware transfer), so the mesh tracks a moving feature. It holds a *constant*
    budget -- ``max_dofs``, else the initial DOF count -- on both paths: the isotropic one
    refines the marked cells by ``refine_factor`` relative to the rest and then scales the whole size
    field to the budget, so the wake coarsens instead of the mesh ratcheting up::

        fem.solve(adapt=jno.solve.remesh(anisotropic=True, max_dofs=6000, every=4))
        fem.solve(adapt=jno.solve.remesh(criterion=1.0 - phi * phi, every=4))      # follow an interface

    On a march a ``criterion=`` is evaluated on the live state, at the remesh time, at every remesh.
    A **condition** criterion is a trigger there: the mesh is rebuilt only when some cell breaks it, so
    ``remesh(criterion=lambda d: jno.le(d.cell_aspect(), 3.0), every=1)`` remeshes exactly when the mesh
    degrades, and never while the condition holds.

    ``anisotropic=True`` refines on a Hessian metric (stretched elements aligned to the curvature of the
    solution -- or of the ``criterion``, when one is given) instead of isotropic ZZ marking — far fewer
    DOFs for a layer or a front, and the right choice for an interface. ``hmin``/``hmax`` bound the edge
    sizes; ``metric_field`` picks which coupled field drives the metric.

    **``max_dofs`` counts DOFs** -- every unknown of the assembled system, ``fem.dofs``: a vector field
    counts each component, a Taylor-Hood P2/P1 pair about nine per vertex in 2-D, a complex field its
    real and imaginary halves. The mesher is steered by a vertex count and honours it only approximately,
    so every remesh is counted before it is applied and redone with a corrected target if it misses: the
    DOF count stays within **20 %** of ``max_dofs`` (a march holds it there; a steady round is capped at
    it), and a remesh that cannot be brought under ``1.2 * max_dofs`` -- an ``hmax`` too small to coarsen
    that far, say -- raises instead of proceeding over budget.

    ``alpha=`` is the **moving-mesh** form, and it is a different operation: instead of meshing the
    geometry afresh it re-triangulates the NODES the motion has carried and keeps the triangles whose
    circumradius is below ``alpha`` × the starting mean edge length — the alpha shape, the remeshing step
    of the Particle Finite Element Method (Idelsohn, Oñate & Del Pin, *IJNME* **61** (2004) 964–989;
    alpha shapes: Edelsbrunner & Mücke, *ACM TOG* **13** (1994) 43–72). Every node stays where it is, so a
    P1 state carries across by identity — and because only the *elements* are re-decided, the **topology**
    may change: two bodies whose gap closes below about ``2·alpha·h`` become one mesh::

        fem.solve(adapt=jno.solve.remesh(alpha=1.2, every=1))   # droplets in a void: they merge on contact

    Merging is therefore a **mesh-length contact model**, not film drainage. Requires a geometry term
    (nothing else moves the nodes), 2-D, and P1 fields.

    Steady-only: ``max_iters``, ``tol``, ``eps`` (a relative-change plateau detector, not a certified
    bound). Transient-only: ``every``, ``metric_field``. Moving-mesh-only: ``alpha``.

    Args:
        anisotropic: Hessian-metric refinement instead of isotropic ZZ + Dörfler marking.
        max_dofs: DOF budget (``fem.dofs``, not vertices), held within 20 %. Steady: stop once
            reached; no round grows past it. Transient: the constant size every remesh holds.
        every: Transient only — remesh every ``every`` time steps (with ``alpha``, reconnect that often).
        alpha: Moving meshes only — re-triangulate the moved NODES and keep the triangles smaller than
            ``alpha`` × the starting mean edge length. Bodies closer than ~``2·alpha·h`` merge.
        metric_field: Transient multifield only — index of the field driving the metric.
        hmin: Smallest allowed edge length (default: mean edge / 50).
        hmax: Largest allowed edge length (default: 2 × mean edge).
        theta: Dörfler bulk-marking fraction (0..1).
        refine_factor: Local edge-size reduction applied to marked cells each round.
        max_iters: Steady only — maximum refine-solve rounds.
        tol: Steady only — stop once the global error estimate falls below this.
        eps: Steady only — stop once the round's figure of merit stops moving by more than this
            (two consecutive rounds required).

    Returns:
        AdaptSpec: The adaptation spec to pass as ``fem.solve(adapt=...)``.

    See :func:`relocate` for the fixed-connectivity (r-adaptive) alternative: it keeps the topology, so
    there is no mesh schedule to freeze and no cross-mesh transfer, and its vertex map is differentiable
    in the monitor. The two compose — remesh first, then relocate on the result.
    """
    from .utils.solver.fem_adapt import AdaptSpec

    if alpha is not None and not (float(alpha) > 0.0):
        raise ValueError(
            f"remesh(alpha=...): alpha multiplies the mean edge length to set the size a triangle may "
            f"reach before it is discarded, so it must be > 0; got {alpha}."
        )
    return AdaptSpec(
        theta=theta,
        max_iters=max_iters,
        refine_factor=refine_factor,
        tol=tol,
        max_dofs=max_dofs,
        eps=eps,
        anisotropic=anisotropic,
        hmin=hmin,
        hmax=hmax,
        every=every,
        alpha=alpha,
        metric_field=metric_field,
        criterion=criterion,
    )


def refine(
    *,
    criterion: Any = None,
    theta: float = 0.5,
    max_iters: int = 8,
    max_dofs: int | None = None,
    tol: float | None = None,
    eps: float | None = None,
    metric_field: int = 0,
) -> AdaptSpec:
    """**h-adaptivity by local refinement** for ``fem.solve(adapt=...)``: split the marked cells.

    Beside :func:`remesh` rather than a flag on it, because it is a different algorithm. ``remesh``
    rebuilds the mesh at a finer size field, so it needs a geometry to rebuild from and returns a mesh
    that does not nest inside the old one. ``refine`` splits each marked cell into 4 (a quadrilateral)
    or 8 (a hexahedron): local, needs no mesher, works on a mesh loaded from a file, and every existing
    node survives with its value::

        d = jno.shape.rect(0, 0, 1, 1).quad().structured(n=8).domain()
        u = fem.solve(adapt=jno.solve.refine(theta=0.4, max_iters=4))

        d = jno.shape.box(0, 0, 0, 1, 1, 1).structured(n=4).quad().domain()   # hexes
        u = fem.solve(adapt=jno.solve.refine(criterion=jno.np.abs(ui.x)))     # composes with a criterion

    **For hexahedra this is the only h-adaptivity there is.** No general all-hex mesher exists -- gmsh's
    ``Recombine3DAll`` on a plain box returns tetrahedra and no hexahedra -- so ``remesh`` has nothing
    to remesh *to* and refuses by name.

    The price is that the mesh stops being conforming: a split cell's edge midpoint is not a vertex of
    its unrefined neighbour, so its value is not free. Such **hanging nodes** are constrained to the
    coarse facet they lie on, ``u = sum_i w_i u_parent_i`` -- the same relation a periodic tie and a
    mortar coupling impose, and carried by the same prolongation. Neighbours are kept within one
    refinement level (a 2:1 balance), so no constrained node ever has a constrained parent.

    ``theta`` (Dörfler marking), ``criterion``, ``max_iters``, ``max_dofs``, ``tol`` and ``eps`` mean
    exactly what they do on :func:`remesh`, except that a split has no size to steer, so ``max_dofs`` only
    stops the loop and the last split may overshoot it. There is no ``refine_factor``: a split halves the
    cell by construction. There is no ``anisotropic``: the split is isotropic, so there is no direction to
    stretch along -- that needs a simplex mesh and ``remesh(anisotropic=True)``.

    **Limitations, measured.** Quadrilateral and hexahedral meshes only; a simplex mesh refuses by name
    and should use :func:`remesh`, whose mmg path is local already. A hanging node landing on a tied or
    periodic interface is refused rather than composed. Steady problems only -- the transient driver
    transfers state across a remesh, and that path does not yet carry a constraint set. Geometry is
    exact for affine cells; a warped hexahedron's faces are non-planar, so refining it moves the volume
    by an O(h^2) amount (measured: 3.9e-04 for a 0.06 warp on a 0.25 cell).

    Returns:
        AdaptSpec: The adaptation spec to pass as ``fem.solve(adapt=...)``.
    """
    from .utils.solver.fem_adapt import AdaptSpec

    return AdaptSpec(
        split=True,
        criterion=criterion,
        theta=theta,
        max_iters=max_iters,
        max_dofs=max_dofs,
        tol=tol,
        eps=eps,
        metric_field=metric_field,
    )


def relocate(
    *,
    objective: Any = "equidistribution",
    method: str = "descent",
    max_iters: int = 8,
    lr: float = 3e-3,
    quality_floor: float = 0.1,
    relax: int = 60,
    relax_step: float = 0.1,
    every: int = 5,
    escalate: float | None = None,
    escalate_growth: float = 1.2,
) -> AdaptSpec:
    """**r-adaptivity** for ``fem.solve(adapt=...)``: move the mesh vertices, keep the connectivity.

        Moves the vertices tagged ``domain.variable(region)[i].trainable()`` so the mesh **equidistributes**
        the solution's features, at fixed connectivity and no new DOFs::

            xm, ym, _ = domain.variable("core", where=interior, split=True)
            xm.trainable(); ym.trainable()                  # BEFORE jno.fem(...)
            u = fem.solve(adapt=jno.solve.relocate())

        Requires at least one coordinate tagged ``.trainable()`` before ``jno.fem`` (else it raises).
        Tagging is **literal and per-axis**: ``xm.trainable()`` frees only the x column. That is the lever for
        boundary vertices — free an edge's *along-edge* axis and its nodes slide within the wall; leave the
        normal axis untagged and the domain shape is preserved exactly.

        **Two objectives, and the choice is the problem's, not a preference.** ``objective=`` picks *what*
        descent minimises:

        - ``"equidistribution"`` (default) equidistributes an **arclength monitor** — it targets *resolution*,
          and wins where a feature is under-resolved or moving.
        - ``"energy"`` descends the **Ritz functional** ``J(u_h) = 1/2 a(u_h, u_h) - l(u_h)`` of the form's own
          weak terms. Galerkin orthogonality makes ``J(u_h) - J(u) = 1/2 ||u - u_h||_E^2``, so lowering it lowers
          the **energy-norm error** directly. With no load it is the Dirichlet energy (up to the factor 2).
          Measured on ``-lap u = 1`` on an L-shape: the error fell to 0.76x at fixed DOFs, where the default
          raised it to 1.31x. (It used to descend ``a(u_h, u_h)`` whatever the load; with a source that is
          ``-2 J``, and it made the same error 6x WORSE -- #114.) It exists only for a **linear, symmetric,
          single-field steady** form and is refused by name otherwise (nonlinear, transient, complex,
          coupled/saddle, advective).

          **Integrate the load accurately.** ``J`` is the DISCRETE functional, with the load at the form's
          quadrature, and moving vertices changes that quadrature's error too. On a smooth bump source at the
          default degree the descent lowered ``J`` by inflating the quadrated load, and landed ABOVE the
          converged energy -- an "improvement" that was a quadrature artifact. ``jno.fem(..., quad_degree=4)``
          removed it (error 0.70x, measured; 8 gives the same). A load the quadrature integrates exactly
          (constant / polynomial of the right degree) is safe at any degree.
        - ``"huang"`` is Huang's equidistribution–alignment functional (see :class:`AdaptSpec`).

        **Or a weak-form expression**, when the mesh has a job the three functionals cannot state. They are
        mesh-*quality* measures: they see the solution only through a monitor, so they can ask for
        resolution but not for a physical condition. An expression is assembled exactly as ``criterion=``
        is and summed to a scalar, over a **volume or a boundary** region::

            xs, ys, ns = domain.variable("side", normals=True, split=True)
            ys.trainable()                                   # the wall may move along y only
            us = u.bind(x=xs, y=ys)
            fem.solve(adapt=jno.solve.relocate(objective=jno.np.inner(us, ns) ** 2))

        That is a **free surface**: the wall is moved until the flow through it vanishes. The facet normals
        are rebuilt from the moving vertices, so ``n`` is the current mesh's normal, not the initial one.
        The gradient runs through the solve, as it does for the strings — matched to central differences at
        7.5e-09 on a Stokes channel whose no-slip bottom couples the flow to the wall's position, where the
        through-flow falls 11.4x over 60 rounds (12.5x at 120: this is a descent, not a root-find).

    **h-adaptivity only when r-adaptivity is not enough.** ``escalate=tol`` adds a fallback: after each
        relocation the **P1 interpolation error** of the relocated mesh is measured, and if its p90 exceeds
        ``tol`` (relative to the field's range) the march stops moving nodes and adds some, via the
        anisotropic ``mmg`` path so the new elements are stretched along the feature::

            fem.solve(adapt=jno.solve.relocate(method="monge_ampere", every=20, escalate=0.5))

        Relocation gets first refusal because it costs ~0.4 ms against the 8-15 s a node-set change costs,
        and escalation then *measures* whether that was enough instead of assuming it. The DOF budget
        grows by ``escalate_growth`` each time, capped by ``max_dofs``; the loop is self-limiting, since
        more vertices lower the indicator and the gate stops tripping.

        The trigger is deliberately **not** a shape-quality floor. On an anisotropically adapted mesh an
        isotropic quality measure is anti-correlated with the mesh being good: measured on the 600 W melt
        ball at 26 / 74 / 163 nodes, the interpolation error's p90 falls 0.306 -> 0.172 -> 0.078 while the
        number of cells rejected by ``4 sqrt(3) A / sum l^2 < 0.2`` RISES 1 -> 5 -> 8. Triggering on the
        latter refines a mesh that is already right -- and at the final frame it flagged 5 cells of which
        **none** was genuinely bad (stretched *and* across the feature), while 1 truly bad cell went
        unflagged.

            Two things to know. The objective is a **scalar**, so it needs a scalar test function: on a
        velocity/pressure saddle the pressure test is picked automatically. And when the expression reaches
        its region only through a **bound view** (``u.bind(x=xr, y=yr)``, which absorbs its coordinates),
        the test function cannot be auto-bound — carry it yourself, ``objective=<expr> * v_r[0]``. That
        case raises with this instruction rather than a trace-level binding error.

        The region's facet quadrature tables are built only when the **form** carries a surface term, so a
        surface objective needs the boundary term to be in the ``jno.fem([...])`` list (a traction-free
        wall, ``0.0 * v_r[0]``, is enough).

        Neither dominates, measured on the two problem types the test suite pins:

        ==========================  =========================  =========================
        objective                   L-shape corner (fixed)     Allen–Cahn front (moving)
        ==========================  =========================  =========================
        ``"energy"``                **55 % error cut**         10.7x WORSE than uniform
        ``"equidistribution"``      12 % worse                 **0.51x uniform**
        ==========================  =========================  =========================

        So: a **fixed singularity** wants ``"energy"``; an **under-resolved or moving front** wants the
        default. The energy is also not scale-free — a vector field carries the energy of all its components,
        so ``lr`` is problem-scaled — where the monitor functionals are.

        **Two methods.** ``"descent"`` (default) walks the vertices down the equidistribution defect of an
        arclength monitor, evaluated *through the differentiable solve*, with a backtracking ``det J`` line
        search — on a stiff problem neither a stock optimiser nor an energy barrier can guarantee validity from
        outside the step control. ``"monge_ampere"`` instead solves ``m·det(I + H(φ)) = θ`` for a mesh potential
        and takes ``x = ξ + ∇φ`` (McRae, Cotter & Budd, *Optimal-transport-based mesh adaptivity on the plane
        and sphere using finite elements*, SIAM J. Sci. Comput. **40**(2) (2018) A1121–A1148, arXiv:1612.08077,
        §3.1); the displacement is a gradient, so the *whole* map cannot fold and no line search is needed.

        Measured on the Allen–Cahn front the suite uses (``h = 0.06``, ``eps = 0.03``, 377 nodes), error on a
        common fine grid so the comparison does not depend on where each mesh puts its nodes:

        ==================  ===========  ============  ==================
        method              rel-L2       vs uniform    min element quality
        ==================  ===========  ============  ==================
        uniform             1.096e-01    1.000         0.834
        ``"descent"``       3.951e-02    **0.361**     0.503
        ``"monge_ampere"``  8.879e-02    0.811         0.160
        ==================  ===========  ============  ==================

        So descent stays the default: Monge–Ampère converges in far fewer rounds (3–6 against 30) and reaches a
        comparable equidistribution defect, but it degrades element quality badly here and the answer with it.
        Lowering ``relax_step`` recovers part of the gap (0.811 → 0.633 at ``relax_step=0.02``).

        Works in **2D and 3D**, on a scalar or vector field of **any nodal-Lagrange order**, and across linear,
        nonlinear, transient, periodic and complex problems (all but complex-*transient*). It does not compose
        with a moving mesh (``coord.d(t) - v``) — that driver owns the march.

        Further limits, measured rather than argued:

        - **The monitor reads vertex values only**, whatever the element order, so at P2 and above it adapts to
          the P1 sub-sampling of the field rather than to everything the field resolves. Higher order still
          relocates correctly; it just does not get a sharper monitor for the extra DOFs.
        - **Monge–Ampère's non-folding is a property of the whole map.** Holding a subset of vertices truncates
          it, and the truncation is what can tangle: on a 21² square with a diagonal front, freezing the whole
          boundary reached ``min det J = -1.2e-03`` where the full map stayed positive throughout. Freeing
          tangential axes recovers nearly all of it. Either method checks ``det J`` each round and keeps the
          last valid mesh, so a bad tagging costs accuracy, not correctness.
        - Its relaxation is explicit in ``relax_step``: past the stability limit more iterations make things
          *worse* (spread 0.111 → 0.292 going from ``relax=40`` to ``300`` at ``relax_step=0.2``).
        - The monitor is arclength-based, which suits an **under-resolved** feature; on an already
          well-resolved mesh a curvature monitor wins. Not yet selectable.
        - Relocation beats :func:`remesh` when features are few and sharp; loses when they are spread through
          the domain (with four separated fronts the crossover moved below one element per feature width) or
          when the mesh already over-resolves them. The two **compose** — remesh, then relocate on the result.

        Args:
            method: ``"descent"`` or ``"monge_ampere"``.
            max_iters: Outer relocation rounds.
            lr: ``"descent"`` only — base step for the RMS-normalised descent.
            quality_floor: ``"descent"`` only — a step is halved until no element's ``|det J|`` falls below this
                fraction of the initial worst element.
            relax: ``"monge_ampere"`` only — relaxation iterations per round (McRae et al. eq. (3.7)). Each is
                one Poisson solve against a matrix factorized once for the whole run, so these are cheap.
            relax_step: ``"monge_ampere"`` only — the relaxation pseudo-step ``Δt``.

        Returns:
            AdaptSpec: The adaptation spec to pass as ``fem.solve(adapt=...)``.
    """
    if method not in ("descent", "monge_ampere"):
        raise ValueError(f"jno.solve.relocate(method={method!r}): expected 'descent' or 'monge_ampere'.")
    if escalate is not None and not (float(escalate) > 0.0):
        raise ValueError(f"jno.solve.relocate(escalate={escalate!r}): a relative error tolerance must be > 0.")
    if not (float(escalate_growth) > 1.0):
        raise ValueError(
            f"jno.solve.relocate(escalate_growth={escalate_growth!r}): must be > 1.0 — an escalation adds vertices."
        )
    from .utils.solver.fem_adapt import AdaptSpec

    return AdaptSpec(
        relocate=True,
        objective=objective,
        relocate_method=method,
        max_iters=max_iters,
        lr=lr,
        quality_floor=quality_floor,
        ma_relax=relax,
        ma_dt=relax_step,
        every=int(every),
        escalate=None if escalate is None else float(escalate),
        escalate_growth=float(escalate_growth),
    )


def enrich(
    *,
    criterion: Any,
    theta: float = 0.5,
    max_iters: int = 8,
    max_dofs: int | None = None,
    tol: float | None = None,
    eps: float | None = None,
    metric_field: int = 0,
):
    """**p-adaptivity** for ``fem.solve(adapt=...)``: raise the polynomial order where it is needed,
    leaving the mesh alone.

    The fourth adaptivity beside :func:`remesh` (rebuild finer), :func:`refine` (split cells) and
    :func:`relocate` (move nodes). This one changes neither the points nor the connectivity: it
    switches **interpolation covers** on at the marked nodes, so the field gains coefficients where
    the solution needs them and stays P1 elsewhere. Requires a field declared ``space="cover"``::

        u = d.unknown(space="cover"); phi = u.test()
        fem = jno.fem([...])
        fem.solve(adapt=jno.solve.enrich(criterion=jno.np.sqrt(ui.x**2 + ui.y**2)))

    Why this is the cheap route to variable ``p``: enrichment rides the partition of unity, so an
    enriched node next to an unenriched one blends automatically. There are no constraint equations
    at an order interface and no edge-mode bookkeeping, which is what a hierarchical p-basis needs.
    Compose with :func:`refine` across successive solves for **hp** — h where the solution is rough,
    p where it is smooth.

    **A criterion is required, and that is a deliberate refusal to guess.** Two built-in estimators
    were measured against a hand-written one and both lost::

        driver                       L2 x DOFs (lower is better)
        Zienkiewicz-Zhu recovery         2.74      and ANTI-CORRELATED with the error: it rose
                                                   1.3353e-01 -> 1.3377e-01 over eight rounds while
                                                   the true L2 fell 4.692e-03 -> 2.677e-03
        hierarchical residual            2.67      honest (it vanishes where enrichment is already
                                                   on, by Galerkin orthogonality) but no better at
                                                   marking, and it left a sharp spike untouched
        criterion=sqrt(ui.x**2+ui.y**2)  1.37

    ZZ recovers its gradient from the VERTEX VALUES, and enrichment lives in the cover coefficients,
    so it cannot see the space it is estimating. Rather than pick a heuristic on the caller's behalf
    -- gradient of which field, reduced how, for a coupled system? -- this asks for the one thing
    only the caller knows.

    Example -- a gradient-magnitude criterion, the general-purpose choice::

        d = jno.shape.rect(0.0, 0.0, 1.0, 1.0, size=0.02).domain()
        d.tag("walls", lambda x, y: (x < 1e-9) | (x > 1 - 1e-9) | (y < 1e-9) | (y > 1 - 1e-9))
        co, cw = d.variable("interior", split=True), d.variable("walls", split=True)

        u = d.unknown(space="cover"); phi = u.test()   # the enriched space p-adaptivity needs
        ui, vi = u.bind(x=co[0], y=co[1]), phi.bind(x=co[0], y=co[1])
        fem = jno.fem([ui.x * vi.x + ui.y * vi.y - f * vi, u(cw[0], cw[1]) - 0.0])

        fem.solve(
            solve_fn,                                   # adapt= does not take linear=; pass it here
            adapt=jno.solve.enrich(
                criterion=jno.np.sqrt(ui.x**2 + ui.y**2),
                theta=0.5,
                max_iters=6,
            ),
        )

    Note ``ui.xx`` is NOT available: the assembler takes gradients of a trial function only, so the
    curvature that would be the textbook p-indicator cannot be written. A first-derivative criterion
    is the practical stand-in.

    Args:
        criterion: **Required.** A traced expression marking where to enrich, exactly as in
            :func:`remesh` -- a field, carrying no test function
            (``jno.np.sqrt(ui.x**2 + ui.y**2)``, ``phi*(1-phi)``, ``d._by_region({...})``).
        theta: Dörfler bulk-marking fraction, over NODES rather than cells: the fewest nodes whose
            indicator reaches ``theta`` of the total are enriched each round.
        max_iters: Maximum enrich-solve rounds.
        max_dofs: Stop once the system reaches this many ACTIVE DOFs. Active, not total: the padded
            layout gives every node its cover slots and an unenriched node simply has them pinned, so
            the total never changes and only the free count tracks the enrichment.
        tol: Stop once the global indicator falls below this. **Requires an explicit ``criterion``** --
            with the built-in estimator this is refused by name, because the Zienkiewicz-Zhu recovery
            is computed from the vertex values and so cannot see the cover coefficients enrichment
            adds: the estimate reads the same number every round while the true error falls.
        eps: Stop when the indicator plateaus for two consecutive rounds. Same requirement, and the
            same reason with a sharper edge -- against a frozen estimate the relative change is
            exactly 0.0, so this would declare a plateau on a loop that is still converging.
        metric_field: Which field of a coupled problem drives the marking. Note a **coupled form
            carrying a cover field is refused by `jno.fem` itself**, before this is reached -- covers
            do not compose with the coupled multi-field assembly, and the refusal misattributes the
            reason. A single enriched field, linear or nonlinear, is the supported shape.

    Calling this twice **resumes**: the mask is state on the domain, so a second run continues from
    the first instead of discarding it, and two budgeted calls land where one run to the larger budget
    would. A fresh run starts from plain P1 -- an unmasked ``space="cover"`` field is already enriched
    everywhere, and a loop that begins maximal has nothing left to select.

    Scope: simplices only, first-order covers, and the enriched field must be ``space="cover"``.
    Scalar and VECTOR fields are both supported, in 2-D and 3-D; a vector field gets ``vec`` cover
    slots per node and every component of an unenriched node is pinned.
    ``fem.adapt_history`` records ``n_enriched`` per round beside the usual ``n_dofs``/``estimate``.
    """
    from .utils.solver.fem_adapt import AdaptSpec

    return AdaptSpec(
        enrich=True,
        criterion=criterion,
        theta=theta,
        max_iters=max_iters,
        max_dofs=max_dofs,
        tol=tol,
        eps=eps,
        metric_field=metric_field,
    )


def etdrk4(*, contour: int = 32):
    """Fourth-order **exponential time differencing** (Cox & Matthews 2002, contour φ-functions of Kassam &
    Trefethen 2005) for a spectral problem on a periodic box: ``jno.spectral([...]).solve(time=jno.solve.etdrk4())``.
    The constant-coefficient linear terms of each equation (``nu*(w.xx + w.yy)``, ``u.xxxx``) are integrated
    exactly from their Fourier symbol, so the step is set by the nonlinear terms alone; algebraic unknowns
    (a streamfunction, ``psi.xx + psi.yy + w``) are solved mode by mode at every stage. ``contour`` is the number
    of points of the φ-function contour."""
    from ._spectral.etd import ETDRK4Scheme

    return ETDRK4Scheme(contour=contour)


def theta(theta: float = 1.0):
    """θ-method **time scheme** for ``fem.solve(time=...)``: ``θ=1`` backward Euler (default),
    ``θ=1/2`` Crank–Nicolson / trapezoidal (2nd-order accurate), ``θ=0`` forward Euler. Overrides the
    scheme the assembly picks; composes with ``linear=``/``precond=`` (the per-step solve).

    The pressure of a saddle problem (an index-2 unknown) comes out at ``t + θ·Δt`` of each step, the
    combination ``θ p⁺ + (1−θ) pⁿ`` the momentum rows read: the midpoint for Crank–Nicolson.

    Marches the domain's fixed time grid. Call ``.adaptive(...)`` on the result to have the step size
    chosen from an error estimate instead — ``jno.solve.theta(0.5).adaptive(rtol=1e-5)`` — which is
    substantially cheaper per digit than the first-order default (see :func:`adaptive`)."""
    from .utils.solver.timeschemes import _ThetaScheme

    return _ThetaScheme(theta)


def imex(method="ars222", *, cfl=None, newton_tol=1e-12, newton_steps=30):
    """IMEX Runge-Kutta (Ascher, Ruuth & Spiteri 1997): the transport explicit, the stiff cell-local terms implicit.

    For a problem whose residual has terms that act on each cell alone -- a reaction, a drag, a relaxation, an
    algebraic closure (the temperature of an energy) -- next to its fluxes: ``jno.fvm`` splits its volume terms
    that differentiate no unknown in space from the rest. The local part is solved per cell by Newton on its
    ``nf x nf`` block, so a stiff source costs no smaller step; the explicit part keeps its CFL limit.

    Args:
        method: ``"ars222"`` (second order, L-stable implicit part) or ``"ars443"`` (third order).
        cfl: substeps per step from the transport's stable step, as ``jno.solve.erk(cfl=)``.
        newton_tol: the per-cell Newton's step tolerance.
        newton_steps: the per-cell Newton's most iterations.
    """
    from .utils.solver.imex import IMEXScheme

    return IMEXScheme(method=method, cfl=cfl, newton_tol=newton_tol, newton_steps=newton_steps)


def ptc(dtau0=1.0, *, dtau_max=1e12, max_steps=200, rtol=1e-10, atol=1e-12, positive=None, keep=0.2, ramp=1.2):
    """Pseudo-transient continuation (Kelley & Keyes 1998), a steady solve for problems Newton cannot start:
    ``nonlinear=jno.solve.ptc()`` on ``jno.fvm``, ``jno.fdm`` or ``jno.fem``.

    Each step solves ``(J + D / Δτ) δ = -F(u)`` (a backward-Euler step in pseudo-time), ``D`` the row sums of
    ``|J|``: on ``jno.fvm`` one value per cell, the largest of its unknowns', so a cell's unknowns advance together
    as in a march. ``Δτ`` grows as the residual falls (switched evolution relaxation, Mulder & van Leer 1985), so it
    follows the transient path where it must -- a shock or a front that has not formed in the start state -- and ends
    as Newton. Every row is damped, a saddle point's constraint too (its row sum is not zero where its diagonal is).

    Args:
        dtau0: the first pseudo-time step, in units of ``D`` (smaller is more cautious).
        dtau_max: the largest pseudo-time step.
        max_steps: the most steps.
        rtol: stop at ``‖F‖ <= atol + rtol ‖F(u0)‖``.
        atol: see ``rtol``.
        positive: expressions of the unknowns that must stay positive in every cell, e.g. ``[rho, p]`` of a gas
            (``jno.fvm``). A step is cut to the largest of ``1, 1/2, 1/4, ...`` that keeps each of them positive and
            at least ``keep`` of its value; without it a step into a state where the residual is still finite (a
            negative density) is taken, and the march does not come back.
        keep: the share of a positive quantity a step must leave (0.2: a step takes at most 80 % of it away).
        ramp: the least growth of ``Δτ`` after a full step (1: switched evolution relaxation alone, which creeps
            while a shock forms and the residual hardly falls: the Mach 3 wedge stalled at 200 steps with it).
    """
    from .utils.solver.ptc import PseudoTransient

    return PseudoTransient(
        dtau0=dtau0,
        dtau_max=dtau_max,
        max_steps=max_steps,
        rtol=rtol,
        atol=atol,
        positive=positive,
        keep=keep,
        ramp=ramp,
    )


def coupling(
    scheme="gauss-seidel",
    *,
    tol=1e-8,
    max_iter=50,
    accel="aitken",
    dirichlet=None,
    alpha=None,
    measure=None,
    implicit=True,
    window=None,
    time=None,
    reuse=0,
    x0=None,
    compile=True,
):
    """How ``jno.core([p1, p2, ..., interface conditions]).solve(coupling=...)`` couples problems on their own
    meshes (``jno.fem``, ``jno.fdm``, ``jno.fvm``, in any combination).

    Every interface condition goes to one problem as its own boundary condition, the other side's part read
    from that problem's current solution and carried across the interface (values by interpolation, fluxes by
    an L2 projection that keeps their total). A value and a flux condition between two problems are a
    Dirichlet-Neumann pair, the value going to the side with the smaller interface stiffness (Giles 1997).
    The problems are then solved in turn until the interface data stop changing.

    Args:
        scheme: ``"gauss-seidel"`` (each problem reads what the ones before it in the sweep just produced) or
            ``"jacobi"`` (all read the last sweep's data).
        tol: the relative change of the interface data at which the iteration stops.
        max_iter: the most sweeps.
        accel: ``"aitken"`` (dynamic relaxation, Küttler & Wall 2008), ``"iqn-ils"`` (interface quasi-Newton,
            Degroote, Bathe & Vierendeels 2009), ``None`` (none), or a fixed relaxation factor.
        dirichlet: the problem that takes the value condition of a pair, in place of the stiffness probe.
        alpha: Robin-Robin in place of Dirichlet-Neumann: each side of a pair takes ``flux + alpha * value``
            (Quarteroni & Valli 1999); ``"auto"`` sets ``alpha = sqrt(S_a S_b)`` from the two interface
            stiffnesses. Robust when neither side is much stiffer than the other.
        measure: the interface measure: ``None`` (length or area), ``"axisymmetric"`` (``2π r ds``, ``r`` the
            second coordinate, an ``(x, r)`` meridian), ``"axisymmetric:0"`` (``r`` the first, ``(r, z)``) or a callable
            of the points. It must match the measure the problems' own forms integrate with: a finite-element
            side's interface load is written with it (``2π r``).
        implicit: iterate every window to ``tol`` (``True``), or one sweep per window (``False``, loose coupling:
            cheaper, first order in the window, not energy-conserving).
        window: the coupling window of a transient coupling, a whole number of every problem's step; default the
            largest step. Each problem marches its own steps inside it, the interface data held over it.
        time: the time scheme of the transient problems: one for all, or ``{problem: scheme}``; default each
            problem's own default (backward Euler).
        reuse: IQN-ILS keeps the columns of this many earlier windows.
        x0: where steady ``jno.fvm`` / ``jno.fdm`` problems start, ``{problem: state}`` (a state as their
            ``solve(x0=)`` takes): their first sweep and the stiffness probe. A steady gas needs one, as it has no
            state at zero. The interface data then start from the starting states too (each sender's value there, or
            the value that holds its condition at the receiver's start), not from zero.
        compile: run a transient coupling's windows as one compiled program, traced once (``core.coupled.compiles``),
            after a first window run step by step: a window of one sweep (data flowing one way, or ``implicit=False``),
            or its interface fixed point with ``accel="aitken"`` or a fixed relaxation, when the problems' windows do
            not depend on their start time. ``False`` runs every window step by step.

    The coupled problem is kept as ``core.coupled`` (``.iterations``, ``.history``, ``.assign``).
    """
    from ._coupling.driver import CouplingSpec

    return CouplingSpec(
        scheme=scheme,
        tol=tol,
        max_iter=max_iter,
        accel=accel,
        dirichlet=dirichlet,
        alpha=alpha,
        measure=measure,
        implicit=implicit,
        window=window,
        time=time,
        reuse=reuse,
        x0=x0,
        compile=compile,
    )


def erk(method: str = "ssprk3", *, tableau=None, cfl: float | None = None):
    """**Explicit Runge-Kutta** time scheme for ``fem.solve(time=...)``, ``fdm(...).solve(time=...)`` and
    ``fvm(...).solve(time=...)``: no linear solve per step, so it is the scheme for hyperbolic problems at a
    CFL-limited step.

    ``method`` is ``"ssprk3"`` (default; the third-order strong-stability-preserving scheme of Shu and Osher,
    which keeps a total-variation-diminishing spatial scheme TVD), ``"ssprk2"`` (Heun), ``"ssprk54"`` (the
    five-stage fourth-order SSP scheme of Spiteri and Ruuth), ``"rk4"`` or ``"euler"``; or give any explicit
    Butcher tableau as ``tableau=(A, b, c, order)`` with ``A`` strictly lower triangular. The march takes
    the domain's step (``domain.time``); with ``cfl=`` a finite-volume problem picks the number of substeps
    of every step from its CFL limit, ``Δt = 2·cfl/ρ(M⁻¹ ∂R/∂u)`` of its first-order operator (for upwinded
    convection the classical Courant number ``a Δt/Δx``), at the state where the step starts. Under a
    gradient trace the count is fixed, from the initial state.

    Rows with zero mass (Dirichlet and flux rows of ``jno.fdm``, a pinned cell) are constraints, solved at
    every stage. The march is a fixed-length ``lax.scan``, so it is reverse-mode differentiable.

    References: Gottlieb, Shu & Tadmor, *SIAM Review* **43** (2001) 89-112; Spiteri & Ruuth, *SIAM J. Numer.
    Anal.* **40** (2002) 469-491."""
    from .utils.solver.timeschemes import _ERK_TABLEAUS, _ERKScheme

    if tableau is not None:
        A, b, c, order = tableau
        return _ERKScheme(A, b, c, order, "tableau", cfl)
    if method not in _ERK_TABLEAUS:
        raise ValueError(f"jno.solve.erk: method={method!r} is not one of {sorted(_ERK_TABLEAUS)}; or pass tableau=.")
    A, b, c, order = _ERK_TABLEAUS[method]
    return _ERKScheme(A, b, c, order, method, cfl)


def simple(
    *,
    alpha_u: float = 0.7,
    alpha_p: float = 0.3,
    max_iters: int = 500,
    rtol: float = 1e-8,
    atol: float = 1e-10,
    linear=None,
):
    """**SIMPLE** segregated solve of a saddle system (incompressible flow, Darcy, any constraint pair that
    ``jno.fvm`` detects), for ``.solve(nonlinear=jno.solve.simple())``: a momentum predictor with the multiplier
    held, under-relaxed by ``alpha_u``, then one correction of the multiplier on the Schur complement
    ``D − C diag(A)⁻¹ B`` of the assembled tangent, relaxed by ``alpha_p``; repeated until the residual falls
    by ``rtol``. A fallback where Newton from a poor start diverges (a high Reynolds number). The outer
    iteration decides convergence on values, so it runs eagerly; inside ``jno.core`` keep the default Newton.

    Reference: Patankar & Spalding, *Int. J. Heat Mass Transfer* **15** (1972) 1787-1806."""
    from .utils.solver.segregated import _Segregated

    return _Segregated(
        "simple", alpha_u=alpha_u, alpha_p=alpha_p, corrections=1, max_iters=max_iters, rtol=rtol, atol=atol, linear=linear
    )


def piso(*, n_corr: int = 2, n_outer: int = 20, rtol: float = 1e-8, atol: float = 1e-8, linear=None):
    """**PISO** for a transient saddle system, ``.solve(time=..., nonlinear=jno.solve.piso())``: each implicit
    step is a momentum predictor and ``n_corr`` multiplier corrections on the Schur complement of the step's
    assembled tangent (Issa 1986). One such sweep leaves the splitting error, so the sweep is repeated until the
    step's residual falls by ``rtol`` (at most ``n_outer`` times; the PIMPLE form), and the march checks every
    step as it does for Newton. A fixed-length loop, so the march stays traceable and differentiable.

    Reference: Issa, *J. Comput. Phys.* **62** (1986) 40-65."""
    from .utils.solver.segregated import _Segregated

    return _Segregated(
        "piso", alpha_u=1.0, alpha_p=1.0, corrections=n_corr, max_iters=n_outer, rtol=rtol, atol=atol, linear=linear
    )


def bdf(order: int | None = None, *, ndf: bool = True):
    """**BDF / NDF** time scheme for ``fem.solve(time=...)``: backward differentiation formulas of order 1 to 5
    on error-controlled variable steps, with the order chosen as the march goes -- the stiff integrator of
    MATLAB's ``ode15s`` and of SUNDIALS CVODE / IDA. ONE implicit solve per step (SDIRK3 takes three), and the
    local-error estimate comes free from the predictor, so no step is taken twice.

    * ``order=None`` (default): orders 1-5, chosen per step to allow the largest step.
    * ``order=k``: order ``k`` held (climbed to as the history fills). ``order=1`` and ``order=2`` without
      ``.adaptive(...)`` march the domain's FIXED grid instead (backward Euler and :func:`bdf2`, which is this
      scheme at ``order=2``); orders 3-5 need the error-controlled march, which starts at order 1 from a tiny step.
    * ``ndf=True`` (default): the Klopfenstein-Shampine numerical differentiation formulas, BDF plus
      ``kappa*gamma_k (u - u_predicted)``, the same stability with a smaller error constant (up to ~26% larger
      steps at orders 1-4; NDF5 is BDF5). ``ndf=False``: plain BDF.

    ``.adaptive(rtol=1e-4, atol=1e-6, max_steps=1000, dt0=None)`` sets the tolerances and the attempt budget
    (the defaults apply without it). An exhausted budget returns NaN, never an under-resolved trajectory.
    Output at ``save_ts`` is interpolated through the accepted states at the order of the method.

    The step is a backward-Euler step from a shifted state, so everything a transient step carries composes:
    linear or nonlinear blocks, ``linear=`` / ``precond=`` / ``nonlinear=`` slots, Dirichlet and algebraic
    (index-1) rows, a state-dependent mass ``c(u) u_t`` (non-conservative form, as :func:`bdf2`), complex and
    periodic fields, and reverse-mode gradients (the controller is ``stop_gradient``-ed; the gradient is the
    derivative at the realized step schedule).

    Scope: BDF3-5 are A(alpha)-stable, not A-stable (alpha 86, 73, 51 degrees): a lightly damped oscillation
    -- eigenvalues near the imaginary axis -- loses accuracy at those orders; prefer :func:`sdirk` or
    ``theta(0.5)`` there, or cap the order (``order=2``). Index-2 rows (incompressibility) are left out of the
    error norm. A second-order-in-time (``u_tt``) block is refused, as by :func:`bdf2`.

    References: Curtiss & Hirschfelder, PNAS 38 (1952); Byrne & Hindmarsh, ACM TOMS 1 (1975) (variable
    coefficients); Shampine & Reichelt, SIAM J. Sci. Comput. 18 (1997) (NDF, the order and step control);
    Hairer & Wanner, *Solving ODEs II*, Sec. III.5 and V.1."""
    from .utils.solver.timeschemes import _BDF_MAX_ORDER, _BDFScheme

    if order is not None and (isinstance(order, bool) or int(order) != order or not 1 <= int(order) <= _BDF_MAX_ORDER):
        raise ValueError(
            f"jno.solve.bdf(order={order!r}): order must be None (variable) or an integer 1..{_BDF_MAX_ORDER}."
        )
    if order is None or int(order) > 2:
        return _BDFScheme(None if order is None else int(order), ndf).adaptive()
    return _BDFScheme(int(order), ndf)


def bdf2():
    """**BDF2** time scheme for ``fem.solve(time=...)``: the second-order backward differentiation
    formula ``(3u^{n+1} - 4u^n + u^{n-1})/(2 dt)``, and the workhorse for incompressible flow.

    Second-order accurate **and L-stable**, which the theta-method cannot be at once: ``theta=1``
    (the default) is L-stable but only first order, and ``theta=1/2`` (Crank-Nicolson) is second
    order but merely A-stable -- its amplification factor tends to ``-1`` as ``dt*lambda -> -inf``,
    so a stiff mode does not decay, it RINGS. On a saddle-point system (Stokes / Navier-Stokes),
    where the pressure has no time derivative at all, that ringing is exactly what you do not want.

    Marches the domain's fixed time grid. The first step is plain backward Euler (a multistep method
    has no second level to start from); its ``O(dt^2)`` local error is what the second-order global
    rate needs.

    A **state-dependent mass** ``c(u)*u_t`` (variable density, an apparent heat capacity) is marched
    in BDF2's non-conservative form ``c(u^{n+1})(3u^{n+1} - 4u^n + u^{n-1})/(2 dt)``, second order in
    time (measured on a manufactured ``c(u) = 1 + u^2``). It is not the conservative form an enthalpy
    mass ``H(u)_t`` would want, which needs ``H`` itself rather than ``c = H'``.

    Refused, loudly, rather than silently mis-integrated: a **second-order-in-time** (``u_tt``) block
    (assembled at ``theta=1/2`` so an undamped wave is not damped -- and an L-stable scheme would damp
    it). ``.adaptive()`` is also refused: the controller sizes a one-step method by step doubling.

    Reference: Curtiss & Hirschfelder, *PNAS* **38** (1952) 235; Hairer & Wanner, *Solving Ordinary
    Differential Equations II*, 2nd ed., Sec. V.1."""
    from .utils.solver.timeschemes import _BDF2Scheme

    return _BDF2Scheme()


def sdirk(order: int = 3):
    """**SDIRK** time scheme for ``fem.solve(time=...)``: a singly diagonally implicit Runge-Kutta method,
    stiffly accurate and L-stable -- Alexander's 2-stage order-2 (``order=2``) or 3-stage order-3
    (``order=3``, default) method (R. Alexander, SIAM J. Numer. Anal. 14(6), 1977).

    Third order where ``theta``/``bdf2`` stop at second: for a smooth solution the same accuracy at far
    larger steps. Each stage is one implicit solve of the same kind the backward-Euler march takes (a
    linear solve, or a Newton solve for a nonlinear block), all with the SAME step operator
    ``M + gamma*dt*A`` -- so ``linear=``/``precond=`` slots, a sparse-direct factorisation and a constant
    preconditioner are built once. Stiffly accurate, so Dirichlet / algebraic (zero-mass) rows are exact
    at every step, and L-stable, so it damps stiff transients the way backward Euler does (unlike
    Crank-Nicolson). Composes with ``.adaptive(...)``, which estimates the error from an embedded
    lower-order solution built from the same stages (no extra solve): order 2 for ``order=3``, order 1
    for ``order=2``.

    Costs ``order`` implicit solves per step. A state-dependent mass ``c(u) u_t`` is integrated in its
    non-conservative form (as ``bdf2`` does). Refuses a second-order-in-time (``u_tt``) block: an L-stable
    scheme would damp the undamped wave.
    """
    from .utils.solver.timeschemes import _SDIRKScheme

    if isinstance(order, bool) or order not in (2, 3):
        raise ValueError(f"jno.solve.sdirk(order={order!r}): order must be 2 or 3.")
    return _SDIRKScheme(order)


def rosenbrock(method: str = "ros34pw2"):
    """**Rosenbrock** (linearly implicit Runge-Kutta) time scheme for ``fem.solve(time=...)``: no Newton loop --
    each stage is ONE linear solve with the same matrix ``M + gamma*dt*J`` (``J`` the tangent at the step's
    start), so a nonlinear problem costs a fixed number of linear solves per step.

    * ``"ros34pw2"`` (default) -- Rang & Angermann, BIT Numer. Math. 45 (2005): 4 stages, order 3, stiffly
      accurate and L-stable, a W-method (order kept with an approximate tangent) and consistent for index-1
      DAEs, so Dirichlet and algebraic (zero-mass) rows are handled.
    * ``"ros2"`` -- 2 stages, order 2, L-stable (Verwer et al., SIAM J. Sci. Comput. 20(4), 1999); not
      stiffly accurate, so prefer ``ros34pw2`` with algebraic rows.

    Composes with ``linear=`` / ``precond=`` (the stage matrix is what they see; on a linear block with a
    constant operator it is built once) and with ``.adaptive(...)``: ``"ros34pw2"`` estimates the error
    with its embedded order-2 solution (Rang & Angermann 2005, same stages, no extra solve), ``"ros2"``
    has no embedded pair and uses step doubling. Refuses what a linearly implicit form
    cannot carry: a time-dependent or parameter-dependent mass, a state-dependent mass ``c(u) u_t``, and a
    second-order-in-time (``u_tt``) block -- use ``sdirk()`` / ``bdf2()`` for the first two.
    """
    from .utils.solver.timeschemes import _RosenbrockScheme

    return _RosenbrockScheme(method)


def exponential(*, order: int | None = None, mass: str = "lumped", symmetric: bool = True):
    """Matrix-**exponential** time scheme for ``fem.solve(time=...)`` — advances a linear block
    ``M u̇ + A u = f(t)`` with **time-independent** ``M``, ``A`` by ``u(t+dt) = exp(-dt·M⁻¹A) u(t) +
    forcing``, matrix-free. The homogeneous decay is **exact in time and unconditionally stable**, so it
    takes large stiff steps a θ-step cannot. A **constant** source rides a ``φ₁`` weight (exact); a
    **time-varying** source ``f(t)`` is integrated by **ETD2** (the exponential trapezoidal rule) — sampled
    at both step ends with a ``φ₂`` ramp weight, so it is **exact for a source affine in time** and
    second-order for a general one (Hochbruck & Ostermann, *Exponential integrators*, Acta Numerica 19
    (2010) 209–286, §2.3).

    **Krylov size.** ``symmetric=True`` grows the Lanczos space **adaptively**: after 16, 32, 64, ... vectors it
    reads the a-posteriori error estimate of the step (Saad, *Analysis of some Krylov subspace approximations
    to the matrix exponential operator*, SIAM J. Numer. Anal. 29(1), 1992, Sec. 5.2: the generalized residual
    ``β_{m+1}‖v‖|e_mᵀ φ₁(-dt·T_m) e₁|·dt``) and stops at the first size where it is below ``1e-10`` of ``‖v‖_M``
    (``100·eps`` in float32), so a mild problem uses 16 vectors and a stiff one as many as it needs. ``order``
    is the **cap** (default ``None``: 200, and never more than the number of free unknowns). If the cap is
    reached with the estimate still above the tolerance a ``RuntimeWarning`` names the cap and the estimate
    (also from inside a trace): take a smaller ``dt`` or raise ``order``. The loop is pure JAX (a ``lax.scan``
    per stage under a ``lax.cond``), so it jits and differentiates in reverse mode; under ``vmap`` every stage
    runs; each stage is re-run in the backward pass, so the reverse-mode memory stays ``O(order·n)``.
    ``symmetric=False`` (Arnoldi) has **no** error estimate: ``order`` (default ``None``: 40) is its fixed size.
    ``mass='lumped'`` (default) is the row-sum diagonal — cheapest, but a different spatial discretisation
    from the consistent one the other schemes integrate (4e-2 apart on P1 triangles, 8e-2 on Q1 hexes), and
    refused where the row sums are not positive (P2 vertices, Hermite slopes, edge DOFs).
    ``mass='consistent'`` uses the full ``M`` (no lumping error) via a matrix-free M-inner-product Lanczos.

    ``symmetric=True`` (default, ``A = Aᵀ``) uses Lanczos, and is refused on an operator that is not symmetric on
    its free DOFs (checked eagerly). ``symmetric=False`` handles a **non-symmetric**
    operator (**advection–diffusion / transport**): it advances by Arnoldi + a differentiable **Padé**
    exponential, with forcing carried exactly through an augmented generator (a ramp row for ETD2) — still
    matrix-free, GPU, and reverse-mode differentiable. All paths are differentiable, also in a trainable
    coefficient, network or initial condition, as long as the operator does not read time; time-varying
    **coefficients** ``M(t)``/``A(t)``, a trainable or moving mass, or a nonlinear form → use :func:`theta`.
    The structural refusals run once at ``fem.solve`` time, on the operator at the stored values, so they also
    hold inside ``jno.core``.

    **Walls must be homogeneous.** Every zero-mass DOF is held at 0, which is a Dirichlet row with
    ``g = 0`` and nothing else. A non-zero or time-varying wall value, or an algebraic row that reaches an
    unconstrained DOF (a pressure row), raises ``NotImplementedError`` rather than silently returning 0 there
    (checked eagerly; a traced call relies on the eager one before it). Lift the boundary data
    (``w = u - g``) or use :func:`theta`, :func:`bdf2` or :func:`sdirk`."""
    from .utils.solver.timeschemes import _ExponentialScheme

    return _ExponentialScheme(order, mass, symmetric)


def adaptive(
    *,
    rtol: float = 1e-4,
    atol: float = 1e-6,
    max_steps: int = 1000,
    dt0: float | None = None,
    limit=None,
    shrink: float = 0.5,
    grow: float = 1.5,
):
    """**Adaptive step-size** time scheme for ``fem.solve(time=...)``: the step size is chosen per step
    from a local-error estimate, so a stiff / sharp / multi-rate transient takes small steps only where it
    needs them and large steps elsewhere, instead of the fixed ``dt`` from ``domain(time=(t0,t1,n))``.
    A base with an **embedded pair** — :func:`sdirk` and ``rosenbrock("ros34pw2")`` — compares its step
    with the embedded lower-order solution of the same stages, so an attempt costs one step. Every other
    base (the θ-steps, ``rosenbrock("ros2")``) uses **step doubling** (Richardson): one full step against
    two half-steps, 3 steps per attempt. A step whose error exceeds the tolerance is **rejected** and
    retried smaller, unless it is already at the smallest allowed step. The error norm leaves out the
    rows of an index-2 variable (zero mass and a zero diagonal, as the incompressibility row of a saddle
    problem): their error converges an order lower and would shrink the step without bound. Dirichlet
    rows and pins stay in.

    Built on the block's own implicit θ-step, so it inherits the DAE (Dirichlet) handling and works for a
    **linear or nonlinear**, **scalar or vector**, **plain, periodic, or complex** transient. It is a
    **fixed-length** ``lax.scan`` of ``max_steps`` attempts (a static trip count — the settled tail just
    consumes an attempt), which keeps it **reverse-mode differentiable**: the gradient flows through the
    accepted steps, and the step sizes (chosen from ``stop_gradient`` error norms) are treated as
    constants, as in the usual discretise-then-differentiate adaptive integrators. A rejected attempt
    contributes nothing to the gradient. ``rtol``/``atol`` set the mixed relative/absolute tolerance; ``max_steps`` is
    the step **budget** — if it is exhausted before ``t1`` the trajectory is returned as ``NaN`` (raise it),
    never silently under-resolved. Composes with ``linear=``/``precond=`` (the per-step solve).
    Backward-Euler order (first-order in time); pair with a fine tolerance for accuracy.

    ``dt0`` is the **first** step. It defaults to the smallest allowed step (``1e-4`` of the time span), and
    the controller grows from there (at most 5x per step), reaching any scale in a handful of attempts. A
    larger ``dt0`` is safe: an over-tolerance first step is rejected and retried, at the price of the
    attempts the rejections use from ``max_steps``.

    This bare form sizes **whatever step the assembly picked** for the block — backward Euler for a
    parabolic block, which is **first order**. That is the single biggest accuracy lever here, and it is
    worth moving: step doubling costs 3 implicit solves per step, so spending them on a first-order base
    cannot beat a first-order fixed march by much. Attach the controller to a **higher-order** step instead
    and the same tolerance is far cheaper per digit — the step-size exponent follows the order of the
    error estimate automatically (``1/(q+1)``, ``q`` the embedded order, or the base's order for step
    doubling)::

        fem.solve(time=jno.solve.adaptive(rtol=1e-4))                    # 5.1e-3 for 162 solves
        fem.solve(time=jno.solve.theta(0.5).adaptive(rtol=1e-4))         # 2.2e-4 for  48 solves
        fem.solve(time=jno.solve.sdirk(3).adaptive(rtol=1e-5))           # embedded pair, L-stable

    (~23x the accuracy on ~3x less work, measured on the 2-D heat benchmark of
    ``tests/test_fem_adaptive_timestep.py`` — ``mesh_size=0.15``, t=0.05, x64, against the semidiscrete
    reference; step doubling costs 3 implicit solves per step). Every scheme exposing a single
    step carries ``.adaptive(...)``, so this composes with future base methods without new arguments;
    :func:`exponential` raises, since it is already exact in time for the homogeneous decay.

    Second order is opt-in rather than the default because θ=1/2 is A-stable but **not L-stable**: on a
    stiff problem with rough or incompatible initial data it rings instead of damping, where backward Euler
    is unconditionally smooth. Prefer ``jno.solve.theta(0.5).adaptive(...)`` for smooth parabolic and wave
    problems; keep the bare form when robustness matters more than order.

    NOTE on what adaptivity does and does not buy: on the benchmarks measured here a *well-chosen fixed*
    dt matches or beats it at equal work, because the optimal step size is nearly constant and the error
    estimate costs extra (3x with step doubling; with an embedded pair, only the rejected attempts).
    Reach for ``adaptive`` when you **cannot** pick dt in advance — unknown or
    parameter-dependent stiffness, sweeps, inverse problems whose fitted parameter moves the timescale —
    not as a speed optimization.

    **On a pseudo-time LOAD PATH** — ``fem.solve(tau=jno.solve.adaptive(limit=...))`` on a
    ``domain(tau=...)`` history march — the criterion is different, and it has to be. A rate-independent
    load path has no local truncation error to estimate: each step is an *equilibrium*, not an
    approximation to a trajectory, so Richardson measures nothing. ``limit`` instead bounds how much the
    solution may change in one step::

        fem.solve(tau=jno.solve.adaptive(limit=0.05))            # every DOF
        fem.solve(tau=jno.solve.adaptive(limit=[(dm, 0.05)]))    # per field — the usual case

    A step is **rejected** (and the step size cut by ``shrink``) when the solve fails to converge or the
    change exceeds ``limit``; a comfortable step grows by ``grow``. That matters beyond cost: with a
    fixed grid a step can converge perfectly and still skip an entire propagation event, giving a valid
    sequence of equilibria with no resolved event between them — and because the march is path-dependent
    (history + irreversibility), that is a different answer, not just a coarser one.

    ``limit`` is **required** in the ``tau=`` slot and rejected in ``time=`` (and vice versa for
    ``rtol``/``atol``) — the two controllers measure different things and silently applying one where the
    other was meant would be a plausible wrong answer.
    """
    from .utils.solver.timeschemes import _AdaptiveScheme

    return _AdaptiveScheme(None, rtol, atol, max_steps, dt0, limit=limit, shrink=shrink, grow=grow)


def arclength(*, psi: float = 0.0, ds: float | None = None):
    """Arc-length continuation for the load path — a spec for the ``fem.solve(tau=...)`` slot.

    Load control cannot pass a limit point: past the peak there is no equilibrium at a higher load, so
    no amount of step cutting finds one, and :func:`adaptive` says exactly that when it hits its floor.
    Arc-length advances **along the equilibrium path** instead of along the load, so the path may turn
    around — snap-through and snap-back, post-buckling, a softening damage or plasticity branch.

    Nothing in the term list changes. The load is still written as a formula in ``tau``; what changes is
    that ``tau`` becomes an **unknown** solved alongside ``u``, subject to Crisfield's constraint on the
    increment from the last converged point (Crisfield, *Computers & Structures* 13 (1981) 55-62;
    *Non-linear FEA of Solids and Structures* Vol. 1 §9.3.2)::

        Du . Du + psi^2 Dlam^2 = ds^2

    Because ``tau`` reaches the residual as a plain argument rather than as a DOF, this adds no unknown
    to the operator — the border rides a residual wrapper, the way ``field.bounds(lo, hi)`` does.

    Args:
        psi: weight on the load term. ``0.0`` (default) is the **cylindrical** constraint, i.e. a pure
            displacement measure, which Crisfield §9.3.2 reports works well in practice; a positive
            value is the spherical one. NOTE the deviation from the textbook: Crisfield weights this by
            the reference load vector ``qᵀq``, which jNO does not have (the load is an arbitrary formula
            in ``tau``, and a ``tau``-dependent Dirichlet is not a load vector at all). ``psi`` is
            therefore a plain weight carrying units of displacement per unit load factor; nothing is
            silently substituted for ``qᵀq``.
        ds: the arc length per step. ``None`` (default) calibrates it from the declared path — the
            march takes one load-controlled step of ``(end - start)/(n - 1)`` and measures the arc it
            covered. That first step also fixes the traversal **direction**, which is why a zero-width
            declared span is refused even when ``ds`` is given explicitly. A consequence worth knowing: on a **linear** problem this reproduces the declared
            uniform grid exactly, so ``arclength()`` degrades gracefully to the march it replaces.
            With ``psi=0`` (the default) ``ds`` is a pure displacement, i.e. the same quantity
            :func:`adaptive`'s ``limit=`` bounds (in the 2-norm here, the max-norm there).

    The declared ``domain(tau=(start, end, n))`` is **reinterpreted**, and this is a real change of
    meaning: ``start`` is the first (load-controlled) solve, ``n`` is the number of output rows, and
    ``end`` sets the traversal direction and the default ``ds``. It is not a target — the march takes
    ``n`` steps and stops wherever the path has reached, which is the point, since where the path goes
    is the answer. So ``n`` buys **resolution, not reach**: to follow the path further, widen ``end``;
    adding steps at a fixed ``end`` re-resolves the same total arc more finely.

    The load factors actually reached are recorded on ``fem.tau_schedule`` — that, against a reaction
    read with ``fem.eval``, is the force-displacement curve::

        sol = fem.solve(tau=jno.solve.arclength(ds=1e-3))
        load = fem.tau_schedule                       # non-monotone across a snap-back, by design
        force = [fem.eval(momentum, sol[k])[grip].sum() for k in range(len(load))]

    Scope, stated up front:

    * **Matrix-free drivers only.** The bordered system goes to an unchanged Newton-Krylov, whose
      ``jax.linearize`` builds the bordered JVP for free. ``jno.solve.newton(direct=True)`` and
      ``jno.solve.staggered(...)`` are refused by name — the latter because freezing the load factor
      while sweeping a block IS load control, which has no equilibrium past the fold.
    * **The trajectory is differentiable; the load factors are not.** ``fem.tau_schedule`` is concrete,
      for plotting and for reading the curve. A runtime-parametric form is refused for the same reason.
    * Same assembly scope as the rest of the load-path march: real, steady, native Lagrange.
    * Adaptive ``ds`` is not implemented — it would reintroduce step rejection, which is what the
      pilot/freeze/replay split exists to keep out of a differentiable scan.
    """
    from .utils.solver.arclength import ArcLengthSpec

    return ArcLengthSpec(psi=float(psi), ds=None if ds is None else float(ds))


def contact(*, capture: float | None = None, rounds: int = 12, tol: float = 1e-4, relax: float = 1.0):
    """Let the contact pairing follow the solution — a spec for the ``fem.solve(contact=...)`` slot.

    ``u.gap(secondary, main)`` precomputes, for every secondary quadrature point, which main nodes it
    reads and how far it stands off them. That pairing is built **once**, from the reference
    configuration, and is correct only while displacements stay far below the element size. Past that
    a point is still tied to the facet it faced before anything moved::

        u = fem.solve(contact=jno.solve.contact())     # re-pair from x + u until it settles

    **Why this is not a refinement detail.** Nothing reports a stale pairing. The solve converges
    perfectly well; it just converges for a contact configuration that is not the one being solved, and
    only a check like a kinematic oracle exposes it — the animation looks right throughout. On a 12:20
    involute gear pair, against ``|T_B/T_A| = z_B/z_A`` — which holds because the line of action is
    common, so each moment arm is that gear's base radius — as the rim mesh went 0.050 -> 0.018
    (6856 -> 16418 DOF)::

        frozen pairing   0.84%   0.85%   0.85%   0.85%
        re-paired        0.64%   0.64%   0.65%   0.64%

    Both are flat, and the search buys about 0.2 points: on a rolling contact that barely slides this
    is an accuracy refinement rather than a rescue. (The ~0.6% the two share is NOT the pairing — it is
    flat in h across a 2.4x DOF range and non-monotone in the penalty, 0.57/0.64/0.73/0.20% over
    ``C_N = 4e4..4e7``, so it is neither discretisation nor contact compliance.)

    Where the pairing does go stale the error is gross rather than subtle: a flat-bottomed block slid
    0.9 across a disk of radius 1 keeps reporting the 0.05 separation it had at its starting position,
    where the truth is 0.182 — nearly four times larger, and silent.

    Each round solves the ordinary system, then re-runs the search at ``x + u``. It stops when the
    pairing is unchanged *and* the solution has stopped moving; exhausting ``rounds`` **raises** and
    names how many slots are still oscillating.

    Args:
        capture: search radius. ``None`` (default) derives one per pair from the local facet size
            (3x the mean secondary facet diameter) — a literal is wrong at every scale but one. Beyond
            it a point is **inactive**: it keeps its slot with zero weight, so the tables never change
            shape. Widen it when bodies must close a distance larger than a few elements before
            touching; the driver raises rather than silently reporting every point open.
        rounds: maximum solve/re-pair rounds. Reaching it without settling raises, and says which of
            the two conditions failed. The default is generous because a round that settles returns
            immediately, so the only cost of a high ceiling is paid by a problem that was going to
            raise anyway — whereas a ceiling set just at the edge turns a converging solve into an
            error. Measured on the gear pair: the whole loop settles in 3 to 4 rounds, the pairing
            freezing a round before the displacement reaches ``tol``.
        tol: tolerance on ``|u_k - u_{k-1}|_inf / |u_k|_inf`` — "the solution stopped moving",
            **relative to the solution's own size**. Once the pairing stops changing this is an
            ordinary fixed point and contracts by roughly 0.2-0.3 per round, so a tolerance an order
            tighter costs two or three more rounds.
        relax: damping on the round-to-round update, ``u <- (1-relax)*u_prev + relax*u_new``. The
            default ``1.0`` is the undamped iteration and is bit-identical to not passing it. Lower it
            when the search **oscillates**: the round map is only a contraction while the pairing
            barely feeds back into the solution, and a follower contact normal
            (``variable(..., follow_normals=True)``) closes that loop, because the normal is a
            function of ``u`` and the traction it carries moves ``u``. Measured on a sheet drawn over
            a die radius, undamped: the pairing settled — 0 slots re-paired for four rounds running —
            while ``|du|/|u|`` sat at 5.0e-3, 1.2e-2, 7.0e-3, 8.2e-3 with no downward trend, so more
            rounds could not have helped. Damping does **not** move the fixed point (at convergence
            ``G(u) = u``, so the blend is the identity); it only changes whether the iteration reaches
            it, and it costs roughly ``1/relax`` times as many rounds when the undamped iteration
            would have converged anyway. Start at ``0.5``.

            **Converging is not the same as converging to the right branch, and this argument cannot
            tell you which you got.** A search that oscillates may be oscillating *around* the answer
            or *between* a correct and an incorrect configuration; damping settles it on whichever
            fixed point it is nearest, and reports success either way. Measured on a 12:20 involute
            gear pair at two drive angles where the undamped search raised: damped it converged in 17
            to 30 rounds and returned torque ratios of 0.0155 and 0.676 against an exact 1.667 -- the
            teeth had come out of engagement -- while the FROZEN reference pairing on the same problem
            gave 1.05% and 0.62% error. ``relax=0.5`` and ``relax=0.3`` agreed to three significant
            figures, so the damping was faithful; the fixed point it found was simply the wrong one,
            and the raise had been the more informative answer. Check a damped result against
            something independent -- an equilibrium the problem must satisfy, or the same solve with
            the pairing frozen -- rather than treating convergence as the check.

    Scope, stated up front:

    * **Either tangent works, and the assembled one is faster here.** The matrix-free Newton
      (``newton(direct=False)``) re-pairs for free (its tangent is ``jax.linearize`` of the residual).
      ``nonlinear=jno.solve.newton(direct=True)`` assembles the tangent instead and rebuilds the contact
      block's sparsity pattern per round — sound because the block's SIZE is fixed by the declaration,
      so only the index values move. Measured on a 12:20 gear pair, 11 682 DOF, 5 rounds, median of
      three, when the matrix-free Newton was still the default::

          matrix-free (direct=False) 44.2 s     1848 MB
          newton(direct=True)        14.7 s     1894 MB     <- 3.0x faster, same memory

      Peak RSS is comparable at this size rather than a trade: the assembled contact block is small
      next to the ~1.8 GB the JAX/XLA runtime already holds, so its cost does not surface. Expect that
      to change as the interface grows — the time gap is the robust part (matrix-free spanned
      42.7-48.6 s across runs, direct 14.5-15.1 s). Neither is the right default for every problem,
      which is why this stays on the ``nonlinear=`` slot that already owns the choice.
    * **The search is host-side and not differentiable in the mesh coordinates.** As with the frozen
      pairing, the gap is differentiable in the DOF *values*; ``d(pairing)/d(x)`` does not exist.
      A steady solve runs each round as its own solve, so a gradient through its *loop* is not
      provided; a time march differentiates (below).
    * **A load path re-pairs per STEP, and is not differentiable.** On a form that marches (step
      history plus a ``domain(tau=...)`` grid) the march owns the loop and runs the search at every
      load step — because the pairing that is right at the end of the path is not the one that was
      right in the middle of it. That march is a host loop rather than a ``lax.scan``, so it gives up
      the load path's reverse-mode differentiability; the scanned march keeps it, at a frozen pairing.
      ``tau=jno.solve.adaptive(...)`` and ``tau=jno.solve.arclength(...)`` are refused by name: both
      replay or root-find under a scan, where a host-side search cannot run.
    * **A time march** (``u.t`` or ``u.tt``) **re-pairs inside every implicit solve**, by the same two
      tests, and stays TRACED: the rounds are a ``lax.while_loop`` with the search as a host callback on
      fixed-shape tables, so the march runs under ``jit`` and is reverse-mode differentiable in the form's
      parameters. Each solve ends with one more Newton solve from the differentiable start at the
      converged pairing, and its implicit gradient is the step's. The gap re-derives the closest point on
      each paired facet from the state, so the gradient is exact while each point keeps its facet; a point
      crossing to another facet is a kink, where it is one-sided. That needs the matrix-free Newton (the
      default, and what ``newton()`` with ``direct=None`` becomes here); ``newton(direct=True)``,
      ``reuse=True`` or ``ptc`` assemble the tangent from the pairing's node ids and march EAGERLY, theta
      only, evaluated at once and refused with trainable parameters. ``linear=``, ``precond=``, ``x0=``
      and ``span=`` compose; ``time=`` takes ``theta``, ``sdirk``, ``bdf2`` and ``adaptive(...)`` over
      them (each stage or attempt re-pairs), and refuses ``bdf``, ``rosenbrock``, ``exponential`` and
      ``erk`` by name. A point the search finds nothing for is open (a body still in flight).
    * The pairing is closest-point; there is no smoothing (no NTS-to-mortar blending, no C1 surface),
      so a secondary point crossing a main facet edge moves discontinuously. That is what ``rounds``
      iterates on and what the raise reports when it oscillates.
    """
    from .utils.solver.contact_search import ContactSpec

    return ContactSpec(
        capture=None if capture is None else float(capture), rounds=int(rounds), tol=float(tol), relax=float(relax)
    )


def hierarchical(*, tol: float = 1e-6, leaf: int = 64, eta: float = 2.0, floor: int = 2000) -> "HierarchicalSpec":
    """**Hierarchical (H-matrix) compression** of an integral-equation operator, for `jno.peec`.

    PEEC is fast only on a uniform lattice: identical bars on a regular grid make the partial
    inductance block-Toeplitz, so an FFT applies it in ``O(N log N)``. Anything else -- a bond wire
    welded to a trace layer, two parts at different pitches, a locally refined mesh -- has no such
    structure and is formed **densely**. That is why welding is expensive: a 6,806-bar lattice solves
    in 0.213 s and adding one 19-filament wire takes it to 33.4 s, and a 12,000-element module
    allocated 2.7 GB to build a 46 MB coupling block.

    This compresses those blocks instead. Clusters that are far apart compared to their own size
    couple through a numerically low-rank block, found by ACA from sampled rows and columns::

        emag = jno.peec([v(*at("A")) - v(*at("B")) - 1.0], freq=1e6)
        sol = emag.solve(operator=jno.solve.hierarchical(tol=1e-6))

    **Opt-in, and exact without it.** The default path is unchanged, so this changes no existing
    answer; ask for it and the operator becomes approximate to ``tol``, which the solver's residual
    check still guards.

    **Correct and verified, but not yet worth switching on.** A bar lattice compresses 3.27x at
    1,540 elements rising to 5.76x at 4,589, accurate to 8.2e-09 -- and yet a whole welded solve is
    3-5x SLOWER with it at every size measured, and peaks higher. A dense matvec is one BLAS call
    where a compressed one is hundreds of small matmuls (0.018 s against 0.186 s at 1,540 elements),
    and at a few thousand elements the operator is not the memory bottleneck either. Where the
    crossover lies is not established; see :mod:`~jno.utils.solver.hmatrix` for the numbers.

    Args:
        tol: relative accuracy asked of each compressed block.
        leaf: cluster size at which the tree stops splitting. Smaller compresses BETTER (4.85x at 64
            against 2.46x at 256): larger leaves mean coarser blocks, and less of the matrix reaches
            an admissible pair.
        eta: admissibility constant. Barely matters here -- 4.85x at 2 against 4.93x at 4 -- so it is
            rarely worth changing.
        floor: blocks smaller than this on their short side are left EXACT. Below it compression does
            not pay (1.38x at 370 elements), and a slower approximate operator is a defect rather
            than a trade.

    Returns:
        The spec to pass as ``solve(operator=...)``.

    **Limits, up front.** ACA suits asymptotically smooth kernels; ``1/r`` and its derivatives are
    fine, an oscillatory ``exp(ikr)/r`` at high ``kr`` is not. The build is host work that only pays
    above a few thousand elements. And a block ACA cannot compress to under half its size is kept
    dense, so on a small or poorly separated network this correctly does nothing at all.
    """
    from .utils.solver.hmatrix import HierarchicalSpec

    return HierarchicalSpec(tol=tol, leaf=leaf, eta=eta, floor=floor)
