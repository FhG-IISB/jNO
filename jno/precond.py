"""``jno.precond`` -- preconditioner **specs** for ``fem.solve(precond=...)``.

A spec is declarative: it says *what* preconditioner to build, and jno materializes it at solve
time against a :class:`jno.utils.solver.solver_api.PrecondContext` (the assembled operator; later
per-field blocks and auxiliary weak-form assembly). The materialized applier is just
``v -> M^{-1} v`` and composes with any Krylov solver from ``jno.solve``.

Preconditioners change convergence *speed*, never the converged solution, so a spec needs no
gradient path -- arbitrary (even non-JAX, via a future callback tier) appliers stay compatible
with differentiable solves. A user spec is any object with ``materialize(ctx)`` or a bare
``ctx -> (v -> M^{-1} v)`` callable::

    def my_precond(ctx):
        inv = 1.0 / ctx.diag()
        return lambda v: inv * v

    fem.solve(linear=jno.solve.cg(), precond=my_precond)

Composition: :func:`block_diag` / :func:`triangular` build block preconditioners over the
per-field DOF blocks (``fem.blocks`` -- or, on a system reduced by periodic ties / slip / hanging nodes,
the per-field blocks of the reduced ``P^T A P`` the solve runs on); :func:`form` assembles auxiliary weak-form operators
("preconditioners as weak forms"); :func:`inner` turns any ``jno.solve`` solver into an
(inexact) ``M^{-1}`` application.
"""

from __future__ import annotations

import functools
import inspect
import itertools
import logging

import jax
import jax.numpy as jnp
import numpy as np

from .utils.sets import unique_values
from .utils.solver.solver_api import (  # noqa: F401  (PrecondContext re-exported for user specs)
    PrecondApplier,
    PrecondContext,
    materialize_precond,
)

__all__ = [
    "PrecondContext",
    "jacobi",
    "fdm_schwarz",
    "pmg",
    "chebyshev",
    "form",
    "inner",
    "block_diag",
    "triangular",
    "lsc",
    "pcd",
    "saddle",
    "amg",
    "hypre",
    "ilu",
    "jaxamg",
    "ams",
    "real_equivalent",
    "gmg",
    "nystrom",
    "fsai",
    "schwarz",
    "coarse",
    "spectral",
]


def _reusing(spec, reuse):
    """``spec`` kept across solves as ``reuse`` says: ``False`` (rebuilt every solve), ``True`` (built on the
    first solve, then frozen), or an ``int k >= 1`` (rebuilt every k-th solve)."""
    if reuse is False or reuse is None:
        return spec
    if reuse is True:
        return _Cached(spec, False)
    if isinstance(reuse, (int, np.integer)) and not isinstance(reuse, bool) and int(reuse) >= 1:
        if getattr(spec, "_can_follow", False):
            # a space computed from the operator (GenEO) is RECOMPUTED on the cadence by the spec itself, inside a
            # compiled loop too: its structure is static, only its values move (see `_follow_space`)
            spec._follow = int(reuse)
            return spec
        return _Cached(spec, int(reuse))
    raise ValueError(
        f"jno.precond: reuse={reuse!r} means nothing here. Use reuse=False (rebuild the setup every solve, the "
        "default), reuse=True (build it on the first solve and keep it), or reuse=k, a whole number >= 1 "
        "(rebuild it every k-th solve)."
    )


_REUSE_DOC = """

    reuse:
        Keep what the setup built across solves -- the keyword ``jno.solve.lu`` and ``jno.solve.newton`` use
        for a factorization and a tangent. ``False`` (default) rebuilds it every solve; ``True`` builds it on
        the first solve and keeps it, so pass the SAME spec object to every solve; ``k`` (an int) rebuilds it
        every k-th solve. A kept setup only changes the iteration count, never the answer.
"""


def _reusable(fn):
    """Give a preconditioner constructor the keyword-only ``reuse=`` argument (see :func:`_reusing`)."""

    @functools.wraps(fn)
    def wrapper(*args, reuse=False, **kwargs):
        return _reusing(fn(*args, **kwargs), reuse)

    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    at = next((i for i, q in enumerate(params) if q.kind is inspect.Parameter.VAR_KEYWORD), len(params))
    params.insert(at, inspect.Parameter("reuse", inspect.Parameter.KEYWORD_ONLY, default=False, annotation="bool | int"))
    wrapper.__signature__ = sig.replace(parameters=params)
    wrapper.__doc__ = (fn.__doc__ or "").rstrip() + _REUSE_DOC
    return wrapper


class _Spec:
    """Base for ``jno.precond.*`` specs.

    ``complex_ok`` declares that a spec can be applied to a **complex** operator directly. It is read
    where a consumer would otherwise have to reformulate: AMS splits each complex auxiliary into the
    real-equivalent 2n block ``[[Re,-Im],[Im,Re]]`` because AmgX-style multigrid is real-only, and that
    block is skew-dominated by construction (measured ‖A-Aᵀ‖/‖A‖ = 2.0), which destroys algebraic
    multigrid — smoothed aggregation diverged to 1e+20 on it. The underlying complex operator is
    complex-SYMMETRIC (8e-17), where the same solver converges in 5-7 iterations. So a complex-capable
    aux must be able to say so and skip the reformulation.

    Two class-level declarations decide whether a spec can ride the *compiled* slot path (see
    :func:`jno.utils.solver.solver_api.compose_linear_solve_fn`); both default to the conservative
    answer, so a new preconditioner is correct-but-eager until it says otherwise.

    ``traceable`` — can :meth:`materialize` run **inside** a trace? That means building the applier
    from the traced operator alone: no scipy/pyamg assembly, no Python branching on values, and no
    use of ``ctx.fem`` (the compiled path has no concrete FEM to offer). Jacobi qualifies because it
    reads the diagonal and nothing else; ``amg``/``ams``/``form`` assemble host-side, and Chebyshev
    branches on measured spectrum bounds.

    ``key`` — the spec's value identity, for the same reason :class:`LinearSolver` has one: the
    compiled path passes the spec to ``jax.jit`` as a static argument, and identity hashing would
    recompile on every call. ``None`` means identity, which keeps the spec off the compiled path.
    """

    traceable = False
    key = None
    complex_ok = False  # conservative: a consumer reformulates unless the spec says it takes complex
    #: Does :meth:`materialize` run a HOST-side setup that needs a CONCRETE matrix (pyamg, scipy, PETSc)?
    #: Narrower than ``not traceable``: a ``form``/``lsc``/``chebyshev`` is not traceable, yet materializes
    #: inside a traced Newton loop from what it assembled eagerly. A spec that says True cannot, and a steady
    #: nonlinear solve builds it once, eagerly, from the tangent at the initial guess
    #: (``solver_api._freeze_precond_for_newton``). Containers answer for their children.
    host_setup = False
    #: Build and apply in single precision (see :func:`_materialize_in_float32`). Set by every constructor's
    #: ``float32=`` flag; part of the spec's value identity, so a float32 and a float64 spec never share a
    #: compiled program.
    float32 = False

    def __init_subclass__(cls, **kwargs):
        # Every spec's `materialize` honours `float32`, whichever path calls it -- fem.solve's slots, a
        # composite spec materialising its children, `reuse=`, a march freezing it -- because the
        # precision is applied here, around the subclass's own method, rather than at each call site.
        super().__init_subclass__(**kwargs)
        own = cls.__dict__.get("materialize")
        if own is not None and not getattr(own, "_precision_aware", False):

            def materialize(self, ctx, _own=own):
                if not getattr(self, "float32", False):
                    return _own(self, ctx)
                return _materialize_in_float32(self, _own, ctx)

            materialize._precision_aware = True
            materialize.__doc__ = own.__doc__
            cls.materialize = materialize

    def __eq__(self, other):
        if self.key is None or not isinstance(other, _Spec) or other.key is None:
            return self is other
        return (self.key, self.float32) == (other.key, other.float32)

    def __hash__(self):
        return id(self) if self.key is None else hash((self.key, self.float32))

    # -- an algebra over preconditioners ----------------------------------------------------------
    # A materialized spec IS a linear map `v -> M^-1 v`, so the classical Schur approximations are
    # arithmetic on specs rather than a menu of built-ins. `Mp + Ap` is Cahouet-Chabard; `Ap @ Fp @ Mp`
    # with `Fp = form(..., inner=False)` is PCD (Kay, Loghin & Wathen, *SIAM J. Sci. Comput.* 24
    # (2002) 237). Neither needs a `schur=` argument, and both read like the paper.
    def __add__(self, other):
        """``M v = M1 v + M2 v`` -- two approximations applied in parallel and summed."""
        return _Sum(self, other) if isinstance(other, _Spec) else NotImplemented

    def __matmul__(self, other):
        """``M v = M1(M2 v)`` -- applied right to left, as the operator product reads."""
        return _Product(self, other) if isinstance(other, _Spec) else NotImplemented

    def __rshift__(self, other):
        """``M1 >> M2`` -- multiplicative: ``z = M1 r``, then ``z += M2 (r - A z)``. With a coarse space
        ``Q = jno.precond.coarse(Z)``, ``M >> Q`` is A-DEF2 deflation and ``Q >> M >> Q`` is BNN."""
        return _Then(self, other) if isinstance(other, _Spec) else NotImplemented


def _low_precision(dtype):
    """float64 -> float32, complex128 -> complex64; anything already single stays."""
    return jnp.complex64 if jnp.issubdtype(dtype, jnp.complexfloating) else jnp.float32


def _materialize_in_float32(spec, materialize, ctx):
    """Build ``spec`` against a single-precision copy of the operator and apply it in single precision.

    A preconditioner changes how fast a Krylov solve converges, never what it converges to: the solve, its
    residual and its convergence test stay in the working (double) precision, and only ``v -> M^-1 v`` runs
    in single. That halves the bytes of every product inside the preconditioner -- a Jacobi scale, the
    V-cycle's SpMVs, an FSAI factor -- and on a GPU whose float64 rate is a fraction of its float32 rate
    (1/64 on consumer cards) it also speeds up the arithmetic. The applier casts ``v`` down and the result
    back up, and keeps a structural transpose if the spec built one.
    """
    op = ctx.A
    hi = getattr(op.bcoo, "dtype", None)
    lo = _low_precision(hi) if hi is not None else jnp.float32
    lo_ctx = ctx._on(op.astype(lo), getattr(ctx, "_grid", None))  # same space (and reduction) as `op`
    M = materialize(spec, lo_ctx)

    def cast(f):
        return lambda v: jnp.asarray(f(jnp.asarray(v).astype(_low_precision(jnp.asarray(v).dtype)))).astype(
            jnp.asarray(v).dtype
        )

    t = getattr(M, "_t", None)
    return PrecondApplier(cast(M), cast(t) if t is not None else None, low_precision=True)


def _precision(spec, float32):
    """Set a spec's precision flag (every constructor's ``float32=``) and return it."""
    if not isinstance(float32, bool):
        raise TypeError(f"float32={float32!r}: must be True or False.")
    spec.float32 = float32
    return spec


class _Combination(_Spec):
    """Shared plumbing for :class:`_Sum` / :class:`_Product`: both prepare and materialize every
    operand against the SAME context, and differ only in how the appliers are combined.

    A combination is a spec like any other, so it answers every declaration from its children: it is
    ``traceable`` (and compiles) when all of them are, its value ``key`` is built from theirs (with their
    precision, which a child's own key leaves out), it distributes itself when all of them do, and its
    applier is single-precision or non-symmetric when one of theirs is. ``children`` is what the spec-tree
    walkers in :mod:`~jno.utils.solver.solver_api` descend through, so a hook on a child (``refresh_from``,
    a built state, a ``reuse=k`` cadence) is reached exactly once, by the walk -- the combination forwards
    none of them itself."""

    _OP = "?"

    def __init__(self, left, right):
        for side in (left, right):
            if not isinstance(side, _Spec):
                raise TypeError(f"jno.precond: cannot combine a preconditioner spec with {type(side).__name__}.")
        self.left, self.right = left, right

    @property
    def children(self):
        return (self.left, self.right)

    def _rebuilt(self, children):
        """The same combination over other children (the walkers' ``_uncached``)."""
        return _precision(type(self)(*children), self.float32)

    @property
    def host_setup(self):
        return any(bool(getattr(c, "host_setup", False)) for c in self.children)

    @property
    def traceable(self):
        return all(bool(getattr(c, "traceable", False)) for c in self.children)

    @property
    def key(self):
        keys = tuple((getattr(c, "key", None), bool(getattr(c, "float32", False))) for c in self.children)
        return None if any(k is None for k, _ in keys) else (type(self), keys)

    @property
    def shardable(self):
        return all(bool(getattr(c, "shardable", False)) for c in self.children)

    @property
    def complex_ok(self):
        return all(bool(getattr(c, "complex_ok", False)) for c in self.children)

    def prepare(self, fem):
        for side in self.children:
            if hasattr(side, "prepare"):
                side.prepare(fem)

    @property
    def refresh_from(self):
        """Forward the Picard lag to every child that has one -- ``None`` when none does, so a combination
        of plain specs still reads as holding no solution-dependent state (``precond_compiles``).

        Without this a solution-dependent factor inside a composition -- ``form(<callable>)``, or a
        ``pcd()`` whose F_p tracks the iterate -- would be prepared once and then never updated. Inside
        ``fem.solve`` the hooks are fired on the leaves by :func:`~jno.utils.solver.solver_api.refresh_hooks`,
        once each; this property serves a direct call on the composition."""
        from .utils.solver.solver_api import _is_leaf, _iter_specs

        hooks = [s.refresh_from for s in _iter_specs(self) if _is_leaf(s) and getattr(s, "refresh_from", None)]
        if not hooks:
            return None

        def refresh(sol, fem):
            for hook in hooks:
                hook(sol, fem)

        return refresh

    def _appliers(self, ctx: PrecondContext):
        from .utils.solver.solver_api import materialize_precond

        return tuple(materialize_precond(c, ctx) for c in self.children)

    @staticmethod
    def _combined(fwd, t, appliers, *, nonsymmetric=False):
        """The combined applier, single-precision or non-symmetric when any child's is."""
        out = PrecondApplier(fwd, t, low_precision=any(getattr(a, "low_precision", False) for a in appliers))
        out.nonsymmetric = nonsymmetric or any(getattr(a, "nonsymmetric", False) for a in appliers)
        return out

    def __repr__(self):
        return "(" + f" {self._OP} ".join(map(repr, self.children)) + ")"


class _Sum(_Combination):
    """``M^-1 v = M1^-1 v + M2^-1 v``; see :meth:`_Spec.__add__`."""

    _OP = "+"

    def materialize(self, ctx: PrecondContext):
        a, b = self._appliers(ctx)
        at, bt = _applier_transpose(a), _applier_transpose(b)
        return self._combined(lambda v: a(v) + b(v), lambda v: at(v) + bt(v), (a, b))


class _Product(_Combination):
    """``M^-1 v = M1^-1 (M2^-1 v)``; see :meth:`_Spec.__matmul__`.

    The transpose REVERSES the order -- ``(AB)^T = B^T A^T`` -- which is the whole reason this is a
    spec and not a lambda: the reverse pass of a differentiable solve preconditions ``A^T`` and would
    otherwise run almost unpreconditioned.

    Note the product of two symmetric factors is **not** symmetric, so the applier says so
    (``nonsymmetric``): ``jno.solve.cg`` then runs flexible CG, which tolerates it, and ``minres`` (which
    needs a symmetric positive-definite preconditioner) is still the wrong choice -- use ``gmres``/``fgmres``.
    """

    _OP = "@"

    def materialize(self, ctx: PrecondContext):
        a, b = self._appliers(ctx)
        at, bt = _applier_transpose(a), _applier_transpose(b)
        return self._combined(lambda v: a(b(v)), lambda v: bt(at(v)), (a, b), nonsymmetric=True)


class _Then(_Combination):
    """``M1 >> M2 >> ...``: each correction applied in turn to the residual the previous ones left.

    ``z = M1 r``, then ``z += M2 (r - A z)``, and so on -- multiplicative subspace correction, whose
    error propagator is the product ``I - B A = ... (I - M2 A)(I - M1 A)`` (Xu, *SIAM Rev.* 34 (1992),
    Sec. 3). It is how a coarse space and a smoother combine: with ``Q = jno.precond.coarse(Z)``,
    ``Q >> M`` is A-DEF1, ``M >> Q`` A-DEF2 and ``Q >> M >> Q`` BNN (Tang, Nabben, Vuik & Erlangga,
    *J. Sci. Comput.* 39 (2009) 340), and two-level Schwarz is ``Q >> schwarz(coarse=False) >> Q``.
    Unlike ``@`` it re-applies the operator to the residual between the factors (one product per ``>>``).

    A chain is kept flat (``a >> b >> c`` has three children). A child that appears more than once
    (``Q >> M >> Q``) is materialized once. The transpose is the reversed chain of the children's
    transposes on ``A^T``. The applier is symmetric (for a symmetric ``A``) when the chain reads the same
    both ways and every child is symmetric -- BNN is, A-DEF1/A-DEF2 are not, and say so (``nonsymmetric``),
    which switches ``jno.solve.cg`` to flexible CG. That copes with a small asymmetry, not with A-DEF's:
    drive A-DEF with ``gmres``/``fgmres`` and use BNN under ``cg`` (see :func:`coarse`).
    """

    _OP = ">>"

    def __init__(self, *chain):
        flat = []
        for c in chain:
            if not isinstance(c, _Spec):
                raise TypeError(f"jno.precond: cannot combine a preconditioner spec with {type(c).__name__}.")
            same_precision = not c.float32  # a float32 sub-chain keeps its own precision, so it stays one child
            flat.extend(c.chain if isinstance(c, _Then) and same_precision else (c,))
        self.chain = tuple(flat)

    @property
    def children(self):
        return self.chain

    def materialize(self, ctx: PrecondContext):
        from .utils.solver.solver_api import materialize_precond

        built = {}
        for c in self.chain:
            if id(c) not in built:
                built[id(c)] = materialize_precond(c, ctx)
        aps = [built[id(c)] for c in self.chain]
        ats = [_applier_transpose(a) for a in aps]
        A = ctx.A

        def fwd(r):
            z = aps[0](r)
            for a in aps[1:]:
                z = z + a(r - A.mv(z))
            return z

        def t(r):
            At = A.T
            z = ats[-1](r)
            for a in reversed(ats[:-1]):
                z = z + a(r - At.mv(z))
            return z

        palindrome = all(x is y for x, y in zip(self.chain, reversed(self.chain)))
        symmetric = palindrome and all(
            getattr(a, "_t", None) is None and not getattr(a, "nonsymmetric", False) for a in aps
        )
        return self._combined(fwd, None if symmetric else t, aps, nonsymmetric=not symmetric)


def _dense_mv(op, v):
    """``op @ v`` as a dense vector. The transposed matvec of a sparse operator is ``v @ A``, which
    stays inside the sparse dispatch; a preconditioner application must hand back a plain array."""
    out = op @ v
    return out.todense() if hasattr(out, "todense") else jnp.asarray(out)


def _applier_transpose(applier):
    """``applier.T`` when it carries one, else the applier itself (a bare callable is reused, which is
    what every other consumer already does -- correct, just weaker on a non-symmetric factor)."""
    return applier.T if isinstance(applier, PrecondApplier) else applier


class _Jacobi(_Spec):
    """Spec for the diagonal (Jacobi) preconditioner; see :func:`jacobi`."""

    traceable = True  # the diagonal comes off the traced operator; nothing is assembled host-side
    key = ("jacobi",)  # no parameters, so every jacobi() is the same preconditioner
    complex_ok = True  # a diagonal scaling is dtype-agnostic

    def materialize(self, ctx: PrecondContext):
        d = ctx.diag()
        safe = jnp.where(jnp.abs(d) > 1e-30, d, 1.0)  # zero diagonals (saddle blocks) left unscaled
        inv = 1.0 / safe
        return PrecondApplier(lambda v: inv * v)  # diagonal => symmetric => M^T == M

    def __repr__(self):
        return "jno.precond.jacobi()"


def _sem_data(ctx, who):
    """The spectral-element preconditioners' data of ``ctx.A`` at its state (``sem_precond.SemData``)."""
    fn = getattr(ctx.A, "sem_fn", None)
    if fn is None:
        raise ValueError(
            f"{who} preconditions an operator of jno.fem(..., matrix_free=True) on one Q_k field (k >= 3, "
            "quadrilaterals or hexahedra); this operator is not one. Use jno.precond.jacobi(), or build the "
            "problem with matrix_free=True."
        )
    return fn()


def _sem_levels(spec, ctx, data):
    """The frozen AMG hierarchy of the coarse operator (``None``: it is solved densely), kept on the spec per
    problem. Built from concrete data: here when ``data`` is concrete (a linear form), else by :func:`_sem_prepare`
    before the solve is traced (a Newton solve, whose iterate is a tracer)."""
    from .utils.solver.sem_precond import DENSE_COARSE_MAX, coarse_levels

    if data.st.n_coarse <= DENSE_COARSE_MAX:
        return None
    # Kept on the problem's own structure, not on the spec: `fem.solve(precond=jno.precond.pmg())` builds a new spec
    # per call, and rebuilding the hierarchy each time cost 1.2 s of a 1.7 s solve (Q3, 551k DOFs, 21952 vertices).
    levels = data.st.cache.get("amg_levels")
    if levels is None:
        if isinstance(data.coarse_data, jax.core.Tracer):
            raise TypeError(
                f"{spec!r}: the coarse operator ({data.st.n_coarse} unknowns) needs an AMG hierarchy built from a "
                "concrete state, and this solve is traced without one. Solve through fem.solve(precond=...), which "
                "builds it first."
            )
        levels = data.st.cache["amg_levels"] = coarse_levels(data)
    return levels


def _sem_prepare(spec, fem):
    """Before a solve is traced: the AMG hierarchy of a large coarse operator, from the problem's reference state,
    once per problem (kept on its structure, see :func:`_sem_levels`)."""
    from .utils.solver.sem_precond import DENSE_COARSE_MAX, coarse_levels

    op = getattr(fem, "_op", None)
    holder = op[0] if isinstance(op, tuple) and op else op
    statics = getattr(holder, "sem_statics", None)
    ref = getattr(holder, "jacobian_sem_ref", None) or getattr(holder, "sem_fn", None)
    if statics is None or ref is None:
        return
    st = statics()
    if st.n_coarse <= DENSE_COARSE_MAX or st.cache.get("amg_levels") is not None:
        return
    st.cache["amg_levels"] = coarse_levels(ref())


class _FDMSchwarz(_Spec):
    """Spec for the element fast-diagonalisation Schwarz preconditioner; see :func:`fdm_schwarz`."""

    # Built from the operator it is handed, inside the trace (a Newton step's iterate): the one host step, the AMG
    # hierarchy of a large coarse operator, reads a concrete reference state the operator offers. So a solve
    # holding it compiles once and is reused (`precond_compiles`).
    traceable = True

    def __init__(self, coarse):
        self.coarse = bool(coarse)
        self.key = ("fdm_schwarz", self.coarse)

    def prepare(self, fem):
        if self.coarse:
            _sem_prepare(self, fem)

    def materialize(self, ctx: PrecondContext):
        from .utils.solver.sem_precond import coarse_correction

        data = _sem_data(ctx, "jno.precond.fdm_schwarz()")
        if not self.coarse:
            return PrecondApplier(data.schwarz)
        corr = coarse_correction(data, _sem_levels(self, ctx, data))
        return PrecondApplier(lambda r: data.schwarz(r) + corr(r))  # both symmetric: so is the sum

    def __repr__(self):
        return f"jno.precond.fdm_schwarz(coarse={self.coarse})"


class _PMG(_Spec):
    """Spec for the two-level p-multigrid V-cycle; see :func:`pmg`."""

    traceable = True  # as `_FDMSchwarz`

    def __init__(self, smoother, degree, lmin_ratio, bound_iters, safety):
        if smoother not in ("schwarz", "jacobi"):
            raise ValueError(f"jno.precond.pmg(smoother={smoother!r}): use 'schwarz' or 'jacobi'.")
        if int(degree) < 1:
            raise ValueError(f"jno.precond.pmg(degree={degree!r}): the smoothing polynomial needs degree >= 1.")
        self.smoother, self.degree = smoother, int(degree)
        self.lmin_ratio, self.bound_iters, self.safety = float(lmin_ratio), int(bound_iters), float(safety)
        self.key = ("pmg", self.smoother, self.degree, self.lmin_ratio, self.bound_iters, self.safety)

    def prepare(self, fem):
        _sem_prepare(self, fem)

    def materialize(self, ctx: PrecondContext):
        from .utils.solver.krylov import chebyshev_apply, power_iteration_bound
        from .utils.solver.sem_precond import coarse_correction

        data = _sem_data(ctx, "jno.precond.pmg()")
        mv = ctx.A.mv
        n = int(ctx.A.shape[0])
        if self.smoother == "schwarz":
            M = data.schwarz
        else:
            d = ctx.diag()
            inv = 1.0 / jnp.where(jnp.abs(d) > 1e-30, d, 1.0)
            M = lambda v: inv * v  # noqa: E731
        hi = self.safety * power_iteration_bound(mv, n, dtype=data.mask.dtype, iters=self.bound_iters, M=M)
        lo = self.lmin_ratio * hi
        corr = coarse_correction(data, _sem_levels(self, ctx, data))
        deg = self.degree

        def smooth(r):
            return chebyshev_apply(mv, r, lmin=lo, lmax=hi, degree=deg, M=M)

        def vcycle(r):
            x = smooth(r)
            x = x + corr(r - mv(x))
            return x + smooth(r - mv(x))

        return PrecondApplier(vcycle)  # the same polynomial before and after a Galerkin correction: symmetric

    def __repr__(self):
        return f"jno.precond.pmg(smoother={self.smoother!r}, degree={self.degree})"


class _RealEquivalent(_Spec):
    """Spec for preconditioning the fused real-equivalent block; see :func:`real_equivalent`."""

    # Deliberately NOT complex_native: this spec WANTS the fused 2n form, because its whole purpose is
    # to hand a REAL operator to a real inner solver. Declaring complex-native would route the solve to
    # the complex n-sized operator and defeat it.
    complex_ok = False

    def __init__(self, inner):
        self.inner = inner

    @property
    def host_setup(self):
        return bool(getattr(self.inner, "host_setup", False))

    def prepare(self, fem):
        # Deliberately does NOT forward to the inner spec. `prepare` is where a spec may eagerly
        # freeze itself against `fem`'s own operator -- and this spec exists precisely because that
        # operator is the WRONG one for the inner: the inner is handed K + M, assembled below. AMS
        # froze complex auxiliaries here and then used them against a real K + M, which still
        # converged (a preconditioner need not be exact) while quietly preconditioning the wrong
        # matrix and casting complex aux solutions down to the real right-hand side -- 960
        # "discards the imaginary part" warnings on one solve. The inner materialises from K + M
        # instead, which is the operator it will actually be applied to.
        return None

    def materialize(self, ctx: PrecondContext):
        from .utils.solver.solver_api import LinearOperator, _slice_bcoo, materialize_precond

        A = ctx.A
        n2 = int(A.shape[0])
        if A.bcoo is None:
            raise ValueError(
                "jno.precond.real_equivalent needs an ASSEMBLED (sparse) operator: it reads the K and M "
                "blocks off the fused real-equivalent system. It cannot run on a matrix-free operator."
            )
        if n2 % 2:
            raise ValueError(
                f"jno.precond.real_equivalent expects the fused real-equivalent block, whose size is "
                f"EVEN (2n for a complex n-sized system); got {n2}. Use it on a complex problem."
            )
        n = n2 // 2
        top, bot = slice(0, n), slice(n, n2)
        # The fused form is [[K, -M], [M, K]] over [x_r; x_i], so K is the (0,0) block and the (0,1)
        # block is -M. K + M -- real, and definite whenever K is and M >= 0 -- is the inner operator
        # the Axelsson/Kucherov and Benzi/Bertaccini families are built around, and the reason this is
        # worth doing at all: a REAL inner solver applies unchanged, so a real-only GPU multigrid works
        # on a complex problem.
        K = _slice_bcoo(A.bcoo, top, top)
        negM = _slice_bcoo(A.bcoo, top, bot)
        if K is None or negM is None:
            raise ValueError("jno.precond.real_equivalent: could not take the K / M blocks of the operator.")
        KM = LinearOperator((K - negM).sum_duplicates())

        inner = materialize_precond(self.inner, PrecondContext(KM, ctx.fem))
        inner_T = getattr(inner, "T", inner)

        def _apply(fn):
            def go(v):
                return jnp.concatenate([fn(v[:n]), fn(v[n:])])

            return go

        return PrecondApplier(_apply(inner), _apply(inner_T))

    def __repr__(self):
        return f"jno.precond.real_equivalent({self.inner!r})"


class _GMG(_Spec):
    """Spec for the multigrid V-cycle preconditioner; see :func:`gmg`."""

    def __init__(self, n_pre, n_post, omega, min_size):
        for name, value in (("omega", omega), ("min_size", min_size)):
            if value is not None:
                raise ValueError(
                    f"jno.precond.gmg({name}=...): the V-cycle is built from the operator's own stencil now. "
                    "Its smoother is ℓ¹-Jacobi, which has no damping parameter, and it coarsens every grid to "
                    "its dense coarsest level whatever the cell counts, so neither omega nor min_size applies. "
                    "Use n_pre=/n_post= to change the smoothing sweeps."
                )
        self.n_pre, self.n_post = n_pre, n_post
        # value identity, so two equal `gmg()` specs share a cached solve (not `traceable`, so this does not put
        # it on the compiled slot path; see `_compilable`)
        self.key = ("gmg", n_pre, n_post)

    def materialize(self, ctx: PrecondContext):
        grid = ctx.grid
        if grid is None:
            raise ValueError(
                "jno.precond.gmg() needs a structured grid — build the domain with "
                "shape.rect(...).structured() / shape.box(...).structured(). This operator has "
                "no grid descriptor, so there is no coarsening hierarchy to build."
            )
        from .utils.solver.lattice_mg import build

        shape = tuple(int(n) for n in grid["shape"])
        if ctx.A is None or getattr(ctx.A, "mv", None) is None:
            raise ValueError("jno.precond.gmg(): this operator offers no matvec to read its stencil from.")
        n = int(ctx.A.shape[0])
        nodes = int(np.prod(shape))
        if n % nodes:
            raise ValueError(
                f"jno.precond.gmg(): the operator has {n} rows, which is not a whole number of fields on this "
                f"{'x'.join(map(str, shape))} grid ({nodes} nodes). It is not a lattice operator."
            )
        vcycle, n_levels = build(
            ctx.A.mv,
            shape,
            nf=n // nodes,
            periodic=tuple(grid.get("periodic") or ()),
            n_pre=self.n_pre,
            n_post=self.n_post,
        )
        return PrecondApplier(vcycle)  # Galerkin + matching pre/post smoothing: symmetric where A is

    def __repr__(self):
        return "jno.precond.gmg()"


class _Nystrom(_Spec):
    """Spec for the randomized-Nyström low-rank preconditioner; see :func:`nystrom`."""

    def __init__(self, rank, mu, seed):
        self.rank, self.mu, self.seed = rank, mu, seed

    def materialize(self, ctx: PrecondContext):
        import jax

        from .utils.solver.krylov import nystrom_apply, nystrom_sketch

        if ctx.A.shape is None:
            raise TypeError(
                "jno.precond.nystrom needs to know the operator size — this is a matvec-only "
                "operator with no shape. Wrap it with a shape, or use jno.precond.jacobi()."
            )
        n = int(ctx.A.shape[0])
        if self.rank >= n:
            raise ValueError(
                f"jno.precond.nystrom(rank={self.rank}) on an n={n} operator: the rank must be smaller "
                "than the system (a rank-n sketch costs n matvecs, i.e. more than a direct solve). "
                "Use a rank well below n — the point is to capture only the top of the spectrum."
            )
        U, lam = nystrom_sketch(ctx.A.mv, n, rank=self.rank, key=jax.random.PRNGKey(self.seed))
        # mu defaults to the smallest captured eigenvalue: the spectrum below the sketch is left
        # untouched (identity), so scaling by lam_min matches the two parts continuously.
        mu = self.mu if self.mu is not None else jnp.maximum(lam[-1], 1e-12)
        apply = nystrom_apply(U, lam, mu)
        return PrecondApplier(apply)  # U diag U^T + (I - U U^T) is symmetric => M^T == M

    def __repr__(self):
        return f"jno.precond.nystrom(rank={self.rank})"


class _Chebyshev(_Spec):
    """Spec for the fixed-degree Chebyshev polynomial preconditioner; see :func:`chebyshev`."""

    def __init__(self, degree, lmin, lmax, lmin_ratio, safety, bound_iters):
        self.degree = degree
        self.lmin, self.lmax = lmin, lmax
        self.lmin_ratio, self.safety, self.bound_iters = lmin_ratio, safety, bound_iters

    def materialize(self, ctx: PrecondContext):
        from .utils.solver.krylov import chebyshev_apply, spectrum_bounds

        if ctx.A.shape is None and self.lmax is None:
            raise TypeError(
                "jno.precond.chebyshev on a matvec-only operator needs explicit spectrum bounds "
                "(lmin=, lmax=) — there is no assembled matrix to estimate them from."
            )
        # Lanczos measures BOTH ends; power iteration + lmin_ratio is the fallback. See
        # `spectrum_bounds` for why a fabricated lmin can make the polynomial amplify.
        lo, hi = spectrum_bounds(
            ctx.A.mv,
            None if ctx.A.shape is None else ctx.A.shape[0],
            iters=self.bound_iters,
            lmin=self.lmin,
            lmax=self.lmax,
            safety=self.safety,
            lmin_ratio=self.lmin_ratio,
        )
        # A^T shares the spectrum of A, so the same [lo, hi] bounds the transpose recurrence.
        return PrecondApplier(
            lambda v: chebyshev_apply(ctx.A.mv, v, lmin=lo, lmax=hi, degree=self.degree),
            lambda v: chebyshev_apply(ctx.A.T.mv, v, lmin=lo, lmax=hi, degree=self.degree),
        )

    def __repr__(self):
        return f"jno.precond.chebyshev(degree={self.degree})"


class _Hypre(_Spec):
    """Spec for a hypre preconditioner reached through PETSc; see :func:`hypre`."""

    traceable = False  # PETSc assembles on the host from a concrete matrix
    host_setup = True
    complex_ok = False  # hypre's AMS/BoomerAMG are real-only

    def __init__(self, kind, options):
        self.kind = str(kind)
        options = dict(options)
        # the sigma = 0 machinery of AMS: these are not PETSc option-database keys
        self.interior_nodes = options.pop("interior_nodes", None)
        self.zero_beta = bool(options.pop("zero_beta", False))
        self.options = options

    def materialize(self, ctx: PrecondContext):
        import numpy as np
        import scipy.sparse as sp

        from .utils.solver.amg import _to_scipy_csr

        try:
            import petsc4py

            petsc4py.init([])
            from petsc4py import PETSc
        except Exception as e:  # noqa: BLE001
            raise ImportError(
                "jno.precond.hypre needs petsc4py built with hypre. `pip install petsc4py`, then "
                f"check `PETSc.PC().setType('hypre')` succeeds. Import failed with: {e}"
            ) from e

        A = ctx.A
        if A.bcoo is None:
            raise ValueError(
                "jno.precond.hypre needs an ASSEMBLED (sparse) operator — PETSc builds its "
                "preconditioner from the matrix entries. It cannot run on a matrix-free operator."
            )
        csr = _to_scipy_csr(A.bcoo).tocsr()
        if np.iscomplexobj(csr.data):
            raise ValueError(
                "jno.precond.hypre: hypre's AMS and BoomerAMG are REAL-only, but this operator is "
                "complex. Wrap it: jno.precond.real_equivalent(jno.precond.hypre(...)), which hands "
                "the inner the real K + M block."
            )
        n = csr.shape[0]
        mat = PETSc.Mat().createAIJ(size=csr.shape, csr=(csr.indptr, csr.indices, csr.data))

        pc = PETSc.PC().create()
        pc.setOperators(mat)
        pc.setType("hypre")
        pc.setHYPREType(self.kind)
        _hypre_high_order = False
        if self.kind == "ams":
            # AMS needs the H(curl) structure: the discrete gradient and the node coordinates. jNO
            # already builds the gradient for its own AMS, from the same topology.
            fem = ctx.fem
            if fem is None:
                raise TypeError(
                    "jno.precond.hypre(kind='ams') needs the owning FEM to read the N1E edge "
                    "topology — use it via fem.solve(precond=...), not on a bare operator."
                )
            from .utils.solver.ams import discrete_gradient

            G = discrete_gradient(fem.domain._fem_nonnodal_topology)
            gi, gd = np.asarray(G.indices), np.asarray(G.data)
            Gs = sp.csr_matrix((gd, (gi[:, 0], gi[:, 1])), shape=tuple(int(x) for x in G.shape))
            if Gs.shape[0] != n:
                raise ValueError(
                    f"jno.precond.hypre(kind='ams'): the operator is {n} x {n} but the edge "
                    f"(H(curl)) space has {Gs.shape[0]} DOFs, so this is a MIXED system and AMS "
                    "cannot tell which block is its own. Put it in a block preconditioner that names "
                    "the field: jno.precond.triangular((u, jno.precond.hypre(kind='ams')), (p, ...))."
                )
            pc.setHYPREDiscreteGradient(PETSc.Mat().createAIJ(size=Gs.shape, csr=(Gs.indptr, Gs.indices, Gs.data)))
            _topo = fem.domain._fem_nonnodal_topology
            if _topo.get("lowest_order_n1e", True):
                pts = np.ascontiguousarray(np.asarray(fem.domain.mesh.points)[:, :3], dtype=np.float64)
                pc.setCoordinates(pts)
            else:
                # Degree k: G maps P_m (not the vertices) into the edge space, so vertex coordinates no
                # longer describe the auxiliary space. hypre takes the vector interpolation Π instead
                # (HYPRE_AMSSetInterpolations), node-interleaved, column 3j + a <- component a of node j.
                # ONLY the full Π: petsc4py 3.25 corrupts the heap when handed the per-component list
                # (measured: `malloc(): invalid size` inside setHYPRESetInterpolations), and the
                # component-wise cycles (cycle_type >= 10, PETSc's default 13) need exactly those, so
                # they crash in hypre_AMSSetup. The full-Π cycle (cycle_type 1) is therefore the default
                # here; an explicit cycle_type option still wins.
                from .utils.solver.ams import nodal_vector_interpolation

                def _petsc(M):
                    mi, md = np.asarray(M.indices), np.asarray(M.data)
                    Ms = sp.csr_matrix((md, (mi[:, 0], mi[:, 1])), shape=tuple(int(x) for x in M.shape))
                    return Ms, PETSc.Mat().createAIJ(size=Ms.shape, csr=(Ms.indptr, Ms.indices, Ms.data))

                blocks = [_petsc(P) for P in nodal_vector_interpolation(_topo)]
                dim = len(blocks)
                full = sp.hstack([b_[0] for b_ in blocks]).tocsc()
                nL = blocks[0][0].shape[1]
                inter = np.arange(dim * nL).reshape(dim, nL).T.reshape(-1)  # column 3j + a <- block a, node j
                full = full[:, inter].tocsr()
                full_m = PETSc.Mat().createAIJ(size=full.shape, csr=(full.indptr, full.indices, full.data))
                pc.setHYPRESetInterpolations(dim, None, None, full_m, None)
                _hypre_high_order = True
            if self.zero_beta:
                # the operator has NO mass where sigma = 0 (curl-curl only there): tell AMS the
                # beta-Poisson problem is zero, so it does not build a mass-weighted gradient correction
                pc.setHYPRESetBetaPoissonMatrix(None)
            if self.interior_nodes is not None:
                m_ = self.interior_nodes(fem) if callable(self.interior_nodes) else self.interior_nodes
                m_ = np.asarray(m_, dtype=np.float64).reshape(-1)
                if m_.size != Gs.shape[1]:
                    raise ValueError(
                        f"jno.precond.hypre(interior_nodes=...): {m_.size} entries, but the nodal (gradient) "
                        f"space has {Gs.shape[1]} -- one entry per column of the discrete gradient G, "
                        "1.0 for a node interior to a sigma = 0 region, 0.0 otherwise."
                    )
                pc.setHYPREAMSSetInteriorNodes(PETSc.Vec().createWithArray(m_))
        opts = PETSc.Options()
        for k, v in self.options.items():
            opts.setValue(f"pc_hypre_{self.kind}_{k}", v)
        if self.kind == "ams" and _hypre_high_order and "cycle_type" not in self.options:
            opts.setValue("pc_hypre_ams_cycle_type", 1)  # the full-Π cycle; see above
            pc.setFromOptions()
            opts.delValue("pc_hypre_ams_cycle_type")  # the options DB is global: do not leak it into later PCs
        else:
            pc.setFromOptions()
        pc.setUp()

        xv, bv = mat.createVecRight(), mat.createVecLeft()

        def _host(r):
            bv.setArray(np.asarray(r, dtype=np.float64))
            pc.apply(bv, xv)
            return np.asarray(xv.getArray()).copy()

        import jax as _jax

        def apply(r):
            return _jax.pure_callback(_host, _jax.ShapeDtypeStruct((n,), jnp.float64), r, vmap_method="sequential")

        # Symmetric preconditioner -> the transpose applier is itself. A preconditioner never has to
        # be differentiable: `lax.custom_linear_solve` puts d/dtheta on the OPERATOR, so nothing here
        # is traced through. That is the same contract the SuperLU / PARDISO / pyamg paths ride on.
        return PrecondApplier(apply, apply)


@_reusable
def hypre(kind: str = "ams", *, float32: bool = False, **options) -> _Hypre:
    """**hypre** preconditioners (AMS, BoomerAMG) via PETSc — a reference-grade H(curl) solver.

    One duck-typed entry for the whole library rather than a wrapper per preconditioner: ``kind`` is
    passed straight to ``PCHYPRE`` and keyword options become ``-pc_hypre_<kind>_<key>``::

        fem.solve(linear=jno.solve.fgmres(),
                  precond=jno.precond.real_equivalent(
                      jno.precond.triangular((u, jno.precond.hypre(kind="ams")),
                                             (p, jno.precond.amg()))))

    ``kind="ams"`` is the auxiliary-space Maxwell solver (Hiptmair & Xu 2007; Kolev & Vassilevski
    2009) — the same method as :func:`ams`, but hypre's production implementation, which additionally
    carries the machinery for a **semidefinite** problem where ``sigma = 0`` over part of the domain
    (interior-node marking, a restricted gradient, gradient projection). jNO's own :func:`ams` has
    none of that. Measured on an A–V eddy problem where it matters, hypre reached 8.6e-03 with
    interior nodes marked against no progress at all without them.

    Two keywords reach that machinery (they are not PETSc options): ``interior_nodes=`` -- one value
    per column of the discrete gradient ``G`` (a vertex at degree 1, a ``P_k`` node at degree k), 1.0
    for a node interior to a ``sigma = 0`` region, or a callable ``fem -> array`` -- and
    ``zero_beta=True``, which declares that the operator carries no mass there (a pure curl-curl
    block), so AMS builds no mass-weighted gradient correction.

    **It is not automatically faster.** On the same 89,920-DOF H(curl) block of a production-scale
    A–V system, hypre reached 4.33e-09 and jNO's own ``ams()`` reached 8.03e-09 — equivalent. Reach
    for this as a **reference implementation** to check jNO against, or for the ``sigma = 0`` features,
    not on the assumption that a production library must win.

    Requires ``petsc4py`` built with hypre, and runs on the **host** through ``pure_callback``.
    That costs a device round-trip per apply and is not traceable, but it does **not** affect
    differentiability: a preconditioner cannot change the solution, so
    :func:`jax.lax.custom_linear_solve` differentiates through the *operator* and never through the
    preconditioner — the same contract the SuperLU, PARDISO and pyamg paths already use.

    ``float32=True`` builds and applies this preconditioner in single precision while the solve stays in
    double -- see :func:`_materialize_in_float32`.
    """
    return _precision(_Hypre(kind, options), float32)


class _ILU(_Spec):
    """Spec for an incomplete-LU preconditioner; see :func:`ilu`."""

    traceable = False  # scipy factorises on the host from a concrete matrix
    host_setup = True
    complex_ok = True  # SuperLU's ILU is complex-capable
    # ...and it must see the COMPLEX operator, not the fused real 2n block. In [[K,-M],[M,K]] the
    # diagonal is K's, and for the standard (symmetrised) A-V system K's scalar-potential rows are
    # exactly ZERO -- measured 21,640 zero diagonal entries out of 206,770 -- which an incomplete
    # factorisation cannot pivot around. The complex operator's diagonal is K + iM and is nonzero.
    complex_native = True

    def __init__(self, options):
        self.options = dict(options)

    def materialize(self, ctx: PrecondContext):
        import jax as _jax
        import numpy as np
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla

        from .utils.solver.amg import _to_scipy_csr

        A = ctx.A
        if A.bcoo is None:
            raise ValueError(
                "jno.precond.ilu needs an ASSEMBLED (sparse) operator — an incomplete factorisation "
                "is built from the matrix entries. It cannot run on a matrix-free operator."
            )
        csr = _to_scipy_csr(A.bcoo).tocsc()
        n = csr.shape[0]
        opts = {"drop_tol": 1e-4, "fill_factor": 10.0}
        opts.update(self.options)
        equil = bool(opts.pop("equilibrate", True))
        shifts = tuple(opts.pop("shifts", (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 0.5)))
        # KEEP scipy's fill-reducing ordering. Forcing `permc_spec="NATURAL"` to preserve the
        # operator's complex symmetry is theoretically tidy and a disaster in practice: measured on
        # an A-V system from n=2,049 to n=12,216, NATURAL makes the factorisation scale as n^3.09
        # against COLAMD's n^1.72 -- extrapolated to 103k DOFs, 5,451 s versus 7 s.
        # COLAMD needs more Krylov iterations (642 vs 228 at n=12,216) and still wins on TOTAL time
        # at every size measured (0.98 s vs 7.70 s). Pass permc_spec="NATURAL" explicitly if a
        # structure-preserving factorisation is worth that to you.
        opts.setdefault("diag_pivot_thresh", 0.0)  # no partial pivoting; ordering is still applied
        dtype = np.complex128 if np.iscomplexobj(csr.data) else np.float64

        # SYMMETRIC EQUILIBRATION FIRST, and it is not optional in practice. `drop_tol` is RELATIVE,
        # so on an operator whose rows span many orders the small rows are dropped to nothing and the
        # factorisation reports "Factor is exactly singular". Measured on a gauged A-V eddy-current
        # matrix: diagonal from 1.0 to 5.3e11 -- pinned rows sit at 1 while conductor rows run at
        # 1e11 -- and spilu fails outright. Scaling to a unit diagonal costs one pass and fixes it.
        # D^-1 A D^-1 with D = sqrt(|diag|) keeps a complex-SYMMETRIC matrix symmetric.
        if equil:
            d = np.abs(csr.diagonal())
            d[d <= 0] = 1.0
            dinv = 1.0 / np.sqrt(d)
            D = sp.diags(dinv)
            fac = (D @ csr @ D).tocsc()
        else:
            dinv, fac = None, csr
        # DIAGONAL SHIFT WITH RETRY (Manteuffel). The eddy-current operator is only positive
        # SEMI-definite: sigma vanishes in the air, and an ungauged curl-curl carries its whole
        # gradient null space. An incomplete factorisation hits a zero pivot there, where CG on a
        # consistent singular system does not care -- which is how the ICCG literature factors this
        # same matrix. Factoring `A + alpha*diag(A)` steps around it, and alpha is raised only until
        # the factorisation succeeds, so a well-posed operator pays nothing.
        _d0 = fac.diagonal()
        lu = _used = None
        _err = None
        for _alpha in shifts:
            _cand = fac if _alpha == 0.0 else (fac + sp.diags(_alpha * _d0)).tocsc()
            try:
                lu, _used = spla.spilu(_cand, **opts), _alpha
                break
            except RuntimeError as _e:  # noqa: PERF203
                _err = _e
        if _used:
            from .utils.logger import get_logger

            get_logger().info(f"jno.precond.ilu: factorised with diagonal shift alpha={_used:g}")
        if lu is None:
            e = _err
            # scipy says only "Factor is exactly singular". Say WHICH rows, because on an eddy-current
            # operator the answer is nearly always structural: an UNGAUGED curl-curl carries the whole
            # gradient null space, and V has no equation at all where sigma = 0. An incomplete
            # factorisation cannot pivot around either, where a Krylov method with AMS can.
            rows = np.diff(csr.tocsr().indptr)
            empty = int((rows == 0).sum())
            dg = np.abs(csr.diagonal())
            zero_diag = int((dg == 0).sum())
            raise RuntimeError(
                f"jno.precond.ilu: the incomplete factorisation is singular ({e}). This operator has "
                f"{empty:,} structurally empty rows and {zero_diag:,} zero diagonal entries out of "
                f"{n:,}. An incomplete factorisation needs a non-singular matrix: it cannot pivot "
                "around the gradient null space of an UNGAUGED curl-curl, nor around nodes where "
                "sigma = 0 leaves V with no equation. Either gauge the system (a tree-cotree gauge "
                "through domain._extra_dof_pins) and pin V off the conductors, or use a "
                "preconditioner that tolerates the null space -- jno.precond.ams() is built for "
                f"exactly that. Shifts tried: {[f'{a:g}' for a in shifts]}."
            ) from e

        def _host(r):
            v = np.asarray(r, dtype=dtype)
            if dinv is None:
                return np.asarray(lu.solve(v), dtype=dtype)
            return np.asarray(dinv * lu.solve(dinv * v), dtype=dtype)

        def _host_T(r):
            v = np.asarray(r, dtype=dtype)
            if dinv is None:
                return np.asarray(lu.solve(v, trans="T"), dtype=dtype)
            return np.asarray(dinv * lu.solve(dinv * v, trans="T"), dtype=dtype)

        def _wrap(fn):
            def go(r):
                return _jax.pure_callback(fn, _jax.ShapeDtypeStruct((n,), dtype), r, vmap_method="sequential")

            return go

        # A preconditioner is never differentiated through (`lax.custom_linear_solve` puts d/dtheta
        # on the operator), so a host factorisation is free of consequences for AD.
        return PrecondApplier(_wrap(_host), _wrap(_host_T))

    def __repr__(self):
        return f"jno.precond.ilu({self.options})"


@_reusable
def ilu(*, float32: bool = False, **options) -> _ILU:
    """**Incomplete LU** (SuperLU ``spilu``) — the classical preconditioner for the A–V eddy-current
    system, and complex-capable, so it applies to the complex operator directly.

    Keyword options pass through to :func:`scipy.sparse.linalg.spilu` (``drop_tol``, ``fill_factor``,
    ``permc_spec``, …); the defaults here are ``drop_tol=1e-4, fill_factor=10``. ``equilibrate=False``
    disables the symmetric diagonal scaling applied first — leave it on unless you know the operator
    is already well scaled, because ``drop_tol`` is *relative* and a matrix whose rows span orders of
    magnitude (a gauged A–V system runs from 1.0 on pinned rows to 1e11 on conductor rows) otherwise
    fails outright with "Factor is exactly singular".

    **Why this, on a mixed A–V system.** Igarashi & Honma (*IEEE Trans. Magn.* 38(2), 2002, 565–568)
    solve exactly this system — edge elements for ``A``, nodal for ``V`` — with incomplete-Cholesky CG
    and report **16–17 iterations, independent of frequency** (100 Hz down to static) and **29–31
    independent of mesh size**. Their §IV gives the mechanism: the "floating singular values"
    (proportional to ``omega*sigma*mu``) that wreck the condition number *disappear* after incomplete
    factorisation in the A–V method, while they survive in the A-only method. That is the documented
    reason A–V converges better than A, and it is a property of the *incomplete factorisation*, not of
    multigrid::

        fem.solve(linear=jno.solve.fgmres(tol=1e-9, maxiter=400), precond=jno.precond.ilu())

    Do not gauge it. The same paper: "the tree–cotree gauging has not been applied because it is known
    that the gauging makes the matrix condition worse."

    Runs on the **host** and is not traceable; that costs a callback per apply but has no effect on
    differentiability — see :func:`hypre` for the same contract. Memory is the real limit: ``spilu``
    fill grows with ``fill_factor``, so on a large 3-D curl-curl expect to trade ``drop_tol`` against
    RAM before it beats an auxiliary-space method.

    ``float32=True`` builds and applies this preconditioner in single precision while the solve stays in
    double -- see :func:`_materialize_in_float32`.
    """
    return _precision(_ILU(options), float32)


@_reusable
def real_equivalent(inner, *, float32: bool = False) -> _RealEquivalent:
    """Precondition a COMPLEX system through its fused real-equivalent block, with a **real** inner
    solver — so a real-only preconditioner (an AmgX-style GPU multigrid, say) works on it.

    A complex symmetric ``A = K + iM`` becomes ``[[K, -M], [M, K]]`` over ``[x_r; x_i]``. That block is
    skew-dominated (measured ``||A - A^T|| / ||A|| = 2.0`` when the mass term dominates), which is why
    multigrid applied to it *directly* diverges. The classical fix is not to precondition the block
    itself but to use ``K + M``: real, symmetric, and definite whenever ``K`` is and ``M >= 0``. Here
    that is applied to each of the two diagonal halves, and ``inner`` is any ordinary real spec::

        fem.solve(linear=jno.solve.fgmres(),
                  precond=jno.precond.real_equivalent(jno.precond.amg()))

    Measured on a complex A-V (N1E x Lagrange) system, GMRES to 1e-8 with an AMG inner solve:
    **18 iterations** where the imaginary part is definite.

    **It is only as good as the gauge.** On an eddy-current problem ``M = w sigma`` VANISHES outside
    the conductors, which is exactly the assumption (definite imaginary part) most of this literature
    makes. Measured on such a system, regularised by a displacement-current mass term of size ``eps``:

        eps = 1e-6 -> 40000 its | 1e-3 -> 2946 | 1e-2 -> 248 | 1e-1 -> 54 | 1 -> 16

    i.e. the iteration count tracks the gauge, not the vanishing ``M`` — with a well-conditioned gauge
    it matches the definite case. An ``eps`` mass term buys that conditioning by changing the physics;
    a tree-cotree gauge (``domain._extra_dof_pins``) buys it for free, and is the right pairing.

    ``inner`` sees ``K + M`` and never sees a complex number, so anything real composes -- but it must
    MATCH THAT OPERATOR'S CHARACTER, which is the practical trap. Where ``M`` vanishes, ``K + M`` is a
    bare curl-curl operator, and smoothed aggregation is the wrong tool for H(curl); that is what AMS
    is for. Measured on a cube: with a mass term everywhere (eps-gauge 1) ``real_equivalent(amg())``
    converges in ~20 iterations, and at eps 1e-4 -- so ``K + M`` is curl-curl in the non-conducting
    region -- the same call fails. Conductor thickness and volume fraction are NOT the variable: 20
    iterations from 60 % of the volume down to 0.86 %, and 4 elements thick down to 1.

    So on an eddy problem with a non-conducting region, pair this with an H(curl) inner (``ams()``),
    not ``amg()``. ``K + M`` being real is what keeps a GPU route open -- it wants a real AMS.

    References: Day & Heroux, *Solving complex-valued linear systems via equivalent real formulations*,
    SIAM J. Sci. Comput. 23(2):480-498, 2001 (which equivalent real form to pick); Axelsson & Kucherov,
    *Real valued iterative methods for solving complex symmetric linear systems*, Numer. Linear Algebra
    Appl. 7:197-218, 2000; Benzi & Bertaccini, *Block preconditioning of real-valued iterative
    algorithms for complex linear systems*, IMA J. Numer. Anal. 28:598-618, 2008.

    ``float32=True`` builds and applies this preconditioner in single precision while the solve stays in
    double -- see :func:`_materialize_in_float32`.
    """
    return _precision(_RealEquivalent(inner), float32)


@_reusable
def jacobi(*, float32: bool = False) -> _Jacobi:
    """Diagonal (Jacobi) preconditioner ``M^{-1} v = v / diag(A)``.

    The cheapest useful preconditioner: one elementwise multiply per application, ``jit``- and
    ``vmap``-native, effective on diagonally-dominant (elliptic) systems -- heat, diffusion,
    elasticity. Zero/near-zero diagonals (e.g. the pressure block of a saddle-point system) are
    left unscaled so it never produces ``inf``/``NaN`` -- but it does not *rescue* saddle
    systems; use ``jno.solve.lu()`` or a :func:`triangular` block/Schur spec there.

    ``fem.solve(linear=jno.solve.bicgstab(), precond=jno.precond.jacobi())`` reproduces the
    historic steady-linear default exactly.

    ``float32=True`` builds and applies this preconditioner in single precision while the solve stays in
    double -- see :func:`_materialize_in_float32`.
    """
    return _precision(_Jacobi(), float32)


@_reusable
def fdm_schwarz(*, coarse: bool = True) -> _FDMSchwarz:
    """Element **fast-diagonalisation Schwarz** for ``jno.fem(..., matrix_free=True)`` on a Q_k field (k >= 3,
    quadrilaterals or hexahedra): each cell's problem, extended by one node into its neighbours, is replaced by
    its separable approximation at the current state and inverted exactly by fast diagonalisation (Lynch, Rice &
    Thomas, Numer. Math. 6, 1964; Lottes & Fischer, J. Sci. Comput. 24, 2005), ``O(k^(d+1))`` per cell like an
    apply; the cells' corrections are added. ``coarse=True`` adds the Q1 Galerkin coarse correction on the mesh
    vertices (two-level additive Schwarz). Symmetric, so ``jno.solve.cg()`` may use it. Rebuilt at every Newton
    iterate. See ``jno/utils/solver/sem_precond.py`` and docs/methods/spectral.md."""
    return _FDMSchwarz(coarse)


@_reusable
def pmg(
    *, smoother: str = "schwarz", degree: int = 2, lmin_ratio: float = 0.1, bound_iters: int = 12, safety: float = 1.1
) -> _PMG:
    """Two-level **p-multigrid** V-cycle for ``jno.fem(..., matrix_free=True)`` on a Q_k field (k >= 3,
    quadrilaterals or hexahedra): Chebyshev smoothing of ``degree`` on the Q_k operator (preconditioned by the
    element fast-diagonalisation Schwarz, ``smoother="schwarz"``, or by its diagonal, ``"jacobi"``; the spectrum's
    top by ``bound_iters`` power iterations, the smoothed window ``[lmin_ratio, 1] x safety x top``), and a Q1
    Galerkin coarse correction on the mesh vertices, solved by LU when small and by an AMG V-cycle otherwise.
    Symmetric where the operator is. Rebuilt at every Newton iterate. See ``jno/utils/solver/sem_precond.py``."""
    return _PMG(smoother, degree, lmin_ratio, bound_iters, safety)


@_reusable
def gmg(
    *, n_pre: int = 2, n_post: int = 2, omega: float | None = None, min_size: int | None = None, float32: bool = False
) -> _GMG:
    """Multigrid V-cycle preconditioner for an operator on a **structured grid**
    (``jno.shape.rect(...).structured().domain()``).

    The hierarchy is built from **the operator itself**: its per-node stencil is read by colouring
    (``prod(window)·nf`` matvecs), the coarse operators are the variational ones ``Pᵀ A P`` probed on each
    coarse lattice, the smoother is ℓ¹-Jacobi with the rows' own weights (``n_pre`` / ``n_post`` sweeps),
    and the coarsest level is factorised once. Only the axes the operator couples strongly are coarsened
    (semi-coarsening), and an odd cell count is merged into its neighbour, so any grid coarsens all the way.

    Convergence is **grid-independent** on what it is given, not only on a model problem. Measured as a
    standalone iteration on a 65² grid (residual factor per cycle): Poisson 0.30, a variable coefficient
    0.69, a coefficient jump of 10³ 0.31, a 100:1 anisotropy 0.13, a strong reaction 0.27, an advection
    term 0.57. The previous V-cycle, built from the grid alone for ``-Δ``, gave 0.17 on Poisson and diverged
    on all the others (8.3, 925, 92, 22, 1.07).

    Matrix-free and differentiable. Raises if the operator has no structured grid or offers no matvec.
    ``omega`` and ``min_size`` no longer apply and raise if given: ℓ¹-Jacobi has no damping parameter, and
    coarsening does not stop at a size.

    References: J. E. Dendy, *Black box multigrid*, J. Comput. Phys. 48 (1982) 366; Trottenberg, Oosterlee &
    Schüller, *Multigrid* (2001) §2.3 for the variational coarse operator; Baker, Falgout, Kolev & Yang,
    *SIAM J. Sci. Comput.* 33 (2011) 2864 for ℓ¹ smoothing.

    ``float32=True`` builds and applies this preconditioner in single precision while the solve stays in
    double -- see :func:`_materialize_in_float32`.
    """
    return _precision(_GMG(n_pre, n_post, omega, min_size), float32)


def _complex_block_csr(csr):
    """``M = Mr + i Mi`` (scipy CSR, ``n x n``) of the real-equivalent block ``[[Mr, -Mi], [Mi, Mr]]`` (``2n x 2n``),
    or ``None`` when ``csr`` does not have that structure (odd size, or the diagonal / off-diagonal blocks differ)."""
    import numpy as np

    N = int(csr.shape[0])
    if N % 2 or csr.shape[1] != N:
        return None
    n = N // 2
    csr = csr.tocsr()
    a11, a12, a21, a22 = csr[:n, :n], csr[:n, n:], csr[n:, :n], csr[n:, n:]
    scale = float(np.abs(csr.data).max()) if csr.nnz else 1.0
    tol = 1e-12 * max(scale, 1e-300)
    for gap in (a11 - a22, a12 + a21):
        if gap.nnz and float(np.abs(gap.data).max()) > tol:
            return None
    return (a11 + 1j * a21).tocsr()


def _complex_operator_of_block(op, who):
    """The complex ``n x n`` operator of a form assembled as its real-equivalent ``2n`` block."""
    import jax.experimental.sparse as jsp

    from .utils.solver.amg import _to_scipy_csr
    from .utils.solver.solver_api import LinearOperator

    M = _complex_block_csr(_to_scipy_csr(op.bcoo)) if getattr(op, "bcoo", None) is not None else None
    if M is None:
        raise ValueError(
            f"{who}: the assembled complex form is not a real-equivalent block [[Re, -Im], [Im, Re]], so its "
            "complex operator cannot be read from it. A complex-native solve needs the form on the same "
            "unknowns as the system (complex terms on one field space)."
        )
    return LinearOperator(jsp.BCOO.from_scipy_sparse(M.tocoo()))


class _Form(_Spec):
    """Spec assembling an auxiliary weak form as the preconditioner operator; see :func:`form`."""

    def __init__(self, terms, inner_solver, quad_degree):
        # A CALLABLE is the solution-dependent variant: ``fn(sol) -> term list``, re-assembled from
        # the current outer iterate (see :meth:`refresh_from`). A plain list stays what it was: one
        # parameter-independent assembly, cached forever.
        self._terms_fn = terms if callable(terms) and not isinstance(terms, (list, tuple)) else None
        self.terms = None if self._terms_fn is not None else list(terms)
        self.inner = inner_solver
        self.quad_degree = quad_degree
        self._op = None  # assembled once (static terms); rebuilt per refresh (callable terms)
        self._op_cplx = False  # the assembled form is complex: ``_op`` is its real-equivalent 2n block
        self._op_n = None  # the same form as the complex n x n operator, built on demand (complex-native solve)

    @property
    def complex_native(self):
        """Follows the inner spec: a form whose inner is complex-native (AMS) makes the solve complex-native, so
        the form is handed to it as the complex ``n x n`` operator ``A_r + i A_i`` rather than the fused real
        ``2n`` block. Every other inner works on the real-equivalent block, as before."""
        return isinstance(self.inner, _Spec) and bool(getattr(self.inner, "complex_native", False))

    def _assemble(self, fem):
        from .utils.solver.solver_api import PrecondContext as _Ctx

        self._op, self._op_cplx = _Ctx(None, fem)._assemble_form(self.terms, self.quad_degree)
        self._op_n = None

    def prepare(self, fem):
        """Eager one-time assembly (called at compose time, OUTSIDE any trace — assembling a
        fresh ``jno.fem`` inside the Newton/Picard ``while_loop`` entangles with loop tracers).
        The callable variant skips this: it has no terms until a concrete iterate arrives."""
        if self._op is None and self._terms_fn is None:
            self._assemble(fem)

    def refresh_from(self, sol, fem):
        """Re-assemble the auxiliary operator from the CONCRETE outer iterate ``sol``.

        Called by the composed nonlinear solve once per invocation, with the solve's entry iterate
        (the warm start / previous march step) — the **Picard-lagged preconditioner**: the
        coefficient trails the solution by one outer solve, which changes convergence *speed* only,
        never the answer (Elman, Silvester & Wathen, *Finite Elements and Fast Iterative Solvers*,
        2nd ed., OUP 2014, §9.2 uses exactly this lag for the viscosity-weighted Schur mass).

        Eager by necessity: every Newton driver's loop is a ``lax.while_loop``, so the per-step
        iterate is a tracer and no host assembly can see it. The lag is therefore not a shortcut but
        the only place a solution-dependent auxiliary CAN be assembled."""
        if self._terms_fn is None:
            return
        import numpy as _np

        self.terms = list(self._terms_fn(_np.asarray(sol).reshape(-1)))
        self._assemble(fem)

    def materialize(self, ctx: PrecondContext):
        if self._op is None and self._terms_fn is not None:
            raise NotImplementedError(
                "jno.precond.form(<callable>): this solution-dependent auxiliary was never assembled "
                "-- no concrete iterate reached it. It refreshes from the outer solve's entry iterate "
                "on the composed nonlinear path (fem.solve(nonlinear=..., precond=...)); a fully "
                "traced context (jit/vmap over the whole solve, a lax.scan march) never has one. "
                "Run the solve eagerly, or use a static form([...]) with a frozen coefficient."
            )
        if self._op is None:  # cached on the FULL space (no operator attached), like `prepare` does
            self._assemble(ctx.fem)
        # The form is assembled (and cached) on the full finite-element space. On a system reduced by a
        # periodic tie / slip elimination / hanging nodes the operator it preconditions is `P^T A P` --
        # inside a block composition, one field's `P_i^T A_ii P_i` -- so reduce the form with that same P.
        # Without this a pressure-mass Schur block was sized for the full pressure space while the Krylov
        # vector it was applied to carried only the reduced one.
        full = self._op
        if self._op_cplx and ctx._is_complex():
            # The solve is complex-native (``ctx.A`` is the complex n x n operator), so the form is too: its
            # complex operator, reduced with P^H on a tied system -- never the 2n block, which no n-sized
            # vector fits (an inner AMS read that as a "mixed" system).
            if self._op_n is None:
                self._op_n = _complex_operator_of_block(self._op, "jno.precond.form")
            full = self._op_n
        op = ctx._to_space(full, what="the jno.precond.form auxiliary operator")
        if self.inner is False:
            # APPLY, don't invert: `M v = A v`. This is the middle factor of a product like PCD,
            # where `F_p` is applied between two inverses. It is a preconditioner FACTOR, not a
            # preconditioner -- on its own it makes the system worse, not better.
            return PrecondApplier(lambda v: _dense_mv(op, v), lambda v: _dense_mv(op.T, v))

        if self.inner is None:
            # FACTOR ONCE, apply forever -- the same contract as AMS's default auxiliaries. The old
            # default handed every application to `jno.solve.lu()`, which re-factorises per call:
            # invisible on a small Schur block, hours on a 90k-edge auxiliary (a preconditioner is
            # applied hundreds of times per solve). The factors live on the host behind a callback; a
            # preconditioner is never differentiated through, so AD is unaffected.
            #
            # MKL PARDISO where installed (SuperLU otherwise), and a COMPLEX form is factored as the
            # complex n x n operator it is, not as the real-equivalent 2n block: SuperLU with its default
            # column ordering on that block needed about ten times the peak memory of a complex PARDISO
            # factorization of the same system. The 2n vector the solve hands over is folded to n complex
            # numbers and back around the factors.
            import jax as _jax
            import numpy as _np

            from .utils.solver.amg import _to_scipy_csr
            from .utils.solver.linear import FactorOnce

            if getattr(op, "bcoo", None) is None:
                raise ValueError(
                    "jno.precond.form: the assembled auxiliary operator is matrix-free, so it cannot "
                    "be factored once. Pass an explicit iterative inner: form([...], inner=jno.solve.cg(...))."
                )
            _csr = _to_scipy_csr(op.bcoo).tocsr()
            _fold = False
            if self._op_cplx and not _np.iscomplexobj(_csr.data):
                _cn = _complex_block_csr(_csr)  # None: not the block structure -> factor the real block as is
                if _cn is not None:
                    _csr, _fold = _cn, True
            _fac = FactorOnce(_csr)
            _n = int(_csr.shape[0])
            _cplx_out = bool(_np.iscomplexobj(_csr.data) or ctx._is_complex())
            _dt = _np.complex128 if _cplx_out else _np.float64

            if _fold:  # r = [Re; Im] of a complex n-vector; M^T of the block is the block of M^H
                _shape = (2 * _n,)

                def _fwd_h(r):
                    r = _np.asarray(r, dtype=_np.float64)
                    y = _fac.solve(r[:_n] + 1j * r[_n:])
                    return _np.concatenate([y.real, y.imag])

                def _t_h(r):
                    r = _np.asarray(r, dtype=_np.float64)
                    y = _np.conj(_fac.solve_t(_np.conj(r[:_n] + 1j * r[_n:])))
                    return _np.concatenate([y.real, y.imag])

                _out = _np.float64
            else:
                _shape, _out = (_n,), _dt

                def _fwd_h(r):
                    return _np.asarray(_fac.solve(_np.asarray(r, dtype=_dt)), dtype=_dt)

                def _t_h(r):
                    return _np.asarray(_fac.solve_t(_np.asarray(r, dtype=_dt)), dtype=_dt)

            def _wrap(fn):
                def go(r):
                    return _jax.pure_callback(fn, _jax.ShapeDtypeStruct(_shape, _out), r, vmap_method="sequential")

                return go

            return PrecondApplier(_wrap(_fwd_h), _wrap(_t_h))

        if isinstance(self.inner, _Spec):
            # A PRECOND SPEC as the inner: materialize it once against the assembled auxiliary and
            # apply it (once) per call -- `form([...C_A terms...], inner=jno.precond.ams())` is an
            # AMS application to an operator DECLARED as a weak form rather than taken from the
            # system. `ctx.fem` is carried through so an inner AMS can read the edge topology.
            from .utils.solver.solver_api import materialize_precond

            ap = materialize_precond(self.inner, ctx._on(op))
            # some specs materialize to a bare callable (no .T); a symmetric applier is its own T
            return PrecondApplier(ap, ap.T if hasattr(ap, "T") else ap)

        solver = self.inner
        # M^{-T} v ~ (Â^{-1})^T v = (Â^T)^{-1} v: run the same inner solver on the transposed
        # auxiliary operator (for a symmetric Â -- e.g. a mass matrix -- op.T behaves like op).
        return PrecondApplier(lambda v: _as_precond(solver, op, v), lambda v: _as_precond(solver, op.T, v))

    def __repr__(self):
        what = "<solution-dependent>" if self._terms_fn is not None else f"<{len(self.terms)} terms>"
        return f"jno.precond.form({what}, inner={self.inner})"

    def _needs_inner(self):
        return self.inner is not False


@_reusable
def form(terms, *, inner=None, quad_degree: int | None = None, float32: bool = False) -> _Form:
    """**Preconditioners as weak forms**: assemble an auxiliary operator ``Â`` from ordinary
    traced ``jno.fem`` terms and apply ``M^{-1} v = Â^{-1} v`` with ``inner`` (default: factored once, below).

    This is how the classical physics-based preconditioners are written declaratively — in the
    *same language as the PDE*:

    ``inner`` decides how ``Â^{-1}`` is applied. **Default (None): factored once** on the host (MKL
    PARDISO where installed, else SuperLU) and reused across every application — the AMS-auxiliary
    contract, and the only affordable default (a per-application ``lu()`` re-factorises a 90k-DOF
    auxiliary hundreds of times per solve). A complex form is factored as the complex ``n x n`` operator
    itself, not as its real-equivalent ``2n`` block. A complex-native inner spec (AMS) runs the whole solve
    complex-native, and the form is then the complex operator. A ``jno.solve`` **solver** solves ``Â x = v`` per application (an inexact inner Krylov —
    pair with a flexible outer). A ``jno.precond`` **spec** — ``form([...], inner=jno.precond.ams())``
    — is materialized once against ``Â`` and applied once per call: a multigrid or auxiliary-space
    method acting on an operator *declared as a weak form* rather than taken from the system.

    * a (weighted) **mass matrix** — e.g. the pressure Schur-complement approximation of a
      Stokes-type saddle system: ``jno.precond.form([w * pi * qi], inner=jno.solve.cg(...))``;
    * a **local proxy of a nonlocal operator** — assemble only the conduction terms to
      precondition a conduction+radiation system (the dense view-factor coupling stays in the
      outer matvec);
    * a **shifted/damped twin** of an indefinite operator (shifted-Laplacian Helmholtz);
    * a **low-order proxy** preconditioning a high-order discretisation.

    ``inner=False`` **applies** the assembled form instead of inverting it (``M v = A v``). That is
    the middle factor of a product like PCD — ``A_p^-1 F_p M_p^-1``, written
    ``form([...]) @ form([...], inner=False) @ form([...])`` — where the convection–diffusion
    operator is applied between two inverses. On its own such a factor is not a preconditioner and
    will make a solve worse; it exists to be composed.

    The auxiliary system is assembled once with the ordinary ``jno.fem`` machinery (cached on
    the spec — it is parameter-independent) and must be steady linear. Its size must match the
    (sub-)operator this spec preconditions: a form over one field's symbols preconditions that
    field's diagonal block inside :func:`block_diag`/:func:`triangular`; a form over all fields
    preconditions the full system. A size that does not match is refused by name. On a system reduced
    by a periodic tie, a slip ``n·u = 0`` elimination or hanging-node constraints, write the form on the
    full space as usual (no ties in it): it is reduced with the same field's ``P`` as the operator,
    ``P_i^T Â P_i``, when it is materialized. With an *iterative* ``inner``, drive the outer solve with
    ``jno.solve.fgmres()`` (flexible preconditioning).

    ``float32=True`` builds and applies this preconditioner in single precision while the solve stays in
    double -- see :func:`_materialize_in_float32`.
    """
    return _precision(_Form(terms, inner, quad_degree), float32)


class _InnerSolve(_Spec):
    """Spec using a configured linear solver as the ``M^{-1}`` application; see :func:`inner`."""

    def __init__(self, solver, precond=None):
        self.solver = solver
        self.precond = precond

    def materialize(self, ctx: PrecondContext):
        from .utils.solver.solver_api import materialize_precond

        solver, op = self.solver, ctx.A
        # The inner solve gets its OWN preconditioner, materialized against the SUB-operator this
        # spec was handed -- not against the outer system. `ctx.fem` is carried through, because an
        # inner AMS reads the edge topology off it and cannot be built from the matrix alone.
        M = Mt = None
        if self.precond is not None:
            ap = materialize_precond(self.precond, ctx._on(op))
            M, Mt = ap, ap.T  # PrecondApplier is callable; .T is its transpose applier
        # transpose applier solves the transposed (sub-)operator, so a non-symmetric block gets a
        # correctly-preconditioned adjoint solve (else reverse-mode stalls -- see PrecondApplier).
        return PrecondApplier(lambda v: _as_precond(solver, op, v, M), lambda v: _as_precond(solver, op.T, v, Mt))

    def __repr__(self):
        p = f", precond={self.precond}" if self.precond is not None else ""
        return f"jno.precond.inner({self.solver}{p})"


def _as_precond(solver, op, v, M=None):
    """Apply a ``jno.solve`` solver as ``M^{-1} v``, with the convergence gate suspended.

    A preconditioner is inexact BY DESIGN -- ``inner(jno.solve.cg(tol=1e-2, maxiter=30))`` asks for
    two digits deliberately, which is exactly why the outer Krylov must be flexible. Holding such a
    call to the solver gate's 1e-4 would turn a correct configuration into an error; the contract
    belongs to the outer solve, which IS gated.

    ``M`` is the inner solve's OWN preconditioner (``inner(..., precond=...)``), already materialized
    against this sub-operator; ``None`` runs the inner Krylov unpreconditioned.
    """
    from .utils.solver.solver_api import gate_suspended

    with gate_suspended():
        return solver(op, v, M=M)


@_reusable
def inner(solver, *, precond=None, float32: bool = False) -> _InnerSolve:
    """Use a ``jno.solve`` linear solver as the preconditioner application ``M^{-1} v ≈ A^{-1} v``
    on whatever operator it is materialized against — the natural way to give a diagonal block of
    :func:`block_diag`/:func:`triangular` an (inexact) block solve, e.g.
    ``jno.precond.inner(jno.solve.cg(tol=1e-2, maxiter=50))``. With an iterative solver here the
    outer Krylov must be flexible: ``jno.solve.fgmres()``.

    ``precond`` preconditions that **inner** solve, materialized against the sub-operator this spec
    is handed. Without it the inner Krylov runs unpreconditioned, which for anything harder than a
    well-scaled mass matrix is no bargain — and the inner's accuracy is not a detail. Measured on a
    complex A–V eddy system preconditioned through :func:`real_equivalent`, varying **only** how
    accurately ``K + M`` is applied::

        exact inner (sparse LU)        40 outer iterations
        ONE algebraic-multigrid cycle  2200
        multigrid solved to tol 1e-4   48

    i.e. a *loosely solved* inner is worth **55x** over a single cycle, and recovers essentially
    exact behaviour. So the useful shape is an inner solve that is cheap because its tolerance is
    loose, not because it is a single sweep::

        jno.precond.real_equivalent(
            jno.precond.inner(jno.solve.fgmres(tol=1e-4, maxiter=50),
                              precond=jno.precond.triangular((u, jno.precond.ams()),
                                                             (p, jno.precond.amg()))))

    Do not over-tighten it either: ``triangular``'s own note records ``tol=1e-2`` measuring 11x
    slower end-to-end than ``1e-4`` on Taylor–Hood Stokes, the outer paying more extra iterations
    than the cheaper block solve saves.

    ``float32=True`` builds and applies this preconditioner in single precision while the solve stays in
    double -- see :func:`_materialize_in_float32`.
    """
    return _precision(_InnerSolve(solver, precond), float32)


def _pairs_to_appliers(pairs, ctx: PrecondContext):
    """Resolve ``(field, spec)`` pairs → offsets-ordered ``(slice, applier)`` per diagonal block."""
    from .utils.solver.solver_api import materialize_precond

    if ctx.fem is None:
        raise TypeError("Block preconditioners need the owning FEM (use them via fem.solve(precond=...)).")
    resolved = {}
    for field, spec in pairs:
        idx = ctx.fem.block_index(field)
        if idx in resolved:
            raise ValueError(f"Block preconditioner: field block {idx} specified twice.")
        resolved[idx] = spec
    blocks = ctx.blocks
    if sorted(resolved) != list(range(len(blocks))):
        raise ValueError(
            f"Block preconditioner: got specs for blocks {sorted(resolved)} but the system has "
            f"{len(blocks)} field blocks — every field needs exactly one (field, spec) pair."
        )
    appliers = []
    for idx in range(len(blocks)):
        # `ctx.blocks` / the child context are those of the operator actually being solved: on a system
        # reduced by periodic ties, slip or hanging nodes, the per-field slices of `P^T A P`, not
        # `fem.blocks` (which slice the full solution) -- see `solver_api._field_layout`.
        sub_ctx = ctx._block_context(idx)
        m = materialize_precond(resolved[idx], sub_ctx)
        # Normalize to a PrecondApplier so the block transpose paths (apply_T) always have `.T`.
        # A bare-callable block precond (e.g. amg) has no structural transpose, so `.T` reuses M
        # (M^T := M) — correct (a preconditioner never changes the converged solution), just not
        # transpose-optimal, exactly the firewall's bare-callable fallback one level down.
        if not isinstance(m, PrecondApplier):
            m = PrecondApplier(m)
        appliers.append((blocks[idx], m))
    return appliers


def _prepare_pairs(pairs, fem):
    """Recurse the eager-preparation hook into a block composition's child specs."""
    for _field, spec in pairs:
        prep = getattr(spec, "prepare", None)
        if prep is not None:
            prep(fem)


class _BlockDiag(_Spec):
    def __init__(self, pairs):
        self.pairs = pairs

    @property
    def host_setup(self):
        return any(getattr(spec, "host_setup", False) for _f, spec in self.pairs)

    @property
    def complex_native(self):
        """A block composition is complex-native iff any child is (i.e. contains AMS).

        Without this, ``triangular((u, ams()), (p, amg()))`` on a complex A-V system silently fell
        through to the fused real-equivalent 2n block, where two things break at once:
        ``fem.blocks`` describes the n-sized COMPLEX layout, so every slice covered the wrong half
        of the operator — and AMS was applied to the skew-dominated 2n block its own docs say it
        diverges on (measured symptom: fgmres returned x ~ 0, relative residual exactly 1.0).
        Declaring it routes the composition through ``_solve_complex_block``: the outer Krylov runs
        on the sparse COMPLEX operator ``A_r + i·A_i``, whose n-layout the block slices are correct
        for; ``ctx.sub(i)`` hands each child its assembled complex diagonal sub-block (AMS is
        complex-native by design; pyamg builds complex hierarchies natively, see ``_AMG.complex_ok``).
        Note ``_AMS.prepare``'s auto-freeze intentionally no-ops here — ``_fem_concrete_operator``
        returns the full MIXED operator, whose size does not match G, so the eager build raises and
        is swallowed; AMS then assembles from the correctly-sized sub-block at materialize time.
        """
        return any(getattr(spec, "complex_native", False) for _f, spec in self.pairs)

    def prepare(self, fem):
        _prepare_pairs(self.pairs, fem)

    def materialize(self, ctx: PrecondContext):
        appliers = _pairs_to_appliers(self.pairs, ctx)

        def apply(v):
            out = jnp.zeros_like(v)
            for s, M in appliers:
                out = out.at[s].set(M(v[s]))
            return out

        def apply_T(v):  # block-diagonal transpose = transpose each independent block
            out = jnp.zeros_like(v)
            for s, M in appliers:
                out = out.at[s].set(M.T(v[s]))
            return out

        return PrecondApplier(apply, apply_T)

    def __repr__(self):
        return f"jno.precond.block_diag(<{len(self.pairs)} blocks>)"


class _Triangular(_Spec):
    def __init__(self, pairs):
        self.pairs = pairs

    @property
    def host_setup(self):
        return any(getattr(spec, "host_setup", False) for _f, spec in self.pairs)

    @property
    def complex_native(self):
        """See ``_BlockDiag.complex_native`` — identical reasoning; the triangular sweep additionally
        applies the off-diagonal couplings ``ctx.sub(i, j)``, which on this path are matvecs through
        the complex operator and therefore also correctly sized."""
        return any(getattr(spec, "complex_native", False) for _f, spec in self.pairs)

    def prepare(self, fem):
        _prepare_pairs(self.pairs, fem)

    def materialize(self, ctx: PrecondContext):
        appliers = _pairs_to_appliers(self.pairs, ctx)
        k = len(appliers)
        subs = {(i, j): ctx.sub(i, j) for i in range(k) for j in range(i + 1, k)}

        def apply(v):
            # block backward substitution: y_i = M_i^{-1} (v_i - sum_{j>i} A_ij y_j)
            ys = [None] * k
            for i in reversed(range(k)):
                s, M = appliers[i]
                r = v[s]
                for j in range(i + 1, k):
                    r = r - subs[(i, j)].mv(ys[j])
                ys[i] = M(r)
            out = jnp.zeros_like(v)
            for (s, _), y in zip(appliers, ys):
                out = out.at[s].set(y)
            return out

        def apply_T(v):
            # transpose of an upper-triangular P is lower-triangular P^T: FORWARD substitution
            # with transposed diagonal blocks (M_i^T) and transposed couplings ((A_ji)^T = sub(j,i)^T):
            #   y_i = M_i^{-T} (v_i - sum_{j<i} A_ji^T y_j)
            ys = [None] * k
            for i in range(k):
                s, M = appliers[i]
                r = v[s]
                for j in range(i):
                    r = r - subs[(j, i)].T.mv(ys[j])
                ys[i] = M.T(r)
            out = jnp.zeros_like(v)
            for (s, _), y in zip(appliers, ys):
                out = out.at[s].set(y)
            return out

        return PrecondApplier(apply, apply_T)

    def __repr__(self):
        return f"jno.precond.triangular(<{len(self.pairs)} blocks>)"


@_reusable
def block_diag(*pairs, float32: bool = False) -> _BlockDiag:
    """Block-**diagonal** preconditioner over the per-field DOF blocks: each ``(field, spec)``
    pair materializes ``spec`` against that field's diagonal sub-operator (``field`` is the
    field from ``d.unknown()``, or the integer block index). Cheaper per application
    than :func:`triangular` but ignores the coupling blocks — prefer :func:`triangular` for
    saddle systems.

    On a system reduced by periodic ties, a slip elimination or hanging nodes the blocks are those of
    the reduced ``P^T A P`` the solve runs on (each field's reduced DOFs), so it composes unchanged.

    ``float32=True`` builds and applies this preconditioner in single precision while the solve stays in
    double -- see :func:`_materialize_in_float32`.
    """
    return _precision(_BlockDiag(list(pairs)), float32)


@_reusable
def triangular(*pairs, float32: bool = False) -> _Triangular:
    """Block **upper-triangular** preconditioner ``P = [[Â_1, A_12, …], [0, Â_2, …], …]`` over
    the per-field blocks — the standard shape for saddle-point systems (Stokes / Taylor–Hood,
    mixed Poisson, Biot): the last-listed block is solved first, then substituted back through
    the *actual* off-diagonal coupling matvecs of the assembled operator.

    Each ``(field, spec)`` pair supplies the approximate **diagonal-block inverse** ``Â_i^{-1}``:
    e.g. ``jno.precond.inner(jno.solve.cg(tol=1e-4))`` (inexact block solve — but not too inexact:
    ``tol=1e-2`` measured 11x SLOWER end-to-end than ``1e-4`` on Taylor–Hood Stokes, because the
    outer Krylov pays more extra iterations than the cheaper block solve saves),
    ``jno.precond.chebyshev(...)`` (polynomial), or ``jno.precond.form([...])`` (auxiliary
    operator — for Stokes the classic pressure choice is the viscosity-weighted **mass matrix**
    ``form([(1/mu) * pi * qi])`` as the Schur-complement approximation; Elman, Silvester & Wathen,
    *Finite Elements and Fast Iterative Solvers*, 2nd ed., OUP 2014, §9.2). With inexact
    (iterative) block solves the outer Krylov must be flexible: ``jno.solve.fgmres()``.

    Periodic ties, the slip ``n·u = 0`` elimination and hanging nodes reduce the system block-wise to
    ``P^T A P``; the blocks, the couplings and any auxiliary :func:`form` are then those of the reduced
    system, so the composition is written exactly as without them.

    ``float32=True`` builds and applies this preconditioner in single precision while the solve stays in
    double -- see :func:`_materialize_in_float32`.
    """
    return _precision(_Triangular(list(pairs)), float32)


class _CahouetChabard(_Spec):
    """Schur applier ``S^-1 ~ (1/mass_weight) M_p^-1 + (1/laplace_weight) L_p^+``; see :func:`saddle`.

    A **sum of inverses**, not the inverse of a sum -- which is exactly why it cannot be written as
    one :func:`form`: the pressure mass and the pressure Laplacian are inverted separately and their
    applications added (Cahouet & Chabard, *Int. J. Numer. Methods Fluids* **8**, 869-895, 1988,
    section 3). Each limit recovers the approximation that is right there: with no reaction term the
    Laplacian leg is switched off entirely and this IS the pressure-mass recipe; with no viscosity
    the Schur complement of ``alpha*M_u`` really is ``(1/alpha) L_p``.

    The pressure Laplacian is a **pure-Neumann** operator: the constant is an exact null vector, and
    a sparse LU of it does not fail -- it factors happily and then applies garbage. So the auxiliary
    carries its own gauge (``pin()``, the same one a pressure field uses) to make the factorisation
    well-posed, and the applier projects the constant out on both sides to recover the pseudo-inverse
    the approximation actually calls for.
    """

    def __init__(self, mass_weight, laplace_weight):
        self.mass_weight = float(mass_weight)
        self.laplace_weight = float(laplace_weight)
        self._mass = None
        self._lap = None

    def _build(self, fem):
        if self._mass is not None:
            return
        from . import solve as _s
        from ._fem import _fe_symbols_bound

        ui, vi, _axes = _fe_symbols_bound(fem.domain)
        self._mass = form([self.mass_weight * ui * vi], inner=_s.lu(backend="host"))

        # The Laplacian needs the UNBOUND symbol as well as the bound one -- `pin()` is a gauge on
        # the field, not on a coordinate-bound expression -- so it builds its own pair rather than
        # reusing the mass form's.
        domain = fem.domain
        u_sym, v_sym = domain.variational_symbols()
        coords = domain.variable("interior", split=True)
        axes = ("x", "y", "z")[: int(domain.dimension)]
        ub = u_sym.bind(**{ax: coords[i] for i, ax in enumerate(axes)})
        vb = v_sym.bind(**{ax: coords[i] for i, ax in enumerate(axes)})
        stiff = None
        for ax in axes:
            leg = getattr(ub, ax) * getattr(vb, ax)
            stiff = leg if stiff is None else stiff + leg
        self._lap = form([self.laplace_weight * stiff, u_sym.pin()], inner=_s.lu(backend="host"))

    def prepare(self, fem):
        self._build(fem)
        self._mass.prepare(fem)
        self._lap.prepare(fem)

    def materialize(self, ctx: PrecondContext):
        if self._mass is None:
            if ctx.fem is None:
                raise TypeError(
                    "jno.precond.saddle(laplace_weight=...) needs the owning FEM to assemble the "
                    "pressure auxiliaries (use it via fem.solve(precond=...))."
                )
            self._build(ctx.fem)
        m_apply = self._mass.materialize(ctx)
        l_apply = self._lap.materialize(ctx)

        def lap_pinv(v):
            # Project into range(L) going in and out of null(L) coming back. The gauge pin makes the
            # FACTORISATION well-posed; it does not make the solve the pseudo-inverse, because the
            # answer is still free by the constant the pin happened to fix. Both projections are
            # needed: the first so the pinned system is consistent, the second so the returned
            # correction carries no constant of its own.
            w = v - jnp.mean(v)
            x = l_apply(w)
            return x - jnp.mean(x)

        # Both legs are symmetric (a mass matrix, and a symmetrically-pinned Laplacian -- measured
        # exactly symmetric), so the sum is too and needs no separate transpose applier.
        return PrecondApplier(lambda v: m_apply(v) + lap_pinv(v))

    def __repr__(self):
        return f"jno.precond._CahouetChabard(mass_weight={self.mass_weight}, laplace_weight={self.laplace_weight})"


def _solve_reduction(fem):
    """The reduction ``u = P u_red`` (periodic tie, slip ``n·u = 0`` elimination, hanging nodes) a solve on
    ``fem`` runs in, or ``None``. Every one of them lives in the same periodic-format dict on ``fem._periodic``."""
    return getattr(fem, "_periodic", None)


class _LSC(_Spec):
    """Least-squares commutator Schur approximation; see :func:`lsc`.

    ``S^-1 ~ (B M^-1 B^T)^-1 (B M^-1 F M^-1 B^T) (B M^-1 B^T)^-1``

    with ``B`` the discrete divergence block, ``F`` the momentum (Oseen) block and ``M`` the velocity
    mass. Unlike the pressure-mass recipe this is **not** written as weak forms: every factor is a
    block of the assembled system, which is why it lives here instead of being composed by the user.

    The structural point that makes it cheap: ``B`` and ``M`` do not depend on the solution, so
    ``P = B M^-1 B^T`` is assembled and factorised **once** and reused for every application and
    every Newton step. Only ``F`` changes, and it is only ever applied, never inverted.

    Reference: Elman, Howle, Shadid, Shuttleworth & Tuminaro, *J. Comput. Phys.* **227** (2008) 1790;
    Elman, Silvester & Wathen, *Finite Elements and Fast Iterative Solvers*, 2nd ed., OUP 2014, §9.2.
    """

    def __init__(self, inner_solver=None, scaled: bool = True, velocity=None):
        self.inner = inner_solver
        self.scaled = bool(scaled)
        self.velocity = velocity  # None -> found from the operator's coupling
        self._p_apply = None  # v -> (B M^-1 B^T)^-1 v
        self._minv = None  # the velocity mass lump, inverted
        self._blocks = None  # (velocity slice, pressure slice, iu, ip)
        self._B = self._Bt = self._F = None
        self._dead = None

    # -- setup ------------------------------------------------------------------------------------
    def _velocity_mass_lump(self, fem, iu, n_u, reduction=None):
        """Row-sum lump of the velocity mass matrix, as a ``(n_u,)`` vector.

        The velocity element ORDER is not recorded on the FEM, so it is recovered by assembling the
        mass on each candidate order and keeping the one whose size matches the block. That costs one
        or two throwaway mass assemblies, once, and keeps ``lsc()`` argument-free.

        ``reduction`` (the velocity field's own ``P``, as a periodic-format dict) is given when the solve
        runs on a reduced system: the mass is then lumped as ``P^T M P``, the velocity mass of the space
        the commutator's blocks live on. ``n_u`` is always the FULL block size the assembly is matched to.
        """
        import numpy as _np

        from .utils.solver.solver_api import PrecondContext as _Ctx

        dom = fem.domain
        shape = tuple(getattr(fem, "_block_value_shapes", ()) or ())[iu]
        coords = dom.variable("interior", split=True)
        axes = ("x", "y", "z")[: int(dom.dimension)]
        for order in (1, 2, 3):
            uu, vv = dom.variational_symbols(value_shape=shape, order=order, names=("u_lsc", "v_lsc"))
            ui = uu.bind(**{a: coords[i] for i, a in enumerate(axes)})
            vi = vv.bind(**{a: coords[i] for i, a in enumerate(axes)})
            try:
                from . import np as _jnp_ops

                terms = [_jnp_ops.inner(ui, vi, n_contract=1) if shape else ui * vi]
                op = _Ctx(None, fem).assemble(terms)
            except Exception:  # noqa: BLE001 -- a mismatched order can fail in several ways
                continue
            if op.shape is not None and int(op.shape[0]) == int(n_u):
                if reduction is not None:
                    from .utils.solver.fem_utils import reduce_matrix_periodic
                    from .utils.solver.solver_api import LinearOperator

                    op = LinearOperator(reduce_matrix_periodic(reduction, op.bcoo if op.bcoo is not None else op.dense()))
                # The lump is a ROW SUM, so take it as a matvec against ones. The obvious
                # `lumped_diagonal(op.dense())` fallback densifies an n_u x n_u operator -- 1.74 GB at
                # 14,739 velocity dofs, which is what made this the memory wall of the whole iterative
                # path while every other stage stayed sparse.
                d = _np.asarray(op @ jnp.ones((int(op.shape[0]),), dtype=jnp.float64))
                return _np.where(_np.abs(d) > 1e-30, d, 1.0)
        raise NotImplementedError(
            f"jno.precond.lsc(): could not build a velocity mass matching the {n_u}-dof momentum block "
            "(tried Lagrange orders 1-3). The mass-scaled commutator needs one; pass scaled=False for "
            "the unscaled variant, which needs no mass but converges more slowly."
        )

    def _capture(self, fem, at=None):
        """Slice ``B``, ``B^T``, ``F`` out of the assembled tangent and (once) factor ``P``."""
        import numpy as _np
        import scipy.sparse as _sp

        from . import solve as _s
        from .utils.solver.solver_api import LinearOperator, _slice_bcoo

        s_u, s_p, iu, ip = self._blocks
        # A periodic tie / slip elimination / hanging-node constraint makes the solve run on `P^T A P`, and
        # the Krylov vectors this is applied to carry the REDUCED pressure DOFs. Capture the blocks of that
        # reduced operator (with the reduced-space Dirichlet rows the solve re-imposes), sliced by the
        # reduced per-field layout; the full operator's blocks are sized for a space the solve never sees.
        per = _solve_reduction(fem)
        if fem.is_linear:
            A = _fem_concrete_operator(fem)
        else:
            # `fem.jacobian` DENSIFIES. On a saddle system that is n^2 -- exactly the cost this
            # preconditioner exists to avoid -- so take the raw BCOO off the operator instead.
            u0 = _np.zeros(fem.dofs) if at is None else _np.asarray(at).reshape(-1)
            if per is not None and u0.shape[0] != int(fem.dofs):
                from .utils.solver.fem_utils import prolong_periodic

                u0 = _np.asarray(prolong_periodic(per, jnp.asarray(u0))).reshape(-1)  # the refresh's reduced iterate
            raw = getattr(getattr(fem, "_op", None), "jacobian", None)
            A = raw(u0) if raw is not None else fem.jacobian(u0)
        A = A.bcoo if getattr(A, "bcoo", None) is not None else A
        red_u = None
        if per is not None:
            from .utils.solver.fem_utils import reduce_matrix_periodic, wrap_reduced_dirichlet
            from .utils.solver.solver_api import _field_layout, _field_reduction

            A = reduce_matrix_periodic(per, A)
            _r, bc = wrap_reduced_dirichlet(per, None, lambda: A)
            A = bc() if bc is not None else A
            slices, red_blocks = _field_layout(fem, int(A.shape[0]))
            s_u, s_p = slices[iu], slices[ip]
            red_u = _field_reduction(red_blocks[iu])
        B = _slice_bcoo(A, s_p, s_u)
        Bt = _slice_bcoo(A, s_u, s_p)
        F = _slice_bcoo(A, s_u, s_u)
        if B is None or Bt is None or F is None:
            raise NotImplementedError(
                "jno.precond.lsc(): the system operator is matrix-free, so the divergence and momentum "
                "blocks cannot be extracted. Use an assembled path -- a steady linear solve, or Newton on "
                "the assembled tangent (jno.solve.newton(), the default, or direct=True); not "
                "newton(direct=False)."
            )
        self._B, self._Bt, self._F = B, Bt, F
        if self._p_apply is not None:
            return  # B and M do not depend on the solution, so P is built exactly once

        n_u = int(s_u.stop - s_u.start)
        n_u_full = int(fem.blocks[iu].stop - fem.blocks[iu].start)
        self._minv = 1.0 / self._velocity_mass_lump(fem, iu, n_u_full, red_u) if self.scaled else _np.ones(n_u)

        def _csr(blk):
            idx = _np.asarray(blk.indices)
            return _sp.csr_matrix((_np.asarray(blk.data), (idx[:, 0], idx[:, 1])), shape=blk.shape)

        # P = B M^-1 B^T, formed SPARSELY: densifying it costs n_p^2 and is what makes a naive LSC
        # implementation run out of memory exactly where it is supposed to help.
        Pm = (_csr(B) @ _sp.diags(self._minv) @ _csr(Bt)).tocoo()
        Pm.sum_duplicates()
        n_p = int(s_p.stop - s_p.start)
        diag = _np.asarray(Pm.tocsr().diagonal())
        # A CONSTRAINED pressure row (a p.pin() gauge) carries no divergence coupling, so its row of P
        # is identically zero and a factorisation of it is singular. Pass those rows through as
        # identity -- the same device the Cahouet-Chabard auxiliary uses for its pure-Neumann gauge.
        dead = _np.where(_np.abs(diag) < 1e-14 * max(float(_np.abs(diag).max()), 1.0))[0]
        self._dead = jnp.asarray(dead, dtype=int)
        if dead.size:
            keep = ~(_np.isin(Pm.row, dead) | _np.isin(Pm.col, dead))
            rows = _np.concatenate([Pm.row[keep], dead])
            cols = _np.concatenate([Pm.col[keep], dead])
            vals = _np.concatenate([Pm.data[keep], _np.ones(dead.size)])
        else:
            rows, cols, vals = Pm.row, Pm.col, Pm.data
        import jax.experimental.sparse as _jsp

        P = _jsp.BCOO((jnp.asarray(vals), jnp.asarray(_np.stack([rows, cols], axis=1))), shape=(n_p, n_p))
        solver = self.inner or _s.lu(backend="host")
        p_op = LinearOperator(P)
        self._p_apply = lambda v: _as_precond(solver, p_op, v)

    @staticmethod
    def _coupled_block(fem, ip):
        """The block the constraint field actually couples to -- the momentum block.

        Read from the assembled operator (which off-diagonal row-block of the constraint carries
        entries), not assumed to be "the other one", so a system with more than two fields still
        resolves. Ties are broken by entry count, which is the divergence coupling by construction.
        """
        import numpy as _np

        from .utils.solver.solver_api import _slice_bcoo

        A = _fem_concrete_operator(fem) if fem.is_linear else fem._op.jacobian(_np.zeros(fem.dofs))
        A = A.bcoo if getattr(A, "bcoo", None) is not None else A
        blocks = fem.blocks
        if len(blocks) == 2:
            return 1 - ip
        best, best_nnz = None, 0
        for j in range(len(blocks)):
            if j == ip:
                continue
            blk = _slice_bcoo(A, blocks[ip], blocks[j])
            nnz = 0 if blk is None else int(_np.count_nonzero(_np.asarray(blk.data)))
            if nnz > best_nnz:
                best, best_nnz = j, nnz
        if best is None:
            raise NotImplementedError(
                "jno.precond.lsc(): the constraint block couples to no other field, so there is no "
                "momentum block to build the commutator from. Name it explicitly: lsc(velocity=u)."
            )
        return best

    def prepare(self, fem):
        idx = tuple(getattr(fem, "_saddle_block_indices", ()) or ())
        blocks = fem.blocks
        if len(idx) != 1:
            raise NotImplementedError(
                "jno.precond.lsc(): the commutator argument is written for ONE constraint field "
                f"(this system has {len(idx)}). Compose per constraint with "
                "jno.precond.triangular((field, spec), ...) instead."
            )
        ip = int(idx[0])
        # The momentum block is the one the constraint COUPLES to, found from the operator rather than
        # assumed to be "the other one" -- a Boussinesq system (u, p, T) has three fields and the
        # commutator still applies to the velocity/pressure pair.
        iu = self.velocity if self.velocity is not None else self._coupled_block(fem, ip)
        if isinstance(iu, int):
            pass
        else:
            iu = fem.block_index(iu)
        self._blocks = (blocks[iu], blocks[ip], iu, ip)
        self._capture(fem)

    def refresh_from(self, sol, fem):
        """Re-slice the momentum block ``F`` from the concrete outer iterate.

        Only ``F`` moves: ``B`` is linear in the unknowns and ``M`` is geometry, so ``P`` and its
        factorisation are untouched. The lag is one outer solve -- the same Picard lag
        :meth:`_Form.refresh_from` documents, and for the same reason: every Newton driver's loop is
        a ``lax.while_loop``, so the per-step iterate is a tracer and no host slice can see it."""
        if not fem.is_linear:
            self._capture(fem, at=sol)

    # -- application ------------------------------------------------------------------------------
    def materialize(self, ctx: PrecondContext):
        """The blocks were captured at prepare/refresh time, so this reads nothing from ``ctx``.

        That is deliberate: inside ``triangular`` a child spec is handed only its OWN diagonal block,
        and the pressure block of a saddle system is exactly the empty one. The commutator needs the
        whole system, so it takes it from the FEM instead."""
        if self._p_apply is None:
            raise NotImplementedError(
                "jno.precond.lsc(): never prepared -- it needs the owning FEM to find the momentum and "
                "constraint blocks. Use it through fem.solve(precond=...)."
            )
        B, Bt, F = self._B, self._Bt, self._F
        minv = jnp.asarray(self._minv)

        dead = self._dead

        def apply(v):
            y = self._p_apply(v)  # (B M^-1 B^T)^-1 v
            w = minv * (Bt @ y)  # M^-1 B^T y
            w = minv * (F @ w)  # M^-1 F M^-1 B^T y
            out = self._p_apply(B @ w)  # (B M^-1 B^T)^-1 B ...
            # A CONSTRAINED pressure row (the p.pin() gauge) has no divergence coupling, so `B @ w` is
            # zero there and the commutator maps that component to zero -- a SINGULAR preconditioner.
            # The system carries an identity row there, so pass the component straight through.
            # Measured: without this, full GMRES stalls at 1e-1 after 21 iterations on a spectrum that
            # is otherwise well clustered, which reads like a bad approximation rather than a null space.
            return out if dead.size == 0 else out.at[dead].set(v[dead])

        # F is non-symmetric once convection is on, so the whole approximation is too.
        return PrecondApplier(apply, apply)

    def __repr__(self):
        return f"jno.precond.lsc(scaled={self.scaled})"


@_reusable
def lsc(*, inner=None, scaled: bool = True, velocity=None, float32: bool = False) -> _LSC:
    """**Least-squares commutator** Schur-complement approximation — the convection-aware one.

    ``S^-1 ~ (B M^-1 B^T)^-1 (B M^-1 F M^-1 B^T) (B M^-1 B^T)^-1``, where ``B`` is the discrete
    divergence block, ``F`` the momentum (Oseen) block and ``M`` the velocity mass. Use it in place of
    the pressure-mass approximation when convection matters: that recipe stands in for the Schur
    complement of a VISCOUS operator, and degrades as the Reynolds number climbs.

    Unlike :func:`form`-based approximations this is **not** user-writable — every factor is a block
    of the assembled system rather than a weak form — which is why it is a built-in::

        fem.solve(linear=jno.solve.fgmres(),
                  precond=jno.precond.triangular((u, jno.precond.amg()), (p, jno.precond.lsc())))

    or, for the whole recipe at once, ``jno.precond.saddle(schur="lsc")``.

    ``B`` and ``M`` do not depend on the solution, so ``P = B M^-1 B^T`` is assembled and factorised
    **once** and reused across every application and every Newton step; only ``F`` varies, and it is
    only ever applied. ``inner`` sets the solver for ``P`` (default an exact host LU, which keeps the
    whole preconditioner a fixed linear operator). ``scaled=False`` drops the mass scaling (the
    original Elman 1999 commutator) — cheaper to set up, slower to converge.

    Needs an **assembled** operator: a steady linear solve, or Newton on the assembled tangent
    (``jno.solve.newton()``, the default, or ``direct=True``). A matrix-free path
    (``newton(direct=False)``) has no blocks to slice and is refused by name. The approximation is
    non-symmetric once convection is on, so drive it with ``gmres``/``fgmres``, not ``cg``/``minres``.

    Reference: Elman, Howle, Shadid, Shuttleworth & Tuminaro, *J. Comput. Phys.* **227** (2008) 1790.

    ``float32=True`` builds and applies this preconditioner in single precision while the solve stays in
    double -- see :func:`_materialize_in_float32`.
    """
    return _precision(_LSC(inner, scaled, velocity), float32)


def _symbols_for_block(fem, idx, *, value_shape=(), tag="aux"):
    """Fresh trial/test symbols on the SAME element as block ``idx``, plus their bound pair.

    The element order is not recorded on the FEM, so it is recovered by assembling a mass on each
    candidate order and keeping the one whose size matches the block. Shared by the built-in Schur
    approximations so they size themselves off the system instead of assuming P1.
    """
    from . import np as _jnp_ops
    from .utils.solver.solver_api import PrecondContext as _Ctx

    dom = fem.domain
    blocks = fem.blocks
    n_blk = int(blocks[idx].stop - blocks[idx].start)
    own_shape = tuple(getattr(fem, "_block_value_shapes", ()) or ())[idx]
    _vec_of = getattr(fem, "_field_vec", None)  # stored values per node (n(n+1)/2 for a symmetric field)
    n_scalar = n_blk // max(1, int(_vec_of(idx)) if _vec_of is not None else _value_shape_components(own_shape))
    coords = dom.variable("interior", split=True)
    axes = ("x", "y", "z")[: int(dom.dimension)]
    want = n_scalar * max(1, _value_shape_components(value_shape))
    for order in (1, 2, 3):
        a, b = dom.variational_symbols(value_shape=value_shape, order=order, names=(f"{tag}_t", f"{tag}_s"))
        ai = a.bind(**{ax: coords[i] for i, ax in enumerate(axes)})
        bi = b.bind(**{ax: coords[i] for i, ax in enumerate(axes)})
        try:
            terms = [_jnp_ops.inner(ai, bi, n_contract=1) if value_shape else ai * bi]
            op = _Ctx(None, fem).assemble(terms)
        except Exception:  # noqa: BLE001 -- a mismatched order can fail in several ways
            continue
        if op.shape is not None and int(op.shape[0]) == int(want):
            # Hand back the coordinates too: `dom.variable("interior", split=True)` mints a FRESH
            # Variable on every call, and combining views bound to two of them is a binding conflict.
            return a, b, ai, bi, order, coords
    raise NotImplementedError(
        f"jno.precond: could not build symbols matching block {idx} ({n_blk} dofs) -- tried Lagrange "
        "orders 1-3. The built-in Schur approximations size themselves off the constraint block; an "
        "exotic space needs the factors written out by hand and composed with `@` / `+`."
    )


def _value_shape_components(shape) -> int:
    n = 1
    for s in tuple(shape or ()):
        n *= int(s)
    return n


class _PCD(_Spec):
    """Pressure convection-diffusion Schur approximation; see :func:`pcd`.

    ``S^-1 ~ A_p^-1 F_p M_p^-1`` with the pressure Laplacian ``A_p``, the pressure
    convection-diffusion operator ``F_p = nu*(grad p, grad q) + (w.grad p, q)`` and the pressure mass
    ``M_p``. Every factor is an ordinary weak form, so this spec is a CONVENIENCE -- the same thing is
    writable by hand as ``form([...]) @ form([...], inner=False) @ form([...])``, which is the route to
    take for a variant this does not cover.

    ``w`` is the lagged velocity, re-read from the outer solve's entry iterate (:meth:`refresh_from`)
    and carried into the form as a KNOWN field, so ``A_p`` and ``M_p`` are built once and only ``F_p``
    is rebuilt.

    Reference: Kay, Loghin & Wathen, *SIAM J. Sci. Comput.* **24** (2002) 237; Elman, Silvester &
    Wathen, *Finite Elements and Fast Iterative Solvers*, 2nd ed., OUP 2014, Sec. 9.2.3 (the boundary
    conditions, which decide whether it works at all).
    """

    def __init__(self, viscosity, inflow=None, velocity=None, inner_solver=None):
        self.viscosity = float(viscosity)
        self.inflow = inflow
        self.velocity = velocity
        self.inner = inner_solver
        self._ap = self._mp = self._fp = None
        self._ctx = None  # (ip, iu, symbols, coords) captured at prepare

    def _bc(self, sym):
        """The inflow Dirichlet row on a pressure-space operator, or nothing for a Neumann one.

        ``inflow`` is the COORDINATE TUPLE the caller already built, not a region name -- because
        `domain.variable("inlet", split=True)` mints a FRESH region on every call (`inlet_3`,
        `inlet_4`, ...). A name would therefore resolve to a different region than the one the primal
        form constrained, and the Dirichlet row would silently fail to land on the boundary.
        """
        if self.inflow is None:
            return []
        if isinstance(self.inflow, str):
            raise TypeError(
                f"jno.precond.pcd(inflow={self.inflow!r}): pass the COORDINATE TUPLE, not a region "
                "name -- `xin, yin, _ = d.variable('inlet', split=True)` then `inflow=(xin, yin)`. A "
                "name cannot work: `domain.variable(...)` mints a fresh region on every call, so "
                "re-resolving it here would give a different region than the one your form "
                "constrained, and the Dirichlet row would quietly miss the boundary."
            )
        co = tuple(self.inflow)
        dim = int(self._ctx["dom"].dimension)
        if len(co) < dim:
            raise ValueError(
                f"jno.precond.pcd(inflow=...): expected at least {dim} coordinate variables for a "
                f"{dim}-D domain, got {len(co)}. Pass the tuple you already have, e.g. "
                "`xin, yin, _ = d.variable('inlet', split=True)` then `inflow=(xin, yin)`."
            )
        return [sym(*co[:dim]) - 0.0]

    def prepare(self, fem):
        if self._ap is not None:
            return
        from . import solve as _s

        idx = tuple(getattr(fem, "_saddle_block_indices", ()) or ())
        if len(idx) != 1:
            raise NotImplementedError(
                f"jno.precond.pcd(): expects ONE constraint field, this system has {len(idx)}. "
                "Compose per constraint with jno.precond.triangular((field, spec), ...)."
            )
        ip = int(idx[0])
        iu = self.velocity if self.velocity is not None else _LSC._coupled_block(fem, ip)
        if not isinstance(iu, int):
            iu = fem.block_index(iu)
        a, b, ai, bi, order, coords = _symbols_for_block(fem, ip, tag="pcd")
        dom = fem.domain
        self._ctx = {"ip": ip, "iu": iu, "a": a, "ai": ai, "bi": bi, "order": order, "dom": dom, "co": coords}
        axes = ("x", "y", "z")[: int(dom.dimension)]
        lap = sum(getattr(ai, ax) * getattr(bi, ax) for ax in axes)
        self._lap = lap
        solver = self.inner or _s.lu(backend="host")
        self._ap = form([lap, *self._bc(a)], inner=solver)
        self._mp = form([ai * bi], inner=solver)
        self._ap.prepare(fem)
        self._mp.prepare(fem)
        self._build_fp(fem, None)

    def _build_fp(self, fem, sol):
        """``F_p`` at the lagged velocity. With no iterate yet it is the pure diffusion operator."""
        import numpy as _np

        c = self._ctx
        dom, ai, bi, a = c["dom"], c["ai"], c["bi"], c["a"]
        dim = int(dom.dimension)
        axes = ("x", "y", "z")[:dim]
        terms = [self.viscosity * self._lap, *self._bc(a)]
        if sol is not None:
            blocks = fem.blocks
            s_u = blocks[c["iu"]]
            sol = _np.asarray(sol).reshape(-1)
            per = _solve_reduction(fem)
            if per is not None and sol.shape[0] != int(blocks[-1].stop):
                # On a reduced system (periodic ties / slip / hanging nodes) the refresh hands over the
                # REDUCED iterate; `fem.blocks` slice the full one, so prolong first. F_p is assembled on
                # the full pressure space and reduced with the pressure P when it is materialized.
                from .utils.solver.fem_utils import prolong_periodic

                sol = _np.asarray(prolong_periodic(per, jnp.asarray(sol))).reshape(-1)
            uv = sol[s_u.start : s_u.stop].reshape(-1, dim)
            # Sample the velocity on the CONSTRAINT field's nodes. For Taylor-Hood the pressure nodes
            # are a subset of the velocity nodes, so this is exact; the guard below is what makes that
            # a checked fact rather than an assumption.
            v_pts = _np.asarray(fem.field_points[c["iu"]])[:, :dim]
            p_pts = _np.asarray(fem.field_points[c["ip"]])[:, :dim]
            from scipy.spatial import cKDTree

            dist, who = cKDTree(v_pts).query(p_pts)
            scale = float(_np.ptp(v_pts, axis=0).max()) or 1.0
            if float(dist.max()) > 1e-8 * scale:
                raise NotImplementedError(
                    "jno.precond.pcd(): the constraint field's nodes are not a subset of the momentum "
                    f"field's (largest gap {float(dist.max()):.3e}), so the lagged velocity cannot be "
                    "read onto them exactly. That holds for Taylor-Hood and for an equal-order pair; "
                    "for anything else, build F_p yourself and compose it with `@`."
                )
            wsym, _z = dom.variational_symbols(value_shape=(dim,), names=("pcd_w", "pcd_wz"), order=c["order"])
            co = c["co"]  # the SAME interior coordinates the pressure symbols were bound to
            w = wsym.bind(**{ax: co[i] for i, ax in enumerate(axes)}).freeze(uv[who])
            conv = sum(w[i] * getattr(ai, ax) for i, ax in enumerate(axes)) * bi
            terms = [self.viscosity * self._lap + conv, *self._bc(a)]
        self._fp = form(terms, inner=False)  # APPLIED, not inverted -- the middle factor
        self._fp.prepare(fem)

    def refresh_from(self, sol, fem):
        """Rebuild ``F_p`` at the outer iterate. ``A_p`` and ``M_p`` are solution-independent."""
        self._build_fp(fem, sol)

    def materialize(self, ctx: PrecondContext):
        if self._ap is None:
            raise NotImplementedError(
                "jno.precond.pcd(): never prepared -- it needs the owning FEM to find the constraint "
                "block. Use it through fem.solve(precond=...)."
            )
        return (self._ap @ self._fp @ self._mp).materialize(ctx)

    def __repr__(self):
        return f"jno.precond.pcd(viscosity={self.viscosity}, inflow={self.inflow!r})"


@_reusable
def pcd(*, viscosity, inflow=None, velocity=None, inner=None, float32: bool = False) -> _PCD:
    """**Pressure convection-diffusion** Schur approximation — ``S^-1 ~ A_p^-1 F_p M_p^-1``.

    The convection-aware alternative to :func:`lsc`, and the stronger one on the problems it suits::

        fem.solve(linear=jno.solve.fgmres(),
                  precond=jno.precond.saddle(schur=jno.precond.pcd(viscosity=nu, inflow="inlet")))

    ``viscosity`` is the diffusion coefficient of ``F_p`` and has to be given — it is physics, not
    something the assembled system reveals. ``inflow`` is the **coordinate tuple** of the inflow
    boundary, the same one the primal form used::

        xin, yin, _ = d.variable("inlet", split=True)
        ...
        jno.precond.pcd(viscosity=nu, inflow=(xin, yin))

    A region *name* would not do: ``domain.variable("inlet", split=True)`` mints a fresh region on
    every call (``inlet_3``, ``inlet_4``, …), so a name re-resolved inside the spec would point at a
    different region than the one the form constrained, and the Dirichlet row would quietly miss the
    boundary.

    **Two conditions decide whether PCD works at all**, both measured:

    * an **inflow/outflow** problem. On an *enclosed* flow (a lid-driven cavity) PCD fails outright —
      400 iterations, the solver cap, at every Reynolds number, with eigenvalues straddling zero. The
      commutator argument leans on boundary behaviour an enclosed flow does not provide. Use
      :func:`lsc` there.
    * **inflow-Dirichlet** conditions on ``A_p`` and ``F_p``. With Neumann pressure operators PCD also
      fails (400); with ``inflow=`` given it takes **77** on the same problem and mesh. Leaving
      ``inflow`` unset is therefore the Neumann variant and is expected to be poor — it is allowed
      because it is what the literature calls the enclosed-flow form, not because it is a good default.
      Its ``A_p`` is singular (the constant pressure), so an exact inner factorization either refuses it
      as singular or, where round-off leaves a tiny pivot, gives the poor preconditioner above.

    Measured on channel flow, momentum block solved exactly so the count isolates the Schur factor:

    ==========  ====  ====  ====  ====  ====
    Re            10    50   100   400  1000
    ==========  ====  ====  ====  ====  ====
    mass          41   184   301   284   318
    ``lsc()``     63   158   150   291   263
    ``pcd()``     37    75    77   237   355
    ==========  ====  ====  ====  ====  ====

    PCD is 4x the pressure mass at Re = 100 and loses its edge by Re = 400, where everything degrades.

    Every factor is an ordinary weak form, so this spec is a **convenience**: the same thing is
    ``form([...]) @ form([...], inner=False) @ form([...])``, which is where to go for a variant this
    does not cover (a different boundary treatment, a Robin condition, a scaled commutator).

    Reference: Kay, Loghin & Wathen, *SIAM J. Sci. Comput.* **24** (2002) 237; Elman, Silvester &
    Wathen, 2nd ed., Sec. 9.2.3 for the boundary conditions.

    ``float32=True`` builds and applies this preconditioner in single precision while the solve stays in
    double -- see :func:`_materialize_in_float32`.
    """
    return _precision(_PCD(viscosity, inflow, velocity, inner), float32)


class _Saddle(_Spec):
    """Spec for the standard saddle-point recipe; see :func:`saddle`.

    Resolution is deferred to ``prepare``/``materialize`` because the blocks are a property of the
    OWNING system, not of the spec: which block is the constraint is read from the FEM's structural
    saddle detection, so the same ``saddle()`` object composes onto any saddle system.
    """

    def __init__(self, mass_weight, laplace_weight=None, schur="mass"):
        self.mass_weight = float(mass_weight)
        self.laplace_weight = None if laplace_weight is None else float(laplace_weight)
        if not isinstance(schur, _Spec) and schur not in ("mass", "lsc", "simple"):
            raise ValueError(
                f"jno.precond.saddle(schur={schur!r}): expected 'mass' (the pressure-mass recipe, the "
                "default), 'lsc' (the least-squares commutator), or ANY preconditioner spec -- e.g. "
                "jno.precond.pcd(viscosity=nu, inflow='inlet'), or a Schur factor you composed "
                "yourself out of form(...) with `@` and `+`."
            )
        self.schur = schur
        self._resolved = None

    @property
    def host_setup(self):  # its momentum blocks are amg(); unresolved, that is all it can say
        return True if self._resolved is None else self._resolved.host_setup

    def _compose(self, fem):
        """The ``triangular`` composition this spec stands for, built once against ``fem``."""
        if self._resolved is not None:
            return self._resolved
        if fem is None:
            raise TypeError(
                "jno.precond.saddle() needs the owning FEM to find the constraint block "
                "(use it via fem.solve(precond=...))."
            )
        idx = tuple(getattr(fem, "_saddle_block_indices", ()) or ())
        blocks = fem.blocks
        if not idx:
            raise ValueError(
                "jno.precond.saddle(): this system has no saddle block -- every field has a diagonal "
                "block, so there is no zero-diagonal constraint for a pressure-mass Schur approximation "
                "to stand in for. Use a preconditioner for the structure you do have "
                "(jno.precond.amg(), jno.precond.jacobi()), or compose the blocks yourself with "
                "jno.precond.triangular((field, spec), ...)."
            )
        # The Schur approximation assembled here is the P1 mass matrix on the domain's scalar space,
        # so it only stands for a constraint field discretised on THAT space (Taylor-Hood pressure).
        # A multiplier on any other space would silently get a matrix of the wrong size -- refuse by
        # name instead, and say which block and what the sizes were.
        n_p1 = int(getattr(fem.domain, "mesh").points.shape[0])
        names = tuple(getattr(fem, "_saddle_blocks", ()) or ())
        # The P1 check below is about the pressure-MASS auxiliary, which is a P1 Gram matrix.
        # LSC builds every factor from the system's own blocks, so it sizes itself.
        _sized_by_p1 = self.schur == "mass"  # only the P1 pressure-mass auxiliary needs this check
        for j, i in enumerate(idx if _sized_by_p1 else ()):
            size = int(blocks[i].stop - blocks[i].start)
            if size != n_p1:
                who = names[j] if j < len(names) else f"block {i}"
                raise NotImplementedError(
                    f"jno.precond.saddle(): the constraint block {who!r} has {size} dofs but the "
                    f"domain's P1 space has {n_p1} -- the weighted pressure MASS matrix this builds is "
                    "a P1 Gram matrix, so it is only the right Schur approximation for a constraint "
                    "field of P1 (Taylor-Hood pressure). Compose the right auxiliary explicitly: "
                    "jno.precond.triangular((u, jno.precond.amg()), (p, jno.precond.form([...])))."
                )
        from . import solve as _s
        from ._fem import _fe_symbols_bound

        # The auxiliaries are inverted EXACTLY, on the host, in float64. That is what keeps the whole
        # preconditioner a fixed linear operator -- an inexact inner solve would make it vary between
        # applications, which a non-flexible Krylov method (gmres) is not allowed to see.
        if isinstance(self.schur, _Spec):  # any user-supplied Schur factor, including pcd()
            schur = self.schur
            if hasattr(schur, "prepare"):
                schur.prepare(fem)
        elif self.schur == "lsc":
            schur = _LSC(None, True, None)
            schur.prepare(fem)
        elif self.laplace_weight is None:
            ui, vi, _axes = _fe_symbols_bound(fem.domain)
            schur = form([self.mass_weight * ui * vi], inner=_s.lu(backend="host"))
        else:
            schur = _CahouetChabard(self.mass_weight, self.laplace_weight)
        pairs = []
        for i in range(len(blocks)):
            pairs.append((i, schur if i in idx else amg()))
        self._resolved = _Triangular(pairs)
        return self._resolved

    def prepare(self, fem):
        if self.schur == "simple":
            return
        self._compose(fem).prepare(fem)

    def materialize(self, ctx: PrecondContext):
        if self.schur == "simple":
            return _simple_saddle(ctx)
        return self._compose(ctx.fem).materialize(ctx)

    def __repr__(self):
        lw = "" if self.laplace_weight is None else f", laplace_weight={self.laplace_weight}"
        sc = "" if self.schur == "mass" else f", schur={self.schur!r}"
        return f"jno.precond.saddle(mass_weight={self.mass_weight}{lw}{sc})"


def _simple_saddle(ctx):
    """The ``schur="simple"`` saddle preconditioner, built from the assembled operator alone: block upper
    triangular ``[[A, B], [0, S]]`` with ``S = D − C diag(A)⁻¹ B`` (the SIMPLE approximation of the Schur
    complement), both diagonal blocks factorised exactly on the host. The constraint fields come from the
    owning problem (``_saddle_block_indices`` and ``blocks``), so it serves any saddle system whose
    constraint block is not empty -- a Rhie-Chow-stabilised one included, where the structural "no diagonal"
    test finds nothing."""
    import jax as _jax
    import numpy as np
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    from .utils.solver.amg import _to_scipy_csr

    if ctx.A.bcoo is None:
        raise ValueError("jno.precond.saddle(schur='simple') needs an assembled (sparse) operator.")
    fem = ctx.fem
    idx = tuple(getattr(fem, "_saddle_block_indices", ()) or ())
    if not idx:
        raise ValueError("jno.precond.saddle(schur='simple'): this system has no constraint (multiplier) field.")
    csr = _to_scipy_csr(ctx.A.bcoo).tocsr()
    n = csr.shape[0]
    cons = np.zeros(n, dtype=bool)
    for i in idx:
        cons[fem.blocks[i]] = True
    iu, ip = np.flatnonzero(~cons), np.flatnonzero(cons)
    A, B, C, D = csr[iu][:, iu], csr[iu][:, ip], csr[ip][:, iu], csr[ip][:, ip]
    dA = A.diagonal()
    dA = np.where(dA != 0, dA, 1.0)
    S = (D - C @ sp.diags(1.0 / dA) @ B).tocsc()
    luA, luS = spla.splu(A.tocsc()), spla.splu(S)
    dtype = csr.dtype

    def fwd(r):
        r = np.asarray(r, dtype=dtype)
        out = np.empty_like(r)
        p = luS.solve(r[ip])
        out[ip] = p
        out[iu] = luA.solve(r[iu] - B @ p)
        return out

    def bwd(r):  # the transpose: [[A^T, 0], [B^T, S^T]], lower triangular
        r = np.asarray(r, dtype=dtype)
        out = np.empty_like(r)
        u = luA.solve(r[iu], trans="T")
        out[iu] = u
        out[ip] = luS.solve(r[ip] - B.T @ u, trans="T")
        return out

    def _wrap(fn):
        def go(r):
            return _jax.pure_callback(fn, _jax.ShapeDtypeStruct((n,), dtype), r, vmap_method="sequential")

        return go

    return PrecondApplier(_wrap(fwd), _wrap(bwd))


@_reusable
def saddle(
    *, mass_weight: float = 1.0, laplace_weight: float | None = None, schur: str = "mass", float32: bool = False
) -> _Saddle:
    """The standard **saddle-point** preconditioner, as one call.

    Composes the classical Stokes recipe over the system's own block structure -- algebraic multigrid
    on the momentum block, a weighted pressure **mass** matrix as the Schur-complement approximation,
    assembled block-upper-triangularly (Elman, Silvester & Wathen, *Finite Elements and Fast Iterative
    Solvers*, 2nd ed., OUP 2014, section 9.2)::

        fem.solve(linear=jno.solve.fgmres(tol=1e-10, restart=150),
                  precond=jno.precond.saddle(mass_weight=1.0 / mu))

    which is the one-line form of::

        jno.precond.triangular((u, jno.precond.amg()), (p, jno.precond.form([(1 / mu) * pi * qi])))

    The constraint block is found structurally -- the field whose test function never meets its own
    trial function, so the operator has no diagonal there -- which is exactly the block a diagonal
    (Jacobi) preconditioner cannot touch, and the reason ``fem.solve()``'s matrix-free default warns
    on a saddle system. No symbols are passed: the pressure mass is assembled on the domain's own P1
    space, so this reads the same on 2-D and 3-D Taylor-Hood.

    ``mass_weight`` scales that mass matrix and is **explicit, never inferred**. The pressure-mass
    Schur approximation wants ``1/mu``; recovering ``mu`` from an arbitrary weak form is fragile, and
    a variable or solution-dependent viscosity would silently take the wrong weight and cost
    iterations without ever failing. The default ``1.0`` is right for ``mu = 1``; pass the reciprocal
    viscosity otherwise. A wrong weight changes convergence SPEED only, never the answer.

    Give ``fgmres`` enough restart. Its default ``restart=30`` **stagnates** on a 3-D Taylor-Hood
    block preconditioner, and the failure is quiet -- it still returns, just slower and less
    accurate. Measured at 4302 dofs, ``tol=1e-10``: ``restart=30`` took 2.30 s to reach 3.3e-06,
    ``restart=150`` took 0.49 s to reach 3.3e-09 -- 4.7x faster for a thousand times the accuracy,
    because restarting discards the Krylov subspace the preconditioner just earned. Larger systems
    want a larger restart still.

    Pair it with ``jno.solve.fgmres`` -- the pairing the block preconditioners are verified against.
    ``jno.solve.minres`` does not apply: block-upper-triangular is nonsymmetric by construction and
    MINRES's short recurrence assumes symmetry, so it stalls (loudly, on the residual guard, rather
    than returning a plausible wrong field); use :func:`block_diag` if a symmetric preconditioner is
    required. The non-flexible ``jno.solve.gmres`` is admissible in principle -- the mass block is
    inverted exactly, so this is a fixed linear operator -- but breaks down in the default float32
    build, exactly as the explicit :func:`triangular` composition does; prefer ``fgmres``.

    **The mass matrix alone is the pure-Stokes approximation, and it degrades on a
    reaction-dominated system.** The pressure mass stands in for the Schur complement of
    ``-mu*Lap(u) + grad(p)``; add a strong reaction term -- a Brinkman/Darcy drag ``alpha*u``, as
    porous-medium flow and fluid topology optimisation both do, or the ``1/dt`` mass of a small
    implicit time step -- and the Schur complement stops looking like a mass matrix. It still
    converges, but the mesh-robustness the recipe exists for is gone.

    ``laplace_weight`` is the fix: it switches the Schur approximation to **Cahouet-Chabard**, a
    pressure mass PLUS a pressure Laplacian, ``S^-1 ~ mu*M_p^-1 + alpha*L_p^-1`` (Cahouet & Chabard,
    *Int. J. Numer. Methods Fluids* **8**, 869-895, 1988, section 3)::

        fem.solve(linear=jno.solve.fgmres(tol=1e-10, restart=150),
                  precond=jno.precond.saddle(mass_weight=1.0 / mu, laplace_weight=1.0 / alpha))

    Both weights follow the same convention -- **the reciprocal of the coefficient the term stands
    for** -- so ``mass_weight=1/mu`` applies ``mu*M_p^-1`` and ``laplace_weight=1/alpha`` applies
    ``alpha*L_p^-1``. Measured through this spec on a 2-D Brinkman channel (``mu = 1``,
    ``mesh_size=0.12``, preconditioned GMRES to ``1e-8``, ``restart=200``):

    ==========  ===========  ================
    ``alpha``   mass only    Cahouet-Chabard
    ==========  ===========  ================
    ``0``       83           83
    ``1e2``     135          60
    ``1e3``     503          76
    ``1e4``     2312         74
    ==========  ===========  ================

    The point is not the 31x at ``alpha = 1e4`` but the **flatness**: the count stops tracking
    ``alpha``. The same collapse shows with the momentum block inverted exactly rather than by AMG
    (``31 / 63 / 134 / 189`` becoming ``31 / 26 / 25 / 24`` over the same four values), which is how
    one can tell it is the Schur approximation doing the work and not the multigrid.

    At ``alpha = 0`` the Laplacian leg contributes nothing and the two are the same preconditioner --
    the table's first row is one number measured twice. So there is no reason to pass
    ``laplace_weight`` on a pure Stokes problem; it only buys an extra factorisation. Left ``None``
    (the default) the Laplacian is never assembled at all.

    The pressure Laplacian is **pure-Neumann and therefore singular** -- the constant is an exact
    null vector. That is a quiet failure mode, not a loud one: a sparse LU of it factors without
    complaint and then applies nonsense. The auxiliary carries its own gauge pin so the
    factorisation is well-posed, and the applier projects the constant out on both sides to give the
    pseudo-inverse. There is no user knob for this and no tolerance to tune.

    Scope: needs ``pyamg`` for the momentum block (a clear ``ImportError`` otherwise), and the
    constraint field must be P1 -- both refuse by name rather than mis-solving. Cahouet-Chabard is
    derived for a **constant** ``alpha``; with a spatially varying drag (the ``alpha(rho)`` of a
    topology optimisation, which is the case that most wants this) a single scalar weight is a
    compromise, and the sensible choice is a representative value such as the mean over the design
    field -- it degrades gracefully rather than failing, but it is no longer the sharp approximation
    the table above measures. For anything else (a different momentum solver, an inexact inner solve
    on a very large pressure block, more than one constraint field on mixed spaces, a genuinely
    variable-coefficient Laplacian) compose :func:`triangular` directly; this is a shorthand for the
    common cases, not a replacement for it.

    ``float32=True`` builds and applies this preconditioner in single precision while the solve stays in
    double -- see :func:`_materialize_in_float32`.


    ``schur="simple"`` builds the Schur approximation from the assembled operator alone, ``S = D − C diag(A)⁻¹
    B`` (the SIMPLE one), with both diagonal blocks factorised exactly; it needs no mass matrix or symbols, so
    it serves a finite-volume saddle system (``jno.fvm``, whose Rhie-Chow constraint block is not empty) as
    well as a finite-element one, with ``fgmres`` or ``gmres``.
    """
    return _precision(_Saddle(mass_weight, laplace_weight, schur), float32)


class _AMG(_Spec):
    """Spec for the hybrid (pyamg-setup / pure-JAX-apply) AMG preconditioner; see :func:`amg`.

    ``traceable`` is a *property* here rather than the class-level flag, because whether this spec can
    be materialised inside a trace depends on whether its hierarchy exists yet. Unbuilt, ``materialize``
    calls pyamg on the host and must stay eager. **Built** -- via :meth:`build` or ``reuse=True`` -- the
    levels are frozen data and :func:`~jno.utils.solver.amg.vcycle_apply` is pure JAX, so the applier
    traces like any other.

    That distinction is worth a lot. With the whole solve left eager, every Krylov iteration dispatched
    a ~10-level V-cycle op by op from Python, which buried AMG's entire algorithmic advantage: at
    n=46677 a built-hierarchy AMG solve measured 625 ms against 29 ms for Jacobi-BiCGStab -- 21x
    slower, despite needing an order of magnitude fewer iterations.
    """

    #: pyamg builds and solves complex hierarchies natively -- unlike AmgX, which is real-only. That
    #: difference is what lets an AMS complex auxiliary skip the 2n reformulation; see :class:`_Spec`.
    complex_ok = True

    def __init__(self, cycles, max_levels, coarse_size, smoother_degree, nullspace=None):
        self.cycles = cycles
        self.max_levels = max_levels
        self.coarse_size = coarse_size
        self.smoother_degree = smoother_degree
        _refuse_a_named_space("jno.precond.amg(nullspace=...)", nullspace)
        self.nullspace = nullspace
        self._levels = None

    def _near_null(self, fem, n, A=None):
        """The ``(n, k)`` near-null space handed to smoothed aggregation, or ``None`` for pyamg's constants."""
        if self.nullspace is None:
            return None
        from .utils.solver.deflation import resolve_space

        return np.ascontiguousarray(resolve_space(self.nullspace, fem, n, A=A, who="jno.precond.amg(nullspace=...)"))

    @property
    def traceable(self):  # only once the host-side pyamg setup has happened -- see the class docstring
        return self._levels is not None

    @property
    def host_setup(self):  # unbuilt, `materialize` runs pyamg on the operator it is handed
        return self._levels is None

    @property
    def key(self):
        """Value identity for the compiled slot path. The hierarchy is the compilation: two specs
        share a program only if they apply the *same* levels the same number of times. ``self``
        holds ``_levels``, so its ``id`` cannot be recycled while this spec is alive."""
        return None if self._levels is None else (type(self), id(self._levels), self.cycles)

    def build(self, A, *, fem=None) -> "_AMG":
        """Eager one-time setup from a **concrete** operator (BCOO / dense / ``fem.A`` /
        ``LinearOperator``). Required before use inside traced (jit / vmap / parametric-inverse)
        solves — pyamg cannot run under a trace; the built hierarchy is then frozen closure data.
        Returns ``self`` (chainable). Rebuild when the operator values drift far from this one."""
        from .utils.solver.amg import build_hierarchy
        from .utils.solver.solver_api import LinearOperator

        if isinstance(A, LinearOperator):
            A = A.bcoo if A.bcoo is not None else A.dense()
        if self.float32:  # an explicit build honours the flag too: the hierarchy IS the preconditioner
            A = (
                LinearOperator(A).astype(_low_precision(A.dtype)).bcoo
                if hasattr(A, "todense")
                else A.astype(_low_precision(A.dtype))
            )
        self._levels = build_hierarchy(
            A,
            max_levels=self.max_levels,
            coarse_size=self.coarse_size,
            smoother_degree=self.smoother_degree,
            near_null=self._near_null(fem, int(A.shape[0]), A),
        )
        return self

    def _state(self):
        """The built hierarchy, for a compiled solve to take as an argument (``None`` until built)."""
        return self._levels

    def materialize(self, ctx: PrecondContext):
        from .utils.solver.amg import build_hierarchy, vcycle_apply
        from .utils.solver.solver_api import _STATE_OVERRIDE

        # persisted ONLY by an explicit eager .build(); None → rebuilt THIS solve. Inside a compiled solve the
        # hierarchy it was called with (`precond_state`).
        levels = _STATE_OVERRIDE.get(id(self), self._levels)
        if levels is None:
            A = ctx.A.bcoo if ctx.A.bcoo is not None else ctx.A.dense()
            # Rebuild each solve (NOT persisted): the hierarchy depends on the operator *values*, so
            # silently reusing a stale one across solves would quietly cost iterations. Wrap in
            # ``reuse=True`` (or call ``.build()`` eagerly) to reuse it explicitly. Raises on a tracer.
            levels = build_hierarchy(
                A,
                max_levels=self.max_levels,
                coarse_size=self.coarse_size,
                smoother_degree=self.smoother_degree,
                near_null=self._near_null(getattr(ctx, "fem", None), int(A.shape[0]), A),
            )
        cycles, A_op = self.cycles, ctx.A

        def apply(r):
            x = vcycle_apply(levels, r)
            for _ in range(cycles - 1):
                x = x + vcycle_apply(levels, r - A_op.mv(x))
            return x

        return apply

    def __repr__(self):
        null = "" if self.nullspace is None else f", nullspace={_space_repr(self.nullspace)}"
        return f"jno.precond.amg(cycles={self.cycles}{null}, built={self._levels is not None})"


@_reusable
def amg(
    *,
    cycles: int = 1,
    max_levels: int = 10,
    coarse_size: int = 100,
    smoother_degree: int = 3,
    nullspace=None,
    float32: bool = False,
) -> _AMG:
    """Hybrid **algebraic multigrid**: smoothed-aggregation setup by the optional ``pyamg``
    (Vaněk, Mandel & Brezina, Computing 56, 1996; Bell et al., JOSS 8(87):5495, 2023), applied as
    a pure-JAX V-cycle with Chebyshev polynomial smoothing (Adams et al., JCP 188, 2003) — see
    :mod:`jno.utils.solver.amg`.

    The host-side setup builds fixed-pattern level operators; the per-application V-cycle is then
    ``jit``/``vmap``-native and a fixed *linear* map, so it may precondition ``cg``/``minres`` as
    well as ``bicgstab``/``fgmres``. The mesh-independent convergence of multigrid makes this *the*
    preconditioner for large elliptic blocks — heat, diffusion, elasticity, the (Picard-lagged)
    velocity block of a saddle system inside :func:`triangular`.

    **Caching is explicit.** The hierarchy is (re)built at each solve — it depends on the operator
    *values*, so silently reusing a stale one would quietly cost iterations. To amortise the setup
    over a sweep / Newton loop / inverse solve, say so: ``jno.precond.amg(reuse=True)``. Inside a
    **traced** context (jit, vmap, a parametric inverse) pyamg cannot run under the trace, so build
    once eagerly first — ``spec.build(fem.A)`` — and the frozen hierarchy is reused (a legitimate
    preconditioner while values drift: speed degrades gracefully, correctness never). A nonlinear
    ``fem.solve`` does that itself: a steady Newton builds the hierarchy once from the tangent at the
    initial guess, a march from the step tangent at the initial state. pyamg is
    imported lazily — without it a clear ``ImportError`` explains the install. On a matvec-only
    sub-block the matrix is recovered via the (dense) block view.

    ``nullspace=`` is what the coarse grids must represent exactly (Vaněk, Mandel & Brezina, Computing 56,
    1996, Sec. 3). ``None`` gives pyamg's constants, right for a scalar diffusion-type operator. For a
    displacement field that leaves the three ROTATIONS unresolved, and the iterations grow with the mesh:
    pass the rigid-body modes as a space -- formulas in the domain's coordinates, e.g. in 3-D
    ``[(1,0,0), (0,1,0), (0,0,1), (-y,x,0), (-z,0,x), (0,-z,y)]`` -- or an ``(n, k)`` array, or a callable:
    the same values :func:`coarse` takes. Measured on 3-D St.Venant-Kirchhoff at 103k DOFs: 2,913
    Jacobi-CG iterations, 961 with plain AMG, 98 with the rigid-body modes.

    ``float32=True`` builds and applies this preconditioner in single precision while the solve stays in
    double -- see :func:`_materialize_in_float32`.
    """
    return _precision(_AMG(cycles, max_levels, coarse_size, smoother_degree, nullspace), float32)


def _fem_concrete_operator(fem):
    """Concrete assembled operator of a linear/complex ``fem`` (real: the BCOO/dense matrix; complex:
    ``A_r + i·A_i``), evaluated at the current parameters — for eager preconditioner setup (``.build``)."""

    def _leg(o):  # a raw (A, b) or a parametric FemLinearSystem → its concrete matrix A
        A, _ = o.evaluate(None) if hasattr(o, "evaluate") else o
        return A

    op = fem.operator
    # A complex fem is fused into a real 2n system at assembly, but a complex-native preconditioner
    # (AMS) wants ``A_r + i·A_i`` — built from the Re/Im legs the fusion retains. The bare
    # ``_mode == "complex"`` case is the un-fused Bloch remnant, whose operator IS the leg pair.
    legs = getattr(fem, "_complex_legs", None) or (op if getattr(fem, "_mode", None) == "complex" else None)
    if legs is not None:
        from ._fem import _complex_operator

        return _complex_operator(_leg(legs[0]), _leg(legs[1]))
    if hasattr(op, "evaluate"):  # a bare parametric FemLinearSystem
        return _leg(op)
    return _leg(op[0]) if hasattr(op[0], "evaluate") else op[0]  # (A, b) or (FemLinearSystem, …)


def _ams_real_equivalent_error(n, n_edges, who):
    """AMS was handed a ``2 x`` edge-count operator: the real-equivalent block of a complex system, not a mixed one."""
    return (
        f"{who}: this operator is {n} x {n}, exactly twice the {n_edges} DOFs of the edge (H(curl)) space, so it is "
        "the real-equivalent block [[Re, -Im], [Im, Re]] of a complex system, not a mixed one. AMS works on the "
        "complex n x n operator: use it directly (precond=jno.precond.ams()), or as the inner of a complex "
        "form(...), which then runs the solve complex-native. It cannot sit inside real_equivalent(...)."
    )


def _hermitian(M):
    """``Mᴴ`` of a BCOO (``Mᵀ`` when real): the restriction onto the auxiliary space of a tie-reduced system."""
    T = M.T
    if jnp.issubdtype(T.dtype, jnp.complexfloating):
        from jax.experimental import sparse as jsp

        return jsp.BCOO((jnp.conj(T.data), T.indices), shape=T.shape)
    return T


class _AMS(_Spec):
    """Spec for the H(curl) auxiliary-space Maxwell (AMS) preconditioner; see :func:`ams`."""

    complex_native = True  # solve the COMPLEX operator directly (not the real-equivalent 2n block)

    def __init__(self, aux):
        self.aux = aux  # nodal aux solver; None -> host SuperLU factored ONCE per block, reused per apply
        self._G = None  # discrete gradient (node->edge), built once from the mesh topology
        self._reduced = False  # G, Pi carried onto a tie-reduced space (periodic / Bloch)
        self._Pis = None  # (Π_x, Π_y, Π_z) nodal->edge vector interpolation
        self._frozen = None  # host-assembled auxiliary operators, set by .build() for traced solves

    @property
    def traceable(self):
        """Can :meth:`materialize` run inside a trace? Only once the host work is already done.

        Unbuilt, it calls :meth:`_assemble_aux`, which is scipy on the host. **Built** -- by
        :meth:`build`, or automatically by :meth:`prepare` whenever the operator is concrete at compose
        time -- every ingredient of the applier is traceable: ``dinv`` comes from the traced
        ``ctx.diag()``, ``G``/``Pis`` are frozen BCOO constants, and the default auxiliary applies its
        SuperLU factor through ``jax.pure_callback``, which ``jit`` supports (the preconditioner is
        never differentiated -- the outer ``custom_linear_solve`` takes gradients through ``A``, not
        through ``M⁻¹``).

        This matters more here than anywhere else the flag appears. AMS applies a multi-level auxiliary
        solve on **every Krylov iteration**, so leaving it on the eager path dispatches that whole
        structure from Python per iteration. The same class-level default made a built AMG hierarchy
        measure 21x slower than Jacobi before it was fixed.

        A user-supplied ``aux`` gates the answer: it is called per apply, so AMS is only traceable if
        that solver is. ``jno.solve`` specs declare this as the ``jit`` trait; anything that does not
        declare it keeps AMS eager, which costs speed and never correctness.
        """
        if self._frozen is None or self._G is None:
            return False
        if self.aux is None or isinstance(self.aux, _AMG):
            return True  # both are applied through OUR pure_callback wrapper, which jit supports
        return bool(getattr(self.aux, "traits", {}).get("jit", False))

    @property
    def key(self):
        """Value identity for the compiled slot path. The frozen auxiliaries and the transfer operators
        ARE the compilation, so their identity is the key; ``self`` holds both, so neither ``id`` can be
        recycled onto another object while this spec is alive."""
        if not self.traceable:
            return None
        return (type(self), id(self._frozen), id(self._G), id(self.aux))

    def prepare(self, fem):
        """Eager setup at compose time (outside any trace): the mesh transfer operators G, Π, **and** —
        whenever the operator is concrete here (the forward *and* native parametric-inverse solves) — the
        frozen auxiliaries too, so an AMS-preconditioned solve is differentiable **automatically**, no
        explicit ``.build`` required. If only a tracer is available at this point (a raw ``jit``/``vmap``
        of ``fem.solve``, where there is no concrete operator to freeze from), freezing is deferred and
        :meth:`build` is the escape hatch — :meth:`materialize` says so."""
        self._transfer(fem)
        if self._frozen is None:
            try:
                self.build(fem)  # auto-freeze when the operator is concrete & complete here
            except Exception:  # noqa: BLE001 — a tracer / a parameter-incomplete operator: fall through,
                pass  # and materialize either assembles from the concrete ctx or asks for an explicit .build

    def build(self, fem, *, field=None) -> "_AMS":
        """Eager host setup from a **concrete** ``fem`` — required to use AMS inside a **traced** solve
        (``jit`` / ``vmap`` / a **parametric-inverse** design loop), where the host scipy assembly of the
        nodal auxiliaries cannot run under the trace. It freezes the auxiliary operators once (from the
        operator at the current parameters); the frozen preconditioner stays valid while ``A(θ)`` drifts
        (speed degrades gracefully, correctness never), so the solve — **and its gradient**, which flows
        through the traced operator by implicit differentiation, not through the preconditioner — runs
        differentiably. Returns ``self`` (chainable): ``fem.solve(precond=jno.precond.ams().build(fem))``.

        On a **mixed** system (an N1E x Lagrange A-V pair, say) the concrete operator covers every
        field, so ``field=`` names the H(curl) trial symbol whose block AMS preconditions:
        ``ams().build(fem, field=u)``. Without it the operator and the discrete gradient disagree and
        this raises rather than failing inside the assembly."""
        self._transfer(fem)
        from .utils.solver.solver_api import LinearOperator, PrecondContext

        A_full = _fem_concrete_operator(fem)
        per = getattr(fem, "_periodic", None)
        if per is not None and self._G.shape[0] != int(A_full.shape[0]) and self._reduced:
            from .utils.solver.fem_utils import reduce_matrix_periodic

            A_full = reduce_matrix_periodic(per, A_full)  # the operator the tie-reduced solve runs on
        ctx = PrecondContext(LinearOperator(A_full), fem)
        # On a MIXED system the concrete operator is the whole thing -- (n_edges + n_verts) for an
        # N1E x Lagrange pair -- while AMS's discrete gradient G is (n_edges, n_verts). Assembling the
        # auxiliaries against it produced a bare `matmul: dimension mismatch` from inside the assembly,
        # naming nothing the caller could act on, and that raise is exactly why `prepare`'s auto-freeze
        # is a no-op inside a block composition. AMS cannot know which block is its own, so it is told.
        n_edges = self._G.shape[0]
        if int(ctx.A.shape[0]) != n_edges:
            if field is None:
                if int(ctx.A.shape[0]) == 2 * n_edges:
                    raise ValueError(_ams_real_equivalent_error(int(ctx.A.shape[0]), n_edges, "jno.precond.ams().build"))
                raise ValueError(
                    f"jno.precond.ams().build: this operator is {int(ctx.A.shape[0])} x "
                    f"{int(ctx.A.shape[0])} but the edge (H(curl)) space has {n_edges} DOFs, so it is a "
                    "MIXED system and AMS cannot tell which block is its own. Name it: "
                    "ams().build(fem, field=<the N1E trial symbol>)."
                )
            ctx = PrecondContext(ctx.sub(field), fem)
            if int(ctx.A.shape[0]) != n_edges:
                raise ValueError(
                    f"jno.precond.ams().build: the block for the given field is {int(ctx.A.shape[0])} "
                    f"DOFs but the edge space has {n_edges}. `field=` must name the H(curl) (N1E) "
                    "trial symbol, not another field of the system."
                )
        self._frozen = self._assemble_aux(ctx)
        return self

    def _transfer(self, fem):
        from .utils.solver.ams import discrete_gradient, nodal_vector_interpolation, reduce_transfers

        topo = fem.domain._fem_nonnodal_topology
        G, Pis = discrete_gradient(topo), nodal_vector_interpolation(topo)
        # A periodic / Bloch tie runs the solve on P^H A P, so the transfers are reduced the same way.
        per = getattr(fem, "_periodic", None)
        self._reduced = False
        if per is not None:
            G2, Pis2 = reduce_transfers(topo, per, G, Pis)
            self._reduced = G2 is not G
            G, Pis = G2, Pis2
        self._G, self._Pis = G, Pis

    def _assemble_aux(self, ctx: PrecondContext) -> dict:
        """Host (scipy) assembly of the nodal auxiliary operators from a **concrete** matrix — the part
        that cannot run under a trace. Returns frozen jno ``LinearOperator``s; :meth:`materialize` builds
        the (pure-JAX, differentiable) applier from these plus the smoother diagonal."""
        import numpy as np
        import scipy.sparse as sp
        from jax.experimental import sparse as jsp

        from .utils.solver.solver_api import LinearOperator

        if self._G is None:
            if ctx.fem is None:
                raise TypeError(
                    "jno.precond.ams needs the owning FEM to read the N1E edge topology — "
                    "use it via fem.solve(precond=jno.precond.ams()), not on a bare operator."
                )
            self._transfer(ctx.fem)

        # `build()` guards this too, but an UNBUILT ams() never goes through it -- which is exactly what
        # `real_equivalent(ams())` does. Checked HERE, before anything multiplies G against the operator:
        # otherwise the mismatch surfaces far downstream as a bare `matmul: dimension mismatch with
        # signature (n,k=89920),(k=103385,m)`, leaving the caller to work out that 103385 - 89920 is the
        # Lagrange block and that AMS was never told which block is its own.
        _ne = int(self._G.shape[0])
        if int(ctx.A.shape[0]) == 2 * _ne:
            raise ValueError(_ams_real_equivalent_error(int(ctx.A.shape[0]), _ne, "jno.precond.ams"))
        if int(ctx.A.shape[0]) != _ne:
            raise ValueError(
                f"jno.precond.ams: this operator is {int(ctx.A.shape[0])} x {int(ctx.A.shape[0])} but "
                f"the edge (H(curl)) space has {_ne} DOFs, so it is a MIXED system and AMS cannot tell "
                "which block is its own. Put it in a block preconditioner that names the field -- "
                "jno.precond.triangular((u, jno.precond.ams()), (p, jno.precond.jacobi())) -- or build it "
                "against the block directly with ams().build(fem, field=<the N1E trial symbol>). Both "
                "compose inside jno.precond.real_equivalent(...)."
            )

        A = ctx.A.bcoo if ctx.A.bcoo is not None else ctx.A.dense()

        def _csr(M):
            # BCOO -> scipy CSR through its COO triplets: O(nnz), never densify. `.todense()` here would
            # materialize the full edge x edge operator (~80 GB at 70k edges) before re-sparsifying.
            # Duplicate indices sum, matching BCOO semantics; a traced operator's tracer .data raises under
            # np.asarray and is caught below as "cannot host-assemble under a trace".
            if hasattr(M, "indices") and hasattr(M, "data"):
                idx = np.asarray(M.indices)
                return sp.csr_matrix((np.asarray(M.data), (idx[:, 0], idx[:, 1])), shape=tuple(M.shape))
            return sp.csr_matrix(np.asarray(M))

        try:
            A_sp = _csr(A)
        except Exception as e:  # a traced operator (parametric/complex-inverse) can't be host-assembled
            raise RuntimeError(
                "jno.precond.ams assembles the nodal auxiliaries on the host from a concrete matrix, so it "
                "cannot run under a trace (jit/vmap/parametric-inverse). Freeze it once from a CONCRETE "
                "reference first — spec = jno.precond.ams().build(fem0), with fem0 the (non-parametric) fem "
                "at your reference parameters — then reuse that spec; the frozen preconditioner then runs "
                "and differentiates through (the gradient flows through the operator, not the preconditioner)."
            ) from e
        G_sp = _csr(self._G)
        Pi_sp = [_csr(P) for P in self._Pis]

        A_G = (G_sp.conj().T @ A_sp @ G_sp).tocsr()  # gradient-space auxiliary operator GᴴAG (G real: GᵀAG)
        g_scale = float(np.abs(A_G.data).max()) if A_G.nnz else 0.0
        if g_scale < 1e-12 * (float(np.abs(A_sp.data).max()) or 1.0):
            raise ValueError(
                "jno.precond.ams: the gradient auxiliary GᵀAG is ~0 — a pure curl-curl operator has no "
                "coercivity on the gradient space. Add a mass term (σ/ε-gauge: jω·ε·⟨A,v⟩) so it is "
                "non-singular; see the AMS docs."
            )

        def pin0(M):  # pin node 0 → remove the constant nodal mode so an exact aux solve is non-singular
            L = M.tolil()
            L[0, :] = 0.0
            L[:, 0] = 0.0
            L[0, 0] = 1.0
            return L.tocsr()

        def to_op(M):  # a pre-pinned scipy matrix -> (LinearOperator over a BCOO, the scipy CSR itself)
            # The CSR is kept so ``materialize`` can factor it ONCE on the host (SuperLU) and reuse the
            # factor across every apply, instead of re-factoring per Krylov iteration.
            csr = M.tocsr()
            coo = M.tocoo()
            idx = jnp.asarray(np.stack([coo.row, coo.col], axis=1))
            return LinearOperator(jsp.BCOO((jnp.asarray(coo.data), idx), shape=coo.shape)), csr

        # G's constant null-space (G·1 = 0) is exact; each Π_α's constant mode is redundant with it
        # (Π_α·1 = G·coordₐ is a gradient), so pinning node 0 in every auxiliary operator is correct.
        if not np.iscomplexobj(A_sp.data):
            g_op, g_csr = to_op(pin0(A_G))
            p_pairs = [to_op(pin0((P.conj().T @ A_sp @ P).tocsr())) for P in Pi_sp]
            return {
                "complex": False,
                "g_op": g_op,
                "g_csr": g_csr,
                "p_ops": [o for o, _ in p_pairs],
                "p_csrs": [c for _, c in p_pairs],
            }

        # Complex operator (eddy νK + jωσM, or time-harmonic Maxwell K − k₀²εM + absorption): AmgX-style
        # multigrid aux solvers are real-only, so EVERY complex auxiliary is reformulated as the
        # real-equivalent 2n block [[Re,-Im],[Im,Re]], which the aux solves *exactly*.
        #
        # The gradient block used to keep only `Im A_G`, on the eddy-case reasoning that GᵀKG = 0 makes
        # A_G = jω·R purely imaginary, so A_G⁻¹ = -j·(Im A_G)⁻¹. That assumption fails twice for a driven
        # wave problem: (i) Re A_G = -k₀²·GᵀεMG ≠ 0, and (ii) with SURFACE-ONLY absorption (an impedance /
        # first-order absorbing BC and no volume loss) Im A_G is a *boundary* mass — identically zero on
        # every interior node, hence singular — so the aux solve returned garbage and the outer Krylov
        # stalled at residual ~1 with no error. Inverting the FULL complex A_G fixes both; on the eddy case
        # it is algebraically identical to the old form (solving [[0,-R],[R,0]] gives exactly -j·R⁻¹).
        # ... UNLESS the aux takes complex directly, in which case the reformulation is not merely
        # unnecessary but actively harmful. The 2n block is skew-dominated by construction -- with the
        # mass term jω(σ+ε) dominating, ‖A-Aᵀ‖/‖A‖ measures 2.0 -- and algebraic multigrid falls over
        # on it: smoothed aggregation diverged to 1e+20, `air_solver` made no progress at all, and
        # Ruge-Stuben returned NaN, on the very blocks whose COMPLEX form is exactly complex-symmetric
        # (8e-17) and converges in 5-7 iterations. A complex-capable aux therefore gets the complex
        # blocks untouched; a real-only one (AmgX) still gets the 2n form.
        aux_takes_complex = bool(getattr(self.aux, "complex_ok", False))

        def _real_block(M):  # complex M -> (LinearOperator, scipy CSR) of its real-equivalent 2n block
            return to_op(sp.bmat([[M.real, -M.imag], [M.imag, M.real]]).tocsr())

        block = to_op if aux_takes_complex else _real_block
        b_ops, b_csrs, nvs = [], [], []
        for P in Pi_sp:
            Ap = pin0((P.conj().T @ A_sp @ P).tocsr())
            op, csr = block(Ap)
            b_ops.append(op)
            b_csrs.append(csr)
            nvs.append(Ap.shape[0])
        A_Gp = pin0(A_G)
        rg_op, rg_csr = block(A_Gp)
        return {
            "complex": True,
            "aux_complex": aux_takes_complex,
            "rg_op": rg_op,
            "rg_csr": rg_csr,
            "rg_nv": int(A_Gp.shape[0]),
            "b_ops": b_ops,
            "b_csrs": b_csrs,
            "nvs": nvs,
        }

    def _aux_solve_builder(self):
        """Return ``make(op, csr) -> (rhs -> op⁻¹ rhs)``, called ONCE per aux block so its setup (a
        factorization / AMG hierarchy) is amortized across every preconditioner apply — a preconditioner's
        whole point. The previous default called a stateless ``lu()`` *per apply*, re-factoring each aux
        block on **every** Krylov iteration (a fresh cuSolver sparse-LU factorization each iteration — the
        AMS setup wall)."""
        aux = self.aux
        if aux is None:
            # Default: freeze a host SuperLU factorization of each (concrete, host-assembled) aux block ONCE
            # and apply it per iteration via a host callback — no refactor, and off the GPU so it avoids
            # cuSolver entirely. The preconditioner need not be differentiable: the outer solve's
            # ``custom_linear_solve`` takes the gradient through the operator A, never through M⁻¹, so it
            # only ever *calls* this (forward), which a ``pure_callback`` supports.
            import jax
            import numpy as np
            import scipy.sparse.linalg as _spla

            def make(op, csr):
                lu = _spla.splu(csr.tocsc())  # factor ONCE (SuperLU)
                n = int(csr.shape[0])

                def solve(rhs):
                    rhs = jnp.asarray(rhs)
                    return jax.pure_callback(
                        lambda b: np.asarray(lu.solve(np.asarray(b)), dtype=np.asarray(b).dtype),
                        jax.ShapeDtypeStruct((n,), rhs.dtype),
                        rhs,
                    )

                return solve

            return make

        if isinstance(aux, _AMG):
            # ``aux=jno.precond.amg()`` -- an AMG hierarchy AS the auxiliary solver. Built once per
            # block here (``make`` is called once per block) and applied per iteration, which is the
            # whole point: a one-shot solver would re-run setup on every Krylov iteration.
            #
            # This is the auxiliary that makes complex AMS cheap. A plain Krylov aux stalls -- cg at
            # 7.6e-4 and bicgstab at 5.8e-4 relative residual, IDENTICALLY at aux tolerances 1e-3 and
            # 1e-6, so the tolerance was never the limiter -- while AMG on the (complex, unreformulated)
            # blocks converges in 5-7 iterations. pyamg's own solve is used rather than the JAX V-cycle
            # in ``utils.solver.amg`` because that one smooths with Chebyshev, which needs real spectral
            # bounds and has no meaning on a complex-symmetric spectrum. MEASURED, on an A-V block with
            # sigma = 0 outside the conductor: the auxiliaries span the whole first quadrant --
            # arg(lambda) 0.1 to 89.7 degrees for G^T A G and 0.2 to 89.8 for each Pi^T A Pi -- so there
            # is no real interval to fit. (With sigma UNIFORM and w*sigma >> nu they collapse onto a ray,
            # ~1 degree of spread, which is why a uniform-sigma test says nothing about this.) Making the
            # V-cycle usable here needs an ellipse-based complex polynomial instead: Manteuffel, *The
            # Tchebychev iteration for nonsymmetric linear systems*, Numer. Math. 28 (1977). Applied through
            # ``pure_callback`` for the same reason the default SuperLU aux is: forward-only, and the
            # preconditioner is never differentiated.
            import jax
            import numpy as np

            def make(op, csr):
                import pyamg

                # A REAL auxiliary has a real spectrum, so the Chebyshev objection above does not
                # apply and the JAX V-cycle can carry it -- which keeps the whole AMS apply on device:
                # G and the Pi blocks are already BCOO, the hierarchy levels are BCOO, and nothing in
                # the Krylov loop has to reach the host. Only the one-off setup (aggregation, the
                # triple products) stays there, which is per-operator rather than per-iteration.
                #
                # An INEXACT auxiliary is enough, measured on a real curl-curl + mass problem: an
                # exact SuperLU auxiliary takes 27 CG iterations, two V-cycles take 27, and a SINGLE
                # V-cycle takes 27. (Inexact KRYLOV auxiliaries are the ones that stall -- cg at
                # 7.6e-4 and bicgstab at 5.8e-4 -- so this is not the same question.)
                if not np.iscomplexobj(csr.data):
                    from .utils.solver.amg import build_hierarchy, vcycle_apply

                    levels = build_hierarchy(csr.tocsr(), max_levels=aux.max_levels)

                    def solve_real(rhs):
                        x = vcycle_apply(levels, jnp.asarray(rhs))
                        for _ in range(max(int(aux.cycles) - 1, 0)):  # extra cycles: correct the residual
                            x = x + vcycle_apply(levels, jnp.asarray(rhs) - op @ x)
                        return x

                    return solve_real

                ml = pyamg.smoothed_aggregation_solver(csr.tocsr(), max_levels=aux.max_levels)
                n = int(csr.shape[0])

                def solve(rhs):
                    rhs = jnp.asarray(rhs)

                    def _host(b):
                        b = np.asarray(b)
                        x = ml.solve(b, tol=1e-10, maxiter=50, accel="bicgstab")
                        return np.asarray(x, dtype=b.dtype)

                    return jax.pure_callback(_host, jax.ShapeDtypeStruct((n,), rhs.dtype), rhs)

                return solve

            return make

        # Any other ``aux`` (e.g. ``jno.solve.amg()`` → jaxamg on the GPU, or a custom callable): call it
        # per apply. A one-shot solver re-runs its own setup each iteration; to amortize a jaxamg
        # hierarchy across the Krylov loop it needs a setup-once handle (a jaxamg AmgX setup/solve split) —
        # wire that here once exposed. ``csr`` is unused on this path.
        #
        # Through :func:`_as_precond`, so the convergence gate stands down exactly as it does for
        # :func:`inner`. An auxiliary solve IS a preconditioner application: ``aux=jno.solve.cg(tol=1e-3)``
        # asks for three digits on purpose and is driven by a flexible outer solver for that reason. A
        # Krylov aux also has a floor of its own here -- cg stalls at ~6e-4 on the curl-curl auxiliary
        # whether it is asked for 1e-3 or 1e-6 (see the ``_AMG`` branch above) -- so gating it at 1e-4
        # refused a configuration the library documents and tests as correct.
        return lambda op, csr: lambda rhs: _as_precond(aux, op, rhs)

    def materialize(self, ctx: PrecondContext):
        f = self._frozen if self._frozen is not None else self._assemble_aux(ctx)  # frozen (built) or eager

        G, Pis = self._G, self._Pis
        GT, PisT = _hermitian(G), [_hermitian(P) for P in Pis]
        dinv = 1.0 / ctx.diag()  # Jacobi smoother — the traced diagonal carries A(θ) under a trace
        make = self._aux_solve_builder()  # build each aux solver's setup ONCE, reuse across every apply

        if not f["complex"]:
            solve_g = make(f["g_op"], f["g_csr"])
            solve_ps = [make(op, csr) for op, csr in zip(f["p_ops"], f["p_csrs"])]

            def apply(r):
                x = dinv * r
                x = x + G @ solve_g((GT @ r).at[0].set(0.0))  # gradient-space correction
                for P, PT, solve_p in zip(Pis, PisT, solve_ps):
                    x = x + P @ solve_p((PT @ r).at[0].set(0.0))  # solenoidal correction (per component)
                return x
        else:
            rg_nv, nvs = f["rg_nv"], f["nvs"]
            solve_rg = make(f["rg_op"], f["rg_csr"])
            solve_bs = [make(op, csr) for op, csr in zip(f["b_ops"], f["b_csrs"])]

            if f.get("aux_complex"):
                # The aux takes complex, so the auxiliaries were never split -- no packing, and the
                # solve sees the complex-symmetric operator multigrid can actually coarsen.
                def apply(r):
                    x = dinv * r
                    x = x + G @ solve_rg((GT @ r).at[0].set(0.0))
                    for P, PT, solve_b in zip(Pis, PisT, solve_bs):
                        x = x + P @ solve_b((PT @ r).at[0].set(0.0))
                    return x

            else:

                def apply(r):
                    x = dinv * r
                    rg = (GT @ r).at[0].set(0.0)
                    sg = solve_rg(jnp.concatenate([jnp.real(rg), jnp.imag(rg)]))  # complex A_G as a real 2n block
                    x = x + G @ (sg[:rg_nv] + 1j * sg[rg_nv:])  # gradient-space correction
                    for P, PT, solve_b, nv in zip(Pis, PisT, solve_bs, nvs):
                        rp = (PT @ r).at[0].set(0.0)
                        s = solve_b(jnp.concatenate([jnp.real(rp), jnp.imag(rp)]))  # real 2n-block solve
                        x = x + P @ (s[:nv] + 1j * s[nv:])
                    return x

        return PrecondApplier(apply)

    def __repr__(self):
        return f"jno.precond.ams(aux={self.aux!r})"


@_reusable
def ams(*, aux=None, float32: bool = False) -> _AMS:
    """**AMS** — the auxiliary-space Maxwell preconditioner for H(curl) (Nédélec/N1E) curl-curl
    systems (Hiptmair & Xu, *SIAM J. Numer. Anal.* 45(6):2483, 2007; Kolev & Vassilevski,
    *J. Comput. Math.* 27(5):604, 2009).

    Plain point/AMG smoothing cannot damp the huge **gradient near-null-space** of a curl-curl
    operator (``curl∘grad = 0``), so its condition number leaks into the iteration count. AMS adds
    two corrections on cheaper **nodal** auxiliary problems — one on the discrete-gradient space
    ``G``, one on the vector-nodal space ``Π`` — restoring near mesh-independent convergence::

        M⁻¹ r = D⁻¹ r  +  G (GᵀAG)⁻¹ Gᵀ r  +  Σ_α Π_α (Π_αᵀAΠ_α)⁻¹ Π_αᵀ r

    ``G`` and ``Π`` come from the N1E edge topology (:mod:`jno.utils.solver.ams`); the auxiliary
    operators are assembled once on the host from the concrete matrix and solved with ``aux``.
    **Default** (``aux=None``): each auxiliary block is **factored once** (host SuperLU) and that factor
    is reused across every Krylov iteration via a host callback — the setup is amortized (the whole point
    of a preconditioner) and runs off the GPU. The previous default re-factored on *every* iteration (a
    fresh cuSolver sparse-LU per iteration — impractically slow at scale). Pass any ``jno.solve`` solver
    as ``aux`` to override. Because the auxiliary problems are ordinary **nodal Poisson-like** systems, an
    algebraic-multigrid ``aux`` makes the whole preconditioner scalable at ``O(n)``: on the GPU pass
    ``aux=jno.solve.amg()`` (NVIDIA AmgX via ``jaxamg``), which caches each auxiliary hierarchy per
    operator (``jaxamg.with_cache(A, is_symmetric=…)``) — the AMS applier calls ``aux`` with the same
    operator every iteration, so caching gives setup-once with a pure-JAX apply.

    **Outer solver.** An *exact* ``aux`` (``lu``) is a fixed linear map, so it pairs with ``cg``; an
    *inexact/iterative* ``aux`` (multigrid, an inexact ``cg``) is a **variable** preconditioner and
    needs a **flexible** outer solver — :func:`jno.solve.fgmres` (real) — or ``cg`` stalls.

    **Differentiable / traced solves.** The host aux-assembly cannot run under a trace. A **forward**
    (concrete) solve freezes the auxiliaries automatically at compose time, so it is already
    differentiable-ready — nothing to do. For a solve whose **operator itself is traced** — a ``jit`` /
    ``vmap``, or a **parametric-inverse** design loop where ``A(θ)`` carries a ``jno.np.parameter`` —
    freeze once from a **concrete reference** and reuse it::

        spec = jno.precond.ams().build(fem0)          # fem0 = the fem at your reference parameters θ₀
        node = fem_of(theta).solve(precond=spec)      # parametric solve; node is differentiable

    The frozen preconditioner stays valid as ``A(θ)`` drifts (speed degrades, correctness never), and
    ``∂/∂θ`` flows through the **operator** by implicit differentiation — never through the
    preconditioner (a preconditioner cannot change the solution, so differentiating its setup would be
    pure waste). You cannot auto-freeze from the parametric fem itself because ``θ₀`` is only resolved
    at solve time; the one-line concrete reference is that choice made explicit.

    The same spec handles the **real** curl-curl+mass, the **complex** eddy operator ``νK + jωσM``, and
    a **driven time-harmonic** ``K − k₀²εM`` with absorption — dtype follows the assembled matrix; pair
    it with :func:`jno.solve.gmres` (complex-correct) for the complex cases. For a complex operator
    **every** auxiliary is reformulated as its real-equivalent ``2n`` block ``[[Re,-Im],[Im,Re]]``, which
    a **real-only** ``aux`` (AmgX/multigrid) solves *exactly*: the gradient block ``GᵀA_cG`` and each
    solenoidal block ``ΠᵀA_cΠ`` alike (non-symmetric → the ``aux`` must be non-symmetric-capable, e.g.
    AMG with ``is_symmetric=False``).

    The gradient block once kept only ``Im A_G``, on the eddy-case reasoning that ``GᵀKG = 0`` makes
    ``A_G = jω·R`` pure imaginary, so ``A_G⁻¹ = -j·(Im A_G)⁻¹``. That fails for a **driven wave**
    problem twice over: ``Re A_G = -k₀²·GᵀεMG ≠ 0``, and with **surface-only** absorption (an impedance
    / first-order absorbing BC and no volume loss) ``Im A_G`` is a *boundary* mass — identically zero on
    every interior node, hence singular, so the aux solve returned garbage and the outer Krylov stalled
    at residual ~1 with **no error**. Inverting the full complex ``A_G`` fixes both, and on the eddy case
    is algebraically identical to the old form (solving ``[[0,-R],[R,0]]`` gives exactly ``-j·R⁻¹``).

    Complex GMRES is **not flexible**, so solve a complex ``aux`` **tightly** (near-exact) — a strong
    multigrid or ``lu``, not a single V-cycle, which is a *variable* preconditioner and will stall.

    Requirements & scope:

    * The operator must be **coercive on the gradient space** — a bare curl-curl is singular there;
      a mass term (conductivity, or the σ=0-in-air **ε-gauge** ``jω·ε·⟨A,v⟩``) is what makes
      ``GᵀAG`` invertible. The spec raises if that term is missing.
    * ``G``/``Π`` are built from the **full** edge topology, so this targets weak/penalty (PEC-style)
      boundary terms; Dirichlet-**eliminated** DOFs would need row-masking — out of scope here.

    ``float32=True`` builds and applies this preconditioner in single precision while the solve stays in
    double -- see :func:`_materialize_in_float32`.
    """
    return _precision(_AMS(aux), float32)


class _JaxAMG(_Spec):
    """Spec for the GPU AMG preconditioner via jaxamg (NVIDIA AmgX); see :func:`jaxamg`."""

    complex_ok = False  # AmgX is real-only -- a complex operator must take the 2n real-equivalent path

    def __init__(self, config, symmetric=True):
        self.config = config
        self.symmetric = bool(symmetric)

    def materialize(self, ctx: PrecondContext):
        from .solve import _require_jaxamg  # reuse the lazy import + install-requirements error

        A = ctx.A.bcoo
        if A is None:
            raise ValueError(
                "jno.precond.jaxamg needs an assembled (sparse) operator — it cannot build an AMG "
                "hierarchy from a matrix-free operator."
            )
        jax_amg = _require_jaxamg()
        cfg = dict(self.config) if self.config is not None else {"solver": "AMG"}
        apply = jax_amg.make_preconditioner(A, config=cfg)  # build-once M⁻¹ apply (single AMG cycle)
        if self.symmetric:
            return PrecondApplier(lambda v: apply(v))  # .T reuses the applier -- right for SPD
        # The reverse pass of a differentiable solve preconditions A^T and needs M^T (see
        # PrecondApplier): an AMG hierarchy is not structurally transposable, so build a SECOND
        # hierarchy on the transposed matrix. Costs one extra setup; without it the adjoint Krylov
        # solve of a non-symmetric operator runs effectively unpreconditioned.
        import jax.experimental.sparse as _js

        At = _js.BCOO((jnp.asarray(A.data), jnp.asarray(A.indices)[:, ::-1]), shape=(A.shape[1], A.shape[0]))
        apply_t = jax_amg.make_preconditioner(At, config=cfg)
        return PrecondApplier(lambda v: apply(v), lambda v: apply_t(v))

    def __repr__(self):
        return f"jno.precond.jaxamg(symmetric={self.symmetric})"


@_reusable
def jaxamg(*, config: "dict | None" = None, symmetric: bool = True, float32: bool = False) -> _JaxAMG:
    """GPU AMG **preconditioner** via jaxamg (NVIDIA AmgX wrapped as a JAX primitive) — the
    on-device counterpart of :func:`amg`, and the natural smoother for large elliptic blocks or the
    auxiliary nodal solves of an H(curl) AMS preconditioner on the GPU.

    Builds the AMG hierarchy with ``jaxamg.make_preconditioner`` and applies a single cycle as
    ``M⁻¹`` — a proper build-once/apply-many preconditioner (unlike ``jno.precond.inner(jno.solve.amg())``,
    which re-solves each application). Pass ``reuse=True`` to keep the hierarchy across solves::

        fem.solve(linear=jno.solve.fgmres(), precond=jno.precond.jaxamg(reuse=True))

    ``config`` is a full AmgX-format dict (default ``{"solver": "AMG"}``). Needs an **assembled**
    operator. Optional dependency — jaxamg (AmgX 2.5+, CUDA 12+, mpi4py/mpi4jax) is imported lazily.

    ``symmetric=False`` builds a **second hierarchy on** ``A^T`` so the adjoint (reverse-mode) solve
    is preconditioned too — an AMG hierarchy is not structurally transposable, and without this the
    reverse pass of a differentiable non-symmetric solve runs effectively unpreconditioned (see
    ``PrecondApplier``). Leave the default for SPD operators, where one hierarchy serves both
    directions. Real-valued operators only — AmgX has no complex mode.

    Reference: Liu, Fan & Wang, arXiv:2606.09001 (2026), wrapping NVIDIA AmgX (Naumov et al.,
    *SIAM J. Sci. Comput.* 37(5), 2015).

    ``float32=True`` builds and applies this preconditioner in single precision while the solve stays in
    double -- see :func:`_materialize_in_float32`.
    """
    return _precision(_JaxAMG(config, symmetric), float32)


_MISS = object()  # sentinel so the first materialize always builds


class _Cached(_Spec):
    """Spec that keeps another spec's setup across solves -- what ``reuse=`` builds (see :func:`_reusing`)."""

    def __init__(self, spec, refresh):
        self.spec = spec
        # False → kept (reuse=True) | int k → rebuilt every k-th materialization (reuse=k)
        self.refresh = refresh
        self._applier = None
        self._key = _MISS
        self._count = 0  # materializations since construction, for the int-k policy

    # `_Cached` wraps another spec's SETUP, not its nature. These two say what the inner spec IS --
    # `complex_native` selects whether the solve runs on the genuinely complex n-sized operator or on
    # the fused real-equivalent 2n block, and `complex_ok` whether a spec can be applied to a complex
    # operator without reformulation -- so hiding them changes the ANSWER, not the speed. Left
    # undeclared, a kept `ams()` reported False and quietly took the 2n path, where the block slices
    # cover the wrong half of the operator and AMS is handed the skew-dominated block its own docs
    # record diverging to 1e+20 on. That made `reuse=` and complex-native mutually exclusive, which
    # is backwards: a complex block preconditioner is the one whose setup most wants reusing.
    #
    # Forwarded explicitly rather than through `__getattr__`, so only these descriptive flags pass and
    # the wrapper keeps its own behaviour (`traceable`, `key`, `prepare`, `materialize`).
    @property
    def complex_native(self):
        return bool(getattr(self.spec, "complex_native", False))

    @property
    def complex_ok(self):
        return bool(getattr(self.spec, "complex_ok", False))

    @property
    def traceable(self):
        """A **frozen** cache that has already built does no setup at all -- :meth:`materialize` hands
        back the stored applier -- so it can be materialised inside a trace, and the solve around it
        can be compiled.

        This is the case that matters for many-iteration work. ``reuse=True`` is the recipe for a
        transient run or a Newton loop, where the same preconditioner serves every step; leaving it on
        the eager path meant dispatching the applier op by op on exactly the workloads with the most
        applications to dispatch. The first solve still runs eager (it has to, to build); every solve
        after it compiles.

        A cadence (``reuse=k``) is excluded: it rebuilds through the inner spec, which for
        ``amg``/``ams``/``form`` is host-side work that no trace can run.
        """
        return self.refresh is False and self._applier is not None

    @property
    def host_setup(self):  # a frozen cache that has built does no setup; otherwise the inner spec decides
        return not self.traceable and bool(getattr(self.spec, "host_setup", False))

    @property
    def key(self):
        """The stored applier IS the compilation, so its identity is the key. ``self`` holds it, so the
        ``id`` cannot be recycled while this spec is alive."""
        return (type(self), id(self._applier)) if self.traceable else None

    def prepare(self, fem):  # forward the eager (out-of-trace) build hook, if the inner spec has one
        prep = getattr(self.spec, "prepare", None)
        if callable(prep):
            prep(fem)

    def _key_of(self, ctx):
        if self.refresh is False:
            return "frozen"
        if isinstance(self.refresh, int):
            # Every k-th materialization: the operator's values drift step by step (a Newton loop, a
            # transient march driving one solve per step), so the hierarchy is rebuilt on a cadence
            # rather than frozen forever or rebuilt every time. In between, the stale setup is a
            # legitimate preconditioner: speed degrades gracefully, correctness never.
            return self._count // max(1, int(self.refresh))
        raise TypeError(f"reuse=: expected True or an int, got {type(self.refresh).__name__}")

    def materialize(self, ctx: PrecondContext):
        from jax._src import core as _core

        from .utils.solver.solver_api import _STATE_OVERRIDE

        bound = _STATE_OVERRIDE.get(id(self))
        if bound is not None:  # a compiled solve hands in the arrays it was called with (`precond_state`)
            return self._applier_from(bound)
        key = self._key_of(ctx)
        self._count += 1
        if self._applier is not None and key == self._key:
            return self._applier  # same applier object (and its .T) reused on later solves
        applier = materialize_precond(self.spec, ctx)
        if _core.trace_state_clean():
            # Built from CONCRETE values: its arrays are constants to any later trace, so it is kept.
            self._applier, self._key = applier, key
            self._probe = jax.ShapeDtypeStruct((int(ctx.A.shape[0]),), jnp.result_type(getattr(ctx.A, "dtype", float)))
            self._jaxprs = None
        # Built INSIDE a trace -- the Newton step of a nonlinear march (a scan body), a jitted or
        # differentiated solve -- the applier closes over that trace's tracers. Keeping it handed them to
        # the next trace: UnexpectedTracerError on the FIRST solve of a nonlinear march, on the second
        # steady `newton(direct=True)` solve, and on a second jit trace or a `grad`. It is returned and not
        # kept; inside a trace the build is part of the compiled program anyway.
        return applier

    # The kept applier, as a computation (its jaxprs) and the arrays it closes over (their constants) -- every
    # constant, integers included: a hierarchy's index arrays are part of it, and leaving them baked into a
    # reused program would pair a rebuilt hierarchy's values with the first one's indices.
    def _closed(self):
        if getattr(self, "_jaxprs", None) is None:
            fwd = self._applier
            t = getattr(fwd, "_t", None)
            jf = jax.make_jaxpr(lambda r: fwd(r))(self._probe)
            jt = None if t is None else jax.make_jaxpr(lambda r: fwd.T(r))(self._probe)
            self._jaxprs = (jf, jt)
        return self._jaxprs

    def _state(self):
        """The kept applier's arrays, for a compiled solve to take as arguments (``None`` until kept)."""
        if not self.traceable or getattr(self, "_probe", None) is None:
            return None
        jf, jt = self._closed()
        return (list(jf.consts), None if jt is None else list(jt.consts))

    def _state_tag(self):
        jf, jt = self._closed()
        return hash((str(jf.jaxpr), None if jt is None else str(jt.jaxpr)))

    def _applier_from(self, state):
        from .utils.solver.solver_api import PrecondApplier

        jf, jt = self._closed()
        cf, ct = state
        fwd = lambda r: jax.core.eval_jaxpr(jf.jaxpr, cf, r)[0]  # noqa: E731
        tr = None if jt is None else (lambda r: jax.core.eval_jaxpr(jt.jaxpr, ct, r)[0])  # noqa: E731
        return PrecondApplier(fwd, tr, low_precision=getattr(self._applier, "low_precision", False))

    def __repr__(self):
        reuse = True if self.refresh is False else self.refresh
        return f"{self.spec!r} with reuse={reuse} (built={self._applier is not None})"


class _FSAI(_Spec):
    """Spec for the factored sparse approximate inverse; see :func:`fsai`.

    The symbolic phase (pattern, row groups) depends only on the sparsity pattern, so once built it is kept
    and the spec becomes ``traceable``: every later materialisation -- including inside a compiled solve, a
    Newton loop or a time march, where the operator is a tracer -- recomputes only the numeric factor from
    the operator's current values.
    """

    def __init__(self, power):
        self.power = power
        self._pattern = None

    @property
    def traceable(self):  # once the pattern exists, the numeric phase is pure JAX
        return self._pattern is not None

    @property
    def host_setup(self):  # the symbolic phase reads a concrete operator's pattern on the host
        return self._pattern is None

    @property
    def key(self):
        return None if self._pattern is None else (type(self), id(self._pattern), self.power)

    def build(self, A) -> "_FSAI":
        """Eager symbolic setup from a **concrete** operator (BCOO / dense / ``LinearOperator``). Needed
        before a first use inside a trace; any operator with the same sparsity pattern reuses it."""
        from .utils.solver.fsai import fsai_pattern
        from .utils.solver.solver_api import LinearOperator

        if isinstance(A, LinearOperator):
            A = A.bcoo if A.bcoo is not None else A.dense()
        with jax.ensure_compile_time_eval():  # concrete tables even when built from inside a trace (see _Schwarz)
            self._pattern = fsai_pattern(A, power=self.power)
        return self

    def prepare(self, fem):
        """Build from the problem's assembled operator when there is a concrete one to read the pattern
        from, so that a solve whose operator arrives traced (Newton, a march) can use it."""
        if self._pattern is not None or fem is None:
            return
        A = _representative_operator(fem)
        if A is not None:
            self.build(A)

    def materialize(self, ctx: PrecondContext):
        from .utils.solver.fsai import fsai_apply, fsai_factor

        A = ctx.A.bcoo
        if A is None:
            raise TypeError(
                "jno.precond.fsai() needs the ASSEMBLED operator (its rows), but this solve only has a "
                "matvec. Use an assembled path (the default Newton assembles its tangent), or "
                "jno.precond.chebyshev() / nystrom(), which need only products."
            )
        if self._pattern is None:
            if isinstance(A.data, jax.core.Tracer) or isinstance(A.indices, jax.core.Tracer):
                raise TypeError(
                    "jno.precond.fsai(): the operator arrived traced and no pattern was built yet. Build it "
                    "eagerly from a representative operator: spec = jno.precond.fsai(); spec.build(fem.A)."
                )
            self.build(A)
        g = fsai_factor(self._pattern, A)
        return PrecondApplier(fsai_apply(self._pattern, g))

    def __repr__(self):
        return f"jno.precond.fsai(power={self.power}, built={self._pattern is not None})"


def _representative_operator(fem):
    """A concrete assembled matrix with the sparsity pattern of the operator the solve RUNS ON, or None: the
    steady linear operator, a transient block's step pattern (M and A together), or the Newton tangent at
    zero -- carried onto the reduced space ``P^T A P`` when a periodic tie, slip elimination or hanging-node
    constraint reduces the problem (:func:`_on_solved_space`)."""
    import jax.experimental.sparse as jsp

    hook = getattr(fem, "_representative_operator", None)  # a problem that says it itself (jno.fdm)
    if callable(hook):
        return hook()
    op = getattr(fem, "_op", None)
    if isinstance(op, tuple) and hasattr(op[0], "todense"):
        return _on_solved_space(fem, op[0])
    M, A = getattr(op, "M", None), getattr(op, "A", None)
    if hasattr(M, "todense") and hasattr(A, "todense"):
        both = jsp.BCOO((jnp.concatenate([M.data, A.data]), jnp.concatenate([M.indices, A.indices])), shape=M.shape)
        return _on_solved_space(fem, both)
    jac, size = getattr(op, "jacobian", None), getattr(op, "size", None)
    if callable(jac) and size is not None:
        from .utils.solver.deflation import idle_args

        try:
            J = jac(jnp.zeros((int(size),)), idle_args(op) or {})  # a march's tangent reads its history: all zero here
        except TypeError:
            return None  # a parametric / transient signature this probe does not know; build on first use
        return _on_solved_space(fem, J) if hasattr(J, "todense") else None
    return None


def _on_solved_space(fem, A):
    """``A``, assembled on the full finite-element space, carried onto the space the solve works in.

    A periodic tie, the exact slip elimination and hanging-node constraints make every solve path run on
    ``P^T A P`` (with the prescribed rows the congruence destroyed eliminated again). A pattern built from the
    FULL operator -- Schwarz's partition, FSAI's -- described a different matrix: every such solve failed with
    a shape error ("incompatible shapes (162, 1), (144, 1)"). Only the PATTERN is read from the result (which
    unknowns couple, which rows are eliminated), so the reduced Dirichlet rows are eliminated with the
    Newton tangent's masking; the linear path scales those rows differently, on the same pattern."""
    from .utils.solver.fem_utils import _periodic_blocks, bcoo_eliminate_dirichlet, reduce_matrix_periodic
    from .utils.solver.solver_api import _fem_reductions

    n = int(A.shape[0])
    for per in _fem_reductions(fem):
        _b, off_f, off_r = _periodic_blocks(per)
        if int(off_f[-1]) != n or int(off_r[-1]) == n:
            continue
        # Concrete even when prepared from inside a trace: the pattern is host data.
        with jax.ensure_compile_time_eval():
            A = reduce_matrix_periodic(per, A)
            pairs = per.get("dirichlet_reduced")
            if pairs and hasattr(A, "indices"):
                A = bcoo_eliminate_dirichlet(A, jnp.asarray([int(d) for d, _v in pairs], dtype=jnp.int32))
        return A
    return A


class _Schwarz(_Spec):
    """Spec for the algebraic overlapping Schwarz preconditioner; see :func:`schwarz`."""

    #: Distributes itself in a sharded solve: its subdomains are partitioned over the device mesh.
    shardable = True

    def __init__(self, parts, overlap, coarse, restricted):
        self.parts, self.overlap, self.coarse, self.restricted = parts, overlap, coarse, restricted
        self._pattern = None
        self._geneo = None  # a space computed per subdomain: its host plan (geneo.GeneoPlan)
        self._follow, self._nmat, self._last, self._warned = (
            None,
            0,
            None,
            False,
        )  # reuse=k on such a space (see `_follow_space`)

    @property
    def _can_follow(self):
        return bool(getattr(self.coarse, "on_parts", False))

    @property
    def traceable(self):  # a space recomputed every k > 1 solves keeps its count on the host
        return self._pattern is not None and (self._follow is None or self._follow == 1)

    @property
    def host_setup(self):  # the partition reads a concrete operator's graph on the host
        return self._pattern is None

    @property
    def key(self):
        return None if self._pattern is None else (type(self), id(self._pattern), self.coarse is not False, self.restricted)

    def build(self, A, fem=None) -> "_Schwarz":
        """Eager symbolic setup (partition, overlap, index tables) from a CONCRETE operator; any operator with
        the same sparsity pattern reuses it. ``fem`` is needed for a coarse space written as formulas (it holds
        the DOF coordinates and the field layout)."""
        from .utils.solver.schwarz import schwarz_pattern
        from .utils.solver.solver_api import LinearOperator

        if isinstance(A, LinearOperator):
            A = A.bcoo if A.bcoo is not None else A.dense()
        n = int(A.shape[0])
        parts = self.parts
        if parts is None:
            # ~256 unknowns per part, rounded up to whole blocks per device (unchanged on one device).
            ndev = jax.device_count()
            parts = -(-max(1, -(-n // 256)) // ndev) * ndev
        coarse = self.coarse
        on_parts = getattr(coarse, "on_parts", False)
        if coarse is True:
            space = np.ones((n, 1))  # one constant per part (Nicolaides), across every component
        elif coarse is False or on_parts:
            space = None  # a space computed on the subdomains is resolved once they exist, below
        else:
            from .utils.solver.deflation import resolve_space

            space = resolve_space(coarse, fem, n, A=A, sparse_ok=True, who="jno.precond.schwarz(coarse=...)")
        # Host-side, and CONCRETE even when asked from inside a trace (a jno.core step preparing the solve): a
        # dtype conversion there would be staged, and the cached index tables would be that trace's tracers.
        from .utils.solver.deflation import structural_entries

        extra = structural_entries(fem, n)
        with jax.ensure_compile_time_eval():
            pat = schwarz_pattern(A, parts=parts, overlap=self.overlap, coarse_space=space, extra=extra)
        if on_parts:
            from .utils.solver.deflation import _SetupContext

            # a static structure (nev columns per subdomain, masked), each column whole on its own subdomain
            self._geneo, cpat = coarse.static_setup(
                _SetupContext(fem, n, A, schwarz=pat), extra=extra, headroom=self._follow is not None
            )
            pat = pat._replace(coarse=cpat)
        need = pat.p * pat.m * pat.m * jnp.dtype(A.dtype).itemsize
        dev = jax.devices()[0]
        cap = (dev.memory_stats() or {}).get("bytes_limit") if hasattr(dev, "memory_stats") else None
        if cap and need > 0.25 * cap:
            raise ValueError(
                f"jno.precond.schwarz(parts={pat.p}, overlap={self.overlap}): the local problems are solved "
                f"exactly with dense inverses, {pat.p} blocks of {pat.m}x{pat.m} = {need / 2**30:.1f} GiB -- over a "
                f"quarter of this device's memory. Use more parts (smaller blocks), overlap=0/1, or float32=True."
            )
        self._pattern = pat
        return self

    def prepare(self, fem):
        if self._pattern is None and fem is not None:
            A = _representative_operator(fem)
            if A is not None:
                self.build(A, fem)

    def materialize(self, ctx: PrecondContext):
        from .utils.solver.schwarz import schwarz_apply, schwarz_factor

        A = ctx.A.bcoo
        if A is None:
            raise TypeError(
                "jno.precond.schwarz() needs the ASSEMBLED operator (its graph and entries), but this solve only "
                "has a matvec. Use an assembled path, or jno.precond.chebyshev() / nystrom()."
            )
        if self._pattern is None:
            if isinstance(A.data, jax.core.Tracer) or isinstance(A.indices, jax.core.Tracer):
                raise TypeError(
                    "jno.precond.schwarz(): the operator arrived traced and no partition was built yet. Build it "
                    "eagerly: spec = jno.precond.schwarz(); spec.build(fem.A)."
                )
            self.build(A, ctx.fem)
        pat = self._pattern
        two_level = pat.coarse is not None
        if self._follow is not None and self._geneo is not None:
            pat = pat._replace(coarse=_follow_space(self, ctx, pat, pat.coarse, repr(self)))
        factors = schwarz_factor(pat, A, coarse=two_level, mesh=getattr(ctx, "mesh", None))
        fwd = schwarz_apply(pat, factors, restricted=self.restricted, mv=ctx.A.mv if two_level else None)
        applier = PrecondApplier(fwd)
        applier.nonsymmetric = self.restricted
        return applier

    def __repr__(self):
        return (
            f"jno.precond.schwarz(parts={self.parts}, overlap={self.overlap}, "
            f"coarse={self.coarse if isinstance(self.coarse, bool) else _space_repr(self.coarse)}, "
            f"restricted={self.restricted}, built={self._pattern is not None})"
        )


_COARSE_TOKENS = itertools.count()


def _space_repr(space):
    if isinstance(space, dict):
        return "{" + ", ".join(f"{getattr(f, 'name', f)}: <{len(v)} formulas>" for f, v in space.items()) + "}"
    if isinstance(space, list):
        return f"<{len(space)} formulas>"
    if hasattr(space, "shape"):
        sparse = not isinstance(space, np.ndarray) and (hasattr(space, "nnz") or hasattr(space, "nse"))
        return f"<{'sparse' if sparse else 'array'} {tuple(space.shape)}>"
    return repr(space) if hasattr(space, "basis") else getattr(space, "__name__", type(space).__name__)


def _refuse_a_named_space(who, space):
    """A space is a value written down, not a name: the old ``"rigid"`` raises with what replaces it."""
    if isinstance(space, str):
        raise ValueError(
            f"{who}: {space!r} is not a space. Write its vectors as formulas in the domain's coordinates "
            "(x, y, z = d.variable('interior', split=True)) -- the rigid-body modes are [(1, 0), (0, 1), (-y, x)] "
            "in 2-D and [(1,0,0), (0,1,0), (0,0,1), (-y,x,0), (-z,0,x), (0,-z,y)] in 3-D -- or give an (n, k) array."
        )


def _region_parts(fem, regions, n, iso):
    """Part of every DOF from named volume regions: one part per region, a DOF shared by several (an
    interface node) owned by the FIRST listed, every other DOF one more part. Eliminated rows: outside."""
    from .utils.solver.fem_utils import _cell_region_mask
    from .utils.solver.solver_api import _field_layout

    if getattr(fem, "blocks", None) is None:
        raise ValueError("jno.precond.coarse(parts=[regions]): needs a jno.fem problem (its cells carry the regions).")
    if _field_layout(fem, n)[1] is not None:
        raise NotImplementedError(
            "jno.precond.coarse(parts=[regions]) on a reduced system (periodic tie / slip / hanging nodes) is not "
            "supported: a DOF tied across a region boundary has no single region. Use parts=<int> (METIS)."
        )
    domain = fem.domain
    cells_all = getattr(domain, "_fem_native_assembly_cells_all", None)
    layout = _dof_layout(fem, n)
    if cells_all is None or len(cells_all) != len(layout):
        raise ValueError("jno.precond.coarse(parts=[regions]): this problem's per-field cells are not available.")
    part = np.full(int(n), len(regions), np.int64)
    for (pts, idx), cells in zip(layout, cells_all):
        cells = np.asarray(cells)
        if cells.size and int(cells.max()) >= pts.shape[0]:
            raise ValueError("jno.precond.coarse(parts=[regions]): the problem's cells do not match its DOF nodes.")
        node_part = np.full(pts.shape[0], len(regions), np.int64)
        for r in reversed(range(len(regions))):  # reversed: the first listed region wins a shared node
            try:
                m = np.asarray(_cell_region_mask(domain, regions[r])).reshape(-1) > 0
            except Exception as e:  # noqa: BLE001 -- name the region, keep the cause
                raise ValueError(
                    f"jno.precond.coarse(parts=[...]): {regions[r]!r} is not a volume region of this domain."
                ) from e
            if m.shape[0] != cells.shape[0] or not m.any():
                raise ValueError(f"jno.precond.coarse(parts=[...]): region {regions[r]!r} has no cells in this problem.")
            node_part[unique_values(cells[m])] = r
        for c in range(idx.shape[1]):
            part[idx[:, c]] = node_part
    part[iso] = len(regions) + 1
    used = unique_values(part[part <= len(regions)])
    remap = np.full(len(regions) + 2, -1)
    remap[used] = np.arange(used.size)
    p = int(used.size)
    remap[len(regions) + 1] = p
    return remap[part], p


def _follow_space(spec, ctx, spat, cpat, who):
    """The coarse pattern ``cpat`` with the values this materialization uses, for a spec under ``reuse=k`` whose
    space is computed from the operator (GenEO; its structure is static, see ``static_setup``).

    Concrete solves are counted: the setup's values serve the first, and every k-th after it recomputes them from
    the operator it is handed and the problem's element matrices; the ones between keep the last. Inside a
    compiled loop (a Newton or staggered step, a compiled solve) there is no count to keep, so ``reuse=1``
    recomputes at every linearization -- at the iterate the driver assembled the tangent at
    (:func:`~jno.utils.solver.solver_api.current_linearization`) -- and ``k > 1`` raises."""
    from .utils.solver import geneo as _geneo
    from .utils.solver.deflation import element_triplets
    from .utils.solver.solver_api import current_linearization

    A = ctx.A.bcoo
    k = int(spec._follow)
    traced = any(isinstance(v, jax.core.Tracer) for v in (A.data, A.indices))
    if traced and k > 1:
        raise NotImplementedError(
            f"{who} with reuse={k}: the coarse space is recomputed every {k}-th solve, but this solve runs inside "
            "one compiled loop (a Newton or staggered iteration, a compiled solve), where no count of solves can be "
            "kept -- it would recompute at every step or never. Use reuse=1 (recompute at every linearization) or "
            "leave reuse out (the setup's space; the coarse matrix still follows the operator)."
        )
    if not traced:
        i = spec._nmat
        spec._nmat += 1
        if i % k or i == 0:  # the setup's values serve the first solve; the last recompute the ones between
            return cpat if spec._last is None else spec._last
    plan = spec._geneo
    fem = getattr(ctx, "fem", None)
    if fem is None and plan.edges is None:
        raise ValueError(f"{who} with reuse={k}: recomputing the space needs the problem; solve through fem.solve.")
    lin = current_linearization()
    u, frozen = (None, None) if lin is None else lin
    if plan.edges is not None:  # read from the operator it is handed: no cells, no iterate
        null, W, kmask, counts = _geneo.geneo_values(plan, spat, A, None, frozen)
        _warn_saturated(spec, counts, who)
        out = cpat._replace(null=null, W=W, kmask=kmask)
        if not traced:
            spec._last = out
        return out
    nonlinear = getattr(fem, "_mode", None) == "nonlinear" or bool(
        getattr(getattr(fem, "_op", None), "is_nonlinear", bool)()
    )
    if u is None and nonlinear:
        raise NotImplementedError(
            f"{who} with reuse={k}: the space is recomputed from the element matrices at the iterate the tangent "
            "was assembled at, and this nonlinear solve does not say which one (a lagged tangent, "
            "newton(reuse=True), or a matrix-free step). Use jno.solve.newton() or staggered(direct=True)."
        )
    if u is not None and plan.prolong is not None:  # a reduced iterate: the cells read the full one, P u
        pr, pc, pd, n_full = plan.prolong
        u = jax.ops.segment_sum(pd.astype(u.dtype) * u[pc], pr, num_segments=n_full)
    vals = element_triplets(fem, u, who=who, reduced_ok=True)[2]
    null, W, kmask, counts = _geneo.geneo_values(plan, spat, A, vals, frozen)
    _warn_saturated(spec, counts, who)
    out = cpat._replace(null=null, W=W, kmask=kmask)
    if not traced:
        spec._last = out
    return out


def _warn_saturated(spec, counts, who):
    """Log once per spec when a subdomain uses every column it has: the space may be cut short there."""
    nev = spec._geneo.nev

    def warn(c):
        if int(c) > 0 and not spec._warned:
            spec._warned = True
            logging.getLogger("jno").warning(
                f"{who}: {int(c)} subdomain(s) have all {nev} columns below tau, so the space may be cut short "
                f"there (slower, never wrong). Give a larger nev=."
            )

    full = jnp.sum(counts >= nev)
    if isinstance(full, jax.core.Tracer):
        jax.lax.cond(full > 0, lambda c: jax.debug.callback(warn, c), lambda c: None, full)
    else:
        warn(full)


class _Coarse(_Spec):
    """Spec for a coarse-space correction; see :func:`coarse`."""

    complex_ok = True  # the space is real; E = Z^T A Z is complex with A and inverted as such

    def __init__(self, space, parts):
        self.space, self.parts = space, parts
        self._pattern = None
        self._geneo = None  # a space computed per subdomain: its host plan (geneo.GeneoPlan)
        self._follow, self._nmat, self._last, self._warned = (
            None,
            0,
            None,
            False,
        )  # reuse=k on such a space (see `_follow_space`)
        self._token = None
        self._symmetric = False

    @property
    def traceable(self):  # a space recomputed every k > 1 solves keeps its count on the host
        return self._pattern is not None and (self._follow is None or self._follow == 1)

    @property
    def _can_follow(self):
        return bool(getattr(self.space, "on_parts", False))

    @property
    def host_setup(self):  # resolving the space and partitioning read concrete values on the host
        return self._pattern is None

    @property
    def key(self):
        return None if self._pattern is None else (type(self), self._token)

    def _parts_of(self, A_conc, fem, n):
        """``(part, p, iso)`` for this spec's ``parts``."""
        from .utils.solver.deflation import metis_parts, operator_graph, structural_entries

        iso = np.zeros(int(n), bool)
        G = None
        if A_conc is not None:
            _S, G, iso = operator_graph(A_conc, structural_entries(fem, n))
        parts = self.parts
        if parts is None:
            return np.where(iso, 1, 0), 1
        if isinstance(parts, _Schwarz):
            if parts.coarse is not False:
                raise ValueError(
                    "jno.precond.coarse(parts=jno.precond.schwarz(...)): that Schwarz spec applies its own coarse "
                    "level, so this would be a second one. Share the partition of schwarz(coarse=False)."
                )
            if parts._pattern is None:
                if A_conc is None:
                    raise TypeError(
                        "jno.precond.coarse(parts=schwarz(...)): the Schwarz partition needs the assembled operator."
                    )
                parts.build(A_conc, fem)
            if parts._pattern.n != int(n):
                raise ValueError("jno.precond.coarse(parts=schwarz(...)): that Schwarz spec was built for another system.")
            return np.asarray(parts._pattern.part), int(parts._pattern.p)
        if isinstance(parts, (list, tuple)) and parts and all(isinstance(r, str) for r in parts):
            return _region_parts(fem, list(parts), n, iso)
        if isinstance(parts, (int, np.integer)) and not isinstance(parts, bool) and int(parts) >= 1:
            if G is None:
                raise TypeError("jno.precond.coarse(parts=<int>): the METIS partition needs the assembled operator.")
            part = metis_parts(G, iso, int(parts))
            return part, int(part[~iso].max()) + 1 if (~iso).any() else 1
        raise ValueError(
            f"jno.precond.coarse(parts={parts!r}): must be None (a global space), a whole number of METIS parts, a "
            "jno.precond.schwarz(coarse=False) spec (share its partition), or a list of region names."
        )

    def _resolve_on_parts(self, A_conc, fem, n):
        """``(plan, pattern)`` for a space computed on Schwarz subdomains (``jno.space.geneo``): built on the shared
        Schwarz spec's pattern with a static structure, each column whole on its own subdomain, never split by
        owner."""
        from .utils.solver.deflation import _SetupContext, structural_entries

        if not isinstance(self.parts, _Schwarz):
            raise ValueError(
                f"{self!r}: {self.space!r} is computed on the subdomains of an overlapping Schwarz preconditioner, "
                "so parts= must be that preconditioner: jno.precond.schwarz(coarse=False), the one it is combined with."
            )
        if A_conc is None:
            raise TypeError(f"{self!r}: needs the assembled operator.")
        with jax.ensure_compile_time_eval():
            part_s, p_s = self._parts_of(A_conc, fem, n)
        ctx = _SetupContext(fem, n, A_conc, schwarz=self.parts._pattern)
        return self.space.static_setup(ctx, extra=structural_entries(fem, n), headroom=self._follow is not None)

    def build(self, A, fem=None) -> "_Coarse":
        """Eager setup: the space resolved to numbers, the partition and the entry tables, from a CONCRETE
        operator (or, for a global space on a matrix-free solve, from its size alone)."""
        from .utils.solver.deflation import coarse_pattern, resolve_space, structural_entries
        from .utils.solver.solver_api import LinearOperator

        n = None
        A_conc = None
        if isinstance(A, LinearOperator):
            n = int(A.shape[0])
            A = A.bcoo
        if A is not None:
            n = int(A.shape[0])
            if not isinstance(getattr(A, "data", A), jax.core.Tracer):
                A_conc = A
        on_parts = getattr(self.space, "on_parts", False)
        if on_parts:
            self._geneo, self._pattern = self._resolve_on_parts(A_conc, fem, n)
        else:
            Z = resolve_space(self.space, fem, n, A=A_conc, sparse_ok=True, who=repr(self))
            sparse = not isinstance(Z, np.ndarray)
            with jax.ensure_compile_time_eval():
                part, p = self._parts_of(A_conc, fem, n)
                if (self.parts is not None or sparse) and A_conc is None:
                    raise TypeError(f"{self!r}: a partitioned or sparse coarse space needs the assembled operator.")
                # a dense global space is factored from products with the operator, so it needs no entry tables
                A_tab = A_conc if p > 1 or sparse else None
                extra = None if A_tab is None else structural_entries(fem, n)
                self._pattern = coarse_pattern(Z, part, p, A=A_tab, extra=extra)
        pat = self._pattern
        log = logging.getLogger("jno")
        if pat.dropped > pat.pad:
            log.info(
                f"{self!r}: {pat.dropped - pat.pad} of {pat.p * pat.k - pat.pad} coarse directions carry no vector "
                "(parts of eliminated Dirichlet rows only) and are dropped."
            )
        if pat.dependent:
            log.info(f"{self!r}: {pat.dependent} coarse directions are combinations of the others and are dropped.")
        if A_conc is not None:
            from .utils.solver.amg import _to_scipy_csr

            S = _to_scipy_csr(A_conc)
            d = abs(S - S.T)
            self._symmetric = bool(d.max() <= 1e-12 * max(abs(S).max(), 1e-300)) if d.nnz else True
            if self._geneo is not None:  # factored by Cholesky on the free unknowns; see `symmetric_on_free`
                from .utils.solver.deflation import symmetric_on_free

                self._symmetric = symmetric_on_free(S)
        self._token = next(_COARSE_TOKENS)
        return self

    def prepare(self, fem):
        if self._pattern is None and fem is not None:
            A = _representative_operator(fem)
            if A is not None:
                self.build(A, fem)

    def _state(self):
        """The built pattern's arrays, for a compiled solve to take as arguments (``None`` until built)."""
        pat = self._pattern
        if pat is None:
            return None
        names = (
            "part", "null", "W", "row", "kidx", "cidx", "Gt", "keys", "kmask", "erow", "eent", "epair", "qpair", "qcol", "crow",
        )  # fmt: skip
        return {k: getattr(pat, k) for k in names if getattr(pat, k) is not None}

    def _state_tag(self):
        pat = self._pattern
        return (pat.p, pat.k, pat.dropped, pat.pad, pat.nnz, pat.checksum, pat.npair, self._symmetric)

    def materialize(self, ctx: PrecondContext):
        from .utils.solver.deflation import coarse_apply, coarse_factor
        from .utils.solver.solver_api import _STATE_OVERRIDE

        if self._pattern is None:
            self.build(ctx.A, getattr(ctx, "fem", None))
        pat = self._pattern
        bound = _STATE_OVERRIDE.get(id(self))
        if bound is not None:  # a compiled solve hands in the arrays it was called with (`precond_state`)
            pat = pat._replace(**bound)
        if int(ctx.A.shape[0]) != pat.n:
            raise ValueError(f"{self!r}: built for a system of {pat.n} unknowns, applied to one of {int(ctx.A.shape[0])}.")
        if self._follow is not None and self._geneo is not None:
            pat = _follow_space(self, ctx, self.parts._pattern, pat, repr(self))
        try:
            scale = jnp.max(jnp.abs(ctx.diag()))
        except Exception:  # noqa: BLE001 -- an operator with no diagonal: the coarse matrix's own size stands in
            scale = None
        Einv = coarse_factor(pat, ctx.A.bcoo, mv=ctx.A.mv, scale=scale, who=repr(self))
        fwd, t = coarse_apply(pat, Einv)
        return PrecondApplier(fwd, None if self._symmetric else t)

    def __repr__(self):
        parts = self.parts
        pr = repr(parts) if not isinstance(parts, _Spec) else "schwarz(...)"
        return f"jno.precond.coarse({_space_repr(self.space)}, parts={pr})"


@_reusable
def coarse(space, *, parts=None, float32: bool = False) -> _Coarse:
    """The **coarse-space correction** ``Q r = Z (Z^T A Z)^{-1} Z^T r`` for a subspace ``Z`` of the unknowns.

    On its own it solves the problem exactly on ``span Z`` and does nothing elsewhere; combined with another
    preconditioner ``M`` it removes the slow modes ``M`` cannot reach. The combination is written with the
    spec algebra (Tang, Nabben, Vuik & Erlangga, *J. Sci. Comput.* 39 (2009) 340)::

        Q = jno.precond.coarse([1], parts=64)
        M = jno.precond.jacobi()
        fem.solve(linear=jno.solve.cg(), precond=Q >> M >> Q)       # BNN: symmetric, the form for cg/minres
        fem.solve(linear=jno.solve.fgmres(), precond=M >> Q)        # A-DEF2 (deflation): one coarse solve less
        fem.solve(linear=jno.solve.cg(), precond=Q + M)             # additive coarse correction

    Only BNN and the additive form are symmetric. A-DEF1/A-DEF2 are not, and under ``jno.solve.cg`` they run
    flexible CG, which copes with a small asymmetry but not with this one -- measured on a high-contrast
    diffusion problem, ``amg() >> Q`` took 364 flexible-CG iterations against 138 with ``fgmres`` and 150
    for BNN under plain ``cg``. So: BNN with ``cg``, A-DEF with ``gmres``/``fgmres``.

    ``space`` -- what ``Z`` is, as a value (it belongs to no domain and no problem; it is evaluated against
    the problem the solve runs on):

    * **formulas** in the domain's coordinates, one per column: ``[1]`` (a constant: Nicolaides, *SIAM J.
      Numer. Anal.* 24(2), 1987), ``[(1, 0), (0, 1), (-y, x)]`` (2-D rigid-body modes, a tuple per vector
      field), ``[1, x, y]``. On a problem with several fields say which one: ``{p: [1]}`` (zeros on the
      others). Evaluated at the DOF nodes, so the problem's fields must be nodal Lagrange (anything else
      raises). On a reduced system (periodic tie, slip, hanging nodes) the vectors are built on the full space
      and restricted to the kept DOFs -- exact for a vector the reduced space contains;
    * an ``(n, k)`` **array** on the system being solved (the reduced one, if reduced);
    * a **sparse** ``(n, k)`` matrix (``scipy.sparse`` or a JAX ``BCOO``) for vectors that live on parts of the
      domain, e.g. GenEO's per-subdomain eigenvectors: kept by their nonzeros, never as a dense array. Columns
      with the same nonzero rows form one group, and groups may overlap; how they group sets the cost, not the
      result. A column that is a combination of others is dropped (logged), not mistaken for a kernel;
    * an object with ``basis(ctx)`` (:mod:`jno.space`), or a callable ``ctx -> (n, k)``, resolved once.

    ``parts`` -- how ``Z`` is localized: ``None`` (global: ``k`` coarse directions, needs only products with
    the operator, so it works matrix-free), a whole number (METIS parts of the operator's graph: ``parts * k``
    directions), a :func:`schwarz` spec built with ``coarse=False`` (its own partition, so the coarse space and
    the local solves agree), or a list of **region names** (one part per region; a DOF on an interface belongs
    to the first listed; every DOF in no listed region forms one more part). A partitioned space needs the
    assembled operator. Eliminated Dirichlet rows are left out of every part.

    A direction of ``Z`` the operator maps to zero is a **kernel** of the system, not a slow mode, and is
    refused (a singular problem needs a gauge term, not a preconditioner); a direction with no vector at all (a
    part of only Dirichlet rows) is dropped and logged. The kernel check needs double precision: with
    ``float32=True`` such a direction is dropped instead.

    Setup is host-side once (the space, the partition, the entry tables); ``Z^T A Z`` and its inverse are
    rebuilt from the operator's values on every application set-up, inside a compiled solve too. The dense
    coarse matrix is ``(parts * k)^2`` -- keep ``parts * k`` in the low thousands.
    """
    return _precision(_Coarse(space, parts), float32)


def _dof_layout(fem, n):
    """Per field block: ``(points (nodes, dim), index (nodes, n_components))``, the DOF of component ``c`` at
    node ``i``. A problem may state it (``_dof_layout()``, jno.fdm: one block per component); a FEM problem's
    blocks are node-major with the components interleaved."""
    import numpy as np

    hook = getattr(fem, "_dof_layout", None)
    if callable(hook):
        return hook()
    pts_all = [np.asarray(p) for p in (getattr(fem, "field_points", None) or [])]
    blocks = getattr(fem, "blocks", None) or [slice(0, n)]
    if len(pts_all) != len(blocks):
        raise ValueError(
            "jno.precond: the problem's field coordinates do not line up with its field blocks, so a space "
            "written as formulas cannot be placed; give it as an (n, k) array."
        )
    out = []
    for pts, blk in zip(pts_all, blocks):
        size, nodes = blk.stop - blk.start, pts.shape[0]
        vec = size // max(nodes, 1)
        if vec * nodes != size:
            raise ValueError(
                f"jno.precond: a field block of {size} unknowns on {nodes} nodes is not node-major with a whole "
                "number of components, so a space written as formulas cannot be placed; give an (n, k) array."
            )
        out.append((pts, blk.start + np.arange(nodes)[:, None] * vec + np.arange(vec)[None, :]))
    return out


@_reusable
def schwarz(
    *,
    parts: int | None = None,
    overlap: int = 1,
    coarse=True,
    restricted: bool = False,
    float32: bool = False,
    **removed,
) -> _Schwarz:
    """**Overlapping Schwarz** domain decomposition, algebraic: built from the assembled operator alone, so it
    applies to any FEM/FDM system (Toselli & Widlund, *Domain Decomposition Methods*, 2005; restricted variant:
    Cai & Sarkis, SIAM J. Sci. Comput. 21(2), 1999; coarse space: Nicolaides, SIAM J. Numer. Anal. 24(2), 1987).

    The unknowns are split into ``parts`` pieces by METIS on the operator's graph (default: one
    part per ~256 unknowns, rounded up to a multiple of the device count), each grown by ``overlap`` layers of
    neighbours; every local problem is solved exactly (the local inverses, applied as one batched product).
    Unknowns with no neighbours (eliminated Dirichlet rows) are left out of the partition and solved by their
    diagonal. The partition needs METIS: ``pip install "jax-numerical-operators[fem]"`` (or ``[fdm]``,
    or ``[metis]``); without it, building the preconditioner raises an ``ImportError`` saying so.
    ``restricted=True`` is RAS -- usually fewer iterations, but non-symmetric (use bicgstab/gmres;
    ``cg`` switches to flexible CG); the default is the symmetric additive form, fit for ``cg``.

    ``coarse`` is the second level, which keeps the iteration count from growing with the number of parts:
    ``True`` one constant per part (Nicolaides), ``False`` none, or a **space** whose vectors are split over
    the parts -- the values :func:`coarse` takes: formulas in the domain's coordinates (the rigid-body modes
    ``[(1, 0), (0, 1), (-y, x)]`` are what elasticity needs), an ``(n, k)`` array, or a callable. It is applied
    in the balanced hybrid form, i.e. ``Q >> S >> Q`` with ``S = schwarz(coarse=False)`` and
    ``Q = coarse(space, parts=S)`` (``Q >> S`` when restricted) -- one spec, so it still distributes itself
    over devices. On a REDUCED system (a periodic tie, slip ``n·u = 0``, hanging nodes: the solve runs on
    ``P^T A P``) the partition is of that reduced operator, and formulas are evaluated on the full mesh and
    restricted to the kept DOFs -- exact for a vector the reduced space contains (a translation along a
    periodic direction), a coarse vector like any other for one it does not (a rotation under a periodic
    tie). An array must be given on the reduced space. ``nullspace=`` (with ``"rigid"``) is gone: write the
    modes.

    Works best for elliptic, positive-definite problems (diffusion, elasticity, implicit time steps); indefinite
    problems (Helmholtz, saddle points as a whole) are outside what Schwarz handles robustly.

    **Several devices** (``fem.solve(shard=...)``, concrete or traced operator): the subdomains are split into
    one block per device; each device builds, inverts and applies only its own, and their contributions are
    combined by an all-reduce of an n-vector (three per application in the two-level form). The coarse matrix
    and the vectors are replicated. Two caveats: the numeric setup gathers the operator's pattern keys and
    values onto every device, once per factorisation (O(nnz) there, transiently -- the O(parts * m^2) local
    matrices are what gets split); and a ``parts`` that is not a multiple of the device count leaves padded,
    idle block slots on some devices. Verified on simulated CPU devices (placement and answers), not timed on
    real multi-GPU hardware. On ONE GPU it is slower than ``amg``.
    """
    if "nullspace" in removed:
        _refuse_a_named_space("jno.precond.schwarz(nullspace=...)", "rigid")
    if removed:
        raise TypeError(f"jno.precond.schwarz() got unexpected keyword argument(s) {sorted(removed)}.")
    _refuse_a_named_space("jno.precond.schwarz(coarse=...)", coarse)
    if parts is not None and (isinstance(parts, bool) or not isinstance(parts, int) or parts < 1):
        raise ValueError(f"jno.precond.schwarz(parts={parts!r}): must be a positive int or None.")
    if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 0:
        raise ValueError(f"jno.precond.schwarz(overlap={overlap!r}): must be an int >= 0.")
    return _precision(_Schwarz(parts, overlap, coarse, bool(restricted)), float32)


@_reusable
def fsai(*, power: int = 1, float32: bool = False) -> _FSAI:
    """**Factored sparse approximate inverse** for SPD operators: ``M^{-1} = G^T G ~ A^{-1}`` with ``G``
    lower triangular on the pattern of ``tril(A^power)`` (Kolotilina & Yeremin, SIAM J. Matrix Anal. Appl.
    14(1), 1993).

    The rung between ``jacobi`` and multigrid for a GPU: *applying* it is two sparse products -- no
    triangular solves, no sequential sweep (unlike ILU / incomplete Cholesky) -- and the setup is a batch of
    small independent dense Cholesky solves, one per row, so it runs in JAX, under ``jit`` and on GPU.
    ``power=2`` uses the pattern of ``A^2``: a denser, stronger factor for a costlier setup and apply.

    The pattern is computed once (host, from a concrete operator) and reused; the numeric factor follows the
    operator's current values, so it works for a Newton tangent or a time step whose values change. An
    operator whose sparsity changes after the build is detected and makes the solve fail loudly (NaN).

    **SPD only**: a non-symmetric operator is refused; an indefinite one fails its local Cholesky (NaN).
    Needs x64 and an assembled operator (not a matvec-only one).

    Cost, measured with CG to 1e-8 on an RTX 3070 (float64): 3-D P1 Poisson (303k unknowns) 89 iterations /
    58 ms against Jacobi's 216 / 76 ms; 3-D P2 (142k) 82 / 39 ms against 197 / 58 ms; 3-D elasticity (206k)
    325 / 387 ms against 778 / 588 ms. The numeric setup costs about one to two solves (101, 115, 530 ms
    there), so it pays when the factor is REUSED: a constant-operator time march (built once), ``reuse=True``
    across solves, or several right-hand sides. ``power=2`` grows the setup steeply with the row width
    (7.1 s on the P2 case for 32 iterations) -- try ``power=1`` first.

    ``float32=True`` builds and applies this preconditioner in single precision while the solve stays in
    double -- see :func:`_materialize_in_float32`.
    """
    if isinstance(power, bool) or not isinstance(power, int) or power < 1:
        raise ValueError(f"jno.precond.fsai(power={power!r}): power must be an int >= 1.")
    return _precision(_FSAI(power), float32)


@_reusable
def nystrom(*, rank: int = 20, mu: float | None = None, seed: int = 0, float32: bool = False) -> _Nystrom:
    r"""Randomized **Nyström** low-rank preconditioner for SPD operators — the rung between
    ``jacobi`` and a multilevel method.

    Frangella, Tropp & Udell, "Randomized Nyström Preconditioning", *SIAM J. Matrix Anal. Appl.*
    44(2), 2023 — Algorithm 2.1 (the stabilized sketch) and §3 / Definition 3.1 (the
    preconditioner ``P^{-1} = (lam_min+mu) U (diag(lam)+mu)^{-1} U^T + (I - U U^T)``).

    Sketches ``A`` against a random ``n x rank`` matrix — **exactly ``rank`` matvecs, no assembled
    matrix and no triangular solves** — and deflates the captured top of the spectrum. That is the
    part `jacobi` cannot reach: a diagonal preconditioner rescales, it cannot separate a few large
    outlying eigenvalues, which is precisely what stalls Krylov on FEM operators with a stiff
    coefficient contrast or a near-null-space. Unlike ILU it needs no factorization and no
    sequential sweep, so it is ``jit``/``vmap``-native and runs on GPU.

    ``rank`` is the number of eigenvalues captured (cost is linear in it); ``mu`` is the
    regularization, defaulting to the smallest captured eigenvalue so the low-rank and identity
    parts meet continuously. ``seed`` fixes the sketch, so a solve is reproducible.

    **SPD only.** The sketch takes a Cholesky of ``Omega^T A Omega``, so a non-symmetric or
    indefinite operator will produce NaNs rather than a wrong answer quietly — use ``jacobi`` or
    ``chebyshev`` for those.

    ``float32=True`` builds and applies this preconditioner in single precision while the solve stays in
    double -- see :func:`_materialize_in_float32`.
    """
    return _precision(_Nystrom(rank, mu, seed), float32)


@_reusable
def chebyshev(
    *,
    degree: int = 8,
    lmin: float | None = None,
    lmax: float | None = None,
    lmin_ratio: float = 1.0 / 30.0,
    safety: float = 1.05,
    bound_iters: int = 30,
    float32: bool = False,
) -> _Chebyshev:
    """Fixed-degree Chebyshev **polynomial** preconditioner ``M^{-1} = p_degree(A) ≈ A^{-1}``
    for SPD operators (Saad 2003, §12.3 / Golub & Varga 1961 — the same recurrence as
    ``jno.solve.chebyshev``, truncated at ``degree`` with no convergence test, which keeps the
    application a fixed *linear* map so it may precondition CG and MINRES).

    The GPU-era substitute for Gauss-Seidel/ILU smoothing: only matvecs and AXPYs — no
    reductions, no triangular solves — ``jit``- and ``vmap``-native.

    Spectrum bounds of ``A`` are taken from ``lmin``/``lmax`` when given, else **both** ends are
    measured by ``bound_iters`` steps of Lanczos (Lanczos 1950, §II — the extreme Ritz values of
    the tridiagonal), at the same one-matvec-per-step cost as the power iteration it replaces.
    This matters because the polynomial is a contraction only *inside* the interval it is fitted
    to: the historical ``lmin = lmin_ratio * lmax`` guess, when it lands above the true smallest
    eigenvalue, leaves the lowest modes outside that interval where the polynomial amplifies them
    instead of damping. Without the optional :mod:`matfree` package the guess is still the
    fallback (``lmin_ratio`` then applies).

    ``float32=True`` builds and applies this preconditioner in single precision while the solve stays in
    double -- see :func:`_materialize_in_float32`.
    """
    return _precision(_Chebyshev(degree, lmin, lmax, lmin_ratio, safety, bound_iters), float32)


@_reusable
def spectral(*, max_block: int = 4096, rcond: float = 1e-12):
    """The **Fourier-mode block** preconditioner of a ``jno.spectral`` problem: the operator's dense block per Fourier
    mode (over the polynomial nodes of every unknown), read by probing and inverted mode by mode. Exact for an
    operator whose coefficients do not vary along the Fourier axes (walls included), so GMRES takes one or two
    iterations; the default of a large spectral solve. ``max_block`` bounds the block size (an all-Chebyshev
    problem is one block: a dense LU). See :mod:`jno._spectral.precond`."""
    from ._spectral.precond import SpectralPrecond

    return SpectralPrecond(max_block=max_block, rcond=rcond)
